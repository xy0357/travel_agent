"""Offline transaction contracts for the opt-in run store."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agent.llm.router import get_router
from agent.runtime.service import RunService
from agent.storage.db import RunDatabase


@pytest.fixture
def service(tmp_path: Path) -> RunService:
    return RunService(RunDatabase(tmp_path / "runs.sqlite3"))


def test_wal_is_enabled_for_new_and_existing_run_databases(tmp_path: Path):
    db_path = tmp_path / "run_jobs.db"
    database = RunDatabase(db_path)
    with database.transaction() as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2  # FULL

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete"
    reopened = RunDatabase(db_path)
    with reopened.transaction() as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_transaction_retries_transient_readonly_begin(tmp_path: Path, monkeypatch):
    from agent.storage import db as db_module

    database = RunDatabase(tmp_path / "runs.sqlite3")
    real_connect = sqlite3.connect
    remaining = {"count": 1}

    class FlakyConnection:
        def __init__(self, connection):
            self._connection = connection

        def execute(self, statement, *args):
            if statement.startswith("BEGIN") and remaining["count"]:
                remaining["count"] -= 1
                raise sqlite3.OperationalError("attempt to write a readonly database")
            return self._connection.execute(statement, *args)

        def __getattr__(self, name):
            return getattr(self._connection, name)

    monkeypatch.setattr(db_module.sqlite3, "connect", lambda *a, **k: FlakyConnection(real_connect(*a, **k)))
    monkeypatch.setattr(db_module, "_RETRY_DELAYS_S", (0.0,))

    with database.transaction(write=True) as conn:
        assert conn.execute("SELECT 1").fetchone()[0] == 1

    assert remaining["count"] == 0


def test_transaction_does_not_retry_unrelated_operational_errors(tmp_path: Path, monkeypatch):
    from agent.storage import db as db_module

    database = RunDatabase(tmp_path / "runs.sqlite3")
    real_connect = sqlite3.connect
    attempts = {"count": 0}

    class BrokenConnection:
        def __init__(self, connection):
            self._connection = connection

        def execute(self, statement, *args):
            if statement.startswith("BEGIN"):
                attempts["count"] += 1
                raise sqlite3.OperationalError("no such table: runs")
            return self._connection.execute(statement, *args)

        def __getattr__(self, name):
            return getattr(self._connection, name)

    monkeypatch.setattr(db_module.sqlite3, "connect", lambda *a, **k: BrokenConnection(real_connect(*a, **k)))
    monkeypatch.setattr(db_module, "_RETRY_DELAYS_S", (0.0,))

    with pytest.raises(sqlite3.OperationalError, match="no such table"), database.transaction():
        pass

    assert attempts["count"] == 1


@pytest.mark.parametrize("error_text", [
    "attempt to write a readonly database", "database is locked",
])
@pytest.mark.parametrize("exhausted", [False, True])
def test_transaction_uses_bounded_retries_before_entering_the_body(
    tmp_path: Path, monkeypatch, error_text, exhausted,
):
    from agent.storage import db as db_module

    database = RunDatabase(tmp_path / "retry-budget.sqlite3")
    with database.transaction(write=True) as conn:
        conn.execute("CREATE TABLE retry_probe (value INTEGER NOT NULL)")
        conn.execute("INSERT INTO retry_probe VALUES (0)")
    real_connect = sqlite3.connect
    delays = (0.02, 0.04, 0.08, 0.16, 0.32)
    sleeps = []
    opened = []
    closed = []
    failures = 5 + int(exhausted)
    attempts = 0

    class FlakyBeginConnection:
        def __init__(self, connection):
            self.connection = connection
            opened.append(self)

        def execute(self, statement, *args):
            nonlocal attempts
            if statement.startswith("BEGIN"):
                attempts += 1
                if attempts <= failures:
                    raise sqlite3.OperationalError(error_text)
            return self.connection.execute(statement, *args)

        def close(self):
            closed.append(self)
            self.connection.close()

        def __getattr__(self, name):
            return getattr(self.connection, name)

    monkeypatch.setattr(
        db_module.sqlite3, "connect",
        lambda *args, **kwargs: FlakyBeginConnection(real_connect(*args, **kwargs)),
    )
    monkeypatch.setattr(db_module.time, "sleep", sleeps.append)

    if exhausted:
        with pytest.raises(sqlite3.OperationalError, match=error_text), database.transaction(write=True):
            pytest.fail("an exhausted BEGIN must never enter the transaction body")
    else:
        with database.transaction(write=True) as conn:
            conn.execute("UPDATE retry_probe SET value = value + 1")

    assert attempts == len(delays) + 1
    assert sleeps == list(delays)
    assert opened == closed
    with real_connect(database.path) as conn:
        assert conn.execute("SELECT value FROM retry_probe").fetchone()[0] == int(not exhausted)


def test_transient_error_inside_transaction_body_is_not_replayed(tmp_path: Path, monkeypatch):
    from agent.storage import db as db_module

    database = RunDatabase(tmp_path / "no-body-retry.sqlite3")
    sleeps = []
    entries = []
    monkeypatch.setattr(db_module.time, "sleep", sleeps.append)

    with pytest.raises(sqlite3.OperationalError, match="database is locked"), database.transaction(write=True):
        entries.append("entered")
        raise sqlite3.OperationalError("database is locked")

    assert entries == ["entered"]
    assert sleeps == []


def test_wal_reader_does_not_block_worker_commit(service: RunService):
    first = service.create("first")
    with sqlite3.connect(service.db.path, timeout=1) as reader:
        reader.execute("BEGIN")
        assert reader.execute("SELECT count(*) FROM runs").fetchone()[0] == 1
        second = service.create("second")
        assert service.get(second.run_id)["status"] == "queued"
        assert reader.execute("SELECT count(*) FROM runs").fetchone()[0] == 1
    assert service.get(first.run_id)["query"] == "first"


def test_create_is_durable_and_idempotent_across_connections(service: RunService):
    first = service.create("visit Kyoto", idempotency_key="once", max_attempts=2,
                           model_profile="deepseek-chat", max_steps=7)
    again = RunService(RunDatabase(service.db.path)).create("visit Kyoto", idempotency_key="once")
    assert again.run_id == first.run_id
    assert again.duplicate
    assert again.model_profile == "deepseek-chat"
    assert again.max_steps == 7
    assert not again.replay
    assert service.get(first.run_id)["query"] == "visit Kyoto"
    assert service.get(first.run_id)["model_profile"] == "deepseek-chat"
    assert service.get(first.run_id)["max_steps"] == 7
    assert service.get(first.run_id)["replay"] is False
    assert [event["seq"] for event in service.list_events(first.run_id)] == [1]
    with pytest.raises(ValueError, match="another local user"):
        service.create("another", session_id=first.session_id, user_id="different")
    with pytest.raises(ValueError, match="max_attempts"):
        service.create("another", max_attempts=0)
    with pytest.raises(ValueError, match="max_steps"):
        service.create("another", max_steps=0)


def test_idempotency_keys_are_scoped_to_owner(service: RunService):
    alice = service.create("Alice trip", user_id="alice", idempotency_key="same-key")
    bob = service.create("Bob trip", user_id="bob", idempotency_key="same-key")
    alice_again = service.create("Alice trip", user_id="alice", idempotency_key="same-key")
    bob_again = service.create("Bob trip", user_id="bob", idempotency_key="same-key")

    assert alice.run_id != bob.run_id
    assert alice_again.run_id == alice.run_id and alice_again.duplicate
    assert bob_again.run_id == bob.run_id and bob_again.duplicate


def test_legacy_unscoped_private_idempotency_key_remains_readable(service: RunService):
    from agent.web.projection import LOCAL_USER_ID

    original = service.create("legacy trip", idempotency_key="legacy-key")
    with service.db.transaction(write=True) as conn:
        conn.execute("UPDATE runs SET idempotency_key=? WHERE run_id=?", ("legacy-key", original.run_id))

    duplicate = service.create("legacy trip", idempotency_key="legacy-key")

    assert duplicate.run_id == original.run_id
    assert duplicate.duplicate
    assert service.get(original.run_id)["user_id"] == LOCAL_USER_ID


def test_run_lookup_and_cancellation_are_owner_scoped(service: RunService):
    run = service.create("owned", session_id="alice-session", user_id="alice")

    assert service.get(run.run_id, user_id="bob") is None
    assert service.get(run.run_id, user_id="alice")["user_id"] == "alice"
    assert not service.request_cancel(run.run_id, user_id="bob")
    assert service.get(run.run_id, user_id="alice")["status"] == "queued"
    assert service.request_cancel(run.run_id, user_id="alice")
    assert service.get(run.run_id, user_id="alice")["status"] == "cancelled"
    with pytest.raises(ValueError, match="model_profile"):
        service.create("another", model_profile="unknown")
    default = service.create("uses default")
    assert default.model_profile == get_router().default_profile
    assert default.max_steps is None


def test_parallel_create_and_claim_are_atomic(service: RunService):
    with ThreadPoolExecutor(max_workers=8) as pool:
        refs = list(pool.map(lambda _: service.create("trip", idempotency_key="same"), range(8)))
    assert len({ref.run_id for ref in refs}) == 1
    ids = [service.create(f"trip {i}").run_id for i in range(6)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = list(pool.map(lambda i: service.claim_one(f"worker-{i}"), range(6)))
    claimed = [job["run_id"] for job in jobs if job]
    assert len(claimed) == len(set(claimed)) == 6
    assert service.get(ids[0])["attempts"] <= 1


def test_cancel_and_cas_events(service: RunService):
    queued = service.create("first")
    assert service.request_cancel(queued.run_id)
    assert service.get(queued.run_id)["status"] == "cancelled"
    assert not service.transition(queued.run_id, expect=("queued",), to_status="running")
    run = service.create("second")
    job = service.claim_one("owner", lease_s=30)
    assert job["run_id"] == run.run_id
    assert service.request_cancel(run.run_id)
    assert service.get(run.run_id)["lease_expires_at"] is not None
    assert service.renew_lease(run.run_id, "owner")
    assert not service.transition(run.run_id, expect=("running",), to_status="finished")
    assert not service.transition(run.run_id, expect=("cancelling",), to_status="finished", worker_id="stranger")
    assert service.transition(run.run_id, expect=("cancelling",), to_status="cancelled",
                              worker_id="owner", result={"answer": "partial"})
    assert service.get(run.run_id)["result"] == {"answer": "partial"}
    assert [e["payload"]["status"] for e in service.list_events(run.run_id, after_seq=2)] == [
        "cancelling", "cancelled"
    ]
    with pytest.raises(ValueError, match="invalid status transition"):
        service.transition(run.run_id, expect=("cancelled",), to_status="running")


def test_reclaim_fences_old_worker_and_respects_retry_limit(service: RunService):
    retry = service.create("retry", max_attempts=2)
    one = service.claim_one("old", lease_s=1)
    assert service.reclaim_stale(now=one["lease_expires_at"] + 1) == 1
    assert service.get(retry.run_id)["status"] == "queued"
    two = service.claim_one("new", lease_s=1)
    assert two["attempts"] == 2
    assert not service.transition(retry.run_id, expect=("running",), to_status="finished",
                                  worker_id="old")
    assert service.reclaim_stale(now=two["lease_expires_at"] + 1) == 1
    assert service.get(retry.run_id)["status"] == "failed"
    assert not service.renew_lease(retry.run_id, "new")


def test_cancelled_stale_job_not_retried(service: RunService):
    ref = service.create("cancel", max_attempts=3)
    job = service.claim_one("old", lease_s=1)
    assert service.request_cancel(ref.run_id)
    assert service.reclaim_stale(now=job["lease_expires_at"] + 1) == 1
    assert service.get(ref.run_id)["status"] == "cancelled"
    assert service.claim_one("next") is None


def test_claim_includes_durable_web_options(service: RunService):
    ref = service.create("trip", model_profile="deepseek-chat", max_steps=12)
    job = service.claim_one("worker")
    assert job["run_id"] == ref.run_id
    assert job["model_profile"] == "deepseek-chat"
    assert job["max_steps"] == 12
    assert job["replay"] is False


def test_map_enrichment_persists_in_terminal_result_without_changing_outcome(service):
    run = service.create("杭州旅行")
    with pytest.raises(ValueError, match="terminal"):
        service.update_terminal_result(run.run_id,{"answer":"map ready"})
    service.claim_one("map-worker")
    assert service.transition(run.run_id,expect=("running",),to_status="finished",worker_id="map-worker",result={"outcome_status":"submitted","answer":"old"})
    service.update_terminal_result(run.run_id,{"answer":"map ready","itinerary":{"map_places":[]},"issues":[]})
    row = service.get(run.run_id)
    assert row["status"] == "finished"
    assert row["result"]["outcome_status"] == "submitted"
    assert row["result"]["answer"] == "map ready"
