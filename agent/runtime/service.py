"""Durable local run state; importing this module does not change the web API."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agent.storage.db import LOCAL_TENANT, RunDatabase

TERMINAL = frozenset({"finished", "failed", "timeout", "cancelled"})
TRANSITIONS = {
    "queued": {"running", "cancelled"},
    "running": {"waiting_approval", "cancelling", "cancelled", "finished", "failed", "timeout", "queued"},
    "waiting_approval": {"running", "cancelled", "timeout"},
    "cancelling": {"cancelled", "finished"},
    "failed": {"queued"},
    "timeout": {"queued"},
}


@dataclass(frozen=True)
class RunRef:
    run_id: str
    session_id: str
    status: str
    duplicate: bool = False
    model_profile: str | None = None
    max_steps: int | None = None
    replay: bool = False


class ResultChangedError(ValueError):
    """The persisted itinerary changed during an edit."""


class RunService:
    def __init__(self, db: RunDatabase) -> None:
        self.db = db

    @staticmethod
    def _event(conn: Any, run_id: str, event: str, payload: dict[str, Any]) -> None:
        seq = conn.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM run_events WHERE run_id=?", (run_id,)
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO run_events(run_id, tenant_id, seq, event, payload_json, created_at) "
            "VALUES(?, ?, ?, ?, ?, ?)",
            (run_id, LOCAL_TENANT, seq, event, json.dumps(payload, ensure_ascii=False), time.time()),
        )

    @staticmethod
    def _scoped_idempotency_key(user_id: str, key: str) -> str:
        value = f"{len(user_id)}:{user_id}{len(key)}:{key}".encode()
        return "owner-v1:" + hashlib.sha256(value).hexdigest()

    def create(
        self, query: str, *, session_id: str | None = None, user_id: str = "local-user",
        idempotency_key: str | None = None, max_attempts: int = 1,
        model_profile: str | None = None, max_steps: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> RunRef:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")
        if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must not be empty")
        if idempotency_key is not None and (not isinstance(idempotency_key, str) or not idempotency_key):
            raise ValueError("idempotency_key must not be empty")
        if session_id is not None and (not isinstance(session_id, str) or not session_id):
            raise ValueError("session_id must not be empty")
        if max_steps is not None and (not isinstance(max_steps, int) or
                                      isinstance(max_steps, bool) or not 1 <= max_steps <= 50):
            raise ValueError("max_steps must be between 1 and 50")
        from agent.llm.router import get_router

        router = get_router()
        selected_profile = model_profile if model_profile is not None else router.default_profile
        if not isinstance(selected_profile, str) or selected_profile not in router.profiles:
            raise ValueError("unknown model_profile")
        if not getattr(router.profiles[selected_profile], "enabled", True):
            raise ValueError("disabled model_profile")
        with self.db.transaction(write=True) as conn:
            if idempotency_key is not None:
                scoped_key = self._scoped_idempotency_key(user_id, idempotency_key)
                existing = conn.execute(
                    "SELECT run_id, session_id, status, model_profile, max_steps, replay, query, user_id FROM runs "
                    "WHERE tenant_id=? AND user_id=? AND idempotency_key IN (?, ?) "
                    "ORDER BY CASE idempotency_key WHEN ? THEN 0 ELSE 1 END LIMIT 1",
                    (LOCAL_TENANT, user_id, scoped_key, idempotency_key, scoped_key),
                ).fetchone()
                if existing:
                    if (existing["query"] != query.strip() or
                            existing["user_id"] != user_id or
                            (model_profile is not None and existing["model_profile"] != selected_profile) or
                            (max_steps is not None and existing["max_steps"] != max_steps)):
                        raise ValueError("idempotency key conflicts with an existing run")
                    return RunRef(existing["run_id"], existing["session_id"], existing["status"],
                                  True, existing["model_profile"], existing["max_steps"],
                                  bool(existing["replay"]))
            sid = session_id or uuid.uuid4().hex
            row = conn.execute(
                "SELECT user_id FROM run_sessions WHERE session_id=? AND tenant_id=?",
                (sid, LOCAL_TENANT),
            ).fetchone()
            if row and row["user_id"] != user_id:
                raise ValueError("session belongs to another local user")
            now = time.time()
            if row is None:
                conn.execute(
                    "INSERT INTO run_sessions VALUES (?, ?, ?, ?)", (sid, LOCAL_TENANT, user_id, now)
                )
            run_id = uuid.uuid4().hex
            options_json = json.dumps(options, ensure_ascii=False, default=str) if options else None
            conn.execute(
                "INSERT INTO runs(run_id, session_id, tenant_id, user_id, query, model_profile, "
                "max_steps, options_json, status, idempotency_key, max_attempts, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?)",
                (run_id, sid, LOCAL_TENANT, user_id, query.strip(), selected_profile,
                 max_steps, options_json,
                 self._scoped_idempotency_key(user_id, idempotency_key)
                 if idempotency_key is not None else None,
                 max_attempts, now, now),
            )
            self._event(conn, run_id, "status", {"status": "queued"})
            return RunRef(run_id, sid, "queued", model_profile=selected_profile, max_steps=max_steps)

    def get(
        self, run_id: str, *, user_id: str | None = None
    ) -> dict[str, Any] | None:
        with self.db.transaction() as conn:
            sql = "SELECT * FROM runs WHERE run_id=? AND tenant_id=?"
            values: tuple[Any, ...] = (run_id, LOCAL_TENANT)
            if user_id is not None:
                sql += " AND user_id=?"
                values += (user_id,)
            row = conn.execute(sql, values).fetchone()
            if row is None:
                return None
            record = dict(row)
            record["replay"] = bool(record["replay"])
            raw_opts = record.pop("options_json", None)
            record["options"] = json.loads(raw_opts) if raw_opts else {}
            raw_result = record.pop("result_json")
            record["result"] = json.loads(raw_result) if raw_result else None
            return record

    def update_terminal_result(
        self, run_id: str, updates: dict[str, Any], *,
        options: dict[str, Any] | None = None, publish: Callable[[], None] | None = None,
        expected_itinerary: dict[str, Any] | None = None,
    ) -> None:
        """Persist a terminal itinerary edit without changing the run's execution outcome."""
        if set(updates) - {"answer", "itinerary", "issues", "verification_status"}:
            raise ValueError("unsupported result update")
        with self.db.transaction(write=True) as conn:
            row = conn.execute(
                "SELECT status, result_json, options_json FROM runs WHERE run_id=? AND tenant_id=?",
                (run_id, LOCAL_TENANT),
            ).fetchone()
            if row is None or row["status"] not in TERMINAL:
                raise ValueError("only terminal runs can be enriched")
            result = json.loads(row["result_json"]) if row["result_json"] else {}
            if expected_itinerary is not None and result.get("itinerary") != expected_itinerary:
                raise ResultChangedError("saved itinerary changed")
            result.update(updates)
            now = time.time()
            conn.execute(
                "UPDATE runs SET result_json=?, updated_at=? WHERE run_id=? AND tenant_id=?",
                (json.dumps(result, ensure_ascii=False), now, run_id, LOCAL_TENANT),
            )
            if options is not None:
                current = json.loads(row["options_json"] or "{}")
                current.update(options)
                current = {key: value for key, value in current.items() if value is not None}
                conn.execute(
                    "UPDATE runs SET options_json=?, updated_at=? WHERE run_id=? AND tenant_id=?",
                    (json.dumps(current, ensure_ascii=False), now, run_id, LOCAL_TENANT),
                )
            if publish is not None:
                publish()

    def update_options(self, run_id: str, updates: dict[str, Any]) -> None:
        """Merge updates into persisted options_json (deleting keys set to None)."""
        with self.db.transaction(write=True) as conn:
            row = conn.execute(
                "SELECT options_json FROM runs WHERE run_id=? AND tenant_id=?",
                (run_id, LOCAL_TENANT),
            ).fetchone()
            if row is None:
                return
            current = json.loads(row["options_json"]) if row["options_json"] else {}
            if not isinstance(current, dict):
                current = {}
            for key, value in updates.items():
                if value is None:
                    current.pop(key, None)
                else:
                    current[key] = value
            serialized = json.dumps(current, ensure_ascii=False, default=str) if current else None
            conn.execute(
                "UPDATE runs SET options_json=? WHERE run_id=? AND tenant_id=?",
                (serialized, run_id, LOCAL_TENANT),
            )

    def has_idempotency_conflict(
        self,
        *,
        user_id: str,
        idempotency_key: str,
        query: str,
        model_profile: str | None = None,
        max_steps: int | None = None,
    ) -> bool:
        """Read-only check matching RunService.create() idempotency conflict rules."""
        from agent.llm.router import get_router

        router = get_router()
        selected_profile = model_profile if model_profile is not None else router.default_profile
        scoped_key = self._scoped_idempotency_key(user_id, idempotency_key)
        with self.db.transaction() as conn:
            existing = conn.execute(
                "SELECT model_profile, max_steps, query, user_id FROM runs "
                "WHERE tenant_id=? AND user_id=? AND idempotency_key IN (?, ?) "
                "ORDER BY CASE idempotency_key WHEN ? THEN 0 ELSE 1 END LIMIT 1",
                (LOCAL_TENANT, user_id, scoped_key, idempotency_key, scoped_key),
            ).fetchone()
            if not existing:
                return False
            return (
                existing["query"] != query.strip()
                or existing["user_id"] != user_id
                or (model_profile is not None and existing["model_profile"] != selected_profile)
                or (max_steps is not None and existing["max_steps"] != max_steps)
            )

    def list_events(self, run_id: str, *, after_seq: int = 0) -> list[dict[str, Any]]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT seq, event, payload_json, created_at FROM run_events "
                "WHERE run_id=? AND tenant_id=? AND seq>? ORDER BY seq",
                (run_id, LOCAL_TENANT, after_seq),
            ).fetchall()
            return [{"seq": r["seq"], "event": r["event"],
                     "payload": json.loads(r["payload_json"]), "created_at": r["created_at"]}
                    for r in rows]

    def _transition(
        self, conn: Any, run_id: str, expect: tuple[str, ...], to_status: str,
        *, worker_id: str | None = None, result: dict[str, Any] | None = None,
        error_code: str | None = None, lease_expires_at: float | None = None,
        increase_attempts: bool = False,
    ) -> bool:
        if not expect or any(to_status not in TRANSITIONS.get(state, set()) for state in expect):
            raise ValueError("invalid status transition")
        if result is not None and to_status not in TERMINAL:
            raise ValueError("results require a terminal status")
        if error_code is not None and to_status not in {"failed", "timeout", "queued"}:
            raise ValueError("error_code requires a failure/retry status")
        if lease_expires_at is not None and to_status != "running":
            raise ValueError("lease requires running status")
        placeholders = ", ".join("?" for _ in expect)
        sql = (
            "UPDATE runs SET status=?, updated_at=?, "
            "worker_id=?, lease_expires_at=CASE WHEN ?='cancelling' "
            "THEN lease_expires_at ELSE ? END, result_json=COALESCE(?, result_json), "
            "error_code=?, attempts=attempts+? "
            f"WHERE run_id=? AND tenant_id=? AND status IN ({placeholders})"
        )
        values: list[Any] = [
            to_status, time.time(), worker_id if to_status in {"running", "cancelling"} else None,
            to_status, lease_expires_at,
            json.dumps(result, ensure_ascii=False) if result is not None else None,
            error_code, int(increase_attempts), run_id, LOCAL_TENANT, *expect,
        ]
        if worker_id is not None and to_status != "running":
            sql += " AND worker_id=?"
            values.append(worker_id)
        if not conn.execute(sql, values).rowcount:
            return False
        self._event(conn, run_id, "status", {"status": to_status})
        return True

    def transition(
        self, run_id: str, *, expect: tuple[str, ...], to_status: str,
        worker_id: str | None = None, result: dict[str, Any] | None = None,
        error_code: str | None = None,
    ) -> bool:
        with self.db.transaction(write=True) as conn:
            return self._transition(conn, run_id, expect, to_status, worker_id=worker_id,
                                    result=result, error_code=error_code)

    def request_cancel(self, run_id: str, *, user_id: str | None = None) -> bool:
        with self.db.transaction(write=True) as conn:
            sql = "SELECT status, worker_id FROM runs WHERE run_id=? AND tenant_id=?"
            values: tuple[Any, ...] = (run_id, LOCAL_TENANT)
            if user_id is not None:
                sql += " AND user_id=?"
                values += (user_id,)
            row = conn.execute(sql, values).fetchone()
            if row is None:
                return False
            if row["status"] in {"queued", "waiting_approval"}:
                return self._transition(conn, run_id, (row["status"],), "cancelled")
            if row["status"] == "running":
                return self._transition(conn, run_id, ("running",), "cancelling",
                                        worker_id=row["worker_id"])
            return row["status"] in {"cancelling", "cancelled"}

    def claim_one(self, worker_id: str, *, lease_s: float = 120) -> dict[str, Any] | None:
        if not worker_id or lease_s <= 0:
            raise ValueError("worker_id and positive lease_s required")
        with self.db.transaction(write=True) as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE tenant_id=? AND status='queued' "
                "ORDER BY created_at, run_id LIMIT 1", (LOCAL_TENANT,),
            ).fetchone()
            if row is None:
                return None
            assert self._transition(conn, row["run_id"], ("queued",), "running",
                                    worker_id=worker_id, lease_expires_at=time.time() + lease_s,
                                    increase_attempts=True)
            job = dict(conn.execute("SELECT * FROM runs WHERE run_id=?", (row["run_id"],)).fetchone())
            job["replay"] = bool(job["replay"])
            raw_opts = job.pop("options_json", None)
            job["options"] = json.loads(raw_opts) if raw_opts else {}
            return job

    def renew_lease(self, run_id: str, worker_id: str, *, lease_s: float = 120) -> bool:
        if lease_s <= 0:
            raise ValueError("lease_s must be positive")
        with self.db.transaction(write=True) as conn:
            return bool(conn.execute(
                "UPDATE runs SET lease_expires_at=?, updated_at=? WHERE run_id=? AND tenant_id=? "
                "AND worker_id=? AND status IN ('running', 'cancelling') "
                "AND lease_expires_at>?",
                (time.time() + lease_s, time.time(), run_id, LOCAL_TENANT, worker_id, time.time()),
            ).rowcount)

    def reclaim_stale(self, *, now: float | None = None) -> int:
        cutoff = time.time() if now is None else now
        with self.db.transaction(write=True) as conn:
            rows = conn.execute(
                "SELECT run_id, status, attempts, max_attempts, worker_id FROM runs "
                "WHERE tenant_id=? AND status IN ('running', 'cancelling') "
                "AND lease_expires_at IS NOT NULL AND lease_expires_at<=?",
                (LOCAL_TENANT, cutoff),
            ).fetchall()
            for row in rows:
                status = ("cancelled" if row["status"] == "cancelling" else
                          "queued" if row["attempts"] < row["max_attempts"] else "failed")
                self._transition(conn, row["run_id"], (row["status"],), status,
                                 worker_id=row["worker_id"],
                                 error_code="WORKER_LOST" if status != "cancelled" else None)
            return len(rows)
