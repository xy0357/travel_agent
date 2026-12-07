"""Storage and source-status regression tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from agent.config import settings
from agent.storage import source_status
from agent.storage.db import HistoryVisibilityStore, RunDatabase


def test_history_visibility_store_initializes_table_and_wal_immediately(tmp_path: Path):
    db_path = tmp_path / "visibility.sqlite3"
    store = HistoryVisibilityStore(db_path)

    assert store.hidden_sessions("local-user") == set()
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert "hidden_sessions" in tables


def test_run_database_migrates_legacy_runs_table_inside_immediate_tx(tmp_path: Path):
    db_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE run_sessions (session_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, "
            "user_id TEXT NOT NULL, created_at REAL NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE runs (run_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, "
            "tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, query TEXT NOT NULL, "
            "status TEXT NOT NULL, idempotency_key TEXT, attempts INTEGER NOT NULL DEFAULT 0, "
            "max_attempts INTEGER NOT NULL, worker_id TEXT, lease_expires_at REAL, "
            "result_json TEXT, error_code TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE run_events (run_id TEXT NOT NULL, tenant_id TEXT NOT NULL, "
            "seq INTEGER NOT NULL, event TEXT NOT NULL, payload_json TEXT NOT NULL, "
            "created_at REAL NOT NULL, PRIMARY KEY (run_id, seq))"
        )
    RunDatabase(db_path)
    with sqlite3.connect(db_path) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
        assert {"model_profile", "max_steps", "replay"} <= cols


def test_source_status_initializes_schema_once_per_path(tmp_path: Path, monkeypatch):
    from agent.schemas import ToolSpec

    db_path = tmp_path / "source_status.sqlite3"
    monkeypatch.setattr(settings, "source_status_db_path", str(db_path))
    source_status._INITIALIZED_PATHS.clear()

    ddl_statements: list[str] = []
    real_connect = sqlite3.connect

    class CountingConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, *args):
            if "CREATE TABLE" in sql or "PRAGMA journal_mode" in sql:
                ddl_statements.append(sql.strip().splitlines()[0])
            return self._inner.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(source_status.sqlite3, "connect", lambda *a, **k: CountingConn(real_connect(*a, **k)))
    spec = ToolSpec(
        external_name="rail__get-tickets",
        kind="mcp",
        namespace="rail",
        real_name="get-tickets",
        description="rail",
        parameters={"type": "object"},
        capability="rail",
    )
    cid1 = source_status.record_attempt(spec, {"ok": True})
    source_status.record_content_result(cid1, {"ok": True, "data": [{"code": "G1"}]})
    cid2 = source_status.record_attempt(spec, {"ok": True})
    source_status.record_content_result(cid2, {"ok": True, "data": []})
    assert len(ddl_statements) == 2  # Once for WAL + once for CREATE TABLE on first connection only
