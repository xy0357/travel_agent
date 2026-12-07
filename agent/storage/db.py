"""SQLite run storage and owner-scoped history visibility."""

from __future__ import annotations

import sqlite3
import time
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from agent.paths import data_root, resolve_data_path, resource_root

LOCAL_TENANT = "local"
DEFAULT_DB_PATH = data_root() / "data" / "run_jobs.db"
_SCHEMA = resource_root() / "migrations" / "001_local_sqlite.sql"


def _resolve_db_path(path: str | Path) -> Path:
    if path is DEFAULT_DB_PATH:
        return data_root() / "data" / "run_jobs.db"
    return resolve_data_path(
        path,
        default_relative=Path("data") / "run_jobs.db",
        default_setting=str(DEFAULT_DB_PATH),
    )

# Concurrent ``BEGIN IMMEDIATE`` on a freshly opened WAL connection can report a
# transient SQLITE_READONLY/SQLITE_BUSY on some Windows hosts while the shared
# memory file is initialised. Nothing has been written at that point, so the
# connection is reopened and retried before the failure is surfaced.
_RETRY_DELAYS_S = (0.02, 0.04, 0.08, 0.16, 0.32)
_TRANSIENT_BEGIN_ERRORS = ("readonly database", "database is locked")


def _begin_transaction(path: Path, *, write: bool) -> sqlite3.Connection:
    statement = "BEGIN IMMEDIATE" if write else "BEGIN"
    attempt = 0
    while True:
        conn = sqlite3.connect(path, timeout=5)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute(statement)
            return conn
        except sqlite3.OperationalError as error:
            conn.close()
            message = str(error).casefold()
            if attempt >= len(_RETRY_DELAYS_S) or not any(
                token in message for token in _TRANSIENT_BEGIN_ERRORS
            ):
                raise
            time.sleep(_RETRY_DELAYS_S[attempt])
            attempt += 1


class RunDatabase:
    def __init__(self, path: str | Path = DEFAULT_DB_PATH) -> None:
        self.path = _resolve_db_path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as conn, conn:
            conn.execute("PRAGMA busy_timeout=5000")
            if conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise RuntimeError("run database requires WAL mode")
        with self.transaction(write=True) as conn:
            for statement in _SCHEMA.read_text(encoding="utf-8").split(";"):
                sql = statement.strip()
                if sql:
                    conn.execute(sql)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
            if "model_profile" not in columns:
                conn.execute("ALTER TABLE runs ADD COLUMN model_profile TEXT")
            if "max_steps" not in columns:
                conn.execute("ALTER TABLE runs ADD COLUMN max_steps INTEGER")
            if "options_json" not in columns:
                conn.execute("ALTER TABLE runs ADD COLUMN options_json TEXT")
            if "replay" not in columns:
                conn.execute("ALTER TABLE runs ADD COLUMN replay INTEGER NOT NULL DEFAULT 0")

    @contextmanager
    def transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        conn = _begin_transaction(self.path, write=write)
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()


class HistoryVisibilityStore:
    def __init__(self, path: Path) -> None:
        self.path = resolve_data_path(path, default_relative=Path("data") / "history_visibility.db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_wal_mode()
        with self._transaction(write=True) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS hidden_sessions ("
                "user_id TEXT NOT NULL, session_id TEXT NOT NULL, batch_id TEXT NOT NULL, "
                "PRIMARY KEY(user_id, session_id))"
            )

    def _init_wal_mode(self) -> None:
        attempt = 0
        while True:
            with closing(sqlite3.connect(self.path, timeout=5)) as conn:
                try:
                    conn.execute("PRAGMA busy_timeout=5000")
                    conn.execute("PRAGMA journal_mode=WAL")
                    return
                except sqlite3.OperationalError as error:
                    message = str(error).casefold()
                    if attempt >= len(_RETRY_DELAYS_S) or not any(
                        token in message for token in _TRANSIENT_BEGIN_ERRORS
                    ):
                        raise
                    time.sleep(_RETRY_DELAYS_S[attempt])
                    attempt += 1

    @contextmanager
    def _transaction(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        conn = _begin_transaction(self.path, write=write)
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _ensure_schema(conn: sqlite3.Connection) -> None:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS hidden_sessions ("
            "user_id TEXT NOT NULL, session_id TEXT NOT NULL, batch_id TEXT NOT NULL, "
            "PRIMARY KEY(user_id, session_id))"
        )

    def hidden_sessions(self, user_id: str) -> set[str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return set()
        with self._transaction(write=False) as conn:
            return {row[0] for row in conn.execute(
                "SELECT session_id FROM hidden_sessions WHERE user_id=?", (user_id,)
            )}

    def clear(self, user_id: str, session_ids: list[str]) -> tuple[str | None, int]:
        if not session_ids:
            return None, 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() or self.path.stat().st_size == 0:
            self._init_wal_mode()
        batch_id = uuid.uuid4().hex
        with self._transaction(write=True) as conn:
            self._ensure_schema(conn)
            conn.executemany(
                "INSERT OR IGNORE INTO hidden_sessions VALUES (?, ?, ?)",
                [(user_id, session_id, batch_id) for session_id in session_ids],
            )
            count = conn.execute(
                "SELECT COUNT(*) FROM hidden_sessions WHERE user_id=? AND batch_id=?",
                (user_id, batch_id),
            ).fetchone()[0]
        return (batch_id if count else None), count

    def restore(self, user_id: str, batch_id: str) -> int:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return 0
        with self._transaction(write=True) as conn:
            return conn.execute(
                "DELETE FROM hidden_sessions WHERE user_id=? AND batch_id=?",
                (user_id, batch_id),
            ).rowcount

    def show(self, user_id: str, session_id: str) -> None:
        if self.path.exists() and self.path.stat().st_size > 0:
            with self._transaction(write=True) as conn:
                conn.execute(
                    "DELETE FROM hidden_sessions WHERE user_id=? AND session_id=?",
                    (user_id, session_id),
                )
