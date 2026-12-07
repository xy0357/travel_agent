"""本地来源查询状态；只存分类和时间，不存查询内容或凭据。"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from uuid import uuid4

from agent.config import DATA_ROOT, settings
from agent.paths import data_root, resolve_data_path
from agent.schemas import ToolSpec

MAX_ROWS = 500
_DB_LOCK = Lock()
_INITIALIZED_PATHS: set[Path] = set()
_DEFAULT_DATA_ROOT = DATA_ROOT
_DEFAULT_SOURCE_STATUS_DB_SETTING = str(
    (_DEFAULT_DATA_ROOT / "data" / "source_status.sqlite3").resolve()
)


def _resolve_status_db_path() -> Path:
    effective = DATA_ROOT if DATA_ROOT != _DEFAULT_DATA_ROOT else data_root()
    return resolve_data_path(
        settings.source_status_db_path,
        default_relative=Path("data") / "source_status.sqlite3",
        default_setting=_DEFAULT_SOURCE_STATUS_DB_SETTING,
        effective_root=effective,
    )
_ERROR_CATEGORIES = {
    "AUTH_REQUIRED": "auth_required",
    "AUTH_EXPIRED": "auth_required",
    "REDNOTE_AUTH_REQUIRED": "auth_required",
    "REDNOTE_ACCESS_RESTRICTED": "access_restricted",
    "TOOL_TIMEOUT": "timeout",
    "RESEARCH_TIMEOUT": "timeout",
    "MCP_TIMEOUT": "timeout",
    "OPTIONAL_SEARCH_TIMEOUT": "timeout",
    "OPTIONAL_DETAIL_TIMEOUT": "timeout",
    "DIANDIAN_TIMEOUT": "timeout",
}


def _now() -> datetime:
    return datetime.now(UTC)


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    with _DB_LOCK:
        path = _resolve_status_db_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        resolved = path.resolve()
        existed = path.exists() and path.stat().st_size > 0
        connection = sqlite3.connect(path, timeout=5)
        try:
            connection.execute("PRAGMA busy_timeout=5000")
            if not existed or resolved not in _INITIALIZED_PATHS:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS source_tool_status (
                        call_id TEXT PRIMARY KEY,
                        service_id TEXT NOT NULL,
                        capability TEXT NOT NULL,
                        attempted_at TEXT NOT NULL,
                        protocol_status TEXT NOT NULL,
                        content_status TEXT NOT NULL,
                        error_code TEXT,
                        expires_at TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_source_status_latest "
                    "ON source_tool_status(service_id, capability, attempted_at DESC)"
                )
                _INITIALIZED_PATHS.add(resolved)
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()


def _tracked(spec: ToolSpec) -> bool:
    return (
        getattr(spec, "kind", None) == "mcp"
        and bool(getattr(spec, "namespace", None) and getattr(spec, "capability", None))
    ) or getattr(spec, "external_name", None) == "data__diandian_ask"


def _capability(spec: ToolSpec) -> str:
    if spec.external_name == "data__diandian_ask":
        return "diandian_advice"
    if spec.namespace == "rednote" and "search" in spec.real_name:
        return "social_search"
    if spec.namespace == "rednote" and ("content" in spec.real_name or "detail" in spec.real_name):
        return "social_detail"
    return spec.capability[:80]


def record_attempt(
    spec: ToolSpec, envelope: dict, *, call_id: str | None = None,
) -> str | None:
    """Store protocol outcome for an external source call and return its local ID."""
    if not _tracked(spec):
        return None
    call_id = call_id or uuid4().hex
    attempted = _now()
    error = envelope.get("error") if isinstance(envelope.get("error"), dict) else {}
    code = error.get("code")
    category = _ERROR_CATEGORIES.get(code, "failed") if isinstance(code, str) else "failed"
    protocol_status = "success" if envelope.get("ok") is True else category
    content_status = "pending" if protocol_status == "success" else protocol_status
    with _connection() as connection:
        connection.execute(
            """INSERT INTO source_tool_status
               (call_id, service_id, capability, attempted_at, protocol_status,
                content_status, error_code, expires_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                call_id, spec.namespace[:80], _capability(spec),
                attempted.isoformat(), protocol_status, content_status,
                str(code)[:80] if code else None,
                (attempted + timedelta(days=settings.source_status_retention_days)).isoformat(),
            ),
        )
        connection.execute(
            "DELETE FROM source_tool_status WHERE call_id IN "
            "(SELECT call_id FROM source_tool_status ORDER BY attempted_at DESC LIMIT -1 OFFSET ?)",
            (MAX_ROWS,),
        )
    return call_id


def record_content_result(call_id: str | None, envelope: dict) -> None:
    """Record a coarse content outcome without persisting returned content."""
    if not call_id:
        return
    error = envelope.get("error") if isinstance(envelope.get("error"), dict) else {}
    if envelope.get("ok") is not True:
        code = error.get("code")
        status = _ERROR_CATEGORIES.get(code, "failed") if isinstance(code, str) else "failed"
    else:
        data = envelope.get("data")
        empty = data is None or data == "" or data == [] or data == {}
        status = "empty" if empty else "returned"
        code = None
    with _connection() as connection:
        connection.execute(
            "UPDATE source_tool_status SET content_status = ?, error_code = COALESCE(?, error_code) WHERE call_id = ?",
            (status, str(code)[:80] if code else None, call_id),
        )


def latest_statuses(*, now: datetime | None = None) -> dict[str, dict[str, str]]:
    """Return latest non-expired status per service/capability."""
    if not _resolve_status_db_path().exists():
        return {}
    current = (now or _now()).astimezone(UTC).isoformat()
    with _connection() as connection:
        connection.execute("DELETE FROM source_tool_status WHERE expires_at <= ?", (current,))
        rows = connection.execute(
            """SELECT service_id, capability, attempted_at, protocol_status,
                      content_status, error_code
               FROM source_tool_status AS status
               WHERE attempted_at = (
                   SELECT MAX(candidate.attempted_at) FROM source_tool_status AS candidate
                   WHERE candidate.service_id = status.service_id
                     AND candidate.capability = status.capability
               )"""
        ).fetchall()
    return {
        f"{service}:{capability}": {
            "attempted_at": attempted,
            "protocol_status": protocol,
            "content_status": content,
            "error_code": code or "",
        }
        for service, capability, attempted, protocol, content, code in rows
    }
