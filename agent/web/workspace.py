"""User-authored trip preparation, separate from generated travel evidence."""

import json
import sqlite3
import threading
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agent.paths import resolve_data_path

_WORKSPACE_INIT_LOCK = threading.Lock()
_INITIALIZED_WORKSPACE_PATHS: set[Path] = set()


def _normalize_names(values: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in values:
        name = raw.strip()
        if not name:
            continue
        if len(name) > 40:
            raise ValueError("companion name exceeds 40 characters")
        if name not in seen:
            seen.add(name)
            cleaned.append(name)
    return cleaned


class WorkspaceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ChecklistItem(WorkspaceModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    label: str = Field(min_length=1, max_length=180)
    done: bool = Field(default=False, strict=True)


class Expense(WorkspaceModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    label: str = Field(min_length=1, max_length=120)
    amount_cents: int = Field(ge=1, le=100_000_000, strict=True)
    category: Literal["交通", "住宿", "餐饮", "门票", "其他"]
    paid_by: str = Field(default="", max_length=40)
    split_among: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("split_among")
    @classmethod
    def clean_split_among(cls, values: list[str]) -> list[str]:
        return _normalize_names(values)


class WishlistItem(WorkspaceModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    name: str = Field(min_length=1, max_length=120)
    category: Literal["sight", "food", "other"] = "sight"
    source_persona: str = Field(default="", max_length=40)
    note: str = Field(default="", max_length=200)


class WorkspaceDocument(WorkspaceModel):
    tasks: list[ChecklistItem] = Field(default_factory=list, max_length=100)
    notes: str = Field(default="", max_length=4000)
    expenses: list[Expense] = Field(default_factory=list, max_length=100)
    companions: list[str] = Field(default_factory=list, max_length=20)
    wishlist: list[WishlistItem] = Field(default_factory=list, max_length=100)

    @field_validator("companions")
    @classmethod
    def clean_companions(cls, values: list[str]) -> list[str]:
        return _normalize_names(values)

    @model_validator(mode="after")
    def unique_ids(self):
        for rows in (self.tasks, self.expenses, self.wishlist):
            if len({row.id for row in rows}) != len(rows):
                raise ValueError("duplicate item ids")
        return self


class WorkspaceUpdate(WorkspaceModel):
    revision: int = Field(ge=0, strict=True)
    document: WorkspaceDocument


class RevisionConflict(Exception):
    pass


class WorkspaceStore:
    def __init__(self, directory: Path):
        resolved_dir = resolve_data_path(directory, default_relative=Path("data"))
        resolved_dir.mkdir(parents=True, exist_ok=True)
        self.path = resolved_dir / "trip_workspace.db"

    def _connect(self):
        resolved = self.path.resolve()
        existed = resolved.exists() and resolved.stat().st_size > 0
        connection = sqlite3.connect(resolved, timeout=5)
        try:
            connection.execute("PRAGMA busy_timeout=5000")
            with _WORKSPACE_INIT_LOCK:
                if not existed or resolved not in _INITIALIZED_WORKSPACE_PATHS:
                    connection.execute("PRAGMA journal_mode=WAL")
                    columns = {
                        row[1] for row in connection.execute("PRAGMA table_info(trip_workspace)")
                    }
                    if columns and "user_id" not in columns:
                        connection.execute("ALTER TABLE trip_workspace RENAME TO trip_workspace_legacy")
                        columns = set()
                    if not columns:
                        connection.execute(
                            "CREATE TABLE IF NOT EXISTS trip_workspace ("
                            "run_id TEXT NOT NULL, user_id TEXT NOT NULL, revision INTEGER NOT NULL, "
                            "document TEXT NOT NULL, updated_at TEXT NOT NULL, "
                            "PRIMARY KEY(run_id, user_id))"
                        )
                        legacy = connection.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trip_workspace_legacy'"
                        ).fetchone()
                        if legacy:
                            connection.execute(
                                "INSERT INTO trip_workspace(run_id,user_id,revision,document,updated_at) "
                                "SELECT run_id,'local-user',revision,document,updated_at FROM trip_workspace_legacy"
                            )
                            connection.execute("DROP TABLE trip_workspace_legacy")
                    connection.commit()
                    _INITIALIZED_WORKSPACE_PATHS.add(resolved)
        except BaseException:
            connection.close()
            raise
        return connection

    def read(self, run_id: str, *, user_id: str = "local-user") -> dict:
        with closing(self._connect()) as connection, connection:
            row = connection.execute(
                "SELECT revision, document, updated_at FROM trip_workspace "
                "WHERE run_id = ? AND user_id = ?", (run_id, user_id)
            ).fetchone()
        if row is None:
            return {"revision": 0, "document": WorkspaceDocument().model_dump(), "updated_at": None}
        return {"revision": row[0], "document": WorkspaceDocument.model_validate_json(row[1]).model_dump(), "updated_at": row[2]}

    def write(
        self, run_id: str, update: WorkspaceUpdate, *, user_id: str = "local-user"
    ) -> dict:
        document = update.document.model_dump()
        updated_at = datetime.now(UTC).isoformat()
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT revision FROM trip_workspace WHERE run_id = ? AND user_id = ?",
                (run_id, user_id),
            ).fetchone()
            current = row[0] if row else 0
            if current != update.revision:
                raise RevisionConflict
            revision = current + 1
            connection.execute(
                "INSERT INTO trip_workspace(run_id,user_id,revision,document,updated_at) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT(run_id,user_id) DO UPDATE SET "
                "revision=excluded.revision,document=excluded.document,updated_at=excluded.updated_at",
                (run_id, user_id, revision, json.dumps(document, ensure_ascii=False), updated_at),
            )
        return {"revision": revision, "document": document, "updated_at": updated_at}


    def migrate_session_key(
        self,
        session_key: str,
        fallback_run_ids: list[str],
        *,
        user_id: str = "local-user",
    ) -> None:
        if not fallback_run_ids:
            return
        with closing(self._connect()) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT 1 FROM trip_workspace WHERE run_id = ? AND user_id = ?",
                (session_key, user_id),
            ).fetchone()
            if existing is not None:
                return
            for candidate_id in fallback_run_ids:
                if not candidate_id or candidate_id == session_key:
                    continue
                row = connection.execute(
                    "SELECT revision, document, updated_at FROM trip_workspace "
                    "WHERE run_id = ? AND user_id = ?",
                    (candidate_id, user_id),
                ).fetchone()
                if row is not None:
                    connection.execute(
                        "INSERT OR IGNORE INTO trip_workspace(run_id,user_id,revision,document,updated_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (session_key, user_id, row[0], row[1], row[2]),
                    )
                    return


def _session_fallback_run_ids(manager, record, user_id: str) -> list[str]:
    candidates: list[str] = [record.run_id]
    seen: set[str] = {record.run_id}
    session_id = record.session_id
    if not session_id:
        return candidates

    if manager.run_service is not None:
        from agent.storage.db import LOCAL_TENANT

        with manager.run_service.db.transaction() as conn:
            rows = conn.execute(
                "SELECT run_id FROM runs WHERE tenant_id = ? AND session_id = ? AND user_id = ? "
                "ORDER BY created_at DESC, rowid DESC",
                (LOCAL_TENANT, session_id, user_id),
            ).fetchall()
        for row in rows:
            run_id = str(row[0])
            if run_id and run_id not in seen:
                seen.add(run_id)
                candidates.append(run_id)
    else:
        manager._hydrate_persisted_runs(limit=None, summary_only=True, user_id=user_id)

    in_memory = sorted(
        (
            item
            for item in manager.records.values()
            if item.session_id == session_id
            and item.user_id == user_id
            and not item.replay
            and item.run_id not in seen
        ),
        key=lambda item: (item.created_at or "", item.run_id),
        reverse=True,
    )
    for item in in_memory:
        seen.add(item.run_id)
        candidates.append(item.run_id)
    return candidates


async def workspace(request):
    import asyncio

    from starlette.responses import JSONResponse

    from agent.web.app import APIError, _json_body, _manager, _route_error
    from agent.web.auth import current_principal, get_owned_run
    from agent.web.projection import _valid_id

    try:
        manager = _manager(request)
        principal = current_principal(request)
        run_id = request.path_params["run_id"]
        if _valid_id(run_id) is not None and run_id not in manager.records and manager.run_service is None:
            manager._hydrate_persisted_runs(user_id=principal.user_id)
        record = get_owned_run(manager, run_id, principal)
        store = WorkspaceStore(manager.trace_dir)
        storage_key = f"session:{record.session_id}" if record.session_id else record.run_id
        if record.session_id:
            fallback_ids = _session_fallback_run_ids(manager, record, principal.user_id)
            await asyncio.to_thread(
                store.migrate_session_key,
                storage_key,
                fallback_ids,
                user_id=principal.user_id,
            )
        if request.method == "GET":
            return JSONResponse(await asyncio.to_thread(
                store.read, storage_key, user_id=principal.user_id
            ))
        if getattr(record, "replay", False):
            raise APIError(409, "REPLAY_READ_ONLY", "回放记录为只读视图，不支持修改。")
        update = WorkspaceUpdate.model_validate(await _json_body(request))
        return JSONResponse(await asyncio.to_thread(
            store.write, storage_key, update, user_id=principal.user_id
        ))
    except RevisionConflict:
        return JSONResponse({"error": {"code": "WORKSPACE_CONFLICT", "message": "其他页面已保存新版本。请先复制当前内容，再重新载入已保存版本。"}}, status_code=409)
    except ValueError:
        return JSONResponse({"error": {"code": "BAD_WORKSPACE", "message": "请检查清单、备注及费用：金额须大于零，每类最多100条，备注最多4000字。"}}, status_code=400)
    except Exception as error:  # noqa: BLE001
        return _route_error(error)
