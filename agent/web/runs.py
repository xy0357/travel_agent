"""运行创建、取消、历史索引与执行状态管理。"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import sqlite3
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, nullcontext, suppress
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError

from agent.llm.ollama import OllamaOutputError
from agent.llm.pricing import (
    estimate_usage_cost_cny,
    is_free_or_local_model,
    load_model_prices,
)
from agent.paths import artifacts_dir, resource_root
from agent.planning.direct_tool import detect_direct_tool_mention
from agent.planning.intent import (
    CITY_RE,
    apply_reply_context,  # noqa: F401
    parse_intent,
    resolve_followup,
    strip_chat_mentions,
)
from agent.planning.requests import (
    destination_mismatch,
    is_retry_request,
    requested_places,  # noqa: F401
)
from agent.runtime.trace import Trace, append_event, mask, replay
from agent.security import redact_sensitive, redact_value
from agent.storage.db import HistoryVisibilityStore
from agent.web.media import _rednote_image_urls
from agent.web.paths import _public_file_ref, _safe_companion_path, _safe_trace_path
from agent.web.projection import (
    LOCAL_USER_ID,
    MAX_ANSWER_CHARS,
    MAX_QUERY_CHARS,
    _load_json_object,
    _now,
    _ProjectedEventReader,
    _public_messages,
    _public_value,
    _read_events,
    _run_error_message,
    _saved_run_error,
    _short_text,
    _valid_id,
)
from agent.web.tool_cards import (
    build_itinerary_diff,
    infer_pending_sections,
    tool_persona,
)

RegistryFactory = Callable[[], Any]


RunAgentFn = Callable[..., Any]


MemoryFactory = Callable[[], Any]


_MISSING = object()


log = logging.getLogger("agent.web.runs")
MAX_PROJECTED_TRACES = 32
MAX_IN_MEMORY_RECORDS = 500
MAX_LATEST_SESSION_RUNS = 2048


def _read_raw_run_start_user_id(path: Path | None) -> str | None:
    """Read raw run_start user_id directly from trace JSONL since projection strips it."""
    if path is None:
        return None
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for _ in range(32):
                line = handle.readline(65_536)
                if not line:
                    break
                if "run_start" not in line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get("event") == "run_start":
                    uid = _valid_id(event.get("user_id"), user=True)
                    if uid is not None:
                        return uid
    except OSError:
        return None
    return None


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _clean_verification_status(raw: Any) -> str | None:
    if isinstance(raw, str):
        text = raw.strip()
        if text:
            return text
    return None


def _read_run_end_verification_status(path: Path | None) -> str | None:
    """Read verification_status from the latest raw trace run_end event."""
    if path is None:
        return None
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(raw_lines):
        if "run_end" not in line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("event") == "run_end":
            return _clean_verification_status(event.get("verification_status"))
    return None


def _read_run_end_error(path: Path | None) -> str | None:
    """Read error_message/error_code from the latest raw trace run_end event."""
    if path is None:
        return None
    try:
        raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(raw_lines):
        if "run_end" not in line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("event") == "run_end":
            return _saved_run_error(event)
    return None


def _infer_verification_status_from_itinerary(
    itinerary: dict[str, Any] | None,
) -> str | None:
    from agent.runtime.finalization import compute_verification_status

    _, verification_status = compute_verification_status(
        itinerary,
        allow_legacy_local_self_arranged=True,
    )
    return verification_status


@dataclass
class RunRecord:
    run_id: str
    query: str
    session_id: str
    user_id: str
    model_profile: str | None = None
    status: str = "queued"
    verification_status: str | None = None
    replay: bool = False
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    ended_at: str | None = None
    answer: str = ""
    itinerary: dict[str, Any] | None = None
    issues: list[str] = field(default_factory=list)
    error: str | None = None
    trace_path: Path | None = None
    messages_path: Path | None = None
    itinerary_path: Path | None = None
    task: asyncio.Task[Any] | None = field(default=None, repr=False)
    cancel_requested: bool = False
    started_monotonic: float | None = field(default=None, repr=False)
    ended_monotonic: float | None = field(default=None, repr=False)
    summary_only: bool = field(default=False, repr=False)
    source_run_id: str | None = None
    reply_to: dict[str, Any] | None = None
    base_query_override: str | None = field(default=None, repr=False)
    previous_itinerary: dict[str, Any] | None = field(default=None, repr=False)
    previous_validation: dict[str, Any] | None = field(default=None, repr=False)
    initial_progress: dict[str, Any] | None = field(default=None, repr=False)
    steer_request: dict[str, Any] | None = field(default=None, repr=False)
    _steer_graceful: asyncio.Event | None = field(default=None, repr=False)
    enrichment_task: asyncio.Task[Any] | None = field(default=None, repr=False)
    background_enrichment: dict[str, Any] | None = field(default=None, repr=False)
    enrichment_spec: dict[str, Any] | None = field(default=None, repr=False)
    skip_memory: bool = False
    deep_research: bool = False


def _sanitize_reply_to(raw: Any) -> dict[str, Any] | None:
    """Validate and bound optional reply quote metadata attached to a user turn."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise APIError(400, "BAD_REPLY_TO", "reply_to 格式不合法")
    bounds = {
        "call_id": 80,
        "tool": 80,
        "persona": 40,
        "summary": 300,
        "item_label": 160,
        "card_type": 40,
    }
    cleaned: dict[str, Any] = {}
    for key, limit in bounds.items():
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            cleaned[key] = _short_text(val.strip(), limit)
    return cleaned or None


def _accepts_steer_check(fn: Any) -> bool:
    try:
        return "steer_check" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


class APIError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _failure_stage(error: Exception) -> str:
    """Name the failing layer so traces never merge network, service and model faults."""
    if getattr(error, "llm_failure_stage", None) == "llm_stream":
        return "llm_stream"
    if isinstance(error, APITimeoutError):
        return "llm_timeout"
    if isinstance(error, APIConnectionError):
        return "llm_connection"
    if isinstance(error, APIStatusError):
        return "llm_service"
    if isinstance(error, OllamaOutputError):
        return "llm_output"
    return type(error).__name__


def _failure_frames(error: Exception) -> list[dict[str, Any]]:
    """Record project code locations without exception text or local variables."""
    roots = [Path(__file__).resolve().parents[2]]
    res_root = resource_root()
    if res_root not in roots:
        roots.append(res_root)
    frames = []
    tb = error.__traceback__
    while tb is not None:
        raw_path = Path(tb.tb_frame.f_code.co_filename)
        rel_path: Path | None = None
        if not raw_path.is_absolute():
            parts = tuple(p for p in raw_path.parts if p != ".")
            if parts and parts[0] == "agent":
                rel_path = Path(*parts)
        else:
            resolved = raw_path.resolve()
            for root in roots:
                try:
                    rel_path = resolved.relative_to(root)
                    break
                except ValueError:
                    continue
        if rel_path is not None and rel_path.parts and rel_path.parts[0] == "agent":
            frames.append({"file": rel_path.as_posix(), "line": tb.tb_lineno,
                           "function": tb.tb_frame.f_code.co_name})
        tb = tb.tb_next
    return frames[-12:]


def _is_reusable_tool_enabled(
    tool_name: str, cfg_settings: Any, disabled_mcp: set[str]
) -> bool:
    from agent.runtime.execution_context import is_reusable_tool_enabled

    return is_reusable_tool_enabled(tool_name, cfg_settings, disabled_mcp)


def _destination_context(query: str, itinerary: dict[str, Any] | None) -> tuple[str, str | None]:
    destination = ""
    if isinstance(itinerary, dict):
        summary = itinerary.get("request_summary") or {}
        if isinstance(summary, dict):
            destination = str(summary.get("destination") or "")
    if not destination:
        destinations = list(dict.fromkeys(CITY_RE.findall(query)))
        destination = destinations[-1] if destinations else ""
    return destination, destination_mismatch(query, destination) if itinerary else None


def _title_from_memory_summary(summary: Any) -> str:
    if not isinstance(summary, str) or not summary.strip():
        return ""
    raw = summary.strip()
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        text = str(parsed.get("goal") or parsed.get("episode") or "").strip()
        if text:
            return _short_text(strip_chat_mentions(text), 80)
    return _short_text(strip_chat_mentions(raw), 80)


def _clean_session_title(query: str, *, destination: str = "") -> str:
    cleaned = strip_chat_mentions(query or "").strip()
    if cleaned:
        return _short_text(cleaned, 120)
    if destination:
        return _short_text(f"{destination} 行程", 120)
    return _short_text(query or "", 120)


def _append_background_evidence_message(
    messages_path: Path | None,
    trace_dir: Path,
    call_id: str,
    tool_name: str,
    args: dict[str, Any],
    envelope: dict[str, Any],
) -> None:
    """Safely append one sanitized background discovery pair to persisted messages."""
    if messages_path is None or not messages_path.is_file():
        return
    try:
        resolved = messages_path.resolve()
        resolved.relative_to(trace_dir.resolve())
        raw_list = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return
    if not isinstance(raw_list, list):
        return
    from agent.integrations.diandian import public_detail_result

    sanitized_env = (
        public_detail_result(envelope)
        if tool_name.startswith("rednote__") or tool_name == "data__diandian_ask"
        else envelope
    )
    raw_list.extend(
        (
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": mask(json.dumps(sanitized_env, ensure_ascii=False, default=str)),
            },
        )
    )
    try:
        _atomic_write_text(
            resolved,
            mask(json.dumps(raw_list, ensure_ascii=False, indent=2, default=str)),
        )
    except OSError:
        return


class RunManager:
    """Owns web-visible run state and one lazily-created tool registry."""

    def __init__(
        self,
        *,
        trace_dir: str | Path = "runs",
        registry_factory: RegistryFactory | None = None,
        run_agent_fn: RunAgentFn | None = None,
        memory_factory: MemoryFactory | None = None,
        llm: Any = None,
        default_model: str | None = None,
        run_service: Any = None,
        repair_enabled: bool = True,
        auth_mode: str = "private",
    ) -> None:
        self.trace_dir = Path(trace_dir).resolve()
        self.history = HistoryVisibilityStore(self.trace_dir / "history_visibility.db")
        self.registry_factory = registry_factory or _default_registry_factory
        self.run_agent_fn = run_agent_fn or _default_run_agent
        self.memory_factory = memory_factory or _default_memory_factory
        self.llm = llm
        self.default_model = default_model
        self.run_service = run_service
        self.repair_enabled = repair_enabled
        self.auth_mode = auth_mode
        self.records: dict[str, RunRecord] = {}
        self._event_readers: OrderedDict[Path, _ProjectedEventReader] = OrderedDict()
        self._registry: Any = None
        self._gateway: Any = None
        self._closing_gateways: dict[int, Any] = {}
        self._latest_session_run: dict[str, str] = {}
        self._registry_dirty = False
        self._registry_borrows = 0
        self._registry_lock = asyncio.Lock()
        self._memory: Any = _MISSING
        self._memory_lock = asyncio.Lock()
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self.research_locks: dict[str, asyncio.Lock] = {}
        self._steer_locks: dict[str, asyncio.Lock] = {}

    def _steer_lock(self, key: str) -> asyncio.Lock:
        lock = self._steer_locks.get(key)
        if lock is None:
            if len(self._steer_locks) >= 2048:
                stale = [k for k, v in self._steer_locks.items() if not v.locked()]
                for k in stale[:512]:
                    self._steer_locks.pop(k, None)
            lock = asyncio.Lock()
            self._steer_locks[key] = lock
        return lock

    def _set_latest_session_run(self, key: str, value: str | None) -> None:
        if value is None:
            self._latest_session_run.pop(key, None)
            return
        self._latest_session_run.pop(key, None)
        self._latest_session_run[key] = value
        while len(self._latest_session_run) > MAX_LATEST_SESSION_RUNS:
            oldest = next(iter(self._latest_session_run), None)
            if oldest is None:
                break
            self._latest_session_run.pop(oldest, None)

    def service_status(self) -> list[dict[str, Any]]:
        reader = getattr(self._gateway, "server_status", None)
        return reader() if callable(reader) else []

    def _is_active_record(
        self, record: RunRecord, *, ignore_task: asyncio.Task[Any] | None = None
    ) -> bool:
        if self.run_service is None and record.status in {
            "queued",
            "running",
            "cancelling",
            "waiting_approval",
        }:
            return True
        if record.task is not None and record.task is not ignore_task and not record.task.done():
            return True
        return bool(
            record.enrichment_task is not None
            and record.enrichment_task is not ignore_task
            and not record.enrichment_task.done()
        )

    def _has_active_records(
        self,
        *,
        exclude_run_id: str | None = None,
        ignore_task: asyncio.Task[Any] | None = None,
    ) -> bool:
        if self._registry_borrows > 0:
            return True
        if any(task is not ignore_task and not task.done() for task in self._background_tasks):
            return True
        return any(
            item.run_id != exclude_run_id and self._is_active_record(item, ignore_task=ignore_task)
            for item in self.records.values()
        )

    def _prune_records(self, *, protect_run_ids: set[str] | None = None) -> None:
        excess = len(self.records) - MAX_IN_MEMORY_RECORDS
        if excess <= 0:
            return
        protected = protect_run_ids or set()
        candidates = [
            (record.created_at or "", idx, run_id)
            for idx, (run_id, record) in enumerate(self.records.items())
            if run_id not in protected
            and not self._is_active_record(record)
            and record.status not in {"queued", "running", "cancelling", "waiting_approval"}
        ]
        if not candidates:
            return
        candidates.sort()
        for _, _, run_id in candidates[:excess]:
            self.records.pop(run_id, None)
            lock = self.research_locks.get(run_id)
            if lock is not None and not lock.locked():
                self.research_locks.pop(run_id, None)

    def _store_record(
        self, record: RunRecord, *, protect_run_ids: set[str] | None = None
    ) -> None:
        self.records[record.run_id] = record
        protected = {record.run_id, *(protect_run_ids or ())}
        self._prune_records(protect_run_ids=protected)

    def _research_lock(self, run_id: str) -> asyncio.Lock:
        lock = self.research_locks.get(run_id)
        if lock is not None:
            return lock
        if len(self.research_locks) >= MAX_IN_MEMORY_RECORDS:
            for stale_id, stale_lock in list(self.research_locks.items()):
                if stale_id not in self.records and not stale_lock.locked():
                    self.research_locks.pop(stale_id, None)
            if len(self.research_locks) >= MAX_IN_MEMORY_RECORDS:
                for stale_id, stale_lock in list(self.research_locks.items()):
                    if not stale_lock.locked():
                        self.research_locks.pop(stale_id, None)
                        if len(self.research_locks) < MAX_IN_MEMORY_RECORDS:
                            break
        lock = asyncio.Lock()
        self.research_locks[run_id] = lock
        return lock

    async def _close_gateway(self, gateway: Any, *, label: str = "gateway reset") -> None:
        if gateway is None:
            return
        gw_id = id(gateway)
        self._closing_gateways[gw_id] = gateway
        try:
            await gateway.__aexit__(None, None, None)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - best-effort hot reload cleanup
            log.debug("%s failed: %s", label, error)
            self._closing_gateways.pop(gw_id, None)
        else:
            self._closing_gateways.pop(gw_id, None)

    async def reset_registry(self, *, ignore_current_task: bool = False) -> bool:
        """Close the cached tool registry/gateway so updated user settings take effect cleanly."""
        from agent.llm.router import aclose_routers, pop_idle_retired_routers

        current_task = asyncio.current_task() if ignore_current_task else None
        retired: list[Any] = []
        async with self._registry_lock:
            if self._has_active_records(ignore_task=current_task) or self._registry_borrows > 0:
                self._registry_dirty = True
                return False
            gateway = self._gateway
            self._registry = None
            self._gateway = None
            self._registry_dirty = False
            await self._close_gateway(gateway, label="gateway reset")
            if not self._has_active_records(ignore_task=current_task):
                retired = pop_idle_retired_routers()
        if retired:
            await aclose_routers(retired)
        return True

    async def _build_locked_registry(self) -> Any:
        if self.registry_factory is _default_registry_factory:
            value = await _default_registry_factory(auth_mode=self.auth_mode)
        else:
            value = self.registry_factory()
            value = await value if inspect.isawaitable(value) else value
        if isinstance(value, tuple) and len(value) == 2:
            self._registry, self._gateway = value
        else:
            self._registry = value
        self._registry_dirty = False
        return self._registry

    async def _ensure_registry(self, *, exclude_run_id: str | None = None) -> Any:
        from agent.llm.router import aclose_routers, pop_idle_retired_routers

        current_task = asyncio.current_task()
        retired: list[Any] = []
        reuse_existing = False
        async with self._registry_lock:
            if (
                self._registry_dirty
                and self._registry is not None
                and not self._has_active_records(exclude_run_id=exclude_run_id, ignore_task=current_task)
            ):
                gateway = self._gateway
                self._registry = None
                self._gateway = None
                self._registry_dirty = False
                await self._close_gateway(gateway, label="gateway dirty reset")
                if not self._has_active_records(exclude_run_id=exclude_run_id, ignore_task=current_task):
                    retired = pop_idle_retired_routers()
            reuse_existing = self._registry is not None
            if not reuse_existing:
                await self._build_locked_registry()
            registry = self._registry
        if retired:
            await aclose_routers(retired)
        if reuse_existing and (refresh := getattr(registry, "refresh_discovery", None)):
            await refresh()
        return registry

    @asynccontextmanager
    async def borrow_registry(self, *, exclude_run_id: str | None = None) -> AsyncIterator[Any]:
        """Borrow the shared registry so concurrent dirty resets wait until usage completes."""
        from agent.llm.router import (
            aclose_routers,
            has_retired_routers,
            pop_idle_retired_routers,
        )

        current_task = asyncio.current_task()
        retired: list[Any] = []
        acquired_borrow = False
        try:
            async with self._registry_lock:
                if (
                    self._registry_dirty
                    and self._registry is not None
                    and not self._has_active_records(exclude_run_id=exclude_run_id, ignore_task=current_task)
                ):
                    gateway = self._gateway
                    self._registry = None
                    self._gateway = None
                    self._registry_dirty = False
                    await self._close_gateway(gateway, label="gateway dirty reset")
                    if not self._has_active_records(exclude_run_id=exclude_run_id, ignore_task=current_task):
                        retired = pop_idle_retired_routers()
                reuse_existing = self._registry is not None
                if not reuse_existing:
                    await self._build_locked_registry()
                registry = self._registry
                self._registry_borrows += 1
                acquired_borrow = True
            if retired:
                await aclose_routers(retired)
            if reuse_existing and (refresh := getattr(registry, "refresh_discovery", None)):
                await refresh()
            yield registry
        finally:
            if acquired_borrow:
                self._registry_borrows = max(0, self._registry_borrows - 1)
            if (self._registry_dirty or has_retired_routers()) and self._registry_borrows == 0:
                try:
                    await self.reset_registry(ignore_current_task=True)
                except asyncio.CancelledError:
                    pass

    async def _ensure_memory(self) -> Any:
        if self._memory is not _MISSING:
            return self._memory
        async with self._memory_lock:
            if self._memory is _MISSING:
                value = self.memory_factory()
                self._memory = await value if inspect.isawaitable(value) else value
        return self._memory

    def _latest_session_itinerary(
        self, session_id: str, user_id: str
    ) -> dict[str, Any] | None:
        source = self._latest_session_itinerary_record(session_id, user_id)
        return source.itinerary if source is not None else None

    def _latest_session_itinerary_record(self, session_id: str, user_id: str) -> RunRecord | None:
        if not session_id:
            return None
        if self.run_service is not None and hasattr(self.run_service, "db"):
            self._hydrate_persisted_runs(limit=None, user_id=user_id, session_id=session_id)
        elif self.run_service is None:
            self._hydrate_persisted_runs(limit=None, summary_only=True, user_id=user_id)
        candidates = [
            item
            for item in self.records.values()
            if item.session_id == session_id
            and item.user_id == user_id
            and not item.replay
        ]
        candidates.sort(key=lambda item: item.created_at, reverse=True)
        for item in candidates:
            if isinstance(item.itinerary, dict) and item.itinerary.get("days"):
                return item
            if self.run_service is None:
                it_path = item.itinerary_path or (
                    _safe_companion_path(item.trace_path, self.trace_dir, ".itinerary.json")
                    if item.trace_path is not None
                    else None
                )
                if it_path is not None and it_path.is_file():
                    loaded = _load_json_object(it_path)
                    if isinstance(loaded, dict) and loaded.get("days"):
                        if item.summary_only:
                            with suppress(APIError):
                                return self.get(item.run_id, user_id=user_id)
                        item.itinerary_path = it_path
                        item.itinerary = loaded
                        return item
        return None

    @staticmethod
    def _version_validation(record: RunRecord) -> dict[str, Any]:
        return {
            "answer": record.answer,
            "issues": list(record.issues),
            "verification_status": record.verification_status
            or _infer_verification_status_from_itinerary(record.itinerary),
        }

    def _latest_session_evidence(
        self,
        session_id: str,
        user_id: str,
        *,
        exclude_run_id: str | None = None,
        target_destination: str | None = None,
    ) -> dict[str, Any] | None:
        if not session_id:
            return None
        from agent.runtime.execution_context import collect_reusable_session_evidence

        if self.run_service is not None and hasattr(self.run_service, "db"):
            self._hydrate_persisted_runs(
                limit=20, summary_only=True, user_id=user_id, session_id=session_id
            )
        return collect_reusable_session_evidence(
            self.records.values(),
            trace_dir=self.trace_dir,
            session_id=session_id,
            user_id=user_id,
            exclude_run_id=exclude_run_id,
            target_destination=target_destination,
            load_itinerary_fallback=(self.run_service is None),
            request_query_resolver=self._request_query,
        )

    async def create(
        self,
        payload: dict[str, Any],
        *,
        user_id: str = LOCAL_USER_ID,
        base_query_override: str | None = None,
        previous_itinerary: dict[str, Any] | None = None,
        previous_validation: dict[str, Any] | None = None,
        initial_progress: dict[str, Any] | None = None,
    ) -> RunRecord:
        if not isinstance(payload, dict):
            raise APIError(400, "BAD_REQUEST", "请求体必须是 JSON 对象")
        if _valid_id(user_id, user=True) is None:
            raise APIError(401, "AUTH_REQUIRED", "当前身份无效。")

        replay_ref = payload.get("replay") or payload.get("trace_ref")
        if replay_ref is not None:
            if self.auth_mode == "public":
                raise APIError(404, "TRACE_NOT_FOUND", "找不到可回放的运行。")
            return self._create_replay(str(replay_ref), user_id=user_id)

        # ``message``/``sessionId`` are accepted for the browser adapter while
        # the snake_case names remain the canonical HTTP contract.
        query = payload.get("query", payload.get("message"))
        if not isinstance(query, str) or not query.strip():
            raise APIError(400, "BAD_QUERY", "query 不能为空")
        query = query.strip()
        if len(query) > MAX_QUERY_CHARS:
            raise APIError(
                400, "QUERY_TOO_LONG", f"query 最多 {MAX_QUERY_CHARS} 个字符"
            )
        reply_to = _sanitize_reply_to(payload.get("reply_to"))

        supplied_ids = [payload[name] for name in ("session_id", "sessionId") if name in payload]
        if any(_valid_id(value) is None for value in supplied_ids):
            raise APIError(400, "BAD_SESSION_ID", "session_id 格式不合法")
        session_id = supplied_ids[0] if supplied_ids else uuid.uuid4().hex[:12]
        retry_run_id = payload.get("retry_run_id")
        if is_retry_request(query):
            self._hydrate_persisted_runs(limit=None, user_id=user_id)
            if retry_run_id is not None:
                source = self.get(str(retry_run_id), user_id=user_id)
                if source.session_id != session_id:
                    raise APIError(400, "BAD_RETRY_RUN", "只能重试当前会话中的请求")
                query = self._request_query(source)
            else:
                source = self._previous_request(session_id, user_id)
                query = source.query if source else query
            if is_retry_request(query):
                raise APIError(
                    409,
                    "RETRY_REQUEST_NOT_FOUND",
                    "当前会话没有可重试的原需求，请先说明目的地和旅行要求",
                )
        if "model" in payload:
            raise APIError(400, "BAD_MODEL", "请使用 model_profile 选择允许的模型档案")
        from agent.config import active_auth_mode
        from agent.llm.router import get_router

        auth_token = active_auth_mode.set(self.auth_mode)  # type: ignore[arg-type]
        try:
            router = get_router()
            model_profile = payload.get("model_profile", router.default_profile)
            if not isinstance(model_profile, str) or model_profile not in router.profiles:
                raise APIError(400, "BAD_MODEL_PROFILE", "未知模型档案")
            if not getattr(router.profiles[model_profile], "enabled", True):
                raise APIError(400, "BAD_MODEL_PROFILE", "所选模型档案已停用")
            direct_mention = detect_direct_tool_mention(query, reply_to)
            if self.run_agent_fn is _default_run_agent and self.llm is None and direct_mention is None:
                from agent.errors import ConfigError

                try:
                    validator = getattr(router, "validate_profile_configured", None)
                    if callable(validator):
                        validator(profile_id=model_profile)
                    else:
                        router.pick(profile_id=model_profile)
                except ConfigError as error:
                    raise APIError(400, "MODEL_NOT_CONFIGURED", str(error)) from error
            max_steps = payload.get("max_steps")
            if max_steps is not None and (
                isinstance(max_steps, bool)
                or not isinstance(max_steps, int)
                or not 1 <= max_steps <= 50
            ):
                raise APIError(400, "BAD_MAX_STEPS", "max_steps 必须是 1 到 50 的整数")

            if previous_itinerary is None and session_id and direct_mention is None:
                source = self._latest_session_itinerary_record(session_id, user_id)
                if source is not None:
                    previous_itinerary = source.itinerary
                    previous_validation = self._version_validation(source)

            if self.run_service is not None:
                key = payload.get("idempotency_key")
                if key is not None and (
                    not isinstance(key, str) or not key or len(key) > 128
                ):
                    raise APIError(400, "BAD_IDEMPOTENCY_KEY", "idempotency_key 格式不合法")
                skip_memory = bool(payload.get("skip_memory", False))
                deep_research = bool(payload.get("deep_research", False))
                service_kwargs: dict[str, Any] = {
                    "session_id": session_id,
                    "user_id": user_id,
                    "idempotency_key": key,
                    "model_profile": model_profile,
                    "max_steps": max_steps,
                }
                optional_args: dict[str, Any] = {}
                if reply_to is not None:
                    optional_args["reply_to"] = reply_to
                if skip_memory:
                    optional_args["skip_memory"] = True
                if deep_research:
                    optional_args["deep_research"] = True
                if base_query_override is not None:
                    optional_args["base_query_override"] = base_query_override
                if previous_itinerary is not None:
                    optional_args["previous_itinerary"] = previous_itinerary
                if previous_validation is not None:
                    optional_args["previous_validation"] = redact_value(previous_validation)
                if initial_progress is not None:
                    optional_args["initial_progress"] = initial_progress
                try:
                    sig_params = inspect.signature(self.run_service.create).parameters
                    accepts_var_kw = any(
                        param.kind == inspect.Parameter.VAR_KEYWORD
                        for param in sig_params.values()
                    )
                    if optional_args and (accepts_var_kw or "options" in sig_params):
                        service_kwargs["options"] = dict(optional_args)
                    for opt_name, opt_val in optional_args.items():
                        if accepts_var_kw or opt_name in sig_params:
                            service_kwargs[opt_name] = opt_val
                except (TypeError, ValueError):
                    pass
                try:
                    ref = self.run_service.create(query, **service_kwargs)
                except ValueError:
                    raise APIError(409, "RUN_CONFLICT", "请求与已有运行冲突，请刷新后重试。") from None
                self.history.show(user_id, ref.session_id)
                record = self.get(ref.run_id, user_id=user_id)
                if record.session_id:
                    self._set_latest_session_run(f"{user_id}:{record.session_id}", record.run_id)
                if not getattr(ref, "duplicate", False):
                    if reply_to is not None:
                        record.reply_to = reply_to
                    record.skip_memory = skip_memory
                    record.deep_research = deep_research
                    if base_query_override is not None:
                        record.base_query_override = base_query_override
                    if previous_itinerary is not None:
                        record.previous_itinerary = previous_itinerary
                        record.previous_validation = previous_validation
                    if initial_progress is not None:
                        record.initial_progress = initial_progress
                return record
        finally:
            active_auth_mode.reset(auth_token)
        run_id = uuid.uuid4().hex[:12]
        skip_memory = bool(payload.get("skip_memory", False))
        deep_research = bool(payload.get("deep_research", False))
        record = RunRecord(
            run_id,
            query,
            session_id,
            user_id,
            model_profile,
            reply_to=reply_to,
            base_query_override=base_query_override,
            previous_itinerary=previous_itinerary,
            previous_validation=previous_validation,
            initial_progress=initial_progress,
            skip_memory=skip_memory,
            deep_research=deep_research,
        )
        record.trace_path = self._owned_path(record, "jsonl")
        self.history.show(user_id, session_id)
        if session_id:
            self._set_latest_session_run(f"{user_id}:{session_id}", run_id)
        self._store_record(record)
        record.task = asyncio.create_task(self._execute(record, max_steps=max_steps))
        return record

    def _trace_owner(
        self, source_run_id: str, path: Path, events: list[dict[str, Any]]
    ) -> str:
        if self.run_service is not None:
            row = self.run_service.get(source_run_id)
            if row is not None and _valid_id(row.get("user_id"), user=True) is not None:
                return str(row["user_id"])
        existing = self.records.get(source_run_id)
        if existing is not None and _valid_id(existing.user_id, user=True) is not None:
            return existing.user_id
        owner_file = _safe_companion_path(path, self.trace_dir, ".owner")
        if owner_file is not None:
            try:
                raw_owner = owner_file.read_text(encoding="utf-8").strip()
            except OSError:
                raw_owner = ""
            if _valid_id(raw_owner, user=True) is not None:
                return raw_owner
        start = next((event for event in events if event.get("event") == "run_start"), {})
        if _valid_id(start.get("user_id"), user=True) is not None:
            return str(start["user_id"])
        raw_owner = _read_raw_run_start_user_id(path)
        if raw_owner is not None:
            return raw_owner
        return LOCAL_USER_ID

    def _create_replay(
        self,
        reference: str,
        *,
        user_id: str = LOCAL_USER_ID,
        _skip_owner_check: bool = False,
        _store: bool = True,
    ) -> RunRecord:
        try:
            path = _safe_trace_path(self.trace_dir, reference)
        except ValueError as error:
            raise APIError(400, "BAD_TRACE_REF", str(error)) from error
        if not path.is_file():
            raise APIError(404, "TRACE_NOT_FOUND", "找不到可回放的 trace")
        events = _read_events(path)
        if not events or not any(event.get("event") == "run_start" for event in events):
            raise APIError(422, "INVALID_TRACE", "trace 为空或格式无效")
        source_run_id = next(
            (
                str(event["run_id"])
                for event in events
                if _valid_id(event.get("run_id"))
            ),
            path.stem,
        )
        owner_id = self._trace_owner(source_run_id, path, events)
        if not _skip_owner_check and owner_id != user_id:
            raise APIError(404, "TRACE_NOT_FOUND", "找不到可回放的 trace")
        run_id = uuid.uuid4().hex[:12]
        start = next(
            (event for event in events if event.get("event") == "run_start"), {}
        )
        end = next(
            (event for event in reversed(events) if event.get("event") == "run_end"), {}
        )
        itinerary_path = _safe_companion_path(path, self.trace_dir, ".itinerary.json")
        messages_path = _safe_companion_path(path, self.trace_dir, ".messages.json")
        itinerary = _load_json_object(itinerary_path)
        messages = _public_messages(messages_path)
        answer = str(itinerary.get("answer") or "") if itinerary else ""
        if not answer:
            answer = next(
                (
                    message["content"]
                    for message in reversed(messages)
                    if message.get("role") == "assistant" and message.get("content")
                ),
                "",
            )
        validated = next(
            (
                event
                for event in reversed(events)
                if event.get("event") == "output_validated"
            ),
            {},
        )
        raw_issues = validated.get("issues")
        issues = (
            [str(item) for item in raw_issues if isinstance(item, (str, int, float))]
            if isinstance(raw_issues, list)
            else []
        )
        if not issues and itinerary and isinstance(itinerary.get("issues"), list):
            issues = [str(item) for item in itinerary["issues"]]
        if not start.get("query"):
            start = {
                **start,
                "query": next(
                    (
                        message["content"]
                        for message in messages
                        if message.get("role") == "user" and message.get("content")
                    ),
                    "",
                ),
            }
        status = str(end.get("status") or "replayed")
        saved_validation = _load_json_object(_safe_companion_path(path, self.trace_dir, ".itinerary.validation.json"))
        verification_status = _clean_verification_status(
            (saved_validation or {}).get("verification_status") or end.get("verification_status")
        ) or _read_run_end_verification_status(path)
        if saved_validation is not None:
            answer = str(saved_validation.get("answer") or answer)
            if isinstance(saved_validation.get("issues"), list):
                issues = [str(item) for item in saved_validation["issues"]]
        if verification_status is None and status == "submitted":
            verification_status = _infer_verification_status_from_itinerary(itinerary)
        record = RunRecord(
            run_id=run_id,
            query=_short_text(start.get("query", ""), MAX_QUERY_CHARS),
            session_id="",
            user_id=user_id,
            model_profile=start.get("model_profile")
            if isinstance(start.get("model_profile"), str)
            else None,
            status=status,
            verification_status=verification_status,
            replay=True,
            source_run_id=source_run_id,
            started_at=start.get("ts"),
            ended_at=end.get("ts"),
            answer=answer,
            error=_saved_run_error(end),
            itinerary=itinerary,
            issues=issues,
            trace_path=path,
            messages_path=messages_path,
            itinerary_path=itinerary_path if itinerary else None,
        )
        if not _store:
            return record
        protected_ids = {run_id}
        if source_run_id not in self.records:
            original = self._trace_summary(path)
            if original is not None and original.user_id == user_id:
                protected_ids.add(original.run_id)
                self._store_record(original, protect_run_ids=protected_ids)
        self._store_record(record, protect_run_ids=protected_ids)
        return record

    def _trace_summary(
        self, path: Path, *, expected_user_id: str | None = None
    ) -> RunRecord | None:
        """Read session metadata; load messages only for legacy traces without a query."""
        try:
            path = _safe_trace_path(self.trace_dir, f"{self.trace_dir.name}/{path.name}")
            events = _read_events(path)
        except (OSError, ValueError):
            return None
        start = next((event for event in events if event.get("event") == "run_start"), None)
        if start is None:
            return None
        run_id = next((str(event["run_id"]) for event in events if _valid_id(event.get("run_id"))), path.stem)
        if run_id in self.records:
            return None
        end = next((event for event in reversed(events) if event.get("event") == "run_end"), {})
        saved_validation = _load_json_object(_safe_companion_path(path, self.trace_dir, ".itinerary.validation.json"))
        verification_status = _clean_verification_status(
            (saved_validation or {}).get("verification_status") or end.get("verification_status")
        ) or _read_run_end_verification_status(path)
        session = next((event["session_id"] for event in events
                        if event.get("event") in {"memory_loaded", "memory_persisted", "run_start"}
                        and _valid_id(event.get("session_id"))), "")
        query = start.get("query")
        if not query:
            messages = _public_messages(_safe_companion_path(path, self.trace_dir, ".messages.json"))
            query = next((item["content"] for item in messages if item["role"] == "user"), "")
        started = start.get("ts")
        owner_id = self._trace_owner(run_id, path, events)
        if expected_user_id is not None and owner_id != expected_user_id:
            return None
        return RunRecord(
            run_id=run_id, query=_short_text(query or "", MAX_QUERY_CHARS),
            session_id=str(session), user_id=owner_id,
            model_profile=start.get("model_profile") if isinstance(start.get("model_profile"), str) else None,
            status=str(end.get("status") or "replayed"),
            verification_status=verification_status,
            started_at=started,
            ended_at=end.get("ts"), created_at=started or _now(), trace_path=path,
            summary_only=True,
        )

    def _restore_trace_record(
        self, path: Path, *, expected_user_id: str | None = None
    ) -> RunRecord:
        safe_path = _safe_trace_path(self.trace_dir, f"{self.trace_dir.name}/{path.name}")
        events = _read_events(safe_path)
        source_run_id = next(
            (
                str(event["run_id"])
                for event in events
                if _valid_id(event.get("run_id"))
            ),
            safe_path.stem,
        )
        owner_id = self._trace_owner(source_run_id, safe_path, events)
        if expected_user_id is not None and owner_id != expected_user_id:
            raise APIError(404, "RUN_NOT_FOUND", "找不到该运行")
        record = self._create_replay(
            f"{self.trace_dir.name}/{safe_path.name}",
            user_id=owner_id,
            _skip_owner_check=True,
            _store=False,
        )
        record.run_id = record.source_run_id or safe_path.stem
        record.source_run_id = None
        events = self.public_events(record)
        session_event = next(
            (event for event in events if event.get("event") in {"memory_loaded", "memory_persisted", "run_start"}
             and _valid_id(event.get("session_id"))), None,
        )
        record.session_id = str(session_event["session_id"]) if session_event else ""
        reply_event = next(
            (
                event
                for event in events
                if event.get("event") in {"steer_received", "run_start"}
                and isinstance(event.get("reply_to"), dict)
            ),
            None,
        )
        if reply_event is not None:
            record.reply_to = dict(reply_event["reply_to"])
        record.replay = False
        record.created_at = record.started_at or record.created_at
        self._store_record(record)
        return record

    def _hydrate_persisted_runs(
        self,
        *,
        limit: int | None = 200,
        summary_only: bool = False,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        """Index completed server-owned traces for a fresh web process."""

        if self.run_service is not None:
            from agent.storage.db import LOCAL_TENANT

            sql = "SELECT run_id FROM runs WHERE tenant_id=?"
            params: list[Any] = [LOCAL_TENANT]
            if user_id is not None:
                sql += " AND user_id=?"
                params.append(user_id)
            if session_id is not None:
                sql += " AND session_id=?"
                params.append(session_id)
            sql += " ORDER BY created_at DESC"
            if limit is not None:
                sql += " LIMIT ?"
                params.append(max(1, int(limit)))
            with self.run_service.db.transaction() as conn:
                ids = [row[0] for row in conn.execute(sql, tuple(params))]
            for run_id in ids:
                self.get(run_id, user_id=user_id)
            return
        if self.auth_mode == "public":
            return
        if not self.trace_dir.is_dir():
            return
        try:
            paths = sorted(
                self.trace_dir.glob("*.jsonl"),
                key=lambda item: item.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            return
        summaries_by_path = {
            record.trace_path: record for record in self.records.values()
            if record.summary_only and record.trace_path is not None
        }
        for path in paths[:limit]:
            run_id = path.stem
            existing = self.records.get(run_id) or summaries_by_path.get(path)
            if _valid_id(run_id) is None or (existing and (summary_only or not existing.summary_only)):
                continue
            try:
                if summary_only:
                    record = self._trace_summary(path, expected_user_id=user_id)
                    if record is not None:
                        self._store_record(record)
                else:
                    self._restore_trace_record(path, expected_user_id=user_id)
            except (APIError, OSError, ValueError):
                continue

    async def _execute(self, record: RunRecord, *, max_steps: int | None) -> None:
        from agent.config import active_auth_mode, settings
        from agent.llm.router import (
            acquire_router_lease,
            get_router,
            has_retired_routers,
            release_router_lease,
            router_lease,
        )

        self.trace_dir.mkdir(parents=True, exist_ok=True)
        trace = Trace(run_id=record.run_id, trace_dir=str(self.trace_dir))
        record.trace_path = trace.path
        owner_path = self._owned_path(record, "owner")
        if owner_path is not None:
            _atomic_write_text(owner_path, record.user_id)
        record.started_at = _now()
        record.started_monotonic = time.monotonic()
        record.status = "running"
        auth_token = active_auth_mode.set(self.auth_mode)  # type: ignore[arg-type]
        try:
            async with asyncio.timeout_at(
                record.started_monotonic + settings.wall_timeout_s
            ):
                registry = await self._ensure_registry(exclude_run_id=record.run_id)
                memory = None if record.skip_memory else await self._ensure_memory()
            if self._gateway is not None:
                unavailable = [
                    row["label"] or row["alias"]
                    for row in self.service_status()
                    if row["status"] != "connected" or not row["selected"]
                ]
                if unavailable:
                    trace.event(
                        "dependency_warning",
                        detail="以下资料源不可用，对应事实无法核验："
                        + "、".join(unavailable),
                    )
            direct_intent = (
                detect_direct_tool_mention(record.query, record.reply_to)
                if registry is not None and self.run_agent_fn is _default_run_agent
                else None
            )
            if direct_intent is not None and direct_intent.target in {"diandian", "rednote"}:
                self._cancel_session_enrichment(
                    record.session_id, record.user_id, exclude_run_id=record.run_id
                )
            elif direct_intent is None:
                from agent.integrations.research_policy import explicit_note_request

                if explicit_note_request(record.query):
                    self._cancel_session_enrichment(
                        record.session_id, record.user_id, exclude_run_id=record.run_id
                    )
            if record.reply_to is not None and direct_intent is None:
                trace.event(
                    "steer_received",
                    query=record.query,
                    reply_to=record.reply_to,
                    status="running",
                )
            if record.initial_progress is not None and direct_intent is None:
                trace.event(
                    "agent_progress",
                    label="已按新要求接管规划",
                    **record.initial_progress,
                    status="running",
                )
            from agent.runtime.execution_context import (
                bind_run_execution_context,
                emit_group_mediation_trace,
                prepare_effective_query,
                resolve_direct_previous,
            )

            if direct_intent is None:
                emit_group_mediation_trace(
                    trace,
                    query=record.query,
                    destination_hint=str(getattr(record, "destination_hint", "") or ""),
                )
            effective_query = prepare_effective_query(
                record.query,
                reply_to=record.reply_to,
                previous_itinerary=record.previous_itinerary,
                base_query_override=record.base_query_override or "",
            )
            kwargs: dict[str, Any] = {
                "registry": registry,
                "trace": trace,
                "session_id": record.session_id,
                "user_id": record.user_id,
                "memory": memory,
            }
            if record.model_profile is not None:
                kwargs["model_profile"] = record.model_profile
            if self.default_model and self.llm is not None:
                kwargs["model"] = self.default_model
            if max_steps is not None:
                kwargs["max_steps"] = max_steps
            if self.llm is not None:
                kwargs["llm"] = self.llm
            if self.run_agent_fn is _default_run_agent:
                kwargs["started_monotonic"] = record.started_monotonic
                kwargs["repair_enabled"] = self.repair_enabled
                kwargs["steer_check"] = lambda: record.steer_request
            elif _accepts_steer_check(self.run_agent_fn):
                kwargs["steer_check"] = lambda: record.steer_request

            deferred_discovery: dict[str, Any] | None = (
                {} if (direct_intent is None and registry is not None) else None
            )
            effective_dest = str(parse_intent(effective_query).get("destination") or "") or None
            if not effective_dest and isinstance(record.previous_itinerary, dict):
                req_sum = record.previous_itinerary.get("request_summary")
                if isinstance(req_sum, dict):
                    effective_dest = str(req_sum.get("destination") or "") or None
            reusable_evidence = (
                self._latest_session_evidence(
                    record.session_id,
                    record.user_id,
                    exclude_run_id=record.run_id,
                    target_destination=effective_dest,
                )
                if record.session_id and direct_intent is None
                else None
            )
            active_router: Any = None
            if self.llm is None:
                try:
                    active_router = get_router()
                except Exception:  # noqa: BLE001
                    active_router = None
            with bind_run_execution_context(
                previous_itinerary=record.previous_itinerary,
                reply_to=record.reply_to,
                deep_research=bool(record.deep_research),
                reusable_evidence=reusable_evidence,
                deferred_discovery=deferred_discovery,
            ), router_lease(active_router):
                if direct_intent is not None:
                    from agent.runtime.direct_tool import run_direct_tool

                    direct_previous = resolve_direct_previous(
                        record.previous_itinerary,
                        session_id=record.session_id,
                        user_id=record.user_id,
                        exclude_run_id=record.run_id,
                        records=self.records.values(),
                    )
                    output = await run_direct_tool(
                        direct_intent,
                        record.query,
                        registry=registry,
                        trace=trace,
                        previous_itinerary=direct_previous,
                        session_id=record.session_id,
                        user_id=record.user_id,
                        model_profile=record.model_profile,
                        reply_to=record.reply_to,
                        memory=memory,
                    )
                else:
                    output = self.run_agent_fn(effective_query, **kwargs)
                    output = await output if inspect.isawaitable(output) else output
            memory_task = (
                output.get("_memory_task") if isinstance(output, dict) else None
            )
            session_key = f"{record.user_id}:{record.session_id}" if record.session_id else ""
            superseded = bool(
                session_key
                and self._latest_session_run.get(session_key) not in (None, record.run_id)
            )
            background_task: asyncio.Task[Any] | None = None
            if inspect.isawaitable(memory_task):
                if record.cancel_requested or superseded:
                    if isinstance(memory_task, asyncio.Task) and not memory_task.done():
                        memory_task.cancel()
                else:
                    acquire_router_lease(active_router)
                    lease_released = False

                    def _release_lease() -> None:
                        nonlocal lease_released
                        if not lease_released:
                            lease_released = True
                            release_router_lease(active_router)

                    try:
                        background_task = self._track_background(
                            self._await_memory_task(memory_task, on_complete=_release_lease)
                        )
                        background_task.add_done_callback(lambda _t: _release_lease())
                    except Exception:
                        _release_lease()
                        raise
            if record.cancel_requested:
                if background_task is not None:
                    background_task.cancel()
                record.status = "cancelled"
                record.error = "运行已取消"
                if record.trace_path is not None and not any(
                    item.get("event") == "run_end" for item in replay(record.trace_path)
                ):
                    append_event(
                        record.trace_path, record.run_id, "run_end", status="cancelled"
                    )
                return
            if not isinstance(output, dict):
                raise TypeError("run_agent must return a dict")
            if (
                isinstance(output.get("itinerary"), dict)
                and isinstance(record.previous_itinerary, dict)
                and record.trace_path is not None
            ):
                already_has_diff = any(
                    item.get("event") == "itinerary_diff"
                    for item in replay(record.trace_path)
                )
                diff = None
                if not already_has_diff:
                    diff = build_itinerary_diff(record.previous_itinerary, output["itinerary"])
                    if diff is not None:
                        append_event(record.trace_path, record.run_id, "itinerary_diff", diff=diff)
                if already_has_diff or record.previous_itinerary != output["itinerary"]:
                    prev_path = self._owned_path(record, "previous_itinerary.json")
                    if prev_path is not None:
                        _atomic_write_text(
                            prev_path,
                            mask(
                                json.dumps(
                                    {"itinerary": record.previous_itinerary, "validation": record.previous_validation},
                                    ensure_ascii=False,
                                    indent=2,
                                    default=str,
                                )
                            ),
                        )
            self._apply_output(record, output)
            if (
                isinstance(deferred_discovery, dict)
                and isinstance(deferred_discovery.get("spec"), dict)
                and record.status in {"submitted", "finished"}
                and not record.cancel_requested
                and record.trace_path is not None
            ):
                self._start_background_enrichment(record, registry, deferred_discovery["spec"])
        except TimeoutError:
            record.status = "timeout"
            record.error = "任务初始化超过运行时间限制，请稍后重试原需求。"
            record.answer = record.error
            if not any(
                event.get("event") == "run_start" for event in replay(trace.path)
            ):
                trace.event(
                    "run_start",
                    query=record.query,
                    user_id=record.user_id,
                    session_id=record.session_id,
                    model_profile=record.model_profile,
                    ts=record.started_at,
                )
            record.messages_path = Path(
                trace.save_messages(
                    [
                        {"role": "user", "content": record.query},
                        {"role": "assistant", "content": record.answer},
                    ]
                )
            )
            trace.event(
                "run_end",
                status="timeout",
                error_code="RUN_TIMEOUT",
                error_message=record.error,
            )
        except asyncio.CancelledError:
            record.cancel_requested = True
            record.status = "cancelled"
            record.error = "运行已取消"
            if record.messages_path is None and record.trace_path is not None:
                candidate_msg = _safe_companion_path(record.trace_path, self.trace_dir, ".messages.json")
                if candidate_msg is not None and candidate_msg.is_file():
                    record.messages_path = candidate_msg
            if record.trace_path is not None:
                append_event(
                    record.trace_path, record.run_id, "run_end", status="cancelled"
                )
            raise
        except Exception as error:  # noqa: BLE001 - API exposes a stable error only
            record.status = "failed"
            record.error = _run_error_message(error)
            if record.trace_path is not None:
                body = getattr(error, "body", None)
                append_event(
                    record.trace_path,
                    record.run_id,
                    "run_end",
                    status="failed",
                    error_code=error.code
                    if isinstance(error, OllamaOutputError)
                    else type(error).__name__,
                    error_message=record.error,
                    error_stage=_failure_stage(error),
                    error_frames=_failure_frames(error),
                    error_status=getattr(error, "status_code", None),
                    error_detail=(
                        redact_sensitive(str(body))[:800]
                        if isinstance(body, str) and body
                        else None
                    ),
                )
        finally:
            active_auth_mode.reset(auth_token)
            record.ended_at = _now()
            record.ended_monotonic = time.monotonic()
            if record._steer_graceful is not None:
                record._steer_graceful.set()
            trace.close()
            if self._registry_dirty or has_retired_routers():
                try:
                    await self.reset_registry(ignore_current_task=True)
                except asyncio.CancelledError:
                    pass

    async def _await_memory_task(
        self, task: Any, *, on_complete: Callable[[], None] | None = None
    ) -> None:
        from agent.llm.router import has_retired_routers

        cancelled = False
        try:
            await task
        except asyncio.CancelledError:
            cancelled = True
            if isinstance(task, asyncio.Task) and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            raise
        except Exception as error:  # noqa: BLE001 - consolidation is best effort
            log.debug("memory task failed: %s", error)
        finally:
            if on_complete is not None:
                on_complete()
            if not cancelled and (self._registry_dirty or has_retired_routers()):
                try:
                    await self.reset_registry(ignore_current_task=True)
                except asyncio.CancelledError:
                    pass

    def _track_background(self, coroutine: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coroutine)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    def _cancel_session_enrichment(
        self, session_id: str, user_id: str, *, exclude_run_id: str = ""
    ) -> None:
        if not session_id:
            return
        for item in self.records.values():
            if (
                item.session_id == session_id
                and item.user_id == user_id
                and item.run_id != exclude_run_id
                and item.enrichment_task is not None
                and not item.enrichment_task.done()
            ):
                if isinstance(item.background_enrichment, dict):
                    item.background_enrichment["status"] = "cancelled"
                    item.background_enrichment["ended_at"] = _now()
                    item.background_enrichment["ended_monotonic"] = time.monotonic()
                item.enrichment_task.cancel()

    def _public_enrichment(self, record: RunRecord) -> dict[str, Any] | None:
        state = record.background_enrichment
        if not isinstance(state, dict):
            return None
        elapsed_ms = 0
        started_m = state.get("started_monotonic")
        if isinstance(started_m, (int, float)):
            ended_m = state.get("ended_monotonic")
            end_val = ended_m if isinstance(ended_m, (int, float)) else time.monotonic()
            elapsed_ms = max(0, int((end_val - started_m) * 1000))
        payload: dict[str, Any] = {
            "status": str(state.get("status") or "idle"),
            "personas": list(state.get("personas") or []),
            "active_persona": state.get("active_persona"),
            "active_tool": state.get("active_tool"),
            "label": _short_text(state.get("label") or "", 200),
            "started_at": state.get("started_at"),
            "ended_at": state.get("ended_at"),
            "elapsed_ms": elapsed_ms,
            "succeeded": list(state.get("succeeded") or []),
            "failed": list(state.get("failed") or []),
        }
        return _public_value(payload, text_limit=300)

    def _start_background_enrichment(
        self,
        record: RunRecord,
        registry: Any,
        spec_payload: dict[str, Any],
        *,
        preserve_succeeded: list[str] | None = None,
        prior_failed: list[str] | None = None,
    ) -> None:
        self._cancel_session_enrichment(
            record.session_id, record.user_id, exclude_run_id=record.run_id
        )
        personas: list[str] = []
        if spec_payload.get("has_diandian") and registry.get("data__diandian_ask"):
            personas.append("点点")
        if spec_payload.get("has_rednote") and registry.get("rednote__search_notes"):
            personas.append("小红书")
        if not personas:
            return
        base_spec = dict(record.enrichment_spec or {})
        merged_spec = {**base_spec, **spec_payload}
        merged_spec["has_diandian"] = bool(
            base_spec.get("has_diandian") or spec_payload.get("has_diandian")
        )
        merged_spec["has_rednote"] = bool(
            base_spec.get("has_rednote") or spec_payload.get("has_rednote")
        )
        record.enrichment_spec = merged_spec

        existing_enrichment = record.enrichment_task
        if existing_enrichment is not None and not existing_enrichment.done():
            existing_enrichment.cancel()

        kept_succeeded = [
            p for p in (preserve_succeeded or []) if p in {"点点", "小红书"} and p not in personas
        ]
        kept_failed = [
            p for p in (prior_failed or []) if p in {"点点", "小红书"} and p not in personas and p not in kept_succeeded
        ]
        first_persona = personas[0]
        first_tool = "data__diandian_ask" if first_persona == "点点" else "rednote__search_notes"
        first_label = (
            "点点正在后台整理当地玩法与避坑攻略"
            if first_persona == "点点"
            else "小红书正在后台搜索攻略笔记"
        )
        trace_start_index = 0
        if record.trace_path is not None and record.trace_path.exists():
            trace_start_index = len(self.public_events(record))
        record.background_enrichment = {
            "status": "running",
            "personas": personas,
            "active_persona": first_persona,
            "active_tool": first_tool,
            "label": first_label,
            "started_at": _now(),
            "started_monotonic": time.monotonic(),
            "ended_at": None,
            "ended_monotonic": None,
            "succeeded": kept_succeeded,
            "failed": kept_failed,
            "trace_start_index": trace_start_index,
        }
        record.enrichment_task = self._track_background(
            self._run_background_enrichment(
                record,
                registry,
                spec_payload,
                initial_succeeded=kept_succeeded,
                initial_failed=kept_failed,
            )
        )

    async def retry_background_enrichment(
        self, run_id: str, persona: str, *, user_id: str
    ) -> dict[str, Any]:
        if self.run_service is None and _valid_id(run_id) is not None and run_id not in self.records:
            self._hydrate_persisted_runs(user_id=user_id)
        record = self.get(run_id, user_id=user_id)
        if record.replay:
            raise APIError(409, "REPLAY_READ_ONLY", "回放记录为只读视图，不支持重试后台攻略")
        if record.status in {"queued", "running", "cancelling", "waiting_approval"}:
            raise APIError(409, "RUN_ACTIVE", "行程仍在生成中，完成后才可重试后台攻略")
        if persona not in {"点点", "小红书"}:
            raise APIError(400, "BAD_ENRICHMENT_PERSONA", "仅支持重试「点点」或「小红书」后台攻略")
        if record.enrichment_task is not None and not record.enrichment_task.done():
            raise APIError(409, "ENRICHMENT_RUNNING", "后台攻略补充仍在运行中，请稍候")
        if record.trace_path is None:
            candidate = self._owned_path(record, "jsonl")
            if candidate is not None and candidate.exists():
                record.trace_path = candidate
        if record.trace_path is None or not record.trace_path.exists():
            raise APIError(404, "TRACE_NOT_FOUND", "未找到对应运行轨迹")
        async with self.borrow_registry(exclude_run_id=record.run_id) as registry:
            if record.status in {"queued", "running", "cancelling", "waiting_approval"}:
                raise APIError(409, "RUN_ACTIVE", "行程仍在生成中，完成后才可重试后台攻略")
            if record.enrichment_task is not None and not record.enrichment_task.done():
                raise APIError(409, "ENRICHMENT_RUNNING", "后台攻略补充仍在运行中，请稍候")
            if registry is None:
                raise APIError(503, "TOOLS_UNAVAILABLE", "工具服务暂未就绪")
            needed_tool = "data__diandian_ask" if persona == "点点" else "rednote__search_notes"
            if not registry.get(needed_tool):
                raise APIError(503, "TOOL_UNAVAILABLE", f"{persona}服务暂未就绪")

            from agent.planning.research import build_guide_queries

            itinerary = record.itinerary if isinstance(record.itinerary, dict) else {}
            req_summary = (
                itinerary.get("request_summary")
                if isinstance(itinerary.get("request_summary"), dict)
                else {}
            )
            base_spec = dict(record.enrichment_spec or {})
            dest = str(
                base_spec.get("destination")
                or req_summary.get("destination")
                or itinerary.get("destination")
                or ""
            ).strip()
            base_query = str(base_spec.get("query") or self._request_query(record) or "")
            if not dest:
                dest, _ = _destination_context(base_query, itinerary)
            days_val = base_spec.get("days")
            if days_val is None and isinstance(itinerary.get("days"), list) and itinerary["days"]:
                days_val = len(itinerary["days"])
            guide_queries = list(base_spec.get("guide_queries") or [])
            if not guide_queries and dest:
                guide_queries = build_guide_queries(base_query, dest, days=days_val)
            retry_spec = {
                **base_spec,
                "query": base_query,
                "destination": dest,
                "days": days_val,
                "guide_queries": guide_queries,
                "has_diandian": persona == "点点",
                "has_rednote": persona == "小红书",
            }
            prev_bg = record.background_enrichment if isinstance(record.background_enrichment, dict) else {}
            preserve_succeeded = [
                p for p in (prev_bg.get("succeeded") or []) if isinstance(p, str) and p != persona
            ]
            prior_failed = [
                p for p in (prev_bg.get("failed") or []) if isinstance(p, str) and p != persona
            ]
            self._start_background_enrichment(
                record,
                registry,
                retry_spec,
                preserve_succeeded=preserve_succeeded,
                prior_failed=prior_failed,
            )
            return {
                "run_id": record.run_id,
                "background_enrichment": self._public_enrichment(record),
            }

    async def _run_background_enrichment(
        self,
        record: RunRecord,
        registry: Any,
        spec: dict[str, Any],
        *,
        initial_succeeded: list[str] | None = None,
        initial_failed: list[str] | None = None,
    ) -> None:
        from contextlib import nullcontext

        from agent.integrations.diandian import (
            DiandianProvider,
            protect_rednote_search_result,
            public_detail_result,
        )
        from agent.integrations.evidence import restore_envelope
        from agent.planning.research import (
            DIANDIAN_BACKGROUND_TIMEOUT_S,
            REDNOTE_RESEARCH_TIMEOUT_S,
            build_diandian_question,
        )
        from agent.runtime.direct_tool import _registry_supports_result_filter
        from agent.runtime.tool_cards import (
            annotate_tool_card_proximity,
            build_tool_result_card,
            extract_guide_highlights,
        )

        trace_path = record.trace_path
        state = record.background_enrichment
        if trace_path is None or not isinstance(state, dict):
            return
        bg_itinerary: dict[str, Any] | None = (
            deepcopy(record.itinerary)
            if isinstance(record.itinerary, dict)
            else (
                _load_json_object(record.itinerary_path)
                if record.itinerary_path and record.itinerary_path.exists()
                else record.previous_itinerary
            )
        )
        succeeded: list[str] = list(initial_succeeded or [])
        failed: list[str] = list(initial_failed or [])
        supports_filter = _registry_supports_result_filter(registry)

        async def _exec_tool(
            name: str,
            args: dict[str, Any],
            call_id: str,
            timeout_cap: float,
            *,
            result_filter: Any = None,
        ) -> tuple[dict[str, Any], int]:
            started = time.monotonic()
            entry = registry.get(name)
            if not entry:
                return {
                    "ok": False,
                    "tool": name,
                    "error": {"code": "TOOL_UNAVAILABLE", "message": "工具暂未就绪"},
                }, 0
            timeout_s = min(
                float(getattr(entry[0], "timeout_s", timeout_cap) or timeout_cap),
                timeout_cap,
            )
            options: dict[str, Any] = {}
            if result_filter is not None and supports_filter:
                options["result_filter"] = result_filter
            try:
                raw_env = await asyncio.wait_for(
                    registry.execute(name, args, status_id=call_id, **options),
                    timeout_s,
                )
                env = json.loads(raw_env)
                if not isinstance(env, dict):
                    raise TypeError("Invalid tool envelope")
                if result_filter is not None and not supports_filter:
                    env = result_filter(env)
            except TimeoutError:
                env = {
                    "ok": False,
                    "tool": name,
                    "error": {"code": "RESEARCH_TIMEOUT", "message": "后台查询超时"},
                }
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - isolate background failure from main itinerary
                env = {
                    "ok": False,
                    "tool": name,
                    "error": {
                        "code": "TOOL_EXCEPTION",
                        "message": redact_sensitive(str(error) or type(error).__name__)[:160],
                    },
                }
            env = await restore_envelope(env)
            if name.startswith("rednote__") or name == "data__diandian_ask":
                env = public_detail_result(env)
            return env, round((time.monotonic() - started) * 1000)

        try:
            dd_entry = registry.get("data__diandian_ask") if spec.get("has_diandian") else None
            if dd_entry:
                question = build_diandian_question(spec, query=str(spec.get("query") or ""))
                state["active_persona"] = "点点"
                state["active_tool"] = "data__diandian_ask"
                state["label"] = "点点正在后台整理当地玩法与避坑攻略"
                cid = f"bg_{uuid.uuid4().hex[:12]}"
                if trace_path.exists():
                    append_event(
                        trace_path,
                        record.run_id,
                        "tool_call",
                        name="data__diandian_ask",
                        call_id=cid,
                        target_persona="点点",
                        call_summary="后台向点点了解当地玩法与避坑提示",
                        raw_arguments={"question": question},
                        mode="background_enrichment",
                    )
                scope = dd_entry[1].request_scope() if isinstance(dd_entry[1], DiandianProvider) else nullcontext()
                with scope:
                    env, dur = await _exec_tool(
                        "data__diandian_ask",
                        {"question": question},
                        cid,
                        DIANDIAN_BACKGROUND_TIMEOUT_S,
                    )
                tool_card = annotate_tool_card_proximity(
                    build_tool_result_card("data__diandian_ask", {"question": question}, env),
                    bg_itinerary,
                )
                highlights = extract_guide_highlights("点点", "data__diandian_ask", cid, tool_card, env)
                if trace_path.exists():
                    err_msg = (env.get("error") or {}).get("message") if env.get("ok") is not True else None
                    append_event(
                        trace_path,
                        record.run_id,
                        "tool_result",
                        name="data__diandian_ask",
                        call_id=cid,
                        ok=bool(env.get("ok")),
                        error_code=(env.get("error") or {}).get("code"),
                        **({"detail": redact_sensitive(str(err_msg))[:180]} if isinstance(err_msg, str) and err_msg else {}),
                        result_chars=(env.get("meta") or {}).get("result_chars"),
                        duration_ms=dur,
                        mode="background_enrichment",
                        **({"tool_card": tool_card} if tool_card is not None else {}),
                        **({"guide_highlights": highlights} if highlights else {}),
                    )
                if env.get("ok") is True:
                    if "点点" not in succeeded:
                        succeeded.append("点点")
                    async with self._research_lock(record.run_id):
                        _append_background_evidence_message(
                            record.messages_path,
                            self.trace_dir,
                            cid,
                            "data__diandian_ask",
                            {"question": question},
                            env,
                        )
                elif "点点" not in failed:
                    failed.append("点点")

            rn_entry = registry.get("rednote__search_notes") if spec.get("has_rednote") else None
            if rn_entry:
                params = getattr(rn_entry[0], "parameters", {}) or {}
                props = params.get("properties", {}) if isinstance(params, dict) else {}
                kw_key = next((k for k in ("keywords", "keyword", "query") if k in props), "keywords")
                guide_queries = list(spec.get("guide_queries") or [])
                destination = str(spec.get("destination") or "")
                kw = str(guide_queries[0] if guide_queries else (f"{destination} 旅行攻略" if destination else "旅行攻略"))
                rn_args: dict[str, Any] = {kw_key: kw}
                if "limit" in props and isinstance(props.get("limit"), dict):
                    maximum = props["limit"].get("maximum", 6)
                    rn_args["limit"] = min(6, int(maximum)) if isinstance(maximum, (int, float)) else 6
                state["active_persona"] = "小红书"
                state["active_tool"] = "rednote__search_notes"
                state["label"] = f"小红书正在后台搜索「{kw}」攻略笔记"
                cid = f"bg_{uuid.uuid4().hex[:12]}"
                if trace_path.exists():
                    append_event(
                        trace_path,
                        record.run_id,
                        "tool_call",
                        name="rednote__search_notes",
                        call_id=cid,
                        target_persona="小红书",
                        call_summary=f"后台搜「{kw}」攻略笔记",
                        raw_arguments=rn_args,
                        mode="background_enrichment",
                    )
                private_urls: dict[str, str] = {}
                try:
                    env, dur = await _exec_tool(
                        "rednote__search_notes",
                        rn_args,
                        cid,
                        REDNOTE_RESEARCH_TIMEOUT_S,
                        result_filter=lambda e: protect_rednote_search_result(e, private_urls),
                    )
                finally:
                    private_urls.clear()
                tool_card = annotate_tool_card_proximity(
                    build_tool_result_card("rednote__search_notes", rn_args, env),
                    bg_itinerary,
                )
                highlights = extract_guide_highlights("小红书", "rednote__search_notes", cid, tool_card, env)
                if trace_path.exists():
                    err_msg = (env.get("error") or {}).get("message") if env.get("ok") is not True else None
                    append_event(
                        trace_path,
                        record.run_id,
                        "tool_result",
                        name="rednote__search_notes",
                        call_id=cid,
                        ok=bool(env.get("ok")),
                        error_code=(env.get("error") or {}).get("code"),
                        **({"detail": redact_sensitive(str(err_msg))[:180]} if isinstance(err_msg, str) and err_msg else {}),
                        result_chars=(env.get("meta") or {}).get("result_chars"),
                        duration_ms=dur,
                        mode="background_enrichment",
                        **({"tool_card": tool_card} if tool_card is not None else {}),
                        **({"guide_highlights": highlights} if highlights else {}),
                    )
                if env.get("ok") is True:
                    if "小红书" not in succeeded:
                        succeeded.append("小红书")
                    async with self._research_lock(record.run_id):
                        _append_background_evidence_message(
                            record.messages_path,
                            self.trace_dir,
                            cid,
                            "rednote__search_notes",
                            rn_args,
                            env,
                        )
                elif "小红书" not in failed:
                    failed.append("小红书")

            summary = (
                f"{'、'.join(succeeded)}已完成后台攻略补充，可点击卡片「采用到行程」"
                if succeeded
                else "后台攻略补充暂未返回新内容，主行程不受影响"
            )
            state["status"] = "done"
            state["active_persona"] = None
            state["active_tool"] = None
            state["label"] = summary
            state["ended_at"] = _now()
            state["ended_monotonic"] = time.monotonic()
            state["succeeded"] = list(succeeded)
            state["failed"] = list(failed)
            if trace_path.exists():
                append_event(
                    trace_path,
                    record.run_id,
                    "agent_progress",
                    label=summary,
                    detail=summary,
                    status="success" if succeeded else "warning",
                    mode="background_enrichment_done",
                )
        except asyncio.CancelledError:
            state["status"] = "cancelled"
            state["active_persona"] = None
            state["active_tool"] = None
            state["label"] = "后台攻略补充已让路给最新请求"
            state["ended_at"] = _now()
            state["ended_monotonic"] = time.monotonic()
            state["succeeded"] = list(succeeded)
            state["failed"] = list(failed)
            if trace_path.exists():
                append_event(
                    trace_path,
                    record.run_id,
                    "agent_progress",
                    label="后台攻略补充已让路给最新请求",
                    detail="已收到新操作，后台攻略补充已自动停止。",
                    status="warning",
                    mode="background_enrichment_done",
                )
            raise
        finally:
            from agent.llm.router import has_retired_routers

            if self._registry_dirty or has_retired_routers():
                try:
                    await self.reset_registry(ignore_current_task=True)
                except asyncio.CancelledError:
                    pass

    def _apply_output(self, record: RunRecord, output: dict[str, Any]) -> None:
        record.status = str(output.get("status") or "finished")
        record.answer = str(output.get("answer") or "")
        preserve_itinerary = bool(output.get("preserve_itinerary"))
        itinerary = None if preserve_itinerary else output.get("itinerary")
        record.itinerary = itinerary if isinstance(itinerary, dict) else None
        verification_status = _clean_verification_status(
            output.get("verification_status")
        )
        if verification_status is None and record.trace_path is not None:
            verification_status = _read_run_end_verification_status(record.trace_path)
        if verification_status is None and record.status == "submitted":
            verification_status = _infer_verification_status_from_itinerary(
                record.itinerary
            )
        record.verification_status = verification_status
        issues = output.get("issues")
        record.issues = (
            [str(item) for item in issues] if isinstance(issues, list) else []
        )
        # Keep server-owned paths only.  The normal orchestrator writes these
        # files through the Trace object; the fallback also supports fixtures.
        record.messages_path = self._owned_path(record, "messages.json")
        record.itinerary_path = self._owned_path(record, "itinerary.json")
        if (
            record.itinerary is not None
            and record.itinerary_path is not None
            and not record.itinerary_path.exists()
        ):
            _atomic_write_text(
                record.itinerary_path,
                mask(
                    json.dumps(
                        record.itinerary, ensure_ascii=False, indent=2, default=str
                    )
                ),
            )

    def _owned_path(self, record: RunRecord, suffix: str) -> Path | None:
        candidate = self.trace_dir / f"{record.run_id}.{suffix}"
        try:
            if candidate.resolve().parent == self.trace_dir.resolve():
                return candidate
        except OSError:
            return None
        return None

    def get(self, run_id: str, *, user_id: str | None = None) -> RunRecord:
        cached = self.records.get(run_id)
        if cached is not None and cached.replay:
            if user_id is not None and cached.user_id != user_id:
                raise APIError(404, "RUN_NOT_FOUND", "找不到该运行")
            return cached
        if self.run_service is not None:
            if _valid_id(run_id) is None:
                raise APIError(404, "RUN_NOT_FOUND", "找不到该运行")
            row = self.run_service.get(run_id, user_id=user_id)
            if row is None:
                raise APIError(404, "RUN_NOT_FOUND", "找不到该运行")
            record = self.records.get(run_id)
            is_fresh = record is None
            if record is None:
                record = RunRecord(
                    run_id, row["query"], row["session_id"], row["user_id"]
                )
                self._store_record(record)
            record.status = row["status"]
            record.model_profile = row["model_profile"]
            record.created_at = datetime.fromtimestamp(
                row["created_at"], UTC
            ).isoformat()
            record.ended_at = (
                datetime.fromtimestamp(row["updated_at"], UTC).isoformat()
                if record.status in {"finished", "failed", "timeout", "cancelled"}
                else None
            )
            result = row.get("result") or {}
            if record.status == "finished" and result.get("outcome_status") in {
                "submitted",
                "max_steps",
                "loop_detected",
                "replan_limit",
                "budget_exceeded",
            }:
                record.status = result["outcome_status"]
            record.answer = str(result.get("answer") or "")
            record.itinerary = (
                result.get("itinerary")
                if isinstance(result.get("itinerary"), dict)
                else None
            )
            record.issues = (
                result.get("issues") if isinstance(result.get("issues"), list) else []
            )
            record.trace_path = self.trace_dir / f"{run_id}.jsonl"
            error_message = (
                row.get("error_message")
                or result.get("error_message")
                or result.get("error")
            )
            if isinstance(error_message, str) and error_message.strip():
                record.error = _short_text(error_message)
            elif record.status in {"failed", "timeout", "cancelled"}:
                resolved_error = None
                if not is_fresh and record.error and record.error != row.get("error_code"):
                    resolved_error = record.error
                if not resolved_error:
                    resolved_error = _read_run_end_error(record.trace_path)
                if not resolved_error and row.get("error_code"):
                    resolved_error = _saved_run_error({"error_code": row.get("error_code")})
                record.error = resolved_error
            else:
                record.error = None
            is_terminal_status = record.status in {
                "finished",
                "submitted",
                "max_steps",
                "loop_detected",
                "replan_limit",
                "budget_exceeded",
                "failed",
                "timeout",
                "cancelled",
            }
            verification_status = _clean_verification_status(
                result.get("verification_status")
            )
            if verification_status is None and is_terminal_status:
                verification_status = _read_run_end_verification_status(
                    record.trace_path
                )
            if verification_status is None and record.status == "submitted":
                verification_status = _infer_verification_status_from_itinerary(
                    record.itinerary
                )
            record.verification_status = verification_status
            opts = row.get("options")
            if not isinstance(opts, dict) and isinstance(row.get("options_json"), str):
                try:
                    parsed_opts = json.loads(row["options_json"])
                    opts = parsed_opts if isinstance(parsed_opts, dict) else {}
                except json.JSONDecodeError:
                    opts = {}
            if isinstance(opts, dict):
                previous = opts.get("previous_itinerary")
                validation = opts.get("previous_validation")
                record.previous_itinerary = previous if isinstance(previous, dict) else None
                record.previous_validation = validation if isinstance(validation, dict) else None
                if is_fresh:
                    if isinstance(opts.get("reply_to"), dict):
                        record.reply_to = dict(opts["reply_to"])
                    if "skip_memory" in opts:
                        record.skip_memory = bool(opts.get("skip_memory", False))
                    if "deep_research" in opts:
                        record.deep_research = bool(opts.get("deep_research", False))
                    if isinstance(opts.get("base_query_override"), str) and opts["base_query_override"]:
                        record.base_query_override = opts["base_query_override"]
                    if isinstance(opts.get("initial_progress"), dict):
                        record.initial_progress = dict(opts["initial_progress"])
            record.messages_path = self._owned_path(record, "messages.json")
            record.itinerary_path = self._owned_path(record, "itinerary.json")
            return record
        if _valid_id(run_id) is None or run_id not in self.records:
            raise APIError(404, "RUN_NOT_FOUND", "找不到该运行")
        record = self.records[run_id]
        if user_id is not None and record.user_id != user_id:
            raise APIError(404, "RUN_NOT_FOUND", "找不到该运行")
        if record.summary_only and record.trace_path is not None:
            summary_record = record
            try:
                restored = self._restore_trace_record(
                    record.trace_path, expected_user_id=user_id
                )
            except (APIError, OSError, ValueError):
                raise APIError(404, "RUN_NOT_FOUND", "找不到该运行") from None
            if restored.run_id != run_id or (user_id is not None and restored.user_id != user_id):
                if restored.run_id != run_id:
                    self.records.pop(restored.run_id, None)
                self.records[run_id] = summary_record
                raise APIError(404, "RUN_NOT_FOUND", "找不到该运行")
            return restored
        return record

    async def cancel(
        self, run_id: str, *, user_id: str | None = None
    ) -> RunRecord:
        record = self.get(run_id, user_id=user_id)
        if record.replay:
            raise APIError(409, "REPLAY_READ_ONLY", "回放记录为只读视图，不支持取消")
        if self.run_service is not None:
            self.run_service.request_cancel(run_id, user_id=user_id)
            return self.get(run_id, user_id=user_id)
        if record.enrichment_task is not None and not record.enrichment_task.done():
            if isinstance(record.background_enrichment, dict):
                record.background_enrichment["status"] = "cancelled"
                record.background_enrichment["ended_at"] = _now()
                record.background_enrichment["ended_monotonic"] = time.monotonic()
            record.enrichment_task.cancel()
        if record.task is None or record.task.done():
            return record
        record.cancel_requested = True
        record.status = "cancelling"
        record.task.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(record.task), timeout=1.0)
        except (TimeoutError, asyncio.CancelledError):
            pass
        if record.status == "cancelling" and record.task.done():
            # A task cancelled before its coroutine gets its first timeslice
            # never enters ``_execute`` and therefore cannot update itself.
            record.status = "cancelled"
            record.error = "运行已取消"
            record.ended_at = _now()
            record.ended_monotonic = time.monotonic()
        return record

    async def steer(
        self,
        run_id: str,
        payload: dict[str, Any],
        *,
        user_id: str = LOCAL_USER_ID,
    ) -> dict[str, Any]:
        """Accept a mid-run or follow-up user instruction without blocking the UI."""
        if not isinstance(payload, dict):
            raise APIError(400, "BAD_REQUEST", "请求体必须是 JSON 对象")
        raw_query = payload.get("query", payload.get("message"))
        if not isinstance(raw_query, str) or not raw_query.strip():
            raise APIError(400, "BAD_QUERY", "query 不能为空")
        query = raw_query.strip()
        if len(query) > MAX_QUERY_CHARS:
            raise APIError(
                400, "QUERY_TOO_LONG", f"query 最多 {MAX_QUERY_CHARS} 个字符"
            )
        reply_to = _sanitize_reply_to(payload.get("reply_to"))
        initial_record = self.get(run_id, user_id=user_id)
        if initial_record.replay:
            raise APIError(409, "REPLAY_READ_ONLY", "回放记录为只读视图，不支持继续规划")
        lock_key = f"{user_id}:{initial_record.session_id}" if initial_record.session_id else f"run:{run_id}"
        async with self._steer_lock(lock_key):
            record = self.get(run_id, user_id=user_id)
            if record.replay:
                raise APIError(409, "REPLAY_READ_ONLY", "回放记录为只读视图，不支持继续规划")
            pending_sections, ack_message = infer_pending_sections(query, reply_to)
            source = self._latest_session_itinerary_record(record.session_id, user_id)
            previous_itinerary = source.itinerary if source is not None else None
            previous_validation = self._version_validation(source) if source is not None else None
            if record.base_query_override:
                base_query = resolve_followup(
                    self._request_query(record),
                    [
                        {
                            "role": "user",
                            "name": "user_request",
                            "content": record.base_query_override,
                        }
                    ],
                    preserve_base_slots=True,
                )
            else:
                base_query = self._request_query(record)

            next_payload: dict[str, Any] = {
                "query": query,
                "session_id": record.session_id,
            }
            chosen_profile = payload.get("model_profile") or record.model_profile
            if chosen_profile is not None:
                next_payload["model_profile"] = chosen_profile
            if reply_to is not None:
                next_payload["reply_to"] = reply_to
            if "skip_memory" in payload:
                next_payload["skip_memory"] = bool(payload.get("skip_memory", False))
            if "idempotency_key" in payload:
                next_payload["idempotency_key"] = payload["idempotency_key"]
            if "max_steps" in payload:
                next_payload["max_steps"] = payload["max_steps"]

            if is_retry_request(query):
                self._hydrate_persisted_runs(limit=None, user_id=user_id)
                source = self._previous_request(record.session_id, user_id)
                resolved_retry_query = source.query if source else query
                if is_retry_request(resolved_retry_query):
                    raise APIError(
                        409,
                        "RETRY_REQUEST_NOT_FOUND",
                        "当前会话没有可重试的原需求，请先说明目的地和旅行要求",
                    )

            if "max_steps" in next_payload and next_payload["max_steps"] is not None and (
                isinstance(next_payload["max_steps"], bool)
                or not isinstance(next_payload["max_steps"], int)
                or not 1 <= next_payload["max_steps"] <= 50
            ):
                raise APIError(400, "BAD_MAX_STEPS", "max_steps 必须是 1 到 50 的整数")
            if self.run_service is not None and "idempotency_key" in next_payload:
                key = next_payload["idempotency_key"]
                if key is not None and (not isinstance(key, str) or not key or len(key) > 128):
                    raise APIError(400, "BAD_IDEMPOTENCY_KEY", "idempotency_key 格式不合法")
                if key is not None:
                    conflict_fn = getattr(self.run_service, "has_idempotency_conflict", None)
                    if callable(conflict_fn) and conflict_fn(
                        user_id=user_id,
                        idempotency_key=key,
                        query=query,
                        model_profile=chosen_profile,
                        max_steps=next_payload.get("max_steps"),
                    ):
                        raise APIError(409, "RUN_CONFLICT", "请求与已有运行冲突，请刷新后重试。")
            from agent.config import active_auth_mode
            from agent.llm.router import get_router

            auth_token = active_auth_mode.set(self.auth_mode)  # type: ignore[arg-type]
            try:
                router = get_router()
                validate_profile = chosen_profile if chosen_profile is not None else router.default_profile
                if not isinstance(validate_profile, str) or validate_profile not in router.profiles:
                    raise APIError(400, "BAD_MODEL_PROFILE", "未知模型档案")
                if not getattr(router.profiles[validate_profile], "enabled", True):
                    raise APIError(400, "BAD_MODEL_PROFILE", "所选模型档案已停用")
                direct_mention = detect_direct_tool_mention(query, reply_to)
                if self.run_agent_fn is _default_run_agent and self.llm is None and direct_mention is None:
                    from agent.errors import ConfigError

                    try:
                        validator = getattr(router, "validate_profile_configured", None)
                        if callable(validator):
                            validator(profile_id=validate_profile)
                        else:
                            router.pick(profile_id=validate_profile)
                    except ConfigError as error:
                        raise APIError(400, "MODEL_NOT_CONFIGURED", str(error)) from error
            finally:
                active_auth_mode.reset(auth_token)

            session_key = f"{user_id}:{record.session_id}" if record.session_id else ""
            prev_latest = self._latest_session_run.get(session_key) if session_key else None
            steering_marker = f"steering:{run_id}"
            steered = False
            if record.status in {"queued", "running"}:
                steered = True
                if session_key:
                    self._set_latest_session_run(session_key, steering_marker)
                if self.run_service is not None:
                    if record.trace_path is not None and record.trace_path.exists():
                        with suppress(OSError):
                            append_event(
                                record.trace_path,
                                record.run_id,
                                "steer_received",
                                query=query,
                                reply_to=reply_to,
                                status="running",
                            )
                            append_event(
                                record.trace_path,
                                record.run_id,
                                "agent_progress",
                                label="已收到新要求，准备在当前步骤后继续执行",
                                detail=ack_message,
                                pending_sections=pending_sections,
                                status="running",
                            )
                    self.run_service.request_cancel(run_id, user_id=user_id)
                    deadline = time.monotonic() + 0.35
                    while time.monotonic() < deadline:
                        current_row = self.run_service.get(run_id, user_id=user_id)
                        if current_row is None or current_row.get("status") != "cancelling":
                            break
                        await asyncio.sleep(0.02)
                elif record.task is not None and not record.task.done():
                    graceful = asyncio.Event()
                    record._steer_graceful = graceful
                    record.steer_request = {
                        "query": query,
                        "reply_to": reply_to,
                        "pending_sections": pending_sections,
                        "ack_message": ack_message,
                    }
                    if record.trace_path is not None:
                        append_event(
                            record.trace_path,
                            record.run_id,
                            "steer_received",
                            query=query,
                            reply_to=reply_to,
                            status="running",
                        )
                        append_event(
                            record.trace_path,
                            record.run_id,
                            "agent_progress",
                            label="已收到新要求，准备在当前步骤后继续执行",
                            detail=ack_message,
                            pending_sections=pending_sections,
                            status="running",
                        )
                    record.cancel_requested = True
                    record.status = "cancelling"
                    try:
                        await asyncio.wait_for(graceful.wait(), timeout=0.35)
                    except TimeoutError:
                        record.task.cancel()
                        try:
                            await asyncio.wait_for(asyncio.shield(record.task), timeout=0.5)
                        except (TimeoutError, asyncio.CancelledError):
                            pass
                    if record.status == "cancelling" and record.task.done():
                        record.status = "cancelled"
                        record.error = "已按最新要求切换规划"
                        record.ended_at = _now()
                        record.ended_monotonic = time.monotonic()

            try:
                next_record = await self.create(
                    next_payload,
                    user_id=user_id,
                    base_query_override=base_query,
                    previous_itinerary=previous_itinerary,
                    previous_validation=previous_validation,
                    initial_progress={
                        "detail": ack_message,
                        "pending_sections": pending_sections,
                        "superseded_run_id": run_id,
                    },
                )
            except BaseException:
                if steered and session_key and self._latest_session_run.get(session_key) == steering_marker:
                    self._set_latest_session_run(session_key, prev_latest)
                raise
            return {
                "steered": steered,
                "previous_run_id": run_id,
                "pending_sections": pending_sections,
                "ack_message": ack_message,
                "run": self.public_record(next_record),
            }

    def _previous_request(
        self,
        session_id: str,
        user_id: str,
        *,
        before: str | None = None,
    ) -> RunRecord | None:
        candidates = [
            item
            for item in self.records.values()
            if item.session_id == session_id
            and item.user_id == user_id
            and (before is None or item.created_at < before)
            and not is_retry_request(item.query)
        ]
        return max(candidates, key=lambda item: item.created_at, default=None)

    def _request_query(self, record: RunRecord) -> str:
        if not is_retry_request(record.query):
            return record.query
        source = self._previous_request(
            record.session_id, record.user_id, before=record.created_at
        )
        if source is None:
            self._hydrate_persisted_runs(limit=None, user_id=record.user_id)
            source = self._previous_request(
                record.session_id, record.user_id, before=record.created_at
            )
        return source.query if source else record.query

    def public_record(
        self, record: RunRecord, *, include_history: bool = False
    ) -> dict[str, Any]:
        query = self._request_query(record)
        destination, mismatch = _destination_context(query, record.itinerary)
        verification_status = _clean_verification_status(record.verification_status)
        if verification_status is None and record.status == "submitted":
            verification_status = _infer_verification_status_from_itinerary(
                record.itinerary
            )
        payload = {
            "run_id": record.run_id,
            "session_id": record.session_id or None,
            "model_profile": record.model_profile,
            "status": record.status,
            "verification_status": verification_status,
            "query": _short_text(query, MAX_QUERY_CHARS),
            "destination_hint": destination,
            "answer": _short_text(record.answer, MAX_ANSWER_CHARS),
            "itinerary": _public_value(
                record.itinerary, key="itinerary", text_limit=MAX_ANSWER_CHARS
            ),
            "issues": [_short_text(item) for item in record.issues[:50]],
            "replay": record.replay,
            "deep_research": record.deep_research,
            "source_run_id": record.source_run_id,
            "created_at": record.created_at,
            "started_at": record.started_at,
            "ended_at": record.ended_at,
            "error": _short_text(record.error) if record.error else None,
            "trace_path": _public_file_ref(record.trace_path, self.trace_dir, ".jsonl"),
            "messages_path": _public_file_ref(
                record.messages_path, self.trace_dir, ".messages.json"
            ),
            "itinerary_path": _public_file_ref(
                record.itinerary_path, self.trace_dir, ".itinerary.json"
            ),
        }
        # Camel-case aliases keep the first-party React adapter source
        # compatible without making the server contract camel-case-only.
        payload.update(
            {
                "runId": record.run_id,
                "sessionId": record.session_id or None,
                "verificationStatus": verification_status,
            }
        )
        if include_history:
            payload["messages"] = _public_messages(record.messages_path)
            payload["events"] = self.public_events(record)
            image_count = len(_rednote_image_urls(record.messages_path))
            payload["destination_images"] = [
                f"/api/runs/{record.run_id}/rednote-images/{index}"
                for index in range(image_count)
            ]
        if record.reply_to is not None:
            payload["reply_to"] = _public_value(record.reply_to)
        enrichment = self._public_enrichment(record)
        if enrichment is not None:
            payload["background_enrichment"] = enrichment
        if mismatch:
            payload.update(
                status="failed",
                verification_status=None,
                verificationStatus=None,
                answer=mismatch,
                itinerary=None,
                error=mismatch,
                issues=[*payload["issues"], "request_mismatch: destination"],
                destination_hint=str(parse_intent(query).get("destination") or ""),
                destination_images=[],
            )
            if include_history:
                payload["messages"] = [
                    item for item in payload["messages"] if item["role"] == "user"
                ]
        return payload

    def public_events(self, record: RunRecord) -> list[dict[str, Any]]:
        reader = self._event_reader(record)
        if reader is None:
            return []
        events = reader.read()
        if record.verification_status is None:
            end = next(
                (ev for ev in reversed(events) if ev.get("event") == "run_end"),
                None,
            )
            if end is not None:
                verif = _clean_verification_status(
                    end.get("verification_status")
                ) or _read_run_end_verification_status(record.trace_path)
                if verif is not None:
                    record.verification_status = verif
        return events

    def _event_reader(self, record: RunRecord) -> _ProjectedEventReader | None:
        if record.trace_path is None:
            return None
        reader = self._event_readers.setdefault(
            record.trace_path, _ProjectedEventReader(record.trace_path)
        )
        self._event_readers.move_to_end(record.trace_path)
        if len(self._event_readers) > MAX_PROJECTED_TRACES:
            self._event_readers.popitem(last=False)
        return reader

    def _elapsed_ms(self, record: RunRecord, now: float | None = None) -> int:
        """Return elapsed wall time without exposing a process-local clock."""

        current = time.monotonic() if now is None else now
        if record.started_monotonic is not None:
            end = (
                record.ended_monotonic
                if record.ended_monotonic is not None
                else current
            )
            return max(0, int((end - record.started_monotonic) * 1000))
        # Replayed/persisted records do not have a monotonic origin.  Fall
        # back to their ISO timestamps so the event still has a useful value.
        if record.started_at:
            try:
                started = datetime.fromisoformat(record.started_at)
                ended = (
                    datetime.fromisoformat(record.ended_at)
                    if record.ended_at
                    else datetime.now(started.tzinfo)
                )
                return max(0, int((ended - started).total_seconds() * 1000))
            except (TypeError, ValueError):
                pass
        return 0

    @staticmethod
    def _progress_phase(
        event: dict[str, Any] | None, status: str
    ) -> tuple[str, str | None, str]:
        """Map the latest trace marker to a stable browser-facing phase."""

        name = str((event or {}).get("event") or "")
        phases = {
            "run_start": "starting",
            "plan_created": "planning",
            "plan_step_update": "planning",
            "context_assembled": "planning",
            "tools_trimmed": "planning",
            "llm_request": "model",
            "llm_attempt": "model",
            "thinking_delta": "thinking",
            "llm_reasoning": "thinking",
            "llm_response": "model",
            "steer_received": "planning",
            "agent_progress": "planning",
            "itinerary_diff": "validating",
            "answer_delta": "answer",
            "tool_call": "tool_call",
            "tool_result": "tool_result",
            "coverage_check": "validating",
            "output_validated": "validating",
            "memory_loaded": "memory",
            "memory_hit": "memory",
            "memory_persisted": "memory",
            "memory_write_scheduled": "memory",
            "memory_write": "memory",
            "run_end": "complete",
        }
        phase = phases.get(name)
        if name == "run_progress" and (event or {}).get("phase") in {
            "model",
            "thinking",
            "answer",
            "itinerary",
            "validating",
        }:
            phase = event["phase"]
        if phase is None:
            phase = (
                "complete"
                if status
                in {
                    "finished",
                    "submitted",
                    "replayed",
                    "cancelled",
                    "failed",
                    "max_steps",
                    "loop_detected",
                    "replan_limit",
                }
                else "running"
            )
        active_tool = None
        if name in {"tool_call", "tool_result"}:
            tool_value = (event or {}).get("name") or (event or {}).get("tool")
            if tool_value:
                active_tool = _short_text(tool_value, 160)
        labels = {
            "starting": "正在启动运行",
            "planning": "正在规划任务",
            "model": "正在请求模型",
            "thinking": "本地模型正在推理",
            "answer": "正在生成回答",
            "itinerary": "正在整理行程详情",
            "tool_call": "正在调用工具",
            "tool_result": "正在处理工具结果",
            "validating": "正在校验输出",
            "memory": "正在处理会话记忆",
            "complete": "运行完成",
            "running": "正在运行",
        }
        label = labels.get(phase, "正在运行")
        if active_tool:
            persona = tool_persona(active_tool)
            if phase == "tool_call":
                call_summary = _short_text(str((event or {}).get("call_summary") or ""), 80)
                label = f"{persona} · {call_summary}" if call_summary else f"{persona} 正在查询资料"
            elif phase == "tool_result":
                label = f"{persona} 已返回结果"
            else:
                label = f"{label}: {persona}"
        return phase, active_tool, label

    def progress_event(
        self,
        record: RunRecord,
        *,
        latest_event: dict[str, Any] | None = None,
        event_name: str = "run_progress",
        now: float | None = None,
    ) -> dict[str, Any]:
        """Build a redacted, synthetic progress event for the SSE stream."""

        phase, active_tool, label = self._progress_phase(latest_event, record.status)
        payload: dict[str, Any] = {
            "event": event_name,
            "run_id": record.run_id,
            "ts": _now(),
            "status": record.status,
            "phase": phase,
            "label": label,
            "elapsed_ms": self._elapsed_ms(record, now),
        }
        if active_tool:
            payload["active_tool"] = active_tool
        return payload

    async def list_sessions(
        self, *, user_id: str, limit: int | None = 50
    ) -> list[dict[str, Any]]:
        if _valid_id(user_id, user=True) is None:
            raise APIError(400, "BAD_USER_ID", "user_id 格式不合法")
        if limit is not None:
            limit = max(1, min(limit, 100))
        self._hydrate_persisted_runs(
            limit=None if limit is None else 200,
            summary_only=True,
            user_id=user_id,
        )
        hidden = self.history.hidden_sessions(user_id)
        records = [
            item
            for item in self.records.values()
            if item.user_id == user_id
            and not item.replay
            and item.session_id
            and item.session_id not in hidden
        ]
        records.sort(key=lambda item: item.created_at, reverse=True)
        output: dict[str, dict[str, Any]] = {}
        earliest_created: dict[str, str] = {}
        has_planning_title: dict[str, bool] = {}
        has_planning_meta: dict[str, bool] = {}
        for item in records:
            raw_q = self._request_query(item)
            is_direct = detect_direct_tool_mention(raw_q, item.reply_to) is not None
            parsed_q = parse_intent(raw_q)
            it_dest = ""
            it_days: int | None = None
            if isinstance(item.itinerary, dict):
                req_s = item.itinerary.get("request_summary")
                it_dest = str(
                    (req_s.get("destination") if isinstance(req_s, dict) else None)
                    or item.itinerary.get("destination")
                    or ""
                ).strip()
                raw_it_days = item.itinerary.get("days")
                if isinstance(raw_it_days, list) and raw_it_days:
                    it_days = len(raw_it_days)
            q_dest = str(parsed_q.get("destination") or "").strip()
            q_days = parsed_q.get("days") if isinstance(parsed_q.get("days"), int) else None
            item_dest = it_dest or q_dest
            cand_days = it_days or q_days
            cand_title = _clean_session_title(raw_q, destination=item_dest)
            is_planning_cand = bool(cand_title) and not is_direct and not is_retry_request(raw_q)
            current = output.get(item.session_id)
            item_pub = None if item.summary_only else self.public_record(item)
            item_status = item.status if item_pub is None else item_pub["status"]
            item_verification_status = (
                item.verification_status
                if item_pub is None
                else item_pub["verification_status"]
            )
            if current is None:
                earliest_created[item.session_id] = item.created_at
                has_planning_title[item.session_id] = is_planning_cand
                has_planning_meta[item.session_id] = bool(item_dest and is_planning_cand)
                current = {
                    "session_id": item.session_id,
                    "user_id": item.user_id,
                    "created_at": item.created_at,
                    "updated_at": item.ended_at or item.created_at,
                    "run_count": 1,
                    "latest_run_id": item.run_id,
                    "latest_status": item_status,
                    "latest_verification_status": item_verification_status,
                    "title": cand_title,
                    "destination": item_dest or None,
                    "days": cand_days,
                }
                output[item.session_id] = current
            else:
                current["run_count"] += 1
                should_take_title = False
                if is_planning_cand:
                    if not has_planning_title[item.session_id] or item.created_at <= earliest_created[item.session_id]:
                        should_take_title = True
                elif (
                    not has_planning_title[item.session_id]
                    and cand_title
                    and (not current["title"] or item.created_at <= earliest_created[item.session_id])
                ):
                    should_take_title = True
                if should_take_title:
                    current["title"] = cand_title
                    earliest_created[item.session_id] = item.created_at
                    if is_planning_cand:
                        has_planning_title[item.session_id] = True
                if item_dest and (
                    it_dest
                    or (is_planning_cand and not has_planning_meta[item.session_id])
                    or not current.get("destination")
                ):
                    current["destination"] = item_dest
                    if cand_days:
                        current["days"] = cand_days
                    if is_planning_cand:
                        has_planning_meta[item.session_id] = True
                elif cand_days and not current.get("days") and is_planning_cand:
                    current["days"] = cand_days
                if item.created_at > current["created_at"]:
                    current.update(
                        {
                            "created_at": item.created_at,
                            "updated_at": item.ended_at or item.created_at,
                            "latest_run_id": item.run_id,
                            "latest_status": item_status,
                            "latest_verification_status": item_verification_status,
                        }
                    )
        # A persisted store may contain sessions from an earlier process.  It
        # is queried only through the manager-owned connection, never by path.
        memory = await self._ensure_memory()
        rows: list[dict[str, Any]] = []
        list_sessions_fn = getattr(memory, "list_sessions", None)
        if callable(list_sessions_fn):
            try:
                rows = list(list_sessions_fn(user_id))
            except sqlite3.Error as error:
                log.debug("memory session query failed: %s", error)
        else:
            conn = getattr(memory, "conn", None)
            if conn is not None:
                lock = getattr(memory, "_lock", None)
                try:
                    with lock if lock is not None else nullcontext():
                        cols = {
                            str(col_row[1])
                            for col_row in conn.execute("PRAGMA table_info(sessions)").fetchall()
                        }
                        has_summary = "summary" in cols
                        select_sql = (
                            "SELECT session_id,user_id,started_at,ended_at,turn_count"
                            + (",summary" if has_summary else "")
                            + " FROM sessions WHERE user_id=? ORDER BY started_at DESC"
                        )
                        rows = [dict(r) for r in conn.execute(select_sql, (user_id,)).fetchall()]
                except sqlite3.Error as error:
                    log.debug("memory session query failed: %s", error)
        for row in rows:
            session_id = str(row["session_id"])
            if session_id in hidden:
                continue
            turn_count = int(row["turn_count"] or 0)
            mem_title = _title_from_memory_summary(row.get("summary"))
            if session_id not in output and turn_count == 0 and not mem_title:
                continue
            output.setdefault(
                session_id,
                {
                    "session_id": session_id,
                    "user_id": user_id,
                    "created_at": row["started_at"],
                    "updated_at": row["ended_at"] or row["started_at"],
                    "run_count": turn_count,
                    "latest_run_id": None,
                    "latest_status": None,
                    "latest_verification_status": None,
                    "title": mem_title,
                },
            )
        sessions = sorted(output.values(), key=lambda item: item["updated_at"], reverse=True)[:limit]
        pending = []
        for session in sessions:
            record = self.records.get(session["latest_run_id"])
            if record and record.summary_only and record.trace_path is not None:
                pending.append((session, record.trace_path, self._request_query(record)))

        def inspect_companion(
            path: Path, query: str
        ) -> tuple[bool, str, int | None, str | None]:
            companion = _safe_companion_path(path, self.trace_dir, ".itinerary.json")
            comp_itinerary = _load_json_object(companion)
            _, mismatch = _destination_context(query, comp_itinerary)
            comp_dest = ""
            comp_days: int | None = None
            inferred_verification: str | None = None
            if isinstance(comp_itinerary, dict):
                req_sum = comp_itinerary.get("request_summary")
                comp_dest = str(
                    (req_sum.get("destination") if isinstance(req_sum, dict) else None)
                    or comp_itinerary.get("destination")
                    or ""
                ).strip()
                raw_days = comp_itinerary.get("days")
                if isinstance(raw_days, list) and raw_days:
                    comp_days = len(raw_days)
                inferred_verification = _infer_verification_status_from_itinerary(
                    comp_itinerary
                )
            return mismatch is not None, comp_dest, comp_days, inferred_verification

        limiter = asyncio.Semaphore(8)

        async def check_companion(
            path: Path, query: str
        ) -> tuple[bool, str, int | None, str | None]:
            async with limiter:
                return await asyncio.to_thread(inspect_companion, path, query)

        companion_results = await asyncio.gather(
            *(check_companion(path, query) for _, path, query in pending)
        )
        for (session, _, _), (
            mismatch,
            comp_dest,
            comp_days,
            inferred_verification,
        ) in zip(pending, companion_results, strict=True):
            if mismatch:
                session["latest_status"] = "failed"
                session["latest_verification_status"] = None
            elif (
                session.get("latest_verification_status") is None
                and session.get("latest_status") == "submitted"
                and inferred_verification is not None
            ):
                session["latest_verification_status"] = inferred_verification
            if not session.get("destination") and comp_dest:
                session["destination"] = comp_dest
            if not session.get("days") and comp_days:
                session["days"] = comp_days
            if not session.get("title"):
                session["title"] = "旅行规划会话"
        return sessions

    async def session_timeline(
        self, session_id: str, *, user_id: str
    ) -> dict[str, Any]:
        """Aggregate chronological turns, messages, projected events, and latest itinerary for one session."""
        sid = _valid_id(session_id)
        if sid is None:
            raise APIError(400, "BAD_SESSION_ID", "session_id 格式不合法")
        uid = _valid_id(user_id, user=True)
        if uid is None:
            raise APIError(400, "BAD_USER_ID", "user_id 格式不合法")
        if sid in self.history.hidden_sessions(uid):
            raise APIError(404, "SESSION_NOT_FOUND", "找不到该会话")

        matched: list[RunRecord] = []
        if self.run_service is not None:
            from agent.storage.db import LOCAL_TENANT

            with self.run_service.db.transaction() as conn:
                run_ids = [
                    str(row[0])
                    for row in conn.execute(
                        "SELECT run_id FROM runs WHERE tenant_id=? AND session_id=? ORDER BY created_at ASC, rowid ASC",
                        (LOCAL_TENANT, sid),
                    ).fetchall()
                ]
            for run_id in run_ids:
                try:
                    matched.append(self.get(run_id, user_id=uid))
                except APIError:
                    continue
        else:
            self._hydrate_persisted_runs(limit=None, summary_only=True, user_id=uid)
            candidates = [
                item
                for item in self.records.values()
                if item.session_id == sid and item.user_id == uid and not item.replay
            ]
            candidates.sort(key=lambda item: (item.created_at, item.run_id))
            for item in candidates:
                try:
                    matched.append(self.get(item.run_id, user_id=uid))
                except APIError:
                    continue

        if not matched:
            raise APIError(404, "SESSION_NOT_FOUND", "找不到该会话")
        matched.sort(key=lambda item: (item.created_at, item.run_id))

        pubs: list[dict[str, Any]] = []
        run_entries: list[dict[str, Any]] = []
        messages: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []

        for record in matched:
            pub = self.public_record(record, include_history=True)
            pubs.append(pub)
            run_id = pub["run_id"]
            run_entry: dict[str, Any] = {
                "run_id": run_id,
                "status": pub["status"],
                "verification_status": pub.get("verification_status"),
                "query": pub["query"],
                "answer": pub["answer"],
                "error": pub["error"],
                "model_profile": pub["model_profile"],
                "created_at": pub["created_at"],
                "started_at": pub["started_at"],
                "ended_at": pub["ended_at"],
                "has_itinerary": isinstance(pub.get("itinerary"), dict) and bool(pub["itinerary"]),
            }
            if isinstance(pub.get("reply_to"), dict):
                run_entry["reply_to"] = pub["reply_to"]
            run_entries.append(run_entry)

            user_msg: dict[str, Any] = {
                "id": f"history-{run_id}-user",
                "role": "user",
                "content": pub["query"],
                "created_at": pub["created_at"],
                "run_id": run_id,
            }
            if isinstance(pub.get("reply_to"), dict):
                user_msg["reply_to"] = pub["reply_to"]
            messages.append(user_msg)

            hist_messages = pub.get("messages") or []
            last_hist_assistant = next(
                (
                    str(msg.get("content") or "")
                    for msg in reversed(hist_messages)
                    if isinstance(msg, dict)
                    and msg.get("role") == "assistant"
                    and str(msg.get("content") or "").strip()
                ),
                "",
            )
            assistant_text = (
                str(pub.get("answer") or "").strip()
                or last_hist_assistant
                or str(pub.get("error") or "").strip()
            )
            if assistant_text:
                messages.append(
                    {
                        "id": f"history-{run_id}-assistant",
                        "role": "assistant",
                        "content": assistant_text,
                        "created_at": pub.get("ended_at") or pub["created_at"],
                        "run_id": run_id,
                    }
                )

            for raw_ev in pub.get("events") or []:
                if not isinstance(raw_ev, dict):
                    continue
                if raw_ev.get("event") in {"answer_delta", "thinking_delta"}:
                    continue
                projected = dict(raw_ev)
                projected["run_id"] = projected.get("run_id") or run_id
                events.append(projected)

        latest_pub = pubs[-1]
        itinerary_pub = next(
            (p for p in reversed(pubs) if isinstance(p.get("itinerary"), dict) and p["itinerary"]),
            None,
        )
        latest_itinerary = itinerary_pub["itinerary"] if itinerary_pub else None
        destination_hint = str(
            (itinerary_pub or {}).get("destination_hint")
            or latest_pub.get("destination_hint")
            or ((latest_itinerary or {}).get("destination") if isinstance(latest_itinerary, dict) else "")
            or ""
        )
        destination_images = list(
            (itinerary_pub or {}).get("destination_images")
            or latest_pub.get("destination_images")
            or []
        )

        title = ""
        for pub in pubs:
            q = str(pub.get("query") or "")
            if is_retry_request(q) or detect_direct_tool_mention(q, pub.get("reply_to")) is not None:
                continue
            cand = _clean_session_title(q, destination=destination_hint)
            if cand:
                title = cand
                break
        if not title:
            for pub in pubs:
                cand = _clean_session_title(str(pub.get("query") or ""), destination=destination_hint)
                if cand:
                    title = cand
                    break
        if not title:
            title = f"{destination_hint} 行程" if destination_hint else "旅行规划会话"

        active_enrichment: dict[str, Any] | None = None
        for record in reversed(matched):
            if record.enrichment_task is not None and not record.enrichment_task.done():
                pub_enrich = self._public_enrichment(record)
                if isinstance(pub_enrich, dict) and pub_enrich.get("status") == "running":
                    active_enrichment = {"run_id": record.run_id, **pub_enrich}
                    break

        return {
            "session_id": sid,
            "title": title,
            "run_count": len(run_entries),
            "latest_run_id": latest_pub["run_id"],
            "itinerary_run_id": itinerary_pub["run_id"] if itinerary_pub else None,
            "itinerary_status": itinerary_pub["status"] if itinerary_pub else None,
            "itinerary_verification_status": itinerary_pub.get("verification_status") if itinerary_pub else None,
            "latest_status": latest_pub["status"],
            "latest_verification_status": latest_pub.get("verification_status"),
            "destination_hint": destination_hint,
            "destination_images": destination_images,
            "itinerary": latest_itinerary,
            "runs": run_entries,
            "messages": messages,
            "events": events,
            **({"active_enrichment": active_enrichment} if active_enrichment is not None else {}),
        }

    async def undo_run(self, run_id: str, *, user_id: str = LOCAL_USER_ID) -> dict[str, Any]:
        from agent.web.research import save_itinerary

        if _valid_id(run_id) is not None and run_id not in self.records and self.run_service is None:
            self._hydrate_persisted_runs(user_id=user_id)
        record = self.get(run_id, user_id=user_id)
        if record.replay:
            raise APIError(409, "REPLAY_READ_ONLY", "回放记录为只读视图，不支持修改或撤销。")
        if record.status in {"queued", "running", "cancelling", "waiting_approval"}:
            raise APIError(409, "RUN_ACTIVE", "行程仍在生成中，完成后才可撤销改动")
        lock = self._research_lock(record.run_id)
        async with lock:
            record = self.get(run_id, user_id=user_id)
            if (
                record.status in {"failed", "cancelled", "timeout"}
                or not isinstance(record.itinerary, dict)
                or not record.itinerary.get("days")
            ):
                raise APIError(404, "UNDO_UNAVAILABLE", "当前轮次没有可撤销的上一版快照")
            if record.session_id:
                latest_itin = self._latest_session_itinerary_record(record.session_id, user_id)
                if latest_itin is not None and latest_itin.run_id != record.run_id:
                    raise APIError(404, "UNDO_UNAVAILABLE", "已有更新版本的行程，当前历史轮次不支持撤销")
            prev_itin, validation = record.previous_itinerary, record.previous_validation
            if self.run_service is None:
                snapshot = _load_json_object(self._owned_path(record, "previous_itinerary.json"))
                if snapshot and isinstance(snapshot.get("itinerary"), dict):
                    prev_itin = snapshot["itinerary"]
                    validation = snapshot.get("validation")
                elif snapshot and snapshot.get("days"):
                    prev_itin, validation = snapshot, None
            if not isinstance(prev_itin, dict) or not prev_itin.get("days"):
                raise APIError(404, "UNDO_UNAVAILABLE", "当前轮次没有可撤销的上一版快照")

            current_itin = record.itinerary
            diff = build_itinerary_diff(current_itin, prev_itin) if isinstance(current_itin, dict) else None
            undo_diff = dict(diff or {"items": [], "changed_sections": ["days"]})
            undo_diff["headline"] = "已撤销本次改动，恢复为上一版行程"

            validation = validation if isinstance(validation, dict) else {}
            verification_status = _clean_verification_status(validation.get("verification_status"))
            issues = validation.get("issues")
            save_itinerary(
                self, record, prev_itin,
                answer=validation.get("answer") or prev_itin.get("answer") or "已撤销本次改动，恢复为上一版行程。",
                issues=issues if isinstance(issues, list) else [],
                validation=verification_status or "evidence_unverified",
                update_previous=True,
            )
            trace_path = record.trace_path or self._owned_path(record, "jsonl")
            if trace_path is not None and trace_path.exists():
                with suppress(OSError):
                    append_event(trace_path, record.run_id, "itinerary_diff", diff=undo_diff)
            return {
                "run_id": record.run_id,
                "session_id": record.session_id,
                "itinerary": _public_value(record.itinerary, key="itinerary", text_limit=MAX_ANSWER_CHARS),
                "verification_status": record.verification_status,
                "issues": _public_value(record.issues),
                "diff": _public_value(undo_diff),
            }

    async def replan_from_now(
        self,
        run_id: str,
        *,
        user_id: str = LOCAL_USER_ID,
        day_index: int = 0,
        current_time: str | None = None,
        skip_titles: list[str] | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        from agent.itinerary.emergency_replan import replan_day_from_now
        from agent.itinerary.validation import check_itinerary
        from agent.web.research import save_itinerary

        if _valid_id(run_id) is not None and run_id not in self.records and self.run_service is None:
            self._hydrate_persisted_runs(user_id=user_id)
        record = self.get(run_id, user_id=user_id)
        if record.replay:
            raise APIError(409, "REPLAY_READ_ONLY", "回放记录为只读视图，不支持应急重排。")
        if record.status in {"queued", "running", "cancelling", "waiting_approval"}:
            raise APIError(409, "RUN_ACTIVE", "行程仍在生成中，完成后才可应急重排")

        lock = self._research_lock(record.run_id)
        async with lock:
            record = self.get(run_id, user_id=user_id)
            current_itin = record.itinerary
            if not isinstance(current_itin, dict) or not current_itin.get("days"):
                raise APIError(404, "ITINERARY_UNAVAILABLE", "当前没有可重排的行程")

            days = current_itin.get("days") or []
            if not (0 <= day_index < len(days)):
                raise APIError(400, "INVALID_DAY_INDEX", f"第 {day_index + 1} 天不存在")

            result = replan_day_from_now(
                current_itin,
                day_index=day_index,
                current_time=current_time,
                skip_titles=skip_titles,
                reason=reason,
            )
            diff = None
            if result["changed"]:
                updated = result["itinerary"]
                diff = dict(
                    build_itinerary_diff(current_itin, updated)
                    or {"items": [], "changed_sections": ["days"]}
                )
                diff["headline"] = result["summary"]
                checked = check_itinerary(updated)
                issues = [*checked["issues"], "emergency_replan_pending: 重排后的路线和时间需要重新核验"]
                save_itinerary(
                    self, record, updated,
                    answer=str(updated.get("answer") or result["summary"]),
                    issues=issues,
                    validation="evidence_unverified",
                    previous={"itinerary": current_itin, "validation": self._version_validation(record)},
                    update_previous=True,
                )
                trace_path = record.trace_path or self._owned_path(record, "jsonl")
                if trace_path is not None and trace_path.exists():
                    with suppress(OSError):
                        append_event(trace_path, record.run_id, "itinerary_diff", diff=diff)

            return {
                "run_id": record.run_id,
                "session_id": record.session_id,
                "itinerary": _public_value(record.itinerary, key="itinerary", text_limit=MAX_ANSWER_CHARS),
                "verification_status": record.verification_status,
                "issues": _public_value(record.issues),
                "diff": _public_value(diff),
                "summary": _short_text(result["summary"]),
                "kept_past": _public_value(result["kept_past"]),
                "kept_upcoming": _public_value(result["kept_upcoming"]),
                "dropped": _public_value(result["dropped"]),
                "compressed": _public_value(result["compressed"]),
                "now_clock": _short_text(result["now_clock"], 64),
            }

    async def list_memories(self, *, user_id: str = LOCAL_USER_ID) -> list[dict[str, Any]]:
        uid = _valid_id(user_id, user=True)
        if uid is None:
            raise APIError(401, "AUTH_REQUIRED", "当前身份无效。")
        memory = await self._ensure_memory()
        if memory is None:
            return []
        return list(memory.list_active(uid))

    async def add_memory(
        self, content: str, *, category: str = "preference", user_id: str = LOCAL_USER_ID
    ) -> dict[str, Any]:
        uid = _valid_id(user_id, user=True)
        if uid is None:
            raise APIError(401, "AUTH_REQUIRED", "当前身份无效。")
        memory = await self._ensure_memory()
        if memory is None:
            raise APIError(503, "MEMORY_UNAVAILABLE", "当前未启用长期记忆库")
        try:
            return memory.add_manual(uid, content, category=category)
        except ValueError as error:
            raise APIError(400, "BAD_MEMORY", str(error)) from error

    async def delete_memory(self, memory_id: str, *, user_id: str = LOCAL_USER_ID) -> bool:
        uid = _valid_id(user_id, user=True)
        if uid is None:
            raise APIError(401, "AUTH_REQUIRED", "当前身份无效。")
        mid = str(memory_id or "").strip()
        if not mid or len(mid) > 64:
            raise APIError(400, "BAD_MEMORY_ID", "memory_id 格式不合法")
        memory = await self._ensure_memory()
        if memory is None:
            raise APIError(503, "MEMORY_UNAVAILABLE", "当前未启用长期记忆库")
        deleted = bool(memory.delete_by_id(uid, mid))
        if not deleted:
            raise APIError(404, "MEMORY_NOT_FOUND", "找不到可删除的记忆条目")
        return True

    def usage_summary(self, *, user_id: str = LOCAL_USER_ID, limit: int = 200) -> dict[str, Any]:
        """Aggregate per-user token usage and static CNY cost estimates across owned traces."""
        uid = _valid_id(user_id, user=True)
        if uid is None:
            raise APIError(401, "AUTH_REQUIRED", "当前身份无效。")
        bounded_limit = max(1, min(int(limit), 500))
        if self.run_service is not None:
            from agent.storage.db import LOCAL_TENANT

            with self.run_service.db.transaction() as conn:
                ids = [
                    row[0]
                    for row in conn.execute(
                        "SELECT run_id FROM runs WHERE tenant_id=? AND user_id=? ORDER BY created_at DESC LIMIT ?",
                        (LOCAL_TENANT, uid, bounded_limit),
                    )
                ]
            for run_id in ids:
                try:
                    self.get(run_id, user_id=uid)
                except APIError:
                    continue
        else:
            self._hydrate_persisted_runs(limit=bounded_limit, summary_only=True, user_id=uid)

        owned = sorted(
            (
                item
                for item in self.records.values()
                if item.user_id == uid and not item.replay
            ),
            key=lambda item: item.created_at,
            reverse=True,
        )[:bounded_limit]

        prices = load_model_prices()
        trace_root = self.trace_dir.resolve()
        total_prompt = 0
        total_completion = 0
        total_cached = 0
        total_cost = 0.0
        unpriced_tokens = 0
        runs_with_usage = 0
        by_model: dict[str, dict[str, Any]] = {}
        recent_runs: list[dict[str, Any]] = []

        def _account_model_usage(
            model_name: str,
            pt: int,
            ct: int,
            cached: int,
            seen_models: set[str],
            *,
            is_local: bool,
        ) -> float | None:
            cost = 0.0 if is_local else estimate_usage_cost_cny(
                {"prompt_tokens": pt, "completion_tokens": ct, "cached_tokens": cached},
                model_name,
                prices,
            )
            bucket = by_model.get(model_name)
            if bucket is None:
                bucket = {
                    "model": model_name,
                    "runs": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_cny": 0.0,
                    "is_free_or_local": True,
                }
                by_model[model_name] = bucket
            if model_name not in seen_models:
                bucket["runs"] += 1
                seen_models.add(model_name)
            bucket["prompt_tokens"] += pt
            bucket["completion_tokens"] += ct
            bucket["cached_tokens"] += cached
            bucket["total_tokens"] += pt + ct
            bucket_cost = bucket["estimated_cost_cny"]
            bucket["estimated_cost_cny"] = bucket_cost + cost if bucket_cost is not None and cost is not None else None
            bucket["is_free_or_local"] &= is_local or is_free_or_local_model(model_name, prices)
            return cost

        for record in owned:
            active_model = str(record.model_profile or "").strip() or "unknown"
            active_is_local = False
            run_prompt = 0
            run_completion = 0
            run_cached = 0
            run_cost = 0.0
            run_unpriced_tokens = 0
            seen_models: set[str] = set()
            model_tokens_in_run: dict[str, int] = {}
            legacy_end_tokens = 0

            trace_path = record.trace_path or (self.trace_dir / f"{record.run_id}.jsonl")
            raw_lines: list[str] = []
            try:
                resolved = trace_path.resolve()
                resolved.relative_to(trace_root)
                if resolved.is_file():
                    raw_lines = resolved.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError, ValueError):
                raw_lines = []

            for line in raw_lines:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                kind = event.get("event")
                if kind in {"run_start", "model_fallback"}:
                    cand_model = event.get("model") or event.get("model_profile")
                    if isinstance(cand_model, str) and cand_model.strip():
                        active_model = cand_model.strip()
                        active_is_local = event.get("llm_provider") == "ollama"
                if kind in {"plan_created", "replan", "llm_response", "guard_trigger"}:
                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        try:
                            pt = max(0, int(usage.get("prompt_tokens") or 0))
                        except (TypeError, ValueError):
                            pt = 0
                        try:
                            ct = max(0, int(usage.get("completion_tokens") or 0))
                        except (TypeError, ValueError):
                            ct = 0
                        try:
                            raw_cached = max(0, int(usage.get("cached_tokens") or 0))
                        except (TypeError, ValueError):
                            raw_cached = 0
                        cached = min(pt, raw_cached)
                        if pt > 0 or ct > 0:
                            cost = _account_model_usage(
                                active_model, pt, ct, cached, seen_models, is_local=active_is_local
                            )
                            if cost is None:
                                run_unpriced_tokens += pt + ct
                            else:
                                run_cost += cost
                            run_prompt += pt
                            run_completion += ct
                            run_cached += cached
                            model_tokens_in_run[active_model] = (
                                model_tokens_in_run.get(active_model, 0) + pt + ct
                            )
                elif kind == "run_end" and isinstance(event.get("tokens"), int) and not isinstance(event.get("tokens"), bool):
                    if event["tokens"] > 0:
                        legacy_end_tokens = max(legacy_end_tokens, int(event["tokens"]))

            if run_prompt == 0 and run_completion == 0 and legacy_end_tokens > 0:
                cost = _account_model_usage(
                    active_model, legacy_end_tokens, 0, 0, seen_models, is_local=active_is_local
                )
                if cost is None:
                    run_unpriced_tokens += legacy_end_tokens
                else:
                    run_cost += cost
                run_prompt = legacy_end_tokens
                model_tokens_in_run[active_model] = legacy_end_tokens

            if run_prompt > 0 or run_completion > 0:
                runs_with_usage += 1
            total_prompt += run_prompt
            total_completion += run_completion
            total_cached += run_cached
            total_cost += run_cost
            unpriced_tokens += run_unpriced_tokens

            if len(recent_runs) < 15:
                primary_model = (
                    max(model_tokens_in_run.items(), key=lambda pair: pair[1])[0]
                    if model_tokens_in_run
                    else active_model
                )
                dest_hint = ""
                if isinstance(record.itinerary, dict):
                    req_sum = record.itinerary.get("request_summary")
                    dest_hint = str(
                        (req_sum.get("destination") if isinstance(req_sum, dict) else None)
                        or record.itinerary.get("destination")
                        or ""
                    ).strip()
                if not dest_hint and record.query:
                    dest_hint = str(parse_intent(record.query).get("destination") or "").strip()
                recent_runs.append(
                    {
                        "run_id": record.run_id,
                        "query": _short_text(strip_chat_mentions(record.query or ""), 80),
                        "destination_hint": dest_hint,
                        "created_at": record.created_at,
                        "status": record.status,
                        "model": primary_model,
                        "prompt_tokens": run_prompt,
                        "completion_tokens": run_completion,
                        "cached_tokens": run_cached,
                        "total_tokens": run_prompt + run_completion,
                        "estimated_cost_cny": None if run_unpriced_tokens else round(run_cost, 4),
                    }
                )

        by_model_list = [
            {
                **entry,
                "estimated_cost_cny": (
                    None if entry["estimated_cost_cny"] is None else round(entry["estimated_cost_cny"], 4)
                ),
            }
            for entry in sorted(
                by_model.values(),
                key=lambda item: (item["total_tokens"], item["runs"]),
                reverse=True,
            )
        ]
        from agent.integrations.quota import get_quota_store

        try:
            external_quotas = get_quota_store().snapshot()
        except Exception:  # noqa: BLE001
            external_quotas = {}
        return {
            "total_runs": len(owned),
            "runs_with_usage": runs_with_usage,
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_cached_tokens": total_cached,
            "total_tokens": total_prompt + total_completion,
            "cache_hit_rate": round(total_cached / total_prompt, 4) if total_prompt > 0 else 0.0,
            "estimated_cost_cny": (
                None if unpriced_tokens and unpriced_tokens == total_prompt + total_completion else round(total_cost, 4)
            ),
            "unpriced_tokens": unpriced_tokens,
            "pricing_note": "费用按 config/models.yaml 的每百万 token 单价估算，金额为人民币，仅供参考。",
            "by_model": by_model_list,
            "recent_runs": recent_runs,
            "external_quotas": external_quotas,
        }

    async def clear_history(self, *, user_id: str) -> dict[str, Any]:
        sessions = await self.list_sessions(user_id=user_id, limit=None)
        protected = {
            item.session_id
            for item in self.records.values()
            if item.user_id == user_id
            and item.status in {"queued", "running", "waiting_approval", "cancelling"}
        }
        session_ids = [
            item["session_id"]
            for item in sessions
            if item["session_id"] not in protected
        ]
        batch_id, count = self.history.clear(user_id, session_ids)
        return {
            "cleared_count": count,
            "undo_token": batch_id,
            "protected_session_ids": sorted(protected),
        }

    async def shutdown(self) -> None:
        tasks = [
            item.task
            for item in self.records.values()
            if item.task and not item.task.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        background = list(self._background_tasks)
        for task in background:
            if not task.done():
                task.cancel()
        if background:
            await asyncio.gather(*background, return_exceptions=True)
        from agent.runtime import finalization

        finalization_tasks = [
            task
            for task in list(finalization._BACKGROUND_TASKS)
            if isinstance(task, asyncio.Task) and not task.done()
        ]
        for task in finalization_tasks:
            task.cancel()
        if finalization_tasks:
            await asyncio.gather(*finalization_tasks, return_exceptions=True)
        self._event_readers.clear()
        async with self._registry_lock:
            gateway = self._gateway
            self._registry = None
            self._gateway = None
            self._registry_dirty = False
            pending_gateways = list(self._closing_gateways.values())
        if gateway is not None and id(gateway) not in self._closing_gateways:
            pending_gateways.append(gateway)
        for gw in pending_gateways:
            await self._close_gateway(gw, label="gateway shutdown")
        memory = self._memory
        if memory is not _MISSING and memory is not None:
            try:
                memory.close()
            except Exception as error:  # noqa: BLE001 - shutdown must be best effort
                log.debug("memory shutdown failed: %s", error)
        from agent.llm.router import aclose_retired_routers, reset_router

        reset_router()
        await aclose_retired_routers()


async def _default_registry_factory(*, auth_mode: str | None = None) -> Any:
    from agent.integrations.setup import build_registry

    return await build_registry(artifacts=artifacts_dir(), auth_mode=auth_mode)


async def _default_run_agent(query: str, **kwargs: Any) -> dict[str, Any]:
    from agent.runtime.orchestrator import run_agent

    return await run_agent(query, **kwargs)


def _default_memory_factory() -> Any:
    from agent.config import settings

    if not settings.memory_enabled:
        return None
    from agent.memory.store import MemoryStore

    return MemoryStore()
