"""Opt-in local worker; HTTP queues only when AGENT_RUN_DB_PATH is set."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import signal
import sqlite3
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
from openai import APIConnectionError, APITimeoutError

from agent.runtime.progress import _accepts_explicit_kwarg
from agent.runtime.service import RunService
from agent.runtime.trace import Trace, append_event, mask, replay
from agent.storage.db import DEFAULT_DB_PATH, RunDatabase

log = logging.getLogger(__name__)
Executor = Callable[[dict[str, Any], Callable[[], bool]], Awaitable[dict[str, Any]]]


class _CooperativeStop(BaseException):
    """Bypass planner/tool fallback handlers that deliberately catch Exception."""


def _check_stop(should_stop: Callable[[], bool]) -> None:
    if should_stop():
        raise _CooperativeStop()


class _CheckedRegistry:
    def __init__(self, registry: Any, should_stop: Callable[[], bool]) -> None:
        self._registry = registry
        self._should_stop = should_stop

    def __getattr__(self, name: str) -> Any:
        return getattr(self._registry, name)

    @property
    def has_result_filter(self) -> bool:
        from agent.runtime.direct_tool import _registry_supports_result_filter

        return _registry_supports_result_filter(self._registry)

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        _check_stop(self._should_stop)
        result = await self._registry.execute(*args, **kwargs)
        _check_stop(self._should_stop)
        return result


class _CheckedProvider:
    def __init__(self, provider: Any, should_stop: Callable[[], bool]) -> None:
        self._provider = provider
        self._should_stop = should_stop

    def __getattr__(self, name: str) -> Any:
        return getattr(self._provider, name)

    async def complete(self, *args: Any, **kwargs: Any) -> Any:
        _check_stop(self._should_stop)
        result = await self._provider.complete(*args, **kwargs)
        _check_stop(self._should_stop)
        return result

    async def complete_streamed(
        self,
        *args: Any,
        on_thinking: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> Any:
        _check_stop(self._should_stop)
        if on_thinking is not None and _accepts_explicit_kwarg(
            getattr(self._provider, "complete_streamed", None), "on_thinking"
        ):
            kwargs["on_thinking"] = on_thinking
        result = await self._provider.complete_streamed(*args, **kwargs)
        _check_stop(self._should_stop)
        return result


def _resolve_trace_dir(trace_dir: str | Path) -> Path:
    from agent.paths import data_root, is_frozen, runs_dir

    if trace_dir is None or str(trace_dir) == "runs":
        return runs_dir().resolve()
    candidate = Path(trace_dir).expanduser()
    if not candidate.is_absolute() and is_frozen():
        candidate = data_root() / candidate
    return candidate.resolve()


def _archive_retry_trace(run_id: str, trace_dir: str | Path, attempts: Any) -> None:
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts <= 1:
        return
    resolved_dir = _resolve_trace_dir(trace_dir)
    trace_path = resolved_dir / f"{run_id}.jsonl"
    if not trace_path.is_file():
        return
    archive_path = resolved_dir / f"{run_id}.attempt-{attempts - 1}.jsonl"
    try:
        os.replace(trace_path, archive_path)
    except OSError:
        trace_path.unlink(missing_ok=True)


def _load_db_session_records(session_id: str, user_id: str) -> list[dict[str, Any]]:
    from agent.config import configured_env

    db_value = configured_env("AGENT_RUN_DB_PATH", "run_db_path")
    if not db_value:
        return []
    db_path = Path(db_value)
    if not db_path.is_file():
        return []
    try:
        with RunDatabase(db_path).transaction() as conn:
            rows = conn.execute(
                "SELECT run_id, session_id, user_id, status, query, options_json, result_json, created_at "
                "FROM runs WHERE session_id=? AND user_id=?",
                (session_id, user_id),
            ).fetchall()
            return [dict(row) for row in rows]
    except (OSError, sqlite3.Error):
        return []


async def execute_agent(job: dict[str, Any], should_stop: Callable[[], bool], *,
                        trace_dir: str | Path = "runs") -> dict[str, Any]:
    """Check cancellation/lease at model and tool boundaries without killing calls."""
    _check_stop(should_stop)
    from agent.config import effective_auth_mode, settings
    if effective_auth_mode() == "private":
        from agent.user_settings import apply_user_settings

        apply_user_settings()
    from agent.integrations.setup import build_registry
    from agent.llm.router import (
        aclose_retired_routers,
        build_run_provider,
        get_router,
        router_lease,
    )
    from agent.memory.store import MemoryStore
    from agent.planning.direct_tool import detect_direct_tool_mention
    from agent.planning.intent import parse_intent
    from agent.runtime.direct_tool import run_direct_tool
    from agent.runtime.execution_context import (
        bind_run_execution_context,
        collect_reusable_session_evidence,
        emit_group_mediation_trace,
        prepare_effective_query,
        resolve_direct_previous,
    )
    from agent.runtime.orchestrator import run_agent

    opts = job.get("options") if isinstance(job.get("options"), dict) else {}
    registry = None
    gateway = None
    trace = None
    memory = None
    memory_task: asyncio.Task[Any] | None = None
    terminal_trace_event: tuple[str, dict[str, Any]] | None = None
    started_monotonic = time.monotonic()
    try:
        registry, gateway = await build_registry()
        _archive_retry_trace(job["run_id"], trace_dir, job.get("attempts"))
        trace = Trace(run_id=job["run_id"], trace_dir=str(trace_dir))
        if settings.memory_enabled and not opts.get("skip_memory"):
            memory = MemoryStore()
        _check_stop(should_stop)
        checked_registry = _CheckedRegistry(registry, should_stop)
        reply_to = opts.get("reply_to") if isinstance(opts.get("reply_to"), dict) else None
        prev_itinerary = opts.get("previous_itinerary") if isinstance(opts.get("previous_itinerary"), dict) else None
        direct_intent = detect_direct_tool_mention(job["query"], reply_to)
        if direct_intent is not None:
            direct_records = opts.get("direct_previous_records") or ()
            if not direct_records and prev_itinerary is None and job.get("session_id"):
                direct_records = _load_db_session_records(job["session_id"], job["user_id"])
            direct_previous = resolve_direct_previous(
                prev_itinerary,
                session_id=job["session_id"],
                user_id=job["user_id"],
                exclude_run_id=job["run_id"],
                records=direct_records,
            )
            with bind_run_execution_context(
                previous_itinerary=direct_previous,
                reply_to=reply_to,
                deep_research=bool(opts.get("deep_research", False)),
            ):
                return await run_direct_tool(
                    direct_intent,
                    job["query"],
                    registry=checked_registry,
                    trace=trace,
                    previous_itinerary=direct_previous,
                    session_id=job["session_id"],
                    user_id=job["user_id"],
                    model_profile=job["model_profile"],
                    reply_to=reply_to,
                    memory=memory,
                )
        emit_group_mediation_trace(
            trace,
            query=job["query"],
            destination_hint=str(opts.get("destination_hint") or ""),
        )
        provider, model, _profile = build_run_provider(
            trace, profile_id=job["model_profile"],
            wrap=lambda item: _CheckedProvider(item, should_stop),
        )
        effective_query = prepare_effective_query(
            job["query"],
            reply_to=reply_to,
            previous_itinerary=prev_itinerary,
            base_query_override=str(opts.get("base_query_override") or ""),
        )
        reusable_evidence = (
            opts.get("reusable_evidence")
            if isinstance(opts.get("reusable_evidence"), dict)
            else None
        )
        if reusable_evidence is None and job.get("session_id"):
            session_records = _load_db_session_records(job["session_id"], job["user_id"])
            if session_records:
                effective_dest = str(parse_intent(effective_query).get("destination") or "") or None
                if not effective_dest and isinstance(prev_itinerary, dict):
                    req_sum = prev_itinerary.get("request_summary")
                    if isinstance(req_sum, dict):
                        effective_dest = str(req_sum.get("destination") or "") or None
                reusable_evidence = collect_reusable_session_evidence(
                    session_records,
                    trace_dir=_resolve_trace_dir(trace_dir),
                    session_id=job["session_id"],
                    user_id=job["user_id"],
                    exclude_run_id=job["run_id"],
                    target_destination=effective_dest,
                )
        deferred_discovery: dict[str, Any] | None = {} if registry is not None else None
        active_router = None
        try:
            active_router = get_router()
        except Exception:  # noqa: BLE001
            active_router = None
        with (
            bind_run_execution_context(
                previous_itinerary=prev_itinerary,
                reply_to=reply_to,
                deep_research=bool(opts.get("deep_research", False)),
                reusable_evidence=reusable_evidence,
                deferred_discovery=deferred_discovery,
            ),
            router_lease(active_router),
        ):
            output = await run_agent(
                effective_query, registry=checked_registry,
                llm=provider, model=model, trace=trace,
                memory=memory,
                session_id=job["session_id"], user_id=job["user_id"],
                model_profile=job["model_profile"], max_steps=job["max_steps"],
                started_monotonic=started_monotonic,
            )
            memory_task = output.get("_memory_task") if isinstance(output, dict) else None
            if memory_task is not None:
                if should_stop():
                    if isinstance(memory_task, asyncio.Task) and not memory_task.done():
                        memory_task.cancel()
                    await asyncio.gather(memory_task, return_exceptions=True)
                else:
                    try:
                        await memory_task
                    except (_CooperativeStop, Exception):  # noqa: BLE001 - post-run memory never aborts completed output
                        if isinstance(memory_task, asyncio.Task) and not memory_task.done():
                            memory_task.cancel()
                        await asyncio.gather(memory_task, return_exceptions=True)
        return output
    except _CooperativeStop:
        terminal_trace_event = ("cancelled", {})
        raise
    except Exception as error:
        terminal_trace_event = ("failed", {"error_code": type(error).__name__})
        raise
    finally:
        if isinstance(memory_task, asyncio.Task) and not memory_task.done():
            memory_task.cancel()
            await asyncio.gather(memory_task, return_exceptions=True)
        if memory is not None:
            memory.close()
        if trace is not None:
            trace.close()
            if terminal_trace_event is not None:
                has_run_end = False
                if trace.path.is_file():
                    try:
                        has_run_end = any(
                            item.get("event") == "run_end" for item in replay(str(trace.path))
                        )
                    except (OSError, ValueError):
                        has_run_end = False
                if not has_run_end:
                    append_event(
                        trace.path,
                        job["run_id"],
                        "run_end",
                        status=terminal_trace_event[0],
                        **terminal_trace_event[1],
                    )
        if gateway is not None:
            await gateway.__aexit__(None, None, None)
        await aclose_retired_routers()


class Worker:
    def __init__(self, service: RunService, *, executor: Executor | None = None,
                 worker_id: str | None = None, lease_s: float = 120) -> None:
        if lease_s <= 0:
            raise ValueError("lease_s must be positive")
        self.service = service
        self.executor = executor or execute_agent
        self.worker_id = worker_id or uuid.uuid4().hex
        self.lease_s = lease_s

    async def _heartbeat(self, run_id: str, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.lease_s / 3)
            except TimeoutError:
                try:
                    renewed = self.service.renew_lease(run_id, self.worker_id, lease_s=self.lease_s)
                except asyncio.CancelledError:
                    raise
                except Exception as error:  # noqa: BLE001 - transient DB faults must not crash worker loop
                    log.warning("run %s lease renewal failed: %s", run_id, type(error).__name__)
                    return
                if not renewed:
                    log.warning("run %s lost lease", run_id)
                    return

    async def run_once(
        self, *, stop_event: asyncio.Event | threading.Event | None = None
    ) -> bool:
        job = self.service.claim_one(self.worker_id, lease_s=self.lease_s)
        if job is None:
            return False
        run_id = job["run_id"]
        stop = asyncio.Event()
        heartbeat = asyncio.create_task(self._heartbeat(run_id, stop))
        active_stop = stop_event if stop_event is not None else getattr(self, "_stop_event", None)

        def should_stop() -> bool:
            if active_stop is not None and active_stop.is_set():
                return True
            current = self.service.get(run_id)
            return (current is None or current["status"] != "running" or
                    current["worker_id"] != self.worker_id or
                    current["lease_expires_at"] is None or
                    current["lease_expires_at"] <= time.time())

        try:
            if should_stop():
                self._stop_run(run_id)
                return True
            output = await self.executor(job, should_stop)
            if not isinstance(output, dict):
                raise TypeError("executor must return a dict")
            status = output.get("status")
            if status == "cancelled":
                target = "cancelled"
            elif status == "timeout":
                target = "timeout"
            elif status == "failed":
                target = "failed"
            elif status in {"finished", "submitted", "max_steps", "loop_detected",
                            "replan_limit", "budget", "budget_exceeded"}:
                target = "finished"
            else:
                raise ValueError("executor returned an unsupported status")
            result = {
                key: output[key]
                for key in ("answer", "itinerary", "issues", "verification_status")
                if key in output
            }
            result["outcome_status"] = status
            from json import dumps, loads
            result = loads(mask(dumps(result, ensure_ascii=False, default=str)))
            # Completion wins if cancellation arrived after the executor completed.
            current = self.service.get(run_id)
            if (current is None or current["worker_id"] != self.worker_id or
                    current["lease_expires_at"] is None or
                    current["lease_expires_at"] <= time.time()):
                raise _CooperativeStop()
            if target in {"timeout", "failed"} and current["status"] == "cancelling":
                target = "cancelled"
            if target in {"finished", "timeout", "failed"}:
                saved = self.service.transition(
                    run_id,
                    expect=("running",) if target in {"timeout", "failed"} else ("running", "cancelling"),
                    to_status=target,
                    worker_id=self.worker_id,
                    result=result,
                )
                if not saved and target in {"timeout", "failed"}:
                    self.service.transition(run_id, expect=("cancelling",), to_status="cancelled",
                                            worker_id=self.worker_id, result=result)
            else:
                self.service.transition(run_id, expect=("running", "cancelling"), to_status="cancelled",
                                        worker_id=self.worker_id, result=result)
        except _CooperativeStop:
            self._stop_run(run_id)
        except asyncio.CancelledError:
            # Do not mark a partial run cancelled: reclaim its expired lease later.
            raise
        except Exception as error:  # noqa: BLE001 - persist arbitrary executor failures
            log.warning("run %s failed: %s", run_id, type(error).__name__)
            current = self.service.get(run_id)
            if current and current["status"] == "cancelling":
                self.service.transition(run_id, expect=("cancelling",), to_status="cancelled",
                                        worker_id=self.worker_id)
            elif current and current["status"] == "running":
                retry = isinstance(
                    error,
                    (ConnectionError, TimeoutError, httpx.TransportError, APIConnectionError, APITimeoutError),
                ) and (current["attempts"] < current["max_attempts"])
                saved = self.service.transition(
                    run_id,
                    expect=("running",),
                    to_status="queued" if retry else "failed",
                    worker_id=self.worker_id,
                    error_code=type(error).__name__,
                )
                if not saved:
                    self.service.transition(
                        run_id,
                        expect=("cancelling",),
                        to_status="cancelled",
                        worker_id=self.worker_id,
                    )
        finally:
            stop.set()
            await heartbeat
        return True

    def _stop_run(self, run_id: str) -> None:
        current = self.service.get(run_id)
        if current and current["status"] == "cancelling" and current["worker_id"] == self.worker_id:
            self.service.transition(run_id, expect=("cancelling",), to_status="cancelled",
                                    worker_id=self.worker_id)

    async def run_forever(
        self,
        *,
        poll_s: float = 0.5,
        stop_event: asyncio.Event | threading.Event | None = None,
    ) -> None:
        if poll_s <= 0:
            raise ValueError("poll_s must be positive")
        self._stop_event = stop_event
        try:
            while not (stop_event is not None and stop_event.is_set()):
                self.service.reclaim_stale()
                if not await self.run_once(stop_event=stop_event):
                    await asyncio.sleep(min(poll_s, 0.25) if stop_event is not None else poll_s)
        finally:
            self._stop_event = None


def main() -> None:
    from agent.config import configured_env, effective_auth_mode
    from agent.paths import runs_dir

    if effective_auth_mode() == "private":
        from agent.user_settings import apply_user_settings

        apply_user_settings()
    parser = argparse.ArgumentParser(description="SQLite run worker")
    parser.add_argument("--db", type=Path, default=configured_env("AGENT_RUN_DB_PATH", "run_db_path") or DEFAULT_DB_PATH)
    parser.add_argument("--trace-dir", type=Path, default=runs_dir())
    args = parser.parse_args()
    service = RunService(RunDatabase(args.db))

    stop_event = threading.Event()
    if threading.current_thread() is threading.main_thread():
        def _handle_stop(_signum: int, _frame: object) -> None:
            stop_event.set()

        for sig_name in ("SIGTERM", "SIGINT"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                signal.signal(sig, _handle_stop)

    async def run(job: dict[str, Any], should_stop: Callable[[], bool]) -> dict[str, Any]:
        return await execute_agent(job, should_stop, trace_dir=args.trace_dir)

    worker = Worker(service, executor=run)
    try:
        coro = (
            worker.run_forever(stop_event=stop_event)
            if _accepts_explicit_kwarg(worker.run_forever, "stop_event")
            else worker.run_forever()
        )
        asyncio.run(coro)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
