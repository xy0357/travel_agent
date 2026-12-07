"""Local web API for the travel agent workbench.

The API deliberately uses Starlette instead of coupling the agent to a web
framework-specific dependency.  Starlette is already supplied by the MCP
runtime and exposes the ASGI contract needed by the React client.  The
``create_app`` factory keeps the runner, registry and memory store injectable
so all endpoint tests stay offline.

Only projected trace events leave the process.  In particular, raw tool
arguments, artifact paths, messages and credentials are never sent to the
browser.  Trace replay accepts a run id (or a ``runs/<id>.jsonl`` reference)
within the server-owned trace directory; arbitrary filesystem paths are
rejected.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from copy import deepcopy  # noqa: F401
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from agent.itinerary.exports import (
    format_booking_reminders_ics,
    format_itinerary_html,
    format_itinerary_ics,
    format_itinerary_markdown,
)
from agent.web.maps import map_config, map_nearby, map_preview, repair_run_map
from agent.web.media import (
    _fetch_destination_image,
    _fetch_rednote_image,
    _rednote_image_urls,
)
from agent.web.projection import (
    MAX_ANSWER_CHARS,
    MAX_QUERY_CHARS,
    _load_json_object,
    _now,
    _public_value,
    _valid_id,
)
from agent.web.runs import (
    APIError,
    MemoryFactory,
    RegistryFactory,
    RunAgentFn,
    RunManager,
    RunRecord,
    _failure_frames,
)

log = logging.getLogger(__name__)

SSE_POLL_SECONDS = 0.1
SSE_HEARTBEAT_SECONDS = 15.0
SSE_PROGRESS_SECONDS = 0.5


def _error_response(error: APIError) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": error.code, "message": error.message}},
        status_code=error.status_code,
    )


def _route_error(error: Exception, request: Request | None = None) -> JSONResponse:
    if isinstance(error, APIError):
        return _error_response(error)
    request_id = uuid.uuid4().hex
    log.error("API failure request_id=%s type=%s frames=%s",
              request_id, type(error).__name__, _failure_frames(error))
    return JSONResponse(
        {"error": {"code": "INTERNAL_ERROR", "message": "操作暂未完成，请稍后重试。"}},
        status_code=500,
        headers={"X-Request-ID": request_id},
    )


async def _json_body(request: Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
        raise APIError(400, "BAD_JSON", "请求体不是有效 JSON") from None
    if not isinstance(payload, dict):
        raise APIError(400, "BAD_REQUEST", "请求体必须是 JSON 对象")
    return payload


def _manager(request: Request) -> RunManager:
    return request.app.state.run_manager


def _principal(request: Request):
    from agent.web.auth import current_principal

    return current_principal(request)


def _owned_run(request: Request, run_id: str) -> RunRecord:
    from agent.web.auth import get_owned_run

    manager = _manager(request)
    principal = _principal(request)
    if _valid_id(run_id) is not None and run_id not in manager.records and manager.run_service is None:
        manager._hydrate_persisted_runs(user_id=principal.user_id)
    return get_owned_run(manager, run_id, principal)


async def health(request: Request) -> JSONResponse:
    if getattr(request.app.state, "auth_mode", "private") == "public":
        return JSONResponse({"ok": True, "service": "travel-agent"})
    manager = _manager(request)
    services = manager.service_status()
    degraded = any(row["status"] != "connected" or not row["selected"] for row in services)
    return JSONResponse(
        {
            "ok": True,
            "service": "travel-agent",
            "registry": "degraded" if degraded else "ready" if manager._registry is not None else "deferred",
            "external_services": services,
            "degraded": degraded,
            "active_runs": sum(
                item.status in {"queued", "running", "cancelling"}
                for item in manager.records.values()
            ),
        }
    )


async def capabilities(request: Request) -> JSONResponse:
    """Return sanitized module readiness without initializing deferred tools."""
    from agent.web.capabilities import inspect_capabilities

    manager = _manager(request)
    snapshot = manager.service_status()
    payload = await inspect_capabilities(
        registry_ready=manager._registry is not None,
        server_status=snapshot,
        profile_id=request.query_params.get("profile_id"),
        registry_dirty=bool(getattr(manager, "_registry_dirty", False)),
        auth_mode=getattr(request.app.state, "auth_mode", None),
    )
    if getattr(request.app.state, "auth_mode", "private") == "public":
        payload = {
            "checked_at": payload.get("checked_at"),
            "modules": [
                {
                    "id": row.get("id"),
                    "label": row.get("label"),
                    "configured": row.get("configured"),
                    "reachable": row.get("reachable"),
                    "status": row.get("status"),
                    "checked_at": row.get("last_checked") or row.get("checked_at"),
                }
                for row in (payload.get("modules") or [])
                if isinstance(row, dict)
            ],
        }
    return JSONResponse(payload)


async def create_run(request: Request) -> JSONResponse:
    try:
        record = await _manager(request).create(
            await _json_body(request), user_id=_principal(request).user_id
        )
        return JSONResponse(_manager(request).public_record(record), status_code=202)
    except Exception as error:  # noqa: BLE001 - stable JSON API errors
        return _route_error(error, request)


async def list_models(request: Request) -> JSONResponse:
    from agent.llm.router import get_router

    try:
        auth_mode = getattr(request.app.state, "auth_mode", None)
        if auth_mode == "public":
            try:
                router = get_router(auth_mode="public")
            except TypeError:
                router = get_router()
        else:
            router = get_router()
        return JSONResponse({"default_profile": router.default_profile, "models": router.list_profiles()})
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def list_runs(request: Request) -> JSONResponse:
    try:
        manager = _manager(request)
        user_id = _principal(request).user_id
        manager._hydrate_persisted_runs(user_id=user_id)
        hidden = manager.history.hidden_sessions(user_id)
        values = sorted(
            (item for item in manager.records.values()
             if item.user_id == user_id and item.session_id not in hidden),
            key=lambda item: item.created_at, reverse=True,
        )
        return JSONResponse({"runs": [manager.public_record(item) for item in values[:100]]})
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def get_run(request: Request) -> JSONResponse:
    try:
        record = _owned_run(request, request.path_params["run_id"])
        return JSONResponse(_manager(request).public_record(record, include_history=True))
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def get_itinerary(request: Request) -> JSONResponse:
    try:
        manager = _manager(request)
        record = _owned_run(request, request.path_params["run_id"])
        itinerary = record.itinerary
        if "request_mismatch: destination" in manager.public_record(record)["issues"]:
            raise APIError(409, "DESTINATION_MISMATCH", "该行程与原始目的地不匹配，请重试原需求")
        if itinerary is None and manager.run_service is None and record.itinerary_path is not None:
            itinerary = _load_json_object(record.itinerary_path)
        if itinerary is None:
            raise APIError(404, "ITINERARY_NOT_FOUND", "该运行尚未生成行程")
        return JSONResponse(_public_value(itinerary, key="itinerary", text_limit=MAX_ANSWER_CHARS))
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def patch_itinerary(request: Request) -> JSONResponse:
    from agent.web.research import current_itinerary, save_itinerary

    try:
        manager = _manager(request)
        record = _owned_run(request, request.path_params["run_id"])
        if record.replay:
            raise APIError(409, "REPLAY_READ_ONLY", "回放记录为只读视图，不支持编辑")
        if "request_mismatch: destination" in manager.public_record(record)["issues"]:
            raise APIError(409, "DESTINATION_MISMATCH", "该行程与原始目的地不匹配，请重试原需求")
        if record.status in PENDING_RUN_STATUSES or record.status == "waiting_approval":
            raise APIError(409, "RUN_NOT_READY", "行程生成后才能编辑")

        body = await _json_body(request)
        has_title = "title" in body
        has_updates = "item_updates" in body
        if not has_title and not has_updates:
            raise APIError(400, "BAD_ITINERARY_PATCH", "请提供需要更新的标题或行程提示")

        trimmed_title: str | None = None
        if has_title:
            raw_title = body["title"]
            if not isinstance(raw_title, str):
                raise APIError(400, "BAD_ITINERARY_PATCH", "行程标题必须为字符串")
            trimmed_title = raw_title.strip()
            if not (1 <= len(trimmed_title) <= 160):
                raise APIError(400, "BAD_ITINERARY_PATCH", "行程标题须为 1 至 160 个字符")

        normalized_updates: list[tuple[int, int, str]] = []
        if has_updates:
            raw_updates = body["item_updates"]
            if not isinstance(raw_updates, list) or len(raw_updates) > 200:
                raise APIError(400, "BAD_ITINERARY_PATCH", "行程项目更新格式无效")
            for entry in raw_updates:
                if not isinstance(entry, dict):
                    raise APIError(400, "BAD_ITINERARY_PATCH", "行程项目更新格式无效")
                day_index = entry.get("day_index")
                item_index = entry.get("item_index")
                tips = entry.get("tips")
                if (
                    type(day_index) is not int
                    or type(item_index) is not int
                    or not isinstance(tips, str)
                    or len(tips) > 1000
                ):
                    raise APIError(400, "BAD_ITINERARY_PATCH", "请提供有效的 day_index、item_index 与不超过 1000 字的 tips")
                normalized_updates.append((day_index, item_index, tips))

        if callable(getattr(manager, "_research_lock", None)):
            lock = manager._research_lock(record.run_id)
        else:
            locks = getattr(manager, "research_locks", None)
            if locks is None:
                locks = manager.research_locks = {}
            lock = locks.setdefault(record.run_id, asyncio.Lock())
        async with lock:
            record = _owned_run(request, request.path_params["run_id"])
            current = current_itinerary(record, manager=manager)
            if current is None:
                raise APIError(404, "ITINERARY_NOT_FOUND", "该运行尚未生成行程")

            updated = current
            if trimmed_title is not None:
                updated["custom_title"] = trimmed_title

            if normalized_updates:
                days = updated.get("days")
                if not isinstance(days, list):
                    raise APIError(400, "BAD_ITINERARY_PATCH", "行程天数结构无效")
                for day_index, item_index, tips in normalized_updates:
                    if not (0 <= day_index < len(days)) or not isinstance(days[day_index], dict):
                        raise APIError(400, "BAD_ITINERARY_PATCH", "行程天数索引超出范围")
                    items = days[day_index].get("items")
                    if (
                        not isinstance(items, list)
                        or not (0 <= item_index < len(items))
                        or not isinstance(items[item_index], dict)
                    ):
                        raise APIError(400, "BAD_ITINERARY_PATCH", "行程项目索引超出范围")
                    items[item_index]["tips"] = tips

            save_itinerary(manager, record, updated, answer=record.answer, update_previous=False)
            return JSONResponse(_public_value(record.itinerary, key="itinerary", text_limit=MAX_ANSWER_CHARS))
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def export_itinerary(request: Request) -> Response:
    """Export the saved, validated itinerary without rerunning any providers."""
    try:
        manager = _manager(request)
        record = _owned_run(request, request.path_params["run_id"])
        if "request_mismatch: destination" in manager.public_record(record)["issues"]:
            raise APIError(409, "DESTINATION_MISMATCH", "该行程与原始目的地不匹配")
        itinerary = record.itinerary
        if itinerary is None and manager.run_service is None and record.itinerary_path is not None:
            itinerary = _load_json_object(record.itinerary_path)
        if itinerary is None:
            raise APIError(404, "ITINERARY_NOT_FOUND", "该运行尚未生成行程")
        run_value = manager.public_record(record)
        export_format = request.path_params["export_format"]
        extra_headers: dict[str, str] = {}
        if export_format == "markdown":
            content = format_itinerary_markdown(run_value, itinerary)
            media_type, extension = "text/markdown; charset=utf-8", "md"
        elif export_format == "ics":
            include_booking = request.query_params.get("include_booking") in {"1", "true", "yes"}
            content = (
                format_booking_reminders_ics(run_value, itinerary, include_itinerary=True).content
                if include_booking
                else format_itinerary_ics(run_value, itinerary).content
            )
            media_type, extension = "text/calendar; charset=utf-8", "ics"
        elif export_format == "booking-ics":
            content = format_booking_reminders_ics(run_value, itinerary, include_itinerary=False).content
            media_type, extension = "text/calendar; charset=utf-8", "ics"
        elif export_format == "html":
            content = format_itinerary_html(run_value, itinerary)
            media_type, extension = "text/html; charset=utf-8", "html"
            extra_headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline';"
        else:
            raise APIError(404, "EXPORT_FORMAT_NOT_FOUND", "不支持的导出格式")
        summary = itinerary.get("request_summary")
        requested = summary.get("destination") if isinstance(summary, dict) else None
        destination_value = requested if isinstance(requested, str) and requested.strip() else itinerary.get("destination")
        destination = re.sub(r"[^\w\-\u4e00-\u9fff]+", "-", str(destination_value or "trip")).strip("-")[:48] or "trip"
        prefix = "booking-reminders-" if export_format == "booking-ics" else "itinerary-"
        filename = f"{prefix}{destination}.{extension}"
        return Response(
            content,
            media_type=media_type,
            headers={
                "Content-Disposition": f"attachment; filename=itinerary.{extension}; filename*=UTF-8''{quote(filename)}",
                "X-Content-Type-Options": "nosniff",
                **extra_headers,
            },
        )
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def get_rednote_image(request: Request) -> Response | JSONResponse:
    try:
        record = _owned_run(request, request.path_params["run_id"])
        try:
            image_index = int(request.path_params["image_index"])
        except (TypeError, ValueError):
            raise APIError(404, "IMAGE_NOT_FOUND", "找不到小红书图片") from None
        image_urls = _rednote_image_urls(record.messages_path)
        if image_index < 0 or image_index >= len(image_urls):
            raise APIError(404, "IMAGE_NOT_FOUND", "找不到小红书图片")
        body, media_type = await asyncio.to_thread(_fetch_rednote_image, image_urls[image_index])
        return Response(
            body,
            media_type=media_type,
            headers={
                "Cache-Control": "private, max-age=3600",
                "X-Content-Type-Options": "nosniff",
            },
        )
    except (HTTPError, URLError, TimeoutError, OSError, ValueError):
        return JSONResponse(
            {"error": {"code": "IMAGE_UNAVAILABLE", "message": "小红书图片暂时无法读取"}},
            status_code=502,
        )
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def get_destination_image(request: Request) -> Response | JSONResponse:
    try:
        destination = str(request.query_params.get("destination") or "")
        body, media_type = await asyncio.to_thread(_fetch_destination_image, destination)
        return Response(
            body,
            media_type=media_type,
            headers={
                "Cache-Control": "private, max-age=3600",
                "X-Content-Type-Options": "nosniff",
                "X-Image-Source": "Wikimedia Commons",
            },
        )
    except (OSError, HTTPError, URLError, ValueError, json.JSONDecodeError):
        return JSONResponse(
            {"error": {"code": "DESTINATION_IMAGE_NOT_FOUND", "message": "暂未找到该目的地的参考图片"}},
            status_code=404,
        )
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def list_sessions(request: Request) -> JSONResponse:
    try:
        manager = _manager(request)
        user_id = _principal(request).user_id
        try:
            limit = int(request.query_params.get("limit", "50"))
        except ValueError:
            raise APIError(400, "BAD_LIMIT", "limit 必须是整数") from None
        sessions = await manager.list_sessions(user_id=user_id, limit=limit)
        return JSONResponse({"sessions": sessions})
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def get_session_timeline(request: Request) -> JSONResponse:
    try:
        timeline = await _manager(request).session_timeline(
            request.path_params["session_id"],
            user_id=_principal(request).user_id,
        )
        return JSONResponse(timeline)
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def cancel_run(request: Request) -> JSONResponse:
    try:
        record = await _manager(request).cancel(
            request.path_params["run_id"], user_id=_principal(request).user_id
        )
        return JSONResponse(_manager(request).public_record(record))
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def steer_run(request: Request) -> JSONResponse:
    try:
        result = await _manager(request).steer(
            request.path_params["run_id"],
            await _json_body(request),
            user_id=_principal(request).user_id,
        )
        return JSONResponse(result, status_code=202)
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def clear_history(request: Request) -> JSONResponse:
    try:
        await _json_body(request)
        return JSONResponse(await _manager(request).clear_history(user_id=_principal(request).user_id))
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def restore_history(request: Request) -> JSONResponse:
    try:
        payload = await _json_body(request)
        batch_id = _valid_id(payload.get("undo_token"))
        if batch_id is None:
            raise APIError(400, "BAD_UNDO_TOKEN", "撤销标识格式不合法")
        count = _manager(request).history.restore(_principal(request).user_id, batch_id)
        return JSONResponse({"restored_count": count})
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


PENDING_RUN_STATUSES = frozenset({"queued", "running", "cancelling"})
TERMINAL_RUN_STATUSES = frozenset({
    "finished",
    "submitted",
    "replayed",
    "cancelled",
    "failed",
    "timeout",
    "max_steps",
    "loop_detected",
    "replan_limit",
    "budget_exceeded",
})


def _sse_encode(event: dict[str, Any], event_id: int | None = None) -> bytes:
    """Serialize one Server-Sent Event frame."""

    payload = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
    prefix = f"id: {event_id}\n" if event_id is not None else ""
    return f"{prefix}event: {event['event']}\ndata: {payload}\n\n".encode()


def _progress_key(progress: dict[str, Any]) -> tuple[Any, ...]:
    """Collapse progress into a coarse key so SSE only emits real changes."""

    return (
        progress.get("status"),
        progress.get("phase"),
        progress.get("active_tool"),
        int(progress.get("elapsed_ms", 0)) // max(1, int(SSE_PROGRESS_SECONDS * 1000)),
    )


def _stream_is_complete(manager: RunManager, record: RunRecord) -> bool:
    """True once the run finished and no background worker is still running."""

    if manager.run_service is None and (record.task is None or record.task.done()):
        return True
    return record.status in TERMINAL_RUN_STATUSES


async def event_stream(request: Request) -> StreamingResponse | JSONResponse:
    try:
        manager = _manager(request)
        user_id = _principal(request).user_id
        run_id = request.path_params["run_id"]
        if _valid_id(run_id) is not None and run_id not in manager.records and manager.run_service is None:
            manager._hydrate_persisted_runs(user_id=user_id)
        initial_record = manager.get(run_id, user_id=user_id)
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)

    try:
        start_index = max(0, int(request.headers.get("last-event-id", "0")))
    except ValueError:
        start_index = 0

    async def stream() -> AsyncIterator[bytes]:
        record = initial_record
        index = start_index
        # A connected stream keeps its cursor even if other histories evict its cache entry.
        reader = manager._event_reader(record)
        last_progress_emit = 0.0
        last_heartbeat_emit = time.monotonic()
        last_progress_key: tuple[Any, ...] | None = None
        previous_events: list[dict[str, Any]] | None = None
        emitted_run_end = False

        while True:
            if manager.run_service is not None:
                record = manager.get(record.run_id, user_id=user_id)
            if reader is None or (record.trace_path is not None and getattr(reader, "path", None) != record.trace_path):
                reader = manager._event_reader(record)
            complete = _stream_is_complete(manager, record)
            events = reader.read() if reader is not None else []
            if (previous_events is not None and events is not previous_events) or index > len(events):
                index = 0
            previous_events = events
            while index < len(events):
                event = events[index]
                # The orchestrator writes run_end just before persisting the
                # final itinerary. Hold that marker until _execute has applied
                # the result so clients never stop before the payload exists.
                if event.get("event") == "run_end" and record.status in PENDING_RUN_STATUSES and not complete:
                    break
                index += 1
                if event.get("event") == "run_end":
                    emitted_run_end = True
                yield _sse_encode(event, index)

            if complete:
                # Flush the last append before emitting terminal progress.
                final_events = reader.read() if reader is not None else []
                if final_events is not events:
                    index = 0
                if index < len(final_events):
                    continue

            now = time.monotonic()
            latest_event = events[-1] if events else None
            progress = manager.progress_event(record, latest_event=latest_event, now=now)
            progress_key = _progress_key(progress)
            # Synthetic events intentionally have no SSE id.  The browser's
            # Last-Event-ID therefore continues to refer only to persisted
            # trace events and reconnects remain lossless.
            if (
                not emitted_run_end
                and record.status not in {"queued"}
                and now - last_progress_emit >= SSE_PROGRESS_SECONDS
                and progress_key != last_progress_key
            ):
                last_progress_emit = now
                last_progress_key = progress_key
                yield _sse_encode(progress)

            if complete:
                if not emitted_run_end and not any(item.get("event") == "run_end" for item in final_events):
                    emitted_run_end = True
                    yield _sse_encode({
                        "event": "run_end", "run_id": record.run_id,
                        "ts": _now(), "status": record.status, "synthetic": True,
                    })
                break
            try:
                if await request.is_disconnected():
                    break
            except RuntimeError:
                # Some ASGI test transports do not implement disconnect checks.
                pass
            await asyncio.sleep(SSE_POLL_SECONDS)
            now = time.monotonic()
            if now - last_heartbeat_emit >= SSE_HEARTBEAT_SECONDS:
                last_heartbeat_emit = now
                heartbeat = manager.progress_event(
                    record,
                    latest_event=latest_event,
                    event_name="run_heartbeat",
                    now=now,
                )
                yield _sse_encode(heartbeat)
                # Keep the comment heartbeat for proxies and older clients
                # that only recognize the original wire-level marker.
                yield b": keep-alive\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _enrichment_start_index(
    events: list[dict[str, Any]],
    record: RunRecord,
    last_event_id: int,
) -> int:
    run_end_pos = next(
        (idx + 1 for idx, ev in enumerate(events) if ev.get("event") == "run_end"),
        0,
    )
    state_obj = record.background_enrichment if isinstance(record.background_enrichment, dict) else {}
    trace_start = state_obj.get("trace_start_index")
    if isinstance(trace_start, int) and trace_start >= run_end_pos:
        run_end_pos = min(trace_start, len(events))
    if last_event_id > len(events):
        return run_end_pos
    return max(last_event_id, run_end_pos)


async def enrichment_event_stream(request: Request) -> StreamingResponse | JSONResponse:
    """Stream deferred post-run background enrichment events (点点 / 小红书)."""
    try:
        manager = _manager(request)
        user_id = _principal(request).user_id
        run_id = request.path_params["run_id"]
        if _valid_id(run_id) is not None and run_id not in manager.records and manager.run_service is None:
            manager._hydrate_persisted_runs(user_id=user_id)
        initial_record = manager.get(run_id, user_id=user_id)
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)

    try:
        last_event_id = max(0, int(request.headers.get("last-event-id", "0")))
    except ValueError:
        last_event_id = 0

    async def stream() -> AsyncIterator[bytes]:
        record = initial_record
        reader = manager._event_reader(record)
        initial_events = reader.read() if reader is not None else []
        index = _enrichment_start_index(initial_events, record, last_event_id)
        previous_events: list[dict[str, Any]] | None = initial_events
        last_progress_emit = 0.0
        last_heartbeat_emit = time.monotonic()
        last_progress_key: tuple[Any, ...] | None = None
        emitted_done = False

        while True:
            if manager.run_service is not None:
                record = manager.get(record.run_id, user_id=user_id)
            if reader is None or (record.trace_path is not None and getattr(reader, "path", None) != record.trace_path):
                reader = manager._event_reader(record)
            events = reader.read() if reader is not None else []
            if (previous_events is not None and events is not previous_events) or index > len(events):
                index = _enrichment_start_index(events, record, last_event_id)
            previous_events = events

            while index < len(events):
                event = events[index]
                index += 1
                if event.get("mode") in {"background_enrichment", "background_enrichment_done"}:
                    if event.get("mode") == "background_enrichment_done":
                        emitted_done = True
                    yield _sse_encode(event, index)

            enrichment_done = record.enrichment_task is None or record.enrichment_task.done()
            if enrichment_done:
                final_events = reader.read() if reader is not None else []
                if final_events is not events:
                    index = _enrichment_start_index(final_events, record, last_event_id)
                if index < len(final_events):
                    continue
                if not emitted_done:
                    state = manager._public_enrichment(record) or {}
                    yield _sse_encode(
                        {
                            "event": "agent_progress",
                            "run_id": record.run_id,
                            "ts": _now(),
                            "label": state.get("label") or "后台攻略补充已结束",
                            "detail": state.get("label") or "后台攻略补充已结束",
                            "status": "success" if state.get("succeeded") else "warning",
                            "mode": "background_enrichment_done",
                        }
                    )
                break

            now = time.monotonic()
            state = manager._public_enrichment(record)
            if isinstance(state, dict) and state.get("status") == "running":
                progress_key = (
                    state.get("active_persona"),
                    state.get("active_tool"),
                    state.get("label"),
                    int(state.get("elapsed_ms", 0)) // max(1, int(SSE_PROGRESS_SECONDS * 1000)),
                )
                if now - last_progress_emit >= SSE_PROGRESS_SECONDS and progress_key != last_progress_key:
                    last_progress_emit = now
                    last_progress_key = progress_key
                    yield _sse_encode(
                        {
                            "event": "run_progress",
                            "run_id": record.run_id,
                            "ts": _now(),
                            "status": "running",
                            "phase": "tool_call",
                            "mode": "background_enrichment",
                            "active_tool": state.get("active_tool"),
                            "target_persona": state.get("active_persona"),
                            "label": state.get("label") or "正在后台补充攻略",
                            "elapsed_ms": state.get("elapsed_ms", 0),
                        }
                    )

            try:
                if await request.is_disconnected():
                    break
            except RuntimeError:
                pass
            await asyncio.sleep(SSE_POLL_SECONDS)
            now = time.monotonic()
            if now - last_heartbeat_emit >= SSE_HEARTBEAT_SECONDS:
                last_heartbeat_emit = now
                yield b": keep-alive\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def retry_enrichment(request: Request) -> JSONResponse:
    try:
        payload = await _json_body(request)
        persona = str(payload.get("persona") or "").strip()
        result = await _manager(request).retry_background_enrichment(
            request.path_params["run_id"],
            persona,
            user_id=_principal(request).user_id,
        )
        return JSONResponse(result, status_code=202)
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def undo_run(request: Request) -> JSONResponse:
    try:
        result = await _manager(request).undo_run(
            request.path_params["run_id"],
            user_id=_principal(request).user_id,
        )
        return JSONResponse(result)
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def replan_from_now(request: Request) -> JSONResponse:
    try:
        payload = await _json_body(request)
        day_raw = payload.get("day_index", 0)
        try:
            day_index = int(day_raw)
        except (TypeError, ValueError) as exc:
            raise APIError(400, "INVALID_DAY_INDEX", "day_index 必须为整数") from exc
        current_time = payload.get("current_time")
        skip_raw = payload.get("skip_titles")
        skip_titles = (
            [str(x).strip() for x in skip_raw if str(x).strip()]
            if isinstance(skip_raw, list)
            else []
        )
        reason = str(payload.get("reason") or "")
        result = await _manager(request).replan_from_now(
            request.path_params["run_id"],
            user_id=_principal(request).user_id,
            day_index=day_index,
            current_time=str(current_time).strip() if current_time is not None else None,
            skip_titles=skip_titles,
            reason=reason,
        )
        return JSONResponse(result)
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def list_memories(request: Request) -> JSONResponse:
    try:
        rows = await _manager(request).list_memories(user_id=_principal(request).user_id)
        return JSONResponse({"memories": rows})
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def create_memory(request: Request) -> JSONResponse:
    try:
        payload = await _json_body(request)
        content = str(payload.get("content") or "")
        category = str(payload.get("category") or "preference")
        created = await _manager(request).add_memory(
            content, category=category, user_id=_principal(request).user_id
        )
        return JSONResponse(created, status_code=201)
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def delete_memory(request: Request) -> JSONResponse:
    try:
        mid = request.path_params["memory_id"]
        await _manager(request).delete_memory(mid, user_id=_principal(request).user_id)
        return JSONResponse({"deleted": True, "memory_id": mid})
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def get_usage_summary(request: Request) -> JSONResponse:
    try:
        raw_limit = request.query_params.get("limit")
        limit = 200
        if raw_limit is not None:
            try:
                limit = int(raw_limit)
            except ValueError:
                raise APIError(400, "BAD_LIMIT", "limit 必须是整数") from None
        summary = _manager(request).usage_summary(
            user_id=_principal(request).user_id,
            limit=limit,
        )
        if getattr(request.app.state, "auth_mode", "private") == "public":
            summary = {**summary, "external_quotas": {}}
        return JSONResponse(summary)
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def fx_rates(request: Request) -> JSONResponse:
    from agent.integrations.fx import get_fx_rates

    try:
        refresh = request.query_params.get("refresh") == "1"
        payload = await get_fx_rates(refresh=refresh)
        return JSONResponse(payload)
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


def _load_run_itinerary(
    request: Request, run_id: str, *, allow_previous: bool = True
) -> dict[str, Any] | None:
    record = _owned_run(request, run_id)
    if isinstance(record.itinerary, dict):
        return record.itinerary
    if _manager(request).run_service is None and record.itinerary_path and record.itinerary_path.exists():
        loaded = _load_json_object(record.itinerary_path)
        if isinstance(loaded, dict):
            return loaded
    if allow_previous and isinstance(record.previous_itinerary, dict):
        return record.previous_itinerary
    return None


def _load_run_messages(request: Request, run_id: str) -> list[dict[str, Any]]:
    record = _owned_run(request, run_id)
    if record.messages_path and record.messages_path.exists():
        try:
            raw = json.loads(record.messages_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [item for item in raw if isinstance(item, dict)]
        except (OSError, ValueError, TypeError):
            return []
    return []


async def get_run_insights(request: Request) -> JSONResponse:
    """Compute domestic holiday, booking release alarms, lodging centroid, and transport compare."""
    from agent.itinerary.domestic_rules import (
        collect_booking_alerts,
        inspect_travel_dates,
    )
    from agent.itinerary.lodging_advisor import analyze_lodging_centroid
    from agent.itinerary.transport_compare import build_door_to_door_comparison

    try:
        run_id = request.path_params["run_id"]
        manager = _manager(request)
        record = _owned_run(request, run_id)
        if "request_mismatch: destination" in manager.public_record(record)["issues"]:
            raise APIError(409, "DESTINATION_MISMATCH", "该行程与原始目的地不匹配，请重试原需求")
        itinerary = _load_run_itinerary(request, run_id, allow_previous=False)
        if not isinstance(itinerary, dict):
            raise APIError(404, "ITINERARY_NOT_FOUND", "该运行尚未生成行程")
        messages = _load_run_messages(request, run_id)
        req = itinerary.get("request_summary") if isinstance(itinerary.get("request_summary"), dict) else {}
        day_dates = [str(d.get("date") or "") for d in (itinerary.get("days") or []) if isinstance(d, dict) and d.get("date")]
        date_insights = inspect_travel_dates(
            str(req.get("start_date") or "") or None,
            len(day_dates) or (int(req["days"]) if isinstance(req.get("days"), int) else None),
            day_dates=day_dates or None,
        )
        booking_alerts = collect_booking_alerts(itinerary)
        lodging_advice = analyze_lodging_centroid(itinerary, messages)
        transport_comparison = build_door_to_door_comparison(itinerary, messages)
        return JSONResponse(_public_value({
            "run_id": run_id,
            "date_insights": date_insights,
            "booking_alerts": booking_alerts,
            "lodging_advice": lodging_advice,
            "transport_comparison": transport_comparison,
        }, text_limit=MAX_ANSWER_CHARS))
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def resolve_card_proximity(request: Request) -> JSONResponse:
    from agent.runtime.tool_cards import (
        compute_item_route_proximity,
        extract_card_place_candidate,
        extract_itinerary_anchors,
    )

    try:
        itinerary = _load_run_itinerary(request, request.path_params["run_id"])
        body = await _json_body(request)
        raw_items = body.get("items")
        if not isinstance(raw_items, list):
            raise APIError(400, "BAD_ITEMS", "items 必须为列表")
        if not isinstance(itinerary, dict) or not extract_itinerary_anchors(itinerary):
            return JSONResponse({"proximities": {}})

        city = str((itinerary.get("request_summary") or {}).get("destination") or "").removesuffix("市").strip()
        known_geos: dict[str, tuple[float, float]] = {}
        unresolved_candidates: list[str] = []
        parsed_rows: list[tuple[str, str, str]] = []

        for entry in raw_items[:12]:
            if not isinstance(entry, dict):
                continue
            item_id = str(entry.get("id") or "").strip()
            title = str(entry.get("title") or "").strip()
            subtitle = str(entry.get("subtitle") or "").strip()
            detail = str(entry.get("detail") or "").strip()
            if not item_id or not title:
                continue
            blob = f"{title} {subtitle} {detail}".strip()
            parsed_rows.append((item_id, blob, title))
            immediate = compute_item_route_proximity(blob, itinerary)
            if immediate is None:
                cand = extract_card_place_candidate(title, subtitle, detail)
                if cand and cand not in unresolved_candidates:
                    unresolved_candidates.append(cand)

        if unresolved_candidates and city:
            manager = _manager(request)
            init_result: Any = None
            try:
                if (
                    getattr(manager, "_registry", None) is None
                    or getattr(manager, "_registry_dirty", False)
                ) and callable(getattr(manager, "_ensure_registry", None)):
                    track = getattr(manager, "_track_background", None)
                    init_coro = manager._ensure_registry()
                    init_task = track(init_coro) if callable(track) else asyncio.ensure_future(init_coro)
                    init_task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
                    init_result = await asyncio.wait_for(asyncio.shield(init_task), timeout=2.0)
            except Exception:  # noqa: BLE001
                init_result = None
            existing_reg = getattr(manager, "_registry", None)
            reg_ready = existing_reg is not None and not getattr(manager, "_registry_dirty", False)
            target_reg = existing_reg if reg_ready else init_result
            if target_reg is not None:
                borrow = getattr(manager, "borrow_registry", None)
                ctx = (
                    borrow()
                    if (callable(borrow) and (reg_ready or existing_reg is not None))
                    else nullcontext(target_reg)
                )
                async with ctx as registry:
                    geo_tool = registry.get("data__amap_geocode") if registry else None
                    if registry is not None and geo_tool is not None:
                        async def _lookup(place_name: str) -> None:
                            try:
                                raw_env = await asyncio.wait_for(
                                    registry.execute("data__amap_geocode", {"address": place_name, "city": city}),
                                    timeout=3.5,
                                )
                                env = json.loads(raw_env)
                                if not isinstance(env, dict) or env.get("ok") is not True:
                                    return
                                data = env.get("data")
                                row = data[0] if isinstance(data, list) and data else data
                                loc = row.get("location") if isinstance(row, dict) else None
                                if isinstance(loc, str) and "," in loc:
                                    lng_s, lat_s = loc.split(",", 1)
                                    known_geos[place_name] = (float(lat_s), float(lng_s))
                            except Exception:  # noqa: BLE001
                                return

                        await asyncio.gather(*[_lookup(c) for c in unresolved_candidates[:6]])

        proximities: dict[str, dict[str, Any]] = {}
        for item_id, blob, _title in parsed_rows:
            prox = compute_item_route_proximity(blob, itinerary, known_geos=known_geos)
            if prox is not None:
                proximities[item_id] = prox
        return JSONResponse({"proximities": proximities})
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def parse_paste(request: Request) -> JSONResponse:
    from agent.itinerary.locks import parse_booking_lock_text
    from agent.llm.router import get_router
    from agent.web.paste_parser import (
        MAX_DESTINATION_CHARS,
        MAX_PASTE_TEXT_CHARS,
        build_booking_lock_summary,
        is_rednote_share_text,
        parse_booking_image_payload,
        parse_rednote_share_text,
    )

    try:
        _principal(request)
        body = await _json_body(request)
        mode = str(body.get("mode") or "auto").strip().lower()
        text = str(body.get("text") or "").strip()
        if len(text) > MAX_PASTE_TEXT_CHARS:
            raise APIError(400, "TEXT_TOO_LONG", f"粘贴文本过长，最多 {MAX_PASTE_TEXT_CHARS} 个字符")
        image_data_url = str(body.get("image_data_url") or "").strip()
        destination = str(body.get("destination") or "").strip()[:MAX_DESTINATION_CHARS]
        run_id = str(body.get("run_id") or "").strip()
        profile_id = str(body.get("model_profile") or "").strip()[:80] or None

        itinerary: dict[str, Any] | None = None
        if run_id and _valid_id(run_id):
            try:
                itinerary = _load_run_itinerary(request, run_id)
                if not destination and isinstance(itinerary, dict):
                    destination = str((itinerary.get("request_summary") or {}).get("destination") or "")
            except APIError:
                itinerary = None

        if mode in {"auto", "booking_image"} and image_data_url:
            from agent.llm.router import (
                aclose_retired_routers,
                has_retired_routers,
                router_lease,
            )

            manager = _manager(request)
            router = None
            if manager.llm is None:
                try:
                    router = get_router()
                except Exception:  # noqa: BLE001
                    router = None
            try:
                with router_lease(router):
                    result = await parse_booking_image_payload(
                        image_data_url,
                        llm_provider=manager.llm,
                        model=str(manager.default_model or ""),
                        router=router,
                        profile_id=profile_id,
                    )
            except ValueError as error:
                raise APIError(400, "INVALID_IMAGE", str(error)) from None
            finally:
                if has_retired_routers() and not manager._has_active_records():
                    await aclose_retired_routers()
            return JSONResponse({"ok": True, **result})

        if not text:
            raise APIError(400, "EMPTY_PASTE", "请粘贴分享口令、订单短信或订单截图后再解析。")

        if mode == "booking_text" or (mode == "auto" and not is_rednote_share_text(text)):
            booking = parse_booking_lock_text(text)
            if booking is not None:
                lock_text = build_booking_lock_summary(booking) or text
                return JSONResponse({
                    "ok": True,
                    "mode": "booking_text",
                    "booking": booking,
                    "lock_text": lock_text,
                })
            if mode == "booking_text":
                return JSONResponse({
                    "ok": False,
                    "mode": "booking_text",
                    "booking": None,
                    "lock_text": "",
                    "message": "未能识别明确的 12306 车次、航班号或酒店确认信息，可尝试包含时间与站名/酒店名。",
                })

        parsed_share = parse_rednote_share_text(text, destination=destination, itinerary=itinerary)
        return JSONResponse({"ok": True, **parsed_share})
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def mediate_group(request: Request) -> JSONResponse:
    from agent.planning.mediation import mediate_group_preferences

    try:
        _principal(request)
        body = await _json_body(request)
        text = str(body.get("text") or "").strip()[:MAX_QUERY_CHARS]
        members = body.get("members") if isinstance(body.get("members"), list) else None
        destination = str(body.get("destination") or "").strip()[:120]
        raw_days = body.get("days")
        days = int(raw_days) if isinstance(raw_days, int) and raw_days > 0 else None
        mediation = mediate_group_preferences(
            text=text,
            members=members,
            destination=destination,
            days=days,
        )
        if mediation is None:
            return JSONResponse({
                "ok": False,
                "mediation": None,
                "message": "请至少填写两位同行成员或不同出行偏好后再生成调解方案。",
            })
        return JSONResponse({"ok": True, "mediation": mediation})
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


from agent.paths import resource_root

_WEB_DIST_DIR = resource_root() / "web" / "dist"


async def spa_static(request: Request) -> Response:
    rel_path = str(request.path_params.get("path") or "").lstrip("/")
    if rel_path == "api" or rel_path.startswith("api/"):
        return JSONResponse(
            {"error": {"code": "NOT_FOUND", "message": "找不到请求的接口"}},
            status_code=404,
        )
    if not _WEB_DIST_DIR.is_dir():
        return Response("Not Found", status_code=404)
    dist_root = _WEB_DIST_DIR.resolve()
    if rel_path:
        try:
            candidate = (dist_root / rel_path).resolve()
            candidate.relative_to(dist_root)
            if candidate.is_file():
                headers = {"Cache-Control": "no-cache"} if candidate.name in {"sw.js", "index.html"} else None
                return FileResponse(candidate, headers=headers)
        except (OSError, ValueError):
            pass
    index_file = dist_root / "index.html"
    if index_file.is_file():
        return FileResponse(index_file, headers={"Cache-Control": "no-cache"})
    return Response("Not Found", status_code=404)


def create_app(
    *,
    trace_dir: str | Path = "runs",
    registry_factory: RegistryFactory | None = None,
    run_agent_fn: RunAgentFn | None = None,
    memory_factory: MemoryFactory | None = None,
    llm: Any = None,
    default_model: str | None = None,
    run_service: Any = None,
    auth_mode: str | None = None,
    identity_provider: Any = None,
    repair_enabled: bool = True,
) -> Starlette:
    """Build an ASGI app; dependencies are injectable for offline tests."""

    from agent.config import configured_env, settings
    from agent.errors import ConfigError

    env_auth_mode = os.environ.get("AGENT_AUTH_MODE", "").strip().lower()
    auth_mode = auth_mode or env_auth_mode or settings.auth_mode
    if auth_mode not in {"private", "public"}:
        raise ConfigError("AGENT_AUTH_MODE must be private or public")
    if auth_mode == "private":
        from agent.user_settings import apply_user_settings

        apply_user_settings()
    else:
        from agent.user_settings import restore_baseline_settings

        restore_baseline_settings()
    if trace_dir == "runs":
        from agent.paths import runs_dir

        trace_dir = runs_dir()
    if auth_mode == "public" and identity_provider is None:
        from agent.web.auth import resolve_default_identity_provider

        identity_provider = resolve_default_identity_provider()
    if auth_mode == "public" and identity_provider is None:
        raise ConfigError("公开模式需要配置服务端身份提供方；不得回退到 local-user")

    # Evaluations execute in this process so the first-draft policy reaches the run.
    configured_run_db = configured_env("AGENT_RUN_DB_PATH", "run_db_path")
    if run_service is None and repair_enabled and configured_run_db:
        from agent.runtime.service import RunService
        from agent.storage.db import RunDatabase

        run_service = RunService(RunDatabase(configured_run_db))
    if auth_mode == "public" and run_service is None:
        raise ConfigError("公开模式需要启用包含用户归属字段的持久化运行存储")
    manager = RunManager(
        trace_dir=trace_dir,
        registry_factory=registry_factory,
        run_agent_fn=run_agent_fn,
        memory_factory=memory_factory,
        llm=llm,
        default_model=default_model,
        run_service=run_service,
        auth_mode=auth_mode,
        repair_enabled=repair_enabled,
    )

    @asynccontextmanager
    async def lifespan(app: Starlette):
        try:
            yield
        finally:
            await manager.shutdown()

    from agent.integrations.flights import flight_quotes
    from agent.web.research import research
    from agent.web.settings_api import (
        get_settings_route,
        put_settings_route,
        test_llm_route,
    )
    from agent.web.workspace import workspace

    routes = [
        Route("/api/runs/{run_id}/workspace", workspace, methods=["GET", "PUT"]),
        Route("/api/runs/{run_id}/research", research, methods=["POST"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/settings", get_settings_route, methods=["GET"]),
        Route("/api/settings", put_settings_route, methods=["PUT"]),
        Route("/api/settings/test-llm", test_llm_route, methods=["POST"]),
        Route("/api/flight-quotes", flight_quotes, methods=["GET", "POST"]),
        Route("/api/capabilities", capabilities, methods=["GET"]),
        Route("/api/models", list_models, methods=["GET"]),
        Route("/api/maps/config", map_config, methods=["GET"]),
        Route("/api/maps/preview", map_preview, methods=["GET"]),
        Route("/api/maps/nearby", map_nearby, methods=["POST"]),
        Route("/api/runs/{run_id}/map", repair_run_map, methods=["POST"]),
        Route("/api/runs", create_run, methods=["POST"]),
        Route("/api/runs", list_runs, methods=["GET"]),
        Route("/api/runs/{run_id}/events", event_stream, methods=["GET"]),
        Route("/api/runs/{run_id}/enrichment/events", enrichment_event_stream, methods=["GET"]),
        Route("/api/runs/{run_id}/enrichment/retry", retry_enrichment, methods=["POST"]),
        Route("/api/runs/{run_id}/undo", undo_run, methods=["POST"]),
        Route("/api/runs/{run_id}/replan-from-now", replan_from_now, methods=["POST"]),
        Route("/api/runs/{run_id}/itinerary", get_itinerary, methods=["GET"]),
        Route("/api/runs/{run_id}/itinerary", patch_itinerary, methods=["PATCH"]),
        Route("/api/runs/{run_id}/insights", get_run_insights, methods=["GET"]),
        Route("/api/runs/{run_id}/export/{export_format}", export_itinerary, methods=["GET"]),
        Route("/api/runs/{run_id}/rednote-images/{image_index:int}", get_rednote_image, methods=["GET"]),
        Route("/api/destination-image", get_destination_image, methods=["GET"]),
        Route("/api/runs/{run_id}/cancel", cancel_run, methods=["POST"]),
        Route("/api/runs/{run_id}/card-proximity", resolve_card_proximity, methods=["POST"]),
        Route("/api/parse-paste", parse_paste, methods=["POST"]),
        Route("/api/mediate-group", mediate_group, methods=["POST"]),
        Route("/api/runs/{run_id}/steer", steer_run, methods=["POST"]),
        Route("/api/runs/{run_id}", get_run, methods=["GET"]),
        Route("/api/memories", list_memories, methods=["GET"]),
        Route("/api/memories", create_memory, methods=["POST"]),
        Route("/api/memories/{memory_id}", delete_memory, methods=["DELETE"]),
        Route("/api/usage/summary", get_usage_summary, methods=["GET"]),
        Route("/api/fx/rates", fx_rates, methods=["GET"]),
        Route("/api/sessions", list_sessions, methods=["GET"]),
        Route("/api/sessions/clear", clear_history, methods=["POST"]),
        Route("/api/sessions/restore", restore_history, methods=["POST"]),
        Route("/api/sessions/{session_id}/timeline", get_session_timeline, methods=["GET"]),
        Route("/{path:path}", spa_static, methods=["GET", "HEAD"]),
    ]
    from agent.web.auth import IdentityMiddleware
    from agent.web.security import APISecurityMiddleware

    middleware = []
    if auth_mode == "private":
        middleware.append(
            Middleware(
                CORSMiddleware,
                allow_origins=[
                    "http://localhost:5173",
                    "http://127.0.0.1:5173",
                    "http://localhost:5174",
                    "http://127.0.0.1:5174",
                ],
                allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                allow_headers=["Authorization", "Content-Type", "Last-Event-ID"],
            )
        )
    middleware.extend(
        [
            Middleware(
                APISecurityMiddleware,
                path_body_limits={"/api/parse-paste": 3_145_728},
                auth_mode=auth_mode,
            ),
            Middleware(
                IdentityMiddleware, mode=auth_mode, provider=identity_provider
            ),
        ]
    )
    app = Starlette(routes=routes, middleware=middleware, lifespan=lifespan)
    app.state.run_manager = manager
    app.state.auth_mode = auth_mode
    return app


class _LazyApp:
    """Defer default ASGI app creation until first call so public-mode imports stay side-effect-free."""

    def __init__(self) -> None:
        self._inner: Starlette | None = None

    def _get_app(self) -> Starlette:
        if self._inner is None:
            self._inner = create_app()
        return self._inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get_app(), name)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        await self._get_app()(scope, receive, send)


app = _LazyApp()

__all__ = ["RunManager", "RunRecord", "app", "create_app"]
