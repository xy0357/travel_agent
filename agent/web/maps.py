"""Domestic map display and bounded evidence repair for persisted itineraries."""

from __future__ import annotations

import asyncio
import json
import math
import time
from contextlib import suppress
from typing import Any

import httpx
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from agent.config import settings
from agent.integrations.providers import SQLiteRateLimiter
from agent.itinerary.pipeline import finalize_output
from agent.maps.enrichment import complete_map_evidence
from agent.maps.overseas import resolve_overseas_center
from agent.maps.provider import AMapProvider, _is_osm_disabled, search_nearby_pois
from agent.runtime.trace import append_event
from agent.web.projection import MAX_ANSWER_CHARS, _public_value, _valid_id
from agent.web.research import atomic_json, save_itinerary  # noqa: F401

_CENTERS: dict[tuple[str, bool, bool], tuple[float, dict[str, float]]] = {}
_IMAGES: dict[str, tuple[float, bytes, str]] = {}
_NEARBY_CACHE: dict[
    tuple[float, float, str, int, str, str, str, bool, bool],
    tuple[float, dict[str, Any]],
] = {}


async def map_config(request: Request) -> JSONResponse:
    from agent.web.app import _route_error

    try:
        amap_active = bool(getattr(settings, "amap_enabled", True))
        amap_key_configured = bool(amap_active and settings.amap_api_key)
        destination = request.query_params.get("destination", "").strip()[:80]
        center_key = (destination, amap_active, amap_key_configured)
        cached_center = _CENTERS.get(center_key)
        center = (
            cached_center[1]
            if cached_center is not None and time.monotonic() - cached_center[0] < 300
            else None
        )
        if center is None and destination and amap_key_configured:
            try:
                limiter = await asyncio.to_thread(
                    SQLiteRateLimiter,
                    settings.external_rate_limit_db,
                    min_interval_s=settings.external_rate_limit_s,
                )
                await limiter.acquire("amap")
                async with httpx.AsyncClient(timeout=6, follow_redirects=False, trust_env=False) as client:
                    r = await client.get(
                        "https://restapi.amap.com/v3/geocode/geo",
                        params={
                            "key": settings.amap_api_key,
                            "address": destination,
                            "city": destination,
                        },
                    )
                    r.raise_for_status()
                    data = r.json()
                geocodes = data.get("geocodes") or []
                city_candidates = [
                    item
                    for item in geocodes
                    if isinstance(item, dict) and item.get("level") == "市"
                ]
                if len(city_candidates) == 1:
                    geocodes = city_candidates
                if data.get("status") == "1" and len(geocodes) == 1:
                    lng, lat = map(float, geocodes[0]["location"].split(","))
                    if (
                        math.isfinite(lng)
                        and math.isfinite(lat)
                        and -180 <= lng <= 180
                        and -90 <= lat <= 90
                    ):
                        center = {"longitude": lng, "latitude": lat}
                        if len(_CENTERS) >= 100:
                            _CENTERS.pop(next(iter(_CENTERS)))
                        _CENTERS[center_key] = (time.monotonic(), center)
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                pass
        if center is None and destination:
            overseas_center = resolve_overseas_center(destination)
            if overseas_center is not None:
                center = overseas_center
                if len(_CENTERS) >= 100:
                    _CENTERS.pop(next(iter(_CENTERS)))
                _CENTERS[center_key] = (time.monotonic(), center)
        is_public = getattr(request.app.state, "auth_mode", "private") == "public"
        js_api_key = settings.amap_js_api_key if amap_active and settings.amap_js_api_key else None
        js_security_code = settings.amap_js_security_code if amap_active and not is_public and settings.amap_js_security_code else None
        return JSONResponse(
            {
                "js_available": bool(amap_active and settings.amap_js_api_key),
                # The JS API key is necessarily visible to browsers. Restrict it to
                # this app's allowed domains in the AMap console.
                "js_api_key": js_api_key,
                "js_security_code": js_security_code,
                "preview_available": bool(amap_active and settings.amap_api_key),
                "center": center,
            },
            headers={"Cache-Control": "no-store"},
        )
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def map_preview(request: Request) -> Response:
    from agent.web.app import _route_error

    try:
        if not getattr(settings, "amap_enabled", True) or not settings.amap_api_key:
            return JSONResponse(
                {"error": {"code": "MAP_NOT_CONFIGURED", "message": "地图服务尚未配置"}},
                status_code=503,
            )
        try:
            lng = float(request.query_params["lng"])
            lat = float(request.query_params["lat"])
            zoom = int(request.query_params.get("zoom", "12"))
            width = int(request.query_params.get("width", "800"))
            height = int(request.query_params.get("height", "500"))
            if not (
                math.isfinite(lng)
                and math.isfinite(lat)
                and -180 <= lng <= 180
                and -85 <= lat <= 85
                and 3 <= zoom <= 17
                and 1 <= width <= 1024
                and 1 <= height <= 1024
            ):
                raise ValueError
        except (ValueError, KeyError):
            return JSONResponse(
                {"error": {"code": "INVALID_MAP_VIEW", "message": "地图视野参数无效"}},
                status_code=400,
            )
        cache_key = f"{lng:.6f},{lat:.6f}/{zoom}/{width}/{height}"
        cached = _IMAGES.get(cache_key)
        if cached and time.monotonic() - cached[0] < 300:
            return Response(
                cached[1],
                media_type=cached[2],
                headers={"Cache-Control": "private, max-age=300"},
            )
        try:
            limiter = await asyncio.to_thread(
                SQLiteRateLimiter,
                settings.external_rate_limit_db,
                min_interval_s=settings.external_rate_limit_s,
            )
            await limiter.acquire("amap")
            async with httpx.AsyncClient(timeout=8, follow_redirects=False, trust_env=False) as client:
                r = await client.get(
                    "https://restapi.amap.com/v3/staticmap",
                    params={
                        "key": settings.amap_api_key,
                        "location": f"{lng:.6f},{lat:.6f}",
                        "zoom": zoom,
                        "size": f"{width}*{height}",
                    },
                )
                r.raise_for_status()
            content_type = r.headers.get("content-type", "").split(";")[0]
            if (
                content_type not in {"image/png", "image/jpeg"}
                or len(r.content) > 5_000_000
            ):
                return JSONResponse(
                    {"error": {"code": "MAP_PREVIEW_UNAVAILABLE", "message": "地图预览暂时不可用"}},
                    status_code=502,
                )
            if len(_IMAGES) >= 32:
                _IMAGES.pop(next(iter(_IMAGES)))
            _IMAGES[cache_key] = (time.monotonic(), r.content, content_type)
            return Response(
                r.content,
                media_type=content_type,
                headers={"Cache-Control": "private, max-age=300"},
            )
        except httpx.HTTPError:
            return JSONResponse(
                {"error": {"code": "MAP_PREVIEW_UNAVAILABLE", "message": "地图预览暂时不可用"}},
                status_code=502,
            )
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def repair_run_map(request: Request) -> JSONResponse:
    from agent.web.app import APIError, _route_error
    from agent.web.auth import current_principal, get_owned_run

    try:
        manager = request.app.state.run_manager
        principal = current_principal(request)
        run_id = request.path_params["run_id"]
        if _valid_id(run_id) is not None and run_id not in manager.records and manager.run_service is None:
            manager._hydrate_persisted_runs(user_id=principal.user_id)
        record = get_owned_run(manager, run_id, principal)
        if getattr(record, "replay", False):
            raise APIError(409, "REPLAY_READ_ONLY", "回放记录为只读视图，不支持补全地图")
        if record.status in {"running", "queued", "cancelling", "waiting_approval"}:
            raise APIError(409, "RUN_STILL_RUNNING", "行程仍在生成中，完成后才可补全地图")
        if not record.itinerary or not getattr(settings, "amap_enabled", True) or not settings.amap_api_key:
            raise APIError(409, "MAP_REPAIR_NOT_AVAILABLE", "当前行程或地图配置暂不支持补全地图")
        if callable(getattr(manager, "_research_lock", None)):
            lock = manager._research_lock(record.run_id)
        else:
            locks = getattr(manager, "research_locks", None)
            if locks is None:
                locks = manager.research_locks = {}
            lock = locks.setdefault(record.run_id, asyncio.Lock())
        if lock.locked():
            raise APIError(409, "MAP_REPAIR_RUNNING", "正在补全该行程地图，请稍候")
        async with lock:
            original = record.itinerary
            messages: list[dict[str, Any]] = []
            if record.messages_path and record.messages_path.is_file():
                saved = json.loads(record.messages_path.read_text(encoding="utf-8"))
                messages = saved if isinstance(saved, list) else saved.get("messages", [])
            limiter = await asyncio.to_thread(
                SQLiteRateLimiter,
                settings.external_rate_limit_db,
                min_interval_s=settings.external_rate_limit_s,
            )
            providers = {
                name: AMapProvider(name, settings.amap_api_key, limiter, timeout_s=12)
                for name in ("geo", "route")
            }
            sem = asyncio.Semaphore(3)
            calls_count = 0

            async def execute(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
                async def one(call: dict[str, Any]) -> dict[str, Any]:
                    nonlocal calls_count
                    name = call["function"]["name"]
                    calls_count += 1
                    started = time.monotonic()
                    if record.trace_path and record.trace_path.is_file():
                        append_event(
                            record.trace_path,
                            record.run_id,
                            "tool_call",
                            name=name,
                            call_id=call["id"],
                        )
                    if calls_count > 16:
                        envelope = {
                            "ok": False,
                            "tool": name,
                            "error": {"code": "MAP_CALL_LIMIT"},
                        }
                    else:
                        async with sem:
                            result = await providers[
                                "geo" if name.endswith("geocode") else "route"
                            ].fetch(**json.loads(call["function"]["arguments"]))
                        envelope = {
                            "ok": result.ok,
                            "tool": name,
                            "data": result.data,
                            "meta": {
                                "fetched_at": result.fetched_at.isoformat()
                                if result.fetched_at
                                else None
                            },
                            "error": None
                            if result.ok
                            else {
                                "code": result.error_code,
                                "message": result.error_detail,
                            },
                        }
                    if record.trace_path and record.trace_path.is_file():
                        append_event(
                            record.trace_path,
                            record.run_id,
                            "tool_result",
                            name=name,
                            call_id=call["id"],
                            kind="native",
                            ok=envelope["ok"],
                            duration_ms=round((time.monotonic() - started) * 1000),
                            error_code=(envelope.get("error") or {}).get("code"),
                        )
                    return {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(envelope, ensure_ascii=False),
                    }

                return await asyncio.gather(*(one(call) for call in calls))

            raw = await complete_map_evidence(
                original, messages, execute, timeout_s=40
            )
            itinerary, issues = finalize_output(raw, messages, render_answer=True)
            previous_answer = record.answer
            for message in reversed(messages):
                if (
                    message.get("role") == "assistant"
                    and message.get("content") == previous_answer
                ):
                    message["content"] = itinerary["answer"]
                    break
            save_itinerary(manager, record, itinerary, messages, issues=issues,
                           validation="evidence_unverified" if issues else None,
                           update_previous=False,
                           expected_itinerary=original)
            if record.trace_path and record.trace_path.is_file():
                with suppress(OSError):
                    append_event(
                        record.trace_path,
                        record.run_id,
                        "output_validated",
                        schema_ok=not issues,
                        issues=issues,
                    )
            return JSONResponse(
                _public_value(
                    {"itinerary": itinerary, "issues": issues},
                    text_limit=MAX_ANSWER_CHARS,
                )
            )
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)


async def map_nearby(request: Request) -> JSONResponse:
    from agent.web.app import _route_error

    try:
        try:
            payload = await request.json()
        except (ValueError, UnicodeDecodeError):
            return JSONResponse(
                {"error": {"code": "INVALID_JSON", "message": "请求体必须为合法 JSON"}},
                status_code=400,
            )
        if not isinstance(payload, dict):
            return JSONResponse(
                {"error": {"code": "INVALID_JSON", "message": "请求体必须为 JSON 对象"}},
                status_code=400,
            )
        try:
            lat = float(payload.get("lat"))
            lng = float(payload.get("lng"))
        except (TypeError, ValueError):
            return JSONResponse(
                {"error": {"code": "INVALID_COORDINATE", "message": "经纬度坐标无效"}},
                status_code=400,
            )
        if not (math.isfinite(lat) and math.isfinite(lng) and -90 <= lat <= 90 and -180 <= lng <= 180):
            return JSONResponse(
                {"error": {"code": "INVALID_COORDINATE", "message": "经纬度超出有效范围"}},
                status_code=400,
            )
        category = str(payload.get("category") or "food").strip().lower()
        try:
            radius_m = int(payload.get("radius_m") if payload.get("radius_m") is not None else 1000)
        except (TypeError, ValueError):
            radius_m = 1000
        radius_m = max(200, min(3000, radius_m))
        city = str(payload.get("city") or "").strip()[:60]
        destination = str(payload.get("destination") or "").strip()[:80]
        raw_crs = str(payload.get("coordinate_system") or "").strip().upper()
        coordinate_system = (
            "GCJ-02"
            if raw_crs in {"GCJ-02", "GCJ02"}
            else "WGS84"
            if raw_crs in {"WGS84", "WGS-84"}
            else ""
        )

        amap_key = settings.amap_api_key if getattr(settings, "amap_enabled", True) else ""
        cache_key = (
            round(lat, 4),
            round(lng, 4),
            category,
            radius_m,
            city,
            destination,
            coordinate_system,
            bool(amap_key),
            _is_osm_disabled(),
        )
        cached = _NEARBY_CACHE.get(cache_key)
        if cached and time.monotonic() - cached[0] < 300:
            return JSONResponse(cached[1], headers={"Cache-Control": "private, max-age=300"})

        limiter = await asyncio.to_thread(
            SQLiteRateLimiter,
            settings.external_rate_limit_db,
            min_interval_s=settings.external_rate_limit_s,
        )
        result = await search_nearby_pois(
            lat,
            lng,
            category=category,
            radius_m=radius_m,
            city=city,
            destination=destination,
            api_key=amap_key,
            limiter=limiter,
            coordinate_system=coordinate_system,
        )
        if result.get("ok"):
            if len(_NEARBY_CACHE) >= 64:
                _NEARBY_CACHE.pop(next(iter(_NEARBY_CACHE)))
            _NEARBY_CACHE[cache_key] = (time.monotonic(), result)
        return JSONResponse(result, headers={"Cache-Control": "private, max-age=300"})
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)
