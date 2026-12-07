"""Manual, versioned research for saved trips; never invokes an LLM."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import os
import re
import uuid
from contextlib import nullcontext
from copy import deepcopy
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from starlette.responses import JSONResponse

from agent.integrations.evidence import EvidenceExecutor, restore_envelope
from agent.integrations.hotels import (
    decoded,
    destination_anchor,
    search_hotels,
    select_hotel,
)
from agent.security import redact_value
from agent.web.projection import _load_json_object, _valid_id


def public_response(value, **kwargs):
    from agent.web.app import _public_value

    return JSONResponse(_public_value(value, text_limit=12000), **kwargs)


def revision(raw: dict) -> str:
    return hashlib.sha256(json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_itinerary(
    manager,
    record,
    raw,
    messages=None,
    *,
    answer: str | None = None,
    issues: list[str] | None = None,
    validation: str | None = None,
    previous: dict[str, Any] | None = None,
    update_previous: bool = False,
    proposals: dict[Path, dict[str, Any]] | None = None,
    expected_itinerary: dict[str, Any] | None = None,
    atomic_writer: Any = None,
):
    from agent.runtime.service import ResultChangedError, RunService
    from agent.web.route_query import _restore
    from agent.web.runs import APIError, _infer_verification_status_from_itinerary

    if getattr(record, "replay", False):
        raise APIError(409, "REPLAY_READ_ONLY", "回放记录为只读视图，不支持修改。")

    safe_raw = redact_value(raw)
    safe_answer = redact_value(answer if answer is not None else safe_raw.get("answer", record.answer))
    safe_issues = redact_value(record.issues if issues is None else issues)
    path = record.itinerary_path or manager.trace_dir / f"{record.run_id}.itinerary.json"
    messages_path = record.messages_path or manager.trace_dir / f"{record.run_id}.messages.json"
    writes: dict[Path, Any] = {path: safe_raw}
    result = {"answer": safe_answer, "issues": safe_issues, "itinerary": safe_raw}
    if messages is not None:
        writes[messages_path] = redact_value(messages)
    if validation is None:
        validation = record.verification_status
        new_state = _infer_verification_status_from_itinerary(safe_raw)
        if new_state == "evidence_unverified":
            validation = new_state
    if validation is not None:
        result["verification_status"] = validation
    writes[path.with_suffix(".validation.json")] = {
        "answer": safe_answer,
        "issues": safe_issues,
        "verification_status": validation,
    }
    if proposals:
        writes.update({target: redact_value(proposal) for target, proposal in proposals.items()})
    options = None
    if update_previous:
        previous = redact_value(previous)
        writes[path.with_name(f"{record.run_id}.previous_itinerary.json")] = previous
        options = {
            "previous_itinerary": previous["itinerary"] if previous else None,
            "previous_validation": previous["validation"] if previous else None,
        }

    originals: dict[Path, bytes | None] = {}

    def restore_originals() -> None:
        for target, original in reversed(originals.items()):
            current = target.read_bytes() if target.is_file() else None
            if current != original:
                _restore(target, original)
        originals.clear()

    def publish() -> None:
        writer = atomic_writer or atomic_json
        try:
            for target, value in writes.items():
                originals[target] = target.read_bytes() if target.is_file() else None
                if value is None:
                    target.unlink(missing_ok=True)
                else:
                    writer(target, value)
        except BaseException:
            restore_originals()
            raise

    try:
        if isinstance(manager.run_service, RunService):
            manager.run_service.update_terminal_result(
                record.run_id, result, options=options, publish=publish,
                expected_itinerary=expected_itinerary if expected_itinerary is not None else record.itinerary,
            )
        else:
            publish()
            if manager.run_service:
                try:
                    sig_params = inspect.signature(
                        manager.run_service.update_terminal_result
                    ).parameters
                except (TypeError, ValueError):
                    sig_params = {}
                accepts_var_kw = any(
                    param.kind == inspect.Parameter.VAR_KEYWORD
                    for param in sig_params.values()
                )
                extra_kwargs: dict[str, Any] = {}
                if options is not None and (accepts_var_kw or "options" in sig_params):
                    extra_kwargs["options"] = options
                manager.run_service.update_terminal_result(
                    record.run_id, result, **extra_kwargs
                )
    except ResultChangedError:
        raise APIError(409, "VERSION_CHANGED", "行程已有更新，请重新载入后再操作。") from None
    except BaseException:
        restore_originals()
        raise
    record.itinerary_path, record.itinerary = path, safe_raw
    record.answer, record.issues = safe_answer, safe_issues
    if messages is not None:
        record.messages_path = messages_path
    record.verification_status = validation
    if options is not None:
        record.previous_itinerary = options["previous_itinerary"]
        record.previous_validation = options["previous_validation"]


def current_itinerary(record, *, manager=None):
    if manager is None or manager.run_service is None:
        saved = _load_json_object(record.itinerary_path)
        if saved is not None:
            return saved
    return deepcopy(record.itinerary)


def differences(before, after):
    def semantic(value):
        if isinstance(value, dict):
            return {key: semantic(item) for key, item in value.items() if key not in {"fetched_at", "retrieved_at", "checked_at", "evidence_id"}}
        return [semantic(item) for item in value] if isinstance(value, list) else value

    changes = []
    for category, old, new in (
        ("天气", [d.get("weather") for d in before.get("days", [])], [d.get("weather") for d in after.get("days", [])]),
        ("铁路", before.get("rail_revalidation"), after.get("rail_revalidation")),
        ("住宿", before.get("hotel_search"), after.get("hotel_search")),
    ):
        if semantic(old) != semantic(new):
            changes.append({"category": category, "before": old, "after": new})
    return changes


def find_daily(value, depth=0):
    value = decoded(value)
    if depth > 4:
        return None
    if isinstance(value.get("daily"), dict):
        return value["daily"]
    for child in value.values():
        if isinstance(child, (dict, str)) and (found := find_daily(child, depth+1)):
            return found
    return None


async def _all_waiters_disconnected(waiters: list[Any]) -> bool:
    if not waiters:
        return False
    saw_request = False
    for req in waiters:
        if req is None:
            return False
        saw_request = True
        try:
            if not await req.is_disconnected():
                return False
        except RuntimeError:
            return False
    return saw_request


async def query_weather(manager, record, body, *, request=None):
    from agent.itinerary.weather import (
        existing_weather,
        validate_weather_date,
        weather_for_date,
        weather_target,
    )
    from agent.web.app import APIError

    before = current_itinerary(record, manager=manager)
    base = revision(before)
    request_id = body.get("request_id")
    if not isinstance(request_id, str) or not re.fullmatch(r"[a-f0-9]{32}", request_id):
        raise APIError(400, "BAD_REQUEST_ID", "无效请求编号。")
    if not isinstance(body.get("base_revision"), str):
        raise APIError(409, "VERSION_REQUIRED", "请先刷新当前行程再查询天气。")
    folder = manager.trace_dir / "revisions" / record.run_id
    path = folder / f"{request_id}.json"
    day_index, selected_date, place_id = body.get("day_index"), body.get("date"), body.get("place_id")
    target = {"day_index": day_index, "date": selected_date, "place_id": place_id}
    if path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if (cached.get("action") == "weather" and cached.get("target") == target
                and cached.get("base_revision") == body["base_revision"] and revision(cached["after"]) == base):
            return public_response({"run_id": record.run_id, "itinerary": before, "revision": base, "applied": True, "notes": []})
        raise APIError(409, "VERSION_CHANGED", "重复请求与当前行程不匹配，请刷新后重试。")
    if body["base_revision"] != base:
        raise APIError(409, "VERSION_CHANGED", "行程已有更新，请刷新后重试天气查询。")
    if place_id is not None and (not isinstance(place_id, str) or not place_id or len(place_id) > 200):
        raise APIError(400, "BAD_PLACE", "请选择本日有效地点。")
    try:
        validate_weather_date(before, day_index, selected_date)
        place = weather_target(before, day_index, place_id)
    except ValueError as error:
        raise APIError(422, "WEATHER_TARGET_UNAVAILABLE", str(error)) from None

    pending = getattr(manager, "weather_queries", None)
    if pending is None:
        pending = manager.weather_queries = {}
    key = (record.run_id, base, selected_date, place.get("id"), day_index)
    entry = pending.get(key)
    waiter_token = object()
    if entry is None:
        entry = {
            "requests": {request_id: target},
            "waiters": {waiter_token: request},
        }

        async def lookup():
            if callable(getattr(manager, "_research_lock", None)):
                lock = manager._research_lock(record.run_id)
            else:
                locks = getattr(manager, "research_locks", None)
                if locks is None:
                    locks = manager.research_locks = {}
                lock = locks.setdefault(record.run_id, asyncio.Lock())
            if lock.locked():
                raise APIError(409, "RESEARCH_RUNNING", "本行程正在查询资料，请稍后重试。")
            async with lock:
                if await _all_waiters_disconnected(list(entry["waiters"].values())):
                    raise APIError(409, "RESEARCH_CANCELLED", "天气查询已取消，原行程已保留。")
                messages = []
                if record.messages_path and record.messages_path.is_file():
                    stored = json.loads(record.messages_path.read_text(encoding="utf-8"))
                    messages = stored if isinstance(stored, list) else stored.get("messages", [])
                new_messages = []
                weather = existing_weather(before, messages, day_index, place)
                if weather is None:
                    from agent.maps.navigation import weather_coordinates

                    borrow = getattr(manager, "borrow_registry", None)
                    ctx = borrow() if callable(borrow) else nullcontext(await manager._ensure_registry())
                    async with ctx as registry:
                        execute = EvidenceExecutor(registry, new_messages, limit=1)
                        lng, lat = weather_coordinates(place)
                        async with asyncio.timeout(45):
                            answer = await execute("open_meteo__weather_forecast", {
                                "latitude": lat, "longitude": lng, "start_date": selected_date, "end_date": selected_date,
                                "timezone": "Asia/Shanghai", "daily": ["weather_code", "temperature_2m_max", "temperature_2m_min"],
                            })
                    matched = weather_for_date(answer.get("data"), selected_date) if answer.get("ok") else None
                    if matched is None:
                        raise APIError(502, "WEATHER_UNAVAILABLE", "未取得该地点与日期的天气，原资料已保留，请稍后重试；也可自行查询天气。")
                    values, text = matched
                    weather = {"text": text, "temp_min": values.get("temperature_2m_min"), "temp_max": values.get("temperature_2m_max"),
                               "place_id": place.get("id"), "source": {"kind": "tool", "tool": "open_meteo__weather_forecast",
                               "evidence_id": answer.get("evidence_id"), "retrieved_at": datetime.now(UTC).isoformat(),
                               "note": f"{place.get('name', '')} · {selected_date}"}}
                if await _all_waiters_disconnected(list(entry["waiters"].values())):
                    raise APIError(409, "RESEARCH_CANCELLED", "天气查询已取消，原行程已保留。")
                if (manager.records.get(record.run_id) is not record or record.status in {"running", "queued", "cancelling", "waiting_approval"}
                        or revision(current_itinerary(record, manager=manager)) != base):
                    raise APIError(409, "VERSION_CHANGED", "查询期间行程已有更新，请刷新后重试。")
                after = deepcopy(before)
                after["days"][day_index]["weather"] = weather
                base_proposal = {"action": "weather", "base_revision": base,
                                 "created_at": datetime.now(UTC).isoformat(), "before": before, "after": after,
                                 "changes": differences(before, after), "notes": [], "categories": ["weather"],
                                 "before_messages": messages, "messages": messages + new_messages}
                proposals = {
                    folder / f"{identifier}.json": {**base_proposal, "id": identifier, "target": req_target}
                    for identifier, req_target in entry["requests"].items()
                }
                save_itinerary(manager, record, after, base_proposal["messages"],
                               update_previous=False,
                               proposals=proposals, expected_itinerary=before)
                return {"run_id": record.run_id, "itinerary": record.itinerary,
                        "revision": revision(record.itinerary), "applied": True, "notes": []}

        task = entry["task"] = asyncio.create_task(lookup())
        pending[key] = entry

        def finished(completed):
            if pending.get(key) is entry:
                pending.pop(key, None)
            if not completed.cancelled():
                completed.exception()

        task.add_done_callback(finished)
    else:
        entry["requests"][request_id] = target
        entry["waiters"][waiter_token] = request

    try:
        return public_response(await asyncio.shield(entry["task"]))
    except asyncio.CancelledError:
        entry["waiters"].pop(waiter_token, None)
        if not entry["waiters"] and not entry["task"].done():
            entry["task"].cancel()
            try:
                await entry["task"]
            except BaseException as exc:  # noqa: BLE001
                _ = exc
        raise
    finally:
        entry["waiters"].pop(waiter_token, None)


async def refresh_facts(raw, messages, execute, categories, *, query="", new_messages=None):
    result, notes = deepcopy(raw), []
    if "weather" in categories:
        request = raw["request_summary"]
        anchor = destination_anchor(raw)
        try:
            start, end = (date.fromisoformat(request[key]) for key in ("start_date", "end_date"))
            today = (datetime.now(UTC)+timedelta(hours=8)).date()
            if not today <= start <= end <= today + timedelta(days=14) or not anchor:
                raise ValueError
            from agent.itinerary.weather import _distance_km, weather_target
            from agent.maps.navigation import weather_coordinates

            lng, lat = weather_coordinates(anchor)
            for day_index in range(len(raw.get("days", []))):
                try:
                    target = weather_target(raw, day_index)
                except ValueError:
                    notes.append("本行程天气地点未能唯一确认，请在逐日安排中选择日期与地点单独查询。")
                    raise ValueError from None
                if _distance_km((lng, lat), weather_coordinates(target)) > 5:
                    notes.append("本行程包含多个天气地点，请在逐日安排中选择日期与地点单独查询。")
                    raise ValueError
            answer = await execute("open_meteo__weather_forecast", {"latitude": lat, "longitude": lng, "start_date": start.isoformat(), "end_date": end.isoformat(), "timezone": "Asia/Shanghai", "daily": ["weather_code", "temperature_2m_max", "temperature_2m_min"]})
            daily = find_daily(answer.get("data")) if answer.get("ok") else None
            if not daily:
                raise ValueError
            for day in result.get("days", []):
                if day["date"] not in daily.get("time", []):
                    notes.append(f"{day['date']}天气未覆盖，保留原资料。")
                    continue
                index = daily["time"].index(day["date"])
                code = daily.get("weather_code", [])[index]
                text = {0: "晴", 1: "晴间多云", 2: "局部多云", 3: "阴", 45: "雾", 48: "雾"}.get(code, "雷暴" if code >= 95 else "降雪" if 71 <= code <= 77 or code in (85, 86) else "降雨")
                day["weather"] = {"text": text, "temp_min": daily["temperature_2m_min"][index], "temp_max": daily["temperature_2m_max"][index], "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": answer.get("evidence_id"), "retrieved_at": datetime.now(UTC).isoformat()}}
        except (ValueError, KeyError, IndexError, TypeError):
            notes.append("天气复核暂不可用或超出预测范围；原天气没有被覆盖，请留意原查询时间。")
    if "rail" in categories:
        seen, checks = set(), []
        for message in reversed(messages):
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                if function.get("name") != "rail__get-tickets":
                    continue
                args = decoded(function.get("arguments"))
                key = json.dumps(args, sort_keys=True)
                if key in seen or len(seen) >= 4:
                    continue
                seen.add(key)
                response = await execute("rail__get-tickets", args)
                original = await restore_envelope(next((decoded(m.get("content")) for m in messages if m.get("tool_call_id") == call.get("id")), {}))
                valid = response.get("ok") and response.get("data") is not None and decoded(response.get("data")).get("success") is not False
                changed = valid and response.get("data") != original.get("data")
                checks.append({"request": args, "ok": bool(valid), "changed": bool(changed), "checked_at": datetime.now(UTC).isoformat(), "previous_data": original.get("data"), "latest_data": response.get("data") if valid else None, "summary": "查询资料发生变化，需重新确认所选班次与票价。" if changed else "本次查询资料未变化。" if valid else "查询失败，保留原资料。"})
        result["rail_revalidation"] = checks
        if not checks:
            notes.append("缺少原铁路站点/日期查询记录；请补充后重新规划铁路，未猜测参数。")
        if any(check["changed"] for check in checks):
            notes.append("铁路资料发生变化；原行程时间暂不自动重排，原票价不作为当前有效报价。")
            for leg in result.get("transport", []):
                if (leg.get("source") or {}).get("tool", "").startswith("rail__"):
                    leg["status"] = "pending"
                    leg["source"] = {"kind": "knowledge", "note": "复核资料变化，原班次待重新确认。"}
    if "hotel" in categories:
        old_state = raw.get("hotel_search") or {}
        selected = old_state.get("selected_id")
        old_offer = next((p for p in old_state.get("offers", []) if p["id"] == selected), {})
        result = await search_hotels(result, execute, query=query)
        if selected and any(all(p.get(key) == old_offer.get(key) for key in ("id", "room_name", "breakfast", "cancellation")) for p in (result.get("hotel_search") or {}).get("offers", [])):
            extra_messages = new_messages if new_messages is not None else getattr(execute, "messages", None)
            combined_messages = [
                *messages,
                *(extra_messages if isinstance(extra_messages, list) else ()),
            ]
            result = select_hotel(result, selected, messages=combined_messages)
        elif selected:
            for quote in result.get("travel_quotes", []):
                if quote.get("category") == "hotel":
                    quote["stale"] = True
            notes.append("原酒店房型报价未重新确认，旧价已标为过期；请比较新候选。")
    result["unconfirmed"] = list(dict.fromkeys([*result.get("unconfirmed", []), *notes]))
    from agent.itinerary.rendering import render_itinerary_answer

    result["answer"] = render_itinerary_answer(result)
    return result, notes


async def research(request):
    from agent.web.app import APIError, _json_body, _route_error
    from agent.web.auth import current_principal, get_owned_run

    manager = request.app.state.run_manager
    try:
        principal = current_principal(request)
        run_id = request.path_params["run_id"]
        if _valid_id(run_id) is not None and run_id not in manager.records and manager.run_service is None:
            manager._hydrate_persisted_runs(user_id=principal.user_id)
        record = get_owned_run(manager, run_id, principal)
        if getattr(record, "replay", False):
            raise APIError(409, "REPLAY_READ_ONLY", "回放记录为只读视图，不支持查询或修改。")
        if record.status in {"running", "queued", "cancelling", "waiting_approval"} or not record.itinerary:
            raise APIError(409, "RUN_NOT_READY", "行程生成后才能查询或复核。")
        body = await _json_body(request)
        action = body.get("action", "refresh")
        if action not in {"hotels", "select_hotel", "refresh", "apply", "versions", "restore", "weather", "route"}:
            raise APIError(400, "BAD_ACTION", "未知操作。")
        if action == "weather":
            return await query_weather(manager, record, body, request=request)
        if action == "route":
            from agent.web.route_query import query_route

            return await query_route(manager, record, body, request=request)
        if callable(getattr(manager, "_research_lock", None)):
            lock = manager._research_lock(run_id)
        else:
            locks = getattr(manager, "research_locks", None)
            if locks is None:
                locks = manager.research_locks = {}
            lock = locks.setdefault(run_id, asyncio.Lock())
        if lock.locked():
            raise APIError(409, "RESEARCH_RUNNING", "本行程正在查询，请稍后。")
        async with lock:
            before = current_itinerary(record, manager=manager)
            base = revision(before)
            if body.get("base_revision") and body["base_revision"] != base:
                raise APIError(409, "VERSION_CHANGED", "行程已有更新，请重新载入后再操作。")
            folder = manager.trace_dir / "revisions" / run_id
            if action == "versions":
                rows = [json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*.json")]
                return public_response({"revision": base, "versions": [{"id": row["id"], "created_at": row["created_at"], "changes": row["changes"], "notes": row["notes"]} for row in sorted(rows, key=lambda row: row["created_at"], reverse=True)[:10]]})
            if action in {"apply", "restore"}:
                identifier = str(body.get("proposal_id", ""))
                if not re.fullmatch(r"[a-f0-9]{32}", identifier):
                    raise APIError(400, "BAD_REVISION", "无效版本编号。")
                path = folder / f"{identifier}.json"
                if not path.is_file():
                    raise APIError(404, "REVISION_NOT_FOUND", "找不到此版本。")
                proposal = json.loads(path.read_text(encoding="utf-8"))
                if action == "apply" and proposal["base_revision"] != base:
                    raise APIError(409, "VERSION_CHANGED", "行程已有更新，本次复核不能覆盖新版本。")
                if action == "restore" and body.get("base_revision") != base:
                    raise APIError(409, "VERSION_CHANGED", "恢复旧版前请刷新当前行程。")
                after = proposal["after"] if action == "apply" else proposal["before"]
                save_itinerary(manager, record, after,
                               proposal.get("messages") if action == "apply" else proposal.get("before_messages"),
                               update_previous=False,
                               expected_itinerary=before)
                return public_response({"itinerary": record.itinerary, "revision": revision(record.itinerary)})
            messages = []
            if record.messages_path and record.messages_path.is_file():
                stored = json.loads(record.messages_path.read_text(encoding="utf-8"))
                messages = stored if isinstance(stored, list) else stored.get("messages", [])
            if action == "select_hotel":
                after = select_hotel(before, str(body.get("offer_id", "")), messages=messages)
                notes = []
            else:
                request_id = body.get("request_id")
                if request_id is not None and not re.fullmatch(r"[a-f0-9]{32}", str(request_id)):
                    raise APIError(400, "BAD_REQUEST_ID", "无效请求编号。")
                if action == "refresh" and request_id and (cached_path := folder / f"{request_id}.json").is_file():
                    cached = json.loads(cached_path.read_text(encoding="utf-8"))
                    if cached["base_revision"] != base or cached.get("categories") != body.get("categories", ["weather", "rail", "hotel"]):
                        raise APIError(409, "VERSION_CHANGED", "重复请求与当前行程不匹配。")
                    return public_response({"proposal_id": request_id, "base_revision": base, "changes": cached["changes"], "notes": cached["notes"], "revision": base})
                new_messages = []
                borrow = getattr(manager, "borrow_registry", None)
                ctx = borrow() if callable(borrow) else nullcontext(await manager._ensure_registry())
                async with ctx as registry:
                    execute = EvidenceExecutor(registry, new_messages, limit=10)
                    async with asyncio.timeout(65):
                        if action == "hotels":
                            rooms = body.get("rooms")
                            if type(rooms) is not int or not 1 <= rooms <= 10:
                                raise APIError(400, "BAD_ROOMS", "房间数需为1–10。")
                            after = await search_hotels(before, execute, query=manager._request_query(record), rooms=rooms)
                            notes = (after.get("hotel_search") or {}).get("notes", [])
                        else:
                            categories = body.get("categories", ["weather", "rail", "hotel"])
                            if not isinstance(categories, list) or not categories or any(value not in {"weather", "rail", "hotel"} for value in categories):
                                raise APIError(400, "BAD_CATEGORIES", "请选择天气、铁路或住宿。")
                            after, notes = await refresh_facts(
                                before,
                                messages,
                                execute,
                                categories,
                                query=manager._request_query(record),
                                new_messages=new_messages,
                            )
            if revision(current_itinerary(record, manager=manager)) != base:
                raise APIError(409, "VERSION_CHANGED", "查询期间行程已有更新，请重新查询。")
            identifier = body.get("request_id") if action == "refresh" and body.get("request_id") else uuid.uuid4().hex
            proposal = {"id": identifier, "base_revision": base, "created_at": datetime.now(UTC).isoformat(), "before": before, "after": after, "changes": differences(before, after), "notes": notes, "categories": body.get("categories", ["weather", "rail", "hotel"]), "before_messages": messages, "messages": messages + (new_messages if action != "select_hotel" else [])}
            from agent.itinerary.validation import check_itinerary

            checked = check_itinerary(after)
            path = folder / f"{identifier}.json"
            if action == "refresh":
                atomic_json(path, proposal)
            else:
                save_itinerary(manager, record, after, proposal["messages"],
                               update_previous=False,
                               proposals={path: proposal}, expected_itinerary=before)
                after = record.itinerary
            return public_response({"proposal_id": identifier, "base_revision": base, "itinerary": after, "changes": proposal["changes"], "notes": notes, "conflicts": checked.get("field_errors", []), "applied": action != "refresh", "revision": revision(after) if action != "refresh" else base})
    except TimeoutError:
        return JSONResponse(
            {"error": {"code": "RESEARCH_TIMEOUT", "message": "复核超时，原行程保持不变。"}},
            status_code=504,
        )
    except ValueError:
        return JSONResponse(
            {"error": {"code": "BAD_REQUEST", "message": "参数或报价已失效，请刷新后重试。"}},
            status_code=400,
        )
    except Exception as error:  # noqa: BLE001
        return _route_error(error, request)
