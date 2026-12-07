"""One versioned, evidence-bound local route lookup for a saved itinerary."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import uuid
from contextlib import nullcontext
from copy import deepcopy
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent.integrations.evidence import EvidenceExecutor
from agent.itinerary.evidence import _amap_evidence
from agent.itinerary.routes import (
    _amap_route_call_matches_endpoints,
    _route_coordinate,
    _route_geometry_matches_requested_endpoints,
)
from agent.itinerary.schedule import (
    _is_intercity_mode,
    ordered_route_edges,
    required_transport,
    route_schedule_check,
)
from agent.itinerary.time_slots import parse_time_range
from agent.maps.enrichment import _resolve_transport_endpoint, _route_detail_steps
from agent.maps.navigation import valid_geo
from agent.schemas import Itinerary, Source, TransportCoverage, TransportItem
from agent.web.research import (
    _all_waiters_disconnected,
    atomic_json,
    current_itinerary,
    public_response,
    revision,
    save_itinerary,
)
from agent.web.runs import APIError

_BUSY = {"running", "queued", "cancelling", "waiting_approval"}


def _target(raw: dict[str, Any], target: dict[str, Any]):
    rows = [row for row in raw.get("transport_coverage", []) if row.get("id") == target["leg_id"]]
    if len(rows) != 1:
        raise APIError(422, "ROUTE_TARGET_UNAVAILABLE", "所选路段不存在或不唯一，请刷新行程后重试。")
    row = rows[0]
    if row.get("kind") == "intercity":
        raise APIError(422, "ROUTE_INTERCITY_UNSUPPORTED", "本操作只查询市内接驳；城际班次请单独核验。")
    if (row.get("kind") not in {"local", "arrival", "departure"}
            or row.get("day_index") != target["day_index"] or row.get("date") != target["date"]):
        raise APIError(422, "ROUTE_TARGET_UNAVAILABLE", "所选路段与本日日期不匹配，请刷新行程。")
    try:
        itinerary = Itinerary.model_validate(raw)
    except ValidationError as error:
        endpoint_error = any(item["loc"][:1] == ("map_places",) for item in error.errors())
        raise APIError(422, "ROUTE_ENDPOINT_UNAVAILABLE" if endpoint_error else "ROUTE_TARGET_UNAVAILABLE",
                       "保存的地点坐标或路段结构不完整，请先补全地点后重试。") from None
    first = _resolve_transport_endpoint(row["from_name"], itinerary.map_places)
    second = _resolve_transport_endpoint(row["to_name"], itinerary.map_places)
    for place in (first, second):
        raw_place = next((item for item in raw.get("map_places", []) if place and item.get("id") == place.id), None)
        if (place is None or not valid_geo(raw_place)
                or raw_place.get("coordinate_system") != "GCJ-02"
                or place.coordinate_system != "GCJ-02" or target["day_index"] not in place.day_indexes
                or place.source.kind != "tool" or place.source.tool != "data__amap_geocode"
                or not place.source.evidence_id
                or sum(other.id == place.id for other in itinerary.map_places) != 1):
            raise APIError(422, "ROUTE_ENDPOINT_UNAVAILABLE", "本段起终点缺少本日唯一、已核验的高德坐标；请先补全地点，原行程已保留。")
    if first.id == second.id:
        raise APIError(422, "ROUTE_ENDPOINT_UNAVAILABLE", "本段起终点没有解析为两个不同地点，请先确认地点。")
    current = [requirement for requirement in required_transport(itinerary)
               if (requirement.day_index, requirement.date, requirement.kind, requirement.from_name, requirement.to_name)
               == (row["day_index"], row["date"], row["kind"], row["from_name"], row["to_name"])]
    edges = [edge for edge in ordered_route_edges(itinerary)[0]
             if (edge.day_index, edge.origin.name, edge.destination.name)
             == (row["day_index"], row["from_name"], row["to_name"])]
    if (len(current) != 1 or row["kind"] == "local"
            and (len(edges) != 1 or edges[0].pending_reason)):
        raise APIError(422, "ROUTE_TARGET_UNAVAILABLE", "本段已不属于当前明确的行程动线，请刷新后选择现有路段。")
    indexes = []
    for index, leg in enumerate(itinerary.transport):
        if _is_intercity_mode(leg.mode) or leg.day_index not in {target["day_index"], None}:
            continue
        if leg.day_index is None and len(itinerary.days) != 1:
            continue
        start = _resolve_transport_endpoint(leg.from_name, itinerary.map_places)
        end = _resolve_transport_endpoint(leg.to_name, itinerary.map_places)
        if (start is not None and end is not None and (start.id, end.id) == (first.id, second.id)):
            if leg.from_place_id not in {None, first.id} or leg.to_place_id not in {None, second.id}:
                raise APIError(422, "ROUTE_TARGET_UNAVAILABLE", "已存交通段的地点身份与所选路段不一致，请先核对。")
            indexes.append(index)
    if len(indexes) > 1:
        raise APIError(422, "ROUTE_TARGET_UNAVAILABLE", "本段有多个交通方案，无法唯一确定替换目标，请先确认所选方案。")
    if current[0].id != row["id"]:
        prior = itinerary.transport[indexes[0]] if indexes else None
        # A verified requery retains its ID when the selected mode changes.
        if (not prior or not re.fullmatch(r"leg_[a-f0-9]{20}", row["id"])
                or row.get("status") != "verified" or prior.status != "verified"
                or prior.leg_id != row["id"] or prior.mode != row.get("mode")
                or prior.source.kind != "tool" or prior.source.tool != "data__amap_route"
                or not prior.source.evidence_id or prior.source.evidence_id != row.get("evidence_id")):
            raise APIError(422, "ROUTE_TARGET_UNAVAILABLE", "本段标识已不属于当前行程，请刷新后重新选择。")
    return itinerary, TransportCoverage.model_validate(row), first, second, indexes[0] if indexes else None


def _number(value: Any, *, zero: bool = False) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if math.isfinite(number) and (number >= 0 if zero else number > 0) else None


def _route_leg(itinerary, requirement, first, second, index, mode, answer, messages):
    if answer.get("ok") is not True or answer.get("tool") != "data__amap_route":
        raise APIError(502, "ROUTE_UNAVAILABLE", "本段路线查询未成功，原行程已保留，请稍后重试。")
    data = answer.get("data")
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            data = None
    invalid = APIError(502, "ROUTE_EVIDENCE_INVALID", "查询结果未能证明所选方式、起终点和路线数值，原行程已保留，请稍后重试。")
    if not isinstance(data, dict) or data.get("mode") != mode or not isinstance(data.get("routes"), list) or not data["routes"]:
        raise invalid
    metadata = answer.get("meta")
    if metadata is not None and not isinstance(metadata, dict):
        raise invalid
    if not _route_geometry_matches_requested_endpoints(
        {"data": data}, (first.geo.lng, first.geo.lat), (second.geo.lng, second.geo.lat)
    ):
        raise invalid
    for field, expected in (("origin", first), ("destination", second)):
        if field in data and _route_coordinate(data[field]) != (expected.geo.lng, expected.geo.lat):
            raise invalid
    route = data["routes"][0]
    if not isinstance(route, dict):
        raise invalid
    duration, distance = _number(route.get("duration_s")), _number(route.get("distance_m"))
    fare = _number(route.get("fare_cny"), zero=True)
    if duration is None or distance is None or route.get("fare_cny") is not None and fare is None:
        raise invalid
    source = Source(kind="tool", tool="data__amap_route", evidence_id=answer.get("evidence_id"),
                    retrieved_at=(answer.get("meta") or {}).get("fetched_at") or datetime.now(UTC).isoformat(),
                    note=f"查询返回 {duration:g} 秒、{distance:g} 米")
    steps, alternatives = _route_detail_steps(first.name, second.name, mode, route, source, duration)
    if mode == "driving":
        steps[0].mode = "driving"
        steps[0].instruction = "按已查询的驾车路线出行；实时路况请出发前复查。"
    previous = itinerary.transport[index] if index is not None else None
    raw_leg = previous.model_dump(mode="json") if previous else {
        "departure_window": requirement.departure_window, "arrival_deadline": requirement.arrival_deadline,
        "window_scope": requirement.window_scope,
    }
    raw_leg.update(status="verified", leg_id=requirement.id, from_place_id=first.id, to_place_id=second.id,
                   from_name=first.name, to_name=second.name, mode=mode, day_index=requirement.day_index,
                   duration_min=math.ceil(duration / 60), distance_km=round(distance / 1000, 2), fare_cny=fare,
                   coordinate_system="GCJ-02", route_geometry=route.get("geometry"),
                   summary=f"第{requirement.day_index + 1}天已核验接驳；费用为单人单程查询结果。" if fare is not None else f"第{requirement.day_index + 1}天已核验接驳；费用待确认。",
                   recommended_mode=None, route_steps=[step.model_dump(mode="json") for step in steps],
                   alternatives=[step.model_dump(mode="json") for step in alternatives], source=source.model_dump(mode="json"))
    leg = TransportItem.model_validate(raw_leg)
    if not _amap_route_call_matches_endpoints(leg, itinerary, messages):
        raise invalid
    call = next(call for message in messages if message.get("role") == "assistant"
                for call in message.get("tool_calls") or [] if call.get("id") == source.evidence_id)
    arguments = call["function"].get("arguments")
    arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
    if arguments.get("mode") != mode or arguments.get("city") != itinerary.request_summary.destination:
        raise invalid
    if sum(_amap_evidence(leg, json.dumps({"mode": mode, "routes": [candidate]}, ensure_ascii=False))
           for candidate in data["routes"] if isinstance(candidate, dict)) != 1:
        raise invalid
    if not _amap_evidence(leg, json.dumps({"mode": mode, "routes": [route]}, ensure_ascii=False)):
        raise invalid
    if any(not _amap_evidence(step, json.dumps(data, ensure_ascii=False)) for step in [*leg.route_steps, *leg.alternatives]):
        raise invalid
    return leg


def _patch_walking(after, itinerary, messages, requirement, leg_index):
    from agent.itinerary.walking import _daily_coverage, _segment_for_leg, _SelectedLeg
    from agent.schemas import WalkingSegment

    names = {(requirement.from_name, requirement.to_name),
             (itinerary.transport[leg_index].from_name, itinerary.transport[leg_index].to_name)}
    for row in after.get("walking_coverage", []):
        if row.get("day_index") != requirement.day_index or row.get("date") != requirement.date:
            continue
        changed = False
        segments = deepcopy(row.get("segments", []))
        for index, segment in enumerate(segments):
            if (segment.get("from_name"), segment.get("to_name")) not in names:
                continue
            segments[index] = _segment_for_leg(itinerary, messages, _SelectedLeg(leg_index, requirement.day_index, False),
                                               requirement.day_index, segment["scope"], segment["from_name"], segment["to_name"]).model_dump(mode="json")
            changed = True
        if changed:
            recomputed = _daily_coverage(requirement.day_index, requirement.date, row["limit_m"],
                                        [WalkingSegment.model_validate(segment) for segment in segments]).model_dump(mode="json")
            row["segments"] = segments
            row.update({field: recomputed[field] for field in ("known_distance_m", "missing_segment_ids", "status")})


def _candidate(before, itinerary, requirement, first, second, index, mode, answer, new_messages, messages):
    leg = _route_leg(itinerary, requirement, first, second, index, mode, answer, new_messages)
    after = deepcopy(before)
    raw_leg = leg.model_dump(mode="json")
    if index is None:
        index = len(after.setdefault("transport", []))
        after["transport"].append(raw_leg)
    else:
        after["transport"][index] = {**after["transport"][index], **raw_leg}
    row = next(row for row in after["transport_coverage"] if row["id"] == requirement.id)
    row.update(status="verified", mode=mode, evidence_id=leg.source.evidence_id, reason=None, recommended_mode=None)
    updated = Itinerary.model_validate(after)
    conflicts, _ = route_schedule_check(updated, messages=messages)
    if any(conflict.get("code") == "route_distance_inconsistent" and conflict.get("path") == f"/transport/{index}/distance_km" for conflict in conflicts):
        raise APIError(502, "ROUTE_EVIDENCE_INVALID", "本段查询距离与已存起终点坐标不符，原行程已保留。")
    window = parse_time_range(leg.departure_window or "")
    deadline = parse_time_range(f"00:00-{leg.arrival_deadline}") if leg.arrival_deadline else None
    if window and deadline and window[0] + leg.duration_min > deadline[1]:
        conflicts.append({"code": "route_deadline_conflict", "path": f"/transport/{index}/arrival_deadline",
                          "leg_id": requirement.id, "day_index": requirement.day_index,
                          "message": "本次路线耗时超过原到站截止时间；路线已核验，活动与真实班次仍需另行调整。", "suggested_changes": []})
    prior_conflicts, _ = route_schedule_check(itinerary, messages=messages)
    relevant = [conflict for conflict in conflicts if conflict not in prior_conflicts
                or conflict.get("leg_id") == requirement.id or str(conflict.get("path", "")).startswith(f"/transport/{index}/")]
    target_ids = {requirement.id}
    if index < len(itinerary.transport) and itinerary.transport[index].leg_id:
        target_ids.add(itinerary.transport[index].leg_id)

    def target_warning(warning):
        if warning.get("query_leg_id") == requirement.id:
            return True
        return (warning.get("code") in {"route_duration_unverified", "gap_insufficient", "route_deadline_conflict", "route_distance_inconsistent", "internal_route_window_insufficient", "local_transfer_manual_arrangement"}
                and warning.get("day_index") in {None, requirement.day_index}
                and (warning.get("leg_id") in target_ids
                     or (warning.get("from_place_id"), warning.get("to_place_id")) == (first.id, second.id)))

    advisories = [warning for warning in after.get("advisories", []) if not target_warning(warning)]
    advisories.extend({**conflict, "query_leg_id": requirement.id} for conflict in relevant)
    if advisories != before.get("advisories", []):
        after["advisories"] = advisories
    stale_notes = {
        f"{start}→{end}：{label}路线未能核验。"
        for start, end in ((first.name, second.name), (requirement.from_name, requirement.to_name))
        for label in ("公共交通", "步行", "驾车", "骑行")
    }
    stale_notes.update(warning["message"] for warning in before.get("advisories", [])
                       if target_warning(warning) and warning.get("code") == "local_transfer_manual_arrangement"
                       and isinstance(warning.get("message"), str))
    if any(note in stale_notes for note in after.get("unconfirmed", [])):
        after["unconfirmed"] = [note for note in after["unconfirmed"] if note not in stale_notes]
    _patch_walking(after, updated, messages, requirement, index)
    from agent.itinerary.rendering import render_itinerary_answer

    after["answer"] = render_itinerary_answer(after)
    notes = ["路线查询成功，但当前安排仍有时间冲突；活动时段、日期及真实班次未自动调整。"] if relevant else []
    return after, notes, relevant


def _check_current(manager, record, owner, status, base, itinerary_path, messages_path):
    if (manager.records.get(record.run_id) is not record or record.user_id != owner or record.status != status
            or record.status in _BUSY or record.cancel_requested or record.itinerary_path != itinerary_path
            or record.messages_path != messages_path or revision(current_itinerary(record, manager=manager)) != base
            or revision(record.itinerary) != base):
        raise APIError(409, "VERSION_CHANGED", "查询期间行程、归属或运行状态已有更新，请刷新后重试。")


def _restore(path: Path, content: bytes | None):
    if content is None:
        path.unlink(missing_ok=True)
        return
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_bytes(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _persist(manager, record, after, messages, proposals, *, owner, base, service_status):
    if manager.run_service and hasattr(manager.run_service, "get"):
        row = manager.run_service.get(record.run_id)
        if not row or row.get("user_id") != owner or row.get("status") != service_status:
            raise APIError(409, "VERSION_CHANGED", "查询期间保存的运行已有更新，请刷新后重试。")
    try:
        save_itinerary(
            manager,
            record,
            after,
            messages,
            update_previous=False,
            proposals=dict(proposals),
            expected_itinerary=record.itinerary,
            atomic_writer=atomic_json,
        )
    except APIError:
        raise
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001
        raise APIError(503, "RESEARCH_PERSIST_FAILED", "路线结果保存失败，原行程已恢复；请稍后重试。") from None


async def query_route(manager, record, body, *, request=None):
    before = current_itinerary(record, manager=manager)
    base = revision(before)
    request_id = body.get("request_id")
    if not isinstance(request_id, str) or not re.fullmatch(r"[a-f0-9]{32}", request_id):
        raise APIError(400, "BAD_REQUEST_ID", "无效请求编号。")
    if not isinstance(body.get("base_revision"), str):
        raise APIError(409, "VERSION_REQUIRED", "请先刷新当前行程再查询路线。")
    mode, day_index, selected_date, leg_id = (body.get(field) for field in ("mode", "day_index", "date", "leg_id"))
    if not isinstance(mode, str) or mode not in {"transit", "walking", "driving"}:
        raise APIError(400, "BAD_ROUTE_MODE", "请选择公共交通、步行或驾车。")
    if (type(day_index) is not int or not 0 <= day_index < len(before.get("days", []))
            or not isinstance(selected_date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", selected_date)
            or not isinstance(leg_id, str) or not leg_id or len(leg_id) > 200):
        raise APIError(400, "BAD_ROUTE_TARGET", "请选择当前行程中的有效日期和路段。")
    try:
        date.fromisoformat(selected_date)
    except ValueError:
        raise APIError(400, "BAD_ROUTE_TARGET", "请选择有效日期。") from None
    if before["days"][day_index].get("date") != selected_date:
        raise APIError(400, "BAD_ROUTE_TARGET", "所选日期与行程当天不匹配。")
    target = {"leg_id": leg_id, "day_index": day_index, "date": selected_date, "mode": mode}
    folder = manager.trace_dir / "revisions" / record.run_id
    path = folder / f"{request_id}.json"
    if path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if (cached.get("action") == "route" and cached.get("target") == target
                and cached.get("base_revision") == body["base_revision"] and revision(cached["after"]) == base):
            return public_response({"run_id": record.run_id, "itinerary": before, "revision": base, "applied": True,
                                    "notes": cached.get("notes", []), "conflicts": cached.get("conflicts", [])})
        raise APIError(409, "VERSION_CHANGED", "重复请求与当前行程不匹配，请刷新后重试。")
    if body["base_revision"] != base:
        raise APIError(409, "VERSION_CHANGED", "行程已有更新，请刷新后重试路线查询。")
    itinerary, requirement, first, second, index = _target(before, target)
    owner, status = record.user_id, record.status
    itinerary_path, messages_path = record.itinerary_path, record.messages_path
    service_status = None
    if manager.run_service and hasattr(manager.run_service, "db"):
        service_row = manager.run_service.get(record.run_id, user_id=owner)
        if (not service_row or revision((service_row.get("result") or {}).get("itinerary")) != base):
            raise APIError(409, "VERSION_CHANGED", "保存的行程已有更新，请刷新后重试。")
        service_status = service_row["status"]
    pending = getattr(manager, "route_queries", None)
    if pending is None:
        pending = manager.route_queries = {}
    key = (record.run_id, owner, base, leg_id, day_index, selected_date, mode)
    entry = pending.get(key)
    waiter_token = object()
    if entry is None:
        entry = {"requests": {request_id}, "waiters": {waiter_token: request}}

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
                _check_current(manager, record, owner, status, base, itinerary_path, messages_path)
                if await _all_waiters_disconnected(list(entry["waiters"].values())):
                    raise APIError(409, "RESEARCH_CANCELLED", "路线查询已取消，原行程已保留。")
                stored = json.loads(messages_path.read_text(encoding="utf-8")) if messages_path and messages_path.is_file() else []
                messages = stored if isinstance(stored, list) else stored.get("messages", [])
                new_messages: list[dict[str, Any]] = []
                try:
                    borrow = getattr(manager, "borrow_registry", None)
                    ctx = borrow() if callable(borrow) else nullcontext(await manager._ensure_registry())
                    async with ctx as registry:
                        execute = EvidenceExecutor(registry, new_messages, limit=1)
                        async with asyncio.timeout(45):
                            answer = await execute("data__amap_route", {"origin": f"{first.geo.lng},{first.geo.lat}",
                                                   "destination": f"{second.geo.lng},{second.geo.lat}",
                                                   "mode": mode, "city": itinerary.request_summary.destination})
                except (APIError, TimeoutError, asyncio.CancelledError):
                    raise
                except Exception:  # noqa: BLE001 - normalize service setup failures without exposing provider details
                    raise APIError(502, "ROUTE_UNAVAILABLE", "路线服务暂不可用，原行程已保留，请稍后重试。") from None
                after, notes, conflicts = _candidate(before, itinerary, requirement, first, second, index, mode,
                                                     answer, new_messages, messages + new_messages)
                if await _all_waiters_disconnected(list(entry["waiters"].values())):
                    raise APIError(409, "RESEARCH_CANCELLED", "路线查询已取消，原行程已保留。")
                _check_current(manager, record, owner, status, base, itinerary_path, messages_path)
                message_payload = messages + new_messages if isinstance(stored, list) else {**stored, "messages": messages + new_messages}
                proposal = {"action": "route", "target": target, "base_revision": base, "created_at": datetime.now(UTC).isoformat(),
                            "before": before, "after": after, "notes": notes, "conflicts": conflicts,
                            "changes": [{"category": "市内接驳", "leg_id": leg_id}], "categories": ["route"],
                            "before_messages": stored, "messages": message_payload}
                proposals = [(folder / f"{identifier}.json", {**proposal, "id": identifier}) for identifier in list(entry["requests"])]
                _persist(manager, record, after, message_payload, proposals, owner=owner, base=base, service_status=service_status)
                return {"run_id": record.run_id, "itinerary": after, "revision": revision(after), "applied": True, "notes": notes, "conflicts": conflicts}

        task = entry["task"] = asyncio.create_task(lookup())
        pending[key] = entry

        def finished(completed):
            if pending.get(key) is entry:
                pending.pop(key, None)
            if not completed.cancelled():
                completed.exception()

        task.add_done_callback(finished)
    else:
        entry["requests"].add(request_id)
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
