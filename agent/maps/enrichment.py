"""Bounded, deterministic completion of map evidence after itinerary generation."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from agent.integrations.evidence import restore_envelope
from agent.itinerary.budget_provenance import invalidate_inactive_route_costs
from agent.itinerary.city_catalog import (  # noqa: F401 - preserve module re-export
    default_lodging_poi_candidates,
)
from agent.itinerary.constraints import (  # noqa: F401 - preserve module re-export
    _latest_lodging_intent,
    requested_walking_limit_m,
)
from agent.itinerary.evidence import (
    _TRANSIT_ROUTE_INSTRUCTION,
    _amap_evidence,
    _amap_route_data,
    _tool_context,
    _walking_route_instruction,
)
from agent.itinerary.rail_preparation import explicit_one_way_requested
from agent.itinerary.routes import discard_inactive_map_routes
from agent.itinerary.schedule import (
    bind_transport_place_ids,
    required_transport,
    stable_leg_id,
)
from agent.itinerary.validation import time_range
from agent.maps.navigation import gcj02_to_wgs84, is_overseas_place
from agent.maps.overseas import estimate_overseas_route
from agent.maps.places import (
    _GEOCODE_REJECTION_REASONS,
    _attach_map_places_with_evidence,
    _landmark_district,
    _strict_landmark_names,
    activity_lodging_endpoint,
    activity_meal_kind,
    activity_place_identities,
    activity_places,
    attach_map_places,
    explicit_requested_activity_places,
    geocode_evidence,
    intercity_city_key,
    normalize_place,
    place_alias_matches,
    place_matches,
    place_name_matches,
    queryable_place,
    resolve_unique_place_endpoint,
)
from agent.planning.intent import CITY_RE, itinerary_cities
from agent.planning.messages import is_user_request
from agent.schemas import (
    DayItem,
    Geo,
    Itinerary,
    MapPlace,
    Source,
    TransportCoverage,
    TransportItem,
    TransportStep,
)

Execute = Callable[[list[dict[str, Any]]], Awaitable[list[dict[str, Any]]]]


def _successful_geocode_queries(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reuse exact raw responses; POI acceptance still belongs to geocode_evidence."""
    calls: dict[str, list[dict[str, Any]]] = {}
    results: dict[str, list[dict[str, Any]]] = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            call_id = call.get("id")
            if isinstance(call_id, str):
                calls.setdefault(call_id, []).append(call.get("function") or {})
        call_id = message.get("tool_call_id")
        if message.get("role") == "tool" and isinstance(call_id, str):
            results.setdefault(call_id, []).append(message)
    successful = []
    for call_id, functions in calls.items():
        matching = results.get(call_id, [])
        if len(functions) != 1 or len(matching) != 1 or functions[0].get("name") != "data__amap_geocode":
            continue
        try:
            args = functions[0].get("arguments")
            args = json.loads(args) if isinstance(args, str) else args
            envelope = json.loads(matching[0].get("content") or "{}")
            data = envelope.get("data") if isinstance(envelope, dict) else None
            data = json.loads(data) if isinstance(data, str) else data
        except (TypeError, ValueError):
            continue
        if (isinstance(args, dict) and isinstance(envelope, dict)
                and envelope.get("ok") is True and envelope.get("tool") == "data__amap_geocode"
                and isinstance(data, (dict, list))):
            successful.append(args)
    return successful


def _resolve_transport_endpoint(
    name: str, places: Iterable[MapPlace]
) -> MapPlace | None:
    return resolve_unique_place_endpoint(name, places)


def _refresh_bound_transport_coverage(
    itinerary: Itinerary, messages: list[dict[str, Any]] | None = None
) -> None:
    def bound_pair(row: TransportCoverage) -> tuple[int, str, str, str] | None:
        if row.kind == "intercity":
            return None
        first = _resolve_transport_endpoint(row.from_name, itinerary.map_places)
        second = _resolve_transport_endpoint(row.to_name, itinerary.map_places)
        if first and second:
            return row.day_index, row.kind, first.id, second.id
        return None

    # Keep existing labels and their windows only for the same bound visit edge.
    previous = {
        key: row for row in itinerary.transport_coverage
        if (key := bound_pair(row)) is not None
    }
    one_way = explicit_one_way_requested(messages or [], itinerary)
    itinerary.transport_coverage = [
        previous.get(bound_pair(row), row) if row.reason is None else row
        for row in required_transport(itinerary, one_way=one_way)
    ]


def _remove_superseded_unverified_routes(itinerary: Itinerary) -> None:
    """Drop stale demoted placeholders once an exact route for the same edge exists."""
    verified = [
        leg for leg in itinerary.transport
        if leg.source.kind == "tool" and leg.source.tool == "data__amap_route"
        and leg.source.evidence_id
    ]
    if not verified:
        return
    kept = []
    for leg in itinerary.transport:
        note = leg.source.note or ""
        stale = (
            leg.source.kind == "knowledge"
            and note.startswith("路线查询端点与此交通段不匹配")
            and not leg.source.evidence_id
            and not re.search(r"已预订|已支付|不可退|固定|锁定", leg.summary)
        )
        if stale and any(
            leg.from_name == fresh.from_name
            and leg.to_name == fresh.to_name
            and leg.day_index in {None, fresh.day_index}
            for fresh in verified
        ):
            continue
        kept.append(leg)
    itinerary.transport = kept


def _route_detail_steps(
    from_name: str,
    to_name: str,
    mode: str,
    route: dict[str, Any],
    source: Source,
    duration: float | None,
) -> tuple[list[TransportStep], list[TransportStep]]:
    """Project only the line segments present in one saved route result."""
    step_source = Source(
        kind="tool", tool="data__amap_route", evidence_id=source.evidence_id,
        retrieved_at=source.retrieved_at,
    )
    steps: list[TransportStep] = []
    alternatives: list[TransportStep] = []
    if mode != "walking":
        for segment in route.get("segments") or []:
            if not isinstance(segment, dict):
                continue
            buslines = segment.get("buslines") or (
                (segment.get("bus") or {}).get("buslines") if isinstance(segment.get("bus"), dict) else []
            ) or []
            for index, line in enumerate(buslines):
                if not isinstance(line, dict):
                    continue
                route_name = line.get("name") or "公共交通"
                step = TransportStep(
                    mode="transit",
                    from_name=line.get("departure_stop") or from_name,
                    to_name=line.get("arrival_stop") or to_name,
                    route_name=line.get("name"),
                    instruction=f"乘坐{route_name}；具体运营状态请出行前复查。",
                    source=step_source.model_copy(deep=True),
                )
                if index == 0:
                    steps.append(step)
                else:
                    step.instruction = (
                        f"乘坐{route_name}；与本分段主方案互为备选，二选一乘坐，"
                        "不要与主方案连续乘坐；具体运营状态请出行前复查。"
                    )
                    alternatives.append(step)
    if not steps:
        from agent.itinerary.evidence import _DRIVING_ROUTE_INSTRUCTION

        resolved_mode = (
            "walking" if mode == "walking" else "driving" if mode == "driving" else "transit"
        )
        steps = [TransportStep(
            mode=resolved_mode,
            from_name=from_name,
            to_name=to_name,
            duration_min=math.ceil(duration / 60) if duration else None,
            walk_min=math.ceil(duration / 60) if duration and mode == "walking" else None,
            instruction=(
                _walking_route_instruction(route)
                if mode == "walking"
                else _DRIVING_ROUTE_INSTRUCTION
                if mode == "driving"
                else _TRANSIT_ROUTE_INSTRUCTION
            ),
            source=source.model_copy(deep=True),
        )]
    elif mode == "walking":
        steps = [TransportStep(
            mode="walking", from_name=from_name, to_name=to_name,
            duration_min=math.ceil(duration / 60) if duration else None,
            walk_min=math.ceil(duration / 60) if duration else None,
            instruction=_walking_route_instruction(route),
            source=source.model_copy(deep=True),
        )]
    return steps, alternatives


def _extract_amap_route_envelope(
    message: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    try:
        envelope = json.loads(message.get("content") or "{}")
    except (TypeError, ValueError):
        return None
    if (
        not isinstance(envelope, dict)
        or envelope.get("ok") is not True
        or envelope.get("tool") != "data__amap_route"
    ):
        return None
    data = envelope.get("data")
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            data = None
    if not (isinstance(data, dict) and isinstance(data.get("routes"), list)):
        evidence, _ = _tool_context([message])
        for original in evidence.get("data__amap_route", []):
            candidate = _amap_route_data(original)
            if isinstance(candidate, dict) and isinstance(candidate.get("routes"), list):
                data = candidate
                break
    if not isinstance(data, dict) or not isinstance(data.get("routes"), list):
        return None
    return envelope, data


async def _restore_route_batch_message(message: dict[str, Any]) -> dict[str, Any]:
    try:
        envelope = json.loads(message.get("content") or "{}")
    except (TypeError, ValueError):
        return message
    if (
        not isinstance(envelope, dict)
        or envelope.get("ok") is not True
        or envelope.get("tool") != "data__amap_route"
    ):
        return message
    extracted = _extract_amap_route_envelope(message)
    if extracted is not None:
        env_copy = dict(extracted[0])
        env_copy["data"] = extracted[1]
        return {**message, "content": json.dumps(env_copy, ensure_ascii=False)}
    meta = envelope.get("meta") or {}
    if isinstance(meta, dict) and (meta.get("raw_ref") or meta.get("ref")):
        restored = await restore_envelope(dict(envelope))
        if (
            isinstance(restored, dict)
            and restored.get("ok") is True
            and isinstance(restored.get("data"), dict)
            and isinstance(restored["data"].get("routes"), list)
        ):
            return {**message, "content": json.dumps(restored, ensure_ascii=False)}
    return message


def _uses_overseas_route_estimate(
    itinerary: Itinerary,
    first: MapPlace,
    second: MapPlace,
    route_city: str,
) -> bool:
    if first.coordinate_system == "WGS84" or second.coordinate_system == "WGS84":
        return True
    probe_raw = {"destination": route_city or itinerary.request_summary.destination}
    return is_overseas_place(probe_raw, first.model_dump(mode="json")) or is_overseas_place(
        probe_raw, second.model_dump(mode="json")
    )


def _restore_demoted_route_legs(itinerary: Itinerary, messages: list[dict[str, Any]]) -> None:
    """Restore a demoted route only from one exact endpoint and route result."""
    existing = [
        fresh for fresh in itinerary.transport
        if fresh.source.kind == "tool" and fresh.source.tool == "data__amap_route"
        and fresh.source.evidence_id
    ]
    valid_pairs = {
        (row.day_index, row.from_name, row.to_name)
        for row in itinerary.transport_coverage
    }
    for leg in list(itinerary.transport):
        demoted = (
            leg.source.kind == "knowledge"
            and (leg.source.note or "").startswith("路线查询端点与此交通段不匹配")
            and not leg.source.evidence_id
            and leg.mode in {"transit", "walking", "driving"}
        )
        # 地图补证成功后，coverage 台账可能已 verified，但正文交通段仍停留在
        # pending 占位（"费用待确认"）。同样允许从唯一匹配的路线证据恢复。
        pending_placeholder = (
            leg.status == "pending"
            and leg.source.kind != "tool"
            and not leg.source.evidence_id
            and leg.mode in {"transit", "walking", "driving"}
        )
        if not (demoted or pending_placeholder):
            continue
        if any(
            leg.from_name == fresh.from_name and leg.to_name == fresh.to_name
            and leg.day_index in {None, fresh.day_index}
            for fresh in existing
        ):
            itinerary.transport.remove(leg)
            continue
        matches: list[tuple[str, dict[str, Any], dict[str, Any], Source]] = []
        for message in messages:
            if message.get("role") != "tool" or not isinstance(message.get("tool_call_id"), str):
                continue
            extracted = _extract_amap_route_envelope(message)
            if extracted is None:
                continue
            envelope, data = extracted
            evidence_id = message["tool_call_id"]
            candidate = leg.model_copy(deep=True)
            candidate.source = Source(
                kind="tool", tool="data__amap_route", evidence_id=evidence_id,
                retrieved_at=(envelope.get("meta") or {}).get("fetched_at"),
            )
            from agent.itinerary.routes import _amap_route_call_matches_endpoints

            if not _amap_route_call_matches_endpoints(candidate, itinerary, messages):
                continue
            if data.get("mode") != leg.mode:
                continue
            for route_index, route in enumerate(data.get("routes") or []):
                if not isinstance(route, dict):
                    continue
                duration = _number(route.get("duration_s"))
                distance = _number(route.get("distance_m"))
                fare = _number(route.get("fare_cny"))
                if duration is None or distance is None:
                    continue
                candidate.duration_min = math.ceil(duration / 60)
                candidate.distance_km = round(distance / 1000, 2)
                candidate.fare_cny = fare
                candidate.source.note = f"查询返回 {duration:g} 秒、{distance:g} 米"
                isolated = json.dumps(
                    {"mode": data["mode"], "routes": [route]}, ensure_ascii=False
                )
                if _amap_evidence(candidate, isolated):
                    matches.append((evidence_id, route, data, candidate.source))
        if len(matches) != 1:
            if demoted and not any(
                (leg.day_index, leg.from_name, leg.to_name) == pair
                or leg.day_index is None and (leg.from_name, leg.to_name) == pair[1:]
                for pair in valid_pairs
            ):
                itinerary.transport.remove(leg)
            continue
        evidence_id, route, data, source = matches[0]
        duration = _number(route.get("duration_s"))
        distance = _number(route.get("distance_m"))
        leg.source = source
        leg.duration_min = math.ceil(duration / 60) if duration else None
        leg.distance_km = round(distance / 1000, 2) if distance else None
        leg.fare_cny = _number(route.get("fare_cny"))
        leg.route_geometry = route.get("geometry")
        leg.route_steps = [TransportStep(
            mode=(
                "walking"
                if data["mode"] == "walking"
                else "driving"
                if data["mode"] == "driving"
                else "transit"
            ),
            from_name=leg.from_name, to_name=leg.to_name,
            duration_min=math.ceil(duration / 60) if duration else None,
            walk_min=math.ceil(duration / 60) if duration and data["mode"] == "walking" else None,
            instruction=(
                _walking_route_instruction(route)
                if data["mode"] == "walking"
                else "按已查询的驾车路线行驶，注意景区停车位与出发前实时路况。"
                if data["mode"] == "driving"
                else _TRANSIT_ROUTE_INSTRUCTION
            ),
            source=source.model_copy(deep=True),
        )]
        leg.alternatives = [TransportStep(
            mode="taxi", from_name=leg.from_name, to_name=leg.to_name,
            instruction="携带行李或线路停运时，可重新查询驾车或打车方案；费用与耗时未核验。",
            source=Source(kind="inference"),
        )]
        leg.status = "verified"
        if pending_placeholder:
            minutes = math.ceil(duration / 60) if duration else None
            km = round(distance / 1000, 2) if distance else None
            mode_label = (
                "步行"
                if data["mode"] == "walking"
                else "驾车"
                if data["mode"] == "driving"
                else "公共交通"
            )
            detail = "、".join(part for part in (
                f"约{minutes}分钟" if minutes else "",
                f"{km}公里" if km else "",
            ) if part)
            leg.summary = f"{leg.from_name}→{leg.to_name}：已核验{mode_label}路线" + (f"（{detail}）。" if detail else "。")


def _map_query_names(
    itinerary: Itinerary, messages: list[dict[str, Any]],
) -> tuple[list[str], dict[str, str]]:
    request_text = "\n".join(
        str(message.get("content") or "")
        for message in messages
        if is_user_request(message)
    )
    from agent.planning.requests import requested_places

    requested_names = requested_places(request_text)
    verified_names = [place["name"] for place in geocode_evidence(messages)]

    def item_places(item):
        names = [name for name, _ in activity_place_identities(
            item.title, item.kind, requested_names, verified_names
        )]
        if not names and (lodging := activity_lodging_endpoint(item.title)):
            return [lodging]
        prefix = item.title.split("（", 1)[0].split("(", 1)[0].strip()
        requested_parents = []
        place_suffixes = ("风景名胜区", "历史街区", "景区", "公园", "古镇", "街区")
        for name in explicit_requested_activity_places(
            prefix, item.kind, requested_names
        ):
            requested = name if place_matches(request_text, name) else None
            if not requested:
                requested = next(
                    (
                        name[: -len(suffix)]
                        for suffix in place_suffixes
                        if name.endswith(suffix)
                        and place_matches(request_text, name[: -len(suffix)])
                    ),
                    None,
                )
            if requested:
                requested_parents.append(requested)
                if name in names:
                    names.remove(name)
        return list(dict.fromkeys([*requested_parents, *names]))

    hubs = list(
        dict.fromkeys(
            name
            for leg in itinerary.transport_coverage
            if leg.kind in {"arrival", "departure"}
            for name in (leg.from_name, leg.to_name)
            if queryable_place(name)
        )
    )
    activity_names = list(
        dict.fromkeys(
            name
            for day in itinerary.days
            for item in day.items
            for name in item_places(item)
        )
    )
    # 用户点名的地点无条件进入队列：模型常把它们写进复合标题
    # （「西湖断桥残雪」「浙江省博物馆孤山馆」），只靠标题解析会让"西湖"
    # 根本排不上号，最后变成待定位。已被活动名覆盖的（"苏州拙政园" vs
    # "拙政园"）不重复查询，免得白烧预算。
    uncovered_requested = [
        name
        for name in requested_names
        if not any(place_matches(name, known) or place_matches(known, name) for known in activity_names)
    ]
    names = list(dict.fromkeys([*uncovered_requested, *activity_names, *hubs]))
    # 活动名本身常常不是有效 POI（「西湖湖滨」「孤山文化」），地理编码会落空，
    # 连带用户点名的"西湖""孤山"一起判成待定位。只要点名地点是这些名称的
    # 组成部分，就把它单独排进队列再查一次。
    derived_requested = [
        wanted
        for wanted in requested_names
        if wanted not in names
        # 单向匹配：只有"活动名覆盖点名地点"（西湖湖滨 → 西湖）才补查，
        # 反过来的"苏州拙政园 vs 拙政园"不重复入队。
        and any(place_name_matches(wanted, known) for known in names)
    ]
    if derived_requested:
        names = list(dict.fromkeys([*names, *derived_requested]))
    lookup_names = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") != "data__amap_geocode":
                continue
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    continue
            if not isinstance(arguments, dict):
                continue
            address = arguments.get("address", "")
            if not isinstance(address, str):
                continue
            if len(address) > 4 and any(
                word in address for word in ("博物馆", "公园", "景区")
            ):
                for name in names:
                    if place_matches(name, address):
                        lookup_names.setdefault(name, address)
    return names, lookup_names


def _norm_route_coord(raw: Any) -> str:
    text = str(raw or "").strip()
    if "," not in text:
        return text
    try:
        lng_s, lat_s = text.split(",", 1)
        return f"{float(lng_s):.6f},{float(lat_s):.6f}"
    except ValueError:
        return text


def _build_cached_route_messages(
    messages: list[dict[str, Any]],
) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    """Index already-verified ``data__amap_route`` tool responses for local segment reuse."""
    call_args_by_id: dict[str, dict[str, Any]] = {}
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        for call in msg.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            fn = call.get("function") or {}
            if fn.get("name") != "data__amap_route":
                continue
            cid = call.get("id")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except ValueError:
                    raw_args = None
            if isinstance(cid, str) and isinstance(raw_args, dict):
                call_args_by_id[cid] = raw_args
    if not call_args_by_id:
        return {}
    cached: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        cid = msg.get("tool_call_id")
        if not isinstance(cid, str) or cid not in call_args_by_id:
            continue
        c_args = call_args_by_id[cid]
        c_mode = str(c_args.get("mode") or "")
        if c_mode not in {"walking", "transit", "driving"}:
            continue
        extracted = _extract_amap_route_envelope(msg)
        if extracted is None:
            continue
        _envelope, data = extracted
        if data.get("mode") != c_mode or not (data.get("routes") or []):
            continue
        key = (
            _norm_route_coord(c_args.get("origin")),
            _norm_route_coord(c_args.get("destination")),
            c_mode,
            str(c_args.get("city") or "").strip().removesuffix("市"),
        )
        cached.setdefault(key, msg)
    return cached


async def complete_map_evidence(
    raw: dict[str, Any],
    messages: list[dict[str, Any]],
    execute: Execute,
    *,
    timeout_s: float = 30,
    max_calls: int = 40,
    diagnostics_callback: Callable[[dict[str, int | bool]], None] | None = None,
    on_places: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    itinerary = Itinerary.model_validate({key: value for key, value in raw.items() if key != "place_coverage"})
    destination = itinerary.request_summary.destination
    requested_city = CITY_RE.search(destination)
    if requested_city:
        destination = requested_city.group()
        itinerary.request_summary.destination = destination
    day_cities, allowed_cities = itinerary_cities(itinerary, messages)
    request_texts = [
        str(message.get("content") or "")
        for message in messages
        if is_user_request(message) and isinstance(message.get("content"), str)
    ]
    request_text = "\n".join(request_texts)
    # Unbooked hotels must never become hardcoded route/stay anchors.
    default_lodging_by_day: dict[int, tuple[tuple[str, ...], str]] = {}
    allowed_city_keys = {
        normalize_place(m.group() if (m := CITY_RE.search(c)) else c).removesuffix("市")
        for c in allowed_cities if c
    } or {normalize_place(destination).removesuffix("市")}

    def _city_key_for(value: str) -> str:
        m = CITY_RE.search(value)
        return normalize_place(m.group() if m else value).removesuffix("市")

    def city_for_name(place_name: str) -> str:
        for cand_hotels, d_city in default_lodging_by_day.values():
            if place_name in cand_hotels:
                return d_city
        for city in allowed_cities:
            city_base = city.strip().removesuffix("市")
            if city_base and city_base in place_name:
                return city
        for d_idx, day in enumerate(itinerary.days):
            city = day_cities[d_idx] if d_idx < len(day_cities) and day_cities[d_idx] else destination
            for item in day.items:
                if any(
                    place_matches(place_name, act_place) or place_matches(act_place, place_name)
                    for act_place in activity_places(item.title, item.kind)
                ):
                    return city
                if (lodging := activity_lodging_endpoint(item.title)) and (
                    place_matches(place_name, lodging) or place_matches(lodging, place_name)
                ):
                    return city
        from agent.itinerary.schedule import prior_lodging_rail_departure_edges

        cross_day_departures = prior_lodging_rail_departure_edges(itinerary)
        for req in itinerary.transport_coverage:
            if (
                req.kind in {"arrival", "departure"}
                and place_name in {req.from_name, req.to_name}
                and 0 <= req.day_index < len(day_cities)
                and day_cities[req.day_index]
            ):
                if (
                    req.kind == "departure"
                    and place_name == req.to_name
                    and req.day_index > 0
                    and any(
                        d_idx == req.day_index
                        and prior_place.name == req.from_name
                        and station_name == req.to_name
                        for d_idx, prior_place, station_name in cross_day_departures
                    )
                    and day_cities[req.day_index - 1]
                ):
                    return day_cities[req.day_index - 1]
                return day_cities[req.day_index]
        return destination
    from agent.itinerary.pipeline import _prepare_rail_facts

    _prepare_rail_facts(itinerary, messages)
    itinerary.unconfirmed = [note for note in itinerary.unconfirmed if not note.startswith(("地图待定位：", "地图补全达到时间上限", "交通尚有未核验路段"))]
    deadline = time.monotonic() + timeout_s
    calls_used = 0
    abroad_quota_cities: set[str] = set()
    geocode_call_ids: set[str] = set()
    route_call_ids: set[str] = set()
    geocode_deferred_ids: set[str] = set()
    route_deferred_ids: set[str] = set()
    last_preview: dict[str, Any] | None = None

    def publish_places() -> None:
        nonlocal last_preview
        if on_places is None:
            return
        preview_itinerary = itinerary.model_copy(deep=True)
        attach_map_places(preview_itinerary, messages)
        preview = {
            "request_summary": {"destination": destination},
            "map_places": [
                place.model_dump(mode="json", include={"id", "name", "geo", "coordinate_system", "day_indexes"})
                for place in preview_itinerary.map_places[:50]
            ],
        }
        if preview != last_preview:
            last_preview = preview
            on_places(preview)
    one_way = explicit_one_way_requested(messages, itinerary)
    itinerary.transport_coverage = required_transport(itinerary, one_way=one_way)

    async def collect(
        name: str,
        arguments: list[dict[str, Any]],
        *,
        retry_timeouts: bool = False,
    ) -> list[dict[str, Any]]:
        nonlocal calls_used
        if name == "data__amap_geocode":
            successful = _successful_geocode_queries(messages)
            arguments = [args for args in arguments if args not in successful]
        if not arguments:
            return []
        calls = [
            {
                "id": "map_" + uuid.uuid4().hex[:12],
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
            for args in arguments
        ]
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        completed: dict[str, dict[str, Any]] = {}

        async def one(call: dict[str, Any]) -> None:
            nonlocal calls_used
            if calls_used >= max_calls or time.monotonic() >= deadline:
                deferred_ids = (
                    geocode_deferred_ids
                    if name == "data__amap_geocode"
                    else route_deferred_ids
                )
                deferred_ids.add(call["id"])
                return
            calls_used += 1
            call_ids = (
                geocode_call_ids
                if name == "data__amap_geocode"
                else route_call_ids
            )
            call_ids.add(call["id"])
            for result in await execute([call]):
                completed[result["tool_call_id"]] = result
                messages.append(result)
                try:
                    env = json.loads(result.get("content") or "{}")
                    if (
                        isinstance(env, dict)
                        and not env.get("ok")
                        and (env.get("meta") or {}).get("error_detail") == "AMAP_ABROAD_QUOTA_EXCEEDED"
                    ):
                        raw_args = json.loads(call["function"]["arguments"])
                        abroad_quota_cities.add(_city_key_for(str(raw_args.get("city") or destination)))
                except (TypeError, ValueError, KeyError):
                    pass

        try:
            async with asyncio.timeout(max(0.01, deadline - time.monotonic())):
                await asyncio.gather(*(one(call) for call in calls))
        except TimeoutError:
            note = "地图补全达到时间上限；已取得的地点和路线已保留，其余待核验。"
            if note not in itinerary.unconfirmed:
                itinerary.unconfirmed.append(note)
        for call in calls:
            if call["id"] not in completed:
                result = {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(
                        {
                            "ok": False,
                            "tool": name,
                            "error": {"code": "MAP_QUERY_DEFERRED" if calls_used >= max_calls else "MAP_FETCH_TIMEOUT"},
                        }
                    ),
                }
                completed[call["id"]] = result
                messages.append(result)
        results = [completed[call["id"]] for call in calls]
        if name == "data__amap_geocode":
            publish_places()
        if retry_timeouts:
            retry_indexes = []
            retry_arguments = []
            for index, (args, message) in enumerate(
                zip(arguments, results, strict=True)
            ):
                try:
                    envelope = json.loads(message.get("content") or "{}")
                except (TypeError, ValueError):
                    continue
                if (
                    not envelope.get("ok")
                    and (envelope.get("error") or {}).get("code") == "TOOL_TIMEOUT"
                ):
                    retry_indexes.append(index)
                    retry_arguments.append(args)
            if retry_arguments:
                retried = await collect(name, retry_arguments)
                for index, message in zip(retry_indexes, retried, strict=True):
                    results[index] = message
        return results

    lodging_only_names = {
        lodging
        for day in itinerary.days
        for item in day.items
        if (lodging := activity_lodging_endpoint(item.title))
        and not activity_places(item.title, item.kind)
    }
    for cand_hotels, _d_city in default_lodging_by_day.values():
        lodging_only_names.update(cand_hotels)

    def _drop_unlocated_lodging_items(*, only_unrequested: bool) -> bool:
        removed = False
        dropped_lodgings: list[str] = []
        for day in itinerary.days:
            kept_items = []
            for item in day.items:
                lodging = activity_lodging_endpoint(item.title)
                if (
                    item.kind.casefold() in {"stay", "hotel", "lodging"}
                    and not item.place_ids
                    and lodging
                    and activity_meal_kind(item.title)
                    and (not only_unrequested or lodging not in request_text)
                ):
                    removed = True
                    dropped_lodgings.append(lodging)
                    continue
                kept_items.append(item)
            if len(kept_items) != len(day.items):
                day.items = kept_items
        if dropped_lodgings and itinerary.unconfirmed:
            itinerary.unconfirmed = [
                note
                for note in itinerary.unconfirmed
                if not any(lodging in note for lodging in dropped_lodgings)
            ]
        return removed

    names, lookup_names = _map_query_names(itinerary, messages)
    for cand_hotels, _d_city in default_lodging_by_day.values():
        if cand_hotels and cand_hotels[0] not in names:
            names.append(cand_hotels[0])
    existing = geocode_evidence(messages)
    missing = [
        name
        for name in names
        if queryable_place(name) and not any(
            (
                place_matches(name, p["target"])
                or place_matches(name, p["query"])
                or place_matches(name, p["name"])
            )
            and (
                not p["city"]
                or _city_key_for(p["city"]) == _city_key_for(city_for_name(name))
            )
            for p in existing
        )
    ]
    def _initial_geocode_address(place_name: str) -> str:
        addr = lookup_names.get(place_name, place_name)
        place_city = city_for_name(place_name)
        city_key = _city_key_for(place_city)
        if city_key in {"香港", "澳门"} and not normalize_place(addr).startswith(city_key):
            return f"{place_city} {addr}"
        return addr

    try:
        publish_places()
        for start in range(0, len(missing), 3):
            batch_args = [
                {"address": _initial_geocode_address(name), "city": city_for_name(name)}
                for name in missing[start : start + 3]
                if _city_key_for(city_for_name(name)) not in abroad_quota_cities
            ]
            if not batch_args:
                continue
            await collect("data__amap_geocode", batch_args, retry_timeouts=True)
        attach_map_places(itinerary, messages)
        if default_lodging_by_day:
            def _matches_lodging_evidence(
                hotel_name: str, d_city: str, evidence_rows: list[dict[str, Any]]
            ) -> bool:
                return any(
                    (
                        place_matches(hotel_name, p["target"])
                        or place_matches(hotel_name, p["query"])
                        or place_matches(hotel_name, p["name"])
                    )
                    and (not p["city"] or _city_key_for(p["city"]) == _city_key_for(d_city))
                    for p in evidence_rows
                )

            current_evidence = geocode_evidence(messages)
            injected_stay = False
            for d_idx, (cand_hotels, d_city) in default_lodging_by_day.items():
                if any(
                    it.kind.casefold() in {"stay", "hotel", "lodging"}
                    for it in itinerary.days[d_idx].items
                ):
                    continue
                chosen_hotel: str | None = None
                if cand_hotels and _matches_lodging_evidence(
                    cand_hotels[0], d_city, current_evidence
                ):
                    chosen_hotel = cand_hotels[0]
                else:
                    for backup_hotel in cand_hotels[1:]:
                        if _matches_lodging_evidence(backup_hotel, d_city, current_evidence):
                            chosen_hotel = backup_hotel
                            break
                        await collect(
                            "data__amap_geocode",
                            [{"address": backup_hotel, "city": d_city}],
                            retry_timeouts=True,
                        )
                        current_evidence = geocode_evidence(messages)
                        if _matches_lodging_evidence(backup_hotel, d_city, current_evidence):
                            chosen_hotel = backup_hotel
                            break
                if chosen_hotel is not None:
                    day_items = itinerary.days[d_idx].items
                    last_end = 17 * 60 + 30
                    if day_items and (slot := time_range(day_items[-1].time_slot)) is not None:
                        last_end = slot[1]
                    stay_start = max(last_end + 45, 17 * 60 + 30)
                    stay_end = min(21 * 60 + 30, stay_start + 60)
                    if stay_start < stay_end <= 22 * 60:
                        day_items.append(
                            DayItem(
                                time_slot=f"{stay_start // 60:02d}:{stay_start % 60:02d}-{stay_end // 60:02d}:{stay_end % 60:02d}",
                                title=f"晚餐与返回{chosen_hotel}",
                                kind="stay",
                                duration_min=stay_end - stay_start,
                                tips="参考住宿锚点（尚未预订，仅用于测算夜间返回与次日接驳距离；实际酒店与房价以预订平台为准）。",
                                source=Source(kind="inference", confidence=0.7),
                            )
                        )
                        injected_stay = True
            if injected_stay:
                attach_map_places(itinerary, messages)
                itinerary.transport_coverage = required_transport(
                    itinerary, one_way=explicit_one_way_requested(messages, itinerary)
                )
                post_stay_evidence = geocode_evidence(messages)
                new_hubs = list(
                    dict.fromkeys(
                        ep
                        for req in itinerary.transport_coverage
                        if req.kind in {"arrival", "departure"}
                        for ep in (req.from_name, req.to_name)
                        if queryable_place(ep)
                        and _city_key_for(city_for_name(ep)) in allowed_city_keys
                        and not any(
                            (
                                place_matches(ep, p["target"])
                                or place_matches(ep, p["query"])
                                or place_matches(ep, p["name"])
                            )
                            and (
                                not p["city"]
                                or _city_key_for(p["city"]) == _city_key_for(city_for_name(ep))
                            )
                            for p in post_stay_evidence
                        )
                    )
                )
                for start in range(0, len(new_hubs), 3):
                    await collect(
                        "data__amap_geocode",
                        [
                            {"address": ep, "city": city_for_name(ep)}
                            for ep in new_hubs[start : start + 3]
                        ],
                        retry_timeouts=True,
                    )
                if new_hubs:
                    attach_map_places(itinerary, messages)
        if _drop_unlocated_lodging_items(only_unrequested=True):
            attach_map_places(itinerary, messages)
            itinerary.transport_coverage = required_transport(
                itinerary, one_way=explicit_one_way_requested(messages, itinerary)
            )
        unresolved = list(dict.fromkeys(
            name
            for name in [*names, *itinerary.map_pending]
            if queryable_place(name) and name in itinerary.map_pending
            and not (name in lodging_only_names and name not in request_text)
        ))
        retry_names = [
            name for name in _prioritize_context_retry_names(unresolved, messages)
            if _city_key_for(city_for_name(name)) not in abroad_quota_cities
        ]
        for start in range(0, len(retry_names), 3):
            batch_args = [
                {
                    "address": _context_retry_query(
                        itinerary, city_for_name(name), name, messages
                    ),
                    "city": city_for_name(name),
                }
                for name in retry_names[start : start + 3]
                if _city_key_for(city_for_name(name)) not in abroad_quota_cities
            ]
            if not batch_args:
                continue
            await collect(
                "data__amap_geocode",
                batch_args,
                retry_timeouts=True,
            )
        if retry_names:
            attach_map_places(itinerary, messages)
        unresolved_coverage_endpoints = [
            name
            for requirement in itinerary.transport_coverage
            if requirement.status not in {"verified", "not_required", "self_arranged"}
            for name in (requirement.from_name, requirement.to_name)
            if queryable_place(name)
            and not any(
                place_matches(name, place.name)
                or place.query_name and place_matches(name, place.query_name)
                for place in itinerary.map_places
            )
        ]
        exact_retry_names = _prioritize_context_retry_names(
            list(dict.fromkeys([*unresolved_coverage_endpoints, *unresolved])),
            messages,
        )
        exact_retry_names = [
            name
            for name in exact_retry_names
            if not (
                (city_in_name := CITY_RE.search(name))
                and _city_key_for(city_in_name.group()) not in allowed_city_keys
            )
        ]
        exact_retry_names = [
            name
            for name in exact_retry_names
            if (name in itinerary.map_pending or name in unresolved_coverage_endpoints)
            and _city_key_for(city_for_name(name)) not in abroad_quota_cities
        ]
        for start in range(0, len(exact_retry_names), 3):
            batch_args = [
                {
                    "address": (
                        name
                        if normalize_place(name).startswith(_city_key_for(city_for_name(name)))
                        else f"{city_for_name(name)} {name}"
                    ),
                    "city": city_for_name(name),
                }
                for name in exact_retry_names[start : start + 3]
                if _city_key_for(city_for_name(name)) not in abroad_quota_cities
            ]
            if not batch_args:
                continue
            await collect(
                "data__amap_geocode",
                batch_args,
                retry_timeouts=True,
            )
        if exact_retry_names:
            attach_map_places(itinerary, messages)
        site_queries = {
            name: (query, city_for_name(name))
            for name in _prioritize_context_retry_names(itinerary.map_pending, messages)
            if _city_key_for(city_for_name(name)) not in abroad_quota_cities
            and (query := _site_address_retry_query(name, city_for_name(name), messages))
        }
        if site_queries:
            await collect(
                "data__amap_geocode",
                [{"address": query, "city": target_city} for query, target_city in site_queries.values()],
            )
            attach_map_places(itinerary, messages)
        spatial_queries_with_city = dict(
            list(_spatial_outlier_queries_by_city(itinerary, destination, day_cities=day_cities).items())[:3]
        )
        for start in range(0, len(spatial_queries_with_city), 3):
            batch = list(spatial_queries_with_city.items())[start : start + 3]
            await collect(
                "data__amap_geocode",
                [{"address": address, "city": target_city} for _, (address, target_city) in batch],
                retry_timeouts=True,
            )
        if spatial_queries_with_city:
            attach_map_places(itinerary, messages)
            remaining_outliers = _spatial_outlier_queries_by_city(itinerary, destination, day_cities=day_cities)
            _discard_spatial_outliers(
                itinerary,
                {k: v[0] for k, v in remaining_outliers.items()},
            )
        if _drop_unlocated_lodging_items(only_unrequested=False):
            attach_map_places(itinerary, messages)
            itinerary.transport_coverage = required_transport(
                itinerary, one_way=explicit_one_way_requested(messages, itinerary)
            )
        bind_transport_place_ids(itinerary)
        from agent.itinerary.routes import _bind_missing_amap_route_ids

        _bind_missing_amap_route_ids(itinerary, messages)
        _refresh_bound_transport_coverage(itinerary, messages)
        if discarded := discard_inactive_map_routes(itinerary):
            invalidate_inactive_route_costs(itinerary, discarded, messages)
            attach_map_places(itinerary, messages)
            _refresh_bound_transport_coverage(itinerary, messages)
        _restore_demoted_route_legs(itinerary, messages)
        by_id = {p.id: p for p in itinerary.map_places}

        pairs = []
        reused_routes: dict[str, tuple[dict[str, Any], TransportItem, int]] = {}
        sourced_legs = [
            leg
            for parent in itinerary.transport
            for leg in [parent, *parent.route_steps, *parent.alternatives]
            if leg.source.kind == "tool" and _existing_route_evidence(leg, itinerary, messages)
        ]
        for requirement in itinerary.transport_coverage:
            if requirement.status == "self_arranged":
                continue
            first = _resolve_transport_endpoint(requirement.from_name, by_id.values())
            second = _resolve_transport_endpoint(requirement.to_name, by_id.values())
            identity = (first.id, second.id) if first and second else None
            if requirement.status == "not_required":
                requirement.status = "pending"
                requirement.reason = None
            if requirement.kind != "intercity" and identity and identity[0] == identity[1]:
                requirement.status = "not_required"
                requirement.reason = "起终点已解析为同一地点，无需单独查询路线。"
                requirement.evidence_id = None
                continue
            matching = [leg for leg in sourced_legs
                        if ((leg.from_name == requirement.from_name and leg.to_name == requirement.to_name)
                             or identity is not None and (getattr(leg, "from_place_id", None), getattr(leg, "to_place_id", None)) == identity)
                        and (requirement.kind == "intercity" or identity is not None)
                        and (getattr(leg, "day_index", None) == requirement.day_index or getattr(leg, "day_index", None) is None and (requirement.kind == "intercity" or len(itinerary.days) == 1))
                        and (requirement.kind != "intercity" or leg.mode == requirement.mode)]
            if matching:
                requirement.status = "verified"
                requirement.evidence_id = matching[0].source.evidence_id
                requirement.reason = None
                parents = [leg for leg in matching if isinstance(leg, TransportItem)]
                if (
                    len(parents) == 1 and first and second
                    and all(leg.source.evidence_id == parents[0].source.evidence_id for leg in matching)
                ):
                    reusable = _reusable_generated_route(parents[0], itinerary, messages)
                    if reusable is not None:
                        pairs.append((requirement.day_index, first, second, requirement))
                        reused_routes[requirement.id] = (reusable[0], parents[0], reusable[1])
                continue
            if requirement.kind == "intercity":
                requirement.status = "pending"
                requirement.reason = "城际班次未选择或未核验；需确认实际出发站、日期和班次。"
                continue
            if first is None or second is None:
                requirement.status = "deferred"
                requirement.reason = "起终点尚未唯一定位，保留此路段待补查。"
                continue
            pairs.append((requirement.day_index, first, second, requirement))
        evidence_city_by_id = {
            p["evidence_id"]: p["city"]
            for p in geocode_evidence(messages)
            if p.get("evidence_id") and p.get("city")
        }
        from agent.planning.intent import is_self_drive_request

        latest_req = next(
            (str(msg.get("content") or "") for msg in reversed(messages) if is_user_request(msg)),
            "",
        )
        prefer_driving = is_self_drive_request(latest_req)
        cached_route_msgs = _build_cached_route_messages(messages)
        car_free_island_re = re.compile(
            r"鼓浪屿|日光岩|菽庄花园|皓月园|钢琴博物馆|风琴博物馆|龙头路|港仔后|三丘田|内厝澳"
            r"|涠洲岛|鳄鱼山|五彩滩|滴水丹屏|蜈支洲岛|分界洲岛|西岛|东澳岛|外伶仃岛|桂山岛"
            r"|湄洲岛|普陀山|南海观音|普济寺|法雨寺|东极岛|枸杞岛"
        )
        car_free_pair_ids: set[str] = set()
        amap_pairs: list[tuple[int, MapPlace, MapPlace, TransportCoverage]] = []
        overseas_pairs: list[tuple[int, MapPlace, MapPlace, TransportCoverage, str]] = []
        route_modes: dict[str, str] = {}
        for day_index, first, second, requirement in pairs:
            car_free_island = bool(
                car_free_island_re.search(
                    f"{first.name} {second.name} {requirement.from_name} {requirement.to_name}"
                )
            )
            route_mode = (
                "walking"
                if _nearby(first.geo, second.geo, first_crs=first.coordinate_system, second_crs=second.coordinate_system)
                else ("transit" if (prefer_driving and car_free_island) else ("driving" if prefer_driving else "transit"))
            )
            route_modes[requirement.id] = route_mode
            c1 = _city_key_for(evidence_city_by_id.get(first.source.evidence_id or "", ""))
            c2 = _city_key_for(evidence_city_by_id.get(second.source.evidence_id or "", ""))
            if c1 and c1 == c2 and c1 in allowed_city_keys:
                route_city = c1
            else:
                route_city = (
                    day_cities[day_index]
                    if 0 <= day_index < len(day_cities) and day_cities[day_index]
                    else destination
                )
            if requirement.id not in reused_routes and _uses_overseas_route_estimate(
                itinerary, first, second, route_city
            ):
                overseas_pairs.append((day_index, first, second, requirement, route_mode))
            else:
                amap_pairs.append((day_index, first, second, requirement))

        route_batches = {}
        for start in range(0, len(amap_pairs), 3):
            batch = []
            slots: list[dict[str, Any] | None] = []
            for day_index, first, second, requirement in amap_pairs[start : start + 3]:
                car_free_island = bool(
                    car_free_island_re.search(
                        f"{first.name} {second.name} {requirement.from_name} {requirement.to_name}"
                    )
                )
                route_mode = route_modes[requirement.id]
                reusable = reused_routes.get(requirement.id)
                if reusable:
                    slots.append(reusable[0])
                    continue
                c1 = _city_key_for(evidence_city_by_id.get(first.source.evidence_id or "", ""))
                c2 = _city_key_for(evidence_city_by_id.get(second.source.evidence_id or "", ""))
                if c1 and c1 == c2 and c1 in allowed_city_keys:
                    route_city = c1
                else:
                    route_city = (
                        day_cities[day_index]
                        if 0 <= day_index < len(day_cities) and day_cities[day_index]
                        else destination
                    )
                if prefer_driving and car_free_island:
                    car_free_pair_ids.add(requirement.id)
                route_args = {
                    "origin": f"{first.geo.lng},{first.geo.lat}",
                    "destination": f"{second.geo.lng},{second.geo.lat}",
                    "mode": route_mode,
                    "city": route_city,
                }
                cache_key = (
                    _norm_route_coord(route_args["origin"]),
                    _norm_route_coord(route_args["destination"]),
                    route_mode,
                    str(route_city).strip().removesuffix("市"),
                )
                if cached_msg := cached_route_msgs.get(cache_key):
                    slots.append(cached_msg)
                    continue
                slots.append(None)
                batch.append(route_args)
            fetched = (
                iter(await collect("data__amap_route", batch, retry_timeouts=True))
                if batch
                else iter(())
            )
            route_batches[start] = [
                await _restore_route_batch_message(slot if slot is not None else next(fetched))
                for slot in slots
            ]
        route_choices = _select_daily_route_choices(
            itinerary, messages, amap_pairs, route_batches,
            reused_ids={entry[0]["tool_call_id"] for entry in reused_routes.values()},
        )
        for start in range(0, len(amap_pairs), 3):
            selected = amap_pairs[start : start + 3]
            results = route_batches[start]
            for message, (day_index, first, second, requirement) in zip(results, selected):
                envelope = json.loads(message["content"])
                extracted = _extract_amap_route_envelope(message)
                if extracted is not None:
                    envelope, data = extracted
                else:
                    data = envelope.get("data") or {}
                    if isinstance(data, str):
                        try:
                            data = json.loads(data)
                        except ValueError:
                            data = {}
                routes = data.get("routes", []) if isinstance(data, dict) else []
                if not envelope.get("ok") or not routes:
                    code = (envelope.get("error") or {}).get("code", "NO_ROUTE")
                    requirement.status = "deferred" if any(word in code for word in ("TIMEOUT", "DEFERRED", "BUDGET", "LIMIT")) else "failed"
                    requirement.reason = code
                    mode_labels = {
                        "driving": "驾车",
                        "walking": "步行",
                        "cycling": "骑行",
                        "transit": "公共交通",
                    }
                    failed_mode = str(
                        (data.get("mode") if isinstance(data, dict) else None)
                        or route_modes.get(requirement.id)
                        or "transit"
                    )
                    mode_label = mode_labels.get(failed_mode, "公共交通")
                    itinerary.unconfirmed.append(
                        f"{first.name}→{second.name}：{mode_label}路线未能核验。"
                    )
                    continue
                from agent.itinerary.constraints import _WALKING_LIMIT

                capped_walking = any(
                    _WALKING_LIMIT.search(message.get("content", ""))
                    for message in messages
                    if is_user_request(message) and isinstance(message.get("content"), str)
                )
                mode = str(data.get("mode"))
                max_duration = _local_route_time_budget(
                    itinerary, day_index, first.id, second.id, requirement.kind, mode
                ) if capped_walking else None
                route_index = route_choices.get(message["tool_call_id"])
                reusable = reused_routes.get(requirement.id)
                same_selection = bool(reusable and (route_index is None or route_index == reusable[2]))
                if (same_selection and reusable[1].route_steps and reusable[1].alternatives
                        and reusable[1].duration_min is not None):
                    continue
                route = (
                    routes[reusable[2]] if same_selection
                    else routes[route_index] if route_index is not None and route_index < len(routes)
                    else _select_route_for_walking_limit(routes, capped_walking, mode, max_duration)
                )
                if route is None:
                    requirement.status = "deferred"
                    requirement.reason = "已查路线无法在相邻活动间的可用时段内完成，需调整行程。"
                    itinerary.unconfirmed.append(f"{first.name}→{second.name}：{requirement.reason}")
                    continue
                requirement.status = "verified"
                requirement.evidence_id = message["tool_call_id"]
                requirement.reason = None
                duration = _number(route.get("duration_s"))
                distance = _number(route.get("distance_m"))
                fare = _number(route.get("fare_cny"))
                source = Source(
                    kind="tool",
                    tool="data__amap_route",
                    evidence_id=message["tool_call_id"],
                    retrieved_at=(envelope.get("meta") or {}).get("fetched_at"),
                    note="查询返回 "
                    + "、".join(
                        value
                        for value in (
                            f"{duration:g} 秒" if duration is not None else "",
                            f"{distance:g} 米" if distance is not None else "",
                        )
                        if value
                    ),
                )
                steps, route_alternatives = _route_detail_steps(
                    first.name, second.name, str(data.get("mode") or "transit"),
                    route, source, duration,
                )
                fallback = TransportStep(
                    mode="taxi", from_name=first.name, to_name=second.name,
                    instruction="携带行李或线路停运时，可重新查询驾车或打车方案；费用与耗时未核验。",
                    source=Source(kind="inference"),
                )
                if same_selection:
                    parent = reusable[1]
                    for field, value in (
                        ("duration_min", math.ceil(duration / 60) if duration else None),
                        ("distance_km", round(distance / 1000, 2) if distance else None),
                        ("fare_cny", fare),
                        ("route_geometry", route.get("geometry")),
                    ):
                        if getattr(parent, field) is None:
                            setattr(parent, field, value)
                    if not parent.route_steps:
                        parent.route_steps = steps
                    if not parent.alternatives:
                        parent.alternatives = [*route_alternatives, fallback]
                    if (parent.source.kind == "tool" and parent.source.evidence_id
                            and parent.duration_min is not None):
                        parent.status = "verified"
                    continue
                mode = str(data.get("mode") or "transit")
                itinerary.transport = [leg for leg in itinerary.transport if not (
                    (leg.source.note or "").startswith("系统识别的待查询路段")
                    and leg.from_name == first.name and leg.to_name == second.name
                    and (leg.day_index == day_index or leg.day_index is None and len(itinerary.days) == 1)
                )]
                if reusable:
                    itinerary.transport = [leg for leg in itinerary.transport if leg is not reusable[1]]
                itinerary.transport = [leg for leg in itinerary.transport if not (
                    leg.day_index in {None, day_index} and (leg.day_index is not None or len(itinerary.days) == 1)
                    and _resolve_transport_endpoint(leg.from_name, itinerary.map_places) == first
                    and _resolve_transport_endpoint(leg.to_name, itinerary.map_places) == second
                    and not leg.source.evidence_id
                    and not any(step.source.evidence_id for step in [*leg.route_steps, *leg.alternatives])
                    and all(value is None for value in (leg.duration_min, leg.distance_km, leg.fare_cny, leg.route_geometry))
                    and not leg.route_steps and not leg.alternatives
                    and not re.search(r"已预订|已支付|不可退|固定|锁定", leg.summary)
                )]
                ferry_prefix = (
                    "海岛景区禁止社会车辆登岛，自驾须将车辆停放于码头停车场后换乘轮渡/公共交通往返；"
                    if requirement.id in car_free_pair_ids
                    else ""
                )
                if requirement.id in car_free_pair_ids:
                    itinerary.unconfirmed.append(
                        "涉及禁止社会车辆登岛的海岛景区（如鼓浪屿），自驾车辆须停放于市区码头停车场并提前通过官方渠道购买轮渡船票往返。"
                    )
                itinerary.transport.append(
                    TransportItem(
                        status="verified",
                        leg_id=stable_leg_id(
                            day_index,
                            itinerary.days[day_index].date,
                            first.id,
                            second.id,
                            str(data.get("mode") or "transit"),
                        ),
                        from_place_id=first.id,
                        to_place_id=second.id,
                        mode=mode,
                        from_name=first.name,
                        to_name=second.name,
                        duration_min=math.ceil(duration / 60) if duration else None,
                        distance_km=round(distance / 1000, 2) if distance else None,
                        fare_cny=fare,
                        summary=(
                            f"{ferry_prefix}第{day_index + 1}天景点接驳；费用为单人单程查询结果。"
                            if fare is not None
                            else f"{ferry_prefix}第{day_index + 1}天景点接驳；费用待确认。"
                        ),
                        day_index=day_index,
                        departure_window=f"第{day_index + 1}天，游览{first.name}后",
                        alternatives=[*route_alternatives, fallback],
                        route_geometry=route.get("geometry"),
                        route_steps=steps,
                        source=source,
                    )
                )
        for day_index, first, second, requirement, route_mode in overseas_pairs:
            o_coords = (
                gcj02_to_wgs84(first.geo.lng, first.geo.lat)
                if first.coordinate_system == "GCJ-02"
                else (first.geo.lng, first.geo.lat)
            )
            d_coords = (
                gcj02_to_wgs84(second.geo.lng, second.geo.lat)
                if second.coordinate_system == "GCJ-02"
                else (second.geo.lng, second.geo.lat)
            )
            est = estimate_overseas_route(o_coords, d_coords, mode=route_mode)
            distance_km = round(est["distance_m"] / 1000, 2)
            duration_min = int(est["duration_min"])
            requirement.status = "pending"
            requirement.evidence_id = None
            requirement.reason = "境外/WGS84坐标按直线距离系数估算路线参考，未通过实时路线工具核验。"
            itinerary.unconfirmed.append(
                f"{first.name}→{second.name}：境外/WGS84路线为基于距离的参考估算（约{duration_min}分钟、{distance_km}公里），未核验实时路况与票价。"
            )
            has_existing_leg = any(
                (leg.day_index == day_index or (leg.day_index is None and len(itinerary.days) == 1))
                and (
                    (leg.from_place_id == first.id and leg.to_place_id == second.id)
                    or (
                        _resolve_transport_endpoint(leg.from_name, itinerary.map_places) == first
                        and _resolve_transport_endpoint(leg.to_name, itinerary.map_places) == second
                    )
                )
                and leg.duration_min is not None
                for leg in itinerary.transport
            )
            if has_existing_leg:
                continue
            itinerary.transport = [
                leg
                for leg in itinerary.transport
                if not (
                    leg.day_index in {None, day_index}
                    and (leg.day_index is not None or len(itinerary.days) == 1)
                    and _resolve_transport_endpoint(leg.from_name, itinerary.map_places) == first
                    and _resolve_transport_endpoint(leg.to_name, itinerary.map_places) == second
                    and not leg.source.evidence_id
                    and not any(step.source.evidence_id for step in [*leg.route_steps, *leg.alternatives])
                    and all(value is None for value in (leg.duration_min, leg.distance_km, leg.fare_cny, leg.route_geometry))
                    and not leg.route_steps
                    and not leg.alternatives
                    and not re.search(r"已预订|已支付|不可退|固定|锁定", leg.summary)
                )
            ]
            est_source = Source(
                kind="inference",
                confidence=0.5,
                note="境外/WGS84坐标按直线距离比例估算，未通过实时交通工具核验。",
            )
            itinerary.transport.append(
                TransportItem(
                    status="pending",
                    leg_id=stable_leg_id(
                        day_index,
                        itinerary.days[day_index].date,
                        first.id,
                        second.id,
                        route_mode,
                    ),
                    from_place_id=first.id,
                    to_place_id=second.id,
                    mode=route_mode,
                    from_name=first.name,
                    to_name=second.name,
                    duration_min=duration_min,
                    distance_km=distance_km,
                    fare_cny=None,
                    summary=f"第{day_index + 1}天景点接驳（境外/WGS84估算参考，未核验实际路况与班次）；费用待确认。",
                    coordinate_system="WGS84",
                    day_index=day_index,
                    departure_window=f"第{day_index + 1}天，游览{first.name}后",
                    route_geometry=est["geometry"],
                    route_steps=[
                        TransportStep(
                            mode=route_mode,
                            from_name=first.name,
                            to_name=second.name,
                            duration_min=duration_min,
                            walk_min=duration_min if route_mode == "walking" else None,
                            instruction="按WGS84坐标直线距离系数估算，未核验当地实时路线与票价，出行前请使用当地地图复核。",
                            source=est_source.model_copy(deep=True),
                        )
                    ],
                    alternatives=[
                        TransportStep(
                            mode="taxi",
                            from_name=first.name,
                            to_name=second.name,
                            instruction="携带行李或线路变化时，可使用当地导航复核驾车或打车方案；费用与耗时未核验。",
                            source=Source(kind="inference"),
                        )
                    ],
                    source=est_source,
                )
            )
        _remove_superseded_unverified_routes(itinerary)
    except TimeoutError:
        itinerary.unconfirmed.append(
            "地图补全达到时间上限；已取得的地点和路线已保留，其余待核验。"
        )
    geocode_outcomes: dict[str, str] = {}
    accepted_geocode_evidence = _attach_map_places_with_evidence(
        itinerary, messages,
        _diagnostic_outcomes=geocode_outcomes if diagnostics_callback is not None else None,
    )
    map_points_before_outlier_filter = len(itinerary.map_places)
    _discard_spatial_outliers(
        itinerary,
        {
            k: v[0]
            for k, v in _spatial_outlier_queries_by_city(
                itinerary, destination, day_cities=day_cities
            ).items()
        },
    )
    map_points_removed_as_outliers = map_points_before_outlier_filter - len(itinerary.map_places)
    unresolved = [
        name
        for name in names
        if name not in lodging_only_names
        and queryable_place(name)
        and not any(place_matches(name, p.name) or p.query_name and place_matches(name, p.query_name) for p in itinerary.map_places)
    ]
    if unresolved:
        itinerary.unconfirmed.append("地图待定位：" + "、".join(unresolved))
    if any(leg.status not in {"verified", "not_required", "self_arranged"} for leg in itinerary.transport_coverage):
        itinerary.unconfirmed.append("交通尚有未核验路段，请查看逐段状态并补查；未查金额和耗时保持未知。")
    itinerary.unconfirmed = list(dict.fromkeys(itinerary.unconfirmed))
    if diagnostics_callback is not None:
        diagnostics_callback(
            _map_completion_diagnostics(
                itinerary,
                messages,
                accepted_geocode_evidence,
                geocode_call_ids=geocode_call_ids,
                route_call_ids=route_call_ids,
                geocode_deferred_ids=geocode_deferred_ids,
                route_deferred_ids=route_deferred_ids,
                geocode_outcomes=geocode_outcomes,
                map_points_removed_as_outliers=map_points_removed_as_outliers,
                calls_used=calls_used,
                max_calls=max_calls,
                deadline=deadline,
            )
        )
    return itinerary.model_dump(mode="json")


def _map_completion_diagnostics(
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
    accepted_evidence: list[dict[str, Any]],
    *,
    geocode_call_ids: set[str],
    route_call_ids: set[str],
    geocode_deferred_ids: set[str] | None = None,
    route_deferred_ids: set[str] | None = None,
    geocode_outcomes: dict[str, str] | None = None,
    map_points_removed_as_outliers: int = 0,
    calls_used: int,
    max_calls: int,
    deadline: float,
) -> dict[str, int | bool]:
    geocode_ids = geocode_call_ids
    route_ids = route_call_ids

    successful_geocodes = 0
    successful_routes = 0
    for message in messages:
        if message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        if call_id not in geocode_ids | route_ids:
            continue
        try:
            envelope = json.loads(message.get("content") or "{}")
        except (TypeError, ValueError):
            continue
        if envelope.get("ok") is True:
            if call_id in geocode_ids:
                successful_geocodes += 1
            elif call_id in route_ids:
                successful_routes += 1

    pending_with_evidence = sum(
        any(
            place_matches(name, candidate.get("target", ""))
            or place_matches(name, candidate.get("query", ""))
            or place_matches(name, candidate.get("name", ""))
            or place_alias_matches(name, candidate.get("name", ""))
            for candidate in accepted_evidence
        )
        for name in itinerary.map_pending
    )
    referenced_ids = {
        place_id
        for day in itinerary.days
        for item in day.items
        for place_id in item.place_ids
    }
    diagnostics: dict[str, int | bool] = {
        "geocode_calls": len(geocode_ids),
        "geocode_deferred_calls": len(geocode_deferred_ids or set()),
        "geocode_success_results": successful_geocodes,
        "geocode_accepted_evidence": len(accepted_evidence),
        "map_places_attached": len(itinerary.map_places),
        "map_points_referenced_by_activities": len(referenced_ids),
        "map_pending": len(itinerary.map_pending),
        "pending_with_accepted_geocode_evidence": pending_with_evidence,
        "route_calls": len(route_ids),
        "route_deferred_calls": len(route_deferred_ids or set()),
        "route_success_results": successful_routes,
        "map_deferred_calls": len(geocode_deferred_ids or set())
        + len(route_deferred_ids or set()),
        "map_calls_used": calls_used,
        "map_call_limit": max_calls,
        "map_call_limit_reached": calls_used >= max_calls,
        "map_time_limit_reached": time.monotonic() >= deadline,
    }

    outcomes = geocode_outcomes or {}
    all_geocode_ids: set[str] = set()
    pending_queries: set[str] = set()
    pending_keys = {normalize_place(name) for name in itinerary.map_pending}
    for message in messages:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            call_id = call.get("id")
            function = call.get("function") or {}
            if (
                not isinstance(call_id, str) or not isinstance(function, dict)
                or function.get("name") != "data__amap_geocode"
            ):
                continue
            all_geocode_ids.add(call_id)
            args = function.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    continue
            if not isinstance(args, dict) or not isinstance(args.get("address"), str):
                continue
            query = normalize_place(args["address"])
            city = normalize_place(str(args.get("city") or "")).removesuffix("市")
            variants = {query}
            if city:
                for prefix in (city + "市", city):
                    if query.startswith(prefix):
                        variants.add(query[len(prefix):])
            if variants & pending_keys:
                pending_queries.add(call_id)

    all_geocode_ids.difference_update(geocode_deferred_ids or set())
    attached_ids = {place.id for place in itinerary.map_places}
    for prefix, scoped_ids in (("geocode", geocode_ids), ("geocode_all", all_geocode_ids)):
        scoped_pending = pending_queries & scoped_ids
        for reason in _GEOCODE_REJECTION_REASONS:
            diagnostics[f"{prefix}_rejected_by_{reason}"] = sum(
                outcomes.get(call_id, "missing_result") == reason for call_id in scoped_ids
            )
            diagnostics[f"{prefix}_pending_rejected_by_{reason}"] = sum(
                outcomes.get(call_id, "missing_result") == reason for call_id in scoped_pending
            )
        accepted_calls = {call_id for call_id in scoped_ids if outcomes.get(call_id) == "accepted"}
        preferred_calls = {
            place.get("evidence_id") for place in accepted_evidence
            if place.get("evidence_id") in accepted_calls
        }
        diagnostics.update({
            f"{prefix}_pending_exact_query_calls": len(scoped_pending),
            f"{prefix}_accepted_candidates": len(accepted_calls),
            f"{prefix}_candidates_deduplicated": len(accepted_calls - preferred_calls),
            f"{prefix}_accepted_but_not_attached": sum(
                place.get("evidence_id") in scoped_ids and place.get("id") not in attached_ids
                for place in accepted_evidence
            ),
        })
    diagnostics["geocode_all_calls"] = len(all_geocode_ids)
    diagnostics["map_points_removed_as_outliers"] = map_points_removed_as_outliers

    for kind in ("local", "arrival", "departure", "intercity"):
        for status in ("verified", "pending", "failed", "deferred", "not_required", "self_arranged"):
            diagnostics[f"transport_{kind}_{status}"] = sum(
                row.kind == kind and row.status == status
                for row in itinerary.transport_coverage
            )

    origin = intercity_city_key(itinerary.request_summary.origin or "")
    destination = intercity_city_key(itinerary.request_summary.destination or "")
    diagnostics["intercity_pending_without_evidence_id"] = sum(
        row.kind == "intercity" and row.status != "verified" and not row.evidence_id
        for row in itinerary.transport_coverage
    )
    diagnostics["intercity_city_pair_return_without_evidence_id"] = sum(
        row.kind == "intercity"
        and row.status != "verified"
        and not row.evidence_id
        and intercity_city_key(row.from_name) == destination
        and intercity_city_key(row.to_name) == origin
        for row in itinerary.transport_coverage
    )
    return diagnostics


def _number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if 0 <= number < 1e9 else None
    except (ValueError, TypeError):
        return None


def _nearby(
    first: Any,
    second: Any,
    *,
    first_crs: str | None = None,
    second_crs: str | None = None,
) -> bool:
    p1 = first.geo if hasattr(first, "geo") else first
    p2 = second.geo if hasattr(second, "geo") else second
    crs1 = first_crs or getattr(first, "coordinate_system", None)
    crs2 = second_crs or getattr(second, "coordinate_system", None)
    lng1, lat1 = float(p1.lng), float(p1.lat)
    lng2, lat2 = float(p2.lng), float(p2.lat)
    if crs1 and crs2 and crs1 != crs2:
        if crs1 == "GCJ-02":
            lng1, lat1 = gcj02_to_wgs84(lng1, lat1)
        if crs2 == "GCJ-02":
            lng2, lat2 = gcj02_to_wgs84(lng2, lat2)
    latitude = math.radians((lat1 + lat2) / 2)
    distance_km = (
        math.hypot(
            (lng1 - lng2) * math.cos(latitude), lat1 - lat2
        )
        * 111.2
    )
    return distance_km <= 1.5


def _local_route_time_budget(
    itinerary: Itinerary, day_index: int, first_id: str, second_id: str, kind: str, mode: str,
) -> float | None:
    """Bound a local route only when both activity slots are uniquely identified."""
    if kind != "local" or not 0 <= day_index < len(itinerary.days):
        return None
    from agent.itinerary.validation import time_range

    items = itinerary.days[day_index].items
    first = [(index, time_range(item.time_slot)) for index, item in enumerate(items) if first_id in item.place_ids]
    second = [(index, time_range(item.time_slot)) for index, item in enumerate(items) if second_id in item.place_ids]
    if len(first) != 1 or len(second) != 1 or not first[0][1] or not second[0][1] or first[0][0] >= second[0][0]:
        return None
    buffer_minutes = 5 if mode == "walking" else 10
    return max(0, second[0][1][0] - first[0][1][1] - buffer_minutes) * 60


def _select_route_for_walking_limit(
    routes: list[dict[str, Any]], capped: bool, mode: str, max_duration_s: float | None = None,
) -> dict[str, Any] | None:
    """Prefer measured lower walking only among feasible transit alternatives."""
    if not capped or mode != "transit":
        return routes[0]
    measured = [(index, route, _number(route.get("walking_distance_m")))
                for index, route in enumerate(routes) if isinstance(route, dict)]
    measured = [(index, route, metres) for index, route, metres in measured if metres is not None]
    if max_duration_s is not None:
        measured = [row for row in measured if (
            (duration := _number(row[1].get("duration_s"))) is not None and duration <= max_duration_s
        )]
        if not measured:
            return None
    if not measured:
        return routes[0]
    return min(measured, key=lambda row: (row[2], row[0]))[1]


def _existing_route_evidence(
    leg: TransportItem | TransportStep, itinerary: Itinerary, messages: list[dict[str, Any]],
) -> bool:
    if leg.source.tool != "data__amap_route":
        return True
    from agent.itinerary.evidence import _has_tool_evidence, _tool_context
    from agent.itinerary.routes import _amap_route_call_matches_endpoints

    if not _amap_route_call_matches_endpoints(leg, itinerary, messages):
        return False
    results, _ = _tool_context([message for message in messages
                               if message.get("tool_call_id") == leg.source.evidence_id])
    return _has_tool_evidence(leg, results)


def _reusable_generated_route(
    leg: TransportItem, itinerary: Itinerary, messages: list[dict[str, Any]],
) -> tuple[dict[str, Any], int] | None:
    """Reuse a unique selected route to optimize it or fill missing execution details."""
    if (
        leg.source.tool != "data__amap_route" or not leg.source.evidence_id
        or (not (leg.source.note or "").startswith("查询返回 ")
            and leg.route_steps and leg.alternatives and leg.duration_min is not None)
        or leg.mode not in {"transit", "walking", "driving"}
    ):
        return None
    from agent.itinerary.evidence import _amap_evidence
    from agent.itinerary.routes import _amap_route_call_matches_endpoints

    results = [message for message in messages if message.get("role") == "tool"
               and message.get("tool_call_id") == leg.source.evidence_id]
    if len(results) != 1 or not _amap_route_call_matches_endpoints(leg, itinerary, messages):
        return None
    extracted = _extract_amap_route_envelope(results[0])
    if extracted is None:
        return None
    _envelope, data = extracted
    if data.get("mode") != leg.mode or not isinstance(data.get("routes"), list):
        return None
    matches = [index for index, route in enumerate(data["routes"]) if isinstance(route, dict)
               and _amap_evidence(leg, json.dumps({"mode": data["mode"], "routes": [route]}, ensure_ascii=False))]
    return (results[0], matches[0]) if len(matches) == 1 else None


def _select_daily_route_choices(
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
    pairs: list[tuple],
    batches: dict[int, list[dict[str, Any]]],
    *,
    reused_ids: set[str] | None = None,
) -> dict[str, int]:
    """Optimize measured new transfers; final walking coverage is rebuilt later."""
    from agent.itinerary.assembler import build_city_aware_walking_coverage
    from agent.itinerary.constraints import _WALKING_LIMIT
    from agent.itinerary.walking_optimization import RouteChoices, select_daily_routes

    matches = [
        match for message in messages
        if is_user_request(message) and isinstance(message.get("content"), str)
        for match in _WALKING_LIMIT.finditer(message["content"])
    ]
    if not matches or not pairs:
        return {}
    match = matches[-1]
    limit = float(match[1]) * (1 if match[2].casefold() in {"米", "m"} else 1000)
    if not math.isfinite(limit):
        return {}
    reused_ids = reused_ids or set()
    max_fare = None
    if itinerary.request_summary.budget_cny is not None:
        travelers = itinerary.request_summary.travelers
        estimate = itinerary.budget_estimate
        lines = [line for line in estimate.breakdown if re.search(r"市内交通|市内接驳|当地交通", line.item)] if estimate else []
        if type(travelers) is not int or travelers < 1 or len(lines) != 1 or lines[0].amount_cny is None:
            return {}
        existing = [leg for leg in itinerary.transport if leg.source.tool == "data__amap_route"
                    and leg.source.evidence_id not in reused_ids
                    and leg.mode.casefold() not in {"walk", "walking", "步行"}]
        if any(leg.mode.casefold() != "transit" or leg.fare_cny is None for leg in existing):
            return {}
        max_fare = lines[0].amount_cny / travelers - sum(leg.fare_cny for leg in existing)
        if max_fare < 0:
            return {}
    groups = []
    for start in range(0, len(pairs), 3):
        for message, (day_index, first, second, requirement) in zip(batches[start], pairs[start : start + 3]):
            extracted = _extract_amap_route_envelope(message)
            if extracted is None:
                return {}
            _envelope, data = extracted
            mode = data.get("mode")
            groups.append(RouteChoices(
                evidence_id=message["tool_call_id"], day_index=day_index,
                mode=mode, routes=data["routes"],
                max_duration_s=_local_route_time_budget(
                    itinerary, day_index, first.id, second.id, requirement.kind, str(mode)
                ),
            ))
    coverage = build_city_aware_walking_coverage(itinerary, messages, limit_m=limit)
    known_by_day = {day.day_index: day.known_distance_m for day in coverage}
    for evidence_id in reused_ids:
        segments = [segment for day in coverage for segment in day.segments
                    if segment.evidence_id == evidence_id and segment.status == "verified"
                    and segment.scope == "transfer" and segment.distance_m is not None]
        if len(segments) != 1:
            return {}
        segment = segments[0]
        known_by_day[segment.day_index] -= segment.distance_m
        if known_by_day[segment.day_index] < 0:
            return {}
    choices = select_daily_routes(
        groups, limit_m=limit,
        known_by_day=known_by_day,
        max_fare_per_person=max_fare,
    )
    return choices or {}


def _distance_km(first: Any, second: Any) -> float:
    latitude = math.radians((first.lat + second.lat) / 2)
    return math.hypot(
        (first.lng - second.lng) * math.cos(latitude), first.lat - second.lat
    ) * 111.2


def _prioritize_context_retry_names(
    names: list[str], messages: list[dict[str, Any]], *, limit: int = 3
) -> list[str]:
    request_text = "\n".join(
        str(message.get("content") or "")
        for message in messages
        if is_user_request(message)
    )
    explicitly_requested = [name for name in names if name in request_text]
    ordered = list(dict.fromkeys([*explicitly_requested, *names]))
    return ordered[:limit]


def _context_retry_query(
    itinerary: Itinerary,
    destination: str,
    name: str,
    messages: list[dict[str, Any]] | None = None,
) -> str:
    """Use explicit same-day user context, then a resolved nearby point if needed."""
    strict_names = _strict_landmark_names(destination, name)
    if strict_names and name != strict_names[1]:
        return strict_names[1]
    if district := _landmark_district(destination, name):
        return f"{destination} {district} {name}"
    if messages:
        request_text = "\n".join(
            str(message.get("content") or "")
            for message in messages
            if is_user_request(message)
        )
        from agent.planning.requests import requested_places

        requested_names = requested_places(request_text)
        contextual_parents = {"孤山": {"西湖"}}
        requested_target = next(
            (target for target in requested_names
             if target in contextual_parents and name in {target, target + "公园"}),
            None,
        )
        allowed_contexts = contextual_parents.get(requested_target or "", set())
        if allowed_contexts:
            for day in itinerary.days:
                day_places = [
                    place
                    for item in day.items
                    for place in activity_places(item.title, item.kind)
                ]
                if not any(place_matches(place, name) for place in day_places):
                    continue
                for context in requested_names:
                    if context not in allowed_contexts:
                        continue
                    if any(
                        place_matches(place, context) or place_name_matches(context, place)
                        for place in day_places
                    ):
                        return f"{destination} {context} {requested_target}"

    for day_index, day in enumerate(itinerary.days):
        target_indexes = [
            index
            for index, item in enumerate(day.items)
            if any(place_matches(name, place) for place in activity_places(item.title, item.kind))
        ]
        if not target_indexes:
            continue
        same_day_places = [
            place
            for place in itinerary.map_places
            if day_index in place.day_indexes
            and not place_matches(name, place.query_name or place.name)
        ]
        if not same_day_places:
            continue
        indexed_places = []
        for place in same_day_places:
            place_name = place.query_name or place.name
            item_indexes = [
                index
                for index, item in enumerate(day.items)
                if any(place_matches(place_name, activity_place) for activity_place in activity_places(item.title, item.kind))
            ]
            indexed_places.extend((place, index) for index in item_indexes)
        if indexed_places:
            target_index = target_indexes[0]
            context = min(
                indexed_places,
                key=lambda pair: (abs(pair[1] - target_index), pair[1] >= target_index),
            )[0]
        else:
            context = same_day_places[0]
        return f"{destination} {context.query_name or context.name} {name}"
    return f"{destination} {name}"


def _site_address_retry_query(
    name: str, city: str, messages: list[dict[str, Any]]
) -> str | None:
    """Use a consistent parent-site street address for one bounded POI retry."""
    calls: dict[str, list[dict[str, Any]]] = {}
    result_counts: dict[str, int] = {}
    for message in messages:
        if message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str):
                result_counts[call_id] = result_counts.get(call_id, 0) + 1
        for call in message.get("tool_calls") or []:
            call_id = call.get("id")
            function = call.get("function") or {}
            if not isinstance(call_id, str):
                continue
            args = function.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = None
            calls.setdefault(call_id, []).append(
                args if function.get("name") == "data__amap_geocode" and isinstance(args, dict) else {}
            )
    addresses: dict[str, set[str]] = {}
    prior_queries = set()
    for message in messages:
        call_id = message.get("tool_call_id")
        if not isinstance(call_id, str):
            continue
        matching = calls.get(call_id, [])
        if message.get("role") != "tool" or len(matching) != 1 or result_counts.get(call_id) != 1:
            continue
        args = matching[0]
        query = str(args.get("address") or "")
        if args.get("city") != city or query.split()[-1:] != [name]:
            continue
        prior_queries.add(query)
        try:
            envelope = json.loads(message.get("content") or "{}")
            if not isinstance(envelope, dict) or envelope.get("ok") is not True or envelope.get("tool") != "data__amap_geocode":
                continue
            rows = envelope.get("data")
            if isinstance(rows, str):
                rows = json.loads(rows)
        except (TypeError, ValueError):
            continue
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict) or "风景名胜" not in str(row.get("type") or ""):
                continue
            address = str(row.get("formatted_address") or "").replace("內", "内")
            if f"{city}市" not in address or normalize_place(name) + "内" not in normalize_place(address):
                continue
            street = re.search(r"([\u4e00-\u9fff]{1,16}(?:路|街|巷|弄)\d+(?:-\d+)?号)", address)
            if street is None or not row.get("id"):
                continue
            street_name = re.split(r"省|市|区|县", street[1])[-1]
            addresses.setdefault(street_name, set()).add(str(row["id"]))
    if len(addresses) != 1:
        return None
    street_name, poi_ids = next(iter(addresses.items()))
    if len(poi_ids) < 2:
        return None
    query = f"{city} {street_name} {name}"
    return query if query not in prior_queries else None


def _spatial_outlier_queries_by_city(
    itinerary: Itinerary,
    destination: str,
    *,
    day_cities: list[str] | None = None,
) -> dict[str, tuple[str, str]]:
    """Find a mapped activity far outside a tight cluster of same-day places or SAR/overseas city bounds."""
    from agent.maps.overseas import overseas_distance_km, resolve_overseas_center

    outliers: dict[str, tuple[str, str]] = {}
    for day_index, day in enumerate(itinerary.days):
        day_city = (
            day_cities[day_index]
            if day_cities and day_index < len(day_cities) and day_cities[day_index]
            else destination
        )
        day_names = [
            name
            for item in day.items
            for name in activity_places(item.title, item.kind)
        ]
        places = [
            place
            for place in itinerary.map_places
            if day_index in place.day_indexes
            and any(place_matches(name, place.name) for name in day_names)
        ]
        places = list({place.id: place for place in places}.values())
        if overseas_center := resolve_overseas_center(day_city):
            for place in places:
                if overseas_distance_km(
                    place.geo.lng, place.geo.lat,
                    overseas_center["longitude"], overseas_center["latitude"],
                ) > 80.0:
                    target = next(
                        (name for name in day_names if place_matches(name, place.name)),
                        place.query_name or place.name,
                    )
                    outliers[target] = (f"{day_city} {target}", day_city)
        if len(places) < 3:
            continue
        clusters = [
            [other for other in places if _distance_km(anchor.geo, other.geo) <= 12]
            for anchor in places
        ]
        cluster = max(clusters, key=len)
        if len(cluster) < 3:
            continue
        center_lat = sum(place.geo.lat for place in cluster) / len(cluster)
        center_lng = sum(place.geo.lng for place in cluster) / len(cluster)
        center = Geo(lat=center_lat, lng=center_lng)
        for place in places:
            if place in cluster or _distance_km(place.geo, center) <= 30:
                continue
            target = next(
                (name for name in day_names if place_matches(name, place.name)),
                place.query_name or place.name,
            )
            context = next(
                (other for other in cluster if place_matches(day_city, other.name)),
                min(cluster, key=lambda other: _distance_km(place.geo, other.geo)),
            )
            outliers[target] = (f"{day_city} {context.name} {target}", day_city)
    return outliers


def _spatial_outlier_queries(itinerary: Itinerary, destination: str) -> dict[str, str]:
    """Find a mapped activity far outside a tight cluster of same-day places."""
    return {
        target: address
        for target, (address, _) in _spatial_outlier_queries_by_city(itinerary, destination).items()
    }


def _discard_spatial_outliers(itinerary: Itinerary, queries: dict[str, str]) -> None:
    if not queries:
        return
    outlier_names = list(queries)
    outlier_ids = {
        place.id
        for place in itinerary.map_places
        if any(place_matches(name, place.name) for name in outlier_names)
    }
    itinerary.map_places = [place for place in itinerary.map_places if place.id not in outlier_ids]
    for day in itinerary.days:
        for item in day.items:
            item.place_ids = [place_id for place_id in item.place_ids if place_id not in outlier_ids]
            if not item.place_ids:
                item.geo = None
    queryable_outliers = [name for name in outlier_names if queryable_place(name)]
    itinerary.map_pending = list(dict.fromkeys([*itinerary.map_pending, *queryable_outliers]))
