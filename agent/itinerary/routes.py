"""路线几何绑定、交通覆盖和未核验路段说明。"""

import json
import math
import re
from typing import Any

from agent.itinerary.evidence import (
    _AMAP_QUANTITY,
    _amap_evidence,
    _amap_route_data,
    _tool_context,
)
from agent.itinerary.rail_preparation import explicit_one_way_requested
from agent.itinerary.validation import fit_flexible_arrival, time_range
from agent.maps.places import (
    is_placeholder_route_endpoint,
    normalize_place,
    place_matches,
    resolve_unique_place_endpoint,
)
from agent.planning.messages import is_user_request
from agent.schemas import (
    DayItem,
    Itinerary,
    MapPlace,
    Source,
    TransportCoverage,
    TransportItem,
    TransportStep,
)

_LOCAL_TRANSPORT_TITLE_MODES = {
    "步行": "walking",
    "走路": "walking",
    "徒步": "walking",
    "公共交通": "transit",
    "公交": "transit",
    "地铁": "transit",
    "驾车": "driving",
    "自驾": "driving",
    "打车": "driving",
    "出租车": "driving",
}
_LOCAL_TRANSPORT_MODE_LABELS = {
    "transit": "公共交通",
    "walking": "步行",
    "driving": "驾车",
}
_GENERATED_TRANSFER_NOTE = "本地接驳的自由安排窗口；不是已核验路线。"


def discard_inactive_map_routes(itinerary: Itinerary) -> list[TransportItem]:
    """Drop system route projections outside the current directed visit edges."""
    from agent.itinerary.locks import is_time_locked
    from agent.itinerary.schedule import required_transport

    requirements = [row for row in required_transport(itinerary) if row.kind != "intercity"]
    places = {place.id: place for place in itinerary.map_places}

    def matches_endpoint(name: str, place_id: str | None, required_name: str) -> bool:
        required_place = resolve_unique_place_endpoint(required_name, itinerary.map_places)
        if required_place and place_id:
            return required_place.id == place_id
        if _same_place_name(name, required_name):
            return True
        place = places.get(place_id or "") or resolve_unique_place_endpoint(name, itinerary.map_places)
        return bool(place and required_place and place.id == required_place.id)

    kept, discarded = [], []
    for leg in itinerary.transport:
        generated = (
            leg.leg_id and re.match(r"^第\d+天景点接驳；费用", leg.summary)
            or leg.leg_id and not leg.summary and (leg.source.note or "").startswith("查询返回 ")
        )
        if (
            generated and (leg.source.tool == "data__amap_route" or leg.leg_id)
            and not any(is_time_locked(fact.model_dump()) for fact in (leg, *leg.route_steps, *leg.alternatives))
            and not any(
                (leg.day_index == row.day_index or leg.day_index is None and len(itinerary.days) == 1)
                and matches_endpoint(leg.from_name, leg.from_place_id, row.from_name)
                and matches_endpoint(leg.to_name, leg.to_place_id, row.to_name)
                for row in requirements
            )
        ):
            discarded.append(leg)
        else:
            kept.append(leg)
    if discarded:
        itinerary.transport = kept
        itinerary.transport_coverage = required_transport(itinerary)
    return discarded


def _local_transport_title_route(title: str) -> tuple[list[str], str | None]:
    endpoints = title.split("→")
    if len(endpoints) != 2:
        return endpoints, None
    match = re.search(r"(?:（([^（）]*)）|\(([^()]*)\))$", endpoints[1].strip())
    if not match:
        return endpoints, None
    annotation = (match.group(1) or match.group(2) or "").strip()
    mode = _LOCAL_TRANSPORT_TITLE_MODES.get(annotation)
    if not mode:
        return endpoints, None
    endpoints[1] = endpoints[1].strip()[:match.start()].rstrip()
    return endpoints, mode


def _user_mentions_transport_mode(messages: list[dict[str, Any]]) -> bool:
    mode_terms = tuple(_LOCAL_TRANSPORT_TITLE_MODES)
    return any(
        is_user_request(message)
        and isinstance(message.get("content"), str)
        and any(term in message["content"] for term in mode_terms)
        for message in messages
    )


def _normalize_local_transport_day_items(
    itinerary: Itinerary, messages: list[dict[str, Any]]
) -> None:
    """Fit an explicit transfer into its existing gap using one proven local route."""
    for day_index, day in enumerate(itinerary.days):
        for index, item in enumerate(day.items):
            if (
                item.kind != "transport" or item.fixed_time
                or item.source.kind != "tool" or item.source.tool != "data__amap_route"
                or index == 0 or index + 1 >= len(day.items)
            ):
                continue
            endpoints, declared_mode = _local_transport_title_route(item.title)
            interval = time_range(item.time_slot)
            previous = time_range(day.items[index - 1].time_slot)
            following = time_range(day.items[index + 1].time_slot)
            if len(endpoints) != 2 or not interval or not previous or not following:
                continue
            parents = [
                leg for leg in itinerary.transport
                if leg.day_index == day_index
                and leg.source.kind == "tool" and leg.source.tool == "data__amap_route"
                and leg.source.evidence_id and leg.duration_min and leg.duration_min > 0
                and leg.mode in {"transit", "walking", "driving"}
                and _normalize_place_name(leg.from_name) == _normalize_place_name(endpoints[0])
                and _normalize_place_name(leg.to_name) == _normalize_place_name(endpoints[1])
            ]
            if len(parents) != 1:
                continue
            parent = parents[0]
            evidence_id = parent.source.evidence_id
            if (
                item.source.evidence_id and item.source.evidence_id != evidence_id
                or not _amap_route_call_matches_endpoints(parent, itinerary, messages)
            ):
                continue
            if declared_mode and declared_mode != parent.mode and _user_mentions_transport_mode(messages):
                continue
            call = next(
                call for message in messages for call in message.get("tool_calls", [])
                if call.get("id") == evidence_id
            )
            arguments = call.get("function", {}).get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if not isinstance(arguments, dict) or arguments.get("mode") != parent.mode:
                continue
            results, _ = _tool_context([
                message for message in messages if message.get("tool_call_id") == evidence_id
            ])
            matching_routes = []
            for result in results.get("data__amap_route", []):
                data = _amap_route_data(result)
                if data is None or data.get("mode") != parent.mode:
                    continue
                for route in data["routes"]:
                    if not isinstance(route, dict):
                        continue
                    raw_duration = route.get("duration_s")
                    try:
                        duration_s = float(raw_duration)
                    except (TypeError, ValueError):
                        continue
                    if isinstance(raw_duration, bool) or not math.isfinite(duration_s) or duration_s <= 0:
                        continue
                    isolated = json.dumps({"mode": data["mode"], "routes": [route]}, ensure_ascii=False)
                    if _amap_evidence(parent, isolated):
                        matching_routes.append((math.ceil(duration_s / 60), isolated))
            if len(matching_routes) != 1:
                continue
            duration, isolated = matching_routes[0]
            end = interval[0] + duration
            if previous[1] > interval[0] or end > following[0] or end >= 24 * 60:
                continue
            mode_label = _LOCAL_TRANSPORT_MODE_LABELS[parent.mode]
            replacement = item.model_copy(deep=True)
            if declared_mode and declared_mode != parent.mode:
                replacement.title = f"{endpoints[0].strip()}→{endpoints[1].strip()}（{mode_label}）"
            replacement.duration_min = duration
            replacement.time_slot = f"{interval[0] // 60:02d}:{interval[0] % 60:02d}-{end // 60:02d}:{end % 60:02d}"
            replacement.tips = f"按已核验{mode_label}路线接驳，预计{duration}分钟；费用与计价单位见交通方案。"
            replacement.source = parent.source.model_copy(deep=True)
            if not _amap_evidence(replacement, isolated):
                continue
            item.duration_min = replacement.duration_min
            item.time_slot = replacement.time_slot
            item.title = replacement.title
            item.tips = replacement.tips
            item.source = replacement.source


def _bind_missing_amap_route_ids(itinerary: Itinerary, messages: list[dict[str, Any]]) -> None:
    """Bind an omitted ID only when endpoints and measured claims select one saved route."""
    for leg in itinerary.transport:
        if (
            leg.source.kind != "tool" or leg.source.tool != "data__amap_route" or leg.source.evidence_id
            or (all(value is None for value in (leg.duration_min, leg.distance_km, leg.fare_cny))
                and not _AMAP_QUANTITY.search(f"{leg.summary} {leg.source.note or ''}"))
        ):
            continue
        matches: set[tuple[str, int, str]] = set()
        candidate = leg.model_copy(deep=True)
        for message in messages:
            evidence_id = message.get("tool_call_id")
            if message.get("role") != "tool" or not isinstance(evidence_id, str):
                continue
            candidate.source.evidence_id = evidence_id
            if not _amap_route_call_matches_endpoints(candidate, itinerary, messages):
                continue
            results, _ = _tool_context([message])
            for result in results.get("data__amap_route", []):
                data = _amap_route_data(result)
                if data is None:
                    continue
                for route_index, route in enumerate(data["routes"]):
                    if not isinstance(route, dict):
                        continue
                    isolated = json.dumps({"mode": data.get("mode"), "routes": [route]}, ensure_ascii=False, sort_keys=True)
                    if _amap_evidence(candidate, isolated):
                        matches.add((evidence_id, route_index, isolated))
        if len(matches) == 1:
            leg.source.evidence_id = next(iter(matches))[0]


def _bind_route_geometry(
    itinerary: Itinerary,
    tool_results: dict[str, list[str]],
    messages: list[dict[str, Any]],
    render_answer: bool,
) -> Itinerary:
    """Attach verified route geometry, then fit arrivals when rendering text."""

    _attach_verified_route_geometry(itinerary, tool_results, messages)
    if render_answer:
        # Map binding supplies activity IDs, so arrival fitting also runs here.
        return Itinerary.model_validate(
            fit_flexible_arrival(itinerary.model_dump(mode="json"))
        )
    return itinerary


def _verify_route_coverage(
    itinerary: Itinerary,
    failed_tools: list[str],
    issues: list[str],
    messages: list[dict[str, Any]] | None = None,
) -> None:
    """Confirm every declared leg is backed by tool evidence, else mark unconfirmed."""

    issues[:] = [issue for issue in issues if not issue.startswith("route_coverage:")]
    itinerary.unconfirmed = [note for note in itinerary.unconfirmed if not re.fullmatch(
        r"第\d+天 .+→.+ 路线未核验；出发前请按实际开放与交通情况查询。", note,
    )]
    itinerary.transport = [leg for leg in itinerary.transport if not (
        leg.source.kind == "inference" and not leg.source.evidence_id
        and leg.source.note == "系统识别的待查询路段，不是路线查询结果"
    )]
    if messages is not None:
        _demote_mismatched_amap_route_facts(itinerary, messages, issues)
    if messages and explicit_one_way_requested(messages, itinerary):
        req_dest = normalize_place(itinerary.request_summary.destination or "")
        req_orig = normalize_place(itinerary.request_summary.origin or "")
        if req_dest and req_orig:
            itinerary.transport_coverage = [
                row
                for row in itinerary.transport_coverage
                if not (
                    row.kind == "intercity"
                    and row.status != "verified"
                    and not row.evidence_id
                    and normalize_place(row.from_name) == req_dest
                    and normalize_place(row.to_name) == req_orig
                    and not any(
                        normalize_place(leg.from_name) == req_dest
                        and normalize_place(leg.to_name) == req_orig
                        for leg in itinerary.transport
                    )
                )
            ]
    normalize_self_arranged_transfers(itinerary, messages, fit_items=False)
    from agent.itinerary.schedule import _is_rail_mode, _rail_fact_result_is_unique

    sourced_legs = [
        leg
        for parent in itinerary.transport
        for leg in [parent, *parent.route_steps, *parent.alternatives]
        if leg.source.kind == "tool"
    ]
    places_by_name: dict[str, list[MapPlace]] = {}
    places_by_id = {place.id: place for place in itinerary.map_places}
    for place in itinerary.map_places:
        for key in {_normalize_place_name(place.name), _normalize_place_name(place.query_name or "")} - {""}:
            places_by_name.setdefault(key, []).append(place)
    from agent.itinerary.schedule import ordered_route_edges

    ordered_edges, _ = ordered_route_edges(itinerary)
    pending_pairs = {
        (edge.day_index, edge.origin.name, edge.destination.name)
        for edge in ordered_edges if edge.pending_reason
    }
    for required in itinerary.transport_coverage:
        if (required.day_index, required.from_name, required.to_name) in pending_pairs:
            required.status = "pending"
            required.evidence_id = None
            required.reason = "活动成员或访问顺序未能唯一确认。"
            continue
        matching = [
            leg
            for leg in sourced_legs
            if _same_route_endpoint(
                leg.from_name,
                getattr(leg, "from_place_id", None),
                required.from_name,
                places_by_name,
                places_by_id,
            )
            and _same_route_endpoint(
                leg.to_name,
                getattr(leg, "to_place_id", None),
                required.to_name,
                places_by_name,
                places_by_id,
            )
            and (
                getattr(leg, "day_index", None) == required.day_index
                or getattr(leg, "day_index", None) is None
                and (required.kind == "intercity" or len(itinerary.days) == 1)
            )
            and (
                required.kind != "intercity" or not _is_rail_mode(leg.mode)
                or messages is None
                or bool(leg.source.evidence_id and _rail_fact_result_is_unique(
                    leg, messages, leg.source.evidence_id, required.date,
                    itinerary.request_summary.travelers,
                ))
            )
        ]
        if matching:
            required.status = "verified"
            required.mode = matching[0].mode
            required.evidence_id = matching[0].source.evidence_id
            required.reason = None
        elif _self_arranged_leg(itinerary, required):
            arranged = _self_arranged_leg(itinerary, required)
            required.status = "self_arranged"
            required.mode = "self_arranged"
            required.evidence_id = None
            required.departure_window = arranged.departure_window
            required.arrival_deadline = arranged.arrival_deadline
            required.recommended_mode = arranged.recommended_mode
            required.window_scope = arranged.window_scope
            required.reason = arranged.summary
        elif required.status == "verified":
            required.status = "pending"
            required.reason = "路线证据未通过最终核验。"
            required.evidence_id = None

    from agent.itinerary.manual_transfers import (
        disclosed_manual_transfers,
        refresh_manual_transfers,
    )

    refresh_manual_transfers(itinerary, messages)
    if not itinerary.unconfirmed and failed_tools:
        itinerary.unconfirmed = [f"{tool} 数据未能确认" for tool in failed_tools]
        issues.append("存在工具失败但 unconfirmed 为空，已补记")

    mapped_items = len(itinerary.map_places) or sum(
        item.geo is not None for day in itinerary.days for item in day.items
    )
    mapped_routes = sum(
        bool(getattr(leg, "route_geometry", None)) and leg.source.kind == "tool"
        for leg in itinerary.transport
    )
    if itinerary.days and mapped_items == 0 and mapped_routes == 0:
        note = "地图暂不可用：行程地点尚无已核验坐标。"
        if note not in itinerary.unconfirmed:
            itinerary.unconfirmed.append(note)
        issues.append("map_coverage: 没有行程点具有已核验坐标")
    required_legs = _required_local_route_legs(itinerary)
    manual_pairs = {(row["day_index"] + 1, row["from_name"], row["to_name"])
                    for row in disclosed_manual_transfers(itinerary.model_dump(mode="json"))}
    if itinerary.map_places and not itinerary.map_pending:
        required_pairs = {(first, second) for first, second, _ in required_legs}

        def obsolete_duration_note(note: str) -> bool:
            match = re.fullmatch(r"(.+)→(.+) 没有可用于排期校验的已核验路线耗时。", note)
            return bool(match and match.groups() not in required_pairs)

        itinerary.unconfirmed = [note for note in itinerary.unconfirmed if not obsolete_duration_note(note)]
    for origin, destination, day_index in required_legs:
        covered = any(
            leg.source.kind == "tool"
            and _is_local_route_source(leg.source.tool)
            and (day_index - 1, origin, destination) not in pending_pairs
            and _same_route_endpoint(
                leg.from_name, leg.from_place_id, origin, places_by_name, places_by_id,
            )
            and _same_route_endpoint(
                leg.to_name, leg.to_place_id, destination, places_by_name, places_by_id,
            )
            and (
                leg.day_index == day_index - 1
                or leg.day_index is None
                and len(itinerary.days) == 1
            )
            for leg in itinerary.transport
        )
        covered = covered or any(
            row.status == "self_arranged" and row.day_index == day_index - 1
            and row.from_name == origin and row.to_name == destination
            for row in itinerary.transport_coverage
        )
        if not covered:
            note = f"第{day_index}天 {origin}→{destination} 路线未核验；出发前请按实际开放与交通情况查询。"
            if note not in itinerary.unconfirmed:
                itinerary.unconfirmed.append(note)
            issues.append(
                f"route_coverage: 第{day_index}天缺少已核验路线 {origin}→{destination}"
            )
            if (day_index, origin, destination) not in manual_pairs and not any(
                _same_place(leg.from_name, origin)
                and _same_place(leg.to_name, destination)
                for leg in itinerary.transport
            ):
                itinerary.transport.append(
                    _unconfirmed_route_item(origin, destination, day_index)
                )
    if (
        len(itinerary.days) > 1
        and not required_legs
        and not any(
            leg.source.kind == "tool" and _is_local_route_source(leg.source.tool)
            for leg in itinerary.transport
        )
    ):
        note = "多日行程的景点接驳/市内路线尚未纳入已核验交通段；当前交通清单可能只包含城际班次。"
        if note not in itinerary.unconfirmed:
            itinerary.unconfirmed.append(note)
        issues.append("route_coverage: 多日行程没有已核验的市内路线交通段")


def _self_arranged_leg(itinerary: Itinerary, required: TransportCoverage) -> TransportItem | None:
    if required.kind == "intercity":
        return None
    matches = [leg for leg in itinerary.transport
               if leg.status == "self_arranged" and leg.day_index == required.day_index
               and _normalize_place_name(leg.from_name) == _normalize_place_name(required.from_name)
               and _normalize_place_name(leg.to_name) == _normalize_place_name(required.to_name)
               and time_range(leg.departure_window or "")]
    return matches[0] if len(matches) == 1 else None


def _user_requested_duration(item: DayItem, user_texts: list[str], *, all_visits: bool = False) -> bool:
    from agent.itinerary.validation import _contains_title, _fixed_title_variants

    for text in user_texts:
        for clause in re.split(r"[。；;\n]", text):
            if (re.search(r"(?:\d+(?:\.\d+)?|[一二三四五六七八九十两半]+)\s*(?:个)?(?:小时|钟头|分钟|hours?|minutes?|h|min)", clause, re.IGNORECASE)
                    and (_contains_title(clause, _fixed_title_variants(item.title))
                         or all_visits and re.search(r"每个|每处|每一|所有景点|各景点", clause))):
                return True
    return False


def _self_arranged_window(
    itinerary: Itinerary, required: TransportCoverage, messages: list[dict[str, Any]] | None,
) -> tuple[int, int] | None:
    from agent.itinerary.schedule import (
        _is_rail_mode,
        _kind,
        _occupied_minutes,
        _station_key,
        _verified_rail_schedule_fact,
        ordered_item_places,
        ordered_route_edges,
        prior_lodging_departure_edges,
        prior_lodging_rail_departure_edges,
    )

    if not 0 <= required.day_index < len(itinerary.days):
        return None
    day = itinerary.days[required.day_index]
    if required.kind == "local":
        edges, _ = ordered_route_edges(itinerary)
        matching = [edge for edge in edges if edge.day_index == required.day_index
                    and edge.origin.name == required.from_name and edge.destination.name == required.to_name]
        if len(matching) != 1 or matching[0].pending_reason or matching[0].internal:
            if not matching and any(
                d_idx == required.day_index
                and prior_place.name == required.from_name
                and first_sight.name == required.to_name
                for d_idx, prior_place, first_sight in prior_lodging_departure_edges(itinerary)
            ):
                for item in day.items:
                    if _kind(item) in {"stay", "hotel", "lodging"}:
                        continue
                    slot = time_range(item.time_slot)
                    if slot is not None and slot[0] > 7 * 60 + 30:
                        return max(7 * 60 + 30, slot[0] - 60), slot[0]
            return None
        edge = matching[0]
        first = time_range(day.items[edge.from_item_index].time_slot)
        second = time_range(day.items[edge.to_item_index].time_slot)
        if not first or not second:
            return None
        start = first[1]
        for index, item in enumerate(day.items):
            if index in {edge.from_item_index, edge.to_item_index}:
                continue
            slot = time_range(item.time_slot)
            if (slot and _kind(item) not in {"transport", "transit", "commute", "rail", "flight"}
                    and slot[0] < second[0] and slot[1] > first[1]):
                start = max(start, slot[1])
        if start < second[0]:
            return start, second[0]
        following = day.items[edge.to_item_index]
        if (following.fixed_time or following.source.kind not in {"knowledge", "inference"}
                or _occupied_minutes(day.items, edge.from_item_index, edge.to_item_index, second[0], second[1])):
            return None
        from agent.itinerary.validation import _user_supports_fixed_time

        user_texts = [message["content"] for message in messages or []
                      if is_user_request(message) and isinstance(message.get("content"), str)]
        if (_user_supports_fixed_time(following.model_dump(), user_texts)
                or _user_requested_duration(following, user_texts, all_visits=True)):
            return None
        # Flexible sightseeing may share its own window with the handoff; meals stay occupied.
        return (second[0], second[1]) if first[1] <= second[0] else None
    if required.kind not in {"arrival", "departure"}:
        return None
    outbound = required.kind == "departure"
    station = required.to_name if outbound else required.from_name
    trains = [leg for leg in itinerary.transport if _is_rail_mode(leg.mode)
              and leg.day_index in {None, required.day_index}
              and _station_key(leg.from_name if outbound else leg.to_name) == _station_key(station)
              and _verified_rail_schedule_fact(leg, day.date, messages, itinerary.request_summary.travelers, itinerary=itinerary)]
    if len(trains) != 1:
        return None
    train_window = time_range(trains[0].departure_window or "")
    endpoint = required.from_name if outbound else required.to_name
    visits = [(index, time_range(item.time_slot)) for index, item in enumerate(day.items)
              if any(place.name == endpoint for place in ordered_item_places(itinerary, item)[0])]
    if (
        not visits
        and outbound
        and train_window
        and any(
            d_idx == required.day_index
            and prior_place.name == required.from_name
            and station_name == required.to_name
            for d_idx, prior_place, station_name in prior_lodging_rail_departure_edges(
                itinerary
            )
        )
    ):
        return (
            (max(6 * 60, train_window[0] - 90), train_window[0] - 10)
            if train_window[0] - 10 > 6 * 60
            else None
        )
    if len(visits) != 1 or not visits[0][1] or not train_window:
        return None
    item_index, visit = visits[0]
    start, end = (visit[1], train_window[0] - 10) if outbound else (train_window[1], visit[0])
    for index, item in enumerate(day.items):
        interval = time_range(item.time_slot)
        if (not interval or index == item_index or item.kind.casefold() in
                {"transport", "transit", "commute", "rail", "flight", "arrival", "departure"}):
            continue
        if outbound and index > item_index and interval[0] < train_window[0]:
            start = max(start, interval[1])
        elif not outbound and index < item_index and interval[1] > train_window[1]:
            end = min(end, interval[0])
    return (start, end) if 0 <= start < end < 1440 else None


def discard_stale_generated_transfer_windows(
    previous: Itinerary, revised: Itinerary, messages: list[dict[str, Any]] | None,
) -> bool:
    """Invalidate inherited planning windows before the revised draft is checked."""
    from agent.itinerary.locks import has_explicit_lock, is_time_locked
    from agent.itinerary.schedule import route_schedule_check
    from agent.itinerary.validation import _user_supports_fixed_time

    changed_days = {index for index, (before, after) in enumerate(zip(previous.days, revised.days))
                    if before.items != after.items}
    inherited = {leg.leg_id: leg for leg in previous.transport if leg.leg_id}
    user_texts = [message["content"] for message in messages or []
                  if is_user_request(message) and isinstance(message.get("content"), str)]
    eligible = {}
    for index, leg in enumerate(revised.transport):
        if (leg.day_index not in changed_days or leg.status != "self_arranged"
                or leg.source.kind != "inference" or leg.source.tool or leg.source.evidence_id
                or leg.source.note != _GENERATED_TRANSFER_NOTE or leg != inherited.get(leg.leg_id)
                or re.search(r"用户|自选", leg.summary) or has_explicit_lock(leg.summary)):
            continue
        endpoints = [DayItem(title=name, time_slot=leg.departure_window or "", source=leg.source)
                     for name in (leg.from_name, leg.to_name)]
        if not any(_user_supports_fixed_time(item.model_dump(), user_texts)
                   or _user_requested_duration(item, user_texts) for item in endpoints):
            eligible[f"/transport/{index}/departure_window"] = index
    if not eligible:
        return False
    conflicts, _ = route_schedule_check(revised.model_copy(deep=True), messages=messages)
    stale = {eligible[row["path"]] for row in conflicts
             if row["code"] == "self_arranged_window_conflict" and row["path"] in eligible}
    if not stale:
        return False

    stale_ids = {revised.transport[index].leg_id for index in stale}
    for index in stale:
        leg = revised.transport[index]
        shared_note = _shared_transfer_note(leg.from_name, leg.to_name)
        for item in revised.days[leg.day_index].items:
            if not item.tips or is_time_locked(item.model_dump()):
                continue
            if item.tips == leg.summary and item.transfer_status == "self_arranged":
                item.tips = None
                item.transfer_status = None
            elif shared_note in item.tips:
                item.tips = item.tips.replace(shared_note, "").strip() or None
    revised.transport = [leg for index, leg in enumerate(revised.transport) if index not in stale]
    revised.transport_coverage = [row for row in revised.transport_coverage
                                  if row.status != "self_arranged" or row.id not in stale_ids]
    return True


def _shared_transfer_note(origin: str, destination: str) -> str:
    return f"本时段与{origin}→{destination}的自行衔接共享，包含接驳与游览，不代表已游览满原窗口时长。"


def discard_placeholder_transfers(itinerary: Itinerary, messages: list[dict[str, Any]]) -> bool:
    """Remove inferred local legs whose endpoints are schedule labels."""
    from agent.itinerary.budget_provenance import invalidate_inactive_route_costs
    from agent.itinerary.locks import is_time_locked
    from agent.itinerary.schedule import _is_intercity_mode, required_transport
    from agent.itinerary.validation import _user_supports_fixed_time

    user_texts = [message["content"] for message in messages
                  if is_user_request(message) and isinstance(message.get("content"), str)]
    kept, discarded = [], []
    for leg in itinerary.transport:
        names = (leg.from_name, leg.to_name)
        records = [leg, *leg.route_steps, *leg.alternatives]
        if (
            not any(is_placeholder_route_endpoint(name) for name in names)
            or any(_is_intercity_mode(record.mode) or record.source.kind == "tool"
                   or record.source.evidence_id or is_time_locked(record.model_dump()) for record in records)
        ):
            kept.append(leg)
            continue
        endpoints = [DayItem(title=name, time_slot=leg.departure_window or "", source=leg.source)
                     for name in names]
        if any(_user_supports_fixed_time(item.model_dump(), user_texts)
               or _user_requested_duration(item, user_texts) for item in endpoints):
            kept.append(leg)
        else:
            discarded.append(leg)
    if not discarded:
        return False

    itinerary.transport = kept
    for leg in discarded:
        if leg.day_index is None or not 0 <= leg.day_index < len(itinerary.days):
            continue
        note = _shared_transfer_note(leg.from_name, leg.to_name)
        for item in itinerary.days[leg.day_index].items:
            if not item.tips or is_time_locked(item.model_dump()):
                continue
            if item.transfer_status == "self_arranged" and item.tips == leg.summary:
                item.tips = None
                item.transfer_status = None
            elif note in item.tips:
                item.tips = item.tips.replace(note, "").strip() or None
                item.transfer_status = None
    itinerary.transport_coverage = required_transport(itinerary)
    invalidate_inactive_route_costs(itinerary, discarded, messages)
    return True


def normalize_self_arranged_transfers(
    itinerary: Itinerary, messages: list[dict[str, Any]] | None = None, *, fit_items: bool = True,
) -> None:
    """Close only named local gaps; available time is never a route duration fact."""
    from agent.itinerary.locks import has_explicit_lock
    from agent.itinerary.schedule import _is_intercity_mode, required_transport
    from agent.itinerary.validation import _user_supports_fixed_time

    current = {(row.day_index, _normalize_place_name(row.from_name), _normalize_place_name(row.to_name))
               for row in required_transport(itinerary) if row.kind != "intercity"}
    user_texts = [message["content"] for message in messages or []
                  if is_user_request(message) and isinstance(message.get("content"), str)]
    retained = []
    for leg in itinerary.transport:
        orphan = (leg.day_index, _normalize_place_name(leg.from_name), _normalize_place_name(leg.to_name)) not in current
        if (leg.status == "self_arranged" and orphan
                and leg.source.kind == "inference" and not leg.source.evidence_id
                and not leg.source.tool
                and not re.search(r"用户|自选", f"{leg.source.note or ''} {leg.summary}")
                and not has_explicit_lock(f"{leg.source.note or ''} {leg.summary}")):
            endpoints = [DayItem(title=name, time_slot=leg.departure_window or "", source=leg.source)
                         for name in (leg.from_name, leg.to_name)]
            explicit_window = any(_user_supports_fixed_time(item.model_dump(), user_texts) for item in endpoints)
            paired_clauses = [clause for text in user_texts for clause in re.split(r"[。；;\n]", text)
                              if all(_normalize_place_name(item.title) in _normalize_place_name(clause)
                                     for item in endpoints)]
            if not explicit_window and not _user_requested_duration(endpoints[0], paired_clauses):
                continue
        retained.append(leg)
    removed_orphan = len(retained) != len(itinerary.transport)
    itinerary.transport = retained
    if removed_orphan or not itinerary.transport_coverage:
        itinerary.transport_coverage = required_transport(itinerary)
    places_by_id = {place.id: place for place in itinerary.map_places}
    places_by_name: dict[str, list[MapPlace]] = {}
    for place in itinerary.map_places:
        for key in {_normalize_place_name(place.name), _normalize_place_name(place.query_name or "")} - {""}:
            places_by_name.setdefault(key, []).append(place)
    for required in itinerary.transport_coverage:
        if required.kind == "intercity" or required.status == "not_required":
            continue
        existing = [leg for leg in itinerary.transport
                    if leg.day_index in {required.day_index, None} and (
                        _normalize_place_name(leg.from_name) == _normalize_place_name(required.from_name)
                        and _normalize_place_name(leg.to_name) == _normalize_place_name(required.to_name)
                        or _same_route_endpoint(leg.from_name, leg.from_place_id, required.from_name, places_by_name, places_by_id)
                        and _same_route_endpoint(leg.to_name, leg.to_place_id, required.to_name, places_by_name, places_by_id))]
        if any(_is_intercity_mode(leg.mode)
               or re.search(r"暂不作为已核验依据|路线查询端点.*不匹配", leg.source.note or "") for leg in existing):
            continue
        window = _self_arranged_window(itinerary, required, messages)
        # Keep all route evidence; only excess inferred station allocation may shrink.
        if any(leg.source.kind == "tool" or any(step.source.kind == "tool"
               for step in [*leg.route_steps, *leg.alternatives]) for leg in existing):
            known = [leg for leg in existing if leg.source.kind == "tool" and leg.duration_min and leg.duration_min > 0]
            selected = [leg for leg in known if required.status == "verified" and required.evidence_id
                        and leg.source.evidence_id == required.evidence_id]
            if len(selected) == 1:
                for leg in existing:
                    if (leg.status != "self_arranged"
                            or leg.source.kind != "inference" or leg.source.evidence_id
                            or leg.source.tool
                            or re.search(r"用户|自选", f"{leg.source.note or ''} {leg.summary}")
                            or has_explicit_lock(f"{leg.source.note or ''} {leg.summary}")):
                        continue
                    endpoints = [DayItem(title=name, time_slot=leg.departure_window or "", source=leg.source)
                                 for name in (leg.from_name, leg.to_name)]
                    locked = any(_user_supports_fixed_time(item.model_dump(), user_texts)
                                 or _user_requested_duration(item, user_texts) for item in endpoints)
                    if not locked:
                        itinerary.transport.remove(leg)
            if fit_items and required.kind == "departure" and window and len(known) == 1:
                end = window[1]
                note = f"回站预留窗口须在{end // 60:02d}:{end % 60:02d}前到站，保留真实发车前10分钟；已核验路线耗时{known[0].duration_min}分钟保持不变。"
                _fit_allocated_transfer_items(itinerary, required, window, note, known[0].duration_min, messages)
            continue
        if not window:
            for leg in existing:
                if leg.status == "self_arranged":
                    leg.status = "pending"
            if required.status == "self_arranged":
                required.status = "pending"
                required.reason = "自行衔接的可用时间窗口待确认。"
            continue
        start, end = window
        def clock(value: int) -> str:
            return f"{value // 60:02d}:{value % 60:02d}"
        available = f"{clock(start)}-{clock(end)}"
        deadline = clock(end) if required.kind == "departure" else None
        summary = f"自行衔接：{required.from_name}→{required.to_name}；可用窗口{available}。"
        if deadline:
            summary += f"到站截止{deadline}，距已核验发车至少10分钟。"
        summary += "窗口是预留安排，不代表已核验耗时；方式、路线、费用及步行距离由出行者确认。"
        shared = None
        if required.kind == "local":
            from agent.itinerary.schedule import ordered_route_edges

            edges, _ = ordered_route_edges(itinerary)
            shared = next((itinerary.days[edge.day_index].items[edge.to_item_index] for edge in edges
                           if edge.day_index == required.day_index and edge.origin.name == required.from_name
                           and edge.destination.name == required.to_name and end > time_range(
                               itinerary.days[edge.day_index].items[edge.to_item_index].time_slot)[0]), None)
            if shared:
                shared_note = _shared_transfer_note(required.from_name, required.to_name)
                summary += shared_note
                if shared_note not in (shared.tips or ""):
                    shared.tips = ((shared.tips or "") + " " + shared_note).strip()
        arranged = TransportItem(
            status="self_arranged", leg_id=required.id, mode="self_arranged",
            from_name=required.from_name, to_name=required.to_name,
            day_index=required.day_index, departure_window=available,
            arrival_deadline=deadline, recommended_mode=next((leg.recommended_mode or _LOCAL_TRANSPORT_MODE_LABELS[leg.mode]
                for leg in existing if leg.recommended_mode or leg.mode in _LOCAL_TRANSPORT_MODE_LABELS),
                _LOCAL_TRANSPORT_MODE_LABELS.get(required.mode, "公共交通或出租车")), summary=summary,
            window_scope="shared_activity" if shared else "transfer",
            source=Source(kind="inference", confidence=0.6, note=_GENERATED_TRANSFER_NOTE),
        )
        itinerary.transport = [leg for leg in itinerary.transport if leg not in existing]
        itinerary.transport.append(arranged)
        required.status = "self_arranged"
        required.evidence_id = None
        required.departure_window = available
        required.arrival_deadline = deadline
        required.recommended_mode = arranged.recommended_mode
        required.reason = summary
        required.window_scope = arranged.window_scope
        if fit_items:
            _fit_allocated_transfer_items(itinerary, required, window, summary, messages=messages)


def normalize_station_transfer_endpoints(itinerary: Itinerary) -> bool:
    """Use a verified return station for a generated manual transfer endpoint.

    The model may copy a whole rail phrase (``杭州东站出发至上海松江站``)
    into a manual-transfer endpoint. Normalize the leg and the generated
    station activity together, so the next coverage pass does not recreate the
    old endpoint from the activity title.
    """
    trains = [
        leg for leg in itinerary.transport
        if leg.status != "self_arranged"
        and leg.source.kind == "tool"
        and leg.source.tool == "rail__get-tickets"
        and leg.departure_window
        and leg.from_name
    ]
    if not trains:
        return False
    corrections: list[tuple[int | None, str, str]] = []
    changed = False
    for leg in itinerary.transport:
        if leg.status != "self_arranged" or leg.source.kind == "tool":
            continue
        if not re.search(r"出发至|返程|回程", leg.to_name):
            continue
        matches = [train for train in trains if train.from_name in leg.to_name]
        if len(matches) == 1:
            expected = matches[0].from_name
            previous = leg.to_name
            if previous != expected:
                leg.to_name = expected
                corrections.append((leg.day_index, previous, expected))
                changed = True

    if not corrections:
        return changed

    # Keep the already-built coverage rows aligned until the next full
    # required_transport pass. This prevents a corrected leg from being
    # treated as an orphan and silently re-created with the stale title.
    for row in itinerary.transport_coverage:
        for day_index, previous, expected in corrections:
            if row.day_index != day_index:
                continue
            if row.to_name == previous:
                row.to_name = expected
            if row.from_name == previous:
                row.from_name = expected

    # Generated rail activity titles are also parsed as route endpoints. Keep
    # the train station visible while making the endpoint unambiguous.
    for day in itinerary.days:
        for item in day.items:
            if item.source.kind == "tool" or not re.search(r"出发至|返程|回程", item.title):
                continue
            for day_index, previous, expected in corrections:
                if day_index is None or not 0 <= day_index < len(itinerary.days) \
                        or day.date != itinerary.days[day_index].date:
                    continue
                if previous in item.title:
                    item.title = f"{expected}（返程）"
                    changed = True
                    break
    return changed


def _fit_allocated_transfer_items(
    itinerary: Itinerary, required: TransportCoverage, window: tuple[int, int], summary: str,
    known_duration: int = 0, messages: list[dict[str, Any]] | None = None,
) -> None:
    from agent.itinerary.validation import _user_supports_fixed_time

    user_texts = [message["content"] for message in messages or []
                  if is_user_request(message) and isinstance(message.get("content"), str)]
    start, end = window
    for item in itinerary.days[required.day_index].items:
        slot = time_range(item.time_slot)
        if (not slot or item.fixed_time or item.source.kind == "tool"
                or _user_supports_fixed_time(item.model_dump(), user_texts)
                or _user_requested_duration(item, user_texts)
                or item.kind.casefold() not in {"transport", "transit", "commute"}):
            continue
        title = _normalize_place_name(item.title)
        endpoints = [_normalize_place_name(required.from_name), _normalize_place_name(required.to_name)]
        matches = all(endpoint in title for endpoint in endpoints)
        if required.kind in {"arrival", "departure"}:
            matches = endpoints[1 if required.kind == "departure" else 0] in title
        item_start, item_end = max(start, slot[0]), min(end, slot[1])
        if not matches or item_start >= item_end or item_end - item_start < known_duration:
            continue
        item.time_slot = f"{item_start // 60:02d}:{item_start % 60:02d}-{item_end // 60:02d}:{item_end % 60:02d}"
        item.duration_min = item_end - item_start
        item.transfer_status = "self_arranged"
        item.tips = summary


def _attach_verified_route_geometry(
    itinerary: Itinerary,
    tool_results: dict[str, list[str]],
    messages: list[dict[str, Any]] | None = None,
) -> None:
    """Attach map geometry only from a route candidate that passed source validation."""
    for transport in itinerary.transport:
        if (
            transport.source.kind != "tool"
            or transport.source.tool != "data__amap_route"
        ):
            continue
        if messages is not None and not _amap_route_call_matches_endpoints(
            transport, itinerary, messages
        ):
            continue
        evidence_results = tool_results
        if transport.source.evidence_id and messages is not None:
            evidence_results, _ = _tool_context(
                [
                    message
                    for message in messages
                    if message.get("tool_call_id") == transport.source.evidence_id
                ]
            )
        for result in evidence_results.get("data__amap_route", []):
            data = _amap_route_data(result)
            if data is None:
                continue
            for route in data["routes"]:
                if not isinstance(route, dict) or not isinstance(
                    route.get("geometry"), str
                ):
                    continue
                candidate = json.dumps(
                    {"mode": data.get("mode"), "routes": [route]}, ensure_ascii=False
                )
                if _amap_evidence(transport, candidate):
                    transport.route_geometry = route["geometry"]
                    break
            if transport.route_geometry:
                break


def _demote_inconsistent_amap_route_facts(itinerary: Itinerary, issues: list[str]) -> bool:
    """Keep implausible route results as pending instead of verified coverage."""
    from agent.itinerary.schedule import route_schedule_check

    conflicts, _ = route_schedule_check(itinerary)
    changed = False
    for conflict in conflicts:
        if conflict.get("code") != "route_distance_inconsistent":
            continue
        match = re.fullmatch(r"/transport/(\d+)/distance_km", str(conflict.get("path") or ""))
        if match is None:
            continue
        index = int(match[1])
        if index >= len(itinerary.transport):
            continue
        parent = itinerary.transport[index]
        evidence_id = parent.source.evidence_id
        if parent.source.kind != "tool" or parent.source.tool != "data__amap_route" or not evidence_id:
            continue
        note = conflict["message"] + " 该路线及其时间、距离和费用暂不作为已核验依据。"
        _demote_amap_fact(parent, note)
        parent.route_geometry = None
        parent.duration_min = None
        parent.distance_km = None
        parent.fare_cny = None
        parent.summary = "该路线与地点坐标不一致，具体接驳待核验。"
        for step in [*parent.route_steps, *parent.alternatives]:
            _demote_amap_fact(step, note)
            step.from_name = parent.from_name
            step.to_name = parent.to_name
            step.time_window = None
            step.route_name = None
            step.duration_min = None
            step.walk_min = None
            step.fare_cny = None
            step.instruction = "路线与地点坐标不一致，具体接驳请重新查询确认。"
        for day in itinerary.days:
            for item in day.items:
                if (
                    item.kind == "transport" and item.source.kind == "tool"
                    and item.source.tool == "data__amap_route"
                    and item.source.evidence_id == evidence_id
                ):
                    item.source.kind = "knowledge"
                    item.source.tool = None
                    item.source.evidence_id = None
                    item.source.confidence = min(item.source.confidence, 0.6)
                    item.source.note = note
                    item.tips = "该路线待核验；此时段仅为接驳预留。"
        if note not in itinerary.unconfirmed:
            itinerary.unconfirmed.append(note)
        issues.append(f"route_fact_unverified: transport[{index}]")
        changed = True
    return changed


def _demote_mismatched_amap_route_facts(
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
    issues: list[str],
) -> None:
    for parent_index, parent in enumerate(itinerary.transport):
        if (
            parent.source.kind == "tool"
            and parent.source.tool == "data__amap_route"
            and not _amap_route_call_matches_endpoints(parent, itinerary, messages)
        ):
            _demote_amap_fact(parent, "路线查询端点与此交通段不匹配；该段待核验。")
            parent.route_geometry = None
            parent.duration_min = None
            parent.distance_km = None
            parent.fare_cny = None
            parent.summary = "此交通段未能绑定到对应起终点的地图路线，待核验。"
            issues.append(f"route_fact_unverified: transport[{parent_index}]")
            note = f"{parent.from_name}→{parent.to_name} 的路线未能绑定到同一方向的地图查询，待核验。"
            if note not in itinerary.unconfirmed:
                itinerary.unconfirmed.append(note)
        for collection_name in ("route_steps", "alternatives"):
            for step_index, step in enumerate(getattr(parent, collection_name)):
                if (
                    step.source.kind != "tool"
                    or step.source.tool != "data__amap_route"
                    or _amap_route_call_matches_endpoints(step, itinerary, messages)
                    or _amap_route_step_is_listed_in_parent_result(
                        parent, step, itinerary, messages
                    )
                ):
                    continue
                _demote_amap_fact(step, "路线查询端点与此步骤不匹配；该步骤待核验。")
                step.route_name = None
                step.duration_min = None
                step.walk_min = None
                step.fare_cny = None
                step.instruction = "此步骤未能绑定到对应起终点的地图路线，待核验。"
                path = f"transport[{parent_index}].{collection_name}[{step_index}]"
                issues.append(f"route_fact_unverified: {path}")
                note = f"{step.from_name}→{step.to_name} 的路线步骤未能绑定到同一方向的地图查询，待核验。"
                if note not in itinerary.unconfirmed:
                    itinerary.unconfirmed.append(note)


def _demote_amap_fact(fact: TransportItem | TransportStep, note: str) -> None:
    fact.source.kind = "knowledge"
    fact.source.tool = None
    fact.source.evidence_id = None
    fact.source.confidence = min(fact.source.confidence, 0.6)
    fact.source.note = note


def _amap_route_call_matches_endpoints(
    fact: TransportItem | TransportStep,
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
) -> bool:
    evidence_id = fact.source.evidence_id
    if not evidence_id:
        return False
    matching_calls = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if call.get("id") == evidence_id:
                matching_calls.append((function.get("name"), function.get("arguments")))
    if len(matching_calls) != 1 or matching_calls[0][0] != "data__amap_route":
        return False
    arguments = matching_calls[0][1]
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return False
    if not isinstance(arguments, dict):
        return False
    matching_results = []
    for message in messages:
        if message.get("role") != "tool" or message.get("tool_call_id") != evidence_id:
            continue
        try:
            envelope = json.loads(message.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            return False
        matching_results.append(envelope)
    if (
        len(matching_results) != 1
        or not isinstance(matching_results[0], dict)
        or not matching_results[0].get("ok")
        or matching_results[0].get("tool") != "data__amap_route"
    ):
        return False

    start = _unique_route_place(itinerary, fact.from_name, getattr(fact, "from_place_id", None))
    end = _unique_route_place(itinerary, fact.to_name, getattr(fact, "to_place_id", None))
    if not start or not end:
        return False
    requested_start = _route_coordinate(arguments.get("origin"))
    requested_end = _route_coordinate(arguments.get("destination"))
    if requested_start is None or requested_end is None:
        return False
    if not (
        _coordinates_within_meters(requested_start, (start.geo.lng, start.geo.lat), 5)
        and _coordinates_within_meters(requested_end, (end.geo.lng, end.geo.lat), 5)
    ):
        return False
    # 湖泊/景区这类面状地点只有一个质心坐标，步行路线会被吸附到最近的岸边道路。
    # 吸附后返回的距离可能只覆盖了岸上的一小段，却仍挂在原地点名下；若不核对
    # 折线首尾，模型可以把 311 米写成 640 米来绕开"距离短于直线距离"的检查。
    return _route_geometry_matches_requested_endpoints(
        matching_results[0], requested_start, requested_end
    )


_ROUTE_ENDPOINT_DRIFT_FLOOR_M = 200.0
_ROUTE_ENDPOINT_DRIFT_RATIO = 0.3


def _route_geometry_matches_requested_endpoints(
    envelope: dict[str, Any],
    requested_start: tuple[float, float],
    requested_end: tuple[float, float],
) -> bool:
    """Reject a route whose polyline was snapped far away from the queried points."""
    data = envelope.get("data")
    if not isinstance(data, dict):
        return True
    routes = data.get("routes")
    if not isinstance(routes, list) or not routes or not isinstance(routes[0], dict):
        return True
    route = routes[0]
    geometry = route.get("geometry")
    if not isinstance(geometry, str):
        return True
    points = [
        coordinate
        for coordinate in (_route_coordinate(part) for part in geometry.split(";"))
        if coordinate is not None
    ]
    if len(points) < 2:
        return True
    try:
        route_m = float(route.get("distance_m"))
    except (TypeError, ValueError):
        route_m = 0.0
    if not math.isfinite(route_m) or route_m <= 0:
        route_m = 0.0
    tolerance = max(
        _ROUTE_ENDPOINT_DRIFT_FLOOR_M, route_m * _ROUTE_ENDPOINT_DRIFT_RATIO
    )
    return _coordinates_within_meters(
        requested_start, points[0], tolerance
    ) and _coordinates_within_meters(requested_end, points[-1], tolerance)


def _amap_route_step_is_listed_in_parent_result(
    parent: TransportItem,
    step: TransportStep,
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
) -> bool:
    """Accept a transit sub-step only when the verified parent result lists it."""
    evidence_id = parent.source.evidence_id
    if (
        parent.source.kind != "tool"
        or parent.source.tool != "data__amap_route"
        or not evidence_id
        or step.source.tool != "data__amap_route"
        or step.source.evidence_id != evidence_id
        or not _amap_route_call_matches_endpoints(parent, itinerary, messages)
    ):
        return False

    matching_results = [
        message for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id") == evidence_id
    ]
    if len(matching_results) != 1:
        return False
    try:
        envelope = json.loads(matching_results[0].get("content", ""))
    except (TypeError, json.JSONDecodeError):
        return False
    if (
        not isinstance(envelope, dict)
        or not envelope.get("ok")
        or envelope.get("tool") != "data__amap_route"
    ):
        return False
    successful, failed = _tool_context(matching_results)
    if "data__amap_route" in failed:
        return False
    route_results = [
        data
        for result in successful.get("data__amap_route", [])
        if (data := _amap_route_data(result)) is not None
    ]
    if not route_results:
        return False

    claimed_name = step.route_name or ""
    claimed_lines = set(re.findall(
        r"(?:地铁)?(?:\d+|[一二三四五六七八九十]+)(?:号线|路)",
        claimed_name,
    ))
    if not claimed_name:
        return False
    from_key = _normalize_place_name(step.from_name)
    to_key = _normalize_place_name(step.to_name)
    for route_data in route_results:
        for route in route_data["routes"]:
            if not isinstance(route, dict):
                continue
            for segment in route.get("segments") or []:
                if not isinstance(segment, dict):
                    continue
                bus = segment.get("bus")
                buslines = segment.get("buslines") or (
                    bus.get("buslines") if isinstance(bus, dict) else []
                ) or []
                for busline in buslines:
                    if not isinstance(busline, dict):
                        continue
                    returned_name = str(busline.get("name") or "")
                    returned_lines = set(re.findall(
                        r"(?:地铁)?(?:\d+|[一二三四五六七八九十]+)(?:号线|路)",
                        returned_name,
                    ))
                    route_name_matches = (
                        bool(claimed_lines.intersection(returned_lines))
                        or _normalize_place_name(claimed_name)
                        == _normalize_place_name(returned_name)
                    )
                    if not route_name_matches:
                        continue
                    if (
                        _normalize_place_name(str(busline.get("departure_stop") or "")) != from_key
                        or _normalize_place_name(str(busline.get("arrival_stop") or "")) != to_key
                    ):
                        continue
                    isolated_result = json.dumps(
                        {
                            "mode": route_data.get("mode"),
                            "routes": [{"segments": [{"buslines": [busline]}]}],
                        },
                        ensure_ascii=False,
                    )
                    if _amap_evidence(step, isolated_result):
                        return True
    return False


def _unique_route_place(
    itinerary: Itinerary, name: str, place_id: str | None
) -> MapPlace | None:
    key = _normalize_place_name(name)
    if place_id:
        place = next((item for item in itinerary.map_places if item.id == place_id), None)
        if place and key in {
            _normalize_place_name(place.name),
            _normalize_place_name(place.query_name or ""),
        }:
            return place
        return None
    candidates = [
        place for place in itinerary.map_places
        if key in {
            _normalize_place_name(place.name),
            _normalize_place_name(place.query_name or ""),
        }
    ]
    return candidates[0] if len(candidates) == 1 else None


def _route_coordinate(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, str):
        return None
    parts = value.split(",")
    if len(parts) != 2:
        return None
    try:
        longitude, latitude = (float(part) for part in parts)
    except ValueError:
        return None
    if (
        not math.isfinite(longitude)
        or not math.isfinite(latitude)
        or not -180 <= longitude <= 180
        or not -90 <= latitude <= 90
    ):
        return None
    return longitude, latitude


def _coordinates_within_meters(
    left: tuple[float, float], right: tuple[float, float], tolerance_m: float
) -> bool:
    left_lng, left_lat = map(math.radians, left)
    right_lng, right_lat = map(math.radians, right)
    delta_lat = right_lat - left_lat
    delta_lng = right_lng - left_lng
    haversine = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(left_lat) * math.cos(right_lat) * math.sin(delta_lng / 2) ** 2
    )
    distance_m = 6_371_000 * 2 * math.asin(math.sqrt(min(1.0, haversine)))
    return distance_m <= tolerance_m


def _attach_verified_geocodes(
    itinerary: Itinerary, messages: list[dict[str, Any]]
) -> None:
    from agent.maps.places import attach_map_places

    attach_map_places(itinerary, messages)


def _is_local_route_source(tool: str | None) -> bool:
    return tool in {
        "data__amap_route",
        "osm__routeDistance",
        "osm__route_details",
        "osm__distance_matrix",
        "osm__optimize_trip",
    }


def _required_local_route_legs(itinerary: Itinerary) -> list[tuple[str, str, int]]:
    from agent.itinerary.schedule import (
        ordered_route_edges,
        prior_lodging_departure_edges,
    )

    legs: list[tuple[str, str, int]] = []
    for day_index, prior_place, first_sight in prior_lodging_departure_edges(itinerary):
        legs.append((prior_place.name, first_sight.name, day_index + 1))
    edges, _ = ordered_route_edges(itinerary)
    for edge in edges:
        leg = (edge.origin.name, edge.destination.name, edge.day_index + 1)
        if leg not in legs:
            legs.append(leg)
    return legs


def _same_place_name(left: str, right: str) -> bool:
    left_key, right_key = _normalize_place_name(left), _normalize_place_name(right)
    return bool(left_key and left_key == right_key)


def _same_place(left: str, right: str) -> bool:
    left_key, right_key = _normalize_place_name(left), _normalize_place_name(right)
    return bool(
        left_key and right_key and (left_key in right_key or right_key in left_key)
    )


def _same_route_endpoint(
    leg_name: str,
    leg_place_id: str | None,
    required_name: str,
    places_by_name: dict[str, list[MapPlace]],
    places_by_id: dict[str, MapPlace],
) -> bool:
    """Match route endpoints by unique place identity or exact normalized name."""
    required_key = _normalize_place_name(required_name)
    leg_key = _normalize_place_name(leg_name)
    if leg_place_id:
        leg_place = places_by_id.get(leg_place_id)
        required_place = resolve_unique_place_endpoint(
            required_name, places_by_id.values()
        )
        if not leg_place or not required_place or leg_place.id != required_place.id:
            return False
        return bool(_endpoint_name_keys(leg_name).intersection(
            _endpoint_name_keys(leg_place.name)
            | _endpoint_name_keys(leg_place.query_name or "")
        ))
    return bool(
        required_key
        and len(places_by_name.get(required_key, [])) <= 1
        and (
            required_key == leg_key
            or place_matches(leg_name, required_name)
        )
    )


def _endpoint_name_keys(name: str) -> set[str]:
    key = _normalize_place_name(name)
    bare = re.sub(r"(?:历史街区|风景名胜区|景区)$", "", key)
    return {value for value in (key, bare) if len(value) >= 2}


def _unconfirmed_route_item(
    origin: str, destination: str, day_index: int
) -> TransportItem:
    source = {
        "kind": "inference",
        "confidence": 0.2,
        "note": "系统识别的待查询路段，不是路线查询结果",
    }
    step = TransportStep(
        mode="待核验",
        from_name=origin,
        to_name=destination,
        instruction="出发前使用地图服务查询本段路线、交通方式和耗时；当前没有已核验数据。",
        source=source,
    )
    alternative = TransportStep(
        mode="待核验",
        from_name=origin,
        to_name=destination,
        instruction="路线未查询，暂不能提供有依据的备选方式；请按当天交通情况确认。",
        source=source,
    )
    return TransportItem(
        mode="待核验",
        from_name=origin,
        to_name=destination,
        summary="此段路线尚未查询，交通方式、耗时、距离与费用均待确认。",
        day_index=day_index - 1,
        departure_window="按当天行程安排确定",
        route_steps=[step],
        alternatives=[alternative],
        source=source,
    )


def _normalize_place_name(value: str) -> str:
    return re.sub(r"[\W_]+", "", value, flags=re.UNICODE).casefold()
