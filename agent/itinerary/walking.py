"""Evidence-backed daily walking-distance ledger."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from itertools import pairwise
from typing import Any

from agent.itinerary.evidence import _rail_query_matches_scope, _rail_result_rows
from agent.itinerary.schedule import _is_intercity_mode
from agent.maps.places import (
    activity_lodging_returns,
    activity_places,
    is_non_visit_action,
    normalize_place,
)
from agent.planning.intent import itinerary_cities, parse_intent
from agent.planning.messages import is_user_request
from agent.schemas import (
    DailyWalkingCoverage,
    DayItem,
    Itinerary,
    MapPlace,
    WalkingSegment,
)

_RAIL_MODES = {"rail", "train", "高铁", "铁路", "火车"}
_WALKING_TERMS = {"walk", "walking", "步行"}
_TRANSIT_TERMS = {"transit", "bus", "subway", "公交", "地铁", "公共交通"}
_DRIVING_TERMS = {"drive", "driving", "taxi", "驾车", "出租车"}
_NON_SCENIC_ITEM_KINDS = {"meal", "rest", "break", "stay", "hotel", "lodging"}
_NON_SCENIC_ITEM_TITLE = re.compile(r"^(?:早餐|午餐|晚餐|用餐|餐饮|休息|午休|休整|自由活动)")


@dataclass(frozen=True, slots=True)
class _Node:
    name: str
    place: MapPlace | None
    kind: str


@dataclass(frozen=True, slots=True)
class _SelectedLeg:
    index: int
    day_index: int | None
    duplicate_day_assignment: bool
    ambiguous_execution: bool = False
    member_indexes: tuple[int, ...] = ()
    unresolved_execution: bool = False


@dataclass(frozen=True, slots=True)
class _StationEvent:
    day_index: int
    station: str
    direction: str
    position: str | None
    boundary: str | None = None
    execution_id: str = ""
    verified: bool = False
    pending_reason: str | None = None


def route_walking_distance_m(data: Any, *, route_index: int) -> int | None:
    """Return the chosen AMap candidate's walking metres, never its alternatives."""
    if isinstance(route_index, bool) or not isinstance(route_index, int) or route_index < 0:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("routes"), list):
        return None
    routes = data["routes"]
    if route_index >= len(routes) or not isinstance(routes[route_index], dict):
        return None
    mode = _mode(data.get("mode"))
    route = routes[route_index]
    field = "distance_m" if mode == "walking" else "walking_distance_m" if mode == "transit" else None
    if field is None:
        return None
    raw = route.get(field)
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        value = Decimal(str(raw))
    except (InvalidOperation, ValueError):
        return None
    if not value.is_finite() or value < 0 or value != value.to_integral_value():
        return None
    return int(value)


def build_daily_walking_coverage(
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
    *,
    limit_m: float,
) -> list[DailyWalkingCoverage]:
    """Rebuild daily walking coverage from the selected plan and current tool messages."""
    if isinstance(limit_m, bool) or not isinstance(limit_m, (int, float)):
        raise TypeError("walking limit must be a finite non-negative number of metres")
    if not math.isfinite(float(limit_m)) or limit_m < 0:
        raise ValueError("walking limit must be a finite non-negative number of metres")

    day_city_keys, allowed_city_keys, valid_rail_pairs, is_multi_city_or_transfer = (
        _walking_route_context(itinerary, messages)
    )
    verified_places, place_city_by_id = _verified_geocoded_places_with_cities(
        itinerary,
        messages,
        allowed_city_keys=allowed_city_keys if is_multi_city_or_transfer else None,
    )
    itinerary = itinerary.model_copy(update={"map_places": verified_places})
    day_segments: list[list[WalkingSegment]] = [[] for _ in itinerary.days]
    selected_legs = _selected_local_legs(itinerary)
    consumed: set[int] = set()
    rail_stations = _rail_station_events(
        itinerary,
        messages,
        day_city_keys=day_city_keys,
        valid_city_pairs=valid_rail_pairs,
        is_multi_city_or_transfer=is_multi_city_or_transfer,
    )
    pre_rail_nodes_by_day: list[list[_Node]] = [[] for _ in itinerary.days]
    nodes_by_day: list[list[_Node]] = [[] for _ in itinerary.days]
    start_anchored: set[int] = set()
    end_anchored: set[int] = set()
    from agent.itinerary.constraints import _latest_lodging_intent

    user_texts = [
        message["content"]
        for message in messages
        if is_user_request(message)
        and isinstance(message.get("content"), str)
        and not message["content"].startswith(("【局部修正任务】", "当前待修正草稿（"))
    ]
    no_stay = _latest_lodging_intent(user_texts) == "no_stay"

    for day_index, day in enumerate(itinerary.days):
        if day_index:
            prior_lodging = _lodging_anchors_for_day(itinerary, day_index - 1)
            if len(prior_lodging) == 1:
                lodging_place = _place_for_non_scenic_item(itinerary, prior_lodging[0])
                if lodging_place is not None:
                    has_pre_rail_event = any(
                        ev.day_index == day_index and ev.verified and ev.position == "pre_rail"
                        for ev in rail_stations
                    )
                    lodging_city = place_city_by_id.get(lodging_place.id)
                    if has_pre_rail_event or (
                        day_city_keys[day_index]
                        and lodging_city
                        and lodging_city != day_city_keys[day_index]
                    ):
                        pre_rail_nodes_by_day[day_index].append(
                            _Node(lodging_place.name, lodging_place, "lodging")
                        )
                    else:
                        nodes_by_day[day_index].append(
                            _Node(lodging_place.name, lodging_place, "lodging")
                        )
                    start_anchored.add(day_index)
                else:
                    day_segments[day_index].append(_pending(
                        day_index, day.date, "lodging_meal", prior_lodging[0].title, None,
                        "前夜住宿地点未定位，无法核验住宿与当日路线之间的步行距离",
                    ))
            elif len(prior_lodging) > 1:
                day_segments[day_index].append(_pending(
                    day_index, day.date, "lodging_meal", "前夜住宿地点", None,
                    "前夜住宿地点不唯一，无法核验住宿与当日路线之间的步行距离",
                ))

        for event in rail_stations:
            if event.day_index != day_index or event.position == "after":
                continue
            expected_station_city = (
                day_city_keys[day_index - 1]
                if event.position == "pre_rail" and day_index > 0 and day_city_keys[day_index - 1]
                else day_city_keys[day_index]
            )
            station_path = (
                _known_internal_path(
                    itinerary, messages, selected_legs, consumed, day_index,
                    event.station, "station_internal",
                    expected_city=expected_station_city,
                    place_city_by_id=place_city_by_id,
                )
                if event.verified else None
            )
            if station_path is None:
                day_segments[day_index].append(_pending(
                    day_index, day.date, "station_internal", event.station, None,
                    event.pending_reason or f"{event.station}站内进出站步行距离未核验（{event.direction}）",
                    execution=event.execution_id,
                ))
            else:
                day_segments[day_index].append(station_path)
            if event.direction == "unknown":
                day_segments[day_index].append(_pending(
                    day_index, day.date, "transfer", event.station, "当日行程",
                    event.pending_reason or "铁路方向无法映射到当前行程起终城市，车站与当日路线的接驳待核验",
                    execution=event.execution_id,
                ))
            if event.verified and event.position == "pre_rail":
                place = _unique_place(itinerary, event.station)
                pre_rail_nodes_by_day[day_index].append(_Node(event.station, place, "station"))
            elif event.verified and event.position == "before":
                place = _unique_place(itinerary, event.station)
                nodes_by_day[day_index].append(_Node(event.station, place, "station"))
            if event.verified and event.boundary == "start":
                start_anchored.add(day_index)
            elif event.verified and event.boundary == "end":
                end_anchored.add(day_index)

        for item in day.items:
            kind = (item.kind or "activity").casefold()
            if kind == "transport":
                continue
            names = activity_places(item.title, item.kind)
            if not names and _is_non_scenic_item(item, kind):
                place = _place_for_non_scenic_item(itinerary, item)
                if place is None:
                    day_segments[day_index].append(_pending(
                        day_index, day.date, "lodging_meal", item.title, None,
                        f"{item.title}地点未定位，无法纳入每日步行路线和距离累计",
                    ))
                    nodes_by_day[day_index].append(_Node(item.title, None, kind))
                else:
                    nodes_by_day[day_index].append(_Node(place.name, place, kind))
                continue

            if not names:
                if is_non_visit_action(item.title.strip()):
                    continue
                day_segments[day_index].append(_pending(
                    day_index, day.date, "place_location", item.title, None,
                    f"活动“{item.title}”没有可定位的具体地点，无法纳入每日步行累计",
                ))
                nodes_by_day[day_index].append(_Node(item.title, None, "activity"))
                continue
            for name in names:
                place = _unique_place(itinerary, name)
                if place is None:
                    day_segments[day_index].append(_pending(
                        day_index, day.date, "place_location", name, None,
                        f"地点“{name}”没有唯一已绑定坐标，无法核验接驳距离",
                    ))
                    nodes_by_day[day_index].append(_Node(name, None, "activity"))
                else:
                    nodes_by_day[day_index].append(_Node(place.name, place, "activity"))

                path = _known_internal_path(
                    itinerary, messages, selected_legs, consumed, day_index, name, "scenic",
                    expected_city=day_city_keys[day_index],
                    place_city_by_id=place_city_by_id,
                )
                if path is None:
                    day_segments[day_index].append(_pending(
                        day_index, day.date, "scenic", name, None,
                        f"地点“{name}”入口至出口的内部步行路径未核验",
                    ))
                else:
                    day_segments[day_index].append(path)

        for event in rail_stations:
            if event.day_index != day_index or event.position != "after":
                continue
            station_path = (
                _known_internal_path(
                    itinerary, messages, selected_legs, consumed, day_index,
                    event.station, "station_internal",
                    expected_city=day_city_keys[day_index],
                    place_city_by_id=place_city_by_id,
                )
                if event.verified else None
            )
            if station_path is None:
                day_segments[day_index].append(_pending(
                    day_index, day.date, "station_internal", event.station, None,
                    event.pending_reason or f"{event.station}站内进出站步行距离未核验（{event.direction}）",
                    execution=event.execution_id,
                ))
            else:
                day_segments[day_index].append(station_path)
            if event.verified:
                nodes_by_day[day_index].append(_Node(
                    event.station, _unique_place(itinerary, event.station), "station"
                ))
            if event.verified and event.boundary == "start":
                start_anchored.add(day_index)
            elif event.verified and event.boundary == "end":
                end_anchored.add(day_index)

    for day_index in range(max(0, len(itinerary.days) - 1)):
        if (
            not any(_is_lodging_item(item) for item in itinerary.days[day_index].items)
            and not any(ev.day_index == day_index and ev.position == "after" for ev in rail_stations)
            and nodes_by_day[day_index]
            and nodes_by_day[day_index][-1].place is not None
        ):
            day_anchors = _lodging_anchors_for_day(itinerary, day_index)
            if (
                len(day_anchors) == 1
                and (lodging_place := _place_for_non_scenic_item(itinerary, day_anchors[0])) is not None
                and _match_selected_leg(
                    itinerary,
                    selected_legs,
                    day_index,
                    nodes_by_day[day_index][-1].place,
                    lodging_place,
                    set(),
                ) is not None
            ):
                nodes_by_day[day_index].append(
                    _Node(lodging_place.name, lodging_place, "stay")
                )

    for day_index, nodes in enumerate(nodes_by_day):
        day = itinerary.days[day_index]
        pre_rail_city = (
            day_city_keys[day_index - 1]
            if day_index > 0 and day_city_keys[day_index - 1]
            else day_city_keys[day_index]
        )
        for group_nodes, group_city in (
            (pre_rail_nodes_by_day[day_index], pre_rail_city),
            (nodes, day_city_keys[day_index]),
        ):
            for origin, destination in pairwise(group_nodes):
                if normalize_place(origin.name) == normalize_place(destination.name):
                    continue
                if origin.place is None or destination.place is None:
                    day_segments[day_index].append(_pending(
                        day_index, day.date, "transfer", origin.name, destination.name,
                        f"{origin.name}→{destination.name}的步行/接驳距离待核验，至少一个端点未定位",
                    ))
                    continue
                match = _match_selected_leg(
                    itinerary, selected_legs, day_index, origin.place, destination.place, consumed
                )
                if match is None:
                    day_segments[day_index].append(_pending(
                        day_index, day.date, "transfer", origin.name, destination.name,
                        f"{origin.name}→{destination.name}没有对应的已选路线证据",
                        _mismatched_leg_evidence(
                            itinerary, origin.place, destination.place, day_index
                        ),
                    ))
                    continue
                consumed.add(match.index)
                day_segments[day_index].append(_segment_for_leg(
                    itinerary, messages, match, day_index, "transfer", origin.name, destination.name,
                    expected_city=group_city,
                    place_city_by_id=place_city_by_id,
                ))

    for day_index in range(max(0, len(itinerary.days) - 1)):
        day_anchors = _lodging_anchors_for_day(itinerary, day_index)
        has_lodging = any(
            item.kind.casefold() in {"stay", "hotel", "lodging"}
            for item in itinerary.days[day_index].items
        ) or any(
            _place_for_non_scenic_item(itinerary, anchor) is not None
            for anchor in day_anchors
        )
        if not has_lodging and not no_stay and not any(
            segment.scope == "lodging_meal" and "住宿地点未定位" in (segment.reason or "")
            for segment in day_segments[day_index]
        ):
            day_segments[day_index].append(_pending(
                day_index, itinerary.days[day_index].date, "lodging_meal", "住宿地点", None,
                f"第{day_index + 1}晚住宿地点未定位，无法核验住宿与次日路线之间的步行距离",
            ))

    for day_index, nodes in enumerate(nodes_by_day):
        day = itinerary.days[day_index]
        non_transport = [
            item for item in day.items
            if (item.kind or "activity").casefold() != "transport"
        ]
        if non_transport:
            first = non_transport[0]
            last = non_transport[-1]
            if _is_lodging_item(first) and _place_for_non_scenic_item(itinerary, first):
                start_anchored.add(day_index)
            if _is_lodging_item(last) and _place_for_non_scenic_item(itinerary, last):
                end_anchored.add(day_index)
        if (
            day_index not in end_anchored
            and day_index < len(itinerary.days) - 1
            and not any(_is_lodging_item(item) for item in day.items)
        ):
            day_anchors = _lodging_anchors_for_day(itinerary, day_index)
            if len(day_anchors) == 1 and _place_for_non_scenic_item(itinerary, day_anchors[0]):
                end_anchored.add(day_index)
        if day_index in start_anchored and day_index in end_anchored:
            continue
        first_name = (
            pre_rail_nodes_by_day[day_index][0].name
            if pre_rail_nodes_by_day[day_index]
            else nodes[0].name if nodes else "首个行程地点"
        )
        last_name = nodes[-1].name if nodes else "最后一个行程地点"
        if day_index not in start_anchored:
            day_segments[day_index].append(_pending(
                day_index, day.date, "transfer", "每日出发点", first_name,
                "每日步行起点未提供或未绑定到有依据的车站/住宿地点",
            ))
        if day_index not in end_anchored:
            day_segments[day_index].append(_pending(
                day_index, day.date, "transfer", last_name, "每日结束点",
                "每日步行终点未提供或未绑定到有依据的车站/住宿地点",
            ))

    # Map results from earlier drafts may still be available as evidence.
    planned_transfers: dict[int, set[tuple[str, str]]] = {}
    if itinerary.transport_coverage:
        from agent.itinerary.schedule import required_transport

        for row in required_transport(itinerary):
            if row.kind != "intercity":
                planned_transfers.setdefault(row.day_index, set()).add(
                    (normalize_place(row.from_name), normalize_place(row.to_name))
                )

    for selected in selected_legs:
        if selected.index in consumed:
            continue
        leg = itinerary.transport[selected.index]
        if selected.day_index is None:
            if len(itinerary.days) > 1:
                pending_reason = (
                    f"已选路线 {leg.from_name}→{leg.to_name} 存在重复或不明确的日期归属，不能计入任一日"
                    if selected.duplicate_day_assignment
                    else f"已选路线 {leg.from_name}→{leg.to_name} 未注明对应日期，不能计入任一日"
                )
                for day_index, day in enumerate(itinerary.days):
                    day_segments[day_index].append(_pending(
                        day_index, day.date, "transfer", leg.from_name, leg.to_name,
                        pending_reason,
                        leg.source.evidence_id,
                    ))
            continue
        current_pairs = planned_transfers.get(selected.day_index)
        if (
            current_pairs is not None
            and leg.source.tool == "data__amap_route"
            and (leg.source.note or "").startswith("查询返回 ")
            and (normalize_place(leg.from_name), normalize_place(leg.to_name)) not in current_pairs
        ):
            continue
        leg_city = day_city_keys[selected.day_index]
        from_place = (
            next((p for p in itinerary.map_places if p.id == leg.from_place_id), None)
            if leg.from_place_id
            else _unique_place(itinerary, leg.from_name)
        )
        to_place = (
            next((p for p in itinerary.map_places if p.id == leg.to_place_id), None)
            if leg.to_place_id
            else _unique_place(itinerary, leg.to_name)
        )
        if from_place is not None and to_place is not None:
            c1 = place_city_by_id.get(from_place.id)
            c2 = place_city_by_id.get(to_place.id)
            valid_day_cities = {day_city_keys[selected.day_index]}
            if selected.day_index > 0 and day_city_keys[selected.day_index - 1]:
                valid_day_cities.add(day_city_keys[selected.day_index - 1])
            if c1 and c1 == c2 and c1 in valid_day_cities:
                leg_city = c1
        day_segments[selected.day_index].append(_segment_for_leg(
            itinerary, messages, selected, selected.day_index,
            "transfer", leg.from_name, leg.to_name,
            expected_city=leg_city,
            place_city_by_id=place_city_by_id,
        ))

    return [
        _daily_coverage(index, day.date, float(limit_m), segments)
        for index, (day, segments) in enumerate(zip(itinerary.days, day_segments))
    ]


def _walking_route_context(
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
) -> tuple[list[str], set[str], set[tuple[str, str]], bool]:
    day_cities, allowed_cities = itinerary_cities(itinerary, messages)
    dest_key = _city_key(itinerary.request_summary.destination)
    origin_key = _city_key(itinerary.request_summary.origin or "")
    day_city_keys = (
        [_city_key(c) or dest_key for c in day_cities]
        if len(day_cities) == len(itinerary.days)
        else [dest_key] * len(itinerary.days)
    )
    allowed_city_keys = {_city_key(c) for c in allowed_cities if _city_key(c)}
    if dest_key:
        allowed_city_keys.add(dest_key)
    user_texts = [
        message["content"]
        for message in messages
        if is_user_request(message)
        and isinstance(message.get("content"), str)
        and not message["content"].startswith(("【局部修正任务】", "当前待修正草稿（"))
    ]
    valid_rail_pairs: set[tuple[str, str]] = set()
    is_multi_city_or_transfer = False
    for text in reversed(user_texts):
        slots = parse_intent(text)
        segments = slots.get("city_segments") or []
        if len(segments) >= 2:
            stay_chain: list[str] = []
            for seg in segments:
                ck = _city_key(seg.get("city"))
                if ck and (not stay_chain or stay_chain[-1] != ck):
                    stay_chain.append(ck)
            if stay_chain:
                is_multi_city_or_transfer = True
                chain = (
                    [origin_key, *stay_chain]
                    if origin_key and origin_key != stay_chain[0]
                    else list(stay_chain)
                )
                for a, b in pairwise(chain):
                    if a and b and a != b:
                        valid_rail_pairs.add((a, b))
                if origin_key and stay_chain[-1] != origin_key:
                    valid_rail_pairs.add((stay_chain[-1], origin_key))
                break
        stops = slots.get("route_stops") or []
        if stops:
            stop_keys: list[str] = []
            for s in stops:
                if isinstance(s, dict):
                    ck = _city_key(s.get("name"))
                    if ck and (not stop_keys or stop_keys[-1] != ck):
                        stop_keys.append(ck)
            if stop_keys:
                is_multi_city_or_transfer = True
                raw_chain = [ck for ck in (origin_key, *stop_keys, dest_key) if ck]
                dedup_chain: list[str] = []
                for ck in raw_chain:
                    if not dedup_chain or dedup_chain[-1] != ck:
                        dedup_chain.append(ck)
                for a, b in pairwise(dedup_chain):
                    if a != b:
                        valid_rail_pairs.add((a, b))
                if origin_key and dest_key and origin_key != dest_key:
                    valid_rail_pairs.add((dest_key, origin_key))
                break
    if not is_multi_city_or_transfer and origin_key and dest_key and origin_key != dest_key:
        valid_rail_pairs = {(origin_key, dest_key), (dest_key, origin_key)}
    return day_city_keys, allowed_city_keys, valid_rail_pairs, is_multi_city_or_transfer


def _verified_geocoded_places(
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
    *,
    allowed_city_keys: set[str] | None = None,
) -> list[MapPlace]:
    verified, _ = _verified_geocoded_places_with_cities(
        itinerary, messages, allowed_city_keys=allowed_city_keys
    )
    return verified


def _verified_geocoded_places_with_cities(
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
    *,
    allowed_city_keys: set[str] | None = None,
) -> tuple[list[MapPlace], dict[str, str]]:
    from agent.maps.places import geocode_evidence

    evidence = geocode_evidence(messages)
    destination_city = _city_key(itinerary.request_summary.destination)
    effective_allowed = (
        allowed_city_keys
        if allowed_city_keys is not None
        else ({destination_city} if destination_city else set())
    )
    if not effective_allowed:
        return [], {}
    by_evidence_id: dict[str, list[dict[str, Any]]] = {}
    for place in evidence:
        evidence_id = place.get("evidence_id")
        if isinstance(evidence_id, str) and evidence_id:
            by_evidence_id.setdefault(evidence_id, []).append(place)

    verified = []
    place_city_by_id: dict[str, str] = {}
    for place in itinerary.map_places:
        evidence_id = place.source.evidence_id
        if (
            place.source.kind != "tool"
            or place.source.tool != "data__amap_geocode"
            or not evidence_id
        ):
            continue
        matches = by_evidence_id.get(evidence_id, [])
        if len(matches) != 1:
            continue
        record = matches[0]
        geo = record.get("geo")
        record_city = _city_key(record.get("city"))
        if (
            not record_city
            or record_city not in effective_allowed
            or normalize_place(place.name)
            != normalize_place(str(record.get("name") or ""))
            or normalize_place(place.query_name or "")
            != normalize_place(str(record.get("target") or ""))
            or place.poi_id is not None and place.poi_id != record.get("poi_id")
            or not isinstance(geo, dict)
        ):
            continue
        try:
            matches_coordinates = (
                math.isclose(place.geo.lng, float(geo["lng"]), rel_tol=0, abs_tol=1e-7)
                and math.isclose(place.geo.lat, float(geo["lat"]), rel_tol=0, abs_tol=1e-7)
            )
        except (KeyError, TypeError, ValueError):
            matches_coordinates = False
        if matches_coordinates:
            verified.append(place)
            place_city_by_id[place.id] = record_city
    return verified, place_city_by_id


def _mode(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    mode = value.casefold().strip()
    if mode in _WALKING_TERMS:
        return "walking"
    if mode in _TRANSIT_TERMS:
        return "transit"
    if mode in _DRIVING_TERMS:
        return "driving"
    if mode in _RAIL_MODES:
        return "rail"
    return mode or None


def _stable_leg_id(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _transport_day_index(leg: Any, itinerary: Itinerary) -> _SelectedLeg:
    explicit_indexes: set[int] = set()
    if isinstance(leg.day_index, int) and not isinstance(leg.day_index, bool):
        explicit_indexes.add(leg.day_index)
    text = leg.departure_window or ""
    date_match = re.search(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)", text)
    if date_match:
        date_indexes = {
            i for i, day in enumerate(itinerary.days)
            if day.date == date_match.group(1)
        }
        if not date_indexes:
            return _SelectedLeg(-1, None, True)
        explicit_indexes.update(date_indexes)
    day_match = re.search(r"第\s*(\d+)\s*天", text)
    if day_match:
        day_number = int(day_match.group(1))
        if day_number < 1:
            return _SelectedLeg(-1, None, True)
        explicit_indexes.add(day_number - 1)
    if len(explicit_indexes) > 1:
        return _SelectedLeg(-1, None, True)
    if explicit_indexes:
        index = next(iter(explicit_indexes))
        if not 0 <= index < len(itinerary.days):
            return _SelectedLeg(-1, None, True)
        return _SelectedLeg(-1, index, False)
    if len(itinerary.days) == 1:
        return _SelectedLeg(-1, 0, False)
    return _SelectedLeg(-1, None, False)


def _selected_local_legs(itinerary: Itinerary) -> list[_SelectedLeg]:
    grouped: dict[tuple[Any, ...], list[tuple[int, _SelectedLeg]]] = {}
    for index, leg in enumerate(itinerary.transport):
        if _mode(leg.mode) == "rail" or _is_intercity_mode(leg.mode):
            continue
        assignment = _transport_day_index(leg, itinerary)
        leg_id = _stable_leg_id(leg.leg_id)
        identity = (
            assignment.day_index,
            assignment.duplicate_day_assignment,
            _mode(leg.mode),
            _local_endpoint_identity(itinerary, leg.from_name, leg.from_place_id),
            _local_endpoint_identity(itinerary, leg.to_name, leg.to_place_id),
            leg.departure_window or "",
            leg_id,
        )
        grouped.setdefault(identity, []).append((index, assignment))
    result = []
    for rows in grouped.values():
        index, assignment = rows[0]
        group_leg_id = _stable_leg_id(itinerary.transport[index].leg_id)
        evidence_ids = {
            itinerary.transport[row_index].source.evidence_id
            for row_index, _ in rows
            if itinerary.transport[row_index].source.evidence_id
        }
        unresolved_execution = (
            group_leg_id is None
            and len(rows) > 1
        )
        result.append(_SelectedLeg(
            index=index,
            day_index=assignment.day_index,
            duplicate_day_assignment=assignment.duplicate_day_assignment,
            ambiguous_execution=len(evidence_ids) > 1,
            member_indexes=tuple(row_index for row_index, _ in rows),
            unresolved_execution=unresolved_execution,
        ))
    return result


def _local_endpoint_identity(
    itinerary: Itinerary,
    name: str,
    place_id: str | None,
) -> tuple[str, str, str | None]:
    name_key = normalize_place(name)
    candidates = [
        place for place in itinerary.map_places
        if place_id and place.id == place_id
    ]
    if not place_id:
        resolved = _unique_place(itinerary, name)
        candidates = [resolved] if resolved is not None else []
    if len(candidates) == 1:
        place = candidates[0]
        if name_key in {normalize_place(place.name), normalize_place(place.query_name or "")}:
            return ("place", place.id, None)
    return ("name", name_key, place_id)


def _rail_station_events(
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
    *,
    day_city_keys: list[str] | None = None,
    valid_city_pairs: set[tuple[str, str]] | None = None,
    is_multi_city_or_transfer: bool = False,
) -> list[_StationEvent]:
    if not itinerary.days:
        return []
    destination = normalize_place(itinerary.request_summary.destination)
    origin = normalize_place(itinerary.request_summary.origin or "")
    events: list[_StationEvent] = []
    for transport_index, parent in enumerate(itinerary.transport):
        parent_leg_id = _stable_leg_id(parent.leg_id) or str(transport_index)
        selected_steps = [step for step in parent.route_steps if _mode(step.mode) == "rail"]
        if selected_steps:
            facts = [
                (step, f"{parent_leg_id}:step:{step_index}", parent)
                for step_index, step in enumerate(parent.route_steps)
                if _mode(step.mode) == "rail"
            ]
        elif _mode(parent.mode) == "rail":
            facts = [(parent, parent_leg_id, parent)]
        else:
            continue

        for fact, execution_id, parent_fact in facts:
            assignment = _rail_day_assignment(fact, parent_fact, itinerary, messages)
            if assignment.duplicate_day_assignment:
                day_indexes = list(range(len(itinerary.days)))
                date_problem = "铁路日期或日索引冲突，站内步行无法归属到唯一日期"
            elif assignment.day_index is None:
                day_indexes = list(range(len(itinerary.days)))
                date_problem = "铁路行程缺少唯一日期，站内步行不能默认到首日或末日"
            else:
                day_indexes = [assignment.day_index]
                date_problem = None

            if not day_indexes:
                continue
            if assignment.day_index is not None and not assignment.duplicate_day_assignment:
                departure_day = itinerary.days[assignment.day_index].date
            else:
                departure_day = None
            source_day = departure_day or (itinerary.days[day_indexes[0]].date if len(day_indexes) == 1 else None)
            rail_query_scope = _rail_query_city_scope(
                fact,
                itinerary,
                messages,
                valid_city_pairs=valid_city_pairs if is_multi_city_or_transfer else None,
            )
            candidate = (
                _bound_rail_candidate(fact, messages, source_day, rail_query_scope)
                if source_day and not assignment.duplicate_day_assignment else None
            )
            source_verified = candidate is not None
            window = getattr(fact, "time_window", None) or getattr(fact, "departure_window", None)
            if not window and parent_fact is not fact:
                window = parent_fact.departure_window
            crosses_midnight = _candidate_or_window_crosses_midnight(candidate, window)

            from_name = fact.from_name.strip()
            to_name = fact.to_name.strip()
            if not from_name or not to_name:
                missing_station = "铁路车站（站名缺失）"
                pending_reason = date_problem or "铁路端点站名缺失，站内步行和接驳无法定位"
                arrival_days = (
                    _rail_arrival_event_days(
                        itinerary, departure_day, day_indexes, candidate, crosses_midnight,
                    )
                    if not date_problem else day_indexes
                )
                event_execution_id = "|".join((
                    execution_id,
                    fact.source.evidence_id or "",
                    normalize_place(from_name),
                    normalize_place(to_name),
                    "missing-station",
                ))
                for station, event_days in (
                    (from_name or missing_station, day_indexes),
                    (to_name or missing_station, arrival_days),
                ):
                    for day_index in event_days:
                        events.append(_StationEvent(
                            day_index=day_index,
                            station=station,
                            direction="unknown",
                            position=None,
                            execution_id=event_execution_id,
                            verified=False,
                            pending_reason=pending_reason,
                        ))
                continue
            if is_multi_city_or_transfer:
                valid_pairs = valid_city_pairs or set()
                dest_key = _city_key(itinerary.request_summary.destination)
                origin_key = _city_key(itinerary.request_summary.origin or "")
                matching_pairs = [
                    (c_from, c_to)
                    for c_from, c_to in valid_pairs
                    if _station_belongs_to_city(from_name, c_from)
                    and _station_belongs_to_city(to_name, c_to)
                ]
                resolved_pair = matching_pairs[0] if len(matching_pairs) == 1 else None
                if resolved_pair is None and source_verified and rail_query_scope in valid_pairs:
                    resolved_pair = rail_query_scope
                leg_day_city = (
                    day_city_keys[day_indexes[0]]
                    if day_city_keys and len(day_indexes) == 1 and day_city_keys[day_indexes[0]]
                    else dest_key
                )
                prev_day_city = (
                    day_city_keys[day_indexes[0] - 1]
                    if day_city_keys and len(day_indexes) == 1 and day_indexes[0] > 0
                    else None
                )
                if resolved_pair == (origin_key, leg_day_city):
                    roles = [
                        (from_name, "departure", None, "start", "from"),
                        (to_name, "arrival", "before", None, "to"),
                    ]
                elif resolved_pair == (leg_day_city, origin_key):
                    roles = [
                        (from_name, "departure", "after", None, "from"),
                        (to_name, "arrival", None, "end", "to"),
                    ]
                elif (
                    resolved_pair is not None
                    and origin_key
                    and resolved_pair[0] == origin_key
                    and resolved_pair[1] != leg_day_city
                ):
                    roles = [
                        (from_name, "departure", None, "start", "from"),
                        (to_name, "arrival", None, None, "to"),
                    ]
                elif (
                    resolved_pair is not None
                    and prev_day_city
                    and resolved_pair == (prev_day_city, leg_day_city)
                ):
                    roles = [
                        (from_name, "departure", "pre_rail", None, "from"),
                        (to_name, "arrival", "before", None, "to"),
                    ]
                elif (
                    resolved_pair is not None
                    and resolved_pair[0] != origin_key
                    and resolved_pair[1] == leg_day_city
                ):
                    roles = [
                        (from_name, "departure", None, None, "from"),
                        (to_name, "arrival", "before", None, "to"),
                    ]
                elif (
                    resolved_pair is not None
                    and resolved_pair[0] == leg_day_city
                    and resolved_pair[1] != origin_key
                ):
                    roles = [
                        (from_name, "departure", "after", None, "from"),
                        (to_name, "arrival", None, "end", "to"),
                    ]
                else:
                    roles = [
                        (from_name, "unknown", None, None, "from"),
                        (to_name, "unknown", None, None, "to"),
                    ]
            else:
                outbound = bool(
                    origin and destination
                    and _station_belongs_to_city(from_name, itinerary.request_summary.origin or "")
                    and _station_belongs_to_city(to_name, itinerary.request_summary.destination)
                )
                returning = bool(
                    origin and destination
                    and _station_belongs_to_city(from_name, itinerary.request_summary.destination)
                    and _station_belongs_to_city(to_name, itinerary.request_summary.origin or "")
                )
                if source_verified and rail_query_scope and not outbound and not returning:
                    outbound = rail_query_scope == (
                        itinerary.request_summary.origin,
                        itinerary.request_summary.destination,
                    )
                    returning = rail_query_scope == (
                        itinerary.request_summary.destination,
                        itinerary.request_summary.origin,
                    )
                if outbound != returning:
                    if outbound:
                        roles = [
                            (from_name, "departure", None, "start", "from"),
                            (to_name, "arrival", "before", None, "to"),
                        ]
                    else:
                        roles = [
                            (from_name, "departure", "after", None, "from"),
                            (to_name, "arrival", None, "end", "to"),
                        ]
                else:
                    roles = [
                        (from_name, "unknown", None, None, "from"),
                        (to_name, "unknown", None, None, "to"),
                    ]

            for station, direction, position, boundary, endpoint in roles:
                event_days = day_indexes
                event_position = position
                event_boundary = boundary
                verified = source_verified
                pending_reason = date_problem
                if direction == "unknown" and pending_reason is None:
                    pending_reason = "铁路端点无法映射到当前行程起终城市，车站与当日路线的接驳待核验"
                if date_problem:
                    verified = False
                elif not source_verified:
                    pending_reason = "车次来源未唯一绑定到成功的当日铁路结果"
                    event_position = None
                    event_boundary = None
                if endpoint == "to" and not date_problem:
                    raw_arrival_date = candidate.get("arrive_date") if candidate else None
                    arrival_date = _candidate_arrival_date(candidate)
                    invalid_arrival_date = raw_arrival_date is not None and arrival_date is None
                    arrival_date_conflicts_time = bool(
                        arrival_date
                        and departure_day
                        and (
                            arrival_date < departure_day
                            or crosses_midnight and arrival_date == departure_day
                        )
                    )
                    if invalid_arrival_date or arrival_date_conflicts_time:
                        next_day_index = _next_calendar_day_index(itinerary, departure_day or "")
                        event_days = (
                            [next_day_index]
                            if crosses_midnight and next_day_index is not None
                            else day_indexes
                        )
                        verified = False
                        event_position = None
                        event_boundary = None
                        pending_reason = "铁路结果的到达日期格式无效或与时间不一致"
                    elif arrival_date is not None:
                        matching_days = [
                            index for index, day in enumerate(itinerary.days)
                            if day.date == arrival_date
                        ]
                        if len(matching_days) == 1:
                            event_days = matching_days
                        else:
                            event_days = day_indexes
                            verified = False
                            event_position = None
                            event_boundary = None
                            pending_reason = "已绑定车次的到达日期不在当前行程日期内"
                    elif crosses_midnight:
                        next_day_index = _next_calendar_day_index(itinerary, departure_day or "")
                        event_days = [next_day_index] if next_day_index is not None else day_indexes
                        verified = False
                        event_position = None
                        event_boundary = None
                        pending_reason = "铁路可能跨日到达，但结果未提供可绑定的到达日期"
                    else:
                        event_days = day_indexes
                elif crosses_midnight and endpoint == "to":
                    next_day_index = _next_calendar_day_index(itinerary, departure_day or "")
                    event_days = [next_day_index] if next_day_index is not None else day_indexes
                    verified = False
                    event_position = None
                    event_boundary = None
                    pending_reason = "铁路可能跨日到达，但来源未提供可绑定的到达日期"

                fact_window = getattr(fact, "time_window", None) or getattr(fact, "departure_window", None)
                event_execution_id = "|".join((
                    execution_id,
                    fact.source.evidence_id or "",
                    fact_window or getattr(parent_fact, "departure_window", None) or "",
                    normalize_place(from_name),
                    normalize_place(to_name),
                ))
                for day_index in event_days:
                    events.append(_StationEvent(
                        day_index=day_index,
                        station=station,
                        direction=direction,
                        position=event_position,
                        boundary=event_boundary,
                        execution_id=event_execution_id,
                        verified=verified,
                        pending_reason=pending_reason,
                    ))

    unique: dict[tuple[Any, ...], _StationEvent] = {}
    for event in events:
        key = (
            event.day_index,
            event.execution_id,
            normalize_place(event.station),
            event.direction,
            event.position,
            event.boundary,
        )
        unique.setdefault(key, event)
    return list(unique.values())


def _rail_day_assignment(
    fact: Any,
    parent: Any,
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
) -> _SelectedLeg:
    indexes: set[int] = set()
    conflict = False
    explicit_index = getattr(parent, "day_index", None)
    if isinstance(explicit_index, int) and not isinstance(explicit_index, bool):
        if 0 <= explicit_index < len(itinerary.days):
            indexes.add(explicit_index)
        else:
            conflict = True
    texts = [
        getattr(parent, "departure_window", None),
        getattr(fact, "time_window", None),
        getattr(fact, "departure_window", None),
    ]
    for value in texts:
        text = value if isinstance(value, str) else ""
        date_match = re.search(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)", text)
        if date_match:
            date_text = date_match.group(1)
            matching = {i for i, day in enumerate(itinerary.days) if day.date == date_text}
            if len(matching) != 1:
                conflict = True
            indexes.update(matching)
        day_match = re.search(r"第\s*(\d+)\s*天", text)
        if day_match:
            day_number = int(day_match.group(1))
            if not 1 <= day_number <= len(itinerary.days):
                conflict = True
            else:
                indexes.add(day_number - 1)
    source_date = _unique_rail_source_date(fact, messages)
    source_indexes = {
        i for i, day in enumerate(itinerary.days)
        if source_date is not None and day.date == source_date
    }
    if source_date is not None and len(source_indexes) != 1:
        conflict = True
    if source_indexes and indexes and indexes != source_indexes:
        conflict = True
    if len(indexes) > 1 or conflict:
        return _SelectedLeg(-1, None, True)
    if indexes:
        return _SelectedLeg(-1, next(iter(indexes)), False)
    if source_indexes:
        return _SelectedLeg(-1, next(iter(source_indexes)), False)
    if len(itinerary.days) == 1:
        return _SelectedLeg(-1, 0, False)
    return _SelectedLeg(-1, None, False)


def _unique_rail_source_date(
    fact: Any,
    messages: list[dict[str, Any]],
) -> str | None:
    source = getattr(fact, "source", None)
    evidence_id = getattr(source, "evidence_id", None)
    if (
        getattr(source, "kind", None) != "tool"
        or getattr(source, "tool", None) != "rail__get-tickets"
        or not isinstance(evidence_id, str)
        or not evidence_id
    ):
        return None

    calls = [
        call
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
        if call.get("id") == evidence_id
    ]
    results = [
        message for message in messages
        if message.get("role") == "tool"
        and message.get("tool_call_id") == evidence_id
    ]
    if len(calls) != 1 or len(results) != 1:
        return None

    function = calls[0].get("function") or {}
    if function.get("name") != "rail__get-tickets":
        return None
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if not isinstance(arguments, dict):
        return None
    raw_date = arguments.get("date")
    if not isinstance(raw_date, str):
        return None
    try:
        parsed_date = date.fromisoformat(raw_date)
    except ValueError:
        return None
    if parsed_date.isoformat() != raw_date:
        return None

    try:
        envelope = json.loads(results[0].get("content") or "")
    except (TypeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(envelope, dict)
        or envelope.get("ok") is not True
        or envelope.get("tool") != "rail__get-tickets"
    ):
        return None
    data = _rail_result_rows(envelope)
    if not isinstance(data, list):
        return None
    return raw_date


def _station_belongs_to_city(station: str, city: str) -> bool:
    from agent.itinerary.evidence import _rail_station_key

    station_key = _rail_station_key(station)
    city_key = normalize_place(city).removesuffix("市")
    return bool(station_key and city_key and station_key.startswith(city_key))


def _rail_query_city_scope(
    fact: Any,
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
    *,
    valid_city_pairs: set[tuple[str, str]] | None = None,
) -> tuple[str, str] | None:
    origin = itinerary.request_summary.origin
    destination = itinerary.request_summary.destination
    evidence_id = getattr(getattr(fact, "source", None), "evidence_id", None)
    if not isinstance(evidence_id, str) or not evidence_id:
        return None
    if valid_city_pairs is None and (not origin or not destination):
        return None
    if valid_city_pairs is not None and not valid_city_pairs:
        return None
    calls = [
        call
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
        if call.get("id") == evidence_id
    ]
    if len(calls) != 1:
        return None
    function = calls[0].get("function") or {}
    if function.get("name") != "rail__get-tickets":
        return None
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if not isinstance(arguments, dict):
        return None

    query_from = arguments.get("fromStation")
    query_to = arguments.get("toStation")
    if valid_city_pairs is not None:
        matches = [
            (c_from, c_to)
            for c_from, c_to in valid_city_pairs
            if _rail_query_matches_scope(c_from, query_from)
            and _rail_query_matches_scope(c_to, query_to)
        ]
        if len(matches) != 1:
            return None
        scope = matches[0]
        opposite_scope = (scope[1], scope[0])
    else:
        outbound = (
            _rail_query_matches_scope(origin, query_from)
            and _rail_query_matches_scope(destination, query_to)
        )
        returning = (
            _rail_query_matches_scope(destination, query_from)
            and _rail_query_matches_scope(origin, query_to)
        )
        if outbound == returning:
            return None
        scope = (origin, destination) if outbound else (destination, origin)
        opposite_scope = (destination, origin) if outbound else (origin, destination)
    scope_anchors = (
        _rail_query_matches_scope(scope[0], fact.from_name)
        or _rail_query_matches_scope(scope[1], fact.to_name)
    )
    opposite_anchors = (
        _rail_query_matches_scope(opposite_scope[0], fact.from_name)
        or _rail_query_matches_scope(opposite_scope[1], fact.to_name)
    )
    if not scope_anchors or opposite_anchors:
        return None
    return scope


def _bound_rail_candidate(
    fact: Any,
    messages: list[dict[str, Any]],
    travel_date: str,
    request_scope: tuple[str, str] | None = None,
) -> dict[str, Any] | None:
    source = fact.source
    evidence_id = source.evidence_id
    if (
        source.kind != "tool"
        or source.tool != "rail__get-tickets"
        or not isinstance(evidence_id, str)
        or not evidence_id
    ):
        return None
    calls = []
    results = []
    for message in messages:
        if message.get("role") == "assistant":
            calls.extend(
                call for call in message.get("tool_calls") or []
                if call.get("id") == evidence_id
            )
        elif message.get("role") == "tool" and message.get("tool_call_id") == evidence_id:
            results.append(message)
    if len(calls) != 1 or len(results) != 1:
        return None
    function = calls[0].get("function") or {}
    if function.get("name") != "rail__get-tickets":
        return None
    try:
        envelope = json.loads(results[0].get("content") or "")
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(envelope, dict) or envelope.get("ok") is not True or envelope.get("tool") != "rail__get-tickets":
        return None
    data = _rail_result_rows(envelope)
    if not isinstance(data, list):
        return None
    from agent.itinerary.evidence import _rail_fact_evidence_id, _rail_station_key

    requested_from, requested_to = request_scope or (fact.from_name, fact.to_name)
    if _rail_fact_evidence_id(
        fact, messages, evidence_id, travel_date, requested_from, requested_to,
    ) != evidence_id:
        return None
    claim = " ".join((
        getattr(fact, "route_name", None) or "",
        fact.mode,
        getattr(fact, "instruction", None) or getattr(fact, "summary", ""),
    ))
    train_codes = {
        value.upper()
        for value in re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE)
    }
    if len(train_codes) != 1:
        return None
    matches = [
        row for row in data
        if isinstance(row, dict)
        and str(row.get("start_train_code") or "").upper() in train_codes
        and row.get("start_date") == travel_date
        and _rail_station_key(row.get("from_station")) == _rail_station_key(fact.from_name)
        and _rail_station_key(row.get("to_station")) == _rail_station_key(fact.to_name)
    ]
    return matches[0] if len(matches) == 1 else None


def _time_window_crosses_midnight(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    match = re.search(r"(\d{1,2}:\d{2})\s*[-–至]\s*(\d{1,2}:\d{2})", value)
    if not match:
        return False
    return _clock_times_cross_midnight(match.group(1), match.group(2))


def _clock_times_cross_midnight(start: str, end: str) -> bool:
    try:
        start_hour, start_minute = (int(part) for part in start.split(":"))
        end_hour, end_minute = (int(part) for part in end.split(":"))
    except ValueError:
        return False
    return (end_hour, end_minute) < (start_hour, start_minute)


def _candidate_or_window_crosses_midnight(candidate: dict[str, Any] | None, window: Any) -> bool:
    if candidate is not None:
        start, end = candidate.get("start_time"), candidate.get("arrive_time")
        if isinstance(start, str) and isinstance(end, str):
            return _clock_times_cross_midnight(start, end)
    return _time_window_crosses_midnight(window)


def _candidate_arrival_date(candidate: dict[str, Any] | None) -> str | None:
    if candidate is None:
        return None
    raw = candidate.get("arrive_date")
    if not isinstance(raw, str):
        return None
    try:
        return date.fromisoformat(raw).isoformat()
    except ValueError:
        return None


def _rail_arrival_event_days(
    itinerary: Itinerary,
    departure_day: str | None,
    departure_indexes: list[int],
    candidate: dict[str, Any] | None,
    crosses_midnight: bool,
) -> list[int]:
    if not departure_day:
        return departure_indexes
    arrival_date = _candidate_arrival_date(candidate)
    if arrival_date:
        arrival_conflicts = arrival_date < departure_day or (
            crosses_midnight and arrival_date == departure_day
        )
        if arrival_conflicts:
            if crosses_midnight:
                next_day_index = _next_calendar_day_index(itinerary, departure_day)
                if next_day_index is not None:
                    return [next_day_index]
            return departure_indexes
        matching_days = [
            index for index, day in enumerate(itinerary.days)
            if day.date == arrival_date
        ]
        if len(matching_days) == 1:
            return matching_days
        return departure_indexes
    if crosses_midnight:
        next_day_index = _next_calendar_day_index(itinerary, departure_day)
        if next_day_index is not None:
            return [next_day_index]
    return departure_indexes


def _next_calendar_day_index(itinerary: Itinerary, current_date: str) -> int | None:
    try:
        next_date = (date.fromisoformat(current_date) + timedelta(days=1)).isoformat()
    except ValueError:
        return None
    matches = [i for i, day in enumerate(itinerary.days) if day.date == next_date]
    return matches[0] if len(matches) == 1 else None


def _unique_place(itinerary: Itinerary, name: str) -> MapPlace | None:
    key = normalize_place(name)
    exact = [
        place for place in itinerary.map_places
        if key and key in {normalize_place(place.name), normalize_place(place.query_name or "")}
    ]
    return exact[0] if len(exact) == 1 else None


def _is_non_scenic_item(item: Any, kind: str) -> bool:
    return kind in _NON_SCENIC_ITEM_KINDS or bool(
        _NON_SCENIC_ITEM_TITLE.match(item.title.strip()) or activity_lodging_returns(item.title)
    )


def _is_lodging_item(item: Any) -> bool:
    return (item.kind or "").casefold() in {"stay", "hotel", "lodging", "accommodation", "overnight", "sleep"}


def _lodging_anchors_for_day(itinerary: Itinerary, day_index: int) -> list[DayItem]:
    if not (0 <= day_index < len(itinerary.days)):
        return []
    anchors: list[DayItem] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for item in itinerary.days[day_index].items:
        if item.kind.casefold() in {"stay", "hotel", "lodging"}:
            key = (normalize_place(item.title), tuple(item.place_ids or ()))
            if key not in seen:
                seen.add(key)
                anchors.append(item)
    for row in itinerary.stay_anchors or []:
        if not isinstance(row, dict) or row.get("day_index") != day_index:
            continue
        kind = str(row.get("kind") or "stay").strip().casefold()
        if kind not in {"stay", "hotel", "lodging", "accommodation", "overnight", "sleep"}:
            continue
        title = str(row.get("title") or "住宿").strip() or "住宿"
        place_ids = [
            str(pid) for pid in (row.get("place_ids") or []) if isinstance(pid, str) and pid
        ]
        key = (normalize_place(title), tuple(place_ids))
        if key in seen or any(
            existing_title == key[0] and (not existing_pids or not key[1])
            for existing_title, existing_pids in seen
        ):
            continue
        seen.add(key)
        raw_source = row.get("source") if isinstance(row.get("source"), dict) else {"kind": "inference"}
        raw_geo = row.get("geo") if isinstance(row.get("geo"), dict) else None
        anchors.append(
            DayItem.model_validate(
                {
                    "title": title,
                    "kind": str(row.get("kind") or "stay"),
                    "place_ids": place_ids,
                    "geo": raw_geo,
                    "source": raw_source,
                }
            )
        )
    return anchors


def _place_for_non_scenic_item(itinerary: Itinerary, item: Any) -> MapPlace | None:
    if item.place_ids:
        matches = [place for place in itinerary.map_places if place.id in set(item.place_ids)]
        return matches[0] if len(matches) == 1 else None
    stripped = re.sub(
        r"^(?:早餐|午餐|晚餐|用餐|餐饮|住宿|入住|酒店|民宿|旅馆|宾馆|晚餐与返回|返回)[：:\s、-]*",
        "",
        item.title.strip(),
    )
    if stripped and (stripped != item.title.strip() or _is_lodging_item(item)):
        return _unique_place(itinerary, stripped)
    return None


def _match_selected_leg(
    itinerary: Itinerary,
    legs: list[_SelectedLeg],
    day_index: int,
    origin: MapPlace,
    destination: MapPlace,
    consumed: set[int],
) -> _SelectedLeg | None:
    matches = []
    for selected in legs:
        if selected.index in consumed or selected.day_index != day_index:
            continue
        leg = itinerary.transport[selected.index]
        if (
            _leg_endpoint_matches_place(
                itinerary, leg.from_name, leg.from_place_id, origin
            )
            and _leg_endpoint_matches_place(
                itinerary, leg.to_name, leg.to_place_id, destination
            )
        ):
            matches.append(selected)
    return matches[0] if len(matches) == 1 else None


def _leg_endpoint_matches_place(
    itinerary: Itinerary,
    name: str,
    place_id: str | None,
    expected: MapPlace,
) -> bool:
    if place_id:
        matches = [place for place in itinerary.map_places if place.id == place_id]
        if len(matches) != 1:
            return False
        resolved = matches[0]
        name_key = normalize_place(name)
        if name_key not in {
            normalize_place(resolved.name),
            normalize_place(resolved.query_name or ""),
        }:
            return False
    else:
        resolved = _unique_place(itinerary, name)
    return resolved is not None and resolved.id == expected.id


def _mismatched_leg_evidence(
    itinerary: Itinerary,
    origin: MapPlace,
    destination: MapPlace,
    day_index: int,
) -> str | None:
    for leg in itinerary.transport:
        if _mode(leg.mode) == "rail":
            continue
        assignment = _transport_day_index(leg, itinerary)
        if assignment.day_index == day_index or not assignment.duplicate_day_assignment:
            continue
        if (
            normalize_place(leg.from_name) == normalize_place(origin.name)
            and normalize_place(leg.to_name) == normalize_place(destination.name)
        ):
            return leg.source.evidence_id
    return None


def _known_internal_path(
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
    legs: list[_SelectedLeg],
    consumed: set[int],
    day_index: int,
    place_name: str,
    scope: str,
    *,
    expected_city: str | None = None,
    place_city_by_id: dict[str, str] | None = None,
) -> WalkingSegment | None:
    candidates = []
    base = normalize_place(place_name)
    for selected in legs:
        if selected.day_index != day_index or selected.index in consumed:
            continue
        leg = itinerary.transport[selected.index]
        if _mode(leg.mode) != "walking":
            continue
        start_key, end_key = normalize_place(leg.from_name), normalize_place(leg.to_name)
        if scope == "scenic":
            matches = (
                base and base in start_key and base in end_key
                and _is_entry_exit_pair(leg.from_name, leg.to_name)
            )
        else:
            matches = (
                base and base in start_key and base in end_key
                and _is_station_path(leg.from_name, leg.to_name)
            )
        if matches:
            candidates.append(selected)
    if len(candidates) != 1:
        return None
    selected = candidates[0]
    consumed.add(selected.index)
    segment = _segment_for_leg(
        itinerary, messages, selected, day_index, scope, place_name, f"{place_name}内部路径",
        expected_city=expected_city,
        place_city_by_id=place_city_by_id,
    )
    return segment if segment.status == "verified" else None


def _is_entry_exit_pair(start: str, end: str) -> bool:
    entry = re.compile(r"入口|进门|东门|西门|南门|北门|出入口")
    exit_ = re.compile(r"出口|出门|东门|西门|南门|北门|出入口")
    return normalize_place(start) != normalize_place(end) and bool(entry.search(start)) and bool(exit_.search(end))


def _is_station_path(start: str, end: str) -> bool:
    markers = re.compile(r"进站|出站|安检|检票|站台|候车|入口|出口|东门|西门|南门|北门")
    return normalize_place(start) != normalize_place(end) and bool(markers.search(start)) and bool(markers.search(end))


def _segment_for_leg(
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
    selected: _SelectedLeg,
    day_index: int,
    scope: str,
    from_name: str,
    to_name: str,
    *,
    expected_city: str | None = None,
    place_city_by_id: dict[str, str] | None = None,
) -> WalkingSegment:
    from agent.itinerary.evidence import _amap_artifact, _amap_evidence
    from agent.itinerary.routes import _amap_route_call_matches_endpoints

    leg = itinerary.transport[selected.index]
    evidence_id = leg.source.evidence_id
    if selected.unresolved_execution:
        return _pending(
            day_index, itinerary.days[day_index].date, scope, from_name, to_name,
            "重复路线缺少稳定执行标识，无法判断是同一段查询重试还是多次实际出行",
            evidence_id,
        )
    if selected.ambiguous_execution:
        checked = [
            _segment_for_leg(
                itinerary, messages,
                _SelectedLeg(index, selected.day_index, selected.duplicate_day_assignment),
                day_index, scope, from_name, to_name,
                expected_city=expected_city,
                place_city_by_id=place_city_by_id,
            )
            for index in selected.member_indexes
        ]
        if (
            checked
            and all(segment.status == "verified" for segment in checked)
            and len({segment.distance_m for segment in checked}) == 1
        ):
            return checked[0]
        return _pending(
            day_index, itinerary.days[day_index].date, scope, from_name, to_name,
            "同一计划执行存在多个不同来源的重复路线证据，结果不一致或未全部核验",
            evidence_id,
        )
    if leg.source.kind != "tool" or leg.source.tool != "data__amap_route" or not evidence_id:
        return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                        "当前路线没有唯一有效的高德路线证据", evidence_id)

    calls = []
    for message in messages:
        if message.get("role") == "assistant":
            calls.extend(call for call in message.get("tool_calls") or [] if call.get("id") == evidence_id)
    results = [
        message for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id") == evidence_id
    ]
    if len(calls) != 1 or len(results) != 1:
        return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                        "路线证据调用或结果不是唯一记录", evidence_id)
    function = calls[0].get("function") or {}
    if function.get("name") != "data__amap_route":
        return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                        "来源ID对应的不是高德路线调用", evidence_id)
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = None
    if not isinstance(arguments, dict):
        return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                        "高德路线参数不可解析", evidence_id)
    try:
        envelope = json.loads(results[0].get("content") or "")
    except (TypeError, json.JSONDecodeError):
        envelope = None
    if not isinstance(envelope, dict) or envelope.get("tool") != "data__amap_route" or envelope.get("ok") is not True:
        return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                        "高德路线结果未成功", evidence_id)
    meta = envelope.get("meta")
    if meta is not None and not isinstance(meta, dict):
        return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                        "高德路线结果引用格式无效", evidence_id)
    data = envelope.get("data")
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict) or not isinstance(data.get("routes"), list):
        reference = meta.get("ref") if isinstance(meta, dict) else None
        if isinstance(reference, str):
            artifact = _amap_artifact(reference)
            if artifact is not None:
                try:
                    artifact_data = json.loads(artifact)
                except json.JSONDecodeError:
                    artifact_data = None
                if isinstance(artifact_data, dict) and "tool" in artifact_data:
                    if (
                        artifact_data.get("tool") != "data__amap_route"
                        or artifact_data.get("ok") is not True
                    ):
                        artifact_data = None
                    else:
                        artifact_data = artifact_data.get("data")
                if isinstance(artifact_data, dict) and not isinstance(
                    artifact_data.get("routes"), list
                ):
                    artifact_data = artifact_data.get("data")
                if isinstance(artifact_data, str):
                    try:
                        artifact_data = json.loads(artifact_data)
                    except json.JSONDecodeError:
                        artifact_data = None
                if isinstance(artifact_data, dict) and isinstance(
                    artifact_data.get("routes"), list
                ):
                    data = artifact_data
    if not isinstance(data, dict) or not isinstance(data.get("routes"), list):
        return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                        "高德路线结果缺少候选", evidence_id)
    expected_mode = _mode(leg.mode)
    if _mode(arguments.get("mode")) != expected_mode or _mode(data.get("mode")) != expected_mode:
        return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                        "路线工具模式与已选方案不一致", evidence_id)
    target_city = (
        expected_city
        if expected_city is not None
        else _city_key(itinerary.request_summary.destination)
    )
    if _city_key(arguments.get("city")) != target_city:
        return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                        "路线查询城市与行程目的地不一致", evidence_id)
    if place_city_by_id is not None:
        from_place = (
            next((p for p in itinerary.map_places if p.id == leg.from_place_id), None)
            if leg.from_place_id
            else _unique_place(itinerary, leg.from_name)
        )
        to_place = (
            next((p for p in itinerary.map_places if p.id == leg.to_place_id), None)
            if leg.to_place_id
            else _unique_place(itinerary, leg.to_name)
        )
        for endpoint_place in (from_place, to_place):
            if endpoint_place is not None:
                ep_city = place_city_by_id.get(endpoint_place.id)
                if ep_city and ep_city != target_city:
                    return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                                    "路线查询城市与行程目的地不一致", evidence_id)
    if not _amap_route_call_matches_endpoints(leg, itinerary, messages):
        return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                        "高德路线起终点未绑定到当前唯一地点坐标", evidence_id)

    matching_indexes = []
    for index, route in enumerate(data["routes"]):
        if not isinstance(route, dict):
            continue
        isolated = json.dumps({"mode": data.get("mode"), "routes": [route]}, ensure_ascii=False)
        if _amap_evidence(leg, isolated):
            matching_indexes.append(index)
    if len(matching_indexes) != 1:
        return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                        "候选路线与已选方案不唯一", evidence_id)
    route_index = matching_indexes[0]
    distance = route_walking_distance_m(data, route_index=route_index)
    if distance is None:
        return _pending(day_index, itinerary.days[day_index].date, scope, from_name, to_name,
                        "所选路线没有有效步行距离米数", evidence_id, route_index)
    return WalkingSegment(
        id=_segment_id(
            day_index, itinerary.days[day_index].date, scope, from_name, to_name,
            evidence_id, route_index, leg.departure_window,
        ),
        day_index=day_index,
        scope=scope,
        from_name=from_name,
        to_name=to_name,
        status="verified",
        distance_m=distance,
        evidence_id=evidence_id,
        route_index=route_index,
    )


def _city_key(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    key = normalize_place(value)
    return re.sub(r"(?:特别行政区|自治区|自治州|省|市|区|县)$", "", key)


def _pending(
    day_index: int,
    day_date: str,
    scope: str,
    from_name: str,
    to_name: str | None,
    reason: str,
    evidence_id: str | None = None,
    route_index: int | None = None,
    execution: str | None = None,
) -> WalkingSegment:
    return WalkingSegment(
        id=_segment_id(
            day_index, day_date, scope, from_name, to_name or "", evidence_id,
            route_index, execution,
        ),
        day_index=day_index,
        scope=scope,
        from_name=from_name,
        to_name=to_name,
        status="pending",
        distance_m=None,
        evidence_id=evidence_id,
        route_index=route_index,
        reason=reason,
    )


def _segment_id(
    day_index: int,
    day_date: str,
    scope: str,
    from_name: str,
    to_name: str,
    evidence_id: str | None,
    route_index: int | None,
    execution: str | None = None,
) -> str:
    key = "|".join((
        str(day_index), day_date, scope, from_name, to_name,
        evidence_id or "", str(route_index), execution or "",
    ))
    return "walk-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _daily_coverage(
    day_index: int,
    day_date: str,
    limit_m: float,
    segments: list[WalkingSegment],
) -> DailyWalkingCoverage:
    unique: dict[str, WalkingSegment] = {}
    for segment in segments:
        unique.setdefault(segment.id, segment)
    rows = list(unique.values())
    known = sum(segment.distance_m or 0 for segment in rows if segment.status == "verified")
    missing = [segment.id for segment in rows if segment.status == "pending"]
    status = "exceeded" if known > limit_m else "pending" if missing else "within_limit"
    return DailyWalkingCoverage(
        day_index=day_index,
        date=day_date,
        limit_m=limit_m,
        known_distance_m=known,
        status=status,
        segments=rows,
        missing_segment_ids=missing,
    )
