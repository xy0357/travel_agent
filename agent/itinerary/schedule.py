"""Bind sourced route legs to places and check whether their time fits the plan."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

from agent.itinerary.evidence import _rail_result_rows
from agent.itinerary.rail_selection import rail_seats_available
from agent.itinerary.time_slots import parse_time_range
from agent.maps.navigation import weather_coordinates
from agent.maps.places import queryable_place
from agent.planning.messages import is_user_request
from agent.schemas import DayItem, Itinerary, TransportCoverage, TransportItem


@dataclass(frozen=True)
class OrderedPlace:
    name: str
    place_id: str | None = None


@dataclass(frozen=True)
class OrderedRouteEdge:
    day_index: int
    from_item_index: int
    to_item_index: int
    origin: OrderedPlace
    destination: OrderedPlace
    pending_reason: str | None = None

    @property
    def internal(self) -> bool:
        return self.from_item_index == self.to_item_index


def _ordered_activity_names(title: str, kind: str) -> list[str]:
    """Restore explicit revisits only when the existing parser agrees on all members."""
    from agent.maps.places import (
        _ACTIVITY_ANNOTATION,
        _DIRECTIONAL_SUBPLACE,
        _prefix_places,
        activity_places,
        included_activity_title_parts,
    )

    names = activity_places(title, kind)
    if not names:
        return names
    candidates: list[list[str]] = []
    included = included_activity_title_parts(title)
    if included:
        candidates.append([name for part in included for name in _ordered_activity_names(part, kind)])
    stops = re.fullmatch(r"(.*?)[（(]([^()（）]*(?:[、，,→+]|以及|与|及|和)[^()（）]*)[）)]", title)
    if stops and not re.search(r"雨具|防晒|带伞|注意|建议|准备|预约|休息|早餐|午餐|晚餐", stops[2]):
        primary = [] if "→" in stops[2] else _prefix_places(stops[1].strip(), kind)
        if primary:
            members = [part.strip() for part in re.split(r"[、，,→+]|与|以及|及|和", stops[2]) if part.strip()]
            candidates.append(primary + [
                f"{primary[0]}{name}" if _DIRECTIONAL_SUBPLACE.fullmatch(name) else name
                for name in members if not _ACTIVITY_ANNOTATION.fullmatch(name)
            ])
        else:
            candidates.append(_ordered_activity_names(stops[2], kind))
    split_title = re.sub(r"(?<=[口站门])至(?=[^()（）]{2,})", "→", title)
    parts = re.split(r"[&＆、，,→+]|与|以及|及|和|\s+[-–—－]\s+", split_title)
    if len(parts) > 1:
        candidates.append([name for part in parts for name in _ordered_activity_names(part.strip(), kind)])
    for candidate in candidates:
        if len(candidate) > len(names) and list(dict.fromkeys(candidate)) == names:
            return candidate
    return names


def ordered_item_places(itinerary: Itinerary, item: DayItem) -> tuple[list[OrderedPlace], str | None]:
    """Resolve explicit member order before using IDs; never order an ambiguous group."""
    from agent.maps.places import (
        activity_lodging_endpoint,
        activity_place_identities,
        normalize_place,
        place_identity_matches,
        resolve_unique_place_endpoint,
    )

    identifiers = list(dict.fromkeys(item.place_ids))
    names = _ordered_activity_names(item.title, item.kind)
    if not names:
        lodging = activity_lodging_endpoint(item.title)
        lodging_key = normalize_place(lodging) if lodging else ""
        matches = [
            place for place in itinerary.map_places
            if lodging_key and place.id in identifiers
            and lodging_key in {
                normalize_place(place.name),
                normalize_place(place.query_name or ""),
            }
            and place.source.kind == "tool" and place.source.tool == "data__amap_geocode"
            and place.source.evidence_id
        ]
        return ([OrderedPlace(matches[0].name, matches[0].id)] if len(matches) == 1 else []), None

    # A rail activity represents one endpoint of the train on that day.  The
    # model often writes the full ``origin→destination`` title but binds only
    # the station where the day continues.  Treating both station names as a
    # visited sequence creates a fake local edge (origin station→destination
    # station) and removes the unique arrival/departure anchor used for
    # self-arranged windows.  Use the direction implied by the request to keep
    # only the destination on the first travel day and the origin on the last.
    rail_activity = bool(
        item.kind.casefold() in {"rail", "train", "flight"}
        or re.search(r"高铁|铁路|动车|火车|列车|航班", item.title)
    )
    if rail_activity and len(names) >= 2 and len(itinerary.days) > 0:
        request_origin = normalize_place(itinerary.request_summary.origin or "")
        request_destination = normalize_place(itinerary.request_summary.destination or "")
        first_key, last_key = normalize_place(names[0]), normalize_place(names[-1])
        endpoint_name: str | None = None
        if request_origin and request_destination:
            if request_origin in first_key and request_destination in last_key:
                endpoint_name = names[-1]
            elif request_destination in first_key and request_origin in last_key:
                endpoint_name = names[0]
        if endpoint_name is None:
            day = next((day for day in itinerary.days if any(entry is item for entry in day.items)), None)
            if day is not None and len(names) >= 2:
                if day.date == itinerary.request_summary.start_date and day.date != itinerary.request_summary.end_date:
                    endpoint_name = names[-1]
                elif day.date == itinerary.request_summary.end_date and day.date != itinerary.request_summary.start_date:
                    endpoint_name = names[0]
                elif day.date == itinerary.request_summary.start_date == itinerary.request_summary.end_date:
                    start = _interval(item.time_slot)
                    endpoint_name = names[-1] if start and start[0] < 12 * 60 else names[0]
        if endpoint_name is not None:
            endpoint = resolve_unique_place_endpoint(endpoint_name, linked := [
                place for place in itinerary.map_places if place.id in identifiers
            ])
            if endpoint is not None:
                return [OrderedPlace(endpoint.name, endpoint.id)], None
            return [OrderedPlace(endpoint_name)], None
    identities = activity_place_identities(
        item.title, item.kind,
        [row.name for row in itinerary.place_coverage if row.required],
        [value for place in itinerary.map_places for value in (place.query_name, place.name) if value],
    )
    context_parents = {parent for _, parent in identities if parent}
    if context_parents and not re.search(r"→|先.{0,30}(?:再|然后|接着)", item.title):
        names = [
            name for name, parent in identities
            if parent or not any(place_identity_matches(context, name) for context in context_parents)
        ]
        identifiers = [identifier for identifier in identifiers if not any(
            place.id == identifier and any(
                place_identity_matches(parent, value)
                for parent in context_parents for value in (place.name, place.query_name or "") if value
            )
            for place in itinerary.map_places
        )]
    if not identifiers:
        return [OrderedPlace(name) for name in names], None
    linked = [place for place in itinerary.map_places if place.id in identifiers]
    if len(linked) != len(identifiers) or len({place.id for place in linked}) != len(linked):
        return [OrderedPlace(name) for name in names], "活动成员地点身份未能唯一确认。"
    if len(names) == len(identifiers) == 1:
        place = linked[0]
        if (place.source.kind == "tool" and place.source.tool == "data__amap_geocode"
                and place.source.evidence_id):
            return [OrderedPlace(place.name, place.id)], None
    resolved = [resolve_unique_place_endpoint(name, linked) for name in names]
    if len(names) == 1 and resolved[0] and len(identifiers) > 1:
        # A parent prefix can locate one child (西湖断桥), without a parent→child visit.
        name_key = normalize_place(names[0])
        context = [place for place in linked if place.id != resolved[0].id]
        if all(place.query_name and name_key.startswith(normalize_place(place.query_name))
               for place in context):
            return [OrderedPlace(names[0], resolved[0].id)], None
    if (any(place is None for place in resolved)
            or {place.id for place in resolved if place is not None} != set(identifiers)):
        return [OrderedPlace(name) for name in names], "活动成员或访问顺序未能唯一确认。"
    return [OrderedPlace(place.name, place.id) for place in resolved], None


def ordered_route_edges(itinerary: Itinerary) -> tuple[list[OrderedRouteEdge], list[dict]]:
    """Return adjacent directed day-scoped edges with their activity provenance."""
    from agent.maps.places import normalize_place

    edges: list[OrderedRouteEdge] = []
    warnings: list[dict] = []
    for day_index, day in enumerate(itinerary.days):
        previous: tuple[int, OrderedPlace, str | None] | None = None
        for item_index, item in enumerate(day.items):
            members, reason = ordered_item_places(itinerary, item)
            if reason:
                warnings.append({
                    "code": "route_order_unverified", "day_index": day_index,
                    "related_paths": [f"/days/{day_index}/items/{item_index}/place_ids"],
                    "message": f"第{day_index + 1}天活动“{item.title}”的地点身份或访问顺序待确认。",
                })
            for member in members:
                if previous:
                    previous_index, origin, previous_reason = previous
                    same = (origin.place_id == member.place_id if origin.place_id and member.place_id
                            else normalize_place(origin.name) == normalize_place(member.name))
                    if not same:
                        edges.append(OrderedRouteEdge(
                            day_index, previous_index, item_index, origin, member,
                            previous_reason or reason,
                        ))
                previous = item_index, member, reason
    return edges, warnings


def _explicit_visit_order_conflicts(itinerary: Itinerary, messages: list[dict] | None) -> list[dict]:
    """Check explicit two-place user orders only for unique same-day visits."""
    from agent.maps.places import (
        activity_places,
        normalize_place,
        resolve_unique_place_endpoint,
    )

    aliases: dict[str, set[str]] = {}
    visits: dict[str, list[tuple[int, int, int, OrderedPlace]]] = {}
    for day_index, day in enumerate(itinerary.days):
        for item_index, item in enumerate(day.items):
            members, reason = ordered_item_places(itinerary, item)
            if reason:
                continue
            for member_index, member in enumerate(members):
                key = member.place_id or normalize_place(member.name)
                visits.setdefault(key, []).append((day_index, item_index, member_index, member))
                names = {member.name}
                if member.place_id:
                    place = next(place for place in itinerary.map_places if place.id == member.place_id)
                    names.update((place.name, place.query_name or ""))
                    for name in activity_places(item.title, item.kind):
                        match = resolve_unique_place_endpoint(name, itinerary.map_places)
                        if match and match.id == member.place_id:
                            names.add(name)
                for name in names - {""}:
                    aliases.setdefault(name, set()).add(key)
    names = "|".join(re.escape(name) for name, keys in sorted(
        aliases.items(), key=lambda row: len(row[0]), reverse=True,
    ) if len(keys) == 1)
    if not names:
        return []
    pattern = re.compile(
        rf"先(?:去|游览|参观|到访|逛|到)\s*(?P<first>{names})\s*[，,、]?\s*"
        rf"(?:再|然后|接着)(?:去|游览|参观|到访|逛|到)?\s*(?P<second>{names})"
        r"(?=$|[\s，,。.!！；;？?])"
    )
    latest: dict[frozenset[str], tuple[str, str, str, str]] = {}
    for message in messages or []:
        text = message.get("content")
        if not is_user_request(message) or not isinstance(text, str):
            continue
        text = text.lstrip()
        for match in pattern.finditer(text):
            if re.search(r"不要|不是|避免|别|不", text[max(0, match.start() - 4):match.start()]):
                continue
            first, second = match.group("first", "second")
            first_key, second_key = next(iter(aliases[first])), next(iter(aliases[second]))
            if first_key != second_key:
                latest[frozenset((first_key, second_key))] = first_key, second_key, first, second
    conflicts = []
    for first_key, second_key, first_name, second_name in latest.values():
        # Repeated or multi-day visits do not identify one pair to constrain.
        if len(visits[first_key]) != 1 or len(visits[second_key]) != 1:
            continue
        first, second = visits[first_key][0], visits[second_key][0]
        if first[0] != second[0] or first[:3] < second[:3]:
            continue
        paths = list(dict.fromkeys(f"/days/{row[0]}/items/{row[1]}/title" for row in (first, second)))
        conflicts.append({
            "code": "visit_order_mismatch", "day_index": first[0],
            "path": paths[0], "related_paths": paths,
            "from_place_id": first[3].place_id, "to_place_id": second[3].place_id,
            "requested_order": [first_name, second_name], "actual_order": [second_name, first_name],
            "message": f"第{first[0] + 1}天地点顺序与用户明确要求不符：应先{first_name}，再{second_name}。",
            "suggested_changes": [],
        })
    return conflicts


def _intercity_station_schedule(
    itinerary: Itinerary,
) -> tuple[
    list[tuple[TransportItem, int | None]],
    str,
    str,
    set[int],
    tuple[TransportItem, int | None] | None,
    tuple[TransportItem, int | None] | None,
    set[int],
]:
    """Resolve active intercity rail legs and days with incoming rail arrivals."""
    from agent.maps.places import intercity_city_key

    intercity = [
        (leg, leg.day_index)
        for leg in itinerary.transport
        if _is_intercity_mode(leg.mode)
    ]
    for parent in itinerary.transport:
        if not _is_intercity_mode(parent.mode):
            continue
        intercity.extend(
            (step, None)
            for step in parent.route_steps
            if step.source.kind == "tool"
            and step.source.tool == "rail__get-tickets"
            and _is_intercity_mode(step.mode)
        )
        intercity.extend(
            (step, None)
            for step in parent.alternatives
            if step.source.kind == "tool"
            and step.source.tool == "rail__get-tickets"
            and _station_key(step.from_name) == _station_key(parent.to_name)
            and _station_key(step.to_name) == _station_key(parent.from_name)
            and _is_intercity_mode(step.mode)
        )
    origin = re.sub(r"[省市\s/]", "", (itinerary.request_summary.origin or "").split("/")[-1])
    destination = re.sub(r"[省市\s/]", "", itinerary.request_summary.destination or "")
    deduplicated: list[tuple[TransportItem, int | None]] = []
    seen_sourced_legs: set[tuple[str, str, str]] = set()
    for leg, leg_day_index in intercity:
        evidence_id = leg.source.evidence_id
        if leg.source.kind == "tool" and evidence_id:
            key = (_station_key(leg.from_name), _station_key(leg.to_name), evidence_id)
            if key in seen_sourced_legs:
                continue
            seen_sourced_legs.add(key)
        deduplicated.append((leg, leg_day_index))
    intercity = deduplicated
    origin_key = intercity_city_key(origin) if origin else ""
    destination_key = intercity_city_key(destination) if destination else ""

    def _matches_city_station(station_name: str, city_name: str, city_key: str, *, allow_alias: bool) -> bool:
        if not city_name:
            return False
        if city_name in station_name:
            return True
        return bool(allow_alias and city_key and intercity_city_key(station_name) == city_key)

    outgoing = next(
        (
            row
            for row in reversed(intercity)
            if _matches_city_station(
                row[0].to_name,
                origin,
                origin_key,
                allow_alias=(len(intercity) > 1 or row[1] is not None),
            )
        ),
        None,
    )
    chained_predecessors = {
        id(leg_a)
        for idx_a, (leg_a, day_a) in enumerate(intercity)
        for leg_b, day_b in intercity[idx_a + 1 :]
        if (day_a if day_a is not None else 0) == (day_b if day_b is not None else 0)
        and (not outgoing or leg_b is not outgoing[0])
        and intercity_city_key(leg_a.to_name)
        and intercity_city_key(leg_a.to_name) == intercity_city_key(leg_b.from_name)
        # Same-day roundtrips (A -> B and B -> A) are return journeys, never transfer chains.
        and intercity_city_key(leg_a.from_name) != intercity_city_key(leg_b.to_name)
        and (not destination_key or intercity_city_key(leg_a.to_name) != destination_key)
    }
    incoming = next(
        (
            row
            for row in intercity
            if id(row[0]) not in chained_predecessors
            and not _matches_city_station(
                row[0].to_name,
                origin,
                origin_key,
                allow_alias=(len(intercity) > 1 or row[1] is not None),
            )
        ),
        None,
    )
    if incoming and not outgoing and destination:
        outgoing = next(
            (
                row
                for row in reversed(intercity)
                if row is not incoming
                and _matches_city_station(
                    row[0].from_name,
                    destination,
                    destination_key,
                    allow_alias=True,
                )
            ),
            None,
        )
    arrival_days: set[int] = set()
    if incoming and itinerary.days:
        in_day = (
            incoming[1]
            if incoming[1] is not None and 0 <= incoming[1] < len(itinerary.days)
            else 0
        )
        arrival_days.add(in_day)
    for leg, leg_day_index in intercity:
        if id(leg) in chained_predecessors or (incoming and leg is incoming[0]) or (outgoing and leg is outgoing[0]):
            continue
        if leg_day_index is None or not 0 <= leg_day_index < len(itinerary.days):
            continue
        interval = _interval(leg.departure_window or "")
        sight_ends = [
            slot[1]
            for item in itinerary.days[leg_day_index].items
            if _kind(item) not in _NON_TRANSPORT_KINDS | _TRANSPORT_KINDS
            and (slot := _interval(item.time_slot)) is not None
        ]
        last_sight_end = max(sight_ends, default=None)
        if not (interval is not None and last_sight_end is not None and last_sight_end <= interval[0]):
            arrival_days.add(leg_day_index)
    return intercity, origin, destination, chained_predecessors, incoming, outgoing, arrival_days


def _prior_lodging_items(itinerary: Itinerary, day_index: int) -> list[DayItem]:
    from agent.maps.places import normalize_place

    if day_index <= 0 or day_index >= len(itinerary.days):
        return []
    items: list[DayItem] = []
    seen_keys: set[tuple[str, tuple[str, ...]]] = set()
    for item in itinerary.days[day_index - 1].items:
        if item.kind.casefold() in {"stay", "hotel", "lodging"}:
            key = (normalize_place(item.title), tuple(item.place_ids or ()))
            if key not in seen_keys:
                seen_keys.add(key)
                items.append(item)
    for row in itinerary.stay_anchors or []:
        if not isinstance(row, dict) or row.get("day_index") != day_index - 1:
            continue
        kind = str(row.get("kind") or "stay").strip().casefold()
        if kind not in {"stay", "hotel", "lodging", "accommodation", "overnight", "sleep"}:
            continue
        title = str(row.get("title") or "住宿").strip() or "住宿"
        place_ids = [
            str(pid) for pid in (row.get("place_ids") or []) if isinstance(pid, str) and pid
        ]
        key = (normalize_place(title), tuple(place_ids))
        if key in seen_keys or any(
            existing_title == key[0] and (not existing_pids or not key[1])
            for existing_title, existing_pids in seen_keys
        ):
            continue
        seen_keys.add(key)
        raw_source = row.get("source") if isinstance(row.get("source"), dict) else {"kind": "inference"}
        raw_geo = row.get("geo") if isinstance(row.get("geo"), dict) else None
        items.append(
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
    return items


def _prior_lodging_places(
    itinerary: Itinerary, item: DayItem
) -> tuple[list[OrderedPlace], str | None]:
    from agent.maps.places import normalize_place

    members, reason = ordered_item_places(itinerary, item)
    if reason or members:
        return members, reason
    identifiers = list(dict.fromkeys(item.place_ids))
    if not identifiers:
        return [], None
    stripped_title = re.sub(
        r"^(?:早餐|午餐|晚餐|用餐|餐饮|住宿|入住|酒店|民宿|旅馆|宾馆|晚餐与返回|返回)[：:\s、-]*",
        "",
        item.title.strip(),
    ).strip()
    title_keys = {
        key
        for key in (normalize_place(item.title), normalize_place(stripped_title))
        if key
    }
    matches = [
        place
        for place in itinerary.map_places
        if place.id in identifiers
        and place.source.kind == "tool"
        and place.source.tool == "data__amap_geocode"
        and place.source.evidence_id
        and (
            not title_keys
            or normalize_place(place.name) in title_keys
            or normalize_place(place.query_name or "") in title_keys
        )
    ]
    if len(matches) == 1:
        return [OrderedPlace(matches[0].name, matches[0].id)], None
    return [], None


def prior_lodging_departure_edges(
    itinerary: Itinerary,
    *,
    arrival_days: set[int] | None = None,
) -> list[tuple[int, OrderedPlace, OrderedPlace]]:
    """Return cross-day morning lodging -> first-sight edges for days without rail arrival."""
    from agent.maps.places import normalize_place

    if len(itinerary.days) < 2:
        return []
    resolved_arrival_days = (
        _intercity_station_schedule(itinerary)[6] if arrival_days is None else arrival_days
    )
    edges: list[tuple[int, OrderedPlace, OrderedPlace]] = []
    for day_index in range(1, len(itinerary.days)):
        if day_index in resolved_arrival_days:
            continue
        prior_lodging = _prior_lodging_items(itinerary, day_index)
        if len(prior_lodging) != 1:
            continue
        prior_members, prior_reason = _prior_lodging_places(itinerary, prior_lodging[0])
        if prior_reason or len(prior_members) != 1 or not prior_members[0].place_id:
            continue
        first_sight: OrderedPlace | None = None
        for item in itinerary.days[day_index].items:
            if item.kind.casefold() in {"stay", "hotel", "lodging"}:
                continue
            members, reason = ordered_item_places(itinerary, item)
            if not reason and members:
                first_sight = members[0]
                break
        if (
            first_sight is not None
            and first_sight.place_id
            and normalize_place(prior_members[0].name) != normalize_place(first_sight.name)
        ):
            edges.append((day_index, prior_members[0], first_sight))
    return edges


def prior_lodging_rail_departure_edges(
    itinerary: Itinerary,
    *,
    arrival_days: set[int] | None = None,
) -> list[tuple[int, OrderedPlace, str]]:
    """Return cross-day morning lodging -> departure-station edges on intercity transit days."""
    from agent.maps.places import intercity_city_key, normalize_place

    if len(itinerary.days) < 2:
        return []
    (
        intercity,
        _origin,
        _destination,
        chained_predecessors,
        _incoming,
        outgoing,
        resolved_arrival_days,
    ) = _intercity_station_schedule(itinerary)
    target_arrival_days = resolved_arrival_days if arrival_days is None else arrival_days
    edges: list[tuple[int, OrderedPlace, str]] = []
    for day_index in range(1, len(itinerary.days)):
        if day_index not in target_arrival_days:
            continue
        prior_lodging = _prior_lodging_items(itinerary, day_index)
        if len(prior_lodging) != 1:
            continue
        prior_members, prior_reason = _prior_lodging_places(itinerary, prior_lodging[0])
        if prior_reason or len(prior_members) != 1 or not prior_members[0].place_id:
            continue
        day_sight_ends = [
            slot[1]
            for item in itinerary.days[day_index].items
            if _kind(item) not in _NON_TRANSPORT_KINDS | _TRANSPORT_KINDS
            and (slot := _interval(item.time_slot)) is not None
        ]
        last_sight_end = max(day_sight_ends, default=None)
        morning_legs: list[tuple[TransportItem, str, str]] = []
        for leg, leg_day_index in intercity:
            if (
                id(leg) in chained_predecessors
                or (outgoing and leg is outgoing[0])
                or leg.source.kind != "tool"
                or leg_day_index != day_index
            ):
                continue
            from_name = (leg.from_name or "").strip()
            to_name = (leg.to_name or "").strip()
            if not from_name or not to_name:
                continue
            from_key = intercity_city_key(from_name)
            to_key = intercity_city_key(to_name)
            if not from_key or not to_key or from_key == to_key:
                continue
            interval = _interval(leg.departure_window or "")
            if (
                interval is not None
                and last_sight_end is not None
                and last_sight_end <= interval[0]
            ):
                continue
            morning_legs.append((leg, from_key, to_key))
        if len(morning_legs) != 1:
            continue
        morning_leg, from_key, to_key = morning_legs[0]
        prev_sight_ends = [
            slot[1]
            for item in itinerary.days[day_index - 1].items
            if _kind(item) not in _NON_TRANSPORT_KINDS | _TRANSPORT_KINDS
            and (slot := _interval(item.time_slot)) is not None
        ]
        prev_last_sight_end = max(prev_sight_ends, default=None)
        arrived_prev_evening = any(
            prev_leg_day == day_index - 1
            and intercity_city_key(prev_leg.to_name) == to_key
            and (prev_interval := _interval(prev_leg.departure_window or "")) is not None
            and prev_last_sight_end is not None
            and prev_last_sight_end <= prev_interval[0]
            for prev_leg, prev_leg_day in intercity
        )
        if arrived_prev_evening:
            continue
        prior_name = prior_members[0].name
        if to_key in prior_name and from_key not in prior_name:
            continue
        if normalize_place(prior_name) == normalize_place(morning_leg.from_name):
            continue
        edges.append((day_index, prior_members[0], morning_leg.from_name))
    return edges


def required_transport(
    itinerary: Itinerary, *, one_way: bool = False
) -> list[TransportCoverage]:
    """Keep the whole ordered journey, including revisits and unlocated places."""
    from agent.maps.places import normalize_place

    previous = {leg.id: leg for leg in itinerary.transport_coverage}
    requirements: list[TransportCoverage] = []
    explicit_local_modes: dict[tuple[str, str], set[str]] = {}
    for leg in itinerary.transport:
        for segment in (leg, *leg.route_steps):
            if (
                _is_rail_mode(segment.mode)
                or getattr(segment, "status", None) == "self_arranged"
                or segment.source.note == "系统识别的待查询路段，不是路线查询结果"
                or not segment.from_name
                or not segment.to_name
                or not segment.mode
            ):
                continue
            pair = (
                normalize_place(segment.from_name),
                normalize_place(segment.to_name),
            )
            explicit_local_modes.setdefault(pair, set()).add(segment.mode)

    def add(
        day_index: int,
        first: str,
        second: str,
        kind: str = "local",
        mode: str = "transit",
        identity_suffix: str | None = None,
    ) -> TransportCoverage | None:
        if not first or not second or (
            normalize_place(first) == normalize_place(second)
            and not (kind == "local" and identity_suffix)
        ):
            return None
        day_date = itinerary.days[day_index].date
        id_mode = f"{mode}|{identity_suffix}" if identity_suffix else mode
        identifier = stable_leg_id(day_index, day_date, normalize_place(first), normalize_place(second), id_mode)
        prior = previous.get(identifier)
        requirements.append(TransportCoverage(
            id=identifier, day_index=day_index, date=day_date,
            from_name=first, to_name=second, mode=mode, kind=kind,
            status=prior.status if prior else "pending",
            reason=prior.reason if prior else None,
            evidence_id=prior.evidence_id if prior else None,
            departure_window=prior.departure_window if prior else None,
            arrival_deadline=prior.arrival_deadline if prior else None,
            recommended_mode=prior.recommended_mode if prior else None,
            window_scope=prior.window_scope if prior else "transfer",
        ))
        return requirements[-1]

    daily_names = [
        [place.name for item in day.items for place in ordered_item_places(itinerary, item)[0]]
        for day in itinerary.days
    ]
    daily_sight_names = [
        [
            place.name
            for item in day.items
            if item.kind.casefold() not in {"stay", "hotel", "lodging"}
            for place in ordered_item_places(itinerary, item)[0]
        ]
        for day in itinerary.days
    ]
    (
        intercity,
        origin,
        destination,
        chained_predecessors,
        incoming,
        outgoing,
        arrival_days,
    ) = _intercity_station_schedule(itinerary) if itinerary.days else (
        [], "", "", set(), None, None, set()
    )
    for day_index, prior_place, first_sight in prior_lodging_departure_edges(
        itinerary, arrival_days=arrival_days
    ):
        modes = explicit_local_modes.get(
            (normalize_place(prior_place.name), normalize_place(first_sight.name)),
            set(),
        )
        mode = next(iter(modes)) if len(modes) == 1 else "transit"
        distinct_same_name = bool(
            prior_place.place_id
            and first_sight.place_id
            and prior_place.place_id != first_sight.place_id
            and normalize_place(prior_place.name) == normalize_place(first_sight.name)
        )
        add(
            day_index,
            prior_place.name,
            first_sight.name,
            mode=mode,
            identity_suffix=(
                f"{prior_place.place_id}|{first_sight.place_id}"
                if distinct_same_name
                else None
            ),
        )
    for day_index, prior_place, station_name in prior_lodging_rail_departure_edges(
        itinerary, arrival_days=arrival_days
    ):
        modes = explicit_local_modes.get(
            (normalize_place(prior_place.name), normalize_place(station_name)),
            set(),
        )
        mode = next(iter(modes)) if len(modes) == 1 else "transit"
        add(day_index, prior_place.name, station_name, "departure", mode=mode)
    edges, _ = ordered_route_edges(itinerary)
    for edge in edges:
        first, second = edge.origin.name, edge.destination.name
        modes = explicit_local_modes.get((normalize_place(first), normalize_place(second)), set())
        mode = next(iter(modes)) if len(modes) == 1 else "transit"
        distinct_same_name = (
            edge.origin.place_id and edge.destination.place_id
            and edge.origin.place_id != edge.destination.place_id
            and normalize_place(first) == normalize_place(second)
        )
        requirement = add(
            edge.day_index, first, second, mode=mode,
            identity_suffix=(f"{edge.origin.place_id}|{edge.destination.place_id}"
                             if distinct_same_name else None),
        )
        if requirement and edge.pending_reason:
            requirement.status = "pending"
            requirement.reason = edge.pending_reason
            requirement.evidence_id = None
    if not itinerary.days:
        return requirements
    if incoming:
        in_day = (
            incoming[1]
            if incoming[1] is not None and 0 <= incoming[1] < len(itinerary.days)
            else 0
        )
        target_names = daily_sight_names[in_day] or daily_names[in_day]
        if target_names and queryable_place(incoming[0].to_name):
            add(in_day, incoming[0].to_name, target_names[0], "arrival")
    if outgoing and (daily_sight_names[-1] or daily_names[-1]) and queryable_place(outgoing[0].from_name):
        last_names = daily_sight_names[-1] or daily_names[-1]
        add(len(itinerary.days) - 1, last_names[-1], outgoing[0].from_name, "departure")
    for leg, leg_day_index in intercity:
        if id(leg) in chained_predecessors or (incoming and leg is incoming[0]) or (outgoing and leg is outgoing[0]):
            continue
        if leg_day_index is None or not 0 <= leg_day_index < len(itinerary.days):
            continue
        day_sights = daily_sight_names[leg_day_index] or daily_names[leg_day_index]
        if not day_sights:
            continue
        interval = _interval(leg.departure_window or "")
        sight_ends = [
            slot[1]
            for item in itinerary.days[leg_day_index].items
            if _kind(item) not in _NON_TRANSPORT_KINDS | _TRANSPORT_KINDS
            and (slot := _interval(item.time_slot)) is not None
        ]
        last_sight_end = max(sight_ends, default=None)
        if interval is not None and last_sight_end is not None and last_sight_end <= interval[0]:
            add(leg_day_index, day_sights[-1], leg.from_name, "departure")
        else:
            add(leg_day_index, leg.to_name, day_sights[0], "arrival")
    intercity_entries: list[tuple[TransportItem, int, str | None]] = []
    for leg, leg_day_index in intercity:
        return_direction = (
            bool(origin and destination)
            and destination in re.sub(r"[省市\s/]", "", leg.from_name)
            and origin in re.sub(r"[省市\s/]", "", leg.to_name)
        )
        index = (
            len(itinerary.days) - 1
            if return_direction
            else leg_day_index
            if leg_day_index is not None and 0 <= leg_day_index < len(itinerary.days)
            else len(itinerary.days) - 1 if outgoing and leg is outgoing[0] else 0
        )
        evidence_id = leg.source.evidence_id if leg.source.kind == "tool" else None
        intercity_entries.append((leg, index, evidence_id))
    evidence_by_identity: dict[tuple[int, str, str, str], set[str]] = {}
    for leg, index, evidence_id in intercity_entries:
        if not evidence_id:
            continue
        identity = (
            index,
            normalize_place(leg.from_name),
            normalize_place(leg.to_name),
            leg.mode.casefold(),
        )
        evidence_by_identity.setdefault(identity, set()).add(evidence_id)
    for leg, index, evidence_id in intercity_entries:
        identity = (
            index,
            normalize_place(leg.from_name),
            normalize_place(leg.to_name),
            leg.mode.casefold(),
        )
        suffix = evidence_id if len(evidence_by_identity.get(identity, set())) > 1 else None
        add(index, leg.from_name, leg.to_name, "intercity", leg.mode, suffix)
    if origin and incoming and not outgoing and not one_way:
        # A return query needs an actual departure station/date, not an invented train.
        add(len(itinerary.days) - 1, itinerary.request_summary.destination, itinerary.request_summary.origin or "", "intercity", incoming[0].mode)
    return list({leg.id: leg for leg in requirements}.values())

_CLOCK = re.compile(r"(?<!\d)(\d{1,2})\s*[:：]\s*(\d{2})\s*[-–—至]\s*(\d{1,2})\s*[:：]\s*(\d{2})(?!\d)")
_CLOCK_RANGE_TEXT = re.compile(r"(?<!\d)(\d{1,2}\s*[:：]\s*\d{2})\s*[-–—至]\s*(\d{1,2}\s*[:：]\s*\d{2})(?!\d)")
_LOCAL_ROUTE_TOOLS = {
    "data__amap_route",
    "osm__routeDistance",
    "osm__route_details",
    "osm__distance_matrix",
    "osm__optimize_trip",
}
ADVISORY_ACTIVITY_TOOLS = {"rednote__search_notes", "rednote__get_note_content"}
# Geocoding proves the identity/location of a place, but it does not prove how
# long a visit must last. Such activities may yield time to a verified train.
TIME_ADJUSTABLE_ACTIVITY_TOOLS = ADVISORY_ACTIVITY_TOOLS | {"data__amap_geocode"}
_MODE_BUFFER_MIN = {"walking": 5, "walk": 5, "步行": 5, "transit": 10, "bus": 10, "公交": 10, "subway": 10, "drive": 10, "驾车": 10, "taxi": 10}
_NON_TRANSPORT_KINDS = {"meal", "rest", "break", "shopping", "stay", "hotel", "lodging"}
_TRANSPORT_KINDS = {"transport", "transit", "commute", "rail", "flight"}
# 保留重构前的导出契约；固定时段判定仍使用用户要求与实际证据。
_LOCKED_TIME_MARKERS = ("预约", "已订", "已确认", "车次", "航班", "班次", "检票", "登机", "出发时间")
def stable_leg_id(day_index: int, day_date: str, from_place_id: str, to_place_id: str, mode: str) -> str:
    """Return an itinerary-local ID for one directed leg and selected mode."""
    key = "|".join((str(day_index), day_date, from_place_id, to_place_id, mode.casefold()))
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
    return f"leg_{digest}"


def split_reverse_rail_steps(
    itinerary: Itinerary,
    *,
    messages: list[dict] | None = None,
) -> None:
    """Separate a mixed outbound/return rail parent only from exact saved evidence."""
    if not messages:
        return
    from agent.itinerary.evidence import (
        _rail_fact_evidence_id,
        _unselected_roundtrip_summary,
    )
    from agent.maps.places import intercity_city_key

    origin = intercity_city_key(itinerary.request_summary.origin or "")
    destination = intercity_city_key(itinerary.request_summary.destination or "")
    if not origin or not destination or origin == destination:
        return

    additions: list[TransportItem] = []
    for parent in list(itinerary.transport):
        if (
            not _is_rail_mode(parent.mode)
            or parent.source.kind != "tool"
            or parent.source.tool != "rail__get-tickets"
            or not parent.from_name
            or not parent.to_name
        ):
            continue

        parent_pair = (
            intercity_city_key(parent.from_name),
            intercity_city_key(parent.to_name),
        )
        parent_is_outbound = parent_pair == (origin, destination)
        parent_is_return = parent_pair == (destination, origin)
        if parent_is_outbound == parent_is_return:
            continue

        verified: dict[int, str] = {}
        nested = list(parent.route_steps)
        for step_index, step in enumerate(nested):
            if (
                step.source.kind != "tool"
                or step.source.tool != "rail__get-tickets"
                or not _is_rail_mode(step.mode)
            ):
                continue
            step_pair = (
                intercity_city_key(step.from_name),
                intercity_city_key(step.to_name),
            )
            same_direction = step_pair == parent_pair
            reverse_direction = step_pair == parent_pair[::-1]
            if not same_direction and not reverse_direction:
                continue
            travel_date = (
                itinerary.request_summary.start_date
                if step_pair == (origin, destination)
                else itinerary.request_summary.end_date
            )
            if not travel_date:
                continue
            evidence_id = _rail_fact_evidence_id(
                step, messages, step.source.evidence_id, travel_date,
                step.from_name, step.to_name,
            )
            if evidence_id and _rail_step_result_is_unique(
                step, messages, evidence_id, travel_date, itinerary.request_summary.travelers
            ):
                verified[step_index] = evidence_id

        reverse_indexes = [
            step_index for step_index in verified
            if (
                intercity_city_key(nested[step_index].from_name),
                intercity_city_key(nested[step_index].to_name),
            ) == parent_pair[::-1]
        ]
        # Several verified return choices are alternatives, not simultaneous legs.
        promoted_reverse = reverse_indexes if len(reverse_indexes) == 1 else []
        for step_index in promoted_reverse:
            step = nested[step_index]
            evidence_id = verified[step_index]
            step_pair = (
                intercity_city_key(step.from_name),
                intercity_city_key(step.to_name),
            )
            leg_date = (
                itinerary.request_summary.start_date
                if step_pair == (origin, destination)
                else itinerary.request_summary.end_date
            )
            return_day_indexes = [
                index for index, day in enumerate(itinerary.days)
                if day.date == leg_date
            ]
            if len(return_day_indexes) != 1:
                continue
            if any(
                leg.source.evidence_id == evidence_id
                and leg.from_name == step.from_name
                and leg.to_name == step.to_name
                for leg in itinerary.transport
            ):
                continue
            step.source.evidence_id = evidence_id
            additions.append(TransportItem(
                mode=step.mode,
                from_name=step.from_name,
                to_name=step.to_name,
                duration_min=step.duration_min,
                fare_cny=step.fare_cny,
                summary=step.instruction,
                day_index=return_day_indexes[0],
                departure_window=step.time_window,
                route_steps=[step],
                source=step.source.model_copy(deep=True),
            ))

        # A nested outbound step can repair the parent only when it matches its
        # exact station pair and is the single verified primary route step.
        primary_indexes = [
            step_index for step_index in verified
            if step_index < len(parent.route_steps)
            and nested[step_index].from_name
            and nested[step_index].to_name
            and _station_key(nested[step_index].from_name) == _station_key(parent.from_name)
            and _station_key(nested[step_index].to_name) == _station_key(parent.to_name)
        ]
        if (
            len(primary_indexes) == 1
            and promoted_reverse
            and not _unselected_roundtrip_summary(parent.summary or "")
        ):
            primary = nested[primary_indexes[0]]
            evidence_id = verified[primary_indexes[0]]
            if parent.source.evidence_id not in {None, evidence_id}:
                continue
            primary.source.evidence_id = evidence_id
            parent.mode = primary.mode
            parent.duration_min = primary.duration_min
            parent.fare_cny = primary.fare_cny
            parent.departure_window = primary.time_window
            parent.day_index = next((
                index for index, day in enumerate(itinerary.days)
                if day.date == itinerary.request_summary.start_date
            ), parent.day_index)
            parent.summary = primary.instruction
            parent.source = primary.source.model_copy(deep=True)
            parent.route_steps[:] = [
                step for step in parent.route_steps
                if step is primary
                or (
                    not _is_rail_mode(step.mode)
                    and not (
                        step.source.kind == "tool"
                        and step.source.tool == "rail__get-tickets"
                    )
                )
            ]
            parent.alternatives[:] = [
                step for step in parent.alternatives
                if (
                    intercity_city_key(step.from_name),
                    intercity_city_key(step.to_name),
                ) == parent_pair
            ]

    itinerary.transport.extend(additions)


def _rail_step_result_is_unique(
    step,
    messages: list[dict],
    evidence_id: str,
    travel_date: str,
    travelers: int | None = None,
) -> bool:
    """Require one exact rail call/result pair and an available selected seat."""
    calls = []
    results = []
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if call.get("id") == evidence_id:
                    calls.append(call)
        elif message.get("role") == "tool" and message.get("tool_call_id") == evidence_id:
            results.append(message)
    if len(calls) != 1 or len(results) != 1:
        return False
    function = calls[0].get("function") or {}
    if function.get("name") != "rail__get-tickets":
        return False
    args = function.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return False
    if not isinstance(args, dict) or args.get("date") != travel_date:
        return False
    try:
        envelope = json.loads(results[0].get("content") or "")
    except (TypeError, json.JSONDecodeError):
        return False
    if not isinstance(envelope, dict) or envelope.get("ok") is not True or envelope.get("tool") != "rail__get-tickets":
        return False
    data = _rail_result_rows(envelope)
    if not isinstance(data, list):
        return False
    claim = " ".join((
        getattr(step, "route_name", None) or "",
        step.mode,
        getattr(step, "instruction", None) or getattr(step, "summary", ""),
    ))
    train_codes = {
        code.upper() for code in re.findall(
            r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE
        )
    }
    seats = [
        seat for seat in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
        if seat in claim
    ]
    time_window = getattr(step, "time_window", None) or getattr(step, "departure_window", None)
    if len(train_codes) != 1 or len(seats) != 1 or not time_window:
        return False
    expected_window = _CLOCK_RANGE_TEXT.fullmatch(time_window.strip())
    if expected_window is None:
        return False
    normalized_window = tuple(
        re.sub(r"\s+", "", value).replace("：", ":")
        for value in expected_window.groups()
    )
    matches = []
    for candidate in data:
        if not isinstance(candidate, dict):
            continue
        if (
            candidate.get("start_date") != travel_date
            or candidate.get("arrive_date") not in {None, travel_date}
            or candidate.get("start_train_code", "").upper() not in train_codes
            or _station_key(str(candidate.get("from_station") or "")) != _station_key(step.from_name)
            or _station_key(str(candidate.get("to_station") or "")) != _station_key(step.to_name)
            or (str(candidate.get("start_time") or ""), str(candidate.get("arrive_time") or "")) != normalized_window
        ):
            continue
        duration = re.fullmatch(r"(\d+):([0-5]\d)", str(candidate.get("lishi") or ""))
        if (
            duration is None
            or int(duration.group(1)) * 60 + int(duration.group(2)) != step.duration_min
            or not isinstance(candidate.get("prices"), list)
        ):
            continue
        matching_prices = [
            row for row in candidate["prices"]
            if isinstance(row, dict) and row.get("seat_name") == seats[0]
        ]
        if len(matching_prices) != 1:
            continue
        if not rail_seats_available(matching_prices[0].get("num"), travelers):
            continue
        matches.append(candidate)
    return len(matches) == 1


def _is_rail_mode(value: str) -> bool:
    return bool(re.fullmatch(r"[GDKTZCS]\d{1,5}", value.strip(), re.IGNORECASE)) or any(
        word in value.casefold()
        for word in ("rail", "train", "高铁", "铁路", "火车", "动车组", "复兴号")
    )


def _is_intercity_mode(value: str) -> bool:
    lower = value.casefold()
    return (
        _is_rail_mode(value)
        or bool(re.search(r"\b(?:air|airplane|airline|airway)\b", lower))
        or any(word in lower for word in ("flight", "plane", "飞机", "航班", "机票", "航空"))
    )


def _station_key(value: str) -> str:
    return re.sub(r"[\W_]+", "", value).removesuffix("站").casefold()


def _long_window(value: str | None) -> bool:
    if not value:
        return False
    match = _CLOCK.search(value)
    if not match:
        return False
    sh, sm, eh, em = map(int, match.groups())
    return (eh * 60 + em) - (sh * 60 + sm) > 360


def bind_transport_place_ids(itinerary: Itinerary) -> None:
    """Bind local route records only when both endpoint names resolve uniquely."""
    places = {place.id: place for place in itinerary.map_places}
    for leg in itinerary.transport:
        if leg.source.kind != "tool" or leg.source.tool not in _LOCAL_ROUTE_TOOLS:
            continue
        origin = places.get(leg.from_place_id or "") or _unique_place(leg.from_name, places.values())
        destination = places.get(leg.to_place_id or "") or _unique_place(leg.to_name, places.values())
        if not origin or not destination or origin.id == destination.id:
            continue
        leg.from_place_id = origin.id
        leg.to_place_id = destination.id
        if leg.day_index is None:
            days = set(origin.day_indexes) & set(destination.day_indexes)
            if len(days) == 1:
                leg.day_index = next(iter(days))
        day_index = leg.day_index if leg.day_index is not None else 0
        day_date = itinerary.days[day_index].date if day_index < len(itinerary.days) else ""
        leg.leg_id = leg.leg_id or stable_leg_id(day_index, day_date, origin.id, destination.id, leg.mode)


def route_schedule_check(
    itinerary: Itinerary,
    *,
    messages: list[dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Return blocking timing conflicts and non-blocking unknown-route warnings."""
    bind_transport_place_ids(itinerary)
    places = {place.id: place for place in itinerary.map_places}
    conflicts: list[dict] = []
    warnings: list[dict] = []
    for index, leg in enumerate(itinerary.transport):
        first, second = places.get(leg.from_place_id), places.get(leg.to_place_id)
        if (not first or not second or leg.source.kind != "tool" or leg.source.tool not in _LOCAL_ROUTE_TOOLS
                or leg.distance_km is None
                or first.source.kind != "tool" or second.source.kind != "tool"):
            continue
        try:
            lng1, lat1 = weather_coordinates(first.model_dump(mode="python"))
            lng2, lat2 = weather_coordinates(second.model_dump(mode="python"))
        except (TypeError, ValueError):
            continue
        lat1, lat2 = math.radians(lat1), math.radians(lat2)
        dlat, dlng = lat2-lat1, math.radians(lng2-lng1)
        haversine = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlng/2)**2
        direct_km = 6371 * 2 * math.asin(min(1, math.sqrt(haversine)))
        distance_tolerance_km = min(0.1, direct_km * 0.05)
        if leg.distance_km + distance_tolerance_km < direct_km * .8:
            conflicts.append({"code": "route_distance_inconsistent", "path": f"/transport/{index}/distance_km",
                "straight_line_km": round(direct_km, 2), "route_distance_km": leg.distance_km,
                "evidence_id": leg.source.evidence_id,
                "message": f"{first.name}→{second.name}的路线距离明显短于两处坐标的直线距离，请重新核验地点身份与路线来源。"})
    from agent.itinerary.routes import _self_arranged_window

    requirements = required_transport(itinerary)
    for index, leg in enumerate(itinerary.transport):
        if leg.status != "self_arranged":
            continue
        matching = [row for row in requirements if row.kind != "intercity"
                    and leg.day_index in {None, row.day_index}
                    and row.from_name == leg.from_name and row.to_name == leg.to_name]
        requirement = matching[0] if len(matching) == 1 else None
        allowed = _self_arranged_window(itinerary, requirement, messages) if requirement else None
        planned = _interval(leg.departure_window or "")
        deadline = _interval(f"00:00-{leg.arrival_deadline}") if leg.arrival_deadline else None
        if (leg.day_index is None or not allowed or not planned or planned[0] < allowed[0] or planned[1] > allowed[1]
                or leg.arrival_deadline and (not deadline or deadline[1] > allowed[1] or deadline[1] < planned[1])):
            path = f"/transport/{index}"
            related = [f"{path}/day_index", f"{path}/departure_window", f"{path}/arrival_deadline"]
            edges, _ = ordered_route_edges(itinerary)
            matching_edges = [edge for edge in edges if requirement
                              and edge.day_index == requirement.day_index
                              and edge.origin.name == requirement.from_name and edge.destination.name == requirement.to_name]
            if len(matching_edges) == 1:
                edge = matching_edges[0]
                related.extend(f"/days/{edge.day_index}/items/{item_index}/time_slot"
                               for item_index in range(edge.from_item_index, edge.to_item_index + 1))
            elif requirement:
                related.extend(f"/days/{requirement.day_index}/items/{item_index}/time_slot"
                               for item_index in range(len(itinerary.days[requirement.day_index].items)))
                related.extend(f"/transport/{train_index}/departure_window"
                               for train_index, train in enumerate(itinerary.transport)
                               if _is_rail_mode(train.mode) and train.day_index in {None, requirement.day_index})
            def clock_window(window):
                return f"{window[0] // 60:02d}:{window[0] % 60:02d}-{window[1] // 60:02d}:{window[1] % 60:02d}" if window else None
            suggestions = []
            from agent.itinerary.routes import _user_requested_duration
            from agent.itinerary.validation import _user_supports_fixed_time

            user_texts = [message["content"] for message in messages or []
                          if is_user_request(message) and isinstance(message.get("content"), str)]
            endpoints = [{"title": name, "time_slot": leg.departure_window or ""}
                         for name in (leg.from_name, leg.to_name)]
            locked = any(_user_supports_fixed_time(endpoint, user_texts)
                         or _user_requested_duration(DayItem(**endpoint, source=leg.source), user_texts)
                         for endpoint in endpoints)
            if (allowed and requirement and not locked and not leg.duration_min and leg.source.kind != "tool"
                    and not any(step.source.kind == "tool" for step in [*leg.route_steps, *leg.alternatives])):
                replacement = planned if planned and allowed[0] <= planned[0] < planned[1] <= allowed[1] else allowed
                scope = "transfer"
                if len(matching_edges) == 1:
                    edge = matching_edges[0]
                    following = _interval(itinerary.days[edge.day_index].items[edge.to_item_index].time_slot)
                    if following and replacement[1] > following[0]:
                        scope = "shared_activity"
                expected = {"day_index": requirement.day_index, "departure_window": clock_window(replacement),
                            "arrival_deadline": f"{allowed[1] // 60:02d}:{allowed[1] % 60:02d}" if requirement.kind == "departure" else None,
                            "window_scope": scope}
                suggestions = [{"path": f"{path}/{field}", "value": value} for field, value in expected.items()
                               if getattr(leg, field) != value]
            available_text = clock_window(allowed) or "无（关联活动占用、端点不唯一或缺少真实班次锚点）"
            conflicts.append({
                "code": "self_arranged_window_conflict", "path": f"/transport/{index}/departure_window",
                "message": f"{leg.from_name}→{leg.to_name}的自行衔接窗口与当前活动或实际班次不符；当前窗口{leg.departure_window or '未填写'}，可用窗口{available_text}。请同时核对所属天、关联活动与到站截止时间。",
                "actual_window": leg.departure_window, "allowed_window": clock_window(allowed),
                "related_paths": related, "suggested_changes": suggestions,
            })
    edges, order_warnings = ordered_route_edges(itinerary)
    warnings.extend(order_warnings)
    internal_totals: dict[tuple[int, int], list[TransportItem]] = {}
    for edge in edges:
        day_index = edge.day_index
        day = itinerary.days[day_index]
        first_index, second_index = edge.from_item_index, edge.to_item_index
        first, second = day.items[first_index], day.items[second_index]
        first_interval, second_interval = _interval(first.time_slot), _interval(second.time_slot)
        if not first_interval or not second_interval or edge.pending_reason:
            continue
        from_id, to_id = edge.origin.place_id, edge.destination.place_id
        # Unlocated title-only requirements remain in coverage, without guessed durations.
        if not from_id or not to_id:
            continue
        leg = _find_leg(itinerary.transport, from_id, to_id, day_index, places)
        if leg and leg.day_index is None and (
            places[from_id].day_indexes != [day_index]
            or places[to_id].day_indexes != [day_index]
        ):
            leg = None
        path_a = f"/days/{day_index}/items/{first_index}/time_slot"
        path_b = f"/days/{day_index}/items/{second_index}/time_slot"
        if not leg or leg.duration_min is None or leg.duration_min <= 0:
            from agent.itinerary.routes import _self_arranged_leg

            if any(_self_arranged_leg(itinerary, row) for row in itinerary.transport_coverage
                   if row.day_index == day_index and row.from_name == edge.origin.name
                   and row.to_name == edge.destination.name):
                continue
            warnings.append({
                "code": "route_duration_unverified", "day_index": day_index,
                "leg_id": leg.leg_id if leg else None,
                "from_place_id": from_id, "to_place_id": to_id,
                "related_paths": [path_a] if edge.internal else [path_a, path_b],
                "message": f"{edge.origin.name}→{edge.destination.name} 没有可用于排期校验的已核验路线耗时。",
            })
            continue
        if edge.internal:
            internal_totals.setdefault((day_index, first_index), []).append(leg)
            continue
        # The time between visits is available, except windows explicitly occupied by other activities.
        gap = second_interval[0] - first_interval[1]
        occupied = _occupied_minutes(day.items, first_index, second_index, first_interval[1], second_interval[0])
        available = max(0, gap - occupied)
        buffer = _MODE_BUFFER_MIN.get(leg.mode.casefold(), 10)
        required = leg.duration_min + buffer
        # The route must fit its transfer slot; buffer may use idle time elsewhere in the gap.
        explicit = _transport_windows(day.items, first_index, second_index, first_interval[1], second_interval[0])
        if explicit:
            transfer_minutes = _union_minutes(explicit)
            available = min(available, transfer_minutes + (buffer if transfer_minutes >= leg.duration_min else 0))
        elif occupied > 0:
            contiguous = _max_contiguous_free_minutes(
                day.items, first_index, second_index, first_interval[1], second_interval[0]
            )
            if contiguous < required:
                available = min(available, contiguous)
        if available >= required:
            continue
        deficit = required - available
        suggestions = _repair_suggestions(day.items, second_index, deficit, day_index)
        if explicit:
            transfers = [(index, item, _interval(item.time_slot))
                         for index, item in enumerate(day.items)
                         if index not in {first_index, second_index}
                         and _kind(item) in {"transport", "transit", "commute", "rail", "flight"}
                         and _interval(item.time_slot)
                         and _interval(item.time_slot)[0] < second_interval[0]
                         and _interval(item.time_slot)[1] > first_interval[1]]
            movable = (len(transfers) == 1
                       and not _departure_repair_blocked(transfers[0][1])
                       and transfers[0][1].source.kind in {"knowledge", "inference"}
                       and transfers[0][1].kind.casefold() not in {"rail", "flight"}
                       and not re.search(r"高铁|火车|铁路|列车|航班|[GDKTZCS]\d+", transfers[0][1].title))
            for suggestion in list(suggestions):
                if suggestion["kind"] != "shift_later_items":
                    continue
                if not movable:
                    suggestions.remove(suggestion)
                    continue
                index, _, window = transfers[0]
                end = window[1] + deficit
                # A meal or other occupied slot cannot become transfer time.
                if end >= 1440 or _occupied_minutes(day.items[:second_index], first_index, second_index, window[1], end):
                    suggestions.remove(suggestion)
                    continue
                suggestion["extend_transfer"] = {"item_index": index, "end_min": end}
        conflicts.append({
            "code": "gap_insufficient",
            "path": path_b,
            "leg_id": leg.leg_id,
            "from_place_id": from_id,
            "to_place_id": to_id,
            "route_duration_min": leg.duration_min,
            "buffer_min": buffer,
            "required_min": required,
            "available_min": available,
            "deficit_min": deficit,
            "related_paths": [path_a, path_b],
            "evidence_id": leg.source.evidence_id,
            "message": f"已核验路线需 {leg.duration_min} 分钟，另留 {buffer} 分钟接驳缓冲；当前仅有 {available} 分钟，至少缺 {deficit} 分钟。",
            "suggested_changes": suggestions[:2],
        })
    for (day_index, item_index), legs in internal_totals.items():
        item = itinerary.days[day_index].items[item_index]
        interval = _interval(item.time_slot)
        duration = sum(leg.duration_min for leg in legs)
        buffer = sum(_MODE_BUFFER_MIN.get(leg.mode.casefold(), 10) for leg in legs)
        available = interval[1] - interval[0]
        if duration + buffer <= available:
            continue
        path = f"/days/{day_index}/items/{item_index}/time_slot"
        conflicts.append({
            "code": "internal_route_window_insufficient", "path": path,
            "day_index": day_index, "related_paths": [path],
            "route_duration_min": duration, "buffer_min": buffer,
            "required_min": duration + buffer, "available_min": available,
            "deficit_min": duration + buffer - available,
            "evidence_ids": [leg.source.evidence_id for leg in legs],
            "message": f"组合活动内已核验交通与缓冲至少需要{duration + buffer}分钟，超过共享活动窗口{available}分钟。",
            "suggested_changes": [],
        })
    conflicts.extend(_journey_boundary_conflicts(itinerary, messages=messages))
    conflicts.extend(_explicit_visit_order_conflicts(itinerary, messages))
    return conflicts, warnings


def _station_wait_at(item: DayItem, station: str) -> bool:
    if _kind(item) not in {"activity", "rest", "break", "transport", "transit", "commute"}:
        return False
    match = re.fullmatch(r"\s*([\u4e00-\u9fffA-Za-z0-9]+站)\s*候车(?:及返程准备)?\s*", item.title)
    return bool(match and _station_key(match[1]) == _station_key(station))


def _journey_boundary_conflicts(
    itinerary: Itinerary,
    *,
    messages: list[dict] | None = None,
) -> list[dict]:
    origin = re.sub(r"[省市\s/]", "", (itinerary.request_summary.origin or "").split("/")[-1])
    if not origin or not itinerary.days:
        return []
    result = []
    for leg in itinerary.transport:
        interval = _interval(leg.departure_window or "")
        if leg.source.kind != "tool" or not interval or not any(word in leg.mode.casefold() for word in ("rail", "train", "flight", "高铁", "铁路", "火车", "飞机", "航班")):
            continue
        inbound = origin in leg.from_name
        outbound = origin in leg.to_name
        if _is_rail_mode(leg.mode) and not inbound and not outbound:
            from agent.itinerary.rail_preparation import _rail_scope_for_fact

            scope = _rail_scope_for_fact(itinerary, leg, messages or [])
            if scope:
                inbound = origin == re.sub(r"[省市\s/]", "", scope[0])
                outbound = origin == re.sub(r"[省市\s/]", "", scope[1])
        if not inbound and not outbound:
            if leg.day_index is not None and 0 <= leg.day_index < len(itinerary.days):
                day_sight_ends = [
                    slot[1]
                    for item in itinerary.days[leg.day_index].items
                    if _kind(item) not in _NON_TRANSPORT_KINDS | _TRANSPORT_KINDS
                    and (slot := _interval(item.time_slot)) is not None
                ]
                last_end = max(day_sight_ends, default=None)
                if last_end is not None and last_end <= interval[0] and interval[0] >= 15 * 60:
                    outbound = True
                else:
                    inbound = True
            else:
                continue
        index = leg.day_index if leg.day_index is not None else (0 if inbound else len(itinerary.days) - 1)
        if not 0 <= index < len(itinerary.days):
            continue
        if _is_rail_mode(leg.mode) and not _verified_rail_schedule_fact(
            leg, itinerary.days[index].date, messages, itinerary.request_summary.travelers, itinerary=itinerary,
        ):
            continue
        day_items = itinerary.days[index].items
        station_waits = {}
        if outbound and _is_rail_mode(leg.mode):
            station_waits = {
                i: window for i, item in enumerate(day_items)
                if _station_wait_at(item, leg.from_name)
                and (window := _interval(item.time_slot)) and window[1] <= interval[0]
            }
            station = _station_key(leg.from_name)
            candidates = [(n, transfer, _interval(transfer.departure_window or ""))
                          for n, transfer in enumerate(itinerary.transport)
                          if not _is_intercity_mode(transfer.mode) and transfer.day_index in {None, index}
                          and transfer.to_name.endswith("站")
                          and _station_key(transfer.to_name) != station]
            matching = [transfer for transfer in itinerary.transport
                        if not _is_intercity_mode(transfer.mode) and transfer.day_index in {None, index}
                        and _station_key(transfer.to_name) == station]
            for number, transfer, window in candidates:
                if matching or not window or window[1] > interval[0]:
                    continue
                visit_ids = {identifier for item in itinerary.days[index].items for identifier in item.place_ids}
                if not (transfer.from_place_id in visit_ids or any(
                    transfer.from_name in item.title for item in itinerary.days[index].items
                    if _kind(item) not in _TRANSPORT_KINDS)):
                    continue
                result.append({"code": "station_transfer_destination_mismatch", "path": f"/transport/{number}/to_name",
                    "day_index": index, "actual": transfer.to_name, "expected": leg.from_name,
                    "evidence_id": leg.source.evidence_id,
                    "related_paths": [f"/transport/{number}"],
                    "message": f"回站接驳终点{transfer.to_name}与已核验返程列车出发站{leg.from_name}不一致；请修改接驳终点并重新核验本段，不得改写真实班次。",
                    "suggested_changes": []})
        station_key = _station_key(leg.from_name if outbound else leg.to_name)
        for item_index, item in enumerate(day_items):
            scheduled = _interval(item.time_slot)
            if (
                not scheduled or not station_key
                or item_index in station_waits
                or _kind(item) not in {"transport", "transit", "commute"}
                or station_key not in _station_key(item.title)
                or item.source.tool == "rail__get-tickets"
            ):
                continue
            if _is_rail_mode(leg.mode):
                from agent.itinerary.rail_preparation import _day_item_rail_evidence_id

                if _day_item_rail_evidence_id(item, itinerary.days[index].date, itinerary, messages or []):
                    continue
            route_minutes = _station_route_minutes(itinerary, index, item_index, leg) if outbound else 0
            required_minutes = max(scheduled[1] - scheduled[0], item.duration_min or 0, route_minutes)
            violation = (scheduled[1] + 10 > interval[0] or scheduled[1] - scheduled[0] < route_minutes
                         if outbound else scheduled[0] < interval[1])
            if violation:
                deadline = interval[0] - 10
                latest_start = deadline - required_minutes
                def clock(minute: int) -> str:
                    return f"{minute // 60:02d}:{minute % 60:02d}" if minute >= 0 else "前一日"
                result.append({
                    "code": ("station_transfer_after_departure" if scheduled[1] + 10 > interval[0]
                             else "station_transfer_window_insufficient") if outbound else "station_transfer_before_arrival",
                    "path": f"/days/{index}/items/{item_index}/time_slot",
                    "evidence_id": leg.source.evidence_id,
                    "message": (
                        f"回站接驳须在{clock(deadline)}前到达{leg.from_name}，保留已核验发车前10分钟；"
                        f"保留当前预留及已知耗时至少需要{required_minutes}分钟，最迟{clock(latest_start)}开始。"
                        + (f"已核验路线耗时{route_minutes}分钟不得缩短。" if route_minutes else "该时长是规划预留，实际路线耗时待确认。")
                        + "若与活动或预约冲突，须调整灵活活动或另行确认衔接，不能视为已可行。"
                        if outbound else "出站接驳不得早于已核验列车抵达时间。"
                    ),
                    **({"required_start_min": latest_start, "arrival_deadline_min": deadline,
                        "required_duration_min": required_minutes, "route_duration_min": route_minutes or None}
                       if outbound else {}),
                    "suggested_changes": [],
                })
        if outbound and _is_rail_mode(leg.mode):
            for item_index, item in enumerate(itinerary.days[index].items):
                station = re.fullmatch(
                    r"\s*([\u4e00-\u9fff]{2,16}站)\s*(?:[-–—－]\s*)?(?:返程|回程)\s*",
                    item.title,
                )
                scheduled = _interval(item.time_slot)
                if (
                    station and scheduled
                    and _station_key(station[1]) == _station_key(leg.to_name)
                    and scheduled[1] <= interval[0]
                ):
                    result.append({
                        "code": "return_before_selected_train",
                        "path": f"/days/{index}/items/{item_index}/time_slot",
                        "evidence_id": leg.source.evidence_id,
                        "message": "返程站点活动早于已核验返程列车出发，需按实际班次调整日程。",
                        "suggested_changes": [],
                    })
        from agent.itinerary.rail_preparation import _day_item_rail_evidence_id

        _prep_item_re = re.compile(r"退房|值机|候机|候车|送机|接机|接驳|休整|前往.*?(?:机场|站)|出发前")
        arrival_prep_re = re.compile(r"抵达|接机|接站|接驳|休整|入住")
        departure_prep_re = re.compile(r"退房|值机|候机|候车|送机|送站")
        visits = [
            (i, item, _interval(item.time_slot))
            for i, item in enumerate(day_items)
            if i not in station_waits and item.place_ids and _interval(item.time_slot)
            and not _day_item_rail_evidence_id(item, itinerary.days[index].date, itinerary, messages or [])
        ]
        if not visits:
            if (leg.mode or "").casefold() == "flight" or inbound:
                unplaced_visits = [
                    (i, item, _interval(item.time_slot))
                    for i, item in enumerate(day_items)
                    if i not in station_waits
                    and _interval(item.time_slot)
                    and (
                        (
                            (leg.mode or "").casefold() == "flight"
                            and _kind(item) in {"meal", "attraction", "activity", "sightseeing", "visit", "景点", "游览", "参观"}
                            and not _prep_item_re.search(str(item.title or ""))
                        )
                        or (
                            inbound
                            and (_kind(item) == "rest" or arrival_prep_re.search(str(item.title or "")))
                            and not departure_prep_re.search(str(item.title or ""))
                        )
                    )
                    and not _day_item_rail_evidence_id(item, itinerary.days[index].date, itinerary, messages or [])
                ]
                if unplaced_visits:
                    unplaced_visits.sort(key=lambda row: row[2][0])
                    u_idx, _, u_slot = unplaced_visits[0] if inbound else unplaced_visits[-1]
                    u_deficit = (interval[1] - u_slot[0]) if inbound else (u_slot[1] - (interval[0] - 10))
                    if u_deficit > 0:
                        u_path = f"/days/{index}/items/{u_idx}/time_slot"
                        result.append({
                            "code": "arrival_after_activity" if inbound else "departure_before_activity_end",
                            "path": u_path,
                            "related_paths": [u_path],
                            "deficit_min": u_deficit,
                            "evidence_id": leg.source.evidence_id,
                            "message": f"第{index + 1}天活动与已核验城际{'抵达' if inbound else '出发'}时间冲突，至少需要调整{u_deficit}分钟；不能修改真实班次来满足排期。",
                            "suggested_changes": [],
                        })
            continue
        if inbound:
            early_unplaced = [
                (i, _interval(item.time_slot))
                for i, item in enumerate(day_items)
                if i not in station_waits
                and not item.place_ids
                and _interval(item.time_slot)
                and (
                    (
                        _kind(item) in {"meal", "attraction", "activity", "sightseeing", "visit", "景点", "游览", "参观"}
                        and not _prep_item_re.search(str(item.title or ""))
                    )
                    or (
                        (_kind(item) == "rest" or arrival_prep_re.search(str(item.title or "")))
                        and not departure_prep_re.search(str(item.title or ""))
                    )
                )
                and _interval(item.time_slot)[0] < interval[1]
            ]
            if early_unplaced:
                early_idx, early_slot = min(early_unplaced, key=lambda row: row[1][0])
                early_path = f"/days/{index}/items/{early_idx}/time_slot"
                result.append({
                    "code": "arrival_after_activity",
                    "path": early_path,
                    "related_paths": [early_path],
                    "deficit_min": interval[1] - early_slot[0],
                    "evidence_id": leg.source.evidence_id,
                    "message": f"第{index + 1}天活动与已核验城际抵达时间冲突，至少需要调整{interval[1] - early_slot[0]}分钟；不能修改真实班次来满足排期。",
                    "suggested_changes": [],
                })
        visits.sort(key=lambda row: row[2][0])
        item_index, item, activity = visits[0] if inbound else visits[-1]
        endpoints = item.place_ids
        local = next((transfer for transfer in itinerary.transport if transfer.source.kind == "tool"
                      and transfer.day_index == index and transfer.duration_min is not None
                      and ((inbound and transfer.from_name == leg.to_name and transfer.to_place_id in endpoints)
                           or (outbound and transfer.to_name == leg.from_name and transfer.from_place_id in endpoints))), None)
        transfer_minutes = (local.duration_min + 10) if local else (10 if outbound else 0)
        through_index = item_index
        departure_anchor_end = activity[1]
        if outbound:
            for scheduled_index, scheduled_item in enumerate(day_items):
                scheduled_interval = _interval(scheduled_item.time_slot)
                if (
                    scheduled_index > item_index
                    and scheduled_index not in station_waits
                    and scheduled_interval
                    and scheduled_interval[0] <= interval[0]
                    and _kind(scheduled_item) not in {"transport", "transit", "commute", "rail", "flight"}
                ):
                    through_index = max(through_index, scheduled_index)
                    departure_anchor_end = max(departure_anchor_end, scheduled_interval[1])
        if inbound:
            deficit = interval[1] + transfer_minutes - activity[0]
        else:
            # Arrival must precede waiting, and waiting itself can supply the boarding buffer.
            arrival_deadline = min([interval[0] - 10, *(
                window[0] for i, window in station_waits.items() if i > item_index
            )])
            deficit = departure_anchor_end + (local.duration_min if local else 0) - arrival_deadline
        if deficit <= 0:
            continue
        path = f"/days/{index}/items/{item_index}/time_slot"
        result.append({
            "code": "arrival_after_activity" if inbound else "departure_before_activity_end",
            "path": path, "related_paths": [path], "deficit_min": deficit,
            "evidence_id": leg.source.evidence_id,
            "message": f"第{index + 1}天活动与已核验城际{'抵达' if inbound else '出发'}时间冲突，至少需要调整{deficit}分钟；不能修改真实班次来满足排期。",
            "suggested_changes": (
                _repair_suggestions(itinerary.days[index].items, item_index, deficit, index)
                if inbound else _departure_repair_suggestions(
                    itinerary.days[index].items, item_index, activity, through_index, deficit, index
                )
            ),
        })
    return result


def _station_route_minutes(itinerary: Itinerary, day_index: int, item_index: int, train: TransportItem) -> int:
    """Use only sourced local routes from the preceding place to this exact station."""
    for item in reversed(itinerary.days[day_index].items[:item_index]):
        if _kind(item) in _TRANSPORT_KINDS:
            continue
        places, pending = ordered_item_places(itinerary, item)
        if pending or not places:
            continue
        origin = places[-1]
        dated_origin = any(place.id == origin.place_id and place.day_indexes == [day_index]
                           for place in itinerary.map_places)
        durations = [leg.duration_min for leg in itinerary.transport
                     if (leg.day_index == day_index or leg.day_index is None and dated_origin)
                     and leg.source.kind == "tool"
                     and leg.source.tool in _LOCAL_ROUTE_TOOLS and leg.source.evidence_id
                     and leg.duration_min is not None and leg.duration_min > 0
                     and _station_key(leg.to_name) == _station_key(train.from_name)
                     and (leg.from_place_id == origin.place_id if leg.from_place_id and origin.place_id
                          else leg.from_name == origin.name)]
        return max(durations, default=0)
    return 0


def fit_anchored_station_transfers(itinerary: Itinerary, messages: list[dict] | None = None) -> bool:
    """Fit flexible allocations backwards without moving a proven train or booking."""
    from agent.itinerary.locks import is_time_locked
    from agent.itinerary.routes import _user_requested_duration
    from agent.itinerary.validation import (
        _apply_optional_compression,
        _user_supports_fixed_time,
    )

    user_texts = [message["content"] for message in messages or []
                  if is_user_request(message) and isinstance(message.get("content"), str)]
    refreshable_windows = {f"/transport/{index}/departure_window" for index, leg in enumerate(itinerary.transport)
                           if leg.status == "self_arranged" and leg.source.kind == "inference"
                           and not leg.source.evidence_id and not leg.source.tool
                           and leg.source.note == "本地接驳的自由安排窗口；不是已核验路线。"
                           and not is_time_locked(leg.model_dump())}
    changed = False
    for conflict in _journey_boundary_conflicts(itinerary, messages=messages):
        if conflict["code"] not in {"station_transfer_after_departure", "station_transfer_window_insufficient"}:
            continue
        parts = conflict["path"].split("/")
        day_index, item_index = int(parts[2]), int(parts[4])
        trains = [leg for leg in itinerary.transport if _is_rail_mode(leg.mode)
                  and leg.source.evidence_id == conflict.get("evidence_id")
                  and leg.day_index in {None, day_index}
                  and _verified_rail_schedule_fact(leg, itinerary.days[day_index].date, messages,
                                                   itinerary.request_summary.travelers, itinerary=itinerary)]
        if len(trains) != 1:
            continue
        item = itinerary.days[day_index].items[item_index]
        if (_departure_repair_blocked(item) or is_time_locked(item.model_dump())
                or _user_supports_fixed_time(item.model_dump(), user_texts)
                or _user_requested_duration(item, user_texts)
                and conflict["required_duration_min"] != (_interval(item.time_slot)[1] - _interval(item.time_slot)[0])):
            continue
        deadline = conflict["arrival_deadline_min"]
        start, end = conflict["required_start_min"], deadline
        if not 0 <= start < end < 1440:
            continue
        trial = itinerary.model_copy(deep=True)
        items = trial.days[day_index].items
        following = items[item_index + 1] if item_index + 1 < len(items) else None
        if following and _station_wait_at(following, trains[0].from_name):
            waiting = _interval(following.time_slot)
            current = _interval(item.time_slot)
            extended_end = current[0] + conflict["required_duration_min"]
            following_raw = following.model_dump()
            if (
                waiting and waiting[0] == current[1] < extended_end < waiting[1]
                and extended_end <= deadline
                and following.source.kind == "inference"
                and not (following.source.tool or following.source.evidence_id)
                and not is_time_locked(following_raw)
                and not _user_supports_fixed_time(following_raw, user_texts)
                and not _user_requested_duration(following, user_texts)
            ):
                start, end = current[0], extended_end
                following.time_slot = f"{end // 60:02d}:{end % 60:02d}-{waiting[1] // 60:02d}:{waiting[1] % 60:02d}"
                following.duration_min = waiting[1] - end
        guarded = [row.model_copy(deep=True) for row in items]
        for row in guarded:
            row.fixed_time = bool(row.fixed_time or is_time_locked(row.model_dump())
                                  or _user_supports_fixed_time(row.model_dump(), user_texts)
                                  or _user_requested_duration(row, user_texts, all_visits=True))
        prior = [(index, row, _interval(row.time_slot)) for index, row in enumerate(guarded[:item_index])
                 if _interval(row.time_slot)]
        deficit = max((window[1] - start for _, _, window in prior), default=0)
        if deficit > 0:
            visits = [(index, row, window) for index, row, window in prior
                      if _kind(row) not in _NON_TRANSPORT_KINDS | _TRANSPORT_KINDS]
            if not visits:
                continue
            index, _, window = visits[-1]
            suggestions = _departure_repair_suggestions(guarded, index, window, item_index - 1, deficit, day_index)
            if not suggestions:
                continue
            compression = suggestions[0]
            if compression["kind"] == "shorten_optional_activity":
                compression = {**compression, "last_index": item_index - 1,
                               "reductions": [{"item_index": index, "by_min": compression["by_min"]}]}
            payload = trial.model_dump(mode="json")
            if not _apply_optional_compression(payload, compression, ADVISORY_ACTIVITY_TOOLS):
                continue
            trial = Itinerary.model_validate(payload)
        transfer = trial.days[day_index].items[item_index]
        transfer.time_slot = f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"
        transfer.duration_min = end - start
        windows = sorted(window for row in trial.days[day_index].items if (window := _interval(row.time_slot)))
        if any(first[1] > second[0] for first, second in pairwise(windows)):
            continue
        before = {(row["code"], row["path"]): row.get("deficit_min", 0)
                  for row in route_schedule_check(itinerary.model_copy(deep=True), messages=messages)[0]}
        after = route_schedule_check(trial.model_copy(deep=True), messages=messages)[0]
        if any(not (row["code"] == "self_arranged_window_conflict" and row["path"] in refreshable_windows) and (
                (row["code"], row["path"]) not in before
                or row.get("deficit_min", 0) > before[(row["code"], row["path"])]) for row in after):
            continue
        if any(row["code"] == conflict["code"] and row["path"] == conflict["path"] for row in after):
            continue
        note = (f"第{day_index + 1}天回站接驳预留已调整为{transfer.time_slot}，到站截止{deadline // 60:02d}:{deadline % 60:02d}；"
                "保留真实列车时刻与已知路线耗时；预留窗口不代表路线已核验，仍需确认实际衔接。")
        transfer.tips = ((transfer.tips or "") + " " + note).strip()
        if note not in trial.unconfirmed:
            trial.unconfirmed.append(note)
        itinerary.days[day_index] = trial.days[day_index]
        itinerary.unconfirmed = trial.unconfirmed
        changed = True
    return changed


def _verified_rail_schedule_fact(
    leg: TransportItem,
    travel_date: str,
    messages: list[dict] | None,
    travelers: int | None = None,
    *,
    itinerary: Itinerary | None = None,
) -> bool:
    """Require an exact unique rail call/result before using a train as a time gate."""
    evidence_id = leg.source.evidence_id
    if (
        not messages
        or not evidence_id
        or leg.source.kind != "tool"
        or leg.source.tool != "rail__get-tickets"
        or not leg.departure_window
    ):
        return False
    from agent.itinerary.evidence import (
        _rail_fact_evidence_id,
        _rail_query_matches_scope,
    )
    from agent.itinerary.rail_preparation import _rail_scope_for_fact

    scope = _rail_scope_for_fact(itinerary, leg, messages) if itinerary is not None else None
    if scope and (
        _rail_query_matches_scope(scope[1], leg.from_name)
        or _rail_query_matches_scope(scope[0], leg.to_name)
    ):
        return False

    if _rail_fact_evidence_id(
        leg, messages, evidence_id, travel_date, *(scope or (leg.from_name, leg.to_name)),
    ) != evidence_id:
        return False
    return _rail_fact_result_is_unique(leg, messages, evidence_id, travel_date, travelers)


def _rail_fact_result_is_unique(
    fact,
    messages: list[dict],
    evidence_id: str,
    travel_date: str,
    travelers: int | None = None,
) -> bool:
    """Verify exactly one available candidate agrees with every scheduled rail field."""
    return _rail_step_result_is_unique(fact, messages, evidence_id, travel_date, travelers)


def _departure_repair_suggestions(
    items: list,
    item_index: int,
    interval: tuple[int, int],
    through_index: int,
    deficit: int,
    day_index: int,
) -> list[dict]:
    """Fit a return transfer by shortening only movable, optional visit advice."""
    item = items[item_index]
    if _departure_repair_blocked(item) or _kind(item) in _NON_TRANSPORT_KINDS | _TRANSPORT_KINDS:
        return []
    available = interval[1] - interval[0] - 30
    if through_index == item_index and available >= deficit:
        return [{
            "kind": "shorten_optional_activity",
            "path": f"/days/{day_index}/items/{item_index}/time_slot",
            "by_min": deficit,
            "title": item.title,
            "reason": "仅缩短返程前最后一项未锁定游览，并保留至少30分钟；攻略建议时长仅供参考，需提示用户确认；不得调整已核验车次。",
        }]

    reductions = []
    remaining = deficit
    for candidate_index in range(item_index, -1, -1):
        candidate = items[candidate_index]
        if _departure_repair_blocked(candidate):
            break
        if any(
            _departure_repair_blocked(later)
            for later in items[candidate_index + 1 : through_index + 1]
        ):
            break
        candidate_interval = _interval(candidate.time_slot)
        if candidate_interval is None or _kind(candidate) in _NON_TRANSPORT_KINDS | _TRANSPORT_KINDS:
            continue
        if candidate.source.kind == "tool" and candidate.source.tool not in TIME_ADJUSTABLE_ACTIVITY_TOOLS:
            break
        reducible = candidate_interval[1] - candidate_interval[0] - 30
        if reducible <= 0:
            continue
        cut = min(remaining, reducible)
        reductions.append({"item_index": candidate_index, "by_min": cut, "title": candidate.title})
        remaining -= cut
        if remaining == 0:
            break
    if remaining:
        return []
    return [{
        "kind": "compress_optional_activities",
        "path": f"/days/{day_index}/items/{item_index}/time_slot",
        "required_min": deficit,
        "last_index": through_index,
        "reductions": reductions,
        "reason": "返程衔接需要缩短多个未锁定游览建议，并将其后的餐休等安排等量前移；每个游览至少保留30分钟，用户锁定时间、预约及已核验交通不得移动。",
    }]


def _departure_repair_blocked(item) -> bool:
    if isinstance(item, dict):
        kind = str(item.get("kind") or "").casefold()
        source = item.get("source") or {}
        source_kind = source.get("kind")
        source_tool = source.get("tool")
    else:
        kind = _kind(item)
        source = item.source
        source_kind = source.kind
        source_tool = source.tool
    return (
        _item_locked(item)
        or kind in {"stay", "hotel", "lodging"}
        or source_kind == "tool" and source_tool not in TIME_ADJUSTABLE_ACTIVITY_TOOLS and bool(
            source.get("evidence_id") if isinstance(source, dict) else source.evidence_id
        )
    )


def _unique_place(name: str, places: Iterable) -> object | None:
    key = _normalize(name)
    if not key:
        return None
    places = list(places)
    matches = [place for place in places if key == _normalize(place.name) or place.query_name and key == _normalize(place.query_name)]
    if not matches:
        matches = [place for place in places if key in _normalize(place.name) or _normalize(place.name) in key]
    return matches[0] if len(matches) == 1 else None


def _find_leg(legs: list[TransportItem], from_id: str, to_id: str, day_index: int, places: dict) -> TransportItem | None:
    from agent.maps.places import normalize_place

    def endpoint_matches(name: str, place_id: str) -> bool:
        place = places[place_id]
        return normalize_place(name) in {
            normalize_place(place.name), normalize_place(place.query_name or ""),
        }

    matches = [
        leg for leg in legs
        if leg.source.kind == "tool"
        and leg.source.tool in _LOCAL_ROUTE_TOOLS
        and leg.from_place_id == from_id
        and leg.to_place_id == to_id
        and leg.day_index in (None, day_index)
        and endpoint_matches(leg.from_name, from_id)
        and endpoint_matches(leg.to_name, to_id)
    ]
    return matches[0] if len(matches) == 1 else None


def _interval(value: str) -> tuple[int, int] | None:
    return parse_time_range(value)


def _occupied_minutes(items: list, first: int, second: int, start: int, end: int) -> int:
    intervals = []
    for index, item in enumerate(items):
        if index in {first, second}:
            continue
        interval = _interval(item.time_slot)
        if interval and _kind(item) not in {"transport", "transit", "commute", "rail", "flight"}:
            left, right = max(start, interval[0]), min(end, interval[1])
            if right > left:
                intervals.append((left, right))
    return _union_minutes(intervals)


def _max_contiguous_free_minutes(
    items: list[DayItem],
    first_index: int,
    second_index: int,
    window_start: int,
    window_end: int,
) -> int:
    """Largest unbroken non-occupied interval between ``first_index`` and ``second_index``."""
    if window_end <= window_start:
        return 0
    busy = []
    for index, item in enumerate(items):
        if first_index < index < second_index:
            interval = _interval(item.time_slot)
            if interval and _kind(item) not in {"transport", "transit", "commute", "rail", "flight"}:
                clipped = (max(window_start, interval[0]), min(window_end, interval[1]))
                if clipped[1] > clipped[0]:
                    busy.append(clipped)
    if not busy:
        return window_end - window_start
    busy.sort()
    cursor = window_start
    best = 0
    for start, end in busy:
        if start > cursor:
            best = max(best, start - cursor)
        cursor = max(cursor, end)
    return max(best, window_end - cursor)


def _transport_windows(items: list, first: int, second: int, start: int, end: int) -> list[tuple[int, int]]:
    windows = []
    for index, item in enumerate(items):
        if index in {first, second}:
            continue
        if _kind(item) not in {"transport", "transit", "commute", "rail", "flight"}:
            continue
        interval = _interval(item.time_slot)
        if interval:
            left, right = max(start, interval[0]), min(end, interval[1])
            if right > left:
                windows.append((left, right))
    return windows


def _kind(item) -> str:
    kind = (item.kind or "").casefold()
    if kind in {"transport", "transit", "commute", "rail", "flight"}:
        return kind
    title = item.title.casefold()
    return "transport" if any(word in title for word in ("乘车", "乘坐", "前往", "交通", "高铁", "航班", "地铁接驳")) else kind


def _repair_suggestions(items: list, next_index: int, deficit: int, day_index: int) -> list[dict]:
    suggestions = []
    stop = next((index for index in range(next_index, len(items))
                 if _departure_repair_blocked(items[index])), len(items))
    later = items[next_index:stop]
    boundary = _interval(items[stop].time_slot) if stop < len(items) else None
    intervals = [_interval(item.time_slot) for item in later]
    if later and all(intervals) and (stop == len(items) or boundary and
            max(interval[1] for interval in intervals) + deficit <= boundary[0]):
        suggestions.append({
            "kind": "shift_later_items",
            "from_index": next_index,
            "until_index": stop,
            "by_min": deficit,
            "reason": "只顺延锁定安排之前的可调整时段；保留班次并复查后续接驳。",
        })
    for index in range(next_index - 1, -1, -1):
        item = items[index]
        interval = _interval(item.time_slot)
        if (
            _item_locked(item)
            or item.source.kind == "tool"
            or _kind(item) in _NON_TRANSPORT_KINDS | _TRANSPORT_KINDS
            or not interval
        ):
            continue
        if interval[1] - interval[0] > deficit:
            suggestions.append({
                "kind": "shorten_optional_activity",
                "path": f"/days/{day_index}/items/{index}/time_slot",
                "by_min": deficit,
                "title": item.title,
                "reason": "仅可缩短未锁定的推断活动，并重新核算该活动时长。",
            })
            break
    return suggestions


def _item_locked(item) -> bool:
    if isinstance(item, dict):
        fixed_time = item.get("fixed_time", False)
        kind = str(item.get("kind") or "").casefold()
        source = item.get("source") or {}
        source_kind = source.get("kind")
        source_tool = source.get("tool")
        evidence_id = source.get("evidence_id")
    else:
        fixed_time = item.fixed_time
        kind = item.kind.casefold()
        source_kind = item.source.kind
        source_tool = item.source.tool
        evidence_id = item.source.evidence_id
    verified_scheduled_transport = (
        kind in {"transport", "rail", "flight"}
        and source_kind == "tool"
        and evidence_id
        and source_tool in {"rail__get-tickets", "data__flight_quotes"}
    )
    return (
        fixed_time
        or kind in {"appointment", "booking"}
        or verified_scheduled_transport
    )


def _union_minutes(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    intervals.sort()
    total = 0
    start, end = intervals[0]
    for left, right in intervals[1:]:
        if left > end:
            total += end - start
            start, end = left, right
        else:
            end = max(end, right)
    return total + end - start


def _normalize(value: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", value).casefold()


