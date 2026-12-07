"""Run-local drafts and bounded field replacements; never shared across sessions."""

import json
import math
import re
from copy import deepcopy
from datetime import date
from itertools import pairwise
from typing import Any
from uuid import uuid4

from agent.itinerary.locks import has_explicit_lock
from agent.json_arguments import strict_json_loads

_RAIL_TOOL = "rail__get-tickets"
_RAIL_TRAIN_CODE = re.compile(r"^[GDKTZCS]\d{1,5}$")
_RAIL_ROUTE = re.compile(r"^\s*(.*?)\s*(?:→|->|至|到)\s*(.*?)\s*$")
_RAIL_SEATS = {"商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座"}
_PROTECTED_BUDGET_LINE = re.compile(
    r"铁路|高铁|火车|动车|车费|车票|票价|票|机票|航班|交通|地铁|公交|接驳|门票|入场券|"
    r"酒店|住宿|民宿|房费|房|已付|实付|已支付|已订|已预订|不可退|固定|"
    r"已确认|已核验|已验证|精确|实测|已出票|报价|"
    r"rail|train|ticket|fare|flight|transport|hotel|lodging|room|accommodation|stay|"
    r"paid|booked|fixed|verified|quote"
)
_FLEXIBLE_BUDGET_LINE = re.compile(r"餐饮|早餐|午餐|晚餐|用餐|饭费|备用金|机动金|预留")
_EXPLICIT_OTHER_ESTIMATE = re.compile(
    r"其他.{0,20}(?:估算|估计|预估|假设|参考)|(?:估算|估计|预估|假设|参考).{0,20}其他"
)


class RevisionError(ValueError):
    def __init__(self, message: str, field_errors: list[dict[str, Any]], *,
                 retained_payload: dict[str, Any] | None = None, applied_paths: list[str] | None = None) -> None:
        super().__init__(message)
        self.field_errors = field_errors
        self.retained_payload = retained_payload
        self.applied_paths = applied_paths or []


def _is_adjustable_budget_line(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    normalized = re.sub(r"\s+", "", value).casefold()
    if _PROTECTED_BUDGET_LINE.search(normalized):
        return False
    return bool(
        _FLEXIBLE_BUDGET_LINE.search(normalized)
        or _EXPLICIT_OTHER_ESTIMATE.search(normalized)
    )


def _rail_station_key(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    station = re.split(r"[（(\[【]", value.strip(), maxsplit=1)[0]
    station = re.sub(r"\s+", "", station).removesuffix("站")
    return station or None


def _rail_item_route(item: Any) -> tuple[str, str] | None:
    if not isinstance(item, dict):
        return None
    routes: list[tuple[str, str]] = []
    from_name = item.get("from_station") or item.get("from_name")
    to_name = item.get("to_station") or item.get("to_name")
    if from_name is not None or to_name is not None:
        route = (_rail_station_key(from_name), _rail_station_key(to_name))
        if route[0] is None or route[1] is None:
            return None
        routes.append((route[0], route[1]))

    title = item.get("title")
    if isinstance(title, str):
        match = _RAIL_ROUTE.fullmatch(title)
        if match:
            route = (
                _rail_station_key(match.group(1)),
                _rail_station_key(match.group(2)),
            )
            if route[0] is not None and route[1] is not None:
                routes.append((route[0], route[1]))

    if not routes or any(route != routes[0] for route in routes[1:]):
        return None
    return routes[0]


def _rail_item_endpoint(item: Any) -> tuple[str, str] | None:
    if not isinstance(item, dict) or not isinstance(item.get("title"), str):
        return None
    title = item["title"].strip()
    arrival = re.fullmatch(r"(?:抵达|到达)([\u4e00-\u9fffA-Za-z0-9]+站)", title)
    suffix = re.fullmatch(r"([\u4e00-\u9fffA-Za-z0-9]+站)(出发|到达)", title)
    if arrival:
        return "to_station", _rail_station_key(arrival.group(1))
    if suffix:
        return ("from_station" if suffix.group(2) == "出发" else "to_station"), _rail_station_key(suffix.group(1))
    return None


def _rail_endpoint_agrees(item: dict[str, Any], candidate: dict[str, Any]) -> bool:
    endpoint = _rail_item_endpoint(item)
    if not endpoint or endpoint[1] != _rail_station_key(candidate.get(endpoint[0])):
        return False
    if (
        any(item.get(key) is not None for key in ("from_station", "to_station", "from_name", "to_name"))
        and _rail_item_route(item) != (
            _rail_station_key(candidate["from_station"]), _rail_station_key(candidate["to_station"])
        )
    ):
        return False
    codes = set(re.findall(
        r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)",
        " ".join((item["title"], str(item.get("tips") or ""))), re.IGNORECASE,
    ))
    source = item.get("source") or {}
    return (
        (not codes or {code.upper() for code in codes} == {candidate["train_code"]})
        and (not source.get("evidence_id") or source["evidence_id"] == candidate["evidence_id"])
    )


def _is_unverified_activity_title(payload: dict[str, Any], path: str) -> bool:
    match = re.fullmatch(r"/days/(\d+)/items/(\d+)/title", path)
    if match is None:
        return False
    days = payload.get("days")
    day_index, item_index = map(int, match.groups())
    if not isinstance(days, list) or day_index >= len(days):
        return False
    items = days[day_index].get("items") if isinstance(days[day_index], dict) else None
    if not isinstance(items, list) or item_index >= len(items):
        return False
    item = items[item_index]
    return _is_unverified_activity_item(item)


def _is_unverified_activity_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    source = item.get("source")
    # A geocoder label alone is not evidence when coordinates and IDs are absent.
    return (
        isinstance(source, dict)
        and source.get("kind") in {"inference", "knowledge"}
        and source.get("tool") in (None, "data__amap_geocode")
        and source.get("evidence_id") is None
        and item.get("fixed_time") is not True
        and item.get("geo") is None
        and not item.get("place_ids")
    )


def _requested_place_identity_matches(left: str, right: str) -> bool:
    from agent.maps.places import (
        _ALIAS_TO_CANONICAL,
        _ALIASES,
        normalize_place,
        place_name_matches,
    )

    left_canonical = _ALIAS_TO_CANONICAL.get(left, left)
    right_canonical = _ALIAS_TO_CANONICAL.get(right, right)
    if (
        left in _ALIASES
        or left in _ALIAS_TO_CANONICAL
        or right in _ALIASES
        or right in _ALIAS_TO_CANONICAL
    ):
        return normalize_place(left_canonical) == normalize_place(right_canonical)
    return place_name_matches(left, right)


def _is_user_named_place(place: str, requested_names: set[str]) -> bool:
    """Only a place the user actually asked for must survive a revision.

    A model-composed compound such as "西湖苏堤" is not a user wish even when
    it contains one; protecting it rejects whole revisions that legitimately
    rewrite the title.
    """
    from agent.maps.places import _ALIAS_TO_CANONICAL, _ALIASES, normalize_place

    target = normalize_place(place)
    if not target:
        return False
    for name in requested_names:
        if normalize_place(name) == target:
            return True
        if (place in _ALIASES or place in _ALIAS_TO_CANONICAL) and _requested_place_identity_matches(name, place):
            return True
    return False


_TIME_SHIFT_CODES = {"departure_before_activity_end", "arrival_after_activity"}
_TIME_SHIFT_UNTOUCHABLE_KINDS = {"transport", "transit", "commute", "rail", "flight"}


def _hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def normalize_self_arranged_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize model-written manual transfers without deleting verified facts."""
    result = deepcopy(payload)
    for leg in result.get("transport") or []:
        if not isinstance(leg, dict):
            continue
        source = leg.get("source") or {}
        note = str(source.get("note") or "")
        summary = str(leg.get("summary") or "")
        route_note = note.startswith("路线查询端点与此交通段不匹配") or (
            note.startswith("未找到可核验的来源")
            and bool(re.search(r"高德|地图路线|路线规划", summary))
        )
        unverified_local = (
            leg.get("status") in {"verified", "pending"}
            and source.get("kind") in {"knowledge", "inference"}
            and not source.get("tool") and not source.get("evidence_id")
            and str(leg.get("mode") or "").casefold() not in {
                "rail", "train", "flight", "高铁", "铁路", "火车",
                "drive", "driving", "taxi", "驾车", "自驾", "出租车",
            }
            and route_note
            and re.fullmatch(r"\d{1,2}:\d{2}-\d{1,2}:\d{2}", str(leg.get("departure_window") or ""))
        )
        if unverified_local:
            leg["status"] = "self_arranged"
            # The old demotion note describes why evidence failed, but it is
            # not the contract used by the manual-transfer normalizer. Keep
            # the endpoint/window and replace the stale note with the explicit
            # user-plannable fallback marker.
            note = "本地接驳的自由安排窗口；不是已核验路线。"
        if leg.get("status") != "self_arranged":
            continue
        has_verified_fact = (
            source.get("kind") == "tool" or source.get("evidence_id")
            or any(
                isinstance(step, dict)
                and ((step.get("source") or {}).get("kind") == "tool"
                     or (step.get("source") or {}).get("evidence_id"))
                for step in [*(leg.get("route_steps") or []), *(leg.get("alternatives") or [])]
            )
        )
        if has_verified_fact:
            leg["status"] = "pending"
            continue
        if not re.fullmatch(r"\d{1,2}:\d{2}-\d{1,2}:\d{2}", str(leg.get("departure_window") or "")):
            leg["status"] = "pending"
            continue
        leg["mode"] = "self_arranged"
        leg["route_steps"] = []
        leg["alternatives"] = []
        leg["duration_min"] = None
        leg["distance_km"] = None
        leg["fare_cny"] = None
        leg["route_geometry"] = None
        leg["source"] = {
            "kind": "inference",
            "confidence": min(float(source.get("confidence", 0.6) or 0.6), 0.6),
            "note": note or "本地接驳的自由安排窗口；不是已核验路线。",
        }
    for day in result.get("days") or []:
        for item in (day.get("items") or []) if isinstance(day, dict) else []:
            if not isinstance(item, dict):
                continue
            value = item.get("transfer_status")
            if value not in (None, "self_arranged"):
                item["transfer_status"] = None
    return result


def _apply_station_transfer_repairs(payload: dict[str, Any], errors: list[dict[str, Any]]) -> None:
    """Use the verified train's station as the endpoint of an inferred manual transfer."""
    for error in errors:
        if error.get("code") != "station_transfer_destination_mismatch":
            continue
        match = re.fullmatch(r"/transport/(\d+)/to_name", str(error.get("path") or ""))
        if match is None:
            continue
        transport = payload.get("transport") or []
        index = int(match.group(1))
        if index >= len(transport) or not isinstance(transport[index], dict):
            continue
        leg = transport[index]
        source = leg.get("source") or {}
        if (
            leg.get("status") != "self_arranged"
            or source.get("kind") == "tool"
            or source.get("evidence_id")
            or not isinstance(error.get("expected"), str)
        ):
            continue
        leg["to_name"] = error["expected"]


def _apply_time_shift_repairs(
    payload: dict[str, Any], errors: list[dict[str, Any]], *, original: dict[str, Any] | None = None,
) -> None:
    """Move only movable activities so they clear an already verified departure.

    The checker computes the exact deficit; making the model re-derive it burned
    two revisions and ended in REPAIR_LIMIT. Fixed activities and transport
    items are never touched, so verified facts stay intact.
    """
    if not errors:
        return
    days = payload.get("days")
    if not isinstance(days, list):
        return
    for error in errors:
        if not isinstance(error, dict) or error.get("code") not in _TIME_SHIFT_CODES:
            continue
        match = re.fullmatch(
            r"/days/(\d+)/items/(\d+)/time_slot", str(error.get("path") or "")
        )
        if match is None:
            continue
        deficit = error.get("deficit_min")
        if type(deficit) is not int or deficit <= 0:
            continue
        day_index, item_index = int(match.group(1)), int(match.group(2))
        if day_index >= len(days):
            continue
        items = days[day_index].get("items")
        if not isinstance(items, list) or item_index >= len(items):
            continue
        item = items[item_index]
        if not isinstance(item, dict):
            continue
        if original is not None:
            old_items = original["days"][day_index].get("items") or []
            if (item_index >= len(old_items) or item.get("title") != old_items[item_index].get("title")
                    or item.get("time_slot") != old_items[item_index].get("time_slot")):
                continue
        movable = not item.get("fixed_time") and (
            str(item.get("kind") or "") not in _TIME_SHIFT_UNTOUCHABLE_KINDS
        )
        if not movable and error["code"] == "departure_before_activity_end":
            # The conflict points at the train itself: the activity that must
            # give way is the nearest movable one before it.
            for back in range(item_index - 1, -1, -1):
                previous = items[back]
                if (
                    isinstance(previous, dict)
                    and not previous.get("fixed_time")
                    and str(previous.get("kind") or "")
                    not in _TIME_SHIFT_UNTOUCHABLE_KINDS
                ):
                    item_index, item = back, previous
                    movable = True
                    break
        if not movable:
            continue
        slot = item.get("time_slot")
        if not isinstance(slot, str):
            continue
        window = re.fullmatch(r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})", slot.strip())
        if window is None:
            continue
        start = int(window.group(1)) * 60 + int(window.group(2))
        end = int(window.group(3)) * 60 + int(window.group(4))
        if error["code"] == "departure_before_activity_end":
            new_end = max(end - deficit, start + 30)
            if new_end >= end:
                # The pointed activity may already be at the 30-minute floor.
                # Use the verified train boundary and compress the latest
                # movable activities before it instead of asking the model to
                # rediscover the same multi-item reduction.
                if not _compress_before_verified_departure(payload, error):
                    continue
                continue
            item["time_slot"] = f"{_hhmm(start)}-{_hhmm(new_end)}"
            item["duration_min"] = new_end - start
        else:
            _shift_unlocked_items(items, item_index, deficit)


def _compress_before_verified_departure(payload: dict[str, Any], error: dict[str, Any]) -> bool:
    """Compress the last movable activities before a verified train boundary."""
    match = re.fullmatch(r"/days/(\d+)/items/(\d+)/time_slot", str(error.get("path") or ""))
    if match is None:
        return False
    day_index = int(match.group(1))
    days = payload.get("days") or []
    if day_index >= len(days) or not isinstance(days[day_index], dict):
        return False
    items = days[day_index].get("items") or []
    train = next(
        (
            leg for leg in payload.get("transport") or []
            if isinstance(leg, dict)
            and leg.get("source", {}).get("evidence_id") == error.get("evidence_id")
            and leg.get("departure_window")
        ),
        None,
    )
    window = _parse_slot(train.get("departure_window")) if train else None
    if window is None:
        return False
    boundary = window[0] - 10
    remaining = max(0, int(error.get("deficit_min") or 0))
    changed = False
    for index in range(len(items) - 1, -1, -1):
        item = items[index]
        if not isinstance(item, dict) or _time_shift_item_blocked(item):
            continue
        interval = _parse_slot(item.get("time_slot"))
        if interval is None or interval[0] >= window[0] or interval[1] <= boundary:
            continue
        floor = interval[0] + 30
        target_end = min(interval[1], boundary)
        cut = interval[1] - max(floor, target_end)
        if cut <= 0:
            continue
        cut = min(cut, remaining) if remaining else cut
        new_end = interval[1] - cut
        if new_end <= interval[0] or new_end - interval[0] < 30:
            continue
        item["time_slot"] = f"{_hhmm(interval[0])}-{_hhmm(new_end)}"
        item["duration_min"] = new_end - interval[0]
        remaining = max(0, remaining - cut)
        changed = True
        if remaining == 0:
            break
    return changed


def _shift_unlocked_items(items: list[dict[str, Any]], start_index: int, by_min: int) -> None:
    updates = []
    for item in items[start_index:]:
        if not isinstance(item, dict) or _time_shift_item_blocked(item):
            continue
        interval = _parse_slot(item.get("time_slot"))
        if interval is None:
            continue
        start, end = interval[0] + by_min, interval[1] + by_min
        if start < 0 or end >= 1440:
            return
        if any(_time_shift_item_blocked(other)
               and (window := _parse_slot(other.get("time_slot")))
               and start < window[1] and window[0] < end for other in items if isinstance(other, dict)):
            return
        updates.append((item, start, end))
    for item, start, end in updates:
        item["time_slot"] = f"{_hhmm(start)}-{_hhmm(end)}"
        item["duration_min"] = end - start


def _time_shift_item_blocked(item: dict[str, Any]) -> bool:
    source = item.get("source") or {}
    kind = str(item.get("kind") or "").casefold()
    return bool(
        item.get("fixed_time")
        or kind in _TIME_SHIFT_UNTOUCHABLE_KINDS
        or kind in {"stay", "hotel", "lodging"}
        or source.get("kind") == "tool" and source.get("evidence_id")
        or has_explicit_lock(str(item.get("tips") or ""))
    )


def safe_postmap_departure_repair(payload: dict[str, Any], errors: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Apply a safe departure repair without spending another model request.

    The validator may report a meal or other independent experience issue in
    the same pass. That issue must not prevent a deterministic schedule repair.
    When the activity is already at the 30-minute floor, the repair helper can
    compress the latest movable activities using the verified train boundary,
    even when the validator has no single-field suggestion.
    """
    from agent.itinerary.schedule import _departure_repair_blocked

    schedule_errors = [
        error for error in errors
        if isinstance(error, dict) and error.get("code") == "departure_before_activity_end"
    ]
    if len(schedule_errors) != 1:
        return None
    error = schedule_errors[0]
    suggestions = error.get("suggested_changes") or []
    if suggestions:
        if len(suggestions) != 1:
            return None
        suggestion = suggestions[0]
        if (not isinstance(suggestion, dict) or suggestion.get("kind") != "shorten_optional_activity"
                or suggestion.get("path") != error.get("path")
                or suggestion.get("by_min") != error.get("deficit_min")):
            return None
    match = re.fullmatch(r"/days/(\d+)/items/(\d+)/time_slot", str(error.get("path") or ""))
    if not match:
        return None
    try:
        item = payload["days"][int(match.group(1))]["items"][int(match.group(2))]
    except (KeyError, IndexError, TypeError):
        return None
    if not isinstance(item, dict) or _departure_repair_blocked(item):
        return None
    repaired = deepcopy(payload)
    _apply_time_shift_repairs(repaired, [error])
    return repaired if repaired != payload else None


def _parse_slot(value: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})", str(value or "").strip())
    if match is None:
        return None
    start = int(match.group(1)) * 60 + int(match.group(2))
    end = int(match.group(3)) * 60 + int(match.group(4))
    return (start, end) if end > start else None


def _apply_window_extension(
    payload: dict[str, Any], errors: list[dict[str, Any]]
) -> None:
    """Widen a verified transport window to hold its declared duration.

    A real duration may never be shortened, so the only fix is a later end. The
    validator already computed that window; it is applied here only when the
    wider slot still fits beside the day's other activities.
    """
    days = payload.get("days")
    if not isinstance(days, list) or not errors:
        return
    for error in errors:
        if not isinstance(error, dict) or error.get("code") != "duration_exceeds_window":
            continue
        for change in error.get("suggested_changes") or []:
            if not isinstance(change, dict):
                continue
            match = re.fullmatch(
                r"/days/(\d+)/items/(\d+)/time_slot", str(change.get("path") or "")
            )
            if match is None:
                continue
            proposed = _parse_slot(change.get("value"))
            if proposed is None:
                continue
            day_index, item_index = int(match.group(1)), int(match.group(2))
            if day_index >= len(days):
                continue
            items = days[day_index].get("items")
            if not isinstance(items, list) or item_index >= len(items):
                continue
            item = items[item_index]
            if not isinstance(item, dict) or item.get("fixed_time"):
                continue
            clash = False
            for other_index, other in enumerate(items):
                if other_index == item_index or not isinstance(other, dict):
                    continue
                other_slot = _parse_slot(other.get("time_slot"))
                if other_slot and proposed[0] < other_slot[1] and other_slot[0] < proposed[1]:
                    clash = True
                    break
            if clash:
                continue
            item["time_slot"] = str(change["value"])
            item["duration_min"] = proposed[1] - proposed[0]


def _apply_daily_sight_trim(
    payload: dict[str, Any], errors: list[dict[str, Any]]
) -> None:
    """Apply the checker's own over-limit trim instead of asking the model again.

    When a day holds more sights than the user allows, the validator already
    computes which optional sight becomes a rest slot. Three model revisions
    failed to adopt it, so the plan is trimmed here deterministically. Only
    entries the validator itself proposed are used.
    """
    days = payload.get("days")
    if not isinstance(days, list) or not errors:
        return
    for error in errors:
        if not isinstance(error, dict) or error.get("code") != "daily_sight_count":
            continue
        if "删减" not in str(error.get("message") or ""):
            continue
        for change in error.get("suggested_changes") or []:
            if not isinstance(change, dict):
                continue
            value = change.get("value")
            match = re.fullmatch(r"/days/(\d+)/items/(\d+)", str(change.get("path") or ""))
            if match is None or not isinstance(value, dict):
                continue
            if str(value.get("kind") or "") != "rest":
                continue
            day_index, item_index = int(match.group(1)), int(match.group(2))
            if day_index >= len(days):
                continue
            items = days[day_index].get("items")
            if not isinstance(items, list) or item_index >= len(items):
                continue
            items[item_index] = value


def _split_unverified_composite_activity_repairs(
    original_payload: dict[str, Any],
    payload: dict[str, Any],
    errors: list[dict[str, Any]],
    *,
    request_text: str | None = None,
) -> None:
    """Split simple unlocked conjunctions only when each required place is kept."""
    day_item_indexes: dict[int, set[int] | None] = {}
    ambiguous_item_indexes: dict[int, set[int] | None] = {}
    for error in errors:
        path = error.get("path")
        match = re.match(r"^/days/(\d+)/items(?:/(\d+))?(?:/|$)", path or "")
        code = error.get("code")
        if code not in {"ambiguous_activity_place", "requested_place_missing"} or match is None:
            continue
        day_index = int(match.group(1))
        if match.group(2) is None:
            day_item_indexes[day_index] = None
            if code == "ambiguous_activity_place":
                ambiguous_item_indexes[day_index] = None
        else:
            if day_index not in day_item_indexes:
                day_item_indexes[day_index] = set()
            if day_item_indexes[day_index] is not None:
                day_item_indexes[day_index].add(int(match.group(2)))
            if code == "ambiguous_activity_place":
                if day_index not in ambiguous_item_indexes:
                    ambiguous_item_indexes[day_index] = set()
                if ambiguous_item_indexes[day_index] is not None:
                    ambiguous_item_indexes[day_index].add(int(match.group(2)))
    if not day_item_indexes:
        return

    from agent.itinerary.validation import time_range
    from agent.maps.places import (
        activity_places,
        included_activity_title_parts,
        normalize_place,
        place_name_matches,
    )
    from agent.planning.requests import requested_places

    alternatives = re.compile(r"或者|还是|或|任选|二选一|备选|其一|之一|[/／]")
    connector = re.compile(r"以及|与|及|和|、|，|,|&|＆")
    lead = re.compile(r"^(游览|参观|游玩|漫步|打卡|体验)\s*")
    tail = re.compile(r"(?:游览|参观|游玩|漫步|打卡|体验)$")
    days = payload.get("days")
    original_days = original_payload.get("days")
    if not isinstance(days, list) or not isinstance(original_days, list):
        return

    requested_names: set[str] = set()
    if isinstance(request_text, str) and request_text.strip():
        requested_names.update(requested_places(request_text))
    preferences = (original_payload.get("request_summary") or {}).get("preferences") or []
    if isinstance(preferences, list):
        for preference in preferences:
            if not isinstance(preference, str):
                continue
            value = preference.strip()
            if not value or re.match(r"^(?:不|别|避免|取消|放弃|跳过)", value):
                continue
            value = re.sub(
                r"^(?:必须去|一定要去|必去|最想去|想去|希望游览|希望去|想看|安排|到访)\s*",
                "",
                value,
            )
            if value:
                requested_names.update(requested_places(f"想去{value}"))
    requested_names.update(
        expected.strip()
        for error in errors
        if error.get("code") == "requested_place_missing"
        and isinstance((expected := error.get("expected")), str)
        and expected.strip()
    )

    def explicitly_present(name: str, items: list[Any]) -> bool:
        return any(
            isinstance(item, dict)
            and isinstance(item.get("title"), str)
            and any(
                _requested_place_identity_matches(name, parsed)
                for parsed in activity_places(
                    item["title"], str(item.get("kind") or "activity")
                )
            )
            for item in items
        )

    def qualify_parent_title(parent: str, title: str) -> str:
        prefix_match = lead.match(title.strip())
        prefix = prefix_match.group(1) if prefix_match else ""
        body = title.strip()[prefix_match.end():] if prefix_match else title.strip()
        if normalize_place(parent) in normalize_place(body):
            return title
        return f"{prefix}{parent}·{body}"

    def requested_missing_targets_item(
        day_index: int, item_index: int, places: list[str]
    ) -> bool:
        for error in errors:
            if error.get("code") != "requested_place_missing":
                continue
            match = re.match(
                r"^/days/(\d+)/items(?:/(\d+))?(?:/|$)",
                error.get("path") or "",
            )
            expected = error.get("expected")
            if (
                match is None
                or int(match.group(1)) != day_index
                or match.group(2) is not None
                and int(match.group(2)) != item_index
                or not isinstance(expected, str)
            ):
                continue
            if any(
                _requested_place_identity_matches(expected, place)
                for place in places
            ):
                return True
        return False

    for day_index, target_indexes in sorted(day_item_indexes.items()):
        if day_index >= len(days) or not isinstance(days[day_index], dict):
            continue
        items = days[day_index].get("items")
        original_items = original_days[day_index].get("items") if day_index < len(original_days) else None
        if not isinstance(items, list) or not isinstance(original_items, list):
            continue
        split_items = []
        changed = False
        for item_index, item in enumerate(items):
            if target_indexes is not None and item_index not in target_indexes:
                split_items.append(item)
                continue
            ambiguous_indexes = ambiguous_item_indexes.get(day_index, set())
            ambiguous_target = (
                day_index in ambiguous_item_indexes
                and (
                    ambiguous_indexes is None
                    or item_index in ambiguous_indexes
                )
            )
            if not isinstance(item, dict):
                split_items.append(item)
                continue
            title = item.get("title")
            source = item.get("source")
            if (
                not isinstance(title, str)
                or alternatives.search(title)
                or not _is_unverified_activity_item(item)
            ):
                split_items.append(item)
                continue

            kind = str(item.get("kind") or "activity")
            places = activity_places(title, kind)
            if not ambiguous_target and not requested_missing_targets_item(
                day_index, item_index, places
            ):
                split_items.append(item)
                continue
            if len(places) == 1 and item_index < len(original_items):
                original_item = original_items[item_index]
                original_title = (
                    original_item.get("title")
                    if isinstance(original_item, dict)
                    else None
                )
                original_places = (
                    activity_places(
                        original_title,
                        str(original_item.get("kind") or "activity"),
                    )
                    if isinstance(original_title, str)
                    and isinstance(original_item, dict)
                    else []
                )
                all_explicitly_requested = all(
                    any(
                        _requested_place_identity_matches(requested, place)
                        for requested in requested_names
                    )
                    for place in original_places
                )
                current_place_was_in_original = any(
                    _requested_place_identity_matches(places[0], original_place)
                    for original_place in original_places
                )
                if (
                    isinstance(original_title, str)
                    and not alternatives.search(original_title)
                    and _is_unverified_activity_item(original_item)
                    and len(original_places) > 1
                    and all_explicitly_requested
                    and current_place_was_in_original
                ):
                    title = original_title
                    places = original_places
            listed = re.fullmatch(r"(.+?)[（(]([^()（）]+)[）)]", title.strip())
            bracket_list = bool(listed and re.search(r"[、，,→+]|以及|与|及|和", listed[2]))
            collapsed_description = False
            if bracket_list and len(places) > 1:
                retained = [
                    place for place in places
                    if place != "最美转角"
                    or _is_user_named_place(place, requested_names)
                    or place in (request_text or "")
                ]
                collapsed_description = len(retained) != len(places)
                places = retained
                parent_title = re.sub(r"(?:东线|西线|南线|北线)$", "", listed[1].strip())
                parent_places = activity_places(parent_title, kind)
                for parent in sorted(requested_names):
                    if (
                        any(_is_user_named_place(value, {parent}) for value in parent_places)
                        and parent not in places
                        and not explicitly_present(parent, [*split_items, *items[item_index + 1:]])
                    ):
                        places.insert(0, parent)
            if not places or (len(places) < 2 and not collapsed_description) or len(set(places)) != len(places):
                split_items.append(item)
                continue

            prefix_match = lead.match(title.strip())
            prefix = prefix_match.group(1) if prefix_match else ""
            body = title.strip()[prefix_match.end():] if prefix_match else title.strip()
            included_parts = included_activity_title_parts(body)
            parts = list(places) if bracket_list else (
                [
                    part.strip()
                    for value in included_parts
                    for part in connector.split(value)
                    if part.strip()
                ]
                if included_parts
                else [part.strip() for part in connector.split(body) if part.strip()]
            )
            if len(parts) == 1 and len(places) == 2:
                parenthetical = re.fullmatch(
                    r"(.+?)[（(]([^()（）]+)[）)]", body.strip()
                )
                if parenthetical:
                    parts = [
                        parenthetical.group(1).strip(),
                        parenthetical.group(2).strip(),
                    ]
            parts = [tail.sub("", part).strip() for part in parts]
            parsed_parts = [activity_places(part, kind) for part in parts]
            if (
                len(parts) != len(places)
                or any(
                    len(parsed) != 1
                    or normalize_place(parsed[0]) != normalize_place(place)
                    for parsed, place in zip(parsed_parts, places)
                )
            ):
                split_items.append(item)
                continue

            interval = time_range(str(item.get("time_slot") or ""))
            if interval is None:
                split_items.append(item)
                continue
            start, end = interval
            total_minutes = end - start
            if total_minutes < 30 * len(places):
                split_items.append(item)
                continue
            duration = item.get("duration_min")
            if duration is not None and duration != total_minutes:
                split_items.append(item)
                continue

            base, remainder = divmod(total_minutes, len(places))
            cursor = start
            for index, place in enumerate(places):
                part_duration = base + (1 if index < remainder else 0)
                part_end = cursor + part_duration
                part_item = deepcopy(item)
                part_item.update(
                    title=f"{prefix}{place}",
                    time_slot=(
                        f"{cursor // 60:02d}:{cursor % 60:02d}-"
                        f"{part_end // 60:02d}:{part_end % 60:02d}"
                    ),
                    duration_min=part_duration,
                    geo=None,
                    place_ids=[],
                    source={
                        **source,
                        "kind": "inference",
                        "tool": None,
                        "evidence_id": None,
                        "note": "复合活动已拆分；独立地点证据待核验。",
                    },
                )
                part_item["tips"] = (
                    "按当天体力和现场指引安排游览；具体入口与接驳待核实。"
                )
                split_items.append(part_item)
                cursor = part_end
            changed = True
        if changed:
            days[day_index]["items"] = split_items

        if not requested_names:
            continue
        current_items = days[day_index].get("items") or []
        for error in errors:
            path = error.get("path")
            match = re.match(r"^/days/(\d+)/items(?:/(\d+))?(?:/|$)", path or "")
            if (
                error.get("code") not in {"ambiguous_activity_place", "requested_place_missing"}
                or not match
                or int(match.group(1)) != day_index
            ):
                continue
            indexes = (
                [int(match.group(2))]
                if match.group(2) is not None
                else list(range(len(original_items)))
            )
            for original_index in indexes:
                if original_index >= len(original_items):
                    continue
                original_item = original_items[original_index]
                if not isinstance(original_item, dict):
                    continue
                title = original_item.get("title")
                if (
                    not isinstance(title, str)
                    or not _is_unverified_activity_item(original_item)
                ):
                    continue
                original_places = activity_places(
                    title, str(original_item.get("kind") or "activity")
                )
                if len(original_places) < 2:
                    continue
                for required in original_places:
                    if not _is_user_named_place(required, requested_names):
                        # A place the model invented inside its own title is
                        # not a user wish; rewriting that title is allowed.
                        continue
                    if explicitly_present(required, current_items):
                        continue

                    related = [
                        item
                        for item in current_items
                        if isinstance(item, dict)
                        and isinstance(item.get("title"), str)
                        and any(
                            other != required
                            and place_name_matches(required, parsed)
                            for other in original_places
                            for parsed in activity_places(
                                item["title"], str(item.get("kind") or "activity")
                            )
                        )
                    ]
                    if len(related) != 1:
                        raise ValueError(
                            f"修订不得丢弃用户明确要求的地点“{required}”；"
                            "请保留为独立活动，或在证据确认属于该子地点时使用父级·子地点标题。"
                        )
                    related[0]["title"] = qualify_parent_title(required, related[0]["title"])


def _can_fallback_split_conflicting_title(
    payload: dict[str, Any], path: str, errors: list[dict[str, Any]]
) -> bool:
    match = re.fullmatch(r"/days/(\d+)/items/(\d+)/title", path)
    if match is None or not _is_unverified_activity_title(payload, path):
        return False
    day_index = int(match.group(1))
    items = (payload.get("days") or [])[day_index].get("items") or []
    before_count = len(items)
    trial = deepcopy(payload)
    relevant_errors = [
        error
        for error in errors
        if error.get("code") == "ambiguous_activity_place"
        and error.get("path") == path
    ]
    if not relevant_errors:
        return False
    _split_unverified_composite_activity_repairs(
        payload, trial, relevant_errors
    )
    trial_items = (trial.get("days") or [])[day_index].get("items") or []
    return len(trial_items) > before_count


def _restore_day_breaks(original: dict, payload: dict, replaced_paths: set[str], query: str) -> None:
    """Keep a previously planned break only when its same-day window still fits."""
    from agent.itinerary.experience import (
        _free_slot,
        _lunch_exempt,
        requested_midday_rest,
    )

    for path in replaced_paths:
        match = re.fullmatch(r"/days/(\d+)/items", path)
        if not match:
            continue
        index = int(match[1])
        if index >= min(len(original.get("days") or []), len(payload.get("days") or [])):
            continue
        items = payload["days"][index].get("items") or []
        for old in original["days"][index].get("items") or []:
            title = str(old.get("title") or "")
            meal = bool(re.search(r"午餐|午饭|用餐", title)) and not re.search(r"早餐|晚餐|早饭|晚饭", title)
            rest = bool(re.search(r"午休|午间休息", title)) and requested_midday_rest(query)
            if (not meal or _lunch_exempt(query)) and not rest:
                continue
            if any(re.search(r"午餐|午饭|用餐" if meal else r"午休|午间休息", str(item.get("title") or ""))
                   for item in items):
                continue
            slot = _parse_slot(old.get("time_slot"))
            if not slot or _free_slot(payload, index, slot[1] - slot[0], *slot) != slot:
                continue
            if any(leg.get("day_index") in (None, index)
                   and (window := _parse_slot(leg.get("departure_window")))
                   and slot[0] < window[1] and window[0] < slot[1]
                   for leg in payload.get("transport") or [] if isinstance(leg, dict)):
                continue
            items.append(deepcopy(old))
            items.sort(key=lambda item: (_parse_slot(item.get("time_slot")) or (1440, 1440))[0])
        payload["days"][index]["items"] = items


def _restore_requested_day_items(
    original_payload: dict[str, Any],
    payload: dict[str, Any],
    request_text: str | None,
    replaced_paths: set[str],
) -> None:
    if not isinstance(request_text, str) or not request_text.strip():
        return

    from agent.itinerary.locks import is_time_locked
    from agent.itinerary.validation import time_range
    from agent.maps.places import activity_places
    from agent.planning.requests import requested_places

    requested_names = set(requested_places(request_text))
    preferences = (original_payload.get("request_summary") or {}).get("preferences") or []
    if isinstance(preferences, list):
        for preference in preferences:
            if isinstance(preference, str) and preference.strip():
                requested_names.update(requested_places(f"想去{preference.strip()}"))
    if not requested_names:
        return

    known_places = {
        place["id"]: place
        for draft in (original_payload, payload)
        for place in draft.get("map_places") or []
        if isinstance(place, dict) and place.get("id")
    }

    def covers(item: dict, requested: str, reference: dict | None = None) -> bool:
        if not isinstance(item, dict) or not isinstance(item.get("title"), str):
            return False
        if not any(_requested_place_identity_matches(requested, place) for place in activity_places(
            item["title"], str(item.get("kind") or "activity")
        )):
            return False
        linked = [known_places[identifier] for identifier in item.get("place_ids") or []
                  if identifier in known_places]
        if linked and not any(_requested_place_identity_matches(
            requested, str(place.get("name") or place.get("query_name") or "")
        ) for place in linked):
            return False
        if reference is not None:
            old_ids, new_ids = set(reference.get("place_ids") or []), set(item.get("place_ids") or [])
            if old_ids and new_ids and old_ids.isdisjoint(new_ids):
                old_pois = {known_places[identifier].get("poi_id") for identifier in old_ids
                            if identifier in known_places and known_places[identifier].get("poi_id")}
                new_pois = {place["poi_id"] for place in linked if place.get("poi_id")}
                if not old_pois.intersection(new_pois):
                    return False
        return True

    def day_scoped(requested: str, item: dict) -> bool:
        if is_time_locked(item):
            return True
        for clause in re.split(r"[，,。；;\n]", request_text):
            if requested not in clause:
                continue
            # A trip date range alone does not pin this place to each original day.
            clause = re.sub(
                r"(?:\d{4}[-/年])?\d{1,2}[-/月]\d{1,2}日?\s*(?:至|到|~|～|—)\s*"
                r"(?:\d{4}[-/年])?(?:\d{1,2}[-/月])?\d{1,2}日?", "", clause,
            )
            if re.search(
                r"第(?:\d+|[一二三四五六七八九十]+)天|(?:\d{4}[-/年])?\d{1,2}[-/月]\d{1,2}(?:日|号)?"
                r"|每天|每日|天天|复访|再去|重游|[两二三四五六七八九十2-9]次", clause,
            ):
                return True
        return False

    original_days = original_payload.get("days") or []
    days = payload.get("days") or []
    for path in sorted(replaced_paths):
        match = re.fullmatch(r"/days/(\d+)/items", path)
        if match is None:
            continue
        day_index = int(match.group(1))
        if day_index >= len(original_days) or day_index >= len(days):
            continue
        original_items = original_days[day_index].get("items") or []
        current_items = days[day_index].setdefault("items", [])
        if not isinstance(original_items, list) or not isinstance(current_items, list):
            continue

        for requested in sorted(requested_names):
            source_item = next(
                (
                    item
                    for item in original_items
                    if isinstance(item, dict)
                    and isinstance(item.get("title"), str)
                    and any(
                        _requested_place_identity_matches(requested, place)
                        for place in activity_places(
                            item["title"], str(item.get("kind") or "activity")
                        )
                    )
                ),
                None,
            )
            if source_item is None:
                continue

            candidate_days = [days[day_index]] if day_scoped(requested, source_item) else days
            if any(covers(item, requested, source_item)
                   for day in candidate_days for item in day.get("items") or []):
                continue

            restored_items = [deepcopy(source_item)]
            source_places = activity_places(
                str(source_item.get("title") or ""),
                str(source_item.get("kind") or "activity"),
            )
            if len(source_places) > 1:
                trial = {
                    "request_summary": {"preferences": []},
                    "days": [{"items": [deepcopy(source_item)]}],
                }
                _split_unverified_composite_activity_repairs(
                    trial,
                    trial,
                    [{
                        "code": "ambiguous_activity_place",
                        "path": "/days/0/items/0/title",
                    }],
                    request_text=request_text,
                )
                restored_items = trial["days"][0]["items"]

            for restored in restored_items:
                title = restored.get("title")
                if not isinstance(title, str):
                    continue
                restored_places = activity_places(
                    title, str(restored.get("kind") or "activity")
                )
                if not any(
                    _requested_place_identity_matches(requested, place)
                    for place in restored_places
                ):
                    continue

                restored_range = time_range(str(restored.get("time_slot") or ""))
                if restored_range is None:
                    current_items.append(restored)
                    continue
                insert_at = next(
                    (
                        index
                        for index, item in enumerate(current_items)
                        if isinstance(item, dict)
                        and (item_range := time_range(str(item.get("time_slot") or "")))
                        is not None
                        and item_range[0] > restored_range[0]
                    ),
                    len(current_items),
                )
                current_items.insert(insert_at, restored)


def _insert_requested_place_placeholder(
    payload: dict[str, Any],
    errors: list[dict[str, Any]],
) -> None:
    """Keep an omitted named sight visible without inventing map evidence.

    A repair model can still return a valid-looking day array while silently
    dropping the named sight that caused the repair.  When the validator has
    already identified the exact day, reserve a short free interval for that
    sight.  The placeholder carries no coordinates, place IDs, or tool
    evidence; the normal map/source pass can resolve it later.
    """
    from agent.itinerary.validation import time_range
    from agent.maps.places import activity_places

    days = payload.get("days")
    if not isinstance(days, list):
        return
    targets: dict[int, list[str]] = {}
    for error in errors:
        if error.get("code") != "requested_place_missing":
            continue
        expected = error.get("expected")
        match = re.match(r"^/days/(\d+)/items(?:/|$)", error.get("path") or "")
        if not isinstance(expected, str) or not expected.strip() or match is None:
            continue
        targets.setdefault(int(match.group(1)), []).append(expected.strip())

    for day_index, expected_names in targets.items():
        if day_index >= len(days) or not isinstance(days[day_index], dict):
            continue
        items = days[day_index].get("items")
        if not isinstance(items, list):
            continue
        intervals = sorted(
            interval
            for item in items
            if isinstance(item, dict)
            for interval in [time_range(str(item.get("time_slot") or ""))]
            if interval is not None
        )
        for expected in dict.fromkeys(expected_names):
            if any(
                isinstance(item, dict)
                and isinstance(item.get("title"), str)
                and any(
                    _requested_place_identity_matches(expected, place)
                    for place in activity_places(
                        item["title"], str(item.get("kind") or "activity")
                    )
                )
                for item in items
            ):
                continue

            occupied = sorted([(8 * 60, 8 * 60), *intervals, (20 * 60, 20 * 60)])
            gaps = [
                (end, next_start)
                for (_, end), (next_start, _) in pairwise(occupied)
                if next_start - end >= 30
            ]
            if not gaps:
                continue
            start, end = max(gaps, key=lambda gap: (gap[1] - gap[0], -gap[0]))
            end = min(start + 30, end)
            placeholder = {
                "time_slot": (
                    f"{start // 60:02d}:{start % 60:02d}-"
                    f"{end // 60:02d}:{end % 60:02d}"
                ),
                "title": expected,
                "kind": "activity",
                "duration_min": end - start,
                "fixed_time": False,
                "tips": "用户明确指定的地点；具体点位、入口与接驳待核验。",
                "geo": None,
                "place_ids": [],
                "source": {
                    "kind": "inference",
                    "tool": None,
                    "evidence_id": None,
                    "note": "为保留用户指定地点而插入的待核验占位活动。",
                },
            }
            insert_at = next(
                (
                    index
                    for index, item in enumerate(items)
                    if isinstance(item, dict)
                    and (item_range := time_range(str(item.get("time_slot") or "")))
                    is not None
                    and item_range[0] > start
                ),
                len(items),
            )
            items.insert(insert_at, placeholder)
            intervals.append((start, end))
            intervals.sort()
            unconfirmed = payload.get("unconfirmed")
            if not isinstance(unconfirmed, list):
                unconfirmed = []
                payload["unconfirmed"] = unconfirmed
            note = f"待核验：用户指定地点“{expected}”已保留为独立活动，占位时段和入口接驳需继续核实。"
            if note not in unconfirmed:
                unconfirmed.append(note)


def _complete_verified_rail_candidate(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    travel_date = value.get("date")
    from_station = value.get("from_station")
    to_station = value.get("to_station")
    train_code = value.get("train_code")
    seat = value.get("seat")
    fare = value.get("fare_cny_per_person")
    departure = value.get("departure_time")
    arrival = value.get("arrival_time")
    duration = value.get("duration_min")
    evidence_id = value.get("evidence_id")

    if not isinstance(travel_date, str):
        return None
    try:
        parsed_date = date.fromisoformat(travel_date)
    except ValueError:
        return None
    if parsed_date.isoformat() != travel_date:
        return None
    from_key = _rail_station_key(from_station)
    to_key = _rail_station_key(to_station)
    if from_key is None or to_key is None or from_key == to_key:
        return None
    if not isinstance(train_code, str) or not _RAIL_TRAIN_CODE.fullmatch(train_code):
        return None
    if not isinstance(seat, str) or seat not in _RAIL_SEATS:
        return None
    if isinstance(fare, bool) or not isinstance(fare, (int, float)):
        return None
    try:
        fare_value = float(fare)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(fare_value) or fare_value <= 0:
        return None

    def normalized_time(value: Any) -> str | None:
        if not isinstance(value, str):
            return None
        match = re.fullmatch(r"(\d{1,2}):([0-5]\d)", value)
        if match is None or int(match.group(1)) > 23:
            return None
        return f"{int(match.group(1)):02d}:{match.group(2)}"

    departure = normalized_time(departure)
    arrival = normalized_time(arrival)
    if departure is None or arrival is None:
        return None
    if isinstance(duration, bool) or not isinstance(duration, int) or duration <= 0:
        return None
    departure_minutes = int(departure[:2]) * 60 + int(departure[3:])
    arrival_minutes = int(arrival[:2]) * 60 + int(arrival[3:])
    if (arrival_minutes - departure_minutes) % (24 * 60) != duration:
        return None
    if (
        not isinstance(evidence_id, str)
        or not evidence_id.strip()
        or evidence_id != evidence_id.strip()
    ):
        return None
    return {
        "date": travel_date,
        "from_station": from_station.strip(),
        "to_station": to_station.strip(),
        "train_code": train_code,
        "seat": seat,
        "fare_cny_per_person": fare_value,
        "departure_time": departure,
        "arrival_time": arrival,
        "duration_min": duration,
        "evidence_id": evidence_id,
    }


def _is_rail_tool_item(item: Any) -> bool:
    if not isinstance(item, dict) or item.get("kind") != "transport":
        return False
    source = item.get("source")
    return (
        isinstance(source, dict)
        and source.get("kind") == "tool"
        and source.get("tool") == _RAIL_TOOL
    )


def _normalize_rail_repair_item(item: dict[str, Any], candidate: dict[str, Any]) -> None:
    item["title"] = f"{candidate['from_station']}→{candidate['to_station']}"
    item["time_slot"] = (
        f"{candidate['departure_time']}-{candidate['arrival_time']}"
    )
    item["duration_min"] = candidate["duration_min"]
    fare = candidate["fare_cny_per_person"]
    fare_text = f"{fare:g}"
    item["tips"] = (
        f"乘坐{candidate['train_code']}次，{candidate['seat']}，"
        f"票价 ¥{fare_text}/人。"
    )
    item["fixed_time"] = True
    source = deepcopy(item["source"])
    source.update(
        kind="tool", tool=_RAIL_TOOL, evidence_id=candidate["evidence_id"]
    )
    item["source"] = source


def _project_parent_repair_changes(
    changes: list[dict[str, Any]], allowed_paths: set[str] | None
) -> list[dict[str, Any]]:
    if allowed_paths is None:
        return changes

    projected: list[dict[str, Any]] = []
    for change in changes:
        path = change.get("path") if isinstance(change, dict) else None
        if not isinstance(path, str) or not path.startswith("/") or path == "/":
            projected.append(change)
            continue
        if any(path == allowed or path.startswith(allowed + "/") for allowed in allowed_paths):
            projected.append(change)
            continue

        descendants = sorted(
            allowed for allowed in allowed_paths if allowed.startswith(path + "/")
        )
        if not descendants:
            projected.append(change)
            continue

        value = change.get("value")
        extracted = 0
        for allowed in descendants:
            node = value
            relative = allowed[len(path) + 1:]
            try:
                for raw_part in relative.split("/"):
                    part = raw_part.replace("~1", "/").replace("~0", "~")
                    if isinstance(node, list) and part.isdecimal():
                        node = node[int(part)]
                    elif isinstance(node, dict):
                        node = node[part]
                    else:
                        raise KeyError(part)
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            projected.append({"path": allowed, "value": deepcopy(node)})
            extracted += 1
        if not extracted:
            raise ValueError(
                f"修正只能修改校验指出的字段和关联活动；父级修订路径 {path} "
                "未包含允许修改的字段。"
            )

    if len(projected) > 20:
        raise ValueError("将父级修订收窄到允许字段后超过 20 个修改项。")
    return projected


def _normalize_revision_changes(changes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decode only schema-declared containers before projection and repair helpers."""
    from agent.schemas import Itinerary

    schema = Itinerary.model_json_schema()
    definitions = schema.get("$defs", {})

    def concrete(definition: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in definition:
            return concrete(definitions.get(definition["$ref"].rsplit("/", 1)[-1], {}))
        variants = definition.get("anyOf")
        if variants:
            return concrete(next((branch for branch in variants if branch.get("type") != "null"), {}))
        return definition

    def normalize(value: Any, definition: dict[str, Any], path: str) -> Any:
        nullable = any(branch.get("type") == "null" for branch in definition.get("anyOf", []))
        definition = concrete(definition)
        kind = definition.get("type")
        if kind not in {"array", "object"} or value is None and nullable:
            return deepcopy(value)
        if isinstance(value, str):
            try:
                value = strict_json_loads(value)
            except ValueError:
                pass
        if not isinstance(value, list if kind == "array" else dict):
            message = f"修订字段 {path} 必须为 JSON {kind}；不能写入普通字符串或错误结构。"
            raise RevisionError(message, [{"code": "revision_invalid", "path": path,
                                           "expected_type": kind, "message": message}])
        if isinstance(value, list):
            return [normalize(item, definition.get("items", {}), f"{path}/{index}")
                    for index, item in enumerate(value)]
        properties = definition.get("properties", {})
        return {key: normalize(item, properties.get(key, {}), f"{path}/{key}")
                for key, item in value.items()}

    result = []
    for change in changes:
        if not isinstance(change, dict) or not isinstance(change.get("path"), str) or "value" not in change:
            result.append(change)
            continue
        definition = schema
        for part in change["path"].lstrip("/").split("/"):
            definition = concrete(definition)
            definition = (definition.get("items", {}) if definition.get("type") == "array"
                          else definition.get("properties", {}).get(part.replace("~1", "/").replace("~0", "~"), {}))
        result.append({**change, "value": normalize(change["value"], definition, change["path"])})
    return result


class AnswerCandidates:
    def __init__(self) -> None:
        self.payloads: dict[str, dict[str, Any]] = {}
        self.calls: dict[str, str] = {}
        self.repair_paths: dict[str, set[str]] = {}
        self.repair_errors: dict[str, list[dict[str, Any]]] = {}

    def restrict_repair(self, candidate_id: str, errors: list[dict[str, Any]]) -> None:
        self.repair_errors[candidate_id] = deepcopy(errors)
        paths: set[str] = set()
        day_repair_paths: set[str] = set()
        for error in errors:
            if error.get("code") == "day_too_long":
                root_path = error.get("path")
                suggestions = error.get("suggested_changes") or []
                suggested_paths = {
                    change["path"]
                    for change in suggestions
                    if isinstance(change, dict)
                    and isinstance(root_path, str)
                    and isinstance(change.get("path"), str)
                    and change["path"].startswith(root_path + "/")
                }
                if suggested_paths:
                    paths.update(suggested_paths)
                    continue

            if error.get("code") == "daily_sight_count":
                suggested_paths = {
                    change["path"]
                    for change in error.get("suggested_changes", [])
                    if isinstance(change, dict)
                    and isinstance(change.get("path"), str)
                }
                if suggested_paths or error.get("safe_suggestion_only") is True:
                    paths.update(suggested_paths)
                    continue

            error_paths = {
                path
                for path in [
                    error.get("path"),
                    *error.get("related_paths", []),
                    *(change.get("path") for change in error.get("suggested_changes", [])),
                ]
                if isinstance(path, str)
            }
            if error.get("code") in {
                "detail_incomplete", "invalid_time_range", "duration_mismatch",
            }:
                paths.update(error_paths)
                continue
            if (
                error.get("code") in {"ambiguous_activity_place", "requested_place_missing"}
                and len(error_paths) == 1
                and _is_unverified_activity_title(
                    self.payloads[candidate_id], next(iter(error_paths))
                )
            ):
                paths.update(error_paths)
                continue
            if error.get("code") == "duplicate_activity":
                suggested_paths = {
                    change["path"]
                    for change in error.get("suggested_changes", [])
                    if isinstance(change.get("path"), str)
                }
                paths.update(suggested_paths or error_paths)
            else:
                paths.update(error_paths)
                day_repair_paths.update(error_paths)
                if error.get("code") == "accommodation_in_activities":
                    paths.add("/unconfirmed")
        for path in day_repair_paths:
            if path.startswith("/days/") and "/items" in path:
                paths.add(path.split("/items", 1)[0] + "/items")
        self.repair_paths[candidate_id] = paths

    def restrict_budget_repair(
        self,
        candidate_id: str,
        error: dict[str, Any],
        *,
        food_cost_locked: bool = False,
    ) -> set[str]:
        """Allow only the total and explicitly flexible estimate amounts."""
        errors = [deepcopy(error)]
        self.repair_errors[candidate_id] = errors
        paths: set[str] = set()
        estimate = self.payloads[candidate_id].get("budget_estimate")
        breakdown = estimate.get("breakdown") if isinstance(estimate, dict) else None
        if isinstance(breakdown, list):
            for index, line in enumerate(breakdown):
                item_name = line.get("item") if isinstance(line, dict) else None
                amount = line.get("amount_cny") if isinstance(line, dict) else None
                if (
                    isinstance(line, dict)
                    and _is_adjustable_budget_line(item_name)
                    and isinstance(amount, (int, float))
                    and not isinstance(amount, bool)
                    and math.isfinite(amount)
                    and amount > 0
                    and not (
                        food_cost_locked
                        and isinstance(item_name, str)
                        and re.search(r"餐饮|早餐|午餐|晚餐|用餐|饭费", item_name)
                    )
                ):
                    paths.add(f"/budget_estimate/breakdown/{index}/amount_cny")
        if paths:
            paths.add("/budget_estimate/total_cny")
        self.repair_paths[candidate_id] = paths
        return paths

    def _normalize_verified_rail_repairs(
        self, candidate_id: str, payload: dict[str, Any]
    ) -> None:
        original = self.payloads[candidate_id]
        days = payload.get("days")
        original_days = original.get("days")
        if not isinstance(days, list) or not isinstance(original_days, list):
            return

        entries: list[tuple[int, str, dict[str, Any], Any]] = []
        indexed_path_counts: dict[str, int] = {}
        for error in self.repair_errors.get(candidate_id, []):
            if error.get("code") != "rail_evidence_mismatch":
                continue
            path = error.get("path")
            parts = path.split("/") if isinstance(path, str) else []
            if len(parts) not in {4, 5} or parts[:1] != [""]:
                continue
            if parts[1] != "days" or not parts[2].isdecimal() or parts[3] != "items":
                continue
            day_index = int(parts[2])
            if day_index >= min(len(days), len(original_days)):
                continue
            if not isinstance(days[day_index], dict) or not isinstance(
                original_days[day_index], dict
            ):
                continue
            if len(parts) == 5 and parts[4].isdecimal():
                indexed_path_counts[path] = indexed_path_counts.get(path, 0) + 1
            candidate = _complete_verified_rail_candidate(
                error.get("verified_candidate")
            )
            if (
                candidate is None
                or days[day_index].get("date") != candidate["date"]
                or original_days[day_index].get("date") != candidate["date"]
            ):
                continue
            if len(parts) == 5 and not parts[4].isdecimal():
                continue
            entries.append((day_index, path, candidate, error.get("verified_item_endpoint")))

        evidence_counts: dict[str, int] = {}
        for _, path, candidate, _ in entries:
            evidence_id = candidate["evidence_id"]
            evidence_counts[evidence_id] = evidence_counts.get(evidence_id, 0) + 1

        proposals: list[tuple[int, int, dict[str, Any]]] = []
        for day_index, path, candidate, endpoint_identity in entries:
            if evidence_counts[candidate["evidence_id"]] != 1:
                continue
            if path.count("/") == 4 and indexed_path_counts.get(path) != 1:
                continue
            current_items = days[day_index].get("items")
            original_items = original_days[day_index].get("items")
            if not isinstance(current_items, list) or not isinstance(original_items, list):
                continue
            route = (
                _rail_station_key(candidate["from_station"]),
                _rail_station_key(candidate["to_station"]),
            )
            requested_index = (
                int(path.rsplit("/", 1)[-1])
                if path.rsplit("/", 1)[-1].isdecimal()
                else None
            )
            candidate_indexes = range(min(len(current_items), len(original_items)))
            matching_indexes = []
            for item_index in candidate_indexes:
                if item_index >= min(len(current_items), len(original_items)):
                    continue
                current_item = current_items[item_index]
                original_item = original_items[item_index]
                if (
                    not _is_rail_tool_item(current_item)
                    or not _is_rail_tool_item(original_item)
                ):
                    continue
                full_route_matches = (
                    _rail_item_route(current_item) == route
                    and _rail_item_route(original_item) == route
                )
                endpoint_matches = (
                    requested_index is not None
                    and isinstance(endpoint_identity, list)
                    and tuple(endpoint_identity) == _rail_item_endpoint(original_item)
                    and _rail_endpoint_agrees(original_item, candidate)
                    and (
                        _rail_item_route(current_item) == route
                        or (
                            _rail_item_endpoint(current_item) == _rail_item_endpoint(original_item)
                            and _rail_endpoint_agrees(current_item, candidate)
                        )
                    )
                )
                if full_route_matches or endpoint_matches:
                    matching_indexes.append(item_index)
            if (
                len(matching_indexes) != 1
                or (
                    requested_index is not None
                    and matching_indexes[0] != requested_index
                )
            ):
                continue
            proposals.append((day_index, matching_indexes[0], candidate))

        target_counts: dict[tuple[int, int], int] = {}
        for day_index, item_index, _ in proposals:
            target = (day_index, item_index)
            target_counts[target] = target_counts.get(target, 0) + 1
        for day_index, item_index, candidate in proposals:
            if target_counts[(day_index, item_index)] != 1:
                continue
            item = days[day_index]["items"][item_index]
            _normalize_rail_repair_item(item, candidate)

    def _normalize_selected_rail_repairs(
        self, candidate_id: str, payload: dict[str, Any], changed_paths: set[str],
    ) -> None:
        """Project an explicitly selected, otherwise matching ticket atomically."""
        for error in self.repair_errors.get(candidate_id, []):
            path = error.get("path")
            if (
                error.get("code") != "rail_evidence_mismatch"
                or not isinstance(path, str)
                or path not in changed_paths
                or re.fullmatch(r"/transport/\d+", path) is None
            ):
                continue
            index = int(path.rsplit("/", 1)[1])
            legs = payload.get("transport")
            if not isinstance(legs, list) or index >= len(legs):
                continue
            leg = legs[index]
            if not isinstance(leg, dict) or leg.get("alternatives"):
                continue
            source = leg.get("source") or {}
            steps = leg.get("route_steps")
            if (
                not isinstance(source, dict)
                or source.get("kind") != "tool" or source.get("tool") != _RAIL_TOOL
                or not isinstance(steps, list) or len(steps) != 1
                or not isinstance(steps[0], dict)
            ):
                continue
            step = steps[0]
            original_legs = self.payloads[candidate_id].get("transport")
            # Appended legs have no original identity to preserve. Leave them
            # unchanged for the normal evidence validator instead of projecting.
            if not isinstance(original_legs, list) or index >= len(original_legs):
                continue
            original = original_legs[index]
            if not isinstance(original, dict):
                continue
            claim = " ".join(str(value or "") for value in (
                leg.get("summary"), step.get("route_name"), step.get("instruction"),
            ))
            codes = set(re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim))
            seats = {seat for seat in _RAIL_SEATS if seat in claim}
            matches = []
            for option in error.get("available_candidates") or []:
                candidate = _complete_verified_rail_candidate(option)
                suggestion = option.get("suggested_change") if isinstance(option, dict) else None
                if candidate is None or not isinstance(suggestion, dict) or suggestion.get("path") != path:
                    continue
                replacement = suggestion.get("value")
                if not isinstance(replacement, dict):
                    continue
                window = f"{candidate['departure_time']}-{candidate['arrival_time']}"
                step_source = step.get("source") or {}
                if (
                    codes != {candidate["train_code"]} or seats != {candidate["seat"]}
                    or candidate["date"] not in str(leg.get("summary") or "")
                    or leg.get("departure_window") != window or step.get("time_window") != window
                    or not isinstance(step_source, dict)
                    or step_source.get("kind") != "tool" or step_source.get("tool") != _RAIL_TOOL
                    or any(
                        _rail_station_key(fact.get(key)) != _rail_station_key(candidate[station])
                        for fact in (original, leg, step)
                        for key, station in (("from_name", "from_station"), ("to_name", "to_station"))
                    )
                    or any(
                        fact_source.get("evidence_id") not in (None, candidate["evidence_id"])
                        for fact_source in (source, step_source)
                    )
                    or step.get("fare_cny") != candidate["fare_cny_per_person"]
                    or isinstance(step.get("fare_cny"), bool)
                    or leg.get("fare_cny") not in (None, candidate["fare_cny_per_person"])
                    or isinstance(leg.get("fare_cny"), bool)
                    or leg.get("day_index") not in (None, replacement.get("day_index"))
                    or isinstance(leg.get("day_index"), bool)
                ):
                    continue
                # Only repair missing metadata and a rounded duration. Explicit
                # conflicting fares, stations, times and identities remain errors.
                if any(
                    type(fact.get("duration_min")) is not int
                    or abs(fact["duration_min"] - candidate["duration_min"]) > 1
                    for fact in (leg, step)
                ):
                    continue
                matches.append(replacement)
            if len(matches) == 1:
                legs[index] = deepcopy(matches[0])

    def repair_task(self, candidate_id: str) -> dict[str, Any]:
        draft = self.payloads[candidate_id]
        fields = {}
        context = {}
        allowed_paths = self.repair_paths.get(candidate_id, set())
        task_paths = {
            path
            for path in allowed_paths
            if not any(
                path != parent and path.startswith(parent + "/")
                for parent in allowed_paths
            )
        }
        errors = self.repair_errors.get(candidate_id, [])
        walking_only = (
            bool(errors) and all(error.get("code") == "constraint_exceeded" for error in errors)
            and bool(task_paths) and all(re.match(r"^/days/\d+/items(?:/|$)", path) for path in task_paths)
        )
        affected_days: set[int] = set()
        for path in task_paths:
            node: Any = draft
            try:
                for part in path.lstrip("/").split("/"):
                    part = part.replace("~1", "/").replace("~0", "~")
                    node = node[int(part)] if isinstance(node, list) else node[part]
            except (KeyError, IndexError, ValueError, TypeError):
                node = None
            fields[path] = deepcopy(node)
            parts = path.lstrip("/").split("/")
            if len(parts) >= 2 and parts[0] == "days" and parts[1].isdecimal():
                affected_days.add(int(parts[1]))
        days = draft.get("days") if isinstance(draft.get("days"), list) else []
        if affected_days or any(path == "/transport" or path.startswith("/transport/") for path in allowed_paths):
            transport = draft.get("transport") if isinstance(draft.get("transport"), list) else []
            for index, leg in enumerate(transport):
                if not isinstance(leg, dict):
                    context[f"/transport/{index}"] = deepcopy(leg)
                    continue
                day_index = leg.get("day_index")
                route_context = {
                    key: deepcopy(leg.get(key))
                    for key in (
                        "from_name", "to_name", "mode", "status", "day_index", "departure_window",
                        "duration_min", "fare_cny", "summary", "source",
                    )
                }
                source = leg.get("source")
                if not (walking_only and isinstance(source, dict) and source.get("tool") == "data__amap_route"):
                    route_context.update(route_steps=deepcopy(leg.get("route_steps")),
                                         alternatives=deepcopy(leg.get("alternatives")))
                route_context["date"] = (
                    days[day_index].get("date")
                    if type(day_index) is int and 0 <= day_index < len(days) and isinstance(days[day_index], dict)
                    else None
                )
                context[f"/transport/{index}"] = route_context
            for index, day in enumerate(days):
                if not isinstance(day, dict):
                    context[f"/days/{index}"] = deepcopy(day)
                    continue
                items = day.get("items")
                context[f"/days/{index}"] = {
                    "date": day.get("date"),
                    "items": [
                        {key: deepcopy(item.get(key)) for key in ("title", "kind", "time_slot")}
                        if isinstance(item, dict) else deepcopy(item)
                        for item in items
                    ] if isinstance(items, list) else deepcopy(items),
                }
        for index in sorted(affected_days):
            items_path = f"/days/{index}/items"
            if index < len(days) and isinstance(days[index], dict) and (not walking_only or items_path not in fields):
                context[items_path] = deepcopy(days[index].get("items") or [])
        if any(path.startswith("/budget_estimate/") for path in task_paths):
            context["/budget_estimate"] = deepcopy(draft.get("budget_estimate"))
        return {"candidate_id": candidate_id, "allowed_paths": sorted(task_paths), "fields": fields,
                "context": context,
                "request_summary": deepcopy(draft.get("request_summary")),
                "unconfirmed": deepcopy(draft.get("unconfirmed"))}

    def save(self, call_id: str, payload: dict[str, Any]) -> str:
        candidate_id = uuid4().hex[:16]
        self.payloads[candidate_id] = deepcopy(payload)
        self.calls[call_id] = candidate_id
        return candidate_id

    def resolve(
        self, args: dict[str, Any] | None, query: str | None = None,
        messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        try:
            return self._resolve(args, query=query, messages=messages)
        except RevisionError as error:
            original_error = error

        remaining = list(args.get("changes") or [])
        rejected: list[dict[str, Any]] = []
        error = original_error
        while len(remaining) > 1:
            paths = {finding.get("path") for finding in error.field_errors
                     if isinstance(finding.get("path"), str)}
            kept = [change for change in remaining if isinstance(change, dict)
                    and isinstance(change.get("path"), str) and not any(
                        change["path"] == path or change["path"].startswith(path + "/")
                        or path.startswith(change["path"] + "/") for path in paths)]
            if not kept or len(kept) == len(remaining):
                break
            rejected.extend(error.field_errors)
            remaining = kept
            try:
                retained = self._resolve({**args, "changes": remaining}, query=query, messages=messages)
                from agent.schemas import Itinerary

                Itinerary.model_validate(retained)
            except RevisionError as next_error:
                error = next_error
                continue
            except ValueError:
                break
            raise RevisionError(
                "已保留独立有效修改；以下字段未应用：" + "、".join(str(e.get("path")) for e in rejected),
                rejected, retained_payload=retained, applied_paths=[change["path"] for change in remaining],
            )
        raise original_error

    def _resolve(
        self, args: dict[str, Any] | None, query: str | None = None,
        messages: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if (
            not isinstance(args, dict)
            or not isinstance(args.get("candidate_id"), str)
            or args["candidate_id"] not in self.payloads
        ):
            raise ValueError("本次运行中没有该 candidate_id，请提交完整行程。")
        changes = args.get("changes")
        if not isinstance(changes, list) or len(changes) > 20:
            raise ValueError("changes 必须为最多 20 个字段的数组。")
        if not changes:
            raise ValueError("修订无进展：changes 为空；请实际修复校验指出的问题，或保留明确待核验说明。")
        candidate_id = args["candidate_id"]
        changes = _project_parent_repair_changes(
            _normalize_revision_changes(changes), self.repair_paths.get(candidate_id)
        )
        if not changes:
            raise ValueError("修订无进展：父级值中没有提供任何允许修改的字段。")
        original_payload = self.payloads[candidate_id]
        proposed_values: dict[str, list[Any]] = {}
        for change in changes:
            if (
                isinstance(change, dict)
                and isinstance(change.get("path"), str)
                and "value" in change
            ):
                proposed_values.setdefault(change["path"], []).append(
                    change["value"]
                )
        conflicting_paths = {
            path
            for path, values in proposed_values.items()
            if any(value != values[0] for value in values[1:])
        }
        fallback_paths = {
            path
            for path in conflicting_paths
            if _can_fallback_split_conflicting_title(
                original_payload,
                path,
                self.repair_errors.get(candidate_id, []),
            )
        }
        if fallback_paths != conflicting_paths:
            fallback_paths.clear()

        payload = deepcopy(original_payload)
        changed_paths: set[str] = set()
        replaced_day_item_paths: set[str] = set()
        changed_values: dict[str, Any] = {}
        for change in changes:
            if (
                not isinstance(change, dict)
                or not isinstance(change.get("path"), str)
                or "value" not in change
            ):
                raise ValueError("每项 changes 必须包含 path 和 value。")
            path = change["path"]
            if path in fallback_paths:
                continue
            if path in changed_paths:
                if change["value"] == changed_values[path]:
                    continue
                if path.startswith("/transport/"):
                    raise ValueError(
                        f"changes 不得用不同值重复写入路径 {path}。每个 JSON Pointer 只能有一个最终条目；"
                        "同一交通对象如需修改多个字段，若根路径已开放则合并为一个完整对象 value，"
                        "否则使用各自不同且已开放的子路径。不同交通对象按 fields/context 中各自的零起始索引对应。"
                    )
                raise ValueError(f"changes 不得用不同值重复写入路径 {path}。")
            changed_paths.add(path)
            changed_values[path] = deepcopy(change["value"])
            allowed = self.repair_paths.get(candidate_id)
            if allowed is not None and not any(path == root or path.startswith(root + "/") for root in allowed):
                raise RevisionError(f"{path}未开放修订；只能修改校验指出的字段和关联活动。", [{
                    "code": "revision_invalid", "path": path, "message": "该路径未开放；请保留原值，仅调整allowed_paths内字段。",
                    "allowed_paths": sorted(allowed),
                }])
            replacement_value = deepcopy(change["value"])
            if (
                path == "/unconfirmed"
                and allowed is not None
                and path in allowed
                and isinstance(replacement_value, list)
                and all(isinstance(item, str) for item in replacement_value)
            ):
                existing_notes = payload.get("unconfirmed") or []
                replacement_value = list(dict.fromkeys([
                    *(item for item in existing_notes if isinstance(item, str)),
                    *replacement_value,
                ]))
            if not path.startswith("/") or path == "/":
                raise ValueError("path 必须为指向行程字段的 JSON Pointer。")
            parts = [
                part.replace("~1", "/").replace("~0", "~")
                for part in path[1:].split("/")
            ]
            if parts[0] not in {
                "answer",
                "request_summary",
                "transport",
                "days",
                "budget_estimate",
                "unconfirmed",
                "follow_up_questions",
            }:
                raise ValueError("path 不属于行程字段。")
            node: Any = payload
            try:
                for part in parts[:-1]:
                    node = (
                        node[int(part)]
                        if isinstance(node, list) and part.isdecimal()
                        else node[part]
                    )
                key = parts[-1]
                if isinstance(node, list) and key.isdecimal():
                    index = int(key)
                    if index >= len(node):
                        raise IndexError(index)
                    node[index] = replacement_value
                elif isinstance(node, dict):
                    node[key] = replacement_value
                else:
                    raise ValueError("path 的父节点不是对象或数组。")
            except (KeyError, IndexError, TypeError, ValueError):
                # 顶层数组"正好追加到末尾"且给了完整对象时，视为新增一项。
                # 典型：行程只有 1 条交通，模型改 /transport/1（它以为有返程），
                # 直接失败会让整轮修订作废，模型下一轮重试同一个错误直到耗尽。
                parent = parts[0]
                if (
                    len(parts) == 2
                    and parts[1].isdecimal()
                    and parent in {"transport", "days"}
                    and isinstance(payload.get(parent), list)
                    and isinstance(replacement_value, dict)
                    and int(parts[1]) == len(payload[parent])
                ):
                    payload[parent].append(replacement_value)
                else:
                    raise ValueError(f"path 不存在或无法替换：{path}") from None
            if (
                re.fullmatch(r"/days/\d+/items", path)
                and isinstance(replacement_value, list)
            ):
                replaced_day_item_paths.add(path)
        self._normalize_verified_rail_repairs(candidate_id, payload)
        self._normalize_selected_rail_repairs(candidate_id, payload, changed_paths)
        fallback_counts: dict[int, int] = {}
        for path in fallback_paths:
            match = re.fullmatch(r"/days/(\d+)/items/(\d+)/title", path)
            if match:
                day_index = int(match.group(1))
                fallback_counts[day_index] = fallback_counts.get(day_index, 0) + 1
        original_counts = {
            day_index: len((original_payload.get("days") or [])[day_index].get("items") or [])
            for day_index in fallback_counts
        }
        _split_unverified_composite_activity_repairs(
            original_payload,
            payload,
            self.repair_errors.get(candidate_id, []),
            request_text=query,
        )
        _restore_requested_day_items(
            original_payload,
            payload,
            query,
            replaced_day_item_paths,
        )
        _restore_day_breaks(original_payload, payload, replaced_day_item_paths, query or "")
        payload = normalize_requested_ambiguous_entrance(payload, request_text=query)
        _insert_requested_place_placeholder(
            payload,
            self.repair_errors.get(candidate_id, []),
        )
        payload = normalize_self_arranged_payload(payload)
        _apply_station_transfer_repairs(
            payload,
            self.repair_errors.get(candidate_id, []),
        )
        _apply_window_extension(
            payload,
            self.repair_errors.get(candidate_id, []),
        )
        _apply_time_shift_repairs(
            payload,
            self.repair_errors.get(candidate_id, []),
            original=original_payload,
        )
        for day_index, count in fallback_counts.items():
            actual_count = len((payload.get("days") or [])[day_index].get("items") or [])
            if actual_count - original_counts[day_index] < count:
                raise ValueError("冲突的地点修订未能通过安全拆分处理；请为每个地点提交独立、唯一的修改。")
        # 修订路径同样要归一日期、压缩超长日程：模型常把「第1天」和真实日期写在一起，
        # 也常在没有任何建议可用时把一天排到 800 分钟以上，不在这里修就会一直被判。
        from agent.itinerary.validation import (
            normalize_day_date_labels,
            shorten_day_overages_flexibly,
        )

        payload = normalize_day_date_labels(payload)
        payload = shorten_day_overages_flexibly(payload)
        if self.repair_paths.get(candidate_id) is not None:
            from pydantic import ValidationError

            from agent.itinerary.locks import (
                invalid_fact_paths_from_errors,
                preservation_errors,
            )
            from agent.schemas import Itinerary, TransportItem

            try:
                before = Itinerary.model_validate({"answer": "", **original_payload}).model_dump(mode="json")
                after = Itinerary.model_validate({"answer": "", **payload}).model_dump(mode="json")
                normalized_rail = deepcopy(original_payload)
                self._normalize_verified_rail_repairs(candidate_id, normalized_rail)
                normalized_rail = Itinerary.model_validate({"answer": "", **normalized_rail}).model_dump(mode="json")
            except ValidationError:
                pass  # The submission validator owns schema feedback and candidate rollback.
            else:
                for day_index, day in enumerate(before["days"]):
                    for item_index, item in enumerate(day["items"]):
                        source = item["source"]
                        if (source.get("tool") == _RAIL_TOOL and not source.get("evidence_id")
                                and not has_explicit_lock(str(item.get("tips") or ""))):
                            day["items"][item_index] = deepcopy(normalized_rail["days"][day_index]["items"][item_index])
                        item = day["items"][item_index]
                        if (item["source"].get("kind") == "tool" and not item["source"].get("evidence_id")
                                and not item.get("fixed_time")
                                and not has_explicit_lock(str(item.get("tips") or ""))):
                            item["source"]["kind"] = "inference"
                if not any(error.get("code") == "missing_requested_rest"
                           for error in self.repair_errors.get(candidate_id, [])):
                    # Authorized budget/schema repairs may change these fields; locks remain exact.
                    before["request_summary"] = deepcopy(after["request_summary"])
                    before["budget_estimate"] = deepcopy(after["budget_estimate"])
                for error in self.repair_errors.get(candidate_id, []):
                    path = error.get("path")
                    alternative = re.fullmatch(r"/transport/(\d+)/alternatives/(\d+)", str(path))
                    if error.get("code") == "rail_alternative_unverified" and alternative:
                        leg_index, step_index = map(int, alternative.groups())
                        if leg_index < min(len(before["transport"]), len(after["transport"])):
                            old_steps, new_steps = (value["transport"][leg_index]["alternatives"] for value in (before, after))
                            if step_index < min(len(old_steps), len(new_steps)):
                                old_step = old_steps[step_index]
                                if (old_step["source"]["kind"] != "tool" and not old_step["source"].get("evidence_id")
                                        and not has_explicit_lock(old_step["instruction"])):
                                    old_steps[step_index] = deepcopy(new_steps[step_index])
                    if (error.get("code") != "rail_evidence_mismatch" or path not in changed_paths
                            or re.fullmatch(r"/transport/\d+", str(path)) is None):
                        continue
                    index = int(path.rsplit("/", 1)[1])
                    if index > len(before["transport"]) or index >= len(after["transport"]):
                        continue
                    old_leg = before["transport"][index] if index < len(before["transport"]) else None
                    new_leg = after["transport"][index]
                    if old_leg is not None and (old_leg["source"].get("evidence_id")
                            or any(step["source"].get("evidence_id") for step in [*old_leg["route_steps"], *old_leg["alternatives"]])
                            or has_explicit_lock(old_leg["summary"])):
                        continue
                    for option in error.get("available_candidates", []):
                        suggestion = option.get("suggested_change") or {}
                        if suggestion.get("path") != path:
                            continue
                        try:
                            suggested_leg = TransportItem.model_validate(suggestion.get("value")).model_dump(mode="json")
                        except ValidationError:
                            continue
                        compared_leg = deepcopy(new_leg)
                        selected = _complete_verified_rail_candidate(option)
                        if selected is not None:
                            day_index = new_leg.get("day_index")
                            if (suggested_leg.get("day_index") is None and type(day_index) is int
                                    and 0 <= day_index < len(after["days"])
                                    and after["days"][day_index]["date"] == selected["date"]):
                                compared_leg["day_index"] = None
                            # Confidence is a model rating; ticket identity and facts remain exact.
                            for rows, suggested_rows in (([compared_leg], [suggested_leg]),
                                    (compared_leg["route_steps"], suggested_leg["route_steps"]),
                                    (compared_leg["alternatives"], suggested_leg["alternatives"])):
                                for row, suggested_row in zip(rows, suggested_rows):
                                    row["source"]["confidence"] = suggested_row["source"]["confidence"]
                        if (compared_leg == suggested_leg and new_leg["source"].get("evidence_id")
                                and new_leg["source"].get("tool") == _RAIL_TOOL):
                            # An evidence error may replace an unsupported claim with its exact verified candidate.
                            if old_leg is None:
                                before["transport"].append(deepcopy(new_leg))
                            else:
                                before["transport"][index] = deepcopy(new_leg)
                            break
                from agent.itinerary.locks import restore_preserved_metadata

                invalid_paths = invalid_fact_paths_from_errors(self.repair_errors.get(candidate_id, []))
                restore_preserved_metadata(original_payload, payload, invalid_fact_paths=invalid_paths)
                after = Itinerary.model_validate({"answer": "", **payload}).model_dump(mode="json")
                conflicts = preservation_errors(
                    before, after, allow_route_rebuild=True, invalid_fact_paths=invalid_paths, messages=messages,
                )
                if conflicts:
                    raise RevisionError("修订必须保留锁定活动、已核验班次、日期和原有需求；冲突字段："
                                        + "、".join(error["path"] for error in conflicts), conflicts)
        from pydantic import ValidationError

        from agent.schemas import Itinerary

        revised = previous = None
        try:
            revised = Itinerary.model_validate({"answer": "", **payload})
            previous = Itinerary.model_validate({"answer": "", **original_payload})
            normalized_payload = revised.model_dump(mode="json")
            normalized_candidate = previous.model_dump(mode="json")
        except ValidationError:
            normalized_payload, normalized_candidate = deepcopy(payload), deepcopy(original_payload)
        # Compare actual fields before rendering derives durations or totals.
        normalized_payload.pop("answer", None)
        normalized_candidate.pop("answer", None)
        # Rendering supplies answer text even when the required field is absent.
        restored_answer = "answer" not in original_payload and isinstance(payload.get("answer"), str)
        if normalized_payload == normalized_candidate and not restored_answer:
            raise ValueError("修订无进展：所有字段与原候选相同；请提交能消除校验错误的修改。")
        if revised is not None and previous is not None and any(path.startswith("/days/") for path in changed_paths):
            from agent.itinerary.routes import discard_stale_generated_transfer_windows

            request_messages = messages or ([{"role": "user", "content": query}] if query else None)
            if discard_stale_generated_transfer_windows(previous, revised, request_messages):
                return revised.model_dump(mode="json")
        return payload

    def project(self, messages: list[dict]) -> list[dict]:
        projected = deepcopy(messages)
        # Retain the latest complete draft once; older copies remain in the trace.
        latest = next(reversed(self.calls), None)
        latest_is_revision = False
        for message in projected:
            for call in message.get("tool_calls") or []:
                candidate_id = self.calls.get(call.get("id"))
                if call.get("id") == latest:
                    latest_is_revision = (
                        call["function"]["name"] == "local__revise_answer"
                    )
                if candidate_id and call.get("id") != latest:
                    call["function"]["arguments"] = json.dumps(
                        {"candidate_id": candidate_id, "stored": True}
                    )
        if latest_is_revision:
            projected.append(
                {
                    "role": "user", "name": "internal_feedback",
                    "content": "当前待修正草稿（仅作本次字段修改依据，仍须完整校验）：\n"
                    + json.dumps(self.payloads[self.calls[latest]], ensure_ascii=False),
                }
            )
        return projected


class RepairState:
    """Track business rejection separately from successful tool execution."""

    def __init__(self, *, max_attempts: int = 2, max_repeated: int = 2) -> None:
        self.max_attempts = max_attempts
        self.max_repeated = max_repeated
        self.candidate_id: str | None = None
        self.errors: list[dict[str, Any]] = []
        self.issues: list[str] = []
        self.revision_errors: list[dict[str, Any]] = []
        self.retained_errors: list[dict[str, Any]] = []
        self.partial_revision_retained = False
        self.candidate_issues: list[str] = []
        self.attempts = 0
        self.repeated = 0
        self._fingerprint = ""
        self.business_repeated = 0
        self._business_fingerprint = ""
        self.budget_fallback: dict[str, Any] | None = None
        self._rail_repair_fingerprints: set[str] = set()

    def begin_rail_repair(self, fingerprint: str) -> bool:
        """Bound automatic rail reconciliation across the entire agent run."""
        if fingerprint in self._rail_repair_fingerprints or len(self._rail_repair_fingerprints) >= self.max_attempts:
            return False
        self._rail_repair_fingerprints.add(fingerprint)
        return True

    def rejected(self, data: dict[str, Any]) -> None:
        self.candidate_id = data.get("candidate_id") or self.candidate_id
        self.partial_revision_retained = data.get("partial_revision_retained") is True
        self.revision_errors = data.get("rejected_revision_errors") or []
        self.errors = self.revision_errors or data.get("field_errors") or []
        self.retained_errors = data.get("retained_candidate_errors") or []
        if self.revision_errors and not self.retained_errors and data.get("field_errors") != self.revision_errors:
            self.retained_errors = data.get("field_errors") or []
        if self.revision_errors:
            current_paths = {error.get("path") for error in self.errors}
            self.errors = [*self.errors, *(error for error in self.retained_errors if error.get("path") not in current_paths)]
        self.issues = data.get("issues") or []
        if self.partial_revision_retained:
            self.candidate_issues = [issue for issue in self.issues if not issue.startswith("revision_invalid:")]
        if not (data.get("revision_rolled_back") or data.get("regeneration_rolled_back")) and not self.revision_errors:
            self.candidate_issues = list(self.issues)
        errors = [{key: error.get(key) for key in ("code", "path", "message", "actual", "expected")}
                  for error in [*self.errors, *self.revision_errors]]
        fingerprint = json.dumps(sorted(errors, key=lambda error: json.dumps(error, sort_keys=True, ensure_ascii=False)) or sorted(self.issues), sort_keys=True, ensure_ascii=False)
        self.repeated = self.repeated + 1 if fingerprint == self._fingerprint else 1
        self._fingerprint = fingerprint
        remaining = self.retained_errors if self.revision_errors else data.get("field_errors") or []
        if remaining:
            facts = [{key: error.get(key) for key in (
                "code", "path", "actual", "expected", "deficit_min", "required_min", "available_min",
            )} for error in remaining]
            business = json.dumps(sorted(facts, key=lambda row: json.dumps(row, sort_keys=True)), sort_keys=True)
        else:
            business = json.dumps(sorted(self.candidate_issues or self.issues), ensure_ascii=False)
        self.business_repeated = self.business_repeated + 1 if business == self._business_fingerprint else 1
        self._business_fingerprint = business

    def should_stop(self) -> bool:
        return self.repeated >= self.max_repeated or self.attempts >= self.max_attempts

    def repeated_manual_transfer_conflict_paths(self) -> set[str]:
        if self.attempts < 3 or self.business_repeated < 3:
            return set()
        errors = self.retained_errors or self.errors
        if not errors or any(
            error.get("code") != "self_arranged_window_conflict"
            or not re.fullmatch(r"/transport/\d+/departure_window", str(error.get("path") or ""))
            for error in errors
        ):
            return set()
        return {error["path"] for error in errors}

    def explanation(self, stop_code: str | None = None) -> str:
        details = "；".join(self.issues[:5]) or "模型没有按照字段修正要求返回有效修改"
        if stop_code == "REPAIR_TIMEOUT":
            return "局部修订超时，草稿已保存，尚无通过校验的可执行最终行程。未解决内容：" + details + "。可直接重试原需求，无需重新补充已经明确的信息。"
        if stop_code == "REPAIR_NO_PROGRESS":
            return "行程尚未通过校验，局部修订没有取得新进展，已停止重复生成并保留草稿。未解决内容：" + details + "。系统未完成这些安排的修正，可重试原需求。"
        return "行程尚未通过校验，已停止重复生成。需要调整的内容：" + details + "。可直接重试原需求，无需重新补充已经明确的信息。"


def build_request_text(preferences: Any) -> str:
    """把 request_summary.preferences 还原成可解析的点名句式。

    preferences 里常混着"不爬山""午休""二等座往返"这类约束，直接拼接会让
    ``requested_places`` 整句失效（含否定词就返回空）。这里按与候选拆分一致的
    规则清洗：丢弃否定项、剥掉"想去/安排"类前缀，再用"想去 A 和 B"的形式拼接。
    """
    values: list[str] = []
    for value in preferences or []:
        if not isinstance(value, str):
            continue
        text = value.strip()
        if not text or re.match(r"^(?:不|别|避免|取消|放弃|跳过)", text):
            continue
        text = re.sub(
            r"^(?:必须去|一定要去|必去|最想去|想去|希望游览|希望去|想看|安排|到访)\s*",
            "",
            text,
        )
        if text:
            values.append(text)
    return "想去" + "和".join(values)


def repair_duplicate_sight_activities(payload: dict[str, Any]) -> dict[str, Any]:
    """把跨日重复的景点活动就地改成分确定性结果。

    校验器只会告诉模型"这个景点已经安排过了"，小模型不会照做，于是反复重写
    直到修订次数耗尽。这里按"首次出现的那天保留、后续重复时段改为自由活动"
    处理，并在 ``unconfirmed`` 写明原因，模型只需继续补内容。

    当天只剩这一个景点时不动它：降级为休息会触发"每天至少安排景点"的下限，
    那种情况留给校验器按原有路径报错。
    """
    from agent.itinerary.validation import is_sight_kind

    result = deepcopy(payload)
    days = result.get("days")
    if not isinstance(days, list):
        return result
    first_seen: dict[str, int] = {}
    notes: list[str] = []
    for day_index, day in enumerate(days):
        if not isinstance(day, dict):
            continue
        items = day.get("items")
        if not isinstance(items, list):
            continue
        sight_keys = {
            re.sub(r"[\W_]+", "", str(item.get("title") or "")).casefold()
            for item in items
            if isinstance(item, dict) and is_sight_kind(item.get("kind"))
        }
        # 当天所有景点都是跨日重复时不动手：整体降级会让这天没有景点，
        # 交给校验器按 daily_sight_count 的路径处理，模型仍需补一个新景点。
        if sight_keys and not (sight_keys - set(first_seen)):
            for key in sight_keys:
                first_seen.setdefault(key, day_index)
            continue
        for item in items:
            if not isinstance(item, dict) or not is_sight_kind(item.get("kind")):
                continue
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            key = re.sub(r"[\W_]+", "", title).casefold()
            previous = first_seen.setdefault(key, day_index)
            if previous == day_index or len(sight_keys - {key}) == 0:
                continue
            day_label = str(day.get("date") or f"第{day_index + 1}天")
            item.update(
                title="自由活动/休息",
                kind="rest",
                fixed_time=False,
                tips=(
                    f"原计划“{title}”已在第{previous + 1}天安排，这里保留原时段作为"
                    "休息或机动调整；如确需复访请在需求中说明。"
                ),
                geo=None,
                place_ids=[],
                source={
                    "kind": "inference",
                    "tool": None,
                    "evidence_id": None,
                    "note": "为避免跨日重复游览，保留该时段作为休息或机动安排。",
                },
            )
            notes.append(
                f"{day_label}：原计划“{title}”与第{previous + 1}天重复，"
                "已保留时段改为自由活动；如需复访请明确要求。"
            )
            sight_keys.discard(key)
    if notes:
        result["unconfirmed"] = list(
            dict.fromkeys([*(result.get("unconfirmed") or []), *notes])
        )
    return result


def normalize_requested_ambiguous_entrance(
    payload: dict[str, Any], *, request_text: str | None = "",
) -> dict[str, Any]:
    """Reserve the requested sight when a generated entrance remains a choice."""
    from agent.itinerary.validation import is_sight_kind, time_range
    from agent.planning.requests import requested_places

    result = deepcopy(payload)
    request_text = request_text or ""
    wanted = requested_places(request_text)
    if not wanted:
        return result
    for day in result.get("days") or []:
        if not isinstance(day, dict):
            continue
        for item in day.get("items") or []:
            if not isinstance(item, dict) or not is_sight_kind(str(item.get("kind") or "")):
                continue
            source = item.get("source") if isinstance(item.get("source"), dict) else {}
            interval = time_range(str(item.get("time_slot") or ""))
            if (
                source.get("kind") not in {"inference", "knowledge"}
                or source.get("evidence_id") or item.get("geo") is not None
                or item.get("place_ids") or item.get("fixed_time") is True
                or interval is None or interval[1] - interval[0] < 30
            ):
                continue
            title = str(item.get("title") or "").strip()
            for place in wanted:
                match = re.fullmatch(
                    re.escape(place) + r"(?:风景名胜区|风景区|景区)?(?:入口|入园口|出入口|正门)"
                    r"[（(]([^()（）]+)[）)]",
                    title,
                )
                if match is None:
                    continue
                alternatives = [part.strip() for part in re.split(r"[/／]|或", match[1]) if part.strip()]
                if len(alternatives) < 2 or any(len(part) < 2 or part in request_text for part in alternatives):
                    continue
                item.update(
                    title=place, geo=None, place_ids=[],
                    tips="保留用户指定的游览地点；具体入口和接驳仍待核验。",
                    source={"kind": "inference", "tool": None, "evidence_id": None,
                            "note": "原活动包含未选定的入口备选，保留景区游览占位。"},
                )
                note = f"“{place}”的入口尚未选定；游览地点和接驳需要重新核验。"
                unconfirmed = result.setdefault("unconfirmed", [])
                if isinstance(unconfirmed, list) and note not in unconfirmed:
                    unconfirmed.append(note)
                break
    return result


def split_requested_multi_place_activities(
    payload: dict[str, Any], *, request_text: str = ""
) -> dict[str, Any]:
    """把未核验的多地点游览标题，按原窗口确定性拆成每地点一条。

    这类标题会被判 ``ambiguous_activity_place``：模型需要自己拆，但小模型常常
    反复重写同一个标题直到耗尽修订次数。拆分手头有确定解（原窗口均分、清空旧
    坐标与证据），放在提交入口执行，模型只需按单地点活动补内容。

    只在全部条件成立时拆分，其余情况原样返回，交给校验器报错：
    标题解析出 ≥2 个可定位地点、活动未核验（inference/knowledge、无 geo 与
    place_ids、非固定时间）、窗口足够均分。

    ``request_text`` 仅用于诊断，不参与判定：提交入口拿不到用户原话，
    而"用户点名"的判定留在校验器里按 query 做。
    """
    from agent.itinerary.validation import is_sight_kind, time_range
    from agent.maps.places import activity_places, unresolved_group_activity_places

    result = deepcopy(payload)
    days = result.get("days")
    if not isinstance(days, list):
        return result
    for day in days:
        if not isinstance(day, dict):
            continue
        items = day.get("items")
        if not isinstance(items, list):
            continue
        rebuilt: list[Any] = []
        # 同一天里已有同名地点时不再重复拆分：两个标题都含「西湖」会导致
        # 拆出两条「西湖」活动，变成同日重复景点。
        existing = {
            re.sub(r"[\W_]+", "", str(item.get("title") or "")).casefold()
            for item in items
            if isinstance(item, dict) and is_sight_kind(item.get("kind"))
        }
        for item in items:
            if not isinstance(item, dict):
                rebuilt.append(item)
                continue
            kind = str(item.get("kind") or "activity")
            title = str(item.get("title") or "")
            names = [
                name
                for name in dict.fromkeys(
                    name for name in activity_places(title, kind) if name
                )
                if re.sub(r"[\W_]+", "", name).casefold() not in existing
            ]
            if (
                not is_sight_kind(kind)
                or not title.strip()
                or len(names) < 2
                or unresolved_group_activity_places(title, kind)
            ):
                rebuilt.append(item)
                continue
            source = item.get("source") if isinstance(item.get("source"), dict) else {}
            if (
                source.get("kind") not in {"inference", "knowledge"}
                or item.get("geo") is not None
                or item.get("place_ids")
                or item.get("fixed_time") is True
            ):
                rebuilt.append(item)
                continue
            window = time_range(str(item.get("time_slot") or ""))
            if window is None or window[1] - window[0] < 20 * len(names):
                rebuilt.append(item)
                continue
            start, end = window
            share = (end - start) // len(names)
            cursor = start
            for index, name in enumerate(names):
                stop = end if index == len(names) - 1 else cursor + share
                clone = deepcopy(item)
                clone.update(
                    title=name,
                    time_slot=(
                        f"{cursor // 60:02d}:{cursor % 60:02d}-"
                        f"{stop // 60:02d}:{stop % 60:02d}"
                    ),
                    duration_min=stop - cursor,
                    geo=None,
                    place_ids=[],
                    source={
                        **source,
                        "kind": source.get("kind"),
                        "tool": None,
                        "evidence_id": None,
                    },
                )
                rebuilt.append(clone)
                existing.add(re.sub(r"[\W_]+", "", name).casefold())
                cursor = stop
        day["items"] = rebuilt
    return result
