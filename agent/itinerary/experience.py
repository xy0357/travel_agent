"""Soft itinerary experience checks; never shorten sourced transport or locked visits."""

from __future__ import annotations

import math
import re
from collections import Counter
from copy import deepcopy

from agent.itinerary.locks import is_time_locked
from agent.itinerary.validation import is_sight_kind, time_range
from agent.maps.places import (
    activity_meal_kind,
    activity_places,
    normalize_place,
    place_name_matches,
)
from agent.planning.requests import daily_sight_count_bounds, requested_places


def is_sight_activity(item: dict) -> bool:
    return bool(is_sight_kind(item.get("kind")) and activity_places(str(item.get("title") or ""), str(item.get("kind") or "activity")))


def sight_key(item: dict) -> tuple[str, ...]:
    ids = sorted(set(item.get("place_ids") or []))
    return ("ids", *ids) if ids else ("names", *sorted(normalize_place(p) for p in activity_places(str(item.get("title") or ""), str(item.get("kind") or "activity"))))


def sight_keys(item: dict) -> frozenset[tuple[str, str]]:
    """Return individual POI identities without merging parents, entrances or branches."""
    ids = {value for value in item.get("place_ids") or [] if isinstance(value, str) and value.strip()}
    names = {name for place in activity_places(
        str(item.get("title") or ""), str(item.get("kind") or "activity"),
    ) if (name := normalize_place(place))}
    if ids and len(ids) >= len(names):
        return frozenset(("id", value) for value in ids)
    # A partial ID list does not establish which named combination members were bound.
    return frozenset(("name", name) for name in names)


def sight_visit_keys(items: list[dict]) -> list[frozenset[tuple[str, str]]]:
    """Resolve unlocated names only when a single identified POI establishes the link."""
    visits = [sight_keys(item) if is_sight_activity(item) else frozenset() for item in items]
    names_to_ids: dict[str, set[tuple[str, str]]] = {}
    for item, keys in zip(items, visits, strict=True):
        if len(keys) != 1 or next(iter(keys))[0] != "id":
            continue
        names = activity_places(str(item.get("title") or ""), str(item.get("kind") or "activity"))
        if len(names) == 1:
            names_to_ids.setdefault(normalize_place(names[0]), set()).update(keys)
    return [frozenset(next(iter(names_to_ids[value]))
                      if kind == "name" and len(names_to_ids.get(value, set())) == 1 else (kind, value)
                      for kind, value in keys) for keys in visits]


def sight_count(items: list[dict]) -> int:
    return len(set().union(*sight_visit_keys(items)))


def movable(item: dict) -> bool:
    from agent.itinerary.schedule import TIME_ADJUSTABLE_ACTIVITY_TOOLS

    source = item.get("source") or {}
    return not is_time_locked(item) and (
        source.get("kind") != "tool" or source.get("tool") in TIME_ADJUSTABLE_ACTIVITY_TOOLS
    )


def apply_safe_break_repairs(payload: dict, *, query: str, messages: list[dict]) -> dict:
    """Adopt meal/rest and empty-day proposals only if full validation improves safely."""
    from agent.itinerary.locks import preservation_errors
    from agent.itinerary.review import _apply_program_proposal
    from agent.itinerary.validation import check_itinerary

    def errors(candidate: dict) -> list[dict]:
        return check_itinerary(candidate, query=query, messages=messages,
                               require_answer_structure=False, require_experience=True).get("field_errors", [])

    def keys(findings: list[dict], candidate: dict) -> Counter:
        result = Counter()
        for finding in findings:
            path = str(finding.get("path") or "")
            match = re.match(r"/days/(\d+)/items/(\d+)(.*)", path)
            if match:
                try:
                    day = candidate["days"][int(match[1])]
                    item = day["items"][int(match[2])]
                except (KeyError, IndexError, TypeError):
                    pass
                else:
                    path = f"{day.get('date')}:{item.get('title')}:{match[3]}"
            result[(finding.get("code"), path)] += 1
        return result

    current = deepcopy(payload)
    for _ in range(3 * len(current.get("days") or [])):
        before = errors(current)
        accepted = False
        for finding in before:
            if finding.get("code") not in {"missing_meal", "empty_day"}:
                continue
            match = re.fullmatch(r"/days/(\d+)/items", str(finding.get("path") or ""))
            if not match:
                continue
            proposals = experience_proposals(current, query, {**finding, "day_index": int(match[1])})
            for proposal in proposals:
                trial = _apply_program_proposal(current, proposal["changes"])
                schedule_only = proposal.get("proposal_id") == "extend-existing-lunch"
                if schedule_only:
                    trial = _refresh_lunch_transfers(trial, messages, query)
                if preservation_errors(current, trial, allow_route_rebuild=not schedule_only):
                    continue
                after = errors(trial)
                before_codes = {str(error.get("code")) for error in before}
                after_codes = {str(error.get("code")) for error in after}
                removed_empty_day = (
                    finding.get("code") == "empty_day"
                    and "empty_day" in before_codes
                    and "empty_day" not in after_codes
                )
                newly_introduced_codes = after_codes - before_codes
                safe_followup_codes = {"daily_sight_count", "under_recommendation", "idle_gap", "extended_rest"}
                acceptable_partial_progress = removed_empty_day and newly_introduced_codes <= safe_followup_codes
                if (
                    (len(after) < len(before) or acceptable_partial_progress)
                    and not keys(after, trial) - keys(before, current)
                    or acceptable_partial_progress
                ):
                    current, accepted = trial, True
                    break
            if accepted:
                break
        if not accepted:
            break
    return current


def _venue(item: dict) -> bool:
    title = str(item.get("title") or "")
    return bool(is_sight_activity(item) and re.search(r"馆|园|寺|陵|景区", title)
                and not re.search(r"外观|门外|远眺|路过|途经|车站|火车站|高铁站", title))


def _rest_requested(text: str) -> bool:
    return bool(re.search(r"午休|午间休息|长时间休息|长辈|老人|幼儿|慢慢吃|下午茶|"
                          r"(?:休息|午饭|午餐|晚餐|用餐).{0,12}[一二三四五六两\d]+(?:个)?(?:小时|分钟)", text))


def _requested_midday_rest_mention(query: str) -> re.Match[str] | None:
    mentions = list(re.finditer(r"午休|午间休息|午饭休息", query))
    if not mentions:
        return None
    mention = mentions[-1]
    negative = r"不需要|不要求|不要|不用|无需|不必|取消|不安排"
    prefix = query[max(0, mention.start() - 16):mention.start()]
    suffix = query[mention.end():]
    if (
        re.search(rf"(?:{negative})(?:再|安排|保留|单独|每天|每日|\s)*$", prefix)
        or re.match(rf"\s*(?:{negative})", suffix)
    ):
        return None
    return mention


def requested_midday_rest(query: str) -> bool:
    """Use the last explicit midday-rest clause, including direct negations."""
    return _requested_midday_rest_mention(query) is not None


def _lunch_exempt(query: str) -> bool:
    return bool(re.search(r"不安排用餐|无需用餐|不用安排餐|"
                          r"(?:不吃|不安排|无需(?:安排)?|不用(?:安排)?)(?:午餐|午饭|中饭)|"
                          r"(?:午餐|午饭|中饭)(?:不吃|不安排|无需安排|不用安排)", query))


def _brief_visit_requested(text: str) -> bool:
    return bool(re.search(r"快闪|快速打卡|只看外观|只逛.{0,3}分钟|仅逛.{0,3}分钟|只停留|"
                          r"(?:只|仅)(?:游览|参观|游玩|逛|停留).{0,4}(?:分钟|小时)", text))


def _route_minutes(itinerary: dict, previous: dict, current: dict, day_index: int) -> int | None:
    starts, ends = previous.get("place_ids") or [], current.get("place_ids") or []
    if not starts and (previous.get("source") or {}).get("tool") == "rail__get-tickets":
        arrival = re.sub(r"[（(].*$", "", str(previous.get("title") or "").split("→")[-1]).strip()
        starts = [p["id"] for p in itinerary.get("map_places", []) if p.get("name") == arrival]
    if not ends and (current.get("source") or {}).get("tool") == "rail__get-tickets":
        departure = str(current.get("title") or "").split("→")[0].strip()
        ends = [p["id"] for p in itinerary.get("map_places", []) if p.get("name") == departure]
    if len(starts) != 1 or len(ends) != 1:
        return None
    candidates = [leg.get("duration_min") for leg in itinerary.get("transport", [])
                  if leg.get("day_index") == day_index and leg.get("from_place_id") == starts[0]
                  and leg.get("to_place_id") == ends[0] and (leg.get("source") or {}).get("kind") == "tool"
                  and (leg.get("source") or {}).get("evidence_id")]
    return max(candidates) if candidates and all(isinstance(n, (int, float)) and n >= 0 for n in candidates) else None


def _transition_route(itinerary: dict, previous: dict, current: dict, day_index: int) -> tuple[int, int] | None:
    """Resolve one sourced route and its mode buffer when an item is unbound."""
    from agent.itinerary.schedule import _MODE_BUFFER_MIN

    previous_ids = set(previous.get("place_ids") or [])
    current_ids = set(current.get("place_ids") or [])
    previous_text = "；".join(str(previous.get(key) or "") for key in ("title", "tips"))
    current_text = "；".join(str(current.get(key) or "") for key in ("title", "tips"))

    def mentions(place: str, text: str) -> bool:
        key = normalize_place(place)
        return bool(key) and (place_name_matches(place, text) or key in normalize_place(text))

    candidates = []
    for leg in itinerary.get("transport") or []:
        source = leg.get("source") or {}
        duration = leg.get("duration_min")
        if (
            leg.get("day_index") != day_index
            or source.get("kind") != "tool"
            or not source.get("evidence_id")
            or not isinstance(duration, (int, float))
            or duration <= 0
            or not leg.get("from_name")
            or not leg.get("to_name")
            or previous_ids and leg.get("from_place_id") not in previous_ids
            or not previous_ids and not mentions(str(leg["from_name"]), previous_text)
            or current_ids and leg.get("to_place_id") not in current_ids
            or not current_ids and not mentions(str(leg["to_name"]), current_text)
        ):
            continue
        candidates.append(leg)
    identities = {
        (
            leg.get("from_place_id"), leg.get("to_place_id"),
            (leg.get("source") or {}).get("evidence_id"), leg.get("duration_min"),
        )
        for leg in candidates
    }
    if len(identities) != 1:
        return None
    duration = int(next(iter(identities))[-1])
    mode = str(candidates[0].get("mode") or "").casefold()
    return duration, _MODE_BUFFER_MIN.get(mode, 10)


def _day_window(itinerary: dict, di: int) -> tuple[int, int]:
    start, end = 8 * 60 + 30, 18 * 60
    request = itinerary.get("request_summary") or {}
    origin = str(request.get("origin") or "").removesuffix("市")
    destination = str(request.get("destination") or "").removesuffix("市")
    days = itinerary.get("days") or []
    day = days[di]
    n_days = len(days)
    rail_slots = []
    seen_rail: set[tuple[str | None, str]] = set()

    def _apply_rail_leg(slot: tuple[int, int], frm: str, to: str) -> None:
        nonlocal start, end
        if origin and destination and origin != destination:
            if origin in frm and destination in to:
                start = max(start, slot[1] + 60)
                return
            if destination in frm and origin in to:
                end = min(end, slot[0] - 90)
                return
        # Multi-city incoming/returning legs whose city differs from final destination
        if origin and origin in frm and di == 0:
            start = max(start, slot[1] + 60)
        elif origin and origin in to and di == n_days - 1:
            end = min(end, slot[0] - 90)

    for item in day.get("items", []):
        source = item.get("source") or {}
        slot = time_range(str(item.get("time_slot") or ""))
        if not slot or source.get("kind") != "tool" or source.get("tool") != "rail__get-tickets" or not source.get("evidence_id"):
            continue
        rail_slots.append(slot)
        seen_rail.add((source["evidence_id"], str(item.get("time_slot") or "")))
        for leg in itinerary.get("transport", []):
            if ((leg.get("source") or {}).get("evidence_id") != source["evidence_id"]
                    or leg.get("departure_window") != item.get("time_slot")):
                continue
            _apply_rail_leg(slot, str(leg.get("from_name") or ""), str(leg.get("to_name") or ""))

    for leg in itinerary.get("transport") or []:
        source = leg.get("source") or {}
        mode = (leg.get("mode") or "").casefold()
        dep_win = str(leg.get("departure_window") or "")
        if not source or source.get("kind") != "tool" or not source.get("evidence_id"):
            continue
        leg_day = leg.get("day_index")
        frm, to = str(leg.get("from_name") or ""), str(leg.get("to_name") or "")
        if mode == "flight" and leg.get("status") != "pending":
            m_fl = re.fullmatch(
                r"(\d{1,2}):([0-5]\d)\s*[-~～—]\s*(\d{1,2}):([0-5]\d)(?:\s*\(\+(\d+)日\))?",
                dep_win.strip(),
            )
            if not m_fl:
                continue
            dep_h, dep_m, arr_h, arr_m = int(m_fl.group(1)), int(m_fl.group(2)), int(m_fl.group(3)), int(m_fl.group(4))
            if max(dep_h, arr_h) > 23:
                continue
            dep_min = dep_h * 60 + dep_m
            arr_min = arr_h * 60 + arr_m
            overnight = bool(m_fl.group(5)) or arr_min <= dep_min
            is_inbound = leg_day == 0 or (leg_day is None and di == 0 and origin and origin in frm)
            is_outbound = n_days >= 2 and (leg_day == n_days - 1 or (leg_day is None and di == n_days - 1 and origin and origin in to))
            if is_inbound and di == 0:
                start = end if overnight else max(start, min(23 * 60 + 59, arr_min + 90))
            elif is_outbound and di == n_days - 1:
                end = min(end, max(0, dep_min - 150))
            continue
        slot = time_range(dep_win)
        if not slot:
            continue
        if (
            mode != "rail"
            or source.get("tool") != "rail__get-tickets"
        ):
            continue
        if (source["evidence_id"], dep_win) in seen_rail:
            continue
        if leg_day is not None:
            if leg_day != di:
                continue
        elif not (
            (di == 0 and origin and origin in frm)
            or (di == n_days - 1 and origin and origin in to)
        ):
            continue
        rail_slots.append(slot)
        _apply_rail_leg(slot, frm, to)

    cursor, gaps = start, []
    for left, right in sorted(rail_slots):
        if right <= start or left >= end:
            continue
        if left - 90 > cursor:
            gaps.append((cursor, left - 90))
        cursor = max(cursor, right + 60)
    if cursor < end:
        gaps.append((cursor, end))
    return max(gaps, key=lambda gap: gap[1] - gap[0]) if gaps else (end, end)


def has_dated_visits(query: str) -> bool:
    from agent.planning.intent import CITY_RE, parse_intent

    if re.search(r"第[一二三四五六七八九\d]+天.{0,12}(?:去|游览|参观|必须)", query):
        return True
    slots = parse_intent(query)
    cities = [str(slots.get(k) or "").removesuffix("市") for k in ("origin", "destination")]
    for match in re.finditer(r"(?:\d{1,2}月\d{1,2}日|20\d{2}-\d{1,2}-\d{1,2})(?!\d|至|到|[-—–]).{0,10}?(?:去|游览|参观)([^，。；\n]+)", query):
        target = match[1].strip()
        if any(city and CITY_RE.fullmatch(city) and re.match(re.escape(city) + r"(?:市)?(?:玩|游|旅行|旅游|$|\s)", target) for city in cities):
            continue
        return True
    return False


def _free_day(query: str, di: int) -> bool:
    global_pattern = r"不安排景点|不安排游览|只安排交通|全程休息|只玩半天|仅玩半天|只玩上午|只玩下午"
    markers = list(re.finditer(r"第([一二三四五六七八九十\d]+)天", query))
    if re.search(global_pattern, query[:markers[0].start()] if markers else query):
        return True
    number = {str(di + 1), "一二三四五六七八九十"[di:di + 1]}
    for index, marker in enumerate(markers):
        if marker[1] not in number:
            continue
        clause = query[marker.end():markers[index + 1].start() if index + 1 < len(markers) else len(query)]
        if re.search(global_pattern, clause) or re.match(r".{0,6}(?:只|仅|全天|留作)?\s*(?:交通|返程|休息|自由活动)", clause):
            return True
    return False


def _rest_minutes(query: str) -> int:
    mention = _requested_midday_rest_mention(query)
    if mention is None:
        return 60
    match = re.match(r"[^，,。；;\n一二两三四五六七八九十\d]{0,6}(\d+(?:\.\d+)?|[一二两三四五六七八九十]+)(?:个)?(小时|分钟)", query[mention.end():])
    if not match:
        return 60
    digits = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if match[1][0].isdigit():
        number = float(match[1])
    elif "十" in match[1]:
        tens, _, ones = match[1].partition("十")
        number = digits.get(tens, 1) * 10 + digits.get(ones, 0)
    elif match[1] in digits:
        number = digits[match[1]]
    elif len(match[1]) >= 2 and all(ch in digits for ch in match[1][:2]):
        number = (digits[match[1][0]] + digits[match[1][1]]) / 2
    else:
        number = digits.get(match[1][0], 1)
    return math.ceil(number * (60 if match[2] == "小时" else 1))


def _free_slot(itinerary: dict, di: int, duration: int, start: int, end: int) -> tuple[int, int] | None:
    begin, finish = _day_window(itinerary, di)
    cursor, limit = max(start, begin), min(end, finish)
    items = itinerary["days"][di].get("items", [])
    occupied = sorted(slot for item in items if (slot := time_range(str(item.get("time_slot") or ""))))
    for left, right in [*occupied, (limit, limit)]:
        if cursor + duration <= min(left, limit):
            # Do not consume an unmeasured connection between two locations.
            prior = next((i for i in reversed(items) if i.get("kind") not in {"meal", "rest"}
                          and (s := time_range(str(i.get("time_slot") or ""))) and s[1] <= cursor), None)
            following = next((i for i in items if i.get("kind") not in {"meal", "rest"}
                              and (s := time_range(str(i.get("time_slot") or ""))) and s[0] >= left), None)
            if prior and following:
                route = _route_minutes(itinerary, prior, following, di)
                # An arrival/rail item without a bound local route still gives
                # us a real end time. Keep a conservative 30-minute handoff
                # buffer, while leaving the transfer itself pending.
                required_gap = (route + 30) if route is not None else 60
                if left - (cursor + duration) < required_gap:
                    cursor = max(cursor, right)
                    continue
            return cursor, cursor + duration
        cursor = max(cursor, right)
    return None


def experience_findings(itinerary: dict, query: str) -> list[dict]:
    findings = []
    brief = _brief_visit_requested(query)
    long_rest = _rest_requested(query)
    for di, day in enumerate(itinerary.get("days", [])):
        items = day.get("items", [])
        begin, finish = _day_window(itinerary, di)
        active = not _free_day(query, di) and finish - begin >= 120
        sights = [i for i in items if is_sight_activity(i)]
        wishes = requested_places(query)
        minimum = daily_sight_count_bounds(re.sub(r"(每[天日])\s*(?:推荐|建议)\s*", r"\1", query))
        for ii, entry in enumerate(items):
            names = activity_places(str(entry.get("title") or ""), str(entry.get("kind") or "activity"))
            if (is_sight_activity(entry) and movable(entry)
                    and any(place_name_matches(p, name) for p in itinerary.get("map_pending", []) for name in names)
                    and not any(place_name_matches(w, name) for w in wishes for name in names)
                    and not any(normalize_place(name) in normalize_place(query) or place_name_matches(name, query) for name in names)
                    and sight_count([i for n, i in enumerate(items) if n != ii]) >= (minimum[0] if minimum and minimum[0] else 1)):
                findings.append({"code": "unlocated_optional", "day_index": di, "item_index": ii, "weight": 8,
                                 "message": f"可选地点{entry.get('title')}尚未定位，可暂不安排并重新核验相邻接驳；用户点名地点保留。"})
        if active and not sights:
            findings.append({"code": "empty_day", "day_index": di, "weight": 8,
                             "message": f"第{di + 1}天有可用白天时段，但没有游览安排；应补排或向用户确认休息交通日。"})
        spans_lunch = len(itinerary.get("days", [])) > 1 or re.search(r"午休|午间休息|午饭休息|全天|一整天", query) or any(
            (s := time_range(str(i.get("time_slot") or ""))) and s[1] > 12 * 60 for i in items
        )
        if active and spans_lunch and begin <= 13 * 60 and finish >= 13 * 60 and any(time_range(str(i.get("time_slot") or "")) for i in items):
            has_lunch = any(
                activity_meal_kind(str(i.get("title") or ""), str(i.get("kind") or "activity")) in {"lunch", "meal"}
                and (s := time_range(str(i.get("time_slot") or "")))
                and min(s[1], 15 * 60) - max(s[0], 11 * 60) >= 30 for i in items
            )
            late_lunch = any(
                activity_meal_kind(str(i.get("title") or "")) in {"lunch", "meal"}
                and (s := time_range(str(i.get("time_slot") or "")))
                and s[0] >= 11 * 60 and s[1] - s[0] >= 30 for i in items
            )
            if not _lunch_exempt(query) and not has_lunch and late_lunch:
                findings.append({"code": "late_meal", "day_index": di, "weight": 1,
                                 "message": f"第{di + 1}天午餐建议偏晚，可根据交通和体力提前就近用餐；游览时长可弹性缩减。"})
            if not _lunch_exempt(query) and not has_lunch and not late_lunch:
                findings.append({"code": "missing_meal", "day_index": di, "weight": 3,
                                 "message": f"第{di + 1}天缺少午餐时段；预留就近用餐，不编造餐厅或价格。"})
            rest_minutes = max((
                max(0, min(s[1], 15 * 60) - max(s[0], 12 * 60)) for i in items
                if (i.get("kind") == "rest" or re.search(r"午休|午间休息", str(i.get("title") or "")))
                and (s := time_range(str(i.get("time_slot") or "")))
            ), default=0)
            if requested_midday_rest(query) and rest_minutes < _rest_minutes(query):
                findings.append({"code": "missing_requested_rest", "day_index": di, "weight": 4,
                                 "actual": rest_minutes, "expected": _rest_minutes(query), "allowed_window": "12:00-15:00",
                                 "message": f"第{di + 1}天尚未落实用户要求的午间休息。"})
        for ii, item in enumerate(items):
            slot = time_range(str(item.get("time_slot") or ""))
            if not slot:
                continue
            minutes = slot[1] - slot[0]
            title = str(item.get("title") or "")
            if _venue(item) and minutes < 60 and not brief and not _brief_visit_requested(str(item.get("tips") or "")) and "外观" not in str(item.get("tips") or ""):
                findings.append({"code": "short_visit", "day_index": di, "item_index": ii, "weight": 2,
                                 "message": f"{title}仅安排{minutes}分钟，建议预留至少60分钟；这是体验建议，不是官方最短游览时长。"})
            if item.get("kind") in {"meal", "rest"} and minutes > 120 and not long_rest:
                findings.append({"code": "extended_rest", "day_index": di, "item_index": ii, "weight": 1,
                                 "message": f"{title}安排{minutes}分钟，可考虑把未锁定的部分时间分给游览；保留实际休息需求。"})
            previous = time_range(str(items[ii - 1].get("time_slot") or "")) if ii else None
            if previous and slot[0] - previous[1] > 120:
                route = _route_minutes(itinerary, items[ii - 1], item, di)
                gap = slot[0] - previous[1]
                if route is None or gap > route + 60:
                    findings.append({"code": "idle_gap", "day_index": di, "item_index": ii, "weight": 1,
                                     "message": f"{title}前有{gap}分钟未说明的空档；有接驳证据才能缩短，否则说明用途或补查路线。"})
    return findings


def _set_slot(item: dict, start: int, end: int) -> None:
    item.update(time_slot=f"{start//60:02d}:{start%60:02d}-{end//60:02d}:{end%60:02d}", duration_min=end-start)


def _refresh_lunch_transfers(trial: dict, messages: list[dict], query: str) -> dict:
    from pydantic import ValidationError

    from agent.itinerary.routes import normalize_self_arranged_transfers
    from agent.schemas import Itinerary

    if not any(leg.get("status") == "self_arranged" for leg in trial.get("transport", [])):
        return trial
    try:
        itinerary = Itinerary.model_validate(trial)
    except ValidationError:
        return trial
    normalize_self_arranged_transfers(itinerary, messages or [{"role": "user", "content": query}])
    return itinerary.model_dump(mode="json")


def _extend_early_lunch(itinerary: dict, query: str, day_index: int) -> list[dict] | None:
    from agent.itinerary.routes import _user_requested_duration
    from agent.itinerary.validation import _user_supports_fixed_time
    from agent.schemas import DayItem

    items = itinerary["days"][day_index]["items"]
    lunch_window_open = 11 * 60
    earliest_valid_end = lunch_window_open + 30
    for index, meal in enumerate(items[:-1]):
        slot = time_range(str(meal.get("time_slot") or ""))
        title = str(meal.get("title") or "")
        if (not slot or not slot[0] <= lunch_window_open < slot[1] < earliest_valid_end
                or not re.search(r"午餐|午饭", title) or re.search(r"早餐|晚餐|早饭|晚饭", title) or not movable(meal)
                or _user_supports_fixed_time(meal, [query])
                or _user_requested_duration(DayItem.model_validate(meal), [query])):
            continue
        following = items[index + 1]
        following_slot = time_range(str(following.get("time_slot") or ""))
        if not following_slot or following_slot[0] < slot[1]:
            continue
        if index:
            previous = items[index - 1]
            previous_slot = time_range(str(previous.get("time_slot") or ""))
            transition = _transition_route(itinerary, previous, following, day_index)
            if transition and (not previous_slot or previous_slot[1] + sum(transition) > slot[0]):
                continue
        claimed_windows = [
            (leg, window) for leg in itinerary.get("transport", [])
            if leg.get("day_index") in (day_index, None)
            and (window := time_range(str(leg.get("departure_window") or "")))
            and window[0] < earliest_valid_end and window[1] > slot[1]
        ]
        overlaps_visit = following_slot[0] < earliest_valid_end
        if any(
            not (overlaps_visit and window == following_slot
                 and leg.get("status") == "self_arranged" and leg.get("window_scope") == "shared_activity"
                 and (leg.get("source") or {}).get("kind") == "inference")
            for leg, window in claimed_windows
        ):
            continue
        if overlaps_visit and (
            not is_sight_activity(following) or not movable(following)
            or following_slot[1] - earliest_valid_end < (60 if _venue(following) else 30)
            or _user_supports_fixed_time(following, [query])
            or _user_requested_duration(DayItem.model_validate(following), [query], all_visits=True)
        ):
            continue
        result = deepcopy(items)
        _set_slot(result[index], slot[0], earliest_valid_end)
        if overlaps_visit:
            _set_slot(result[index + 1], earliest_valid_end, following_slot[1])
        return result
    return None


def _break_endpoint(itinerary: dict, item: dict) -> dict:
    if item.get("place_ids"):
        return item
    text = str(item.get("title") or "") + "；" + str(item.get("tips") or "")
    if item.get("kind") != "transport" and not re.search(r"返程准备|前往.{0,12}站", text):
        return item
    places = [p["id"] for p in itinerary.get("map_places", []) if p.get("name") and p["name"] in text]
    return {**item, "place_ids": places} if len(places) == 1 else item


def _break_route(itinerary: dict, previous: dict, following: dict, di: int) -> int | None:
    previous, following = _break_endpoint(itinerary, previous), _break_endpoint(itinerary, following)
    ids = previous.get("place_ids") or []
    if len(ids) == 1 and ids == following.get("place_ids"):
        return 0
    return _route_minutes(itinerary, previous, following, di)


def _split_free_break(itinerary: dict, query: str, di: int, duration: int, entry: dict) -> list[dict] | None:
    items = itinerary["days"][di]["items"]
    begin, finish = _day_window(itinerary, di)
    rest = entry["kind"] == "rest"
    for ii, donor in enumerate(items):
        title, tips = str(donor.get("title") or ""), str(donor.get("tips") or "")
        slot = time_range(str(donor.get("time_slot") or ""))
        if (not slot or not movable(donor) or (donor.get("source") or {}).get("kind") != "inference"
                or donor.get("kind") not in {"activity", "rest"} or donor.get("place_ids") or donor.get("geo")
                or not re.fullmatch(r"(?:自由活动|自由时间|机动时间|休息)(?:[与和及、/＋+]*(?:自由活动|自由时间|机动时间|休息))*", title)
                or re.search(r"预约|已订|已确认|必须|务必|不能调整|不要调整|保留时段|接驳|候车|交通|车站|午休|午间休息", tips)
                or re.search(r"自由活动|自由时间|机动时间", query)
                or (not rest and donor.get("kind") == "rest" and _rest_requested(query))):
            continue
        if not rest and "休息" in title and _rest_requested(query) and slot[1] - slot[0] - duration < _rest_minutes(query):
            continue
        previous = items[ii - 1] if ii else None
        following = items[ii + 1] if ii + 1 < len(items) else None
        if not previous or len(previous.get("place_ids") or []) != 1:
            continue
        previous_slot = time_range(str(previous.get("time_slot") or ""))
        if not previous_slot or previous_slot[1] > slot[0]:
            continue
        anchor, start, moved = previous, max(slot[0], begin, 12 * 60), None
        limit = 15 * 60 if rest else 15 * 60 - 30
        if (rest and start >= limit) or (not rest and start > limit):
            # Rotate only this adjacent flexible visit and its free block, keeping both connections.
            if (not is_sight_activity(previous) or not movable(previous) or ii <= 1
                    or (previous.get("source") or {}).get("kind") != "inference"
                    or previous_slot[1] != slot[0]
                    or re.search(r"\d{1,2}[:：]\d{2}|\d+[点时]|预约|已订|已确认|固定|锁定|必须|务必|不能调整|不要调整|保留时段", query + str(previous.get("tips") or ""))):
                continue
            prior_slot = time_range(str(items[ii - 2].get("time_slot") or ""))
            route = _break_route(itinerary, items[ii - 2], previous, di)
            if not prior_slot or route is None or previous_slot[0] - prior_slot[1] < route:
                continue
            start = max(previous_slot[0], begin, 12 * 60)
            if start != previous_slot[0]:
                continue
            moved = deepcopy(previous)
            _set_slot(moved, previous_slot[0] + duration, previous_slot[1] + duration)
        end = start + duration
        donated_end = previous_slot[1] + duration if moved else end
        if (end > finish or donated_end > slot[1] or (rest and start >= 15 * 60)
                or (not rest and min(end, 15 * 60) - max(start, 11 * 60) < 30)):
            continue
        if following:
            next_slot = time_range(str(following.get("time_slot") or ""))
            route = _break_route(itinerary, anchor, following, di)
            if not next_slot or route is None:
                continue
            transfer = following.get("kind") == "transport" or re.search(r"返程准备", str(following.get("title") or ""))
            if transfer and route > next_slot[1] - next_slot[0]:
                continue
            connection_end = next_slot[1] if transfer else next_slot[0]
            if connection_end - donated_end < route or slot[1] > next_slot[0]:
                continue
        allocated = deepcopy(entry)
        allocated.update(place_ids=deepcopy(anchor["place_ids"]), geo=deepcopy(anchor.get("geo")))
        allocated["tips"] += f"仅在原已定位活动“{anchor['title']}”范围内预留，不代表已核验餐厅或休息设施；离开该范围须重查接驳。"
        _set_slot(allocated, start, end)
        replacement = []
        if not moved and slot[0] < start:
            lead = deepcopy(donor)
            _set_slot(lead, slot[0], start)
            replacement.append(lead)
        replacement.append(allocated)
        if moved:
            replacement.append(moved)
        if donated_end < slot[1]:
            tail = deepcopy(donor)
            _set_slot(tail, donated_end, slot[1])
            replacement.append(tail)
        result = deepcopy(items)
        result[ii - 1 if moved else ii:ii + 1] = replacement
        return result
    return None


def _shorten_visit_for_lunch(itinerary: dict, query: str, di: int) -> list[dict] | None:
    items = itinerary["days"][di]["items"]
    begin, finish = _day_window(itinerary, di)
    for ii, visit in enumerate(items):
        slot = time_range(str(visit.get("time_slot") or ""))
        if not slot or not is_sight_activity(visit) or not movable(visit):
            continue
        names = activity_places(str(visit.get("title") or ""), str(visit.get("kind") or "activity"))
        if any(any(name in clause for name in names) and re.search(r"[\d一二两三四五六七八九十]+(?:个)?(?:小时|分钟)", clause)
               for clause in re.split(r"[，,。；;\n]", query)):
            continue
        following = items[ii + 1] if ii + 1 < len(items) else None
        meal = (following if following and activity_meal_kind(str(following.get("title") or "")) in {"lunch", "meal"}
                and not is_sight_activity(following) else None)
        meal_slot = time_range(str((meal or {}).get("time_slot") or ""))
        if not meal or not meal_slot or not movable(meal):
            continue
        overlap = max(0, min(meal_slot[1], 15 * 60) - max(meal_slot[0], 11 * 60))
        if overlap >= 30:
            continue
        if 14 * 60 + 30 < meal_slot[0] < 15 * 60 and meal_slot[0] == slot[1]:
            shift = meal_slot[0] - (14 * 60 + 30)
            start, end = meal_slot[0] - shift, meal_slot[1] - shift
            if start < max(begin, slot[0] + 60) or any(
                leg.get("day_index") in (None, di)
                and (window := time_range(str(leg.get("departure_window") or "")))
                and start < window[1] and window[0] < end for leg in itinerary.get("transport") or []
            ):
                continue
            result = deepcopy(items)
            _set_slot(result[ii], slot[0], start)
            _set_slot(result[ii + 1], start, end)
            result[ii + 1]["tips"] = str(meal.get("tips") or "") + "；就近餐休前移以保留至少30分钟午餐，不缩短原餐休。"
            return result
        if meal_slot[0] < 15 * 60:
            continue
        minutes = meal_slot[1] - meal_slot[0]
        end = min(slot[1], finish, 15 * 60)
        start = end - minutes
        if start < max(begin, slot[0] + 60, 11 * 60) or start > 14 * 60 + 30:
            continue
        if any(leg.get("day_index") in (None, di)
               and (window := time_range(str(leg.get("departure_window") or "")))
               and start < window[1] and window[0] < end for leg in itinerary.get("transport") or []):
            continue
        result = deepcopy(items)
        _set_slot(result[ii], slot[0], start)
        lunch = deepcopy(meal)
        lunch["kind"] = "meal"
        lunch["tips"] = str(lunch.get("tips") or "") + "；从未锁定游览中预留就近午餐，地点与费用待确认。"
        _set_slot(lunch, start, end)
        if meal:
            result.pop(ii + 1)
        result.append(lunch)
        result.sort(key=lambda item: (time_range(str(item.get("time_slot") or "")) or (1440, 1440))[0])
        return result
    return None


def _shorten_visit_and_insert_lunch(
    itinerary: dict, query: str, di: int, duration: int, *, allow_fresh_insert: bool = True,
) -> list[dict] | None:
    """Use a verified arrival route to make room for lunch before one flexible visit."""
    items = itinerary["days"][di]["items"]
    begin, finish = _day_window(itinerary, di)
    for ii, visit in enumerate(items):
        visit_slot = time_range(str(visit.get("time_slot") or ""))
        if not visit_slot or not is_sight_activity(visit) or not movable(visit):
            continue
        names = activity_places(str(visit.get("title") or ""), str(visit.get("kind") or "activity"))
        if any(
            any(name in clause for name in names)
            and re.search(r"[\d一二两三四五六七八九十]+(?:个)?(?:小时|分钟)", clause)
            for clause in re.split(r"[，,。；;\n]", query)
        ):
            continue
        if ii == 0:
            continue
        if ii >= 2:
            previous = items[ii - 2]
            meal = items[ii - 1]
            meal_title = str(meal.get("title") or "")
            meal_slot = time_range(str(meal.get("time_slot") or ""))
            previous_slot = time_range(str(previous.get("time_slot") or ""))
            if (
                meal_slot
                and previous_slot
                and movable(meal)
                and activity_meal_kind(meal_title, str(meal.get("kind") or "activity")) in {"lunch", "meal"}
                and not is_sight_activity(meal)
                and meal_slot[1] - meal_slot[0] >= 30
                and previous_slot[1] <= meal_slot[0] <= visit_slot[0]
            ):
                transition = _transition_route(itinerary, previous, visit, di)
                if transition is not None:
                    route, buffer = transition
                    lunch_start = max(
                        meal_slot[0], previous_slot[1] + route + buffer, 11 * 60,
                    )
                    lunch_end = lunch_start + (meal_slot[1] - meal_slot[0])
                    visit_start = max(visit_slot[0], lunch_end)
                    if (
                        min(lunch_end, 15 * 60) - max(lunch_start, 11 * 60) >= 30
                        and visit_slot[1] - visit_start >= 60
                        and lunch_start < lunch_end <= visit_start <= visit_slot[1]
                    ):
                        result = deepcopy(items)
                        _set_slot(result[ii - 1], lunch_start, lunch_end)
                        _set_slot(result[ii], visit_start, visit_slot[1])
                        result[ii - 1]["tips"] = (
                            str(result[ii - 1].get("tips") or "")
                            + f"；已核验接驳约{route}分钟，午餐后再入园；餐厅、价格及额外步行未核验。"
                        )
                        return result
        if not allow_fresh_insert:
            continue
        previous = items[ii - 1]
        previous_slot = time_range(str(previous.get("time_slot") or ""))
        if not previous_slot or previous_slot[1] > visit_slot[0]:
            continue
        transition = _transition_route(itinerary, previous, visit, di)
        if transition is None:
            continue
        route, buffer = transition
        # Use the route mode's handoff buffer; unknown routes never reach this path.
        lunch_start = max(visit_slot[0], previous_slot[1] + route + buffer)
        lunch_end = lunch_start + duration
        visit_start = lunch_end
        if (
            lunch_start < 11 * 60
            or min(lunch_end, 15 * 60) - max(lunch_start, 11 * 60) < 30
            or visit_start < begin
            or visit_slot[1] > finish
            or visit_slot[1] - visit_start < 60
        ):
            continue
        result = deepcopy(items)
        target_visit = result[ii]
        result = _strip_existing_unverified_lunch(result)
        insert_idx = result.index(target_visit)
        lunch = {
            "title": "午餐（就近自选）",
            "kind": "meal",
            "source": {"kind": "inference"},
            "fixed_time": False,
            "tips": (
                f"已核验接驳约{route}分钟，抵达后在景点附近就近用餐；"
                "餐厅、价格及额外步行未核验。"
            ),
        }
        _set_slot(lunch, lunch_start, lunch_end)
        _set_slot(target_visit, visit_start, visit_slot[1])
        result.insert(insert_idx, lunch)
        return result
    return None


def _strip_existing_unverified_lunch(items: list[dict]) -> list[dict]:
    """Drop prior generic auto-generated lunch placeholders before inserting a replacement lunch."""
    kept: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            kept.append(item)
            continue
        title = str(item.get("title") or "").strip()
        kind = str(item.get("kind") or "activity").strip().casefold()
        is_generic_placeholder = (
            kind in {"meal", "rest"}
            and not is_sight_activity(item)
            and movable(item)
            and not item.get("fixed_time")
            and not (item.get("source") or {}).get("evidence_id")
            and not item.get("place_ids")
            and (
                activity_meal_kind(title, kind) in {"lunch", "meal"}
                or title in {"午餐（就近自选）", "午餐与休息（就近自选）"}
                or title.startswith("午餐（就近自选）")
            )
        )
        if not is_generic_placeholder:
            kept.append(item)
    return kept


def _free_activity_visit_slot(itinerary: dict, query: str, di: int, duration: int) -> tuple[tuple[int, int], list[dict]] | None:
    """Offer a known sight inside model-created free time, preserving meal time."""
    begin, finish = _day_window(itinerary, di)
    items = itinerary["days"][di].get("items", [])
    for ii, entry in enumerate(items):
        title = str(entry.get("title") or "")
        source = entry.get("source") or {}
        interval = time_range(str(entry.get("time_slot") or ""))
        if (not interval or not movable(entry) or source.get("kind") != "inference"
                or source.get("evidence_id") or entry.get("place_ids") or entry.get("geo")
                or not re.fullmatch(r"(?:市区|住宿周边|酒店周边|附近)?(?:自由活动|自由时间|机动时间|休息|午餐|午饭)"
                                    r"(?:[与和及、/]+(?:自由活动|自由时间|机动时间|休息|午餐|午饭))*", title)
                or _rest_requested(query) and "休息" in title):
            continue
        start, limit = max(interval[0], begin, 10 * 60), min(interval[1], finish, 17 * 60)
        end = start + duration
        lunch = bool(re.search(r"午餐|午饭", title))
        if end > limit or lunch and min(limit, 15 * 60) - max(end, 11 * 60) < 30:
            continue
        remaining = deepcopy(items[:ii] + items[ii + 1:])
        if interval[0] < start:
            leading = deepcopy(entry)
            leading.update(title="自由活动", kind="leisure")
            _set_slot(leading, interval[0], start)
            remaining.append(leading)
        if end < interval[1]:
            trailing = deepcopy(entry)
            if lunch:
                trailing.update(title="午餐与休息（就近自选）", kind="meal")
                trailing["tips"] = "在游览地点附近自行选择餐休；餐厅、设施与价格待确认。"
            _set_slot(trailing, end, interval[1])
            remaining.append(trailing)
        return (start, end), remaining
    return None


def experience_proposals(itinerary: dict, query: str, finding: dict) -> list[dict]:
    di = finding["day_index"]
    items = deepcopy(itinerary["days"][di]["items"])
    if finding["code"] == "unlocated_optional":
        if not any(f["code"] == "unlocated_optional" and f["day_index"] == di and f["item_index"] == finding["item_index"] for f in experience_findings(itinerary, query)):
            return []
        item = items[finding["item_index"]]
        item.update(title="机动休息（可选地点待确认）", kind="rest", geo=None, place_ids=[], fixed_time=False,
                    source={"kind": "inference"}, tips=f"原可选地点“{item.get('title')}”尚未定位，暂不计入游览；该时段保留机动，附近接驳重新核验。")
        return [{"proposal_id": "defer-unlocated-optional", "reason": "暂不安排未定位、未点名的可选地点，保留指定地点与每日游览下限；相邻交通必须重新查询校验。",
                 "changes": [{"path": f"/days/{di}/items", "value": items}]}]
    if finding["code"] in {"missing_meal", "missing_requested_rest"}:
        rest = finding["code"] == "missing_requested_rest"
        if not rest and _lunch_exempt(query):
            return []
        proposals = []
        if not rest and (extended := _extend_early_lunch(itinerary, query, di)):
            proposals.append({"proposal_id": "extend-existing-lunch",
                              "reason": "延长原午餐至合规时段，复核相邻活动和接驳窗口。",
                              "changes": [{"path": f"/days/{di}/items", "value": extended}]})
        durations = [_rest_minutes(query)] if rest else range(60, 29, -1)
        clean_itinerary = itinerary
        clean_items = items
        if not rest:
            clean_items = _strip_existing_unverified_lunch(items)
            if clean_items != items:
                clean_itinerary = deepcopy(itinerary)
                clean_itinerary["days"][di]["items"] = deepcopy(clean_items)
        for duration in durations:
            entry = {"title": "午间休息" if rest else "午餐（就近自选）", "kind": "rest" if rest else "meal",
                     "source": {"kind": "inference"}, "fixed_time": False,
                     "tips": "规划预留时段，地点自选；具体地点、费用及额外接驳未核验。"}
            if not rest and duration < 60:
                entry["tips"] += f"可用空间不足60分钟，暂预留{duration}分钟午餐；用餐较紧凑，费用仍按原预算估算。"
            slot = _free_slot(clean_itinerary, di, duration, 12 * 60, (16 if rest else 15) * 60)
            if rest and slot and slot[0] >= 15 * 60:
                slot = None
            if slot:
                new_items = deepcopy(clean_items)
                _set_slot(entry, *slot)
                new_items.append(entry)
                new_items.sort(key=lambda i: (time_range(str(i.get("time_slot") or "")) or (1440, 1440))[0])
                items = new_items
                reason = "在现有空闲窗口落实餐休，不修改已有活动或真实交通。"
            else:
                allocated = _split_free_break(clean_itinerary, query, di, duration, entry)
                if allocated is None and not rest:
                    allocated = _shorten_visit_for_lunch(itinerary, query, di)
                if allocated is None and not rest:
                    allocated = _shorten_visit_and_insert_lunch(
                        itinerary, query, di, duration, allow_fresh_insert=False
                    )
                if allocated is None and not rest:
                    allocated = _shorten_visit_and_insert_lunch(
                        clean_itinerary, query, di, duration, allow_fresh_insert=True
                    )
                if allocated is None:
                    continue
                items = allocated
                reason = "从未锁定的推断安排分配餐休；仅在原地点就近安排，不移动真实交通或后续活动，原校验仍须通过。"
            proposals.append({"proposal_id": finding["code"], "reason": reason,
                              "changes": [{"path": f"/days/{di}/items", "value": items}]})
            break
        return proposals
    if finding["code"] == "empty_day":
        if has_dated_visits(query):
            return []
        for donor, day in enumerate(itinerary["days"]):
            sights = [(n, i) for n, i in enumerate(day.get("items", [])) if is_sight_activity(i)]
            if donor == di or sight_count(day.get("items", [])) < 2:
                continue
            for pos, visit in reversed(sights):
                if not movable(visit) or not visit.get("place_ids"):
                    continue
                duration = max(60, visit.get("duration_min") or 60)
                slot = _free_slot(itinerary, di, duration, 10 * 60, 17 * 60)
                target_items = items
                if slot is None:
                    replacement = _free_activity_visit_slot(itinerary, query, di, duration)
                    if replacement:
                        slot, target_items = replacement
                if not slot:
                    continue
                moved = deepcopy(visit)
                _set_slot(moved, *slot)
                moved["tips"] = str(moved.get("tips") or "") + "；跨日重新分配的规划时段，开放与接驳须重新核验。"
                target = sorted([*target_items, moved], key=lambda i: (time_range(str(i.get("time_slot") or "")) or (1440, 1440))[0])
                trial = deepcopy(itinerary)
                trial["days"][di]["items"] = target
                for missing in experience_findings(trial, query):
                    if missing["day_index"] == di and missing["code"] in {"missing_meal", "missing_requested_rest"}:
                        breaks = experience_proposals(trial, query, missing)
                        if breaks:
                            trial["days"][di]["items"] = breaks[0]["changes"][0]["value"]
                target = trial["days"][di]["items"]
                return [{"proposal_id": "balance-empty-day", "reason": "在未指定游览日期时重新分配已定位景点并预留餐休，原日保留游览；不改变铁路、预算或固定活动，并重新核验接驳。",
                         "changes": [{"path": f"/days/{donor}/items", "value": [deepcopy(i) for n, i in enumerate(day["items"]) if n != pos]},
                                     {"path": f"/days/{di}/items", "value": target}]}]
        return []
    ii = finding["item_index"]
    item = items[ii]
    slot = time_range(str(item.get("time_slot") or ""))
    if not slot or not movable(item):
        return []
    if finding["code"] in {"short_visit", "extended_rest"}:
        target = ii if finding["code"] == "short_visit" else next((n for n in (ii-1, ii+1) if 0 <= n < len(items) and _venue(items[n])), -1)
        if target < 0:
            return []
        visit = items[target]
        visit_slot = time_range(str(visit.get("time_slot") or ""))
        if not visit_slot or not movable(visit) or _brief_visit_requested(query + str(visit.get("tips") or "")):
            return []
        desired = 90 if "馆" in str(visit.get("title")) else 60
        for donor in (target-1, target+1):
            if not 0 <= donor < len(items):
                continue
            rest = items[donor]
            rest_slot = time_range(str(rest.get("time_slot") or ""))
            if rest.get("kind") not in {"meal", "rest"} or not movable(rest) or not rest_slot:
                continue
            if _rest_requested(query + str(rest.get("tips") or "")):
                continue
            amount = min(desired - (visit_slot[1]-visit_slot[0]), rest_slot[1]-rest_slot[0]-60)
            if amount <= 0:
                continue
            if donor < target and rest_slot[1] <= visit_slot[0]:
                _set_slot(rest, rest_slot[0], rest_slot[1]-amount)
                _set_slot(visit, visit_slot[0]-amount, visit_slot[1])
            elif donor > target and visit_slot[1] <= rest_slot[0]:
                _set_slot(visit, visit_slot[0], visit_slot[1]+amount)
                _set_slot(rest, rest_slot[0]+amount, rest_slot[1])
            else:
                continue
            return [{"proposal_id": "rebalance-rest-and-visit", "reason": "将相邻未锁定餐休的部分时间用于游览，保留至少60分钟餐休、原有接驳间隔及其余时段；重新核验开放与返程衔接。",
                     "changes": [{"path": f"/days/{di}/items", "value": items}]}]
        if (finding["code"] == "short_visit" and target == len(items) - 1
                and desired > visit_slot[1] - visit_slot[0] and visit_slot[0] + desired < 24 * 60
                and not re.search(r"\d{1,2}[:：]\d{2}|(?:必须|固定|准时).{0,10}\d+[点时]", query)):
            _set_slot(visit, visit_slot[0], visit_slot[0] + desired)
            return [{"proposal_id": "extend-final-visit", "reason": "利用末项之后的空闲时段延长未锁定游览，不挪动其它安排；开放时间与返程衔接须重新核验。",
                     "changes": [{"path": f"/days/{di}/items", "value": items}]}]
    if finding["code"] == "idle_gap" and ii:
        previous = time_range(str(items[ii-1].get("time_slot") or ""))
        route = _route_minutes(itinerary, items[ii-1], item, di)
        if previous and route is not None:
            offset = slot[0] - previous[1] - int(route) - 30
            if offset <= 0:
                return []
            shifted = False
            for entry in items[ii:]:
                interval = time_range(str(entry.get("time_slot") or ""))
                if not interval or not movable(entry) or not is_sight_activity(entry):
                    break
                _set_slot(entry, interval[0]-offset, interval[1]-offset)
                shifted = True
            if not shifted:
                return []
            return [{"proposal_id": "close-evidenced-idle-gap", "reason": "按已有真实接驳耗时并保留30分钟机动量，前移后续未锁定游览；交通事实保持不变并重新校验。",
                     "changes": [{"path": f"/days/{di}/items", "value": items}]}]
    return []


def add_lodging_question(itinerary: dict) -> None:
    added = False
    for di, day in enumerate(itinerary.get("days", [])):
        if di and any(re.search(r"住宿.{0,12}待确认|住宿地址尚未确定", str(item.get("title") or "") + str(item.get("tips") or "")) for item in day.get("items", [])):
            added = True
            question = f"请补充第{di}晚的住宿地址或区域，以便核验次日出发的接驳。尚未订房也可以告诉我。"
            if question not in itinerary.setdefault("follow_up_questions", []):
                itinerary["follow_up_questions"].insert(0, question)
    pending = "。".join(str(note) for note in itinerary.get("unconfirmed") or [])
    if (not added and len(itinerary.get("days", [])) > 1
            and re.search(r"(?:住宿|酒店)(?:地址|地点|区域).{0,8}(?:未确定|尚未确定|待确认|未确认|需用户选择)", pending)):
        question = "请补充住宿地址或区域，以便核验次日出发的接驳。尚未订房也可以告诉我。"
        if question not in itinerary.setdefault("follow_up_questions", []):
            itinerary["follow_up_questions"].insert(0, question)


def add_experience_questions(itinerary: dict, findings: list[dict]) -> None:
    add_lodging_question(itinerary)
    for finding in findings:
        if finding["code"] not in {"under_recommendation", "empty_day"}:
            continue
        di = finding["day_index"]
        if any(is_sight_activity(item) for item in itinerary["days"][di].get("items", [])):
            continue
        question = f"第{di + 1}天尚未安排游览，希望补充景点，还是保留休息与交通？"
        if question not in itinerary.setdefault("follow_up_questions", []):
            itinerary["follow_up_questions"].insert(0, question)
