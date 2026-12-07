"""Dynamic from-now half-day emergency replanning for active trips."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from pydantic import ValidationError

from agent.itinerary.attractions import rule_conflicts as attraction_rule_conflicts
from agent.itinerary.locks import is_time_locked
from agent.itinerary.rendering import render_itinerary_answer
from agent.itinerary.schedule import _is_intercity_mode, route_schedule_check
from agent.itinerary.time_slots import TIME_RANGE, parse_time_range
from agent.schemas import Itinerary

_INTERCITY_KINDS = {"rail", "train", "flight"}
_STAY_KINDS = {"stay", "hotel", "lodging", "accommodation", "overnight", "sleep"}
_TRANSFER_GAP_MIN = 15
_DEFAULT_CUTOFF_MIN = 21 * 60 + 30
_RAIL_BOARDING_BUFFER_MIN = 45

_CLOCK_24_RE = re.compile(r"(?P<h>[01]?\d|2[0-3])\s*[:：]\s*(?P<m>[0-5]\d)")
_CN_CLOCK_RE = re.compile(
    r"(?P<period>凌晨|早上|早晨|上午|中午|下午|傍晚|晚上|夜间)?\s*"
    r"(?P<h>\d{1,2}|[一二两三四五六七八九十]{1,3})\s*(?:点|时)"
    r"(?:\s*(?P<half>半)|(?:\s*(?P<m>\d{1,2})\s*分?))?"
)
_CN_NUM = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
    "十一": 11,
    "十二": 12,
}


def _fmt_hhmm(minutes: int) -> str:
    clamped = max(0, min(23 * 60 + 59, int(minutes)))
    return f"{clamped // 60:02d}:{clamped % 60:02d}"


def _fmt_slot(start_min: int, end_min: int) -> str:
    return f"{_fmt_hhmm(start_min)}-{_fmt_hhmm(end_min)}"


def parse_clock_minutes(raw: str | None) -> int | None:
    """Parse ``HH:MM`` or colloquial Chinese clock strings into minutes after midnight."""
    text = str(raw or "").strip()
    if not text:
        return None
    m24 = _CLOCK_24_RE.search(text)
    if m24:
        hour = int(m24.group("h"))
        minute = int(m24.group("m"))
        # Respect explicit afternoon/evening prefix with 12h clock like "下午2:30"
        if 1 <= hour <= 11 and any(tok in text[: m24.start()] for tok in ("下午", "傍晚", "晚上", "夜间")):
            hour += 12
        return hour * 60 + minute
    mcn = _CN_CLOCK_RE.search(text)
    if not mcn:
        return None
    raw_h = mcn.group("h")
    hour = int(raw_h) if raw_h.isdigit() else _CN_NUM.get(raw_h)
    if hour is None:
        return None
    period = mcn.group("period") or ""
    if (period in {"下午", "傍晚", "晚上", "夜间"} and 1 <= hour <= 11) or (period == "中午" and 1 <= hour <= 10):
        hour += 12
    elif period == "凌晨" and hour == 12:
        hour = 0
    if hour > 23:
        return None
    minute = 30 if mcn.group("half") else int(mcn.group("m") or 0)
    if minute > 59:
        return None
    return hour * 60 + minute


def _is_rail_or_flight_item(item: dict[str, Any]) -> bool:
    kind = str(item.get("kind") or "").strip().casefold()
    if kind in _INTERCITY_KINDS:
        return True
    source = item.get("source") if isinstance(item.get("source"), dict) else {}
    if source.get("tool") in {"rail__get-tickets", "data__flyai_flights"}:
        return True
    title = str(item.get("title") or "")
    has_explicit_code = bool(
        re.search(
            r"(?<![A-Z0-9])(?:[GDKTZCS]\d{1,5}|(?:MU|CA|CZ|HO|FM|HU|SC|ZH|3U|9C|GS|KN|JD|GJ)\d{3,4})(?!\d)",
            title,
            re.IGNORECASE,
        )
    )
    if has_explicit_code:
        return True
    if kind in {"transport", "transit", "commute", "transfer"} and re.search(
        r"地铁|公交|打车|出租|网约车|步行|骑行|机场大巴|机场快线|接驳"
        r"|(?:前往|去往|去|到|至|往|离开|从).{0,6}(?:火车站|高铁站|动车站|机场)"
        r"|(?:火车站|高铁站|动车站|机场).{0,6}(?:接送|接驳|大巴|巴士|班车|专线|往返)",
        title,
    ):
        return False
    return bool(re.search(r"高铁|动车|航班|火车|返程车次|去程车次", title))


def _is_stay_item(item: dict[str, Any]) -> bool:
    kind = str(item.get("kind") or "").strip().casefold()
    if kind in _STAY_KINDS:
        return True
    title = str(item.get("title") or "").strip()
    return bool(re.search(r"^(?:办理)?入住|晚餐与返回|住宿|酒店|民宿|客栈", title))


def _is_locked_anchor(item: dict[str, Any]) -> bool:
    return _is_rail_or_flight_item(item) or _is_stay_item(item) or is_time_locked(item)


def _norm_title(text: Any) -> str:
    return re.sub(r"[\W_]+", "", str(text or "")).casefold()


def _matches_skip(item: dict[str, Any], skip_keys: list[str]) -> bool:
    if not skip_keys or _is_rail_or_flight_item(item) or _is_stay_item(item):
        return False
    title_key = _norm_title(item.get("title"))
    if not title_key:
        return False
    return any(key and (key in title_key or title_key in key) for key in skip_keys)


def _min_duration_for(item: dict[str, Any]) -> int:
    kind = str(item.get("kind") or "").strip().casefold()
    if kind in {"meal", "food", "dining", "lunch", "dinner", "breakfast"}:
        return 35
    if kind in {"rest", "coffee", "tea"}:
        return 25
    return 45


def _orig_duration_for(item: dict[str, Any], rng: tuple[int, int] | None) -> int:
    dur = item.get("duration_min")
    if isinstance(dur, int) and dur >= 20:
        return dur
    if rng is not None and rng[1] > rng[0]:
        return max(20, rng[1] - rng[0])
    kind = str(item.get("kind") or "").strip().casefold()
    return 50 if kind == "meal" else 75


def _slot_range(raw: Any) -> tuple[int, int] | None:
    text = str(raw or "").strip()
    rng = parse_time_range(text)
    if rng is not None:
        return rng
    match = TIME_RANGE.fullmatch(text)
    if match is None:
        return None
    sh, sm, eh, em = map(int, match.groups())
    if max(sh, eh) > 23 or max(sm, em) > 59:
        return None
    start, end = sh * 60 + sm, eh * 60 + em
    if start > end:
        return (start, end + 24 * 60)
    return None


def _outgoing_rail_deadline(
    draft: dict[str, Any],
    day_index: int,
    locked_future: list[dict[str, Any]],
    now_min: int,
    *,
    default_cutoff: int = _DEFAULT_CUTOFF_MIN,
    flex_entries: list[tuple[dict[str, Any], int, int]] | None = None,
) -> int:
    deadlines: list[int] = [default_cutoff]
    days_list = draft.get("days") or []
    total_days = len(days_list) if isinstance(days_list, list) else 1
    req = draft.get("request_summary") if isinstance(draft.get("request_summary"), dict) else {}
    origin_short = str(req.get("origin") or "").strip().removesuffix("市")
    dest_short = str(req.get("destination") or draft.get("destination") or "").strip().removesuffix("市")
    flex_starts = [
        rng[0]
        for f_item, *_ in (flex_entries or ())
        if (rng := _slot_range(f_item.get("time_slot"))) is not None
    ]
    for item in locked_future:
        if _is_rail_or_flight_item(item):
            rng = _slot_range(item.get("time_slot"))
            title = str(item.get("title") or "")
            if rng is not None and rng[0] > now_min:
                if any(tok in title for tok in ("抵达", "到达", "去程", "落地", "接机", "接站")):
                    continue
                if "返程" not in title and any(fs >= rng[1] for fs in flex_starts):
                    continue
                if day_index == 0 and total_days > 1 and "返程" not in title and rng[0] < max(now_min + 120, 16 * 60):
                    continue
                deadlines.append(max(now_min, rng[0] - _RAIL_BOARDING_BUFFER_MIN))
    for leg in draft.get("transport") or []:
        if not isinstance(leg, dict):
            continue
        leg_day = leg.get("day_index")
        if leg_day != day_index:
            continue
        mode = str(leg.get("mode") or "")
        summary = str(leg.get("summary") or "")
        from agent.itinerary.schedule import _is_intercity_mode

        is_intercity = _is_intercity_mode(mode) or any(
            tok in summary for tok in ("高铁", "动车", "航班", "火车", "飞机")
        )
        if not is_intercity:
            continue
        rng = _slot_range(leg.get("departure_window") or "")
        dep = rng[0] if rng is not None else parse_clock_minutes(summary)
        arr = rng[1] if rng is not None else (dep + 60 if dep is not None else None)
        direction = str(leg.get("direction") or "").strip().lower()
        from_city = str(leg.get("from_city") or "").strip().removesuffix("市")
        to_city = str(leg.get("to_city") or "").strip().removesuffix("市")
        if not from_city or not to_city:
            from agent.planning.intent import CITY_RE

            if not from_city:
                fm = CITY_RE.search(str(leg.get("from_name") or ""))
                from_city = fm.group(0).removesuffix("市") if fm else ""
            if not to_city:
                tm = CITY_RE.search(str(leg.get("to_name") or ""))
                to_city = tm.group(0).removesuffix("市") if tm else ""
        explicit_return = (
            direction == "returning"
            or "返程" in summary
            or (bool(origin_short) and bool(to_city) and (to_city == origin_short or origin_short in to_city or to_city in origin_short))
            or (bool(dest_short) and bool(from_city) and (from_city == dest_short or dest_short in from_city or from_city in dest_short) and total_days <= 1)
        )
        if (
            dep is not None
            and dep > now_min
            and not any(tok in summary for tok in ("抵达", "到达"))
        ):
            if not explicit_return and arr is not None and any(fs >= arr for fs in flex_starts):
                continue
            if day_index == 0 and total_days > 1 and not explicit_return and dep < max(now_min + 120, 16 * 60):
                continue
            deadlines.append(max(now_min, dep - _RAIL_BOARDING_BUFFER_MIN))
    return min(deadlines)


def _pack_into_free_windows(
    flex_entries: list[tuple[dict[str, Any], int, int]],
    windows: list[tuple[int, int]],
    scale: float,
    *,
    leg_durations: dict[tuple[str, str], int] | None = None,
) -> tuple[list[tuple[dict[str, Any], int, int]] | None, list[dict[str, Any]]]:
    """Try placing ``flex_entries`` cleanly into ``windows`` with ``scale`` duration multiplier."""
    if not flex_entries:
        return [], []
    if not windows:
        return None, [entry[0] for entry in flex_entries]

    win_idx = 0
    cursor = windows[0][0]
    placed: list[tuple[dict[str, Any], int, int]] = []
    unplaced: list[dict[str, Any]] = []

    def _gap_after(cur_item: dict[str, Any], next_idx: int) -> int:
        if not leg_durations or next_idx >= len(flex_entries):
            return _TRANSFER_GAP_MIN
        next_item = flex_entries[next_idx][0]
        key = (_norm_title(cur_item.get("title")), _norm_title(next_item.get("title")))
        return max(_TRANSFER_GAP_MIN, leg_durations.get(key, _TRANSFER_GAP_MIN))

    for idx, (item, orig_dur, min_dur) in enumerate(flex_entries):
        target_dur = orig_dur if scale >= 0.999 else max(min_dur, round(orig_dur * scale / 5.0) * 5)
        assigned = False
        while win_idx < len(windows):
            win_start, win_end = windows[win_idx]
            start = max(cursor, win_start)
            available = win_end - start
            if available >= target_dur:
                end = start + target_dur
                placed.append((item, start, end))
                cursor = end + _gap_after(item, idx + 1)
                assigned = True
                break
            # If slightly short inside this window, allow fitting down to min_dur inside this window
            if available >= min_dur and scale < 0.999:
                end = start + available
                placed.append((item, start, end))
                cursor = end + _gap_after(item, idx + 1)
                assigned = True
                break
            win_idx += 1
            if win_idx < len(windows):
                cursor = windows[win_idx][0]
        if not assigned:
            unplaced = [entry[0] for entry in flex_entries[idx:]]
            return None, unplaced
    return placed, []


def _free_windows(
    start_min: int,
    cutoff_min: int,
    locked_future: list[dict[str, Any]],
) -> list[tuple[int, int]]:
    if cutoff_min <= start_min:
        return []
    blocked: list[tuple[int, int]] = []
    for item in locked_future:
        rng = _slot_range(item.get("time_slot"))
        if rng is None:
            continue
        b_start = max(start_min, rng[0] - _TRANSFER_GAP_MIN)
        b_end = min(cutoff_min, rng[1] + _TRANSFER_GAP_MIN)
        if b_end > b_start:
            blocked.append((b_start, b_end))
    blocked.sort()
    merged: list[tuple[int, int]] = []
    for bs, be in blocked:
        if merged and bs <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], be))
        else:
            merged.append((bs, be))

    windows: list[tuple[int, int]] = []
    cur = start_min
    for bs, be in merged:
        if bs - cur >= 25:
            windows.append((cur, bs))
        cur = max(cur, be)
    if cutoff_min - cur >= 25:
        windows.append((cur, cutoff_min))
    return windows


def replan_day_from_now(
    itinerary: dict[str, Any],
    *,
    day_index: int = 0,
    current_time: str | None = None,
    skip_titles: list[str] | None = None,
    reason: str = "",
) -> dict[str, Any]:
    """Reflow remaining flexible items on ``day_index`` starting from ``current_time``."""
    draft = deepcopy(itinerary)
    days = draft.get("days")
    if not isinstance(days, list) or not (0 <= day_index < len(days)) or not isinstance(days[day_index], dict):
        return {
            "itinerary": draft,
            "changed": False,
            "summary": f"第 {day_index + 1} 天不存在，未调整行程。",
            "kept_past": [],
            "kept_upcoming": [],
            "dropped": [],
            "compressed": [],
            "now_clock": _fmt_hhmm(13 * 60),
        }

    now_min = parse_clock_minutes(current_time)
    if now_min is None:
        now_min = 13 * 60
    now_min = max(0, min(23 * 60 + 59, now_min))
    now_clock = _fmt_hhmm(now_min)

    skip_keys = [_norm_title(title) for title in (skip_titles or []) if _norm_title(title)]
    day = days[day_index]
    raw_items = [deepcopy(it) for it in (day.get("items") or []) if isinstance(it, dict)]
    before_items = deepcopy(raw_items)

    past_items: list[dict[str, Any]] = []
    locked_future: list[dict[str, Any]] = []
    flex_entries: list[tuple[dict[str, Any], int, int]] = []
    dropped_titles: list[str] = []
    past_titles: list[str] = []

    cursor_min = now_min
    for item in raw_items:
        rng = _slot_range(item.get("time_slot"))
        title = str(item.get("title") or "").strip() or "行程安排"
        if _matches_skip(item, skip_keys):
            dropped_titles.append(title)
            continue
        if rng is not None and rng[1] <= now_min:
            past_items.append(item)
            past_titles.append(title)
            continue
        if rng is not None and rng[0] <= now_min < rng[1] and _is_locked_anchor(item):
            past_items.append(item)
            past_titles.append(title)
            cursor_min = max(cursor_min, rng[1] + _TRANSFER_GAP_MIN)
            continue
        if _is_locked_anchor(item):
            locked_future.append(item)
            continue
        flex_entries.append((item, _orig_duration_for(item, rng), _min_duration_for(item)))

    latest_flex_end = max(
        (
            rng[1]
            for item, *_ in flex_entries
            if (rng := _slot_range(item.get("time_slot"))) is not None
        ),
        default=0,
    )
    soft_cutoff = _DEFAULT_CUTOFF_MIN
    if latest_flex_end > _DEFAULT_CUTOFF_MIN:
        soft_cutoff = min(23 * 60 + 59, max(soft_cutoff, latest_flex_end))
    if cursor_min >= 20 * 60:
        soft_cutoff = min(23 * 60 + 59, max(soft_cutoff, cursor_min + 90))
    cutoff_min = _outgoing_rail_deadline(
        draft,
        day_index,
        locked_future,
        cursor_min,
        default_cutoff=soft_cutoff,
        flex_entries=flex_entries,
    )
    windows = _free_windows(cursor_min, cutoff_min, locked_future)

    leg_durations: dict[tuple[str, str], int] = {}
    for leg in draft.get("transport") or []:
        if not isinstance(leg, dict) or leg.get("day_index") != day_index:
            continue
        if _is_intercity_mode(str(leg.get("mode") or "")):
            continue
        dur = leg.get("duration_min")
        if isinstance(dur, (int, float)) and not isinstance(dur, bool) and dur > 0:
            fk = _norm_title(leg.get("from_name"))
            tk = _norm_title(leg.get("to_name"))
            if fk and tk:
                leg_durations[(fk, tk)] = max(_TRANSFER_GAP_MIN, int(dur) + 10)

    placed_flex: list[tuple[dict[str, Any], int, int]] = []
    working_flex = list(flex_entries)
    orig_map = {id(item): orig_dur for item, orig_dur, _ in flex_entries}

    def _pack_working() -> list[tuple[dict[str, Any], int, int]]:
        while working_flex:
            fit: list[tuple[dict[str, Any], int, int]] | None = None
            for scale in (1.0, 0.85, 0.72, 0.6, 0.45):
                attempt, _ = _pack_into_free_windows(
                    working_flex, windows, scale, leg_durations=leg_durations
                )
                if attempt is not None:
                    fit = attempt
                    break
            if fit is not None:
                return fit
            # Drop the last non-meal item first, otherwise the very last item
            drop_idx = next(
                (
                    i
                    for i in range(len(working_flex) - 1, -1, -1)
                    if str(working_flex[i][0].get("kind") or "").lower() not in {"meal", "food", "dining"}
                ),
                len(working_flex) - 1,
            )
            dropped_item, _, _ = working_flex.pop(drop_idx)
            dropped_titles.append(str(dropped_item.get("title") or "").strip() or "行程安排")
        return []

    def _build_merged(packed: list[tuple[dict[str, Any], int, int]]) -> list[dict[str, Any]]:
        for item, new_s, new_e in packed:
            item["time_slot"] = _fmt_slot(new_s, new_e)
            item["duration_min"] = new_e - new_s
        start_min_by_id = {id(item): new_s for item, new_s, _ in packed}

        def _sort_key(item: dict[str, Any]) -> tuple[int, int]:
            if id(item) in start_min_by_id:
                return (0, start_min_by_id[id(item)])
            rng = _slot_range(item.get("time_slot"))
            if rng is not None:
                return (0, rng[0])
            return (1, 9999)

        return sorted([*past_items, *(entry[0] for entry in packed), *locked_future], key=_sort_key)

    placed_flex = _pack_working()
    merged_items = _build_merged(placed_flex)
    day["items"] = merged_items

    # Validate attraction opening/closing rules on the replanned day; drop flexible items pushed past closing.
    while working_flex:
        _, day_rule_conflicts = attraction_rule_conflicts(draft)
        flex_ids = {id(entry[0]) for entry in working_flex}
        drop_flex_id: int | None = None
        for conflict in day_rule_conflicts:
            match = re.fullmatch(rf"/days/{day_index}/items/(\d+)/time_slot", str(conflict.get("path") or ""))
            if not match:
                continue
            item_idx = int(match.group(1))
            if 0 <= item_idx < len(day["items"]) and id(day["items"][item_idx]) in flex_ids:
                drop_flex_id = id(day["items"][item_idx])
                break
        if drop_flex_id is None:
            break
        remove_idx = next(i for i, entry in enumerate(working_flex) if id(entry[0]) == drop_flex_id)
        dropped_item, _, _ = working_flex.pop(remove_idx)
        dropped_titles.append(str(dropped_item.get("title") or "").strip() or "行程安排")
        placed_flex = _pack_working()
        merged_items = _build_merged(placed_flex)
        day["items"] = merged_items

    compressed_titles: list[str] = []
    kept_upcoming_titles: list[str] = []
    for item, new_s, new_e in placed_flex:
        old_dur = orig_map.get(id(item), new_e - new_s)
        new_dur = new_e - new_s
        title = str(item.get("title") or "").strip() or "行程安排"
        kept_upcoming_titles.append(title)
        if old_dur - new_dur >= 10:
            compressed_titles.append(title)

    for item in locked_future:
        kept_upcoming_titles.append(str(item.get("title") or "").strip() or "行程安排")

    if dropped_titles:
        drop_keys = [_norm_title(t) for t in dropped_titles if _norm_title(t)]
        if isinstance(day.get("sights"), list):
            day["sights"] = [
                s
                for s in day["sights"]
                if not isinstance(s, dict)
                or not any(dk in _norm_title(s.get("name")) or _norm_title(s.get("name")) in dk for dk in drop_keys)
            ]
        if isinstance(draft.get("transport"), list) and drop_keys:
            filtered_transport: list[dict[str, Any]] = []
            for leg in draft["transport"]:
                if (
                    isinstance(leg, dict)
                    and leg.get("day_index") == day_index
                    and not _is_intercity_mode(str(leg.get("mode") or ""))
                ):
                    from_key = _norm_title(leg.get("from_name"))
                    to_key = _norm_title(leg.get("to_name"))
                    if any(
                        (from_key and (dk in from_key or from_key in dk))
                        or (to_key and (dk in to_key or to_key in dk))
                        for dk in drop_keys
                    ):
                        continue
                filtered_transport.append(leg)
            draft["transport"] = filtered_transport
        if isinstance(draft.get("transport_coverage"), list) and drop_keys:
            draft["transport_coverage"] = [
                cov
                for cov in draft["transport_coverage"]
                if not (
                    isinstance(cov, dict)
                    and str(cov.get("kind") or "") != "intercity"
                    and cov.get("day_index") in {None, day_index}
                    and any(
                        (_norm_title(cov.get("from_name")) and (dk in _norm_title(cov.get("from_name")) or _norm_title(cov.get("from_name")) in dk))
                        or (_norm_title(cov.get("to_name")) and (dk in _norm_title(cov.get("to_name")) or _norm_title(cov.get("to_name")) in dk))
                        for dk in drop_keys
                    )
                )
            ]
        if isinstance(draft.get("place_coverage"), list) and drop_keys:
            draft["place_coverage"] = [
                entry
                for entry in draft["place_coverage"]
                if not (
                    isinstance(entry, dict)
                    and any(
                        dk in _norm_title(entry.get("name")) or _norm_title(entry.get("name")) in dk
                        for dk in drop_keys
                    )
                )
            ]
        unconfirmed = [
            str(u)
            for u in (draft.get("unconfirmed") or [])
            if str(u).strip() and not str(u).startswith(f"第 {day_index + 1} 天应急重排")
        ]
        reason_suffix = f"（{reason.strip()}）" if reason.strip() else ""
        unconfirmed.append(
            f"第 {day_index + 1} 天应急重排{reason_suffix}已略过：{'、'.join(dropped_titles)}。"
        )
        draft["unconfirmed"] = unconfirmed

    # Invalidate stale walking coverage so map/route verifier knows day schedule moved.
    draft.pop("walking_coverage", None)

    # Disclose any remaining attraction closure/closing conflicts or route schedule conflicts.
    _, remaining_rule_conflicts = attraction_rule_conflicts(draft)
    day_conflicts = [
        c for c in remaining_rule_conflicts
        if str(c.get("path") or "").startswith(f"/days/{day_index}/")
    ]
    try:
        itinerary_obj = Itinerary.model_validate({"answer": draft.get("answer") or "", **draft})
        sched_conflicts, _ = route_schedule_check(itinerary_obj)
        for c in sched_conflicts:
            c_path = str(c.get("path") or "")
            if c_path.startswith(f"/days/{day_index}/") or c.get("day_index") == day_index:
                day_conflicts.append(c)
    except (ValidationError, TypeError, ValueError):
        pass
    if day_conflicts:
        unconfirmed = [str(u) for u in (draft.get("unconfirmed") or []) if str(u).strip()]
        advisories = list(draft.get("advisories") or []) if isinstance(draft.get("advisories"), list) else []
        for conflict in day_conflicts:
            msg = str(conflict.get("message") or "").strip()
            if msg and msg not in unconfirmed:
                unconfirmed.append(msg)
            advisories.append({
                "code": conflict.get("code") or "schedule_conflict",
                "day_index": day_index,
                "path": conflict.get("path"),
                "message": msg,
            })
        draft["unconfirmed"] = unconfirmed
        draft["advisories"] = advisories

    changed = merged_items != before_items or bool(dropped_titles or compressed_titles)
    draft["answer"] = render_itinerary_answer(draft)

    summary_parts = [f"已从 {now_clock} 起重排第 {day_index + 1} 天剩余行程"]
    if reason.strip():
        summary_parts[0] += f"（{reason.strip()}）"
    if compressed_titles:
        summary_parts.append(f"压缩游览时长：{'、'.join(compressed_titles)}")
    if dropped_titles:
        summary_parts.append(f"顺延略过：{'、'.join(dropped_titles)}")
    if not compressed_titles and not dropped_titles:
        summary_parts.append("剩余安排已按当前时间顺延衔接，锁定的高铁/航班与酒店保持不变")

    return {
        "itinerary": draft,
        "changed": changed,
        "summary": "；".join(summary_parts) + "。",
        "kept_past": past_titles,
        "kept_upcoming": kept_upcoming_titles,
        "dropped": dropped_titles,
        "compressed": compressed_titles,
        "now_clock": now_clock,
    }
