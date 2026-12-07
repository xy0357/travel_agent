"""Deterministic incremental itinerary patching for rail, sight, dining, and budget edits."""

from __future__ import annotations

import math
import re
from copy import deepcopy
from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise, permutations
from typing import Any

from pydantic import ValidationError

from agent.itinerary.assembler import (
    RailOption,
    _seat_upgrade_tier,
    build_rail_transport_leg,
    extract_verified_rail_options,
)
from agent.itinerary.attractions import rule_conflicts as attraction_rule_conflicts
from agent.itinerary.locks import is_time_locked, parse_booking_lock_text
from agent.itinerary.money import classify_budget_line, quantize_cny, sum_cny
from agent.itinerary.schedule import _is_intercity_mode, route_schedule_check
from agent.itinerary.time_slots import parse_time_range
from agent.maps.places import activity_places, place_name_matches
from agent.planning.intent import (
    ORIGIN_CONTEXT_RE,
    itinerary_cities,
    parse_intent,
    parse_rail_station_preferences,
    parse_rail_time_preferences,
    parse_rail_time_targets,
    strip_chat_mentions,
)
from agent.planning.requests import excluded_requested_places, requested_places
from agent.runtime.finalization import active_reply_to
from agent.runtime.tool_cards import infer_pending_sections
from agent.schemas import Itinerary

_NEGATED_CLAUSE_RE = re.compile(
    r"(?:不用|不要|别|不需要|无需|不|取消)(?:再)?(?:查|看|搜|安排|加|找|延长|缩短|推迟|提前)[^，。；\n]*"
)
_HARD_DISALLOWED_PATCH_CUE_RE = re.compile(
    r"小红书|笔记|攻略"
    r"|住(?:酒店|民宿|宿|在)|换(?:个)?酒店|换住宿|酒店|民宿|客栈|房间"
    r"|改成?单程|改为单程|不要返程|不需要返程|改成?往返|改为往返"
    r"|改天数|(?:多玩|少玩)\s*[一二两三四五六七八九十几\d]+\s*天|换(?:个)?城市|重新规划|全部重做|行程重排|重新安排日程"
    r"|每日最多|每天最多|每天只安排"
)
_DISALLOWED_PATCH_CUE_RE = re.compile(
    _HARD_DISALLOWED_PATCH_CUE_RE.pattern
    + r"|评弹|美食|探店|打卡|餐厅|茶馆|演出|第\s*\d+\s*天|多加一?[个项处]|加一个?景点|换(?:个|几个)?景点|新增景点|取消.*景点|删掉|上午.{0,6}改|下午.{0,6}改"
)
_TRAIN_CODE_RE = re.compile(r"(?<![A-Z0-9])([GDKTZCS]\d{1,5})(?!\d)", re.IGNORECASE)
_CN_NUMS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_EXPLICIT_DAY_RE = re.compile(r"(?:第\s*(\d{1,2})\s*天|Day\s*(\d{1,2})|第\s*([一二两三四五六七八九十]{1,3})\s*天)", re.IGNORECASE)
_DAY_PREFIX_RE = re.compile(r"^(?:第\s*(?:\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*\d{1,2})(?:的)?\s*", re.IGNORECASE)
_MEAL_VENUE_CUE_RE = re.compile(
    r"餐馆|餐厅|饭店|面馆|小吃|茶馆|茶室|咖啡|美食|火锅|烧烤|早茶|午饭|晚饭|早餐|午餐|晚餐|松鹤楼|得月楼|酒楼|菜馆|食府|馆子"
)
_GENERIC_VENUE_WORDS = frozenset({
    "这里", "那里", "这个", "那个", "行程", "日程", "路线", "攻略", "美食",
    "景点", "餐厅", "餐馆", "茶馆", "饭店", "推荐", "避坑", "当地攻略",
    "当地玩法", "当地建议摘要", "此结果", "此项", "方案", "时间", "预算",
})
_VAGUE_VENUE_RE = re.compile(
    r"推荐几?个|推荐一下|有什么好|全室内|轻松一?点|慢节奏|酒店|民宿|客栈|车次|高铁|动车|航班|避坑|指南|清单|合集"
)
_PLACE_EXCLUSION_IN_REPLACE_RE = re.compile(r"返程|去程|到达站|出发站|车次|高铁|火车|预算")


def _station_key(value: Any) -> str:
    return re.sub(r"[\W_]+", "", str(value or "")).removesuffix("站").removesuffix("市").casefold()


def _is_rail_leg(leg: dict[str, Any]) -> bool:
    mode = str(leg.get("mode") or "")
    text = f"{mode} {leg.get('summary') or ''}"
    return bool(
        any(tok in mode.lower() for tok in ("rail", "train"))
        or any(tok in text for tok in ("高铁", "动车", "铁路", "火车"))
        or _TRAIN_CODE_RE.search(text)
    )


def _is_intercity_leg(leg: dict[str, Any]) -> bool:
    return _is_intercity_mode(str(leg.get("mode") or "")) or _is_rail_leg(leg)


def _clock_to_min(hhmm: str | None) -> int | None:
    if not hhmm:
        return None
    m = re.search(r"([01]?\d|2[0-3]):([0-5]\d)", str(hhmm))
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def _leg_depart_min(leg: dict[str, Any]) -> int | None:
    rng = parse_time_range(str(leg.get("departure_window") or ""))
    if rng is not None:
        return rng[0]
    return _clock_to_min(str(leg.get("summary") or ""))


def _last_sight_end_min(draft: dict[str, Any], day_index: int) -> int | None:
    days = draft.get("days") or []
    if not (0 <= day_index < len(days)) or not isinstance(days[day_index], dict):
        return None
    latest: int | None = None
    for item in days[day_index].get("items") or []:
        if not isinstance(item, dict):
            continue
        if item.get("kind") == "transport":
            continue
        rng = parse_time_range(str(item.get("time_slot") or ""))
        if rng is not None:
            latest = max(latest, rng[1]) if latest is not None else rng[1]
    return latest


def _first_sight_start_min(draft: dict[str, Any], day_index: int) -> int | None:
    days = draft.get("days") or []
    if not (0 <= day_index < len(days)) or not isinstance(days[day_index], dict):
        return None
    earliest: int | None = None
    for item in days[day_index].get("items") or []:
        if not isinstance(item, dict):
            continue
        if item.get("kind") == "transport":
            continue
        rng = parse_time_range(str(item.get("time_slot") or ""))
        if rng is not None:
            earliest = min(earliest, rng[0]) if earliest is not None else rng[0]
    return earliest


def _strip_origin_prefix(text: str) -> str:
    m = ORIGIN_CONTEXT_RE.match(text)
    return text[m.end() :] if m else text


def _parse_cn_day(token: str) -> int | None:
    if token in _CN_NUMS:
        return _CN_NUMS[token]
    if "十" in token:
        tens_s, _, ones_s = token.partition("十")
        tens = _CN_NUMS.get(tens_s, 1) if tens_s else 1
        ones = _CN_NUMS.get(ones_s, 0) if ones_s else 0
        return tens * 10 + ones
    return None


def _parse_explicit_day_index(text: str, total_days: int) -> int | None:
    match = _EXPLICIT_DAY_RE.search(text or "")
    if not match:
        return None
    raw = match.group(1) or match.group(2) or match.group(3)
    num = int(raw) if raw.isdigit() else _parse_cn_day(raw)
    if num is None or num < 1 or num > max(1, total_days):
        return -1
    return num - 1


def _clean_venue_name(raw: str) -> str:
    text = str(raw or "").strip()
    text = text.strip("「」『』“”\"'()（），,。；;！？! \t")
    text = _DAY_PREFIX_RE.sub("", text).strip()
    text = re.sub(
        r"^(?:把|将|顺便|想|帮我|请)?(?:去|到|吃|逛|游览|参观|打卡|安排|加上|加)?(?:一[家个处顿座]?)?",
        "",
        text,
    ).strip()
    text = re.sub(
        r"(?:的)?(?:景点|景区|公园|地方)?(?:加入行程|加到行程|放进行程|写入行程|并入行程|更新行程|优化行程|试试看?|看看|逛逛|吃一?顿|吃个饭|一顿|了|吧|吗|呢)*$",
        "",
        text,
    ).strip("「」『』“”\"'()（），,。；;！？! \t")
    if not (2 <= len(text) <= 24):
        return ""
    if text in _GENERIC_VENUE_WORDS or _VAGUE_VENUE_RE.search(text):
        return ""
    if re.search(r"\d+\s*(?:天|元|块|人|小时|分钟)", text):
        return ""
    return text


def _is_editable_day_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    kind = str(item.get("kind") or "").lower()
    return kind not in {"transport", "rail", "train", "flight", "stay", "lodging", "hotel", "accommodation"}


def _is_stay_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    kind = str(item.get("kind") or "").strip().casefold()
    title = str(item.get("title") or "").strip()
    return kind in {"stay", "hotel", "lodging", "accommodation", "overnight", "sleep"} or bool(
        re.search(r"^(?:办理)?入住|晚餐与返回|住宿|酒店|民宿|客栈", title)
    )


def _is_anchored_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    kind = str(item.get("kind") or "").strip().casefold()
    if kind in {"transport", "rail", "train", "flight"}:
        return True
    return is_time_locked(item)


def _item_place_candidates(item: dict[str, Any], title: str) -> list[str]:
    names = [title] if title else []
    for place in activity_places(str(item.get("title") or "")):
        if place and place not in names:
            names.append(place)
    return names


def _places_refer_to_same_venue(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if _station_key(a) == _station_key(b):
        return True
    return bool(place_name_matches(a, b) or place_name_matches(b, a))


def _find_matching_day_item(
    days: list[dict[str, Any]],
    candidate: str,
    *,
    preferred_day_index: int | None = None,
) -> tuple[int, int, str] | None:
    clean_cand = _clean_venue_name(candidate) or str(candidate or "").strip()
    if not clean_cand:
        return None
    day_range = (
        [preferred_day_index]
        if preferred_day_index is not None and 0 <= preferred_day_index < len(days)
        else list(range(len(days)))
    )
    for d_idx in day_range:
        day = days[d_idx]
        if not isinstance(day, dict):
            continue
        for i_idx, item in enumerate(day.get("items") or []):
            if not _is_editable_day_item(item):
                continue
            title = str(item.get("title") or "").strip()
            if not title:
                continue
            if any(
                cand == clean_cand
                or place_name_matches(clean_cand, cand)
                or place_name_matches(cand, clean_cand)
                for cand in _item_place_candidates(item, title)
            ):
                return d_idx, i_idx, title
    return None


def parse_sight_patch_ops(
    supplement: str,
    previous_itinerary: dict[str, Any] | None,
    reply_to: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Parse one concrete sight/meal replace, remove, add, or guide-adopt operation."""
    if not isinstance(previous_itinerary, dict):
        return None
    days = previous_itinerary.get("days")
    if not isinstance(days, list) or not days:
        return None

    stripped = strip_chat_mentions(supplement or "").strip()
    raw_clauses = [part.strip() for part in re.split(r"[，,。；;！？!\n]+", stripped) if part.strip()]
    clean = _NEGATED_CLAUSE_RE.sub(" ", stripped).strip()
    if not clean and not raw_clauses:
        return None
    check_text = clean or stripped
    if _HARD_DISALLOWED_PATCH_CUE_RE.search(check_text) and not (
        isinstance(reply_to, dict) and reply_to.get("card_type") in {"rednote", "diandian", "place"}
    ):
        return None
    # Explicit lodging / single-vs-round / redo phrases always block even on reply.
    if re.search(
        r"住(?:酒店|民宿|宿|在)|换(?:个)?酒店|换住宿|改天数|(?:多玩|少玩)\s*[一二两三四五六七八九十几\d]+\s*天|换(?:个)?城市|改成?单程|改为单程|不要返程|重新规划|全部重做|每日最多|每天最多|每天只安排",
        clean,
    ):
        return None

    explicit_day = _parse_explicit_day_index(clean, len(days))
    if explicit_day == -1:
        return None

    clauses = [part.strip() for part in re.split(r"[，,。；;！？!\n]+", clean) if part.strip()]

    # 1. Replace: 把/将 <old> 换成/改为/替换成 <new>
    for clause in clauses:
        if _PLACE_EXCLUSION_IN_REPLACE_RE.search(clause):
            continue
        m = re.match(
            r"^(?:(?:第\s*(?:\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*\d{1,2})(?:的)?\s*)?"
            r"(?:把|将)?\s*(.+?)\s*(?:换成|换为|替换为|替换成|改为|改成|改去)\s*(.+)$",
            clause,
            re.IGNORECASE,
        )
        if not m:
            continue
        old_raw = _DAY_PREFIX_RE.sub("", m.group(1)).strip()
        old_cand = re.sub(r"^(?:把|将|原本的|原来的|上午的?|下午的?)\s*", "", old_raw).strip()
        old_cand = _clean_venue_name(old_cand) or old_cand
        matched = _find_matching_day_item(days, old_cand, preferred_day_index=explicit_day)
        if matched is None:
            continue
        new_place = _clean_venue_name(m.group(2))
        if not new_place or place_name_matches(new_place, matched[2]):
            return None
        item_kind = "meal" if _MEAL_VENUE_CUE_RE.search(f"{new_place} {clean}") else "attraction"
        return {
            "op": "replace",
            "day_index": matched[0],
            "item_index": matched[1],
            "old_place": matched[2],
            "new_place": new_place,
            "item_kind": item_kind,
        }

    # 2. Remove: 去掉/删掉/取消/不去/不安排 <old> or 把/将 <old> 去掉/删掉/取消/移除
    remove_clauses = clauses + [c for c in raw_clauses if c not in clauses]
    for clause in remove_clauses:
        m = re.match(
            r"^(?:(?:第\s*(?:\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*\d{1,2})(?:的)?\s*)?"
            r"(?:去掉|删掉|删除|取消安排|取消|不去|不用去|不要去|不安排|不要安排|别安排|少去|放弃|移除)\s*(.+)$",
            clause,
            re.IGNORECASE,
        )
        m_ba = None if m else re.match(
            r"^(?:(?:第\s*(?:\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*\d{1,2})(?:的)?\s*)?"
            r"(?:把|将)\s*(.+?)\s*(?:去掉|删掉|删除|取消|移除|拿掉)(?:了|吧|啊|呢)?$",
            clause,
            re.IGNORECASE,
        )
        hit = m or m_ba
        if not hit:
            continue
        old_raw = _DAY_PREFIX_RE.sub("", hit.group(1)).strip()
        old_cand = _clean_venue_name(old_raw) or old_raw
        matched = _find_matching_day_item(days, old_cand, preferred_day_index=explicit_day)
        if matched is None:
            continue
        return {
            "op": "remove",
            "day_index": matched[0],
            "item_index": matched[1],
            "old_place": matched[2],
            "new_place": "",
            "item_kind": "",
        }

    # 3. Add / Adopt concrete sight or dining spot.
    new_place = ""
    for clause in clauses:
        if _PLACE_EXCLUSION_IN_REPLACE_RE.search(clause):
            continue
        m_add = re.match(
            r"^(?:(?:第\s*(?:\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*\d{1,2})(?:的)?\s*)?"
            r"(?:多加|加上|再加|加一个|加一家|加一处|增加|新增|安排|顺便去|想加)\s*(.+)$",
            clause,
            re.IGNORECASE,
        )
        m_join = re.match(
            r"^(?:(?:第\s*(?:\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*\d{1,2})(?:的)?\s*)?"
            r"(?:把|将)?\s*[「“\"']?(.+?)[」”\"']?\s*(?:加入行程|加到行程|放进行程|写入行程|并入行程|安排进?行程)$",
            clause,
            re.IGNORECASE,
        )
        m_adopt = re.match(
            r"^(?:采用|改用此项).*?[「“\"（(]([^」”\"）)]+)[」”\"）)]\s*(?:加入行程|加到行程|放进行程|更新行程)?$",
            clause,
        )
        candidate = (
            m_adopt.group(1)
            if m_adopt
            else m_join.group(1)
            if m_join
            else m_add.group(1)
            if m_add
            else ""
        )
        cleaned_cand = _clean_venue_name(candidate)
        if cleaned_cand:
            new_place = cleaned_cand
            break

    if (
        not new_place
        and isinstance(reply_to, dict)
        and reply_to.get("card_type") in {"rednote", "diandian", "place"}
        and re.search(r"加入行程|加到行程|放进行程|并入行程|改用此项|采用", clean)
    ):
        new_place = _clean_venue_name(str(reply_to.get("item_label") or ""))

    if not new_place:
        return None

    item_kind = "meal" if _MEAL_VENUE_CUE_RE.search(f"{new_place} {clean}") else "attraction"
    if explicit_day is not None:
        target_day = explicit_day
    elif len(days) == 1:
        target_day = 0
    else:
        if item_kind == "meal":
            placeholder_day = next(
                (
                    d_idx
                    for d_idx, day in enumerate(days)
                    if isinstance(day, dict)
                    and any(
                        isinstance(it, dict)
                        and it.get("kind") == "meal"
                        and ("自选" in str(it.get("title") or "") or "就近" in str(it.get("title") or ""))
                        for it in (day.get("items") or [])
                    )
                ),
                None,
            )
            target_day = (
                placeholder_day
                if placeholder_day is not None
                else min(
                    range(len(days)),
                    key=lambda idx: len((days[idx] or {}).get("items") or []) if isinstance(days[idx], dict) else 999,
                )
            )
        else:
            target_day = min(
                range(len(days)),
                key=lambda idx: len((days[idx] or {}).get("items") or []) if isinstance(days[idx], dict) else 999,
            )

    return {
        "op": "add",
        "day_index": target_day,
        "item_index": -1,
        "old_place": "",
        "new_place": new_place,
        "item_kind": item_kind,
    }


def _drop_removed_place_artifacts(
    draft: dict[str, Any],
    *,
    removed_places: set[str],
    affected_day_index: int,
    bridged_pair: tuple[str, str] | None = None,
) -> None:
    days_count = len(draft.get("days") or [])
    removed_list = [name for name in removed_places if str(name or "").strip()]
    removed_keys = {_station_key(name) for name in removed_list if _station_key(name)}

    def _matches_removed(endpoint: Any) -> bool:
        text = str(endpoint or "").strip()
        if not text:
            return False
        ekey = _station_key(text)
        if ekey and ekey in removed_keys:
            return True
        return any(place_name_matches(text, r) or place_name_matches(r, text) for r in removed_list)

    def _matches_bridge(frm: Any, to: Any) -> bool:
        if bridged_pair is None:
            return False
        b_from, b_to = bridged_pair
        return bool(
            b_from
            and b_to
            and (place_name_matches(str(frm or ""), b_from) or _station_key(frm) == _station_key(b_from))
            and (place_name_matches(str(to or ""), b_to) or _station_key(to) == _station_key(b_to))
        )

    def _same_day(row: dict[str, Any]) -> bool:
        d_val = row.get("day_index")
        return d_val == affected_day_index or (d_val is None and days_count == 1)

    kept_transport: list[dict[str, Any]] = []
    dropped_pairs: set[tuple[str, str]] = set()
    for leg in draft.get("transport") or []:
        if not isinstance(leg, dict):
            continue
        if (
            not _is_intercity_leg(leg)
            and _same_day(leg)
            and (
                _matches_removed(leg.get("from_name"))
                or _matches_removed(leg.get("to_name"))
                or _matches_bridge(leg.get("from_name"), leg.get("to_name"))
            )
        ):
            dropped_pairs.add((_station_key(leg.get("from_name")), _station_key(leg.get("to_name"))))
            continue
        kept_transport.append(leg)
    draft["transport"] = kept_transport

    kept_cov: list[dict[str, Any]] = []
    for cov in draft.get("transport_coverage") or []:
        if not isinstance(cov, dict):
            continue
        cov_kind = str(cov.get("kind") or "")
        fkey = _station_key(cov.get("from_name"))
        tkey = _station_key(cov.get("to_name"))
        if (
            cov_kind != "intercity"
            and _same_day(cov)
            and (
                (fkey, tkey) in dropped_pairs
                or _matches_removed(cov.get("from_name"))
                or _matches_removed(cov.get("to_name"))
                or _matches_bridge(cov.get("from_name"), cov.get("to_name"))
            )
        ):
            continue
        kept_cov.append(cov)
    draft["transport_coverage"] = kept_cov

    if removed_list:
        still_used_elsewhere: set[str] = set()
        for d_idx, day in enumerate(draft.get("days") or []):
            if d_idx == affected_day_index or not isinstance(day, dict):
                continue
            for item in day.get("items") or []:
                if isinstance(item, dict) and str(item.get("title") or "").strip():
                    still_used_elsewhere.add(str(item["title"]).strip())

        kept_places: list[dict[str, Any]] = []
        for place in draft.get("map_places") or []:
            if not isinstance(place, dict):
                continue
            pname = str(place.get("name") or "")
            if _matches_removed(pname):
                d_indexes = [
                    d for d in (place.get("day_indexes") or [])
                    if isinstance(d, int) and d != affected_day_index
                ]
                still_other = bool(d_indexes) or any(
                    place_name_matches(pname, other) or place_name_matches(other, pname)
                    for other in still_used_elsewhere
                )
                if not still_other:
                    continue
                updated_place = dict(place)
                updated_place["day_indexes"] = d_indexes
                kept_places.append(updated_place)
            else:
                kept_places.append(place)
        draft["map_places"] = kept_places


def _fmt_hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _fmt_slot(start_min: int, end_min: int) -> str:
    return f"{_fmt_hhmm(start_min)}-{_fmt_hhmm(end_min)}"


def _is_place_bearing_item(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    kind = str(item.get("kind") or "").lower()
    if kind in {"transport", "rail", "train", "flight", "rest"}:
        return False
    title = str(item.get("title") or "")
    if kind == "meal" and ("自选" in title or "就近" in title):
        return False
    return bool(title.strip())


def _adjacent_place_titles(items: list[dict[str, Any]], index: int) -> tuple[str | None, str | None]:
    prev_title = next(
        (str(items[i].get("title") or "") for i in range(index - 1, -1, -1) if _is_place_bearing_item(items[i])),
        None,
    )
    next_title = next(
        (str(items[i].get("title") or "") for i in range(index + 1, len(items)) if _is_place_bearing_item(items[i])),
        None,
    )
    return prev_title, next_title


def _apply_sight_patch(draft: dict[str, Any], op: dict[str, Any]) -> bool:
    days = draft.get("days") or []
    day_idx = int(op["day_index"])
    if not (0 <= day_idx < len(days)) or not isinstance(days[day_idx], dict):
        return False
    day = days[day_idx]
    items = day.get("items")
    if not isinstance(items, list):
        return False

    op_name = op["op"]
    if op_name == "replace":
        item_idx = int(op["item_index"])
        if not (0 <= item_idx < len(items)) or not isinstance(items[item_idx], dict):
            return False
        new_place = op["new_place"]
        new_kind = op["item_kind"]
        dup_cross_days: list[tuple[int, int, str]] = []
        for d2, day2 in enumerate(days):
            if not isinstance(day2, dict):
                continue
            for i2, it2 in enumerate(day2.get("items") or []):
                if d2 == day_idx and i2 == item_idx:
                    continue
                if not _is_editable_day_item(it2):
                    continue
                t2 = str(it2.get("title") or "").strip()
                if not t2:
                    continue
                if any(_places_refer_to_same_venue(cand, new_place) for cand in _item_place_candidates(it2, t2)):
                    if d2 == day_idx:
                        return False
                    dup_cross_days.append((d2, i2, t2))

        for d2, i2, dup_title in reversed(dup_cross_days):
            items2 = days[d2].get("items")
            if not isinstance(items2, list):
                continue
            remaining2 = [
                it
                for idx2, it in enumerate(items2)
                if idx2 != i2
                and isinstance(it, dict)
                and str(it.get("kind") or "").lower() in {"attraction", "sightseeing", "activity"}
            ]
            if new_kind != "meal" and not remaining2:
                return False
            items2.pop(i2)
            if isinstance(days[d2].get("sights"), list):
                days[d2]["sights"] = [
                    s
                    for s in days[d2]["sights"]
                    if not (isinstance(s, dict) and place_name_matches(str(s.get("name") or ""), dup_title))
                ]
            _drop_removed_place_artifacts(
                draft,
                removed_places={dup_title},
                affected_day_index=d2,
            )
            note = f"已将「{new_place}」调整至第{day_idx + 1}天并移除第{d2 + 1}天重复安排，避免跨天重复游览。"
            if isinstance(draft.get("unconfirmed"), list) and note not in draft["unconfirmed"]:
                draft["unconfirmed"].append(note)

        item = items[item_idx]
        old_title = str(item.get("title") or "")
        item["title"] = new_place
        item["kind"] = new_kind
        item.pop("geo", None)
        item.pop("place_ids", None)
        item["source"] = {"kind": "inference"}
        old_tips = str(item.get("tips") or "")
        if old_title and old_title in old_tips:
            item["tips"] = (
                f"已替换为「{new_place}」，具体菜品与人均消费现场按需选择。"
                if new_kind == "meal"
                else f"游览{new_place}，建议提前确认开放时间。"
            )
        if isinstance(day.get("sights"), list):
            for s in day["sights"]:
                if isinstance(s, dict) and place_name_matches(str(s.get("name") or ""), old_title):
                    s["name"] = new_place
        _drop_removed_place_artifacts(
            draft,
            removed_places={old_title},
            affected_day_index=day_idx,
        )
        return True

    if op_name == "remove":
        item_idx = int(op["item_index"])
        if not (0 <= item_idx < len(items)) or not isinstance(items[item_idx], dict):
            return False
        remaining_sights = [
            it
            for idx, it in enumerate(items)
            if idx != item_idx
            and isinstance(it, dict)
            and str(it.get("kind") or "").lower() in {"attraction", "sightseeing", "activity"}
        ]
        if not remaining_sights:
            return False
        old_title = str(items[item_idx].get("title") or "")
        items.pop(item_idx)
        if isinstance(day.get("sights"), list):
            day["sights"] = [
                s
                for s in day["sights"]
                if not (isinstance(s, dict) and place_name_matches(str(s.get("name") or ""), old_title))
            ]
        _drop_removed_place_artifacts(
            draft,
            removed_places={old_title},
            affected_day_index=day_idx,
        )
        note = f"已按要求取消「{op['old_place'] or old_title}」，不另行替换其他景点。"
        if isinstance(draft.get("unconfirmed"), list) and note not in draft["unconfirmed"]:
            draft["unconfirmed"].append(note)
        return True

    if op_name == "add":
        new_place = op["new_place"]
        new_kind = op["item_kind"]
        existing_pool = items if new_kind == "meal" else [
            it
            for d_obj in days
            if isinstance(d_obj, dict)
            for it in (d_obj.get("items") or [])
        ]
        if any(
            isinstance(it, dict)
            and _is_editable_day_item(it)
            and any(
                _places_refer_to_same_venue(cand, new_place)
                for cand in _item_place_candidates(it, str(it.get("title") or "").strip())
            )
            and (
                str(it.get("kind") or "").lower() == new_kind
                or (new_kind != "meal" and str(it.get("kind") or "").lower() != "meal")
            )
            for it in existing_pool
        ):
            return False
        if new_kind == "meal":
            placeholder_idx = next(
                (
                    idx
                    for idx, it in enumerate(items)
                    if isinstance(it, dict)
                    and it.get("kind") == "meal"
                    and (
                        "自选" in str(it.get("title") or "")
                        or "就近" in str(it.get("title") or "")
                        or "推荐" in str(it.get("title") or "")
                    )
                ),
                None,
            )
            if placeholder_idx is not None:
                prev_stop, next_stop = _adjacent_place_titles(items, placeholder_idx)
                target_item = items[placeholder_idx]
                target_item["title"] = new_place
                target_item["kind"] = "meal"
                target_item.pop("geo", None)
                target_item.pop("place_ids", None)
                target_item["source"] = {"kind": "inference"}
                target_item["tips"] = f"已安排在「{new_place}」用餐，具体菜品与人均消费现场自选。"
                if prev_stop and next_stop:
                    _drop_removed_place_artifacts(
                        draft,
                        removed_places=set(),
                        affected_day_index=day_idx,
                        bridged_pair=(prev_stop, next_stop),
                    )
                return True

        timed = []
        for idx, it in enumerate(items):
            if not isinstance(it, dict):
                continue
            rng = parse_time_range(str(it.get("time_slot") or ""))
            if rng is not None:
                timed.append((rng[0], rng[1], idx))
        timed.sort()

        inserted_idx = len(items)
        new_slot = ""
        new_dur = 60
        if timed:
            # Prefer finding a >= 80min free gap between afternoon or mid-day items.
            for (_s1, e1, idx1), (s2, _e2, _idx2) in pairwise(timed):
                if s2 - e1 >= 80:
                    start_m = e1 + 15
                    end_m = min(start_m + 60, s2 - 15)
                    if end_m - start_m >= 45:
                        new_slot = _fmt_slot(start_m, end_m)
                        new_dur = end_m - start_m
                        inserted_idx = idx1 + 1
                        break

        if not new_slot and timed:
            # Otherwise split the longest flexible sight/activity without moving any neighbor.
            split_candidates = [
                (e - s, s, e, idx)
                for s, e, idx in timed
                if isinstance(items[idx], dict)
                and str(items[idx].get("kind") or "").lower() in {"attraction", "sightseeing", "activity"}
                and not items[idx].get("fixed_time")
                and (e - s) >= 120
            ]
            if split_candidates:
                split_candidates.sort(reverse=True)
                _span, host_s, host_e, host_idx = split_candidates[0]
                host_new_end = host_e - 65
                host_item = items[host_idx]
                host_item["time_slot"] = _fmt_slot(host_s, host_new_end)
                host_item["duration_min"] = host_new_end - host_s
                new_start = host_e - 55
                new_slot = _fmt_slot(new_start, host_e)
                new_dur = host_e - new_start
                inserted_idx = host_idx + 1
            else:
                _last_s, last_e, last_idx = timed[-1]
                has_trailing_rail = any(
                    isinstance(items[i], dict)
                    and str(items[i].get("kind") or "").lower() in {"rail", "train", "flight", "transport"}
                    for i in range(last_idx, len(items))
                )
                if not has_trailing_rail and last_e + 85 <= 21 * 60 + 30:
                    new_start = last_e + 15
                    new_end = new_start + 60
                    new_slot = _fmt_slot(new_start, new_end)
                    new_dur = 60
                    inserted_idx = last_idx + 1
                else:
                    return False

        new_item: dict[str, Any] = {
            "title": new_place,
            "kind": new_kind,
            "time_slot": new_slot,
            "duration_min": new_dur,
            "tips": (
                f"已安排体验「{new_place}」，消费明细现场按需选择。"
                if new_kind == "meal"
                else f"游览{new_place}，建议结合当日节奏合理安排停留时长。"
            ),
            "source": {"kind": "inference"},
        }
        items.insert(inserted_idx, new_item)
        if new_kind != "meal" and isinstance(day.get("sights"), list):
            day["sights"].append({"name": new_place, "tips": new_item["tips"]})
        prev_stop, next_stop = _adjacent_place_titles(items, inserted_idx)
        if prev_stop and next_stop:
            _drop_removed_place_artifacts(
                draft,
                removed_places=set(),
                affected_day_index=day_idx,
                bridged_pair=(prev_stop, next_stop),
            )
        return True

    return False


def _parse_delta_minutes(raw: str) -> int | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if re.fullmatch(r"半\s*个?\s*小时", text):
        return 30
    m_cn = re.fullmatch(r"([一二两三四])\s*个?\s*小时\s*(半)?", text)
    if m_cn:
        hrs = _CN_NUMS.get(m_cn.group(1), 0)
        mins = hrs * 60 + (30 if m_cn.group(2) else 0)
        return mins if 10 <= mins <= 240 else None
    m_hr = re.fullmatch(r"(\d+(?:\.\d+)?)\s*个?\s*小时", text)
    if m_hr:
        mins = round(float(m_hr.group(1)) * 60)
        return mins if 10 <= mins <= 240 else None
    m_min = re.fullmatch(r"(\d{1,3})\s*(?:分钟|分)", text)
    if m_min:
        mins = int(m_min.group(1))
        return mins if 10 <= mins <= 240 else None
    return None


def parse_itinerary_micro_patch_ops(
    supplement: str,
    previous_itinerary: dict[str, Any] | None,
    reply_to: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Parse deterministic time-shift, day-swap, or concrete lodging-area edits."""
    if not isinstance(previous_itinerary, dict):
        return None
    days = previous_itinerary.get("days")
    if not isinstance(days, list) or not days:
        return None

    stripped = strip_chat_mentions(supplement or "").strip()
    clean = _NEGATED_CLAUSE_RE.sub(" ", stripped).strip()
    if not clean:
        return None
    if re.search(
        r"改成?单程|改为单程|不要返程|不需要返程|改成?往返|改为往返"
        r"|改天数|(?:多玩|少玩)\s*[一二两三四五六七八九十几\d]+\s*天"
        r"|换(?:个)?城市|重新规划|全部重做|每日最多|每天最多|每天只安排",
        clean,
    ):
        return None

    explicit_day = _parse_explicit_day_index(clean, len(days))
    if explicit_day == -1:
        return None

    clauses = [part.strip() for part in re.split(r"[，,。；;！？!\n]+", clean) if part.strip()]

    # 0. Pasted booking confirmation lock (12306 rail SMS, flight, or hotel confirmation)
    if re.search(r"锁定|已订|已购|已预订|导入|12306|订单|航班|机票|机场", clean):
        booking = parse_booking_lock_text(clean)
        if booking is not None:
            target_day = explicit_day if explicit_day is not None else 0
            if booking["kind"] == "stay" and explicit_day is None:
                stay_day = next(
                    (
                        d_idx
                        for d_idx, day in enumerate(days)
                        if isinstance(day, dict) and any(_is_stay_item(it) for it in (day.get("items") or []))
                    ),
                    None,
                )
                if stay_day is not None:
                    target_day = stay_day
            return {
                "op": "booking_lock",
                "booking": booking,
                "day_index": target_day if booking["kind"] == "stay" else explicit_day,
            }

    # 0.55 Emergency replan from current clock time: 现在14:00，第1天从现在开始重排
    if re.search(
        r"从现在开始(?:重排|调整)?|应急重排|剩余行程重排|顺延重排|现在.{0,12}(?:重排|顺延)|(?:耽误|晚点|堵车).{0,20}(?:重排|从现在|顺延)",
        clean,
    ):
        from agent.itinerary.emergency_replan import parse_clock_minutes

        clock_min = parse_clock_minutes(clean)
        current_time = _fmt_hhmm(clock_min) if clock_min is not None else "13:00"
        skip_titles: list[str] = []
        for clause in clauses:
            m_skip = re.search(r"(?:跳过|取消|不去|略过|删掉|去掉)\s*([^，,。；;!！]+)", clause)
            if m_skip:
                for token in re.split(r"[、和与跟/]+", m_skip.group(1).strip()):
                    cleaned_tok = _clean_venue_name(token) or token.strip()
                    if cleaned_tok:
                        skip_titles.append(cleaned_tok)
        return {
            "op": "replan_from_now",
            "day_index": explicit_day if explicit_day is not None else 0,
            "current_time": current_time,
            "skip_titles": skip_titles,
            "reason": clean[:80],
        }

    # 0.5 Day coordinate-based route optimization: 第1天顺路重排 / 按距离优化景点顺序
    if re.search(r"顺路重排|顺路优化|按距离重排|按路线重排|减少绕路|优化.{0,6}顺序", clean):
        return {
            "op": "route_optimize",
            "day_index": explicit_day if explicit_day is not None else 0,
        }

    # 1. Multi-day swap: 第1天和第2天互换 / 对调第2天与第1天
    for clause in clauses:
        if len(days) < 2:
            break
        m_swap = re.search(
            r"(?:第\s*(?P<d1>\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*(?P<d1e>\d{1,2}))"
            r".{0,12}?(?:和|与|跟|同)\s*"
            r"(?:第\s*(?P<d2>\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*(?P<d2e>\d{1,2}))"
            r".{0,12}?(?:互换|对调|调换)",
            clause,
            re.IGNORECASE,
        ) or re.search(
            r"(?:互换|对调|调换).{0,8}?"
            r"(?:第\s*(?P<d1>\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*(?P<d1e>\d{1,2}))"
            r".{0,12}?(?:和|与|跟|同)\s*"
            r"(?:第\s*(?P<d2>\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*(?P<d2e>\d{1,2}))",
            clause,
            re.IGNORECASE,
        )
        if not m_swap:
            continue
        raw1 = m_swap.group("d1") or m_swap.group("d1e") or ""
        raw2 = m_swap.group("d2") or m_swap.group("d2e") or ""
        idx1 = (int(raw1) - 1) if raw1.isdigit() else ((_parse_cn_day(raw1) or 0) - 1)
        idx2 = (int(raw2) - 1) if raw2.isdigit() else ((_parse_cn_day(raw2) or 0) - 1)
        if 0 <= idx1 < len(days) and 0 <= idx2 < len(days) and idx1 != idx2:
            return {"op": "day_swap", "day_a": min(idx1, idx2), "day_b": max(idx1, idx2)}

    # 1.5 Same-day item reorder (drag & drop within a day):
    #     第1天调整顺序：把A移到B前面 / 把A移到B后面
    for clause in clauses:
        if re.search(r"返程|去程|高铁|动车|车次|火车|航班|酒店|住宿", clause):
            continue
        m_reorder = re.match(
            r"^(?:(?:第\s*(?P<d>\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*(?P<de>\d{1,2}))(?:的)?\s*)?"
            r"(?:调整顺序[：:]\s*)?(?:把|将)\s*(?P<src>.+?)\s*(?:移到|挪到|调到|放到|排到)\s*"
            r"(?P<dst>.+?)\s*(?:的)?(?P<pos>前面|之前|前|后面|之后|后)\s*(?:吧|啊|了|呢)?$",
            clause,
            re.IGNORECASE,
        )
        if not m_reorder:
            continue
        raw_d = m_reorder.group("d") or m_reorder.group("de") or ""
        pref_day = (
            ((int(raw_d) - 1) if raw_d.isdigit() else ((_parse_cn_day(raw_d) or 0) - 1))
            if raw_d
            else explicit_day
        )
        if pref_day is not None and not (0 <= pref_day < len(days)):
            continue
        src_cand = _clean_venue_name(m_reorder.group("src")) or m_reorder.group("src").strip("「」『』“”\"' ")
        dst_cand = _clean_venue_name(m_reorder.group("dst")) or m_reorder.group("dst").strip("「」『』“”\"' ")
        m_src = _find_matching_day_item(days, src_cand, preferred_day_index=pref_day)
        if m_src is None:
            continue
        m_dst = _find_matching_day_item(days, dst_cand, preferred_day_index=m_src[0])
        if m_dst is None or m_src[0] != m_dst[0] or m_src[1] == m_dst[1]:
            continue
        day_items = days[m_src[0]].get("items") or []
        if (
            _is_anchored_item(day_items[m_src[1]])
            or _is_stay_item(day_items[m_src[1]])
            or _is_anchored_item(day_items[m_dst[1]])
            or _is_stay_item(day_items[m_dst[1]])
        ):
            continue
        pos_word = m_reorder.group("pos")
        return {
            "op": "item_reorder",
            "day_index": m_src[0],
            "from_index": m_src[1],
            "to_index": m_dst[1],
            "position": "before" if pos_word in {"前面", "之前", "前"} else "after",
            "target_title": m_src[2],
            "anchor_title": m_dst[2],
        }

    # 1.6 Cross-day item move (drag & drop across days): 把第1天的A移到第2天
    if len(days) >= 2:
        for clause in clauses:
            if re.search(r"返程|去程|高铁|动车|车次|火车|航班|酒店|住宿", clause):
                continue
            m_move = re.match(
                r"^(?:把|将)\s*(?:(?:第\s*(?P<d1>\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*(?P<d1e>\d{1,2}))(?:的)?\s*)?"
                r"(?P<title>.+?)\s*(?:移到|挪到|调到|改到|放到|排到|调整到)\s*"
                r"(?:第\s*(?P<d2>\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*(?P<d2e>\d{1,2}))\s*(?:去|游玩|游览|吧|啊|了|呢)?$",
                clause,
                re.IGNORECASE,
            )
            if not m_move:
                continue
            raw_d1 = m_move.group("d1") or m_move.group("d1e") or ""
            raw_d2 = m_move.group("d2") or m_move.group("d2e") or ""
            from_hint = (
                ((int(raw_d1) - 1) if raw_d1.isdigit() else ((_parse_cn_day(raw_d1) or 0) - 1))
                if raw_d1
                else None
            )
            to_day = (int(raw_d2) - 1) if raw_d2.isdigit() else ((_parse_cn_day(raw_d2) or 0) - 1)
            if not (0 <= to_day < len(days)):
                continue
            if from_hint is not None and not (0 <= from_hint < len(days)):
                continue
            cand = _clean_venue_name(m_move.group("title")) or m_move.group("title").strip("「」『』“”\"' ")
            matched = _find_matching_day_item(days, cand, preferred_day_index=from_hint)
            if matched is None:
                continue
            src_day, item_idx, matched_title = matched
            if src_day == to_day:
                continue
            src_items = days[src_day].get("items") or []
            if _is_anchored_item(src_items[item_idx]) or _is_stay_item(src_items[item_idx]):
                continue
            return {
                "op": "item_move_day",
                "from_day": src_day,
                "item_index": item_idx,
                "to_day": to_day,
                "target_title": matched_title,
            }

    # 2. Lodging area refinement: 住宿改到观前街附近 / 酒店换到平江路周边
    if not re.search(r"推荐|有哪些|对比|查酒店|搜酒店|不住|不要住|取消住|不需要住", clean):
        for clause in clauses:
            m_lodge = re.match(
                r"^(?:(?:第\s*(?:\d{1,2}|[一二两三四五六七八九十]{1,3})\s*天|Day\s*\d{1,2})(?:的)?\s*)?"
                r"(?:(?:把|将)?\s*(?:住宿(?:区域|片区|位置)?|酒店(?:位置|区域|片区)?)\s*"
                r"(?:改到|换到|改为|改成|换为|换成|调到|调整为|定在|安排在)"
                r"|(?:改住|换住|酒店换到|酒店改到|换个?地方住(?:到|在)?))\s*(.+)$",
                clause,
                re.IGNORECASE,
            )
            if not m_lodge:
                continue
            area = m_lodge.group(1).strip("「」『』“”\"'()（），,。；;！？! \t")
            area = re.sub(r"(?:吧|啊|了|呢)+$", "", area).strip()
            if not (2 <= len(area) <= 24) or re.search(r"这里|那里|好一点|便宜", area):
                continue
            found_stay: tuple[int, int, str] | None = None
            day_order = (
                [explicit_day]
                if explicit_day is not None and 0 <= explicit_day < len(days)
                else list(range(len(days)))
            )
            for d_idx in day_order:
                day = days[d_idx]
                if not isinstance(day, dict):
                    continue
                for i_idx, item in enumerate(day.get("items") or []):
                    if _is_stay_item(item):
                        found_stay = (d_idx, i_idx, str(item.get("title") or ""))
                        break
                if found_stay is not None:
                    break
            if found_stay is not None or len(days) >= 2:
                target_day = (
                    found_stay[0]
                    if found_stay is not None
                    else (explicit_day if explicit_day is not None else max(0, len(days) - 2))
                )
                return {
                    "op": "lodging_area",
                    "day_index": target_day,
                    "item_index": found_stay[1] if found_stay is not None else None,
                    "old_title": found_stay[2] if found_stay is not None else "",
                    "new_area": area,
                }

    # 3. Deterministic time-slot / duration shift
    if re.search(r"返程|去程|高铁|动车|车次|列车|火车|航班|车站", clean):
        return None
    for clause in clauses:
        m_clock = re.match(
            r"^(?P<prefix>.*?)\s*(?P<verb>延长到|推迟到|延后到|改到|调整到)\s*"
            r"(?P<hh>\d{1,2})[:：](?P<mm>\d{2})\s*(?:吧|啊|了|呢)?$",
            clause,
        )
        m_rel = None if m_clock else re.match(
            r"^(?P<prefix>.*?)\s*(?P<verb>多玩|延长|加长|延后|推迟|晚一点|少玩|缩短|提前|早一点)\s*"
            r"(?P<amt>半\s*个?\s*小时|(?:\d+|一|二|两|三|四)\s*个?\s*小时(?:\s*半)?|\d{1,3}\s*(?:分钟|分))\s*(?:吧|啊|了|呢)?$",
            clause,
        )
        if not m_clock and not m_rel:
            continue

        prefix = (m_clock or m_rel).group("prefix").strip()
        verb = (m_clock or m_rel).group("verb")
        prefix_clean = _DAY_PREFIX_RE.sub("", prefix).strip()
        prefix_clean = re.sub(r"^(?:把|将|原本的|原来的)\s*", "", prefix_clean).strip()
        prefix_clean = re.sub(r"(?:的)?(?:游玩|游览|参观|活动)?(?:时间|时长)$", "", prefix_clean).strip()

        day_idx_clause = _parse_explicit_day_index(prefix, len(days))
        if day_idx_clause == -1:
            return None
        pref_day = day_idx_clause if day_idx_clause is not None else explicit_day

        scope = "item"
        item_idx: int | None = None
        target_title = ""
        target_day = pref_day if pref_day is not None else 0

        if prefix_clean in {"上午", "上午整体", "上午行程", "上午行程整体", "上午日程", "上午安排", "早上", "早间"}:
            scope = "morning"
        elif prefix_clean in {"下午", "下午整体", "下午行程", "下午行程整体", "下午日程", "下午安排"}:
            scope = "afternoon"
        elif prefix_clean in {"整体", "全天", "当天", "当日", "行程", "日程", "行程整体", "日程整体", "全部"} or (
            not prefix_clean and day_idx_clause is not None
        ):
            scope = "day"
        else:
            cand = _clean_venue_name(prefix_clean) or prefix_clean
            matched = _find_matching_day_item(days, cand, preferred_day_index=pref_day) if cand else None
            if matched is None and isinstance(reply_to, dict) and reply_to.get("item_label"):
                matched = _find_matching_day_item(
                    days, str(reply_to["item_label"]), preferred_day_index=pref_day
                )
            if matched is None:
                continue
            target_day, item_idx, target_title = matched
            if item_idx is not None and _is_anchored_item(days[target_day]["items"][item_idx]):
                return None

        if m_clock is not None:
            if scope != "item" or item_idx is None:
                continue
            hh, mm = int(m_clock.group("hh")), int(m_clock.group("mm"))
            if not (6 <= hh <= 22 and 0 <= mm < 60):
                continue
            target_clock = hh * 60 + mm
            rng = parse_time_range(str(days[target_day]["items"][item_idx].get("time_slot") or ""))
            if rng is None:
                continue
            old_s, old_e = rng
            if verb == "延长到":
                delta_min = target_clock - old_e
                if not (10 <= delta_min <= 240):
                    return None
                mode = "extend"
            else:
                delta_min = target_clock - old_s
                if not (10 <= abs(delta_min) <= 240):
                    return None
                mode = "shift"
            return {
                "op": "time_shift",
                "mode": mode,
                "day_index": target_day,
                "item_index": item_idx,
                "scope": scope,
                "delta_min": delta_min,
                "target_title": target_title,
            }

        mag = _parse_delta_minutes(m_rel.group("amt"))
        if mag is None:
            continue
        if verb in {"多玩", "延长", "加长"}:
            if scope != "item" or item_idx is None:
                continue
            mode, delta_min = "extend", mag
        elif verb in {"少玩", "缩短"}:
            if scope != "item" or item_idx is None:
                continue
            mode, delta_min = "shorten", -mag
        elif verb in {"推迟", "延后", "晚一点"}:
            mode, delta_min = "shift", mag
        else:
            mode, delta_min = "shift", -mag
        return {
            "op": "time_shift",
            "mode": mode,
            "day_index": target_day,
            "item_index": item_idx,
            "scope": scope,
            "delta_min": delta_min,
            "target_title": target_title,
        }

    return None


def _day_hard_bounds(draft: dict[str, Any], day_index: int) -> tuple[int, int]:
    min_bound = 6 * 60
    max_bound = 22 * 60 + 30
    days = draft.get("days") or []
    total_days = len(days)
    day_cities, _ = itinerary_cities(draft)
    raw_day_city = day_cities[day_index] if 0 <= day_index < len(day_cities) else ""
    day_city_key = _station_key(raw_day_city)
    req = draft.get("request_summary") if isinstance(draft.get("request_summary"), dict) else {}
    origin_key = _station_key(req.get("origin"))
    dest_key = _station_key(req.get("destination"))
    transport = [leg for leg in (draft.get("transport") or []) if isinstance(leg, dict)]
    local_legs = [
        leg
        for leg in transport
        if not _is_intercity_leg(leg) and (leg.get("day_index") == day_index or (leg.get("day_index") is None and total_days == 1))
    ]
    intercity_legs = [leg for leg in transport if _is_intercity_leg(leg)]
    for idx, leg in enumerate(intercity_legs):
        leg_day = leg.get("day_index")
        if leg_day is None:
            leg_day = 0 if idx == 0 else max(0, total_days - 1)
        if leg_day != day_index:
            continue
        rng = parse_time_range(str(leg.get("departure_window") or ""))
        if rng is None:
            continue
        arr_buffer = 35 if _is_rail_leg(leg) else 50
        dep_buffer = 40 if _is_rail_leg(leg) else 75
        from_key = _station_key(leg.get("from_name") or leg.get("from_city"))
        to_key = _station_key(leg.get("to_name") or leg.get("to_city"))
        direction = str(leg.get("direction") or "").strip().lower()
        is_arrival: bool | None = None
        if day_city_key:
            to_matches = day_city_key in to_key or to_key in day_city_key
            from_matches = day_city_key in from_key or from_key in day_city_key
            if to_matches and not from_matches:
                is_arrival = True
            elif from_matches and not to_matches:
                is_arrival = False
        if is_arrival is None:
            if direction == "outbound":
                is_arrival = True
            elif direction in {"return", "returning"} or (
                total_days >= 2 and day_index == total_days - 1 and (
                    not origin_key or not to_key or origin_key in to_key
                )
            ):
                is_arrival = False
            elif day_index == 0 and (
                not dest_key or not to_key or dest_key in to_key
            ):
                is_arrival = True
            else:
                is_arrival = idx == 0
        if is_arrival:
            arr_transit = max(
                (int(l.get("duration_min") or 0) for l in local_legs if _station_key(l.get("from_name")) == to_key),
                default=0,
            )
            min_bound = max(min_bound, rng[1] + max(arr_buffer, arr_transit + 10 if arr_transit else 0))
        else:
            ret_transit = max(
                (int(l.get("duration_min") or 0) for l in local_legs if _station_key(l.get("to_name")) == from_key),
                default=0,
            )
            max_bound = min(max_bound, rng[0] - max(dep_buffer, ret_transit + 15 if ret_transit else 0))
    return min_bound, max_bound


def _pair_required_gap(draft: dict[str, Any], day_index: int, first: dict[str, Any], second: dict[str, Any]) -> int:
    k1 = _station_key(first.get("title"))
    k2 = _station_key(second.get("title"))
    days_cnt = len(draft.get("days") or [])
    if k1 and k2:
        for leg in draft.get("transport") or []:
            if not isinstance(leg, dict) or _is_rail_leg(leg):
                continue
            d_val = leg.get("day_index")
            if d_val != day_index and not (d_val is None and days_cnt == 1):
                continue
            if _station_key(leg.get("from_name")) == k1 and _station_key(leg.get("to_name")) == k2:
                dur = int(leg.get("duration_min") or 0)
                if dur > 0:
                    return max(15, dur + 10)
    return 15


def _commit_timed_slots(items: list[dict[str, Any]], slots_by_idx: dict[int, tuple[int, int]]) -> None:
    for idx, (s_min, e_min) in slots_by_idx.items():
        items[idx]["time_slot"] = _fmt_slot(s_min, e_min)
        items[idx]["duration_min"] = e_min - s_min


def _apply_micro_patch(draft: dict[str, Any], op: dict[str, Any]) -> bool:
    days = draft.get("days") or []
    op_name = op.get("op")

    if op_name == "time_shift":
        day_idx = int(op["day_index"])
        if not (0 <= day_idx < len(days)) or not isinstance(days[day_idx], dict):
            return False
        items = days[day_idx].get("items")
        if not isinstance(items, list) or not items:
            return False

        timed_rows: list[tuple[int, int, int, bool]] = []
        for idx, it in enumerate(items):
            if not isinstance(it, dict):
                continue
            rng = parse_time_range(str(it.get("time_slot") or ""))
            if rng is not None:
                timed_rows.append((idx, rng[0], rng[1], _is_anchored_item(it) or _is_stay_item(it)))
        if not timed_rows:
            return False

        timed_rows.sort(key=lambda r: (r[1], r[0]))
        ordered_indices = [r[0] for r in timed_rows]
        anchored_set = {r[0] for r in timed_rows if r[3]}
        spans: dict[int, tuple[int, int]] = {r[0]: (r[1], r[2]) for r in timed_rows}
        req_gaps: dict[tuple[int, int], int] = {
            (i1, i2): _pair_required_gap(draft, day_idx, items[i1], items[i2])
            for i1, i2 in pairwise(ordered_indices)
        }

        scope = op["scope"]
        delta = int(op["delta_min"])
        target_indices: list[int]
        if scope == "item" and op.get("item_index") is not None:
            target_idx = int(op["item_index"])
            if target_idx not in spans or target_idx in anchored_set:
                return False
            target_indices = [target_idx]
        elif scope == "morning":
            target_indices = [idx for idx in ordered_indices if idx not in anchored_set and spans[idx][0] < 12 * 60]
        elif scope == "afternoon":
            target_indices = [idx for idx in ordered_indices if idx not in anchored_set and spans[idx][0] >= 12 * 60]
        else:
            target_indices = [idx for idx in ordered_indices if idx not in anchored_set]
        if not target_indices:
            return False

        mode = op["mode"]
        if mode in {"extend", "shorten"}:
            t_idx = target_indices[0]
            s_min, e_min = spans[t_idx]
            new_e = e_min + delta
            if new_e - s_min < 30:
                return False
            spans[t_idx] = (s_min, new_e)
        else:
            for t_idx in target_indices:
                s_min, e_min = spans[t_idx]
                spans[t_idx] = (s_min + delta, e_min + delta)

        # Cascade forward overlaps cleanly on subsequent editable items.
        first_pos = min(ordered_indices.index(t_idx) for t_idx in target_indices)
        for pos in range(max(0, first_pos), len(ordered_indices) - 1):
            cur_i = ordered_indices[pos]
            nxt_i = ordered_indices[pos + 1]
            cur_end = spans[cur_i][1]
            nxt_s, nxt_e = spans[nxt_i]
            needed_gap = req_gaps.get((cur_i, nxt_i), 15)
            if nxt_s < cur_end + needed_gap:
                if nxt_i in anchored_set:
                    return False
                dur_n = nxt_e - nxt_s
                spans[nxt_i] = (cur_end + needed_gap, cur_end + needed_gap + dur_n)

        min_b, max_b = _day_hard_bounds(draft, day_idx)
        for cur_i, nxt_i in pairwise(ordered_indices):
            needed_gap = req_gaps.get((cur_i, nxt_i), 15)
            if spans[nxt_i][0] < spans[cur_i][1] + needed_gap:
                return False
        for idx, (s_min, e_min) in spans.items():
            if idx in anchored_set:
                continue
            if s_min < min_b or e_min > max_b:
                return False
            for anc_idx in anchored_set:
                a_s, a_e = spans[anc_idx]
                if min(e_min, a_e) > max(s_min, a_s):
                    return False

        _commit_timed_slots(items, {idx: spans[idx] for idx in spans if idx not in anchored_set})
        return True

    if op_name == "day_swap":
        d_a, d_b = int(op["day_a"]), int(op["day_b"])
        if not (0 <= d_a < len(days) and 0 <= d_b < len(days)) or d_a == d_b:
            return False
        day_a, day_b = days[d_a], days[d_b]
        if not isinstance(day_a, dict) or not isinstance(day_b, dict):
            return False
        items_a = list(day_a.get("items") or [])
        items_b = list(day_b.get("items") or [])
        keep_a = [deepcopy(it) for it in items_a if _is_anchored_item(it) or _is_stay_item(it)]
        swap_a = [deepcopy(it) for it in items_a if isinstance(it, dict) and not (_is_anchored_item(it) or _is_stay_item(it))]
        keep_b = [deepcopy(it) for it in items_b if _is_anchored_item(it) or _is_stay_item(it)]
        swap_b = [deepcopy(it) for it in items_b if isinstance(it, dict) and not (_is_anchored_item(it) or _is_stay_item(it))]
        if not swap_a or not swap_b:
            return False

        def _fit_day(anchored: list[dict[str, Any]], incoming: list[dict[str, Any]], bounds: tuple[int, int]) -> list[dict[str, Any]] | None:
            min_b, max_b = bounds
            timed_inc = []
            for idx, it in enumerate(incoming):
                rng = parse_time_range(str(it.get("time_slot") or ""))
                if rng is not None:
                    timed_inc.append((idx, rng[0], rng[1]))
            if timed_inc:
                earliest = min(r[1] for r in timed_inc)
                latest = max(r[2] for r in timed_inc)
                shift = 0
                if earliest < min_b:
                    shift = min_b - earliest
                elif latest > max_b:
                    shift = max_b - latest
                if shift:
                    for idx, s_min, e_min in timed_inc:
                        if s_min + shift < min_b or e_min + shift > max_b:
                            return None
                        incoming[idx]["time_slot"] = _fmt_slot(s_min + shift, e_min + shift)
            combined = anchored + incoming
            anc_spans = [
                rng for it in anchored
                if (rng := parse_time_range(str(it.get("time_slot") or ""))) is not None
            ]
            for it in incoming:
                rng = parse_time_range(str(it.get("time_slot") or ""))
                if rng is None:
                    continue
                if rng[0] < min_b or rng[1] > max_b:
                    return None
                for a_s, a_e in anc_spans:
                    if min(rng[1], a_e) > max(rng[0], a_s):
                        return None
            combined.sort(key=lambda it: (parse_time_range(str(it.get("time_slot") or "")) or (9999, 9999))[0])
            return combined

        new_items_a = _fit_day(keep_a, swap_b, _day_hard_bounds(draft, d_a))
        new_items_b = _fit_day(keep_b, swap_a, _day_hard_bounds(draft, d_b))
        if new_items_a is None or new_items_b is None:
            return False

        day_a["items"] = new_items_a
        day_b["items"] = new_items_b
        if isinstance(day_a.get("sights"), list) or isinstance(day_b.get("sights"), list):
            sights_a = deepcopy(day_a.get("sights") if isinstance(day_a.get("sights"), list) else [])
            sights_b = deepcopy(day_b.get("sights") if isinstance(day_b.get("sights"), list) else [])
            day_a["sights"] = sights_b
            day_b["sights"] = sights_a

        for place in draft.get("map_places") or []:
            if not isinstance(place, dict):
                continue
            pname = str(place.get("name") or "")
            if pname.endswith("站") or "机场" in pname or "航站楼" in pname:
                continue
            flipped = []
            for d_val in place.get("day_indexes") or []:
                if d_val == d_a:
                    flipped.append(d_b)
                elif d_val == d_b:
                    flipped.append(d_a)
                else:
                    flipped.append(d_val)
            if flipped:
                place["day_indexes"] = list(dict.fromkeys(flipped))

        draft["transport"] = [
            leg for leg in (draft.get("transport") or [])
            if isinstance(leg, dict) and (_is_intercity_leg(leg) or leg.get("day_index") not in {d_a, d_b})
        ]
        if isinstance(draft.get("transport_coverage"), list):
            draft["transport_coverage"] = [
                cov for cov in draft["transport_coverage"]
                if isinstance(cov, dict)
                and (str(cov.get("kind") or "") == "intercity" or cov.get("day_index") not in {d_a, d_b})
            ]
        return True

    if op_name == "item_reorder":
        day_idx = int(op["day_index"])
        from_idx = int(op["from_index"])
        to_idx = int(op["to_index"])
        position = str(op.get("position") or "before")
        if not (0 <= day_idx < len(days)) or not isinstance(days[day_idx], dict):
            return False
        items = days[day_idx].get("items")
        if not isinstance(items, list) or not (0 <= from_idx < len(items)) or not (0 <= to_idx < len(items)):
            return False
        editable_indices = [
            idx
            for idx, it in enumerate(items)
            if isinstance(it, dict) and not _is_anchored_item(it) and not _is_stay_item(it)
        ]
        if from_idx not in editable_indices or to_idx not in editable_indices or len(editable_indices) < 2:
            return False
        reordered_order = [idx for idx in editable_indices if idx != from_idx]
        anchor_pos = reordered_order.index(to_idx)
        insert_pos = anchor_pos if position == "before" else anchor_pos + 1
        reordered_order.insert(insert_pos, from_idx)
        if reordered_order == editable_indices:
            return False

        orig_slots = [parse_time_range(str(items[idx].get("time_slot") or "")) for idx in editable_indices]
        anchored_spans = [
            rng
            for it in items
            if (_is_anchored_item(it) or _is_stay_item(it))
            and (rng := parse_time_range(str(it.get("time_slot") or ""))) is not None
        ]
        min_b, max_b = _day_hard_bounds(draft, day_idx)

        cloned = [deepcopy(items[idx]) for idx in reordered_order]
        if all(slot is not None for slot in orig_slots):
            slot_tuples = [slot for slot in orig_slots if slot is not None]
            durations: list[int] = []
            for item_idx in reordered_order:
                rng = parse_time_range(str(items[item_idx].get("time_slot") or ""))
                raw_dur = items[item_idx].get("duration_min")
                dur = (rng[1] - rng[0]) if rng is not None else (int(raw_dur) if isinstance(raw_dur, int) and raw_dur > 0 else 90)
                durations.append(max(30, dur))
            gaps = [max(15, slot_tuples[i + 1][0] - slot_tuples[i][1]) for i in range(len(slot_tuples) - 1)]

            cursor = max(min_b, slot_tuples[0][0])
            new_slots: list[tuple[int, int]] = []
            fits = True
            for i, dur in enumerate(durations):
                for a_s, a_e in sorted(anchored_spans):
                    if min(cursor + dur, a_e) > max(cursor, a_s):
                        cursor = max(cursor, a_e + 15)
                if cursor + dur > max_b:
                    fits = False
                    break
                new_slots.append((cursor, cursor + dur))
                if i < len(gaps):
                    cursor = cursor + dur + gaps[i]
            if not fits:
                # Fall back to placing reordered items into the existing time windows when fixed anchors prevent duration shifts.
                new_slots = slot_tuples
            for item_obj, (s_m, e_m) in zip(cloned, new_slots, strict=True):
                item_obj["time_slot"] = _fmt_slot(s_m, e_m)
                item_obj["duration_min"] = e_m - s_m

        for target_idx, new_item in zip(editable_indices, cloned, strict=True):
            items[target_idx] = new_item

        day = days[day_idx]
        if isinstance(day.get("sights"), list):
            ordered_titles = [str(items[pos].get("title") or "") for pos in editable_indices]
            day["sights"].sort(
                key=lambda s: next(
                    (
                        idx
                        for idx, title in enumerate(ordered_titles)
                        if isinstance(s, dict)
                        and (
                            place_name_matches(str(s.get("name") or ""), title)
                            or place_name_matches(title, str(s.get("name") or ""))
                        )
                    ),
                    999,
                )
            )
        draft["transport"] = [
            leg
            for leg in (draft.get("transport") or [])
            if isinstance(leg, dict)
            and (_is_intercity_leg(leg) or (leg.get("day_index") != day_idx and not (leg.get("day_index") is None and len(days) == 1)))
        ]
        if isinstance(draft.get("transport_coverage"), list):
            draft["transport_coverage"] = [
                cov
                for cov in draft["transport_coverage"]
                if isinstance(cov, dict)
                and (str(cov.get("kind") or "") == "intercity" or (cov.get("day_index") != day_idx and not (cov.get("day_index") is None and len(days) == 1)))
            ]
        return True

    if op_name == "item_move_day":
        from_day = int(op["from_day"])
        item_idx = int(op["item_index"])
        to_day = int(op["to_day"])
        if (
            not (0 <= from_day < len(days))
            or not (0 <= to_day < len(days))
            or from_day == to_day
            or not isinstance(days[from_day], dict)
            or not isinstance(days[to_day], dict)
        ):
            return False
        src_items = days[from_day].get("items")
        dst_items = days[to_day].setdefault("items", [])
        if not isinstance(src_items, list) or not isinstance(dst_items, list) or not (0 <= item_idx < len(src_items)):
            return False
        if _is_anchored_item(src_items[item_idx]) or _is_stay_item(src_items[item_idx]):
            return False
        remaining_editable = [
            it
            for idx, it in enumerate(src_items)
            if idx != item_idx and _is_editable_day_item(it)
        ]
        if not remaining_editable:
            return False

        moved_item = deepcopy(src_items[item_idx])
        moved_title = str(moved_item.get("title") or "")
        moved_key = _station_key(moved_title)
        if any(
            isinstance(it, dict)
            and (
                _station_key(it.get("title")) == moved_key
                or place_name_matches(str(it.get("title") or ""), moved_title)
            )
            for it in dst_items
        ):
            return False

        old_rng = parse_time_range(str(moved_item.get("time_slot") or ""))
        raw_dur = moved_item.get("duration_min")
        dur = (
            (old_rng[1] - old_rng[0])
            if old_rng is not None
            else (int(raw_dur) if isinstance(raw_dur, int) and 30 <= raw_dur <= 240 else 90)
        )
        dur = max(45, min(180, dur))

        min_b, max_b = _day_hard_bounds(draft, to_day)
        timed = []
        for idx, it in enumerate(dst_items):
            if not isinstance(it, dict):
                continue
            rng = parse_time_range(str(it.get("time_slot") or ""))
            if rng is not None:
                timed.append((rng[0], rng[1], idx))
        timed.sort()

        inserted_idx = len(dst_items)
        new_slot = ""
        new_dur = dur
        if timed:
            for (_s1, e1, idx1), (s2, _e2, _idx2) in pairwise(timed):
                if s2 - e1 >= 75:
                    start_m = max(min_b, e1 + 15)
                    end_m = min(max_b, start_m + dur, s2 - 15)
                    if end_m - start_m >= 45:
                        new_slot = _fmt_slot(start_m, end_m)
                        new_dur = end_m - start_m
                        inserted_idx = idx1 + 1
                        break
        if not new_slot and timed:
            non_anchor_timed = [
                (s, e, idx)
                for s, e, idx in timed
                if isinstance(dst_items[idx], dict) and not _is_anchored_item(dst_items[idx]) and not _is_stay_item(dst_items[idx])
            ]
            if non_anchor_timed:
                _ls, last_e, last_idx = non_anchor_timed[-1]
                next_timed = [t for t in timed if t[0] >= last_e]
                ceiling = min(max_b, 21 * 60 + 30)
                if next_timed:
                    ceiling = min(ceiling, next_timed[0][0] - 15)
                if last_e + 15 + 45 <= ceiling:
                    start_m = max(min_b, last_e + 15)
                    end_m = min(start_m + dur, ceiling)
                    new_slot = _fmt_slot(start_m, end_m)
                    new_dur = end_m - start_m
                    inserted_idx = last_idx + 1
        if not new_slot and timed:
            split_candidates = [
                (e - s, s, e, idx)
                for s, e, idx in timed
                if isinstance(dst_items[idx], dict)
                and _is_editable_day_item(dst_items[idx])
                and not _is_anchored_item(dst_items[idx])
                and (e - s) >= 120
            ]
            if split_candidates:
                split_candidates.sort(reverse=True)
                _span, host_s, host_e, host_idx = split_candidates[0]
                host_new_end = host_e - 65
                host_item = dst_items[host_idx]
                host_item["time_slot"] = _fmt_slot(host_s, host_new_end)
                host_item["duration_min"] = host_new_end - host_s
                start_m = host_e - 55
                new_slot = _fmt_slot(start_m, host_e)
                new_dur = host_e - start_m
                inserted_idx = host_idx + 1
            else:
                return False
        elif not new_slot:
            start_m = max(min_b, 9 * 60)
            end_m = min(max_b, start_m + dur)
            if end_m - start_m < 45:
                return False
            new_slot = _fmt_slot(start_m, end_m)
            new_dur = end_m - start_m

        src_items.pop(item_idx)
        moved_item["time_slot"] = new_slot
        moved_item["duration_min"] = new_dur
        dst_items.insert(inserted_idx, moved_item)

        src_sights = days[from_day].get("sights")
        moved_sight = None
        if isinstance(src_sights, list):
            kept_src_sights = []
            for s in src_sights:
                if (
                    moved_sight is None
                    and isinstance(s, dict)
                    and place_name_matches(str(s.get("name") or ""), moved_title)
                ):
                    moved_sight = s
                else:
                    kept_src_sights.append(s)
            days[from_day]["sights"] = kept_src_sights
        if str(moved_item.get("kind") or "").lower() != "meal" and isinstance(days[to_day].get("sights"), list):
            days[to_day]["sights"].append(
                moved_sight or {"name": moved_title, "tips": str(moved_item.get("tips") or "")}
            )

        for place in draft.get("map_places") or []:
            if not isinstance(place, dict):
                continue
            pname = str(place.get("name") or "")
            if pname and (
                _station_key(pname) == moved_key
                or place_name_matches(pname, moved_title)
                or place_name_matches(moved_title, pname)
            ):
                updated_days = [
                    (to_day if d_val == from_day else d_val)
                    for d_val in (place.get("day_indexes") or [])
                    if isinstance(d_val, int)
                ]
                if to_day not in updated_days:
                    updated_days.append(to_day)
                place["day_indexes"] = list(dict.fromkeys(updated_days))

        draft["transport"] = [
            leg
            for leg in (draft.get("transport") or [])
            if isinstance(leg, dict) and (_is_intercity_leg(leg) or leg.get("day_index") not in {from_day, to_day})
        ]
        if isinstance(draft.get("transport_coverage"), list):
            draft["transport_coverage"] = [
                cov
                for cov in draft["transport_coverage"]
                if isinstance(cov, dict)
                and (str(cov.get("kind") or "") == "intercity" or cov.get("day_index") not in {from_day, to_day})
            ]
        return True

    if op_name == "lodging_area":
        day_idx = int(op["day_index"])
        new_area = str(op["new_area"]).strip()
        if not (0 <= day_idx < len(days)) or not isinstance(days[day_idx], dict) or not new_area:
            return False
        items = days[day_idx].setdefault("items", [])
        if new_area.endswith(("酒店", "民宿", "客栈", "宾馆")):
            new_title = new_area
        elif new_area.endswith(("附近", "周边", "一带", "商圈", "区域")):
            new_title = f"入住{new_area}酒店"
        else:
            new_title = f"入住{new_area}附近酒店"

        tips = f"已调整住宿至{new_area}，建议优先选择近地铁站点，实际房态与价格以预订平台为准。"
        item_idx = op.get("item_index")
        old_title = str(op.get("old_title") or "")
        if item_idx is not None and 0 <= int(item_idx) < len(items) and isinstance(items[int(item_idx)], dict):
            stay_item = items[int(item_idx)]
            stay_item["title"] = new_title
            stay_item.pop("geo", None)
            stay_item.pop("place_ids", None)
            stay_item["source"] = {"kind": "inference"}
            stay_item["tips"] = tips
            if old_title:
                _drop_removed_place_artifacts(
                    draft,
                    removed_places={old_title},
                    affected_day_index=day_idx,
                )
        else:
            items.append({
                "title": new_title,
                "kind": "stay",
                "time_slot": "19:30-20:30",
                "duration_min": 60,
                "tips": tips,
                "source": {"kind": "inference"},
            })

        if isinstance(draft.get("unconfirmed"), list):
            area_phrase = (
                new_area
                if new_area.endswith(("一带", "附近", "周边", "商圈", "区域", "酒店", "民宿"))
                else f"{new_area}一带"
            )
            updated_unconfirmed: list[str] = []
            replaced_note = False
            for note in draft["unconfirmed"]:
                if isinstance(note, str) and "住宿酒店尚未预订" in note:
                    updated_unconfirmed.append(
                        f"住宿酒店尚未预订，已按最新要求优先考虑{area_phrase}；实际房态、房型与房价以预订平台实时查询为准。"
                    )
                    replaced_note = True
                else:
                    updated_unconfirmed.append(note)
            if not replaced_note:
                updated_unconfirmed.append(
                    f"住宿酒店尚未预订，已按最新要求优先考虑{area_phrase}；实际房态、房型与房价以预订平台实时查询为准。"
                )
            draft["unconfirmed"] = updated_unconfirmed
        return True

    if op_name == "replan_from_now":
        from agent.itinerary.emergency_replan import replan_day_from_now

        res = replan_day_from_now(
            draft,
            day_index=int(op.get("day_index") or 0),
            current_time=str(op.get("current_time") or "") or None,
            skip_titles=list(op.get("skip_titles") or []),
            reason=str(op.get("reason") or ""),
        )
        if not res.get("changed"):
            return False
        draft.clear()
        draft.update(res["itinerary"])
        return True

    if op_name == "route_optimize":
        day_idx = int(op["day_index"])
        if not (0 <= day_idx < len(days)) or not isinstance(days[day_idx], dict):
            return False
        day = days[day_idx]
        items = day.get("items")
        if not isinstance(items, list) or len(items) < 2:
            return False

        map_places = [p for p in (draft.get("map_places") or []) if isinstance(p, dict)]

        def _extract_coord(raw: Any) -> tuple[float, float] | None:
            if isinstance(raw, dict):
                lng, lat = raw.get("lng"), raw.get("lat")
                if isinstance(lng, (int, float)) and isinstance(lat, (int, float)):
                    return float(lng), float(lat)
            elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
                if isinstance(raw[0], (int, float)) and isinstance(raw[1], (int, float)):
                    return float(raw[0]), float(raw[1])
            return None

        def _coord_for_name(name: str) -> tuple[float, float] | None:
            for p in map_places:
                pname = str(p.get("name") or "")
                if pname and (pname == name or place_name_matches(name, pname) or place_name_matches(pname, name)):
                    c = _extract_coord(p.get("geo"))
                    if c is not None:
                        return c
            return None

        def _haversine_km(c1: tuple[float, float], c2: tuple[float, float]) -> float:
            lon1, lat1, lon2, lat2 = map(math.radians, (c1[0], c1[1], c2[0], c2[1]))
            dlon, dlat = lon2 - lon1, lat2 - lat1
            a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
            return 6371.0 * 2.0 * math.asin(min(1.0, math.sqrt(a)))

        sight_indices: list[int] = []
        sight_coords: list[tuple[float, float]] = []
        for idx, it in enumerate(items):
            if not isinstance(it, dict) or _is_anchored_item(it) or _is_stay_item(it):
                continue
            kind = str(it.get("kind") or "").strip().casefold()
            if kind not in {"attraction", "sightseeing", "activity", "visit", "sight", "景点", "游览", "参观"}:
                continue
            coord = _extract_coord(it.get("geo")) or _coord_for_name(str(it.get("title") or ""))
            if coord is not None:
                sight_indices.append(idx)
                sight_coords.append(coord)

        if len(sight_indices) < 2:
            return False

        anchor_coord: tuple[float, float] | None = None
        if day_idx == 0:
            inbound_station = next(
                (
                    str(leg.get("to_name") or "")
                    for leg in (draft.get("transport") or [])
                    if isinstance(leg, dict) and _is_intercity_leg(leg) and int(leg.get("day_index") or 0) == 0
                ),
                "",
            )
            if inbound_station:
                anchor_coord = _coord_for_name(inbound_station)
        if anchor_coord is None and len(sight_indices) < 3:
            return False

        n = len(sight_indices)

        def _path_dist(order: tuple[int, ...] | list[int]) -> float:
            total = _haversine_km(anchor_coord, sight_coords[order[0]]) if anchor_coord is not None else 0.0
            for p_i, p_j in pairwise(order):
                total += _haversine_km(sight_coords[p_i], sight_coords[p_j])
            return total

        if n <= 7:
            best_order = min(permutations(range(n)), key=_path_dist)
        else:
            remaining = set(range(n))
            start_i = min(remaining, key=lambda i: _haversine_km(anchor_coord, sight_coords[i])) if anchor_coord else 0
            route = [start_i]
            remaining.remove(start_i)
            while remaining:
                last_c = sight_coords[route[-1]]
                nxt = min(remaining, key=lambda i: _haversine_km(last_c, sight_coords[i]))
                route.append(nxt)
                remaining.remove(nxt)
            best_order = tuple(route)

        orig_order = tuple(range(n))
        if best_order != orig_order and _path_dist(best_order) + 0.02 < _path_dist(orig_order):
            orig_ranges = [parse_time_range(str(items[pos].get("time_slot") or "")) for pos in sight_indices]
            saved_payloads = []
            for idx_pos, pos in enumerate(sight_indices):
                entry = {
                    k: deepcopy(items[pos][k])
                    for k in ("title", "kind", "tips", "source", "geo", "place_ids", "duration_min")
                    if k in items[pos]
                }
                orig_dur = items[pos].get("duration_min")
                rng = orig_ranges[idx_pos]
                if isinstance(orig_dur, int) and orig_dur > 0:
                    entry["_dur"] = orig_dur
                elif rng is not None and rng[1] > rng[0]:
                    entry["_dur"] = rng[1] - rng[0]
                saved_payloads.append(entry)

            for slot_pos, src_rank in zip(sight_indices, best_order):
                target_item = items[slot_pos]
                for key in ("geo", "place_ids"):
                    target_item.pop(key, None)
                payload_copy = {k: v for k, v in saved_payloads[src_rank].items() if k != "_dur"}
                moved_dur = saved_payloads[src_rank].get("_dur")
                target_item.update(payload_copy)
                if isinstance(moved_dur, int) and moved_dur > 0:
                    target_item["duration_min"] = moved_dur

            run_start = 0
            while run_start < len(sight_indices):
                run_end = run_start
                while (
                    run_end + 1 < len(sight_indices)
                    and sight_indices[run_end + 1] == sight_indices[run_end] + 1
                ):
                    run_end += 1
                first_rng = orig_ranges[run_start]
                if first_rng is not None:
                    hard_min, hard_max = _day_hard_bounds(draft, day_idx)
                    window_start = max(first_rng[0], hard_min) if first_rng[0] >= hard_min else first_rng[0]
                    window_end = min(23 * 60 + 59, hard_max)
                    after_idx = sight_indices[run_end] + 1
                    if after_idx < len(items):
                        next_rng = parse_time_range(str(items[after_idx].get("time_slot") or ""))
                        if next_rng is not None:
                            last_orig = orig_ranges[run_end]
                            post_gap = (
                                max(0, next_rng[0] - last_orig[1])
                                if last_orig is not None and next_rng[0] >= last_orig[1]
                                else 0
                            )
                            window_end = min(window_end, next_rng[0] - post_gap)

                    run_count = run_end - run_start + 1
                    durs: list[int] = []
                    gaps: list[int] = []
                    for j in range(run_start, run_end + 1):
                        slot_item = items[sight_indices[j]]
                        moved_dur = slot_item.get("duration_min")
                        if not isinstance(moved_dur, int) or moved_dur <= 0:
                            slot_rng = orig_ranges[j]
                            moved_dur = (slot_rng[1] - slot_rng[0]) if slot_rng is not None else 60
                        durs.append(max(20, moved_dur))
                        if j + 1 <= run_end:
                            gap = (
                                max(0, orig_ranges[j + 1][0] - orig_ranges[j][1])
                                if orig_ranges[j] is not None and orig_ranges[j + 1] is not None
                                else 15
                            )
                            gaps.append(gap)

                    avail = max(0, window_end - window_start)
                    if avail >= 20 * run_count:
                        overflow = sum(durs) + sum(gaps) - avail
                        if overflow > 0 and sum(gaps) > 0:
                            reduce_gap = min(overflow, sum(gaps))
                            total_gaps = sum(gaps)
                            rem = reduce_gap
                            for gi in range(len(gaps)):
                                cut = min(gaps[gi], round(gaps[gi] * reduce_gap / total_gaps))
                                gaps[gi] -= cut
                                rem -= cut
                            for gi in range(len(gaps)):
                                if rem <= 0:
                                    break
                                extra = min(rem, gaps[gi])
                                gaps[gi] -= extra
                                rem -= extra
                        target_dur_budget = avail - sum(gaps)
                        if sum(durs) > target_dur_budget:
                            total_dur = max(1, sum(durs))
                            scaled = [
                                max(20, int(d * target_dur_budget / total_dur))
                                for d in durs
                            ]
                            excess = sum(scaled) - target_dur_budget
                            for si in range(len(scaled)):
                                if excess <= 0:
                                    break
                                room = scaled[si] - 20
                                if room > 0:
                                    take = min(room, excess)
                                    scaled[si] -= take
                                    excess -= take
                            durs = scaled

                        cursor = window_start
                        for k_idx, j in enumerate(range(run_start, run_end + 1)):
                            slot_pos = sight_indices[j]
                            slot_item = items[slot_pos]
                            end_min = min(window_end, cursor + durs[k_idx])
                            if end_min > cursor:
                                slot_item["time_slot"] = (
                                    f"{cursor // 60:02d}:{cursor % 60:02d}-{end_min // 60:02d}:{end_min % 60:02d}"
                                )
                                slot_item["duration_min"] = end_min - cursor
                            if k_idx < len(gaps):
                                cursor = end_min + gaps[k_idx]
                    else:
                        for j in range(run_start, run_end + 1):
                            slot_rng = orig_ranges[j]
                            slot_item = items[sight_indices[j]]
                            if slot_rng is not None and slot_rng[1] > slot_rng[0]:
                                slot_item["time_slot"] = (
                                    f"{slot_rng[0] // 60:02d}:{slot_rng[0] % 60:02d}-"
                                    f"{slot_rng[1] // 60:02d}:{slot_rng[1] % 60:02d}"
                                )
                                slot_item["duration_min"] = slot_rng[1] - slot_rng[0]
                run_start = run_end + 1
            if isinstance(day.get("sights"), list):
                reordered_titles = [str(items[pos].get("title") or "") for pos in sight_indices]
                day["sights"].sort(
                    key=lambda s: next(
                        (
                            idx
                            for idx, title in enumerate(reordered_titles)
                            if isinstance(s, dict)
                            and (
                                place_name_matches(str(s.get("name") or ""), title)
                                or place_name_matches(title, str(s.get("name") or ""))
                            )
                        ),
                        999,
                    )
                )
            draft["transport"] = [
                leg
                for leg in (draft.get("transport") or [])
                if isinstance(leg, dict)
                and (_is_intercity_leg(leg) or (leg.get("day_index") != day_idx and not (leg.get("day_index") is None and len(days) == 1)))
            ]
            if isinstance(draft.get("transport_coverage"), list):
                draft["transport_coverage"] = [
                    cov
                    for cov in draft["transport_coverage"]
                    if isinstance(cov, dict)
                    and (str(cov.get("kind") or "") == "intercity" or (cov.get("day_index") != day_idx and not (cov.get("day_index") is None and len(days) == 1)))
                ]
        return True

    if op_name == "booking_lock":
        booking = dict(op.get("booking") or {})
        b_kind = booking.get("kind")

        def _booking_duration_and_window(s_time: str, a_time: str) -> tuple[int | None, str | None, str | None]:
            if not (s_time and a_time):
                return None, s_time or None, None
            s_min = _clock_to_min(s_time)
            a_min = _clock_to_min(a_time)
            if s_min is None or a_min is None:
                return None, f"{s_time}-{a_time}", None
            if a_min > s_min:
                return a_min - s_min, f"{s_time}-{a_time}", f"{s_time}-{a_time}"
            dur = (a_min + 1440) - s_min
            end_same_day = "23:59" if s_min < 23 * 60 + 59 else s_time
            return dur, f"{s_time}-{a_time}(+1日)", f"{s_time}-{end_same_day}"

        def _prune_booking_coverage(leg_day_idx: int, old_from_name: str, old_to_name: str) -> None:
            if not isinstance(draft.get("transport_coverage"), list):
                return
            old_keys = {
                key
                for key in (_station_key(old_from_name), _station_key(old_to_name))
                if key
            }
            draft["transport_coverage"] = [
                cov
                for cov in draft["transport_coverage"]
                if not (
                    isinstance(cov, dict)
                    and cov.get("day_index") in {None, leg_day_idx}
                    and (
                        str(cov.get("kind") or "") == "intercity"
                        or _station_key(cov.get("from_name")) in old_keys
                        or _station_key(cov.get("to_name")) in old_keys
                    )
                )
            ]

        def _reconcile_booking_day_schedule(target_day_idx: int, locked_item: dict[str, Any] | None) -> None:
            if not (0 <= target_day_idx < len(days)) or not isinstance(days[target_day_idx], dict):
                return
            day_items = days[target_day_idx].get("items") or []
            day_conflicts: list[dict[str, Any]] = []

            def _booking_slot_range(raw_slot: str) -> tuple[int, int] | None:
                rng = parse_time_range(raw_slot)
                if rng is not None:
                    return rng
                stripped = raw_slot.strip()
                if not stripped:
                    return None
                if (
                    stripped == "23:59-23:59"
                    or "(+1日)" in stripped
                    or re.search(r"\d{1,2}\s*[:：]\s*\d{2}\s*[-–—至到]\s*\d{1,2}\s*[:：]\s*\d{2}", stripped)
                ):
                    start_part = re.split(r"[-–—至到]", stripped, maxsplit=1)[0]
                    s_min = _clock_to_min(start_part)
                    if s_min is not None:
                        return (s_min, 1440)
                return None

            if locked_item is not None:
                raw_locked_slot = str(locked_item.get("time_slot") or "")
                locked_rng = _booking_slot_range(raw_locked_slot)
                if locked_rng is not None:
                    hard_min, hard_max = _day_hard_bounds(draft, target_day_idx)
                    cursor = max(hard_min, locked_rng[1] + 15)
                    for idx, row in enumerate(day_items):
                        if row is locked_item or not isinstance(row, dict):
                            continue
                        raw_row_slot = str(row.get("time_slot") or "")
                        if _is_anchored_item(row):
                            rng = _booking_slot_range(raw_row_slot)
                            if rng is not None and rng[0] < locked_rng[1] and rng[1] > locked_rng[0]:
                                row_title = str(row.get("title") or "固定日程")
                                locked_title = str(locked_item.get("title") or "已锁定项目")
                                day_conflicts.append({
                                    "code": "schedule_conflict",
                                    "day_index": target_day_idx,
                                    "path": f"/days/{target_day_idx}/items/{idx}/time_slot",
                                    "message": (
                                        f"第{target_day_idx + 1}天「{locked_title}」（{raw_locked_slot}）"
                                        f"与已固定时段项目「{row_title}」（{raw_row_slot}）时间冲突，请确认取舍或调整。"
                                    ),
                                })
                            continue
                        rng = parse_time_range(raw_row_slot)
                        if rng is None:
                            continue
                        if rng[0] < locked_rng[1] + 15 and rng[1] > locked_rng[0] - 15:
                            dur = max(30, int(row.get("duration_min") or (rng[1] - rng[0])))
                            new_start = max(cursor, locked_rng[1] + 15)
                            new_end = min(hard_max, new_start + dur)
                            if new_end - new_start >= 30:
                                row["time_slot"] = _fmt_slot(new_start, new_end)
                                row["duration_min"] = new_end - new_start
                                cursor = new_end + 15
            _, rule_confs = attraction_rule_conflicts(draft)
            for conf in rule_confs:
                if str(conf.get("path") or "").startswith(f"/days/{target_day_idx}/"):
                    day_conflicts.append(conf)
            try:
                itinerary_obj = Itinerary.model_validate({"answer": draft.get("answer") or "", **draft})
                sched_confs, _ = route_schedule_check(itinerary_obj)
                for conf in sched_confs:
                    if str(conf.get("path") or "").startswith(f"/days/{target_day_idx}/") or conf.get("day_index") == target_day_idx:
                        day_conflicts.append(conf)
            except (ValidationError, TypeError, ValueError):
                pass
            if day_conflicts:
                unconfirmed = draft.setdefault("unconfirmed", [])
                advisories = draft.setdefault("advisories", [])
                for conf in day_conflicts:
                    msg = str(conf.get("message") or "").strip()
                    if msg and isinstance(unconfirmed, list) and msg not in unconfirmed:
                        unconfirmed.append(msg)
                    if isinstance(advisories, list):
                        advisories.append({
                            "code": conf.get("code") or "schedule_conflict",
                            "day_index": target_day_idx,
                            "path": conf.get("path"),
                            "message": msg,
                        })

        if b_kind == "stay":
            hotel_name = str(booking.get("hotel_name") or "").strip()
            if not hotel_name:
                return False
            day_idx = int(op.get("day_index") or 0)
            if not (0 <= day_idx < len(days)) or not isinstance(days[day_idx], dict):
                return False
            items = days[day_idx].setdefault("items", [])
            stay_idx = next((idx for idx, it in enumerate(items) if _is_stay_item(it)), None)
            has_stay_anchor = any(
                isinstance(anchor, dict) and anchor.get("day_index") == day_idx
                for anchor in (draft.get("stay_anchors") or [])
            )
            if stay_idx is None and not has_stay_anchor and len(days) < 2:
                return False
            tips = f"已按预订确认锁定入住「{hotel_name}」。"
            locked_stay: dict[str, Any] | None = None
            if stay_idx is not None:
                old_title = str(items[stay_idx].get("title") or "")
                stay_item = items[stay_idx]
                stay_item["title"] = hotel_name
                stay_item["fixed_time"] = True
                stay_item["tips"] = tips
                stay_item["source"] = {"kind": "inference", "note": f"用户已预订 {hotel_name}"}
                stay_item.pop("geo", None)
                stay_item.pop("place_ids", None)
                locked_stay = stay_item
                if old_title and old_title != hotel_name:
                    _drop_removed_place_artifacts(
                        draft, removed_places={old_title}, affected_day_index=day_idx
                    )
            else:
                locked_stay = {
                    "title": hotel_name,
                    "kind": "stay",
                    "time_slot": "19:30-20:30",
                    "duration_min": 60,
                    "fixed_time": True,
                    "tips": tips,
                    "source": {"kind": "inference", "note": f"用户已预订 {hotel_name}"},
                }
                items.append(locked_stay)
            for anchor in draft.get("stay_anchors") or []:
                if isinstance(anchor, dict) and anchor.get("day_index") == day_idx:
                    old_anchor_title = str(anchor.get("title") or "")
                    anchor["title"] = hotel_name
                    anchor["place_ids"] = []
                    anchor["geo"] = None
                    anchor["source"] = {"kind": "inference", "note": f"用户已预订 {hotel_name}"}
                    if old_anchor_title and old_anchor_title != hotel_name:
                        _drop_removed_place_artifacts(
                            draft, removed_places={old_anchor_title}, affected_day_index=day_idx
                        )
            _reconcile_booking_day_schedule(day_idx, locked_stay)
            return True

        if b_kind == "rail":
            transport = draft.get("transport") or []
            rail_indices = [idx for idx, leg in enumerate(transport) if isinstance(leg, dict) and _is_rail_leg(leg)]
            if not rail_indices:
                return False
            train_code = str(booking.get("train_code") or "").upper()
            from_st = str(booking.get("from_station") or "")
            to_st = str(booking.get("to_station") or "")
            s_time = str(booking.get("start_time") or "")
            a_time = str(booking.get("arrive_time") or "")
            seat = str(booking.get("seat") or "二等座")
            t_date = str(booking.get("travel_date") or "")

            target_idx: int | None = None
            explicit_dir = op.get("day_index")
            if explicit_dir == 0:
                target_idx = rail_indices[0]
            elif explicit_dir is not None and explicit_dir > 0 and len(rail_indices) >= 2:
                target_idx = rail_indices[-1]
            elif from_st or to_st:
                dest_key = _station_key((draft.get("request_summary") or {}).get("destination"))
                orig_key = _station_key((draft.get("request_summary") or {}).get("origin"))
                if (from_st and dest_key and dest_key in _station_key(from_st)) or (
                    to_st and orig_key and orig_key in _station_key(to_st)
                ):
                    target_idx = rail_indices[-1]
                elif (from_st and orig_key and orig_key in _station_key(from_st)) or (
                    to_st and dest_key and dest_key in _station_key(to_st)
                ):
                    target_idx = rail_indices[0]
            if target_idx is None:
                if s_time:
                    hh = int(s_time.split(":", 1)[0])
                    target_idx = rail_indices[0] if (hh < 13 or len(rail_indices) == 1) else rail_indices[-1]
                else:
                    target_idx = rail_indices[0]

            leg = transport[target_idx]
            old_from = str(leg.get("from_name") or "")
            old_to = str(leg.get("to_name") or "")
            if from_st:
                leg["from_name"] = from_st
            if to_st:
                leg["to_name"] = to_st
            dur_min, dep_win, item_slot = _booking_duration_and_window(s_time, a_time)
            if dep_win:
                leg["departure_window"] = dep_win
            if dur_min is not None:
                leg["duration_min"] = dur_min
            explicit_fare = booking.get("fare_cny") if booking.get("fare_cny") is not None else booking.get("price_cny")
            if (
                isinstance(explicit_fare, (int, float))
                and not isinstance(explicit_fare, bool)
                and math.isfinite(float(explicit_fare))
                and float(explicit_fare) >= 0
            ):
                leg["fare_cny"] = float(explicit_fare)
            else:
                leg["fare_cny"] = None
            leg["status"] = "verified"
            leg["route_steps"] = []
            leg["alternatives"] = []
            leg_day = int(leg.get("day_index") if isinstance(leg.get("day_index"), int) else (0 if target_idx == rail_indices[0] else len(days) - 1))
            date_label = t_date or str(days[leg_day].get("date") or "")
            leg["summary"] = f"{train_code}次（已购锁定），{date_label}，{dep_win or ''}，{seat}".strip("，")
            leg["source"] = {"kind": "inference", "note": f"用户已购车次 {train_code}"}

            removed_out = {old_to} if target_idx == rail_indices[0] and to_st and _station_key(old_to) != _station_key(to_st) else set()
            removed_ret = {old_from} if target_idx != rail_indices[0] and from_st and _station_key(old_from) != _station_key(from_st) else set()
            _drop_removed_station_artifacts(
                draft,
                removed_outbound_stations=removed_out,
                removed_return_stations=removed_ret,
            )
            _prune_booking_coverage(leg_day, old_from, old_to)

            locked_rail_item: dict[str, Any] | None = None
            for item in days[leg_day].get("items") or []:
                if isinstance(item, dict) and str(item.get("kind") or "").lower() in {"rail", "train", "transport"}:
                    item_title = str(item.get("title") or "")
                    if (_station_key(old_from) and _station_key(old_from) in _station_key(item_title)) or (
                        _station_key(old_to) and _station_key(old_to) in _station_key(item_title)
                    ):
                        item["title"] = f"高铁 {train_code}（{leg.get('from_name', '')}→{leg.get('to_name', '')}）"
                        if item_slot:
                            item["time_slot"] = item_slot
                            slot_rng = parse_time_range(item_slot)
                            if slot_rng is not None:
                                item["duration_min"] = slot_rng[1] - slot_rng[0]
                            else:
                                item["duration_min"] = dur_min if dur_min is not None else 1
                        item["fixed_time"] = True
                        item["source"] = {"kind": "inference", "note": f"用户已购车次 {train_code}"}
                        locked_rail_item = item
            _reconcile_booking_day_schedule(leg_day, locked_rail_item)
            return True

        if b_kind == "flight":
            transport = draft.get("transport") or []
            intercity_indices = [
                idx
                for idx, leg in enumerate(transport)
                if isinstance(leg, dict)
                and (
                    str(leg.get("mode") or "").lower() in {"flight", "plane", "air"}
                    or _is_rail_leg(leg)
                )
            ]
            flight_no = str(booking.get("flight_no") or "").upper()
            from_ap = str(booking.get("from_airport") or "")
            to_ap = str(booking.get("to_airport") or "")
            s_time = str(booking.get("start_time") or "")
            a_time = str(booking.get("arrive_time") or "")
            cabin = str(booking.get("cabin") or "经济舱")
            t_date = str(booking.get("travel_date") or "")
            dur_min, dep_win, item_slot = _booking_duration_and_window(s_time, a_time)
            explicit_fare = booking.get("fare_cny") if booking.get("fare_cny") is not None else booking.get("price_cny")
            fare_val = (
                float(explicit_fare)
                if isinstance(explicit_fare, (int, float))
                and not isinstance(explicit_fare, bool)
                and math.isfinite(float(explicit_fare))
                and float(explicit_fare) >= 0
                else None
            )
            if not intercity_indices:
                leg_day = int(op.get("day_index") if op.get("day_index") is not None else 0)
                date_label = t_date or str((days[leg_day].get("date") if 0 <= leg_day < len(days) else "") or "")
                new_leg: dict[str, Any] = {
                    "mode": "flight",
                    "day_index": leg_day,
                    "from_name": from_ap or str((draft.get("request_summary") or {}).get("origin") or "出发机场"),
                    "to_name": to_ap or str((draft.get("request_summary") or {}).get("destination") or "到达机场"),
                    "departure_window": dep_win or None,
                    "fare_cny": fare_val,
                    "status": "verified",
                    "summary": f"{flight_no}航班（已购锁定），{date_label}，{dep_win or ''}，{cabin}".strip("，"),
                    "source": {"kind": "inference", "note": f"用户已购航班 {flight_no}"},
                }
                if dur_min is not None:
                    new_leg["duration_min"] = dur_min
                transport.append(new_leg)
                draft["transport"] = transport
                _prune_booking_coverage(leg_day, new_leg["from_name"], new_leg["to_name"])
                _reconcile_booking_day_schedule(leg_day, None)
                return True
            target_idx = intercity_indices[0]
            explicit_dir = op.get("day_index")
            if explicit_dir is not None and explicit_dir > 0 and len(intercity_indices) >= 2:
                target_idx = intercity_indices[-1]
            elif s_time and len(intercity_indices) >= 2:
                hh = int(s_time.split(":", 1)[0])
                target_idx = intercity_indices[0] if hh < 13 else intercity_indices[-1]
            leg = transport[target_idx]
            old_from = str(leg.get("from_name") or "")
            old_to = str(leg.get("to_name") or "")
            leg["mode"] = "flight"
            if from_ap:
                leg["from_name"] = from_ap
            if to_ap:
                leg["to_name"] = to_ap
            if dep_win:
                leg["departure_window"] = dep_win
            if dur_min is not None:
                leg["duration_min"] = dur_min
            leg["fare_cny"] = fare_val
            leg["status"] = "verified"
            leg["route_steps"] = []
            leg["alternatives"] = []
            leg_day = int(leg.get("day_index") if isinstance(leg.get("day_index"), int) else (0 if target_idx == intercity_indices[0] else len(days) - 1))
            date_label = t_date or str(days[leg_day].get("date") or "")
            leg["summary"] = f"{flight_no}航班（已购锁定），{date_label}，{dep_win or ''}，{cabin}".strip("，")
            leg["source"] = {"kind": "inference", "note": f"用户已购航班 {flight_no}"}
            removed_out = {old_to} if target_idx == intercity_indices[0] and to_ap and _station_key(old_to) != _station_key(to_ap) else set()
            removed_ret = {old_from} if target_idx != intercity_indices[0] and from_ap and _station_key(old_from) != _station_key(from_ap) else set()
            _drop_removed_station_artifacts(
                draft,
                removed_outbound_stations=removed_out,
                removed_return_stations=removed_ret,
            )
            _prune_booking_coverage(leg_day, old_from, old_to)
            locked_flight_item: dict[str, Any] | None = None
            for item in days[leg_day].get("items") or []:
                if isinstance(item, dict) and str(item.get("kind") or "").lower() in {"rail", "train", "flight", "transport"}:
                    item["kind"] = "flight"
                    item["title"] = f"航班 {flight_no}（{leg.get('from_name', '')}→{leg.get('to_name', '')}）"
                    if item_slot:
                        item["time_slot"] = item_slot
                        slot_rng = parse_time_range(item_slot)
                        if slot_rng is not None:
                            item["duration_min"] = slot_rng[1] - slot_rng[0]
                        else:
                            item["duration_min"] = dur_min if dur_min is not None else 1
                    item["fixed_time"] = True
                    item["source"] = {"kind": "inference", "note": f"用户已购航班 {flight_no}"}
                    locked_flight_item = item
                    break
            _reconcile_booking_day_schedule(leg_day, locked_flight_item)
            return True

    return False


def _leg_seat(leg: dict[str, Any] | None) -> str | None:
    if not isinstance(leg, dict):
        return None
    blob = f"{leg.get('summary') or ''} {leg.get('mode') or ''}"
    for seat in ("二等座", "一等座", "商务座", "特等座", "硬卧", "软卧", "硬座", "无座"):
        if seat in blob:
            return seat
    return None


def _requested_seat_for_patch(supplement: str, query: str) -> str | None:
    from agent.itinerary.rail_preparation import _parse_requested_rail_seat

    return _parse_requested_rail_seat([str(query or ""), str(supplement or "")])


def _fmt_hhmm(minutes: int) -> str:
    h, m = divmod(max(0, int(minutes)), 60)
    return f"{h:02d}:{m:02d}"


def _filter_and_order_rail_options(
    options: list[RailOption],
    *,
    explicit_codes: list[str],
    from_pref: str | None,
    to_pref: str | None,
    time_target: dict[str, int | None] | None,
    time_window: tuple[int, int] | None,
    prev_depart_min: int | None,
    min_depart_min: int | None = None,
    max_arrive_min: int | None = None,
    preferred_seat: str | None = None,
) -> list[RailOption]:
    if not options:
        return []
    pool = list(options)
    if from_pref:
        fkey = _station_key(from_pref)
        pool = [opt for opt in pool if _station_key(opt.from_station) == fkey]
    if to_pref:
        tkey = _station_key(to_pref)
        pool = [opt for opt in pool if _station_key(opt.to_station) == tkey]
    if not pool:
        return []

    if explicit_codes:
        explicit_set = {c.upper() for c in explicit_codes}
        code_matches = [opt for opt in pool if opt.train_code.upper() in explicit_set]
        return sorted(
            code_matches,
            key=lambda opt: (_seat_upgrade_tier(opt.seat, preferred_seat), opt.duration_min),
        )

    target_min: int | None = None
    if isinstance(time_target, dict) and any(v is not None for v in time_target.values()):
        earlier_than = time_target.get("earlier_than")
        later_than = time_target.get("later_than")
        target_min = time_target.get("target_min")
        strict = [
            opt
            for opt in pool
            if (earlier_than is None or opt.depart_min < earlier_than)
            and (later_than is None or opt.depart_min > later_than)
        ]
        if not strict:
            return []
        pool = strict
        if target_min is not None:
            return sorted(
                pool,
                key=lambda opt: (
                    _seat_upgrade_tier(opt.seat, preferred_seat),
                    abs(opt.depart_min - target_min),
                    opt.duration_min,
                ),
            )

    if time_window is not None:
        low_min, high_min = time_window[0] * 60, time_window[1] * 60
        in_win = [opt for opt in pool if low_min <= opt.depart_min <= high_min]
        if not in_win:
            return []
        pool = in_win

    if min_depart_min is not None:
        feasible = [opt for opt in pool if opt.depart_min >= min_depart_min]
        if feasible:
            pool = feasible
        elif time_window is None and not time_target:
            return []

    if max_arrive_min is not None:
        feasible = [opt for opt in pool if opt.arrive_min <= max_arrive_min]
        if feasible:
            pool = feasible
        elif time_window is None and not time_target:
            return []

    ref_min = target_min if target_min is not None else prev_depart_min
    if ref_min is not None:
        return sorted(
            pool,
            key=lambda opt: (
                _seat_upgrade_tier(opt.seat, preferred_seat),
                abs(opt.depart_min - ref_min),
                opt.duration_min,
            ),
        )
    return sorted(
        pool,
        key=lambda opt: (
            _seat_upgrade_tier(opt.seat, preferred_seat),
            opt.duration_min,
            opt.depart_min,
        ),
    )


def _pick_rail_option(
    options: list[RailOption],
    *,
    explicit_codes: list[str],
    from_pref: str | None,
    to_pref: str | None,
    time_target: dict[str, int | None] | None,
    time_window: tuple[int, int] | None,
    prev_depart_min: int | None,
    min_depart_min: int | None = None,
    max_arrive_min: int | None = None,
    preferred_seat: str | None = None,
) -> RailOption | None:
    ordered = _filter_and_order_rail_options(
        options,
        explicit_codes=explicit_codes,
        from_pref=from_pref,
        to_pref=to_pref,
        time_target=time_target,
        time_window=time_window,
        prev_depart_min=prev_depart_min,
        min_depart_min=min_depart_min,
        max_arrive_min=max_arrive_min,
        preferred_seat=preferred_seat,
    )
    return ordered[0] if ordered else None


def _is_station_wait_item(item: dict[str, Any]) -> bool:
    kind = str(item.get("kind") or "").lower()
    title = str(item.get("title") or "")
    return kind in {"transport", "transit", "commute"} and (
        "候车" in title or "提前到" in title or "进站" in title
    )


def _min_item_duration(kind: str) -> int:
    k = kind.lower()
    if k == "meal":
        return 30
    if k in {"rest", "break", "shopping"}:
        return 15
    return 45


def _local_station_transfer_duration(
    draft: dict[str, Any],
    *,
    day_index: int,
    station_name: str,
    direction: str,
) -> int:
    s_key = _station_key(station_name)
    for leg in draft.get("transport") or []:
        if not isinstance(leg, dict) or _is_rail_leg(leg):
            continue
        if leg.get("day_index") != day_index:
            continue
        endpoint = leg.get("to_name") if direction == "return" else leg.get("from_name")
        if _station_key(endpoint) == s_key and isinstance(leg.get("duration_min"), (int, float)):
            return max(0, int(leg["duration_min"]))
    return 30


def _fit_day_items_around_shifted_rail(
    draft: dict[str, Any],
    *,
    day_index: int,
    direction: str,
    old_leg: dict[str, Any],
    new_opt: RailOption,
) -> bool:
    """Shift/compress flexible day activities when a directional rail shift would conflict."""
    days = draft.get("days") or []
    if not (0 <= day_index < len(days)) or not isinstance(days[day_index], dict):
        return True
    items = days[day_index].get("items") or []
    old_code = _leg_train_code(old_leg)
    old_pair = f"{old_leg.get('from_name') or ''}→{old_leg.get('to_name') or ''}"

    def _is_target_rail_item(it: dict[str, Any]) -> bool:
        if not isinstance(it, dict) or str(it.get("kind") or "").lower() not in {"rail", "train", "transport"}:
            return False
        title = str(it.get("title") or "")
        tips = str(it.get("tips") or "")
        return bool(
            (old_code and (old_code in title.upper() or old_code in tips.upper()))
            or (old_pair != "→" and old_pair.replace("站", "") in title.replace("站", ""))
        )

    old_dep = _leg_depart_min(old_leg)
    old_arr = _clock_to_min((str(old_leg.get("departure_window") or "").split("-", 1)[1:] or [None])[0])
    wait_indices = [i for i, it in enumerate(items) if isinstance(it, dict) and _is_station_wait_item(it)]
    wait_pad = 10
    for wi in wait_indices:
        wrng = parse_time_range(str(items[wi].get("time_slot") or ""))
        if wrng is not None and wrng[1] > wrng[0]:
            wait_pad = max(wait_pad, min(25, wrng[1] - wrng[0]))

    station_name = new_opt.from_station if direction == "return" else new_opt.to_station
    local_dur = _local_station_transfer_duration(
        draft, day_index=day_index, station_name=station_name, direction=direction,
    )

    adjusted_any = False
    if direction == "return":
        deadline = new_opt.depart_min - wait_pad - local_dur
        pre_indices = [
            i
            for i, it in enumerate(items)
            if isinstance(it, dict)
            and not _is_target_rail_item(it)
            and i not in wait_indices
            and str(it.get("kind") or "").lower() not in {"stay", "hotel", "lodging", "rail", "flight"}
            and (rng := parse_time_range(str(it.get("time_slot") or ""))) is not None
            and (old_dep is None or rng[0] < old_dep)
        ]
        if pre_indices:
            need_adjust = any(
                (rng := parse_time_range(str(items[i].get("time_slot") or ""))) is not None and rng[1] > deadline
                for i in pre_indices
            )
            if need_adjust:
                slots: list[tuple[int, int, int, bool, int]] = []
                for idx in pre_indices:
                    it = items[idx]
                    rng = parse_time_range(str(it.get("time_slot") or ""))
                    assert rng is not None
                    s0, e0 = rng
                    kind = str(it.get("kind") or "attraction")
                    locked = is_time_locked(it)
                    slots.append((idx, s0, e0, locked, _min_item_duration(kind)))
                cursor = deadline
                new_slots: dict[int, tuple[int, int]] = {}
                for pos in range(len(slots) - 1, -1, -1):
                    idx, s0, e0, locked, min_dur = slots[pos]
                    floor_end = 480 + sum(slots[j][4] + 10 for j in range(pos))
                    if locked:
                        if e0 > cursor:
                            return False
                        new_slots[idx] = (s0, e0)
                        cursor = s0 - 10
                        continue
                    end_t = min(e0, cursor)
                    dur = e0 - s0
                    if end_t - dur < floor_end - slots[pos][4]:
                        return False
                    start_t = max(floor_end - min_dur, end_t - dur)
                    # Check earlier locked ceiling so we don't overlap prior locked items.
                    prev_locked_ends = [
                        slots[j][2] + 10 + sum(slots[k][4] + 10 for k in range(j + 1, pos))
                        for j in range(pos)
                        if slots[j][3]
                    ]
                    hard_start_floor = max([480, *prev_locked_ends])
                    start_t = max(start_t, hard_start_floor)
                    if end_t - start_t < min_dur:
                        return False
                    new_slots[idx] = (start_t, end_t)
                    cursor = start_t - 10
                for idx, (ns, ne) in new_slots.items():
                    old_rng = parse_time_range(str(items[idx].get("time_slot") or ""))
                    if old_rng != (ns, ne):
                        items[idx]["time_slot"] = f"{_fmt_hhmm(ns)}-{_fmt_hhmm(ne)}"
                        items[idx]["duration_min"] = ne - ns
                        adjusted_any = True
        for wi in wait_indices:
            w_dur = wait_pad if wait_pad >= 15 else 20
            items[wi]["time_slot"] = f"{_fmt_hhmm(new_opt.depart_min - w_dur)}-{new_opt.departure_time}"
            items[wi]["duration_min"] = w_dur
    else:
        start_floor = new_opt.arrive_min + local_dur + 10
        post_indices = [
            i
            for i, it in enumerate(items)
            if isinstance(it, dict)
            and not _is_target_rail_item(it)
            and i not in wait_indices
            and str(it.get("kind") or "").lower() not in {"stay", "hotel", "lodging", "rail", "flight"}
            and (rng := parse_time_range(str(it.get("time_slot") or ""))) is not None
            and (old_arr is None or rng[1] > old_arr)
        ]
        if post_indices:
            first_rng = parse_time_range(str(items[post_indices[0]].get("time_slot") or ""))
            if first_rng is not None and first_rng[0] < start_floor:
                cursor = start_floor
                for idx in post_indices:
                    it = items[idx]
                    rng = parse_time_range(str(it.get("time_slot") or ""))
                    if rng is None:
                        continue
                    s0, e0 = rng
                    dur = max(e0 - s0, _min_item_duration(str(it.get("kind") or "attraction")))
                    if is_time_locked(it):
                        if s0 < cursor:
                            return False
                        cursor = e0 + 10
                        continue
                    ns = max(s0, cursor)
                    ne = ns + dur
                    if ne > 21 * 60 + 30:
                        return False
                    if (ns, ne) != (s0, e0):
                        it["time_slot"] = f"{_fmt_hhmm(ns)}-{_fmt_hhmm(ne)}"
                        it["duration_min"] = ne - ns
                        adjusted_any = True
                    cursor = ne + 10

    if adjusted_any:
        # Stale local route timing on this day should be recomputed cleanly after activity shift.
        draft["transport"] = [
            leg
            for leg in (draft.get("transport") or [])
            if not (isinstance(leg, dict) and not _is_intercity_leg(leg) and leg.get("day_index") == day_index)
        ]
        draft.pop("walking_coverage", None)
        note = (
            f"已配合{new_opt.train_code}次调整第{day_index + 1}天部分弹性活动时段，"
            "确保市内交通与到站/离站衔接顺畅。"
        )
        if isinstance(draft.get("unconfirmed"), list) and note not in draft["unconfirmed"]:
            draft["unconfirmed"].append(note)
    return True


def _leg_train_code(leg: dict[str, Any]) -> str:
    blob = f"{leg.get('summary') or ''} {leg.get('mode') or ''}"
    for step in leg.get("route_steps") or []:
        if isinstance(step, dict):
            blob += f" {step.get('route_name') or ''}"
    match = _TRAIN_CODE_RE.search(blob)
    return match.group(1).upper() if match else ""


def _patch_rail_day_items(
    draft: dict[str, Any],
    *,
    day_index: int,
    old_leg: dict[str, Any],
    new_opt: RailOption,
) -> None:
    days = draft.get("days") or []
    if not (0 <= day_index < len(days)) or not isinstance(days[day_index], dict):
        return
    old_code = _leg_train_code(old_leg)
    old_pair = f"{old_leg.get('from_name') or ''}→{old_leg.get('to_name') or ''}"
    for item in days[day_index].get("items") or []:
        if not isinstance(item, dict) or item.get("kind") != "transport":
            continue
        title = str(item.get("title") or "")
        tips = str(item.get("tips") or "")
        if (old_code and (old_code in title.upper() or old_code in tips.upper())) or (
            old_pair != "→" and old_pair.replace("站", "") in title.replace("站", "")
        ):
            item["title"] = f"{new_opt.from_station}→{new_opt.to_station}"
            item["time_slot"] = f"{new_opt.departure_time}-{new_opt.arrival_time}"
            item["duration_min"] = new_opt.duration_min
            item["tips"] = (
                f"乘坐{new_opt.train_code}次（{new_opt.seat}），"
                f"{new_opt.departure_time}出发、{new_opt.arrival_time}到达，"
                f"票价 ¥{new_opt.fare_cny:g}/人。"
            )
            item["source"] = {
                "kind": "tool",
                "tool": "rail__get-tickets",
                "retrieved_at": new_opt.retrieved_at,
                "confidence": 0.95,
                "note": None,
                "evidence_id": new_opt.evidence_id,
            }


def _reconcile_patched_budget(
    draft: dict[str, Any],
    *,
    travelers: int,
    outbound_leg: dict[str, Any] | None,
    return_leg: dict[str, Any] | None,
    outbound_opt: RailOption | None,
    return_opt: RailOption | None,
    budget_limit: float | None,
) -> bool:
    estimate = draft.get("budget_estimate")
    if not isinstance(estimate, dict):
        return True
    breakdown = estimate.get("breakdown")
    if not isinstance(breakdown, list):
        return True

    qty = Decimal(str(max(1, travelers)))

    def _leg_fare(leg: dict[str, Any] | None, opt: RailOption | None) -> float | None:
        raw = opt.fare_cny if opt is not None else (leg.get("fare_cny") if leg is not None else None)
        if (
            isinstance(raw, (int, float))
            and not isinstance(raw, bool)
            and math.isfinite(float(raw))
            and float(raw) >= 0
        ):
            return float(raw)
        return None

    out_fare = _leg_fare(outbound_leg, outbound_opt)
    ret_fare = _leg_fare(return_leg, return_opt)
    rail_leg_count = sum(
        1
        for leg in (draft.get("transport") or [])
        if isinstance(leg, dict) and _is_rail_leg(leg)
    )
    simple_round_trip = rail_leg_count <= 2

    for line in breakdown:
        if not isinstance(line, dict):
            continue
        if line.get("basis") is not None and not isinstance(line["basis"], str):
            line["basis"] = str(line["basis"])
        item_name = str(line.get("item") or "")
        applies_to = str(line.get("applies_to") or "")
        line_category = classify_budget_line(line)
        is_non_rail_line = (
            line_category in {"reserve", "flight", "local_transit", "lodging", "ticket", "meal"}
            or bool(re.search(r"船", f"{item_name} {applies_to}"))
        )
        if not is_non_rail_line and ("往返" in item_name or "往返交通" in applies_to) and simple_round_trip and out_fare is not None and ret_fare is not None:
            unit = Decimal(str(out_fare)) + Decimal(str(ret_fare))
            unit = unit.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            total_row = (unit * qty).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            line["unit_price_cny"] = float(unit)
            line["quantity"] = float(travelers)
            line["amount_cny"] = float(total_row)
            parts = []
            if outbound_opt is not None:
                parts.append(
                    f"{outbound_opt.travel_date} {outbound_opt.from_station}→{outbound_opt.to_station} "
                    f"{outbound_opt.train_code} {outbound_opt.seat} {outbound_opt.fare_cny:g}元/人"
                )
            elif outbound_leg is not None:
                parts.append(
                    f"{outbound_leg.get('from_name', '')}→{outbound_leg.get('to_name', '')} "
                    f"{_leg_train_code(outbound_leg)} {out_fare:g}元/人".strip()
                )
            if return_opt is not None:
                parts.append(
                    f"{return_opt.travel_date} {return_opt.from_station}→{return_opt.to_station} "
                    f"{return_opt.train_code} {return_opt.seat} {return_opt.fare_cny:g}元/人"
                )
            elif return_leg is not None:
                parts.append(
                    f"{return_leg.get('from_name', '')}→{return_leg.get('to_name', '')} "
                    f"{_leg_train_code(return_leg)} {ret_fare:g}元/人".strip()
                )
            if parts:
                line["basis"] = "；".join(parts) + "；查询时报价，预订前复核"
        elif not is_non_rail_line and ("去程" in item_name or "去程交通" in applies_to) and out_fare is not None and outbound_opt is not None:
            unit = Decimal(str(out_fare)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            line["unit_price_cny"] = float(unit)
            line["quantity"] = float(travelers)
            line["amount_cny"] = float((unit * qty).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            line["basis"] = (
                f"{outbound_opt.travel_date} {outbound_opt.from_station}→{outbound_opt.to_station} "
                f"{outbound_opt.train_code} {outbound_opt.seat} {outbound_opt.fare_cny:g}元/人；查询时报价，预订前复核"
            )
        elif not is_non_rail_line and ("返程" in item_name or "返程交通" in applies_to) and ret_fare is not None and return_opt is not None:
            unit = Decimal(str(ret_fare)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            line["unit_price_cny"] = float(unit)
            line["quantity"] = float(travelers)
            line["amount_cny"] = float((unit * qty).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            line["basis"] = (
                f"{return_opt.travel_date} {return_opt.from_station}→{return_opt.to_station} "
                f"{return_opt.train_code} {return_opt.seat} {return_opt.fare_cny:g}元/人；查询时报价，预订前复核"
            )

    total = sum_cny(
        line.get("amount_cny")
        for line in breakdown
        if isinstance(line, dict)
        and isinstance(line.get("amount_cny"), (int, float))
        and not isinstance(line.get("amount_cny"), bool)
        and math.isfinite(float(line["amount_cny"]))
    )
    estimate["total_cny"] = total
    if isinstance(draft.get("unconfirmed"), list):
        draft["unconfirmed"] = [
            note
            for note in draft["unconfirmed"]
            if not (isinstance(note, str) and note.startswith("参考开销估算超出预算上限"))
        ]
    if isinstance(draft.get("advisories"), list):
        draft["advisories"] = [
            adv
            for adv in draft["advisories"]
            if not (isinstance(adv, dict) and adv.get("code") == "budget_exceeded")
        ]
    if budget_limit is not None and total > float(budget_limit):
        excess = float(quantize_cny(Decimal(str(total)) - Decimal(str(budget_limit))))
        note = (
            f"参考开销估算超出预算上限 {excess:g} 元：合计 {total:g} 元，"
            f"预算上限 {float(budget_limit):g} 元；保留原有分项和备用金，逐项依据见费用来源说明，"
            "估算与未说明费用不代表已核验报价。"
        )
        unconfirmed = draft.setdefault("unconfirmed", [])
        if isinstance(unconfirmed, list) and note not in unconfirmed:
            unconfirmed.append(note)
        advisories = draft.setdefault("advisories", [])
        if isinstance(advisories, list):
            advisories.append({
                "code": "budget_exceeded",
                "message": note,
                "actual": total,
                "expected": float(budget_limit),
                "excess": excess,
            })
    return True


def _drop_removed_station_artifacts(
    draft: dict[str, Any],
    *,
    removed_outbound_stations: set[str],
    removed_return_stations: set[str],
) -> None:
    out_keys = {_station_key(st) for st in removed_outbound_stations if _station_key(st)}
    ret_keys = {_station_key(st) for st in removed_return_stations if _station_key(st)}
    if not out_keys and not ret_keys:
        return

    kept_transport: list[dict[str, Any]] = []
    dropped_pairs: set[tuple[str, str]] = set()
    for leg in draft.get("transport") or []:
        if not isinstance(leg, dict):
            continue
        fkey = _station_key(leg.get("from_name"))
        tkey = _station_key(leg.get("to_name"))
        if not _is_intercity_leg(leg) and (fkey in out_keys or tkey in ret_keys):
            dropped_pairs.add((fkey, tkey))
            continue
        kept_transport.append(leg)
    draft["transport"] = kept_transport

    kept_cov: list[dict[str, Any]] = []
    for cov in draft.get("transport_coverage") or []:
        if not isinstance(cov, dict):
            continue
        fkey = _station_key(cov.get("from_name"))
        tkey = _station_key(cov.get("to_name"))
        cov_kind = str(cov.get("kind") or "")
        if (fkey, tkey) in dropped_pairs or (
            cov_kind != "intercity" and (fkey in out_keys or tkey in ret_keys)
        ):
            continue
        kept_cov.append(cov)
    draft["transport_coverage"] = kept_cov

    referenced_keys: set[str] = set()
    for leg in kept_transport:
        referenced_keys.add(_station_key(leg.get("from_name")))
        referenced_keys.add(_station_key(leg.get("to_name")))
    for day in draft.get("days") or []:
        if not isinstance(day, dict):
            continue
        for item in day.get("items") or []:
            if isinstance(item, dict):
                referenced_keys.add(_station_key(item.get("title")))

    truly_unused = (out_keys | ret_keys) - referenced_keys
    if truly_unused:
        draft["map_places"] = [
            place
            for place in (draft.get("map_places") or [])
            if isinstance(place, dict) and _station_key(place.get("name")) not in truly_unused
        ]


def reconcile_ground_budget_after_map(draft: dict[str, Any]) -> None:
    """Sync system-verified local transit budget line after map completion."""
    estimate = draft.get("budget_estimate")
    if not isinstance(estimate, dict):
        return
    breakdown = estimate.get("breakdown")
    if not isinstance(breakdown, list):
        return
    req = draft.get("request_summary") or {}
    travelers = max(1, int(req.get("travelers") or 1))
    ground_fares = [
        float(leg["fare_cny"])
        for leg in (draft.get("transport") or [])
        if isinstance(leg, dict)
        and not _is_rail_leg(leg)
        and str(leg.get("mode") or "").lower() == "transit"
        and isinstance(leg.get("fare_cny"), (int, float))
        and not isinstance(leg.get("fare_cny"), bool)
        and math.isfinite(float(leg["fare_cny"]))
        and float(leg["fare_cny"]) >= 0
    ]
    if not ground_fares:
        return
    unit = sum((Decimal(str(fare)) for fare in ground_fares), Decimal("0.00")).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    changed = False
    for line in breakdown:
        if not isinstance(line, dict):
            continue
        item_name = str(line.get("item") or "")
        applies_to = str(line.get("applies_to") or "")
        basis = str(line.get("basis") or "")
        if (
            ("市内公共交通" in item_name or applies_to == "市内交通")
            and "按高德已核验市内公共交通单程票价汇总" in basis
        ):
            raw_qty = line.get("quantity")
            qty = (
                float(raw_qty)
                if isinstance(raw_qty, (int, float))
                and not isinstance(raw_qty, bool)
                and math.isfinite(float(raw_qty))
                and float(raw_qty) > 0
                else float(travelers or 1)
            )
            total_row = (unit * Decimal(str(qty))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            line["unit_price_cny"] = float(unit)
            line["amount_cny"] = float(total_row)
            changed = True
    if changed:
        estimate["total_cny"] = sum_cny(
            line.get("amount_cny")
            for line in breakdown
            if isinstance(line, dict)
            and isinstance(line.get("amount_cny"), (int, float))
            and not isinstance(line.get("amount_cny"), bool)
            and math.isfinite(float(line["amount_cny"]))
        )


def _day_city_name(city_segments: list[dict[str, Any]], day_index: int) -> str | None:
    if day_index < 0:
        return None
    cursor = 0
    for seg in city_segments:
        if not isinstance(seg, dict):
            continue
        span = int(seg.get("days") or 0)
        if span <= 0:
            continue
        if cursor <= day_index < cursor + span:
            city = str(seg.get("city") or "").strip().removesuffix("市")
            return city or None
        cursor += span
    return None


def _is_multi_city_safe_patch(
    sight_op: dict[str, Any] | None,
    micro_op: dict[str, Any] | None,
    city_segments: list[dict[str, Any]],
    pending_set: set[str],
) -> bool:
    if "outbound_rail" in pending_set or "return_rail" in pending_set:
        return False
    if sight_op is not None:
        return True
    if micro_op is None:
        return False
    op = micro_op.get("op")
    if op in {"time_shift", "group_shift", "budget_only", "route_optimize", "lodging_area", "item_reorder", "replan_from_now"}:
        return True
    if op == "booking_lock":
        booking = micro_op.get("booking")
        return isinstance(booking, dict) and booking.get("kind") == "stay"
    if op == "day_swap":
        city_a = _day_city_name(city_segments, int(micro_op["day_a"]))
        city_b = _day_city_name(city_segments, int(micro_op["day_b"]))
        return city_a is not None and city_a == city_b
    if op == "item_move_day":
        city_a = _day_city_name(city_segments, int(micro_op["from_day"]))
        city_b = _day_city_name(city_segments, int(micro_op["to_day"]))
        return city_a is not None and city_a == city_b
    return False


_REL_RAIL_EARLIER_RE = re.compile(
    r"(?:改早|提前|早一点|早点|早些|往前提|往前调)\s*"
    r"(?P<amt>半\s*个?\s*小时|(?:\d+|一|二|两|三|四)\s*个?\s*小时(?:\s*半)?|\d{1,3}\s*(?:分钟|分))?"
)
_REL_RAIL_LATER_RE = re.compile(
    r"(?:改晚|推迟|延后|晚一点|晚点|晚些|往后推|往后调)\s*"
    r"(?P<amt>半\s*个?\s*小时|(?:\d+|一|二|两|三|四)\s*个?\s*小时(?:\s*半)?|\d{1,3}\s*(?:分钟|分))?"
)


def _parse_relative_rail_shift(text: str) -> dict[str, dict[str, int | None]]:
    shifts: dict[str, dict[str, int | None]] = {}
    for clause in re.split(r"[，,。；;！？\n]+", strip_chat_mentions(text or "")):
        part = clause.strip()
        if not part:
            continue
        m_early = _REL_RAIL_EARLIER_RE.search(part)
        m_late = None if m_early else _REL_RAIL_LATER_RE.search(part)
        match = m_early or m_late
        if not match:
            continue
        sign = -1 if m_early else 1
        amt_raw = match.group("amt") or ""
        delta = _parse_delta_minutes(amt_raw) if amt_raw else None
        has_ret = bool(re.search(r"返程|回程|回来|回去|返[沪京杭苏宁穗深渝蓉汉厦]", part))
        has_out = bool(re.search(r"去程|出发", part))
        entry: dict[str, int | None] = {"sign": sign, "delta_min": delta}
        if has_out and not has_ret:
            shifts["outbound"] = entry
        elif has_ret:
            shifts["return"] = entry
        else:
            shifts["any"] = entry
    return shifts


def _apply_relative_rail_target(
    base_target: dict[str, int | None] | None,
    rel_shift: dict[str, int | None] | None,
    prev_depart_min: int | None,
) -> tuple[dict[str, int | None] | None, bool]:
    if base_target and any(v is not None for v in base_target.values()):
        return base_target, False
    if not rel_shift or prev_depart_min is None:
        return base_target, False
    sign = int(rel_shift.get("sign") or 0)
    delta = rel_shift.get("delta_min")
    if sign < 0:
        return (
            {
                "target_min": (prev_depart_min - delta) if delta else None,
                "earlier_than": prev_depart_min,
                "later_than": None,
            },
            True,
        )
    if sign > 0:
        return (
            {
                "target_min": (prev_depart_min + delta) if delta else None,
                "earlier_than": None,
                "later_than": prev_depart_min,
            },
            True,
        )
    return base_target, False


def try_partial_itinerary_patch(
    query: str,
    previous_itinerary: dict[str, Any] | None,
    messages: list[dict[str, Any]],
    plan: Any | None = None,
) -> dict[str, Any] | None:
    """Return a validated patched draft with 0 LLM calls when only rail/budget changed."""
    if not isinstance(previous_itinerary, dict):
        return None
    if not previous_itinerary.get("days") or not isinstance(previous_itinerary.get("transport"), list):
        return None
    summary_req = previous_itinerary.get("request_summary")
    if not isinstance(summary_req, dict) or not summary_req.get("destination"):
        return None

    supplement = query.rsplit("\n本次补充：", 1)[-1].strip() if "\n本次补充：" in query else _strip_origin_prefix(query)
    if not supplement:
        return None

    slots = parse_intent(query)
    city_segments = slots.get("city_segments") or []
    is_multi_city = len(city_segments) >= 2

    prev_dest = str(summary_req.get("destination") or "").removesuffix("市")
    cur_dest = str(slots.get("destination") or "").removesuffix("市")
    if is_multi_city:
        seg_cities = {
            str(seg.get("city") or "").removesuffix("市")
            for seg in city_segments
            if isinstance(seg, dict) and seg.get("city")
        }
        if not cur_dest or not (
            cur_dest == prev_dest
            or cur_dest in prev_dest
            or prev_dest in cur_dest
            or prev_dest in seg_cities
        ):
            return None
    elif not cur_dest or cur_dest != prev_dest:
        return None
    if (
        slots.get("start_date") != summary_req.get("start_date")
        or slots.get("end_date") != summary_req.get("end_date")
        or len(previous_itinerary.get("days") or []) != int(slots.get("days") or len(previous_itinerary.get("days") or []))
    ):
        return None
    prev_travelers = int(summary_req.get("travelers") or 1)
    if int(slots.get("travelers") or prev_travelers) != prev_travelers:
        return None

    current_reply_to = active_reply_to.get()
    sight_op = parse_sight_patch_ops(supplement, previous_itinerary, current_reply_to)
    micro_op = (
        None
        if sight_op is not None
        else parse_itinerary_micro_patch_ops(supplement, previous_itinerary, current_reply_to)
    )

    excluded = excluded_requested_places(supplement)
    if sight_op is None:
        if excluded:
            return None
    else:
        handled_old = sight_op.get("old_place") or ""
        for ex_place in excluded:
            if not (handled_old and (place_name_matches(ex_place, handled_old) or place_name_matches(handled_old, ex_place))):
                return None

    existing_titles = {
        str(item.get("title") or "")
        for day in previous_itinerary.get("days") or []
        if isinstance(day, dict)
        for item in day.get("items") or []
        if isinstance(item, dict)
    }
    handled_new = (sight_op or {}).get("new_place") or ""
    micro_area = (micro_op or {}).get("new_area") or ""
    micro_target = (micro_op or {}).get("target_title") or ""
    micro_anchor = (micro_op or {}).get("anchor_title") or ""
    micro_area_base = re.sub(r"(?:附近|周边|一带|商圈|区域)$", "", micro_area)
    micro_booking = (micro_op or {}).get("booking") if isinstance(micro_op, dict) else None
    booking_cands = (
        [
            str(micro_booking.get("hotel_name") or ""),
            str(micro_booking.get("from_station") or ""),
            str(micro_booking.get("to_station") or ""),
            re.sub(r"站$", "", str(micro_booking.get("from_station") or "")),
            re.sub(r"站$", "", str(micro_booking.get("to_station") or "")),
            str(micro_booking.get("from_airport") or ""),
            str(micro_booking.get("to_airport") or ""),
            re.sub(r"(?:国际)?机场(?:T\d)?$", "", str(micro_booking.get("from_airport") or "")),
            re.sub(r"(?:国际)?机场(?:T\d)?$", "", str(micro_booking.get("to_airport") or "")),
        ]
        if isinstance(micro_booking, dict)
        else []
    )
    for req_place in requested_places(supplement):
        if _station_key(req_place) == _station_key(prev_dest):
            continue
        if any(
            cand
            and (
                place_name_matches(req_place, cand)
                or place_name_matches(cand, req_place)
                or _station_key(req_place) == _station_key(cand)
            )
            for cand in (handled_new, micro_area, micro_area_base, micro_target, micro_anchor, *booking_cands)
        ):
            continue
        if not any(
            place_name_matches(req_place, title) or place_name_matches(title, req_place)
            for title in existing_titles
        ):
            return None

    clean_supp = _NEGATED_CLAUSE_RE.sub(" ", supplement)
    if sight_op is None and micro_op is None and _DISALLOWED_PATCH_CUE_RE.search(clean_supp):
        return None

    pending_sections, _ = infer_pending_sections(supplement, current_reply_to)
    allowed = {"return_rail", "outbound_rail", "transfer", "budget", "days"}
    if micro_op is not None and (
        micro_op.get("op") == "lodging_area"
        or (micro_op.get("op") == "booking_lock" and isinstance(micro_booking, dict) and micro_booking.get("kind") == "stay")
    ):
        allowed.add("lodging")
    pending_set = set(pending_sections)
    if is_multi_city and not _is_multi_city_safe_patch(
        sight_op, micro_op, city_segments, pending_set
    ):
        return None
    if not pending_set or not pending_set.issubset(allowed):
        return None
    if (
        "transfer" in pending_set
        and "return_rail" not in pending_set
        and "outbound_rail" not in pending_set
        and "days" not in pending_set
    ):
        return None
    if "days" in pending_set and sight_op is None and micro_op is None:
        return None

    draft = deepcopy(previous_itinerary)
    budget_limit = slots.get("budget_cny")
    if isinstance(budget_limit, (int, float)) and budget_limit > 0:
        draft["request_summary"]["budget_cny"] = float(budget_limit)
    else:
        raw_prev_budget = draft["request_summary"].get("budget_cny")
        budget_limit = float(raw_prev_budget) if isinstance(raw_prev_budget, (int, float)) else None

    transport = draft.get("transport") or []
    rail_indices = [idx for idx, leg in enumerate(transport) if isinstance(leg, dict) and _is_rail_leg(leg)]

    is_rail_booking_lock = bool(
        micro_op is not None
        and micro_op.get("op") == "booking_lock"
        and isinstance(micro_booking, dict)
        and micro_booking.get("kind") in {"rail", "flight"}
    )
    has_out_cue = bool(re.search(r"去程|去的时候", supplement))
    has_ret_cue = bool(re.search(r"返程|回程|回来|回去", supplement))
    need_outbound = (
        "outbound_rail" in pending_set
        or (has_out_cue and "return_rail" in pending_set)
    ) and not is_rail_booking_lock
    need_return = (
        "return_rail" in pending_set
        or (has_ret_cue and "outbound_rail" in pending_set)
    ) and not is_rail_booking_lock
    if need_outbound and not rail_indices:
        return None
    if need_return and len(rail_indices) < 2:
        return None

    station_prefs = parse_rail_station_preferences(query)
    time_targets = parse_rail_time_targets(query)
    rel_rail_shifts = _parse_relative_rail_shift(supplement)
    out_win, ret_win = parse_rail_time_preferences(query)
    explicit_codes = [c.upper() for c in _TRAIN_CODE_RE.findall(strip_chat_mentions(supplement))]
    out_explicit_codes: list[str] = []
    ret_explicit_codes: list[str] = []
    if explicit_codes:
        if need_outbound and not need_return:
            out_explicit_codes = list(explicit_codes)
        elif need_return and not need_outbound:
            ret_explicit_codes = list(explicit_codes)
        else:
            unassigned_codes: list[str] = []
            for clause in re.split(r"[，,；;。\n]+", strip_chat_mentions(supplement)):
                clause_codes = [c.upper() for c in _TRAIN_CODE_RE.findall(clause)]
                if not clause_codes:
                    continue
                has_out = bool(re.search(r"去程|出发|去的时候|去程改", clause))
                has_ret = bool(re.search(r"返程|回程|回来|回去|返程改", clause))
                if has_out and not has_ret:
                    out_explicit_codes.extend(c for c in clause_codes if c not in out_explicit_codes)
                elif has_ret and not has_out:
                    ret_explicit_codes.extend(c for c in clause_codes if c not in ret_explicit_codes)
                else:
                    unassigned_codes.extend(clause_codes)
            if unassigned_codes:
                if len(unassigned_codes) == 2 and not out_explicit_codes and not ret_explicit_codes:
                    out_explicit_codes = [unassigned_codes[0]]
                    ret_explicit_codes = [unassigned_codes[1]]
                else:
                    if not out_explicit_codes:
                        out_explicit_codes = list(unassigned_codes)
                    if not ret_explicit_codes:
                        ret_explicit_codes = list(unassigned_codes)
    origin = str(summary_req.get("origin") or slots.get("origin") or "")
    start_date = str(summary_req.get("start_date") or "")
    end_date = str(summary_req.get("end_date") or start_date)
    requested_seat = _requested_seat_for_patch(supplement, query)

    outbound_opt: RailOption | None = None
    return_opt: RailOption | None = None
    removed_outbound_stations: set[str] = set()
    removed_return_stations: set[str] = set()
    prev_outbound_id: tuple[str, str, str] | None = None
    prev_return_id: tuple[str, str, str] | None = None

    if need_outbound:
        out_idx = rail_indices[0]
        old_out = transport[out_idx]
        prev_out_dep = _leg_depart_min(old_out)
        prev_outbound_id = (_leg_train_code(old_out), str(old_out.get("departure_window") or ""), _leg_seat(old_out) or "")
        day_index = int(old_out.get("day_index") if isinstance(old_out.get("day_index"), int) else 0)
        eff_pref_seat = requested_seat or _leg_seat(old_out) or "二等座"
        opts = extract_verified_rail_options(
            messages,
            travel_date=start_date,
            from_city=origin,
            to_city=prev_dest,
            travelers=prev_travelers,
            requested_seat=requested_seat,
        ) or extract_verified_rail_options(
            messages,
            travel_date=start_date,
            from_city=origin,
            to_city=prev_dest,
            travelers=prev_travelers,
            requested_seat=None,
        )
        max_arr = _first_sight_start_min(draft, day_index)
        eff_out_target, relax_out_win = _apply_relative_rail_target(
            time_targets.get("outbound"),
            rel_rail_shifts.get("outbound") or rel_rail_shifts.get("any"),
            prev_out_dep,
        )
        ordered_opts = _filter_and_order_rail_options(
            opts,
            explicit_codes=out_explicit_codes,
            from_pref=station_prefs.get("outbound_from"),
            to_pref=station_prefs.get("outbound_to"),
            time_target=eff_out_target,
            time_window=None if relax_out_win else out_win,
            prev_depart_min=prev_out_dep,
            max_arrive_min=None if eff_out_target else ((max_arr - 35) if max_arr is not None else None),
            preferred_seat=eff_pref_seat,
        )
        chosen: RailOption | None = None
        for cand in ordered_opts:
            if not eff_out_target:
                chosen = cand
                break
            trial_draft = deepcopy(draft)
            if _fit_day_items_around_shifted_rail(
                trial_draft, day_index=day_index, direction="outbound", old_leg=old_out, new_opt=cand,
            ):
                draft = trial_draft
                transport = draft.get("transport") or []
                rail_indices = [idx for idx, leg in enumerate(transport) if isinstance(leg, dict) and _is_rail_leg(leg)]
                chosen = cand
                break
        if chosen is None:
            return None
        outbound_opt = chosen
        if _station_key(old_out.get("to_name")) != _station_key(chosen.to_station):
            removed_outbound_stations.add(str(old_out.get("to_name") or ""))
        out_leg_idx = rail_indices[0]
        transport[out_leg_idx] = build_rail_transport_leg(chosen, day_index=day_index)
        _patch_rail_day_items(draft, day_index=day_index, old_leg=old_out, new_opt=chosen)
        if chosen.seat != eff_pref_seat and eff_pref_seat and isinstance(draft.get("unconfirmed"), list):
            seat_note = (
                f"席别说明：已优先按{eff_pref_seat}匹配去程车次，当前满足时刻与席位条件的"
                f"{chosen.train_code}次仅余{chosen.seat}。"
            )
            if seat_note not in draft["unconfirmed"]:
                draft["unconfirmed"].append(seat_note)

    if need_return:
        ret_idx = rail_indices[-1]
        old_ret = transport[ret_idx]
        prev_ret_dep = _leg_depart_min(old_ret)
        prev_return_id = (_leg_train_code(old_ret), str(old_ret.get("departure_window") or ""), _leg_seat(old_ret) or "")
        last_day_idx = max(0, len(draft.get("days") or []) - 1)
        day_index = int(old_ret.get("day_index") if isinstance(old_ret.get("day_index"), int) else last_day_idx)
        eff_pref_seat = requested_seat or _leg_seat(old_ret) or "二等座"
        opts = extract_verified_rail_options(
            messages,
            travel_date=end_date,
            from_city=prev_dest,
            to_city=origin,
            travelers=prev_travelers,
            requested_seat=requested_seat,
        ) or extract_verified_rail_options(
            messages,
            travel_date=end_date,
            from_city=prev_dest,
            to_city=origin,
            travelers=prev_travelers,
            requested_seat=None,
        )
        last_sight_end = _last_sight_end_min(draft, day_index)
        min_dep = (last_sight_end + 35) if last_sight_end is not None else None
        eff_ret_target, relax_ret_win = _apply_relative_rail_target(
            time_targets.get("return"),
            rel_rail_shifts.get("return") or rel_rail_shifts.get("any"),
            prev_ret_dep,
        )
        ordered_opts = _filter_and_order_rail_options(
            opts,
            explicit_codes=ret_explicit_codes,
            from_pref=station_prefs.get("return_from"),
            to_pref=station_prefs.get("return_to"),
            time_target=eff_ret_target,
            time_window=None if relax_ret_win else ret_win,
            prev_depart_min=prev_ret_dep,
            min_depart_min=None if eff_ret_target else min_dep,
            preferred_seat=eff_pref_seat,
        )
        chosen = None
        for cand in ordered_opts:
            if not eff_ret_target:
                chosen = cand
                break
            trial_draft = deepcopy(draft)
            if _fit_day_items_around_shifted_rail(
                trial_draft, day_index=day_index, direction="return", old_leg=old_ret, new_opt=cand,
            ):
                draft = trial_draft
                transport = draft.get("transport") or []
                rail_indices = [idx for idx, leg in enumerate(transport) if isinstance(leg, dict) and _is_rail_leg(leg)]
                chosen = cand
                break
        if chosen is None:
            return None
        return_opt = chosen
        if _station_key(old_ret.get("from_name")) != _station_key(chosen.from_station):
            removed_return_stations.add(str(old_ret.get("from_name") or ""))
        ret_leg_idx = rail_indices[-1]
        transport[ret_leg_idx] = build_rail_transport_leg(chosen, day_index=day_index)
        _patch_rail_day_items(draft, day_index=day_index, old_leg=old_ret, new_opt=chosen)
        if chosen.seat != eff_pref_seat and eff_pref_seat and isinstance(draft.get("unconfirmed"), list):
            seat_note = (
                f"席别说明：已优先按{eff_pref_seat}匹配返程车次，当前满足时刻与席位条件的"
                f"{chosen.train_code}次仅余{chosen.seat}。"
            )
            if seat_note not in draft["unconfirmed"]:
                draft["unconfirmed"].append(seat_note)

    seat_changed = bool(re.search(r"一等座|二等座|商务座|特等座|硬卧|软卧|硬座|无座", supplement))
    budget_changed = bool(re.search(r"预算|总价|花费|降到|提高到|控制在|\d+\s*元", supplement))
    if (
        (need_outbound or need_return)
        and sight_op is None
        and micro_op is None
        and not seat_changed
        and not budget_changed
    ):
        out_unchanged = outbound_opt is None or (
            prev_outbound_id is not None
            and (
                outbound_opt.train_code.upper(),
                f"{outbound_opt.departure_time}-{outbound_opt.arrival_time}",
                outbound_opt.seat if prev_outbound_id[2] else "",
            ) == prev_outbound_id
        )
        ret_unchanged = return_opt is None or (
            prev_return_id is not None
            and (
                return_opt.train_code.upper(),
                f"{return_opt.departure_time}-{return_opt.arrival_time}",
                return_opt.seat if prev_return_id[2] else "",
            ) == prev_return_id
        )
        if out_unchanged and ret_unchanged:
            return None

    _drop_removed_station_artifacts(
        draft,
        removed_outbound_stations=removed_outbound_stations,
        removed_return_stations=removed_return_stations,
    )

    if sight_op is not None:
        if not _apply_sight_patch(draft, sight_op):
            return None
        draft.pop("walking_coverage", None)

    if micro_op is not None:
        if not _apply_micro_patch(draft, micro_op):
            return None
        if micro_op.get("op") in {"day_swap", "lodging_area", "route_optimize", "booking_lock", "item_reorder", "item_move_day", "replan_from_now"}:
            draft.pop("walking_coverage", None)
        if is_rail_booking_lock and isinstance(micro_booking, dict):
            locked_code = str(micro_booking.get("train_code") or "").upper()
            locked_seat = str(micro_booking.get("seat") or "二等座")
            for leg in draft.get("transport") or []:
                if (
                    isinstance(leg, dict)
                    and _is_rail_leg(leg)
                    and leg.get("fare_cny") is None
                    and locked_code
                    and locked_code in str(leg.get("summary") or "").upper()
                ):
                    leg_day = leg.get("day_index")
                    leg_date = str(micro_booking.get("travel_date") or (start_date if leg_day == 0 else end_date))
                    f_city = origin if leg_day == 0 else prev_dest
                    t_city = prev_dest if leg_day == 0 else origin
                    matched_opts = extract_verified_rail_options(
                        messages,
                        travel_date=leg_date,
                        from_city=f_city,
                        to_city=t_city,
                        travelers=prev_travelers,
                        requested_seat=locked_seat,
                    )
                    hit = next((o for o in matched_opts if o.train_code.upper() == locked_code), None)
                    if hit is not None:
                        leg["fare_cny"] = float(hit.fare_cny)
                    break

    outbound_leg_after = transport[rail_indices[0]] if rail_indices else None
    return_leg_after = transport[rail_indices[-1]] if len(rail_indices) >= 2 else None
    if not _reconcile_patched_budget(
        draft,
        travelers=prev_travelers,
        outbound_leg=outbound_leg_after,
        return_leg=return_leg_after,
        outbound_opt=outbound_opt,
        return_opt=return_opt,
        budget_limit=budget_limit,
    ):
        return None

    if isinstance(draft.get("advisories"), list):
        draft["advisories"] = [
            adv
            for adv in draft["advisories"]
            if isinstance(adv, dict) and adv.get("code") != "budget_line_provenance"
        ]
    draft.pop("place_coverage", None)
    draft.pop("inspiration_refs", None)
    # Clear answer so local__submit_answer + finalize_output render a fresh post-map-completion answer.
    draft["answer"] = ""
    return draft
