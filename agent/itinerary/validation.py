"""Shared deterministic validation for draft checks and final submission."""

import json
import re
from collections.abc import Callable
from contextvars import ContextVar
from copy import deepcopy
from datetime import date, timedelta
from itertools import pairwise
from typing import Any

from pydantic import ValidationError

from agent.itinerary.evidence import _rail_result_rows
from agent.itinerary.money import formula_matches
from agent.itinerary.quality import detail_issues
from agent.itinerary.time_slots import TIME_RANGE, parse_time_range
from agent.maps.places import (
    activity_lodging_returns,
    activity_meal_kind,
    activity_places,
    is_rest_or_meal_only_activity,
    normalize_place,
    place_name_matches,
    queryable_place,
    unresolved_group_activity_places,
)
from agent.planning.messages import is_user_request
from agent.planning.requests import (
    _place_wishes,
    active_request_query,
    daily_sight_count_bounds,
    excluded_requested_places,
    missing_requested_places,
    requested_places,
)
from agent.schemas import Itinerary

active_validation_messages: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "active_validation_messages", default=None,
)
active_itinerary_repair: ContextVar[bool] = ContextVar("active_itinerary_repair", default=True)

_LOCATION_ONLY_TOOLS = {
    "open_meteo__geocoding",
    "osm__geocode",
    "osm__search_places",
    "data__amap_geocode",
}
_REDNOTE_TOOLS = {"rednote__search_notes", "rednote__get_note_content"}
_NON_SIGHT_KINDS = {
    "meal", "rest", "stay", "hotel", "lodging", "accommodation", "overnight", "sleep",
    "transport", "transit", "commute", "transfer", "arrival", "departure", "intercity",
    "rail", "flight",
}


def is_sight_kind(kind: str | None) -> bool:
    from agent.schemas import WALKING_ACTIVITY_KINDS

    return str(kind or "activity").strip().casefold() not in _NON_SIGHT_KINDS | WALKING_ACTIVITY_KINDS


def demote_location_only_activity_sources(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep location lookups and social notes from verifying a generated schedule."""
    result = deepcopy(payload)
    for day in result.get("days") or []:
        if not isinstance(day, dict):
            continue
        for item in day.get("items") or []:
            if not isinstance(item, dict):
                continue
            source = item.get("source")
            if (
                not isinstance(source, dict)
                or source.get("kind") != "tool"
                or source.get("tool") not in _LOCATION_ONLY_TOOLS | _REDNOTE_TOOLS
            ):
                continue
            confidence = source.get("confidence")
            confidence = min(confidence, 0.5) if isinstance(confidence, (int, float)) and not isinstance(confidence, bool) else 0.5
            note = (
                "小红书笔记仅提供游览灵感；具体活动时段、停留时长和执行建议由系统推断。"
                if source.get("tool") in _REDNOTE_TOOLS
                else "地点工具只核验地点或坐标；活动内容与时段属于行程推断。"
            )
            item["source"] = {
                **source,
                "kind": "inference",
                "tool": None,
                "evidence_id": None,
                "confidence": confidence,
                "note": note,
            }
    return result

_TIME_RANGE = TIME_RANGE
_TIME_POINT = re.compile(r"(?<!\d)(\d{1,2})\s*(?::|：|点)\s*(\d{2})?(?!\d)")
_STAY_KINDS = {"stay", "hotel", "lodging", "accommodation", "overnight", "sleep"}
_FIXED_TIME_WORDS = re.compile(r"预约|已订|已确认|固定|锁定|必须|务必|不能调整|不要调整|保留时段")
_ALTERNATIVE_PLACE = re.compile(r"[/／]|或者|或")
_EXPERIENCE_ONLY = re.compile(
    r"^(?:外观|喷泉|夜景|日景|灯光|拍照|外拍|观景|日落|蓝调|表演|演出|游船|登塔|休息|"
    r"自由活动|步行|漫步|骑行|喝茶|品茶|夜景漫步|夜景步行|夜景骑行)$"
)
_EXPERIENCE_SUFFIXES = ("夜景漫步", "夜景步行", "夜景骑行", "自由活动时间", "骑行", "步行", "漫步", "游览", "参观", "游玩", "体验", "打卡", "外观", "登塔", "观景")
_TITLE_SUFFIXES = ("自由活动时间", "citywalk", "城市漫步", "游览", "参观", "漫步", "游玩", "体验", "打卡")
_RAIL_TOOL_NAME = "rail__get-tickets"
_RAIL_DAY_ITEM_KINDS = {"transport", "rail", "transit", "commute", "intercity"}
_CLOCK = re.compile(r"^(\d{1,2}):([0-5]\d)$")
_TRAIN_CODE = re.compile(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", re.IGNORECASE)
_TRAIN_CODE_EXACT = re.compile(r"^[GDKTZCS]\d{1,5}$")


def _place_base_from_experience(value: str) -> str:
    value = value.strip()
    if _EXPERIENCE_ONLY.fullmatch(value):
        return ""
    for suffix in _EXPERIENCE_SUFFIXES:
        if value.endswith(suffix):
            return value[:-len(suffix)].strip()
    return value


def ambiguous_activity_place_title(title: str) -> bool:
    """Reject multiple place names while allowing slash-separated experience notes."""
    annotations = list(re.finditer(r"[（(]([^()（）]*)[）)]", title))
    title_body = title
    for match in reversed(annotations):
        title_body = title_body[:match.start()] + " " + title_body[match.end():]
    if _ALTERNATIVE_PLACE.search(title_body):
        alternatives = [part.strip() for part in _ALTERNATIVE_PLACE.split(title_body) if part.strip()]
        place_bases = {_place_base_from_experience(part) for part in alternatives}
        if len(place_bases - {""}) > 1:
            return True
    for annotation in annotations:
        value = annotation.group(1)
        if not _ALTERNATIVE_PLACE.search(value):
            continue
        locations = [part.strip() for part in _ALTERNATIVE_PLACE.split(value) if part.strip()]
        if len({_place_base_from_experience(part) for part in locations} - {""}) > 1:
            return True
    return False


def time_range(value: str) -> tuple[int, int] | None:
    """Return a same-day occupied interval; ambiguous midnight crossings fail."""
    return parse_time_range(value)


def _duration_minutes(value: Any) -> int | None:
    """Return HH:MM duration as total minutes; anything else is unverified."""
    if not isinstance(value, str):
        return None
    match = _CLOCK.fullmatch(value.strip())
    if match is None:
        return None
    return int(match.group(1)) * 60 + int(match.group(2))


def _clock_minutes(value: Any) -> int | None:
    """Return 00:00-23:59 HH:MM as minutes after midnight; anything else is unverified."""
    if not isinstance(value, str):
        return None
    match = _CLOCK.fullmatch(value.strip())
    if match is None:
        return None
    hour, minute = int(match.group(1)), int(match.group(2))
    if hour >= 24:
        return None
    return hour * 60 + minute


def _place_text_key(value: Any) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]", "", str(value or "")).casefold()


def _station_mentioned(text_key: str, station: Any) -> bool:
    """Match a station name against free text, tolerating 站/方位后缀差异."""
    key = _place_text_key(station)
    if not key or not text_key:
        return False
    if key in text_key:
        return True
    trimmed = key[:-1] if key.endswith("站") and len(key) > 2 else key
    if trimmed != key and trimmed in text_key:
        return True
    return len(trimmed) > 2 and trimmed[-1] in "东南西北" and trimmed[:-1] in text_key


def _rail_ticket(row: Any, call_id: str) -> dict[str, Any] | None:
    """Keep only a dated, fully timed, internally consistent scheduled train."""
    if not isinstance(row, dict):
        return None
    code = str(row.get("start_train_code") or "").strip().upper()
    if _TRAIN_CODE_EXACT.fullmatch(code) is None:
        return None
    travel_date = row.get("start_date")
    if not isinstance(travel_date, str) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", travel_date) is None:
        return None
    departure = _clock_minutes(row.get("start_time"))
    arrival = _clock_minutes(row.get("arrive_time"))
    if departure is None or arrival is None or arrival <= departure:
        return None
    if row.get("lishi") is not None and _duration_minutes(str(row.get("lishi"))) != arrival - departure:
        return None
    from_station = row.get("from_station")
    to_station = row.get("to_station")
    if not isinstance(from_station, str) or not isinstance(to_station, str):
        return None
    from_station, to_station = from_station.strip(), to_station.strip()
    if not from_station or not to_station or from_station == to_station:
        return None
    return {
        "call_id": call_id,
        "code": code,
        "date": travel_date,
        "from_station": from_station,
        "to_station": to_station,
        "departure": f"{departure // 60:02d}:{departure % 60:02d}",
        "arrival": f"{arrival // 60:02d}:{arrival % 60:02d}",
        "duration_min": arrival - departure,
    }


def _verified_rail_tickets(messages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Collect the trains actually returned this round, tagged with their call id."""
    calls: dict[str, Any] = {}
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            function = call.get("function") or {}
            if function.get("name") != _RAIL_TOOL_NAME:
                continue
            call_id = call.get("id")
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if isinstance(call_id, str) and isinstance(arguments, dict):
                calls[call_id] = arguments

    tickets: list[dict[str, Any]] = []
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        if call_id not in calls:
            continue
        try:
            envelope = json.loads(message.get("content") or "")
        except (TypeError, json.JSONDecodeError):
            continue
        if (
            not isinstance(envelope, dict)
            or not envelope.get("ok")
            or envelope.get("tool") != _RAIL_TOOL_NAME
        ):
            continue
        data = _rail_result_rows(envelope)
        if not isinstance(data, list):
            continue
        for row in data:
            ticket = _rail_ticket(row, call_id)
            if ticket is not None:
                tickets.append(ticket)
    return tickets


def normalize_verified_rail_windows(
    payload: dict[str, Any], messages: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """Rewrite a rail item's window to the verified train's real departure/arrival.

    只作用于同时满足以下条件的日程项，任一不满足即原样保留：

    * ``kind`` 属于铁路类交通，且 ``source`` 已声明 ``tool == rail__get-tickets``；
    * 标题/建议里出现的车次唯一，并与某一轮真实返回的班次在同一日期上唯一对应
      （若 ``source.evidence_id`` 已绑定，还必须是该次调用的结果）；
    * 班次的发到时刻与 listed ``lishi`` 自洽，且与该项的 ``duration_min`` 不矛盾；
    * 起讫车站都能在标题/建议文字中找到，避免把返程项配到去程班次上。

    ``source``（kind/tool/evidence_id）与 ``fixed_time`` 一律不改动：这里只把
    模型写错的时段换成证据里的真实时刻，拿不到唯一班次就保持现状。
    """
    result = deepcopy(payload)
    tickets = _verified_rail_tickets(messages)
    if not tickets:
        return result

    rewritten: list[str] = []
    for day in result.get("days") or []:
        if not isinstance(day, dict) or not isinstance(day.get("items"), list):
            continue
        travel_date = day.get("date")
        for item in day["items"]:
            if not isinstance(item, dict):
                continue
            if str(item.get("kind") or "").casefold() not in _RAIL_DAY_ITEM_KINDS:
                continue
            source = item.get("source")
            if (
                not isinstance(source, dict)
                or source.get("kind") != "tool"
                or source.get("tool") != _RAIL_TOOL_NAME
            ):
                continue
            claim = f"{item.get('title') or ''} {item.get('tips') or ''}"
            codes = {value.upper() for value in _TRAIN_CODE.findall(claim)}
            if len(codes) != 1:
                continue
            evidence_id = source.get("evidence_id")
            if evidence_id is not None and not isinstance(evidence_id, str):
                continue
            code = next(iter(codes))
            matches = [
                ticket
                for ticket in tickets
                if ticket["code"] == code
                and ticket["date"] == travel_date
                and (not evidence_id or ticket["call_id"] == evidence_id)
            ]
            if len(matches) != 1:
                continue
            ticket = matches[0]
            duration = item.get("duration_min")
            if isinstance(duration, bool) or (
                duration is not None and duration != ticket["duration_min"]
            ):
                continue
            text_key = _place_text_key(claim)
            if not _station_mentioned(text_key, ticket["from_station"]) or not _station_mentioned(
                text_key, ticket["to_station"]
            ):
                continue
            window = f"{ticket['departure']}-{ticket['arrival']}"
            previous = str(item.get("time_slot") or "").strip()
            if (
                previous == window
                and item.get("duration_min") == ticket["duration_min"]
            ):
                # 时段本来就对，但模型可能只声明了工具、没留下证据 id。
                _bind_rail_evidence(item, ticket["call_id"])
                continue
            item["time_slot"] = window
            item["duration_min"] = ticket["duration_min"]
            _bind_rail_evidence(item, ticket["call_id"])
            title = str(item.get("title") or "铁路段").strip()
            rewritten.append(f"{travel_date or '当日'}「{title}」{previous or '空档'}→{window}（{code}次）")
    if rewritten:
        _append_unconfirmed_once(
            result,
            "以下铁路时段的起止时间已按同一轮已核验车次的实际发到时刻回填，"
            "车次、席别与票价未改动：" + "、".join(rewritten) + "。",
        )
    return result


def _bind_rail_evidence(item: dict[str, Any], call_id: Any) -> None:
    """把已唯一定位的车次调用写回证据字段，保留原有 kind/tool。

    只在调用方已完成车次/日期/车站唯一匹配后调用；已有 evidence_id 的不覆盖，
    因为那代表模型自己声明了另一轮调用，交由校验层判定。
    """
    if not isinstance(call_id, str) or not call_id:
        return
    source = item.get("source")
    if not isinstance(source, dict):
        return
    if source.get("tool") != _RAIL_TOOL_NAME or source.get("evidence_id"):
        return
    source["evidence_id"] = call_id


def normalize_fixed_time_claims(
    payload: dict[str, Any], messages: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """Trust fixed activity times only when user or verified rail evidence supports them.

    Runs before validation, so the rail-window backfill (see
    ``normalize_verified_rail_windows``) also happens before any day-length,
    overlap or sight-count rule reads the draft.
    """
    result = deepcopy(payload)
    user_texts = [
        message.get("content", "")
        for message in messages or []
        if isinstance(message, dict)
        and is_user_request(message)
        and isinstance(message.get("content"), str)
    ]
    released: list[str] = []
    for day in result.get("days") or []:
        if not isinstance(day, dict):
            continue
        for item in day.get("items") or []:
            if not isinstance(item, dict) or item.get("fixed_time") is not True:
                continue
            if _user_supports_fixed_time(item, user_texts):
                continue
            item["fixed_time"] = False
            title = str(item.get("title") or "未命名活动").strip()
            if title not in released:
                released.append(title)
    if released:
        note = (
            "以下活动的固定时段标记缺少用户原话中的地点和时间依据，"
            "已按可调整计划处理：" + "、".join(released) + "。"
        )
        _append_unconfirmed_once(result, note)
    return normalize_verified_rail_windows(result, messages)


def _user_supports_fixed_time(item: dict[str, Any], user_texts: list[str]) -> bool:
    source = item.get("source")
    kind = str(item.get("kind") or "").casefold()
    if (
        isinstance(source, dict)
        and source.get("kind") == "tool"
        and source.get("tool") == "rail__get-tickets"
        and source.get("evidence_id")
        and kind in {"transport", "transit", "commute", "rail", "flight"}
    ):
        return True
    interval = time_range(str(item.get("time_slot") or ""))
    title_variants = _fixed_title_variants(str(item.get("title") or ""))
    if interval is None or not title_variants:
        return False
    for text in user_texts:
        for match in _TIME_RANGE.finditer(text):
            if time_range(match.group(0)) != interval:
                continue
            context = text[max(0, match.start() - 80) : match.end() + 80]
            if _contains_title(context, title_variants):
                return True
        if not _FIXED_TIME_WORDS.search(text):
            continue
        for match in _TIME_POINT.finditer(text):
            hour = int(match.group(1))
            minute = int(match.group(2) or 0)
            point = hour * 60 + minute
            if hour > 23 or minute > 59 or not interval[0] <= point < interval[1]:
                continue
            context = text[max(0, match.start() - 80) : match.end() + 80]
            if _contains_title(context, title_variants) and _FIXED_TIME_WORDS.search(context):
                return True
    return False


def _fixed_title_variants(title: str) -> tuple[str, ...]:
    normalized = re.sub(r"[^\w\u4e00-\u9fff]", "", title).casefold()
    variants = [normalized] if normalized else []
    for suffix in _TITLE_SUFFIXES:
        normalized_suffix = suffix.casefold()
        if normalized.endswith(normalized_suffix):
            base = normalized[: -len(normalized_suffix)]
            if len(base) >= 2:
                variants.append(base)
    return tuple(variants)


def _contains_title(text: str, title_variants: tuple[str, ...]) -> bool:
    normalized = re.sub(r"[^\w\u4e00-\u9fff]", "", text).casefold()
    return any(title in normalized for title in title_variants)


def is_overnight_stay(item: dict[str, Any]) -> bool:
    title = str(item.get("title", ""))
    if activity_lodging_returns(title) and activity_meal_kind(title):
        return False
    return str(item.get("kind", "")).lower() in _STAY_KINDS or any(
        word in title for word in ("整晚睡眠", "夜间住宿", "过夜", "酒店住宿")
    )


def _preserve_scheduled_time(item: dict[str, Any]) -> bool:
    from agent.itinerary.locks import is_time_locked

    source = item.get("source")
    return is_time_locked(item) or (
        isinstance(source, dict)
        and source.get("kind") == "tool"
        and source.get("tool") == "rail__get-tickets"
    )


def _append_unconfirmed_once(result: dict[str, Any], note: str) -> None:
    notes = result.setdefault("unconfirmed", [])
    if isinstance(notes, list) and note not in notes:
        notes.append(note)


def move_accommodation_to_unconfirmed(payload: dict[str, Any]) -> dict[str, Any]:
    """Move explicit overnight stays out of the daytime activity sequence."""
    result = deepcopy(payload)
    moved_anchors: list[dict[str, Any]] = []
    for day_index, day in enumerate(result.get("days") or []):
        if not isinstance(day, dict) or not isinstance(day.get("items"), list):
            continue
        retained = []
        for item in day["items"]:
            if not isinstance(item, dict) or not is_overnight_stay(item):
                retained.append(item)
                continue
            title = str(item.get("title") or "住宿").strip()
            note = (
                f"住宿建议（{day.get('date') or '日期待确认'}）："
                f"{title}；"
                f"{str(item.get('tips') or '住宿地点和价格仍需确认').strip()}"
            )
            _append_unconfirmed_once(result, note)
            moved_anchors.append({
                "day_index": day_index,
                "title": title,
                "kind": str(item.get("kind") or "stay").strip() or "stay",
                "place_ids": [
                    str(pid)
                    for pid in (item.get("place_ids") or [])
                    if isinstance(pid, str) and pid
                ],
                "geo": deepcopy(item["geo"]) if isinstance(item.get("geo"), dict) else None,
                "source": deepcopy(item["source"]) if isinstance(item.get("source"), dict) else None,
            })
        day["items"] = retained
    if moved_anchors:
        existing = result.get("stay_anchors")
        anchors = list(existing) if isinstance(existing, list) else []
        seen = {
            (
                row.get("day_index"),
                row.get("title"),
                tuple(row.get("place_ids") or []),
            )
            for row in anchors
            if isinstance(row, dict)
        }
        for anchor in moved_anchors:
            key = (anchor["day_index"], anchor["title"], tuple(anchor["place_ids"]))
            if key not in seen:
                anchors.append(anchor)
                seen.add(key)
        result["stay_anchors"] = anchors
    return result


_DAY_INDEX_PREFIX = re.compile(
    r"^\s*(?:第\s*([一二三四五六七八九十百零〇\d]{1,3})\s*天|day\s*(\d{1,2}))\s*[:：\-—]?\s*",
    re.IGNORECASE,
)
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def normalize_day_date_labels(
    payload: dict[str, Any], *, expected_dates: list[str] | None = None,
) -> dict[str, Any]:
    """Bind empty dates and matching day labels while retaining explicit conflicts."""
    from agent.planning.requests import _parse_sight_count

    result = deepcopy(payload)
    days = result.get("days")
    if not isinstance(days, list):
        return result
    bind_calendar = bool(expected_dates) and len(days) == len(expected_dates)
    for index, day in enumerate(days):
        if not isinstance(day, dict):
            continue
        raw = day.get("date")
        if bind_calendar and (raw is None or isinstance(raw, str) and not raw.strip()):
            day["date"] = expected_dates[index]
        elif not isinstance(raw, str):
            continue
        elif (label := _DAY_INDEX_PREFIX.match(raw)):
            suffix = raw[label.end():].strip()
            if _ISO_DATE.fullmatch(suffix):
                day["date"] = suffix
            elif bind_calendar and not suffix and _parse_sight_count(label[1] or label[2]) == index + 1:
                day["date"] = expected_dates[index]
    return result


def normalize_submission_times(payload: dict[str, Any]) -> dict[str, Any]:
    """Fill only derivable draft times without moving fixed or sourced facts."""
    result = deepcopy(payload)
    for day in result.get("days") or []:
        if not isinstance(day, dict) or not isinstance(day.get("items"), list):
            continue
        items = day["items"]
        cursor = 0
        filled = False
        for index, item in enumerate(items):
            if not isinstance(item, dict) or is_overnight_stay(item):
                continue
            interval = time_range(str(item.get("time_slot") or ""))
            if interval is not None:
                duration = item.get("duration_min")
                source = item.get("source") or {}
                if (
                    duration is None
                    and isinstance(source, dict)
                    and source.get("kind") != "tool"
                ):
                    item["duration_min"] = interval[1] - interval[0]
                    filled = True
                cursor = max(cursor, interval[1])
                continue
            duration = item.get("duration_min")
            source = item.get("source") or {}
            if (
                not isinstance(duration, int)
                or isinstance(duration, bool)
                or duration <= 0
                or item.get("fixed_time") is True
                or not isinstance(source, dict)
                or source.get("kind") == "tool"
            ):
                continue
            later_starts = [
                later_interval[0]
                for later in items[index + 1 :]
                if isinstance(later, dict)
                and (later_interval := time_range(str(later.get("time_slot") or "")))
                is not None
            ]
            start = cursor or 9 * 60
            end = start + duration
            if end >= 24 * 60 or (later_starts and end > min(later_starts)):
                continue
            item["time_slot"] = (
                f"{start // 60:02d}:{start % 60:02d}-"
                f"{end // 60:02d}:{end % 60:02d}"
            )
            cursor = end
            filled = True
        if filled:
            _append_unconfirmed_once(
                result,
                f"{day.get('date') or '日期待确认'}的缺失时间字段已按现有窗口或活动顺序补齐；预约与实际开放时间仍需确认。",
            )
    return result


def shorten_day_overages_flexibly(payload: dict[str, Any]) -> dict[str, Any]:
    """没有任何建议可用时，按需压缩多个可调整活动，把当天压回 720 分钟。

    只压推断性质的活动：已核验交通（source.kind == "tool"）、固定时段项、
    餐饮与住宿一律不动——它们的时长来自证据或用户要求。每个活动保底 30 分钟，
    压缩后同步收窄 time_slot 的结束时间。压不动就原样返回，交给校验器如实报错。
    """
    result = deepcopy(payload)
    for day in result.get("days") or []:
        items = day.get("items")
        if not isinstance(items, list):
            continue
        total = sum(
            item.get("duration_min") or 0
            for item in items
            if isinstance(item, dict)
            and isinstance(item.get("duration_min"), int)
            and not isinstance(item.get("duration_min"), bool)
        )
        excess = total - 720
        if excess <= 0:
            continue
        for item in reversed(items):
            if excess <= 0:
                break
            if not isinstance(item, dict) or item.get("fixed_time") is True:
                continue
            if str(item.get("kind") or "") in {"transport", "meal", "stay"}:
                continue
            source = item.get("source") if isinstance(item.get("source"), dict) else {}
            if source.get("kind") == "tool":
                continue
            duration = item.get("duration_min")
            if not isinstance(duration, int) or isinstance(duration, bool):
                continue
            floor = 30
            if duration <= floor:
                continue
            interval = time_range(str(item.get("time_slot") or ""))
            if interval is None:
                continue
            cut = min(excess, duration - floor)
            new_duration = duration - cut
            start = interval[0]
            end = start + new_duration
            if end >= 24 * 60:
                continue
            item["duration_min"] = new_duration
            item["time_slot"] = (
                f"{start // 60:02d}:{start % 60:02d}-"
                f"{end // 60:02d}:{end % 60:02d}"
            )
            excess -= cut
    return result


def apply_safe_sight_count_repairs(
    payload: dict[str, Any], *, query: str | None = None
) -> dict[str, Any]:
    """用户限定了每日景点数、模型排多了：确定性删减多余景点。

    只处理 daily_sight_count 超上限且不伴随时段冲突的情形，删减严格保守：
    用户点名地点的最后一项、班次事实和固定时段项不动；删完仍达不到上限
    就原样返回，交给校验器继续报错。删掉的内容写进 unconfirmed，不静默消失。

    ``query`` 必须传原始请求：景点数上限写在用户原话里（"每天只安排2至3个景点"），
    只从 request_summary.preferences 拼文本是拿不到的，那样这个修复等于没跑。
    """
    from agent.itinerary.repairs import build_request_text
    from agent.maps.places import (
        activity_places,
        is_rest_or_meal_only_activity,
        normalize_place,
        place_name_matches,
    )
    from agent.planning.requests import daily_sight_count_bounds, requested_places

    result = deepcopy(payload)
    preferences = (result.get("request_summary") or {}).get("preferences") or []
    request_text = query or build_request_text(preferences)
    bounds = daily_sight_count_bounds(request_text)
    if bounds is None or bounds[1] is None:
        return result
    minimum, maximum = bounds

    before = check_itinerary(result, query=request_text, require_answer_structure=False)
    codes = {error.get("code") for error in before.get("field_errors", []) if error.get("code")}
    # 必须确实报了景点数；与"时段结构"类缺陷同存时不动手（删减会改变时长与
    # 排布，容易与那些修复互相打架）。其余缺陷（缺某段交通、铁路未绑定、
    # 地点未定位等）与删减无关，允许共存——严格到"唯一错误"会让模型在提交
    # 阶段永远卡在景点数上，实测两轮都是这样循环的。
    _TIME_SHAPE_CODES = {
        "day_too_long",
        "time_overlap",
        "duration_mismatch",
        "duration_exceeds_window",
        "invalid_time_range",
        "departure_before_activity_end",
        "arrival_after_activity",
        "gap_insufficient",
    }
    if "daily_sight_count" not in codes or (codes - {"daily_sight_count"}) & _TIME_SHAPE_CODES:
        return result

    protected = requested_places(request_text)

    def sight_keys(items: list[dict[str, Any]]) -> set[str]:
        return {
            normalize_place(name)
            for item in items
            if is_sight_kind(str(item.get("kind") or ""))
            for name in activity_places(
                str(item.get("title") or ""), str(item.get("kind") or "activity")
            )
            if normalize_place(name)
        }

    floor = minimum if minimum is not None else 0
    removed: list[str] = []
    for day in result.get("days") or []:
        items = day.get("items")
        if not isinstance(items, list):
            continue
        for index in range(len(items) - 1, -1, -1):
            if len(sight_keys(items)) <= maximum:
                break
            if len(items) <= 1:
                break  # 不允许把当天删空，否则下游校验会缺少可分析的活动
            item = items[index]
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "")
            if (
                not is_sight_kind(kind)
                or is_rest_or_meal_only_activity(str(item.get("title") or ""), kind)
                or item.get("fixed_time") is True
            ):
                continue
            source = item.get("source") if isinstance(item.get("source"), dict) else {}
            # 地点定位（geocode/route）只说明"这是哪儿"，不构成"必须保留"的理由：
            # 真实运行里几乎每个景点都被定位过，按它保护等于配额永远删不动。
            # 班次/时刻这类硬事实仍不参与配额取舍。
            if source.get("kind") == "tool" and str(source.get("tool") or "") not in {
                "data__amap_geocode", "data__amap_route", "open_meteo__geocoding",
            }:
                continue
            title = str(item.get("title") or "")
            names = [name for name in activity_places(title, kind) if name]
            if not names:
                continue
            remaining_items = [
                other for candidate_day in result.get("days") or []
                for other in candidate_day.get("items") or []
                if other is not item
            ]
            if any(
                place_name_matches(wanted, name)
                and not any(
                    place_name_matches(wanted, remaining_name)
                    for other in remaining_items
                    for remaining_name in activity_places(
                        str(other.get("title") or ""), str(other.get("kind") or "activity")
                    )
                )
                for wanted in protected
                for name in names
            ):
                continue  # 用户点名要去的，不删
            remaining_keys = sight_keys(items[:index] + items[index + 1:])
            if not floor <= len(remaining_keys) < len(sight_keys(items)):
                continue
            items.pop(index)
            removed.append(title)

    if not removed:
        return result
    unconfirmed = result.get("unconfirmed")
    if not isinstance(unconfirmed, list):
        unconfirmed = []
        result["unconfirmed"] = unconfirmed
    note = (
        f"按用户每日景点数上限（{maximum} 个）删减了以下重复安排："
        + "、".join(removed)
        + "。已核验交通与点名景点未改动。"
    )
    if note not in unconfirmed:
        unconfirmed.append(note)
    return result


def apply_safe_time_slot_repairs(payload: dict[str, Any]) -> dict[str, Any]:
    """Fill missing/invalid time slots for flexible items from neighbouring facts.

    本地模型修订时反复漏填个别活动的 time_slot，导致 detail_incomplete /
    invalid_time_range 无法收敛。这里只给非固定、非住宿项按相邻有效时段补一个
    保守窗口；任何会引入新校验错误的补全都整体回退，绝不移动已核验事实。
    """
    result = deepcopy(payload)
    days = result.get("days") or []
    if not isinstance(days, list) or not days:
        return result

    def interval(item: dict[str, Any]) -> tuple[int, int] | None:
        return time_range(str(item.get("time_slot") or ""))

    changed = False
    for day in days:
        if not isinstance(day, dict):
            continue
        items = day.get("items") or []
        if not isinstance(items, list):
            continue
        for index, item in enumerate(items):
            if not isinstance(item, dict) or item.get("fixed_time") is True:
                continue
            # 只补"缺失/空"时段；已写出的非法时段（如地图注入的 25:00）保留给
            # 校验与模型处理，避免确定性补全掩盖真实冲突。
            if str(item.get("time_slot") or "").strip() or is_overnight_stay(item):
                continue
            prev = next((interval(items[j]) for j in range(index - 1, -1, -1)
                         if isinstance(items[j], dict) and interval(items[j])), None)
            nxt = next((interval(items[j]) for j in range(index + 1, len(items))
                        if isinstance(items[j], dict) and interval(items[j])), None)
            duration = item.get("duration_min")
            duration = int(duration) if isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration > 0 else 60
            if prev and nxt and prev[1] <= nxt[0]:
                start, end = prev[1], nxt[0]
            elif prev:
                start, end = prev[1], prev[1] + duration
                if nxt and end > nxt[0]:
                    end = nxt[0]
            elif nxt:
                start, end = nxt[0] - duration, nxt[0]
            else:
                start, end = 9 * 60, 9 * 60 + duration
            if not (0 <= start < end < 24 * 60) or end - start < 15:
                continue
            item["time_slot"] = f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"
            if (item.get("source") or {}).get("kind") != "tool":
                item["duration_min"] = end - start
            changed = True
    if not changed:
        return result
    before = check_itinerary(payload, require_answer_structure=False)
    after = check_itinerary(result, require_answer_structure=False)
    before_keys = {(e.get("code"), e.get("path")) for e in before.get("field_errors", [])}
    after_keys = {(e.get("code"), e.get("path")) for e in after.get("field_errors", [])}
    if after_keys - before_keys:
        return deepcopy(payload)
    _append_unconfirmed_once(result, "部分缺失起止时间的非固定活动已按相邻安排自动补齐时段；具体节奏与预约仍需确认。")
    return result


def apply_safe_day_limit_repairs(payload: dict[str, Any], *, request_text: str = "") -> dict[str, Any]:
    """Try conservative reductions without moving visits or route endpoints."""
    from agent.itinerary.experience import _brief_visit_requested, _venue
    from agent.itinerary.repairs import build_request_text

    result = deepcopy(payload)
    preferences = (result.get("request_summary") or {}).get("preferences") or []
    request_text = request_text + "。" + build_request_text(preferences)
    if re.search(r"\d{1,2}[:：]\d{2}|(?:必须|固定|准时).{0,10}\d+[点时]", request_text):
        return result
    protected_places = set(requested_places(request_text)) | set(requested_places(build_request_text([request_text])))
    before = check_itinerary(result, query=request_text, require_answer_structure=False)
    confirmed_places = {
        place["id"]: place for place in result.get("map_places") or []
        if isinstance(place, dict) and place.get("id") and place.get("geo")
        and isinstance(place.get("source"), dict)
        and place["source"].get("kind") == "tool" and place["source"].get("evidence_id")
    }

    def minimum_minutes(item: dict[str, Any]) -> int:
        text = request_text + " " + str(item.get("tips") or "")
        floor = 60 if _venue(item) and not _brief_visit_requested(text) else 30
        for minutes in re.findall(r"(?:至少|不少于|最少|最低|建议预留)\s*(\d+)\s*分钟", text):
            floor = max(floor, int(minutes))
        return floor

    def reducible(item: dict[str, Any]) -> bool:
        title = str(item.get("title") or "")
        source = item.get("source") or {}
        return not (
            item.get("fixed_time") is True
            or not isinstance(source, dict) or source.get("kind") == "tool"
            or str(item.get("kind") or "").casefold() in _NON_SIGHT_KINDS
            or _TRAIN_CODE.search(title)
            or ambiguous_activity_place_title(title)
            or len(activity_places(title, str(item.get("kind") or "activity"))) > 1
            or re.search(r"高铁|列车|火车|航班|轮渡|游船|早餐|午餐|晚餐|用餐|午休|休息|住宿", title)
            or _FIXED_TIME_WORDS.search(title + " " + str(item.get("tips") or ""))
            or re.search(r"已预订|已支付|不可退", str(item.get("tips") or ""))
            or any(
                place_name_matches(place, request_text)
                for place in activity_places(re.sub(r"可选|机动", "", title), str(item.get("kind") or "activity"))
            )
            or any(
                place_name_matches(wanted, place) or place_name_matches(wanted, title)
                for wanted in protected_places
                for place in activity_places(title, str(item.get("kind") or "activity"))
            )
        )

    def duplicate_key(item: dict[str, Any]) -> tuple[str, str] | None:
        ids = item.get("place_ids") or []
        names = activity_places(str(item.get("title") or ""), str(item.get("kind") or "activity"))
        if len(ids) != 1 or len(names) != 1 or ids[0] not in confirmed_places:
            return None
        name = normalize_place(names[0])
        if name != normalize_place(confirmed_places[ids[0]].get("name") or ""):
            return None
        return ids[0], name

    seen_candidates: set[str] = set()
    for original_error in before.get("field_errors", []):
        if original_error.get("code") != "day_too_long":
            continue
        path = str(original_error.get("path") or "")
        if not re.fullmatch(r"/days/\d+/items", path):
            continue
        day_index = int(path.split("/")[2])
        day_original = deepcopy(result)
        while True:
            current = check_itinerary(result, query=request_text, require_answer_structure=False)
            error = next((e for e in current["field_errors"] if e.get("code") == "day_too_long" and e.get("path") == path), None)
            if error is None:
                break
            excess = error["actual"] - error["expected"]
            items = result["days"][day_index]["items"]
            optional, duplicates = [], []
            seen_places: set[tuple[str, str]] = set()
            for earlier_day in result["days"][:day_index]:
                seen_places.update(key for item in earlier_day["items"] if (key := duplicate_key(item)))
            for index, item in enumerate(items):
                key = duplicate_key(item)
                repeated = key is not None and key in seen_places
                if key is not None:
                    seen_places.add(key)
                if not reducible(item):
                    continue
                if re.search(r"可选|机动|自由活动", f"{item.get('title') or ''} {item.get('tips') or ''}"):
                    optional.append(index)
                elif repeated and not re.search(r"重游|复访|再次|再去|两次|二次|多次|每天|每日", request_text):
                    duplicates.append(index)

            suggestions = error.get("suggested_changes", [])
            candidates = []
            for indexes in (optional, duplicates):
                for suggestion in suggestions:
                    match = re.fullmatch(rf"{re.escape(path)}/(\d+)/time_slot", str(suggestion.get("path") or ""))
                    if match and int(match[1]) in indexes:
                        candidates.append((int(match[1]), suggestion.get("value")))
                for index in reversed(indexes):
                    interval = time_range(str(items[index].get("time_slot") or ""))
                    if interval:
                        end = interval[1] - min(excess, max(0, interval[1] - interval[0] - minimum_minutes(items[index])))
                        candidates.append((index, f"{interval[0] // 60:02d}:{interval[0] % 60:02d}-{end // 60:02d}:{end % 60:02d}"))

            accepted = False
            for item_index, value in candidates:
                item = items[item_index]
                old_interval = time_range(str(item.get("time_slot") or ""))
                interval = time_range(str(value or ""))
                floor = minimum_minutes(item)
                if not old_interval or not interval or interval[0] != old_interval[0] or not floor <= interval[1] - interval[0] < old_interval[1] - old_interval[0]:
                    continue
                candidate = deepcopy(result)
                changed = candidate["days"][day_index]["items"][item_index]
                changed.update(time_slot=value, duration_min=interval[1] - interval[0])
                fingerprint = json.dumps(candidate["days"], sort_keys=True, ensure_ascii=False)
                if fingerprint in seen_candidates:
                    continue
                seen_candidates.add(fingerprint)
                after = check_itinerary(candidate, query=request_text, require_answer_structure=False)
                if not _day_limit_candidate_improves(current["field_errors"], after["field_errors"], path):
                    continue
                _append_unconfirmed_once(candidate, f"{result['days'][day_index].get('date') or day_index + 1}的未锁定{'可选' if item_index in optional else '重复地点'}活动“{item.get('title')}”缩短{old_interval[1] - interval[1]}分钟；保留首次游览、餐休与交通，请确认游览节奏。")
                result = candidate
                accepted = True
                break
            if not accepted:
                result = day_original
                break
    return result


def _day_limit_candidate_improves(before: list[dict[str, Any]], after: list[dict[str, Any]], path: str) -> bool:
    """A smaller day deficit must not hide a new path or a larger route gap."""
    old = next(error for error in before if error.get("code") == "day_too_long" and error.get("path") == path)
    remaining = next((error for error in after if error.get("code") == "day_too_long" and error.get("path") == path), None)
    if remaining and remaining.get("actual", old["actual"]) >= old["actual"]:
        return False
    previous = list(before)
    for error in after:
        match = next((candidate for candidate in previous if all(
            candidate.get(key) == error.get(key)
            for key in ("code", "path", "related_paths", "expected", "leg_id", "from_place_id", "to_place_id")
        )), None)
        if match is None:
            return False
        previous.remove(match)
        for key in ("deficit_min", "actual", "required_min"):
            if isinstance(error.get(key), (int, float)) and isinstance(match.get(key), (int, float)) and error[key] > match[key]:
                return False
        if isinstance(error.get("available_min"), (int, float)) and isinstance(match.get("available_min"), (int, float)) and error["available_min"] < match["available_min"]:
            return False
    return True


def normalize_planned_times(payload: dict[str, Any], *, fit_verified: bool = False) -> dict[str, Any]:
    """Calculate planned durations only; verified travel durations remain facts."""
    result = deepcopy(payload)
    if fit_verified:
        for day in result.get("days") or []:
            updates, cursor = [], 0
            for item in day.get("items") or []:
                interval = time_range(str(item.get("time_slot") or ""))
                if not interval or is_overnight_stay(item):
                    continue
                start, end = interval
                verified = (item.get("source") or {}).get("kind") == "tool"
                duration = item.get("duration_min")
                needed = max(end - start, duration) if verified and isinstance(duration, (int, float)) and not isinstance(duration, bool) else end - start
                if _preserve_scheduled_time(item):
                    if start < cursor or needed > end - start:
                        updates = []
                        break
                else:
                    # Allocate time around facts; never shorten verified duration.
                    start = max(start, cursor)
                    end = start + int(needed)
                    if end >= 24 * 60:
                        updates = []
                        break
                cursor = end
                if (start, end) != interval:
                    updates.append((item, f"{start // 60:02}:{start % 60:02}-{end // 60:02}:{end % 60:02}"))
            if updates:
                for item, window in updates:
                    item["time_slot"] = window
                result.setdefault("unconfirmed", []).append(f"{day.get('date', '')}的非固定计划时段已按核验耗时扩展并顺延；预约与班次匹配仍需确认，未缩短真实交通耗时。")
    for day in result.get("days") or []:
        for item in day.get("items") or []:
            interval = time_range(str(item.get("time_slot") or ""))
            if interval and (item.get("source") or {}).get("kind") != "tool" and not is_overnight_stay(item):
                item["duration_min"] = interval[1] - interval[0]
    return result


def fit_flexible_arrival(
    payload: dict[str, Any],
    *,
    messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Repair one scheduling conflict at a time and recheck the whole day."""
    from agent.itinerary.schedule import (
        ADVISORY_ACTIVITY_TOOLS,
        _departure_repair_blocked,
        route_schedule_check,
    )

    result = deepcopy(payload)
    try:
        Itinerary.model_validate(result)
    except ValidationError:
        return result
    for _ in range(12):
        itinerary = Itinerary.model_validate(result)
        conflicts, _ = route_schedule_check(itinerary, messages=messages)
        if not conflicts:
            break
        changed = False
        for conflict in conflicts:
            if conflict["code"] not in {"arrival_after_activity", "departure_before_activity_end", "gap_insufficient"}:
                continue
            suggestion = next((change for change in conflict.get("suggested_changes", []) if change["kind"] == "shift_later_items"), None)
            if suggestion is not None:
                day_index = int(conflict["path"].split("/")[2])
                day_items = result["days"][day_index]["items"]
                items = day_items[suggestion["from_index"]:suggestion.get("until_index")]
                updates = []
                for item in items:
                    interval = time_range(str(item.get("time_slot") or ""))
                    if interval is None or interval[1] + suggestion["by_min"] >= 1440:
                        updates = []
                        break
                    start, end = (minute + suggestion["by_min"] for minute in interval)
                    updates.append((item, f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"))
                if updates:
                    extension = suggestion.get("extend_transfer")
                    if extension:
                        transfer = day_items[extension["item_index"]]
                        start = time_range(transfer["time_slot"])[0]
                        end = extension["end_min"]
                        transfer["time_slot"] = f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"
                        transfer["duration_min"] = end - start
                    for item, window in updates:
                        item["time_slot"] = window
                        source = item.get("source") or {}
                        if source.get("kind") == "tool" and not source.get("evidence_id") and source.get("tool") not in ADVISORY_ACTIVITY_TOOLS:
                            _mark_schedule_adjustment(item, ADVISORY_ACTIVITY_TOOLS)
                    _append_unconfirmed_once(
                        result,
                        f"第{day_index + 1}天非固定活动已按核验交通耗时与接驳缓冲顺延；实际班次、预约及返程衔接仍须通过最终校验。",
                    )
                    changed = True
                    break
                if conflict["code"] == "arrival_after_activity" and _fit_midnight_arrival_shift(
                    result, day_index, suggestion, conflicts, messages,
                ):
                    changed = True
                    break
                continue

            compression = next((change for change in conflict.get("suggested_changes", []) if change["kind"] == "compress_optional_activities"), None)
            if compression is not None and _apply_optional_compression(result, compression, ADVISORY_ACTIVITY_TOOLS):
                changed = True
                break

            shorter = next((change for change in conflict.get("suggested_changes", []) if change["kind"] == "shorten_optional_activity"), None)
            if shorter is not None:
                parts = shorter["path"].split("/")
                item = result["days"][int(parts[2])]["items"][int(parts[4])]
                interval = time_range(str(item.get("time_slot") or ""))
                if interval and not _departure_repair_blocked(item) and interval[1] - interval[0] - shorter["by_min"] >= 30:
                    end = interval[1] - shorter["by_min"]
                    item["time_slot"] = f"{interval[0] // 60:02d}:{interval[0] % 60:02d}-{end // 60:02d}:{end % 60:02d}"
                    item["duration_min"] = end - interval[0]
                    _mark_schedule_adjustment(item, ADVISORY_ACTIVITY_TOOLS)
                    _append_unconfirmed_once(
                        result,
                        f"{item['title']}的未锁定游览时长已缩短{shorter['by_min']}分钟以预留真实接驳时间；请确认是否接受此游览节奏。",
                    )
                    changed = True
                    break
        if not changed:
            break
    return result


def _fit_midnight_arrival_shift(
    result: dict[str, Any], day_index: int, suggestion: dict[str, Any],
    conflicts: list[dict[str, Any]], messages: list[dict[str, Any]] | None,
) -> bool:
    from agent.itinerary.locks import is_time_locked
    from agent.itinerary.routes import _user_requested_duration
    from agent.itinerary.schedule import _departure_repair_blocked, route_schedule_check
    from agent.schemas import DayItem

    trial = deepcopy(result)
    items = trial["days"][day_index]["items"]
    first, stop = suggestion["from_index"], suggestion.get("until_index", len(items))
    texts = [message["content"] for message in messages or []
             if is_user_request(message) and isinstance(message.get("content"), str)]
    windows = [time_range(str(item.get("time_slot") or "")) for item in items[first:stop]]
    if not windows or not all(windows):
        return False
    if any(_departure_repair_blocked(item) or is_time_locked(item)
           or _user_supports_fixed_time(item, texts) for item in items[first:stop]):
        return False
    cuts: dict[int, int] = {}
    gaps: dict[int, int] = {}
    for offset, (_, end) in enumerate(windows):
        needed = end + suggestion["by_min"] - sum(cuts.values()) - sum(gaps.values()) - 1439
        for index in range(first + offset, first, -1):
            if needed <= 0:
                break
            available = max(0, windows[index - first][0] - windows[index - first - 1][1] - gaps.get(index, 0))
            take = min(needed, available)
            if take:
                gaps[index] = gaps.get(index, 0) + take
                needed -= take
        for index in range(first + offset, first - 1, -1):
            if needed <= 0:
                break
            item = items[index]
            if (item.get("source", {}).get("kind") != "inference"
                    or item.get("source", {}).get("tool") or item.get("source", {}).get("evidence_id")
                    or item.get("place_ids") or item.get("geo")
                    or not is_sight_kind(item.get("kind"))
                    or not re.fullmatch(r"(?:自由活动|自由时间|机动时间)", str(item.get("title") or ""))
                    or re.search(r"餐|饭|用膳|休息|午休|睡眠", str(item.get("tips") or ""))
                    or _user_requested_duration(DayItem.model_validate(item), texts, all_visits=True)):
                continue
            start, finish = windows[index - first]
            cut = min(needed, max(0, finish - start - 30 - cuts.get(index, 0)))
            if cut:
                cuts[index] = cuts.get(index, 0) + cut
                needed -= cut
        if needed > 0:
            return False
    if not cuts and not gaps:
        return False
    shift = suggestion["by_min"]
    for index, (start, end) in enumerate(windows, first):
        shift -= gaps.get(index, 0)
        start += shift
        shift -= cuts.get(index, 0)
        end += shift
        items[index]["time_slot"] = f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"
        if index in cuts:
            items[index]["duration_min"] = end - start
    occupied = sorted(window for item in items if (window := time_range(str(item.get("time_slot") or ""))))
    if any(left[1] > right[0] for left, right in pairwise(occupied)):
        return False
    before = {(row["code"], row["path"]): row.get("deficit_min", 0) for row in conflicts}
    after, _ = route_schedule_check(Itinerary.model_validate(trial), messages=messages)
    if any((row["code"], row["path"]) not in before
           or row.get("deficit_min", 0) > before[(row["code"], row["path"])] for row in after):
        return False
    if any(row["code"] == "arrival_after_activity"
           and row["path"] == f"/days/{day_index}/items/{first}/time_slot" for row in after):
        return False
    result["days"][day_index] = trial["days"][day_index]
    _append_unconfirmed_once(
        result, f"第{day_index + 1}天抵达后安排已顺延；为避免跨午夜，空档共缩短{sum(gaps.values())}分钟，"
        f"未锁定自由活动共压缩{sum(cuts.values())}分钟，每段至少保留30分钟；"
        "用餐、休息和交通时长未缩短，实际接驳仍需核验，请确认是否接受此节奏。",
    )
    return True


def _apply_optional_compression(
    result: dict[str, Any],
    compression: dict[str, Any],
    advisory_tools: set[str],
) -> bool:
    from agent.itinerary.schedule import _departure_repair_blocked

    parts = compression["path"].split("/")
    day_index = int(parts[2])
    trial = deepcopy(result)
    items = trial["days"][day_index]["items"]
    changes = []
    for reduction in sorted(compression["reductions"], key=lambda value: value["item_index"], reverse=True):
        item_index = int(reduction["item_index"])
        by_min = int(reduction["by_min"])
        item = items[item_index]
        interval = time_range(str(item.get("time_slot") or ""))
        if interval is None or _departure_repair_blocked(item) or interval[1] - interval[0] - by_min < 30:
            return False
        suffix = []
        for later in items[item_index + 1 : int(compression["last_index"]) + 1]:
            later_interval = time_range(str(later.get("time_slot") or ""))
            if is_overnight_stay(later) or _departure_repair_blocked(later):
                return False
            if later_interval is None:
                continue
            start, end = (minute - by_min for minute in later_interval)
            if start < 0 or end <= start:
                return False
            suffix.append((later, start, end))
        end = interval[1] - by_min
        item["time_slot"] = f"{interval[0] // 60:02d}:{interval[0] % 60:02d}-{end // 60:02d}:{end % 60:02d}"
        item["duration_min"] = end - interval[0]
        _mark_schedule_adjustment(item, advisory_tools)
        for later, start, end in suffix:
            later["time_slot"] = f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"
        changes.append((str(item.get("title") or "游览"), by_min))
    if not changes:
        return False
    result["days"][day_index] = trial["days"][day_index]
    total = sum(minutes for _, minutes in changes)
    details = "、".join(f"{title}缩短{minutes}分钟" for title, minutes in reversed(changes))
    _append_unconfirmed_once(
        result,
        f"第{day_index + 1}天返程衔接需要压缩未锁定游览共{total}分钟（{details}），后续餐休及游览时段已前移；请确认是否接受此节奏。",
    )
    return True


def _mark_schedule_adjustment(item: dict[str, Any], advisory_tools: set[str]) -> None:
    source = item.get("source")
    if not isinstance(source, dict):
        source = {"kind": "inference"}
    source = dict(source)
    is_advisory = source.get("kind") == "tool" and source.get("tool") in advisory_tools
    confidence = source.get("confidence")
    confidence = min(confidence, 0.5) if isinstance(confidence, (int, float)) and not isinstance(confidence, bool) else 0.5
    source.update(kind="inference", tool=None, confidence=confidence)
    source["note"] = (
        "小红书停留时长是参考建议；为衔接已核验返程班次调整了当前计划时长，需用户确认。"
        if is_advisory
        else "游览时段与停留时长属于行程推断；为衔接已核验返程班次调整，需用户确认。"
    )
    item["source"] = source


def check_itinerary(
    payload: dict[str, Any],
    *,
    query: str = "",
    messages: list[dict[str, Any]] | None = None,
    require_answer_structure: bool = True,
    defer_minimum_sights: bool = False,
    require_experience: bool = False,
) -> dict[str, Any]:
    if messages is None:
        messages = active_validation_messages.get()
    try:
        itinerary = Itinerary.model_validate(payload)
    except ValidationError as error:
        field_errors = []
        for item in error.errors(include_input=False, include_url=False)[:20]:
            path = "/" + "/".join(str(part) for part in item["loc"])
            if len(item["loc"]) == 2 and item["loc"][0] == "transport" and "self_arranged" in item["msg"]:
                leg = (payload.get("transport") or [])[item["loc"][1]]
                fields = [field for field in ("route_steps", "alternatives") if leg.get(field)]
                if fields:
                    field_errors.extend({"code": "self_arranged_structure", "path": f"{path}/{field}",
                        "related_paths": [path], "message": f"self_arranged的{field}必须为[]；方式建议放recommended_mode；已有路线事实需保留时改为pending重新核验。"}
                        for field in fields)
                    continue
            detail = {"code": "schema_invalid", "path": path, "message": item["msg"]}
            if item["loc"][-1:] == ("source",):
                detail.update(expected_type="object", example={"kind": "inference"},
                              message=item["msg"] + "；source必须为JSON对象并包含kind（tool/knowledge/inference）；未核验可用{\"kind\":\"inference\"}，不得写成字符串或空对象。")
            elif item["loc"][-2:] == ("source", "kind"):
                detail.update(expected_type="tool | knowledge | inference", example="inference",
                              message=item["msg"] + "；kind必须是tool、knowledge或inference字符串，未核验使用inference。")
            elif item["loc"][-1:] == ("transfer_status",):
                detail.update(expected_type="null | self_arranged", example=None,
                              message=item["msg"] + "；transfer_status仅允许null或self_arranged；交通核验状态填写transport[].status。")
            field_errors.append(detail)
        return {
            "valid": False,
            "issues": [
                f"schema_invalid: {'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
                for item in error.errors(include_input=False, include_url=False)[:20]
            ],
            "field_errors": field_errors,
        }

    issues: list[str] = []
    warnings: list[dict[str, Any]] = []
    issues.extend(
        detail_issues(itinerary, require_answer_structure=require_answer_structure, messages=messages)
    )
    field_errors: list[dict[str, Any]] = []

    def reject(code: str, path: str, message: str, **details: Any) -> None:
        issues.append(f"{code}: {message}")
        field_errors.append({"code": code, "path": path, "message": message, **details})

    from agent.itinerary.constraints import accommodation_budget_conflicts

    _check_requested_date_structure(itinerary, query or active_request_query.get(), reject)
    for code, message in accommodation_budget_conflicts(itinerary, query):
        reject(code, "/budget_estimate", message)

    _check_requested_places(itinerary, payload, query, reject)
    _check_excluded_places(itinerary, query, reject)
    def advise(code: str, path: str, message: str, **details: Any) -> None:
        warnings.append({"code": code, "path": path, "message": message, **details})

    _check_requested_rest(itinerary, query or active_request_query.get(), advise)
    if require_experience:
        for finding in delivery_experience_errors(itinerary.model_dump(mode="json"), query or active_request_query.get()):
            reject(finding.pop("code"), finding.pop("path"), finding.pop("message"), **finding)

    wanted_places = requested_places(query)
    overlap_protected_places = _overlap_protected_places(query, messages)
    # 原话优先于模型偏好；独立调用工具时才回退到结构化偏好。
    repeat_query = query or active_request_query.get()
    if not repeat_query:
        from agent.itinerary.repairs import build_request_text

        repeat_query = build_request_text(itinerary.request_summary.preferences)
    repeat_allowed_places = requested_places(repeat_query)
    if "\n本次补充：" in repeat_query:
        tail = repeat_query.rsplit("\n本次补充：", 1)[-1]
        if (
            excluded_requested_places(tail)
            and requested_places(tail)
            and not re.search(r"复访|重游|第二次|再次|两次|二次|两天都|每天都|连续两天", tail)
        ):
            tail_new = requested_places(tail)
            repeat_allowed_places = [
                p for p in repeat_allowed_places
                if not any(place_name_matches(p, n) or place_name_matches(n, p) for n in tail_new)
            ]

    _check_daily_sight_count(itinerary, query, defer_minimum_sights, reject)
    daily_sight_bounds = daily_sight_count_bounds(query)

    parsed_dates = _check_day_activities(
        itinerary, wanted_places, repeat_allowed_places, overlap_protected_places,
        daily_sight_bounds, reject,
    )

    for previous, current in pairwise(parsed_dates):
        if current - previous != timedelta(days=1):
            issues.append(
                f"date_not_contiguous: {previous.isoformat()} -> {current.isoformat()}"
            )

    estimate = itinerary.budget_estimate
    limit = itinerary.request_summary.budget_cny
    if estimate and limit is not None and estimate.total_cny > limit:
        warnings.append({
            "code": "budget_exceeded",
            "path": "/budget_estimate",
            "message": (
                f"预算估算 {estimate.total_cny:g} 元超过用户上限 {limit:g} 元，"
                f"超出 {estimate.total_cny - limit:g} 元；保留真实费用，请调整可选开销或预算。"
            ),
            "actual": estimate.total_cny,
            "expected": limit,
            "breakdown_total": round(sum(line.amount_cny or 0 for line in estimate.breakdown), 2),
        })
    if estimate:
        for index, line in enumerate(estimate.breakdown):
            if (line.amount_cny is not None and line.unit_price_cny is not None and line.quantity is not None
                    and not formula_matches(line.unit_price_cny, line.quantity, line.amount_cny)):
                reject("budget_formula_mismatch", f"/budget_estimate/breakdown/{index}",
                       f"{line.item}单价×数量为{line.unit_price_cny * line.quantity:g}元，与小计{line.amount_cny:g}元不符；请同步单价、数量和小计。")
        breakdown_total = round(sum(line.amount_cny or 0 for line in estimate.breakdown), 2)
        if round(estimate.total_cny, 2) != breakdown_total:
            issues.append(
                f"budget_breakdown_mismatch: {estimate.total_cny} != {breakdown_total}"
            )
    known_messages = {f"{error['code']}: {error['message']}" for error in field_errors}
    for issue in issues:
        if issue in known_messages:
            continue
        code = issue.split(":", 1)[0]
        match = re.search(r"(?:days|transport)\[\d+\](?:\.[a-z_]+(?:\[\d+\])?)*", issue)
        path = "/" + re.sub(r"\[(\d+)\]", r"/\1", match.group()).replace(".", "/") if match else (
            "/budget_estimate" if code.startswith("budget") or "budget_estimate" in issue else "/transport" if "transport" in issue else "/answer" if "answer" in issue else "/days"
        )
        for fragment, field in (("缺少备选交通", "alternatives"), ("缺少主方案", "route_steps"),
                                ("缺少建议出发时间", "departure_window"), ("执行说明过短", "instruction"),
                                ("缺少明确起止时间", "time_slot"), ("缺少正数停留时长", "duration_min"),
                                ("缺少执行建议", "tips")):
            if fragment in issue:
                path += "/" + field
                break
        field_errors.append({"code": code, "path": path, "message": issue})
    from agent.itinerary.schedule import route_schedule_check

    schedule_conflicts, schedule_warnings = route_schedule_check(
        itinerary, messages=messages if messages else [{"role": "user", "content": query}],
    )
    for conflict in schedule_conflicts:
        reject(
            conflict["code"],
            conflict["path"],
            conflict["message"],
            **{key: value for key, value in conflict.items() if key not in {"code", "path", "message"}},
        )
    from agent.itinerary.attractions import rule_conflicts

    _, official_conflicts = rule_conflicts(itinerary.model_dump(mode="json"))
    for conflict in official_conflicts:
        reject(conflict["code"], conflict["path"], conflict["message"])
    result = {
        "valid": not issues,
        "issues": issues,
        "itinerary": itinerary.model_dump(mode="json"),
        "field_errors": field_errors,
    }
    warnings.extend(schedule_warnings)
    if warnings:
        result["warnings"] = warnings
    return result


def _check_requested_date_structure(
    itinerary: Itinerary, query: str | None, reject: Callable[..., None]
) -> None:
    """Bind the generated calendar to explicit request dates before fact validation."""
    if not query:
        return
    from agent.planning.intent import parse_intent, requested_day_dates

    expected_dates = requested_day_dates(parse_intent(query))
    if not expected_dates or not itinerary.days:
        return
    expected_count = len(expected_dates)
    actual_dates = [day.date for day in itinerary.days]
    if len(actual_dates) != expected_count:
        reject(
            "request_day_count", "/days",
            f"用户要求 {expected_count} 天，当前日程包含 {len(actual_dates)} 天；"
            "先恢复正确行期，再核验天气、铁路和每日安排。",
            actual=len(actual_dates), expected=expected_count,
        )
    for index, expected in enumerate(expected_dates[:len(actual_dates)]):
        if actual_dates[index] != expected:
            reject(
                "request_date_mismatch", f"/days/{index}/date",
                f"第 {index + 1} 天应为 {expected}，当前为 {actual_dates[index]}；"
                "不得通过倒序、重复或改换日期绕过证据核验。",
                actual=actual_dates[index], expected=expected,
            )


def delivery_experience_errors(payload: dict, query: str) -> list[dict]:
    from agent.itinerary.experience import experience_findings
    from agent.planning.intent import is_travel_request

    if not query or not is_travel_request(query):
        return []
    errors = []
    for finding in experience_findings(payload, query):
        if finding["code"] not in {"missing_meal", "empty_day"}:
            continue
        index = finding["day_index"]
        related = [f"/transport/{n}/departure_window" for n, leg in enumerate(payload.get("transport") or [])
                   if isinstance(leg, dict) and leg.get("day_index") == index
                   and (leg.get("source") or {}).get("tool") != _RAIL_TOOL_NAME]
        if finding["code"] == "empty_day":
            from agent.itinerary.experience import has_dated_visits

            if not has_dated_visits(query):
                related.extend(f"/days/{n}/items" for n in range(len(payload.get("days") or [])) if n != index)
        errors.append({"code": finding["code"], "path": f"/days/{index}/items",
            "message": finding["message"] + "请结合本日活动一次修正，保留用户点名地点、锁定安排和真实班次。",
            "related_paths": related})
    return errors


def _check_requested_rest(
    itinerary: Itinerary, query: str, reject: Callable[..., None],
) -> None:
    from agent.itinerary.experience import (
        _rest_minutes,
        experience_findings,
        requested_midday_rest,
    )

    if not requested_midday_rest(query):
        return

    payload = itinerary.model_dump(mode="json")
    for finding in experience_findings(payload, query):
        if finding["code"] != "missing_requested_rest":
            continue
        day_index = finding["day_index"]
        related_paths = [
            f"/transport/{index}/departure_window"
            for index, leg in enumerate(itinerary.transport)
            if leg.day_index == day_index and leg.source.tool != _RAIL_TOOL_NAME
            and str(leg.mode).casefold() not in {"rail", "train", "flight"}
        ]
        reject(
            finding["code"], f"/days/{day_index}/items",
            finding["message"]
            + f"可按体力就近休息约{_rest_minutes(query)}分钟，也可不单独安排午休；"
            "此项仅作建议，不影响交付，不为午休反复调整日程。已锁定预约和真实班次保持原样。",
            related_paths=related_paths,
            actual=finding["actual"], expected=finding["expected"], allowed_window=finding["allowed_window"],
        )


def _check_requested_places(
    itinerary: Itinerary, payload: dict[str, Any], query: str,
    reject: Callable[..., None],
) -> None:
    for name in missing_requested_places(query, payload):
        matching_items = [
            (day_index, item_index, item)
            for day_index, day in enumerate(itinerary.days)
            for item_index, item in enumerate(day.items)
            if any(
                place_name_matches(name, place)
                for place in activity_places(item.title, item.kind)
            )
        ]
        repair_item = next(
            (
                entry for entry in matching_items
                if ambiguous_activity_place_title(entry[2].title)
            ),
            matching_items[0] if matching_items else None,
        )
        if repair_item is not None:
            path = f"/days/{repair_item[0]}/items/{repair_item[1]}/title"
        else:
            day_index = next((
                index for index, day in enumerate(itinerary.days)
                if any(name in item.title for item in day.items)
            ), 0)
            path = f"/days/{day_index}/items"
        from agent.maps.places import subplace_candidates

        alternatives = subplace_candidates(name)
        hint = (
            f"可改用该片区内可定位的景点：{'、'.join(alternatives)}。"
            if alternatives
            else ""
        )
        reject(
            "requested_place_missing", path,
            f"用户明确想去{name}，日程中没有该景点；道路、入口或其他景点不能代替。"
            f"{hint}请在指定日期安排一个具体景点并保留其他已确认安排，"
            "不要只改tips或待确认项。",
            expected=name,
        )


def _check_excluded_places(
    itinerary: Itinerary, query: str, reject: Callable[..., None],
) -> None:
    excluded = excluded_requested_places(query)
    if not excluded:
        return
    wanted = requested_places(query)
    active_excluded = [
        ex for ex in excluded
        if not any(place_name_matches(ex, w) or place_name_matches(w, ex) for w in wanted)
    ]
    if not active_excluded:
        return
    for day_index, day in enumerate(itinerary.days):
        for item_index, item in enumerate(day.items):
            if not is_sight_kind(item.kind) or is_rest_or_meal_only_activity(item.title, item.kind):
                continue
            places = [name for name in activity_places(item.title, item.kind) if name] or [item.title]
            matched_ex = next(
                (
                    ex
                    for ex in active_excluded
                    for actual in places
                    if place_name_matches(ex, actual) or place_name_matches(actual, ex)
                ),
                None,
            )
            if matched_ex is not None:
                reject(
                    "excluded_place_present",
                    f"/days/{day_index}/items/{item_index}/title",
                    f"用户已明确要求取消/不去「{matched_ex}」，日程中不得保留「{item.title}」；"
                    "请直接删除该项，不要擅自替换为其他未要求景点。",
                    expected=matched_ex,
                    actual=item.title,
                )


def _overlap_protected_places(
    query: str, messages: list[dict[str, Any]] | None,
) -> list[str]:
    overlap_protected_places: list[str] = []
    user_texts = [
        message["content"]
        for message in messages or []
        if isinstance(message, dict)
        and is_user_request(message)
        and isinstance(message.get("content"), str)
    ]
    for user_text in [*user_texts, query]:
        excluded = _place_wishes(user_text, negated=True)
        overlap_protected_places = [
            name for name in overlap_protected_places
            if not any(place_name_matches(name, cancelled) for cancelled in excluded)
        ]
        for name in requested_places(user_text):
            if not any(place_name_matches(name, saved) for saved in overlap_protected_places):
                overlap_protected_places.append(name)
    return overlap_protected_places


def _check_daily_sight_count(
    itinerary: Itinerary, query: str, defer_minimum_sights: bool,
    reject: Callable[..., None],
) -> None:
    from agent.itinerary.experience import _free_slot, sight_count
    from agent.itinerary.locks import is_time_locked
    from agent.maps.places import is_unspecified_area_visit

    explicit_cap = daily_sight_count_bounds(query, explicit_maximum=True)
    daily_sight_bounds = explicit_cap or daily_sight_count_bounds(query)
    if daily_sight_bounds is not None:
        minimum, maximum = daily_sight_bounds
        if minimum is not None and minimum > 1 and "\n本次补充：" in query:
            tail = query.rsplit("\n本次补充：", 1)[-1]
            if (
                excluded_requested_places(tail)
                and not requested_places(tail)
                and daily_sight_count_bounds(tail) is None
            ):
                minimum = 1
        for day_index, day in enumerate(itinerary.days):
            count = sight_count([item.model_dump(mode="json") for item in day.items])
            below_minimum = minimum is not None and count < minimum
            if explicit_cap and maximum is not None and count > maximum:
                reject(
                    "daily_sight_count", f"/days/{day_index}/items",
                    f"{day.date} 当前有{count}个去重景点，用户明确限制每天最多{maximum}个；"
                    "请删减可选景点，保留用户指定地点、预订和已核验班次，并复核相邻接驳及步行。",
                    actual=count, expected={"min": minimum, "max": maximum},
                )
                continue
            # 提交阶段尚无完整地图证据，先交给 finalize 补 rest 槽位；最终校验仍检查下限。
            if below_minimum and defer_minimum_sights:
                continue
            if not below_minimum:
                continue
            if minimum is not None and maximum is not None:
                requested_count = f"{minimum}至{maximum}个"
            elif minimum is not None:
                requested_count = f"至少{minimum}个"
            else:
                requested_count = f"最多{maximum}个"
            suggested_changes = []
            missing_sight_count = (
                minimum - count
                if below_minimum and minimum is not None
                else 0
            )
            candidate_window = None
            if missing_sight_count:
                candidate_window = _free_slot(itinerary.model_dump(mode="json"), day_index, 60, 0, 1440)
                rest_slots = [
                    (item_index, item)
                    for item_index, item in enumerate(day.items)
                    if (item.kind == "rest" or is_unspecified_area_visit(item.title))
                    and not is_time_locked(item.model_dump())
                    and not re.search(r"午休|午间|午餐|午饭|中午|饭后", item.title)
                    and time_range(item.time_slot) is not None
                ]
                if len(rest_slots) >= missing_sight_count:
                    for item_index, item in rest_slots[:missing_sight_count]:
                        suggested_item = item.model_dump(
                            mode="json", exclude_none=True
                        )
                        suggested_item.update(
                            kind="sightseeing",
                            geo=None,
                            place_ids=[],
                            tips=None,
                            source={
                                "kind": "inference",
                                "tool": None,
                                "note": "此时段须替换为一个新的具体景点，等待重新定位核验。",
                            },
                        )
                        suggested_changes.append({
                            "path": f"/days/{day_index}/items/{item_index}",
                            "value": suggested_item,
                            "reason": (
                                "保留该时段并替换为本日未安排的具体景点；"
                                "清除旧地点证据，供系统重新定位核验。"
                            ),
                        })
            reject(
                "daily_sight_count",
                f"/days/{day_index}/items",
                f"{day.date} 当前有{count}个去重景点，用户要求每天安排{requested_count}景点；"
                "请增加实际可定位的景点，不能用餐饮、休息、交通或重复地点凑数。",
                actual=count,
                expected={"min": minimum, "max": maximum},
                suggested_changes=suggested_changes,
                safe_suggestion_only=False,
                **({"candidate_visit_window": "-".join(f"{point // 60:02d}:{point % 60:02d}" for point in candidate_window)}
                   if candidate_window else {}),
            )


def _check_day_activities(
    itinerary: Itinerary, wanted_places: list[str], repeat_allowed_places: list[str],
    overlap_protected_places: list[str],
    daily_sight_bounds: tuple[int | None, int | None] | None,
    reject: Callable[..., None],
) -> list[date]:
    parsed_dates: list[date] = []
    seen_activity_titles: dict[str, int] = {}
    seen_activity_places: list[tuple[str, int]] = []
    for day_index, day in enumerate(itinerary.days, start=1):
        try:
            parsed_dates.append(date.fromisoformat(day.date))
        except ValueError:
            if (
                itinerary.request_summary.start_date is not None
                or day.date != f"第{day_index}天"
            ):
                reject("invalid_date", f"/days/{day_index - 1}/date", day.date)
        total_minutes = sum(item.duration_min or 0 for item in day.items)
        intervals: list[tuple[int, int, int]] = []
        for index, item in enumerate(day.items):
            path = f"/days/{day_index - 1}/items/{index}"
            interval = time_range(item.time_slot)
            if is_overnight_stay(item.model_dump()):
                reject("accommodation_in_activities", path, "住宿/整晚睡眠应保留为住宿说明，不计入白天活动；不要删除住宿建议。")
            elif interval is None:
                reject("invalid_time_range", path + "/time_slot", "请填写有效同日起止时间；跨日交通须明确日期，不能仅根据结束时间推断次日。", actual=item.time_slot)
            else:
                start, end = interval
                intervals.append((start, end, index))
                if item.duration_min is not None:
                    if item.source.kind != "tool" and item.duration_min != end - start:
                        reject("duration_mismatch", path + "/duration_min", "计划活动时长应按起止时间计算。", actual=item.duration_min, expected=end - start)
                    elif item.source.kind == "tool" and item.duration_min > end - start:
                        suggested_changes = []
                        suggested_end = start + item.duration_min
                        if suggested_end < 24 * 60 and not _preserve_scheduled_time(item.model_dump(mode="python")):
                            suggested_changes.append({
                                "path": path + "/time_slot",
                                "value": f"{start // 60:02}:{start % 60:02}-{suggested_end // 60:02}:{suggested_end % 60:02}",
                                "reason": "按声明的交通耗时扩展窗口；交通来源与后续衔接仍需核验。",
                            })
                        reject(
                            "duration_exceeds_window",
                            path + "/time_slot",
                            "安排窗口不足以容纳交通声明的耗时；请核对来源与时段，不能擅自缩短。",
                            actual=end - start,
                            expected=item.duration_min,
                            suggested_changes=suggested_changes,
                        )
                from agent.itinerary.time_slots import is_daytime_only_venue

                if (
                    is_sight_kind(item.kind)
                    and is_daytime_only_venue(item.title)
                    and item.source.kind != "tool"
                    and (start >= 19 * 60 or end > 21 * 60 + 30)
                ):
                    reject(
                        "late_venue_visit",
                        path + "/time_slot",
                        f"{item.title}安排在晚间时段（{item.time_slot}），寺院/宫殿/文博等日间场馆夜间通常不开放；请移至白天有效游玩时段或跨日重排。",
                        actual=item.time_slot,
                    )
            unresolved_groups = unresolved_group_activity_places(
                item.title, item.kind
            )
            title_places = sorted({
                name for name in activity_places(item.title, item.kind) if name
            })
            named_places = [
                name
                for name in title_places
                if any(place_name_matches(wanted, name) for wanted in wanted_places)
            ]
            if not item.title.strip():
                reject("empty_title", path + "/title", f"{day.date} items[{index}]")
            elif unresolved_groups:
                reject(
                    "ambiguous_activity_place",
                    path + "/title",
                    "该活动是无法唯一定位的复合地点组，不能绑定为一个地图点。"
                    "若组合是用户明确要求，仅可将明确列出的成员拆成独立活动；成员未明确时应先澄清，禁止任选一个成员代替。"
                    "若它只是模型新增的可选活动，可替换为符合原请求的唯一地点并重新定位，但不得声称原组合已经核验。",
                    expected=unresolved_groups,
                )
            elif title_places and ambiguous_activity_place_title(item.title):
                reject(
                    "ambiguous_activity_place",
                    path + "/title",
                    "一个活动标题不能把多个备选地点并列为同一地图点；"
                    "请选定一个具体地点，或将备选地点拆分为独立活动。",
                )
            elif len(title_places) > 1 and named_places:
                # 已核验的活动（有坐标或 place_ids）不再强拆：拆分会清空已核验的
                # 坐标与证据，反而制造新的不一致。只有未核验的才要求拆分，
                # 那样每个点名地点才能各自定位。
                unverified = (
                    item.source.kind in {"inference", "knowledge"}
                    and item.geo is None
                    and not item.place_ids
                    and item.fixed_time is not True
                )
                if unverified:
                    reject(
                        "ambiguous_activity_place",
                        path + "/title",
                        "活动标题同时包含用户点名的地点（" + "、".join(named_places) + "）；"
                        "用户点名的每个地点都要各自成为独立活动，才能单独定位、核验并分配时段。"
                        "请按原时间窗口拆成多条活动，不要只改 tips 或待确认项。",
                        expected=named_places,
                        reason="requested_place",
                    )
            elif len(set(title_places)) > 1:
                # 同景区多地点同游：提交阶段地图点尚未回填，因此这里只判断
                # "这些名字本身是否能唯一定位"；具体坐标由地图补全负责，
                # 未定位到的地点在 map_places 绑定后写入待确认项。
                unlocatable = sorted(
                    {name for name in title_places if not queryable_place(name)}
                )
                if unlocatable:
                    reject(
                        "ambiguous_activity_place",
                        path + "/title",
                        "活动标题里的这些地点无法唯一定位："
                        + "、".join(unlocatable)
                        + "；请改成具体地点或拆成独立活动。",
                        expected=unlocatable,
                        reason="unlocatable_name",
                    )
            if (
                item.title.strip()
                and len(title_places) == 1
                and not is_rest_or_meal_only_activity(item.title, item.kind)
                and not (
                    is_sight_kind(item.kind)
                    and any(
                        place_name_matches(wanted, title_places[0])
                        for wanted in repeat_allowed_places
                    )
                )
            ):
                title_key = re.sub(r"[\W_]+", "", item.title).casefold()
                previous_day = seen_activity_titles.get(title_key)
                if previous_day is None or previous_day == day_index - 1:
                    matched_prev = next(
                        (
                            prev_d
                            for prev_place, prev_d in seen_activity_places
                            if prev_d != day_index - 1
                            and (
                                place_name_matches(prev_place, title_places[0])
                                or place_name_matches(title_places[0], prev_place)
                            )
                        ),
                        None,
                    )
                    if matched_prev is not None:
                        previous_day = matched_prev
                if previous_day is not None and previous_day != day_index - 1:
                    suggested_item = item.model_dump(mode="json", exclude_none=True)
                    replace_with_sight = (
                        daily_sight_bounds is not None
                        and daily_sight_bounds[0] is not None
                        and is_sight_kind(item.kind)
                    )
                    if replace_with_sight:
                        suggested_item.update(
                            geo=None,
                            place_ids=[],
                            tips=None,
                            source={
                                "kind": "inference",
                                "tool": None,
                                "note": "重复景点须换成新的具体地点，并重新定位核验。",
                            },
                        )
                        reason = (
                            "保留该时段并替换为另一个本日未安排的具体景点，"
                            "满足每日最低数量；新地点需重新定位核验。"
                        )
                        message = (
                            f"“{item.title}”已在第{previous_day + 1}天安排；"
                            "用户要求每天至少安排景点，不能将此项改成休息或删除。"
                            "请保留该时段并替换成其他具体景点，清除旧地点证据以便重新核验。"
                        )
                    else:
                        suggested_item.update(
                            title="自由活动/休息",
                            kind="rest",
                            fixed_time=False,
                            tips="留作休息或机动调整，避免重复游览已安排的景点。",
                            geo=None,
                            place_ids=[],
                            source={
                                "kind": "inference",
                                "tool": None,
                                "note": "为避免跨日重复游览，保留该时段作为休息或机动安排。",
                            },
                        )
                        reason = (
                            "保留首次游览与其余行程，把后续重复时段改为自由活动或休息。"
                        )
                        message = (
                            f"“{item.title}”已在第{previous_day + 1}天安排；"
                            "除非用户明确要求复访，否则请换成其他地点，或为不同体验写明新的标题。"
                        )
                    reject(
                        "duplicate_activity",
                        path + "/title",
                        message,
                        suggested_changes=[{
                            "path": path,
                            "value": suggested_item,
                            "reason": reason,
                        }],
                    )
                else:
                    seen_activity_titles.setdefault(title_key, day_index - 1)
                    seen_activity_places.append((title_places[0], day_index - 1))
            if item.source.kind == "tool" and item.source.tool in _LOCATION_ONLY_TOOLS:
                reject("mixed_source", path + "/source", f"{day.date} items[{index}] 的地点工具只证明名称或坐标，完整日程应标为 knowledge 或 inference")
        total_minutes = max(total_minutes, sum(end - start for start, end, _ in intervals))
        if total_minutes > 12 * 60:
            excess = total_minutes - 720
            suggestions = []
            for index in range(len(day.items) - 1, -1, -1):
                item = day.items[index]
                interval = time_range(item.time_slot)
                if item.fixed_time:
                    break
                if (item.source.kind == "tool" or item.kind in {"transport", "meal", "stay"} or interval is None
                        or re.search(r"已预订|已支付|不可退|固定|锁定", item.tips or "")):
                    continue
                if interval[1] - interval[0] >= excess + 15:
                    end = interval[1] - excess
                    suggestions.append({"path": f"/days/{day_index - 1}/items/{index}/time_slot",
                                        "value": f"{interval[0] // 60:02d}:{interval[0] % 60:02d}-{end // 60:02d}:{end % 60:02d}",
                                        "reason": f"可选择缩短推断活动“{item.title}”{excess}分钟；程序会按新窗口重新核算时长，不修改实际交通。"})
            reject("day_too_long", f"/days/{day_index - 1}/items", f"{day.date} 共 {total_minutes} 分钟；超出{excess}分钟。只改duration_min不会生效，应调整推断活动的time_slot或删减可选游览，保持真实交通不变。", actual=total_minutes, expected=720, suggested_changes=suggestions)
        previous: tuple[int, int, int] | None = None
        for interval in sorted(intervals):
            if previous and interval[0] < previous[1]:
                conflict_index = interval[2]
                conflict_item = day.items[conflict_index]
                length = interval[1] - interval[0]
                if conflict_item.source.kind == "tool" and conflict_item.duration_min is not None:
                    length = max(length, conflict_item.duration_min)
                start = previous[1]
                end = start + length
                overlap_suggestions = []
                protected = _preserve_scheduled_time(conflict_item.model_dump(mode="python"))
                if not protected and end < 24 * 60:
                    overlap_suggestions.append({
                        "path": f"/days/{day_index - 1}/items/{conflict_index}/time_slot",
                        "value": f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}",
                        "reason": (
                            f"与上一项重叠；顺延到 {start // 60:02d}:{start % 60:02d} 开始，"
                            f"保留 {length} 分钟；交通来源与后续衔接仍需核验。"
                        ),
                    })
                elif not protected and conflict_item.source.kind != "tool" and not any(
                    place_name_matches(wanted, place)
                    for wanted in overlap_protected_places
                    for place in activity_places(conflict_item.title, conflict_item.kind)
                ):
                    kept = [
                        item.model_dump(mode="json")
                        for index, item in enumerate(day.items)
                        if index != conflict_index
                    ]
                    overlap_suggestions.append({
                        "path": f"/days/{day_index - 1}/items",
                        "value": kept,
                        "reason": "当天已无剩余时段容纳该活动；删除这一项或改到其他天。",
                    })
                reject(
                    "time_overlap",
                    f"/days/{day_index - 1}/items/{conflict_index}/time_slot",
                    "活动时段重叠，请调整相关活动，保持已核验班次不变。",
                    related_paths=[f"/days/{day_index - 1}/items/{previous[2]}/time_slot"],
                    suggested_changes=overlap_suggestions,
                )
            if previous is None or interval[1] > previous[1]:
                previous = interval
    return parsed_dates
