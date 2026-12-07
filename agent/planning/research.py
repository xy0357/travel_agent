"""本地小模型的有界必查资料收集。"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import uuid
from datetime import date, datetime, timedelta
from itertools import pairwise
from typing import Any

RAIL_QUERY_DAYS_AHEAD = 14
DIANDIAN_RESEARCH_TIMEOUT_S = 90.0
DIANDIAN_BACKGROUND_TIMEOUT_S = 115.0
REDNOTE_RESEARCH_TIMEOUT_S = 60.0

from agent.integrations.evidence import EvidenceExecutor
from agent.integrations.notes import extract_source_fields, select_detail_cards
from agent.integrations.search import SearchSession
from agent.itinerary.time_slots import shanghai_tz
from agent.planning.intent import (
    is_domestic_flight_preferred,
    is_overseas_destination,
    is_self_drive_request,
    parse_rail_station_preferences,
    parse_rail_time_preferences,
    parse_rail_time_targets,
)
from agent.planning.models import StepStatus, TaskPlan
from agent.planning.requests import (
    excluded_requested_places,
    requested_places,
    travel_research_keywords,
)


def recommendations_available(plan: TaskPlan, messages: list[dict[str, Any]]) -> bool:
    """Discovery coverage only; generated advice is never verified fact evidence."""
    destination = str(plan.constraints.get("destination") or "")
    for message in messages:
        if message.get("role") != "tool":
            continue
        result = decoded(message.get("content"))
        if not isinstance(result, dict) or result.get("ok") is not True:
            continue
        data = decoded(result.get("data"))
        if result.get("tool") == "data__diandian_ask":
            if isinstance(data, dict) and isinstance(data.get("answer"), str) and data["answer"].strip():
                return True
        elif result.get("tool") == "data__guide_search":
            if isinstance(data, dict) and (
                bool(data.get("items"))
                or (isinstance(data.get("answer"), str) and data["answer"].strip())
            ):
                return True
        elif result.get("tool") == "data__amap_poi_search":
            if isinstance(data, list) and len(data) > 0:
                return True
        elif result.get("tool") == "rednote__search_notes" and select_detail_cards(data, destination=destination, limit=1):
            return True
    return False


def needs_mandatory_discovery(
    query: str,
    slots: dict[str, Any],
    *,
    previous_itinerary: dict[str, Any] | None = None,
    reusable_evidence: dict[str, Any] | None = None,
    reply_to: dict[str, Any] | None = None,
) -> bool:
    """Return False only for localized follow-up tweaks; True for open-ended trips."""
    destination = str(slots.get("destination") or "")
    city_segments = slots.get("city_segments") or []
    has_transfer_stop = any(
        isinstance(stop, dict) and stop.get("kind") == "中转"
        for stop in (slots.get("route_stops") or [])
    )
    multi_city = len(city_segments) >= 2 and not has_transfer_stop
    return not _should_skip_search_for_partial_followup(
        reusable_evidence,
        previous_itinerary,
        reply_to,
        query=query,
        destination=destination,
        days=slots.get("days"),
        multi_city=multi_city,
    )


def decoded(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def _station_key(value: Any) -> str:
    return re.sub(r"[\W_]+", "", str(value or "")).removesuffix("站").removesuffix("市").casefold()


def _extract_rail_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    data = decoded(result.get("data"))
    if isinstance(data, dict):
        data = data.get("trains")
    if not isinstance(data, list):
        return []
    return [row for row in data if isinstance(row, dict)]


def _row_matches_station_prefs(
    row: dict[str, Any], from_pref: str | None, to_pref: str | None
) -> bool:
    from_ok = not from_pref or _station_key(row.get("from_station")) == _station_key(from_pref)
    to_ok = not to_pref or _station_key(row.get("to_station")) == _station_key(to_pref)
    return from_ok and to_ok


def _rail_result_matches_prefs(
    result: dict[str, Any], from_pref: str | None, to_pref: str | None
) -> bool:
    if not from_pref and not to_pref:
        return True
    if result.get("ok") is not True:
        return False
    return any(
        _row_matches_station_prefs(row, from_pref, to_pref)
        for row in _extract_rail_rows(result)
    )


def _supports_result_filter(execute: Any) -> bool:
    if not isinstance(execute, EvidenceExecutor):
        return False
    reg_execute = getattr(getattr(execute, "registry", None), "execute", None)
    if not callable(reg_execute):
        return False
    try:
        sig = inspect.signature(reg_execute)
    except (TypeError, ValueError):
        return False
    return "result_filter" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _row_depart_minutes(row: dict[str, Any]) -> int | None:
    text = str(row.get("start_time") or "").strip()
    if ":" not in text:
        return None
    try:
        hh, mm = map(int, text.split(":", 1))
        return hh * 60 + mm
    except ValueError:
        return None


def _row_matches_time_target(row: dict[str, Any], time_target: dict[str, int | None] | None) -> bool:
    if not isinstance(time_target, dict):
        return True
    dep = _row_depart_minutes(row)
    if dep is None:
        return False
    earlier_than = time_target.get("earlier_than")
    later_than = time_target.get("later_than")
    if earlier_than is not None and dep >= earlier_than:
        return False
    return not (later_than is not None and dep <= later_than)


def _row_has_available_seat(row: dict[str, Any]) -> bool:
    prices = row.get("prices")
    if not isinstance(prices, list):
        return True
    return any(
        isinstance(pr, dict) and str(pr.get("num") or "").strip() not in {"", "无", "0", "--"}
        for pr in prices
    )


def _centered_rail_window(
    default_window: tuple[int, int],
    time_target: dict[str, int | None] | None,
) -> tuple[int, int]:
    """Center rail departure query window around an explicit or relative time target."""
    if not isinstance(time_target, dict) or not any(v is not None for v in time_target.values()):
        return default_window
    target_min = time_target.get("target_min")
    earlier_than = time_target.get("earlier_than")
    later_than = time_target.get("later_than")
    if earlier_than is not None:
        ref = target_min if target_min is not None else max(0, earlier_than - 60)
        low = max(0, (ref // 60) - 2)
        high = min(24, (earlier_than // 60) + 1)
        return (low, max(low + 1, high))
    if later_than is not None:
        ref = target_min if target_min is not None else min(24 * 60, later_than + 60)
        low = max(0, later_than // 60)
        high = min(24, (ref // 60) + 3)
        return (min(23, low), min(24, max(low + 1, high)))
    if target_min is not None:
        low = max(0, (target_min // 60) - 2)
        high = min(24, (target_min // 60) + 2)
        return (low, max(low + 1, high))
    return default_window


def _filter_station_pref_rail(
    from_pref: str | None,
    to_pref: str | None,
    time_target: dict[str, int | None] | None = None,
):
    def _filter(envelope: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(envelope, dict) or envelope.get("ok") is not True:
            return envelope
        raw = envelope.get("data")
        parsed = decoded(raw)
        rows = (
            parsed.get("trains")
            if isinstance(parsed, dict)
            else parsed
        )
        if not isinstance(rows, list):
            return envelope
        dict_rows = [row for row in rows if isinstance(row, dict)]
        matched = (
            [row for row in dict_rows if _row_matches_station_prefs(row, from_pref, to_pref)]
            if (from_pref or to_pref)
            else dict_rows
        )
        pool = matched or dict_rows
        if isinstance(time_target, dict) and any(v is not None for v in time_target.values()):
            time_ok = [row for row in pool if _row_matches_time_target(row, time_target)]
            time_miss = [row for row in pool if not _row_matches_time_target(row, time_target)]
            target_min = time_target.get("target_min")

            def _sort_key(row: dict[str, Any]) -> tuple[int, int]:
                avail_rank = 0 if _row_has_available_seat(row) else 1
                dep = _row_depart_minutes(row)
                dist = abs(dep - target_min) if (target_min is not None and dep is not None) else 0
                return avail_rank, dist

            ordered_ok = sorted(time_ok, key=_sort_key)
            ordered_miss = sorted(time_miss, key=_sort_key)
            chosen = (ordered_ok + ordered_miss)[:12]
        elif matched:
            available = [row for row in matched if _row_has_available_seat(row)]
            sold_out = [row for row in matched if not _row_has_available_seat(row)]
            chosen = (available + sold_out)[:12]
        else:
            chosen = dict_rows[:12]
        return {**envelope, "data": chosen}

    return _filter


def _rail_result_has_candidates(
    result: dict[str, Any], args: dict[str, Any] | None = None
) -> bool:
    if result.get("ok") is not True:
        return False
    data = decoded(result.get("data"))
    if isinstance(data, dict):
        data = data.get("trains")
    if not isinstance(data, list) or not any(isinstance(row, dict) for row in data):
        return False
    if args is None:
        return True
    from agent.itinerary.evidence import _rail_query_matches_scope

    return any(
        isinstance(row, dict)
        and row.get("start_date") == args.get("date")
        and _rail_query_matches_scope(args.get("fromStation"), row.get("from_station"))
        and _rail_query_matches_scope(args.get("toStation"), row.get("to_station"))
        for row in data
    )


def _rail_result_has_same_day_candidates(
    result: dict[str, Any], args: dict[str, Any] | None = None
) -> bool:
    """Return True when the rail response contains at least one same-day (non-overnight) train."""
    if result.get("ok") is not True:
        return False
    rows = _extract_rail_rows(result)
    if not rows:
        return False
    from agent.itinerary.evidence import _rail_query_matches_scope

    for row in rows:
        if not isinstance(row, dict):
            continue
        if args is not None and (
            row.get("start_date") != args.get("date")
            or not _rail_query_matches_scope(args.get("fromStation"), row.get("from_station"))
            or not _rail_query_matches_scope(args.get("toStation"), row.get("to_station"))
        ):
            continue
        arrive_date = str(row.get("arrive_date") or "").strip()
        start_date = str(row.get("start_date") or "").strip()
        if arrive_date and start_date and arrive_date != start_date:
            continue
        start_m = _row_depart_minutes(row)
        arr_match = re.fullmatch(r"(\d{2}):(\d{2})", str(row.get("arrive_time") or "").strip())
        if start_m is not None and arr_match:
            arr_m = int(arr_match.group(1)) * 60 + int(arr_match.group(2))
            if arr_m <= start_m:
                continue
        return True
    return False


def _find_cached_rail_result(
    messages: list[dict[str, Any]],
    args: dict[str, Any],
    *,
    from_pref: str | None = None,
    to_pref: str | None = None,
    time_target: dict[str, int | None] | None = None,
) -> dict[str, Any] | None:
    """Reuse an already-executed ``rail__get-tickets`` envelope covering ``args``."""
    if not messages:
        return None
    call_args_by_id: dict[str, dict[str, Any]] = {}
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        for call in msg.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            fn = call.get("function") or {}
            if fn.get("name") != "rail__get-tickets":
                continue
            cid = call.get("id")
            parsed_args = decoded(fn.get("arguments"))
            if isinstance(cid, str) and isinstance(parsed_args, dict):
                call_args_by_id[cid] = parsed_args

    if not call_args_by_id:
        return None

    from agent.itinerary.evidence import _rail_query_matches_scope

    q_low = int(args.get("earliestStartTime") if args.get("earliestStartTime") is not None else 0)
    q_high = int(args.get("latestStartTime") if args.get("latestStartTime") is not None else 24)
    q_filters = str(args.get("trainFilterFlags") or "")

    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        cid = msg.get("tool_call_id")
        if not isinstance(cid, str) or cid not in call_args_by_id:
            continue
        c_args = call_args_by_id[cid]
        same_from = c_args.get("fromStation") == args.get("fromStation") or (
            bool(from_pref) and _rail_query_matches_scope(from_pref, c_args.get("fromStation"))
        )
        same_to = c_args.get("toStation") == args.get("toStation") or (
            bool(to_pref) and _rail_query_matches_scope(to_pref, c_args.get("toStation"))
        )
        if (
            c_args.get("date") != args.get("date")
            or not same_from
            or not same_to
            or str(c_args.get("trainFilterFlags") or "") != q_filters
        ):
            continue
        c_low = int(c_args.get("earliestStartTime") if c_args.get("earliestStartTime") is not None else 0)
        c_high = int(c_args.get("latestStartTime") if c_args.get("latestStartTime") is not None else 24)
        if not (c_low <= q_low and c_high >= q_high):
            continue
        payload = decoded(msg.get("content"))
        if not isinstance(payload, dict) or not _rail_result_has_candidates(payload, args):
            continue
        if not _rail_result_matches_prefs(payload, from_pref, to_pref):
            continue
        if (
            isinstance(time_target, dict)
            and (
                time_target.get("earlier_than") is not None
                or time_target.get("later_than") is not None
            )
            and not any(
                _row_matches_time_target(row, time_target) and _row_has_available_seat(row)
                for row in _extract_rail_rows(payload)
            )
        ):
            continue
        if (c_low, c_high) == (q_low, q_high):
            return payload
        data = decoded(payload.get("data"))
        rows = data.get("trains") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            continue
        limit = int(c_args.get("limitedNum") or 12)
        if len(rows) >= limit:
            continue
        has_window_row = False
        for row in rows:
            if not isinstance(row, dict):
                continue
            if (
                row.get("start_date") != args.get("date")
                or not _rail_query_matches_scope(args.get("fromStation"), row.get("from_station"))
                or not _rail_query_matches_scope(args.get("toStation"), row.get("to_station"))
            ):
                continue
            start_str = str(row.get("start_time") or "")
            if ":" in start_str:
                try:
                    hh, mm = map(int, start_str.split(":", 1))
                    dep_min = hh * 60 + mm
                    if q_low * 60 <= dep_min <= q_high * 60:
                        has_window_row = True
                        break
                except ValueError:
                    continue
        if has_window_row:
            return payload
    return None


def destination_anchor(data: Any, destination: str) -> dict[str, Any] | None:
    data = decoded(data)
    candidates = (
        data
        if isinstance(data, list)
        else (data or {}).get("geocodes") or (data or {}).get("results", [])
        if isinstance(data, dict)
        else []
    )
    for item in candidates:
        if not isinstance(item, dict):
            continue
        try:
            if "latitude" in item and "longitude" in item:
                lat, lng = float(item["latitude"]), float(item["longitude"])
                coordinate_system = "WGS84"
            else:
                lng, lat = map(float, item["location"].split(","))
                coordinate_system = "GCJ-02"
        except (KeyError, ValueError, TypeError):
            continue
        label = " ".join(
            str(item.get(key) or "")
            for key in ("name", "formatted_address", "admin1", "admin2")
        )
        if destination.removesuffix("市") not in label:
            continue
        if -180 <= lng <= 180 and -90 <= lat <= 90:
            return {
                "name": destination,
                "geo": {"lng": lng, "lat": lat},
                "coordinate_system": coordinate_system,
            }
    return None


def weather_arguments(
    slots: dict[str, Any], anchor: dict[str, Any]
) -> tuple[dict[str, Any], str]:
    from agent.maps.navigation import weather_coordinates

    start = date.fromisoformat(slots.get("start_date") or slots["weather_sample_date"])
    today = date.fromisoformat(slots["current_date"])
    end = (
        date.fromisoformat(slots["end_date"])
        if slots.get("end_date")
        else start + timedelta(days=max(1, int(slots.get("days", 1))) - 1)
    )
    if start < today or start > today + timedelta(days=14) or end < start:
        raise ValueError("目标日期不在可查询天气窗口内，不能提供具体预报。")
    bounded_end = min(end, today + timedelta(days=14))
    lng, lat = weather_coordinates(anchor)
    note = (
        f"{bounded_end + timedelta(days=1)}至{end}天气超出预报窗口，尚未核验。"
        if bounded_end < end
        else ""
    )
    return {
        "latitude": lat,
        "longitude": lng,
        "start_date": start.isoformat(),
        "end_date": bounded_end.isoformat(),
        "timezone": "Asia/Shanghai",
        "daily": [
            "weather_code",
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
        ],
    }, note


_NEGATED_REUSE_CLAUSE_RE = re.compile(
    r"(?:不用|不要|别|不需要|无需|不|取消)(?:再)?(?:查|看|搜|安排|加|找)[^，。；\n]*"
)
_FRESH_DISCOVERY_CUE_RE = re.compile(
    r"小红书|笔记|攻略|评弹|美食|探店|打卡|餐厅|推荐|茶馆|演出|换(?:个|几个)?景点|新增景点|加一个景点"
)


def _is_tool_enabled(tool_name: str) -> bool:
    from agent.config import settings

    if not tool_name:
        return False
    disabled_mcp = {
        part.strip().lower()
        for part in str(getattr(settings, "disabled_mcp_servers", "") or "").split(",")
        if part.strip()
    }
    if "__" in tool_name:
        namespace = tool_name.split("__", 1)[0].lower()
        if namespace != "data" and namespace in disabled_mcp:
            return False
    if tool_name.startswith("data__amap_") and not bool(getattr(settings, "amap_enabled", True)):
        return False
    if tool_name == "data__guide_search" and not bool(getattr(settings, "guide_search_enabled", True)):
        return False
    if tool_name.startswith("data__flyai_") and not bool(getattr(settings, "flyai_enabled", True)):
        return False
    if tool_name == "data__diandian_ask" and not bool(getattr(settings, "diandian_enabled", True)):
        return False
    return not (
        tool_name in {"data__flight_quotes", "data__flight_offers_search"}
        and not bool(getattr(settings, "amadeus_enabled", True))
    )


def _inject_reusable_pair(
    messages: list[dict[str, Any]],
    pair: tuple[dict[str, Any], dict[str, Any]],
    call_id: str,
) -> str | None:
    assistant_msg, tool_msg = pair
    calls = assistant_msg.get("tool_calls") or []
    if not calls or not isinstance(calls[0], dict):
        return None
    fn = calls[0].get("function") or {}
    name = str(fn.get("name") or "")
    if not _is_tool_enabled(name):
        return None
    orig_id = str(calls[0].get("id") or "").strip()
    used_ids = {
        str(call.get("id") or "")
        for m in messages
        if isinstance(m, dict)
        for call in (m.get("tool_calls") or [])
        if isinstance(call, dict)
    }
    chosen_id = orig_id if (orig_id and orig_id not in used_ids) else call_id
    messages.extend(
        (
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": chosen_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": str(fn.get("arguments") or "{}"),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": chosen_id,
                "content": str(tool_msg.get("content") or ""),
            },
        )
    )
    return name


def _can_reuse_session_discovery(
    reusable: dict[str, Any] | None,
    *,
    query: str,
    destination: str,
    days: Any,
    multi_city: bool,
) -> bool:
    if (
        multi_city
        or not isinstance(reusable, dict)
        or not reusable.get("discovery_pairs")
        or reusable.get("destination") != destination
        or reusable.get("days") != days
        or "\n本次补充：" not in query
    ):
        return False
    supplement = query.rsplit("\n本次补充：", 1)[-1].strip()
    if not supplement:
        return False
    from agent.maps.places import place_name_matches

    prior_places = [str(p) for p in (reusable.get("places") or [])]
    cancelled_places = excluded_requested_places(supplement)
    for new_place in requested_places(supplement):
        if any(
            place_name_matches(new_place, old) or place_name_matches(old, new_place)
            for old in prior_places
        ):
            continue
        if any(
            place_name_matches(new_place, c) or place_name_matches(c, new_place)
            for c in cancelled_places
        ):
            continue
        return False
    stripped = _NEGATED_REUSE_CLAUSE_RE.sub(" ", supplement)
    return not _FRESH_DISCOVERY_CUE_RE.search(stripped)


def build_diandian_question(slots: dict[str, Any], *, query: str = "") -> str:
    """Build a bounded, sanitized discovery question for 点点."""
    from agent.integrations.diandian import clean_text

    destination = str(slots.get("destination") or "")
    days = slots.get("days")
    duration = f"{days}日游" if isinstance(days, int) and 1 <= days <= 30 else "旅行"
    preferences = "、".join(str(p) for p in (slots.get("preferences") or [])[:5])
    city_segments = slots.get("city_segments") or []
    has_transfer_stop = any(
        isinstance(stop, dict) and stop.get("kind") == "中转"
        for stop in (slots.get("route_stops") or [])
    )
    multi_city = len(city_segments) >= 2 and not has_transfer_stop
    stay_city_keys = {str(seg.get("city") or "").removesuffix("市") for seg in city_segments}
    places_list = [
        p
        for p in requested_places(query)
        if not (multi_city and p.removesuffix("市") in stay_city_keys)
    ][:4]
    places = "、".join(places_list)
    if multi_city:
        route_desc = "、".join(f"{seg['city']}（{seg['days']}天）" for seg in city_segments)
        return clean_text(
            f"请推荐{route_desc}多城串联{duration}的各城市特色体验、顺路景点和游览思路。"
            f"偏好：{preferences or '当地特色与风景'}。点名地点：{places or '无'}。"
            "请给出参考笔记；不要推测实时天气、车次或票价。",
            600,
        )
    return clean_text(
        f"请推荐{destination}{duration}的特色体验和游览思路。偏好：{preferences or '当地特色与风景'}。"
        f"点名地点：{places or '无'}。请给出参考笔记；不要推测实时天气、车次或票价。",
        600,
    )


def build_guide_queries(
    query: str,
    destination: str,
    *,
    days: Any = None,
    stay_cities: list[str] | None = None,
    city_segments: list[dict[str, Any]] | None = None,
    multi_city: bool = False,
) -> list[str]:
    """Build ordered RedNote search queries for single-city or multi-city trips."""
    if multi_city and city_segments:
        from agent.itinerary.city_catalog import is_other_city_landmark

        stay = list(stay_cities or [])
        stay_city_keys = {c.removesuffix("市") for c in stay}
        raw_req = [
            p
            for p in requested_places(query)
            if p.removesuffix("市") not in stay_city_keys
        ]
        per_city_lists = []
        for seg in city_segments:
            seg_city = str(seg["city"])
            seg_days = int(seg.get("days") or 1)
            city_items = [
                f"{seg_city} {place} 景点攻略"
                for place in raw_req
                if not is_other_city_landmark(place, (seg_city,))
            ][:3]
            city_items.extend(
                [
                    f"{seg_city} {seg_days}日游 攻略",
                    f"{seg_city} 必去景点 打卡推荐",
                    f"{seg_city} 风景 美食推荐",
                ]
            )
            per_city_lists.append(list(dict.fromkeys(city_items)))
        max_q = max((len(items) for items in per_city_lists), default=0)
        return list(
            dict.fromkeys(
                q_list[idx]
                for idx in range(max_q)
                for q_list in per_city_lists
                if idx < len(q_list)
            )
        )
    return travel_research_keywords(query, destination, days=days)


def _should_skip_search_for_partial_followup(
    reusable: dict[str, Any] | None,
    previous_itinerary: dict[str, Any] | None,
    reply_to: dict[str, Any] | None,
    *,
    query: str,
    destination: str,
    days: Any,
    multi_city: bool,
) -> bool:
    """Skip slow discovery queries for localized rail/transfer/budget edits."""
    if "\n本次补充：" not in query:
        return False

    reusable_ok = (
        isinstance(reusable, dict)
        and bool(reusable.get("discovery_pairs"))
        and reusable.get("destination") == destination
        and reusable.get("days") == days
    )
    prev_ok = False
    prior_places: list[str] = [str(p) for p in ((reusable or {}).get("places") or [])]
    if isinstance(previous_itinerary, dict) and previous_itinerary.get("days"):
        req_sum = previous_itinerary.get("request_summary")
        prev_dest = str(
            (req_sum.get("destination") if isinstance(req_sum, dict) else None)
            or previous_itinerary.get("destination")
            or ""
        )
        prev_days = list(previous_itinerary.get("days") or [])
        days_ok = not isinstance(days, int) or len(prev_days) == days
        dest_ok = prev_dest == destination or (
            multi_city
            and bool(prev_dest)
            and bool(destination)
            and (destination in prev_dest or prev_dest in destination)
        )
        if dest_ok and days_ok:
            prev_ok = True
        for day in prev_days:
            if not isinstance(day, dict):
                continue
            for item in day.get("items") or []:
                if isinstance(item, dict) and item.get("title"):
                    prior_places.append(str(item["title"]))
            for sight in day.get("sights") or []:
                if isinstance(sight, dict) and sight.get("name"):
                    prior_places.append(str(sight["name"]))

    if not (reusable_ok or prev_ok):
        return False

    supplement = query.rsplit("\n本次补充：", 1)[-1].strip()
    if not supplement:
        return False

    stripped = _NEGATED_REUSE_CLAUSE_RE.sub(" ", supplement).strip()
    if not stripped:
        return False

    from agent.integrations.research_policy import explicit_note_request
    from agent.maps.places import place_name_matches
    from agent.runtime.tool_cards import infer_pending_sections

    if _FRESH_DISCOVERY_CUE_RE.search(stripped) or explicit_note_request(stripped):
        return False

    from agent.itinerary.partial_patch import (
        _is_multi_city_safe_patch,
        parse_itinerary_micro_patch_ops,
        parse_sight_patch_ops,
    )

    sight_op = parse_sight_patch_ops(stripped, previous_itinerary, reply_to)
    micro_op = (
        None
        if sight_op is not None
        else parse_itinerary_micro_patch_ops(stripped, previous_itinerary, reply_to)
    )
    if multi_city:
        from agent.planning.intent import parse_intent

        slots_mc = parse_intent(query)
        pending_mc, _ = infer_pending_sections(stripped, reply_to)
        return _is_multi_city_safe_patch(
            sight_op,
            micro_op,
            slots_mc.get("city_segments") or [],
            set(pending_mc),
        )
    if sight_op is not None or micro_op is not None:
        return True

    cancelled_places = excluded_requested_places(supplement)
    for new_place in requested_places(stripped):
        if any(
            place_name_matches(new_place, old) or place_name_matches(old, new_place)
            for old in prior_places
        ):
            continue
        if any(
            place_name_matches(new_place, c) or place_name_matches(c, new_place)
            for c in cancelled_places
        ):
            continue
        return False

    pending_sections, _ = infer_pending_sections(stripped, reply_to)
    return bool(pending_sections) and set(pending_sections) <= {
        "return_rail",
        "outbound_rail",
        "transfer",
        "budget",
    }


def _research_reserve_s(execute: Any) -> float:
    explicit = getattr(execute, "reserve_s", None)
    if isinstance(explicit, (int, float)) and not isinstance(explicit, bool) and explicit > 0:
        return float(explicit)
    from agent.config import settings

    reserve_s = float(settings.ollama_finalization_reserve_s)
    guard = getattr(execute, "guard", None)
    wall_timeout = getattr(guard, "wall_timeout_s", None)
    if (
        isinstance(wall_timeout, (int, float))
        and not isinstance(wall_timeout, bool)
        and float(wall_timeout) <= reserve_s
    ):
        reserve_s = min(reserve_s, float(wall_timeout) * 0.4)
    return max(0.0, reserve_s)


async def collect_required_facts(
    query: str, plan: TaskPlan, execute: EvidenceExecutor
) -> None:
    """Use existing tools and evidence envelopes; never invent source results."""
    slots, notes = plan.constraints, []
    destination = str(slots.get("destination") or "")
    if not destination:
        return

    from agent.itinerary.domestic_rules import inspect_travel_dates
    from agent.runtime.finalization import active_reusable_evidence

    reusable_evidence = active_reusable_evidence.get()
    date_insights = inspect_travel_dates(slots.get("start_date"), slots.get("days"))
    if date_insights["peak_level"] == "holiday" and date_insights["summary"]:
        slots["holiday_notice"] = date_insights["summary"]
        notes.append(date_insights["summary"])

    def mark(
        capability: str,
        ok: bool,
        note: str = "",
        *,
        status: StepStatus | None = None,
    ) -> None:
        for step in plan.steps:
            if step.capability == capability and step.status not in {
                StepStatus.done,
                StepStatus.deferred,
            }:
                if status != StepStatus.deferred:
                    step.attempts += 1
                step.status = status or (StepStatus.done if ok else StepStatus.skipped)
                step.notes = note
                if execute.trace:
                    execute.trace.event(
                        "plan_step_update",
                        step_id=step.id,
                        status=step.status.value,
                        attempts=step.attempts,
                        detail=note,
                    )
        if note:
            notes.append(note)

    reserve_s = _research_reserve_s(execute)

    async def call(name: str, args: dict[str, Any], **options: Any) -> dict[str, Any]:
        if execute.guard and execute.guard.remaining_s() <= reserve_s:
            return {"ok": False, "error": {"code": "RESEARCH_TIME_RESERVED"}}
        if name != "data__amap_geocode":
            completed = slots.setdefault("researched_tools", [])
            if name not in completed:
                completed.append(name)
        return await execute(name, args, **options)

    city_segments = slots.get("city_segments") or []
    has_transfer_stop = any(
        isinstance(stop, dict) and stop.get("kind") == "中转"
        for stop in (slots.get("route_stops") or [])
    )
    multi_city = len(city_segments) >= 2 and not has_transfer_stop
    stay_cities = (
        list(dict.fromkeys(str(seg["city"]) for seg in city_segments if seg.get("city")))
        if multi_city
        else [destination]
    )

    if multi_city:
        city_anchors: dict[str, dict[str, Any] | None] = {}
        for city in stay_cities:
            geo = await call("data__amap_geocode", {"address": city, "city": city})
            city_anchors[city] = (
                destination_anchor(geo.get("data"), city) if geo.get("ok") else None
            )
        slots["city_anchors"] = city_anchors
        map_anchor = city_anchors.get(destination)
        weather_anchor = map_anchor
        slots["weather_anchor"] = weather_anchor
        missing_geo = [city for city in stay_cities if city_anchors.get(city) is None]
        mark(
            "geo",
            not missing_geo,
            "" if not missing_geo else f"{'、'.join(missing_geo)}的高德城市坐标未核验；地图点位仍需高德来源。",
        )
    else:
        geo = await call(
            "data__amap_geocode", {"address": destination, "city": destination}
        )
        map_anchor = destination_anchor(geo.get("data"), destination) if geo.get("ok") else None
        weather_anchor = map_anchor
        slots["weather_anchor"] = weather_anchor
        mark(
            "geo",
            map_anchor is not None,
            "" if map_anchor else "高德目的地坐标未核验；地图点位仍需高德来源。",
        )

    if (
        not multi_city
        and isinstance(reusable_evidence, dict)
        and reusable_evidence.get("destination") == destination
        and isinstance(getattr(execute, "messages", None), list)
    ):
        for pair in reusable_evidence.get("geo_pairs") or []:
            _inject_reusable_pair(
                execute.messages, pair, f"map_{uuid.uuid4().hex[:12]}"
            )
        for pair in reusable_evidence.get("route_pairs") or []:
            _inject_reusable_pair(
                execute.messages, pair, f"map_{uuid.uuid4().hex[:12]}"
            )

    async def _collect_weather_step() -> None:
        if not any(
            step.capability == "weather" and step.status != StepStatus.deferred
            for step in plan.steps
        ):
            return
        from agent.itinerary.weather import weather_for_date

        def _try_reuse_weather_evidence() -> bool:
            if (
                multi_city
                or not isinstance(reusable_evidence, dict)
                or not reusable_evidence.get("weather_pairs")
                or reusable_evidence.get("destination") != destination
                or reusable_evidence.get("start_date") != slots.get("start_date")
                or reusable_evidence.get("end_date") != slots.get("end_date")
            ):
                return False
            existing_msgs = getattr(execute, "messages", None)
            if not isinstance(existing_msgs, list) or weather_anchor is None:
                return False
            try:
                args, note = weather_arguments(slots, weather_anchor)
                start, end = date.fromisoformat(args["start_date"]), date.fromisoformat(args["end_date"])
            except (KeyError, TypeError, ValueError):
                return False
            expected_dates = [
                (start + timedelta(days=offset)).isoformat()
                for offset in range((end - start).days + 1)
            ]
            has_valid_forecast = False
            for _, tool_msg in reusable_evidence.get("weather_pairs") or []:
                env = decoded(tool_msg.get("content"))
                if not isinstance(env, dict) or env.get("tool") != "open_meteo__weather_forecast":
                    continue
                if not _is_tool_enabled("open_meteo__weather_forecast"):
                    continue
                daily = decoded(env.get("data"))
                forecast = daily.get("daily") if isinstance(daily, dict) else None
                dates = forecast.get("time") if isinstance(forecast, dict) else None
                if isinstance(dates, list) and all(
                    dates.count(day) == 1 and weather_for_date(daily, day) is not None
                    for day in expected_dates
                ):
                    has_valid_forecast = True
                    break
            if not has_valid_forecast:
                return False
            completed = slots.setdefault("researched_tools", [])
            for pair in reusable_evidence.get("weather_pairs") or []:
                tool_name = _inject_reusable_pair(existing_msgs, pair, f"research_{uuid.uuid4().hex[:12]}")
                if tool_name and tool_name not in completed:
                    completed.append(tool_name)
            mark("weather", True, note or "已复用本会话已核验逐日天气")
            return True

        if not _try_reuse_weather_evidence():
            try:
                if multi_city and all(seg.get("start_date") and seg.get("end_date") for seg in city_segments):
                    city_anchors = dict(slots.get("city_anchors") or {})
                    weather_notes: list[str] = []
                    all_weather_ok = True
                    for seg in city_segments:
                        seg_city = str(seg["city"])
                        seg_anchor = city_anchors.get(seg_city)
                        if seg_anchor is None and execute.registry.get("open_meteo__geocoding"):
                            geocoded = await call(
                                "open_meteo__geocoding",
                                {"name": seg_city, "count": 5, "language": "zh", "countryCode": "CN"},
                            )
                            if geocoded.get("ok"):
                                seg_anchor = destination_anchor(geocoded.get("data"), seg_city)
                            if seg_anchor is not None:
                                city_anchors[seg_city] = seg_anchor
                                weather_notes.append(f"{seg_city}天气使用 Open-Meteo 城市地理编码坐标。")
                        if seg_anchor is None:
                            all_weather_ok = False
                            weather_notes.append(f"{seg_city}缺少可核验城市坐标，天气待确认。")
                            continue
                        seg_slots = {
                            **slots,
                            "start_date": seg["start_date"],
                            "end_date": seg["end_date"],
                            "days": seg["days"],
                        }
                        try:
                            args, note = weather_arguments(seg_slots, seg_anchor)
                        except (KeyError, TypeError, ValueError) as seg_error:
                            all_weather_ok = False
                            weather_notes.append(f"{seg_city}：{seg_error}")
                            continue
                        if note:
                            weather_notes.append(note)
                        result = await call("open_meteo__weather_forecast", args)
                        daily = decoded(result.get("data"))
                        forecast = daily.get("daily") if isinstance(daily, dict) else None
                        dates = forecast.get("time") if isinstance(forecast, dict) else None
                        start, end = date.fromisoformat(args["start_date"]), date.fromisoformat(args["end_date"])
                        expected_dates = (
                            (start + timedelta(days=offset)).isoformat()
                            for offset in range((end - start).days + 1)
                        )
                        seg_ok = bool(
                            result.get("ok")
                            and isinstance(dates, list)
                            and all(
                                dates.count(day) == 1 and weather_for_date(daily, day) is not None
                                for day in expected_dates
                            )
                        )
                        if not seg_ok:
                            all_weather_ok = False
                            weather_notes.append(f"{seg_city}逐日天气查询失败或目标日期预报不完整，天气待确认。")
                    slots["city_anchors"] = city_anchors
                    if destination in city_anchors:
                        slots["weather_anchor"] = city_anchors[destination]
                    mark("weather", all_weather_ok, " ".join(dict.fromkeys(w for w in weather_notes if w)))
                else:
                    weather_anchor_local = weather_anchor
                    weather_anchor_note = ""
                    if weather_anchor_local is None and execute.registry.get("open_meteo__geocoding"):
                        geocoded = await call(
                            "open_meteo__geocoding",
                            {"name": destination, "count": 5, "language": "zh", "countryCode": "CN"},
                        )
                        if geocoded.get("ok"):
                            weather_anchor_local = destination_anchor(geocoded.get("data"), destination)
                        if weather_anchor_local is not None:
                            slots["weather_anchor"] = weather_anchor_local
                            weather_anchor_note = (
                                "天气使用 Open-Meteo 城市地理编码坐标；地图点位仍待高德核验。"
                            )
                    if weather_anchor_local is None:
                        raise ValueError("缺少可核验的目的地坐标，天气待确认。")
                    args, note = weather_arguments(slots, weather_anchor_local)
                    result = await call("open_meteo__weather_forecast", args)
                    daily = decoded(result.get("data"))
                    forecast = daily.get("daily") if isinstance(daily, dict) else None
                    dates = forecast.get("time") if isinstance(forecast, dict) else None
                    start, end = date.fromisoformat(args["start_date"]), date.fromisoformat(args["end_date"])
                    expected_dates = (
                        (start + timedelta(days=offset)).isoformat()
                        for offset in range((end - start).days + 1)
                    )
                    ok = bool(
                        result.get("ok")
                        and isinstance(dates, list)
                        and all(
                            dates.count(day) == 1 and weather_for_date(daily, day) is not None
                            for day in expected_dates
                        )
                    )
                    mark(
                        "weather",
                        ok,
                        " ".join(
                            value
                            for value in (
                                weather_anchor_note,
                                note,
                                "" if ok else "逐日天气查询失败或目标日期预报无效、不完整，天气待确认。",
                            )
                            if value
                        ),
                    )
            except (KeyError, TypeError, ValueError) as error:
                mark("weather", False, str(error))

    explicit_rail_request = bool(
        re.search(r"高铁|动车|火车|卧铺|车票|12306|铁路", query or "")
    )
    self_drive_request = is_self_drive_request(query) and not explicit_rail_request
    flight_preferred = (
        not explicit_rail_request
        and not self_drive_request
        and (
            slots.get("transport_mode") == "flight"
            or is_overseas_destination(destination)
            or (
                not multi_city
                and is_domestic_flight_preferred(
                    str(slots.get("origin") or ""), destination, query
                )
            )
        )
    )

    async def _collect_rail_step() -> None:
        if flight_preferred:
            return
        if not (
            slots.get("start_date")
            and (slots.get("origin") or multi_city)
            and any(step.capability == "rail" for step in plan.steps)
        ):
            return
        stops = slots.get("route_stops") or []
        filters = (
            "" if any(word in query for word in ("卧铺", "普速", "夜间")) else "GD"
        )
        family_hours = "避免早晚" in query
        explicit_clock = bool(re.search(r"\d{1,2}(?:点|时|[:：]\d{2})", query))
        out_pref, ret_pref = parse_rail_time_preferences(query)
        time_targets = parse_rail_time_targets(query)
        station_prefs = parse_rail_station_preferences(query)
        from agent.runtime.finalization import active_previous_itinerary

        prev_itinerary = active_previous_itinerary.get()
        if isinstance(prev_itinerary, dict) and "\n本次补充：" in query:
            from agent.itinerary.partial_patch import (
                _apply_relative_rail_target,
                _is_rail_leg,
                _leg_depart_min,
                _parse_relative_rail_shift,
            )

            rel_shifts = _parse_relative_rail_shift(query.rsplit("\n本次补充：", 1)[-1])
            if rel_shifts:
                rail_legs = [
                    leg
                    for leg in (prev_itinerary.get("transport") or [])
                    if isinstance(leg, dict) and _is_rail_leg(leg)
                ]
                prev_out_dep = _leg_depart_min(rail_legs[0]) if rail_legs else None
                prev_ret_dep = _leg_depart_min(rail_legs[-1]) if len(rail_legs) >= 2 else None
                if "outbound" not in time_targets and (rel_shifts.get("outbound") or rel_shifts.get("any")):
                    eff_out, _ = _apply_relative_rail_target(
                        None, rel_shifts.get("outbound") or rel_shifts.get("any"), prev_out_dep
                    )
                    if eff_out:
                        time_targets["outbound"] = eff_out
                if "return" not in time_targets and (rel_shifts.get("return") or rel_shifts.get("any")):
                    eff_ret, _ = _apply_relative_rail_target(
                        None, rel_shifts.get("return") or rel_shifts.get("any"), prev_ret_dep
                    )
                    if eff_ret:
                        time_targets["return"] = eff_ret
        has_directional_pref = out_pref is not None or ret_pref is not None
        default_hours = bool(filters) and not explicit_clock and (
            has_directional_pref or not re.search(r"上午|下午|晚上|夜间", query)
        )
        windows: list[tuple[int, int]] = [(0, 24), (0, 24)]
        from agent.itinerary.rail_preparation import explicit_one_way_requested

        if (
            isinstance(reusable_evidence, dict)
            and reusable_evidence.get("rail_pairs")
            and reusable_evidence.get("destination") == destination
            and isinstance(getattr(execute, "messages", None), list)
        ):
            for pair in reusable_evidence.get("rail_pairs") or []:
                _inject_reusable_pair(
                    execute.messages,
                    pair,
                    f"research_{uuid.uuid4().hex[:12]}",
                )

        def _leg_station_prefs(kind: str) -> tuple[str | None, str | None]:
            if kind == "outbound":
                return station_prefs.get("outbound_from"), station_prefs.get("outbound_to")
            if kind == "returning":
                return station_prefs.get("return_from"), station_prefs.get("return_to")
            return None, None

        def _leg_time_target(kind: str) -> dict[str, int | None] | None:
            if kind == "outbound":
                return time_targets.get("outbound")
            if kind == "returning":
                return time_targets.get("return")
            return None

        async def _run_rail_queries(
            trips_with_windows: list[
                tuple[tuple[str, str, str], tuple[int, int]]
                | tuple[tuple[str, str, str], tuple[int, int], str, tuple[str | None, str | None]]
            ],
        ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
            existing_msgs = getattr(execute, "messages", None) or []
            collected: list[tuple[dict[str, Any], dict[str, Any]]] = []
            use_filter = _supports_result_filter(execute)
            for item in trips_with_windows:
                if len(item) == 4:
                    (origin, target, day), (earliest, latest), kind, (from_pref, to_pref) = item
                else:
                    (origin, target, day), (earliest, latest) = item
                    kind, from_pref, to_pref = "", None, None
                time_target = _leg_time_target(kind)
                has_pref = bool(from_pref or to_pref)
                has_time_target = isinstance(time_target, dict) and any(
                    v is not None for v in time_target.values()
                )
                pref_filter = (
                    _filter_station_pref_rail(from_pref, to_pref, time_target=time_target)
                    if ((has_pref or has_time_target) and use_filter)
                    else None
                )
                call_opts = {"result_filter": pref_filter} if pref_filter is not None else {}
                args = {
                    "date": day,
                    "fromStation": from_pref or origin,
                    "toStation": to_pref or target,
                    "limitedNum": 0 if pref_filter is not None else (40 if (has_pref or has_time_target) else 12),
                    "format": "json",
                    "trainFilterFlags": filters,
                    "sortFlag": "startTime" if (has_pref or has_time_target) else "duration",
                    "earliestStartTime": earliest,
                    "latestStartTime": latest,
                }
                cached = _find_cached_rail_result(
                    existing_msgs,
                    args,
                    from_pref=from_pref,
                    to_pref=to_pref,
                    time_target=time_target,
                )
                if cached is not None:
                    completed = slots.setdefault("researched_tools", [])
                    if "rail__get-tickets" not in completed:
                        completed.append("rail__get-tickets")
                    collected.append((args, cached))
                    continue
                res = await call("rail__get-tickets", args, **call_opts)
                if not res.get("ok") and (args["fromStation"] != origin or args["toStation"] != target):
                    args = {**args, "fromStation": origin, "toStation": target}
                    res = await call("rail__get-tickets", args, **call_opts)
                if has_pref and (not res.get("ok") or not _rail_result_matches_prefs(res, from_pref, to_pref)):
                    fallback_pairs: list[tuple[str, str, int, int]] = []
                    if args["fromStation"] != origin or args["toStation"] != target:
                        fallback_pairs.append((origin, target, earliest, latest))
                    if kind == "returning" and (earliest, latest) not in {(14, 24), (0, 24)}:
                        fallback_pairs.append((args["fromStation"], args["toStation"], 14, 24))
                    if (earliest, latest) != (0, 24):
                        fallback_pairs.append((origin, target, 0, 24))
                    for fb_from, fb_to, fb_low, fb_high in fallback_pairs:
                        retry_args = {
                            **args,
                            "fromStation": fb_from,
                            "toStation": fb_to,
                            "earliestStartTime": fb_low,
                            "latestStartTime": fb_high,
                        }
                        retry_res = await call("rail__get-tickets", retry_args, **call_opts)
                        if retry_res.get("ok") and (
                            _rail_result_matches_prefs(retry_res, from_pref, to_pref)
                            or not _rail_result_matches_prefs(res, from_pref, to_pref)
                        ):
                            args, res = retry_args, retry_res
                        if _rail_result_matches_prefs(res, from_pref, to_pref):
                            break
                elif (earliest, latest) != (0, 24) and res.get("ok") and (
                    not _rail_result_has_candidates(res, args)
                    or (bool(filters) and not _rail_result_has_same_day_candidates(res, args))
                ):
                    had_prior_candidates = _rail_result_has_candidates(res, args)
                    fallback_args = {**args, "earliestStartTime": 0, "latestStartTime": 24}
                    fallback_res = await call("rail__get-tickets", fallback_args, **call_opts)
                    if _rail_result_has_candidates(fallback_res, fallback_args) and (
                        not had_prior_candidates
                        or _rail_result_has_same_day_candidates(fallback_res, fallback_args)
                    ):
                        args, res = fallback_args, fallback_res
                        notes.append(
                            f"{origin}到{target}的默认时段仅有过夜车次或无候选，已补查全天班次。"
                            if had_prior_candidates
                            else f"{origin}到{target}的默认时段无车次，已补查全天班次。"
                        )
                elif (
                    has_time_target
                    and (earliest, latest) != (0, 24)
                    and res.get("ok")
                    and not any(
                        _row_matches_time_target(row, time_target) and _row_has_available_seat(row)
                        for row in _extract_rail_rows(res)
                    )
                ):
                    fallback_args = {**args, "earliestStartTime": 0, "latestStartTime": 24}
                    fallback_res = await call("rail__get-tickets", fallback_args, **call_opts)
                    if fallback_res.get("ok") and _rail_result_has_candidates(fallback_res, fallback_args):
                        args, res = fallback_args, fallback_res
                collected.append((args, res))
            return collected

        if multi_city and all(seg.get("start_date") and seg.get("end_date") for seg in city_segments):

            origin_val = str(slots.get("origin") or "").strip()
            first_stay = str(city_segments[0]["city"])
            has_separate_origin = bool(
                origin_val and origin_val.removesuffix("市") != first_stay.removesuffix("市")
            )
            is_one_way = (
                not has_separate_origin
                or slots.get("return_to_origin") is False
                or explicit_one_way_requested([{"role": "user", "name": "user_request", "content": query}])
            )
            leg_items: list[tuple[str, str, str, str]] = []
            if has_separate_origin:
                leg_items.append((origin_val, first_stay, city_segments[0]["start_date"], "outbound"))
            for seg_a, seg_b in pairwise(city_segments):
                leg_items.append((str(seg_a["city"]), str(seg_b["city"]), str(seg_b["start_date"]), "transfer"))
            if has_separate_origin and not is_one_way:
                leg_items.append((str(city_segments[-1]["city"]), origin_val, str(city_segments[-1]["end_date"]), "returning"))
            if default_hours:
                if family_hours:
                    windows = [(8, 12), (15, 19)]
                    transfer_window = (8, 12)
                    notes.append("铁路候选避开清晨和深夜；实际到发时刻仍需核验。")
                else:
                    windows = [(6, 12), (18, 24)]
                    transfer_window = (7, 12)
                    notes.append("铁路各段先按衔接时段筛选；具体时段与车次以查询结果为准。")
            else:
                transfer_window = (0, 24)
            if filters and not explicit_clock:
                if out_pref is not None:
                    windows[0] = out_pref
                if ret_pref is not None:
                    windows[1] = ret_pref
            current_date_text = slots.get("current_date")
            current_date = (
                date.fromisoformat(current_date_text)
                if isinstance(current_date_text, str) and current_date_text
                else datetime.now(shanghai_tz()).date()
            )
            last_query_date = current_date + timedelta(days=RAIL_QUERY_DAYS_AHEAD)
            queryable_trips = []
            unavailable_trips = []
            for from_city, to_city, day, kind in leg_items:
                window = (
                    windows[0] if kind == "outbound"
                    else windows[1] if kind == "returning"
                    else transfer_window
                )
                window = _centered_rail_window(window, _leg_time_target(kind))
                travel_date = date.fromisoformat(str(day))
                if current_date <= travel_date <= last_query_date:
                    queryable_trips.append(
                        ((from_city, to_city, day), window, kind, _leg_station_prefs(kind))
                    )
                else:
                    label = "去程" if kind == "outbound" else "返程" if kind == "returning" else f"{from_city}→{to_city}"
                    timing = "已过期" if travel_date < current_date else "超出当前铁路可查窗口"
                    unavailable_trips.append(f"{label}{day}（{timing}）")

            if not queryable_trips:
                mark(
                    "rail",
                    False,
                    f"{ '、'.join(unavailable_trips) }的铁路班次和票价尚未查询；请临近出行日期再核验。",
                    status=StepStatus.deferred,
                )
            else:
                results = await _run_rail_queries(queryable_trips)
                ok = all(_rail_result_has_candidates(result, args) for args, result in results)
                notes_for_rail = []
                if not ok:
                    notes_for_rail.append("铁路查询失败或未返回车次候选；对应方向的班次和票价待确认。")
                if unavailable_trips:
                    notes_for_rail.append(f"{ '、'.join(unavailable_trips) }尚未查询；请临近出行日期再核验。")
                mark("rail", bool(ok and not unavailable_trips), " ".join(notes_for_rail))
        elif slots.get("origin"):
            route = [slots["origin"], *(stop["name"] for stop in stops), destination]
            same_day = slots.get("end_date") == slots["start_date"]
            transfer_only_stops = bool(stops) and all(
                isinstance(stop, dict) and stop.get("kind") == "中转" for stop in stops
            )
            outbound = list(pairwise(route)) if (same_day or transfer_only_stops) else [(route[0], route[1])]
            trips = [(origin, target, slots["start_date"]) for origin, target in outbound]
            returning = (
                slots.get("end_date")
                and slots.get("return_to_origin") is not False
                and not explicit_one_way_requested([{"role": "user", "name": "user_request", "content": query}])
            )
            if returning:
                trips.append((destination, slots["origin"], slots["end_date"]))
            if default_hours:
                if family_hours:
                    windows = [(8, 12), (15, 19)]
                    notes.append("铁路候选避开清晨和深夜；实际到发时刻仍需核验。")
                else:
                    windows = [(6, 12), (18, 24)]
                    notes.append(
                        "铁路候选按上午去程、较晚返程筛选；具体时段仍需确认。"
                        if returning else "铁路首段先查上午班次，具体时段仍需确认。"
                    )
            if filters and not explicit_clock:
                if out_pref is not None:
                    windows[0] = out_pref
                if ret_pref is not None:
                    windows[1] = ret_pref
            current_date_text = slots.get("current_date")
            current_date = (
                date.fromisoformat(current_date_text)
                if isinstance(current_date_text, str) and current_date_text
                else datetime.now(shanghai_tz()).date()
            )
            last_query_date = current_date + timedelta(days=RAIL_QUERY_DAYS_AHEAD)
            queryable_trips = []
            unavailable_trips = []
            for index, trip in enumerate(trips):
                origin, _target, day = trip
                window = (0, 24)
                leg_kind = "transfer"
                if index == 0:
                    window = windows[0]
                    leg_kind = "outbound"
                elif returning and index == len(trips) - 1:
                    window = windows[1]
                    leg_kind = "returning"
                elif transfer_only_stops and index > 0:
                    window = (windows[0][0], min(14, windows[0][1] + 2))
                window = _centered_rail_window(window, _leg_time_target(leg_kind))
                travel_date = date.fromisoformat(str(day))
                if current_date <= travel_date <= last_query_date:
                    queryable_trips.append((trip, window, leg_kind, _leg_station_prefs(leg_kind)))
                else:
                    direction = "去程" if origin == slots["origin"] else "返程"
                    timing = "已过期" if travel_date < current_date else "超出当前铁路可查窗口"
                    unavailable_trips.append(f"{direction}{day}（{timing}）")

            if not queryable_trips:
                mark(
                    "rail",
                    False,
                    f"{ '、'.join(unavailable_trips) }的铁路班次和票价尚未查询；请临近出行日期再核验。",
                    status=StepStatus.deferred,
                )
            else:
                results = await _run_rail_queries(queryable_trips)
                ok = all(_rail_result_has_candidates(result, args) for args, result in results)
                notes_for_rail = []
                if not ok:
                    notes_for_rail.append(
                        "铁路查询失败或未返回车次候选；对应方向的班次和票价待确认。"
                    )
                if unavailable_trips:
                    notes_for_rail.append(
                        f"{ '、'.join(unavailable_trips) }尚未查询；请临近出行日期再核验。"
                    )
                if stops and (not (same_day or transfer_only_stops) or not ok):
                    researched = slots.get("researched_tools", [])
                    if "rail__get-tickets" in researched:
                        researched.remove("rail__get-tickets")
                    notes_for_rail.append("请按实际乘车日期核验途经点之间仍缺少班次的铁路区段。")
                    mark("rail", False, " ".join(notes_for_rail), status=StepStatus.pending)
                else:
                    mark("rail", bool(ok and not unavailable_trips), " ".join(notes_for_rail))

    def _try_reuse_search_evidence() -> bool:
        if not _can_reuse_session_discovery(
            reusable_evidence,
            query=query,
            destination=destination,
            days=slots.get("days"),
            multi_city=multi_city,
        ):
            return False
        existing_msgs = getattr(execute, "messages", None)
        if not isinstance(existing_msgs, list):
            return False
        reused_tools: list[str] = []
        for pair in (reusable_evidence or {}).get("discovery_pairs") or []:
            tool_name = _inject_reusable_pair(
                existing_msgs, pair, f"research_{uuid.uuid4().hex[:12]}"
            )
            if tool_name and tool_name not in reused_tools:
                reused_tools.append(tool_name)
        if not reused_tools:
            return False
        completed = slots.setdefault("researched_tools", [])
        for tool_name in reused_tools:
            if tool_name not in completed:
                completed.append(tool_name)
        msg = "已复用上轮攻略与笔记，仅增量重查变更项"
        if execute.trace:
            execute.trace.event("agent_progress", label=msg, detail=msg, status="running")
        mark("search", True, msg)
        return True

    async def _collect_search_step() -> None:
        if not any(step.capability == "search" for step in plan.steps):
            return
        if _try_reuse_search_evidence():
            completed = slots.setdefault("researched_tools", [])
            for tool_name in (
                "data__diandian_ask",
                "data__guide_search",
                "data__amap_poi_search",
                "data__flyai_poi",
                "rednote__search_notes",
                "rednote__get_note_content",
            ):
                if _is_tool_enabled(tool_name) and tool_name not in completed:
                    completed.append(tool_name)
            return

        from agent.integrations.research_policy import (
            allowed_research_tool,
            explicit_note_request,
            note_research_allowed,
        )
        from agent.runtime.finalization import (
            active_deferred_discovery,
            active_previous_itinerary,
            active_reply_to,
        )

        if _should_skip_search_for_partial_followup(
            reusable_evidence,
            active_previous_itinerary.get(),
            active_reply_to.get(),
            query=query,
            destination=destination,
            days=slots.get("days"),
            multi_city=multi_city,
        ):
            completed = slots.setdefault("researched_tools", [])
            for tool_name in (
                "data__diandian_ask",
                "data__guide_search",
                "data__amap_poi_search",
                "data__flyai_flights",
                "data__flyai_hotels",
                "data__flyai_poi",
                "rednote__search_notes",
                "rednote__get_note_content",
            ):
                if _is_tool_enabled(tool_name) and tool_name not in completed:
                    completed.append(tool_name)
            msg = "本次仅调整车次、接驳或预算，已跳过重复攻略查询"
            if execute.trace:
                execute.trace.event("agent_progress", label=msg, detail=msg, status="running")
            mark("search", True, msg)
            return

        guide_queries = build_guide_queries(
            query,
            destination,
            days=slots.get("days"),
            stay_cities=stay_cities,
            city_segments=city_segments,
            multi_city=multi_city,
        )
        from agent.runtime.finalization import active_deep_research

        deferred_slot = active_deferred_discovery.get()
        has_amap_poi = bool(execute.registry.get("data__amap_poi_search"))
        has_guide_search = bool(execute.registry.get("data__guide_search")) and allowed_research_tool("data__guide_search", query)
        has_diandian = bool(execute.registry.get("data__diandian_ask")) and allowed_research_tool("data__diandian_ask", query)
        has_rednote = bool(execute.registry.get("rednote__search_notes")) and note_research_allowed(query)
        deep_mode = bool(active_deep_research.get()) or explicit_note_request(query)

        sync_attempted = False
        sync_ok = False
        sync_summaries: list[str] = []

        # Default lightweight synchronous discovery (zero-login): AMap POI + multi-backend guide search.
        if has_amap_poi and (len(requested_places(query)) < 2 or multi_city):
            poi_category = "博物馆" if "博物馆" in query else "景点"
            poi_kw = "博物馆" if "博物馆" in query else "热门景点"
            for city in stay_cities[:2]:
                if execute.guard and execute.guard.remaining_s() <= reserve_s:
                    break
                if isinstance(execute, EvidenceExecutor) and execute.count >= execute.limit:
                    break
                sync_attempted = True
                if execute.trace:
                    execute.trace.event(
                        "run_progress",
                        phase="research",
                        status="running",
                        label=f"正在检索{city}{poi_kw}",
                    )
                poi_res = await call(
                    "data__amap_poi_search",
                    {"keywords": poi_kw, "city": city, "category": poi_category, "limit": 8},
                )
                poi_rows = decoded(poi_res.get("data")) if poi_res.get("ok") else None
                if isinstance(poi_rows, list) and poi_rows:
                    sync_ok = True
                    sync_summaries.append(f"{city}景点候选 {len(poi_rows)} 处")

        if has_guide_search:
            days_val = slots.get("days")
            days_int = int(days_val) if isinstance(days_val, int) and 1 <= days_val <= 30 else None
            days_hint = f"{days_int}日游 " if days_int else ""
            for idx, city in enumerate(stay_cities[:2]):
                if execute.guard and execute.guard.remaining_s() <= reserve_s:
                    break
                if isinstance(execute, EvidenceExecutor) and execute.count >= execute.limit:
                    break
                city_key = city.removesuffix("市")
                matched_q = next(
                    (q for q in guide_queries if city_key in q),
                    guide_queries[idx] if idx < len(guide_queries) else f"{city} {days_hint}旅游攻略 必去景点 美食",
                )
                guide_args: dict[str, Any] = {
                    "query": matched_q[:120],
                    "destination": city,
                    "limit": 6,
                    **({"days": days_int} if days_int is not None else {}),
                }
                sync_attempted = True
                if execute.trace:
                    execute.trace.event(
                        "run_progress",
                        phase="research",
                        status="running",
                        label=f"正在检索{city}公开攻略与百科",
                    )
                guide_res = await call("data__guide_search", guide_args)
                guide_data = decoded(guide_res.get("data")) if guide_res.get("ok") else None
                if isinstance(guide_data, dict) and (
                    guide_data.get("items")
                    or (isinstance(guide_data.get("answer"), str) and guide_data["answer"].strip())
                ):
                    sync_ok = True
                    backend_label = str(guide_data.get("backend_label") or "公开攻略")
                    count = len(guide_data.get("items") or [])
                    sync_summaries.append(f"{city}{backend_label}{count}条" if count else f"{city}{backend_label}")

        if (
            isinstance(deferred_slot, dict)
            and not deep_mode
            and (has_diandian or has_rednote)
        ):
            deferred_slot["spec"] = {
                "query": query,
                "destination": destination,
                "days": slots.get("days"),
                "preferences": list(slots.get("preferences") or []),
                "city_segments": list(city_segments),
                "route_stops": list(slots.get("route_stops") or []),
                "stay_cities": list(stay_cities),
                "multi_city": multi_city,
                "guide_queries": list(guide_queries),
                "has_diandian": has_diandian,
                "has_rednote": has_rednote,
            }
            completed = slots.setdefault("researched_tools", [])
            for tool_name in ("data__diandian_ask", "rednote__search_notes", "rednote__get_note_content"):
                if tool_name not in completed:
                    completed.append(tool_name)
            bg_label = (
                "点点与小红书正在后台补充攻略"
                if (has_diandian and has_rednote)
                else ("点点正在后台补充当地攻略" if has_diandian else "小红书正在后台搜索攻略笔记")
            )
            bg_detail = (
                f"已完成{'、'.join(sync_summaries)}；点点/小红书攻略完成后会自动推送卡片到群聊。"
                if sync_summaries
                else "已优先生成主行程与车次；点点/小红书攻略完成后会自动推送卡片到群聊。"
            )
            if execute.trace:
                execute.trace.event(
                    "agent_progress",
                    label=bg_label,
                    detail=bg_detail,
                    status="running",
                    mode="background_enrichment",
                )
            if sync_attempted and not sync_ok:
                slots["discovery_failed_disclosure"] = (
                    "公开攻略检索与高德景点检索暂未返回有效结果，当前行程景点来自本地目的地储备与既有地图信息；"
                    "出发前建议结合实时景区信息复核开放与游玩顺序。"
                )
            mark("search", True, "；".join(sync_summaries) if sync_summaries else bg_label)
            return

        if not has_diandian and not has_rednote and sync_attempted:
            if sync_ok:
                mark("search", True, "；".join(sync_summaries))
            else:
                msg = "公开攻略检索与高德景点检索暂未返回有效结果；当前候选已保留本地兜底储备，建议出发前复核。"
                slots["discovery_failed_disclosure"] = (
                    "公开攻略检索与高德景点检索暂未返回有效结果，当前行程景点来自本地目的地储备与既有地图信息；"
                    "出发前建议结合实时景区信息复核开放与游玩顺序。"
                )
                mark("search", False, msg)
            return

        entry = execute.registry.get("rednote__search_notes")
        if isinstance(execute, EvidenceExecutor) and entry:
            rn_avail = (execute.guard.remaining_s() - reserve_s) if execute.guard else REDNOTE_RESEARCH_TIMEOUT_S
            if rn_avail > 0:
                rn_cap = min(entry[0].timeout_s, rn_avail, REDNOTE_RESEARCH_TIMEOUT_S)
                preset_rn = execute.tool_timeouts.get("rednote__search_notes")
                execute.tool_timeouts["rednote__search_notes"] = (
                    min(preset_rn, rn_cap) if preset_rn is not None else rn_cap
                )
        properties = entry[0].parameters.get("properties", {}) if entry else {}
        key = next(
            (key for key in ("keywords", "keyword", "query") if key in properties),
            "keywords",
        )
        session = execute.guard.search_session if execute.guard else SearchSession()
        result: dict[str, Any] = {}
        cards, asked = await _collect_diandian(slots, execute, session, notes, query=query)
        private_search_urls: dict[str, str] = {}

        def protect_search_result(envelope: dict[str, Any]) -> dict[str, Any]:
            from agent.integrations.diandian import protect_rednote_search_result

            return protect_rednote_search_result(envelope, private_search_urls)

        # 攻略类研究至少搜索一次小红书；用户明确要笔记时最多补到两次；多城串联最多2次且拿够2篇正文即停。
        # 未注册小红书工具时保持原有"只用点点"的行为。
        explicit_notes = explicit_note_request(query)
        rednote_available = bool(entry) and note_research_allowed(query)
        # 明确要笔记时把点点已做过的一次算进来；未明确时无条件搜索一次（多城按城市数上限2次）。
        needed_searches = (
            (
                min(2, max(len(stay_cities), 2 - int(asked)))
                if multi_city
                else min(3, max(len(stay_cities), 2 - int(asked)))
            )
            if explicit_notes
            else (min(2, len(stay_cities)) if multi_city else 1)
        )
        total_verified_bodies = 0
        for _ in range(max(0, needed_searches) if rednote_available else 0):
            if session.no_gain >= 2 or session.stop_reason:
                break
            selected = session.choose_reference() or session.choose_candidates(guide_queries)
            if selected is None:
                break
            search_args: dict[str, Any] = {key: selected}
            if "limit" in properties:
                maximum = properties["limit"].get("maximum", 6)
                search_args["limit"] = min(6, maximum) if isinstance(maximum, (int, float)) else 6
            if execute.trace:
                execute.trace.event("run_progress", phase="research", label=f"正在搜索攻略：{selected}",
                                    status="running", keywords=selected, search_seed=session.seed)
            options = {"result_filter": protect_search_result} if isinstance(execute, EvidenceExecutor) else {}
            observations = session.observations
            result = await call("rednote__search_notes", search_args, **options)
            # 只重试网络中断，不重试登录、风控或页面结构错误；不改页面级恢复次数。
            for delay in (1.5, 3.0):
                if (result.get("error") or {}).get("code") != "REDNOTE_NETWORK_ERROR":
                    break
                if execute.guard and execute.guard.remaining_s() <= reserve_s + delay:
                    break
                if execute.trace:
                    execute.trace.event(
                        "run_progress", phase="research", status="running",
                        label="攻略搜索连接中断，退避后有界重试",
                    )
                await asyncio.sleep(delay)
                result = await call("rednote__search_notes", search_args, **options)
            if not result.get("ok"):
                from agent.security import redact_sensitive

                reason = (result.get("error") or {}).get("message")
                if isinstance(reason, str) and reason.strip():
                    notes.append("小红书搜索未能核验：" + redact_sensitive(reason)[:160])
                session.stop_reason = session.stop_reason or str((result.get("error") or {}).get("code") or "SEARCH_FAILED")
                break
            search_dest = (
                next((c for c in stay_cities if c.removesuffix("市") in selected), destination)
                if multi_city
                else destination
            )
            batch = select_detail_cards(result.get("data"), destination=search_dest, limit=6,
                                        intent=selected, preferred_note_ids=session.reference_note_ids)
            reference_matches = sum(card.get("reference_match") is True for card in batch)
            if reference_matches:
                notes.append(f"普通搜索找到{reference_matches}条与点点来源身份一致的笔记；正文仍需逐篇核验。")
            # 两条执行路径分别可能在工具层或研究层统计，但一次结果只观察一次。
            if session.observations == observations:
                session.observe(batch)
            cards.extend(batch)
            if execute.registry.get("rednote__get_note_content"):
                attempted = verified = 0
                for card in batch:
                    if verified >= 2 or attempted >= 3:
                        break
                    if execute.guard and execute.guard.remaining_s() <= reserve_s:
                        break
                    if isinstance(execute, EvidenceExecutor) and execute.count >= execute.limit:
                        break
                    signed_url = private_search_urls.get(session.identity(card))
                    if asked and isinstance(execute, EvidenceExecutor) and not signed_url:
                        notes.append("攻略搜索候选缺少可用签名链接，保留为线索，不尝试读取正文。")
                        continue
                    if not session.claim_detail(card, replacement=attempted >= 2):
                        continue
                    attempted += 1
                    detail_options = {"private_args": {"url": signed_url}} if signed_url else {}
                    detail = await call("rednote__get_note_content", {"url": card["url"]}, **detail_options)
                    detail_ok = detail.get("ok") is True
                    record = extract_source_fields(detail.get("data") if detail_ok else "", card=card)
                    error_code = str((detail.get("error") or {}).get("code") or "DETAIL_UNAVAILABLE") if not detail_ok else None
                    if not detail_ok:
                        record["unavailable_reason"] = "source_error"
                    session.complete_detail(card, evidence_bound=record["evidence_bound"], error_code=error_code)
                    verified += int(record["evidence_bound"])
                    total_verified_bodies += int(record["evidence_bound"])
                    if not record["evidence_bound"]:
                        reason = {
                            "tags_only": "仅标签，没有叙述正文", "media_only": "存在媒体，但没有文本正文",
                            "empty_body": "正文为空", "identity_mismatch": "正文身份不匹配",
                            "identity_missing": "缺少正文身份", "source_error": "来源读取失败",
                        }[record["unavailable_reason"]]
                        notes.append(f"小红书候选未取得可核验正文（{reason}），保留未核验记录；仅在剩余额度内读取下一篇。")
                        if execute.trace:
                            execute.trace.event("run_progress", phase="research", status="running",
                                                label="攻略候选正文未核验", unavailable_reason=record["unavailable_reason"],
                                                error_code=error_code, note_identity=session.identity(card), replacement=attempted > 2)
                    if session.stop_reason:
                        break
            if multi_city and total_verified_bodies >= 2:
                break
            if batch and not session.has_uncovered_candidates(guide_queries):
                break
        search_error = (result.get("error") or {}).get("code")
        search_failure = {
            "REDNOTE_AUTH_REQUIRED": "小红书已加载保存的凭证，但页面要求重新登录；更新登录态后再查正文。",
            "REDNOTE_ACCESS_RESTRICTED": "小红书页面要求安全验证，已停止自动查询；未完成正文深读。",
            "REDNOTE_AUTH_UNCONFIRMED": "小红书登录组件未就绪，无法确认登录状态；未完成正文深读。",
            "REDNOTE_RESULTS_UNAVAILABLE": "小红书搜索页未出现当前适配器要求的结果容器；页面结构或访问状态需复核，未完成正文深读。",
            "REDNOTE_SESSION_BUSY": "小红书专用浏览器正在登录或被其他查询占用；请完成当前操作后再查，未完成正文深读。",
            "REDNOTE_NETWORK_ERROR": "小红书页面连接中断，单次恢复未成功；未取得攻略正文，请稍后核验。",
            "REDNOTE_NAVIGATION_TIMEOUT": "小红书页面导航在有界恢复后仍超时；未取得攻略正文，请稍后核验。",
            "REDNOTE_REGION_REDIRECT": "访问小红书被重定向到海外版 rednote.com；本项目只使用国内版 xiaohongshu.com，未完成正文深读。",
            "REDNOTE_IP_RISK": "小红书判定当前出口 IP 存在风险（error_code=300012）；需切换可靠网络环境后重试，未完成正文深读。",
            "RESEARCH_TIMEOUT": "小红书攻略搜索超时，已自动跳过以保障主流程进度。",
        }.get(search_error, "小红书未取得可核验笔记，可能需要登录或服务恢复；未完成正文深读。")
        if not result:
            mark(
                "search",
                True,
                "；".join([*sync_summaries, "点点推荐已尝试"])
                if sync_summaries
                else (
                    "点点推荐已尝试；小红书攻略未返回候选。"
                    if rednote_available
                    else "点点推荐已尝试；未自动搜索或读取小红书。"
                ),
            )
        else:
            mark(
                "search",
                bool(cards) or sync_ok,
                "；".join(sync_summaries) if (sync_ok and not cards) else ("" if cards else search_failure),
            )
        if (
            not sync_ok
            and not cards
            and (sync_attempted or asked or bool(result))
            and not recommendations_available(plan, getattr(execute, "messages", []) or [])
        ):
            slots["discovery_failed_disclosure"] = (
                "公开攻略检索与高德景点检索暂未返回有效结果，当前行程景点来自本地目的地储备与既有地图信息；"
                "出发前建议结合实时景区信息复核开放与游玩顺序。"
            )
        if cards and search_error:
            notes.append(f"小红书补搜未完成（{search_error}），保留此前资料，其余内容待确认。")
        private_search_urls.clear()

    async def _collect_flyai_step() -> None:
        from agent.runtime.finalization import (
            active_previous_itinerary,
            active_reply_to,
        )

        if _should_skip_search_for_partial_followup(
            reusable_evidence,
            active_previous_itinerary.get(),
            active_reply_to.get(),
            query=query,
            destination=destination,
            days=slots.get("days"),
            multi_city=multi_city,
        ):
            return
        start_date = str(slots.get("start_date") or "").strip()
        origin = str(slots.get("origin") or "").strip()
        days_val = slots.get("days")
        days_int = int(days_val) if isinstance(days_val, int) and 1 <= days_val <= 30 else 0
        end_date = str(slots.get("end_date") or "").strip()
        if not end_date and days_int >= 1 and start_date:
            try:
                end_date = (date.fromisoformat(start_date) + timedelta(days=days_int - 1)).isoformat()
            except ValueError:
                end_date = ""
        if days_int == 0 and start_date and end_date:
            try:
                span = (date.fromisoformat(end_date) - date.fromisoformat(start_date)).days + 1
                if 1 <= span <= 30:
                    days_int = span
            except ValueError:
                pass
        explicit_flight = any(tok in query for tok in ("机票", "航班", "飞机", "直飞", "飞行"))
        needs_flight = (
            explicit_flight
            or flight_preferred
            or slots.get("transport_mode") == "flight"
            or any(step.capability == "flight" for step in plan.steps)
        )
        orig_short = origin.removesuffix("市")
        dest_short = destination.removesuffix("市")
        if (
            execute.registry.get("data__flyai_flights")
            and needs_flight
            and orig_short
            and dest_short
            and orig_short != dest_short
            and start_date
        ):
            from agent.itinerary.rail_preparation import explicit_one_way_requested

            is_roundtrip = bool(
                days_int >= 1
                and end_date
                and slots.get("return_to_origin") is not False
                and not explicit_one_way_requested(
                    [{"role": "user", "name": "user_request", "content": query}]
                )
            )
            reused_outbound = _reused_flight_present(orig_short, dest_short, start_date)
            reused_return = (
                is_roundtrip and _reused_flight_present(dest_short, orig_short, end_date)
            )

            def _has_flights(res: dict[str, Any]) -> bool:
                if not res.get("ok"):
                    return False
                payload = decoded(res.get("data"))
                return isinstance(payload, dict) and bool(payload.get("flights"))

            async def _fetch_flight_leg(
                leg_origin: str, leg_dest: str, dep_day: str
            ) -> bool:
                if execute.trace:
                    execute.trace.event(
                        "run_progress",
                        phase="research",
                        status="running",
                        label=f"正在查询{leg_origin}→{leg_dest}航班与参考票价",
                    )
                leg_args: dict[str, Any] = {
                    "origin": leg_origin,
                    "destination": leg_dest,
                    "dep_date": dep_day,
                    "direct_only": True,
                    "limit": 6,
                }
                res = await call("data__flyai_flights", leg_args)
                if _has_flights(res):
                    return True
                if (res.get("error") or {}).get("code") == "RESEARCH_TIME_RESERVED":
                    return False
                fallback_args = {**leg_args, "direct_only": False}
                fallback_res = await call("data__flyai_flights", fallback_args)
                return _has_flights(fallback_res)

            outbound_ok = (
                True
                if reused_outbound
                else await _fetch_flight_leg(orig_short, dest_short, start_date)
            )
            return_ok = True
            if is_roundtrip:
                return_ok = (
                    True
                    if reused_return
                    else await _fetch_flight_leg(dest_short, orig_short, end_date)
                )
            all_flights_ok = bool(outbound_ok and (not is_roundtrip or return_ok))
            if all_flights_ok:
                flight_note = ""
            elif not outbound_ok and is_roundtrip and not return_ok:
                flight_note = "飞猪去程与返程航班查询暂未返回候选，对应航线参考价保留待确认。"
            elif not outbound_ok:
                flight_note = "飞猪去程航班查询暂未返回候选，对应航线参考价保留待确认。"
            else:
                flight_note = "飞猪返程航班查询暂未返回候选，对应航线参考价保留待确认。"
            mark("flight", all_flights_ok, flight_note)

        if execute.registry.get("data__flyai_hotels"):
            from agent.itinerary.lodging_advisor import pick_hotel_anchor_for_query

            hotel_stays: list[tuple[str, str, str]] = []
            if multi_city and all(seg.get("start_date") and seg.get("end_date") for seg in city_segments):
                for idx, seg in enumerate(city_segments):
                    seg_city = str(seg["city"]).removesuffix("市")
                    seg_ci = str(seg["start_date"])
                    if idx + 1 < len(city_segments):
                        seg_co = str(city_segments[idx + 1]["start_date"])
                    else:
                        seg_co = str(seg["end_date"])
                    if seg_city and seg_co > seg_ci:
                        hotel_stays.append((seg_city, seg_ci, seg_co))
            else:
                try:
                    ci_dt = date.fromisoformat(start_date) if start_date and days_int >= 2 else None
                    co_dt = (ci_dt + timedelta(days=days_int - 1)) if ci_dt else None
                except ValueError:
                    ci_dt = co_dt = None
                if ci_dt and co_dt and co_dt > ci_dt:
                    hotel_stays.append((destination.removesuffix("市"), ci_dt.isoformat(), co_dt.isoformat()))

            for hotel_city, seg_ci, seg_co in hotel_stays:
                if _reused_hotel_present(hotel_city, seg_ci, seg_co):
                    continue
                poi_hint = pick_hotel_anchor_for_query(query, hotel_city, slots)
                hotel_args: dict[str, Any] = {
                    "destination": hotel_city,
                    "check_in_date": seg_ci,
                    "check_out_date": seg_co,
                    "sort": "rate_desc",
                    "limit": 5,
                    **({"poi_name": poi_hint} if poi_hint else {}),
                }
                if execute.trace:
                    execute.trace.event("run_progress", phase="research", status="running", label=f"正在通过飞猪查询{hotel_city}真实酒店参考价")
                res = await call("data__flyai_hotels", hotel_args)
                if not res.get("ok"):
                    notes.append("飞猪酒店参考价暂未返回，住宿费用以估算口径标记待确认。")

    def _reused_hotel_present(dest_short: str, check_in: str, check_out: str) -> bool:
        if not _is_tool_enabled("data__flyai_hotels"):
            return False
        from agent.integrations.hotels import flyai_hotel_price_fetched_at

        for msg in getattr(execute, "messages", None) or []:
            if msg.get("role") != "tool":
                continue
            env = decoded(msg.get("content"))
            if not isinstance(env, dict) or env.get("tool") != "data__flyai_hotels" or env.get("ok") is not True:
                continue
            data = env.get("data") if isinstance(env.get("data"), dict) else {}
            meta = env.get("meta") if isinstance(env.get("meta"), dict) else {}
            row_dest = str(data.get("destination") or "").strip().removesuffix("市")
            if dest_short and row_dest and row_dest != dest_short and dest_short not in row_dest and row_dest not in dest_short:
                continue
            hotels = data.get("hotels") if isinstance(data.get("hotels"), list) else []
            if any(
                isinstance(row, dict)
                and flyai_hotel_price_fetched_at(row, meta, check_in=check_in, check_out=check_out) is not None
                for row in hotels
            ):
                return True
        return False

    def _reused_flight_present(
        leg_origin: str, leg_dest: str, dep_day: str
    ) -> bool:
        if not _is_tool_enabled("data__flyai_flights"):
            return False
        orig_key = leg_origin.removesuffix("市")
        dest_key = leg_dest.removesuffix("市")
        for msg in getattr(execute, "messages", None) or []:
            if msg.get("role") != "tool":
                continue
            env = decoded(msg.get("content"))
            if (
                not isinstance(env, dict)
                or env.get("tool") != "data__flyai_flights"
                or env.get("ok") is not True
            ):
                continue
            payload = decoded(env.get("data"))
            if not isinstance(payload, dict) or not payload.get("flights"):
                continue
            p_orig = str(payload.get("origin") or "").strip().removesuffix("市")
            p_dest = str(payload.get("destination") or "").strip().removesuffix("市")
            p_date = str(payload.get("dep_date") or "").strip()
            if (
                p_orig
                and p_dest
                and p_orig == orig_key
                and p_dest == dest_key
                and (not p_date or p_date == dep_day)
            ):
                return True
        return False

    if isinstance(execute, EvidenceExecutor):
        await asyncio.gather(
            _collect_weather_step(),
            _collect_rail_step(),
            _collect_search_step(),
            _collect_flyai_step(),
        )
    else:
        await _collect_weather_step()
        await _collect_rail_step()
        await _collect_search_step()
        await _collect_flyai_step()

    slots["research_notes"] = list(dict.fromkeys(notes))
    execute.messages.append(
        {
            "role": "user", "name": "internal_feedback",
            "content": "系统已执行必查资料；已完成或失败的相同查询不再重复。仅引用工具实际结果，失败事项写入待确认。"
            + "；".join(notes),
        }
    )


async def _collect_diandian(
    slots: dict[str, Any], execute: EvidenceExecutor, session: SearchSession, notes: list[str],
    *, query: str = "",
) -> tuple[list[dict[str, Any]], bool]:
    from agent.integrations.diandian import TOOL_NAME, DiandianProvider

    if not isinstance(execute, EvidenceExecutor):
        return [], False
    entry = execute.registry.get(TOOL_NAME)
    if not entry or not isinstance(entry[1], DiandianProvider):
        return [], False
    with entry[1].request_scope():
        return await _collect_diandian_scoped(slots, execute, session, notes, query=query)


async def _collect_diandian_scoped(
    slots: dict[str, Any], execute: EvidenceExecutor, session: SearchSession, notes: list[str],
    *, query: str = "",
) -> tuple[list[dict[str, Any]], bool]:
    """One optional discovery call; signed links remain outside stored messages."""
    from agent.integrations.diandian import TOOL_NAME, DiandianProvider
    from agent.planning.requests import search_keyword_candidates

    if not isinstance(execute, EvidenceExecutor):
        return [], False
    entry = execute.registry.get(TOOL_NAME)
    if not entry or execute.count >= execute.limit:
        return [], False
    reserve_s = _research_reserve_s(execute)
    avail = (execute.guard.remaining_s() - reserve_s) if execute.guard else DIANDIAN_RESEARCH_TIMEOUT_S
    if execute.guard and avail <= 10:
        notes.append("点点已跳过：为行程生成和提交保留时间。")
        return [], False
    preset = execute.tool_timeouts.get(TOOL_NAME)
    cap = min(entry[0].timeout_s, avail, DIANDIAN_RESEARCH_TIMEOUT_S)
    execute.tool_timeouts[TOOL_NAME] = min(preset, cap) if preset is not None else cap
    destination = str(slots.get("destination") or "")
    city_segments = slots.get("city_segments") or []
    has_transfer_stop = any(
        isinstance(stop, dict) and stop.get("kind") == "中转"
        for stop in (slots.get("route_stops") or [])
    )
    multi_city = len(city_segments) >= 2 and not has_transfer_stop
    stay_city_keys = {str(seg.get("city") or "").removesuffix("市") for seg in city_segments}
    question = build_diandian_question(slots, query=query)
    if execute.trace:
        execute.trace.event("run_progress", phase="research", status="running", label="正在向点点了解旅行线索")
    response = await execute(TOOL_NAME, {"question": question})
    if not response.get("ok"):
        code = str((response.get("error") or {}).get("code") or "DIANDIAN_FAILED")
        notes.append(f"点点未完成（{code}），推荐线索待补充；保留待确认。")
        if code == "REDNOTE_ACCESS_RESTRICTED":
            session.stop_reason = session.stop_reason or code
        return [], True
    notes.append("点点回答仅为AI综合建议，未独立核验；引用片段与来源数量不代表已读取正文。")
    data = response.get("data")
    sources = data.get("sources", []) if isinstance(data, dict) else []
    unsigned = [s for s in sources if isinstance(s, dict) and s.get("source_access") == "unsigned"]
    card_dest = " ".join(stay_city_keys) if multi_city else destination
    intended = search_keyword_candidates(query, query=query, destination=destination)[0] if query else ""
    hints = select_detail_cards(unsigned, destination=card_dest, limit=2, intent=intended)
    for hint in hints:
        note_id = hint.get("note_id") or ""
        path_id = hint["url"].split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
        if re.fullmatch(r"[0-9a-f]{24}", note_id) and note_id == path_id:
            session.reference_note_ids.add(note_id)
            if session.reference_query is None:
                raw_title = str(hint.get("title") or "")
                hint_city = (
                    next((c for c in stay_city_keys if c and c in raw_title), destination)
                    if multi_city
                    else destination
                )
                title = raw_title.removeprefix(hint_city)
                words = re.findall(r"[\u4e00-\u9fffA-Za-z]{2,12}", title)
                term = next((word for word in words if word.casefold() not in {"redacted", "credential"}), "")
                if term:
                    session.reference_query = f"{hint_city} {term} 旅行攻略"
    if not sources:
        notes.append("点点没有返回可用参考笔记；仅保留综合建议，不自动补搜。")
    from agent.integrations.research_policy import explicit_note_request

    if not explicit_note_request(query):
        return [], True
    provider = entry[1]
    if not isinstance(provider, DiandianProvider) or not execute.registry.get("rednote__get_note_content"):
        return [], True
    candidates = [s for s in sources if s.get("source_access") == "signed"]
    if sources and not candidates:
        notes.append("点点参考笔记缺少完整签名链接，保留为线索，不计入正文证据。")
    cards = select_detail_cards(candidates, destination=card_dest, limit=3)
    attempted = verified = 0
    for card in cards:
        if verified >= 2 or attempted >= 3 or session.stop_reason or execute.count >= execute.limit:
            break
        if execute.guard and execute.guard.remaining_s() <= reserve_s:
            break
        signed_url = provider.detail_url(card)
        if not signed_url or not session.claim_detail(card, replacement=attempted >= 2):
            continue
        attempted += 1
        detail = await execute("rednote__get_note_content", {"url": card["url"]}, private_args={"url": signed_url})
        ok = detail.get("ok") is True
        record = extract_source_fields(detail.get("data") if ok else "", card=card)
        code = str((detail.get("error") or {}).get("code") or "DETAIL_UNAVAILABLE") if not ok else None
        session.complete_detail(card, evidence_bound=record["evidence_bound"], error_code=code)
        verified += int(record["evidence_bound"])
        if not record["evidence_bound"]:
            notes.append("点点参考笔记未取得身份匹配的叙述正文，未计为已核验来源。")
    return cards, True
