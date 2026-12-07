"""Build railway repair feedback from checked candidates and current draft."""

import hashlib
import json
import os
import re
from copy import deepcopy
from typing import Any

from agent.itinerary.rail_candidates import (
    _rail_seats_available,
    _verified_rail_candidate_for_day,
    _verified_rail_candidates_for_transport,
)
from agent.planning.intent import parse_intent
from agent.planning.messages import DIRECT_TOOL_MESSAGE_NAME, is_user_request
from agent.runtime.finalization import _MemoryRun

_SYNTHESIZED_RETURN_SOURCE_NOTE = "返程车次尚未绑定到同站点、日期与席别的查询结果"


def _is_synthesized_pending_return(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    source = item.get("source")
    return (
        isinstance(source, dict)
        and source.get("kind") == "knowledge"
        and source.get("note") == _SYNTHESIZED_RETURN_SOURCE_NOTE
        and not source.get("evidence_id")
        and item.get("summary") == "返程车次、时刻和票价待核验。"
        and any(term in str(item.get("mode") or "").casefold()
                for term in ("rail", "train", "高铁", "铁路", "火车"))
    )


def _is_missing_rail_direction_placeholder(item: Any) -> bool:
    from agent.itinerary.rail_preparation import _MISSING_RAIL_DIRECTION_NOTE
    from agent.itinerary.schedule import _is_rail_mode

    if not isinstance(item, dict) or not isinstance(item.get("source"), dict):
        return False
    source = item["source"]
    return (
        source.get("kind") == "knowledge" and source.get("note") == _MISSING_RAIL_DIRECTION_NOTE
        and not source.get("tool") and not source.get("evidence_id")
        and item.get("status", "pending") == "pending"
        and item.get("summary") in {"去程铁路车次、时刻和车站待核验。", "返程铁路车次、时刻和车站待核验。"}
        and _is_rail_mode(str(item.get("mode") or ""))
        and type(item.get("day_index")) is int and item["day_index"] >= 0
        and all(isinstance(item.get(field), str) and item[field].strip() for field in ("from_name", "to_name"))
        and not item.get("route_steps") and not item.get("alternatives")
        and all(item.get(field) is None for field in ("departure_window", "duration_min", "distance_km", "fare_cny", "route_geometry"))
    )


def _missing_rail_direction_changes(index, itinerary, messages, request_messages):
    from agent.itinerary.rail_preparation import (
        _rail_scope_for_fact,
        _roundtrip_requested,
        _transport_fact_date,
    )
    from agent.itinerary.rail_selection import ordered_rail_candidates
    from agent.schemas import Itinerary

    try:
        parsed = Itinerary.model_validate(itinerary)
    except (TypeError, ValueError):
        return []
    requests = request_messages if request_messages is not None else messages
    if not _roundtrip_requested(requests, parsed):
        return []
    leg, request = parsed.transport[index], parsed.request_summary
    scope = _rail_scope_for_fact(parsed, leg, messages)
    expected = {(request.origin, request.destination): request.start_date,
                (request.destination, request.origin): request.end_date}
    travel_date = _transport_fact_date(f"transport[{index}]", leg, parsed, messages)
    if not scope or not travel_date or travel_date != expected.get(scope):
        return []
    path = f"/transport/{index}"
    options, _ = _verified_rail_candidates_for_transport(path, itinerary, messages, city_scope=True)
    options = ordered_rail_candidates(options, requests)
    return _rail_candidate_changes(path, itinerary, options)


def _is_rail_day_item(item: dict[str, Any]) -> bool:
    source = item.get("source")
    return (
        item.get("title") == "铁路交通待核验"
        or (
            isinstance(source, dict)
            and source.get("tool") == "rail__get-tickets"
        )
    )


def _strip_direct_tool_turns(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    skipping = False
    for message in batch:
        role = message.get("role")
        if role in {"system", "user"}:
            skipping = role == "user" and message.get("name") == DIRECT_TOOL_MESSAGE_NAME
            if skipping:
                continue
        elif skipping:
            continue
        cleaned.append(message)
    return cleaned


def _rail_feedback_request_messages(
    messages: list[dict[str, Any]], memory_run: _MemoryRun | None = None,
) -> list[dict[str, Any]]:
    """Recover original per-run requests only from a complete saved session."""
    import sqlite3

    history = []
    if memory_run is not None:
        try:
            with memory_run.store._lock:
                counts = memory_run.store.conn.execute(
                    "SELECT COUNT(*) AS count, MIN(seq) AS first_seq, MAX(seq) AS last_seq "
                    "FROM messages WHERE session_id=?", (memory_run.session_id,),
                ).fetchone()
                count = counts["count"]
                if count > 2000 or count and (counts["first_seq"] != 1 or counts["last_seq"] != count):
                    return []
                history = memory_run.store.load_messages(memory_run.session_id, limit=count + 1)
            if len(history) != count:
                return []
            history = _strip_direct_tool_turns(history)
            if history and history[0].get("role") != "system":
                return []
        except (sqlite3.Error, AttributeError, KeyError, TypeError):
            return []

    def initial_requests(batch):
        if not batch:
            return []
        if batch[0].get("role") != "system":
            return [message for message in batch[:next(
                (index for index, message in enumerate(batch) if message.get("role") != "user"), len(batch)
            )] if message.get("role") == "user"]
        requests = []
        awaiting_user = False
        for message in batch:
            if message.get("role") == "system":
                if awaiting_user:
                    return []
                awaiting_user = True
            elif awaiting_user:
                if message.get("role") != "user":
                    return []
                requests.append(message)
                awaiting_user = False
        return [] if awaiting_user else requests

    saved_requests = initial_requests(history)
    current_requests = initial_requests(_strip_direct_tool_turns(messages))
    if history and not saved_requests or not current_requests:
        return []
    raw = []
    for message in [*saved_requests, *current_requests]:
        if not is_user_request(message):
            return []
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            return []
        if "本次补充：" in text:
            if not raw or not text.startswith("出发地：") or text.count("本次补充：") != 1:
                return []
            prefix, separator, text = text.partition("\n本次补充：")
            if not separator or not re.fullmatch(
                r"出发地：[^\n]+\n\n(?:[^\n]+\n)*[^\n]*", prefix
            ) or not text.strip():
                return []
        elif text.startswith(("出发地：", "执行计划", "【", "系统已执行", "最终校验", "当前待修正")):
            return []
        raw.append({"role": "user", "content": text})
    return raw


def _rail_station_pair_alternatives(
    path: str, itinerary: dict[str, Any], messages: list[dict[str, Any]],
    request_messages: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], list[str], bool]:
    """Offer explicit station replacements without weakening fact verification."""
    from agent.itinerary.evidence import _rail_station_key
    from agent.itinerary.repairs import _complete_verified_rail_candidate
    from agent.maps.places import intercity_city_key
    from agent.planning.intent import CITY_RE

    match = re.fullmatch(r"/transport/(\d+)", path)
    legs, days = itinerary.get("transport"), itinerary.get("days")
    if match is None or not isinstance(legs, list) or int(match[1]) >= len(legs) or not isinstance(days, list):
        return [], [], False
    leg = legs[int(match[1])]
    if not isinstance(leg, dict):
        return [], [], False
    requests = request_messages if request_messages is not None else _rail_feedback_request_messages(messages)
    if not requests:
        return [], [], False
    text = "\n".join(str(message.get("content") or "") for message in requests)
    # Unknown station/time restrictions remain blocked instead of being guessed.
    if re.search(
        r"站|虹桥|松江|(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)|\d{1,2}[:：]\d{2}"
        r"|[零一二三四五六七八九十两\d]+点|上午|下午|早上|晚上|中午|凌晨|夜间|最早|最晚|固定|指定|赶车"
        r"|上车|下车|到达|抵达|发车|只坐|只乘|必须|限定|不换",
        text, re.IGNORECASE,
    ):
        return [], [], False
    slots = {}
    for message in requests:
        slots.update({key: value for key, value in parse_intent(message["content"]).items()
                      if key in {"origin", "destination", "start_date", "end_date", "days"}})
    origin, destination = slots.get("origin"), slots.get("destination")
    summary = itinerary.get("request_summary") or {}
    if (
        not isinstance(origin, str) or CITY_RE.fullmatch(origin) is None
        or not isinstance(destination, str) or CITY_RE.fullmatch(destination) is None
        or origin == destination
        or not re.search(r"(?:\d{4}年|\d{4}-\d{1,2}-\d{1,2})", text)
        or any(slots.get(key) != summary.get(key) for key in ("origin", "destination", "start_date", "end_date"))
    ):
        return [], [], False
    seats = {seat for seat in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座") if seat in text}
    if len(seats) != 1:
        return [], [], False
    seat = next(iter(seats))
    actual_pair = (intercity_city_key(str(leg.get("from_name") or "")), intercity_city_key(str(leg.get("to_name") or "")))
    if actual_pair == (origin, destination):
        travel_date = slots["start_date"]
    elif actual_pair == (destination, origin):
        travel_date = slots["end_date"]
    else:
        return [], [], False
    matching_days = [index for index, day in enumerate(days) if isinstance(day, dict) and day.get("date") == travel_date]
    if len(matching_days) != 1 or leg.get("day_index") is not None and (
        type(leg["day_index"]) is not int or leg["day_index"] != matching_days[0]
    ):
        return [], [], False
    calls = {}
    call_counts: dict[str, int] = {}
    result_counts: dict[str, int] = {}
    for message in messages:
        result_id = message.get("tool_call_id")
        if message.get("role") == "tool" and isinstance(result_id, str):
            result_counts[result_id] = result_counts.get(result_id, 0) + 1
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id.strip() or call_id != call_id.strip():
                continue
            call_counts[call_id] = call_counts.get(call_id, 0) + 1
            function = call.get("function") or {}
            args = function.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            if function.get("name") == "rail__get-tickets" and isinstance(args, dict):
                calls[call_id] = args
    source = leg.get("source") or {}
    pinned = source.get("evidence_id") if isinstance(source, dict) else None
    options = []
    for message in messages:
        call_id = message.get("tool_call_id")
        if not isinstance(call_id, str) or call_counts.get(call_id) != 1 or result_counts.get(call_id) != 1:
            continue
        args = calls.get(call_id)
        if (
            message.get("role") != "tool" or not args or args.get("date") != travel_date
            or pinned and pinned != call_id
            or tuple(intercity_city_key(str(args.get(key) or "")) for key in ("fromStation", "toStation")) != actual_pair
        ):
            continue
        try:
            envelope = json.loads(message.get("content") or "{}")
            data = envelope.get("data")
            if isinstance(data, str):
                data = json.loads(data)
        except (TypeError, ValueError, AttributeError):
            continue
        if envelope.get("ok") is not True or envelope.get("tool") != "rail__get-tickets" or not isinstance(data, list):
            continue
        for row in data:
            if (
                not isinstance(row, dict) or row.get("start_date") != travel_date
                or row.get("arrive_date") is not None and row.get("arrive_date") != travel_date
            ):
                continue
            pair = tuple(str(row.get(key) or "") for key in ("from_station", "to_station"))
            if tuple(intercity_city_key(value) for value in pair) != actual_pair or any(
                _rail_station_key(args.get(key)) not in {_rail_station_key(city), _rail_station_key(station)}
                for key, city, station in zip(("fromStation", "toStation"), actual_pair, pair)
            ):
                continue
            if tuple(_rail_station_key(value) for value in pair) == tuple(_rail_station_key(leg.get(key)) for key in ("from_name", "to_name")):
                continue
            duration = re.fullmatch(r"(\d+):([0-5]\d)", str(row.get("lishi") or ""))
            if duration is None or not isinstance(row.get("prices"), list):
                continue
            prices = [price for price in row["prices"] if isinstance(price, dict) and price.get("seat_name") == seat]
            if len(prices) != 1:
                continue
            if not _rail_seats_available(prices[0].get("num"), summary.get("travelers")):
                continue
            for price in prices:
                option = _complete_verified_rail_candidate({
                    "date": travel_date, "from_station": pair[0], "to_station": pair[1],
                    "train_code": row.get("start_train_code"), "seat": seat,
                    "fare_cny_per_person": price.get("price"), "departure_time": row.get("start_time"),
                    "arrival_time": row.get("arrive_time"),
                    "duration_min": int(duration[1]) * 60 + int(duration[2]), "evidence_id": call_id,
                })
                if option is not None and option not in options:
                    options.append(option)
    return options[:12], [f"/days/{matching_days[0]}/items"] if options else [], len(options) > 12


def _rail_day_feedback_context(
    itinerary: dict[str, Any], raw_itinerary: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Retain rail identity lost by demotion only for aligned original day items."""
    if not isinstance(raw_itinerary, dict):
        return None
    days, raw_days = itinerary.get("days"), raw_itinerary.get("days")
    if not isinstance(days, list) or not isinstance(raw_days, list) or len(days) != len(raw_days):
        return None
    from agent.itinerary.repairs import _is_rail_tool_item

    context = deepcopy(itinerary)
    for day_index, (day, raw_day) in enumerate(zip(days, raw_days)):
        if not isinstance(day, dict) or not isinstance(raw_day, dict) or day.get("date") != raw_day.get("date"):
            return None
        items, raw_items = day.get("items"), raw_day.get("items")
        if not isinstance(items, list) or not isinstance(raw_items, list) or len(items) != len(raw_items):
            return None
        replacements = []
        for item_index, (item, raw_item) in enumerate(zip(items, raw_items)):
            if not isinstance(item, dict) or not isinstance(raw_item, dict):
                return None
            if item.get("title") == raw_item.get("title") and item.get("kind") == raw_item.get("kind"):
                continue
            if item.get("kind") == "transport" and item.get("title") == "铁路交通待核验" and _is_rail_tool_item(raw_item):
                replacements.append((item_index, raw_item))
            else:
                return None
        for item_index, raw_item in replacements:
            context["days"][day_index]["items"][item_index] = deepcopy(raw_item)
    return context


def _rail_probe(event: str, **fields: Any) -> None:
    """Opt-in trace of the rail repair path (RAIL_FEEDBACK_PROBE=<file>).

    Signature-free on purpose: the same question ("did the feedback fire, and
    with what?") otherwise needs guesswork across six call sites.
    """
    path = os.environ.get("RAIL_FEEDBACK_PROBE", "").strip()
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n")
    except OSError:
        return


def _city_scope_copy(path: str, itinerary: dict[str, Any]) -> dict[str, Any] | None:
    """Copy of the itinerary whose leg endpoints are cities, for feedback lookups only."""
    match = re.fullmatch(r"/transport/(\d+)", path)
    if match is None:
        return None
    summary = itinerary.get("request_summary") or {}
    origin, destination = summary.get("origin"), summary.get("destination")
    if not isinstance(origin, str) or not isinstance(destination, str):
        return None
    legs = itinerary.get("transport")
    index = int(match.group(1))
    if not isinstance(legs, list) or index >= len(legs):
        return None
    leg = legs[index]
    if not isinstance(leg, dict):
        return None
    from agent.maps.places import intercity_city_key

    # 方向：与请求一致时用请求的城市；反向（返程）时交换。
    from_city, to_city = origin, destination
    if intercity_city_key(str(leg.get("from_name") or "")) == intercity_city_key(destination):
        from_city, to_city = destination, origin
    relaxed = dict(itinerary)
    relaxed["transport"] = list(legs)
    relaxed_leg = dict(leg)
    relaxed_leg["from_name"] = from_city
    relaxed_leg["to_name"] = to_city
    relaxed["transport"][index] = relaxed_leg
    return relaxed


def _rail_train_code_candidate_feedback(
    path: str, itinerary: dict[str, Any], messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Expose complete source-backed corrections, never auto-apply station changes."""
    options, _ = _verified_rail_candidates_for_transport(
        path, itinerary, messages, named_station_pair=True,
    )
    _rail_probe("strict_lookup", path=path, count=len(options))
    if not options:
        # 车站写错（模型写"上海虹桥"、查询只返回"金山北"）时严格匹配必然为空。
        # 这里放宽到城市级候选，只为把"实际车站"作为反馈交给模型自行改写；
        # 绑定判定与改用证据的规则都不变。
        options, _ = _verified_rail_candidates_for_transport(
            path, itinerary, messages, named_station_pair=False,
        )
        _rail_probe("city_level_lookup", path=path, count=len(options))
    if not options:
        # 候选查询本身还会按"车站兼容性"过滤（虹桥 vs 金山北 直接不兼容），
        # 于是永远拿不到候选。反馈用途下把腿的站名换成城市名再查一次：
        # 只影响反馈内容，不改行程、不参与绑定判定。
        relaxed = _city_scope_copy(path, itinerary)
        if relaxed is not None:
            options, _ = _verified_rail_candidates_for_transport(
                path, relaxed, messages, city_scope=True,
            )
            from agent.itinerary.evidence import _main_rail_claim

            index = int(path.split("/")[2])
            leg = itinerary["transport"][index]
            claims = [_main_rail_claim(str(leg.get("summary") or ""))]
            claims.extend(
                _main_rail_claim(" ".join((str(step.get("route_name") or ""), str(step.get("instruction") or ""))))
                for step in leg.get("route_steps") or [] if isinstance(step, dict)
            )
            text = " ".join(claims)
            codes = {code.upper() for code in re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", text, re.IGNORECASE)}
            seats = {seat for seat in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座") if seat in text}
            from agent.itinerary.schedule import _is_rail_mode

            alternative_rail_only = not codes and any(
                isinstance(step, dict) and _is_rail_mode(str(step.get("mode") or ""))
                for step in leg.get("alternatives") or []
            )
            if len(codes) > 1 or len(seats) > 1 or alternative_rail_only:
                options = []
            else:
                options = [option for option in options if (
                    (not codes or option["train_code"] in codes)
                    and (not seats or option["seat"] in seats)
                )]
            _rail_probe("city_scope_lookup", path=path, count=len(options))
    if not options:
        _rail_probe("no_candidate", path=path)
        return []
    changes = _rail_candidate_changes(path, itinerary, options)
    _rail_probe("feedback_ready", path=path, changes=len(changes))
    return changes


def _rail_candidate_changes(
    path: str, itinerary: dict[str, Any], options: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if re.fullmatch(r"/transport/\d+", path) is None:
        return options
    leg = itinerary["transport"][int(path.rsplit("/", 1)[1])]
    result = []
    for option in options:
        from_name = str(option["from_station"])
        to_name = str(option["to_station"])
        from_name = from_name if from_name.endswith("站") else from_name + "站"
        to_name = to_name if to_name.endswith("站") else to_name + "站"
        window = f"{option['departure_time']}-{option['arrival_time']}"
        source = {
            "kind": "tool", "tool": "rail__get-tickets", "evidence_id": option["evidence_id"],
        }
        summary = (
            f"{option['train_code']}次，{option['date']}，{window}，"
            f"{option['seat']}，票价{option['fare_cny_per_person']:g}元/人。"
        )
        replacement = deepcopy(leg)
        replacement.update(
            from_name=from_name, to_name=to_name,
            from_place_id=None, to_place_id=None,
            departure_window=window, duration_min=option["duration_min"],
            fare_cny=option["fare_cny_per_person"], distance_km=None,
            route_geometry=None, summary=summary, source=source,
            route_steps=[{
                "mode": leg["mode"], "from_name": from_name, "to_name": to_name,
                "route_name": option["train_code"], "time_window": window,
                "duration_min": option["duration_min"], "fare_cny": option["fare_cny_per_person"],
                "instruction": "乘坐" + summary, "source": deepcopy(source),
            }],
            alternatives=[],
        )
        result.append({
            **option,
            "suggested_change": {"path": path, "value": replacement},
        })
    return result


def _rail_repair_fingerprint(
    itinerary: dict[str, Any], messages: list[dict[str, Any]], request_messages: list[dict[str, Any]],
) -> str:
    """Fingerprint only the draft, original request and relevant tool evidence."""
    evidence_tools = {"rail__get-tickets", "data__amap_geocode", "data__amap_route"}
    calls = [
        call
        for message in messages if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
        if isinstance(call, dict) and (call.get("function") or {}).get("name") in evidence_tools
    ]
    call_ids = {call.get("id") for call in calls if call.get("id")}
    results = [
        message for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id") in call_ids
    ]
    payload = {"itinerary": itinerary, "requests": request_messages, "calls": calls, "results": results}
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _invalid_rail_evidence_id(
    path: str, itinerary: dict[str, Any] | None, messages: list[dict[str, Any]] | None,
    raw_itinerary: dict[str, Any] | None, request_messages: list[dict[str, Any]] | None,
) -> str | None:
    """Prove one aligned source unusable with the same exact checks as submission."""
    from pydantic import ValidationError

    from agent.itinerary.evidence import (
        _rail_fact_evidence_id,
        _rail_result_rows,
        iter_facts,
    )
    from agent.itinerary.locks import has_explicit_lock
    from agent.itinerary.rail_preparation import (
        _day_item_rail_evidence_id,
        _rail_scope_for_fact,
        _transport_fact_date,
    )
    from agent.schemas import DayItem, Itinerary, TransportItem

    if not itinerary or not messages:
        return None
    try:
        current = Itinerary.model_validate({"answer": "", **itinerary})
        original = Itinerary.model_validate({"answer": "", **raw_itinerary}) if raw_itinerary is not None else current
    except (ValidationError, TypeError):
        return None
    if (len(original.transport) != len(current.transport) or len(original.days) != len(current.days)
            or any(old.date != new.date or len(old.items) != len(new.items)
                   for old, new in zip(original.days, current.days))):
        return None
    fact_path = re.sub(r"/(\d+)", r"[\1]", path.lstrip("/")).replace("/", ".")
    fact = dict(iter_facts(original)).get(fact_path)
    aligned = dict(iter_facts(current)).get(fact_path)
    if fact is None or aligned is None or any(
        getattr(fact, field, None) != getattr(aligned, field, None)
        for field in ("title", "kind", "leg_id", "day_index", "from_name", "to_name", "route_name",
                      "time_slot", "departure_window", "time_window", "duration_min", "fare_cny")
    ):
        return None
    source = fact.source
    evidence_id = source.evidence_id
    if source.kind != "tool" or source.tool != "rail__get-tickets" or not evidence_id:
        return None
    claim = " ".join(str(getattr(fact, field, None) or "") for field in ("summary", "instruction", "tips"))
    if has_explicit_lock(claim + " " + (source.note or "")) or any(
        is_user_request(message) and has_explicit_lock(str(message.get("content") or ""))
        for message in [*messages, *(request_messages or [])]
    ):
        return None
    calls = [call for message in messages if message.get("role") == "assistant"
             for call in message.get("tool_calls") or [] if call.get("id") == evidence_id]
    results = [message for message in messages
               if message.get("role") == "tool" and message.get("tool_call_id") == evidence_id]
    if len(calls) != 1 or len(results) != 1 or (calls[0].get("function") or {}).get("name") != source.tool:
        return None
    try:
        args = calls[0]["function"].get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        envelope = json.loads(results[0].get("content") or "{}")
    except (TypeError, ValueError):
        return None
    if (not isinstance(args, dict) or not all(isinstance(args.get(key), str) and args[key].strip()
                                            for key in ("date", "fromStation", "toStation"))
            or not isinstance(envelope, dict) or not envelope.get("ok") or envelope.get("tool") != source.tool
            or not _rail_result_rows(envelope)):
        return None
    if isinstance(fact, DayItem):
        day_match = re.fullmatch(r"/days/(\d+)/items/\d+", path)
        if day_match is None:
            return None
        travel_date = current.days[int(day_match[1])].date
        parents = [leg for leg in current.transport if leg.source.evidence_id == evidence_id
                   and _rail_fact_evidence_id(leg, messages, evidence_id, travel_date,
                                             *(_rail_scope_for_fact(current, leg, messages) or (None, None))) == evidence_id]
        if len(parents) != 1:
            return None
        verified = _day_item_rail_evidence_id(fact, travel_date, current, messages)
    else:
        if not isinstance(fact, TransportItem) or fact.route_steps:
            return None  # Nested selections have a separate verification path.
        travel_date = _transport_fact_date(fact_path, fact, current, messages)
        scope = _rail_scope_for_fact(current, fact, messages)
        if not travel_date or scope is None:
            return None
        verified = _rail_fact_evidence_id(fact, messages, evidence_id, travel_date, *scope)
    return evidence_id if verified != evidence_id else None


def _rail_evidence_repair_errors(
    issues: list[str],
    *,
    itinerary: dict[str, Any] | None = None,
    messages: list[dict[str, Any]] | None = None,
    request_messages: list[dict[str, Any]] | None = None,
    raw_itinerary: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Turn unsupported train facts into bounded repairs with verified context."""
    errors = []
    seen = set()
    day_context = _rail_day_feedback_context(itinerary or {}, raw_itinerary)
    candidate_context = day_context if day_context is not None else itinerary or {}
    repair_issues = list(issues)
    missing_changes = {}
    from agent.itinerary.evidence import _rail_station_key

    for issue in issues:
        coverage_match = re.search(r"^rail_fact_unverified:\s*transport_coverage\[(\d+)\]", issue)
        if not coverage_match:
            continue
        coverage_index = int(coverage_match.group(1))
        coverage = (itinerary or {}).get("transport_coverage") or []
        if coverage_index >= len(coverage):
            continue
        row = coverage[coverage_index]
        if not isinstance(row, dict) or row.get("status") != "pending":
            continue
        if not any(term in str(row.get("mode") or "").casefold()
                   for term in ("rail", "train", "高铁", "铁路", "火车")):
            continue
        matches = [
            index for index, leg in enumerate((itinerary or {}).get("transport") or [])
            if isinstance(leg, dict)
            and _rail_station_key(leg.get("from_name")) == _rail_station_key(row.get("from_name"))
            and _rail_station_key(leg.get("to_name")) == _rail_station_key(row.get("to_name"))
            and (row.get("day_index") is None or leg.get("day_index") in (None, row.get("day_index")))
        ]
        if len(matches) == 1:
            repair_issues.append(f"rail_fact_unverified: transport[{matches[0]}]")
    for index, leg in enumerate((itinerary or {}).get("transport") or []):
        if _is_synthesized_pending_return(leg):
            repair_issues.append(f"rail_fact_unverified: transport[{index}]")
        elif _is_missing_rail_direction_placeholder(leg):
            changes = _missing_rail_direction_changes(index, itinerary, messages or [], request_messages)
            if changes:
                repair_issues.append(f"rail_fact_unverified: transport[{index}]")
                missing_changes[f"/transport/{index}"] = changes
    pattern = re.compile(
        r"rail_fact_unverified:\s*((?:transport\[\d+\](?:\.route_steps\[\d+\]|\.alternatives\[\d+\])?|days\[\d+\]\.items(?:\[\d+\])?))"
    )
    for issue in repair_issues:
        match = pattern.search(issue)
        if not match:
            continue
        issue_path = "/" + re.sub(r"\[(\d+)\]", r"/\1", match.group(1)).replace(".", "/")
        item_paths = [issue_path]
        array_match = re.fullmatch(r"/days/(\d+)/items", issue_path)
        if array_match:
            day_index = int(array_match.group(1))
            days = (itinerary or {}).get("days")
            if isinstance(days, list) and day_index < len(days) and isinstance(days[day_index], dict):
                items = days[day_index].get("items")
                if isinstance(items, list):
                    item_paths = [
                        f"{issue_path}/{item_index}"
                        for item_index, item in enumerate(items)
                        if isinstance(item, dict)
                        and _is_rail_day_item(item)
                    ] or [issue_path]
        for path in item_paths:
            if path in seen:
                continue
            seen.add(path)
            error: dict[str, Any] = {
                "code": "rail_evidence_mismatch",
                "path": path,
                "message": (
                    # 模型最常见的失败不是"选错车次"，而是压根没写车次；
                    # 直接点名缺什么，比让它反复猜"哪里没匹配上"有效。
                    "该铁路段没有写明具体车次号，无法与查询结果绑定；"
                    "请在 summary 里补上车次与发到时刻（例如「G3091次，06:38-06:53」），"
                    "并保留出发站、到达站与日期。"
                    if not _rail_claim_has_train_code(itinerary, path)
                    else "该铁路步骤或日程项无法与同一条已查询候选的日期、方向、车站、车次、席别、时刻、历时和票价全部匹配；"
                    "请选择一条完整匹配的候选，否则将未核验字段清空并标为待确认。"
                ),
            }
            if path in missing_changes:
                error["available_candidates"] = missing_changes[path]
                error["message"] = (
                    "本日必需铁路方向尚未选定，但已有同日期、方向和可用席别的查询候选。"
                    "只修正该铁路占位，完整采用一条候选的实际车站、车次、席别、时刻、历时、单人票价及证据；"
                    "随后核验实际车站的必要接驳与到站缓冲，缺少路线或时间不足时保留pending，不得提前标为verified。"
                )
                errors.append(error)
                continue
            verified_candidate = (
                _verified_rail_candidate_for_day(
                    path,
                    candidate_context,
                    messages or [],
                    allow_source_evidence=day_context is not None,
                    request_messages=request_messages,
                )
            )
            if verified_candidate:
                error["verified_candidate"] = verified_candidate
                from agent.itinerary.repairs import _rail_item_endpoint

                target = re.fullmatch(r"/days/(\d+)/items/(\d+)", path)
                if target:
                    item = candidate_context["days"][int(target.group(1))]["items"][int(target.group(2))]
                    if endpoint := _rail_item_endpoint(item):
                        error["verified_item_endpoint"] = list(endpoint)
                error["message"] = (
                    "该铁路日程项与本轮唯一已核验车次不一致。请按 verified_candidate 更新对应交通项，"
                    "并调整当天其余活动的时段与地点顺序；不要把目的地活动安排在到达前，也不要把出发地活动安排在离开后。"
                    "保持明确指定的活动和已核验顶层交通方案。若仍无法排出一致日程，应保留待确认状态。"
                )
            elif path.startswith("/transport/"):
                available_candidates, truncated = _verified_rail_candidates_for_transport(
                    path,
                    itinerary or {},
                    messages or [],
                )
                if available_candidates:
                    error["available_candidates"] = _rail_candidate_changes(
                        path, itinerary or {}, available_candidates,
                    )
                    if truncated:
                        error["available_candidates_truncated"] = True
                else:
                    alternatives, related_paths, truncated = _rail_station_pair_alternatives(
                        path, itinerary or {}, messages or [], request_messages,
                    )
                    if alternatives:
                        error["station_pair_alternatives"] = alternatives
                        error["related_paths"] = related_paths
                        if truncated:
                            error["station_pair_alternatives_truncated"] = True
                    else:
                        named = _rail_train_code_candidate_feedback(
                            path, itinerary or {}, messages or [],
                        )
                        if named:
                            error["available_candidates"] = named
                            error["message"] = (
                                "该铁路步骤的车站、时刻或历时与实际候选不一致。选择 available_candidates 中的一条候选后，"
                                "完整采用该候选的 suggested_change.value：from_name/to_name 必须使用实际 from_station/to_station 加‘站’后缀，"
                                "并一起替换发到窗口、历时、单人票价、车次、席别与证据。禁止只改数字而保留旧车站或混入备选。"
                                "若原始需求锁站且候选不符，或无法匹配，则清空未核验字段并标为待确认。"
                            )
            invalid_evidence_id = _invalid_rail_evidence_id(path, itinerary, messages, raw_itinerary, request_messages)
            if invalid_evidence_id:
                error["invalid_evidence_id"] = invalid_evidence_id
            errors.append(error)
    _add_paired_rail_endpoint_suggestions(
        errors, raw_itinerary if day_context is not None else itinerary
    )
    return errors


def _add_paired_rail_endpoint_suggestions(
    errors: list[dict[str, Any]], itinerary: dict[str, Any] | None,
) -> None:
    """Offer one train only when two unambiguous endpoint windows bracket it."""
    from agent.itinerary.repairs import (
        _complete_verified_rail_candidate,
        _is_rail_tool_item,
        _normalize_rail_repair_item,
        _rail_endpoint_agrees,
        _rail_item_endpoint,
        _rail_station_key,
    )
    from agent.itinerary.validation import time_range

    if not isinstance(itinerary, dict) or not isinstance(itinerary.get("days"), list):
        return
    groups: dict[tuple[int, str], list[tuple[int, dict[str, Any], dict[str, Any]]]] = {}
    for error in errors:
        match = re.fullmatch(r"/days/(\d+)/items/(\d+)", str(error.get("path") or ""))
        candidate = _complete_verified_rail_candidate(error.get("verified_candidate"))
        if match and candidate and isinstance(error.get("verified_item_endpoint"), list):
            key = (int(match[1]), json.dumps(candidate, sort_keys=True, ensure_ascii=False))
            groups.setdefault(key, []).append((int(match[2]), error, candidate))

    for (day_index, _), entries in groups.items():
        if len(entries) != 2 or day_index >= len(itinerary["days"]):
            continue
        day = itinerary["days"][day_index]
        if not isinstance(day, dict) or not isinstance(day.get("items"), list):
            continue
        items = day["items"]
        ordered = sorted(entries, key=lambda entry: entry[0])
        (first_index, first_error, candidate), (last_index, last_error, _) = ordered
        if last_index != first_index + 1 or last_index >= len(items) or day.get("date") != candidate["date"]:
            continue
        first, last = items[first_index], items[last_index]
        if not isinstance(first, dict) or not isinstance(last, dict):
            continue
        if (
            first_error.get("verified_item_endpoint") != ["from_station", _rail_station_key(candidate["from_station"])]
            or last_error.get("verified_item_endpoint") != ["to_station", _rail_station_key(candidate["to_station"])]
            or any(
                not _is_rail_tool_item(item) or item.get("fixed_time") is True
                or item.get("geo") is not None or item.get("place_ids")
                or not _rail_endpoint_agrees(item, candidate)
                for item in (first, last)
            )
        ):
            continue
        rail_window = time_range(f"{candidate['departure_time']}-{candidate['arrival_time']}")
        before = time_range(str(first.get("time_slot") or ""))
        after = time_range(str(last.get("time_slot") or ""))
        if not rail_window or not before or not after or before[1] != rail_window[0] or after[0] != rail_window[1]:
            continue

        def matches_claim(item: dict[str, Any], candidate: dict[str, Any], *, required: bool) -> bool:
            claim = f"{item.get('title') or ''} {item.get('tips') or ''}"
            codes = {code.upper() for code in re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE)}
            seats = [seat for seat in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座") if seat in claim]
            fares = re.findall(r"[¥￥]\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:元|人民币)", claim)
            return (
                (not codes or codes == {candidate["train_code"]})
                and (not seats or seats == [candidate["seat"]])
                and (not required or bool(codes) and bool(seats) and bool(fares))
                and all(abs(float(a or b) - candidate["fare_cny_per_person"]) <= 0.01 for a, b in fares)
            )

        if not matches_claim(first, candidate, required=True) or not matches_claim(last, candidate, required=False):
            continue
        matching_items = [
            index for index, item in enumerate(items)
            if isinstance(item, dict) and _is_rail_tool_item(item)
            and _rail_item_endpoint(item) in {
                ("from_station", _rail_station_key(candidate["from_station"])),
                ("to_station", _rail_station_key(candidate["to_station"])),
            }
        ]
        if matching_items != [first_index, last_index]:
            continue
        if any(
            interval and interval[0] < rail_window[1] and interval[1] > rail_window[0]
            for index, item in enumerate(items)
            if index not in {first_index, last_index} and isinstance(item, dict)
            for interval in [time_range(str(item.get("time_slot") or ""))]
        ):
            continue

        def planned(item: dict[str, Any], title: str, duration: int, tips: str) -> dict[str, Any]:
            result = deepcopy(item)
            result.update(title=title, kind="transport", duration_min=duration, fixed_time=False, tips=tips,
                          source={"kind": "inference", "tool": None, "evidence_id": None,
                                  "note": "候车或出站时长为计划预留，并非铁路查询事实。"})
            return result

        departure_station = candidate["from_station"]
        arrival_station = candidate["to_station"]
        departure_station = departure_station if departure_station.endswith("站") else departure_station + "站"
        arrival_station = arrival_station if arrival_station.endswith("站") else arrival_station + "站"
        waiting = planned(first, f"{departure_station}候车", before[1] - before[0], "预留候车时间，实际以车站和检票安排为准。")
        train = deepcopy(first)
        _normalize_rail_repair_item(train, candidate)
        exiting = planned(last, f"{arrival_station}出站", after[1] - after[0], "到站后预留出站时间，实际以车站情况为准。")
        replacement = deepcopy(items[:first_index]) + [waiting, train, exiting] + deepcopy(items[last_index + 1:])
        first_error["suggested_changes"] = [{
            "path": f"/days/{day_index}/items", "value": replacement,
            "reason": "两项对应同一趟已核验车次；保留候车和出站窗口，列车仅安排一次。",
        }]


def _rail_claim_has_train_code(itinerary: dict[str, Any], path: str) -> bool:
    """该铁路段是否写明了车次号；用于给模型更具体的修复提示。"""
    node: Any = itinerary
    for part in [piece for piece in path.split("/") if piece]:
        if isinstance(node, dict):
            node = node.get(part)
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return False
    if not isinstance(node, dict):
        return False
    claim = " ".join(
        str(node.get(key) or "") for key in ("summary", "instruction", "title", "tips")
    )
    return bool(re.search(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE))
