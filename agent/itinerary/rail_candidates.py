"""Validate railway repair candidates against request, schedule and tool evidence."""

import json
import math
import re
from typing import Any

from agent.itinerary.evidence import _rail_result_rows
from agent.planning.intent import parse_intent
from agent.planning.messages import is_user_request


def _rail_candidate_transfer_fits(itinerary: Any, leg: Any, messages: list[dict[str, Any]]) -> bool:
    """Require a verified station transfer and enough time before choosing a train."""
    from agent.itinerary.evidence import _rail_station_key
    from agent.itinerary.pipeline import _rail_scope_for_fact
    from agent.itinerary.routes import _amap_route_call_matches_endpoints
    from agent.itinerary.validation import time_range

    index = leg.day_index
    if type(index) is not int or not 0 <= index < len(itinerary.days):
        return False
    window = time_range(leg.departure_window or "")
    if window is None:
        return False
    request = itinerary.request_summary
    scope = _rail_scope_for_fact(itinerary, leg, messages)
    inbound = scope == (request.origin, request.destination)
    returning = scope == (request.destination, request.origin)
    if inbound == returning:
        return False
    timed = [
        (position, item, interval)
        for position, item in enumerate(itinerary.days[index].items)
        if item.kind.casefold() not in {"transport", "transit", "commute", "rail", "flight", "arrival", "departure"}
        and (interval := time_range(item.time_slot)) is not None
    ]
    located = [row for row in timed if row[1].place_ids]
    if not located:
        return False
    located.sort(key=lambda row: (row[2][0], row[0]))
    anchor = located[0] if inbound else located[-1]
    station = leg.to_name if inbound else leg.from_name
    routes = [
        route for route in itinerary.transport
        if route.day_index == index and route.source.kind == "tool"
        and route.source.tool == "data__amap_route" and route.source.evidence_id
        and route.duration_min is not None and route.duration_min >= 0
        and (
            inbound and _rail_station_key(route.from_name) == _rail_station_key(station)
            and route.to_place_id in anchor[1].place_ids
            or returning and _rail_station_key(route.to_name) == _rail_station_key(station)
            and route.from_place_id in anchor[1].place_ids
        )
        and _amap_route_call_matches_endpoints(route, itinerary, messages)
    ]
    if len(routes) != 1:
        return False
    transfer_minutes = routes[0].duration_min + 10
    if inbound:
        return window[1] + transfer_minutes <= min(row[2][0] for row in timed)
    return max(row[2][1] for row in timed) + transfer_minutes <= window[0]


def _rail_seats_available(availability: Any, travelers: Any) -> bool:
    from agent.itinerary.rail_selection import rail_seats_available

    return rail_seats_available(availability, travelers)


def _verified_rail_candidate_for_day(
    path: str,
    itinerary: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    allow_source_evidence: bool = True,
    request_messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Return one fully checked rail step for a day-item repair, if unique."""
    match = re.fullmatch(r"/days/(\d+)/items(?:/(\d+))?", path)
    days = itinerary.get("days")
    if not match or not isinstance(days, list):
        return None
    day_index = int(match.group(1))
    if day_index >= len(days) or not isinstance(days[day_index], dict):
        return None
    day_date = days[day_index].get("date")
    if not isinstance(day_date, str):
        return None
    target_item = None
    if match.group(2) is not None:
        items = days[day_index].get("items")
        item_index = int(match.group(2))
        if not isinstance(items, list) or item_index >= len(items):
            return None
        target_item = items[item_index]
        if not isinstance(target_item, dict):
            return None

    from agent.itinerary.evidence import _rail_fact_evidence_id, _rail_station_key
    from agent.itinerary.pipeline import _rail_scope_for_fact
    from agent.itinerary.schedule import _rail_fact_result_is_unique
    from agent.schemas import Itinerary, TransportItem, TransportStep

    candidates: list[dict[str, Any]] = []
    station_repair_candidates: list[dict[str, Any]] = []
    try:
        parsed_itinerary = Itinerary.model_validate(itinerary)
    except (TypeError, ValueError):
        return None

    def flat_transport_candidate(leg: TransportItem, evidence_id: str) -> dict[str, Any] | None:
        if not _rail_fact_result_is_unique(leg, messages, evidence_id, day_date, parsed_itinerary.request_summary.travelers):
            return None
        claim = " ".join((leg.mode, leg.summary or ""))
        train_codes = sorted(set(re.findall(
            r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE
        )))
        seats = [
            seat for seat in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
            if seat in claim
        ]
        summary_windows = re.findall(
            r"(?<!\d)(\d{1,2}:\d{2})\s*[-—至到]\s*(\d{1,2}:\d{2})(?!\d)",
            leg.summary or "",
        )
        time_match = re.fullmatch(
            r"\s*(\d{1,2}:\d{2})\s*[-—至]\s*(\d{1,2}:\d{2})\s*",
            leg.departure_window or "",
        )
        if (
            len(train_codes) != 1
            or len(seats) != 1
            or len(summary_windows) != 1
            or (
                leg.departure_window
                and (not time_match or tuple(time_match.groups()) != summary_windows[0])
            )
            or leg.duration_min is None
            or leg.duration_min <= 0
            or leg.fare_cny is None
            or isinstance(leg.fare_cny, bool)
            or not math.isfinite(float(leg.fare_cny))
        ):
            return None
        departure_time, arrival_time = (
            tuple(time_match.groups()) if time_match else summary_windows[0]
        )

        source_results = [
            message for message in messages
            if message.get("role") == "tool" and message.get("tool_call_id") == evidence_id
        ]
        if len(source_results) != 1:
            return None
        try:
            envelope = json.loads(source_results[0].get("content") or "{}")
        except (TypeError, json.JSONDecodeError):
            return None
        if (
            not isinstance(envelope, dict)
            or not envelope.get("ok")
            or envelope.get("tool") != "rail__get-tickets"
        ):
            return None
        data = _rail_result_rows(envelope)
        if not isinstance(data, list):
            return None
        matching = [
            candidate for candidate in data
            if isinstance(candidate, dict)
            and str(candidate.get("start_train_code") or "").upper() == train_codes[0].upper()
            and candidate.get("start_date") == day_date
            and _rail_station_key(candidate.get("from_station")) == _rail_station_key(leg.from_name)
            and _rail_station_key(candidate.get("to_station")) == _rail_station_key(leg.to_name)
        ]
        if len(matching) != 1:
            return None
        candidate = matching[0]
        expected_window = (
            str(candidate.get("start_time") or ""),
            str(candidate.get("arrive_time") or ""),
        )
        duration_match = re.fullmatch(r"(\d+):(\d{2})", str(candidate.get("lishi") or ""))
        expected_duration = (
            int(duration_match.group(1)) * 60 + int(duration_match.group(2))
            if duration_match
            else None
        )
        prices = candidate.get("prices")
        matching_prices = [
            row for row in prices
            if isinstance(row, dict) and row.get("seat_name") == seats[0]
        ] if isinstance(prices, list) else []
        if len(matching_prices) != 1:
            return None
        fare = matching_prices[0].get("price")
        if (
            expected_window != (departure_time, arrival_time)
            or expected_duration != leg.duration_min
            or isinstance(fare, bool)
            or not isinstance(fare, (int, float))
            or not math.isfinite(float(fare))
            or abs(float(fare) - float(leg.fare_cny)) > 0.01
        ):
            return None
        return {
            "date": day_date,
            "from_station": leg.from_name,
            "to_station": leg.to_name,
            "train_code": train_codes[0].upper(),
            "seat": seats[0],
            "fare_cny_per_person": float(fare),
            "departure_time": departure_time,
            "arrival_time": arrival_time,
            "duration_min": leg.duration_min,
            "evidence_id": evidence_id,
        }

    for raw_leg in itinerary.get("transport") or []:
        if not isinstance(raw_leg, dict):
            continue
        try:
            leg = TransportItem.model_validate(raw_leg)
        except (TypeError, ValueError):
            continue
        if (
            leg.source.kind != "tool"
            or leg.source.tool != "rail__get-tickets"
            or not leg.source.evidence_id
            or not (leg_scope := _rail_scope_for_fact(parsed_itinerary, leg, messages))
            or _rail_fact_evidence_id(
                leg,
                messages,
                leg.source.evidence_id,
                day_date,
                *leg_scope,
            )
            != leg.source.evidence_id
        ):
            continue
        parent_result_unique = _rail_fact_result_is_unique(
            leg, messages, leg.source.evidence_id, day_date, parsed_itinerary.request_summary.travelers
        )
        candidates_before_steps = len(candidates)
        for raw_step in leg.route_steps:
            try:
                step = TransportStep.model_validate(raw_step.model_dump(mode="json") if hasattr(raw_step, "model_dump") else raw_step)
            except (TypeError, ValueError):
                continue
            evidence_id = step.source.evidence_id
            step_scope = _rail_scope_for_fact(parsed_itinerary, step, messages)
            if (
                step.source.kind != "tool"
                or step.source.tool != "rail__get-tickets"
                or not evidence_id
                or not step_scope
                or step.from_name != leg.from_name
                or step.to_name != leg.to_name
                or not _rail_fact_result_is_unique(step, messages, evidence_id, day_date, parsed_itinerary.request_summary.travelers)
                or _rail_fact_evidence_id(
                    step,
                    messages,
                    evidence_id,
                    day_date,
                    *step_scope,
                )
                != evidence_id
            ):
                continue
            claim = " ".join((step.route_name or "", step.instruction, step.mode))
            train_codes = sorted(set(re.findall(
                r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE
            )))
            seats = [
                seat
                for seat in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
                if seat in claim
            ]
            time_match = re.fullmatch(
                r"\s*(\d{1,2}:\d{2})\s*[-—至]\s*(\d{1,2}:\d{2})\s*",
                step.time_window or "",
            )
            if (
                len(train_codes) != 1
                or len(seats) != 1
                or not time_match
                or step.duration_min is None
                or step.duration_min <= 0
                or step.fare_cny is None
            ):
                continue
            candidate = {
                "date": day_date,
                "from_station": step.from_name,
                "to_station": step.to_name,
                "train_code": train_codes[0].upper(),
                "seat": seats[0],
                "fare_cny_per_person": step.fare_cny,
                "departure_time": time_match.group(1),
                "arrival_time": time_match.group(2),
                "duration_min": step.duration_min,
                "evidence_id": evidence_id,
            }
            candidates.append(candidate)
            if parent_result_unique:
                station_repair_candidates.append(candidate)
        if len(candidates) == candidates_before_steps:
            flat_candidate = flat_transport_candidate(leg, leg.source.evidence_id)
            if flat_candidate:
                candidates.append(flat_candidate)
                station_repair_candidates.append(flat_candidate)
    if target_item:
        from agent.itinerary.repairs import _rail_endpoint_agrees, _rail_item_endpoint

        all_candidates = list(candidates)
        endpoint = _rail_item_endpoint(target_item)
        if endpoint:
            same_endpoint = [
                candidate for candidate in candidates
                if _rail_station_key(candidate[endpoint[0]]) == endpoint[1]
            ]
            items = days[day_index].get("items") or []
            same_items = [item for item in items if _rail_item_endpoint(item) == endpoint]
            if len(same_endpoint) != 1 or len(same_items) != 1:
                return None
            candidate = same_endpoint[0]
            return candidate if _rail_endpoint_agrees(target_item, candidate) else None
        source = target_item.get("source")
        evidence_id = source.get("evidence_id") if isinstance(source, dict) else None
        title = str(target_item.get("title") or "")
        claim = " ".join((title, str(target_item.get("tips") or "")))
        train_codes = {
            code.upper()
            for code in re.findall(
                r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE
            )
        }
        route_title = re.sub(
            r"[（(](?:商务座|一等座|二等座|软卧|硬卧|硬座|无座|[GDKTZCS]\d{1,5})[）)]\s*$",
            "",
            title,
            flags=re.IGNORECASE,
        )
        route_match = re.fullmatch(
            r"\s*(.+?)\s*(?:→|->|至|-)\s*(.+?)\s*(?:高铁|动车|火车|列车)?\s*",
            route_title,
        )
        station_match = re.search(
            r"([\u4e00-\u9fffA-Za-z0-9]+(?:站)?)(出发|到达)",
            title,
        )

        def route_matches(candidate: dict[str, Any]) -> bool:
            if route_match:
                return (
                    _rail_station_key(route_match.group(1))
                    == _rail_station_key(candidate.get("from_station"))
                    and _rail_station_key(route_match.group(2))
                    == _rail_station_key(candidate.get("to_station"))
                )
            if station_match:
                field = "from_station" if station_match.group(2) == "出发" else "to_station"
                return _rail_station_key(station_match.group(1)) == _rail_station_key(candidate.get(field))
            return True

        if evidence_id and allow_source_evidence:
            candidates = [
                candidate for candidate in candidates
                if candidate["evidence_id"] == evidence_id and route_matches(candidate)
            ]
        else:
            has_route = bool(route_match or station_match)
            if has_route:
                candidates = [candidate for candidate in candidates if route_matches(candidate)]
            if len(candidates) != 1 and len(train_codes) == 1:
                candidates = [
                    candidate for candidate in candidates
                    if candidate["train_code"] in train_codes
                ]
            elif len(train_codes) > 1:
                return None
        if len(candidates) == 1:
            return candidates[0]
        if (
            route_match
            and not any(route_matches(candidate) for candidate in candidates)
            and request_messages
            and _rail_day_item_request_allows_station_correction(
                request_messages, parsed_itinerary, target_item, all_candidates
            )
        ):
            matches = [
                candidate
                for candidate in station_repair_candidates
                if _rail_day_item_facts_match_candidate(
                    target_item, candidate, parsed_itinerary.request_summary.travelers
                )
            ]
            if len(matches) == 1:
                return matches[0]
    return candidates[0] if len(candidates) == 1 else None


def _rail_day_item_request_allows_station_correction(
    request_messages: list[dict[str, Any]],
    itinerary: Any,
    item: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> bool:
    if not request_messages or any(
        not is_user_request(message)
        or not isinstance(message.get("content"), str)
        or not message["content"].strip()
        for message in request_messages
    ):
        return False
    texts = [message["content"] for message in request_messages]
    request_text = "\n".join(texts)
    slots = {}
    for text in texts:
        slots.update(parse_intent(text))
    summary = itinerary.request_summary
    if any(
        slots.get(key) != getattr(summary, key, None)
        for key in ("origin", "destination", "start_date", "end_date")
    ):
        return False
    if re.search(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", request_text, re.IGNORECASE):
        return False
    if re.search(r"[\u4e00-\u9fffA-Za-z0-9]{1,12}站", request_text):
        return False
    if any(
        city and re.search(re.escape(city) + r"[东南西北](?:站)?", request_text)
        for city in (summary.origin, summary.destination)
    ):
        return False

    from agent.itinerary.evidence import _rail_station_key

    text_without_spaces = re.sub(r"\s+", "", request_text)
    route_title = re.sub(
        r"[（(](?:商务座|一等座|二等座|软卧|硬卧|硬座|无座|[GDKTZCS]\d{1,5})[）)]\s*$",
        "",
        str(item.get("title") or ""),
        flags=re.IGNORECASE,
    )
    route_match = re.fullmatch(r"\s*(.+?)\s*(?:→|->|至|-)\s*(.+?)\s*", route_title)
    station_names = []
    if route_match:
        station_names.extend(route_match.groups())
    for candidate in candidates:
        station_names.extend((candidate.get("from_station"), candidate.get("to_station")))
    for station in station_names:
        station_key = _rail_station_key(station)
        if station_key and station_key not in {summary.origin, summary.destination} and station_key in text_without_spaces:
            return False
    return True


def _rail_day_item_facts_match_candidate(
    item: dict[str, Any], candidate: dict[str, Any], travelers: int | None,
) -> bool:
    claim = " ".join((str(item.get("title") or ""), str(item.get("tips") or "")))
    train_codes = {
        code.upper()
        for code in re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE)
    }
    seats = [
        seat for seat in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
        if seat in claim
    ]
    fare_tokens = re.findall(
        r"(?:(?:[¥￥]\s*(\d+(?:\.\d+)?))|(?:(\d+(?:\.\d+)?)\s*(?:元|人民币)))\s*(/人|每人)?",
        claim,
    )
    fares = [
        (float(currency or yuan), bool(per_person))
        for currency, yuan, per_person in fare_tokens
    ]
    time_match = re.fullmatch(
        r"\s*(\d{1,2}:\d{2})\s*[-–—至]\s*(\d{1,2}:\d{2})\s*",
        str(item.get("time_slot") or ""),
    )
    source = item.get("source")
    source = source if isinstance(source, dict) else {}
    source_id = source.get("evidence_id")
    if (
        len(train_codes) != 1
        or train_codes != {str(candidate.get("train_code") or "").upper()}
        or len(seats) != 1
        or seats[0] != candidate.get("seat")
        or not fares
        or not time_match
        or tuple(time_match.groups()) != (
            candidate.get("departure_time"), candidate.get("arrival_time")
        )
        or item.get("duration_min") != candidate.get("duration_min")
        or source_id and source_id != candidate.get("evidence_id")
        or source.get("kind") == "tool" and source.get("tool") != "rail__get-tickets"
    ):
        return False
    fare = candidate.get("fare_cny_per_person")
    if isinstance(fare, bool) or not isinstance(fare, (int, float)) or not math.isfinite(float(fare)):
        return False
    return all(
        abs(value - float(fare)) <= 0.01
        if per_person
        else abs(value - float(fare)) <= 0.01
        or bool(travelers) and abs(value - float(fare) * travelers) <= 0.01
        for value, per_person in fares
    )


def _verified_rail_candidates_for_transport(
    path: str,
    itinerary: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    named_station_pair: bool = False,
    city_scope: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    """Expose only successful same-date, same-direction ticket options for a repair."""
    match = re.fullmatch(r"/transport/(\d+)(?:/(route_steps|alternatives)/(\d+))?", path)
    if match is None:
        return [], False
    transport_index = int(match.group(1))
    legs = itinerary.get("transport")
    if not isinstance(legs, list) or transport_index >= len(legs):
        return [], False
    raw_leg = legs[transport_index]
    if not isinstance(raw_leg, dict):
        return [], False
    fact_path = f"transport[{transport_index}]"
    fact = raw_leg
    if match.group(2) and match.group(3):
        collection = raw_leg.get(match.group(2))
        step_index = int(match.group(3))
        if not isinstance(collection, list) or step_index >= len(collection):
            return [], False
        fact = collection[step_index]
        if not isinstance(fact, dict):
            return [], False
        fact_path += f".{match.group(2)}[{step_index}]"

    from agent.itinerary.evidence import (
        _main_rail_claim,
        _rail_query_matches_scope,
        _rail_station_key,
        _rail_station_specific,
        _user_locks_rail_selection,
    )
    from agent.itinerary.pipeline import _rail_scope_for_fact, _transport_fact_date
    from agent.itinerary.repairs import _complete_verified_rail_candidate
    from agent.planning.intent import CITY_RE
    from agent.schemas import Itinerary, TransportItem, TransportStep

    try:
        parsed_itinerary = Itinerary.model_validate(itinerary)
        parsed_fact = (
            TransportStep.model_validate(fact)
            if ".route_steps[" in fact_path or ".alternatives[" in fact_path
            else TransportItem.model_validate(fact)
        )
    except (TypeError, ValueError):
        return [], False
    scope = _rail_scope_for_fact(parsed_itinerary, parsed_fact, messages)
    travel_date = _transport_fact_date(
        fact_path, parsed_fact, parsed_itinerary, messages
    )
    if not scope or not travel_date:
        return [], False
    placeholder_station = bool(
        re.search(r"待选|待核验|待确认|未选", f"{parsed_fact.from_name} {parsed_fact.to_name}")
    )
    if city_scope and (
        named_station_pair or match.group(2)
        or (
            not placeholder_station
            and _rail_station_key(parsed_fact.from_name) != _rail_station_key(scope[0])
        )
        or (
            not placeholder_station
            and _rail_station_key(parsed_fact.to_name) != _rail_station_key(scope[1])
        )
        or _user_locks_rail_selection(messages, *scope)
    ):
        return [], False
    named_codes: set[str] = set()
    named_seats: set[str] = set()
    named_step_evidence_ids: set[str] = set()
    if named_station_pair:
        if match.group(2):
            return [], False
        from agent.itinerary.schedule import _is_rail_mode

        if parsed_fact.source.tool not in {None, "rail__get-tickets"}:
            return [], False
        parent_evidence_id = parsed_fact.source.evidence_id
        if parent_evidence_id is not None and (
            not parent_evidence_id.strip() or parent_evidence_id != parent_evidence_id.strip()
        ):
            return [], False
        claims = [_main_rail_claim(f"{parsed_fact.mode} {parsed_fact.summary or ''}")]
        for step in parsed_fact.route_steps:
            if (
                not _is_rail_mode(step.mode)
                or _rail_station_key(step.from_name) != _rail_station_key(parsed_fact.from_name)
                or _rail_station_key(step.to_name) != _rail_station_key(parsed_fact.to_name)
            ):
                continue
            if step.source.tool not in {None, "rail__get-tickets"}:
                return [], False
            step_evidence_id = step.source.evidence_id
            if step_evidence_id is not None:
                if not step_evidence_id.strip() or step_evidence_id != step_evidence_id.strip():
                    return [], False
                named_step_evidence_ids.add(step_evidence_id)
            claims.append(_main_rail_claim(
                " ".join((step.route_name or "", step.instruction, step.mode))
            ))
        if len(named_step_evidence_ids) > 1 or (
            parsed_fact.source.evidence_id
            and named_step_evidence_ids
            and named_step_evidence_ids != {parsed_fact.source.evidence_id}
        ):
            return [], False
        claim = " ".join(claims)
        named_codes = {
            code.upper() for code in re.findall(
                r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE,
            )
        }
        named_seats = {
            seat for seat in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
            if seat in claim
        }
        if len(named_codes) != 1 or len(named_seats) != 1:
            return [], False

    rail_calls: dict[str, list[dict[str, Any]]] = {}
    call_counts: dict[str, int] = {}
    result_counts: dict[str, int] = {}
    for message in messages:
        if message.get("role") == "tool":
            result_id = message.get("tool_call_id")
            if isinstance(result_id, str) and result_id and result_id == result_id.strip():
                result_counts[result_id] = result_counts.get(result_id, 0) + 1
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id or call_id != call_id.strip():
                continue
            call_counts[call_id] = call_counts.get(call_id, 0) + 1
            function = call.get("function") or {}
            if function.get("name") != "rail__get-tickets":
                continue
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if isinstance(arguments, dict) and isinstance(call.get("id"), str):
                rail_calls.setdefault(call_id, []).append(arguments)

    source = fact.get("source") or {}
    preferred_evidence_id = source.get("evidence_id") if isinstance(source, dict) else None
    if named_station_pair and not preferred_evidence_id and named_step_evidence_ids:
        preferred_evidence_id = next(iter(named_step_evidence_ids))
    options: list[dict[str, Any]] = []
    city_seen: set[tuple[str, str, str]] = set()
    city_ambiguous: set[tuple[str, str, str]] = set()
    for message in messages:
        if message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id:
            continue
        calls_for_id = rail_calls.get(call_id, [])
        if (
            call_counts.get(call_id) != 1
            or result_counts.get(call_id) != 1
            or len(calls_for_id) != 1
        ):
            continue
        arguments = calls_for_id[0]
        if (
            arguments.get("date") != travel_date
            or preferred_evidence_id and call_id != preferred_evidence_id
            or not _rail_query_matches_scope(scope[0], arguments.get("fromStation"))
            or not _rail_query_matches_scope(scope[1], arguments.get("toStation"))
        ):
            continue
        try:
            envelope = json.loads(message.get("content") or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        if (
            not isinstance(envelope, dict)
            or envelope.get("ok") is not True
            or envelope.get("tool") != "rail__get-tickets"
        ):
            continue
        result = envelope.get("data")
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except json.JSONDecodeError:
                continue
        if not isinstance(result, list):
            continue
        for candidate in result:
            if (
                not isinstance(candidate, dict)
                or candidate.get("start_date") != travel_date
                or candidate.get("arrive_date") is not None
                and candidate.get("arrive_date") != travel_date
                or not named_station_pair and not city_scope and (
                    _rail_station_key(candidate.get("from_station"))
                    != _rail_station_key(parsed_fact.from_name)
                    or _rail_station_key(candidate.get("to_station"))
                    != _rail_station_key(parsed_fact.to_name)
                )
                or named_station_pair and (
                    str(candidate.get("start_train_code") or "").upper() not in named_codes
                    or any(
                        (known_city := CITY_RE.search(str(candidate.get(station_key) or "")))
                        and not _rail_query_matches_scope(city, known_city.group())
                        for city, station_key in zip(scope, ("from_station", "to_station"))
                    )
                    or any(
                        _rail_station_specific(arguments.get(query_key))
                        and _rail_station_key(arguments.get(query_key)) != _rail_station_key(candidate.get(station_key))
                        for query_key, station_key in (("fromStation", "from_station"), ("toStation", "to_station"))
                    )
                )
                or city_scope and (
                    any(
                        (known_city := CITY_RE.search(str(candidate.get(station_key) or "")))
                        and not _rail_query_matches_scope(city, known_city.group())
                        for city, station_key in zip(scope, ("from_station", "to_station"))
                    )
                    or any(
                        _rail_station_specific(arguments.get(query_key))
                        and _rail_station_key(arguments.get(query_key)) != _rail_station_key(candidate.get(station_key))
                        for query_key, station_key in (("fromStation", "from_station"), ("toStation", "to_station"))
                    )
                )
            ):
                continue
            duration = re.fullmatch(r"(\d+):([0-5]\d)", str(candidate.get("lishi") or ""))
            prices = candidate.get("prices")
            if duration is None or not isinstance(prices, list):
                continue
            if named_station_pair:
                prices = [
                    price for price in prices
                    if isinstance(price, dict) and price.get("seat_name") in named_seats
                ]
                if len(prices) != 1:
                    continue
            for price in prices:
                if not isinstance(price, dict):
                    continue
                if not _rail_seats_available(price.get("num"), parsed_itinerary.request_summary.travelers):
                    continue
                option = _complete_verified_rail_candidate({
                    "date": travel_date,
                    "from_station": candidate.get("from_station"),
                    "to_station": candidate.get("to_station"),
                    "train_code": candidate.get("start_train_code"),
                    "seat": price.get("seat_name"),
                    "fare_cny_per_person": price.get("price"),
                    "departure_time": candidate.get("start_time"),
                    "arrival_time": candidate.get("arrive_time"),
                    "duration_min": int(duration.group(1)) * 60 + int(duration.group(2)),
                    "evidence_id": call_id,
                })
                if city_scope and option is not None:
                    key = (call_id, option["train_code"], option["seat"])
                    if key in city_seen:
                        city_ambiguous.add(key)
                    city_seen.add(key)
                if named_station_pair and option is not None and option in options:
                    return [], False
                if option is not None and option not in options:
                    options.append(option)

    if city_scope:
        options = [option for option in options if (
            option["evidence_id"], option["train_code"], option["seat"]
        ) not in city_ambiguous]
    limit = 12
    return options[:limit], len(options) > limit
