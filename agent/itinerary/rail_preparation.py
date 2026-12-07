"""Prepare railway facts, return legs and budget evidence before final validation."""

import json
import math
import re
from decimal import Decimal
from itertools import pairwise
from typing import Any

from agent.itinerary.evidence import (
    _bind_rail_candidate,
    _rail_fact_evidence_id,
    _rail_query_matches_scope,
    _rail_result_rows,
    _rail_station_key,
    _rail_summary_agrees,
)
from agent.itinerary.money import quantize_cny, split_cny, sum_cny
from agent.planning.intent import (
    CITY_RE,
    parse_intent,
    structured_trip_header,
    structured_trip_stops,
)
from agent.planning.messages import is_user_request
from agent.schemas import DayItem, Itinerary, Source, TransportItem, TransportStep


def _is_rail_budget_line(label: str) -> bool:
    return bool(re.search(
        r"高铁|铁路|火车|动车|车票|"
        r"(?:往返|双程|去程|返程|单程).{0,6}(?:一等座|二等座)|"
        r"(?:一等座|二等座).{0,6}(?:往返|双程|去程|返程|单程)",
        label,
    ))


def _has_rail_budget_line(itinerary: Itinerary) -> bool:
    estimate = itinerary.budget_estimate
    return bool(
        estimate
        and any(
            _is_rail_budget_line(line.item)
            for line in estimate.breakdown
        )
    )


def _structured_rail_waypoints(messages: list[dict[str, Any]]) -> list[str]:
    for message in reversed(messages):
        if not is_user_request(message):
            continue
        header = structured_trip_header(str(message.get("content") or ""))
        if header:
            return [stop["name"] for stop in structured_trip_stops(header)]
    return []


def planned_rail_waypoints(
    messages: list[dict[str, Any]],
    *,
    origin: str | None = None,
    destination: str | None = None,
) -> list[str]:
    """Return intermediate rail waypoints from structured forms or multi-city stay segments."""
    if structured := _structured_rail_waypoints(messages):
        return structured
    for message in reversed(messages):
        if not is_user_request(message):
            continue
        text = str(message.get("content") or "")
        if not text.strip():
            continue
        slots = parse_intent(text)
        segments = slots.get("city_segments") or []
        if len(segments) >= 2:
            stay_cities = [str(seg["city"]) for seg in segments if seg.get("city")]
            if len(stay_cities) < 2:
                return []
            orig_key = (origin or str(slots.get("origin") or "")).strip().removesuffix("市")
            dest_key = (destination or str(slots.get("destination") or "")).strip().removesuffix("市")
            if dest_key and dest_key != stay_cities[-1].removesuffix("市"):
                return []
            if orig_key and orig_key != stay_cities[0].removesuffix("市"):
                return stay_cities[:-1]
            return stay_cities[1:-1]
        route_stops = slots.get("route_stops") or []
        if route_stops:
            return [
                str(stop["name"]).strip()
                for stop in route_stops
                if isinstance(stop, dict) and str(stop.get("name") or "").strip()
            ]
        return []
    return []


def _roundtrip_requested(
    messages: list[dict[str, Any]], itinerary: Itinerary | None = None
) -> bool:
    cities = set()
    if itinerary is not None:
        for value in (
            itinerary.request_summary.origin,
            itinerary.request_summary.destination,
        ):
            if match := CITY_RE.search(str(value or "")):
                cities.add(match.group(1))
    if not cities:
        for message in messages:
            if is_user_request(message):
                cities.update(match.group(1) for match in CITY_RE.finditer(
                    str(message.get("content") or "")
                ))
    abbreviations = {
        "上海": "沪", "杭州": "杭", "苏州": "苏", "南京": "宁",
        "成都": "蓉", "重庆": "渝", "北京": "京", "广州": "穗",
        "深圳": "深",
    }
    return_places = {"家"}
    return_places.update(cities)
    return_places.update(
        abbreviations[city] for city in cities if city in abbreviations
    )
    places_pattern = "|".join(
        re.escape(place) for place in sorted(return_places, key=len, reverse=True)
    )
    return_destination = rf"(?:返(?:回|到)?|回(?:到)?)(?:{places_pattern})"
    terms = rf"(?:往返|来回|当天来回|返程|回程|{return_destination})"
    returned = re.compile(terms)
    negated = re.compile(
        rf"(?:不需要|无需|不用|不必|不要|不安排|不含|取消|不再|不想|不(?=回|返)|改为|改成)"
        rf"\s*(?:安排|计划|考虑|走)?\s*{terms}|"
        rf"{terms}\s*(?:不需要|无需|不用|不必|不要|不安排|不含|取消|不再|不想)|"
        r"(?:改为|改成|改走|改|安排为|只安排|只走|仅安排|仅走|按)\s*单程|"
        rf"(?:改为|改成|调整为)\s*(?:只去|只到|仅去|仅到)\s*(?:{CITY_RE.pattern})"
    )
    requested = False
    for message in messages:
        if not is_user_request(message):
            continue
        text = str(message.get("content") or "")
        if header := structured_trip_header(text):
            requested = "往返安排：安排往返" in header.splitlines()
            text = text.removeprefix(header)
        events = []
        for clause in re.finditer(r"[^，。；！？\n]+", text):
            clause_text = clause.group()
            negative_matches = list(negated.finditer(clause_text))
            comparison_match = re.search(r"比较|对比|对照", clause_text)
            comparison_span = None
            if (
                comparison_match
                and re.search(r"(?:往返|返程|回程|来回|当天来回)", clause_text)
                and re.search(r"单程|票价|价格|费用|车票|票", clause_text)
            ):
                comparison_start = comparison_match.start()
                comparison_end = len(clause_text)
                explicit_choice = re.search(
                    r"(?:改为|改成|改走|改|安排为|只安排|只走|仅安排|仅走|按)\s*单程|"
                    r"(?:改为|改成|调整为)\s*(?:只去|只到|仅去|仅到)\s*(?:"
                    + CITY_RE.pattern
                    + r")|(?:安排|计划|选择|确定|采用|按)\s*(?:当天)?(?:往返|来回)",
                    clause_text[comparison_match.end():],
                )
                if explicit_choice:
                    comparison_end = min(
                        comparison_end,
                        comparison_match.end() + explicit_choice.start(),
                    )
                comparison_span = (comparison_start, comparison_end)
            events.extend((clause.start() + match.end(), False) for match in negative_matches)
            events.extend(
                (clause.start() + match.end(), True)
                for match in returned.finditer(clause_text)
                if not any(
                    denial.start() <= match.start() < denial.end()
                    for denial in negative_matches
                )
                and not (
                    comparison_span
                    and comparison_span[0] <= match.start() < comparison_span[1]
                )
            )
        for _position, state in sorted(events):
            requested = state
    return requested


def explicit_one_way_requested(
    messages: list[dict[str, Any]], itinerary: Itinerary | None = None
) -> bool:
    """True when the user explicitly requests a one-way or non-returning intercity trip."""
    if _roundtrip_requested(messages, itinerary):
        return False
    one_way_pattern = re.compile(
        r"(?:只安排|只走|仅安排|仅走|改为|改成|按|选)?单程"
        r"(?!\s*(?:约?\s*\d|耗时|时间|距离|历时))"
        r"|(?:不需要|无需|不用|不必|不要|不安排|不含|取消|不再|不想)\s*"
        r"(?:安排|计划|考虑|走)?\s*(?:返程|回程|往返|来回)"
        r"|不(?:返(?:回|到)?|回(?:到)?)(?:家|[\u4e00-\u9fff]{1,6})"
    )
    explicit = False
    for message in messages:
        if not is_user_request(message):
            continue
        text = str(message.get("content") or "")
        if header := structured_trip_header(text):
            lines = header.splitlines()
            if "往返安排：只安排单程" in lines:
                explicit = True
            elif "往返安排：安排往返" in lines:
                explicit = False
            text = text.removeprefix(header)
        for clause in re.finditer(r"[^，。；！？\n]+", text):
            clause_text = clause.group()
            comparison_match = re.search(r"比较|对比|对照", clause_text)
            comparison_span = None
            if (
                comparison_match
                and re.search(r"(?:往返|返程|回程|来回|当天来回)", clause_text)
                and re.search(r"单程|票价|价格|费用|车票|票", clause_text)
            ):
                comparison_start = comparison_match.start()
                comparison_end = len(clause_text)
                explicit_choice = re.search(
                    r"(?:改为|改成|改走|改|安排为|只安排|只走|仅安排|仅走|按)\s*单程"
                    r"|(?:改为|改成|调整为)\s*(?:只去|只到|仅去|仅到)\s*(?:"
                    + CITY_RE.pattern
                    + r")|(?:安排|计划|选择|确定|采用|按)\s*(?:当天)?(?:往返|来回)",
                    clause_text[comparison_match.end():],
                )
                if explicit_choice:
                    comparison_end = min(
                        comparison_end,
                        comparison_match.end() + explicit_choice.start(),
                    )
                comparison_span = (comparison_start, comparison_end)
            for match in one_way_pattern.finditer(clause_text):
                if (
                    comparison_span
                    and comparison_span[0] <= match.start() < comparison_span[1]
                ):
                    continue
                explicit = True
    if explicit:
        return True
    latest_request = next(
        (
            str(message.get("content") or "")
            for message in reversed(messages)
            if is_user_request(message) and str(message.get("content") or "").strip()
        ),
        "",
    )
    if latest_request:
        slots = parse_intent(latest_request)
        segments = slots.get("city_segments") or []
        if len(segments) >= 2:
            first_city = str(segments[0].get("city") or "").removesuffix("市")
            orig_key = str(
                slots.get("origin") or (itinerary.request_summary.origin if itinerary else "") or ""
            ).strip().removesuffix("市")
            if not orig_key or orig_key == first_city:
                return True
    return False


def _effective_roundtrip_for_rail_budget(
    itinerary: Itinerary, messages: list[dict[str, Any]]
) -> bool:
    """Allow rail budget reconciliation when verified roundtrip rail legs exist without explicit one-way intent."""
    if _roundtrip_requested(messages, itinerary):
        return True
    if explicit_one_way_requested(messages, itinerary):
        return False
    request = itinerary.request_summary
    if not request.origin or not request.destination or not request.end_date:
        return False
    from agent.itinerary.schedule import _is_rail_mode, _rail_fact_result_is_unique

    def _is_verified_rail_leg(
        index: int,
        leg: TransportItem,
        expected_scope: tuple[str, str],
        expected_date: str | None = None,
    ) -> bool:
        if (
            not _is_rail_mode(leg.mode)
            or _rail_scope_for_fact(itinerary, leg, messages) != expected_scope
            or leg.source.kind != "tool"
            or leg.source.tool != "rail__get-tickets"
            or not leg.source.evidence_id
            or leg.fare_cny is None
            or not math.isfinite(leg.fare_cny)
            or leg.fare_cny < 0
        ):
            return False
        travel_date = _transport_fact_date(f"transport[{index}]", leg, itinerary, messages)
        if not travel_date:
            return False
        if expected_date and travel_date != expected_date:
            return False
        if request.start_date and travel_date < request.start_date:
            return False
        if travel_date > request.end_date:
            return False
        evidence_id = _rail_fact_evidence_id(
            leg,
            messages,
            leg.source.evidence_id,
            travel_date,
            *expected_scope,
        )
        return bool(
            evidence_id
            and evidence_id == leg.source.evidence_id
            and _rail_fact_result_is_unique(
                leg, messages, evidence_id, travel_date, request.travelers
            )
        )

    return_scope = (request.destination, request.origin)
    has_verified_return = any(
        _is_verified_rail_leg(index, leg, return_scope, request.end_date)
        for index, leg in enumerate(itinerary.transport)
    )
    if not has_verified_return:
        return False
    estimate = itinerary.budget_estimate
    if estimate and any(
        _is_rail_budget_line(line.item) and re.search(r"往返|双程|来回", line.item)
        for line in estimate.breakdown
    ):
        return True
    route = [
        request.origin,
        *planned_rail_waypoints(messages, origin=request.origin, destination=request.destination),
        request.destination,
    ]
    outbound_scopes = set(pairwise(route))
    return any(
        any(_is_verified_rail_leg(index, leg, scope) for scope in outbound_scopes)
        for index, leg in enumerate(itinerary.transport)
    )


def _reconcile_roundtrip_rail_budget(
    itinerary: Itinerary, messages: list[dict[str, Any]]
) -> bool:
    """Recalculate standalone rail estimates from selected, verified per-person fares."""
    estimate = itinerary.budget_estimate
    request = itinerary.request_summary
    travelers = request.travelers
    if (
        estimate is None
        or type(travelers) is not int
        or travelers < 1
        or not request.origin
        or not request.destination
        or not request.start_date
    ):
        return False
    roundtrip = _effective_roundtrip_for_rail_budget(itinerary, messages)
    if roundtrip and not request.end_date:
        return False
    from agent.itinerary.schedule import _is_rail_mode, _rail_fact_result_is_unique

    def verified_direction(
        expected_scope: tuple[str, str], expected_date: str | None, earliest_date: str,
    ) -> tuple[Decimal, str, str] | None:
        verified = []
        for index, leg in enumerate(itinerary.transport):
            if (
                not _is_rail_mode(leg.mode)
                or _rail_scope_for_fact(itinerary, leg, messages) != expected_scope
                or leg.source.kind != "tool"
                or leg.source.tool != "rail__get-tickets"
                or not leg.source.evidence_id
                or leg.fare_cny is None
                or not math.isfinite(leg.fare_cny)
                or leg.fare_cny < 0
            ):
                continue
            travel_date = _transport_fact_date(f"transport[{index}]", leg, itinerary, messages)
            if (
                not travel_date
                or expected_date and travel_date != expected_date
                or travel_date < earliest_date
                or request.end_date and travel_date > request.end_date
            ):
                continue
            evidence_id = _rail_fact_evidence_id(
                leg,
                messages,
                leg.source.evidence_id,
                travel_date,
                *expected_scope,
            )
            if (
                evidence_id == leg.source.evidence_id
                and _rail_fact_result_is_unique(
                    leg, messages, evidence_id, travel_date, request.travelers
                )
            ):
                verified.append((Decimal(str(leg.fare_cny)), travel_date,
                                 f"{travel_date} {leg.from_name}→{leg.to_name}；{leg.summary}"))
        return verified[0] if len(verified) == 1 else None

    latest_text = next(
        (
            str(msg.get("content") or "")
            for msg in reversed(messages)
            if is_user_request(msg) and str(msg.get("content") or "").strip()
        ),
        "",
    )
    city_segments = parse_intent(latest_text).get("city_segments") or [] if latest_text else []
    no_external_origin = bool(
        len(city_segments) >= 2
        and request.origin.removesuffix("市") == str(city_segments[0].get("city") or "").removesuffix("市")
    )
    route = [
        request.origin,
        *planned_rail_waypoints(messages, origin=request.origin, destination=request.destination),
        request.destination,
    ]
    outbound = Decimal(0)
    outbound_details = []
    earliest = request.start_date
    for index, scope in enumerate(pairwise(route)):
        expected_date = None if (index == 0 and no_external_origin) else (request.start_date if index == 0 else None)
        leg = verified_direction(scope, expected_date, earliest)
        if leg is None:
            return False
        fare, earliest, detail = leg
        outbound += fare
        outbound_details.append(detail)
    returning = (
        verified_direction((request.destination, request.origin), request.end_date, earliest)
        if roundtrip else None
    )
    if roundtrip and returning is None:
        return False

    rail_lines = [
        line
        for line in estimate.breakdown
        if _is_rail_budget_line(line.item)
        and not re.search(r"市内|公交|地铁|出租|打车|接驳|当地|住宿|酒店|门票|餐饮|机票|航班|其他|(?:及|和|与|含|、|\+)\s*交通", line.item)
    ]
    if not rail_lines:
        return False
    if any(line.amount_cny is None for line in rail_lines):
        return False
    fares = {"outbound": outbound}
    if returning is not None:
        fares["returning"] = returning[0]
    covered: set[str] = set()
    corrections = []
    for line in rail_lines:
        if re.search(r"往返|双程|来回", line.item):
            if not roundtrip:
                return False
            directions = set(fares)
        elif re.search(r"返程|回程", line.item):
            directions = {"returning"}
        elif "去程" in line.item or (not roundtrip and "单程" in line.item):
            directions = {"outbound"}
        elif len(rail_lines) == 1:
            directions = set(fares)
        else:
            return False
        if covered.intersection(directions) or not directions <= fares.keys():
            return False
        covered.update(directions)
        amount = sum(fares[direction] for direction in directions) * travelers
        basis = "；".join([*(outbound_details if "outbound" in directions else []),
                          *([returning[2]] if "returning" in directions else [])])
        corrections.append((line, float(quantize_cny(amount)), basis))
    if covered != fares.keys():
        return False
    changed = any(line.amount_cny is None or not math.isclose(line.amount_cny, amount, abs_tol=0.01, rel_tol=0)
                  for line, amount, _ in corrections)
    for line, amount, basis in corrections:
        line.amount_cny = amount
        line.unit_price_cny = split_cny(amount, travelers)
        line.quantity, line.unit = travelers, "人"
        line.basis = basis + "；按查询票价和人数核算，儿童优惠资格另行确认"
    if not changed:
        return True
    estimate.total_cny = sum_cny(line.amount_cny for line in estimate.breakdown)
    note = (
        "参考预算中的铁路分项已按已核验车票价格和出行人数重算，并核对单程或往返方向；"
        "票价为查询时金额，预订前请复核。"
    )
    if note not in itinerary.unconfirmed:
        itinerary.unconfirmed.append(note)
    return True


def _prepare_rail_facts(itinerary: Itinerary, messages: list[dict[str, Any]]) -> None:
    """Select sourced train legs before map coverage is calculated."""
    from agent.itinerary.schedule import (
        _is_rail_mode,
        _rail_fact_result_is_unique,
        split_reverse_rail_steps,
    )

    split_reverse_rail_steps(itinerary, messages=messages)
    _normalize_verified_roundtrip_summaries(itinerary, messages)
    requested_seat = _requested_rail_seat(messages)
    request = itinerary.request_summary
    return_selection_locked = bool(
        request.origin
        and request.destination
        and request.end_date
        and _user_locked_return_selection(
            messages, request.origin, request.destination, request.end_date
        )
    )
    for index, leg in enumerate(itinerary.transport):
        if not _is_rail_mode(leg.mode):
            continue
        if leg.source.kind == "tool" and leg.source.tool != "rail__get-tickets":
            wrapped_evidence_id = _wrapped_rail_result_id(leg.source.tool, messages)
            if wrapped_evidence_id:
                leg.source.tool = "rail__get-tickets"
                leg.source.evidence_id = wrapped_evidence_id
        if leg.source.tool != "rail__get-tickets" and (
            leg.source.kind != "inference"
            or not re.search(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", leg.summary or "", re.IGNORECASE)
        ):
            continue
        seat_name = requested_seat or _rail_claimed_seat(leg)
        if not seat_name:
            continue
        travel_date = _transport_fact_date(f"transport[{index}]", leg, itinerary, messages)
        scope = _rail_scope_for_fact(itinerary, leg, messages)
        if return_selection_locked and scope == (request.destination, request.origin):
            continue
        evidence_id = _rail_fact_evidence_id(
            leg, messages, leg.source.evidence_id, travel_date, *(scope or (None, None))
        )
        if scope and not (
            evidence_id and travel_date
            and _rail_fact_result_is_unique(leg, messages, evidence_id, travel_date, request.travelers)
        ):
            _bind_rail_candidate(
                leg, messages, travel_date, seat_name, *scope, travelers=request.travelers
            )
    return_seat = requested_seat or next(
        (
            _rail_claimed_seat(leg)
            for leg in itinerary.transport
            if leg.source.tool == "rail__get-tickets"
            and _rail_scope_for_fact(itinerary, leg, messages)
            == (itinerary.request_summary.origin, itinerary.request_summary.destination)
            and _rail_claimed_seat(leg)
        ),
        None,
    )
    _ensure_roundtrip_return(itinerary, messages, return_seat)
    _remove_superseded_rail_placeholders(itinerary, messages)
    _ensure_missing_rail_directions(itinerary, messages)
    _sync_verified_rail_day_items(itinerary, messages)


def _remove_superseded_rail_placeholders(itinerary: Itinerary, messages: list[dict[str, Any]]) -> None:
    """Discard fact-free drafts only after a unique requested direction is verified."""
    from agent.itinerary.locks import has_explicit_lock
    from agent.itinerary.schedule import _is_rail_mode, _verified_rail_schedule_fact

    request = itinerary.request_summary
    if (not request.origin or not request.destination or not request.start_date or not request.end_date
            or not _roundtrip_requested(messages, itinerary)
            or planned_rail_waypoints(messages, origin=request.origin, destination=request.destination)):
        return
    dates = {(request.origin, request.destination): request.start_date,
             (request.destination, request.origin): request.end_date}
    selections: dict[tuple[tuple[str, str], str], list[TransportItem]] = {}
    for index, leg in enumerate(itinerary.transport):
        if not _is_rail_mode(leg.mode):
            continue
        scope = _rail_scope_for_fact(itinerary, leg, messages)
        travel_date = _transport_fact_date(f"transport[{index}]", leg, itinerary, messages)
        if (scope and travel_date == dates.get(scope)
                and _verified_rail_schedule_fact(leg, travel_date, messages, request.travelers, itinerary=itinerary)):
            selections.setdefault((scope, travel_date), []).append(leg)
    user_text = _rail_station_key("\n".join(
        str(message.get("content") or "") for message in messages if is_user_request(message)
    ))
    obsolete: set[int] = set()
    for (scope, travel_date), selected in selections.items():
        if len(selected) != 1:
            continue
        anchor = selected[0]
        # Strict selection verification above guarantees one exact call and result.
        call = next(call for message in messages for call in message.get("tool_calls") or []
                    if call.get("id") == anchor.source.evidence_id)
        args = call["function"].get("arguments") or {}
        if isinstance(args, str):
            args = json.loads(args)
        if (_rail_station_key(args.get("fromStation")) != _rail_station_key(scope[0])
                or _rail_station_key(args.get("toStation")) != _rail_station_key(scope[1])):
            continue
        result = next(message for message in messages if message.get("role") == "tool"
                      and message.get("tool_call_id") == anchor.source.evidence_id)
        rows = _rail_result_rows(json.loads(result["content"])) or []
        station_pairs = {
            (_rail_station_key(row.get("from_station")), _rail_station_key(row.get("to_station")))
            for row in rows if isinstance(row, dict) and row.get("start_date") == travel_date
        }
        covered_names = {_rail_station_key(name) for name in (*scope, anchor.from_name, anchor.to_name)}
        for leg in itinerary.transport:
            claim = f"{leg.mode} {leg.summary}"
            if (not _is_rail_mode(leg.mode) or leg.source.kind not in {"knowledge", "inference"}
                    or leg.source.tool or leg.source.evidence_id or leg.departure_window
                    or leg.route_steps or leg.alternatives
                    or any(value is not None for value in (leg.duration_min, leg.fare_cny, leg.distance_km, leg.route_geometry))
                    or not re.search(r"待核验|待确认|待查询|尚未绑定|未能绑定|未锁定", claim)
                    or re.search(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)|[¥￥]|\d+(?:\.\d+)?\s*元|\d{1,2}[:：]\d{2}", claim, re.IGNORECASE)
                    or re.search(r"用户(?:自选|自行|指定|已选)", leg.source.note or "")
                    or has_explicit_lock(f"{leg.source.note or ''} {leg.summary}")):
                continue
            pair = (_rail_station_key(leg.from_name), _rail_station_key(leg.to_name))
            if pair not in station_pairs or not all(pair):
                continue
            if leg.day_index is not None and (
                not 0 <= leg.day_index < len(itinerary.days)
                or itinerary.days[leg.day_index].date != travel_date
            ):
                continue
            if any(date != travel_date for date in re.findall(r"\d{4}-\d{2}-\d{2}", claim)):
                continue
            if any(name not in covered_names and name in user_text for name in pair):
                continue
            obsolete.add(id(leg))
    if obsolete:
        itinerary.transport = [leg for leg in itinerary.transport if id(leg) not in obsolete]


_MISSING_RAIL_DIRECTION_NOTE = "用户要求往返铁路，该方向的车次和车站尚未选择"


def _ensure_missing_rail_directions(itinerary: Itinerary, messages: list[dict[str, Any]]) -> None:
    """Expose an absent requested direction without inventing a station or train."""
    from agent.itinerary.schedule import _is_rail_mode

    user_messages = [
        message for message in messages
        if is_user_request(message) and isinstance(message.get("content"), str)
    ]
    text = "\n".join(message["content"] for message in user_messages)
    request = itinerary.request_summary
    if (
        not request.origin or not request.destination
        or not request.start_date or not request.end_date
        or not re.search(r"高铁|铁路|火车|动车|车票|二等座|一等座", text)
        or not _roundtrip_requested(user_messages, itinerary)
        or explicit_one_way_requested(user_messages, itinerary)
        or planned_rail_waypoints(user_messages, origin=request.origin, destination=request.destination)
    ):
        return
    scopes = {
        scope for leg in itinerary.transport
        if _is_rail_mode(leg.mode)
        and (scope := _rail_scope_for_fact(itinerary, leg, messages))
    }
    directions = (
        (request.origin, request.destination, request.start_date, "去程"),
        (request.destination, request.origin, request.end_date, "返程"),
    )
    for origin, destination, travel_date, label in directions:
        if (origin, destination) in scopes:
            continue
        matching_days = [index for index, day in enumerate(itinerary.days) if day.date == travel_date]
        if len(matching_days) != 1:
            continue
        itinerary.transport.append(TransportItem(
            mode="rail", from_name=origin, to_name=destination, day_index=matching_days[0],
            summary=f"{label}铁路车次、时刻和车站待核验。",
            source=Source(kind="knowledge", note=_MISSING_RAIL_DIRECTION_NOTE),
        ))
        note = f"{label}铁路尚未选择可核验的车次和车站，具体接驳待确认。"
        if note not in itinerary.unconfirmed:
            itinerary.unconfirmed.append(note)


def _normalize_verified_roundtrip_summaries(
    itinerary: Itinerary, messages: list[dict[str, Any]],
) -> None:
    """Separate a return clause only after both directions have exact evidence."""
    request = itinerary.request_summary
    if not request.start_date or not request.end_date or not _roundtrip_requested(messages, itinerary):
        return
    from agent.itinerary.schedule import _rail_fact_result_is_unique

    return_pattern = re.compile(
        r"\s*(?:(?P<date>\d{4}-\d{2}-\d{2})\s*)?"
        r"(?:(?P<code>[GDKTZCS]\d{1,5})(?:次(?:列车)?)?\s*[，,]?\s*)?"
        r"(?P<start>\d{1,2}:[0-5]\d)"
        r"(?:\s*[-—至]\s*(?P<end>\d{1,2}:[0-5]\d))?\s*"
        r"(?P<origin>[\u4e00-\u9fffA-Za-z]+?)\s*(?:→|->|至|到)\s*"
        r"(?P<destination>[\u4e00-\u9fffA-Za-z]+?)\s*[，,]\s*"
        r"(?P<seat>商务座|一等座|二等座|软卧|硬卧|硬座|无座)\s*"
        r"[¥￥]?(?P<fare>\d+(?:\.\d+)?)\s*(?:元|人民币)(?:/人|每人)?[。.]?\s*",
        re.IGNORECASE,
    )
    returning = []
    for index, leg in enumerate(itinerary.transport):
        if (
            leg.source.kind != "tool"
            or leg.source.tool != "rail__get-tickets"
            or _rail_scope_for_fact(itinerary, leg, messages) != (request.destination, request.origin)
        ):
            continue
        travel_date = _transport_fact_date(f"transport[{index}]", leg, itinerary, messages)
        evidence_id = _rail_fact_evidence_id(
            leg, messages, leg.source.evidence_id, travel_date,
            request.destination, request.origin,
        )
        if (
            travel_date == request.end_date
            and evidence_id
            and _rail_fact_result_is_unique(leg, messages, evidence_id, travel_date, request.travelers)
        ):
            returning.append((leg, TransportStep(
                mode=leg.mode,
                from_name=leg.from_name,
                to_name=leg.to_name,
                time_window=leg.departure_window,
                duration_min=leg.duration_min,
                fare_cny=leg.fare_cny,
                instruction=leg.summary,
                source=leg.source.model_copy(deep=True),
            )))

    for index, leg in enumerate(itinerary.transport):
        if (
            leg.source.kind != "tool"
            or leg.source.tool != "rail__get-tickets"
            or _rail_scope_for_fact(itinerary, leg, messages) != (request.origin, request.destination)
        ):
            continue
        clauses = re.split(r"[；;。]\s*(?:返程|回程)\s*[:：]?\s*", leg.summary or "")
        if len(clauses) != 2 or not clauses[0].strip():
            continue
        return_claim = return_pattern.fullmatch(clauses[1])
        if return_claim is None or return_claim["date"] not in {None, request.end_date}:
            continue
        matches = [
            candidate for candidate, selected in returning
            if _rail_station_key(candidate.from_name) == _rail_station_key(return_claim["origin"])
            and _rail_station_key(candidate.to_name) == _rail_station_key(return_claim["destination"])
            and _rail_summary_agrees(
                candidate.model_copy(update={"summary": clauses[1]}),
                [selected],
                request.travelers,
            )
            and _rail_claimed_seat(selected) == return_claim["seat"]
            and candidate.departure_window is not None
            and candidate.departure_window.split("-", 1)[0] == return_claim["start"]
            and (
                return_claim["end"] is None
                or candidate.departure_window.split("-", 1)[-1] == return_claim["end"]
            )
        ]
        if len(matches) != 1:
            continue
        trial = leg.model_copy(deep=True, update={"summary": clauses[0].strip()})
        seat = _requested_rail_seat(messages) or _rail_claimed_seat(trial)
        if not seat or not _bind_rail_candidate(
            trial, messages, request.start_date, seat, request.origin, request.destination,
            travelers=request.travelers,
        ):
            continue
        primary_steps = [
            step for step in leg.route_steps
            if _rail_station_key(step.from_name) == _rail_station_key(leg.from_name)
            and _rail_station_key(step.to_name) == _rail_station_key(leg.to_name)
            and step.source.tool == "rail__get-tickets"
        ]
        selected_codes = set(re.findall(
            r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", trial.summary, re.IGNORECASE,
        ))
        nested_codes = {
            code for step in primary_steps
            for code in re.findall(
                r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)",
                f"{step.route_name or ''} {step.instruction}", re.IGNORECASE,
            )
        }
        if (
            _rail_station_key(trial.from_name) != _rail_station_key(leg.from_name)
            or _rail_station_key(trial.to_name) != _rail_station_key(leg.to_name)
            or nested_codes and {code.upper() for code in nested_codes} != selected_codes
            or any(
                source.evidence_id not in {None, trial.source.evidence_id}
                for source in [leg.source, *(step.source for step in primary_steps)]
            )
            or not _rail_summary_agrees(
                leg.model_copy(update={"summary": clauses[0]}), trial.route_steps, request.travelers,
            )
            or not set(re.findall(r"(?<!\d)\d{1,2}:[0-5]\d(?!\d)", clauses[0])).issubset(
                set((trial.departure_window or "").split("-"))
            )
        ):
            continue
        itinerary.transport[index] = trial


def _wrapped_rail_result_id(
    source_tool: str | None, messages: list[dict[str, Any]]
) -> str | None:
    """Resolve the model's observed railway result wrapper to one real query."""
    match = re.fullmatch(r"railway_12306_query_result_([0-9a-f]{12})", source_tool or "")
    if match is None:
        return None
    evidence_id = f"research_{match.group(1)}"
    call_count = 0
    result_messages = []
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if call.get("id") == evidence_id:
                    function = call.get("function") or {}
                    if function.get("name") != "rail__get-tickets":
                        return None
                    call_count += 1
        elif message.get("role") == "tool" and message.get("tool_call_id") == evidence_id:
            result_messages.append(message)
    if call_count != 1 or len(result_messages) != 1:
        return None
    try:
        envelope = json.loads(result_messages[0].get("content") or "{}")
    except (TypeError, json.JSONDecodeError):
        return None
    if (
        not isinstance(envelope, dict)
        or not envelope.get("ok")
        or envelope.get("tool") != "rail__get-tickets"
    ):
        return None
    data = envelope.get("data")
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            return None
    return evidence_id if isinstance(data, list) and data else None


def _ensure_roundtrip_return(
    itinerary: Itinerary, messages: list[dict[str, Any]], seat_name: str | None
) -> None:
    if (
        not seat_name
        or not _roundtrip_requested(messages, itinerary)
        or planned_rail_waypoints(
            messages,
            origin=itinerary.request_summary.origin,
            destination=itinerary.request_summary.destination,
        )
    ):
        return
    request = itinerary.request_summary
    if not request.origin or not request.destination or not request.end_date:
        return
    from agent.itinerary.schedule import _is_rail_mode, _rail_fact_result_is_unique

    outbound_candidates = []
    verified_outbound = []
    for index, leg in enumerate(itinerary.transport):
        if (
            leg.source.kind != "tool"
            or leg.source.tool != "rail__get-tickets"
            or not _is_rail_mode(leg.mode)
            or _rail_scope_for_fact(itinerary, leg, messages)
            != (request.origin, request.destination)
        ):
            continue
        outbound_candidates.append(leg)
        travel_date = _transport_fact_date(f"transport[{index}]", leg, itinerary, messages)
        evidence_id = _rail_fact_evidence_id(
            leg,
            messages,
            leg.source.evidence_id,
            travel_date,
            request.origin,
            request.destination,
        )
        if (
            evidence_id
            and evidence_id == leg.source.evidence_id
            and _rail_fact_result_is_unique(leg, messages, evidence_id, travel_date, request.travelers)
        ):
            verified_outbound.append(leg)
    if len(outbound_candidates) != 1:
        return
    outbound = outbound_candidates[0]
    outbound_verified = len(verified_outbound) == 1 and verified_outbound[0] is outbound
    reverse_legs = [
        leg for leg in itinerary.transport
        if _is_rail_mode(leg.mode)
        and _rail_scope_for_fact(itinerary, leg, messages)
        == (request.destination, request.origin)
    ]
    if any(
        leg.source.kind == "tool"
        and leg.source.tool == "rail__get-tickets"
        and (evidence_id := _rail_fact_evidence_id(
            leg,
            messages,
            leg.source.evidence_id,
            request.end_date,
            request.destination,
            request.origin,
        ))
        and evidence_id == leg.source.evidence_id
        and _rail_fact_result_is_unique(leg, messages, evidence_id, request.end_date, request.travelers)
        for leg in reverse_legs
    ):
        return

    station_locked = _user_locked_return_selection(
        messages, request.origin, request.destination, request.end_date
    )
    for existing in reverse_legs:
        if not _generic_pending_return(existing, request, outbound):
            return
        if outbound_verified and not station_locked and _bind_rail_candidate(
            existing,
            messages,
            request.end_date,
            seat_name,
            outbound.to_name,
            outbound.from_name,
            travelers=request.travelers,
        ):
            return
        return

    if station_locked:
        source = outbound.source.model_copy(deep=True)
        source.kind = "knowledge"
        source.tool = None
        source.evidence_id = None
        source.confidence = min(source.confidence, 0.5)
        source.note = "用户指定的返程车站或车次尚未唯一绑定到查询结果"
        itinerary.transport.append(TransportItem(
            mode=outbound.mode,
            from_name=request.destination,
            to_name=request.origin,
            day_index=len(itinerary.days) - 1 if itinerary.days else None,
            summary="返程车次、时刻和票价待核验。",
            source=source,
        ))
        return
    returning = TransportItem(
        mode=outbound.mode, from_name=outbound.to_name, to_name=outbound.from_name,
        day_index=len(itinerary.days) - 1 if itinerary.days else None,
        summary="返程铁路班次待核验。",
        source=outbound.source.model_copy(deep=True),
    )
    bound = False
    if outbound_verified:
        bound = _bind_rail_candidate(
            returning,
            messages,
            request.end_date,
            seat_name,
            outbound.to_name,
            outbound.from_name,
            travelers=request.travelers,
        )
        if not bound:
            exact_from, exact_to = returning.from_name, returning.to_name
            returning.from_name, returning.to_name = request.destination, request.origin
            bound = _bind_rail_candidate(
                returning,
                messages,
                request.end_date,
                seat_name,
                request.destination,
                request.origin,
                travelers=request.travelers,
            )
            if not bound:
                returning.from_name, returning.to_name = exact_from, exact_to
    if not bound:
        returning.source.kind = "knowledge"
        returning.source.tool = None
        returning.source.evidence_id = None
        returning.source.confidence = min(returning.source.confidence, 0.5)
        returning.source.note = "返程车次尚未绑定到同站点、日期与席别的查询结果"
        returning.summary = "返程车次、时刻和票价待核验。"
    itinerary.transport.append(returning)


def _generic_pending_return(
    leg: TransportItem, request: Any, outbound: TransportItem
) -> bool:
    summary = leg.summary or ""
    has_pending_marker = any(
        marker in summary for marker in ("待核验", "待确认", "待查询", "尚未绑定", "未锁定")
    )
    has_train_or_fare_claim = bool(
        re.search(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", summary, re.IGNORECASE)
        or re.search(r"(?:¥|￥|\d+(?:\.\d+)?)\s*(?:元|人民币)|[¥￥]\s*\d", summary)
    )
    return (
        has_pending_marker
        and not has_train_or_fare_claim
        and not leg.departure_window
        and leg.fare_cny is None
        and not leg.route_steps
        and not leg.alternatives
        and (
            (
                _rail_station_key(leg.from_name) == _rail_station_key(request.destination)
                and _rail_station_key(leg.to_name) == _rail_station_key(request.origin)
            )
            or (
                _rail_station_key(leg.from_name) == _rail_station_key(outbound.to_name)
                and _rail_station_key(leg.to_name) == _rail_station_key(outbound.from_name)
            )
        )
        and leg.source.evidence_id is None
    )


def _user_locked_return_selection(
    messages: list[dict[str, Any]], origin: str, destination: str, travel_date: str
) -> bool:
    user_text = "\n".join(
        str(message.get("content") or "")
        for message in messages if is_user_request(message)
    )
    calls: dict[str, dict[str, Any]] = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") != "rail__get-tickets":
                continue
            args = function.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            if (
                isinstance(args, dict)
                and args.get("date") == travel_date
                and _rail_query_matches_scope(destination, args.get("fromStation"))
                and _rail_query_matches_scope(origin, args.get("toStation"))
                and isinstance(call.get("id"), str)
            ):
                calls[call["id"]] = args
    for message in messages:
        if message.get("role") != "tool" or message.get("tool_call_id") not in calls:
            continue
        try:
            envelope = json.loads(message.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(envelope, dict) or not envelope.get("ok"):
            continue
        data = _rail_result_rows(envelope)
        if not isinstance(data, list):
            continue
        for candidate in data:
            if not isinstance(candidate, dict) or candidate.get("start_date") != travel_date:
                continue
            code = str(candidate.get("start_train_code") or "").strip().upper()
            if code and re.search(
                rf"(?<![A-Z0-9]){re.escape(code)}(?!\d)", user_text, re.IGNORECASE
            ):
                return True
            for field, city in (("from_station", destination), ("to_station", origin)):
                station = str(candidate.get(field) or "").strip()
                if (
                    station
                    and _rail_station_key(station) != _rail_station_key(city)
                    and (station in user_text or station.removesuffix("站") in user_text)
                ):
                    return True
    return False


def _sync_verified_rail_day_items(
    itinerary: Itinerary, messages: list[dict[str, Any]]
) -> None:
    from agent.itinerary.locks import has_explicit_lock
    from agent.itinerary.schedule import _is_rail_mode, _rail_fact_result_is_unique

    verified_by_route: dict[tuple[str, str, str], list[TransportItem]] = {}
    for index, leg in enumerate(itinerary.transport):
        if (
            leg.source.kind != "tool"
            or leg.source.tool != "rail__get-tickets"
            or not leg.source.evidence_id
            or not _is_rail_mode(leg.mode)
        ):
            continue
        travel_date = _transport_fact_date(f"transport[{index}]", leg, itinerary, messages)
        scope = _rail_scope_for_fact(itinerary, leg, messages)
        evidence_id = _rail_fact_evidence_id(
            leg,
            messages,
            leg.source.evidence_id,
            travel_date,
            *(scope or (leg.from_name, leg.to_name)),
        )
        if (
            not evidence_id
            or evidence_id != leg.source.evidence_id
            or not _rail_fact_result_is_unique(
                leg, messages, evidence_id, travel_date, itinerary.request_summary.travelers
            )
        ):
            continue
        if leg.day_index is None:
            days = [i for i, day in enumerate(itinerary.days) if day.date == travel_date]
            if len(days) == 1:
                leg.day_index = days[0]
        route = (
            travel_date or "",
            _rail_station_key(leg.from_name),
            _rail_station_key(leg.to_name),
        )
        verified_by_route.setdefault(route, []).append(leg)

    for day in itinerary.days:
        redundant_arrivals = set()
        for item in day.items:
            if has_explicit_lock(" ".join((item.tips or "", item.source.note or ""))):
                continue
            arrival = re.fullmatch(r"\s*(?:抵达|到达)\s*([\u4e00-\u9fffA-Za-z0-9]+站)\s*", item.title)
            inferred_arrival = (
                arrival is not None and item.kind.casefold() == "activity" and not item.fixed_time
                and item.source.kind == "inference" and not item.source.tool
                and not item.source.evidence_id and not item.source.note
                and item.geo is None and not item.place_ids
                and (item.tips or "").strip().rstrip("。.") in {"", "根据实际到达时间调整"}
            )
            if not inferred_arrival and item.kind.casefold() not in {"transport", "rail", "transit", "commute"}:
                continue
            if item.source.kind == "tool" and item.source.tool != "rail__get-tickets":
                continue
            if item.source.kind not in {"tool", "knowledge", "inference"}:
                continue
            item_claim = " ".join((item.title, item.tips or ""))
            item_train_codes = {
                value.upper()
                for value in re.findall(
                    r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)",
                    item_claim,
                    re.IGNORECASE,
                )
            }
            if len(item_train_codes) > 1:
                continue
            item_seats = {
                value for value in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
                if value in item_claim
            }
            if len(item_seats) > 1:
                continue
            route_title = re.sub(
                r"\s*[（(]?\s*[GDKTZCS]\d{1,5}(?:次)?"
                r"(?:\s*(?:商务座|一等座|二等座|软卧|硬卧|硬座|无座))?\s*[）)]?\s*$",
                "",
                item.title.strip(),
                flags=re.IGNORECASE,
            ).strip()
            match = re.fullmatch(
                r"\s*(?:返程|回程)?\s*(.+?)\s*(?:→|->|至|到)\s*(.+?)\s*",
                route_title,
            )
            arrival_placeholder = False
            if match:
                from_name = re.sub(r"^(?:返程|回程)\s*", "", match.group(1).strip())
                to_name = re.sub(
                    r"\s*[（(]\s*[GDKTZCS]\d{1,5}(?:次)?\s*[）)]\s*$",
                    "",
                    match.group(2),
                    flags=re.IGNORECASE,
                ).strip()
                route = (
                    day.date,
                    _rail_station_key(from_name),
                    _rail_station_key(to_name),
                )
                matches = verified_by_route.get(route, [])
                if len(matches) != 1:
                    continue
                leg = matches[0]
            else:
                generic_placeholder = item.title.strip() in {
                    "铁路交通待核验", "铁路班次待核验"
                }
                if generic_placeholder:
                    if item.fixed_time:
                        continue
                    matches = [
                        leg
                        for (travel_date, _origin_key, _destination_key), legs
                        in verified_by_route.items()
                        if travel_date == day.date
                        for leg in legs
                    ]
                elif arrival and not item.fixed_time:
                    arrival_key = _rail_station_key(arrival.group(1))
                    matches = [
                        leg
                        for (travel_date, _origin_key, destination_key), legs in verified_by_route.items()
                        if travel_date == day.date and destination_key == arrival_key
                        for leg in legs
                    ]
                elif re.fullmatch(r".+(?:出发|到达)", item.title.strip()):
                    evidence_id = _day_item_rail_evidence_id(item, day.date, itinerary, messages)
                    matches = [leg for legs in verified_by_route.values() for leg in legs
                               if leg.source.evidence_id == evidence_id] if evidence_id else []
                else:
                    continue
                if len(matches) != 1:
                    continue
                leg = matches[0]
                arrival_placeholder = bool(arrival and not generic_placeholder)
            if inferred_arrival:
                # A separate inferred arrival duplicates the already scheduled train.
                if any(row is not item and row.source.evidence_id == leg.source.evidence_id
                       and _day_item_rail_evidence_id(row, day.date, itinerary, messages) == leg.source.evidence_id
                       for row in day.items):
                    redundant_arrivals.add(id(item))
                continue
            if (
                item.source.kind == "tool"
                and item.source.evidence_id
                and item.source.evidence_id != leg.source.evidence_id
            ):
                continue
            train_match = re.search(
                r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", leg.summary, re.IGNORECASE
            )
            window = leg.departure_window or ""
            if not train_match or not re.fullmatch(r"\d{1,2}:\d{2}-\d{1,2}:\d{2}", window):
                continue
            if item_train_codes and item_train_codes != {train_match.group(0).upper()}:
                continue
            leg_seats = {
                value for value in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
                if value in leg.summary
            }
            if item_seats and (len(leg_seats) != 1 or item_seats != leg_seats):
                continue
            start, end = window.split("-", 1)
            if item.fixed_time:
                if arrival_placeholder:
                    continue
                current_start = re.match(r"\s*(\d{1,2}:\d{2})\s*[-–—]", item.time_slot)
                if not current_start or current_start.group(1) != start:
                    continue
            title = f"{leg.from_name}→{leg.to_name}（{train_match.group(0).upper()}）"
            if (
                item.title == title
                and item.time_slot == f"{start}-{end}"
                and item.duration_min == leg.duration_min
                and item.source.kind == "tool"
                and item.source.tool == "rail__get-tickets"
                and item.source.evidence_id == leg.source.evidence_id
                and _day_item_rail_evidence_id(item, day.date, itinerary, messages) == leg.source.evidence_id
            ):
                continue
            item.title = title
            item.time_slot = f"{start}-{end}"
            item.duration_min = leg.duration_min
            item.tips = leg.summary
            item.source = leg.source.model_copy(deep=True)

        retained = []
        seen = set()
        for item in day.items:
            if id(item) in redundant_arrivals:
                continue
            removable_duplicate = (
                not item.fixed_time
                and not has_explicit_lock(" ".join((item.tips or "", item.source.note or "")))
                and item.source.kind == "tool"
                and item.source.tool == "rail__get-tickets"
                and _day_item_rail_evidence_id(item, day.date, itinerary, messages)
            )
            key = json.dumps(item.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
            if removable_duplicate and key in seen:
                continue
            retained.append(item)
            if removable_duplicate:
                seen.add(key)
        day.items = retained


def _rail_scope_for_fact(
    itinerary: Itinerary,
    fact: TransportItem | TransportStep,
    messages: list[dict[str, Any]],
) -> tuple[str, str] | None:
    origin = itinerary.request_summary.origin
    destination = itinerary.request_summary.destination
    if not origin or not destination:
        return None
    route = [origin, *planned_rail_waypoints(messages, origin=origin, destination=destination), destination]
    directions = [*pairwise(route), (destination, origin)]

    def direction_scope(from_name: Any, to_name: Any) -> tuple[str, str] | None:
        matching = {
            (start, end)
            for start, end in directions
            if _rail_station_key(start) != _rail_station_key(end)
            and _rail_query_matches_scope(start, from_name)
            and _rail_query_matches_scope(end, to_name)
        }
        return matching.pop() if len(matching) == 1 else None

    fact_scope = direction_scope(fact.from_name, fact.to_name)
    evidence_scope = None
    if fact.source.evidence_id:
        for message in messages:
            if message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls") or []:
                if call.get("id") != fact.source.evidence_id:
                    continue
                function = call.get("function") or {}
                if function.get("name") != "rail__get-tickets":
                    return fact_scope
                args = function.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        return fact_scope
                if not isinstance(args, dict):
                    return fact_scope
                evidence_scope = direction_scope(
                    args.get("fromStation"), args.get("toStation")
                )
                break
            else:
                continue
            break

    if fact_scope:
        # A tool call ID is a source pointer, not permission to change the
        # direction stated by the itinerary. A mismatch is repaired later only
        # by finding a unique candidate in this fact's actual direction.
        return fact_scope
    if evidence_scope:
        return evidence_scope
    return None


def _day_item_rail_evidence_id(
    item: DayItem,
    day_date: str | None,
    itinerary: Itinerary,
    messages: list[dict[str, Any]],
) -> str | None:
    """Bind a scheduled train item only to its exact selected dated rail leg."""
    if not day_date:
        return None
    claim = " ".join((item.title, item.tips or ""))
    codes = {
        value.upper()
        for value in re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE)
    }
    seats = [value for value in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座") if value in claim]
    fare_tokens = re.findall(
        r"(?:(?:[¥￥]\s*(\d+(?:\.\d+)?))|(?:(\d+(?:\.\d+)?)\s*(?:元|人民币)))\s*(/人|每人)?",
        claim,
    )
    fares = [
        (float(currency_value or yuan_value), bool(per_person))
        for currency_value, yuan_value, per_person in fare_tokens
    ]
    station_match = re.search(r"^(.+?)(出发|到达)$", item.title.strip())
    route_match = re.fullmatch(
        r"\s*(.+?)\s*(?:→|->|至|-)\s*(.+?)\s*(?:高铁|动车|火车|列车)?\s*",
        item.title.strip(),
    )
    time_match = re.fullmatch(r"\s*(\d{1,2}:\d{2})\s*[-—至]\s*(\d{1,2}:\d{2})\s*", item.time_slot)
    if not (
        len(codes) == 1
        and len(seats) == 1
        and fares
        and (station_match or route_match)
        and time_match
    ):
        return None
    stated_station, direction = station_match.groups() if station_match else (None, None)
    stated_route = route_match.groups() if route_match and not station_match else None
    if stated_route:
        stated_route = (
            stated_route[0],
            re.sub(
                r"\s*[（(]\s*[GDKTZCS]\d{1,5}(?:次)?\s*[）)]\s*$",
                "",
                stated_route[1],
                flags=re.IGNORECASE,
            ).strip(),
        )
    train_code = next(iter(codes))
    seat = seats[0]
    matching_ids: list[str] = []
    for leg_index, leg in enumerate(itinerary.transport):
        evidence_id = leg.source.evidence_id
        if not (
            leg.source.kind == "tool"
            and leg.source.tool == "rail__get-tickets"
            and evidence_id
            and (not item.source.evidence_id or item.source.evidence_id == evidence_id)
            and _transport_fact_date(f"transport[{leg_index}]", leg, itinerary, messages) == day_date
        ):
            continue
        leg_codes = {
            value.upper()
            for value in re.findall(
                r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", leg.summary or "", re.IGNORECASE
            )
        }
        route_matches = (
            _rail_station_key(stated_route[0]) == _rail_station_key(leg.from_name)
            and _rail_station_key(stated_route[1]) == _rail_station_key(leg.to_name)
            if stated_route
            else _rail_station_key(stated_station)
            == _rail_station_key(leg.from_name if direction == "出发" else leg.to_name)
        )
        if train_code not in leg_codes or not route_matches:
            continue
        source_results = [
            message
            for message in messages
            if message.get("role") == "tool" and message.get("tool_call_id") == evidence_id
        ]
        if len(source_results) != 1:
            continue
        try:
            envelope = json.loads(source_results[0].get("content") or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(envelope, dict) or not envelope.get("ok") or envelope.get("tool") != "rail__get-tickets":
            continue
        data = _rail_result_rows(envelope)
        if not isinstance(data, list):
            continue
        for candidate in data:
            if not isinstance(candidate, dict) or str(candidate.get("start_train_code") or "").upper() != train_code:
                continue
            if candidate.get("start_date") != day_date:
                continue
            if _rail_station_key(candidate.get("from_station")) != _rail_station_key(leg.from_name):
                continue
            if _rail_station_key(candidate.get("to_station")) != _rail_station_key(leg.to_name):
                continue
            prices = candidate.get("prices")
            matching_prices = [
                row for row in prices
                if isinstance(row, dict) and row.get("seat_name") == seat
            ] if isinstance(prices, list) else []
            if len(matching_prices) != 1:
                continue
            price = matching_prices[0].get("price")
            expected_time = (str(candidate.get("start_time") or ""), str(candidate.get("arrive_time") or ""))
            duration_match = re.fullmatch(r"(\d+):(\d{2})", str(candidate.get("lishi") or ""))
            expected_duration = int(duration_match.group(1)) * 60 + int(duration_match.group(2)) if duration_match else None
            travelers = itinerary.request_summary.travelers
            fare_claims_match = all(
                abs(value - float(price)) <= 0.01
                if per_person
                else abs(value - float(price)) <= 0.01
                or bool(travelers)
                and abs(value - float(price) * travelers) <= 0.01
                for value, per_person in fares
            ) if isinstance(price, (int, float)) and not isinstance(price, bool) else False
            if (
                not isinstance(price, bool)
                and isinstance(price, (int, float))
                and math.isfinite(float(price))
                and fare_claims_match
                and (time_match.group(1), time_match.group(2)) == expected_time
                and item.duration_min == expected_duration
            ):
                matching_ids.append(evidence_id)
    return matching_ids[0] if len(matching_ids) == 1 else None


def _transport_fact_date(
    path: str, fact: Any, itinerary: Itinerary, messages: list[dict[str, Any]]
) -> str | None:
    parent = re.match(r"transport\[(\d+)\]", path)
    if parent:
        route = itinerary.transport[int(parent.group(1))]
        if route.day_index is not None and 0 <= route.day_index < len(itinerary.days):
            return itinerary.days[route.day_index].date
        evidence_id = fact.source.evidence_id or route.source.evidence_id
        if evidence_id:
            for message in messages:
                if message.get("role") != "assistant":
                    continue
                for call in message.get("tool_calls") or []:
                    if call.get("id") != evidence_id:
                        continue
                    function = call.get("function") or {}
                    if function.get("name") != "rail__get-tickets":
                        continue
                    args = function.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            return None
                    if isinstance(args, dict) and isinstance(args.get("date"), str):
                        return args["date"]
    request = itinerary.request_summary
    if not request.start_date or not request.end_date:
        return None
    origin = re.sub(r"[\W_]+", "", request.origin or "").removesuffix("市")
    destination = re.sub(r"[\W_]+", "", request.destination or "").removesuffix("市")
    start = re.sub(r"[\W_]+", "", fact.from_name).removesuffix("站")
    end = re.sub(r"[\W_]+", "", fact.to_name).removesuffix("站")
    if origin and destination and start.startswith(origin) and end.startswith(destination):
        return request.start_date
    if origin and destination and start.startswith(destination) and end.startswith(origin):
        return request.end_date
    return None


def _parse_requested_rail_seat(texts: list[str] | tuple[str, ...]) -> str | None:
    clause_split = re.compile(r"(?:而不是|而是|[，,。；;\n！？!?]|但是|不过|改为)")
    seat_or_ctrl = re.compile(
        r"(?P<pre>(?:不需要|不想要|无需|不要|不用了?|不想|别|排除|取消|避免|拒绝|不)\s*(?:选|买|坐|订|安排|考虑|要|需)?\s*)|"
        r"(?P<conj>\s*(?:和|与|及|或|、)\s*)|"
        r"(?P<seat>商务座|特等座|一等座|二等座|软卧|硬卧|硬座|无座)"
        r"(?P<post>\s*(?:不要了?|不用了?|取消|不考虑|排除|算了|太贵))?"
    )
    chosen: str | None = None
    for text in texts:
        for clause in clause_split.split(str(text or "")):
            negated_span = False
            cursor = 0
            for match in seat_or_ctrl.finditer(clause):
                between = clause[cursor : match.start()]
                if between.strip():
                    negated_span = False
                cursor = match.end()
                if match.group("pre"):
                    negated_span = True
                    continue
                if match.group("conj"):
                    continue
                seat = match.group("seat")
                if not seat:
                    continue
                if negated_span or match.group("post"):
                    if chosen == seat:
                        chosen = None
                else:
                    chosen = seat
                    negated_span = False
    return chosen


def _requested_rail_seat(messages: list[dict[str, Any]]) -> str | None:
    user_texts = [
        str(message.get("content") or "")
        for message in messages
        if is_user_request(message)
    ]
    return _parse_requested_rail_seat(user_texts)


def _rail_claimed_seat(fact: TransportItem | TransportStep) -> str | None:
    if isinstance(fact, TransportStep):
        text = " ".join((fact.route_name or "", fact.instruction, fact.mode))
    else:
        text = " ".join(
            [fact.summary, fact.mode]
            + [
                " ".join((step.route_name or "", step.instruction, step.mode))
                for step in [*fact.route_steps, *fact.alternatives]
            ]
        )
    seats = {
        seat
        for seat in ("商务座", "特等座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
        if seat in text
    }
    return next(iter(seats)) if len(seats) == 1 else None
