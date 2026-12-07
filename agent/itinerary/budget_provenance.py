"""Explain existing budget amounts without inventing prices or changing totals."""

import hashlib
import json
import math
import re
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal, localcontext
from itertools import pairwise
from typing import Any

from pydantic import ValidationError

from agent.integrations.hotels import flyai_hotel_price_fetched_at
from agent.itinerary.money import formula_matches
from agent.planning.messages import is_user_request
from agent.schemas import Itinerary, TransportItem, TravelQuote

_OWN_CODES = {"budget_line_provenance", "budget_provenance_incomplete", "budget_exceeded"}
_CATEGORIES = {
    "rail": r"高铁|铁路|火车|动车|车票|二等座|一等座",
    "hotel": r"住宿|酒店|宾馆|旅馆|民宿|房费",
    "flight": r"机票|航班|飞机",
    "attraction": r"门票|景区票",
    "ground": r"市内交通|公交|地铁|出租|打车|接驳|当地交通",
}
_GENERIC_QUOTE_LINES = {
    "hotel": r"(?:住宿|酒店|宾馆|旅馆|民宿|房费)(?:住宿|预算|费用|估算|参考|房费)*",
    "flight": r"(?:往返|单程|双程|来回|国内|国际)?(?:机票|航班|飞机)(?:票|预算|费用|估算|参考)*",
    "attraction": r"(?:门票|景区票|景区门票)(?:预算|费用|估算|参考)*",
}


def calculate_planning_subtotals(itinerary: Itinerary, messages: list[dict[str, Any]]) -> bool:
    """Calculate estimates with a stated basis; keep fares, booked and unknown costs."""
    from agent.itinerary.locks import _protected_budget_lines

    estimate = itinerary.budget_estimate
    if estimate is None:
        return False
    protected = {index for index, _ in _protected_budget_lines(itinerary.model_dump())}
    fare_patterns = [_CATEGORIES[key] for key in ("rail", "flight")]
    quoted_categories = {quote.category for quote in itinerary.travel_quotes if quote.amount is not None}
    price_patterns = fare_patterns + [pattern for key, pattern in _CATEGORIES.items() if key in quoted_categories]
    changed = []
    for index, line in enumerate(estimate.breakdown):
        label = f"{line.item} {line.basis or ''}"
        if (
            line.amount_cny is None or not math.isfinite(line.amount_cny) or line.amount_cny < 0
            or line.unit_price_cny is None or line.quantity is None
            or not (line.unit or "").strip() or not (line.basis or "").strip()
            or line.product_id or index in protected
            or any(re.search(pattern, label) for pattern in price_patterns)
            or _user_cost_source(line.item, line.amount_cny, messages)
            or formula_matches(line.unit_price_cny, line.quantity, line.amount_cny)
        ):
            continue
        subtotal = Decimal(str(line.unit_price_cny)) * Decimal(str(line.quantity))
        if not math.isfinite(float(subtotal)):
            continue
        with localcontext() as context:
            context.prec = max(context.prec, subtotal.adjusted() + 4)
            line.amount_cny = float(subtotal.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        changed.append(line.item)
    if not changed:
        return False
    estimate.total_cny = round(sum(line.amount_cny or 0 for line in estimate.breakdown), 2)
    note = "已按分项所列单价与数量重算规划估算：" + "、".join(changed) + "。实际报价待确认。"
    if note not in itinerary.unconfirmed:
        itinerary.unconfirmed.append(note)
    return True


def invalidate_inactive_route_costs(
    itinerary: Itinerary, discarded: list[TransportItem], messages: list[dict[str, Any]],
) -> None:
    """Expire only cost lines explicitly tied to a route removed from the plan."""
    from agent.itinerary.locks import has_explicit_lock

    estimate = itinerary.budget_estimate
    if not estimate or not discarded:
        return
    active_pairs = {(leg.from_name, leg.to_name) for leg in itinerary.transport}
    inactive_labels = {
        f"{leg.from_name}→{leg.to_name}" for leg in discarded
        if (leg.from_name, leg.to_name) not in active_pairs
    }
    inactive_ids = {leg.leg_id for leg in discarded if leg.leg_id}
    changed = False
    for line in estimate.breakdown:
        if (
            not re.search(_CATEGORIES["ground"], line.item)
            or any(re.search(pattern, line.item) for category, pattern in _CATEGORIES.items() if category != "ground")
            or not (line.applies_to in inactive_labels or line.applies_to in inactive_ids)
            or has_explicit_lock(f"{line.item} {line.basis or ''}")
            or line.product_id
            or (line.amount_cny is not None and _user_cost_source(line.item, line.amount_cny, messages))
        ):
            continue
        line.amount_cny = line.unit_price_cny = line.quantity = None
        line.basis = "原接驳已移出当前安排，现行接驳费用待确认"
        changed = True
    if changed:
        estimate.total_cny = round(sum(line.amount_cny or 0 for line in estimate.breakdown), 2)


def _demote_conflicting_planning_formulas(
    itinerary: Itinerary, messages: list[dict[str, Any]]
) -> list[str]:
    """Keep an uncertain subtotal, but never present contradictory arithmetic as a quote."""
    estimate = itinerary.budget_estimate
    if estimate is None:
        return []
    verified_rail = _rail_line_sources(itinerary, messages)
    changed: list[str] = []
    for index, line in enumerate(estimate.breakdown):
        if (
            line.amount_cny is None
            or line.unit_price_cny is None
            or line.quantity is None
            or formula_matches(line.unit_price_cny, line.quantity, line.amount_cny)
            or index in verified_rail
        ):
            continue
        line.unit_price_cny = None
        line.basis = (
            f"{line.basis.rstrip('；。')}；原单价×数量与小计不一致，"
            "暂保留小计，单价和数量待重新核算"
            if line.basis
            else "原单价×数量与小计不一致，暂保留小计，单价和数量待重新核算"
        )
        changed.append(line.item)
    if changed:
        note = "预算分项算式不一致：" + "、".join(changed) + "；保留原小计，单价待重新核算。"
        if note not in itinerary.unconfirmed:
            itinerary.unconfirmed.append(note)
    return changed


def _rail_line_sources(itinerary: Itinerary, messages: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    from agent.itinerary.evidence import _verified_rail_candidate_for_transport
    from agent.itinerary.rail_preparation import (
        _effective_roundtrip_for_rail_budget,
        _is_rail_budget_line,
        _rail_scope_for_fact,
        _reconcile_roundtrip_rail_budget,
        _transport_fact_date,
        planned_rail_waypoints,
    )

    estimate = itinerary.budget_estimate
    request = itinerary.request_summary
    party_text = " ".join([*request.preferences, *(str(m.get("content", "")) for m in messages if is_user_request(m))])
    children = bool(re.search(r"儿童|孩子|小孩|宝宝|婴儿|\bchild(?:ren)?\b", party_text, re.IGNORECASE))
    # Reuse the existing exact date/route/seat/party check on a copy; disclosure never edits prices.
    checked = itinerary.model_copy(deep=True)
    if not estimate or not _reconcile_roundtrip_rail_budget(checked, messages):
        return {}
    outbound = set(pairwise([
        request.origin,
        *planned_rail_waypoints(messages, origin=request.origin, destination=request.destination),
        request.destination,
    ]))
    returning = (request.destination, request.origin)
    roundtrip = _effective_roundtrip_for_rail_budget(itinerary, messages)
    facts = []
    for index, leg in enumerate(itinerary.transport):
        selected = _verified_rail_candidate_for_transport(
            leg, messages, _transport_fact_date(f"transport[{index}]", leg, itinerary, messages)
        )
        scope = _rail_scope_for_fact(itinerary, leg, messages)
        if selected and (scope in outbound or roundtrip and scope == returning):
            evidence_id, candidate, seat, price = selected
            detail = (f"{candidate['start_date']} {candidate['from_station']}→{candidate['to_station']} "
                      f"{candidate['start_train_code']} {seat} {price:g}元/人")
            source = leg.source.model_dump(mode="json")
            source.update(evidence_id=evidence_id, note=detail)
            facts.append((scope, price, source))
    result = {}
    for index, line in enumerate(estimate.breakdown):
        if (line.amount_cny is None or not _is_rail_budget_line(line.item)
                or any(re.search(pattern, line.item) for category, pattern in _CATEGORIES.items()
                       if category != "rail")
                or re.search(r"餐饮|其他|备用金|机动金|预留", line.item)
                or not math.isclose(line.amount_cny, checked.budget_estimate.breakdown[index].amount_cny,
                                    abs_tol=0.01, rel_tol=0)):
            continue
        if re.search(r"返程|回程", line.item) and not re.search(r"往返|双程|来回", line.item):
            scopes = {returning}
        elif "去程" in line.item:
            scopes = outbound
        else:
            scopes = outbound | ({returning} if roundtrip else set())
        selected_facts = [fact for fact in facts if fact[0] in scopes]
        total = round(sum(fact[1] for fact in selected_facts) * (request.travelers or 0), 2)
        if not selected_facts or not math.isclose(total, line.amount_cny, abs_tol=0.01, rel_tol=0):
            continue
        prices = "+".join(f"{fact[1]:g}" for fact in selected_facts)
        result[index] = {
            "status": "planning_estimate" if children else "verified", "sources": [fact[2] for fact in selected_facts],
            "calculation": f"({prices})元/{'成人' if children else '人'}×{request.travelers}人={total:g}元"
                           + ("（全员暂按成人价，儿童票价及优惠资格未核验）" if children else ""),
            "unit_price_cny": round(sum(fact[1] for fact in selected_facts), 2),
            "quantity": request.travelers, "unit": "人",
            "basis": "；".join(fact[2]["note"] for fact in selected_facts)
                     + ("；全员暂按成人价，儿童票价未核验" if children else "；查询时报价，预订前复核"),
        }
    return result


def _clean_city_key(value: Any) -> str:
    return str(value or "").split("/")[-1].strip().removesuffix("市")


def _flight_line_sources(itinerary: Itinerary, messages: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Bind flight budget lines to verified FlyAI flight legs and tool evidence."""
    estimate = itinerary.budget_estimate
    request = itinerary.request_summary
    travelers = request.travelers
    if estimate is None or type(travelers) is not int or travelers < 1:
        return {}
    party_text = " ".join([*request.preferences, *(str(m.get("content", "")) for m in messages if is_user_request(m))])
    children = bool(re.search(r"儿童|孩子|小孩|宝宝|婴儿|\bchild(?:ren)?\b", party_text, re.IGNORECASE))

    flight_evidence: dict[str, dict[str, Any]] = {}
    for message in messages:
        if message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            continue
        try:
            envelope = json.loads(message.get("content") or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(envelope, dict) or envelope.get("ok") is not True or envelope.get("tool") != "data__flyai_flights":
            continue
        raw_data = envelope.get("data")
        if isinstance(raw_data, str):
            try:
                raw_data = json.loads(raw_data)
            except ValueError:
                continue
        if not isinstance(raw_data, dict):
            continue
        rows = raw_data.get("flights")
        if not isinstance(rows, list) or not rows:
            continue
        meta = envelope.get("meta") if isinstance(envelope.get("meta"), dict) else {}
        flight_evidence[call_id] = {
            "data": raw_data,
            "flights": [row for row in rows if isinstance(row, dict)],
            "fetched_at": meta.get("fetched_at") if isinstance(meta.get("fetched_at"), str) else None,
        }
    if not flight_evidence:
        return {}

    orig_key = _clean_city_key(request.origin)
    dest_key = _clean_city_key(request.destination)
    facts_by_dir: dict[str, list[dict[str, Any]]] = {"outbound": [], "returning": []}
    for leg in itinerary.transport:
        if (
            leg.status != "verified"
            or not re.search(r"flight|plane|air|飞机|航班|航空", leg.mode or "", re.IGNORECASE)
            or leg.source.kind != "tool"
            or leg.source.tool != "data__flyai_flights"
            or not leg.source.evidence_id
            or leg.fare_cny is None
            or not math.isfinite(leg.fare_cny)
            or leg.fare_cny < 0
        ):
            continue
        ev = flight_evidence.get(leg.source.evidence_id)
        if not ev:
            continue
        price_matches = [
            row
            for row in ev["flights"]
            if isinstance(row.get("price_cny"), (int, float))
            and not isinstance(row.get("price_cny"), bool)
            and math.isfinite(float(row["price_cny"]))
            and abs(float(row["price_cny"]) - leg.fare_cny) <= 0.01
        ]
        if not price_matches:
            continue
        leg_text = " ".join(
            [leg.summary or "", *(step.instruction or "" for step in leg.route_steps)]
        ).upper()
        matched_row = next(
            (
                row
                for row in price_matches
                if str(row.get("flight_no") or "").strip()
                and str(row["flight_no"]).strip().upper() in leg_text
            ),
            price_matches[0],
        )
        data = ev["data"]
        data_orig = _clean_city_key(data.get("origin"))
        data_dest = _clean_city_key(data.get("destination"))
        dep_date = str(data.get("dep_date") or "").strip()
        direction: str | None = None
        if orig_key and dest_key and orig_key != dest_key:
            data_dir: str | None = None
            leg_dir: str | None = None
            if data_orig and data_dest:
                if orig_key in data_orig and dest_key in data_dest:
                    data_dir = "outbound"
                elif dest_key in data_orig and orig_key in data_dest:
                    data_dir = "returning"
            if leg.from_name and leg.to_name:
                if orig_key in leg.from_name and dest_key in leg.to_name:
                    leg_dir = "outbound"
                elif dest_key in leg.from_name and orig_key in leg.to_name:
                    leg_dir = "returning"
            if data_dir and leg_dir and data_dir != leg_dir:
                continue
            direction = leg_dir or data_dir
        if direction is None and dep_date and request.start_date and request.end_date and request.start_date != request.end_date:
            if dep_date == request.start_date:
                direction = "outbound"
            elif dep_date == request.end_date:
                direction = "returning"
        if direction is None:
            if leg.day_index == 0:
                direction = "outbound"
            elif leg.day_index is not None and len(itinerary.days) >= 2 and leg.day_index == len(itinerary.days) - 1:
                direction = "returning"
        if direction is None:
            continue
        if direction == "outbound" and dep_date and request.start_date and dep_date != request.start_date:
            continue
        if direction == "returning" and dep_date and request.end_date and dep_date != request.end_date:
            continue

        airline = str(matched_row.get("airline") or "").strip()
        flight_no = str(matched_row.get("flight_no") or "").strip()
        dep_time = str(matched_row.get("dep_time") or "").strip()
        arr_time = str(matched_row.get("arr_time") or "").strip()
        time_part = f" {dep_time}-{arr_time}" if dep_time and arr_time else ""
        flight_label = " ".join(part for part in (airline, flight_no) if part) or "航班"
        route_part = f"{leg.from_name}→{leg.to_name}" if leg.from_name and leg.to_name else ""
        date_part = f"{dep_date} " if dep_date else ""
        detail = re.sub(
            r"\s+",
            " ",
            f"飞猪 FlyAI {date_part}{route_part} {flight_label}{time_part} {leg.fare_cny:g}元/人".strip(),
        )
        source = leg.source.model_dump(mode="json")
        source.update(
            kind="tool",
            tool="data__flyai_flights",
            evidence_id=leg.source.evidence_id,
            retrieved_at=source.get("retrieved_at") or ev.get("fetched_at"),
            note=detail,
        )
        if isinstance(matched_row.get("url"), str) and matched_row["url"].strip():
            source["source_url"] = matched_row["url"].strip()
        facts_by_dir[direction].append(
            {
                "fare": float(leg.fare_cny),
                "source": source,
                "flight_no": flight_no.upper(),
                "summary": leg.summary or "",
            }
        )

    verified_dirs = {
        direction: entries[0]
        for direction, entries in facts_by_dir.items()
        if len(entries) == 1
    }
    if not verified_dirs:
        return {}

    candidate_lines = [
        (index, line)
        for index, line in enumerate(estimate.breakdown)
        if line.amount_cny is not None
        and re.search(_CATEGORIES["flight"], line.item)
        and not any(
            re.search(pattern, line.item)
            for category, pattern in _CATEGORIES.items()
            if category != "flight"
        )
        and not re.search(r"餐饮|其他|备用金|机动金|预留", line.item)
    ]
    result: dict[int, dict[str, Any]] = {}
    for index, line in candidate_lines:
        if re.search(r"往返|双程|来回", line.item):
            if "outbound" not in verified_dirs or "returning" not in verified_dirs:
                continue
            selected = [verified_dirs["outbound"], verified_dirs["returning"]]
        elif "去程" in line.item:
            if "outbound" not in verified_dirs:
                continue
            selected = [verified_dirs["outbound"]]
        elif re.search(r"返程|回程", line.item):
            if "returning" not in verified_dirs:
                continue
            selected = [verified_dirs["returning"]]
        elif len(candidate_lines) == 1:
            selected = [
                verified_dirs[direction]
                for direction in ("outbound", "returning")
                if direction in verified_dirs
            ]
        else:
            continue
        claimed_codes = {
            code.upper()
            for code in re.findall(r"(?<![A-Z0-9])(?:[A-Z]{2}|[A-Z]\d|\d[A-Z])\d{3,4}(?!\d)", line.item)
        }
        if claimed_codes:
            known_text = " ".join(f"{fact['flight_no']} {fact['summary']}" for fact in selected).upper()
            if not all(code in known_text for code in claimed_codes):
                continue
        unit_dec = sum((Decimal(str(fact["fare"])) for fact in selected), Decimal(0))
        unit_price = float(unit_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        total = float((unit_dec * Decimal(str(travelers))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        if not math.isclose(total, line.amount_cny, abs_tol=0.01, rel_tol=0):
            continue
        prices = "+".join(f"{fact['fare']:g}" for fact in selected)
        price_expr = f"({prices})" if len(selected) > 1 else prices
        result[index] = {
            "status": "planning_estimate" if children else "verified",
            "sources": [fact["source"] for fact in selected],
            "calculation": (
                f"{price_expr}元/{'成人' if children else '人'}×{travelers}人={total:g}元"
                + ("（全员暂按成人价，儿童票价及优惠资格未核验）" if children else "")
            ),
            "unit_price_cny": unit_price,
            "quantity": travelers,
            "unit": "人",
            "basis": (
                "；".join(fact["source"]["note"] for fact in selected)
                + ("；全员暂按成人价，儿童票价未核验" if children else "；飞猪 FlyAI 实时参考报价，含税总价以预订页为准")
            ),
        }
    return result


def _flyai_hotel_line_sources(itinerary: Itinerary, messages: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Bind lodging budget lines to verified FlyAI hotel search tool evidence."""
    estimate = itinerary.budget_estimate
    request = itinerary.request_summary
    if estimate is None or not request.start_date or not request.end_date:
        return {}
    try:
        nights = (date.fromisoformat(request.end_date) - date.fromisoformat(request.start_date)).days
    except ValueError:
        return {}
    if nights <= 0:
        return {}
    req_dest = _clean_city_key(request.destination)
    records_by_key: dict[str, dict[str, Any]] = {}
    for message in messages:
        if message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            continue
        try:
            envelope = json.loads(message.get("content") or "{}")
        except (TypeError, ValueError):
            continue
        if not isinstance(envelope, dict) or envelope.get("ok") is not True or envelope.get("tool") != "data__flyai_hotels":
            continue
        raw_data = envelope.get("data")
        if isinstance(raw_data, str):
            try:
                raw_data = json.loads(raw_data)
            except ValueError:
                continue
        if not isinstance(raw_data, dict):
            continue
        data_dest = _clean_city_key(raw_data.get("destination"))
        if req_dest and data_dest and req_dest != data_dest and req_dest not in data_dest and data_dest not in req_dest:
            continue
        meta = envelope.get("meta") if isinstance(envelope.get("meta"), dict) else {}
        hotels = raw_data.get("hotels")
        for row in hotels if isinstance(hotels, list) else []:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or "").strip()
            raw_price = row.get("price_cny")
            if (
                not name
                or isinstance(raw_price, bool)
                or not isinstance(raw_price, (int, float))
                or not math.isfinite(float(raw_price))
                or float(raw_price) <= 0
            ):
                continue
            fetched_at = flyai_hotel_price_fetched_at(
                row, meta, check_in=request.start_date, check_out=request.end_date,
            )
            if fetched_at is None:
                continue
            hotel_id = str(row.get("id") or "").strip()
            dedup_key = f"id:{hotel_id}" if hotel_id else f"name:{name}"
            records_by_key[dedup_key] = {
                "id": hotel_id,
                "name": name,
                "price_cny": float(raw_price),
                "url": str(row.get("url") or "").strip() or None,
                "call_id": call_id,
                "fetched_at": fetched_at,
                "check_in": row["check_in_date"],
                "check_out": row["check_out_date"],
            }
    if not records_by_key:
        return {}
    hotel_rows = list(records_by_key.values())
    result: dict[int, dict[str, Any]] = {}
    for index, line in enumerate(estimate.breakdown):
        if (
            line.amount_cny is None
            or line.unit_price_cny is None
            or line.quantity is None
            or line.unit not in {"间夜", "晚", "间·晚", None}
            or not re.search(_CATEGORIES["hotel"], line.item)
            or any(
                re.search(pattern, line.item)
                for category, pattern in _CATEGORIES.items()
                if category != "hotel"
            )
            or re.search(r"餐饮|其他|备用金|机动金|预留", line.item)
            or not formula_matches(line.unit_price_cny, line.quantity, line.amount_cny)
        ):
            continue
        qty_int = round(line.quantity)
        if abs(line.quantity - qty_int) > 1e-6 or qty_int < nights:
            continue
        if request.room_count is not None:
            if qty_int != nights * request.room_count:
                continue
        elif qty_int % nights != 0:
            continue
        basis_text = line.basis or ""
        matched = [
            row
            for row in hotel_rows
            if abs(row["price_cny"] - line.unit_price_cny) <= 0.01
            and (
                (bool(row["id"]) and line.product_id == f"flyai:{row['id']}")
                if line.product_id
                else (row["name"] in basis_text)
            )
        ]
        if len(matched) != 1:
            continue
        row = matched[0]
        date_span = f"（{row['check_in']}至{row['check_out']}）" if row["check_in"] and row["check_out"] else ""
        result[index] = {
            "status": "verified",
            "sources": [
                {
                    "kind": "tool",
                    "tool": "data__flyai_hotels",
                    "evidence_id": row["call_id"],
                    "retrieved_at": row["fetched_at"],
                    "source_url": row["url"],
                    "note": (
                        f"飞猪 FlyAI {row['name']} ¥{row['price_cny']:g}/间夜"
                        f"{date_span}；税费与实时房态以预订页为准"
                    ),
                }
            ],
            "calculation": f"{line.unit_price_cny:g}元/{line.unit or '间夜'}×{line.quantity:g}={line.amount_cny:g}元",
        }
    return result


def _matching_quote(
    itinerary: Itinerary, quote: TravelQuote, messages: list[dict[str, Any]],
) -> dict[str, Any] | None:
    request = itinerary.request_summary
    if (quote.status != "exact" or quote.currency != "CNY" or quote.stale
            or quote.quantity is None or not request.start_date
            or quote.travel_date != request.start_date):
        return None
    if quote.valid_until:
        try:
            valid_until = datetime.fromisoformat(quote.valid_until)
        except (TypeError, ValueError):
            return None
        if valid_until.tzinfo is None or valid_until.utcoffset() is None:
            valid_until = valid_until.replace(tzinfo=UTC)
        if valid_until <= datetime.now(UTC):
            return None
    if quote.category == "hotel":
        if not request.end_date or not request.room_count or quote.return_date != request.end_date:
            return None
        try:
            nights = (date.fromisoformat(request.end_date) - date.fromisoformat(request.start_date)).days
        except ValueError:
            return None
        if quote.unit != "room_night" or quote.quantity != nights * request.room_count or nights <= 0:
            return None
    elif not (
        (quote.unit in {"person", "ticket"} and quote.quantity == request.travelers)
        or (quote.category == "flight" and quote.unit == "trip" and quote.quantity == 1)
    ):
        return None
    if quote.provider_id == "rollinggo" and quote.product_id and quote.evidence_id:
        return _matching_hotel_detail(itinerary, quote, messages)
    tool_name = {"hotel": "data__hotel_quotes", "flight": "data__flight_quotes",
                 "attraction": "data__attraction_quotes"}.get(quote.category)
    if not tool_name:
        return None
    calls = {}
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") != tool_name:
                continue
            arguments = function.get("arguments") or {}
            try:
                arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
            except (TypeError, ValueError):
                continue
            if isinstance(arguments, dict):
                calls[call.get("id")] = arguments
    matches = []
    for message in messages:
        call_id = message.get("tool_call_id")
        arguments = calls.get(call_id)
        if (message.get("role") != "tool" or not arguments
                or quote.evidence_id and call_id != quote.evidence_id
                or arguments.get("travel_date") != quote.travel_date
                or arguments.get("return_date") != quote.return_date
                or arguments.get("destination") != request.destination
                or arguments.get("travelers") != request.travelers
                or quote.category == "flight" and arguments.get("origin") != request.origin):
            continue
        try:
            envelope = json.loads(message.get("content", ""))
        except (TypeError, ValueError):
            continue
        if not isinstance(envelope, dict) or not envelope.get("ok") or envelope.get("tool") != tool_name:
            continue
        data = envelope.get("data")
        records = data.get("quotes") if isinstance(data, dict) else data
        if not isinstance(records, list):
            continue
        for record in records:
            try:
                original = TravelQuote.model_validate(record)
            except (ValidationError, TypeError):
                continue
            if original.model_dump() == quote.model_dump():
                matches.append({
                    "kind": "tool", "tool": tool_name, "evidence_id": call_id,
                    "retrieved_at": quote.fetched_at, "note":
                    f"{quote.provider_id} {quote.travel_date}—{quote.return_date or quote.travel_date}"
                    + (f"；{quote.note}" if quote.note else "")
                    + (f"；{quote.source_url}" if quote.source_url else ""),
                    "source_url": quote.source_url,
                })
    return matches[0] if len(matches) == 1 else None


def _matching_hotel_detail(itinerary: Itinerary, quote: TravelQuote, messages: list[dict]) -> dict | None:
    if quote.category != "hotel":
        return None
    request = itinerary.request_summary
    calls = {c.get("id"): c.get("function") or {} for m in messages for c in m.get("tool_calls") or []}
    function = calls.get(quote.evidence_id) or {}
    if function.get("name") != "rollinggo__getHotelDetail":
        return None
    try:
        args = function.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
        dates, occupancy = args.get("dateParam") or {}, args.get("occupancyParam") or {}
        if (dates.get("checkInDate") != quote.travel_date or dates.get("checkOutDate") != quote.return_date
                or occupancy.get("roomCount") != request.room_count or occupancy.get("childCount") != 0
                or occupancy.get("adultCount", 0) * request.room_count != request.travelers):
            return None
        for message in messages:
            if message.get("role") != "tool" or message.get("tool_call_id") != quote.evidence_id:
                continue
            envelope = json.loads(message.get("content") or "{}")
            data = envelope.get("data")
            data = json.loads(data) if isinstance(data, str) else data
            if (not envelope.get("ok") or not isinstance(data, dict) or data.get("success") is not True
                    or data.get("hotelId") != args.get("hotelId") or data.get("checkIn") != quote.travel_date
                    or data.get("checkOut") != quote.return_date):
                continue
            for plan in data.get("roomRatePlans") or []:
                product = f"{data['hotelId']}:{plan.get('roomName', '')}:{plan.get('mealTypeStr', '')}:{plan.get('cancelPolicy', '')}"
                if (product == quote.product_id and plan.get("currency") == "CNY" and not plan.get("isOnRequest")
                        and float(plan.get("averagePrice")) == quote.amount):
                    return {"kind": "tool", "tool": function["name"], "evidence_id": quote.evidence_id,
                        "retrieved_at": quote.fetched_at, "source_url": quote.source_url,
                        "note": f"RollingGo 酒店{data['hotelId']}，{plan.get('roomName', '')}；"
                                f"{quote.travel_date}至{quote.return_date}；{plan.get('mealTypeStr') or '早餐待确认'}；"
                                f"{plan.get('cancelPolicy') or '退改待确认'}；税费待确认"}
    except (TypeError, ValueError, KeyError, AttributeError):
        return None
    return None


def _explain_budget_sources(itinerary: Itinerary, messages: list[dict[str, Any]]) -> None:
    """Rebuild system-owned line explanations and disclose any overrun."""
    itinerary.advisories = [a for a in itinerary.advisories if a.get("code") not in _OWN_CODES]
    itinerary.unconfirmed = [n for n in itinerary.unconfirmed if not n.startswith("费用来源未完整说明：")]
    estimate = itinerary.budget_estimate
    if estimate is None:
        return
    estimate.unpriced_count = sum(line.amount_cny is None for line in estimate.breakdown)
    used_ids: set[str] = set()
    for line in estimate.breakdown:
        if not line.id or line.id in used_ids:
            seed = json.dumps([line.item, line.product_id, line.applies_to], ensure_ascii=False)
            suffix = 0
            while True:
                identifier = "budget-" + hashlib.sha256(f"{seed}:{suffix}".encode()).hexdigest()[:16]
                if identifier not in used_ids:
                    line.id = identifier
                    break
                suffix += 1
        used_ids.add(line.id)
    rail = _rail_line_sources(itinerary, messages)
    for index, proof in rail.items():
        line = estimate.breakdown[index]
        for field in ("unit_price_cny", "quantity", "unit", "basis"):
            setattr(line, field, proof[field])
    flight = _flight_line_sources(itinerary, messages)
    for index, proof in flight.items():
        if index in rail:
            continue
        line = estimate.breakdown[index]
        line_conflict = (
            line.unit_price_cny is not None
            and line.quantity is not None
            and line.amount_cny is not None
            and not formula_matches(line.unit_price_cny, line.quantity, line.amount_cny)
        )
        if not line_conflict:
            for field in ("unit_price_cny", "quantity", "unit", "basis"):
                setattr(line, field, proof[field])
    flyai_hotel = _flyai_hotel_line_sources(itinerary, messages)
    categories = [
        [category for category, pattern in _CATEGORIES.items() if re.search(pattern, line.item)]
        for line in estimate.breakdown
    ]
    unknown = []
    for index, line in enumerate(estimate.breakdown):
        evidence = rail.get(index) or flight.get(index)
        if evidence is None and len(categories[index]) == 1:
            category = categories[index][0]
            label = re.sub(r"[（(](?:\d+\s*(?:晚|夜|间|房|人|张)|估算|参考|预算|费用|\s)+[）)]", "", line.item)
            label = re.sub(r"\d+\s*晚$", "", label).strip()
            # Named products require matching supplier identity, never just an equal price.
            generic_line = bool(re.fullmatch(_GENERIC_QUOTE_LINES.get(category, r"(?!)"), label))
            if (sum(category in row for row in categories) == 1 and generic_line
                    or line.product_id and sum(row.product_id == line.product_id for row in estimate.breakdown) == 1):
                candidates = []
                for quote in itinerary.travel_quotes:
                    if (line.amount_cny is None or quote.category != category or quote.amount is None or quote.quantity is None
                            or line.product_id and quote.product_id != line.product_id
                            or not formula_matches(quote.amount, quote.quantity, line.amount_cny)):
                        continue
                    source = _matching_quote(itinerary, quote, messages)
                    if source:
                        candidates.append({"status": "verified", "sources": [source], "calculation":
                            f"{quote.amount:g}元/{quote.unit}×{quote.quantity:g}={line.amount_cny:g}元"})
                evidence = candidates[0] if len(candidates) == 1 else None
        if evidence is None:
            evidence = flyai_hotel.get(index)
        formula_valid = (line.unit_price_cny is not None and line.quantity is not None
                         and line.amount_cny is not None and bool(line.unit) and bool(line.basis)
                         and formula_matches(line.unit_price_cny, line.quantity, line.amount_cny))
        formula_conflict = (line.unit_price_cny is not None and line.quantity is not None
                            and line.amount_cny is not None and not formula_matches(
                                line.unit_price_cny, line.quantity, line.amount_cny))
        if evidence and not formula_conflict:
            detail = "；".join(s["note"] for s in evidence["sources"])
            label = "已核验" if evidence["status"] == "verified" else "按成人报价规划估算"
            explanation = f"{label}：{evidence['calculation']}；{detail}；预订前复核"
        elif line.amount_cny is None or formula_conflict:
            evidence = {"status": "unknown", "sources": [], "calculation": None}
            explanation = "金额待确认，尚未取得可核验报价" if line.amount_cny is None else "单价×数量与小计不符，计算依据待修正"
            if formula_conflict or not str(line.basis or "").strip():
                unknown.append(line.item)
        elif formula_valid:
            calculation = f"{line.unit_price_cny:g}元/{line.unit}×{line.quantity:g}={line.amount_cny:g}元"
            evidence = {"status": "planning_estimate", "sources": [], "calculation": calculation}
            explanation = f"规划估算：{calculation}；依据：{line.basis}；非实际报价"
        elif user_source := _user_cost_source(line.item, line.amount_cny, messages):
            evidence = {"status": "user_provided", "sources": [user_source], "calculation": None}
            explanation = "用户提供的金额；单价与数量待补充，未核验商家报价"
        elif re.search(r"其他|杂费|未分", line.item) and not re.search(r"备用金|机动金|预留", line.item):
            evidence = {"status": "unknown", "sources": [], "calculation": None}
            explanation = "项目用途、单价、数量及来源未说明，不能认定为报价或已核验支出"
            unknown.append(f"{line.item} {line.amount_cny:g}元")
        else:
            evidence = {"status": "planning_estimate", "sources": [], "calculation": None}
            explanation = ("规划预留，非实际消费或报价" if re.search(r"备用金|机动金|预留", line.item)
                           else "规划估算；未提供可匹配的单价、数量与报价依据，实际价格待确认")
            if not line.basis:
                unknown.append(line.item)
        itinerary.advisories.append({
            "code": "budget_line_provenance", "line_index": index, "line_id": line.id, "item": line.item,
            "amount_cny": line.amount_cny, **evidence,
            "unit_price_cny": line.unit_price_cny, "quantity": line.quantity, "unit": line.unit,
            "basis": line.basis, "applies_to": line.applies_to, "product_id": line.product_id,
            "message": f"费用来源：{line.item} {f'{line.amount_cny:g}元' if line.amount_cny is not None else '金额待确认'}；{explanation}。",
        })
    if not estimate.breakdown:
        unknown.append(f"合计 {estimate.total_cny:g}元（缺少分项）")
    if unknown:
        note = "费用来源未完整说明：" + "、".join(unknown) + "；保持原金额，需补充用途和计算依据。"
        itinerary.unconfirmed.append(note)
        itinerary.advisories.append({"code": "budget_provenance_incomplete", "message": note})
    limit = itinerary.request_summary.budget_cny
    if limit is not None and estimate.total_cny > limit:
        excess = round(estimate.total_cny - limit, 2)
        itinerary.advisories.append({
            "code": "budget_exceeded", "actual": estimate.total_cny, "expected": limit,
            "recommended_max": limit, "excess": excess, "unit": "元", "measurement": "estimate",
            "message": f"预算估算{estimate.total_cny:g}元，预算上限{limit:g}元，超出{excess:g}元；"
                       "保留全部分项，费用来源与估算状态见逐项说明。",
        })


def _user_cost_source(item: str, amount: float, messages: list[dict]) -> dict | None:
    pattern = re.compile(re.escape(item) + r"\s*(?:预算|费用|金额)?\s*(?:为|是|按|[:：])?\s*[¥￥]?\s*(\d+(?:\.\d+)?)\s*元")
    for message in reversed(messages):
        if not is_user_request(message) or not isinstance(message.get("content"), str):
            continue
        for match in pattern.finditer(message["content"]):
            if math.isclose(float(match[1]), amount, abs_tol=0.01, rel_tol=0):
                return {"kind": "user", "note": f"用户输入：{match[0]}（未核验商家报价）"}
    return None
