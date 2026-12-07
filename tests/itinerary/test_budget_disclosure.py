"""Budget explanations preserve amounts and require matching price evidence."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.constraints import _check_budget_total
from agent.itinerary.exports import format_itinerary_markdown
from agent.itinerary.rendering import render_itinerary_answer
from agent.schemas import BudgetLine, Itinerary, TransportItem, TravelQuote


def _budget_case():
    return Itinerary.model_validate({
        "answer": "", "request_summary": {
            "origin": "上海", "destination": "苏州", "travelers": 2,
            "start_date": "2026-11-20", "end_date": "2026-11-21", "budget_cny": 5000,
        },
        "budget_estimate": {"total_cny": 5066, "breakdown": [
            {"item": "往返火车票", "amount_cny": 480},
            {"item": "住宿", "amount_cny": 600},
            {"item": "餐饮", "amount_cny": 900},
            {"item": "门票及市内交通", "amount_cny": 300},
            {"item": "其他", "amount_cny": 2786},
        ]},
    })


def _line(itinerary, item):
    return next(a for a in itinerary.advisories
                if a.get("code") == "budget_line_provenance" and a.get("item") == item)


def _rail_evidence(itinerary):
    messages = []
    for call_id, origin, destination, travel_date, code, price in [
        ("fare-out", "上海虹桥", "苏州", "2026-11-20", "G100", 100),
        ("fare-back", "苏州", "上海虹桥", "2026-11-21", "G101", 140),
    ]:
        itinerary.transport.append(TransportItem.model_validate({
            "mode": "train", "from_name": origin, "to_name": destination,
            "departure_window": "09:00-09:30", "duration_min": 30,
            "fare_cny": price,
            "summary": f"{code}次，二等座{price}元/人，09:00-09:30。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": call_id},
        }))
        messages.extend([
            {"role": "assistant", "tool_calls": [{"id": call_id, "function": {
                "name": "rail__get-tickets", "arguments": json.dumps({
                    "date": travel_date, "fromStation": origin, "toStation": destination,
                }, ensure_ascii=False),
            }}]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": [{
                    "start_date": travel_date, "start_train_code": code,
                    "from_station": origin, "to_station": destination,
                    "start_time": "09:00", "arrive_time": "09:30", "lishi": "00:30",
                    "prices": [{"seat_name": "二等座", "price": price, "num": "有"}],
                }],
            }, ensure_ascii=False)},
        ])
    return [{"role": "user", "content": "2人上海到苏州往返，2026-11-20至2026-11-21，二等座。"}, *messages]


def _hotel_evidence(itinerary):
    quote = {
        "category": "hotel", "status": "exact", "currency": "CNY", "amount": 300,
        "unit": "room_night", "quantity": 2, "travel_date": "2026-11-20",
        "return_date": "2026-11-21", "fetched_at": "2026-11-11T10:00:00+08:00",
        "valid_until": "2099-01-01T00:00:00+08:00", "provider_id": "offline-hotel",
        "evidence_id": "hotel-price", "note": "两间房一晚",
    }
    itinerary.request_summary.room_count = 2
    itinerary.travel_quotes = [TravelQuote.model_validate(quote)]
    return [
        {"role": "assistant", "tool_calls": [{"id": "hotel-price", "function": {
            "name": "data__hotel_quotes", "arguments": json.dumps({
                "destination": "苏州", "travel_date": "2026-11-20", "return_date": "2026-11-21",
                "travelers": 2,
            }, ensure_ascii=False),
        }}]},
        {"role": "tool", "tool_call_id": "hotel-price", "content": json.dumps({
            "ok": True, "tool": "data__hotel_quotes", "data": {"quotes": [quote]},
        }, ensure_ascii=False)},
    ]


def test_overage_discloses_every_line_without_inventing_unknown_other_cost():
    itinerary = _budget_case()
    _check_budget_total(itinerary, [])

    assert itinerary.budget_estimate.total_cny == 5066
    assert _line(itinerary, "餐饮")["status"] == "planning_estimate"
    assert _line(itinerary, "往返火车票")["status"] == "planning_estimate"
    other = _line(itinerary, "其他")
    assert other["status"] == "unknown"
    assert "2786" in other["message"] and "未说明" in other["message"]
    assert not other.get("sources") and not other.get("calculation")
    overage = next(a for a in itinerary.advisories if a.get("code") == "budget_exceeded")
    assert (overage["actual"], overage["recommended_max"], overage["excess"]) == (5066, 5000, 66)
    assert any("费用来源未完整说明" in n for n in itinerary.unconfirmed)


def test_verified_rail_budget_keeps_selected_dates_seats_party_math_and_evidence():
    itinerary = _budget_case()
    messages = _rail_evidence(itinerary)
    _check_budget_total(itinerary, [], messages)

    line = _line(itinerary, "往返火车票")
    assert line["status"] == "verified"
    assert "100" in line["calculation"] and "140" in line["calculation"]
    assert "×2人" in line["calculation"] and "480" in line["calculation"]
    assert {s["evidence_id"] for s in line["sources"]} == {"fare-out", "fare-back"}
    for value in ("2026-11-20", "2026-11-21", "G100", "G101", "二等座"):
        assert value in line["message"]


def test_children_do_not_inherit_verified_adult_party_total():
    itinerary = _budget_case()
    messages = _rail_evidence(itinerary)
    messages[0]["content"] += "其中1名成人和1名儿童，儿童6岁。"
    _check_budget_total(itinerary, [], messages)
    line = _line(itinerary, "往返火车票")
    assert line["status"] == "planning_estimate"
    assert "成人" in line["calculation"] and "儿童" in line["message"] and "未核验" in line["message"]


@pytest.mark.parametrize("mismatch", ["amount", "date", "seat", "missing_result"])
def test_rail_evidence_never_upgrades_a_mismatching_budget_line(mismatch):
    itinerary = _budget_case()
    messages = _rail_evidence(itinerary)
    if mismatch == "amount":
        itinerary.budget_estimate.breakdown[0].amount_cny = 470
    elif mismatch == "date":
        itinerary.request_summary.end_date = "2026-11-22"
    elif mismatch == "seat":
        itinerary.transport[0].summary = "G100次，一等座100元/人，09:00-09:30。"
    else:
        messages = [m for m in messages if m.get("tool_call_id") != "fare-back"]
    _check_budget_total(itinerary, [], messages)
    assert _line(itinerary, "往返火车票")["status"] == "planning_estimate"


def test_hotel_quote_requires_matching_tool_result_dates_quantity_and_total():
    itinerary = _budget_case()
    messages = _hotel_evidence(itinerary)
    _check_budget_total(itinerary, [], messages)
    line = _line(itinerary, "住宿")
    assert line["status"] == "verified"
    assert "300" in line["calculation"] and "×2" in line["calculation"]
    assert line["sources"][0]["evidence_id"] == "hotel-price"


@pytest.mark.parametrize("mismatch", ["unbound", "date", "destination", "quantity", "stale", "amount"])
def test_unmatched_hotel_quote_stays_an_estimate(mismatch):
    itinerary = _budget_case()
    messages = _hotel_evidence(itinerary)
    if mismatch == "unbound":
        messages = []
    elif mismatch == "date":
        itinerary.request_summary.end_date = "2026-11-22"
    elif mismatch == "destination":
        itinerary.request_summary.destination = "杭州"
    elif mismatch == "quantity":
        itinerary.request_summary.room_count = 1
    elif mismatch == "stale":
        itinerary.travel_quotes[0].stale = True
    else:
        itinerary.budget_estimate.breakdown[1].amount_cny = 599
    _check_budget_total(itinerary, [], messages)
    assert _line(itinerary, "住宿")["status"] == "planning_estimate"


def test_rendered_answer_and_markdown_keep_overage_unknown_cost_and_price_math():
    itinerary = _budget_case()
    messages = _rail_evidence(itinerary)
    _check_budget_total(itinerary, [], messages)
    payload = itinerary.model_dump(mode="json")
    answer = render_itinerary_answer(payload)
    for value in ("5066", "5000", "66", "2786", "未说明", "480", "100", "140"):
        assert value in answer
    markdown = format_itinerary_markdown({}, payload)
    for value in ("fare-out", "fare-back", "二等座", "规划估算", "2786", "未说明", "66"):
        assert value in markdown


def test_budget_refresh_replaces_only_owned_disclosures():
    itinerary = _budget_case()
    itinerary.advisories = [{"code": "user_note", "message": "保留此说明"}]
    _check_budget_total(itinerary, [])
    itinerary.budget_estimate.breakdown[-1].amount_cny = 2000
    _check_budget_total(itinerary, [])
    assert sum(a.get("code") == "budget_line_provenance" for a in itinerary.advisories) == 5
    assert not any(a.get("code") == "budget_exceeded" for a in itinerary.advisories)
    assert {"code": "user_note", "message": "保留此说明"} in itinerary.advisories
    assert _line(itinerary, "其他")["amount_cny"] == 2000


def test_mixed_rail_and_hotel_line_is_not_bound_to_equal_rail_subtotal():
    itinerary = _budget_case()
    messages = _rail_evidence(itinerary)
    itinerary.budget_estimate.breakdown.append(BudgetLine(item="铁路及酒店", amount_cny=480))
    _check_budget_total(itinerary, [], messages)
    assert _line(itinerary, "往返火车票")["status"] == "verified"
    assert _line(itinerary, "铁路及酒店")["status"] == "planning_estimate"


def test_category_quote_does_not_claim_to_verify_a_named_hotel():
    itinerary = _budget_case()
    messages = _hotel_evidence(itinerary)
    itinerary.budget_estimate.breakdown[1].item = "苏州未核验酒店"
    _check_budget_total(itinerary, [], messages)
    assert _line(itinerary, "苏州未核验酒店")["status"] == "planning_estimate"


def test_equal_quote_amount_cannot_hide_a_forged_provider_in_tool_result():
    itinerary = _budget_case()
    messages = _hotel_evidence(itinerary)
    itinerary.travel_quotes[0].provider_id = "not-the-provider"
    _check_budget_total(itinerary, [], messages)
    assert _line(itinerary, "住宿")["status"] == "planning_estimate"


def test_compact_answer_preserves_cost_disclosure_when_walking_and_advisories_are_long():
    itinerary = _budget_case()
    messages = _rail_evidence(itinerary)
    _check_budget_total(itinerary, [], messages)
    itinerary.unconfirmed.extend([
        "步行上限已超出：2026-11-20已核验至少4.4公里，超过每日建议4公里至少0.4公里。",
        "步行上限待核验：" + "未确认景区内部与车站步行；" * 50,
    ])
    itinerary.advisories.append({"code": "route_hint", "message": "路线建议" * 80})
    answer = render_itinerary_answer(itinerary.model_dump(mode="json"))
    assert len(answer) <= 500
    for value in ("5000", "66", "2786", "未说明", "100", "140", "4.4", "0.4"):
        assert value in answer


def test_legacy_advisory_without_numeric_budget_fields_does_not_break_rendering():
    itinerary = _budget_case()
    itinerary.advisories = [{"code": "budget_exceeded", "message": "旧预算超支说明"}]
    assert "旧预算超支说明" in render_itinerary_answer(itinerary.model_dump(mode="json"))


def _product_quote_evidence(itinerary, category):
    product = "留园门票，仅限留园入场" if category == "attraction" else "MU9000航班机票"
    quote = {
        "category": category, "status": "exact", "currency": "CNY", "amount": 150,
        "unit": "person", "quantity": 2, "travel_date": "2026-11-20",
        "fetched_at": "2026-11-11T10:00:00+08:00", "provider_id": "offline-official",
        "evidence_id": "product-price", "note": product,
    }
    itinerary.travel_quotes = [TravelQuote.model_validate(quote)]
    tool_name = f"data__{category}_quotes"
    arguments = {"destination": "苏州", "travel_date": "2026-11-20", "travelers": 2}
    arguments.update({"attraction": "留园"} if category == "attraction" else {"origin": "上海"})
    return [
        {"role": "assistant", "tool_calls": [{"id": "product-price", "function": {
            "name": tool_name, "arguments": json.dumps(arguments, ensure_ascii=False),
        }}]},
        {"role": "tool", "tool_call_id": "product-price", "content": json.dumps({
            "ok": True, "tool": tool_name, "data": {"quotes": [quote]},
        }, ensure_ascii=False)},
    ]


@pytest.mark.parametrize(("category", "item"), [
    ("attraction", "拙政园门票"),
    ("attraction", "门票（拙政园）"),
    ("flight", "MU1234机票"),
    ("flight", "机票（MU1234）"),
])
def test_equal_category_quote_never_verifies_a_different_named_product(category, item):
    itinerary = _budget_case()
    messages = _product_quote_evidence(itinerary, category)
    itinerary.budget_estimate.breakdown[3].item = item
    _check_budget_total(itinerary, [], messages)
    assert _line(itinerary, item)["status"] == "planning_estimate"
    assert _line(itinerary, item)["sources"] == []


def test_generic_attraction_cost_keeps_the_exact_quote_product_visible():
    itinerary = _budget_case()
    messages = _product_quote_evidence(itinerary, "attraction")
    itinerary.budget_estimate.breakdown[3].item = "门票"
    _check_budget_total(itinerary, [], messages)
    disclosure = _line(itinerary, "门票")
    assert disclosure["status"] == "verified"
    assert "留园门票，仅限留园入场" in disclosure["message"]


def test_parenthesized_hotel_name_is_not_hidden_when_binding_a_generic_quote():
    itinerary = _budget_case()
    messages = _hotel_evidence(itinerary)
    itinerary.budget_estimate.breakdown[1].item = "住宿（未核验酒店）"
    _check_budget_total(itinerary, [], messages)
    assert _line(itinerary, "住宿（未核验酒店）")["status"] == "planning_estimate"


def test_long_walking_reasons_keep_each_days_known_limit_and_missing_count_in_answer():
    itinerary = _budget_case()
    messages = _rail_evidence(itinerary)
    _check_budget_total(itinerary, [], messages)
    payload = itinerary.model_dump(mode="json")
    payload["walking_coverage"] = [
        {"date": "2026-11-20", "known_distance_m": 4400, "limit_m": 4000,
         "status": "exceeded", "missing_segment_ids": [f"day1-{i}" for i in range(19)]},
        {"date": "2026-11-21", "known_distance_m": 2185, "limit_m": 4000,
         "status": "pending", "missing_segment_ids": [f"day2-{i}" for i in range(16)]},
    ]
    payload["unconfirmed"] += [
        "步行上限已超出：2026-11-20已核验至少4.4公里，超过每日建议4公里至少0.4公里。",
        "步行上限待核验：2026-11-20每日上限4公里，已知至少4.4公里；缺少：" + "未核验站内步行；" * 100,
        "步行上限待核验：2026-11-21每日上限4公里，已知至少2.185公里；缺少：" + "未核验景区步行；" * 100,
    ]
    before = deepcopy(payload)
    answer = render_itinerary_answer(payload)
    assert len(answer) <= 500
    for value in ("2026-11-20", "2026-11-21", "4.4", "2.185", "4公里", "19段待核验", "16段待核验", "0.4"):
        assert value in answer
    assert "未核验景区步行" not in answer and "未核验站内步行" not in answer
    assert payload == before


def test_human_budget_disclosure_uses_source_purpose_without_opaque_evidence_ids():
    itinerary = _budget_case()
    messages = _rail_evidence(itinerary)
    _check_budget_total(itinerary, [], messages)
    payload = itinerary.model_dump(mode="json")
    before = deepcopy(payload)
    disclosure = _line(itinerary, "往返火车票")
    assert {s["evidence_id"] for s in disclosure["sources"]} == {"fare-out", "fare-back"}
    for value in ("G100", "G101", "二等座", "2026-11-20", "2026-11-21"):
        assert value in disclosure["message"]
    answer = render_itinerary_answer(payload)
    assert "本轮铁路查询" in answer and "100+140" in answer
    for opaque in ("fare-out", "fare-back"):
        assert opaque not in answer and opaque not in disclosure["message"]
    markdown = format_itinerary_markdown({}, payload)
    budget_section = markdown.split("### 费用来源与计算依据", 1)[1].split("### 实时或区间报价", 1)[0]
    assert "G100" in budget_section and "二等座" in budget_section
    assert "fare-out" not in budget_section and "fare-back" not in budget_section
    assert payload == before


def test_matching_quote_handles_naive_and_invalid_valid_until():
    from agent.itinerary.budget_provenance import _matching_quote

    itinerary = _budget_case()
    itinerary.request_summary.room_count = 1
    itinerary.request_summary.travelers = 2
    product_id = "h1:大床房:含双早:可退"
    rg_messages = [
        {"role": "assistant", "tool_calls": [{"id": "rg-1", "function": {
            "name": "rollinggo__getHotelDetail",
            "arguments": json.dumps({
                "hotelId": "h1",
                "dateParam": {"checkInDate": "2026-11-20", "checkOutDate": "2026-11-21"},
                "occupancyParam": {"roomCount": 1, "adultCount": 2, "childCount": 0},
            }),
        }}]},
        {"role": "tool", "tool_call_id": "rg-1", "content": json.dumps({
            "ok": True,
            "tool": "rollinggo__getHotelDetail",
            "data": {
                "success": True,
                "hotelId": "h1",
                "checkIn": "2026-11-20",
                "checkOut": "2026-11-21",
                "roomRatePlans": [{
                    "roomName": "大床房",
                    "mealTypeStr": "含双早",
                    "cancelPolicy": "可退",
                    "currency": "CNY",
                    "isOnRequest": False,
                    "averagePrice": 600,
                }],
            },
        })},
    ]
    base_quote = TravelQuote.model_validate({
        "category": "hotel",
        "status": "exact",
        "currency": "CNY",
        "amount": 600,
        "unit": "room_night",
        "quantity": 1,
        "travel_date": "2026-11-20",
        "return_date": "2026-11-21",
        "fetched_at": "2026-11-11T10:00:00+08:00",
        "valid_until": "2099-01-01T00:00:00+08:00",
        "provider_id": "rollinggo",
        "product_id": product_id,
        "evidence_id": "rg-1",
    })

    # Naive future timestamp (no tzinfo) must be treated as UTC without raising TypeError.
    naive_future = base_quote.model_copy(update={"valid_until": "2099-01-01T00:00:00"})
    assert _matching_quote(itinerary, naive_future, rg_messages) is not None

    # Naive past timestamp must fail expiry cleanly.
    naive_past = base_quote.model_copy(update={"valid_until": "2000-01-01T00:00:00"})
    assert _matching_quote(itinerary, naive_past, rg_messages) is None

    # Malformed or non-string valid_until must fail closed cleanly without raising ValueError/TypeError.
    bad_str = base_quote.model_copy(update={"valid_until": "not-a-timestamp"})
    assert _matching_quote(itinerary, bad_str, rg_messages) is None
    bad_type = base_quote.model_copy(update={"valid_until": 12345})
    assert _matching_quote(itinerary, bad_type, rg_messages) is None
