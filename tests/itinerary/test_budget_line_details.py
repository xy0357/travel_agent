"""Budget details stay attached to their line, with no invented price evidence."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.budget_provenance import _explain_budget_sources
from agent.itinerary.constraints import _check_budget_total
from agent.itinerary.disclosures import budget_overage_disclosed
from agent.itinerary.exports import format_itinerary_markdown
from agent.schemas import Itinerary


def budget(lines):
    return Itinerary.model_validate({"answer": "", "request_summary": {"destination": "杭州"},
        "budget_estimate": {"total_cny": sum(x.get("amount_cny") or 0 for x in lines), "breakdown": lines}})


def test_estimate_formula_basis_and_stable_line_identity_survive_reorder():
    item = budget([{"item": "餐饮", "amount_cny": 600, "unit_price_cny": 100,
                    "quantity": 6, "unit": "人餐", "basis": "模型按每人每餐100元预留，非餐厅报价"},
                   {"item": "备用金", "amount_cny": 100}])
    _explain_budget_sources(item, [])
    row = item.budget_estimate.breakdown[0]
    assert row.id and row.unit_price_cny == 100 and row.quantity == 6
    proof = next(a for a in item.advisories if a.get("line_id") == row.id)
    assert proof["calculation"] == "100元/人餐×6=600元"
    assert proof["basis"] == row.basis and proof["status"] == "planning_estimate"
    identifier = row.id
    item.budget_estimate.breakdown.reverse()
    _explain_budget_sources(item, [])
    assert item.budget_estimate.breakdown[1].id == identifier
    assert next(a for a in item.advisories if a.get("line_id") == identifier)["item"] == "餐饮"


def test_unpriced_line_survives_as_unknown_and_total_is_only_known_amounts():
    item = budget([{"item": "餐饮", "amount_cny": 100}, {"item": "儿童门票", "amount_cny": None}])
    issues = []
    _check_budget_total(item, issues, [])
    assert item.budget_estimate.total_cny == 100
    assert item.budget_estimate.breakdown[1].amount_cny is None
    assert item.budget_estimate.unpriced_count == 1
    text = format_itinerary_markdown({}, item.model_dump(mode="json"))
    assert "儿童门票" in text and "已知部分" in text and "待确认" in text


def test_inconsistent_estimate_formula_is_not_reported_as_complete_basis():
    item = budget([{"item": "餐饮", "amount_cny": 600, "unit_price_cny": 100,
                    "quantity": 2, "unit": "人餐", "basis": "模型估算"}])
    before = deepcopy(item.budget_estimate.model_dump())
    _explain_budget_sources(item, [])
    proof = next(a for a in item.advisories if a.get("code") == "budget_line_provenance")
    assert proof["status"] == "unknown" and "不符" in proof["message"]
    assert item.budget_estimate.total_cny == before["total_cny"]


def test_user_cost_is_traceable_but_not_a_verified_supplier_quote():
    item = budget([{"item": "餐饮", "amount_cny": 600}])
    _explain_budget_sources(item, [{"role": "user", "content": "餐饮600元，按我提供的金额保留"}])
    proof = next(a for a in item.advisories if a.get("code") == "budget_line_provenance")
    assert proof["status"] == "user_provided"
    assert proof["sources"][0]["kind"] == "user"
    assert "未核验" in proof["message"]
    item.request_summary.budget_cny = 500
    _explain_budget_sources(item, [{"role": "user", "content": "餐饮600元，按我提供的金额保留"}])
    assert budget_overage_disclosed(item.model_dump(mode="json"))
    _explain_budget_sources(item, [{"role": "tool", "content": "餐饮600元，按我提供的金额保留"}])
    assert next(a for a in item.advisories if a.get("code") == "budget_line_provenance")["status"] != "user_provided"


def test_hotel_quote_binds_only_to_the_selected_room_and_occupancy():
    item = budget([{"item": "湖畔酒店双床房住宿", "amount_cny": 600,
                    "product_id": "12:双床房:无早:不可退"}])
    item.request_summary.start_date = "2026-11-20"
    item.request_summary.end_date = "2026-11-21"
    item.request_summary.travelers = 4
    item.request_summary.room_count = 2
    quote = {"category": "hotel", "status": "exact", "amount": 300, "unit": "room_night",
             "quantity": 2, "travel_date": "2026-11-20", "return_date": "2026-11-21",
             "fetched_at": "2026-11-12T00:00:00Z", "provider_id": "rollinggo",
             "product_id": "12:双床房:无早:不可退", "evidence_id": "hotel-12"}
    from agent.schemas import TravelQuote
    item.travel_quotes = [TravelQuote.model_validate(quote)]
    arguments = {"hotelId": 12, "dateParam": {"checkInDate": quote["travel_date"], "checkOutDate": quote["return_date"]},
                 "occupancyParam": {"roomCount": 2, "adultCount": 2, "childCount": 0}}
    result = {"ok": True, "tool": "rollinggo__getHotelDetail", "data": {"success": True, "hotelId": 12,
              "checkIn": quote["travel_date"], "checkOut": quote["return_date"], "roomRatePlans": [
                  {"roomName": "双床房", "mealTypeStr": "无早", "cancelPolicy": "不可退", "currency": "CNY", "averagePrice": 300}]}}
    messages = [{"role": "assistant", "tool_calls": [{"id": "hotel-12", "function": {
        "name": "rollinggo__getHotelDetail", "arguments": json.dumps(arguments)}}]},
        {"role": "tool", "tool_call_id": "hotel-12", "content": json.dumps(result)}]
    _explain_budget_sources(item, messages)
    assert next(a for a in item.advisories if a.get("code") == "budget_line_provenance")["status"] == "verified"
    arguments["occupancyParam"]["adultCount"] = 1
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(arguments)
    _explain_budget_sources(item, messages)
    assert next(a for a in item.advisories if a.get("code") == "budget_line_provenance")["status"] != "verified"


def test_unknown_local_fare_cannot_be_used_as_a_route_optimization_budget():
    from agent.maps.enrichment import _select_daily_route_choices

    item = budget([{"item": "市内交通", "amount_cny": None}])
    item.request_summary.budget_cny = 1000
    item.request_summary.travelers = 2
    assert _select_daily_route_choices(item, [{"role": "user", "content": "每天步行不超过5公里"}], [(0, None, None, None)], {}) == {}


def test_verified_rail_amount_and_unit_fields_are_corrected_together():
    from tests.itinerary.test_budget_disclosure import _budget_case, _rail_evidence

    item = _budget_case()
    messages = _rail_evidence(item)
    line = item.budget_estimate.breakdown[0]
    line.unit_price_cny, line.quantity, line.unit = 40, 2, "次"
    line.basis = "旧车次G9999估价"
    _check_budget_total(item, [], messages)
    assert line.unit_price_cny * line.quantity == line.amount_cny == 480
    assert "G9999" not in line.basis
    assert "G100" in line.basis and "G101" in line.basis


def test_final_validator_rejects_contradictory_unit_math(sample_itinerary):
    from agent.itinerary.validation import check_itinerary

    sample_itinerary["budget_estimate"] = {"total_cny": 84, "breakdown": [
        {"item": "餐饮", "amount_cny": 84, "unit_price_cny": 40, "quantity": 2, "unit": "餐", "basis": "规划假设"}]}
    checked = check_itinerary(sample_itinerary, require_answer_structure=False)
    assert any(error.get("code") == "budget_formula_mismatch" for error in checked["field_errors"])


def test_verified_fares_can_correct_a_bad_rail_formula_before_rejecting_submission():
    from agent.itinerary.rail_preparation import _reconcile_roundtrip_rail_budget
    from tests.itinerary.test_budget_disclosure import _budget_case, _rail_evidence

    item = _budget_case()
    messages = _rail_evidence(item)
    line = item.budget_estimate.breakdown[0]
    line.amount_cny, line.unit_price_cny, line.quantity, line.unit = 160, 40, 2, "次"
    line.basis = "旧车次G9999估价"
    assert _reconcile_roundtrip_rail_budget(item, messages)
    assert line.amount_cny == line.unit_price_cny * line.quantity == 480
    assert "G9999" not in line.basis


@pytest.mark.asyncio
async def test_first_draft_binds_known_date_and_recalculates_estimate_without_pricing_unknowns(sample_itinerary):
    from agent.itinerary.validation import active_itinerary_repair
    from agent.planning.requests import active_request_query
    from agent.tools_local.control import submit_answer

    sample_itinerary["request_summary"].update(start_date="2026-11-21", end_date="2026-11-21")
    sample_itinerary["days"][0]["date"] = "第1天"
    sample_itinerary["budget_estimate"] = {"total_cny": 860, "breakdown": [
        {"item": "住宿", "unit_price_cny": 400, "quantity": 1, "unit": "晚",
         "basis": "商圈价格估算", "amount_cny": 800},
        {"item": "已支付餐饮", "amount_cny": 60},
        {"item": "门票", "amount_cny": None},
    ]}
    query_token = active_request_query.set("2026-11-21到杭州玩1天")
    repair_token = active_itinerary_repair.set(False)
    try:
        result = await submit_answer(**sample_itinerary)
    finally:
        active_itinerary_repair.reset(repair_token)
        active_request_query.reset(query_token)

    assert result["accepted"], result.get("field_errors")
    itinerary = result["itinerary"]
    assert itinerary["days"][0]["date"] == "2026-11-21"
    assert itinerary["budget_estimate"]["total_cny"] == 460
    assert [line["amount_cny"] for line in itinerary["budget_estimate"]["breakdown"]] == [400, 60, None]
