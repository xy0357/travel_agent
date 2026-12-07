"""A model must receive the weather and prices it is required to preserve."""

from copy import deepcopy

import pytest

from agent.itinerary.locks import (
    preservation_errors,
    preservation_snapshot,
    restore_preserved_metadata,
)
from agent.runtime.recovery import regeneration_context
from agent.schemas import Itinerary
from agent.tools_local.control import _to_strict_schema


def test_regeneration_receives_exact_verified_weather_and_not_guessed_weather(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    weather = {"text": "小雨", "temp_min": 12, "temp_max": 18, "alerts": ["雨天备伞"],
               "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather-day"}}
    draft["days"][0]["weather"] = weather
    draft["days"].append({"date": "2026-10-02", "items": [], "weather": {
        "text": "未知", "source": {"kind": "inference"}}})
    original = deepcopy(draft)

    feedback = preservation_snapshot(draft)

    assert feedback.get("preserved_weather") == [{"path": "/days/0/weather", "date": draft["days"][0]["date"], "value": weather}]
    context = regeneration_context([{"role": "system", "content": "system"}, {"role": "user", "content": "行程"}], feedback)
    assert '"evidence_id": "weather-day"' in context[-1]["content"]
    after = deepcopy(draft)
    after["days"][0]["weather"]["temp_max"] = 30
    assert any(error["path"].endswith("/weather/temp_max") for error in preservation_errors(draft, after, allow_budget_rebuild=True))
    feedback["preserved_weather"][0]["value"]["alerts"].append("copy only")
    assert draft == original


@pytest.mark.parametrize("protection", ["booking", "provenance", "quote", "estimate"])
def test_regeneration_receives_prices_using_the_same_preservation_contract(sample_itinerary, protection):
    draft = deepcopy(sample_itinerary)
    line = {"id": "room", "item": "住宿估算", "amount_cny": 400, "quantity": 1, "unit": "间夜", "basis": "规划估算"}
    draft["budget_estimate"] = {"total_cny": 400, "breakdown": [line]}
    if protection == "booking":
        line["basis"] = "用户已支付，不可退"
    elif protection == "provenance":
        draft["advisories"] = [{"code": "budget_line_provenance", "line_id": "room", "status": "verified", "sources": []}]
    elif protection == "quote":
        line["product_id"] = "room-quote"
        draft["travel_quotes"] = [{"product_id": "room-quote", "status": "exact", "evidence_id": "room-proof"}]

    context = preservation_snapshot(draft)

    if protection == "estimate":
        assert "preserved_budget_lines" not in context
    else:
        assert context.get("preserved_budget_lines") == [{"path": "/budget_estimate/breakdown/0", "value": line}]
    changed = deepcopy(draft)
    changed["budget_estimate"]["breakdown"][0]["amount_cny"] = 500
    errors = preservation_errors(draft, changed, allow_budget_rebuild=True)
    assert bool([error for error in errors if error["path"].startswith("/budget_estimate/")]) is (protection != "estimate")


def test_system_place_ledger_is_not_an_output_field_the_model_must_generate():
    properties = _to_strict_schema(Itinerary)["properties"]
    assert "place_coverage" not in properties
    assert "days" in properties and "transport" in properties


@pytest.mark.parametrize("budget", ["invalid-budget", [400], 400])
def test_invalid_candidate_budget_remains_a_schema_repair_instead_of_crashing(budget):
    draft = {"budget_estimate": budget, "transport": [], "days": []}
    feedback = preservation_snapshot(draft)
    assert "preserved_budget_lines" not in feedback
    context = regeneration_context([{"role": "system", "content": "system"}, {"role": "user", "content": "行程"}], feedback)
    assert "【重新生成行程】" in context[-1]["content"]


@pytest.mark.parametrize("change", ["omitted_metadata", "date_annotation", "temperature", "text", "alerts", "evidence", "source", "date"])
def test_regeneration_restores_only_omitted_metadata_for_unchanged_weather(sample_itinerary, change):
    draft = deepcopy(sample_itinerary)
    original = {"text": "晴", "temp_min": 12, "temp_max": 18, "alerts": [], "place_id": "west-lake",
                "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "day-proof", "retrieved_at": "2026-11-15T09:00:00Z"}}
    draft["days"][0]["weather"] = original
    revised = deepcopy(draft)
    weather = revised["days"][0]["weather"]
    weather["source"].pop("evidence_id")
    weather["source"].pop("retrieved_at")
    weather.pop("place_id")
    if change == "temperature":
        weather["temp_max"] = 30
    elif change == "text":
        weather["text"] = "雨"
    elif change == "alerts":
        weather["alerts"] = ["伪造预警"]
    elif change == "evidence":
        weather["source"]["evidence_id"] = "other-proof"
    elif change == "source":
        weather["source"]["tool"] = "other__weather"
    elif change == "date":
        revised["days"][0]["date"] = "2026-10-02"
    elif change == "date_annotation":
        weather["text"] += f"（天气参考，{draft['days'][0]['date']}）"

    restore_preserved_metadata(draft, revised)
    errors = preservation_errors(draft, revised, allow_budget_rebuild=True)

    if change in {"omitted_metadata", "date_annotation"}:
        assert weather == original
        assert not errors
    else:
        assert weather["source"].get("evidence_id") != "day-proof"
        assert errors
    assert draft["days"][0]["weather"] == original


def test_calendar_preservation_follows_request_not_broken_day_array(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(start_date="2026-10-01", end_date="2026-10-02")
    draft["days"] = [
        {"date": f"2026-10-0{offset}", "items": []}
        for offset in range(1, 5)
    ]
    corrected = deepcopy(draft)
    corrected["days"] = corrected["days"][:2]

    assert not preservation_errors(draft, corrected, allow_budget_rebuild=True)

    corrected["days"][0]["date"] = "2026-10-03"
    errors = preservation_errors(draft, corrected, allow_budget_rebuild=True)
    assert any(error["path"] == "/days/0/date" and error["expected"] == "2026-10-01" for error in errors)
