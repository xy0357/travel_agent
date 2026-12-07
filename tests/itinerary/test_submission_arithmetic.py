from copy import deepcopy

import pytest

from agent.integrations.registry import build_test_registry
from agent.itinerary.rendering import coerce_types


def test_fractional_minutes_round_up_without_changing_fares_or_counts():
    raw = {"transport": [{"duration_min": 10.25, "fare_cny": 3.75,
                          "route_steps": [{"duration_min": "5.5", "walk_min": 1.1}]}],
           "request_summary": {"travelers": 2.5}}
    result = coerce_types(raw)
    assert result["transport"][0]["duration_min"] == 11
    assert result["transport"][0]["route_steps"][0] == {"duration_min": 6, "walk_min": 2}
    assert result["transport"][0]["fare_cny"] == 3.75
    assert result["request_summary"]["travelers"] == 2.5
    assert raw["transport"][0]["duration_min"] == 10.25


@pytest.mark.asyncio
async def test_submission_recomputes_total_without_changing_budget_lines(sample_itinerary):
    import json

    raw = deepcopy(sample_itinerary)
    raw["budget_estimate"] = {"total_cny": 400, "breakdown": [
        {"item": "餐饮估算", "amount_cny": 100},
        {"item": "交通估算", "amount_cny": 211},
    ]}
    result = json.loads(await build_test_registry().execute("local__submit_answer", raw))
    assert result["ok"] is True
    assert result["data"]["accepted"] is True, result["data"]
    budget = result["data"]["itinerary"]["budget_estimate"]
    assert budget["total_cny"] == 311
    assert [(line["item"], line["amount_cny"]) for line in budget["breakdown"]] == [
        ("餐饮估算", 100), ("交通估算", 211),
    ]
