"""Unproven route labels must not block deterministic route completion."""

import json
from copy import deepcopy

import pytest

from agent.maps.enrichment import complete_map_evidence


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [
    {"kind": "tool", "tool": "data__amap_route"},
    {"kind": "inference"},
])
async def test_incomplete_local_draft_is_replaced_by_actual_route_evidence(sample_itinerary, source):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(origin=None, destination="杭州")
    raw["days"] = [{"date": "2026-11-21", "items": [
        {"title": "西湖", "time_slot": "09:00-10:00", "duration_min": 60, "source": {"kind": "inference"}},
        {"title": "孤山", "time_slot": "11:00-12:00", "duration_min": 60, "source": {"kind": "inference"}},
    ]}]
    raw["transport"] = [{"mode": "walking", "from_name": "西湖", "to_name": "孤山",
        "summary": "未能读取路线分步，待补查", "departure_window": "10:00-11:00", "source": source}]
    before = deepcopy(raw)
    queried = []

    async def execute(calls):
        result = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_route":
                queried.append(args)
                data = {"mode": args["mode"], "routes": [{"duration_s": 900, "distance_m": 1500}]}
            else:
                place = "西湖" if "西湖" in args["address"] else "孤山"
                data = [{"name": place, "id": place, "level": "兴趣点", "type": "风景名胜;旅游景点",
                         "location": "120.15,30.25" if place == "西湖" else "120.16,30.25"}]
            result.append({"role": "tool", "tool_call_id": call["id"],
                           "content": json.dumps({"ok": True, "tool": name, "data": data}, ensure_ascii=False)})
        return result

    completed = await complete_map_evidence(raw, [], execute)
    assert queried
    legs = [leg for leg in completed["transport"] if leg["from_name"] == "西湖" and leg["to_name"] == "孤山"]
    assert len(legs) == 1
    assert legs[0]["source"]["evidence_id"]
    assert legs[0]["route_steps"] and legs[0]["alternatives"]
    assert raw == before


@pytest.mark.asyncio
async def test_map_completion_preserves_existing_cost_or_timing_claims(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(origin=None, destination="杭州")
    raw["days"] = [{"date": "2026-11-21", "items": [
        {"title": "西湖", "time_slot": "09:00-10:00", "duration_min": 60, "source": {"kind": "inference"}},
        {"title": "孤山", "time_slot": "11:00-12:00", "duration_min": 60, "source": {"kind": "inference"}},
    ]}]
    raw["transport"] = [{"mode": "walking", "from_name": "西湖", "to_name": "孤山", "duration_min": 50,
        "fare_cny": 80, "summary": "用户提供的费用和原时间仍需核对。", "source": {"kind": "inference"}}]

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_route":
                data = {"mode": "walking", "routes": [{"duration_s": 900, "distance_m": 1500}]}
            else:
                place = "西湖" if "西湖" in args["address"] else "孤山"
                data = [{"name": place, "id": place, "level": "兴趣点", "type": "风景名胜;旅游景点",
                         "location": "120.15,30.25" if place == "西湖" else "120.16,30.25"}]
            results.append({"role": "tool", "tool_call_id": call["id"],
                "content": json.dumps({"ok": True, "tool": name, "data": data}, ensure_ascii=False)})
        return results

    completed = await complete_map_evidence(raw, [], execute)
    assert any(leg["duration_min"] == 50 and leg["fare_cny"] == 80 for leg in completed["transport"])
