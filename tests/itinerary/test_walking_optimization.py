"""Whole-day route choice retains evidence identities and unknown segments."""

import json

import pytest

from agent.itinerary.walking_optimization import RouteChoices, select_daily_routes


def route(walk, minutes, fare):
    return {"walking_distance_m": walk, "duration_s": minutes * 60, "fare_cny": fare}


def test_daily_choice_combines_real_alternatives_with_a_fare_cap():
    groups = [
        RouteChoices("route-a", 0, "transit", [route(500, 20, 6), route(1000, 20, 4)]),
        RouteChoices("route-b", 0, "transit", [route(500, 20, 6), route(1200, 20, 4)]),
    ]
    assert select_daily_routes(groups, limit_m=4000, known_by_day={0: 1000}, max_fare_per_person=10) == {
        "route-a": 1, "route-b": 0,
    }


def test_day_limits_are_separate_and_route_windows_are_respected():
    groups = [
        RouteChoices("a", 0, "transit", [route(400, 60, 2), route(900, 10, 2)], max_duration_s=1200),
        RouteChoices("b", 1, "transit", [route(1000, 10, 2)]),
    ]
    assert select_daily_routes(groups, limit_m=2000, known_by_day={0: 1000, 1: 1000}) == {"a": 1, "b": 0}
    assert select_daily_routes(groups, limit_m=1900, known_by_day={0: 1000, 1: 1000}) is None


def test_unknown_walking_and_unknown_price_are_never_treated_as_zero():
    groups = [RouteChoices("a", 0, "transit", [route(None, 10, 1), route(500, 10, None)])]
    assert select_daily_routes(groups, limit_m=1000, known_by_day={}, max_fare_per_person=5) is None
    assert select_daily_routes(groups, limit_m=1000, known_by_day={}) == {"a": 1}


def test_duplicate_evidence_ids_cannot_identify_two_route_executions():
    groups = [RouteChoices("same", day, "transit", [route(100, 10, 1)]) for day in (0, 1)]
    assert select_daily_routes(groups, limit_m=4000, known_by_day={}) is None


def test_map_completion_uses_daily_budget_and_actual_candidate_ids(sample_itinerary):
    from agent.maps.enrichment import _select_daily_route_choices
    from agent.schemas import Itinerary, MapPlace, TransportCoverage

    sample_itinerary["request_summary"].update(destination="杭州", travelers=3, budget_cny=5000)
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = []
    sample_itinerary["budget_estimate"] = {"total_cny": 30, "breakdown": [{"item": "市内交通", "amount_cny": 30}]}
    itinerary = Itinerary.model_validate(sample_itinerary)
    places = [MapPlace(id=name, name=name, geo={"lng": 120.1 + index / 100, "lat": 30.2},
                       source={"kind": "inference"}) for index, name in enumerate(("甲", "乙", "丙"))]
    requirements = [TransportCoverage(id=str(i), day_index=0, date="2026-10-01", from_name=places[i].name,
                                      to_name=places[i + 1].name) for i in range(2)]
    pairs = [(0, places[i], places[i + 1], requirements[i]) for i in range(2)]
    messages = [{"role": "user", "content": "每天步行不超过4公里"}]
    batches = {0: [
        {"tool_call_id": "route-a", "content": json.dumps({"ok": True, "tool": "data__amap_route", "data": {
            "mode": "transit", "routes": [route(500, 20, 6), route(1000, 20, 4)],
        }})},
        {"tool_call_id": "route-b", "content": json.dumps({"ok": True, "tool": "data__amap_route", "data": {
            "mode": "transit", "routes": [route(500, 20, 6), route(1200, 20, 4)],
        }})},
    ]}

    assert _select_daily_route_choices(itinerary, messages, pairs, batches) == {"route-a": 1, "route-b": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize("reuse_existing", [False, True])
async def test_map_completion_applies_daily_combination_without_fabricating_routes(sample_itinerary, reuse_existing):
    from agent.maps.enrichment import complete_map_evidence

    sample_itinerary["request_summary"].update(origin=None, destination="杭州", travelers=3, budget_cny=5000)
    sample_itinerary["transport"] = []
    sample_itinerary["budget_estimate"] = {"total_cny": 30, "breakdown": [{"item": "市内交通", "amount_cny": 30}]}
    sample_itinerary["days"][0]["items"] = [
        {"title": "西湖", "kind": "attraction", "time_slot": "09:00-09:30", "source": {"kind": "inference"}},
        {"title": "孤山", "kind": "attraction", "time_slot": "10:00-10:30", "source": {"kind": "inference"}},
        {"title": "雷峰塔", "kind": "attraction", "time_slot": "11:00-11:30", "source": {"kind": "inference"}},
    ]
    messages = [{"role": "user", "content": "杭州三人游" if reuse_existing else "杭州每天步行不超过4公里"}]
    points = {"西湖": "120.10,30.20", "孤山": "120.13,30.20", "雷峰塔": "120.16,30.20"}
    route_calls = []

    async def execute(calls):
        result = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_geocode":
                address = args["address"]
                data = [{"name": address, "formatted_address": "杭州市西湖区" + address,
                         "location": points[address], "level": "兴趣点"}] if address in points else []
            else:
                route_calls.append(args)
                first_edge = args["origin"].startswith("120.1,")
                alternatives = [route(500, 20, 6), route(1000 if first_edge else 1200, 20, 4)]
                for candidate in alternatives:
                    candidate["distance_m"] = 3000
                data = {"mode": "transit", "routes": alternatives}
            result.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({
                "ok": True, "tool": name, "data": data,
            }, ensure_ascii=False)})
        return result

    result = await complete_map_evidence(sample_itinerary, messages, execute)
    if reuse_existing:
        original = [leg for leg in result["transport"] if leg["source"]["tool"] == "data__amap_route"]
        assert [leg["fare_cny"] for leg in original] == [6, 6]
        assert len(route_calls) == 2
        messages.append({"role": "user", "content": "每天步行不超过4公里"})
        result = await complete_map_evidence(result, messages, execute)
        assert len(route_calls) == 2
    selected = [leg for leg in result["transport"] if leg["source"]["tool"] == "data__amap_route"]

    assert {(leg["from_name"], leg["to_name"], leg["fare_cny"]) for leg in selected} == {
        ("西湖", "孤山", 4), ("孤山", "雷峰塔", 6),
    }
