"""Walking turn instructions describe one route, not repeated full route legs."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.evidence import _amap_evidence, _walking_route_instruction
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.quality import _transport_issues
from agent.maps.enrichment import complete_map_evidence
from agent.schemas import TransportItem, TransportStep
from scripts.evaluation.evaluate_travel_prompts import _transport_coverage_quality


def _walking_route():
    return {
        "duration_s": "1146", "distance_m": "1432",
        "steps": [
            {"instruction": "向西北步行126米左转", "duration_s": "101", "distance_m": "126"},
            {"instruction": "向南步行78米右转", "duration_s": "62", "distance_m": "78"},
            {"instruction": "向西步行35米", "duration_s": "28", "distance_m": "35"},
            {"instruction": "向西南步行59米直行", "duration_s": "47", "distance_m": "59"},
            {"instruction": "向南步行669米", "duration_s": "535", "distance_m": "669"},
            {"instruction": "向西南步行80米左转", "duration_s": "64", "distance_m": "80"},
            {"instruction": "向西南步行348米左转", "duration_s": "278", "distance_m": "348"},
            {"instruction": "向东南步行37米到达目的地", "duration_s": "30", "distance_m": "37"},
        ],
    }


def _walking_step(route):
    return TransportStep(
        mode="walking", from_name="三潭印月", to_name="花港观鱼",
        instruction=_walking_route_instruction(route), duration_min=20, walk_min=20,
        source={"kind": "tool", "tool": "data__amap_route", "evidence_id": "route",
                "note": "查询返回 1146 秒、1432 米"},
    )


@pytest.mark.parametrize("mutation", ["instruction", "duration", "distance", "mode", "duplicate", "fare"])
def test_whole_walking_step_requires_one_complete_unchanged_route(mutation):
    route = _walking_route()
    step = _walking_step(route)
    data = {"mode": "walking", "routes": [route]}
    assert _amap_evidence(step, json.dumps(data, ensure_ascii=False))
    if mutation == "instruction":
        step.instruction = step.instruction.replace("向西步行35米", "向西北步行126米左转")
    elif mutation == "duration":
        step.duration_min = 21
    elif mutation == "distance":
        step.source.note = "查询返回 1146 秒、1000 米"
    elif mutation == "mode":
        data["mode"] = "transit"
    elif mutation == "duplicate":
        data["routes"].append(deepcopy(route))
    elif mutation == "fare":
        step.fare_cny = 10
    assert not _amap_evidence(step, json.dumps(data, ensure_ascii=False))


def test_whole_walking_step_cannot_combine_instructions_from_different_candidates():
    first, second = _walking_route(), _walking_route()
    step = _walking_step(first)
    first["steps"] = first["steps"][:4]
    second["steps"] = second["steps"][4:]
    assert not _amap_evidence(
        step, json.dumps({"mode": "walking", "routes": [first, second]}, ensure_ascii=False)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("walking", [True, False])
async def test_map_completion_keeps_one_walking_leg_and_real_transit_steps(
    sample_itinerary, walking,
):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(origin=None, destination="杭州")
    raw["transport"] = []
    raw["days"] = [raw["days"][0]]
    raw["days"][0]["items"] = [
        {"title": "三潭印月", "kind": "attraction", "time_slot": "09:00-10:00",
         "source": {"kind": "inference"}},
        {"title": "花港观鱼", "kind": "attraction", "time_slot": "11:00-12:00",
         "source": {"kind": "inference"}},
    ]
    places = {
        "三潭印月": "120.145369,30.238845",
        "花港观鱼": "120.139095,30.230233" if walking else "120.139095,30.210233",
    }
    route_calls = []
    messages = []

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_geocode":
                title = next(title for title in places if title in args["address"])
                data = [{"name": title, "location": places[title], "level": "兴趣点",
                         "formatted_address": f"杭州市西湖区{title}"}]
            else:
                route_calls.append(args)
                route = _walking_route() if walking else {
                    "duration_s": 1800, "distance_m": 5000,
                    "segments": [{"buslines": [
                        {"name": "7路", "departure_stop": "甲站", "arrival_stop": "乙站"},
                    ]}, {"buslines": [
                        {"name": "2路", "departure_stop": "乙站", "arrival_stop": "丙站"},
                    ]}],
                }
                data = {"mode": args["mode"], "routes": [route]}
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(
                {"ok": True, "tool": name, "data": data}, ensure_ascii=False,
            )})
        return results

    result = await complete_map_evidence(raw, messages, execute)
    assert len(route_calls) == 1
    parent = result["transport"][0]
    steps = parent["route_steps"]
    if not walking:
        assert [(step["from_name"], step["to_name"]) for step in steps] == [
            ("甲站", "乙站"), ("乙站", "丙站"),
        ]
        return

    assert len(steps) == 1
    assert steps[0]["instruction"] == _walking_route_instruction(_walking_route())
    assert "向西步行35米" in steps[0]["instruction"]
    assert steps[0]["duration_min"] == 20
    assert steps[0]["source"]["evidence_id"] == parent["source"]["evidence_id"]
    assert not _transport_issues(TransportItem.model_validate(parent), 0)
    finalized, issues = finalize_output(result, messages)
    assert not any("transport[0]" in issue for issue in issues)
    assert finalized["transport"][0]["route_steps"][0]["source"]["kind"] == "tool"
    assert _transport_coverage_quality(finalized, {}, messages) == (1, 1, True)
    repeated = await complete_map_evidence(finalized, messages, execute)
    assert len(route_calls) == 1
    assert len(repeated["transport"]) == 1
    assert len(repeated["transport"][0]["route_steps"]) == 1
