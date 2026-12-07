"""Final AMap evidence replaces obsolete findings without hiding current gaps."""

import json

import pytest

from agent.itinerary.evidence import _TRANSIT_ROUTE_INSTRUCTION
from agent.itinerary.pipeline import _current_source_issues, finalize_output
from agent.schemas import Itinerary, TransportStep
from tests.itinerary.test_transport_coverage import _local_transfer_fixture


def current_map_route():
    itinerary, messages = _local_transfer_fixture()
    finalized, _ = finalize_output(itinerary.model_dump(mode="json"), messages)
    itinerary = Itinerary.model_validate(finalized)
    leg = itinerary.transport[0]
    leg.route_steps = [TransportStep(
        mode="transit", from_name=leg.from_name, to_name=leg.to_name,
        instruction=_TRANSIT_ROUTE_INSTRUCTION, duration_min=62,
        source=leg.source.model_copy(update={"note": "查询返回 3671 秒、20901 米"}),
    )]
    return itinerary, messages


def test_current_exact_map_route_clears_obsolete_parent_and_step_findings():
    itinerary, messages = current_map_route()
    assert itinerary.transport[0].route_steps
    issues = [
        "route_fact_unverified: transport[0]",
        "hallucination_suspect: transport[0] 标注为 tool 但结果中找不到依据",
        "hallucination_suspect: transport[0].route_steps[0] 标注为 tool 但结果中找不到依据",
    ]
    assert _current_source_issues(itinerary, issues, messages) == []


@pytest.mark.parametrize("failure", ["missing_id", "wrong_id", "failed", "endpoint", "fare", "duration"])
def test_current_map_route_keeps_findings_without_exact_current_proof(failure):
    itinerary, messages = current_map_route()
    leg = itinerary.transport[0]
    if failure == "missing_id":
        leg.source.evidence_id = None
    elif failure == "wrong_id":
        leg.source.evidence_id = "unrelated-route"
    elif failure in {"failed", "endpoint"}:
        for message in messages:
            if failure == "failed" and message.get("tool_call_id") == "route-current":
                result = json.loads(message["content"])
                result["ok"] = False
                message["content"] = json.dumps(result)
            elif failure == "endpoint" and message.get("role") == "assistant":
                for call in message.get("tool_calls") or []:
                    if call["id"] == "route-current":
                        args = json.loads(call["function"]["arguments"])
                        args["destination"] = "121.32,31.20"
                        call["function"]["arguments"] = json.dumps(args)
    elif failure == "fare":
        leg.fare_cny = 1
    else:
        leg.duration_min = 1
    issues = ["route_fact_unverified: transport[0]",
              "hallucination_suspect: transport[0] 标注为 tool 但结果中找不到依据"]
    assert _current_source_issues(itinerary, issues, messages) == issues


def test_demoted_nested_step_drops_obsolete_tool_accusation_and_keeps_parent_gap():
    itinerary, messages = current_map_route()
    itinerary.transport[0].route_steps[0].source.kind = "inference"
    itinerary.transport[0].route_steps[0].source.tool = None
    itinerary.transport[0].route_steps[0].source.evidence_id = None
    itinerary.transport[0].duration_min = 1
    gap = "route_fact_unverified: transport[0]"
    accusation = "hallucination_suspect: transport[0].route_steps[0] 标注为 tool 但结果中找不到依据"
    assert _current_source_issues(itinerary, [gap, accusation], messages) == [gap]
