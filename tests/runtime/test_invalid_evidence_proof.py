"""Concrete evidence rejection must be produced by a real, aligned rail check."""

from copy import deepcopy

import pytest

from agent.runtime.rail_feedback import _rail_evidence_repair_errors
from tests.itinerary.test_verification_issue_refresh import scheduled_rail


@pytest.mark.parametrize("target", ["transport", "day"])
@pytest.mark.parametrize("condition", [
    "bad_fare", "good", "booked", "empty_messages", "generic_message", "unknown_id",
    "duplicate_call", "raw_misaligned", "demoted_source", "request_booking",
])
def test_real_rail_error_builder_proves_only_a_concrete_invalid_source(target, condition):
    parsed, messages = scheduled_rail()
    payload = parsed.model_dump(mode="json")
    item = payload["transport"][0] if target == "transport" else payload["days"][0]["items"][0]
    issue = "rail_fact_unverified: " + ("transport[0]" if target == "transport" else "days[0].items[0]")
    path = "/transport/0" if target == "transport" else "/days/0/items/0"
    if condition != "good":
        if target == "transport":
            item["fare_cny"] = 1
            item["summary"] = item["summary"].replace("156元", "1元")
        else:
            item["tips"] = item["tips"].replace("156元", "1元")
    raw = deepcopy(payload)
    if condition == "booked":
        item["source"]["note"] = "用户已预订，不可退。"
    elif condition == "empty_messages":
        messages = []
    elif condition == "generic_message":
        messages = [{"role": "user", "content": issue}]
    elif condition == "unknown_id":
        item["source"]["evidence_id"] = "absent-call"
    elif condition == "duplicate_call":
        messages.append(deepcopy(messages[0]))
    elif condition == "raw_misaligned":
        if target == "transport":
            raw["transport"].insert(0, deepcopy(raw["transport"][0]))
        else:
            raw["days"][0]["items"].insert(0, deepcopy(raw["days"][0]["items"][0]))
    elif condition == "demoted_source":
        item["source"].update(kind="knowledge", tool=None, evidence_id=None)
    before = deepcopy(payload)
    errors = _rail_evidence_repair_errors(
        [issue], itinerary=payload, messages=messages,
        raw_itinerary=raw if condition in {"raw_misaligned", "demoted_source"} else None,
        request_messages=[{"role": "user", "content": "用户已预订此班次，不可退。"}] if condition == "request_booking" else None,
    )
    error = next(error for error in errors if error["path"] == path)
    assert error.get("invalid_evidence_id") == ("outbound" if condition in {"bad_fare", "demoted_source"} else None)
    assert payload == before


def test_real_invalid_source_proof_can_correct_the_fact_without_approving_unverified_evidence():
    from agent.itinerary.evidence import _rail_fact_evidence_id
    from agent.itinerary.repairs import AnswerCandidates
    from agent.schemas import TransportItem

    parsed, messages = scheduled_rail()
    payload = parsed.model_dump(mode="json")
    correct = deepcopy(payload["transport"][0])
    payload["transport"][0].update(fare_cny=1, summary="G8612次，10:30-11:32，二等座1元/人。")
    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: transport[0]"], itinerary=payload, messages=messages,
    )
    assert errors[0].get("invalid_evidence_id") == "outbound"
    candidates = AnswerCandidates()
    cid = candidates.save("bad-fare", payload)
    candidates.restrict_repair(cid, errors)
    revised = candidates.resolve({"candidate_id": cid, "changes": [{"path": "/transport/0", "value": correct}]})
    fact = TransportItem.model_validate(revised["transport"][0])
    assert _rail_fact_evidence_id(fact, messages, "outbound", "2026-11-21", "重庆", "成都") == "outbound"
    assert candidates.payloads[cid] == payload
