"""Only server evidence findings can relax an invalid candidate fact."""

from copy import deepcopy

import pytest

from agent.integrations.registry import build_test_registry
from agent.itinerary.repairs import AnswerCandidates
from agent.runtime.tools import _prepare_call_arguments
from tests.runtime.test_regeneration_locks import _semantic_lock_draft


@pytest.mark.parametrize("condition", [
    "server_finding", "server_unproven", "wrong_evidence_proof", "model_finding", "booked", "unbound",
])
def test_regeneration_uses_server_evidence_errors_without_trusting_model_unlocks(sample_itinerary, condition):
    before = _semantic_lock_draft(sample_itinerary)
    item = before["days"][0]["items"][1]
    item["source"]["evidence_id"] = "invalid-rail-reference"
    item["fixed_time"] = True
    if condition == "unbound":
        item["source"].pop("evidence_id")
    if condition == "booked":
        item["tips"] += "用户已预订，不可退。"
    after = deepcopy(before)
    after["days"][0]["items"][1]["source"]["evidence_id"] = "ticket"
    errors = [{"code": "rail_evidence_mismatch", "path": "/days/0/items/1"}]
    if condition in {"server_finding", "model_finding", "booked"}:
        errors[0]["invalid_evidence_id"] = "invalid-rail-reference"
    elif condition == "wrong_evidence_proof":
        errors[0]["invalid_evidence_id"] = "a-different-reference"
    registry, candidates = build_test_registry(), AnswerCandidates()
    candidate_id = candidates.save("prior", before)
    if condition == "model_finding":
        after["field_errors"] = errors
    else:
        candidates.repair_errors[candidate_id] = errors
    prepared, error = _prepare_call_arguments(
        name="local__submit_answer", raw_arguments=after, entry=registry.get("local__submit_answer"),
        registry=registry, plan=None, query="杭州到上海", candidates=candidates, prepare_itinerary=None,
    )
    assert (error is None) is (condition in {"server_finding", "unbound"})
    if error is None:
        assert prepared["days"][0]["items"][1]["source"]["evidence_id"] == "ticket"
    assert candidates.payloads[candidate_id] == before
