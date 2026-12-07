"""A draft with valid structure reaches evidence completion before model repairs."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.repairs import AnswerCandidates, RepairState
from agent.runtime import orchestrator
from agent.runtime.guard import RunGuard
from agent.runtime.trace import Trace
from tests.runtime.test_loop import StubProvider, registry, spec


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["detail", "formula", "meal", "rest", "place", "schema", "rollback"])
async def test_rejected_draft_mapping_depends_on_structure_and_atomic_rollback(
    sample_itinerary, tmp_path, monkeypatch, fake_llm_factory, failure,
):
    raw = deepcopy(sample_itinerary)
    if failure == "detail":
        raw["transport"][0]["route_steps"] = []
        raw["transport"][0]["alternatives"] = []
        errors = [{"code": "detail_incomplete", "path": "/transport/0/route_steps"}]
    elif failure == "formula":
        raw["budget_estimate"] = {"total_cny": 100, "breakdown": [{"item": "餐饮估算", "amount_cny": 100,
                                                                "unit_price_cny": 1, "quantity": 1}]}
        errors = [{"code": "budget_formula_mismatch", "path": "/budget_estimate/breakdown/0"}]
    elif failure == "schema":
        raw["transport"][0].pop("source")
        errors = [{"code": "schema_invalid", "path": "/transport/0/source"}]
    elif failure in {"meal", "rest", "place"}:
        errors = [{"code": {"meal": "missing_meal", "rest": "missing_requested_rest",
                            "place": "ambiguous_activity_place"}[failure], "path": "/days/0/items"}]
    else:
        errors = [{"code": "revision_invalid", "path": "/days/0/items/0/time_slot"}]
    candidates, repair, guard = AnswerCandidates(), RepairState(), RunGuard()
    candidate_id = candidates.save("draft", raw)
    data = {"candidate_id": candidate_id, "accepted": False, "field_errors": errors, "issues": []}
    if failure == "rollback":
        data["revision_rolled_back"] = True
    envelope = {"ok": True, "tool": "local__submit_answer", "data": data}
    mapped = []

    async def complete(draft, *_args):
        mapped.append(deepcopy(draft))
        if failure == "detail":
            draft["transport"][0]["route_steps"] = deepcopy(sample_itinerary["transport"][0]["route_steps"])
            draft["transport"][0]["alternatives"] = deepcopy(sample_itinerary["transport"][0]["alternatives"])
        return draft

    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", complete)
    monkeypatch.setattr(orchestrator, "finalize_output", lambda draft, *_args, **_kwargs: (deepcopy(draft), []))
    trace = Trace(trace_dir=str(tmp_path))
    tools = registry(StubProvider([
        spec("data__amap_geocode", "geo", required=["address", "city"]),
        spec("data__amap_route", "route", required=["origin", "destination", "mode", "city"]),
    ], lambda *_args: pytest.fail("The offline evidence callback owns this phase")))
    try:
        result, _ = await orchestrator._finish_terminal_step(
            tool_messages=[{"role": "tool", "content": json.dumps(envelope)}], envelopes=[envelope],
            query="杭州", messages=[{"role": "user", "content": "杭州"}], registry=tools,
            trace=trace, guard=guard, step=1, plan=None, provider=fake_llm_factory([]), model="fake",
            memory_run=None, candidates=candidates, repair=repair, repairing=False,
        )
        assert bool(mapped) is (failure not in {"schema", "rollback"})
        assert guard.recovery.attempts == 0
        if failure in {"detail", "meal", "rest", "place"}:
            assert result["status"] == "submitted"
            assert not repair.errors
        else:
            assert result is None
        if failure == "formula":
            assert repair.errors
            assert any(error["code"] == errors[0]["code"] for error in repair.errors)
    finally:
        trace.close()
