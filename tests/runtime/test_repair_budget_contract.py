"""Research reserves must leave a usable submit/repair path."""

import json
from copy import deepcopy

import pytest

from agent.config import settings
from agent.integrations.registry import build_test_registry
from agent.itinerary.repairs import AnswerCandidates, RepairState
from agent.runtime import orchestrator
from agent.runtime.guard import RunGuard
from agent.runtime.trace import Trace, replay
from tests.conftest import tool_call


def test_finalization_uses_reserved_tokens_but_keeps_hard_limit():
    guard = RunGuard(max_tokens=1000)
    guard.account({"prompt_tokens": 760})
    assert guard.check_step(1)["allow"] is False
    assert guard.check_step(1, finalizing=True)["allow"] is True
    guard.account({"completion_tokens": 240})
    assert guard.check_step(2, finalizing=True)["allow"] is False


@pytest.mark.asyncio
async def test_cloud_reserve_submits_then_repairs_instead_of_forced_partial(
    tmp_path, fake_llm_factory, monkeypatch,
):
    initial = {"request_summary": {"destination": "杭州"}, "transport": [], "days": "bad",
               "unconfirmed": [], "follow_up_questions": []}

    class RepairLLM(fake_llm_factory):
        should_finalize = True

        async def complete(self, messages, tools=None, **kwargs):
            if self.calls:
                task = next(json.loads(m["content"].split("\n", 1)[1]) for m in messages
                            if m.get("content", "").startswith("【局部修正任务】\n"))
                self.script.append((tool_call("fixed", "local__revise_answer", {
                    "candidate_id": task["candidate_id"],
                    "changes": [{"path": "/days", "value": []}],
                }), None))
            return await super().complete(messages, tools, **kwargs)

    async def map_identity(raw, *_args, **_kwargs):
        return raw

    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", map_identity)
    monkeypatch.setattr(orchestrator, "finalize_output", lambda raw, *_args, **_kwargs: (raw, []))
    llm = RepairLLM([(tool_call("draft", "local__submit_answer", initial), None)])
    result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=llm,
                                          model="fake", enable_planning=False,
                                          trace=Trace(trace_dir=str(tmp_path)))
    assert result["status"] == "submitted"
    assert [o["force_tool"] for o in llm.request_options] == ["local__submit_answer", "local__revise_answer"]
    assert all([t["function"]["name"] for t in o["tools"]] == [o["force_tool"]]
               for o in llm.request_options)
    assert not any(e.get("forced_partial") for e in replay(result["trace_path"]))


@pytest.mark.asyncio
async def test_final_evidence_gaps_enter_bounded_repair(tmp_path, monkeypatch):
    payload = {"answer": "杭州行程", "request_summary": {"destination": "杭州"}, "transport": [], "days": []}
    issue = "route_coverage: 第1天缺少已核验路线 北山街→苏堤"

    async def map_identity(raw, *_args, **_kwargs):
        return raw

    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", map_identity)
    monkeypatch.setattr(orchestrator, "finalize_output", lambda raw, *_args, **_kwargs: (deepcopy(raw), [issue]))
    envelope = {"ok": True, "tool": "local__submit_answer", "data": {"accepted": True, "itinerary": payload}}
    candidates, repair = AnswerCandidates(), RepairState()
    trace = Trace(trace_dir=str(tmp_path))
    try:
        result, should_break = await orchestrator._finish_terminal_step(
            tool_messages=[{"content": json.dumps(envelope)}], envelopes=[envelope], query="杭州",
            messages=[{"role": "system", "content": "rules"}, {"role": "user", "content": "杭州"}],
            registry=build_test_registry(), trace=trace, guard=RunGuard(), step=1, plan=None,
            provider=type("Cloud", (), {"name": "cloud"})(), model="fake", memory_run=None,
            candidates=candidates, repair=repair, repairing=False,
        )
        assert result is None and not should_break
        assert repair.candidate_id
        assert any(e.get("code") == "route_coverage" for e in repair.errors)
        assert candidates.repair_paths[repair.candidate_id]
    finally:
        trace.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("configured", [1, 5, 8])
async def test_cloud_repair_limit_uses_configured_bounds(tmp_path, fake_llm_factory, monkeypatch, configured):
    monkeypatch.setattr(settings, "ollama_repair_max_attempts", configured)
    monkeypatch.setattr(settings, "ollama_repair_no_progress_rounds", 4)
    observed = []

    async def finish_step(**kwargs):
        observed.append(kwargs["repair"].max_attempts)
        return {"status": "test-stop"}, False

    monkeypatch.setattr(orchestrator, "_finish_terminal_step", finish_step)
    llm = fake_llm_factory([(tool_call("draft", "local__submit_answer", {
        "answer": "杭州", "request_summary": {}, "transport": [], "days": [],
    }), None)])
    await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=llm, model="fake",
                                 enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert observed == [configured]


@pytest.mark.asyncio
async def test_schema_invalid_revision_retains_last_usable_candidate(tmp_path, sample_itinerary):
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", sample_itinerary)
    candidates.restrict_repair(candidate_id, [{"code": "duration_mismatch", "path": "/transport/0/duration_min"}])
    before = deepcopy(candidates.payloads)
    trace = Trace(trace_dir=str(tmp_path))
    try:
        messages = await orchestrator._run_tool_calls(
            tool_call("bad-revision", "local__revise_answer", {
                "candidate_id": candidate_id,
                "changes": [{"path": "/transport/0/duration_min", "value": "bad"}],
            })["tool_calls"], build_test_registry(), trace, 1, RunGuard(), candidates=candidates,
        )
        data = json.loads(messages[0]["content"])["data"]
        assert data["accepted"] is False
        assert candidates.payloads == before
        assert data["candidate_id"] == candidate_id
        assert data["revision_rolled_back"] is True
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_hard_token_exhaustion_does_not_start_another_final_generation(tmp_path, fake_llm_factory, monkeypatch):
    monkeypatch.setattr(settings, "max_total_tokens", 1000)
    llm = fake_llm_factory([
        (tool_call("probe", "local__missing", {}), {"prompt_tokens": 900, "completion_tokens": 100}),
        ({"role": "assistant", "content": "must not run"}, None),
    ])
    result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=llm, model="fake",
                                          enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert len(llm.calls) == 1
    assert result["status"] == "budget_exceeded"


@pytest.mark.asyncio
async def test_rolled_back_revision_keeps_original_repair_scope(tmp_path, sample_itinerary):
    candidates = AnswerCandidates()
    sample_itinerary["transport"][0]["summary"] = ""
    candidate_id = candidates.save("draft", sample_itinerary)
    original_errors = [{"code": "detail_incomplete", "path": "/transport/0", "message": "补齐接驳建议"}]
    candidates.restrict_repair(candidate_id, original_errors)
    leg = deepcopy(sample_itinerary["transport"][0])
    leg.update(summary="补齐接驳建议", source={"kind": "invalid"})
    trace = Trace(trace_dir=str(tmp_path))
    try:
        messages = await orchestrator._run_tool_calls(
            tool_call("bad-source", "local__revise_answer", {
                "candidate_id": candidate_id, "changes": [{"path": "/transport/0", "value": leg}],
            })["tool_calls"], build_test_registry(), trace, 1, RunGuard(), candidates=candidates,
        )
        data = json.loads(messages[0]["content"])["data"]
        assert data["revision_rolled_back"] is True
        assert data["field_errors"] == data["rejected_revision_errors"]
        assert data["field_errors"][0]["path"] == "/transport/0/source/kind"
        assert data["retained_candidate_errors"] == original_errors
        candidates.restrict_repair(candidate_id, data["retained_candidate_errors"])
        assert candidates.repair_paths[candidate_id] == {"/transport/0"}
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_exhausted_evidence_repair_retains_viewable_draft(tmp_path, monkeypatch):
    payload = {"answer": "杭州行程", "request_summary": {"destination": "杭州"}, "transport": [], "days": []}
    candidates, repair = AnswerCandidates(), RepairState(max_attempts=1)
    candidate_id = candidates.save("draft", payload)
    repair.rejected({"candidate_id": candidate_id,
                     "field_errors": [{"code": "constraint_unverified", "path": "/transport"}],
                     "issues": ["constraint_unverified: walking_limit"]})
    repair.attempts = 1
    monkeypatch.setattr(orchestrator, "finalize_output", lambda raw, *_args, **_kwargs: (raw, repair.issues))
    trace = Trace(trace_dir=str(tmp_path))
    result = await orchestrator._finish_repair_limit(
        query="杭州", messages=[{"role": "user", "content": "杭州"}],
        candidates=candidates, repair=repair, registry=build_test_registry(), trace=trace,
        guard=RunGuard(), step=2, plan=None, memory_run=None, provider=type("Cloud", (), {"name": "cloud"})(),
    )
    assert result is not None
    assert result["status"] == "failed"
    assert result["itinerary"] == payload
    assert result["issues"] == ["constraint_unverified: walking_limit"]
