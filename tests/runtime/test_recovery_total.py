"""All corrective model requests share one allowance after the first draft."""

import json
from copy import deepcopy

import pytest

from agent.config import settings
from agent.integrations.registry import build_test_registry
from agent.itinerary.repairs import AnswerCandidates, RepairState
from agent.llm.ollama import OllamaOutputError
from agent.runtime import orchestrator
from agent.runtime.guard import RunGuard
from agent.runtime.trace import Trace, replay
from tests.conftest import tool_call


@pytest.fixture
def offline_finalization(monkeypatch):
    async def identity(raw, *_args, **_kwargs):
        return raw

    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", identity)
    monkeypatch.setattr(orchestrator, "finalize_output", lambda raw, *_args, **_kwargs: (deepcopy(raw), []))
    monkeypatch.setattr(settings, "max_replans", 20)
    monkeypatch.setattr(settings, "ollama_repair_max_attempts", 3)
    monkeypatch.setattr(settings, "ollama_repair_no_progress_rounds", 100)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["submission", "post_map", None])
async def test_first_draft_mode_preserves_validation_and_never_requests_corrections(
    tmp_path, fake_llm_factory, monkeypatch, offline_finalization, sample_itinerary, stage,
):
    draft = deepcopy(sample_itinerary)
    if stage == "submission":
        draft["days"] = "bad"
    mapped = []

    async def complete_map(raw, *_args):
        mapped.append(raw)
        if stage == "post_map":
            return {**raw, "days": [{**raw["days"][0], "date": "bad"}]}
        return raw

    async def unexpected_correction(*_args, **_kwargs):
        pytest.fail("First-draft mode must never invoke corrective processing")

    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", complete_map)
    monkeypatch.setattr(orchestrator, "_finish_repair_limit", unexpected_correction)
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 1)
    monkeypatch.setattr("agent.itinerary.review.refine_itinerary", unexpected_correction)
    llm = fake_llm_factory([(tool_call("initial", "local__submit_answer", draft), None)])
    llm.supports_itinerary_review = True
    result = await orchestrator.run_agent(
        "杭州", registry=build_test_registry(), llm=llm, repair_enabled=False,
        enable_planning=False, trace=Trace(trace_dir=str(tmp_path)),
    )
    events = replay(result["trace_path"])
    end = next(event for event in events if event["event"] == "run_end")
    assert len(llm.calls) == 1
    assert bool(mapped) is (stage != "submission")
    assert end["recovery_attempts"] == 0
    assert not any(event["event"] == "recovery_request" for event in events)
    if stage:
        assert result["status"] == "failed"
        assert end["failure_stage"] == stage
        assert end["stop_reason"] != "repair_exhausted"
        assert end["field_errors"][0]["code"]
        assert end["field_errors"][0]["path"].startswith("/days")
    else:
        assert result["status"] == "submitted"
        assert result["itinerary"] is not None


@pytest.mark.asyncio
async def test_first_draft_does_not_reschedule_overlapping_activities(
    tmp_path, fake_llm_factory, monkeypatch, offline_finalization, sample_itinerary,
):
    activity = sample_itinerary["days"][0]["items"][0]
    sample_itinerary["days"][0]["items"].append({
        **activity, "title": "孤山", "time_slot": "10:30-11:30", "duration_min": 60,
    })
    llm = fake_llm_factory([(tool_call("initial", "local__submit_answer", sample_itinerary), None)])
    result = await orchestrator.run_agent(
        "杭州", registry=build_test_registry(), llm=llm, repair_enabled=False,
        enable_planning=False, trace=Trace(trace_dir=str(tmp_path)),
    )
    end = next(event for event in replay(result["trace_path"]) if event["event"] == "run_end")
    assert result["status"] == "failed"
    assert end["failure_stage"] == "submission"
    assert any(error["code"] == "time_overlap" for error in end["field_errors"])
    assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_first_draft_reports_malformed_model_output_without_a_retry(tmp_path, fake_llm_factory):
    class InvalidOutput(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            self.calls.append((messages, tools))
            raise OllamaOutputError("MODEL_OUTPUT_INVALID")

    llm = InvalidOutput([])
    result = await orchestrator.run_agent(
        "杭州", registry=build_test_registry(), llm=llm, repair_enabled=False,
        enable_planning=False, trace=Trace(trace_dir=str(tmp_path)),
    )
    end = next(event for event in replay(result["trace_path"]) if event["event"] == "run_end")
    assert result["status"] == "failed"
    assert end["failure_stage"] == "generation"
    assert end["field_errors"][0]["code"] == "MODEL_OUTPUT_INVALID"
    assert len(llm.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["changing_schema", "empty_patch", "empty_response", "output_failure"])
@pytest.mark.parametrize("limit", [3, 8])
async def test_corrections_use_the_configured_shared_allowance(
    tmp_path, fake_llm_factory, monkeypatch, offline_finalization, failure, limit,
):
    monkeypatch.setattr(settings, "ollama_repair_max_attempts", limit)
    draft = {"answer": "杭州草稿", "request_summary": {"destination": "杭州"}, "transport": [], "days": "bad"}
    requests = []

    class InvalidModel(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            forced = kwargs.get("force_tool")
            requests.append(forced)
            if len(requests) > 1:
                if forced == "local__revise_answer":
                    task = next(json.loads(m["content"].split("\n", 1)[1]) for m in messages
                                if str(m.get("content") or "").startswith("【局部修正任务】\n"))
                    if failure == "output_failure":
                        raise OllamaOutputError("MODEL_OUTPUT_INVALID")
                    if failure == "empty_response":
                        response = {"role": "assistant", "content": ""}
                    else:
                        changes = [] if failure == "empty_patch" else [
                            {"path": "/days", "value": [{"items": [], "date": f"invalid-{len(requests)}"}]},
                        ]
                        response = tool_call(str(len(requests)), forced, {"candidate_id": task["candidate_id"], "changes": changes})
                else:
                    response = tool_call(str(len(requests)), "local__submit_answer", draft)
                self.script.append((response, None))
            assert len(requests) <= 10, "Corrective requests escaped the run allowance"
            return await super().complete(messages, tools, **kwargs)

    llm = InvalidModel([(tool_call("initial", "local__submit_answer", draft), None)])
    result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=llm,
                                          enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))

    assert len(requests) == 1 + limit
    end = next(event for event in replay(result["trace_path"]) if event["event"] == "run_end")
    assert end["recovery_attempts"] == limit
    assert end["repair_attempts"] == limit
    assert end["repair_stop_reason"] == "RECOVERY_LIMIT"


def test_rollback_prompt_prioritizes_latest_rejection_without_widening_scope(tmp_path):
    candidates, repair = AnswerCandidates(), RepairState()
    candidate_id = candidates.save("draft", {"request_summary": {}, "days": [], "transport": [{"duration_min": 4.5}]})
    old = [{"code": "schema_invalid", "path": "/transport/0/duration_min", "message": "必须为整数"}]
    latest = [{"code": "schema_invalid", "path": "/transport/0/status", "message": "必须使用合法交通状态"}]
    candidates.restrict_repair(candidate_id, old)
    repair.rejected({"candidate_id": candidate_id, "field_errors": latest,
                     "retained_candidate_errors": old, "rejected_revision_errors": latest,
                     "issues": ["schema_invalid: 必须使用合法交通状态"]})
    context = [{"role": "system", "content": "rules"}, {"role": "user", "content": "杭州"}]
    trace = Trace(trace_dir=str(tmp_path))
    try:
        orchestrator._append_repair_prompt(context, repair, candidates, trace)
        task = json.loads(context[-1]["content"].split("\n", 1)[1])
        assert task["field_errors"] == latest
        assert task["retained_candidate_errors"] == old
        assert task["allowed_paths"] == ["/transport/0/duration_min"]
        assert task["fields"] == {"/transport/0/duration_min": 4.5}
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_post_review_validation_rejoins_same_repair_entry(tmp_path, monkeypatch):
    payload = {"answer": "杭州", "request_summary": {"destination": "杭州"}, "transport": [], "days": []}
    async def identity(raw, *_args, **_kwargs):
        return raw

    async def review(raw, issues, **_kwargs):
        return {**raw, "transport": "schema broken after review"}, issues

    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", identity)
    monkeypatch.setattr(orchestrator, "finalize_output", lambda raw, *_args, **_kwargs: (deepcopy(raw), []))
    monkeypatch.setattr("agent.itinerary.review.refine_itinerary", review)
    provider = type("Reviewer", (), {"name": "ollama", "supports_itinerary_review": True})()
    envelope = {"ok": True, "tool": "local__submit_answer", "data": {"accepted": True, "itinerary": payload}}
    candidates, repair = AnswerCandidates(), RepairState()
    trace = Trace(trace_dir=str(tmp_path))
    try:
        result, stop = await orchestrator._finish_terminal_step(
            tool_messages=[{"content": json.dumps(envelope)}], envelopes=[envelope], query="杭州",
            messages=[{"role": "system", "content": "rules"}, {"role": "user", "content": "杭州"}],
            registry=build_test_registry(), trace=trace, guard=RunGuard(), step=1, plan=None,
            provider=provider, model="fake", memory_run=None, candidates=candidates, repair=repair, repairing=False,
        )
        assert result is None and stop is False
        assert repair.candidate_id
        assert any(error["path"] == "/transport" for error in repair.errors)
        assert candidates.repair_paths[repair.candidate_id] == {"/transport"}
    finally:
        trace.close()


def test_final_alternative_evidence_failure_has_its_own_repair_path():
    errors = orchestrator._final_evidence_repair_errors(
        ["rail_alternative_unverified: transport[0].alternatives[1]"], {"valid": True, "field_errors": []}, {},
    )
    assert errors[0]["path"] == "/transport/0/alternatives/1"
    assert errors[0]["code"] == "rail_alternative_unverified"


@pytest.mark.asyncio
async def test_regeneration_cannot_replace_locked_activity(tmp_path, sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["fixed_time"] = True
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", sample_itinerary)
    changed = deepcopy(sample_itinerary)
    changed["days"][0]["items"][0]["time_slot"] = "10:30-12:30"
    trace = Trace(trace_dir=str(tmp_path))
    try:
        messages = await orchestrator._run_tool_calls(
            tool_call("regenerate", "local__submit_answer", changed)["tool_calls"], build_test_registry(), trace,
            3, RunGuard(), candidates=candidates, query="杭州",
        )
        envelope = json.loads(messages[0]["content"])
        assert envelope["ok"] is False
        assert envelope["error"]["code"] == "CANDIDATE_INVALID"
        assert "锁定" in envelope["error"]["message"]
        assert candidates.payloads == {candidate_id: sample_itinerary}
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_forced_partial_generation_uses_remaining_correction_allowance(tmp_path, monkeypatch, fake_llm_factory):
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "杭州"}]
    candidates, guard = AnswerCandidates(), RunGuard()
    candidates.save("draft", {"answer": "杭州", "request_summary": {}, "transport": [], "days": []})
    trace = Trace(trace_dir=str(tmp_path))
    for _ in range(2):
        with guard.recovery.request("repair", trace):
            pass
    monkeypatch.setattr(orchestrator, "_partial_answer_request", lambda **_kwargs: (messages[:], [], None))
    llm = fake_llm_factory([({"role": "assistant", "content": "保留部分结果"}, None)])
    result = await orchestrator._force_partial_answer(
        "max_steps", messages, build_test_registry(), llm, "fake", [], trace, guard, 2, None, None, None, candidates,
    )
    assert result["answer"] == "保留部分结果"
    end = next(event for event in replay(trace.path) if event["event"] == "run_end")
    assert end["recovery_attempts"] == 3
    assert end["recovery_requests_by_phase"] == {"repair": 2, "forced_partial": 1}
