"""A failed repair changes strategy while preserving the evidence history."""

import json
from copy import deepcopy

import pytest

from agent.config import settings
from agent.integrations.registry import build_test_registry
from agent.llm.ollama import OllamaOutputError
from agent.runtime import orchestrator
from agent.runtime.trace import Trace, replay
from tests.conftest import tool_call


def _draft():
    return {"answer": "杭州", "request_summary": {"destination": "杭州"}, "transport": [],
            "days": "invalid", "unconfirmed": [], "follow_up_questions": []}


@pytest.fixture
def isolated_finalization(monkeypatch):
    async def identity(raw, *_args, **_kwargs):
        return raw
    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", identity)
    monkeypatch.setattr(orchestrator, "finalize_output", lambda raw, *_args, **_kwargs: (deepcopy(raw), []))
    monkeypatch.setattr(settings, "max_replans", 1)
    monkeypatch.setattr(settings, "ollama_repair_no_progress_rounds", 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["no_progress", "output_limit", "empty_output"])
async def test_failed_repair_regenerates_valid_plan(tmp_path, fake_llm_factory, isolated_finalization, failure):
    class RecoveringModel(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            forced = kwargs.get("force_tool")
            if forced == "local__revise_answer":
                if failure == "output_limit":
                    raise OllamaOutputError("MODEL_OUTPUT_LIMIT", usage={"completion_tokens": 2000})
                if failure == "empty_output":
                    self.script.append(({"role": "assistant", "content": ""}, None))
                else:
                    task = next(json.loads(m["content"].split("\n", 1)[1]) for m in messages
                                if str(m.get("content") or "").startswith("【局部修正任务】\n"))
                    self.script.append((tool_call("unchanged", forced, {"candidate_id": task["candidate_id"], "changes": []}), None))
            elif forced == "local__submit_answer":
                assert messages[1]["content"] == "杭州"
                assert "重新生成" in json.dumps(messages, ensure_ascii=False)
                self.script.append((tool_call("regenerated", forced, {**_draft(), "days": []}), None))
            return await super().complete(messages, tools, **kwargs)

    llm = RecoveringModel([(tool_call("first", "local__submit_answer", _draft()), None)])
    result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=llm, model="fake",
                                          enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert result["status"] == "submitted"
    assert result["itinerary"]["days"] == []
    events = replay(result["trace_path"])
    assert sum(e.get("code") == "ITINERARY_REGENERATE" for e in events) == 1
    assert any(o.get("force_tool") == "local__submit_answer" for o in llm.request_options)


def test_regeneration_context_preserves_evidence_ids_and_original_query():
    from agent.runtime.recovery import regeneration_context

    messages = [
        {"role": "system", "content": "policy"}, {"role": "user", "name": "user_request", "content": "重庆到成都，保留G8612"},
        tool_call("rail-evidence", "rail__get-tickets", {"date": "2026-11-21"}),
        {"role": "tool", "tool_call_id": "rail-evidence", "content": '{"ok":true,"data":{"train":"G8612"}}'},
        tool_call("old-draft", "local__submit_answer", {"bad_draft": "must not anchor new generation"}),
        {"role": "tool", "tool_call_id": "old-draft", "content": '{"ok":true,"data":{"accepted":false}}'},
    ]
    before = deepcopy(messages)
    context = regeneration_context(messages, {"reason": "no_progress", "issues": ["route_coverage"]})
    rendered = json.dumps(context, ensure_ascii=False)
    assert context[:2] == messages[:2]
    assert "rail-evidence" in rendered and "G8612" in rendered
    assert "old-draft" not in rendered and "bad_draft" not in rendered
    assert messages == before
    assert all(m.get("content") is None or isinstance(m["content"], str) for m in context)
    from agent.errors import validate_messages
    validate_messages(context)


@pytest.mark.asyncio
async def test_regeneration_is_bounded_by_existing_replan_limit(tmp_path, fake_llm_factory, isolated_finalization):
    class NeverValid(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if kwargs.get("force_tool") == "local__revise_answer":
                raise OllamaOutputError("MODEL_OUTPUT_INVALID")
            if self.calls:
                self.script.append((tool_call("regenerated-invalid", "local__submit_answer", _draft()), None))
            return await super().complete(messages, tools, **kwargs)
    llm = NeverValid([(tool_call("first", "local__submit_answer", _draft()), None)])
    result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=llm,
                                          enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert result["status"] in {"failed", "loop_detected"}
    assert sum(e.get("code") == "ITINERARY_REGENERATE" for e in replay(result["trace_path"])) == 1
    assert len(llm.calls) == 2


def test_rollback_schema_errors_are_visible_to_the_next_repair(tmp_path):
    from agent.itinerary.repairs import AnswerCandidates, RepairState
    candidates, repair = AnswerCandidates(), RepairState()
    candidate_id = candidates.save("draft", {**_draft(), "days": []})
    original_errors = [{"code": "detail_incomplete", "path": "/transport", "message": "补首段交通"}]
    candidates.restrict_repair(candidate_id, original_errors)
    repair.rejected({"candidate_id": candidate_id, "field_errors": original_errors, "issues": ["补首段交通"],
                     "rejected_revision_errors": [{"path": "/transport/0/status", "message": "必须为pending/verified/self_arranged"}]})
    context = [{"role": "system", "content": "rules"}, {"role": "user", "content": "重庆去成都"}]
    trace = Trace(trace_dir=str(tmp_path))
    try:
        orchestrator._append_repair_prompt(context, repair, candidates, trace)
        task = json.loads(context[-1]["content"].split("\n", 1)[1])
        assert task["rejected_revision_errors"][0]["path"] == "/transport/0/status"
        assert candidates.repair_paths[candidate_id] == {"/transport"}
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_failed_model_usage_still_stops_recovery_at_hard_budget(tmp_path, fake_llm_factory, isolated_finalization, monkeypatch):
    monkeypatch.setattr(settings, "max_total_tokens", 10000)
    failures = []
    class ExhaustedRepair(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if kwargs.get("force_tool") == "local__revise_answer":
                failures.append(True)
                raise OllamaOutputError("MODEL_OUTPUT_LIMIT", usage={"completion_tokens": 10000})
            return await super().complete(messages, tools, **kwargs)
    llm = ExhaustedRepair([(tool_call("first", "local__submit_answer", _draft()), None)])
    result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=llm, enable_planning=False,
                                          trace=Trace(trace_dir=str(tmp_path)))
    assert not any(e.get("code") == "ITINERARY_REGENERATE" for e in replay(result["trace_path"]))
    assert result["status"] == "budget_exceeded"
    assert failures == [True]


@pytest.mark.asyncio
async def test_final_route_fact_failure_enters_repair_then_regeneration(tmp_path, fake_llm_factory, isolated_finalization, monkeypatch):
    finalized = []
    def finalize(raw, *_args, **_kwargs):
        finalized.append(True)
        issues = ["route_fact_unverified: transport[0]"] if len(finalized) == 1 else []
        return deepcopy(raw), issues
    monkeypatch.setattr(orchestrator, "finalize_output", finalize)

    class Model(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if kwargs.get("force_tool") == "local__revise_answer":
                assert "route_fact_unverified" in json.dumps(messages)
                raise OllamaOutputError("MODEL_OUTPUT_LIMIT")
            if kwargs.get("force_tool") == "local__submit_answer":
                self.script.append((tool_call("fresh", "local__submit_answer", {**_draft(), "days": []}), None))
            return await super().complete(messages, tools, **kwargs)

    llm = Model([(tool_call("first", "local__submit_answer", {**_draft(), "days": [], "answer": "wrong station"}), None)])
    result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=llm, enable_planning=False,
                                          trace=Trace(trace_dir=str(tmp_path)))
    assert result["status"] == "submitted"
    events = replay(result["trace_path"])
    assert any(e.get("code") == "POST_MAP_INVALID" for e in events)
    assert any(e.get("code") == "ITINERARY_REGENERATE" for e in events)
