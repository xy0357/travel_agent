"""Rejected drafts keep their state and change strategy before exhausting recovery."""

import json
from copy import deepcopy

import pytest

from agent.config import settings
from agent.integrations.registry import build_test_registry
from agent.itinerary.repairs import AnswerCandidates, RepairState
from agent.itinerary.validation import check_itinerary
from agent.runtime import orchestrator
from agent.runtime.guard import RunGuard
from agent.runtime.trace import Trace, replay
from tests.conftest import tool_call


def test_repair_state_marks_identical_self_arranged_window_errors_after_three_repairs():
    repair = RepairState(max_attempts=3)
    errors = [{"code": "self_arranged_window_conflict", "path": "/transport/2/departure_window"}]
    for _ in range(2):
        repair.rejected({"candidate_id": "draft", "field_errors": errors})
    repair.attempts = 2
    assert repair.repeated_manual_transfer_conflict_paths() == set()

    repair.rejected({"candidate_id": "draft", "field_errors": errors})
    repair.attempts = 3

    assert repair.repeated_manual_transfer_conflict_paths() == {"/transport/2/departure_window"}


def test_repair_state_does_not_hide_other_blocking_errors_in_manual_handoff():
    repair = RepairState(max_attempts=3)
    errors = [
        {"code": "self_arranged_window_conflict", "path": "/transport/2/departure_window"},
        {"code": "empty_day", "path": "/days/1/items"},
    ]
    for _ in range(3):
        repair.rejected({"candidate_id": "draft", "field_errors": errors})
    repair.attempts = 3

    assert repair.repeated_manual_transfer_conflict_paths() == set()


@pytest.mark.asyncio
async def test_coverage_rejection_keeps_draft_with_real_candidate_id(sample_itinerary, tmp_path):
    candidates = AnswerCandidates()
    trace = Trace(trace_dir=str(tmp_path))
    try:
        results = await orchestrator._run_tool_calls(
            tool_call("blocked", "local__submit_answer", sample_itinerary)["tool_calls"],
            build_test_registry(), trace, 1, RunGuard(), candidates=candidates, block_submit=True,
        )
    finally:
        trace.close()
    envelope = json.loads(results[0]["content"])
    assert envelope["error"]["code"] == "COVERAGE_INCOMPLETE"
    data = envelope.get("data") or {}
    assert data.get("accepted") is False
    assert data.get("candidate_id") in candidates.payloads
    assert candidates.payloads[data["candidate_id"]]["days"] == sample_itinerary["days"]


@pytest.mark.asyncio
async def test_candidate_saves_the_normalized_submission(sample_itinerary, tmp_path):
    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"].append({
        "title": "酒店住宿", "kind": "stay", "time_slot": "20:00-23:00",
        "source": {"kind": "inference"},
    })
    candidates = AnswerCandidates()
    trace = Trace(trace_dir=str(tmp_path))
    try:
        results = await orchestrator._run_tool_calls(
            tool_call("submit", "local__submit_answer", draft)["tool_calls"],
            build_test_registry(), trace, 1, RunGuard(), candidates=candidates,
        )
    finally:
        trace.close()
    accepted = json.loads(results[0]["content"])["data"]
    assert accepted["accepted"] is True
    stored = candidates.payloads[candidates.calls["submit"]]
    assert stored == accepted["itinerary"]
    assert not any(item["kind"] == "stay" for item in stored["days"][0]["items"])


@pytest.mark.asyncio
async def test_unknown_revision_id_points_back_to_current_draft(sample_itinerary, tmp_path):
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", sample_itinerary)
    trace = Trace(trace_dir=str(tmp_path))
    try:
        results = await orchestrator._run_tool_calls(
            tool_call("revise", "local__revise_answer", {"candidate_id": "latest", "changes": []})["tool_calls"],
            build_test_registry(), trace, 2, RunGuard(), candidates=candidates,
        )
    finally:
        trace.close()
    envelope = json.loads(results[0]["content"])
    assert envelope["error"]["code"] == "CANDIDATE_INVALID"
    assert envelope.get("data", {}).get("candidate_id") == candidate_id
    assert candidates.payloads == {candidate_id: sample_itinerary}


@pytest.mark.parametrize("missing", ["missing_meal", "missing_requested_rest"])
def test_break_repair_prompt_includes_a_complete_usable_proposal(tmp_path, missing):
    draft = {"answer": "杭州", "request_summary": {"destination": "杭州"}, "transport": [],
             "days": [{"date": "2026-11-21", "items": [{
                 "title": "西湖", "kind": "attraction", "time_slot": "09:00-11:00", "duration_min": 120,
                 "tips": "预约时段保持不变。", "fixed_time": True, "source": {"kind": "inference"},
             }]}]}
    query = "杭州全天一日游，需要午休90分钟"
    errors = [{"code": missing, "path": "/days/0/items"}]
    candidates, repair = AnswerCandidates(), RepairState()
    candidate_id = candidates.save("draft", draft)
    candidates.restrict_repair(candidate_id, errors)
    repair.rejected({"candidate_id": candidate_id, "field_errors": errors})
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": query}]
    trace = Trace(trace_dir=str(tmp_path))
    try:
        orchestrator._append_repair_prompt(messages, repair, candidates, trace)
    finally:
        trace.close()
    task = json.loads(messages[-1]["content"].split("\n", 1)[1])
    proposed = task["field_errors"][0].get("suggested_changes") or []
    assert proposed and proposed[0]["path"] == "/days/0/items"
    revised = candidates.resolve({"candidate_id": candidate_id, "changes": proposed}, query=query)
    assert revised["days"][0]["items"][0] == draft["days"][0]["items"][0]
    assert not any(error["code"] == missing for error in check_itinerary(
        revised, query=query, require_answer_structure=False, require_experience=True,
    )["field_errors"])
    assert candidates.payloads[candidate_id] == draft


@pytest.mark.asyncio
async def test_second_no_progress_correction_reserves_last_request_for_regeneration(
    tmp_path, fake_llm_factory, monkeypatch,
):
    monkeypatch.setattr(settings, "max_replans", 1)
    monkeypatch.setattr(settings, "ollama_repair_no_progress_rounds", 100)
    invalid = {"answer": "杭州", "request_summary": {"destination": "杭州"}, "days": "bad"}

    class Model(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            forced = kwargs.get("force_tool")
            if forced == "local__revise_answer":
                task = next(json.loads(m["content"].split("\n", 1)[1]) for m in messages
                            if str(m.get("content") or "").startswith("【局部修正任务】\n"))
                self.script.append((tool_call(str(len(self.calls)), forced, {
                    "candidate_id": task["candidate_id"], "changes": [],
                }), None))
            elif forced == "local__submit_answer":
                self.script.append((tool_call("fresh", forced, {
                    "answer": "杭州", "request_summary": {"destination": "杭州"}, "days": [],
                }), None))
            return await super().complete(messages, tools, **kwargs)

    model = Model([(tool_call("initial", "local__submit_answer", invalid), None)])
    result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=model,
                                          enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert result["status"] == "submitted"
    assert len(model.calls) == 4
    end = next(e for e in replay(result["trace_path"]) if e["event"] == "run_end")
    assert end["recovery_requests_by_phase"] == {"repair": 2, "regeneration": 1}


def test_old_submit_rejection_is_not_a_failed_travel_data_source():
    from agent.itinerary.pipeline import finalize_output

    draft = {"answer": "杭州", "request_summary": {"destination": "杭州"}, "days": []}
    messages = [{"role": "tool", "tool_call_id": "rejected", "content": json.dumps({
        "ok": False, "tool": "local__submit_answer", "error": {"code": "ITINERARY_INVALID"},
    })}]
    result, issues = finalize_output(draft, messages)
    assert issues == []
    assert not any("local__submit_answer" in note for note in result["unconfirmed"])


def test_changing_rejection_text_does_not_count_as_business_progress():
    state = RepairState(max_attempts=3, max_repeated=100)
    retained = [{"code": "missing_meal", "path": "/days/0/items", "message": "缺午餐"}]
    state.rejected({"candidate_id": "draft", "field_errors": retained, "issues": ["missing_meal: 缺午餐"]})
    for time in ("12:00", "12:30"):
        state.rejected({"candidate_id": "draft", "revision_rolled_back": True,
                        "field_errors": retained, "retained_candidate_errors": retained,
                        "rejected_revision_errors": [{"code": "revision_invalid", "path": "/transport/0",
                                                      "actual": time, "message": f"真实班次不能改为{time}"}]})
    assert state.business_repeated >= 2


def test_reduced_timing_deficit_counts_as_business_progress():
    state = RepairState(max_attempts=3)
    for deficit in (60, 30):
        state.rejected({"candidate_id": "draft", "field_errors": [{
            "code": "arrival_after_activity", "path": "/days/0/items/0/time_slot", "deficit_min": deficit,
        }]})
    assert state.business_repeated == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("max_replans", [0, 1])
async def test_coverage_rejected_candidate_cannot_fall_back_to_missing_user_information(
    tmp_path, fake_llm_factory, monkeypatch, sample_itinerary, max_replans,
):
    from agent.planning.intent import parse_intent
    from agent.planning.models import PlanStep, TaskPlan
    from agent.runtime.state import _PlanningOutcome

    query = "上海去杭州，2026年11月21日玩2天，2人，总预算2000元。"
    slots = parse_intent(query)
    plan = TaskPlan(goal=query, constraints=slots, steps=[PlanStep(id="geo", goal="核验杭州地点", capability="geo")])

    async def planning(**_kwargs):
        return _PlanningOutcome(plan, True, {"geo"})

    monkeypatch.setattr(orchestrator, "_plan_phase", planning)
    monkeypatch.setattr(settings, "max_replans", max_replans)
    draft = deepcopy(sample_itinerary)
    model = fake_llm_factory([
        (tool_call("early", "local__submit_answer", draft), None),
        ({"role": "assistant", "content": "请补充日期、人数与预算。"}, None),
        *([(tool_call("fresh", "local__submit_answer", draft), None)] if max_replans else []),
    ])
    result = await orchestrator.run_agent(query, registry=build_test_registry(), llm=model,
                                          max_steps=3, trace=Trace(trace_dir=str(tmp_path)))
    events = replay(result["trace_path"])
    assert result["itinerary"] is not None
    assert result["status"] != "finished"
    assert not any(event.get("stop_reason") == "missing_information" for event in events)
    rejection = next(json.loads(message["content"]) for message in result["messages"]
                     if message.get("tool_call_id") == "early")
    assert rejection["error"]["code"] == "COVERAGE_INCOMPLETE"
    assert rejection["data"]["candidate_id"]
    assert model.calls[1][1]["content"] == query
    assert result["plan"]["constraints"]["travelers"] == 2
    assert result["plan"]["constraints"]["start_date"] == "2026-11-21"
