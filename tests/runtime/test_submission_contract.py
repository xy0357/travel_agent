"""Submission paths share defaults and actionable manual-transfer feedback."""

import json
from copy import deepcopy

import pytest

from agent.integrations.registry import build_test_registry
from agent.itinerary.manual_transfers import apply_manual_transfer_fallback
from agent.itinerary.validation import check_itinerary
from agent.runtime.guard import RunGuard
from agent.runtime.orchestrator import _run_tool_calls
from agent.runtime.trace import Trace
from tests.conftest import tool_call
from tests.itinerary.test_manual_transfer_fallback import _pending_local


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["structure", "locked"])
async def test_independent_valid_revision_survives_a_rejected_change(sample_itinerary, tmp_path, bad):
    from agent.itinerary.repairs import AnswerCandidates

    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"][0]["fixed_time"] = True
    candidates = AnswerCandidates()
    cid = candidates.save("original", draft)
    candidates.restrict_repair(cid, [{"path": "/days/0/items"}, {"path": "/transport/0/summary"}])
    items = deepcopy(draft["days"][0]["items"])
    items[0]["time_slot"] = "10:30-12:30"
    bad_change = ({"path": "/days/0/items/0", "value": '{"title":"未闭合对象"'}
                  if bad == "structure" else {"path": "/days/0/items", "value": items})
    trace = Trace(trace_dir=str(tmp_path))
    try:
        messages = await _run_tool_calls(tool_call("mixed", "local__revise_answer", {
            "candidate_id": cid,
            "changes": [bad_change, {"path": "/transport/0/summary", "value": "路线与费用待确认，请出发前查看导航。"}],
        })["tool_calls"], build_test_registry(), trace, 1, RunGuard(), candidates=candidates)
    finally:
        trace.close()

    data = json.loads(messages[0]["content"])["data"]
    assert data["accepted"] is False
    assert data["partial_revision_retained"] is True
    assert data["candidate_id"] != cid
    retained = candidates.payloads[data["candidate_id"]]
    assert retained["transport"][0]["summary"] == "路线与费用待确认，请出发前查看导航。"
    assert retained["days"][0]["items"][0] == draft["days"][0]["items"][0]
    assert data["rejected_revision_errors"]
    assert candidates.payloads[cid] == draft


@pytest.mark.asyncio
async def test_added_sight_survives_bad_activity_json_and_unapproved_rail(sample_itinerary, tmp_path):
    from agent.itinerary.experience import sight_count
    from agent.itinerary.repairs import AnswerCandidates

    draft = deepcopy(sample_itinerary)
    draft["days"].append({"date": "2026-10-02", "items": [{
        "title": "孤山", "kind": "attraction", "time_slot": "10:00-11:00", "duration_min": 60,
        "tips": "就近慢游，交通与开放待核验。", "source": {"kind": "inference"},
    }]})
    items = deepcopy(draft["days"][0]["items"])
    items.append({"title": "浙江省博物馆", "kind": "attraction", "time_slot": "14:00-15:00",
                  "duration_min": 60, "tips": "新增独立景点，坐标和开放待核验。", "source": {"kind": "inference"}})
    candidates = AnswerCandidates()
    cid = candidates.save("old", draft)
    candidates.restrict_repair(cid, [{"path": "/days/0/items"}, {"path": "/days/1/items"}, {"path": "/transport/0"}])
    trace = Trace(trace_dir=str(tmp_path))
    try:
        result = await _run_tool_calls(tool_call("mixed", "local__revise_answer", {
            "candidate_id": cid, "changes": [
                {"path": "/days/0/items", "value": items},
                {"path": "/days/1/items/0", "value": '{"title":"未闭合'},
                {"path": "/transport/0", "value": {"mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站",
                    "summary": "G100二等座100元", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "unapproved"}}},
            ],
        })["tool_calls"], build_test_registry(), trace, 1, RunGuard(), candidates=candidates,
            query="杭州两天，每天2至3个景点")
    finally:
        trace.close()
    data = json.loads(result[0]["content"])["data"]
    assert data["partial_revision_retained"]
    retained = candidates.payloads[data["candidate_id"]]
    assert sight_count(retained["days"][0]["items"]) == 2
    assert retained["days"][1] == draft["days"][1]
    assert retained["transport"] == draft["transport"]
    assert {error["path"] for error in data["rejected_revision_errors"]} == {"/days/1/items/0", "/transport/0"}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["local__submit_answer", "local__validate_itinerary"])
async def test_system_summary_and_default_lists_are_not_model_requirements(sample_itinerary, name):
    draft = deepcopy(sample_itinerary)
    for field in ("answer", "follow_up_questions", "unconfirmed"):
        draft.pop(field, None)
    before = deepcopy(draft)
    result = json.loads(await build_test_registry().execute(name, draft))
    assert result["ok"] is True, result
    data = result["data"]
    assert data.get("accepted", data.get("valid")) is True, data
    assert draft == before


@pytest.mark.asyncio
async def test_manual_transfer_failure_does_not_introduce_a_missing_answer_error(sample_itinerary, tmp_path):
    draft = deepcopy(sample_itinerary)
    draft.pop("answer")
    draft.pop("follow_up_questions", None)
    draft["transport"] = [{"status": "self_arranged", "mode": "transit", "from_name": "西湖",
        "to_name": "灵隐寺", "departure_window": "11:00-12:00", "source": {"kind": "inference"},
        "alternatives": [{"mode": "taxi", "from_name": "西湖", "to_name": "灵隐寺",
            "instruction": "具体费用和耗时请在下单前核验", "source": {"kind": "inference"}}]}]
    trace = Trace(trace_dir=str(tmp_path))
    try:
        messages = await _run_tool_calls(tool_call("draft", "local__submit_answer", draft)["tool_calls"],
            build_test_registry(), trace, 1, RunGuard())
    finally:
        trace.close()
    result = json.loads(messages[0]["content"])
    errors = result["data"]["field_errors"]
    assert not any(error["path"] == "/answer" for error in errors)
    # A self-arranged leg intentionally carries no route alternatives; the
    # remaining rejection must concern its unresolved schedule window.
    assert not any("alternatives" in error["message"] for error in errors)
    assert any(error["code"] == "self_arranged_window_conflict" for error in errors)


def test_repair_feedback_combines_rolled_back_draft_errors_with_latest_rejection():
    from agent.itinerary.repairs import RepairState

    state = RepairState()
    retained = {"path": "/transport/0/alternatives", "message": "必须为[]"}
    latest = {"path": "/days/0/items/0/duration_min", "message": "必须为整数"}
    state.rejected({"candidate_id": "draft", "revision_rolled_back": True,
        "field_errors": [latest], "rejected_revision_errors": [latest], "retained_candidate_errors": [retained]})
    assert state.errors[0] == latest
    assert retained in state.errors


def test_unverified_manual_steps_can_be_retained_as_pending_at_exhaustion():
    raw = _pending_local()
    raw.pop("answer", None)
    raw["transport"] = [{"mode": "transit", "status": "self_arranged", "from_name": "西湖",
        "to_name": "灵隐寺", "source": {"kind": "inference"}, "alternatives": [{"mode": "taxi",
            "from_name": "西湖", "to_name": "灵隐寺", "instruction": "实际交通请自行确认",
            "source": {"kind": "inference"}}]}]
    before = deepcopy(raw)
    result = apply_manual_transfer_fallback(raw, [])
    assert raw == before
    assert any(a.get("code") == "local_transfer_manual_arrangement" for a in result["advisories"])
    assert result["transport"][0]["status"] == "pending"
    assert result["transport"][0]["alternatives"]


def test_manual_fallback_preserves_measured_facts_when_correcting_an_invalid_status():
    raw = _pending_local()
    raw["transport"] = [{"mode": "transit", "status": "self_arranged", "from_name": "西湖",
        "to_name": "灵隐寺", "duration_min": 80, "fare_cny": 8,
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "measured"}}]
    result = apply_manual_transfer_fallback(raw, [])
    assert result["transport"][0]["status"] == "pending"
    assert result["transport"][0]["duration_min"] == 80
    assert result["transport"][0]["source"]["evidence_id"] == "measured"
    assert not any(a.get("code") == "local_transfer_manual_arrangement" for a in result["advisories"])


def test_summary_is_still_required_for_a_final_validation(sample_itinerary):
    sample_itinerary.pop("answer")
    assert any(error["path"] == "/answer" for error in check_itinerary(sample_itinerary)["field_errors"])


@pytest.mark.parametrize("failure", ["source", "source_kind", "transfer_status"])
def test_schema_feedback_describes_the_repair_type(sample_itinerary, failure):
    if failure == "source":
        sample_itinerary["transport"][0].pop("source")
        path, expected = "/transport/0/source", "object"
    elif failure == "source_kind":
        sample_itinerary["transport"][0]["source"] = {}
        path, expected = "/transport/0/source/kind", "tool | knowledge | inference"
    else:
        sample_itinerary["days"][0]["items"][0]["transfer_status"] = "verified"
        path, expected = "/days/0/items/0/transfer_status", "null | self_arranged"
    error = next(error for error in check_itinerary(sample_itinerary)["field_errors"] if error["path"] == path)
    assert error["expected_type"] == expected
    if failure == "source":
        assert error["example"] == {"kind": "inference"}
        assert "kind" in error["message"]


@pytest.mark.asyncio
async def test_lock_feedback_survives_tool_envelope_and_safe_next_patch_succeeds(sample_itinerary, tmp_path):
    from agent.itinerary.repairs import AnswerCandidates

    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"][0]["fixed_time"] = True
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", draft)
    candidates.restrict_repair(candidate_id, [{"path": "/days/0/items"}, {"path": "/transport/0/summary"}])
    items = deepcopy(draft["days"][0]["items"])
    items[0]["time_slot"] = "10:30-12:30"
    trace = Trace(trace_dir=str(tmp_path))
    try:
        rejected = await _run_tool_calls(tool_call("bad", "local__revise_answer", {
            "candidate_id": candidate_id, "changes": [{"path": "/days/0/items", "value": items}],
        })["tool_calls"], build_test_registry(), trace, 2, RunGuard(), candidates=candidates)
        data = json.loads(rejected[0]["content"])["data"]
        assert data["revision_rolled_back"]
        assert any(error.get("path") == "/days/0/items/0/time_slot" and error.get("expected") == "09:30-11:30"
                   for error in data["rejected_revision_errors"])
        assert candidates.payloads[candidate_id] == draft
        accepted = await _run_tool_calls(tool_call("good", "local__revise_answer", {
            "candidate_id": candidate_id,
            "changes": [{"path": "/transport/0/summary", "value": "按实时导航选择道路，到湖滨安全落客点下车。"}],
        })["tool_calls"], build_test_registry(), trace, 3, RunGuard(), candidates=candidates)
        assert json.loads(accepted[0]["content"])["data"]["accepted"] is True
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_submission_reconciles_proven_rail_math_before_reporting_formula_errors():
    from agent.itinerary.validation import active_validation_messages
    from tests.itinerary.test_budget_disclosure import _budget_case, _rail_evidence

    draft = _budget_case()
    messages = _rail_evidence(draft)
    line = draft.budget_estimate.breakdown[0]
    line.amount_cny, line.unit_price_cny, line.quantity = 160, 40, 2
    token = active_validation_messages.set(messages)
    try:
        envelope = json.loads(await build_test_registry().execute("local__submit_answer", draft.model_dump(mode="json")))
    finally:
        active_validation_messages.reset(token)
    assert envelope["ok"]
    assert not any("budget_formula_mismatch" in issue for issue in envelope["data"].get("issues", []))
