"""A terminal status cannot contradict final validation."""

import json

import pytest

from agent.runtime.finalization import _finish
from agent.runtime.trace import Trace, replay


@pytest.mark.parametrize("end_fields", [None, {"status": "submitted", "stop_reason": "done", "steps": 2}])
def test_invalid_final_output_cannot_report_submitted(tmp_path, sample_itinerary, end_fields):
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, [{"role": "user", "content": "杭州一日游"}], "部分行程", "submitted",
                     itinerary_raw=sample_itinerary, issues=["route_coverage: unresolved"],
                     run_end_fields=end_fields)
    events = replay(trace.path)
    validation = next(row for row in events if row["event"] == "output_validated")
    end = next(row for row in events if row["event"] == "run_end")
    assert validation["schema_ok"] is False
    assert result["status"] == end["status"] == "failed"
    assert end["stop_reason"] != "done"
    assert end["next_step"]
    assert result["itinerary"] == sample_itinerary


def test_empty_model_response_is_failure_not_finished(tmp_path):
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, [{"role": "user", "content": "杭州一日游"}], "", "finished")
    assert result["status"] == "failed"
    assert result["answer"]
    end = next(row for row in replay(trace.path) if row["event"] == "run_end")
    assert end["status"] == "failed"
    assert end["stop_reason"] == "empty_response"


def test_self_arranged_transfer_is_deliverable_without_claiming_full_evidence(tmp_path, sample_itinerary):
    sample_itinerary["transport_coverage"] = [{
        "id": "local-window", "day_index": 0, "from_name": "湖滨区域", "to_name": "杭州东站",
        "kind": "departure", "status": "self_arranged", "departure_window": "17:00-17:50",
        "arrival_deadline": "17:50", "evidence_id": None,
    }]
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, [{"role": "user", "content": "杭州"}], "自行衔接", "submitted",
                     itinerary_raw=sample_itinerary, issues=[])
    validation = next(e for e in replay(trace.path) if e["event"] == "output_validated")
    assert result["status"] == "submitted"
    assert validation["schema_ok"] is True
    assert validation["evidence_status"] == "pending"
    assert validation["self_arranged_transfers"] == 1


@pytest.mark.parametrize("gap", ["pending", "deferred", "map"])
def test_delivery_success_does_not_mark_pending_coverage_as_fully_verified(tmp_path, sample_itinerary, gap):
    sample_itinerary["map_pending"] = ["人民公园"] if gap == "map" else []
    sample_itinerary["transport_coverage"] = [] if gap == "map" else [{
        "id": "pending-local", "day_index": 0, "from_name": "公园", "to_name": "车站", "status": gap,
    }]
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, [{"role": "user", "content": "杭州"}], "行程已生成", "submitted",
                     itinerary_raw=sample_itinerary, issues=[])
    validation = next(e for e in replay(trace.path) if e["event"] == "output_validated")
    assert result["status"] == "submitted"
    assert validation["schema_ok"] is True
    assert validation["evidence_status"] == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("proven", [True, False])
async def test_recovery_end_refreshes_old_errors_against_the_retained_candidate(tmp_path, monkeypatch, proven):
    from agent.integrations.registry import build_test_registry
    from agent.itinerary.repairs import AnswerCandidates, RepairState
    from agent.runtime import orchestrator
    from agent.runtime.guard import RunGuard
    from tests.itinerary.test_verification_issue_refresh import scheduled_rail

    itinerary, messages = scheduled_rail()
    old = "rail_fact_unverified: days[0].items[0]"
    if not proven:
        itinerary.days[0].items[0].tips = "G9999次，二等座156元/人。"
    current = itinerary.model_dump(mode="json")
    registry = build_test_registry()
    # Isolate the final snapshot contract from unrelated map and meal checks.
    monkeypatch.setattr(orchestrator, "finalize_output", lambda *a, **kw: (current, [] if proven else [old]))
    monkeypatch.setattr("agent.itinerary.validation.check_itinerary", lambda *a, **kw: {"valid": True, "issues": []})
    candidates, repair, guard = AnswerCandidates(), RepairState(), RunGuard()
    repair.candidate_id = candidates.save("current", current)
    repair.candidate_issues = [old]
    guard.recovery.attempts = guard.recovery.limit
    trace = Trace(trace_dir=str(tmp_path))
    result = await orchestrator._finish_repair_limit(
        query="重庆到成都", messages=messages, candidates=candidates, repair=repair,
        registry=registry, trace=trace, guard=guard, step=4,
        plan=None, memory_run=None, provider=object(),
    )
    assert result["status"] == ("submitted" if proven else "failed")
    assert (old in result["issues"]) is not proven


@pytest.mark.asyncio
async def test_repeated_transfer_window_conflict_is_handed_off_before_recovery_budget_is_empty(
    tmp_path, monkeypatch,
):
    from copy import deepcopy

    from agent.integrations.registry import build_test_registry
    from agent.itinerary.repairs import AnswerCandidates, RepairState
    from agent.runtime import orchestrator
    from agent.runtime.guard import RunGuard
    from tests.itinerary.test_self_arranged_transfers import _close, _local

    itinerary, _ = _close(_local())
    current = itinerary.model_dump(mode="json")
    current["answer"] = "杭州行程"
    current["transport"][0]["departure_window"] = "08:00-09:00"
    candidates, repair, guard = AnswerCandidates(), RepairState(max_attempts=3), RunGuard()
    candidate_id = candidates.save("current", current)
    error = {"code": "self_arranged_window_conflict", "path": "/transport/0/departure_window"}
    for _ in range(3):
        repair.rejected({"candidate_id": candidate_id, "field_errors": [error]})
    repair.attempts = 3
    guard.recovery.attempts = 3
    monkeypatch.setattr(orchestrator, "finalize_output", lambda raw, *_args, **_kwargs: (deepcopy(raw), []))

    def check(payload, **_kwargs):
        conflict = any(
            isinstance(leg, dict) and leg.get("status") == "self_arranged"
            and leg.get("departure_window") == "08:00-09:00"
            for leg in payload.get("transport") or []
        )
        return {"valid": not conflict, "field_errors": [error] if conflict else [], "issues": []}

    monkeypatch.setattr("agent.itinerary.validation.check_itinerary", check)
    result = await orchestrator._finish_repair_limit(
        query="杭州游览", messages=[{"role": "user", "content": "杭州游览"}],
        candidates=candidates, repair=repair, registry=build_test_registry(),
        trace=Trace(trace_dir=str(tmp_path)), guard=guard, step=3,
        plan=None, memory_run=None, provider=type("Cloud", (), {"name": "cloud"})(),
    )

    assert result["status"] == "submitted"
    assert result["itinerary"]["transport"][0]["status"] == "pending"
    assert result["itinerary"]["transport"][0]["departure_window"] is None
    assert guard.recovery.attempts == 3


@pytest.mark.asyncio
async def test_recovery_keeps_draft_but_fails_when_a_required_daily_sight_cap_still_fails(tmp_path):
    from agent.integrations.registry import build_test_registry
    from agent.itinerary.pipeline import finalize_output
    from agent.itinerary.repairs import AnswerCandidates, RepairState
    from agent.itinerary.validation import check_itinerary
    from agent.runtime.guard import RunGuard
    from agent.runtime.orchestrator import _finish_repair_limit
    from tests.conftest import tool_call
    from tests.itinerary.test_sight_count_repairs import _payload, _sight

    query = "杭州，每天只安排2至3个景点。"
    messages = [
        {"role": "user", "content": query},
        tool_call("park", "data__amap_geocode", {"address": "西湖", "city": "杭州"}),
        {"role": "tool", "tool_call_id": "park", "content": json.dumps({
            "ok": True, "tool": "data__amap_geocode", "data": [{
                "name": "西湖", "formatted_address": "杭州市西湖", "location": "120.142,30.253", "level": "兴趣点",
            }],
        }, ensure_ascii=False)},
    ]
    raw = _payload([
        _sight("西湖", "09:00-10:00"), _sight("孤山", "10:00-11:00"),
        _sight("午餐", "12:00-13:00", kind="meal"), _sight("曲院风荷", "13:00-14:00"),
        _sight("郭庄", "14:00-15:00"),
    ])
    raw["request_summary"]["origin"] = None
    draft, _ = finalize_output(raw, messages, render_answer=True)
    checked = check_itinerary(draft, query=query, messages=messages, require_experience=True)
    assert [error["code"] for error in checked["field_errors"]] == ["daily_sight_count"]
    candidates, repair, guard = AnswerCandidates(), RepairState(), RunGuard()
    candidate_id = candidates.save("draft", draft)
    repair.rejected({"candidate_id": candidate_id, "field_errors": checked["field_errors"]})
    trace = Trace(trace_dir=str(tmp_path))

    result = await _finish_repair_limit(
        query=query, messages=messages, candidates=candidates, repair=repair,
        registry=build_test_registry(), trace=trace, guard=guard, step=3,
        plan=None, memory_run=None, provider=object(),
    )

    assert result["status"] == "failed"
    assert result["itinerary"]["days"] == draft["days"]
    validation = next(row for row in replay(trace.path) if row["event"] == "output_validated")
    assert validation["schema_ok"] is False
    assert any(issue.startswith("daily_sight_count:") for issue in validation["issues"])
