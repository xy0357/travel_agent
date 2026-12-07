"""Disclosed planning limits remain deliverable; fact and schedule errors do not."""

from copy import deepcopy

import pytest

from agent.runtime import orchestrator
from agent.runtime.finalization import _finish
from agent.runtime.trace import Trace, replay


@pytest.fixture
def disclosed_itinerary(sample_itinerary):
    payload = deepcopy(sample_itinerary)
    payload["request_summary"]["budget_cny"] = 5000
    payload["budget_estimate"] = {"total_cny": 5066, "breakdown": [{"item": "餐饮", "amount_cny": 5066}]}
    payload["advisories"] = [
        {"code": "budget_exceeded", "actual": 5066, "expected": 5000, "excess": 66,
         "message": "参考开销5066元，预算5000元，超出66元。"},
        {"code": "budget_line_provenance", "item": "餐饮", "amount_cny": 5066,
         "status": "planning_estimate", "calculation": "全程餐饮规划估算，尚无商户报价。", "sources": []},
    ]
    payload["walking_coverage"] = [{"date": "2026-11-21", "day_index": 0, "limit_m": 4000,
                                     "known_distance_m": 4400, "status": "exceeded", "missing_segment_ids": ["station"]}]
    payload["unconfirmed"] = [
        "参考开销估算超出预算上限 66 元；预算5000元，估算5066元。",
        "步行上限已超出：2026-11-21已核验至少4.4公里，超过每日建议4公里至少0.4公里。",
        "步行上限待核验：2026-11-21每日上限4公里，已知至少4.4公里；缺少：车站内部步行距离。",
    ]
    return payload


@pytest.mark.parametrize("issue", ["budget_exceeded: 5066 > 5000",
                                  "constraint_exceeded: walking_limit", "constraint_unverified: walking_limit"])
def test_disclosed_limit_keeps_submission_with_pending_evidence(tmp_path, disclosed_itinerary, issue):
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, [{"role": "user", "content": "杭州"}], "方案与费用说明", "submitted",
                     itinerary_raw=disclosed_itinerary, issues=[issue])
    event = next(e for e in replay(trace.path) if e["event"] == "output_validated")
    assert result["status"] == "submitted"
    assert result["issues"] == [issue]
    assert event["schema_ok"] is True
    assert event["evidence_status"] == "pending"
    assert event["warnings"] == [issue]


@pytest.mark.parametrize("missing", ["cost_sources", "overage", "walking_distance", "walking_gaps"])
def test_unexplained_limits_still_require_disclosure(tmp_path, disclosed_itinerary, missing):
    if missing == "cost_sources":
        disclosed_itinerary["advisories"] = disclosed_itinerary["advisories"][:1]
    elif missing == "overage":
        disclosed_itinerary["advisories"][0]["actual"] = 4999
    else:
        prefix = "步行上限已超出：" if missing == "walking_distance" else "步行上限待核验："
        disclosed_itinerary["unconfirmed"] = [n for n in disclosed_itinerary["unconfirmed"] if not n.startswith(prefix)]
    issue = "budget_exceeded: 5066 > 5000" if missing in {"cost_sources", "overage"} else "constraint_unverified: walking_limit"
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, [{"role": "user", "content": "杭州"}], "说明不足", "submitted",
                     itinerary_raw=disclosed_itinerary, issues=[issue])
    assert result["status"] == "failed"


def test_real_route_error_still_blocks_disclosed_limits(tmp_path, disclosed_itinerary):
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, [{"role": "user", "content": "杭州"}], "部分方案", "submitted",
                     itinerary_raw=disclosed_itinerary, issues=["budget_exceeded: 66", "route_fact_unverified: transport[0]"])
    assert result["status"] == "failed"


def test_final_evidence_dispatch_does_not_repair_disclosed_walking(disclosed_itinerary):
    errors = orchestrator._final_evidence_repair_errors(
        ["constraint_unverified: walking_limit", "route_coverage: route missing"],
        {"field_errors": [], "itinerary": disclosed_itinerary},
    )
    assert [e["code"] for e in errors] == ["route_coverage"]


def test_confirmed_overage_on_an_explicit_walking_limit_gets_a_day_level_repair(disclosed_itinerary):
    disclosed_itinerary["walking_coverage"][0]["segments"] = [
        {"from_name": "孤山", "to_name": "西湖", "scope": "transfer", "status": "verified",
         "distance_m": 900, "evidence_id": "near"},
        {"from_name": "三潭印月", "to_name": "花港观鱼", "scope": "transfer", "status": "verified",
         "distance_m": 3500, "evidence_id": "long"},
        {"from_name": "北山街", "to_name": "杭州东站", "scope": "transfer", "status": "pending",
         "distance_m": None},
    ]
    errors = orchestrator._final_evidence_repair_errors(
        ["constraint_exceeded: walking_limit", "constraint_unverified: walking_limit"],
        {"field_errors": [], "itinerary": disclosed_itinerary},
        query="每天步行不超过4公里。",
    )
    assert [(error["code"], error["path"]) for error in errors] == [
        ("constraint_exceeded", "/days/0/items"),
    ]
    assert errors[0]["actual"] == 4400 and errors[0]["expected"] == 4000
    assert [(segment["from_name"], segment["to_name"], segment["distance_m"], segment["evidence_id"])
            for segment in errors[0]["walking_segments"]] == [
        ("三潭印月", "花港观鱼", 3500, "long"),
        ("孤山", "西湖", 900, "near"),
    ]


def test_quality_grade_accepts_disclosed_excess_but_other_constraint_violations_remain_errors():
    from scripts.evaluation.evaluate_travel_prompts import (
        GRADE_DELIVERABLE,
        GRADE_REJECTED,
        quality_grade,
    )
    from tests.evaluation.test_quality_grades import _entry

    entry = _entry(classification="partial_verified", content={
        "constraint_exceeded_count": 1, "disclosed_constraint_exceeded_count": 1,
    })
    assert quality_grade(entry) == GRADE_DELIVERABLE
    entry["quality"]["content"]["constraint_exceeded_count"] = 2
    assert quality_grade(entry) == GRADE_REJECTED


@pytest.mark.parametrize("disclosed", [False, True])
def test_quality_grade_requires_budget_overage_disclosure(disclosed):
    from scripts.evaluation.evaluate_travel_prompts import (
        GRADE_DELIVERABLE,
        GRADE_REJECTED,
        quality_grade,
        quality_grade_reason,
    )
    from tests.evaluation.test_quality_grades import _entry

    entry = _entry(classification="partial_verified", content={
        "budget_overage_cny": 200, "budget_overage_disclosed": disclosed,
    })
    assert quality_grade(entry) == (GRADE_DELIVERABLE if disclosed else GRADE_REJECTED)
    assert quality_grade_reason(entry) == ("" if disclosed else "预算超额尚未完整说明")


def test_rest_repair_guides_all_providers_to_use_arranged_time_windows(tmp_path, disclosed_itinerary):
    import json

    from agent.itinerary.repairs import AnswerCandidates, RepairState

    disclosed_itinerary["transport"] = [{
        "status": "self_arranged", "mode": "self_arranged", "day_index": 0,
        "from_name": "湖滨", "to_name": "孤山", "departure_window": "12:00-12:30",
        "summary": "自行衔接", "source": {"kind": "inference"},
    }]
    candidates, repair = AnswerCandidates(), RepairState()
    candidate_id = candidates.save("rest", disclosed_itinerary)
    errors = [{"code": "missing_requested_rest", "path": "/days/0/items",
               "related_paths": ["/transport/0/departure_window"], "message": "补足午休"}]
    candidates.restrict_repair(candidate_id, errors)
    repair.rejected({"candidate_id": candidate_id, "field_errors": errors})
    context = []
    trace = Trace(trace_dir=str(tmp_path))
    try:
        orchestrator._append_repair_prompt(context, repair, candidates, trace)
        task = json.loads(context[-1]["content"].split("\n", 1)[1])
        guidance = " ".join(task.get("repair_guidance") or [])
        assert "HH:MM-HH:MM" in guidance
        assert "不代表实测耗时" in guidance
    finally:
        trace.close()
