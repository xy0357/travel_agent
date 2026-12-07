"""验收分级：complete 是目标，deliverable 是交付线，rejected 是缺陷。

只报一个布尔会把"证据没查全但如实标注"和"造假/漏点名地点"混成同一件事，
缺口也就没法分类排期。
"""

import pytest

from scripts.evaluation.evaluate_travel_prompts import (
    GRADE_COMPLETE,
    GRADE_DELIVERABLE,
    GRADE_PROVIDER_UNAVAILABLE,
    GRADE_REJECTED,
    quality_gate_pass,
    quality_grade,
    quality_grade_reason,
)


def _entry(**overrides):
    content = {
        "final_output_validated": True,
        "unsupported_tool_claims": 0,
        "requested_places_required": 2,
        "requested_places_resolved": 2,
        "requested_places_pending": 0,
        "budget_breakdown_valid": True,
        "constraint_exceeded_count": 0,
        "constraint_issue_count": 0,
    }
    content.update(overrides.pop("content", {}))
    entry = {
        "failures": [],
        "failure_count": 0,
        "source_snapshot_valid": True,
        "expected": overrides.pop("expected", {}),
        "quality": {
            "flow": {"flow_passed": overrides.pop("flow_passed", True)},
            "classification": overrides.pop("classification", "complete_verified"),
            "content": content,
        },
    }
    entry.update(overrides)
    return entry


def test_complete_verified_is_complete_grade():
    assert quality_grade(_entry()) == GRADE_COMPLETE
    assert quality_grade_reason(_entry()) == ""


@pytest.mark.parametrize("classification", ["complete_verified", "partial_verified", "recovered_after_guard"])
@pytest.mark.parametrize("validation", [None, False, "not_assessed"])
def test_unvalidated_history_is_rejected_without_inventing_a_pass(classification, validation):
    entry = _entry(classification=classification, content={"final_output_validated": validation})
    if validation is None:
        entry["quality"]["content"].pop("final_output_validated")

    assert quality_grade(entry) == GRADE_REJECTED
    assert "最终输出校验未通过" in quality_grade_reason(entry)


def test_partial_verified_is_deliverable_not_a_defect():
    assert quality_grade(_entry(classification="partial_verified")) == GRADE_DELIVERABLE


def test_unpriced_budget_line_is_deliverable_but_not_complete():
    entry = _entry(content={"budget_unpriced_count": 1})

    assert quality_grade(entry) == GRADE_DELIVERABLE


def test_tool_jitter_alone_does_not_reject():
    # flow_passed=False 常来自一次外部工具失败；内容达标时不应算缺陷。
    assert quality_grade(
        _entry(classification="partial_verified", flow_passed=False)
    ) == GRADE_DELIVERABLE


def test_missing_requested_place_is_rejected_with_reason():
    entry = _entry(classification="partial_verified", content={"requested_places_resolved": 1})
    assert quality_grade(entry) == GRADE_REJECTED
    assert "点名地点" in quality_grade_reason(entry)


def test_unsupported_tool_claims_are_rejected_with_reason():
    entry = _entry(classification="partial_verified", content={"unsupported_tool_claims": 2})
    assert quality_grade(entry) == GRADE_REJECTED
    assert "无依据声明" in quality_grade_reason(entry)


def test_constraint_violation_is_rejected_but_unverified_is_not():
    violated = _entry(classification="partial_verified", content={"constraint_exceeded_count": 1})
    assert quality_grade(violated) == GRADE_REJECTED
    unverified = _entry(
        classification="partial_verified",
        content={"constraint_exceeded_count": 0, "constraint_issue_count": 1},
    )
    assert quality_grade(unverified) == GRADE_DELIVERABLE


def test_failed_and_loop_are_rejected():
    for classification in ("failed", "loop_detected"):
        assert quality_grade(_entry(classification=classification)) == GRADE_REJECTED


def test_upstream_model_service_failure_is_separate_from_business_rejection():
    entry = _entry(classification="provider_unavailable")
    entry["status"] = "failed"
    entry["quality"]["diagnostics"] = {"provider_failure": {"http_status": 503}}

    assert quality_grade(entry) == GRADE_PROVIDER_UNAVAILABLE
    assert not quality_gate_pass(entry)
    assert "上游模型服务不可用" in quality_grade_reason(entry)


def test_clarification_turn_is_deliverable_only_when_it_asks():
    assert quality_grade(
        _entry(expected={"clarify": True}, classification="needs_information")
    ) == GRADE_DELIVERABLE
    assert quality_grade(
        _entry(expected={"clarify": True}, classification="partial_verified")
    ) == GRADE_REJECTED
