"""Related domain regressions with shared imports and explicit fixtures."""

import json
from copy import deepcopy

from scripts.evaluation import gate
from scripts.evaluation.evaluate_travel_prompts import quality_gate_pass


def _metrics() -> dict:
    return {
        "task_success_rate": 0.95,
        "avg_steps": 2.0,
        "avg_tool_calls": 2.0,
        "hallucination_rate": 0.0,
        "avg_tokens_per_success": 100.0,
        "avg_cost_cny_per_success": 0.0,
        "by_category": {},
    }


def _baseline() -> dict:
    return {"metrics": _metrics(), "thresholds": {"hallucination_rate_max": 0.0}}


def test_gate_accepts_non_regressing_report():
    assert gate.gate_failures(_metrics(), _baseline()) == []


def test_gate_rejects_success_step_and_hallucination_regressions():
    report = deepcopy(_metrics())
    report["task_success_rate"] = 0.92
    report["avg_steps"] = 2.6
    report["hallucination_rate"] = 0.01

    failures = gate.gate_failures(report, _baseline())

    assert len(failures) == 3
    assert any("task_success_rate" in failure for failure in failures)
    assert any("avg_steps" in failure for failure in failures)
    assert any("hallucination_rate" in failure for failure in failures)


def test_gate_cli_returns_nonzero_for_regressions(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    report_path = tmp_path / "report.json"
    baseline_path.write_text(json.dumps(_baseline()), encoding="utf-8")
    report = _metrics()
    report["task_success_rate"] = 0.90
    report_path.write_text(json.dumps(report), encoding="utf-8")

    assert (
        gate.main(["--baseline", str(baseline_path), "--report", str(report_path)])
        == 1
    )


def _entry(**overrides):
    content = {
        "final_output_validated": True,
        "unsupported_tool_claims": 0,
        "requested_places_required": 2,
        "requested_places_resolved": 2,
        "requested_places_pending": 0,
        "budget_breakdown_valid": True,
        "constraint_issue_count": 0,
    }
    content.update(overrides.pop("content", {}))
    entry = {
        "failures": [],
        "failure_count": 0,
        "source_snapshot_valid": True,
        "expected": overrides.pop("expected", {}),
        "quality": {
            "flow": {"flow_passed": True},
            "classification": overrides.pop("classification", "complete_verified"),
            "content": content,
        },
    }
    entry.update(overrides)
    return entry


def test_complete_verified_passes():
    assert quality_gate_pass(_entry())


def test_partial_verified_passes_when_it_is_honest():
    # 证据没查全但如实标注，属于可交付：这是把 gate 从"必须全绿"放宽的核心。
    assert quality_gate_pass(_entry(classification="partial_verified"))


def test_unsupported_tool_claims_fail_even_if_partial():
    assert not quality_gate_pass(
        _entry(classification="partial_verified", content={"unsupported_tool_claims": 6})
    )


def test_missing_requested_place_fails():
    assert not quality_gate_pass(
        _entry(classification="partial_verified",
               content={"requested_places_resolved": 1, "requested_places_pending": 1})
    )


def test_pending_requested_place_fails_even_when_count_matches():
    assert not quality_gate_pass(
        _entry(classification="partial_verified", content={"requested_places_pending": 1})
    )


def test_budget_breakdown_must_reconcile():
    assert not quality_gate_pass(
        _entry(classification="partial_verified", content={"budget_breakdown_valid": False})
    )


def test_user_constraint_violation_fails():
    assert not quality_gate_pass(
        _entry(classification="partial_verified", content={"constraint_issue_count": 1})
    )


def test_loop_detected_never_passes():
    assert not quality_gate_pass(_entry(classification="loop_detected"))


def test_failed_run_never_passes():
    # 工具抖动本身不再一票否决（交给 classification 判定）；分类为 failed 或断言失败仍拒。
    assert not quality_gate_pass(_entry(classification="failed"))
    assert not quality_gate_pass(_entry(failures=["check_turn 违规"]))


def test_recovered_after_guard_passes_when_content_is_honest():
    # 守卫中断后恢复出有界产出、内容全达标、失败已如实标注：属于可交付。
    assert quality_gate_pass(_entry(classification="recovered_after_guard"))


def test_clarification_turn_requires_needs_information():
    assert quality_gate_pass(_entry(expected={"clarify": True}, classification="needs_information"))
    assert not quality_gate_pass(_entry(expected={"clarify": True}, classification="partial_verified"))
