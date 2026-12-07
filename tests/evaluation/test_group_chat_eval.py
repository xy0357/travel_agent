"""Tests for the 4-category multi-turn group-chat evaluation suite and gate integration."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from scripts.evaluation import evaluate_group_chat, gate


@pytest.mark.asyncio
async def test_group_chat_multiturn_eval_passes_all_four_categories(tmp_path):
    report = await evaluate_group_chat.run_group_chat_evaluation()

    assert report["total_cases"] == 14
    assert report["passed_cases"] == 14
    assert report["pass_rate"] == 1.0
    assert report["format_pass_rate"] == 1.0
    assert report["retry_convergence_rate"] == 1.0
    assert report["tool_reuse_rate"] >= 0.85

    for cat in evaluate_group_chat.REQUIRED_CATEGORIES:
        cat_stats = report["by_category"][cat]
        assert cat_stats["count"] >= (1 if cat == "background_enrichment_fusion_retry" else 2)
        assert cat_stats["pass_rate"] == 1.0

    staged = report["staged_comparison"]
    assert staged["staged_on"]["format_pass_rate"] == 1.0
    assert staged["staged_on"]["retry_convergence_rate"] > staged["staged_off"]["retry_convergence_rate"]
    assert staged["staged_on"]["tool_reuse_rate"] >= staged["staged_off"]["tool_reuse_rate"]

    baseline = json.loads(evaluate_group_chat.DEFAULT_BASELINE.read_text(encoding="utf-8"))
    assert evaluate_group_chat.group_chat_gate_failures(report, baseline) == []

    regressed = deepcopy(report)
    regressed["pass_rate"] = 0.70
    regressed["tool_reuse_rate"] = 0.50
    regressed["by_category"].pop("direct_mention_then_adopt")
    failures = evaluate_group_chat.group_chat_gate_failures(regressed, baseline)
    assert any("direct_mention_then_adopt" in item for item in failures)
    assert any("pass_rate" in item for item in failures)
    assert any("tool_reuse_rate" in item for item in failures)


def test_unified_gate_include_group_chat_succeeds(tmp_path):
    baseline = {
        "metrics": {
            "task_success_rate": 0.95,
            "avg_steps": 2.0,
            "avg_tool_calls": 2.0,
            "hallucination_rate": 0.0,
            "avg_tokens_per_success": 100.0,
            "avg_cost_cny_per_success": 0.0,
            "by_category": {},
        },
        "thresholds": {"hallucination_rate_max": 0.0},
    }
    baseline_path = tmp_path / "baseline.json"
    report_path = tmp_path / "report.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    report_path.write_text(json.dumps(baseline["metrics"]), encoding="utf-8")

    rc = gate.main(
        [
            "--baseline",
            str(baseline_path),
            "--report",
            str(report_path),
            "--include-group-chat",
        ]
    )
    assert rc == 0
