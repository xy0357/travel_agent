"""Manual handoffs can finish delivery while factual evidence stays pending."""

import pytest

from agent.runtime.finalization import _finish
from agent.runtime.trace import Trace, replay
from tests.itinerary.test_manual_transfer_fallback import _fallback, _pending_local


@pytest.mark.parametrize("issues", [[], ["route_coverage: 第1天缺少已核验路线 西湖→灵隐寺"]])
def test_manual_pending_transfer_never_reports_complete_evidence(tmp_path, issues):
    itinerary = _fallback(_pending_local())
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, [], "明确本地接驳自行安排", "submitted", itinerary_raw=itinerary, issues=issues)
    validation = next(event for event in replay(trace.path) if event["event"] == "output_validated")
    assert result["status"] == "submitted"
    assert validation["schema_ok"] is True
    assert validation["evidence_status"] == "pending"
    assert validation["manual_transfers_pending"] == 1
    assert result["issues"] == issues


@pytest.mark.parametrize("issue", ["schedule_conflict: 回站时间已晚于真实班次",
                                  "hallucination_suspect: transport[0] fabricated",
                                  "rail_fact_unverified: transport[0]",
                                  "route_coverage: 第2天缺少已核验路线 西湖→灵隐寺"])
def test_manual_pending_does_not_override_blocking_final_issues(tmp_path, issue):
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, [], "部分安排", "submitted", itinerary_raw=_fallback(_pending_local()), issues=[issue])
    assert result["status"] == "failed"
