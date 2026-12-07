"""A planned handoff must never inflate the count of verified routes."""

from agent.itinerary.routes import _verify_route_coverage
from agent.itinerary.schedule import required_transport
from agent.schemas import Itinerary
from scripts.evaluation.evaluate_travel_prompts import quality_report
from tests.itinerary.test_route_schedule import _planned


def test_self_arranged_is_counted_separately_and_cannot_be_complete_verified():
    raw = _planned(next_start="11:00-12:00")
    raw["transport"] = []
    itinerary = Itinerary.model_validate(raw)
    itinerary.transport_coverage = required_transport(itinerary)
    issues = []
    _verify_route_coverage(itinerary, [], issues, [])
    quality = quality_report(
        {"status": "submitted", "itinerary": itinerary.model_dump(mode="json"), "issues": issues}, {},
        [{"event": "output_validated", "schema_ok": True, "issues": [], "evidence_status": "pending"}],
        messages=[],
    )
    assert quality["content"]["transport_legs_self_arranged"] == 1
    assert quality["content"]["transport_rebuilt_edges_verified"] == 0
    assert quality["content"]["transport_coverage_closed"] is False
    assert quality["classification"] == "partial_verified"


def test_manual_local_pending_is_deliverable_but_not_factually_complete():
    from scripts.evaluation.evaluate_travel_prompts import (
        GRADE_DELIVERABLE,
        quality_grade,
    )
    from tests.itinerary.test_manual_transfer_fallback import _fallback, _pending_local

    itinerary = _fallback(_pending_local())
    itinerary["days"][0]["items"].extend([
        {"title": "午餐", "kind": "meal", "time_slot": "12:00-12:40", "duration_min": 40,
         "tips": "就近用餐，价格待确认。", "source": {"kind": "inference"}},
    ])
    quality = quality_report(
        {"status": "submitted", "itinerary": itinerary, "issues": [
            "route_coverage: 第1天缺少已核验路线 西湖→灵隐寺",
        ]}, {}, [{"event": "output_validated", "schema_ok": True, "issues": [], "evidence_status": "pending"}],
        messages=[],
    )
    assert quality["content"]["transport_legs_manual_arrangement"] == 1
    assert quality["content"]["transport_delivery_ready"] is True
    assert quality["content"]["transport_coverage_closed"] is False
    assert quality["classification"] == "partial_verified"
    assert quality_grade({"status": "submitted", "quality": quality}) == GRADE_DELIVERABLE


def test_undisclosed_pending_local_transfer_cannot_pass_delivery_grade():
    from scripts.evaluation.evaluate_travel_prompts import GRADE_REJECTED, quality_grade
    from tests.evaluation.test_quality_grades import _entry

    entry = _entry(classification="partial_verified", content={"transport_delivery_ready": False})
    assert quality_grade(entry) == GRADE_REJECTED


def test_known_schedule_conflicts_cannot_hide_behind_manual_local_disclosure():
    from scripts.evaluation.evaluate_travel_prompts import GRADE_REJECTED, quality_grade
    from tests.evaluation.test_quality_grades import _entry

    entry = _entry(classification="partial_verified", content={
        "transport_delivery_ready": True, "transport_legs_manual_arrangement": 1,
        "route_schedule_conflict_count": 1,
    })
    assert quality_grade(entry) == GRADE_REJECTED


def test_pending_intercity_facts_cannot_use_local_manual_delivery_exemption():
    from scripts.evaluation.evaluate_travel_prompts import GRADE_REJECTED, quality_grade
    from tests.evaluation.test_quality_grades import _entry

    entry = _entry(classification="partial_verified", content={
        "transport_delivery_ready": True, "transport_legs_manual_arrangement": 1,
        "intercity_pending": 1,
    })
    assert quality_grade(entry) == GRADE_REJECTED


def test_rail_fact_errors_block_delivery_even_if_intercity_ledger_is_missing():
    from scripts.evaluation.evaluate_travel_prompts import GRADE_REJECTED, quality_grade
    from tests.evaluation.test_quality_grades import _entry

    entry = _entry(classification="partial_verified", content={
        "transport_delivery_ready": True, "transport_legs_manual_arrangement": 1,
        "rail_fact_issue_count": 1,
    })
    assert quality_grade(entry) == GRADE_REJECTED
