"""Related domain regressions with shared imports and explicit fixtures."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from agent.itinerary.pipeline import _current_source_issues, finalize_output
from agent.itinerary.validation import time_range
from agent.schemas import Itinerary
from scripts.evaluation.evaluate_travel_prompts import quality_report

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "golden_itineraries.json"
BASELINE_FILE = Path(__file__).resolve().parents[1] / "fixtures" / "golden_baseline.json"
RECORDS = json.loads(FIXTURE.read_text(encoding="utf-8"))

# 每条历史行程当前的违规数（历史遗留）。新增违规立即变红；减少则自动通过。
BASELINE = json.loads(BASELINE_FILE.read_text(encoding="utf-8"))


def _items(itinerary):
    for day_index, day in enumerate(itinerary.get("days") or []):
        for item_index, item in enumerate(day.get("items") or []):
            if isinstance(item, dict):
                yield day_index, item_index, item


def _overlaps(itinerary):
    found = []
    for day_index, day in enumerate(itinerary.get("days") or []):
        intervals = []
        for item_index, item in enumerate(day.get("items") or []):
            if not isinstance(item, dict):
                continue
            window = time_range(str(item.get("time_slot") or ""))
            if window:
                intervals.append((window[0], window[1], item_index))
        intervals.sort()
        previous = None
        for start, end, item_index in intervals:
            if previous and start < previous[1]:
                found.append((day_index, item_index, previous[2]))
            if previous is None or end > previous[1]:
                previous = (start, end, item_index)
    return found


def _budget_mismatch(itinerary):
    budget = itinerary.get("budget_estimate") or {}
    if not isinstance(budget, dict):
        return []
    rows = [row for row in (budget.get("breakdown") or []) if isinstance(row, dict)]
    total = budget.get("total_cny")
    amounts = [row.get("amount_cny") for row in rows]
    if not rows or not all(isinstance(value, (int, float)) for value in amounts):
        return []
    if not isinstance(total, (int, float)):
        return [("no_total", sum(amounts))]
    if abs(sum(amounts) - float(total)) > 0.5:
        return [("mismatch", sum(amounts), float(total))]
    return []


def _duration_mismatch(itinerary):
    found = []
    for day_index, item_index, item in _items(itinerary):
        source = item.get("source") or {}
        if not isinstance(source, dict) or source.get("kind") == "tool":
            continue
        window = time_range(str(item.get("time_slot") or ""))
        duration = item.get("duration_min")
        if not window or not isinstance(duration, (int, float)):
            continue
        if duration != window[1] - window[0]:
            found.append((day_index, item_index, duration, window[1] - window[0]))
    return found


def _dangling_places(itinerary):
    known = {
        str(place.get("id"))
        for place in (itinerary.get("map_places") or [])
        if isinstance(place, dict)
    }
    found = []
    for day_index, item_index, item in _items(itinerary):
        for place_id in item.get("place_ids") or []:
            if str(place_id) not in known:
                found.append((day_index, item_index, str(place_id)))
    return found


CASES = [
    pytest.param(record, id=record["record"].split("/")[-2], marks=[])
    for record in RECORDS
]


@pytest.mark.parametrize("record", CASES)
def test_golden_itinerary_keeps_structural_invariants(record):
    itinerary = record["itinerary"]
    allowed = BASELINE.get(record["record"], {})
    problems = []
    overlaps = _overlaps(itinerary)
    if len(overlaps) > allowed.get("overlap", 0):
        problems.append(f"时段重叠 {overlaps[:3]}")
    budget = _budget_mismatch(itinerary)
    if len(budget) > allowed.get("budget", 0):
        problems.append(f"预算不一致 {budget[:3]}")
    duration = _duration_mismatch(itinerary)
    if len(duration) > allowed.get("duration", 0):
        problems.append(f"时长与窗口不符 {duration[:3]}")
    dangling = _dangling_places(itinerary)
    if len(dangling) > allowed.get("dangling_place", 0):
        problems.append(f"悬空 place_id {dangling[:3]}")
    assert not problems, f"{record['record']}: " + "；".join(problems)


def test_demoted_rail_claim_is_not_reported_as_a_current_tool_claim(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["transport"] = [{
        "mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站",
        "summary": "G1333次二等座61元。", "duration_min": 34,
        "departure_window": "11:57-12:31", "fare_cny": 61,
        "source": {
            "kind": "tool", "tool": "rail__get-tickets",
            "evidence_id": "missing-rail-result",
        },
    }]
    for day in raw["days"]:
        if day.get("weather"):
            day["weather"]["source"] = {"kind": "inference"}
        for item in day["items"]:
            item["source"] = {"kind": "inference"}
    raw["days"][0]["items"].append({
        "time_slot": "11:57-12:31", "duration_min": 34,
        "title": "上海虹桥站→杭州东站", "kind": "transport",
        "tips": "G1333次二等座61元/人。", "fixed_time": True,
        "source": {
            "kind": "tool", "tool": "rail__get-tickets",
            "evidence_id": "missing-rail-result",
        },
    })

    result, issues = finalize_output(raw, [])

    for fact in (result["transport"][0], result["days"][0]["items"][-1]):
        assert fact["source"]["kind"] == "knowledge"
        assert fact["source"]["tool"] is None
        assert fact["source"]["evidence_id"] is None
    assert "rail_fact_unverified: transport[0]" in issues
    assert any(issue.startswith("rail_fact_unverified: days[0].items[") for issue in issues)
    assert not any(issue.startswith("hallucination_suspect:") for issue in issues)
    assert any("待确认" in note or "待核验" in note for note in result["unconfirmed"])
    quality = quality_report(
        {"status": "submitted", "itinerary": result, "issues": issues}, {}, [], [],
    )
    assert quality["content"]["unsupported_tool_claims"] == 0
    assert quality["classification"] != "complete_verified"


@pytest.mark.parametrize("kind", ["tool", "knowledge"])
def test_rail_issue_refresh_keeps_current_tool_claims_and_other_warnings(
    kind, sample_itinerary,
):
    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.transport[0].source.kind = kind
    rail_warning = "rail_fact_unverified: transport[0]"
    claim = "hallucination_suspect: transport[0] 标注为 tool 但结果中找不到依据"
    unrelated = "hallucination_suspect: days[0].items[0] 标注为 tool 但结果中找不到依据"
    issues = [rail_warning, claim, unrelated, "budget_exceeded: 仍超预算"]

    current = _current_source_issues(itinerary, issues)

    assert rail_warning in current
    assert (claim in current) is (kind == "tool")
    assert unrelated in current
    assert "budget_exceeded: 仍超预算" in current


def test_removed_nested_rail_claim_does_not_survive_as_a_tool_accusation(sample_itinerary):
    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.transport[0].route_steps.clear()
    path = "transport[0].route_steps[0]"
    rail_warning = f"rail_fact_unverified: {path}"
    claim = f"hallucination_suspect: {path} 标注为 tool 但结果中找不到依据"

    assert _current_source_issues(itinerary, [rail_warning, claim]) == [rail_warning]


@pytest.mark.parametrize("kind", ["knowledge", "inference"])
def test_existing_unverified_step_cannot_retain_a_tool_identity(kind, sample_itinerary):
    raw = deepcopy(sample_itinerary)
    step = raw["transport"][0]["route_steps"][0]
    step["source"] = {
        "kind": kind, "tool": "data__amap_route", "evidence_id": "obsolete-route",
    }

    result, _ = finalize_output(raw, [])

    source = result["transport"][0]["route_steps"][0]["source"]
    assert source["kind"] == kind
    assert source["tool"] is None
    assert source["evidence_id"] is None
