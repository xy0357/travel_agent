"""The same valid same-day interval reaches validation, quality and calendar exports."""

from datetime import time

import pytest

from agent.itinerary.exports import _parse_time_slot, format_itinerary_ics
from agent.itinerary.quality import _has_time_range
from agent.itinerary.validation import time_range


@pytest.mark.parametrize("separator", ["-", "–", "—", "至", "到"])
@pytest.mark.parametrize("colon", [":", "："])
def test_supported_time_notation_has_identical_consumer_results(separator, colon):
    raw = f" 9{colon}05 {separator} 10{colon}30 "
    assert time_range(raw) == (545, 630)
    assert _has_time_range(raw) is True
    assert _parse_time_slot(raw) == (time(9, 5), time(10, 30))
    result = format_itinerary_ics({"run_id": "test"}, {
        "days": [{"date": "2026-11-11", "items": [{"title": "活动", "time_slot": raw}]}],
    })
    assert result.event_count == 1
    assert "DTSTART;TZID=Asia/Shanghai:20261111T090500" in result.content


@pytest.mark.parametrize("raw", ["24:00-25:00", "09:60-11:00", "09:00-09:00", "23:00-01:00", "09:00-10:99", "09:0-10:00", "109:00-10:00", "09:00-10:000", "上午09:00-10:00", None])
def test_invalid_or_ambiguous_intervals_fail_consistently(raw):
    assert time_range(raw) is None
    assert _has_time_range(raw) is False
    assert _parse_time_slot(raw) is None


def test_flexible_activity_label_uses_duration_and_period_with_real_anchors_exact():
    from agent.itinerary.time_slots import activity_time_label

    item = {"time_slot": "12:08-14:38", "duration_min": 150, "source": {"kind": "inference"}}
    assert activity_time_label(item) == "建议下午 · 约150分钟"
    item["fixed_time"] = True
    assert activity_time_label(item) == "12:08-14:38"


@pytest.mark.asyncio
@pytest.mark.parametrize("fixed", [False, True])
async def test_submission_reschedules_estimates_but_keeps_a_fixed_collision(sample_itinerary, fixed):
    from copy import deepcopy

    from agent.tools_local.control import submit_answer

    first = sample_itinerary["days"][0]["items"][0]
    first.update(time_slot="09:00-10:00", duration_min=60, source={"kind": "inference"})
    second = deepcopy(first)
    second.update(title="孤山", time_slot="09:30-10:30", fixed_time=fixed)
    sample_itinerary["days"][0]["items"].append(second)
    result = await submit_answer(**sample_itinerary)
    assert result["accepted"] is not fixed
    if not fixed:
        assert result["itinerary"]["days"][0]["items"][1]["time_slot"] == "10:00-11:00"
    else:
        assert any(e["code"] == "time_overlap" for e in result["field_errors"])


def test_calendar_distinguishes_tentative_visits_from_real_train_times():
    result = format_itinerary_ics({"run_id": "flex"}, {"days": [{"date": "2026-11-21", "items": [
        {"title": "公园", "time_slot": "09:00-11:00", "source": {"kind": "inference"}},
        {"title": "列车", "time_slot": "18:00-19:00", "source": {
            "kind": "tool", "tool": "rail__get-tickets", "evidence_id": "ticket"}},
    ]}]})
    assert "STATUS:TENTATIVE" in result.content and "TRANSP:TRANSPARENT" in result.content
    assert "STATUS:CONFIRMED" in result.content and "TRANSP:OPAQUE" in result.content

