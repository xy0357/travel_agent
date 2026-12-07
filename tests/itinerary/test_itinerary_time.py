"""Same-day schedule math, overlaps, fact protection and repair locations."""

from copy import deepcopy

import pytest

from agent.itinerary.repairs import AnswerCandidates
from agent.itinerary.validation import (
    apply_safe_day_limit_repairs,
    check_itinerary,
    move_accommodation_to_unconfirmed,
    normalize_planned_times,
    normalize_submission_times,
    time_range,
)


def test_requested_place_rejection_identifies_the_day_and_accepts_a_real_repair(sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["title"] = "北山街（孤山路入口）"
    query = "想去孤山，不爬山"
    errors = check_itinerary(sample_itinerary, query=query)["field_errors"]
    missing = [error for error in errors if error["code"] == "requested_place_missing"]
    assert len(missing) == 1
    assert missing[0]["path"] == "/days/0/items"
    assert missing[0]["expected"] == "孤山"
    sample_itinerary["days"][0]["items"][0]["title"] = "孤山公园"
    assert not any(
        error["code"] == "requested_place_missing"
        for error in check_itinerary(sample_itinerary, query=query)["field_errors"]
    )


def test_missing_parent_place_localizes_to_known_child_activity_title(sample_itinerary):
    item = sample_itinerary["days"][0]["items"][0]
    item.update(
        title="游览断桥残雪与白堤",
        fixed_time=False,
        geo=None,
        place_ids=[],
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )

    result = check_itinerary(sample_itinerary, query="想去西湖和断桥")
    error = next(
        error for error in result["field_errors"]
        if error["code"] == "requested_place_missing" and error["expected"] == "西湖"
    )

    assert error["path"] == "/days/0/items/0/title"


@pytest.mark.parametrize("value,expected", [
    ("08:33-14:49", (513, 889)), ("9：05 至 10：15", (545, 615)),
    ("23:00-07:00", None), ("24:00-25:00", None), ("09:60-11:00", None),
    ("上午", None), ("09:00-09:00", None),
])
def test_same_day_ranges(value, expected):
    assert time_range(value) == expected


def test_two_duplicate_activity_repairs_compose_without_overwriting_each_other(sample_itinerary):
    first = deepcopy(sample_itinerary["days"][0]["items"][0])
    first.update(title="西湖游览", time_slot="09:00-10:00", duration_min=60)
    second = deepcopy(first)
    second.update(title="孤山游览", time_slot="14:00-15:00")
    lunch = deepcopy(first)
    lunch.update(title="午餐与休息", kind="rest", time_slot="12:00-13:00")
    sample_itinerary["days"] = [
        {"date": "2026-10-26", "items": [first, lunch, second]},
        {"date": "2026-10-27", "items": deepcopy([first, lunch, second])},
    ]
    original = deepcopy(sample_itinerary)
    errors = [
        error for error in check_itinerary(sample_itinerary)["field_errors"]
        if error.get("code") == "duplicate_activity"
    ]
    assert len(errors) == 2
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", sample_itinerary)
    candidates.restrict_repair(candidate_id, errors)
    task = candidates.repair_task(candidate_id)
    assert set(task["fields"]) == {"/days/1/items/0", "/days/1/items/2"}
    assert set(task["allowed_paths"]) == set(task["fields"])
    repaired = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [change for error in errors for change in error["suggested_changes"]],
    })

    assert not any(
        error.get("code") == "duplicate_activity"
        for error in check_itinerary(repaired)["field_errors"]
    )
    assert repaired["days"][0] == original["days"][0]
    assert repaired["days"][1]["items"][1] == original["days"][1]["items"][1]
    assert sample_itinerary == original


def test_repeated_station_transfer_is_not_a_duplicate_sight(sample_itinerary):
    item = deepcopy(sample_itinerary["days"][0]["items"][0])
    item.update(title="前往西安北站", kind="activity", time_slot="09:00-09:30", duration_min=30)
    sample_itinerary["days"] = [
        {"date": "2026-11-12", "items": [deepcopy(item)]},
        {"date": "2026-11-13", "items": [deepcopy(item)]},
    ]
    errors = check_itinerary(sample_itinerary, query="每天至少1个景点")["field_errors"]
    assert not any(error["code"] == "duplicate_activity" for error in errors)
    assert sum(error["code"] == "daily_sight_count" for error in errors) == 2


@pytest.mark.parametrize("query,title,preferences,allowed", [
    ("想去孤山，每天至少1个景点", "孤山", [], True),
    ("想去孤山", "孤山公园", [], True),
    ("想去西湖", "孤山", [], False),
    ("想去孤山，取消参观孤山", "孤山", ["孤山"], False),
    ("", "孤山", ["孤山"], True),
    ("", "孤山", [], False),
])
def test_cross_day_repeat_exempts_only_requested_sights(
    sample_itinerary, query, title, preferences, allowed,
):
    sample_itinerary["request_summary"]["preferences"] = preferences
    first = sample_itinerary["days"][0]
    first["items"][0]["title"] = title
    second = deepcopy(first)
    second["date"] = "2026-10-02"
    sample_itinerary["days"].append(second)
    original = deepcopy(sample_itinerary)

    errors = check_itinerary(sample_itinerary, query=query)["field_errors"]

    assert any(error["code"] == "duplicate_activity" for error in errors) is not allowed
    assert not any(error["code"] == "daily_sight_count" for error in errors)
    assert sample_itinerary == original


def test_requested_repeat_does_not_exempt_other_repeated_sights(sample_itinerary):
    first = sample_itinerary["days"][0]
    first["items"][0]["title"] = "孤山"
    other = deepcopy(first["items"][0])
    other.update(title="西湖", time_slot="14:00-16:00")
    first["items"].append(other)
    second = deepcopy(first)
    second["date"] = "2026-10-02"
    sample_itinerary["days"].append(second)

    errors = check_itinerary(sample_itinerary, query="想去孤山")["field_errors"]
    duplicates = [error for error in errors if error["code"] == "duplicate_activity"]

    assert len(duplicates) == 1
    assert duplicates[0]["path"] == "/days/1/items/1/title"


def test_duration_error_points_to_field_without_changing_evidence(sample_itinerary):
    item = sample_itinerary["days"][0]["items"][0]
    item.update(time_slot="08:33-14:49", duration_min=570)
    original = deepcopy(sample_itinerary)
    result = check_itinerary(sample_itinerary)
    error = next(e for e in result["field_errors"] if e["code"] == "duration_mismatch")
    assert error["path"] == "/days/0/items/0/duration_min" and error["expected"] == 376
    assert sample_itinerary == original
    normalized = normalize_planned_times(sample_itinerary)
    assert normalized["days"][0]["items"][0]["duration_min"] == 376
    assert normalize_planned_times(normalized) == normalized


def test_overlap_and_touching_intervals(sample_itinerary):
    first = sample_itinerary["days"][0]["items"][0]
    second = deepcopy(first)
    second.update(time_slot="11:30-12:30", duration_min=60, title="午餐")
    sample_itinerary["days"][0]["items"].append(second)
    assert not any(e["code"] == "time_overlap" for e in check_itinerary(sample_itinerary)["field_errors"])
    second.update(time_slot="11:00-12:00")
    error = next(e for e in check_itinerary(sample_itinerary)["field_errors"] if e["code"] == "time_overlap")
    assert error["path"] == "/days/0/items/1/time_slot"
    assert error["related_paths"] == ["/days/0/items/0/time_slot"]


@pytest.mark.parametrize("evidence_id", [None, "rail-call"])
def test_time_repair_never_moves_a_claimed_train_to_fit_an_overlapping_sight(sample_itinerary, evidence_id):
    sight = sample_itinerary["days"][0]["items"][0]
    sight.update(title="拙政园", kind="activity", time_slot="07:28-08:30", duration_min=62,
                 fixed_time=False, source={"kind": "inference"})
    train = deepcopy(sight)
    train.update(title="上海松江站出发", kind="transport", time_slot="07:54-08:09", duration_min=15,
                 fixed_time=False, source={"kind": "tool", "tool": "rail__get-tickets", "evidence_id": evidence_id})
    sample_itinerary["days"][0]["items"].append(train)

    normalized = normalize_planned_times(sample_itinerary, fit_verified=True)

    assert normalized["days"][0]["items"][1]["time_slot"] == "07:54-08:09"
    error = next(error for error in check_itinerary(normalized)["field_errors"] if error["code"] == "time_overlap")
    assert error["path"] == "/days/0/items/1/time_slot"
    assert error["suggested_changes"] == []


def test_overlap_suggestion_preserves_claimed_route_duration(sample_itinerary):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(title="拙政园", time_slot="07:28-08:30", duration_min=62,
                 source={"kind": "inference"})
    route = deepcopy(first)
    route.update(title="苏州南站接驳", kind="transport", time_slot="08:09-09:30", duration_min=148,
                 source={"kind": "tool", "tool": "data__amap_route"})
    sample_itinerary["days"][0]["items"].append(route)

    error = next(error for error in check_itinerary(sample_itinerary)["field_errors"] if error["code"] == "time_overlap")
    assert error["suggested_changes"][0]["value"] == "08:30-10:58"


@pytest.mark.parametrize("previous_turn", [False, True])
def test_overlap_without_room_does_not_suggest_dropping_requested_place(sample_itinerary, previous_turn):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(kind="activity", title="游览外滩", time_slot="20:00-22:00", duration_min=120)
    second = deepcopy(first)
    second.update(title="游览豫园", time_slot="21:00-23:30", duration_min=150)
    sample_itinerary["days"][0]["items"].append(second)

    query = "日期是11月6日" if previous_turn else "想去豫园"
    messages = [{"role": "user", "content": "想去豫园"}] if previous_turn else None
    error = next(error for error in check_itinerary(sample_itinerary, query=query, messages=messages)["field_errors"] if error["code"] == "time_overlap")
    assert error["suggested_changes"] == []


@pytest.mark.parametrize(
    ("history", "query", "can_suggest_removal"),
    [
        (["想去豫园"], "不再安排豫园", True),
        (["想去豫园", "不再安排豫园"], "又想去豫园", False),
        (["想去豫园", "【局部修正任务】不再安排豫园"], "日期是11月6日", False),
    ],
)
def test_overlap_suggestions_respect_changed_user_wishes(
    sample_itinerary, history, query, can_suggest_removal
):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(kind="activity", title="游览外滩", time_slot="20:00-22:00", duration_min=120)
    second = deepcopy(first)
    second.update(title="游览豫园", time_slot="21:00-23:30", duration_min=150)
    sample_itinerary["days"][0]["items"].append(second)
    messages = [{"role": "user", "content": text} for text in history]

    error = next(
        error for error in check_itinerary(sample_itinerary, query=query, messages=messages)["field_errors"]
        if error["code"] == "time_overlap"
    )

    assert bool(error["suggested_changes"]) is can_suggest_removal


def test_real_travel_duration_allows_buffer_but_never_gets_shortened(sample_itinerary):
    item = sample_itinerary["days"][0]["items"][0]
    item.update(kind="transport", source={"kind": "tool", "tool": "rail__get-tickets"}, time_slot="08:00-10:00", duration_min=90)
    assert not any(e["code"].startswith("duration") for e in check_itinerary(sample_itinerary)["field_errors"])
    item["duration_min"] = 150
    assert normalize_planned_times(sample_itinerary)["days"][0]["items"][0]["duration_min"] == 150
    error = next(e for e in check_itinerary(sample_itinerary)["field_errors"] if e["code"] == "duration_exceeds_window")
    assert error["path"].endswith("time_slot")


def test_verified_travel_duration_suggests_expanding_window_without_shortening_fact(sample_itinerary):
    item = sample_itinerary["days"][0]["items"][0]
    item.update(
        kind="transport",
        source={"kind": "tool", "tool": "data__amap_route"},
        time_slot="09:30-10:17",
        duration_min=64,
    )

    error = next(e for e in check_itinerary(sample_itinerary)["field_errors"] if e["code"] == "duration_exceeds_window")

    assert error["actual"] == 47 and error["expected"] == 64
    assert error["suggested_changes"] == [{
        "path": "/days/0/items/0/time_slot",
        "value": "09:30-10:34",
        "reason": "按声明的交通耗时扩展窗口；交通来源与后续衔接仍需核验。",
    }]
    assert item["duration_min"] == 64


@pytest.mark.parametrize(("tool", "fixed_time"), [
    ("rail__get-tickets", False),
    ("data__amap_route", True),
])
def test_duration_error_does_not_suggest_changing_rail_or_fixed_window(
    sample_itinerary, tool, fixed_time
):
    item = sample_itinerary["days"][0]["items"][0]
    item.update(kind="transport", source={"kind": "tool", "tool": tool},
                time_slot="09:30-10:17", duration_min=64, fixed_time=fixed_time)

    error = next(e for e in check_itinerary(sample_itinerary)["field_errors"]
                 if e["code"] == "duration_exceeds_window")

    assert error["suggested_changes"] == []


def test_day_too_long_does_not_suggest_shortening_fixed_activity(sample_itinerary):
    item = sample_itinerary["days"][0]["items"][0]
    item.update(kind="attraction", title="豫园", time_slot="08:00-21:00", duration_min=780,
                fixed_time=True, source={"kind": "inference"})

    error = next(e for e in check_itinerary(sample_itinerary)["field_errors"]
                 if e["code"] == "day_too_long")

    assert error["suggested_changes"] == []


def test_lodging_is_reported_as_a_field_error(sample_itinerary):
    sample_itinerary["days"][0]["items"][0].update(kind="stay", title="酒店住宿")
    assert any(e["code"] == "accommodation_in_activities" for e in check_itinerary(sample_itinerary)["field_errors"])


def test_accommodation_is_moved_to_unconfirmed_without_mutating_input(
    sample_itinerary,
):
    sample_itinerary["days"][0]["items"][0].update(
        kind="stay", title="酒店住宿", tips="房型待确认"
    )

    repaired = move_accommodation_to_unconfirmed(sample_itinerary)

    assert repaired["days"][0]["items"] == []
    assert any("酒店住宿" in note for note in repaired["unconfirmed"])
    assert sample_itinerary["days"][0]["items"]


def test_missing_time_is_scheduled_from_previous_end(sample_itinerary):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(time_slot="08:30-09:30", duration_min=60)
    second = deepcopy(first)
    second.update(title="豫园", time_slot="", duration_min=90)
    sample_itinerary["days"][0]["items"].append(second)

    repaired = normalize_submission_times(sample_itinerary)

    assert repaired["days"][0]["items"][1]["time_slot"] == "09:30-11:00"
    assert sample_itinerary["days"][0]["items"][1]["time_slot"] == ""


def test_missing_time_does_not_move_fixed_or_tool_fact(sample_itinerary):
    item = sample_itinerary["days"][0]["items"][0]
    item.update(
        time_slot="",
        duration_min=60,
        fixed_time=True,
        source={"kind": "tool", "tool": "rail__get-tickets"},
    )

    repaired = normalize_submission_times(sample_itinerary)

    assert repaired["days"][0]["items"][0]["time_slot"] == ""


@pytest.mark.parametrize("fixed_time,source_kind", [(True, "inference"), (False, "tool")])
def test_missing_window_protects_each_kind_of_locked_fact(
    sample_itinerary, fixed_time, source_kind,
):
    item = sample_itinerary["days"][0]["items"][0]
    item.update(time_slot="", duration_min=60, fixed_time=fixed_time)
    item["source"] = {"kind": source_kind}
    assert normalize_submission_times(sample_itinerary)["days"][0]["items"][0]["time_slot"] == ""


def test_missing_duration_is_derived_but_existing_mismatch_is_preserved(sample_itinerary):
    item = sample_itinerary["days"][0]["items"][0]
    item.update(time_slot="09:00-10:00", duration_min=None)
    repaired = normalize_submission_times(sample_itinerary)
    assert repaired["days"][0]["items"][0]["duration_min"] == 60
    item["duration_min"] = 90
    assert normalize_submission_times(sample_itinerary)["days"][0]["items"][0]["duration_min"] == 90


def test_missing_window_does_not_overlap_next_fixed_item(sample_itinerary):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(time_slot="", duration_min=120)
    later = deepcopy(first)
    later.update(title="固定预约", time_slot="10:00-11:00", duration_min=60, fixed_time=True)
    sample_itinerary["days"][0]["items"].append(later)
    repaired = normalize_submission_times(sample_itinerary)
    assert repaired["days"][0]["items"][0]["time_slot"] == ""
    assert repaired["days"][0]["items"][1]["time_slot"] == "10:00-11:00"


def test_submission_normalization_is_idempotent(sample_itinerary):
    sample_itinerary["days"][0]["items"][0].update(time_slot="", duration_min=60)
    repaired = normalize_submission_times(sample_itinerary)
    assert normalize_submission_times(repaired) == repaired


def test_safe_day_limit_repair_preserves_verified_transport(sample_itinerary):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(
        time_slot="08:00-19:00",
        duration_min=660,
        kind="transport",
        fixed_time=True,
        source={"kind": "tool", "tool": "rail__get-tickets"},
    )
    second = deepcopy(first)
    second.update(
        title="可选夜景",
        time_slot="19:00-21:00",
        duration_min=120,
        kind="attraction",
        fixed_time=False,
        source={"kind": "inference"},
    )
    sample_itinerary["days"][0]["items"].append(second)

    repaired = apply_safe_day_limit_repairs(sample_itinerary)

    assert repaired["days"][0]["items"][0]["duration_min"] == 660
    assert repaired["days"][0]["items"][1]["duration_min"] == 60
    assert not any(
        error["code"] == "day_too_long"
        for error in check_itinerary(repaired)["field_errors"]
    )
    second["title"] = "西湖"
    second["tips"] = "可选游览"
    sample_itinerary["request_summary"]["preferences"] = ["必须去西湖"]
    assert apply_safe_day_limit_repairs(sample_itinerary) == sample_itinerary


@pytest.mark.parametrize("minutes,too_long", [(720, False), (721, True)])
def test_daily_limit_remains_in_force(sample_itinerary, minutes, too_long):
    sample_itinerary["days"][0]["items"][0]["duration_min"] = minutes
    assert any(e["code"] == "day_too_long" for e in check_itinerary(sample_itinerary)["field_errors"]) == too_long


def test_safe_day_limit_repairs_other_fields_stay_invalid(sample_itinerary):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(title="固定活动", time_slot="08:00-19:00", duration_min=660, fixed_time=True, source={"kind": "inference"})
    second = deepcopy(first)
    second.update(title="可选夜景", time_slot="19:00-21:00", duration_min=120, fixed_time=False)
    sample_itinerary["days"][0]["items"].append(second)
    sample_itinerary["budget_estimate"] = {"total_cny": 101, "breakdown": [{"item": "餐饮", "amount_cny": 100}]}
    before = check_itinerary(sample_itinerary)
    other = {e["code"] for e in before["field_errors"]} - {"day_too_long"}
    assert other
    repaired = apply_safe_day_limit_repairs(sample_itinerary)
    after = check_itinerary(repaired)
    assert not after["valid"] and {e["code"] for e in after["field_errors"]} == other
    assert repaired["days"][0]["items"][1]["duration_min"] == 60
    assert repaired["budget_estimate"] == sample_itinerary["budget_estimate"]


def test_safe_day_limit_tries_an_optional_slot_after_protected_suggestion(sample_itinerary):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(title="固定活动", time_slot="08:00-18:00", duration_min=600, fixed_time=True, source={"kind": "inference"})
    optional = deepcopy(first)
    optional.update(title="自由活动/拍照", time_slot="18:00-19:00", duration_min=60, fixed_time=False)
    named = deepcopy(optional)
    named.update(title="西湖游览", time_slot="19:00-20:30", duration_min=90, tips="可选游览")
    sample_itinerary["days"][0]["items"] += [optional, named]
    result = apply_safe_day_limit_repairs(sample_itinerary, request_text="必须去西湖")
    assert result["days"][0]["items"][-1] == named
    assert result["days"][0]["items"][1]["duration_min"] == 30
    assert not any(e["code"] == "day_too_long" for e in check_itinerary(result)["field_errors"])


@pytest.mark.parametrize("tips", ["此可选项目已预订且不可退，固定时段须完整参加。", "已支付。", "该时段已锁定。"])
def test_safe_day_limit_preserves_text_locked_slots(sample_itinerary, tips):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(time_slot="08:00-19:00", duration_min=660, fixed_time=True)
    optional = {**deepcopy(first), "title": "可选夜景", "time_slot": "19:00-21:00",
                "duration_min": 120, "fixed_time": False, "source": {"kind": "inference"}, "tips": tips}
    sample_itinerary["days"][0]["items"].append(optional)
    checked = check_itinerary(sample_itinerary)
    error = next(e for e in checked["field_errors"] if e["code"] == "day_too_long")
    assert error["suggested_changes"] == []
    assert apply_safe_day_limit_repairs(sample_itinerary) == sample_itinerary


def test_safe_day_limit_preserves_explicit_times(sample_itinerary):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(time_slot="08:00-21:00", duration_min=780, title="自由活动", source={"kind": "inference"})
    assert apply_safe_day_limit_repairs(sample_itinerary, request_text="自由活动必须安排08:00-21:00") == sample_itinerary


def test_shanghai_overlong_draft_keeps_unconfirmed_repeats_and_mixed_ferry(sample_itinerary):
    # Minimal schedule fields from run 5a5470d1120b; no notes or tool output.
    rows = [
        ("上海虹桥站抵达与接驳", "08:00-10:00", 120, "transport", True),
        ("外滩游览", "10:00-12:00", 120, "activity", False),
        ("午餐与休息", "12:00-13:30", 90, "meal", False),
        ("豫园游览", "13:30-15:30", 120, "activity", False),
        ("午餐与休息", "15:30-16:30", 60, "meal", False),
        ("外滩夜景与轮渡体验", "16:30-18:00", 90, "activity", False),
        ("晚餐与休息", "18:00-19:00", 60, "meal", False),
        ("外滩夜景观赏", "19:00-20:00", 60, "activity", False),
        ("前往上海虹桥站", "20:00-21:00", 60, "transport", False),
    ]
    sample_itinerary["days"][0]["items"] = [
        {"title": title, "time_slot": slot, "duration_min": minutes, "kind": kind,
         "fixed_time": fixed, "source": {"kind": "inference"}, "tips": "具体游览与接驳需核验。"}
        for title, slot, minutes, kind, fixed in rows
    ]
    query = "想去外滩和豫园"
    before = check_itinerary(sample_itinerary, query=query)
    error = next(e for e in before["field_errors"] if e["code"] == "day_too_long")
    assert (error["actual"], error["expected"]) == (780, 720)
    assert error["suggested_changes"]
    result = apply_safe_day_limit_repairs(sample_itinerary, request_text=query)
    assert result == sample_itinerary
    assert any(e["code"] == "day_too_long" for e in check_itinerary(result, query=query)["field_errors"])


def test_missing_alternative_does_not_reject_an_executable_primary_route(sample_itinerary):
    sample_itinerary["transport"][0]["alternatives"] = []
    assert check_itinerary(sample_itinerary)["valid"]


def test_excessive_day_proposes_small_optional_change_without_changing_payload(sample_itinerary):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(time_slot="08:00-19:00", duration_min=660, kind="transport", source={"kind": "tool", "tool": "rail__get-tickets"})
    second = deepcopy(first)
    second.update(time_slot="19:00-21:00", duration_min=120, title="可选夜景", kind="attraction", source={"kind": "inference"})
    sample_itinerary["days"][0]["items"].append(second)
    error = next(e for e in check_itinerary(sample_itinerary)["field_errors"] if e["code"] == "day_too_long")
    assert error["suggested_changes"][0]["path"] == "/days/0/items/1/time_slot"
    assert error["suggested_changes"][0]["value"] == "19:00-20:00"
    assert first["duration_min"] == 660 and second["duration_min"] == 120


def test_verified_travel_buffer_counts_toward_daily_occupied_time(sample_itinerary):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(time_slot="08:00-20:01", duration_min=600, kind="transport", source={"kind": "tool", "tool": "rail__get-tickets"})
    assert any(error["code"] == "day_too_long" for error in check_itinerary(sample_itinerary)["field_errors"])


def test_overlap_suggests_a_concrete_non_overlapping_window(sample_itinerary):
    """重叠必须给出可直接套用的 time_slot，而不是让模型自己算。"""
    first = sample_itinerary["days"][0]["items"][0]
    first.update(kind="activity", title="游览外滩", time_slot="10:30-12:00", duration_min=90)
    second = deepcopy(first)
    second.update(title="游览豫园", time_slot="11:30-13:00", duration_min=90)
    sample_itinerary["days"][0]["items"].append(second)

    error = next(
        item for item in check_itinerary(sample_itinerary)["field_errors"]
        if item["code"] == "time_overlap"
    )
    suggestion = error["suggested_changes"][0]
    assert suggestion["path"] == "/days/0/items/1/time_slot"
    assert suggestion["value"] == "12:00-13:30"

    sample_itinerary["days"][0]["items"][1]["time_slot"] = suggestion["value"]
    assert not any(
        item["code"] == "time_overlap"
        for item in check_itinerary(sample_itinerary)["field_errors"]
    )


def test_overlap_without_room_suggests_dropping_the_activity(sample_itinerary):
    """顺延会跨过 24:00 时，改为给出删除该项的完整列表建议。"""
    first = sample_itinerary["days"][0]["items"][0]
    first.update(kind="activity", title="游览外滩", time_slot="20:00-22:00", duration_min=120)
    second = deepcopy(first)
    second.update(title="游览豫园", time_slot="21:00-23:30", duration_min=150)
    sample_itinerary["days"][0]["items"].append(second)

    error = next(
        item for item in check_itinerary(sample_itinerary)["field_errors"]
        if item["code"] == "time_overlap"
    )
    suggestion = error["suggested_changes"][0]
    assert suggestion["path"] == "/days/0/items"
    titles = [item["title"] for item in suggestion["value"]]
    assert "游览豫园" not in titles
    assert "游览外滩" in titles
