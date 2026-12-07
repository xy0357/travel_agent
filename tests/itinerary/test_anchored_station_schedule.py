"""A flexible station allocation must fit before its proven train anchor."""

from copy import deepcopy

import pytest

from agent.itinerary.pipeline import _finalize_answer, _resolve_day_item_overlaps
from agent.itinerary.schedule import route_schedule_check
from agent.schemas import Itinerary
from tests.itinerary.test_route_schedule import _bind_test_rail_evidence, _planned
from tests.itinerary.test_station_transfer_contract import _station_train_activity


def _return_plan(*, visit="14:00-15:00", transfer="14:30-15:17", route_duration=None):
    raw = _planned()
    raw["request_summary"].update(origin="上海", start_date="2026-10-16", end_date="2026-10-16")
    raw["days"][0]["items"] = [
        {"title": "午餐与休息", "kind": "rest", "time_slot": "13:00-14:00",
         "duration_min": 60, "source": {"kind": "inference"}},
        {"title": "灵隐寺", "kind": "attraction", "time_slot": visit, "place_ids": ["poi-b"],
         "duration_min": 60, "source": {"kind": "inference"}},
        {"title": "前往杭州东站", "kind": "transport", "time_slot": transfer,
         "duration_min": 47, "tips": "接驳窗口为计划安排，具体路线与耗时未核验。",
         "source": {"kind": "inference"}},
    ]
    raw["transport"] = [{
        "mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站", "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return-train"},
    }]
    messages = _bind_test_rail_evidence(raw, 0, evidence_id="return-train", train_code="G8673",
                                        departure="15:27", arrival="16:30", duration=63)
    if route_duration is not None:
        raw["transport"].append({
            "mode": "transit", "from_name": "灵隐寺", "to_name": "杭州东站", "day_index": 0,
            "from_place_id": "poi-b", "duration_min": route_duration,
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "return-route"},
        })
    return raw, messages


def _finish(raw, messages):
    itinerary = Itinerary.model_validate(raw)
    _resolve_day_item_overlaps(itinerary)
    return _finalize_answer(itinerary, [], False, messages)


def test_forward_overlap_resolution_can_fit_the_return_allocation_back_before_train():
    raw, messages = _return_plan()
    before = deepcopy(raw)
    result = _finish(raw, messages)
    items = result.days[0].items
    assert items[1].time_slot == "14:00-14:30"
    assert items[1].duration_min == 30
    assert items[2].time_slot == "14:30-15:17" and items[2].duration_min == 47
    assert result.transport[0].model_dump(mode="json") == Itinerary.model_validate(before).transport[0].model_dump(mode="json")
    assert items[2].source.kind == "inference" and items[2].source.evidence_id is None
    assert any("到站" in note and "15:17" in note for note in result.unconfirmed)
    assert route_schedule_check(result, messages=messages)[0] == []
    assert _finish(result.model_dump(mode="json"), messages).days == result.days
    assert raw == before


def test_saved_hangzhou_shape_wholly_after_departure_uses_an_earlier_full_allocation():
    raw, messages = _return_plan(transfer="18:45-19:30")
    item = raw["days"][0]["items"][-1]
    item.update(title="杭州东站出发", duration_min=45,
                tips="备选筛选G248次二等座；更晚G7550需另核实。")
    messages = _bind_test_rail_evidence(raw, 0, evidence_id="return-train", train_code="G248",
                                        departure="18:40", arrival="19:25", duration=45)
    result = _finish(raw, messages)
    assert result.days[0].items[-1].time_slot == "17:45-18:30"
    assert result.days[0].items[-1].duration_min == 45
    assert result.transport[0].departure_window == "18:40-19:25"
    assert not route_schedule_check(result, messages=messages)[0]


@pytest.mark.parametrize("lock", ["flag", "booking", "user_time", "user_duration"])
def test_no_fit_keeps_locks_and_exposes_the_required_start_and_arrival_deadline(lock):
    raw, messages = _return_plan()
    item = raw["days"][0]["items"][1]
    if lock == "flag":
        item["fixed_time"] = True
    elif lock == "booking":
        item["source"]["note"] = "灵隐寺预约成功，不可退。"
    else:
        text = "灵隐寺14:00-15:00游览" if lock == "user_time" else "灵隐寺安排1小时游览"
        messages.append({"role": "user", "content": text})
    expected = Itinerary.model_validate(raw)
    _resolve_day_item_overlaps(expected)
    result = _finish(raw, messages)
    assert result.days == expected.days
    conflicts, _ = route_schedule_check(result, messages=messages)
    issue = next(row for row in conflicts if row["code"] == "station_transfer_after_departure")
    assert "14:30" in issue["message"] and "15:17" in issue["message"]
    assert result.transport == expected.transport


def test_known_route_duration_cannot_be_shortened_to_match_an_inferred_allocation():
    raw, messages = _return_plan(visit="11:00-12:00", route_duration=75)
    raw["days"][0]["items"].pop(0)
    before = Itinerary.model_validate(raw)
    result = _finish(raw, messages)
    assert result.days[0].items[-1].time_slot == "14:02-15:17"
    assert result.days[0].items[-1].duration_min == 75
    assert result.transport == before.transport


@pytest.mark.parametrize("waiting_kind", [
    "inferred", "locked", "user_time", "user_duration", "other_station", "other_activity",
])
def test_verified_return_route_can_use_flexible_same_station_waiting_time(waiting_kind):
    raw, messages = _return_plan(visit="12:00-13:00", transfer="13:00-13:30", route_duration=75)
    raw["days"][0]["items"].pop(0)
    items = raw["days"][0]["items"]
    items[1]["duration_min"] = 30
    items.append({
        "title": "杭州东站候车及返程准备" if waiting_kind != "other_activity" else "用餐与整理行李",
        "kind": "activity", "time_slot": "13:30-15:10", "duration_min": 100,
        "fixed_time": waiting_kind == "locked", "source": {"kind": "inference"},
    })
    if waiting_kind == "other_station":
        items[-1]["title"] = "杭州南站候车"
    if waiting_kind in {"user_time", "user_duration"}:
        request = (
            "杭州东站候车及返程准备固定在13:30-15:10"
            if waiting_kind == "user_time" else "杭州东站候车及返程准备预留100分钟"
        )
        messages.append({"role": "user", "content": request})

    before = Itinerary.model_validate(raw)
    result = _finish(raw, messages)

    assert result.transport == before.transport
    conflicts, _ = route_schedule_check(result, messages=messages)
    if waiting_kind == "inferred":
        assert [(item.time_slot, item.duration_min) for item in result.days[0].items[1:]] == [
            ("13:00-14:15", 75), ("14:15-15:10", 55),
        ]
        assert conflicts == []
        assert _finish(result.model_dump(mode="json"), messages).days == result.days
    else:
        assert result.days == before.days
        assert any(row["code"] == "station_transfer_window_insufficient" for row in conflicts)


def test_long_real_transfer_remains_infeasible_with_fixed_visit_and_meal():
    raw, messages = _return_plan(route_duration=180)
    for item in raw["days"][0]["items"][:-1]:
        item["fixed_time"] = True
    before = Itinerary.model_validate(raw)
    result = _finish(raw, messages)
    assert result.transport == before.transport
    assert result.days[0].items[1] == before.days[0].items[1]
    assert any(row["code"] in {"station_transfer_after_departure", "departure_before_activity_end"}
               for row in route_schedule_check(result, messages=messages)[0])


def test_an_exact_proven_train_activity_is_preserved_as_a_train():
    raw, messages = _station_train_activity()
    before = Itinerary.model_validate(raw)
    result = _finish(raw, messages)
    assert result.days == before.days
    assert result.transport == before.transport


@pytest.mark.parametrize("proof", ["missing", "wrong_date", "ambiguous", "duplicate_train"])
def test_unproven_or_ambiguous_train_cannot_supply_a_backward_anchor(proof):
    import json

    raw, messages = _return_plan()
    if proof == "missing":
        messages = []
    elif proof == "wrong_date":
        args = json.loads(messages[0]["tool_calls"][0]["function"]["arguments"])
        args["date"] = "2026-10-17"
        messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(args)
    elif proof == "ambiguous":
        messages.append(deepcopy(messages[-1]))
    else:
        raw["transport"].append(deepcopy(raw["transport"][0]))
    expected = Itinerary.model_validate(raw)
    _resolve_day_item_overlaps(expected)
    result = _finish(raw, messages)
    assert result.days == expected.days
    assert result.transport == expected.transport


def test_explicit_transfer_duration_cannot_expand_into_a_different_user_allocation():
    raw, messages = _return_plan(visit="11:00-12:00", route_duration=75)
    raw["days"][0]["items"].pop(0)
    messages.append({"role": "user", "content": "前往杭州东站安排47分钟。"})
    before = Itinerary.model_validate(raw)
    result = _finish(raw, messages)
    assert result.days == before.days
    assert result.transport == before.transport
    assert any(row["code"] == "station_transfer_window_insufficient"
               for row in route_schedule_check(result, messages=messages)[0])


def test_existing_arrival_conflict_is_kept_visible_and_never_made_worse():
    from agent.itinerary.schedule import fit_anchored_station_transfers

    raw, messages = _return_plan()
    raw["transport"].append({
        "mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站", "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "arrival-train"},
    })
    messages += _bind_test_rail_evidence(raw, 1, evidence_id="arrival-train", train_code="G8672",
                                         departure="14:00", arrival="14:30", duration=30)
    itinerary = Itinerary.model_validate(raw)
    _resolve_day_item_overlaps(itinerary)
    trains = deepcopy(itinerary.transport)
    before = next(row for row in route_schedule_check(itinerary, messages=messages)[0]
                  if row["code"] == "arrival_after_activity")
    fit_anchored_station_transfers(itinerary, messages)
    after = next(row for row in route_schedule_check(itinerary, messages=messages)[0]
                 if row["code"] == "arrival_after_activity")
    assert after["deficit_min"] == before["deficit_min"]
    assert itinerary.days[0].items[1].time_slot.startswith("14:00-")
    assert itinerary.transport == trains


def test_backward_fit_does_not_invalidate_a_booked_shared_handoff_window():
    raw, messages = _return_plan()
    raw["days"][0]["items"].insert(0, {
        "title": "西湖", "kind": "attraction", "time_slot": "11:00-12:00", "place_ids": ["poi-a"],
        "duration_min": 60, "source": {"kind": "inference"},
    })
    raw["transport"].append({
        "mode": "self_arranged", "status": "self_arranged", "from_name": "西湖", "to_name": "灵隐寺",
        "day_index": 0, "departure_window": "14:00-15:00", "window_scope": "shared_activity",
        "source": {"kind": "inference", "note": "已预约接送，不可退。"},
    })
    before = Itinerary.model_validate(raw)
    _resolve_day_item_overlaps(before)
    result = _finish(raw, messages)
    assert result.days == before.days
    assert result.transport == before.transport
    assert any(row["code"] == "station_transfer_after_departure"
               for row in route_schedule_check(result, messages=messages)[0])


def test_undated_route_from_a_place_revisited_on_other_days_cannot_set_the_return_duration():
    raw, messages = _return_plan(route_duration=180)
    raw["transport"][-1]["day_index"] = None
    raw["map_places"][1]["day_indexes"] = [0, 1]
    result = _finish(raw, messages)
    assert result.days[0].items[-1].time_slot == "14:30-15:17"
    assert result.days[0].items[-1].duration_min == 47
    assert result.transport[-1].duration_min == 180
