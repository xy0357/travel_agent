"""Same-day schedule repairs around transport windows and departure times."""

from copy import deepcopy

import pytest

from agent.itinerary.repairs import _apply_time_shift_repairs, _apply_window_extension
from agent.itinerary.validation import (
    apply_safe_day_limit_repairs,
    apply_safe_time_slot_repairs,
    check_itinerary,
)


def _payload(*items):
    return {"days": [{"items": list(items)}]}


def _error(value, index=0):
    return {
        "code": "duration_exceeds_window",
        "suggested_changes": [{
            "path": f"/days/0/items/{index}/time_slot",
            "value": value,
            "reason": "按声明的交通耗时扩展窗口",
        }],
    }


def test_window_is_extended_to_hold_declared_duration():
    payload = _payload(
        {"title": "高铁", "kind": "transport", "time_slot": "09:00-09:30", "duration_min": 30},
        {"title": "拙政园", "kind": "activity", "time_slot": "10:00-12:00"},
    )
    _apply_window_extension(payload, [_error("09:00-09:50")])
    item = payload["days"][0]["items"][0]
    assert item["time_slot"] == "09:00-09:50"
    assert item["duration_min"] == 50


def test_extension_that_would_overlap_is_skipped():
    payload = _payload(
        {"title": "高铁", "kind": "transport", "time_slot": "09:00-09:30", "duration_min": 30},
        {"title": "拙政园", "kind": "activity", "time_slot": "09:40-12:00"},
    )
    _apply_window_extension(payload, [_error("09:00-10:00")])
    assert payload["days"][0]["items"][0]["time_slot"] == "09:00-09:30"


def test_fixed_item_is_never_widened():
    payload = _payload(
        {"title": "高铁", "kind": "transport", "fixed_time": True,
         "time_slot": "09:00-09:30", "duration_min": 30},
    )
    _apply_window_extension(payload, [_error("09:00-10:00")])
    assert payload["days"][0]["items"][0]["time_slot"] == "09:00-09:30"


def test_other_error_codes_are_ignored():
    payload = _payload(
        {"title": "高铁", "kind": "transport", "time_slot": "09:00-09:30", "duration_min": 30},
    )
    error = _error("09:00-09:50")
    error["code"] = "time_overlap"
    _apply_window_extension(payload, [error])
    assert payload["days"][0]["items"][0]["time_slot"] == "09:00-09:30"


def _departure_error(index, code="departure_before_activity_end", deficit=60):
    return {"code": code, "path": f"/days/0/items/{index}/time_slot", "deficit_min": deficit}


def test_conflict_at_the_train_moves_the_activity_before_it():
    payload = _payload(
        {"title": "拙政园", "kind": "activity", "time_slot": "09:00-15:00", "duration_min": 360},
        {"title": "高铁", "kind": "transport", "time_slot": "15:30-16:30", "duration_min": 60},
    )
    _apply_time_shift_repairs(payload, [_departure_error(1)])
    items = payload["days"][0]["items"]
    assert items[0]["time_slot"] == "09:00-14:00"
    assert items[0]["duration_min"] == 300
    assert items[1]["time_slot"] == "15:30-16:30"


def test_train_is_never_rewritten_when_nothing_before_can_move():
    payload = _payload(
        {"title": "高铁", "kind": "transport", "time_slot": "09:00-10:00", "duration_min": 60},
    )
    _apply_time_shift_repairs(payload, [_departure_error(0)])
    assert payload["days"][0]["items"][0]["time_slot"] == "09:00-10:00"


def test_fixed_activity_before_the_train_is_skipped():
    payload = _payload(
        {"title": "预约讲解", "kind": "activity", "fixed_time": True,
         "time_slot": "09:00-15:00", "duration_min": 360},
        {"title": "高铁", "kind": "transport", "time_slot": "15:30-16:30", "duration_min": 60},
    )
    _apply_time_shift_repairs(payload, [_departure_error(1)])
    assert payload["days"][0]["items"][0]["time_slot"] == "09:00-15:00"


def _overlong_day(sample_itinerary, *, repeat_title="西湖游览", confirmed=True):
    base = sample_itinerary["days"][0]["items"][0]
    first = {**deepcopy(base), "title": "西湖游览", "time_slot": "08:00-10:00",
             "duration_min": 120, "place_ids": ["west-lake"] if confirmed else []}
    fixed = {**deepcopy(base), "title": "已确认交通", "kind": "transport", "fixed_time": True,
             "time_slot": "10:00-19:00", "duration_min": 540}
    repeat = {**deepcopy(first), "title": repeat_title, "time_slot": "19:00-21:00"}
    sample_itinerary["days"][0]["items"] = [first, fixed, repeat]
    sample_itinerary["map_places"] = [{
        "id": "west-lake", "name": "西湖", "geo": {"lng": 120.1, "lat": 30.1},
        "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-lake"},
    }] if confirmed else []
    return sample_itinerary


def test_confirmed_duplicate_can_be_shortened_without_changing_first_visit_or_routes(sample_itinerary):
    payload = _overlong_day(sample_itinerary)
    original = deepcopy(payload)

    result = apply_safe_day_limit_repairs(payload)

    assert result["days"][0]["items"][:2] == original["days"][0]["items"][:2]
    assert result["days"][0]["items"][2]["time_slot"] == "19:00-20:00"
    assert result["days"][0]["items"][2]["duration_min"] == 60
    assert result["transport"] == original["transport"]
    assert result["map_places"] == original["map_places"]
    assert not any(e["code"] == "day_too_long" for e in check_itinerary(result)["field_errors"])
    assert apply_safe_day_limit_repairs(result) == result
    assert payload == original


@pytest.mark.parametrize("query,title,confirmed", [
    ("必须去西湖", "西湖游览", True),
    ("西湖必须游览两次", "西湖游览", True),
    ("再次去西湖看夜景", "西湖游览", True),
    ("", "西湖游览", False),
    ("", "西湖夜景与轮渡体验", True),
    ("", "断桥游览", True),
])
def test_unsafe_or_requested_repeats_are_preserved(sample_itinerary, query, title, confirmed):
    payload = _overlong_day(sample_itinerary, repeat_title=title, confirmed=confirmed)
    assert apply_safe_day_limit_repairs(payload, request_text=query) == payload


def test_suggested_shortening_preserves_reasonable_venue_visit(sample_itinerary):
    payload = _overlong_day(sample_itinerary, repeat_title="可选豫园游览", confirmed=False)
    payload["days"][0]["items"][1].update(time_slot="10:00-19:30", duration_min=570)
    payload["days"][0]["items"][2].update(time_slot="19:30-21:00", duration_min=90)
    assert apply_safe_day_limit_repairs(payload) == payload


@pytest.mark.parametrize("failure", ["new_path", "larger_gap"])
def test_unsafe_suggestion_is_rolled_back_and_next_optional_candidate_is_tried(sample_itinerary, monkeypatch, failure):
    from agent.itinerary import validation

    payload = _overlong_day(sample_itinerary, confirmed=False)
    fixed = payload["days"][0]["items"][1]
    fixed.update(time_slot="08:00-18:00", duration_min=600)
    optional = {**deepcopy(fixed), "title": "自由活动", "kind": "activity", "fixed_time": False,
                "time_slot": "18:00-19:30", "duration_min": 90}
    late = {**deepcopy(optional), "title": "可选拍照", "time_slot": "19:30-21:00"}
    payload["days"][0]["items"] = [fixed, optional, late]
    real_check = validation.check_itinerary

    def checked(candidate, **kwargs):
        result = real_check(candidate, **kwargs)
        shortened = candidate["days"][0]["items"][2]["time_slot"] != "19:30-21:00"
        result["field_errors"].append({
            "code": "gap_insufficient", "path": "/days/0/items/2" if shortened and failure == "new_path" else "/days/0/items/1",
            "deficit_min": 50 if shortened and failure == "larger_gap" else 10,
            "message": "原有接驳缺口",
        })
        return result

    monkeypatch.setattr(validation, "check_itinerary", checked)
    result = apply_safe_day_limit_repairs(payload)

    assert result["days"][0]["items"][1]["time_slot"] == "18:00-18:30"
    assert result["days"][0]["items"][2] == late
    assert result["transport"] == payload["transport"]


def test_multiple_small_optional_slots_can_resolve_the_whole_excess(sample_itinerary):
    payload = _overlong_day(sample_itinerary, confirmed=False)
    fixed = payload["days"][0]["items"][1]
    fixed.update(time_slot="08:00-19:00", duration_min=660)
    optional = {**deepcopy(fixed), "title": "自由活动", "kind": "activity", "fixed_time": False,
                "time_slot": "19:00-20:00", "duration_min": 60}
    payload["days"][0]["items"] = [fixed, optional, {**optional, "time_slot": "20:00-21:00"}]

    result = apply_safe_day_limit_repairs(payload)

    assert [i["duration_min"] for i in result["days"][0]["items"]] == [660, 30, 30]
    assert not any(e["code"] == "day_too_long" for e in check_itinerary(result)["field_errors"])


def test_combined_venue_reductions_keep_each_recommended_minimum(sample_itinerary):
    payload = _overlong_day(sample_itinerary, confirmed=False)
    fixed = payload["days"][0]["items"][1]
    fixed.update(time_slot="08:00-18:00", duration_min=600)
    optional = {**deepcopy(fixed), "title": "可选植物园游览", "kind": "activity", "fixed_time": False,
                "time_slot": "18:00-19:30", "duration_min": 90}
    payload["days"][0]["items"] = [fixed, optional, {**optional, "title": "可选博物馆参观", "time_slot": "19:30-21:00"}]
    result = apply_safe_day_limit_repairs(payload)
    assert [i["duration_min"] for i in result["days"][0]["items"]] == [600, 60, 60]


def test_incomplete_reduction_is_rolled_back_without_adding_disclosure(sample_itinerary):
    payload = _overlong_day(sample_itinerary, confirmed=False)
    fixed = payload["days"][0]["items"][1]
    fixed.update(time_slot="08:00-20:00", duration_min=720)
    optional = {**deepcopy(fixed), "title": "可选夜景", "kind": "activity", "fixed_time": False,
                "time_slot": "20:00-21:00", "duration_min": 60}
    payload["days"][0]["items"] = [fixed, optional]
    assert apply_safe_day_limit_repairs(payload) == payload


def test_optional_activity_precedes_confirmed_duplicate_candidate(sample_itinerary):
    payload = _overlong_day(sample_itinerary)
    items = payload["days"][0]["items"]
    items[1].update(time_slot="10:00-17:00", duration_min=420)
    optional = {**deepcopy(items[0]), "title": "可选拍照", "place_ids": [],
                "time_slot": "17:00-19:00", "duration_min": 120}
    items.insert(2, optional)
    result = apply_safe_day_limit_repairs(payload)
    assert result["days"][0]["items"][2]["duration_min"] == 60
    assert result["days"][0]["items"][3] == items[3]


@pytest.mark.parametrize("updates", [
    {"title": "可选C123次列车"}, {"title": "可选S123次列车"},
    {"title": "可选午餐"}, {"title": "可选午休"}, {"title": "可选夜景", "fixed_time": True},
    {"title": "可选夜景", "tips": "预约时段"},
    {"title": "可选西湖或断桥"},
    {"title": "可选外滩与豫园"},
    {"title": "可选夜景", "tips": "建议预留至少90分钟"},
])
def test_optional_label_never_overrides_protected_or_ambiguous_content(sample_itinerary, updates):
    payload = _overlong_day(sample_itinerary, confirmed=False)
    payload["days"][0]["items"][2].update(updates)
    assert apply_safe_day_limit_repairs(payload) == payload


def test_missing_slot_filled_from_neighbouring_gap():
    payload = _payload(
        {"title": "拙政园", "kind": "activity", "time_slot": "09:00-11:00", "duration_min": 120,
         "source": {"kind": "inference"}},
        {"title": "接驳", "kind": "activity", "time_slot": "", "duration_min": 30,
         "source": {"kind": "inference"}},
        {"title": "平江路", "kind": "activity", "time_slot": "12:00-14:00", "duration_min": 120,
         "source": {"kind": "inference"}},
    )
    result = apply_safe_time_slot_repairs(payload)
    assert result["days"][0]["items"][1]["time_slot"] == "11:00-12:00"
    assert result["days"][0]["items"][1]["duration_min"] == 60


def test_trailing_missing_slot_uses_declared_duration():
    payload = _payload(
        {"title": "西湖", "kind": "activity", "time_slot": "09:00-11:00", "duration_min": 120,
         "source": {"kind": "inference"}},
        {"title": "湖滨漫步", "kind": "activity", "time_slot": "", "duration_min": 45,
         "source": {"kind": "inference"}},
    )
    result = apply_safe_time_slot_repairs(payload)
    assert result["days"][0]["items"][1]["time_slot"] == "11:00-11:45"


def test_fixed_and_invalid_slots_are_left_untouched():
    payload = _payload(
        {"title": "高铁", "kind": "transport", "fixed_time": True, "time_slot": "",
         "duration_min": 30, "source": {"kind": "inference"}},
        {"title": "西湖", "kind": "activity", "time_slot": "25:00-26:00", "duration_min": 60,
         "source": {"kind": "inference"}},
    )
    assert apply_safe_time_slot_repairs(payload) == payload


def test_no_missing_slot_returns_unchanged():
    payload = _payload(
        {"title": "西湖", "kind": "activity", "time_slot": "09:00-11:00", "duration_min": 120,
         "source": {"kind": "inference"}},
    )
    assert apply_safe_time_slot_repairs(payload) == payload
