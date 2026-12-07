"""Restore requested places once per trip while preserving constrained visits."""

from copy import deepcopy

import pytest

from agent.itinerary.repairs import _restore_requested_day_items


def _item(title, slot, *, place_id=None, **values):
    return {
        "title": title, "kind": "attraction", "time_slot": slot,
        "source": {"kind": "inference"}, "fixed_time": False,
        "place_ids": [place_id] if place_id else [], **values,
    }


def _original():
    return {
        "answer": "离线排程回归",
        "request_summary": {"destination": "成都", "preferences": []},
        "transport": [],
        "days": [
            {"date": "2026-11-24", "items": [_item("人民公园", "16:30-18:00", place_id="park-a")]},
            {"date": "2026-11-25", "items": [_item("人民公园", "09:00-10:30", place_id="park-a")]},
        ],
        "map_places": [{"id": "park-a", "name": "成都人民公园", "query_name": "人民公园", "poi_id": "poi-park-a"}],
    }


def _day_two():
    # ec6f5fd82fe6 messages[45], decoded /days/1/items; copied timing facts only.
    return [
        _item("前往宽窄巷子", "08:30-09:15", kind="transport"),
        _item("宽窄巷子", "09:15-11:00"),
        _item("午餐与休息", "11:00-12:30", kind="rest"),
        _item("锦里古街", "12:30-13:30"),
        _item("前往成都东站", "13:30-14:30", kind="transport"),
        _item("成都东站→沙坪坝站", "15:27-16:30", kind="transport", fixed_time=True),
    ]


def test_saved_chengdu_step_five_keeps_clean_day_array_and_day_one_required_park():
    original = _original()
    proposed = deepcopy(original)
    proposed["days"][1]["items"] = _day_two()
    before = deepcopy(proposed)

    _restore_requested_day_items(
        original, proposed,
        "2026年11月24日至2026年11月25日，从重庆去成都，想去熊猫基地、人民公园。每天只安排2至3个景点。",
        {"/days/1/items"},
    )

    assert proposed == before
    assert original["days"][1]["items"][0]["time_slot"] == "09:00-10:30"


def test_two_replaced_days_restore_a_whole_trip_wish_only_once():
    original = _original()
    proposed = deepcopy(original)
    for day in proposed["days"]:
        day["items"] = []

    _restore_requested_day_items(original, proposed, "想去人民公园。", {"/days/0/items", "/days/1/items"})

    assert len([item for day in proposed["days"] for item in day["items"]]) == 1
    assert proposed["days"][0]["items"] == original["days"][0]["items"]


def test_missing_the_only_wished_place_still_restores_its_original_identity():
    original = _original()
    original["days"][0]["items"] = []
    proposed = deepcopy(original)
    proposed["days"][1]["items"] = []

    _restore_requested_day_items(original, proposed, "想去人民公园。", {"/days/1/items"})

    assert proposed == original


@pytest.mark.parametrize("constraint", [
    "第2天去人民公园。", "11月25日去人民公园。", "2026-11-25去人民公园。",
    "人民公园安排在第2天。", "每天都去人民公园。", "人民公园去两次。",
])
def test_explicit_day_date_or_repeat_request_is_not_satisfied_by_another_day(constraint):
    original = _original()
    proposed = deepcopy(original)
    proposed["days"][1]["items"] = []

    _restore_requested_day_items(original, proposed, "想去人民公园。" + constraint, {"/days/1/items"})

    assert proposed["days"][1]["items"] == original["days"][1]["items"]


@pytest.mark.parametrize("lock", [
    {"fixed_time": True},
    {"source": {"kind": "tool", "tool": "appointment", "evidence_id": "booked-park"}},
    {"source": {"kind": "inference", "note": "第2天已预约，活动时间锁定。"}},
])
def test_real_locked_visit_is_not_removed_because_same_poi_occurs_another_day(lock):
    original = _original()
    original["days"][1]["items"][0].update(lock)
    proposed = deepcopy(original)
    proposed["days"][1]["items"] = []

    _restore_requested_day_items(original, proposed, "想去人民公园。", {"/days/1/items"})

    assert proposed["days"][1]["items"] == original["days"][1]["items"]


def test_amenity_word_fixed_does_not_pin_a_duplicate_visit_to_the_old_day():
    original = _original()
    original["days"][1]["items"][0]["source"]["note"] = "公园茶社内有固定摊位，不代表预约。"
    proposed = deepcopy(original)
    proposed["days"][1]["items"] = []

    _restore_requested_day_items(original, proposed, "想去人民公园。", {"/days/1/items"})

    assert proposed["days"][1]["items"] == []


def test_same_title_with_a_different_known_poi_does_not_satisfy_the_request():
    original = _original()
    proposed = deepcopy(original)
    proposed["days"][0]["items"][0]["place_ids"] = ["park-other-city"]
    proposed["days"][1]["items"] = []
    proposed["map_places"].append({
        "id": "park-other-city", "name": "上海人民公园", "query_name": "人民公园", "poi_id": "poi-park-b",
    })

    _restore_requested_day_items(original, proposed, "想去人民公园。", {"/days/1/items"})

    assert proposed["days"][1]["items"] == original["days"][1]["items"]
    assert proposed["days"][0]["items"][0]["place_ids"] == ["park-other-city"]


def test_wrong_city_poi_cannot_hide_behind_the_generic_query_when_original_is_pending():
    original = _original()
    for day in original["days"]:
        day["items"][0]["place_ids"] = []
    proposed = deepcopy(original)
    proposed["days"][0]["items"][0]["place_ids"] = ["park-other-city"]
    proposed["days"][1]["items"] = []
    proposed["map_places"].append({
        "id": "park-other-city", "name": "上海人民公园", "query_name": "人民公园", "poi_id": "poi-park-b",
    })

    _restore_requested_day_items(original, proposed, "想去人民公园。", {"/days/1/items"})

    assert proposed["days"][1]["items"] == original["days"][1]["items"]


def test_known_official_alias_of_the_same_poi_is_coverage_without_duplicate_restoration():
    original = _original()
    proposed = deepcopy(original)
    proposed["days"][0]["items"][0]["title"] = "成都人民公园"
    proposed["days"][1]["items"] = []
    before = deepcopy(proposed)

    _restore_requested_day_items(original, proposed, "想去人民公园。", {"/days/1/items"})

    assert proposed == before


def test_new_map_record_for_the_same_provider_poi_still_counts_as_same_identity():
    original = _original()
    proposed = deepcopy(original)
    proposed["map_places"].append({
        "id": "park-new-query", "name": "成都人民公园", "query_name": "人民公园", "poi_id": "poi-park-a",
    })
    proposed["days"][0]["items"][0]["place_ids"] = ["park-new-query"]
    proposed["days"][1]["items"] = []
    before = deepcopy(proposed)

    _restore_requested_day_items(original, proposed, "想去人民公园。", {"/days/1/items"})

    assert proposed == before


def test_same_parent_title_cannot_use_child_poi_evidence_as_coverage():
    original = _original()
    proposed = deepcopy(original)
    proposed["map_places"].append({
        "id": "tea-child", "name": "鹤鸣茶社", "query_name": "鹤鸣茶社", "poi_id": "poi-tea",
    })
    proposed["days"][0]["items"][0]["place_ids"] = ["tea-child"]
    proposed["days"][1]["items"] = []

    _restore_requested_day_items(original, proposed, "想去人民公园。", {"/days/1/items"})

    assert proposed["days"][1]["items"] == original["days"][1]["items"]


def test_pending_correct_title_remains_a_schedule_without_inventing_verified_ids():
    original = _original()
    proposed = deepcopy(original)
    proposed["days"][0]["items"][0]["place_ids"] = []
    proposed["days"][1]["items"] = []
    before = deepcopy(proposed)

    _restore_requested_day_items(original, proposed, "想去人民公园。", {"/days/1/items"})

    assert proposed == before


def test_whole_trip_date_range_in_one_clause_does_not_pin_each_old_park_visit():
    original = _original()
    proposed = deepcopy(original)
    proposed["days"][1]["items"] = []

    _restore_requested_day_items(
        original, proposed, "2026年11月24日至2026年11月25日想去人民公园。", {"/days/1/items"},
    )

    assert proposed["days"][1]["items"] == []

