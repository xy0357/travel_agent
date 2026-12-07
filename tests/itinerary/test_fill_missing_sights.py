"""每日景点数低于下限时，用本轮已核验地点补 rest 槽位；找不到就不编。"""

import pytest

from agent.itinerary.pipeline import _fill_missing_sights, finalize_output
from agent.itinerary.validation import check_itinerary
from agent.schemas import Itinerary
from tests.itinerary.test_map_completion import geo_messages


def _item(time_slot, title, kind="activity", **extra):
    item = {
        "time_slot": time_slot,
        "title": title,
        "kind": kind,
        "duration_min": 60,
        "tips": "按需安排。",
        "source": {"kind": "inference"},
    }
    item.update(extra)
    return item


def _itinerary(items, places, preferences=None):
    return Itinerary.model_validate({
        "answer": "概览：x。交通方案：x。逐日安排：x。提醒与未确认项：x。",
        "request_summary": {
            "origin": "南京",
            "destination": "上海",
            "start_date": "2026-11-03",
            "end_date": "2026-11-03",
            "preferences": preferences or ["每天只安排2至3个景点"],
        },
        "map_places": places,
        "transport": [],
        "days": [{"date": "2026-11-03", "items": items}],
    })


def _place(name, pid):
    return {
        "id": pid,
        "name": name,
        "geo": {"lng": 121.4, "lat": 31.2},
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": pid},
        "day_indexes": [0],
    }


MESSAGES = [{"role": "user", "content": "每天只安排2至3个景点"}]


def test_rest_slot_is_filled_with_a_verified_place():
    itinerary = _itinerary(
        [
            _item("08:30-12:00", "外滩", kind="attraction"),
            _item("14:00-17:00", "市区自由活动/休息", kind="rest"),
        ],
        [_place("豫园", "p1"), _place("南京路", "p2")],
    )
    _fill_missing_sights(itinerary, MESSAGES)
    titles = [item.title for item in itinerary.days[0].items]
    assert "豫园" in titles
    filled = next(item for item in itinerary.days[0].items if item.title == "豫园")
    assert filled.kind == "sightseeing"
    assert filled.place_ids == ["p1"]
    # 地点来自已核验结果，但时段与游览安排仍是推断。
    assert filled.source.kind == "inference"
    assert filled.source.evidence_id is None


def test_no_available_place_means_no_invention():
    itinerary = _itinerary(
        [
            _item("08:30-12:00", "外滩", kind="attraction"),
            _item("14:00-17:00", "市区自由活动/休息", kind="rest"),
        ],
        [],
    )
    _fill_missing_sights(itinerary, MESSAGES)
    assert [item.title for item in itinerary.days[0].items] == ["外滩", "市区自由活动/休息"]


def test_already_at_minimum_is_untouched():
    itinerary = _itinerary(
        [
            _item("08:30-12:00", "外滩", kind="attraction"),
            _item("13:00-15:00", "豫园", kind="attraction"),
            _item("15:00-17:00", "自由活动", kind="rest"),
        ],
        [_place("南京路", "p2")],
    )
    _fill_missing_sights(itinerary, MESSAGES)
    assert itinerary.days[0].items[2].title == "自由活动"


def test_fixed_rest_slot_is_never_replaced():
    itinerary = _itinerary(
        [
            _item("08:30-12:00", "外滩", kind="attraction"),
            _item("14:00-17:00", "酒店休息", kind="rest", fixed_time=True),
        ],
        [_place("豫园", "p1")],
    )
    _fill_missing_sights(itinerary, MESSAGES)
    assert itinerary.days[0].items[1].title == "酒店休息"


@pytest.mark.parametrize("title", ["午间休息", "自由活动"])
def test_requested_midday_rest_is_not_replaced(title):
    itinerary = _itinerary(
        [_item("09:00-11:00", "外滩", kind="attraction"), _item("12:00-13:00", title, kind="rest")],
        [_place("豫园", "p1")],
    )
    _fill_missing_sights(itinerary, [{"role": "user", "content": "每天2至3个景点，午间休息。"}])
    assert itinerary.days[0].items[1].title == title


@pytest.mark.parametrize("name", ["杭州东站", "萧山机场", "西湖酒店", "景区停车场"])
def test_non_sight_map_place_is_not_used_to_fill_sight_quota(name):
    itinerary = _itinerary(
        [_item("09:00-11:00", "外滩", kind="attraction"), _item("14:00-15:00", "自由活动", kind="rest")],
        [_place(name, "p1")],
    )
    _fill_missing_sights(itinerary, MESSAGES)
    assert itinerary.days[0].items[1].title == "自由活动"


def test_geocoded_transport_facility_is_not_used_as_sight_even_with_generic_name():
    itinerary = _itinerary(
        [_item("09:00-11:00", "外滩", kind="attraction"), _item("14:00-15:00", "自由活动", kind="rest")],
        [_place("朝阳广场", "geo")],
    )
    messages = MESSAGES + geo_messages("朝阳广场", candidates=[{
        "name": "朝阳广场", "level": "兴趣点", "type": "交通设施服务;火车站;火车站",
        "location": "120.15,30.24",
    }])
    _fill_missing_sights(itinerary, messages)
    assert itinerary.days[0].items[1].title == "自由活动"


def test_explicitly_excluded_sight_is_not_used_to_fill_quota():
    itinerary = _itinerary(
        [_item("09:00-11:00", "外滩", kind="attraction"), _item("14:00-15:00", "自由活动", kind="rest")],
        [_place("豫园", "p1")],
    )
    _fill_missing_sights(itinerary, [{"role": "user", "content": "每天2至3个景点，不去豫园。"}])
    assert itinerary.days[0].items[1].title == "自由活动"


@pytest.mark.parametrize("has_evidence", [False, True])
def test_finalize_fills_minimum_only_with_map_evidence(sample_itinerary, has_evidence):
    query = "杭州一日游，每天安排2至3个景点。"
    sample_itinerary["days"][0]["items"].append(
        _item("14:00-16:00", "自由活动/休息", kind="rest", duration_min=120)
    )
    # 已定位的接驳端点可以作为未使用景点补位，不能凭空新增地点。
    sample_itinerary["transport"][0]["from_name"] = "孤山"
    messages = [{"role": "user", "content": query}]
    if has_evidence:
        messages += geo_messages("西湖")
        extra = geo_messages("孤山")
        extra[0]["tool_calls"][0]["id"] = "geo-gushan"
        extra[1]["tool_call_id"] = "geo-gushan"
        messages += extra

    finalized, _ = finalize_output(sample_itinerary, messages)
    checked = check_itinerary(finalized, query=query, messages=messages)
    errors = [error for error in checked["field_errors"] if error.get("code") == "daily_sight_count"]
    if has_evidence:
        assert errors == []
        filled = finalized["days"][0]["items"][1]
        assert filled["title"] == "孤山"
        assert filled["place_ids"]
        assert filled["source"]["kind"] == "inference"
    else:
        assert len(errors) == 1
        assert finalized["days"][0]["items"][1]["kind"] == "rest"
