"""地图补全后产生的时间重叠由系统顺延消除，但绝不挪动已核验或固定时段。"""

from agent.itinerary.pipeline import _resolve_day_item_overlaps
from agent.schemas import Itinerary


def _item(time_slot, title="活动", kind="activity", **extra):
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


def _itinerary(items):
    return Itinerary.model_validate({
        "answer": "概览：x。交通方案：x。逐日安排：x。提醒与未确认项：x。",
        "request_summary": {
            "origin": "上海",
            "destination": "苏州",
            "start_date": "2026-11-02",
            "end_date": "2026-11-02",
        },
        "transport": [],
        "days": [{"date": "2026-11-02", "items": items}],
    })


def test_overlapping_inferred_item_is_pushed_back_with_duration_kept():
    itinerary = _itinerary([
        _item("09:00-10:30", "拙政园"),
        _item("10:00-11:00", "平江路"),
    ])
    _resolve_day_item_overlaps(itinerary)
    items = itinerary.days[0].items
    assert items[0].time_slot == "09:00-10:30"
    assert items[1].time_slot == "10:30-11:30"
    assert items[1].duration_min == 60


def test_tool_backed_item_is_never_moved():
    itinerary = _itinerary([
        _item("09:00-10:30", "拙政园"),
        _item(
            "10:00-11:00",
            "苏州博物馆",
            source={"kind": "tool", "tool": "data__amap_route", "evidence_id": "e1"},
        ),
    ])
    _resolve_day_item_overlaps(itinerary)
    assert itinerary.days[0].items[1].time_slot == "10:00-11:00"


def test_fixed_time_item_is_never_moved():
    itinerary = _itinerary([
        _item("09:00-10:30", "拙政园"),
        _item("10:00-11:00", "预约参观", fixed_time=True),
    ])
    _resolve_day_item_overlaps(itinerary)
    assert itinerary.days[0].items[1].time_slot == "10:00-11:00"


def test_non_overlapping_schedule_is_untouched():
    itinerary = _itinerary([
        _item("09:00-10:00", "拙政园"),
        _item("10:00-11:00", "平江路"),
    ])
    before = [item.time_slot for item in itinerary.days[0].items]
    _resolve_day_item_overlaps(itinerary)
    assert [item.time_slot for item in itinerary.days[0].items] == before


def test_item_that_cannot_fit_in_the_day_is_left_alone():
    # 顺延会跨过 24:00：保持原样，交给校验器如实报错，不硬塞。
    itinerary = _itinerary([
        _item("22:00-23:30", "夜游"),
        _item("23:00-24:00", "返程准备"),
    ])
    _resolve_day_item_overlaps(itinerary)
    assert itinerary.days[0].items[1].time_slot == "23:00-24:00"
