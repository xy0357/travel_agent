"""两处确定性归一：日期前缀、超长日程的联合压缩。"""

from agent.itinerary.validation import (
    check_itinerary,
    normalize_day_date_labels,
    shorten_day_overages_flexibly,
)


def _payload(items, *, start="2026-11-05"):
    return {
        "answer": "概览：x。交通方案：x。逐日安排：x。提醒与未确认项：x。",
        "request_summary": {
            "origin": "北京",
            "destination": "西安",
            "start_date": start,
            "end_date": "2026-11-06",
            "travelers": 2,
        },
        "transport": [],
        "days": [{"date": start, "items": items}],
    }


def _sight(time_slot, duration, title, **extra):
    item = {
        "time_slot": time_slot,
        "title": title,
        "kind": "attraction",
        "duration_min": duration,
        "tips": "按需安排，注意开放时间与排队情况。",
        "source": {"kind": "inference"},
    }
    item.update(extra)
    return item


# ---- 日期前缀归一 ----


def test_day_label_prefix_is_stripped_from_a_real_date():
    payload = {"days": [{"date": "第1天 2026-11-02"}, {"date": "第2天 2026-11-01"}]}
    result = normalize_day_date_labels(payload)
    assert [day["date"] for day in result["days"]] == ["2026-11-02", "2026-11-01"]


def test_bare_day_label_is_left_alone():
    # 单独写「第1天」表示日期未定，是合法形态，不能剥成空串。
    payload = {"days": [{"date": "第1天"}]}
    assert normalize_day_date_labels(payload)["days"][0]["date"] == "第1天"


def test_english_day_label_prefix_is_also_stripped():
    payload = {"days": [{"date": "Day 3 2026-11-05"}]}
    assert normalize_day_date_labels(payload)["days"][0]["date"] == "2026-11-05"


def test_plain_date_and_garbage_are_untouched():
    payload = {"days": [{"date": "2026-11-02"}, {"date": "待定"}]}
    result = normalize_day_date_labels(payload)
    assert [day["date"] for day in result["days"]] == ["2026-11-02", "待定"]


def test_known_dates_fill_only_missing_or_matching_day_labels():
    expected = ["2026-11-21", "2026-11-22", "2026-11-23", "2026-11-24"]
    draft = {"days": [{"date": "第1天"}, {}, {"date": "2026-11-21"}, {"date": "Day 2"}]}
    normalized = normalize_day_date_labels(draft, expected_dates=expected)
    assert [day["date"] for day in normalized["days"]] == [
        "2026-11-21", "2026-11-22", "2026-11-21", "Day 2",
    ]
    assert draft["days"][0]["date"] == "第1天"
    assert normalize_day_date_labels(draft, expected_dates=expected[:2]) == draft


# ---- 超长日程联合压缩 ----


def test_overage_is_cut_from_multiple_flexible_items():
    # 真实样本：一天 817 分钟，超出 97；校验器没给出任何建议。
    items = [
        _sight("07:00-12:00", 300, "大雁塔"),
        _sight("12:00-17:00", 300, "西安城墙"),
        _sight("17:00-20:37", 217, "回民街"),
    ]
    payload = _payload(items)
    assert any(
        error["code"] == "day_too_long"
        for error in check_itinerary(payload)["field_errors"]
    )
    result = shorten_day_overages_flexibly(payload)
    assert sum(item["duration_min"] for item in result["days"][0]["items"]) == 720
    assert not any(
        error["code"] == "day_too_long"
        for error in check_itinerary(result)["field_errors"]
    )


def test_tool_fixed_meal_and_stay_items_are_never_shortened():
    items = [
        _sight("06:00-09:00", 180, "高铁到站", kind="transport",
               source={"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "e1"}),
        _sight("09:00-16:00", 420, "预约参观", fixed_time=True),
        _sight("16:00-17:30", 90, "午餐", kind="meal"),
        _sight("17:30-19:00", 90, "酒店入住", kind="stay"),
        _sight("19:00-22:00", 180, "夜市"),
    ]
    payload = _payload(items)
    result = shorten_day_overages_flexibly(payload)
    kept = {item["title"]: item["duration_min"] for item in result["days"][0]["items"]}
    assert kept["高铁到站"] == 180
    assert kept["预约参观"] == 420
    assert kept["午餐"] == 90
    assert kept["酒店入住"] == 90
    assert kept["夜市"] < 180  # 唯一可压的那项


def test_each_item_keeps_a_thirty_minute_floor():
    items = [
        _sight("08:00-18:00", 600, "甲"),
        _sight("18:00-20:30", 150, "乙"),
    ]
    payload = _payload(items)
    result = shorten_day_overages_flexibly(payload)
    assert all(item["duration_min"] >= 30 for item in result["days"][0]["items"])


def test_day_within_budget_is_untouched():
    items = [_sight("09:00-12:00", 180, "大雁塔")]
    payload = _payload(items)
    assert shorten_day_overages_flexibly(payload) == payload
