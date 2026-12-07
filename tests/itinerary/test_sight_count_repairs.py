"""每日景点计数、补位与超额提示。"""

from copy import deepcopy

from agent.itinerary.pipeline import finalize_output
from agent.itinerary.repairs import _apply_daily_sight_trim
from agent.itinerary.validation import apply_safe_sight_count_repairs, check_itinerary
from agent.maps.places import activity_places


def _sight(title: str, time_slot: str, kind: str = "sightseeing", **extra):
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


def _payload(items, preferences=None):
    return {
        "answer": "概览：测试。交通方案：铁路。逐日安排：见下。提醒与未确认项：无。",
        "request_summary": {
            "origin": "上海",
            "destination": "杭州",
            "start_date": "2026-11-04",
            "end_date": "2026-11-04",
            "travelers": 2,
            "preferences": preferences if preferences is not None else ["每天安排2至3个景点"],
        },
        "transport": [],
        "days": [{"date": "2026-11-04", "items": items}],
    }


def test_meal_and_midday_rest_are_neither_a_sight_nor_trimmed():
    items = [
        _sight("西湖", "08:30-09:30"),
        _sight("三潭印月", "09:30-10:30"),
        _sight("花港观鱼", "10:30-11:30"),
        _sight("午餐与午休（湖滨步行街）", "11:30-13:30", kind="activity", duration_min=120),
    ]
    query = "想去西湖，每天安排2至3个景点，午间休息。"
    payload = _payload(items)
    assert activity_places("午餐与午休（湖滨步行街）", "activity") == []
    assert not any(error["code"] == "daily_sight_count" for error in check_itinerary(payload, query=query)["field_errors"])
    result = apply_safe_sight_count_repairs(payload, query=query)
    assert result["days"][0]["items"] == items


def test_explicit_daily_cap_requests_revision_while_recommendations_stay_advisory():
    from agent.planning.requests import requested_place_checklist

    items = [
        _sight(name, slot) for name, slot in zip(
            ["西湖", "孤山", "曲院风荷", "郭庄"],
            ["09:00-10:00", "10:00-11:00", "13:00-14:00", "14:00-15:00"],
            strict=True,
        )
    ]
    payload = _payload(items)
    strict = check_itinerary(payload, query="杭州，每天只安排2至3个景点。")
    assert any(error["code"] == "daily_sight_count" and error["actual"] == 4
               and error["path"] == "/days/0/items" for error in strict["field_errors"])
    assert not any(error["code"] == "daily_sight_count" for error in check_itinerary(
        payload, query="杭州，每天安排2至3个景点。"
    )["field_errors"])
    assert "每天只安排2至3个实际景点" in requested_place_checklist("杭州，每天只安排2至3个景点。")
    assert requested_place_checklist("杭州，每天安排2至3个景点。") == ""


def test_placeholder_sight_count_repair_targets_the_vague_slot():
    payload = _payload([
        _sight("孤山", "09:00-11:00", duration_min=120),
        _sight("杭州东站周边补充游览（待定）", "14:00-15:00"),
    ])
    result = check_itinerary(payload, query="杭州，每天只安排2至3个景点。")
    error = next(error for error in result["field_errors"] if error["code"] == "daily_sight_count")
    assert error["actual"] == 1
    assert [change["path"] for change in error["suggested_changes"]] == ["/days/0/items/1"]


def test_missing_sight_has_a_morning_option_without_replacing_meal_or_rest():
    items = [
        _sight("午餐", "12:00-13:00", kind="meal"),
        _sight("孤山", "13:00-14:30"),
        _sight("午休与休息", "14:30-15:30", kind="rest"),
        _sight("杭州东站→上海虹桥站", "17:13-18:28", kind="transport",
               source={"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train"}),
    ]
    query = "一天杭州行程，每天安排2至3个景点，保留午休。"
    result = check_itinerary(_payload(items), query=query)
    error = next(error for error in result["field_errors"] if error.get("code") == "daily_sight_count")
    assert error["candidate_visit_window"] == "08:30-09:30"
    assert not error["suggested_changes"]


def test_requested_places_are_never_removed():
    items = [
        _sight("西湖", "09:00-10:00"),
        _sight("孤山", "10:00-11:00"),
        _sight("灵隐寺", "11:00-12:00"),
        _sight("雷峰塔", "13:00-14:00"),
    ]
    # 用户点名西湖与孤山：即使它们排在后面也不能删。
    payload = _payload(items, preferences=["每天安排2至3个景点", "想去西湖和孤山"])
    result = apply_safe_sight_count_repairs(payload)
    kept = [item["title"] for item in result["days"][0]["items"]]
    assert "西湖" in kept and "孤山" in kept


def test_rail_backed_item_is_never_trimmed():
    items = [
        _sight("西湖", "09:00-10:00"),
        _sight("孤山", "10:00-11:00"),
        _sight("灵隐寺", "11:00-12:00"),
        _sight(
            "雷峰塔",
            "13:00-14:00",
            source={"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "e2"},
        ),
    ]
    result = apply_safe_sight_count_repairs(_payload(items))
    kept = [item["title"] for item in result["days"][0]["items"]]
    assert "雷峰塔" in kept, "班次类硬事实不参与配额取舍"


def test_no_upper_bound_means_no_change():
    items = [_sight(name, f"{hour:02d}:00-{hour + 1:02d}:00") for hour, name in
             [(9, "西湖"), (10, "孤山"), (11, "灵隐寺"), (13, "雷峰塔")]]
    payload = _payload(items, preferences=["慢慢玩"])
    before = deepcopy(payload)
    assert apply_safe_sight_count_repairs(payload) == before


def test_other_errors_present_means_no_repair():
    # 同时还有 day_too_long 时不动手，避免与别的修复互相打架。
    items = [_sight(name, "09:00-10:00") for name in ("西湖", "孤山", "灵隐寺", "雷峰塔")]
    payload = _payload(items)
    payload["days"][0]["items"][0]["time_slot"] = "08:00-23:00"
    payload["days"][0]["items"][0]["duration_min"] = 900
    before = deepcopy(payload)
    assert apply_safe_sight_count_repairs(payload) == before


def test_over_limit_sights_preserved_and_reported(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    first = draft['days'][0]['items'][0]
    draft['days'][0]['items'] = []
    for i, title in enumerate(['西湖', '孤山', '雷峰塔', '灵隐寺']):
        item = deepcopy(first)
        item.update(title=title, time_slot=f'{9+i:02d}:00-{9+i:02d}:30', duration_min=30, geo=None, place_ids=[], source={'kind': 'inference'})
        draft['days'][0]['items'].append(item)
    query = '每天安排2至3个景点'
    assert not any(e['code'] in {'daily_sight_count', 'daily_sight_count_over_constrained'} for e in check_itinerary(draft, query=query)['field_errors'])
    result, _ = finalize_output(draft, [{'role': 'user', 'content': query}])
    assert [i['title'] for i in result['days'][0]['items']] == ['西湖', '孤山', '雷峰塔', '灵隐寺']
    assert '推荐' in result['answer'] and '4个' in result['answer']


def _trim_payload():
    return {"days": [{"items": [
        {"title": "拙政园", "kind": "activity"},
        {"title": "狮子林", "kind": "activity"},
        {"title": "平江路", "kind": "activity"},
        {"title": "山塘街", "kind": "activity"},
    ]}]}


def _trim_error(path="/days/0/items/3"):
    return {
        "code": "daily_sight_count",
        "message": "当前有4个去重景点，用户要求每天安排2至3个景点；请删减实际可定位的景点",
        "suggested_changes": [{
            "path": path,
            "value": {"title": "自由活动/休息", "kind": "rest", "fixed_time": False},
            "reason": "保留为休息或机动时段，不计入景点数量。",
        }],
    }


def test_over_limit_sight_becomes_rest():
    payload = _trim_payload()
    _apply_daily_sight_trim(payload, [_trim_error()])
    assert payload["days"][0]["items"][3]["kind"] == "rest"


def test_under_limit_messages_are_ignored():
    payload = _trim_payload()
    error = _trim_error()
    error["message"] = "当前有1个去重景点，用户要求每天安排2至3个景点；请增加实际可定位的景点"
    _apply_daily_sight_trim(payload, [error])
    assert payload["days"][0]["items"][3]["kind"] == "activity"


def test_non_rest_suggestions_are_ignored():
    payload = _trim_payload()
    error = _trim_error()
    error["suggested_changes"][0]["value"] = {"title": "新景点", "kind": "activity"}
    _apply_daily_sight_trim(payload, [error])
    assert payload["days"][0]["items"][3]["title"] == "山塘街"


def test_out_of_range_paths_are_skipped():
    payload = _trim_payload()
    _apply_daily_sight_trim(payload, [_trim_error("/days/0/items/9")])
    assert payload["days"][0]["items"][3]["kind"] == "activity"
