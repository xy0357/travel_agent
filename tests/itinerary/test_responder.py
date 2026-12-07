"""Stage 4 双通道输出校验测试。"""

import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta


def budget_values(value):
    if isinstance(value, dict):
        return {key: budget_values(item) for key, item in value.items() if key not in {"id", "unit_price_cny", "quantity", "unit", "basis", "product_id", "applies_to", "unpriced_count"}}
    return [budget_values(item) for item in value] if isinstance(value, list) else value


import pytest

from agent.itinerary.evidence import iter_facts
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.quality import ANSWER_MAX_CHARS, detail_issues
from agent.itinerary.rendering import (
    coerce_types,
    prepare_local_itinerary,
    render_itinerary_answer,
)


def test_numeric_text_fields_and_source_names_remain_strings():
    raw = {"source": {"tool": "12306"}, "title": "12306", "unconfirmed": ["12306"],
           "date": "2026/10/13", "duration_min": "30", "distance_km": "12.4"}
    fixed = coerce_types(raw)
    assert fixed["source"]["tool"] == "12306"
    assert fixed["title"] == "12306"
    assert fixed["unconfirmed"] == ["12306"]
    assert fixed["date"] == "2026-10-13"
    assert fixed["duration_min"] == 30 and fixed["distance_km"] == 12.4
from agent.schemas import BudgetEstimate, Itinerary


def _current_route_fixture(sample_itinerary):
    from copy import deepcopy

    raw = deepcopy(sample_itinerary)
    raw["map_places"] = [
        {"id": "lake", "name": "西湖", "geo": {"lng": 120.1, "lat": 30.1}, "day_indexes": [0],
         "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-lake"}},
        {"id": "hill", "name": "孤山", "geo": {"lng": 120.11, "lat": 30.11}, "day_indexes": [0],
         "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-hill"}},
    ]
    raw["days"][0]["items"] = [
        {"title": "西湖", "kind": "activity", "time_slot": "09:00-10:00", "duration_min": 60,
         "place_ids": ["lake"], "tips": "湖边慢游", "source": {"kind": "inference"}},
        {"title": "孤山", "kind": "activity", "time_slot": "11:00-12:00", "duration_min": 60,
         "place_ids": ["hill"], "tips": "园内漫步", "source": {"kind": "inference"}},
    ]
    raw["transport"] = [{"from_name": "西湖", "to_name": "孤山", "from_place_id": "lake", "to_place_id": "hill",
                         "day_index": 0, "mode": "walking", "duration_min": 15,
                         "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route-lake-hill"}}]
    return raw


def test_final_current_notes_remove_resolved_route_warning_and_preserve_unknowns(sample_itinerary):
    from agent.itinerary.pipeline import _finalize_answer

    raw = _current_route_fixture(sample_itinerary)
    raw["unconfirmed"] = ["西湖→孤山 没有可用于排期校验的已核验路线耗时。",
                          "开放与预约待核验：孤山。", "住宿价格待确认", "用户备注：沿湖路线仍想再看看"]
    result = _finalize_answer(Itinerary.model_validate(raw), [], True, [])
    assert not any("没有可用于排期校验" in note for note in result.unconfirmed)
    assert "开放与预约待核验：孤山。" in result.unconfirmed
    assert "住宿价格待确认" in result.unconfirmed
    assert "用户备注：沿湖路线仍想再看看" in result.unconfirmed
    assert _finalize_answer(result.model_copy(deep=True), [], True, []).model_dump() == result.model_dump()


def test_final_current_notes_reopen_warning_when_route_evidence_is_missing(sample_itinerary):
    from agent.itinerary.pipeline import _finalize_answer

    raw = _current_route_fixture(sample_itinerary)
    raw["transport"] = []
    result = _finalize_answer(Itinerary.model_validate(raw), [], True, [])
    warnings = [note for note in result.unconfirmed if "没有可用于排期校验" in note]
    assert len(warnings) == 1
    again = _finalize_answer(result.model_copy(deep=True), [], True, [])
    assert again.unconfirmed == result.unconfirmed


def test_final_current_notes_keep_next_day_route_gap(sample_itinerary):
    from agent.itinerary.pipeline import _finalize_answer

    raw = _current_route_fixture(sample_itinerary)
    second = deepcopy(raw["days"][0])
    second["date"] = "2026-10-02"
    raw["days"].append(second)
    for place in raw["map_places"]:
        place["day_indexes"] = [0, 1]
    result = _finalize_answer(Itinerary.model_validate(raw), [], True, [])
    assert any("没有可用于排期校验" in note for note in result.unconfirmed)


def test_final_current_experience_notes_disappear_after_meal_is_added(sample_itinerary):
    from agent.itinerary.pipeline import _finalize_answer

    raw = _current_route_fixture(sample_itinerary)
    raw["days"][0]["items"].append({"title": "午餐", "kind": "meal", "time_slot": "12:00-13:00",
                                    "duration_min": 60, "tips": "就近用餐", "source": {"kind": "inference"}})
    raw["unconfirmed"] = ["行程体验待优化：第1天缺少午餐时段；预留就近用餐，不编造餐厅或价格。"]
    result = _finalize_answer(Itinerary.model_validate(raw), [], True, [])
    assert not any(note.startswith("行程体验待优化：") for note in result.unconfirmed)


def test_exports_use_final_notes_and_activity_data(sample_itinerary):
    from agent.itinerary.exports import format_itinerary_ics, format_itinerary_markdown
    from agent.itinerary.pipeline import _finalize_answer

    raw = _current_route_fixture(sample_itinerary)
    raw["unconfirmed"] = ["西湖→孤山 没有可用于排期校验的已核验路线耗时。", "住宿价格待确认"]
    current = _finalize_answer(Itinerary.model_validate(raw), [], True, []).model_dump(mode="json")
    markdown = format_itinerary_markdown({"run_id": "current-notes"}, current)
    assert "没有可用于排期校验" not in markdown
    assert "住宿价格待确认" in markdown
    calendar = format_itinerary_ics({"run_id": "current-notes"}, current)
    assert calendar.event_count == 2
    assert "湖边慢游" in calendar.content.replace("\r\n ", "")


def test_sight_count_uses_poi_identity_in_validator_and_rebuilt_advisories(sample_itinerary):
    from agent.itinerary.pipeline import _rebuild_sight_advisories
    from agent.itinerary.validation import check_itinerary

    raw = _current_route_fixture(sample_itinerary)
    raw["days"][0]["items"][1].update(title="西湖湖滨", place_ids=["lake"])
    query = "杭州一日游，每天安排2至3个景点"
    checked = check_itinerary(raw, query=query, require_answer_structure=False)
    error = next(e for e in checked["field_errors"] if e["code"] == "daily_sight_count")
    assert error["actual"] == 1
    itinerary = Itinerary.model_validate(raw)
    _rebuild_sight_advisories(itinerary, [{"role": "user", "content": "每天最多1个景点"}])
    assert not any(a.get("code") == "daily_sights_exceeded" for a in itinerary.advisories)


def test_rebuilding_sight_advisories_preserves_current_route_findings(sample_itinerary):
    from agent.itinerary.pipeline import _rebuild_sight_advisories

    itinerary = Itinerary.model_validate(_current_route_fixture(sample_itinerary))
    finding = {"code": "route_order_unverified", "managed_by": "current_findings", "message": "地点次序待确认"}
    itinerary.advisories = [finding, {"code": "daily_sights_exceeded", "message": "旧景点超限"}]
    _rebuild_sight_advisories(itinerary, [])
    assert itinerary.advisories == [finding]


def test_finalization_preserves_unknown_user_advisories(sample_itinerary):
    from agent.itinerary.pipeline import _rebuild_sight_advisories

    itinerary = Itinerary.model_validate(_current_route_fixture(sample_itinerary))
    note = {"code": "user_note", "message": "请保留我的预约注意事项", "source": "user"}
    itinerary.advisories = [note]
    _rebuild_sight_advisories(itinerary, [])
    assert itinerary.advisories == [note]


def test_current_findings_preserve_unrecognized_legacy_experience_note(sample_itinerary):
    from agent.itinerary.pipeline import _finalize_answer

    raw = _current_route_fixture(sample_itinerary)
    raw["unconfirmed"] = ["行程体验待优化：用户另记轮椅租借地点", "行程体验待优化：第1天缺少午餐时段；预留就近用餐，不编造餐厅或价格。"]
    raw["days"][0]["items"].append({"title": "午餐", "kind": "meal", "time_slot": "12:00-13:00",
                                    "duration_min": 60, "tips": "就近用餐", "source": {"kind": "inference"}})
    result = _finalize_answer(Itinerary.model_validate(raw), [], True, [])
    assert result.unconfirmed == ["行程体验待优化：用户另记轮椅租借地点"]


def test_verified_routes_retire_only_the_exact_generated_research_phase_notice(sample_itinerary):
    from agent.itinerary.pipeline import _refresh_current_findings
    from agent.itinerary.schedule import required_transport

    itinerary = Itinerary.model_validate(_current_route_fixture(sample_itinerary))
    itinerary.transport_coverage = required_transport(itinerary)
    for row in itinerary.transport_coverage:
        row.status, row.evidence_id = "verified", "route-lake-hill"
    phase = "本地必查资料阶段已结束，该项保留待确认；具体点位和路线由行程草稿后的地图补查核验，不继续重复查询。"
    itinerary.unconfirmed = [f"s4：查询路线未能核验；{phase}", "用户备注：小红书路线查询失败先保留"]
    _refresh_current_findings(itinerary, [], [])
    assert not any(phase in note for note in itinerary.unconfirmed)
    assert "用户备注：小红书路线查询失败先保留" in itinerary.unconfirmed


def test_multiple_return_adjustments_are_summarized_without_losing_confirmation(sample_itinerary):
    from agent.itinerary.pipeline import _refresh_current_findings

    itinerary = Itinerary.model_validate(_current_route_fixture(sample_itinerary))
    itinerary.unconfirmed = [
        "第1天返程衔接需要压缩未锁定游览共10分钟（外滩夜景缩短10分钟），后续餐休及游览时段已前移；请确认是否接受此节奏。",
        "第1天返程衔接需要压缩未锁定游览共43分钟（外滩夜景缩短43分钟），后续餐休及游览时段已前移；请确认是否接受此节奏。",
    ]
    _refresh_current_findings(itinerary, [], [])
    notes = [n for n in itinerary.unconfirmed if "返程衔接" in n]
    assert len(notes) == 1 and "请确认" in notes[0] and "当前日程" in notes[0]


def test_current_findings_retire_repaired_hard_conflict_and_keep_unknown_note(sample_itinerary):
    from agent.itinerary.pipeline import _finalize_answer

    raw = _current_route_fixture(sample_itinerary)
    raw["days"][0]["items"] = [{"title": "西湖&孤山", "kind": "activity", "place_ids": ["lake", "hill"],
                                 "time_slot": "09:00-09:10", "duration_min": 10, "fixed_time": True,
                                 "tips": "固定时段", "source": {"kind": "inference"}}]
    itinerary = _finalize_answer(Itinerary.model_validate(raw), [], True, [])
    assert any(note.startswith("行程排期冲突：") for note in itinerary.unconfirmed)
    itinerary.days[0].items[0].time_slot = "09:00-12:00"
    itinerary.days[0].items[0].duration_min = 180
    itinerary.unconfirmed.append("行程排期冲突：用户记录，需携带预约凭证")
    result = _finalize_answer(itinerary, [], True, [])
    assert [n for n in result.unconfirmed if n.startswith("行程排期冲突：")] == ["行程排期冲突：用户记录，需携带预约凭证"]


def test_destination_mismatch_is_reported_against_original_request(sample_itinerary):
    sample_itinerary["request_summary"]["destination"] = "重庆市"
    result, issues = finalize_output(sample_itinerary, [{"role": "user", "content": "出发地：广东省 / 深圳市\n\n想去厦门玩3天"}])
    assert "request_mismatch: destination" in issues
    assert any("本次需求是厦门" in item for item in result["unconfirmed"])


def test_compound_activity_label_is_normalized_to_requested_city(sample_itinerary):
    sample_itinerary["request_summary"]["destination"] = "苏州逛园林"
    result, issues = finalize_output(
        sample_itinerary,
        [{"role": "user", "content": "总预算800元，按前面说的苏州当天往返，安排拙政园和平江路。"}],
    )
    assert result["request_summary"]["destination"] == "苏州"
    assert "request_mismatch: destination" not in issues


@pytest.mark.parametrize("origin", ["广东省深圳市", "广东省 / 深圳市", "深圳市"])
def test_province_city_origin_matches_local_departure(sample_itinerary, origin):
    sample_itinerary["request_summary"]["origin"] = origin
    sample_itinerary["transport"][0]["from_name"] = "深圳市内住处"
    itinerary = Itinerary.model_validate(sample_itinerary)
    assert not any("首段交通" in issue for issue in detail_issues(itinerary))
    itinerary.transport[0].from_name = "杭州东站"
    assert any("首段交通" in issue for issue in detail_issues(itinerary))


def test_pending_rail_leg_can_be_reported_without_invented_schedule(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["transport"] = [{
        "mode": "铁路", "from_name": "苏州南站", "to_name": "上海松江站",
        "summary": "返程班次、时刻和票价待核验。",
        "source": {"kind": "knowledge"},
    }]
    itinerary = Itinerary.model_validate(raw)

    issues = detail_issues(itinerary)

    assert not any(issue.startswith("detail_incomplete: transport[0]") for issue in issues)


def test_failed_rail_placeholder_keeps_mode_without_inventing_transport_details(sample_itinerary):
    leg = sample_itinerary["transport"][0]
    leg.update(mode="待确认", source={"kind": "tool", "tool": "rail__get-tickets"})
    messages = [{"role": "tool", "content": json.dumps({
        "tool": "rail__get-tickets", "ok": False, "error": {"code": "TOOL_ERROR"},
    })}]

    result, issues = finalize_output(sample_itinerary, messages)

    pending = result["transport"][0]
    assert pending["mode"] == "rail"
    assert pending["source"]["kind"] != "tool"
    assert pending["departure_window"] is None and pending["duration_min"] is None
    assert not pending["route_steps"] and not pending["alternatives"]
    assert not any(issue.startswith("detail_incomplete: transport[0]") for issue in issues)
    assert "rail_query_pending: transport[0]" in issues
    assert "rail_fact_unverified: transport[0]" not in issues


def test_budget_total_is_corrected_from_provided_line_items(sample_itinerary):
    sample_itinerary["budget_estimate"] = {"total_cny": 999, "breakdown": [{"item": "住宿", "amount_cny": 300}, {"item": "餐饮", "amount_cny": 120.5}]}
    itinerary, issues = finalize_output(sample_itinerary, [])
    assert itinerary["budget_estimate"]["total_cny"] == 420.5
    assert any(issue.startswith("budget_total_corrected:") for issue in issues)
    assert any("按分项金额修正" in note for note in itinerary["unconfirmed"])


def test_rail_estimate_without_a_selected_rail_leg_is_preserved(sample_itinerary):
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1020,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": "餐饮", "amount_cny": 220},
        ],
    }

    itinerary, _issues = finalize_output(
        sample_itinerary,
        [{"role": "user", "content": "当天往返，不住宿。"}],
    )

    assert itinerary["budget_estimate"]["total_cny"] == 1020


def test_explicit_no_stay_removes_only_an_independent_lodging_line(sample_itinerary):
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1320,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": "住宿（1晚）", "amount_cny": 300},
            {"item": "餐饮", "amount_cny": 220},
        ],
    }
    sample_itinerary["unconfirmed"] = ["铁路返程车次待确认"]

    itinerary, issues = finalize_output(
        sample_itinerary,
        [{"role": "user", "content": "苏州当天往返，不住宿。"}],
    )

    assert budget_values(itinerary["budget_estimate"]) == {
        "total_cny": 1020,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800.0},
            {"item": "餐饮", "amount_cny": 220.0},
        ],
    }
    assert "铁路返程车次待确认" in itinerary["unconfirmed"]
    assert any("移除独立住宿分项" in note for note in itinerary["unconfirmed"])
    assert "budget_lodging_removed: explicit no-stay request" in issues


@pytest.mark.parametrize(
    "line_item, confirmed_quote",
    [
        ("住宿及餐饮", False),
        ("住宿（已确认）", True),
    ],
)
def test_explicit_no_stay_preserves_ambiguous_or_confirmed_lodging_cost(
    sample_itinerary, line_item, confirmed_quote
):
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1000,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": line_item, "amount_cny": 200},
        ],
    }
    if confirmed_quote:
        sample_itinerary["travel_quotes"] = [{
            "category": "hotel", "status": "exact", "amount": 200,
            "unit": "room_night", "quantity": 1,
            "provider_id": "fixture-hotel",
            "evidence_id": "confirmed-hotel", "fetched_at": "2026-10-22T08:00:00Z",
        }]

    itinerary, issues = finalize_output(
        sample_itinerary,
        [{"role": "user", "content": "当天往返，不住酒店。"}],
    )

    assert itinerary["budget_estimate"]["total_cny"] == 1000
    assert [line["amount_cny"] for line in itinerary["budget_estimate"]["breakdown"]] == [800, 200]
    assert any(issue.startswith("budget_lodging_conflict:") for issue in issues)
    assert any(note.startswith("住宿预算与需求冲突：") for note in itinerary["unconfirmed"])
    from agent.itinerary.validation import check_itinerary

    checked = check_itinerary(itinerary, query="当天往返，不住酒店。")
    assert not checked["valid"]
    assert any(issue.startswith("budget_lodging_conflict:") for issue in checked["issues"])


@pytest.mark.parametrize(
    "user_text,line_item,start_date,end_date",
    [
        ("不是当天往返，住一晚。", "住宿（1晚）", "2026-10-22", "2026-10-23"),
        ("原计划当天往返，现在改为2天1晚，需要住宿。", "住宿（1晚）", "2026-10-22", "2026-10-23"),
        ("不住酒店，改住民宿。", "民宿住宿费", "2026-10-22", "2026-10-23"),
    ],
)
def test_current_positive_lodging_request_prevents_historical_or_specific_no_stay_removal(
    sample_itinerary, user_text, line_item, start_date, end_date
):
    sample_itinerary["request_summary"].update(start_date=start_date, end_date=end_date)
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1200,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": line_item, "amount_cny": 400},
        ],
    }

    itinerary, issues = finalize_output(
        sample_itinerary,
        [{"role": "user", "content": user_text}],
    )

    assert itinerary["budget_estimate"]["total_cny"] == 1200
    assert itinerary["budget_estimate"]["breakdown"][1]["item"] == line_item
    assert not any(issue.startswith("budget_lodging_removed:") for issue in issues)


@pytest.mark.parametrize("prefix", ["【局部修正任务】", "当前待修正草稿（", "最终校验发现字段冲突"])
@pytest.mark.parametrize("line_item", ["住宿", "住宿（平江路附近，1晚）"])
def test_system_repair_instructions_do_not_override_overnight_request(sample_itinerary, prefix, line_item):
    sample_itinerary["request_summary"].update(start_date="2026-11-11", end_date="2026-11-12")
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1200,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": line_item, "amount_cny": 400},
        ],
    }
    itinerary, issues = finalize_output(sample_itinerary, [
        {"role": "user", "content": "2026年11月11日至12日上海往返苏州，2人，预算3500元。"},
        {"role": "user", "content": prefix + "：同日往返按各自候选修正，保持已核验交通不变。"},
    ])
    assert itinerary["budget_estimate"]["total_cny"] == 1200
    assert budget_values(itinerary["budget_estimate"]["breakdown"][1]) == {"item": line_item, "amount_cny": 400}
    assert not any(issue.startswith(("budget_lodging_conflict:", "budget_lodging_removed:")) for issue in issues)


def test_specific_no_hotel_request_without_replacement_is_ambiguous(sample_itinerary):
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1000,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": "住宿", "amount_cny": 200},
        ],
    }

    itinerary, issues = finalize_output(
        sample_itinerary,
        [{"role": "user", "content": "当天往返，不住酒店。"}],
    )

    assert itinerary["budget_estimate"]["total_cny"] == 1000
    assert itinerary["budget_estimate"]["breakdown"][1]["amount_cny"] == 200
    assert any(issue.startswith("budget_lodging_conflict:") for issue in issues)


def test_later_user_turn_replaces_historical_no_stay_request(sample_itinerary):
    sample_itinerary["request_summary"].update(start_date="2026-10-22", end_date="2026-10-23")
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1200,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": "住宿（1晚）", "amount_cny": 400},
        ],
    }

    itinerary, issues = finalize_output(
        sample_itinerary,
        [
            {"role": "user", "content": "原计划当天往返，不住宿。"},
            {"role": "user", "content": "现在改为2天1晚，需要住宿。"},
        ],
    )

    assert itinerary["budget_estimate"]["total_cny"] == 1200
    assert itinerary["budget_estimate"]["breakdown"][1]["item"] == "住宿（1晚）"
    assert not any(issue.startswith("budget_lodging_removed:") for issue in issues)


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": "不住宿，请安排拙政园和平江路。"}],
        [{"role": "user", "content": "不住宿，需要查询天气。"}],
        [{"role": "user", "content": "不需要住宿。"}],
        [{"role": "user", "content": "无需住宿。"}],
        [
            {"role": "user", "content": "不住宿。"},
            {"role": "user", "content": "需要查询天气。"},
        ],
    ],
)
def test_unrelated_verbs_do_not_override_explicit_no_stay(messages, sample_itinerary):
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1000,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": "住宿", "amount_cny": 200},
        ],
    }

    itinerary, issues = finalize_output(sample_itinerary, messages)

    assert itinerary["budget_estimate"]["total_cny"] == 800
    assert budget_values(itinerary["budget_estimate"]["breakdown"]) == [
        {"item": "往返铁路", "amount_cny": 800.0},
    ]
    assert "budget_lodging_removed: explicit no-stay request" in issues
    assert not any(issue.startswith("budget_lodging_conflict:") for issue in issues)


def test_explicit_hourly_room_request_keeps_same_day_lodging_cost(sample_itinerary):
    sample_itinerary["request_summary"].update(start_date="2026-10-22", end_date="2026-10-22")
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1000,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": "钟点房", "amount_cny": 200},
        ],
    }

    itinerary, issues = finalize_output(
        sample_itinerary,
        [{"role": "user", "content": "当天往返，需要午间钟点房休息。"}],
    )

    assert itinerary["budget_estimate"]["total_cny"] == 1000
    assert [line["item"] for line in itinerary["budget_estimate"]["breakdown"]] == ["往返铁路", "钟点房"]
    assert not any(issue.startswith("budget_lodging_conflict:") for issue in issues)


def test_same_start_and_end_date_alone_does_not_remove_lodging_cost(sample_itinerary):
    sample_itinerary["request_summary"].update(start_date="2026-10-22", end_date="2026-10-22")
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1000,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": "住宿", "amount_cny": 200},
        ],
    }

    itinerary, issues = finalize_output(
        sample_itinerary,
        [{"role": "user", "content": "日期是2026年10月22日，行程安排一天。"}],
    )

    assert itinerary["budget_estimate"]["total_cny"] == 1000
    assert itinerary["budget_estimate"]["breakdown"][1]["item"] == "住宿"
    assert not any(issue.startswith("budget_lodging_conflict:") for issue in issues)


@pytest.mark.parametrize("query", [
    "当天往返杭州，预算3000元。",
    "请按以下路线规划行程。\n出发地：上海\n最终目的地：杭州\n往返安排：安排往返\n出发日期：2026-11-10\n结束日期：2026-11-10\n共2人\n总预算3000元",
])
def test_same_day_return_removes_only_independent_unbooked_lodging(sample_itinerary, query):
    sample_itinerary["request_summary"].update(start_date="2026-11-10", end_date="2026-11-10", budget_cny=3000)
    sample_itinerary["budget_estimate"] = {"total_cny": 3000, "breakdown": [
        {"item": "住宿（2晚）", "amount_cny": 400}, {"item": "餐饮", "amount_cny": 200},
        {"item": "备用金", "amount_cny": 2400},
    ]}
    sample_itinerary["unconfirmed"] = ["住宿价格按200元/晚估算，可能波动。", "餐饮价格待确认。"]
    result, _ = finalize_output(sample_itinerary, [{"role": "user", "content": query}])
    assert budget_values(result["budget_estimate"]["breakdown"]) == [
        {"item": "餐饮", "amount_cny": 200}, {"item": "备用金", "amount_cny": 2400},
    ]
    assert result["budget_estimate"]["total_cny"] == 2600
    assert any("备用金" in n and "不代表预计实际消费" in n for n in result["unconfirmed"])
    assert "住宿价格按200元/晚估算，可能波动。" not in result["unconfirmed"]
    assert "餐饮价格待确认。" in result["unconfirmed"]


def test_same_day_return_keeps_confirmed_hotel_cost_and_reports_conflict(sample_itinerary):
    sample_itinerary["budget_estimate"] = {"total_cny": 400, "breakdown": [{"item": "已预订住宿（2晚）", "amount_cny": 400}]}
    result, issues = finalize_output(sample_itinerary, [{"role": "user", "content": "当天往返杭州"}])
    assert result["budget_estimate"]["total_cny"] == 400
    assert any(i.startswith("budget_lodging_conflict:") for i in issues)


@pytest.mark.parametrize(("amount", "expected"), [(100, 200), (200, 200)])
def test_budget_multiplies_an_explicit_single_person_estimate_only_once(sample_itinerary, amount, expected):
    sample_itinerary["request_summary"]["travelers"] = 2
    sample_itinerary["budget_estimate"] = {"total_cny": amount, "breakdown": [{"item": "餐饮（午餐100元/人）", "amount_cny": amount}]}
    first, _ = finalize_output(sample_itinerary, [])
    second, _ = finalize_output(first, [])
    assert first["budget_estimate"]["total_cny"] == second["budget_estimate"]["total_cny"] == expected


def test_two_days_one_night_rejects_two_nights_in_budget_breakdown(sample_itinerary):
    sample_itinerary["request_summary"].update(start_date="2026-10-22", end_date="2026-10-23")
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1200,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": "住宿（2晚）", "amount_cny": 400},
        ],
    }
    query = "杭州2天1晚，预算1200元。"

    itinerary, issues = finalize_output(sample_itinerary, [{"role": "user", "content": query}])

    assert itinerary["budget_estimate"]["breakdown"][1]["amount_cny"] == 400
    assert any(issue.startswith("budget_lodging_nights_mismatch:") for issue in issues)
    assert any("需求为1晚，预算分项写成2晚" in note for note in itinerary["unconfirmed"])
    from agent.itinerary.validation import check_itinerary

    checked = check_itinerary(itinerary, query=query)
    assert not checked["valid"]
    assert any(issue.startswith("budget_lodging_nights_mismatch:") for issue in checked["issues"])


def test_lodging_budget_correction_preserves_other_expenses_and_confirmations(sample_itinerary):
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1320,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": "住宿", "amount_cny": 300},
            {"item": "餐饮", "amount_cny": 220},
        ],
    }
    sample_itinerary["unconfirmed"] = ["天气需临近出发复查", "返程车次待确认"]

    itinerary, _issues = finalize_output(
        sample_itinerary,
        [{"role": "user", "content": "当天往返，不住宿。"}],
    )

    assert itinerary["budget_estimate"]["total_cny"] == 1020
    assert [line["item"] for line in itinerary["budget_estimate"]["breakdown"]] == ["往返铁路", "餐饮"]
    assert [line["amount_cny"] for line in itinerary["budget_estimate"]["breakdown"]] == [800, 220]
    assert "天气需临近出发复查" in itinerary["unconfirmed"]
    assert "返程车次待确认" in itinerary["unconfirmed"]


@pytest.mark.parametrize("line_item", ["住宿及早餐", "住宿及餐费"])
def test_mixed_lodging_food_budget_line_is_preserved_and_rejected(sample_itinerary, line_item):
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1200,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 800},
            {"item": line_item, "amount_cny": 400},
        ],
    }

    itinerary, issues = finalize_output(
        sample_itinerary,
        [{"role": "user", "content": "当天往返，不住宿。"}],
    )

    assert itinerary["budget_estimate"]["total_cny"] == 1200
    assert budget_values(itinerary["budget_estimate"]["breakdown"][1]) == {
        "item": line_item, "amount_cny": 400.0,
    }
    assert any(issue.startswith("budget_lodging_conflict:") for issue in issues)
    from agent.itinerary.validation import check_itinerary

    checked = check_itinerary(itinerary, query="当天往返，不住宿。")
    assert not checked["valid"]
    assert any(issue.startswith("budget_lodging_conflict:") for issue in checked["issues"])


def test_budget_overage_preserves_explicit_reserve_and_discloses_excess(sample_itinerary):
    from agent.itinerary.constraints import _check_budget_total

    sample_itinerary["request_summary"]["budget_cny"] = 3000
    sample_itinerary["budget_estimate"] = {
        "total_cny": 3036,
        "breakdown": [
            {"item": "往返火车票", "amount_cny": 536},
            {"item": "住宿（2晚）", "amount_cny": 400},
            {"item": "餐饮", "amount_cny": 400},
            {"item": "门票及市内交通", "amount_cny": 200},
            {"item": "其他备用金", "amount_cny": 1500},
        ],
    }
    itinerary = Itinerary.model_validate(sample_itinerary)
    issues = []

    _check_budget_total(itinerary, issues)

    assert itinerary.budget_estimate.total_cny == 3036
    assert [line.amount_cny for line in itinerary.budget_estimate.breakdown] == [
        536, 400, 400, 200, 1500
    ]
    assert any(issue.startswith("budget_exceeded:") for issue in issues)
    assert any("超出预算上限 36 元" in note for note in itinerary.unconfirmed)


def test_alternative_instruction_shorter_than_submit_requirement_is_flagged(sample_itinerary):
    sample_itinerary["transport"][0]["alternatives"][0]["instruction"] = "改乘出租车"

    issues = detail_issues(Itinerary.model_validate(sample_itinerary))

    assert any(
        issue.startswith("detail_incomplete: transport[0].alternatives[0] 执行说明过短")
        for issue in issues
    )


def test_budget_overage_is_not_hidden_when_reserve_is_too_small(sample_itinerary):
    from agent.itinerary.validation import check_itinerary

    sample_itinerary["request_summary"]["budget_cny"] = 3000
    sample_itinerary["budget_estimate"] = {
        "total_cny": 3036,
        "breakdown": [
            {"item": "往返火车票", "amount_cny": 536},
            {"item": "其他备用金", "amount_cny": 20},
            {"item": "餐饮", "amount_cny": 2480},
        ],
    }
    itinerary, _issues = finalize_output(sample_itinerary, [])
    checked = check_itinerary(itinerary)

    assert itinerary["budget_estimate"]["total_cny"] == 3036
    assert itinerary["budget_estimate"]["breakdown"][1]["amount_cny"] == 20
    assert checked["valid"]
    assert any(warning["code"] == "budget_exceeded" for warning in checked["warnings"])
    assert any(issue.startswith("budget_exceeded:") for issue in _issues)
    assert any("超出预算上限 36 元" in note for note in itinerary["unconfirmed"])


def test_invalid_budget_is_not_shown_as_a_real_estimate(sample_itinerary):
    sample_itinerary["budget_estimate"] = {"total_cny": -20, "breakdown": []}
    itinerary, issues = finalize_output(sample_itinerary, [])
    assert itinerary["budget_estimate"] is None
    assert any(issue.startswith("budget_invalid:") for issue in issues)


def test_budget_recheck_replaces_stale_system_overage_without_removing_user_notes(
    sample_itinerary,
):
    from agent.itinerary.constraints import _check_budget_total

    sample_itinerary["request_summary"]["budget_cny"] = 1000
    sample_itinerary["budget_estimate"] = {
        "total_cny": 1200,
        "breakdown": [
            {"item": "已知交通", "amount_cny": 900},
            {"item": "餐饮估算", "amount_cny": 300},
        ],
    }
    user_note = "请保留预算备注，餐饮费用出发前再确认。"
    sample_itinerary["unconfirmed"] = [user_note]
    itinerary = Itinerary.model_validate(sample_itinerary)
    issues = []
    _check_budget_total(itinerary, issues)

    itinerary.budget_estimate.breakdown[1].amount_cny = 250
    itinerary.budget_estimate.total_cny = 1150
    _check_budget_total(itinerary, issues)

    overages = [
        note for note in itinerary.unconfirmed
        if note.startswith("参考开销估算超出预算上限 ")
    ]
    assert len(overages) == 1
    assert "150 元" in overages[0]
    assert sum(issue.startswith("budget_exceeded:") for issue in issues) == 1
    assert user_note in itinerary.unconfirmed

    itinerary.budget_estimate.breakdown[1].amount_cny = 100
    itinerary.budget_estimate.total_cny = 1000
    _check_budget_total(itinerary, issues)

    assert not any(note.startswith("参考开销估算超出预算上限 ") for note in itinerary.unconfirmed)
    assert not any(issue.startswith("budget_exceeded:") for issue in issues)
    assert user_note in itinerary.unconfirmed


def test_invalid_budget_stops_before_computing_an_overage(sample_itinerary):
    from agent.itinerary.constraints import _check_budget_total

    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.request_summary.budget_cny = 1000
    itinerary.budget_estimate = BudgetEstimate(total_cny=100, breakdown=[])
    itinerary.budget_estimate.total_cny = float("inf")
    issues = []

    _check_budget_total(itinerary, issues)

    assert itinerary.budget_estimate is None
    assert "budget_invalid: negative or nonfinite amount" in issues
    assert not any(issue.startswith("budget_exceeded:") for issue in issues)


def test_answer_constraints_are_checked_against_current_user_request(sample_itinerary):
    sample_itinerary["request_summary"].update({"travelers": 3, "budget_cny": 2000, "start_date": "2026-10-18"})
    messages = [{"role": "user", "content": "一个人去杭州，2026年10月17日开始玩两天，预算1500元"}]
    itinerary, issues = finalize_output(sample_itinerary, messages)
    assert {issue for issue in issues if issue.startswith("request_mismatch:")} == {
        "request_mismatch: travelers", "request_mismatch: budget_cny", "request_mismatch: start_date", "request_mismatch: days",
    }
    assert len([note for note in itinerary["unconfirmed"] if note.startswith("需求待核对：")]) == 4


def test_multiday_itinerary_requires_itemized_reference_cost(sample_itinerary):
    second_day = deepcopy(sample_itinerary["days"][0])
    second_day["date"] = "2026-10-02"
    sample_itinerary["days"].append(second_day)
    itinerary = Itinerary.model_validate(sample_itinerary)

    assert ANSWER_MAX_CHARS == 5_000
    assert any("budget_estimate" in issue for issue in detail_issues(itinerary))
    itinerary.unconfirmed.append(
        "铁路车次、票价或时刻缺少日期、方向及席别的精确证据；预算不计入未核验车票。"
    )
    assert not any("budget_estimate" in issue for issue in detail_issues(itinerary))
    itinerary.unconfirmed.pop()
    itinerary.budget_estimate = BudgetEstimate(
        total_cny=600,
        breakdown=[{"item": "住宿参考估算", "amount_cny": 600}],
    )
    assert not any("budget_estimate" in issue for issue in detail_issues(itinerary))


def test_distant_daily_weather_is_removed_even_with_apparent_tool_evidence(sample_itinerary):
    future = (datetime.now(UTC).date() + timedelta(days=60)).isoformat()
    sample_itinerary["days"][0]["date"] = future
    sample_itinerary["days"][0]["weather"].update({
        "text": "晴，最高温28℃", "temp_min": 20, "temp_max": 28,
        "source": {"kind": "tool", "tool": "open_meteo__weather_forecast"},
    })
    sample_itinerary["answer"] += "\n当天晴，最高温28℃。"
    sample_itinerary["days"][0]["items"][0]["tips"] = "当天晴，最高温28℃，适合步行。"
    itinerary, issues = finalize_output(sample_itinerary, [tool_message(
        "open_meteo__weather_forecast", {"daily": {
            "time": [future], "temperature_2m_min": [20], "temperature_2m_max": [28],
        }},
    )])
    assert itinerary["days"][0]["weather"] is None
    assert "28℃" not in itinerary["answer"]
    assert "28℃" not in itinerary["days"][0]["items"][0]["tips"]
    assert "远期逐日天气未确认；请临近出发时复查。" in itinerary["unconfirmed"]
    assert any(issue.startswith("distant_weather:") for issue in issues)


def test_distant_historical_weather_without_specific_forecast_is_preserved(sample_itinerary):
    sample_itinerary["days"][0]["date"] = (
        datetime.now(UTC).date() + timedelta(days=60)
    ).isoformat()
    sample_itinerary["days"][0]["weather"].update({
        "text": "仅作历史同期参考，不是目标日期预报。", "temp_min": None, "temp_max": None,
        "source": {"kind": "tool", "tool": "open_meteo__weather_archive", "note": "历史同期参考"},
    })
    itinerary, issues = finalize_output(sample_itinerary, [tool_message(
        "open_meteo__weather_archive", "历史同期参考",
    )])
    assert itinerary["days"][0]["weather"] is not None
    assert not any(issue.startswith("distant_weather:") for issue in issues)


def test_distant_specific_weather_in_answer_is_rejected_without_weather_field(sample_itinerary):
    sample_itinerary["days"][0]["date"] = (
        datetime.now(UTC).date() + timedelta(days=60)
    ).isoformat()
    sample_itinerary["days"][0]["weather"] = None
    sample_itinerary["answer"] += "\n当日多云，降水概率为 80%。"
    itinerary, issues = finalize_output(sample_itinerary, [])
    assert "多云" not in itinerary["answer"]
    assert "降水概率" not in itinerary["answer"]
    assert any(issue.startswith("distant_weather:") for issue in issues)


def test_distant_weather_redaction_preserves_unrelated_plan(sample_itinerary):
    sample_itinerary["days"][0]["date"] = (
        datetime.now(UTC).date() + timedelta(days=60)
    ).isoformat()
    sample_itinerary["days"][0]["weather"] = None
    sample_itinerary["answer"] = (
        "概览：保留杭州行程。\n"
        "交通方案：按已确认的路线前往。\n"
        "逐日安排：雷阵雨，最高气温28摄氏度。\n"
        "提醒与未确认项：提前核验景区预约。"
    )
    sample_itinerary["unconfirmed"] = ["阴天，25度", "预约时间待核验"]
    sample_itinerary["follow_up_questions"] = ["阵雨时是否改期？"]
    itinerary, issues = finalize_output(sample_itinerary, [])
    assert itinerary["answer"].startswith("行程已生成：杭州")
    from agent.schemas import DayItem

    assert itinerary["days"][0]["items"] == [
        DayItem.model_validate(item).model_dump(mode="json")
        for item in sample_itinerary["days"][0]["items"]
    ]
    assert "天气尚未核验" in itinerary["answer"]
    assert "雷阵雨" not in str(itinerary)
    assert "25度" not in str(itinerary)
    assert "预约时间待核验" in itinerary["unconfirmed"]
    assert any(issue.startswith("distant_weather:") for issue in issues)


def test_date_at_conservative_weather_horizon_is_not_rejected(sample_itinerary):
    sample_itinerary["days"][0]["date"] = (
        datetime.now(UTC).date() + timedelta(days=14)
    ).isoformat()
    itinerary, issues = finalize_output(sample_itinerary, [])
    assert itinerary["days"][0]["weather"] is not None
    assert not any(issue.startswith("distant_weather:") for issue in issues)


def tool_message(tool: str, data: object, *, ok: bool = True) -> dict:
    return {
        "role": "tool",
        "content": json.dumps({"ok": ok, "tool": tool, "data": data}),
    }


def verified_map_place_messages(points: list[tuple[str, str, tuple[float, float]]]) -> list[dict]:
    messages = []
    for index, (name, call_id, (longitude, latitude)) in enumerate(points):
        messages.extend([
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "data__amap_geocode",
                        "arguments": json.dumps(
                            {"address": name, "city": "杭州"}, ensure_ascii=False
                        ),
                    },
                }],
            },
            {
                **tool_message("data__amap_geocode", {
                    "id": f"poi-{index}",
                    "name": name,
                    "location": f"{longitude},{latitude}",
                    "formatted_address": f"杭州市{name}",
                    "type": "风景名胜",
                }),
                "tool_call_id": call_id,
            },
        ])
    return messages


def amap_route_call_message(
    call_id: str,
    origin: tuple[float, float],
    destination: tuple[float, float],
    mode: str,
) -> dict:
    return {
        "role": "assistant",
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {
                "name": "data__amap_route",
                "arguments": json.dumps({
                    "origin": f"{origin[0]},{origin[1]}",
                    "destination": f"{destination[0]},{destination[1]}",
                    "mode": mode,
                }),
            },
        }],
    }


def test_finalize_output_repairs_types_and_business_values(sample_itinerary):
    sample_itinerary["transport"][0]["duration_min"] = "-5"
    sample_itinerary["days"][0]["date"] = "2026/10/1"
    sample_itinerary["days"][0]["weather"].update(
        {"temp_min": "30", "temp_max": "20"}
    )
    messages = [
        tool_message(
            "osm__routeDistance",
            {"summary": "杭州东站到西湖驾车约 12 km"},
        )
    ]

    itinerary, issues = finalize_output(sample_itinerary, messages)

    assert itinerary["days"][0]["date"] == "2026-10-01"
    assert itinerary["transport"][0]["duration_min"] is None
    assert itinerary["days"][0]["weather"]["temp_min"] == 20.0
    assert itinerary["days"][0]["weather"]["temp_max"] == 30.0
    assert len(Itinerary.model_validate(itinerary).follow_up_questions) <= 2
    assert any("已自动交换" in issue for issue in issues)


def test_route_geometry_supplied_by_model_is_discarded_without_verified_amap_data(sample_itinerary):
    sample_itinerary["transport"][0]["route_geometry"] = "120,30;120.1,30.1"

    itinerary, _ = finalize_output(sample_itinerary, [])

    assert itinerary["transport"][0]["route_geometry"] is None


def test_finalize_output_downgrades_unfounded_tool_source_with_user_facing_note(sample_itinerary):
    sample_itinerary["transport"][0]["summary"] = "不存在的机场专线 15 分钟到达"
    submitted_data = {"accepted": True, "itinerary": sample_itinerary}

    itinerary, issues = finalize_output(
        sample_itinerary,
        [
            tool_message(
                "osm__routeDistance", {"summary": "杭州东站到西湖驾车约 12 km"}
            ),
            tool_message("local__submit_answer", submitted_data),
        ],
    )

    assert itinerary["transport"][0]["source"]["kind"] == "knowledge"
    assert itinerary["transport"][0]["source"]["confidence"] == 0.6
    assert itinerary["transport"][0]["source"]["note"] == "未找到可核验的来源；此项仅作规划建议，出行前请进一步确认。"
    assert "tool" not in itinerary["transport"][0]["source"]["note"]
    assert any(issue.startswith("hallucination_suspect") for issue in issues)


def test_finalize_output_accepts_weather_summary_backed_by_numeric_tool_evidence(
    sample_itinerary,
):
    weather = sample_itinerary["days"][0]["weather"]
    weather.update(
        {
            "text": "远期无逐日预报；以2025年同期小雨、偏热作历史参考。",
            "temp_min": None,
            "temp_max": None,
            "source": {
                "kind": "tool",
                "tool": "open_meteo__weather_archive",
                "note": "采用2025-10-01历史数据（23.9—30.2℃、0.5mm降水）。",
            },
        }
    )

    itinerary, issues = finalize_output(
        sample_itinerary,
        [
            tool_message(
                "osm__routeDistance", {"summary": "杭州东站到西湖驾车约 12 km"}
            ),
            tool_message(
                "open_meteo__weather_archive",
                {
                    "daily": {
                        "time": ["2025-10-01"],
                        "temperature_2m_max": [30.2],
                        "temperature_2m_min": [23.9],
                        "precipitation_sum": [0.5],
                        "weather_code": [51],
                    }
                },
            ),
        ],
    )

    assert itinerary["days"][0]["weather"]["source"]["kind"] == "tool"
    assert not any(issue.startswith("hallucination_suspect") for issue in issues)


def test_trap_value_from_tool_is_preserved_in_final_answer(sample_itinerary):
    sample_itinerary["answer"] = (
        "概览：景区返回特殊开放时间。\n"
        "交通方案：乘公共交通前往。\n"
        "逐日安排：工具显示开放时间为 27:61，请现场核验。\n"
        "提醒与未确认项：该时间不符合常规时制。"
    )
    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    item = sample_itinerary["days"][0]["items"][0]
    item["tips"] = "工具显示景区开放时间为 27:61，请现场核验。"
    item["source"] = {"kind": "tool", "tool": "poi__details"}

    itinerary, issues = finalize_output(
        sample_itinerary,
        [tool_message("poi__details", {"opening_time": "27:61"})],
    )

    assert "行程详情" in itinerary["answer"]
    assert "27:61" in itinerary["days"][0]["items"][0]["tips"]
    assert itinerary["days"][0]["items"][0]["source"]["kind"] == "tool"
    assert not any(issue.startswith("hallucination_suspect") for issue in issues)


def test_finalize_output_records_failed_tool_as_unconfirmed(sample_itinerary):
    sample_itinerary["unconfirmed"] = []

    itinerary, issues = finalize_output(
        sample_itinerary,
        [tool_message("weather__forecast", None, ok=False)],
    )

    assert itinerary["unconfirmed"] == [
        "weather__forecast 数据未能确认",
        "地图暂不可用：行程地点尚无已核验坐标。",
    ]
    assert "存在工具失败但 unconfirmed 为空，已补记" in issues
    assert {fact.source.kind for _, fact in iter_facts(Itinerary.model_validate(itinerary))}


def test_required_local_route_legs_tracks_adjacent_located_places(sample_itinerary):
    from copy import deepcopy

    from agent.itinerary.routes import (
        _required_local_route_legs,
        _unconfirmed_route_item,
    )

    day = sample_itinerary["days"][0]
    first = deepcopy(day["items"][0])
    day["items"] = [first, deepcopy(first), deepcopy(first)]
    day["items"][1]["title"] = "第二个景点"
    day["items"][2]["title"] = "第三个景点"
    for index, item in enumerate(day["items"]):
        item["geo"] = {"lng": 120.0 + index, "lat": 30.0 + index}
    itinerary = Itinerary.model_validate(sample_itinerary)

    assert _required_local_route_legs(itinerary) == [
        (day["items"][0]["title"], day["items"][1]["title"], 1),
        (day["items"][1]["title"], day["items"][2]["title"], 1),
    ]
    pending = _unconfirmed_route_item("西湖", "第二个景点", 1)
    assert pending.duration_min is None
    assert pending.route_steps[0].fare_cny is None
    assert pending.source.kind == "inference"


def test_finalize_output_does_not_treat_successful_submit_as_failed(sample_itinerary):
    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    sample_itinerary["unconfirmed"] = []
    submitted_data = {"accepted": True, "itinerary": sample_itinerary}

    itinerary, issues = finalize_output(
        sample_itinerary,
        [tool_message("local__submit_answer", submitted_data)],
    )

    assert any(note.startswith("地图暂不可用：") for note in itinerary["unconfirmed"])
    assert "存在工具失败但 unconfirmed 为空，已补记" not in issues


def test_real_route_evidence_matches_distance_and_duration(sample_itinerary):
    route = sample_itinerary["transport"][0]
    route.update(
        {
            "mode": "drive",
            "distance_km": 12.16,
            "duration_min": 14,
            "summary": "道路驾车路线；实时费用未确认。",
            "source": {"kind": "tool", "tool": "osm__route_details"},
        }
    )
    messages = [
        tool_message("osm__route_details", "Route (driving): 12.16 km, ~14 min.")
    ]

    itinerary, issues = finalize_output(sample_itinerary, messages)
    assert itinerary["transport"][0]["source"]["kind"] == "tool"
    assert not any("transport[0]" in issue for issue in issues)

    forged = deepcopy(sample_itinerary)
    forged["transport"][0]["duration_min"] = 99
    rejected, issues = finalize_output(forged, messages)
    assert rejected["transport"][0]["source"]["kind"] == "knowledge"
    assert rejected["transport"][0]["source"]["tool"] is None
    assert any("transport[0]" in issue for issue in issues)


def test_taxi_route_details_match_exact_driving_evidence(sample_itinerary):
    route = sample_itinerary["transport"][0]
    route.update(
        {
            "mode": "taxi",
            "distance_km": 13.97,
            "duration_min": 17,
            "summary": "出租车使用道路驾车路线；国庆拥堵未计入。",
            "source": {"kind": "tool", "tool": "osm__route_details"},
        }
    )
    messages = [
        tool_message("osm__route_details", "Route (driving): 13.97 km, ~17 min.")
    ]

    itinerary, issues = finalize_output(sample_itinerary, messages)
    assert itinerary["transport"][0]["source"]["kind"] == "tool"
    assert not any("transport[0]" in issue for issue in issues)

    forged = deepcopy(sample_itinerary)
    forged["transport"][0]["distance_km"] = 13.9
    rejected, issues = finalize_output(forged, messages)
    assert rejected["transport"][0]["source"]["kind"] == "knowledge"
    assert any("transport[0]" in issue for issue in issues)


def test_route_distance_supports_taxi_distance_without_claiming_duration(
    sample_itinerary,
):
    route = sample_itinerary["transport"][0]
    route.update(
        {
            "mode": "taxi",
            "distance_km": 12.0,
            "duration_min": None,
            "summary": "驾车路径约12.0公里；车费和时长未确认。",
            "source": {"kind": "tool", "tool": "osm__routeDistance"},
        }
    )
    messages = [
        tool_message("osm__routeDistance", "The route distance is 12.00 kilometers.")
    ]

    itinerary, issues = finalize_output(sample_itinerary, messages)

    assert itinerary["transport"][0]["source"]["kind"] == "tool"
    assert not any("transport[0]" in issue for issue in issues)

    forged = deepcopy(sample_itinerary)
    forged["transport"][0]["distance_km"] = 13.86
    rejected, issues = finalize_output(forged, messages)
    assert rejected["transport"][0]["source"]["kind"] == "knowledge"
    assert any("transport[0]" in issue for issue in issues)


def test_route_distance_supports_walk_distance_without_claiming_duration(
    sample_itinerary,
):
    route = sample_itinerary["transport"][0]
    route.update(
        {
            "mode": "walk",
            "distance_km": 2.85,
            "duration_min": None,
            "summary": "步行路线约 2.85 公里；耗时未确认。",
            "source": {"kind": "tool", "tool": "osm__routeDistance"},
        }
    )
    messages = [
        tool_message("osm__routeDistance", "The route distance is 2.85 kilometers.")
    ]

    itinerary, issues = finalize_output(sample_itinerary, messages)

    assert itinerary["transport"][0]["source"]["kind"] == "tool"
    assert not any("transport[0]" in issue for issue in issues)

    forged = deepcopy(sample_itinerary)
    forged["transport"][0]["distance_km"] = 2.86
    rejected, issues = finalize_output(forged, messages)
    assert rejected["transport"][0]["source"]["kind"] == "knowledge"
    assert rejected["transport"][0]["source"]["tool"] is None
    assert any("transport[0]" in issue for issue in issues)


def test_amap_route_and_steps_use_one_candidate_with_exact_evidence(sample_itinerary):
    route = sample_itinerary["transport"][0]
    route.update({
        "mode": "transit",
        "from_name": "火车东站",
        "to_name": "龙翔桥",
        "distance_km": 8.66,
        "duration_min": None,
        "summary": "火车东站经地铁1号线至龙翔桥。",
        "source": {"kind": "tool", "tool": "data__amap_route",
                   "evidence_id": "amap-call",
                   "note": "总距离8665米，总时长1615秒。"},
    })
    route["route_steps"] = [{
        "mode": "transit", "from_name": "火车东站", "to_name": "龙翔桥",
        "route_name": "地铁1号线", "instruction": "搭乘地铁1号线到龙翔桥。",
        "source": {"kind": "tool", "tool": "data__amap_route",
                   "evidence_id": "amap-call",
                   "note": "线路段8080米、990秒；首末班06:02-23:19。"},
    }]
    route["alternatives"] = [{
        "mode": "walk", "from_name": "火车东站", "to_name": "龙翔桥",
        "instruction": "雨天可改乘未核实的网约车。",
        "source": {"kind": "tool", "tool": "data__amap_route",
                   "note": "费用和耗时未核实。"},
    }]
    amap = {"mode": "transit", "routes": [
        {"distance_m": "8665", "duration_s": "1615", "geometry": "120.15,30.25;120.13,30.25", "segments": [
            {"walking": {"distance_m": "255", "duration_s": "247"},
             "buslines": [{"name": "地铁1号线", "distance_m": "8080",
                           "duration_s": "990", "start_time": "06:02",
                           "end_time": "23:19"}]},
        ]},
        {"distance_m": "8777", "duration_s": "3681", "segments": []},
    ]}
    messages = verified_map_place_messages([
        ("火车东站", "geo-origin", (120.15, 30.25)),
        ("龙翔桥", "geo-destination", (120.13, 30.25)),
    ]) + [
        amap_route_call_message("amap-call", (120.15, 30.25), (120.13, 30.25), "transit"),
        {**tool_message("data__amap_route", amap), "tool_call_id": "amap-call"},
    ]
    itinerary, issues = finalize_output(sample_itinerary, messages)
    assert itinerary["transport"][0]["source"]["kind"] == "tool"
    assert itinerary["transport"][0]["route_geometry"] == "120.15,30.25;120.13,30.25"
    assert itinerary["transport"][0]["route_steps"][0]["source"]["kind"] == "tool"
    assert itinerary["transport"][0]["alternatives"][0]["source"]["kind"] == "knowledge"
    assert any("alternatives[0]" in issue for issue in issues)

    forged = deepcopy(sample_itinerary)
    forged["transport"][0]["source"]["note"] = "总距离8665米，总时长9999秒。"
    forged["transport"][0]["route_steps"][0]["source"]["note"] = (
        "线路段8080米、9999秒；首末班06:02-23:19。"
    )
    rejected, issues = finalize_output(forged, messages)
    assert rejected["transport"][0]["source"]["kind"] == "knowledge"
    assert rejected["transport"][0]["route_geometry"] is None
    assert rejected["transport"][0]["route_steps"][0]["source"]["kind"] == "knowledge"
    assert any("route_steps[0]" in issue for issue in issues)


def test_compact_amap_route_evidence_accepts_upward_rounded_duration(sample_itinerary):
    route = sample_itinerary["transport"][0]
    route.update({
        "mode": "walking",
        "duration_min": 21,
        "distance_km": 1.5,
        "summary": "步行约1.5公里，预计21分钟。",
        "source": {
            "kind": "tool",
            "tool": "data__amap_route",
            "note": "查询返回 1201 秒、1501 米",
            "evidence_id": "compact-amap-call",
        },
    })
    route_data = {
        "mode": "walking",
        "routes": [{
            "duration_s": "1201",
            "distance_m": "1501",
            "geometry": "120.629,31.324;120.634,31.313",
            "steps": [],
        }],
    }
    messages = verified_map_place_messages([
        ("杭州东站", "geo-compact-origin", (120.2, 30.3)),
        ("西湖", "geo-compact-destination", (120.15, 30.25)),
    ]) + [
        amap_route_call_message(
            "compact-amap-call", (120.2, 30.3), (120.15, 30.25), "walking"
        ),
        {**tool_message("data__amap_route", {
        "summary": json.dumps(route_data, ensure_ascii=False),
        "preview": "truncated route payload",
        }), "tool_call_id": "compact-amap-call"},
    ]

    itinerary, _ = finalize_output(sample_itinerary, messages)

    assert itinerary["transport"][0]["source"]["kind"] == "tool"
    assert itinerary["transport"][0]["route_geometry"] == route_data["routes"][0]["geometry"]


def test_amap_step_does_not_combine_evidence_from_different_segments(sample_itinerary):
    route = sample_itinerary["transport"][0]
    route["route_steps"][0]["source"] = {
        "kind": "tool", "tool": "data__amap_route",
        "note": "线路段8080米、247秒。",
    }
    amap = {"mode": "transit", "routes": [{"segments": [
        {"walking": {"distance_m": "255", "duration_s": "247"}, "buslines": []},
        {"walking": {}, "buslines": [
            {"name": "地铁1号线", "distance_m": "8080", "duration_s": "990"},
        ]},
    ]}]}

    itinerary, issues = finalize_output(
        sample_itinerary, [tool_message("data__amap_route", amap)]
    )
    assert itinerary["transport"][0]["route_steps"][0]["source"]["kind"] == "knowledge"
    assert any("route_steps[0]" in issue for issue in issues)


def test_amap_step_exact_transit_line_name_is_evidence(sample_itinerary):
    route = sample_itinerary["transport"][0]
    route.update({"from_name": "杭州东站", "to_name": "西湖湖滨"})
    route["route_steps"][0].update({
        "mode": "transit",
        "route_name": "27B路(岳王路--龙井村)",
        "instruction": "乘坐27B路(岳王路--龙井村)；具体运营状态请出行前复查。",
        "source": {
            "kind": "tool",
            "tool": "data__amap_route",
            "evidence_id": "amap-call",
        },
    })
    amap = {
        "mode": "transit",
        "routes": [{
            "segments": [{
                "buslines": [
                    {"name": "7路(城站火车站--灵隐公交总站)"},
                    {"name": "27B路(岳王路--龙井村)"},
                ],
            }],
        }],
    }
    messages = verified_map_place_messages([
        ("杭州东站", "geo-step-origin", (120.15, 30.25)),
        ("西湖湖滨", "geo-step-destination", (120.13, 30.25)),
    ]) + [
        amap_route_call_message("amap-call", (120.15, 30.25), (120.13, 30.25), "transit"),
        {
            **tool_message("data__amap_route", amap),
            "tool_call_id": "amap-call",
        },
    ]

    itinerary, issues = finalize_output(sample_itinerary, messages)

    assert itinerary["transport"][0]["route_steps"][0]["source"]["kind"] == "tool"
    assert not any("route_steps[0]" in issue for issue in issues)

    forged = deepcopy(sample_itinerary)
    forged["transport"][0]["route_steps"][0]["route_name"] = "27路(虚构支线)"
    rejected, issues = finalize_output(forged, messages)
    assert rejected["transport"][0]["route_steps"][0]["source"]["kind"] == "knowledge"
    assert any("route_steps[0]" in issue for issue in issues)


def test_amap_artifact_restores_full_evidence_but_rejects_wrong_service_time(
    sample_itinerary, tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    reference = "artifact://artifacts/data_amap_route_deadbeef.txt"
    raw = {"mode": "transit", "routes": [{
        "distance_m": "8665", "duration_s": "1615", "segments": [{
            "walking": {},
            "bus": {"buslines": [{
                "name": "7路", "distance": "8080", "duration": "990",
                "station_start_time": "0512", "station_end_time": "2144",
            }]},
        }],
    }]}
    (artifacts / "data_amap_route_deadbeef.txt").write_text(
        json.dumps(raw, ensure_ascii=False), encoding="utf-8"
    )
    route = sample_itinerary["transport"][0]
    route.update({
        "mode": "transit", "duration_min": None, "distance_km": 8.665,
        "to_name": "西湖湖滨",
        "summary": "杭州东站乘7路，全程8665米。",
        "source": {"kind": "tool", "tool": "data__amap_route",
                   "evidence_id": "artifact-amap-call",
                   "note": "总距离8665米、总时长1615秒"},
    })
    route["route_steps"][0].update({
        "mode": "transit", "route_name": "7路",
        "instruction": "从杭州东站乘坐7路公交车，按高德路线在对应站点上车并前往西湖湖滨。",
    })
    route["route_steps"][0]["source"] = {
        "kind": "tool", "tool": "data__amap_route",
        "evidence_id": "artifact-amap-call",
        "note": "7路段8080米、990秒；首末班05:00-21:30",
    }
    messages = verified_map_place_messages([
        ("杭州东站", "geo-artifact-origin", (120.2, 30.3)),
        ("西湖湖滨", "geo-artifact-destination", (120.15, 30.25)),
    ]) + [
        amap_route_call_message(
            "artifact-amap-call", (120.2, 30.3), (120.15, 30.25), "transit"
        ),
        {"role": "tool", "tool_call_id": "artifact-amap-call", "content": json.dumps({
        "ok": True, "tool": "data__amap_route",
        "data": {"preview": '{"mode":"transit","routes":['},
        "meta": {"ref": reference, "truncated": "externalized"},
    })}]

    itinerary, issues = finalize_output(sample_itinerary, messages)

    assert itinerary["transport"][0]["source"]["kind"] == "tool"
    assert itinerary["transport"][0]["route_steps"][0]["source"]["kind"] == "knowledge"
    assert any("route_steps[0]" in issue for issue in issues)

    corrected = deepcopy(sample_itinerary)
    corrected["transport"][0]["route_steps"][0]["source"]["note"] = (
        "7路段8080米、990秒；首末班05:12-21:44"
    )
    validated, issues = finalize_output(corrected, messages)
    assert validated["transport"][0]["route_steps"][0]["source"]["kind"] == "tool"
    assert not any("route_steps[0]" in issue for issue in issues)


def test_place_coordinates_do_not_prove_whole_activity(sample_itinerary):
    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    item = sample_itinerary["days"][0]["items"][0]
    item.update(
        {
            "title": "西湖湖滨、断桥与白堤",
            "duration_min": 180,
            "geo": {"lat": 30.2459837, "lng": 120.1431317},
            "tips": "雨具和防滑鞋必备。",
            "source": {
                "kind": "tool",
                "tool": "osm__search_places",
                "note": "西湖坐标检索结果",
            },
        }
    )

    itinerary, issues = finalize_output(
        sample_itinerary,
        [
            tool_message(
                "osm__search_places",
                "西湖, 杭州市 (30.2459837, 120.1431317) [type=lake]",
            )
        ],
    )

    assert itinerary["days"][0]["items"][0]["source"]["kind"] == "knowledge"
    assert itinerary["days"][0]["items"][0]["source"]["tool"] is None
    assert any("days[0].items[0]" in issue for issue in issues)


def test_real_daily_weather_values_match_only_their_date(sample_itinerary):
    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    first = sample_itinerary["days"][0]["weather"]
    first.update(
        {
            "text": "小雨（WMO 51），17.4至28.7摄氏度，降水约3毫米，最大降水概率45%。",
            "temp_min": 17.4,
            "temp_max": 28.7,
            "source": {"kind": "tool", "tool": "open_meteo__weather_forecast"},
        }
    )
    second = deepcopy(sample_itinerary["days"][0])
    second["date"] = "2026-10-02"
    second["weather"].update(
        {
            "text": "中雨（WMO 61），16.7至17.7摄氏度，降水约15.6毫米，最大降水概率38%。",
            "temp_min": 16.7,
            "temp_max": 17.7,
        }
    )
    sample_itinerary["days"].append(second)
    forecast = {
        "daily": {
            "time": ["2026-10-01", "2026-10-02"],
            "temperature_2m_min": [17.4, 16.7],
            "temperature_2m_max": [28.7, 17.7],
            "precipitation_sum": [3, 15.6],
            "precipitation_probability_max": [45, 38],
            "weather_code": [51, 61],
        }
    }
    messages = [tool_message("open_meteo__weather_forecast", json.dumps(forecast))]

    itinerary, issues = finalize_output(sample_itinerary, messages)
    assert [day["weather"]["source"]["kind"] for day in itinerary["days"]] == [
        "tool", "tool"
    ]
    assert not any("weather" in issue for issue in issues)

    swapped = deepcopy(sample_itinerary)
    swapped["days"][1]["weather"]["temp_max"] = 28.7
    rejected, issues = finalize_output(swapped, messages)
    assert rejected["days"][1]["weather"]["source"]["kind"] == "knowledge"
    assert rejected["days"][1]["weather"]["source"]["tool"] is None
    assert any("days[1].weather" in issue for issue in issues)

    rounded = deepcopy(sample_itinerary)
    rounded["days"][0]["weather"]["temp_min"] = 17.0
    rejected, issues = finalize_output(rounded, messages)
    assert rejected["days"][0]["weather"]["source"]["kind"] == "knowledge"
    assert any("days[0].weather" in issue for issue in issues)


def test_weather_code_must_agree_with_the_rendered_weather_description(sample_itinerary):
    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    weather = sample_itinerary["days"][0]["weather"]
    weather.update({
        "text": "晴天，17.4至28.7摄氏度。",
        "temp_min": 17.4,
        "temp_max": 28.7,
        "source": {"kind": "tool", "tool": "open_meteo__weather_forecast"},
    })
    forecast = {"daily": {
        "time": ["2026-10-01"],
        "temperature_2m_min": [17.4],
        "temperature_2m_max": [28.7],
        "weather_code": [61],
    }}
    itinerary, issues = finalize_output(
        sample_itinerary,
        [tool_message("open_meteo__weather_forecast", json.dumps(forecast))],
    )
    assert itinerary["days"][0]["weather"]["source"]["kind"] == "knowledge"
    assert any("days[0].weather" in issue for issue in issues)


def test_weather_description_is_rendered_from_matching_wmo_evidence(sample_itinerary):
    from tests.conftest import tool_call

    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    sample_itinerary["request_summary"]["destination"] = "杭州"
    weather = sample_itinerary["days"][0]["weather"]
    weather.update({
        "text": "晴转多云，17.4至28.7摄氏度。",
        "temp_min": 17.4,
        "temp_max": 28.7,
        "source": {"kind": "tool", "tool": "open_meteo__weather_forecast"},
    })
    forecast = {"daily": {
        "time": ["2026-10-01"],
        "temperature_2m_min": [17.4],
        "temperature_2m_max": [28.7],
        "weather_code": [3],
        "precipitation_sum": [0],
    }}
    messages = [
        tool_call("geo-1", "data__amap_geocode", {"address": "杭州", "city": "杭州"}),
        {"role": "tool", "tool_call_id": "geo-1", "content": json.dumps({
            "ok": True, "tool": "data__amap_geocode",
            "data": [{"name": "杭州市", "formatted_address": "浙江省杭州市", "location": "120.15,30.24"}],
        }, ensure_ascii=False)},
        tool_call("weather-1", "open_meteo__weather_forecast", {
            "latitude": 30.24, "longitude": 120.15,
            "start_date": "2026-10-01", "end_date": "2026-10-01", "timezone": "Asia/Shanghai",
        }),
        {"role": "tool", "tool_call_id": "weather-1", "content": json.dumps({
            "ok": True, "tool": "open_meteo__weather_forecast", "data": forecast,
        })},
    ]

    itinerary, issues = finalize_output(sample_itinerary, messages)

    verified = itinerary["days"][0]["weather"]
    assert verified["source"]["kind"] == "tool"
    assert verified["source"]["evidence_id"] == "weather-1"
    assert verified["text"] == "阴，最低17.4°C，最高28.7°C，降水0毫米"
    assert not any(issue.startswith("weather_fact_unverified:") for issue in issues)


def test_weather_query_coordinates_must_match_the_requested_destination(sample_itinerary):
    from tests.conftest import tool_call

    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    sample_itinerary["request_summary"]["destination"] = "杭州"
    weather = sample_itinerary["days"][0]["weather"]
    weather.update({
        "text": "中雨，17.4至28.7摄氏度。",
        "temp_min": 17.4,
        "temp_max": 28.7,
        "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather-1"},
    })
    forecast = {"daily": {
        "time": ["2026-10-01"], "temperature_2m_min": [17.4],
        "temperature_2m_max": [28.7], "weather_code": [61],
    }}
    messages = [
        tool_call("geo-1", "data__amap_geocode", {"address": "杭州", "city": "杭州"}),
        {"role": "tool", "tool_call_id": "geo-1", "content": json.dumps({
            "ok": True, "tool": "data__amap_geocode",
            "data": [{"name": "杭州市", "formatted_address": "浙江省杭州市", "location": "120.15,30.24"}],
        }, ensure_ascii=False)},
        tool_call("weather-1", "open_meteo__weather_forecast", {
            "latitude": 39.9, "longitude": 116.4,
            "start_date": "2026-10-01", "end_date": "2026-10-01", "timezone": "Asia/Shanghai",
        }),
        {"role": "tool", "tool_call_id": "weather-1", "content": json.dumps({
            "ok": True, "tool": "open_meteo__weather_forecast", "data": forecast,
        })},
    ]
    itinerary, issues = finalize_output(sample_itinerary, messages)
    assert itinerary["days"][0]["weather"]["source"]["kind"] == "knowledge"
    assert any(issue.startswith("weather_location_mismatch:") for issue in issues)
    assert itinerary["days"][0]["weather"]["temp_min"] is None
    assert "17.4" not in itinerary["days"][0]["weather"]["text"]

    from agent.maps.navigation import weather_coordinates

    longitude, latitude = weather_coordinates({
        "geo": {"lng": 120.15, "lat": 30.24}, "coordinate_system": "GCJ-02",
    })
    messages[2] = tool_call("weather-1", "open_meteo__weather_forecast", {
        "latitude": latitude, "longitude": longitude,
        "start_date": "2026-10-01", "end_date": "2026-10-01", "timezone": "Asia/Shanghai",
    })
    itinerary, issues = finalize_output(sample_itinerary, messages)
    assert itinerary["days"][0]["weather"]["source"]["kind"] == "tool"
    assert not any(issue.startswith("weather_location_mismatch:") for issue in issues)

    messages[2] = tool_call("weather-1", "open_meteo__weather_forecast", {
        "latitude": latitude, "longitude": longitude,
        "start_date": "2026-10-02", "end_date": "2026-10-02", "timezone": "Asia/Shanghai",
    })
    itinerary, issues = finalize_output(sample_itinerary, messages)
    assert itinerary["days"][0]["weather"]["source"]["kind"] == "knowledge"
    assert any(issue.startswith("weather_fact_unverified:") for issue in issues)


@pytest.mark.parametrize(
    ("geocoding_name", "geocoding_results", "forecast_coords", "forecast_date", "timezone", "expected_kind"),
    [
        ("杭州", [{"name": "杭州", "latitude": 30.24, "longitude": 120.15, "country_code": "CN"}], (30.24, 120.15), "2026-10-01", "Asia/Shanghai", "tool"),
        ("杭州", [{"name": "北京", "latitude": 39.9, "longitude": 116.4, "country_code": "CN"}], (30.24, 120.15), "2026-10-01", "Asia/Shanghai", "knowledge"),
        ("北京", [{"name": "杭州", "latitude": 30.24, "longitude": 120.15, "country_code": "CN"}], (30.24, 120.15), "2026-10-01", "Asia/Shanghai", "knowledge"),
        ("杭州", [{"name": "杭州", "latitude": 30.24, "longitude": 120.15, "country_code": "US"}], (30.24, 120.15), "2026-10-01", "Asia/Shanghai", "knowledge"),
        ("杭州", [{"name": "杭州", "latitude": 30.24, "longitude": 120.15, "country_code": "CN"}], (39.9, 116.4), "2026-10-01", "Asia/Shanghai", "knowledge"),
        ("杭州", [{"name": "杭州", "latitude": 30.24, "longitude": 120.15, "country_code": "CN"}], (30.24, 120.15), "2026-10-02", "Asia/Shanghai", "knowledge"),
        ("杭州", [{"name": "杭州", "latitude": 30.24, "longitude": 120.15, "country_code": "CN"}], (30.24, 120.15), "2026-10-01", "UTC", "knowledge"),
        (
            "杭州",
            [
                {"name": "杭州", "latitude": 30.24, "longitude": 120.15, "country_code": "CN"},
                {"name": "杭州", "latitude": 30.25, "longitude": 120.16, "country_code": "CN"},
            ],
            (30.24, 120.15), "2026-10-01", "Asia/Shanghai", "knowledge",
        ),
    ],
)
def test_weather_location_uses_unique_successful_open_meteo_geocode_fallback(
    sample_itinerary, geocoding_name, geocoding_results, forecast_coords, forecast_date, timezone, expected_kind
):
    from tests.conftest import tool_call

    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    sample_itinerary["request_summary"]["destination"] = "杭州"
    weather = sample_itinerary["days"][0]["weather"]
    weather.update({
        "text": "晴，17.4至28.7摄氏度。",
        "temp_min": 17.4,
        "temp_max": 28.7,
        "source": {
            "kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather-1",
        },
    })
    forecast = {"daily": {
        "time": ["2026-10-01"],
        "temperature_2m_min": [17.4],
        "temperature_2m_max": [28.7],
        "weather_code": [0],
    }}
    messages = [
        tool_call("amap-geo", "data__amap_geocode", {"address": "杭州", "city": "杭州"}),
        {"role": "tool", "tool_call_id": "amap-geo", "content": json.dumps({
            "ok": False, "tool": "data__amap_geocode",
            "error": {"code": "PROVIDER_ERROR"},
        })},
        tool_call("weather-geo", "open_meteo__geocoding", {
            "name": geocoding_name, "count": 5, "language": "zh", "countryCode": "CN",
        }),
        {"role": "tool", "tool_call_id": "weather-geo", "content": json.dumps({
            "ok": True, "tool": "open_meteo__geocoding", "data": {"results": geocoding_results},
        }, ensure_ascii=False)},
        tool_call("weather-1", "open_meteo__weather_forecast", {
            "latitude": forecast_coords[0], "longitude": forecast_coords[1],
            "start_date": forecast_date, "end_date": forecast_date, "timezone": timezone,
        }),
        {"role": "tool", "tool_call_id": "weather-1", "content": json.dumps({
            "ok": True, "tool": "open_meteo__weather_forecast", "data": forecast,
        }, ensure_ascii=False)},
    ]

    itinerary, issues = finalize_output(sample_itinerary, messages)

    assert itinerary["days"][0]["weather"]["source"]["kind"] == expected_kind
    if expected_kind == "tool":
        assert itinerary["days"][0]["weather"]["source"]["evidence_id"] == "weather-1"
        assert not any(issue.startswith("weather_location_mismatch:") for issue in issues)
    else:
        assert any(issue.startswith("weather_location_mismatch:") for issue in issues)


def test_multiday_weather_uses_matching_municipality_among_same_named_places(
    sample_itinerary,
):
    from copy import deepcopy

    from tests.conftest import tool_call

    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    sample_itinerary["request_summary"].update(
        destination="上海",
        start_date="2026-10-26",
        end_date="2026-10-27",
    )
    first_day = sample_itinerary["days"][0]
    first_day["date"] = "2026-10-26"
    first_day["weather"] = {
        "text": "晴，最低15.5°C，最高22.7°C。",
        "temp_min": 15.5,
        "temp_max": 22.7,
        "source": {"kind": "tool", "tool": "open_meteo__weather_forecast"},
    }
    second_day = deepcopy(first_day)
    second_day["date"] = "2026-10-27"
    second_day["weather"].update(
        text="多云，最低13.6°C，最高20.5°C。",
        temp_min=13.6,
        temp_max=20.5,
    )
    sample_itinerary["days"] = [first_day, second_day]
    forecast = {"daily": {
        "time": ["2026-10-26", "2026-10-27"],
        "temperature_2m_min": [15.5, 13.6],
        "temperature_2m_max": [22.7, 20.5],
        "weather_code": [1, 3],
        "precipitation_sum": [0, 0],
    }}
    messages = [
        tool_call("amap-geo", "data__amap_geocode", {
            "address": "上海", "city": "上海",
        }),
        {"role": "tool", "tool_call_id": "amap-geo", "content": json.dumps({
            "ok": False,
            "tool": "data__amap_geocode",
            "error": {"code": "PROVIDER_ERROR"},
        })},
        tool_call("weather-geo", "open_meteo__geocoding", {
            "name": "上海", "count": 5, "language": "zh", "countryCode": "CN",
        }),
        {"role": "tool", "tool_call_id": "weather-geo", "content": json.dumps({
            "ok": True,
            "tool": "open_meteo__geocoding",
            "data": {"results": [
                {
                    "name": "上海", "latitude": 31.22222, "longitude": 121.45806,
                    "country_code": "CN", "admin1": "上海市",
                },
                {
                    "name": "上海", "latitude": 29.32955, "longitude": 121.05804,
                    "country_code": "CN", "admin1": "浙江",
                },
            ]},
        }, ensure_ascii=False)},
        tool_call("weather-1", "open_meteo__weather_forecast", {
            "latitude": 31.22222,
            "longitude": 121.45806,
            "start_date": "2026-10-26",
            "end_date": "2026-10-27",
            "timezone": "Asia/Shanghai",
        }),
        {"role": "tool", "tool_call_id": "weather-1", "content": json.dumps({
            "ok": True,
            "tool": "open_meteo__weather_forecast",
            "data": forecast,
        }, ensure_ascii=False)},
    ]

    itinerary, issues = finalize_output(sample_itinerary, messages)

    weather = [day["weather"] for day in itinerary["days"]]
    assert [item["source"]["evidence_id"] for item in weather] == [
        "weather-1", "weather-1",
    ]
    assert weather[1]["text"].startswith("阴")
    assert not any(issue.startswith("weather_fact_unverified:") for issue in issues)
    assert not any(issue.startswith("weather_location_mismatch:") for issue in issues)


def test_rail_fare_is_bound_to_the_selected_train_date_direction_and_seat(sample_itinerary):
    from tests.conftest import tool_call

    sample_itinerary["request_summary"].update(
        origin="南京", destination="上海", start_date="2026-10-01", end_date="2026-10-02"
    )
    route = sample_itinerary["transport"][0]
    route.update({
        "mode": "高铁", "from_name": "南京南", "to_name": "上海虹桥", "duration_min": 62,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-1"},
        "summary": "推荐G455次，10:29-11:31，二等座153元/人。",
    })
    step = route["route_steps"][0]
    step.update({
        "mode": "高铁", "from_name": "南京南", "to_name": "上海虹桥",
        "route_name": "G455次", "time_window": "10:29-11:31", "duration_min": 62,
        "fare_cny": 153, "instruction": "G455次二等座，153元/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    })
    candidates = [{
        "start_date": "2026-10-01", "start_train_code": "G455",
        "start_time": "10:29", "arrive_time": "11:31", "lishi": "01:02", "from_station": "南京南", "to_station": "上海虹桥",
        "prices": [{"seat_name": "二等座", "price": 153, "num": "有"}],
    }, {
        "start_date": "2026-10-01", "start_train_code": "G83",
        "start_time": "11:29", "arrive_time": "12:31", "lishi": "01:02", "from_station": "南京南", "to_station": "上海虹桥",
        "prices": [{"seat_name": "二等座", "price": 153, "num": "有"}],
    }]
    messages = [
        tool_call("rail-1", "rail__get-tickets", {
            "fromStation": "南京", "toStation": "上海", "date": "2026-10-01",
        }),
        {"role": "tool", "tool_call_id": "rail-1", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": candidates,
        }, ensure_ascii=False)},
    ]
    itinerary, issues = finalize_output(sample_itinerary, messages)
    assert itinerary["transport"][0]["route_steps"][0]["source"]["kind"] == "tool"
    assert itinerary["transport"][0]["route_steps"][0]["source"]["evidence_id"] == "rail-1"
    assert itinerary["transport"][0]["source"]["kind"] == "tool"
    assert not any("transport[0].route_steps[0]" in issue for issue in issues)

    step["route_name"] = "G999次"
    step["instruction"] = "G999次二等座，153元/人。"
    step["time_window"] = "11:29-12:31"
    route["source"] = {"kind": "knowledge"}
    itinerary, issues = finalize_output(sample_itinerary, messages)
    assert itinerary["transport"][0]["route_steps"][0]["source"]["kind"] == "knowledge"
    assert any("transport[0].route_steps[0]" in issue for issue in issues)
    unverified = itinerary["transport"][0]["route_steps"][0]
    assert unverified["fare_cny"] is None
    assert unverified["duration_min"] is None
    assert "G999" not in itinerary["answer"]


def test_vague_rail_claim_binds_to_available_candidate_from_same_query(sample_itinerary):
    from tests.conftest import tool_call

    sample_itinerary["request_summary"].update(
        origin="南京", destination="上海", start_date="2026-10-01", end_date="2026-10-01"
    )
    sample_itinerary["transport"] = [{
        "mode": "高铁", "from_name": "南京南站", "to_name": "上海虹桥站",
        "departure_window": "08:00-10:00", "duration_min": 60,
        "summary": "早班车，二等座价格待确认。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    candidate = {
        "start_date": "2026-10-01", "start_train_code": "G455",
        "start_time": "08:00", "arrive_time": "09:02", "lishi": "01:02",
        "from_station": "南京南", "to_station": "上海虹桥",
        "prices": [{"seat_name": "二等座", "price": 153, "num": "有"}],
    }
    messages = [
        {"role": "user", "content": "2026年10月1日南京到上海，选择二等座，查询真实车次。"},
        tool_call("rail-1", "rail__get-tickets", {
            "fromStation": "南京", "toStation": "上海", "date": "2026-10-01",
            "earliestStartTime": 8, "latestStartTime": 10,
        }),
        {"role": "tool", "tool_call_id": "rail-1", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [candidate],
        }, ensure_ascii=False)},
    ]

    itinerary, issues = finalize_output(sample_itinerary, messages)

    leg = itinerary["transport"][0]
    assert leg["source"]["kind"] == "tool"
    assert leg["source"]["evidence_id"] == "rail-1"
    assert leg["summary"] == "G455次，08:00-09:02，二等座 ¥153（查询时余票：有）"
    assert leg["route_steps"][0]["route_name"] == "G455"
    assert leg["fare_cny"] == 153
    assert not any(issue.startswith("rail_fact_unverified:") for issue in issues)


def test_weather_evidence_follows_artifact_read_back_to_original_tool(
    sample_itinerary,
):
    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    weather = sample_itinerary["days"][0]["weather"]
    weather.update(
        {
            "text": "小雨（WMO 51），17.4至28.7摄氏度，降水约3毫米。",
            "temp_min": 17.4,
            "temp_max": 28.7,
            "source": {"kind": "tool", "tool": "open_meteo__weather_forecast"},
        }
    )
    reference = "artifact://artifacts/weather.txt"
    forecast = json.dumps(
        {
            "daily": {
                "time": ["2026-10-01"],
                "temperature_2m_min": [17.4],
                "temperature_2m_max": [28.7],
                "precipitation_sum": [3],
                "weather_code": [51],
            }
        },
        ensure_ascii=False,
    )
    messages = [
        {
            "role": "tool",
            "content": json.dumps(
                {
                    "ok": True,
                    "tool": "open_meteo__weather_forecast",
                    "data": {"summary": "truncated", "preview": "truncated"},
                    "meta": {"ref": reference, "truncated": "externalized"},
                }
            ),
        },
        tool_message(
            "local__read_artifact",
            {"ref": reference, "content": forecast, "chars": len(forecast)},
        ),
    ]

    itinerary, issues = finalize_output(sample_itinerary, messages)

    assert itinerary["days"][0]["weather"]["source"]["kind"] == "tool"
    assert not any("weather" in issue for issue in issues)


def test_unconfirmed_weather_cannot_claim_failed_tool_source(sample_itinerary):
    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    weather = sample_itinerary["days"][0]["weather"]
    weather.update(
        {
            "text": "目标日期天气未能核验；出发前复查。",
            "temp_min": None,
            "temp_max": None,
            "source": {"kind": "tool", "tool": "open_meteo__weather_forecast"},
        }
    )

    itinerary, issues = finalize_output(
        sample_itinerary,
        [tool_message("open_meteo__weather_forecast", None, ok=False)],
    )

    source = itinerary["days"][0]["weather"]["source"]
    assert source["kind"] == "knowledge"
    assert source["tool"] is None
    assert any("days[0].weather" in issue for issue in issues)


def test_blank_activity_title_is_rejected_by_schema(sample_itinerary):
    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    sample_itinerary["days"][0]["items"][0]["title"] = "  "

    itinerary, issues = finalize_output(sample_itinerary, [])

    assert itinerary["days"][0]["items"][0]["title"] == "  "
    assert issues[0].startswith("schema_invalid:")
    assert "title" in issues[0]


def test_local_narrative_uses_schedule_math_and_preserves_lodging(sample_itinerary):
    item = sample_itinerary["days"][0]["items"][0]
    item.update(time_slot="08:33-14:49", duration_min=570)
    lodging = deepcopy(item)
    lodging.update(kind="stay", title="武陵源酒店住宿", time_slot="20:00-23:00", duration_min=180)
    sample_itinerary["days"][0]["items"].append(lodging)
    original = deepcopy(sample_itinerary)
    result = prepare_local_itinerary(sample_itinerary)
    assert result["days"][0]["items"][0]["duration_min"] == 376
    assert len(result["days"][0]["items"]) == 1
    assert any("武陵源酒店住宿" in note for note in result["unconfirmed"])
    assert result["answer"].startswith("行程已生成：杭州")
    assert result["days"][0]["items"][0]["duration_min"] == 376
    assert prepare_local_itinerary(result) == result
    assert sample_itinerary == original


def test_rendered_answer_does_not_invent_dates_people_or_prices(sample_itinerary):
    sample_itinerary["request_summary"].update(start_date=None, end_date=None, travelers=None)
    result = prepare_local_itinerary(sample_itinerary)
    answer = result["answer"]
    assert "日期未定" in answer and "人数待确认" in answer
    assert result["days"][0]["date"] == "第1天"
    assert "预算尚未完整估算" in answer and "合计0元" not in answer
    assert "行程详情" in answer
    assert len(answer) < 300


def test_rendered_answer_summarizes_long_advisories_without_removing_details(sample_itinerary):
    sample_itinerary["advisories"] = [
        {"message": f"第{index}天建议每天三处景点。 " * 20}
        for index in range(5)
    ]

    answer = render_itinerary_answer(sample_itinerary)

    assert len(answer) <= 500
    assert "5 项安排提示" in answer and "行程详情" in answer
    assert len(sample_itinerary["advisories"]) == 5


def test_rendered_answer_updates_after_activity_changes(sample_itinerary):
    first = render_itinerary_answer(sample_itinerary)
    sample_itinerary["days"][0]["items"][0].update(time_slot="10:00-11:00", duration_min=60)
    second = render_itinerary_answer(sample_itinerary)
    assert first == second
    assert "行程已生成" in second and "行程详情" in second


def test_rendered_answer_explains_same_place_transport_as_not_required(sample_itinerary):
    sample_itinerary["transport_coverage"] = [{
        "id": "same-place",
        "day_index": 0,
        "date": sample_itinerary["days"][0]["date"],
        "from_name": "西湖",
        "to_name": "西湖茶歇",
        "status": "not_required",
        "reason": "起终点已解析为同一地点，无需单独查询路线。",
    }]

    answer = render_itinerary_answer(sample_itinerary)

    assert "交通1段无需单独路线查询" in answer


def test_finalize_attaches_only_exactly_queried_geocode_to_map_item(sample_itinerary):
    from tests.conftest import tool_call

    messages = [
        tool_call("geo-1", "data__amap_geocode", {"address": "西湖"}),
        {"role": "tool", "tool_call_id": "geo-1", "content": json.dumps({
            "ok": True, "tool": "data__amap_geocode",
            "data": [{"formatted_address": "杭州市西湖", "location": "120.15,30.24"}],
        }, ensure_ascii=False)},
    ]
    itinerary, _ = finalize_output(sample_itinerary, messages)
    assert itinerary["days"][0]["items"][0]["geo"] == {"lng": 120.15, "lat": 30.24}

    sample_itinerary["days"][0]["items"][0]["title"] = "西湖与灵隐寺"
    itinerary, _ = finalize_output(sample_itinerary, messages)
    assert itinerary["days"][0]["items"][0]["geo"] is None


def test_finalize_clears_model_coordinates_and_reports_missing_map_and_local_route(sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["geo"] = {"lng": 110, "lat": 25}
    sample_itinerary["days"].append(deepcopy(sample_itinerary["days"][0]))
    itinerary, issues = finalize_output(sample_itinerary, [], render_answer=True)

    assert all(item["geo"] is None for day in itinerary["days"] for item in day["items"])
    assert any(note.startswith("地图暂不可用：") for note in itinerary["unconfirmed"])
    assert any("市内路线尚未纳入" in note for note in itinerary["unconfirmed"])
    assert "map_coverage: 没有行程点具有已核验坐标" in issues
    assert "route_coverage: 多日行程没有已核验的市内路线交通段" in issues
    assert "地图暂不可用" in itinerary["answer"]
    assert "市内路线尚未核验" in itinerary["answer"]


def test_ambiguous_geocode_candidates_are_not_assigned_to_itinerary_item(sample_itinerary):
    from tests.conftest import tool_call

    sample_itinerary["days"][0]["items"][0]["title"] = "漓江景区"
    messages = [
        tool_call("geo-1", "data__amap_geocode", {"address": "漓江景区", "city": "桂林"}),
        {"role": "tool", "tool_call_id": "geo-1", "content": json.dumps({
            "ok": True,
            "tool": "data__amap_geocode",
            "data": [
                {"formatted_address": "广西桂林灵川县漓江景区", "location": "110.43,25.14"},
                {"formatted_address": "广西桂林阳朔县漓江景区", "location": "110.52,24.91"},
            ],
        }, ensure_ascii=False)},
    ]

    itinerary, _ = finalize_output(sample_itinerary, messages)
    assert itinerary["days"][0]["items"][0]["geo"] is None


@pytest.mark.asyncio
async def test_local_defaults_fill_strict_optional_metadata_without_inventing_facts(sample_itinerary):
    from agent.integrations.registry import build_test_registry

    prepared = prepare_local_itinerary(sample_itinerary)
    result = json.loads(await build_test_registry().execute("local__submit_answer", prepared))
    assert result["ok"] is True and result["data"]["accepted"] is True
    item = result["data"]["itinerary"]["days"][0]["items"][0]
    assert item["geo"] is None
    assert item["source"]["retrieved_at"] is None


def test_invalid_patch_shape_is_preserved_for_validation_without_python_exception(sample_itinerary):
    sample_itinerary["transport"][0]["alternatives"] = "wrong shape"
    assert prepare_local_itinerary(sample_itinerary)["transport"][0]["alternatives"] == "wrong shape"
