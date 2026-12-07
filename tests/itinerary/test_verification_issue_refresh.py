"""Current evidence must drive validation rather than legacy notes or indexes."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.pipeline import _current_source_issues
from agent.itinerary.validation import check_itinerary
from agent.schemas import Itinerary


@pytest.fixture(autouse=True)
def isolated_status_databases(monkeypatch, tmp_path):
    monkeypatch.setenv("SOURCE_STATUS_DB_PATH", str(tmp_path / "source.sqlite3"))
    monkeypatch.setenv("EXTERNAL_RATE_LIMIT_DB", str(tmp_path / "rates.sqlite3"))


def city_departure():
    source = {"kind": "tool", "tool": "rail__get-tickets"}
    payload = {
        "answer": "", "request_summary": {
            "origin": "重庆", "destination": "成都", "start_date": "2026-11-21",
            "end_date": "2026-11-21", "travelers": 3,
        },
        "days": [{"date": "2026-11-21", "items": [{
            "title": "人民公园", "kind": "attraction", "time_slot": "13:00-14:00",
            "duration_min": 60, "tips": "按实际体力安排园内游览。", "source": {"kind": "inference"},
        }]}],
        "transport": [{
            "mode": "rail", "from_name": "沙坪坝站", "to_name": "成都东站",
            "summary": "G8612次，10:30-11:32，二等座156元/人。",
            "departure_window": "10:30-11:32", "duration_min": 62, "fare_cny": 156,
            "source": source,
        }],
    }
    candidate = {
        "start_date": "2026-11-21", "arrive_date": "2026-11-21", "start_train_code": "G8612",
        "from_station": "沙坪坝", "to_station": "成都东", "start_time": "10:30",
        "arrive_time": "11:32", "lishi": "01:02",
        "prices": [{"seat_name": "二等座", "price": 156, "num": "有"}],
    }
    messages = [{"role": "assistant", "tool_calls": [{
        "id": "outbound", "function": {"name": "rail__get-tickets", "arguments": json.dumps({
            "date": "2026-11-21", "fromStation": "重庆", "toStation": "成都",
        }, ensure_ascii=False)},
    }]}, {"role": "tool", "tool_call_id": "outbound", "content": json.dumps({
        "ok": True, "tool": "rail__get-tickets", "data": [candidate],
    }, ensure_ascii=False)}]
    return payload, messages


def origin_issues(payload, messages):
    result = check_itinerary(payload, messages=messages, require_answer_structure=False)
    return [issue for issue in result["issues"] if "从用户出发地" in issue]


def test_city_query_proves_actual_shapingba_departure_without_note_or_model_evidence_id():
    payload, messages = city_departure()
    before = deepcopy(payload)
    assert origin_issues(payload, messages) == []
    assert payload == before


@pytest.mark.parametrize("conflict", ["date", "query_direction", "result_direction", "evidence_id", "failed", "note_only"])
def test_city_departure_rejects_unproven_scope_even_with_forged_note(conflict):
    payload, messages = city_departure()
    payload["transport"][0]["source"].update(
        evidence_id="outbound", note="城市范围查询 重庆→成都",
    )
    args = json.loads(messages[0]["tool_calls"][0]["function"]["arguments"])
    envelope = json.loads(messages[1]["content"])
    if conflict == "date":
        args["date"] = envelope["data"][0]["start_date"] = "2026-11-22"
    elif conflict == "query_direction":
        args["fromStation"], args["toStation"] = "成都", "重庆"
    elif conflict == "result_direction":
        envelope["data"][0].update(from_station="成都东", to_station="沙坪坝")
    elif conflict == "evidence_id":
        payload["transport"][0]["source"]["evidence_id"] = "another-call"
    elif conflict == "failed":
        envelope["ok"] = False
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
    messages[1]["content"] = json.dumps(envelope, ensure_ascii=False)
    assert origin_issues(payload, [] if conflict == "note_only" else messages)


def test_removed_route_claim_does_not_survive_as_an_accusation_at_an_absent_path():
    payload, _ = city_departure()
    claim = "hallucination_suspect: transport[1].route_steps[0] 标注为 tool 但结果中找不到依据"
    assert _current_source_issues(Itinerary.model_validate(payload), [claim]) == []


def test_removed_optional_rail_alternative_does_not_keep_a_historical_blocker():
    payload, messages = city_departure()
    error = "rail_alternative_unverified: transport[0].alternatives[0]"
    assert _current_source_issues(Itinerary.model_validate(payload), [error], messages) == []
    payload["transport"][0]["alternatives"] = [{
        "mode": "rail", "from_name": "沙坪坝", "to_name": "成都东",
        "instruction": "G9999次未核验，票价待确认。", "source": {"kind": "inference"},
    }]
    assert _current_source_issues(Itinerary.model_validate(payload), [error], messages) == [error]


def test_demoted_map_claim_keeps_real_route_mismatch_without_obsolete_tool_accusation():
    payload, _ = city_departure()
    payload["transport"][0].update(mode="transit", from_name="苏州站", to_name="拙政园")
    payload["transport"][0]["source"] = {"kind": "knowledge", "note": "路线查询端点与此交通段不匹配；该段待核验。"}
    claim = "hallucination_suspect: transport[0] 标注为 tool 但结果中找不到依据"
    mismatch = "route_fact_unverified: transport[0]"
    assert _current_source_issues(Itinerary.model_validate(payload), [claim, mismatch]) == [mismatch]


def test_old_index_accusation_is_cleared_only_when_current_rail_fact_has_exact_evidence():
    payload, messages = city_departure()
    payload["transport"][0]["source"]["evidence_id"] = "outbound"
    itinerary = Itinerary.model_validate(payload)
    claim = "hallucination_suspect: transport[0] 标注为 tool 但结果中找不到依据"
    assert _current_source_issues(itinerary, [claim], messages) == []
    assert _current_source_issues(itinerary, [claim], []) == [claim]
    itinerary.transport[0].fare_cny = 1
    assert _current_source_issues(itinerary, [claim], messages) == [claim]


def scheduled_rail():
    payload, messages = city_departure()
    payload["transport"][0]["source"]["evidence_id"] = "outbound"
    payload["days"][0]["items"] = [{
        "title": "沙坪坝站出发", "kind": "transport", "time_slot": "10:30-11:32",
        "duration_min": 62, "tips": "G8612次，二等座156元/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"},
    }]
    return Itinerary.model_validate(payload), messages


def test_final_scheduled_rail_clears_old_gap_and_old_tool_accusation():
    itinerary, messages = scheduled_rail()
    path = "days[0].items[0]"
    errors = [f"rail_fact_unverified: {path}",
              f"hallucination_suspect: {path} 标注为 tool 但结果中找不到依据"]
    assert _current_source_issues(itinerary, errors, messages) == []
    assert _current_source_issues(itinerary, errors, []) == errors


@pytest.mark.parametrize("conflict", ["date", "train", "seat", "fare", "evidence", "duration"])
def test_scheduled_rail_gap_stays_when_current_fact_is_not_proven(conflict):
    itinerary, messages = scheduled_rail()
    item = itinerary.days[0].items[0]
    if conflict == "date":
        itinerary.days[0].date = "2026-11-22"
    elif conflict == "train":
        item.tips = item.tips.replace("G8612", "G9999")
    elif conflict == "seat":
        item.tips = item.tips.replace("二等座", "一等座")
    elif conflict == "fare":
        item.tips = item.tips.replace("156", "157")
    elif conflict == "evidence":
        item.source.evidence_id = "wrong-call"
    elif conflict == "duration":
        item.duration_min = 61
    error = "rail_fact_unverified: days[0].items[0]"
    assert _current_source_issues(itinerary, [error], messages) == [error]


def test_current_unsupported_map_tool_claim_is_not_hidden_by_route_mismatch_warning():
    payload, messages = city_departure()
    payload["transport"][0]["source"] = {"kind": "tool", "tool": "data__amap_route"}
    claim = "hallucination_suspect: transport[0] 标注为 tool 但结果中找不到依据"
    mismatch = "route_fact_unverified: transport[0]"
    assert _current_source_issues(Itinerary.model_validate(payload), [claim, mismatch], messages) == [claim, mismatch]


def test_final_rail_evidence_replaces_only_obsolete_missing_evidence_notice():
    from agent.itinerary.pipeline import finalize_output
    from tests.itinerary.test_budget_disclosure import _budget_case, _rail_evidence

    item = _budget_case()
    messages = _rail_evidence(item)
    obsolete = "铁路车次、票价或时刻缺少日期、方向及席别的精确证据；铁路费用仅为待确认估算，不代表已核验票价。"
    item.unconfirmed = [obsolete, "拙政园门票和开放预约规则待确认", "铁路余票会变化，购买前请复查"]
    result, _ = finalize_output(item.model_dump(mode="json"), messages)
    assert obsolete not in result["unconfirmed"]
    assert "拙政园门票和开放预约规则待确认" in result["unconfirmed"]
    assert "铁路余票会变化，购买前请复查" in result["unconfirmed"]


@pytest.mark.parametrize("template", [
    "{day}实际天气状况（仅参考历史数据）",
    "天气数据为{day}参考值，不代表实际行程日期。",
])
def test_final_weather_evidence_removes_historical_only_claim_without_erasing_booking_gaps(sample_itinerary, template):
    from datetime import UTC, datetime, timedelta

    from agent.itinerary.pipeline import finalize_output
    from tests.itinerary.test_weather_binding import forecast_messages

    day = (datetime.now(UTC) + timedelta(days=2)).date().isoformat()
    sample_itinerary["request_summary"].update(start_date=day, end_date=day)
    sample_itinerary["transport"] = []
    sample_itinerary["days"] = [{"date": day, "weather": None, "items": []}]
    obsolete = template.format(day=day)
    sample_itinerary["unconfirmed"] = [obsolete, "门票价格待确认", "天气会变化，出发前复查"]
    messages = [{"role": "user", "content": f"{day}去杭州，1名成人"}, *forecast_messages(day)]
    result, _ = finalize_output(sample_itinerary, messages)
    assert result["days"][0]["weather"] is not None
    assert obsolete not in result["unconfirmed"]
    assert "门票价格待确认" in result["unconfirmed"]
    assert "天气会变化，出发前复查" in result["unconfirmed"]


@pytest.mark.parametrize("covered", [True, False])
def test_generic_local_route_gap_is_removed_only_when_all_required_local_legs_are_verified(covered):
    from agent.itinerary.notices import refresh_final_notices
    from agent.itinerary.routes import _verify_route_coverage
    from agent.itinerary.schedule import required_transport
    from tests.itinerary.test_route_schedule import _planned

    itinerary = Itinerary.model_validate(_planned())
    itinerary.transport_coverage = required_transport(itinerary)
    _verify_route_coverage(itinerary, [], [], None)
    assert itinerary.transport_coverage[0].status == "verified"
    if not covered:
        itinerary.transport_coverage[0].status = "self_arranged"
        itinerary.transport_coverage[0].evidence_id = None
    obsolete = "本地接驳路线未核验，建议自行安排。"
    specific = "西湖至灵隐寺的无障碍入口接驳路线仍待确认。"
    itinerary.unconfirmed = [obsolete, specific, "实际路况和天气可能变化，出发前复查。"]
    refresh_final_notices(itinerary, [], [])
    assert (obsolete in itinerary.unconfirmed) is not covered
    assert specific in itinerary.unconfirmed
    assert "实际路况和天气可能变化，出发前复查。" in itinerary.unconfirmed


@pytest.mark.parametrize("evidence", ["missing", "different_date"])
def test_weather_date_disclaimer_remains_when_same_date_weather_is_not_proven(sample_itinerary, evidence):
    from datetime import UTC, datetime, timedelta

    from agent.itinerary.pipeline import finalize_output
    from tests.itinerary.test_weather_binding import forecast_messages

    day = (datetime.now(UTC) + timedelta(days=2)).date().isoformat()
    sample_itinerary["request_summary"].update(start_date=day, end_date=day)
    sample_itinerary["transport"] = []
    sample_itinerary["days"] = [{"date": day, "weather": None, "items": []}]
    note = f"天气数据为{day}参考值，不代表实际行程日期。"
    sample_itinerary["unconfirmed"] = [note]
    messages = [{"role": "user", "content": f"{day}去杭州"}]
    if evidence == "different_date":
        other = (datetime.now(UTC) + timedelta(days=3)).date().isoformat()
        messages.extend(forecast_messages(other))
    result, _ = finalize_output(sample_itinerary, messages)
    assert note in result["unconfirmed"]


@pytest.mark.parametrize("query,expected", [
    ("杭州一日游，午间安排用餐", ["西湖"]),
    ("杭州一日游，尽量少走路，午间休息一小时", ["少走路", "午休", "西湖"]),
    ("杭州一日游，不安排午休", ["西湖"]),
    ("杭州一日游，不用少走路，也不安排午休", ["西湖"]),
    ("杭州一日游，每天步行不超过1公里", ["少走路", "西湖"]),
])
def test_planned_walk_and_rest_advice_does_not_become_an_unrequested_user_preference(sample_itinerary, query, expected):
    from agent.itinerary.notices import refresh_final_notices

    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.request_summary.preferences = ["少走路", "午休", "西湖"]
    before = itinerary.model_dump(mode="json")["days"]
    refresh_final_notices(itinerary, [{"role": "user", "content": query}], [])
    assert itinerary.request_summary.preferences == expected
    assert itinerary.model_dump(mode="json")["days"] == before


def test_unrequested_party_assumption_is_removed_without_deleting_a_route_gap(sample_itinerary):
    from agent.itinerary.pipeline import finalize_output

    note = "苏州北站至平江路的精确步行路线（因老人同行需调整）"
    sample_itinerary["unconfirmed"] = [note]
    sample_itinerary["request_summary"]["preferences"] = ["老人同行（少走路）", "西湖"]
    sample_itinerary["days"][0]["items"][0]["tips"] = "老人同行请留意台阶，园内仍需步行。"
    sample_itinerary["follow_up_questions"] = ["是否需要根据老人同行情况增加休息？", "是否有饮食禁忌？"]
    messages = [{"role": "user", "content": "1名成人杭州一日游，不住酒店"}]
    result, _ = finalize_output(sample_itinerary, messages)
    assert "苏州北站至平江路的精确步行路线" in result["unconfirmed"]
    assert not any("老人同行" in value for value in result["unconfirmed"])
    assert result["request_summary"]["preferences"] == ["西湖"]
    assert result["days"][0]["items"][0]["tips"] == "请留意台阶，园内仍需步行。"
    assert result["follow_up_questions"] == ["是否有饮食禁忌？"]
    result, _ = finalize_output(sample_itinerary, [{"role": "user", "content": "带老人杭州一日游"}])
    assert note in result["unconfirmed"]


@pytest.mark.parametrize("tips", [None, "请留意台阶，园内仍需步行。"])
def test_companion_cleanup_preserves_tips_without_a_companion_assumption(sample_itinerary, tips):
    from agent.itinerary.notices import refresh_final_notices

    sample_itinerary["days"][0]["items"][0]["tips"] = tips
    itinerary = Itinerary.model_validate(sample_itinerary)
    refresh_final_notices(itinerary, [{"role": "user", "content": "1名成人杭州一日游"}], [])
    assert itinerary.days[0].items[0].tips == tips


def test_city_forecast_notice_refresh_does_not_require_all_daily_places_within_five_km(sample_itinerary):
    from datetime import UTC, datetime, timedelta

    from agent.itinerary.notices import refresh_final_notices
    from tests.itinerary.test_weather_binding import forecast_messages

    day = (datetime.now(UTC) + timedelta(days=2)).date().isoformat()
    sample_itinerary["request_summary"].update(start_date=day, end_date=day)
    sample_itinerary["transport"] = []
    sample_itinerary["days"] = [{"date": day, "items": [], "weather": {
        "text": "晴，最低18°C，最高26°C", "temp_min": 18, "temp_max": 26,
        "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather-existing"}}}]
    sample_itinerary["map_places"] = [
        {"id": "lake", "name": "西湖", "geo": {"lng": 120.15, "lat": 30.25}, "day_indexes": [0],
         "source": {"kind": "tool"}},
        {"id": "station", "name": "杭州东站", "geo": {"lng": 120.23, "lat": 30.30}, "day_indexes": [0],
         "source": {"kind": "tool"}}]
    obsolete = f"{day}实际天气状况（仅参考历史数据）"
    sample_itinerary["unconfirmed"] = [obsolete]
    messages = [{"role": "user", "content": f"{day}杭州一日游"}, *forecast_messages(day)]
    itinerary = Itinerary.model_validate(sample_itinerary)
    refresh_final_notices(itinerary, messages, [])
    assert obsolete not in itinerary.unconfirmed
