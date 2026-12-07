"""Related domain regressions with shared imports and explicit fixtures."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.evidence import _bind_rail_candidate, _rail_result_rows
from agent.itinerary.pipeline import (
    _normalize_verified_roundtrip_summaries,
    _prepare_rail_facts,
    finalize_output,
)
from agent.itinerary.validation import (
    check_itinerary,
    normalize_fixed_time_claims,
    normalize_verified_rail_windows,
)
from agent.schemas import Itinerary, TransportItem, TransportStep
from tests.conftest import tool_call
from tests.runtime.test_loop_contract import legacy_budget_values


@pytest.mark.parametrize("data, expected", [
    ([{"train": "G1"}], [{"train": "G1"}]),
    ('[{"train": "G1"}]', [{"train": "G1"}]),
    ([], []),
    ("[]", []),
    ("{broken", None),
    ('{"train": "G1"}', None),
    ({"train": "G1"}, None),
    (None, None),
    (True, None),
])
def test_rail_result_rows_preserves_candidates_and_rejects_non_arrays(data, expected):
    assert _rail_result_rows({"data": data}) == expected


def _city_station_selection():
    call_id = "city-station-selection"
    source = {"kind": "tool", "tool": "rail__get-tickets"}
    fact = TransportItem(
        mode="train",
        from_name="上海虹桥站",
        to_name="杭州东站",
        departure_window="11:57-12:31",
        duration_min=34,
        fare_cny=61,
        summary="G1333次，二等座61元/人，11:57-12:31。",
        source=source,
        route_steps=[TransportStep(
            mode="train",
            from_name="上海虹桥站",
            to_name="杭州东站",
            time_window="11:57-12:31",
            duration_min=34,
            fare_cny=61,
            instruction="乘坐G1333次列车二等座。",
            source=source,
        )],
    )
    candidate = {
        "start_date": "2026-10-26",
        "arrive_date": "2026-10-26",
        "start_train_code": "G1333",
        "from_station": "金山北",
        "to_station": "杭州东",
        "start_time": "11:57",
        "arrive_time": "12:31",
        "lishi": "00:34",
        "prices": [{"seat_name": "二等座", "price": 61, "num": "有"}],
    }
    messages = [
        {"role": "user", "content": "3人从上海去杭州，二等座往返。"},
        {
            "role": "assistant",
            "tool_calls": [{
                "id": call_id,
                "function": {
                    "name": "rail__get-tickets",
                    "arguments": json.dumps({
                        "date": "2026-10-26",
                        "fromStation": "上海",
                        "toStation": "杭州",
                    }, ensure_ascii=False),
                },
            }],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": [candidate],
            }, ensure_ascii=False),
        },
    ]
    return fact, messages, call_id


def test_complete_city_selection_can_use_the_actual_jinshan_station():
    fact, messages, call_id = _city_station_selection()

    assert _bind_rail_candidate(
        fact, messages, "2026-10-26", "二等座", "上海", "杭州"
    )

    assert (fact.from_name, fact.to_name) == ("金山北站", "杭州东站")
    assert fact.departure_window == "11:57-12:31"
    assert fact.duration_min == 34
    assert fact.fare_cny == 61
    assert fact.source.evidence_id == call_id
    assert len(fact.route_steps) == 1
    assert fact.route_steps[0].from_name == "金山北站"
    assert fact.route_steps[0].fare_cny == 61
    assert fact.route_steps[0].source.evidence_id == call_id


def test_city_departure_provenance_is_synced_before_repeated_finalization(sample_itinerary):
    fact, messages, call_id = _city_station_selection()
    assert _bind_rail_candidate(fact, messages, "2026-10-26", "二等座", "上海", "杭州")
    sample_itinerary["request_summary"].update(origin="上海", destination="杭州", start_date="2026-10-26", end_date="2026-10-26")
    sample_itinerary["transport"] = [fact.model_dump(mode="json")]
    sample_itinerary["days"][0].update(date="2026-10-26", items=[{
        "title": "金山北站→杭州东站", "kind": "transport", "time_slot": "11:57-12:31", "duration_min": 34,
        "tips": "G1333次，二等座61元/人。", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": call_id},
    }])
    first, _ = finalize_output(sample_itinerary, messages, render_answer=True)
    second, _ = finalize_output(first, messages, render_answer=True)
    first_item = first["days"][0]["items"][0]
    assert first_item["source"]["note"] == first["transport"][0]["source"]["note"]
    assert "城市范围查询 上海→杭州" in first_item["source"]["note"]
    assert first_item == second["days"][0]["items"][0]


def test_complete_nested_selection_can_use_the_unique_parent_train_code():
    fact, messages, call_id = _city_station_selection()
    fact.route_steps[0].instruction = "乘坐二等座列车。"

    assert _bind_rail_candidate(
        fact, messages, "2026-10-26", "二等座", "上海", "杭州"
    )
    assert fact.from_name == "金山北站"
    assert fact.route_steps[0].route_name == "G1333"
    assert fact.source.evidence_id == call_id


@pytest.mark.parametrize("conflict", ["station_lock", "code", "duration", "fare", "window"])
def test_parent_code_inheritance_preserves_selection_constraints(conflict):
    fact, messages, _ = _city_station_selection()
    step = fact.route_steps[0]
    step.instruction = "乘坐二等座列车。"
    if conflict == "station_lock":
        messages[0]["content"] += "必须从上海虹桥站出发。"
    elif conflict == "code":
        fact.summary = "G9999次，二等座61元/人。"
    elif conflict == "duration":
        step.duration_min = 39
    elif conflict == "fare":
        step.fare_cny = 183
    else:
        step.time_window = "11:57-12:35"
    before = fact.model_dump(mode="json")

    assert not _bind_rail_candidate(
        fact, messages, "2026-10-26", "二等座", "上海", "杭州"
    )
    assert fact.model_dump(mode="json") == before


@pytest.mark.parametrize(
    "conflict", ["parent_duration", "group_total_in_per_person_fare", "parent_window"]
)
def test_station_rewrite_does_not_hide_conflicting_structured_rail_fields(conflict):
    fact, messages, _ = _city_station_selection()
    if conflict == "parent_duration":
        fact.duration_min = 39
    elif conflict == "group_total_in_per_person_fare":
        fact.route_steps[0].fare_cny = 183
    else:
        fact.departure_window = "11:00-12:00"
    before = fact.model_dump(mode="json")

    assert not _bind_rail_candidate(
        fact, messages, "2026-10-26", "二等座", "上海", "杭州"
    )
    assert fact.model_dump(mode="json") == before


def test_station_rewrite_allowed_when_user_never_named_a_station():
    """压缩请求不等于锁站：用户没点名车站时，车站以查询结果为准。"""
    fact, messages, _ = _city_station_selection()
    messages[0]["content"] = (
        "出发地：上海\n\n目的地：杭州。\n3人。\n"
        "本次补充：二等座往返，按之前要求安排。"
    )

    assert _bind_rail_candidate(
        fact, messages, "2026-10-26", "二等座", "上海", "杭州"
    )
    assert "金山北" in fact.from_name


def test_station_rewrite_refused_when_user_named_a_station():
    fact, messages, _ = _city_station_selection()
    messages[0]["content"] = "3人从上海去杭州，二等座往返，必须从上海虹桥站出发。"
    before = fact.model_dump(mode="json")

    assert not _bind_rail_candidate(
        fact, messages, "2026-10-26", "二等座", "上海", "杭州"
    )
    assert fact.model_dump(mode="json") == before


@pytest.mark.parametrize("conflict", ["duration", "fare", "window"])
def test_exact_station_candidate_keeps_existing_fact_correction(conflict):
    fact, messages, call_id = _city_station_selection()
    envelope = json.loads(messages[-1]["content"])
    envelope["data"][0]["from_station"] = "上海虹桥"
    messages[-1]["content"] = json.dumps(envelope, ensure_ascii=False)
    if conflict == "duration":
        fact.duration_min = 39
    elif conflict == "fare":
        fact.route_steps[0].fare_cny = 183
    else:
        fact.departure_window = "11:00-12:00"

    assert _bind_rail_candidate(
        fact, messages, "2026-10-26", "二等座", "上海", "杭州"
    )
    assert (fact.from_name, fact.to_name) == ("上海虹桥站", "杭州东站")
    assert fact.departure_window == "11:57-12:31"
    assert fact.duration_min == 34
    assert fact.fare_cny == 61
    assert fact.route_steps[0].fare_cny == 61
    assert fact.source.evidence_id == call_id


def test_non_rail_substep_does_not_require_a_nested_train_selection_for_station_change():
    fact, messages, call_id = _city_station_selection()
    fact.route_steps = [TransportStep(
        mode="walk",
        from_name="候车区",
        to_name="检票口",
        duration_min=5,
        instruction="预留站内步行时间，尚未核验。",
        source={"kind": "inference"},
    )]

    assert _bind_rail_candidate(
        fact, messages, "2026-10-26", "二等座", "上海", "杭州"
    )
    assert (fact.from_name, fact.to_name) == ("金山北站", "杭州东站")
    assert len(fact.route_steps) == 1
    assert fact.route_steps[0].route_name == "G1333"
    assert fact.source.evidence_id == call_id


def _unselected_city_station_step():
    fact, messages, call_id = _city_station_selection()
    fact.from_name = "上海站"
    fact.summary = "二等座 ¥61，车次待核验。"
    fact.duration_min = None
    fact.departure_window = None
    step = fact.route_steps[0]
    step.from_name = fact.from_name
    step.route_name = None
    step.time_window = None
    step.duration_min = None
    step.instruction = "乘坐二等座列车。"
    return fact, messages, call_id


@pytest.mark.parametrize("fare", [None, 61])
@pytest.mark.parametrize("direction", ["outbound", "return"])
def test_unselected_rail_step_binds_the_unique_city_candidate(direction, fare):
    fact, messages, call_id = _unselected_city_station_step()
    fact.fare_cny = fare
    fact.route_steps[0].fare_cny = fare
    origin, destination = "上海", "杭州"
    if direction == "return":
        origin, destination = destination, origin
        fact.from_name, fact.to_name = fact.to_name, fact.from_name
        step = fact.route_steps[0]
        step.from_name, step.to_name = fact.from_name, fact.to_name
        arguments = json.loads(messages[1]["tool_calls"][0]["function"]["arguments"])
        arguments.update(fromStation=origin, toStation=destination)
        messages[1]["tool_calls"][0]["function"]["arguments"] = json.dumps(arguments)
        envelope = json.loads(messages[-1]["content"])
        candidate = envelope["data"][0]
        candidate.update(
            from_station="杭州东", to_station="金山北", start_train_code="G7550",
        )
        messages[-1]["content"] = json.dumps(envelope, ensure_ascii=False)

    assert _bind_rail_candidate(
        fact, messages, "2026-10-26", "二等座", origin, destination,
    )

    assert (fact.from_name, fact.to_name) == (
        ("金山北站", "杭州东站") if direction == "outbound" else ("杭州东站", "金山北站")
    )
    assert fact.source.evidence_id == call_id
    assert fact.route_steps[0].route_name == ("G1333" if direction == "outbound" else "G7550")
    assert fact.route_steps[0].fare_cny == 61


@pytest.mark.parametrize("claim", [
    "code", "window", "duration", "parent_window", "parent_duration",
    "fare", "parent_fare", "summary_fare", "endpoint", "instruction_time",
    "seat", "evidence_id", "duplicate_candidate",
])
def test_placeholder_exception_does_not_hide_selection_or_fact_conflicts(claim):
    fact, messages, _ = _unselected_city_station_step()
    step = fact.route_steps[0]
    if claim == "code":
        step.route_name = "G9999"
    elif claim == "window":
        step.time_window = "11:00-12:00"
    elif claim == "duration":
        step.duration_min = 39
    elif claim == "parent_window":
        fact.departure_window = "11:00-12:00"
    elif claim == "parent_duration":
        fact.duration_min = 39
    elif claim == "fare":
        step.fare_cny = 183
    elif claim == "parent_fare":
        fact.fare_cny = 183
    elif claim == "summary_fare":
        fact.summary = "二等座 ¥183，车次待核验。"
    elif claim == "endpoint":
        step.from_name = "苏州北站"
    elif claim == "instruction_time":
        step.instruction = "11:00出发，乘坐二等座列车。"
    elif claim == "seat":
        step.instruction = "乘坐一等座列车。"
    elif claim == "evidence_id":
        step.source.evidence_id = "another-result"
    else:
        envelope = json.loads(messages[-1]["content"])
        envelope["data"].append(dict(envelope["data"][0]))
        messages[-1]["content"] = json.dumps(envelope, ensure_ascii=False)
    before = fact.model_dump(mode="json")

    assert not _bind_rail_candidate(
        fact, messages, "2026-10-26", "二等座", "上海", "杭州",
    )
    assert fact.model_dump(mode="json") == before


RETURN_CALL = "rail-return-vector"


RETURN_TICKET = {
    "start_date": "2026-11-05",
    "arrive_date": "2026-11-05",
    "start_train_code": "G32",
    "from_station": "上海虹桥",
    "to_station": "南京南",
    "start_time": "19:25",
    "arrive_time": "20:24",
    "lishi": "00:59",
    "prices": [{"seat_name": "二等座", "price": 147, "num": "有"}],
}


def _rail_messages(tickets, call_id=RETURN_CALL):
    return [
        tool_call(
            call_id,
            "rail__get-tickets",
            {"date": "2026-11-05", "fromStation": "上海", "toStation": "南京"},
        ),
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(
                {"ok": True, "tool": "rail__get-tickets", "data": tickets},
                ensure_ascii=False,
            ),
        },
    ]


def _payload(
    *,
    window="08:30-20:24",
    duration=59,
    title="上海虹桥出发返回南京",
    tips="乘坐G32次，二等座，147元/人。",
    evidence_id=None,
    source=None,
):
    return {
        "answer": "概览：测试。交通方案：铁路往返。逐日安排：外滩与豫园。提醒与未确认项：无。",
        "request_summary": {
            "origin": "南京",
            "destination": "上海",
            "start_date": "2026-11-04",
            "end_date": "2026-11-05",
            "travelers": 2,
        },
        "transport": [],
        "days": [
            {
                "date": "2026-11-04",
                "items": [
                    {
                        "time_slot": "10:30-12:30",
                        "title": "游览外滩",
                        "duration_min": 120,
                        "tips": "沿江步行至外滩观景平台，注意人流与返程集合时间。",
                        "source": {"kind": "inference"},
                    },
                    {
                        "time_slot": "14:00-16:30",
                        "title": "游览豫园",
                        "duration_min": 150,
                        "tips": "从九曲桥入口进入，闭园前一小时停止入场。",
                        "source": {"kind": "inference"},
                    },
                ],
            },
            {
                "date": "2026-11-05",
                "items": [
                    {
                        "time_slot": window,
                        "title": title,
                        "kind": "transport",
                        "duration_min": duration,
                        "fixed_time": True,
                        "tips": tips,
                        "source": source
                        or {
                            "kind": "tool",
                            "tool": "rail__get-tickets",
                            "evidence_id": evidence_id,
                        },
                    },
                    {
                        "time_slot": "09:00-11:00",
                        "title": "自由活动或休息",
                        "kind": "activity",
                        "duration_min": 120,
                        "tips": "按体力在南京路一带慢行，遇雨就近休息。",
                        "source": {"kind": "inference"},
                    },
                    {
                        "time_slot": "11:00-12:30",
                        "title": "午餐",
                        "kind": "meal",
                        "duration_min": 90,
                        "tips": "选择人民广场附近的本地餐馆，避开正午排队高峰。",
                        "source": {"kind": "inference"},
                    },
                ],
            },
        ],
        "unconfirmed": [],
    }


def test_verified_ticket_backfills_widened_rail_window():
    payload = _payload()
    before = deepcopy(payload)

    result = normalize_verified_rail_windows(payload, _rail_messages([RETURN_TICKET]))

    item = result["days"][1]["items"][0]
    assert item["time_slot"] == "19:25-20:24"
    assert item["duration_min"] == 59
    assert payload == before, "原始草稿不得被就地修改"
    assert any("19:25-20:24" in note and "G32次" in note for note in result["unconfirmed"])
    # 幂等：同一份证据重复回填不再变化、不再追加说明
    assert normalize_verified_rail_windows(result, _rail_messages([RETURN_TICKET])) == result


def test_rail_keeps_its_window_when_no_evidence_matches():
    payload = _payload()

    assert normalize_verified_rail_windows(payload, []) == payload
    assert normalize_verified_rail_windows(payload, None) == payload

    other_train = {**RETURN_TICKET, "start_train_code": "G76"}
    assert normalize_verified_rail_windows(payload, _rail_messages([other_train])) == payload

    other_date = {**RETURN_TICKET, "start_date": "2026-11-06"}
    assert normalize_verified_rail_windows(payload, _rail_messages([other_date])) == payload


def test_rail_keeps_its_window_when_evidence_is_ambiguous():
    payload = _payload()
    messages = _rail_messages([RETURN_TICKET]) + _rail_messages(
        [RETURN_TICKET], call_id="rail-return-vector-2"
    )

    assert normalize_verified_rail_windows(payload, messages) == payload


def test_rail_keeps_its_window_when_duration_disagrees():
    payload = _payload(duration=120)

    assert normalize_verified_rail_windows(payload, _rail_messages([RETURN_TICKET])) == payload


def test_rail_keeps_its_window_when_stations_are_not_mentioned():
    payload = _payload(title="返程列车", tips="乘坐G32次，二等座。")

    assert normalize_verified_rail_windows(payload, _rail_messages([RETURN_TICKET])) == payload


def test_rail_keeps_its_window_when_ticket_is_not_self_consistent():
    payload = _payload()
    stale = {**RETURN_TICKET, "lishi": "01:30"}

    assert normalize_verified_rail_windows(payload, _rail_messages([stale])) == payload


def test_backfill_preserves_rail_binding_fields():
    payload = _payload(evidence_id=RETURN_CALL)

    result = normalize_verified_rail_windows(payload, _rail_messages([RETURN_TICKET]))

    item = result["days"][1]["items"][0]
    assert item["time_slot"] == "19:25-20:24"
    assert item["source"] == {
        "kind": "tool",
        "tool": "rail__get-tickets",
        "evidence_id": RETURN_CALL,
    }
    assert item["fixed_time"] is True


def test_bound_evidence_id_must_match_the_returning_call():
    payload = _payload(evidence_id="some-other-call")

    assert normalize_verified_rail_windows(payload, _rail_messages([RETURN_TICKET])) == payload


def test_backfill_removes_day_too_long_and_overlap():
    payload = _payload()

    before = check_itinerary(payload, require_answer_structure=False)
    before_codes = {error["code"] for error in before["field_errors"]}
    assert {"day_too_long", "time_overlap"} <= before_codes

    fixed = normalize_verified_rail_windows(payload, _rail_messages([RETURN_TICKET]))
    after = check_itinerary(fixed, require_answer_structure=False)
    after_codes = {error["code"] for error in after["field_errors"]}

    assert "day_too_long" not in after_codes
    assert "time_overlap" not in after_codes
    assert fixed["days"][1]["items"][0]["time_slot"] == "19:25-20:24"


def test_fixed_time_normalization_applies_the_rail_backfill():
    payload = _payload()

    result = normalize_fixed_time_claims(payload, _rail_messages([RETURN_TICKET]))

    assert result["days"][1]["items"][0]["time_slot"] == "19:25-20:24"
    # 非铁路项的固定时段判定不受影响
    assert result["days"][0]["items"][0].get("fixed_time", False) is False


def test_verified_window_also_binds_missing_evidence_id():
    """模型只声明了工具、没留证据 id 时，系统按同一轮真实班次把它补上。"""
    payload = _payload(window="19:25-20:24", duration=59, evidence_id=None)
    result = normalize_verified_rail_windows(payload, _rail_messages([RETURN_TICKET]))
    item = result["days"][1]["items"][0]
    assert item["source"]["evidence_id"] == RETURN_CALL
    assert item["source"]["kind"] == "tool"
    assert item["source"]["tool"] == "rail__get-tickets"


def test_existing_evidence_id_is_never_overwritten():
    payload = _payload(window="19:25-20:24", duration=59, evidence_id="model-own-call")
    result = normalize_verified_rail_windows(payload, _rail_messages([RETURN_TICKET]))
    assert result["days"][1]["items"][0]["source"]["evidence_id"] == "model-own-call"


def _rail_budget_plan(sample_itinerary, total=558, limit=800):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(
        origin="上海", destination="苏州", start_date="2026-10-28",
        end_date="2026-10-28", travelers=1, budget_cny=limit,
    )
    raw["days"] = [{"date": "2026-10-28", "items": []}]
    raw["transport"] = [
        {
            "mode": "高铁", "from_name": "上海虹桥站", "to_name": "苏州北站",
            "day_index": 0, "departure_window": "08:10-08:32", "duration_min": 22,
            "fare_cny": 44, "summary": "G19次，08:10-08:32，二等座44元。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "missing"},
        },
    ]
    raw["budget_estimate"] = {
        "total_cny": total,
        "breakdown": [
            {"item": "往返铁路", "amount_cny": 68},
            {"item": "门票", "amount_cny": 40},
            {"item": "餐饮", "amount_cny": 50},
            {"item": "其他费用（估算）", "amount_cny": total - 258},
            {"item": "市内交通（估算）", "amount_cny": 100},
        ],
    }
    messages = [{"role": "user", "content": "1人从上海去苏州当天往返，二等座。"}]
    return raw, messages


@pytest.mark.parametrize("total,limit", [(558, 800), (3798, 3000)])
def test_unverified_rail_preserves_all_cost_lines_and_real_overage(
    sample_itinerary, total, limit,
):
    raw, messages = _rail_budget_plan(sample_itinerary, total, limit)
    original = deepcopy(raw["budget_estimate"])

    result, issues = finalize_output(raw, messages, render_answer=True)

    assert legacy_budget_values(result["budget_estimate"]) == legacy_budget_values(original)
    assert result["budget_estimate"]["total_cny"] == sum(
        line["amount_cny"] for line in result["budget_estimate"]["breakdown"]
    )
    notes = [note for note in result["unconfirmed"] if note.startswith("铁路预算待确认：")]
    assert len(notes) == 1
    assert "往返铁路 ¥68" in notes[0]
    assert "仍保留在参考合计中" in notes[0]
    assert not any("预算不计入未核验车票" in note for note in result["unconfirmed"])
    assert f"参考预算 ¥{float(total)}" in result["answer"]
    assert bool([issue for issue in issues if issue.startswith("budget_exceeded:")]) == (
        total > limit
    )
    assert result["transport"][0]["source"]["kind"] != "tool"
    assert result["transport"][0]["fare_cny"] is None


def test_unverified_mixed_rail_cost_is_not_subtracted_or_repriced(sample_itinerary):
    raw, messages = _rail_budget_plan(sample_itinerary)
    raw["budget_estimate"]["breakdown"][0]["item"] = "往返铁路及市内接驳"
    original = deepcopy(raw["budget_estimate"])

    result, _ = finalize_output(raw, messages)

    assert legacy_budget_values(result["budget_estimate"]) == legacy_budget_values(original)
    assert any(
        "往返铁路及市内接驳 ¥68" in note for note in result["unconfirmed"]
    )


def test_rail_budget_confirmation_is_idempotent_after_demotion(sample_itinerary):
    raw, messages = _rail_budget_plan(sample_itinerary)
    first, _ = finalize_output(raw, messages)

    second, _ = finalize_output(first, messages)

    assert second["budget_estimate"] == first["budget_estimate"]
    assert len([
        note for note in second["unconfirmed"] if note.startswith("铁路预算待确认：")
    ]) == 1


def test_single_trip_rail_budget_stays_pending_after_revalidation(sample_itinerary):
    raw, _ = _rail_budget_plan(sample_itinerary)
    raw["budget_estimate"]["breakdown"][0]["item"] = "高铁票"
    messages = [{"role": "user", "content": "1人从上海去苏州，单程，二等座。"}]
    first, _ = finalize_output(raw, messages)

    second, _ = finalize_output(first, messages)

    assert legacy_budget_values(second["budget_estimate"]) == legacy_budget_values(raw["budget_estimate"])
    for result in (first, second):
        pending = [
            note for note in result["unconfirmed"] if note.startswith("铁路预算待确认：")
        ]
        assert len(pending) == 1
        assert "高铁票 ¥68" in pending[0]


def test_legacy_rail_budget_exclusion_note_is_migrated_exactly(sample_itinerary):
    raw, messages = _rail_budget_plan(sample_itinerary)
    legacy = (
        "铁路车次、票价或时刻缺少日期、方向及席别的精确证据；"
        "预算不计入未核验车票。"
    )
    user_note = "我自己的记账预算不计入未核验车票，最终费用另核对。"
    raw["unconfirmed"].extend([legacy, user_note])

    result, _ = finalize_output(raw, messages)

    assert legacy_budget_values(result["budget_estimate"]) == legacy_budget_values(raw["budget_estimate"])
    assert legacy not in result["unconfirmed"]
    assert user_note in result["unconfirmed"]
    assert any(note.startswith("铁路预算待确认：") for note in result["unconfirmed"])


def test_non_rail_budget_is_preserved_without_rail_cost_warning(sample_itinerary):
    raw, messages = _rail_budget_plan(sample_itinerary)
    raw["budget_estimate"]["breakdown"][0]["item"] = "门票预估"
    original = deepcopy(raw["budget_estimate"])

    result, _ = finalize_output(raw, messages)

    assert legacy_budget_values(result["budget_estimate"]) == legacy_budget_values(original)
    assert not any(note.startswith("铁路预算待确认：") for note in result["unconfirmed"])


def test_invalid_costs_still_fail_budget_validation(sample_itinerary):
    raw, messages = _rail_budget_plan(sample_itinerary)
    raw["budget_estimate"]["breakdown"][0]["amount_cny"] = -1

    result, issues = finalize_output(raw, messages)

    assert result["budget_estimate"] is None
    assert "budget_invalid: negative or nonfinite amount" in issues


@pytest.mark.parametrize("mode", ["roundtrip", "via_roundtrip", "via_single"])
def test_verified_rail_recomputes_fares_and_removes_old_pending_note(sample_itinerary, mode):
    via = mode.startswith("via_")
    roundtrip = mode != "via_single"
    raw, messages = _rail_budget_plan(sample_itinerary)
    raw["unconfirmed"].append("铁路预算待确认：旧铁路费用说明。")
    raw["transport"] = []
    outbound = [
        ("outbound", "上海虹桥", "苏州北", "G1001", "08:10", "08:32", 44),
    ]
    return_station = "苏州北"
    if via:
        raw["request_summary"]["destination"] = "无锡"
        messages[0]["content"] = (
            "请按以下路线规划行程。\n出发地：上海\n1. 中转：苏州\n最终目的地：无锡\n"
            f"往返安排：{'安排往返' if roundtrip else '只安排单程'}\n"
            "出发日期：2026-10-28\n结束日期：2026-10-28\n"
            "共1人\n旅行偏好：乘高铁二等座"
        )
        outbound.append(("transfer", "苏州北", "无锡东", "G1003", "09:10", "09:32", 20))
        return_station = "无锡东"
    if roundtrip:
        outbound.append(("returning", return_station, "上海虹桥", "G1002", "18:10", "18:32", 45))
    else:
        raw["budget_estimate"]["breakdown"][0]["item"] = "单程铁路"
        messages.append({"role": "user", "content": "系统已执行必查资料；铁路候选按上午去程、较晚返程筛选。"})
    for call_id, origin, destination, code, departure, arrival, fare in outbound:
        raw["transport"].append({
            "mode": "高铁", "from_name": f"{origin}站", "to_name": f"{destination}站",
            "day_index": 0, "departure_window": f"{departure}-{arrival}", "duration_min": 22,
            "fare_cny": fare, "summary": f"{code}次，{departure}-{arrival}，二等座{fare}元。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": call_id},
        })
        messages.extend([
            {"role": "assistant", "tool_calls": [{
                "id": call_id,
                "function": {"name": "rail__get-tickets", "arguments": json.dumps({
                    "fromStation": origin, "toStation": destination, "date": "2026-10-28",
                }, ensure_ascii=False)},
            }]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": [{
                    "start_date": "2026-10-28", "start_train_code": code,
                    "start_time": departure, "arrive_time": arrival, "lishi": "00:22",
                    "from_station": origin, "to_station": destination,
                    "prices": [{"seat_name": "二等座", "price": fare, "num": "有"}],
                }],
            }, ensure_ascii=False)},
        ])

    result, _ = finalize_output(raw, messages)

    expected = {"roundtrip": 89, "via_roundtrip": 109, "via_single": 64}[mode]
    assert result["budget_estimate"]["breakdown"][0]["amount_cny"] == expected
    assert result["budget_estimate"]["total_cny"] == 490 + expected
    assert not any(note.startswith("铁路预算待确认：") for note in result["unconfirmed"])
    if via:
        without_transfer = [message for message in messages if message.get("tool_call_id") != "transfer"]
        partial, _ = finalize_output(deepcopy(raw), without_transfer)
        assert any(note.startswith("铁路预算待确认：") for note in partial["unconfirmed"])


def _mixed_roundtrip(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(
        origin="上海", destination="苏州", start_date="2026-10-28",
        end_date="2026-10-28", travelers=1,
    )
    raw["days"] = [{"date": "2026-10-28", "items": []}]
    source = {"kind": "tool", "tool": "rail__get-tickets"}
    outbound = {
        "mode": "train", "from_name": "上海松江", "to_name": "苏州南",
        "time_window": "06:38-07:54", "duration_min": 15, "fare_cny": 15,
        "instruction": "乘坐G3091次列车，二等座15元/人，约15分钟抵达苏州南站。",
        "source": source,
    }
    returning = {
        "mode": "train", "from_name": "苏州南", "to_name": "上海松江",
        "time_window": "18:19-18:33", "duration_min": 14, "fare_cny": 24,
        "instruction": "乘坐G8364次列车，二等座24元/人，约14分钟返回上海。",
        "source": source,
    }
    raw["transport"] = [{
        "mode": "rail", "from_name": "上海松江", "to_name": "苏州南",
        "duration_min": 15, "departure_window": "06:38-07:54",
        "summary": "上午06:38出发，二等座15元/人；返程18:19苏州南至上海松江，二等座24元/人。",
        "source": source,
        "route_steps": [outbound, returning],
    }]
    messages = [{
        "role": "user", "content": "1人2026年10月28日从上海去苏州当天往返，二等座。",
    }]
    for call_id, origin, destination, candidates in [
        ("outbound", "上海", "苏州", [{
            "start_train_code": "G3091", "from_station": "上海松江", "to_station": "苏州南",
            "start_time": "06:38", "arrive_time": "06:53", "lishi": "00:15",
            "prices": [{"seat_name": "二等座", "price": 15, "num": "有"}],
        }, {
            "start_train_code": "C3035", "from_station": "上海松江", "to_station": "苏州南",
            "start_time": "07:54", "arrive_time": "08:09", "lishi": "00:15",
            "prices": [{"seat_name": "二等座", "price": 21, "num": "有"}],
        }]),
        ("return", "苏州", "上海", [{
            "start_train_code": "G8364", "from_station": "苏州南", "to_station": "上海松江",
            "start_time": "18:19", "arrive_time": "18:33", "lishi": "00:14",
            "prices": [{"seat_name": "二等座", "price": 24, "num": "有"}],
        }]),
    ]:
        messages.extend([
            {"role": "assistant", "tool_calls": [{
                "id": call_id, "function": {
                    "name": "rail__get-tickets",
                    "arguments": json.dumps({
                        "date": "2026-10-28", "fromStation": origin, "toStation": destination,
                    }, ensure_ascii=False),
                },
            }]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets",
                "data": [{"start_date": "2026-10-28", **row} for row in candidates],
            }, ensure_ascii=False)},
        ])
    return raw, messages


def _with_verified_return(raw):
    itinerary = Itinerary.model_validate(raw)
    reverse_step = itinerary.transport[0].route_steps.pop()
    reverse_step.source.evidence_id = "return"
    itinerary.transport.append(itinerary.transport[0].model_copy(deep=True, update={
        "mode": "train", "from_name": reverse_step.from_name,
        "to_name": reverse_step.to_name, "duration_min": reverse_step.duration_min,
        "fare_cny": reverse_step.fare_cny, "departure_window": reverse_step.time_window,
        "day_index": 0, "summary": reverse_step.instruction,
        "route_steps": [reverse_step], "source": reverse_step.source.model_copy(deep=True),
    }))
    return itinerary


def test_mixed_summary_is_split_only_after_both_real_trains_are_bound(sample_itinerary):
    raw, messages = _mixed_roundtrip(sample_itinerary)
    itinerary = Itinerary.model_validate(raw)

    _prepare_rail_facts(itinerary, messages)

    outbound, returning = itinerary.transport
    assert outbound.source.evidence_id == "outbound"
    assert outbound.departure_window == "06:38-06:53"
    assert outbound.duration_min == 15
    assert outbound.fare_cny == 15
    assert "返程" not in outbound.summary
    assert "G3091" in outbound.summary
    assert len(outbound.route_steps) == 1
    assert outbound.route_steps[0].route_name == "G3091"
    assert outbound.route_steps[0].time_window == "06:38-06:53"
    assert returning.source.evidence_id == "return"
    assert returning.departure_window == "18:19-18:33"
    assert returning.fare_cny == 24
    assert "G8364" in returning.summary


def test_finalization_keeps_two_separately_verified_rail_directions(sample_itinerary):
    raw, messages = _mixed_roundtrip(sample_itinerary)

    result, issues = finalize_output(raw, messages)

    rails = result["transport"][:2]
    assert [leg["source"]["evidence_id"] for leg in rails] == ["outbound", "return"]
    assert [leg["fare_cny"] for leg in rails] == [15, 24]
    assert not any(issue.startswith("rail_fact_unverified:") for issue in issues)


@pytest.mark.parametrize("correct_primary_window", [False, True])
def test_bad_return_summary_does_not_hide_behind_valid_nested_steps(
    sample_itinerary, correct_primary_window,
):
    raw, messages = _mixed_roundtrip(sample_itinerary)
    raw["transport"][0]["summary"] = raw["transport"][0]["summary"].replace("24元", "99元")
    if correct_primary_window:
        raw["transport"][0]["departure_window"] = "06:38-06:53"
        raw["transport"][0]["route_steps"][0]["time_window"] = "06:38-06:53"

    result, issues = finalize_output(raw, messages)

    assert result["transport"][0]["source"]["kind"] != "tool"
    assert result["transport"][1]["source"]["evidence_id"] == "return"
    assert result["transport"][1]["fare_cny"] == 24
    assert "rail_fact_unverified: transport[0]" in issues


@pytest.mark.parametrize("claim", [
    "price", "code", "seat", "time", "station", "date", "extra_clause",
])
def test_wrong_return_claim_is_not_discarded_to_validate_outbound(sample_itinerary, claim):
    raw, messages = _mixed_roundtrip(sample_itinerary)
    itinerary = _with_verified_return(raw)
    original = itinerary.transport[0].summary
    suffix = {
        "price": "18:19苏州南至上海松江，二等座99元/人。",
        "code": "G9999次18:19苏州南至上海松江，二等座24元/人。",
        "seat": "18:19苏州南至上海松江，一等座24元/人。",
        "time": "18:20苏州南至上海松江，二等座24元/人。",
        "station": "18:19苏州站至上海虹桥，二等座24元/人。",
        "date": "2026-10-29 18:19苏州南至上海松江，二等座24元/人。",
        "extra_clause": "18:19苏州南至上海松江，二等座24元/人；另有G9999可选。",
    }[claim]
    itinerary.transport[0].summary = original.split("返程", 1)[0] + "返程" + suffix
    before = itinerary.model_dump(mode="json")

    _normalize_verified_roundtrip_summaries(itinerary, messages)

    assert itinerary.model_dump(mode="json") == before


@pytest.mark.parametrize("failure", [
    "no_return", "unverified_return", "wrong_source", "wrong_date",
    "duplicate_result", "wrong_direction", "unknown_outbound_code",
])
def test_mixed_summary_requires_independent_return_evidence(sample_itinerary, failure):
    raw, messages = _mixed_roundtrip(sample_itinerary)
    itinerary = _with_verified_return(raw)
    if failure == "no_return":
        itinerary.transport.pop()
    elif failure == "unverified_return":
        itinerary.transport[1].source.kind = "knowledge"
    elif failure == "wrong_source":
        itinerary.transport[1].source.evidence_id = "outbound"
    elif failure == "unknown_outbound_code":
        itinerary.transport[0].route_steps[0].instruction = "G9999次列车，二等座15元/人。"
    elif failure == "duplicate_result":
        messages.append(deepcopy(messages[-1]))
    else:
        result = json.loads(messages[-1]["content"])
        if failure == "wrong_date":
            result["data"][0]["start_date"] = "2026-10-29"
        else:
            result["data"][0].update(from_station="上海松江", to_station="苏州南")
        messages[-1]["content"] = json.dumps(result, ensure_ascii=False)
    before = itinerary.model_dump(mode="json")

    _normalize_verified_roundtrip_summaries(itinerary, messages)

    assert itinerary.model_dump(mode="json") == before


@pytest.mark.parametrize("origin,destination,from_station,to_station,fare", [
    ("深圳北", "香港", "深圳北", "香港西九龙", 75),
    ("成都", "重庆", "成都东", "重庆北", 96.5),
    ("北京", "天津", "北京南", "天津", 54.5),
])
@pytest.mark.parametrize("travelers,roundtrip,split", [(1, False, False), (3, False, False), (1, True, False), (2, True, True)])
@pytest.mark.parametrize("source_kind", ["tool", "inference"])
def test_verified_rail_reprices_single_return_and_split_budgets_for_any_route(
    sample_itinerary, origin, destination, from_station, to_station, fare,
    travelers, roundtrip, split, source_kind,
):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(origin=origin, destination=destination, start_date="2026-11-06", end_date="2026-11-06", travelers=travelers)
    raw["days"] = [{"date": "2026-11-06", "items": []}]
    raw["transport"] = []
    messages = [{"role": "user", "content": f"{travelers}人从{origin}去{destination}，{'当天往返' if roundtrip else '单程'}，二等座。"}]
    directions = [(from_station, to_station, "G1001", "08:00", "08:30")]
    if roundtrip:
        directions.append((to_station, from_station, "G1002", "18:00", "18:30"))
    for index, (start, end, code, departure, arrival) in enumerate(directions):
        call_id = f"verified-{index}"
        raw["transport"].append({
            "mode": "高铁", "from_name": start, "to_name": end,
            "day_index": 0, "departure_window": f"{departure}-{arrival}", "duration_min": 30,
            "fare_cny": 1000, "summary": f"{code}次，{departure}-{arrival}，二等座1000元/人。",
            "source": {"kind": source_kind, "tool": "rail__get-tickets" if source_kind == "tool" else None, "evidence_id": call_id if source_kind == "tool" else None},
        })
        messages.extend([
            {"role": "assistant", "tool_calls": [{"id": call_id, "function": {
                "name": "rail__get-tickets",
                "arguments": json.dumps({"date": "2026-11-06", "fromStation": start, "toStation": end}, ensure_ascii=False),
            }}]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": [{
                    "start_date": "2026-11-06", "start_train_code": code,
                    "start_time": departure, "arrive_time": arrival, "lishi": "00:30",
                    "from_station": start, "to_station": end,
                    "prices": [{"seat_name": "二等座", "price": fare, "num": "有"}],
                }],
            }, ensure_ascii=False)},
        ])
    lines = [{"item": "高铁票", "amount_cny": 1000}]
    if split:
        lines = [{"item": "去程高铁", "amount_cny": 500}, {"item": "返程高铁", "amount_cny": 500}]
    raw["budget_estimate"] = {"total_cny": 1100, "breakdown": [*lines, {"item": "餐饮", "amount_cny": 100}]}

    result, _ = finalize_output(raw, messages)
    expected = round(fare * travelers * len(directions), 2)
    assert sum(line["amount_cny"] for line in result["budget_estimate"]["breakdown"][:-1]) == expected
    assert result["budget_estimate"]["total_cny"] == expected + 100
    assert not any(note.startswith("铁路预算待确认：") for note in result["unconfirmed"])
    repeated, _ = finalize_output(result, messages)
    assert repeated["budget_estimate"] == result["budget_estimate"]
