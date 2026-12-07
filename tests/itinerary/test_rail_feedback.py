"""Related domain regressions with shared imports and explicit fixtures."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.evidence import (
    _bind_rail_candidate,
    _rail_fact_evidence_id,
    _user_locks_rail_selection,
)
from agent.itinerary.pipeline import _ensure_roundtrip_return, finalize_output
from agent.itinerary.repairs import AnswerCandidates, RepairState
from agent.itinerary.schedule import _rail_fact_result_is_unique
from agent.runtime.orchestrator import (
    RAIL_REPAIR_GUIDANCE,
    _append_repair_prompt,
    _city_scope_copy,
    _include_synthesized_return_repair_base,
    _rail_claim_has_train_code,
    _rail_evidence_repair_errors,
    _rail_train_code_candidate_feedback,
    _verified_rail_candidates_for_transport,
)
from agent.schemas import Itinerary, TransportItem
from tests.conftest import tool_call


def test_appended_rail_leg_does_not_borrow_original_identity_or_crash():
    candidates = AnswerCandidates()
    candidate_id = candidates.save("append", {"transport": [{}]})
    candidates.repair_errors[candidate_id] = [{"code": "rail_evidence_mismatch", "path": "/transport/1"}]
    payload = {"transport": [{}, {"source": {"kind": "tool", "tool": "rail__get-tickets"}, "route_steps": [{}]}]}
    before = deepcopy(payload)
    candidates._normalize_selected_rail_repairs(candidate_id, payload, {"/transport/1"})
    assert payload == before


def _station_mismatch(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(
        origin="上海", destination="杭州", start_date="2026-10-26", end_date="2026-10-27",
        travelers=3,
    )
    raw["days"][0]["date"] = "2026-10-26"
    raw["days"].append({**deepcopy(raw["days"][0]), "date": "2026-10-27"})
    raw["transport"] = [{
        "mode": "高铁", "from_name": "上海虹桥站", "to_name": "杭州东站", "day_index": 0,
        "summary": "G2189次07:48出发，二等座52元/人×3=156元。",
        "departure_window": "07:48-08:30", "duration_min": 39,
        "from_place_id": "old-station", "to_place_id": "old-arrival",
        "route_geometry": "121.0,31.0;120.0,30.0",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
        "route_steps": [],
        "alternatives": [{
            "mode": "高铁", "from_name": "上海虹桥站", "to_name": "杭州东站",
            "instruction": "旧备选车次仍需核实。", "source": {"kind": "inference"},
        }],
    }]
    row = {
        "start_date": "2026-10-26", "arrive_date": "2026-10-26",
        "start_train_code": "G2189", "from_station": "金山北", "to_station": "杭州东",
        "start_time": "07:48", "arrive_time": "08:27", "lishi": "00:39",
        "prices": [{"seat_name": "二等座", "price": 52, "num": "有"}],
    }
    messages = [
        {"role": "user", "content": "出发地：上海\n目的地：杭州\n行期：2026-10-26至2026-10-27\n本次补充：3人二等座往返。"},
        tool_call("rail-candidate", "rail__get-tickets", {
            "fromStation": "上海", "toStation": "杭州", "date": "2026-10-26",
        }),
        {"role": "tool", "tool_call_id": "rail-candidate", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [row],
        }, ensure_ascii=False)},
    ]
    return raw, messages


def test_named_candidate_contains_one_atomic_transport_replacement(sample_itinerary):
    raw, messages = _station_mismatch(sample_itinerary)
    before = deepcopy(raw)

    options = _rail_train_code_candidate_feedback("/transport/0", raw, messages)

    assert len(options) == 1
    candidate = options[0]
    assert candidate["evidence_id"] == "rail-candidate"
    assert candidate["duration_min"] == 39
    assert candidate["departure_time"] == "07:48"
    assert candidate["arrival_time"] == "08:27"
    change = candidate["suggested_change"]
    assert change["path"] == "/transport/0"
    value = change["value"]
    assert (value["from_name"], value["to_name"]) == ("金山北站", "杭州东站")
    assert value["departure_window"] == "07:48-08:27"
    assert value["duration_min"] == 39
    assert value["fare_cny"] == 52
    assert value["from_place_id"] is None and value["to_place_id"] is None
    assert value["route_geometry"] is None
    assert value["alternatives"] == []
    assert value["source"]["evidence_id"] == "rail-candidate"
    assert len(value["route_steps"]) == 1
    step = value["route_steps"][0]
    assert step["from_name"] == value["from_name"]
    assert step["to_name"] == value["to_name"]
    assert step["time_window"] == value["departure_window"]
    assert step["duration_min"] == value["duration_min"]
    assert step["fare_cny"] == value["fare_cny"]
    assert step["route_name"] == "G2189"
    assert step["source"]["evidence_id"] == candidate["evidence_id"]
    assert raw == before


def test_feedback_keeps_evidence_checks_without_a_station_lock(sample_itinerary):
    raw, messages = _station_mismatch(sample_itinerary)
    # B 口径：该夹具的请求没有点名车站，因此不再视为锁站。
    assert not _user_locks_rail_selection(messages, "上海", "杭州")
    fact = TransportItem.model_validate(raw["transport"][0])
    before = fact.model_dump(mode="json")

    changes = _rail_train_code_candidate_feedback("/transport/0", raw, messages)

    # B 口径：没有站锁时，候选会把实际车站作为反馈给出，并可完成绑定。
    assert changes and changes[0]["suggested_change"]["value"]["from_name"] == "金山北站"
    assert _bind_rail_candidate(fact, messages, "2026-10-26", "二等座", "上海", "杭州")
    assert fact.from_name == "金山北站"
    assert before["to_name"] == "杭州东站"


def test_complete_feedback_value_passes_existing_evidence_checks_after_revision(sample_itinerary):
    raw, messages = _station_mismatch(sample_itinerary)
    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: transport[0]"], itinerary=raw, messages=messages,
    )
    change = errors[0]["available_candidates"][0]["suggested_change"]
    candidates = AnswerCandidates()
    candidate_id = candidates.save("candidate-feedback", raw)
    candidates.restrict_repair(candidate_id, errors)

    repaired = candidates.resolve({
        "candidate_id": candidate_id, "changes": [change],
    })
    fact = TransportItem.model_validate(repaired["transport"][0])

    assert _rail_fact_evidence_id(
        fact, messages, "rail-candidate", "2026-10-26", "上海", "杭州",
    ) == "rail-candidate"
    assert _rail_fact_result_is_unique(fact, messages, "rail-candidate", "2026-10-26")
    assert candidates.payloads[candidate_id] == raw
    # B 口径：压缩请求不再等于"锁站"；用户没有点名车站时，车站以查询结果为准。
    assert not _user_locks_rail_selection(messages, "上海", "杭州")


def test_pending_rail_coverage_generates_feedback_for_its_unique_transport_leg(sample_itinerary):
    raw, messages = _station_mismatch(sample_itinerary)
    raw["transport"][0].update(
        mode="rail", from_name="杭州东站", to_name="上海虹桥站", day_index=1,
        status="verified", summary="真实车次、方向、时刻和票价未能绑定到同一条铁路结果，待核验。",
        departure_window=None, duration_min=None, fare_cny=None,
        source={"kind": "knowledge", "note": "未找到可核验的来源"},
    )
    raw["transport_coverage"] = [{
        "id": "return", "day_index": 1, "date": "2026-10-27", "from_name": "杭州东站",
        "to_name": "上海虹桥站", "mode": "rail", "kind": "intercity", "status": "pending",
        "evidence_id": None,
    }]
    result = json.loads(messages[2]["content"])
    result["data"][0].update(
        start_date="2026-10-27", arrive_date="2026-10-27", start_train_code="G7550",
            from_station="杭州东", to_station="上海虹桥", start_time="18:52", arrive_time="19:24",
        lishi="00:32", prices=[{"seat_name": "二等座", "price": 61, "num": "有"}],
    )
    messages[1] = tool_call("rail-return", "rail__get-tickets", {
        "fromStation": "杭州", "toStation": "上海", "date": "2026-10-27",
    })
    messages[2] = {"role": "tool", "tool_call_id": "rail-return",
                   "content": json.dumps(result, ensure_ascii=False)}

    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: transport_coverage[0]"], itinerary=raw, messages=messages,
    )

    assert len(errors) == 1
    assert errors[0]["path"] == "/transport/0"
    assert errors[0].get("available_candidates"), errors[0]
    candidate = errors[0]["available_candidates"][0]
    assert candidate["evidence_id"] == "rail-return"
    assert candidate["suggested_change"]["value"]["source"]["evidence_id"] == "rail-return"


def test_return_candidate_replaces_both_actual_stations_and_full_time_window(sample_itinerary):
    raw, messages = _station_mismatch(sample_itinerary)
    raw["transport"][0].update(
        from_name="杭州东站", to_name="上海虹桥站", day_index=1,
        summary="G7550次18:52出发，二等座61元/人×3=183元。",
        departure_window="18:52-19:30", duration_min=32,
    )
    messages[1] = tool_call("rail-return", "rail__get-tickets", {
        "fromStation": "杭州", "toStation": "上海", "date": "2026-10-27",
    })
    messages[2] = {
        "role": "tool", "tool_call_id": "rail-return",
        "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [{
                "start_date": "2026-10-27", "arrive_date": "2026-10-27",
                "start_train_code": "G7550", "from_station": "杭州东", "to_station": "金山北",
                "start_time": "18:52", "arrive_time": "19:24", "lishi": "00:32",
                "prices": [{"seat_name": "二等座", "price": 61, "num": "有"}],
            }],
        }, ensure_ascii=False),
    }

    options = _rail_train_code_candidate_feedback("/transport/0", raw, messages)

    assert len(options) == 1
    replacement = options[0]["suggested_change"]["value"]
    assert (replacement["from_name"], replacement["to_name"]) == ("杭州东站", "金山北站")
    assert replacement["departure_window"] == "18:52-19:24"
    assert replacement["duration_min"] == 32
    assert replacement["fare_cny"] == 61
    assert replacement["source"]["evidence_id"] == "rail-return"


def test_city_scope_fallback_preserves_return_direction_for_named_station(sample_itinerary):
    raw, _ = _station_mismatch(sample_itinerary)
    raw["transport"][0].update(from_name="杭州东站", to_name="上海虹桥站", day_index=1)
    before = deepcopy(raw)

    scoped = _city_scope_copy("/transport/0", raw)

    assert (scoped["transport"][0]["from_name"], scoped["transport"][0]["to_name"]) == ("杭州", "上海")
    assert raw == before


def test_city_query_exposes_actual_station_candidate_without_binding_it(sample_itinerary):
    raw, messages = _station_mismatch(sample_itinerary)
    before = deepcopy(raw)
    scoped = _city_scope_copy("/transport/0", raw)

    options, _ = _verified_rail_candidates_for_transport("/transport/0", scoped, messages, city_scope=True)

    assert [(row["from_station"], row["to_station"]) for row in options] == [("金山北", "杭州东")]
    assert raw == before
    messages[0]["content"] += "必须从上海虹桥站出发。"
    assert _verified_rail_candidates_for_transport("/transport/0", scoped, messages, city_scope=True)[0] == []


def test_city_scope_feedback_uses_actual_station_for_unselected_rail(sample_itinerary):
    raw, messages = _station_mismatch(sample_itinerary)
    raw["transport"][0].update(summary="二等座车次待核验。", route_steps=[], alternatives=[])
    before = deepcopy(raw)

    options = _rail_train_code_candidate_feedback("/transport/0", raw, messages)

    assert len(options) == 1
    assert options[0]["suggested_change"]["value"]["from_name"] == "金山北站"
    assert raw == before


def test_city_query_rejects_candidate_for_a_different_known_city(sample_itinerary):
    raw, messages = _station_mismatch(sample_itinerary)
    scoped = _city_scope_copy("/transport/0", raw)
    envelope = json.loads(messages[-1]["content"])
    envelope["data"][0]["from_station"] = "北京南"
    messages[-1]["content"] = json.dumps(envelope, ensure_ascii=False)

    assert _verified_rail_candidates_for_transport("/transport/0", scoped, messages, city_scope=True)[0] == []


@pytest.mark.parametrize("failure", ["duplicate_candidate", "explicit_station_query"])
def test_city_scope_does_not_resolve_ambiguous_or_station_locked_evidence(sample_itinerary, failure):
    raw, messages = _station_mismatch(sample_itinerary)
    scoped = _city_scope_copy("/transport/0", raw)
    if failure == "duplicate_candidate":
        envelope = json.loads(messages[-1]["content"])
        envelope["data"].append(deepcopy(envelope["data"][0]))
        messages[-1]["content"] = json.dumps(envelope, ensure_ascii=False)
    else:
        arguments = json.loads(messages[1]["tool_calls"][0]["function"]["arguments"])
        arguments["fromStation"] = "上海虹桥站"
        messages[1]["tool_calls"][0]["function"]["arguments"] = json.dumps(arguments, ensure_ascii=False)

    assert _verified_rail_candidates_for_transport("/transport/0", scoped, messages, city_scope=True)[0] == []


def test_multiple_proven_queries_remain_separate_complete_suggestions(sample_itinerary):
    raw, messages = _station_mismatch(sample_itinerary)
    second_call = deepcopy(messages[1])
    second_call["tool_calls"][0]["id"] = "rail-candidate-second"
    second_result = deepcopy(messages[2])
    second_result["tool_call_id"] = "rail-candidate-second"
    messages.extend([second_call, second_result])
    before = deepcopy(raw)

    options = _rail_train_code_candidate_feedback("/transport/0", raw, messages)

    assert {option["evidence_id"] for option in options} == {
        "rail-candidate", "rail-candidate-second",
    }
    assert all(
        option["suggested_change"]["value"]["source"]["evidence_id"] == option["evidence_id"]
        for option in options
    )
    assert raw == before


def test_repair_error_prescribes_candidate_station_and_complete_value(sample_itinerary):
    raw, messages = _station_mismatch(sample_itinerary)

    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: transport[0]"], itinerary=raw, messages=messages,
    )

    error = errors[0]
    assert error["available_candidates"][0]["suggested_change"]["path"] == "/transport/0"
    assert "from_name/to_name" in error["message"]
    assert "suggested_change.value" in error["message"]
    assert "完整采用其 value" in RAIL_REPAIR_GUIDANCE
    assert "原始需求锁定的车站不符" in RAIL_REPAIR_GUIDANCE


@pytest.mark.parametrize("failure", [
    "failed", "wrong_tool", "wrong_date", "arrival_date", "wrong_query_date",
    "reverse_query", "reverse_row", "duration", "bool_fare", "negative_fare", "wrong_seat",
    "sold_out", "waitlist", "duplicate_seat", "duplicate_call", "duplicate_result",
    "duplicate_candidate", "wrong_code", "wrong_evidence", "explicit_query_station",
])
def test_named_feedback_rejects_incomplete_or_ambiguous_evidence(sample_itinerary, failure):
    raw, messages = _station_mismatch(sample_itinerary)
    envelope = json.loads(messages[-1]["content"])
    row = envelope["data"][0]
    if failure == "failed":
        envelope["ok"] = False
    elif failure == "wrong_tool":
        envelope["tool"] = "other__get-tickets"
    elif failure == "wrong_date":
        row["start_date"] = "2026-10-27"
    elif failure == "arrival_date":
        row["arrive_date"] = "2026-10-27"
    elif failure in {"wrong_query_date", "reverse_query", "explicit_query_station"}:
        args = json.loads(messages[1]["tool_calls"][0]["function"]["arguments"])
        if failure == "wrong_query_date":
            args["date"] = "2026-10-27"
        elif failure == "reverse_query":
            args.update(fromStation="杭州", toStation="上海")
        else:
            args["fromStation"] = "上海虹桥站"
        messages[1]["tool_calls"][0]["function"]["arguments"] = json.dumps(args)
    elif failure == "reverse_row":
        row.update(from_station="杭州东", to_station="金山北")
    elif failure == "duration":
        row["lishi"] = "00:42"
    elif failure == "bool_fare":
        row["prices"][0]["price"] = True
    elif failure == "negative_fare":
        row["prices"][0]["price"] = -52
    elif failure == "wrong_seat":
        row["prices"][0]["seat_name"] = "一等座"
    elif failure in {"sold_out", "waitlist"}:
        row["prices"][0]["num"] = "无" if failure == "sold_out" else "候补"
    elif failure == "duplicate_seat":
        row["prices"].append(deepcopy(row["prices"][0]))
    elif failure == "duplicate_candidate":
        envelope["data"].append(deepcopy(row))
    elif failure == "wrong_code":
        row["start_train_code"] = "G9999"
    elif failure == "wrong_evidence":
        raw["transport"][0]["source"]["evidence_id"] = "different-query"
    messages[-1]["content"] = json.dumps(envelope, ensure_ascii=False)
    if failure == "duplicate_call":
        messages.append(deepcopy(messages[1]))
    elif failure == "duplicate_result":
        messages.append(deepcopy(messages[-1]))

    assert _rail_train_code_candidate_feedback("/transport/0", raw, messages) == []


def _station_mismatch_with_nested_train(sample_itinerary):
    raw, messages = _station_mismatch(sample_itinerary)
    leg = raw["transport"][0]
    leg["summary"] = "07:48出发，二等座52元/人×3=156元（未定车次）。备选G9998。"
    leg["route_steps"] = [{
        "mode": "高铁", "from_name": leg["from_name"], "to_name": leg["to_name"],
        "route_name": None, "time_window": "07:48-08:30", "duration_min": 39,
        "fare_cny": 52, "instruction": "乘坐G2189次二等座，07:48发车。备选G1333。",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": None},
    }, {
        "mode": "walk", "from_name": leg["to_name"], "to_name": "西湖",
        "instruction": "接驳方案里的G9999不是主铁路车次。",
        "source": {"kind": "inference"},
    }]
    return raw, messages


@pytest.mark.parametrize("evidence_id", [None, "rail-candidate"])
def test_named_feedback_reads_primary_nested_instruction_when_summary_has_no_train(
    sample_itinerary, evidence_id,
):
    raw, messages = _station_mismatch_with_nested_train(sample_itinerary)
    raw["transport"][0]["route_steps"][0]["source"]["evidence_id"] = evidence_id

    options = _rail_train_code_candidate_feedback("/transport/0", raw, messages)

    assert len(options) == 1
    assert options[0]["train_code"] == "G2189"
    assert options[0]["evidence_id"] == "rail-candidate"
    value = options[0]["suggested_change"]["value"]
    assert (value["from_name"], value["to_name"]) == ("金山北站", "杭州东站")
    assert value["departure_window"] == "07:48-08:27"
    assert value["duration_min"] == 39
    assert value["route_steps"][0]["route_name"] == "G2189"
    assert value["alternatives"] == []


@pytest.mark.parametrize("conflict", [
    "parent_code", "nested_code", "seat", "parent_evidence", "step_evidence",
    "different_steps", "different_step_evidence", "wrong_tool", "only_connection",
    "wrong_endpoints", "only_alternative",
])
def test_nested_feedback_does_not_override_conflicting_or_unrelated_selection(
    sample_itinerary, conflict,
):
    raw, messages = _station_mismatch_with_nested_train(sample_itinerary)
    leg = raw["transport"][0]
    primary = leg["route_steps"][0]
    if conflict == "parent_code":
        leg["summary"] = "G1333次，二等座52元/人。"
    elif conflict == "nested_code":
        primary["route_name"] = "G9999"
    elif conflict == "seat":
        primary["instruction"] = "乘坐G2189次一等座。"
    elif conflict == "parent_evidence":
        leg["source"]["evidence_id"] = "other-query"
        primary["source"]["evidence_id"] = "rail-candidate"
    elif conflict == "step_evidence":
        primary["source"]["evidence_id"] = "other-query"
    elif conflict == "different_steps":
        second = deepcopy(primary)
        second["instruction"] = "乘坐G7550次二等座。"
        leg["route_steps"].append(second)
    elif conflict == "different_step_evidence":
        primary["source"]["evidence_id"] = "rail-candidate"
        second = deepcopy(primary)
        second["source"]["evidence_id"] = "other-query"
        leg["route_steps"].append(second)
    elif conflict == "wrong_tool":
        primary["source"]["tool"] = "other__get-tickets"
    elif conflict == "only_connection":
        primary["mode"] = "walk"
    elif conflict == "wrong_endpoints":
        primary["from_name"] = "苏州北站"
    elif conflict == "only_alternative":
        leg["alternatives"] = [primary]
        leg["route_steps"] = []

    assert _rail_train_code_candidate_feedback("/transport/0", raw, messages) == []


def _itinerary(**transport_overrides):
    leg = {"mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站", "summary": ""}
    leg.update(transport_overrides)
    return {"transport": [leg], "days": [{"date": "2026-10-31", "items": []}]}


def test_claim_with_train_code_is_recognised():
    assert _rail_claim_has_train_code(
        _itinerary(summary="G3091次，06:38-06:53，二等座15元/人。"), "transport/0"
    )


def test_claim_without_train_code_is_flagged():
    # 真实失败样本：只有席别与价格，绑不上任何候选。
    assert not _rail_claim_has_train_code(
        _itinerary(summary="二等座约61元/人，2026-10-31上午出发。"), "transport/0"
    )


def test_train_code_in_tips_is_enough():
    assert _rail_claim_has_train_code(
        _itinerary(summary="上午高铁", tips="乘坐G7581次前往杭州东。"), "transport/0"
    )


def test_unknown_path_is_treated_as_missing():
    assert not _rail_claim_has_train_code(_itinerary(summary="G1次"), "transport/9")


TRAVEL_DATE = "2026-10-28"
OUTBOUND_ID = "research_outbound"
RETURN_ID = "research_return"
PENDING_RETURN_NOTE = "返程车次尚未绑定到同站点、日期与席别的查询结果"


def _rail_row(
    train_code: str,
    from_station: str,
    to_station: str,
    *,
    travel_date: str = TRAVEL_DATE,
    availability: object = "有",
) -> dict:
    return {
        "start_date": travel_date,
        "arrive_date": travel_date,
        "from_station": from_station,
        "to_station": to_station,
        "start_train_code": train_code,
        "start_time": "18:19",
        "arrive_time": "18:33",
        "lishi": "00:14",
        "prices": [
            {"seat_name": "二等座", "price": 24, "num": availability}
        ],
    }


def _rail_exchange(
    call_id: str,
    from_station: str,
    to_station: str,
    rows: list[dict],
    *,
    query_date: str = TRAVEL_DATE,
    result_id: str | None = None,
) -> list[dict]:
    return [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call_id,
                    "function": {
                        "name": "rail__get-tickets",
                        "arguments": {
                            "date": query_date,
                            "fromStation": from_station,
                            "toStation": to_station,
                        },
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": result_id or call_id,
            "content": json.dumps(
                {"ok": True, "tool": "rail__get-tickets", "data": rows},
                ensure_ascii=False,
            ),
        },
    ]


def _base_itinerary() -> Itinerary:
    return Itinerary.model_validate(
        {
            "answer": "苏州当日往返行程",
            "request_summary": {
                "origin": "上海",
                "destination": "苏州",
                "start_date": TRAVEL_DATE,
                "end_date": TRAVEL_DATE,
            },
            "days": [{"date": TRAVEL_DATE, "items": []}],
            "transport": [
                {
                    "mode": "rail",
                    "from_name": "上海松江",
                    "to_name": "苏州南",
                    "day_index": 0,
                    "summary": "去程车次待核验",
                    "source": {
                        "kind": "tool",
                        "tool": "rail__get-tickets",
                        "evidence_id": None,
                    },
                }
            ],
        }
    )


def _round_trip_messages(
    *,
    return_rows: list[dict] | None = None,
    outbound_rows: list[dict] | None = None,
) -> list[dict]:
    messages = [
        {"role": "user", "content": f"{TRAVEL_DATE} 上海到苏州当天往返，二等座。"}
    ]
    messages.extend(
        _rail_exchange(
            OUTBOUND_ID,
            "上海",
            "苏州",
            outbound_rows
            if outbound_rows is not None
            else [
                _rail_row("G3001", "上海松江", "苏州南"),
                _rail_row("G3003", "上海松江", "苏州南"),
            ],
        )
    )
    messages.extend(
        _rail_exchange(
            RETURN_ID,
            "苏州",
            "上海",
            return_rows
            if return_rows is not None
            else [
                _rail_row("G8364", "苏州南", "上海松江"),
                _rail_row("G8366", "苏州南", "上海松江"),
            ],
        )
    )
    return messages


def _errors(itinerary: Itinerary, messages: list[dict]) -> list[dict]:
    return _rail_evidence_repair_errors(
        ["rail_fact_unverified: transport[0]"],
        itinerary=itinerary.model_dump(mode="json"),
        messages=messages,
    )


def test_feedback_includes_complete_outbound_and_synthesized_return_candidates():
    itinerary = _base_itinerary()
    messages = _round_trip_messages()
    _ensure_roundtrip_return(itinerary, messages, "二等座")

    assert itinerary.transport[1].source.kind == "knowledge"
    assert itinerary.transport[1].source.note == PENDING_RETURN_NOTE
    assert itinerary.transport[1].source.evidence_id is None

    errors = _errors(itinerary, messages)
    by_path = {error["path"]: error for error in errors}

    assert set(by_path) == {"/transport/0", "/transport/1"}
    for path, evidence_id, stations in (
        ("/transport/0", OUTBOUND_ID, ("上海松江", "苏州南")),
        ("/transport/1", RETURN_ID, ("苏州南", "上海松江")),
    ):
        candidates = by_path[path]["available_candidates"]
        assert len(candidates) == 2
        assert all(
            {
                "date", "from_station", "to_station", "train_code", "seat",
                "fare_cny_per_person", "departure_time", "arrival_time", "duration_min", "evidence_id",
            } <= candidate.keys()
            for candidate in candidates
        )
        assert all(candidate["evidence_id"] == evidence_id for candidate in candidates)
        assert all((candidate["from_station"], candidate["to_station"]) == stations for candidate in candidates)
        assert all(candidate["date"] == TRAVEL_DATE for candidate in candidates)
        assert all(candidate["seat"] == "二等座" for candidate in candidates)
        assert all(candidate["fare_cny_per_person"] == 24 for candidate in candidates)
        assert all(candidate["departure_time"] == "18:19" for candidate in candidates)
        assert all(candidate["arrival_time"] == "18:33" for candidate in candidates)
        assert all(candidate["duration_min"] == 14 for candidate in candidates)

    assert itinerary.transport[1].source.evidence_id is None


def test_selected_rail_candidate_repairs_one_minute_rounding_atomically():
    from copy import deepcopy

    itinerary = _base_itinerary()
    errors = _errors(itinerary, _round_trip_messages())
    option = errors[0]["available_candidates"][0]
    canonical = option["suggested_change"]["value"]
    selected = deepcopy(canonical)
    selected["duration_min"] -= 1
    selected["route_steps"][0]["duration_min"] -= 1
    selected["source"]["evidence_id"] = None
    candidates = AnswerCandidates()
    candidate_id = candidates.save("seed", itinerary.model_dump(mode="json"))
    candidates.restrict_repair(candidate_id, errors)

    resolved = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/transport/0", "value": selected}],
    })

    assert resolved["transport"][0] == canonical
    assert candidates.payloads[candidate_id]["transport"][0]["source"]["evidence_id"] is None


@pytest.mark.parametrize("conflict", ["fare", "station", "time", "evidence", "duration", "ambiguous", "connector", "demotion"])
def test_selected_rail_projection_rejects_conflicting_or_ambiguous_claims_atomically(conflict):
    from copy import deepcopy

    itinerary = _base_itinerary()
    errors = _errors(itinerary, _round_trip_messages())
    canonical = errors[0]["available_candidates"][0]["suggested_change"]["value"]
    selected = deepcopy(canonical)
    selected["duration_min"] -= 1
    selected["route_steps"][0]["duration_min"] -= 1
    if conflict == "fare":
        selected["route_steps"][0]["fare_cny"] += 1
    elif conflict == "station":
        selected["from_name"] = "上海虹桥站"
    elif conflict == "time":
        selected["departure_window"] = "18:20-18:33"
    elif conflict == "evidence":
        selected["source"]["evidence_id"] = "another-result"
    elif conflict == "duration":
        selected["duration_min"] -= 5
    elif conflict == "ambiguous":
        errors[0]["available_candidates"].append(deepcopy(errors[0]["available_candidates"][0]))
    elif conflict == "connector":
        selected["route_steps"].append(deepcopy(selected["route_steps"][0]))
    elif conflict == "demotion":
        selected["source"]["kind"] = "knowledge"
    candidates = AnswerCandidates()
    candidate_id = candidates.save("seed", itinerary.model_dump(mode="json"))
    candidates.restrict_repair(candidate_id, errors)

    before = deepcopy(candidates.payloads)
    with pytest.raises(ValueError, match="锁定活动、已核验班次"):
        candidates.resolve({
            "candidate_id": candidate_id,
            "changes": [{"path": "/transport/0", "value": selected}],
        })

    assert candidates.payloads == before


def test_normalized_feedback_recovers_candidates_from_v16_style_destination_summary():
    raw = _base_itinerary().model_dump(mode="json")
    raw["request_summary"]["destination"] = "苏州逛园林"
    messages = _round_trip_messages()

    finalized, issues = finalize_output(raw, messages)
    errors = _rail_evidence_repair_errors(
        issues, itinerary=finalized, messages=messages
    )
    by_path = {error["path"]: error for error in errors}

    assert finalized["request_summary"]["destination"] == "苏州"
    assert "/transport/0" in by_path
    assert "/transport/1" in by_path
    assert by_path["/transport/0"]["available_candidates"]
    assert by_path["/transport/1"]["available_candidates"]
    assert all(
        candidate["evidence_id"] == OUTBOUND_ID
        for candidate in by_path["/transport/0"]["available_candidates"]
    )
    assert all(
        candidate["evidence_id"] == RETURN_ID
        for candidate in by_path["/transport/1"]["available_candidates"]
    )
    assert all(
        leg["source"]["evidence_id"] is None
        for leg in finalized["transport"]
        if leg["mode"] == "rail"
    )


@pytest.mark.parametrize(
    "exchange_kwargs, source_evidence_id",
    [
        ({"query_date": "2026-10-29"}, None),
        ({"from_station": "苏州", "to_station": "上海"}, None),
        ({"result_id": "wrong_result_id"}, None),
        ({}, "stale_evidence_id"),
    ],
)
def test_candidate_is_not_offered_for_wrong_date_direction_or_evidence_id(
    exchange_kwargs: dict, source_evidence_id: str | None
):
    itinerary = _base_itinerary()
    leg = itinerary.transport[0]
    leg.source.evidence_id = source_evidence_id
    args = {
        "call_id": OUTBOUND_ID,
        "from_station": "上海",
        "to_station": "苏州",
        "rows": [_rail_row("G3001", "上海松江", "苏州南")],
    }
    args.update(exchange_kwargs)
    messages = _rail_exchange(**args)

    errors = _errors(itinerary, messages)

    assert errors[0]["path"] == "/transport/0"
    assert "available_candidates" not in errors[0]
    assert leg.source.evidence_id == source_evidence_id


@pytest.mark.parametrize("availability", [None, "未知", "待确认", "0", "售罄"])
def test_unknown_or_unavailable_seat_is_not_offered(availability: object):
    itinerary = _base_itinerary()
    messages = _rail_exchange(
        OUTBOUND_ID,
        "上海",
        "苏州",
        [_rail_row("G3001", "上海松江", "苏州南", availability=availability)],
    )

    error = _errors(itinerary, messages)[0]

    assert "available_candidates" not in error
    assert itinerary.transport[0].source.evidence_id is None


@pytest.mark.parametrize(
    ("availability", "travelers", "offered"),
    [("1", 3, False), (2, 3, False), ("3", 3, True), ("1", None, True), ("有", 3, True)],
)
def test_candidate_seat_count_covers_known_party_size(availability, travelers, offered):
    itinerary = _base_itinerary()
    itinerary.request_summary.travelers = travelers
    messages = _rail_exchange(
        OUTBOUND_ID, "上海", "苏州",
        [_rail_row("G3001", "上海松江", "苏州南", availability=availability)],
    )

    assert bool(_errors(itinerary, messages)[0].get("available_candidates")) is offered


def test_no_matching_candidates_keeps_synthesized_return_unconfirmed():
    itinerary = _base_itinerary()
    messages = _round_trip_messages(return_rows=[])
    _ensure_roundtrip_return(itinerary, messages, "二等座")

    errors = _errors(itinerary, messages)
    return_error = next(error for error in errors if error["path"] == "/transport/1")

    assert "available_candidates" not in return_error
    assert itinerary.transport[1].source.kind == "knowledge"
    assert itinerary.transport[1].source.evidence_id is None
    assert itinerary.transport[1].source.note == PENDING_RETURN_NOTE


def test_repair_base_only_appends_finalizer_synthesized_pending_return():
    itinerary = _base_itinerary()
    messages = _round_trip_messages()
    _ensure_roundtrip_return(itinerary, messages, "二等座")
    raw_candidate = _base_itinerary().model_dump(mode="json")
    raw_candidate["transport"].extend(
        [
            {
                "mode": "bus",
                "from_name": "苏州南站",
                "to_name": "拙政园",
                "summary": "接驳",
                "source": {"kind": "inference"},
            },
            {
                "mode": "bus",
                "from_name": "平江路",
                "to_name": "苏州南站",
                "summary": "接驳",
                "source": {"kind": "inference"},
            },
        ]
    )
    finalized = itinerary.model_dump(mode="json")
    finalized["transport"].extend(
        json.loads(json.dumps(raw_candidate["transport"][1:], ensure_ascii=False))
    )
    errors = _errors(itinerary, messages)

    repair_base, aligned_errors = _include_synthesized_return_repair_base(
        raw_candidate, finalized, errors
    )

    assert len(raw_candidate["transport"]) == 3
    assert len(repair_base["transport"]) == 4
    assert repair_base["transport"][0] == raw_candidate["transport"][0]
    assert repair_base["transport"][1:3] == raw_candidate["transport"][1:3]
    assert repair_base["transport"][3]["source"]["kind"] == "knowledge"
    assert repair_base["transport"][3]["source"]["evidence_id"] is None
    assert aligned_errors[-1]["path"] == "/transport/3"

    candidates = AnswerCandidates()
    candidate_id = candidates.save("saved", repair_base)
    candidates.restrict_repair(candidate_id, aligned_errors)
    task = candidates.repair_task(candidate_id)
    task.update(field_errors=aligned_errors, issues=[])
    assert "/transport/3" in task["allowed_paths"]
    assert task["fields"]["/transport/3"]["source"]["evidence_id"] is None
    assert task["field_errors"][-1]["available_candidates"][0]["evidence_id"] == RETURN_ID


def test_repair_base_preserves_existing_user_selected_return():
    raw_candidate = _base_itinerary().model_dump(mode="json")
    selected_return = {
        "mode": "rail",
        "from_name": "苏州南",
        "to_name": "上海松江",
        "day_index": 0,
        "summary": "用户已选择返程方案",
        "source": {
            "kind": "tool",
            "tool": "rail__get-tickets",
            "evidence_id": RETURN_ID,
        },
    }
    raw_candidate["transport"].append(selected_return)
    finalized = json.loads(json.dumps(raw_candidate, ensure_ascii=False))
    errors = [{"code": "rail_evidence_mismatch", "path": "/transport/1"}]

    repair_base, aligned_errors = _include_synthesized_return_repair_base(
        raw_candidate, finalized, errors
    )

    assert len(repair_base["transport"]) == 2
    assert repair_base["transport"][1] == selected_return
    assert aligned_errors == errors


@pytest.mark.parametrize("duplicate", ["call", "result"])
def test_candidate_requires_one_unique_call_and_result(duplicate: str):
    itinerary = _base_itinerary()
    messages = _rail_exchange(
        OUTBOUND_ID,
        "上海",
        "苏州",
        [_rail_row("G3001", "上海松江", "苏州南")],
    )
    duplicate_message = json.loads(json.dumps(messages[0 if duplicate == "call" else 1]))
    messages.append(duplicate_message)

    error = _errors(itinerary, messages)[0]

    assert "available_candidates" not in error


class _TraceStub:
    def event(self, *_args, **_kwargs):
        pass


def _repair_prompt_for(draft: dict, errors: list[dict]) -> tuple[dict, AnswerCandidates, str]:
    candidates = AnswerCandidates()
    candidate_id = candidates.save("repair-seed", draft)
    candidates.restrict_repair(candidate_id, errors)
    repair = RepairState()
    repair.rejected(
        {"candidate_id": candidate_id, "field_errors": errors, "issues": []}
    )
    messages: list[dict] = []
    _append_repair_prompt(messages, repair, candidates, _TraceStub())
    content = messages[-1]["content"]
    task = json.loads(content.split("\n", 1)[1])
    return task, candidates, candidate_id


def _transport_repair_draft(count: int = 1) -> dict:
    legs = []
    for _ in range(count):
        legs.append(
            {
                "mode": "rail",
                "from_name": "南京南",
                "to_name": "杭州东",
                "day_index": 0,
                "summary": "往返铁路候选待核验",
                "source": {
                    "kind": "tool",
                    "tool": "rail__get-tickets",
                    "evidence_id": None,
                },
                "route_steps": [
                    {
                        "mode": "rail",
                        "from_name": "南京南",
                        "to_name": "杭州东",
                        "source": {
                            "kind": "tool",
                            "tool": "rail__get-tickets",
                            "evidence_id": None,
                        },
                    },
                    {
                        "mode": "transit",
                        "from_name": "杭州东站",
                        "to_name": "西湖景区",
                        "source": {
                            "kind": "tool",
                            "tool": "data__amap_route",
                            "evidence_id": None,
                        },
                    },
                ],
            }
        )
    return {
        "request_summary": {"origin": "南京", "destination": "杭州"},
        "days": [{"date": TRAVEL_DATE, "items": []}],
        "transport": legs,
        "unconfirmed": [],
    }


def test_repair_prompt_groups_overlapping_transport_errors_in_one_target():
    draft = _transport_repair_draft()
    errors = [
        {
            "code": "rail_evidence_mismatch",
            "path": "/transport/0",
            "message": "铁路字段需按唯一候选修正。",
            "available_candidates": [
                {"evidence_id": OUTBOUND_ID, "train_code": "G3001"}
            ],
        },
        {
            "code": "route_evidence_unverified",
            "path": "/transport/0/route_steps/1/source/evidence_id",
            "message": "接驳路线证据需保留待核验状态。",
        },
    ]

    task, candidates, candidate_id = _repair_prompt_for(draft, errors)

    assert task["allowed_paths"] == ["/transport/0"]
    assert task["repair_targets"] == [
        {"path": "/transport/0", "field_error_indices": [0, 1]}
    ]
    assert task["field_errors"] == errors
    assert task["fields"]["/transport/0"] == draft["transport"][0]
    assert task["field_errors"][0]["available_candidates"][0]["evidence_id"] == OUTBOUND_ID
    assert candidates.payloads[candidate_id] == draft
    guidance = "".join(task["repair_guidance"])
    assert "每个 repair_targets.path 必须且只能有一条 changes 条目" in guidance
    assert "不得依赖代码合并或覆盖冲突值" in guidance


def test_repair_prompt_keeps_disjoint_transport_paths_separately_authorized():
    draft = _transport_repair_draft(count=2)
    errors = [
        {"code": "rail_outbound_unverified", "path": "/transport/0/source/evidence_id"},
        {"code": "rail_return_unverified", "path": "/transport/1/source/evidence_id"},
    ]

    task, _, _ = _repair_prompt_for(draft, errors)

    assert task["allowed_paths"] == [
        "/transport/0/source/evidence_id",
        "/transport/1/source/evidence_id",
    ]
    assert "repair_targets" not in task
    assert task["field_errors"] == errors


def test_resolver_rejects_duplicate_root_values_and_keeps_single_value_atomic():
    draft = _transport_repair_draft()
    candidates = AnswerCandidates()
    candidate_id = candidates.save("repair-seed", draft)
    candidates.restrict_repair(
        candidate_id, [{"code": "rail_evidence_mismatch", "path": "/transport/0"}]
    )
    repaired_leg = json.loads(json.dumps(draft["transport"][0], ensure_ascii=False))
    repaired_leg["route_steps"][1]["duration_min"] = 43

    with pytest.raises(ValueError, match="不得用不同值重复写入路径 /transport/0"):
        candidates.resolve(
            {
                "candidate_id": candidate_id,
                "changes": [
                    {"path": "/transport/0", "value": repaired_leg},
                    {
                        "path": "/transport/0",
                        "value": {**repaired_leg, "mode": "transit"},
                    },
                ],
            }
        )
    assert candidates.payloads[candidate_id] == draft

    resolved = candidates.resolve(
        {
            "candidate_id": candidate_id,
            "changes": [{"path": "/transport/0", "value": repaired_leg}],
        }
    )
    assert resolved["transport"][0] == repaired_leg
    assert resolved["transport"][0]["source"]["evidence_id"] is None
    assert candidates.payloads[candidate_id] == draft
