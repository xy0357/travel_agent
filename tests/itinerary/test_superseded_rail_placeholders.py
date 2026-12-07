"""A verified city-direction selection supersedes only an unsupported old draft."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.rail_preparation import _prepare_rail_facts
from agent.itinerary.schedule import required_transport
from agent.schemas import Itinerary
from tests.itinerary.test_route_schedule import _bind_test_rail_evidence


def _rail_case():
    raw = {
        "answer": "", "request_summary": {
            "origin": "重庆", "destination": "成都", "travelers": 3,
            "start_date": "2026-11-21", "end_date": "2026-11-22",
        },
        "days": [{"date": date, "items": []} for date in ("2026-11-21", "2026-11-22")],
        "transport": [
            {"mode": "rail", "from_name": "重庆西站", "to_name": "成都东站", "day_index": 0,
             "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"}},
            {"mode": "rail", "from_name": "成都东", "to_name": "沙坪坝", "status": "verified",
             "summary": "真实车次、方向、时刻和票价未能绑定到同一条铁路结果，待核验。",
             "source": {"kind": "knowledge", "note": "未找到可核验的来源；此项仅作规划建议，出行前请进一步确认。"}},
            {"mode": "rail", "from_name": "成都东站", "to_name": "重庆西站", "day_index": 1,
             "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"}},
        ],
    }
    messages = [{"role": "user", "content": "11月21日至22日重庆往返成都，3人，往返铁路二等座。"}]
    messages += _bind_test_rail_evidence(raw, 0, evidence_id="outbound", train_code="G8614",
                                         departure="10:40", arrival="11:46", duration=66, fare=158)
    messages += _bind_test_rail_evidence(raw, 2, evidence_id="return", train_code="G2451",
                                         departure="17:13", arrival="18:28", duration=75, fare=166)
    for message in messages:
        for call in message.get("tool_calls", []):
            args = json.loads(call["function"]["arguments"])
            args.update(fromStation="成都" if call["id"] == "return" else "重庆",
                        toStation="重庆" if call["id"] == "return" else "成都")
            call["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
        if message.get("tool_call_id") == "return":
            result = json.loads(message["content"])
            alternate = deepcopy(result["data"][0])
            alternate.update(to_station="沙坪坝", start_train_code="G8609")
            result["data"].append(alternate)
            message["content"] = json.dumps(result, ensure_ascii=False)
    return raw, messages


def test_verified_requested_return_removes_unsupported_station_variant_placeholder():
    raw, messages = _rail_case()
    itinerary = Itinerary.model_validate(raw)
    selected = itinerary.transport[2].model_dump(mode="json")

    _prepare_rail_facts(itinerary, messages)

    assert [(leg.from_name, leg.to_name) for leg in itinerary.transport] == [
        ("重庆西站", "成都东站"), ("成都东站", "重庆西站"),
    ]
    assert itinerary.transport[1].model_dump(mode="json") == selected
    assert [(row.day_index, row.from_name, row.to_name) for row in required_transport(itinerary)] == [
        (0, "重庆西站", "成都东站"), (1, "成都东站", "重庆西站"),
    ]
    before = itinerary.model_dump(mode="json")
    _prepare_rail_facts(itinerary, messages)
    assert itinerary.model_dump(mode="json") == before


@pytest.mark.parametrize("protected", [None, "fixed", "specific_tips", "no_train_item"])
def test_inferred_arrival_activity_is_redundant_only_with_matching_train(protected):
    raw, messages = _rail_case()
    train = {"title": "成都东站→重庆西站（G2451）", "time_slot": "17:13-18:28",
             "kind": "transport", "duration_min": 75, "tips": raw["transport"][2]["summary"],
             "source": raw["transport"][2]["source"]}
    arrival = {"title": "抵达重庆西站", "time_slot": "16:45-18:30", "kind": "activity",
               "duration_min": 105, "tips": "根据实际到达时间调整。", "source": {"kind": "inference"}}
    if protected == "fixed":
        arrival["fixed_time"] = True
    if protected == "specific_tips":
        arrival["tips"] = "在重庆西站接家人。"
    raw["days"][1]["items"] = [arrival] if protected == "no_train_item" else [train, arrival]
    itinerary = Itinerary.model_validate(raw)

    _prepare_rail_facts(itinerary, messages)

    items = itinerary.days[1].items
    assert any(item.title == arrival["title"] for item in items) is bool(protected)
    if protected != "no_train_item":
        assert items[0].time_slot == "17:13-18:28"
        assert items[0].source.evidence_id == "return"


@pytest.mark.parametrize("protected", [
    "explicit_station", "explicit_date", "other_day", "other_direction", "other_city",
    "named_train", "time_window", "duration", "fare", "tool_source", "evidence_id", "steps",
    "missing_selection_evidence", "wrong_selection_date", "duplicate_result", "duplicate_call",
    "unproven_station_alias", "station_query", "not_roundtrip", "multiple_selected_returns",
])
def test_real_requested_or_unreplaced_rail_legs_are_preserved(protected):
    raw, messages = _rail_case()
    placeholder = raw["transport"][1]
    if protected == "explicit_station":
        messages[0]["content"] += "返程必须到沙坪坝站。"
    elif protected == "explicit_date":
        placeholder["summary"] += "另安排2026-11-21。"
    elif protected == "other_day":
        placeholder["day_index"] = 0
    elif protected == "other_direction":
        placeholder["from_name"], placeholder["to_name"] = placeholder["to_name"], placeholder["from_name"]
    elif protected == "other_city":
        placeholder["to_name"] = "西安北"
    elif protected == "named_train":
        placeholder["summary"] = "G8609二等座，票价待核验。"
    elif protected == "time_window":
        placeholder["departure_window"] = "13:00-14:30"
    elif protected == "duration":
        placeholder["duration_min"] = 90
    elif protected == "fare":
        placeholder["fare_cny"] = 166
    elif protected == "tool_source":
        placeholder["source"].update(kind="tool", tool="rail__get-tickets")
    elif protected == "evidence_id":
        placeholder["source"]["evidence_id"] = "another-rail-query"
    elif protected == "steps":
        placeholder["route_steps"] = [{"mode": "rail", "from_name": "成都东", "to_name": "沙坪坝",
            "instruction": "另一个铁路段待确认", "source": {"kind": "knowledge"}}]
    elif protected == "missing_selection_evidence":
        messages = [message for message in messages if message.get("tool_call_id") != "return"]
    elif protected == "wrong_selection_date":
        raw["transport"][2]["day_index"] = 0
    elif protected == "duplicate_result":
        messages.append(deepcopy(messages[-1]))
    elif protected == "duplicate_call":
        messages.append(deepcopy(messages[-2]))
    elif protected == "unproven_station_alias":
        result = json.loads(messages[-1]["content"])
        result["data"].pop()
        messages[-1]["content"] = json.dumps(result, ensure_ascii=False)
    elif protected == "station_query":
        call = messages[-2]["tool_calls"][0]
        args = json.loads(call["function"]["arguments"])
        args.update(fromStation="成都东站", toStation="重庆西站")
        call["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
    elif protected == "not_roundtrip":
        messages[0]["content"] = "11月21日至22日从重庆去成都，3人，铁路二等座。"
    elif protected == "multiple_selected_returns":
        raw["transport"].append(deepcopy(raw["transport"][2]))
    itinerary = Itinerary.model_validate(raw)
    before = itinerary.transport[1].model_dump(mode="json")

    _prepare_rail_facts(itinerary, messages)

    assert any(leg.model_dump(mode="json") == before for leg in itinerary.transport)
