"""Offline regressions for the observed Xiamen coverage and timeout failures."""

import asyncio
import json
import time
from copy import deepcopy
from pathlib import Path

import httpx
import pytest

from agent.config import settings
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.repairs import AnswerCandidates, RepairState
from agent.llm.openai_compat import OpenAICompatProvider
from agent.llm.runtime import request_runtime
from agent.planning.generation import generate_plan
from agent.planning.intent import parse_intent
from agent.planning.models import PlanStep, StepStatus, TaskPlan
from agent.runtime.guard import RunGuard
from agent.runtime.orchestrator import (
    _local_travel_cutoff,
    _parse_explicit_duration_minutes,
    _rail_evidence_repair_errors,
    _refresh_rail_repair_errors,
    _safe_duplicate_activity_downgrade,
    _shorten_day_overages_from_suggestions,
    _should_block_submit,
    run_agent,
)
from agent.runtime.tools import _complete_itinerary_map, _merge_plan_unconfirmed
from agent.runtime.trace import Trace, replay
from agent.tools_local.control import submit_answer
from agent.tools_local.planning import validate_itinerary
from tests.conftest import tool_call
from tests.runtime.test_loop import StubProvider, calls, plan_message, registry, spec
from tests.runtime.test_loop_contract import legacy_budget_values, valid_itinerary


@pytest.fixture
def two_round_repair_budget(monkeypatch):
    monkeypatch.setattr(settings, "max_replans", 0)
    monkeypatch.setattr(settings, "ollama_repair_max_attempts", 2)
    monkeypatch.setattr(settings, "ollama_repair_no_progress_rounds", 2)


def _assert_failed_final_validation(result, issue_prefix):
    assert result["status"] == "failed"
    assert result["itinerary"] is not None
    assert any(issue.startswith(issue_prefix) for issue in result["issues"])
    events = replay(result["trace_path"])
    final = next(event for event in reversed(events) if event["event"] == "output_validated")
    assert final["schema_ok"] is False
    assert any(issue.startswith(issue_prefix) for issue in final["issues"])
    assert events[-1]["event"] == "run_end" and events[-1]["status"] == "failed"


def _assert_local_transfers_remain_self_arranged(itinerary):
    coverage = [row for row in itinerary["transport_coverage"] if row["kind"] == "local"]
    assert coverage and all(row["status"] == "self_arranged" for row in coverage)
    assert all(row["evidence_id"] is None for row in coverage)
    transfers = [leg for leg in itinerary["transport"] if leg["status"] == "self_arranged"]
    assert transfers
    for leg in transfers:
        assert leg["source"]["kind"] == "inference"
        assert leg["source"].get("tool") is None
        assert leg["source"].get("evidence_id") is None
        assert leg["duration_min"] is None and leg["fare_cny"] is None
        assert leg["route_geometry"] is None


def _single_place_geocoder(name, city):
    def handle(tool, _args):
        assert tool.external_name == "data__amap_geocode"
        return [{"id": "synthetic-sight", "name": name,
            "formatted_address": city + "市" + name, "location": "120.14,30.25",
            "level": "兴趣点", "type": "风景名胜;旅游景点"}]

    return StubProvider([
        spec("data__amap_geocode", "geo", required=["address", "city"]),
        spec("data__amap_route", "route", required=["origin", "destination", "mode", "city"]),
    ], handle)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("remaining_s", "expected_timeout_s"),
    [(120, 60), (48, 43)],
)
async def test_map_completion_gets_a_route_sized_budget_capped_by_run_deadline(
    remaining_s, expected_timeout_s
):
    class FakeRegistry:
        def get(self, name):
            return object() if name in {"data__amap_geocode", "data__amap_route"} else None

    class FakeGuard:
        def remaining_s(self):
            return remaining_s

    class FakeTrace:
        def event(self, *_args, **_kwargs):
            return None

    captured = {}

    async def complete(_raw, _messages, _execute, *, timeout_s):
        captured["timeout_s"] = timeout_s
        return {"ok": True}

    result = await _complete_itinerary_map(
        {}, [], FakeRegistry(), FakeTrace(), FakeGuard(), 1,
        complete_evidence=complete,
    )

    assert result == {"ok": True}
    assert captured["timeout_s"] == expected_timeout_s


@pytest.mark.asyncio
async def test_runtime_records_only_map_completion_diagnostic_counts(
    sample_itinerary, tmp_path
):
    class FakeRegistry:
        def get(self, name):
            return object() if name in {"data__amap_geocode", "data__amap_route"} else None

    class FakeGuard:
        def remaining_s(self):
            return 60

    async def unavailable(calls, *_args):
        return [
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({
                    "ok": False,
                    "tool": call["function"]["name"],
                    "error": {"code": "OFFLINE_FIXTURE"},
                }),
            }
            for call in calls
        ]

    trace = Trace(trace_dir=str(tmp_path))
    await _complete_itinerary_map(
        sample_itinerary,
        [],
        FakeRegistry(),
        trace,
        FakeGuard(),
        1,
        execute_tool_calls=unavailable,
    )

    event = next(
        event for event in replay(trace.path)
        if event.get("event") == "run_progress"
        and event.get("diagnostic_kind") == "map_completion"
    )
    assert event["geocode_calls"] > 0
    assert event["geocode_success_results"] == 0
    diagnostic_fields = {
        key: value for key, value in event.items()
        if key not in {"ts", "run_id", "event", "phase", "status", "diagnostic_kind"}
    }
    assert all(type(value) in {int, bool} for value in diagnostic_fields.values())
    assert "西湖" not in json.dumps(event, ensure_ascii=False)


def test_rail_evidence_errors_restrict_repair_to_unmatched_steps():
    errors = _rail_evidence_repair_errors([
        "rail_fact_unverified: transport[0].route_steps[1]",
        "rail_fact_unverified: transport[0].alternatives[0]",
        "rail_fact_unverified: days[0].items[0]",
        "weather_fact_unverified: days[0].weather",
        "rail_fact_unverified: transport[0].route_steps[1]",
        "rail_fact_unverified: days[0].items[0]",
    ])
    candidate = AnswerCandidates()
    candidate_id = candidate.save("draft", {
        "transport": [{
            "route_steps": [{"route_name": "G1"}, {"route_name": "G2"}],
            "alternatives": [{"route_name": "G3"}],
        }],
        "days": [
            {"items": [{"title": "南京南出发"}, {"title": "上海虹桥到达"}]},
            {"items": [{"title": "无关日期活动"}]},
        ],
    })
    candidate.restrict_repair(candidate_id, errors)

    assert [error["path"] for error in errors] == [
        "/transport/0/route_steps/1",
        "/transport/0/alternatives/0",
        "/days/0/items/0",
    ]
    resolved = candidate.resolve({"candidate_id": candidate_id, "changes": [
        {"path": "/days/0/items/0", "value": {"title": "铁路交通待核验"}},
    ]})
    assert resolved["days"][0]["items"][0]["title"] == "铁路交通待核验"
    with pytest.raises(ValueError, match="只能修改"):
        candidate.resolve({"candidate_id": candidate_id, "changes": [
            {"path": "/transport/0/route_steps/0", "value": {"route_name": "G9"}},
        ]})
    with pytest.raises(ValueError, match="只能修改"):
        candidate.resolve({"candidate_id": candidate_id, "changes": [
            {"path": "/days/1/items/0", "value": {"title": "无关项"}},
        ]})


def test_rail_day_item_repair_error_includes_only_verified_candidate(sample_itinerary):
    from agent.itinerary.pipeline import finalize_output

    itinerary = deepcopy(sample_itinerary)
    itinerary["request_summary"].update(
        origin="南京", destination="上海", start_date="2026-10-01", end_date="2026-10-01"
    )
    itinerary["transport"] = [{
        "mode": "rail",
        "from_name": "南京南站",
        "to_name": "上海虹桥站",
        "duration_min": 62,
        "fare_cny": 153,
        "departure_window": "10:29-11:31",
        "summary": "G455次，10:29-11:31，二等座153元/人。",
        "route_steps": [{
            "mode": "rail",
            "from_name": "南京南站",
            "to_name": "上海虹桥站",
            "route_name": "G455",
            "time_window": "10:29-11:31",
            "duration_min": 62,
            "fare_cny": 153,
            "instruction": "乘坐G455次二等座，票价153元/人。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-1"},
        }],
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-1"},
    }]
    itinerary["days"][0]["items"].insert(0, {
        "time_slot": "09:30-10:30",
        "title": "南京南→上海虹桥（二等座）",
        "kind": "transport",
        "duration_min": 60,
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    })
    candidate = {
        "start_date": "2026-10-01",
        "start_train_code": "G455",
        "start_time": "10:29",
        "arrive_time": "11:31",
        "lishi": "01:02",
        "from_station": "南京南",
        "to_station": "上海虹桥",
        "prices": [{"seat_name": "二等座", "price": 153, "num": "有"}],
    }
    messages = [
        {"role": "user", "content": "2026年10月1日南京到上海，当天乘坐二等座。"},
        tool_call("rail-1", "rail__get-tickets", {
            "fromStation": "南京", "toStation": "上海", "date": "2026-10-01",
        }),
        {"role": "tool", "tool_call_id": "rail-1", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [candidate],
        }, ensure_ascii=False)},
    ]

    finalized, issues = finalize_output(itinerary, messages)
    errors = _rail_evidence_repair_errors(
        issues, itinerary=finalized, messages=messages
    )

    repair = next(error for error in errors if error["path"] == "/days/0/items/0")
    assert repair["verified_candidate"] == {
        "date": "2026-10-01",
        "from_station": "南京南站",
        "to_station": "上海虹桥站",
        "train_code": "G455",
        "seat": "二等座",
        "fare_cny_per_person": 153.0,
        "departure_time": "10:29",
        "arrival_time": "11:31",
        "duration_min": 62,
        "evidence_id": "rail-1",
    }
    assert "调整当天其余活动的时段与地点顺序" in repair["message"]

    flat_itinerary = deepcopy(finalized)
    flat_itinerary["transport"][0]["route_steps"] = []
    flat_errors = _rail_evidence_repair_errors(
        issues, itinerary=flat_itinerary, messages=messages
    )
    flat_repair = next(
        error for error in flat_errors if error["path"] == "/days/0/items/0"
    )
    assert flat_repair["verified_candidate"] == repair["verified_candidate"]

    conflicting_flat_legs = []
    wrong_flat_fare = deepcopy(flat_itinerary)
    wrong_flat_fare["transport"][0]["fare_cny"] = 154
    conflicting_flat_legs.append(wrong_flat_fare)
    missing_flat_station = deepcopy(flat_itinerary)
    missing_flat_station["transport"][0]["from_name"] = ""
    conflicting_flat_legs.append(missing_flat_station)
    wrong_flat_direction = deepcopy(flat_itinerary)
    wrong_flat_direction["transport"][0]["to_name"] = "南京南站"
    conflicting_flat_legs.append(wrong_flat_direction)
    wrong_flat_arrival = deepcopy(flat_itinerary)
    wrong_flat_arrival["transport"][0]["departure_window"] = "10:29-11:32"
    conflicting_flat_legs.append(wrong_flat_arrival)
    for conflicting_itinerary in conflicting_flat_legs:
        conflicting_errors = _rail_evidence_repair_errors(
            issues, itinerary=conflicting_itinerary, messages=messages
        )
        conflicting_repair = next(
            error for error in conflicting_errors
            if error["path"] == "/days/0/items/0"
        )
        assert "verified_candidate" not in conflicting_repair

    rejected_results = [
        [candidate, deepcopy(candidate)],
        [{
            **deepcopy(candidate),
            "prices": [candidate["prices"][0], deepcopy(candidate["prices"][0])],
        }],
        [{
            **deepcopy(candidate),
            "prices": [
                candidate["prices"][0],
                {"seat_name": "二等座", "price": 154, "num": "有"},
            ],
        }],
        [{
            **deepcopy(candidate),
            "prices": [{"seat_name": "二等座", "price": float("nan"), "num": "有"}],
        }],
        [{
            **deepcopy(candidate),
            "prices": [{"seat_name": "二等座", "price": True, "num": "有"}],
        }],
    ]
    for rejected_data in rejected_results:
        rejected_messages = deepcopy(messages)
        rejected_envelope = json.loads(rejected_messages[-1]["content"])
        rejected_envelope["data"] = rejected_data
        rejected_messages[-1]["content"] = json.dumps(
            rejected_envelope, ensure_ascii=False
        )
        rejected_finalized, rejected_issues = finalize_output(
            deepcopy(itinerary), rejected_messages
        )
        rejected_errors = _rail_evidence_repair_errors(
            rejected_issues,
            itinerary=rejected_finalized,
            messages=rejected_messages,
        )
        rejected_repair = next(
            error for error in rejected_errors
            if error["path"] == "/days/0/items/0"
        )
        assert "verified_candidate" not in rejected_repair
        rejected_flat_errors = _rail_evidence_repair_errors(
            rejected_issues,
            itinerary=flat_itinerary,
            messages=rejected_messages,
        )
        rejected_flat_repair = next(
            error for error in rejected_flat_errors
            if error["path"] == "/days/0/items/0"
        )
        assert "verified_candidate" not in rejected_flat_repair

    wrong_result = json.loads(messages[-1]["content"])
    wrong_result["ok"] = False
    wrong_result["error"] = {"code": "FIXTURE_UNAVAILABLE", "message": "offline fixture"}
    messages[-1]["content"] = json.dumps(wrong_result, ensure_ascii=False)
    unverified, unverified_issues = finalize_output(itinerary, messages)
    unverified_item = unverified["days"][0]["items"][0]
    assert unverified_item["source"]["kind"] == "knowledge"
    assert unverified_item["source"]["tool"] is None
    assert unverified_item["title"] == "铁路交通待核验"
    assert unverified_item["time_slot"] == "09:30-10:30"
    assert unverified_item["duration_min"] == 60
    assert unverified_item["fixed_time"] is False
    assert "暂定排程窗口" in unverified_item["tips"]
    assert any(
        issue.startswith("rail_fact_unverified: days[0].items[0]")
        for issue in unverified_issues
    )
    unverified_errors = _rail_evidence_repair_errors(
        unverified_issues, itinerary=unverified, messages=messages
    )
    unverified_repair = next(
        error for error in unverified_errors if error["path"] == "/days/0/items/0"
    )
    assert "verified_candidate" not in unverified_repair
    unverified_flat_errors = _rail_evidence_repair_errors(
        unverified_issues,
        itinerary=flat_itinerary,
        messages=messages,
    )
    unverified_flat_repair = next(
        error for error in unverified_flat_errors
        if error["path"] == "/days/0/items/0"
    )
    assert "verified_candidate" not in unverified_flat_repair


def _chengdu_g8673_mismatched_day_item(sample_itinerary):
    travel_date = "2026-10-30"
    evidence_id = "rail-chengdu-return"
    itinerary = deepcopy(sample_itinerary)
    itinerary["request_summary"].update(
        origin="重庆", destination="成都", start_date="2026-10-29",
        end_date=travel_date, travelers=3,
    )
    itinerary["days"] = [
        {**deepcopy(sample_itinerary["days"][0]), "date": "2026-10-29", "items": []},
        {
            **deepcopy(sample_itinerary["days"][0]),
            "date": travel_date,
            "items": [
                {
                    "kind": "activity", "title": "人民公园游览", "time_slot": "08:30-10:30",
                    "source": {"kind": "inference"},
                },
                {
                    "kind": "activity", "title": "午餐", "time_slot": "10:30-12:00",
                    "source": {"kind": "inference"},
                },
                {
                    "kind": "activity", "title": "休息/自由活动", "time_slot": "12:00-13:30",
                    "source": {"kind": "inference"},
                },
                {
                    "kind": "transport",
                    "title": "成都东→重庆西（G8673）",
                    "time_slot": "15:27-16:30",
                    "duration_min": 63,
                    "fixed_time": True,
                    "tips": "二等座156元/人，3人共468元",
                    "source": {"kind": "tool", "tool": "rail__get-tickets"},
                },
            ],
        },
    ]
    candidate = {
        "start_date": travel_date,
        "arrive_date": travel_date,
        "start_train_code": "G8673",
        "start_time": "15:27",
        "arrive_time": "16:30",
        "lishi": "01:03",
        "from_station": "成都东",
        "to_station": "沙坪坝",
        "prices": [{"seat_name": "二等座", "price": 156, "num": "有"}],
    }
    rail_source = {
        "kind": "tool", "tool": "rail__get-tickets", "evidence_id": evidence_id,
    }
    itinerary["transport"] = [{
        "mode": "rail",
        "from_name": "成都东站",
        "to_name": "沙坪坝站",
        "day_index": 1,
        "duration_min": 63,
        "fare_cny": 156,
        "departure_window": "15:27-16:30",
        "summary": "G8673次，15:27-16:30，二等座¥156/人。",
        "route_steps": [{
            "mode": "rail",
            "from_name": "成都东站",
            "to_name": "沙坪坝站",
            "route_name": "G8673",
            "time_window": "15:27-16:30",
            "duration_min": 63,
            "fare_cny": 156,
            "instruction": "乘坐G8673次，二等座¥156/人。",
            "source": deepcopy(rail_source),
        }],
        "source": deepcopy(rail_source),
    }]
    request_messages = [{
        "role": "user",
        "content": (
            "2026年10月29日至30日，从重庆去成都玩2天，2名成人和1名8岁儿童共3人，"
            "总预算4000元，含往返铁路、1晚住宿和门票，想去熊猫基地、人民公园，"
            "避免早晚长距离接驳，儿童优惠不确定须标待确认。"
        ),
    }]
    messages = [
        *deepcopy(request_messages),
        tool_call("rail-chengdu-return", "rail__get-tickets", {
            "date": travel_date,
            "fromStation": "成都",
            "toStation": "重庆",
            "earliestStartTime": 15,
            "latestStartTime": 19,
        }),
        {"role": "tool", "tool_call_id": evidence_id, "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [candidate],
        }, ensure_ascii=False)},
    ]
    return itinerary, messages, request_messages


def test_chengdu_g8673_mismatched_day_item_feedback_exposes_unique_actual_route(
    sample_itinerary,
):
    itinerary, messages, request_messages = _chengdu_g8673_mismatched_day_item(
        sample_itinerary
    )

    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: days[1].items[3]"],
        itinerary=itinerary,
        messages=messages,
        request_messages=request_messages,
    )

    error = next(error for error in errors if error["path"] == "/days/1/items/3")
    assert error["verified_candidate"] == {
        "date": "2026-10-30",
        "from_station": "成都东站",
        "to_station": "沙坪坝站",
        "train_code": "G8673",
        "seat": "二等座",
        "fare_cny_per_person": 156.0,
        "departure_time": "15:27",
        "arrival_time": "16:30",
        "duration_min": 63,
        "evidence_id": "rail-chengdu-return",
    }


def test_generic_station_transfer_with_rail_source_does_not_block_verified_train(
    sample_itinerary,
):
    itinerary, messages, _ = _chengdu_g8673_mismatched_day_item(sample_itinerary)
    item = itinerary["days"][1]["items"][3]
    item.update(
        title="前往沙坪坝站（高铁）",
        time_slot="14:00-15:00",
        duration_min=60,
        fixed_time=False,
        tips="前往车站，具体班次以交通方案为准。",
        source={"kind": "tool", "tool": "rail__get-tickets"},
    )

    finalized, issues = finalize_output(itinerary, messages)

    assert finalized["days"][1]["items"][3]["source"]["kind"] != "tool"
    assert not any(issue.startswith("rail_fact_unverified: days[1].items[3]") for issue in issues)


@pytest.mark.parametrize("tips", [
    "乘坐G9999次列车，具体班次待核验。",
    "二等座票价999元/人。",
    "列车18:57发车。",
    "成都东站→重庆西站，具体班次待核验。",
])
def test_station_transfer_with_explicit_rail_claim_is_still_checked(sample_itinerary, tips):
    itinerary, messages, _ = _chengdu_g8673_mismatched_day_item(sample_itinerary)
    itinerary["days"][1]["items"][3].update(
        title="前往沙坪坝站（高铁）", time_slot="14:00-15:00", duration_min=60,
        fixed_time=False, tips=tips, source={"kind": "tool", "tool": "rail__get-tickets"},
    )

    _, issues = finalize_output(itinerary, messages)

    assert "rail_fact_unverified: days[1].items[3]" in issues


@pytest.mark.parametrize("mismatch", [
    "station_locked", "station_locked_without_suffix", "train_locked", "duplicate_call", "duplicate_result",
    "wrong_train", "wrong_time", "wrong_duration", "wrong_fare",
    "wrong_evidence", "missing_history", "incomplete_history", "duplicate_candidate",
])
def test_chengdu_day_item_feedback_rejects_locked_or_ambiguous_route_repair(
    sample_itinerary, mismatch,
):
    itinerary, messages, request_messages = _chengdu_g8673_mismatched_day_item(
        sample_itinerary
    )
    item = itinerary["days"][1]["items"][3]
    if mismatch == "station_locked":
        request_messages[0]["content"] += "返程必须到重庆西站。"
        messages[0]["content"] = request_messages[0]["content"]
    elif mismatch == "station_locked_without_suffix":
        request_messages[0]["content"] += "返程必须到重庆北。"
        messages[0]["content"] = request_messages[0]["content"]
    elif mismatch == "train_locked":
        request_messages[0]["content"] += "返程必须乘坐G8673次。"
        messages[0]["content"] = request_messages[0]["content"]
    elif mismatch == "duplicate_call":
        messages.insert(2, deepcopy(messages[1]))
    elif mismatch == "duplicate_result":
        messages.append(deepcopy(messages[-1]))
    elif mismatch == "wrong_train":
        item["title"] = "成都东→重庆西（G8631）"
        item["tips"] = "二等座141元/人，3人共423元"
    elif mismatch == "wrong_time":
        item["time_slot"] = "15:27-16:31"
    elif mismatch == "wrong_duration":
        item["duration_min"] = 62
    elif mismatch == "wrong_fare":
        item["tips"] = "二等座157元/人，3人共471元"
    elif mismatch == "wrong_evidence":
        item["source"]["evidence_id"] = "other-rail-call"
    elif mismatch == "missing_history":
        request_messages = []
    elif mismatch == "incomplete_history":
        request_messages = [{"role": "user", "content": "从重庆去成都玩两天。"}]
    elif mismatch == "duplicate_candidate":
        envelope = json.loads(messages[-1]["content"])
        envelope["data"].append(deepcopy(envelope["data"][0]))
        messages[-1]["content"] = json.dumps(envelope, ensure_ascii=False)

    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: days[1].items[3]"],
        itinerary=itinerary,
        messages=messages,
        request_messages=request_messages,
    )

    error = next(error for error in errors if error["path"] == "/days/1/items/3")
    assert "verified_candidate" not in error


def test_array_scope_rail_repair_keeps_candidates_per_same_day_direction(sample_itinerary):
    from agent.runtime.orchestrator import _append_repair_prompt

    travel_date = "2026-10-01"
    itinerary = deepcopy(sample_itinerary)
    itinerary["request_summary"].update(
        origin="南京", destination="上海",
        start_date=travel_date, end_date=travel_date,
    )
    itinerary["days"] = [{
        "date": travel_date,
        "items": [
            {
                "time_slot": "09:00-10:00",
                "title": "南京南站→上海虹桥站",
                "kind": "transport",
                "duration_min": 60,
                "tips": "乘坐G455次，二等座153元/人。",
                "source": {
                    "kind": "tool", "tool": "rail__get-tickets",
                    "evidence_id": "rail-out",
                },
            },
            {
                "time_slot": "18:00-19:00",
                "title": "上海虹桥站→南京南站",
                "kind": "transport",
                "duration_min": 60,
                "tips": "乘坐G7176次，二等座162元/人。",
                "source": {
                    "kind": "tool", "tool": "rail__get-tickets",
                    "evidence_id": "rail-return",
                },
            },
        ],
    }]
    candidates_data = [
        {
            "start_date": travel_date, "start_train_code": "G455",
            "start_time": "10:29", "arrive_time": "11:31", "lishi": "01:02",
            "from_station": "南京南", "to_station": "上海虹桥",
            "prices": [{"seat_name": "二等座", "price": 153, "num": "有"}],
        },
        {
            "start_date": travel_date, "start_train_code": "G7176",
            "start_time": "19:55", "arrive_time": "20:56", "lishi": "01:01",
            "from_station": "上海虹桥", "to_station": "南京南",
            "prices": [{"seat_name": "二等座", "price": 162, "num": "有"}],
        },
    ]
    itinerary["transport"] = []
    messages = [
        {"role": "user", "content": "离线铁路候选回归样例。"},
    ]
    for evidence_id, origin, destination, candidate in (
        ("rail-out", "南京", "上海", candidates_data[0]),
        ("rail-return", "上海", "南京", candidates_data[1]),
    ):
        leg = {
            "mode": "rail",
            "from_name": f"{candidate['from_station']}站",
            "to_name": f"{candidate['to_station']}站",
            "duration_min": int(candidate["lishi"][:2]) * 60 + int(candidate["lishi"][3:]),
            "fare_cny": candidate["prices"][0]["price"],
            "departure_window": f"{candidate['start_time']}-{candidate['arrive_time']}",
            "summary": (
                f"{candidate['start_train_code']}次，{candidate['start_time']}-"
                f"{candidate['arrive_time']}，二等座 ¥{candidate['prices'][0]['price']}。"
            ),
            "route_steps": [{
                "mode": "rail",
                "from_name": f"{candidate['from_station']}站",
                "to_name": f"{candidate['to_station']}站",
                "route_name": candidate["start_train_code"],
                "time_window": f"{candidate['start_time']}-{candidate['arrive_time']}",
                "duration_min": int(candidate["lishi"][:2]) * 60 + int(candidate["lishi"][3:]),
                "fare_cny": candidate["prices"][0]["price"],
                "instruction": (
                    f"乘坐{candidate['start_train_code']}次二等座，"
                    f"票价{candidate['prices'][0]['price']}元/人。"
                ),
                "source": {
                    "kind": "tool", "tool": "rail__get-tickets",
                    "evidence_id": evidence_id,
                },
            }],
            "source": {
                "kind": "tool", "tool": "rail__get-tickets",
                "evidence_id": evidence_id,
            },
        }
        itinerary["transport"].append(leg)
        messages.extend([
            tool_call(evidence_id, "rail__get-tickets", {
                "fromStation": origin, "toStation": destination, "date": travel_date,
            }),
            {
                "role": "tool", "tool_call_id": evidence_id,
                "content": json.dumps({
                    "ok": True, "tool": "rail__get-tickets", "data": [candidate],
                }, ensure_ascii=False),
            },
        ])

    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: days[0].items"],
        itinerary=itinerary,
        messages=messages,
    )
    assert [error["path"] for error in errors] == [
        "/days/0/items/0", "/days/0/items/1",
    ]
    assert [
        (
            error["verified_candidate"]["train_code"],
            error["verified_candidate"]["evidence_id"],
        )
        for error in errors
    ] == [("G455", "rail-out"), ("G7176", "rail-return")]

    no_item_source_ids = deepcopy(itinerary)
    for item in no_item_source_ids["days"][0]["items"]:
        item["source"]["evidence_id"] = None
    direction_errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: days[0].items"],
        itinerary=no_item_source_ids,
        messages=messages,
    )
    assert [
        error["verified_candidate"]["evidence_id"]
        for error in direction_errors
    ] == ["rail-out", "rail-return"]

    state = AnswerCandidates()
    candidate_id = state.save("array-rail", itinerary)
    state.restrict_repair(candidate_id, errors)
    repair = RepairState()
    repair.rejected({
        "candidate_id": candidate_id,
        "field_errors": errors,
        "issues": ["rail_fact_unverified: days[0].items"],
    })
    request_messages = []
    _append_repair_prompt(request_messages, repair, state, Trace())
    prompt_payload = json.loads(request_messages[-1]["content"].split("\n", 1)[1])

    assert prompt_payload["allowed_paths"] == ["/days/0/items"]
    assert [error["verified_candidate"]["evidence_id"]
            for error in prompt_payload["field_errors"]] == ["rail-out", "rail-return"]

    ambiguous = deepcopy(itinerary)
    ambiguous["days"][0]["items"][0]["title"] = "铁路行程"
    ambiguous["days"][0]["items"][0]["tips"] = None
    ambiguous["days"][0]["items"][0]["source"]["evidence_id"] = None
    ambiguous_errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: days[0].items"],
        itinerary=ambiguous,
        messages=messages,
    )
    ambiguous_by_path = {error["path"]: error for error in ambiguous_errors}
    assert "verified_candidate" not in ambiguous_by_path["/days/0/items/0"]
    assert ambiguous_by_path["/days/0/items/1"]["verified_candidate"]["evidence_id"] == "rail-return"


def test_local_repair_can_continue_past_two_attempts_and_stops_at_configured_limit():
    state = RepairState(max_attempts=8, max_repeated=4)
    state.attempts = 3
    state.repeated = 2
    assert not state.should_stop()
    state.attempts = 8
    assert state.should_stop()
    state.attempts = 3
    state.repeated = 4
    assert state.should_stop()


def test_mixed_schedule_and_rail_errors_reach_one_repair_task(sample_itinerary):
    from agent.itinerary.validation import check_itinerary
    from agent.runtime.orchestrator import (
        RAIL_REPAIR_GUIDANCE,
        _append_repair_prompt,
        _refresh_rail_repair_errors,
    )

    travel_date = "2026-10-01"
    itinerary = deepcopy(sample_itinerary)
    itinerary["request_summary"].update(
        origin="南京", destination="上海",
        start_date=travel_date, end_date=travel_date,
    )
    itinerary["transport"] = [{
        "mode": "rail",
        "from_name": "南京南站",
        "to_name": "上海虹桥站",
        "duration_min": 62,
        "fare_cny": 153,
        "departure_window": "10:29-11:31",
        "summary": "G455次，10:29-11:31，二等座153元/人。",
        "route_steps": [{
            "mode": "rail",
            "from_name": "南京南站",
            "to_name": "上海虹桥站",
            "route_name": "G455",
            "time_window": "10:29-11:31",
            "duration_min": 62,
            "fare_cny": 153,
            "instruction": "乘坐G455次二等座，票价153元/人。",
            "source": {
                "kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-mixed",
            },
        }],
        "source": {
            "kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-mixed",
        },
    }]
    itinerary["days"] = [{
        "date": travel_date,
        "items": [
            {
                "time_slot": "09:30-10:30",
                "title": "南京南→上海虹桥（二等座）",
                "kind": "transport",
                "duration_min": 62,
                "tips": "乘坐G999次，二等座99元/人。",
                "source": {"kind": "tool", "tool": "rail__get-tickets"},
            },
            {
                "time_slot": "10:00-12:00",
                "title": "西湖",
                "duration_min": 120,
                "tips": "按体力安排湖边游览。",
                "source": {"kind": "knowledge"},
            },
            {
                "time_slot": "13:00-23:00",
                "title": "自由活动",
                "duration_min": 600,
                "tips": "预留机动休息时间。",
                "source": {"kind": "inference"},
            },
        ],
    }]
    checked = check_itinerary(
        itinerary,
        query="2026年10月1日南京到上海，核验铁路安排。",
    )
    schedule_codes = {
        error["code"] for error in checked["field_errors"]
    }
    assert {
        "duration_exceeds_window", "day_too_long", "time_overlap",
    } <= schedule_codes

    rail_result = {
        "start_date": travel_date,
        "start_train_code": "G455",
        "start_time": "10:29",
        "arrive_time": "11:31",
        "lishi": "01:02",
        "from_station": "南京南",
        "to_station": "上海虹桥",
        "prices": [{"seat_name": "二等座", "price": 153, "num": "有"}],
    }
    messages = [
        {"role": "user", "content": "离线混合错误固定样例。"},
        tool_call("rail-mixed", "rail__get-tickets", {
            "fromStation": "南京", "toStation": "上海", "date": travel_date,
        }),
        {"role": "tool", "tool_call_id": "rail-mixed", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [rail_result],
        }, ensure_ascii=False)},
    ]
    candidates = AnswerCandidates()
    candidate_id = candidates.save("mixed-schedule-rail", itinerary)
    rejection = _refresh_rail_repair_errors(
        {
            "candidate_id": candidate_id,
            "field_errors": checked["field_errors"],
            "issues": checked["issues"],
        },
        candidates=candidates,
        messages=messages,
        render_answer=False,
    )
    errors = rejection["field_errors"]
    assert {
        "duration_exceeds_window", "day_too_long", "time_overlap",
        "rail_evidence_mismatch",
    } <= {error["code"] for error in errors}
    rail_errors = [
        error for error in errors if error["code"] == "rail_evidence_mismatch"
    ]
    assert any("verified_candidate" in error for error in rail_errors), [
        (error["path"], "verified_candidate" in error) for error in rail_errors
    ]
    rail_error = next(
        error for error in rail_errors if "verified_candidate" in error
    )
    assert rail_error["verified_candidate"]["train_code"] == "G455"
    assert rail_error["verified_candidate"]["duration_min"] == 62
    candidates.restrict_repair(candidate_id, errors)
    repair = RepairState()
    repair.rejected(rejection)
    request_messages = []
    _append_repair_prompt(request_messages, repair, candidates, Trace())
    task = json.loads(request_messages[-1]["content"].split("\n", 1)[1])

    assert task["candidate_id"] == candidate_id
    assert "/days/0/items" in task["allowed_paths"]
    assert {
        "duration_exceeds_window", "day_too_long", "time_overlap",
        "rail_evidence_mismatch",
    } <= {error["code"] for error in task["field_errors"]}
    assert any(error.get("suggested_changes") for error in task["field_errors"])
    assert "verified_candidate" in next(
        error for error in task["field_errors"]
        if error["code"] == "rail_evidence_mismatch"
    )
    assert "一次修订中逐项处理全部 field_errors" in RAIL_REPAIR_GUIDANCE
    assert "复核时长、重叠与每日720分钟上限" in RAIL_REPAIR_GUIDANCE
    assert RAIL_REPAIR_GUIDANCE in task["repair_guidance"]
    assert "每个 JSON Pointer 在 changes 中只提交一个最终条目" in task["repair_guidance"][0]
    assert "零起始索引" in task["repair_guidance"][0]


def test_transport_repair_exposes_only_matching_complete_ticket_candidates(sample_itinerary):
    from agent.runtime.orchestrator import RAIL_REPAIR_GUIDANCE, _append_repair_prompt

    travel_date = "2026-10-28"
    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(
        origin="上海", destination="苏州", start_date=travel_date, end_date=travel_date,
    )
    draft["days"][0]["date"] = travel_date
    draft["transport"] = [{
        "mode": "rail", "from_name": "上海松江站", "to_name": "苏州南站",
        "day_index": 0, "summary": "去程车次待选择。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    candidate = {
        "start_date": travel_date, "start_train_code": "G3091",
        "start_time": "06:38", "arrive_time": "06:53", "lishi": "00:15",
        "from_station": "上海松江", "to_station": "苏州南",
        "prices": [{"seat_name": "二等座", "price": 15, "num": "有"}],
    }
    later = {**candidate, "start_train_code": "G3093", "start_time": "07:38", "arrive_time": "07:53"}
    messages = []
    for call_id, date, origin, destination, data, ok in [
        ("outbound", travel_date, "上海", "苏州", [candidate, later,
            {**candidate, "from_station": "上海虹桥"},
            {**candidate, "start_date": "2026-10-29"},
            {**candidate, "lishi": "00:20"}], True),
        ("wrong-date", "2026-10-29", "上海", "苏州", [candidate], True),
        ("wrong-direction", travel_date, "苏州", "上海", [candidate], True),
        ("failed", travel_date, "上海", "苏州", [candidate], False),
    ]:
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {
                "fromStation": origin, "toStation": destination, "date": date,
            }),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": ok, "tool": "rail__get-tickets", "data": data,
            }, ensure_ascii=False)},
        ])

    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: transport[0]"], itinerary=draft, messages=messages,
    )
    options = errors[0]["available_candidates"]
    assert [option["train_code"] for option in options] == ["G3091", "G3093"]
    assert all(option["evidence_id"] == "outbound" for option in options)
    assert all(option["fare_cny_per_person"] == 15 for option in options)
    assert all(option["seat"] == "二等座" for option in options)
    assert all(option["duration_min"] == 15 for option in options)
    assert "available_candidates_truncated" not in errors[0]

    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", draft)
    candidates.restrict_repair(candidate_id, errors)
    repair = RepairState()
    repair.rejected({"candidate_id": candidate_id, "field_errors": errors})
    request_messages = []
    _append_repair_prompt(request_messages, repair, candidates, Trace())
    task = json.loads(request_messages[-1]["content"].split("\n", 1)[1])
    assert task["allowed_paths"] == ["/transport/0"]
    assert task["field_errors"][0]["available_candidates"] == options
    assert RAIL_REPAIR_GUIDANCE in task["repair_guidance"]



def _station_pair_feedback_case(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(
        origin="上海", destination="苏州", start_date="2026-10-28", end_date="2026-10-28",
    )
    draft["days"] = [draft["days"][0]]
    draft["days"][0]["date"] = "2026-10-28"
    draft["transport"] = [{
        "mode": "rail", "from_name": "上海虹桥", "to_name": "苏州北",
        "summary": "G19次，08:10-08:32，二等座44元/人",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }, {
        "mode": "rail", "from_name": "苏州南站", "to_name": "上海松江站",
        "summary": "G8364次，18:19-18:33，二等座24元/人",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
    }]
    row = {
        "start_date": "2026-10-28", "start_train_code": "G3091",
        "start_time": "06:38", "arrive_time": "06:53", "lishi": "00:15",
        "from_station": "上海松江", "to_station": "苏州南",
        "prices": [{"seat_name": "二等座", "price": 15, "num": "有"}],
    }
    users = [
        {"role": "user", "content": "想去苏州逛园林，我从上海出发，日期、人数和预算稍后补充。"},
        {"role": "user", "content": "日期是2026年10月28日，当天往返1天，我1名成人，预算下一条告诉你。"},
        {"role": "user", "content": "总预算800元，包括往返二等座、公交、餐饮和门票，不住酒店。安排拙政园和平江路。"},
    ]
    outbound_rows = [row, {
        **row, "start_train_code": "C3035", "start_time": "07:54", "arrive_time": "08:09",
        "prices": [{"seat_name": "二等座", "price": 21, "num": "11"}],
    }, {
        **row, "start_train_code": "C3003", "start_time": "09:47", "arrive_time": "10:02",
        "prices": [{"seat_name": "二等座", "price": 21, "num": "有"}],
    }]
    messages = deepcopy(users)
    for call_id, origin, destination, rows in [
        ("outbound", "上海", "苏州", outbound_rows),
        ("return", "苏州", "上海", [{
            **row, "start_train_code": "G19", "start_time": "18:10", "arrive_time": "18:32",
            "lishi": "00:22", "from_station": "苏州北", "to_station": "上海虹桥",
            "prices": [{"seat_name": "二等座", "price": 44, "num": "有"}],
        }]),
    ]:
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {
                "fromStation": origin, "toStation": destination, "date": "2026-10-28",
            }),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": rows,
            }, ensure_ascii=False)},
        ])
    return draft, messages


def test_station_pair_feedback_preserves_exact_candidates_and_exposes_real_alternatives(sample_itinerary):
    draft, messages = _station_pair_feedback_case(sample_itinerary)
    before = deepcopy(draft)
    error = _rail_evidence_repair_errors(
        ["rail_fact_unverified: transport[0]"], itinerary=draft, messages=messages,
    )[0]

    assert not error.get("available_candidates")
    options = error.get("station_pair_alternatives", [])
    assert [option["train_code"] for option in options] == ["G3091", "C3035", "C3003"]
    assert all(option["from_station"].removesuffix("站") == "上海松江" for option in options)
    assert all(option["to_station"].removesuffix("站") == "苏州南" for option in options)
    assert all(option["date"] == "2026-10-28" for option in options)
    assert all(option["seat"] == "二等座" for option in options)
    assert all(option["evidence_id"] == "outbound" for option in options)
    assert draft == before


def test_station_pair_feedback_reaches_provider_and_only_allows_related_day(sample_itinerary):
    from agent.llm.ollama import OllamaProvider
    from agent.runtime.orchestrator import _append_repair_prompt
    from agent.tools_local.base import NATIVE_REGISTRY

    draft, messages = _station_pair_feedback_case(sample_itinerary)
    draft["days"].append({**deepcopy(draft["days"][0]), "date": "2026-10-29"})
    draft["transport"][0]["day_index"] = 0
    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: transport[0]"], itinerary=draft, messages=messages,
    )
    assert errors[0].get("related_paths") == ["/days/0/items"]
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", draft)
    candidates.restrict_repair(candidate_id, errors)
    repair = RepairState()
    repair.rejected({"candidate_id": candidate_id, "field_errors": errors})
    provider_messages = [tool_call("draft", "local__submit_answer", draft)]
    _append_repair_prompt(provider_messages, repair, candidates, Trace())
    payload = OllamaProvider()._repair_payload(
        {"messages": provider_messages, "options": {"num_predict": 2048}},
        NATIVE_REGISTRY["revise_answer"].parameters,
    )
    task = next(
        json.loads(message["content"].split("\n", 1)[1])
        for message in payload["messages"]
        if str(message.get("content") or "").startswith("【局部修正任务】\n")
    )
    assert task["allowed_paths"] == ["/days/0/items", "/transport/0"]
    assert task["field_errors"][0]["station_pair_alternatives"] == errors[0]["station_pair_alternatives"]
    assert "station_pair_alternatives" in "".join(task["repair_guidance"])
    assert "不得复用相反方向查询中的车次" in "".join(task["repair_guidance"])
    for path, value in [("/days/1/items", []), ("/transport/1/summary", "不能修改返程")]:
        with pytest.raises(ValueError, match="只能修改"):
            candidates.resolve({"candidate_id": candidate_id, "changes": [{"path": path, "value": value}]})


@pytest.mark.parametrize("mismatch", [
    "explicit_station", "station_without_suffix", "fixed_train", "fixed_time", "vague_time",
    "wrong_date", "reverse_query", "wrong_call_id", "wrong_tool", "failed_result",
    "reverse_candidate", "incomplete_candidate", "unavailable_seat", "wrong_seat",
    "wrong_duration", "wrong_candidate_date", "pinned_wrong_evidence", "no_user_scope",
    "summary_mismatch", "unproven_merged_history", "duplicate_call", "conflicting_call",
    "duplicate_result", "conflicting_result", "same_id_other_tool", "bool_call_id", "blank_call_id",
    "waitlist_seat", "unknown_seat", "bool_seat", "negative_seat", "placeholder_seat",
    "wrong_query_station", "wrong_arrive_date", "ambiguous_price",
])
def test_station_pair_feedback_rejects_locked_or_unverified_alternatives(sample_itinerary, mismatch):
    draft, messages = _station_pair_feedback_case(sample_itinerary)
    baseline = _rail_evidence_repair_errors(
        ["rail_fact_unverified: transport[0]"], itinerary=draft, messages=messages,
    )[0]
    assert len(baseline.get("station_pair_alternatives", [])) == 3
    if mismatch in {"explicit_station", "station_without_suffix", "fixed_train", "fixed_time", "vague_time"}:
        text = {
            "explicit_station": "必须从上海虹桥站出发，到苏州北站，不换其他站。",
            "station_without_suffix": "只接受虹桥出发，苏州北到达。",
            "fixed_train": "去程只坐G19次。", "fixed_time": "必须08:10出发。",
            "vague_time": "去程上午九点前到达。",
        }[mismatch]
        messages.insert(3, {"role": "user", "content": text})
    elif mismatch == "pinned_wrong_evidence":
        draft["transport"][0]["source"]["evidence_id"] = "return"
    elif mismatch == "no_user_scope":
        messages = [m for m in messages if m.get("role") != "user"]
    elif mismatch == "unproven_merged_history":
        messages = [{"role": "user", "content": (
            "出发地：上海\n\n目的地：苏州。\n行期：2026-10-28至2026-10-28。\n"
            "本次补充：总预算800元，包括往返二等座。"
        )}] + [m for m in messages if m.get("role") != "user"]
    elif mismatch == "summary_mismatch":
        draft["request_summary"]["origin"] = "南京"
    elif mismatch in {"duplicate_call", "conflicting_call", "same_id_other_tool"}:
        duplicate = deepcopy(next(m for m in messages if m.get("role") == "assistant"))
        if mismatch == "conflicting_call":
            duplicate["tool_calls"][0]["function"]["arguments"] = json.dumps({
                "fromStation": "苏州", "toStation": "上海", "date": "2026-10-28",
            })
        elif mismatch == "same_id_other_tool":
            duplicate["tool_calls"][0]["function"]["name"] = "other__tickets"
        messages.append(duplicate)
    elif mismatch in {"duplicate_result", "conflicting_result"}:
        duplicate = deepcopy(next(m for m in messages if m.get("role") == "tool"))
        if mismatch == "conflicting_result":
            envelope = json.loads(duplicate["content"])
            envelope["ok"] = False
            duplicate["content"] = json.dumps(envelope)
        messages.append(duplicate)
    elif mismatch in {"bool_call_id", "blank_call_id"}:
        invalid_id = True if mismatch == "bool_call_id" else " "
        next(m for m in messages if m.get("role") == "assistant")["tool_calls"][0]["id"] = invalid_id
        next(m for m in messages if m.get("role") == "tool")["tool_call_id"] = invalid_id
    elif mismatch in {"wrong_date", "reverse_query", "wrong_query_station"}:
        call = next(m["tool_calls"][0] for m in messages if m.get("role") == "assistant")
        args = json.loads(call["function"]["arguments"])
        if mismatch == "wrong_date":
            args["date"] = "2026-10-29"
        elif mismatch == "wrong_query_station":
            args["fromStation"], args["toStation"] = "上海虹桥站", "苏州北站"
        else:
            args["fromStation"], args["toStation"] = "苏州", "上海"
        call["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
    elif mismatch == "wrong_call_id":
        next(m for m in messages if m.get("role") == "tool")["tool_call_id"] = "unrelated"
    else:
        result = next(m for m in messages if m.get("role") == "tool")
        envelope = json.loads(result["content"])
        if mismatch == "wrong_tool":
            envelope["tool"] = "other__tickets"
        elif mismatch == "failed_result":
            envelope["ok"] = False
        for row in envelope["data"]:
            if mismatch == "reverse_candidate":
                row["from_station"], row["to_station"] = row["to_station"], row["from_station"]
            elif mismatch == "incomplete_candidate":
                row.pop("arrive_time")
            elif mismatch == "wrong_candidate_date":
                row["start_date"] = "2026-10-29"
            elif mismatch == "wrong_duration":
                row["lishi"] = "00:16"
            elif mismatch == "wrong_arrive_date":
                row["arrive_date"] = "2026-10-29"
            elif mismatch == "ambiguous_price":
                row["prices"].append({"seat_name": "二等座", "price": 99, "num": "有"})
            elif mismatch in {"unavailable_seat", "wrong_seat", "waitlist_seat", "unknown_seat", "bool_seat", "negative_seat", "placeholder_seat"}:
                for price in row["prices"]:
                    price["num"] = {
                        "unavailable_seat": "无", "wrong_seat": "有", "waitlist_seat": "候补",
                        "unknown_seat": "未知", "bool_seat": True, "negative_seat": -1,
                        "placeholder_seat": "--",
                    }[mismatch]
                    if mismatch == "wrong_seat":
                        price["seat_name"] = "软卧"
        result["content"] = json.dumps(envelope, ensure_ascii=False)
    before = deepcopy(draft)
    error = _rail_evidence_repair_errors(
        ["rail_fact_unverified: transport[0]"], itinerary=draft, messages=messages,
    )[0]
    assert not error.get("station_pair_alternatives")
    assert not error.get("related_paths")
    assert draft == before


@pytest.mark.parametrize("history_case", [
    "complete", "first_station_lock", "later_station_lock", "truncated_window",
    "sequence_gap", "synthetic_seed", "ambiguous_original", "ambiguous_suffix",
    "generated_user", "too_many_messages",
])
def test_station_pair_feedback_requires_complete_original_request_history(
    sample_itinerary, tmp_path, monkeypatch, history_case,
):
    from types import SimpleNamespace

    from agent.memory.store import MemoryStore
    from agent.planning.intent import resolve_followup
    from agent.runtime.orchestrator import _rail_feedback_request_messages

    draft, messages = _station_pair_feedback_case(sample_itinerary)
    requests = [message for message in messages if message.get("role") == "user"]
    evidence = [message for message in messages if message.get("role") != "user"]
    if history_case == "first_station_lock":
        requests[0]["content"] += "必须上海虹桥站出发。"
    elif history_case == "later_station_lock":
        requests[1]["content"] += "必须苏州北站到达。"
    elif history_case == "ambiguous_original":
        requests[0]["content"] += "本次补充：这个词是我的原话。"
    store = MemoryStore(tmp_path / "history.sqlite3")
    store.ensure_session("station-pair", "offline-user")
    first = [{"role": "system", "content": "offline"}, requests[0]]
    if history_case == "synthetic_seed":
        first[1] = {"role": "user", "content": (
            "出发地：上海\n\n目的地：苏州。\n本次补充：" + requests[0]["content"]
        )}
    store.save_messages("station-pair", first, batch_id="one")
    second = [
        {"role": "system", "content": "offline"},
        {"role": "user", "content": resolve_followup(requests[1]["content"], first)},
        {"role": "assistant", "content": "请继续补充预算"},
    ]
    if history_case == "generated_user":
        second.append({"role": "user", "content": "必须上海虹桥站出发，这是一条生成的后续提示。"})
    store.save_messages("station-pair", second, batch_id="two")
    current = [
        {"role": "system", "content": "offline"},
        {"role": "user", "content": resolve_followup(requests[2]["content"], [*first, *second])},
        *evidence,
    ]
    if history_case == "ambiguous_suffix":
        current[1]["content"] += "\n本次补充：无法唯一切分。"
    elif history_case == "truncated_window":
        original_load = store.load_messages
        monkeypatch.setattr(store, "load_messages", lambda *args, **kwargs: original_load(*args, **kwargs)[2:])
    elif history_case == "sequence_gap":
        store.conn.execute("DELETE FROM messages WHERE session_id=? AND seq=1", ("station-pair",))
        store.conn.commit()
    elif history_case == "too_many_messages":
        store.save_messages("station-pair", [{"role": "assistant", "content": "offline"}] * 2001, batch_id="long")
    memory_run = SimpleNamespace(store=store, session_id="station-pair")
    try:
        original_requests = _rail_feedback_request_messages(current, memory_run)
        error = _rail_evidence_repair_errors(
            ["rail_fact_unverified: transport[0]"], itinerary=draft, messages=current,
            request_messages=original_requests,
        )[0]
        if history_case in {"complete", "generated_user"}:
            assert original_requests == requests
            assert len(error.get("station_pair_alternatives", [])) == 3
        else:
            assert not error.get("station_pair_alternatives")
            assert not error.get("related_paths")
    finally:
        store.close()


@pytest.mark.parametrize("day_index,dates", [
    (True, ["2026-10-28"]), (1, ["2026-10-28"]),
    (None, ["2026-10-28", "2026-10-28"]), (None, ["2026-10-29"]),
])
def test_station_pair_feedback_does_not_guess_related_day(sample_itinerary, day_index, dates):
    draft, messages = _station_pair_feedback_case(sample_itinerary)
    draft["transport"][0]["day_index"] = day_index
    draft["days"] = [{**deepcopy(draft["days"][0]), "date": value} for value in dates]
    error = _rail_evidence_repair_errors(
        ["rail_fact_unverified: transport[0]"], itinerary=draft, messages=messages,
    )[0]
    assert not error.get("station_pair_alternatives")
    assert not error.get("related_paths")

def test_verified_rail_repair_normalizes_only_unique_matching_items():
    def verified_candidate(
        from_station, to_station, train_code, departure, arrival, duration, fare, evidence_id
    ):
        return {
            "date": "2026-10-01",
            "from_station": from_station,
            "to_station": to_station,
            "train_code": train_code,
            "seat": "二等座",
            "fare_cny_per_person": fare,
            "departure_time": departure,
            "arrival_time": arrival,
            "duration_min": duration,
            "evidence_id": evidence_id,
        }

    outbound = verified_candidate(
        "南京南站", "上海虹桥站", "G455", "10:29", "11:31", 62, 153, "rail-out"
    )
    inbound = verified_candidate(
        "上海虹桥站", "南京南站", "G7176", "19:55", "20:56", 61, 162, "rail-back"
    )
    original_items = [
        {
            "kind": "transport",
            "title": "南京南站→上海虹桥站（G999）",
            "time_slot": "09:00-10:00",
            "duration_min": 60,
            "tips": "G999次，二等座 ¥99/人。",
            "fixed_time": False,
            "source": {
                "kind": "tool", "tool": "rail__get-tickets", "evidence_id": "old-out"
            },
            "custom_note": "preserve outbound metadata",
        },
        {
            "kind": "transport",
            "title": "上海虹桥站→南京南站（G998）",
            "time_slot": "18:00-19:00",
            "duration_min": 60,
            "tips": "G998次，二等座 ¥98/人。",
            "fixed_time": False,
            "source": {
                "kind": "tool", "tool": "rail__get-tickets", "evidence_id": "old-back"
            },
            "custom_note": "preserve inbound metadata",
        },
        {"kind": "sightseeing", "title": "外滩", "time_slot": "14:00-16:00"},
    ]
    original_day_two = {"date": "2026-10-02", "items": [{"title": "其他日期安排"}]}
    payload = {
        "answer": "before",
        "transport": [{"summary": "top-level transport stays unchanged"}],
        "days": [
            {"date": "2026-10-01", "items": original_items},
            original_day_two,
        ],
    }
    candidate_state = AnswerCandidates()
    candidate_id = candidate_state.save("repair", payload)
    errors = [
        {
            "code": "rail_evidence_mismatch",
            "path": "/days/0/items",
            "verified_candidate": outbound,
        },
        {
            "code": "rail_evidence_mismatch",
            "path": "/days/0/items",
            "verified_candidate": inbound,
        },
    ]
    candidate_state.restrict_repair(candidate_id, errors)

    model_items = deepcopy(original_items)
    model_items[0]["title"] = "南京南站→上海虹桥站（G888）"
    model_items[0]["time_slot"] = "09:15-10:20"
    model_items[0]["duration_min"] = 65
    model_items[0]["tips"] = "G888次，二等座 ¥99/人。"
    model_items[1]["title"] = "上海虹桥站→南京南站（G889）"
    model_items[1]["time_slot"] = "18:15-19:20"
    model_items[1]["duration_min"] = 65
    model_items[1]["tips"] = "G889次，二等座 ¥98/人。"

    resolved = candidate_state.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items", "value": model_items}],
    })

    repaired_items = resolved["days"][0]["items"]
    assert repaired_items[0]["title"] == "南京南站→上海虹桥站"
    assert repaired_items[0]["time_slot"] == "10:29-11:31"
    assert repaired_items[0]["duration_min"] == 62
    assert repaired_items[0]["tips"] == "乘坐G455次，二等座，票价 ¥153/人。"
    assert repaired_items[0]["fixed_time"] is True
    assert repaired_items[0]["source"] == {
        "kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-out"
    }
    assert repaired_items[0]["custom_note"] == "preserve outbound metadata"
    assert repaired_items[1]["title"] == "上海虹桥站→南京南站"
    assert repaired_items[1]["time_slot"] == "19:55-20:56"
    assert repaired_items[1]["duration_min"] == 61
    assert repaired_items[1]["tips"] == "乘坐G7176次，二等座，票价 ¥162/人。"
    assert repaired_items[1]["source"]["evidence_id"] == "rail-back"
    assert repaired_items[1]["custom_note"] == "preserve inbound metadata"
    assert repaired_items[2] == original_items[2]
    assert resolved["days"][1] == original_day_two
    assert resolved["transport"] == payload["transport"]


def _saved_suzhou_mixed_parent():
    fixture_path = (
        Path(__file__).resolve().parents[2]
        / "tests/fixtures/suzhou_rail_binding.json"
    )
    return json.loads(fixture_path.read_text(encoding="utf-8"))


def test_saved_suzhou_mixed_parent_promotes_each_nested_train_from_its_own_result():
    from agent.itinerary.schedule import split_reverse_rail_steps
    from agent.schemas import Itinerary

    fixture = _saved_suzhou_mixed_parent()
    raw = {"answer": "保存的苏州回放", **fixture["original"]}
    itinerary = Itinerary.model_validate(raw)

    split_reverse_rail_steps(itinerary, messages=fixture["rail_messages"])

    assert len(itinerary.transport) == 2
    outbound, returning = itinerary.transport
    assert (outbound.from_name, outbound.to_name) == ("上海松江", "苏州南")
    assert outbound.departure_window == "06:38-06:53"
    assert outbound.duration_min == 15
    assert outbound.fare_cny == 15
    assert outbound.source.evidence_id == "research_02d1be0d70a8"
    assert "G19" not in outbound.summary
    assert all("G19" not in step.instruction for step in outbound.route_steps)
    assert (returning.from_name, returning.to_name) == ("苏州北", "上海虹桥")
    assert returning.departure_window == "18:10-18:32"
    assert returning.duration_min == 22
    assert returning.fare_cny == 44
    assert returning.source.evidence_id == "research_4f7feec23667"


def test_saved_suzhou_nested_train_is_not_split_when_its_result_is_not_unique():
    from agent.itinerary.schedule import split_reverse_rail_steps
    from agent.schemas import Itinerary

    fixture = _saved_suzhou_mixed_parent()
    duplicate = deepcopy(next(
        message for message in fixture["rail_messages"]
        if message.get("role") == "tool"
        and message.get("tool_call_id") == "research_4f7feec23667"
    ))
    fixture["rail_messages"].append(duplicate)
    raw = {"answer": "保存的苏州回放", **fixture["original"]}
    itinerary = Itinerary.model_validate(raw)
    original_parent = itinerary.transport[0].model_dump(mode="json")

    split_reverse_rail_steps(itinerary, messages=fixture["rail_messages"])

    assert len(itinerary.transport) == 1
    assert itinerary.transport[0].model_dump(mode="json") == original_parent


def test_saved_suzhou_reverse_candidate_without_matching_day_does_not_gain_evidence():
    fixture = _saved_suzhou_mixed_parent()
    fixture["original"]["request_summary"]["end_date"] = "2026-10-29"
    fixture["rail_messages"] = [
        message for message in fixture["rail_messages"]
        if message.get("tool_call_id") != "research_02d1be0d70a8"
        and not any(
            call.get("id") == "research_02d1be0d70a8"
            for call in message.get("tool_calls") or []
        )
    ]
    return_call = next(
        call
        for message in fixture["rail_messages"]
        for call in message.get("tool_calls") or []
        if call.get("id") == "research_4f7feec23667"
    )
    args = json.loads(return_call["function"]["arguments"])
    args["date"] = "2026-10-29"
    return_call["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
    return_result = next(
        message for message in fixture["rail_messages"]
        if message.get("role") == "tool"
        and message.get("tool_call_id") == "research_4f7feec23667"
    )
    envelope = json.loads(return_result["content"])
    candidates = json.loads(envelope["data"])
    for candidate in candidates:
        candidate["start_date"] = "2026-10-29"
        candidate["arrive_date"] = "2026-10-29"
    envelope["data"] = json.dumps(candidates, ensure_ascii=False)
    return_result["content"] = json.dumps(envelope, ensure_ascii=False)

    from agent.itinerary.schedule import split_reverse_rail_steps
    from agent.schemas import Itinerary

    raw = {"answer": "保存的苏州回放", **fixture["original"]}
    itinerary = Itinerary.model_validate(raw)
    original_parent = itinerary.transport[0].model_dump(mode="json")

    split_reverse_rail_steps(itinerary, messages=fixture["rail_messages"])

    assert len(itinerary.transport) == 1
    assert itinerary.transport[0].model_dump(mode="json") == original_parent


def _explicit_endpoint_rail_case(title="抵达上海虹桥站"):
    candidate = {
        "date": "2026-10-01", "from_station": "南京南站", "to_station": "上海虹桥站",
        "train_code": "G455", "seat": "二等座", "fare_cny_per_person": 153,
        "departure_time": "10:29", "arrival_time": "11:31", "duration_min": 62,
        "evidence_id": "rail-endpoint",
    }
    payload = {
        "answer": "行程", "request_summary": {
            "origin": "南京", "destination": "上海", "travelers": 2,
            "start_date": "2026-10-01", "end_date": "2026-10-01",
        },
        "transport": [{
            "mode": "train", "from_name": "南京南站", "to_name": "上海虹桥站",
            "duration_min": 62, "fare_cny": 153, "day_index": 0,
            "departure_window": "10:29-11:31", "summary": "G455 二等座 10:29-11:31 ¥153/人",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-endpoint"},
        }],
        "days": [{"date": "2026-10-01", "items": [{
            "title": title, "kind": "transport", "time_slot": "08:00-10:00",
            "duration_min": 120, "fixed_time": True, "tips": "预留出站时间。",
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        }]}],
    }
    messages = [
        tool_call("rail-endpoint", "rail__get-tickets", {
            "date": "2026-10-01", "fromStation": "南京", "toStation": "上海",
        }),
        {"role": "tool", "tool_call_id": "rail-endpoint", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [{
                "start_date": "2026-10-01", "from_station": "南京南", "to_station": "上海虹桥",
                "start_train_code": "G455", "start_time": "10:29", "arrive_time": "11:31",
                "lishi": "01:02", "prices": [{"seat_name": "二等座", "price": 153, "num": "有"}],
            }],
        }, ensure_ascii=False)},
    ]
    return payload, messages, candidate


def _same_day_rail_feedback_case():
    payload, messages, candidate = _explicit_endpoint_rail_case(
        "南京南站→上海虹桥站（G455）"
    )
    payload["days"][0]["items"][0]["tips"] = "乘坐G455次二等座，票价153元/人。"
    returning = deepcopy(payload["transport"][0])
    returning.update(
        from_name="上海虹桥站", to_name="南京南站", duration_min=61, fare_cny=162,
        departure_window="19:55-20:56", summary="G7176 二等座 19:55-20:56 ¥162/人",
        source={"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-back"},
    )
    payload["transport"].append(returning)
    messages.extend([
        tool_call("rail-back", "rail__get-tickets", {
            "date": "2026-10-01", "fromStation": "上海", "toStation": "南京",
        }),
        {"role": "tool", "tool_call_id": "rail-back", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [{
                "start_date": "2026-10-01", "from_station": "上海虹桥", "to_station": "南京南",
                "start_train_code": "G7176", "start_time": "19:55", "arrive_time": "20:56",
                "lishi": "01:01", "prices": [{"seat_name": "二等座", "price": 162, "num": "有"}],
            }],
        }, ensure_ascii=False)},
    ])
    return payload, messages, candidate


def test_refreshed_rail_feedback_preserves_raw_route_identity_after_demotion():
    payload, messages, expected = _same_day_rail_feedback_case()
    state = AnswerCandidates()
    candidate_id = state.save("same-day-raw-identity", payload)

    rejection = _refresh_rail_repair_errors(
        {"candidate_id": candidate_id, "field_errors": [], "issues": []},
        candidates=state, messages=messages, render_answer=False,
    )

    error = next(error for error in rejection["field_errors"]
                 if error["path"] == "/days/0/items/0")
    assert error.get("verified_candidate") == expected
    state.restrict_repair(candidate_id, rejection["field_errors"])
    items = deepcopy(payload["days"][0]["items"])
    items[0].update(time_slot="08:00-10:29", duration_min=149)
    resolved = state.resolve({"candidate_id": candidate_id, "changes": [
        {"path": "/days/0/items", "value": items},
    ]})
    repaired = resolved["days"][0]["items"][0]
    assert repaired["time_slot"] == "10:29-11:31"
    assert repaired["duration_min"] == 62
    assert repaired["source"]["evidence_id"] == "rail-endpoint"
    assert resolved["transport"] == payload["transport"]


@pytest.mark.parametrize("mismatch", [
    "missing_raw", "date", "item_count", "unrelated_title", "source", "route",
])
def test_rail_feedback_does_not_recover_identity_from_unaligned_raw_items(mismatch):
    from agent.itinerary.pipeline import finalize_output

    payload, messages, _ = _same_day_rail_feedback_case()
    payload["days"][0]["items"].append({
        "kind": "meal", "title": "午餐", "time_slot": "13:00-14:00", "duration_min": 60,
        "source": {"kind": "inference"},
    })
    finalized, issues = finalize_output(payload, messages)
    assert finalized["days"][0]["items"][0]["title"] == "铁路交通待核验"
    raw = deepcopy(payload)
    if mismatch == "missing_raw":
        raw = None
    elif mismatch == "date":
        raw["days"][0]["date"] = "2026-10-02"
    elif mismatch == "item_count":
        raw["days"][0]["items"].pop()
    elif mismatch == "unrelated_title":
        raw["days"][0]["items"][1]["title"] = "晚餐"
    elif mismatch == "source":
        raw["days"][0]["items"][0]["source"] = {"kind": "inference"}
    elif mismatch == "route":
        raw["days"][0]["items"][0]["title"] = "南京南站→上海站（G455）"

    errors = _rail_evidence_repair_errors(
        issues, itinerary=finalized, messages=messages, raw_itinerary=raw,
    )

    error = next(error for error in errors if error["path"] == "/days/0/items/0")
    assert "verified_candidate" not in error


@pytest.mark.parametrize("title", ["抵达上海虹桥站", "到达上海虹桥站", "上海虹桥站到达", "南京南站出发"])
def test_explicit_endpoint_repair_normalizes_only_unique_verified_train(title):
    payload, messages, candidate = _explicit_endpoint_rail_case(title)
    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: days[0].items[0]"], itinerary=payload, messages=messages,
    )
    assert errors[0]["verified_candidate"] == candidate
    assert "verified_item_endpoint" in errors[0]
    state = AnswerCandidates()
    candidate_id = state.save("explicit-endpoint", payload)
    state.restrict_repair(candidate_id, errors)
    replacement = deepcopy(payload["days"][0]["items"])
    replacement[0].update(time_slot="08:00-10:29", duration_min=149, tips="G455 二等座，10:29发车，11:31到达。")
    resolved = state.resolve({"candidate_id": candidate_id, "changes": [
        {"path": "/days/0/items", "value": replacement},
    ]})
    item = resolved["days"][0]["items"][0]
    assert item["title"] == "南京南站→上海虹桥站"
    assert item["time_slot"] == "10:29-11:31"
    assert item["duration_min"] == 62
    assert item["source"]["evidence_id"] == "rail-endpoint"
    assert resolved["transport"] == payload["transport"]


def _paired_rail_endpoint_case():
    payload, messages, candidate = _explicit_endpoint_rail_case("南京南站出发")
    departure = payload["days"][0]["items"][0]
    departure.update(
        time_slot="08:00-10:29", duration_min=62, fixed_time=False,
        tips="乘坐G455次，二等座，票价153元/人。",
    )
    arrival = deepcopy(departure)
    arrival.update(title="上海虹桥站到达", time_slot="11:31-12:00", duration_min=29,
                   tips="抵达上海，结束行程。")
    payload["days"][0]["items"].extend([
        arrival,
        {"title": "外滩", "kind": "activity", "time_slot": "13:00-14:00",
         "duration_min": 60, "tips": "按照现场情况安排游览。", "source": {"kind": "inference"}},
    ])
    return payload, messages, candidate


def test_paired_rail_endpoints_offer_one_train_and_preserve_other_activities():
    from agent.itinerary.pipeline import finalize_output
    from agent.itinerary.validation import check_itinerary

    payload, messages, candidate = _paired_rail_endpoint_case()
    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: days[0].items[0]", "rail_fact_unverified: days[0].items[1]"],
        itinerary=payload, messages=messages, raw_itinerary=payload,
    )
    suggestions = [change for error in errors for change in error.get("suggested_changes", [])]
    assert len(suggestions) == 1
    assert suggestions[0]["path"] == "/days/0/items"

    state = AnswerCandidates()
    candidate_id = state.save("paired-endpoints", payload)
    state.restrict_repair(candidate_id, errors)
    revised = state.resolve({"candidate_id": candidate_id, "changes": suggestions})
    items = revised["days"][0]["items"]
    assert [item["time_slot"] for item in items] == ["08:00-10:29", "10:29-11:31", "11:31-12:00", "13:00-14:00"]
    rail_items = [item for item in items if (item.get("source") or {}).get("tool") == "rail__get-tickets"]
    assert len(rail_items) == 1
    assert rail_items[0]["source"]["evidence_id"] == candidate["evidence_id"]
    assert rail_items[0]["duration_min"] == candidate["duration_min"]
    assert items[0]["source"]["kind"] == items[2]["source"]["kind"] == "inference"
    assert items[-1] == payload["days"][0]["items"][-1]
    finalized, issues = finalize_output(revised, messages)
    assert not any(issue.startswith("rail_fact_unverified: days") for issue in issues)
    assert not any(error.get("code") == "time_overlap" for error in check_itinerary(finalized)["field_errors"])


@pytest.mark.parametrize("conflict", ["fixed", "boundary", "code", "fare", "duplicate", "source"])
def test_paired_rail_endpoint_suggestion_rejects_conflicting_or_ambiguous_data(conflict):
    payload, messages, _ = _paired_rail_endpoint_case()
    departure, arrival = payload["days"][0]["items"][:2]
    if conflict == "fixed":
        departure["fixed_time"] = True
    elif conflict == "boundary":
        departure["time_slot"] = "08:00-10:20"
    elif conflict == "code":
        arrival["tips"] = "乘坐G999次，二等座，票价153元/人。"
    elif conflict == "fare":
        arrival["tips"] = "乘坐G455次，二等座，票价199元/人。"
    elif conflict == "duplicate":
        payload["days"][0]["items"].insert(1, deepcopy(departure))
    else:
        arrival["source"]["evidence_id"] = "other-source"
    issues = [f"rail_fact_unverified: days[0].items[{index}]" for index in range(3 if conflict == "duplicate" else 2)]
    errors = _rail_evidence_repair_errors(issues, itinerary=payload, messages=messages, raw_itinerary=payload)
    assert all(not error.get("suggested_changes") for error in errors)


@pytest.mark.parametrize("mismatch", [
    "city", "substring", "generic", "wrong_station", "wrong_direction", "wrong_code",
    "wrong_evidence", "wrong_date", "duplicate_parent", "duplicate_item", "fake_parent",
])
def test_explicit_endpoint_feedback_rejects_ambiguous_or_conflicting_identity(mismatch):
    payload, messages, _ = _explicit_endpoint_rail_case()
    item = payload["days"][0]["items"][0]
    if mismatch in {"city", "substring", "generic", "wrong_station", "wrong_direction"}:
        item["title"] = {
            "city": "抵达上海", "substring": "抵达虹桥站", "generic": "铁路行程",
            "wrong_station": "抵达上海站", "wrong_direction": "上海虹桥站出发",
        }[mismatch]
    elif mismatch == "wrong_code":
        item["tips"] = "乘坐G999次。"
    elif mismatch == "wrong_evidence":
        item["source"]["evidence_id"] = "another-source"
    elif mismatch == "wrong_date":
        payload["days"][0]["date"] = "2026-10-02"
    elif mismatch == "duplicate_parent":
        payload["transport"].append(deepcopy(payload["transport"][0]))
    elif mismatch == "duplicate_item":
        payload["days"][0]["items"].append(deepcopy(item))
    elif mismatch == "fake_parent":
        payload["transport"][0]["source"]["evidence_id"] = "fake"
    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: days[0].items[0]"], itinerary=payload, messages=messages,
    )
    assert "verified_item_endpoint" not in errors[0]


def test_verified_rail_repair_skips_duplicate_same_direction_items():
    candidate = {
        "date": "2026-10-01", "from_station": "南京南站",
        "to_station": "上海虹桥站", "train_code": "G455", "seat": "二等座",
        "fare_cny_per_person": 153, "departure_time": "10:29",
        "arrival_time": "11:31", "duration_min": 62, "evidence_id": "rail-1",
    }
    first = {
        "kind": "transport", "title": "南京南站→上海虹桥站（G999）",
        "time_slot": "09:00-10:00", "duration_min": 60, "tips": "旧车次",
        "fixed_time": False,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "old-1"},
    }
    second = {**deepcopy(first), "title": "南京南站→上海虹桥站（G998）"}
    payload = {"days": [{"date": "2026-10-01", "items": [first, second]}]}
    candidates = AnswerCandidates()
    candidate_id = candidates.save("duplicate-direction", payload)
    candidates.restrict_repair(candidate_id, [{
        "code": "rail_evidence_mismatch", "path": "/days/0/items/0",
        "verified_candidate": candidate,
    }])

    resolved = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items/0/tips", "value": "修订说明"}],
    })

    assert resolved["days"][0]["items"][0]["title"] == first["title"]
    assert resolved["days"][0]["items"][0]["time_slot"] == first["time_slot"]
    assert resolved["days"][0]["items"][0]["source"] == first["source"]
    assert resolved["days"][0]["items"][1] == second


@pytest.mark.parametrize(
    ("title", "source", "verified_candidate"),
    [
        (
            "铁路交通待核验",
            {"kind": "knowledge", "tool": None, "evidence_id": None},
            {
                "date": "2026-10-01", "from_station": "南京南站",
                "to_station": "上海虹桥站", "train_code": "G455", "seat": "二等座",
                "fare_cny_per_person": 153, "departure_time": "10:29",
                "arrival_time": "11:31", "duration_min": 62, "evidence_id": "rail-1",
            },
        ),
        (
            "苏州南站→南京南站",
            {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "old"},
            {
                "date": "2026-10-01", "from_station": "南京南站",
                "to_station": "上海虹桥站", "train_code": "G455", "seat": "二等座",
                "fare_cny_per_person": 153, "departure_time": "10:29",
                "arrival_time": "11:31", "duration_min": 62, "evidence_id": "rail-1",
            },
        ),
        (
            "南京南站→上海虹桥站",
            {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "old"},
            None,
        ),
        (
            "南京南站→上海虹桥站",
            {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "old"},
            {
                "date": "2026-10-01", "from_station": "南京南站",
                "to_station": "上海虹桥站", "train_code": "G455", "seat": "二等座",
                "fare_cny_per_person": 153, "departure_time": "10:29",
                "arrival_time": "11:31", "duration_min": 62,
            },
        ),
    ],
)
def test_rail_repair_does_not_upgrade_downgraded_or_ambiguous_items(
    title, source, verified_candidate
):
    item = {
        "kind": "transport", "title": title, "time_slot": "09:00-10:00",
        "duration_min": 60, "tips": "原有说明", "fixed_time": False,
        "source": deepcopy(source),
    }
    payload = {"days": [{"date": "2026-10-01", "items": [item]}]}
    candidate_state = AnswerCandidates()
    candidate_id = candidate_state.save("safe-repair", payload)
    error = {"code": "rail_evidence_mismatch", "path": "/days/0/items"}
    if verified_candidate is not None:
        error["verified_candidate"] = verified_candidate
    candidate_state.restrict_repair(candidate_id, [error])

    resolved = candidate_state.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items/0/tips", "value": "模型修订说明"}],
    })

    repaired = resolved["days"][0]["items"][0]
    assert repaired["title"] == title
    assert repaired["time_slot"] == "09:00-10:00"
    assert repaired["duration_min"] == 60
    assert repaired["tips"] == "模型修订说明"
    assert repaired["fixed_time"] is False
    assert repaired["source"] == source


def test_rejected_duplicate_keeps_current_verified_rail_repair_context(sample_itinerary):
    itinerary = deepcopy(sample_itinerary)
    itinerary["request_summary"].update(
        origin="南京", destination="上海", start_date="2026-10-01", end_date="2026-10-02"
    )
    itinerary["days"][0]["date"] = "2026-10-01"
    return_day = deepcopy(itinerary["days"][0])
    return_day["date"] = "2026-10-02"
    itinerary["days"].append(return_day)

    def rail_leg(from_name, to_name, code, time_window, duration, fare, evidence_id):
        return {
            "mode": "rail", "from_name": from_name, "to_name": to_name,
            "duration_min": duration, "fare_cny": fare,
            "summary": f"{code}次，{time_window}，二等座{fare}元/人。",
            "route_steps": [{
                "mode": "rail", "from_name": from_name, "to_name": to_name,
                "route_name": code, "time_window": time_window,
                "duration_min": duration, "fare_cny": fare,
                "instruction": f"乘坐{code}次二等座，票价{fare}元/人。",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": evidence_id},
            }],
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": evidence_id},
        }

    itinerary["transport"] = [
        rail_leg("南京南站", "上海虹桥站", "G455", "10:29-11:31", 62, 153, "rail-out"),
        rail_leg("上海虹桥站", "南京南站", "G7176", "19:55-20:56", 61, 153, "rail-back"),
    ]
    for day_index, (code, evidence_id, window) in enumerate([
        ("G999", "rail-out", "09:00-10:00"),
        ("G998", "rail-back", "18:00-19:00"),
    ]):
        itinerary["days"][day_index]["items"].insert(0, {
            "time_slot": window, "title": f"乘坐{code}次铁路", "kind": "transport",
            "duration_min": 60,
            "tips": f"{code}次二等座153元/人。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": evidence_id},
        })

    candidates_data = [
        {"start_date": "2026-10-01", "start_train_code": "G455", "start_time": "10:29",
         "arrive_time": "11:31", "lishi": "01:02", "from_station": "南京南",
         "to_station": "上海虹桥", "prices": [{"seat_name": "二等座", "price": 153, "num": "有"}]},
        {"start_date": "2026-10-02", "start_train_code": "G7176", "start_time": "19:55",
         "arrive_time": "20:56", "lishi": "01:01", "from_station": "上海虹桥",
         "to_station": "南京南", "prices": [{"seat_name": "二等座", "price": 153, "num": "有"}]},
    ]
    messages = [
        {"role": "user", "content": "2026年10月1日至2日南京到上海往返，乘坐二等座。"},
    ]
    for evidence_id, date, origin, destination, candidate in [
        ("rail-out", "2026-10-01", "南京", "上海", candidates_data[0]),
        ("rail-back", "2026-10-02", "上海", "南京", candidates_data[1]),
    ]:
        messages.extend([
            tool_call(evidence_id, "rail__get-tickets", {
                "fromStation": origin, "toStation": destination, "date": date,
            }),
            {"role": "tool", "tool_call_id": evidence_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": [candidate],
            }, ensure_ascii=False)},
        ])

    state = AnswerCandidates()
    candidate_id = state.save("revision", itinerary)
    rejection = _refresh_rail_repair_errors(
        {
            "candidate_id": candidate_id,
            "field_errors": [{
                "code": "duplicate_activity", "path": "/days/1/items/1/title",
                "suggested_changes": [{"path": "/days/1/items/1", "value": {"title": "休息"}}],
            }],
            "issues": ["duplicate_activity: days[1].items[1]"],
        },
        candidates=state,
        messages=messages,
        render_answer=False,
    )

    repair = RepairState()
    repair.rejected(rejection)
    state.restrict_repair(repair.candidate_id, repair.errors)
    task = state.repair_task(candidate_id)
    rail_errors = [error for error in repair.errors if error["code"] == "rail_evidence_mismatch"]
    assert {error["verified_candidate"]["train_code"] for error in rail_errors} == {"G455", "G7176"}
    assert {error["path"] for error in repair.errors if error["code"] == "rail_evidence_mismatch"} == {
        "/days/0/items/0", "/days/1/items/0",
    }
    assert any(error.get("code") == "duplicate_activity" for error in repair.errors)
    assert all("verified_candidate" in error for error in rail_errors)
    assert "/days/0/items" in task["allowed_paths"]
    assert "/days/1/items" in task["allowed_paths"]


def test_local_travel_cutoff_preserves_research_budget_before_finalization(monkeypatch):
    monkeypatch.setattr(settings, "ollama_research_timeout_s", 240)
    monkeypatch.setattr(settings, "ollama_finalization_reserve_s", 150)
    plan = TaskPlan(
        goal="深圳到大理旅行",
        steps=[
            PlanStep(id="route", goal="核验市内路线", capability="route"),
            PlanStep(id="weather", goal="查询天气", capability="weather"),
        ],
    )

    expired, force_final = _local_travel_cutoff(
        provider_name="ollama",
        repairing=False,
        plan=plan,
        local_ready=False,
        elapsed_ms=39_000,
        remaining_s=500,
    )
    assert not expired and not force_final

    expired, force_final = _local_travel_cutoff(
        provider_name="ollama",
        repairing=False,
        plan=plan,
        local_ready=False,
        elapsed_ms=240_000,
        remaining_s=120,
    )
    assert expired and force_final

    expired, force_final = _local_travel_cutoff(
        provider_name="ollama",
        repairing=False,
        plan=plan,
        local_ready=False,
        elapsed_ms=20_000,
        remaining_s=150,
    )
    assert expired and force_final


def test_bounded_local_research_does_not_loop_on_remaining_poi_steps():
    plan = TaskPlan(goal="苏州当天往返", constraints={"researched_tools": ["rail__get-tickets", "open_meteo__weather_forecast", "rednote__search_notes"]}, steps=[
        PlanStep(id="weather", goal="天气", capability="weather", status=StepStatus.done),
        PlanStep(id="poi", goal="景点坐标", capability="poi"),
        PlanStep(id="route", goal="景点接驳", capability="route"),
    ])
    options = {"provider_name": "ollama", "repairing": False, "plan": plan,
               "local_ready": False, "elapsed_ms": 40_000, "remaining_s": 500}
    assert _local_travel_cutoff(**options) == (True, True)
    plan.steps[0].status = StepStatus.pending
    assert _local_travel_cutoff(**options) == (False, False)


@pytest.mark.asyncio
async def test_selected_origin_single_destination_uses_rules(fake_llm_factory):
    query = (
        "出发地：广东省 / 深圳市\n\n想去厦门玩3天，请规划每天安排与交通，日期人数未定。"
    )
    llm = fake_llm_factory([])
    result = await generate_plan(
        query,
        parse_intent(query),
        llm,
        "fake",
        available_capabilities={"geo", "search", "rail", "route", "weather"},
    )
    assert result.strategy == "rules" and llm.calls == []
    assert {item.capability for item in result.plan.steps} == {
        "geo",
        "search",
        "rail",
        "route",
        "weather",
    }
    assert result.plan.constraints.get("start_date") is None
    assert result.plan.constraints.get("weather_sample_date")
    deferred = result.plan.defer_missing_dates()
    assert {item.capability for item in deferred} == {"rail"}
    assert next(item for item in result.plan.steps if item.capability == "weather").status == StepStatus.pending


def test_deferred_rail_and_weather_release_route_dependency_without_claiming_success():
    plan = TaskPlan(
        goal="厦门",
        steps=[
            PlanStep(id="s1", goal="攻略", capability="search", status=StepStatus.done),
            PlanStep(id="s2", goal="铁路", capability="rail"),
            PlanStep(
                id="s3", goal="市内路线", capability="route", depends_on=["s1", "s2"]
            ),
            PlanStep(id="s4", goal="天气", capability="weather"),
        ],
    )
    assert {step.id for step in plan.defer_missing_dates()} == {"s2", "s4"}
    assert [step.id for step in plan.ready_steps()] == ["s3"]
    assert _should_block_submit(plan, set())
    plan.mark("s3", StepStatus.done)
    assert not _should_block_submit(plan, set(), unconfirmed=["日期还没确定"])
    assert plan.steps[1].attempts == 0 and plan.steps[1].status == StepStatus.deferred
    assert plan.defer_missing_dates() == []


def test_known_date_keeps_rail_and_weather_pending():
    plan = TaskPlan(
        goal="厦门",
        constraints={"start_date": "2026-10-20"},
        steps=[
            PlanStep(id="r", goal="铁路", capability="rail"),
            PlanStep(id="w", goal="天气", capability="weather"),
        ],
    )
    assert plan.defer_missing_dates() == []
    assert _should_block_submit(plan, set(), unconfirmed=["日期未定"])


def test_weather_reference_date_does_not_substitute_for_a_rail_departure_date():
    plan = TaskPlan(
        goal="厦门",
        constraints={"weather_sample_date": "2026-10-20"},
        steps=[
            PlanStep(id="r", goal="铁路", capability="rail"),
            PlanStep(id="w", goal="天气参考", capability="weather"),
        ],
    )

    deferred = plan.defer_missing_dates()
    assert [item.id for item in deferred] == ["r"]
    assert plan.steps[0].status == StepStatus.deferred
    assert plan.steps[1].status == StepStatus.pending


@pytest.mark.asyncio
async def test_final_submission_covers_local_validation_step_without_extra_model_call(
    tmp_path, fake_llm_factory
):
    from agent.runtime.orchestrator import _run_tool_calls

    plan = TaskPlan(
        goal="厦门",
        steps=[PlanStep(id="check", goal="本地完整校验", capability="validate")],
    )
    assert not _should_block_submit(plan, set())
    trace = Trace(trace_dir=str(tmp_path))
    result = await _run_tool_calls(
        tool_call("submit", "local__submit_answer", valid_itinerary())["tool_calls"],
        registry(),
        trace,
        1,
        RunGuard(),
        plan=plan,
    )
    trace.close()
    assert json.loads(result[0]["content"])["data"]["accepted"] is True
    assert plan.steps[0].status == StepStatus.done


@pytest.mark.asyncio
async def test_unknown_dates_submit_once_with_automatic_disclosures(
    tmp_path, fake_llm_factory
):
    provider = StubProvider(
        [
            spec("test__search", "search"),
            spec("test__geo", "geo"),
            spec("test__route", "route"),
            spec("test__rail", "rail"),
            spec("test__weather", "weather"),
        ],
        lambda _spec, _args: {"verified": True},
    )
    draft = valid_itinerary()
    draft["request_summary"]["destination"] = "厦门"
    draft["unconfirmed"] = ["日期和人数未定。"]
    llm = fake_llm_factory(
        [
            (
                plan_message(
                    [
                        {"id": "s1", "goal": "攻略", "capability": "search"},
                        {"id": "s2", "goal": "班次", "capability": "rail"},
                        {
                            "id": "s3",
                            "goal": "路线",
                            "capability": "route",
                            "depends_on": ["s1", "s2"],
                        },
                        {"id": "s4", "goal": "天气", "capability": "weather"},
                    ]
                ),
                None,
            ),
            (
                calls(
                    ("search", "test__search", {}),
                    ("route", "test__route", {}),
                    ("weather", "test__weather", {}),
                ),
                None,
            ),
            (tool_call("submit", "local__submit_answer", draft), None),
        ]
    )
    result = await run_agent(
        "请规划厦门，出行日期尚未确定",
        llm=llm,
        registry=registry(provider),
        trace=Trace(trace_dir=str(tmp_path)),
    )
    assert result["status"] == "submitted" and len(llm.calls) == 3
    assert {name for name, _args in provider.calls} == {
        "test__search",
        "test__route",
        "test__weather",
    }
    assert any("s2：日期未定" in note for note in result["itinerary"]["unconfirmed"])
    assert any("天气参考日期为" in note for note in result["itinerary"]["unconfirmed"])
    assert (
        next(step for step in result["plan"]["steps"] if step["id"] == "s4")["status"]
        == "done"
    )
    assert (
        next(step for step in result["plan"]["steps"] if step["id"] == "s3")["status"]
        == "done"
    )


def test_explicit_date_does_not_reappend_weather_sample_caveat():
    plan = TaskPlan(
        goal="规划杭州",
        constraints={
            "start_date": "2026-10-26",
            "weather_sample_date": "2026-10-24",
        },
    )
    payload = {"unconfirmed": []}

    _merge_plan_unconfirmed(payload, plan)

    assert payload["unconfirmed"] == []


@pytest.mark.asyncio
async def test_unknown_dates_block_guessed_date_tool_calls(tmp_path):
    from agent.runtime.orchestrator import _run_tool_calls

    provider = StubProvider(
        [spec("test__weather", "weather", required=["date"])],
        lambda _spec, _args: {"verified": True},
    )
    plan = TaskPlan(
        goal="厦门", steps=[PlanStep(id="w", goal="逐日天气", capability="weather")]
    )
    plan.defer_missing_dates()
    trace = Trace(trace_dir=str(tmp_path))
    result = await _run_tool_calls(
        tool_call("guess", "test__weather", {"date": "2026-10-20"})["tool_calls"],
        registry(provider),
        trace,
        1,
        RunGuard(),
        plan=plan,
    )
    trace.close()
    assert provider.calls == []
    assert json.loads(result[0]["content"])["error"]["code"] == "DATE_REQUIRED"


@pytest.mark.asyncio
async def test_weather_tool_call_accepts_only_planned_reference_date(tmp_path):
    from agent.runtime.orchestrator import _run_tool_calls

    provider = StubProvider(
        [spec("test__weather", "weather", required=["date"])],
        lambda _spec, _args: {"verified": True},
    )
    plan = TaskPlan(
        goal="厦门",
        constraints={"weather_sample_date": "2026-10-20"},
        steps=[PlanStep(id="w", goal="查询参考日天气", capability="weather")],
    )
    trace = Trace(trace_dir=str(tmp_path))
    result = await _run_tool_calls(
        tool_call("weather", "test__weather", {"date": "1999-01-01"})["tool_calls"],
        registry(provider),
        trace,
        1,
        RunGuard(),
        plan=plan,
    )
    trace.close()

    assert len(provider.calls) == 1
    assert provider.calls[0][1] == {"date": "2026-10-20"}
    assert json.loads(result[0]["content"])["ok"] is True


@pytest.mark.parametrize("known_date", [False, True])
def test_open_meteo_explicit_dates_exclude_relative_day_options(known_date):
    from types import SimpleNamespace

    from agent.runtime.orchestrator import _bind_weather_reference_date

    weather = SimpleNamespace(namespace="open_meteo", parameters={"properties": {
        "start_date": {}, "end_date": {}, "forecast_days": {}, "past_days": {},
    }})
    constraints = {"start_date": "2026-10-20"} if known_date else {"weather_sample_date": "2026-10-20"}
    plan = TaskPlan(goal="天气", constraints=constraints)
    args = {"start_date": "2026-10-20", "end_date": "2026-10-20", "forecast_days": 3, "past_days": 1}
    bound = _bind_weather_reference_date(weather, args, plan)
    assert bound == {"start_date": "2026-10-20", "end_date": "2026-10-20"}
    assert args["forecast_days"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["dates", "duration", "budget", "source"])
async def test_submit_and_draft_check_have_identical_rules(sample_itinerary, fault):
    draft = deepcopy(sample_itinerary)
    if fault == "dates":
        draft["request_summary"]["start_date"] = "2026-10-20"
        draft["days"][0]["date"] = "第1天"
    elif fault == "duration":
        draft["days"][0]["items"][0]["duration_min"] = 721
    elif fault == "budget":
        draft["request_summary"]["budget_cny"] = 100
        draft["budget_estimate"] = {
            "total_cny": 120,
            "breakdown": [{"item": "交通", "amount_cny": 110}],
        }
    else:
        draft["transport"][0]["source"] = {"confidence": "0.9,"}
    checked = await validate_itinerary(**draft)
    submitted = await submit_answer(**draft)
    if fault == "budget":
        assert checked["valid"] is True and submitted["accepted"] is True
        assert submitted["itinerary"]["budget_estimate"]["total_cny"] == 110
        assert any(warning["code"] == "budget_exceeded" for warning in checked["warnings"])
        return
    assert checked["valid"] is False and submitted["accepted"] is False
    assert checked["issues"] == submitted["issues"]
    if fault == "source":
        assert {issue["path"] for issue in submitted["field_errors"]} == {
            "/transport/0/source/kind",
            "/transport/0/source/confidence",
        }


@pytest.mark.asyncio
async def test_revise_only_failed_fields_then_accept_without_regenerating(
    sample_itinerary, tmp_path, fake_llm_factory
):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["destination"] = "厦门"
    draft["transport"][0]["source"] = {"confidence": "0.9,"}

    class RevisingLLM(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if self.calls:
                task = json.loads(
                    next(
                        message["content"].split("\n", 1)[1]
                        for message in reversed(messages)
                        if message.get("role") == "user"
                        and message.get("content", "").startswith("【局部修正任务】\n")
                    )
                )
                self.script.append(
                    (
                        tool_call(
                            "patch",
                            "local__revise_answer",
                            {
                                "candidate_id": task["candidate_id"],
                                "changes": [
                                    {
                                        "path": "/transport/0/source/kind",
                                        "value": "inference",
                                    },
                                    {
                                        "path": "/transport/0/source/confidence",
                                        "value": 0.9,
                                    },
                                ],
                            },
                        ),
                        None,
                    )
                )
            return await super().complete(messages, tools, **kwargs)

    llm = RevisingLLM([(tool_call("full", "local__submit_answer", draft), None)])
    result = await run_agent(
        "厦门旅行规划",
        registry=registry(),
        llm=llm,
        enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )
    _assert_failed_final_validation(result, "map_coverage:")
    assert len(llm.calls) == 2
    assert result["itinerary"]["request_summary"]["destination"] == "厦门"
    assert result["itinerary"]["transport"][0]["source"]["kind"] == "inference"
    assert result["itinerary"]["answer"].startswith("行程草稿未通过核验：厦门")
    from agent.schemas import DayItem

    assert result["itinerary"]["days"][0]["items"] == [
        DayItem.model_validate(item).model_dump(mode="json")
        for item in sample_itinerary["days"][0]["items"]
    ]
    assert "local__validate_itinerary" not in {
        item["function"]["name"] for item in llm.request_options[0]["tools"]
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("local_without_dates", [False, True])
async def test_requested_place_is_repaired_in_the_real_submission_loop(
    sample_itinerary, tmp_path, fake_llm_factory, local_without_dates
):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["origin"] = None
    draft["transport"] = []
    draft["days"][0]["items"][0]["title"] = "北山街（孤山路入口）"
    draft["days"][0]["items"][0]["duration_min"] = 60

    class PlaceRepairLLM(fake_llm_factory):
        name = "ollama" if local_without_dates else "fake"

        async def complete_streamed(self, *args, defer_submit_generation=False, **kwargs):
            return await super().complete_streamed(*args, **kwargs)

        async def complete(self, messages, tools=None, **kwargs):
            if local_without_dates and not self.calls:
                assert all(tool["function"]["name"] != "local__revise_answer" for tool in tools)
            if self.calls:
                assert {tool["function"]["name"] for tool in tools} == {"local__revise_answer"}
                task = next(
                    json.loads(message["content"].split("\n", 1)[1])
                    for message in reversed(messages)
                    if message.get("role") == "user"
                    and message.get("content", "").startswith("【局部修正任务】\n")
                )
                assert "/days/0/items/0/duration_min" in task["allowed_paths"]
                assert any(error.get("path") == "/days/0/items/0/duration_min"
                           for error in task["field_errors"])
                assert not any(error.get("code") == "requested_place_missing"
                               for error in task["field_errors"])
                self.script.append((tool_call("place-repair", "local__revise_answer", {
                    "candidate_id": task["candidate_id"],
                    "changes": [{"path": "/days/0/items/0/duration_min", "value": 120}],
                }), None))
            return await super().complete(messages, tools, **kwargs)

    llm = PlaceRepairLLM([(tool_call("draft", "local__submit_answer", draft), None)])
    result = await run_agent(
        "杭州旅行，想去孤山，不爬山" if local_without_dates else "杭州一日游，想去孤山，不爬山",
        registry=registry(_single_place_geocoder("孤山公园", "杭州")), llm=llm, enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )
    assert result["status"] == "submitted"
    assert len(llm.calls) == (1 if local_without_dates else 2)
    assert any(place["name"] == "孤山公园" for place in result["itinerary"]["map_places"])
    assert any("孤山" in item["title"] for item in result["itinerary"]["days"][0]["items"])
    assert not any(issue.startswith("request_mismatch: place:") for issue in result["issues"])
    assert not any(note.startswith("请求景点缺失：") for note in result["itinerary"]["unconfirmed"])
    events = replay(result["trace_path"])
    first_submit = next(
        event for event in events
        if event.get("event") == "tool_result"
        and event.get("name") == "local__submit_answer"
    )
    assert first_submit["error_code"] == "ITINERARY_INVALID"


def test_missing_named_place_gets_a_pending_placeholder_after_model_omits_it(
    sample_itinerary,
):
    """A successful array replacement must not silently drop the requested sight."""
    from agent.itinerary.validation import time_range

    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"] = [{
        **draft["days"][0]["items"][0],
        "title": "西湖",
        "time_slot": "09:00-11:00",
        "duration_min": 120,
        "geo": None,
        "place_ids": [],
        "source": {"kind": "inference", "tool": None, "evidence_id": None},
    }]
    candidates = AnswerCandidates()
    candidate_id = candidates.save("missing-place", draft)
    candidates.restrict_repair(candidate_id, [{
        "code": "requested_place_missing",
        "path": "/days/0/items",
        "expected": "孤山",
    }])

    resolved = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items", "value": draft["days"][0]["items"]}],
    }, query="杭州一日游，想去西湖和孤山")

    items = resolved["days"][0]["items"]
    gushan = next(item for item in items if item["title"] == "孤山")
    assert gushan["geo"] is None
    assert gushan["place_ids"] == []
    assert gushan["source"] == {
        "kind": "inference",
        "tool": None,
        "evidence_id": None,
        "note": "为保留用户指定地点而插入的待核验占位活动。",
    }
    assert any(note.startswith("待核验：用户指定地点“孤山”") for note in resolved["unconfirmed"])
    intervals = [time_range(item["time_slot"]) for item in items]
    assert all(interval is not None for interval in intervals)
    assert all(
        left[1] <= right[0] or right[1] <= left[0]
        for index, left in enumerate(intervals)
        for right in intervals[index + 1:]
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("two_round_repair_budget")
async def test_daily_sight_count_rejects_unfilled_rest_after_map_repair(
    sample_itinerary, tmp_path, fake_llm_factory, monkeypatch
):
    from agent.runtime import orchestrator

    map_drafts = []
    complete_map = orchestrator._complete_itinerary_map

    async def record_map(draft, *args, **kwargs):
        map_drafts.append(deepcopy(draft))
        return await complete_map(draft, *args, **kwargs)

    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", record_map)
    query = (
        "2026年10月26日至27日，从杭州东站出发，2名成人预算3000元的杭州两日游，"
        "每天只安排2至3个景点，必须去西湖和孤山。"
    )
    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(
        origin="杭州东站",
        destination="杭州",
        start_date="2026-10-26",
        end_date="2026-10-27",
        travelers=2,
        budget_cny=3000,
    )
    draft["budget_estimate"] = {
        "total_cny": 3000,
        "breakdown": [
            {"item": "住宿估算", "amount_cny": 1800},
            {"item": "餐饮与交通估算", "amount_cny": 1200},
        ],
    }
    west_lake = deepcopy(sample_itinerary["days"][0]["items"][0])
    west_lake.update(time_slot="09:00-11:00", title="西湖", duration_min=120)
    gushan = deepcopy(west_lake)
    gushan.update(time_slot="14:00-16:00", title="孤山", duration_min=120)
    first_day = deepcopy(sample_itinerary["days"][0])
    lunch = {"title": "午餐", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60,
             "tips": "就近用餐。", "source": {"kind": "inference"}}
    first_day.update(date="2026-10-26", items=[west_lake, gushan, deepcopy(lunch)])
    second_day = deepcopy(first_day)
    second_day.update(date="2026-10-27", items=[deepcopy(west_lake), deepcopy(gushan), deepcopy(lunch)])
    draft["days"] = [first_day, second_day]

    def rest_item(item):
        value = deepcopy(item)
        value.update(
            title="自由活动/休息",
            kind="rest",
            fixed_time=False,
            tips="按体力灵活休息。",
            geo=None,
            place_ids=[],
            source={"kind": "inference"},
        )
        return value

    class DailySightRepairLLM(fake_llm_factory):
        def __init__(self, script):
            super().__init__(script)
            self.repair_tasks = []

        async def complete(self, messages, tools=None, **kwargs):
            if self.calls:
                task = next(
                    json.loads(message["content"].split("\n", 1)[1])
                    for message in reversed(messages)
                    if message.get("role") == "user"
                    and message.get("content", "").startswith("【局部修正任务】\n")
                )
                self.repair_tasks.append(task)
                if len(self.repair_tasks) == 1:
                    changes = [
                        {
                            "path": f"/days/1/items/{index}",
                            "value": rest_item(item),
                        }
                        for index, item in enumerate(second_day["items"])
                        if item.get("kind") != "meal"
                    ]
                else:
                    daily_error = next(
                        error for error in task["field_errors"]
                        if error.get("code") == "daily_sight_count"
                    )
                    changes = []
                    for index, suggestion in enumerate(
                        daily_error["suggested_changes"]
                    ):
                        value = deepcopy(suggestion["value"])
                        value.update(
                            title=["断桥残雪", "雷峰塔景区"][index],
                            tips="按开放时段游览，具体点位待定位核验。",
                            source={
                                "kind": "inference",
                                "tool": None,
                                "note": "新地点尚待地图核验。",
                            },
                        )
                        changes.append({
                            "path": suggestion["path"], "value": value,
                        })
                self.script.append((tool_call(
                    f"daily-sight-repair-{len(self.repair_tasks)}",
                    "local__revise_answer",
                    {"candidate_id": task["candidate_id"], "changes": changes},
                ), None))
            return await super().complete(messages, tools, **kwargs)

    llm = DailySightRepairLLM([
        (tool_call("daily-sight-draft", "local__submit_answer", draft), None),
    ])
    result = await run_agent(
        query,
        registry=registry(),
        llm=llm,
        enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )

    _assert_failed_final_validation(result, "map_coverage:")
    _assert_local_transfers_remain_self_arranged(result["itinerary"])
    assert len(llm.calls) == 3
    assert len(llm.repair_tasks) == 2
    assert any(
        error.get("code") == "daily_sight_count"
        for error in llm.repair_tasks[1]["field_errors"]
    )
    daily_error = next(
        error for error in llm.repair_tasks[1]["field_errors"]
        if error.get("code") == "daily_sight_count"
    )
    assert any(path.startswith("/days/1/items") for path in llm.repair_tasks[1]["allowed_paths"])
    assert len(daily_error["suggested_changes"]) == 2
    events = replay(result["trace_path"])
    revise_results = [
        event for event in events
        if event.get("event") == "tool_result"
        and event.get("name") == "local__revise_answer"
    ]
    assert revise_results[0]["error_code"] is None
    assert [item["kind"] for item in map_drafts[0]["days"][1]["items"]] == ["rest", "rest", "meal"]
    assert any(
        "重复活动不能改成休息" in guidance
        for guidance in llm.repair_tasks[1].get("repair_guidance", [])
    )
    assert [item["title"] for item in result["itinerary"]["days"][1]["items"]] == [
        "断桥残雪", "雷峰塔景区", "午餐",
    ]


def test_duplicate_sight_suggestions_preserve_daily_minimum_and_clear_place_evidence(
    sample_itinerary,
):
    from agent.itinerary.validation import check_itinerary

    query = "杭州两日游，每天至少安排2个景点，必须去西湖和孤山。"
    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(
        origin="上海", destination="杭州", start_date="2026-10-26", end_date="2026-10-27"
    )
    west_lake = deepcopy(draft["days"][0]["items"][0])
    west_lake.update(
        kind="attraction", title="西湖景区入口", time_slot="09:00-11:00", duration_min=120
    )
    gushan = deepcopy(west_lake)
    gushan.update(title="孤山公园", time_slot="14:00-16:00")
    first_day = deepcopy(draft["days"][0])
    first_day.update(date="2026-10-26", items=[west_lake, gushan])
    second_day = deepcopy(first_day)
    second_day.update(
        date="2026-10-27", items=[deepcopy(west_lake), deepcopy(gushan)]
    )
    draft["days"] = [first_day, second_day]

    checked = check_itinerary(draft, query=query)
    duplicate_errors = [
        error for error in checked["field_errors"]
        if error.get("code") == "duplicate_activity"
    ]

    assert len(duplicate_errors) == 2
    for error in duplicate_errors:
        change = error["suggested_changes"][0]
        assert change["path"].startswith("/days/1/items/")
        replacement = change["value"]
        assert replacement["kind"] == west_lake["kind"]
        assert replacement["time_slot"] in {"09:00-11:00", "14:00-16:00"}
        assert replacement.get("geo") is None
        assert replacement.get("place_ids", []) == []
        assert replacement["source"]["kind"] == "inference"
        assert "景点" in change["reason"] and "核验" in change["reason"]


@pytest.mark.parametrize(
    ("intent", "route_failure"),
    [
        ("ordinary", False), ("ordinary", True), ("repeat", False),
        ("day_specific", False), ("date_specific", False),
        ("postcheck_rejected", False),
    ],
)
@pytest.mark.asyncio
@pytest.mark.usefixtures("two_round_repair_budget")
async def test_exhausted_duplicate_repair_uses_only_fresh_safe_rest_suggestion(
    intent, route_failure, sample_itinerary, tmp_path, fake_llm_factory, monkeypatch
):
    # Initial rejection plus two unchanged repair reports reaches this bound.
    monkeypatch.setattr(settings, "ollama_repair_no_progress_rounds", 3)
    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(origin=None, destination="上海",
                                     start_date="2026-10-24", end_date="2026-10-25")
    # This fixture tests duplicate visits and safe rest fallback within the city.
    draft["transport"] = []
    draft["budget_estimate"] = {
        "total_cny": 1000,
        "breakdown": [{"item": "交通与住宿估算", "amount_cny": 1000}],
    }
    draft["days"][0]["date"] = "2026-10-24"
    draft["days"][0]["items"][0]["title"] = "外滩夜景"
    next_day = deepcopy(draft["days"][0])
    next_day["date"] = "2026-10-25"
    next_day["items"][0]["title"] = "豫园游览"
    next_day["items"].append({
        **deepcopy(next_day["items"][0]), "title": "上海博物馆", "time_slot": "14:00-16:00",
    })
    draft["days"].append(next_day)
    revised_items = deepcopy(draft["days"][0]["items"])
    revised_items[0]["title"] = "外滩游览"
    revised_items.append({
        **deepcopy(revised_items[0]),
        "time_slot": "13:00-15:00",
        "title": "豫园游览",
        "tips": "游览豫园。",
    })
    # Seed the duplicate in the draft: title-only repair must not add an
    # unauthorized activity through a parent-array replacement.
    draft["days"][0]["items"].append(deepcopy(revised_items[-1]))
    lunch = {"title": "午餐", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60,
             "tips": "就近用餐。", "source": {"kind": "inference"}}
    for day in draft["days"]:
        day["items"].append(deepcopy(lunch))
    repair_tasks = []

    class StuckDuplicateLLM(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if self.calls:
                task = next(
                    json.loads(message["content"].split("\n", 1)[1])
                    for message in reversed(messages)
                    if message.get("role") == "user"
                    and message.get("content", "").startswith("【局部修正任务】\n")
                )
                repair_tasks.append(task)
                expected_codes = {"duplicate_activity"}
                if intent == "postcheck_rejected":
                    expected_codes.add("rail_evidence_mismatch")
                if len(self.calls) == 1:
                    # 多地点标题已在提交入口被确定性拆分，第一轮只剩重复活动待修。
                    assert {error["code"] for error in task["field_errors"]} == expected_codes
                    changes = [{"path": "/days/0/items", "value": revised_items}]
                else:
                    assert {error["code"] for error in task["field_errors"]} == {"revision_invalid"}
                    assert {error["code"] for error in task["retained_candidate_errors"]} == expected_codes
                    assert task["allowed_paths"] == ["/days/1/items/0"]
                    item = deepcopy(task["fields"]["/days/1/items/0"])
                    item["tips"] = "已再次核对安排。"
                    changes = [{"path": "/days/1/items/0", "value": item}]
                self.script.append((tool_call(
                    f"duplicate-revision-{len(self.calls)}", "local__revise_answer",
                    {"candidate_id": task["candidate_id"], "changes": changes},
                ), None))
            return await super().complete(messages, tools, **kwargs)

    query = "目的地上海，2026-10-24至2026-10-25，两天。"
    if intent in {"repeat", "day_specific", "date_specific"}:
        query += "想去豫园。"
    if intent == "repeat":
        query += "第一天和第二天都去豫园。"
    elif intent == "day_specific":
        query += "第二天安排豫园。"
    elif intent == "date_specific":
        query += "2026年10月25日游览豫园。"
    from agent.maps.enrichment import complete_map_evidence
    from agent.runtime import orchestrator

    if intent == "postcheck_rejected":
        monkeypatch.setattr(
            orchestrator,
            "_rail_evidence_repair_errors",
            lambda _issues, **_kwargs: [{"code": "rail_evidence_mismatch"}],
        )

    map_calls = []

    async def complete_map_with_stub(raw, messages, _registry, _trace, _guard, _step):
        async def execute(calls):
            results = []
            for call in calls:
                name = call["function"]["name"]
                args = json.loads(call["function"]["arguments"])
                map_calls.append((name, args))
                if name == "data__amap_geocode":
                    address = args["address"]
                    lng, lat = (121.4900, 31.2400) if address == "外滩" else (121.5000, 31.2300)
                    data = [{
                        "id": f"poi-{address}",
                        "name": address,
                        "formatted_address": f"上海市黄浦区{address}",
                        "location": f"{lng},{lat}",
                        "level": "兴趣点",
                        "type": "风景名胜;风景名胜;景区",
                    }]
                    envelope = {"ok": True, "tool": name, "data": data}
                elif route_failure:
                    envelope = {
                        "ok": False,
                        "tool": name,
                        "error": {"code": "FIXTURE_ROUTE_UNAVAILABLE", "message": "offline fixture"},
                    }
                else:
                    envelope = {
                        "ok": True,
                        "tool": name,
                        "data": {"mode": args["mode"], "routes": [{
                            "duration_s": 600, "distance_m": 1800, "fare_cny": 5,
                        }]},
                    }
                results.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(envelope, ensure_ascii=False),
                })
            return results

        return await complete_map_evidence(raw, messages, execute, timeout_s=3)

    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", complete_map_with_stub)
    geocoder = StubProvider(
        [
            spec("data__amap_geocode", "geo", required=["address", "city"]),
            spec("data__amap_route", "route", required=["origin", "destination", "mode", "city"]),
        ],
        lambda _tool, _args: {},
    )
    llm = StuckDuplicateLLM([
        (tool_call("shanghai-draft", "local__submit_answer", draft), None),
    ])
    result = await run_agent(
        query, registry=registry(geocoder), llm=llm, enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )

    if intent in {"repeat", "day_specific", "date_specific"}:
        assert len(llm.calls) == 1
        assert repair_tasks == []
        assert result["status"] == "submitted"
        assert sum(
            "豫园" in item["title"]
            for day in result["itinerary"]["days"] for item in day["items"]
        ) == 2
        return
    assert len(llm.calls) == 3
    assert len(repair_tasks) == 2
    if intent == "postcheck_rejected":
        assert result["status"] != "submitted"
        assert map_calls
        rejected = next(
            event
            for event in replay(result["trace_path"])
            if event.get("code") == "DUPLICATE_ACTIVITY_DEMOTION_POSTCHECK"
        )
        assert rejected["event"] == "guard_trigger"
        assert rejected["kind"] == "repair"
        assert rejected["errors"] == []
        assert isinstance(rejected["issue_count"], int)
    else:
        # 多地点标题已在提交入口拆好，不再需要靠 ambiguous 修复链路触发地图补全；
        # 这里只断言用户可见的最终结果。
        assert result["status"] == "submitted"
        all_titles = [
            item["title"]
            for day in result["itinerary"]["days"]
            for item in day["items"]
        ]
        assert any("外滩" in title for title in all_titles)
        assert sum("豫园" in title for title in all_titles) == 1
        assert result["itinerary"]["days"][1]["items"][0]["title"] == "自由活动/休息"
        places = result["itinerary"]["map_places"]
        assert any("外滩" in place["name"] for place in places)
        assert any("豫园" in place["name"] for place in places)
        assert any(name == "data__amap_geocode" for name, _ in map_calls)
        assert any(name == "data__amap_route" for name, _ in map_calls)
        local_coverage = [
            leg for leg in result["itinerary"]["transport_coverage"]
            if leg["kind"] == "local"
        ]
        assert local_coverage
        if route_failure:
            _assert_local_transfers_remain_self_arranged(result["itinerary"])
            assert any("步行路线未能核验" in note for note in result["itinerary"]["unconfirmed"])
            final = next(event for event in reversed(replay(result["trace_path"]))
                         if event["event"] == "output_validated")
            assert final["evidence_status"] == "pending"
        else:
            assert all(leg["status"] == "verified" for leg in local_coverage)


@pytest.mark.asyncio
@pytest.mark.usefixtures("two_round_repair_budget")
async def test_unresolved_rail_revision_uses_safe_partial_downgrade(
    sample_itinerary, tmp_path, fake_llm_factory
):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["destination"] = "苏州"
    draft["transport"][0]["alternatives"] = [{
        "mode": "高铁", "from_name": "苏州南站", "to_name": "上海松江站",
        "route_name": "G8364", "time_window": "18:19-18:33", "duration_min": 14,
        "fare_cny": 24, "instruction": "G8364次二等座24元/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]

    class RepeatingInvalidRailLLM(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if not self.calls:
                return await super().complete(messages, tools, **kwargs)
            repair_task = next(
                json.loads(message["content"].split("\n", 1)[1])
                for message in reversed(messages)
                if message.get("role") == "user"
                and message.get("content", "").startswith("【局部修正任务】\n")
            )
            path = next(
                path for path in repair_task["fields"]
                if path.startswith("/transport/0/alternatives")
            )
            value = deepcopy(repair_task["fields"][path])
            if isinstance(value, list):
                value[0]["route_name"] = None
            else:
                value["route_name"] = None
            self.script.append((tool_call(
                f"rail-revision-{len(self.calls)}", "local__revise_answer",
                {"candidate_id": repair_task["candidate_id"], "changes": [{
                    "path": path, "value": value,
                }]},
            ), None))
            return await super().complete(messages, tools, **kwargs)

    llm = RepeatingInvalidRailLLM([
        (tool_call("rail-draft", "local__submit_answer", draft), None),
    ])
    result = await run_agent(
        "苏州当天往返，核验去返程铁路",
        registry=registry(), llm=llm, enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )

    _assert_failed_final_validation(result, "rail_fact_unverified:")
    assert len(llm.calls) == 2
    alternative = result["itinerary"]["transport"][0]["alternatives"][0]
    assert alternative["source"]["kind"] == "knowledge"
    assert alternative["route_name"] is None
    assert alternative["fare_cny"] is None
    assert any("铁路车次" in note and "铁路费用仅为待确认估算" in note for note in result["itinerary"]["unconfirmed"])


@pytest.mark.asyncio
async def test_loop_repair_limit_returns_rail_downgrade_as_partial(
    sample_itinerary, tmp_path, fake_llm_factory, monkeypatch
):
    monkeypatch.setattr(settings, "max_replans", 0)
    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["destination"] = "苏州"
    draft["transport"][0]["alternatives"] = [{
        "mode": "高铁", "from_name": "苏州南站", "to_name": "上海松江站",
        "route_name": "G8364", "time_window": "18:19-18:33", "duration_min": 14,
        "fare_cny": 24, "instruction": "G8364次二等座24元/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }, {
        "mode": "高铁", "from_name": "苏州南站", "to_name": "上海松江站",
        "route_name": "G8399", "time_window": "20:00-21:00", "duration_min": 60,
        "fare_cny": 30, "instruction": "G8399次二等座30元/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]

    class StopAfterRepairLimitLLM(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if len(self.calls) == 1:
                task = next(
                    json.loads(message["content"].split("\n", 1)[1])
                    for message in reversed(messages)
                    if message.get("role") == "user"
                    and message.get("content", "").startswith("【局部修正任务】\n")
                )
                path = next(
                    path for path in task["fields"]
                    if path.startswith("/transport/0/alternatives")
                )
                alternative = deepcopy(task["fields"][path])
                unconfirmed_step = alternative[0] if isinstance(alternative, list) else alternative
                unconfirmed_step.update(
                    route_name=None,
                    time_window=None,
                    duration_min=None,
                    fare_cny=None,
                    instruction="车次与票价仍待核验。",
                    source={"kind": "knowledge", "tool": None, "evidence_id": None},
                )
                self.script.append((tool_call(
                    "first-rail-revision", "local__revise_answer",
                    {"candidate_id": task["candidate_id"], "changes": [{
                        "path": path, "value": alternative,
                    }]},
                ), None))
            elif len(self.calls) == 2:
                self.script.append(({"role": "assistant", "content": ""}, None))
            return await super().complete(messages, tools, **kwargs)

    llm = StopAfterRepairLimitLLM([
        (tool_call("rail-draft", "local__submit_answer", draft), None),
    ])
    result = await run_agent(
        "苏州当天往返，核验去返程铁路",
        registry=registry(), llm=llm, enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )

    _assert_failed_final_validation(result, "rail_fact_unverified:")
    assert len(llm.calls) == 3
    events = replay(result["trace_path"])
    assert events[-1]["event"] == "run_end"
    assert events[-1]["repair_attempts"] == 2
    alternatives = result["itinerary"]["transport"][0]["alternatives"]
    assert alternatives[0]["source"]["kind"] == "knowledge"
    assert alternatives[0]["route_name"] is None
    assert alternatives[0]["fare_cny"] is None
    assert alternatives[1]["source"]["kind"] == "knowledge"
    assert alternatives[1]["route_name"] is None
    assert alternatives[1]["fare_cny"] is None
    assert any(issue.startswith("rail_fact_unverified:") for issue in result["issues"])
    assert any("铁路车次" in note and "铁路费用仅为待确认估算" in note for note in result["itinerary"]["unconfirmed"])

    from scripts.evaluation.evaluate_travel_prompts import quality_report

    quality = quality_report(
        result,
        {"origin": "苏州", "destination": "上海", "start_date": "2026-10-01", "tools": ["rail__"]},
        events,
    )
    assert quality["classification"] == "failed"


@pytest.mark.parametrize(
    ("revision_kind", "overlong_day", "requested_duration"),
    [
        ("empty", False, False),
        ("unchanged", False, False),
        ("empty", True, False),
        ("unchanged", True, False),
        ("empty", True, True),
    ],
)
@pytest.mark.asyncio
@pytest.mark.usefixtures("two_round_repair_budget")
async def test_exhausted_no_progress_rail_repairs_downgrade_last_valid_candidate(
    revision_kind, overlong_day, requested_duration, sample_itinerary, tmp_path,
    fake_llm_factory,
):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["destination"] = "苏州"
    draft["transport"][0]["alternatives"] = [{
        "mode": "高铁", "from_name": "苏州南站", "to_name": "上海松江站",
        "route_name": "G8364", "time_window": "18:19-18:33", "duration_min": 14,
        "fare_cny": 24, "instruction": "G8364次二等座24元/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    draft["days"][0]["items"].append({
        "time_slot": "07:10-08:13",
        "title": "南京南出发",
        "kind": "transport",
        "duration_min": 63,
        "fixed_time": True,
        "tips": "乘坐G7175次，二等座162元/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    })
    if overlong_day:
        draft["days"][0]["items"][0]["time_slot"] = "09:30-23:30"
        draft["days"][0]["items"][0]["duration_min"] = 840
        draft["days"][0]["items"][0]["tips"] += "可选游览。"
    query = "苏州当天往返，核验去返程铁路"
    if requested_duration:
        query += "，西湖至少停留十一小时"

    class NoProgressRailLLM(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if self.calls:
                repair_task = next(
                    json.loads(message["content"].split("\n", 1)[1])
                    for message in reversed(messages)
                    if message.get("role") == "user"
                    and message.get("content", "").startswith("【局部修正任务】\n")
                )
                changes = []
                if revision_kind == "unchanged":
                    path = next(
                        path for path in repair_task["fields"]
                        if path.startswith("/transport/0/alternatives")
                    )
                    changes = [{"path": path, "value": deepcopy(repair_task["fields"][path])}]
                self.script.append((tool_call(
                    f"no-progress-{len(self.calls)}", "local__revise_answer",
                    {"candidate_id": repair_task["candidate_id"], "changes": changes},
                ), None))
            return await super().complete(messages, tools, **kwargs)

    llm = NoProgressRailLLM([
        (tool_call("rail-draft", "local__submit_answer", draft), None),
    ])
    result = await run_agent(
        query,
        registry=registry(), llm=llm, enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )

    assert len(llm.calls) == 3
    if requested_duration:
        assert result["status"] == "failed"
        assert result["itinerary"]
        return

    _assert_failed_final_validation(result, "rail_fact_unverified:")
    alternative = result["itinerary"]["transport"][0]["alternatives"][0]
    assert alternative["source"]["kind"] == "knowledge"
    assert alternative["route_name"] is None
    assert alternative["fare_cny"] is None
    assert any("铁路车次" in note and "铁路费用仅为待确认估算" in note for note in result["itinerary"]["unconfirmed"])
    day_rail = result["itinerary"]["days"][0]["items"][1]
    assert day_rail["source"]["kind"] == "knowledge"
    assert day_rail["title"] == "铁路交通待核验"
    assert day_rail["time_slot"] == "07:10-08:13"
    assert day_rail["fixed_time"] is False
    assert any(issue.startswith("rail_fact_unverified: days[0].items[1]") for issue in result["issues"])
    assert any("仅为暂定排程窗口" in note for note in result["itinerary"]["unconfirmed"])
    if overlong_day:
        from agent.itinerary.validation import check_itinerary

        assert result["itinerary"]["days"][0]["items"][0]["time_slot"] == "09:30-20:27"
        assert check_itinerary(result["itinerary"], query=query)["valid"]

    from scripts.evaluation.evaluate_travel_prompts import quality_report

    quality = quality_report(
        result,
        {"origin": "苏州", "destination": "上海", "start_date": "2026-10-01", "tools": ["rail__"]},
        replay(result["trace_path"]),
    )
    assert quality["classification"] == "failed"


def test_same_sentence_requested_duration_with_a_long_gap_blocks_safe_shortening(
    sample_itinerary,
):
    sample_itinerary["days"][0]["items"][0]["time_slot"] = "09:30-23:30"
    sample_itinerary["days"][0]["items"][0]["duration_min"] = 840
    query = (
        "西湖安排从容一些，结合天气、休息与景区内动线，并考虑同行者体力和步行偏好，"
        "至少停留十一小时"
    )

    shortened = _shorten_day_overages_from_suggestions(
        sample_itinerary, query=query
    )

    assert shortened is None


@pytest.mark.parametrize(
    ("expression", "expected_minutes"),
    [
        ("半小时", 30),
        ("半个小时", 30),
        ("一个半小时", 90),
        ("一小时半", 90),
        ("两小时", 120),
        ("一天", 1440),
        ("一整天", 1440),
        ("一天半", 2160),
        ("一刻钟", 15),
    ],
)
def test_explicit_chinese_durations_parse_to_minutes(expression, expected_minutes):
    assert _parse_explicit_duration_minutes(expression) == expected_minutes


def test_latest_same_activity_duration_supersedes_earlier_turn(sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["title"] = "自由活动"
    sample_itinerary["days"][0]["items"][0]["time_slot"] = "09:30-23:30"
    sample_itinerary["days"][0]["items"][0]["duration_min"] = 840
    shortened = _shorten_day_overages_from_suggestions(
        sample_itinerary,
        query="杭州旅行规划，安排自由活动",
        messages=[
            {"role": "user", "content": "自由活动至少停留十三小时。"},
            {"role": "assistant", "content": "收到。"},
            {"role": "user", "content": "更正：自由活动停留半小时即可，取消十三小时要求。"},
        ],
    )

    assert shortened is not None
    assert shortened["days"][0]["items"][0]["time_slot"] == "09:30-21:30"


@pytest.mark.parametrize("duration", ["十三小时", "13小时", "七百八十分钟", "780分钟"])
def test_optional_fallback_still_preserves_latest_explicit_duration(sample_itinerary, duration):
    item = sample_itinerary["days"][0]["items"][0]
    item.update(title="自由活动", time_slot="09:30-23:30", duration_min=840)
    original = deepcopy(sample_itinerary)
    assert _shorten_day_overages_from_suggestions(
        sample_itinerary, query="杭州旅行安排自由活动",
        messages=[
            {"role": "user", "content": "自由活动停留半小时即可。"},
            {"role": "user", "content": f"更正：自由活动至少停留{duration}。"},
        ],
    ) is None
    assert sample_itinerary == original


@pytest.mark.asyncio
@pytest.mark.usefixtures("two_round_repair_budget")
async def test_two_invalid_repairs_only_demote_confirmed_duplicate_activity(
    sample_itinerary, tmp_path, fake_llm_factory
):
    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"].append({
        "time_slot": "14:00-15:00",
        "title": "断桥",
        "duration_min": 60,
        "tips": "湖边短暂停留。",
        "source": {"kind": "knowledge"},
    })
    second_day = deepcopy(draft["days"][0])
    second_day["date"] = "2026-10-02"
    draft["days"].append(second_day)
    second_day["items"].append({
        **deepcopy(second_day["items"][0]), "title": "雷峰塔", "time_slot": "16:00-18:00",
    })
    for day in draft["days"]:
        day["items"].append({"title": "午餐", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60,
                             "tips": "就近用餐，价格待确认。", "source": {"kind": "inference"}})
    draft["budget_estimate"] = {
        "total_cny": 1200,
        "breakdown": [{"item": "交通与游览估算", "amount_cny": 1200}],
    }

    class TwoInvalidDuplicateRepairsLLM(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if self.calls:
                repair_task = next(
                    json.loads(message["content"].split("\n", 1)[1])
                    for message in reversed(messages)
                    if message.get("role") == "user"
                    and message.get("content", "").startswith("【局部修正任务】\n")
                )
                if len(self.calls) == 1:
                    path = "/days/1/items/1"
                    value = deepcopy(repair_task["fields"][path])
                    value.update(
                        title="自由活动/休息",
                        kind="rest",
                        fixed_time=False,
                        tips="保留为机动休息时间。",
                        source={"kind": "inference"},
                    )
                else:
                    path = "/days/1/items/0"
                    value = deepcopy(repair_task["fields"][path])
                    value["tips"] = "按体力情况调整游览节奏。"
                self.script.append((tool_call(
                    f"invalid-duplicate-revision-{len(self.calls)}",
                    "local__revise_answer",
                    {"candidate_id": repair_task["candidate_id"], "changes": [{
                        "path": path,
                        "value": value,
                    }]},
                ), None))
            return await super().complete(messages, tools, **kwargs)

    llm = TwoInvalidDuplicateRepairsLLM([
        (tool_call("duplicate-draft", "local__submit_answer", draft), None),
    ])
    result = await run_agent(
        "杭州两日游，节奏轻松",
        registry=registry(), llm=llm, enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )

    events = replay(result["trace_path"])
    invalid_repairs = [
        event for event in events
        if event.get("event") == "tool_result"
        and event.get("name") == "local__revise_answer"
        and event.get("error_code") == "ITINERARY_INVALID"
    ]
    event_summary = [
        (event.get("event"), event.get("name"), event.get("error_code"), event.get("code"), event.get("status"))
        for event in events
        if event.get("event") in {"tool_result", "guard_trigger", "run_end"}
    ]
    assert len(invalid_repairs) == 2, event_summary
    assert result["status"] == "failed", {
        "status": result["status"], "issues": result.get("issues"), "events": event_summary,
    }
    _assert_failed_final_validation(result, "map_coverage:")
    _assert_local_transfers_remain_self_arranged(result["itinerary"])
    assert result["itinerary"] is not None
    assert events[-1]["repair_attempts"] == 2
    titles = [
        item["title"]
        for day in result["itinerary"]["days"]
        for item in day["items"]
    ]
    assert titles.count("西湖") == 1
    assert titles.count("断桥") == 1
    assert "自由活动/休息" in titles


@pytest.mark.asyncio
@pytest.mark.usefixtures("two_round_repair_budget")
async def test_two_invalid_repairs_do_not_downgrade_unknown_errors_or_missing_places(
    sample_itinerary, tmp_path, fake_llm_factory
):
    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"].extend([
        {
            "time_slot": "10:00-11:00",
            "title": "湖滨步道",
            "duration_min": 60,
            "tips": "沿湖短距离步行。",
            "source": {"kind": "knowledge"},
        },
        {
            "time_slot": "10:30-11:30",
            "title": "龙翔桥",
            "duration_min": 60,
            "tips": "在附近步行观察街区。",
            "source": {"kind": "knowledge"},
        },
    ])

    class TwoInvalidMissingPlaceRepairsLLM(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if self.calls:
                repair_task = next(
                    json.loads(message["content"].split("\n", 1)[1])
                    for message in reversed(messages)
                    if message.get("role") == "user"
                    and message.get("content", "").startswith("【局部修正任务】\n")
                )
                if len(self.calls) == 1:
                    path = "/days/0/items/1/time_slot"
                    value = "12:00-13:00"
                else:
                    path = "/days/0/items/2/title"
                    value = "龙翔桥周边街区活动"
                self.script.append((tool_call(
                    f"invalid-field-revision-{len(self.calls)}",
                    "local__revise_answer",
                    {"candidate_id": repair_task["candidate_id"], "changes": [{
                        "path": path,
                        "value": value,
                    }]},
                ), None))
            return await super().complete(messages, tools, **kwargs)

    llm = TwoInvalidMissingPlaceRepairsLLM([
        (tool_call("missing-place-draft", "local__submit_answer", draft), None),
    ])
    result = await run_agent(
        "杭州行程请安排西湖、断桥和雷峰塔",
        registry=registry(), llm=llm, enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )

    events = replay(result["trace_path"])
    invalid_repairs = [
        event for event in events
        if event.get("event") == "tool_result"
        and event.get("name") == "local__revise_answer"
        and event.get("error_code") == "ITINERARY_INVALID"
    ]
    event_summary = [
        (event.get("event"), event.get("name"), event.get("error_code"), event.get("code"), event.get("status"))
        for event in events
        if event.get("event") in {"tool_result", "guard_trigger", "run_end"}
    ]
    assert 0 <= len(invalid_repairs) <= 2, {
        "calls": len(llm.calls), "events": event_summary,
    }
    assert result["status"] in {"failed", "loop_detected"}
    assert result["itinerary"]
    assert 0 <= events[-1]["repair_attempts"] <= 2
    assert any(issue.startswith(("requested_place_missing:", "map_coverage:", "route_coverage:"))
               for issue in result["issues"])
    assert result["answer"]


@pytest.mark.parametrize("query,title", [
    ("杭州旅行", "湖滨夜景"),
    ("杭州旅行，必须去西湖", "西湖"),
    ("杭州旅行，必须去西湖", "西湖可选游览"),
])
def test_day_overage_fallback_cannot_bypass_optional_or_requested_place_protection(
    sample_itinerary, query, title,
):
    base = sample_itinerary["days"][0]["items"][0]
    sample_itinerary["days"][0]["items"] = [
        {**deepcopy(base), "title": "固定交通", "kind": "transport", "fixed_time": True,
         "time_slot": "08:00-19:00", "duration_min": 660},
        {**deepcopy(base), "title": title, "time_slot": "19:00-21:00", "duration_min": 120},
    ]
    original = deepcopy(sample_itinerary)
    assert _shorten_day_overages_from_suggestions(sample_itinerary, query=query) is None
    assert sample_itinerary == original


def test_safe_day_overage_fallback_applies_only_validator_suggested_flexible_cut(
    sample_itinerary,
):
    from agent.itinerary.validation import check_itinerary

    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(
        destination="杭州", start_date="2026-10-01", end_date="2026-10-02"
    )
    draft["budget_estimate"] = {
        "total_cny": 1000,
        "breakdown": [{"item": "行程估算", "amount_cny": 1000}],
    }
    draft["days"].append({
        "date": "2026-10-02",
        "weather": {"text": "待确认", "source": {"kind": "knowledge"}},
        "items": [
            {
                "time_slot": "08:00-12:30",
                "title": "灵隐寺",
                "kind": "attraction",
                "duration_min": 270,
                "tips": "按体力情况游览。",
                "source": {"kind": "knowledge"},
            },
            {
                "time_slot": "13:00-21:00",
                "title": "龙井村",
                "kind": "activity",
                "duration_min": 480,
                "tips": "可选游览，按预留时间调整。",
                "source": {"kind": "knowledge"},
            },
        ],
    })
    query = "杭州两日游，安排西湖和灵隐寺"
    before = check_itinerary(draft, query=query)
    assert {error["code"] for error in before["field_errors"]} == {"day_too_long"}

    shortened = _shorten_day_overages_from_suggestions(draft, query=query)

    assert shortened is not None
    assert shortened["days"][1]["items"][1]["time_slot"] == "13:00-20:30"
    assert shortened["days"][1]["items"][1]["duration_min"] == 450
    assert shortened["days"][1]["items"][1]["source"] == draft["days"][1]["items"][1]["source"]
    assert any("缩短30分钟" in note for note in shortened["unconfirmed"])
    assert check_itinerary(shortened, query=query)["valid"]


def test_safe_day_overage_fallback_rejects_locked_or_unsolved_schedule(
    sample_itinerary,
):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(
        destination="杭州", start_date="2026-10-01", end_date="2026-10-02"
    )
    draft["budget_estimate"] = {
        "total_cny": 1000,
        "breakdown": [{"item": "行程估算", "amount_cny": 1000}],
    }
    draft["days"].append({
        "date": "2026-10-02",
        "weather": {"text": "待确认", "source": {"kind": "knowledge"}},
        "items": [
            {
                "time_slot": "08:00-12:30",
                "title": "灵隐寺",
                "kind": "attraction",
                "duration_min": 270,
                "tips": "按体力情况游览。",
                "source": {"kind": "knowledge"},
            },
            {
                "time_slot": "13:00-21:00",
                "title": "预约活动",
                "kind": "activity",
                "duration_min": 480,
                "tips": "按预留时间游览。",
                "fixed_time": True,
                "source": {"kind": "knowledge"},
            },
        ],
    })

    assert _shorten_day_overages_from_suggestions(
        draft, query="杭州两日游，安排西湖和灵隐寺"
    ) is None


@pytest.mark.asyncio
async def test_duplicate_fallback_revalidates_day_limit_before_partial_delivery(
    sample_itinerary, tmp_path
):
    from agent.itinerary.validation import check_itinerary

    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(
        destination="杭州", start_date="2026-10-01", end_date="2026-10-02"
    )
    draft["budget_estimate"] = {
        "total_cny": 1000,
        "breakdown": [{"item": "行程估算", "amount_cny": 1000}],
    }
    draft["transport"] = [{
        "mode": "rail",
        "from_name": "杭州东站",
        "to_name": "南京南站",
        "summary": "G8001次，铁路信息待核验。",
        "alternatives": [{
            "mode": "rail",
            "from_name": "杭州东站",
            "to_name": "南京南站",
            "route_name": "G8001",
            "time_window": "18:00-20:00",
            "duration_min": 120,
            "fare_cny": 200,
            "instruction": "乘坐G8001次。",
            "source": {
                "kind": "tool",
                "tool": "rail__get-tickets",
                "evidence_id": "missing-rail-result",
            },
        }],
        "source": {"kind": "knowledge"},
    }]
    draft["days"].append({
        "date": "2026-10-02",
        "weather": {"text": "待确认", "source": {"kind": "knowledge"}},
        "items": [
            {
                "time_slot": "08:00-12:30",
                "title": "西湖",
                "kind": "attraction",
                "duration_min": 270,
                "tips": "按体力情况游览。",
                "source": {"kind": "knowledge"},
            },
            {
                "time_slot": "13:00-21:00",
                "title": "灵隐寺",
                "kind": "attraction",
                "duration_min": 480,
                "tips": "可选游览，按预留时间调整。",
                "source": {"kind": "knowledge"},
            },
        ],
    })
    query = "杭州两日游，节奏轻松"
    initial_errors = [
        *check_itinerary(draft, query=query)["field_errors"],
        {
            "code": "rail_evidence_mismatch",
            "path": "/transport/0/alternatives/0",
        },
    ]
    assert {error["code"] for error in initial_errors} == {
        "duplicate_activity", "day_too_long", "rail_evidence_mismatch"
    }

    class NoMapRegistry:
        def get(self, _name):
            return None

    trace = Trace(trace_dir=str(tmp_path))
    fallback = await _safe_duplicate_activity_downgrade(
        draft,
        query=query,
        messages=[],
        render_answer=True,
        prior_errors=initial_errors,
        registry=NoMapRegistry(),
        trace=trace,
        guard=RunGuard(),
        step=2,
    )

    assert fallback is not None, replay(trace.path)
    itinerary, issues = fallback
    assert itinerary["days"][1]["items"][0]["kind"] == "rest"
    assert itinerary["days"][1]["items"][1]["time_slot"] == "13:00-20:30"
    assert check_itinerary(itinerary, query=query)["valid"]
    assert any(
        issue.startswith("rail_fact_unverified: transport[0].alternatives[0]")
        for issue in issues
    )


def test_candidate_replacement_is_atomic_and_run_local(sample_itinerary):
    drafts = AnswerCandidates()
    candidate_id = drafts.save("call", sample_itinerary)
    with pytest.raises(ValueError):
        drafts.resolve(
            {
                "candidate_id": candidate_id,
                "changes": [
                    {"path": "/answer", "value": "replacement"},
                    {"path": "/transport/99/mode", "value": "walk"},
                ],
            }
        )
    assert drafts.payloads[candidate_id] == sample_itinerary
    with pytest.raises(ValueError):
        AnswerCandidates().resolve({"candidate_id": candidate_id, "changes": []})
    with pytest.raises(ValueError):
        drafts.resolve({"candidate_id": [], "changes": []})


def test_candidate_rejects_conflicting_transport_path_values_with_merge_guidance():
    drafts = AnswerCandidates()
    draft = {"transport": [{"from_name": "南京南", "to_name": "杭州东"}]}
    candidate_id = drafts.save("submit", draft)
    with pytest.raises(
        ValueError,
        match=r"不得用不同值重复写入路径 /transport/0.*一个最终条目.*完整对象 value.*零起始索引",
    ):
        drafts.resolve({
            "candidate_id": candidate_id,
            "changes": [
                {"path": "/transport/0", "value": {"from_name": "南京南", "to_name": "杭州东"}},
                {"path": "/transport/0", "value": {"from_name": "杭州东", "to_name": "南京南"}},
            ],
        })
    assert drafts.payloads[candidate_id] == draft


def test_candidate_ignores_identical_duplicate_repair_values():
    drafts = AnswerCandidates()
    draft = {"days": [{"items": [{"time_slot": "09:30-10:17"}]}]}
    candidate_id = drafts.save("submit", draft)
    value = "09:30-10:34"

    result = drafts.resolve({
        "candidate_id": candidate_id,
        "changes": [
            {"path": "/days/0/items/0/time_slot", "value": value},
            {"path": "/days/0/items/0/time_slot", "value": value},
        ],
    })

    assert result["days"][0]["items"][0]["time_slot"] == value
    assert drafts.payloads[candidate_id] == draft


@pytest.mark.parametrize("changes", [
    [],
    "unchanged",
])
def test_candidate_rejects_repair_with_no_effect(sample_itinerary, changes):
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", sample_itinerary)
    drafts.restrict_repair(candidate_id, [{"path": "/days/0/items/0/time_slot"}])

    if changes == "unchanged":
        changes = [{
            "path": "/days/0/items/0/time_slot",
            "value": sample_itinerary["days"][0]["items"][0]["time_slot"],
        }]
    with pytest.raises(ValueError, match="修订无进展"):
        drafts.resolve({"candidate_id": candidate_id, "changes": changes})


def test_candidate_rejects_normalized_same_title_revision_as_no_progress(
    sample_itinerary,
):
    from agent.itinerary.rendering import prepare_local_itinerary

    prepared = prepare_local_itinerary(deepcopy(sample_itinerary))
    replacement_items = deepcopy(prepared["days"][0]["items"])
    for item in replacement_items:
        item.pop("place_ids", None)
        item["source"].pop("confidence", None)
    revision = deepcopy(prepared)
    revision["days"][0]["items"] = replacement_items
    assert prepare_local_itinerary(revision) == prepared

    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", prepared)
    drafts.restrict_repair(candidate_id, [{"path": "/days/0/items"}])

    with pytest.raises(ValueError, match="修订无进展"):
        drafts.resolve({
            "candidate_id": candidate_id,
            "changes": [{"path": "/days/0/items", "value": replacement_items}],
        })


def test_candidate_allows_normalized_revision_with_real_field_change(
    sample_itinerary,
):
    from agent.itinerary.rendering import prepare_local_itinerary

    prepared = prepare_local_itinerary(deepcopy(sample_itinerary))
    replacement_items = deepcopy(prepared["days"][0]["items"])
    replacement_items[0]["title"] = "西湖湖滨"
    replacement_items[0].pop("place_ids", None)
    replacement_items[0]["source"].pop("confidence", None)

    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", prepared)
    drafts.restrict_repair(candidate_id, [{"path": "/days/0/items"}])

    resolved = drafts.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items", "value": replacement_items}],
    })

    assert resolved["days"][0]["items"][0]["title"] == "西湖湖滨"
    assert prepare_local_itinerary(resolved) != prepared


def test_repair_task_includes_affected_day_items_for_safe_activity_split(sample_itinerary):
    drafts = AnswerCandidates()
    draft = deepcopy(sample_itinerary)
    item = draft["days"][0]["items"][0]
    item.update(
        fixed_time=False,
        geo=None,
        place_ids=[],
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )
    candidate_id = drafts.save("draft", draft)
    drafts.restrict_repair(candidate_id, [{
        "code": "ambiguous_activity_place",
        "path": "/days/0/items/0/title",
    }])

    task = drafts.repair_task(candidate_id)

    assert task["context"]["/days/0/items"] == draft["days"][0]["items"]
    assert task["allowed_paths"] == ["/days/0/items/0/title"]
    with pytest.raises(ValueError, match="只能修改"):
        drafts.resolve({
            "candidate_id": candidate_id,
            "changes": [{"path": "/days/0/items", "value": []}],
        })


def test_ambiguous_activity_repair_prompt_explains_safe_split_and_alternatives(
    sample_itinerary,
):
    from agent.runtime.orchestrator import (
        ACTIVITY_LIST_REPAIR_INVARIANT_GUIDANCE,
        AMBIGUOUS_ACTIVITY_REPAIR_GUIDANCE,
        _append_repair_prompt,
    )

    candidates = AnswerCandidates()
    candidate_id = candidates.save("ambiguous-place", sample_itinerary)
    error = {
        "code": "ambiguous_activity_place",
        "path": "/days/0/items/0/title",
        "message": "一个活动含多个具体地点。",
    }
    candidates.restrict_repair(candidate_id, [error])
    repair = RepairState()
    repair.rejected({
        "candidate_id": candidate_id,
        "field_errors": [error],
        "issues": ["ambiguous_activity_place: days[0].items[0]"],
    })
    request_messages = []

    _append_repair_prompt(request_messages, repair, candidates, Trace())

    task = json.loads(request_messages[-1]["content"].split("\n", 1)[1])
    assert task["repair_guidance"] == [
        ACTIVITY_LIST_REPAIR_INVARIANT_GUIDANCE,
        AMBIGUOUS_ACTIVITY_REPAIR_GUIDANCE,
    ]
    assert "明确要求的每个地点都必须保留" in task["repair_guidance"][1]
    assert "备选且尚未选定" in task["repair_guidance"][1]
    assert "不得复制合并项的 geo、place_ids、evidence_id 或 tool 来源" in task["repair_guidance"][1]
    assert "只改这些活动项，不要整段重写活动数组" in task["repair_guidance"][0]


def test_repair_resolution_splits_simple_unverified_requested_places(sample_itinerary):
    from agent.itinerary.validation import check_itinerary

    draft = deepcopy(sample_itinerary)
    original = draft["days"][0]["items"][0]
    original.update(
        title="游览断桥与白堤",
        time_slot="09:30-11:30",
        duration_min=120,
        fixed_time=False,
        geo=None,
        place_ids=[],
        tips="原复合活动。",
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )
    item = deepcopy(original)
    item.update(
        title="游览西湖与断桥",
        tips="沿湖慢行后游览断桥。",
    )
    error = {
        "code": "ambiguous_activity_place",
        "path": "/days/0/items/0/title",
        "message": "活动标题包含多个地点。",
    }
    candidates = AnswerCandidates()
    candidate_id = candidates.save("ambiguous-inference-draft", draft)
    candidates.restrict_repair(candidate_id, [error])

    resolved = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items/0/title", "value": item["title"]}],
    })

    items = resolved["days"][0]["items"]
    assert [entry["title"] for entry in items] == ["游览西湖", "游览断桥"]
    assert [entry["time_slot"] for entry in items] == ["09:30-10:30", "10:30-11:30"]
    assert [entry["duration_min"] for entry in items] == [60, 60]
    assert all(entry["source"]["kind"] == "inference" for entry in items)
    assert all(entry["geo"] is None and entry["place_ids"] == [] for entry in items)
    assert all("evidence_id" not in entry["source"] or entry["source"]["evidence_id"] is None for entry in items)
    assert all(
        entry["tips"] == "按当天体力和现场指引安排游览；具体入口与接驳待核实。"
        for entry in items
    )
    checked = check_itinerary(resolved, query="想去西湖和断桥")
    assert not any(
        error["code"] in {"ambiguous_activity_place", "requested_place_missing"}
        for error in checked["field_errors"]
    )


def test_title_only_repair_splits_all_explicit_places_from_original_activity(sample_itinerary):
    from agent.planning.requests import missing_requested_places

    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["preferences"] = ["必去断桥残雪和白堤"]
    original = draft["days"][0]["items"][0]
    original.update(
        title="游览断桥残雪与白堤",
        time_slot="09:30-11:30",
        duration_min=120,
        fixed_time=False,
        geo=None,
        place_ids=[],
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )
    later_titles = [item["title"] for item in draft["days"][0]["items"][1:]]
    error = {
        "code": "ambiguous_activity_place",
        "path": "/days/0/items/0/title",
        "message": "活动标题包含多个地点。",
    }
    candidates = AnswerCandidates()
    candidate_id = candidates.save("explicit-composite-draft", draft)
    candidates.restrict_repair(candidate_id, [error])

    resolved = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items/0/title", "value": "游览断桥残雪"}],
    })

    items = resolved["days"][0]["items"]
    assert [item["title"] for item in items[:2]] == ["游览断桥残雪", "游览白堤"]
    assert [item["time_slot"] for item in items[:2]] == ["09:30-10:30", "10:30-11:30"]
    assert [item["duration_min"] for item in items[:2]] == [60, 60]
    assert all(item["source"]["kind"] == "inference" for item in items[:2])
    assert all(item["geo"] is None and item["place_ids"] == [] for item in items[:2])
    assert items[0]["title"] not in later_titles
    assert [item["title"] for item in items[2:]] == later_titles
    assert missing_requested_places("想去断桥残雪和白堤", resolved) == []


def test_repair_resolution_splits_explicit_parent_and_child_places(sample_itinerary):
    from agent.planning.requests import missing_requested_places

    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["preferences"] = ["必去西湖、断桥"]
    original = draft["days"][0]["items"][0]
    original.update(
        title="游览西湖与断桥残雪",
        time_slot="09:30-11:30",
        duration_min=120,
        fixed_time=False,
        geo=None,
        place_ids=[],
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )
    replacement = deepcopy(original)
    replacement.update(title="游览断桥残雪", tips="按开放时间安排游览。")
    error = {
        "code": "ambiguous_activity_place",
        "path": "/days/0/items/0/title",
        "message": "活动标题包含多个地点。",
    }
    candidates = AnswerCandidates()
    candidate_id = candidates.save("west-lake-parent-draft", draft)
    candidates.restrict_repair(candidate_id, [error])

    resolved = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items/0/title", "value": replacement["title"]}],
    })

    items = resolved["days"][0]["items"]
    assert [item["title"] for item in items[:2]] == [
        "游览西湖", "游览断桥残雪",
    ]
    assert [item["time_slot"] for item in items[:2]] == [
        "09:30-10:30", "10:30-11:30",
    ]
    assert missing_requested_places("想去西湖和断桥", resolved) == []


def test_second_place_repair_keeps_split_activities_detail_complete(sample_itinerary):
    from agent.itinerary.quality import detail_issues
    from agent.planning.requests import missing_requested_places
    from agent.schemas import Itinerary

    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["preferences"] = ["必须去西湖和断桥残雪"]
    original = draft["days"][0]["items"][0]
    original.update(
        title="游览断桥残雪与白堤",
        time_slot="09:30-12:30",
        duration_min=180,
        fixed_time=False,
        geo=None,
        place_ids=[],
        tips="断桥北入口入园，沿白堤向南行走。",
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )
    candidates = AnswerCandidates()
    candidate_id = candidates.save("repeated-requested-place-repair", draft)
    candidates.restrict_repair(candidate_id, [{
        "code": "ambiguous_activity_place",
        "path": "/days/0/items/0/title",
        "message": "活动标题包含多个地点。",
    }])

    first_revision = candidates.resolve({
        "candidate_id": candidate_id,
        "query": "想去西湖和断桥残雪",
        "changes": [{
            "path": "/days/0/items/0/title",
            "value": "游览断桥残雪",
        }],
    })
    assert missing_requested_places("想去西湖和断桥残雪", first_revision) == ["西湖"]

    candidates.restrict_repair(candidate_id, [{
        "code": "requested_place_missing",
        "path": "/days/0/items/0/title",
        "expected": "西湖",
        "message": "日程缺少明确要求的西湖。",
    }])
    second_revision = candidates.resolve({
        "candidate_id": candidate_id,
        "query": "想去西湖和断桥残雪",
        "changes": [{
            "path": "/days/0/items/0/title",
            "value": "游览西湖（断桥残雪）",
        }],
    })

    items = second_revision["days"][0]["items"][:2]
    assert [item["title"] for item in items] == ["游览西湖", "游览断桥残雪"]
    assert all(item.get("tips") for item in items)
    assert all("北入口" not in item["tips"] and "白堤向南" not in item["tips"] for item in items)
    assert not any(
        issue.startswith(("detail_incomplete: days[0].items[0]", "detail_incomplete: days[0].items[1]"))
        for issue in detail_issues(Itinerary.model_validate(second_revision))
    )
    assert missing_requested_places("想去西湖和断桥残雪", second_revision) == []


def test_requested_parent_error_restores_parent_for_short_child_alias(sample_itinerary):
    from agent.maps.places import activity_places
    from agent.planning.requests import missing_requested_places

    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["preferences"] = ["午休"]
    original = draft["days"][0]["items"][0]
    original.update(
        title="游览西湖与断桥",
        time_slot="09:30-11:30",
        duration_min=120,
        fixed_time=False,
        geo=None,
        place_ids=[],
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )
    error = {
        "code": "requested_place_missing",
        "path": "/days/0/items/0/title",
        "expected": "西湖",
        "message": "用户明确要求西湖，但修订只保留了短名称断桥。",
    }
    candidates = AnswerCandidates()
    candidate_id = candidates.save("missing-west-lake-parent", draft)
    candidates.restrict_repair(candidate_id, [error])

    resolved = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items/0/title", "value": "游览断桥"}],
    })

    title = resolved["days"][0]["items"][0]["title"]
    assert title == "游览西湖·断桥"
    assert len(activity_places(title)) == 1
    assert missing_requested_places("想去西湖和断桥", resolved) == []


def test_requested_place_repair_splits_parenthetical_child_locations(sample_itinerary):
    from agent.planning.requests import missing_requested_places

    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["preferences"] = ["午休"]
    original = draft["days"][0]["items"][0]
    original.update(
        title="游览西湖与断桥",
        time_slot="09:30-11:30",
        duration_min=120,
        fixed_time=False,
        geo=None,
        place_ids=[],
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )
    error = {
        "code": "requested_place_missing",
        "path": "/days/0/items/0/title",
        "expected": "西湖",
        "message": "用户明确想去西湖；其他景点不能代替。",
    }
    candidates = AnswerCandidates()
    candidate_id = candidates.save("parenthetical-child-repair", draft)
    candidates.restrict_repair(candidate_id, [error])

    resolved = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{
            "path": "/days/0/items/0/title",
            "value": "游览西湖（断桥）",
        }],
    })

    items = resolved["days"][0]["items"]
    assert [(item["title"], item["time_slot"]) for item in items[:2]] == [
        ("游览西湖", "09:30-10:30"),
        ("游览断桥", "10:30-11:30"),
    ]
    assert all(item["geo"] is None and item["place_ids"] == [] for item in items[:2])
    assert all(
        item["source"]["kind"] == "inference"
        and item["source"].get("tool") is None
        and item["source"].get("evidence_id") is None
        for item in items[:2]
    )
    assert missing_requested_places("想去西湖和断桥残雪", resolved) == []


def test_conflicting_ambiguous_title_proposals_use_safe_original_split(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    original = draft["days"][0]["items"][0]
    original.update(
        title="游览西湖与断桥",
        time_slot="09:15-13:15",
        duration_min=240,
        fixed_time=False,
        geo=None,
        place_ids=[],
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )
    error = {
        "code": "ambiguous_activity_place",
        "path": "/days/0/items/0/title",
        "message": "一个活动标题包含多个地点。",
    }
    candidates = AnswerCandidates()
    candidate_id = candidates.save("conflicting-ambiguous-title", draft)
    candidates.restrict_repair(candidate_id, [error])

    resolved = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [
            {"path": "/days/0/items/0/title", "value": "游览断桥"},
            {"path": "/days/0/items/0/title", "value": "游览白堤与苏堤"},
        ],
    })

    items = resolved["days"][0]["items"]
    assert [(item["title"], item["time_slot"]) for item in items[:2]] == [
        ("游览西湖", "09:15-11:15"),
        ("游览断桥", "11:15-13:15"),
    ]
    assert all(item["geo"] is None and item["place_ids"] == [] for item in items[:2])
    assert candidates.payloads[candidate_id] == draft


def test_candidate_still_rejects_conflicting_nonambiguous_title_values(sample_itinerary):
    candidates = AnswerCandidates()
    candidate_id = candidates.save("conflicting-ordinary-title", sample_itinerary)

    with pytest.raises(ValueError, match="不得用不同值重复写入路径 /days/0/items/0/title"):
        candidates.resolve({
            "candidate_id": candidate_id,
            "changes": [
                {"path": "/days/0/items/0/title", "value": "游览西湖"},
                {"path": "/days/0/items/0/title", "value": "游览断桥"},
            ],
        })


def test_rail_day_repair_cannot_replace_verified_train_and_requested_places(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(destination="杭州", origin="南京")
    draft["days"][0]["items"] = [
        {
            "title": "抵达杭州东站",
            "kind": "transport",
            "time_slot": "08:00-09:00",
            "fixed_time": True,
            "source": {
                "kind": "tool",
                "tool": "rail__get-tickets",
                "evidence_id": "rail-arrival",
            },
        },
        {
            "title": "游览西湖",
            "kind": "attraction",
            "time_slot": "09:30-10:30",
            "geo": {"lng": 120.14, "lat": 30.24},
            "place_ids": ["west-lake-id"],
            "source": {
                "kind": "tool",
                "tool": "data__amap_geocode",
                "evidence_id": "geo-west-lake",
            },
        },
        {
            "title": "游览断桥",
            "kind": "attraction",
            "time_slot": "10:30-11:30",
            "geo": {"lng": 120.15, "lat": 30.25},
            "place_ids": ["broken-bridge-id"],
            "source": {
                "kind": "tool",
                "tool": "data__amap_geocode",
                "evidence_id": "geo-broken-bridge",
            },
        },
    ]
    error = {
        "code": "rail_fact_unverified",
        "path": "/days/0/items/0",
        "message": "车次与铁路证据不一致。",
    }
    candidates = AnswerCandidates()
    candidate_id = candidates.save("rail-repair-with-required-places", draft)
    candidates.restrict_repair(candidate_id, [error])

    with pytest.raises(ValueError, match="锁定活动、已核验班次"):
        candidates.resolve(
            {
                "candidate_id": candidate_id,
                "changes": [{
                    "path": "/days/0/items",
                    "value": [{
                        "title": "南京南站→杭州东站", "kind": "transport",
                        "time_slot": "07:00-08:00", "source": {"kind": "inference"},
                    }],
                }],
            }, query="想去西湖和断桥",
        )
    assert candidates.payloads[candidate_id] == draft


def test_repair_resolution_splits_unrelated_explicit_places_when_model_keeps_one(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["preferences"] = ["必去拙政园、平江路"]
    original = draft["days"][0]["items"][0]
    original.update(
        title="游览拙政园与平江路",
        time_slot="09:30-11:30",
        duration_min=120,
        fixed_time=False,
        geo=None,
        place_ids=[],
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )
    error = {
        "code": "ambiguous_activity_place",
        "path": "/days/0/items/0/title",
        "message": "活动标题包含多个地点。",
    }
    candidates = AnswerCandidates()
    candidate_id = candidates.save("unrelated-place-draft", draft)
    candidates.restrict_repair(candidate_id, [error])

    resolved = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items/0/title", "value": "游览拙政园"}],
    })

    assert [item["title"] for item in resolved["days"][0]["items"][:2]] == [
        "游览拙政园", "游览平江路",
    ]


@pytest.mark.parametrize(
    ("title", "fixed_time", "source_kind", "minutes"),
    [
        ("游览西湖或断桥", False, "inference", 120),
        ("游览西湖与断桥", True, "inference", 120),
        ("游览西湖与断桥", False, "tool", 120),
        ("游览西湖与断桥", False, "inference", 45),
    ],
)
def test_repair_resolution_leaves_unsafe_composite_schedules_for_validation(
    sample_itinerary, title, fixed_time, source_kind, minutes,
):
    draft = deepcopy(sample_itinerary)
    original = draft["days"][0]["items"][0]
    original.update(
        title="游览断桥与白堤",
        time_slot=f"09:00-{9 + minutes // 60:02d}:{minutes % 60:02d}",
        duration_min=minutes,
        fixed_time=fixed_time,
        geo=None,
        place_ids=[],
        source={
            "kind": source_kind,
            "tool": "data__amap_geocode" if source_kind == "tool" else None,
            "evidence_id": "geo-result" if source_kind == "tool" else None,
        },
    )
    item = deepcopy(original)
    item.update(
        title=title,
        time_slot=f"09:00-{9 + minutes // 60:02d}:{minutes % 60:02d}",
        duration_min=minutes,
        fixed_time=fixed_time,
        geo=None,
        place_ids=[],
        source={"kind": source_kind, "tool": "data__amap_geocode" if source_kind == "tool" else None,
                "evidence_id": "geo-result" if source_kind == "tool" else None},
    )
    error = {
        "code": "ambiguous_activity_place",
        "path": "/days/0/items/0/title",
    }
    candidates = AnswerCandidates()
    candidate_id = candidates.save("unsafe-composite-draft", draft)
    candidates.restrict_repair(candidate_id, [error])

    title_only_repair = source_kind == "inference" and not fixed_time
    arguments = {
        "candidate_id": candidate_id,
        "changes": [{
            "path": "/days/0/items/0/title" if title_only_repair else "/days/0/items",
            "value": item["title"] if title_only_repair else [item],
        }],
    }
    if fixed_time or source_kind == "tool":
        with pytest.raises(ValueError, match="锁定"):
            candidates.resolve(arguments)
        assert candidates.payloads[candidate_id] == draft
        return
    resolved = candidates.resolve(arguments)

    assert len(resolved["days"][0]["items"]) == 1
    assert resolved["days"][0]["items"][0]["title"] == title


def test_requested_place_repair_prompt_keeps_activity_split_invariant(
    sample_itinerary,
):
    from agent.runtime.orchestrator import (
        ACTIVITY_LIST_REPAIR_INVARIANT_GUIDANCE,
        AMBIGUOUS_ACTIVITY_REPAIR_GUIDANCE,
        REQUESTED_PLACE_REPAIR_GUIDANCE,
        _append_repair_prompt,
    )

    candidates = AnswerCandidates()
    candidate_id = candidates.save("missing-requested-place", sample_itinerary)
    error = {
        "code": "requested_place_missing",
        "path": "/days/0/items",
        "expected": "西湖",
        "message": "明确要求的地点未安排。",
    }
    candidates.restrict_repair(candidate_id, [error])
    repair = RepairState()
    repair.rejected({
        "candidate_id": candidate_id,
        "field_errors": [error],
        "issues": ["requested_place_missing: /days/0/items"],
    })
    request_messages = []

    _append_repair_prompt(request_messages, repair, candidates, Trace())

    task = json.loads(request_messages[-1]["content"].split("\n", 1)[1])
    assert task["repair_guidance"] == [
        ACTIVITY_LIST_REPAIR_INVARIANT_GUIDANCE,
        REQUESTED_PLACE_REPAIR_GUIDANCE,
    ]
    assert "整段替换时必须保留" in task["repair_guidance"][0]
    assert "每个明确必去地点" in task["repair_guidance"][0]
    assert "复合地点拆成独立活动项" in task["repair_guidance"][0]
    assert "互斥选项并写成同一活动" in AMBIGUOUS_ACTIVITY_REPAIR_GUIDANCE
    assert "以 expected 原文明确命名该区域" in REQUESTED_PLACE_REPAIR_GUIDANCE
    assert "子景点须另列为独立活动" in REQUESTED_PLACE_REPAIR_GUIDANCE


def test_parent_place_needs_its_own_scheduled_activity_and_map_query(sample_itinerary):
    from agent.maps.places import activity_places
    from agent.planning.requests import missing_requested_places

    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["preferences"] = ["必须去西湖"]
    draft["days"][0]["items"] = [
        {
            "title": "前往西湖断桥", "kind": "arrival", "time_slot": "08:00-09:00",
            "duration_min": 60, "source": {"kind": "inference"},
        },
        {
            "title": "游览断桥残雪、白堤", "kind": "activity", "time_slot": "09:00-11:00",
            "duration_min": 120, "source": {"kind": "inference"},
        },
    ]

    assert missing_requested_places("想去西湖", draft) == ["西湖"]

    draft["days"][0]["items"][1]["title"] = "游览西湖"

    assert activity_places("游览西湖") == ["西湖"]
    assert missing_requested_places("想去西湖", draft) == []


@pytest.mark.parametrize(
    ("replacement_titles", "expected_error"),
    [
        (["白堤"], "requested_place_missing"),
        (["白堤与平湖秋月"], None),
    ],
)
def test_whole_day_replacement_cannot_drop_or_combine_explicit_places(
    sample_itinerary, replacement_titles, expected_error,
):
    from agent.itinerary.validation import check_itinerary

    draft = deepcopy(sample_itinerary)
    original = draft["days"][0]["items"][0]
    original.update(
        title="白堤与平湖秋月",
        time_slot="09:30-11:30",
        duration_min=120,
        geo=None,
        place_ids=[],
        source={"kind": "knowledge", "tool": None, "evidence_id": None},
    )
    query = "想去白堤和平湖秋月"
    initial = check_itinerary(draft, query=query)
    error = next(
        item for item in initial["field_errors"]
        if item["code"] == "ambiguous_activity_place"
    )
    candidates = AnswerCandidates()
    candidate_id = candidates.save("explicit-place-draft", draft)
    candidates.restrict_repair(candidate_id, [error])
    replacement = [
        {
            **original,
            "title": title,
            "time_slot": f"{9 + index:02}:30-{10 + index:02}:30",
            "duration_min": 60,
        }
        for index, title in enumerate(replacement_titles)
    ]

    revised = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items", "value": replacement}],
    })
    checked = check_itinerary(revised, query=query)

    if expected_error is None:
        assert checked["valid"]
        assert [item["title"] for item in revised["days"][0]["items"]] == [
            "白堤", "平湖秋月",
        ]
    else:
        assert not checked["valid"]
        assert expected_error in {item["code"] for item in checked["field_errors"]}


@pytest.mark.parametrize("return_day_index", [1, None, 9, -1, True])
def test_later_schedule_repair_keeps_read_only_other_days_and_selected_rail_context(
    sample_itinerary, return_day_index,
):
    from agent.llm.ollama import OllamaProvider
    from agent.runtime.orchestrator import _append_repair_prompt
    from agent.tools_local.base import NATIVE_REGISTRY

    draft = deepcopy(sample_itinerary)
    next_day = deepcopy(draft["days"][0])
    next_day["date"] = "2026-10-02"
    next_day["items"][0]["title"] = "孤山"
    draft["days"].append(next_day)
    draft["transport"] = [
        {
            "mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站",
            "day_index": 0, "departure_window": "08:00-09:00",
            "summary": "G123次二等座，票价待核验。",
            "source": {"kind": "inference"},
        },
        {
            "mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站",
            "day_index": return_day_index, "departure_window": "18:00-19:00",
            "duration_min": 60, "fare_cny": 80,
            "summary": "G124次二等座80元/人。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
            "route_steps": [{
                "mode": "train", "route_name": "G124", "time_window": "18:00-19:00",
                "instruction": "二等座80元/人。",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
            }],
        },
    ]
    candidates = AnswerCandidates()
    initial_id = candidates.save("draft", draft)
    candidates.restrict_repair(initial_id, [{"path": "/transport/0"}])
    repaired = candidates.resolve({
        "candidate_id": initial_id,
        "changes": [{"path": "/transport/0", "value": {
            **draft["transport"][0], "summary": "去程列车的车次和票价仍待核验。",
        }}],
    })
    candidate_id = candidates.save("first-repair", repaired)
    errors = [{"code": "invalid_time_range", "path": "/days/0/items/0/time_slot"}]
    candidates.restrict_repair(candidate_id, errors)
    repair = RepairState()
    repair.rejected({"candidate_id": candidate_id, "field_errors": errors})
    request_messages = [tool_call("old-draft", "local__submit_answer", draft)]
    _append_repair_prompt(request_messages, repair, candidates, Trace())
    payload = OllamaProvider()._repair_payload(
        {"messages": request_messages, "options": {"num_predict": 2048}},
        NATIVE_REGISTRY["revise_answer"].parameters,
    )
    task = next(
        json.loads(message["content"].split("\n", 1)[1])
        for message in payload["messages"]
        if message.get("content", "").startswith("【局部修正任务】\n")
    )

    assert task["allowed_paths"] == ["/days/0/items/0/time_slot"]
    assert task["context"]["/days/1"]["date"] == "2026-10-02"
    assert task["context"]["/days/1"]["items"][0]["title"] == "孤山"
    returning = task["context"]["/transport/1"]
    assert returning["date"] == (
        "2026-10-02" if type(return_day_index) is int and return_day_index == 1 else None
    )
    assert returning["from_name"] == "杭州东站"
    assert returning["source"]["evidence_id"] == "return"
    assert returning["day_index"] == return_day_index
    assert returning["route_steps"] == draft["transport"][1]["route_steps"]
    assert task["context"]["/transport/0"]["summary"] == repaired["transport"][0]["summary"]
    assert not any(message.get("tool_calls") for message in payload["messages"])
    for unauthorized_path, value in [
        ("/days/0/items", []), ("/days/1/items", []),
        ("/transport/1/summary", "不得修改返程"),
    ]:
        with pytest.raises(ValueError, match="只能修改"):
            candidates.resolve({
                "candidate_id": candidate_id,
                "changes": [{"path": unauthorized_path, "value": value}],
            })


def test_revise_answer_tool_description_matches_resolver_guards():
    from agent.tools_local.base import NATIVE_REGISTRY

    description = NATIVE_REGISTRY["revise_answer"].description
    changes_schema = NATIVE_REGISTRY["revise_answer"].parameters["properties"]["changes"]

    assert "changes 必须非空" in description
    assert "空 changes 会被拒绝" in description
    assert "每个 JSON Pointer" in description
    assert changes_schema["minItems"] == 1
    assert changes_schema["maxItems"] == 20


def test_day_too_long_repair_uses_exact_suggestion_and_keeps_day_as_context(sample_itinerary):
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", sample_itinerary)
    suggestion_path = "/days/0/items/0/time_slot"
    drafts.restrict_repair(candidate_id, [{
        "code": "day_too_long",
        "path": "/days/0/items",
        "suggested_changes": [{"path": suggestion_path, "value": "09:30-10:30"}],
    }])

    task = drafts.repair_task(candidate_id)

    assert task["allowed_paths"] == [suggestion_path]
    assert task["fields"] == {suggestion_path: "09:30-11:30"}
    assert task["context"]["/days/0/items"] == sample_itinerary["days"][0]["items"]
    assert not any(path.startswith("/transport") for path in task["allowed_paths"])

    repaired = drafts.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": suggestion_path, "value": "09:30-10:30"}],
    })
    assert repaired["days"][0]["items"][0]["time_slot"] == "09:30-10:30"

    with pytest.raises(ValueError, match="修订无进展"):
        drafts.resolve({
            "candidate_id": candidate_id,
            "changes": [{
                "path": "/days/0/items",
                "value": sample_itinerary["days"][0]["items"],
            }],
        })
    with pytest.raises(ValueError, match="只能修改"):
        drafts.resolve({
            "candidate_id": candidate_id,
            "changes": [{"path": "/days/0/items/1/time_slot", "value": "12:00-12:30"}],
        })
    with pytest.raises(ValueError, match="只能修改"):
        drafts.resolve({
            "candidate_id": candidate_id,
            "changes": [{"path": "/transport/0", "value": sample_itinerary["transport"][0]}],
        })
    with pytest.raises(ValueError, match="只能修改"):
        drafts.resolve({
            "candidate_id": candidate_id,
            "changes": [{"path": "/request_summary/destination", "value": "重庆"}],
        })


def test_day_too_long_without_suggestion_keeps_restricted_root_behavior(sample_itinerary):
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", sample_itinerary)
    drafts.restrict_repair(candidate_id, [{
        "code": "day_too_long",
        "path": "/days/0/items",
        "actual": 840,
        "expected": 720,
    }])

    task = drafts.repair_task(candidate_id)

    assert task["allowed_paths"] == ["/days/0/items"]
    assert task["context"]["/days/0/items"] == sample_itinerary["days"][0]["items"]


def test_ambiguous_place_repair_splits_activities_without_reusing_place_evidence(
    sample_itinerary,
):
    from agent.itinerary.validation import check_itinerary

    draft = deepcopy(sample_itinerary)
    combined = draft["days"][0]["items"][0]
    combined.update(
        title="白堤与平湖秋月",
        time_slot="09:30-11:30",
        duration_min=120,
        # 未核验的活动（地点工具来源但无坐标/place_ids）才需要拆分；
        # 旧 evidence_id 用来验证拆出的活动不会继承证据。
        geo=None,
        place_ids=[],
        source={"kind": "inference", "tool": "data__amap_geocode", "evidence_id": "old-place-evidence"},
    )
    draft["days"][0]["items"].append({
        "time_slot": "11:30-12:00",
        "title": "午餐",
        "duration_min": 30,
        "kind": "meal",
        "tips": "安排午餐",
        "source": {"kind": "inference"},
    })
    query = "想去白堤和平湖秋月"
    initial = check_itinerary(draft, query=query)
    error = next(
        item for item in initial["field_errors"]
        if item["code"] == "ambiguous_activity_place"
    )

    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", draft)
    candidates.restrict_repair(candidate_id, [error])
    repaired = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{
            "path": "/days/0/items",
            "value": [
                {
                    **combined,
                    "title": "白堤",
                    "time_slot": "09:30-10:30",
                    "duration_min": 60,
                    "geo": None,
                    "place_ids": [],
                    "source": {"kind": "knowledge", "tool": None, "evidence_id": None},
                },
                {
                    **combined,
                    "title": "平湖秋月",
                    "time_slot": "10:30-11:30",
                    "duration_min": 60,
                    "geo": None,
                    "place_ids": [],
                    "source": {"kind": "knowledge", "tool": None, "evidence_id": None},
                },
                draft["days"][0]["items"][1],
            ],
        }],
    })
    checked = check_itinerary(repaired, query=query)

    assert not any(
        item["code"] == "ambiguous_activity_place"
        for item in checked["field_errors"]
    )
    assert not any(
        item["code"] == "requested_place_missing"
        for item in checked["field_errors"]
    )
    activities = repaired["days"][0]["items"][:2]
    assert [item["title"] for item in activities] == ["白堤", "平湖秋月"]
    assert all(item["geo"] is None and not item["place_ids"] for item in activities)
    assert all(item["source"]["kind"] != "tool" for item in activities)
    assert repaired["days"][0]["items"][2]["title"] == "午餐"


def test_accommodation_repair_allows_preserving_unconfirmed_lodging_note(
    sample_itinerary,
):
    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"].append({
        "time_slot": "22:00-23:59",
        "title": "酒店住宿",
        "duration_min": 119,
        "kind": "rest",
        "tips": "已选酒店，待确认地址。",
        "source": {"kind": "inference"},
    })
    draft["unconfirmed"].append("酒店：湖滨附近，地址和价格待确认。")
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", draft)
    candidates.restrict_repair(candidate_id, [{
        "code": "accommodation_in_activities",
        "path": "/days/0/items/1",
    }])

    task = candidates.repair_task(candidate_id)

    assert "/days/0/items" in task["allowed_paths"]
    assert "/unconfirmed" in task["allowed_paths"]
    assert task["fields"]["/unconfirmed"] == draft["unconfirmed"]

    resolved = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [
            {"path": "/days/0/items", "value": draft["days"][0]["items"][:1]},
            {"path": "/unconfirmed", "value": ["住宿建议：湖滨附近，地址和价格待确认。"]},
        ],
    })

    assert [item["title"] for item in resolved["days"][0]["items"]] == ["西湖"]
    assert "酒店：湖滨附近，地址和价格待确认。" in resolved["unconfirmed"]
    assert "住宿建议：湖滨附近，地址和价格待确认。" in resolved["unconfirmed"]
    assert sample_itinerary["unconfirmed"][0] in resolved["unconfirmed"]


def test_repair_task_shows_zero_based_transport_indexes(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["transport"] = [
        {"from_name": "南京南", "to_name": "杭州东", "mode": "高铁", "summary": "去程"},
        {"from_name": "杭州东", "to_name": "南京南", "mode": "高铁", "summary": "返程"},
    ]
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", draft)
    drafts.restrict_repair(candidate_id, [{"path": "/transport"}])

    task = drafts.repair_task(candidate_id)

    assert task["context"]["/transport/0"]["from_name"] == "南京南"
    assert task["context"]["/transport/1"]["from_name"] == "杭州东"


def test_candidate_projection_keeps_one_current_draft_and_original_evidence(
    sample_itinerary,
):
    drafts = AnswerCandidates()
    first = drafts.save("full-1", sample_itinerary)
    latest = drafts.save("full-2", sample_itinerary)
    original = [
        tool_call("full-1", "local__submit_answer", sample_itinerary),
        {"role": "tool", "tool_call_id": "full-1", "content": "old errors"},
        tool_call("full-2", "local__submit_answer", sample_itinerary),
    ]
    view = drafts.project(original)
    assert json.loads(view[0]["tool_calls"][0]["function"]["arguments"]) == {
        "candidate_id": first,
        "stored": True,
    }
    assert (
        json.loads(view[2]["tool_calls"][0]["function"]["arguments"])
        == sample_itinerary
    )
    assert (
        json.loads(original[0]["tool_calls"][0]["function"]["arguments"])
        == sample_itinerary
    )
    modified = drafts.resolve(
        {
            "candidate_id": latest,
            "changes": [{"path": "/request_summary/destination", "value": "厦门"}],
        }
    )
    revision = drafts.save("patch", modified)
    original.append(
        tool_call(
            "patch", "local__revise_answer", {"candidate_id": latest, "changes": []}
        )
    )
    view = drafts.project(original)
    assert (
        json.loads(view[-1]["content"].split("\n", 1)[1])["request_summary"][
            "destination"
        ]
        == "厦门"
    )
    assert drafts.payloads[revision] == modified


@pytest.mark.asyncio
async def test_revision_cannot_change_to_wrong_destination(tmp_path, fake_llm_factory):
    draft = valid_itinerary()
    draft["request_summary"]["destination"] = "厦门"
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", draft)
    from agent.runtime.orchestrator import _run_tool_calls

    call = tool_call(
        "wrong",
        "local__revise_answer",
        {
            "candidate_id": candidate_id,
            "changes": [{"path": "/request_summary/destination", "value": "重庆"}],
        },
    )["tool_calls"]
    trace = Trace(trace_dir=str(tmp_path))
    messages = await _run_tool_calls(
        call, registry(), trace, 1, RunGuard(), query="厦门旅游规划", candidates=drafts
    )
    trace.close()
    assert json.loads(messages[0]["content"])["error"]["code"] == "DESTINATION_MISMATCH"


@pytest.mark.asyncio
async def test_revision_still_rejects_other_invalid_fields(sample_itinerary, tmp_path):
    from agent.runtime.orchestrator import _run_tool_calls

    draft = deepcopy(sample_itinerary)
    draft["transport"][0]["source"] = {"confidence": "0.9,"}
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", draft)
    call = tool_call(
        "incomplete",
        "local__revise_answer",
        {
            "candidate_id": candidate_id,
            "changes": [{"path": "/transport/0/source/kind", "value": "inference"}],
        },
    )["tool_calls"]
    trace = Trace(trace_dir=str(tmp_path))
    messages = await _run_tool_calls(
        call, registry(), trace, 1, RunGuard(), candidates=drafts
    )
    trace.close()
    data = json.loads(messages[0]["content"])["data"]
    assert data["accepted"] is False
    assert data["field_errors"][0]["path"] == "/transport/0/source/confidence"


@pytest.mark.asyncio
async def test_rejected_revision_does_not_save_patch_arguments_as_a_candidate(
    sample_itinerary, tmp_path
):
    from agent.runtime.orchestrator import _run_tool_calls

    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", deepcopy(sample_itinerary))
    drafts.restrict_repair(candidate_id, [{
        "code": "time_overlap",
        "path": "/days/0/items/0/time_slot",
    }])
    call = tool_call(
        "invalid-revision",
        "local__revise_answer",
        {
            "candidate_id": candidate_id,
            "changes": [{"path": "/request_summary/destination", "value": "重庆"}],
        },
    )["tool_calls"]
    trace = Trace(trace_dir=str(tmp_path))
    messages = await _run_tool_calls(
        call, registry(), trace, 1, RunGuard(), candidates=drafts
    )
    trace.close()

    assert json.loads(messages[0]["content"])["error"]["code"] == "CANDIDATE_INVALID"
    assert drafts.calls == {"draft": candidate_id}
    assert list(drafts.payloads) == [candidate_id]


def test_local_revision_is_never_external_source_evidence():
    from agent.itinerary.evidence import _tool_context

    evidence, _failed = _tool_context(
        [
            {
                "role": "tool",
                "content": json.dumps(
                    {
                        "tool": "local__revise_answer",
                        "ok": True,
                        "data": {"accepted": True, "itinerary": {"fact": "invented"}},
                    }
                ),
            }
        ]
    )
    assert evidence == {}


def test_repair_fingerprint_ignores_new_ids_and_error_order():
    state = RepairState()
    errors = [{"path": "/days/0/items", "code": "day_too_long", "actual": 750, "expected": 720},
              {"path": "/days/0/items/1/time_slot", "code": "time_overlap"}]
    state.rejected({"candidate_id": "first", "field_errors": errors})
    assert not state.should_stop()
    state.rejected({"candidate_id": "second", "field_errors": list(reversed(errors))})
    assert state.should_stop()


@pytest.mark.asyncio
@pytest.mark.usefixtures("two_round_repair_budget")
async def test_same_rejected_schedule_stops_after_one_patch_without_forced_full_generation(sample_itinerary, tmp_path, fake_llm_factory):
    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"][0]["duration_min"] = 721

    class NoImprovement(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if self.calls:
                repair_task = next(
                    json.loads(message["content"].split("\n", 1)[1])
                    for message in reversed(messages)
                    if message.get("role") == "user"
                    and message.get("content", "").startswith("【局部修正任务】\n")
                )
                self.script.append((tool_call("unchanged", "local__revise_answer", {"candidate_id": repair_task["candidate_id"], "changes": []}), None))
            return await super().complete(messages, tools, **kwargs)

    llm = NoImprovement([(tool_call("draft", "local__submit_answer", draft), None)])
    result = await run_agent("杭州旅行规划", registry=registry(), llm=llm, enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert result["status"] == "failed" and len(llm.calls) == 3
    assert llm.request_options[1]["force_tool"] == "local__revise_answer"
    assert [tool["function"]["name"] for tool in llm.request_options[1]["tools"]] == ["local__revise_answer"]
    assert result.get("itinerary") and "尚未通过校验" in result["answer"]
    assert not any(event.get("forced_partial") for event in replay(result["trace_path"]) if event["event"] == "llm_request")


@pytest.mark.asyncio
@pytest.mark.usefixtures("two_round_repair_budget")
async def test_full_rewrites_are_not_executed_during_repair(sample_itinerary, tmp_path, fake_llm_factory):
    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"][0]["duration_min"] = 721
    llm = fake_llm_factory([(tool_call(f"full-{i}", "local__submit_answer", draft), None) for i in range(3)])
    result = await run_agent("杭州旅行规划", registry=registry(), llm=llm, enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert result["status"] == "failed" and len(llm.calls) == 3
    assert len([event for event in replay(result["trace_path"]) if event["event"] == "tool_call"]) == 1


def test_restricted_repair_cannot_modify_unrelated_day_or_user_constraints(sample_itinerary):
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", sample_itinerary)
    drafts.restrict_repair(candidate_id, [{"path": "/days/0/items/0/duration_min"}])
    task = drafts.repair_task(candidate_id)
    assert "/days/0/items" in task["allowed_paths"]
    assert list(task["fields"]) == ["/days/0/items"]
    assert task["fields"]["/days/0/items"][0]["duration_min"] == 120
    with pytest.raises(ValueError, match="只能修改"):
        drafts.resolve({"candidate_id": candidate_id, "changes": [{"path": "/request_summary/destination", "value": "重庆"}]})


def test_detail_incomplete_repair_keeps_exact_field_paths_and_full_day_context(sample_itinerary):
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", sample_itinerary)
    errors = [
        {"code": "detail_incomplete", "path": "/budget_estimate"},
        {"code": "detail_incomplete", "path": "/days/0/items/0/time_slot"},
        {"code": "detail_incomplete", "path": "/days/0/items/0/duration_min"},
    ]

    drafts.restrict_repair(candidate_id, errors)
    task = drafts.repair_task(candidate_id)

    assert task["allowed_paths"] == [
        "/budget_estimate",
        "/days/0/items/0/duration_min",
        "/days/0/items/0/time_slot",
    ]
    assert "/days/0/items" not in task["allowed_paths"]
    assert task["context"]["/days/0/items"] == sample_itinerary["days"][0]["items"]
    drafts.resolve({
        "candidate_id": candidate_id,
        "changes": [
            {"path": "/days/0/items/0/time_slot", "value": "09:00-11:00"},
            {"path": "/days/0/items/0/duration_min", "value": 120},
            {"path": "/budget_estimate", "value": {"total_cny": 1000}},
        ],
    })

    with pytest.raises(ValueError, match="只能修改"):
        drafts.resolve({
            "candidate_id": candidate_id,
            "changes": [{"path": "/days/0/items", "value": []}],
        })


def test_parent_object_repair_projects_only_allowed_transport_child(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    second_leg = deepcopy(draft["transport"][0])
    second_leg.update(
        from_name="西湖", to_name="杭州东站", summary="原返程摘要"
    )
    draft["transport"].append(second_leg)
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", draft)
    drafts.restrict_repair(candidate_id, [{
        "code": "rail_evidence_mismatch",
        "path": "/transport/1/route_steps/0/instruction",
    }])

    parent_value = deepcopy(second_leg)
    parent_value["summary"] = "模型顺手重写的摘要"
    parent_value["route_steps"][0]["instruction"] = "限定范围内的修正"
    parent_value["route_steps"][0]["duration_min"] = 999
    resolved = drafts.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/transport/1", "value": parent_value}],
    })

    assert resolved["transport"][1]["route_steps"][0]["instruction"] == "限定范围内的修正"
    assert resolved["transport"][1]["summary"] == "原返程摘要"
    assert resolved["transport"][1]["route_steps"][0]["duration_min"] == second_leg[
        "route_steps"
    ][0]["duration_min"]


@pytest.mark.asyncio
async def test_stage_deadline_does_not_reset_global_deadline(monkeypatch):
    guard = RunGuard(wall_timeout_s=20)
    remaining = []

    async def stage():
        from agent.llm.runtime import remaining_seconds

        remaining.append(remaining_seconds())

    await guard.wait(stage(), timeout_s=3)
    assert 0 < remaining[0] <= 3
    assert guard.remaining_s() > 15
    guard.started -= 19
    await guard.wait(stage(), timeout_s=10)
    assert 0 < remaining[1] <= 1


def test_short_travel_request_retains_geo_search_and_rail_tools():
    from types import SimpleNamespace

    from agent.runtime.orchestrator import _required_travel_research_tools

    tools = [SimpleNamespace(external_name=name, namespace=name.split("__")[0], real_name=name.split("__")[1]) for name in ("data__amap_geocode", "rednote__search_notes", "rail__get-tickets")]
    selected = _required_travel_research_tools("出发地：广东省 / 深圳市\n想去张家界玩4天，2人，后天出发", SimpleNamespace(specs=lambda: tools))
    assert selected == {"data__amap_geocode", "rail__get-tickets"}


@pytest.mark.asyncio
async def test_omitted_phase_tool_is_rejected_before_network_execution(tmp_path):
    from agent.runtime.orchestrator import _run_tool_calls

    async def fail_if_called(_spec, _args):
        raise AssertionError("not offered in the current phase")

    source = StubProvider([spec("test__weather", "weather")], fail_if_called)
    trace = Trace(trace_dir=str(tmp_path))
    messages = await _run_tool_calls(calls(("weather", "test__weather", {}))["tool_calls"], registry(source), trace, 1, RunGuard(), allowed_tools={"local__calculate"})
    trace.close()
    assert json.loads(messages[0]["content"])["error"]["code"] == "TOOL_NOT_AVAILABLE_THIS_PHASE"


def test_travel_weather_binds_dates_and_avoids_unneeded_hourly_payload():
    from types import SimpleNamespace

    from agent.runtime.orchestrator import _bind_weather_reference_date

    weather = SimpleNamespace(namespace="open_meteo", parameters={"properties": {key: {} for key in ("start_date", "end_date", "daily", "hourly")}})
    plan = TaskPlan(goal="张家界四日旅行", constraints={"start_date": "2026-10-16", "days": 4})
    result = _bind_weather_reference_date(weather, {"hourly": ["temperature_2m"], "forecast_days": 4}, plan)
    assert result["start_date"] == "2026-10-16" and result["end_date"] == "2026-10-19"
    assert "hourly" not in result and "forecast_days" not in result and result["daily"]
    plan.goal = "张家界逐小时天气"
    assert "hourly" in _bind_weather_reference_date(weather, {"hourly": ["temperature_2m"]}, plan)


def test_invalid_weather_timezone_falls_back_to_china_standard_time():
    from agent.runtime.orchestrator import _normalize_weather_timezone

    assert _normalize_weather_timezone({"timezone": "Asia/Chengdu"}) == {"timezone": "Asia/Shanghai"}
    assert _normalize_weather_timezone({"timezone": "Asia/Shanghai"}) == {"timezone": "Asia/Shanghai"}
    assert _normalize_weather_timezone({"latitude": 33.2}) == {"latitude": 33.2, "timezone": "Asia/Shanghai"}


@pytest.mark.asyncio
async def test_native_marker_does_not_create_invalid_draft_or_extra_full_rewrite(sample_itinerary, tmp_path, fake_llm_factory):
    sample_itinerary["request_summary"]["origin"] = None
    sample_itinerary["transport"] = []
    class Local(fake_llm_factory):
        name = "ollama"

        async def complete_streamed(self, *args, on_answer, on_progress=None, **kwargs):
            result = await self.complete(*args, **kwargs)
            on_answer(result.message.get("content") or "")
            return result

        async def complete(self, *args, **kwargs):
            kwargs.pop("defer_submit_generation", None)
            return await super().complete(*args, **kwargs)

    llm = Local([(tool_call("ready", "local__submit_answer", {}), None), (tool_call("full", "local__submit_answer", sample_itinerary), None)])
    result = await run_agent("杭州1天", registry=registry(_single_place_geocoder("西湖", "杭州")), llm=llm, enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert result["status"] == "submitted" and len(llm.calls) == 2
    assert llm.request_options[1]["force_tool"] == "local__submit_answer"
    assert not any(event.get("error_code") == "ITINERARY_INVALID" for event in replay(result["trace_path"]))


@pytest.mark.asyncio
async def test_native_output_limit_during_repair_returns_specific_rejection(sample_itinerary, tmp_path, fake_llm_factory):
    from agent.llm.ollama import OllamaOutputError

    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"][0]["duration_min"] = 721

    class Limited(fake_llm_factory):
        async def complete(self, *args, **kwargs):
            if self.calls:
                raise OllamaOutputError("MODEL_OUTPUT_LIMIT")
            return await super().complete(*args, **kwargs)

    llm = Limited([(tool_call("full", "local__submit_answer", draft), None)])
    result = await run_agent("杭州规划", registry=registry(), llm=llm, enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert result["status"] == "failed" and result.get("itinerary")
    assert "输出达到长度上限" in result["answer"] and "day_too_long" in result["answer"]


@pytest.mark.asyncio
async def test_repair_limit_quota_branch_does_not_reference_unbound_itinerary(monkeypatch):
    from types import SimpleNamespace

    from agent.itinerary import validation
    from agent.runtime import orchestrator

    candidate = {"unconfirmed": []}
    monkeypatch.setattr(orchestrator, "finalize_output", lambda *a, **kw: (candidate, []))
    monkeypatch.setattr(orchestrator, "_shorten_day_overages_from_suggestions", lambda value, **kw: value)
    monkeypatch.setattr(orchestrator, "_rail_evidence_repair_errors", lambda *a, **kw: [])
    monkeypatch.setattr(validation, "check_itinerary", lambda *a, **kw: {
        "valid": False, "field_errors": [{"code": "daily_sight_count"}],
    })
    monkeypatch.setattr("agent.planning.requests.missing_requested_places", lambda *a: [])
    monkeypatch.setattr(orchestrator, "_finish", lambda *a, **kw: kw["itinerary_raw"])
    monkeypatch.setattr(orchestrator, "_run_end_fields", lambda *a, **kw: {})
    result = await orchestrator._finish_repair_limit(
        query="test", messages=[], candidates=SimpleNamespace(payloads={"draft": candidate}),
        repair=SimpleNamespace(
            budget_fallback=None, candidate_id="draft", errors=[{"code": "daily_sight_count"}],
            attempts=1, repeated_manual_transfer_conflict_paths=lambda: set(),
        ),
        registry=None, trace=SimpleNamespace(event=lambda *a, **kw: None), guard=None,
        step=1, plan=None, memory_run=None, provider=SimpleNamespace(name="ollama"),
    )
    assert result is candidate
    assert result["unconfirmed"]


@pytest.mark.asyncio
async def test_rule_plan_source_failure_keeps_remaining_steps_without_replanning(
    tmp_path, fake_llm_factory
):
    from agent.runtime.orchestrator import _maybe_replan

    llm = fake_llm_factory([])
    plan = TaskPlan(
        goal="厦门",
        steps=[
            PlanStep(
                id="s",
                goal="攻略",
                capability="search",
                status=StepStatus.failed,
                attempts=1,
                notes="搜索失败",
            ),
            PlanStep(id="r", goal="路线", capability="route"),
        ],
    )
    trace = Trace(trace_dir=str(tmp_path))
    result, limited = await _maybe_replan(
        plan, "厦门", llm, "fake", RunGuard(), trace, allow_model=False
    )
    trace.close()
    assert result is plan and not limited and llm.calls == []
    assert result.steps[0].status == StepStatus.skipped
    assert result.steps[1].status == StepStatus.pending
    assert _should_block_submit(result, set())


@pytest.mark.asyncio
async def test_geocode_failure_retries_weather_geocoder_then_skips_incompatible_route(
    tmp_path, fake_llm_factory
):
    from agent.runtime.orchestrator import _maybe_replan

    plan = TaskPlan(goal="九寨沟", steps=[
        PlanStep(id="geo", goal="核验地点", capability="geo", status=StepStatus.failed,
                 attempts=1, notes="数据源不可用"),
        PlanStep(id="route", goal="查询市内路线", capability="route", depends_on=["geo"]),
        PlanStep(id="weather", goal="查询出行天气", capability="weather"),
    ])
    trace = Trace(trace_dir=str(tmp_path))

    result, limited = await _maybe_replan(
        plan, "九寨沟3日游", fake_llm_factory([]), "fake", RunGuard(), trace,
        allow_model=False, available_tools={"open_meteo__geocoding"},
    )
    assert not limited
    assert result.steps[0].status == StepStatus.pending
    assert result.steps[1].status == StepStatus.pending
    assert "重试一次" in result.steps[0].notes
    result.steps[0].status = StepStatus.done
    from agent.runtime.orchestrator import _skip_routes_for_fallback_geocoding
    _skip_routes_for_fallback_geocoding(
        result, [{"tool": "open_meteo__geocoding", "ok": True}], trace
    )
    trace.close()
    assert result.steps[1].status == StepStatus.skipped
    assert "不能直接用于高德路线规划" in result.steps[1].notes
    assert [step.id for step in result.ready_steps()] == ["weather"]


def test_explicitly_failed_rednote_search_is_not_repeated_with_nearby_keyword():
    guard = RunGuard()
    search = spec("rednote__search_notes", "search")
    guard.note_results(
        [
            {
                "tool": search.external_name,
                "ok": False,
                "error": {"code": "TOOL_ERROR", "retryable": False},
            }
        ]
    )
    assert (
        guard.check_tool_call(search, {"keyword": "厦门海边攻略"})["code"]
        == "SOURCE_UNAVAILABLE"
    )
    assert guard.external_call_count == 0


def test_retryable_search_error_and_bad_arguments_can_still_be_corrected():
    guard = RunGuard()
    search = spec("rednote__search_notes", "search")
    for code, retryable in [("TOOL_ERROR", True), ("BAD_ARGUMENTS", False)]:
        guard.note_results(
            [
                {
                    "tool": search.external_name,
                    "ok": False,
                    "error": {"code": code, "retryable": retryable},
                }
            ]
        )
    assert guard.check_tool_call(search, {"keyword": "厦门"})["allow"] is True


@pytest.mark.asyncio
async def test_failed_required_search_is_disclosed_without_extra_planner_or_site_visit(
    tmp_path, fake_llm_factory
):
    class UnavailableSearch(StubProvider):
        async def call(self, tool, args):
            self.calls.append((tool.external_name, args))
            if tool.external_name == "rednote__search_notes":
                return {
                    "ok": False,
                    "tool": tool.external_name,
                    "error": {
                        "code": "TOOL_ERROR",
                        "message": "页面访问失败",
                        "retryable": False,
                    },
                    "meta": {},
                }
            return {
                "ok": True,
                "tool": tool.external_name,
                "data": {"verified": True},
                "meta": {},
            }

    provider = UnavailableSearch(
        [
            spec("test__geo", "geo"),
            spec("test__route", "route"),
            spec("rednote__search_notes", "search"),
        ],
        lambda _tool, _args: {},
    )
    draft = valid_itinerary()
    draft["request_summary"]["destination"] = "厦门"
    llm = fake_llm_factory(
        [
            (
                calls(
                    ("geo", "test__geo", {}), ("search", "rednote__search_notes", {})
                ),
                None,
            ),
            (
                calls(
                    ("route", "test__route", {}),
                    ("repeat", "rednote__search_notes", {}),
                ),
                None,
            ),
            (tool_call("submit", "local__submit_answer", draft), None),
        ]
    )
    result = await run_agent(
        "想去厦门玩3天，请规划旅行行程，并明确搜索小红书原笔记",
        registry=registry(provider),
        llm=llm,
        trace=Trace(trace_dir=str(tmp_path)),
    )
    assert result["status"] == "submitted" and len(llm.calls) == 3
    assert [name for name, _args in provider.calls].count("rednote__search_notes") == 1
    assert any(
        "未能核验" in note and "页面访问失败" in note
        for note in result["itinerary"]["unconfirmed"]
    ), result["itinerary"]["unconfirmed"]
    assert not any(event["event"] == "replan" for event in replay(result["trace_path"]))


@pytest.mark.asyncio
async def test_deadline_interrupts_model_and_returns_truthful_partial(
    tmp_path, fake_llm_factory, monkeypatch
):
    monkeypatch.setattr(settings, "wall_timeout_s", 0.04)
    cancelled = asyncio.Event()

    class SlowLLM(fake_llm_factory):
        async def complete(self, *args, **kwargs):
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()

    started = time.monotonic()
    result = await run_agent(
        "厦门规划",
        registry=registry(),
        llm=SlowLLM([]),
        enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )
    assert time.monotonic() - started < 1
    assert cancelled.is_set() and result["status"] == "timeout"
    assert result["itinerary"] is None and "尚未形成通过校验" in result["answer"]
    assert replay(result["trace_path"])[-1]["event"] == "run_end"


@pytest.mark.asyncio
async def test_deadline_preserves_fast_tool_result_while_stopping_slow_tool(
    tmp_path, fake_llm_factory, monkeypatch
):
    monkeypatch.setattr(settings, "wall_timeout_s", 0.04)

    async def handler(tool, _args):
        if tool.external_name == "test__slow":
            await asyncio.sleep(60)
        return {"verified": True}

    provider = StubProvider(
        [spec("test__fast", "geo"), spec("test__slow", "search")], handler
    )
    llm = fake_llm_factory(
        [(calls(("fast", "test__fast", {}), ("slow", "test__slow", {})), None)]
    )
    result = await run_agent(
        "厦门规划",
        registry=registry(provider),
        llm=llm,
        enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )
    results = {
        message["tool_call_id"]: json.loads(message["content"])
        for message in result["messages"]
        if message["role"] == "tool"
    }
    assert result["status"] == "timeout"
    assert results["fast"]["ok"] is True
    assert results["slow"]["error"]["code"] == "RUN_TIMEOUT"


@pytest.mark.asyncio
async def test_retry_cannot_start_backoff_past_task_deadline():
    attempts = []
    records = []

    def unavailable(request):
        attempts.append(request)
        return httpx.Response(
            503, request=request, json={"error": {"message": "offline"}}
        )

    provider = OpenAICompatProvider(
        base_url="http://localhost/v1", api_key="offline-test"  # public-scan: synthetic-fixture
    )
    provider._client = provider._client.with_options(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(unavailable))
    )
    try:
        # SDK resource imports must finish before measuring the retry deadline.
        _ = provider._client.chat.completions
        with (
            request_runtime(
                time.monotonic() + 0.2, lambda **fields: records.append(fields)
            ),
            pytest.raises(TimeoutError),
        ):
            await provider.complete(
                [{"role": "user", "content": "offline"}], model="fake"
            )
        assert len(attempts) == 1
        assert records[0]["status_code"] == 503 and records[0]["duration_ms"] >= 0
        assert 0 <= records[0]["remaining_s"] <= 0.2 + 1e-9
        assert "offline-test" not in json.dumps(records)
    finally:
        await provider._client.close()


@pytest.mark.asyncio
async def test_initialization_timeout_preserves_query_and_session_after_restart(
    tmp_path, monkeypatch
):
    from agent.web.app import RunManager

    monkeypatch.setattr(settings, "wall_timeout_s", 0.03)
    cancelled = asyncio.Event()

    async def slow_registry():
        try:
            await asyncio.sleep(60)
        finally:
            cancelled.set()

    manager = RunManager(
        trace_dir=tmp_path,
        registry_factory=slow_registry,
        memory_factory=lambda: None,
        llm=object(),
    )
    try:
        record = await manager.create(
            {"query": "厦门行程规划", "session_id": "xiamen-init"}
        )
        await record.task
        assert record.status == "timeout" and cancelled.is_set()
        assert record.answer and record.itinerary is None
    finally:
        await manager.shutdown()
    restored = RunManager(trace_dir=tmp_path)
    try:
        restored._hydrate_persisted_runs()
        saved = restored.get(record.run_id)
        assert saved.status == "timeout" and saved.query == "厦门行程规划"
        assert saved.session_id == "xiamen-init"
    finally:
        await restored.shutdown()


@pytest.mark.asyncio
async def test_api_passes_original_execution_start_into_agent_deadline(
    tmp_path, monkeypatch
):
    from agent.web.app import RunManager

    captured = {}

    async def ready_registry():
        await asyncio.sleep(0.01)
        return object()

    async def capture_agent(query, **kwargs):
        captured.update(kwargs)
        return {"status": "finished", "answer": "offline"}

    monkeypatch.setattr("agent.runtime.orchestrator.run_agent", capture_agent)
    manager = RunManager(
        trace_dir=tmp_path,
        registry_factory=ready_registry,
        memory_factory=lambda: None,
        llm=object(),
    )
    try:
        record = await manager.create({"query": "厦门行程"})
        await record.task
        assert captured["started_monotonic"] == record.started_monotonic
        # Windows clocks can quantize a real 10 ms sleep; check the deadline with a fixed clock.
        with monkeypatch.context() as fixed_clock:
            fixed_clock.setattr("agent.runtime.guard.time.monotonic", lambda: record.started_monotonic + 0.01)
            guard = RunGuard(
                wall_timeout_s=0.02, started_monotonic=record.started_monotonic
            )
            assert guard.remaining_s() == pytest.approx(0.01)
    finally:
        await manager.shutdown()


@pytest.mark.parametrize(("remaining", "repairing", "finalizing", "expected"), [
    (600, False, True, 300),
    (200, False, True, 140),
    (30, False, True, 0),
    (600, False, False, 225),
    (180, False, False, 30),
    (600, True, False, 120),
    (90, True, False, 0),
    (10, True, True, 0),
])
def test_native_generation_budget_respects_the_task_deadline(monkeypatch, remaining, repairing, finalizing, expected):
    from agent.runtime.loop import _ollama_stage_timeout

    monkeypatch.setattr(settings, "ollama_generation_timeout_s", 300)
    monkeypatch.setattr(settings, "ollama_acting_timeout_s", 225)
    monkeypatch.setattr(settings, "ollama_repair_timeout_s", 120)
    monkeypatch.setattr(settings, "ollama_finalization_reserve_s", 150)
    assert _ollama_stage_timeout(remaining, repairing=repairing, finalizing=finalizing) == expected


def _budget_repair_itinerary() -> dict:
    draft = valid_itinerary()
    draft["request_summary"].update(travelers=2, budget_cny=1000)
    draft["budget_estimate"] = {
        "total_cny": 1200,
        "breakdown": [
            {"item": "往返铁路（已核验）", "amount_cny": 400},
            {"item": "门票", "amount_cny": 100},
            {"item": "酒店", "amount_cny": 200},
            {"item": "餐饮估算", "amount_cny": 400},
            {"item": "其他费用（估算）", "amount_cny": 100},
        ],
    }
    return draft


def _assert_disclosed_budget_submission(result, total, limit, excess):
    assert result["status"] == "submitted"
    itinerary = result["itinerary"]
    assert itinerary["budget_estimate"]["total_cny"] == total
    assert itinerary["request_summary"]["budget_cny"] == limit
    assert any(issue.startswith("budget_exceeded:") for issue in result["issues"])
    overage = next(a for a in itinerary["advisories"] if a.get("code") == "budget_exceeded")
    assert (overage["actual"], overage["expected"], overage["excess"]) == (total, limit, excess)
    events = replay(result["trace_path"])
    final = next(event for event in reversed(events) if event["event"] == "output_validated")
    assert final["schema_ok"] is True and final["issues"] == []
    assert final["evidence_status"] == "pending"
    assert any(issue.startswith("budget_exceeded:") for issue in final["warnings"])
    assert events[-1]["event"] == "run_end" and events[-1]["status"] == "submitted"
    assert not any(event.get("kind") == "repair" for event in events)


@pytest.mark.asyncio
async def test_over_budget_plan_preserves_all_costs_and_discloses_sources_without_repair(
    tmp_path, fake_llm_factory
):
    draft = valid_itinerary()
    draft["request_summary"].update(travelers=2, budget_cny=5000)
    draft["budget_estimate"] = {"total_cny": 5066, "breakdown": [
        {"item": "往返铁路", "amount_cny": 480},
        {"item": "住宿", "amount_cny": 600},
        {"item": "餐饮", "amount_cny": 900},
        {"item": "门票及市内交通", "amount_cny": 300},
        {"item": "其他", "amount_cny": 2786},
    ]}
    llm = fake_llm_factory([
        (tool_call("budget-draft", "local__submit_answer", draft), None),
    ])
    result = await run_agent(
        "杭州预算5000元，超出可以，但请说明每项费用的依据",
        registry=registry(), llm=llm, enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )

    _assert_disclosed_budget_submission(result, 5066, 5000, 66)
    assert len(llm.calls) == 1
    assert legacy_budget_values(result["itinerary"]["budget_estimate"]) == legacy_budget_values(draft["budget_estimate"])
    provenance = [a for a in result["itinerary"]["advisories"] if a.get("code") == "budget_line_provenance"]
    assert len(provenance) == 5
    assert [a["status"] for a in provenance] == ["planning_estimate"] * 4 + ["unknown"]
    assert all(not a["sources"] for a in provenance)
    assert "未说明" in provenance[-1]["message"]
    assert any("费用来源未完整说明" in note for note in result["itinerary"]["unconfirmed"])
    for value in ("5066", "5000", "66", "2786", "未说明"):
        assert value in result["answer"]


@pytest.mark.parametrize("revision_kind", ["empty", "unchanged", "total_only"])
@pytest.mark.asyncio
async def test_disclosed_budget_does_not_request_ineffective_cost_revisions(
    tmp_path, fake_llm_factory, revision_kind
):
    draft = _budget_repair_itinerary()
    changes = {
        "empty": [],
        "unchanged": [{"path": "/budget_estimate/breakdown/3/amount_cny", "value": 400}],
        "total_only": [{"path": "/budget_estimate/total_cny", "value": 1000}],
    }[revision_kind]
    llm = fake_llm_factory([
        (tool_call("budget-draft", "local__submit_answer", draft), None),
        (tool_call("unneeded-patch", "local__revise_answer", {
            "candidate_id": "should-not-be-used", "changes": changes,
        }), None),
    ])
    result = await run_agent(
        "杭州预算1000元",
        registry=registry(), llm=llm, enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )

    _assert_disclosed_budget_submission(result, 1200, 1000, 200)
    assert len(llm.calls) == 1 and len(llm.script) == 1
    assert legacy_budget_values(result["itinerary"]["budget_estimate"]) == legacy_budget_values(draft["budget_estimate"])


@pytest.mark.asyncio
async def test_disclosed_budget_does_not_consume_a_later_lower_cost_estimate(
    tmp_path, fake_llm_factory
):
    draft = _budget_repair_itinerary()
    llm = fake_llm_factory([
        (tool_call("budget-draft", "local__submit_answer", draft), None),
        (tool_call("unrequested-reduction", "local__revise_answer", {
            "candidate_id": "should-not-be-used", "changes": [
                {"path": "/budget_estimate/breakdown/3/amount_cny", "value": 350},
                {"path": "/budget_estimate/total_cny", "value": 1150},
            ],
        }), None),
    ])
    result = await run_agent(
        "杭州预算1000元",
        registry=registry(), llm=llm, enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )

    _assert_disclosed_budget_submission(result, 1200, 1000, 200)
    assert len(llm.calls) == 1 and len(llm.script) == 1
    assert legacy_budget_values(result["itinerary"]["budget_estimate"]) == legacy_budget_values(draft["budget_estimate"])
    rail = next(a for a in result["itinerary"]["advisories"]
                if a.get("code") == "budget_line_provenance" and "铁路" in a.get("item", ""))
    assert rail["status"] == "planning_estimate" and rail["sources"] == []


@pytest.mark.parametrize("repair_outcome", ["plain_text", "timeout"])
@pytest.mark.asyncio
async def test_disclosed_budget_finishes_without_waiting_for_unneeded_repair(
    tmp_path, fake_llm_factory, repair_outcome
):
    draft = _budget_repair_itinerary()

    class InterruptedBudgetRepairLLM(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            response = await super().complete(messages, tools, **kwargs)
            if len(self.calls) == 2 and repair_outcome == "timeout":
                raise TimeoutError("unneeded budget repair timed out")
            return response

    llm = InterruptedBudgetRepairLLM([
        (tool_call("budget-draft", "local__submit_answer", draft), None),
        ({"role": "assistant", "content": "暂时无法安全调整预算。"}, None),
    ])
    result = await run_agent(
        "杭州预算1000元",
        registry=registry(), llm=llm, enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )

    _assert_disclosed_budget_submission(result, 1200, 1000, 200)
    assert len(llm.calls) == 1 and len(llm.script) == 1
    assert legacy_budget_values(result["itinerary"]["budget_estimate"]) == legacy_budget_values(draft["budget_estimate"])


@pytest.mark.asyncio
async def test_locked_costs_are_preserved_in_disclosed_over_budget_submission(
    tmp_path, fake_llm_factory
):
    draft = valid_itinerary()
    draft["request_summary"].update(travelers=2, budget_cny=1000)
    draft["budget_estimate"] = {
        "total_cny": 1200,
        "breakdown": [
            {"item": "往返铁路（已核验）", "amount_cny": 400},
            {"item": "景区门票", "amount_cny": 300},
            {"item": "酒店", "amount_cny": 400},
            {"item": "午餐", "amount_cny": 100},
        ],
    }
    llm = fake_llm_factory([
        (tool_call("locked-budget", "local__submit_answer", draft), None),
    ])
    result = await run_agent(
        "杭州预算1000元，午餐已订",
        registry=registry(), llm=llm, enable_planning=False,
        trace=Trace(trace_dir=str(tmp_path)),
    )

    _assert_disclosed_budget_submission(result, 1200, 1000, 200)
    assert len(llm.calls) == 1
    assert legacy_budget_values(result["itinerary"]["budget_estimate"]) == legacy_budget_values(draft["budget_estimate"])


def test_budget_repair_protects_mixed_verified_and_paid_cost_labels():
    labels = [
        "车费", "地铁", "公交", "票", "房", "rail", "train", "ticket", "fare",
        "flight", "transport", "hotel", "lodging", "room", "accommodation", "stay",
        "paid", "booked", "fixed", "verified", "quote", "餐饮和rail混合估算",
        "餐饮加门票", "已付午餐",
        "午餐", "备用金", "其他费用（估算）",
    ]
    draft = valid_itinerary()
    draft["request_summary"]["budget_cny"] = 1000
    draft["budget_estimate"] = {
        "total_cny": len(labels),
        "breakdown": [
            {"item": label, "amount_cny": 1} for label in labels
        ],
    }
    candidates = AnswerCandidates()
    candidate_id = candidates.save("budget", draft)

    paths = candidates.restrict_budget_repair(
        candidate_id,
        {"code": "budget_exceeded", "path": "/budget_estimate"},
        food_cost_locked=True,
    )

    assert paths == {
        "/budget_estimate/total_cny",
        f"/budget_estimate/breakdown/{len(labels) - 2}/amount_cny",
        f"/budget_estimate/breakdown/{len(labels) - 1}/amount_cny",
    }
    task = candidates.repair_task(candidate_id)
    assert task["context"]["/budget_estimate"] == draft["budget_estimate"]
    assert all(
        f"/budget_estimate/breakdown/{index}/amount_cny" not in task["allowed_paths"]
        for index, label in enumerate(labels[:-2])
    )
    with pytest.raises(ValueError, match="只能修改"):
        candidates.resolve({
            "candidate_id": candidate_id,
            "changes": [{"path": "/budget_estimate/breakdown/0/amount_cny", "value": 0}],
        })
    with pytest.raises(ValueError, match="只能修改"):
        candidates.resolve({
            "candidate_id": candidate_id,
            "changes": [{"path": "/request_summary/budget_cny", "value": 2000}],
        })
    for path, value in [
        ("/travel_quotes", [{"category": "hotel", "status": "exact", "amount": 1,
                              "source_url": "https://example.invalid/fabricated-price"}]),
        ("/transport", [{"mode": "train", "source": {"kind": "tool",
                           "tool": "rail__get-tickets", "evidence_id": "fabricated-fare"}}]),
    ]:
        with pytest.raises(ValueError, match="只能修改"):
            candidates.resolve({"candidate_id": candidate_id, "changes": [{"path": path, "value": value}]})
    assert candidates.payloads[candidate_id] == draft


@pytest.mark.parametrize(("user_text", "locked"), [
    ("午餐已订", True),
    ("午餐固定50元", True),
    ("餐饮至少100元", True),
    ("午餐不少于100元", True),
    ("餐饮不低于100元", True),
    ("午餐最低100元", True),
    ("餐饮不得调整", True),
    ("安排至少一顿午餐", False),
])
def test_locked_meal_cost_detection_requires_a_cost_constraint(user_text, locked):
    from agent.runtime.orchestrator import _has_locked_meal_cost

    assert _has_locked_meal_cost([{"role": "user", "content": user_text}]) is locked
