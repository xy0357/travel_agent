"""Regression tests for flight travel-only days, open-hours guards, and Chengdu margin."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import date
from typing import Any

import pytest

from agent.config import PROJECT_ROOT
from agent.itinerary.assembler import (
    SightPlanContext,
    _clean_sight_name,
    _filter_model_notes,
    assemble_provisional_itinerary,
    build_sight_plan_messages,
    finalize_assembled_itinerary,
    supports_deterministic_assembly,
)
from agent.itinerary.attractions import matching_rules, rule_conflicts
from agent.itinerary.experience import apply_safe_break_repairs, experience_findings
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.review import quality_findings
from agent.itinerary.schedule import route_schedule_check
from agent.itinerary.validation import check_itinerary


def _tool_msg(tool: str, data: Any, call_id: str, *, ok: bool = True) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps({"ok": ok, "tool": tool, "data": data}, ensure_ascii=False),
    }


def _flight_messages_lhasa() -> tuple[str, list[dict[str, Any]]]:
    query = "2026年11月29日至2026年12月2日，从深圳出发去拉萨玩4天，2人，想去布达拉宫和大昭寺。"
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": query},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "w1",
                    "type": "function",
                    "function": {
                        "name": "open_meteo__weather_forecast",
                        "arguments": json.dumps(
                            {
                                "latitude": 29.65,
                                "longitude": 91.11,
                                "start_date": "2026-11-29",
                                "end_date": "2026-12-02",
                                "timezone": "Asia/Shanghai",
                            }
                        ),
                    },
                },
                {
                    "id": "f1",
                    "type": "function",
                    "function": {
                        "name": "data__flyai_flights",
                        "arguments": json.dumps(
                            {"dep_city": "深圳", "arr_city": "拉萨", "dep_date": "2026-11-29"}
                        ),
                    },
                },
                {
                    "id": "f2",
                    "type": "function",
                    "function": {
                        "name": "data__flyai_flights",
                        "arguments": json.dumps(
                            {"dep_city": "拉萨", "arr_city": "深圳", "dep_date": "2026-12-02"}
                        ),
                    },
                },
            ],
        },
        _tool_msg(
            "open_meteo__weather_forecast",
            {
                "daily": {
                    "time": ["2026-11-29", "2026-11-30", "2026-12-01", "2026-12-02"],
                    "weather_code": [0, 1, 0, 1],
                    "temperature_2m_min": [-5.0, -4.0, -4.0, -5.0],
                    "temperature_2m_max": [11.0, 12.0, 11.0, 10.0],
                }
            },
            "w1",
        ),
        _tool_msg(
            "data__flyai_flights",
            {
                "origin": "深圳",
                "destination": "拉萨",
                "dep_date": "2026-11-29",
                "flights": [
                    {
                        "flight_no": "TV9918",
                        "airline": "西藏航空",
                        "journey_type": "直达",
                        "dep_airport": "宝安国际机场",
                        "arr_airport": "贡嘎国际机场",
                        "dep_time": "13:10",
                        "arr_time": "19:05",
                        "duration_min": 355,
                        "price_cny": 1528.0,
                    }
                ],
            },
            "f1",
        ),
        _tool_msg(
            "data__flyai_flights",
            {
                "origin": "拉萨",
                "destination": "深圳",
                "dep_date": "2026-12-02",
                "flights": [
                    {
                        "flight_no": "TV9917",
                        "airline": "西藏航空",
                        "journey_type": "直达",
                        "dep_airport": "贡嘎国际机场",
                        "arr_airport": "宝安国际机场",
                        "dep_time": "07:10",
                        "arr_time": "12:10",
                        "duration_min": 300,
                        "price_cny": 1828.0,
                    }
                ],
            },
            "f2",
        ),
    ]
    return query, messages


def test_clean_sight_name_handles_traditional_characters_and_yu_conjunction():
    assert _clean_sight_name("與甘丹寺", "拉萨") == "甘丹寺"
    assert _clean_sight_name("羅布林卡", "拉萨") == "罗布林卡"
    assert _clean_sight_name("布達拉宮與大昭寺", "拉萨") == "布达拉宫"
    assert _clean_sight_name("寬窄巷子", "成都") == "宽窄巷子"


def test_filter_model_notes_rewrites_early_clock_arrival_notes():
    ctx = SightPlanContext(
        query="成都3天，想去大熊猫繁育研究基地",
        dates=("2026-11-30", "2026-12-01", "2026-12-02"),
        origin="深圳",
        destination="成都",
        travelers=1,
        budget_cny=3000.0,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=2,
        max_sights=3,
        required_places=("大熊猫繁育研究基地",),
        weathers=(None, None, None),
    )
    notes = _filter_model_notes(
        ["大熊猫繁育研究基地建议早上 7:30 前到达以确保最佳观赏效果。"],
        ctx,
        [],
    )
    assert len(notes) == 1
    assert "7:30" not in notes[0]
    assert "建议上午尽早出发入园" in notes[0]


def test_flight_late_arrival_and_early_departure_create_travel_only_rest_days():
    query, messages = _flight_messages_lhasa()
    ctx = supports_deterministic_assembly(query, messages)
    assert ctx is not None and ctx.flight_preferred

    prompt_msgs = build_sight_plan_messages(messages, ctx)
    instruction = prompt_msgs[-1]["content"]
    assert "19:05" in instruction
    assert "07:10" in instruction

    raw_plan = {
        "days": [
            {
                "sights": [{"name": "哲蚌寺", "tips": "藏传佛教名寺，上午或午后前往参观。"}],
                "meal_tip": "尝藏面与酥油茶，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "布达拉宫", "tips": "红白宫建筑群庄严雄伟，需提前实名预约参观。"},
                    {"name": "色拉寺", "tips": "下午可观摩僧人辩经，体验传统藏文化。"},
                ],
                "meal_tip": "八廓街附近品尝藏餐与甜茶，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "大昭寺", "tips": "藏传佛教圣地，可在门前广场与八廓街顺路感受氛围。"},
                    {"name": "羅布林卡", "tips": "高原园林清幽典雅，适合白天漫步赏景。"},
                ],
                "meal_tip": "大昭寺周边体验牦牛肉火锅或藏面，现场按口味自选。",
            },
            {
                "sights": [{"name": "與甘丹寺", "tips": "沿山脊修建的古寺建筑，视野开阔。"}],
                "meal_tip": "市区简餐后前往机场，现场按口味自选。",
            },
        ],
        "lodging_area": "大昭寺/八廓街片区",
        "notes": ["布达拉宫需提前实名预约。"],
    }

    itinerary = assemble_provisional_itinerary(raw_plan, ctx, messages)
    day0_items = itinerary["days"][0]["items"]
    day3_items = itinerary["days"][3]["items"]
    assert len(day0_items) == 1
    assert day0_items[0]["kind"] == "rest"
    assert day0_items[0]["time_slot"] == "20:05-21:05"
    assert len(day3_items) == 1
    assert day3_items[0]["kind"] == "rest"
    assert day3_items[0]["time_slot"] == "04:10-05:10"
    assert "05:10 前抵达" in day3_items[0]["tips"]

    # Day 1 is Monday 2026-11-30: 布达拉宫 must move to Tuesday 2026-12-01 >= 09:30.
    day1_sights = [
        item for item in itinerary["days"][1]["items"]
        if item["kind"] in {"attraction", "activity"}
    ]
    day2_sights = [
        item for item in itinerary["days"][2]["items"]
        if item["kind"] in {"attraction", "activity"}
    ]
    assert not any(item["title"] == "布达拉宫" for item in day1_sights)
    potala_item = next(item for item in day2_sights if item["title"] == "布达拉宫")
    p_sh, p_sm = map(int, potala_item["time_slot"].split("-", 1)[0].split(":"))
    assert p_sh * 60 + p_sm >= 9 * 60 + 30

    norbu_item = next(
        item for d in (1, 2) for item in itinerary["days"][d]["items"] if item["title"] == "罗布林卡"
    )
    n_eh, n_em = map(int, norbu_item["time_slot"].split("-", 1)[1].split(":"))
    assert n_eh * 60 + n_em <= 18 * 60

    active_sights = [
        item["title"]
        for d in (1, 2)
        for item in itinerary["days"][d]["items"]
        if item["kind"] in {"attraction", "activity"}
    ]
    assert "布达拉宫" in active_sights
    assert "大昭寺" in active_sights
    assert "罗布林卡" in active_sights

    repaired = apply_safe_break_repairs(itinerary, query=query, messages=messages)
    assert len(repaired["days"][0]["items"]) == 1
    assert len(repaired["days"][3]["items"]) == 1
    assert experience_findings(repaired, query) == []

    rendered, _ = finalize_output(repaired, messages, render_answer=True)
    checked = check_itinerary(
        rendered,
        query=query,
        require_experience=False,
        messages=messages,
    )
    assert checked["valid"] is True, checked["issues"]


@pytest.mark.parametrize("run_id", ["872338043e4f", "8ae5e964cd43"])
def test_real_lhasa_run_messages_replay_cleanly_if_present(run_id):
    msg_path = PROJECT_ROOT / "runs" / f"{run_id}.messages.json"
    if not msg_path.is_file():
        pytest.skip(f"local ignored Lhasa QA run log {run_id} not present")
    messages = json.loads(msg_path.read_text(encoding="utf-8"))
    query = next(
        str(m.get("content") or "")
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user"
    )
    ctx = supports_deterministic_assembly(query, messages)
    assert ctx is not None
    raw_plan = {
        "days": [
            {"sights": [{"name": "哲蚌寺", "tips": "传统古寺建筑风貌。"}], "meal_tip": "藏餐自选，现场按口味自选。"},
            {"sights": [{"name": "布达拉宫", "tips": "宫殿建筑群，提前预约入场。"}, {"name": "大昭寺", "tips": "圣城核心寺院体验。"}], "meal_tip": "藏餐与甜茶，现场按口味自选。"},
            {"sights": [{"name": "色拉寺", "tips": "下午辩经体验较具特色。"}, {"name": "羅布林卡", "tips": "藏式园林景观。"}], "meal_tip": "当地风味小吃，现场按口味自选。"},
            {"sights": [{"name": "大昭寺", "tips": "八廓街周边散步。"}], "meal_tip": "简餐，现场按口味自选。"},
        ],
        "lodging_area": "大昭寺片区",
        "notes": [],
    }
    provisional = assemble_provisional_itinerary(raw_plan, ctx, messages)
    assert provisional["days"][0]["items"][0]["kind"] == "rest"
    assert provisional["days"][-1]["items"][0]["kind"] == "rest"
    assert not any(
        item.get("title") == "布达拉宫"
        for item in provisional["days"][1]["items"]
    )
    rendered, _ = finalize_output(provisional, messages, render_answer=True)
    assert rendered.get("attraction_rules"), "expected Lhasa official attraction_rules to populate"
    checked = check_itinerary(
        rendered,
        query=query,
        require_experience=True,
        messages=messages,
    )
    assert checked["valid"] is True, checked["issues"]


def test_journey_boundary_conflicts_catch_unplaced_lunch_and_allow_airport_prep():
    query, messages = _flight_messages_lhasa()
    ctx = supports_deterministic_assembly(query, messages)
    assert ctx is not None
    itinerary = assemble_provisional_itinerary(
        {
            "days": [
                {"sights": [], "meal_tip": "自选"},
                {"sights": [{"name": "布达拉宫", "tips": "宫殿建筑群，预约游览。"}, {"name": "色拉寺", "tips": "藏传寺院文化。"}], "meal_tip": "现场按口味自选"},
                {"sights": [{"name": "大昭寺", "tips": "核心寺院游览。"}, {"name": "罗布林卡", "tips": "园林休闲漫步。"}], "meal_tip": "现场按口味自选"},
                {"sights": [], "meal_tip": "自选"},
            ],
            "lodging_area": "大昭寺片区",
            "notes": [],
        },
        ctx,
        messages,
    )

    from agent.schemas import Itinerary

    broken = deepcopy(itinerary)
    broken["days"][0]["items"] = [
        {
            "time_slot": "12:00-13:00",
            "title": "午餐（就近自选）",
            "kind": "meal",
            "duration_min": 60,
            "geo": None,
            "place_ids": [],
            "fixed_time": False,
            "tips": "拉萨特色午餐。",
            "source": {"kind": "inference", "tool": None, "confidence": 0.7},
        }
    ]
    conflicts, _ = route_schedule_check(Itinerary.model_validate(broken), messages=messages)
    codes = {c["code"] for c in conflicts}
    assert "arrival_after_activity" in codes

    # Also verify early_unplaced triggers when a placed evening sight coexists with an early unplaced lunch.
    broken_mixed = deepcopy(broken)
    broken_mixed["days"][0]["items"].append(
        {
            "time_slot": "20:05-21:05",
            "title": "八廓街",
            "kind": "attraction",
            "duration_min": 60,
            "geo": {"lng": 91.13, "lat": 29.65},
            "place_ids": ["p-barkhor"],
            "fixed_time": False,
            "tips": "拉萨古街晚间漫步。",
            "source": {"kind": "tool", "tool": "data__amap_poi_search", "evidence_id": "poi-barkhor"},
        }
    )
    mixed_conflicts, _ = route_schedule_check(Itinerary.model_validate(broken_mixed), messages=messages)
    assert any(c["code"] == "arrival_after_activity" for c in mixed_conflicts)

    clean_conflicts, _ = route_schedule_check(Itinerary.model_validate(itinerary), messages=messages)
    assert not any(c["code"] in {"arrival_after_activity", "departure_before_activity_end"} for c in clean_conflicts)


def test_late_venue_visit_flags_nocturnal_temples_and_allows_night_streets():
    query, messages = _flight_messages_lhasa()
    ctx = supports_deterministic_assembly(query, messages)
    assert ctx is not None
    itinerary = assemble_provisional_itinerary(
        {
            "days": [
                {"sights": [], "meal_tip": "自选"},
                {"sights": [{"name": "布达拉宫", "tips": "预约参观。"}, {"name": "色拉寺", "tips": "下午游览。"}], "meal_tip": "现场按口味自选"},
                {"sights": [{"name": "大昭寺", "tips": "白天游览。"}, {"name": "罗布林卡", "tips": "园林游览。"}], "meal_tip": "现场按口味自选"},
                {"sights": [], "meal_tip": "自选"},
            ],
            "lodging_area": "大昭寺片区",
            "notes": [],
        },
        ctx,
        messages,
    )
    itinerary["days"][1]["items"].append(
        {
            "time_slot": "20:00-21:00",
            "title": "哲蚌寺",
            "kind": "attraction",
            "duration_min": 60,
            "geo": None,
            "place_ids": [],
            "fixed_time": False,
            "tips": "古寺景观。",
            "source": {"kind": "inference", "tool": None, "confidence": 0.7},
        }
    )
    rev_codes = {f["code"] for f in quality_findings(itinerary, query)}
    assert "late_venue_visit" in rev_codes

    checked = check_itinerary(itinerary, query=query, require_experience=False, messages=messages)
    assert any(err["code"] == "late_venue_visit" for err in checked["field_errors"])

    street_itinerary = deepcopy(itinerary)
    street_itinerary["days"][1]["items"][-1].update({"time_slot": "19:30-20:30", "title": "八廓街"})
    street_checked = check_itinerary(street_itinerary, query=query, require_experience=False, messages=messages)
    assert not any(err["code"] == "late_venue_visit" for err in street_checked["field_errors"])


def test_chengdu_arrival_station_exit_margin_keeps_over_20_min_slack():
    query = "从深圳出发去成都玩3天，2026年11月30日至2026年12月2日，1人"
    messages = [
        {"role": "user", "content": query},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "w1", "type": "function", "function": {"name": "open_meteo__weather_forecast", "arguments": json.dumps({"latitude": 30.65, "longitude": 104.06, "start_date": "2026-11-30", "end_date": "2026-12-02", "timezone": "Asia/Shanghai"})}},
                {"id": "r1", "type": "function", "function": {"name": "rail__get-tickets", "arguments": json.dumps({"fromStation": "深圳", "toStation": "成都", "date": "2026-11-30"})}},
                {"id": "r2", "type": "function", "function": {"name": "rail__get-tickets", "arguments": json.dumps({"fromStation": "成都", "toStation": "深圳", "date": "2026-12-02"})}},
                {"id": "a_arr", "type": "function", "function": {"name": "data__amap_route", "arguments": json.dumps({"mode": "transit", "origin": "104.14,30.62", "destination": "104.04,30.64"})}},
            ],
        },
        _tool_msg(
            "open_meteo__weather_forecast",
            {
                "daily": {
                    "time": ["2026-11-30", "2026-12-01", "2026-12-02"],
                    "weather_code": [1, 2, 1],
                    "temperature_2m_min": [7.0, 8.0, 7.0],
                    "temperature_2m_max": [14.0, 15.0, 14.0],
                }
            },
            "w1",
        ),
        _tool_msg(
            "rail__get-tickets",
            [
                {
                    "train_no": "G2942",
                    "start_train_code": "G2942",
                    "from_station": "深圳北",
                    "to_station": "成都东",
                    "start_time": "07:03",
                    "arrive_time": "14:46",
                    "lishi": "07:43",
                    "start_date": "2026-11-30",
                    "arrive_date": "2026-11-30",
                    "prices": [{"seat_name": "二等座", "price": 770.5, "num": "有"}],
                }
            ],
            "r1",
        ),
        _tool_msg(
            "rail__get-tickets",
            [
                {
                    "train_no": "G2941",
                    "start_train_code": "G2941",
                    "from_station": "成都东",
                    "to_station": "深圳北",
                    "start_time": "15:09",
                    "arrive_time": "22:59",
                    "lishi": "07:50",
                    "start_date": "2026-12-02",
                    "arrive_date": "2026-12-02",
                    "prices": [{"seat_name": "二等座", "price": 770.5, "num": "有"}],
                }
            ],
            "r2",
        ),
        _tool_msg("data__amap_route", {"duration_min": 58, "distance_km": 12.4, "fare_cny": 4.0}, "a_arr"),
    ]
    ctx = supports_deterministic_assembly(query, messages)
    assert ctx is not None and ctx.outbound is not None
    itinerary = assemble_provisional_itinerary(
        {
            "days": [
                {"sights": [{"name": "武侯祠", "tips": "红墙竹影三国文化。"}, {"name": "春熙路", "tips": "太古里步行商圈。"}], "meal_tip": "现场按口味自选"},
                {"sights": [{"name": "成都大熊猫繁育研究基地", "tips": "上午游览。"}, {"name": "建设巷", "tips": "本地小吃体验。"}], "meal_tip": "现场按口味自选"},
                {"sights": [{"name": "文殊院", "tips": "古刹清幽。"}, {"name": "宽窄巷子", "tips": "历史街区漫步。"}], "meal_tip": "现场按口味自选"},
            ],
            "lodging_area": "春熙路片区",
            "notes": [],
        },
        ctx,
        messages,
    )
    itinerary["days"][0]["items"][0]["place_ids"] = ["p-wuhou"]
    itinerary["transport"].append(
        {
            "day_index": 0,
            "mode": "transit",
            "from_name": ctx.outbound.to_station,
            "to_name": "武侯祠",
            "to_place_id": "p-wuhou",
            "duration_min": 58,
            "fare_cny": 4.0,
            "status": "verified",
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "a_arr"},
        }
    )
    finalized = finalize_assembled_itinerary(itinerary, query=query, messages=messages)
    first_slot = finalized["days"][0]["items"][0]["time_slot"]
    start_hhmm = first_slot.split("-", 1)[0]
    sh, sm = map(int, start_hhmm.split(":"))
    # 14:46 + 58 = 15:44 -> +25 exit margin -> >= 16:10 (26+ min real slack).
    assert sh * 60 + sm >= 16 * 60 + 10

    # Also verify 32-min station transit (Chengdu East -> Chunxi Rd in QA run 79e562cfcdec) gets +25 min.
    itinerary["transport"][-1]["duration_min"] = 32
    finalized_fast = finalize_assembled_itinerary(itinerary, query=query, messages=messages)
    fast_hhmm = finalized_fast["days"][0]["items"][0]["time_slot"].split("-", 1)[0]
    fh, fm = map(int, fast_hhmm.split(":"))
    assert fh * 60 + fm >= 15 * 60 + 45


def test_lhasa_official_rules_catch_monday_closure_and_overtime():
    today = date(2026, 11, 27)
    bad = {
        "request_summary": {"destination": "拉萨"},
        "days": [
            {
                "date": "2026-11-30",
                "items": [
                    {"title": "布达拉宫", "kind": "attraction", "time_slot": "08:30-11:05"},
                    {"title": "罗布林卡", "kind": "attraction", "time_slot": "16:20-18:30"},
                ],
            }
        ],
    }
    rules, conflicts = rule_conflicts(bad, today=today)
    assert len(rules) == 2
    assert all(r["status"] == "current" for r in rules)
    assert len(conflicts) == 2

    ok = {
        "request_summary": {"destination": "拉萨"},
        "days": [
            {
                "date": "2026-12-01",
                "items": [
                    {"title": "布达拉宫", "kind": "attraction", "time_slot": "09:30-12:00"},
                    {"title": "罗布林卡", "kind": "attraction", "time_slot": "16:00-17:50"},
                ],
            }
        ],
    }
    ok_rules = matching_rules(ok, today=today)
    assert len(ok_rules) == 2
    _, ok_conflicts = rule_conflicts(ok, today=today)
    assert ok_conflicts == []


def test_schedule_catches_split_meal_around_long_transit_and_assembler_keeps_it_contiguous():
    from agent.schemas import Itinerary

    payload = {
        "answer": "拉萨行程。",
        "request_summary": {
            "origin": "深圳",
            "destination": "拉萨",
            "travelers": 2,
            "start_date": "2026-11-29",
            "preferences": ["布达拉宫", "大昭寺"],
        },
        "days": [
            {
                "date": "2026-12-01",
                "weather": {"text": "晴", "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "w1"}},
                "items": [
                    {
                        "time_slot": "08:30-11:00",
                        "title": "哲蚌寺",
                        "kind": "attraction",
                        "duration_min": 150,
                        "geo": {"lng": 91.05, "lat": 29.67},
                        "place_ids": ["p-drepung"],
                        "fixed_time": False,
                        "tips": "上午游览哲蚌寺。",
                        "source": {"kind": "tool", "tool": "data__amap_poi_search", "evidence_id": "poi1"},
                    },
                    {
                        "time_slot": "12:00-13:00",
                        "title": "午餐（就近自选）",
                        "kind": "meal",
                        "duration_min": 60,
                        "place_ids": [],
                        "fixed_time": False,
                        "tips": "现场按口味自选。",
                        "source": {"kind": "inference", "confidence": 0.7},
                    },
                    {
                        "time_slot": "14:00-15:48",
                        "title": "色拉寺",
                        "kind": "attraction",
                        "duration_min": 108,
                        "geo": {"lng": 91.13, "lat": 29.69},
                        "place_ids": ["p-sera"],
                        "fixed_time": False,
                        "tips": "下午观摩辩经。",
                        "source": {"kind": "tool", "tool": "data__amap_poi_search", "evidence_id": "poi2"},
                    },
                ],
            }
        ],
        "transport": [
            {
                "day_index": 0,
                "mode": "transit",
                "from_name": "哲蚌寺",
                "to_name": "色拉寺",
                "from_place_id": "p-drepung",
                "to_place_id": "p-sera",
                "duration_min": 102,
                "fare_cny": 4.0,
                "status": "verified",
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r-ds"},
            }
        ],
        "map_places": [
            {"id": "p-drepung", "name": "哲蚌寺", "geo": {"lng": 91.05, "lat": 29.67}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_poi_search", "evidence_id": "poi1"}},
            {"id": "p-sera", "name": "色拉寺", "geo": {"lng": 91.13, "lat": 29.69}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_poi_search", "evidence_id": "poi2"}},
        ],
        "unconfirmed": [],
    }
    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload))
    assert any(c["code"] == "gap_insufficient" for c in conflicts)

    query, messages = _flight_messages_lhasa()
    ctx = supports_deterministic_assembly(query, messages)
    assert ctx is not None
    built = assemble_provisional_itinerary(
        {
            "days": [
                {"sights": [], "meal_tip": "自选"},
                {"sights": [{"name": "哲蚌寺", "tips": "上午参观。"}, {"name": "色拉寺", "tips": "下午辩经。"}], "meal_tip": "现场按口味自选"},
                {"sights": [{"name": "布达拉宫", "tips": "预约参观。"}, {"name": "大昭寺", "tips": "圣地朝拜。"}], "meal_tip": "现场按口味自选"},
                {"sights": [], "meal_tip": "自选"},
            ],
            "lodging_area": "大昭寺片区",
            "notes": [],
        },
        ctx,
        messages,
    )
    built["days"][1]["items"][0]["place_ids"] = ["p-drepung"]
    built["days"][1]["items"][-1]["place_ids"] = ["p-sera"]
    built["days"][2]["items"][0]["place_ids"] = ["p-potala"]
    built["days"][2]["items"][-1]["place_ids"] = ["p-jokhang"]
    built["transport"].append(
        {
            "day_index": 1,
            "mode": "transit",
            "from_name": "哲蚌寺",
            "to_name": "色拉寺",
            "from_place_id": "p-drepung",
            "to_place_id": "p-sera",
            "duration_min": 102,
            "fare_cny": 4.0,
            "status": "verified",
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r-ds"},
        }
    )
    finalized_ds = finalize_assembled_itinerary(built, query=query, messages=messages)
    d1_items = finalized_ds["days"][1]["items"]
    assert d1_items[1]["kind"] == "meal"
    d1_s0_end = sum(int(x) * m for x, m in zip(d1_items[0]["time_slot"].split("-")[1].split(":"), (60, 1)))
    d1_lunch_start = sum(int(x) * m for x, m in zip(d1_items[1]["time_slot"].split("-")[0].split(":"), (60, 1)))
    d1_lunch_end = sum(int(x) * m for x, m in zip(d1_items[1]["time_slot"].split("-")[1].split(":"), (60, 1)))
    d1_s1_start = sum(int(x) * m for x, m in zip(d1_items[2]["time_slot"].split("-")[0].split(":"), (60, 1)))
    assert max(d1_lunch_start - d1_s0_end, d1_s1_start - d1_lunch_end) >= 112


@pytest.mark.asyncio
async def test_finish_repair_limit_omits_generated_answer_when_failed(tmp_path, sample_itinerary):
    from agent.integrations.registry import build_test_registry
    from agent.itinerary.repairs import AnswerCandidates, RepairState
    from agent.runtime import orchestrator
    from agent.runtime.guard import RunGuard
    from agent.runtime.trace import Trace

    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["origin"] = None
    draft["answer"] = "行程已生成：杭州 · 1天 · 2人。"
    candidates = AnswerCandidates()
    cid = candidates.save("c1", draft)
    repair = RepairState()
    repair.rejected({"candidate_id": cid, "field_errors": [{"code": "schedule_conflict", "path": "/days/0/items/0/time_slot"}]})
    guard = RunGuard()
    guard.recovery.attempts = guard.recovery.limit
    trace = Trace(trace_dir=str(tmp_path))

    result = await orchestrator._finish_repair_limit(
        query="杭州游览",
        messages=[{"role": "user", "content": "杭州游览"}],
        candidates=candidates,
        repair=repair,
        registry=build_test_registry(),
        trace=trace,
        guard=guard,
        step=2,
        plan=None,
        memory_run=None,
        provider=object(),
    )
    assert result is not None
    assert result["status"] == "failed"
    assert "行程已生成" not in result["answer"]
