"""Regression tests for P0 multi-turn rail shift, sight deletion/dedup, and lodging/seat contracts."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from agent.itinerary.assembler import (
    RailOption,
    select_best_rail_option,
    select_roundtrip_rail_pair,
)
from agent.itinerary.partial_patch import try_partial_itinerary_patch
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.rendering import render_itinerary_answer
from agent.itinerary.validation import check_itinerary
from agent.planning.intent import parse_intent
from agent.planning.models import PlanStep, TaskPlan
from agent.planning.research import (
    _centered_rail_window,
    _find_cached_rail_result,
    collect_required_facts,
)
from agent.runtime.finalization import active_previous_itinerary
from agent.runtime.orchestrator import (
    _append_rail_shift_miss_disclosure,
    _resolved_rail_shift_targets,
)


def _future_dates() -> tuple[str, str]:
    today = datetime.now().astimezone().date()
    return (today + timedelta(days=3)).isoformat(), (today + timedelta(days=4)).isoformat()


def _rail_msg(
    ev_id: str,
    travel_date: str,
    from_station: str,
    to_station: str,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    args = {"date": travel_date, "fromStation": from_station, "toStation": to_station}
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": ev_id,
                    "type": "function",
                    "function": {
                        "name": "rail__get-tickets",
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": ev_id,
            "name": "rail__get-tickets",
            "content": json.dumps(
                {
                    "ok": True,
                    "tool": "rail__get-tickets",
                    "data": rows,
                    "meta": {"fetched_at": "2026-11-20T00:00:00Z"},
                },
                ensure_ascii=False,
            ),
        },
    ]


def _make_2d_hangzhou_itinerary(*, extra_sight_end: str = "16:20", fixed_last: bool = False) -> dict[str, Any]:
    return {
        "title": "上海到杭州2日游",
        "request_summary": {
            "origin": "上海",
            "destination": "杭州",
            "days": 2,
            "start_date": "2026-11-21",
            "end_date": "2026-11-22",
            "travelers": 1,
            "budget_cny": 3000.0,
        },
        "days": [
            {
                "date": "2026-11-21",
                "title": "第1天 杭州经典游",
                "summary": "西湖与河坊街",
                "items": [
                    {
                        "time_slot": "08:00-08:48",
                        "kind": "transport",
                        "title": "上海虹桥站→杭州东站",
                        "duration_min": 48,
                        "tips": "乘坐G1221次（二等座），08:00出发、08:48到达，票价 ¥73/人。",
                        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"},
                    },
                    {
                        "time_slot": "09:30-11:30",
                        "kind": "attraction",
                        "title": "西湖",
                        "duration_min": 120,
                        "place_ids": ["P_XH"],
                        "tips": "沿湖漫步。",
                        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_xh"},
                    },
                    {
                        "time_slot": "13:30-16:00",
                        "kind": "attraction",
                        "title": "灵隐寺",
                        "duration_min": 150,
                        "place_ids": ["P_LYS"],
                        "tips": "游览灵隐飞来峰。",
                        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_lys"},
                    },
                ],
            },
            {
                "date": "2026-11-22",
                "title": "第2天 孤山与返程",
                "summary": "孤山与河坊街",
                "items": [
                    {
                        "time_slot": "09:00-11:00",
                        "kind": "attraction",
                        "title": "孤山",
                        "duration_min": 120,
                        "place_ids": ["P_GS"],
                        "tips": "游览孤山。",
                        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_gs"},
                    },
                    {
                        "time_slot": "11:30-12:30",
                        "kind": "meal",
                        "title": "杭州菜午饭（河坊街附近自选）",
                        "duration_min": 60,
                        "tips": "自选。",
                        "source": {"kind": "inference"},
                    },
                    {
                        "time_slot": f"13:30-{extra_sight_end}",
                        "kind": "attraction",
                        "title": "河坊街",
                        "duration_min": 150,
                        "fixed_time": fixed_last,
                        "place_ids": ["P_HFJ"],
                        "tips": "历史商业街区。",
                        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_hfj"},
                    },
                    {
                        "time_slot": "17:30-18:15",
                        "kind": "transport",
                        "title": "杭州东站→上海虹桥站",
                        "duration_min": 45,
                        "tips": "乘坐G1227次（二等座），17:30出发、18:15到达，票价 ¥73/人。",
                        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret"},
                    },
                ],
            },
        ],
        "transport": [
            {
                "mode": "rail",
                "day_index": 0,
                "from_name": "上海虹桥站",
                "to_name": "杭州东站",
                "departure_window": "08:00-08:48",
                "duration_min": 48,
                "status": "verified",
                "summary": "G1221 二等座 ¥73/人",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"},
            },
            {
                "mode": "transit",
                "day_index": 1,
                "from_name": "河坊街",
                "to_name": "杭州东站",
                "from_place_id": "P_HFJ",
                "to_place_id": "P_HZD",
                "departure_window": "16:25-16:55",
                "duration_min": 30,
                "status": "verified",
                "summary": "地铁前往杭州东站",
                "route_steps": [
                    {
                        "mode": "transit",
                        "from_name": "河坊街",
                        "to_name": "杭州东站",
                        "route_name": "地铁1号线",
                        "duration_min": 30,
                        "instruction": "乘坐地铁1号线至杭州东站",
                        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route_hz"},
                    }
                ],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route_hz"},
            },
            {
                "mode": "rail",
                "day_index": 1,
                "from_name": "杭州东站",
                "to_name": "上海虹桥站",
                "departure_window": "17:30-18:15",
                "duration_min": 45,
                "status": "verified",
                "summary": "G1227 二等座 ¥73/人",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret"},
            },
        ],
        "budget_estimate": {
            "total_cny": 550.0,
            "total_min_cny": 500.0,
            "total_max_cny": 600.0,
            "breakdown": [
                {"item": "去程高铁（G1221 二等座 × 1）", "min_cny": 73.0, "max_cny": 73.0, "basis": "tool"},
                {"item": "返程高铁（G1227 二等座 × 1）", "min_cny": 73.0, "max_cny": 73.0, "basis": "tool"},
                {"item": "餐饮与市内交通", "min_cny": 354.0, "max_cny": 454.0, "basis": "estimate"},
            ],
        },
        "lodging_strategy": "建议住凤起路地铁站周边。",
        "unconfirmed": [],
        "answer": "",
    }


def _rail_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out_rows = [
        {
            "start_train_code": "G1221",
            "start_date": "2026-11-21",
            "from_station": "上海虹桥",
            "to_station": "杭州东",
            "start_time": "08:00",
            "arrive_time": "08:48",
            "lishi": "00:48",
            "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}],
        }
    ]
    ret_rows = [
        {
            "start_train_code": "G1225",
            "start_date": "2026-11-22",
            "from_station": "杭州东",
            "to_station": "上海虹桥",
            "start_time": "16:50",
            "arrive_time": "17:35",
            "lishi": "00:45",
            "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}],
        },
        {
            "start_train_code": "G1227",
            "start_date": "2026-11-22",
            "from_station": "杭州东",
            "to_station": "上海虹桥",
            "start_time": "17:30",
            "arrive_time": "18:15",
            "lishi": "00:45",
            "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}],
        },
    ]
    return out_rows, ret_rows


def test_p0_1_centered_window_and_cache_bypass_for_relative_rail_shift():
    assert _centered_rail_window(
        (14, 21),
        {"target_min": 17 * 60, "earlier_than": 17 * 60 + 30, "later_than": None},
    ) == (15, 18)

    def _cached_msgs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        args = {
            "date": "2026-11-22",
            "fromStation": "杭州",
            "toStation": "上海",
            "earliestStartTime": 0,
            "latestStartTime": 24,
            "trainFilterFlags": "GD",
        }
        return [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "prev_ret",
                        "type": "function",
                        "function": {
                            "name": "rail__get-tickets",
                            "arguments": json.dumps(args, ensure_ascii=False),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "prev_ret",
                "name": "rail__get-tickets",
                "content": json.dumps({"ok": True, "data": rows}, ensure_ascii=False),
            },
        ]

    query_args = {
        "date": "2026-11-22",
        "fromStation": "杭州",
        "toStation": "上海",
        "earliestStartTime": 15,
        "latestStartTime": 18,
        "trainFilterFlags": "GD",
    }
    target = {"target_min": 17 * 60, "earlier_than": 17 * 60 + 30, "later_than": None}

    # Exact target earlier than 17:30 must NOT reuse cache that only holds >= 17:30 trains.
    stale_rows = [
        {
            "start_train_code": "G1227",
            "start_date": "2026-11-22",
            "from_station": "杭州东",
            "to_station": "上海虹桥",
            "start_time": "17:30",
            "arrive_time": "18:15",
            "lishi": "00:45",
            "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}],
        }
    ]
    assert _find_cached_rail_result(_cached_msgs(stale_rows), query_args, time_target=target) is None

    # Sold-out earlier train in cache also bypasses cache so 12306 is re-queried.
    sold_out_rows = [
        {
            "start_train_code": "G1223",
            "start_date": "2026-11-22",
            "from_station": "杭州东",
            "to_station": "上海虹桥",
            "start_time": "16:30",
            "arrive_time": "17:15",
            "lishi": "00:45",
            "prices": [{"seat_name": "二等座", "price": 73.0, "num": "无"}],
        }
    ]
    assert _find_cached_rail_result(_cached_msgs(sold_out_rows), query_args, time_target=target) is None

    # Available earlier train in cache hits normally.
    avail_rows = [
        {
            "start_train_code": "G1225",
            "start_date": "2026-11-22",
            "from_station": "杭州东",
            "to_station": "上海虹桥",
            "start_time": "16:50",
            "arrive_time": "17:35",
            "lishi": "00:45",
            "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}],
        }
    ]
    hit = _find_cached_rail_result(_cached_msgs(avail_rows), query_args, time_target=target)
    assert isinstance(hit, dict) and hit["data"][0]["start_train_code"] == "G1225"


@pytest.mark.asyncio
async def test_p0_1_collect_rail_step_falls_back_to_full_day_when_narrow_window_empty():
    d1, d2 = _future_dates()
    prev = _make_2d_hangzhou_itinerary()
    prev["request_summary"]["start_date"] = d1
    prev["request_summary"]["end_date"] = d2
    prev["days"][0]["date"] = d1
    prev["days"][1]["date"] = d2

    class FakeExec:
        guard = None
        trace = None
        registry = SimpleNamespace(get=lambda _n: None)

        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []
            self.messages: list[dict[str, Any]] = []

        async def __call__(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
            self.calls.append((tool_name, dict(args)))
            if tool_name == "rail__get-tickets" and args.get("fromStation") == "杭州":
                if args.get("earliestStartTime") == 0 and args.get("latestStartTime") == 24:
                    return {
                        "ok": True,
                        "data": [
                            {
                                "start_train_code": "G1225",
                                "start_date": d2,
                                "from_station": "杭州东",
                                "to_station": "上海虹桥",
                                "start_time": "16:50",
                                "arrive_time": "17:35",
                                "lishi": "00:45",
                                "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}],
                            }
                        ],
                    }
                return {
                    "ok": True,
                    "data": [
                        {
                            "start_train_code": "G1227",
                            "start_date": d2,
                            "from_station": "杭州东",
                            "to_station": "上海虹桥",
                            "start_time": "17:30",
                            "arrive_time": "18:15",
                            "lishi": "00:45",
                            "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}],
                        }
                    ],
                }
            return {
                "ok": True,
                "data": [
                    {
                        "start_train_code": "G1221",
                        "start_date": d1,
                        "from_station": "上海虹桥",
                        "to_station": "杭州东",
                        "start_time": "08:00",
                        "arrive_time": "08:48",
                        "lishi": "00:48",
                        "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}],
                    }
                ],
            }

    query = (
        f"{d1}至{d2}，从上海去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，想去西湖、灵隐寺、孤山、河坊街\n本次补充：返程高铁改早半小时"
    )
    slots = parse_intent(query)
    slots["current_date"] = datetime.now().astimezone().date().isoformat()
    plan = TaskPlan(
        goal=query,
        constraints=slots,
        steps=[PlanStep(id="s_rail", goal="rail", capability="rail")],
    )
    ex = FakeExec()
    token = active_previous_itinerary.set(prev)
    try:
        await collect_required_facts(query, plan, ex)
    finally:
        active_previous_itinerary.reset(token)

    ret_calls = [a for name, a in ex.calls if name == "rail__get-tickets" and a.get("fromStation") == "杭州"]
    assert len(ret_calls) >= 2
    assert any(a.get("earliestStartTime") == 0 and a.get("latestStartTime") == 24 for a in ret_calls)


def test_p0_1_partial_patch_shifts_flexible_day_items_and_blocks_locked_conflict():
    out_rows, ret_rows = _rail_rows()
    msgs = [
        *_rail_msg("rail_out", "2026-11-21", "上海", "杭州", out_rows),
        *_rail_msg("rail_ret", "2026-11-22", "杭州", "上海", ret_rows),
    ]
    base_q = (
        "2026年11月21日至2026年11月22日，从上海去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，想去西湖、灵隐寺、孤山、河坊街"
    )
    query = f"{base_q}\n本次补充：返程高铁改早半小时"

    # Flexible afternoon sight ending 16:20 would conflict with G1225 (16:50 depart - 40m = 16:10),
    # so P0.1 shifts it earlier cleanly.
    prev_flex = _make_2d_hangzhou_itinerary(extra_sight_end="16:20", fixed_last=False)
    patched = try_partial_itinerary_patch(query, prev_flex, msgs)
    assert patched is not None
    assert patched["transport"][-1]["departure_window"] == "16:50-17:35"
    assert "G1225" in patched["transport"][-1]["summary"]
    assert "二等座" in patched["transport"][-1]["summary"]
    hfj_slot = patched["days"][1]["items"][2]["time_slot"]
    assert hfj_slot.split("-")[1] <= "16:10"
    assert any("微调" in u or "调整第2天部分弹性活动时段" in u for u in patched["unconfirmed"])

    # If that late item is time-locked, the conflicting earlier train cannot stomp on it.
    prev_locked = _make_2d_hangzhou_itinerary(extra_sight_end="16:20", fixed_last=True)
    assert try_partial_itinerary_patch(query, prev_locked, msgs) is None


def test_p0_1_no_earlier_train_emits_disclosure_and_shift_target_prevents_revert():
    prev = _make_2d_hangzhou_itinerary()
    unchanged = deepcopy(prev)
    query = (
        "2026年11月21日至2026年11月22日，从上海去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，想去西湖、灵隐寺、孤山、河坊街\n本次补充：返程高铁改早半小时"
    )
    token = active_previous_itinerary.set(prev)
    try:
        targets = _resolved_rail_shift_targets(query, [{"role": "user", "content": query}])
        assert targets["return"]["earlier_than"] == 17 * 60 + 30
        _append_rail_shift_miss_disclosure(
            unchanged,
            query=query,
            request_messages=[{"role": "user", "content": query}],
        )
        assert any(u.startswith("原返程车次G1227") for u in unchanged["unconfirmed"])
        assert "原返程车次G1227" in unchanged["answer"]
    finally:
        active_previous_itinerary.reset(token)


@pytest.mark.parametrize("phrase", ["把孤山去掉", "去掉孤山", "不安排孤山"])
def test_p0_2_pure_sight_deletion_even_with_explicit_cap_and_excluded_check(phrase: str):
    out_rows, ret_rows = _rail_rows()
    msgs = [
        *_rail_msg("rail_out", "2026-11-21", "上海", "杭州", out_rows),
        *_rail_msg("rail_ret", "2026-11-22", "杭州", "上海", ret_rows),
    ]
    prev = _make_2d_hangzhou_itinerary(extra_sight_end="16:00")
    base_q = (
        "2026年11月21日至2026年11月22日，从上海去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，每天只安排2-3个景点，想去西湖、灵隐寺、孤山、河坊街"
    )
    follow_q = f"{base_q}\n本次补充：{phrase}"
    patched = try_partial_itinerary_patch(follow_q, prev, msgs)
    assert patched is not None, f"Expected deterministic patch for {phrase}"
    titles = [it["title"] for d in patched["days"] for it in d["items"]]
    assert "孤山" not in titles
    # Day 2 keeps remaining 1 sight without backfilling unrequested sights.
    d2_sights = [it["title"] for it in patched["days"][1]["items"] if it["kind"] == "attraction"]
    assert d2_sights == ["河坊街"]

    finalized, _ = finalize_output(patched, msgs, render_answer=True)
    checked = check_itinerary(finalized, query=follow_q, messages=msgs, require_experience=False)
    assert checked["valid"] is True, checked

    # Unpatched itinerary still containing 孤山 must fail validation with excluded_place_present.
    stale_check = check_itinerary(prev, query=follow_q, messages=msgs, require_experience=False)
    assert stale_check["valid"] is False
    assert any(err.get("code") == "excluded_place_present" for err in stale_check["field_errors"])


def test_p0_2_cross_day_duplicate_replacement_dedups_and_validation_rejects():
    prev = {
        "title": "成都2日游",
        "request_summary": {
            "origin": "重庆",
            "destination": "成都",
            "days": 2,
            "start_date": "2026-11-21",
            "end_date": "2026-11-22",
            "travelers": 1,
            "budget_cny": 2000.0,
        },
        "days": [
            {
                "date": "2026-11-21",
                "title": "第1天 成都",
                "summary": "熊猫基地与宽窄巷子",
                "items": [
                    {"time_slot": "09:00-12:00", "kind": "attraction", "title": "大熊猫繁育研究基地", "duration_min": 180, "tips": "看熊猫。", "source": {"kind": "inference"}},
                    {"time_slot": "13:30-16:00", "kind": "attraction", "title": "宽窄巷子", "duration_min": 150, "tips": "逛老街。", "source": {"kind": "inference"}},
                ],
            },
            {
                "date": "2026-11-22",
                "title": "第2天 成都",
                "summary": "武侯祠与杜甫草堂",
                "items": [
                    {"time_slot": "09:00-11:30", "kind": "attraction", "title": "成都武侯祠博物馆", "duration_min": 150, "tips": "三国遗迹。", "source": {"kind": "inference"}},
                    {"time_slot": "13:30-16:00", "kind": "attraction", "title": "杜甫草堂", "duration_min": 150, "tips": "诗歌文化。", "source": {"kind": "inference"}},
                ],
            },
        ],
        "transport": [],
        "budget_estimate": {
            "total_cny": 450.0,
            "total_min_cny": 400.0,
            "total_max_cny": 500.0,
            "breakdown": [{"item": "门票与市内交通", "min_cny": 400.0, "max_cny": 500.0, "basis": "estimate"}],
        },
        "lodging_strategy": "住春熙路地铁站附近。",
        "unconfirmed": [],
        "answer": "",
    }
    query = "2026-11-21至2026-11-22，从重庆去成都玩2天，1名成人，想去大熊猫繁育研究基地、宽窄巷子、武侯祠、杜甫草堂\n本次补充：把第1天的宽窄巷子换成武侯祠"
    patched = try_partial_itinerary_patch(query, prev, [])
    assert patched is not None
    d1_titles = [it["title"] for it in patched["days"][0]["items"]]
    d2_titles = [it["title"] for it in patched["days"][1]["items"]]
    assert "武侯祠" in d1_titles and "宽窄巷子" not in d1_titles
    assert all("武侯祠" not in t for t in d2_titles), f"Duplicate remained on Day 2: {d2_titles}"

    # An un-deduplicated itinerary with 武侯祠 on Day 1 & 成都武侯祠博物馆 on Day 2 must fail validation.
    dup = deepcopy(prev)
    dup["days"][0]["items"][1]["title"] = "武侯祠"
    checked = check_itinerary(dup, query=query, messages=[], require_experience=False)
    assert checked["valid"] is False
    assert any(err.get("code") == "duplicate_activity" for err in checked["field_errors"])


def test_p0_3_seat_class_tier_consistency_and_answer_disclosure():
    options = [
        RailOption("ev1", "2026-11-21", "G1229", "上海虹桥", "杭州东", "08:05", "08:50", 485, 530, 45, "商务座", 174.0, "有"),
        RailOption("ev1", "2026-11-21", "G1221", "上海虹桥", "杭州东", "08:25", "09:10", 505, 550, 45, "二等座", 54.0, "有"),
    ]
    best = select_best_rail_option(
        options,
        from_city="上海",
        to_city="杭州",
        direction="outbound",
        same_day=False,
        preferred_window=(7, 9),
        requested_seat="二等座",
    )
    assert best is not None and best.train_code == "G1221" and best.seat == "二等座"

    msgs = [
        *_rail_msg(
            "ev1",
            "2026-11-21",
            "上海",
            "杭州",
            [
                {
                    "start_train_code": "G1229",
                    "start_date": "2026-11-21",
                    "from_station": "上海虹桥",
                    "to_station": "杭州东",
                    "start_time": "08:05",
                    "arrive_time": "08:50",
                    "lishi": "00:45",
                    "prices": [{"seat_name": "商务座", "price": 174.0, "num": "有"}],
                },
                {
                    "start_train_code": "G1221",
                    "start_date": "2026-11-21",
                    "from_station": "上海虹桥",
                    "to_station": "杭州东",
                    "start_time": "08:25",
                    "arrive_time": "09:10",
                    "lishi": "00:45",
                    "prices": [{"seat_name": "二等座", "price": 54.0, "num": "有"}],
                },
            ],
        ),
        *_rail_msg(
            "ev2",
            "2026-11-22",
            "杭州",
            "上海",
            [
                {
                    "start_train_code": "G1226",
                    "start_date": "2026-11-22",
                    "from_station": "杭州东",
                    "to_station": "上海虹桥",
                    "start_time": "17:00",
                    "arrive_time": "17:45",
                    "lishi": "00:45",
                    "prices": [{"seat_name": "商务座", "price": 174.0, "num": "有"}],
                },
                {
                    "start_train_code": "G1228",
                    "start_date": "2026-11-22",
                    "from_station": "杭州东",
                    "to_station": "上海虹桥",
                    "start_time": "17:20",
                    "arrive_time": "18:05",
                    "lishi": "00:45",
                    "prices": [{"seat_name": "二等座", "price": 54.0, "num": "有"}],
                },
            ],
        ),
    ]
    pair = select_roundtrip_rail_pair(
        "2026-11-21至2026-11-22，从上海去杭州，往返高铁二等座",
        msgs,
        outbound_date="2026-11-21",
        return_date="2026-11-22",
        origin="上海",
        destination="杭州",
        travelers=1,
    )
    assert pair is not None
    assert pair[0].seat == "二等座" and pair[1].seat == "二等座"

    # Seat fallback disclosure must surface in rendered answer.
    itin_dict = _make_2d_hangzhou_itinerary()
    itin_dict["unconfirmed"] = ["席别说明：已优先按二等座匹配返程车次，当前满足时刻与席位条件的G1226次仅余一等座。"]
    rendered = render_itinerary_answer(itin_dict)
    assert "席别说明：" in rendered
