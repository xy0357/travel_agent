"""Targeted anti-regression tests for M5 itinerary engine repairs and invariants."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from agent.itinerary import (
    attractions,
    disclosures,
    emergency_replan,
    notices,
    rail_preparation,
    rendering,
    schedule,
    walking,
)
from agent.itinerary.assembler import (
    RailLegPlan,
    RailOption,
    SightPlanContext,
    _build_flight_transport_legs,
    _day_time_bounds,
    _flight_day_mode,
    _flight_overnight_arrival_info,
    _flight_travel_only_day_item,
    _layout_day_timeline,
    build_deterministic_budget,
    finalize_assembled_itinerary,
)
from agent.itinerary.budget_provenance import _matching_quote
from agent.itinerary.locks import _invalid_correction_allowed
from agent.itinerary.money import classify_budget_line
from agent.itinerary.partial_patch import (
    _apply_micro_patch,
    _day_hard_bounds,
    _reconcile_patched_budget,
    reconcile_ground_budget_after_map,
    try_partial_itinerary_patch,
)
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.quality import RAIL_BUDGET_EXCLUDED_NOTES, detail_issues
from agent.itinerary.transport_compare import (
    _extract_flight_option,
    _extract_rail_option,
    _pair_matches,
)
from agent.itinerary.validation import move_accommodation_to_unconfirmed
from agent.schemas import Itinerary, TravelQuote


def _tool_turn(
    call_id: str, tool: str, args: dict[str, Any], payload: dict[str, Any]
) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tool, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "name": tool,
            "content": json.dumps(payload, ensure_ascii=False),
        },
    ]


def test_stay_anchors_end_to_end_pipeline_walking_and_schedule() -> None:
    d1 = "2026-11-21"
    d2 = "2026-11-22"
    raw: dict[str, Any] = {
        "answer": "",
        "request_summary": {
            "origin": "杭州",
            "destination": "杭州",
            "start_date": d1,
            "end_date": d2,
            "travelers": 1,
            "budget_cny": 1500.0,
            "preferences": [],
        },
        "days": [
            {
                "date": d1,
                "weather": {
                    "text": "晴",
                    "temp_min": 10.0,
                    "temp_max": 18.0,
                    "alerts": [],
                    "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "w1"},
                },
                "items": [
                    {
                        "title": "西湖",
                        "kind": "attraction",
                        "time_slot": "09:00-11:30",
                        "duration_min": 150,
                        "tips": "游览西湖。",
                        "source": {"kind": "inference"},
                    },
                    {
                        "title": "午餐（就近自选）",
                        "kind": "meal",
                        "time_slot": "12:00-13:00",
                        "duration_min": 60,
                        "tips": "就近用餐。",
                        "source": {"kind": "inference"},
                    },
                    {
                        "title": "河坊街",
                        "kind": "attraction",
                        "time_slot": "13:30-16:30",
                        "duration_min": 180,
                        "tips": "步行逛街。",
                        "source": {"kind": "inference"},
                    },
                    {
                        "title": "杭州华侨饭店",
                        "kind": "stay",
                        "time_slot": "19:30-20:30",
                        "duration_min": 60,
                        "tips": "办理入住。",
                        "source": {"kind": "inference"},
                    },
                ],
            },
            {
                "date": d2,
                "weather": {
                    "text": "多云",
                    "temp_min": 11.0,
                    "temp_max": 19.0,
                    "alerts": [],
                    "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "w1"},
                },
                "items": [
                    {
                        "title": "孤山",
                        "kind": "attraction",
                        "time_slot": "09:00-11:30",
                        "duration_min": 150,
                        "tips": "游览孤山。",
                        "source": {"kind": "inference"},
                    },
                    {
                        "title": "午餐（就近自选）",
                        "kind": "meal",
                        "time_slot": "12:00-13:00",
                        "duration_min": 60,
                        "tips": "就近用餐。",
                        "source": {"kind": "inference"},
                    },
                ],
            },
        ],
        "transport": [
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "西湖",
                "to_name": "河坊街",
                "day_index": 0,
                "departure_window": "11:30-13:30",
                "duration_min": 20,
                "distance_km": 3.0,
                "fare_cny": 2.0,
                "summary": "约 20 分钟，3.0 公里",
                "route_steps": [{"mode": "transit", "from_name": "西湖", "to_name": "河坊街", "route_name": "7路公交", "instruction": "乘7路公交前往河坊街。", "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r_xh_hf", "note": "查询返回 1200 秒、3000 米"}}],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r_xh_hf", "note": "查询返回 1200 秒、3000 米"},
            },
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "杭州华侨饭店",
                "to_name": "孤山",
                "day_index": 1,
                "departure_window": "08:30-09:00",
                "duration_min": 18,
                "distance_km": 2.5,
                "fare_cny": 2.0,
                "summary": "约 18 分钟，2.5 公里",
                "route_steps": [{"mode": "transit", "from_name": "杭州华侨饭店", "to_name": "孤山", "route_name": "西湖环线", "instruction": "乘西湖环线公交前往孤山。", "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r_htl_gs", "note": "查询返回 1080 秒、2500 米"}}],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r_htl_gs", "note": "查询返回 1080 秒、2500 米"},
            },
        ],
        "budget_estimate": {
            "total_cny": 800.0,
            "breakdown": [
                {"item": "住宿估算（1晚）", "amount_cny": 400.0, "unit_price_cny": 400.0, "quantity": 1.0, "unit": "间夜", "applies_to": "住宿"},
                {"item": "餐饮门票估算", "amount_cny": 400.0, "unit_price_cny": 400.0, "quantity": 1.0, "unit": "人", "applies_to": "餐饮"},
            ],
        },
    }
    msgs: list[dict[str, Any]] = [
        {"role": "user", "name": "user_request", "content": f"{d1}至{d2}杭州2日游，住杭州华侨饭店"},
        *_tool_turn("w1", "open_meteo__weather_forecast", {"city": "杭州"}, {
            "ok": True,
            "tool": "open_meteo__weather_forecast",
            "data": {"city": "杭州", "daily": [
                {"date": d1, "text": "晴", "temp_min": 10, "temp_max": 18},
                {"date": d2, "text": "多云", "temp_min": 11, "temp_max": 19},
            ]},
        }),
        *_tool_turn("g_xh", "data__amap_geocode", {"address": "西湖", "city": "杭州"}, {
            "ok": True, "tool": "data__amap_geocode",
            "data": [{"id": "p_xh", "name": "西湖", "city": "杭州市", "location": "120.148,30.242", "geo": {"lng": 120.148, "lat": 30.242}}],
        }),
        *_tool_turn("g_hf", "data__amap_geocode", {"address": "河坊街", "city": "杭州"}, {
            "ok": True, "tool": "data__amap_geocode",
            "data": [{"id": "p_hf", "name": "河坊街", "city": "杭州市", "location": "120.168,30.240", "geo": {"lng": 120.168, "lat": 30.240}}],
        }),
        *_tool_turn("g_gs", "data__amap_geocode", {"address": "孤山", "city": "杭州"}, {
            "ok": True, "tool": "data__amap_geocode",
            "data": [{"id": "p_gs", "name": "孤山", "city": "杭州市", "location": "120.145,30.251", "geo": {"lng": 120.145, "lat": 30.251}}],
        }),
        *_tool_turn("g_htl", "data__amap_geocode", {"address": "杭州华侨饭店", "city": "杭州"}, {
            "ok": True, "tool": "data__amap_geocode",
            "data": [{"id": "p_htl", "name": "杭州华侨饭店", "city": "杭州市", "location": "120.158,30.255", "geo": {"lng": 120.158, "lat": 30.255}}],
        }),
        *_tool_turn("r_xh_hf", "data__amap_route", {"origin": "120.148,30.242", "destination": "120.168,30.240", "mode": "transit", "city": "杭州"}, {
            "ok": True, "tool": "data__amap_route",
            "data": {"mode": "transit", "routes": [{"duration_s": "1200", "distance_m": "3000", "walking_distance_m": "400", "fare_cny": "2.0", "segments": [{"buslines": [{"name": "7路公交", "departure_stop": "西湖", "arrival_stop": "河坊街"}]}], "geometry": "120.148,30.242;120.168,30.240"}]},
        }),
        *_tool_turn("r_htl_gs", "data__amap_route", {"origin": "120.158,30.255", "destination": "120.145,30.251", "mode": "transit", "city": "杭州"}, {
            "ok": True, "tool": "data__amap_route",
            "data": {"mode": "transit", "routes": [{"duration_s": "1080", "distance_m": "2500", "walking_distance_m": "350", "fare_cny": "2.0", "segments": [{"buslines": [{"name": "西湖环线", "departure_stop": "杭州华侨饭店", "arrival_stop": "孤山"}]}], "geometry": "120.158,30.255;120.145,30.251"}]},
        }),
    ]

    moved = move_accommodation_to_unconfirmed(raw)
    assert all(it["kind"] != "stay" for it in moved["days"][0]["items"])
    assert len(moved["stay_anchors"]) == 1

    finalized, _issues = finalize_output(raw, msgs, render_answer=True)
    assert all(it["kind"] != "stay" for it in finalized["days"][0]["items"])
    assert len(finalized["stay_anchors"]) == 1
    assert finalized["stay_anchors"][0]["place_ids"]

    itin_obj = Itinerary.model_validate(finalized)
    edges = schedule.prior_lodging_departure_edges(itin_obj)
    assert len(edges) == 1
    assert edges[0][0] == 1
    assert edges[0][1].name == "杭州华侨饭店"
    assert edges[0][2].name == "孤山"

    covs = walking.build_daily_walking_coverage(itin_obj, msgs, limit_m=5000.0)
    assert not any("住宿地点未定位" in (seg.reason or "") for cov in covs for seg in cov.segments)
    assert not any("每日步行终点" in (seg.reason or "") for seg in covs[0].segments)
    assert any(
        seg.scope == "transfer"
        and seg.status == "verified"
        and seg.from_name == "杭州华侨饭店"
        and seg.to_name == "孤山"
        for seg in covs[1].segments
    )

    # Deduplication when both day.items and stay_anchors contain the same hotel
    with_both = Itinerary.model_validate({
        **finalized,
        "days": [
            {
                **finalized["days"][0],
                "items": [
                    *finalized["days"][0]["items"],
                    {
                        "title": "杭州华侨饭店",
                        "kind": "stay",
                        "place_ids": list(finalized["stay_anchors"][0]["place_ids"]),
                        "source": {"kind": "inference"},
                    },
                ],
            },
            finalized["days"][1],
        ],
    })
    assert len(schedule.prior_lodging_departure_edges(with_both)) == 1


def test_booking_lock_inference_overnight_stale_fare_and_validation() -> None:
    draft: dict[str, Any] = {
        "answer": "",
        "request_summary": {
            "origin": "北京",
            "destination": "上海",
            "start_date": "2026-11-21",
            "end_date": "2026-11-22",
            "travelers": 1,
        },
        "transport": [
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "北京南站",
                "to_name": "上海虹桥站",
                "day_index": 0,
                "departure_window": "09:00-13:30",
                "duration_min": 270,
                "fare_cny": 553.0,
                "summary": "G101次",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "r1"},
            }
        ],
        "transport_coverage": [
            {
                "id": "cov-intercity",
                "day_index": 0,
                "date": "2026-11-21",
                "from_name": "北京南站",
                "to_name": "上海虹桥站",
                "mode": "rail",
                "kind": "intercity",
                "status": "verified",
                "evidence_id": "r1",
            },
            {
                "id": "cov-local",
                "day_index": 0,
                "date": "2026-11-21",
                "from_name": "上海虹桥站",
                "to_name": "外滩",
                "mode": "transit",
                "kind": "arrival",
                "status": "verified",
                "evidence_id": "a1",
            },
        ],
        "days": [
            {
                "date": "2026-11-21",
                "items": [
                    {
                        "title": "乘G101 北京南站→上海虹桥站",
                        "kind": "rail",
                        "time_slot": "09:00-13:30",
                        "duration_min": 270,
                        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "r1"},
                    },
                    {
                        "title": "外滩",
                        "kind": "attraction",
                        "time_slot": "14:00-16:00",
                        "duration_min": 120,
                        "source": {"kind": "inference"},
                    },
                ],
            },
            {"date": "2026-11-22", "items": []},
        ],
    }

    ok = _apply_micro_patch(
        draft,
        {
            "op": "booking_lock",
            "day_index": 0,
            "booking": {
                "kind": "rail",
                "train_code": "D701",
                "from_station": "北京站",
                "to_station": "上海站",
                "start_time": "22:30",
                "arrive_time": "01:15",
                "seat": "软卧",
                "travel_date": "2026-11-21",
            },
        },
    )
    assert ok is True
    leg = draft["transport"][0]
    assert leg["source"]["kind"] == "inference"
    assert leg["duration_min"] == 165  # (1:15 + 1440) - 22:30
    assert leg["departure_window"] == "22:30-01:15(+1日)"
    assert leg["fare_cny"] is None  # old G101 fare 553.0 cleared
    assert draft["transport_coverage"] == []
    rail_item = draft["days"][0]["items"][0]
    assert rail_item["source"]["kind"] == "inference"
    assert rail_item["time_slot"] == "22:30-23:59"


def test_non_slashing_budget_and_reserve_classification() -> None:
    reserve_line = {"item": "备用金（含往返机动）", "amount_cny": 300.0, "applies_to": "往返机动"}
    assert classify_budget_line(reserve_line) == "reserve"

    draft: dict[str, Any] = {
        "transport": [
            {"mode": "高铁", "summary": "G101 北京南站-南京南站", "fare_cny": 450.0},
            {"mode": "高铁", "summary": "G102 南京南站-北京南站", "fare_cny": 450.0},
        ],
        "budget_estimate": {
            "total_cny": 2000.0,
            "breakdown": [
                {"item": "往返高铁二等座", "amount_cny": 900.0, "unit_price_cny": 900.0, "quantity": 1.0},
                dict(reserve_line),
                {"item": "住宿估算（1晚）", "amount_cny": 500.0, "unit_price_cny": 500.0, "quantity": 1.0},
                {"item": "餐饮估算", "amount_cny": 300.0, "unit_price_cny": 300.0, "quantity": 1.0},
            ],
        },
    }
    ok = _reconcile_patched_budget(
        draft,
        travelers=1,
        outbound_leg=draft["transport"][0],
        return_leg=draft["transport"][1],
        outbound_opt=None,
        return_opt=None,
        budget_limit=1200.0,
    )
    assert ok is True
    lines = draft["budget_estimate"]["breakdown"]
    assert lines[1]["amount_cny"] == 300.0  # reserve NOT overwritten as rail or slashed
    assert lines[2]["amount_cny"] == 500.0  # lodging NOT slashed
    assert lines[3]["amount_cny"] == 300.0  # food NOT slashed
    assert draft["budget_estimate"]["total_cny"] == 2000.0
    assert any("参考开销估算超出预算上限" in note for note in draft.get("unconfirmed") or [])


def test_build_deterministic_budget_floors_and_room_nights() -> None:
    out_opt = RailOption(
        train_code="G101",
        from_station="北京南站",
        to_station="上海虹桥站",
        departure_time="08:00",
        arrival_time="12:30",
        depart_min=480,
        arrive_min=750,
        duration_min=270,
        seat="二等座",
        fare_cny=600.0,
        travel_date="2026-11-21",
        evidence_id="r_out",
        availability="有",
    )
    ret_opt = RailOption(
        train_code="G102",
        from_station="上海虹桥站",
        to_station="北京南站",
        departure_time="15:00",
        arrival_time="19:30",
        depart_min=900,
        arrive_min=1170,
        duration_min=270,
        seat="二等座",
        fare_cny=600.0,
        travel_date="2026-11-23",
        evidence_id="r_ret",
        availability="有",
    )
    budget = build_deterministic_budget(
        travelers=3,
        budget_cny=3000.0,  # rail alone is 3600 > 3000
        outbound=out_opt,
        returning=ret_opt,
        days_count=3,
        include_lodging=True,
    )
    by_applies = {row["applies_to"]: row for row in budget["breakdown"]}
    lodging = by_applies["住宿"]
    assert lodging["unit"] == "间夜"
    assert lodging["quantity"] == 4.0  # 2 rooms * 2 nights
    assert lodging["unit_price_cny"] >= 150.0
    assert lodging["amount_cny"] == lodging["unit_price_cny"] * 4.0
    assert by_applies["餐饮"]["amount_cny"] > 0
    assert by_applies["门票"]["amount_cny"] > 0
    assert by_applies["市内交通"]["amount_cny"] > 0


def test_rail_budget_excluded_notes_shared_with_pipeline() -> None:
    for note in RAIL_BUDGET_EXCLUDED_NOTES:
        it = Itinerary.model_validate({
            "answer": "",
            "request_summary": {"destination": "杭州", "start_date": "2026-11-21", "end_date": "2026-11-22"},
            "days": [
                {"date": "2026-11-21", "items": [{"title": "西湖", "kind": "attraction", "time_slot": "09:00-11:00", "duration_min": 120, "tips": "游览", "source": {"kind": "inference"}}]},
                {"date": "2026-11-22", "items": [{"title": "灵隐寺", "kind": "attraction", "time_slot": "09:00-11:00", "duration_min": 120, "tips": "游览", "source": {"kind": "inference"}}]},
            ],
            "unconfirmed": [note],
        })
        issues = detail_issues(it, require_answer_structure=False)
        assert not any("budget_estimate" in issue for issue in issues)


def test_emergency_replan_narrow_intercity_coverage_pruning_and_rule_check() -> None:
    assert emergency_replan._is_rail_or_flight_item({"title": "地铁1号线", "kind": "transport"}) is False
    assert emergency_replan._is_rail_or_flight_item({"title": "G101高铁", "kind": "transport"}) is True

    draft = {
        "request_summary": {"origin": "上海", "destination": "北京", "start_date": "2026-10-06", "end_date": "2026-10-06"},
        "transport": [
            {"mode": "transit", "day_index": 0, "from_name": "天安门广场", "to_name": "故宫博物院", "duration_min": 25},
        ],
        "transport_coverage": [
            {"id": "c1", "day_index": 0, "kind": "local", "from_name": "天安门广场", "to_name": "故宫博物院", "status": "verified"},
            {"id": "c2", "day_index": 0, "kind": "local", "from_name": "故宫博物院", "to_name": "景山公园", "status": "verified"},
        ],
        "days": [
            {
                "date": "2026-10-06",
                "items": [
                    {"title": "地铁1号线前往天安门", "kind": "transport", "time_slot": "15:00-15:25", "duration_min": 25},
                    {"title": "天安门广场", "kind": "attraction", "time_slot": "13:30-14:30", "duration_min": 60},
                    {"title": "故宫博物院", "kind": "attraction", "time_slot": "14:45-16:00", "duration_min": 75},
                    {"title": "景山公园", "kind": "attraction", "time_slot": "16:20-17:30", "duration_min": 70},
                ],
            }
        ],
    }
    res = emergency_replan.replan_day_from_now(
        draft,
        day_index=0,
        current_time="14:00",
        skip_titles=["景山公园"],
    )
    items = res["itinerary"]["days"][0]["items"]
    assert any("天安门广场" in it["title"] for it in items)
    assert all("景山公园" not in row.get("to_name", "") for row in res["itinerary"]["transport_coverage"])


def test_assembler_timeline_overflow_day_n_pruning_overnight_flight_and_unlabeled_cands() -> None:
    # 1. _layout_day_timeline must not overflow latest_end
    laid = _layout_day_timeline(
        [
            {"name": "西湖", "tips": "游览"},
            {"name": "孤山", "tips": "游览"},
            {"name": "河坊街", "tips": "游览"},
        ],
        earliest_start=14 * 60,
        latest_end=16 * 60 + 30,
        local_gaps=[30, 30],
        include_lunch=False,
        rest_minutes=None,
    )
    assert laid
    for item in laid:
        end_str = item["time_slot"].split("-")[1]
        eh, em = map(int, end_str.split(":"))
        assert eh * 60 + em <= 16 * 60 + 30

    # 2. Overnight (+1日) flight handling
    ctx = SightPlanContext(
        query="2026-11-29至2026-12-01从深圳飞拉萨3天",
        dates=("2026-11-29", "2026-11-30", "2026-12-01"),
        origin="深圳",
        destination="拉萨",
        travelers=1,
        budget_cny=None,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=1,
        max_sights=2,
        required_places=(),
        weathers=(None, None, None),
        flight_preferred=True,
    )
    legs = [{"mode": "flight", "status": "verified", "day_index": 0, "departure_window": "22:30-01:15(+1日)"}]
    info = _flight_overnight_arrival_info(legs, 3)
    assert info["out_is_overnight"] is True
    assert info["out_arrival_day_index"] == 1
    assert info["out_arr_min"] == 75
    d0_mode = _flight_day_mode(
        0, 3, ctx,
        outbound_flight_arr_min=info["out_arr_min"],
        return_flight_dep_min=None,
        outbound_flight_is_overnight=info["out_is_overnight"],
        outbound_flight_dep_min=info["out_dep_min"],
    )
    assert d0_mode == "overnight_departure"
    d0_items = _flight_travel_only_day_item(
        d0_mode, ctx,
        outbound_flight_arr_min=info["out_arr_min"],
        return_flight_dep_min=None,
        outbound_flight_dep_min=info["out_dep_min"],
    )
    assert "22:30 起飞" in d0_items[0]["tips"]
    assert "22:30 抵达" not in d0_items[0]["tips"]
    d1_start, _ = _day_time_bounds(
        1, 3, ctx, outbound=None, returning=None,
        outbound_flight_arr_min=info["out_arr_min"],
        outbound_flight_is_overnight=True,
        outbound_flight_arrival_day=1,
        outbound_flight_dep_min=info["out_dep_min"],
    )
    assert d1_start >= 9 * 60 + 30

    # 3. Unlabeled flight candidates must NOT route reverse flight into outbound
    msgs = _tool_turn(
        "f1",
        "data__flyai_flights",
        {},
        {
            "ok": True,
            "tool": "data__flyai_flights",
            "data": {
                "flights": [
                    {
                        "flight_no": "TV9999",
                        "airline": "西藏航空",
                        "dep_time": "14:00",
                        "arr_time": "17:30",
                        "dep_airport": "贡嘎国际机场",
                        "arr_airport": "宝安国际机场",
                        "duration_min": 210,
                        "price_cny": 1100.0,
                    }
                ]
            },
        },
    )
    built_legs = _build_flight_transport_legs(ctx, msgs)
    assert built_legs[0]["status"] == "pending"  # 拉萨->深圳 did NOT become outbound!
    assert built_legs[1]["status"] == "verified"

    # 4. Day N-1 pruning in finalize_assembled_itinerary prunes dropped routes & refreshes transport_coverage
    ret_early = RailOption(
        train_code="G102", from_station="杭州东站", to_station="上海虹桥站",
        departure_time="11:30", arrival_time="12:30", depart_min=690, arrive_min=750,
        duration_min=60, seat="二等座", fare_cny=73.0, travel_date="2026-11-22",
        evidence_id="r_ret", availability="有",
    )
    out_opt = RailOption(
        train_code="G101", from_station="上海虹桥站", to_station="杭州东站",
        departure_time="08:00", arrival_time="09:00", depart_min=480, arrive_min=540,
        duration_min=60, seat="二等座", fare_cny=73.0, travel_date="2026-11-21",
        evidence_id="r_out", availability="有",
    )
    rail_msgs = [
        {"role": "user", "name": "user_request", "content": "2026-11-21至2026-11-22从上海去杭州玩2天，往返高铁"},
        *_tool_turn("r_out", "rail__get-tickets", {"date": "2026-11-21", "fromStation": "上海", "toStation": "杭州"}, {
            "ok": True, "tool": "rail__get-tickets",
            "data": [{"start_train_code": "G101", "from_station": "上海虹桥", "to_station": "杭州东", "start_date": "2026-11-21", "arrive_date": "2026-11-21", "start_time": "08:00", "arrive_time": "09:00", "lishi": "01:00", "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}]}],
        }),
        *_tool_turn("r_ret", "rail__get-tickets", {"date": "2026-11-22", "fromStation": "杭州", "toStation": "上海"}, {
            "ok": True, "tool": "rail__get-tickets",
            "data": [{"start_train_code": "G102", "from_station": "杭州东", "to_station": "上海虹桥", "start_date": "2026-11-22", "arrive_date": "2026-11-22", "start_time": "11:30", "arrive_time": "12:30", "lishi": "01:00", "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}]}],
        }),
    ]
    assembled = finalize_assembled_itinerary(
        {
            "answer": "",
            "request_summary": {"origin": "上海", "destination": "杭州", "start_date": "2026-11-21", "end_date": "2026-11-22", "travelers": 1},
            "transport": [
                {"status": "verified", "mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站", "day_index": 0, "departure_window": "08:00-09:00", "duration_min": 60, "fare_cny": 73.0, "summary": f"{out_opt.train_code}次", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "r_out"}},
                {"status": "verified", "mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站", "day_index": 1, "departure_window": "11:30-12:30", "duration_min": 60, "fare_cny": 73.0, "summary": f"{ret_early.train_code}次", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "r_ret"}},
                {"status": "verified", "mode": "transit", "from_name": "西湖", "to_name": "河坊街", "day_index": 1, "duration_min": 20, "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "drop_me"}},
            ],
            "transport_coverage": [
                {"id": "drop-cov", "day_index": 1, "date": "2026-11-22", "from_name": "西湖", "to_name": "河坊街", "mode": "transit", "kind": "local", "status": "verified", "evidence_id": "drop_me"},
            ],
            "days": [
                {"date": "2026-11-21", "items": [{"title": "西湖", "kind": "attraction", "time_slot": "10:00-12:00", "duration_min": 120, "tips": "游览"}]},
                {"date": "2026-11-22", "items": [
                    {"title": "西湖", "kind": "attraction", "time_slot": "08:30-09:30", "duration_min": 60, "tips": "游览"},
                    {"title": "河坊街", "kind": "attraction", "time_slot": "09:50-10:50", "duration_min": 60, "tips": "可选"},
                ]},
            ],
        },
        query="2026-11-21至2026-11-22从上海去杭州玩2天，往返高铁",
        messages=rail_msgs,
    )
    assert not any((leg.get("source") or {}).get("evidence_id") == "drop_me" for leg in assembled["transport"])
    assert not any(row.get("to_name") == "河坊街" for row in assembled.get("transport_coverage") or [])
    _ = RailLegPlan(direction="outbound", day_index=0, travel_date="2026-11-21", from_city="上海", to_city="杭州", option=out_opt)


def test_partial_patch_multicity_bounds_dual_codes_and_seat_diff() -> None:
    # 1. Multi-city Day 1 arrival sets min_bound instead of max_bound
    mc_draft = {
        "request_summary": {"origin": "上海", "destination": "杭州"},
        "days": [
            {"date": "2026-11-21", "items": [{"title": "拙政园", "kind": "attraction", "time_slot": "10:00-12:00"}]},
            {"date": "2026-11-22", "items": [{"title": "西湖", "kind": "attraction", "time_slot": "10:00-12:00"}]},
        ],
        "transport": [
            {"mode": "rail", "day_index": 0, "from_name": "上海虹桥站", "to_name": "苏州北站", "departure_window": "07:30-08:00"},
            {"mode": "rail", "day_index": 1, "from_name": "苏州站", "to_name": "杭州东站", "departure_window": "08:30-09:50"},
            {"mode": "rail", "day_index": 1, "from_name": "杭州东站", "to_name": "上海虹桥站", "departure_window": "19:00-19:50"},
        ],
    }
    d1_min, d1_max = _day_hard_bounds(mc_draft, 1)
    assert d1_min >= 9 * 60 + 50 + 35
    assert d1_max <= 19 * 60 - 40

    # 2. Dual explicit codes + 硬座 seat switch
    d1, d2 = "2026-11-21", "2026-11-22"
    base_q = f"{d1}至{d2}，从上海去杭州玩2天，1名成人，预算2000元，往返高铁。"
    msgs = [
        {"role": "user", "name": "user_request", "content": base_q},
        *_tool_turn("ro", "rail__get-tickets", {"date": d1, "fromStation": "上海", "toStation": "杭州"}, {
            "ok": True, "tool": "rail__get-tickets",
            "data": [
                {"start_train_code": "G101", "from_station": "上海虹桥", "to_station": "杭州东", "start_date": d1, "arrive_date": d1, "start_time": "08:00", "arrive_time": "09:00", "lishi": "01:00", "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}, {"seat_name": "硬座", "price": 40.0, "num": "有"}]},
                {"start_train_code": "G103", "from_station": "上海虹桥", "to_station": "杭州东", "start_date": d1, "arrive_date": d1, "start_time": "10:00", "arrive_time": "11:00", "lishi": "01:00", "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}, {"seat_name": "硬座", "price": 40.0, "num": "有"}]},
            ],
        }),
        *_tool_turn("rr", "rail__get-tickets", {"date": d2, "fromStation": "杭州", "toStation": "上海"}, {
            "ok": True, "tool": "rail__get-tickets",
            "data": [
                {"start_train_code": "G102", "from_station": "杭州东", "to_station": "上海虹桥", "start_date": d2, "arrive_date": d2, "start_time": "17:00", "arrive_time": "18:00", "lishi": "01:00", "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}, {"seat_name": "硬座", "price": 40.0, "num": "有"}]},
                {"start_train_code": "G104", "from_station": "杭州东", "to_station": "上海虹桥", "start_date": d2, "arrive_date": d2, "start_time": "19:00", "arrive_time": "20:00", "lishi": "01:00", "prices": [{"seat_name": "二等座", "price": 73.0, "num": "有"}, {"seat_name": "硬座", "price": 40.0, "num": "有"}]},
            ],
        }),
    ]
    prev = {
        "answer": "old",
        "request_summary": {"origin": "上海", "destination": "杭州", "start_date": d1, "end_date": d2, "travelers": 1, "budget_cny": 2000.0},
        "transport": [
            {"status": "verified", "mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站", "day_index": 0, "departure_window": "08:00-09:00", "duration_min": 60, "fare_cny": 73.0, "summary": f"G101次，{d1}，08:00-09:00，二等座", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "ro"}},
            {"status": "verified", "mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站", "day_index": 1, "departure_window": "17:00-18:00", "duration_min": 60, "fare_cny": 73.0, "summary": f"G102次，{d2}，17:00-18:00，二等座", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rr"}},
        ],
        "days": [
            {"date": d1, "items": [{"title": "西湖", "kind": "attraction", "time_slot": "12:00-14:00", "duration_min": 120, "tips": "游览"}]},
            {"date": d2, "items": [{"title": "灵隐寺", "kind": "attraction", "time_slot": "09:00-11:00", "duration_min": 120, "tips": "游览"}]},
        ],
        "budget_estimate": {"total_cny": 146.0, "breakdown": [{"item": "往返高铁二等座", "amount_cny": 146.0, "unit_price_cny": 146.0, "quantity": 1.0, "applies_to": "往返交通"}]},
    }
    patched_dual = try_partial_itinerary_patch(base_q + "\n本次补充：去程改G103，返程改G104，都改硬座", prev, msgs)
    assert patched_dual is not None
    assert "G103" in patched_dual["transport"][0]["summary"]
    assert "硬座" in patched_dual["transport"][0]["summary"]
    assert "G104" in patched_dual["transport"][1]["summary"]
    assert "硬座" in patched_dual["transport"][1]["summary"]


def test_small_module_repairs_attractions_rail_prep_provenance_compare_locks_walking_notices() -> None:
    # 1. attractions.py uses is_sight_kind -> checks kind="museum"
    from datetime import date

    _, confs = attractions.rule_conflicts(
        {
            "request_summary": {"destination": "北京"},
            "days": [{"date": "2026-10-19", "items": [{"title": "故宫博物院", "kind": "museum", "time_slot": "10:00-12:00"}]}],
        },
        today=date(2026, 10, 16),
    )
    assert any(c.get("code") == "official_rule_conflict" for c in confs)

    # 2. rail_preparation.py uses ROUND_HALF_UP Decimal splitting
    it = Itinerary.model_validate({
        "answer": "",
        "request_summary": {"origin": "上海", "destination": "杭州", "start_date": "2026-11-21", "end_date": "2026-11-21", "travelers": 2},
        "days": [{"date": "2026-11-21", "items": [{"title": "西湖", "kind": "attraction", "time_slot": "10:00-12:00", "duration_min": 120, "tips": "游览", "source": {"kind": "inference"}}]}],
        "transport": [{"status": "verified", "mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站", "day_index": 0, "departure_window": "08:00-09:00", "duration_min": 60, "fare_cny": 10.005, "summary": "2026-11-21 G101次 上海虹桥→杭州东 08:00-09:00 二等座 ¥10.005", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "ro"}}],
        "budget_estimate": {"total_cny": 20.0, "breakdown": [{"item": "去程高铁二等座", "amount_cny": 20.0, "unit_price_cny": 10.0, "quantity": 2.0, "applies_to": "去程交通"}]},
    })
    msgs = [
        {"role": "user", "name": "user_request", "content": "2026-11-21单程从上海去杭州，2人，坐高铁二等座"},
        *_tool_turn("ro", "rail__get-tickets", {"date": "2026-11-21", "fromStation": "上海", "toStation": "杭州"}, {
            "ok": True, "tool": "rail__get-tickets",
            "data": [{"start_train_code": "G101", "from_station": "上海虹桥", "to_station": "杭州东", "start_date": "2026-11-21", "arrive_date": "2026-11-21", "start_time": "08:00", "arrive_time": "09:00", "lishi": "01:00", "prices": [{"seat_name": "二等座", "price": 10.005, "num": "有"}]}],
        }),
    ]
    assert rail_preparation._reconcile_roundtrip_rail_budget(it, msgs) is True
    assert it.budget_estimate.breakdown[0].amount_cny == 20.01  # ROUND_HALF_UP
    assert it.budget_estimate.breakdown[0].unit_price_cny == 10.01

    # 3. budget_provenance._matching_quote invalid date guard
    bad_it = Itinerary.model_validate({
        "answer": "",
        "request_summary": {"destination": "杭州", "start_date": "2026-11-21", "end_date": "bad-end-date", "room_count": 1},
        "days": [],
    })
    q = TravelQuote.model_construct(
        category="hotel",
        status="exact",
        currency="CNY",
        amount=400.0,
        unit="room_night",
        quantity=1,
        travel_date="2026-11-21",
        return_date="bad-end-date",
        fetched_at=datetime.now(UTC).isoformat(),
        provider_id="flyai",
        stale=False,
        valid_until=None,
        product_id=None,
        evidence_id=None,
    )
    assert _matching_quote(bad_it, q, []) is None

    # 4. transport_compare: airport hubs, >15 trains, roundtrip dep_date, 0.0 price
    assert _pair_matches("北京首都国际机场", "上海浦东国际机场", "北京", "上海") is True
    assert _pair_matches("虹桥站", "苏州北", "上海", "苏州") is False
    many_trains = [
        {"start_train_code": f"G{100 + i}", "from_station": "上海虹桥", "to_station": "北京南", "start_date": "2026-11-21", "lishi": "05:00", "prices": [{"seat_name": "二等座", "price": 553.0, "num": "有"}]}
        for i in range(16)
    ]
    many_trains.append({"start_train_code": "G1", "from_station": "上海虹桥", "to_station": "北京南", "start_date": "2026-11-21", "lishi": "04:10", "prices": [{"seat_name": "二等座", "price": 553.0, "num": "有"}]})
    rail_opt = _extract_rail_option(
        {"days": []},
        _tool_turn("r16", "rail__get-tickets", {}, {"ok": True, "tool": "rail__get-tickets", "data": many_trains}),
        origin="上海", destination="北京", departure_date="2026-11-21",
    )
    assert rail_opt is not None and "G1" in rail_opt["sample"]
    rt_flight_msgs = _tool_turn("f_rt", "data__flyai_flights", {}, {
        "ok": True, "tool": "data__flyai_flights",
        "data": {
            "dep_date": "2026-11-21", "back_date": "2026-11-23",
            "flights": [
                {"flight_no": "MU1", "dep_city": "上海", "arr_city": "北京", "dep_date": "2026-11-21", "duration_min": 130, "price_cny": 0.0},
                {"flight_no": "MU2", "dep_city": "北京", "arr_city": "上海", "dep_date": "2026-11-23", "duration_min": 130, "price_cny": 800.0},
            ],
        },
    })
    f_out = _extract_flight_option(rt_flight_msgs, origin="上海", destination="北京", departure_date="2026-11-21")
    f_ret = _extract_flight_option(rt_flight_msgs, origin="北京", destination="上海", departure_date="2026-11-23")
    assert f_out is not None and f_out["cost_cny"] == 0.0
    assert f_ret is not None and "MU2" in f_ret["sample"]

    # 5. locks._invalid_correction_allowed passes travelers
    assert _invalid_correction_allowed(
        {
            "path": "/transport/0",
            "railway": True,
            "date": "2026-11-21",
            "item": {"mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站", "departure_window": "08:00-09:00", "fare_cny": 73.0, "summary": "G101", "source": {"kind": "tool", "tool": "rail__get-tickets"}},
        },
        {
            "path": "/transport/0",
            "item": {"mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站", "departure_window": "08:00-09:00", "fare_cny": 73.0, "summary": "G101 2人共146元", "source": {"kind": "tool", "tool": "rail__get-tickets"}},
        },
        travelers=2,
    ) is True

    # 6. walking emits pending for day_index=None even when duplicate_day_assignment=True
    it_dup = Itinerary.model_validate({
        "answer": "",
        "request_summary": {"destination": "杭州", "start_date": "2026-11-21", "end_date": "2026-11-22"},
        "days": [
            {"date": "2026-11-21", "items": [{"title": "西湖", "kind": "attraction", "time_slot": "09:00-11:00", "duration_min": 120, "place_ids": ["p1"], "tips": "游览", "source": {"kind": "inference"}}]},
            {"date": "2026-11-22", "items": [{"title": "孤山", "kind": "attraction", "time_slot": "09:00-11:00", "duration_min": 120, "place_ids": ["p2"], "tips": "游览", "source": {"kind": "inference"}}]},
        ],
        "map_places": [
            {"id": "p1", "name": "西湖", "query_name": "西湖", "geo": {"lng": 120.148, "lat": 30.242}, "day_indexes": [0, 1], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g1"}},
            {"id": "p2", "name": "孤山", "query_name": "孤山", "geo": {"lng": 120.145, "lat": 30.251}, "day_indexes": [0, 1], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g2"}},
        ],
        "transport": [
            {"status": "verified", "mode": "transit", "from_name": "西湖", "to_name": "孤山", "from_place_id": "p1", "to_place_id": "p2", "day_index": 0, "departure_window": "2026-11-22 09:00-10:00", "duration_min": 15, "distance_km": 2.0, "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r1"}},
        ],
    })
    dup_msgs = [
        *_tool_turn("g1", "data__amap_geocode", {"address": "西湖", "city": "杭州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"id": "p1", "name": "西湖", "city": "杭州市", "location": "120.148,30.242", "geo": {"lng": 120.148, "lat": 30.242}}]}),
        *_tool_turn("g2", "data__amap_geocode", {"address": "孤山", "city": "杭州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"id": "p2", "name": "孤山", "city": "杭州市", "location": "120.145,30.251", "geo": {"lng": 120.145, "lat": 30.251}}]}),
    ]
    dup_covs = walking.build_daily_walking_coverage(it_dup, dup_msgs, limit_m=5000.0)
    assert any(seg.status == "pending" and "重复或不明确的日期归属" in (seg.reason or "") for seg in dup_covs[0].segments)

    # 7. notices cleans dangling punctuation without eating nearby advice
    it_notice = Itinerary.model_validate({
        "answer": "",
        "request_summary": {"destination": "杭州", "start_date": "2026-11-21", "end_date": "2026-11-21"},
        "days": [{"date": "2026-11-21", "items": [
            {"title": "西湖", "kind": "attraction", "time_slot": "09:00-11:00", "duration_min": 120, "tips": "建议慢行（老人同行），园内仍需步行。", "source": {"kind": "inference"}},
            {"title": "孤山", "kind": "attraction", "time_slot": "13:00-15:00", "duration_min": 120, "tips": "老人同行请留意台阶，园内仍需步行。", "source": {"kind": "inference"}},
        ]}],
    })
    notices.refresh_final_notices(it_notice, [{"role": "user", "name": "user_request", "content": "1名成人杭州一日游"}], [])
    assert it_notice.days[0].items[0].tips == "建议慢行，园内仍需步行。"
    assert it_notice.days[0].items[1].tips == "请留意台阶，园内仍需步行。"
    _ = timedelta(days=1)


def test_r2_budget_nonfinite_keys_half_up_booking_overlap_and_shuttle_exclusion() -> None:
    # 1. Non-finite / bool fare_cny in _reconcile_patched_budget must not raise or corrupt breakdown
    nan_opt = RailOption(
        train_code="G101",
        from_station="上海虹桥站",
        to_station="杭州东站",
        departure_time="08:00",
        arrival_time="09:00",
        depart_min=480,
        arrive_min=540,
        duration_min=60,
        seat="二等座",
        fare_cny=float("nan"),
        travel_date="2026-11-21",
        evidence_id="r_nan",
        availability="有",
    )
    budget_draft: dict[str, Any] = {
        "request_summary": {
            "origin": "上海",
            "destination": "杭州",
            "start_date": "2026-11-21",
            "end_date": "2026-11-21",
            "travelers": 1,
            "budget_cny": 500.0,
        },
        "transport": [
            {"mode": "rail", "summary": "G101", "fare_cny": float("inf")},
            {"mode": "rail", "summary": "G102", "fare_cny": True},
        ],
        "budget_estimate": {
            "total_cny": 600.0,
            "breakdown": [
                {"id": "b1", "item": "往返高铁二等座", "amount_cny": 200.0, "unit_price_cny": 200.0, "quantity": 1.0, "applies_to": "往返交通"},
                {"id": "b2", "item": "餐饮估算", "amount_cny": 400.0, "unit_price_cny": 400.0, "quantity": 1.0, "applies_to": "餐饮"},
            ],
        },
        "advisories": [
            {"code": "budget_line_provenance", "line_id": "b1", "item": "往返高铁二等座", "amount_cny": 200.0, "status": "planning_estimate", "calculation": "200x1"},
            {"code": "budget_line_provenance", "line_id": "b2", "item": "餐饮估算", "amount_cny": 400.0, "status": "planning_estimate", "calculation": "400x1"},
        ],
    }
    assert _reconcile_patched_budget(
        budget_draft,
        travelers=1,
        outbound_leg=budget_draft["transport"][0],
        return_leg=budget_draft["transport"][1],
        outbound_opt=nan_opt,
        return_opt=None,
        budget_limit=500.0,
    ) is True
    assert budget_draft["budget_estimate"]["breakdown"][0]["amount_cny"] == 200.0
    assert budget_draft["budget_estimate"]["total_cny"] == 600.0

    # 2. budget_exceeded uses canonical actual/expected/excess keys compatible with disclosures & rendering
    exceeded = next(a for a in budget_draft["advisories"] if a.get("code") == "budget_exceeded")
    assert exceeded["actual"] == 600.0
    assert exceeded["expected"] == 500.0
    assert exceeded["excess"] == 100.0
    assert "total_cny" not in exceeded
    assert disclosures.budget_overage_disclosed(budget_draft) is True
    rendered = rendering.render_itinerary_answer(budget_draft)
    assert "预算上限¥500，超出¥100" in rendered

    # 3. submission_defaults and reconcile_ground_budget_after_map both use ROUND_HALF_UP and guard non-finite fares
    defaulted = rendering.submission_defaults({
        "request_summary": {"destination": "杭州", "start_date": "2026-11-21", "end_date": "2026-11-21"},
        "days": [],
        "budget_estimate": {
            "total_cny": 0.0,
            "breakdown": [
                {"item": "车费", "amount_cny": 10.005},
                {"item": "门票", "amount_cny": 10.0},
            ],
        },
    })
    assert defaulted["budget_estimate"]["total_cny"] == 20.01

    ground_draft: dict[str, Any] = {
        "request_summary": {"travelers": 1},
        "transport": [
            {"mode": "transit", "fare_cny": 10.005},
            {"mode": "transit", "fare_cny": float("nan")},
            {"mode": "transit", "fare_cny": True},
        ],
        "budget_estimate": {
            "total_cny": 0.0,
            "breakdown": [
                {
                    "item": "市内公共交通",
                    "applies_to": "市内交通",
                    "basis": "按高德已核验市内公共交通单程票价汇总",
                    "quantity": 1.0,
                    "unit_price_cny": 1.0,
                    "amount_cny": 1.0,
                },
                {
                    "item": "餐饮",
                    "applies_to": "餐饮",
                    "basis": "估算",
                    "quantity": 1.0,
                    "unit_price_cny": 10.0,
                    "amount_cny": 10.0,
                },
            ],
        },
    }
    reconcile_ground_budget_after_map(ground_draft)
    assert ground_draft["budget_estimate"]["breakdown"][0]["unit_price_cny"] == 10.01
    assert ground_draft["budget_estimate"]["breakdown"][0]["amount_cny"] == 10.01
    assert ground_draft["budget_estimate"]["total_cny"] == 20.01

    # 4. booking_lock overnight 22:30-01:15 overlap with fixed_time=True item + 23:59-01:15 duration_min
    overlap_draft: dict[str, Any] = {
        "answer": "",
        "request_summary": {"origin": "北京", "destination": "上海", "start_date": "2026-11-21", "end_date": "2026-11-22", "travelers": 1},
        "transport": [
            {"status": "verified", "mode": "rail", "from_name": "北京南站", "to_name": "上海虹桥站", "day_index": 0, "departure_window": "09:00-13:30", "duration_min": 270, "fare_cny": 553.0, "summary": "G101次", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "r1"}},
        ],
        "days": [
            {
                "date": "2026-11-21",
                "items": [
                    {"title": "乘G101 北京南站→上海虹桥站", "kind": "rail", "time_slot": "09:00-13:30", "duration_min": 270, "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "r1"}},
                    {"title": "外滩夜景预约", "kind": "attraction", "time_slot": "22:00-23:00", "duration_min": 60, "fixed_time": True, "tips": "已预约", "source": {"kind": "inference"}},
                ],
            },
            {"date": "2026-11-22", "items": []},
        ],
    }
    assert _apply_micro_patch(
        overlap_draft,
        {
            "op": "booking_lock",
            "day_index": 0,
            "booking": {
                "kind": "rail",
                "train_code": "D701",
                "from_station": "北京站",
                "to_station": "上海站",
                "start_time": "22:30",
                "arrive_time": "01:15",
                "seat": "软卧",
                "travel_date": "2026-11-21",
            },
        },
    ) is True
    assert any(adv.get("code") == "schedule_conflict" and adv.get("path") == "/days/0/items/1/time_slot" for adv in overlap_draft.get("advisories") or [])
    assert any("外滩夜景预约" in note and "时间冲突" in note for note in overlap_draft.get("unconfirmed") or [])

    midnight_draft: dict[str, Any] = {
        "answer": "",
        "request_summary": {"origin": "北京", "destination": "上海", "start_date": "2026-11-21", "end_date": "2026-11-22", "travelers": 1},
        "transport": [
            {"status": "verified", "mode": "rail", "from_name": "北京南站", "to_name": "上海虹桥站", "day_index": 0, "departure_window": "09:00-13:30", "duration_min": 270, "fare_cny": 553.0, "summary": "G101次", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "r1"}},
        ],
        "days": [
            {
                "date": "2026-11-21",
                "items": [
                    {"title": "乘G101 北京南站→上海虹桥站", "kind": "rail", "time_slot": "09:00-13:30", "duration_min": 270, "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "r1"}},
                    {"title": "深夜换乘", "kind": "attraction", "time_slot": "23:59-23:59", "duration_min": 1, "fixed_time": True, "tips": "固定时段", "source": {"kind": "inference"}},
                ],
            },
            {"date": "2026-11-22", "items": []},
        ],
    }
    assert _apply_micro_patch(
        midnight_draft,
        {
            "op": "booking_lock",
            "day_index": 0,
            "booking": {
                "kind": "rail",
                "train_code": "D709",
                "from_station": "北京站",
                "to_station": "上海站",
                "start_time": "23:59",
                "arrive_time": "01:15",
                "seat": "软卧",
                "travel_date": "2026-11-21",
            },
        },
    ) is True
    midnight_rail = midnight_draft["days"][0]["items"][0]
    assert midnight_rail["time_slot"] == "23:59-23:59"
    assert midnight_rail["duration_min"] == 76
    assert any(adv.get("code") == "schedule_conflict" and adv.get("path") == "/days/0/items/1/time_slot" for adv in midnight_draft.get("advisories") or [])

    # 5. emergency_replan local station/airport transfer shuttles do not trigger 45-min rail boarding cutoff
    assert emergency_replan._is_rail_or_flight_item({"title": "前往火车站", "kind": "transport"}) is False
    assert emergency_replan._is_rail_or_flight_item({"title": "去高铁站", "kind": "transfer"}) is False
    assert emergency_replan._is_rail_or_flight_item({"title": "高铁站接送大巴", "kind": "transit"}) is False
    assert emergency_replan._is_rail_or_flight_item({"title": "乘G101前往火车站", "kind": "transport"}) is True

    shuttle_draft: dict[str, Any] = {
        "request_summary": {"origin": "北京", "destination": "北京", "start_date": "2026-10-06", "end_date": "2026-10-06"},
        "days": [
            {
                "date": "2026-10-06",
                "items": [
                    {"title": "景山公园", "kind": "attraction", "time_slot": "13:00-14:00", "duration_min": 60},
                    {"title": "北海公园", "kind": "attraction", "time_slot": "14:20-15:40", "duration_min": 80},
                    {"title": "前往火车站", "kind": "transport", "time_slot": "16:00-16:30", "duration_min": 30, "fixed_time": True},
                    {"title": "高铁站接送大巴", "kind": "transit", "time_slot": "16:45-17:15", "duration_min": 30, "fixed_time": True},
                ],
            }
        ],
    }
    deadline = emergency_replan._outgoing_rail_deadline(
        shuttle_draft,
        0,
        shuttle_draft["days"][0]["items"][2:],
        now_min=14 * 60,
    )
    assert deadline == emergency_replan._DEFAULT_CUTOFF_MIN
    shuttle_res = emergency_replan.replan_day_from_now(
        shuttle_draft,
        day_index=0,
        current_time="14:00",
        skip_titles=["景山公园"],
    )
    beihai = next(it for it in shuttle_res["itinerary"]["days"][0]["items"] if it["title"] == "北海公园")
    assert beihai["time_slot"].endswith("15:20")
