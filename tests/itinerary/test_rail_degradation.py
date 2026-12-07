"""End-to-end tests for Stage B one-way and rail-gap degradation."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timedelta

import pytest

from agent.itinerary.assembler import (
    _EXPLICIT_TRAIN_CODE,
    assemble_provisional_itinerary,
    build_sight_plan_messages,
    finalize_assembled_itinerary,
    supports_deterministic_assembly,
    supports_single_day_rail_assembly,
)
from agent.itinerary.manual_transfers import apply_manual_transfer_fallback
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.validation import check_itinerary
from agent.runtime.finalization import _pending_required_rail_issues


def _tool_turn(call_id: str, name: str, args: dict, payload: dict) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(payload, ensure_ascii=False),
        },
    ]


def _hz_map_table() -> dict[tuple[str, tuple[tuple[str, str], ...]], dict]:
    places = {
        "杭州东站": ("B023B06422", "杭州东站", "120.213100,30.291000"),
        "杭州东": ("B023B06422", "杭州东站", "120.213100,30.291000"),
        "西湖": ("B023B06W7R", "西湖", "120.148935,30.242764"),
        "孤山": ("B023B06GS1", "孤山", "120.143600,30.253500"),
        "河坊街": ("B023B06HF1", "河坊街", "120.171100,30.240800"),
        "南宋御街": ("B023B06NS1", "南宋御街", "120.172500,30.242900"),
    }
    routes = [
        ("120.213100,30.291000", "120.148935,30.242764", "transit", 1800, 11000, 4.0, "地铁1号线", "火车东站", "龙翔桥", 450),
        ("120.148935,30.242764", "120.143600,30.253500", "transit", 900, 3200, 2.0, "公交7路", "西湖", "孤山", 300),
        ("120.171100,30.240800", "120.172500,30.242900", "walking", 600, 750, None, "沿中山中路步行", "", "", 750),
        ("120.172500,30.242900", "120.213100,30.291000", "transit", 1600, 10200, 3.0, "地铁1号线", "定安路", "火车东站", 400),
        ("120.143600,30.253500", "120.213100,30.291000", "transit", 1900, 12000, 4.0, "地铁1号线", "凤起路", "火车东站", 500),
    ]
    table: dict[tuple[str, tuple[tuple[str, str], ...]], dict] = {}
    for address, (poi_id, name, location) in places.items():
        key = ("data__amap_geocode", tuple(sorted({"address": address, "city": "杭州"}.items())))
        table[key] = {
            "ok": True,
            "tool": "data__amap_geocode",
            "data": [
                {
                    "id": poi_id,
                    "name": name,
                    "formatted_address": f"杭州市{name}",
                    "location": location,
                    "level": "兴趣点",
                    "type": "交通设施服务;火车站;火车站" if "站" in name else "风景名胜;风景名胜;国家级景点",
                }
            ],
            "meta": {"provider_id": "amap_web"},
        }
    for origin, dest, mode, dur_s, dist_m, fare, line_name, dep_stop, arr_stop, walk_m in routes:
        key = ("data__amap_route", tuple(sorted({"origin": origin, "destination": dest, "mode": mode, "city": "杭州"}.items())))
        if mode == "walking":
            route_entry = {
                "duration_s": str(dur_s),
                "distance_m": str(dist_m),
                "steps": [{"instruction": line_name, "distance_m": str(dist_m), "duration_s": str(dur_s)}],
                "geometry": f"{origin};{dest}",
            }
        else:
            route_entry = {
                "duration_s": str(dur_s),
                "distance_m": str(dist_m),
                "walking_distance_m": str(walk_m),
                "fare_cny": str(fare),
                "segments": [{"buslines": [{"name": line_name, "departure_stop": dep_stop, "arrival_stop": arr_stop}]}],
                "geometry": f"{origin};{dest}",
            }
        table[key] = {
            "ok": True,
            "tool": "data__amap_route",
            "data": {"mode": mode, "routes": [route_entry]},
            "meta": {"provider_id": "amap_web"},
        }
    return table


def _replay_map(table: dict[tuple[str, tuple[tuple[str, str], ...]], dict]):
    async def execute(calls: list[dict]) -> list[dict]:
        outputs: list[dict] = []
        for call in calls:
            fn = call["function"]
            args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
            key = (fn["name"], tuple(sorted((k, str(v)) for k, v in args.items())))
            payload = table.get(key)
            if payload is None and fn["name"] == "data__amap_geocode":
                payload = {"ok": True, "tool": "data__amap_geocode", "data": [], "meta": {"provider_id": "amap_web"}}
            elif payload is None:
                payload = {"ok": False, "tool": fn["name"], "error": {"code": "NO_ROUTE"}}
            outputs.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(payload, ensure_ascii=False),
                }
            )
        return outputs

    return execute


def _base_hz_messages(
    query: str,
    *,
    dates: tuple[str, ...] = ("2026-11-21", "2026-11-22"),
    outbound_payload: dict | None = None,
    return_payload: dict | None = None,
    include_weather: bool = True,
) -> list[dict]:
    msgs: list[dict] = [{"role": "user", "name": "user_request", "content": query}]
    if include_weather:
        msgs.extend(
            _tool_turn(
                "w_hz",
                "open_meteo__weather_forecast",
                {
                    "latitude": 30.25,
                    "longitude": 120.16,
                    "start_date": dates[0],
                    "end_date": dates[-1],
                    "timezone": "Asia/Shanghai",
                },
                {
                    "ok": True,
                    "tool": "open_meteo__weather_forecast",
                    "data": {
                        "daily": {
                            "time": list(dates),
                            "weather_code": [2] * len(dates),
                            "temperature_2m_min": [9.0] * len(dates),
                            "temperature_2m_max": [17.0] * len(dates),
                            "precipitation_sum": [0.0] * len(dates),
                        }
                    },
                },
            )
        )
    if outbound_payload is not None:
        msgs.extend(
            _tool_turn(
                "rail_out",
                "rail__get-tickets",
                {"date": dates[0], "fromStation": "上海", "toStation": "杭州"},
                outbound_payload,
            )
        )
    if return_payload is not None:
        msgs.extend(
            _tool_turn(
                "rail_ret",
                "rail__get-tickets",
                {"date": dates[-1], "fromStation": "杭州", "toStation": "上海"},
                return_payload,
            )
        )
    msgs.extend(
        _tool_turn(
            "dd_hz",
            "data__diandian_ask",
            {"question": "杭州经典游玩建议"},
            {
                "ok": True,
                "tool": "data__diandian_ask",
                "data": {"answer": "推荐西湖、孤山、河坊街与南宋御街，必尝片儿川和东坡肉。"},
            },
        )
    )
    return msgs


def _default_out_ok(day_date: str = "2026-11-21") -> dict:
    return {
        "ok": True,
        "tool": "rail__get-tickets",
        "data": [
            {
                "start_date": day_date,
                "arrive_date": day_date,
                "start_train_code": "G7505",
                "from_station": "上海虹桥",
                "to_station": "杭州东",
                "start_time": "08:12",
                "arrive_time": "09:05",
                "lishi": "00:53",
                "prices": [{"seat_name": "二等座", "num": "有", "price": 73.0}],
            }
        ],
    }


def _default_ret_ok(day_date: str = "2026-11-22") -> dict:
    return {
        "ok": True,
        "tool": "rail__get-tickets",
        "data": [
            {
                "start_date": day_date,
                "arrive_date": day_date,
                "start_train_code": "G7528",
                "from_station": "杭州东",
                "to_station": "上海虹桥",
                "start_time": "17:40",
                "arrive_time": "18:33",
                "lishi": "00:53",
                "prices": [{"seat_name": "二等座", "num": "有", "price": 73.0}],
            }
        ],
    }


def _sample_2d_sight_plan() -> dict:
    return {
        "days": [
            {
                "day": 1,
                "sights": [
                    {"name": "西湖", "tips": "沿湖滨漫步欣赏秋日湖景"},
                    {"name": "孤山", "tips": "游览西泠印社与湖畔园林"},
                ],
                "meal_tip": "尝片儿川等本地风味，现场按口味自选。",
            },
            {
                "day": 2,
                "sights": [
                    {"name": "河坊街", "tips": "逛历史街区体验百年老字号"},
                    {"name": "南宋御街", "tips": "感受南宋古风街巷与市井烟火"},
                ],
                "meal_tip": "附近选杭帮菜或东坡肉，现场按口味自选。",
            },
        ],
        "lodging_area": "西湖凤起路地铁周边",
        "notes": [],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        (
            "请按以下路线规划行程。\n出发地：上海\n最终目的地：杭州\n往返安排：只安排单程\n"
            "出发日期：2026-11-21\n结束日期：2026-11-22\n共1人\n总预算2000元\n"
            "旅行偏好：乘高铁二等座，想去西湖和孤山。每天只安排2至3个景点。"
        ),
        (
            "2026年11月21日至2026年11月22日，从上海去杭州玩2天，1名成人，预算2000元，"
            "乘高铁二等座，想去西湖和孤山，不返回上海。每天只安排2至3个景点。"
        ),
    ],
)
async def test_one_way_verified_rail_completes_without_phantom_return(query):
    from agent.maps.enrichment import complete_map_evidence

    msgs = _base_hz_messages(query, outbound_payload=_default_out_ok(), return_payload=None)
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    assert ctx.is_one_way is True
    assert ctx.outbound is not None and ctx.returning is None and ctx.return_leg is None
    prompt_msgs = build_sight_plan_messages(msgs, ctx)
    assert "单程铁路锚点" in prompt_msgs[-1]["content"]

    provisional = assemble_provisional_itinerary(_sample_2d_sight_plan(), ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map(_hz_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert issues == [], issues
    assert _pending_required_rail_issues(finalized, work_msgs) == []
    intercity = [row for row in finalized["transport_coverage"] if row["kind"] == "intercity"]
    assert len(intercity) == 1 and intercity[0]["status"] == "verified"
    assert finalized["budget_estimate"].get("unpriced_count", 0) == 0
    rail_prov = next(
        a for a in finalized["advisories"]
        if a.get("code") == "budget_line_provenance" and a.get("item") == "去程高铁二等座"
    )
    assert rail_prov["status"] == "verified"
    checked = check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked


@pytest.mark.asyncio
async def test_partial_rail_outbound_verified_return_tool_error():
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026年11月21日至2026年11月22日，从上海去杭州玩2天，1名成人，总预算2000元，"
        "往返高铁二等座，想去西湖和孤山。每天只安排2至3个景点。"
    )
    failed_ret = {"ok": False, "tool": "rail__get-tickets", "error": {"code": "TOOL_TIMEOUT"}}
    msgs = _base_hz_messages(query, outbound_payload=_default_out_ok(), return_payload=failed_ret)
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    assert ctx.outbound_leg is not None and ctx.outbound_leg.status == "verified"
    assert ctx.return_leg is not None and ctx.return_leg.status == "pending_unavailable"

    provisional = assemble_provisional_itinerary(_sample_2d_sight_plan(), ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map(_hz_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    first_out, _ = finalize_output(assembled, work_msgs, render_answer=True)
    patched = apply_manual_transfer_fallback(first_out, work_msgs)
    finalized, issues = finalize_output(patched, work_msgs, render_answer=True)

    assert issues == [], issues
    rail_legs = [leg for leg in finalized["transport"] if leg["mode"] == "rail"]
    assert len(rail_legs) == 2
    assert rail_legs[0]["status"] == "verified"
    assert rail_legs[1]["status"] == "pending"
    assert rail_legs[1]["fare_cny"] is None
    assert finalized["budget_estimate"]["unpriced_count"] == 1
    assert any("返程铁路待确认" in note for note in finalized["unconfirmed"])
    rail_pending = _pending_required_rail_issues(finalized, work_msgs)
    assert rail_pending and all(item.startswith("rail_query_pending:") for item in rail_pending)
    checked = check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked


@pytest.mark.asyncio
async def test_partial_rail_outbound_sold_out_return_verified():
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026年11月21日至2026年11月22日，从上海去杭州玩2天，1名成人，总预算2000元，"
        "往返高铁二等座，想去西湖和孤山。每天只安排2至3个景点。"
    )
    sold_out_out = _default_out_ok()
    sold_out_out["data"][0]["prices"][0]["num"] = "无"
    msgs = _base_hz_messages(query, outbound_payload=sold_out_out, return_payload=_default_ret_ok())
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    assert ctx.outbound_leg is not None and ctx.outbound_leg.status == "pending_insufficient_seats"
    assert ctx.return_leg is not None and ctx.return_leg.status == "verified"

    provisional = assemble_provisional_itinerary(_sample_2d_sight_plan(), ctx, msgs)
    day0_first = next(it for it in provisional["days"][0]["items"] if it["kind"] == "attraction")
    start_h, start_m = map(int, day0_first["time_slot"].split("-")[0].split(":"))
    assert start_h * 60 + start_m >= 10 * 60

    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map(_hz_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    first_out, _ = finalize_output(assembled, work_msgs, render_answer=True)
    patched = apply_manual_transfer_fallback(first_out, work_msgs)
    finalized, issues = finalize_output(patched, work_msgs, render_answer=True)

    assert issues == [], issues
    rail_legs = [leg for leg in finalized["transport"] if leg["mode"] == "rail"]
    assert len(rail_legs) == 2
    assert rail_legs[0]["status"] == "pending"
    assert rail_legs[1]["status"] == "verified"
    assert finalized["budget_estimate"]["unpriced_count"] == 1
    assert any("去程铁路待确认" in note for note in finalized["unconfirmed"])
    checked = check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked


@pytest.mark.asyncio
async def test_both_directions_out_of_14d_window_no_rail_calls_no_local_origin():
    from agent.maps.enrichment import complete_map_evidence

    today = datetime.now().astimezone().date()
    d1 = (today + timedelta(days=20)).isoformat()
    d2 = (today + timedelta(days=21)).isoformat()
    query = (
        f"{d1}至{d2}，从上海去杭州玩2天，1名成人，预算2000元，"
        "往返高铁，想去西湖和孤山。每天只安排2至3个景点。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_tool_turn(
            "dd_hz_future",
            "data__diandian_ask",
            {"question": "杭州2日游"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "推荐西湖、孤山、河坊街与南宋御街，尝片儿川。"}},
        ),
        {
            "role": "user",
            "name": "internal_feedback",
            "content": "系统已执行必查资料；去程和返程超出当前铁路可查窗口。",
        },
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    assert ctx.outbound_leg is not None and ctx.outbound_leg.status == "pending_out_of_window"
    assert ctx.return_leg is not None and ctx.return_leg.status == "pending_out_of_window"
    assert "稳健白天 09:30-17:30" in build_sight_plan_messages(msgs, ctx)[-1]["content"]

    provisional = assemble_provisional_itinerary(_sample_2d_sight_plan(), ctx, msgs)
    assert not any("市区" in str(leg.get("from_name") or "") for leg in provisional["transport"])
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map(_hz_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    first_out, _ = finalize_output(assembled, work_msgs, render_answer=True)
    patched = apply_manual_transfer_fallback(first_out, work_msgs)
    finalized, issues = finalize_output(patched, work_msgs, render_answer=True)

    assert issues == [], issues
    rail_legs = [leg for leg in finalized["transport"] if leg["mode"] == "rail"]
    assert len(rail_legs) == 2
    assert all(leg["status"] == "pending" and leg["fare_cny"] is None for leg in rail_legs)
    assert not any("上海市区" in str(leg.get("from_name") or "") for leg in finalized["transport"])
    for leg in rail_legs:
        assert not _EXPLICIT_TRAIN_CODE.search(leg["summary"])
    assert finalized["budget_estimate"]["unpriced_count"] == 1
    assert any(line["item"] == "往返高铁（车次与票价待核验）" for line in finalized["budget_estimate"]["breakdown"])
    checked = check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked


@pytest.mark.asyncio
async def test_single_day_roundtrip_rail_gaps_use_conservative_window():
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026年11月24日，从上海去杭州当天往返玩1天，1名成人，预算1000元，"
        "想去西湖和孤山。每天只安排2至3个景点。"
    )
    empty_out = {"ok": True, "tool": "rail__get-tickets", "data": []}
    empty_ret = {"ok": True, "tool": "rail__get-tickets", "data": []}
    msgs_empty = _base_hz_messages(query, dates=("2026-11-24",), outbound_payload=empty_out, return_payload=empty_ret)
    ctx_empty = supports_deterministic_assembly(query, msgs_empty)
    assert ctx_empty is not None
    assert ctx_empty.outbound_leg is not None and ctx_empty.outbound_leg.status == "pending_no_direct"
    assert ctx_empty.return_leg is not None and ctx_empty.return_leg.status == "pending_no_direct"

    prov = assemble_provisional_itinerary(
        {
            "sights": [
                {"name": "西湖", "tips": "沿湖漫步看秋景"},
                {"name": "孤山", "tips": "游览西泠印社与湖畔文化区"},
            ],
            "meal_tip": "附近吃片儿川，现场按口味自选。",
            "notes": [],
        },
        ctx_empty,
        msgs_empty,
    )
    day_items = prov["days"][0]["items"]
    first_start = day_items[0]["time_slot"].split("-")[0]
    last_end = day_items[-1]["time_slot"].split("-")[1]
    assert first_start >= "09:30" and last_end <= "17:00"
    assert any("当天往返尚有未核验铁路方向" in note for note in prov["unconfirmed"])

    work_msgs = deepcopy(msgs_empty)
    mapped = await complete_map_evidence(prov, work_msgs, _replay_map(_hz_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    first_out, _ = finalize_output(assembled, work_msgs, render_answer=True)
    patched = apply_manual_transfer_fallback(first_out, work_msgs)
    finalized, issues = finalize_output(patched, work_msgs, render_answer=True)
    assert issues == [], issues
    assert check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)["valid"] is True

    # Infeasible same-day return (< 180 min after outbound arrival) degrades return leg cleanly.
    early_ret = {
        "ok": True,
        "tool": "rail__get-tickets",
        "data": [
            {
                "start_date": "2026-11-24",
                "arrive_date": "2026-11-24",
                "start_train_code": "G7508",
                "from_station": "杭州东",
                "to_station": "上海虹桥",
                "start_time": "09:30",
                "arrive_time": "10:30",
                "lishi": "01:00",
                "prices": [{"seat_name": "二等座", "num": "有", "price": 73.0}],
            }
        ],
    }
    early_out = _default_out_ok("2026-11-24")
    early_out["data"][0]["start_time"] = "07:00"
    early_out["data"][0]["arrive_time"] = "08:00"
    early_out["data"][0]["lishi"] = "01:00"
    msgs_short = _base_hz_messages(query, dates=("2026-11-24",), outbound_payload=early_out, return_payload=early_ret)
    ctx_short = supports_deterministic_assembly(query, msgs_short)
    assert ctx_short is not None
    assert ctx_short.outbound is not None
    assert ctx_short.returning is None and ctx_short.return_leg is not None
    assert ctx_short.return_leg.status == "pending_no_direct"
    assert "当天往返有效停留时间不足" in ctx_short.return_leg.reason


def test_rail_degradation_preserves_safety_boundaries():
    base_query = "2026年11月24日，从上海去杭州玩1天，1名成人，预算1000元，想去西湖和孤山。"
    msgs = _base_hz_messages(base_query, dates=("2026-11-24",), outbound_payload=_default_out_ok("2026-11-24"), return_payload=None)
    assert supports_deterministic_assembly(base_query + " 乘坐G7505。", msgs) is None
    assert supports_deterministic_assembly(base_query + " 上午09:00出发。", msgs) is None
    assert supports_deterministic_assembly(base_query + " 订机票前往。", msgs) is None
    assert supports_deterministic_assembly(base_query + " 航班出行。", msgs) is None
    assert supports_deterministic_assembly(base_query, [{"role": "user", "name": "user_request", "content": base_query}]) is None
    assert supports_single_day_rail_assembly(base_query + " 当天往返。", msgs) is None
