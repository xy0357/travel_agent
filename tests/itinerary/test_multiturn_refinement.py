"""Tests for Phase 3 Stage 1 multi-turn incremental refinement across planning & assembly."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from datetime import date

import pytest

from agent.itinerary.assembler import (
    assemble_provisional_itinerary,
    build_sight_plan_messages,
    finalize_assembled_itinerary,
    supports_deterministic_assembly,
)
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.validation import check_itinerary
from agent.planning.intent import parse_intent, resolve_followup
from agent.planning.requests import (
    daily_sight_count_bounds,
    excluded_requested_places,
    requested_places,
)


def _tool_turn(call_id: str, name: str, args: dict, payload: dict) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(payload, ensure_ascii=False),
        },
    ]


def _city_weather_turns(city_specs: list[tuple[str, float, float, list[str]]]) -> list[dict]:
    msgs: list[dict] = []
    for idx, (city, lat, lng, dates) in enumerate(city_specs):
        msgs.extend(
            _tool_turn(
                f"geo_{idx}",
                "data__amap_geocode",
                {"address": city, "city": city},
                {
                    "ok": True,
                    "tool": "data__amap_geocode",
                    "data": [
                        {
                            "name": f"{city}市",
                            "formatted_address": f"{city}市",
                            "location": f"{lng},{lat}",
                            "level": "市",
                        }
                    ],
                },
            )
        )
        msgs.extend(
            _tool_turn(
                f"weather_{idx}",
                "open_meteo__weather_forecast",
                {
                    "latitude": lat,
                    "longitude": lng,
                    "start_date": dates[0],
                    "end_date": dates[-1],
                    "timezone": "Asia/Shanghai",
                },
                {
                    "ok": True,
                    "tool": "open_meteo__weather_forecast",
                    "data": {
                        "daily": {
                            "time": dates,
                            "weather_code": [2] * len(dates),
                            "temperature_2m_min": [10.0] * len(dates),
                            "temperature_2m_max": [18.0] * len(dates),
                            "precipitation_sum": [0.0] * len(dates),
                        }
                    },
                },
            )
        )
    return msgs


def _rail_ok(
    travel_date: str,
    code: str,
    from_station: str,
    to_station: str,
    dep: str,
    arr: str,
    lishi: str,
    fare: float,
    *,
    num: str = "有",
) -> dict:
    return {
        "ok": True,
        "tool": "rail__get-tickets",
        "data": [
            {
                "start_date": travel_date,
                "arrive_date": travel_date,
                "start_train_code": code,
                "from_station": from_station,
                "to_station": to_station,
                "start_time": dep,
                "arrive_time": arr,
                "lishi": lishi,
                "prices": [{"seat_name": "二等座", "num": num, "price": fare}],
            }
        ],
    }


def _rail_rows(travel_date: str, rows: list[tuple[str, str, str, str, str, str, float, str]]) -> dict:
    return {
        "ok": True,
        "tool": "rail__get-tickets",
        "data": [
            {
                "start_date": travel_date,
                "arrive_date": travel_date,
                "start_train_code": code,
                "from_station": fs,
                "to_station": ts,
                "start_time": dep,
                "arrive_time": arr,
                "lishi": lishi,
                "prices": [{"seat_name": "二等座", "num": num, "price": fare}],
            }
            for code, fs, ts, dep, arr, lishi, fare, num in rows
        ],
    }


def _norm_arg(key: str, value: object) -> str:
    text = str(value)
    if key in {"origin", "destination"} and "," in text:
        try:
            return ",".join(f"{float(part):.6f}" for part in text.split(","))
        except ValueError:
            return text
    return text


def _nearby(loc1: str, loc2: str) -> bool:
    lng1, lat1 = (float(x) for x in loc1.split(","))
    lng2, lat2 = (float(x) for x in loc2.split(","))
    km = math.hypot((lng1 - lng2) * 95.0, (lat1 - lat2) * 111.0)
    return km <= 1.5


def _build_map_table(places_by_city: dict[str, dict[str, tuple[str, str, str]]]) -> dict[tuple[str, tuple[tuple[str, str], ...]], dict]:
    table: dict[tuple[str, tuple[tuple[str, str], ...]], dict] = {}
    for city, city_places in places_by_city.items():
        for address, (poi_id, name, location) in city_places.items():
            key = ("data__amap_geocode", tuple(sorted({"address": address, "city": city}.items())))
            poi_type = (
                "交通设施服务;火车站;火车站"
                if "站" in name
                else "住宿服务;宾馆酒店;五星级宾馆"
                if name.endswith(("酒店", "宾馆", "饭店", "民宿", "客栈", "旅馆"))
                else "风景名胜;风景名胜;国家级景点"
            )
            table[key] = {
                "ok": True,
                "tool": "data__amap_geocode",
                "data": [
                    {
                        "id": poi_id,
                        "name": name,
                        "formatted_address": f"{city}市{name}",
                        "location": location,
                        "level": "兴趣点",
                        "type": poi_type,
                    }
                ],
                "meta": {"provider_id": "amap_web"},
            }
        unique_pts = list({loc: name for _addr, (_, name, loc) in city_places.items()}.items())
        for loc1, name1 in unique_pts:
            for loc2, name2 in unique_pts:
                if loc1 == loc2:
                    continue
                lng1, lat1 = (float(x) for x in loc1.split(","))
                lng2, lat2 = (float(x) for x in loc2.split(","))
                direct_m = max(400, round(math.hypot((lng1 - lng2) * 95.0, (lat1 - lat2) * 111.0) * 1000))
                mode = "walking" if _nearby(loc1, loc2) else "transit"
                if mode == "walking":
                    dist_m = max(direct_m, round(direct_m * 1.15))
                    dur_s = max(360, round(dist_m / 1.25))
                    route_entry = {
                        "duration_s": str(dur_s),
                        "distance_m": str(dist_m),
                        "steps": [{"instruction": f"沿街步行至{name2}", "distance_m": str(dist_m), "duration_s": str(dur_s)}],
                        "geometry": f"{loc1};{loc2}",
                    }
                else:
                    dist_m = max(direct_m + 1500, round(direct_m * 1.25))
                    dur_s = max(900, min(2700, 600 + dist_m // 6))
                    route_entry = {
                        "duration_s": str(dur_s),
                        "distance_m": str(dist_m),
                        "walking_distance_m": "350",
                        "fare_cny": "3.0",
                        "segments": [{"buslines": [{"name": "地铁1号线", "departure_stop": name1, "arrival_stop": name2}]}],
                        "geometry": f"{loc1};{loc2}",
                    }
                route_args = {"origin": loc1, "destination": loc2, "mode": mode, "city": city}
                key = ("data__amap_route", tuple(sorted((k, _norm_arg(k, v)) for k, v in route_args.items())))
                table[key] = {
                    "ok": True,
                    "tool": "data__amap_route",
                    "data": {"mode": mode, "routes": [route_entry]},
                    "meta": {"provider_id": "amap_web"},
                }
    return table


def _replay_map(
    table: dict[tuple[str, tuple[tuple[str, str], ...]], dict],
    call_log: list[tuple[str, dict]] | None = None,
):
    async def execute(calls: list[dict]) -> list[dict]:
        outputs: list[dict] = []
        for call in calls:
            fn = call["function"]
            args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
            if call_log is not None:
                call_log.append((fn["name"], dict(args)))
            key = (fn["name"], tuple(sorted((k, _norm_arg(k, v)) for k, v in args.items())))
            payload = table.get(key)
            if payload is None and fn["name"] == "data__amap_geocode":
                city = str(args.get("city") or "")
                address = str(args.get("address") or "").removeprefix(city).strip()
                payload = table.get((fn["name"], tuple(sorted({"address": address, "city": city}.items()))))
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


def test_resolve_followup_sight_replace_cancel_add_and_day_index_guard():
    turn1 = (
        "2026-11-21至2026-11-22，从上海去杭州玩2天，2名成人，预算3000元，"
        "往返高铁二等座，想去西湖、孤山和河坊街，不爬山，午间休息，每天安排2至3个景点。"
    )
    turn2 = (
        "把第2天的河坊街换成灵隐寺，不去河坊街了，预算降到2500元，改成3个人，"
        "可以爬山，取消午休，改成每天只安排2个景点。"
    )
    history = [
        {"role": "system", "content": "rules"},
        {"role": "user", "name": "user_request", "content": turn1},
        {"role": "assistant", "content": "已为你生成杭州2日游方案。"},
    ]
    resolved = resolve_followup(turn2, history)
    assert resolved.startswith("出发地：上海\n\n目的地：杭州。")
    assert resolved.count("\n本次补充：") == 1

    slots = parse_intent(resolved, today=date(2026, 11, 20))
    assert slots["origin"] == "上海"
    assert slots["destination"] == "杭州"
    assert slots["days"] == 2
    assert slots["start_date"] == "2026-11-21"
    assert slots["end_date"] == "2026-11-22"
    assert slots["travelers"] == 3
    assert slots["budget_cny"] == pytest.approx(2500.0)
    assert "不爬山" not in (slots.get("preferences") or [])

    assert requested_places(resolved) == ["西湖", "孤山", "灵隐寺"]
    assert "河坊街" in excluded_requested_places(resolved)
    assert daily_sight_count_bounds(resolved, explicit_maximum=True) == (2, 2)


@pytest.mark.asyncio
async def test_multiturn_single_city_sight_replacement_excludes_cancelled_fallback_poi_e2e():
    from agent.maps.enrichment import complete_map_evidence

    turn1 = (
        "2026-11-23，从上海去苏州当天往返玩1天，1名成人，预算800元，"
        "往返高铁二等座，想去拙政园和平江路。每天只安排2个景点。"
    )
    turn2 = "把平江路换成留园，预算降到600元，每天只安排2个景点。"
    history = [
        {"role": "system", "content": "rules"},
        {"role": "user", "name": "user_request", "content": turn1},
        {"role": "assistant", "content": "已为你生成苏州1日游。"},
    ]
    resolved = resolve_followup(turn2, history)

    map_places_table = {
        "苏州": {
            "苏州站": ("B020004SZS", "苏州站", "120.610700,31.329600"),
            "苏州": ("B020004SZS", "苏州站", "120.610700,31.329600"),
            "拙政园": ("B020004ZZY", "拙政园", "120.629000,31.324000"),
            "平江路": ("B020004PJL", "平江路", "120.631000,31.318000"),
            "留园": ("B020004LY1", "留园", "120.592000,31.316000"),
        }
    }
    msgs = [
        {"role": "user", "name": "user_request", "content": resolved},
        *_city_weather_turns([("苏州", 31.299379, 120.619585, ["2026-11-23"])]),
        *_tool_turn(
            "rail_sh_sz",
            "rail__get-tickets",
            {"date": "2026-11-23", "fromStation": "上海", "toStation": "苏州"},
            _rail_ok("2026-11-23", "G7006", "上海虹桥", "苏州", "08:00", "08:28", "00:28", 35.0),
        ),
        *_tool_turn(
            "rail_sz_sh",
            "rail__get-tickets",
            {"date": "2026-11-23", "fromStation": "苏州", "toStation": "上海"},
            _rail_ok("2026-11-23", "G7027", "苏州", "上海虹桥", "18:00", "18:28", "00:28", 35.0),
        ),
        *_tool_turn(
            "dd_sz",
            "data__diandian_ask",
            {"question": "苏州1日游建议"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "推荐拙政园、平江路和留园，尝松鼠鳜鱼。"}},
        ),
    ]
    ctx = supports_deterministic_assembly(resolved, msgs)
    assert ctx is not None
    assert "平江路" in ctx.excluded_places
    assert "留园" in ctx.required_places and "拙政园" in ctx.required_places

    prompt_msgs = build_sight_plan_messages(msgs, ctx)
    assert "已取消/不安排景点：平江路" in prompt_msgs[-1]["content"]

    # Simulate model still outputting the old cancelled sight "平江路".
    stale_model_plan = {
        "sights": [
            {"name": "拙政园", "tips": "赏苏州古典园林山水景观与建筑细节"},
            {"name": "平江路", "tips": "漫步江南水乡古巷品特色小吃"},
        ],
        "meal_tip": "可品尝松鼠鳜鱼等苏帮菜，不指定具体餐厅，现场按口味自选。",
        "notes": [],
    }
    provisional = assemble_provisional_itinerary(stale_model_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(
        provisional, work_msgs, _replay_map(_build_map_table(map_places_table))
    )
    assembled = finalize_assembled_itinerary(mapped, query=resolved, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert issues == [], issues
    assert finalized["request_summary"]["budget_cny"] == pytest.approx(600.0)
    titles = [it["title"] for it in finalized["days"][0]["items"] if it["kind"] == "attraction"]
    assert set(titles) == {"拙政园", "留园"}
    assert "平江路" not in " ".join(titles)
    assert check_itinerary(finalized, query=resolved, messages=work_msgs, require_experience=True)["valid"] is True


@pytest.mark.asyncio
async def test_multiturn_multi_city_preserves_segments_and_applies_delta_e2e():
    from agent.maps.enrichment import complete_map_evidence

    turn1 = (
        "2026-11-21至2026-11-23，从上海出发先去苏州玩1天，再去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，想去拙政园、平江路和西湖。每天只安排2个景点。"
    )
    turn2 = "把第1天苏州的平江路换成寒山寺，预算降到2600元。"
    history = [
        {"role": "system", "content": "rules"},
        {"role": "user", "name": "user_request", "content": turn1},
        {"role": "assistant", "content": "已为你生成苏州+杭州3日串联方案。"},
    ]
    resolved = resolve_followup(turn2, history)
    slots = parse_intent(resolved, today=date(2026, 11, 20))
    assert slots["origin"] == "上海"
    assert slots["destination"] == "杭州"
    assert slots["days"] == 3
    assert slots["budget_cny"] == pytest.approx(2600.0)
    assert [seg["city"] for seg in slots.get("city_segments") or []] == ["苏州", "杭州"]
    assert [seg["days"] for seg in slots.get("city_segments") or []] == [1, 2]
    assert set(requested_places(resolved)) == {"拙政园", "西湖", "寒山寺"}
    assert "平江路" in excluded_requested_places(resolved)

    mc_map = {
        "苏州": {
            "苏州站": ("B020004SZS", "苏州站", "120.610700,31.329600"),
            "苏州": ("B020004SZS", "苏州站", "120.610700,31.329600"),
            "拙政园": ("B020004ZZY", "拙政园", "120.629000,31.324000"),
            "寒山寺": ("B020004HSS", "寒山寺", "120.568000,31.313000"),
            "平江路": ("B020004PJL", "平江路", "120.631000,31.318000"),
        },
        "杭州": {
            "杭州东站": ("B023B06422", "杭州东站", "120.213100,30.291000"),
            "杭州东": ("B023B06422", "杭州东站", "120.213100,30.291000"),
            "西湖": ("B023B06W7R", "西湖", "120.148935,30.242764"),
            "孤山": ("B023B06GS1", "孤山", "120.143600,30.253500"),
            "河坊街": ("B023B06HF1", "河坊街", "120.171100,30.240800"),
            "南宋御街": ("B023B06NS1", "南宋御街", "120.172500,30.242900"),
        },
    }
    msgs = [
        {"role": "user", "name": "user_request", "content": resolved},
        *_city_weather_turns([
            ("苏州", 31.299379, 120.619585, ["2026-11-21"]),
            ("杭州", 30.274084, 120.155070, ["2026-11-22", "2026-11-23"]),
        ]),
        *_tool_turn(
            "rail_sh_sz",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "苏州"},
            _rail_ok("2026-11-21", "G7006", "上海虹桥", "苏州", "08:00", "08:28", "00:28", 35.0),
        ),
        *_tool_turn(
            "rail_sz_hz",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "苏州", "toStation": "杭州"},
            _rail_ok("2026-11-22", "G7385", "苏州", "杭州东", "07:30", "08:50", "01:20", 118.0),
        ),
        *_tool_turn(
            "rail_hz_sh",
            "rail__get-tickets",
            {"date": "2026-11-23", "fromStation": "杭州", "toStation": "上海"},
            _rail_ok("2026-11-23", "G7528", "杭州东", "上海虹桥", "17:40", "18:33", "00:53", 73.0),
        ),
        *_tool_turn(
            "dd_mc",
            "data__diandian_ask",
            {"question": "苏杭多城建议"},
            {
                "ok": True,
                "tool": "data__diandian_ask",
                "data": {"answer": "苏州推荐拙政园、寒山寺，尝松鼠鳜鱼；杭州推荐西湖、孤山、河坊街与南宋御街，尝片儿川。"},
            },
        ),
    ]
    ctx = supports_deterministic_assembly(resolved, msgs)
    assert ctx is not None and ctx.is_multi_city
    assert ctx.day_cities == ("苏州", "杭州", "杭州")
    assert "平江路" in ctx.excluded_places

    raw_plan = {
        "days": [
            {
                "sights": [
                    {"name": "拙政园", "tips": "游览姑苏古典园林精品布局"},
                    {"name": "寒山寺", "tips": "游览古刹钟楼感受江南禅意氛围"},
                ],
                "meal_tip": "可品尝松鼠鳜鱼等当地菜肴，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "西湖", "tips": "沿湖漫步感受湖光山色风貌"},
                    {"name": "孤山", "tips": "打卡孤山文化园林与印社胜景"},
                ],
                "meal_tip": "可品尝片儿川等杭帮面点，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "河坊街", "tips": "逛老字号商业街区体会市井民俗"},
                    {"name": "南宋御街", "tips": "漫步南宋古街感受传统风貌"},
                ],
                "meal_tip": "可品尝片儿川等地方风味，现场按口味自选。",
            },
        ],
        "lodging_area": "凤起路地铁周边",
        "notes": [],
    }
    provisional = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(
        provisional, work_msgs, _replay_map(_build_map_table(mc_map))
    )
    assembled = finalize_assembled_itinerary(mapped, query=resolved, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert issues == [], issues
    assert finalized["request_summary"]["budget_cny"] == pytest.approx(2600.0)
    day0_titles = [it["title"] for it in finalized["days"][0]["items"] if it["kind"] == "attraction"]
    assert set(day0_titles) == {"拙政园", "寒山寺"}
    assert "平江路" not in day0_titles
    assert check_itinerary(finalized, query=resolved, messages=work_msgs, require_experience=True)["valid"] is True


# ---------------------------------------------------------------------------
# Phase 4 Stage 3 (P2): Multi-turn incremental refinement unit & E2E coverage
# ---------------------------------------------------------------------------


def test_p2_parse_travelers_budget_rail_time_and_day_targets():
    from agent.itinerary.assembler import (
        extract_requested_lodging,
        extract_requested_lodging_area,
    )
    from agent.planning.intent import parse_rail_time_preferences
    from agent.planning.requests import day_targeted_place_requests

    # 1. Traveler latest-turn / delta overrides without double-counting subsets.
    s1 = parse_intent("2026-11-21去杭州，1人。\n本次补充：改成2位成人", today=date(2026, 11, 20))
    assert s1["travelers"] == 2
    s2 = parse_intent("2026-11-21去杭州，人数调到3人，预算增至5500元", today=date(2026, 11, 20))
    assert s2["travelers"] == 3 and s2["budget_cny"] == pytest.approx(5500.0)
    s3 = parse_intent("2026-11-21去杭州，2大1小", today=date(2026, 11, 20))
    assert s3["travelers"] == 3
    s4 = parse_intent("2026-11-21去杭州，一家三口", today=date(2026, 11, 20))
    assert s4["travelers"] == 3
    s5 = parse_intent("2026-11-21去杭州，3名成人含两位65岁长辈", today=date(2026, 11, 20))
    assert s5["travelers"] == 3

    # 2. Lodging swap vs lodging area latest-turn resolution & cancellation.
    merged_hotel = "入住杭州西湖国宾馆。\n本次补充：酒店换成杭州君悦酒店"
    assert extract_requested_lodging(merged_hotel) == "杭州君悦酒店"
    assert extract_requested_lodging_area(merged_hotel) is None
    assert "杭州西湖国宾馆" not in excluded_requested_places(merged_hotel)
    assert "杭州君悦酒店" not in requested_places(merged_hotel)

    merged_area = "入住杭州西湖国宾馆。\n本次补充：住宿区域改到钱江新城附近"
    assert extract_requested_lodging(merged_area) is None
    assert extract_requested_lodging_area(merged_area) == "钱江新城附近"

    # 3. Directional rail window preferences must NOT misfire on sight activity times or hotel returns.
    assert parse_rail_time_preferences("上午逛西湖、下午去河坊街、晚上看夜景、傍晚回杭州君悦酒店") == (None, None)
    assert parse_rail_time_preferences("去程改下午出发") == ((12, 18), None)
    assert parse_rail_time_preferences("返程改早一点") == (None, (14, 17))
    assert parse_rail_time_preferences("去程不赶早，返程想晚点回上海") == ((9, 13), (18, 24))
    assert parse_rail_time_preferences("返程想晚一点出发") == (None, (18, 24))

    # 4. Day-targeted place requests + multi-city segment retention on sight/hotel delta edits.
    turn1_mc = (
        "2026-11-21至2026-11-23，从上海出发先去苏州玩1天，再去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，想去拙政园、平江路、西湖和河坊街。每天只安排2个景点。"
    )
    hist_mc = [
        {"role": "system", "content": "rules"},
        {"role": "user", "name": "user_request", "content": turn1_mc},
        {"role": "assistant", "content": "已生成苏杭3日游。"},
    ]
    res_day2_replace = resolve_followup("第2天把河坊街换成孤山", hist_mc)
    slots_day2 = parse_intent(res_day2_replace, today=date(2026, 11, 20))
    assert [seg["city"] for seg in slots_day2.get("city_segments") or []] == ["苏州", "杭州"]
    assert day_targeted_place_requests(res_day2_replace) == {1: ["孤山"]}

    # "第2天改去孤山" and "酒店改到杭州君悦酒店" must NOT wipe preserved city_segments.
    res_sight_goto = resolve_followup("第2天改去孤山，不去河坊街了", hist_mc)
    assert [seg["city"] for seg in parse_intent(res_sight_goto).get("city_segments") or []] == ["苏州", "杭州"]
    assert day_targeted_place_requests(res_sight_goto) == {1: ["孤山"]}
    res_hotel_goto = resolve_followup("酒店改到杭州君悦酒店", hist_mc)
    assert [seg["city"] for seg in parse_intent(res_hotel_goto).get("city_segments") or []] == ["苏州", "杭州"]


@pytest.mark.asyncio
async def test_multiturn_hotel_swap_updates_stay_anchor_routes_and_walking_e2e():
    from agent.itinerary.disclosures import is_disclosed_issue
    from agent.itinerary.walking import build_daily_walking_coverage
    from agent.maps.enrichment import complete_map_evidence
    from agent.schemas import Itinerary

    turn1 = (
        "2026-11-21至2026-11-22，从上海去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，入住杭州西湖国宾馆，想去西湖、河坊街、孤山和南宋御街，每天步行不超过5公里。"
    )
    hz_places = {
        "杭州": {
            "杭州东站": ("B023B06422", "杭州东站", "120.213100,30.291000"),
            "杭州东": ("B023B06422", "杭州东站", "120.213100,30.291000"),
            "西湖": ("B023B06W7R", "西湖", "120.148935,30.242764"),
            "河坊街": ("B023B06HF1", "河坊街", "120.171100,30.240800"),
            "孤山": ("B023B06GS1", "孤山", "120.143600,30.253500"),
            "南宋御街": ("B023B06NS1", "南宋御街", "120.172500,30.242900"),
            "杭州西湖国宾馆": ("B023B09IGU", "杭州西湖国宾馆", "120.133672,30.235031"),
            "杭州君悦酒店": ("B023B0HYAT", "杭州君悦酒店", "120.161800,30.259100"),
        }
    }
    table = _build_map_table(hz_places)
    raw_plan = {
        "days": [
            {
                "sights": [
                    {"name": "西湖", "tips": "沿湖漫步欣赏湖景。"},
                    {"name": "河坊街", "tips": "逛历史商业街区。"},
                ],
                "meal_tip": "尝片儿川，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "孤山", "tips": "参观印社文化景区。"},
                    {"name": "南宋御街", "tips": "漫步南宋古街品风味。"},
                ],
                "meal_tip": "尝定胜糕，现场按口味自选。",
            },
        ],
        "lodging_area": "西湖湖滨一带",
        "notes": [],
    }
    turn1_base_msgs = [
        {"role": "user", "name": "user_request", "content": turn1},
        *_city_weather_turns([("杭州", 30.274084, 120.155070, ["2026-11-21", "2026-11-22"])]),
        *_tool_turn(
            "rail_out",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "杭州"},
            _rail_ok("2026-11-21", "G7301", "上海虹桥", "杭州东", "08:00", "08:48", "00:48", 73.0),
        ),
        *_tool_turn(
            "rail_ret",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "杭州", "toStation": "上海"},
            _rail_ok("2026-11-22", "G7320", "杭州东", "上海虹桥", "18:20", "19:08", "00:48", 73.0),
        ),
        *_tool_turn(
            "dd_hz",
            "data__diandian_ask",
            {"question": "杭州2日游建议"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "推荐西湖、河坊街、孤山、南宋御街，尝片儿川与定胜糕。"}},
        ),
    ]
    ctx1 = supports_deterministic_assembly(turn1, turn1_base_msgs)
    assert ctx1 is not None
    prov1 = assemble_provisional_itinerary(raw_plan, ctx1, turn1_base_msgs)
    assert prov1["days"][0]["items"][-1]["title"] == "晚餐与返回杭州西湖国宾馆"
    work1 = deepcopy(turn1_base_msgs)
    mapped1 = await complete_map_evidence(prov1, work1, _replay_map(table))
    fin1, issues1 = finalize_output(
        finalize_assembled_itinerary(mapped1, query=turn1, messages=work1),
        work1,
        render_answer=True,
    )
    non_disclosed1 = [i for i in issues1 if not is_disclosed_issue(i, fin1)]
    assert non_disclosed1 == [], non_disclosed1
    assert not any(i.startswith(("schedule_conflict:", "constraint_exceeded:")) for i in issues1)

    # Turn 2: swap explicit hotel -> 杭州君悦酒店; unchanged sight->sight routes in history must be reused.
    history = [
        {"role": "system", "content": "rules"},
        {"role": "user", "name": "user_request", "content": turn1},
        {"role": "assistant", "content": fin1["answer"]},
    ]
    turn2_query = resolve_followup("酒店换成杭州君悦酒店", history)
    tool_history = [msg for msg in work1 if msg.get("role") in {"assistant", "tool"}]
    turn2_msgs = [{"role": "user", "name": "user_request", "content": turn2_query}, *tool_history]
    ctx2 = supports_deterministic_assembly(turn2_query, turn2_msgs)
    assert ctx2 is not None
    prov2 = assemble_provisional_itinerary(raw_plan, ctx2, turn2_msgs)
    assert prov2["days"][0]["items"][-1]["title"] == "晚餐与返回杭州君悦酒店"

    call_log2: list[tuple[str, dict]] = []
    mapped2 = await complete_map_evidence(prov2, turn2_msgs, _replay_map(table, call_log2))
    fin2, issues2 = finalize_output(
        finalize_assembled_itinerary(mapped2, query=turn2_query, messages=turn2_msgs),
        turn2_msgs,
        render_answer=True,
    )
    non_disclosed2 = [i for i in issues2 if not is_disclosed_issue(i, fin2)]
    assert non_disclosed2 == [], non_disclosed2
    assert not any(i.startswith(("schedule_conflict:", "constraint_exceeded:")) for i in issues2)
    stay2 = fin2["days"][0]["items"][-1]
    assert stay2["kind"] == "stay" and stay2["title"] == "晚餐与返回杭州君悦酒店"
    assert not any(
        "杭州西湖国宾馆" in (leg.get("from_name", ""), leg.get("to_name", ""))
        for leg in fin2["transport"]
    )
    assert any(
        leg.get("day_index") == 0
        and leg.get("from_name") == "河坊街"
        and leg.get("to_name") == "杭州君悦酒店"
        and leg.get("status") == "verified"
        for leg in fin2["transport"]
    )
    assert any(
        leg.get("day_index") == 1
        and leg.get("from_name") == "杭州君悦酒店"
        and leg.get("to_name") == "孤山"
        and leg.get("status") == "verified"
        for leg in fin2["transport"]
    )
    covs2 = build_daily_walking_coverage(Itinerary.model_validate(fin2), turn2_msgs, limit_m=5000.0)
    assert any(seg.to_name == "杭州君悦酒店" and seg.status == "verified" for seg in covs2[0].segments)
    assert any(seg.from_name == "杭州君悦酒店" and seg.status == "verified" for seg in covs2[1].segments)
    # Turn 1 had 5 local legs; only the 2 changed hotel endpoints needed fresh Amap route lookups!
    route_calls2 = [args for name, args in call_log2 if name == "data__amap_route"]
    assert len(route_calls2) == 2

    # Turn 3: switching to an explicit lodging area ("住宿区域改到钱江新城附近") drops the old hotel & updates guidance.
    history2 = [*history, {"role": "user", "name": "user_request", "content": turn2_query}, {"role": "assistant", "content": fin2["answer"]}]
    turn3_query = resolve_followup("住宿区域改到钱江新城附近，取消步行限制", history2)
    turn3_msgs = [{"role": "user", "name": "user_request", "content": turn3_query}, *tool_history]
    ctx3 = supports_deterministic_assembly(turn3_query, turn3_msgs)
    assert ctx3 is not None and ctx3.walking_limit_m is None
    prov3 = assemble_provisional_itinerary(raw_plan, ctx3, turn3_msgs)
    assert not any(it.get("kind") == "stay" for it in prov3["days"][0]["items"])
    assert any("钱江新城附近" in note for note in prov3["unconfirmed"])
    mapped3 = await complete_map_evidence(prov3, turn3_msgs, _replay_map(table))
    fin3, issues3 = finalize_output(
        finalize_assembled_itinerary(mapped3, query=turn3_query, messages=turn3_msgs),
        turn3_msgs,
        render_answer=True,
    )
    assert issues3 == [], issues3
    assert any("钱江新城附近" in note for note in fin3["unconfirmed"])
    assert not any("杭州君悦酒店" in it.get("title", "") for day in fin3["days"] for it in day["items"])


@pytest.mark.asyncio
async def test_multiturn_travelers_and_budget_recalculates_rail_multiplier_and_seats_e2e():
    from agent.maps.enrichment import complete_map_evidence

    turn1 = (
        "2026-11-21至2026-11-22，从上海去杭州玩2天，1名成人，预算2000元，"
        "往返高铁二等座，含1晚住宿，想去西湖、河坊街、孤山和南宋御街。"
    )
    turn2 = resolve_followup(
        "改成2位成人，预算提高到4500元",
        [
            {"role": "system", "content": "rules"},
            {"role": "user", "name": "user_request", "content": turn1},
            {"role": "assistant", "content": "已生成1人杭州方案。"},
        ],
    )
    hz_map = {
        "杭州": {
            "杭州东站": ("B023B06422", "杭州东站", "120.213100,30.291000"),
            "杭州东": ("B023B06422", "杭州东站", "120.213100,30.291000"),
            "西湖": ("B023B06W7R", "西湖", "120.148935,30.242764"),
            "河坊街": ("B023B06HF1", "河坊街", "120.171100,30.240800"),
            "孤山": ("B023B06GS1", "孤山", "120.143600,30.253500"),
            "南宋御街": ("B023B06NS1", "南宋御街", "120.172500,30.242900"),
        }
    }
    raw_plan = {
        "days": [
            {
                "sights": [
                    {"name": "西湖", "tips": "沿湖漫步欣赏湖景。"},
                    {"name": "河坊街", "tips": "游览历史商业街区。"},
                ],
                "meal_tip": "尝片儿川，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "孤山", "tips": "参观印社景区。"},
                    {"name": "南宋御街", "tips": "漫步南宋古街。"},
                ],
                "meal_tip": "尝定胜糕，现场按口味自选。",
            },
        ],
        "lodging_area": "凤起路商圈",
        "notes": [],
    }
    msgs = [
        {"role": "user", "name": "user_request", "content": turn2},
        *_city_weather_turns([("杭州", 30.274084, 120.155070, ["2026-11-21", "2026-11-22"])]),
        *_tool_turn(
            "rail_out",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "杭州"},
            _rail_rows(
                "2026-11-21",
                [
                    ("G7301", "上海虹桥", "杭州东", "08:00", "08:48", "00:48", 73.0, "1"),
                    ("G7303", "上海虹桥", "杭州东", "08:30", "09:18", "00:48", 80.0, "有"),
                ],
            ),
        ),
        *_tool_turn(
            "rail_ret",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "杭州", "toStation": "上海"},
            _rail_rows(
                "2026-11-22",
                [
                    ("G7320", "杭州东", "上海虹桥", "18:20", "19:08", "00:48", 73.0, "1"),
                    ("G7322", "杭州东", "上海虹桥", "18:40", "19:28", "00:48", 80.0, "有"),
                ],
            ),
        ),
        *_tool_turn(
            "dd_hz",
            "data__diandian_ask",
            {"question": "杭州2日游建议"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "推荐西湖、河坊街、孤山、南宋御街，尝片儿川。"}},
        ),
    ]
    ctx = supports_deterministic_assembly(turn2, msgs)
    assert ctx is not None
    assert ctx.travelers == 2
    assert ctx.budget_cny == pytest.approx(4500.0)
    assert ctx.outbound is not None and ctx.outbound.train_code == "G7303"
    assert ctx.returning is not None and ctx.returning.train_code == "G7322"

    prov = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    mapped = await complete_map_evidence(prov, msgs, _replay_map(_build_map_table(hz_map)))
    finalized, issues = finalize_output(
        finalize_assembled_itinerary(mapped, query=turn2, messages=msgs),
        msgs,
        render_answer=True,
    )
    assert issues == [], issues
    assert finalized["request_summary"]["travelers"] == 2
    assert finalized["request_summary"]["budget_cny"] == pytest.approx(4500.0)
    rail_lines = [
        line for line in finalized["budget_estimate"]["breakdown"]
        if "高铁" in line["item"]
    ]
    assert len(rail_lines) == 1
    assert rail_lines[0]["quantity"] == pytest.approx(2.0)
    assert rail_lines[0]["unit_price_cny"] == pytest.approx(160.0)
    assert rail_lines[0]["amount_cny"] == pytest.approx(320.0)
    assert finalized["budget_estimate"]["total_cny"] <= 4500.0
    assert check_itinerary(finalized, query=turn2, messages=msgs, require_experience=True)["valid"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("followup", "expected_out_code", "expected_ret_code"),
    [
        ("返程改早一点", "G7301", "G7316"),
        ("去程改下午出发", "G7311", "G7320"),
    ],
)
async def test_multiturn_directional_rail_time_preference_reselects_and_reschedules_e2e(
    followup, expected_out_code, expected_ret_code
):
    from agent.maps.enrichment import complete_map_evidence

    turn1 = (
        "2026-11-21至2026-11-22，从上海去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，含1晚住宿，想去西湖、河坊街、孤山和南宋御街。"
    )
    resolved = resolve_followup(
        followup,
        [
            {"role": "system", "content": "rules"},
            {"role": "user", "name": "user_request", "content": turn1},
            {"role": "assistant", "content": "已生成杭州2日游。"},
        ],
    )
    hz_map = {
        "杭州": {
            "杭州东站": ("B023B06422", "杭州东站", "120.213100,30.291000"),
            "杭州东": ("B023B06422", "杭州东站", "120.213100,30.291000"),
            "西湖": ("B023B06W7R", "西湖", "120.148935,30.242764"),
            "河坊街": ("B023B06HF1", "河坊街", "120.171100,30.240800"),
            "孤山": ("B023B06GS1", "孤山", "120.143600,30.253500"),
            "南宋御街": ("B023B06NS1", "南宋御街", "120.172500,30.242900"),
        }
    }
    raw_plan = {
        "days": [
            {
                "sights": [
                    {"name": "西湖", "tips": "沿湖漫步欣赏湖景。"},
                    {"name": "河坊街", "tips": "逛历史商业街区。"},
                ],
                "meal_tip": "尝片儿川，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "孤山", "tips": "参观印社景区。"},
                    {"name": "南宋御街", "tips": "漫步南宋古街。"},
                ],
                "meal_tip": "尝定胜糕，现场按口味自选。",
            },
        ],
        "lodging_area": "凤起路商圈",
        "notes": [],
    }
    msgs = [
        {"role": "user", "name": "user_request", "content": resolved},
        *_city_weather_turns([("杭州", 30.274084, 120.155070, ["2026-11-21", "2026-11-22"])]),
        *_tool_turn(
            "rail_out",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "杭州"},
            _rail_rows(
                "2026-11-21",
                [
                    ("G7301", "上海虹桥", "杭州东", "08:10", "08:58", "00:48", 73.0, "有"),
                    ("G7311", "上海虹桥", "杭州东", "13:30", "14:18", "00:48", 73.0, "有"),
                ],
            ),
        ),
        *_tool_turn(
            "rail_ret",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "杭州", "toStation": "上海"},
            _rail_rows(
                "2026-11-22",
                [
                    ("G7316", "杭州东", "上海虹桥", "14:40", "15:28", "00:48", 73.0, "有"),
                    ("G7320", "杭州东", "上海虹桥", "19:00", "19:48", "00:48", 73.0, "有"),
                ],
            ),
        ),
        *_tool_turn(
            "dd_hz",
            "data__diandian_ask",
            {"question": "杭州2日游建议"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "推荐西湖、河坊街、孤山、南宋御街，尝片儿川。"}},
        ),
    ]
    ctx = supports_deterministic_assembly(resolved, msgs)
    assert ctx is not None
    assert ctx.outbound is not None and ctx.outbound.train_code == expected_out_code
    assert ctx.returning is not None and ctx.returning.train_code == expected_ret_code

    prov = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    mapped = await complete_map_evidence(prov, msgs, _replay_map(_build_map_table(hz_map)))
    finalized, issues = finalize_output(
        finalize_assembled_itinerary(mapped, query=resolved, messages=msgs),
        msgs,
        render_answer=True,
    )
    assert issues == [], issues
    rail_legs = [leg for leg in finalized["transport"] if leg.get("mode") == "rail"]
    assert any(expected_out_code in leg["summary"] for leg in rail_legs)
    assert any(expected_ret_code in leg["summary"] for leg in rail_legs)
    assert check_itinerary(finalized, query=resolved, messages=msgs, require_experience=True)["valid"] is True


@pytest.mark.asyncio
async def test_multiturn_multi_city_day_targeted_refinement_preserves_other_city_e2e():
    from agent.maps.enrichment import complete_map_evidence

    turn1 = (
        "2026-11-21至2026-11-23，从上海出发先去苏州玩1天，再去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，含2晚住宿，想去拙政园、平江路、西湖和河坊街。每天只安排2个景点。"
    )
    mc_map = {
        "苏州": {
            "苏州站": ("B020004SZS", "苏州站", "120.610700,31.329600"),
            "苏州": ("B020004SZS", "苏州站", "120.610700,31.329600"),
            "拙政园": ("B020004ZZY", "拙政园", "120.629000,31.324000"),
            "平江路": ("B020004PJL", "平江路", "120.631000,31.318000"),
        },
        "杭州": {
            "杭州东站": ("B023B06422", "杭州东站", "120.213100,30.291000"),
            "杭州东": ("B023B06422", "杭州东站", "120.213100,30.291000"),
            "西湖": ("B023B06W7R", "西湖", "120.148935,30.242764"),
            "孤山": ("B023B06GS1", "孤山", "120.143600,30.253500"),
            "河坊街": ("B023B06HF1", "河坊街", "120.171100,30.240800"),
            "南宋御街": ("B023B06NS1", "南宋御街", "120.172500,30.242900"),
        },
    }
    table = _build_map_table(mc_map)
    turn1_msgs = [
        {"role": "user", "name": "user_request", "content": turn1},
        *_city_weather_turns([
            ("苏州", 31.299379, 120.619585, ["2026-11-21"]),
            ("杭州", 30.274084, 120.155070, ["2026-11-22", "2026-11-23"]),
        ]),
        *_tool_turn(
            "rail_sh_sz",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "苏州"},
            _rail_ok("2026-11-21", "G7006", "上海虹桥", "苏州", "08:00", "08:28", "00:28", 35.0),
        ),
        *_tool_turn(
            "rail_sz_hz",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "苏州", "toStation": "杭州"},
            _rail_ok("2026-11-22", "G7385", "苏州", "杭州东", "07:30", "08:50", "01:20", 118.0),
        ),
        *_tool_turn(
            "rail_hz_sh",
            "rail__get-tickets",
            {"date": "2026-11-23", "fromStation": "杭州", "toStation": "上海"},
            _rail_ok("2026-11-23", "G7528", "杭州东", "上海虹桥", "17:40", "18:33", "00:53", 73.0),
        ),
        *_tool_turn(
            "dd_mc",
            "data__diandian_ask",
            {"question": "苏杭多城建议"},
            {
                "ok": True,
                "tool": "data__diandian_ask",
                "data": {"answer": "苏州推荐拙政园、平江路，尝松鼠鳜鱼；杭州推荐西湖、孤山、河坊街与南宋御街，尝片儿川。"},
            },
        ),
    ]
    raw_turn1 = {
        "days": [
            {"sights": [{"name": "拙政园", "tips": "游览苏州园林。"}, {"name": "平江路", "tips": "逛平江水巷。"}], "meal_tip": "尝松鼠鳜鱼，现场按口味自选。"},
            {"sights": [{"name": "西湖", "tips": "沿湖漫步。"}, {"name": "河坊街", "tips": "逛老街。"}], "meal_tip": "尝片儿川，现场按口味自选。"},
            {"sights": [{"name": "南宋御街", "tips": "游览南宋御街。"}, {"name": "西湖湿地", "tips": "散步。"}], "meal_tip": "尝定胜糕，现场按口味自选。"},
        ],
        "lodging_area": "凤起路地铁周边",
        "notes": [],
    }
    ctx1 = supports_deterministic_assembly(turn1, turn1_msgs)
    assert ctx1 is not None
    prov1 = assemble_provisional_itinerary(raw_turn1, ctx1, turn1_msgs)
    work1 = deepcopy(turn1_msgs)
    mapped1 = await complete_map_evidence(prov1, work1, _replay_map(table))
    fin1, issues1 = finalize_output(
        finalize_assembled_itinerary(mapped1, query=turn1, messages=work1),
        work1,
        render_answer=True,
    )
    assert issues1 == [], issues1

    # Turn 2: target only Day 2 ("第2天把河坊街换成孤山").
    # Simulate an imperfect model draft that STILL puts 河坊街 on Day 2 and puts 孤山 on Day 3!
    turn2_query = resolve_followup(
        "第2天把河坊街换成孤山",
        [
            {"role": "system", "content": "rules"},
            {"role": "user", "name": "user_request", "content": turn1},
            {"role": "assistant", "content": fin1["answer"]},
        ],
    )
    tool_history = [msg for msg in work1 if msg.get("role") in {"assistant", "tool"}]
    turn2_msgs = [{"role": "user", "name": "user_request", "content": turn2_query}, *tool_history]
    ctx2 = supports_deterministic_assembly(turn2_query, turn2_msgs)
    assert ctx2 is not None and ctx2.is_multi_city
    assert ctx2.day_cities == ("苏州", "杭州", "杭州")
    assert ctx2.day_required_places == ((1, "孤山"),)
    assert "河坊街" in ctx2.excluded_places

    misplaced_raw = {
        "days": [
            {"sights": [{"name": "拙政园", "tips": "游览苏州园林。"}, {"name": "平江路", "tips": "逛平江水巷。"}], "meal_tip": "尝松鼠鳜鱼，现场按口味自选。"},
            {"sights": [{"name": "西湖", "tips": "沿湖漫步。"}, {"name": "河坊街", "tips": "逛老街。"}], "meal_tip": "尝片儿川，现场按口味自选。"},
            {"sights": [{"name": "孤山", "tips": "逛孤山。"}, {"name": "南宋御街", "tips": "游览南宋御街。"}], "meal_tip": "尝定胜糕，现场按口味自选。"},
        ],
        "lodging_area": "凤起路地铁周边",
        "notes": [],
    }
    prov2 = assemble_provisional_itinerary(misplaced_raw, ctx2, turn2_msgs)
    call_log2: list[tuple[str, dict]] = []
    mapped2 = await complete_map_evidence(prov2, turn2_msgs, _replay_map(table, call_log2))
    fin2, issues2 = finalize_output(
        finalize_assembled_itinerary(mapped2, query=turn2_query, messages=turn2_msgs),
        turn2_msgs,
        render_answer=True,
    )
    assert issues2 == [], issues2
    day0_titles = [it["title"] for it in fin2["days"][0]["items"] if it["kind"] == "attraction"]
    day1_titles = [it["title"] for it in fin2["days"][1]["items"] if it["kind"] == "attraction"]
    day2_titles = [it["title"] for it in fin2["days"][2]["items"] if it["kind"] == "attraction"]
    assert set(day0_titles) == {"拙政园", "平江路"}
    assert set(day1_titles) == {"西湖", "孤山"}
    assert "河坊街" not in " ".join([*day0_titles, *day1_titles, *day2_titles])
    # Suzhou POIs and routes from Turn 1 must be completely reused with zero duplicate Suzhou Amap calls!
    assert not any(
        args.get("city") == "苏州"
        for name, args in call_log2
        if name in {"data__amap_geocode", "data__amap_route"}
    )
    assert check_itinerary(fin2, query=turn2_query, messages=turn2_msgs, require_experience=True)["valid"] is True


def test_reply_to_train_card_with_at_mention_preserves_destination_and_selects_hongqiao():
    from agent.itinerary.assembler import select_roundtrip_rail_pair
    from agent.planning.intent import (
        parse_rail_station_preferences,
        strip_chat_mentions,
    )

    turn1 = "2026-11-21，上海出发去苏州玩1天，1名成人，预算800元，往返高铁二等座，想去拙政园、平江路。"
    reply = "@本地模型 返程改到上海虹桥，预算还是 ¥800"
    assert strip_chat_mentions(reply) == "返程改到上海虹桥，预算还是 ¥800"
    assert parse_rail_station_preferences(reply) == {"return_to": "上海虹桥"}

    history = [
        {"role": "system", "content": "rules"},
        {"role": "user", "name": "user_request", "content": turn1},
        {"role": "assistant", "content": "已为你生成苏州1日游方案。"},
    ]
    resolved = resolve_followup(reply, history)
    slots = parse_intent(resolved, today=date(2026, 11, 20))
    assert slots["origin"] == "上海"
    assert slots["destination"] == "苏州"
    assert slots["budget_cny"] == pytest.approx(800.0)
    assert "本地模型" not in requested_places(resolved)
    assert set(requested_places(resolved)) == {"拙政园", "平江路"}

    msgs = [
        {"role": "user", "name": "user_request", "content": resolved},
        *_tool_turn(
            "rail_out",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "苏州"},
            _rail_ok("2026-11-21", "G7004", "上海虹桥", "苏州", "08:00", "08:25", "00:25", 39.5),
        ),
        *_tool_turn(
            "rail_ret",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "苏州", "toStation": "上海"},
            {
                "ok": True,
                "tool": "rail__get-tickets",
                "data": [
                    {
                        "start_train_code": "G9504",
                        "from_station": "苏州南",
                        "to_station": "上海松江",
                        "start_date": "2026-11-21",
                        "arrive_date": "2026-11-21",
                        "start_time": "20:55",
                        "arrive_time": "21:10",
                        "lishi": "00:15",
                        "prices": [{"seat_name": "二等座", "price": 45.0, "num": "有"}],
                    },
                    {
                        "start_train_code": "G7061",
                        "from_station": "苏州",
                        "to_station": "上海虹桥",
                        "start_date": "2026-11-21",
                        "arrive_date": "2026-11-21",
                        "start_time": "19:30",
                        "arrive_time": "19:56",
                        "lishi": "00:26",
                        "prices": [{"seat_name": "二等座", "price": 39.5, "num": "有"}],
                    },
                ],
            },
        ),
    ]
    prefs = parse_rail_station_preferences(resolved)
    pair = select_roundtrip_rail_pair(
        resolved,
        msgs,
        outbound_date="2026-11-21",
        return_date="2026-11-21",
        origin="上海",
        destination="苏州",
        travelers=1,
        return_to_station=prefs.get("return_to"),
    )
    assert pair is not None
    _out, returning, _all = pair
    assert returning.train_code == "G7061"
    assert returning.to_station == "上海虹桥站"


def test_apply_reply_context_infers_rail_direction_without_losing_mentions():
    from agent.planning.intent import (
        apply_reply_context,
        parse_rail_station_preferences,
    )

    prev_it = {
        "request_summary": {"destination": "苏州"},
        "transport": [
            {"mode": "高铁", "summary": "G550次 上海虹桥->苏州北", "from_name": "上海虹桥站", "to_name": "苏州北站"},
            {"mode": "高铁", "summary": "G2193次 苏州北->上海虹桥", "from_name": "苏州北站", "to_name": "上海虹桥站"},
        ],
    }
    ret_reply = {
        "card_type": "rail",
        "persona": "12306",
        "item_label": "G2193",
        "summary": "12306 · G2193，苏州北 18:52 至 上海虹桥 19:15，二等座 ¥39.5/人",
    }
    inferred_ret = apply_reply_context("@本地模型 改到上海站，预算还是 ¥800", ret_reply, prev_it)
    assert parse_rail_station_preferences(inferred_ret) == {"return_to": "上海"}

    out_reply = {
        "card_type": "rail",
        "persona": "12306",
        "item_label": "G550",
        "summary": "12306 · G550，上海虹桥 07:22 至 苏州北 07:45，二等座 ¥39.5/人",
    }
    inferred_out = apply_reply_context("改从上海南站出发", out_reply, prev_it)
    assert parse_rail_station_preferences(inferred_out) == {"outbound_from": "上海南"}
    assert parse_rail_station_preferences("交通站点偏好：去程到达苏州北站；返程到达上海站。") == {
        "outbound_to": "苏州北",
        "return_to": "上海",
    }


def test_rule_plan_accepts_continuity_haishi_and_preserves_choice_fallback():
    from agent.planning.generation import rule_plan

    follow_query = (
        "出发地：上海\n\n目的地：苏州。\n行期：2026-11-25至2026-11-25。\n"
        "1天。\n1人。\n预算：¥800。\n本次补充：@本地模型 返程改到上海站，预算还是 ¥800"
    )
    follow_slots = parse_intent(follow_query, today=date(2026, 11, 20))
    plan = rule_plan(follow_query, follow_slots, {"geo", "search", "rail", "weather"})
    assert plan is not None

    choice_query = "2026-11-25，从上海出发去杭州还是苏州玩1天"
    choice_slots = parse_intent(choice_query, today=date(2026, 11, 20))
    assert rule_plan(choice_query, choice_slots, {"geo", "search", "rail", "weather"}) is None


@pytest.mark.asyncio
async def test_targeted_12306_station_query_and_incremental_evidence_reuse(tmp_path):
    from datetime import datetime, timedelta
    from types import SimpleNamespace

    from agent.planning.models import PlanStep, StepStatus, TaskPlan
    from agent.planning.research import (
        _filter_station_pref_rail,
        collect_required_facts,
    )
    from agent.runtime.finalization import active_reusable_evidence

    today_local = datetime.now().astimezone().date()
    travel_day = (today_local + timedelta(days=3)).isoformat()
    base_query = f"出发地：上海\n\n{travel_day}，从上海出发去苏州游玩1天，1名成人，预算 ¥800，往返高铁，想去拙政园、平江路。"
    follow = resolve_followup("@本地模型 返程改到上海站，预算还是 ¥800", [
        {"role": "user", "name": "user_request", "content": base_query},
        {"role": "assistant", "content": "已提交第1版"},
    ])
    slots = parse_intent(follow, today=today_local)
    slots["current_date"] = today_local.isoformat()
    plan = TaskPlan(
        goal=follow,
        constraints=slots,
        steps=[
            PlanStep(id="s1", goal="geo", capability="geo"),
            PlanStep(id="s2", goal="weather", capability="weather"),
            PlanStep(id="s3", goal="rail", capability="rail"),
            PlanStep(id="s4", goal="search", capability="search"),
        ],
    )

    out_ok = _rail_ok(travel_day, "G550", "上海虹桥", "苏州北", "07:22", "07:45", "00:23", 39.5)
    ret_hongqiao_only = _rail_ok(travel_day, "G2193", "苏州北", "上海虹桥", "18:52", "19:15", "00:23", 39.5)
    ret_mixed = {
        "ok": True,
        "tool": "rail__get-tickets",
        "data": [
            *ret_hongqiao_only["data"],
            {
                "start_train_code": "G7025",
                "from_station": "苏州",
                "to_station": "上海",
                "start_date": travel_day,
                "arrive_date": travel_day,
                "start_time": "19:08",
                "arrive_time": "19:37",
                "lishi": "00:29",
                "prices": [{"seat_name": "二等座", "price": 39.5, "num": "有"}],
            },
        ],
    }

    # Filter keeps ONLY rows matching 到达站=上海站, dropping suburban noise under max_result_chars.
    filtered = _filter_station_pref_rail(None, "上海")(ret_mixed)
    assert [r["start_train_code"] for r in filtered["data"]] == ["G7025"]

    reusable = {
        "destination": "苏州",
        "origin": "上海",
        "days": 1,
        "start_date": travel_day,
        "end_date": travel_day,
        "places": ["拙政园", "平江路"],
        "rail_pairs": [
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "prev_out",
                        "type": "function",
                        "function": {
                            "name": "rail__get-tickets",
                            "arguments": json.dumps({
                                "date": travel_day, "fromStation": "上海", "toStation": "苏州",
                                "limitedNum": 12, "format": "json", "trainFilterFlags": "GD",
                                "sortFlag": "duration", "earliestStartTime": 6, "latestStartTime": 12,
                            }),
                        },
                    }],
                },
                {"role": "tool", "tool_call_id": "prev_out", "content": json.dumps(out_ok)},
            ),
            (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "prev_ret",
                        "type": "function",
                        "function": {
                            "name": "rail__get-tickets",
                            "arguments": json.dumps({
                                "date": travel_day, "fromStation": "苏州", "toStation": "上海",
                                "limitedNum": 12, "format": "json", "trainFilterFlags": "GD",
                                "sortFlag": "duration", "earliestStartTime": 18, "latestStartTime": 24,
                            }),
                        },
                    }],
                },
                {"role": "tool", "tool_call_id": "prev_ret", "content": json.dumps(ret_hongqiao_only)},
            ),
        ],
        "weather_pairs": [
            (
                {"role": "assistant", "content": "", "tool_calls": [{"id": "prev_w", "type": "function", "function": {"name": "open_meteo__weather_forecast", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "prev_w", "content": json.dumps({"ok": True, "tool": "open_meteo__weather_forecast", "data": {"daily": {"time": [travel_day], "temperature_2m_max": [18], "temperature_2m_min": [9], "weather_code": [1], "precipitation_sum": [0]}}})},
            ),
        ],
        "discovery_pairs": [
            (
                {"role": "assistant", "content": "", "tool_calls": [{"id": "prev_dd", "type": "function", "function": {"name": "data__diandian_ask", "arguments": "{\"question\":\"苏州\"}"}}]},
                {"role": "tool", "tool_call_id": "prev_dd", "content": json.dumps({"ok": True, "tool": "data__diandian_ask", "data": {"answer": "拙政园与平江路串联合理"}})},
            ),
        ],
    }

    class FakeExec:
        guard = trace = None
        registry = SimpleNamespace(get=lambda _n: None)

        def __init__(self):
            self.calls = []
            self.messages = []

        async def __call__(self, name, args):
            self.calls.append((name, dict(args)))
            if name == "data__amap_geocode":
                return {"ok": True, "tool": name, "data": [{"name": "苏州市", "formatted_address": "江苏省苏州市", "location": "120.619585,31.299379"}]}
            if name == "rail__get-tickets":
                return ret_mixed
            return {"ok": False}

    ex = FakeExec()
    token = active_reusable_evidence.set(reusable)
    try:
        await collect_required_facts(follow, plan, ex)
    finally:
        active_reusable_evidence.reset(token)

    called_names = [name for name, _ in ex.calls]
    # Outbound rail, weather, and discovery were all reused with zero re-execution!
    assert called_names == ["data__amap_geocode", "rail__get-tickets"]
    rail_arg = ex.calls[1][1]
    assert rail_arg["toStation"] == "上海"
    assert rail_arg["sortFlag"] == "startTime"
    assert rail_arg["limitedNum"] >= 40
    assert next(s for s in plan.steps if s.capability == "search").status == StepStatus.done
    assert next(s for s in plan.steps if s.capability == "weather").status == StepStatus.done

    # Fresh note request disables discovery reuse even when negated phrases aren't used.
    fresh_follow = resolve_followup("@本地模型 帮我查一下小红书平江路评弹茶馆推荐", [
        {"role": "user", "name": "user_request", "content": base_query},
    ])
    from agent.planning.research import _can_reuse_session_discovery

    assert _can_reuse_session_discovery(reusable, query=fresh_follow, destination="苏州", days=1, multi_city=False) is False
    neg_follow = resolve_followup("@本地模型 不用查评弹了，把预算控制在 ¥600", [
        {"role": "user", "name": "user_request", "content": base_query},
    ])
    assert _can_reuse_session_discovery(reusable, query=neg_follow, destination="苏州", days=1, multi_city=False) is True


def test_reply_context_relative_time_and_partial_patch():
    from datetime import UTC, datetime, timedelta

    from agent.itinerary.partial_patch import (
        reconcile_ground_budget_after_map,
        try_partial_itinerary_patch,
    )
    from agent.itinerary.pipeline import finalize_output
    from agent.planning.intent import apply_reply_context, parse_rail_time_targets
    from agent.planning.research import _filter_station_pref_rail

    travel_day = (datetime.now(UTC).date() + timedelta(days=2)).isoformat()
    prev_itinerary = {
        "answer": "旧方案",
        "request_summary": {
            "origin": "上海",
            "destination": "苏州",
            "start_date": travel_day,
            "end_date": travel_day,
            "travelers": 1,
            "budget_cny": 800.0,
            "preferences": [],
        },
        "transport": [
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "上海虹桥站",
                "to_name": "苏州北站",
                "day_index": 0,
                "departure_window": "07:22-07:45",
                "duration_min": 23,
                "fare_cny": 40.0,
                "summary": f"G550次，{travel_day}，07:22-07:45，二等座 ¥40（查询时余票：有）",
                "route_steps": [{"time_window": "07:22-07:45", "mode": "rail", "from_name": "上海虹桥站", "to_name": "苏州北站", "route_name": "G550", "duration_min": 23, "fare_cny": 40.0, "instruction": "乘坐G550次二等座从上海虹桥站前往苏州北站。", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"}}],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"},
            },
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "苏州北站",
                "to_name": "上海虹桥站",
                "day_index": 0,
                "departure_window": "18:52-19:15",
                "duration_min": 23,
                "fare_cny": 40.0,
                "summary": f"G2193次，{travel_day}，18:52-19:15，二等座 ¥40（查询时余票：有）",
                "route_steps": [{"time_window": "18:52-19:15", "mode": "rail", "from_name": "苏州北站", "to_name": "上海虹桥站", "route_name": "G2193", "duration_min": 23, "fare_cny": 40.0, "instruction": "乘坐G2193次二等座从苏州北站返回上海虹桥站。", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret_old"}}],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret_old"},
            },
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "苏州北站",
                "to_name": "拙政园",
                "day_index": 0,
                "departure_window": "第1天，抵达后",
                "duration_min": 55,
                "distance_km": 16.8,
                "fare_cny": 4.0,
                "summary": "地铁2号线转6号线",
                "route_steps": [{"mode": "transit", "from_name": "苏州北站", "to_name": "拙政园", "route_name": "轨道交通2号线", "instruction": "乘坐轨道交通2号线转6号线前往拙政园。", "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_arr"}}],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_arr"},
            },
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "平江路",
                "to_name": "苏州北站",
                "day_index": 0,
                "departure_window": "第1天，游览平江路后",
                "duration_min": 56,
                "distance_km": 17.9,
                "fare_cny": 5.0,
                "summary": "地铁6号线转2号线",
                "route_steps": [{"mode": "transit", "from_name": "平江路", "to_name": "苏州北站", "route_name": "轨道交通6号线", "instruction": "乘坐轨道交通6号线转2号线前往苏州北站。", "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_ret_old"}}],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_ret_old"},
            },
        ],
        "days": [
            {
                "date": travel_day,
                "weather": {"text": "晴", "temp_min": 10.0, "temp_max": 18.0, "alerts": [], "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather_1"}},
                "items": [
                    {"title": "拙政园", "kind": "attraction", "time_slot": "09:00-11:30", "duration_min": 150, "tips": "提前线上预约门票并早间入园。", "source": {"kind": "inference"}},
                    {"title": "午餐（就近自选）", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60, "tips": "品尝苏帮菜，按口味自选。", "source": {"kind": "inference"}},
                    {"title": "平江路", "kind": "attraction", "time_slot": "13:30-16:30", "duration_min": 180, "tips": "沿水巷步行游览历史街区。", "source": {"kind": "inference"}},
                ],
            }
        ],
        "budget_estimate": {
            "total_cny": 359.0,
            "breakdown": [
                {"item": "往返高铁二等座", "amount_cny": 80.0, "unit_price_cny": 80.0, "quantity": 1.0, "unit": "人", "basis": "旧报价", "applies_to": "往返交通"},
                {"item": "市内公共交通", "amount_cny": 9.0, "unit_price_cny": 9.0, "quantity": 1.0, "unit": "人", "basis": "按高德已核验市内公共交通单程票价汇总（实际以现场为准）", "applies_to": "市内交通"},
                {"item": "餐饮估算", "amount_cny": 150.0, "unit_price_cny": 150.0, "quantity": 1.0, "unit": "人", "basis": "餐饮估算", "applies_to": "餐饮"},
                {"item": "景点门票估算", "amount_cny": 120.0, "unit_price_cny": 120.0, "quantity": 1.0, "unit": "人", "basis": "门票估算", "applies_to": "门票"},
            ],
        },
        "map_places": [
            {"id": "p_zzy", "name": "拙政园", "geo": {"lng": 120.629, "lat": 31.324}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_1"}},
            {"id": "p_pjl", "name": "平江路", "geo": {"lng": 120.634, "lat": 31.313}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_2"}},
            {"id": "p_szb", "name": "苏州北站", "geo": {"lng": 120.644, "lat": 31.421}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_3"}},
        ],
        "unconfirmed": [],
    }

    reply_ref = {
        "persona": "12306",
        "card_type": "rail",
        "summary": "12306 · G2193 苏州北→上海虹桥 18:52-19:15",
        "item_label": "G2193",
    }
    directed = apply_reply_context("@本地模型 换一班早半小时的，改到上海站", reply_ref, prev_itinerary)
    assert "返程" in directed
    assert "18:22左右出发（早于原18:52）" in directed
    targets = parse_rail_time_targets(directed)
    assert targets["return"]["target_min"] == 18 * 60 + 22
    assert targets["return"]["earlier_than"] == 18 * 60 + 52

    ret_rows = [
        {"start_train_code": "G7010", "from_station": "苏州", "to_station": "上海", "start_date": travel_day, "arrive_date": travel_day, "start_time": "17:40", "arrive_time": "18:10", "lishi": "00:30", "prices": [{"seat_name": "二等座", "price": 41.0, "num": "有"}]},
        {"start_train_code": "G7018", "from_station": "苏州", "to_station": "上海", "start_date": travel_day, "arrive_date": travel_day, "start_time": "18:20", "arrive_time": "18:51", "lishi": "00:31", "prices": [{"seat_name": "二等座", "price": 41.0, "num": "有"}]},
        {"start_train_code": "G7028", "from_station": "苏州", "to_station": "上海", "start_date": travel_day, "arrive_date": travel_day, "start_time": "19:30", "arrive_time": "20:01", "lishi": "00:31", "prices": [{"seat_name": "二等座", "price": 41.0, "num": "有"}]},
    ]
    filtered = _filter_station_pref_rail(None, "上海", time_target=targets["return"])({"ok": True, "data": ret_rows})
    # G7018 (18:20) is closest to 18:22 and strictly earlier than 18:52; G7028 comes last.
    assert [r["start_train_code"] for r in filtered["data"]] == ["G7018", "G7010", "G7028"]

    base_query = f"{travel_day}，上海出发去苏州玩1天，1名成人，预算800元，往返高铁二等座，想去拙政园、平江路。"
    resolved = resolve_followup(directed, [{"role": "user", "name": "user_request", "content": base_query}])
    messages = [
        {"role": "user", "name": "user_request", "content": resolved},
        *_tool_turn("rail_out", "rail__get-tickets", {"date": travel_day, "fromStation": "上海", "toStation": "苏州"}, _rail_rows(travel_day, [("G550", "上海虹桥", "苏州北", "07:22", "07:45", "00:23", 40.0, "有")])),
        *_tool_turn("rail_ret", "rail__get-tickets", {"date": travel_day, "fromStation": "苏州", "toStation": "上海"}, {"ok": True, "tool": "rail__get-tickets", "data": ret_rows}),
        *_city_weather_turns([("苏州", 31.299, 120.619, [travel_day])]),
    ]
    patched = try_partial_itinerary_patch(resolved, prev_itinerary, messages)
    assert patched is not None
    rail_legs = [leg for leg in patched["transport"] if leg.get("mode") == "rail"]
    assert any("G7018" in leg["summary"] and leg["to_name"] == "上海站" for leg in rail_legs)
    # Old return-station local transfer was dropped while inbound transfer & outbound rail stay untouched.
    assert not any(
        leg.get("mode") != "rail" and leg.get("to_name") == "苏州北站"
        for leg in patched["transport"]
    )
    assert any(leg.get("from_name") == "苏州北站" and leg.get("to_name") == "拙政园" for leg in patched["transport"])
    # Simulate newly resolved return transit fare = ¥2 and verify ground budget sync -> total = 357.
    patched["transport"].append({
        "status": "verified",
        "mode": "transit",
        "from_name": "平江路",
        "to_name": "苏州站",
        "day_index": 0,
        "duration_min": 40,
        "fare_cny": 2.0,
        "route_steps": [{"mode": "transit", "from_name": "平江路", "to_name": "苏州站", "instruction": "乘坐地铁前往苏州站。", "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_new"}}],
        "alternatives": [],
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_new"},
    })
    reconcile_ground_budget_after_map(patched)
    assert patched["budget_estimate"]["total_cny"] == pytest.approx(357.0)
    finalized, _issues = finalize_output(patched, messages, render_answer=True)
    assert finalized["request_summary"]["destination"] == "苏州"


@pytest.mark.asyncio
async def test_partial_followup_skips_search_even_without_cached_discovery_and_defers_turn1(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.config.settings.diandian_enabled", True)
    from datetime import datetime, timedelta
    from types import SimpleNamespace

    from agent.integrations.evidence import EvidenceExecutor
    from agent.integrations.registry import UnifiedRegistry
    from agent.planning.models import PlanStep, StepStatus, TaskPlan
    from agent.planning.research import (
        _should_skip_search_for_partial_followup,
        collect_required_facts,
    )
    from agent.runtime.finalization import (
        active_deferred_discovery,
        active_previous_itinerary,
        active_reply_to,
        active_reusable_evidence,
    )
    from agent.runtime.guard import RunGuard

    today_local = datetime.now().astimezone().date()
    travel_day = (today_local + timedelta(days=3)).isoformat()
    base_query = f"{travel_day}，上海出发去苏州玩1天，1名成人，预算800元，往返高铁二等座，想去拙政园、平江路。"
    prev_itinerary = {
        "destination": "苏州",
        "request_summary": {"origin": "上海", "destination": "苏州", "start_date": travel_day, "end_date": travel_day},
        "days": [
            {
                "date": travel_day,
                "items": [{"title": "拙政园", "time_slot": "09:00-11:00"}, {"title": "平江路", "time_slot": "13:00-15:00"}],
            }
        ],
    }
    reusable_without_discovery = {
        "destination": "苏州",
        "origin": "上海",
        "days": 1,
        "start_date": travel_day,
        "end_date": travel_day,
        "places": ["拙政园", "平江路"],
        "discovery_pairs": [],
        "rail_pairs": [],
        "weather_pairs": [],
    }
    reply_ref = {"call_id": "rail_1", "persona": "12306", "card_type": "rail", "summary": "12306 · G550"}

    # Even when reusable discovery_pairs is empty (Turn 1 failed/timed out or ran in background),
    # localized rail/station/budget edits must skip _collect_search_step instead of blocking 25-50s.
    ret_follow = resolve_followup("@本地模型 返程改到上海站，预算还是 ¥800", [{"role": "user", "name": "user_request", "content": base_query}])
    budget_follow = resolve_followup("@本地模型 不用查评弹了，保持原路线，把预算控制在 ¥600 以内", [{"role": "user", "name": "user_request", "content": base_query}])
    assert _should_skip_search_for_partial_followup(
        reusable_without_discovery, prev_itinerary, reply_ref, query=ret_follow, destination="苏州", days=1, multi_city=False
    ) is True
    assert _should_skip_search_for_partial_followup(
        reusable_without_discovery, prev_itinerary, None, query=budget_follow, destination="苏州", days=1, multi_city=False
    ) is True

    # Concrete P4 sight edits skip slow discovery, while vague discovery or explicit RedNote requests still run it.
    sight_follow = resolve_followup("@本地模型 多加一个留园", [{"role": "user", "name": "user_request", "content": base_query}])
    vague_follow = resolve_followup("@本地模型 帮我推荐几个苏州小众园林", [{"role": "user", "name": "user_request", "content": base_query}])
    note_follow = resolve_followup("@本地模型 帮我查小红书平江路评弹茶馆推荐", [{"role": "user", "name": "user_request", "content": base_query}])
    assert _should_skip_search_for_partial_followup(
        reusable_without_discovery, prev_itinerary, None, query=sight_follow, destination="苏州", days=1, multi_city=False
    ) is True
    assert _should_skip_search_for_partial_followup(
        reusable_without_discovery, prev_itinerary, None, query=vague_follow, destination="苏州", days=1, multi_city=False
    ) is False
    assert _should_skip_search_for_partial_followup(
        reusable_without_discovery, prev_itinerary, None, query=note_follow, destination="苏州", days=1, multi_city=False
    ) is False

    class SkipExec:
        guard = trace = None
        registry = SimpleNamespace(get=lambda _n: None)

        def __init__(self):
            self.calls = []
            self.messages = []

        async def __call__(self, name, args):
            self.calls.append((name, dict(args)))
            if name == "data__amap_geocode":
                return {"ok": True, "tool": name, "data": [{"name": "苏州市", "formatted_address": "江苏省苏州市", "location": "120.619585,31.299379"}]}
            return {"ok": False}

    slots = parse_intent(budget_follow, today=today_local)
    slots["current_date"] = today_local.isoformat()
    plan = TaskPlan(
        goal=budget_follow,
        constraints=slots,
        steps=[PlanStep(id="s1", goal="geo", capability="geo"), PlanStep(id="s2", goal="search", capability="search")],
    )
    ex = SkipExec()
    t1 = active_reusable_evidence.set(reusable_without_discovery)
    t2 = active_previous_itinerary.set(prev_itinerary)
    try:
        await collect_required_facts(budget_follow, plan, ex)
    finally:
        active_previous_itinerary.reset(t2)
        active_reusable_evidence.reset(t1)
    assert [name for name, _ in ex.calls] == ["data__amap_geocode"]
    assert next(s for s in plan.steps if s.capability == "search").status == StepStatus.done
    assert "data__diandian_ask" in plan.constraints.get("researched_tools", [])
    assert "rednote__search_notes" in plan.constraints.get("researched_tools", [])

    # Option B: initial Turn 1 with active_deferred_discovery defers slow discovery without blocking.
    from dataclasses import replace as dc_replace

    from tests.integrations.test_diandian import FixtureDiandian
    from tests.runtime.test_loop import StubProvider
    from tests.runtime.test_loop import spec as make_spec

    dd_calls = []

    class RecordingDiandian(FixtureDiandian):
        async def call(self, spec, args):
            dd_calls.append(args)
            return await super().call(spec, args)

    rn_calls = []
    notes_provider = StubProvider(
        [make_spec("rednote__search_notes", "search", required=["keywords"])],
        lambda _s, a: rn_calls.append(a) or [],
    )
    amap_provider = StubProvider(
        [dc_replace(make_spec("data__amap_geocode", "geo", required=["address"]), kind="native", namespace="data")],
        lambda _s, _a: [{"name": "苏州市", "formatted_address": "江苏省苏州市", "location": "120.619585,31.299379"}],
    )
    reg = UnifiedRegistry([RecordingDiandian(), notes_provider, amap_provider])
    t1_slots = parse_intent(base_query, today=today_local)
    t1_slots["current_date"] = today_local.isoformat()
    t1_plan = TaskPlan(
        goal=base_query,
        constraints=t1_slots,
        steps=[PlanStep(id="s1", goal="geo", capability="geo"), PlanStep(id="s2", goal="search", capability="search")],
    )
    deferred_slot: dict = {}
    t_def = active_deferred_discovery.set(deferred_slot)
    t_rep = active_reply_to.set(None)
    try:
        ev_exec = EvidenceExecutor(reg, [], guard=RunGuard(), limit=9)
        await collect_required_facts(base_query, t1_plan, ev_exec)
    finally:
        active_reply_to.reset(t_rep)
        active_deferred_discovery.reset(t_def)
    assert dd_calls == []
    assert rn_calls == []
    assert deferred_slot["spec"]["destination"] == "苏州"
    assert deferred_slot["spec"]["has_diandian"] is True
    assert deferred_slot["spec"]["has_rednote"] is True
    assert next(s for s in t1_plan.steps if s.capability == "search").status == StepStatus.done


def test_p4_sight_dining_guide_partial_patch_and_multiday_isolation():
    from datetime import datetime, timedelta

    from agent.itinerary.partial_patch import try_partial_itinerary_patch
    from agent.runtime.finalization import active_reply_to
    from agent.runtime.tool_cards import build_itinerary_diff

    day1 = (datetime.now().astimezone().date() + timedelta(days=3)).isoformat()
    day2 = (datetime.now().astimezone().date() + timedelta(days=4)).isoformat()

    def _base_itinerary(*, days_count: int = 1) -> dict:
        days = [
            {
                "date": day1,
                "weather": {
                    "text": "晴",
                    "temp_min": 10.0,
                    "temp_max": 18.0,
                    "alerts": [],
                    "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather_1"},
                },
                "items": [
                    {
                        "title": "拙政园",
                        "kind": "attraction",
                        "time_slot": "09:00-11:30",
                        "duration_min": 150,
                        "geo": {"lng": 120.629, "lat": 31.324},
                        "place_ids": ["p_zzy"],
                        "tips": "游览拙政园江南园林。",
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
                        "title": "平江路",
                        "kind": "attraction",
                        "time_slot": "13:30-16:30",
                        "duration_min": 180,
                        "geo": {"lng": 120.634, "lat": 31.313},
                        "place_ids": ["p_pjl"],
                        "tips": "漫步平江路水巷。",
                        "source": {"kind": "inference"},
                    },
                ],
            }
        ]
        if days_count == 2:
            days.append(
                {
                    "date": day2,
                    "weather": {
                        "text": "多云",
                        "temp_min": 11.0,
                        "temp_max": 19.0,
                        "alerts": [],
                        "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather_1"},
                    },
                    "items": [
                        {"title": "寒山寺", "kind": "attraction", "time_slot": "09:00-11:30", "duration_min": 150, "tips": "游览寒山寺。", "source": {"kind": "inference"}},
                        {"title": "午餐（就近自选）", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60, "tips": "就近用餐。", "source": {"kind": "inference"}},
                        {"title": "七里山塘", "kind": "attraction", "time_slot": "13:30-16:30", "duration_min": 180, "tips": "漫步山塘街。", "source": {"kind": "inference"}},
                    ],
                }
            )
        ret_day = day2 if days_count == 2 else day1
        return {
            "answer": "旧方案",
            "request_summary": {
                "origin": "上海",
                "destination": "苏州",
                "start_date": day1,
                "end_date": ret_day,
                "travelers": 1,
                "budget_cny": 1600.0 if days_count == 2 else 800.0,
                "preferences": [],
            },
            "transport": [
                {
                    "status": "verified",
                    "mode": "rail",
                    "from_name": "上海虹桥站",
                    "to_name": "苏州北站",
                    "day_index": 0,
                    "departure_window": "07:22-07:45",
                    "duration_min": 23,
                    "fare_cny": 40.0,
                    "summary": f"G550次，{day1}，07:22-07:45，二等座 ¥40（查询时余票：有）",
                    "route_steps": [{"mode": "rail", "from_name": "上海虹桥站", "to_name": "苏州北站", "route_name": "G550", "duration_min": 23, "fare_cny": 40.0, "instruction": "乘坐G550次前往苏州北站。", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"}}],
                    "alternatives": [],
                    "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"},
                },
                {
                    "status": "verified",
                    "mode": "rail",
                    "from_name": "苏州北站",
                    "to_name": "上海虹桥站",
                    "day_index": days_count - 1,
                    "departure_window": "18:52-19:15",
                    "duration_min": 23,
                    "fare_cny": 40.0,
                    "summary": f"G2193次，{ret_day}，18:52-19:15，二等座 ¥40（查询时余票：有）",
                    "route_steps": [{"mode": "rail", "from_name": "苏州北站", "to_name": "上海虹桥站", "route_name": "G2193", "duration_min": 23, "fare_cny": 40.0, "instruction": "乘坐G2193次返回上海虹桥站。", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret"}}],
                    "alternatives": [],
                    "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret"},
                },
                {
                    "status": "verified",
                    "mode": "transit",
                    "from_name": "苏州北站",
                    "to_name": "拙政园",
                    "day_index": 0,
                    "duration_min": 55,
                    "fare_cny": 4.0,
                    "route_steps": [{"mode": "transit", "from_name": "苏州北站", "to_name": "拙政园", "route_name": "地铁2号线", "instruction": "乘坐地铁2号线前往拙政园。", "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_zzy"}}],
                    "alternatives": [],
                    "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_zzy"},
                },
            ],
            "days": days,
            "budget_estimate": {
                "total_cny": 359.0,
                "breakdown": [{"item": "往返高铁二等座", "amount_cny": 80.0, "unit_price_cny": 80.0, "quantity": 1.0, "unit": "人", "basis": "12306", "applies_to": "往返交通"}],
            },
            "map_places": [
                {"id": "p_zzy", "name": "拙政园", "geo": {"lng": 120.629, "lat": 31.324}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_1"}},
                {"id": "p_pjl", "name": "平江路", "geo": {"lng": 120.634, "lat": 31.313}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_2"}},
            ],
            "unconfirmed": [],
        }

    base_1d = f"{day1}，上海出发去苏州玩1天，1名成人，预算800元，往返高铁二等座，想去拙政园、平江路。"
    prev_1d = _base_itinerary(days_count=1)
    msgs_1d = [
        {"role": "user", "name": "user_request", "content": base_1d},
        *_tool_turn("rail_out", "rail__get-tickets", {"date": day1, "fromStation": "上海", "toStation": "苏州"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G550", "from_station": "上海虹桥", "to_station": "苏州北", "start_date": day1, "arrive_date": day1, "start_time": "07:22", "arrive_time": "07:45", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_tool_turn("rail_ret", "rail__get-tickets", {"date": day1, "fromStation": "苏州", "toStation": "上海"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G2193", "from_station": "苏州北", "to_station": "上海虹桥", "start_date": day1, "arrive_date": day1, "start_time": "18:52", "arrive_time": "19:15", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_city_weather_turns([("苏州", 31.299, 120.619, [day1])]),
    ]

    # 1. Replace 拙政园 -> 留园
    q_rep = resolve_followup("@本地模型 把拙政园换成留园", [{"role": "user", "name": "user_request", "content": base_1d}])
    patched_rep = try_partial_itinerary_patch(q_rep, prev_1d, msgs_1d)
    assert patched_rep is not None
    first_item = patched_rep["days"][0]["items"][0]
    assert first_item["title"] == "留园"
    assert "geo" not in first_item and "place_ids" not in first_item
    assert not any(leg.get("to_name") == "拙政园" for leg in patched_rep["transport"])
    assert not any(p.get("name") == "拙政园" for p in patched_rep["map_places"])
    diff_rep = build_itinerary_diff(prev_1d, patched_rep)
    assert diff_rep is not None and "days" in diff_rep["changed_sections"]

    # 2. Remove 平江路 succeeds, and removing the last remaining sight is refused.
    q_rm = resolve_followup("@本地模型 去掉平江路", [{"role": "user", "name": "user_request", "content": base_1d}])
    patched_rm = try_partial_itinerary_patch(q_rm, prev_1d, msgs_1d)
    assert patched_rm is not None
    assert [it["title"] for it in patched_rm["days"][0]["items"]] == ["拙政园", "午餐（就近自选）"]
    q_rm_last = resolve_followup("@本地模型 去掉拙政园", [{"role": "user", "name": "user_request", "content": base_1d}])
    assert try_partial_itinerary_patch(q_rm_last, patched_rm, msgs_1d) is None

    # 3. Guide card adopt into meal slot
    tok = active_reply_to.set({"call_id": "rn_1", "persona": "小红书", "card_type": "rednote", "item_label": "平江路评弹茶馆", "summary": "小红书 · 平江路评弹茶馆"})
    try:
        q_adopt = resolve_followup("@本地模型 采用这条攻略笔记「平江路评弹茶馆」加入行程", [{"role": "user", "name": "user_request", "content": base_1d}])
        patched_adopt = try_partial_itinerary_patch(q_adopt, prev_1d, msgs_1d)
    finally:
        active_reply_to.reset(tok)
    assert patched_adopt is not None
    adopted_row = next((it for it in patched_adopt["days"][0]["items"] if it["title"] == "平江路评弹茶馆"), None)
    assert adopted_row is not None and adopted_row["kind"] == "meal"

    # 4. 2-day Day-2 isolated add preserves Day 0 completely and passes finalize_output.
    base_2d = f"{day1}至{day2}，上海出发去苏州玩2天，1名成人，预算1600元，往返高铁二等座。"
    prev_2d = _base_itinerary(days_count=2)
    q_d2 = resolve_followup("@本地模型 第2天加上松鹤楼", [{"role": "user", "name": "user_request", "content": base_2d}])
    msgs_2d = [
        {"role": "user", "name": "user_request", "content": q_d2},
        *_tool_turn("rail_out", "rail__get-tickets", {"date": day1, "fromStation": "上海", "toStation": "苏州"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G550", "from_station": "上海虹桥", "to_station": "苏州北", "start_date": day1, "arrive_date": day1, "start_time": "07:22", "arrive_time": "07:45", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_tool_turn("rail_ret", "rail__get-tickets", {"date": day2, "fromStation": "苏州", "toStation": "上海"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G2193", "from_station": "苏州北", "to_station": "上海虹桥", "start_date": day2, "arrive_date": day2, "start_time": "18:52", "arrive_time": "19:15", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_tool_turn("map_zzy", "data__amap_route", {"origin": "120.644,31.421", "destination": "120.629,31.324", "mode": "transit", "city": "苏州"}, {"ok": True, "tool": "data__amap_route", "data": {"mode": "transit", "origin_name": "苏州北站", "destination_name": "拙政园", "routes": [{"duration_s": 3300, "distance_m": 16800, "fare_cny": 4.0, "segments": [{"bus": {"buslines": [{"name": "地铁2号线", "duration_s": 3300, "distance_m": 16800}]}}], "steps": [{"mode": "transit", "line_name": "地铁2号线", "duration_s": 3300, "distance_m": 16800, "fare_cny": 4.0}]}]}}),
        *_tool_turn("geo_1", "data__amap_geocode", {"address": "拙政园", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "拙政园", "formatted_address": "苏州市拙政园", "location": "120.629,31.324"}]}),
        *_tool_turn("geo_2", "data__amap_geocode", {"address": "平江路", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "平江路", "formatted_address": "苏州市平江路", "location": "120.634,31.313"}]}),
        *_city_weather_turns([("苏州", 31.299, 120.619, [day1, day2])]),
    ]
    patched_2d = try_partial_itinerary_patch(q_d2, prev_2d, msgs_2d)
    assert patched_2d is not None
    assert patched_2d["days"][0] == prev_2d["days"][0]
    assert [it["title"] for it in patched_2d["days"][1]["items"]] == ["寒山寺", "松鹤楼", "七里山塘"]
    _finalized_2d, issues_2d = finalize_output(patched_2d, msgs_2d, render_answer=True)
    assert not any("request_mismatch" in item for item in issues_2d)


def test_p12_micro_patch_time_shift_day_swap_budget_cap_and_lodging_area():
    from datetime import datetime, timedelta

    from agent.itinerary.partial_patch import (
        parse_itinerary_micro_patch_ops,
        try_partial_itinerary_patch,
    )
    from agent.planning.research import _should_skip_search_for_partial_followup
    from agent.runtime.tool_cards import build_itinerary_diff

    day1 = (datetime.now().astimezone().date() + timedelta(days=3)).isoformat()
    day2 = (datetime.now().astimezone().date() + timedelta(days=4)).isoformat()

    def _sample_trip(days_count: int) -> dict:
        days = [
            {
                "date": day1,
                "weather": {
                    "text": "晴",
                    "temp_min": 10.0,
                    "temp_max": 18.0,
                    "alerts": [],
                    "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather_1"},
                },
                "items": [
                    {
                        "title": "拙政园",
                        "kind": "attraction",
                        "time_slot": "09:00-11:30",
                        "duration_min": 150,
                        "geo": {"lng": 120.629, "lat": 31.324},
                        "place_ids": ["p_zzy"],
                        "tips": "游览拙政园江南园林。",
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
                        "title": "平江路",
                        "kind": "attraction",
                        "time_slot": "13:30-16:30",
                        "duration_min": 180,
                        "geo": {"lng": 120.634, "lat": 31.313},
                        "place_ids": ["p_pjl"],
                        "tips": "漫步平江路水巷。",
                        "source": {"kind": "inference"},
                    },
                ],
            }
        ]
        breakdown = [
            {
                "item": "往返高铁二等座",
                "amount_cny": 80.0,
                "unit_price_cny": 80.0,
                "quantity": 1.0,
                "unit": "人",
                "basis": "12306",
                "applies_to": "往返交通",
            },
            {
                "item": "门票与餐饮估算",
                "amount_cny": 260.0,
                "unit_price_cny": 260.0,
                "quantity": 1.0,
                "unit": "人",
                "basis": "参考估算",
                "applies_to": "游玩与餐饮",
            },
        ]
        map_places = [
            {"id": "p_zzy", "name": "拙政园", "geo": {"lng": 120.629, "lat": 31.324}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_1"}},
            {"id": "p_pjl", "name": "平江路", "geo": {"lng": 120.634, "lat": 31.313}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_2"}},
            {"id": "st_szb", "name": "苏州北站", "geo": {"lng": 120.644, "lat": 31.421}, "day_indexes": [0, days_count - 1], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_3"}},
        ]
        transport = [
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "上海虹桥站",
                "to_name": "苏州北站",
                "day_index": 0,
                "departure_window": "07:22-07:45",
                "duration_min": 23,
                "fare_cny": 40.0,
                "summary": f"G550次，{day1}，07:22-07:45，二等座 ¥40（查询时余票：有）",
                "route_steps": [{"mode": "rail", "from_name": "上海虹桥站", "to_name": "苏州北站", "route_name": "G550", "duration_min": 23, "fare_cny": 40.0, "instruction": "乘坐G550次前往苏州北站。", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"}}],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"},
            },
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "苏州北站",
                "to_name": "上海虹桥站",
                "day_index": days_count - 1,
                "departure_window": "18:52-19:15",
                "duration_min": 23,
                "fare_cny": 40.0,
                "summary": f"G2193次，{day2 if days_count == 2 else day1}，18:52-19:15，二等座 ¥40（查询时余票：有）",
                "route_steps": [{"mode": "rail", "from_name": "苏州北站", "to_name": "上海虹桥站", "route_name": "G2193", "duration_min": 23, "fare_cny": 40.0, "instruction": "乘坐G2193次返回上海虹桥站。", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret"}}],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret"},
            },
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "苏州北站",
                "to_name": "拙政园",
                "day_index": 0,
                "duration_min": 55,
                "fare_cny": 4.0,
                "route_steps": [{"mode": "transit", "from_name": "苏州北站", "to_name": "拙政园", "route_name": "地铁2号线", "instruction": "乘坐地铁2号线前往拙政园。", "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_zzy"}}],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_zzy"},
            },
        ]
        if days_count == 2:
            days[0]["items"].append({
                "title": "入住石路附近酒店",
                "kind": "stay",
                "time_slot": "19:30-20:30",
                "duration_min": 60,
                "geo": {"lng": 120.606, "lat": 31.309},
                "place_ids": ["p_hotel"],
                "tips": "入住休息。",
                "source": {"kind": "inference"},
            })
            days.append({
                "date": day2,
                "weather": {
                    "text": "多云",
                    "temp_min": 11.0,
                    "temp_max": 19.0,
                    "alerts": [],
                    "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather_1"},
                },
                "items": [
                    {"title": "寒山寺", "kind": "attraction", "time_slot": "09:00-11:30", "duration_min": 150, "geo": {"lng": 120.569, "lat": 31.312}, "place_ids": ["p_hss"], "tips": "游览寒山寺。", "source": {"kind": "inference"}},
                    {"title": "午餐（就近自选）", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60, "tips": "就近用餐。", "source": {"kind": "inference"}},
                    {"title": "七里山塘", "kind": "attraction", "time_slot": "13:30-16:30", "duration_min": 180, "tips": "漫步山塘街。", "source": {"kind": "inference"}},
                ],
            })
            breakdown.append({
                "item": "住宿估算（1晚）",
                "amount_cny": 400.0,
                "unit_price_cny": 400.0,
                "quantity": 1.0,
                "unit": "晚",
                "basis": "当地参考价",
                "applies_to": "住宿",
            })
            map_places.extend([
                {"id": "p_hss", "name": "寒山寺", "geo": {"lng": 120.569, "lat": 31.312}, "day_indexes": [1], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_4"}},
                {"id": "p_hotel", "name": "入住石路附近酒店", "geo": {"lng": 120.606, "lat": 31.309}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_5"}},
            ])
            transport.append({
                "status": "verified",
                "mode": "transit",
                "from_name": "平江路",
                "to_name": "入住石路附近酒店",
                "day_index": 0,
                "duration_min": 25,
                "fare_cny": 2.0,
                "route_steps": [{"mode": "transit", "from_name": "平江路", "to_name": "入住石路附近酒店", "route_name": "地铁1号线", "instruction": "乘坐地铁1号线前往酒店。", "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_htl"}}],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_htl"},
            })

        return {
            "answer": "旧方案",
            "request_summary": {
                "origin": "上海",
                "destination": "苏州",
                "start_date": day1,
                "end_date": day2 if days_count == 2 else day1,
                "travelers": 1,
                "budget_cny": 1600.0 if days_count == 2 else 800.0,
                "preferences": [],
            },
            "transport": transport,
            "days": days,
            "budget_estimate": {
                "total_cny": round(sum(row["amount_cny"] for row in breakdown), 2),
                "breakdown": breakdown,
            },
            "map_places": map_places,
            "unconfirmed": ["住宿酒店尚未预订，建议优先考虑石路一带；实际房态、房型与房价以预订平台实时查询为准。"] if days_count == 2 else [],
        }

    base_1d = f"{day1}，上海出发去苏州玩1天，1名成人，预算800元，往返高铁二等座，想去拙政园、平江路。"
    prev_1d = _sample_trip(1)
    msgs_1d = [
        {"role": "user", "name": "user_request", "content": base_1d},
        *_tool_turn("rail_out", "rail__get-tickets", {"date": day1, "fromStation": "上海", "toStation": "苏州"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G550", "from_station": "上海虹桥", "to_station": "苏州北", "start_date": day1, "arrive_date": day1, "start_time": "07:22", "arrive_time": "07:45", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_tool_turn("rail_ret", "rail__get-tickets", {"date": day1, "fromStation": "苏州", "toStation": "上海"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G2193", "from_station": "苏州北", "to_station": "上海虹桥", "start_date": day1, "arrive_date": day1, "start_time": "18:52", "arrive_time": "19:15", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_city_weather_turns([("苏州", 31.299, 120.619, [day1])]),
    ]

    # 1. Time-shift extend + cascading overlap push + diff
    q_ext = resolve_followup("@本地模型 拙政园多玩半小时", [{"role": "user", "name": "user_request", "content": base_1d}])
    assert _should_skip_search_for_partial_followup(None, prev_1d, None, query=q_ext, destination="苏州", days=1, multi_city=False) is True
    patched_ext = try_partial_itinerary_patch(q_ext, prev_1d, msgs_1d)
    assert patched_ext is not None
    assert patched_ext["days"][0]["items"][0]["time_slot"] == "09:00-12:00"
    assert patched_ext["days"][0]["items"][0]["duration_min"] == 180
    assert patched_ext["days"][0]["items"][1]["time_slot"] == "12:15-13:15"
    assert patched_ext["days"][0]["items"][0]["geo"] == {"lng": 120.629, "lat": 31.324}
    diff_ext = build_itinerary_diff(prev_1d, patched_ext)
    assert diff_ext is not None and "days" in diff_ext["changed_sections"]

    # 2. Time-shift shorten & group morning shift & overflow rail-buffer guard
    q_short = resolve_followup("@本地模型 拙政园缩短30分钟", [{"role": "user", "name": "user_request", "content": base_1d}])
    patched_short = try_partial_itinerary_patch(q_short, prev_1d, msgs_1d)
    assert patched_short is not None
    assert patched_short["days"][0]["items"][0]["time_slot"] == "09:00-11:00"

    q_morn = resolve_followup("@本地模型 上午行程整体推迟半小时", [{"role": "user", "name": "user_request", "content": base_1d}])
    patched_morn = try_partial_itinerary_patch(q_morn, prev_1d, msgs_1d)
    assert patched_morn is not None
    assert patched_morn["days"][0]["items"][0]["time_slot"] == "09:30-12:00"

    q_over = resolve_followup("@本地模型 拙政园延长4小时", [{"role": "user", "name": "user_request", "content": base_1d}])
    assert try_partial_itinerary_patch(q_over, prev_1d, msgs_1d) is None

    # 3. Budget cap raise emits budget diff; tight budget trims flexible estimates
    q_raise = resolve_followup("@本地模型 预算提高到 1200", [{"role": "user", "name": "user_request", "content": base_1d}])
    patched_raise = try_partial_itinerary_patch(q_raise, prev_1d, msgs_1d)
    assert patched_raise is not None and patched_raise["request_summary"]["budget_cny"] == 1200.0
    diff_raise = build_itinerary_diff(prev_1d, patched_raise)
    assert diff_raise is not None and "budget" in diff_raise["changed_sections"]

    # 4. Two-day swap & Day-2 early group shift & lodging-area + budget squeeze
    base_2d = f"{day1}至{day2}，上海出发去苏州玩2天，1名成人，预算1600元，往返高铁二等座。"
    prev_2d = _sample_trip(2)
    msgs_2d = [
        {"role": "user", "name": "user_request", "content": base_2d},
        *_tool_turn("rail_out", "rail__get-tickets", {"date": day1, "fromStation": "上海", "toStation": "苏州"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G550", "from_station": "上海虹桥", "to_station": "苏州北", "start_date": day1, "arrive_date": day1, "start_time": "07:22", "arrive_time": "07:45", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_tool_turn("rail_ret", "rail__get-tickets", {"date": day2, "fromStation": "苏州", "toStation": "上海"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G2193", "from_station": "苏州北", "to_station": "上海虹桥", "start_date": day2, "arrive_date": day2, "start_time": "18:52", "arrive_time": "19:15", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_city_weather_turns([("苏州", 31.299, 120.619, [day1, day2])]),
    ]

    q_swap = resolve_followup("@本地模型 第1天和第2天行程互换", [{"role": "user", "name": "user_request", "content": base_2d}])
    assert _should_skip_search_for_partial_followup(None, prev_2d, None, query=q_swap, destination="苏州", days=2, multi_city=False) is True
    patched_swap = try_partial_itinerary_patch(q_swap, prev_2d, msgs_2d)
    assert patched_swap is not None
    assert [it["title"] for it in patched_swap["days"][0]["items"][:3]] == ["寒山寺", "午餐（就近自选）", "七里山塘"]
    assert patched_swap["days"][0]["items"][-1]["kind"] == "stay"
    assert [it["title"] for it in patched_swap["days"][1]["items"]] == ["拙政园", "午餐（就近自选）", "平江路"]
    places_by_name = {p["name"]: p["day_indexes"] for p in patched_swap["map_places"]}
    assert places_by_name["拙政园"] == [1] and places_by_name["寒山寺"] == [0]
    assert places_by_name["苏州北站"] == [0, 1]

    q_d2_early = resolve_followup("@本地模型 第2天整体提前半小时", [{"role": "user", "name": "user_request", "content": base_2d}])
    patched_d2_early = try_partial_itinerary_patch(q_d2_early, prev_2d, msgs_2d)
    assert patched_d2_early is not None
    assert patched_d2_early["days"][1]["items"][0]["time_slot"] == "08:30-11:00"
    assert patched_d2_early["days"][0] == prev_2d["days"][0]

    q_lodge = resolve_followup("@本地模型 预算压到 600，住宿改到观前街附近", [{"role": "user", "name": "user_request", "content": base_2d}])
    assert parse_itinerary_micro_patch_ops("多玩两天", prev_2d) is None
    assert _should_skip_search_for_partial_followup(None, prev_2d, None, query=q_lodge, destination="苏州", days=2, multi_city=False) is True
    patched_lodge = try_partial_itinerary_patch(q_lodge, prev_2d, msgs_2d)
    assert patched_lodge is not None
    stay_item = next(it for it in patched_lodge["days"][0]["items"] if it["kind"] == "stay")
    assert "观前街" in stay_item["title"]
    assert "geo" not in stay_item and "place_ids" not in stay_item
    assert patched_lodge["budget_estimate"]["total_cny"] == 740.0
    assert any("参考开销估算超出预算上限" in note for note in patched_lodge.get("unconfirmed") or [])
    assert not any(leg.get("to_name") == "入住石路附近酒店" for leg in patched_lodge["transport"])
    diff_lodge = build_itinerary_diff(prev_2d, patched_lodge)
    assert diff_lodge is not None and {"lodging", "budget"}.issubset(set(diff_lodge["changed_sections"]))


def test_route_optimize_and_booking_lock_partial_patches():
    from datetime import UTC, datetime, timedelta

    from agent.itinerary.partial_patch import try_partial_itinerary_patch
    from agent.schemas import Itinerary

    day1_d = datetime.now(UTC).date() + timedelta(days=5)
    day2_d = day1_d + timedelta(days=1)
    day1, day2 = day1_d.isoformat(), day2_d.isoformat()

    base_2d = f"{day1}至{day2}，上海出发去苏州玩2天，1名成人，预算1600元，往返高铁二等座。"
    prev = {
        "answer": "旧方案",
        "request_summary": {
            "origin": "上海",
            "destination": "苏州",
            "start_date": day1,
            "end_date": day2,
            "travelers": 1,
            "budget_cny": 1600.0,
            "preferences": [],
        },
        "transport": [
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "上海虹桥站",
                "to_name": "苏州北站",
                "day_index": 0,
                "departure_window": "07:22-07:45",
                "duration_min": 23,
                "fare_cny": 40.0,
                "summary": f"G550次，{day1}，07:22-07:45，二等座 ¥40",
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"},
            },
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "苏州北站",
                "to_name": "上海虹桥站",
                "day_index": 1,
                "departure_window": "18:52-19:15",
                "duration_min": 23,
                "fare_cny": 40.0,
                "summary": f"G2193次，{day2}，18:52-19:15，二等座 ¥40",
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret"},
            },
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "苏州北站",
                "to_name": "拙政园",
                "day_index": 0,
                "duration_min": 40,
                "fare_cny": 4.0,
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route_0"},
            },
        ],
        "days": [
            {
                "date": day1,
                "weather": {
                    "text": "晴",
                    "temp_min": 10.0,
                    "temp_max": 18.0,
                    "alerts": [],
                    "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather_1"},
                },
                "items": [
                    {"title": "苏州北站乘G550抵达", "kind": "transport", "time_slot": "07:22-07:45", "duration_min": 23, "fixed_time": True, "tips": "抵达", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"}},
                    {"title": "拙政园", "kind": "attraction", "time_slot": "08:30-10:30", "duration_min": 120, "geo": {"lng": 120.605, "lat": 31.325}, "place_ids": ["p_a"], "tips": "游览A", "source": {"kind": "inference"}},
                    {"title": "午餐（就近自选）", "kind": "meal", "time_slot": "11:00-12:00", "duration_min": 60, "tips": "用餐", "source": {"kind": "inference"}},
                    {"title": "留园", "kind": "visit", "time_slot": "12:30-14:30", "duration_min": 120, "geo": {"lng": 120.660, "lat": 31.290}, "place_ids": ["p_c"], "tips": "游览C（故意折返）", "source": {"kind": "inference"}},
                    {"title": "平江路", "kind": "attraction", "time_slot": "15:00-17:00", "duration_min": 120, "geo": {"lng": 120.618, "lat": 31.315}, "place_ids": ["p_b"], "tips": "游览B", "source": {"kind": "inference"}},
                    {"title": "入住石路附近酒店", "kind": "stay", "time_slot": "19:30-20:30", "duration_min": 60, "tips": "休息", "source": {"kind": "inference"}},
                ],
            },
            {
                "date": day2,
                "weather": {
                    "text": "多云",
                    "temp_min": 11.0,
                    "temp_max": 19.0,
                    "alerts": [],
                    "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather_1"},
                },
                "items": [
                    {"title": "寒山寺", "kind": "attraction", "time_slot": "09:00-11:30", "duration_min": 150, "geo": {"lng": 120.569, "lat": 31.312}, "place_ids": ["p_hss"], "tips": "游览寒山寺", "source": {"kind": "inference"}},
                    {"title": "苏州北站乘G2193返程", "kind": "transport", "time_slot": "18:52-19:15", "duration_min": 23, "fixed_time": True, "tips": "返程", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret"}},
                ],
            },
        ],
        "budget_estimate": {
            "total_cny": 740.0,
            "breakdown": [
                {"item": "往返高铁二等座", "amount_cny": 80.0, "unit_price_cny": 80.0, "quantity": 1.0, "unit": "人", "basis": "12306", "applies_to": "往返交通"},
                {"item": "住宿估算（1晚）", "amount_cny": 400.0, "unit_price_cny": 400.0, "quantity": 1.0, "unit": "晚", "basis": "参考", "applies_to": "住宿"},
                {"item": "门票与餐饮估算", "amount_cny": 260.0, "unit_price_cny": 260.0, "quantity": 1.0, "unit": "人", "basis": "估算", "applies_to": "游玩"},
            ],
        },
        "map_places": [
            {"id": "st_szb", "name": "苏州北站", "geo": {"lng": 120.600, "lat": 31.330}, "day_indexes": [0, 1], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_0"}},
            {"id": "p_a", "name": "拙政园", "geo": {"lng": 120.605, "lat": 31.325}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_1"}},
            {"id": "p_b", "name": "平江路", "geo": {"lng": 120.618, "lat": 31.315}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_2"}},
            {"id": "p_c", "name": "留园", "geo": {"lng": 120.660, "lat": 31.290}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_3"}},
            {"id": "p_hss", "name": "寒山寺", "geo": {"lng": 120.569, "lat": 31.312}, "day_indexes": [1], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_4"}},
        ],
    }

    q_opt = resolve_followup("@本地模型 第1天顺路重排", [{"role": "user", "name": "user_request", "content": base_2d}])
    patched_opt = try_partial_itinerary_patch(q_opt, prev, [])
    assert patched_opt is not None
    sight_titles = [
        it["title"]
        for it in patched_opt["days"][0]["items"]
        if it["kind"] in {"attraction", "visit"}
    ]
    assert sight_titles == ["拙政园", "平江路", "留园"]
    assert not any(
        leg.get("day_index") == 0 and leg.get("mode") == "transit"
        for leg in patched_opt["transport"]
    )
    Itinerary.model_validate({"answer": "已按距离重排", **patched_opt})

    q_rail = resolve_followup(
        "@本地模型 锁定已订：12306 G7012次 上海虹桥->苏州北 08:10-08:42 二等座",
        [{"role": "user", "name": "user_request", "content": base_2d}],
    )
    patched_rail = try_partial_itinerary_patch(q_rail, prev, [])
    assert patched_rail is not None
    out_leg = patched_rail["transport"][0]
    assert "G7012" in out_leg["summary"]
    assert out_leg["departure_window"] == "08:10-08:42"
    assert out_leg["source"]["kind"] == "inference"
    assert out_leg["route_steps"] == [] and out_leg["alternatives"] == []
    Itinerary.model_validate({"answer": "已锁定去程高铁", **patched_rail})

    q_hotel = resolve_followup(
        "@本地模型 锁定已订：已预订平江路亚朵酒店",
        [{"role": "user", "name": "user_request", "content": base_2d}],
    )
    patched_hotel = try_partial_itinerary_patch(q_hotel, prev, [])
    assert patched_hotel is not None
    stay_item = next(it for it in patched_hotel["days"][0]["items"] if it["kind"] == "stay")
    assert stay_item["title"] == "平江路亚朵酒店"
    assert stay_item["fixed_time"] is True
    assert stay_item["source"]["kind"] == "inference"
    Itinerary.model_validate({"answer": "已锁定酒店", **patched_hotel})


def test_multi_city_local_fast_path_allows_safe_edits_and_blocks_cross_city_swaps():
    from datetime import UTC, datetime, timedelta

    from agent.itinerary.partial_patch import try_partial_itinerary_patch
    from agent.planning.research import _should_skip_search_for_partial_followup
    from agent.schemas import Itinerary

    day1_d = datetime.now(UTC).date() + timedelta(days=5)
    day2_d = day1_d + timedelta(days=1)
    day3_d = day1_d + timedelta(days=2)
    day1, day2, day3 = day1_d.isoformat(), day2_d.isoformat(), day3_d.isoformat()

    base_mc = f"{day1}至{day3}，从上海出发先去苏州玩2天，再去杭州玩1天，2名成人，预算3500元。"
    prev_mc = {
        "answer": "多城旧方案",
        "request_summary": {
            "origin": "上海",
            "destination": "杭州",
            "start_date": day1,
            "end_date": day3,
            "travelers": 2,
            "budget_cny": 3500.0,
            "preferences": [],
        },
        "transport": [
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "上海虹桥站",
                "to_name": "苏州北站",
                "day_index": 0,
                "departure_window": "07:30-07:55",
                "duration_min": 25,
                "fare_cny": 40.0,
                "summary": f"G550次，{day1}，07:30-07:55，二等座 ¥40",
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "mc_out"},
            },
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "苏州站",
                "to_name": "杭州东站",
                "day_index": 2,
                "departure_window": "08:10-09:30",
                "duration_min": 80,
                "fare_cny": 110.0,
                "summary": f"G7501次，{day3}，08:10-09:30，二等座 ¥110",
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "mc_mid"},
            },
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "杭州东站",
                "to_name": "上海虹桥站",
                "day_index": 2,
                "departure_window": "19:00-19:55",
                "duration_min": 55,
                "fare_cny": 73.0,
                "summary": f"G7320次，{day3}，19:00-19:55，二等座 ¥73",
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "mc_ret"},
            },
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "苏州北站",
                "to_name": "拙政园",
                "day_index": 0,
                "duration_min": 40,
                "fare_cny": 4.0,
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "mc_r0"},
            },
        ],
        "days": [
            {
                "date": day1,
                "weather": {"text": "晴", "temp_min": 12.0, "temp_max": 20.0, "alerts": [], "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "w1"}},
                "items": [
                    {"title": "苏州北站乘G550抵达", "kind": "transport", "time_slot": "07:30-07:55", "duration_min": 25, "fixed_time": True, "tips": "抵达", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "mc_out"}},
                    {"title": "拙政园", "kind": "attraction", "time_slot": "09:00-11:00", "duration_min": 120, "geo": {"lng": 120.605, "lat": 31.325}, "tips": "游览A", "source": {"kind": "inference"}},
                    {"title": "留园", "kind": "attraction", "time_slot": "12:00-14:00", "duration_min": 120, "geo": {"lng": 120.660, "lat": 31.290}, "tips": "游览C", "source": {"kind": "inference"}},
                    {"title": "平江路", "kind": "attraction", "time_slot": "14:30-16:30", "duration_min": 120, "geo": {"lng": 120.618, "lat": 31.315}, "tips": "游览B", "source": {"kind": "inference"}},
                    {"title": "入住观前街酒店", "kind": "stay", "time_slot": "19:30-20:30", "duration_min": 60, "tips": "休息", "source": {"kind": "inference"}},
                ],
            },
            {
                "date": day2,
                "weather": {"text": "多云", "temp_min": 13.0, "temp_max": 21.0, "alerts": [], "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "w1"}},
                "items": [
                    {"title": "寒山寺", "kind": "attraction", "time_slot": "09:00-11:30", "duration_min": 150, "geo": {"lng": 120.569, "lat": 31.312}, "tips": "游览寒山寺", "source": {"kind": "inference"}},
                    {"title": "七里山塘", "kind": "attraction", "time_slot": "13:30-16:00", "duration_min": 150, "geo": {"lng": 120.601, "lat": 31.320}, "tips": "漫步山塘", "source": {"kind": "inference"}},
                ],
            },
            {
                "date": day3,
                "weather": {"text": "晴", "temp_min": 14.0, "temp_max": 22.0, "alerts": [], "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "w2"}},
                "items": [
                    {"title": "西湖", "kind": "attraction", "time_slot": "10:30-13:30", "duration_min": 180, "geo": {"lng": 120.150, "lat": 30.250}, "tips": "游览西湖", "source": {"kind": "inference"}},
                    {"title": "杭州东站乘G7320返程", "kind": "transport", "time_slot": "19:00-19:55", "duration_min": 55, "fixed_time": True, "tips": "返程", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "mc_ret"}},
                ],
            },
        ],
        "budget_estimate": {
            "total_cny": 1246.0,
            "breakdown": [
                {"item": "三段高铁二等座", "amount_cny": 446.0, "unit_price_cny": 223.0, "quantity": 2.0, "unit": "人", "basis": "12306", "applies_to": "城际交通"},
                {"item": "住宿与餐饮估算", "amount_cny": 800.0, "unit_price_cny": 400.0, "quantity": 2.0, "unit": "人", "basis": "估算", "applies_to": "住宿餐饮"},
            ],
        },
        "map_places": [
            {"id": "st_szb", "name": "苏州北站", "geo": {"lng": 120.600, "lat": 31.330}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g0"}},
            {"id": "p_zzy", "name": "拙政园", "geo": {"lng": 120.605, "lat": 31.325}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g1"}},
            {"id": "p_pjl", "name": "平江路", "geo": {"lng": 120.618, "lat": 31.315}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g2"}},
            {"id": "p_ly", "name": "留园", "geo": {"lng": 120.660, "lat": 31.290}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g3"}},
            {"id": "p_xh", "name": "西湖", "geo": {"lng": 120.150, "lat": 30.250}, "day_indexes": [2], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g4"}},
        ],
    }
    history = [{"role": "user", "name": "user_request", "content": base_mc}]

    for prompt in (
        "@本地模型 拙政园多玩半小时",
        "@本地模型 第1天和第2天行程互换",
        "@本地模型 第1天顺路重排",
        "@本地模型 锁定已订：已预订西湖国宾馆",
    ):
        q = resolve_followup(prompt, history)
        assert _should_skip_search_for_partial_followup(None, prev_mc, None, query=q, destination="杭州", days=3, multi_city=True) is True
        patched = try_partial_itinerary_patch(q, prev_mc, [])
        assert patched is not None, f"Expected multi-city patch to succeed for {prompt}"
        assert patched["budget_estimate"]["breakdown"][0]["amount_cny"] == 446.0
        Itinerary.model_validate({"answer": "ok", **patched})

    for blocked in (
        "@本地模型 第2天和第3天行程互换",
        "@本地模型 返程改早一班高铁",
    ):
        q_blocked = resolve_followup(blocked, history)
        assert _should_skip_search_for_partial_followup(None, prev_mc, None, query=q_blocked, destination="杭州", days=3, multi_city=True) is False
        assert try_partial_itinerary_patch(q_blocked, prev_mc, []) is None


def test_partial_patch_supports_drag_reorder_cross_day_move_and_wishlist_add():
    from agent.itinerary.partial_patch import try_partial_itinerary_patch
    from agent.planning.research import _should_skip_search_for_partial_followup

    day1 = "2026-11-10"
    day2 = "2026-11-11"
    base_q = "出发地：上海\n\n2026年11月10日至11日从上海去苏州玩2天，2人，预算2000元"
    prev = {
        "request_summary": {
            "origin": "上海",
            "destination": "苏州",
            "start_date": day1,
            "end_date": day2,
            "days": 2,
            "travelers": 2,
            "budget_cny": 2000.0,
        },
        "transport": [
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "上海虹桥站",
                "to_name": "苏州站",
                "day_index": 0,
                "departure_window": "08:00-08:30",
                "duration_min": 30,
                "fare_cny": 35.0,
                "summary": f"G7002次，{day1}，08:00-08:30，二等座 ¥35",
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "r_out"},
            },
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "拙政园",
                "to_name": "平江路",
                "day_index": 0,
                "duration_min": 15,
                "fare_cny": 2.0,
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r_loc"},
            },
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "苏州站",
                "to_name": "上海虹桥站",
                "day_index": 1,
                "departure_window": "19:30-20:00",
                "duration_min": 30,
                "fare_cny": 35.0,
                "summary": f"G7029次，{day2}，19:30-20:00，二等座 ¥35",
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "r_ret"},
            },
            {
                "status": "verified",
                "mode": "flight",
                "from_name": "上海虹桥机场",
                "to_name": "苏南硕放机场",
                "day_index": 0,
                "departure_window": "06:00-07:00",
                "duration_min": 60,
                "summary": "已购买 MU1001",
                "source": {"kind": "tool", "tool": "data__flyai_flights", "evidence_id": "flight-1"},
                "booking_status": "booked",
            },
        ],
        "days": [
            {
                "date": day1,
                "items": [
                    {"title": "拙政园", "kind": "attraction", "time_slot": "09:30-11:30", "duration_min": 120, "source": {"kind": "inference"}},
                    {"title": "平江路", "kind": "attraction", "time_slot": "13:00-14:30", "duration_min": 90, "source": {"kind": "inference"}},
                    {"title": "苏州博物馆", "kind": "attraction", "time_slot": "15:00-17:00", "duration_min": 120, "source": {"kind": "inference"}},
                ],
                "sights": [{"name": "拙政园"}, {"name": "平江路"}, {"name": "苏州博物馆"}],
            },
            {
                "date": day2,
                "items": [
                    {"title": "寒山寺", "kind": "attraction", "time_slot": "09:30-12:00", "duration_min": 150, "source": {"kind": "inference"}},
                ],
                "sights": [{"name": "寒山寺"}],
            },
        ],
        "budget_estimate": {
            "total_cny": 600.0,
            "breakdown": [{"item": "往返高铁与住宿", "amount_cny": 600.0}],
        },
        "map_places": [
            {"id": "p_zzy", "name": "拙政园", "geo": {"lng": 120.63, "lat": 31.32}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g1"}},
            {"id": "p_pjl", "name": "平江路", "geo": {"lng": 120.64, "lat": 31.31}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g2"}},
        ],
    }
    history = [{"role": "user", "name": "user_request", "content": base_q}]

    # 1. Same-day drag reorder
    q_reorder = resolve_followup("@本地模型 第1天调整顺序：把「平江路」移到「拙政园」前面", history)
    assert _should_skip_search_for_partial_followup(None, prev, None, query=q_reorder, destination="苏州", days=2, multi_city=False) is True
    reordered = try_partial_itinerary_patch(q_reorder, prev, [])
    assert reordered is not None
    assert [it["title"] for it in reordered["days"][0]["items"]] == ["平江路", "拙政园", "苏州博物馆"]
    assert [leg["mode"] for leg in reordered["transport"]] == ["rail", "rail", "flight"]
    assert reordered["transport"][2] == prev["transport"][3]

    # 2. Cross-day drag move
    q_move = resolve_followup("@本地模型 把第1天的「平江路」移到第2天", history)
    assert _should_skip_search_for_partial_followup(None, prev, None, query=q_move, destination="苏州", days=2, multi_city=False) is True
    moved = try_partial_itinerary_patch(q_move, prev, [])
    assert moved is not None
    assert [it["title"] for it in moved["days"][0]["items"]] == ["拙政园", "苏州博物馆"]
    assert [it["title"] for it in moved["days"][1]["items"]] == ["寒山寺", "平江路"]
    assert [leg["mode"] for leg in moved["transport"]] == ["rail", "rail", "flight"]
    assert moved["transport"][2] == prev["transport"][3]
    pjl_place = next(p for p in moved["map_places"] if p["name"] == "平江路")
    assert pjl_place["day_indexes"] == [1]

    # 3. Wishlist add to specific day (food & sight)
    q_food = resolve_followup("@本地模型 第2天把「哑巴生煎」加入行程，作为餐饮美食安排", history)
    added_food = try_partial_itinerary_patch(q_food, prev, [])
    assert added_food is not None
    food_item = next(it for it in added_food["days"][1]["items"] if it["title"] == "哑巴生煎")
    assert food_item["kind"] == "meal"

    q_sight = resolve_followup("@本地模型 第2天把「虎丘」加入行程", history)
    added_sight = try_partial_itinerary_patch(q_sight, prev, [])
    assert added_sight is not None
    sight_item = next(it for it in added_sight["days"][1]["items"] if it["title"] == "虎丘")
    assert sight_item["kind"] == "attraction"


def test_wave8_relative_return_rail_shift_genuine_delete_cross_day_dedup_and_seat_disclosure():
    from datetime import datetime, timedelta

    from agent.itinerary.assembler import (
        assemble_provisional_itinerary,
        supports_deterministic_assembly,
    )
    from agent.itinerary.partial_patch import try_partial_itinerary_patch
    from agent.planning.intent import parse_rail_time_preferences

    day1 = (datetime.now().astimezone().date() + timedelta(days=3)).isoformat()
    day2 = (datetime.now().astimezone().date() + timedelta(days=4)).isoformat()

    # 1. "返程高铁改早半小时" & "返程改早半小时" select earlier return train (<18:25, closest to 17:55), and no-op returns None.
    assert parse_rail_time_preferences("返程高铁改早半小时") == (None, (14, 19))
    assert parse_rail_time_preferences("返程改早半小时") == (None, (14, 19))

    base_sz = (
        f"出发地：上海\n\n目的地：苏州。\n行期：{day1}至{day2}。\n2天。\n2人。\n总预算3500元。\n"
        "含往返高铁二等座、1晚住宿、餐饮和门票；每天安排2至3个景点。\n游览偏好：拙政园、平江路。"
    )
    msgs_sz = [
        {"role": "user", "name": "user_request", "content": base_sz},
        *_city_weather_turns([("苏州", 31.299, 120.619, [day1, day2])]),
        *_tool_turn(
            "rail_out",
            "rail__get-tickets",
            {"date": day1, "fromStation": "上海", "toStation": "苏州"},
            _rail_ok(day1, "G7004", "上海虹桥", "苏州", "08:00", "08:28", "00:28", 35.0),
        ),
        *_tool_turn(
            "rail_ret",
            "rail__get-tickets",
            {"date": day2, "fromStation": "苏州", "toStation": "上海"},
            {
                "ok": True,
                "tool": "rail__get-tickets",
                "data": [
                    {
                        "start_train_code": "G7019",
                        "from_station": "苏州",
                        "to_station": "上海虹桥",
                        "start_date": day2,
                        "arrive_date": day2,
                        "start_time": "17:52",
                        "arrive_time": "18:20",
                        "lishi": "00:28",
                        "prices": [{"seat_name": "二等座", "price": 35.0, "num": "有"}],
                    },
                    {
                        "start_train_code": "G1227",
                        "from_station": "苏州北",
                        "to_station": "上海虹桥",
                        "start_date": day2,
                        "arrive_date": day2,
                        "start_time": "18:25",
                        "arrive_time": "18:50",
                        "lishi": "00:25",
                        "prices": [{"seat_name": "二等座", "price": 35.0, "num": "有"}],
                    },
                ],
            },
        ),
    ]
    prev_sz = {
        "request_summary": {
            "origin": "上海", "destination": "苏州",
            "start_date": day1, "end_date": day2, "travelers": 2, "budget_cny": 3500.0,
        },
        "days": [
            {
                "date": day1,
                "items": [
                    {"title": "拙政园", "kind": "attraction", "time_slot": "09:30-11:30", "duration_min": 120, "source": {"kind": "inference"}},
                    {"title": "平江路", "kind": "attraction", "time_slot": "13:30-15:30", "duration_min": 120, "source": {"kind": "inference"}},
                ],
                "sights": [{"name": "拙政园"}, {"name": "平江路"}],
            },
            {
                "date": day2,
                "items": [
                    {"title": "寒山寺", "kind": "attraction", "time_slot": "09:00-11:00", "duration_min": 120, "source": {"kind": "inference"}},
                    {"title": "金鸡湖", "kind": "attraction", "time_slot": "14:00-16:00", "duration_min": 120, "source": {"kind": "inference"}},
                ],
                "sights": [{"name": "寒山寺"}, {"name": "金鸡湖"}],
            },
        ],
        "transport": [
            {
                "mode": "rail", "from_name": "上海虹桥站", "to_name": "苏州站",
                "day_index": 0, "departure_window": "08:00-08:28", "duration_min": 28, "fare_cny": 35.0,
                "summary": "G7004次，08:00-08:28，二等座 ¥35",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"},
            },
            {
                "mode": "rail", "from_name": "苏州北站", "to_name": "上海虹桥站",
                "day_index": 1, "departure_window": "18:25-18:50", "duration_min": 25, "fare_cny": 35.0,
                "summary": "G1227次，18:25-18:50，二等座 ¥35",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret"},
            },
        ],
        "budget_estimate": {"total_cny": 1000.0, "breakdown": [{"item": "往返高铁二等座", "amount_cny": 140.0}]},
    }
    for phrase in ("返程高铁改早半小时", "返程改早半小时"):
        q_shift = resolve_followup(phrase, [{"role": "user", "name": "user_request", "content": base_sz}])
        patched_shift = try_partial_itinerary_patch(q_shift, prev_sz, msgs_sz)
        assert patched_shift is not None
        assert patched_shift["transport"][1]["departure_window"] == "17:52-18:20"
        assert "G7019" in patched_shift["transport"][1]["summary"]

    # If no earlier train exists, try_partial_itinerary_patch returns None rather than silent no-op.
    msgs_no_early = deepcopy(msgs_sz)
    msgs_no_early[-1]["content"] = json.dumps({
        "ok": True,
        "tool": "rail__get-tickets",
        "data": [{
            "start_train_code": "G1227", "from_station": "苏州北", "to_station": "上海虹桥",
            "start_date": day2, "arrive_date": day2, "start_time": "18:25", "arrive_time": "18:50",
            "lishi": "00:25", "prices": [{"seat_name": "二等座", "price": 35.0, "num": "有"}],
        }],
    }, ensure_ascii=False)
    q_shift_miss = resolve_followup("返程高铁改早半小时", [{"role": "user", "name": "user_request", "content": base_sz}])
    assert try_partial_itinerary_patch(q_shift_miss, prev_sz, msgs_no_early) is None

    # 2. Both "把孤山去掉" & "去掉孤山" delete 孤山 in 0-LLM even when base prompt has "每天安排2至3个景点", with zero daily_sight_count error.
    base_hz = (
        f"出发地：上海\n\n目的地：杭州。\n行期：{day1}至{day2}。\n2天。\n2人。\n总预算3000元。\n"
        "每天安排2至3个景点。\n游览偏好：西湖、孤山。"
    )
    prev_hz = {
        **deepcopy(prev_sz),
        "request_summary": {"origin": "上海", "destination": "杭州", "start_date": day1, "end_date": day2, "travelers": 2, "budget_cny": 3000.0},
        "days": [
            {
                "date": day1,
                "items": [
                    {"title": "西湖", "kind": "attraction", "time_slot": "09:30-12:00", "duration_min": 150, "source": {"kind": "inference"}},
                    {"title": "河坊街", "kind": "attraction", "time_slot": "14:00-16:30", "duration_min": 150, "source": {"kind": "inference"}},
                ],
                "sights": [{"name": "西湖"}, {"name": "河坊街"}],
            },
            {
                "date": day2,
                "items": [
                    {"title": "孤山", "kind": "attraction", "time_slot": "09:30-11:30", "duration_min": 120, "source": {"kind": "inference"}},
                    {"title": "南宋御街", "kind": "attraction", "time_slot": "13:30-15:30", "duration_min": 120, "source": {"kind": "inference"}},
                ],
                "sights": [{"name": "孤山"}, {"name": "南宋御街"}],
            },
        ],
        "unconfirmed": [],
    }
    for rm_phrase in ("把孤山去掉", "去掉孤山"):
        q_rm = resolve_followup(rm_phrase, [{"role": "user", "name": "user_request", "content": base_hz}])
        assert "孤山" in excluded_requested_places(q_rm)
        assert "孤山" not in requested_places(q_rm)
        patched_rm = try_partial_itinerary_patch(q_rm, prev_hz, [])
        assert patched_rm is not None
        assert [it["title"] for it in patched_rm["days"][1]["items"]] == ["南宋御街"]
        assert any("已按要求取消「孤山」" in u for u in patched_rm.get("unconfirmed") or [])
        chk = check_itinerary(patched_rm, query=q_rm, defer_minimum_sights=False)
        assert not any(err["code"] == "daily_sight_count" for err in chk.get("field_errors") or [])

    # 3. Replacing a Day-1 sight with a sight already scheduled on Day-2 deduplicates across days cleanly.
    prev_cd = {
        **deepcopy(prev_sz),
        "request_summary": {"origin": "上海", "destination": "成都", "start_date": day1, "end_date": day2, "travelers": 2, "budget_cny": 4000.0},
        "days": [
            {
                "date": day1,
                "items": [
                    {"title": "春熙路", "kind": "attraction", "time_slot": "09:30-11:30", "duration_min": 120, "source": {"kind": "inference"}},
                    {"title": "宽窄巷子", "kind": "attraction", "time_slot": "13:30-15:30", "duration_min": 120, "source": {"kind": "inference"}},
                ],
                "sights": [{"name": "春熙路"}, {"name": "宽窄巷子"}],
            },
            {
                "date": day2,
                "items": [
                    {"title": "大熊猫繁育研究基地", "kind": "attraction", "time_slot": "08:30-11:30", "duration_min": 180, "source": {"kind": "inference"}},
                    {"title": "武侯祠", "kind": "attraction", "time_slot": "13:30-15:30", "duration_min": 120, "source": {"kind": "inference"}},
                ],
                "sights": [{"name": "大熊猫繁育研究基地"}, {"name": "武侯祠"}],
            },
        ],
        "unconfirmed": [],
    }
    q_cd = resolve_followup(
        "把宽窄巷子换成武侯祠",
        [{"role": "user", "name": "user_request", "content": f"出发地：上海\n\n目的地：成都。\n行期：{day1}至{day2}。\n2天。\n2人。\n总预算4000元。\n游览偏好：宽窄巷子。"}],
    )
    patched_cd = try_partial_itinerary_patch(q_cd, prev_cd, [])
    assert patched_cd is not None
    all_titles = [it["title"] for d in patched_cd["days"] for it in d["items"]]
    assert all_titles.count("武侯祠") == 1
    assert [it["title"] for it in patched_cd["days"][0]["items"]] == ["春熙路", "武侯祠"]
    assert [it["title"] for it in patched_cd["days"][1]["items"]] == ["大熊猫繁育研究基地"]
    assert any("避免跨天重复游览" in u for u in patched_cd.get("unconfirmed") or [])

    # 4. Return seat-upgrade disclosure when 3 passengers force Business Class fallback on return leg.
    q_seat = f"{day1}至{day2}，从上海去杭州玩2天，3名成人，预算5000元，含往返铁路和1晚住宿，想去西湖。"
    msgs_seat = [
        {"role": "user", "name": "user_request", "content": q_seat},
        *_city_weather_turns([("杭州", 30.274, 120.155, [day1, day2])]),
        *_tool_turn(
            "rail_hz_out",
            "rail__get-tickets",
            {"date": day1, "fromStation": "上海", "toStation": "杭州"},
            _rail_ok(day1, "G245", "上海虹桥", "杭州东", "08:00", "08:45", "00:45", 87.0),
        ),
        *_tool_turn(
            "rail_hz_ret",
            "rail__get-tickets",
            {"date": day2, "fromStation": "杭州", "toStation": "上海"},
            {
                "ok": True,
                "tool": "rail__get-tickets",
                "data": [{
                    "start_train_code": "G248",
                    "from_station": "杭州东",
                    "to_station": "上海虹桥",
                    "start_date": day2,
                    "arrive_date": day2,
                    "start_time": "18:40",
                    "arrive_time": "19:25",
                    "lishi": "00:45",
                    "prices": [
                        {"seat_name": "商务座", "price": 306.0, "num": "3"},
                        {"seat_name": "二等座", "price": 87.0, "num": "无"},
                    ],
                }],
            },
        ),
    ]
    ctx_seat = supports_deterministic_assembly(q_seat, msgs_seat)
    assert ctx_seat is not None
    prov_seat = assemble_provisional_itinerary(
        {"sights": [{"name": "西湖"}, {"name": "河坊街"}], "notes": []},
        ctx_seat,
        msgs_seat,
    )
    assert any("席别说明：" in u and "商务座" in u for u in prov_seat["unconfirmed"])




