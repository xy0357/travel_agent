"""End-to-end tests for Stage C domestic multi-city rail chaining."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from datetime import date
from types import SimpleNamespace

import pytest

from agent.itinerary.assembler import (
    _EXPLICIT_TRAIN_CODE,
    assemble_provisional_itinerary,
    build_sight_plan_messages,
    finalize_assembled_itinerary,
    supports_deterministic_assembly,
)
from agent.itinerary.manual_transfers import apply_manual_transfer_fallback
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.rail_preparation import (
    explicit_one_way_requested,
    planned_rail_waypoints,
)
from agent.itinerary.validation import check_itinerary
from agent.planning.generation import rule_plan
from agent.planning.intent import itinerary_cities, parse_intent
from agent.planning.requests import missing_requested_places
from agent.planning.research import collect_required_facts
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


def _nearby(coord1: str, coord2: str) -> bool:
    lng1, lat1 = map(float, coord1.split(","))
    lng2, lat2 = map(float, coord2.split(","))
    lat_mid = math.radians((lat1 + lat2) / 2)
    km = math.hypot((lng1 - lng2) * math.cos(lat_mid), lat1 - lat2) * 111.2
    return km <= 1.5


def _mc_map_table() -> dict[tuple[str, tuple[tuple[str, str], ...]], dict]:
    places_by_city = {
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
        "南京": {
            "南京南站": ("B025004NJS", "南京南站", "118.797800,31.968800"),
            "南京南": ("B025004NJS", "南京南站", "118.797800,31.968800"),
            "夫子庙": ("B025004FZM", "夫子庙", "118.788800,32.020900"),
            "玄武湖": ("B025004XWH", "玄武湖", "118.797000,32.071500"),
        },
    }
    table: dict[tuple[str, tuple[tuple[str, str], ...]], dict] = {}
    for city, city_places in places_by_city.items():
        for address, (poi_id, name, location) in city_places.items():
            key = ("data__amap_geocode", tuple(sorted({"address": address, "city": city}.items())))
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
                        "type": "交通设施服务;火车站;火车站" if "站" in name else "风景名胜;风景名胜;国家级景点",
                    }
                ],
                "meta": {"provider_id": "amap_web"},
            }
        # Populate pairwise local routes within each city cleanly matching _nearby mode.
        unique_pts = list({loc: name for _addr, (_, name, loc) in city_places.items()}.items())
        for loc1, name1 in unique_pts:
            for loc2, name2 in unique_pts:
                if loc1 == loc2:
                    continue
                mode = "walking" if _nearby(loc1, loc2) else "transit"
                if mode == "walking":
                    route_entry = {
                        "duration_s": "900",
                        "distance_m": "1400",
                        "steps": [{"instruction": f"沿街步行至{name2}", "distance_m": "1400", "duration_s": "900"}],
                        "geometry": f"{loc1};{loc2}",
                    }
                else:
                    route_entry = {
                        "duration_s": "1500",
                        "distance_m": "9500",
                        "walking_distance_m": "400",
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


def _norm_arg(key: str, value: object) -> str:
    text = str(value)
    if key in {"origin", "destination"} and "," in text:
        try:
            return ",".join(f"{float(part):.6f}" for part in text.split(","))
        except ValueError:
            return text
    return text


def _replay_map(table: dict[tuple[str, tuple[tuple[str, str], ...]], dict]):
    async def execute(calls: list[dict]) -> list[dict]:
        outputs: list[dict] = []
        for call in calls:
            fn = call["function"]
            args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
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
                    "latitude": lng and lat,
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
                "prices": [{"seat_name": "二等座", "num": "有", "price": fare}],
            }
        ],
    }


def _diandian_mc_turn(answer: str) -> list[dict]:
    return _tool_turn(
        "dd_mc",
        "data__diandian_ask",
        {"question": "多城串联建议"},
        {"ok": True, "tool": "data__diandian_ask", "data": {"answer": answer}},
    )


def test_parse_one_way_marker_not_absorbed_into_destination():
    s = parse_intent("2026年11月27日，从上海去南京单程玩1天，不需要返程。", today=date(2026, 11, 20))
    assert s["origin"] == "上海" and s["destination"] == "南京"
    r = parse_intent("2026年11月29日，从杭州去绍兴往返玩1天。", today=date(2026, 11, 20))
    assert r["origin"] == "杭州" and r["destination"] == "绍兴"


def test_parse_city_segments_and_negative_guards():
    today = date(2026, 11, 20)

    # 2-city roundtrip with explicit days
    s1 = parse_intent("2026-11-21至2026-11-23，从上海出发先去苏州玩1天，再去杭州玩2天，往返高铁。", today=today)
    assert s1["origin"] == "上海" and s1["destination"] == "杭州" and s1["days"] == 3
    assert s1["city_segments"] == [
        {"city": "苏州", "days": 1, "start_date": "2026-11-21", "end_date": "2026-11-21", "dates": ["2026-11-21"]},
        {"city": "杭州", "days": 2, "start_date": "2026-11-22", "end_date": "2026-11-23", "dates": ["2026-11-22", "2026-11-23"]},
    ]

    # Auto-split 3 days across 2 cities (remainder allocated toward final destination: [1, 2])
    s2 = parse_intent("2026-11-21至2026-11-23，从上海去苏州和杭州玩3天，往返高铁。", today=today)
    assert [(seg["city"], seg["days"]) for seg in s2["city_segments"]] == [("苏州", 1), ("杭州", 2)]

    # 3-city one-way
    s3 = parse_intent("2026-11-21至2026-11-23，从上海出发先去苏州，再去杭州，最后去南京，共3天，不返回上海。", today=today)
    assert s3["origin"] == "上海" and s3["destination"] == "南京"
    assert [(seg["city"], seg["days"]) for seg in s3["city_segments"]] == [("苏州", 1), ("杭州", 1), ("南京", 1)]

    # No explicit end_date with per-city day sums (2026-11-21 + 1+2 = 3 days -> 2026-11-23)
    s4 = parse_intent("2026-11-21出发，苏州玩1天再去杭州玩2天，不返回。", today=today)
    assert s4["days"] == 3 and s4["end_date"] == "2026-11-23"
    assert [(seg["city"], seg["days"]) for seg in s4["city_segments"]] == [("苏州", 1), ("杭州", 2)]

    # Structured 停留-only vs 中转
    form_stay = (
        "请按以下路线规划行程。\n出发地：上海\n1. 停留：苏州\n最终目的地：杭州\n"
        "往返安排：安排往返\n出发日期：2026-11-21\n结束日期：2026-11-23"
    )
    s5 = parse_intent(form_stay, today=today)
    assert [(seg["city"], seg["days"]) for seg in s5["city_segments"]] == [("苏州", 1), ("杭州", 2)]
    assert rule_plan(form_stay, s5, {"geo", "search", "rail", "weather", "route"}) is not None

    form_transfer = form_stay.replace("1. 停留：苏州", "1. 中转：苏州")
    s6 = parse_intent(form_transfer, today=today)
    assert "city_segments" not in s6
    assert rule_plan(form_transfer, s6, {"geo", "search", "rail", "weather", "route"}) is None

    # Negative guards
    for neg_query in (
        "2026-11-21至2026-11-22，从上海去杭州玩2天，不去中山陵，游览西湖和孤山。",
        "2026-11-21至2026-11-23，苏州和杭州还是成都，怎么选择。",
        "2026-11-21至2026-11-23，苏州和杭州对比一下哪个更值得去。",
        "2026-11-21至2026-11-23，不是去苏州，改去杭州玩3天。",
        "2026-11-21至2026-11-23，从上海去杭州，第一天去绍兴，第二天回杭州。",
        "2026-11-21至2026-11-23，从上海去香港再去杭州玩3天。",
        "2026-11-21至2026-11-23，从上海到东京再去大阪玩3天。",
        "2026-11-21至2026-11-22，从上海去杭州玩2天，不返回上海。",
    ):
        assert "city_segments" not in parse_intent(neg_query, today=today), neg_query


def test_planned_rail_waypoints_and_missing_requested_places_exclude_stay_cities():
    query = "2026-11-21至2026-11-23，想去苏州和杭州，游览拙政园和西湖，不返回。"
    msgs = [{"role": "user", "name": "user_request", "content": query}]
    assert planned_rail_waypoints(msgs, origin="苏州", destination="杭州") == []
    assert explicit_one_way_requested(msgs) is True
    missing = missing_requested_places(
        query,
        {
            "request_summary": {"destination": "杭州"},
            "days": [
                {"date": "2026-11-21", "items": [{"title": "拙政园", "kind": "attraction"}]},
                {"date": "2026-11-22", "items": [{"title": "西湖", "kind": "attraction"}]},
            ],
        },
    )
    assert missing == []


@pytest.mark.asyncio
async def test_multi_city_rule_plan_and_collect_required_facts():
    query = "2026-11-21至2026-11-23，从上海出发先去苏州玩1天，再去杭州玩2天，往返高铁，想去拙政园和西湖。"
    slots = parse_intent(query, today=date(2026, 11, 20))
    plan = rule_plan(query, slots, {"geo", "search", "weather", "rail", "route"})
    assert plan is not None
    assert {s.capability for s in plan.steps} == {"geo", "search", "weather", "rail", "route"}
    assert "苏州→杭州" in next(s.goal for s in plan.steps if s.capability == "rail")

    calls: list[tuple[str, dict]] = []

    class Executor:
        guard = trace = None
        registry = SimpleNamespace(get=lambda name: None)

        def __init__(self):
            self.messages = []

        async def __call__(self, name, args, **kwargs):
            calls.append((name, args))
            if name == "data__amap_geocode":
                city = args["city"]
                coords = {"苏州": "120.619585,31.299379", "杭州": "120.155070,30.274084"}[city]
                return {
                    "ok": True,
                    "tool": name,
                    "data": [{"name": f"{city}市", "formatted_address": f"{city}市", "location": coords, "level": "市"}],
                }
            if name == "open_meteo__weather_forecast":
                start = date.fromisoformat(args["start_date"])
                end = date.fromisoformat(args["end_date"])
                span = (end - start).days + 1
                dates = [date.fromordinal(start.toordinal() + i).isoformat() for i in range(span)]
                return {
                    "ok": True,
                    "tool": name,
                    "data": {
                        "daily": {
                            "time": dates,
                            "weather_code": [2] * len(dates),
                            "temperature_2m_min": [10.0] * len(dates),
                            "temperature_2m_max": [18.0] * len(dates),
                            "precipitation_sum": [0.0] * len(dates),
                        }
                    },
                }
            if name == "rail__get-tickets":
                return _rail_ok(args["date"], "G7001", f"{args['fromStation']}站", f"{args['toStation']}站", "08:00", "08:40", "00:40", 50.0)
            return {"ok": False}

    await collect_required_facts(query, plan, Executor())
    geo_cities = [args["city"] for name, args in calls if name == "data__amap_geocode"]
    assert geo_cities == ["苏州", "杭州"]
    weather_ranges = [(args["start_date"], args["end_date"]) for name, args in calls if name == "open_meteo__weather_forecast"]
    assert weather_ranges == [("2026-11-21", "2026-11-21"), ("2026-11-22", "2026-11-23")]
    rail_legs = [(args["fromStation"], args["toStation"], args["date"]) for name, args in calls if name == "rail__get-tickets"]
    assert rail_legs == [("上海", "苏州", "2026-11-21"), ("苏州", "杭州", "2026-11-22"), ("杭州", "上海", "2026-11-23")]
    assert all(step.status.value == "done" for step in plan.steps if step.capability in {"geo", "weather", "rail"})


@pytest.mark.asyncio
async def test_multi_city_2city_3day_roundtrip_e2e_weather_and_wrong_city_fix():
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026-11-21至2026-11-23，从上海出发先去苏州玩1天，再去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，想去拙政园、寒山寺和西湖。每天只安排2个景点。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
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
        *_diandian_mc_turn(
            "第1天 苏州：推荐游览拙政园、寒山寺、平江路，品尝松鼠鳜鱼。\n"
            "第2-3天 杭州：推荐西湖、孤山、河坊街与南宋御街，尝片儿川和东坡肉。"
        ),
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None and ctx.is_multi_city
    assert ctx.day_cities == ("苏州", "杭州", "杭州")
    assert len(ctx.all_rail_legs) == 3

    prompt_msgs = build_sight_plan_messages(msgs, ctx)
    assert "多城串联路线：苏州 → 杭州" in prompt_msgs[-1]["content"]
    assert "当日城市：苏州" in prompt_msgs[-1]["content"]
    assert "当日城市：杭州" in prompt_msgs[-1]["content"]

    # Intentionally misplace 西湖 on Day 0 (Suzhou) and 寒山寺 on Day 1 (Hangzhou) to verify correction.
    wrong_city_raw_plan = {
        "days": [
            {
                "sights": [
                    {"name": "拙政园", "tips": "游览苏州古典园林代表，赏亭台水榭"},
                    {"name": "西湖", "tips": "沿湖滨漫步欣赏秋日湖景风光"},
                ],
                "meal_tip": "尝松鼠鳜鱼等苏帮特色美食，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "寒山寺", "tips": "参观古刹钟楼感受姑苏禅意文化"},
                    {"name": "河坊街", "tips": "逛杭州历史商业街区体验百年老字号"},
                ],
                "meal_tip": "品尝片儿川和东坡肉等风味，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "孤山", "tips": "打卡湖畔西泠印社与园林胜景"},
                    {"name": "南宋御街", "tips": "漫步南宋古街品读历史建筑与市井烟火"},
                ],
                "meal_tip": "尝片儿川等当地风味，现场按口味自选。",
            },
        ],
        "lodging_area": "凤起路地铁周边",
        "notes": [],
    }
    provisional = assemble_provisional_itinerary(wrong_city_raw_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map(_mc_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert issues == [], issues
    assert _pending_required_rail_issues(finalized, work_msgs) == []
    assert itinerary_cities(finalized, work_msgs)[0] == ["苏州", "杭州", "杭州"]
    day0_titles = [it["title"] for it in finalized["days"][0]["items"] if it["kind"] == "attraction"]
    day12_titles = [
        it["title"] for d in finalized["days"][1:] for it in d["items"] if it["kind"] == "attraction"
    ]
    assert set(day0_titles) == {"拙政园", "寒山寺"}
    assert "西湖" in day12_titles and "西湖" not in day0_titles
    assert all(day["weather"]["source"]["kind"] == "tool" for day in finalized["days"])
    intercity = [row for row in finalized["transport_coverage"] if row["kind"] == "intercity"]
    arrivals = [row for row in finalized["transport_coverage"] if row["kind"] == "arrival"]
    assert len(intercity) == 3 and all(row["status"] == "verified" for row in intercity)
    assert sorted(row["day_index"] for row in arrivals) == [0, 1]
    assert all(row["status"] == "verified" for row in arrivals)
    rail_prov = next(
        a for a in finalized["advisories"]
        if a.get("code") == "budget_line_provenance" and "多城往返高铁二等座" in a.get("item", "")
    )
    assert rail_prov["status"] == "verified"
    assert rail_prov["amount_cny"] == pytest.approx(226.0)
    assert any("苏州1晚" in note and "杭州1晚" in note for note in finalized["unconfirmed"])
    checked = check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked


@pytest.mark.asyncio
async def test_multi_city_3city_3day_one_way_e2e():
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026-11-21至2026-11-23，从上海出发先去苏州，再去杭州，最后去南京，共3天，1名成人，预算3000元，"
        "只安排单程高铁二等座，不返回上海，想去拙政园、西湖和夫子庙。每天只安排2个景点。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_city_weather_turns([
            ("苏州", 31.299379, 120.619585, ["2026-11-21"]),
            ("杭州", 30.274084, 120.155070, ["2026-11-22"]),
            ("南京", 32.060255, 118.796877, ["2026-11-23"]),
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
            "rail_hz_nj",
            "rail__get-tickets",
            {"date": "2026-11-23", "fromStation": "杭州", "toStation": "南京"},
            _rail_ok("2026-11-23", "G7602", "杭州东", "南京南", "07:20", "08:45", "01:25", 117.5),
        ),
        *_diandian_mc_turn(
            "苏州推荐拙政园与平江路（松鼠鳜鱼）；杭州推荐西湖与孤山（片儿川）；南京推荐夫子庙与玄武湖（鸭血粉丝汤）。"
        ),
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None and ctx.stay_cities == ("苏州", "杭州", "南京")
    assert ctx.is_one_way is True

    raw_plan = {
        "days": [
            {
                "sights": [
                    {"name": "拙政园", "tips": "游览苏州古典名园亭台流水景观"},
                    {"name": "平江路", "tips": "漫步水巷石板街体验江南老街氛围"},
                ],
                "meal_tip": "附近品尝松鼠鳜鱼等当地风味，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "西湖", "tips": "沿苏堤南段与湖滨漫步欣赏秋日湖色"},
                    {"name": "孤山", "tips": "探访西泠印社及湖心人文园林景观"},
                ],
                "meal_tip": "尝片儿川等杭帮小吃，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "夫子庙", "tips": "游览秦淮河畔历史建筑与传统街市"},
                    {"name": "玄武湖", "tips": "环湖散步远眺紫金山与明城墙风光"},
                ],
                "meal_tip": "周边尝鸭血粉丝汤等金陵小吃，现场按口味自选。",
            },
        ],
        "lodging_area": "西湖湖滨商圈",
        "notes": [],
    }
    provisional = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map(_mc_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert issues == [], issues
    assert _pending_required_rail_issues(finalized, work_msgs) == []
    rail_legs = [leg for leg in finalized["transport"] if leg["mode"] == "rail"]
    assert len(rail_legs) == 3
    intercity = [row for row in finalized["transport_coverage"] if row["kind"] == "intercity"]
    assert len(intercity) == 3 and all(row["status"] == "verified" for row in intercity)
    rail_prov = next(
        a for a in finalized["advisories"]
        if a.get("code") == "budget_line_provenance" and "多城单程高铁二等座" in a.get("item", "")
    )
    assert rail_prov["status"] == "verified"
    assert rail_prov["amount_cny"] == pytest.approx(270.5)
    assert check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)["valid"] is True


@pytest.mark.asyncio
async def test_multi_city_partial_rail_gap_degrades_cleanly():
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026-11-21至2026-11-23，从上海出发先去苏州玩1天，再去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，想去拙政园和西湖。每天只安排2个景点。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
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
            "rail_hz_sh_fail",
            "rail__get-tickets",
            {"date": "2026-11-23", "fromStation": "杭州", "toStation": "上海"},
            {"ok": False, "tool": "rail__get-tickets", "error": {"code": "TOOL_TIMEOUT"}},
        ),
        *_diandian_mc_turn("苏州推荐拙政园与平江路（松鼠鳜鱼）；杭州推荐西湖、孤山、河坊街与南宋御街（片儿川）。"),
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None and ctx.has_rail_gap is True
    assert ctx.intercity_legs[-1].status == "pending_unavailable"

    raw_plan = {
        "days": [
            {"sights": [{"name": "拙政园", "tips": "游览园林水榭"}, {"name": "平江路", "tips": "漫步江南古街"}], "meal_tip": "尝松鼠鳜鱼，现场按口味自选。"},
            {"sights": [{"name": "西湖", "tips": "沿湖漫步看秋景"}, {"name": "孤山", "tips": "游览西泠印社"}], "meal_tip": "尝片儿川，现场按口味自选。"},
            {"sights": [{"name": "河坊街", "tips": "逛老字号商业街"}, {"name": "南宋御街", "tips": "漫步南宋风貌古街"}], "meal_tip": "尝片儿川，现场按口味自选。"},
        ],
        "lodging_area": "凤起路地铁周边",
        "notes": [],
    }
    provisional = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map(_mc_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    first_out, _ = finalize_output(assembled, work_msgs, render_answer=True)
    patched = apply_manual_transfer_fallback(first_out, work_msgs)
    finalized, issues = finalize_output(patched, work_msgs, render_answer=True)

    assert issues == [], issues
    rail_legs = [leg for leg in finalized["transport"] if leg["mode"] == "rail"]
    assert len(rail_legs) == 3
    assert [leg["status"] for leg in rail_legs] == ["verified", "verified", "pending"]
    assert rail_legs[-1]["fare_cny"] is None
    assert not _EXPLICIT_TRAIN_CODE.search(rail_legs[-1]["summary"])
    assert finalized["budget_estimate"]["unpriced_count"] == 1
    pending_issues = _pending_required_rail_issues(finalized, work_msgs)
    assert len(pending_issues) == 1 and pending_issues[0].startswith("rail_query_pending:")
    assert check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)["valid"] is True


@pytest.mark.asyncio
async def test_multi_city_no_origin_starts_locally_day0_and_chains_day1():
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026-11-21至2026-11-23，先去苏州玩1天，再去杭州玩2天，1名成人，预算2500元，"
        "乘坐高铁二等座，想去拙政园和西湖。每天只安排2个景点。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_city_weather_turns([
            ("苏州", 31.299379, 120.619585, ["2026-11-21"]),
            ("杭州", 30.274084, 120.155070, ["2026-11-22", "2026-11-23"]),
        ]),
        *_tool_turn(
            "rail_sz_hz",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "苏州", "toStation": "杭州"},
            _rail_ok("2026-11-22", "G7385", "苏州", "杭州东", "07:30", "08:50", "01:20", 118.0),
        ),
        *_diandian_mc_turn("苏州推荐拙政园与平江路（松鼠鳜鱼）；杭州推荐西湖、孤山、河坊街与南宋御街（片儿川）。"),
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None and ctx.is_one_way is True
    assert len(ctx.all_rail_legs) == 1 and ctx.all_rail_legs[0].day_index == 1

    raw_plan = {
        "days": [
            {"sights": [{"name": "拙政园", "tips": "游览苏州园林名胜"}, {"name": "平江路", "tips": "漫步历史水巷"}], "meal_tip": "尝松鼠鳜鱼，现场按口味自选。"},
            {"sights": [{"name": "西湖", "tips": "沿湖漫步看秋景"}, {"name": "孤山", "tips": "游览西泠印社"}], "meal_tip": "尝片儿川，现场按口味自选。"},
            {"sights": [{"name": "河坊街", "tips": "逛老字号街区"}, {"name": "南宋御街", "tips": "感受南宋古巷风貌"}], "meal_tip": "尝片儿川，现场按口味自选。"},
        ],
        "lodging_area": "凤起路地铁周边",
        "notes": [],
    }
    provisional = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map(_mc_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert issues == [], issues
    assert _pending_required_rail_issues(finalized, work_msgs) == []
    rail_legs = [leg for leg in finalized["transport"] if leg["mode"] == "rail"]
    assert len(rail_legs) == 1 and rail_legs[0]["day_index"] == 1
    arrivals = [row for row in finalized["transport_coverage"] if row["kind"] == "arrival"]
    assert [row["day_index"] for row in arrivals] == [1]
    assert arrivals[0]["status"] == "verified"
    assert not any(row["kind"] == "departure" for row in finalized["transport_coverage"])
    rail_prov = next(
        a for a in finalized["advisories"]
        if a.get("code") == "budget_line_provenance" and "多城单程高铁二等座" in a.get("item", "")
    )
    assert rail_prov["status"] == "verified"
    assert rail_prov["amount_cny"] == pytest.approx(118.0)
    assert check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)["valid"] is True


def test_one_way_coverage_closure_and_shenyuan_alias():
    from agent.itinerary.routes import _verify_route_coverage
    from agent.itinerary.schedule import required_transport
    from agent.maps.places import place_alias_matches, place_matches
    from agent.schemas import Itinerary

    assert place_matches("沈园", "沈氏园")
    assert place_alias_matches("沈氏园", "沈园")
    assert place_alias_matches("沈园", "沈氏园")

    query = "2026-11-27，从上海去南京单程玩1天，不需要返程，1名成人，想去夫子庙。"
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_tool_turn(
            "rail_sh_nj",
            "rail__get-tickets",
            {"date": "2026-11-27", "fromStation": "上海", "toStation": "南京"},
            _rail_ok("2026-11-27", "G7002", "上海", "南京南", "08:00", "09:10", "01:10", 144.0),
        ),
    ]
    itinerary = Itinerary.model_validate(
        {
            "answer": "单程行程",
            "request_summary": {
                "origin": "上海",
                "destination": "南京",
                "start_date": "2026-11-27",
                "end_date": "2026-11-27",
                "travelers": 1,
                "budget_cny": 800,
                "preferences": [],
            },
            "transport": [
                {
                    "day_index": 0,
                    "mode": "rail",
                    "from_name": "上海站",
                    "to_name": "南京南站",
                    "departure_window": "08:00-09:10",
                    "fare_cny": 144.0,
                    "status": "verified",
                    "summary": "G7002 上海站 -> 南京南站（08:00-09:10，约70分钟），二等座参考票价144元。",
                    "source": {
                        "kind": "tool",
                        "tool": "rail__get-tickets",
                        "evidence_id": "rail_sh_nj",
                        "note": "高铁",
                    },
                }
            ],
            "map_places": [
                {
                    "id": "place-njs",
                    "name": "南京南站",
                    "query_name": "南京南站",
                    "geo": {"lng": 118.7978, "lat": 31.9688},
                    "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_0", "note": "站"},
                },
                {
                    "id": "place-fzm",
                    "name": "夫子庙",
                    "query_name": "夫子庙",
                    "geo": {"lng": 118.7888, "lat": 32.0209},
                    "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_1", "note": "景点"},
                },
            ],
            "days": [
                {
                    "date": "2026-11-27",
                    "items": [
                        {
                            "time_slot": "10:00-12:00",
                            "title": "夫子庙",
                            "kind": "attraction",
                            "place_ids": ["place-fzm"],
                            "tips": "游览夫子庙",
                            "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_1", "note": "景点"},
                        }
                    ],
                }
            ],
        }
    )
    itinerary.transport_coverage = required_transport(itinerary.model_copy(deep=True))
    assert any(
        row.kind == "intercity" and row.from_name == "南京" and row.to_name == "上海"
        for row in itinerary.transport_coverage
    )
    _verify_route_coverage(itinerary, [], [], messages=msgs)
    assert not any(
        row.kind == "intercity" and row.from_name == "南京" and row.to_name == "上海"
        for row in itinerary.transport_coverage
    )


@pytest.mark.asyncio
async def test_prune_excess_walking_replaces_2sight_optional_in_place():
    from agent.itinerary.assembler import prune_excess_walking_optional_sights
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026年11月21日至2026年11月22日，从上海去杭州玩2天，3名成人，总预算5000元，"
        "含往返铁路和1晚住宿。想去西湖和孤山，每天步行不超过4公里。每天只安排2至3个景点。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_city_weather_turns([("杭州", 30.274084, 120.155070, ["2026-11-21", "2026-11-22"])]),
        *_tool_turn(
            "rail_sh_hz",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "杭州"},
            _rail_ok("2026-11-21", "G7501", "上海虹桥", "杭州东", "07:30", "08:30", "01:00", 73.0),
        ),
        *_tool_turn(
            "rail_hz_sh",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "杭州", "toStation": "上海"},
            _rail_ok("2026-11-22", "G7528", "杭州东", "上海虹桥", "17:30", "18:30", "01:00", 73.0),
        ),
    ]
    pts = {
        "杭州东站": ("B023B06422", "杭州东站", "120.212605,30.290846"),
        "杭州东": ("B023B06422", "杭州东站", "120.212605,30.290846"),
        "净慈寺": ("B023B06JCS", "净慈寺", "120.149165,30.228643"),
        "西湖": ("B023B06W7R", "西湖", "120.148935,30.242764"),
        "孤山": ("B023B06GS1", "孤山", "120.143600,30.253500"),
        "河坊街": ("B023B06HF1", "河坊街", "120.171100,30.240800"),
    }
    table: dict[tuple[str, tuple[tuple[str, str], ...]], dict] = {}
    for addr, (pid, name, loc) in pts.items():
        table[("data__amap_geocode", tuple(sorted({"address": addr, "city": "杭州"}.items())))] = {
            "ok": True,
            "tool": "data__amap_geocode",
            "data": [{"id": pid, "name": name, "formatted_address": f"杭州市{name}", "location": loc, "level": "兴趣点", "type": "交通设施服务;火车站;火车站" if "站" in name else "风景名胜;风景名胜;国家级景点"}],
            "meta": {"provider_id": "amap_web"},
        }
    routes_cfg = [
        ("120.212605,30.290846", "120.149165,30.228643", 4405, 13132, 2564),
        ("120.149165,30.228643", "120.148935,30.242764", 3973, 6700, 2375),
        ("120.143600,30.253500", "120.171100,30.240800", 1200, 4200, 500),
        ("120.171100,30.240800", "120.212605,30.290846", 2000, 9500, 400),
    ]
    for orig, dest, dur, dist, walk_m in routes_cfg:
        r_args = {"origin": orig, "destination": dest, "mode": "transit", "city": "杭州"}
        table[("data__amap_route", tuple(sorted((k, _norm_arg(k, v)) for k, v in r_args.items())))] = {
            "ok": True,
            "tool": "data__amap_route",
            "data": {"mode": "transit", "routes": [{"duration_s": str(dur), "distance_m": str(dist), "walking_distance_m": str(walk_m), "fare_cny": "3.0", "segments": [{"buslines": [{"name": "地铁1号线", "departure_stop": "A", "arrival_stop": "B"}]}], "geometry": f"{orig};{dest}"}]},
            "meta": {"provider_id": "amap_web"},
        }
    itinerary_dict = {
        "answer": "",
        "request_summary": {"origin": "上海", "destination": "杭州", "start_date": "2026-11-21", "end_date": "2026-11-22", "travelers": 3, "budget_cny": 5000, "preferences": []},
        "transport": [
            {"day_index": 0, "mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站", "departure_window": "07:30-08:30", "fare_cny": 73.0, "status": "verified", "summary": "G7501", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_sh_hz", "note": "12306"}},
            {"day_index": 1, "mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站", "departure_window": "17:30-18:30", "fare_cny": 73.0, "status": "verified", "summary": "G7528", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_hz_sh", "note": "12306"}},
        ],
        "days": [
            {
                "date": "2026-11-21",
                "items": [
                    {"time_slot": "09:30-11:30", "title": "净慈寺", "kind": "attraction", "place_ids": [], "tips": "参观古刹", "source": {"kind": "inference", "tool": None, "note": "建议"}},
                    {"time_slot": "13:30-16:00", "title": "西湖", "kind": "attraction", "place_ids": [], "tips": "漫步西湖", "source": {"kind": "inference", "tool": None, "note": "建议"}},
                ],
            },
            {
                "date": "2026-11-22",
                "items": [
                    {"time_slot": "09:00-11:00", "title": "孤山", "kind": "attraction", "place_ids": [], "tips": "游览孤山", "source": {"kind": "inference", "tool": None, "note": "建议"}},
                    {"time_slot": "13:30-15:30", "title": "河坊街", "kind": "attraction", "place_ids": [], "tips": "逛老街", "source": {"kind": "inference", "tool": None, "note": "建议"}},
                ],
            },
        ],
    }
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(itinerary_dict, work_msgs, _replay_map(table))
    updated, changed = prune_excess_walking_optional_sights(
        mapped, query=query, messages=work_msgs
    )
    assert changed is True
    day0_titles = [it["title"] for it in updated["days"][0]["items"]]
    assert day0_titles == ["断桥", "西湖"]
    assert updated["days"][0]["items"][0]["place_ids"] == []


@pytest.mark.asyncio
async def test_multi_city_walking_limit_assembly_and_city_aware_pruning_e2e():
    from agent.itinerary.assembler import (
        build_city_aware_walking_coverage,
        extract_guide_candidate_sights,
        prune_excess_walking_optional_sights,
    )
    from agent.maps.enrichment import complete_map_evidence
    from agent.schemas import Itinerary

    query = (
        "2026-11-21至2026-11-22，从上海出发先去苏州玩1天，再去杭州玩1天，1名成人，预算2500元，"
        "往返高铁二等座，想去拙政园和西湖，每天步行不超过4公里。每天只安排2个景点。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_city_weather_turns([
            ("苏州", 31.299379, 120.619585, ["2026-11-21"]),
            ("杭州", 30.274084, 120.155070, ["2026-11-22"]),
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
            {"date": "2026-11-22", "fromStation": "杭州", "toStation": "上海"},
            _rail_ok("2026-11-22", "G7528", "杭州东", "上海虹桥", "18:00", "18:53", "00:53", 73.0),
        ),
        *_diandian_mc_turn(
            "第1天 苏州：推荐游览拙政园、寒山寺、平江路，品尝松鼠鳜鱼。\n"
            "第2天 杭州：推荐西湖、三潭印月、灵隐飞来峰、河坊街，尝片儿川。"
        ),
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None and ctx.is_multi_city
    assert ctx.walking_limit_m == 4000.0
    hz_cands = extract_guide_candidate_sights(msgs, ctx, target_city="杭州")
    assert "三潭印月" not in hz_cands
    assert "灵隐飞来峰" not in hz_cands

    raw_plan = {
        "days": [
            {
                "sights": [
                    {"name": "拙政园", "tips": "清晨入园赏江南园林假山池水，建议提前公众号预约。"},
                    {"name": "寒山寺", "tips": "探访古刹听钟声碑廊，感受唐诗意境与水乡禅意。"},
                ],
                "meal_tip": "拙政园附近尝苏式汤面与松鼠鳜鱼，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "西湖", "tips": "沿湖漫步乘船赏湖光山色，平地缓行不登高。"},
                    {"name": "河坊街", "tips": "逛清河坊古街体验非遗手作与传统市井风情。"},
                ],
                "meal_tip": "河坊街附近尝片儿川与定胜糕，现场按口味自选。",
            },
        ],
        "lodging_area": "观前街周边",
        "notes": ["热门景点建议提前预约。"],
    }
    provisional = assemble_provisional_itinerary(raw_plan, ctx, msgs)

    # Override Suzhou Day-0 route 拙政园 -> 寒山寺 to have high walking distance (3900m + 500m > 4000m)
    # so we verify city-aware walking coverage and in-place replacement on the NON-FINAL city (Suzhou).
    table = _mc_map_table()
    sz_station_to_zzy = {"origin": "120.610700,31.329600", "destination": "120.629000,31.324000", "mode": "transit", "city": "苏州"}
    zzy_to_hss = {"origin": "120.629000,31.324000", "destination": "120.568000,31.313000", "mode": "transit", "city": "苏州"}
    table[("data__amap_route", tuple(sorted((k, _norm_arg(k, v)) for k, v in sz_station_to_zzy.items())))] = {
        "ok": True,
        "tool": "data__amap_route",
        "data": {"mode": "transit", "routes": [{"duration_s": "1200", "distance_m": "3200", "walking_distance_m": "600", "fare_cny": "2.0", "segments": [{"buslines": [{"name": "地铁4号线", "departure_stop": "苏州站", "arrival_stop": "北寺塔"}]}], "geometry": "120.610700,31.329600;120.629000,31.324000"}]},
        "meta": {"provider_id": "amap_web"},
    }
    table[("data__amap_route", tuple(sorted((k, _norm_arg(k, v)) for k, v in zzy_to_hss.items())))] = {
        "ok": True,
        "tool": "data__amap_route",
        "data": {"mode": "transit", "routes": [{"duration_s": "3200", "distance_m": "9800", "walking_distance_m": "3800", "fare_cny": "3.0", "segments": [{"buslines": [{"name": "公交游1线", "departure_stop": "拙政园", "arrival_stop": "寒山寺"}]}], "geometry": "120.629000,31.324000;120.568000,31.313000"}]},
        "meta": {"provider_id": "amap_web"},
    }

    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map(table))
    covs = build_city_aware_walking_coverage(
        Itinerary.model_validate(mapped), work_msgs, limit_m=4000.0
    )
    assert covs[0].status == "exceeded" and covs[0].known_distance_m == 4400

    pruned, did_prune = prune_excess_walking_optional_sights(
        mapped, query=query, messages=work_msgs
    )
    assert did_prune is True
    day0_sights = [it["title"] for it in pruned["days"][0]["items"] if it["kind"] == "attraction"]
    assert "拙政园" in day0_sights
    assert "寒山寺" not in day0_sights
    assert "平江路" in day0_sights

    remapped = await complete_map_evidence(pruned, work_msgs, _replay_map(table))
    assembled = finalize_assembled_itinerary(remapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)
    assert "constraint_exceeded: walking_limit" not in issues
    assert check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)["valid"] is True


@pytest.mark.asyncio
async def test_same_day_transfer_chaining_and_layover_window_degradation_e2e():
    from agent.maps.enrichment import complete_map_evidence

    today = date(2026, 11, 20)
    nl_query = (
        "2026-11-21至2026-11-21，从上海出发经苏州中转去南京一日游，1名成人，预算1200元，"
        "往返高铁二等座，想去夫子庙和玄武湖。每天只安排2个景点。"
    )
    slots = parse_intent(nl_query, today=today)
    assert slots["origin"] == "上海"
    assert slots["destination"] == "南京"
    assert slots["route_stops"] == [{"name": "苏州", "kind": "中转"}]
    assert "city_segments" not in slots
    plan = rule_plan(nl_query, slots, {"geo", "search", "rail", "weather", "route"})
    assert plan is not None
    rail_goal = next(s.goal for s in plan.steps if s.capability == "rail")
    assert "上海→苏州→南京→上海" in rail_goal
    assert planned_rail_waypoints([{"role": "user", "name": "user_request", "content": nl_query}]) == ["苏州"]
    assert missing_requested_places(nl_query, {"request_summary": {"destination": "南京"}, "days": []}) == ["夫子庙", "玄武湖"]

    base_msgs = [
        {"role": "user", "name": "user_request", "content": nl_query},
        *_city_weather_turns([("南京", 32.060255, 118.796877, ["2026-11-21"])]),
        *_tool_turn(
            "rail_sh_sz",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "苏州"},
            _rail_ok("2026-11-21", "G7002", "上海虹桥", "苏州", "07:10", "07:35", "00:25", 35.0),
        ),
        *_tool_turn(
            "rail_sz_nj",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "苏州", "toStation": "南京"},
            _rail_ok("2026-11-21", "G7008", "苏州", "南京南", "08:00", "09:10", "01:10", 99.0),
        ),
        *_tool_turn(
            "rail_nj_sh",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "南京", "toStation": "上海"},
            _rail_ok("2026-11-21", "G7029", "南京南", "上海虹桥", "18:30", "19:40", "01:10", 134.0),
        ),
        *_diandian_mc_turn("南京一日游推荐夫子庙与玄武湖，品尝鸭血粉丝汤。"),
    ]
    ctx = supports_deterministic_assembly(nl_query, base_msgs)
    assert ctx is not None and not ctx.is_multi_city
    assert len(ctx.all_rail_legs) == 3
    assert [(leg.direction, leg.from_city, leg.to_city, leg.status) for leg in ctx.all_rail_legs] == [
        ("outbound", "上海", "苏州", "verified"),
        ("transfer", "苏州", "南京", "verified"),
        ("returning", "南京", "上海", "verified"),
    ]
    assert ctx.outbound is not None and ctx.outbound.train_code == "G7008"

    raw_plan = {
        "sights": [
            {"name": "夫子庙", "tips": "漫步秦淮河畔历史街区，体验金陵古韵与传统科举文化。"},
            {"name": "玄武湖", "tips": "环湖游览五洲胜景，远眺明城墙与紫金山。"},
        ],
        "meal_tip": "夫子庙附近品尝鸭血粉丝汤与盐水鸭，现场按口味自选。",
        "notes": ["景区开放时段出行前复核。"],
    }
    provisional = assemble_provisional_itinerary(raw_plan, ctx, base_msgs)
    work_msgs = deepcopy(base_msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map(_mc_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=nl_query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert issues == [], issues
    assert _pending_required_rail_issues(finalized, work_msgs) == []
    arrivals = [row for row in finalized["transport_coverage"] if row["kind"] == "arrival"]
    assert len(arrivals) == 1
    assert arrivals[0]["from_name"] == "南京南站" and arrivals[0]["status"] == "verified"
    assert check_itinerary(finalized, query=nl_query, messages=work_msgs, require_experience=True)["valid"] is True

    # Now test layover window violation: leg 2 departs at 07:45 (only 10m after 07:35 arrival < 20m same-station min)
    tight_msgs = [
        {"role": "user", "name": "user_request", "content": nl_query},
        *_city_weather_turns([("南京", 32.060255, 118.796877, ["2026-11-21"])]),
        *_tool_turn(
            "rail_sh_sz",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "苏州"},
            _rail_ok("2026-11-21", "G7002", "上海虹桥", "苏州", "07:10", "07:35", "00:25", 35.0),
        ),
        *_tool_turn(
            "rail_sz_nj_tight",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "苏州", "toStation": "南京"},
            _rail_ok("2026-11-21", "G7004", "苏州", "南京南", "07:45", "08:55", "01:10", 99.0),
        ),
        *_tool_turn(
            "rail_nj_sh",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "南京", "toStation": "上海"},
            _rail_ok("2026-11-21", "G7029", "南京南", "上海虹桥", "18:30", "19:40", "01:10", 134.0),
        ),
        *_diandian_mc_turn("南京一日游推荐夫子庙与玄武湖。"),
    ]
    tight_ctx = supports_deterministic_assembly(nl_query, tight_msgs)
    assert tight_ctx is not None
    assert [(leg.direction, leg.status) for leg in tight_ctx.all_rail_legs] == [
        ("outbound", "verified"),
        ("transfer", "pending_no_direct"),
        ("returning", "verified"),
    ]
    assert "满足换乘时间窗" in tight_ctx.all_rail_legs[1].reason
    tight_prov = assemble_provisional_itinerary(raw_plan, tight_ctx, tight_msgs)
    assert any("中转（苏州→南京）铁路待确认" in note for note in tight_prov["unconfirmed"])


def test_extract_requested_lodging_and_default_walking_anchor():
    from agent.itinerary.assembler import extract_requested_lodging
    from agent.itinerary.city_catalog import default_lodging_poi

    assert extract_requested_lodging("2026-11-21至2026-11-22，杭州2日游，入住杭州华侨饭店") == "杭州华侨饭店"
    assert extract_requested_lodging("想去杭州玩两天，酒店选西湖国宾馆") == "西湖国宾馆"
    assert extract_requested_lodging("去苏州玩两天，下榻苏州南园宾馆") == "苏州南园宾馆"
    assert extract_requested_lodging("去杭州玩2天，入住高档酒店，住宿1晚，预订酒店") is None

    mc_query = "2026-11-21至2026-11-23，先去苏州玩1天住苏州南园宾馆，再去杭州玩2天入住杭州华侨饭店。"
    assert extract_requested_lodging(mc_query, target_city="苏州", stay_cities=("苏州", "杭州")) == "苏州南园宾馆"
    assert extract_requested_lodging(mc_query, target_city="杭州", stay_cities=("苏州", "杭州")) == "杭州华侨饭店"
    assert default_lodging_poi("杭州") == "杭州西湖国宾馆"
    assert default_lodging_poi("苏州") == "苏州南园宾馆"


def _hangzhou_2d_with_hotel_messages(query: str) -> tuple[list[dict], dict]:
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_city_weather_turns([("杭州", 30.274084, 120.155070, ["2026-11-21", "2026-11-22"])]),
        *_tool_turn(
            "rail_sh_hz",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "杭州"},
            _rail_ok("2026-11-21", "G7505", "上海虹桥", "杭州东", "08:30", "09:20", "00:50", 73.0),
        ),
        *_tool_turn(
            "rail_hz_sh",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "杭州", "toStation": "上海"},
            _rail_ok("2026-11-22", "G7528", "杭州东", "上海虹桥", "17:30", "18:20", "00:50", 73.0),
        ),
        *_diandian_mc_turn("杭州推荐西湖、孤山、河坊街与南宋御街，尝片儿川与定胜糕。"),
    ]
    pts = {
        "杭州东站": ("B023B06422", "杭州东站", "120.213100,30.291000", "交通设施服务;火车站;火车站"),
        "杭州东": ("B023B06422", "杭州东站", "120.213100,30.291000", "交通设施服务;火车站;火车站"),
        "西湖": ("B023B06W7R", "西湖", "120.148935,30.242764", "风景名胜;风景名胜;国家级景点"),
        "河坊街": ("B023B05827", "河坊街", "120.168670,30.239890", "风景名胜;风景名胜;省级景点"),
        "孤山": ("B0FFG7H1K1", "孤山", "120.145630,30.251200", "风景名胜;风景名胜;公园"),
        "南宋御街": ("B0FFG8Q111", "南宋御街", "120.171200,30.242500", "风景名胜;风景名胜;街区"),
        "杭州华侨饭店": ("B023B0HOTEL", "杭州华侨饭店", "120.158500,30.256200", "住宿服务;宾馆酒店;五星级宾馆"),
        "杭州西湖国宾馆": ("B023B09IGU", "杭州西湖国宾馆", "120.133672,30.235031", "住宿服务;宾馆酒店;宾馆酒店"),
    }
    table: dict[tuple[str, tuple[tuple[str, str], ...]], dict] = {}
    for addr, (pid, name, loc, poi_type) in pts.items():
        table[("data__amap_geocode", tuple(sorted({"address": addr, "city": "杭州"}.items())))] = {
            "ok": True,
            "tool": "data__amap_geocode",
            "data": [{"id": pid, "name": name, "formatted_address": f"杭州市{name}", "location": loc, "level": "兴趣点", "type": poi_type}],
            "meta": {"provider_id": "amap_web"},
        }
    unique_locs = list({loc: name for _, name, loc, _ in pts.values()}.items())
    for loc1, name1 in unique_locs:
        for loc2, name2 in unique_locs:
            if loc1 == loc2:
                continue
            lng1, lat1 = map(float, loc1.split(","))
            lng2, lat2 = map(float, loc2.split(","))
            lat_mid = math.radians((lat1 + lat2) / 2)
            direct_km = math.hypot((lng1 - lng2) * math.cos(lat_mid), lat1 - lat2) * 111.2
            mode = "walking" if _nearby(loc1, loc2) else "transit"
            if mode == "walking":
                walk_dist = max(800, round(direct_km * 1200))
                entry = {
                    "duration_s": "900",
                    "distance_m": str(walk_dist),
                    "steps": [{"instruction": f"步行至{name2}", "distance_m": str(walk_dist), "duration_s": "900"}],
                    "geometry": f"{loc1};{loc2}",
                }
            else:
                transit_dist = max(3500, round(direct_km * 1350))
                entry = {
                    "duration_s": "1200",
                    "distance_m": str(transit_dist),
                    "walking_distance_m": "350",
                    "fare_cny": "3.0",
                    "segments": [{"buslines": [{"name": "地铁1号线", "departure_stop": name1, "arrival_stop": name2}]}],
                    "geometry": f"{loc1};{loc2}",
                }
            r_args = {"origin": loc1, "destination": loc2, "mode": mode, "city": "杭州"}
            table[("data__amap_route", tuple(sorted((k, _norm_arg(k, v)) for k, v in r_args.items())))] = {
                "ok": True,
                "tool": "data__amap_route",
                "data": {"mode": mode, "routes": [entry]},
                "meta": {"provider_id": "amap_web"},
            }
    return msgs, table


@pytest.mark.asyncio
async def test_lodging_anchor_binding_and_cross_day_walking_closure_e2e():
    from agent.integrations.hotels import destination_anchor
    from agent.itinerary.disclosures import is_disclosed_issue
    from agent.itinerary.walking import build_daily_walking_coverage
    from agent.maps.enrichment import complete_map_evidence
    from agent.schemas import Itinerary

    raw_plan = {
        "days": [
            {
                "sights": [
                    {"name": "西湖", "tips": "沿湖漫步欣赏湖光山色。"},
                    {"name": "河坊街", "tips": "游览历史商业街区。"},
                ],
                "meal_tip": "在河坊街尝片儿川，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "孤山", "tips": "游览孤山与西泠印社。"},
                    {"name": "南宋御街", "tips": "漫步南宋御街老字号。"},
                ],
                "meal_tip": "尝定胜糕与杭帮小菜，现场按口味自选。",
            },
        ],
        "lodging_area": "凤起路湖滨商圈",
        "notes": [],
    }

    # Sub-case A: explicit user hotel ("入住杭州华侨饭店") with daily walking cap.
    explicit_query = (
        "2026年11月21日至2026年11月22日，从上海去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，入住杭州华侨饭店，想去西湖、河坊街、孤山、南宋御街，每天步行不超过5公里。"
    )
    msgs_a, table_a = _hangzhou_2d_with_hotel_messages(explicit_query)
    ctx_a = supports_deterministic_assembly(explicit_query, msgs_a)
    assert ctx_a is not None
    prov_a = assemble_provisional_itinerary(raw_plan, ctx_a, msgs_a)
    assert prov_a["days"][0]["items"][-1]["kind"] == "stay"
    assert prov_a["days"][0]["items"][-1]["title"] == "晚餐与返回杭州华侨饭店"

    work_a = deepcopy(msgs_a)
    mapped_a = await complete_map_evidence(prov_a, work_a, _replay_map(table_a))
    assembled_a = finalize_assembled_itinerary(mapped_a, query=explicit_query, messages=work_a)
    finalized_a, issues_a = finalize_output(assembled_a, work_a, render_answer=True)

    non_disclosed_a = [issue for issue in issues_a if not is_disclosed_issue(issue, finalized_a)]
    assert non_disclosed_a == [], non_disclosed_a
    assert not any(issue.startswith(("schedule_conflict:", "constraint_exceeded:")) for issue in issues_a)
    stay_d0 = finalized_a["days"][0]["items"][-1]
    assert stay_d0["kind"] == "stay" and stay_d0["title"] == "晚餐与返回杭州华侨饭店"
    assert stay_d0["place_ids"] and stay_d0["geo"] is not None
    assert not any(it["kind"] == "stay" for it in finalized_a["days"][1]["items"])

    assert any(
        leg.get("day_index") == 0
        and leg.get("from_name") == "河坊街"
        and leg.get("to_name") == "杭州华侨饭店"
        and leg.get("status") == "verified"
        for leg in finalized_a["transport"]
    )
    assert any(
        leg.get("day_index") == 1
        and leg.get("from_name") == "杭州华侨饭店"
        and leg.get("to_name") == "孤山"
        and leg.get("status") == "verified"
        for leg in finalized_a["transport"]
    )

    covs_a = build_daily_walking_coverage(Itinerary.model_validate(finalized_a), work_a, limit_m=5000.0)
    assert len(covs_a) == 2
    assert any(
        seg.scope == "transfer"
        and seg.status == "verified"
        and seg.from_name == "河坊街"
        and seg.to_name == "杭州华侨饭店"
        for seg in covs_a[0].segments
    )
    assert any(
        seg.scope == "transfer"
        and seg.status == "verified"
        and seg.from_name == "杭州华侨饭店"
        and seg.to_name == "孤山"
        for seg in covs_a[1].segments
    )
    assert all(
        "住宿地点" not in (seg.reason or "")
        and "每日步行起点" not in (seg.reason or "")
        and "每日步行终点" not in (seg.reason or "")
        and "没有对应的已选路线证据" not in (seg.reason or "")
        for cov in covs_a
        for seg in cov.segments
    )
    assert (destination_anchor(finalized_a) or {}).get("name") == "杭州华侨饭店"
    assert check_itinerary(finalized_a, query=explicit_query, messages=work_a, require_experience=True)["valid"] is True

    # Sub-case B: no explicit hotel in query, even WITH walking limit -> never inject
    # catalog default hotels (e.g. 杭州西湖国宾馆) as stay items or route anchors.
    inferred_query = (
        "2026年11月21日至2026年11月22日，从上海去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，含1晚住宿，想去西湖、河坊街、孤山、南宋御街，每天步行不超过5公里。"
    )
    msgs_b, table_b = _hangzhou_2d_with_hotel_messages(inferred_query)
    ctx_b = supports_deterministic_assembly(inferred_query, msgs_b)
    assert ctx_b is not None
    prov_b = assemble_provisional_itinerary(raw_plan, ctx_b, msgs_b)
    assert prov_b["days"][0]["items"][-1]["kind"] == "attraction"

    work_b = deepcopy(msgs_b)
    mapped_b = await complete_map_evidence(prov_b, work_b, _replay_map(table_b))
    assembled_b = finalize_assembled_itinerary(mapped_b, query=inferred_query, messages=work_b)
    finalized_b, issues_b = finalize_output(assembled_b, work_b, render_answer=True)

    assert not any(issue.startswith(("schedule_conflict:", "constraint_exceeded:")) for issue in issues_b), issues_b
    assert not any(it.get("kind") == "stay" for d in finalized_b["days"] for it in d["items"])
    assert (destination_anchor(finalized_b) or {}).get("name") not in {"杭州西湖国宾馆", "杭州君悦酒店"}
    assert not any(
        "杭州西湖国宾馆" in str(leg.get("from_name") or "")
        or "杭州西湖国宾馆" in str(leg.get("to_name") or "")
        for leg in finalized_b["transport"]
    )
    assert any(
        "住宿酒店尚未预订" in note or "未指定具体酒店" in note or "住宿暂按区域建议" in note
        for note in finalized_b.get("unconfirmed") or []
    )
    assert check_itinerary(finalized_b, query=inferred_query, messages=work_b, require_experience=True)["valid"] is True


@pytest.mark.asyncio
async def test_unlocated_explicit_lodging_drops_cleanly_without_breaking_routes():
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026年11月21日至2026年11月22日，从上海去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，入住不存在的无名客栈，想去西湖、河坊街、孤山、南宋御街。"
    )
    msgs, table = _hangzhou_2d_with_hotel_messages(query)
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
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
                    {"name": "孤山", "tips": "游览孤山风景名胜。"},
                    {"name": "南宋御街", "tips": "逛老字号街区。"},
                ],
                "meal_tip": "尝定胜糕，现场按口味自选。",
            },
        ],
        "lodging_area": "凤起路附近",
        "notes": [],
    }
    prov = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    assert prov["days"][0]["items"][-1]["kind"] == "stay"

    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(prov, work_msgs, _replay_map(table))
    assert not any(it.get("kind") == "stay" for it in mapped["days"][0]["items"])
    assert not any("不存在的无名客栈" in note for note in mapped.get("unconfirmed") or [])
    assert not any(
        "不存在的无名客栈" in (row.get("from_name", ""), row.get("to_name", ""))
        for row in mapped.get("transport_coverage") or []
    )
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)
    assert issues == [], issues
    assert check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)["valid"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("arr_time", "duration"), [("12:40", "01:15"), ("13:35", "02:10")])
async def test_same_day_transfer_midday_arrival_schedules_lunch_without_missing_meal(
    arr_time: str, duration: str
):
    from agent.maps.enrichment import complete_map_evidence

    nl_query = (
        "2026-11-21至2026-11-21，从上海出发经苏州中转去南京一日游，1名成人，预算1200元，"
        "往返高铁二等座，想去夫子庙和玄武湖。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": nl_query},
        *_city_weather_turns([("南京", 32.060255, 118.796877, ["2026-11-21"])]),
        *_tool_turn(
            "rail_sh_sz",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "苏州"},
            _rail_ok("2026-11-21", "G7006", "上海虹桥", "苏州", "10:15", "10:45", "00:30", 35.0),
        ),
        *_tool_turn(
            "rail_sz_nj",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "苏州", "toStation": "南京"},
            _rail_ok("2026-11-21", "G7010", "苏州", "南京南", "11:25", arr_time, duration, 99.0),
        ),
        *_tool_turn(
            "rail_nj_sh",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "南京", "toStation": "上海"},
            _rail_ok("2026-11-21", "G7031", "南京南", "上海虹桥", "19:30", "20:40", "01:10", 134.0),
        ),
        *_diandian_mc_turn("南京一日游推荐夫子庙与玄武湖，品尝鸭血粉丝汤。"),
    ]
    ctx = supports_deterministic_assembly(nl_query, msgs)
    assert ctx is not None
    raw_plan = {
        "sights": [
            {"name": "夫子庙", "tips": "漫步秦淮河畔历史街区，体验金陵古韵。"},
            {"name": "玄武湖", "tips": "环湖游览五洲胜景。"},
        ],
        "meal_tip": "夫子庙附近品尝鸭血粉丝汤与盐水鸭，现场按口味自选。",
        "notes": [],
    }
    provisional = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map(_mc_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=nl_query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert issues == [], issues
    assert any(
        leg["mode"] == "rail" and leg["status"] == "verified" and "G7010" in leg["summary"]
        for leg in finalized["transport"]
    )
    meals = [it for it in finalized["days"][0]["items"] if it["kind"] == "meal"]
    assert len(meals) == 1
    start_str, end_str = meals[0]["time_slot"].split("-")
    start_m = int(start_str[:2]) * 60 + int(start_str[3:])
    end_m = int(end_str[:2]) * 60 + int(end_str[3:])
    assert start_m > 13 * 60 and end_m <= 15 * 60
    assert end_m - start_m >= 45
    assert check_itinerary(finalized, query=nl_query, messages=work_msgs, require_experience=True)["valid"] is True


def _mc_cross_day_hotel_table() -> dict[tuple[str, tuple[tuple[str, str], ...]], dict]:
    table = _mc_map_table()
    extra_by_city = {
        "苏州": {
            "苏州南站": ("B020004SZN", "苏州南站", "120.665000,31.115000", "交通设施服务;火车站;火车站"),
            "苏州南": ("B020004SZN", "苏州南站", "120.665000,31.115000", "交通设施服务;火车站;火车站"),
            "苏州南园宾馆": ("B020001RSE", "苏州南园宾馆", "120.631305,31.297457", "住宿服务;宾馆酒店;五星级宾馆"),
        },
        "杭州": {
            "杭州西站": ("B023B06HZX", "杭州西站", "119.991000,30.295000", "交通设施服务;火车站;火车站"),
            "杭州西": ("B023B06HZX", "杭州西站", "119.991000,30.295000", "交通设施服务;火车站;火车站"),
        },
    }
    base_by_city = {
        "苏州": {
            "苏州站": ("B020004SZS", "苏州站", "120.610700,31.329600"),
            "拙政园": ("B020004ZZY", "拙政园", "120.629000,31.324000"),
            "寒山寺": ("B020004HSS", "寒山寺", "120.568000,31.313000"),
            "平江路": ("B020004PJL", "平江路", "120.631000,31.318000"),
            "苏州南站": ("B020004SZN", "苏州南站", "120.665000,31.115000"),
            "苏州南园宾馆": ("B020001RSE", "苏州南园宾馆", "120.631305,31.297457"),
        },
        "杭州": {
            "杭州东站": ("B023B06422", "杭州东站", "120.213100,30.291000"),
            "杭州西站": ("B023B06HZX", "杭州西站", "119.991000,30.295000"),
            "西湖": ("B023B06W7R", "西湖", "120.148935,30.242764"),
            "孤山": ("B023B06GS1", "孤山", "120.143600,30.253500"),
            "河坊街": ("B023B06HF1", "河坊街", "120.171100,30.240800"),
        },
    }
    for city, entries in extra_by_city.items():
        for address, (poi_id, name, loc, poi_type) in entries.items():
            table[("data__amap_geocode", tuple(sorted({"address": address, "city": city}.items())))] = {
                "ok": True,
                "tool": "data__amap_geocode",
                "data": [{
                    "id": poi_id, "name": name, "formatted_address": f"{city}市{name}",
                    "location": loc, "level": "兴趣点", "type": poi_type,
                }],
                "meta": {"provider_id": "amap_web"},
            }
        unique_pts = list({loc: name for _k, (_pid, name, loc) in base_by_city[city].items()}.items())
        for loc1, name1 in unique_pts:
            for loc2, name2 in unique_pts:
                if loc1 == loc2:
                    continue
                mode = "walking" if _nearby(loc1, loc2) else "transit"
                lng1, lat1 = map(float, loc1.split(","))
                lng2, lat2 = map(float, loc2.split(","))
                lat_mid = math.radians((lat1 + lat2) / 2)
                direct_km = math.hypot((lng1 - lng2) * math.cos(lat_mid), lat1 - lat2) * 111.2
                if mode == "walking":
                    dist_m = max(1200, round(direct_km * 1200))
                    entry = {
                        "duration_s": "900",
                        "distance_m": str(dist_m),
                        "steps": [{"instruction": f"沿路步行至{name2}", "distance_m": str(dist_m), "duration_s": "900"}],
                        "geometry": f"{loc1};{loc2}",
                    }
                else:
                    dist_m = max(9200, round(direct_km * 1300))
                    entry = {
                        "duration_s": "1400",
                        "distance_m": str(dist_m),
                        "walking_distance_m": "350",
                        "fare_cny": "3.0",
                        "segments": [{"buslines": [{"name": "地铁2号线", "departure_stop": name1, "arrival_stop": name2}]}],
                        "geometry": f"{loc1};{loc2}",
                    }
                r_args = {"origin": loc1, "destination": loc2, "mode": mode, "city": city}
                table[("data__amap_route", tuple(sorted((k, _norm_arg(k, v)) for k, v in r_args.items())))] = {
                    "ok": True,
                    "tool": "data__amap_route",
                    "data": {"mode": mode, "routes": [entry]},
                    "meta": {"provider_id": "amap_web"},
                }
    return table


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_hotel", [True, False])
async def test_multicity_overnight_lodging_and_unified_walking_coverage_e2e(
    explicit_hotel: bool,
):
    from agent.itinerary.walking import build_daily_walking_coverage
    from agent.maps.enrichment import complete_map_evidence
    from agent.schemas import DailyWalkingCoverage, Itinerary

    stay_clause = "住苏州南园宾馆" if explicit_hotel else "含1晚住宿"
    query = (
        f"2026-11-21至2026-11-22，从上海出发先去苏州玩1天（{stay_clause}），再去杭州玩1天，"
        "1名成人，预算3000元，往返高铁二等座，想去拙政园、平江路、西湖和河坊街，每天步行不超过5公里。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_city_weather_turns([
            ("苏州", 31.299379, 120.619585, ["2026-11-21"]),
            ("杭州", 30.274084, 120.155070, ["2026-11-22"]),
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
            _rail_ok("2026-11-22", "G7385", "苏州南", "杭州西", "08:00", "09:10", "01:10", 118.0),
        ),
        *_tool_turn(
            "rail_hz_sh",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "杭州", "toStation": "上海"},
            _rail_ok("2026-11-22", "G7528", "杭州东", "上海虹桥", "18:30", "19:23", "00:53", 73.0),
        ),
        *_diandian_mc_turn(
            "第1天 苏州：游览拙政园与平江路。\n第2天 杭州：游览西湖与河坊街。"
        ),
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None and ctx.is_multi_city
    raw_plan = {
        "days": [
            {
                "sights": [
                    {"name": "拙政园", "tips": "游览江南名园。"},
                    {"name": "平江路", "tips": "漫步历史文化街区。"},
                ],
                "meal_tip": "尝苏帮面点，现场自选。",
            },
            {
                "sights": [
                    {"name": "西湖", "tips": "沿湖漫步平地游览。"},
                    {"name": "河坊街", "tips": "逛老街历史商圈。"},
                ],
                "meal_tip": "尝片儿川，现场自选。",
            },
        ],
        "lodging_area": "南园片区",
        "notes": [],
    }
    prov = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(prov, work_msgs, _replay_map(_mc_cross_day_hotel_table()))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert not any(issue.startswith(("schedule_conflict:", "constraint_exceeded:")) for issue in issues), issues
    if not explicit_hotel:
        assert not any(it.get("kind") == "stay" for d in finalized["days"] for it in d["items"])
        assert not any(
            "苏州南园宾馆" in str(leg.get("from_name") or "")
            or "苏州南园宾馆" in str(leg.get("to_name") or "")
            for leg in finalized["transport"]
        )
        assert any(
            "住宿酒店尚未预订" in note or "未指定具体酒店" in note or "住宿暂按区域建议" in note
            for note in finalized.get("unconfirmed") or []
        )
        assert check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)["valid"] is True
        return

    stay_d0 = finalized["days"][0]["items"][-1]
    assert stay_d0["kind"] == "stay" and stay_d0["title"] == "晚餐与返回苏州南园宾馆"
    assert stay_d0["place_ids"] and stay_d0["geo"] is not None

    assert any(
        leg.get("day_index") == 0
        and leg.get("from_name") == "平江路"
        and leg.get("to_name") == "苏州南园宾馆"
        and leg.get("status") == "verified"
        for leg in finalized["transport"]
    )
    dep_legs = [
        leg
        for leg in finalized["transport"]
        if leg.get("day_index") == 1
        and leg.get("from_name") == "苏州南园宾馆"
        and leg.get("to_name") == "苏州南站"
        and leg.get("status") == "verified"
    ]
    assert len(dep_legs) == 1
    dep_ev_id = dep_legs[0]["source"]["evidence_id"]
    dep_call = next(
        call
        for msg in work_msgs
        if msg.get("role") == "assistant"
        for call in msg.get("tool_calls") or []
        if call.get("id") == dep_ev_id
    )
    assert json.loads(dep_call["function"]["arguments"])["city"] == "苏州"
    assert not any(
        leg.get("mode") != "rail"
        and leg.get("from_name") == "苏州南站"
        and leg.get("to_name") == "杭州西站"
        for leg in finalized["transport"]
    )

    covs = build_daily_walking_coverage(Itinerary.model_validate(finalized), work_msgs, limit_m=5000.0)
    assert len(covs) == 2
    assert covs[0].known_distance_m > 0 and covs[1].known_distance_m > 0
    claimed = [
        DailyWalkingCoverage.model_validate(row).model_dump(mode="json")
        for row in finalized["walking_coverage"]
    ]
    assert claimed == [row.model_dump(mode="json") for row in covs]
    assert any(
        seg.scope == "transfer"
        and seg.status == "verified"
        and seg.from_name == "苏州南园宾馆"
        and seg.to_name == "苏州南站"
        for seg in covs[1].segments
    )
    for cov in covs:
        for seg in cov.segments:
            reason = seg.reason or ""
            assert "路线查询城市与行程目的地不一致" not in reason
            assert "铁路端点无法映射到当前行程起终城市" not in reason
            assert "没有唯一已绑定坐标" not in reason
            assert "住宿地点未定位" not in reason
            assert "每日步行起点" not in reason
            assert "每日步行终点" not in reason
    assert check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)["valid"] is True


@pytest.mark.asyncio
async def test_cross_city_pending_rail_does_not_bridge_hotel_to_next_city_sight():
    from agent.itinerary.walking import build_daily_walking_coverage
    from agent.maps.enrichment import complete_map_evidence
    from agent.schemas import Itinerary

    query = (
        "2026-11-21至2026-11-22，从上海出发先去苏州玩1天住苏州南园宾馆，再去杭州玩1天，"
        "1名成人，预算3000元，往返高铁二等座，想去拙政园、平江路、西湖和河坊街，每天步行不超过5公里。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_city_weather_turns([
            ("苏州", 31.299379, 120.619585, ["2026-11-21"]),
            ("杭州", 30.274084, 120.155070, ["2026-11-22"]),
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
            {"ok": True, "tool": "rail__get-tickets", "data": []},
        ),
        *_tool_turn(
            "rail_hz_sh",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "杭州", "toStation": "上海"},
            _rail_ok("2026-11-22", "G7528", "杭州东", "上海虹桥", "18:30", "19:23", "00:53", 73.0),
        ),
        *_diandian_mc_turn("第1天 苏州：拙政园、平江路。\n第2天 杭州：西湖、河坊街。"),
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    raw_plan = {
        "days": [
            {"sights": [{"name": "拙政园", "tips": "游览园林。"}, {"name": "平江路", "tips": "漫步古街。"}], "meal_tip": "苏帮菜，自选。"},
            {"sights": [{"name": "西湖", "tips": "沿湖漫步。"}, {"name": "河坊街", "tips": "逛老街。"}], "meal_tip": "杭帮菜，自选。"},
        ],
        "lodging_area": "南园片区",
        "notes": [],
    }
    prov = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(prov, work_msgs, _replay_map(_mc_cross_day_hotel_table()))
    covs = build_daily_walking_coverage(Itinerary.model_validate(mapped), work_msgs, limit_m=5000.0)
    assert not any(
        seg.from_name == "苏州南园宾馆" and seg.to_name == "西湖"
        for seg in covs[1].segments
    )


@pytest.mark.asyncio
async def test_sameday_transfer_walking_limit_maps_all_rail_legs():
    from agent.itinerary.walking import build_daily_walking_coverage
    from agent.maps.enrichment import complete_map_evidence
    from agent.schemas import Itinerary

    nl_query = (
        "2026-11-21至2026-11-21，从上海出发经苏州中转去南京一日游，1名成人，预算1200元，"
        "往返高铁二等座，想去夫子庙和玄武湖，每天步行不超过5公里。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": nl_query},
        *_city_weather_turns([("南京", 32.060255, 118.796877, ["2026-11-21"])]),
        *_tool_turn(
            "rail_sh_sz",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "苏州"},
            _rail_ok("2026-11-21", "G7002", "上海虹桥", "苏州", "07:10", "07:35", "00:25", 35.0),
        ),
        *_tool_turn(
            "rail_sz_nj",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "苏州", "toStation": "南京"},
            _rail_ok("2026-11-21", "G7008", "苏州", "南京南", "08:00", "09:10", "01:10", 99.0),
        ),
        *_tool_turn(
            "rail_nj_sh",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "南京", "toStation": "上海"},
            _rail_ok("2026-11-21", "G7029", "南京南", "上海虹桥", "18:30", "19:40", "01:10", 134.0),
        ),
        *_diandian_mc_turn("南京一日游推荐夫子庙与玄武湖，尝鸭血粉丝汤。"),
    ]
    ctx = supports_deterministic_assembly(nl_query, msgs)
    assert ctx is not None
    raw_plan = {
        "sights": [
            {"name": "夫子庙", "tips": "游览历史街区。"},
            {"name": "玄武湖", "tips": "环湖漫步。"},
        ],
        "meal_tip": "尝鸭血粉丝汤，现场自选。",
        "notes": [],
    }
    prov = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(prov, work_msgs, _replay_map(_mc_cross_day_hotel_table()))
    assembled = finalize_assembled_itinerary(mapped, query=nl_query, messages=work_msgs)
    finalized, _ = finalize_output(assembled, work_msgs, render_answer=True)

    covs = build_daily_walking_coverage(Itinerary.model_validate(finalized), work_msgs, limit_m=5000.0)
    assert len(covs) == 1
    assert covs[0].known_distance_m > 0
    assert all("铁路端点无法映射到当前行程起终城市" not in (seg.reason or "") for seg in covs[0].segments)


@pytest.mark.asyncio
async def test_default_lodging_anchor_falls_back_to_backup_poi_when_primary_fails_geocode():
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026年11月21日至2026年11月22日，从上海去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，含1晚住宿，想去西湖、河坊街、孤山、南宋御街，每天步行不超过5公里。"
    )
    msgs, table = _hangzhou_2d_with_hotel_messages(query)
    # Primary default POI ("杭州西湖国宾馆") resolves only to city centroid (level == "市"), so geocode_evidence rejects it.
    table[("data__amap_geocode", tuple(sorted({"address": "杭州西湖国宾馆", "city": "杭州"}.items())))] = {
        "ok": True,
        "tool": "data__amap_geocode",
        "data": [{
            "id": "CITY_ONLY",
            "name": "杭州市",
            "formatted_address": "浙江省杭州市",
            "location": "120.209903,30.246566",
            "level": "市",
        }],
        "meta": {"provider_id": "amap_web"},
    }
    backup_loc = "120.161000,30.256000"
    table[("data__amap_geocode", tuple(sorted({"address": "杭州君悦酒店", "city": "杭州"}.items())))] = {
        "ok": True,
        "tool": "data__amap_geocode",
        "data": [{
            "id": "B023B02FMY",
            "name": "杭州君悦酒店",
            "formatted_address": "杭州市杭州君悦酒店",
            "location": backup_loc,
            "level": "兴趣点",
            "type": "住宿服务;宾馆酒店;五星级宾馆",
        }],
        "meta": {"provider_id": "amap_web"},
    }
    other_pts = {
        "杭州东站": "120.213100,30.291000",
        "西湖": "120.148935,30.242764",
        "河坊街": "120.168670,30.239890",
        "孤山": "120.145630,30.251200",
        "南宋御街": "120.171200,30.242500",
    }
    for other_name, other_loc in other_pts.items():
        for loc1, name1, loc2, name2 in (
            (other_loc, other_name, backup_loc, "杭州君悦酒店"),
            (backup_loc, "杭州君悦酒店", other_loc, other_name),
        ):
            mode = "walking" if _nearby(loc1, loc2) else "transit"
            lng1, lat1 = map(float, loc1.split(","))
            lng2, lat2 = map(float, loc2.split(","))
            lat_mid = math.radians((lat1 + lat2) / 2)
            direct_km = math.hypot((lng1 - lng2) * math.cos(lat_mid), lat1 - lat2) * 111.2
            if mode == "walking":
                walk_dist = max(800, round(direct_km * 1200))
                entry = {
                    "duration_s": "900",
                    "distance_m": str(walk_dist),
                    "steps": [{"instruction": f"步行至{name2}", "distance_m": str(walk_dist), "duration_s": "900"}],
                    "geometry": f"{loc1};{loc2}",
                }
            else:
                transit_dist = max(3500, round(direct_km * 1350))
                entry = {
                    "duration_s": "1200",
                    "distance_m": str(transit_dist),
                    "walking_distance_m": "350",
                    "fare_cny": "3.0",
                    "segments": [{"buslines": [{"name": "地铁1号线", "departure_stop": name1, "arrival_stop": name2}]}],
                    "geometry": f"{loc1};{loc2}",
                }
            r_args = {"origin": loc1, "destination": loc2, "mode": mode, "city": "杭州"}
            table[("data__amap_route", tuple(sorted((k, _norm_arg(k, v)) for k, v in r_args.items())))] = {
                "ok": True,
                "tool": "data__amap_route",
                "data": {"mode": mode, "routes": [entry]},
                "meta": {"provider_id": "amap_web"},
            }

    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    raw_plan = {
        "days": [
            {"sights": [{"name": "西湖", "tips": "沿湖漫步。"}, {"name": "河坊街", "tips": "游览历史商业街区。"}], "meal_tip": "尝片儿川，现场按口味自选。"},
            {"sights": [{"name": "孤山", "tips": "游览孤山。"}, {"name": "南宋御街", "tips": "逛老字号街区。"}], "meal_tip": "尝定胜糕，现场按口味自选。"},
        ],
        "lodging_area": "凤起路湖滨商圈",
        "notes": [],
    }
    prov = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(prov, work_msgs, _replay_map(table))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert not any(issue.startswith(("schedule_conflict:", "constraint_exceeded:")) for issue in issues), issues
    assert not any(it.get("kind") == "stay" for d in finalized["days"] for it in d["items"])
    assert not any(
        hotel in str(leg.get("from_name") or "") or hotel in str(leg.get("to_name") or "")
        for leg in finalized["transport"]
        for hotel in ("杭州西湖国宾馆", "杭州君悦酒店")
    )
    assert not any(
        note.startswith("地图待定位：") and hotel in note
        for note in finalized.get("unconfirmed") or []
        for hotel in ("杭州西湖国宾馆", "杭州君悦酒店")
    )
    assert check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)["valid"] is True
