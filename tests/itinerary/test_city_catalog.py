"""Tests for Stage A modular city catalog and 3-tier fallback coverage."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from agent.itinerary.assembler import (
    _clean_sight_name,
    assemble_provisional_itinerary,
    build_sight_plan_messages,
    drop_unlocated_optional_sights,
    extract_guide_candidate_sights,
    finalize_assembled_itinerary,
    supports_deterministic_assembly,
)
from agent.itinerary.city_catalog import (
    CITY_PROFILES,
    city_fallback_pois,
    default_lodging_area,
    default_lodging_poi,
    default_lodging_poi_candidates,
    extract_food_clues_from_corpus,
    is_climbing_sight,
    is_free_open_sight,
    is_morning_critical_sight,
    is_other_city_landmark,
)
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.validation import check_itinerary
from agent.maps.places import queryable_place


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


def _build_map_table(
    city: str,
    places: dict[str, tuple[str, str, str]],
    routes: list[tuple[str, str, str, int, int, float | None, str, str, str, int]],
) -> dict[tuple[str, tuple[tuple[str, str], ...]], dict]:
    table: dict[tuple[str, tuple[tuple[str, str], ...]], dict] = {}
    for address, (poi_id, name, location) in places.items():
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
    for origin, dest, mode, dur_s, dist_m, fare, line_name, dep_stop, arr_stop, walk_m in routes:
        args = {"origin": origin, "destination": dest, "mode": mode, "city": city}
        key = ("data__amap_route", tuple(sorted((k, str(v)) for k, v in args.items())))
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
                "segments": [
                    {
                        "buslines": [
                            {
                                "name": line_name,
                                "departure_stop": dep_stop,
                                "arrival_stop": arr_stop,
                            }
                        ]
                    }
                ],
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


def test_core_four_cities_fallback_order_preserved():
    assert city_fallback_pois("苏州") == (
        "拙政园", "平江路", "双塔市集", "七里山塘", "十全街", "狮子林", "留园", "耦园"
    )
    assert city_fallback_pois("杭州市") == (
        "西湖", "孤山", "断桥", "河坊街", "南宋御街", "小河直街", "大兜路", "中国丝绸博物馆", "胡雪岩故居"
    )
    assert city_fallback_pois("成都") == (
        "熊猫基地", "人民公园", "武侯祠", "锦里", "杜甫草堂", "文殊院", "春熙路", "青羊宫", "宽窄巷子"
    )
    assert city_fallback_pois("上海") == (
        "外滩", "豫园", "城隍庙", "南京路步行街", "陆家嘴", "武康路", "新天地", "田子坊", "上海博物馆"
    )


def test_expanded_catalog_profiles_valid_and_city_specific():
    expected_new_cities = (
        "北京", "西安", "南京", "重庆", "广州", "深圳", "厦门", "青岛",
        "武汉", "长沙", "昆明", "大理", "丽江", "桂林", "洛阳", "扬州",
        "无锡", "天津", "哈尔滨", "福州", "泉州", "三亚",
        "乌鲁木齐", "拉萨", "香港",
    )
    assert len(CITY_PROFILES) == 29
    for city in expected_new_cities:
        pois = city_fallback_pois(city)
        assert len(pois) >= 6, city
        for poi in pois:
            assert _clean_sight_name(poi, city) == poi, (city, poi)
            assert queryable_place(poi), (city, poi)
        lodging = default_lodging_area(city)
        assert lodging and lodging != "市区核心商圈周边"

    assert is_morning_critical_sight("兵马俑")
    assert is_morning_critical_sight("故宫博物院")
    assert is_morning_critical_sight("成都大熊猫繁育研究基地")
    assert is_morning_critical_sight("陕西历史博物馆")
    assert is_morning_critical_sight("南京博物院")

    for climb in ("八达岭长城", "华山", "紫金山", "岳麓山", "白云山", "青峰峡"):
        assert is_climbing_sight(climb) is True, climb
    for flat in ("孤山", "寒山寺", "中山公园", "七里山塘", "山塘街", "象鼻山"):
        assert is_climbing_sight(flat) is False, flat

    for open_site in ("回民街", "夫子庙", "洪崖洞", "中央大街", "陶溪川步行街", "海滨老街"):
        assert is_free_open_sight(open_site) is True, open_site
    for ticketed in ("天安门广场", "故宫博物院", "景德镇中国陶瓷博物馆", "中山陵", "橘子洲"):
        assert is_free_open_sight(ticketed) is False, ticketed

    assert extract_food_clues_from_corpus("攻略推荐羊肉泡馍、肉夹馍，也可对比烤鸭。", "西安")[:2] == [
        "羊肉泡馍", "肉夹馍"
    ]
    assert extract_food_clues_from_corpus("当地必吃早茶、肠粉与热干面。", "武汉")[0] == "热干面"


def test_cross_city_landmark_guard_and_shared_generic_terms():
    assert is_other_city_landmark("拙政园", ("上海",)) is True
    assert is_other_city_landmark("外滩", ("景德镇",)) is True
    assert is_other_city_landmark("成都人民公园", ("上海",)) is True
    assert is_other_city_landmark("杭州西湖", ("西安",)) is True

    # Shared generic landmark names work in uncatalogued or matching cities.
    assert is_other_city_landmark("人民公园", ("郑州",)) is False
    assert is_other_city_landmark("人民公园", ("景德镇",)) is False
    assert is_other_city_landmark("鼓楼", ("北京",)) is False
    assert is_other_city_landmark("城隍庙", ("西安",)) is False

    # Multi-city allowed list keeps landmarks from any allowed city.
    assert is_other_city_landmark("西湖", ("杭州", "苏州")) is False
    assert is_other_city_landmark("拙政园", ("杭州", "苏州")) is False
    assert is_other_city_landmark("故宫博物院", ("杭州", "苏州")) is True


def test_uncatalogued_cities_guide_extraction_and_generic_food():
    jdz_query = "2026年11月24日，去景德镇玩1天，1名成人，预算800元，每日2至3个景点。"
    jdz_msgs = [
        {"role": "user", "name": "user_request", "content": jdz_query},
        *_tool_turn(
            "dd_jdz",
            "data__diandian_ask",
            {"question": "景德镇1日游"},
            {
                "ok": True,
                "tool": "data__diandian_ask",
                "data": {
                    "answer": (
                        "上午：景德镇中国陶瓷博物馆、御窑博物馆，避开景德镇北站和写字楼；"
                        "傍晚去陶溪川文创街区，注意从西门入园和陶溪川停车场不要当景点。"
                        "必吃牛骨粉、推荐品尝冷粉、还可以必吃瓷泥煨鸡。"
                    )
                },
            },
        ),
    ]
    jdz_ctx = supports_deterministic_assembly(jdz_query, jdz_msgs)
    assert jdz_ctx is not None
    cands = extract_guide_candidate_sights(jdz_msgs, jdz_ctx)
    assert "景德镇中国陶瓷博物馆" in cands
    assert "御窑博物馆" in cands
    assert "陶溪川文创街区" in cands
    for bad in ("西门入园", "陶溪川停车场", "景德镇北站", "写字楼"):
        assert bad not in cands
        assert _clean_sight_name(bad, "景德镇") == ""

    clues = extract_food_clues_from_corpus(
        "当地必吃牛骨粉、推荐品尝冷粉，特色美食：瓷泥煨鸡，不要去写字楼。",
        "景德镇",
    )
    assert "牛骨粉" in clues and "冷粉" in clues and "瓷泥煨鸡" in clues

    dt_query = "2026年11月25日，去大同玩1天，1名成人，预算800元，每日2至3个景点。"
    dt_msgs = [
        {"role": "user", "name": "user_request", "content": dt_query},
        *_tool_turn(
            "dd_dt",
            "data__diandian_ask",
            {"question": "大同1日游"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "打卡：云冈石窟，品尝刀削面。"}},
        ),
    ]
    dt_ctx = supports_deterministic_assembly(dt_query, dt_msgs)
    assert dt_ctx is not None
    assert "云冈石窟" in extract_guide_candidate_sights(dt_msgs, dt_ctx)
    assert "刀削面" in extract_food_clues_from_corpus("品尝刀削面和浑源凉粉", "大同")

    wh_query = "2026年11月26日，去威海玩1天，1名成人，预算800元，每日2至3个景点。"
    wh_msgs = [
        {"role": "user", "name": "user_request", "content": wh_query},
        *_tool_turn(
            "dd_wh",
            "data__diandian_ask",
            {"question": "威海1日游"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "路线：火炬八街。"}},
        ),
    ]
    wh_ctx = supports_deterministic_assembly(wh_query, wh_msgs)
    assert wh_ctx is not None
    assert "火炬八街" in extract_guide_candidate_sights(wh_msgs, wh_ctx)


@pytest.mark.asyncio
async def test_new_catalog_city_xian_end_to_end_replay():
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026年11月24日至2026年11月25日，从成都去西安玩2天，2名成人，总预算3000元，"
        "含往返铁路、1晚住宿和门票，想去兵马俑和回民街。每天只安排2至3个景点。"
    )
    out_rows = [
        {
            "start_date": "2026-11-24",
            "arrive_date": "2026-11-24",
            "start_train_code": "D1916",
            "from_station": "成都东",
            "to_station": "西安北",
            "start_time": "06:30",
            "arrive_time": "10:15",
            "lishi": "03:45",
            "prices": [{"seat_name": "二等座", "num": "有", "price": 263.0}],
        }
    ]
    ret_rows = [
        {
            "start_date": "2026-11-25",
            "arrive_date": "2026-11-25",
            "start_train_code": "D1939",
            "from_station": "西安北",
            "to_station": "成都东",
            "start_time": "17:45",
            "arrive_time": "21:30",
            "lishi": "03:45",
            "prices": [{"seat_name": "二等座", "num": "有", "price": 263.0}],
        }
    ]
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_tool_turn(
            "w_xa",
            "open_meteo__weather_forecast",
            {"latitude": 34.34, "longitude": 108.94, "start_date": "2026-11-24", "end_date": "2026-11-25", "timezone": "Asia/Shanghai"},
            {
                "ok": True,
                "tool": "open_meteo__weather_forecast",
                "data": {
                    "daily": {
                        "time": ["2026-11-24", "2026-11-25"],
                        "weather_code": [2, 1],
                        "temperature_2m_min": [4.0, 5.0],
                        "temperature_2m_max": [14.0, 15.0],
                        "precipitation_sum": [0.0, 0.0],
                    }
                },
            },
        ),
        *_tool_turn("rail_xa_out", "rail__get-tickets", {"date": "2026-11-24", "fromStation": "成都", "toStation": "西安"}, {"ok": True, "tool": "rail__get-tickets", "data": out_rows}),
        *_tool_turn("rail_xa_ret", "rail__get-tickets", {"date": "2026-11-25", "fromStation": "西安", "toStation": "成都"}, {"ok": True, "tool": "rail__get-tickets", "data": ret_rows}),
        *_tool_turn(
            "dd_xa",
            "data__diandian_ask",
            {"question": "西安2日游"},
            {
                "ok": True,
                "tool": "data__diandian_ask",
                "data": {
                    "answer": (
                        "第一天逛西安城墙、回民街吃羊肉泡馍和肉夹馍；第二天赶早去兵马俑，"
                        "需提前在公众号实名预约购票。下午打卡大雁塔。"
                    )
                },
            },
        ),
    ]

    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    prompt_msgs = build_sight_plan_messages(msgs, ctx)
    assert "钟楼/大雁塔地铁周边" in prompt_msgs[-1]["content"]

    # Put 兵马俑 wrongly on late Day 0 and omit lodging_area to verify morning swap & default lodging.
    provisional = assemble_provisional_itinerary(
        {
            "days": [
                {
                    "day": 1,
                    "sights": [
                        {"name": "兵马俑", "tips": "建议早入园参观一号坑"},
                        {"name": "回民街", "tips": "逛历史街区尝特色风味"},
                    ],
                },
                {
                    "day": 2,
                    "sights": [
                        {"name": "西安城墙", "tips": "骑行或漫步古城墙"},
                        {"name": "大雁塔", "tips": "打卡玄奘文化古塔"},
                    ],
                },
            ],
            "lodging_area": "",
            "notes": [],
        },
        ctx,
        msgs,
    )
    assert provisional["days"][1]["items"][0]["title"] == "兵马俑"
    assert any("钟楼/大雁塔地铁周边" in u for u in provisional["unconfirmed"])
    booking_notes = [n for n in provisional["unconfirmed"] if "实名预约" in n]
    assert booking_notes and "回民街" not in booking_notes[0]

    xa_places = {
        "西安北站": ("B001D01", "西安北站", "108.938700,34.376500"),
        "回民街": ("B001D02", "回民街", "108.943200,34.263400"),
        "西安城墙": ("B001D03", "西安城墙", "108.946500,34.252900"),
        "大雁塔": ("B001D04", "大雁塔", "108.964200,34.219400"),
        "兵马俑": ("B001D05", "兵马俑", "109.278500,34.384700"),
    }
    xa_routes = [
        ("108.938700,34.376500", "108.946500,34.252900", "transit", 1800, 14000, 4.0, "地铁2号线", "西安北站", "永宁门", 350),
        ("108.946500,34.252900", "108.943200,34.263400", "walking", 900, 1100, None, "沿南大街向北步行", "", "", 1100),
        ("108.943200,34.263400", "108.946500,34.252900", "walking", 900, 1100, None, "沿南大街向南步行", "", "", 1100),
        ("109.278500,34.384700", "108.964200,34.219400", "transit", 3600, 38000, 8.0, "临潼线转地铁3号线", "秦始皇陵", "大雁塔", 600),
        ("108.964200,34.219400", "108.938700,34.376500", "transit", 2400, 21000, 5.0, "地铁4号线", "大雁塔", "西安北站", 450),
    ]
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(
        provisional, work_msgs, _replay_map(_build_map_table("西安", xa_places, xa_routes))
    )
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)
    assert issues == [], issues
    checked = check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked


@pytest.mark.asyncio
async def test_uncatalogued_city_jingdezhen_end_to_end_guide_replacement():
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026年11月24日，在景德镇玩1天，1名成人，预算800元，想去景德镇中国陶瓷博物馆，每日2至3个景点。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_tool_turn(
            "w_jdz",
            "open_meteo__weather_forecast",
            {"latitude": 29.27, "longitude": 117.18, "start_date": "2026-11-24", "end_date": "2026-11-24", "timezone": "Asia/Shanghai"},
            {
                "ok": True,
                "tool": "open_meteo__weather_forecast",
                "data": {
                    "daily": {
                        "time": ["2026-11-24"],
                        "weather_code": [2],
                        "temperature_2m_min": [10.0],
                        "temperature_2m_max": [18.0],
                        "precipitation_sum": [0.0],
                    }
                },
            },
        ),
        *_tool_turn(
            "dd_jdz",
            "data__diandian_ask",
            {"question": "景德镇1日游"},
            {
                "ok": True,
                "tool": "data__diandian_ask",
                "data": {
                    "answer": "推荐景德镇中国陶瓷博物馆与陶溪川文创街区，必吃牛骨粉和冷粉。"
                },
            },
        ),
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    assert city_fallback_pois("景德镇") == ()

    provisional = assemble_provisional_itinerary(
        {
            "sights": [
                {"name": "景德镇中国陶瓷博物馆", "tips": "欣赏历代精品瓷器藏品"},
                {"name": "瑶里未知偏远分点", "tips": "打卡陶瓷艺术氛围"},
            ],
            "meal_tip": "品尝牛骨粉与冷粉，不指定具体餐厅或报价，现场按口味自选。",
            "notes": [],
        },
        ctx,
        msgs,
    )
    jdz_places = {
        "景德镇中国陶瓷博物馆": ("B031001", "景德镇中国陶瓷博物馆", "117.163100,29.276800"),
        "陶溪川文创街区": ("B031002", "陶溪川文创街区", "117.224800,29.288900"),
    }
    jdz_routes = [
        ("117.163100,29.276800", "117.224800,29.288900", "transit", 1500, 7500, 2.0, "公交16路", "陶瓷博物馆", "陶溪川", 400),
    ]
    work_msgs = deepcopy(msgs)
    table = _build_map_table("景德镇", jdz_places, jdz_routes)
    mapped1 = await complete_map_evidence(provisional, work_msgs, _replay_map(table))
    assert "瑶里未知偏远分点" in mapped1["map_pending"]

    replaced, changed = drop_unlocated_optional_sights(mapped1, query, messages=work_msgs)
    assert changed is True
    day0_titles = [it["title"] for it in replaced["days"][0]["items"] if it["kind"] == "attraction"]
    assert day0_titles == ["景德镇中国陶瓷博物馆", "陶溪川文创街区"]

    mapped2 = await complete_map_evidence(replaced, work_msgs, _replay_map(table))
    assert mapped2["map_pending"] == []
    assembled = finalize_assembled_itinerary(mapped2, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)
    assert issues == [], issues
    checked = check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked


def test_all_catalog_cities_have_valid_primary_and_fallback_lodging_pois():
    assert len(CITY_PROFILES) == 29
    for city, profile in CITY_PROFILES.items():
        assert profile.default_lodging_poi.endswith(("酒店", "宾馆", "饭店")), city
        assert profile.fallback_lodging_pois, city
        assert all(p.endswith(("酒店", "宾馆", "饭店")) for p in profile.fallback_lodging_pois), city
        candidates = default_lodging_poi_candidates(city)
        assert candidates[0] == default_lodging_poi(city)
        assert len(candidates) == len(set(candidates)) and len(candidates) >= 2
    assert default_lodging_poi_candidates("景德镇") == ("景德镇宾馆", "景德镇大酒店", "景德镇饭店")
