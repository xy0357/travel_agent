"""Regression tests for QA fixes in assembler.py and domestic_rules.py."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from agent.itinerary.assembler import (
    RailLegPlan,
    RailOption,
    SightPlanContext,
    _build_flight_transport_legs,
    _clean_sight_tips,
    _day_time_bounds,
    _extract_guide_tip_for_place,
    _filter_model_notes,
    _parse_clock_minutes,
    _pick_flyai_hotel_reference,
    _sanitize_scheduled_day_tips,
    assemble_provisional_itinerary,
    build_deterministic_budget,
    finalize_assembled_itinerary,
    normalize_meal_tip,
    normalize_multi_day_sight_choices,
)
from agent.itinerary.domestic_rules import (
    DOMESTIC_BOOKING_RULES,
    collect_booking_alerts,
)


def _tool_msg(
    tool: str, data: Any, call_id: str, *, ok: bool = True, fetched_at: str | None = None,
) -> dict[str, Any]:
    envelope = {"ok": ok, "tool": tool, "data": data}
    if fetched_at is not None:
        envelope["meta"] = {"fetched_at": fetched_at}
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(envelope, ensure_ascii=False),
    }


def _rail_tool_msg(
    *,
    call_id: str,
    travel_date: str,
    from_station: str,
    to_station: str,
    train_code: str,
    start_time: str,
    arrive_time: str,
    lishi: str,
    price: float,
) -> dict[str, Any]:
    return _tool_msg(
        "rail__get-tickets",
        [
            {
                "train_no": train_code,
                "start_train_code": train_code,
                "from_station": from_station,
                "to_station": to_station,
                "start_time": start_time,
                "arrive_time": arrive_time,
                "lishi": lishi,
                "start_date": travel_date,
                "arrive_date": travel_date,
                "prices": [
                    {
                        "seat_name": "二等座",
                        "price": price,
                        "num": "有",
                    }
                ],
            }
        ],
        call_id,
    )


def _chengdu_flyai_hotels_msg(call_id: str = "flyai_hotels_cd") -> dict[str, Any]:
    dates = {"check_in_date": "2026-11-30", "check_out_date": "2026-12-02"}
    return _tool_msg(
        "data__flyai_hotels",
        {
            "destination": "成都",
            "hotels": [
                {
                    **dates,
                    "id": "91519116",
                    "name": "春熙里（春熙路太古里店）",
                    "price_cny": 118.0,
                    "geo": {"lng": 104.078182, "lat": 30.654526},
                    "nearby_poi": "近春熙路步行街",
                    "address": "成都市锦江区联升巷18号8-10楼",
                },
                {
                    **dates,
                    "id": "88859301",
                    "name": "都江堰丽麦酒店",
                    "price_cny": 88.0,
                    "geo": {"lng": 103.620815, "lat": 31.000651},
                    "nearby_poi": "近都江堰景区",
                    "address": "四川省成都市都江堰市北街43号",
                },
                {
                    **dates,
                    "id": "89157518",
                    "name": "如家旗下-成都双流国际机场派柏·云酒店",
                    "price_cny": 131.0,
                    "geo": {"lng": 103.981925, "lat": 30.579361},
                    "nearby_poi": "近航空港校区",
                    "address": "四川成都双流区学府西路北五街86号",
                },
                {
                    **dates,
                    "id": "90373015",
                    "name": "一起旅行酒店公寓(春熙路地铁太古里店)",
                    "price_cny": 106.0,
                    "geo": {"lng": 104.079391, "lat": 30.652646},
                    "nearby_poi": "近春熙路步行街",
                    "address": "四川省成都市锦江区东大街段21号",
                },
                {
                    **dates,
                    "id": "78029050",
                    "name": "成都来福士·上呈观云公寓",
                    "price_cny": 252.0,
                    "geo": {"lng": 104.067766, "lat": 30.630939},
                    "nearby_poi": "近玉林街",
                    "address": "成都武侯区人民南路四段三号",
                },
            ],
        },
        call_id,
        fetched_at=datetime.now(UTC).isoformat(),
    )


def _lhasa_ctx(*, is_one_way: bool = False) -> SightPlanContext:
    return SightPlanContext(
        query="出发地：广东省 / 深圳市\n\n目的地：拉萨。行期：2026-11-29至2026-12-02。4天。2人。",
        dates=("2026-11-29", "2026-11-30", "2026-12-01", "2026-12-02"),
        origin="深圳市",
        destination="拉萨",
        travelers=2,
        budget_cny=None,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=2,
        max_sights=3,
        required_places=(),
        weathers=(None, None, None, None),
        include_lodging=True,
        is_one_way=is_one_way,
        flight_preferred=True,
    )


def _slot_minutes(time_slot: str) -> tuple[int, int]:
    left, right = time_slot.split("-", 1)
    s_parsed = _parse_clock_minutes(left)
    e_parsed = _parse_clock_minutes(right)
    assert s_parsed is not None and e_parsed is not None
    return s_parsed[1], e_parsed[1]


def test_return_train_45min_station_buffer_in_finalize() -> None:
    """Return train G2941 (15:09) with 34-min transit must finish final sight <= 13:50 (>=45m buffer)."""
    query = "出发地：深圳市\n\n目的地：成都。行期：2026-11-30至2026-12-02。3天。1人。"
    messages = [
        {"role": "user", "name": "user_request", "content": query},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "rail_out",
                    "function": {
                        "name": "rail__get-tickets",
                        "arguments": json.dumps(
                            {"date": "2026-11-30", "fromStation": "深圳北", "toStation": "成都东"},
                            ensure_ascii=False,
                        ),
                    },
                },
                {
                    "id": "rail_ret",
                    "function": {
                        "name": "rail__get-tickets",
                        "arguments": json.dumps(
                            {"date": "2026-12-02", "fromStation": "成都东", "toStation": "深圳北"},
                            ensure_ascii=False,
                        ),
                    },
                },
            ],
        },
        _rail_tool_msg(
            call_id="rail_out",
            travel_date="2026-11-30",
            from_station="深圳北",
            to_station="成都东",
            train_code="G2942",
            start_time="07:45",
            arrive_time="15:05",
            lishi="07:20",
            price=770.5,
        ),
        _rail_tool_msg(
            call_id="rail_ret",
            travel_date="2026-12-02",
            from_station="成都东",
            to_station="深圳北",
            train_code="G2941",
            start_time="15:09",
            arrive_time="22:30",
            lishi="07:21",
            price=770.5,
        ),
        _chengdu_flyai_hotels_msg(),
    ]
    itinerary = {
        "request_summary": {
            "origin": "深圳市",
            "destination": "成都",
            "start_date": "2026-11-30",
            "end_date": "2026-12-02",
            "travelers": 1,
            "budget_cny": None,
            "preferences": [],
        },
        "transport": [
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "深圳北站",
                "to_name": "成都东站",
                "day_index": 0,
                "departure_window": "07:45-15:05",
                "duration_min": 440,
                "fare_cny": 770.5,
                "summary": "2026-11-30 G2942 深圳北站→成都东站",
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"},
            },
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "成都东站",
                "to_name": "深圳北站",
                "day_index": 2,
                "departure_window": "15:09-22:30",
                "duration_min": 441,
                "fare_cny": 770.5,
                "summary": "2026-12-02 G2941 成都东站→深圳北站",
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret"},
            },
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "宽窄巷子",
                "to_name": "成都东站",
                "from_place_id": "p_kzx",
                "to_place_id": "p_cde",
                "day_index": 2,
                "duration_min": 34,
                "fare_cny": 4.0,
                "summary": "地铁2号线前往成都东站",
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "amap_ret_dep"},
            },
        ],
        "days": [
            {
                "date": "2026-11-30",
                "weather": None,
                "items": [
                    {
                        "time_slot": "16:00-17:30",
                        "title": "武侯祠",
                        "kind": "attraction",
                        "duration_min": 90,
                        "geo": {"lng": 104.048, "lat": 30.646},
                        "place_ids": ["p_whc"],
                        "tips": "红墙竹影氛围浓厚。",
                    },
                    {
                        "time_slot": "18:00-19:30",
                        "title": "春熙路",
                        "kind": "attraction",
                        "duration_min": 90,
                        "geo": {"lng": 104.079, "lat": 30.654},
                        "place_ids": ["p_cxl"],
                        "tips": "### 3天2夜自由行建议 Day 1：春熙路＋太古里逛街 → 人民公园老茶馆 → 串串香夜市",
                    },
                ],
            },
            {
                "date": "2026-12-01",
                "weather": None,
                "items": [
                    {
                        "time_slot": "08:30-11:00",
                        "title": "成都大熊猫繁育研究基地",
                        "kind": "attraction",
                        "duration_min": 150,
                        "geo": {"lng": 104.145, "lat": 30.739},
                        "place_ids": ["p_panda"],
                        "tips": "建议早入园观赏大熊猫。",
                    },
                    {
                        "time_slot": "13:00-16:00",
                        "title": "杜甫草堂",
                        "kind": "attraction",
                        "duration_min": 180,
                        "geo": {"lng": 104.028, "lat": 30.660},
                        "place_ids": ["p_dfct"],
                        "tips": "清幽园林诗意浓郁。",
                    },
                ],
            },
            {
                "date": "2026-12-02",
                "weather": None,
                "items": [
                    {
                        "time_slot": "08:30-11:05",
                        "title": "文殊院",
                        "kind": "attraction",
                        "duration_min": 155,
                        "geo": {"lng": 104.072, "lat": 30.675},
                        "place_ids": ["p_wsy"],
                        "tips": "古刹宁静祥和，可在庭院静坐。",
                    },
                    {
                        "time_slot": "12:00-13:00",
                        "title": "午餐（就近自选）",
                        "kind": "meal",
                        "duration_min": 60,
                        "geo": None,
                        "place_ids": [],
                        "tips": "在宽窄巷子周边品尝正宗串串香，感受成都夜晚的热闹氛围，现场按口味自选。",
                    },
                    {
                        "time_slot": "13:00-14:15",
                        "title": "宽窄巷子",
                        "kind": "attraction",
                        "duration_min": 75,
                        "geo": {"lng": 104.053, "lat": 30.663},
                        "place_ids": ["p_kzx"],
                        "tips": "漫步清代街巷体验川西民居。",
                    },
                ],
            },
        ],
        "budget_estimate": {"total_cny": 0.0, "breakdown": []},
        "unconfirmed": [
            "住宿酒店尚未预订，建议优先考虑春熙路地铁周边；实际房态、房型与房价以预订平台实时查询为准。",
            "武侯祠与杜甫草堂周一闭馆，需提前确认开放状态。",
        ],
    }

    finalized = finalize_assembled_itinerary(itinerary, query=query, messages=messages)
    day3_items = finalized["days"][2]["items"]
    last_sight = [it for it in day3_items if it.get("kind") == "attraction"][-1]
    _, end_min = _slot_minutes(last_sight["time_slot"])
    assert end_min <= 13 * 60 + 50, f"Expected last sight <= 13:50, got {last_sight['time_slot']}"
    assert (15 * 60 + 9) - (end_min + 34) >= 45

    # Verify markdown leak, night lunch wording, false Monday closure, and FlyAI hotel pricing were fixed
    day1_cxl = next(it for it in finalized["days"][0]["items"] if it["title"] == "春熙路")
    assert "###" not in day1_cxl["tips"]
    assert "自由行建议" not in day1_cxl["tips"]
    day3_lunch = next(it for it in day3_items if it["kind"] == "meal")
    assert "夜晚" not in day3_lunch["tips"]
    assert all("武侯祠与杜甫草堂周一闭馆" not in note for note in finalized["unconfirmed"])

    hotel_lines = [b for b in finalized["budget_estimate"]["breakdown"] if b.get("applies_to") == "住宿"]
    assert len(hotel_lines) == 1
    assert hotel_lines[0]["item"] == "住宿参考（2晚）"
    assert hotel_lines[0]["unit_price_cny"] == 118.0
    assert hotel_lines[0]["quantity"] == 2.0
    assert hotel_lines[0]["amount_cny"] == 236.0
    assert hotel_lines[0]["unit"] == "间夜"
    assert hotel_lines[0]["product_id"] == "flyai:91519116"
    assert "春熙里（春熙路太古里店）" in hotel_lines[0]["basis"]
    assert "都江堰" not in hotel_lines[0]["basis"]
    assert any("飞猪 FlyAI" in note and "春熙里" in note for note in finalized["unconfirmed"])


def test_day_time_bounds_default_return_rail_buffer_at_least_75() -> None:
    ret_opt = RailOption(
        evidence_id="r2",
        travel_date="2026-12-02",
        train_code="G2941",
        from_station="成都东站",
        to_station="深圳北站",
        departure_time="15:09",
        arrival_time="22:30",
        depart_min=15 * 60 + 9,
        arrive_min=22 * 60 + 30,
        duration_min=441,
        seat="二等座",
        fare_cny=770.5,
        availability="有",
    )
    ctx = SightPlanContext(
        query="深圳去成都3天",
        dates=("2026-11-30", "2026-12-01", "2026-12-02"),
        origin="深圳市",
        destination="成都",
        travelers=1,
        budget_cny=None,
        outbound=None,
        returning=ret_opt,
        all_return_options=(ret_opt,),
        min_sights=2,
        max_sights=3,
        required_places=(),
        weathers=(None, None, None),
        return_leg=RailLegPlan(
            direction="returning",
            day_index=2,
            travel_date="2026-12-02",
            from_city="成都",
            to_city="深圳市",
            option=ret_opt,
            status="verified",
        ),
    )
    _, latest_end = _day_time_bounds(
        2, 3, ctx, outbound=None, returning=ret_opt, dep_needed=85
    )
    assert ret_opt.depart_min - latest_end >= 85
    assert latest_end == 13 * 60 + 40

    provisional = assemble_provisional_itinerary(
        {
            "days": [
                {"sights": [{"name": "武侯祠", "tips": "三国文化"}, {"name": "春熙路", "tips": "市区漫步"}]},
                {"sights": [{"name": "大熊猫基地", "tips": "早起看熊猫"}, {"name": "杜甫草堂", "tips": "清幽园林"}]},
                {"sights": [{"name": "文殊院", "tips": "古刹静心"}, {"name": "宽窄巷子", "tips": "川西街巷"}]},
            ],
            "notes": [],
        },
        ctx,
        [],
    )
    day3_last = next(
        it for it in reversed(provisional["days"][2]["items"]) if it["kind"] == "attraction"
    )
    _, day3_end = _slot_minutes(day3_last["time_slot"])
    assert day3_end <= 13 * 60 + 40


def test_both_direction_flyai_flights_legs_and_budget() -> None:
    """Outbound + return FlyAI flights produce two verified legs and exact roundtrip flight budget."""
    ctx = _lhasa_ctx()
    messages = [
        _tool_msg(
            "data__flyai_flights",
            {
                "origin": "深圳",
                "destination": "拉萨",
                "dep_date": "2026-11-29",
                "flights": [
                    {
                        "flight_no": "TV9894",
                        "airline": "西藏航空",
                        "journey_type": "直达",
                        "dep_time": "07:15",
                        "arr_time": "11:25",
                        "dep_airport": "宝安国际机场T3",
                        "arr_airport": "贡嘎国际机场T3",
                        "duration_min": 250,
                        "price_cny": 1280.0,
                    },
                    {
                        "flight_no": "CA4402",
                        "airline": "中国国航",
                        "journey_type": "直达",
                        "dep_time": "09:10",
                        "arr_time": "13:30",
                        "dep_airport": "宝安国际机场T3",
                        "arr_airport": "贡嘎国际机场T3",
                        "duration_min": 260,
                        "price_cny": 1520.0,
                    },
                ],
            },
            "flyai_out_1",
        ),
        _tool_msg(
            "data__flyai_flights",
            {
                "origin": "拉萨",
                "destination": "深圳",
                "dep_date": "2026-12-02",
                "flights": [
                    {
                        "flight_no": "TV9893",
                        "airline": "西藏航空",
                        "journey_type": "直达",
                        "dep_time": "17:00",
                        "arr_time": "20:55",
                        "dep_airport": "贡嘎国际机场T3",
                        "arr_airport": "宝安国际机场T3",
                        "duration_min": 235,
                        "price_cny": 1150.0,
                    }
                ],
            },
            "flyai_ret_1",
        ),
    ]

    legs = _build_flight_transport_legs(ctx, messages)
    assert len(legs) == 2
    assert legs[0]["status"] == "verified"
    assert legs[0]["mode"] == "flight"
    assert legs[0]["day_index"] == 0
    assert legs[0]["fare_cny"] == 1280.0
    assert legs[0]["departure_window"] == "07:15-11:25"
    assert legs[0]["source"]["tool"] == "data__flyai_flights"
    assert legs[0]["source"]["evidence_id"] == "flyai_out_1"
    assert len(legs[0]["route_steps"]) == 1

    assert legs[1]["status"] == "verified"
    assert legs[1]["mode"] == "flight"
    assert legs[1]["day_index"] == 3
    assert legs[1]["fare_cny"] == 1150.0
    assert legs[1]["departure_window"] == "17:00-20:55"
    assert legs[1]["source"]["tool"] == "data__flyai_flights"
    assert legs[1]["source"]["evidence_id"] == "flyai_ret_1"
    assert len(legs[1]["route_steps"]) == 1

    budget = build_deterministic_budget(
        travelers=2,
        budget_cny=None,
        flight_legs=legs,
        flight_preferred=True,
        dates=ctx.dates,
        days_count=4,
        include_lodging=True,
    )
    flight_lines = [b for b in budget["breakdown"] if "机票" in b["item"]]
    assert len(flight_lines) == 1
    assert flight_lines[0]["item"] == "往返机票（参考）"
    assert flight_lines[0]["unit_price_cny"] == 2430.0
    assert flight_lines[0]["quantity"] == 2.0
    assert flight_lines[0]["amount_cny"] == 4860.0
    assert flight_lines[0]["unit"] == "人"
    assert "飞猪 FlyAI 实时参考报价" in flight_lines[0]["basis"]
    assert budget.get("unpriced_count") is None

    # Day 1 & Day 4 bounds follow verified flight arrival/departure times
    d0_start, _ = _day_time_bounds(
        0, 4, ctx, outbound=None, returning=None, outbound_flight_arr_min=11 * 60 + 25, return_flight_dep_min=17 * 60
    )
    _, d3_end = _day_time_bounds(
        3, 4, ctx, outbound=None, returning=None, outbound_flight_arr_min=11 * 60 + 25, return_flight_dep_min=17 * 60
    )
    assert d0_start == 12 * 60 + 55
    assert d3_end == 14 * 60 + 30


def test_overnight_flight_departure_window_preserved() -> None:
    ctx = _lhasa_ctx(is_one_way=True)
    messages = [
        _tool_msg(
            "data__flyai_flights",
            {
                "origin": "深圳",
                "destination": "拉萨",
                "dep_date": "2026-11-29",
                "flights": [
                    {
                        "flight_no": "ZH9811",
                        "airline": "深圳航空",
                        "journey_type": "中转",
                        "dep_time": "22:30",
                        "arr_time": "01:15",
                        "dep_datetime": "2026-11-29 22:30:00",
                        "arr_datetime": "2026-11-30 01:15:00",
                        "dep_airport": "宝安国际机场T3",
                        "arr_airport": "贡嘎国际机场T3",
                        "duration_min": 165,
                        "price_cny": 980.0,
                    }
                ],
            },
            "flyai_overnight",
        )
    ]
    legs = _build_flight_transport_legs(ctx, messages)
    assert len(legs) == 1
    assert legs[0]["status"] == "verified"
    assert legs[0]["departure_window"] == "22:30-01:15(+1日)"


def test_pending_flights_unpriced_budget_and_conservative_day1_day4_pacing() -> None:
    """Pending FlyAI flights emit amount_cny=None line, Day 1 starts >= 13:30, Day 4 ends <= 13:30."""
    ctx = _lhasa_ctx()
    raw_plan = {
        "days": [
            {
                "sights": [
                    {"name": "布达拉宫", "tips": "建议上午入园，俯瞰全景与宗角禄康公园夜景倒影。"},
                    {"name": "大昭寺", "tips": "核心朝圣地，绕广场转经筒感受信仰氛围。"},
                ],
                "meal_tip": "推荐品尝八廓街藏面与甜茶，体验当地早餐风味，现场按口味自选。",
            },
            {
                "sights": [
                    {"name": "哲蚌寺", "tips": "拉萨三大寺之一，建筑宏伟。"},
                    {"name": "小昭寺", "tips": "大昭寺附近适合顺路游览。"},
                ],
                "meal_tip": "品尝酥油茶与糌粑。",
            },
            {
                "sights": [
                    {"name": "色拉寺", "tips": "下午观赏辩经活动。"},
                    {"name": "八廓街", "tips": "感受拉萨老城街区风貌。"},
                ],
                "meal_tip": "品尝牦牛肉火锅。",
            },
            {
                "sights": [
                    {"name": "罗布林卡", "tips": "漫步园林欣赏藏式建筑。"},
                    {"name": "扎基寺", "tips": "拉萨守护神寺庙，适合傍晚前往参拜，体验民俗风情。"},
                ],
                "meal_tip": "推荐品尝罗布林卡附近藏餐，感受夜晚拉萨的宁静氛围，现场按口味自选。",
            },
        ],
        "notes": ["高铁12306需提前抢票", "高原地区注意保暖防高反。"],
    }
    messages = [{"role": "user", "name": "user_request", "content": ctx.query}]

    itinerary = assemble_provisional_itinerary(raw_plan, ctx, messages)
    assert len(itinerary["transport"]) == 2
    assert all(leg["status"] == "pending" and leg["mode"] == "flight" for leg in itinerary["transport"])

    flight_lines = [b for b in itinerary["budget_estimate"]["breakdown"] if "机票" in b["item"]]
    assert len(flight_lines) == 1
    assert flight_lines[0]["item"] == "往返机票（航班与票价待核验）"
    assert flight_lines[0]["amount_cny"] is None
    assert itinerary["budget_estimate"]["unpriced_count"] >= 1

    # Day 1 starts >= 13:30 (NOT 08:30), and 布达拉宫 moved off Day 1
    day1_items = itinerary["days"][0]["items"]
    day1_start, _ = _slot_minutes(day1_items[0]["time_slot"])
    assert day1_start >= 13 * 60 + 30
    day1_titles = [it["title"] for it in day1_items if it["kind"] == "attraction"]
    assert "布达拉宫" not in day1_titles
    assert any(
        it["title"] == "布达拉宫"
        for day in itinerary["days"][1:]
        for it in day["items"]
        if it["kind"] == "attraction"
    )

    # Day 4 ends <= 13:30 (NOT 16:00)
    day4_items = itinerary["days"][3]["items"]
    _, day4_end = _slot_minutes(day4_items[-1]["time_slot"])
    assert day4_end <= 13 * 60 + 30

    # Stray rail model note dropped when flight_preferred=True
    assert all("12306" not in note and "高铁" not in note for note in itinerary["unconfirmed"])

    # Lunch & daytime tips sanitized
    day4_lunch = next(it for it in day4_items if it["kind"] == "meal")
    assert "夜晚" not in day4_lunch["tips"]
    day4_zaki = next(it for it in day4_items if it["title"] == "扎基寺")
    assert "傍晚" not in day4_zaki["tips"]


def test_one_verified_and_one_pending_flight_budget_lines() -> None:
    ctx = _lhasa_ctx()
    messages = [
        _tool_msg(
            "data__flyai_flights",
            {
                "origin": "深圳",
                "destination": "拉萨",
                "dep_date": "2026-11-29",
                "flights": [
                    {
                        "flight_no": "TV9894",
                        "airline": "西藏航空",
                        "journey_type": "直达",
                        "dep_time": "08:00",
                        "arr_time": "12:10",
                        "dep_airport": "宝安国际机场T3",
                        "arr_airport": "贡嘎国际机场T3",
                        "duration_min": 250,
                        "price_cny": 1300.0,
                    }
                ],
            },
            "flyai_out_only",
        )
    ]
    legs = _build_flight_transport_legs(ctx, messages)
    assert legs[0]["status"] == "verified"
    assert legs[1]["status"] == "pending"

    budget = build_deterministic_budget(
        travelers=2,
        budget_cny=None,
        flight_legs=legs,
        flight_preferred=True,
        dates=ctx.dates,
        days_count=4,
        include_lodging=True,
    )
    flight_lines = [b for b in budget["breakdown"] if "机票" in b["item"]]
    assert len(flight_lines) == 2
    assert flight_lines[0]["item"] == "去程机票（参考）"
    assert flight_lines[0]["amount_cny"] == 2600.0
    assert flight_lines[1]["item"] == "返程机票（航班与票价待核验）"
    assert flight_lines[1]["amount_cny"] is None
    assert budget["unpriced_count"] == 1


def test_flyai_hotel_reference_filters_suburban_outlier_and_prices_budget() -> None:
    """FlyAI hotel selection drops >15km 都江堰 outlier and uses downtown ¥118 hotel instead of ¥400."""
    ctx = SightPlanContext(
        query="出发地：深圳市\n\n目的地：成都。行期：2026-11-30至2026-12-02。3天。3人。",
        dates=("2026-11-30", "2026-12-01", "2026-12-02"),
        origin="深圳市",
        destination="成都",
        travelers=3,
        budget_cny=None,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=2,
        max_sights=3,
        required_places=(),
        weathers=(None, None, None),
        include_lodging=True,
    )
    sight_coords = [(104.079, 30.654), (104.048, 30.646), (104.053, 30.663)]
    ref = _pick_flyai_hotel_reference(
        [_chengdu_flyai_hotels_msg()],
        ctx,
        sight_coords=sight_coords,
    )
    assert ref is not None
    assert ref["name"] == "春熙里（春熙路太古里店）"
    assert ref["price_cny"] == 118.0

    # 3 travelers -> 2 rooms * 2 nights = 4 room-nights
    budget = build_deterministic_budget(
        travelers=3,
        budget_cny=None,
        flyai_hotel_ref=ref,
        days_count=3,
        include_lodging=True,
    )
    hotel_line = next(b for b in budget["breakdown"] if b.get("applies_to") == "住宿")
    assert hotel_line["item"] == "住宿参考（2晚）"
    assert hotel_line["unit_price_cny"] == 118.0
    assert hotel_line["quantity"] == 4.0
    assert hotel_line["amount_cny"] == 472.0
    assert hotel_line["unit"] == "间夜"
    assert hotel_line["product_id"] == "flyai:91519116"
    assert "飞猪 FlyAI 参考报价：春熙里（春熙路太古里店）" in hotel_line["basis"]


def test_wuhou_shrine_rule_and_filter_model_notes_drop_false_monday_closure() -> None:
    """wuhou_shrine has no Monday closure and _filter_model_notes drops false closure notes."""
    rule = next((r for r in DOMESTIC_BOOKING_RULES if r["id"] == "wuhou_shrine"), None)
    assert rule is not None
    assert rule["closed_weekdays"] == ()
    assert "武侯祠" in rule["aliases"]

    alerts = collect_booking_alerts(
        {
            "request_summary": {"destination": "成都"},
            "days": [
                {
                    "date": "2026-11-30",  # Monday
                    "items": [{"title": "武侯祠", "kind": "attraction"}],
                }
            ],
        }
    )
    assert any(a["id"] == "wuhou_shrine" and a["closed_conflict"] is False for a in alerts)

    ctx = SightPlanContext(
        query="成都3天",
        dates=("2026-11-30", "2026-12-01", "2026-12-02"),
        origin="深圳市",
        destination="成都",
        travelers=1,
        budget_cny=None,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=2,
        max_sights=3,
        required_places=(),
        weathers=(None, None, None),
    )
    kept = _filter_model_notes(
        [
            "武侯祠与杜甫草堂周一闭馆，需提前确认开放状态。",
            "大熊猫基地周一闭园。",
            "故宫博物院周一常规闭馆，建议避开周一。",
            "大熊猫基地建议早上早些入园。",
        ],
        ctx,
        [],
    )
    assert "武侯祠与杜甫草堂周一闭馆，需提前确认开放状态。" not in kept
    assert "大熊猫基地周一闭园。" not in kept
    assert "故宫博物院周一常规闭馆，建议避开周一。" in kept
    assert "大熊猫基地建议早上早些入园。" in kept


def test_clean_tips_and_meal_time_of_day_hygiene() -> None:
    """Markdown outlines, night/breakfast lunch wording, and morning night-view tips are cleaned."""
    dirty_outline = (
        "### 3天2夜自由行建议 Day 1：春熙路＋太古里逛街 → 人民公园老茶馆 → "
        "红油抄手／串串香夜市 Day 2：大熊猫基地 → 武侯祠 → 锦里古街（可预订【川剧门票】）"
    )
    cleaned_tip = _clean_sight_tips(dirty_outline, [])
    assert "###" not in cleaned_tip
    assert "自由行建议" not in cleaned_tip
    assert "Day 1" not in cleaned_tip
    assert "→" not in cleaned_tip
    assert len(cleaned_tip) >= 6

    guide_messages = [
        _tool_msg(
            "data__search_web",
            {
                "results": [
                    {
                        "title": "成都春熙路攻略",
                        "snippet": dirty_outline + "\n春熙路周边潮流街区与太古里古建相映成趣，适合下午逛街喝茶。",
                    }
                ]
            },
            "search_cd",
        )
    ]
    extracted = _extract_guide_tip_for_place("春熙路", guide_messages, [], destination="成都")
    assert "###" not in extracted
    assert "自由行建议" not in extracted
    assert "→" not in extracted

    ctx = _lhasa_ctx()
    meal_night = normalize_meal_tip(
        {"meal_tip": "在宽窄巷子周边尝试当地特色小吃，品尝正宗串串香，感受成都夜晚的热闹氛围。"},
        ctx,
        messages=[],
        sights=[{"name": "宽窄巷子", "tips": ""}],
    )
    assert "夜晚" not in meal_night
    assert "串串香" in meal_night

    meal_breakfast = normalize_meal_tip(
        {"meal_tip": "推荐品尝八廓街附近的藏面与甜茶，体验当地早餐风味。"},
        ctx,
        messages=[],
        sights=[{"name": "八廓街", "tips": ""}],
    )
    assert "早餐" not in meal_breakfast
    assert "藏面" in meal_breakfast

    day_items = [
        {
            "time_slot": "08:30-11:05",
            "title": "布达拉宫",
            "kind": "attraction",
            "tips": "需提前预约，建议上午入园避开人流，登顶俯瞰拉萨全景与宗角禄康公园夜景倒影。",
        },
        {
            "time_slot": "12:00-13:00",
            "title": "午餐（就近自选）",
            "kind": "meal",
            "tips": "推荐品尝罗布林卡附近的藏餐与奶茶，感受夜晚拉萨的宁静氛围，现场按口味自选。",
        },
        {
            "time_slot": "13:00-16:00",
            "title": "扎基寺",
            "kind": "attraction",
            "tips": "拉萨守护神寺庙，适合傍晚前往参拜，体验独特的宗教文化与民俗风情。",
        },
    ]
    _sanitize_scheduled_day_tips(day_items, other_day_sights=[])
    assert "夜景倒影" not in day_items[0]["tips"]
    assert "夜景" not in day_items[0]["tips"]
    assert "俯瞰拉萨全景" in day_items[0]["tips"]
    assert "夜晚" not in day_items[1]["tips"]
    assert "藏餐与奶茶" in day_items[1]["tips"]
    assert "傍晚" not in day_items[2]["tips"]
    assert "宗教文化" in day_items[2]["tips"]


def test_normalize_multi_day_sight_choices_marks_late_day0_for_flight_preferred() -> None:
    """Morning-critical sight moves off Day 1 when flight_preferred outbound is pending."""
    ctx = _lhasa_ctx()
    raw_plan = {
        "days": [
            {"sights": [{"name": "布达拉宫", "tips": "需预约"}, {"name": "大昭寺", "tips": "转经"}]},
            {"sights": [{"name": "哲蚌寺", "tips": "三大寺"}, {"name": "小昭寺", "tips": "大昭寺旁"}]},
            {"sights": [{"name": "色拉寺", "tips": "辩经"}, {"name": "八廓街", "tips": "老城"}]},
            {"sights": [{"name": "罗布林卡", "tips": "园林"}, {"name": "扎基寺", "tips": "民俗"}]},
        ],
        "notes": [],
    }
    days_sights, _, _, _ = normalize_multi_day_sight_choices(raw_plan, ctx, messages=[])
    assert all(s["name"] != "布达拉宫" for s in days_sights[0])
    assert any(s["name"] == "布达拉宫" for day in days_sights[1:] for s in day)
