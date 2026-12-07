"""Tests for Phase 2 domestic holiday/booking rules, lodging centroid, door-to-door compare, and ICS alerts."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

from agent.itinerary.domestic_rules import (
    collect_booking_alerts,
    inspect_travel_dates,
)
from agent.itinerary.exports import TZ, format_booking_reminders_ics
from agent.itinerary.lodging_advisor import (
    analyze_lodging_centroid,
    pick_hotel_anchor_for_query,
)
from agent.itinerary.transport_compare import build_door_to_door_comparison


def test_inspect_travel_dates_detects_holidays_and_workday_adjustments():
    # 2026 国庆节 10-01 ~ 10-07 + 10-10 调休上班
    res = inspect_travel_dates("2026-10-01", 3)
    assert res["peak_level"] == "holiday"
    assert any(h["name"] == "国庆节" for h in res["holidays"])
    assert any("法定节假日" in tip or "错峰" in tip for tip in res["crowd_tips"])

    adj = inspect_travel_dates("2026-10-09", 3)
    assert any(a["date"] == "2026-10-10" and "调休" in a["note"] for a in adj["workday_adjustments"])

    # 2027 春节 + 工作日
    spring = inspect_travel_dates("2027-02-05", 2)
    assert spring["peak_level"] == "holiday"
    assert any(h["name"] == "春节" for h in spring["holidays"])

    normal = inspect_travel_dates("2026-11-18", 2)
    assert normal["peak_level"] == "normal"


def test_collect_booking_alerts_handles_monday_closure_and_holiday_exception():
    # 2026-10-12 is Monday (non-holiday) -> 故宫闭馆冲突
    # 2026-10-05 is Monday during 国庆节 -> holidays_excepted=True, no closure conflict
    # 莫高窟 -> advance_days=30
    itinerary_conflict = {
        "request_summary": {"destination": "北京"},
        "days": [
            {
                "day": 1,
                "date": "2026-10-12",
                "city": "北京",
                "items": [{"title": "故宫博物院", "kind": "attraction"}],
            }
        ],
    }
    alerts_conflict = collect_booking_alerts(itinerary_conflict, today=date(2026, 10, 4))
    assert len(alerts_conflict) == 1
    assert alerts_conflict[0]["id"] == "gugong"
    assert alerts_conflict[0]["closed_conflict"] is True
    assert alerts_conflict[0]["book_on_date"] == "2026-10-05"
    assert alerts_conflict[0]["urgent"] is True
    assert alerts_conflict[0]["status_label"] == "闭馆冲突"

    itinerary_holiday = {
        "request_summary": {"destination": "北京"},
        "days": [
            {
                "day": 1,
                "date": "2026-10-05",
                "city": "北京",
                "items": [{"title": "中国国家博物馆", "kind": "attraction"}],
            },
            {
                "day": 2,
                "date": "2026-10-06",
                "city": "敦煌",
                "items": [{"title": "敦煌莫高窟", "kind": "attraction"}],
            },
        ],
    }
    alerts_ok = collect_booking_alerts(itinerary_holiday, today=date(2026, 9, 20))
    by_id = {row["id"]: row for row in alerts_ok}
    assert by_id["national_museum"]["closed_conflict"] is False
    assert by_id["national_museum"]["release_time"] == "17:00"
    assert by_id["national_museum"]["book_on_date"] == "2026-09-28"
    assert by_id["mogao"]["advance_days"] == 30
    assert by_id["mogao"]["book_on_date"] == "2026-09-06"


def test_format_booking_reminders_ics_standalone_and_merged():
    run = {"run_id": "run-ics-p2", "query": "北京国庆三日游"}
    itin = {
        "title": "北京国庆三日游",
        "destination": "北京",
        "request_summary": {"destination": "北京"},
        "days": [
            {
                "day": 1,
                "date": "2026-10-02",
                "city": "北京",
                "items": [
                    {"title": "故宫博物院", "kind": "attraction", "time_slot": "09:00-12:00"},
                ],
            }
        ],
    }
    exported_at = datetime(2026, 9, 24, 12, 0, tzinfo=TZ)
    standalone = format_booking_reminders_ics(run, itin, exported_at=exported_at, include_itinerary=False)
    assert standalone.content.startswith("BEGIN:VCALENDAR")
    assert standalone.event_count == 1
    assert "BEGIN:VALARM" in standalone.content
    assert "TRIGGER:-PT60M" in standalone.content
    assert "DTSTART;TZID=Asia/Shanghai:20260925T200000" in standalone.content
    for line in standalone.content.split("\r\n"):
        assert len(line.encode("utf-8")) <= 75

    merged = format_booking_reminders_ics(run, itin, exported_at=exported_at, include_itinerary=True)
    assert merged.event_count >= 2
    assert "抢票预约：" in merged.content
    assert "故宫博物院" in merged.content


def test_lodging_centroid_advisor_picks_anchor_and_ranks_flyai_hotels():
    anchor = pick_hotel_anchor_for_query("去成都看大熊猫和宽窄巷子", "成都", {"preferences": ["亲子"]})
    assert anchor

    itin = {
        "destination": "成都",
        "request_summary": {"destination": "成都", "start_date": "2026-12-10", "end_date": "2026-12-11"},
        "days": [
            {
                "day": 1,
                "items": [
                    {"title": "成都站", "kind": "transport", "geo": {"lng": 104.073, "lat": 30.696}},
                    {"title": "宽窄巷子", "kind": "attraction", "geo": {"lng": 104.053, "lat": 30.663}},
                    {"title": "武侯祠", "kind": "attraction", "geo": {"lng": 104.048, "lat": 30.646}},
                    {"title": "春熙路", "kind": "attraction", "geo": {"lng": 104.081, "lat": 30.654}},
                ],
            }
        ],
    }
    msgs = [
        {
            "role": "tool",
            "content": json.dumps({
                "ok": True,
                "tool": "data__flyai_hotels",
                "meta": {"fetched_at": datetime.now(UTC).isoformat()},
                "data": json.dumps({
                    "hotels": [
                        {
                            "name": "天府远郊酒店",
                            "price_cny": 220,
                            "nearby_poi": "双流",
                            "geo": {"lng": 103.92, "lat": 30.57},
                            "url": "https://example.com/h1",
                        },
                        {
                            "name": "中心优选酒店",
                            "price_cny": 350,
                            "check_in_date": "2026-12-10",
                            "check_out_date": "2026-12-11",
                            "nearby_poi": "春熙路",
                            "geo": {"lng": 104.061, "lat": 30.654},
                            "url": "https://example.com/h2",
                        },
                    ]
                }),
            }),
        }
    ]
    advice = analyze_lodging_centroid(itin, msgs)
    assert advice is not None
    assert advice["sight_count"] == 3
    assert advice["anchor_name"] in {"宽窄巷子", "武侯祠", "春熙路"}
    assert len(advice["hotels"]) == 2
    assert advice["hotels"][0]["name"] == "中心优选酒店"
    assert advice["hotels"][0]["price_cny"] == 350
    assert advice["hotels"][1]["price_cny"] is None


def test_door_to_door_comparison_weighs_rail_vs_flight_buffers():
    departure = "2026-10-01"
    itin = {
        "request_summary": {"origin": "上海", "destination": "北京", "start_date": departure},
        "days": [{"date": departure}],
        "transport": [
            {
                "mode": "高铁",
                "day_index": 0,
                "from_name": "上海虹桥",
                "to_name": "北京南",
                "duration_min": 270,
                "fare_cny": 553,
                "summary": "G2 上海虹桥→北京南",
                "source": {"kind": "inference"},
            }
        ],
    }
    msgs = [
        {
            "role": "tool",
            "content": json.dumps({
                "ok": True,
                "tool": "data__flyai_flights",
                "data": json.dumps({
                    "origin": "上海",
                    "destination": "北京",
                    "dep_date": departure,
                    "flights": [
                        {
                            "airline": "中国国航",
                            "flight_no": "CA1502",
                            "dep_airport": "PVG",
                            "dep_time": "09:00",
                            "dep_datetime": departure + "T09:00:00",
                            "duration_min": 145,
                            "price_cny": 780,
                        }
                    ]
                }),
            }),
        }
    ]
    comp = build_door_to_door_comparison(itin, msgs)
    assert comp is not None
    assert comp["has_flight_quote"] is True
    by_mode = {o["mode"]: o for o in comp["options"]}
    assert by_mode["rail"]["door_to_door_min"] == 270 + 105
    assert by_mode["rail"]["verified"] is False
    assert "规划估算" in by_mode["rail"]["label"]
    assert by_mode["flight"]["door_to_door_min"] == 145 + 205
    assert "driving" in by_mode
    assert comp["recommended_mode"] == "flight"


def test_transport_quotes_require_matching_departure_date_and_direction():
    departure = "2026-10-01"
    itinerary = {
        "request_summary": {"origin": "上海", "destination": "北京", "start_date": departure},
        "days": [{"date": departure}, {"date": "2026-10-02"}],
    }

    def result(tool, data):
        return {"role": "tool", "content": json.dumps({"ok": True, "tool": tool, "data": data})}

    def train(code, day, origin, destination, minutes, fare):
        return {"start_train_code": code, "start_date": day, "from_station": origin,
                "to_station": destination, "lishi": minutes,
                "prices": [{"seat_name": "二等座", "num": "有", "price": fare}]}

    def flight(code, day, origin, destination, fare, **details):
        return result("data__flyai_flights", {
            "origin": origin, "destination": destination, "dep_date": day,
            "flights": [{"flight_no": code, "price_cny": fare, "duration_min": 135, **details}],
        })

    messages = [
        result("rail__get-tickets", {"trains": [
            train("G1", departure, "北京南", "上海虹桥", "01:00", 101),
            train("G2", "2026-10-02", "上海虹桥", "北京南", "01:30", 202),
            train("G3", None, "上海虹桥", "北京南", "02:00", 303),
            train("G4", departure, "上海虹桥", "北京南", "04:30", 490),
        ]}),
        flight("CA1", departure, "北京", "上海", 100),
        flight("CA2", "2026-10-02", "上海", "北京", 200),
        flight("CA3", "", "上海", "北京", 300),
        flight("CA4", departure, "上海", "北京", 400, dep_city="北京", arr_city="上海"),
        flight("CA5", departure, "上海", "北京", 500, dep_datetime="2026-10-02T09:00:00"),
        flight("CA6", departure, "上海", "北京", 600, dep_datetime=departure + "T09:00:00"),
    ]
    options = {row["mode"]: row for row in build_door_to_door_comparison(itinerary, messages)["options"]}
    assert options["rail"]["sample"].startswith("G4 ")
    assert options["rail"]["cost_cny"] == 490
    assert "12306 核验" in options["rail"]["label"]
    assert "CA6" in options["flight"]["sample"]
    assert options["flight"]["cost_cny"] == 600


def test_flyai_normalized_round_trip_keeps_actual_quote_direction():
    from agent.integrations.flyai import _normalize_flights

    departure = "2026-10-01"
    args = {"origin": "上海", "destination": "北京", "dep_date": departure, "back_date": departure}

    def quote(code, origin, destination, cost):
        return {
            "ticketPrice": cost, "totalDuration": 120,
            "journeys": [{"segments": [{
                "marketingTransportNo": code, "depCityName": origin, "arrCityName": destination,
                "depDateTime": departure + "T09:00:00",
            }]}],
        }

    data = _normalize_flights({"data": {"itemList": [
        quote("CA101", "北京", "上海", 100),
        quote("CA202", "上海", "北京", 525),
    ]}}, args, limit=2)
    messages = [{"role": "tool", "content": json.dumps({"ok": True, "tool": "data__flyai_flights", "data": data})}]
    itinerary = {"request_summary": {"origin": "上海", "destination": "北京", "start_date": departure}}
    comparison = build_door_to_door_comparison(itinerary, messages)
    option = next(row for row in comparison["options"] if row["mode"] == "flight")
    assert "CA202" in option["sample"]
    assert option["cost_cny"] == 525
