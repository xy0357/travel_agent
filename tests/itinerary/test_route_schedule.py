"""Timing checks use only sourced, directed route legs."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.routes import (
    _demote_inconsistent_amap_route_facts,
    _verify_route_coverage,
)
from agent.itinerary.schedule import (
    ordered_route_edges,
    route_schedule_check,
    stable_leg_id,
)
from agent.itinerary.validation import (
    check_itinerary,
    fit_flexible_arrival,
    normalize_fixed_time_claims,
)
from agent.schemas import Itinerary
from tests.conftest import tool_call


def _planned(*, next_start="10:10-11:00", route_duration=50, next_fixed=False):
    payload = {
        "answer": "杭州行程",
        "request_summary": {"destination": "杭州", "travelers": 2},
        "map_places": [
            {"id": "poi-a", "name": "西湖", "geo": {"lng": 120.1, "lat": 30.1}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-a"}},
            {"id": "poi-b", "name": "灵隐寺", "geo": {"lng": 120.2, "lat": 30.2}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-b"}},
        ],
        "transport": [
            {"mode": "transit", "from_name": "西湖", "to_name": "灵隐寺", "from_place_id": "poi-a", "to_place_id": "poi-b", "leg_id": stable_leg_id(0, "2026-10-16", "poi-a", "poi-b", "transit"), "duration_min": route_duration, "day_index": 0, "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route-a-b"}},
        ],
        "days": [
            {"date": "2026-10-16", "items": [
                {"time_slot": "09:00-10:00", "title": "西湖", "kind": "attraction", "place_ids": ["poi-a"], "source": {"kind": "knowledge"}},
                {"time_slot": next_start, "title": "灵隐寺", "kind": "attraction", "place_ids": ["poi-b"], "fixed_time": next_fixed, "source": {"kind": "tool" if next_fixed else "knowledge"}},
            ]},
        ],
    }
    return payload


def _ordered_group_plan():
    payload = _planned()
    names = ["豫园", "城隍庙", "南京路步行街", "外滩"]
    payload["map_places"] = [
        {"id": f"poi-{index}", "name": name, "geo": {"lng": 121.4 + index * .001, "lat": 31.2},
         "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": f"geo-{index}"}}
        for index, name in enumerate(names)
    ]
    payload["days"][0]["items"] = [
        {"title": "豫园&城隍庙", "time_slot": "09:00-10:00", "place_ids": ["poi-1", "poi-0"], "source": {"kind": "knowledge"}},
        {"title": "南京路步行街&外滩", "time_slot": "11:00-12:00", "place_ids": ["poi-3", "poi-2"], "source": {"kind": "knowledge"}},
    ]
    payload["transport"] = [
        {"mode": "walking", "from_name": names[index], "to_name": names[index + 1],
         "from_place_id": f"poi-{index}", "to_place_id": f"poi-{index + 1}",
         "duration_min": 10, "day_index": 0,
         "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": f"route-{index}"}}
        for index in range(3)
    ]
    return payload


def test_requested_day_count_is_checked_before_other_fact_claims():
    raw = _planned()
    raw["request_summary"].update(start_date="2026-10-16", end_date="2026-10-17")
    raw["days"] = [
        {**deepcopy(raw["days"][0]), "date": f"2026-10-{16 + offset}"}
        for offset in range(4)
    ]

    checked = check_itinerary(raw, query="2026-10-16至2026-10-17杭州两天，2人")

    error = next(error for error in checked["field_errors"] if error["code"] == "request_day_count")
    assert error["path"] == "/days"
    assert error["expected"] == 2 and error["actual"] == 4
    assert checked["valid"] is False


def test_requested_dates_cannot_be_reversed_or_replaced():
    raw = _planned()
    raw["request_summary"].update(start_date="2026-10-16", end_date="2026-10-17")
    raw["days"] = [
        {**deepcopy(raw["days"][0]), "date": "2026-10-17"},
        {**deepcopy(raw["days"][0]), "date": "2026-10-16"},
    ]

    checked = check_itinerary(raw, query="2026-10-16至2026-10-17杭州两天，2人")

    errors = [error for error in checked["field_errors"] if error["code"] == "request_date_mismatch"]
    assert [(error["path"], error["actual"], error["expected"]) for error in errors] == [
        ("/days/0/date", "2026-10-17", "2026-10-16"),
        ("/days/1/date", "2026-10-16", "2026-10-17"),
    ]


@pytest.mark.parametrize("kind", ["walk", "walking", "步行"])
def test_walking_transfer_does_not_create_a_third_sight_or_fake_route(kind):
    from agent.itinerary.experience import sight_count
    from agent.itinerary.schedule import required_transport

    raw = _planned(next_start="11:10-12:00", route_duration=50)
    raw["days"][0]["items"].insert(1, {
        "title": "西湖步行至灵隐寺", "kind": kind, "time_slot": "10:00-11:00",
        "duration_min": 60, "source": {"kind": "inference"},
    })
    assert sight_count(raw["days"][0]["items"]) == 2
    itinerary = Itinerary.model_validate(raw)
    assert [(r.from_name, r.to_name) for r in required_transport(itinerary)] == [("西湖", "灵隐寺")]
    assert route_schedule_check(itinerary) == ([], [])


@pytest.mark.parametrize("title,window", [("上海虹桥站→杭州东站", "08:00-09:00"),
                                         ("杭州东站→上海虹桥站", "18:00-19:00")])
def test_same_day_rail_activity_without_origin_still_resolves_its_local_station(title, window):
    from agent.itinerary.schedule import ordered_item_places

    raw = _planned()
    raw["request_summary"].update(start_date="2026-10-16", end_date="2026-10-16")
    raw["days"][0]["items"] = [{"title": title, "kind": "rail", "time_slot": window,
                                "source": {"kind": "inference"}}]
    itinerary = Itinerary.model_validate(raw)
    places, reason = ordered_item_places(itinerary, itinerary.days[0].items[0])
    assert reason is None
    assert [place.name for place in places] == ["杭州东站"]


def test_ordered_groups_check_only_three_real_edges():
    itinerary = Itinerary.model_validate(_ordered_group_plan())
    assert route_schedule_check(itinerary) == ([], [])


def test_missing_internal_group_edge_is_not_hidden_by_cross_item_route():
    raw = _ordered_group_plan()
    raw["transport"].pop(0)
    conflicts, warnings = route_schedule_check(Itinerary.model_validate(raw))
    assert not conflicts
    assert [(warning["from_place_id"], warning["to_place_id"]) for warning in warnings] == [("poi-0", "poi-1")]
    assert warnings[0]["related_paths"] == ["/days/0/items/0/time_slot"]


def test_internal_group_route_sum_must_fit_shared_window_with_buffers():
    raw = _ordered_group_plan()
    raw["days"][0]["items"] = [{
        "title": "豫园&城隍庙&南京路步行街&外滩", "time_slot": "09:00-10:00",
        "place_ids": [f"poi-{index}" for index in range(4)], "fixed_time": True,
        "source": {"kind": "knowledge"},
    }]
    for leg in raw["transport"]:
        leg["duration_min"] = 20
    itinerary = Itinerary.model_validate(raw)
    conflicts, warnings = route_schedule_check(itinerary)
    assert not warnings
    assert len(conflicts) == 1
    assert conflicts[0]["code"] == "internal_route_window_insufficient"
    assert conflicts[0]["route_duration_min"] == 60
    assert conflicts[0]["required_min"] > 60
    assert conflicts[0]["available_min"] == 60
    assert conflicts[0]["suggested_changes"] == []
    assert [(leg.duration_min, leg.source.evidence_id) for leg in itinerary.transport] == [(20, f"route-{index}") for index in range(3)]


@pytest.mark.parametrize("wrong_evidence", ["reverse", "other_day", "unscoped_multiday"])
def test_internal_group_does_not_reuse_reverse_or_cross_day_route(wrong_evidence):
    raw = _ordered_group_plan()
    if wrong_evidence == "reverse":
        leg = raw["transport"][0]
        leg["from_place_id"], leg["to_place_id"] = leg["to_place_id"], leg["from_place_id"]
        leg["from_name"], leg["to_name"] = leg["to_name"], leg["from_name"]
    else:
        raw["transport"][0]["day_index"] = 1 if wrong_evidence == "other_day" else None
        raw["days"].append({"date": "2026-10-17", "items": []})
        for place in raw["map_places"]:
            place["day_indexes"] = [0, 1]
    conflicts, warnings = route_schedule_check(Itinerary.model_validate(raw))
    assert not conflicts
    assert any(warning.get("from_place_id") == "poi-0" and warning.get("to_place_id") == "poi-1" for warning in warnings)


def test_unresolved_group_order_is_visible_instead_of_trusting_id_order():
    raw = _ordered_group_plan()
    raw["days"][0]["items"][0]["title"] = "豫园周边散步"
    _, warnings = route_schedule_check(Itinerary.model_validate(raw))
    assert any(warning["code"] == "route_order_unverified" and warning["day_index"] == 0 for warning in warnings)


def test_repeated_group_poi_preserves_return_edge_and_ignores_adjacent_self_edge():
    raw = _ordered_group_plan()
    raw["days"][0]["items"] = [{
        "title": "豫园&豫园&城隍庙&豫园", "time_slot": "09:00-12:00",
        "place_ids": ["poi-0", "poi-1"], "source": {"kind": "knowledge"},
    }]
    conflicts, warnings = route_schedule_check(Itinerary.model_validate(raw))
    assert not conflicts
    assert [(warning["from_place_id"], warning["to_place_id"]) for warning in warnings] == [("poi-1", "poi-0")]


def test_internal_group_rejects_same_named_ambiguous_member():
    raw = _ordered_group_plan()
    raw["map_places"][1]["name"] = "豫园"
    raw["days"][0]["items"][0]["title"] = "豫园&城隍庙"
    _, warnings = route_schedule_check(Itinerary.model_validate(raw))
    assert warnings[0]["code"] == "route_order_unverified"


def test_internal_group_rejects_route_with_wrong_entrance_name_even_when_ids_claim_match():
    raw = _ordered_group_plan()
    raw["transport"][0]["from_name"] = "豫园北门"
    conflicts, warnings = route_schedule_check(Itinerary.model_validate(raw))
    assert not conflicts
    assert any(warning.get("from_place_id") == "poi-0" and warning.get("to_place_id") == "poi-1" for warning in warnings)


def test_parenthetical_route_keeps_parsed_endpoint_order():
    raw = _ordered_group_plan()
    raw["days"][0]["items"][0]["title"] = "步行路线（豫园→城隍庙）"
    assert route_schedule_check(Itinerary.model_validate(raw)) == ([], [])


def test_verified_rail_activity_uses_arrival_or_departure_endpoint_for_route_edges():
    raw = {
        "answer": "成都行程",
        "request_summary": {"origin": "重庆", "destination": "成都", "start_date": "2026-11-24", "end_date": "2026-11-25"},
        "map_places": [
            {"id": "shapingba", "name": "沙坪坝站", "geo": {"lng": 106.45, "lat": 29.55}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-shapingba"}},
            {"id": "chengdu-east", "name": "成都东站", "geo": {"lng": 104.15, "lat": 30.63}, "day_indexes": [0, 1], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-chengdu-east"}},
            {"id": "panda", "name": "成都大熊猫繁育研究基地", "geo": {"lng": 104.08, "lat": 30.73}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-panda"}},
        ],
        "transport": [],
        "days": [{"date": "2026-11-24", "items": [
            {"title": "沙坪坝站至成都东站", "kind": "train", "time_slot": "10:30-11:32", "place_ids": ["chengdu-east"], "source": {"kind": "inference"}},
            {"title": "成都大熊猫繁育研究基地", "kind": "attraction", "time_slot": "13:30-16:30", "place_ids": ["panda"], "source": {"kind": "inference"}},
        ]}, {"date": "2026-11-25", "items": []}],
    }

    edges, warnings = ordered_route_edges(Itinerary.model_validate(raw))

    assert not warnings
    assert [(edge.origin.name, edge.destination.name) for edge in edges] == [
        ("成都东站", "成都大熊猫繁育研究基地"),
    ]


@pytest.mark.parametrize("text, mismatch", [
    ("先去豫园，再去城隍庙。", False),
    ("先游览城隍庙，然后去豫园。", True),
    ("先搜索城隍庙，再点击豫园。", False),
    ("不要先去城隍庙，再去豫园。", False),
])
def test_explicit_user_visit_order_is_checked_against_unique_members(text, mismatch):
    itinerary = Itinerary.model_validate(_ordered_group_plan())
    conflicts, _ = route_schedule_check(itinerary, messages=[{"role": "user", "content": text}])
    errors = [row for row in conflicts if row["code"] == "visit_order_mismatch"]
    assert bool(errors) is mismatch
    if mismatch:
        assert errors[0]["requested_order"] == ["城隍庙", "豫园"]
        assert errors[0]["from_place_id"] == "poi-1"
        assert errors[0]["to_place_id"] == "poi-0"
        assert errors[0]["suggested_changes"] == []


def test_latest_real_user_order_correction_overrides_earlier_and_synthetic_requests():
    messages = [
        {"role": "user", "content": "先去城隍庙，再去豫园。"},
        {"role": "user", "content": "改成先去豫园，然后游览城隍庙。"},
        {"role": "assistant", "content": "先去城隍庙，再去豫园。"},
        {"role": "user", "content": "【局部修正任务】先去城隍庙，再去豫园。"},
        {"role": "user", "content": "【提交前需求清单】先去城隍庙，再去豫园。"},
    ]
    assert route_schedule_check(Itinerary.model_validate(_ordered_group_plan()), messages=messages) == ([], [])
    messages.append({"role": "user", "content": "最后改为先去城隍庙，再游览豫园。"})
    assert any(row["code"] == "visit_order_mismatch" for row in route_schedule_check(Itinerary.model_validate(_ordered_group_plan()), messages=messages)[0])


def test_revisited_or_cross_day_pairs_do_not_create_ambiguous_order_conflicts():
    raw = _ordered_group_plan()
    raw["days"][0]["items"].append({
        "title": "豫园", "time_slot": "15:00-16:00", "place_ids": ["poi-0"], "source": {"kind": "knowledge"},
    })
    messages = [{"role": "user", "content": "先去城隍庙，再去豫园。"}]
    assert not any(row["code"] == "visit_order_mismatch" for row in route_schedule_check(Itinerary.model_validate(raw), messages=messages)[0])
    raw = _ordered_group_plan()
    moved = raw["days"][0]["items"].pop()
    raw["days"].append({"date": "2026-10-17", "items": [moved]})
    messages = [{"role": "user", "content": "先去外滩，再去豫园。"}]
    assert not any(row["code"] == "visit_order_mismatch" for row in route_schedule_check(Itinerary.model_validate(raw), messages=messages)[0])


@pytest.mark.parametrize("title", [
    "豫园、城隍庙、豫园", "豫园，城隍庙，豫园", "豫园,城隍庙,豫园",
    "豫园+城隍庙+豫园", "豫园与城隍庙与豫园", "豫园以及城隍庙以及豫园",
    "豫园及城隍庙及豫园", "豫园和城隍庙和豫园", "豫园 - 城隍庙 - 豫园",
    "步行路线（豫园→城隍庙→豫园）", "步行路线(豫园→城隍庙→豫园)",
    "游览豫园（城隍庙、豫园）", "游览豫园（含城隍庙、豫园）",
])
def test_explicit_separator_revisits_keep_return_route_and_next_item_endpoint(title):
    from agent.itinerary.schedule import ordered_route_edges

    raw = _ordered_group_plan()
    raw["days"][0]["items"][0].update(title=title, time_slot="09:00-10:00")
    raw["days"][0]["items"][1].update(title="南京路步行街", place_ids=["poi-2"])
    raw["transport"] = [raw["transport"][0]]
    itinerary = Itinerary.model_validate(raw)
    edges, order_warnings = ordered_route_edges(itinerary)
    assert not order_warnings
    expected = [("poi-0", "poi-1"), ("poi-1", "poi-0"), ("poi-0", "poi-2")]
    assert [(edge.origin.place_id, edge.destination.place_id) for edge in edges] == expected
    conflicts, warnings = route_schedule_check(itinerary)
    assert not conflicts
    assert [(row["from_place_id"], row["to_place_id"]) for row in warnings] == expected[1:]


def _rail_messages(
    *, evidence_id="train-proof", travel_date="2026-10-16", from_station="深圳北",
    to_station="杭州东", train_code="G101", departure="13:28", arrival="14:00",
    duration=32, fare=100, duplicate_call=False, duplicate_result=False,
):
    args = {
        "date": travel_date,
        "fromStation": from_station,
        "toStation": to_station,
    }
    call = tool_call(evidence_id, "rail__get-tickets", args)
    result = {
        "role": "tool",
        "tool_call_id": evidence_id,
        "content": json.dumps({
            "ok": True,
            "tool": "rail__get-tickets",
            "data": [{
                "start_date": travel_date,
                "arrive_date": travel_date,
                "from_station": from_station,
                "to_station": to_station,
                "start_train_code": train_code,
                "start_time": departure,
                "arrive_time": arrival,
                "lishi": f"{duration // 60:02d}:{duration % 60:02d}",
                "prices": [{"seat_name": "二等座", "price": fare, "num": "有"}],
            }],
        }, ensure_ascii=False),
    }
    messages = [call, result]
    if duplicate_call:
        messages.insert(1, call.copy())
    if duplicate_result:
        messages.append(result.copy())
    return messages


def _add_inbound_rail(payload, *, evidence_id="train-proof", departure_window="13:28-14:00"):
    payload["request_summary"]["origin"] = "深圳"
    payload["transport"].append({
        "mode": "rail", "from_name": "深圳北", "to_name": "杭州东",
        "departure_window": departure_window, "day_index": 0,
        "duration_min": 32, "fare_cny": 100, "summary": "G101 二等座 ¥100/人",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": evidence_id},
    })
    return payload


def _bind_test_rail_evidence(
    payload, leg_index, *, evidence_id, train_code, departure, arrival,
    duration, fare=100,
):
    leg = payload["transport"][leg_index]
    leg["departure_window"] = f"{departure}-{arrival}"
    leg["duration_min"] = duration
    leg["fare_cny"] = fare
    leg["summary"] = f"{train_code}次二等座 ¥{fare}/人"
    leg["source"]["evidence_id"] = evidence_id
    return _rail_messages(
        evidence_id=evidence_id,
        travel_date=payload["days"][leg["day_index"] or 0]["date"],
        from_station=leg["from_name"],
        to_station=leg["to_name"],
        train_code=train_code,
        departure=departure,
        arrival=arrival,
        duration=duration,
        fare=fare,
    )


def test_verified_route_coverage_uses_the_matched_route_mode():
    payload = _planned()
    payload["transport"][0]["mode"] = "walking"
    payload["transport_coverage"] = [{
        "id": "coverage-a-b",
        "day_index": 0,
        "date": "2026-10-16",
        "from_name": "西湖",
        "to_name": "灵隐寺",
        "mode": "transit",
        "kind": "local",
    }]
    itinerary = Itinerary.model_validate(payload)

    _verify_route_coverage(itinerary, [], [])

    coverage = itinerary.transport_coverage[0]
    assert coverage.status == "verified"
    assert coverage.mode == "walking"
    assert coverage.evidence_id == "route-a-b"


def test_inconsistent_route_is_pending_and_does_not_verify_coverage():
    payload = _planned(next_start="12:00-13:00", route_duration=10)
    leg = payload["transport"][0]
    leg.update(distance_km=0.263, fare_cny=5, route_geometry="120.1,30.1;120.2,30.2")
    leg["route_steps"] = [{
        "mode": "walking", "from_name": "西湖", "to_name": "灵隐寺", "duration_min": 10,
        "instruction": "已核验步行路线", "source": leg["source"].copy(),
    }]
    leg["alternatives"] = [{
        "mode": "transit", "from_name": "西湖", "to_name": "灵隐寺",
        "instruction": "已核验备选路线", "source": leg["source"].copy(),
    }]
    payload["days"][0]["items"].insert(1, {
        "time_slot": "10:00-10:10", "title": "西湖→灵隐寺", "kind": "transport",
        "duration_min": 10, "tips": "步行 263 米", "source": leg["source"].copy(),
    })
    payload["transport_coverage"] = [{
        "id": "coverage-a-b", "day_index": 0, "date": "2026-10-16",
        "from_name": "西湖", "to_name": "灵隐寺", "mode": "transit",
        "kind": "local", "status": "verified", "evidence_id": "route-a-b",
    }]
    itinerary = Itinerary.model_validate(payload)
    issues = []

    assert _demote_inconsistent_amap_route_facts(itinerary, issues)
    _verify_route_coverage(itinerary, [], issues)

    parent = itinerary.transport[0]
    assert parent.source.kind == "knowledge"
    assert parent.source.evidence_id is None
    assert parent.distance_km is None and parent.duration_min is None and parent.fare_cny is None
    assert parent.route_geometry is None
    assert all(
        step.source.kind == "knowledge" and step.source.evidence_id is None
        and step.duration_min is None and "重新查询" in step.instruction
        for step in [*parent.route_steps, *parent.alternatives]
    )
    assert itinerary.transport_coverage[0].status == "pending"
    assert itinerary.transport_coverage[0].evidence_id is None
    assert itinerary.days[0].items[1].source.kind == "knowledge"
    assert "待核验" in itinerary.days[0].items[1].tips
    assert "route_fact_unverified: transport[0]" in issues
    assert any("直线距离" in note for note in itinerary.unconfirmed)
    assert not _demote_inconsistent_amap_route_facts(itinerary, issues)
    assert issues.count("route_fact_unverified: transport[0]") == 1


@pytest.mark.parametrize("distance,second_source", [(16, "tool"), (0.263, "inference")])
def test_route_is_not_demoted_without_a_proven_distance_conflict(distance, second_source):
    payload = _planned(next_start="12:00-13:00", route_duration=10)
    payload["transport"][0]["distance_km"] = distance
    payload["map_places"][1]["source"] = {"kind": second_source}
    itinerary = Itinerary.model_validate(payload)
    issues = []

    assert not _demote_inconsistent_amap_route_facts(itinerary, issues)
    _verify_route_coverage(itinerary, [], issues)

    assert itinerary.transport[0].source.kind == "tool"
    assert itinerary.transport[0].source.evidence_id == "route-a-b"
    assert not any(issue.startswith("route_fact_unverified:") for issue in issues)


@pytest.mark.asyncio
async def test_repair_limit_keeps_inconsistent_route_pending(monkeypatch):
    from types import SimpleNamespace

    from agent.itinerary.pipeline import finalize_output
    from agent.runtime import orchestrator
    from scripts.evaluation.evaluate_travel_prompts import quality_report

    payload = _planned(next_start="12:00-13:00", route_duration=10)
    for item in payload["days"][0]["items"]:
        item["tips"] = "按实际开放情况游览并预留休息时间。"
    leg = payload["transport"][0]
    leg.update(mode="walking", distance_km=0.263, summary="步行路线约263米，耗时10分钟。",
               departure_window="10:00-10:10")
    leg["source"]["note"] = "查询返回 600 秒、263 米"
    leg["route_steps"] = [{
        "mode": "walking", "from_name": "西湖", "to_name": "灵隐寺",
        "instruction": "按地图提供的步行路线前往目的地。", "source": {"kind": "knowledge"},
    }]
    leg["alternatives"] = [{
        "mode": "transit", "from_name": "西湖", "to_name": "灵隐寺",
        "instruction": "备选交通方案需进一步确认。", "source": {"kind": "knowledge"},
    }]
    query = "杭州当天游览西湖和灵隐寺"
    messages = [{"role": "user", "content": query}]
    for name, coordinates, evidence_id in (
        ("西湖", "120.1,30.1", "geo-a"), ("灵隐寺", "120.2,30.2", "geo-b"),
    ):
        messages.extend([
            tool_call(evidence_id, "data__amap_geocode", {"address": name, "city": "杭州"}),
            {"role": "tool", "tool_call_id": evidence_id, "content": json.dumps({
                "ok": True, "tool": "data__amap_geocode", "data": [{
                    "name": name, "formatted_address": "杭州市" + name,
                    "location": coordinates, "level": "兴趣点",
                }],
            }, ensure_ascii=False)},
        ])
    messages.extend([
        tool_call("route-a-b", "data__amap_route", {
            "origin": "120.1,30.1", "destination": "120.2,30.2", "mode": "walking", "city": "杭州",
        }),
        {"role": "tool", "tool_call_id": "route-a-b", "content": json.dumps({
            "ok": True, "tool": "data__amap_route", "data": {
                "mode": "walking", "routes": [{"duration_s": 600, "distance_m": 263}],
            },
        }, ensure_ascii=False)},
    ])
    candidate, _ = finalize_output(payload, messages, render_answer=True)
    checked = check_itinerary(candidate, query=query, messages=messages)
    assert [error["code"] for error in checked["field_errors"]] == ["route_distance_inconsistent"]
    monkeypatch.setattr(orchestrator, "_finish", lambda *args, **kwargs: {
        "status": "submitted", "itinerary": kwargs["itinerary_raw"], "issues": kwargs["issues"],
    })
    monkeypatch.setattr(orchestrator, "_run_end_fields", lambda *args, **kwargs: {})

    result = await orchestrator._finish_repair_limit(
        query=query, messages=messages, candidates=SimpleNamespace(payloads={"draft": candidate}),
        repair=SimpleNamespace(
            budget_fallback=None, candidate_id="draft", errors=checked["field_errors"], attempts=2,
            repeated_manual_transfer_conflict_paths=lambda: set(),
        ),
        registry=None, trace=SimpleNamespace(event=lambda *args, **kwargs: None), guard=None,
        step=1, plan=None, memory_run=None, provider=SimpleNamespace(name="ollama"),
    )

    assert result is not None
    retained = result["itinerary"]["transport"][0]
    assert retained["source"]["kind"] == "knowledge"
    assert retained["source"]["evidence_id"] is None and retained["distance_km"] is None
    assert "route_fact_unverified: transport[0]" in result["issues"]
    assert "no_route_fact_issues" in quality_report(result, {}, [], messages)["content"]["gate_failures"]


def test_route_coverage_does_not_match_a_different_endpoint():
    payload = _planned()
    payload["transport"][0]["mode"] = "walking"
    payload["transport_coverage"] = [{
        "id": "coverage-a-c",
        "day_index": 0,
        "date": "2026-10-16",
        "from_name": "西湖",
        "to_name": "杭州东站",
        "mode": "transit",
        "kind": "local",
    }]
    itinerary = Itinerary.model_validate(payload)

    _verify_route_coverage(itinerary, [], [])

    coverage = itinerary.transport_coverage[0]
    assert coverage.status == "pending"
    assert coverage.mode == "transit"
    assert coverage.evidence_id is None


def test_fifty_minute_route_with_only_ten_minutes_reports_deficit_and_evidence():
    itinerary = Itinerary.model_validate(_planned())
    conflicts, warnings = route_schedule_check(itinerary)
    assert not warnings
    assert len(conflicts) == 1
    conflict = conflicts[0]
    assert conflict["code"] == "gap_insufficient"
    assert conflict["route_duration_min"] == 50
    assert conflict["required_min"] == 60
    assert conflict["available_min"] == 10
    assert conflict["deficit_min"] == 50
    assert conflict["evidence_id"] == "route-a-b"


def test_zero_gap_is_conflict_and_validator_exposes_structured_issue():
    checked = check_itinerary(_planned(next_start="10:00-11:00"))
    errors = [error for error in checked["field_errors"] if error["code"] == "gap_insufficient"]
    assert errors and errors[0]["available_min"] == 0
    assert not checked["valid"]


def test_flexible_gap_is_fitted_without_changing_verified_route_or_duration():
    payload = _planned(next_start="10:00-11:00", route_duration=62)
    result = fit_flexible_arrival(payload)
    assert result["days"][0]["items"][1]["time_slot"] == "11:12-12:12"
    assert result["transport"] == payload["transport"]
    assert payload["days"][0]["items"][1]["time_slot"] == "10:00-11:00"
    assert route_schedule_check(Itinerary.model_validate(result))[0] == []
    assert fit_flexible_arrival(result) == result


def test_flexible_gap_never_moves_fixed_appointment():
    payload = _planned(next_start="10:00-11:00", route_duration=62, next_fixed=True)
    assert fit_flexible_arrival(payload) == payload


def test_fixed_later_plan_can_shorten_only_an_unlocked_visit():
    payload = _planned(next_start="13:00-14:00", route_duration=107, next_fixed=True)
    payload["days"][0]["items"][0]["time_slot"] = "09:00-12:00"
    result = fit_flexible_arrival(payload)
    assert result["days"][0]["items"][0]["time_slot"] == "09:00-11:03"
    assert result["days"][0]["items"][0]["duration_min"] == 123
    assert result["days"][0]["items"][1] == payload["days"][0]["items"][1]
    assert result["transport"] == payload["transport"]
    assert route_schedule_check(Itinerary.model_validate(result))[0] == []
    assert fit_flexible_arrival(result) == result


def test_shortening_never_violates_a_locked_visit_or_minimum_duration():
    payload = _planned(next_start="13:00-14:00", route_duration=107, next_fixed=True)
    payload["days"][0]["items"][0].update(time_slot="09:00-12:00", fixed_time=True)
    assert fit_flexible_arrival(payload) == payload
    too_short = _planned(next_start="10:10-11:00", route_duration=50, next_fixed=True)
    assert fit_flexible_arrival(too_short) == too_short


def test_sourced_route_distance_cannot_be_shorter_than_its_verified_endpoints():
    raw = _planned(next_start="12:00-13:00")
    raw["transport"][0]["distance_km"] = 1
    conflicts, _ = route_schedule_check(Itinerary.model_validate(raw))
    assert conflicts[0]["code"] == "route_distance_inconsistent"
    assert conflicts[0]["straight_line_km"] > 10
    raw["map_places"][1]["coordinate_system"] = "WGS84"
    conflicts, _ = route_schedule_check(Itinerary.model_validate(raw))
    assert conflicts[0]["code"] == "route_distance_inconsistent"
    assert conflicts[0]["straight_line_km"] > 10
    raw["transport"][0]["distance_km"] = 14
    conflicts, _ = route_schedule_check(Itinerary.model_validate(raw))
    assert not any(conflict["code"] == "route_distance_inconsistent" for conflict in conflicts)


def test_short_sourced_route_cannot_hide_large_distance_mismatch_in_fixed_tolerance():
    raw = _planned(next_start="12:00-13:00")
    raw["map_places"][1]["geo"] = {"lng": 120.1, "lat": 30.118}
    raw["transport"][0]["distance_km"] = 0.6

    conflicts, _ = route_schedule_check(Itinerary.model_validate(raw))

    assert conflicts[0]["code"] == "route_distance_inconsistent"
    assert 1.9 < conflicts[0]["straight_line_km"] < 2.1


def test_reasonable_short_route_distance_is_not_rejected():
    raw = _planned(next_start="12:00-13:00")
    raw["map_places"][1]["geo"] = {"lng": 120.1, "lat": 30.118}
    raw["transport"][0]["distance_km"] = 1.8

    conflicts, _ = route_schedule_check(Itinerary.model_validate(raw))

    assert not any(conflict["code"] == "route_distance_inconsistent" for conflict in conflicts)


def test_meal_time_is_not_counted_as_transfer_time():
    payload = _planned(next_start="12:10-13:00", route_duration=50)
    payload["days"][0]["items"].insert(1, {
        "time_slot": "10:00-11:00", "title": "午餐", "kind": "meal", "source": {"kind": "knowledge"},
    })
    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload))
    assert not conflicts


def test_explicit_transport_activity_window_is_not_double_counted():
    payload = _planned(next_start="11:00-12:00", route_duration=50)
    payload["days"][0]["items"].insert(1, {
        "time_slot": "10:00-10:40", "title": "乘坐公交前往灵隐寺", "kind": "transport", "source": {"kind": "knowledge"},
    })
    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload))
    assert conflicts[0]["available_min"] == 40
    assert conflicts[0]["deficit_min"] == 20


def test_fixed_appointment_is_never_suggested_to_move():
    itinerary = Itinerary.model_validate(_planned(next_fixed=True))
    conflicts, _ = route_schedule_check(itinerary)
    assert conflicts
    assert all(change["kind"] != "shift_later_items" for change in conflicts[0]["suggested_changes"])


def test_unknown_route_duration_is_warning_not_a_feasibility_claim():
    payload = _planned(route_duration=None)
    itinerary = Itinerary.model_validate(payload)
    conflicts, warnings = route_schedule_check(itinerary)
    assert not conflicts
    assert warnings[0]["code"] == "route_duration_unverified"


def test_same_named_places_are_associated_by_id_not_title():
    payload = _planned(next_start="11:30-12:00", route_duration=20)
    payload["map_places"].append({"id": "poi-c", "name": "西湖", "geo": {"lng": 120.3, "lat": 30.3}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-c"}})
    payload["days"][0]["items"][1]["place_ids"] = ["poi-b"]
    itinerary = Itinerary.model_validate(payload)
    conflicts, warnings = route_schedule_check(itinerary)
    assert not warnings and not conflicts


def test_cross_day_locations_are_not_compared_as_same_day_gap():
    payload = _planned()
    payload["days"][0]["items"] = [payload["days"][0]["items"][0]]
    payload["days"].append({"date": "2026-10-17", "items": [payload["days"][0]["items"][0] | {"title": "灵隐寺", "place_ids": ["poi-b"], "time_slot": "09:00-10:00"}]})
    payload["map_places"][1]["day_indexes"] = [1]
    itinerary = Itinerary.model_validate(payload)
    conflicts, warnings = route_schedule_check(itinerary)
    assert not conflicts and not warnings


def test_stable_leg_id_is_directed_and_mode_sensitive():
    forward = stable_leg_id(0, "2026-10-16", "poi-a", "poi-b", "transit")
    assert forward == stable_leg_id(0, "2026-10-16", "poi-a", "poi-b", "transit")
    assert forward != stable_leg_id(0, "2026-10-16", "poi-b", "poi-a", "transit")
    assert forward != stable_leg_id(0, "2026-10-16", "poi-a", "poi-b", "walking")


def test_validation_keeps_legacy_response_shape_when_no_route_warning(sample_itinerary):
    result = check_itinerary(sample_itinerary)
    assert "warnings" not in result


def test_verified_train_arrival_cannot_follow_first_destination_activity():
    payload = _planned(next_start="11:30-12:00", route_duration=20)
    payload["request_summary"]["origin"] = "广东省 / 深圳市"
    payload["transport"].append({
        "mode": "rail", "from_name": "深圳北", "to_name": "杭州东",
        "departure_window": "06:00-14:00", "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train-in"},
    })
    messages = _bind_test_rail_evidence(
        payload, 1, evidence_id="train-in", train_code="G101",
        departure="13:28", arrival="14:00", duration=32,
    )
    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload), messages=messages)
    arrival = next(issue for issue in conflicts if issue["code"] == "arrival_after_activity")
    assert arrival["path"] == "/days/0/items/0/time_slot"
    assert arrival["deficit_min"] == 300
    assert arrival["evidence_id"] == "train-in"


@pytest.mark.parametrize("evidence_state", [
    "missing_id", "fake_id", "duplicate_call", "duplicate_result", "mismatched_window",
])
def test_unproven_rail_fact_does_not_create_a_journey_boundary_gate(evidence_state):
    payload = _planned(next_start="09:00-10:00")
    messages = _rail_messages()
    evidence_id = "train-proof"
    departure_window = "13:28-14:00"
    if evidence_state == "missing_id":
        evidence_id = None
    elif evidence_state == "fake_id":
        evidence_id = "not-a-call"
    elif evidence_state == "duplicate_call":
        messages = _rail_messages(duplicate_call=True)
    elif evidence_state == "duplicate_result":
        messages = _rail_messages(duplicate_result=True)
    elif evidence_state == "mismatched_window":
        departure_window = "13:28-14:01"
    _add_inbound_rail(payload, evidence_id=evidence_id, departure_window=departure_window)

    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload), messages=messages)

    assert not any(issue["code"] == "arrival_after_activity" for issue in conflicts)


def test_unique_tool_evidence_creates_arrival_conflict_and_keeps_train_fixed():
    payload = _add_inbound_rail(_planned(next_start="09:00-10:00"))
    messages = _rail_messages()

    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload), messages=messages)
    arrival = next(issue for issue in conflicts if issue["code"] == "arrival_after_activity")
    assert arrival["deficit_min"] == 300
    assert arrival["evidence_id"] == "train-proof"

    adjusted = fit_flexible_arrival(payload, messages=messages)

    assert adjusted["days"][0]["items"][0]["time_slot"] == "14:00-15:00"
    assert adjusted["transport"][-1] == payload["transport"][-1]


def _arrival_midnight_plan(*, with_gap=False):
    payload = _planned()
    payload["request_summary"].update(
        origin="重庆", destination="成都", start_date="2026-10-16", end_date="2026-10-16",
    )
    payload["days"][0]["items"] = [
        {"title": "重庆西站→成都东站", "kind": "transport", "time_slot": "09:13-10:17",
         "source": {"kind": "inference"}},
        {"title": "熊猫基地", "kind": "activity", "time_slot": "10:17-12:30",
         "duration_min": 133, "place_ids": ["poi-a"], "source": {"kind": "inference"}},
        {"title": "午餐", "kind": "meal", "time_slot": "12:30-14:00",
         "duration_min": 90, "source": {"kind": "inference"}},
        {"title": "前往人民公园", "kind": "transport", "time_slot": "14:00-15:45",
         "duration_min": 105, "source": {"kind": "inference"}},
        {"title": "人民公园", "kind": "activity", "time_slot": "15:45-17:00",
         "duration_min": 75, "place_ids": ["poi-b"], "source": {"kind": "inference"}},
        {"title": "自由活动", "kind": "activity", "time_slot": "17:00-20:13",
         "duration_min": 193, "source": {"kind": "inference"}},
        {"title": "入住酒店", "kind": "transport", "time_slot": "21:37-22:37",
         "duration_min": 60, "source": {"kind": "inference"}},
    ]
    payload["transport"] = [{
        "mode": "rail", "from_name": "重庆西站", "to_name": "成都东站", "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "arrival-train"},
    }, {
        "mode": "transit", "from_name": "成都东站", "to_name": "熊猫基地",
        "to_place_id": "poi-a", "duration_min": 101, "day_index": 0,
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "station-route"},
    }]
    messages = _bind_test_rail_evidence(
        payload, 0, evidence_id="arrival-train", train_code="G8608",
        departure="09:13", arrival="10:17", duration=64,
    )
    payload["days"][0]["items"][0].update(
        title="重庆西站→成都东站（G8608）", tips="G8608次二等座 ¥100/人",
        source=deepcopy(payload["transport"][0]["source"]),
    )
    if not with_gap:
        payload["days"][0]["items"][-1].update(time_slot="20:13-22:37", duration_min=144)
    return payload, messages


def test_arrival_shift_compresses_only_flexible_activity_before_midnight():
    payload, messages = _arrival_midnight_plan()
    before = deepcopy(payload)

    adjusted = fit_flexible_arrival(payload, messages=messages)

    items = adjusted["days"][0]["items"]
    assert items[1]["time_slot"] == "12:08-14:21"
    assert items[1]["duration_min"] == 133
    assert items[5]["time_slot"] == "18:51-21:35"
    assert items[5]["duration_min"] == 164
    assert items[6]["time_slot"] == "21:35-23:59"
    assert items[2]["duration_min"] == 90
    assert items[3]["duration_min"] == 105
    assert adjusted["transport"] == payload["transport"]
    assert route_schedule_check(Itinerary.model_validate(adjusted), messages=messages)[0] == []
    assert any("29分钟" in note and "确认" in note for note in adjusted["unconfirmed"])
    assert payload == before
    assert fit_flexible_arrival(adjusted, messages=messages) == adjusted


@pytest.mark.parametrize("protection", [
    "fixed", "booking", "user_time", "user_duration", "meal", "mixed_meal", "rest", "route", "insufficient",
    "named_visit", "located", "meal_tips", "following_lock",
])
def test_midnight_arrival_does_not_compress_protected_or_insufficient_free_time(protection):
    payload, messages = _arrival_midnight_plan()
    free = payload["days"][0]["items"][5]
    if protection == "fixed":
        free["fixed_time"] = True
    elif protection == "booking":
        free["source"]["note"] = "预约成功，不可退。"
    elif protection == "user_time":
        messages.append({"role": "user", "content": "自由活动必须安排在17:00-20:13。"})
    elif protection == "user_duration":
        messages.append({"role": "user", "content": "自由活动安排193分钟。"})
    elif protection == "meal":
        free.update(title="晚餐", kind="meal")
    elif protection == "mixed_meal":
        free["title"] = "自由活动/晚餐"
    elif protection == "rest":
        free.update(title="午休", kind="rest")
    elif protection == "route":
        free["source"] = {"kind": "tool", "tool": "data__amap_route", "evidence_id": "real-route"}
    elif protection == "named_visit":
        free["title"] = "人民公园游览"
    elif protection == "located":
        free["place_ids"] = ["poi-b"]
    elif protection == "meal_tips":
        free["tips"] = "自由活动包含晚餐，用餐预留时间不可省略。"
    elif protection == "following_lock":
        payload["days"][0]["items"][-1]["fixed_time"] = True
    else:
        free.update(time_slot="17:00-17:30", duration_min=30)
        payload["days"][0]["items"][-1].update(time_slot="17:30-22:37", duration_min=307)
    before = deepcopy(payload)

    adjusted = fit_flexible_arrival(payload, messages=messages)

    assert adjusted == before
    assert any(issue["code"] == "arrival_after_activity"
               for issue in route_schedule_check(Itinerary.model_validate(adjusted), messages=messages)[0])


def test_midnight_arrival_splits_minimum_reduction_between_free_blocks():
    payload, messages = _arrival_midnight_plan()
    items = payload["days"][0]["items"]
    items[5].update(time_slot="17:00-17:45", duration_min=45)
    items.insert(6, {"title": "机动时间", "kind": "leisure", "time_slot": "17:45-18:30",
                     "duration_min": 45, "source": {"kind": "inference"}})
    items[-1].update(time_slot="18:30-22:37", duration_min=247)

    adjusted = fit_flexible_arrival(payload, messages=messages)

    items = adjusted["days"][0]["items"]
    assert items[5]["duration_min"] == 31
    assert items[6]["duration_min"] == 30
    assert items[-1]["time_slot"] == "19:52-23:59"
    assert route_schedule_check(Itinerary.model_validate(adjusted), messages=messages)[0] == []


def test_midnight_arrival_rolls_back_when_compression_creates_a_new_departure_conflict():
    payload, messages = _arrival_midnight_plan()
    payload["transport"].append({
        "mode": "rail", "from_name": "成都东站", "to_name": "重庆西站", "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return-train"},
    })
    messages += _bind_test_rail_evidence(
        payload, 2, evidence_id="return-train", train_code="G2207",
        departure="21:00", arrival="22:00", duration=60,
    )
    before = deepcopy(payload)

    assert fit_flexible_arrival(payload, messages=messages) == before


def test_midnight_arrival_uses_available_gap_without_shortening_mixed_dinner():
    payload, messages = _arrival_midnight_plan(with_gap=True)
    payload["days"][0]["items"][5]["title"] = "自由活动/晚餐"
    before = deepcopy(payload)

    adjusted = fit_flexible_arrival(payload, messages=messages)

    items = adjusted["days"][0]["items"]
    assert items[1]["time_slot"] == "12:08-14:21"
    assert items[5]["time_slot"] == "18:51-22:04" and items[5]["duration_min"] == 193
    assert items[-1]["time_slot"] == "22:59-23:59" and items[-1]["duration_min"] == 60
    assert [item["duration_min"] for item in items[1:]] == [item["duration_min"] for item in before["days"][0]["items"][1:]]
    assert adjusted["transport"] == before["transport"]
    assert route_schedule_check(Itinerary.model_validate(adjusted), messages=messages)[0] == []
    assert any("空档" in note and "29分钟" in note for note in adjusted["unconfirmed"])
    assert fit_flexible_arrival(adjusted, messages=messages) == adjusted


def test_midnight_gap_reduction_cannot_consume_time_needed_for_a_verified_route():
    payload, messages = _arrival_midnight_plan(with_gap=True)
    items = payload["days"][0]["items"]
    payload["map_places"][0]["name"] = "熊猫基地"
    payload["map_places"][1]["name"] = "人民公园"
    items[5].update(title="人民公园", place_ids=["poi-b"])
    items[-1].update(title="宽窄巷子", kind="activity", place_ids=["hotel-area"])
    payload["map_places"].append({
        "id": "hotel-area", "name": "宽窄巷子", "day_indexes": [0],
        "geo": {"lng": 120.3, "lat": 30.3}, "source": {"kind": "inference"},
    })
    payload["transport"].append({
        "mode": "transit", "from_name": "人民公园", "to_name": "宽窄巷子", "day_index": 0,
        "from_place_id": "poi-b", "to_place_id": "hotel-area", "duration_min": 70,
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "evening-route"},
    })
    before = deepcopy(payload)

    assert fit_flexible_arrival(payload, messages=messages) == before


def test_itinerary_validator_uses_messages_only_for_proven_rail_boundaries():
    payload = _add_inbound_rail(_planned(next_start="09:00-10:00"))
    messages = _rail_messages()

    without_messages = check_itinerary(payload)
    with_messages = check_itinerary(payload, messages=messages)

    assert not any(
        error.get("code") == "arrival_after_activity"
        for error in without_messages.get("field_errors", [])
    )
    assert any(
        error.get("code") == "arrival_after_activity"
        for error in with_messages.get("field_errors", [])
    )


def test_verified_return_train_cannot_leave_before_last_activity_ends():
    payload = _planned(next_start="11:30-12:00", route_duration=20)
    payload["request_summary"]["origin"] = "深圳"
    payload["transport"].append({
        "mode": "rail", "from_name": "杭州东", "to_name": "深圳北",
        "departure_window": "10:30-16:00", "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train-out"},
    })
    messages = _bind_test_rail_evidence(
        payload, 1, evidence_id="train-out", train_code="G102",
        departure="10:30", arrival="10:45", duration=15,
    )
    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload), messages=messages)
    departure = next(issue for issue in conflicts if issue["code"] == "departure_before_activity_end")
    assert departure["path"] == "/days/0/items/1/time_slot"
    assert departure["deficit_min"] == 100
    assert departure["suggested_changes"] == []


@pytest.mark.parametrize(
    ("title", "time_slot", "verified", "expected_conflict"),
    [
        ("深圳北站 - 返程", "11:00-12:00", True, True),
        ("深圳北站返程", "19:20-20:30", True, False),
        ("深圳坪山站 - 返程", "11:00-12:00", True, False),
        ("深圳北站 - 出发", "11:00-12:00", True, False),
        ("深圳北站 - 返程", "11:00-12:00", False, False),
    ],
)
def test_return_station_event_cannot_precede_verified_return_train(
    title, time_slot, verified, expected_conflict,
):
    payload = _planned(next_start="11:30-12:00", route_duration=20)
    payload["request_summary"]["origin"] = "深圳"
    payload["days"][0]["items"].append({
        "time_slot": time_slot, "title": title, "kind": "activity", "source": {"kind": "inference"},
    })
    payload["transport"].append({
        "mode": "rail", "from_name": "杭州东", "to_name": "深圳北",
        "day_index": 0, "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train-out"},
    })
    messages = _bind_test_rail_evidence(
        payload, 1, evidence_id="train-out", train_code="G102",
        departure="19:25", arrival="20:24", duration=59,
    )
    if not verified:
        payload["transport"][1]["source"]["evidence_id"] = None

    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload), messages=messages)

    matching = [issue for issue in conflicts if issue["code"] == "return_before_selected_train"]
    assert bool(matching) is expected_conflict
    if matching:
        assert matching[0]["path"] == "/days/0/items/2/time_slot"
        assert matching[0]["evidence_id"] == "train-out"


def test_flexible_return_conflict_shortens_only_the_last_unlocked_visit():
    payload = _planned(next_start="13:00-16:00")
    payload["request_summary"]["origin"] = "深圳"
    train = {
        "mode": "rail", "from_name": "杭州东", "to_name": "深圳北",
        "departure_window": "15:30-16:00", "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train-out"},
    }
    payload["transport"].append(train)
    messages = _bind_test_rail_evidence(
        payload, 1, evidence_id="train-out", train_code="G103",
        departure="15:30", arrival="15:45", duration=15,
    )

    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload), messages=messages)
    departure = next(issue for issue in conflicts if issue["code"] == "departure_before_activity_end")
    assert departure["deficit_min"] == 40
    assert departure["suggested_changes"][0]["path"] == "/days/0/items/1/time_slot"

    adjusted = fit_flexible_arrival(payload, messages=messages)

    assert adjusted["days"][0]["items"][1]["time_slot"] == "13:00-15:20"
    assert adjusted["days"][0]["items"][1]["duration_min"] == 140
    assert adjusted["transport"][-1] == train
    assert route_schedule_check(Itinerary.model_validate(adjusted), messages=messages)[0] == []


def test_flexible_arrival_moves_activities_but_preserves_train_and_locks():
    payload = _planned(next_start="11:30-12:00", route_duration=20)
    payload["request_summary"]["origin"] = "深圳"
    train = {"mode": "rail", "from_name": "深圳北", "to_name": "杭州东", "departure_window": "06:00-14:00", "day_index": 0, "source": {"kind": "tool", "tool": "rail__get-tickets"}}
    payload["transport"].append(train)
    messages = _bind_test_rail_evidence(
        payload, 1, evidence_id="train-in", train_code="G104",
        departure="13:28", arrival="14:00", duration=32,
    )
    result = fit_flexible_arrival(payload, messages=messages)
    assert result["days"][0]["items"][0]["time_slot"] == "14:00-15:00"
    assert result["days"][0]["items"][1]["time_slot"] == "16:30-17:00"
    assert result["transport"][-1] == train
    assert payload["days"][0]["items"][0]["time_slot"] == "09:00-10:00"
    payload["days"][0]["items"][1]["fixed_time"] = True
    assert fit_flexible_arrival(payload)["days"] == payload["days"]
    payload["days"][0]["items"][1]["fixed_time"] = False
    payload["days"][0]["items"][1]["time_slot"] = "22:00-23:00"
    assert fit_flexible_arrival(payload)["days"] == payload["days"]


def test_source_backed_activity_can_shift_but_cannot_be_shortened():
    payload = _planned(next_start="09:00-10:30")
    payload["request_summary"]["origin"] = "深圳"
    payload["days"][0]["items"][0]["source"] = {
        "kind": "tool",
        "tool": "rednote__get_note_content",
    }
    payload["days"][0]["items"] = payload["days"][0]["items"][:1]
    payload["transport"] = []
    train = {
        "mode": "rail",
        "from_name": "深圳北",
        "to_name": "杭州东",
        "departure_window": "06:00-10:30",
        "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }
    payload["transport"].append(train)
    messages = _bind_test_rail_evidence(
        payload, 0, evidence_id="train-in", train_code="G105",
        departure="10:00", arrival="10:30", duration=30,
    )

    result = fit_flexible_arrival(payload, messages=messages)

    assert result["days"][0]["items"][0]["time_slot"] == "10:30-11:30"
    assert result["days"][0]["items"][0].get("duration_min") is None
    assert result["transport"][-1] == train
    assert route_schedule_check(Itinerary.model_validate(result), messages=messages)[0] == []


def test_geocoded_activity_can_be_shortened_for_verified_departure():
    payload = _planned(next_start="13:00-16:00")
    payload["request_summary"]["origin"] = "深圳"
    payload["days"][0]["items"][1]["source"] = {
        "kind": "tool",
        "tool": "data__amap_geocode",
        "evidence_id": "geo-activity",
    }
    payload["transport"].append({
        "mode": "rail",
        "from_name": "杭州东",
        "to_name": "深圳北",
        "departure_window": "15:30-16:00",
        "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train-out"},
    })
    messages = _bind_test_rail_evidence(
        payload, 1, evidence_id="train-out", train_code="G107",
        departure="15:30", arrival="15:45", duration=15,
    )

    result = fit_flexible_arrival(payload, messages=messages)

    item = result["days"][0]["items"][1]
    assert item["time_slot"] == "13:00-15:20"
    assert item["duration_min"] == 140
    assert route_schedule_check(Itinerary.model_validate(result), messages=messages)[0] == []


def test_rednote_stay_advice_can_be_shortened_for_verified_departure_with_notice():
    payload = _planned(next_start="13:00-16:00")
    payload["request_summary"]["origin"] = "深圳"
    payload["days"][0]["items"][1]["source"] = {
        "kind": "tool",
        "tool": "rednote__get_note_content",
    }
    payload["transport"].append({
        "mode": "rail",
        "from_name": "杭州东",
        "to_name": "深圳北",
        "departure_window": "15:30-16:00",
        "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    })
    messages = _bind_test_rail_evidence(
        payload, 1, evidence_id="train-out", train_code="G106",
        departure="15:30", arrival="15:45", duration=15,
    )

    result = fit_flexible_arrival(payload, messages=messages)

    item = result["days"][0]["items"][1]
    assert item["time_slot"] == "13:00-15:20"
    assert item["duration_min"] == 140
    assert item["source"]["kind"] == "inference"
    assert item["source"]["tool"] is None
    assert "小红书停留时长是参考建议" in item["source"]["note"]
    assert any("缩短40分钟" in note and "请确认" in note for note in result["unconfirmed"])
    assert route_schedule_check(Itinerary.model_validate(result), messages=messages)[0] == []


def test_user_locked_rednote_activity_is_not_shortened_to_fit_departure():
    payload = _planned(next_start="13:00-16:00")
    payload["request_summary"]["origin"] = "深圳"
    payload["days"][0]["items"][1].update(
        fixed_time=True,
        source={"kind": "tool", "tool": "rednote__get_note_content"},
    )
    payload["transport"].append({
        "mode": "rail", "from_name": "杭州东", "to_name": "深圳北",
        "departure_window": "15:30-16:00", "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    })
    messages = _bind_test_rail_evidence(
        payload, 1, evidence_id="train-out", train_code="G108",
        departure="15:30", arrival="15:45", duration=15,
    )

    result = fit_flexible_arrival(payload, messages=messages)

    assert result["days"] == payload["days"]


def _return_conflict_with_multiple_flexible_visits(*, locked_first=False):
    payload = _planned(next_start="13:00-16:00")
    payload["request_summary"]["origin"] = "深圳"
    payload["transport"] = []
    payload["days"][0]["items"][0]["time_slot"] = "09:00-12:00"
    payload["days"][0]["items"][1].update(
        time_slot="13:00-16:00",
        source={"kind": "tool", "tool": "rednote__get_note_content"},
    )
    payload["days"][0]["items"].insert(1, {
        "time_slot": "12:00-13:00",
        "title": "午餐",
        "kind": "meal",
        "source": {"kind": "knowledge"},
    })
    if locked_first:
        payload["days"][0]["items"][0]["fixed_time"] = True
    payload["transport"].extend([
        {
            "mode": "rail",
            "from_name": "杭州东",
            "to_name": "深圳北",
            "departure_window": "16:00-16:30",
            "day_index": 0,
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train-out"},
        },
        {
            "mode": "transit",
            "from_name": "灵隐寺",
            "to_name": "杭州东",
            "from_place_id": "poi-b",
            "duration_min": 200,
            "day_index": 0,
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route-to-station"},
        },
    ])
    messages = _bind_test_rail_evidence(
        payload, 0, evidence_id="train-out", train_code="G109",
        departure="16:00", arrival="16:30", duration=30,
    )
    return payload, messages


def test_return_repair_compresses_multiple_visits_and_shifts_meal_without_shortening_it():
    payload, messages = _return_conflict_with_multiple_flexible_visits()

    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload), messages=messages)
    departure = next(issue for issue in conflicts if issue["code"] == "departure_before_activity_end")
    assert departure["deficit_min"] == 210
    assert departure["suggested_changes"][0]["kind"] == "compress_optional_activities"
    assert [(x["item_index"], x["by_min"]) for x in departure["suggested_changes"][0]["reductions"]] == [(2, 150), (0, 60)]

    adjusted = fit_flexible_arrival(payload, messages=messages)

    items = adjusted["days"][0]["items"]
    assert [item["time_slot"] for item in items] == ["09:00-11:00", "11:00-12:00", "12:00-12:30"]
    assert items[2]["duration_min"] == 30
    assert items[2]["source"]["kind"] == "inference"
    assert items[2]["source"]["tool"] is None
    assert adjusted["transport"] == payload["transport"]
    assert any("压缩未锁定游览共210分钟" in note and "午餐" not in note for note in adjusted["unconfirmed"])
    assert route_schedule_check(Itinerary.model_validate(adjusted), messages=messages)[0] == []


def test_return_repair_does_not_compress_earlier_visits_past_locked_activity():
    payload, messages = _return_conflict_with_multiple_flexible_visits(locked_first=True)

    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload), messages=messages)
    departure = next(issue for issue in conflicts if issue["code"] == "departure_before_activity_end")

    assert departure["deficit_min"] == 210
    assert departure["suggested_changes"] == []
    assert fit_flexible_arrival(payload, messages=messages)["days"] == payload["days"]


def test_unverified_transport_placeholder_does_not_block_arrival_retiming():
    payload = _planned(next_start="08:00-09:00")
    payload["request_summary"]["origin"] = "深圳"
    payload["transport"] = []
    payload["days"][0]["items"][0]["time_slot"] = "07:00-08:00"
    payload["days"][0]["items"].append({
        "time_slot": "11:00-12:00",
        "title": "返程",
        "kind": "transport",
        "fixed_time": False,
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    })
    payload["transport"].extend([
        {
            "mode": "rail", "from_name": "深圳北", "to_name": "杭州东",
            "departure_window": "05:00-06:00", "day_index": 0,
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train-in"},
        },
        {
            "mode": "transit", "from_name": "杭州东", "to_name": "西湖",
            "to_place_id": "poi-a", "duration_min": 60, "day_index": 0,
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route-from-station"},
        },
    ])
    messages = _bind_test_rail_evidence(
        payload, 0, evidence_id="train-in", train_code="G110",
        departure="05:28", arrival="06:00", duration=32,
    )

    adjusted = fit_flexible_arrival(payload, messages=messages)

    assert adjusted["days"][0]["items"][0]["time_slot"] == "07:10-08:10"
    placeholder = adjusted["days"][0]["items"][2]
    assert placeholder["time_slot"] == "11:10-12:10"
    assert placeholder["source"]["kind"] == "inference"
    assert placeholder["source"]["tool"] is None
    assert route_schedule_check(Itinerary.model_validate(adjusted), messages=messages)[0] == []


def test_arrival_repair_rechecks_and_fixes_a_new_return_conflict():
    payload = _planned(next_start="10:00-13:00")
    payload["request_summary"]["origin"] = "深圳"
    payload["transport"] = []
    payload["days"][0]["items"][0]["time_slot"] = "06:50-07:50"
    payload["days"][0]["items"].append({
        "time_slot": "13:00-14:00",
        "title": "返程接驳",
        "kind": "transport",
        "fixed_time": False,
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    })
    payload["transport"].extend([
        {
            "mode": "rail", "from_name": "深圳北", "to_name": "杭州东",
            "departure_window": "05:00-06:00", "day_index": 0,
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train-in"},
        },
        {
            "mode": "rail", "from_name": "杭州东", "to_name": "深圳北",
            "departure_window": "14:45-15:00", "day_index": 0,
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train-out"},
        },
        {
            "mode": "transit", "from_name": "杭州东", "to_name": "西湖",
            "to_place_id": "poi-a", "duration_min": 60, "day_index": 0,
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route-from-station"},
        },
        {
            "mode": "transit", "from_name": "灵隐寺", "to_name": "杭州东",
            "from_place_id": "poi-b", "duration_min": 80, "day_index": 0,
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route-to-station"},
        },
    ])
    inbound_messages = _bind_test_rail_evidence(
        payload, 0, evidence_id="train-in", train_code="G111",
        departure="05:28", arrival="06:00", duration=32,
    )
    outbound_messages = _bind_test_rail_evidence(
        payload, 1, evidence_id="train-out", train_code="G112",
        departure="14:45", arrival="15:00", duration=15,
    )
    messages = inbound_messages + outbound_messages

    adjusted = fit_flexible_arrival(payload, messages=messages)
    items = adjusted["days"][0]["items"]

    assert items[0]["time_slot"] == "07:10-08:10"
    assert items[1]["time_slot"] == "10:20-13:15"
    assert items[2]["time_slot"] == "13:20-14:20"
    conflicts, _ = route_schedule_check(Itinerary.model_validate(adjusted), messages=messages)
    assert conflicts == []


def _return_conflict_with_meal_after_last_place(*, locked_meal=False):
    payload = _planned(next_start="13:17-15:17")
    payload["request_summary"]["origin"] = "深圳"
    payload["transport"] = []
    payload["days"][0]["items"][0]["time_slot"] = "09:00-10:30"
    payload["days"][0]["items"].append({
        "time_slot": "15:17-16:47",
        "title": "晚餐",
        "kind": "meal",
        "fixed_time": locked_meal,
        "source": {"kind": "knowledge"},
    })
    payload["transport"].extend([
        {
            "mode": "rail", "from_name": "杭州东", "to_name": "深圳北",
            "departure_window": "18:19-18:49", "day_index": 0,
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train-out"},
        },
        {
            "mode": "transit", "from_name": "灵隐寺", "to_name": "杭州东",
            "from_place_id": "poi-b", "duration_min": 128, "day_index": 0,
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route-to-station"},
        },
    ])
    messages = _bind_test_rail_evidence(
        payload, 0, evidence_id="train-out", train_code="G113",
        departure="18:19", arrival="18:49", duration=30,
    )
    return payload, messages


def test_return_schedule_counts_meal_after_last_place_and_moves_it_with_shortened_visit():
    payload, messages = _return_conflict_with_meal_after_last_place()

    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload), messages=messages)
    departure = next(issue for issue in conflicts if issue["code"] == "departure_before_activity_end")
    assert departure["deficit_min"] == 46
    assert departure["suggested_changes"][0]["kind"] == "compress_optional_activities"
    assert departure["suggested_changes"][0]["last_index"] == 2

    adjusted = fit_flexible_arrival(payload, messages=messages)
    items = adjusted["days"][0]["items"]

    assert items[1]["time_slot"] == "13:17-14:31"
    assert items[1]["duration_min"] == 74
    assert items[2]["time_slot"] == "14:31-16:01"
    assert route_schedule_check(Itinerary.model_validate(adjusted), messages=messages)[0] == []


def test_return_schedule_does_not_move_a_locked_meal_after_last_place():
    payload, messages = _return_conflict_with_meal_after_last_place(locked_meal=True)

    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload), messages=messages)
    departure = next(issue for issue in conflicts if issue["code"] == "departure_before_activity_end")

    assert departure["deficit_min"] == 46
    assert departure["suggested_changes"] == []
    assert fit_flexible_arrival(payload, messages=messages)["days"] == payload["days"]


def test_return_schedule_counts_an_activity_starting_at_train_departure():
    payload, messages = _return_conflict_with_meal_after_last_place()
    payload["days"][0]["items"][2]["time_slot"] = "18:19-19:00"

    conflicts, _ = route_schedule_check(Itinerary.model_validate(payload), messages=messages)
    departure = next(issue for issue in conflicts if issue["code"] == "departure_before_activity_end")

    assert departure["deficit_min"] == 179


def test_unsupported_model_fixed_flags_do_not_block_verified_arrival_repair():
    from agent.itinerary.pipeline import _finalize_answer

    payload = _planned(next_start="08:30-12:00", route_duration=50)
    payload["request_summary"].update(destination="苏州", origin="上海")
    payload["days"][0]["items"][0].update(
        time_slot="07:30-08:30", title="西湖", fixed_time=True,
        source={"kind": "tool", "tool": "rednote__search_notes"},
    )
    payload["days"][0]["items"][1].update(
        title="灵隐寺", fixed_time=True,
        source={"kind": "tool", "tool": "rednote__get_note_content"},
    )
    payload["transport"].append({
        "mode": "rail", "from_name": "上海松江", "to_name": "苏州南",
        "departure_window": "06:30-09:00", "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train-in"},
    })
    messages = [{"role": "user", "content": "从上海去苏州当天往返，想去西湖和灵隐寺，没有指定活动时段。"}]
    messages.extend(_bind_test_rail_evidence(
        payload, 1, evidence_id="train-in", train_code="G114",
        departure="08:45", arrival="09:00", duration=15,
    ))

    normalized = normalize_fixed_time_claims(payload, messages)
    result = _finalize_answer(Itinerary.model_validate(normalized), [], False, messages)

    items = result.model_dump(mode="json")["days"][0]["items"]
    assert [item["fixed_time"] for item in items] == [False, False]
    assert items[0]["time_slot"] == "09:00-10:00"
    assert items[1]["time_slot"] == "11:00-14:30"
    assert any("缺少用户原话中的地点和时间依据" in note for note in result.unconfirmed)
    fitting_notes = [note for note in result.unconfirmed if "按核验交通耗时与接驳缓冲顺延" in note]
    assert len(fitting_notes) == 1
    assert route_schedule_check(result, messages=messages)[0] == []


def test_explicit_user_time_range_keeps_the_activity_locked():
    payload = _planned(next_start="10:00-11:00")
    payload["days"][0]["items"][0].update(time_slot="09:00-10:00", fixed_time=True)
    messages = [{"role": "user", "content": "请将西湖安排在09:00-10:00，之后再去灵隐寺。"}]

    normalized = normalize_fixed_time_claims(payload, messages)

    assert normalized["days"][0]["items"][0]["fixed_time"] is True
    assert "unconfirmed" not in normalized


def test_explicitly_booked_point_time_keeps_matching_activity_locked():
    payload = _planned(next_start="09:00-10:00")
    payload["days"][0]["items"][0]["fixed_time"] = True
    messages = [{"role": "user", "content": "我已预约西湖，必须9点准时到。"}]

    normalized = normalize_fixed_time_claims(payload, messages)

    assert normalized["days"][0]["items"][0]["fixed_time"] is True


def test_verified_rail_activity_time_remains_locked_without_user_repeat():
    payload = _planned(next_start="09:00-10:00")
    payload["days"][0]["items"][0].update(
        kind="transport",
        fixed_time=True,
        source={"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-call"},
    )

    normalized = normalize_fixed_time_claims(payload, [])

    assert normalized["days"][0]["items"][0]["fixed_time"] is True
    assert "unconfirmed" not in normalized



@pytest.mark.parametrize("route_duration", [40, 21])
def test_gap_can_use_slack_before_later_locked_train(route_duration):
    payload = _planned(next_start="10:00-11:00", route_duration=route_duration)
    train = {"time_slot": "14:00-15:00", "title": "返程高铁", "kind": "transport",
             "fixed_time": True, "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train"}}
    payload["days"][0]["items"].append(train.copy())
    result = fit_flexible_arrival(payload)
    assert not route_schedule_check(Itinerary.model_validate(result))[0]
    assert result["days"][0]["items"][-1] == train
    assert result["transport"] == payload["transport"]
    assert result["days"][0]["items"][0] == payload["days"][0]["items"][0]
    assert fit_flexible_arrival(result) == result


def test_gap_does_not_shift_flexible_items_into_later_locked_train():
    payload = _planned(next_start="10:00-11:00", route_duration=50)
    payload["days"][0]["items"][0]["fixed_time"] = True
    payload["days"][0]["items"].append({
        "time_slot": "11:10-12:10", "title": "返程高铁", "kind": "transport", "fixed_time": True,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train"},
    })
    assert fit_flexible_arrival(payload) == payload


@pytest.mark.parametrize("fixed", [False, True])
def test_gap_extends_only_unlocked_inferred_transfer_window(fixed):
    payload = _planned(next_start="11:00-12:00", route_duration=52)
    transfer = {"time_slot": "10:00-10:30", "title": "乘坐公交前往灵隐寺", "kind": "transport",
                "duration_min": 30, "fixed_time": fixed, "source": {"kind": "inference"}}
    payload["days"][0]["items"].insert(1, transfer.copy())
    payload["days"][0]["items"][0]["fixed_time"] = True
    result = fit_flexible_arrival(payload)
    if fixed:
        assert result == payload
    else:
        assert not route_schedule_check(Itinerary.model_validate(result))[0]
        assert result["days"][0]["items"][1]["time_slot"] == "10:00-11:02"
        assert result["days"][0]["items"][1]["duration_min"] == 62
        assert result["transport"] == payload["transport"]
        assert fit_flexible_arrival(result) == result


def test_transfer_extension_moves_following_meal_with_the_visit():
    payload = _planned(next_start="10:30-11:00", route_duration=52)
    payload["days"][0]["items"][0]["fixed_time"] = True
    payload["days"][0]["items"].insert(1, {
        "time_slot": "10:00-10:30", "title": "乘坐公交前往灵隐寺", "kind": "transport",
        "duration_min": 30, "source": {"kind": "inference"},
    })
    payload["days"][0]["items"].append({
        "time_slot": "11:00-12:00", "title": "午餐", "kind": "meal", "source": {"kind": "inference"},
    })
    result = fit_flexible_arrival(payload)
    assert not route_schedule_check(Itinerary.model_validate(result))[0]
    assert result["days"][0]["items"][-1]["time_slot"] == "11:32-12:32"
    assert result["transport"] == payload["transport"]


def test_return_compression_never_undoes_the_required_transfer_window():
    from agent.itinerary.schedule import _departure_repair_suggestions
    payload = _planned()
    payload["days"][0]["items"] = [
        {"time_slot": "09:00-11:00", "title": "游览西湖", "kind": "attraction", "source": {"kind": "inference"}},
        {"time_slot": "11:00-12:02", "title": "前往灵隐寺", "kind": "transport", "source": {"kind": "inference"}},
        {"time_slot": "12:02-12:32", "title": "游览灵隐寺", "kind": "attraction", "source": {"kind": "inference"}},
        {"time_slot": "12:32-13:32", "title": "午餐", "kind": "meal", "source": {"kind": "inference"}},
    ]
    items = Itinerary.model_validate(payload).days[0].items
    suggestions = _departure_repair_suggestions(items, 2, (722, 752), 3, 32, 0)
    assert suggestions[0]["reductions"] == [{"item_index": 0, "by_min": 32, "title": "游览西湖"}]


@pytest.mark.parametrize("title", ["乘坐 C1040 城际列车", "乘坐 S101 市域列车", "乘坐 Z10 列车"])
def test_named_train_cannot_be_expanded_as_inferred_local_transfer(title):
    payload = _planned(next_start="11:00-12:00", route_duration=52)
    payload["days"][0]["items"][0]["fixed_time"] = True
    payload["days"][0]["items"].insert(1, {
        "time_slot": "10:00-10:30", "title": title, "kind": "transport",
        "duration_min": 30, "source": {"kind": "inference"},
    })
    assert fit_flexible_arrival(payload) == payload
