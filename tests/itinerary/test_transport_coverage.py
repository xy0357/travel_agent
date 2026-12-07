"""Full transport coverage, bounded lookup, and post-map validation regressions."""

import json
from copy import deepcopy
from itertools import pairwise


def budget_values(value):
    if isinstance(value, dict):
        return {key: budget_values(item) for key, item in value.items() if key not in {"id", "unit_price_cny", "quantity", "unit", "basis", "product_id", "applies_to", "unpriced_count"}}
    return [budget_values(item) for item in value] if isinstance(value, list) else value


import pytest

from agent.integrations.registry import build_test_registry
from agent.itinerary.constraints import _check_walking_limit
from agent.itinerary.pipeline import (
    _day_item_rail_evidence_id,
    _has_verified_city_level_departure,
    _prepare_rail_facts,
    _reconcile_roundtrip_rail_budget,
    _remove_superseded_weather_sample_notes,
    _remove_unverified_conflicting_walks,
    _roundtrip_requested,
    _sync_verified_rail_day_items,
    _verify_fact_sources,
    _wrapped_rail_result_id,
    finalize_output,
)
from agent.itinerary.quality import detail_issues
from agent.itinerary.routes import (
    _amap_route_call_matches_endpoints,
    _bind_route_geometry,
    _required_local_route_legs,
    _verify_route_coverage,
)
from agent.itinerary.schedule import required_transport, split_reverse_rail_steps
from agent.itinerary.validation import check_itinerary
from agent.maps.enrichment import complete_map_evidence
from agent.runtime.orchestrator import run_agent
from agent.runtime.trace import Trace
from agent.schemas import (
    Day,
    DayItem,
    Geo,
    Itinerary,
    MapPlace,
    RequestSummary,
    Source,
    TransportCoverage,
    TransportItem,
    TransportStep,
    Weather,
)
from tests.conftest import tool_call


def itinerary_with_names(sample, names):
    raw = deepcopy(sample)
    raw["transport"] = []
    raw["request_summary"]["origin"] = None
    raw["days"][0]["items"] = [
        {"title": name, "time_slot": f"{8 + index}:00-{9 + index}:00", "duration_min": 60,
         "tips": "离线合成地点，仅测试交通需求。", "source": {"kind": "inference"}}
        for index, name in enumerate(names)
    ]
    return raw


def test_group_route_requirements_share_title_order_despite_reversed_bound_ids(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["豫园&城隍庙", "南京路步行街&外滩"])
    names = ["豫园", "城隍庙", "南京路步行街", "外滩"]
    raw["map_places"] = [
        {"id": f"place-{index}", "name": name, "day_indexes": [0],
         "geo": {"lng": 121.4 + index * .001, "lat": 31.2},
         "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": f"geo-{index}"}}
        for index, name in enumerate(names)
    ]
    raw["days"][0]["items"][0]["place_ids"] = ["place-1", "place-0"]
    raw["days"][0]["items"][1]["place_ids"] = ["place-3", "place-2"]
    itinerary = Itinerary.model_validate(raw)
    expected = list(pairwise(names))
    assert [(leg.from_name, leg.to_name) for leg in required_transport(itinerary) if leg.kind == "local"] == expected
    assert _required_local_route_legs(itinerary) == [(first, second, 1) for first, second in expected]


def test_unresolved_multiple_bound_places_cannot_retain_verified_coverage(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["豫园周边散步", "陆家嘴"])
    raw["map_places"] = [
        {"id": f"place-{index}", "name": name, "geo": {"lng": 121.4 + index * .001, "lat": 31.2},
         "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": f"geo-{index}"}}
        for index, name in enumerate(["豫园", "豫园路", "陆家嘴"])
    ]
    raw["days"][0]["items"][0]["place_ids"] = ["place-0", "place-1"]
    raw["days"][0]["items"][1]["place_ids"] = ["place-2"]
    raw["transport"] = [{
        "mode": "walking", "from_name": "豫园周边散步", "to_name": "陆家嘴", "day_index": 0,
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "ambiguous-route"},
    }]
    itinerary = Itinerary.model_validate(raw)
    itinerary.transport_coverage = required_transport(itinerary)
    _verify_route_coverage(itinerary, [], [])
    assert itinerary.transport_coverage[0].status == "pending"
    assert itinerary.transport_coverage[0].evidence_id is None


def test_same_named_distinct_bound_pois_still_require_a_transfer(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["西湖", "西湖"])
    raw["map_places"] = [
        {"id": f"lake-{index}", "name": "西湖", "geo": {"lng": 120 + index, "lat": 30},
         "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": f"geo-{index}"}}
        for index in range(2)
    ]
    for index, item in enumerate(raw["days"][0]["items"]):
        item["place_ids"] = [f"lake-{index}"]
    itinerary = Itinerary.model_validate(raw)
    assert _required_local_route_legs(itinerary) == [("西湖", "西湖", 1)]
    assert len([leg for leg in required_transport(itinerary) if leg.kind == "local"]) == 1


def test_same_named_poi_route_without_bound_endpoint_ids_stays_pending(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["西湖", "灵隐寺"])
    raw["map_places"] = [
        {"id": place_id, "name": name, "geo": {"lng": longitude, "lat": 30},
         "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": f"geo-{place_id}"}}
        for place_id, name, longitude in [("lake-a", "西湖", 120), ("lake-b", "西湖", 121), ("temple", "灵隐寺", 120.2)]
    ]
    raw["transport"] = [{
        "mode": "walking", "from_name": "西湖", "to_name": "灵隐寺", "day_index": 0,
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "ambiguous-lake-route"},
    }]
    itinerary = Itinerary.model_validate(raw)
    itinerary.transport_coverage = required_transport(itinerary)
    _verify_route_coverage(itinerary, [], [])
    assert itinerary.transport_coverage[0].status == "pending"


def test_local_coverage_keeps_explicit_walking_mode(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["西湖", "断桥"])
    raw["transport"] = [{
        "mode": "walking",
        "from_name": "西湖",
        "to_name": "断桥",
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "walk-west-lake"},
    }]

    local = [row for row in required_transport(Itinerary.model_validate(raw)) if row.kind == "local"]

    assert len(local) == 1
    assert local[0].mode == "walking"


def test_terminal_arrival_event_does_not_create_reverse_local_departure_edge(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(
        origin="南京", destination="上海", start_date="2026-10-26", end_date="2026-10-27",
    )
    first_day = deepcopy(raw["days"][0])
    second_day = deepcopy(raw["days"][0])
    first_day["date"] = "2026-10-26"
    second_day["date"] = "2026-10-27"
    first_day["items"] = [{
        "title": "外滩", "kind": "activity", "time_slot": "09:00-11:00",
        "duration_min": 120, "tips": "离线测试地点。", "source": {"kind": "inference"},
    }]
    second_day["items"] = [
        {
            "title": "豫园", "kind": "activity", "time_slot": "09:00-11:00",
            "duration_min": 120, "tips": "离线测试地点。", "source": {"kind": "inference"},
        },
        {
            "title": "抵达南京南", "kind": "arrival", "time_slot": "20:00-20:10",
            "duration_min": 10, "tips": "返程抵达。", "source": {"kind": "inference"},
        },
    ]
    raw["days"] = [first_day, second_day]
    raw["transport"] = [{
        "mode": "高铁", "from_name": "上海虹桥站", "to_name": "南京南站",
        "day_index": 1, "departure_window": "19:00-20:00", "duration_min": 60,
        "summary": "返程铁路资料待核验。", "source": {"kind": "knowledge"},
    }]
    itinerary = Itinerary.model_validate(raw)

    coverage = required_transport(itinerary)

    assert any(
        leg.kind == "intercity"
        and leg.from_name == "上海虹桥站"
        and leg.to_name == "南京南站"
        for leg in coverage
    )
    assert any(
        leg.kind == "departure"
        and leg.from_name == "豫园"
        and leg.to_name == "上海虹桥站"
        for leg in coverage
    )
    assert not any(
        leg.kind in {"local", "departure"}
        and leg.from_name == "南京南"
        and leg.to_name == "上海虹桥站"
        for leg in coverage
    )


def test_local_coverage_uses_unique_verified_place_bound_to_activity(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["豫园周边散步", "陆家嘴观光"])
    raw["days"][0]["items"][0]["place_ids"] = ["place-yuyuan"]
    raw["days"][0]["items"][1]["place_ids"] = ["place-lujiazui"]
    raw["map_places"] = [
        {
            "id": "place-yuyuan",
            "name": "上海豫园",
            "query_name": "豫园",
            "geo": {"lng": 121.4925, "lat": 31.2277},
            "source": {
                "kind": "tool",
                "tool": "data__amap_geocode",
                "evidence_id": "geocode-yuyuan",
            },
        },
        {
            "id": "place-lujiazui",
            "name": "陆家嘴",
            "query_name": "陆家嘴",
            "geo": {"lng": 121.5025, "lat": 31.2370},
            "source": {
                "kind": "tool",
                "tool": "data__amap_geocode",
                "evidence_id": "geocode-lujiazui",
            },
        },
    ]
    raw["transport"] = [{
        "mode": "walking",
        "from_name": "上海豫园",
        "to_name": "陆家嘴",
        "from_place_id": "place-yuyuan",
        "to_place_id": "place-lujiazui",
        "day_index": 0,
        "duration_min": 43,
        "distance_km": 3.16,
        "source": {
            "kind": "tool",
            "tool": "data__amap_route",
            "evidence_id": "route-yuyuan-lujiazui",
        },
    }]
    itinerary = Itinerary.model_validate(raw)
    itinerary.transport_coverage = required_transport(itinerary)

    _verify_route_coverage(itinerary, [], [])

    local = [row for row in itinerary.transport_coverage if row.kind == "local"]
    assert [(row.from_name, row.to_name) for row in local] == [("上海豫园", "陆家嘴")]
    assert local[0].status == "verified"
    assert local[0].evidence_id == "route-yuyuan-lujiazui"


def test_local_coverage_does_not_canonicalize_multiple_bound_places(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["豫园周边散步", "陆家嘴观光"])
    raw["days"][0]["items"][0]["place_ids"] = ["place-yuyuan", "place-other"]
    raw["days"][0]["items"][1]["place_ids"] = ["place-lujiazui"]
    raw["map_places"] = [
        {
            "id": place_id,
            "name": name,
            "query_name": name,
            "geo": {"lng": longitude, "lat": 31.23},
            "source": {
                "kind": "tool",
                "tool": "data__amap_geocode",
                "evidence_id": f"geocode-{place_id}",
            },
        }
        for place_id, name, longitude in [
            ("place-yuyuan", "上海豫园", 121.4925),
            ("place-other", "豫园路", 121.4930),
            ("place-lujiazui", "陆家嘴", 121.5025),
        ]
    ]
    raw["transport"] = [{
        "mode": "walking",
        "from_name": "上海豫园",
        "to_name": "陆家嘴",
        "from_place_id": "place-yuyuan",
        "to_place_id": "place-lujiazui",
        "day_index": 0,
        "source": {
            "kind": "tool",
            "tool": "data__amap_route",
            "evidence_id": "route-yuyuan-lujiazui",
        },
    }]
    itinerary = Itinerary.model_validate(raw)
    itinerary.transport_coverage = required_transport(itinerary)

    _verify_route_coverage(itinerary, [], [])

    local = [row for row in itinerary.transport_coverage if row.kind == "local"]
    assert local[0].from_name == "豫园周边散步"
    assert local[0].status == "pending"
    assert local[0].evidence_id is None


def test_local_coverage_defaults_to_transit_when_explicit_modes_conflict(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["西湖", "断桥"])
    raw["transport"] = [
        {"mode": "walking", "from_name": "西湖", "to_name": "断桥", "source": {"kind": "inference"}},
        {"mode": "transit", "from_name": "西湖", "to_name": "断桥", "source": {"kind": "inference"}},
    ]

    local = [row for row in required_transport(Itinerary.model_validate(raw)) if row.kind == "local"]

    assert len(local) == 1
    assert local[0].mode == "transit"


def test_generic_activity_between_sights_does_not_create_route_endpoints(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["外滩", "自由活动与购物", "豫园"])

    local = [row for row in required_transport(Itinerary.model_validate(raw)) if row.kind == "local"]

    assert [(row.from_name, row.to_name) for row in local] == [("外滩", "豫园")]


def test_unverified_walks_are_not_removed_by_stale_coverage_status(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update({"origin": "南京", "destination": "上海"})
    raw["answer"] = "上海虹桥步行至外滩，返程步行至南京南。"
    raw["transport"] = [
        {
            "mode": "步行",
            "from_name": "上海虹桥",
            "to_name": "外滩/豫园区域",
            "source": {"kind": "tool", "tool": "data__amap_geocode"},
        },
        {
            "mode": "步行",
            "from_name": "上海虹桥",
            "to_name": "南京南",
            "source": {"kind": "tool", "tool": "data__amap_geocode"},
        },
    ]
    raw["transport_coverage"] = [
        {
            "id": "arrival",
            "day_index": 0,
            "date": raw["days"][0]["date"],
            "from_name": "上海虹桥站",
            "to_name": "外滩",
            "mode": "transit",
            "kind": "arrival",
            "status": "verified",
            "evidence_id": "route-arrival",
        },
        {
            "id": "return",
            "day_index": 0,
            "date": raw["days"][0]["date"],
            "from_name": "上海虹桥站",
            "to_name": "南京南站",
            "mode": "rail",
            "kind": "intercity",
            "status": "verified",
            "evidence_id": "rail-return",
        },
    ]
    itinerary = Itinerary.model_validate(raw)

    candidate = {0: ("上海虹桥", "外滩/豫园区域", None), 1: ("上海虹桥", "南京南", None)}
    assert not _remove_unverified_conflicting_walks(itinerary, [], [], candidate)

    assert len(itinerary.transport) == 2


def test_unverified_walk_is_removed_only_with_matching_route_evidence(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["answer"] = "上海虹桥步行至外滩。"
    raw["transport"] = [
        {"mode": "步行", "from_name": "上海虹桥站", "to_name": "外滩", "source": {"kind": "tool", "tool": "data__amap_geocode"}},
        {"mode": "transit", "from_name": "上海虹桥站", "to_name": "外滩", "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route-1"}},
        {"mode": "taxi", "from_name": "外滩", "to_name": "豫园", "source": {"kind": "knowledge"}},
    ]
    raw["transport_coverage"] = [{
        "id": "arrival", "day_index": 0, "date": raw["days"][0]["date"],
        "from_name": "上海虹桥站", "to_name": "外滩", "mode": "transit",
        "kind": "arrival", "status": "verified", "evidence_id": "route-1",
    }]
    itinerary = Itinerary.model_validate(raw)
    issues = ["rail_fact_unverified: transport[2] source missing"]
    messages = [{
        "role": "tool",
        "tool_call_id": "route-1",
        "content": json.dumps({"ok": True, "tool": "data__amap_route", "data": {"routes": [{"distance_m": 1000}]}}, ensure_ascii=False),
    }]

    candidate = {0: ("上海虹桥站", "外滩", None)}
    assert _remove_unverified_conflicting_walks(itinerary, issues, messages, candidate)
    assert [(leg.from_name, leg.to_name) for leg in itinerary.transport] == [
        ("上海虹桥站", "外滩"), ("外滩", "豫园")
    ]
    assert "步行至外滩" not in itinerary.answer
    assert issues == ["rail_fact_unverified: transport[1] source missing"]


def executor(requests):
    async def execute(calls):
        output = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            requests.append((name, args))
            if name.endswith("geocode"):
                data = [{"id": args["address"], "name": args["address"], "level": "兴趣点", "location": "120.15,30.24"}]
            else:
                data = {"mode": args["mode"], "routes": [{"duration_s": 600, "distance_m": 1000, "fare_cny": 0,
                        "geometry": f"{args['origin']};{args['destination']}"}]}
            output.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"ok": True, "tool": name, "data": data})})
        return output
    return execute


@pytest.mark.asyncio
async def test_run03_like_candidate_keeps_only_evidence_bound_rail_and_removes_fake_walks(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(
        origin="南京", destination="上海", start_date="2026-10-24",
        end_date="2026-10-25", travelers=1,
    )
    raw["transport_coverage"] = []
    raw["map_places"] = []
    raw["days"] = [
        {
            "date": "2026-10-24",
            "items": [
                {"title": "外滩", "kind": "attraction", "source": {"kind": "knowledge"}},
                {"title": "南京南出发", "kind": "transport", "time_slot": "08:30-10:13", "duration_min": 103,
                 "tips": "乘坐G7175次列车，二等座162元/人。", "source": {"kind": "tool", "tool": "rail__get-tickets"}},
            ],
        },
        {
            "date": "2026-10-25",
            "items": [
                {"title": "上海虹桥出发", "kind": "transport", "time_slot": "08:30-19:25", "duration_min": 59,
                 "tips": "乘坐G32次列车，二等座153元/人。", "source": {"kind": "tool", "tool": "rail__get-tickets"}},
                {"title": "南京南到达", "kind": "transport", "time_slot": "19:25-20:24", "duration_min": 59,
                 "tips": "乘坐G32次列车，二等座153元/人。", "source": {"kind": "tool", "tool": "rail__get-tickets"}},
            ],
        },
    ]
    raw["transport"] = [
        {"mode": "高铁", "from_name": "南京南站", "to_name": "上海虹桥站", "day_index": 0,
         "summary": "G7175次，二等座 ¥162", "fare_cny": 162,
         "source": {"kind": "tool", "tool": "rail__get-tickets"}},
        {"mode": "高铁", "from_name": "上海虹桥站", "to_name": "南京南站", "day_index": 1,
         "summary": "G32次，二等座 ¥153", "fare_cny": 153,
         "source": {"kind": "tool", "tool": "rail__get-tickets"}},
        {"mode": "步行", "from_name": "上海虹桥", "to_name": "外滩/豫园区域", "day_index": 0,
         "summary": "从虹桥站步行至外滩，约50分钟。", "source": {"kind": "tool", "tool": "data__amap_geocode"}},
        {"mode": "步行", "from_name": "上海虹桥", "to_name": "南京南", "day_index": 1,
         "summary": "从虹桥站步行至南京南站，约1小时。", "source": {"kind": "tool", "tool": "data__amap_geocode"}},
    ]
    g7175 = {
        "start_date": "2026-10-24", "start_train_code": "G7175", "start_time": "09:10",
        "arrive_time": "10:13", "lishi": "01:03", "from_station": "南京南",
        "to_station": "上海虹桥", "prices": [{"seat_name": "二等座", "price": 162, "num": "有"}],
    }
    g32 = {
        "start_date": "2026-10-25", "start_train_code": "G32", "start_time": "19:25",
        "arrive_time": "20:24", "lishi": "00:59", "from_station": "上海虹桥",
        "to_station": "南京南", "prices": [{"seat_name": "二等座", "price": 153, "num": "有"}],
    }
    messages = [{"role": "user", "content": "2026年10月24日至25日南京上海往返，选择二等座。"}]
    for call_id, origin, destination, date, candidate in (
        ("rail-out", "南京", "上海", "2026-10-24", g7175),
        ("rail-return", "上海", "南京", "2026-10-25", g32),
    ):
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {"fromStation": origin, "toStation": destination, "date": date}),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"ok": True, "tool": "rail__get-tickets", "data": [candidate]}, ensure_ascii=False)},
        ])

    async def execute(calls):
        output = []
        points = {
            "外滩": ("121.4900,31.2400", "风景名胜;景区"),
            "上海虹桥站": ("121.3200,31.2000", "交通设施服务;火车站;火车站"),
            "南京南站": ("118.8000,31.9700", "交通设施服务;火车站;火车站"),
        }
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_geocode":
                match = next(((label, *values) for label, values in points.items() if label in args["address"]), None)
                data = [{"id": match[0], "name": match[0], "formatted_address": f"上海市{match[0]}", "location": match[1], "level": "兴趣点", "type": match[2]}] if match else None
            else:
                origin = [float(value) for value in args["origin"].split(",")]
                destination = [float(value) for value in args["destination"].split(",")]
                distance = ((origin[0] - destination[0]) ** 2 + (origin[1] - destination[1]) ** 2) ** 0.5 * 111_200 + 500
                data = {"mode": args.get("mode", "transit"), "routes": [{"duration_s": 1200, "distance_m": distance, "fare_cny": 2}]}
            output.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"ok": True, "tool": name, "data": data}, ensure_ascii=False)})
        return output

    completed = await complete_map_evidence(raw, messages, execute)
    result, issues = finalize_output(completed, messages)

    assert [leg["route_name"] if "route_name" in leg else leg.get("summary") for leg in result["transport"] if leg["source"]["tool"] == "rail__get-tickets"]
    assert not any(
        leg["mode"] in {"步行", "walking", "walk"}
        and leg["from_name"] == "上海虹桥"
        and leg["to_name"] == "南京南"
        for leg in result["transport"]
    )
    ambiguous_walk = next(
        leg for leg in result["transport"]
        if leg["mode"] in {"步行", "walking", "walk"}
        and leg["to_name"] == "外滩/豫园区域"
    )
    assert ambiguous_walk["source"]["kind"] == "knowledge"
    assert ambiguous_walk["source"]["evidence_id"] is None
    assert result["days"][0]["items"][1]["title"] == "铁路交通待核验"
    assert result["days"][1]["items"][0]["title"] == "铁路交通待核验"
    assert result["days"][1]["items"][1]["source"]["tool"] == "rail__get-tickets"
    assert result["days"][1]["items"][1]["source"]["evidence_id"] == "rail-return"
    arrival = next(row for row in result["transport_coverage"] if row["kind"] == "arrival")
    assert arrival["status"] == "pending"
    assert arrival["reason"] == "路线证据未通过最终核验。"
    assert any(issue.startswith("rail_fact_unverified: days[0].items[1]") for issue in issues)


@pytest.mark.parametrize("matches_ticket", [False, True])
def test_rail_day_item_binding_is_exact_and_unmatched_schedule_stays_partial(
    matches_ticket, sample_itinerary
):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(
        origin="南京", destination="上海", start_date="2026-10-24",
        end_date="2026-10-24", travelers=2,
    )
    raw["transport_coverage"] = []
    raw["days"] = [{
        "date": "2026-10-24",
        "items": [{
            "time_slot": "09:10-10:13" if matches_ticket else "08:30-10:13",
            "title": "南京南出发" if matches_ticket else "抵达上海",
            "kind": "transport",
            "duration_min": 63 if matches_ticket else 103,
            "fixed_time": True,
            "tips": (
                "乘坐G7175次，二等座162元/人。"
                if matches_ticket
                else "高铁到达后，根据天气调整室内活动。"
            ),
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        }],
    }]
    raw["transport"] = [{
        "mode": "高铁", "from_name": "南京南站", "to_name": "上海虹桥站",
        "day_index": 0, "departure_window": "09:10-10:13", "duration_min": 63,
        "fare_cny": 162, "summary": "G7175次，09:10-10:13，二等座 ¥162。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    candidate = {
        "start_date": "2026-10-24", "start_train_code": "G7175",
        "start_time": "09:10", "arrive_time": "10:13", "lishi": "01:03",
        "from_station": "南京南", "to_station": "上海虹桥",
        "prices": [{"seat_name": "二等座", "price": 162, "num": "有"}],
    }
    messages = [
        {"role": "user", "content": "2026年10月24日南京到上海，二等座。"},
        tool_call("rail-out", "rail__get-tickets", {
            "fromStation": "南京", "toStation": "上海", "date": "2026-10-24",
        }),
        {"role": "tool", "tool_call_id": "rail-out", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [candidate],
        }, ensure_ascii=False)},
    ]

    result, issues = finalize_output(raw, messages)
    item = result["days"][0]["items"][0]

    if matches_ticket:
        assert item["source"]["kind"] == "tool"
        assert item["source"]["evidence_id"] == "rail-out"
        assert not any(
            issue.startswith("rail_fact_unverified: days[0].items[0]")
            for issue in issues
        )
    else:
        assert item["source"]["kind"] == "knowledge"
        assert item["title"] == "铁路交通待核验"
        assert item["time_slot"] == "08:30-10:13"
        assert item["duration_min"] == 103
        assert item["fixed_time"] is False
        assert "暂定排程窗口" in item["tips"]
        assert any(
            issue.startswith("rail_fact_unverified: days[0].items[0]")
            for issue in issues
        )
        assert not any(
            issue.startswith("detail_incomplete: days[0].items[0]")
            for issue in issues
        )
        assert any(
            "不代表已核验发到时刻" in note for note in result["unconfirmed"]
        )
        assert check_itinerary(
            result, query="2026年10月24日南京到上海，二等座。"
        )["valid"] is True


def test_hyphenated_shanghai_rail_day_item_binds_verified_transport(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(
        origin="南京", destination="上海", start_date="2026-10-26",
        end_date="2026-10-26", travelers=2,
    )
    raw["days"] = [{
        "date": "2026-10-26",
        "items": [{
            "time_slot": "10:29-11:31", "title": "南京南-上海虹桥",
            "kind": "transport", "duration_min": 62, "fixed_time": True,
            "tips": "G455次二等座¥153/人，共306元。",
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        }],
    }]
    raw["transport"] = [{
        "mode": "rail", "from_name": "南京南站", "to_name": "上海虹桥站",
        "day_index": 0, "departure_window": "10:29-11:31", "duration_min": 62,
        "fare_cny": 153, "summary": "G455次，10:29-11:31，二等座 ¥153（查询时余票：有）",
        "source": {
            "kind": "tool", "tool": "rail__get-tickets",
            "evidence_id": "shanghai-out",
        },
    }]
    candidate = {
        "start_date": "2026-10-26", "start_train_code": "G455",
        "start_time": "10:29", "arrive_time": "11:31", "lishi": "01:02",
        "from_station": "南京南", "to_station": "上海虹桥",
        "prices": [{"seat_name": "二等座", "price": 153, "num": "有"}],
    }
    messages = [
        {"role": "user", "content": "2026年10月26日南京到上海，二等座单程。"},
        tool_call("shanghai-out", "rail__get-tickets", {
            "fromStation": "南京", "toStation": "上海", "date": "2026-10-26",
        }),
        {"role": "tool", "tool_call_id": "shanghai-out", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [candidate],
        }, ensure_ascii=False)},
    ]

    result, issues = finalize_output(raw, messages)
    item = result["days"][0]["items"][0]

    assert item["title"] == "南京南-上海虹桥"
    assert item["tips"] == "G455次二等座¥153/人，共306元。"
    assert item["source"]["evidence_id"] == "shanghai-out"
    assert not any(issue.startswith("rail_fact_unverified: days[0].items[0]") for issue in issues)


def _wrapped_hangzhou_rail_case(sample_itinerary, *, source_tool=None, from_name="南京南", to_name="杭州东"):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(
        origin="南京", destination="杭州", start_date="2026-10-26",
        end_date="2026-10-26", travelers=1,
    )
    raw["days"] = [{"date": "2026-10-26", "items": []}]
    raw["transport"] = [{
        "mode": "rail", "from_name": from_name, "to_name": to_name,
        "day_index": 0, "departure_window": "第1天",
        "summary": "G223次二等座，已核验。",
        "source": {
            "kind": "tool",
            "tool": source_tool or "railway_12306_query_result_f5f99eb5bf10",
        },
    }]
    candidate = {
        "start_date": "2026-10-26", "start_train_code": "G223",
        "start_time": "07:26", "arrive_time": "08:33", "lishi": "01:07",
        "from_station": "南京南", "to_station": "杭州东",
        "prices": [{"seat_name": "二等座", "price": 127, "num": "有"}],
    }
    messages = [
        {"role": "user", "content": "2026年10月26日南京到杭州，单程二等座。"},
        tool_call("research_f5f99eb5bf10", "rail__get-tickets", {
            "fromStation": "南京南", "toStation": "杭州东", "date": "2026-10-26",
        }),
        {"role": "tool", "tool_call_id": "research_f5f99eb5bf10", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [candidate],
        }, ensure_ascii=False)},
    ]
    return raw, messages


def test_wrapped_hangzhou_rail_result_binds_only_the_exact_real_query(sample_itinerary):
    raw, messages = _wrapped_hangzhou_rail_case(sample_itinerary)

    result, issues = finalize_output(raw, messages)
    leg = next(item for item in result["transport"] if item["mode"] == "rail")

    assert leg["source"]["tool"] == "rail__get-tickets"
    assert leg["source"]["evidence_id"] == "research_f5f99eb5bf10"
    assert leg["summary"].startswith("G223次，07:26-08:33，二等座 ¥127")
    assert not any(issue.startswith("rail_fact_unverified: transport[") for issue in issues)


@pytest.mark.parametrize("duplicate", ["call", "result"])
def test_wrapped_hangzhou_rail_pointer_rejects_duplicate_query_evidence(
    duplicate, sample_itinerary,
):
    raw, messages = _wrapped_hangzhou_rail_case(sample_itinerary)
    duplicate_message = deepcopy(messages[1 if duplicate == "call" else 2])
    messages.append(duplicate_message)

    result, _issues = finalize_output(raw, messages)
    leg = next(item for item in result["transport"] if item["mode"] == "rail")

    assert leg["source"]["kind"] == "knowledge"
    assert leg["source"]["evidence_id"] is None
    assert _wrapped_rail_result_id(
        "railway_12306_query_result_f5f99eb5bf10", messages
    ) is None


def test_wrapped_hangzhou_rail_pointer_rejects_wrong_direction(sample_itinerary):
    raw, messages = _wrapped_hangzhou_rail_case(
        sample_itinerary, from_name="杭州东", to_name="南京南",
    )

    result, _issues = finalize_output(raw, messages)
    leg = next(item for item in result["transport"] if item["mode"] == "rail")

    assert leg["source"]["kind"] == "knowledge"
    assert leg["fare_cny"] is None
    assert leg["departure_window"] is None


@pytest.mark.parametrize(
    ("direction", "title", "time_slot", "duration_min", "fare", "evidence_shape", "expected"),
    [
        ("outbound", "南京南→上海虹桥", "09:10-10:13", 63, 162, "single", True),
        ("outbound", "南京南→上海虹桥", "09:10-10:13", 63, 162, "yen_claim", True),
        ("return", "上海虹桥→南京南", "19:55-20:56", 61, 162, "single", True),
        ("outbound", "铁路交通", "09:10-10:13", 63, 162, "single", False),
        ("outbound", "南京站→上海虹桥", "09:10-10:13", 63, 162, "single", False),
        ("outbound", "上海虹桥→南京南", "09:10-10:13", 63, 162, "single", False),
        ("outbound", "南京南→上海虹桥", "08:30-09:33", 63, 162, "single", False),
        ("outbound", "南京南→上海虹桥", "09:10-10:13", 63, 163, "single", True),
        ("outbound", "南京南→上海虹桥", "09:10-10:13", 63, 162, "duplicate_candidate", False),
        ("outbound", "南京南→上海虹桥", "09:10-10:13", 63, 162, "duplicate_price", False),
    ],
)
def test_rail_day_item_binding_accepts_only_exact_directed_route_titles(
    direction, title, time_slot, duration_min, fare, evidence_shape, expected,
    sample_itinerary,
):
    from_station, to_station, train_code, travel_date, start, arrive, duration = (
        ("南京南", "上海虹桥", "G7175", "2026-10-24", "09:10", "10:13", "01:03")
        if direction == "outbound"
        else ("上海虹桥", "南京南", "G7176", "2026-10-25", "19:55", "20:56", "01:01")
    )
    day_index = 0 if direction == "outbound" else 1
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(
        origin="南京", destination="上海", start_date="2026-10-24",
        end_date="2026-10-25", travelers=2,
    )
    raw["transport_coverage"] = []
    raw["days"] = [
        {"date": date, "items": []}
        for date in ("2026-10-24", "2026-10-25")
    ]
    raw["days"][day_index]["items"] = [{
        "time_slot": time_slot,
        "title": title,
        "kind": "transport",
        "duration_min": duration_min,
        "fixed_time": True,
        "tips": (
            f"乘坐{train_code}次，二等座¥{fare}/人。"
            if evidence_shape == "yen_claim"
            else f"乘坐{train_code}次，二等座{fare}元/人。"
        ),
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    raw["transport"] = [{
        "mode": "高铁",
        "from_name": from_station + "站",
        "to_name": to_station + "站",
        "day_index": day_index,
        "departure_window": f"{start}-{arrive}",
        "duration_min": duration_min,
        "fare_cny": fare,
        "summary": f"{train_code}次，{start}-{arrive}，二等座 ¥{fare}。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    candidate = {
        "start_date": travel_date,
        "start_train_code": train_code,
        "start_time": start,
        "arrive_time": arrive,
        "lishi": duration,
        "from_station": from_station,
        "to_station": to_station,
        "prices": [{"seat_name": "二等座", "price": 162, "num": "有"}],
    }
    if evidence_shape == "duplicate_candidate":
        ticket_results = [candidate, deepcopy(candidate)]
    elif evidence_shape == "duplicate_price":
        candidate["prices"].append({"seat_name": "二等座", "price": 162, "num": "有"})
        ticket_results = [candidate]
    else:
        ticket_results = [candidate]
    query_from, query_to = (
        ("南京", "上海") if direction == "outbound" else ("上海", "南京")
    )
    messages = [
        {"role": "user", "content": "2026年10月24日至25日南京上海往返，二等座。"},
        tool_call("rail-selected", "rail__get-tickets", {
            "fromStation": query_from,
            "toStation": query_to,
            "date": travel_date,
        }),
        {"role": "tool", "tool_call_id": "rail-selected", "content": json.dumps({
            "ok": True,
            "tool": "rail__get-tickets",
            "data": ticket_results,
        }, ensure_ascii=False)},
    ]

    result, issues = finalize_output(raw, messages)
    item = result["days"][day_index]["items"][0]

    if expected:
        assert item["source"]["kind"] == "tool"
        assert item["source"]["evidence_id"] == "rail-selected"
        if fare != 162:
            assert "162" in item["tips"]
            assert "163" not in item["tips"]
        assert not any(
            issue.startswith(f"rail_fact_unverified: days[{day_index}].items[0]")
            for issue in issues
        )
    else:
        assert item["source"]["kind"] == "knowledge"
        assert item["title"] == "铁路交通待核验"
        assert any(
            issue.startswith(f"rail_fact_unverified: days[{day_index}].items[0]")
            for issue in issues
        )


@pytest.mark.parametrize("query,remove_caveat", [
    ("2026年10月26日至27日去杭州玩两天", True),
    ("去杭州玩两天，日期还没定", False),
    ("2026年10月28日至29日去杭州玩两天", False),
])
def test_verified_exact_date_weather_removes_stale_sample_date_caveat(query, remove_caveat):
    itinerary = Itinerary(
        answer="",
        request_summary=RequestSummary(
            destination="杭州",
            start_date="2026-10-26",
            end_date="2026-10-27",
        ),
        days=[
            Day(
                date=day_date,
                weather=Weather(
                    source=Source(
                        kind="tool",
                        tool="open_meteo__weather_forecast",
                        evidence_id=f"weather-{day_date}",
                    )
                ),
            )
            for day_date in ("2026-10-26", "2026-10-27")
        ],
        unconfirmed=[
            "天气情况（参考日期，非确定行期）",
            "天气数据为参考日期2026-10-26的预测，不代表用户确定的行程日期。",
            "步行距离未按导航逐段累计，待核验。",
        ],
    )

    original_notes = list(itinerary.unconfirmed)
    _remove_superseded_weather_sample_notes(itinerary, [{"role": "user", "content": query}])

    assert itinerary.unconfirmed == (
        ["步行距离未按导航逐段累计，待核验。"] if remove_caveat else original_notes
    )


def test_incomplete_weather_evidence_keeps_sample_date_caveat():
    itinerary = Itinerary(
        answer="",
        request_summary=RequestSummary(
            destination="杭州",
            start_date="2026-10-26",
            end_date="2026-10-27",
        ),
        days=[
            Day(
                date="2026-10-26",
                weather=Weather(
                    source=Source(
                        kind="tool",
                        tool="open_meteo__weather_forecast",
                        evidence_id="weather-2026-10-26",
                    )
                ),
            ),
            Day(
                date="2026-10-27",
                weather=Weather(source=Source(kind="inference")),
            ),
        ],
        unconfirmed=["天气情况（参考日期，非确定行期）"],
    )

    _remove_superseded_weather_sample_notes(
        itinerary, [{"role": "user", "content": "2026年10月26日至27日去杭州玩两天"}]
    )

    assert itinerary.unconfirmed == ["天气情况（参考日期，非确定行期）"]


@pytest.mark.parametrize("query", [
    "每天步行不超过4公里，午间休息",
    "每日步行≤4000米",
])
def test_walking_cap_does_not_trust_a_model_source_claim_without_current_messages(sample_itinerary, query):
    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.transport = [TransportItem(
        mode="walking", from_name="西湖", to_name="孤山", day_index=0,
        distance_km=4.5,
        source=Source(kind="tool", tool="data__amap_route", evidence_id="walk-route"),
    )]
    issues = []

    _check_walking_limit(itinerary, [{"role": "user", "content": query}], issues)

    coverage = itinerary.walking_coverage[0]
    assert coverage.known_distance_m == 0
    assert coverage.status == "pending"
    assert "4公里" in itinerary.unconfirmed[-1]
    assert not any(issue.startswith("constraint_exceeded: walking_limit:") for issue in issues)
    assert "constraint_unverified: walking_limit" in issues


def test_walking_cap_does_not_treat_model_estimate_as_verified_distance(sample_itinerary):
    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.transport = [TransportItem(
        mode="walking", from_name="西湖", to_name="孤山", day_index=0,
        distance_km=8, source=Source(kind="inference"),
    )]
    issues = []

    _check_walking_limit(itinerary, [{"role": "user", "content": "每天步行不超过4公里"}], issues)

    assert issues == ["constraint_unverified: walking_limit"]
    assert "已经超过上限" not in itinerary.unconfirmed[-1]
    assert "高德路线证据" in itinerary.unconfirmed[-1]


def test_walking_cap_does_not_double_count_copies_of_one_route(sample_itinerary):
    itinerary = Itinerary.model_validate(sample_itinerary)
    route = TransportItem(
        mode="walking", from_name="西湖", to_name="孤山", day_index=0,
        distance_km=2.5,
        source=Source(kind="tool", tool="data__amap_route", evidence_id="same-route"),
    )
    itinerary.transport = [route, route.model_copy(deep=True)]
    issues = []

    _check_walking_limit(itinerary, [{"role": "user", "content": "每天步行不超过4公里"}], issues)

    assert issues == ["constraint_unverified: walking_limit"]
    assert itinerary.walking_coverage[0].known_distance_m == 0
    assert "重复路线缺少稳定执行标识" in itinerary.unconfirmed[-1]


def test_revisit_and_departure_hubs_remain_separate_requirements(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["西湖", "灵隐寺", "西湖"])
    raw["request_summary"]["origin"] = "深圳市"
    raw["transport"] = [
        {"mode": "rail", "from_name": "深圳北站", "to_name": "杭州东站", "source": {"kind": "tool", "tool": "rail__get-tickets"}},
        {"mode": "rail", "from_name": "杭州西站", "to_name": "深圳北站", "source": {"kind": "inference"}},
    ]
    rows = required_transport(Itinerary.model_validate(raw))
    assert [(row.from_name, row.to_name) for row in rows if row.kind == "local"] == [("西湖", "灵隐寺"), ("灵隐寺", "西湖")]
    assert any(row.kind == "departure" and row.to_name == "杭州西站" for row in rows)


def test_nested_return_train_creates_station_specific_return_coverage(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    raw["request_summary"].update(origin="上海", destination="苏州")
    raw["transport"] = [{
        "mode": "铁路", "from_name": "上海松江站", "to_name": "苏州南站",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"},
        "alternatives": [{
            "mode": "铁路", "from_name": "苏州南站", "to_name": "上海松江站",
            "route_name": "G8364", "time_window": "18:19-18:33", "duration_min": 14,
            "fare_cny": 24, "instruction": "G8364二等座24元。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
        }],
    }]

    rows = required_transport(Itinerary.model_validate(raw))
    city_legs = [row for row in rows if row.kind == "intercity"]
    assert {(row.from_name, row.to_name) for row in city_legs} == {
        ("上海松江站", "苏州南站"), ("苏州南站", "上海松江站")
    }


def test_top_level_and_nested_return_train_share_one_end_date_coverage(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    raw["request_summary"].update(origin="上海", destination="苏州")
    raw["days"][0]["date"] = "2026-10-24"
    next_day = deepcopy(raw["days"][0])
    next_day["date"] = "2026-10-25"
    next_day["items"] = [{"title": "返程前休息", "kind": "rest", "source": {"kind": "knowledge"}}]
    raw["days"].append(next_day)
    raw["transport"] = [
        {
            "mode": "铁路", "from_name": "上海松江站", "to_name": "苏州南站",
            "day_index": 0, "summary": "G7001次，上海松江站至苏州南站。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"},
            "route_steps": [{
                "mode": "铁路", "from_name": "上海松江站", "to_name": "苏州南站",
                "route_name": "G7001", "instruction": "乘坐G7001次列车。",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"},
            }],
        },
        {
            "mode": "铁路", "from_name": "苏州南站", "to_name": "上海松江站",
            "day_index": 0, "summary": "G7002次，苏州南站至上海松江站。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
            "route_steps": [{
                "mode": "铁路", "from_name": "苏州南站", "to_name": "上海松江站",
                "route_name": "G7002", "instruction": "乘坐G7002次列车。",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
            }],
        },
        {
            "mode": "铁路", "from_name": "苏州南站", "to_name": "上海松江站",
            "day_index": 0, "summary": "G7004次，另一条查询证据。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return-alt"},
        },
    ]

    coverage = [
        leg for leg in required_transport(Itinerary.model_validate(raw))
        if leg.kind == "intercity"
    ]
    outbound = [leg for leg in coverage if leg.from_name == "上海松江站"]
    returning = [leg for leg in coverage if leg.from_name == "苏州南站"]

    assert len(outbound) == 1
    assert outbound[0].date == "2026-10-24"
    assert len(returning) == 2
    assert {leg.date for leg in returning} == {"2026-10-25"}
    assert {(leg.from_name, leg.to_name) for leg in returning} == {
        ("苏州南站", "上海松江站")
    }
    assert len({leg.id for leg in returning}) == 2


@pytest.mark.parametrize("matching_date", [True, False])
def test_rail_booking_date_reaches_coverage_for_station_outside_city_prefix(sample_itinerary, matching_date):
    raw = itinerary_with_names(sample_itinerary, ["人民公园"])
    raw["request_summary"].update(
        origin="重庆", destination="成都", start_date="2026-10-24", end_date="2026-10-25", travelers=1,
    )
    raw["days"][0]["date"] = "2026-10-24"
    raw["days"].append({"date": "2026-10-25", "items": []})
    raw["transport"] = [{
        "mode": "train", "from_name": "成都东站", "to_name": "沙坪坝站", "summary": "G8647次，二等座 141元。",
        "departure_window": "16:39-18:01", "duration_min": 82, "fare_cny": 141,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
    }]
    tickets = [{
        "start_date": "2026-10-25" if matching_date else "2026-10-24", "start_train_code": "G8647",
        "start_time": "16:39", "arrive_time": "18:01", "lishi": "01:22",
        "from_station": "成都东", "to_station": "沙坪坝",
        "prices": [{"seat_name": "二等座", "price": 141, "num": "有"}],
    }]
    messages = [
        tool_call("return", "rail__get-tickets", {"fromStation": "成都", "toStation": "重庆", "date": "2026-10-25"}),
        {"role": "tool", "tool_call_id": "return", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": tickets,
        }, ensure_ascii=False)},
    ]
    itinerary = Itinerary.model_validate(raw)

    _prepare_rail_facts(itinerary, messages)

    assert itinerary.transport[0].day_index == (1 if matching_date else None)
    coverage = next(row for row in required_transport(itinerary) if row.to_name == "沙坪坝站")
    assert coverage.date == ("2026-10-25" if matching_date else "2026-10-24")
    assert itinerary.transport[0].source.evidence_id == "return"


@pytest.mark.parametrize("destination", ["沙坪坝站", "重庆西站"])
def test_rail_coverage_rejects_wrong_station_even_when_ticket_code_and_time_match(sample_itinerary, destination):
    from agent.runtime.finalization import _pending_required_rail_issues
    from tests.itinerary.test_route_schedule import _bind_test_rail_evidence

    raw = itinerary_with_names(sample_itinerary, ["人民公园"])
    raw["request_summary"].update(
        origin="重庆", destination="成都", start_date="2026-10-24", end_date="2026-10-25", travelers=1,
    )
    raw["days"][0]["date"] = "2026-10-24"
    raw["days"].append({"date": "2026-10-25", "items": []})
    raw["transport"] = [{
        "mode": "rail", "from_name": "成都东站", "to_name": "沙坪坝站",
        "day_index": 1, "status": "verified", "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    messages = _bind_test_rail_evidence(
        raw, 0, evidence_id="return", train_code="G8647", departure="16:39", arrival="18:01", duration=82, fare=141,
    )
    raw["transport"][0]["to_name"] = destination

    output, issues = finalize_output(raw, messages)
    row = next(row for row in output["transport_coverage"]
               if row["kind"] == "intercity" and row["to_name"] == destination)
    if destination == "沙坪坝站":
        assert (row["status"], row["evidence_id"]) == ("verified", "return")
    else:
        assert (row["status"], row["evidence_id"]) == ("pending", None)
        assert any(issue.startswith("rail_fact_unverified:") for issue in issues)
        assert any(destination in issue for issue in _pending_required_rail_issues(output, messages))


def test_free_time_placeholder_does_not_create_transfer_but_keeps_rail_coverage(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["返程前自由时间"])
    raw["request_summary"].update(origin="上海", destination="苏州")
    raw["transport"] = [
        {
            "mode": "铁路", "from_name": "上海松江站", "to_name": "苏州南站",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"},
        },
        {
            "mode": "铁路", "from_name": "苏州南站", "to_name": "上海松江站",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
        },
    ]

    coverage = required_transport(Itinerary.model_validate(raw))

    assert {(row.from_name, row.to_name) for row in coverage if row.kind == "intercity"} == {
        ("上海松江站", "苏州南站"), ("苏州南站", "上海松江站"),
    }
    assert not any(row.from_name == "返程前自由时间" for row in coverage)


@pytest.mark.asyncio
async def test_map_completion_queries_final_selected_return_station(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["拙政园", "平江路"])
    raw["request_summary"].update(
        origin="上海", destination="苏州逛园林", start_date="2026-10-28",
        end_date="2026-10-28", travelers=1, budget_cny=800,
    )
    raw["days"][0]["date"] = "2026-10-28"
    raw["transport"] = [
        {
            "mode": "铁路", "from_name": "上海松江站", "to_name": "苏州南站",
            "summary": "G3091次，二等座 ¥15",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-out"},
        },
        {
            "mode": "铁路", "from_name": "苏州南站", "to_name": "上海松江站",
            "summary": "G19次，18:10返程二等座，票价44元/人（工具核验）",
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        },
    ]
    raw["transport_coverage"] = [
        {
            "id": "local-sights", "day_index": 0, "date": "2026-10-28",
            "from_name": "拙政园", "to_name": "平江路", "mode": "transit",
            "kind": "local", "status": "pending",
        },
        {
            "id": "arrival-south", "day_index": 0, "date": "2026-10-28",
            "from_name": "苏州南站", "to_name": "拙政园", "mode": "transit",
            "kind": "arrival", "status": "pending",
        },
        {
            "id": "stale-departure-south", "day_index": 0, "date": "2026-10-28",
            "from_name": "平江路", "to_name": "苏州南站", "mode": "transit",
            "kind": "departure", "status": "verified", "evidence_id": "route-to-south",
        },
        {
            "id": "outbound-south", "day_index": 0, "date": "2026-10-28",
            "from_name": "上海松江站", "to_name": "苏州南站", "mode": "铁路",
            "kind": "intercity", "status": "pending",
        },
        {
            "id": "stale-return-south", "day_index": 0, "date": "2026-10-28",
            "from_name": "苏州南站", "to_name": "上海松江站", "mode": "铁路",
            "kind": "intercity", "status": "pending",
        },
    ]

    messages = [{"role": "user", "content": "上海苏州当天往返，二等座，2026年10月28日。"}]
    candidates = [
        (
            "rail-out", "上海", "苏州",
            {"start_date": "2026-10-28", "start_train_code": "G3091", "start_time": "06:38",
             "arrive_time": "06:53", "lishi": "00:15", "from_station": "上海松江",
             "to_station": "苏州南", "prices": [{"seat_name": "二等座", "price": 15, "num": "有"}]},
        ),
        (
            "rail-return", "苏州", "上海",
            [
                {"start_date": "2026-10-28", "start_train_code": "G8364", "start_time": "18:19",
                 "arrive_time": "18:33", "lishi": "00:14", "from_station": "苏州南",
                 "to_station": "上海松江", "prices": [{"seat_name": "二等座", "price": 24, "num": "有"}]},
                {"start_date": "2026-10-28", "start_train_code": "G19", "start_time": "18:10",
                 "arrive_time": "18:32", "lishi": "00:22", "from_station": "苏州北",
                 "to_station": "上海虹桥", "prices": [{"seat_name": "二等座", "price": 44, "num": "有"}]},
            ],
        ),
    ]
    for call_id, origin, destination, candidate in candidates:
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {
                "date": "2026-10-28", "fromStation": origin, "toStation": destination,
            }),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": candidate if isinstance(candidate, list) else [candidate],
            }, ensure_ascii=False)},
        ])
    for call_id, name, location, place_type in (
        ("geo-zhuozheng", "拙政园", "120.629211,31.324194", "风景名胜;景区"),
        ("geo-pingjiang", "平江路", "120.634556,31.313969", "风景名胜;景区"),
        ("geo-south", "苏州南站", "120.799458,31.062892", "交通设施服务;火车站;火车站"),
    ):
        messages.extend([
            tool_call(call_id, "data__amap_geocode", {"address": name, "city": "苏州"}),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "data__amap_geocode", "data": [{
                    "id": call_id, "name": name, "formatted_address": f"江苏省苏州市{name}",
                    "location": location, "level": "兴趣点", "type": place_type,
                }],
            }, ensure_ascii=False)},
        ])

    route_queries = []
    geocode_queries = []

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_geocode":
                address = args["address"]
                geocode_queries.append(address)
                matches = {
                    "拙政园": ("拙政园", "120.629211,31.324194", "景区"),
                    "平江路": ("平江路", "120.634556,31.313969", "景区"),
                    "苏州南站": ("苏州南站", "120.799458,31.062892", "火车站"),
                    "苏州北站": ("苏州北站", "120.634,31.420", "火车站"),
                }
                match = matches.get(address)
                data = [{"id": match[0], "name": match[0], "location": match[1], "level": "兴趣点", "type": "交通设施服务;火车站;火车站" if "站" in match[0] else "风景名胜;景区"}] if match else None
            else:
                route_queries.append(args)
                data = {"mode": args.get("mode", "transit"), "routes": [{"duration_s": 1200, "distance_m": 4000}]}
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({
                    "ok": True,
                    "tool": name,
                    "data": data,
                }, ensure_ascii=False),
            })
        return results

    completed = await complete_map_evidence(raw, messages, execute)
    result, _ = finalize_output(completed, messages)

    coverage = result["transport_coverage"]
    selected_return = next(
        row for row in coverage
        if row["kind"] == "intercity" and row["from_name"] == "苏州北站"
    )
    updated_departure = next(
        row for row in coverage
        if row["kind"] == "departure" and row["to_name"] == "苏州北站"
    )
    assert selected_return["to_name"] == "上海虹桥站"
    assert selected_return["status"] == "verified"
    assert selected_return["evidence_id"] == "rail-return"
    assert updated_departure["status"] == "verified"
    assert updated_departure.get("evidence_id")
    north_place = next(place for place in result["map_places"] if place["name"] == "苏州北站")
    pingjiang_place = next(place for place in result["map_places"] if place["name"] == "平江路")
    assert geocode_queries.count("苏州北站") == 1
    assert north_place["geo"] == {"lng": 120.634, "lat": 31.420}
    assert any(
        query["origin"] == f"{pingjiang_place['geo']['lng']},{pingjiang_place['geo']['lat']}"
        and query["destination"] == f"{north_place['geo']['lng']},{north_place['geo']['lat']}"
        for query in route_queries
    )
    assert not any(
        row["kind"] == "intercity" and row["from_name"] == "苏州南站"
        and row["to_name"] == "上海松江站"
        for row in coverage
    )


def test_return_station_in_origin_city_is_not_replaced_by_synthetic_city_leg(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["熊猫基地"])
    raw["request_summary"].update(origin="重庆", destination="成都")
    raw["transport"] = [
        {
            "mode": "高铁",
            "from_name": "重庆西站",
            "to_name": "成都东站",
            "day_index": 0,
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"},
        },
        {
            "mode": "高铁",
            "from_name": "成都东站",
            "to_name": "沙坪坝站",
            "day_index": 1,
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
        },
    ]

    rows = required_transport(Itinerary.model_validate(raw))
    city_legs = [row for row in rows if row.kind == "intercity"]

    assert {(row.from_name, row.to_name) for row in city_legs} == {
        ("重庆西站", "成都东站"), ("成都东站", "沙坪坝站")
    }


def test_nested_return_train_evidence_survives_final_coverage_check(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    raw["request_summary"].update(origin="上海", destination="苏州")
    raw["transport"] = [{
        "mode": "铁路", "from_name": "上海松江站", "to_name": "苏州南站",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"},
        "alternatives": [{
            "mode": "铁路", "from_name": "苏州南站", "to_name": "上海松江站",
            "route_name": "G8364", "time_window": "18:19-18:33", "duration_min": 14,
            "fare_cny": 24, "instruction": "G8364二等座24元。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
        }],
    }]
    itinerary = Itinerary.model_validate(raw)
    return_requirement = next(
        row for row in required_transport(itinerary)
        if row.kind == "intercity" and row.from_name == "苏州南站"
    )
    itinerary.transport_coverage = [return_requirement]

    _verify_route_coverage(itinerary, [], [])

    assert return_requirement.status == "verified"
    assert return_requirement.evidence_id == "return"


def test_final_coverage_does_not_match_substring_place_names(sample_itinerary):
    itinerary = Itinerary.model_validate(itinerary_with_names(sample_itinerary, ["西湖", "灵隐寺"]))
    itinerary.map_places = [
        MapPlace(id="west-lake", name="西湖", geo=Geo(lng=120.1, lat=30.2), source=Source(kind="tool")),
        MapPlace(id="lingyin", name="灵隐寺", geo=Geo(lng=120.1, lat=30.2), source=Source(kind="tool")),
        MapPlace(id="culture-center", name="西湖文化广场", geo=Geo(lng=120.1, lat=30.2), source=Source(kind="tool")),
    ]
    requirement = TransportCoverage(
        id="required-leg", day_index=0, date=itinerary.days[0].date,
        from_name="西湖", to_name="灵隐寺", status="pending",
    )
    itinerary.transport_coverage = [requirement]
    itinerary.transport = [TransportItem(
        mode="walking", from_name="西湖文化广场", to_name="灵隐寺",
        from_place_id="culture-center", to_place_id="lingyin", day_index=0,
        source=Source(kind="tool", tool="data__amap_route", evidence_id="wrong-route"),
    )]

    _verify_route_coverage(itinerary, [], [])

    assert requirement.status == "self_arranged"
    assert requirement.evidence_id is None
    assert any(leg.from_place_id == "culture-center" and leg.source.evidence_id == "wrong-route"
               for leg in itinerary.transport)


@pytest.mark.parametrize("required_name,leg_name", [
    ("杭州西湖风景名胜区", "西湖"), ("西湖", "杭州西湖风景名胜区"),
])
def test_final_coverage_accepts_matching_place_ids_when_names_differ(sample_itinerary, required_name, leg_name):
    itinerary = Itinerary.model_validate(itinerary_with_names(sample_itinerary, ["西湖", "灵隐寺"]))
    itinerary.map_places = [
        MapPlace(id="west-lake", name="杭州西湖风景名胜区", query_name="西湖", geo=Geo(lng=120.1, lat=30.2), source=Source(kind="tool")),
        MapPlace(id="lingyin", name="灵隐寺", geo=Geo(lng=120.1, lat=30.2), source=Source(kind="tool")),
    ]
    requirement = TransportCoverage(
        id="required-leg", day_index=0, date=itinerary.days[0].date,
        from_name=required_name, to_name="灵隐寺", status="pending",
    )
    itinerary.transport_coverage = [requirement]
    itinerary.transport = [TransportItem(
        mode="walking", from_name=leg_name, to_name="灵隐寺",
        from_place_id="west-lake", to_place_id="lingyin", day_index=0,
        source=Source(kind="tool", tool="data__amap_route", evidence_id="correct-route"),
    )]

    _verify_route_coverage(itinerary, [], [])

    assert requirement.status == "verified"
    assert requirement.evidence_id == "correct-route"


@pytest.mark.parametrize(
    ("parent_args_match", "step_matches_parent"),
    [(True, True), (True, False), (False, True)],
)
def test_amap_route_evidence_is_bound_to_parent_and_nested_step_endpoints(
    sample_itinerary, parent_args_match, step_matches_parent
):
    itinerary = Itinerary.model_validate(itinerary_with_names(sample_itinerary, ["外滩"]))
    itinerary.map_places = [
        MapPlace(id="bund", name="外滩", geo=Geo(lng=121.49, lat=31.24), source=Source(kind="tool", tool="data__amap_geocode")),
        MapPlace(id="hongqiao", name="上海虹桥", geo=Geo(lng=121.32, lat=31.20), source=Source(kind="tool", tool="data__amap_geocode")),
        MapPlace(id="yuyuan", name="豫园", geo=Geo(lng=121.50, lat=31.23), source=Source(kind="tool", tool="data__amap_geocode")),
    ]
    step_from = "外滩" if step_matches_parent else "豫园"
    source = Source(
        kind="tool", tool="data__amap_route", evidence_id="route-bund-hongqiao",
        note="查询返回 300 秒、1000 米",
    )
    itinerary.transport = [TransportItem(
        mode="walking", from_name="外滩", to_name="上海虹桥", day_index=0,
        duration_min=5, distance_km=1, summary="外滩步行至上海虹桥，约1公里，耗时5分钟。",
        source=source,
        route_steps=[TransportStep(
            mode="walking", from_name=step_from, to_name="上海虹桥",
            duration_min=5, instruction="沿步行路线前往上海虹桥。",
            source=source.model_copy(deep=True),
        )],
    )]
    requirement = TransportCoverage(
        id="bund-hongqiao", day_index=0, date=itinerary.days[0].date,
        from_name="外滩", to_name="上海虹桥", status="pending",
    )
    itinerary.transport_coverage = [requirement]
    route_data = {
        "mode": "walking",
        "routes": [{"duration_s": 300, "distance_m": 1000, "geometry": "121.49,31.24;121.32,31.20"}],
    }
    messages = [
        tool_call("route-bund-hongqiao", "data__amap_route", {
            "origin": "121.49,31.24" if parent_args_match else "121.50,31.23",
            "destination": "121.32,31.20",
            "mode": "walking", "city": "上海",
        }),
        {"role": "tool", "tool_call_id": "route-bund-hongqiao", "content": json.dumps({
            "ok": True, "tool": "data__amap_route", "data": route_data,
        }, ensure_ascii=False)},
    ]

    _bind_route_geometry(itinerary, {"data__amap_route": [json.dumps(route_data)]}, messages, False)
    issues = []
    _verify_route_coverage(itinerary, [], issues, messages)

    parent = itinerary.transport[0]
    step = parent.route_steps[0]
    if parent_args_match:
        assert parent.source.kind == "tool"
        assert parent.route_geometry == "121.49,31.24;121.32,31.20"
        assert requirement.status == "verified"
    else:
        assert parent.source.kind == "knowledge"
        assert parent.route_geometry is None
        assert parent.duration_min is None
        assert requirement.status == "pending"
        assert "route_fact_unverified: transport[0]" in issues
    if parent_args_match and step_matches_parent:
        assert step.source.kind == "tool"
        assert step.source.evidence_id == "route-bund-hongqiao"
        assert not any(issue.startswith("route_fact_unverified:") for issue in issues)
    else:
        assert step.source.kind == "knowledge"
        assert step.source.tool is None
        assert step.source.evidence_id is None
        assert step.duration_min is None
        assert step.instruction == "此步骤未能绑定到对应起终点的地图路线，待核验。"
        assert "route_fact_unverified: transport[0].route_steps[0]" in issues


@pytest.mark.parametrize(
    (
        "parent_args_match",
        "returned_step_matches",
        "returned_line_matches",
        "externalized",
    ),
    [
        (True, True, True, False),
        (True, True, True, True),
        (True, True, False, False),
        (True, False, True, False),
        (False, True, True, False),
    ],
)
def test_amap_route_result_supports_only_its_listed_intermediate_steps(
    sample_itinerary,
    parent_args_match,
    returned_step_matches,
    returned_line_matches,
    externalized,
    tmp_path,
    monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    itinerary = Itinerary.model_validate(itinerary_with_names(sample_itinerary, ["西湖", "灵隐寺"]))
    itinerary.map_places = [
        MapPlace(id="west-lake", name="西湖", geo=Geo(lng=120.12, lat=30.22), source=Source(kind="tool", tool="data__amap_geocode")),
        MapPlace(id="lingyin", name="灵隐寺", geo=Geo(lng=120.10, lat=30.24), source=Source(kind="tool", tool="data__amap_geocode")),
    ]
    route_source = Source(kind="tool", tool="data__amap_route", evidence_id="route-west-lake-lingyin")
    itinerary.transport = [TransportItem(
        mode="transit",
        from_name="西湖",
        to_name="灵隐寺",
        from_place_id="west-lake",
        to_place_id="lingyin",
        day_index=0,
        source=route_source,
        route_steps=[TransportStep(
            mode="transit",
            from_name="湖滨公交站",
            to_name="灵隐东站",
            route_name="7路",
            instruction="乘坐7路从湖滨公交站至灵隐东站。",
            source=route_source.model_copy(deep=True),
        )],
    )]
    requirement = TransportCoverage(
        id="west-lake-lingyin",
        day_index=0,
        date=itinerary.days[0].date,
        from_name="西湖",
        to_name="灵隐寺",
        status="pending",
    )
    itinerary.transport_coverage = [requirement]

    # Fixed, sanitized response shape matching the AMap transit route payload.
    returned_busline = {
        "name": "7路" if returned_line_matches else "8路",
        "departure_stop": "湖滨公交站" if returned_step_matches else "其他公交站",
        "arrival_stop": "灵隐东站",
    }
    route_data = {
        "mode": "transit",
        "routes": [{
            "duration_s": 1800,
            "distance_m": 8000,
            "segments": [{"buslines": [returned_busline]}],
        }],
    }
    if externalized:
        artifacts = tmp_path / "artifacts"
        artifacts.mkdir()
        raw_result = json.dumps(route_data, ensure_ascii=False)
        (artifacts / "data_amap_route_deadbeef.txt").write_text(
            raw_result, encoding="utf-8"
        )
        tool_data = {"preview": raw_result[:400], "summary": raw_result[:400]}
        tool_meta = {"ref": "artifact://artifacts/data_amap_route_deadbeef.txt"}
    else:
        tool_data = route_data
        tool_meta = {}
    messages = [
        tool_call("route-west-lake-lingyin", "data__amap_route", {
            "origin": "120.12,30.22" if parent_args_match else "120.11,30.22",
            "destination": "120.10,30.24",
            "mode": "transit",
            "city": "杭州",
        }),
        {"role": "tool", "tool_call_id": "route-west-lake-lingyin", "content": json.dumps({
            "ok": True,
            "tool": "data__amap_route",
            "data": tool_data,
            "meta": tool_meta,
        }, ensure_ascii=False)},
    ]

    issues = []
    _verify_route_coverage(itinerary, [], issues, messages)

    parent = itinerary.transport[0]
    step = parent.route_steps[0]
    if parent_args_match and returned_step_matches and returned_line_matches:
        assert parent.source.kind == "tool"
        assert requirement.status == "verified"
        assert step.source.kind == "tool"
        assert step.source.evidence_id == "route-west-lake-lingyin"
        assert not any(issue.startswith("route_fact_unverified:") for issue in issues)
    else:
        assert step.source.kind == "knowledge"
        assert step.source.evidence_id is None
        assert "route_fact_unverified: transport[0].route_steps[0]" in issues
        if not parent_args_match:
            assert parent.source.kind == "knowledge"
            assert requirement.status == "pending"


def test_amap_parent_result_binds_exact_non_numbered_shuttle_step(sample_itinerary):
    itinerary = Itinerary.model_validate(itinerary_with_names(sample_itinerary, ["西湖", "灵隐寺"]))
    itinerary.map_places = [
        MapPlace(id="west-lake", name="西湖", geo=Geo(lng=120.12, lat=30.22), source=Source(kind="tool", tool="data__amap_geocode")),
        MapPlace(id="lingyin", name="灵隐寺", geo=Geo(lng=120.10, lat=30.24), source=Source(kind="tool", tool="data__amap_geocode")),
    ]
    evidence_id = "route-shuttle"
    route_name = "高铁苏州南站凯旋广场专线(高铁苏州南站--凯旋广场公交首末站)"
    parent = TransportItem(
        mode="transit",
        from_name="西湖",
        to_name="灵隐寺",
        from_place_id="west-lake",
        to_place_id="lingyin",
        day_index=0,
        source=Source(kind="tool", tool="data__amap_route", evidence_id=evidence_id),
        route_steps=[TransportStep(
            mode="transit",
            from_name="高铁苏州南站",
            to_name="4号线松陵大道站",
            route_name=route_name,
            instruction=f"乘坐{route_name}。",
            source=Source(kind="tool", tool="data__amap_route", evidence_id=evidence_id),
        )],
    )
    itinerary.transport = [parent]
    itinerary.transport_coverage = [TransportCoverage(
        id="west-lake-lingyin",
        day_index=0,
        date=itinerary.days[0].date,
        from_name="西湖",
        to_name="灵隐寺",
        status="pending",
    )]
    route_data = {
        "mode": "transit",
        "routes": [{
            "segments": [{"buslines": [{
                "name": route_name,
                "departure_stop": "高铁苏州南站",
                "arrival_stop": "4号线松陵大道站",
            }]}],
        }],
    }
    messages = [
        tool_call(evidence_id, "data__amap_route", {
            "origin": "120.12,30.22",
            "destination": "120.10,30.24",
            "mode": "transit",
            "city": "苏州",
        }),
        {"role": "tool", "tool_call_id": evidence_id, "content": json.dumps({
            "ok": True,
            "tool": "data__amap_route",
            "data": route_data,
        }, ensure_ascii=False)},
    ]

    issues = []
    _verify_route_coverage(itinerary, [], issues, messages)

    assert parent.source.kind == "tool"
    assert parent.route_steps[0].source.kind == "tool"
    assert parent.route_steps[0].source.evidence_id == evidence_id
    assert itinerary.transport_coverage[0].status == "verified"
    assert not any(issue.startswith("route_fact_unverified:") for issue in issues)


def test_legacy_located_similar_names_still_require_a_route(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["西湖", "西湖文化广场"])
    raw["days"][0]["items"][0]["geo"] = {"lng": 120.1, "lat": 30.2}
    raw["days"][0]["items"][1]["geo"] = {"lng": 120.2, "lat": 30.3}

    required = _required_local_route_legs(Itinerary.model_validate(raw))

    assert required == [("西湖", "西湖文化广场", 1)]


def test_legacy_located_identical_names_do_not_add_self_route(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["西湖", "西湖"])
    raw["days"][0]["items"][0]["geo"] = {"lng": 120.1, "lat": 30.2}
    raw["days"][0]["items"][1]["geo"] = {"lng": 120.1, "lat": 30.2}

    required = _required_local_route_legs(Itinerary.model_validate(raw))

    assert required == []


@pytest.mark.parametrize("selected_return", [False, True])
def test_reverse_train_is_promoted_only_when_selected_in_route_steps(sample_itinerary, selected_return):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    travel_date = raw["days"][0]["date"]
    raw["request_summary"].update(
        origin="上海", destination="苏州", start_date=travel_date, end_date=travel_date
    )
    return_step = {
        "mode": "智能动车组/复兴号", "from_name": "苏州南站", "to_name": "上海松江站",
        "route_name": "G8364", "time_window": "18:19-18:33", "duration_min": 14,
        "fare_cny": 24, "instruction": "G8364次二等座24元。",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
    }
    raw["transport"] = [{
        "mode": "铁路", "from_name": "上海松江站", "to_name": "苏州南站",
        "departure_window": "07:54-18:19",
        "summary": "C3035次（07:54-08:09）；返程G8364次（18:19-18:33）。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
        "route_steps": [{
            "mode": "智能动车组/复兴号", "from_name": "上海松江站", "to_name": "苏州南站",
            "route_name": "C3035", "time_window": "07:54-08:09", "duration_min": 15,
            "fare_cny": 21, "instruction": "乘坐C3035次列车，二等座21元。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"},
        }, *([return_step] if selected_return else [])],
        "alternatives": [] if selected_return else [return_step],
    }]
    outbound_candidate = {
        "start_date": travel_date, "arrive_date": travel_date,
        "start_train_code": "C3035", "start_time": "07:54", "arrive_time": "08:09",
        "lishi": "00:15", "from_station": "上海松江", "to_station": "苏州南",
        "prices": [{"seat_name": "二等座", "price": 21, "num": "11"}],
    }
    return_candidate = {
        "start_date": travel_date, "arrive_date": travel_date,
        "start_train_code": "G8364", "start_time": "18:19", "arrive_time": "18:33",
        "lishi": "00:14", "from_station": "苏州南", "to_station": "上海松江",
        "prices": [{"seat_name": "二等座", "price": 24, "num": "有"}],
    }
    messages = [{"role": "user", "content": "查询当天上海到苏州及苏州到上海的二等座车次。"}]
    for call_id, from_station, to_station, candidate in (
        ("outbound", "上海松江", "苏州南", outbound_candidate),
        ("return", "苏州南", "上海松江", return_candidate),
    ):
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {
                "date": travel_date, "fromStation": from_station, "toStation": to_station,
            }),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": [candidate],
            }, ensure_ascii=False)},
        ])
    itinerary = Itinerary.model_validate(raw)

    split_reverse_rail_steps(itinerary, messages=messages)

    if selected_return:
        assert len(itinerary.transport) == 2
        outbound, returning = itinerary.transport
        assert outbound.alternatives == []
        assert outbound.departure_window == "07:54-08:09"
        assert outbound.source.evidence_id == "outbound"
        assert (returning.from_name, returning.to_name) == ("苏州南站", "上海松江站")
        assert returning.day_index == len(itinerary.days) - 1
        assert returning.departure_window == "18:19-18:33"
        assert returning.route_steps[0].source.evidence_id == "return"
    else:
        assert len(itinerary.transport) == 1
        assert itinerary.transport[0].departure_window == "07:54-18:19"
        assert itinerary.transport[0].source.evidence_id is None
        assert itinerary.transport[0].alternatives[0].source.evidence_id == "return"


def test_reverse_train_alternative_without_messages_stays_unresolved(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    travel_date = raw["days"][0]["date"]
    raw["request_summary"].update(
        origin="上海", destination="苏州", start_date=travel_date, end_date=travel_date
    )
    raw["transport"] = [{
        "mode": "铁路", "from_name": "上海松江站", "to_name": "苏州南站",
        "departure_window": "07:54-18:19",
        "summary": "C3035次二等座；返程G8364次二等座。",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "invented"},
        "route_steps": [{
            "mode": "train", "from_name": "上海松江站", "to_name": "苏州南站",
            "route_name": "C3035", "time_window": "07:54-08:09", "duration_min": 15,
            "fare_cny": 21, "instruction": "乘坐C3035次列车，二等座21元。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "invented"},
        }],
        "alternatives": [{
            "mode": "铁路", "from_name": "苏州南站", "to_name": "上海松江站",
            "route_name": "G8364", "time_window": "18:19-18:33", "duration_min": 14,
            "fare_cny": 24, "instruction": "G8364次二等座24元。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "invented"},
        }],
    }]
    itinerary = Itinerary.model_validate(raw)
    before = [leg.model_dump(mode="json") for leg in itinerary.transport]

    split_reverse_rail_steps(itinerary)

    assert [leg.model_dump(mode="json") for leg in itinerary.transport] == before


def test_rail_selection_precedes_transport_coverage_station_choice(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["拙政园", "平江路"])
    raw["request_summary"].update(
        origin="上海", destination="苏州", start_date="2026-10-28", end_date="2026-10-28"
    )
    raw["transport"] = [{
        "mode": "铁路", "from_name": "上海松江站", "to_name": "苏州南站",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
        "alternatives": [{
            "mode": "铁路", "from_name": "苏州南站", "to_name": "上海松江站",
            "instruction": "G8364次二等座24元。", "time_window": "18:19-18:33",
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        }, {
            "mode": "铁路", "from_name": "苏州园区", "to_name": "上海西",
            "instruction": "G7247次二等座32元。", "time_window": "19:31-19:51",
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        }],
    }]
    outbound = {
        "start_date": "2026-10-28", "start_train_code": "G3091",
        "start_time": "06:38", "arrive_time": "06:53", "lishi": "00:15",
        "from_station": "上海松江", "to_station": "苏州南",
        "prices": [{"seat_name": "二等座", "price": 15, "num": "有"}],
    }
    returning = {
        "start_date": "2026-10-28", "start_train_code": "G8364",
        "start_time": "18:19", "arrive_time": "18:33", "lishi": "00:14",
        "from_station": "苏州南", "to_station": "上海松江",
        "prices": [{"seat_name": "二等座", "price": 24, "num": "有"}],
    }
    other_return = {
        **returning, "start_train_code": "G7247", "from_station": "苏州园区",
        "to_station": "上海西", "start_time": "19:31", "arrive_time": "19:51",
        "lishi": "00:20", "prices": [{"seat_name": "二等座", "price": 32, "num": "有"}],
    }
    messages = [{"role": "user", "content": "选择二等座，查上海到苏州往返铁路。"}]
    for call_id, origin, destination, candidates in (
        ("outbound", "上海", "苏州", [outbound]),
        ("return", "苏州", "上海", [returning, other_return]),
    ):
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {
                "fromStation": origin, "toStation": destination,
                "date": "2026-10-28", "earliestStartTime": 6 if origin == "上海" else 18,
            }),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": candidates,
            }, ensure_ascii=False)},
        ])
    itinerary = Itinerary.model_validate(raw)

    _prepare_rail_facts(itinerary, messages)
    coverage = [row for row in required_transport(itinerary) if row.kind == "intercity"]

    assert {(row.from_name, row.to_name) for row in coverage} == {
        ("上海松江站", "苏州南站"), ("苏州南站", "上海松江站")
    }


def _suzhou_trainset_roundtrip_case(sample_itinerary, include_exact_return=True):
    raw = itinerary_with_names(sample_itinerary, ["拙政园", "平江路"])
    raw["request_summary"].update(
        origin="上海", destination="苏州", start_date="2026-10-28", end_date="2026-10-28",
    )
    raw["days"][0]["date"] = "2026-10-28"
    raw["transport"] = [{
        "mode": "铁路", "from_name": "上海松江", "to_name": "苏州南",
        "duration_min": 15, "departure_window": "06:38-09:47出发，18:10-19:31返程",
        "summary": "往返二等座约21-24元，具体车次与席别未锁定。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
        "route_steps": [{
            "mode": "智能动车组/复兴号", "from_name": "上海松江", "to_name": "苏州南",
            "route_name": "G3091", "time_window": "06:38-06:53", "duration_min": 15,
            "fare_cny": 15, "instruction": "乘坐G3091次列车，二等座，票价15元。",
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        }],
        "alternatives": [{
            "mode": "智能动车组/复兴号", "from_name": "上海松江", "to_name": "苏州南",
            "time_window": "07:54-08:09", "duration_min": 15, "fare_cny": 21,
            "instruction": "C3035二等座 ¥21；或C3003二等座 ¥21。",
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        }],
    }]
    outbound = [
        {"start_date": "2026-10-28", "start_train_code": "G3091", "start_time": "06:38",
         "arrive_time": "06:53", "lishi": "00:15", "from_station": "上海松江",
         "to_station": "苏州南", "prices": [{"seat_name": "二等座", "price": 15, "num": "有"}]},
        {"start_date": "2026-10-28", "start_train_code": "C3035", "start_time": "07:54",
         "arrive_time": "08:09", "lishi": "00:15", "from_station": "上海松江",
         "to_station": "苏州南", "prices": [{"seat_name": "二等座", "price": 21, "num": "11"}]},
        {"start_date": "2026-10-28", "start_train_code": "C3003", "start_time": "09:47",
         "arrive_time": "10:02", "lishi": "00:15", "from_station": "上海松江",
         "to_station": "苏州南", "prices": [{"seat_name": "二等座", "price": 21, "num": "有"}]},
    ]
    returning = [
        {"start_date": "2026-10-28", "start_train_code": "G8364", "start_time": "18:19",
         "arrive_time": "18:33", "lishi": "00:14", "from_station": "苏州南",
         "to_station": "上海松江", "prices": [{"seat_name": "二等座", "price": 24, "num": "有"}]},
        {"start_date": "2026-10-28", "start_train_code": "G7247", "start_time": "19:31",
         "arrive_time": "19:51", "lishi": "00:20", "from_station": "苏州园区",
         "to_station": "上海西", "prices": [{"seat_name": "二等座", "price": 32, "num": "有"}]},
        {"start_date": "2026-10-28", "start_train_code": "G19", "start_time": "18:10",
         "arrive_time": "18:32", "lishi": "00:22", "from_station": "苏州北",
         "to_station": "上海虹桥", "prices": [{"seat_name": "二等座", "price": 44, "num": "有"}]},
    ]
    if not include_exact_return:
        returning = returning[1:]
    messages = [{"role": "user", "content": "2026年10月28日上海到苏州当天往返，选择二等座。"}]
    for call_id, origin, destination, candidates, earliest in (
        ("outbound", "上海", "苏州", outbound, 6),
        ("return", "苏州", "上海", returning, 18),
    ):
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {
                "date": "2026-10-28", "fromStation": origin, "toStation": destination,
                "earliestStartTime": earliest,
            }),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": candidates,
            }, ensure_ascii=False)},
        ])
    return Itinerary.model_validate(raw), messages


def _v47_suzhou_g7247_itinerary(sample_itinerary, *, sourced=True):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    raw["request_summary"].update(
        origin="上海", destination="苏州", start_date="2026-10-28", end_date="2026-10-28",
    )
    raw["days"][0]["date"] = "2026-10-28"
    outbound_source = {
        "kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound-v47",
    }
    return_source = (
        {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "research_8a3eea66f373"}
        if sourced else {"kind": "knowledge"}
    )
    return_step = {
        "mode": "智能动车组", "from_name": "苏州园区站", "to_name": "上海西站",
        "route_name": "G7247", "time_window": "19:31-19:51", "duration_min": 20,
        "fare_cny": 32,
        "instruction": "备选G7247次，二等座32元/人，耗时20分钟（返程时段待确认）。",
        "source": deepcopy(return_source),
    }
    raw["transport"] = [
        {
            "mode": "铁路", "from_name": "上海松江站", "to_name": "苏州南站",
            "source": outbound_source,
        },
        {
            "mode": "智能动车组", "from_name": "苏州园区站", "to_name": "上海西站",
            "day_index": 0, "duration_min": 20, "fare_cny": 32,
            "departure_window": "19:31-19:51", "route_name": "G7247",
            "summary": return_step["instruction"], "source": deepcopy(return_source),
            "route_steps": [deepcopy(return_step)],
            "alternatives": [deepcopy(return_step)],
        },
    ]
    return Itinerary.model_validate(raw)


def test_v47_suzhou_g7247_return_is_covered_with_its_actual_evidence(sample_itinerary):
    itinerary = _v47_suzhou_g7247_itinerary(sample_itinerary)
    itinerary.transport_coverage = required_transport(itinerary)

    _verify_route_coverage(itinerary, [], [])

    intercity = [row for row in itinerary.transport_coverage if row.kind == "intercity"]
    returning = next(row for row in intercity if row.from_name == "苏州园区站")
    assert {(row.from_name, row.to_name) for row in intercity} == {
        ("上海松江站", "苏州南站"), ("苏州园区站", "上海西站"),
    }
    assert not any((row.from_name, row.to_name) == ("苏州", "上海") for row in intercity)
    assert returning.status == "verified"
    assert returning.mode == "智能动车组"
    assert returning.evidence_id == "research_8a3eea66f373"
    assert itinerary.transport[1].route_steps[0].route_name == "G7247"


def test_v47_suzhou_return_without_tool_evidence_stays_pending(sample_itinerary):
    itinerary = _v47_suzhou_g7247_itinerary(sample_itinerary, sourced=False)
    itinerary.transport_coverage = required_transport(itinerary)

    _verify_route_coverage(itinerary, [], [])

    returning = next(
        row for row in itinerary.transport_coverage
        if row.kind == "intercity" and row.from_name == "苏州园区站"
    )
    assert returning.status == "pending"
    assert returning.evidence_id is None


@pytest.mark.parametrize("nested_field", ["route_steps", "alternatives"])
def test_smart_train_nested_return_is_in_transport_coverage(sample_itinerary, nested_field):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    raw["request_summary"].update(origin="上海", destination="苏州")
    selected_return = {
        "mode": "智能动车组", "from_name": "苏州南站", "to_name": "上海松江站",
        "instruction": "G8364次二等座24元。",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
    }
    parent = {
        "mode": "rail", "from_name": "上海松江站", "to_name": "苏州南站",
        "source": {"kind": "knowledge"}, "route_steps": [], "alternatives": [],
    }
    parent[nested_field] = [selected_return]
    raw["transport"] = [parent]

    itinerary = Itinerary.model_validate(raw)
    itinerary.transport_coverage = required_transport(itinerary)
    _verify_route_coverage(itinerary, [], [])
    rows = itinerary.transport_coverage
    returning = next(
        row for row in rows
        if row.kind == "intercity" and row.from_name == "苏州南站"
    )

    assert returning.to_name == "上海松江站"
    assert returning.evidence_id == "return"


def test_flight_coverage_is_preserved(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    raw["request_summary"].update(origin="上海", destination="苏州")
    raw["transport"] = [
        {
            "mode": "flight", "from_name": "上海虹桥机场", "to_name": "无锡硕放机场",
            "source": {"kind": "knowledge"},
        },
        {
            "mode": "flight", "from_name": "无锡硕放机场", "to_name": "上海虹桥机场",
            "source": {"kind": "knowledge"},
        },
    ]

    rows = required_transport(Itinerary.model_validate(raw))

    assert {
        (row.from_name, row.to_name)
        for row in rows if row.kind == "intercity"
    } == {
        ("上海虹桥机场", "无锡硕放机场"), ("无锡硕放机场", "上海虹桥机场"),
    }


@pytest.mark.parametrize("include_exact_return", [False, True])
def test_trainset_label_binds_outbound_and_only_exact_reverse_return(
    sample_itinerary, include_exact_return,
):
    itinerary, messages = _suzhou_trainset_roundtrip_case(
        sample_itinerary, include_exact_return=include_exact_return,
    )

    _prepare_rail_facts(itinerary, messages)
    _prepare_rail_facts(itinerary, messages)

    outbound, returning = itinerary.transport
    assert (outbound.from_name, outbound.to_name) == ("上海松江站", "苏州南站")
    assert outbound.summary.startswith("G3091次，06:38-06:53")
    assert outbound.source.evidence_id == "outbound"
    assert outbound.alternatives == []
    if include_exact_return:
        assert (returning.from_name, returning.to_name) == ("苏州南站", "上海松江站")
        assert returning.summary.startswith("G8364次，18:19-18:33")
        assert returning.fare_cny == 24
        assert returning.source.evidence_id == "return"
    else:
        assert returning.source.kind == "knowledge"
        assert returning.source.evidence_id is None
        assert returning.departure_window is None


def test_roundtrip_return_keeps_user_locked_station_selection(sample_itinerary):
    itinerary, messages = _suzhou_trainset_roundtrip_case(sample_itinerary)
    messages[0]["content"] = (
        "2026年10月28日上海到苏州当天往返，二等座，返程选择苏州园区站到上海西站。"
    )

    _prepare_rail_facts(itinerary, messages)

    returning = itinerary.transport[1]
    assert returning.source.kind == "knowledge"
    assert returning.source.evidence_id is None
    assert returning.departure_window is None


def test_generic_pending_return_for_verified_outbound_station_pair_is_bound(sample_itinerary):
    itinerary, messages = _suzhou_trainset_roundtrip_case(sample_itinerary)
    itinerary.transport.append(TransportItem(
        mode="铁路",
        from_name="苏州南站",
        to_name="上海松江站",
        day_index=0,
        summary="返程车次、时刻和票价待核验。",
        source=Source(kind="knowledge"),
    ))

    _prepare_rail_facts(itinerary, messages)

    assert len(itinerary.transport) == 2
    returning = itinerary.transport[1]
    assert returning.summary.startswith("G8364次，18:19-18:33")
    assert returning.source.evidence_id == "return"


def test_duplicate_exact_return_candidates_remain_unverified(sample_itinerary):
    itinerary, messages = _suzhou_trainset_roundtrip_case(sample_itinerary)
    return_result = next(
        message for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id") == "return"
    )
    envelope = json.loads(return_result["content"])
    envelope["data"].append(deepcopy(envelope["data"][0]))
    return_result["content"] = json.dumps(envelope, ensure_ascii=False)

    _prepare_rail_facts(itinerary, messages)

    returning = itinerary.transport[1]
    assert returning.source.kind == "knowledge"
    assert returning.source.evidence_id is None
    assert returning.departure_window is None


def test_verified_roundtrip_updates_only_matching_rail_day_items(sample_itinerary):
    itinerary, messages = _suzhou_trainset_roundtrip_case(sample_itinerary)
    itinerary.days[0].items.extend(DayItem.model_validate(item) for item in [
        {
            "title": "上海松江→苏州南（G3091）",
            "kind": "transport",
            "time_slot": "06:38-07:13",
            "duration_min": 35,
            "fixed_time": True,
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        },
        {
            "title": "返程苏州南→上海松江（G3091）",
            "kind": "transport",
            "time_slot": "12:30-14:00",
            "duration_min": 90,
            "tips": "车次待确认。",
            "source": {"kind": "inference"},
        },
        {
            "title": "返程苏州园区→上海西（G7247）",
            "kind": "transport",
            "time_slot": "19:31-19:51",
            "duration_min": 20,
            "source": {"kind": "inference"},
        },
        {
            "title": "返程苏州南→上海松江（G3091）",
            "kind": "transport",
            "time_slot": "16:00-17:00",
            "duration_min": 60,
            "fixed_time": True,
            "source": {"kind": "inference"},
        },
    ])

    _prepare_rail_facts(itinerary, messages)

    outbound_item, return_item, different_route, locked_time = itinerary.days[0].items[-4:]
    assert outbound_item.title == "上海松江站→苏州南站（G3091）"
    assert outbound_item.time_slot == "06:38-06:53"
    assert outbound_item.duration_min == 15
    assert outbound_item.source.evidence_id == "outbound"
    assert return_item.title == "返程苏州南→上海松江（G3091）"
    assert return_item.time_slot == "12:30-14:00"
    assert return_item.source.kind == "inference"
    assert return_item.source.evidence_id is None
    assert different_route.title == "返程苏州园区→上海西（G7247）"
    assert different_route.time_slot == "19:31-19:51"
    assert locked_time.title == "返程苏州南→上海松江（G3091）"
    assert locked_time.time_slot == "16:00-17:00"


def test_arrival_placeholder_binds_only_unique_selected_same_day_train(sample_itinerary):
    itinerary, messages = _suzhou_trainset_roundtrip_case(sample_itinerary)
    itinerary.days[0].items.extend(DayItem.model_validate(item) for item in [
        {
            "title": "抵达苏州南站", "kind": "transport", "time_slot": "08:00-09:00",
            "duration_min": 60, "source": {"kind": "inference"},
        },
        {
            "title": "到达苏州南站", "kind": "transport", "time_slot": "08:00-09:00",
            "duration_min": 60, "fixed_time": True, "source": {"kind": "inference"},
        },
        {
            "title": "抵达上海虹桥站", "kind": "transport", "time_slot": "18:00-19:00",
            "duration_min": 60, "source": {"kind": "inference"},
        },
    ])

    _prepare_rail_facts(itinerary, messages)

    arrival, locked, unselected = itinerary.days[0].items[-3:]
    assert arrival.title == "上海松江站→苏州南站（G3091）"
    assert arrival.time_slot == "06:38-06:53"
    assert arrival.duration_min == 15
    assert arrival.source.evidence_id == "outbound"
    assert locked.title == "到达苏州南站"
    assert locked.time_slot == "08:00-09:00"
    assert unselected.title == "抵达上海虹桥站"
    assert unselected.source.kind == "inference"


def test_synchronized_rail_item_parses_train_code_suffix_as_annotation(sample_itinerary):
    itinerary, messages = _suzhou_trainset_roundtrip_case(sample_itinerary)
    _prepare_rail_facts(itinerary, messages)
    leg = itinerary.transport[0]
    item = DayItem.model_validate({
        "title": f"{leg.from_name}→{leg.to_name}（G3091）",
        "kind": "transport",
        "time_slot": "06:38-06:53",
        "duration_min": 15,
        "tips": "乘坐G3091次列车，二等座 ¥15/人。",
        "source": {
            "kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound",
        },
    })

    assert _day_item_rail_evidence_id(
        item, itinerary.days[0].date, itinerary, messages
    ) == "outbound"


def test_synchronized_train_day_item_uses_verified_times_only_for_matching_train(
    sample_itinerary,
):
    itinerary, messages = _suzhou_trainset_roundtrip_case(sample_itinerary)
    matching = DayItem.model_validate({
        "title": "上海松江站→苏州南站 G3091次二等座",
        "kind": "transport",
        "time_slot": "07:00-09:00",
        "duration_min": 120,
        "tips": "乘坐G3091次列车，二等座 ¥15/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    })
    wrong_train = DayItem.model_validate({
        "title": "上海松江站→苏州南站 G9999次二等座",
        "kind": "transport",
        "time_slot": "07:00-09:00",
        "duration_min": 120,
        "tips": "乘坐G9999次列车，二等座 ¥15/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    })
    wrong_seat = DayItem.model_validate({
        "title": "上海松江站→苏州南站 G3091次一等座",
        "kind": "transport",
        "time_slot": "07:00-09:00",
        "duration_min": 120,
        "tips": "乘坐G3091次列车，一等座 ¥49/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    })
    locked_time = DayItem.model_validate({
        "title": "上海松江站→苏州南站 G3091次二等座",
        "kind": "transport",
        "time_slot": "07:00-09:00",
        "duration_min": 120,
        "fixed_time": True,
        "tips": "乘坐G3091次列车，二等座 ¥15/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    })
    itinerary.days[0].items.extend([matching, wrong_train, wrong_seat, locked_time])

    _prepare_rail_facts(itinerary, messages)

    assert matching.title == "上海松江站→苏州南站（G3091）"
    assert matching.time_slot == "06:38-06:53"
    assert matching.duration_min == 15
    assert matching.source.evidence_id == "outbound"
    assert wrong_train.title == "上海松江站→苏州南站 G9999次二等座"
    assert wrong_train.time_slot == "07:00-09:00"
    assert wrong_train.source.evidence_id is None
    assert wrong_seat.title == "上海松江站→苏州南站 G3091次一等座"
    assert wrong_seat.time_slot == "07:00-09:00"
    assert wrong_seat.source.evidence_id is None
    assert locked_time.title == "上海松江站→苏州南站 G3091次二等座"
    assert locked_time.time_slot == "07:00-09:00"
    assert locked_time.source.evidence_id is None


def test_arrival_placeholder_stays_unbound_when_selected_rail_route_is_duplicated(
    sample_itinerary,
):
    itinerary, messages = _suzhou_trainset_roundtrip_case(sample_itinerary)
    _prepare_rail_facts(itinerary, messages)
    itinerary.transport.append(itinerary.transport[0].model_copy(deep=True))
    placeholder = DayItem.model_validate({
        "title": "抵达苏州南站", "kind": "transport", "time_slot": "08:00-09:00",
        "duration_min": 60, "source": {"kind": "inference"},
    })
    generic = DayItem.model_validate({
        "title": "铁路交通待核验", "kind": "transport", "time_slot": "",
        "source": {"kind": "knowledge"},
    })
    itinerary.days[0].items.append(placeholder)
    itinerary.days[0].items.append(generic)

    _sync_verified_rail_day_items(itinerary, messages)

    assert placeholder.title == "抵达苏州南站"
    assert placeholder.time_slot == "08:00-09:00"
    assert placeholder.source.kind == "inference"
    assert generic.title == "铁路交通待核验"
    assert generic.source.kind == "knowledge"


def test_generic_rail_day_placeholder_binds_only_unique_verified_same_date_leg(
    sample_itinerary,
):
    itinerary, messages = _roundtrip_rail_budget_fixture(sample_itinerary)
    placeholders = []
    for day in itinerary.days:
        item = DayItem.model_validate({
            "title": "铁路交通待核验", "kind": "transport", "time_slot": "",
            "source": {"kind": "knowledge"},
        })
        day.items.append(item)
        placeholders.append(item)

    _prepare_rail_facts(itinerary, messages)

    assert placeholders[0].title == "上海虹桥站→杭州东站（G2189）"
    assert placeholders[0].time_slot == "07:48-08:27"
    assert placeholders[0].duration_min == 39
    assert placeholders[0].source.evidence_id == "outbound"
    assert placeholders[1].title == "杭州东站→上海虹桥站（G7550）"
    assert placeholders[1].time_slot == "18:52-19:24"
    assert placeholders[1].duration_min == 32
    assert placeholders[1].source.evidence_id == "return"


def test_generic_rail_day_placeholder_stays_pending_with_two_verified_same_day_legs(
    sample_itinerary,
):
    itinerary, messages = _suzhou_trainset_roundtrip_case(sample_itinerary)
    _prepare_rail_facts(itinerary, messages)
    placeholder = DayItem.model_validate({
        "title": "铁路交通待核验", "kind": "transport", "time_slot": "",
        "source": {"kind": "knowledge"},
    })
    itinerary.days[0].items.append(placeholder)

    _sync_verified_rail_day_items(itinerary, messages)

    assert placeholder.title == "铁路交通待核验"
    assert placeholder.source.kind == "knowledge"


@pytest.mark.parametrize(("texts", "expected"), [
    (["两日往返", "继续加一个景点"], True),
    (["计划往返", "改成单程，不安排返程"], False),
    (["不需要往返"], False),
    (["先说单程，从上海到杭州", "后来返沪时间改晚一点"], True),
    (["从上海到杭州返沪"], True),
    (["往返行程", "比较往返票和单程票价"], True),
    (["往返行程", "改单程"], False),
    (["往返行程", "比较往返票和单程票价，改单程"], False),
    (["往返行程", "比较往返票和单程票价后改单程"], False),
    (["单程", "比较往返票和单程票价"], False),
    (["比较往返票和单程票价后安排往返"], True),
    (["从成都到杭州", "之后返蓉"], True),
    (["从杭州回成都"], True),
    (["原计划往返", "不回上海"], False),
    (["原计划往返", "改成只去杭州"], False),
    (["今天返校参加活动"], False),
])
def test_latest_user_message_controls_roundtrip_intent(texts, expected):
    messages = [{"role": "user", "content": text} for text in texts]

    assert _roundtrip_requested(messages) is expected


def test_single_trip_correction_does_not_synthesize_a_return_train(sample_itinerary):
    itinerary, messages = _roundtrip_rail_budget_fixture(sample_itinerary)
    itinerary.transport.pop()
    messages.append({
        "role": "user",
        "content": "改成单程，只去杭州，不安排返程。",
    })

    _prepare_rail_facts(itinerary, messages)

    assert len(itinerary.transport) == 1


def test_city_level_roundtrip_uses_returned_stations_and_is_idempotent(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["西湖"])
    raw["request_summary"].update(
        origin="上海", destination="杭州", start_date="2026-10-26", end_date="2026-10-26"
    )
    raw["transport"] = [{
        "mode": "高铁", "from_name": "上海虹桥站", "to_name": "杭州东站",
        "summary": "优先G1333次二等座候选，车次待确认",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    outbound = {
        "start_date": "2026-10-26", "start_train_code": "G1333",
        "start_time": "11:57", "arrive_time": "12:31", "lishi": "00:34",
        "from_station": "金山北", "to_station": "杭州东",
        "prices": [{"seat_name": "二等座", "price": 61, "num": "有"}],
    }
    earlier = {
        **outbound,
        "start_train_code": "G2189",
        "start_time": "07:48",
        "arrive_time": "08:27",
        "lishi": "00:39",
        "prices": [{"seat_name": "二等座", "price": 52, "num": "有"}],
    }
    returning = {
        "start_date": "2026-10-26", "start_train_code": "G7550",
        "start_time": "18:52", "arrive_time": "19:24", "lishi": "00:32",
        "from_station": "杭州东", "to_station": "上海虹桥",
        "prices": [{"seat_name": "二等座", "price": 61, "num": "有"}],
    }
    messages = [{
        "role": "user", "content": "2026年10月26日上海到杭州当天往返，席别按常规方案安排。",
    }]
    for call_id, origin, destination, candidate in (
        ("out", "上海", "杭州", outbound),
        ("return", "杭州", "上海", returning),
    ):
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {
                "fromStation": origin, "toStation": destination, "date": "2026-10-26",
            }),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets",
                "data": [earlier, candidate] if call_id == "out" else [candidate],
            }, ensure_ascii=False)},
        ])
    itinerary = Itinerary.model_validate(raw)

    _prepare_rail_facts(itinerary, messages)
    _prepare_rail_facts(itinerary, messages)

    outbound_leg, return_leg = itinerary.transport
    assert (outbound_leg.from_name, outbound_leg.to_name) == ("金山北站", "杭州东站")
    assert outbound_leg.summary.startswith("G1333次")
    assert outbound_leg.fare_cny == 61
    assert outbound_leg.source.evidence_id == "out"
    assert (return_leg.from_name, return_leg.to_name) == ("杭州东站", "上海虹桥站")
    assert return_leg.summary.startswith("G7550次")
    assert return_leg.fare_cny == 61
    assert return_leg.source.evidence_id == "return"
    assert len([leg for leg in required_transport(itinerary) if leg.kind == "intercity"]) == 2


@pytest.mark.asyncio
async def test_unique_roundtrip_rail_results_repair_wrong_train_and_fare_claims(
    sample_itinerary,
):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    raw["request_summary"].update(
        origin="上海", destination="苏州", start_date="2026-10-28",
        end_date="2026-10-28",
    )
    raw["days"] = [{
        "date": "2026-10-28",
        "items": [{
            "title": "拙政园", "kind": "attraction",
            "source": {"kind": "knowledge"},
        }],
    }]
    raw["transport"] = [{
        "mode": "高铁", "from_name": "上海", "to_name": "苏州",
        "day_index": 0, "summary": "G9999次，二等座 ¥999。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }, {
        "mode": "高铁", "from_name": "苏州", "to_name": "上海",
        "day_index": 0, "summary": "G9998次，二等座 ¥998。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    candidates = {
        "outbound": {
            "start_date": "2026-10-28", "start_train_code": "G100",
            "start_time": "08:00", "arrive_time": "08:30", "lishi": "00:30",
            "from_station": "上海松江", "to_station": "苏州南",
            "prices": [{"seat_name": "二等座", "price": 30, "num": "有"}],
        },
        "return": {
            "start_date": "2026-10-28", "start_train_code": "G101",
            "start_time": "18:00", "arrive_time": "18:30", "lishi": "00:30",
            "from_station": "苏州南", "to_station": "上海松江",
            "prices": [{"seat_name": "二等座", "price": 31, "num": "有"}],
        },
    }
    messages = [{
        "role": "user",
        "content": "2026年10月28日上海苏州当天往返，乘坐二等座。",
    }]
    for call_id, origin, destination, candidate in (
        ("rail-out", "上海", "苏州", candidates["outbound"]),
        ("rail-return", "苏州", "上海", candidates["return"]),
    ):
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {
                "fromStation": origin, "toStation": destination,
                "date": "2026-10-28",
            }),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": [candidate],
            }, ensure_ascii=False)},
        ])

    async def execute(calls):
        return [{
            "role": "tool", "tool_call_id": call["id"],
            "content": json.dumps({
                "ok": False,
                "tool": call["function"]["name"],
                "error": {"code": "OFFLINE_NO_MATCH"},
            }),
        } for call in calls]

    result = await complete_map_evidence(raw, messages, execute)

    selected_rail = [
        leg for leg in result["transport_coverage"]
        if leg["kind"] == "intercity"
    ]
    assert len(selected_rail) == 2
    assert all(leg["status"] == "verified" for leg in selected_rail)
    assert {leg["evidence_id"] for leg in selected_rail} == {
        "rail-out", "rail-return",
    }
    assert [(leg["from_name"], leg["to_name"], leg["fare_cny"])
            for leg in result["transport"]] == [
        ("上海松江站", "苏州南站", 30),
        ("苏州南站", "上海松江站", 31),
    ]


@pytest.mark.parametrize(
    ("return_result", "expected_return_source", "expected_return_status"),
    [
        ("unique", "rail-return", "verified"),
        ("wrong_direction", None, "pending"),
        ("ambiguous_stations", None, "pending"),
    ],
)
def test_roundtrip_finalization_rebinds_wrong_source_only_to_unique_return(
    sample_itinerary,
    return_result,
    expected_return_source,
    expected_return_status,
):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    raw["request_summary"].update(
        origin="上海", destination="苏州", start_date="2026-10-28",
        end_date="2026-10-28",
    )
    raw["days"][0]["date"] = "2026-10-28"
    raw["transport"] = [
        {
            "mode": "高铁", "from_name": "上海", "to_name": "苏州",
            "day_index": 0, "summary": "G3091次，二等座 ¥15。",
            "source": {
                "kind": "tool", "tool": "rail__get-tickets",
                "evidence_id": "rail-out",
            },
        },
        {
            "mode": "高铁", "from_name": "苏州", "to_name": "上海",
            "day_index": 0, "summary": "G8364次，二等座 ¥24。",
            # Deliberately point at the outbound query; binding must follow the
            # stated direction and require a unique matching return candidate.
            "source": {
                "kind": "tool", "tool": "rail__get-tickets",
                "evidence_id": "rail-out",
            },
        },
    ]
    outbound = {
        "start_date": "2026-10-28", "start_train_code": "G3091",
        "start_time": "06:38", "arrive_time": "06:53", "lishi": "00:15",
        "from_station": "上海松江", "to_station": "苏州南",
        "prices": [{"seat_name": "二等座", "price": 15, "num": "有"}],
    }
    returning = {
        "start_date": "2026-10-28", "start_train_code": "G8364",
        "start_time": "18:19", "arrive_time": "18:33", "lishi": "00:14",
        "from_station": "苏州南", "to_station": "上海松江",
        "prices": [{"seat_name": "二等座", "price": 24, "num": "有"}],
    }
    if return_result == "wrong_direction":
        return_candidates = [{
            **returning, "from_station": "上海松江", "to_station": "苏州南",
        }]
    elif return_result == "ambiguous_stations":
        return_candidates = [
            returning,
            {**returning, "from_station": "苏州北", "to_station": "上海虹桥"},
        ]
    else:
        return_candidates = [returning]
    messages = [{
        "role": "user",
        "content": "2026年10月28日上海苏州当天往返，去返程均乘坐二等座。",
    }]
    for call_id, origin, destination, candidates in (
        ("rail-out", "上海", "苏州", [outbound]),
        ("rail-return", "苏州", "上海", return_candidates),
    ):
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {
                "fromStation": origin, "toStation": destination,
                "date": "2026-10-28",
            }),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": candidates,
            }, ensure_ascii=False)},
        ])
    # A non-empty seed forces finalization to rebuild coverage from the
    # selected station pair instead of retaining city-level placeholders.
    raw["transport_coverage"] = [{
        "id": "stale", "day_index": 0, "date": "2026-10-28",
        "from_name": "上海", "to_name": "苏州", "kind": "intercity",
        "mode": "铁路", "status": "pending",
    }]

    result, issues = finalize_output(raw, messages)

    assert len([leg for leg in result["transport"] if leg.get("status") != "self_arranged"]) == 2
    outbound_leg = next(
        leg for leg in result["transport"] if leg["summary"].startswith("G3091次")
    )
    return_leg = next(
        leg for leg in result["transport"]
        if "苏州" in leg["from_name"] and "上海" in leg["to_name"]
    )
    assert outbound_leg["source"]["evidence_id"] == "rail-out"
    assert (outbound_leg["from_name"], outbound_leg["to_name"]) == (
        "上海松江站", "苏州南站",
    )
    return_coverage = next(
        row for row in result["transport_coverage"]
        if row["kind"] == "intercity"
        and "苏州" in row["from_name"] and "上海" in row["to_name"]
    )
    if expected_return_source:
        assert {outbound_leg["source"]["evidence_id"], return_leg["source"]["evidence_id"]} == {
            "rail-out", "rail-return",
        }
        assert return_leg["source"]["evidence_id"] == expected_return_source
        assert (return_leg["from_name"], return_leg["to_name"]) == (
            "苏州南站", "上海松江站",
        )
        assert return_coverage["status"] == expected_return_status
        assert return_coverage["evidence_id"] == expected_return_source
    else:
        assert return_leg["source"]["kind"] == "knowledge"
        assert return_coverage["status"] == expected_return_status
        assert return_coverage.get("evidence_id") is None
        assert any(issue.startswith("rail_fact_unverified: transport[1]") for issue in issues)


@pytest.mark.parametrize("result_kind", ["ambiguous", "failed"])
def test_ambiguous_or_failed_rail_result_does_not_bind_claimed_train(
    result_kind, sample_itinerary,
):
    raw = itinerary_with_names(sample_itinerary, ["西湖"])
    raw["request_summary"].update(
        origin="上海", destination="杭州", start_date="2026-10-26",
        end_date="2026-10-26",
    )
    raw["transport"] = [{
        "mode": "高铁", "from_name": "上海", "to_name": "杭州",
        "day_index": 0, "summary": "G9999次，二等座 ¥999。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    candidate = {
        "start_date": "2026-10-26", "start_train_code": "G1333",
        "start_time": "11:57", "arrive_time": "12:31", "lishi": "00:34",
        "from_station": "上海虹桥", "to_station": "杭州东",
        "prices": [{"seat_name": "二等座", "price": 61, "num": "有"}],
    }
    data = [candidate, {**candidate, "start_train_code": "G1335"}]
    envelope = (
        {"ok": True, "tool": "rail__get-tickets", "data": data}
        if result_kind == "ambiguous"
        else {"ok": False, "tool": "rail__get-tickets", "error": {"code": "UPSTREAM_FAILED"}}
    )
    messages = [
        {"role": "user", "content": "2026年10月26日上海到杭州，二等座。"},
        tool_call("rail-out", "rail__get-tickets", {
            "fromStation": "上海", "toStation": "杭州", "date": "2026-10-26",
        }),
        {"role": "tool", "tool_call_id": "rail-out", "content": json.dumps(envelope, ensure_ascii=False)},
    ]

    result, issues = finalize_output(raw, messages)

    assert result["transport"][0]["source"]["kind"] == "knowledge"
    assert result["transport"][0]["source"]["evidence_id"] is None
    assert "rail_fact_unverified: transport[0]" in issues
    assert not any(issue.startswith("hallucination_suspect: transport[0]") for issue in issues)


def test_explicit_rail_station_is_not_replaced_from_a_city_level_query(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["西湖"])
    raw["request_summary"].update(
        origin="上海虹桥站", destination="杭州", start_date="2026-10-26", end_date="2026-10-26"
    )
    raw["transport"] = [{
        "mode": "高铁", "from_name": "上海虹桥站", "to_name": "杭州东站",
        "summary": "G1333次二等座61元。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    candidate = {
        "start_date": "2026-10-26", "start_train_code": "G1333",
        "start_time": "11:57", "arrive_time": "12:31", "lishi": "00:34",
        "from_station": "金山北", "to_station": "杭州东",
        "prices": [{"seat_name": "二等座", "price": 61, "num": "有"}],
    }
    messages = [
        {"role": "user", "content": "从上海虹桥站到杭州，选择二等座。"},
        tool_call("out", "rail__get-tickets", {
            "fromStation": "上海", "toStation": "杭州", "date": "2026-10-26",
        }),
        {"role": "tool", "tool_call_id": "out", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [candidate],
        }, ensure_ascii=False)},
    ]
    itinerary = Itinerary.model_validate(raw)

    _prepare_rail_facts(itinerary, messages)

    assert itinerary.transport[0].from_name == "上海虹桥站"
    assert itinerary.transport[0].source.evidence_id is None


def test_ambiguous_model_seat_claim_is_not_arbitrarily_selected(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["西湖"])
    raw["request_summary"].update(
        origin="上海", destination="杭州", start_date="2026-10-26", end_date="2026-10-26"
    )
    raw["transport"] = [{
        "mode": "高铁", "from_name": "上海虹桥", "to_name": "杭州东",
        "summary": "二等座或一等座均可，价格待确认。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    candidate = {
        "start_date": "2026-10-26", "start_train_code": "G1333",
        "start_time": "11:57", "arrive_time": "12:31", "lishi": "00:34",
        "from_station": "金山北", "to_station": "杭州东",
        "prices": [
            {"seat_name": "二等座", "price": 61, "num": "有"},
            {"seat_name": "一等座", "price": 98, "num": "有"},
        ],
    }
    messages = [
        {"role": "user", "content": "从上海到杭州，席别由行程安排。"},
        tool_call("out", "rail__get-tickets", {
            "fromStation": "上海", "toStation": "杭州", "date": "2026-10-26",
        }),
        {"role": "tool", "tool_call_id": "out", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [candidate],
        }, ensure_ascii=False)},
    ]
    itinerary = Itinerary.model_validate(raw)

    _prepare_rail_facts(itinerary, messages)

    assert itinerary.transport[0].source.evidence_id is None
    assert itinerary.transport[0].fare_cny is None


def test_final_validation_binds_unclaimed_city_level_train_facts(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["西湖"])
    raw["request_summary"].update(
        origin="上海", destination="杭州", start_date="2026-10-26", end_date="2026-10-27"
    )
    raw["transport"] = [
        {
            "mode": "train", "from_name": "上海站", "to_name": "杭州东站",
            "summary": "二等座 ¥61，车次待核验。",
            "route_steps": [{
                "mode": "train", "from_name": "上海站", "to_name": "杭州东站",
                "route_name": None, "fare_cny": 61,
                "instruction": "乘坐二等座列车。",
                "source": {"kind": "tool", "tool": "rail__get-tickets"},
            }],
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        },
        {
            "mode": "train", "from_name": "杭州东站", "to_name": "上海站",
            "summary": "二等座 ¥61，车次待核验。",
            "route_steps": [{
                "mode": "train", "from_name": "杭州东站", "to_name": "上海站",
                "route_name": None, "fare_cny": 61,
                "instruction": "乘坐二等座列车。",
                "source": {"kind": "tool", "tool": "rail__get-tickets"},
            }],
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        },
    ]
    outbound = {
        "start_date": "2026-10-26", "start_train_code": "G1333",
        "start_time": "11:57", "arrive_time": "12:31", "lishi": "00:34",
        "from_station": "金山北", "to_station": "杭州东",
        "prices": [{"seat_name": "二等座", "price": 61, "num": "有"}],
    }
    returning = {
        "start_date": "2026-10-27", "start_train_code": "G7550",
        "start_time": "18:52", "arrive_time": "19:24", "lishi": "00:32",
        "from_station": "杭州东", "to_station": "金山北",
        "prices": [{"seat_name": "二等座", "price": 61, "num": "有"}],
    }
    messages = [{"role": "user", "content": "从上海往返杭州，二等座。"}]
    for call_id, source, destination, date, candidate in (
        ("outbound", "上海", "杭州", "2026-10-26", outbound),
        ("return", "杭州", "上海", "2026-10-27", returning),
    ):
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {
                "fromStation": source, "toStation": destination, "date": date,
            }),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": [candidate],
            }, ensure_ascii=False)},
        ])

    itinerary = Itinerary.model_validate(raw)
    issues = []
    _verify_fact_sources(itinerary, messages, issues)

    assert [(leg.source.evidence_id, leg.from_name, leg.to_name, leg.summary.split("次")[0])
            for leg in itinerary.transport] == [
        ("outbound", "金山北站", "杭州东站", "G1333"),
        ("return", "杭州东站", "金山北站", "G7550"),
    ]
    assert not any(issue.startswith("rail_fact_unverified:") for issue in issues)
    assert _has_verified_city_level_departure(itinerary, messages)
    assert not any("缺少从用户出发地开始" in issue for issue in detail_issues(itinerary, messages=messages))


@pytest.mark.parametrize(
    "scenario",
    [
        "exact_candidate",
        "ambiguous_candidate",
        "ambiguous_unclaimed_candidates",
        "candidate_date_mismatch",
        "candidate_direction_mismatch",
        "candidate_fare_mismatch",
        "step_direction_mismatch",
        "step_fare_mismatch",
        "missing_evidence",
    ],
)
def test_flat_verified_return_candidate_projects_train_to_nested_step(
    sample_itinerary, scenario
):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    raw["request_summary"].update(
        origin="上海", destination="苏州", start_date="2026-10-28", end_date="2026-10-28"
    )
    raw["days"][0]["date"] = "2026-10-28"
    candidate = {
        "start_date": "2026-10-28", "start_train_code": "G8364",
        "start_time": "18:19", "arrive_time": "18:33", "lishi": "00:14",
        "from_station": "苏州南", "to_station": "上海虹桥",
        "prices": [{"seat_name": "二等座", "price": 24, "num": "有"}],
    }
    step_from, step_fare = "苏州南站", 24
    response_candidate = candidate
    if scenario == "candidate_date_mismatch":
        response_candidate = {**candidate, "start_date": "2026-10-29"}
    elif scenario == "candidate_direction_mismatch":
        response_candidate = {**candidate, "from_station": "上海虹桥", "to_station": "苏州南"}
    elif scenario == "candidate_fare_mismatch":
        response_candidate = {
            **candidate,
            "prices": [{"seat_name": "二等座", "price": 25, "num": "有"}],
        }
    elif scenario == "step_direction_mismatch":
        step_from = "苏州园区站"
    elif scenario == "step_fare_mismatch":
        step_fare = 25
    raw["transport"] = [{
        "mode": "train", "from_name": "苏州南站", "to_name": "上海虹桥站",
        "day_index": 0, "duration_min": 14, "fare_cny": 24,
        "departure_window": (
            None if scenario == "ambiguous_unclaimed_candidates" else "18:19-18:33"
        ),
        "summary": (
            "二等座 ¥24，车次待核验。"
            if scenario == "ambiguous_unclaimed_candidates"
            else "G8364次，18:19-18:33，二等座 ¥24。"
        ),
        "route_steps": [{
            "mode": "train", "from_name": step_from, "to_name": "上海虹桥站",
            "route_name": None, "time_window": "18:19-18:33",
            "duration_min": 14, "fare_cny": step_fare,
            "instruction": "乘坐列车，二等座 ¥24。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
        }],
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
    }]
    messages = [{"role": "user", "content": "2026年10月28日苏州返回上海，二等座。"}]
    if scenario != "missing_evidence":
        messages.extend([
            tool_call("return", "rail__get-tickets", {
                "fromStation": "苏州", "toStation": "上海", "date": "2026-10-28",
            }),
            {"role": "tool", "tool_call_id": "return", "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets",
                "data": (
                    [candidate, candidate]
                    if scenario == "ambiguous_candidate"
                    else [
                        candidate,
                        {
                            **candidate,
                            "start_train_code": "G9999",
                            "start_time": "19:05",
                            "arrive_time": "19:19",
                        },
                    ]
                    if scenario == "ambiguous_unclaimed_candidates"
                    else [response_candidate]
                ),
            }, ensure_ascii=False)},
        ])

    itinerary = Itinerary.model_validate(raw)
    issues = []
    _verify_fact_sources(itinerary, messages, issues)

    parent = itinerary.transport[0]
    if scenario in {"exact_candidate", "candidate_fare_mismatch"}:
        step = parent.route_steps[0]
        expected_fare = 25 if scenario == "candidate_fare_mismatch" else 24
        assert parent.source.evidence_id == "return"
        assert parent.source.kind == "tool"
        assert parent.fare_cny == expected_fare
        assert f"¥{expected_fare:g}" in parent.summary
        assert step.route_name == "G8364"
        assert step.fare_cny == expected_fare
        assert step.source.evidence_id == "return"
        assert step.source.kind == "tool"
        assert not any(issue.startswith("rail_fact_unverified:") for issue in issues)
    elif scenario in {"step_direction_mismatch", "step_fare_mismatch"}:
        assert parent.source.evidence_id == "return"
        assert parent.source.kind == "tool"
        assert parent.route_steps[0].route_name is None
        assert parent.route_steps[0].source.kind == "knowledge"
    else:
        assert parent.source.kind == "knowledge"
        assert parent.route_steps == []
        assert any(issue.startswith("rail_fact_unverified:") for issue in issues)


def _multi_traveler_return_rail_fixture(sample_itinerary, summary, travelers=2, duplicate=False):
    raw = itinerary_with_names(sample_itinerary, ["西湖", "断桥"])
    raw["request_summary"].update(
        origin="南京", destination="杭州", start_date="2026-10-26",
        end_date="2026-10-27", travelers=travelers,
    )
    raw["days"][0]["date"] = "2026-10-27"
    raw["transport"] = [{
        "mode": "rail", "from_name": "杭州东", "to_name": "南京南",
        "day_index": 0, "duration_min": 61,
        "departure_window": "18:00-19:01", "summary": summary,
        "route_steps": [{
            "mode": "train", "from_name": "杭州东", "to_name": "南京南",
            "route_name": "G46", "time_window": "18:00-19:01",
            "duration_min": 61, "fare_cny": 141,
            "instruction": "乘坐G46次列车，二等座¥141/人。",
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        }],
        "alternatives": [{
            "mode": "train", "from_name": "杭州东", "to_name": "南京南",
            "route_name": "G50", "time_window": "18:30-20:00",
            "duration_min": 90, "fare_cny": 198,
            "instruction": "备选G50次，一等座¥198/人。",
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
        }],
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    candidate = {
        "start_date": "2026-10-27", "arrive_date": "2026-10-27",
        "start_train_code": "G46", "start_time": "18:00", "arrive_time": "19:01",
        "lishi": "01:01", "from_station": "杭州东", "to_station": "南京南",
        "prices": [{"seat_name": "二等座", "price": 141, "num": "有"}],
    }
    alternative_candidate = {
        "start_date": "2026-10-27", "arrive_date": "2026-10-27",
        "start_train_code": "G50", "start_time": "18:57", "arrive_time": "20:02",
        "lishi": "01:05", "from_station": "杭州西", "to_station": "南京南",
        "prices": [{"seat_name": "一等座", "price": 198, "num": "有"}],
    }
    rows = [candidate, candidate] if duplicate else [candidate, alternative_candidate]
    messages = [
        {"role": "user", "content": "2026年10月26日至27日南京到杭州，两人往返。"},
        tool_call("rail-return", "rail__get-tickets", {
            "fromStation": "杭州", "toStation": "南京", "date": "2026-10-27",
        }),
        {"role": "tool", "tool_call_id": "rail-return", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": rows,
        }, ensure_ascii=False)},
    ]
    return Itinerary.model_validate(raw), messages


def test_return_rail_accepts_verified_per_person_and_two_person_total(sample_itinerary):
    itinerary, messages = _multi_traveler_return_rail_fixture(
        sample_itinerary,
        "G46次，18:00-19:01，二等座¥141/人（共¥282）",
    )
    issues = []

    _verify_fact_sources(itinerary, messages, issues)

    parent = itinerary.transport[0]
    assert parent.source.evidence_id == "rail-return"
    assert parent.fare_cny == 141
    assert parent.route_steps[0].source.evidence_id == "rail-return"
    alternative = parent.alternatives[0]
    assert alternative.source.kind == "knowledge"
    assert alternative.source.tool is None
    assert alternative.route_name is None
    assert alternative.time_window is None
    assert alternative.fare_cny is None
    assert "待重新查询" in alternative.instruction
    assert any(issue.startswith("rail_alternative_unverified:") for issue in issues)
    assert not any(issue.startswith("hallucination_suspect:") for issue in issues)
    assert not any(issue.startswith("rail_fact_unverified:") for issue in issues)


def test_verified_return_primary_survives_unverified_alternatives_in_summary(sample_itinerary):
    itinerary, messages = _multi_traveler_return_rail_fixture(
        sample_itinerary,
        "G46次，18:00-19:01，二等座¥141/人；备选G50/G236。",
    )
    itinerary.transport[0].departure_window = "17:30-19:00"
    alternative = itinerary.transport[0].alternatives[0]
    alternative.mode = "walk"
    alternative.from_name = "杭州东站候车厅"
    alternative.to_name = "G50站台"
    alternative.route_name = None
    alternative.time_window = "17:45-19:00"
    alternative.source.tool = "data__amap_geocode"
    alternative.instruction = "若错过G46，可步行至G50站台候车。"
    issues = []

    _verify_fact_sources(itinerary, messages, issues)

    parent = itinerary.transport[0]
    assert parent.source.kind == "tool"
    assert parent.source.evidence_id == "rail-return"
    assert parent.fare_cny == 141
    assert "G46" in parent.summary
    assert "G50" not in parent.summary
    assert "G236" not in parent.summary
    assert "备选车次待重新查询" in parent.summary
    assert alternative.source.kind == "knowledge"
    assert alternative.source.tool is None
    assert alternative.route_name is None
    assert alternative.time_window is None
    assert alternative.fare_cny is None
    assert any(issue.startswith("rail_alternative_unverified:") for issue in issues)
    assert not any(issue.startswith("rail_fact_unverified:") for issue in issues)
    assert not any(issue.startswith("hallucination_suspect:") for issue in issues)


def test_geocode_only_transport_step_drops_unverified_route_and_time(sample_itinerary):
    itinerary, messages = _multi_traveler_return_rail_fixture(
        sample_itinerary,
        "G46次，18:00-19:01，二等座¥141/人。",
    )
    step = TransportStep(
        mode="walk",
        from_name="南京南",
        to_name="南京南",
        time_window="07:00-07:26",
        duration_min=26,
        instruction="从南京站步行至南京南站，约30分钟。",
        source=Source(kind="tool", tool="data__amap_geocode"),
    )
    itinerary.transport[0].route_steps.insert(0, step)
    issues = []

    _verify_fact_sources(itinerary, messages, issues)

    assert step.source.kind == "knowledge"
    assert step.source.tool is None
    assert step.time_window is None
    assert step.duration_min is None
    assert step.fare_cny is None
    assert "接驳方式和耗时待核验" in step.instruction
    assert any(
        issue.startswith("hallucination_suspect: transport[0].route_steps[0]")
        for issue in issues
    )


def test_verified_alternative_is_rebuilt_from_its_own_rail_evidence(sample_itinerary):
    itinerary, messages = _multi_traveler_return_rail_fixture(
        sample_itinerary,
        "G46次，18:00-19:01，二等座¥141/人；备选G50/G236。",
    )
    itinerary.transport[0].departure_window = "17:30-19:00"
    alternative = itinerary.transport[0].alternatives[0]
    alternative.from_name = "杭州东"
    alternative.time_window = "18:57-20:02"
    alternative.duration_min = 65

    rail_result = next(message for message in messages if message.get("role") == "tool")
    envelope = json.loads(rail_result["content"])
    candidate = envelope["data"][1]
    candidate.update({
        "start_time": "18:57",
        "arrive_time": "20:02",
        "lishi": "01:05",
        "from_station": "杭州东",
        "from_station_telecode": "HGH",
    })
    rail_result["content"] = json.dumps(envelope, ensure_ascii=False)
    issues = []

    _verify_fact_sources(itinerary, messages, issues)

    parent = itinerary.transport[0]
    assert parent.source.evidence_id == "rail-return"
    assert alternative.source.evidence_id == "rail-return"
    assert "已核验备选：G50次 18:57-20:02 ¥198/人" in parent.summary
    assert "G236" not in parent.summary
    assert not any(issue.startswith("rail_alternative_unverified:") for issue in issues)
    assert not any(issue.startswith("rail_fact_unverified:") for issue in issues)


def test_unmarked_second_train_code_still_invalidates_primary_summary(sample_itinerary):
    itinerary, messages = _multi_traveler_return_rail_fixture(
        sample_itinerary,
        "G46次，18:00-19:01，二等座¥141/人；还可考虑G50。",
    )
    issues = []

    _verify_fact_sources(itinerary, messages, issues)

    parent = itinerary.transport[0]
    assert parent.source.kind == "knowledge"
    assert parent.source.evidence_id is None
    assert parent.fare_cny is None
    assert any(issue.startswith("rail_fact_unverified:") for issue in issues)


@pytest.mark.parametrize(
    ("summary", "travelers", "duplicate"),
    [
        ("G46次，二等座¥141/人（共¥281）", 2, False),
        ("G46次，二等座¥141/人（共¥282）", 3, False),
        ("G46次，二等座¥141/人，票价¥282", 2, False),
        ("G46次，二等座¥141/人（共¥282）", 2, True),
    ],
)
def test_return_rail_rejects_inconsistent_group_total_or_ambiguous_evidence(
    sample_itinerary, summary, travelers, duplicate
):
    itinerary, messages = _multi_traveler_return_rail_fixture(
        sample_itinerary, summary, travelers=travelers, duplicate=duplicate,
    )
    issues = []

    _verify_fact_sources(itinerary, messages, issues)

    assert itinerary.transport[0].source.kind == "knowledge"
    assert itinerary.transport[0].source.evidence_id is None
    assert itinerary.transport[0].fare_cny is None
    assert any(issue.startswith("rail_fact_unverified:") for issue in issues)


def test_final_coverage_drops_removed_rail_steps_and_preserves_verified_return(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    travel_date = "2026-10-28"
    raw["request_summary"].update(
        origin="上海", destination="苏州", start_date=travel_date, end_date=travel_date,
    )
    raw["days"][0]["date"] = travel_date
    raw["transport"] = [
        {
            "mode": "rail", "from_name": "上海松江站", "to_name": "苏州南站",
            "day_index": 0, "summary": "去程车次待核验。",
            "source": {"kind": "tool", "tool": "rail__get-tickets"},
            "route_steps": [{
                "mode": "train", "from_name": "上海松江站", "to_name": "苏州南站",
                "instruction": "去程班次与席别尚未绑定。",
                "source": {"kind": "tool", "tool": "rail__get-tickets"},
            }],
        },
        {
            "mode": "rail", "from_name": "苏州南站", "to_name": "上海松江站",
            "day_index": 0, "duration_min": 14, "fare_cny": 24,
            "departure_window": "18:19-18:33",
            "summary": "G8364次，18:19-18:33，二等座24元/人。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
        },
    ]
    candidate = {
        "start_date": travel_date, "start_train_code": "G8364",
        "start_time": "18:19", "arrive_time": "18:33", "lishi": "00:14",
        "from_station": "苏州南", "to_station": "上海松江",
        "prices": [{"seat_name": "二等座", "price": 24, "num": "有"}],
    }
    messages = [
        tool_call("return", "rail__get-tickets", {
            "fromStation": "苏州", "toStation": "上海", "date": travel_date,
        }),
        {"role": "tool", "tool_call_id": "return", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [candidate],
        }, ensure_ascii=False)},
    ]
    initial_coverage = required_transport(Itinerary.model_validate(raw))
    assert len([row for row in initial_coverage if row.kind == "intercity"]) == 3
    raw["transport_coverage"] = [row.model_dump(mode="json") for row in initial_coverage]

    finalized, issues = finalize_output(raw, messages)
    final_itinerary = Itinerary.model_validate(finalized)
    intercity = [row for row in final_itinerary.transport_coverage if row.kind == "intercity"]

    assert final_itinerary.transport[0].route_steps == []
    assert len(intercity) == 2
    outbound = next(row for row in intercity if row.from_name == "上海松江站")
    returning = next(row for row in intercity if row.from_name == "苏州南站")
    assert outbound.status == "pending" and outbound.evidence_id is None
    assert returning.status == "verified" and returning.evidence_id == "return"
    assert {row.id for row in final_itinerary.transport_coverage} == {
        row.id for row in required_transport(final_itinerary)
    }
    assert any(issue.startswith("rail_fact_unverified: transport[0]") for issue in issues)


def test_explicit_roundtrip_gets_missing_return_leg_from_successful_query(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["拙政园"])
    raw["request_summary"].update(
        origin="上海", destination="苏州", start_date="2026-10-28", end_date="2026-10-28"
    )
    raw["transport"] = [{
        "mode": "铁路", "from_name": "上海松江站", "to_name": "苏州南站",
        "summary": "去程班次待核验。",
        "source": {"kind": "tool", "tool": "rail__get-tickets"},
    }]
    candidates = {
        "start_date": "2026-10-28", "start_train_code": "G3091",
        "start_time": "06:38", "arrive_time": "06:53", "lishi": "00:15",
        "from_station": "上海松江", "to_station": "苏州南",
        "prices": [{"seat_name": "二等座", "price": 15, "num": "有"}],
    }
    return_candidate = {
        "start_date": "2026-10-28", "start_train_code": "G8364",
        "start_time": "18:19", "arrive_time": "18:33", "lishi": "00:14",
        "from_station": "苏州南", "to_station": "上海松江",
        "prices": [{"seat_name": "二等座", "price": 24, "num": "有"}],
    }
    messages = [{"role": "user", "content": "从上海到苏州当天往返，查询二等座。"}]
    for call_id, origin, destination, data, hour in (
        ("outbound", "上海", "苏州", [candidates], 6),
        ("return", "苏州", "上海", [return_candidate], 18),
    ):
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {
                "fromStation": origin, "toStation": destination,
                "date": "2026-10-28", "earliestStartTime": hour,
            }),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": data,
            }, ensure_ascii=False)},
        ])
    itinerary = Itinerary.model_validate(raw)

    _prepare_rail_facts(itinerary, messages)
    return_legs = [
        leg for leg in itinerary.transport
        if leg.from_name == "苏州南站" and leg.to_name == "上海松江站"
    ]
    coverage = [row for row in required_transport(itinerary) if row.kind == "intercity"]

    assert len(return_legs) == 1
    assert return_legs[0].source.evidence_id == "return"
    assert return_legs[0].summary.startswith("G8364次, ") or return_legs[0].summary.startswith("G8364次，")
    assert len(coverage) == 2


@pytest.mark.asyncio
async def test_more_than_eight_places_and_routes_are_not_silently_dropped(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, [f"合成景点{index:02d}" for index in range(11)])
    calls = []
    result = await complete_map_evidence(raw, [], executor(calls))
    assert len(result["map_places"]) == 11
    assert len(result["transport_coverage"]) == 10
    assert all(leg["status"] == "verified" for leg in result["transport_coverage"])
    route_legs = [leg for leg in result["transport"]
                  if (leg.get("source") or {}).get("tool") == "data__amap_route"]
    assert route_legs
    assert all(leg["status"] == "verified" for leg in route_legs)
    assert sum(name.endswith("route") for name, _ in calls) == 10


@pytest.mark.asyncio
async def test_limited_lookup_preserves_pending_and_resumes_only_missing(sample_itinerary):
    raw = itinerary_with_names(sample_itinerary, ["西湖", "灵隐寺", "西湖"])
    messages, calls = [], []
    first = await complete_map_evidence(raw, messages, executor(calls), max_calls=2)
    assert len(first["transport_coverage"]) == 2
    assert all(leg["status"] == "deferred" for leg in first["transport_coverage"])
    assert len(calls) == 2
    second = await complete_map_evidence(first, messages, executor(calls), max_calls=2)
    assert all(leg["status"] == "verified" for leg in second["transport_coverage"])
    third = await complete_map_evidence(second, messages, executor(calls), max_calls=2)
    assert len(calls) == 4
    assert all(leg["status"] == "verified" for leg in third["transport_coverage"])


@pytest.mark.asyncio
async def test_new_map_conflict_cannot_finish_as_submitted(sample_itinerary, tmp_path, monkeypatch, fake_llm_factory):
    from agent.config import settings

    monkeypatch.setattr(settings, "max_replans", 0)
    raw = itinerary_with_names(sample_itinerary, ["西湖"])
    raw["answer"] = "行程已生成：请打开行程详情核对。"

    async def enrich(payload, *_):
        altered = deepcopy(payload)
        altered["days"][0]["items"][0]["time_slot"] = "25:00-26:00"
        return altered

    monkeypatch.setattr("agent.runtime.orchestrator._complete_itinerary_map", enrich)
    llm = fake_llm_factory([
        (tool_call("submit", "local__submit_answer", raw), None),
        ({"role": "assistant", "content": "不能修正"}, None),
    ])
    output = await run_agent("杭州游玩", registry=build_test_registry(), llm=llm, model="fixture",
                             enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert output["status"] != "submitted"
    assert any("invalid_time_range" in issue for issue in output["issues"])


@pytest.mark.parametrize(("required", "leg_id", "extra", "expected"), [
    ("平江路历史街区", "p", False, True),
    ("平江路历史街区", None, False, False),
    ("平江路历史街区", "other", False, False),
    ("平江路历史街区", "p", True, False),
    ("平江路文化广场", "p", False, False),
    ("平江路入口", "p", False, False),
    ("平江路", "p", False, True),
])
def test_route_area_suffix_requires_one_matching_place_identity(required, leg_id, extra, expected):
    from agent.itinerary.routes import _same_route_endpoint

    place = MapPlace(id="p", name="平江路", query_name="平江路", geo=Geo(lng=120.6, lat=31.3), source=Source(kind="tool", tool="data__amap_geocode"))
    by_name = {"平江路": [place]}
    by_id = {"p": place}
    if extra:
        other = MapPlace(id="other", name="平江路景区", geo=Geo(lng=120.8, lat=31.4), source=Source(kind="tool", tool="data__amap_geocode"))
        by_name["平江路景区"] = [other]
        by_id["other"] = other
    assert _same_route_endpoint("平江路", leg_id, required, by_name, by_id) is expected


def _local_transfer_exchange(call_id, tool, arguments, data):
    return [
        {"role": "assistant", "tool_calls": [{
            "id": call_id,
            "function": {"name": tool, "arguments": json.dumps(arguments, ensure_ascii=False)},
        }]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
            "ok": True, "tool": tool, "data": data,
        }, ensure_ascii=False)},
    ]


def _local_transfer_route_data():
    return {"mode": "transit", "routes": [{
        "duration_s": 3671, "distance_m": 20901, "fare_cny": 5,
        "segments": [{"buslines": [{"name": "地铁2号线"}]}],
    }]}


def _local_transfer_fixture():
    itinerary = Itinerary.model_validate({
        "answer": "固定合成接驳回归。",
        "request_summary": {
            "destination": "上海", "travelers": 2,
            "start_date": "2026-10-26", "end_date": "2026-10-26",
        },
        "transport": [{
            "mode": "transit", "from_name": "上海虹桥站", "to_name": "外滩",
            "day_index": 0, "duration_min": 62, "distance_km": 20.9,
            "fare_cny": 5, "summary": "公共交通接驳，单人单程5元。",
            "source": {
                "kind": "tool", "tool": "data__amap_route", "evidence_id": "route-current",
                "note": "查询返回3671秒、20901米",
            },
        }],
        "days": [{"date": "2026-10-26", "items": [
            {
                "title": "到达前休息", "kind": "rest", "time_slot": "10:29-11:31",
                "duration_min": 62, "source": {"kind": "inference"},
            },
            {
                "title": "上海虹桥站→外滩", "kind": "transport", "time_slot": "11:31-12:01",
                "duration_min": 30, "tips": "地铁2号线或打车，费用约5元/人",
                "source": {"kind": "tool", "tool": "data__amap_route"},
            },
            {
                "title": "外滩游览", "kind": "activity", "time_slot": "12:43-14:43",
                "duration_min": 120, "source": {"kind": "inference"},
            },
        ]}],
    })
    messages = []
    for index, (name, location) in enumerate([
        ("上海虹桥站", "121.32,31.20"), ("外滩", "121.49,31.24"),
    ]):
        messages.extend(_local_transfer_exchange(
            f"geo-{index}", "data__amap_geocode", {"address": name, "city": "上海"},
            [{"name": name, "location": location, "level": "兴趣点", "city": "上海"}],
        ))
    messages.extend(_local_transfer_exchange(
        "route-current", "data__amap_route",
        {"origin": "121.32,31.20", "destination": "121.49,31.24", "mode": "transit", "city": "上海"},
        _local_transfer_route_data(),
    ))
    return itinerary, messages


def test_route_call_rejects_polyline_snapped_away_from_lake_centroid():
    itinerary = Itinerary.model_validate({
        "answer": "湖心点到孤山的步行核验。",
        "request_summary": {"destination": "杭州", "start_date": "2026-11-07", "end_date": "2026-11-07"},
        "map_places": [
            {
                "id": "place-lake", "name": "西湖", "query_name": "西湖",
                "geo": {"lng": 120.144302, "lat": 30.246255},
                "coordinate_system": "GCJ-02",
                "source": {"kind": "tool", "tool": "data__amap_geocode"},
            },
            {
                "id": "place-hill", "name": "孤山", "query_name": "孤山",
                "geo": {"lng": 120.142752, "lat": 30.251897},
                "coordinate_system": "GCJ-02",
                "source": {"kind": "tool", "tool": "data__amap_geocode"},
            },
        ],
        "transport": [{
            "leg_id": "leg-lake", "mode": "walking",
            "from_name": "西湖", "to_name": "孤山",
            "from_place_id": "place-lake", "to_place_id": "place-hill",
            "duration_min": 5, "distance_km": 0.64, "day_index": 0,
            "source": {
                "kind": "tool", "tool": "data__amap_route", "evidence_id": "route-lake",
            },
        }],
        "days": [{"date": "2026-11-07", "items": []}],
    })
    requested = {
        "origin": "120.144302,30.246255", "destination": "120.142752,30.251897",
        "mode": "walking", "city": "杭州",
    }
    # 高德把湖心点吸附到孤山路，折线首点偏离请求起点约 454 米。
    snapped = {
        "mode": "walking", "routes": [{
            "duration_s": 249, "distance_m": 311,
            "geometry": "120.142535,30.250043;120.142600,30.250800;120.142752,30.251897",
        }],
    }
    messages = _local_transfer_exchange("route-lake", "data__amap_route", requested, snapped)
    assert not _amap_route_call_matches_endpoints(itinerary.transport[0], itinerary, messages)

    exact = deepcopy(snapped)
    exact["routes"][0]["geometry"] = "120.144302,30.246255;120.143500,30.249000;120.142752,30.251897"
    messages = _local_transfer_exchange("route-lake", "data__amap_route", requested, exact)
    assert _amap_route_call_matches_endpoints(itinerary.transport[0], itinerary, messages)


def test_shanghai_transfer_fits_62_minutes_without_moving_neighbors():
    itinerary, messages = _local_transfer_fixture()
    before = [item.model_dump(mode="json") for item in itinerary.days[0].items]
    issues = []

    _verify_fact_sources(itinerary, messages, issues)

    assert itinerary.transport[0].source.kind == "tool"
    assert _amap_route_call_matches_endpoints(itinerary.transport[0], itinerary, messages)
    item = itinerary.days[0].items[1]
    assert item.duration_min == 62
    assert item.time_slot == "11:31-12:33"
    assert item.source.kind == "tool"
    assert item.source.evidence_id == "route-current"
    assert item.source.note
    assert "打车" not in (item.tips or "")
    assert "62" in (item.tips or "")
    assert not any("days[0].items[1]" in issue for issue in issues)
    for index in (0, 2):
        after = itinerary.days[0].items[index].model_dump(mode="json")
        for field in ("time_slot", "duration_min", "title", "tips", "source"):
            assert after[field] == before[index][field]


def test_shanghai_transfer_reconciles_explicit_mode_annotation_with_unique_route():
    itinerary, messages = _local_transfer_fixture()
    item = itinerary.days[0].items[1]
    item.title = "上海虹桥站→外滩（步行）"
    issues = []

    _verify_fact_sources(itinerary, messages, issues)

    assert item.title == "上海虹桥站→外滩（公共交通）"
    assert item.time_slot == "11:31-12:33"
    assert item.duration_min == 62
    assert item.source.kind == "tool"
    assert item.source.evidence_id == "route-current"
    assert not any("days[0].items[1]" in issue for issue in issues)


def test_shanghai_transfer_does_not_override_user_locked_walking_mode():
    itinerary, messages = _local_transfer_fixture()
    item = itinerary.days[0].items[1]
    item.title = "上海虹桥站→外滩（步行）"
    messages.insert(0, {
        "role": "user", "content": "这段要求全程步行，不乘坐公共交通。",
    })
    issues = []

    _verify_fact_sources(itinerary, messages, issues)

    assert item.title == "上海虹桥站→外滩（步行）"
    assert item.source.kind == "knowledge"
    assert any("days[0].items[1]" in issue for issue in issues)


def test_local_transfer_normalization_uses_gap_from_existing_arrival_fitting():
    itinerary, messages = _local_transfer_fixture()
    itinerary.request_summary.origin = "南京"
    itinerary.days[0].items[1].title = "上海虹桥站→外滩（步行）"
    itinerary.days[0].items[2].time_slot = "12:01-14:01"
    itinerary.transport.insert(0, TransportItem(
        mode="rail", from_name="南京南站", to_name="上海虹桥站", day_index=0,
        departure_window="10:29-11:31", duration_min=62, fare_cny=153,
        summary="G101次，二等座153元，10:29-11:31。",
        source=Source(kind="tool", tool="rail__get-tickets", evidence_id="rail-arrival"),
    ))
    messages.extend(_local_transfer_exchange(
        "rail-arrival", "rail__get-tickets",
        {"fromStation": "南京", "toStation": "上海", "date": "2026-10-26"},
        [{"start_date": "2026-10-26", "start_train_code": "G101", "start_time": "10:29",
          "arrive_time": "11:31", "lishi": "01:02", "from_station": "南京南",
          "to_station": "上海虹桥", "prices": [{"seat_name": "二等座", "price": 153, "num": "有"}]}],
    ))
    raw = itinerary.model_dump(mode="json")
    baseline = deepcopy(raw)
    baseline["days"][0]["items"][1]["source"] = {"kind": "knowledge"}
    original_final, _ = finalize_output(baseline, messages, render_answer=True)

    final, issues = finalize_output(raw, messages, render_answer=True)

    transfer = final["days"][0]["items"][1]
    assert transfer["title"] == "上海虹桥站→外滩（公共交通）"
    assert transfer["time_slot"] == "11:31-12:33"
    assert transfer["duration_min"] == 62
    assert transfer["source"]["evidence_id"] == "route-current"
    assert not any("days[0].items[1]" in issue for issue in issues)
    assert final["days"][0]["items"][0] == original_final["days"][0]["items"][0]
    assert final["days"][0]["items"][2] == original_final["days"][0]["items"][2]


@pytest.mark.parametrize("boundary", [
    "fixed", "insufficient_gap", "previous_overlap", "wrong_day", "wrong_endpoint",
    "reverse_endpoint", "wrong_call_mode", "wrong_result_mode", "foreign_item_id",
    "foreign_parent_id", "ambiguous_parent", "invalid_parent_duration", "missing_result",
    "duplicate_result", "failed_result", "no_next_activity", "invalid_interval",
])
def test_local_transfer_stays_unverified_without_one_safe_route_and_gap(boundary):
    itinerary, messages = _local_transfer_fixture()
    item = itinerary.days[0].items[1]
    parent = itinerary.transport[0]
    if boundary == "fixed":
        item.fixed_time = True
    elif boundary == "insufficient_gap":
        itinerary.days[0].items[2].time_slot = "12:15-14:15"
    elif boundary == "previous_overlap":
        itinerary.days[0].items[0].time_slot = "10:29-11:35"
    elif boundary == "wrong_day":
        parent.day_index = 1
    elif boundary == "wrong_endpoint":
        item.title = "上海虹桥站→豫园"
    elif boundary == "reverse_endpoint":
        args = json.loads(messages[-2]["tool_calls"][0]["function"]["arguments"])
        args["origin"], args["destination"] = args["destination"], args["origin"]
        messages[-2]["tool_calls"][0]["function"]["arguments"] = json.dumps(args)
    elif boundary == "wrong_call_mode":
        args = json.loads(messages[-2]["tool_calls"][0]["function"]["arguments"])
        args["mode"] = "walking"
        messages[-2]["tool_calls"][0]["function"]["arguments"] = json.dumps(args)
    elif boundary == "wrong_result_mode":
        envelope = json.loads(messages[-1]["content"])
        envelope["data"]["mode"] = "walking"
        messages[-1]["content"] = json.dumps(envelope)
    elif boundary == "foreign_item_id":
        item.source.evidence_id = "foreign-query"
    elif boundary == "foreign_parent_id":
        parent.source.evidence_id = "foreign-query"
    elif boundary == "ambiguous_parent":
        itinerary.transport.append(parent.model_copy(deep=True))
    elif boundary == "invalid_parent_duration":
        parent.duration_min = 30
    elif boundary == "missing_result":
        messages.pop()
    elif boundary == "duplicate_result":
        messages.append(deepcopy(messages[-1]))
    elif boundary == "failed_result":
        envelope = json.loads(messages[-1]["content"])
        envelope["ok"] = False
        messages[-1]["content"] = json.dumps(envelope)
    elif boundary == "no_next_activity":
        itinerary.days[0].items.pop()
    elif boundary == "invalid_interval":
        item.time_slot = "待定"
    original_slot = item.time_slot

    _verify_fact_sources(itinerary, messages, [])

    assert item.time_slot == original_slot
    assert item.duration_min == 30
    assert item.source.kind != "tool"


def _roundtrip_rail_budget_fixture(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(
        origin="上海", destination="杭州", start_date="2026-10-26",
        end_date="2026-10-27", travelers=3,
    )
    raw["days"] = [
        {"date": "2026-10-26", "items": []},
        {"date": "2026-10-27", "items": []},
    ]
    raw["transport"] = [
        {
            "mode": "高铁", "from_name": "上海虹桥站", "to_name": "杭州东站",
            "day_index": 0, "departure_window": "07:48-08:27", "duration_min": 39,
            "fare_cny": 52, "summary": "G2189次，07:48-08:27，二等座52元。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"},
        },
        {
            "mode": "高铁", "from_name": "杭州东站", "to_name": "上海虹桥站",
            "day_index": 1, "departure_window": "18:52-19:24", "duration_min": 32,
            "fare_cny": 61, "summary": "G7550次，18:52-19:24，二等座61元。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return"},
        },
    ]
    raw["budget_estimate"] = {
        "total_cny": 2112,
        "breakdown": [
            {"item": "往返高铁", "amount_cny": 312},
            {"item": "住宿", "amount_cny": 800},
            {"item": "餐饮", "amount_cny": 600},
            {"item": "门票", "amount_cny": 400},
        ],
    }
    rows = [
        (
            "outbound", "上海虹桥", "杭州东", "2026-10-26", "G2189",
            "07:48", "08:27", "00:39", 52,
        ),
        (
            "return", "杭州东", "上海虹桥", "2026-10-27", "G7550",
            "18:52", "19:24", "00:32", 61,
        ),
    ]
    messages = [{"role": "user", "content": "3人上海杭州两日往返，二等座。"}]
    for call_id, origin, destination, travel_date, code, start, arrive, duration, fare in rows:
        candidate = {
            "start_date": travel_date, "start_train_code": code,
            "start_time": start, "arrive_time": arrive, "lishi": duration,
            "from_station": origin, "to_station": destination,
            "prices": [{"seat_name": "二等座", "price": fare, "num": "有"}],
        }
        messages.extend([
            {"role": "assistant", "tool_calls": [{
                "id": call_id,
                "function": {"name": "rail__get-tickets", "arguments": json.dumps({
                    "fromStation": origin, "toStation": destination, "date": travel_date,
                }, ensure_ascii=False)},
            }]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": [candidate],
            }, ensure_ascii=False)},
        ])
    return Itinerary.model_validate(raw), messages


def test_roundtrip_rail_budget_reconciles_only_after_both_fares_are_verified(sample_itinerary):
    itinerary, messages = _roundtrip_rail_budget_fixture(sample_itinerary)

    _reconcile_roundtrip_rail_budget(itinerary, messages)

    assert itinerary.budget_estimate is not None
    amounts = {line.item: line.amount_cny for line in itinerary.budget_estimate.breakdown}
    assert amounts["往返高铁"] == 339
    assert itinerary.budget_estimate.total_cny == 2139
    assert any("已按已核验车票价格和出行人数重算" in note for note in itinerary.unconfirmed)


def test_roundtrip_seat_only_budget_reconciles_as_rail_without_touching_other_costs(sample_itinerary):
    itinerary, messages = _roundtrip_rail_budget_fixture(sample_itinerary)
    itinerary.budget_estimate.breakdown[0].item = "往返二等座"
    before_other = [line.amount_cny for line in itinerary.budget_estimate.breakdown[1:]]
    assert _reconcile_roundtrip_rail_budget(itinerary, messages)
    assert itinerary.budget_estimate.breakdown[0].amount_cny == 339
    assert [line.amount_cny for line in itinerary.budget_estimate.breakdown[1:]] == before_other


def test_mixed_seat_and_local_transport_budget_is_not_treated_as_standalone_rail(sample_itinerary):
    itinerary, messages = _roundtrip_rail_budget_fixture(sample_itinerary)
    itinerary.budget_estimate.breakdown[0].item = "往返二等座及市内交通"
    before = itinerary.budget_estimate.model_dump(mode="json")
    assert not _reconcile_roundtrip_rail_budget(itinerary, messages)
    assert itinerary.budget_estimate.model_dump(mode="json") == before


def test_verified_roundtrip_budget_survives_an_unverified_duplicate_rail_claim(
    sample_itinerary,
):
    itinerary, messages = _roundtrip_rail_budget_fixture(sample_itinerary)
    bad_claim = itinerary.transport[0].model_copy(deep=True)
    bad_claim.source.evidence_id = "missing-result"
    bad_claim.summary = "G9999次或G9998次，票价1元。"
    bad_claim.fare_cny = 1
    itinerary.transport.append(bad_claim)

    issues = []
    _verify_fact_sources(itinerary, messages, issues)
    reconciled = _reconcile_roundtrip_rail_budget(itinerary, messages)

    assert any(issue.startswith("rail_fact_unverified: transport[2]") for issue in issues)
    assert reconciled
    assert itinerary.budget_estimate is not None
    amounts = {line.item: line.amount_cny for line in itinerary.budget_estimate.breakdown}
    assert amounts["往返高铁"] == 339
    assert itinerary.budget_estimate.total_cny == 2139


@pytest.mark.parametrize("boundary", ["missing_return", "mixed_cost", "duplicate_return"])
def test_roundtrip_rail_budget_stays_unchanged_when_evidence_or_line_is_ambiguous(
    sample_itinerary, boundary,
):
    itinerary, messages = _roundtrip_rail_budget_fixture(sample_itinerary)
    if boundary == "missing_return":
        itinerary.transport.pop()
    elif boundary == "mixed_cost":
        itinerary.budget_estimate.breakdown[0].item = "往返高铁及市内交通"
    else:
        messages.append(deepcopy(messages[-1]))
    before = itinerary.budget_estimate.model_dump(mode="json")

    _reconcile_roundtrip_rail_budget(itinerary, messages)

    assert itinerary.budget_estimate.model_dump(mode="json") == before


@pytest.mark.parametrize("boundary", [
    "missing_return", "missing_return_unlabeled_rail_line", "mixed_cost",
    "duplicate_return", "latest_single_trip_correction",
])
def test_finalize_preserves_unverifiable_roundtrip_rail_budget(sample_itinerary, boundary):
    itinerary, messages = _roundtrip_rail_budget_fixture(sample_itinerary)
    if boundary == "latest_single_trip_correction":
        messages.append({"role": "user", "content": "改单程，不安排返程。"})
    elif boundary in {"missing_return", "missing_return_unlabeled_rail_line"}:
        itinerary.transport.pop()
        messages = [
            message for message in messages
            if message.get("tool_call_id") != "return"
            and not any(
                call.get("id") == "return"
                for call in message.get("tool_calls") or []
            )
        ]
        if boundary == "missing_return_unlabeled_rail_line":
            itinerary.budget_estimate.breakdown[0].item = "高铁票"
    elif boundary == "mixed_cost":
        itinerary.budget_estimate.breakdown[0].item = "往返高铁及市内交通"
    else:
        messages.append(deepcopy(messages[-1]))

    before = itinerary.budget_estimate.model_dump(mode="json")
    result, _issues = finalize_output(itinerary.model_dump(mode="json"), messages)

    assert budget_values(result["budget_estimate"]) == before
    assert not any("预算不计入未核验车票" in note for note in result["unconfirmed"])
    if boundary != "latest_single_trip_correction":
        assert any(note.startswith("铁路预算待确认：") for note in result["unconfirmed"])


def test_same_day_shenzhen_futian_hong_kong_roundtrip_has_no_phantom_return_and_correct_arrival_station(
    sample_itinerary,
):
    from agent.itinerary.evidence import _rail_query_matches_scope
    from agent.maps.places import intercity_city_key
    from agent.planning.research import _rail_result_has_candidates

    assert intercity_city_key("福田站") == "深圳"
    assert intercity_city_key("汉口站") == "武汉"
    assert _rail_query_matches_scope("深圳市", "福田") is True
    assert _rail_query_matches_scope("福田站", "深圳市") is True
    assert _rail_query_matches_scope("福田站", "深圳北站") is False

    out_args = {"fromStation": "深圳市", "toStation": "香港", "date": "2026-11-24"}
    ret_args = {"fromStation": "香港", "toStation": "深圳市", "date": "2026-11-24"}
    out_env = {
        "ok": True,
        "tool": "rail__get-tickets",
        "data": [{
            "start_date": "2026-11-24", "start_train_code": "G5625",
            "start_time": "07:45", "arrive_time": "07:59", "lishi": "00:14",
            "from_station": "福田", "to_station": "香港西九龙",
            "prices": [{"seat_name": "二等座", "price": 68, "num": "有"}],
        }],
    }
    ret_env = {
        "ok": True,
        "tool": "rail__get-tickets",
        "data": [{
            "start_date": "2026-11-24", "start_train_code": "G5832",
            "start_time": "18:49", "arrive_time": "19:03", "lishi": "00:14",
            "from_station": "香港西九龙", "to_station": "福田",
            "prices": [{"seat_name": "二等座", "price": 68, "num": "有"}],
        }],
    }
    assert _rail_result_has_candidates(out_env, out_args) is True
    assert _rail_result_has_candidates(ret_env, ret_args) is True

    raw = itinerary_with_names(sample_itinerary, ["香港海洋公园", "铜锣湾时代广场"])
    raw["request_summary"].update(
        origin="深圳市", destination="香港", start_date="2026-11-24", end_date="2026-11-24", travelers=1,
    )
    raw["days"][0]["date"] = "2026-11-24"
    raw["transport"] = [
        {
            "mode": "rail", "from_name": "福田站", "to_name": "香港西九龙站",
            "day_index": 0, "departure_window": "07:45-07:59", "duration_min": 14, "fare_cny": 68,
            "summary": "G5625次，2026-11-24，07:45-07:59，二等座 ¥68（查询时余票：有）",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "out_hk"},
        },
        {
            "mode": "rail", "from_name": "香港西九龙站", "to_name": "福田站",
            "day_index": 0, "departure_window": "18:49-19:03", "duration_min": 14, "fare_cny": 68,
            "summary": "G5832次，2026-11-24，18:49-19:03，二等座 ¥68（查询时余票：有）",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "ret_hk"},
        },
    ]
    messages = [
        {"role": "user", "name": "user_request", "content": "出发地：广东省 / 深圳市\n\n我想去香港，后天出发，就玩一天"},
        tool_call("out_hk", "rail__get-tickets", out_args),
        {"role": "tool", "tool_call_id": "out_hk", "content": json.dumps(out_env, ensure_ascii=False)},
        tool_call("ret_hk", "rail__get-tickets", ret_args),
        {"role": "tool", "tool_call_id": "ret_hk", "content": json.dumps(ret_env, ensure_ascii=False)},
    ]

    coverage = required_transport(Itinerary.model_validate(raw))
    intercity_pairs = {(row.from_name, row.to_name) for row in coverage if row.kind == "intercity"}
    assert intercity_pairs == {("福田站", "香港西九龙站"), ("香港西九龙站", "福田站")}
    arrival_legs = [(row.from_name, row.to_name) for row in coverage if row.kind == "arrival"]
    departure_legs = [(row.from_name, row.to_name) for row in coverage if row.kind == "departure"]
    assert arrival_legs == [("香港西九龙站", "香港海洋公园")]
    assert departure_legs == [("铜锣湾时代广场", "香港西九龙站")]

    finalized, issues = finalize_output(raw, messages)
    assert not any(issue.startswith("rail_fact_unverified:") for issue in issues)
    intercity_rows = [row for row in finalized["transport_coverage"] if row["kind"] == "intercity"]
    assert len(intercity_rows) == 2
    assert all(row["status"] == "verified" for row in intercity_rows)
