"""Walking limits use saved route metres and retain every unmeasured activity."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from agent.itinerary.walking import (
    _rail_station_events,
    build_daily_walking_coverage,
    route_walking_distance_m,
)
from agent.schemas import Itinerary
from agent.tools_local.control import ITINERARY_SCHEMA


@pytest.fixture
def walking_fixture():
    path = Path(__file__).resolve().parents[1] / "fixtures/amap_walking_routes_v14.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("index,metres", [(0, 644), (1, 1568), (2, 621), (3, 861)])
def test_saved_route_walking_metres(walking_fixture, index, metres):
    data = walking_fixture["routes"][index]["result"]["data"]
    assert route_walking_distance_m(data, route_index=0) == metres


def test_walking_distance_uses_selected_candidate_not_minimum(walking_fixture):
    data = walking_fixture["routes"][0]["result"]["data"]
    assert route_walking_distance_m(data, route_index=0) == 644
    assert route_walking_distance_m(data, route_index=1) == 1506
    assert route_walking_distance_m(data, route_index=2) is None
    assert route_walking_distance_m(data, route_index=-1) is None


@pytest.mark.parametrize("value", [None, "", "bad", -1, True, float("nan"), float("inf")])
def test_invalid_walking_distance_is_unknown(value):
    data = {"mode": "transit", "routes": [{"distance_m": "3807", "walking_distance_m": value}]}
    assert route_walking_distance_m(data, route_index=0) is None


def test_bus_total_distance_never_substitutes_for_missing_walk():
    data = {"mode": "transit", "routes": [{"distance_m": "3807", "segments": []}]}
    assert route_walking_distance_m(data, route_index=0) is None


@pytest.mark.parametrize("metres", [735, 3999, 4000, 4001])
def test_distance_keeps_raw_metres(metres):
    data = {"mode": "walking", "routes": [{"distance_m": str(metres)}]}
    assert route_walking_distance_m(data, route_index=0) == metres


def _append_test_geocode_evidence(itinerary, messages, *, place_ids=None):
    raw = itinerary.model_dump()
    selected = set(place_ids) if place_ids is not None else None
    source_id_counts = {}
    for place in raw["map_places"]:
        source = place.get("source") or {}
        evidence_id = source.get("evidence_id")
        if (
            source.get("kind") == "tool"
            and source.get("tool") == "data__amap_geocode"
            and isinstance(evidence_id, str)
        ):
            source_id_counts[evidence_id] = source_id_counts.get(evidence_id, 0) + 1
    for place in raw["map_places"]:
        if selected is not None and place["id"] not in selected:
            continue
        city = itinerary.request_summary.destination
        target = place.get("query_name") or place["name"]
        poi_id = place.get("poi_id") or f"poi-{place['id']}"
        place["poi_id"] = poi_id
        digest_source = json.dumps(
            [place["id"], place["name"], target, city, place["geo"]],
            ensure_ascii=False, sort_keys=True,
        )
        original_source = place.get("source") or {}
        original_evidence_id = original_source.get("evidence_id")
        if (
            original_source.get("kind") == "tool"
            and original_source.get("tool") == "data__amap_geocode"
            and isinstance(original_evidence_id, str)
            and source_id_counts.get(original_evidence_id) == 1
        ):
            evidence_id = original_evidence_id
        else:
            evidence_id = "offline-geocode-" + hashlib.sha256(
                digest_source.encode("utf-8")
            ).hexdigest()[:12]
        place["source"] = {
            "kind": "tool", "tool": "data__amap_geocode",
            "evidence_id": evidence_id,
        }
        existing_calls = [
            call for message in messages if message.get("role") == "assistant"
            for call in message.get("tool_calls") or []
            if call.get("id") == evidence_id
        ]
        existing_results = [
            message for message in messages
            if message.get("role") == "tool"
            and message.get("tool_call_id") == evidence_id
        ]
        if existing_calls or existing_results:
            continue
        place_type = "住宿服务" if any(
            word in target for word in ("酒店", "民宿", "住宿", "宾馆")
        ) else "风景名胜区"
        arguments = {"address": target, "city": city}
        candidate = {
            "name": place["name"],
            "location": f'{place["geo"]["lng"]},{place["geo"]["lat"]}',
            "id": poi_id,
            "type": place_type,
            "level": place_type,
            "formatted_address": f"{city}市",
        }
        messages.extend([
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": evidence_id,
                    "function": {
                        "name": "data__amap_geocode",
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }],
            },
            {
                "role": "tool", "tool_call_id": evidence_id,
                "content": json.dumps({
                    "ok": True, "tool": "data__amap_geocode", "data": candidate,
                }, ensure_ascii=False),
            },
        ])
    updated = Itinerary.model_validate(raw)
    itinerary.map_places = updated.map_places
    return itinerary


def _synthetic_single_day_route(walking_metres):
    fixture = json.loads(
        (Path(__file__).resolve().parents[1] / "fixtures/amap_walking_routes_v14.json").read_text(encoding="utf-8")
    )
    raw = deepcopy(fixture["replay_context"]["itinerary"])
    west_lake = next(place for place in raw["map_places"] if place["name"] == "西湖")
    entrance = deepcopy(west_lake)
    entrance.update({
        "id": "synthetic-westlake-entrance",
        "name": "西湖入口",
        "query_name": "西湖入口",
        "geo": {"lng": 120.140001, "lat": 30.250001},
    })
    exit_place = deepcopy(west_lake)
    exit_place.update({
        "id": "synthetic-westlake-exit",
        "name": "西湖出口",
        "query_name": "西湖出口",
        "geo": {"lng": 120.140901, "lat": 30.250901},
    })
    hotel = deepcopy(west_lake)
    hotel.update({
        "id": "synthetic-hotel",
        "name": "西湖酒店",
        "query_name": "西湖酒店",
        "geo": {"lng": 120.139901, "lat": 30.249901},
    })
    raw["map_places"] += [entrance, exit_place, hotel]
    raw["days"] = [{
        "date": "2026-10-27",
        "items": [
            {
                "time_slot": "08:00-09:00", "title": "入住西湖酒店", "kind": "hotel",
                "place_ids": [hotel["id"]], "source": {"kind": "inference"},
            },
            {
                "time_slot": "09:00-18:00", "title": "西湖", "kind": "attraction",
                "source": {"kind": "inference"},
            },
            {
                "time_slot": "20:00-21:00", "title": "返回西湖酒店", "kind": "hotel",
                "place_ids": [hotel["id"]], "source": {"kind": "inference"},
            },
        ],
    }]
    route_rows = [
        ("synthetic-hotel-to-lake", hotel, west_lake, 1),
        ("synthetic-scenic-route", entrance, exit_place, walking_metres - 2),
        ("synthetic-lake-to-hotel", west_lake, hotel, 1),
    ]
    raw["transport"] = [
        {
            "leg_id": call_id, "day_index": 0, "mode": "walking",
            "from_name": start["name"], "to_name": end["name"],
            "from_place_id": start["id"], "to_place_id": end["id"],
            "distance_km": distance / 1000, "duration_min": 1,
            "source": {
                "kind": "tool", "tool": "data__amap_route", "evidence_id": call_id,
                "note": f"查询返回 {distance} 米",
            },
        }
        for call_id, start, end, distance in route_rows
    ]
    raw["transport_coverage"] = []
    calls = []
    messages = []
    for call_id, start, end, distance in route_rows:
        calls.append({
            "id": call_id,
            "function": {
                "name": "data__amap_route",
                "arguments": json.dumps({
                    "origin": f'{start["geo"]["lng"]},{start["geo"]["lat"]}',
                    "destination": f'{end["geo"]["lng"]},{end["geo"]["lat"]}',
                    "mode": "walking", "city": "杭州",
                }),
            },
        })
        messages.append({
            "role": "tool", "tool_call_id": call_id,
            "content": json.dumps({
                "ok": True, "tool": "data__amap_route",
                "data": {"mode": "walking", "routes": [{
                    "distance_m": str(distance), "duration_s": "60",
                }]},
            }),
        })
    messages.insert(0, {"role": "assistant", "tool_calls": calls})
    itinerary = Itinerary.model_validate(raw)
    _append_test_geocode_evidence(itinerary, messages)
    return itinerary, messages


@pytest.mark.parametrize(
    "metres,expected_status",
    [(3999, "within_limit"), (4000, "within_limit"), (4001, "exceeded")],
)
def test_complete_evidence_chain_enforces_exact_4000m_boundary(metres, expected_status):
    itinerary, messages = _synthetic_single_day_route(metres)

    days = build_daily_walking_coverage(itinerary, messages, limit_m=4000)

    assert len(days) == 1
    assert days[0].known_distance_m == metres
    assert days[0].status == expected_status
    assert days[0].missing_segment_ids == []


def _replay(fixture, *, raw=None, messages=None, limit=4000):
    replay = fixture["replay_context"]
    itinerary = Itinerary.model_validate(raw if raw is not None else replay["itinerary"])
    resolved_messages = messages if messages is not None else _messages(fixture, itinerary)
    return build_daily_walking_coverage(
        itinerary, resolved_messages, limit_m=limit,
    )


def _messages(fixture, itinerary=None):
    messages = []
    for route in fixture["routes"]:
        call_id = route["call_id"]
        messages.extend([
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": call_id,
                    "function": {
                        "name": route["tool"],
                        "arguments": json.dumps(route["arguments"], ensure_ascii=False),
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(route["result"], ensure_ascii=False),
            },
        ])
    if itinerary is None:
        itinerary = Itinerary.model_validate(fixture["replay_context"]["itinerary"])
    _append_test_geocode_evidence(itinerary, messages)
    return messages


def test_real_routes_count_bus_walking_once_and_retain_scenic_station_gaps(walking_fixture):
    raw = deepcopy(walking_fixture["replay_context"]["itinerary"])
    raw["transport"].extend([
        {
            "mode": "train", "from_name": "南京南站", "to_name": "杭州东站",
            "source": {"kind": "inference"},
        },
        {
            "mode": "train", "from_name": "杭州东站", "to_name": "南京南站",
            "source": {"kind": "inference"},
        },
    ])
    days = _replay(walking_fixture, raw=raw)
    assert [day.known_distance_m for day in days] == [1568, 2126]
    assert all(day.status == "pending" and day.missing_segment_ids for day in days)
    scopes = {s.scope for day in days for s in day.segments if s.status == "pending"}
    assert {"scenic", "station_internal", "lodging_meal"} <= scopes
    assert all(s.reason for day in days for s in day.segments if s.status == "pending")


def test_revised_itinerary_excludes_unused_map_routes_from_daily_walk(walking_fixture):
    from agent.itinerary.schedule import required_transport

    itinerary = Itinerary.model_validate(deepcopy(walking_fixture["replay_context"]["itinerary"]))
    itinerary.days[1].items.pop()
    itinerary.transport_coverage = required_transport(itinerary)
    messages = _messages(walking_fixture, itinerary)

    day = build_daily_walking_coverage(itinerary, messages, limit_m=1000)[1]

    assert day.known_distance_m == 861
    assert day.status == "pending"
    measured = [segment for segment in day.segments if segment.status == "verified"]
    assert [(segment.from_name, segment.to_name) for segment in measured] == [("西湖", "苏堤")]
    assert any(leg.to_name.endswith("花港观鱼") for leg in itinerary.transport)


def test_copying_same_execution_does_not_double_walk(walking_fixture):
    raw = deepcopy(walking_fixture["replay_context"]["itinerary"])
    for index, leg in enumerate(raw["transport"]):
        leg["leg_id"] = f"saved-execution-{index}"
    raw["transport"] += deepcopy([leg for leg in raw["transport"] if leg.get("day_index") is not None])
    assert [day.known_distance_m for day in _replay(walking_fixture, raw=raw)] == [1568, 2126]


def test_actual_second_execution_counts_even_when_same_route(walking_fixture):
    raw = deepcopy(walking_fixture["replay_context"]["itinerary"])
    leg = deepcopy(next(leg for leg in raw["transport"] if leg["source"].get("evidence_id") == "map_dcaf98b3ecfe"))
    leg["departure_window"] = "2026-10-27 17:00-17:15"
    raw["transport"].append(leg)
    assert _replay(walking_fixture, raw=raw)[1].known_distance_m == 2126 + 861


def test_duplicate_route_queries_for_same_execution_do_not_double_count(walking_fixture):
    raw = deepcopy(walking_fixture["replay_context"]["itinerary"])
    original = next(
        leg for leg in raw["transport"]
        if leg["source"].get("evidence_id") == "map_dcaf98b3ecfe"
    )
    original["leg_id"] = "same-execution"
    duplicate = deepcopy(original)
    duplicate_id = "map_duplicate_same_execution"
    duplicate["source"]["evidence_id"] = duplicate_id
    raw["transport"].append(duplicate)

    messages = _messages(walking_fixture)
    original_call = next(
        call for message in messages for call in message.get("tool_calls", [])
        if call["id"] == "map_dcaf98b3ecfe"
    )
    original_result = next(
        message for message in messages
        if message.get("tool_call_id") == "map_dcaf98b3ecfe"
    )
    duplicate_call = deepcopy(original_call)
    duplicate_call["id"] = duplicate_id
    duplicate_result = deepcopy(original_result)
    duplicate_result["tool_call_id"] = duplicate_id
    messages.append({"role": "assistant", "tool_calls": [duplicate_call]})
    messages.append(duplicate_result)

    days = _replay(walking_fixture, raw=raw, messages=messages)

    assert days[1].known_distance_m == 2126
    assert days[1].status == "pending"
    duplicate_execution_segments = [
        segment for segment in days[1].segments
        if segment.status == "verified"
        and segment.distance_m == 861
        and segment.evidence_id in {"map_dcaf98b3ecfe", duplicate_id}
    ]
    assert len(duplicate_execution_segments) == 1


def test_same_execution_with_verified_place_alias_does_not_double_count():
    itinerary, messages, route_id = _suzhou_station_alias_case()
    raw = itinerary.model_dump()
    original = next(
        leg for leg in raw["transport"]
        if leg["leg_id"] == route_id
    )
    original["from_name"] = "苏州南"
    duplicate = deepcopy(original)
    duplicate_id = "route-suzhou-south-alias"
    duplicate["source"]["evidence_id"] = duplicate_id
    duplicate["from_name"] = "苏州南站"
    raw["transport"].append(duplicate)

    original_id = original["source"]["evidence_id"]
    original_call = next(
        call for message in messages for call in message.get("tool_calls", [])
        if call["id"] == original_id
    )
    original_result = next(
        message for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id") == original_id
    )
    duplicate_call = deepcopy(original_call)
    duplicate_call["id"] = duplicate_id
    duplicate_result = deepcopy(original_result)
    duplicate_result["tool_call_id"] = duplicate_id
    messages.extend([
        {"role": "assistant", "tool_calls": [duplicate_call]},
        duplicate_result,
    ])

    coverage = build_daily_walking_coverage(
        Itinerary.model_validate(raw), messages, limit_m=4000,
    )

    assert coverage[0].known_distance_m == 1000
    same_execution = [
        segment for segment in coverage[0].segments
        if segment.status == "verified"
        and segment.evidence_id in {original_id, duplicate_id}
    ]
    assert len(same_execution) == 1


def test_distinct_leg_ids_with_same_coarse_window_keep_both_executions():
    itinerary, messages = _synthetic_single_day_route(1000)
    raw = itinerary.model_dump()
    original = next(
        leg for leg in raw["transport"]
        if leg["leg_id"] == "synthetic-hotel-to-lake"
    )
    original["leg_id"] = "first-hotel-lake-execution"
    duplicate = deepcopy(original)
    duplicate_id = "route-second-hotel-lake-execution"
    duplicate["leg_id"] = "second-hotel-lake-execution"
    duplicate["source"]["evidence_id"] = duplicate_id
    raw["transport"].append(duplicate)

    original_id = original["source"]["evidence_id"]
    original_call = next(
        call for message in messages for call in message.get("tool_calls", [])
        if call["id"] == original_id
    )
    original_result = next(
        message for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id") == original_id
    )
    duplicate_call = deepcopy(original_call)
    duplicate_call["id"] = duplicate_id
    duplicate_result = deepcopy(original_result)
    duplicate_result["tool_call_id"] = duplicate_id
    messages.extend([
        {"role": "assistant", "tool_calls": [duplicate_call]},
        duplicate_result,
    ])

    coverage = build_daily_walking_coverage(
        Itinerary.model_validate(raw), messages, limit_m=4000,
    )

    assert coverage[0].known_distance_m == 1001


@pytest.mark.parametrize("missing_leg_id", [None, " ", "\t"])
def test_duplicate_queries_without_stable_execution_id_remain_pending(missing_leg_id):
    itinerary, messages = _synthetic_single_day_route(1000)
    raw = itinerary.model_dump()
    original = next(
        leg for leg in raw["transport"]
        if leg["leg_id"] == "synthetic-hotel-to-lake"
    )
    original["leg_id"] = missing_leg_id
    duplicate = deepcopy(original)
    duplicate_id = "route-hotel-lake-without-execution-id"
    duplicate["source"]["evidence_id"] = duplicate_id
    raw["transport"].append(duplicate)
    original_id = original["source"]["evidence_id"]
    original_call = next(
        call for message in messages for call in message.get("tool_calls", [])
        if call["id"] == original_id
    )
    original_result = next(
        message for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id") == original_id
    )
    duplicate_call = deepcopy(original_call)
    duplicate_call["id"] = duplicate_id
    duplicate_result = deepcopy(original_result)
    duplicate_result["tool_call_id"] = duplicate_id
    messages.extend([
        {"role": "assistant", "tool_calls": [duplicate_call]},
        duplicate_result,
    ])

    coverage = build_daily_walking_coverage(
        Itinerary.model_validate(raw), messages, limit_m=4000,
    )

    assert any(
        segment.status == "pending"
        and segment.evidence_id in {original_id, duplicate_id}
        and "执行标识" in (segment.reason or "")
        for segment in coverage[0].segments
    )


@pytest.mark.parametrize("missing_leg_id", [None, " ", "\t"])
def test_repeated_route_without_stable_id_is_pending_even_with_same_evidence(missing_leg_id):
    itinerary, messages = _synthetic_single_day_route(2300)
    raw = itinerary.model_dump()
    original = next(
        leg for leg in raw["transport"]
        if leg["leg_id"] == "synthetic-hotel-to-lake"
    )
    original["leg_id"] = missing_leg_id
    duplicate = deepcopy(original)
    raw["transport"].append(duplicate)

    coverage = build_daily_walking_coverage(
        Itinerary.model_validate(raw), messages, limit_m=4000,
    )

    assert coverage[0].status == "pending"
    assert any(
        segment.status == "pending"
        and segment.evidence_id == original["source"]["evidence_id"]
        and "执行标识" in (segment.reason or "")
        for segment in coverage[0].segments
    )


def test_unstable_execution_group_is_independent_of_later_stable_group():
    itinerary, messages = _synthetic_single_day_route(1000)
    raw = itinerary.model_dump()
    unstable = next(
        leg for leg in raw["transport"]
        if leg["leg_id"] == "synthetic-hotel-to-lake"
    )
    unstable["leg_id"] = None
    raw["transport"].append(deepcopy(unstable))
    stable = next(
        leg for leg in raw["transport"]
        if leg["leg_id"] == "synthetic-scenic-route"
    )
    raw["transport"].append(deepcopy(stable))

    coverage = build_daily_walking_coverage(
        Itinerary.model_validate(raw), messages, limit_m=4000,
    )

    assert any(
        segment.status == "pending"
        and segment.evidence_id == unstable["source"]["evidence_id"]
        and "执行标识" in (segment.reason or "")
        for segment in coverage[0].segments
    )
    assert not any(
        segment.status == "pending"
        and segment.evidence_id == stable["source"]["evidence_id"]
        and "执行标识" in (segment.reason or "")
        for segment in coverage[0].segments
    )


def test_known_excess_remains_exceeded_with_unknown_segments(walking_fixture):
    days = _replay(walking_fixture, limit=2000)
    assert [day.status for day in days] == ["pending", "exceeded"]
    assert days[1].missing_segment_ids


def test_known_excess_is_reported_separately_from_unknown_segments(walking_fixture, sample_itinerary, monkeypatch):
    from agent.itinerary.constraints import _check_walking_limit
    from agent.itinerary.rendering import render_itinerary_answer

    days = _replay(walking_fixture, limit=2000)
    monkeypatch.setattr("agent.itinerary.walking.build_daily_walking_coverage", lambda *args, **kwargs: days)
    itinerary = Itinerary.model_validate(sample_itinerary)
    issues = []
    _check_walking_limit(itinerary, [{"role": "user", "content": "每天步行不超过2公里"}], issues)
    assert any(issue.startswith("constraint_exceeded: walking_limit") for issue in issues)
    assert any(issue.startswith("constraint_unverified: walking_limit") for issue in issues)
    assert itinerary.walking_coverage[1].status == "exceeded"
    assert "步行上限已超出" in render_itinerary_answer(itinerary.model_dump(mode="json"))


@pytest.mark.parametrize("limit,exceeded", [(2125, True), (2126, False), (2127, False)])
def test_exact_limit_uses_raw_metres_without_rounding(walking_fixture, limit, exceeded):
    assert (_replay(walking_fixture, limit=limit)[1].status == "exceeded") is exceeded


@pytest.mark.parametrize("mutation", ["wrong_origin", "wrong_direction", "wrong_mode", "wrong_city", "duplicate_call", "duplicate_result", "failed_result", "wrong_date"])
def test_route_binding_rejects_wrong_or_ambiguous_evidence(walking_fixture, mutation):
    replay = walking_fixture["replay_context"]
    messages = _messages(walking_fixture)
    raw = deepcopy(replay["itinerary"])
    target = "map_dcaf98b3ecfe"
    call_message = next(m for m in messages if any(c["id"] == target for c in m.get("tool_calls", [])))
    call = next(c for c in call_message["tool_calls"] if c["id"] == target)
    result = next(m for m in messages if m.get("tool_call_id") == target)
    args = json.loads(call["function"]["arguments"])
    if mutation == "wrong_origin":
        args["origin"] = "120,30"
    elif mutation == "wrong_direction":
        args["origin"], args["destination"] = args["destination"], args["origin"]
    elif mutation == "wrong_mode":
        args["mode"] = "driving"
    elif mutation == "wrong_city":
        args["city"] = "上海"
    elif mutation == "duplicate_call":
        call_message["tool_calls"].append(deepcopy(call))
    elif mutation == "duplicate_result":
        messages.append(deepcopy(result))
    elif mutation == "failed_result":
        envelope = json.loads(result["content"])
        envelope["ok"] = False
        result["content"] = json.dumps(envelope)
    else:
        raw["days"][1]["items"] = [
            item for item in raw["days"][1]["items"]
            if item.get("kind") != "meal"
        ]
        next(leg for leg in raw["transport"] if leg["source"].get("evidence_id") == target)["departure_window"] = "2026-10-26 12:00"
    call["function"]["arguments"] = json.dumps(args)
    day = _replay(walking_fixture, raw=raw, messages=messages)[1]
    assert day.known_distance_m == 644 + 621
    assert any(s.status == "pending" and s.evidence_id == target for s in day.segments)


def test_two_matching_candidates_cannot_select_one_by_smallest_walk(walking_fixture):
    messages = _messages(walking_fixture)
    result = next(m for m in messages if m.get("tool_call_id") == "map_dcaf98b3ecfe")
    envelope = json.loads(result["content"])
    envelope["data"]["routes"].append(deepcopy(envelope["data"]["routes"][0]))
    result["content"] = json.dumps(envelope)
    assert _replay(walking_fixture, messages=messages)[1].known_distance_m == 644 + 621


def test_missing_evidence_never_counts_model_distance(walking_fixture):
    assert [d.known_distance_m for d in _replay(walking_fixture, messages=[])] == [0, 0]


def test_old_model_claimed_ledger_is_ignored_and_rebuilt(walking_fixture):
    raw = deepcopy(walking_fixture["replay_context"]["itinerary"])
    raw["walking_coverage"] = [{
        "day_index": 0, "date": "2026-10-26", "limit_m": 4000,
        "known_distance_m": 0, "status": "within_limit", "segments": [],
        "missing_segment_ids": [],
    }]

    days = _replay(walking_fixture, raw=raw)

    assert [day.known_distance_m for day in days] == [1568, 2126]
    assert all(day.status == "pending" for day in days)


def test_model_schema_excludes_system_walking_ledger():
    assert "walking_coverage" not in ITINERARY_SCHEMA["properties"]


def _minimal_coverage_itinerary(*, days, places, transport=None):
    raw = json.loads(
        (Path(__file__).resolve().parents[1] / "fixtures/amap_walking_routes_v14.json").read_text(encoding="utf-8")
    )["replay_context"]["itinerary"]
    raw["request_summary"] = {
        "origin": "南京", "destination": "杭州",
        "start_date": days[0]["date"], "end_date": days[-1]["date"],
        "travelers": 1, "preferences": [],
    }
    raw["days"] = days
    raw["map_places"] = places
    raw["transport"] = transport or []
    raw["transport_coverage"] = []
    raw["walking_coverage"] = []
    return Itinerary.model_validate(raw)


def _coverage_place(place_id, name, *, day_indexes, lng):
    return {
        "id": place_id,
        "name": name,
        "query_name": name,
        "geo": {"lng": lng, "lat": 30.25},
        "day_indexes": day_indexes,
        "source": {"kind": "inference"},
    }


def _coverage_item(title, kind, place_id):
    return {
        "time_slot": "09:00-10:00", "title": title, "kind": kind,
        "place_ids": [place_id], "source": {"kind": "inference"},
    }


def _append_verified_walking_route(itinerary, messages, *, leg_id, start, end, metres=100):
    raw = itinerary.model_dump()
    raw["map_places"].extend([start, end])
    evidence_id = f"route-{leg_id}"
    raw["transport"].append({
        "leg_id": leg_id, "day_index": 0, "mode": "walking",
        "from_name": start["name"], "to_name": end["name"],
        "from_place_id": start["id"], "to_place_id": end["id"],
        "distance_km": metres / 1000, "duration_min": 1,
        "source": {
            "kind": "tool", "tool": "data__amap_route",
            "evidence_id": evidence_id, "note": f"步行 {metres} 米",
        },
    })
    itinerary = Itinerary.model_validate(raw)
    arguments = {
        "origin": f'{start["geo"]["lng"]},{start["geo"]["lat"]}',
        "destination": f'{end["geo"]["lng"]},{end["geo"]["lat"]}',
        "mode": "walking", "city": itinerary.request_summary.destination,
    }
    messages.extend([
        {
            "role": "assistant",
            "tool_calls": [{
                "id": evidence_id,
                "function": {
                    "name": "data__amap_route",
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }],
        },
        {
            "role": "tool", "tool_call_id": evidence_id,
            "content": json.dumps({
                "ok": True, "tool": "data__amap_route",
                "data": {"mode": "walking", "routes": [{
                    "distance_m": str(metres), "duration_s": "60",
                }]},
            }),
        },
    ])
    _append_test_geocode_evidence(
        itinerary, messages, place_ids={start["id"], end["id"]},
    )
    return itinerary


def test_located_lodging_requires_route_to_next_days_first_activity():
    itinerary = _minimal_coverage_itinerary(
        days=[
            {"date": "2026-10-26", "items": [
                _coverage_item("入住湖滨酒店", "hotel", "hotel"),
            ]},
            {"date": "2026-10-27", "items": [
                _coverage_item("早餐休息点", "rest", "morning"),
            ]},
        ],
        places=[
            _coverage_place("hotel", "湖滨酒店", day_indexes=[0], lng=120.14),
            _coverage_place("morning", "早餐休息点", day_indexes=[1], lng=120.15),
        ],
    )

    messages = []
    _append_test_geocode_evidence(itinerary, messages)
    coverage = build_daily_walking_coverage(itinerary, messages, limit_m=4000)

    assert any(
        segment.status == "pending"
        and segment.scope == "transfer"
        and segment.from_name == "湖滨酒店"
        and segment.to_name == "早餐休息点"
        for segment in coverage[1].segments
    )
    assert coverage[1].status == "pending"


def test_latest_lodging_request_overrides_earlier_no_stay():
    itinerary = _minimal_coverage_itinerary(
        days=[
            {"date": "2026-10-26", "items": [
                _coverage_item("首日休息点", "rest", "first"),
            ]},
            {"date": "2026-10-27", "items": [
                _coverage_item("次日休息点", "rest", "second"),
            ]},
        ],
        places=[
            _coverage_place("first", "首日休息点", day_indexes=[0], lng=120.14),
            _coverage_place("second", "次日休息点", day_indexes=[1], lng=120.15),
        ],
    )
    messages = [
        {"role": "user", "content": "两天行程，不住宿。"},
        {"role": "user", "content": "更正，需要住一晚酒店。"},
    ]

    coverage = build_daily_walking_coverage(itinerary, messages, limit_m=4000)

    assert any(
        segment.status == "pending"
        and segment.scope == "lodging_meal"
        and "住宿地点未定位" in (segment.reason or "")
        for segment in coverage[0].segments
    )


def test_single_shopping_place_without_internal_route_is_pending():
    itinerary = _minimal_coverage_itinerary(
        days=[{
            "date": "2026-10-26",
            "items": [_coverage_item("湖滨银泰", "shopping", "mall")],
        }],
        places=[_coverage_place("mall", "湖滨银泰", day_indexes=[0], lng=120.14)],
    )

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)

    assert coverage[0].status == "pending"
    assert any(
        segment.status == "pending" and segment.scope == "scenic"
        and segment.from_name == "湖滨银泰"
        for segment in coverage[0].segments
    )


def test_return_departure_station_is_only_the_last_route_node():
    itinerary = _minimal_coverage_itinerary(
        days=[{
            "date": "2026-10-26",
            "items": [_coverage_item("首日休息点", "rest", "morning")],
        }],
        places=[
            _coverage_place("morning", "首日休息点", day_indexes=[0], lng=120.14),
            _coverage_place("hangzhou-east", "杭州东站", day_indexes=[0], lng=120.21),
        ],
        transport=[{
            "leg_id": "return-rail", "day_index": 0, "mode": "rail",
            "from_name": "杭州东站", "to_name": "南京南站",
            "source": {"kind": "inference"},
        }],
    )

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)

    assert not any(
        segment.scope == "transfer"
        and segment.from_name == "杭州东站"
        and segment.to_name == "首日休息点"
        for segment in coverage[0].segments
    )


def test_externalized_amap_route_ref_restores_selected_walking_distance(
    walking_fixture, monkeypatch,
):
    messages = _messages(walking_fixture)
    target = "map_dcaf98b3ecfe"
    result = next(
        message for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id") == target
    )
    envelope = json.loads(result["content"])
    original_data = deepcopy(envelope["data"])
    envelope["data"] = {"summary": "路线结果已外置"}
    envelope["meta"] = {"ref": "artifact://artifacts/data_amap_route_deadbeef.txt"}
    result["content"] = json.dumps(envelope, ensure_ascii=False)

    from agent.itinerary import evidence

    monkeypatch.setattr(
        evidence, "_amap_artifact",
        lambda reference: json.dumps(original_data, ensure_ascii=False)
        if reference == envelope["meta"]["ref"] else None,
    )

    coverage = _replay(walking_fixture, messages=messages)

    restored = next(
        segment for segment in coverage[1].segments
        if segment.evidence_id == target
    )
    assert restored.status == "verified"
    assert restored.distance_m == 861


@pytest.mark.parametrize(
    "meta",
    [None, {"ref": "artifact://artifacts/../private.txt"}, "invalid-meta"],
)
def test_missing_or_invalid_external_route_ref_remains_pending(
    walking_fixture, meta,
):
    messages = _messages(walking_fixture)
    target = "map_dcaf98b3ecfe"
    result = next(
        message for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id") == target
    )
    envelope = json.loads(result["content"])
    envelope["data"] = {"summary": "路线结果已外置"}
    if meta is None:
        envelope.pop("meta", None)
    else:
        envelope["meta"] = meta
    result["content"] = json.dumps(envelope, ensure_ascii=False)

    coverage = _replay(walking_fixture, messages=messages)

    pending = next(
        segment for segment in coverage[1].segments
        if segment.evidence_id == target
    )
    assert pending.status == "pending"
    assert pending.distance_m is None


def _suzhou_station_alias_case(*, duplicate_alias=False):
    station = _coverage_place("suzhou-south", "苏州南站", day_indexes=[0], lng=120.5)
    station["query_name"] = "苏州南"
    garden = _coverage_place("garden", "拙政园", day_indexes=[0], lng=120.6)
    places = [station, garden]
    if duplicate_alias:
        duplicate = _coverage_place("ambiguous-alias", "苏州南站", day_indexes=[0], lng=120.51)
        duplicate["query_name"] = "苏州南站"
        places.append(duplicate)
    route_id = "suzhou-south-route"
    rail_id = "suzhou-arrival-rail"
    itinerary = _minimal_coverage_itinerary(
        days=[{
            "date": "2026-10-26",
            "items": [_coverage_item("拙政园", "attraction", "garden")],
        }],
        places=places,
        transport=[
            {
                "leg_id": "arrival", "day_index": 0,
                "departure_window": "2026-10-26 09:00-09:40", "mode": "rail",
                "from_name": "南京南站", "to_name": "苏州南",
                "duration_min": 40, "fare_cny": 21,
                "summary": "G100 二等座",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": rail_id},
            },
            {
                "leg_id": route_id, "day_index": 0, "mode": "transit",
                "from_name": "苏州南站", "to_name": "拙政园",
                "from_place_id": "suzhou-south", "to_place_id": "garden",
                "distance_km": 5.0, "duration_min": 20,
                "source": {
                    "kind": "tool", "tool": "data__amap_route",
                    "evidence_id": route_id, "note": "步行 1000 米",
                },
            },
        ],
    )
    itinerary.request_summary.destination = "苏州"
    messages = [
        {
            "role": "assistant",
            "tool_calls": [{
                "id": rail_id,
                "function": {
                    "name": "rail__get-tickets",
                    "arguments": json.dumps({
                        "fromStation": "南京南站", "toStation": "苏州南",
                        "date": "2026-10-26",
                    }),
                },
            }],
        },
        {
            "role": "tool", "tool_call_id": rail_id,
            "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets",
                "data": [{
                    "start_train_code": "G100", "start_date": "2026-10-26",
                    "from_station": "南京南站", "to_station": "苏州南站",
                    "start_time": "09:00", "arrive_time": "09:40", "lishi": "0:40",
                    "prices": [{"seat_name": "二等座", "price": 21}],
                }],
            }),
        },
        {
            "role": "assistant",
            "tool_calls": [{
                "id": route_id,
                "function": {
                    "name": "data__amap_route",
                    "arguments": json.dumps({
                        "origin": "120.5,30.25", "destination": "120.6,30.25",
                        "mode": "transit", "city": "苏州",
                    }),
                },
            }],
        },
        {
            "role": "tool", "tool_call_id": route_id,
            "content": json.dumps({
                "ok": True, "tool": "data__amap_route",
                "data": {"mode": "transit", "routes": [{
                    "distance_m": "5000", "walking_distance_m": "1000",
                    "duration_s": "1200",
                }]},
            }),
        },
    ]
    _append_test_geocode_evidence(itinerary, messages)
    return itinerary, messages, route_id


def test_suzhou_station_alias_matches_route_only_through_unique_map_place_id():
    itinerary, messages, route_id = _suzhou_station_alias_case()

    coverage = build_daily_walking_coverage(itinerary, messages, limit_m=4000)

    matched = next(
        segment for segment in coverage[0].segments
        if segment.evidence_id == route_id
    )
    assert matched.status == "verified"
    assert matched.from_name == "苏州南"
    assert matched.to_name == "拙政园"
    assert matched.distance_m == 1000


@pytest.mark.parametrize("missing_leg_id", [None, " ", "\t"])
def test_blank_rail_leg_id_does_not_collapse_repeated_station_events(missing_leg_id):
    itinerary, messages, _route_id = _suzhou_station_alias_case()
    raw = itinerary.model_dump()
    raw["transport"][0]["leg_id"] = missing_leg_id
    raw["transport"].append(deepcopy(raw["transport"][0]))
    duplicated = Itinerary.model_validate(raw)

    events = _rail_station_events(duplicated, messages)

    assert len(events) == 4
    assert len({event.execution_id for event in events}) == 2


def test_overlapping_origin_and_destination_prefixes_keep_rail_direction_unknown():
    itinerary, messages, _route_id = _suzhou_station_alias_case()
    raw = itinerary.model_dump()
    raw["request_summary"]["origin"] = "苏州"
    raw["request_summary"]["destination"] = "苏州南"
    rail = raw["transport"][0]
    rail["from_name"] = "苏州南北站"
    rail["to_name"] = "苏州南站"
    rail_call = next(
        call for message in messages for call in message.get("tool_calls", [])
        if call.get("id") == "suzhou-arrival-rail"
    )
    rail_arguments = json.loads(rail_call["function"]["arguments"])
    rail_arguments.update({"fromStation": "苏州南北站", "toStation": "苏州南站"})
    rail_call["function"]["arguments"] = json.dumps(rail_arguments, ensure_ascii=False)
    rail_result = next(
        message for message in messages
        if message.get("role") == "tool"
        and message.get("tool_call_id") == "suzhou-arrival-rail"
    )
    envelope = json.loads(rail_result["content"])
    envelope["data"][0].update({
        "from_station": "苏州南北站", "to_station": "苏州南站",
    })
    rail_result["content"] = json.dumps(envelope, ensure_ascii=False)

    events = _rail_station_events(Itinerary.model_validate(raw), messages)

    assert len(events) == 2
    assert {event.direction for event in events} == {"unknown"}


def test_rail_boundary_requires_one_successfully_bound_result():
    itinerary, messages, _route_id = _suzhou_station_alias_case()

    verified = build_daily_walking_coverage(itinerary, messages, limit_m=4000)[0]
    assert not any(
        segment.from_name == "每日出发点" and "起点" in (segment.reason or "")
        for segment in verified.segments
    )

    rail_result = next(
        message for message in messages
        if message.get("tool_call_id") == "suzhou-arrival-rail"
    )
    messages.append(deepcopy(rail_result))
    unverified = build_daily_walking_coverage(itinerary, messages, limit_m=4000)[0]

    assert any(
        segment.status == "pending"
        and segment.from_name == "每日出发点"
        and "每日步行起点" in (segment.reason or "")
        for segment in unverified.segments
    )


def test_unknown_rail_direction_keeps_station_to_daily_route_gap_even_if_station_walk_is_verified():
    itinerary, messages, _route_id = _suzhou_station_alias_case()
    raw = itinerary.model_dump()
    hotel = _coverage_place("hotel", "同一住宿", day_indexes=[0], lng=120.4)
    raw["days"] = [{
        "date": "2026-10-26",
        "items": [
            _coverage_item("入住同一住宿", "hotel", "hotel"),
            _coverage_item("返回同一住宿", "hotel", "hotel"),
        ],
    }]
    raw["map_places"] = [hotel]
    raw["transport"] = [raw["transport"][0]]
    raw["transport"][0]["from_name"] = "上海虹桥站"
    raw["transport"][0]["to_name"] = "广州南站"
    itinerary = Itinerary.model_validate(raw)
    itinerary.request_summary.origin = "南京"
    itinerary.request_summary.destination = "苏州"
    _append_test_geocode_evidence(itinerary, messages)

    rail_call = next(
        call for message in messages for call in message.get("tool_calls", [])
        if call["id"] == "suzhou-arrival-rail"
    )
    rail_call["function"]["arguments"] = json.dumps({
        "fromStation": "上海虹桥站", "toStation": "广州南站",
        "date": "2026-10-26",
    }, ensure_ascii=False)
    rail_result = next(
        message for message in messages
        if message.get("tool_call_id") == "suzhou-arrival-rail"
    )
    envelope = json.loads(rail_result["content"])
    envelope["data"][0].update({
        "from_station": "上海虹桥站", "to_station": "广州南站",
    })
    rail_result["content"] = json.dumps(envelope, ensure_ascii=False)

    gate = _coverage_place(
        "hongqiao-gate", "上海虹桥站检票口", day_indexes=[0], lng=121.32,
    )
    platform = _coverage_place(
        "hongqiao-platform", "上海虹桥站站台", day_indexes=[0], lng=121.321,
    )
    itinerary = _append_verified_walking_route(
        itinerary, messages, leg_id="hongqiao-internal",
        start=gate, end=platform,
    )

    coverage = build_daily_walking_coverage(itinerary, messages, limit_m=4000)[0]

    assert any(
        segment.status == "verified"
        and segment.scope == "station_internal"
        and segment.from_name == "上海虹桥站"
        for segment in coverage.segments
    )
    assert any(
        segment.status == "pending"
        and segment.scope == "transfer"
        and segment.from_name == "上海虹桥站"
        and "接驳" in (segment.reason or "")
        for segment in coverage.segments
    )
    assert coverage.status == "pending"


def test_unknown_rail_direction_places_cross_midnight_destination_station_on_arrival_day():
    itinerary, messages, _route_id = _suzhou_station_alias_case()
    raw = itinerary.model_dump()
    raw["days"] = [
        {
            "date": "2026-10-26",
            "items": [_coverage_item("拙政园", "attraction", "garden")],
        },
        {"date": "2026-10-27", "items": []},
    ]
    raw["transport"] = [raw["transport"][0]]
    raw["transport"][0].update({
        "departure_window": "2026-10-26 23:40-00:10",
        "from_name": "上海虹桥站",
        "to_name": "广州南站",
    })
    rail_call = next(
        call for message in messages for call in message.get("tool_calls", [])
        if call.get("id") == "suzhou-arrival-rail"
    )
    rail_call["function"]["arguments"] = json.dumps({
        "fromStation": "上海虹桥站", "toStation": "广州南站",
        "date": "2026-10-26",
    }, ensure_ascii=False)
    rail_result = next(
        message for message in messages
        if message.get("role") == "tool"
        and message.get("tool_call_id") == "suzhou-arrival-rail"
    )
    envelope = json.loads(rail_result["content"])
    envelope["data"][0].update({
        "from_station": "上海虹桥站", "to_station": "广州南站",
        "start_date": "2026-10-26", "start_time": "23:40",
        "arrive_time": "00:10", "arrive_date": "2026-10-27",
    })
    rail_result["content"] = json.dumps(envelope, ensure_ascii=False)
    itinerary = Itinerary.model_validate(raw)

    events = _rail_station_events(itinerary, messages)
    arrival_events = [
        event for event in events
        if event.station == "广州南站" and event.direction == "unknown"
    ]
    assert len(arrival_events) == 1
    assert itinerary.days[arrival_events[0].day_index].date == "2026-10-27"

    arrival_coverage = build_daily_walking_coverage(
        itinerary, messages, limit_m=4000,
    )[1]
    assert arrival_coverage.status == "pending"
    assert any(
        segment.status == "pending"
        and segment.scope == "transfer"
        and segment.from_name == "广州南站"
        and "接驳" in (segment.reason or "")
        for segment in arrival_coverage.segments
    )


@pytest.mark.parametrize(
    ("from_name", "to_name", "arrival_station"),
    [
        ("南京南站", "", "铁路车站（站名缺失）"),
        ("", "广州南站", "广州南站"),
    ],
)
def test_cross_midnight_rail_with_missing_station_keeps_arrival_day_pending(
    from_name, to_name, arrival_station,
):
    itinerary, messages, _route_id = _suzhou_station_alias_case()
    raw = itinerary.model_dump()
    raw["days"] = [
        {
            "date": "2026-10-26",
            "items": [_coverage_item("拙政园", "attraction", "garden")],
        },
        {"date": "2026-10-27", "items": []},
    ]
    raw["transport"] = [raw["transport"][0]]
    raw["transport"][0].update({
        "departure_window": "2026-10-26 23:40-00:10",
        "from_name": from_name,
        "to_name": to_name,
    })
    itinerary = Itinerary.model_validate(raw)

    events = _rail_station_events(itinerary, messages)

    assert any(
        itinerary.days[event.day_index].date == "2026-10-27"
        and event.station == arrival_station
        and not event.verified
        for event in events
    )
    arrival_coverage = build_daily_walking_coverage(
        itinerary, messages, limit_m=4000,
    )[1]
    assert arrival_coverage.status == "pending"
    assert any(
        segment.status == "pending"
        and segment.scope == "station_internal"
        and segment.from_name == arrival_station
        for segment in arrival_coverage.segments
    )


@pytest.mark.parametrize(
    ("arrival_date", "crosses_midnight", "expected_date"),
    [
        ("2026-10-26", True, "2026-10-27"),
        ("2026-10-25", True, "2026-10-27"),
        ("2026-10-28", True, "2026-10-26"),
        (None, True, "2026-10-27"),
        ("2026-10-27", False, "2026-10-27"),
        ("2026-10-26", False, "2026-10-26"),
    ],
)
def test_rail_arrival_day_rejects_conflicting_dates_before_matching_trip_day(
    arrival_date, crosses_midnight, expected_date,
):
    from agent.itinerary.walking import _rail_arrival_event_days

    itinerary, _messages, _route_id = _suzhou_station_alias_case()
    raw = itinerary.model_dump()
    raw["days"] = [
        {"date": day, "items": []}
        for day in ("2026-10-25", "2026-10-26", "2026-10-27")
    ]
    itinerary = Itinerary.model_validate(raw)
    candidate = {"arrive_date": arrival_date} if arrival_date is not None else None

    event_days = _rail_arrival_event_days(
        itinerary, "2026-10-26", [1], candidate, crosses_midnight,
    )

    assert [itinerary.days[index].date for index in event_days] == [expected_date]


def test_rail_with_missing_station_name_keeps_a_pending_connection():
    hotel = _coverage_place("hotel", "同一住宿", day_indexes=[0], lng=120.4)
    itinerary = _minimal_coverage_itinerary(
        days=[{
            "date": "2026-10-26",
            "items": [
                _coverage_item("入住同一住宿", "hotel", "hotel"),
                _coverage_item("返回同一住宿", "hotel", "hotel"),
            ],
        }],
        places=[hotel],
        transport=[{
            "leg_id": "missing-station", "day_index": 0, "mode": "rail",
            "from_name": "南京南站", "to_name": "",
            "source": {"kind": "inference"},
        }],
    )

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)[0]

    assert any(
        segment.status == "pending"
        and segment.from_name == "铁路车站（站名缺失）"
        and segment.scope == "station_internal"
        for segment in coverage.segments
    )
    assert any(
        segment.status == "pending"
        and segment.scope == "transfer"
        and "站名缺失" in (segment.reason or "")
        for segment in coverage.segments
    )


def test_unbound_map_places_cannot_make_a_looked_up_route_verified():
    itinerary, messages = _synthetic_single_day_route(1000)
    raw = itinerary.model_dump()
    for place in raw["map_places"]:
        place["source"] = {"kind": "inference"}
    messages = [
        message for message in messages
        if message.get("role") != "assistant"
        or not any(
            call.get("function", {}).get("name") == "data__amap_geocode"
            for call in message.get("tool_calls") or []
        )
    ]
    messages = [
        message for message in messages
        if message.get("role") != "tool"
        or json.loads(message.get("content") or "{}").get("tool") != "data__amap_geocode"
    ]

    coverage = build_daily_walking_coverage(
        Itinerary.model_validate(raw), messages, limit_m=4000,
    )

    assert coverage[0].status == "pending"
    assert any(
        segment.status == "pending"
        and segment.scope == "place_location"
        and segment.from_name == "西湖"
        for segment in coverage[0].segments
    )


def test_foreign_city_geocode_cannot_bind_same_named_route_place():
    itinerary, messages = _synthetic_single_day_route(1000)
    west_lake = next(place for place in itinerary.map_places if place.name == "西湖")
    evidence_id = west_lake.source.evidence_id
    call = next(
        call for message in messages for call in message.get("tool_calls", [])
        if call.get("id") == evidence_id
    )
    arguments = json.loads(call["function"]["arguments"])
    arguments["city"] = "上海"
    call["function"]["arguments"] = json.dumps(arguments, ensure_ascii=False)
    result = next(
        message for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id") == evidence_id
    )
    envelope = json.loads(result["content"])
    envelope["data"]["formatted_address"] = "上海市"
    result["content"] = json.dumps(envelope, ensure_ascii=False)

    coverage = build_daily_walking_coverage(itinerary, messages, limit_m=4000)

    assert coverage[0].status == "pending"
    assert any(
        segment.status == "pending"
        and segment.scope == "place_location"
        and segment.from_name == "西湖"
        for segment in coverage[0].segments
    )
    assert not any(
        segment.status == "verified"
        and segment.evidence_id in {
            "synthetic-hotel-to-lake", "synthetic-lake-to-hotel",
        }
        for segment in coverage[0].segments
    )


def test_ambiguous_suzhou_station_alias_does_not_merge_route_node_by_name():
    itinerary, messages, route_id = _suzhou_station_alias_case(duplicate_alias=True)
    route = next(leg for leg in itinerary.transport if leg.leg_id == route_id)
    route.from_place_id = None
    route.from_name = "苏州南站"

    coverage = build_daily_walking_coverage(itinerary, messages, limit_m=4000)

    assert any(
        segment.status == "pending" and segment.scope == "transfer"
        and segment.from_name == "苏州南站" and segment.to_name == "拙政园"
        for segment in coverage[0].segments
    )


def test_meal_titles_with_activity_kind_remain_unlocated_ledger_nodes():
    itinerary = _minimal_coverage_itinerary(
        days=[{
            "date": "2026-10-26",
            "items": [
                _coverage_item("早餐", "activity", "missing-breakfast"),
                _coverage_item("午餐", "activity", "missing-lunch"),
            ],
        }],
        places=[],
    )

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)

    meal_gaps = [
        segment for segment in coverage[0].segments
        if segment.scope == "lodging_meal" and segment.status == "pending"
    ]
    assert {segment.from_name for segment in meal_gaps} == {"早餐", "午餐"}
    assert any(
        segment.scope == "transfer" and segment.status == "pending"
        and segment.from_name == "早餐" and segment.to_name == "午餐"
        for segment in coverage[0].segments
    )


def test_scenic_and_station_internal_walk_remain_pending_without_route_evidence():
    itinerary = _minimal_coverage_itinerary(
        days=[{
            "date": "2026-10-26",
            "items": [_coverage_item("拙政园", "attraction", "garden")],
        }],
        places=[_coverage_place("garden", "拙政园", day_indexes=[0], lng=120.6)],
        transport=[{
            "leg_id": "arrival", "day_index": 0, "mode": "rail",
            "from_name": "南京南站", "to_name": "苏州南站",
            "source": {"kind": "inference"},
        }],
    )
    itinerary.request_summary.destination = "苏州"

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)

    pending_scopes = {
        segment.scope for segment in coverage[0].segments
        if segment.status == "pending"
    }
    assert "scenic" in pending_scopes
    assert "station_internal" in pending_scopes


def test_generic_activity_without_resolved_place_stays_in_walking_ledger():
    itinerary = _minimal_coverage_itinerary(
        days=[{
            "date": "2026-10-26",
            "items": [{
                "time_slot": "14:00-16:00", "title": "演出", "kind": "activity",
                "place_ids": [], "source": {"kind": "inference"},
            }],
        }],
        places=[],
    )

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)

    assert coverage[0].status == "pending"
    assert any(
        segment.status == "pending"
        and segment.scope == "place_location"
        and segment.from_name == "演出"
        for segment in coverage[0].segments
    )


def test_outbound_and_return_rail_endpoints_include_both_station_walks():
    itinerary = _minimal_coverage_itinerary(
        days=[{
            "date": "2026-10-26",
            "items": [_coverage_item("西湖", "attraction", "west-lake")],
        }],
        places=[_coverage_place("west-lake", "西湖", day_indexes=[0], lng=120.14)],
        transport=[
            {
                "leg_id": "outbound", "day_index": 0, "mode": "rail",
                "from_name": "南京南站", "to_name": "杭州东站",
                "source": {"kind": "inference"},
            },
            {
                "leg_id": "return", "day_index": 0, "mode": "rail",
                "from_name": "杭州东站", "to_name": "南京南站",
                "source": {"kind": "inference"},
            },
        ],
    )

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)

    station_gaps = {
        segment.from_name
        for segment in coverage[0].segments
        if segment.scope == "station_internal" and segment.status == "pending"
    }
    assert station_gaps == {"南京南站", "杭州东站"}
    assert not any(
        segment.scope == "transfer"
        and {segment.from_name, segment.to_name} == {"南京南站", "杭州东站"}
        for segment in coverage[0].segments
    )


def test_unknown_daily_start_and_end_are_pending():
    itinerary = _minimal_coverage_itinerary(
        days=[{
            "date": "2026-10-26",
            "items": [_coverage_item("西湖", "attraction", "west-lake")],
        }],
        places=[_coverage_place("west-lake", "西湖", day_indexes=[0], lng=120.14)],
    )

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)

    boundaries = [
        segment for segment in coverage[0].segments
        if segment.scope == "transfer" and "每日" in (segment.reason or "")
    ]
    assert len(boundaries) == 2
    assert {segment.status for segment in boundaries} == {"pending"}
    assert coverage[0].status == "pending"


def test_unverified_rail_cannot_anchor_the_daily_start():
    itinerary = _minimal_coverage_itinerary(
        days=[{
            "date": "2026-10-26",
            "items": [_coverage_item("西湖", "attraction", "west-lake")],
        }],
        places=[_coverage_place("west-lake", "西湖", day_indexes=[0], lng=120.14)],
        transport=[{
            "leg_id": "unverified-outbound", "day_index": 0,
            "departure_window": "2026-10-26 08:00-10:00", "mode": "rail",
            "from_name": "南京南站", "to_name": "杭州东站",
            "source": {"kind": "inference"},
        }],
    )
    itinerary.request_summary.origin = "南京"
    itinerary.request_summary.destination = "杭州"

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)

    assert any(
        segment.status == "pending"
        and segment.from_name == "每日出发点"
        and "起点" in (segment.reason or "")
        for segment in coverage[0].segments
    )


def test_conflicting_rail_date_keeps_station_gaps_pending_on_affected_days():
    itinerary = _minimal_coverage_itinerary(
        days=[
            {"date": "2026-10-26", "items": [_coverage_item("西湖", "attraction", "lake-1")]},
            {"date": "2026-10-27", "items": [_coverage_item("灵隐寺", "attraction", "lake-2")]},
        ],
        places=[
            _coverage_place("lake-1", "西湖", day_indexes=[0], lng=120.14),
            _coverage_place("lake-2", "灵隐寺", day_indexes=[1], lng=120.15),
        ],
        transport=[{
            "leg_id": "date-conflict", "day_index": 0,
            "departure_window": "2026-10-27 08:00-10:00", "mode": "rail",
            "from_name": "南京南站", "to_name": "杭州东站",
            "source": {"kind": "inference"},
        }],
    )
    itinerary.request_summary.origin = "南京"
    itinerary.request_summary.destination = "杭州"

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)

    for day in coverage:
        assert any(
            segment.status == "pending"
            and segment.scope == "station_internal"
            and segment.from_name == "杭州东站"
            for segment in day.segments
        )


def test_undated_multiday_rail_does_not_default_station_walk_to_last_day():
    itinerary = _minimal_coverage_itinerary(
        days=[
            {"date": "2026-10-26", "items": [_coverage_item("西湖", "attraction", "lake-1")]},
            {"date": "2026-10-27", "items": [_coverage_item("灵隐寺", "attraction", "lake-2")]},
        ],
        places=[
            _coverage_place("lake-1", "西湖", day_indexes=[0], lng=120.14),
            _coverage_place("lake-2", "灵隐寺", day_indexes=[1], lng=120.15),
        ],
        transport=[{
            "leg_id": "undated-return", "mode": "rail",
            "from_name": "杭州东站", "to_name": "南京南站",
            "source": {"kind": "inference"},
        }],
    )
    itinerary.request_summary.origin = "南京"
    itinerary.request_summary.destination = "杭州"

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)

    for day in coverage:
        assert any(
            segment.status == "pending"
            and segment.scope == "station_internal"
            and segment.from_name == "杭州东站"
            for segment in day.segments
        )


def _dated_rail_call_case():
    """Sanitized v84 shape: undated rail fact plus one dated saved result."""
    rail_id = "saved-rail-evidence"
    itinerary = _minimal_coverage_itinerary(
        days=[
            {"date": "2026-10-26", "items": [_coverage_item("西湖", "attraction", "lake-1")]},
            {"date": "2026-10-27", "items": [_coverage_item("灵隐寺", "attraction", "lake-2")]},
        ],
        places=[
            _coverage_place("lake-1", "西湖", day_indexes=[0], lng=120.14),
            _coverage_place("lake-2", "灵隐寺", day_indexes=[1], lng=120.15),
        ],
        transport=[{
            "leg_id": "saved-undated-outbound", "mode": "rail",
            "from_name": "南京南站", "to_name": "杭州东站",
            "departure_window": "09:00-09:40", "duration_min": 40,
            "fare_cny": 21, "summary": "G100次二等座，票价21元/人。",
            "source": {
                "kind": "tool", "tool": "rail__get-tickets",
                "evidence_id": rail_id,
            },
        }],
    )
    messages = [
        {
            "role": "assistant",
            "tool_calls": [{
                "id": rail_id,
                "function": {
                    "name": "rail__get-tickets",
                    "arguments": json.dumps({
                        "fromStation": "南京南站", "toStation": "杭州东站",
                        "date": "2026-10-26",
                    }),
                },
            }],
        },
        {
            "role": "tool", "tool_call_id": rail_id,
            "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets",
                "data": [{
                    "start_train_code": "G100", "start_date": "2026-10-26",
                    "from_station": "南京南站", "to_station": "杭州东站",
                    "start_time": "09:00", "arrive_time": "09:40",
                    "lishi": "00:40",
                    "prices": [{"seat_name": "二等座", "price": 21}],
                }],
            }),
        },
    ]
    return itinerary, messages


def test_unique_successful_rail_call_date_assigns_undated_fact_to_one_trip_day():
    itinerary, messages = _dated_rail_call_case()

    coverage = build_daily_walking_coverage(itinerary, messages, limit_m=4000)

    first_day_station_gaps = [
        segment for segment in coverage[0].segments
        if segment.scope == "station_internal"
    ]
    assert {segment.from_name for segment in first_day_station_gaps} == {
        "南京南站", "杭州东站",
    }
    assert all(segment.status == "pending" for segment in first_day_station_gaps)
    assert not any(
        segment.scope == "station_internal"
        for segment in coverage[1].segments
    )


@pytest.mark.parametrize(
    "invalid_case",
    [
        "duplicate_call",
        "duplicate_result",
        "failed_result",
        "ambiguous_date",
        "conflicting_day_index",
        "conflicting_window",
    ],
)
def test_rail_call_date_is_not_used_when_duplicate_failed_ambiguous_or_conflicting(
    invalid_case,
):
    itinerary, messages = _dated_rail_call_case()

    if invalid_case == "duplicate_call":
        messages.append(deepcopy(messages[0]))
    elif invalid_case == "duplicate_result":
        messages.append(deepcopy(messages[1]))
    elif invalid_case == "failed_result":
        envelope = json.loads(messages[1]["content"])
        envelope["ok"] = False
        messages[1]["content"] = json.dumps(envelope)
    elif invalid_case == "ambiguous_date":
        itinerary.days[1].date = itinerary.days[0].date
    elif invalid_case == "conflicting_day_index":
        itinerary.transport[0].day_index = 1
    elif invalid_case == "conflicting_window":
        itinerary.transport[0].departure_window = "2026-10-27 09:00-09:40"

    coverage = build_daily_walking_coverage(itinerary, messages, limit_m=4000)

    for day in coverage:
        station_gaps = [
            segment for segment in day.segments
            if segment.scope == "station_internal"
        ]
        assert {segment.from_name for segment in station_gaps} == {
            "南京南站", "杭州东站",
        }
        assert all(segment.status == "pending" for segment in station_gaps)


def _city_scoped_jinshan_rail_case(*, returning=False, query_from=None):
    rail_id = "city-scoped-rail"
    if returning:
        travel_date = "2026-10-27"
        from_name, to_name = "杭州东站", "金山北站"
        query_from, query_to = query_from or "杭州", "上海"
        train_code, start_time, arrive_time, duration, fare = "G7338", "20:25", "21:07", 42, 52
    else:
        travel_date = "2026-10-26"
        from_name, to_name = "金山北站", "杭州东站"
        query_from, query_to = query_from or "上海", "杭州"
        train_code, start_time, arrive_time, duration, fare = "G1509", "08:52", "09:31", 39, 61

    itinerary = _minimal_coverage_itinerary(
        days=[
            {"date": "2026-10-26", "items": [_coverage_item("西湖", "attraction", "lake-1")]},
            {"date": "2026-10-27", "items": [_coverage_item("孤山", "attraction", "lake-2")]},
        ],
        places=[
            _coverage_place("lake-1", "西湖", day_indexes=[0], lng=120.14),
            _coverage_place("lake-2", "孤山", day_indexes=[1], lng=120.15),
        ],
        transport=[{
            "leg_id": "city-scoped-leg", "mode": "rail",
            "from_name": from_name, "to_name": to_name,
            "departure_window": f"{start_time}-{arrive_time}",
            "duration_min": duration, "fare_cny": fare,
            "summary": f"{train_code}次二等座，{start_time}-{arrive_time}，{fare}元/人。",
            "source": {
                "kind": "tool", "tool": "rail__get-tickets",
                "evidence_id": rail_id,
            },
        }],
    )
    itinerary.request_summary.origin = "上海"
    itinerary.request_summary.destination = "杭州"
    messages = [
        {
            "role": "assistant",
            "tool_calls": [{
                "id": rail_id,
                "function": {
                    "name": "rail__get-tickets",
                    "arguments": json.dumps({
                        "fromStation": query_from, "toStation": query_to,
                        "date": travel_date,
                    }, ensure_ascii=False),
                },
            }],
        },
        {
            "role": "tool", "tool_call_id": rail_id,
            "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets",
                "data": [{
                    "start_train_code": train_code, "start_date": travel_date,
                    "from_station": from_name.removesuffix("站"),
                    "to_station": to_name.removesuffix("站"),
                    "start_time": start_time, "arrive_time": arrive_time,
                    "arrive_date": travel_date,
                    "lishi": f"{duration // 60:02}:{duration % 60:02}",
                    "prices": [{"seat_name": "二等座", "price": fare, "num": "有"}],
                }],
            }, ensure_ascii=False),
        },
    ]
    return itinerary, messages


@pytest.mark.parametrize(
    "returning,expected_roles",
    [
        (False, {"金山北站": ("departure", "start"), "杭州东站": ("arrival", "before")}),
        (True, {"杭州东站": ("departure", "after"), "金山北站": ("arrival", "end")}),
    ],
)
def test_unique_city_scoped_rail_candidate_establishes_station_direction(
    returning, expected_roles,
):
    from agent.itinerary.walking import _rail_station_events

    itinerary, messages = _city_scoped_jinshan_rail_case(returning=returning)

    events = _rail_station_events(itinerary, messages)

    selected = [event for event in events if event.day_index == (1 if returning else 0)]
    assert len(selected) == 2
    for station, (direction, position_or_boundary) in expected_roles.items():
        event = next(event for event in selected if event.station == station)
        assert event.direction == direction
        assert event.verified is True
        assert (event.position or event.boundary) == position_or_boundary


def test_city_scoped_rail_candidate_does_not_assign_station_direction_for_wrong_city_query():
    from agent.itinerary.walking import _rail_station_events

    itinerary, messages = _city_scoped_jinshan_rail_case(query_from="北京")

    events = _rail_station_events(itinerary, messages)

    assert len(events) == 2
    assert all(event.direction == "unknown" for event in events)
    assert all(event.verified is False for event in events)


def _city_scoped_rail_case(
    *,
    direction="outbound",
    query_from=None,
    query_to=None,
    failed=False,
    duplicate_call=False,
    duplicate_result=False,
    candidate_overrides=None,
):
    """Sanitized replay shape for a city query returning an exact station pair."""
    rail_id = "city-scoped-rail-evidence"
    if direction == "outbound":
        from_name, to_name = "金山北站", "杭州东站"
        train, start, arrive = "G1509", "08:00", "09:00"
        call_from, call_to = "上海", "杭州"
    else:
        from_name, to_name = "杭州东站", "金山北站"
        train, start, arrive = "G1510", "18:00", "19:00"
        call_from, call_to = "杭州", "上海"
    call_from = query_from or call_from
    call_to = query_to or call_to
    itinerary = _minimal_coverage_itinerary(
        days=[
            {"date": "2026-10-26", "items": [_coverage_item("西湖", "attraction", "lake-1")]},
            {"date": "2026-10-27", "items": [_coverage_item("灵隐寺", "attraction", "lake-2")]},
        ],
        places=[
            _coverage_place("lake-1", "西湖", day_indexes=[0], lng=120.14),
            _coverage_place("lake-2", "灵隐寺", day_indexes=[1], lng=120.15),
        ],
        transport=[{
            "leg_id": "city-scoped-selected-rail", "mode": "rail",
            "from_name": from_name, "to_name": to_name,
            "departure_window": f"{start}-{arrive}", "duration_min": 60,
            "fare_cny": 99,
            "summary": f"{train}次二等座，票价99元/人。",
            "source": {
                "kind": "tool", "tool": "rail__get-tickets",
                "evidence_id": rail_id,
            },
        }],
    )
    itinerary.request_summary.origin = "上海"
    itinerary.request_summary.destination = "杭州"
    candidate = {
        "start_train_code": train, "start_date": "2026-10-26",
        "from_station": from_name, "to_station": to_name,
        "start_time": start, "arrive_time": arrive, "lishi": "01:00",
        "prices": [{"seat_name": "二等座", "price": 99}],
    }
    candidate.update(candidate_overrides or {})
    messages = [
        {
            "role": "assistant",
            "tool_calls": [{
                "id": rail_id,
                "function": {
                    "name": "rail__get-tickets",
                    "arguments": json.dumps({
                        "fromStation": call_from, "toStation": call_to,
                        "date": "2026-10-26",
                    }),
                },
            }],
        },
        {
            "role": "tool", "tool_call_id": rail_id,
            "content": json.dumps({
                "ok": not failed, "tool": "rail__get-tickets",
                "data": [candidate],
            }),
        },
    ]
    if duplicate_call:
        messages.append(deepcopy(messages[0]))
    if duplicate_result:
        messages.append(deepcopy(messages[1]))
    return itinerary, messages


@pytest.mark.parametrize(
    ("direction", "expected_events"),
    [
        (
            "outbound",
            {
                ("金山北站", "departure", None, "start"),
                ("杭州东站", "arrival", "before", None),
            },
        ),
        (
            "return",
            {
                ("杭州东站", "departure", "after", None),
                ("金山北站", "arrival", None, "end"),
            },
        ),
    ],
)
def test_exact_candidate_allows_unique_city_scope_to_resolve_aliased_station_direction(
    direction, expected_events,
):
    itinerary, messages = _city_scoped_rail_case(direction=direction)

    events = _rail_station_events(itinerary, messages)

    assert {
        (event.station, event.direction, event.position, event.boundary)
        for event in events
    } == expected_events
    assert all(event.verified for event in events)
    assert {event.day_index for event in events} == {0}


@pytest.mark.parametrize(
    ("case", "overrides"),
    [
        ("unrelated_city_scope", {"query_from": "苏州", "query_to": "杭州"}),
        ("reverse_scope_conflicts_with_selected_station_pair", {
            "direction": "outbound", "query_from": "杭州", "query_to": "上海",
        }),
        ("duplicate_call", {"duplicate_call": True}),
        ("duplicate_result", {"duplicate_result": True}),
        ("failed_result", {"failed": True}),
        ("candidate_mismatch", {
            "candidate_overrides": {"prices": [{"seat_name": "二等座", "price": 100}]},
        }),
    ],
)
def test_invalid_city_scope_or_candidate_keeps_aliased_station_direction_pending(
    case, overrides,
):
    itinerary, messages = _city_scoped_rail_case(**overrides)

    events = _rail_station_events(itinerary, messages)

    assert events
    assert all(not event.verified for event in events), case
    assert all(event.direction == "unknown" for event in events), case


def test_cross_midnight_rail_arrival_station_is_pending_on_following_day():
    itinerary = _minimal_coverage_itinerary(
        days=[
            {"date": "2026-10-26", "items": [_coverage_item("出发前休息", "rest", "before")]},
            {"date": "2026-10-27", "items": [_coverage_item("西湖", "attraction", "lake")]},
        ],
        places=[
            _coverage_place("before", "出发前休息", day_indexes=[0], lng=120.14),
            _coverage_place("lake", "西湖", day_indexes=[1], lng=120.15),
        ],
        transport=[{
            "leg_id": "overnight-outbound", "day_index": 0,
            "departure_window": "2026-10-26 23:40-00:30", "mode": "rail",
            "from_name": "南京南站", "to_name": "杭州东站",
            "source": {"kind": "inference"},
        }],
    )
    itinerary.request_summary.origin = "南京"
    itinerary.request_summary.destination = "杭州"

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)

    assert any(
        segment.status == "pending"
        and segment.scope == "station_internal"
        and segment.from_name == "杭州东站"
        for segment in coverage[1].segments
    )


@pytest.mark.parametrize(
    "arrive_date,expected_date_conflict",
    [("2026-10-27", False), ("2026-10-26", True)],
)
def test_bound_cross_midnight_arrival_date_places_station_event_on_evidence_date(
    arrive_date, expected_date_conflict,
):
    itinerary, messages, _route_id = _suzhou_station_alias_case()
    raw = itinerary.model_dump()
    raw["days"].append({
        "date": "2026-10-27",
        "items": [_coverage_item("次日休息点", "rest", "next-day-rest")],
    })
    raw["map_places"].append(
        _coverage_place("next-day-rest", "次日休息点", day_indexes=[1], lng=120.7)
    )
    raw["transport"][0]["departure_window"] = "2026-10-26 23:30-2026-10-27 00:10"
    itinerary = Itinerary.model_validate(raw)
    rail_result = next(
        message for message in messages
        if message.get("tool_call_id") == "suzhou-arrival-rail"
    )
    envelope = json.loads(rail_result["content"])
    envelope["data"][0].update({
        "start_time": "23:30", "arrive_time": "00:10",
        "arrive_date": arrive_date,
    })
    rail_result["content"] = json.dumps(envelope, ensure_ascii=False)

    coverage = build_daily_walking_coverage(itinerary, messages, limit_m=4000)

    assert not any(
        segment.status == "pending" and segment.scope == "station_internal"
        and segment.from_name == "苏州南" for segment in coverage[0].segments
    )
    assert any(
        segment.status == "pending" and segment.scope == "station_internal"
        and segment.from_name == "苏州南" for segment in coverage[1].segments
    )
    arrival_gap = next(
        segment for segment in coverage[1].segments
        if segment.status == "pending"
        and segment.scope == "station_internal"
        and segment.from_name == "苏州南"
    )
    if expected_date_conflict:
        assert "日期格式无效或与时间不一致" in (arrival_gap.reason or "")
    else:
        assert "日期格式无效或与时间不一致" not in (arrival_gap.reason or "")


def test_intermediate_rail_route_step_station_is_not_omitted():
    itinerary = _minimal_coverage_itinerary(
        days=[{
            "date": "2026-10-26",
            "items": [_coverage_item("拙政园", "attraction", "garden")],
        }],
        places=[_coverage_place("garden", "拙政园", day_indexes=[0], lng=120.6)],
        transport=[{
            "leg_id": "multimodal", "day_index": 0, "mode": "transit",
            "from_name": "上海", "to_name": "苏州",
            "source": {"kind": "inference"},
            "route_steps": [{
                "time_window": "2026-10-26 09:00-10:00", "mode": "rail",
                "from_name": "上海虹桥站", "to_name": "苏州南站",
                "route_name": "G100", "instruction": "乘坐 G100 二等座",
                "source": {"kind": "inference"},
            }],
        }],
    )
    itinerary.request_summary.origin = "上海"
    itinerary.request_summary.destination = "苏州"

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)

    assert any(
        segment.status == "pending"
        and segment.scope == "station_internal"
        and "虹桥" in segment.from_name
        for segment in coverage[0].segments
    )


def test_repeated_same_station_rail_executions_keep_separate_station_gaps():
    itinerary = _minimal_coverage_itinerary(
        days=[{
            "date": "2026-10-26",
            "items": [_coverage_item("西湖", "attraction", "lake")],
        }],
        places=[_coverage_place("lake", "西湖", day_indexes=[0], lng=120.14)],
        transport=[
            {
                "leg_id": "first-rail", "day_index": 0,
                "departure_window": "2026-10-26 08:00-10:00", "mode": "rail",
                "from_name": "南京南站", "to_name": "杭州东站",
                "source": {"kind": "inference"},
            },
            {
                "leg_id": "second-rail", "day_index": 0,
                "departure_window": "2026-10-26 12:00-14:00", "mode": "rail",
                "from_name": "南京南站", "to_name": "杭州东站",
                "source": {"kind": "inference"},
            },
        ],
    )
    itinerary.request_summary.origin = "南京"
    itinerary.request_summary.destination = "杭州"

    coverage = build_daily_walking_coverage(itinerary, [], limit_m=4000)[0]

    station_gaps = [
        segment for segment in coverage.segments
        if segment.status == "pending"
        and segment.scope == "station_internal"
        and segment.from_name == "杭州东站"
    ]
    assert len(station_gaps) == 2
    assert station_gaps[0].id != station_gaps[1].id


def _append_place_evidence_with_city(
    messages: list[dict],
    place: dict,
    *,
    city: str,
) -> dict:
    evidence_id = place["source"]["evidence_id"]
    target = place.get("query_name") or place["name"]
    messages.append({
        "role": "assistant",
        "tool_calls": [{
            "id": evidence_id,
            "type": "function",
            "function": {
                "name": "data__amap_geocode",
                "arguments": json.dumps({"address": target, "city": city}, ensure_ascii=False),
            },
        }],
    })
    messages.append({
        "role": "tool",
        "tool_call_id": evidence_id,
        "content": json.dumps({
            "ok": True,
            "tool": "data__amap_geocode",
            "data": [{
                "id": place["poi_id"],
                "name": place["name"],
                "location": f'{place["geo"]["lng"]},{place["geo"]["lat"]}',
                "city": city,
            }],
        }, ensure_ascii=False),
    })
    return place


@pytest.mark.parametrize(
    ("route_city", "to_city"),
    [("杭州", "苏州"), ("苏州", "杭州"), ("南京", "苏州")],
)
def test_multi_city_rejects_wrong_city_route_call_and_wrong_city_endpoint(
    route_city: str,
    to_city: str,
):
    query = "2026-10-26至2026-10-27，从上海出发先去苏州玩1天，再去杭州玩1天，每天步行不超过4公里。"
    zzy = {
        "id": "sz-zzy",
        "name": "拙政园",
        "query_name": "拙政园",
        "poi_id": "POI_ZZY",
        "geo": {"lng": 120.629, "lat": 31.324},
        "day_indexes": [0],
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-zzy"},
    }
    second = {
        "id": "second-place",
        "name": "平江路",
        "query_name": "平江路",
        "poi_id": "POI_SECOND",
        "geo": {"lng": 120.631, "lat": 31.318},
        "day_indexes": [0],
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-second"},
    }
    west_lake = {
        "id": "hz-west",
        "name": "西湖",
        "query_name": "西湖",
        "poi_id": "POI_WL",
        "geo": {"lng": 120.148, "lat": 30.242},
        "day_indexes": [1],
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-wl"},
    }
    messages: list[dict] = [{"role": "user", "name": "user_request", "content": query}]
    _append_place_evidence_with_city(messages, zzy, city="苏州")
    _append_place_evidence_with_city(messages, second, city=to_city)
    _append_place_evidence_with_city(messages, west_lake, city="杭州")

    itinerary = _minimal_coverage_itinerary(
        days=[
            {
                "date": "2026-10-26",
                "items": [
                    _coverage_item("拙政园", "attraction", "sz-zzy"),
                    _coverage_item("平江路", "attraction", "second-place"),
                ],
            },
            {
                "date": "2026-10-27",
                "items": [_coverage_item("西湖", "attraction", "hz-west")],
            },
        ],
        places=[zzy, second, west_lake],
        transport=[{
            "leg_id": "bad-city-route",
            "day_index": 0,
            "mode": "walking",
            "from_name": "拙政园",
            "to_name": "平江路",
            "from_place_id": "sz-zzy",
            "to_place_id": "second-place",
            "distance_km": 0.9,
            "duration_min": 12,
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route-bad-city"},
        }],
    )
    itinerary.request_summary.origin = "上海"
    itinerary.request_summary.destination = "杭州"
    messages.append({
        "role": "assistant",
        "tool_calls": [{
            "id": "route-bad-city",
            "type": "function",
            "function": {
                "name": "data__amap_route",
                "arguments": json.dumps({
                    "origin": "120.629,31.324",
                    "destination": "120.631,31.318",
                    "mode": "walking",
                    "city": route_city,
                }, ensure_ascii=False),
            },
        }],
    })
    messages.append({
        "role": "tool",
        "tool_call_id": "route-bad-city",
        "content": json.dumps({
            "ok": True,
            "tool": "data__amap_route",
            "data": {"mode": "walking", "routes": [{"distance_m": "900"}]},
        }, ensure_ascii=False),
    })

    covs = build_daily_walking_coverage(itinerary, messages, limit_m=4000)
    assert covs[0].known_distance_m == 0
    assert any(
        seg.status == "pending"
        and seg.evidence_id == "route-bad-city"
        and seg.reason == "路线查询城市与行程目的地不一致"
        for seg in covs[0].segments
    )


def test_multi_city_rejects_unplanned_rail_city_pair():
    query = "2026-10-26至2026-10-27，从上海出发先去苏州玩1天，再去杭州玩1天，每天步行不超过4公里。"
    zzy = {
        "id": "sz-zzy",
        "name": "拙政园",
        "query_name": "拙政园",
        "poi_id": "POI_ZZY",
        "geo": {"lng": 120.629, "lat": 31.324},
        "day_indexes": [0],
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-zzy"},
    }
    west_lake = {
        "id": "hz-west",
        "name": "西湖",
        "query_name": "西湖",
        "poi_id": "POI_WL",
        "geo": {"lng": 120.148, "lat": 30.242},
        "day_indexes": [1],
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-wl"},
    }
    messages: list[dict] = [{"role": "user", "name": "user_request", "content": query}]
    _append_place_evidence_with_city(messages, zzy, city="苏州")
    _append_place_evidence_with_city(messages, west_lake, city="杭州")
    messages.append({
        "role": "assistant",
        "tool_calls": [{
            "id": "rail-bogus",
            "type": "function",
            "function": {
                "name": "rail__get-tickets",
                "arguments": json.dumps({"date": "2026-10-26", "fromStation": "北京", "toStation": "成都"}, ensure_ascii=False),
            },
        }],
    })
    messages.append({
        "role": "tool",
        "tool_call_id": "rail-bogus",
        "content": json.dumps({
            "ok": True,
            "tool": "rail__get-tickets",
            "data": [{
                "start_train_code": "G89",
                "start_date": "2026-10-26",
                "from_station": "北京南站",
                "to_station": "成都东站",
                "start_time": "08:00",
                "arrive_time": "14:00",
                "lishi": "06:00",
                "prices": [{"seat_name": "二等座", "price": 778}],
            }],
        }, ensure_ascii=False),
    })

    itinerary = _minimal_coverage_itinerary(
        days=[
            {"date": "2026-10-26", "items": [_coverage_item("拙政园", "attraction", "sz-zzy")]},
            {"date": "2026-10-27", "items": [_coverage_item("西湖", "attraction", "hz-west")]},
        ],
        places=[zzy, west_lake],
        transport=[{
            "leg_id": "bogus-rail",
            "day_index": 0,
            "departure_window": "08:00-14:00",
            "duration_min": 360,
            "fare_cny": 778,
            "mode": "rail",
            "from_name": "北京南站",
            "to_name": "成都东站",
            "summary": "G89次二等座，票价778元/人。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-bogus"},
        }],
    )
    itinerary.request_summary.origin = "上海"
    itinerary.request_summary.destination = "杭州"

    covs = build_daily_walking_coverage(itinerary, messages, limit_m=4000)
    assert any(
        seg.status == "pending"
        and seg.reason == "铁路端点无法映射到当前行程起终城市，车站与当日路线的接驳待核验"
        for seg in covs[0].segments
    )
