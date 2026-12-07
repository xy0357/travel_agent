"""Regressions for implicit roundtrip rail budgets, FlyAI provenance, and FlyAI hotel search."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import pytest

from agent.integrations.hotels import populate_flyai_hotel_search, select_hotel
from agent.itinerary.assembler import SightPlanContext, _pick_flyai_hotel_reference
from agent.itinerary.budget_provenance import _explain_budget_sources
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.rail_preparation import (
    _effective_roundtrip_for_rail_budget,
    _reconcile_roundtrip_rail_budget,
    _roundtrip_requested,
)
from agent.schemas import Itinerary


def _provenance_by_item(advisories: list[dict], item: str) -> dict:
    return next(
        advisory
        for advisory in advisories
        if advisory.get("code") == "budget_line_provenance" and advisory.get("item") == item
    )


def _chengdu_implicit_roundtrip_fixture() -> tuple[dict, list[dict]]:
    raw = {
        "answer": "",
        "request_summary": {
            "origin": "深圳市",
            "destination": "成都",
            "start_date": "2026-11-30",
            "end_date": "2026-12-02",
            "travelers": 1,
            "preferences": [],
            "room_count": None,
        },
        "days": [
            {
                "date": "2026-11-30",
                "items": [
                    {
                        "title": "成都武侯祠博物馆",
                        "kind": "attraction",
                        "time_slot": "16:00-17:30",
                        "duration_min": 90,
                        "place_ids": ["place-wuhou"],
                        "source": {"kind": "inference"},
                    }
                ],
            },
            {
                "date": "2026-12-01",
                "items": [
                    {
                        "title": "春熙路",
                        "kind": "attraction",
                        "time_slot": "10:00-12:00",
                        "duration_min": 120,
                        "place_ids": ["place-chunxi"],
                        "source": {"kind": "inference"},
                    }
                ],
            },
            {
                "date": "2026-12-02",
                "items": [
                    {
                        "title": "宽窄巷子",
                        "kind": "attraction",
                        "time_slot": "10:00-12:00",
                        "duration_min": 120,
                        "source": {"kind": "inference"},
                    }
                ],
            },
        ],
        "map_places": [
            {
                "id": "place-wuhou",
                "name": "成都武侯祠博物馆",
                "geo": {"lng": 104.047992, "lat": 30.646168},
                "coordinate_system": "GCJ-02",
                "day_indexes": [0],
                "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-1"},
            },
            {
                "id": "place-chunxi",
                "name": "春熙路",
                "geo": {"lng": 104.078021, "lat": 30.656609},
                "coordinate_system": "GCJ-02",
                "day_indexes": [1],
                "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-2"},
            },
        ],
        "transport": [
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "深圳北站",
                "to_name": "成都东站",
                "day_index": 0,
                "departure_window": "07:03-14:46",
                "duration_min": 463,
                "fare_cny": 770.5,
                "summary": "G2942次，2026-11-30，07:03-14:46，二等座 ¥770.5（查询时余票：有）",
                "source": {
                    "kind": "tool",
                    "tool": "rail__get-tickets",
                    "evidence_id": "rail-out",
                    "note": "城市范围查询 深圳市→成都",
                },
            },
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "成都东站",
                "to_name": "深圳北站",
                "day_index": 2,
                "departure_window": "15:09-22:59",
                "duration_min": 470,
                "fare_cny": 770.5,
                "summary": "G2941次，2026-12-02，15:09-22:59，二等座 ¥770.5（查询时余票：有）",
                "source": {
                    "kind": "tool",
                    "tool": "rail__get-tickets",
                    "evidence_id": "rail-ret",
                },
            },
        ],
        "budget_estimate": {
            "total_cny": 2437.0,
            "breakdown": [
                {
                    "item": "往返高铁二等座",
                    "amount_cny": 1541.0,
                    "unit_price_cny": 1541.0,
                    "quantity": 1.0,
                    "unit": "人",
                    "basis": "2026-11-30 深圳北站→成都东站 G2942 二等座 770.5元/人；2026-12-02 成都东站→深圳北站 G2941 二等座 770.5元/人",
                },
                {
                    "item": "住宿参考（2晚）",
                    "amount_cny": 236.0,
                    "unit_price_cny": 118.0,
                    "quantity": 2.0,
                    "unit": "间夜",
                    "product_id": "flyai:91519116",
                    "basis": "飞猪 FlyAI 参考报价：春熙里（春熙路太古里店）（近春熙路步行街）¥118/间夜×1间×2晚；税费与实时房态以预订页为准",
                },
                {
                    "item": "餐饮估算",
                    "amount_cny": 360.0,
                    "unit_price_cny": 360.0,
                    "quantity": 1.0,
                    "unit": "人",
                    "basis": "3日餐饮规划估算",
                },
                {
                    "item": "景点门票估算",
                    "amount_cny": 300.0,
                    "unit_price_cny": 300.0,
                    "quantity": 1.0,
                    "unit": "人",
                    "basis": "3日门票规划估算",
                },
            ],
        },
        "unconfirmed": [],
    }
    messages = [
        {"role": "user", "content": "出发地：广东省 / 深圳市\n\n下周一出发，1个人想去成都玩3天"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "rail-out",
                    "function": {
                        "name": "rail__get-tickets",
                        "arguments": json.dumps(
                            {"fromStation": "深圳市", "toStation": "成都", "date": "2026-11-30"},
                            ensure_ascii=False,
                        ),
                    },
                },
                {
                    "id": "rail-ret",
                    "function": {
                        "name": "rail__get-tickets",
                        "arguments": json.dumps(
                            {"fromStation": "成都", "toStation": "深圳市", "date": "2026-12-02"},
                            ensure_ascii=False,
                        ),
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "rail-out",
            "content": json.dumps(
                {
                    "ok": True,
                    "tool": "rail__get-tickets",
                    "data": [
                        {
                            "start_date": "2026-11-30",
                            "start_train_code": "G2942",
                            "from_station": "深圳北",
                            "to_station": "成都东",
                            "start_time": "07:03",
                            "arrive_time": "14:46",
                            "lishi": "07:43",
                            "prices": [{"seat_name": "二等座", "price": 770.5, "num": "有"}],
                        }
                    ],
                },
                ensure_ascii=False,
            ),
        },
        {
            "role": "tool",
            "tool_call_id": "rail-ret",
            "content": json.dumps(
                {
                    "ok": True,
                    "tool": "rail__get-tickets",
                    "data": [
                        {
                            "start_date": "2026-12-02",
                            "start_train_code": "G2941",
                            "from_station": "成都东",
                            "to_station": "深圳北",
                            "start_time": "15:09",
                            "arrive_time": "22:59",
                            "lishi": "07:50",
                            "prices": [{"seat_name": "二等座", "price": 770.5, "num": "有"}],
                        }
                    ],
                },
                ensure_ascii=False,
            ),
        },
        {
            "role": "tool",
            "tool_call_id": "flyai-hotels-cd",
            "content": json.dumps(
                {
                    "ok": True,
                    "tool": "data__flyai_hotels",
                    "meta": {"fetched_at": (datetime.now(UTC) - timedelta(minutes=5)).isoformat()},
                    "data": {
                        "destination": "成都",
                        "check_in_date": "2026-11-30",
                        "check_out_date": "2026-12-02",
                        "hotels": [
                            {
                                "id": "88859301",
                                "name": "都江堰丽麦酒店",
                                "star": "经济型",
                                "address": "四川省成都市都江堰市灌口街道北街43号",
                                "nearby_poi": "近都江堰景区",
                                "price_cny": 88.0,
                                "check_in_date": "2026-11-30",
                                "check_out_date": "2026-12-02",
                                "geo": {"lng": 103.620815, "lat": 31.000651},
                                "url": "https://example.test/dujiangyan",  # public-scan: synthetic-fixture
                            },
                            {
                                "id": "91519116",
                                "name": "春熙里（春熙路太古里店）",
                                "star": "经济型",
                                "address": "成都市锦江区联升巷18号",
                                "nearby_poi": "近春熙路步行街",
                                "price_cny": 118.0,
                                "check_in_date": "2026-11-30",
                                "check_out_date": "2026-12-02",
                                "geo": {"lng": 104.078182, "lat": 30.654526},
                                "url": "https://example.test/chunxili",  # public-scan: synthetic-fixture
                            },
                            {
                                "id": "90373015",
                                "name": "一起旅行酒店公寓(春熙路地铁太古里店)",
                                "star": "舒适型",
                                "address": "成都市锦江区东大街21号",
                                "nearby_poi": "近春熙路步行街",
                                "price_cny": 106.0,
                                "check_in_date": "2026-11-30",
                                "check_out_date": "2026-12-02",
                                "geo": {"lng": 104.079391, "lat": 30.652646},
                                "url": "https://example.test/yiqilvxing",  # public-scan: synthetic-fixture
                            },
                        ],
                    },
                },
                ensure_ascii=False,
            ),
        },
    ]
    return raw, messages


def test_chengdu_implicit_roundtrip_rail_reconciles_and_verifies_provenance():
    raw, messages = _chengdu_implicit_roundtrip_fixture()
    itinerary = Itinerary.model_validate(raw)

    assert _roundtrip_requested(messages, itinerary) is False
    assert _effective_roundtrip_for_rail_budget(itinerary, messages) is True
    assert _reconcile_roundtrip_rail_budget(itinerary, messages) is True

    finalized, _issues = finalize_output(raw, messages)
    rail_proof = _provenance_by_item(finalized["advisories"], "往返高铁二等座")
    assert rail_proof["status"] == "verified"
    assert {src["evidence_id"] for src in rail_proof["sources"]} == {"rail-out", "rail-ret"}
    assert "770.5+770.5" in rail_proof["calculation"]
    assert not any(note.startswith("铁路预算待确认：") for note in finalized["unconfirmed"])


def test_implicit_roundtrip_rail_respects_explicit_one_way_and_missing_return():
    raw, messages = _chengdu_implicit_roundtrip_fixture()

    one_way_msgs = [*messages, {"role": "user", "content": "改成单程，不安排返程。"}]
    itinerary_one_way = Itinerary.model_validate(raw)
    assert _effective_roundtrip_for_rail_budget(itinerary_one_way, one_way_msgs) is False
    assert _reconcile_roundtrip_rail_budget(itinerary_one_way, one_way_msgs) is False

    missing_ret_raw = deepcopy(raw)
    missing_ret_raw["transport"].pop()
    itinerary_missing = Itinerary.model_validate(missing_ret_raw)
    assert _effective_roundtrip_for_rail_budget(itinerary_missing, messages) is False
    assert _reconcile_roundtrip_rail_budget(itinerary_missing, messages) is False


def _lhasa_flight_fixture() -> tuple[Itinerary, list[dict]]:
    raw = {
        "answer": "",
        "request_summary": {
            "origin": "深圳市",
            "destination": "拉萨",
            "start_date": "2026-11-29",
            "end_date": "2026-12-02",
            "travelers": 2,
            "preferences": [],
        },
        "days": [
            {"date": "2026-11-29", "items": []},
            {"date": "2026-11-30", "items": []},
            {"date": "2026-12-01", "items": []},
            {"date": "2026-12-02", "items": []},
        ],
        "transport": [
            {
                "status": "verified",
                "mode": "flight",
                "from_name": "深圳宝安T3",
                "to_name": "拉萨贡嘎T3",
                "day_index": 0,
                "departure_window": "08:00-12:30",
                "duration_min": 270,
                "fare_cny": 1280.0,
                "summary": "2026-11-29 深圳宝安T3→拉萨贡嘎T3 中国国航 CA4402 直达 08:00-12:30",
                "source": {
                    "kind": "tool",
                    "tool": "data__flyai_flights",
                    "evidence_id": "flt-out",
                },
            },
            {
                "status": "verified",
                "mode": "flight",
                "from_name": "拉萨贡嘎T3",
                "to_name": "深圳宝安T3",
                "day_index": 3,
                "departure_window": "14:00-18:15",
                "duration_min": 255,
                "fare_cny": 1350.0,
                "summary": "2026-12-02 拉萨贡嘎T3→深圳宝安T3 中国国航 CA4401 直达 14:00-18:15",
                "source": {
                    "kind": "tool",
                    "tool": "data__flyai_flights",
                    "evidence_id": "flt-ret",
                },
            },
        ],
        "budget_estimate": {
            "total_cny": 5260.0,
            "breakdown": [
                {
                    "item": "往返机票（参考）",
                    "amount_cny": 5260.0,
                    "unit_price_cny": 2630.0,
                    "quantity": 2.0,
                    "unit": "人",
                    "basis": "飞猪 FlyAI 实时参考报价",
                }
            ],
        },
    }
    messages = [
        {"role": "user", "content": "出发地：广东省 / 深圳市\n\n目的地：拉萨。行期：2026-11-29至2026-12-02。4天。2人。"},
        {
            "role": "tool",
            "tool_call_id": "flt-out",
            "content": json.dumps(
                {
                    "ok": True,
                    "tool": "data__flyai_flights",
                    "meta": {"fetched_at": "2026-11-27T06:45:00+00:00"},
                    "data": {
                        "origin": "深圳",
                        "destination": "拉萨",
                        "dep_date": "2026-11-29",
                        "flights": [
                            {
                                "flight_no": "CA4402",
                                "airline": "中国国航",
                                "dep_time": "08:00",
                                "arr_time": "12:30",
                                "price_cny": 1280.0,
                                "url": "https://example.test/ca4402",  # public-scan: synthetic-fixture
                            }
                        ],
                    },
                },
                ensure_ascii=False,
            ),
        },
        {
            "role": "tool",
            "tool_call_id": "flt-ret",
            "content": json.dumps(
                {
                    "ok": True,
                    "tool": "data__flyai_flights",
                    "meta": {"fetched_at": "2026-11-27T06:45:05+00:00"},
                    "data": {
                        "origin": "拉萨",
                        "destination": "深圳",
                        "dep_date": "2026-12-02",
                        "flights": [
                            {
                                "flight_no": "CA4401",
                                "airline": "中国国航",
                                "dep_time": "14:00",
                                "arr_time": "18:15",
                                "price_cny": 1350.0,
                                "url": "https://example.test/ca4401",  # public-scan: synthetic-fixture
                            }
                        ],
                    },
                },
                ensure_ascii=False,
            ),
        },
    ]
    return Itinerary.model_validate(raw), messages


def test_flyai_roundtrip_flight_budget_provenance_verified_and_child_downgraded():
    itinerary, messages = _lhasa_flight_fixture()
    _explain_budget_sources(itinerary, messages)

    proof = _provenance_by_item(itinerary.advisories, "往返机票（参考）")
    assert proof["status"] == "verified"
    assert [s["tool"] for s in proof["sources"]] == ["data__flyai_flights", "data__flyai_flights"]
    assert {s["evidence_id"] for s in proof["sources"]} == {"flt-out", "flt-ret"}
    assert "(1280+1350)元/人×2人=5260元" in proof["calculation"]
    assert "CA4402" in proof["message"] and "CA4401" in proof["message"]

    child_itinerary, child_msgs = _lhasa_flight_fixture()
    child_msgs[0]["content"] += " 含1名儿童。"
    _explain_budget_sources(child_itinerary, child_msgs)
    child_proof = _provenance_by_item(child_itinerary.advisories, "往返机票（参考）")
    assert child_proof["status"] == "planning_estimate"
    assert len(child_proof["sources"]) == 2
    assert "儿童" in child_proof["calculation"]

    tampered, tampered_msgs = _lhasa_flight_fixture()
    tampered.budget_estimate.breakdown[0].amount_cny = 5000.0
    tampered.budget_estimate.breakdown[0].unit_price_cny = 2500.0
    _explain_budget_sources(tampered, tampered_msgs)
    tampered_proof = _provenance_by_item(tampered.advisories, "往返机票（参考）")
    assert tampered_proof["status"] == "planning_estimate"
    assert tampered_proof["sources"] == []

    # Direction mismatch: return leg pointing at outbound evidence must not verify.
    misbound, misbound_msgs = _lhasa_flight_fixture()
    misbound.transport[1].source.evidence_id = "flt-out"
    misbound.transport[1].fare_cny = 1280.0
    misbound.budget_estimate.breakdown[0].amount_cny = 5120.0
    misbound.budget_estimate.breakdown[0].unit_price_cny = 2560.0
    _explain_budget_sources(misbound, misbound_msgs)
    misbound_proof = _provenance_by_item(misbound.advisories, "往返机票（参考）")
    assert misbound_proof["status"] == "planning_estimate"
    assert misbound_proof["sources"] == []


def test_flyai_single_verified_outbound_and_pending_return_flight_provenance():
    itinerary, messages = _lhasa_flight_fixture()
    itinerary.transport[1].status = "pending"
    itinerary.transport[1].fare_cny = None
    itinerary.budget_estimate.breakdown = [
        itinerary.budget_estimate.breakdown[0].model_copy(
            update={
                "item": "去程机票（参考）",
                "amount_cny": 2560.0,
                "unit_price_cny": 1280.0,
                "quantity": 2.0,
            }
        ),
        itinerary.budget_estimate.breakdown[0].model_copy(
            update={
                "item": "返程机票（航班与票价待核验）",
                "amount_cny": None,
                "unit_price_cny": None,
                "quantity": 2.0,
            }
        ),
    ]
    itinerary.budget_estimate.total_cny = 2560.0
    _explain_budget_sources(itinerary, messages)

    out_proof = _provenance_by_item(itinerary.advisories, "去程机票（参考）")
    ret_proof = _provenance_by_item(itinerary.advisories, "返程机票（航班与票价待核验）")
    assert out_proof["status"] == "verified"
    assert [s["evidence_id"] for s in out_proof["sources"]] == ["flt-out"]
    assert ret_proof["status"] == "unknown"
    assert ret_proof["sources"] == []


def test_flyai_hotel_budget_provenance_matches_product_id_and_basis_name():
    raw, messages = _chengdu_implicit_roundtrip_fixture()
    itinerary = Itinerary.model_validate(raw)
    _explain_budget_sources(itinerary, messages)

    proof = _provenance_by_item(itinerary.advisories, "住宿参考（2晚）")
    assert proof["status"] == "verified"
    assert len(proof["sources"]) == 1
    assert proof["sources"][0]["tool"] == "data__flyai_hotels"
    assert proof["sources"][0]["evidence_id"] == "flyai-hotels-cd"
    assert "春熙里（春熙路太古里店）" in proof["sources"][0]["note"]
    assert "2026-11-30至2026-12-02" in proof["sources"][0]["note"]
    assert proof["calculation"] == "118元/间夜×2=236元"

    # Also verifies when product_id is absent but hotel name + matching unit price are present.
    no_pid = Itinerary.model_validate(raw)
    no_pid.budget_estimate.breakdown[1].product_id = None
    _explain_budget_sources(no_pid, messages)
    assert _provenance_by_item(no_pid.advisories, "住宿参考（2晚）")["status"] == "verified"

    # Mismatched price never verifies even when product_id matches.
    bad_price = Itinerary.model_validate(raw)
    bad_price.budget_estimate.breakdown[1].unit_price_cny = 199.0
    bad_price.budget_estimate.breakdown[1].amount_cny = 398.0
    _explain_budget_sources(bad_price, messages)
    bad_proof = _provenance_by_item(bad_price.advisories, "住宿参考（2晚）")
    assert bad_proof["status"] == "planning_estimate"
    assert bad_proof["sources"] == []


def test_populate_flyai_hotel_search_filters_suburban_outliers_and_supports_select_hotel():
    raw, messages = _chengdu_implicit_roundtrip_fixture()
    raw["hotel_search"] = {"status": "needs_input", "offers": [], "notes": ["请补充房间数"]}

    populated = populate_flyai_hotel_search(raw, messages, query="1个人想去成都玩3天")
    state = populated["hotel_search"]
    assert state["status"] == "ready"
    assert state["provider"] == "flyai"
    assert state["rooms"] == 1
    assert state["nights"] == 2
    assert state["area"] == "成都武侯祠博物馆"
    assert any("按1间房参考估算（如需分房可补充间数）" in note for note in state["notes"])

    names = [offer["name"] for offer in state["offers"]]
    assert "都江堰丽麦酒店" not in names
    assert set(names) == {"春熙里（春熙路太古里店）", "一起旅行酒店公寓(春熙路地铁太古里店)"}
    assert all(offer["distance_km"] is not None and offer["distance_km"] <= 15.0 for offer in state["offers"])

    selected = select_hotel(populated, "91519116")
    assert selected["hotel_search"]["selected_id"] == "91519116"
    message = next(m for m in messages if m.get("tool_call_id") == "flyai-hotels-cd")
    assert selected["travel_quotes"][0]["fetched_at"] == json.loads(message["content"])["meta"]["fetched_at"]
    lodging_line = next(
        line for line in selected["budget_estimate"]["breakdown"] if "住宿" in line["item"]
    )
    assert lodging_line["basis"].startswith("飞猪 FlyAI 参考报价：")
    assert "RollingGo" not in lodging_line["basis"]
    assert lodging_line["amount_cny"] == 236.0
    assert lodging_line["product_id"] == "flyai:91519116"

    # Re-running budget provenance after select_hotel keeps the selected FlyAI hotel verified.
    selected_it = Itinerary.model_validate(selected)
    _explain_budget_sources(selected_it, messages)
    selected_proof = _provenance_by_item(selected_it.advisories, lodging_line["item"])
    assert selected_proof["status"] == "verified"
    assert selected_proof["sources"][0]["tool"] == "data__flyai_hotels"

    # Without FlyAI hotel messages, input stays untouched.
    no_flyai_msgs = [m for m in messages if m.get("tool_call_id") != "flyai-hotels-cd"]
    unchanged = populate_flyai_hotel_search(raw, no_flyai_msgs, query="1个人想去成都玩3天")
    assert unchanged["hotel_search"]["status"] == "needs_input"

    # 3 travelers defaults to 2 rooms with note; explicit room count skips assumption note.
    group_raw = deepcopy(raw)
    group_raw["request_summary"]["travelers"] = 3
    group_pop = populate_flyai_hotel_search(group_raw, messages, query="3个人想去成都玩3天")
    assert group_pop["hotel_search"]["rooms"] == 2
    assert any("按2间房参考估算" in note for note in group_pop["hotel_search"]["notes"])
    assert group_pop["hotel_search"]["offers"][0]["total_reference"] == round(
        group_pop["hotel_search"]["offers"][0]["quote"]["amount"] * 2 * 2, 2
    )

    explicit_pop = populate_flyai_hotel_search(group_raw, messages, query="3个人2间房去成都玩3天")
    assert explicit_pop["hotel_search"]["rooms"] == 2
    assert not any("如需分房可补充间数" in note for note in explicit_pop["hotel_search"]["notes"])


@pytest.mark.parametrize(
    "missing",
    [
        "check_in_date", "check_out_date", "legacy_query_dates", "fetched_at", "stale_timestamp", "stale_cache",
        "offer_wrong_date",
    ],
)
def test_flyai_hotel_price_without_fresh_matching_source_evidence_is_pending(missing):
    raw, messages = _chengdu_implicit_roundtrip_fixture()
    message = next(m for m in messages if m.get("tool_call_id") == "flyai-hotels-cd")
    envelope = json.loads(message["content"])
    if missing == "stale_timestamp":
        envelope["meta"]["fetched_at"] = (datetime.now(UTC) - timedelta(minutes=45)).isoformat()
    elif missing == "stale_cache":
        envelope["meta"]["stale"] = True
    elif missing == "fetched_at":
        del envelope["meta"][missing]
    elif missing == "offer_wrong_date":
        for row in envelope["data"]["hotels"]:
            row.update(check_in_date="2026-12-01", check_out_date="2026-12-02")
    elif missing == "legacy_query_dates":
        for row in envelope["data"]["hotels"]:
            row.pop("check_in_date", None)
            row.pop("check_out_date", None)
    else:
        for row in envelope["data"]["hotels"]:
            row.pop(missing, None)
    message["content"] = json.dumps(envelope, ensure_ascii=False)

    researched = populate_flyai_hotel_search(raw, messages)

    assert researched["hotel_search"]["status"] == "unavailable"
    assert researched["hotel_search"]["offers"] == []
    assert any("报价待复核" in note and "春熙里" in note for note in researched["hotel_search"]["notes"])
    with pytest.raises(ValueError):
        select_hotel(researched, "91519116")

    itinerary = Itinerary.model_validate(raw)
    _explain_budget_sources(itinerary, messages)
    proof = _provenance_by_item(itinerary.advisories, "住宿参考（2晚）")
    assert proof["status"] == "planning_estimate" and proof["sources"] == []

    ctx = SightPlanContext(
        query="去成都玩3天", dates=("2026-11-30", "2026-12-01", "2026-12-02"),
        origin="深圳市", destination="成都", travelers=1, budget_cny=None, outbound=None, returning=None,
        all_return_options=(), min_sights=1, max_sights=3, required_places=(), weathers=(None,) * 3,
    )
    assert _pick_flyai_hotel_reference(messages, ctx) is None


def test_flyai_hotel_selection_checks_selected_quote_age_and_rejects_unverifiable_legacy_offer():
    raw, messages = _chengdu_implicit_roundtrip_fixture()
    researched = populate_flyai_hotel_search(raw, messages)
    offer = next(item for item in researched["hotel_search"]["offers"] if item["id"] == "91519116")
    offer["quote"]["fetched_at"] = (datetime.now(UTC) - timedelta(minutes=45)).isoformat()
    with pytest.raises(ValueError, match="超过30分钟"):
        select_hotel(researched, offer["id"])

    offer["quote"]["fetched_at"] = datetime.now(UTC).isoformat()
    offer.pop("source_fetched_at", None)
    with pytest.raises(ValueError, match="采集时间"):
        select_hotel(researched, offer["id"])


def test_flyai_hotel_selection_rejects_quote_for_previous_itinerary_dates():
    raw, messages = _chengdu_implicit_roundtrip_fixture()
    researched = populate_flyai_hotel_search(raw, messages)
    researched["request_summary"]["end_date"] = "2026-12-03"

    with pytest.raises(ValueError, match="日期"):
        select_hotel(researched, "91519116")
