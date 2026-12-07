"""Cloud output actions and obsolete transfer windows must not invent route gaps."""

from copy import deepcopy

import pytest

from agent.itinerary.pipeline import finalize_output
from agent.itinerary.routes import normalize_self_arranged_transfers
from agent.itinerary.schedule import required_transport, route_schedule_check
from agent.maps.places import activity_places, attach_map_places, queryable_place
from agent.schemas import Itinerary, Source, TransportItem
from tests.itinerary.test_place_identity_contract import geocoded
from tests.itinerary.test_self_arranged_transfers import _close, _local, _return


@pytest.mark.parametrize("title,kind", [
    ("入住", "meal_lodging"),
    ("基地至酒店接驳", "meal_lodging"),
    ("体验采耳", "activity"),
])
def test_action_only_titles_do_not_create_map_queries_or_transfer_edges(title, kind):
    raw = _local()
    raw["days"][0]["items"].insert(1, {
        "title": title, "kind": kind, "time_slot": "10:00-10:30",
        "source": {"kind": "inference"},
    })
    itinerary = Itinerary.model_validate(raw)

    assert activity_places(title, kind) == []
    assert not queryable_place(title)
    assert [(row.from_name, row.to_name) for row in required_transport(itinerary)] == [("西湖", "灵隐寺")]


@pytest.mark.parametrize("title,place", [
    ("鹤鸣茶社喝盖碗茶", "鹤鸣茶社"),
    ("成都大熊猫繁育研究基地看熊猫", "成都大熊猫繁育研究基地"),
    ("成都大熊猫繁育研究基地（西南门）看熊猫", "成都大熊猫繁育研究基地（西南门）"),
    ("鹤鸣茶社（人民公园店）喝盖碗茶", "鹤鸣茶社（人民公园店）"),
    ("成都东站进站口", "成都东站进站口"),
    ("老成都采耳馆", "老成都采耳馆"),
])
def test_named_venue_keeps_its_identity_while_activity_action_is_removed(title, place):
    assert activity_places(title) == [place]


def test_named_venue_activity_binds_actual_geocode_and_preserves_full_title():
    raw = _local()
    raw["request_summary"]["destination"] = "成都"
    raw["days"][0]["items"] = [{
        "title": "鹤鸣茶社喝盖碗茶", "time_slot": "14:00-15:00",
        "source": {"kind": "inference"},
    }]
    itinerary = Itinerary.model_validate(raw)

    attach_map_places(itinerary, geocoded("鹤鸣茶社", "鹤鸣茶社", "成都"))

    item = itinerary.days[0].items[0]
    assert item.title == "鹤鸣茶社喝盖碗茶"
    assert item.place_ids and item.geo is not None
    assert itinerary.map_pending == []


def test_grouped_venue_experience_does_not_restore_action_only_transfer_stops():
    raw = _local()
    title = "人民公园（鹤鸣茶社喝盖碗茶、体验采耳）"
    raw["days"][0]["items"] = [
        {"title": title, "time_slot": "14:00-16:00", "source": {"kind": "inference"}},
        {"title": "春熙路步行街", "time_slot": "17:00-18:00", "source": {"kind": "inference"}},
    ]
    itinerary = Itinerary.model_validate(raw)

    assert activity_places(title) == ["人民公园", "鹤鸣茶社"]
    assert [(row.from_name, row.to_name) for row in required_transport(itinerary)] == [
        ("鹤鸣茶社", "春熙路步行街"),
    ]


def test_model_described_cross_day_orphan_window_is_removed():
    raw = _local()
    visit = raw["days"][0]["items"].pop()
    raw["days"].append({"date": "2026-10-17", "items": [visit]})
    raw["map_places"][1]["day_indexes"] = [1]
    raw["transport"] = [{
        "status": "self_arranged", "mode": "self_arranged", "day_index": 1,
        "from_name": "西湖", "to_name": "灵隐寺", "departure_window": "09:30-10:30",
        "source": {"kind": "inference", "note": "自行安排建议，原地图证据与本段端点不匹配；不采用原线路、估价或耗时。"},
    }]
    itinerary = Itinerary.model_validate(raw)

    normalize_self_arranged_transfers(itinerary, [])

    assert itinerary.transport == []
    assert route_schedule_check(itinerary) == ([], [])


@pytest.mark.parametrize("label", ["返回酒店", "上午", "下午", "成都东站接驳", "成都东站附近补充"])
def test_finalization_discards_placeholder_routes_but_preserves_meals_and_real_train(label):
    raw, messages = _return(activity_end="15:30")
    dinner = {"title": "晚餐与返回酒店", "kind": "meal", "time_slot": "16:00-17:30",
              "duration_min": 90, "source": {"kind": "inference"}}
    raw["days"][0]["items"].insert(-1, dinner)
    raw["transport"].extend({
        "status": "self_arranged", "mode": "self_arranged", "day_index": 0,
        "from_name": origin, "to_name": destination, "departure_window": window,
        "source": {"kind": "inference", "note": "路线与费用待确认，由用户自行安排。"},
    } for origin, destination, window in [
        ("灵隐寺", label, "15:30-16:00"),
        (label, "杭州东", "17:30-20:41"),
    ])
    raw["budget_estimate"] = {
        "total_cny": 50, "breakdown": [
            {"item": "市内交通费", "amount_cny": 30},
            {"item": "接驳交通费", "amount_cny": 20, "applies_to": f"灵隐寺→{label}"},
        ],
    }

    output, _ = finalize_output(raw, messages)
    itinerary = Itinerary.model_validate(output)

    for rows in (itinerary.transport, itinerary.transport_coverage):
        assert all(label not in (row.from_name, row.to_name) for row in rows)
    assert label not in itinerary.map_pending
    kept_dinner = next(item for item in itinerary.days[0].items if item.kind == "meal")
    assert (kept_dinner.title, kept_dinner.time_slot) == (dinner["title"], dinner["time_slot"])
    transfer = next(leg for leg in itinerary.transport if leg.mode == "self_arranged" and leg.to_name == "杭州东")
    assert (transfer.from_name, transfer.departure_window, transfer.arrival_deadline) == ("灵隐寺", "17:30-20:41", "20:41")
    assert transfer.source.evidence_id is None
    assert itinerary.transport[0].departure_window == "20:51-21:40"
    assert not any(row["code"] == "self_arranged_window_conflict"
                   for row in route_schedule_check(itinerary, messages=messages)[0])
    assert [line.amount_cny for line in itinerary.budget_estimate.breakdown] == [30, None]
    assert itinerary.budget_estimate.total_cny == 30


@pytest.mark.parametrize("leg_id", [None, "old-model-leg"])
def test_selected_exact_route_replaces_an_unlocked_model_window_with_an_old_leg_id(leg_id):
    itinerary, _ = _close(_local())
    placeholder = itinerary.transport[0]
    placeholder.leg_id = leg_id
    placeholder.source.note = "自行安排窗口；原地图证据与本段端点不匹配，不采用原线路、估价或耗时。"
    verified = TransportItem(
        mode="walking", from_name="西湖", to_name="灵隐寺", day_index=0,
        duration_min=15, source=Source(kind="tool", tool="data__amap_route", evidence_id="selected-route"),
    )
    itinerary.transport.append(verified)
    requirement = itinerary.transport_coverage[0]
    requirement.status, requirement.evidence_id = "verified", "selected-route"
    before = verified.model_dump(mode="json")

    normalize_self_arranged_transfers(itinerary, [])

    assert placeholder not in itinerary.transport
    assert verified.model_dump(mode="json") == before


@pytest.mark.parametrize("protection", [None, "user_window", "user_duration", "user_note"])
def test_obsolete_entrance_window_cannot_override_a_real_base_to_station_route(protection):
    raw, messages = _return()
    itinerary, _ = _close(raw, messages)
    placeholder = next(leg for leg in itinerary.transport if leg.to_name == "杭州东")
    placeholder.from_name = "灵隐寺（北门）"
    placeholder.source.note = "自行安排窗口；原地图证据与本段端点不匹配，不采用原线路、估价或耗时。"
    if protection == "user_window":
        messages.append({"role": "user", "content": "灵隐寺（北门）到杭州东的接驳时间19:00-20:41"})
    elif protection == "user_duration":
        messages.append({"role": "user", "content": "灵隐寺（北门）到杭州东的接驳预留2小时"})
    elif protection == "user_note":
        placeholder.source.note = "用户自选衔接，尚需核对。"
    verified = TransportItem(
        mode="transit", from_name="灵隐寺", to_name="杭州东", from_place_id="poi-b",
        day_index=0, duration_min=55, source=Source(kind="tool", tool="data__amap_route", evidence_id="known-local"),
    )
    itinerary.transport.append(verified)
    itinerary.transport_coverage = required_transport(itinerary)
    before = deepcopy(verified.model_dump(mode="json"))

    normalize_self_arranged_transfers(itinerary, messages)

    assert (placeholder in itinerary.transport) is (protection is not None)
    assert verified.model_dump(mode="json") == before
    assert itinerary.transport[0].departure_window == "20:51-21:40"
    assert itinerary.days[0].items[-1].time_slot == "19:14-20:41"
    if protection is None:
        assert not any(row["code"] == "self_arranged_window_conflict" for row in route_schedule_check(itinerary, messages=messages)[0])
