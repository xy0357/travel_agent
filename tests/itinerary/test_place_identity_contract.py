"""Synthetic POI evidence must not bind a different named area."""

import json

import pytest

from agent.itinerary.schedule import ordered_route_edges
from agent.maps.places import attach_map_places, place_matches
from agent.schemas import Itinerary
from tests.conftest import tool_call


def test_station_entry_action_is_not_a_place_but_a_named_station_entrance_is():
    from agent.maps.places import activity_places, queryable_place

    assert activity_places("进站") == []
    assert not queryable_place("进站")
    assert queryable_place("成都东站进站口")
    assert activity_places("成都东站进站口")


@pytest.mark.parametrize("title", [
    "前往成都东站接驳", "成都东站接驳", "上午", "上午游览", "下午", "成都东站附近补充",
    "成都东站附近补充游览（待定）", "晚餐与返回酒店",
])
def test_schedule_labels_and_non_visit_actions_are_not_sights_or_route_nodes(sample_itinerary, title):
    from agent.itinerary.experience import sight_count
    from agent.itinerary.schedule import ordered_item_places
    from agent.maps.places import activity_places

    itinerary = Itinerary.model_validate(sample_itinerary)
    item = itinerary.days[0].items[0]
    item.title = title
    assert activity_places(title) == []
    assert sight_count([item.model_dump()]) == 0
    assert ordered_item_places(itinerary, item) == ([], None)


@pytest.mark.parametrize(("title", "place"), [
    ("上午游览（宽窄巷子）", "宽窄巷子"),
    ("下午游览人民公园", "人民公园"),
])
def test_visit_with_daypart_label_routes_to_its_named_place(sample_itinerary, title, place):
    from agent.itinerary.experience import sight_count
    from agent.itinerary.schedule import ordered_item_places

    itinerary = Itinerary.model_validate(sample_itinerary)
    item = itinerary.days[0].items[0]
    item.title = title
    members, reason = ordered_item_places(itinerary, item)

    assert reason is None
    assert [member.name for member in members] == [place]
    assert sight_count([item.model_dump()]) == 1


def test_combined_walk_and_lunch_counts_one_visit_and_meets_meal_requirement(sample_itinerary):
    from agent.itinerary.experience import experience_findings, sight_count

    day = sample_itinerary["days"][0]
    day["items"][0].update(title="平江路漫步与午餐", time_slot="11:00-14:00", duration_min=180)
    assert sight_count(day["items"]) == 1
    assert not any(row["code"] == "missing_meal" for row in experience_findings(sample_itinerary, "苏州全天游"))


def test_dinner_is_retained_and_return_uses_only_the_named_verified_hotel(sample_itinerary):
    from agent.itinerary.schedule import ordered_item_places
    from agent.itinerary.validation import move_accommodation_to_unconfirmed

    title = "晚餐与返回杭州华侨饭店"
    sample_itinerary["days"][0]["items"][0].update(title=title, kind="stay", time_slot="19:00-20:00")
    itinerary = Itinerary.model_validate(move_accommodation_to_unconfirmed(sample_itinerary))
    item = itinerary.days[0].items[0]
    assert ordered_item_places(itinerary, item) == ([], None)
    attach_map_places(itinerary, [
        *geocoded("杭州华侨饭店", "杭州华侨饭店", "杭州", call_id="hotel"),
        *geocoded("杭州大酒店", "杭州大酒店", "杭州", call_id="other-hotel"),
    ])
    members, reason = ordered_item_places(itinerary, item)
    assert reason is None
    assert [(member.name, member.place_id) for member in members] == [("杭州华侨饭店", item.place_ids[0])]


@pytest.mark.parametrize("title,name", [
    ("北外滩滨江步道", "外滩"), ("新外滩步道", "外滩"),
    ("西湖文化广场", "西湖"), ("南山公园", "山公园"),
])
def test_distinguishable_place_names_do_not_match_by_substring(title, name):
    assert not place_matches(title, name)


@pytest.mark.parametrize("title,name", [
    ("游览雷峰塔景区", "雷峰塔"), ("东方明珠", "东方明珠广播电视塔"),
    ("苏州南站", "苏州南"), ("苏州南", "苏州南站"),
    ("杭州西湖风景名胜区-白堤", "白堤"),
])
def test_actual_aliases_and_explicit_official_child_names_still_match(title, name):
    assert place_matches(title, name)


def geocoded(query, name, city, *, call_id="geo-synthetic"):
    return [tool_call(call_id, "data__amap_geocode", {"address": query, "city": city}),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "data__amap_geocode", "data": [{
                    "id": call_id, "name": name, "location": "121.49,31.24", "level": "兴趣点",
                    "type": "风景名胜;旅游景点", "formatted_address": city + "市" + name}]})}]


def test_chengdu_panda_base_alias_requires_official_parent_geocode(sample_itinerary):
    official = "成都大熊猫繁育研究基地"
    entrance = "成都大熊猫繁育研究基地西门"
    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.request_summary.destination = "成都"
    itinerary.transport = []
    itinerary.transport_coverage = []
    day = itinerary.days[0]
    itinerary.days = [day]
    day.items = [day.items[0].model_copy(update={"title": title, "kind": "activity"}) for title in (
        official + "游览", "成都熊猫基地游览", entrance,
    )]
    short_result = geocoded("熊猫基地", "熊猫基地", "成都", call_id="other-poi")
    attach_map_places(itinerary, short_result)
    assert not any(item.place_ids for item in day.items)

    attach_map_places(itinerary, [
        *short_result,
        *geocoded(official, official, "成都", call_id="official-poi"),
        *geocoded(entrance, entrance, "成都", call_id="entrance-poi"),
    ])
    assert day.items[0].place_ids == day.items[1].place_ids
    assert {place.poi_id for place in itinerary.map_places} == {"official-poi", "entrance-poi"}
    edges, warnings = ordered_route_edges(itinerary)
    assert not warnings
    assert [(edge.origin.name, edge.destination.name) for edge in edges] == [(official, entrance)]


def test_bund_evidence_does_not_supply_north_bund_activity_coordinates(sample_itinerary):
    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.request_summary.destination = "上海"
    itinerary.request_summary.origin = None
    itinerary.transport = []
    itinerary.transport_coverage = []
    item = itinerary.days[0].items[0]
    item.title = "北外滩滨江步道"
    attach_map_places(itinerary, geocoded("外滩", "外滩", "上海"))
    assert item.geo is None and item.place_ids == []
    assert "北外滩滨江步道" in itinerary.map_pending


def test_explicit_child_keeps_its_own_successful_geocode(sample_itinerary):
    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.transport = []
    itinerary.transport_coverage = []
    item = itinerary.days[0].items[0]
    item.title = "西湖（断桥、白堤）"
    attach_map_places(itinerary, geocoded("白堤", "杭州西湖风景名胜区-白堤", "杭州"))
    assert len(item.place_ids) == 1
    assert itinerary.map_places[0].query_name == "白堤"
    assert "白堤" not in itinerary.map_pending
