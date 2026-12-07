"""Related domain regressions, sharing imports and explicit test helpers."""

import json
from copy import deepcopy

import pytest

from agent.maps.enrichment import _site_address_retry_query, complete_map_evidence
from agent.maps.places import (
    _drop_dangling_place_ids,
    activity_places,
    dash_child_places,
    split_district_landmark,
    subplace_candidates,
)
from agent.schemas import Itinerary
from tests.conftest import tool_call


@pytest.mark.parametrize(("title", "expected"), [
    ("陆家嘴东方明珠", ["东方明珠"]),
    ("外滩东方明珠", ["东方明珠"]),
])
def test_district_glued_to_landmark_resolves_to_the_landmark(title, expected):
    """Parent district stays context; the activity resolves to one real point."""
    assert activity_places(title) == expected


@pytest.mark.parametrize(("title", "expected"), [
    ("上海博物馆", ["上海博物馆"]),
    ("上海科技馆", ["上海科技馆"]),
    ("陆家嘴", ["陆家嘴"]),
    ("外滩", ["外滩"]),
    ("西湖断桥 + 白堤", ["西湖断桥", "白堤"]),
    ("东方明珠", ["东方明珠"]),
])
def test_ordinary_names_are_not_split(title, expected):
    assert activity_places(title) == expected


@pytest.mark.parametrize(("title", "expected"), [
    ("南京南站 - 返程", []),
    ("南京南站返程", []),
    ("上海虹桥站 - 外滩游览", ["外滩"]),
    ("杭州东站－西湖游览", ["西湖"]),
])
def test_station_context_does_not_become_a_sight(title, expected):
    assert activity_places(title) == expected


def test_split_helper_only_matches_curated_pairs():
    assert split_district_landmark("陆家嘴东方明珠") == ["陆家嘴", "东方明珠"]
    assert split_district_landmark("陆家嘴") is None
    assert split_district_landmark("陆家嘴环路") is None
    assert split_district_landmark("上海博物馆") is None


@pytest.mark.parametrize(("title", "expected"), [
    ("西湖晨游（苏堤、孤山）", ["西湖", "苏堤", "孤山"]),
    ("植物园（玉泉鱼跃、百草园）", ["植物园", "玉泉鱼跃", "百草园"]),
])
def test_enumerated_parenthetical_keeps_locatable_prefix(title, expected):
    """前缀本身可定位时必须保留：否则点名核对会把它当成没安排。

    括号列举的是前缀范围内的子景点，两者都计入；「→」路线写法仍只取端点。
    """
    assert activity_places(title) == expected


def test_route_style_parenthetical_still_replaces_the_prefix():
    # A "→" list is a route between spots, not sub-spots of the prefix.
    assert activity_places("孤山路Citywalk（西泠印社→北山街）") == ["西泠印社", "北山街"]


@pytest.mark.parametrize(("title", "expected"), [
    ("断桥 - 白堤 - 孤山公园", ["断桥", "白堤", "孤山公园"]),
    ("曲院风荷 - 花港观鱼 - 三潭印月", ["曲院风荷", "花港观鱼", "三潭印月"]),
    ("雷峰塔 - 净慈寺", ["雷峰塔", "净慈寺"]),
])
def test_spaced_landmark_sequence_keeps_each_place(title, expected):
    assert activity_places(title) == expected


def test_museum_branch_is_not_the_surrounding_named_attraction():
    from agent.maps.places import place_name_matches

    assert not place_name_matches("孤山", "浙江省博物馆(孤山馆区)")
    assert not place_name_matches("浙江省博物馆", "浙江省博物馆(孤山馆区)")
    assert place_name_matches("苏州博物馆", "苏州博物馆(本馆)")


def test_travel_note_parenthetical_keeps_the_prefix_place():
    assert activity_places("西湖晨游（含午餐）") == ["西湖"]


@pytest.mark.parametrize(("title", "expected"), [
    ("西湖 - 孤山公园", ["孤山公园"]),
    ("西湖 - 雷峰塔", ["雷峰塔"]),
    ("西湖·孤山", ["孤山"]),
    ("西湖－雷峰塔", ["雷峰塔"]),
])
def test_dash_child_resolves_to_the_landmark(title, expected):
    assert activity_places(title) == expected


@pytest.mark.parametrize("title", [
    "南京 - 上海",
    "杭州东站 - 西湖景区",
    "09:00 - 11:00",
    "西湖 - 一日游",
])
def test_non_landmark_pairs_never_split(title):
    assert dash_child_places(title) is None


@pytest.mark.parametrize(("title", "expected"), [
    ("南京 - 上海", ["南京 - 上海"]),
    ("杭州东站 - 西湖景区", ["杭州东站 - 西湖景区"]),
])
def test_intercity_and_station_labels_keep_their_name(title, expected):
    assert activity_places(title) == expected


def _itinerary_with(sample_itinerary, place_ids, geo):
    data = deepcopy(sample_itinerary)
    data["map_places"] = [
        {
            "id": "place-ok",
            "name": "西湖",
            "geo": {"lng": 120.1, "lat": 30.2},
            "source": {"kind": "tool", "tool": "data__amap_geocode"},
            "day_indexes": [0],
        }
    ]
    item = data["days"][0]["items"][0]
    item["place_ids"] = place_ids
    item["geo"] = geo
    return Itinerary.model_validate(data)


def test_dangling_place_id_is_dropped_and_valid_one_kept(sample_itinerary):
    itinerary = _itinerary_with(
        sample_itinerary, ["place-ok", "place-missing"], {"lng": 120.1, "lat": 30.2}
    )

    _drop_dangling_place_ids(itinerary)

    item = itinerary.days[0].items[0]
    assert item.place_ids == ["place-ok"]
    assert item.geo is not None


def test_activity_with_only_dangling_ids_returns_to_pending(sample_itinerary):
    itinerary = _itinerary_with(
        sample_itinerary, ["place-missing"], {"lng": 120.1, "lat": 30.2}
    )

    _drop_dangling_place_ids(itinerary)

    item = itinerary.days[0].items[0]
    assert item.place_ids == []
    assert item.geo is None


@pytest.mark.parametrize(("name", "expected_head"), [
    ("西湖", "郭庄"),
    ("杭州西湖风景名胜区", "郭庄"),
])
def test_known_area_offers_geocodable_subplaces(name, expected_head):
    candidates = subplace_candidates(name)
    assert candidates and candidates[0] == expected_head


@pytest.mark.parametrize("name", ["外滩", "拙政园", "", "  "])
def test_unknown_area_offers_nothing(name):
    assert subplace_candidates(name) == []


def test_candidates_are_deduplicated_and_bounded():
    candidates = subplace_candidates("西湖", limit=3)
    assert len(candidates) == 3
    assert len(set(candidates)) == 3


def _site_candidates():
    return [
        {
            "id": "site-corridor", "name": "西泠印社碑廊",
            "formatted_address": "杭州市西湖区孤山路31号西泠印社内西泠印社碑廊",
            "type": "风景名胜;风景名胜相关;旅游景点",
            "location": "120.140583,30.250840", "level": "兴趣点",
        },
        {
            "id": "site-arch", "name": "后山石坊",
            "formatted_address": "杭州市西湖区孤山路31号西泠印社内后山石坊",
            "type": "风景名胜;风景名胜相关;旅游景点",
            "location": "120.140110,30.250575", "level": "兴趣点",
        },
    ]


def _site_messages(rows):
    return [
        tool_call("site-query", "data__amap_geocode", {"address": "西泠印社", "city": "杭州"}),
        {
            "role": "tool", "tool_call_id": "site-query",
            "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": rows}, ensure_ascii=False),
        },
    ]


def test_site_retry_uses_shared_street_address_from_distinct_child_pois():
    messages = _site_messages(_site_candidates())
    assert _site_address_retry_query("西泠印社", "杭州", messages) == "杭州 孤山路31号 西泠印社"


@pytest.mark.parametrize("conflict", [
    "different_address", "same_poi", "wrong_city", "no_parent", "duplicate_result", "duplicate_call",
])
def test_site_retry_rejects_unproven_shared_parent_address(conflict):
    rows = _site_candidates()
    if conflict == "different_address":
        rows[1]["formatted_address"] = rows[1]["formatted_address"].replace("孤山路31号", "孤山路99号")
    elif conflict == "same_poi":
        rows[1]["id"] = rows[0]["id"]
    elif conflict == "wrong_city":
        for row in rows:
            row["formatted_address"] = row["formatted_address"].replace("杭州市", "苏州市")
    elif conflict == "no_parent":
        for row in rows:
            row["formatted_address"] = row["formatted_address"].replace("西泠印社内", "")
    messages = _site_messages(rows)
    if conflict == "duplicate_result":
        messages.append(deepcopy(messages[-1]))
    elif conflict == "duplicate_call":
        messages.append(deepcopy(messages[0]))
    assert _site_address_retry_query("西泠印社", "杭州", messages) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_available", [True, False])
async def test_site_retry_requires_fresh_unique_parent_before_binding(sample_itinerary, parent_available):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(origin=None, destination="杭州")
    raw["transport"] = []
    raw["days"][0]["items"] = [{
        "title": "西泠印社", "kind": "attraction", "source": {"kind": "knowledge"},
    }]
    messages = [{"role": "user", "content": "杭州一日游，想去西泠印社。"}]
    queries = []
    parent_call_id = None

    async def execute(calls):
        nonlocal parent_call_id
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            assert name == "data__amap_geocode"
            query = args["address"]
            queries.append(query)
            rows = _site_candidates()
            if query == "杭州 孤山路31号 西泠印社" and parent_available:
                parent_call_id = call["id"]
                rows = [{
                    "id": "parent-site", "name": "西泠印社",
                    "formatted_address": "杭州市西湖区孤山路31号",
                    "location": "120.140000,30.250500", "level": "兴趣点",
                    "type": "风景名胜;风景名胜相关;旅游景点",
                }]
            results.append({
                "role": "tool", "tool_call_id": call["id"],
                "content": json.dumps({"ok": True, "tool": name, "data": rows}, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(raw, messages, execute)

    assert queries.count("杭州 孤山路31号 西泠印社") == 1
    if parent_available:
        assert result["map_pending"] == []
        assert [place["poi_id"] for place in result["map_places"]] == ["parent-site"]
        assert result["map_places"][0]["source"]["evidence_id"] == parent_call_id
    else:
        assert result["map_pending"] == ["西泠印社"]
        assert result["map_places"] == []
        assert _site_address_retry_query("西泠印社", "杭州", messages) is None
