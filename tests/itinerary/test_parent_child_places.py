"""Parent labels and named venues need independent, current POI evidence."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.pipeline import finalize_output
from agent.itinerary.schedule import ordered_item_places, ordered_route_edges
from agent.maps.enrichment import complete_map_evidence
from agent.maps.places import attach_map_places
from agent.schemas import Itinerary
from scripts.evaluation.evaluate_travel_prompts import quality_report
from tests.conftest import tool_call


def _trip(sample_itinerary, title="人民公园鹤鸣茶社"):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(destination="成都", origin=None)
    raw["transport"] = []
    raw["days"][0].pop("weather", None)
    raw["days"][0]["items"] = [{
        "title": title, "kind": "attraction", "time_slot": "14:00-15:00",
        "source": {"kind": "inference"},
    }]
    return raw


def _request():
    return [{"role": "user", "content": "去成都，想去人民公园。"}]


def _geo(query, *, name=None, candidates=None, city="成都"):
    call_id = "geo-" + query
    rows = candidates if candidates is not None else [{
        "id": "poi-" + query, "name": name or query,
        "location": "104.053,30.658" if query == "人民公园" else "104.054,30.659",
        "formatted_address": city + "市青羊区", "level": "兴趣点",
        "type": "风景名胜;公园" if query == "人民公园" else "餐饮服务;茶艺馆",
    }]
    return [
        tool_call(call_id, "data__amap_geocode", {"address": query, "city": city}),
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
            "ok": True, "tool": "data__amap_geocode", "data": rows,
        }, ensure_ascii=False)},
    ]


def _ledger(itinerary):
    return {row["name"]: row for row in itinerary.model_dump(mode="json").get("place_coverage", [])}


def test_known_parent_attaches_while_named_child_stays_pending(sample_itinerary):
    itinerary = Itinerary.model_validate(_trip(sample_itinerary))
    attach_map_places(itinerary, _request() + _geo("人民公园", name="成都人民公园"))

    assert [place.query_name for place in itinerary.map_places] == ["人民公园"]
    parent_id = itinerary.map_places[0].id
    assert itinerary.days[0].items[0].place_ids == [parent_id]
    assert itinerary.days[0].items[0].title == "人民公园鹤鸣茶社"
    assert itinerary.days[0].items[0].geo is None
    assert itinerary.map_pending == ["鹤鸣茶社"]
    assert _ledger(itinerary) == {
        "人民公园": {"name": "人民公园", "parent_name": None, "status": "verified",
                 "place_id": parent_id, "day_indexes": [0], "required": True},
        "鹤鸣茶社": {"name": "鹤鸣茶社", "parent_name": "人民公园", "status": "pending",
                 "place_id": None, "day_indexes": [0], "required": False},
    }
    members, reason = ordered_item_places(itinerary, itinerary.days[0].items[0])
    assert [(member.name, member.place_id) for member in members] == [("鹤鸣茶社", None)]
    assert reason is None


@pytest.mark.parametrize("destination", ["成都及周边", "成都青羊区"])
@pytest.mark.parametrize("evidence_city", ["成都", "成都市"])
def test_qualified_destination_keeps_independently_verified_parent_and_child(
    sample_itinerary, destination, evidence_city,
):
    raw = _trip(sample_itinerary)
    raw["request_summary"]["destination"] = destination
    itinerary = Itinerary.model_validate(raw)
    attach_map_places(itinerary, _request() + _geo("人民公园", city=evidence_city) + _geo("鹤鸣茶社", city=evidence_city))

    assert {place.query_name for place in itinerary.map_places} == {"人民公园", "鹤鸣茶社"}
    assert len(itinerary.days[0].items[0].place_ids) == 2
    assert itinerary.map_pending == []
    assert _ledger(itinerary)["人民公园"]["status"] == "verified"
    assert _ledger(itinerary)["鹤鸣茶社"]["status"] == "verified"
    assert itinerary.request_summary.destination == destination


@pytest.mark.parametrize("destination", ["成都及周边", "成都青羊区"])
def test_qualified_destination_still_rejects_other_city_poi(sample_itinerary, destination):
    raw = _trip(sample_itinerary)
    raw["request_summary"]["destination"] = destination
    itinerary = Itinerary.model_validate(raw)
    attach_map_places(itinerary, _request() + _geo("人民公园", city="上海") + _geo("鹤鸣茶社", city="上海"))

    assert itinerary.map_places == []
    assert itinerary.days[0].items[0].place_ids == []
    assert set(itinerary.map_pending) == {"人民公园", "鹤鸣茶社"}
    assert all(row["status"] == "pending" for row in _ledger(itinerary).values())


@pytest.mark.parametrize("destination", ["成都及周边", "成都青羊区"])
def test_qualified_destination_keeps_verified_transport_endpoint(sample_itinerary, destination):
    raw = _trip(sample_itinerary)
    raw["request_summary"]["destination"] = destination
    raw["days"][0]["items"] = []
    raw["transport"] = [{
        "from_name": "人民公园", "to_name": "鹤鸣茶社", "mode": "walking",
        "source": {"kind": "inference"},
    }]
    itinerary = Itinerary.model_validate(raw)
    attach_map_places(itinerary, _request() + _geo("人民公园") + _geo("鹤鸣茶社"))

    assert {place.query_name for place in itinerary.map_places} == {"人民公园", "鹤鸣茶社"}
    assert itinerary.request_summary.destination == destination


@pytest.mark.parametrize("title", [
    "人民公园鹤鸣茶社", "人民公园（鹤鸣茶社）", "人民公园（鹤鸣茶社喝盖碗茶、体验采耳）",
])
def test_both_identities_bind_their_own_poi_without_an_invented_internal_hop(sample_itinerary, title):
    itinerary = Itinerary.model_validate(_trip(sample_itinerary, title))
    messages = _request() + _geo("人民公园", name="成都人民公园") + _geo("鹤鸣茶社")
    attach_map_places(itinerary, messages)

    places = {place.query_name: place for place in itinerary.map_places}
    assert set(places) == {"人民公园", "鹤鸣茶社"}
    assert places["人民公园"].source.evidence_id == "geo-人民公园"
    assert places["鹤鸣茶社"].source.evidence_id == "geo-鹤鸣茶社"
    assert places["人民公园"].geo != places["鹤鸣茶社"].geo
    assert set(itinerary.days[0].items[0].place_ids) == {place.id for place in places.values()}
    assert itinerary.days[0].items[0].title == title
    assert itinerary.map_pending == []
    assert _ledger(itinerary)["鹤鸣茶社"]["parent_name"] == "人民公园"
    assert ordered_route_edges(itinerary) == ([], [])
    members, _ = ordered_item_places(itinerary, itinerary.days[0].items[0])
    assert [member.place_id for member in members] == [places["鹤鸣茶社"].id]


@pytest.mark.parametrize("query", ["人民公园", "鹤鸣茶社"])
def test_child_evidence_cannot_supply_parent_identity_or_coordinates(sample_itinerary, query):
    itinerary = Itinerary.model_validate(_trip(sample_itinerary))
    attach_map_places(itinerary, _request() + _geo(query, name="人民公园-鹤鸣茶社"))

    assert "人民公园" in itinerary.map_pending
    assert _ledger(itinerary)["人民公园"]["status"] == "pending"
    assert _ledger(itinerary)["人民公园"]["place_id"] is None
    assert all(place.query_name != "人民公园" for place in itinerary.map_places)


@pytest.mark.parametrize("rejection", ["duplicate", "other_city"])
def test_child_ambiguity_and_other_city_results_stay_pending(sample_itinerary, rejection):
    candidates = [{
        "id": "tea-a", "name": "鹤鸣茶社", "location": "104.054,30.659",
        "formatted_address": "上海市黄浦区" if rejection == "other_city" else "成都市青羊区",
        "level": "兴趣点", "type": "餐饮服务;茶艺馆",
    }]
    if rejection == "duplicate":
        candidates.append({**candidates[0], "id": "tea-b", "location": "104.09,30.69"})
    itinerary = Itinerary.model_validate(_trip(sample_itinerary))
    attach_map_places(itinerary, _request() + _geo("人民公园", name="成都人民公园") + _geo("鹤鸣茶社", candidates=candidates))

    assert itinerary.map_pending == ["鹤鸣茶社"]
    assert _ledger(itinerary)["鹤鸣茶社"]["status"] == "pending"
    assert _ledger(itinerary)["人民公园"]["status"] == "verified"


def test_explicit_entrance_stays_one_specific_identity(sample_itinerary):
    title = "成都大熊猫繁育研究基地（西南门）看熊猫"
    query = "成都大熊猫繁育研究基地（西南门）"
    itinerary = Itinerary.model_validate(_trip(sample_itinerary, title))
    messages = [{"role": "user", "content": "去成都，想去熊猫基地。"}]
    attach_map_places(itinerary, messages + _geo(query))

    assert itinerary.days[0].items[0].title == title
    assert [place.query_name for place in itinerary.map_places] == [query]
    assert itinerary.map_pending == []
    assert _ledger(itinerary)[query]["parent_name"] is None
    assert ordered_route_edges(itinerary) == ([], [])


def test_explicit_visit_arrow_keeps_the_parent_to_child_edge(sample_itinerary):
    itinerary = Itinerary.model_validate(_trip(sample_itinerary, "人民公园→鹤鸣茶社"))
    attach_map_places(itinerary, _request() + _geo("人民公园", name="成都人民公园") + _geo("鹤鸣茶社"))

    edges, warnings = ordered_route_edges(itinerary)
    assert not warnings
    assert len(edges) == 1 and edges[0].internal


def test_qualified_parent_is_context_in_the_same_route_chain(sample_itinerary):
    raw = _trip(sample_itinerary, "成都人民公园（鹤鸣茶社）")
    raw["days"][0]["items"].append({
        "title": "宽窄巷子", "kind": "attraction", "time_slot": "16:00-17:00",
        "source": {"kind": "inference"},
    })
    itinerary = Itinerary.model_validate(raw)
    attach_map_places(itinerary, _request() + _geo("成都人民公园", name="人民公园")
                      + _geo("鹤鸣茶社") + _geo("宽窄巷子"))

    edges, warnings = ordered_route_edges(itinerary)
    assert not warnings
    assert [(edge.origin.name, edge.destination.name, edge.internal) for edge in edges] == [
        ("鹤鸣茶社", "宽窄巷子", False),
    ]
    assert {name for name, row in _ledger(itinerary).items() if row["status"] == "verified"} >= {
        "人民公园", "鹤鸣茶社",
    }


def test_unspecified_station_area_activity_is_neither_a_sight_nor_a_route_endpoint(sample_itinerary):
    from agent.itinerary.experience import sight_count
    from agent.maps.places import activity_places

    title = "成都东站附近补充游览（待定）"
    itinerary = Itinerary.model_validate(_trip(sample_itinerary, title))
    attach_map_places(itinerary, [])
    assert itinerary.map_pending == []
    assert ordered_route_edges(itinerary) == ([], [])
    assert sight_count([item.model_dump() for item in itinerary.days[0].items]) == 0
    assert itinerary.days[0].items[0].title == title
    assert activity_places("成都东站附近的塔子山公园")
    assert activity_places("成都东站东广场") == ["成都东站东广场"]


@pytest.mark.asyncio
async def test_completion_queries_parent_and_child_independently(sample_itinerary):
    queries = []

    async def execute(calls):
        results = []
        for call in calls:
            assert call["function"]["name"] == "data__amap_geocode"
            query = json.loads(call["function"]["arguments"])["address"]
            queries.append(query)
            response = _geo(query)[1]
            response["tool_call_id"] = call["id"]
            results.append(response)
        return results

    result = await complete_map_evidence(_trip(sample_itinerary), _request(), execute)

    assert queries == ["人民公园", "鹤鸣茶社"]
    assert result["map_pending"] == []
    assert {place["query_name"] for place in result["map_places"]} == set(queries)


def test_coverage_rebuild_ignores_model_status_and_removed_activity(sample_itinerary):
    raw = _trip(sample_itinerary)
    raw["place_coverage"] = [{
        "name": "不存在的茶社", "parent_name": "人民公园", "status": "verified",
        "place_id": "invented", "day_indexes": [0], "required": True,
    }]
    itinerary = Itinerary.model_validate(raw)
    attach_map_places(itinerary, _request() + _geo("人民公园", name="成都人民公园"))
    assert "不存在的茶社" not in _ledger(itinerary)
    assert _ledger(itinerary)["鹤鸣茶社"]["status"] == "pending"

    itinerary.days[0].items = []
    attach_map_places(itinerary, [])
    assert _ledger(itinerary) == {}


def test_finalizer_discards_invalid_model_coverage_before_schema_validation(sample_itinerary):
    raw = _trip(sample_itinerary)
    raw["place_coverage"] = [{"name": "伪造地点", "status": "model-guessed"}]
    result, issues = finalize_output(raw, _request() + _geo("人民公园", name="成都人民公园"))

    assert not any(issue.startswith("schema_invalid:") for issue in issues)
    ledger = {row["name"]: row for row in result.get("place_coverage", [])}
    assert ledger["人民公园"]["status"] == "verified"
    assert ledger["鹤鸣茶社"]["status"] == "pending"


def test_requested_parent_counts_as_resolved_and_attached_despite_unknown_child(sample_itinerary):
    itinerary = Itinerary.model_validate(_trip(sample_itinerary))
    attach_map_places(itinerary, _request() + _geo("人民公园", name="成都人民公园"))
    report = quality_report({"status": "submitted", "itinerary": itinerary.model_dump(mode="json")}, {"required_places": ["人民公园"]}, [])

    assert report["content"]["requested_places_resolved"] == 1
    assert report["content"]["requested_places_pending"] == 0
    assert report["content"]["requested_places_attached_to_activities"] == 1
    assert report["classification"] == "partial_verified"


def test_evaluator_never_accepts_only_child_evidence_as_requested_parent(sample_itinerary):
    raw = _trip(sample_itinerary)
    raw["map_places"] = [{
        "id": "tea", "name": "人民公园鹤鸣茶社", "query_name": "鹤鸣茶社",
    }]
    raw["days"][0]["items"][0]["place_ids"] = ["tea"]
    raw["map_pending"] = ["人民公园"]
    raw["place_coverage"] = [{"name": "人民公园", "status": "verified", "place_id": "tea"}]
    report = quality_report({"status": "submitted", "itinerary": raw}, {"required_places": ["人民公园"]}, [])

    assert report["content"]["requested_places_resolved"] == 0
    assert report["content"]["requested_places_attached_to_activities"] == 0

