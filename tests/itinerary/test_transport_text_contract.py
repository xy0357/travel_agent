"""Synthetic route numbers require evidence for the stated endpoints and mode."""

import json

import pytest

from agent.itinerary.pipeline import _verify_local_day_transport_sources
from agent.schemas import DayItem, Geo, Itinerary, MapPlace, Source, TransportItem
from tests.conftest import tool_call


def itinerary_with_tip(sample_itinerary, *, kind="transport", source="knowledge"):
    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.transport = []
    itinerary.transport_coverage = []
    itinerary.days[0].items = [DayItem(
        title="虹桥站→豫园（步行）" if kind == "transport" else "豫园", kind=kind,
        time_slot="09:00-09:30", duration_min=30,
        tips="虹桥站步行至豫园约2公里，预计30分钟；携带雨具。",
        source=Source(kind=source, tool="data__amap_route" if source == "tool" else None,
                      evidence_id="route-synthetic" if source == "tool" else None,
                      note="查询返回1800秒、2000米" if source == "tool" else None))]
    return itinerary


def add_route(itinerary, *, correct_endpoint=True, mode="walking"):
    itinerary.map_places = [
        MapPlace(id="start", name="虹桥站", geo=Geo(lng=121.49, lat=31.24), source=Source(kind="tool")),
        MapPlace(id="end", name="豫园", geo=Geo(lng=121.50, lat=31.23), source=Source(kind="tool")),
    ]
    itinerary.transport = [TransportItem(mode=mode, from_name="虹桥站", to_name="豫园", day_index=0,
        duration_min=30, distance_km=2, summary="对应路线约2公里、30分钟",
        source=Source(kind="tool", tool="data__amap_route", evidence_id="route-synthetic",
                      note="查询返回1800秒、2000米"))]
    return [tool_call("route-synthetic", "data__amap_route", {"mode": mode,
                "origin": "121.49,31.24" if correct_endpoint else "121.48,31.24",
                "destination": "121.50,31.23"}),
            {"role": "tool", "tool_call_id": "route-synthetic", "content": json.dumps({
                "ok": True, "tool": "data__amap_route", "data": {"mode": mode, "routes": [{
                    "duration_s": 1800, "distance_m": 2000, "geometry": "121.49,31.24;121.50,31.23"}]}})}]


@pytest.mark.parametrize("kind,source", [("transport", "knowledge"), ("attraction", "inference"), ("transport", "tool")])
def test_unsupported_traffic_numbers_are_removed_but_advice_and_planned_occupancy_remain(sample_itinerary, kind, source):
    itinerary = itinerary_with_tip(sample_itinerary, kind=kind, source=source)
    _verify_local_day_transport_sources(itinerary, [], [])
    item = itinerary.days[0].items[0]
    assert "2公里" not in item.tips and "30分钟" not in item.tips
    assert "携带雨具" in item.tips and "待核验" in item.tips
    assert item.time_slot == "09:00-09:30" and item.duration_min == 30
    assert item.source.kind != "tool"


@pytest.mark.parametrize("correct_endpoint,mode", [(False, "walking"), (True, "transit")])
def test_unrelated_endpoint_or_mode_does_not_prove_day_item_walking_claim(sample_itinerary, correct_endpoint, mode):
    itinerary = itinerary_with_tip(sample_itinerary, source="tool")
    messages = add_route(itinerary, correct_endpoint=correct_endpoint, mode=mode)
    _verify_local_day_transport_sources(itinerary, messages, [])
    item = itinerary.days[0].items[0]
    assert item.source.kind == "knowledge"
    assert "2公里" not in item.tips and "30分钟" not in item.tips
    assert "携带雨具" in item.tips


def test_corresponding_route_preserves_verified_traffic_prose(sample_itinerary):
    itinerary = itinerary_with_tip(sample_itinerary, source="tool")
    messages = add_route(itinerary)
    _verify_local_day_transport_sources(itinerary, messages, [])
    item = itinerary.days[0].items[0]
    assert item.source.kind == "tool"
    assert "2公里" in item.tips and "30分钟" in item.tips


def test_non_transport_numbers_are_not_removed_from_sight_advice(sample_itinerary):
    itinerary = itinerary_with_tip(sample_itinerary, kind="attraction")
    item = itinerary.days[0].items[0]
    item.tips = "提前30分钟预约入园；携带雨具。"
    _verify_local_day_transport_sources(itinerary, [], [])
    assert item.tips == "提前30分钟预约入园；携带雨具。"
def test_transport_tips_preserve_meal_and_rest_time(sample_itinerary):
    from agent.itinerary.pipeline import _qualify_local_traffic_tips
    from agent.schemas import DayItem, Itinerary

    item = DayItem(title="步行至西湖", tips="携带雨具；午餐休息30分钟。",
                   source={"kind": "inference"})
    _qualify_local_traffic_tips(item, Itinerary.model_validate(sample_itinerary), 0, [])
    assert item.tips == "携带雨具；午餐休息30分钟。"


def test_transport_tips_qualify_travel_without_erasing_rest(sample_itinerary):
    from agent.itinerary.pipeline import _qualify_local_traffic_tips
    from agent.schemas import DayItem, Itinerary

    item = DayItem(title="步行至西湖", tips="步行约2公里后休息30分钟。",
                   source={"kind": "inference"})
    _qualify_local_traffic_tips(item, Itinerary.model_validate(sample_itinerary), 0, [])
    assert "2公里" not in item.tips
    assert "休息30分钟" in item.tips

