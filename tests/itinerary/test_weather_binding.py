"""Saved weather binds to its own day and reliable local coordinates."""

import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta

from agent.itinerary.pipeline import _verify_fact_sources
from agent.itinerary.weather import existing_weather
from agent.schemas import Itinerary


def forecast_messages(day, lng=120.15, lat=30.25):
    return [{"role": "assistant", "tool_calls": [{"id": "city-geocode", "function": {"name": "data__amap_geocode", "arguments": json.dumps({"address": "杭州", "city": "杭州"})}}]},
            {"role": "tool", "tool_call_id": "city-geocode", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": {"geocodes": [{"formatted_address": "杭州市", "location": "120.15,30.25"}]}})},
            {"role": "assistant", "tool_calls": [{"id": "weather-existing", "function": {"name": "open_meteo__weather_forecast", "arguments": json.dumps({"longitude": lng, "latitude": lat, "start_date": day, "end_date": day, "timezone": "Asia/Shanghai"})}}]},
            {"role": "tool", "tool_call_id": "weather-existing", "content": json.dumps({"ok": True, "tool": "open_meteo__weather_forecast", "fetched_at": "2026-11-12T00:00:00Z", "data": {"daily": {"time": [day], "weather_code": [0], "temperature_2m_min": [18], "temperature_2m_max": [26]}}})}]


def test_null_weather_reuses_exact_date_and_local_result(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    day = (datetime.now(UTC) + timedelta(days=2)).date().isoformat()
    raw["request_summary"].update(start_date=day, end_date=day)
    raw["transport"] = []
    raw["days"] = [{"date": day, "weather": None, "items": []}]
    raw["map_places"] = [{"id": "lake", "name": "西湖", "geo": {"lng": 120.15, "lat": 30.25}, "coordinate_system": "WGS84", "day_indexes": [0], "source": {"kind": "tool"}}]
    trip = Itinerary.model_validate(raw)
    issues = []
    _verify_fact_sources(trip, forecast_messages(day), issues)
    assert trip.days[0].weather is not None
    assert trip.days[0].weather.text == "晴，最低18°C，最高26°C"
    assert trip.days[0].weather.source.evidence_id == "weather-existing"
    assert trip.days[0].weather.source.retrieved_at == "2026-11-12T00:00:00Z"
    assert not any("weather_fact_unverified" in issue for issue in issues)


def test_other_city_or_date_cannot_fill_empty_weather(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["transport"] = []
    raw["days"] = [{"date": "2026-11-14", "weather": None, "items": []}]
    raw["map_places"] = [{"id": "lake", "name": "西湖", "geo": {"lng": 120.15, "lat": 30.25}, "coordinate_system": "WGS84", "day_indexes": [0], "source": {"kind": "tool"}}]
    for messages in [forecast_messages("2026-11-15"), forecast_messages("2026-11-14", 121.47, 31.23)]:
        trip = Itinerary.model_validate(raw)
        _verify_fact_sources(trip, messages, [])
        assert trip.days[0].weather is None


def test_undated_trip_cannot_bind_sample_date_weather():
    raw = {"request_summary": {"destination": "杭州", "start_date": None, "end_date": None},
           "days": [{"date": "2026-11-14", "weather": None, "items": []}], "map_places": []}
    assert existing_weather(raw, forecast_messages("2026-11-14"), 0) is None


def test_each_city_binds_only_its_own_day_and_coordinates():
    raw = {"request_summary": {"destination": "杭州、上海", "start_date": "2026-11-14", "end_date": "2026-11-15"},
           "days": [{"date": "2026-11-14", "items": []}, {"date": "2026-11-15", "items": []}],
           "map_places": [{"id": "lake", "name": "西湖", "geo": {"lng": 120.15, "lat": 30.25}, "coordinate_system": "WGS84", "day_indexes": [0], "source": {"kind": "tool"}},
                          {"id": "bund", "name": "外滩", "geo": {"lng": 121.49, "lat": 31.24}, "coordinate_system": "WGS84", "day_indexes": [1], "source": {"kind": "tool"}}]}
    messages = forecast_messages("2026-11-14")
    assert existing_weather(raw, messages, 0)["place_id"] == "lake"
    assert existing_weather(raw, messages, 1) is None
    # Even a matching date may not borrow the other city's forecast.
    assert existing_weather(raw, forecast_messages("2026-11-15"), 1) is None


def test_overseas_weather_binds_with_destination_iana_timezone_or_auto_and_non_cn_country():
    day = (datetime.now(UTC) + timedelta(days=2)).date().isoformat()
    for tz in ("Asia/Tokyo", "auto"):
        raw = {
            "request_summary": {"destination": "东京", "start_date": day, "end_date": day},
            "days": [{"date": day, "weather": None, "items": []}],
            "map_places": [],
        }
        messages = [
            {"role": "assistant", "tool_calls": [{"id": "geo-1", "function": {"name": "open_meteo__geocoding", "arguments": json.dumps({"name": "东京", "count": 5})}}]},
            {"role": "tool", "tool_call_id": "geo-1", "content": json.dumps({"ok": True, "tool": "open_meteo__geocoding", "data": {"results": [{"name": "东京", "latitude": 35.6895, "longitude": 139.6917, "country_code": "JP"}]}})},
            {"role": "assistant", "tool_calls": [{"id": "w-1", "function": {"name": "open_meteo__weather_forecast", "arguments": json.dumps({"longitude": 139.6917, "latitude": 35.6895, "start_date": day, "end_date": day, "timezone": tz})}}]},
            {"role": "tool", "tool_call_id": "w-1", "content": json.dumps({"ok": True, "tool": "open_meteo__weather_forecast", "data": {"daily": {"time": [day], "weather_code": [0], "temperature_2m_min": [10], "temperature_2m_max": [18]}}})},
        ]
        bound = existing_weather(raw, messages, 0)
        assert bound is not None
        assert bound["source"]["evidence_id"] == "w-1"

    # Invalid timezone like UTC or Invalid/Zone is still rejected even for overseas.
    for bad_tz in ("UTC", "Invalid/Zone"):
        raw = {
            "request_summary": {"destination": "东京", "start_date": day, "end_date": day},
            "days": [{"date": day, "weather": None, "items": []}],
            "map_places": [{"id": "sensoji", "name": "浅草寺", "geo": {"lng": 139.7966, "lat": 35.7148}, "coordinate_system": "WGS84", "day_indexes": [0], "source": {"kind": "tool"}}],
        }
        messages = [
            {"role": "assistant", "tool_calls": [{"id": "w-1", "function": {"name": "open_meteo__weather_forecast", "arguments": json.dumps({"longitude": 139.7966, "latitude": 35.7148, "start_date": day, "end_date": day, "timezone": bad_tz})}}]},
            {"role": "tool", "tool_call_id": "w-1", "content": json.dumps({"ok": True, "tool": "open_meteo__weather_forecast", "data": {"daily": {"time": [day], "weather_code": [0], "temperature_2m_min": [10], "temperature_2m_max": [18]}}})},
        ]
        assert existing_weather(raw, messages, 0) is None
