"""Single-day weather updates use tools without regenerating a saved trip."""

import asyncio
import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from agent.web.app import create_app
from agent.web.research import atomic_json, refresh_facts, revision
from agent.web.runs import RunRecord


class WeatherRegistry:
    def __init__(self, day):
        self.day, self.calls = day, []
        self.started, self.release = asyncio.Event(), asyncio.Event()
        self.release.set()
        self.fail = False
        self.daily = None

    def get(self, name):
        return name == "open_meteo__weather_forecast"

    async def execute(self, name, args, **kwargs):
        self.calls.append((name, args))
        self.started.set()
        await self.release.wait()
        daily = self.daily if self.daily is not None else {"time": [self.day], "weather_code": [0], "temperature_2m_min": [18], "temperature_2m_max": [26]}
        return json.dumps({"ok": not self.fail, "tool": name, "meta": {"fetched_at": datetime.now(UTC).isoformat()}, "data": {"daily": daily}})


@pytest.fixture
def weather_app(tmp_path, sample_itinerary, monkeypatch):
    monkeypatch.delenv("AGENT_RUN_DB_PATH", raising=False)
    day = (datetime.now(UTC) + timedelta(hours=8, days=2)).date().isoformat()
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(start_date=day, end_date=day)
    raw["days"] = [{"date": day, "weather": None, "items": []}, {"date": day, "weather": None, "items": []}]
    raw["map_places"] = [{"id": "lake", "name": "西湖", "geo": {"lng": 120.15, "lat": 30.25}, "coordinate_system": "WGS84", "source": {"kind": "tool"}, "day_indexes": [0]}]
    registry = WeatherRegistry(day)
    app = create_app(trace_dir=tmp_path, registry_factory=lambda: registry, memory_factory=lambda: None)
    record = RunRecord("weather-test", "杭州一日游", "weather-session", "local-user", status="submitted", itinerary=raw,
                       itinerary_path=tmp_path / "weather-test.itinerary.json", messages_path=tmp_path / "weather-test.messages.json")
    atomic_json(record.itinerary_path, raw)
    atomic_json(record.messages_path, [])
    app.state.run_manager.records[record.run_id] = record
    body = {"action": "weather", "day_index": 0, "date": day, "place_id": "lake", "base_revision": revision(raw), "request_id": "a" * 32}
    return app, record, registry, body


@pytest.mark.asyncio
async def test_single_day_weather_persists_only_target_and_evidence(weather_app):
    app, record, registry, body = weather_app
    before = deepcopy(record.itinerary)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/runs/weather-test/research", json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["applied"] is True and result["run_id"] == "weather-test"
        weather = record.itinerary["days"][0]["weather"]
        assert weather["text"] == "晴，最低18°C，最高26°C" and weather["temp_min"] == 18
        assert weather["source"]["evidence_id"] and weather["source"]["retrieved_at"]
        assert weather["place_id"] == "lake"
        before["days"][0]["weather"] = weather
        assert record.itinerary == before
        assert json.loads(record.itinerary_path.read_text(encoding="utf-8")) == before
        assert len(json.loads(record.messages_path.read_text(encoding="utf-8"))) == 2
        repeated = await client.post("/api/runs/weather-test/research", json=body)
        assert repeated.status_code == 200, repeated.text
    assert len(registry.calls) == 1
    assert registry.calls[0] == ("open_meteo__weather_forecast", {"latitude": 30.25, "longitude": 120.15, "start_date": body["date"], "end_date": body["date"], "timezone": "Asia/Shanghai", "daily": ["weather_code", "temperature_2m_max", "temperature_2m_min"]})


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["unknown_date", "distant_date", "other_day_place", "multiple_cities", "nearby_cities", "missing_coordinates", "stale_revision"])
async def test_invalid_weather_target_never_calls_providers(weather_app, case):
    app, record, registry, body = weather_app
    raw = record.itinerary
    if case == "unknown_date":
        raw["request_summary"]["start_date"] = None
    elif case == "distant_date":
        distant = (datetime.now(UTC) + timedelta(days=30)).date().isoformat()
        raw["request_summary"].update(start_date=distant, end_date=distant)
        raw["days"][0]["date"] = body["date"] = distant
    elif case == "other_day_place":
        raw["map_places"][0]["day_indexes"] = [1]
    elif case in {"multiple_cities", "nearby_cities"}:
        raw["map_places"].append({**deepcopy(raw["map_places"][0]), "id": "second-city", "name": "另一城市", "geo": {"lng": 121.47, "lat": 31.23} if case == "multiple_cities" else {"lng": 120.45, "lat": 30.25}})
        body.pop("place_id")
    elif case == "missing_coordinates":
        raw["map_places"] = []
        body.pop("place_id")
    atomic_json(record.itinerary_path, raw)
    body["base_revision"] = "old" if case == "stale_revision" else revision(raw)
    before = deepcopy(raw)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/runs/weather-test/research", json=body)
    assert response.status_code in {400, 409, 422}, response.text
    assert registry.calls == [] and record.itinerary == before


@pytest.mark.asyncio
async def test_duplicate_queries_share_work_and_late_result_does_not_overwrite(weather_app):
    app, record, registry, body = weather_app
    registry.release.clear()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        first = asyncio.create_task(client.post("/api/runs/weather-test/research", json=body))
        await registry.started.wait()
        second = asyncio.create_task(client.post("/api/runs/weather-test/research", json={**body, "request_id": "b" * 32}))
        await asyncio.sleep(0)
        newer = deepcopy(record.itinerary)
        newer["answer"] = "行程已更新"
        atomic_json(record.itinerary_path, newer)
        registry.release.set()
        replies = await asyncio.gather(first, second)
    assert [reply.status_code for reply in replies] == [409, 409]
    assert len(registry.calls) == 1
    assert json.loads(record.itinerary_path.read_text(encoding="utf-8")) == newer


@pytest.mark.asyncio
async def test_provider_failure_preserves_weather_and_can_retry(weather_app):
    app, record, registry, body = weather_app
    registry.fail = True
    before = deepcopy(record.itinerary)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        failed = await client.post("/api/runs/weather-test/research", json=body)
        assert failed.status_code == 502, failed.text
        assert record.itinerary == before
        registry.fail = False
        retried = await client.post("/api/runs/weather-test/research", json=body)
        assert retried.status_code == 200, retried.text
    assert len(registry.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("timestamp_location", ["envelope", "saved_source"])
async def test_weather_reuses_existing_local_evidence_without_provider_call(weather_app, timestamp_location):
    app, record, registry, body = weather_app
    args = {"longitude": 120.15, "latitude": 30.25, "start_date": body["date"], "end_date": body["date"], "timezone": "Asia/Shanghai"}
    messages = [{"role": "assistant", "tool_calls": [{"id": "original-weather", "function": {"name": "open_meteo__weather_forecast", "arguments": json.dumps(args)}}]},
                {"role": "tool", "tool_call_id": "original-weather", "content": json.dumps({"ok": True, "tool": "open_meteo__weather_forecast", "meta": {"fetched_at": "2026-11-12T01:00:00Z"}, "data": {"daily": {"time": [body["date"]], "weather_code": [3], "temperature_2m_min": [18], "temperature_2m_max": [26]}}})}]
    if timestamp_location == "saved_source":
        envelope = json.loads(messages[-1]["content"])
        envelope["meta"] = {}
        messages[-1]["content"] = json.dumps(envelope)
        record.itinerary["days"][0]["weather"] = {"text": "阴", "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "original-weather", "retrieved_at": "2026-11-12T01:00:00Z"}}
        atomic_json(record.itinerary_path, record.itinerary)
        body["base_revision"] = revision(record.itinerary)
    atomic_json(record.messages_path, messages)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/runs/weather-test/research", json=body)
    assert response.status_code == 200, response.text
    assert record.itinerary["days"][0]["weather"]["source"]["evidence_id"] == "original-weather"
    assert record.itinerary["days"][0]["weather"]["source"]["retrieved_at"] == "2026-11-12T01:00:00Z"
    assert registry.calls == []


@pytest.mark.asyncio
async def test_legacy_full_refresh_does_not_assign_one_city_to_other_days(weather_app):
    _, record, registry, _ = weather_app
    raw = deepcopy(record.itinerary)
    raw["map_places"].append({**deepcopy(raw["map_places"][0]), "id": "bund", "name": "外滩", "geo": {"lng": 121.49, "lat": 31.24}, "day_indexes": [1]})
    raw["request_summary"]["destination"] = "杭州、上海"
    raw["days"][0]["items"] = [{"title": "西湖", "place_ids": ["lake"], "source": {"kind": "inference"}}]
    raw["days"][1]["items"] = [{"title": "外滩", "place_ids": ["bund"], "source": {"kind": "inference"}}]

    async def execute(name, args):
        return json.loads(await registry.execute(name, args))

    after, notes = await refresh_facts(raw, [], execute, ["weather"])
    assert registry.calls == []
    assert after["days"] == raw["days"]
    assert any("逐日" in note for note in notes)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["temperature", "nonfinite_code", "reversed_temperatures"])
async def test_malformed_weather_is_not_persisted_as_a_success(weather_app, invalid):
    app, record, registry, body = weather_app
    registry.daily = {"time": [body["date"]], "weather_code": [float("inf") if invalid == "nonfinite_code" else 0],
                      "temperature_2m_min": ["unknown" if invalid == "temperature" else 30 if invalid == "reversed_temperatures" else 18], "temperature_2m_max": [26]}
    before = deepcopy(record.itinerary)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/runs/weather-test/research", json=body)
    assert response.status_code == 502, response.text
    assert record.itinerary == before
