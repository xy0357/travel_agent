"""M4 contract tests for integrations, maps, routing, quotas, and MCP hardening."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import time
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest

from agent.integrations import (
    diandian,
    flights,
    fx,
    guide_search,
    mcp,
    quota,
    registry,
)
from agent.integrations.hotels import select_hotel
from agent.integrations.mcp import MCPGateway, MCPServerConfig, load_server_configs
from agent.integrations.providers import ProviderMeta, ProviderResult
from agent.integrations.quotes import TravelQuoteProvider, _source_url
from agent.integrations.registry import _safe_source_url
from agent.maps import enrichment
from agent.maps import provider as map_provider
from agent.maps.navigation import gcj02_to_wgs84
from agent.maps.provider import AMapProvider, search_nearby_pois


@pytest.mark.asyncio
async def test_externalized_amap_route_restored_for_optimization_cache_and_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_itinerary: dict[str, Any]
) -> None:
    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(tmp_path))
    large_steps = [
        {"instruction": f"沿西湖景区第{i}段步行向前" + ("x" * 120), "distance_m": 100, "duration_s": 80}
        for i in range(60)
    ]
    route_payload_1 = {
        "mode": "transit",
        "routes": [
            {"duration_s": 1200, "distance_m": 4000, "walking_distance_m": 1800, "fare_cny": 4, "segments": [{"walking": {"steps": large_steps}, "buslines": []}]},
            {"duration_s": 1500, "distance_m": 3000, "walking_distance_m": 400, "fare_cny": 4, "segments": [{"walking": {"steps": large_steps}, "buslines": []}]},
        ],
    }
    raw_text = json.dumps(route_payload_1, ensure_ascii=False)
    assert len(raw_text) > 8_000
    ref = registry.externalize(raw_text, "data__amap_route", metadata={"tool": "data__amap_route"})
    externalized_envelope = {
        "ok": True,
        "tool": "data__amap_route",
        "data": {"summary": raw_text[:400] + "…", "preview": raw_text[:400]},
        "meta": {"truncated": "externalized", "ref": ref, "fetched_at": datetime.now(UTC).isoformat()},
    }

    # 1. _build_cached_route_messages restores externalized envelopes
    cached_msgs = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-ext-1",
                    "type": "function",
                    "function": {
                        "name": "data__amap_route",
                        "arguments": json.dumps({
                            "origin": "120.12,30.22",
                            "destination": "120.15,30.25",
                            "mode": "transit",
                            "city": "杭州",
                        }),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-ext-1",
            "content": json.dumps(externalized_envelope, ensure_ascii=False),
        },
    ]
    cached_map = enrichment._build_cached_route_messages(cached_msgs)
    assert ("120.120000,30.220000", "120.150000,30.250000", "transit", "杭州") in cached_map

    # 2. complete_map_evidence restores externalized routes BEFORE _select_daily_route_choices
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(destination="杭州", origin=None, travelers=1)
    raw["transport"] = []
    raw["days"][0]["items"] = [
        {"title": "西湖", "time_slot": "09:00-10:30", "kind": "attraction", "source": {"kind": "knowledge"}},
        {"title": "灵隐寺", "time_slot": "11:30-13:30", "kind": "attraction", "source": {"kind": "knowledge"}},
    ]
    route_calls: list[dict[str, Any]] = []

    async def fake_execute(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for call in calls:
            fn = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if fn == "data__amap_geocode":
                loc = "120.120000,30.220000" if "西湖" in args["address"] else "120.150000,30.250000"
                out.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps({
                        "ok": True,
                        "tool": fn,
                        "data": [{"id": args["address"], "name": args["address"], "location": loc, "level": "兴趣点"}],
                    }, ensure_ascii=False),
                })
            else:
                route_calls.append(args)
                out.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(externalized_envelope, ensure_ascii=False),
                })
        return out

    msgs = [{"role": "user", "content": "杭州1天，每日步行不超过1000米，预算1000元"}]
    enriched = await enrichment.complete_map_evidence(raw, msgs, fake_execute)
    assert len(route_calls) == 1
    assert enriched["transport"][0]["duration_min"] == 25  # 1500s -> 25 min (lower walking route chosen!)
    assert enriched["transport"][0]["distance_km"] == 3.0

    # 3. _reusable_generated_route also restores externalized artifacts
    from agent.schemas import Itinerary

    it_obj = Itinerary.model_validate(enriched)
    leg = it_obj.transport[0]
    leg.route_steps.clear()
    leg.alternatives.clear()
    reused = enrichment._reusable_generated_route(leg, it_obj, msgs)
    assert reused is not None and reused[1] == 1


@pytest.mark.asyncio
async def test_overseas_and_mixed_crs_alignment_and_estimation(sample_itinerary: dict[str, Any]) -> None:
    from agent.schemas import Geo, MapPlace, Source

    # Mixed GCJ-02 and WGS84 for the exact same physical point (~500m raw offset, ~0m aligned)
    wgs_lng, wgs_lat = 114.1694, 22.3193
    gcj_lng, gcj_lat = 114.1743, 22.3168  # shifted ~550m; test ~1.45km edge where shift crosses 1.5km
    p_wgs = MapPlace(
        id="p1",
        name="香港起点",
        geo=Geo(lng=wgs_lng, lat=wgs_lat),
        coordinate_system="WGS84",
        source=Source(kind="tool"),
    )
    # Place 1.4km east in WGS84, then shift ~+0.005 deg east in GCJ-02 (~1.9km naive, ~1.4km aligned)
    target_wgs_lng = wgs_lng + 0.0135
    p_gcj = MapPlace(
        id="p2",
        name="香港终点",
        geo=Geo(lng=target_wgs_lng + 0.005, lat=wgs_lat - 0.0025),
        coordinate_system="GCJ-02",
        source=Source(kind="tool"),
    )
    # Without CRS alignment, raw Euclidean distance > 1.5km; aligned WGS84 distance <= 1.5km
    assert enrichment._nearby(p_wgs.geo, p_gcj.geo) is False
    assert enrichment._nearby(p_wgs.geo, p_gcj.geo, first_crs="WGS84", second_crs="GCJ-02") is True
    # Verify _nearby aligns GCJ-02 to WGS84 when CRSs differ
    same_pt_gcj = Geo(lng=120.155, lat=30.248)
    wgs_base_lng, wgs_base_lat = gcj02_to_wgs84(120.155, 30.248)
    same_pt_wgs = Geo(lng=wgs_base_lng + 0.013, lat=wgs_base_lat)
    assert enrichment._nearby(same_pt_gcj, same_pt_wgs, first_crs="GCJ-02", second_crs="WGS84") is True

    # Overseas WGS84 itinerary dispatches via estimate_overseas_route without calling data__amap_route
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(destination="东京", origin=None)
    raw["transport"] = []
    raw["days"][0]["items"] = [
        {"title": "浅草寺", "time_slot": "09:00-11:00", "kind": "attraction", "source": {"kind": "knowledge"}},
        {"title": "东京塔", "time_slot": "13:00-15:00", "kind": "attraction", "source": {"kind": "knowledge"}},
    ]
    route_called: list[Any] = []

    async def fake_execute(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for call in calls:
            fn = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if fn == "data__amap_route":
                route_called.append(args)
                raise AssertionError("overseas WGS84 pairs must not call data__amap_route")
            loc = "139.7967,35.7148" if "浅草寺" in args["address"] else "139.7454,35.6586"
            out.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({
                    "ok": True,
                    "tool": fn,
                    "data": [{
                        "id": f"osm-{args['address']}",
                        "name": args["address"],
                        "location": loc,
                        "level": "兴趣点",
                        "coordinate_system": "WGS84",
                    }],
                }, ensure_ascii=False),
            })
        return out

    enriched = await enrichment.complete_map_evidence(raw, [{"role": "user", "content": "东京1日游"}], fake_execute)
    assert route_called == []
    assert len(enriched["transport"]) == 1
    leg = enriched["transport"][0]
    assert leg["status"] == "pending"
    assert leg["coordinate_system"] == "WGS84"
    assert leg["source"]["kind"] == "inference"
    assert leg["duration_min"] > 0 and leg["distance_km"] > 0
    assert enriched["transport_coverage"][0]["status"] == "pending"
    assert any("WGS84" in note or "估算" in note for note in enriched["unconfirmed"])
    _ = p_wgs, p_gcj, gcj_lng, gcj_lat


@pytest.mark.asyncio
async def test_open_meteo_api_url_ssrf_validated_before_node_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(mcp, "DATA_ROOT", tmp_path)
    cfg_file = tmp_path / "mcp.yaml"
    cfg_file.write_text("servers:\n  - alias: open_meteo\n    command: npx\n", encoding="utf-8")

    # Loopback URL rejected for open_meteo in load_server_configs unless explicit local bridge
    monkeypatch.setenv("OPEN_METEO_API_URL", "http://127.0.0.1:8080")
    monkeypatch.delenv("AGENT_ALLOW_DOCKER_HOST_INTERNAL", raising=False)
    om_cfg = load_server_configs(cfg_file, auth_mode="public")[0]
    assert "OPEN_METEO_API_URL" not in om_cfg.env

    # _client_context rejects loopback and DNS-to-private URLs before spawning Node child
    for bad_url in ("http://127.0.0.1:8080", "http://localhost:8080"):
        bad_cfg = MCPServerConfig(alias="open_meteo", transport="stdio", command="npx", env={"OPEN_METEO_API_URL": bad_url})
        with pytest.raises(ValueError, match="outbound destination denied"):
            async with mcp._client_context(bad_cfg):
                pass

    monkeypatch.setattr(mcp, "_resolve_host", lambda _h: ["10.20.30.40"])
    rebinding_cfg = MCPServerConfig(
        alias="open_meteo",
        transport="stdio",
        command="npx",
        env={"OPEN_METEO_API_URL": "https://weather.example.com"},
    )
    with pytest.raises(ValueError, match="outbound destination denied"):
        async with mcp._client_context(rebinding_cfg):
            pass


def test_select_hotel_flyai_room_count_nonfinite_and_classify_budget_line(sample_itinerary: dict[str, Any]) -> None:
    now_iso = datetime.now(UTC).isoformat()
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(start_date="2026-10-22", end_date="2026-10-24", travelers=4, room_count=2)
    raw["hotel_search"] = {
        "status": "ready",
        "provider": "flyai",
        "fetched_at": now_iso,
        "rooms": 1,
        "nights": 2,
        "check_in": "2026-10-22",
        "check_out": "2026-10-24",
        "offers": [{
            "id": "h1",
            "name": "测试酒店",
            "room_name": "标准间",
            "source_fetched_at": now_iso,
            "total_reference": 600.0,
            "quote": {
                "category": "hotel",
                "status": "exact",
                "currency": "CNY",
                "amount": 300.0,
                "unit": "room_night",
                "quantity": 2,
                "travel_date": "2026-10-22",
                "return_date": "2026-10-24",
                "fetched_at": now_iso,
                "provider_id": "flyai",
                "product_id": "flyai:h1",
                "source_url": "https://example.com/hotel",
                "stale": False,
            },
        }],
    }
    raw["budget_estimate"] = {
        "total_cny": 1000.0,
        "breakdown": [
            {"item": "住宿参考", "amount_cny": 500.0},
            {"item": "备用金（含酒店机动）", "amount_cny": 500.0},
        ],
    }

    # Mismatched room_count (2 vs state.rooms=1) must fail
    with pytest.raises(ValueError, match="房间数"):
        select_hotel(raw, "h1")

    # Matching room_count succeeds and preserves reserve line classified via classify_budget_line
    raw["hotel_search"]["rooms"] = 2
    selected = select_hotel(raw, "h1")
    items = [line["item"] for line in selected["budget_estimate"]["breakdown"]]
    assert "备用金（含酒店机动）" in items
    assert "住宿参考" not in items
    lodging_line = next(line for line in selected["budget_estimate"]["breakdown"] if line["item"] == "住宿参考（税费未确认）")
    assert lodging_line["category"] == "lodging"
    assert selected["budget_estimate"]["total_cny"] == 1100.0

    # Non-finite amount_cny / total_cny rejected
    bad_nan = deepcopy(raw)
    bad_nan["budget_estimate"]["breakdown"][0]["amount_cny"] = float("nan")
    with pytest.raises(ValueError, match="有限"):
        select_hotel(bad_nan, "h1")

    bad_inf = deepcopy(raw)
    bad_inf["budget_estimate"]["total_cny"] = float("inf")
    with pytest.raises(ValueError, match="有限"):
        select_hotel(bad_inf, "h1")


@pytest.mark.asyncio
async def test_amap_provider_cache_meta_overseas_fallback_and_overpass_limiter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AMAP_CACHE_DIR", str(tmp_path / "amap_cache"))

    class RecordingLimiter:
        def __init__(self) -> None:
            self.scopes: list[str] = []

        async def acquire(self, scope: str) -> None:
            self.scopes.append(scope)

    limiter = RecordingLimiter()
    amap = AMapProvider("geo", "test-key", limiter)

    # 1. _read_cache keeps dict | None return while _read_cache_with_meta preserves stored_at in fetch()
    cache_params = {"keywords": "西湖", "city": "杭州", "citylimit": "true", "offset": 10, "page": 1, "extensions": "base"}
    cfile = amap._cache_file("/v3/place/text", cache_params)
    assert cfile is not None
    cfile.parent.mkdir(parents=True, exist_ok=True)
    old_ts = time.time() - 600.0
    cfile.write_text(
        json.dumps({"stored_at": old_ts, "payload": {"status": "1", "pois": [{"id": "p1", "name": "西湖", "location": "120.12,30.22", "type": "风景名胜;湖泊"}]}}),
        encoding="utf-8",
    )
    assert isinstance(amap._read_cache(cfile, 86400), dict)
    meta_entry = amap._read_cache_with_meta(cfile, 86400)
    assert meta_entry is not None and abs(meta_entry[1] - old_ts) < 1e-6

    res_cached = await amap.fetch(address="西湖", city="杭州")
    assert res_cached.ok and res_cached.fetched_at is not None
    assert abs(res_cached.fetched_at.timestamp() - old_ts) < 1.0

    # 2. Empty status="1" overseas geocode falls back to Nominatim
    async def empty_amap_get(path: str, params: dict[str, Any]) -> dict[str, Any]:
        if path.endswith("/place/text"):
            return {"status": "1", "pois": []}
        return {"status": "1", "geocodes": []}

    monkeypatch.setattr(amap, "_get", empty_amap_get)

    class FakeResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> Any:
            return [{"osm_type": "node", "osm_id": 123, "lat": "25.0339", "lon": "121.5645", "name": "台北101", "display_name": "台北101, 台北市", "class": "tourism", "type": "attraction"}]

    class FakeClient:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *a: object) -> None:
            pass

        async def get(self, *a: Any, **kw: Any) -> FakeResp:
            return FakeResp()

        async def post(self, *a: Any, **kw: Any) -> Any:
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"elements": []})

    monkeypatch.setattr(map_provider.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(map_provider, "_resolve_host", lambda _h: ["93.184.216.34"])
    tp_res = await amap.fetch(address="台北101", city="台北")
    assert tp_res.ok and tp_res.data[0]["coordinate_system"] == "WGS84"

    # 3. search_nearby_pois calls limiter.acquire("overpass") on Overpass fallback
    nearby_res = await search_nearby_pois(35.6895, 139.6917, destination="东京", limiter=limiter)
    assert nearby_res["ok"] is True
    assert "overpass" in limiter.scopes


@pytest.mark.asyncio
async def test_search_flights_per_row_resilience(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(flights.settings, "amadeus_enabled", True)
    monkeypatch.setattr(flights.settings, "amadeus_api_key", "key-fixture")
    monkeypatch.setattr(flights.settings, "amadeus_api_secret", "secret-fixture")
    monkeypatch.setattr(flights.settings, "amadeus_environment", "production")

    travel_date = (datetime.now(UTC) + timedelta(days=5)).date()
    req = flights.FlightSearch(origin="SZX", destination="SHA", travel_date=travel_date, travelers=1)
    seg = [{"departure": {"iataCode": "SZX", "at": f"{travel_date.isoformat()}T09:00:00"}, "arrival": {"iataCode": "SHA"}}]
    rows = [
        {"id": "bad-none-gt", "price": {"grandTotal": None, "total": "900.00", "currency": "CNY"}, "travelerPricings": [{"travelerType": "ADULT"}], "itineraries": [{"segments": seg}]},
        {"id": "bad-str-gt", "price": {"grandTotal": "not-a-decimal", "currency": "CNY"}, "travelerPricings": [{"travelerType": "ADULT"}], "itineraries": [{"segments": seg}]},
        {"id": "good-row", "price": {"grandTotal": "1150.00", "currency": "CNY"}, "travelerPricings": [{"travelerType": "ADULT"}], "itineraries": [{"segments": seg}]},
    ]

    class FakeClient:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *a: object) -> None:
            pass

        async def post(self, *a: Any, **kw: Any) -> Any:
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"access_token": "fixture-token"},  # public-scan: synthetic-fixture
            )

        async def get(self, *a: Any, **kw: Any) -> Any:
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"data": rows})

    monkeypatch.setattr(flights.httpx, "AsyncClient", FakeClient)
    state = await flights.search_flights(req)
    assert state["status"] == "ready"
    assert [offer["id"] for offer in state["offers"]] == ["bad-none-gt", "good-row"]


def test_guide_search_cache_key_preserves_durations_and_modifiers() -> None:
    key = guide_search._normalized_guide_cache_key
    assert key("杭州 3日游 必去景点", "杭州", 6) != key("杭州 5日游 必去景点", "杭州", 6)
    assert key("杭州 3日游 必去景点", "杭州", 6) != key("杭州 必去景点", "杭州", 6)
    assert key("杭州 周末旅游", "杭州", 6) != key("杭州 旅游", "杭州", 6)
    assert key("杭州 自由行攻略", "杭州", 6) != key("杭州 攻略", "杭州", 6)
    # Equivalent duration phrasings still normalize cleanly
    assert key("杭州 3日游 必去景点", "杭州", 6) == key("杭州三天必去景点攻略", "杭州", 6)


@pytest.mark.asyncio
async def test_mcp_gateway_recover_worker_rolls_back_specs_on_failed_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = MCPServerConfig(alias="osm", capability=["geo"], public_osm_access=True)
    gw = MCPGateway([cfg])
    gw._entered = True
    old_worker = SimpleNamespace(task=SimpleNamespace(done=lambda: True), close=lambda: asyncio.sleep(0))
    gw._workers["osm"] = old_worker
    gw._degraded.add("osm")
    gw._specs["osm__old_tool"] = mcp.ToolSpec(
        external_name="osm__old_tool", kind="mcp", namespace="osm", real_name="old_tool", description="old", parameters={}
    )
    gw._discovered_counts["osm"] = 1

    class FailingReplacement:
        def __init__(self, gateway: MCPGateway, config: MCPServerConfig) -> None:
            self.gateway = gateway
            self.config = config
            self.ready = asyncio.get_running_loop().create_future()
            self.task = asyncio.create_task(asyncio.sleep(0))

        async def close(self) -> None:
            if not self.task.done():
                self.task.cancel()
                await asyncio.gather(self.task, return_exceptions=True)

    monkeypatch.setattr(mcp, "_ServerWorker", FailingReplacement)

    async def fake_wait(alias: str, worker: Any, **_kw: Any) -> None:
        # Simulate _discover adding a new spec before readiness times out
        gw._specs["osm__partial_new_tool"] = mcp.ToolSpec(
            external_name="osm__partial_new_tool",
            kind="mcp",
            namespace="osm",
            real_name="partial_new_tool",
            description="partial",
            parameters={},
        )
        gw._discovered_counts[alias] = 2
        gw._mark_degraded(alias)
        worker.ready.set_result(False)

    monkeypatch.setattr(gw, "_wait_for_worker_ready", fake_wait)
    await gw._recover_worker("osm")

    assert "osm" in gw._degraded
    assert gw._workers["osm"] is old_worker
    assert "osm__partial_new_tool" not in gw._specs
    assert "osm__old_tool" in gw._specs
    assert gw._discovered_counts["osm"] == 1
    await old_worker.close()


def test_quota_store_memoized_init_and_reinit_on_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "memo_quota.sqlite3"
    connect_calls: list[Path] = []
    real_connect = sqlite3.connect

    def spy_connect(path: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        connect_calls.append(Path(path))
        return real_connect(path, *args, **kwargs)

    monkeypatch.setattr(quota.sqlite3, "connect", spy_connect)
    quota._INITIALIZED_QUOTA_PATHS.clear()

    s1 = quota.get_quota_store(db)
    assert len(connect_calls) == 1
    s2 = quota.get_quota_store(db)
    assert len(connect_calls) == 1  # memoized: no redundant WAL/DDL
    assert s1.path == s2.path

    # Removing the DB file forces re-initialization cleanly
    db.unlink()
    quota.get_quota_store(db)
    assert len(connect_calls) == 2


@pytest.mark.asyncio
async def test_fx_rejects_nonfinite_and_reciprocal_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    fx._FX_CACHE.clear()
    res = await fx.get_fx_rates(
        refresh=True,
        fetcher=lambda: asyncio.sleep(
            0,
            result={"rates": {"JPY": 1e-320, "USD": float("nan"), "EUR": float("inf")}},
        ),
    )
    assert res["source"] == "static_fallback"
    assert res["rates"]["JPY"]["source"] == "static_fallback"
    assert res["rates"]["USD"]["source"] == "static_fallback"
    assert res["rates"]["EUR"]["source"] == "static_fallback"
    fx._FX_CACHE.clear()


@pytest.mark.asyncio
async def test_quotes_naive_fetched_at_and_ipv6_brackets() -> None:
    assert _source_url("https://[2001:db8::1]:8443/hotel?token=abc") == "https://[2001:db8::1]:8443/hotel"
    assert _source_url("https://[2001:db8::1]/hotel") == "https://[2001:db8::1]/hotel"
    assert _safe_source_url("https://[2001:db8::1]:8443/path?x=1") == "https://[2001:db8::1]:8443/path"

    class NaiveDateProvider:
        meta = ProviderMeta("naive_p", "hotel_quote", "T2", 60, 10, 10)

        async def health(self) -> bool:
            return True

        async def fetch(self, **_kwargs: Any) -> ProviderResult:
            return ProviderResult(
                True,
                data={"quotes": [{"category": "hotel", "status": "unknown", "currency": "CNY"}]},
                provider_id="naive_p",
                fetched_at=datetime(2026, 10, 14, 3, 0, tzinfo=UTC).replace(tzinfo=None),  # naive datetime
            )

    provider = TravelQuoteProvider(NaiveDateProvider())
    res = await provider.fetch()
    assert not res.ok
    assert res.error_code == "INVALID_QUOTE_PAYLOAD"

    class NoneDateProvider:
        meta = ProviderMeta("none_p", "hotel_quote", "T2", 60, 10, 10)

        async def health(self) -> bool:
            return True

        async def fetch(self, **_kwargs: Any) -> ProviderResult:
            return ProviderResult(
                True,
                data={"quotes": [{"category": "hotel", "status": "unknown", "currency": "CNY"}]},
                provider_id="none_p",
                fetched_at=None,
            )

    provider2 = TravelQuoteProvider(NoneDateProvider())
    res2 = await provider2.fetch()
    assert res2.ok and res2.fetched_at is not None


@pytest.mark.asyncio
async def test_diandian_timeout_closes_stdin_before_kill(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diandian.settings, "diandian_enabled", True)
    events: list[str] = []

    class FakeStdin:
        def close(self) -> None:
            events.append("stdin_closed")

    class HangProc:
        def __init__(self) -> None:
            self.stdin = FakeStdin()
            self.stdout = asyncio.StreamReader()
            self.stderr = asyncio.StreamReader()
            self.returncode: int | None = None

        async def wait(self) -> int:
            if "killed" in events:
                self.returncode = -9
                return -9
            await asyncio.sleep(5)
            return 0

        def terminate(self) -> None:
            events.append("terminated")

        def kill(self) -> None:
            events.append("killed")
            self.returncode = -9

    async def spawn(*_a: Any, **_kw: Any) -> HangProc:
        return HangProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(diandian, "TIMEOUT_S", 0.05)
    res = await diandian.DiandianProvider(("node", "fake.js")).call(diandian.tool_spec(), {"question": "杭州攻略"})
    assert not res["ok"]
    assert res["error"]["code"] == "DIANDIAN_TIMEOUT"
    assert events[0] == "stdin_closed"
    assert "killed" in events
    assert events.index("stdin_closed") < events.index("killed")
    if os.name != "nt":
        assert events == ["stdin_closed", "terminated", "killed"]
