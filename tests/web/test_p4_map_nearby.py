"""Tests for P4 nearby 1km POI search provider and POST /api/maps/nearby endpoint."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from agent.maps.provider import search_nearby_pois
from agent.web import maps as web_maps
from agent.web.app import create_app


class _FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=AsyncMock(), response=AsyncMock())

    def json(self) -> dict:
        return self._payload


@pytest.mark.asyncio
async def test_search_nearby_pois_amap_domestic_sorted():
    amap_payload = {
        "status": "1",
        "pois": [
            {
                "id": "p2",
                "name": "知味观·味庄",
                "address": "杨公堤10号",
                "location": "120.1325,30.2391",
                "distance": "640",
                "type": "餐饮服务;中餐厅",
            },
            {
                "id": "p1",
                "name": "楼外楼",
                "address": "孤山路30号",
                "location": "120.1450,30.2512",
                "distance": "210",
                "type": "餐饮服务;杭帮菜",
            },
        ],
    }

    with patch("agent.maps.provider.httpx.AsyncClient") as client_cls:
        client_instance = AsyncMock()
        client_instance.get = AsyncMock(return_value=_FakeResponse(amap_payload))
        client_cls.return_value.__aenter__ = AsyncMock(return_value=client_instance)
        client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

        result = await search_nearby_pois(
            30.2500,
            120.1440,
            category="food",
            radius_m=1000,
            city="杭州",
            destination="杭州",
            api_key="test-amap-key",  # public-scan: synthetic-fixture
        )

    assert result["ok"] is True
    assert result["source"] == "amap"
    assert [it["name"] for it in result["items"]] == ["楼外楼", "知味观·味庄"]
    assert result["items"][0]["distance_m"] == 210
    assert result["items"][0]["coordinate_system"] == "GCJ-02"


@pytest.mark.asyncio
async def test_search_nearby_pois_osm_overseas_fallback():
    osm_payload = {
        "elements": [
            {
                "id": 901,
                "lat": 35.6591,
                "lon": 139.7012,
                "tags": {
                    "name": "Shibuya Coffee",
                    "amenity": "cafe",
                    "addr:street": "Dogenzaka",
                },
            }
        ]
    }

    with patch("agent.maps.provider.httpx.AsyncClient") as client_cls:
        client_instance = AsyncMock()
        client_instance.post = AsyncMock(return_value=_FakeResponse(osm_payload))
        client_cls.return_value.__aenter__ = AsyncMock(return_value=client_instance)
        client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

        result = await search_nearby_pois(
            35.6580,
            139.7016,
            category="cafe",
            destination="东京",
            api_key="",
        )

    assert result["ok"] is True
    assert result["source"] == "osm"
    assert result["items"][0]["name"] == "Shibuya Coffee"
    assert result["items"][0]["coordinate_system"] == "WGS84"
    assert result["items"][0]["distance_m"] > 0


@pytest.mark.asyncio
async def test_search_nearby_pois_graceful_degrade_on_error():
    with patch("agent.maps.provider.httpx.AsyncClient") as client_cls:
        client_instance = AsyncMock()
        client_instance.post = AsyncMock(side_effect=httpx.ConnectTimeout("timeout"))
        client_cls.return_value.__aenter__ = AsyncMock(return_value=client_instance)
        client_cls.return_value.__aexit__ = AsyncMock(return_value=False)

        result = await search_nearby_pois(
            30.2500,
            120.1440,
            category="indoor",
            destination="杭州",
            api_key="",
        )

    assert result["ok"] is False
    assert result["source"] == "fallback"
    assert result["items"] == []
    assert "小红书" in result["degraded_note"]


@pytest.mark.asyncio
async def test_web_map_nearby_route_validation_and_response(tmp_path: Path):
    web_maps._NEARBY_CACHE.clear()
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    fake_result = {
        "ok": True,
        "source": "osm",
        "category": "food",
        "radius_m": 1000,
        "items": [
            {
                "id": "osm-1",
                "name": "老字号面馆",
                "address": "河坊街12号",
                "category": "food",
                "distance_m": 180,
                "geo": {"latitude": 30.241, "longitude": 120.168},
                "coordinate_system": "WGS84",
                "source": "osm",
                "type_label": "美食小吃",
            }
        ],
    }

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            bad = await client.post("/api/maps/nearby", json={"lat": 200, "lng": 120})
            assert bad.status_code == 400

            with patch("agent.web.maps.search_nearby_pois", new=AsyncMock(return_value=fake_result)):
                ok = await client.post(
                    "/api/maps/nearby",
                    json={"lat": 30.24, "lng": 120.167, "category": "food", "destination": "杭州"},
                )
            assert ok.status_code == 200
            body = ok.json()
            assert body["ok"] is True
            assert body["items"][0]["name"] == "老字号面馆"
    finally:
        await app.state.run_manager.shutdown()
