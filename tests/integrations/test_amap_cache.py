"""Repeated map questions must not spend the paid quota twice."""

import httpx
import pytest

from agent.maps.provider import AMapProvider


class _CountingLimiter:
    def __init__(self):
        self.acquires = 0

    async def acquire(self, scope: str) -> None:
        self.acquires += 1


@pytest.mark.asyncio
async def test_second_identical_geocode_uses_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("AMAP_CACHE_DIR", str(tmp_path / "cache"))
    calls = []

    def handler(request):
        calls.append(str(request.url))
        return httpx.Response(200, json={
            "status": "1", "info": "OK", "infocode": "10000",
            "geocodes": [{"formatted_address": "上海市黄浦区外滩", "location": "121.49,31.24"}],
        })

    limiter = _CountingLimiter()
    provider = AMapProvider("geo", "k" * 10, limiter)
    real_client = httpx.AsyncClient

    def _client(**kwargs):
        kwargs.pop("transport", None)
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("agent.maps.provider.httpx.AsyncClient", _client)

    first = await provider._get("/v3/geocode/geo", {"address": "外滩", "city": "上海"})
    second = await provider._get("/v3/geocode/geo", {"address": "外滩", "city": "上海"})

    assert first == second
    assert len(calls) == 1, "second identical request must not hit the network"
    assert limiter.acquires == 1


@pytest.mark.asyncio
async def test_failed_response_is_not_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("AMAP_CACHE_DIR", str(tmp_path / "cache"))
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"status": "0", "info": "ENGINE_RESPONSE_DATA_ERROR"})

    provider = AMapProvider("geo", "k" * 10, _CountingLimiter())
    real_client = httpx.AsyncClient

    def _client(**kwargs):
        kwargs.pop("transport", None)
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("agent.maps.provider.httpx.AsyncClient", _client)

    await provider._get("/v3/geocode/geo", {"address": "东方明珠"})
    await provider._get("/v3/geocode/geo", {"address": "东方明珠"})

    assert len(calls) == 2, "a failed lookup must be retried, not pinned by the cache"
