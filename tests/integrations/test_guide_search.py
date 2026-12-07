"""Offline unit tests for multi-backend public guide search."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from agent.integrations import guide_search
from agent.integrations.guide_search import (
    GuideSearchProvider,
    guide_search_configuration,
    guide_search_spec,
)


def _fake_client(handler):
    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def post(self, url: str, *, json: dict[str, Any] | None = None, headers: dict[str, str] | None = None):
            return await handler("POST", url, params=None, json_body=json, headers=headers or {})

        async def get(self, url: str, *, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None):
            return await handler("GET", url, params=params, json_body=None, headers=headers or {})

    return FakeAsyncClient


@pytest.mark.asyncio
async def test_guide_search_waterfall_bocha_then_tavily_then_wiki(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(guide_search.settings, "guide_search_enabled", True)
    monkeypatch.setattr(guide_search.settings, "bocha_api_key", "bocha-demo-placeholder")
    monkeypatch.setattr(guide_search.settings, "tavily_api_key", "tavily-demo-placeholder")
    monkeypatch.setattr(guide_search.settings, "external_quota_db", str(tmp_path / "quota.sqlite3"))
    monkeypatch.setattr(guide_search.settings, "tavily_monthly_limit", 1000)
    monkeypatch.setattr(guide_search, "_resolve_host", lambda _host: ["93.184.216.34"])

    calls: list[str] = []

    async def handler(method, url, *, params, json_body, headers):
        calls.append(url)
        if "bochaai.com" in url:
            return httpx.Response(503, request=httpx.Request(method, url))
        if "tavily.com" in url:
            assert json_body["api_key"] == "tavily-demo-placeholder"
            return httpx.Response(
                200,
                json={
                    "answer": "成都必去大熊猫基地、宽窄巷子与锦里；携带 Bearer demo-secret 时应被脱敏。",
                    "results": [
                        {
                            "title": "成都三日游经典路线",
                            "url": "https://example.test/chengdu-guide",
                            "content": "第一天大熊猫基地与宽窄巷子，第二天青城山都江堰。",
                        }
                    ],
                },
                request=httpx.Request(method, url),
            )
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(guide_search.httpx, "AsyncClient", _fake_client(handler))
    provider = GuideSearchProvider(cache_dir=tmp_path / "cache")
    res = await provider.fetch(query="成都三日游攻略", destination="成都", days=3, limit=5)
    assert res.ok
    assert any("bochaai.com" in u for u in calls)
    assert any("tavily.com" in u for u in calls)
    assert res.data["backend"] == "tavily"
    assert res.data["items"][0]["title"] == "成都三日游经典路线"
    assert "demo-secret" not in res.data["answer"]

    # Cache hit skips network cleanly
    prev_calls = len(calls)
    cached = await provider.fetch(query="成都三日游攻略", destination="成都", days=3, limit=5)
    assert cached.ok
    assert len(calls) == prev_calls
    assert cached.data["items"][0]["url"] == "https://example.test/chengdu-guide"


@pytest.mark.asyncio
async def test_guide_search_zero_key_wikivoyage_and_wikipedia_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(guide_search.settings, "guide_search_enabled", True)
    monkeypatch.setattr(guide_search.settings, "bocha_api_key", "")
    monkeypatch.setattr(guide_search.settings, "tavily_api_key", "")
    monkeypatch.setattr(guide_search, "_resolve_host", lambda _host: ["93.184.216.34"])

    async def handler(method, url, *, params, json_body, headers):
        if "zh.wikivoyage.org" in url:
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {"title": "杭州", "snippet": "<b>西湖</b>与灵隐寺是必游核心。", "timestamp": "2026-01-01T00:00:00Z"},
                        ]
                    }
                },
                request=httpx.Request(method, url),
            )
        if "zh.wikipedia.org" in url:
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {"title": "杭州西湖", "snippet": "国家5A级风景区。", "timestamp": "2026-01-02T00:00:00Z"},
                        ]
                    }
                },
                request=httpx.Request(method, url),
            )
        return httpx.Response(200, json={"query": {"search": []}}, request=httpx.Request(method, url))

    monkeypatch.setattr(guide_search.httpx, "AsyncClient", _fake_client(handler))
    provider = GuideSearchProvider(cache_dir=tmp_path / "cache2")
    res = await provider.fetch(query="杭州两日游攻略", destination="杭州", days=2, limit=5)
    assert res.ok
    assert res.data["backend"] == "wikivoyage_zh"
    titles = [item["title"] for item in res.data["items"]]
    assert "杭州" in titles
    assert "<b>" not in res.data["items"][0]["snippet"]


@pytest.mark.asyncio
async def test_guide_search_cache_expiry_ssrf_and_disabled(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(guide_search.settings, "guide_search_enabled", False)
    disabled_provider = GuideSearchProvider(cache_dir=tmp_path / "cache3")
    disabled_res = await disabled_provider.fetch(query="苏州", destination="苏州")
    assert not disabled_res.ok
    assert disabled_res.error_code == "GUIDE_SEARCH_DISABLED"

    cfg_off = guide_search_configuration()
    assert cfg_off["enabled"] is False
    assert cfg_off["backend"] == "disabled"

    monkeypatch.setattr(guide_search.settings, "guide_search_enabled", True)
    monkeypatch.setattr(guide_search.settings, "bocha_api_key", "")
    monkeypatch.setattr(guide_search.settings, "tavily_api_key", "")
    # SSRF private IP blocked before network call
    monkeypatch.setattr(guide_search, "_resolve_host", lambda _host: ["127.0.0.1"])
    provider = GuideSearchProvider(cache_dir=tmp_path / "cache4")
    blocked = await provider.fetch(query="苏州攻略", destination="苏州")
    assert not blocked.ok
    assert blocked.error_code == "GUIDE_SEARCH_UNAVAILABLE"

    # Expired cache ignored (48h TTL)
    cache_file = provider._cache_file({"destination": "苏州", "topic": "classic", "limit": 6})
    assert cache_file is not None
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps({"stored_at": time.time() - (49 * 3600), "payload": {"items": [{"title": "旧缓存"}], "answer": "old"}}),
        encoding="utf-8",
    )
    assert provider._read_cache(cache_file) is None

    spec = guide_search_spec()
    assert spec.external_name == "data__guide_search"
    assert spec.capability == "search"
    _ = SimpleNamespace


@pytest.mark.asyncio
async def test_guide_search_normalized_city_cache_monthly_quota_and_run_guard(tmp_path: Path, monkeypatch):
    key = guide_search._normalized_guide_cache_key
    assert key("杭州西湖攻略", "杭州", 5) != key("杭州灵隐攻略", "杭州", 5)
    from agent.integrations.quota import QuotaStore
    from agent.runtime.guard import RunGuard

    quota_db = tmp_path / "tavily_q.sqlite3"
    monkeypatch.setattr(guide_search.settings, "guide_search_enabled", True)
    monkeypatch.setattr(guide_search.settings, "bocha_api_key", "")
    monkeypatch.setattr(guide_search.settings, "tavily_api_key", "tavily-demo-placeholder")
    monkeypatch.setattr(guide_search.settings, "external_quota_db", str(quota_db))
    monkeypatch.setattr(guide_search.settings, "tavily_monthly_limit", 1)
    monkeypatch.setattr(guide_search, "_resolve_host", lambda _host: ["93.184.216.34"])

    calls: list[str] = []

    async def handler(method, url, *, params, json_body, headers):
        calls.append(url)
        return httpx.Response(
            200,
            json={"answer": "成都精选攻略", "results": [{"title": "成都", "url": "https://example.test/cd", "content": "熊猫与宽窄巷子"}]},
            request=httpx.Request(method, url),
        )

    monkeypatch.setattr(guide_search.httpx, "AsyncClient", _fake_client(handler))
    provider = GuideSearchProvider(cache_dir=tmp_path / "norm_cache")
    first = await provider.fetch(query="成都 3日游攻略", destination="成都", limit=5)
    assert first.ok and len(calls) == 1
    assert QuotaStore(quota_db).get_count("tavily", "month") == 1

    # Rephrased same-duration classic guide for same destination hits normalized cache with 0 extra quota
    second = await provider.fetch(query="成都 3天怎么玩景点推荐", destination="成都", limit=5)
    assert second.ok and len(calls) == 1
    assert QuotaStore(quota_db).get_count("tavily", "month") == 1

    # RunGuard enforces Tavily <= 10/run and FlyAI <= 6/run
    monkeypatch.setattr("agent.runtime.guard.settings.guide_search_calls_max_per_run", 10)
    monkeypatch.setattr("agent.runtime.guard.settings.flyai_calls_max_per_run", 6)
    guard = RunGuard()
    g_spec = guide_search_spec()
    for i in range(10):
        assert guard.check_tool_call(g_spec, {"query": f"city-{i}"})["allow"] is True
    assert guard.check_tool_call(g_spec, {"query": "city-11"})["code"] == "TOOL_BUDGET_EXCEEDED"
