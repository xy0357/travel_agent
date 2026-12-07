"""Unit tests for FX caching, locking, short failure TTL, and outbound URL validation."""

from __future__ import annotations

import asyncio
from datetime import datetime

import pytest

from agent.integrations import fx


@pytest.fixture(autouse=True)
def clear_fx_cache():
    fx._FX_CACHE.clear()
    yield
    fx._FX_CACHE.clear()


@pytest.mark.asyncio
async def test_fx_lock_deduplicates_concurrent_refresh():
    calls = 0

    async def slow_fetcher():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.03)
        return {"rates": {"JPY": 20.0, "USD": 0.14}}

    results = await asyncio.gather(
        fx.get_fx_rates(fetcher=slow_fetcher),
        fx.get_fx_rates(fetcher=slow_fetcher),
        fx.get_fx_rates(fetcher=slow_fetcher),
    )
    assert calls == 1
    assert all(res["source"] == "live_reference" for res in results)
    assert all(res["rates"]["JPY"]["cny_per_base"] == pytest.approx(5.0) for res in results)


@pytest.mark.asyncio
async def test_fx_partial_refresh_keeps_source_and_timestamp_per_currency():
    rates = (await fx.get_fx_rates(
        fetcher=lambda: asyncio.sleep(0, result={"rates": {"USD": 0.14, "EUR": False}}),
    ))["rates"]

    assert rates["USD"]["source"] == "live_reference"
    assert datetime.fromisoformat(rates["USD"]["updated_at"]).utcoffset() is not None
    assert rates["JPY"] == {
        "unit_base": 100, "cny_per_base": 4.7, "source": "static_fallback", "updated_at": None,
    }
    assert rates["EUR"]["source"] == "static_fallback"


@pytest.mark.asyncio
async def test_fx_failure_ttl_is_60s_and_live_ttl_is_24h(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(fx.time, "monotonic", lambda: clock[0])

    async def failing_fetcher():
        raise RuntimeError("upstream unavailable")

    async def live_fetcher():
        return {"rates": {"JPY": 21.0}}

    degraded = await fx.get_fx_rates(fetcher=failing_fetcher)
    assert degraded["source"] == "static_fallback"

    # Within 60s, degraded payload stays cached without re-calling upstream.
    clock[0] = 1059.0
    cached_degraded = await fx.get_fx_rates(fetcher=live_fetcher)
    assert cached_degraded["source"] == "static_fallback"

    # After 60s, degraded payload expires and live fetch succeeds even though cache_ttl_s is 24h.
    clock[0] = 1061.0
    recovered = await fx.get_fx_rates(fetcher=live_fetcher)
    assert recovered["source"] == "live_reference"
    assert recovered["rates"]["JPY"]["cny_per_base"] == pytest.approx(round(100 / 21.0, 4))

    # Live payload remains cached well past 60s (up to 24h).
    clock[0] = 1061.0 + 3600.0
    cached_live = await fx.get_fx_rates(fetcher=failing_fetcher)
    assert cached_live["source"] == "live_reference"


@pytest.mark.asyncio
async def test_fx_validates_outbound_url_and_respects_offline_fetcher(monkeypatch):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(fx, "_FX_UPSTREAM_URL", "http://127.0.0.1:8080/fx")
    with pytest.raises(ValueError, match="outbound destination denied"):
        await fx._default_fetcher()

    # Private DNS resolution is also rejected; get_fx_rates degrades safely to static_fallback.
    monkeypatch.setattr(fx, "_FX_UPSTREAM_URL", "https://fx.internal.example/rates")
    monkeypatch.setattr(fx, "_resolve_host", lambda _host: ["10.0.0.1"])
    degraded = await fx.get_fx_rates(refresh=True)
    assert degraded["source"] == "static_fallback"

    # Explicit offline fetcher bypasses network validation cleanly.
    live = await fx.get_fx_rates(
        refresh=True,
        fetcher=lambda: asyncio.sleep(0, result={"rates": {"EUR": 0.13}}),
    )
    assert live["source"] == "live_reference"
    assert live["rates"]["EUR"]["cny_per_base"] == pytest.approx(round(1 / 0.13, 4))
