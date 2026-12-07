"""Reference foreign-exchange rate lookup with 24h caching and static fallback."""

from __future__ import annotations

import asyncio
import math
import os
import socket
import time
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx

from agent.security import (
    make_pinned_async_transport,
    order_pinned_ips,
    resolve_and_validate_outbound_url,
    validate_outbound_url,  # noqa: F401
)

# Static reference rates: code -> (unit_base, cny_per_base).
STATIC_CNY_PER_BASE: dict[str, tuple[int, float]] = {
    "JPY": (100, 4.7),
    "KRW": (100, 0.52),
    "THB": (100, 21.0),
    "SGD": (1, 5.4),
    "MYR": (1, 1.65),
    "IDR": (100, 0.045),
    "VND": (100, 0.028),
    "HKD": (1, 0.93),
    "MOP": (1, 0.9),
    "TWD": (100, 22.5),
    "EUR": (1, 7.85),
    "GBP": (1, 9.2),
    "CHF": (1, 8.2),
    "USD": (1, 7.25),
    "CAD": (1, 5.2),
    "AUD": (1, 4.75),
    "NZD": (1, 4.3),
    "AED": (1, 1.97),
}

_FX_UPSTREAM_URL = "https://open.er-api.com/v6/latest/CNY"
_FX_FAILURE_TTL_S = 60
_FX_CACHE: dict[str, Any] = {}
_FX_LOCK = asyncio.Lock()
_REAL_ASYNC_CLIENT = httpx.AsyncClient
_REAL_HTTPX_HANDLE_ASYNC_REQUEST = httpx.AsyncHTTPTransport.handle_async_request


def _resolve_host(host: str) -> list[str]:
    return [info[4][0] for info in socket.getaddrinfo(host, None) if info[4]]


def _cache_is_fresh(cached_at: Any, cached_payload: Any, *, now: float, cache_ttl_s: int) -> bool:
    if not isinstance(cached_at, (int, float)) or not isinstance(cached_payload, dict):
        return False
    effective_ttl = (
        min(cache_ttl_s, _FX_FAILURE_TTL_S)
        if cached_payload.get("source") == "static_fallback"
        else cache_ttl_s
    )
    return now - float(cached_at) < effective_ttl


def _static_payload() -> dict[str, Any]:
    return {
        "base": "CNY",
        "source": "static_fallback",
        "updated_at": datetime.now(UTC).isoformat(),
        "disclaimer": "参考汇率仅作预算换算，实际结算以银行或卡组织实时牌价为准。",
        "rates": {
            code: {"unit_base": unit_base, "cny_per_base": cny_val, "source": "static_fallback", "updated_at": None}
            for code, (unit_base, cny_val) in STATIC_CNY_PER_BASE.items()
        },
    }


async def _default_fetcher() -> dict[str, Any]:
    target_url, pinned_ips = await asyncio.to_thread(
        resolve_and_validate_outbound_url, _FX_UPSTREAM_URL, resolve=_resolve_host
    )
    client_kwargs: dict[str, Any] = {
        "timeout": 4.0,
        "trust_env": False,
        "follow_redirects": False,
    }
    if pinned_ips and httpx.AsyncClient is _REAL_ASYNC_CLIENT:
        host = (urlsplit(target_url).hostname or "").rstrip(".").lower()
        if host:
            client_kwargs["transport"] = make_pinned_async_transport(
                httpx.AsyncHTTPTransport,
                pinned_ips={host: order_pinned_ips(pinned_ips)},
                resolve=_resolve_host,
                real_base_handler=_REAL_HTTPX_HANDLE_ASYNC_REQUEST,
            )
    async with httpx.AsyncClient(**client_kwargs) as client:
        response = await client.get(target_url)
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {}


async def get_fx_rates(
    *,
    refresh: bool = False,
    fetcher: Any = None,
    cache_ttl_s: int = 86_400,
) -> dict[str, Any]:
    """Return CNY-based reference exchange rates with live fetch + static fallback."""
    now = time.monotonic()
    cached_at = _FX_CACHE.get("ts")
    cached_payload = _FX_CACHE.get("payload")
    if not refresh and _cache_is_fresh(cached_at, cached_payload, now=now, cache_ttl_s=cache_ttl_s):
        return cached_payload

    async with _FX_LOCK:
        now = time.monotonic()
        cached_at = _FX_CACHE.get("ts")
        cached_payload = _FX_CACHE.get("payload")
        if not refresh and _cache_is_fresh(cached_at, cached_payload, now=now, cache_ttl_s=cache_ttl_s):
            return cached_payload

        # Avoid unintended live network requests during offline pytest runs unless a fetcher is injected.
        if fetcher is None and os.getenv("PYTEST_CURRENT_TEST"):
            payload = _static_payload()
            _FX_CACHE["ts"] = now
            _FX_CACHE["payload"] = payload
            return payload

        active_fetcher = fetcher or _default_fetcher
        try:
            raw = await active_fetcher()
            upstream_rates = raw.get("rates") if isinstance(raw, dict) else None
            if not isinstance(upstream_rates, dict) or not upstream_rates:
                raise ValueError("missing upstream rates")
            merged_rates: dict[str, dict[str, Any]] = {}
            fetched_at = datetime.now(UTC).isoformat()
            live_hits = 0
            for code, (unit_base, fallback_cny) in STATIC_CNY_PER_BASE.items():
                foreign_per_cny = upstream_rates.get(code)
                if (
                    isinstance(foreign_per_cny, (int, float))
                    and not isinstance(foreign_per_cny, bool)
                    and math.isfinite(float(foreign_per_cny))
                    and float(foreign_per_cny) > 0
                ):
                    cny_per_base = round(unit_base / float(foreign_per_cny), 4)
                    if math.isfinite(cny_per_base) and cny_per_base > 0:
                        merged_rates[code] = {
                            "unit_base": unit_base,
                            "cny_per_base": cny_per_base,
                            "source": "live_reference",
                            "updated_at": fetched_at,
                        }
                        live_hits += 1
                        continue
                merged_rates[code] = {
                    "unit_base": unit_base,
                    "cny_per_base": fallback_cny,
                    "source": "static_fallback",
                    "updated_at": None,
                }
            payload = {
                "base": "CNY",
                "source": "live_reference" if live_hits > 0 else "static_fallback",
                "updated_at": datetime.now(UTC).isoformat(),
                "disclaimer": "参考汇率仅作预算换算，实际结算以银行或卡组织实时牌价为准。",
                "rates": merged_rates,
            }
        except Exception:  # noqa: BLE001 - FX lookup must degrade to static reference rates
            payload = _static_payload()

        _FX_CACHE["ts"] = time.monotonic()
        _FX_CACHE["payload"] = payload
        return payload
