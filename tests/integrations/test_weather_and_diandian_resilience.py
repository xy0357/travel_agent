"""Regression tests for Open-Meteo IPv4-first/HTTP fallback and Diandian timeouts."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent.integrations import diandian
from agent.integrations import mcp as mcp_gateway
from agent.integrations.mcp import MCPGateway, MCPServerConfig, _stdio_env
from agent.planning.research import (
    DIANDIAN_BACKGROUND_TIMEOUT_S,
    DIANDIAN_RESEARCH_TIMEOUT_S,
)


def test_open_meteo_stdio_env_enables_ipv4first(monkeypatch):
    monkeypatch.delenv("NODE_OPTIONS", raising=False)
    env = _stdio_env(MCPServerConfig(alias="open_meteo"))
    assert env is not None
    assert "--dns-result-order=ipv4first" in env.get("NODE_OPTIONS", "")

    rail_env = _stdio_env(MCPServerConfig(alias="rail"))
    assert "--dns-result-order=ipv4first" not in (rail_env or {}).get("NODE_OPTIONS", "")


@pytest.mark.asyncio
async def test_weather_mcp_worker_falls_back_to_direct_http_on_network_error_and_timeout(monkeypatch):
    gateway = MCPGateway([MCPServerConfig(alias="open_meteo", call_timeout_s=5.0)])
    tool = SimpleNamespace(
        name="weather_forecast",
        description="forecast",
        inputSchema={"type": "object", "properties": {"latitude": {"type": "number"}, "longitude": {"type": "number"}}},
        annotations=SimpleNamespace(readOnlyHint=True, idempotentHint=True, destructiveHint=False),
    )
    fake_discovery = SimpleNamespace(list_tools=lambda: asyncio.sleep(0, result=SimpleNamespace(tools=[tool])))
    await gateway._discover(gateway._configs["open_meteo"], fake_discovery)

    async def fake_validate(url: str) -> str:
        return url

    monkeypatch.setattr(mcp_gateway, "_validated_mcp_url", fake_validate)

    http_calls: list[tuple[str, dict]] = []

    class FakeAsyncClient:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return None

        async def get(self, url: str, params: dict | None = None):
            http_calls.append((url, params or {}))
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "daily": {
                        "time": ["2026-11-30"],
                        "weather_code": [1],
                        "temperature_2m_min": [7.0],
                        "temperature_2m_max": [14.0],
                    }
                },
            )

    monkeypatch.setattr(mcp_gateway.httpx, "AsyncClient", FakeAsyncClient)

    class ErrorWorker:
        async def submit(self, _name, _args):
            return SimpleNamespace(
                is_error=True,
                content=[SimpleNamespace(text="timeout of 30000ms exceeded")],
            )

    gateway._workers["open_meteo"] = ErrorWorker()
    spec = gateway.specs()[0]
    res1 = await gateway.call(
        spec,
        {"latitude": 30.65, "longitude": 104.06, "daily": ["weather_code"], "start_date": "2026-11-30", "end_date": "2026-11-30"},
    )
    assert res1["ok"] is True
    assert res1["meta"]["fallback"] == "direct_open_meteo_http"
    assert res1["data"]["daily"]["time"] == ["2026-11-30"]
    assert len(http_calls) == 1

    class TimeoutWorker:
        async def submit(self, _name, _args):
            raise TimeoutError("cold start")

    gateway._workers["open_meteo"] = TimeoutWorker()
    res2 = await gateway.call(spec, {"latitude": 29.65, "longitude": 91.11})
    assert res2["ok"] is True
    assert res2["meta"]["fallback"] == "direct_open_meteo_http"
    assert len(http_calls) == 2


def test_diandian_timeout_layers_preserve_budget_hierarchy():
    assert diandian.INNER_TIMEOUT_S < diandian.TIMEOUT_S
    assert diandian.TIMEOUT_S < diandian.tool_spec().timeout_s
    assert diandian.tool_spec().timeout_s <= DIANDIAN_BACKGROUND_TIMEOUT_S
    assert DIANDIAN_RESEARCH_TIMEOUT_S == 90.0
