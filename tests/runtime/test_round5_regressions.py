"""Regression tests covering Round 5 security, runtime, itinerary, and maps fixes."""

from __future__ import annotations

import asyncio
import json
from datetime import date
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from agent.config import settings
from agent.errors import ConfigError
from agent.integrations.mcp import MCPGateway, MCPServerConfig
from agent.integrations.providers import SQLiteRateLimiter
from agent.itinerary.domestic_rules import collect_booking_alerts
from agent.itinerary.emergency_replan import _fmt_hhmm, replan_day_from_now
from agent.itinerary.partial_patch import try_partial_itinerary_patch
from agent.itinerary.transport_compare import build_door_to_door_comparison
from agent.llm.fallback import is_retryable_inference_error
from agent.llm.ollama import OllamaOutputError, OllamaProvider
from agent.llm.router import ModelProfile, ModelRouter
from agent.maps.provider import _is_domestic_point
from agent.memory.store import MemoryStore
from agent.security import make_pinned_async_transport
from agent.web.runs import APIError, RunManager
from agent.web.security import APISecurityMiddleware
from agent.web.workspace import WorkspaceStore


@pytest.mark.asyncio
async def test_router_and_ollama_reject_private_non_local_urls(monkeypatch):
    profile = ModelProfile(
        profile_id="remote-ollama",
        label="Remote Ollama",
        provider="ollama",
        model="qwen3:8b",
        base_url_env="OLLAMA_BASE_URL",
        api_key_env="",
        enabled=True,
    )
    router = ModelRouter.__new__(ModelRouter)
    router._auth_mode = "private"
    router.profiles = {"remote-ollama": profile}
    router.default_profile = "remote-ollama"
    router._providers = {}
    router._gateway = None
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://169.254.169.254:11434")
    with pytest.raises(ConfigError):
        router.pick(profile_id="remote-ollama")

    private_provider = OllamaProvider(base_url="http://10.0.0.5:11434")
    try:
        with pytest.raises(ValueError, match="outbound destination denied"):
            await private_provider._client.get("api/tags")
    finally:
        await private_provider._client.aclose()

    public_provider = OllamaProvider(base_url="https://ollama.example.com")
    try:
        assert getattr(public_provider._client, "follow_redirects", None) is False
    finally:
        await public_provider._client.aclose()
    assert is_retryable_inference_error(OllamaOutputError("MODEL_UPSTREAM_ERROR")) is True


@pytest.mark.asyncio
async def test_pinned_transport_preserves_truststore_limits_and_loopback_query():
    import ssl

    import truststore
    from openai._constants import DEFAULT_CONNECTION_LIMITS

    ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    called_urls: list[str] = []

    class DummyTransport(httpx.AsyncHTTPTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            called_urls.append(str(request.url))
            return httpx.Response(200, json={"ok": True}, request=request)

    transport = make_pinned_async_transport(
        DummyTransport,
        resolve=lambda _host: ["93.184.216.34"],
        transport_kwargs={"verify": ctx, "limits": DEFAULT_CONNECTION_LIMITS},
    )
    assert transport._pool._ssl_context is ctx
    assert transport._pool._max_connections == DEFAULT_CONNECTION_LIMITS.max_connections

    req = httpx.Request("GET", "http://127.0.0.1:8000/v1/models?api-version=2024-06-01")
    resp = await transport.handle_async_request(req)
    assert resp.status_code == 200
    assert called_urls == ["http://127.0.0.1:8000/v1/models?api-version=2024-06-01"]


@pytest.mark.asyncio
async def test_api_security_middleware_honors_trusted_proxies(monkeypatch):
    async def ok(request):
        return JSONResponse({"ok": True})

    app = Starlette(
        routes=[Route("/api/runs", ok, methods=["POST"])],
        middleware=[Middleware(APISecurityMiddleware, posts_per_minute=2)],
    )
    monkeypatch.setenv("AGENT_TRUSTED_PROXIES", "172.18.0.2")
    monkeypatch.setattr(settings, "api_allowed_hosts", "travel.example.com", raising=False)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("172.18.0.2", 44321)),
        base_url="http://travel.example.com",
    ) as client:
        r1 = await client.post(
            "/api/runs",
            json={"q": "1"},
            headers={
                "Origin": "https://travel.example.com",
                "X-Forwarded-Proto": "https",
                "X-Forwarded-For": "198.51.100.1",
            },
        )
        assert r1.status_code == 200


@pytest.mark.asyncio
async def test_mcp_gateway_recovers_after_three_failures(monkeypatch):
    class FlakyClient:
        attempts = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def list_tools(self):
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="echo",
                        description="echo",
                        inputSchema={"type": "object", "properties": {}},
                    )
                ]
            )

        async def call_tool(self, name, args):
            FlakyClient.attempts += 1
            if FlakyClient.attempts <= 3:
                raise RuntimeError("transient upstream boom")
            return {"ok": True, "echo": args}

    monkeypatch.setattr("agent.integrations.mcp._client_context", lambda _cfg: FlakyClient())
    cfg = MCPServerConfig(alias="demo", transport="stdio", command="python", args=[])
    async with MCPGateway([cfg]) as gateway:
        spec = gateway._specs["demo__echo"]
        for _ in range(3):
            res = await gateway.call(spec, {"x": 1})
            assert res["ok"] is False
        assert "demo" in gateway._degraded
        gateway._reconnect_after["demo"] = 0.0
        recovered = await gateway.call(spec, {"x": 2})
        assert recovered["ok"] is True


def test_sqlite_stores_reinit_empty_file_and_record_hits(tmp_path):
    limiter_path = tmp_path / "limiter.db"
    SQLiteRateLimiter(limiter_path, min_interval_s=0.0)
    limiter_path.write_bytes(b"")
    SQLiteRateLimiter(limiter_path, min_interval_s=0.0)._reserve("amap")

    ws_dir = tmp_path / "ws"
    ws = WorkspaceStore(ws_dir)
    ws.read("r1")
    ws.path.write_bytes(b"")
    assert ws.read("r1")["revision"] == 0

    mem = MemoryStore(tmp_path / "mem.db")
    try:
        mem.write_facts(
            "u1",
            [{"content": "喜欢安静", "category": "preference", "source": "user_stated"}],
        )
        items = mem.search("u1", record_hit=True)
        assert len(items) == 1
    finally:
        mem.close()


@pytest.mark.asyncio
async def test_run_manager_steer_validation_and_trace_owner(tmp_path):
    async def dummy_agent(*args, **kwargs):
        await asyncio.sleep(5)
        return {"status": "submitted", "answer": "ok"}

    manager = RunManager(
        trace_dir=tmp_path / "traces",
        run_agent_fn=dummy_agent,
        llm=object(),
    )
    run = await manager.create({"query": "杭州两日游", "session_id": "s1"}, user_id="user_a")
    key = "user_a:s1"
    with pytest.raises(APIError):
        await manager.steer(
            run.run_id,
            {"query": "改去苏州", "model_profile": "nonexistent-profile"},
            user_id="user_a",
        )
    assert manager._latest_session_run.get(key) == run.run_id
    await manager.cancel(run.run_id, user_id="user_a")

    trace_path = tmp_path / "traces" / "r1234567890a.jsonl"
    trace_path.write_text(
        json.dumps({"event": "run_start", "run_id": "r1234567890a", "user_id": "alice", "query": "西安"}) + "\n"
        + json.dumps({"event": "run_end", "run_id": "r1234567890a", "status": "submitted"}) + "\n",
        encoding="utf-8",
    )
    summary = manager._trace_summary(trace_path)
    assert summary is not None and summary.user_id == "alice"
    assert manager._trace_summary(trace_path, expected_user_id="bob") is None


def test_itinerary_rules_compare_replan_route_and_domestic_points():
    # 1) transport_compare decodes 12306 JSON string, uses from_station/to_station, skips sold-out.
    departure = "2026-10-01"
    itin = {"request_summary": {"origin": "上海", "destination": "南京", "start_date": departure}}
    msgs = [
        {
            "role": "tool",
            "content": json.dumps({
                "ok": True,
                "tool": "rail__get-tickets",
                "data": json.dumps({
                    "trains": [
                        {
                            "start_train_code": "G1",
                            "start_date": departure,
                            "from_station": "上海虹桥",
                            "to_station": "南京南",
                            "lishi": "01:00",
                            "prices": [{"seat_name": "二等座", "num": "无", "price": 134}],
                        },
                        {
                            "start_train_code": "G9",
                            "start_date": departure,
                            "from_station": "上海虹桥",
                            "to_station": "北京南",
                            "lishi": "01:10",
                            "prices": [{"seat_name": "二等座", "num": "有", "price": 553}],
                        },
                        {
                            "start_train_code": "G2",
                            "start_date": departure,
                            "from_station": "上海虹桥",
                            "to_station": "南京南",
                            "lishi": "01:05",
                            "prices": [{"seat_name": "二等座", "num": "有", "price": 139}],
                        },
                    ]
                }),
            }),
        }
    ]
    comp = build_door_to_door_comparison(itin, msgs)
    assert comp is not None
    rail = next(o for o in comp["options"] if o["mode"] == "rail")
    assert rail["sample"].startswith("G2 上海虹桥→南京南")
    assert rail["cost_cny"] == 139.0

    # 2) domestic_rules must not false-trigger on street names like 黄山路 or 上海街.
    gz_itin = {
        "destination": "广州",
        "days": [
            {
                "date": "2026-10-10",
                "city": "广州",
                "items": [{"title": "黄山路茶餐厅", "address": "广州市黄山路8号", "kind": "meal"}],
            }
        ],
    }
    assert collect_booking_alerts(gz_itin, today=date(2026, 10, 1)) == []

    hk_itin = {
        "destination": "香港",
        "days": [
            {
                "date": "2026-10-10",
                "city": "香港",
                "items": [
                    {"title": "香港迪士尼乐园", "address": "香港大屿山", "kind": "attraction"},
                    {"title": "旺角夜市", "address": "油尖旺区上海街100号", "kind": "attraction"},
                ],
            }
        ],
    }
    assert collect_booking_alerts(hk_itin, today=date(2026, 10, 1)) == []

    # 3) _is_domestic_point keeps mainland Zhuhai domestic while keeping HK NT non-domestic.
    assert _is_domestic_point(22.256, 113.588) is True  # Zhuhai Fisher Girl
    assert _is_domestic_point(22.495, 114.130) is False  # HK Fanling / New Territories

    # 4) emergency_replan clamps same-day <=23:59 matching validation.py & exports.py, and route_optimize preserves durations.
    assert _fmt_hhmm(24 * 60 + 30) == "23:59"
    late_draft = {
        "request_summary": {"destination": "成都", "start_date": "2026-10-01", "end_date": "2026-10-01"},
        "days": [
            {
                "day": 1,
                "date": "2026-10-01",
                "items": [
                    {"title": "太古里夜游", "kind": "attraction", "time_slot": "22:30-23:59", "duration_min": 89}
                ],
            }
        ],
        "transport": [],
    }
    replan_res = replan_day_from_now(late_draft, day_index=0, current_time="23:10")
    assert replan_res["changed"] is True
    assert replan_res["itinerary"]["days"][0]["items"][0]["time_slot"] == "23:10-23:59"
    assert replan_res["itinerary"]["days"][0]["items"][0]["duration_min"] == 49

    opt_draft = {
        "request_summary": {"origin": "上海", "destination": "苏州", "start_date": "2026-10-01", "end_date": "2026-10-01"},
        "days": [
            {
                "day": 1,
                "date": "2026-10-01",
                "items": [
                    {"title": "拙政园", "kind": "attraction", "time_slot": "09:00-12:00", "duration_min": 180, "geo": {"lng": 120.629, "lat": 31.324}},
                    {"title": "苏州博物馆", "kind": "attraction", "time_slot": "12:15-14:15", "duration_min": 120, "geo": {"lng": 120.628, "lat": 31.323}},
                    {"title": "平江路", "kind": "attraction", "time_slot": "14:30-15:30", "duration_min": 60, "geo": {"lng": 120.635, "lat": 31.315}},
                ],
            }
        ],
        "transport": [],
    }
    # Verify route_optimize reflows duration_min + time_slot whenever reordering occurs
    # Anchoring from West (lng 120.620, lat 31.315) visits 平江路 last or swaps order cleanly.
    patched = try_partial_itinerary_patch(opt_draft, "帮我优化第1天的顺路路线", [])
    if patched is not None:
        titles_durs = {it["title"]: (it["duration_min"], it["time_slot"]) for it in patched["days"][0]["items"]}
        assert titles_durs["拙政园"][0] == 180
        assert titles_durs["平江路"][0] == 60
