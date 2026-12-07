"""Regression tests for P0/P1/P2 audit remediation across integrations, maps, runtime, and itinerary."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.config import settings
from agent.integrations import diandian, flyai, guide_search, mcp, quota, registry
from agent.itinerary import (
    attractions,
    constraints,
    emergency_replan,
    evidence,
    exports,
    locks,
    pipeline,
    validation,
)
from agent.itinerary.time_slots import shanghai_tz
from agent.maps import enrichment
from agent.maps import provider as maps_provider
from agent.planning import research
from agent.planning.models import PlanStep, StepStatus, TaskPlan
from agent.runtime import direct_tool, worker
from agent.runtime import trace as trace_mod
from agent.schemas import (
    BudgetEstimate,
    BudgetLine,
    Itinerary,
    RequestSummary,
    Source,
    ToolSpec,
)
from agent.storage import db


def test_mcp_stdio_env_resolves_relative_rednote_paths_against_effective_data_root(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(mcp, "PROJECT_ROOT", mcp._DEFAULT_PROJECT_ROOT)
    cfg = mcp.MCPServerConfig(
        alias="rednote",
        env={
            "APPDATA": "artifacts/rednote-appdata",
            "REDNOTE_PROFILE_DIR": "artifacts/rednote-browser",
        },
    )
    env = mcp._stdio_env(cfg)
    assert env is not None
    assert env["APPDATA"] == str((tmp_path / "artifacts" / "rednote-appdata").resolve())
    assert env["REDNOTE_PROFILE_DIR"] == str((tmp_path / "artifacts" / "rednote-browser").resolve())
    assert env["NPM_CONFIG_CACHE"] == str(tmp_path / ".cache" / "npm-rednote")


def test_mcp_public_isolation_and_url_ssrf_rejection(tmp_path, monkeypatch):
    cfg_file = tmp_path / "mcp.yaml"
    cfg_file.write_text(
        "servers:\n"
        "  - alias: open_meteo\n"
        "  - alias: rollinggo\n"
        "    transport: streamable_http\n"
        "    url: https://mcp.rollinggo.cn/mcp\n"
        "    required_env: [ROLLINGGO_API_KEY]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(mcp, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("ROLLINGGO_API_KEY", "test-rollinggo-key")

    user_cfg = {
        "tools": {
            "open_meteo": {"api_url": "http://user:pass@169.254.169.254/latest"},  # public-scan: synthetic-fixture
            "rollinggo": {"url": "http://169.254.169.254/mcp"},
        }
    }
    monkeypatch.setattr("agent.user_settings.load_user_settings", lambda: user_cfg)

    monkeypatch.setattr(mcp.settings, "auth_mode", "private")
    configs = {c.alias: c for c in mcp.load_server_configs(cfg_file)}
    assert "OPEN_METEO_API_URL" not in configs["open_meteo"].env
    assert configs["rollinggo"].url == "https://mcp.rollinggo.cn/mcp"

    # Public mode ignores user_settings completely even with a valid override
    valid_user_cfg = {
        "tools": {
            "open_meteo": {"api_url": "https://weather.example.test"},
            "rollinggo": {"url": "https://custom.rollinggo.example.test/mcp"},
        }
    }
    monkeypatch.setattr("agent.user_settings.load_user_settings", lambda: valid_user_cfg)
    monkeypatch.setattr(mcp.settings, "auth_mode", "public")
    pub_configs = {c.alias: c for c in mcp.load_server_configs(cfg_file)}
    assert "OPEN_METEO_API_URL" not in pub_configs["open_meteo"].env
    assert pub_configs["rollinggo"].url == "https://mcp.rollinggo.cn/mcp"


@pytest.mark.asyncio
async def test_mcp_call_time_disable_and_safe_error_message(monkeypatch):
    gateway = mcp.MCPGateway([mcp.MCPServerConfig(alias="open_meteo")])
    spec = ToolSpec(
        external_name="open_meteo__weather_forecast",
        kind="mcp",
        namespace="open_meteo",
        real_name="weather_forecast",
        description="weather",
        parameters={"type": "object", "properties": {}},
        side_effect="read",
        idempotent=True,
    )
    monkeypatch.setattr(mcp.settings, "disabled_mcp_servers", "open_meteo")
    res = await gateway.call(spec, {"latitude": 30.0, "longitude": 120.0})
    assert res["ok"] is False
    assert res["error"]["code"] == "MCP_DISABLED"
    assert await mcp._direct_open_meteo_forecast(spec, {"latitude": 30.0, "longitude": 120.0}, None) is None

    monkeypatch.setattr(mcp.settings, "disabled_mcp_servers", "")
    class BadErrorClient:
        async def call_tool(self, _name, _args):
            return SimpleNamespace(is_error=True, content=[SimpleNamespace(text="timeout of 30000ms exceeded")])

    gateway._clients["open_meteo"] = BadErrorClient()
    monkeypatch.setattr(
        mcp,
        "_response_envelope",
        lambda s, r: {"ok": False, "tool": s.external_name, "error": {"code": "WEATHER_NETWORK_ERROR"}},
    )
    err_res = await gateway.call(spec, {})
    assert err_res["ok"] is False
    assert err_res["error"]["code"] == "WEATHER_NETWORK_ERROR"


@pytest.mark.asyncio
async def test_diandian_live_toggle_and_live_profile(monkeypatch):
    calls: list[tuple[str, ...]] = []

    async def spawn(*args, **kwargs):
        calls.append(args)
        out, err = asyncio.StreamReader(), asyncio.StreamReader()
        payload = {
            "answer": "西湖建议清晨游览。",
            "sources": [],
            "message_id": "msg-1",
            "conversation_id": "conv-1",
            "query": args[args.index("ask") + 1],
        }
        out.feed_data(json.dumps(payload).encode("utf-8"))
        out.feed_eof()
        err.feed_eof()

        async def wait():
            return 0

        return SimpleNamespace(stdout=out, stderr=err, returncode=0, wait=wait)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(diandian.settings, "rednote_cdp_endpoint", "")
    monkeypatch.setattr(diandian.settings, "diandian_opencli_profile", "")
    monkeypatch.setattr(diandian.settings, "diandian_enabled", False)

    provider = diandian.DiandianProvider(("node", "main.js"), profile=diandian.settings.diandian_opencli_profile)
    disabled = await provider.call(diandian.tool_spec(), {"question": "杭州攻略"})
    assert disabled["ok"] is False
    assert disabled["error"]["code"] == "DIANDIAN_DISABLED"
    assert calls == []

    monkeypatch.setattr(diandian.settings, "diandian_enabled", True)
    monkeypatch.setattr(diandian.settings, "diandian_opencli_profile", "live_prof")
    ok_res = await provider.call(diandian.tool_spec(), {"question": "杭州攻略"})
    assert ok_res["ok"] is True
    assert calls[0][:4] == ("node", "main.js", "--profile", "live_prof")


@pytest.mark.asyncio
async def test_maps_provider_osm_disable_live_key_and_cache_root(tmp_path, monkeypatch):
    class NoopLimiter:
        async def acquire(self, _name: str) -> None:
            return None

    monkeypatch.setattr(maps_provider, "DATA_ROOT", tmp_path)
    monkeypatch.setenv("AMAP_CACHE_DIR", "cache/amap")
    monkeypatch.setattr(maps_provider.settings, "amap_api_key", "test-initial-key")
    p = maps_provider.AMapProvider("geo", "test-initial-key", NoopLimiter())
    cache_path = p._cache_file("/v3/geocode/geo", {"address": "西湖"})
    assert cache_path is not None and cache_path.is_relative_to(tmp_path / "cache" / "amap")

    monkeypatch.setattr(maps_provider.settings, "amap_api_key", "test-rotated-key")
    assert p._effective_api_key() == "test-rotated-key"

    override_p = maps_provider.AMapProvider("geo", "test-explicit-override", NoopLimiter())
    assert override_p._effective_api_key() == "test-explicit-override"

    monkeypatch.setattr(maps_provider.settings, "amap_enabled", False)
    disabled_res = await p.fetch(address="西湖", city="杭州")
    assert disabled_res.ok is False
    assert disabled_res.error_code == "AMAP_DISABLED"

    monkeypatch.setattr(maps_provider.settings, "disabled_mcp_servers", "osm")
    assert await p._nominatim_geocode("Tokyo Tower", "东京") is None

    nearby_disabled = await maps_provider.search_nearby_pois(
        35.6586, 139.7454, api_key="", destination="东京"
    )
    assert nearby_disabled["ok"] is False
    assert nearby_disabled["source"] == "disabled"
    assert nearby_disabled["error_code"] == "NEARBY_SEARCH_DISABLED"


@pytest.mark.asyncio
async def test_artifacts_anchored_to_data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(tmp_path))
    ref = registry.externalize("测试产物内容", "data__guide_search", metadata={"tool": "data__guide_search"})
    assert ref.startswith("artifact://artifacts/")
    files = list((tmp_path / "artifacts").glob("data_guide_search_*.txt"))
    assert len(files) == 1

    from agent.tools_local.planning import read_artifact

    loaded = await read_artifact(ref)
    assert "测试产物内容" in loaded["content"]

    route_file = tmp_path / "artifacts" / "data_amap_route_1234abcd.txt"
    route_file.write_text('{"routes": [{"duration": 10}]}', encoding="utf-8")
    assert evidence._amap_artifact("artifact://artifacts/data_amap_route_1234abcd.txt") is not None


def test_trace_and_db_anchor_to_data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(tmp_path))
    tr = trace_mod.Trace(run_id="r1")
    tr.close()
    assert tr.dir == (tmp_path / "runs").resolve()

    explicit_dir = tmp_path / "explicit_runs"
    tr2 = trace_mod.Trace(run_id="r2", trace_dir=str(explicit_dir))
    tr2.close()
    assert tr2.dir == explicit_dir


@pytest.mark.asyncio
async def test_worker_applies_user_settings_only_in_private_mode(tmp_path, monkeypatch):
    called: list[str] = []
    monkeypatch.setattr("agent.user_settings.apply_user_settings", lambda: called.append("applied"))

    async def fake_build_registry():
        class DummyGateway:
            async def __aexit__(self, *_):
                return None

        return SimpleNamespace(), DummyGateway()

    async def fake_run_agent(*_args, **_kwargs):
        return {"status": "finished", "answer": "ok"}

    monkeypatch.setattr("agent.integrations.setup.build_registry", fake_build_registry)
    monkeypatch.setattr("agent.llm.router.build_run_provider", lambda *_a, **_kw: (object(), "m", "p"))
    monkeypatch.setattr("agent.runtime.orchestrator.run_agent", fake_run_agent)
    monkeypatch.setattr(settings, "memory_enabled", False)

    job = {
        "run_id": "job1",
        "session_id": "sess1",
        "user_id": "local",
        "query": "杭州",
        "model_profile": "p",
        "max_steps": 3,
        "options": {},
    }
    monkeypatch.setattr(settings, "auth_mode", "public")
    await worker.execute_agent(job, lambda: False, trace_dir=tmp_path / "t1")
    assert called == []

    monkeypatch.setattr(settings, "auth_mode", "private")
    await worker.execute_agent(job, lambda: False, trace_dir=tmp_path / "t2")
    assert called == ["applied"]


@pytest.mark.asyncio
async def test_session_reuse_respects_disabled_tools(monkeypatch):
    from agent.runtime.finalization import active_reusable_evidence

    reusable = {
        "destination": "苏州",
        "days": 1,
        "start_date": "2026-10-01",
        "end_date": "2026-10-01",
        "places": ["拙政园"],
        "weather_pairs": [
            (
                {"role": "assistant", "content": "", "tool_calls": [{"id": "w1", "type": "function", "function": {"name": "open_meteo__weather_forecast", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "w1", "content": json.dumps({"ok": True, "tool": "open_meteo__weather_forecast", "data": {"daily": {"time": ["2026-10-01"], "temperature_2m_max": [20], "temperature_2m_min": [12], "weather_code": [1], "precipitation_sum": [0]}}})},
            )
        ],
        "discovery_pairs": [
            (
                {"role": "assistant", "content": "", "tool_calls": [{"id": "g1", "type": "function", "function": {"name": "data__guide_search", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "g1", "content": json.dumps({"ok": True, "tool": "data__guide_search", "data": {"items": [{"title": "拙政园"}]}})},
            ),
            (
                {"role": "assistant", "content": "", "tool_calls": [{"id": "d1", "type": "function", "function": {"name": "data__diandian_ask", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "d1", "content": json.dumps({"ok": True, "tool": "data__diandian_ask", "data": {"answer": "拙政园"}})},
            ),
        ],
        "geo_pairs": [
            (
                {"role": "assistant", "content": "", "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "data__amap_geocode", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "a1", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": []})},
            )
        ],
        "rail_pairs": [
            (
                {"role": "assistant", "content": "", "tool_calls": [{"id": "r1", "type": "function", "function": {"name": "rail__get-tickets", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "r1", "content": json.dumps({"ok": True, "tool": "rail__get-tickets", "data": "[]"})},
            )
        ],
    }

    monkeypatch.setattr(settings, "disabled_mcp_servers", "open_meteo,rail")
    monkeypatch.setattr(settings, "amap_enabled", False)
    monkeypatch.setattr(settings, "guide_search_enabled", False)
    monkeypatch.setattr(settings, "diandian_enabled", False)

    plan = TaskPlan(
        goal="苏州一日游",
        constraints={"destination": "苏州", "days": 1, "start_date": "2026-10-01", "end_date": "2026-10-01"},
        steps=[PlanStep(id="s1", goal="search", capability="search", status=StepStatus.pending)],
    )

    class FakeExec:
        guard = trace = None
        registry = SimpleNamespace(get=lambda _n: None)

        def __init__(self):
            self.messages: list[dict] = []

        async def __call__(self, _name, _args):
            return {"ok": False}

    ex = FakeExec()
    token = active_reusable_evidence.set(reusable)
    try:
        await research.collect_required_facts("苏州一日游\n本次补充：换个餐厅", plan, ex)
    finally:
        active_reusable_evidence.reset(token)

    assert not any(m.get("role") == "tool" for m in ex.messages)
    assert not any("tool_calls" in m for m in ex.messages)


def test_timezone_consistency_and_itinerary_fixes(tmp_path, monkeypatch):
    assert direct_tool._today_local() == datetime.now(shanghai_tz()).date()
    assert quota.period_key("day") == datetime.now(shanghai_tz()).strftime("%Y-%m-%d")

    # No "24:00" emitted in pipeline or validation repairs
    itin = Itinerary(
        answer="ok",
        request_summary=RequestSummary(destination="杭州", travelers=2),
        days=[
            {
                "date": "2026-10-01",
                "items": [
                    {
                        "time_slot": "23:30-23:45",
                        "title": "夜游",
                        "kind": "transport",
                        "duration_min": 30,
                        "source": Source(kind="tool", tool="data__amap_route"),
                    }
                ],
            }
        ],
    )
    pipeline._widen_transport_windows(itin)
    assert itin.days[0].items[0].time_slot == "23:30-23:45"
    overlap_itin = Itinerary(
        answer="ok",
        request_summary=RequestSummary(destination="杭州", travelers=2),
        days=[
            {
                "date": "2026-10-01",
                "items": [
                    {
                        "time_slot": "22:00-23:45",
                        "title": "A",
                        "kind": "attraction",
                        "source": Source(kind="inference"),
                    },
                    {
                        "time_slot": "23:30-23:50",
                        "title": "B",
                        "kind": "attraction",
                        "source": Source(kind="inference"),
                    },
                ],
            }
        ],
    )
    pipeline._resolve_day_item_overlaps(overlap_itin)
    assert not overlap_itin.days[0].items[1].time_slot.endswith("24:00")

    repaired = validation.apply_safe_day_limit_repairs(
        {
            "days": [
                {
                    "items": [
                        {"time_slot": "08:00-22:30", "title": "A", "kind": "attraction", "duration_min": 870, "source": {"kind": "inference"}},
                        {"time_slot": "23:30-23:55", "title": "B", "kind": "attraction", "duration_min": 40, "source": {"kind": "inference"}},
                    ]
                }
            ]
        }
    )
    for item in repaired["days"][0]["items"]:
        assert not item["time_slot"].endswith("24:00")

    # Constraints budget per-person sync
    budget_itin = Itinerary(
        answer="ok",
        request_summary=RequestSummary(destination="杭州", travelers=3),
        budget_estimate=BudgetEstimate(
            total_cny=100.0,
            breakdown=[BudgetLine(item="门票（100元/人）", amount_cny=100.0)],
        ),
    )
    issues: list[str] = []
    constraints._check_budget_total(budget_itin, issues, messages=[], check_accommodation=False)
    line = budget_itin.budget_estimate.breakdown[0]
    assert line.amount_cny == 300.0
    assert line.quantity == 3
    assert line.unit_price_cny == 100.0
    assert line.unit == "人"

    # Leap-year Feb 29 rollover
    assert locks._resolve_month_day(2, 29, today=date(2025, 3, 1)) == "2028-02-29"

    # Attractions holiday exception reuses domestic_rules (2026-02-16 is Spring Festival Monday)
    assert attractions._is_closed_on_visit({"closed_weekdays": [0], "holidays_excepted": True}, date(2026, 2, 16)) is False
    assert attractions._is_closed_on_visit({"closed_weekdays": [0], "holidays_excepted": True}, date(2026, 3, 2)) is True

    # Validation clock vs duration parsing
    assert validation._clock_minutes("25:30") is None
    assert validation._duration_minutes("25:30") == 1530

    # Exports VTIMEZONE included when TZID=Asia/Shanghai is used in overseas booking reminders
    overseas_itin = {
        "request_summary": {"destination": "东京", "start_date": "2026-10-01", "end_date": "2026-10-02"},
        "days": [{"date": "2026-10-01", "items": [{"title": "北京故宫博物院", "kind": "attraction", "time_slot": "09:00-11:00"}]}],
    }
    cal = exports.format_booking_reminders_ics({"run_id": "r1"}, overseas_itin, include_itinerary=True)
    assert "TZID=Asia/Shanghai" in cal.content
    assert "BEGIN:VTIMEZONE" in cal.content and "TZID:Asia/Shanghai" in cal.content

    # Emergency replan preserves late-evening activities
    night_itin = {
        "request_summary": {"destination": "成都"},
        "days": [
            {
                "date": "2026-10-01",
                "items": [
                    {"time_slot": "21:00-22:30", "title": "九眼桥夜景漫步", "kind": "attraction", "duration_min": 90},
                ],
            }
        ],
    }
    replanned = emergency_replan.replan_day_from_now(night_itin, day_index=0, current_time="21:45")
    assert any("九眼桥" in it["title"] for it in replanned["itinerary"]["days"][0]["items"])

    # FlyAI and GuideSearch cache dir anchoring and URL tightening
    monkeypatch.setattr(flyai, "DATA_ROOT", tmp_path)
    monkeypatch.setenv("FLYAI_CACHE_DIR", "cache/flyai")
    fp = flyai.FlyAIProvider(flyai.CAPABILITY_FLIGHT)
    assert fp._cache_file({"a": 1}).is_relative_to(tmp_path / "cache" / "flyai")
    assert flyai._safe_url("https://user:pass@example.com/a") == ""  # public-scan: synthetic-fixture
    assert flyai._safe_url("https://example.com/a\nb") == ""

    monkeypatch.setattr(guide_search, "DATA_ROOT", tmp_path)
    monkeypatch.setenv("GUIDE_SEARCH_CACHE_DIR", "cache/guide")
    gp = guide_search.GuideSearchProvider()
    gc = gp._cache_file({"q": "x"})
    assert gc is not None and gc.is_relative_to(tmp_path / "cache" / "guide")
    assert guide_search._safe_public_url("https://user:pass@example.com/a") == ""  # public-scan: synthetic-fixture
    assert guide_search._safe_public_url("https://example.com/a b") == ""

    # DB path anchored to data_root()
    assert Path(db.DEFAULT_DB_PATH).is_absolute()


@pytest.mark.asyncio
async def test_enrichment_failure_message_adapts_to_route_mode():
    raw_itin = {
        "answer": "ok",
        "request_summary": {"origin": "上海", "destination": "杭州"},
        "map_places": [
            {
                "id": "p1",
                "name": "西湖",
                "geo": {"lat": 30.25, "lng": 120.15},
                "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "e1"},
            },
            {
                "id": "p2",
                "name": "灵隐寺",
                "geo": {"lat": 30.24, "lng": 120.10},
                "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "e2"},
            },
        ],
        "days": [
            {
                "date": "2026-10-01",
                "items": [
                    {"time_slot": "09:00-11:00", "title": "西湖", "place_ids": ["p1"], "kind": "attraction", "source": {"kind": "inference"}},
                    {"time_slot": "11:30-13:00", "title": "灵隐寺", "place_ids": ["p2"], "kind": "attraction", "source": {"kind": "inference"}},
                ],
            }
        ],
    }
    messages = [
        {"role": "user", "name": "user_request", "content": "自驾游杭州一日"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "e1", "type": "function", "function": {"name": "data__amap_geocode", "arguments": '{"address":"西湖","city":"杭州"}'}},
                {"id": "e2", "type": "function", "function": {"name": "data__amap_geocode", "arguments": '{"address":"灵隐寺","city":"杭州"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "e1", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [{"name": "西湖", "formatted_address": "杭州西湖", "location": "120.15,30.25"}]})},
        {"role": "tool", "tool_call_id": "e2", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [{"name": "灵隐寺", "formatted_address": "杭州灵隐寺", "location": "120.10,30.24"}]})},
    ]

    async def fake_execute(calls):
        return [
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(
                    {
                        "ok": False,
                        "tool": call["function"]["name"],
                        "error": {"code": "NO_ROUTE", "message": "no route"},
                    }
                ),
            }
            for call in calls
        ]

    enriched = await enrichment.complete_map_evidence(raw_itin, messages, fake_execute)
    assert any("驾车路线未能核验" in note for note in enriched.get("unconfirmed") or [])


@pytest.mark.asyncio
async def test_re_audit_itinerary_provider_and_path_fixes(tmp_path, monkeypatch):
    import os

    from agent.itinerary import assembler

    # P1 #4: windowed Windows build (sys.stderr is None) passes devnull errlog to stdio_client for non-rail servers.
    monkeypatch.setattr(mcp.sys, "stderr", None)
    captured_errlogs: list[object] = []

    class FakeClient:
        def __init__(self, transport, mode="auto"):
            self.transport = transport

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return None

    import mcp as mcp_sdk

    monkeypatch.setattr(mcp_sdk, "Client", FakeClient)
    monkeypatch.setattr(
        "mcp.client.stdio.stdio_client",
        lambda params, errlog=None: captured_errlogs.append(errlog) or params,
    )
    async with mcp._client_context(mcp.MCPServerConfig(alias="osm", transport="stdio", command="node")):
        pass
    assert len(captured_errlogs) == 1 and getattr(captured_errlogs[0], "name", "") == os.devnull

    # P1 #10: ProviderRouter skips cache & stale_fallback when live is_enabled() toggles OFF.
    from datetime import UTC, datetime

    from agent.integrations.providers import (
        MemoryProviderCache,
        ProviderMeta,
        ProviderResult,
        ProviderRouter,
    )

    enabled_flag = [True]

    class ToggleableProvider:
        def __init__(self):
            self.meta = ProviderMeta(
                id="amap_web",
                capability="geo",
                tier="T1",
                freshness_ttl_s=3600,
                cache_ttl_s=3600,
                quota_per_min=60,
            )
            self.calls = 0

        def is_enabled(self) -> bool:
            return enabled_flag[0]

        async def health(self) -> bool:
            return enabled_flag[0]

        async def fetch(self, **_kw) -> ProviderResult:
            self.calls += 1
            return ProviderResult(True, data={"ok": 1}, provider_id="amap_web", fetched_at=datetime.now(UTC))

    tp = ToggleableProvider()
    router = ProviderRouter({"geo": [tp]}, MemoryProviderCache())
    assert (await router.fetch("geo", address="西湖")).ok is True
    enabled_flag[0] = False
    disabled_res = await router.fetch("geo", address="西湖")
    assert disabled_res.ok is False and disabled_res.error_code == "NO_PROVIDER"

    # P1 #11: assembler._is_sight_closed_on_date honors statutory holidays (e.g. Spring Festival Monday).
    assert assembler._is_sight_closed_on_date("故宫博物院", "北京", "2026-02-16") is False

    # P1 #12: emergency_replan never schedules flex items after evening check-in and preserves ongoing late items.
    day_with_checkin = {
        "request_summary": {"destination": "杭州"},
        "days": [
            {
                "date": "2026-10-01",
                "items": [
                    {"time_slot": "14:00-17:30", "title": "西湖游船", "kind": "attraction", "duration_min": 210},
                    {"time_slot": "17:45-20:45", "title": "灵隐寺", "kind": "attraction", "duration_min": 180},
                    {"time_slot": "21:00-22:00", "title": "办理入住酒店", "kind": "hotel", "duration_min": 60},
                ],
            }
        ],
    }
    res_day = emergency_replan.replan_day_from_now(day_with_checkin, day_index=0, current_time="17:00")
    lingyin = next((it for it in res_day["itinerary"]["days"][0]["items"] if "灵隐寺" in it["title"]), None)
    assert lingyin is None or emergency_replan.parse_time_range(lingyin["time_slot"])[1] <= 21 * 60

    night_ongoing = {
        "request_summary": {"destination": "成都"},
        "days": [
            {
                "date": "2026-10-01",
                "items": [
                    {"time_slot": "20:00-21:20", "title": "到达成都", "kind": "rail", "duration_min": 80},
                    {"time_slot": "20:45-21:30", "title": "锦里夜游", "kind": "attraction", "duration_min": 45},
                ],
            }
        ],
    }
    res_night = emergency_replan.replan_day_from_now(night_ongoing, day_index=0, current_time="21:15")
    assert any("锦里夜游" in it["title"] for it in res_night["itinerary"]["days"][0]["items"])

    # P2 #1: overseas merged booking ICS must NOT emit X-WR-TIMEZONE:Asia/Shanghai.
    overseas_itin = {
        "request_summary": {"destination": "东京", "start_date": "2026-10-01", "end_date": "2026-10-02"},
        "days": [
            {
                "date": "2026-10-01",
                "items": [
                    {
                        "time_slot": "09:00-11:00",
                        "title": "北京故宫博物院",
                        "kind": "attraction",
                    }
                ],
            }
        ],
    }
    ics = exports.format_booking_reminders_ics(
        {"run_id": "overseas1"},
        overseas_itin,
        include_itinerary=True,
        exported_at=datetime(2026, 9, 20, 9, 0, tzinfo=exports.TZ),
    ).content
    assert "BEGIN:VTIMEZONE" in ics and "X-WR-TIMEZONE:Asia/Shanghai" not in ics

    # P2 #2: intent.parse_intent defaults to Asia/Shanghai date regardless of host tz.
    from agent.planning import intent as planning_intent

    parsed_intent = planning_intent.parse_intent("明天去杭州")
    assert parsed_intent["current_date"] == datetime.now(planning_intent.shanghai_tz()).date().isoformat()

    # P2 #8: constraints._check_budget_total sets amount_cny from exact unit_price * travelers.
    from agent.itinerary import constraints

    itin_obj = Itinerary(
        answer="ok",
        request_summary=RequestSummary(origin="上海", destination="杭州", travelers=3),
        days=[],
        budget_estimate=BudgetEstimate(
            total_cny=300.00,
            breakdown=[BudgetLine(item="西溪湿地（100元/人）", amount_cny=100.008)],
        ),
    )
    constraints._check_budget_total(itin_obj, [], check_accommodation=False)
    assert itin_obj.budget_estimate.breakdown[0].amount_cny == 300.0
    assert itin_obj.budget_estimate.breakdown[0].unit_price_cny == 100.0

    # P2 #6: artifacts_dir(), Trace, and RunDatabase obey dynamic TRAVEL_AGENT_DATA_ROOT / chdir.
    from agent import paths as agent_paths
    from agent.runtime.trace import Trace

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TRAVEL_AGENT_DATA_ROOT", raising=False)
    assert agent_paths.artifacts_dir() == Path("artifacts")
    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(tmp_path / "dyn_root"))
    assert db.RunDatabase().path == (tmp_path / "dyn_root" / "data" / "run_jobs.db").resolve()
    tr = Trace(run_id="t1")
    tr.close()
    assert tr.dir == (tmp_path / "dyn_root" / "runs").resolve()


@pytest.mark.asyncio
async def test_round3_provider_quota_and_itinerary_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import io
    import time
    from datetime import date

    from agent.config import settings
    from agent.integrations.flights import AmadeusFlightProvider
    from agent.integrations.flyai import FlyAIProvider
    from agent.integrations.providers import MemoryProviderCache, ProviderRouter
    from agent.integrations.quota import QuotaStore
    from agent.itinerary import (
        attractions,
        constraints,
        domestic_rules,
        emergency_replan,
    )
    from agent.schemas import BudgetEstimate, BudgetLine, Itinerary, RequestSummary

    # P1 #8: QuotaStore follows dynamic TRAVEL_AGENT_DATA_ROOT override.
    dyn = tmp_path / "quota_root"
    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(dyn))
    qs = QuotaStore()
    assert qs.path == (dyn / "data" / "external_quotas.sqlite3").resolve()

    # P1 #9: Disabled FlyAI & non-production Amadeus never serve stale_fallback from cache.
    fly = FlyAIProvider(capability="flyai_poi", api_key="example-flyai-key")  # public-scan: synthetic-fixture
    monkeypatch.setattr(settings, "flyai_enabled", False)
    res_fly = await fly.fetch(destination="杭州")
    assert res_fly.ok is False and res_fly.error_code == "FLYAI_DISABLED"

    cache = MemoryProviderCache()
    monkeypatch.setattr(settings, "amadeus_enabled", True)
    monkeypatch.setattr(settings, "amadeus_api_key", "example-key")  # public-scan: synthetic-fixture
    monkeypatch.setattr(settings, "amadeus_api_secret", "example-secret")  # public-scan: synthetic-fixture
    monkeypatch.setattr(settings, "amadeus_environment", "test")
    ama = AmadeusFlightProvider()
    assert ama.is_enabled() is False
    res_ama = await ama.fetch(origin="SHA", destination="BKK", travel_date="2026-10-01", travelers=1)
    assert res_ama.ok is False and res_ama.error_code == "AMADEUS_DISABLED"
    pr = ProviderRouter({"flyai_poi": [fly], "flight_quote": [ama]}, cache=cache)
    out_fly = await pr.fetch("flyai_poi", destination="杭州")
    assert out_fly.error_code == "NO_PROVIDER"
    out_ama = await pr.fetch("flight_quote", origin="SHA", destination="BKK", travel_date="2026-10-01", travelers=1)
    assert out_ama.error_code == "NO_PROVIDER"

    # P1 #7 + P2 #7: arrival rail does not wipe afternoon sights, return rail enforces 45-min buffer cleanly, smooth 20:50 vs 21:00 cutoff.
    arr_itin = {
        "request_summary": {"origin": "上海", "destination": "杭州"},
        "days": [
            {
                "date": "2026-10-01",
                "items": [
                    {"title": "G7301上海虹桥→杭州东", "kind": "rail", "time_slot": "10:00-11:00", "fixed_time": True},
                    {"title": "西湖漫步", "kind": "attraction", "time_slot": "13:30-15:30", "duration_min": 120},
                ],
            }
        ],
    }
    res_arr = emergency_replan.replan_day_from_now(arr_itin, day_index=0, current_time="09:30")
    assert any("西湖漫步" in it["title"] for it in res_arr["itinerary"]["days"][0]["items"])

    tight_ret = {
        "request_summary": {"origin": "上海", "destination": "杭州"},
        "days": [
            {"date": "2026-10-01", "items": []},
            {
                "date": "2026-10-02",
                "items": [
                    {"title": "河坊街逛吃", "kind": "attraction", "time_slot": "16:05-17:05", "duration_min": 60},
                    {"title": "G7320杭州东→上海虹桥", "kind": "rail", "time_slot": "16:30-17:35", "fixed_time": True},
                ],
            },
        ],
    }
    res_tight = emergency_replan.replan_day_from_now(tight_ret, day_index=1, current_time="16:00")
    assert all("河坊街逛吃" not in it["title"] for it in res_tight["itinerary"]["days"][1]["items"])
    # Check smooth evening extension between 20:50 and 21:00.
    assert (
        emergency_replan._outgoing_rail_deadline({"transport": []}, 0, [], 20 * 60 + 50, default_cutoff=22 * 60 + 20)
        <= emergency_replan._outgoing_rail_deadline({"transport": []}, 0, [], 21 * 60, default_cutoff=22 * 60 + 30)
    )

    # P2 #8: Expired temporary closure flag does not mark later date closed.
    assert (
        attractions._is_closed_on_visit(
            {
                "closed": True,
                "valid_from": "2025-01-01",
                "valid_to": "2025-12-31",
                "closed_weekdays": (),
                "holidays_excepted": False,
            },
            date(2026, 10, 1),
        )
        is False
    )

    # P2 #9: Overseas Disney does not match Shanghai Disneyland rule, while explicit Shanghai Disney still matches.
    assert domestic_rules._match_booking_rule("东京迪士尼乐园", "东京") is None
    matched_sh = domestic_rules._match_booking_rule("上海迪士尼度假区", "杭州")
    assert matched_sh is not None and matched_sh["id"] == "shanghai_disney"

    # P2 #10: Sub-cent budget overage rounds to 0 and does not emit "超出预算上限 0 元".
    subcent = Itinerary(
        answer="ok",
        request_summary=RequestSummary(origin="上海", destination="杭州", travelers=1, budget_cny=1000),
        days=[],
        budget_estimate=BudgetEstimate(
            total_cny=1000.004,
            breakdown=[BudgetLine(item="酒店", amount_cny=1000.004)],
        ),
    )
    issues_sub: list[str] = []
    constraints._check_budget_total(subcent, issues_sub, messages=[], check_accommodation=False)
    assert not any("超出预算上限 0 元" in note for note in subcent.unconfirmed)

    # P2 #5 & #6: Non-fileno StringIO stderr detected + _ServerWorker.close cancels unready worker fast + MCPGateway re-entry clears degraded.
    monkeypatch.setattr(mcp.sys, "stderr", io.StringIO())
    assert mcp._stderr_unavailable() is True

    t0 = time.monotonic()

    class UnreadyWorker:
        def __init__(self):
            self.queue = asyncio.Queue()
            self.ready = asyncio.get_running_loop().create_future()
            self.task = asyncio.create_task(asyncio.sleep(10))

    worker = mcp._ServerWorker.__new__(mcp._ServerWorker)
    uv = UnreadyWorker()
    worker.queue = uv.queue
    worker.ready = uv.ready
    worker.task = uv.task
    await worker.close()
    assert time.monotonic() - t0 < 1.5
    empty_gw = mcp.MCPGateway([])
    empty_gw._degraded.add("stale")
    empty_gw._worker_errors["stale"] = RuntimeError("stale")
    async with empty_gw:
        assert not empty_gw._degraded
        assert not empty_gw._worker_errors


@pytest.mark.asyncio
async def test_round4_mcp_quota_replan_and_rules_fixes(monkeypatch, tmp_path):
    import time

    import httpx

    from agent.integrations import flyai, guide_search, mcp
    from agent.integrations.quota import QuotaStore
    from agent.itinerary import domestic_rules, emergency_replan

    # P1 #12: General MCP worker auto-recovery recovers non-rail degraded workers (e.g. osm).
    cfg = mcp.MCPServerConfig(alias="osm", command="npx", args=["-y", "osm-mcp"])
    gw = mcp.MCPGateway([cfg])
    loop = asyncio.get_running_loop()
    done_fut = loop.create_future()
    done_fut.set_result(None)
    ready_ok_fut = loop.create_future()
    ready_ok_fut.set_result(True)
    active_task_fut = loop.create_future()
    old_worker = mcp._ServerWorker.__new__(mcp._ServerWorker)
    old_worker.config = cfg
    old_worker.task = done_fut
    old_worker.ready = done_fut
    gw._entered = True
    gw._workers["osm"] = old_worker
    gw._degraded.add("osm")
    gw._failures["osm"] = 3
    gw._reconnect_after["osm"] = 0.0

    class FakeReplacement:
        def __init__(self, _gw, _cfg):
            self.task = active_task_fut
            self.ready = ready_ok_fut

        async def close(self) -> None:
            return None

    monkeypatch.setattr(mcp, "_ServerWorker", FakeReplacement)

    async def fake_wait(_alias, _worker, **_kw):
        return None

    monkeypatch.setattr(gw, "_wait_for_worker_ready", fake_wait)
    monkeypatch.setattr(gw, "_apply_tool_limit", lambda: None)
    await gw._recover_worker("osm")
    assert "osm" not in gw._degraded
    assert gw._failures["osm"] == 0

    # P1 #13 & P2 #6: guide_search disk cache preserves stored fetched_at + keys on days/backend + refunds Tavily quota on error.
    quota_db = tmp_path / "quotas.sqlite3"
    qstore = QuotaStore(quota_db)
    gs = guide_search.GuideSearchProvider(cache_dir=tmp_path / "gs_cache", quota_db=quota_db)
    old_ts = time.time() - 3600.0
    k_days_1 = guide_search._normalized_guide_cache_key("成都旅游攻略", "成都", 6, days=2, backend_key="wikivoyage")
    k_days_2 = guide_search._normalized_guide_cache_key("成都旅游攻略", "成都", 6, days=5, backend_key="bocha")
    assert k_days_1 != k_days_2
    cfile = gs._cache_file(guide_search._normalized_guide_cache_key("成都美食攻略", "成都", 6, backend_key="wikivoyage"))
    assert cfile is not None
    cfile.parent.mkdir(parents=True, exist_ok=True)
    cfile.write_text(
        json.dumps({"stored_at": old_ts, "payload": {"items": [{"title": "x", "url": "https://example.com"}], "answer": "ok"}}),
        encoding="utf-8",
    )
    meta = gs._read_cache_with_meta(cfile)
    assert meta is not None and abs(meta[1] - old_ts) < 1.0

    monkeypatch.setattr(guide_search.settings, "tavily_api_key", "tvly-test-key-value")  # public-scan: synthetic-fixture
    monkeypatch.setattr(guide_search.settings, "tavily_monthly_limit", 5)

    async def fail_request(*_a, **_kw):
        raise httpx.ConnectTimeout("timeout")

    monkeypatch.setattr(gs, "_request_json", fail_request)
    with pytest.raises(httpx.ConnectTimeout):
        await gs._search_tavily("成都攻略", "成都", 3)
    assert qstore.get_count("tavily", "month") == 0

    # P1 #14 & P2 #7: emergency_replan preserves day 2+ mid-trip transfer & prunes place_coverage.
    multi_draft = {
        "request_summary": {"origin": "上海", "destination": "南京"},
        "transport": [
            {"day_index": 1, "mode": "rail", "summary": "南京→苏州 11:00-11:45", "departure_window": "11:00-11:45", "from_city": "南京", "to_city": "苏州"}
        ],
        "place_coverage": [
            {"name": "老门东", "status": "verified"},
            {"name": "留园", "status": "verified"},
        ],
        "days": [
            {"day_index": 0, "items": []},
            {
                "day_index": 1,
                "items": [
                    {"title": "老门东", "kind": "attraction", "time_slot": "09:00-10:30"},
                    {"title": "留园", "kind": "attraction", "time_slot": "13:00-15:00"},
                ],
            },
        ],
    }
    replanned = emergency_replan.replan_day_from_now(
        multi_draft, day_index=1, current_time="08:30", skip_titles=["老门东"]
    )["itinerary"]
    kept_titles = [it["title"] for it in replanned["days"][1]["items"]]
    assert "留园" in kept_titles
    assert not any(row["name"] == "老门东" for row in replanned["place_coverage"])

    # P1 #15: domestic_rules handles multi-city without day.city, 2028+ holidays, and 上海博物馆（东馆）.
    east_match = domestic_rules._match_booking_rule("上海博物馆（东馆）", "上海")
    assert east_match is not None and east_match["id"] == "shanghai_museum_east"
    assert domestic_rules._holiday_name_for_date(date(2028, 10, 2)) == "国庆节"
    multi_alerts = domestic_rules.collect_booking_alerts(
        {
            "request_summary": {"destination": "苏州"},
            "transport": [{"day_index": 0, "to_city": "南京"}],
            "days": [{"date": "2028-10-02", "items": [{"title": "南京博物院", "kind": "attraction"}]}],
        },
        today=date(2028, 9, 24),
    )
    assert any(a["id"] == "nanjing_museum" and a["closed_conflict"] is False for a in multi_alerts)

    # P1 #16: diandian_ask.cjs uses dynamic Playwright resolver instead of direct bare require.
    diandian_src = Path("scripts/rednote/diandian_ask.cjs").read_text(encoding="utf-8")
    assert "loadPlaywright" in diandian_src and "DIANDIAN_PLAYWRIGHT_MISSING" in diandian_src
    assert flyai._DEFAULT_ALLOWED_ARGS.fullmatch("--bad") is None
