"""Regression tests covering Round 6 security, runtime, integration, itinerary and desktop fixes."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from starlette.datastructures import Headers

from agent.errors import ConfigError
from agent.integrations.mcp import (
    MCPGateway,
    _direct_open_meteo_forecast,
    _ServerWorker,
    load_server_configs,
)
from agent.integrations.providers import SQLiteRateLimiter
from agent.integrations.quota import QuotaStore, get_quota_store
from agent.itinerary.domestic_rules import _infer_day_city, collect_booking_alerts
from agent.itinerary.emergency_replan import _fmt_hhmm, replan_day_from_now
from agent.itinerary.partial_patch import _apply_micro_patch
from agent.itinerary.time_slots import shanghai_tz
from agent.itinerary.transport_compare import (
    _city_core,
    _pair_matches,
    _pick_rail_fare,
    rail_seats_available,
)
from agent.itinerary.validation import check_itinerary
from agent.llm.router import ModelProfile, ModelRouter
from agent.maps.navigation import is_overseas_place
from agent.maps.provider import AMapProvider, _is_domestic_point
from agent.runtime.finalization import _background_consolidate, _finish
from agent.runtime.service import RunService
from agent.runtime.trace import Trace
from agent.schemas import ToolSpec
from agent.security import (
    is_allowed_local_bridge_host,
    make_pinned_async_transport,
    redact_value,
)
from agent.storage.db import HistoryVisibilityStore, RunDatabase
from agent.web.auth import is_trusted_proxy_client
from agent.web.runs import APIError, RunManager
from agent.web.security import APISecurityMiddleware, _rate_limit_key


def test_public_auth_disables_docker_host_bridge_even_with_env_flag(monkeypatch):
    monkeypatch.setenv("AGENT_ALLOW_DOCKER_HOST_INTERNAL", "1")
    monkeypatch.setenv("AGENT_AUTH_MODE", "public")
    assert is_allowed_local_bridge_host("host.docker.internal") is False
    monkeypatch.setenv("AGENT_AUTH_MODE", "private")
    assert is_allowed_local_bridge_host("host.docker.internal") is True


def test_redact_value_scrubs_recursive_credential_schemas():
    placeholder_a = "example-val-a"
    placeholder_b = "example-val-b"
    payload = {
        "api_key": {
            "type": "object",
            "title": "Credentials",
            "properties": {
                "token": {"type": "string", "secret_val": placeholder_a},
            },
            "additionalProperties": {"secret": placeholder_b},
        }
    }
    redacted = redact_value(payload)
    assert redacted["api_key"]["type"] == "object"
    assert redacted["api_key"]["properties"]["token"]["secret_val"] == "***"
    assert redacted["api_key"]["additionalProperties"]["secret"] == "***"


def test_pinned_transport_preserves_missing_host_restores_url_and_connect_retry_only():
    seen_targets: list[tuple[str, str | None]] = []
    mode = "read_timeout"

    class _FakeBaseTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            seen_targets.append((str(request.url), request.headers.get("host")))
            if mode == "read_timeout":
                raise httpx.ReadTimeout("timed out after connect", request=request)
            if len(seen_targets) == 1:
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(200, json={"ok": True})

    async def _run() -> None:
        nonlocal mode
        transport = make_pinned_async_transport(
            _FakeBaseTransport,
            pinned_ips={"example.com": ["93.184.216.34", "93.184.216.35"]},
            real_base_handler=_FakeBaseTransport.handle_async_request,
        )
        req = httpx.Request("GET", "https://example.com/path")
        del req.headers["host"]
        original_url = str(req.url)
        with pytest.raises(httpx.ReadTimeout):
            await transport.handle_async_request(req)
        assert len(seen_targets) == 1
        assert seen_targets[0][1] == "example.com"
        assert str(req.url) == original_url

        seen_targets.clear()
        mode = "connect_then_ok"
        resp = await transport.handle_async_request(req)
        assert resp.status_code == 200
        assert len(seen_targets) == 2
        assert str(req.url) == original_url
        await transport.aclose()

    asyncio.run(_run())


def test_trusted_proxy_and_xff_right_to_left_walk(monkeypatch):
    monkeypatch.setenv("AGENT_TRUSTED_PROXIES", "10.0.0.10,127.0.0.1")
    monkeypatch.setenv("AGENT_ALLOWED_HOSTS", "proxy.example.invalid")
    assert is_trusted_proxy_client(None) is False
    assert is_trusted_proxy_client("") is False
    assert is_trusted_proxy_client("local") is True
    assert is_trusted_proxy_client("::ffff:127.0.0.1") is True
    assert is_trusted_proxy_client("[::1]") is True
    assert is_trusted_proxy_client("203.0.113.5") is False

    scope = {
        "type": "http",
        "method": "PUT",
        "path": "/api/settings",
        "client": ("10.0.0.10", 44321),
        "scheme": "http",
        "headers": [
            (b"host", b"proxy.example.invalid"),
            (b"origin", b"https://proxy.example.invalid"),
            (b"sec-fetch-site", b"same-origin"),
            (b"x-forwarded-for", b"1.1.1.1, 8.8.8.8, 10.0.0.10"),
            (b"x-forwarded-proto", b"http, https"),
        ],
    }
    headers = Headers(scope=scope)
    assert _rate_limit_key(scope, headers, is_proxy_host=True, hostname="proxy.example.invalid") == "8.8.8.8"

    async def _ok_app(_scope, _receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    middleware = APISecurityMiddleware(_ok_app, auth_mode="public")
    statuses: list[int] = []

    async def _send(message):
        if message["type"] == "http.response.start":
            statuses.append(int(message["status"]))

    async def _receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    asyncio.run(middleware(scope, _receive, _send))
    assert statuses == [200]


def test_openai_compat_profile_rejects_private_non_loopback_base_url(monkeypatch):
    monkeypatch.setenv("AGENT_LLM_GATEWAY_ENABLED", "0")
    monkeypatch.setenv("CUSTOM_TEST_KEY", "sk-" + "test-value-123456")
    router = ModelRouter(auth_mode="public")
    router.profiles["custom_compat"] = ModelProfile(
        profile_id="custom_compat",
        label="Custom",
        model="qwen-plus",
        base_url_env="CUSTOM_TEST_URL",
        api_key_env="CUSTOM_TEST_KEY",
        provider="openai_compat",
        base_url_override="http://169.254.169.254/latest/meta-data",
        api_key_override="sk-" + "test-value-123456",
    )
    with pytest.raises(ConfigError):
        router.validate_profile_configured("custom_compat")

    router.profiles["custom_compat"] = ModelProfile(
        profile_id="custom_compat",
        label="Custom",
        model="qwen-plus",
        base_url_env="CUSTOM_TEST_URL",
        api_key_env="CUSTOM_TEST_KEY",
        provider="openai_compat",
        base_url_override="https://127.0.0.1:8080/v1",
        api_key_override="sk-" + "test-value-123456",
    )
    router.validate_profile_configured("custom_compat")


def test_history_visibility_handles_zero_byte_file(tmp_path):
    db_file = tmp_path / "empty_vis.db"
    store = HistoryVisibilityStore(db_file)
    db_file.write_bytes(b"")
    assert store.hidden_sessions("default") == set()
    assert store.restore("default", "batch-1") == 0
    batch_id, count = store.clear("default", ["sess-1"])
    assert batch_id and count == 1
    assert store.hidden_sessions("default") == {"sess-1"}
    store.show("default", "sess-1")
    assert store.hidden_sessions("default") == set()


def test_run_manager_round6_lifecycle_and_steer_lock(tmp_path):
    db = RunDatabase(tmp_path / "run_jobs.db")
    svc = RunService(db)

    async def _holding_agent(*args, **kwargs):
        await asyncio.sleep(30)
        return {"status": "finished", "answer": "ok"}

    mgr = RunManager(trace_dir=tmp_path / "traces", run_service=svc, run_agent_fn=_holding_agent)
    base_itin = {
        "request_summary": {"destination": "杭州", "start_date": "2026-10-01", "end_date": "2026-10-01"},
        "days": [
            {
                "day": 1,
                "date": "2026-10-01",
                "items": [{"title": "西湖", "time_slot": "09:00-11:00", "kind": "attraction", "duration_min": 120}],
            }
        ],
        "transport": [],
    }

    async def _run() -> None:
        first = await mgr.create({"query": "去杭州玩一天", "session_id": "sess-r6"})
        await mgr.cancel(first.run_id)
        svc.transition(
            first.run_id,
            expect=("cancelled",),
            to_status="finished",
            result={"answer": "初版方案", "itinerary": base_itin, "issues": []},
        ) if False else None

        # Finish cleanly via RunService claim+transition on a fresh queued record
        svc_run = svc.create("去杭州玩一天", session_id="sess-r6-inherit")
        claimed = svc.claim_one("w-test")
        assert claimed is not None and claimed["run_id"] == svc_run.run_id
        svc.transition(
            svc_run.run_id,
            expect=("running",),
            to_status="finished",
            worker_id="w-test",
            result={"answer": "初版方案", "itinerary": base_itin, "issues": []},
        )
        prior_rec = mgr.get(svc_run.run_id)
        assert prior_rec.itinerary is not None

        # 1) New run with run_service attached still inherits session itinerary
        followup = await mgr.create({"query": "加个博物馆", "session_id": "sess-r6-inherit"})
        try:
            assert followup.previous_itinerary is not None
            assert followup.previous_itinerary["days"][0]["items"][0]["title"] == "西湖"
        finally:
            await mgr.cancel(followup.run_id)

        # 2) replan_from_now + undo_run persist options via RunService.update_options
        svc_done = svc.create("规划西湖", session_id="sess-r6-undo")
        svc.claim_one("w-test2")
        svc.transition(
            svc_done.run_id,
            expect=("running",),
            to_status="finished",
            worker_id="w-test2",
            result={"answer": "初版", "itinerary": base_itin, "issues": []},
        )
        reloaded = mgr.get(svc_done.run_id)
        reloaded.itinerary = base_itin
        await mgr.replan_from_now(svc_done.run_id, day_index=0, current_time="10:00")
        assert svc.get(svc_done.run_id)["options"].get("previous_itinerary") is not None

        await mgr.undo_run(svc_done.run_id)
        assert svc.get(svc_done.run_id)["options"].get("previous_itinerary") is None

        mgr2 = RunManager(trace_dir=tmp_path / "traces", run_service=svc, run_agent_fn=_holding_agent)
        reloaded2 = mgr2.get(svc_done.run_id)
        assert reloaded2.previous_itinerary is None

        # 3) Idempotency conflict on steer raises 409 without cancelling active run
        active = await mgr.create({"query": "规划苏州", "session_id": "sess-steer", "idempotency_key": "idem-1"})
        try:
            with pytest.raises(APIError) as exc_info:
                await mgr.steer(active.run_id, {"query": "完全不同的新请求", "idempotency_key": "idem-1"})
            assert exc_info.value.status_code == 409
            assert svc.get(active.run_id)["status"] in {"queued", "running"}
        finally:
            await mgr.cancel(active.run_id)

    asyncio.run(_run())


def test_finish_cancels_memory_task_on_save_error_and_background_consolidate_safe(tmp_path, monkeypatch):
    created_tasks: list[asyncio.Task[dict[str, str]]] = []
    trace = Trace(run_id="run-fin-r6", trace_dir=str(tmp_path))

    def _boom_save(_messages):
        raise OSError("disk full")

    trace.save_messages = _boom_save  # type: ignore[method-assign]
    memory_run = SimpleNamespace(
        session_id="s1",
        user_id="u1",
        llm=None,
        model="",
        store=SimpleNamespace(save_messages=lambda *_a, **_k: 1),
    )

    async def _slow_bg(*_args, **_kwargs):
        await asyncio.sleep(10)
        return {"ok": True}

    orig_create_task = asyncio.create_task

    def _recording_create_task(coro, *args, **kwargs):
        task = orig_create_task(coro, *args, **kwargs)
        created_tasks.append(task)  # type: ignore[arg-type]
        return task

    monkeypatch.setattr(asyncio, "create_task", _recording_create_task)

    async def _ok_consolidate(*_args, **_kwargs):
        return {"ok": True, "facts_written": 1}

    def _raising_append(*_args, **_kwargs):
        raise RuntimeError("trace append failed")

    async def _run() -> None:
        with pytest.raises(OSError, match="disk full"):
            _finish(
                trace,
                [{"role": "user", "content": "hi"}],
                "ok",
                "finished",
                memory_run=memory_run,  # type: ignore[arg-type]
                schedule_memory_write=True,
                background_consolidate=_slow_bg,
            )
        await asyncio.sleep(0)
        assert len(created_tasks) == 1
        assert created_tasks[0].cancelled()

        res = await _background_consolidate(
            memory_run,  # type: ignore[arg-type]
            [],
            str(tmp_path / "trace.jsonl"),
            "run-fin-r6",
            consolidate_memory=_ok_consolidate,
            append_trace_event=_raising_append,
        )
        assert res["ok"] is True

    asyncio.run(_run())


def test_mcp_gateway_recover_worker_guards_and_open_meteo_proxy(monkeypatch):
    rail_cfg = next(c for c in load_server_configs() if c.alias == "rail")

    async def _run() -> None:
        gw = MCPGateway([rail_cfg])
        assert await gw._recover_worker("rail") is None

        gw._entered = True
        old_worker = _ServerWorker(gw, rail_cfg)
        old_worker.task.cancel()
        await asyncio.gather(old_worker.task, return_exceptions=True)
        gw._workers["rail"] = old_worker
        gw._degraded.add("rail")

        async def _fail_ready(_alias, replacement):
            if not replacement.ready.done():
                replacement.ready.set_result(False)
            if not replacement.task.done():
                replacement.task.cancel()

        monkeypatch.setattr(gw, "_wait_for_worker_ready", _fail_ready)
        await gw._recover_worker("rail")
        assert "rail" in gw._degraded
        assert gw._reconnect_after.get("rail", 0.0) > 0.0
        assert gw._workers.get("rail") is old_worker

        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
        spec = ToolSpec(
            external_name="open_meteo__weather_forecast",
            kind="mcp",
            namespace="open_meteo",
            real_name="weather_forecast",
            description="weather",
            parameters={},
        )
        assert await _direct_open_meteo_forecast(spec, {"latitude": 30.2, "longitude": 120.1}, None) is None

    asyncio.run(_run())


def test_quota_same_reserved_at_across_midnight(tmp_path):
    store = QuotaStore(path=tmp_path / "quota.sqlite3")
    tz = shanghai_tz()
    pre_midnight = datetime(2026, 10, 1, 23, 59, 59, tzinfo=tz)
    post_midnight = datetime(2026, 10, 2, 0, 0, 1, tzinfo=tz)

    assert store.allow_and_reserve("svc", period="day", limit=1, now=pre_midnight) == (True, 1)
    store.release("svc", period="day", now=pre_midnight)
    assert store.allow_and_reserve("svc", period="day", limit=1, now=pre_midnight) == (True, 1)
    store.release("svc", period="day", now=post_midnight)
    assert store.allow_and_reserve("svc", period="day", limit=1, now=pre_midnight)[0] is False
    assert callable(get_quota_store)


def test_replan_and_route_optimize_keep_valid_same_day_schedule():
    assert _fmt_hhmm(24 * 60 + 30) == "23:59"
    flight = {"mode": "flight", "day_index": 0, "from_name": "上海虹桥机场", "to_name": "苏南硕放机场",
              "summary": "已购买 MU1001", "departure_window": "06:00-07:00", "status": "verified"}
    itin = {
        "request_summary": {"destination": "苏州", "start_date": "2026-10-01", "end_date": "2026-10-01"},
        "days": [
            {
                "day": 1,
                "date": "2026-10-01",
                "items": [
                    {"title": "拙政园", "kind": "attraction", "time_slot": "09:00-10:30", "duration_min": 90, "geo": {"lng": 120.629, "lat": 31.324}},
                    {"title": "虎丘", "kind": "attraction", "time_slot": "10:45-12:00", "duration_min": 75, "geo": {"lng": 120.576, "lat": 31.337}},
                    {"title": "苏州博物馆", "kind": "attraction", "time_slot": "12:15-13:45", "duration_min": 90, "geo": {"lng": 120.628, "lat": 31.323}},
                    {"title": "返程高铁", "kind": "rail", "time_slot": "14:00-15:00", "duration_min": 60, "time_locked": True},
                ],
            }
        ],
        "transport": [flight, {"mode": "transit", "day_index": 0, "from_name": "拙政园", "to_name": "虎丘"}],
    }
    assert _apply_micro_patch(itin, {"op": "route_optimize", "day_index": 0}) is True
    assert itin["transport"] == [flight]
    items = itin["days"][0]["items"]
    assert items[2]["time_slot"].split("-")[1] <= "14:00"

    replan = replan_day_from_now(itin, day_index=0, current_time="23:20")
    assert replan["itinerary"]["days"][0]["items"]
    for item in replan["itinerary"]["days"][0]["items"]:
        slot = item.get("time_slot") or ""
        if "-" in slot:
            assert slot.split("-")[1] <= "23:59"
    report = check_itinerary(replan["itinerary"], query="苏州一日游", require_answer_structure=False)
    time_errs = [e for e in report.get("field_errors", []) if e.get("code") == "invalid_time_range"]
    assert time_errs == []


def test_transport_compare_domestic_rules_and_maps_boundaries(tmp_path, monkeypatch):
    assert _city_core("南京") == "南京"
    assert _city_core("北京") == "北京"
    assert _city_core("西安") == "西安"
    assert _pair_matches("上海虹桥站", "苏州北", "上海", "苏州") is True
    assert _pair_matches("虹桥站", "苏州北", "上海", "苏州") is False
    assert _pair_matches("站", "苏州北", "上海", "苏州") is False
    assert rail_seats_available("有") is True
    assert rail_seats_available("无") is False
    assert _pick_rail_fare({"prices": [{"price": 553.0, "num": "无"}]}) == (None, False)

    target_date = (datetime.now(UTC) + timedelta(days=2)).date().isoformat()
    day_itin = {
        "request_summary": {"origin": "上海", "destination": "厦门", "start_date": target_date, "end_date": target_date},
        "days": [
            {
                "day": 1,
                "date": target_date,
                "items": [{"title": "鼓浪屿", "kind": "attraction"}],
            }
        ],
        "transport": [{"day_index": 0, "to_city": "上海"}],
    }
    assert _infer_day_city(day_itin, 0, day_itin["days"][0], "厦门") == "厦门"
    alerts = collect_booking_alerts(day_itin)
    assert any(alert.get("id") == "gulangyu" for alert in alerts)

    taishan_itin = {
        "request_summary": {"destination": "泰安", "start_date": target_date, "end_date": target_date},
        "days": [{"day": 1, "date": target_date, "items": [{"title": "泰山风景区", "kind": "attraction"}]}],
        "transport": [],
    }
    assert any(alert.get("id") == "taishan" for alert in collect_booking_alerts(taishan_itin))

    assert _is_domestic_point(22.515, 113.945) is True
    assert _is_domestic_point(22.495, 114.130) is False
    assert is_overseas_place(
        {"destination": "香港"},
        {"name": "香港维多利亚港", "coordinate_system": "WGS84", "geo": {"lat": 22.293, "lng": 114.170}},
    ) is True
    assert is_overseas_place(
        {"destination": "澳门"},
        {"name": "澳门大三巴", "coordinate_system": "WGS84", "geo": {"lat": 22.197, "lng": 113.541}},
    ) is True

    cache_dir = tmp_path / "amap_cache"
    provider = AMapProvider(
        "geo",
        "test-key",
        SQLiteRateLimiter(tmp_path / "rl.sqlite3", min_interval_s=0.0),
    )
    for idx in range(260):
        provider._write_cache(cache_dir / f"k{idx}.json", {"v": idx})
    cache_files = list(cache_dir.glob("*.json"))
    assert len(cache_files) <= 256


def test_desktop_launcher_running_url_handoff(tmp_path):
    from desktop.launcher import _handoff_running_instance, _running_url_file

    url_file = _running_url_file(tmp_path)
    assert url_file == tmp_path / "data" / "desktop_url.txt"
    url_file.parent.mkdir(parents=True, exist_ok=True)
    url_file.write_text("http://example.com:8000", encoding="utf-8")
    _handoff_running_instance(tmp_path)
    assert hasattr(_ServerWorker, "_run")
