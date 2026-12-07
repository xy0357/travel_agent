"""Parity, replay read-only guard, non-undo preservation, and CSP tests for M6."""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from starlette.routing import Route

from agent.runtime.finalization import compute_verification_status
from agent.runtime.service import RunService
from agent.runtime.trace import Trace
from agent.storage.db import RunDatabase
from agent.web import app as web_app
from agent.web import capabilities as web_cap
from agent.web import runs as web_runs
from agent.web.app import create_app
from agent.web.research import atomic_json, refresh_facts, save_itinerary
from agent.web.runs import (
    RunManager,
    RunRecord,
    _infer_verification_status_from_itinerary,
)


def _sample_route_payload(path: str) -> dict:
    if path.endswith("/itinerary"):
        return {"title": "新标题"}
    if path.endswith("/research"):
        return {"action": "refresh", "categories": ["weather"]}
    if path.endswith("/workspace"):
        return {
            "revision": 0,
            "document": {
                "tasks": [],
                "notes": "",
                "expenses": [],
                "companions": [],
                "wishlist": [],
            },
        }
    if path.endswith("/enrichment/retry"):
        return {"persona": "点点"}
    if path.endswith("/replan-from-now"):
        return {"day_index": 0, "current_time": "10:00"}
    if path.endswith("/steer"):
        return {"query": "改去灵隐寺"}
    return {}


@pytest.mark.asyncio
async def test_replay_read_only_guard_covers_all_mutating_run_routes(
    tmp_path: Path, sample_itinerary: dict
):
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    manager = app.state.run_manager
    itin = deepcopy(sample_itinerary)
    record = RunRecord(
        run_id="replay-guard-1",
        query="杭州两日游",
        session_id="",
        user_id="local-user",
        status="replayed",
        replay=True,
        itinerary=itin,
        answer=itin["answer"],
        itinerary_path=tmp_path / "runs" / "replay-guard-1.itinerary.json",
        messages_path=tmp_path / "runs" / "replay-guard-1.messages.json",
        trace_path=tmp_path / "runs" / "replay-guard-1.jsonl",
    )
    atomic_json(record.itinerary_path, itin)
    atomic_json(record.messages_path, [{"role": "user", "content": "杭州两日游"}])
    record.trace_path.write_text(
        json.dumps({"event": "run_start", "run_id": record.run_id, "query": record.query})
        + "\n"
        + json.dumps({"event": "run_end", "run_id": record.run_id, "status": "submitted"})
        + "\n",
        encoding="utf-8",
    )
    manager.records[record.run_id] = record

    readonly_compute_paths = {"/api/runs/{run_id}/card-proximity"}
    discovered_mutating: list[tuple[str, str]] = []
    for route in app.routes:
        if not isinstance(route, Route):
            continue
        if not route.path.startswith("/api/runs/{run_id}/"):
            continue
        for method in sorted(route.methods or ()):
            if method in {"GET", "HEAD", "OPTIONS"}:
                continue
            if route.path in readonly_compute_paths:
                continue
            discovered_mutating.append((method, route.path))

    assert len(discovered_mutating) >= 9

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            for method, route_path in discovered_mutating:
                url = route_path.replace("{run_id}", record.run_id)
                resp = await client.request(
                    method, url, json=_sample_route_payload(route_path)
                )
                assert resp.status_code == 409, f"{method} {route_path} returned {resp.status_code}: {resp.text}"
                assert resp.json()["error"]["code"] == "REPLAY_READ_ONLY", f"{method} {route_path}: {resp.text}"

            # Read-only endpoints remain allowed on replay records.
            assert (await client.get(f"/api/runs/{record.run_id}/itinerary")).status_code == 200
            assert (await client.get(f"/api/runs/{record.run_id}/workspace")).status_code == 200
            assert (await client.get(f"/api/runs/{record.run_id}/insights")).status_code == 200
            prox = await client.post(
                f"/api/runs/{record.run_id}/card-proximity",
                json={"items": [{"id": "c1", "title": "西湖"}]},
            )
            assert prox.status_code == 200
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_non_undo_mutations_preserve_previous_itinerary_and_forward_options(
    tmp_path: Path, sample_itinerary: dict, monkeypatch
):
    from agent.maps.provider import ProviderResult

    monkeypatch.setattr("agent.web.maps.settings.amap_enabled", True)
    monkeypatch.setattr("agent.web.maps.settings.amap_api_key", "test-amap-key")  # public-scan: synthetic-fixture

    day = (datetime.now(UTC) + timedelta(days=2)).date().isoformat()
    prev_itin = deepcopy(sample_itinerary)
    prev_itin["answer"] = "上一版行程"
    curr_itin = deepcopy(sample_itinerary)
    curr_itin["answer"] = "当前行程"
    curr_itin["request_summary"].update(start_date=day, end_date=day)
    curr_itin["days"] = [curr_itin["days"][0]]
    curr_itin["days"][0]["date"] = day
    curr_itin["days"][0]["weather"] = {
        "text": "旧天气",
        "temp_min": 10,
        "temp_max": 20,
        "source": {"kind": "inference"},
    }
    curr_itin["map_places"] = [
        {
            "id": "p_lake",
            "name": "西湖",
            "geo": {"lng": 120.15, "lat": 30.25},
            "coordinate_system": "GCJ-02",
            "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "ev_geo_1"},
            "day_indexes": [0],
        },
        {
            "id": "p_temple",
            "name": "灵隐寺",
            "geo": {"lng": 120.10, "lat": 30.24},
            "coordinate_system": "GCJ-02",
            "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "ev_geo_2"},
            "day_indexes": [0],
        },
    ]

    class FakeRegistry:
        def get(self, name: str):
            return name == "open_meteo__weather_forecast"

        async def execute(self, name: str, _args: dict, **_kwargs) -> str:
            return json.dumps(
                {
                    "ok": True,
                    "data": {
                        "daily": {
                            "time": [day],
                            "weather_code": [0],
                            "temperature_2m_min": [18],
                            "temperature_2m_max": [26],
                        }
                    },
                }
            )

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: FakeRegistry(),
        memory_factory=lambda: None,
    )
    manager = app.state.run_manager
    run_id = "preserve-prev-1"
    record = RunRecord(
        run_id=run_id,
        query="杭州一日游",
        session_id="sess-prev",
        user_id="local-user",
        status="submitted",
        itinerary=deepcopy(curr_itin),
        previous_itinerary=deepcopy(prev_itin),
        previous_validation={"answer": "上一版行程", "issues": [], "verification_status": "complete_verified"},
        answer=curr_itin["answer"],
        itinerary_path=tmp_path / "runs" / f"{run_id}.itinerary.json",
        messages_path=tmp_path / "runs" / f"{run_id}.messages.json",
        trace_path=tmp_path / "runs" / f"{run_id}.jsonl",
    )
    atomic_json(record.itinerary_path, curr_itin)
    atomic_json(record.messages_path, [])
    atomic_json(
        tmp_path / "runs" / f"{run_id}.previous_itinerary.json",
        {"itinerary": prev_itin, "validation": record.previous_validation},
    )
    record.trace_path.write_text(
        json.dumps({"event": "run_start", "run_id": run_id, "query": record.query})
        + "\n"
        + json.dumps({"event": "run_end", "run_id": run_id, "status": "submitted"})
        + "\n",
        encoding="utf-8",
    )
    manager.records[run_id] = record

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            patched = await client.patch(f"/api/runs/{run_id}/itinerary", json={"title": "我的西湖之旅"})
            assert patched.status_code == 200
            assert record.previous_itinerary == prev_itin

            req_id = "a" * 32
            preview = await client.post(
                f"/api/runs/{run_id}/research",
                json={"action": "refresh", "categories": ["weather"], "request_id": req_id},
            )
            assert preview.status_code == 200
            applied = await client.post(
                f"/api/runs/{run_id}/research",
                json={
                    "action": "apply",
                    "proposal_id": req_id,
                    "base_revision": preview.json()["base_revision"],
                },
            )
            assert applied.status_code == 200
            assert record.previous_itinerary == prev_itin

            class _FakeAMap:
                def __init__(self, *_a, **_k):
                    pass

                async def fetch(self, **_k):
                    return ProviderResult(True, data=[])

            with (
                patch("agent.web.maps.AMapProvider", _FakeAMap),
                patch("agent.web.maps.complete_map_evidence", new=AsyncMock(return_value=deepcopy(record.itinerary))),
                patch("agent.web.maps.finalize_output", return_value=(deepcopy(record.itinerary), [])),
            ):
                repaired = await client.post(f"/api/runs/{run_id}/map")
            assert repaired.status_code == 200
            assert record.previous_itinerary == prev_itin
            assert (tmp_path / "runs" / f"{run_id}.previous_itinerary.json").is_file()

            # Duck-typed run_service accepting `options` receives it on save_itinerary.
            captured: list[dict] = []

            class _DuckService:
                def update_terminal_result(self, rid, updates, *, options=None):
                    captured.append({"rid": rid, "updates": updates, "options": options})

            duck_mgr = SimpleNamespace(
                trace_dir=tmp_path / "duck",
                run_service=_DuckService(),
            )
            duck_rec = RunRecord(
                run_id="duck-1",
                query="杭州",
                session_id="s-duck",
                user_id="local-user",
                status="submitted",
                itinerary=deepcopy(curr_itin),
            )
            save_itinerary(
                duck_mgr,
                duck_rec,
                deepcopy(curr_itin),
                update_previous=True,
                previous={"itinerary": prev_itin, "validation": None},
            )
            assert len(captured) == 1
            assert captured[0]["options"] == {
                "previous_itinerary": prev_itin,
                "previous_validation": None,
            }
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_run_service_get_no_jsonl_poll_on_active_and_error_message_and_steer(
    tmp_path: Path, sample_itinerary: dict, monkeypatch
):
    service = RunService(RunDatabase(tmp_path / "jobs.db"))
    trace_dir = tmp_path / "runs"
    app = create_app(trace_dir=trace_dir, run_service=service, memory_factory=lambda: None)
    manager = app.state.run_manager

    calls: list[Path | None] = []
    orig_read_verif = web_runs._read_run_end_verification_status

    def spy_read(path: Path | None):
        calls.append(path)
        return orig_read_verif(path)

    monkeypatch.setattr(web_runs, "_read_run_end_verification_status", spy_read)

    try:
        ref = service.create("杭州两日游", session_id="s-svc", user_id="local-user")
        trace = Trace(run_id=ref.run_id, trace_dir=str(trace_dir))
        trace.event("run_start", query="杭州两日游", user_id="local-user", session_id="s-svc")
        trace.close()

        # Active queued/running runs must NEVER read .jsonl verification status.
        rec_queued = manager.get(ref.run_id, user_id="local-user")
        assert rec_queued.status == "queued"
        assert calls == []

        service.claim_one("worker-1")
        rec_running = manager.get(ref.run_id, user_id="local-user")
        assert rec_running.status == "running"
        assert calls == []

        # Steer on active run_service run emits steer_received when trace exists and cancels cleanly.
        steered = await manager.steer(
            ref.run_id,
            {"query": "改去灵隐寺"},
            user_id="local-user",
        )
        assert steered["steered"] is True
        events = [
            json.loads(line)
            for line in (trace_dir / f"{ref.run_id}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert any(ev.get("event") == "steer_received" for ev in events)

        # Terminal failed run resolves human-readable error_message from trace over opaque error_code.
        failed_ref = service.create("成都两日游", session_id="s-fail", user_id="local-user")
        fail_trace = Trace(run_id=failed_ref.run_id, trace_dir=str(trace_dir))
        fail_trace.event("run_start", query="成都两日游", user_id="local-user", session_id="s-fail")
        fail_trace.event(
            "run_end",
            status="failed",
            error_code="RuntimeError",
            error_message="模型服务返回了可读错误说明",
        )
        fail_trace.close()
        claimed = service.claim_one("worker-2")
        while claimed and claimed["run_id"] != failed_ref.run_id:
            claimed = service.claim_one("worker-2")
        assert claimed is not None and claimed["run_id"] == failed_ref.run_id
        assert service.transition(
            failed_ref.run_id,
            expect=("running",),
            to_status="failed",
            worker_id="worker-2",
            error_code="RuntimeError",
        )
        failed_rec = manager.get(failed_ref.run_id, user_id="local-user")
        assert failed_rec.error == "模型服务返回了可读错误说明"

        # _run_background_enrichment seeds from record.itinerary when itinerary_path is absent.
        itin = deepcopy(sample_itinerary)
        itin["map_places"] = [
            {
                "id": "p_lake",
                "name": "西湖",
                "geo": {"lng": 120.15, "lat": 30.25},
                "coordinate_system": "GCJ-02",
                "source": {"kind": "tool"},
                "day_indexes": [0],
            }
        ]
        enr_rec = RunRecord(
            run_id="enr-seed-1",
            query="杭州两日游",
            session_id="s-enr",
            user_id="local-user",
            status="submitted",
            itinerary=itin,
            itinerary_path=None,
            trace_path=trace_dir / "enr-seed-1.jsonl",
        )
        enr_rec.trace_path.write_text(
            json.dumps({"event": "run_start", "run_id": enr_rec.run_id, "query": enr_rec.query}) + "\n",
            encoding="utf-8",
        )
        seen_questions: list[str] = []

        class _Reg:
            def get(self, name: str):
                return (SimpleNamespace(timeout_s=5.0), None) if name == "data__diandian_ask" else None

            async def execute(self, _name: str, args: dict, **_k) -> str:
                seen_questions.append(str(args.get("question") or ""))
                return json.dumps(
                    {
                        "ok": True,
                        "data": {
                            "answer": "建议去西湖周边散步。",
                            "citations": [],
                        },
                    }
                )

        enr_rec.background_enrichment = {
            "status": "running",
            "personas": ["点点"],
            "succeeded": [],
            "failed": [],
        }
        with patch("agent.runtime.tool_cards.annotate_tool_card_proximity") as prox_spy:
            await manager._run_background_enrichment(
                enr_rec,
                _Reg(),
                {"query": "杭州两日游", "destination": "杭州", "has_diandian": True, "has_rednote": False},
            )
            assert seen_questions and "杭州" in seen_questions[0]
            assert prox_spy.called and prox_spy.call_args.args[1] == itin
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_refresh_facts_combines_messages_and_new_messages_for_select_hotel(
    sample_itinerary: dict,
):
    raw = deepcopy(sample_itinerary)
    raw["hotel_search"] = {
        "selected_id": "hotel-1",
        "offers": [
            {
                "id": "hotel-1",
                "name": "西湖酒店",
                "room_name": "大床房",
                "breakfast": "含早",
                "cancellation": "免费取消",
                "price_cny": 500,
                "nightly_cny": 500,
                "nights": 1,
                "total_cny": 500,
                "source": {"kind": "tool", "tool": "rollinggo__getHotelDetail", "evidence_id": "old_ev"},
            }
        ],
    }

    old_messages = [{"role": "user", "content": "杭州两日游"}]
    new_messages: list[dict] = []

    class _Exec:
        def __init__(self):
            self.messages = new_messages

        async def __call__(self, tool: str, args: dict):
            return {"ok": True, "tool": tool, "data": {}, "evidence_id": "new_ev_999"}

    refreshed_hotel_state = {
        **raw,
        "hotel_search": {
            "selected_id": "hotel-1",
            "offers": [
                {
                    "id": "hotel-1",
                    "name": "西湖酒店",
                    "room_name": "大床房",
                    "breakfast": "含早",
                    "cancellation": "免费取消",
                    "price_cny": 520,
                    "nightly_cny": 520,
                    "nights": 1,
                    "total_cny": 520,
                    "source": {"kind": "tool", "tool": "rollinggo__getHotelDetail", "evidence_id": "new_ev_999"},
                }
            ],
        },
    }

    async def fake_search_hotels(itinerary, execute, **_kwargs):
        new_messages.append({"role": "tool", "tool_call_id": "new_ev_999", "content": "{}"})
        return refreshed_hotel_state

    seen_messages: list[list[dict]] = []

    def fake_select_hotel(itinerary, offer_id, *, messages=None):
        seen_messages.append(list(messages or []))
        return itinerary

    with (
        patch("agent.web.research.search_hotels", side_effect=fake_search_hotels),
        patch("agent.web.research.select_hotel", side_effect=fake_select_hotel),
    ):
        await refresh_facts(raw, old_messages, _Exec(), ["hotel"], new_messages=new_messages)

    assert len(seen_messages) == 1
    assert any(m.get("tool_call_id") == "new_ev_999" for m in seen_messages[0])
    assert any(m.get("role") == "user" for m in seen_messages[0])


@pytest.mark.asyncio
async def test_reset_registry_honors_borrows_and_map_nearby_forwards_coordinate_system(
    tmp_path: Path,
):
    closed: list[int] = []

    class _GW:
        async def __aexit__(self, *_a):
            closed.append(1)

    mgr = RunManager(
        trace_dir=tmp_path / "reg_runs",
        registry_factory=lambda: ({"ok": True}, _GW()),
        memory_factory=lambda: None,
    )
    try:
        async with mgr.borrow_registry() as reg:
            assert reg == {"ok": True}
            assert await mgr.reset_registry() is False
            assert mgr._registry_dirty is True
            assert closed == []
        assert closed == [1]
        assert mgr._registry_dirty is False
    finally:
        await mgr.shutdown()

    from agent.web import maps as web_maps

    web_maps._NEARBY_CACHE.clear()
    app = create_app(trace_dir=tmp_path / "map_runs", memory_factory=lambda: None)
    calls: list[dict] = []

    async def fake_nearby(lat, lng, **kwargs):
        calls.append({"lat": lat, "lng": lng, **kwargs})
        return {"ok": True, "source": "osm", "category": "food", "radius_m": 1000, "items": []}

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            with patch("agent.web.maps.search_nearby_pois", side_effect=fake_nearby):
                r1 = await client.post(
                    "/api/maps/nearby",
                    json={"lat": 22.3, "lng": 114.17, "destination": "香港", "coordinate_system": "WGS84"},
                )
                r2 = await client.post(
                    "/api/maps/nearby",
                    json={"lat": 22.3, "lng": 114.17, "destination": "香港", "coordinate_system": "GCJ-02"},
                )
        assert r1.status_code == 200 and r2.status_code == 200
        assert [c["coordinate_system"] for c in calls] == ["WGS84", "GCJ-02"]
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_capabilities_auth_mode_forwarding_and_static_spa_csp_headers(
    tmp_path: Path, monkeypatch
):
    seen_ollama_auth: list[str | None] = []
    seen_mcp_auth: list[str | None] = []

    async def fake_ollama(_checked_at: str, _profile_id: str | None = None, *, auth_mode: str | None = None):
        seen_ollama_auth.append(auth_mode)
        return web_cap._module(
            "ollama", "Ollama", configured=True, reachable=False, status="unavailable", reason="ok", checked_at=_checked_at
        )

    def fake_mcp(_checked_at: str, *, auth_mode: str | None = None):
        seen_mcp_auth.append(auth_mode)
        return []

    monkeypatch.setattr(web_cap, "_ollama_module", fake_ollama)
    monkeypatch.setattr(web_cap, "_mcp_modules", fake_mcp)
    await web_cap.inspect_capabilities(registry_ready=False, auth_mode="public")
    assert seen_ollama_auth == ["public"]
    assert seen_mcp_auth == ["public"]

    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<!doctype html><html><body>SPA</body></html>", encoding="utf-8")
    (dist_dir / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")
    monkeypatch.setattr(web_app, "_WEB_DIST_DIR", dist_dir)

    app = create_app(trace_dir=tmp_path / "spa_runs", memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            html_resp = await client.get("/")
            assert html_resp.status_code == 200
            assert html_resp.headers["x-content-type-options"] == "nosniff"
            assert html_resp.headers["x-frame-options"] == "DENY"
            assert html_resp.headers["referrer-policy"] == "no-referrer"
            csp = html_resp.headers["content-security-policy"]
            assert "default-src 'self'" in csp
            assert "https://webapi.amap.com" in csp
            assert "https://tile.openstreetmap.org" in csp
            assert "frame-ancestors 'none'" in csp

            js_resp = await client.get("/assets/app.js")
            assert js_resp.status_code == 200
            assert js_resp.headers["x-content-type-options"] == "nosniff"
            assert js_resp.headers["x-frame-options"] == "DENY"
            assert js_resp.headers["referrer-policy"] == "no-referrer"

            api_resp = await client.get("/api/health")
            assert api_resp.status_code == 200
            assert api_resp.headers["content-security-policy"] == "default-src 'none'; frame-ancestors 'none'"
    finally:
        await app.state.run_manager.shutdown()


def test_infer_verification_status_matches_compute_verification_status(sample_itinerary: dict):
    clean = deepcopy(sample_itinerary)
    assert _infer_verification_status_from_itinerary(clean) == compute_verification_status(
        clean, allow_legacy_local_self_arranged=True
    )[1]

    legacy_local = deepcopy(sample_itinerary)
    legacy_local["transport_coverage"] = [{"kind": "local", "status": "self_arranged"}]
    assert _infer_verification_status_from_itinerary(legacy_local) is None
    assert compute_verification_status(legacy_local, allow_legacy_local_self_arranged=False)[1] == "evidence_unverified"

    stale_quote = deepcopy(sample_itinerary)
    stale_quote["travel_quotes"] = [{"category": "hotel", "stale": True}]
    assert _infer_verification_status_from_itinerary(stale_quote) == "evidence_unverified"

    unverified_adv = deepcopy(sample_itinerary)
    unverified_adv["advisories"] = [{"code": "local_transfer_manual_arrangement", "message": "手动"}]
    assert _infer_verification_status_from_itinerary(unverified_adv) == "evidence_unverified"


@pytest.mark.asyncio
async def test_run_manager_execute_uses_shared_execution_context(
    tmp_path: Path, sample_itinerary: dict
):
    from agent.runtime.finalization import (
        active_deep_research,
        active_deferred_discovery,
        active_previous_itinerary,
        active_reply_to,
        active_reusable_evidence,
    )

    observed: dict = {}

    async def fake_agent(query: str, *, trace: Trace, **_kwargs):
        observed["query"] = query
        observed["previous"] = active_previous_itinerary.get()
        observed["reply_to"] = active_reply_to.get()
        observed["deep"] = active_deep_research.get()
        observed["deferred"] = active_deferred_discovery.get()
        observed["reusable"] = active_reusable_evidence.get()
        trace.event("run_start", query=query)
        trace.event("run_end", status="submitted")
        return {"status": "submitted", "answer": "完成", "itinerary": deepcopy(sample_itinerary), "issues": []}

    app = create_app(
        trace_dir=tmp_path / "exec_runs",
        registry_factory=lambda: object(),
        run_agent_fn=fake_agent,
        memory_factory=lambda: None,
    )
    manager = app.state.run_manager
    try:
        rec = await manager.create(
            {
                "query": "我们一家三口带老人和孩子去杭州玩2天",
                "session_id": "s-ctx",
                "deep_research": True,
                "reply_to": {"summary": "西湖游船"},
            }
        )
        await rec.task
        assert rec.status == "submitted"
        assert observed["deep"] is True
        assert observed["reply_to"] == {"summary": "西湖游船"}
        assert isinstance(observed["deferred"], dict)
        events = manager.public_events(rec)
        assert any(
            ev.get("event") == "tool_result" and ev.get("name") == "local__mediate_group"
            for ev in events
        )
        # ContextVars reset cleanly after _execute exits.
        assert active_previous_itinerary.get() is None
        assert active_reply_to.get() is None
        assert active_deferred_discovery.get() is None
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_run_service_active_record_prune_protection_and_registry_reset_contract(
    tmp_path: Path, monkeypatch
):
    closed: list[int] = []

    class _GW:
        async def __aexit__(self, *_a):
            closed.append(1)

    service = RunService(RunDatabase(tmp_path / "jobs.db"))
    mgr = RunManager(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: ({"ok": True}, _GW()),
        memory_factory=lambda: None,
        run_service=service,
    )
    try:
        # 1) _prune_records protects run_service records in active statuses even when task=None.
        monkeypatch.setattr(web_runs, "MAX_IN_MEMORY_RECORDS", 4)
        active_statuses = ("queued", "running", "cancelling", "waiting_approval")
        for idx, status in enumerate(active_statuses):
            mgr.records[f"active-{idx}"] = RunRecord(
                run_id=f"active-{idx}",
                query="杭州两日游",
                session_id="s-prune",
                user_id="local-user",
                status=status,
                created_at=f"2020-01-01T00:00:0{idx}Z",
                task=None,
                enrichment_task=None,
            )
        for idx in range(2):
            mgr.records[f"done-{idx}"] = RunRecord(
                run_id=f"done-{idx}",
                query="杭州两日游",
                session_id="s-prune",
                user_id="local-user",
                status="submitted",
                created_at=f"2020-01-02T00:00:0{idx}Z",
            )
        mgr._prune_records()
        assert {f"active-{i}" for i in range(4)}.issubset(mgr.records.keys())
        assert "done-0" not in mgr.records
        assert "done-1" not in mgr.records

        # 2) Remote run_service queued record (task=None, enrichment_task=None) does NOT wedge reset_registry().
        async with mgr.borrow_registry():
            pass
        remote_rec = mgr.records["active-0"]
        assert mgr._is_active_record(remote_rec) is False
        assert mgr._has_active_records() is False
        assert await mgr.reset_registry() is True
        assert mgr._registry_dirty is False
        assert closed == [1]

        # 3) An active local enrichment_task (or task) on a run_service record defers reset_registry().
        async with mgr.borrow_registry():
            pass
        gate = asyncio.Event()

        async def _hold():
            await gate.wait()

        local_task = asyncio.create_task(_hold())
        mgr.records["active-1"].enrichment_task = local_task
        assert mgr._is_active_record(mgr.records["active-1"]) is True
        assert mgr._has_active_records() is True
        assert await mgr.reset_registry() is False
        assert mgr._registry_dirty is True
        assert closed == [1]

        gate.set()
        await local_task
        assert mgr._is_active_record(mgr.records["active-1"]) is False
        assert await mgr.reset_registry() is True
        assert mgr._registry_dirty is False
        assert closed == [1, 1]
    finally:
        await mgr.shutdown()


@pytest.mark.asyncio
async def test_cancelled_run_evidence_checkpoint_and_steer_reuse_in_run_manager_and_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_itinerary: dict
) -> None:
    from agent.integrations.evidence import EvidenceExecutor
    from agent.integrations.registry import UnifiedRegistry
    from agent.runtime import orchestrator as run_orchestrator
    from agent.runtime import worker as run_worker
    from agent.runtime.finalization import active_reusable_evidence
    from agent.schemas import ToolSpec
    from tests.conftest import FakeLLM

    # 1) EvidenceExecutor checkpoints .messages.json on ok tool results; loop checkpoints on abort.
    trace_dir = tmp_path / "chk_runs"
    trace1 = Trace(run_id="chk1", trace_dir=str(trace_dir))

    class _Reg:
        def get(self, name: str):
            if name != "data__amap_geocode":
                return None
            return (
                ToolSpec(
                    external_name=name,
                    kind="native",
                    namespace="data",
                    real_name="amap_geocode",
                    description="geocode",
                    parameters={"type": "object", "properties": {}},
                    capability="geo",
                ),
            )

        async def execute(self, name: str, args: dict, **_kwargs):
            return json.dumps(
                {"ok": True, "tool": name, "data": {"geocodes": [{"location": "120.15,30.27"}]}},
                ensure_ascii=False,
            )

    msgs: list[dict] = [{"role": "user", "name": "user_request", "content": "上海去杭州玩2天"}]
    ex = EvidenceExecutor(_Reg(), msgs, trace=trace1)
    env = await ex("data__amap_geocode", {"address": "杭州", "city": "杭州"})
    assert env["ok"] is True
    saved_msg_path = trace_dir / "chk1.messages.json"
    assert saved_msg_path.is_file()
    assert len(json.loads(saved_msg_path.read_text(encoding="utf-8"))) == 3
    trace1.close()

    # Loop abort checkpoint on _CooperativeStop / CancelledError via orchestrator.run_agent.
    trace2 = Trace(run_id="chk2", trace_dir=str(trace_dir))

    async def _aborting_plan_phase(*, setup, **_kwargs):
        setup.messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c_rail", "type": "function", "function": {"name": "rail__get-tickets", "arguments": "{}"}}
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "c_rail",
                    "content": json.dumps({"ok": True, "tool": "rail__get-tickets", "data": [{"train": "G101"}]}),
                },
            ]
        )
        raise run_worker._CooperativeStop()

    with (
        patch.object(run_orchestrator.planning_phase, "_plan_phase", side_effect=_aborting_plan_phase),
        pytest.raises(run_worker._CooperativeStop),
    ):
        await run_orchestrator.run_agent(
            "上海去杭州玩2天",
            registry=UnifiedRegistry([]),
            llm=FakeLLM([]),
            model="stub",
            trace=trace2,
            enable_planning=True,
        )
    trace2.close()
    assert (trace_dir / "chk2.messages.json").is_file()
    assert any(m.get("role") == "tool" for m in json.loads((trace_dir / "chk2.messages.json").read_text(encoding="utf-8")))

    # 2) RunManager & Worker collect reusable evidence from cancelled/cancelling runs + cross-run merge + dest filter.
    mgr = RunManager(trace_dir=trace_dir, memory_factory=lambda: None)
    mgr.records["older-hz"] = RunRecord(
        run_id="older-hz",
        query="带婴儿车",
        session_id="sess-r",
        user_id="local-user",
        status="cancelled",
        base_query_override="上海出发去杭州玩2天，2026-12-10至2026-12-11，预算800元",
        created_at="2026-12-01T09:00:00Z",
        messages_path=trace_dir / "older-hz.messages.json",
    )
    (trace_dir / "older-hz.messages.json").write_text(
        json.dumps(
            [
                {"role": "user", "name": "user_request", "content": "出发地：上海\n目的地：杭州。\n行期：2026-12-10至2026-12-11。\n2天。\n本次补充：带婴儿车"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "d1", "type": "function", "function": {"name": "data__guide_search", "arguments": "{\"q\":\"杭州\"}"}}]},
                {"role": "tool", "tool_call_id": "d1", "content": json.dumps({"ok": True, "tool": "data__guide_search", "data": {"items": [{"title": "西湖"}]}})},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    mgr.records["newer-hz"] = RunRecord(
        run_id="newer-hz",
        query="爱吃辣",
        session_id="sess-r",
        user_id="local-user",
        status="cancelling",
        created_at="2026-12-01T10:00:00Z",
        messages_path=trace_dir / "chk2.messages.json",
    )
    (trace_dir / "chk2.messages.json").write_text(
        json.dumps(
            [
                {"role": "user", "name": "user_request", "content": "出发地：上海\n目的地：杭州。\n行期：2026-12-10至2026-12-11。\n2天。\n本次补充：爱吃辣"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c_rail", "type": "function", "function": {"name": "rail__get-tickets", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c_rail", "content": json.dumps({"ok": True, "tool": "rail__get-tickets", "data": [{"train": "G101"}]})},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    mgr.records["other-nj"] = RunRecord(
        run_id="other-nj",
        query="上海去南京玩2天",
        session_id="sess-r",
        user_id="local-user",
        status="submitted",
        created_at="2026-12-01T11:00:00Z",
        messages_path=trace_dir / "other-nj.messages.json",
    )
    (trace_dir / "other-nj.messages.json").write_text(
        json.dumps(
            [
                {"role": "user", "name": "user_request", "content": "上海去南京玩2天"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "geo_nj", "type": "function", "function": {"name": "data__amap_geocode", "arguments": "{\"city\":\"南京\"}"}}]},
                {"role": "tool", "tool_call_id": "geo_nj", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": {"location": "118,32"}})},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ev = mgr._latest_session_evidence(
        "sess-r",
        "local-user",
        exclude_run_id="self-run",
        target_destination="杭州",
    )
    assert ev is not None
    assert ev["source_run_id"] == "newer-hz"
    assert ev["destination"] == "杭州"
    assert len(ev["rail_pairs"]) == 1
    assert len(ev["discovery_pairs"]) == 1
    assert ev["geo_pairs"] == []  # Nanjing run excluded by destination filter

    # 3) Worker execute_agent also recovers DB session evidence when opts lacks reusable_evidence.
    db_path = tmp_path / "worker_reuse.db"
    service = RunService(RunDatabase(db_path))
    monkeypatch.setenv("AGENT_RUN_DB_PATH", str(db_path))
    monkeypatch.setattr("agent.integrations.setup.build_registry", AsyncMock(return_value=(UnifiedRegistry([]), None)))
    monkeypatch.setattr("agent.llm.router.build_run_provider", lambda *_a, **_kw: (FakeLLM([]), "stub", None))
    monkeypatch.setattr("agent.config.settings.memory_enabled", False)

    prior_ref = service.create("上海去杭州玩2天", session_id="sess-w", user_id="local-user")
    service.claim_one("w-1", lease_s=60)
    service.request_cancel(prior_ref.run_id, user_id="local-user")
    service.transition(prior_ref.run_id, expect=("cancelling",), to_status="cancelled")
    (trace_dir / f"{prior_ref.run_id}.messages.json").write_text(
        json.dumps(
            [
                {"role": "user", "name": "user_request", "content": "上海去杭州玩2天"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "w_rail", "type": "function", "function": {"name": "rail__get-tickets", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "w_rail", "content": json.dumps({"ok": True, "tool": "rail__get-tickets", "data": [{"train": "G7301"}]})},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    captured_worker: dict = {}

    async def fake_worker_agent(query: str, **_kwargs):
        captured_worker["query"] = query
        captured_worker["evidence"] = active_reusable_evidence.get()
        return {"status": "submitted", "answer": "完成", "itinerary": deepcopy(sample_itinerary), "issues": []}

    monkeypatch.setattr("agent.runtime.orchestrator.run_agent", fake_worker_agent)
    job = {
        "run_id": "new-worker-run",
        "session_id": "sess-w",
        "user_id": "local-user",
        "query": "带婴儿车",
        "model_profile": None,
        "max_steps": 4,
        "attempts": 1,
        "options": {"base_query_override": "上海去杭州玩2天，预算800元"},
    }
    await run_worker.execute_agent(job, lambda: False, trace_dir=trace_dir)
    monkeypatch.delenv("AGENT_RUN_DB_PATH", raising=False)
    assert "杭州" in captured_worker["query"] and "带婴儿车" in captured_worker["query"]
    assert captured_worker["evidence"] is not None
    assert len(captured_worker["evidence"]["rail_pairs"]) == 1

    # 4) End-to-end RunManager /steer: interrupted run1 (no itinerary) passes reusable_evidence + base slots to run2.
    turn1_gate = asyncio.Event()
    observed_runs: list[dict] = []

    async def steer_reuse_runner(query: str, *, trace: Trace, steer_check=None, **_kwargs):
        observed_runs.append({"query": query, "evidence": active_reusable_evidence.get()})
        trace.event("run_start", query=query)
        if "带婴儿车" not in query:
            (trace_dir / "steer_e2e").mkdir(parents=True, exist_ok=True)
            trace.save_messages(
                [
                    {"role": "user", "name": "user_request", "content": query},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "s_rail", "type": "function", "function": {"name": "rail__get-tickets", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "s_rail", "content": json.dumps({"ok": True, "tool": "rail__get-tickets", "data": [{"train": "G7501"}]})},
                ]
            )
            turn1_gate.set()
            for _ in range(50):
                if steer_check and steer_check():
                    return {"status": "cancelled", "answer": "", "itinerary": None, "issues": []}
                await asyncio.sleep(0.02)
            return {"status": "cancelled", "answer": "", "itinerary": None, "issues": []}
        return {"status": "submitted", "answer": "ok", "itinerary": deepcopy(sample_itinerary), "issues": []}

    class _GW:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return None

    app = create_app(
        trace_dir=trace_dir / "steer_e2e",
        registry_factory=lambda: (object(), _GW()),
        run_agent_fn=steer_reuse_runner,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r1_resp = await client.post("/api/runs", json={"query": "上海出发去杭州玩2天，预算800元"})
            assert r1_resp.status_code in (200, 201, 202)
            r1 = r1_resp.json()
            await asyncio.wait_for(turn1_gate.wait(), timeout=2.0)
            steered = await client.post(
                f"/api/runs/{r1['run_id']}/steer",
                json={"query": "带婴儿车"},
            )
            assert steered.status_code == 202
            r2_id = steered.json()["run"]["run_id"]
            for _ in range(50):
                r2 = (await client.get(f"/api/runs/{r2_id}")).json()
                if r2["status"] == "submitted":
                    break
                await asyncio.sleep(0.02)
            assert r2["status"] == "submitted"
            assert len(observed_runs) >= 2
            assert "杭州" in observed_runs[-1]["query"] and "带婴儿车" in observed_runs[-1]["query"]
            assert observed_runs[-1]["evidence"] is not None
            assert len(observed_runs[-1]["evidence"]["rail_pairs"]) == 1
    finally:
        await app.state.run_manager.shutdown()
