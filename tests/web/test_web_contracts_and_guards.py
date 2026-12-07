"""Unit tests for P0/P1/P2 web API contracts, security guards, and resilience fixes."""

from __future__ import annotations

import asyncio
import base64
import json
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from agent.config import settings
from agent.runtime.service import RunService
from agent.runtime.trace import Trace
from agent.storage.db import RunDatabase
from agent.web import app as web_app
from agent.web import media as web_media
from agent.web.app import create_app
from agent.web.auth import Principal
from agent.web.projection import _project_event
from agent.web.research import atomic_json, revision
from agent.web.runs import RunRecord
from agent.web.security import APISecurityMiddleware
from agent.web.workspace import WorkspaceStore, WorkspaceUpdate


class _NoopGateway:
    async def __aexit__(self, *_args):
        return None


@pytest.mark.asyncio
async def test_direct_mention_handles_prior_run_without_destination_hint(tmp_path: Path):
    seen_prev: list[dict | None] = []

    async def fake_direct_tool(intent, query, *, previous_itinerary=None, trace=None, **_kwargs):
        seen_prev.append(previous_itinerary)
        if trace is not None:
            trace.event("run_start", query=query)
            trace.event("run_end", status="finished")
        return {"status": "finished", "answer": f"已查 {intent.target}", "preserve_itinerary": True}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _NoopGateway()),
        memory_factory=lambda: None,
    )
    manager = app.state.run_manager
    prior = RunRecord(
        run_id="prior-1",
        query="想去大理玩3天",
        session_id="sess-direct",
        user_id="local-user",
        status="finished",
        created_at="2026-10-01T10:00:00Z",
    )
    manager.records[prior.run_id] = prior

    try:
        with patch("agent.runtime.direct_tool.run_direct_tool", side_effect=fake_direct_tool):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                resp = await client.post(
                    "/api/runs",
                    json={"query": "@点点 推荐当地美食", "session_id": "sess-direct"},
                )
                assert resp.status_code == 202
                run_id = resp.json()["run_id"]
                rec = manager.get(run_id)
                if rec.task:
                    await rec.task
                assert rec.status == "finished"
                assert seen_prev and seen_prev[0] is not None
                assert seen_prev[0]["request_summary"]["destination"] == "大理"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_security_forwarded_proto_rate_limit_keying_and_cors_order(monkeypatch):
    monkeypatch.setattr(settings, "api_allowed_hosts", "proxy.example.invalid,custom-proxy.example")

    async def ok_endpoint(_request):
        return JSONResponse({"ok": True})

    app = Starlette(
        routes=[
            Route("/api/runs", ok_endpoint, methods=["POST"]),
            Route("/api/maps/config", ok_endpoint, methods=["GET"]),
            Route("/api/destination-image", ok_endpoint, methods=["GET"]),
            Route("/api/fx/rates", ok_endpoint, methods=["GET"]),
        ],
        middleware=[
            Middleware(
                web_app.CORSMiddleware,
                allow_origins=["http://localhost:5173"],
                allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
                allow_headers=["Authorization", "Content-Type", "Last-Event-ID"],
            ),
            Middleware(APISecurityMiddleware, max_body_bytes=16, posts_per_minute=2),
        ],
    )

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 4321)), base_url="http://proxy.example.invalid") as client:
        # X-Forwarded-Proto=https matches https Origin on explicitly allowed proxy hosts
        allowed = await client.post(
            "/api/runs",
            json={"a": 1},
            headers={
                "Origin": "https://proxy.example.invalid",
                "X-Forwarded-Proto": "https",
                "X-Forwarded-For": "198.51.100.10",
            },
        )
        assert allowed.status_code == 200

        allowed_custom = await client.post(
            "/api/runs",
            json={"a": 1},
            headers={
                "Host": "custom-proxy.example",
                "Origin": "https://custom-proxy.example",
                "X-Forwarded-Proto": "https",
                "X-Forwarded-For": "198.51.100.11",
            },
        )
        assert allowed_custom.status_code == 200

        # Invalid X-Forwarded-Proto is ignored -> https origin rejected against http scope
        bad_proto = await client.post(
            "/api/runs",
            json={"a": 1},
            headers={
                "Origin": "https://proxy.example.invalid",
                "X-Forwarded-Proto": "javascript",
            },
        )
        assert bad_proto.status_code == 403
        assert bad_proto.json()["error"]["code"] == "ORIGIN_DENIED"

        # Rate limit isolates proxied users by X-Forwarded-For instead of collapsing into 127.0.0.1
        assert (await client.post("/api/runs", json={"a": 2}, headers={"Origin": "https://proxy.example.invalid", "X-Forwarded-Proto": "https", "X-Forwarded-For": "198.51.100.10"})).status_code == 200
        limited_user_a = await client.post("/api/runs", json={"a": 3}, headers={"Origin": "https://proxy.example.invalid", "X-Forwarded-Proto": "https", "X-Forwarded-For": "198.51.100.10"})
        assert limited_user_a.status_code == 429
        assert limited_user_a.json()["error"]["code"] == "RATE_LIMITED"
        assert limited_user_a.headers["Retry-After"] == "60"

        user_b = await client.post("/api/runs", json={"a": 1}, headers={"Origin": "https://proxy.example.invalid", "X-Forwarded-Proto": "https", "X-Forwarded-For": "198.51.100.99"})
        assert user_b.status_code == 200

        # Expensive GET endpoints are rate limited, plain /api/fx/rates is not
        for _ in range(2):
            assert (await client.get("/api/maps/config", headers={"X-Forwarded-For": "198.51.100.50"})).status_code == 200
        assert (await client.get("/api/maps/config", headers={"X-Forwarded-For": "198.51.100.50"})).status_code == 429

        for _ in range(2):
            assert (await client.get("/api/fx/rates?refresh=1", headers={"X-Forwarded-For": "198.51.100.51"})).status_code == 200
        assert (await client.get("/api/fx/rates?refresh=1", headers={"X-Forwarded-For": "198.51.100.51"})).status_code == 429
        for _ in range(4):
            assert (await client.get("/api/fx/rates", headers={"X-Forwarded-For": "198.51.100.51"})).status_code == 200

    # CORSMiddleware wraps APISecurityMiddleware so error responses include CORS headers
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost:8000") as client:
        too_large = await client.post(
            "/api/runs",
            content=b'{"payload":"too-large-body"}',
            headers={"Origin": "http://localhost:5173"},
        )
        assert too_large.status_code == 413
        assert too_large.headers.get("access-control-allow-origin") == "http://localhost:5173"


@pytest.mark.asyncio
async def test_sse_reacquires_event_reader_when_trace_path_appears_later(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("agent.web.app.SSE_POLL_SECONDS", 0.005)
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    manager = app.state.run_manager
    record = RunRecord(
        run_id="late-trace",
        query="杭州两日游",
        session_id="sess-sse",
        user_id="local-user",
        status="running",
        trace_path=None,
    )
    manager.records[record.run_id] = record

    async def delayed_trace():
        await asyncio.sleep(0.02)
        trace = Trace(run_id=record.run_id, trace_dir=str(manager.trace_dir))
        record.trace_path = trace.path
        trace.event("run_start", query=record.query)
        trace.event("run_end", status="finished")
        trace.close()
        record.status = "finished"

    record.task = asyncio.create_task(delayed_trace())
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(f"/api/runs/{record.run_id}/events")
            assert resp.status_code == 200
            assert "event: run_start" in resp.text
            assert "event: run_end" in resp.text
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_patch_itinerary_contract_and_persistence(tmp_path: Path, sample_itinerary: dict):
    service = RunService(RunDatabase(tmp_path / "jobs.db"))
    trace_dir = tmp_path / "runs"
    app = create_app(trace_dir=trace_dir, run_service=service, memory_factory=lambda: None)
    itin = deepcopy(sample_itinerary)
    itin["days"][0]["items"][0]["tips"] = "旧提示"

    async def finish_exec(job, _should_stop):
        return {"status": "finished", "outcome_status": "submitted", "answer": itin["answer"], "itinerary": itin, "issues": []}

    from agent.runtime.worker import Worker

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            created = (await client.post("/api/runs", json={"query": "杭州两日游", "session_id": "s-patch"})).json()
            run_id = created["run_id"]

            # Active run cannot be patched
            not_ready = await client.patch(f"/api/runs/{run_id}/itinerary", json={"title": "新标题"})
            assert not_ready.status_code == 409

            assert await Worker(service, executor=finish_exec).run_once()
            # Populate itinerary_path on disk as orchestrator does
            itin_path = trace_dir / f"{run_id}.itinerary.json"
            atomic_json(itin_path, itin)

            # Invalid patches
            assert (await client.patch(f"/api/runs/{run_id}/itinerary", json={})).status_code == 400
            assert (await client.patch(f"/api/runs/{run_id}/itinerary", json={"title": "   "})).status_code == 400
            assert (await client.patch(f"/api/runs/{run_id}/itinerary", json={"title": "x" * 161})).status_code == 400
            assert (await client.patch(f"/api/runs/{run_id}/itinerary", json={"item_updates": [{"day_index": 99, "item_index": 0, "tips": "ok"}]})).status_code == 400
            assert (await client.patch(f"/api/runs/{run_id}/itinerary", json={"item_updates": [{"day_index": True, "item_index": 0, "tips": "ok"}]})).status_code == 400
            assert (await client.patch(f"/api/runs/{run_id}/itinerary", json={"item_updates": [{"day_index": 0, "item_index": 0, "tips": "a" * 1001}]})).status_code == 400

            # Valid patch updates title + tips, persists to disk and run_service
            patched = await client.patch(
                f"/api/runs/{run_id}/itinerary",
                json={
                    "title": "  杭州慢游手账  ",
                    "item_updates": [{"day_index": 0, "item_index": 0, "tips": "记得带雨伞"}],
                },
            )
            assert patched.status_code == 200, patched.text
            body = patched.json()
            assert body["custom_title"] == "杭州慢游手账"
            assert body["days"][0]["items"][0]["tips"] == "记得带雨伞"

            disk = json.loads(itin_path.read_text(encoding="utf-8"))
            assert disk["custom_title"] == "杭州慢游手账"
            assert disk["days"][0]["items"][0]["tips"] == "记得带雨伞"
            assert service.get(run_id)["result"]["itinerary"]["custom_title"] == "杭州慢游手账"

            # Simulate a stale file projection after interruption before a SQLite commit.
            atomic_json(itin_path, itin)
            versions = await client.post(f"/api/runs/{run_id}/research", json={"action": "versions"})
            assert versions.json()["revision"] == revision(service.get(run_id)["result"]["itinerary"])
            patched_again = await client.patch(f"/api/runs/{run_id}/itinerary", json={"title": "杭州慢游"})
            assert patched_again.json()["days"][0]["items"][0]["tips"] == "记得带雨伞"
            assert json.loads(itin_path.read_text(encoding="utf-8")) == service.get(run_id)["result"]["itinerary"]

            # CORS preflight allows PATCH
            preflight = await client.options(
                f"/api/runs/{run_id}/itinerary",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "PATCH",
                },
            )
            assert preflight.status_code == 200
            assert "PATCH" in preflight.headers.get("access-control-allow-methods", "")
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_workspace_session_continuity_migrates_and_shares_across_turns(tmp_path: Path):
    app = create_app(trace_dir=tmp_path, memory_factory=lambda: None)
    manager = app.state.run_manager
    run1 = RunRecord("run-turn-1", "杭州", "sess-multi", "local-user", status="submitted", created_at="2026-10-01T10:00:00Z")
    run2 = RunRecord("run-turn-2", "改天去西湖", "sess-multi", "local-user", status="submitted", created_at="2026-10-01T10:05:00Z")
    other_user = RunRecord("run-other", "杭州", "sess-multi", "other-user", status="submitted", created_at="2026-10-01T10:06:00Z")
    manager.records.update({run1.run_id: run1, run2.run_id: run2, other_user.run_id: other_user})

    # Seed legacy run1-keyed row before session continuity
    store = WorkspaceStore(tmp_path)
    store.write(
        "run-turn-1",
        WorkspaceUpdate(revision=0, document={"notes": "第一轮笔记", "tasks": [{"id": "t1", "label": "订票", "done": True}]}),
        user_id="local-user",
    )

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # Reading run2 seamlessly migrates run1's state into session:sess-multi
            loaded = await client.get("/api/runs/run-turn-2/workspace")
            assert loaded.status_code == 200
            assert loaded.json()["revision"] == 1
            assert loaded.json()["document"]["notes"] == "第一轮笔记"

            # Stale revision 0 on run2 fails with 409 WORKSPACE_CONFLICT
            conflict = await client.put(
                "/api/runs/run-turn-2/workspace",
                json={"revision": 0, "document": {"notes": "覆盖"}},
            )
            assert conflict.status_code == 409
            assert conflict.json()["error"]["code"] == "WORKSPACE_CONFLICT"

            # Revision 1 succeeds and run1 sees the updated session workspace too
            updated = await client.put(
                "/api/runs/run-turn-2/workspace",
                json={"revision": 1, "document": {"notes": "第二轮更新", "tasks": []}},
            )
            assert updated.status_code == 200
            assert updated.json()["revision"] == 2
            run1_read = await client.get("/api/runs/run-turn-1/workspace")
            assert run1_read.json()["revision"] == 2
            assert run1_read.json()["document"]["notes"] == "第二轮更新"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_undo_and_replan_persist_to_run_service_and_redact(tmp_path: Path, sample_itinerary: dict):
    from agent.runtime.worker import Worker

    service = RunService(RunDatabase(tmp_path / "jobs.db"))
    trace_dir = tmp_path / "runs"
    app = create_app(trace_dir=trace_dir, run_service=service, memory_factory=lambda: None)
    itin = deepcopy(sample_itinerary)
    itin["days"][0]["items"] = [
        {"title": "灵隐寺", "time_slot": "08:30-10:30", "place_ids": ["lingyin"], "tips": "sk-secret123456"},  # public-scan: synthetic-fixture
        {"title": "西湖游船", "time_slot": "13:00-15:00", "place_ids": ["westlake"], "tips": "正常提示"},
        {"title": "河坊街", "time_slot": "17:00-19:00", "place_ids": ["hefang"], "tips": ""},
    ]

    async def finish_exec(job, _should_stop):
        return {"status": "submitted", "answer": itin["answer"], "itinerary": itin,
                "issues": [], "verification_status": "complete_verified"}

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            created = (await client.post("/api/runs", json={"query": "杭州", "session_id": "s-replan"})).json()
            run_id = created["run_id"]
            assert await Worker(service, executor=finish_exec).run_once()

            replanned = await client.post(
                f"/api/runs/{run_id}/replan-from-now",
                json={"day_index": 0, "current_time": "12:00", "skip_titles": ["西湖游船"], "reason": "下雨"},
            )
            assert replanned.status_code == 200, replanned.text
            replan_body = replanned.json()
            assert "sk-secret123456" not in json.dumps(replan_body, ensure_ascii=False)
            assert service.get(run_id)["result"]["itinerary"] == app.state.run_manager.get(run_id).itinerary
            assert replan_body["verification_status"] == "evidence_unverified"
            assert service.get(run_id)["result"]["verification_status"] == "evidence_unverified"
            assert any(issue.startswith("emergency_replan_pending:") for issue in replan_body["issues"])

        restarted = create_app(trace_dir=trace_dir, run_service=service, memory_factory=lambda: None)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restarted), base_url="http://test") as client:
                undone = await client.post(f"/api/runs/{run_id}/undo")
                assert undone.status_code == 200, undone.text
                undo_body = undone.json()
                assert "sk-secret123456" not in json.dumps(undo_body, ensure_ascii=False)
                assert undo_body["verification_status"] == "complete_verified"
                assert len(service.get(run_id)["result"]["itinerary"]["days"][0]["items"]) == 3
                assert (await client.post(f"/api/runs/{run_id}/undo")).status_code == 404
        finally:
            await restarted.state.run_manager.shutdown()
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("sqlite", [False, True])
@pytest.mark.parametrize("previous_pending", [False, True])
async def test_undo_restores_the_version_validation_in_history_after_restart(
    tmp_path: Path, sample_itinerary: dict, monkeypatch, sqlite, previous_pending,
):
    from agent.runtime.worker import Worker

    monkeypatch.delenv("AGENT_RUN_DB_PATH", raising=False)
    trace_dir = tmp_path / "runs"
    service = RunService(RunDatabase(tmp_path / "jobs.db")) if sqlite else None
    old_status = "evidence_unverified" if previous_pending else "complete_verified"
    new_status = "complete_verified" if previous_pending else "evidence_unverified"

    async def run(query, *, trace, **kwargs):
        old = "修改" not in query
        itinerary = deepcopy(sample_itinerary)
        itinerary["transport"][0]["status"] = "pending" if old == previous_pending else "verified"
        itinerary["days"][0]["items"][0]["title"] = "西湖" if old else "西湖新景"
        verification = old_status if old else new_status
        issues = ["首版证据待补"] if old and previous_pending else ["新版证据待补"] if not old and not previous_pending else []
        trace.event("run_start", query=query, session_id=kwargs["session_id"])
        trace.event("output_validated", issues=issues)
        trace.event("run_end", status="submitted", verification_status=verification)
        trace.save_itinerary(itinerary)
        return {"status": "submitted", "answer": itinerary["answer"], "itinerary": itinerary,
                "verification_status": verification, "issues": issues}

    async def execute(job, should_stop):
        trace = Trace(run_id=job["run_id"], trace_dir=str(trace_dir))
        try:
            return await run(job["query"], trace=trace, session_id=job["session_id"])
        finally:
            trace.close()

    def make_app():
        return create_app(trace_dir=trace_dir, run_service=service, run_agent_fn=run,
                          registry_factory=lambda: (object(), _NoopGateway()), memory_factory=lambda: None)

    app = make_app()
    session_id = "undo-validation"
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for query in ("杭州一日游", "修改西湖安排"):
                created = await client.post("/api/runs", json={"query": query, "session_id": session_id})
                assert created.status_code in (200, 202), created.text
                run_id = created.json()["run_id"]
                if service:
                    assert await Worker(service, executor=execute).run_once()
                else:
                    await app.state.run_manager.get(run_id).task
    finally:
        await app.state.run_manager.shutdown()

    app = make_app()
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            latest = (await client.get(f"/api/runs/{run_id}")).json()
            assert latest["verification_status"] == new_status
            undone = await client.post(f"/api/runs/{run_id}/undo")
            assert undone.status_code == 200, undone.text
            assert undone.json()["verification_status"] == old_status
    finally:
        await app.state.run_manager.shutdown()

    restarted = make_app()
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restarted), base_url="http://test") as client:
            detail = (await client.get(f"/api/runs/{run_id}")).json()
            history = (await client.get(f"/api/sessions/{session_id}/timeline")).json()
            assert history["itinerary"]["days"][0]["items"][0]["title"] == "西湖"
            assert history["latest_verification_status"] == old_status
            assert detail["issues"] == (["首版证据待补"] if previous_pending else [])
            assert detail["verification_status"] == old_status
            assert detail["itinerary"]["transport"][0]["status"] == ("pending" if previous_pending else "verified")
            assert (await client.post(f"/api/runs/{run_id}/undo")).status_code == 404
    finally:
        await restarted.state.run_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_write", ["itinerary", "messages", "map_messages", "sqlite_commit"])
async def test_failed_itinerary_save_keeps_api_database_and_files_in_sync(
    tmp_path: Path, sample_itinerary: dict, monkeypatch, failed_write,
):
    from agent.runtime.worker import Worker
    from agent.web import maps, research

    trace_dir = tmp_path / "runs"
    service = RunService(RunDatabase(tmp_path / "jobs.db"))
    app = create_app(trace_dir=trace_dir, run_service=service, memory_factory=lambda: None)

    async def finish(job, should_stop):
        return {"status": "submitted", "answer": sample_itinerary["answer"],
                "itinerary": sample_itinerary, "issues": [], "verification_status": "complete_verified"}

    run_id = service.create("杭州一日游").run_id
    assert await Worker(service, executor=finish).run_once()
    itinerary_path = trace_dir / f"{run_id}.itinerary.json"
    messages_path = trace_dir / f"{run_id}.messages.json"
    atomic_json(itinerary_path, sample_itinerary)
    atomic_json(messages_path, [])
    before = service.get(run_id)["result"]
    old_itinerary_file, old_messages_file = itinerary_path.read_bytes(), messages_path.read_bytes()

    def failing_file(path, value):
        if path == (itinerary_path if failed_write == "itinerary" else messages_path):
            raise OSError("injected file write failure")
        atomic_json(path, value)

    transaction = service.db.transaction

    @contextmanager
    def failing_commit(*, write=False):
        with transaction(write=write) as connection:
            yield connection
            if write:
                raise OSError("injected SQLite commit failure")

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            with monkeypatch.context() as patcher:
                if failed_write == "sqlite_commit":
                    patcher.setattr(service.db, "transaction", failing_commit)
                else:
                    patcher.setattr(research, "atomic_json", failing_file)
                if failed_write == "messages":
                    proposal_id = "a" * 32
                    folder = trace_dir / "revisions" / run_id
                    updated = {**sample_itinerary, "custom_title": "将被撤回的更新"}
                    atomic_json(folder / f"{proposal_id}.json", {
                        "before": sample_itinerary, "after": updated, "base_revision": revision(sample_itinerary),
                        "messages": [{"role": "assistant", "content": "新材料"}],
                    })
                    rejected = await client.post(f"/api/runs/{run_id}/research",
                                                 json={"action": "apply", "proposal_id": proposal_id})
                elif failed_write == "map_messages":
                    async def complete_map(before, messages, execute, *, timeout_s):
                        return {**before, "custom_title": "将被撤回的地图更新"}

                    patcher.setattr(settings, "amap_enabled", True)
                    patcher.setattr(settings, "amap_api_key", "synthetic-key")  # public-scan: synthetic-fixture
                    patcher.setattr(settings, "external_rate_limit_db", tmp_path / "limiter.sqlite")
                    patcher.setattr(maps, "complete_map_evidence", complete_map)
                    patcher.setattr(maps, "finalize_output", lambda raw, *args, **kwargs: (raw, []))
                    rejected = await client.post(f"/api/runs/{run_id}/map")
                else:
                    rejected = await client.patch(f"/api/runs/{run_id}/itinerary", json={"title": "将被撤回的更新"})
                assert rejected.status_code == 500, rejected.text
            assert (await client.get(f"/api/runs/{run_id}/itinerary")).json() == sample_itinerary
            assert service.get(run_id)["result"] == before
            assert itinerary_path.read_bytes() == old_itinerary_file
            assert messages_path.read_bytes() == old_messages_file
    finally:
        await app.state.run_manager.shutdown()

    restarted = create_app(trace_dir=trace_dir, run_service=service, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restarted), base_url="http://test") as client:
            assert (await client.get(f"/api/runs/{run_id}/itinerary")).json() == sample_itinerary
    finally:
        await restarted.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_public_hydration_is_user_scoped_and_steer_forwards_optional_args(tmp_path: Path):
    class _StaticIdentity:
        def authenticate(self, request):
            user = request.headers.get("authorization", "").removeprefix("Bearer ").strip() or "user-a"
            return Principal(user)

    class _RecordingService:
        def __init__(self, inner: RunService) -> None:
            self._inner = inner
            self.db = inner.db
            self.calls: list[dict] = []

        def create(self, query: str, **kwargs):
            self.calls.append({"query": query, **kwargs})
            return self._inner.create(
                query,
                session_id=kwargs.get("session_id"),
                user_id=kwargs.get("user_id", "local-user"),
                idempotency_key=kwargs.get("idempotency_key"),
                model_profile=kwargs.get("model_profile"),
                max_steps=kwargs.get("max_steps"),
            )

        def get(self, run_id: str, *, user_id: str | None = None):
            return self._inner.get(run_id, user_id=user_id)

        def request_cancel(self, run_id: str, *, user_id: str | None = None):
            return self._inner.request_cancel(run_id, user_id=user_id)

    base_service = RunService(RunDatabase(tmp_path / "pub.db"))
    rec_service = _RecordingService(base_service)
    app = create_app(
        trace_dir=tmp_path / "pub_runs",
        run_service=rec_service,
        auth_mode="public",
        identity_provider=_StaticIdentity(),
        memory_factory=lambda: None,
    )
    try:
        # Seed 3 runs for user-a and 1 run for user-b
        for i in range(3):
            base_service.create(f"杭州 {i}", session_id=f"sa-{i}", user_id="user-a")
        base_service.create("大理 1", session_id="sb-1", user_id="user-b")

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            b_runs = await client.get("/api/runs", headers={"Authorization": "Bearer user-b"})  # public-scan: synthetic-fixture
            assert b_runs.status_code == 200
            assert [r["query"] for r in b_runs.json()["runs"]] == ["大理 1"]
            assert "user-a" not in {r.user_id for r in app.state.run_manager.records.values()}

            # Steer forwards reply_to & skip_memory without failing when model_profile is None
            first = await client.post(
                "/api/runs",
                json={"query": "杭州 2天", "session_id": "s-steer", "skip_memory": True, "reply_to": {"summary": "西湖"}},
                headers={"Authorization": "Bearer user-a"},  # public-scan: synthetic-fixture
            )
            assert first.status_code == 202
            run_id = first.json()["run_id"]
            app.state.run_manager.records[run_id].model_profile = None
            steered = await client.post(
                f"/api/runs/{run_id}/steer",
                json={"query": "改去灵隐寺", "skip_memory": True, "reply_to": {"summary": "灵隐寺"}},
                headers={"Authorization": "Bearer user-a"},  # public-scan: synthetic-fixture
            )
            assert steered.status_code == 202, steered.text
            assert rec_service.calls[-1]["skip_memory"] is True
            assert rec_service.calls[-1]["reply_to"]["summary"] == "灵隐寺"
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_enrichment_trace_start_index_uses_projected_event_count(tmp_path: Path):
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    manager = app.state.run_manager
    trace = Trace(run_id="enrich-idx", trace_dir=str(manager.trace_dir))
    trace.event("run_start", query="杭州")
    # Unprojected internal events that _ProjectedEventReader skips
    for step in range(5):
        trace.event("llm_attempt", step=step, phase="request")
    trace.event("run_end", status="submitted")
    trace.close()

    record = RunRecord(
        run_id="enrich-idx",
        query="杭州",
        session_id="s-enrich",
        user_id="local-user",
        status="submitted",
        trace_path=trace.path,
    )
    manager.records[record.run_id] = record

    class _Reg:
        def get(self, name):
            return name == "data__diandian_ask"

    called = asyncio.Event()

    async def fake_bg(rec, *_args, **_kwargs):
        trace_obj = Trace(run_id=rec.run_id, trace_dir=str(manager.trace_dir))
        trace_obj.event("agent_progress", label="点点完成", mode="background_enrichment_done", status="success")
        trace_obj.close()
        called.set()

    with patch.object(manager, "_run_background_enrichment", side_effect=fake_bg):
        manager._start_background_enrichment(record, _Reg(), {"has_diandian": True})
        assert record.background_enrichment["trace_start_index"] == 2  # run_start + run_end only
        await called.wait()
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                sse = await client.get("/api/runs/enrich-idx/enrichment/events")
                assert sse.status_code == 200
                assert "点点完成" in sse.text
        finally:
            await manager.shutdown()


@pytest.mark.asyncio
async def test_parse_paste_body_limit_magic_bytes_and_text_cap(tmp_path: Path):
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # 1.8 MiB valid PNG -> ~2.4 MiB Base64 payload (>2 MiB old limit, <3 MiB new limit)
            png_payload = b"\x89PNG\r\n\x1a\n" + b"\x00" * (1_800_000)
            png_b64 = base64.b64encode(png_payload).decode("ascii")
            ok_img = await client.post(
                "/api/parse-paste",
                json={"mode": "booking_image", "image_data_url": f"data:image/png;base64,{png_b64}"},
            )
            assert ok_img.status_code == 200, ok_img.text
            assert ok_img.json()["ok"] is True

            # Spoofed HTML bytes with image/png mime -> 400 INVALID_IMAGE
            fake_b64 = base64.b64encode(b"<html>bad</html>").decode("ascii")
            bad_magic = await client.post(
                "/api/parse-paste",
                json={"mode": "booking_image", "image_data_url": f"data:image/png;base64,{fake_b64}"},
            )
            assert bad_magic.status_code == 400
            assert bad_magic.json()["error"]["code"] == "INVALID_IMAGE"

            # Overlong text -> 400 TEXT_TOO_LONG
            long_text = await client.post("/api/parse-paste", json={"text": "旅" * 20_001})
            assert long_text.status_code == 400
            assert long_text.json()["error"]["code"] == "TEXT_TOO_LONG"
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_maps_preserves_401_uses_shared_lock_and_standard_errors(tmp_path: Path, monkeypatch, sample_itinerary: dict):
    class _AuthRequiredProvider:
        async def authenticate(self, _request):
            return None

    service = RunService(RunDatabase(tmp_path / "pub_maps.db"))
    pub_app = create_app(
        trace_dir=tmp_path / "pub_maps_runs",
        run_service=service,
        auth_mode="public",
        identity_provider=_AuthRequiredProvider(),
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=pub_app), base_url="http://test") as client:
            unauth = await client.post("/api/runs/any-run/map")
            assert unauth.status_code == 401
            assert unauth.json()["error"]["code"] == "AUTH_REQUIRED"
    finally:
        await pub_app.state.run_manager.shutdown()

    monkeypatch.setattr(settings, "amap_api_key", "")
    app = create_app(trace_dir=tmp_path / "priv_runs", memory_factory=lambda: None)
    record = RunRecord("map-run", "杭州", "s-map", "local-user", status="submitted", itinerary=deepcopy(sample_itinerary))
    app.state.run_manager.records[record.run_id] = record
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            no_cfg = await client.get("/api/maps/preview?lng=120.15&lat=30.25")
            assert no_cfg.status_code == 503
            assert no_cfg.json()["error"]["code"] == "MAP_NOT_CONFIGURED"

            monkeypatch.setattr(settings, "amap_api_key", "test-key")  # public-scan: synthetic-fixture
            bad_view = await client.get("/api/maps/preview?lng=999&lat=30.25")
            assert bad_view.status_code == 400
            assert bad_view.json()["error"]["code"] == "INVALID_MAP_VIEW"

            lock = app.state.run_manager.research_locks.setdefault(record.run_id, asyncio.Lock())
            async with lock:
                busy = await client.post(f"/api/runs/{record.run_id}/map")
                assert busy.status_code == 409
                assert busy.json()["error"]["code"] == "MAP_REPAIR_RUNNING"
    finally:
        await app.state.run_manager.shutdown()


def test_projection_allowlists_stop_reason_and_next_step():
    projected = _project_event({
        "event": "run_end",
        "run_id": "r1",
        "status": "failed",
        "stop_reason": "schedule_conflict",
        "next_step": "请缩短景点停留时间 sk-secret123456",  # public-scan: synthetic-fixture
    })
    assert projected is not None
    assert projected["stop_reason"] == "schedule_conflict"
    assert projected["next_step"].startswith("请缩短景点停留时间")
    assert "sk-secret123456" not in projected["next_step"]


@pytest.mark.asyncio
async def test_spa_static_sets_no_cache_on_sw_and_index(tmp_path: Path, monkeypatch):
    dist = tmp_path / "dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)
    (dist / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    (dist / "sw.js").write_text("self.skipWaiting();", encoding="utf-8")
    (assets / "main.js").write_text("console.log(1);", encoding="utf-8")
    monkeypatch.setattr(web_app, "_WEB_DIST_DIR", dist)

    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            sw = await client.get("/sw.js")
            assert sw.status_code == 200
            assert sw.headers.get("cache-control") == "no-cache"

            idx = await client.get("/index.html")
            assert idx.status_code == 200
            assert idx.headers.get("cache-control") == "no-cache"

            fallback = await client.get("/trip/abc")
            assert fallback.status_code == 200
            assert fallback.headers.get("cache-control") == "no-cache"

            asset = await client.get("/assets/main.js")
            assert asset.status_code == 200
            assert asset.headers.get("cache-control") != "no-cache"
    finally:
        await app.state.run_manager.shutdown()


def test_media_ssrf_redirects_ports_and_bounded_ttl_cache(monkeypatch):
    web_media._DEST_CACHE.clear()

    # Reject non-standard ports, credentials, and private DNS resolutions
    with patch("agent.web.media._resolve_host", return_value=["93.184.216.34"]):
        with pytest.raises(ValueError):
            web_media._validate_media_url("https://sns-img.xhscdn.com:8443/a.jpg", allowed_hosts=("xhscdn.com",))
        with pytest.raises(ValueError):
            web_media._validate_media_url("https://user:pass@sns-img.xhscdn.com/a.jpg", allowed_hosts=("xhscdn.com",))  # public-scan: synthetic-fixture
    with patch("agent.web.media._resolve_host", return_value=["127.0.0.1"]), pytest.raises(ValueError):
        web_media._validate_media_url("https://sns-img.xhscdn.com/a.jpg", allowed_hosts=("xhscdn.com",))

    # Redirect handler rejects redirect to private IP or unapproved host
    handler = web_media._SafeRedirectHandler(("xhscdn.com",))
    req = web_media.URLRequest("https://sns-img.xhscdn.com/a.jpg")
    with patch("agent.web.media._resolve_host", return_value=["93.184.216.34"]), pytest.raises(ValueError):
        handler.redirect_request(req, BytesIO(), 302, "Found", {}, "https://evil.example/a.jpg")

    # TTL + byte-bounded destination cache
    monkeypatch.setattr(web_media, "_DEST_CACHE_MAX_BYTES", 10)
    monkeypatch.setattr(web_media, "_DEST_CACHE_TTL_S", 60.0)
    web_media._put_cached_destination_image("a", b"123456", "image/jpeg")
    web_media._put_cached_destination_image("b", b"abcdef", "image/jpeg")
    assert web_media._get_cached_destination_image("a") is None
    assert web_media._get_cached_destination_image("b") == (b"abcdef", "image/jpeg")


@pytest.mark.asyncio
async def test_destination_image_error_envelope_is_sanitized(tmp_path: Path, monkeypatch):
    def boom(_dest):
        raise ValueError("internal path C:/secret/key")

    monkeypatch.setattr("agent.web.app._fetch_destination_image", boom)
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/api/destination-image?destination=杭州")
            assert resp.status_code == 404
            body = resp.json()
            assert body["error"]["code"] == "DESTINATION_IMAGE_NOT_FOUND"
            assert "secret" not in resp.text
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_coalesced_weather_writes_all_request_ids_and_survives_first_disconnect(tmp_path: Path, sample_itinerary: dict):
    day = (datetime.now(UTC) + timedelta(hours=8, days=2)).date().isoformat()
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(start_date=day, end_date=day)
    raw["days"] = [{"date": day, "weather": None, "items": []}]
    raw["map_places"] = [{"id": "lake", "name": "西湖", "geo": {"lng": 120.15, "lat": 30.25}, "coordinate_system": "WGS84", "source": {"kind": "tool"}, "day_indexes": [0]}]

    class _WeatherReg:
        def __init__(self) -> None:
            self.calls = 0
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        def get(self, name):
            return name == "open_meteo__weather_forecast"

        async def execute(self, _name, _args, **_kwargs):
            self.calls += 1
            self.started.set()
            await self.release.wait()
            return json.dumps({
                "ok": True,
                "tool": "open_meteo__weather_forecast",
                "meta": {"fetched_at": datetime.now(UTC).isoformat()},
                "data": {"daily": {"time": [day], "weather_code": [0], "temperature_2m_min": [18], "temperature_2m_max": [26]}},
            })

    reg = _WeatherReg()
    app = create_app(trace_dir=tmp_path, registry_factory=lambda: reg, memory_factory=lambda: None)
    record = RunRecord(
        "w-coal",
        "杭州",
        "s-w",
        "local-user",
        status="submitted",
        itinerary=raw,
        itinerary_path=tmp_path / "w-coal.itinerary.json",
        messages_path=tmp_path / "w-coal.messages.json",
    )
    atomic_json(record.itinerary_path, raw)
    atomic_json(record.messages_path, [])
    app.state.run_manager.records[record.run_id] = record
    base = revision(raw)

    req1_disconnected = False

    async def recv1():
        return {"type": "http.disconnect"} if req1_disconnected else {"type": "http.request", "body": b""}

    async def recv2():
        return {"type": "http.request", "body": b""}

    req1 = Request({"type": "http", "method": "POST", "path": "/", "headers": [], "app": app}, recv1)
    req2 = Request({"type": "http", "method": "POST", "path": "/", "headers": [], "app": app}, recv2)

    from agent.web.research import query_weather

    body1 = {"action": "weather", "day_index": 0, "date": day, "place_id": "lake", "base_revision": base, "request_id": "a" * 32}
    body2 = {"action": "weather", "day_index": 0, "date": day, "place_id": "lake", "base_revision": base, "request_id": "b" * 32}
    try:
        t1 = asyncio.create_task(query_weather(app.state.run_manager, record, body1, request=req1))
        await reg.started.wait()
        t2 = asyncio.create_task(query_weather(app.state.run_manager, record, body2, request=req2))
        await asyncio.sleep(0)
        # First client disconnects, second stays connected -> lookup completes and writes BOTH request_ids
        req1_disconnected = True
        reg.release.set()
        r1, r2 = await asyncio.gather(t1, t2)
        assert r1.status_code == 200 and r2.status_code == 200
        assert reg.calls == 1
        assert (tmp_path / "revisions" / "w-coal" / ("a" * 32 + ".json")).is_file()
        assert (tmp_path / "revisions" / "w-coal" / ("b" * 32 + ".json")).is_file()

        # Replaying second request_id via HTTP is idempotent without re-querying
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            replay_resp = await client.post("/api/runs/w-coal/research", json=body2)
            assert replay_resp.status_code == 200
            assert reg.calls == 1
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_security_spoofed_headers_non_loopback_and_expensive_gets(monkeypatch):
    monkeypatch.setattr(settings, "api_allowed_hosts", "proxy.example.invalid")

    async def ok_endpoint(_request):
        return JSONResponse({"ok": True})

    app = Starlette(
        routes=[
            Route("/api/runs", ok_endpoint, methods=["POST"]),
            Route("/api/maps/preview", ok_endpoint, methods=["GET"]),
            Route("/api/capabilities", ok_endpoint, methods=["GET"]),
            Route("/api/runs/{run_id}/rednote-images/{image_index:int}", ok_endpoint, methods=["GET"]),
        ],
        middleware=[
            Middleware(APISecurityMiddleware, max_body_bytes=64, posts_per_minute=2, gets_per_minute=2),
        ],
    )

    # 1) Non-loopback client on configured proxy host cannot spoof X-Forwarded-Proto or rotate rate-limit headers
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("203.0.113.5", 4321)),
        base_url="http://proxy.example.invalid",
    ) as client:
        spoofed_proto = await client.post(
            "/api/runs",
            json={"a": 1},
            headers={"Origin": "https://proxy.example.invalid", "X-Forwarded-Proto": "https"},
        )
        assert spoofed_proto.status_code == 403
        assert spoofed_proto.json()["error"]["code"] == "ORIGIN_DENIED"

        for idx in range(2):
            ok = await client.post(
                "/api/runs",
                json={"a": idx},
                headers={
                    "X-Forwarded-For": f"10.0.0.{idx + 1}",
                    "X-Real-IP": f"10.0.1.{idx + 1}",
                    "X-Forwarded-User": f"fwd-{idx}",
                    "Authorization": f"Bearer fake-{idx}",  # public-scan: synthetic-fixture
                    "Cookie": f"journey_token=tok-{idx}",  # public-scan: synthetic-fixture
                },
            )
            assert ok.status_code == 200
        blocked = await client.post(
            "/api/runs",
            json={"a": 99},
            headers={
                "X-Forwarded-For": "10.0.0.99",
                "Authorization": "Bearer fake-99",  # public-scan: synthetic-fixture
            },
        )
        assert blocked.status_code == 429

    # 2) Loopback client on localhost (non-proxy) ignores X-Forwarded-Proto & forwarded rate-limit headers
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 4321)),
        base_url="http://localhost:8000",
    ) as client:
        local_proto = await client.post(
            "/api/runs",
            json={"a": 1},
            headers={"Origin": "https://localhost:8000", "X-Forwarded-Proto": "https"},
        )
        assert local_proto.status_code == 403
        assert local_proto.json()["error"]["code"] == "ORIGIN_DENIED"

    # 3) Trusted local proxy cannot be exhausted into 1024-bucket global 429 via Authorization/Cookie rotation
    proxy_app = Starlette(
        routes=[Route("/api/runs", ok_endpoint, methods=["POST"])],
        middleware=[Middleware(APISecurityMiddleware, max_body_bytes=64, posts_per_minute=2000)],
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=proxy_app, client=("127.0.0.1", 4321)),
        base_url="http://proxy.example.invalid",
    ) as attacker:
        for idx in range(1030):
            resp = await attacker.post(
                "/api/runs",
                json={"a": 1},
                headers={
                    "X-Forwarded-For": "198.51.100.77",
                    "Authorization": f"Bearer rot-{idx}",  # public-scan: synthetic-fixture
                    "Cookie": f"journey_token=rot-{idx}",  # public-scan: synthetic-fixture
                },
            )
            assert resp.status_code == 200
        other_user = await attacker.post(
            "/api/runs",
            json={"a": 1},
            headers={"X-Forwarded-For": "198.51.100.88"},
        )
        assert other_user.status_code == 200

    # 4) Expensive GET endpoints (/api/maps/preview, /api/capabilities, /api/runs/{id}/rednote-images/{idx})
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 4321)),
        base_url="http://proxy.example.invalid",
    ) as client:
        for idx, path in enumerate((
            "/api/maps/preview?lng=120.15&lat=30.25",
            "/api/capabilities",
            "/api/runs/run-1/rednote-images/0",
        )):
            ip_header = {"X-Forwarded-For": f"198.51.101.{idx + 10}"}
            assert (await client.get(path, headers=ip_header)).status_code == 200
            assert (await client.get(path, headers=ip_header)).status_code == 200
            limited = await client.get(path, headers=ip_header)
            assert limited.status_code == 429
            assert limited.headers["Retry-After"] == "60"

        rejected_ts = await client.get("/api/capabilities", headers={"Host": "workstation.ts.net"})
        assert rejected_ts.status_code == 400
        assert rejected_ts.json()["error"]["code"] == "HOST_DENIED"


@pytest.mark.asyncio
async def test_direct_tool_forwards_memory_instance(tmp_path: Path):
    seen_memory: list[object | None] = []
    sentinel_memory = object()

    async def fake_direct_tool(_intent, query, *, trace=None, memory=None, **_kwargs):
        seen_memory.append(memory)
        if trace is not None:
            trace.event("run_start", query=query)
            trace.event("run_end", status="finished")
        return {"status": "finished", "answer": "ok", "preserve_itinerary": True}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _NoopGateway()),
        memory_factory=lambda: sentinel_memory,
    )
    try:
        with patch("agent.runtime.direct_tool.run_direct_tool", side_effect=fake_direct_tool):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                r1 = await client.post("/api/runs", json={"query": "@点点 推荐美食", "session_id": "s-mem"})
                assert r1.status_code == 202
                rec1 = app.state.run_manager.get(r1.json()["run_id"])
                if rec1.task:
                    await rec1.task

                r2 = await client.post(
                    "/api/runs",
                    json={"query": "@点点 推荐美食", "session_id": "s-mem2", "skip_memory": True},
                )
                assert r2.status_code == 202
                rec2 = app.state.run_manager.get(r2.json()["run_id"])
                if rec2.task:
                    await rec2.task

        assert seen_memory == [sentinel_memory, None]
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_rednote_capability_probe_requires_cdp_or_local_runtime(tmp_path: Path, monkeypatch):
    from agent.web import capabilities

    async def fake_ollama(checked_at):
        return capabilities._module(
            "ollama", "Ollama 本地模型", configured=True, reachable=False,
            status="unavailable", reason="offline", checked_at=checked_at,
        )

    monkeypatch.setattr(capabilities, "_ollama_module", fake_ollama)
    monkeypatch.setattr(capabilities, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(capabilities.settings, "rednote_cdp_endpoint", "")
    monkeypatch.setattr(capabilities.settings, "mcp_config_path", str(Path(__file__).resolve().parents[2] / "config/mcp_servers.yaml"))
    monkeypatch.setattr(capabilities.shutil, "which", lambda cmd: f"/usr/bin/{cmd}")

    # Only npx on PATH, no CDP endpoint, no playwright, no artifacts/rednote-browser -> unavailable
    unconfigured = await capabilities.inspect_capabilities(registry_ready=False)
    rednote_unconf = next(m for m in unconfigured["modules"] if m["id"] == "rednote")
    assert rednote_unconf["configured"] is False
    assert rednote_unconf["status"] == "unavailable"
    assert "REDNOTE_CDP_ENDPOINT" in rednote_unconf["details"]["setup_hint"]

    # Setting REDNOTE_CDP_ENDPOINT marks it configured (unknown until started)
    monkeypatch.setattr(capabilities.settings, "rednote_cdp_endpoint", "http://127.0.0.1:9223")
    with_cdp = await capabilities.inspect_capabilities(registry_ready=False)
    rednote_cdp = next(m for m in with_cdp["modules"] if m["id"] == "rednote")
    assert rednote_cdp["configured"] is True
    assert rednote_cdp["status"] == "unknown"

    # Or local playwright / artifacts directory marks it configured
    monkeypatch.setattr(capabilities.settings, "rednote_cdp_endpoint", "")
    (tmp_path / "web" / "node_modules" / "playwright").mkdir(parents=True)
    with_pw = await capabilities.inspect_capabilities(registry_ready=False)
    rednote_pw = next(m for m in with_pw["modules"] if m["id"] == "rednote")
    assert rednote_pw["configured"] is True
    assert rednote_pw["status"] == "unknown"


@pytest.mark.asyncio
async def test_enrichment_stream_resets_cursor_when_last_event_id_exceeds_trace(tmp_path: Path):
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    manager = app.state.run_manager
    trace = Trace(run_id="enrich-stale-id", trace_dir=str(manager.trace_dir))
    trace.event("run_start", query="苏州")
    trace.event("run_end", status="submitted")
    trace.event("agent_progress", label="点点完成", mode="background_enrichment_done", status="success")
    trace.close()

    record = RunRecord(
        run_id="enrich-stale-id",
        query="苏州",
        session_id="s-stale",
        user_id="local-user",
        status="submitted",
        trace_path=trace.path,
        background_enrichment={"status": "done", "trace_start_index": 2},
    )
    manager.records[record.run_id] = record

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            sse = await client.get(
                "/api/runs/enrich-stale-id/enrichment/events",
                headers={"Last-Event-ID": "999"},
            )
            assert sse.status_code == 200
            assert "点点完成" in sse.text
            assert "background_enrichment_done" in sse.text
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_direct_single_run_routes_hydrate_from_disk_and_records_evict_safely(
    tmp_path: Path, sample_itinerary: dict, monkeypatch,
):
    from agent.web import runs as web_runs

    trace_dir = tmp_path / "runs"
    run_id = "hydrate-run-1"
    trace = Trace(run_id=run_id, trace_dir=str(trace_dir))
    trace.event("run_start", query="杭州一日游", session_id="sess-hydrate")
    trace.event("run_end", status="submitted")
    trace.close()
    itin = deepcopy(sample_itinerary)
    itin["days"] = [
        {
            "day": 1,
            "date": "2026-12-01",
            "title": "西湖一日",
            "items": [{"time": "09:00", "title": "西湖", "description": "散步", "tips": ""}],
        }
    ]
    atomic_json(trace_dir / f"{run_id}.itinerary.json", itin)
    atomic_json(trace_dir / f"{run_id}.messages.json", [{"role": "user", "content": "杭州一日游"}])

    # Fresh app process with empty in-memory records
    app = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for resp in (
                await client.get(f"/api/runs/{run_id}"),
                await client.get(f"/api/runs/{run_id}/itinerary"),
                await client.get(f"/api/runs/{run_id}/export/markdown"),
                await client.get(f"/api/runs/{run_id}/workspace"),
            ):
                assert resp.status_code == 200

        # Fresh app for direct PATCH
        app_patch = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_patch), base_url="http://test") as client:
                patched = await client.patch(f"/api/runs/{run_id}/itinerary", json={"title": "西湖慢游"})
                assert patched.status_code == 200
                assert patched.json()["custom_title"] == "西湖慢游"
        finally:
            await app_patch.state.run_manager.shutdown()

        # Fresh app for direct replan-from-now & undo
        app_replan = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_replan), base_url="http://test") as client:
                replanned = await client.post(
                    f"/api/runs/{run_id}/replan-from-now",
                    json={"day_index": 0, "current_time": "10:00", "skip_titles": [], "reason": "rain"},
                )
                assert replanned.status_code == 200

            app_undo = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
            try:
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app_undo), base_url="http://test") as client:
                    undone = await client.post(f"/api/runs/{run_id}/undo")
                    assert undone.status_code == 200
            finally:
                await app_undo.state.run_manager.shutdown()
        finally:
            await app_replan.state.run_manager.shutdown()
    finally:
        await app.state.run_manager.shutdown()

    # Eviction bounds records & locks while keeping active records, and corrupt restore preserves summary
    monkeypatch.setattr(web_runs, "MAX_IN_MEMORY_RECORDS", 2)
    mgr = app.state.run_manager
    mgr.records.clear()
    mgr.research_locks.clear()
    r_old = RunRecord("old-1", "q", "s", "local-user", status="finished", created_at="2026-01-01T00:00:00Z")
    r_active = RunRecord("act-1", "q", "s", "local-user", status="running", created_at="2026-01-02T00:00:00Z")
    r_new = RunRecord("new-1", "q", "s", "local-user", status="finished", created_at="2026-01-03T00:00:00Z")
    mgr._store_record(r_old)
    mgr._research_lock("old-1")
    mgr._store_record(r_active)
    mgr._store_record(r_new)
    assert "old-1" not in mgr.records
    assert "old-1" not in mgr.research_locks
    assert "act-1" in mgr.records and "new-1" in mgr.records

    bad_path = trace_dir / "corrupt-1.jsonl"
    bad_path.write_text("not-json\n", encoding="utf-8")
    summary_rec = RunRecord(
        "corrupt-1", "q", "s", "local-user", status="submitted", trace_path=bad_path, summary_only=True
    )
    mgr.records["corrupt-1"] = summary_rec
    with pytest.raises(web_runs.APIError) as exc_info:
        mgr.get("corrupt-1", user_id="local-user")
    assert exc_info.value.code == "RUN_NOT_FOUND"
    assert mgr.records.get("corrupt-1") is summary_rec


@pytest.mark.asyncio
async def test_capabilities_guide_search_and_run_deep_research_flag(tmp_path: Path, monkeypatch):
    from agent.web import capabilities as web_cap

    monkeypatch.setattr(web_cap.settings, "bocha_api_key", "bocha-secret-must-not-leak")
    monkeypatch.setattr(web_cap.settings, "tavily_api_key", "")
    monkeypatch.setattr(web_cap.settings, "guide_search_enabled", True)

    async def ollama_stub(checked_at):
        return web_cap._module(
            "ollama", "Ollama 本地模型", configured=True, reachable=False,
            status="unavailable", reason="未连接", checked_at=checked_at,
        )

    monkeypatch.setattr(web_cap, "_ollama_module", ollama_stub)
    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (_ for _ in ()).throw(AssertionError("lazy registry")),
        memory_factory=lambda: None,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        caps = await client.get("/api/capabilities")
        assert caps.status_code == 200
        assert "bocha-secret-must-not-leak" not in caps.text
        mods = caps.json()["modules"]
        assert mods[-1]["id"] == "registry"
        guide_mod = next(m for m in mods if m["id"] == "guide_search")
        assert guide_mod["status"] == "configured"
        assert guide_mod["details"]["backend"] == "bocha"

        created = await client.post("/api/runs", json={"query": "成都两日游", "deep_research": True})
        assert created.status_code == 202
        body = created.json()
        assert body["deep_research"] is True

        # FlyAI capability exposed cleanly without leaking key, and usage exposes external_quotas
        flyai_mod = next(m for m in mods if m["id"] == "flyai")
        assert "daily_limit" in flyai_mod["details"]
        usage = await client.get("/api/usage/summary")
        assert usage.status_code == 200
        quotas = usage.json().get("external_quotas", {})
        assert "flyai" in quotas and "tavily" in quotas
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_phase2_insights_and_booking_ics_routes(tmp_path: Path, sample_itinerary: dict):
    trace_dir = tmp_path / "runs"
    run_id = "phase2-insights-1"
    trace = Trace(run_id=run_id, trace_dir=str(trace_dir))
    trace.event("run_start", query="上海到北京国庆三日游", session_id="sess-p2")
    trace.event("run_end", status="submitted")
    trace.close()

    itin = deepcopy(sample_itinerary)
    itin["title"] = "北京国庆三日游"
    itin["destination"] = "北京"
    itin["request_summary"] = {"origin": "上海", "destination": "北京"}
    itin["transport"] = [
        {
            "mode": "高铁",
            "duration_min": 280,
            "fare_cny": 553,
            "summary": "G12 上海虹桥→北京南",
            "source": {"kind": "tool"},
        }
    ]
    itin["days"] = [
        {
            "day": 1,
            "date": "2026-10-02",
            "city": "北京",
            "title": "中轴线打卡",
            "items": [
                {"title": "故宫博物院", "kind": "attraction", "start": "09:00", "end": "12:00", "geo": {"lng": 116.397, "lat": 39.918}},
                {"title": "景山公园", "kind": "attraction", "start": "14:00", "end": "16:00", "geo": {"lng": 116.396, "lat": 39.924}},
            ],
        }
    ]
    atomic_json(trace_dir / f"{run_id}.itinerary.json", itin)
    atomic_json(trace_dir / f"{run_id}.messages.json", [{"role": "user", "content": "上海到北京国庆三日游"}])

    app = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            insights = await client.get(f"/api/runs/{run_id}/insights")
            assert insights.status_code == 200
            payload = insights.json()
            assert payload["date_insights"]["peak_level"] == "holiday"
            assert any(a["id"] == "gugong" for a in payload["booking_alerts"])
            assert payload["lodging_advice"]["sight_count"] == 2
            assert payload["transport_comparison"]["origin"] == "上海"

            booking_ics = await client.get(f"/api/runs/{run_id}/export/booking-ics")
            assert booking_ics.status_code == 200
            assert "BEGIN:VCALENDAR" in booking_ics.text
            assert "BEGIN:VALARM" in booking_ics.text

            merged_ics = await client.get(f"/api/runs/{run_id}/export/ics?include_booking=1")
            assert merged_ics.status_code == 200
            assert "抢票预约：" in merged_ics.text
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_api_allows_custom_local_loopback_frontend_ports_but_blocks_untrusted_origins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Explicit LOCAL_ORIGINS (5173/5174) are allowed on loopback; arbitrary ports and untrusted origins are rejected."""
    monkeypatch.setattr(settings, "api_allowed_hosts", "proxy.example.invalid")
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
            base_url="http://127.0.0.1:8020",
        ) as client:
            allowed = await client.post(
                "/api/runs",
                json={"query": "杭州两日游"},
                headers={"Origin": "http://127.0.0.1:5173"},
            )
            assert allowed.status_code == 202
            assert allowed.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"

            allowed_maps = await client.get(
                "/api/maps/config",
                headers={"Origin": "http://localhost:5174"},
            )
            assert allowed_maps.status_code == 200
            assert allowed_maps.headers.get("access-control-allow-origin") == "http://localhost:5174"

            arbitrary_port_run = await client.post(
                "/api/runs",
                json={"query": "杭州两日游"},
                headers={"Origin": "http://127.0.0.1:5190"},
            )
            assert arbitrary_port_run.status_code == 403
            assert arbitrary_port_run.json()["error"]["code"] == "ORIGIN_DENIED"
            assert "access-control-allow-origin" not in arbitrary_port_run.headers

            for method, path in (
                ("GET", "/api/settings"),
                ("PUT", "/api/settings"),
                ("POST", "/api/settings/test-llm"),
                ("GET", "/api/maps/config"),
            ):
                resp = await client.request(
                    method,
                    path,
                    json={} if method in {"PUT", "POST"} else None,
                    headers={"Origin": "http://127.0.0.1:5190"},
                )
                assert resp.status_code == 403
                assert resp.json()["error"]["code"] == "ORIGIN_DENIED"
                assert "access-control-allow-origin" not in resp.headers

            bad_sec_fetch = await client.get(
                "/api/settings",
                headers={"Sec-Fetch-Site": "same-site"},
            )
            assert bad_sec_fetch.status_code == 403
            assert bad_sec_fetch.json()["error"]["code"] == "ORIGIN_DENIED"

            bad_scheme = await client.post(
                "/api/runs",
                json={"query": "杭州两日游"},
                headers={"Origin": "https://127.0.0.1:5173"},
            )
            assert bad_scheme.status_code == 403
            assert bad_scheme.json()["error"]["code"] == "ORIGIN_DENIED"

            bad_host = await client.post(
                "/api/runs",
                json={"query": "杭州两日游"},
                headers={"Origin": "http://evil.example:5173"},
            )
            assert bad_host.status_code == 403
            assert bad_host.json()["error"]["code"] == "ORIGIN_DENIED"

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
            base_url="http://proxy.example.invalid",
        ) as proxy_client:
            rejected_on_proxy = await proxy_client.post(
                "/api/runs",
                json={"query": "杭州两日游"},
                headers={"Origin": "http://127.0.0.1:5190"},
            )
            assert rejected_on_proxy.status_code == 403
            assert rejected_on_proxy.json()["error"]["code"] == "ORIGIN_DENIED"

            for method, path in (
                ("GET", "/api/settings"),
                ("POST", "/api/settings/test-llm"),
                ("GET", "/api/maps/config"),
            ):
                rejected_sensitive = await proxy_client.request(
                    method,
                    path,
                    json={} if method == "POST" else None,
                    headers={"Origin": "http://localhost:5173"},
                )
                assert rejected_sensitive.status_code == 403
                assert rejected_sensitive.json()["error"]["code"] == "ORIGIN_DENIED"
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_trusted_header_provider_proxy_allowlist_and_invalid_user_id():
    from agent.web.auth import TrustedHeaderIdentityProvider

    provider = TrustedHeaderIdentityProvider("x-forwarded-user", trusted_proxies={"127.0.0.1"})

    def make_req(client_host: str, header_val: str) -> Request:
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/api/runs",
            "headers": [(b"x-forwarded-user", header_val.encode("utf-8"))],
            "client": (client_host, 54321),
        }
        return Request(scope)

    assert await provider.authenticate(make_req("203.0.113.10", "alice_1")) is None
    principal = await provider.authenticate(make_req("127.0.0.1", "alice_1"))
    assert principal == Principal("alice_1")
    assert await provider.authenticate(make_req("127.0.0.1", "bad!user@domain")) is None


@pytest.mark.asyncio
async def test_read_artifact_rejects_nested_subpaths_and_meta_json(tmp_path: Path):
    from agent.tools_local.planning import ArtifactArgumentError, read_artifact

    sub_dir = tmp_path / "rednote-browser"
    sub_dir.mkdir(parents=True)
    (sub_dir / "Cookies").write_text("secret", encoding="utf-8")
    (tmp_path / "note.meta.json").write_text('{"k":"v"}', encoding="utf-8")

    with pytest.raises(ArtifactArgumentError):
        await read_artifact("artifact://artifacts/rednote-browser/Cookies", artifacts=tmp_path)
    with pytest.raises(ArtifactArgumentError):
        await read_artifact("artifact://artifacts/note.meta.json", artifacts=tmp_path)


def test_public_value_and_tool_cards_strip_non_http_urls():
    from agent.runtime.tool_cards import _safe_http_url
    from agent.web.projection import _public_value

    sanitized = _public_value({"url": "javascript:alert(1)", "link": "https://example.com/a?x=1#frag"})
    assert sanitized["url"] is None
    assert sanitized["link"].startswith("https://example.com/a")

    assert _safe_http_url("javascript:alert(1)") == ""
    assert _safe_http_url("data:text/html,<script>1</script>") == ""
    assert _safe_http_url("https://www.xiaohongshu.com/explore/123") == "https://www.xiaohongshu.com/explore/123"


def test_finalization_stop_reason_and_run_end_fields_override(tmp_path: Path):
    from agent.runtime.finalization import _finish
    from agent.runtime.guard import RunGuard
    from agent.runtime.orchestrator import _run_end_fields

    guard = RunGuard()
    assert _run_end_fields("failed", 3, guard, repair_attempts=2)["repair_attempts"] == 2

    trace1 = Trace("run_stop_1", trace_dir=tmp_path)
    res1 = _finish(
        trace1,
        [{"role": "user", "content": "北京三日游"}],
        "不可解闭馆冲突",
        "failed",
        run_end_fields={"status": "failed", "stop_reason": "unsolvable_closure_conflict"},
        schedule_memory_write=False,
    )
    end1 = [json.loads(line) for line in Path(res1["trace_path"]).read_text(encoding="utf-8").splitlines()][-1]
    assert end1["stop_reason"] == "unsolvable_closure_conflict"

    trace2 = Trace("run_stop_2", trace_dir=tmp_path)
    res2 = _finish(
        trace2,
        [{"role": "user", "content": "北京三日游"}],
        "失败",
        "failed",
        run_end_fields={"status": "failed", "stop_reason": "done"},
        schedule_memory_write=False,
    )
    end2 = [json.loads(line) for line in Path(res2["trace_path"]).read_text(encoding="utf-8").splitlines()][-1]
    assert end2["stop_reason"] != "done"


@pytest.mark.asyncio
async def test_public_mode_hardening_and_local_origin_gate(tmp_path: Path, monkeypatch):
    from agent.web import capabilities as web_cap
    from agent.web.security import _is_allowed_local_origin

    assert _is_allowed_local_origin(
        "http://localhost:5173",
        request_host="proxy.example.invalid",
        scheme="http",
        auth_mode="public",
    ) is False

    monkeypatch.setattr(settings, "amap_js_security_code", "secret-js-sec-code")

    async def ollama_stub(checked_at):
        return web_cap._module(
            "ollama",
            "Ollama 本地模型",
            configured=True,
            reachable=True,
            status="ready",
            reason="C:\\internal\\path\\model",
            checked_at=checked_at,
            details={"host": "http://127.0.0.1:11434"},
        )

    monkeypatch.setattr(web_cap, "_ollama_module", ollama_stub)

    class _StaticIdentity:
        def authenticate(self, request):
            return Principal("public-user-1")

    service = RunService(RunDatabase(tmp_path / "pub_hardening.db"))
    pub_app = create_app(
        trace_dir=tmp_path / "pub_runs",
        memory_factory=lambda: None,
        run_service=service,
        auth_mode="public",
        identity_provider=_StaticIdentity(),
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=pub_app), base_url="http://127.0.0.1") as client:
            caps = await client.get("/api/capabilities")
            assert caps.status_code == 200
            for mod in caps.json()["modules"]:
                assert "details" not in mod and "reason" not in mod

            usage = await client.get("/api/usage/summary")
            assert usage.status_code == 200
            assert usage.json()["external_quotas"] == {}

            map_cfg = await client.get("/api/maps/config?destination=杭州")
            assert map_cfg.status_code == 200
            assert map_cfg.json()["js_security_code"] is None

            denied = await client.post(
                "/api/runs",
                json={"query": "杭州两日游"},
                headers={"Origin": "http://localhost:5173"},
            )
            assert denied.status_code == 403
            assert denied.json()["error"]["code"] == "ORIGIN_DENIED"
    finally:
        await pub_app.state.run_manager.shutdown()
