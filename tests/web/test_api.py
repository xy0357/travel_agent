"""Related domain regressions with shared imports and explicit fixtures."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError

from agent.config import PROJECT_ROOT, Settings
from agent.integrations.registry import build_test_registry
from agent.llm.base import LLMResponse
from agent.runtime.orchestrator import run_agent
from agent.runtime.service import RunService
from agent.runtime.trace import Trace
from agent.storage.db import RunDatabase
from agent.web import capabilities
from agent.web.app import RunManager, RunRecord, create_app
from agent.web.media import _commons_photo_candidates, _rednote_image_urls
from agent.web.projection import _project_event, _run_error_message, _short_text


def test_quality_axes_survive_public_projection_without_private_fields():
    event = _project_event({"event": "output_validated", "schema_ok": True, "evidence_status": "passed",
                            "experience_status": "needs_revision", "experience_issues": ["第2天没有游览"],
                            "raw_arguments": "private-candidate"})
    assert event["evidence_status"] == "passed" and event["experience_status"] == "needs_revision"
    assert event["experience_issues"] == ["第2天没有游览"]
    assert "raw_arguments" not in event


def test_failure_frames_record_only_project_location():
    from agent.itinerary.repairs import _hhmm
    from agent.web.runs import _failure_frames

    try:
        _hhmm("must-not-appear")
    except TypeError as error:
        frames = _failure_frames(error)
    assert len(frames) == 1
    assert frames[0]["file"] == "agent/itinerary/repairs.py"
    assert frames[0]["function"] == "_hhmm"
    assert frames[0]["line"] > 0
    assert "must-not-appear" not in json.dumps(frames)


def test_browser_projection_redacts_personal_data():
    contact = "test@example.com 13800138000"
    assert "test@example.com" not in _short_text(contact)
    assert "13800138000" not in _short_text(contact)
    projected = _project_event({"event": "run_start", "run_id": "safe", "query": contact})
    assert projected is not None
    assert "test@example.com" not in projected["query"]
    assert "13800138000" not in projected["query"]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 500, 503])
def test_model_error_hint_uses_status_without_upstream_secrets(status):
    response = httpx.Response(status, request=httpx.Request("POST", "https://private.example/v1"))
    error = APIStatusError("Bearer sensitive-credential", response=response, body={"token": "private-token"})  # public-scan: synthetic-fixture
    message = _run_error_message(error)
    assert f"HTTP {status}" in message
    assert "private" not in message
    assert "sensitive" not in message
    assert "Bearer" not in message
    if status == 503:
        assert "暂时不可用" in message and "重试" in message


def test_model_connection_and_timeout_hints_are_distinct():
    request = httpx.Request("POST", "https://private.example/v1")
    assert "请求超时" in _run_error_message(APITimeoutError(request=request))
    assert "无法连接" in _run_error_message(APIConnectionError(request=request))


def test_model_bad_request_surfaces_recognized_cause_without_raw_provider_body():
    response = httpx.Response(400, request=httpx.Request("POST", "https://private.example/v1"))
    error = APIStatusError("rejected", response=response, body={
        "error": {"message": "reasoning_content must be passed back; private-credential"},
    })
    message = _run_error_message(error)
    assert "推理历史字段" in message
    assert "private-credential" not in message


def test_projection_exposes_local_timeout_but_omits_other_attempt_details():
    event = {"event": "llm_attempt", "phase": "local_soft_timeout", "elapsed_ms": 240_000}
    assert _project_event(event)["elapsed_ms"] == 240_000
    assert _project_event({**event, "phase": "acting"}) is None


@pytest.mark.parametrize("code", ["MODEL_OUTPUT_LIMIT", "MODEL_STREAM_INCOMPLETE", "MODEL_OUTPUT_INVALID", "MODEL_CONTEXT_LIMIT"])
def test_local_output_errors_explain_recovery_without_exposing_response(code):
    from agent.llm.ollama import OllamaOutputError

    error = OllamaOutputError(code)
    assert _run_error_message(error) == error.public_message
    assert "本地模型" in _run_error_message(error)
    assert "TypeError" not in _run_error_message(error)


@pytest.mark.asyncio
async def test_local_output_failure_code_and_hint_survive_reload(tmp_path):
    from agent.llm.ollama import OllamaOutputError

    async def failed_run(query, *, trace, **_kwargs):
        trace.event("run_start", query=query)
        raise OllamaOutputError("MODEL_OUTPUT_LIMIT")

    app = create_app(trace_dir=tmp_path / "runs", registry_factory=lambda: (object(), _Gateway()), run_agent_fn=failed_run, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            created = (await client.post("/api/runs", json={"query": "张家界4天"})).json()
            for _ in range(50):
                current = (await client.get(f"/api/runs/{created['run_id']}")).json()
                if current["status"] == "failed":
                    break
                await asyncio.sleep(0.01)
            assert current["events"][-1]["error_code"] == "MODEL_OUTPUT_LIMIT"
            assert "输出达到长度上限" in current["error"]
    finally:
        await app.state.run_manager.shutdown()
    restored = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restored), base_url="http://test") as client:
            await client.get("/api/runs")
            saved = (await client.get(f"/api/runs/{created['run_id']}")).json()
            assert saved["error"] == current["error"]
            assert saved["events"][-1]["error_code"] == "MODEL_OUTPUT_LIMIT"
    finally:
        await restored.state.run_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("replan_limit", [0, 1])
async def test_repair_limit_delivers_answer_and_terminal_sse_without_refresh(tmp_path, sample_itinerary, fake_llm_factory, monkeypatch, replan_limit):
    from copy import deepcopy

    from agent.config import settings
    from tests.conftest import tool_call

    monkeypatch.setattr(settings, "ollama_repair_max_attempts", 2)
    monkeypatch.setattr(settings, "max_replans", replan_limit)

    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"][0]["duration_min"] = 721
    llm = fake_llm_factory([(tool_call(f"full-{index}", "local__submit_answer", draft), None)
                            for index in range(3 * (replan_limit + 1))])

    async def run(query, **kwargs):
        return await run_agent(query, **kwargs, llm=llm, enable_planning=False)

    app = create_app(trace_dir=tmp_path / "runs", registry_factory=_registry_factory(), run_agent_fn=run, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            created = (await client.post("/api/runs", json={"query": "杭州1天"})).json()
            for _ in range(50):
                current = (await client.get(f"/api/runs/{created['run_id']}")).json()
                if current["status"] not in {"queued", "running"}:
                    break
                await asyncio.sleep(0.01)
            assert current["status"] == "failed" and "尚未通过校验" in current["answer"]
            assert current.get("itinerary")
            assert current["itinerary"]["days"]  # Keep the rejected candidate available for review.
            assert sum(event.get("code") == "ITINERARY_REGENERATE" for event in current["events"]) == 0
            assert len(llm.calls) == 3  # First candidate plus two shared correction requests.
            stream = await client.get(f"/api/runs/{created['run_id']}/events")
            assert "尚未通过校验" in stream.text and "event: run_end" in stream.text and '"status":"failed"' in stream.text
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [
    {"session_id": ""}, {"sessionId": ""}, {"session_id": None},
    {"session_id": False}, {"session_id": 0}, {"session_id": "bad id"},
    {"session_id": "a" * 65}, {"session_id": "valid123", "sessionId": ""},
])
async def test_explicit_invalid_session_ids_are_rejected_without_creating_a_run(tmp_path, payload):
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/runs", json={"query": "杭州旅行", **payload})
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "BAD_SESSION_ID"
        assert not app.state.run_manager.records
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["session_id", "sessionId", None])
async def test_valid_or_omitted_session_id_preserves_create_semantics(tmp_path, field):
    async def run(query, **kwargs):
        return {"status": "submitted", "answer": "离线检查"}

    app = create_app(trace_dir=tmp_path / "runs", registry_factory=_registry_factory(), run_agent_fn=run, memory_factory=lambda: None)
    payload = {"query": "杭州旅行"}
    if field:
        payload[field] = "abc123def456"
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/runs", json=payload)
        assert response.status_code == 202
        session_id = response.json()["session_id"]
        assert session_id == "abc123def456" if field else len(session_id) == 12
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_saved_itinerary_exports_markdown_and_ics_without_rerunning(tmp_path, sample_itinerary):
    record = RunRecord(
        run_id="export-run",
        query="杭州两日游",
        session_id="export-session",
        user_id="local-user",
        status="finished",
        answer=sample_itinerary["answer"],
        itinerary=sample_itinerary,
    )
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    app.state.run_manager.records[record.run_id] = record
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            markdown = await client.get("/api/runs/export-run/export/markdown")
            calendar = await client.get("/api/runs/export-run/export/ics")
        assert markdown.status_code == 200
        assert "杭州" in markdown.text and "交通方案" in markdown.text
        assert "attachment;" in markdown.headers["content-disposition"]
        assert "filename*=UTF-8''itinerary-杭州.md" in unquote(markdown.headers["content-disposition"])
        assert calendar.status_code == 200
        assert "filename*=UTF-8''itinerary-杭州.ics" in unquote(calendar.headers["content-disposition"])
        assert "BEGIN:VCALENDAR" in calendar.text
        assert "DTSTART;TZID=Asia/Shanghai:20261001T093000" in calendar.text
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("destination,expected", [("西安", "西安"), ("", "trip"), ("上海\r\nX-Test:bad", "上海-X-Test-bad")])
async def test_export_filename_handles_legacy_or_unsafe_destination(tmp_path, sample_itinerary, destination, expected):
    from copy import deepcopy

    raw = deepcopy(sample_itinerary)
    raw["request_summary"]["destination"] = ""
    raw["destination"] = destination
    record = RunRecord(run_id="export-run", query="fixture", session_id="export-session", user_id="local-user", status="finished", itinerary=raw)
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    app.state.run_manager.records[record.run_id] = record
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/runs/export-run/export/ics")
        assert response.status_code == 200
        header = unquote(response.headers["content-disposition"])
        assert f"filename*=UTF-8''itinerary-{expected}.ics" in header
        assert "\r" not in header and "\n" not in header
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_failed_model_hint_persists_across_server_restart(tmp_path: Path):
    async def failed_run(query: str, *, trace, **_kwargs):
        trace.event("run_start", query=query)
        response = httpx.Response(503, request=httpx.Request("POST", "https://private.example/v1"))
        raise APIStatusError("Bearer sensitive-credential", response=response, body={"token": "private-token"})  # public-scan: synthetic-fixture

    app = create_app(trace_dir=tmp_path / "runs", registry_factory=lambda: (object(), _Gateway()), run_agent_fn=failed_run, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            created = (await client.post("/api/runs", json={"query": "离线故障测试"})).json()
            for _ in range(50):
                current = (await client.get(f"/api/runs/{created['run_id']}")).json()
                if current["status"] == "failed":
                    break
                await asyncio.sleep(0.01)
            assert current["status"] == "failed"
            assert "HTTP 503" in current["error"]
            assert "private" not in json.dumps(current)
            end = current["events"][-1]
            assert end["error_code"] == "APIStatusError"
            assert end["error_message"] == current["error"]
    finally:
        await app.state.run_manager.shutdown()

    restored = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restored), base_url="http://test") as client:
            history = await client.get("/api/runs")
            assert history.status_code == 200
            record = (await client.get(f"/api/runs/{created['run_id']}")).json()
            assert record["status"] == "failed"
            assert record["error"] == current["error"]
    finally:
        await restored.state.run_manager.shutdown()


def test_osm_attribution_is_projected_without_tool_payload():
    projected = _project_event({
        "event": "tool_result", "name": "osm__geocode", "ok": True,
        "osm_attribution": True, "raw_arguments": "private", "data": "private",
    })
    assert projected is not None
    assert projected["osm_attribution"] is True
    assert "raw_arguments" not in projected
    assert "data" not in projected


def test_rednote_cover_projection_requires_success_and_trusted_image_host(tmp_path: Path):
    path = tmp_path / "run.messages.json"
    messages = [
        {
            "role": "tool",
            "content": json.dumps({
                "ok": True,
                "tool": "rednote__search_notes",
                "data": {"notes": [{"cover": {"url": "https://sns-img-qc.xhscdn.com/cover.jpg"}}]},
            }),
        },
        {
            "role": "tool",
            "content": json.dumps({
                "ok": True,
                "tool": "rednote__search_notes",
                "data": {"image_url": "https://attacker.example/fake.jpg"},
            }),
        },
        {
            "role": "tool",
            "content": json.dumps({
                "ok": False,
                "tool": "rednote__search_notes",
                "data": {"image_url": "https://cdn.xiaohongshu.com/failure.jpg"},
            }),
        },
        {
            "role": "tool",
            "content": json.dumps({
                "ok": True,
                "tool": "osm__search_places",
                "data": {"image_url": "https://cdn.xhscdn.com/not-rednote.jpg"},
            }),
        },
    ]
    path.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")

    assert _rednote_image_urls(path) == ["https://sns-img-qc.xhscdn.com/cover.jpg"]
    record = RunRecord(
        run_id="run-1",
        query="杭州旅行",
        session_id="session-1",
        user_id="local-user",
        messages_path=path,
    )
    public = RunManager(trace_dir=tmp_path).public_record(record, include_history=True)
    assert public["destination_images"] == ["/api/runs/run-1/rednote-images/0"]
    assert "xhscdn.com" not in json.dumps(public)


def test_run_without_itinerary_still_exposes_destination_hint(tmp_path: Path):
    record = RunRecord(
        run_id="run-2",
        query="从南宁到昆明，然后去香格里拉三日游再返回南宁",
        session_id="session-2",
        user_id="local-user",
    )
    public = RunManager(trace_dir=tmp_path).public_record(record)
    assert public["destination_hint"] == "香格里拉"


def test_destination_photo_selection_skips_maps_and_non_photos():
    pages = {
        "1": {"title": "File:Location of Shangri-La.png", "imageinfo": [{"mime": "image/png", "thumburl": "https://upload.wikimedia.org/map.png"}]},
        "2": {"title": "File:View from Shangri-La.jpg", "imageinfo": [{"mime": "image/jpeg", "thumburl": "https://upload.wikimedia.org/view.jpg"}]},
    }
    assert _commons_photo_candidates(pages) == ["https://upload.wikimedia.org/view.jpg"]


@pytest.mark.asyncio
async def test_rednote_cover_is_served_through_local_image_proxy(tmp_path: Path, monkeypatch):
    messages_path = tmp_path / "run.messages.json"
    messages_path.write_text(json.dumps([{
        "role": "tool",
        "content": json.dumps({
            "ok": True,
            "tool": "rednote__search_notes",
            "data": {"cover_url": "https://cdn.xhscdn.com/cover.webp?xsec_token=private"},
        }),
    }]), encoding="utf-8")
    record = RunRecord(
        run_id="run-1",
        query="杭州西湖",
        session_id="session-1",
        user_id="local-user",
        messages_path=messages_path,
    )
    app = create_app(trace_dir=tmp_path / "runs")
    app.state.run_manager.records[record.run_id] = record
    monkeypatch.setattr(
        "agent.web.app._fetch_rednote_image",
        lambda _url: (b"image bytes", "image/webp"),
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/api/runs/run-1/rednote-images/0")
            assert response.status_code == 200
            assert response.content == b"image bytes"
            assert response.headers["content-type"] == "image/webp"
            missing = await client.get("/api/runs/run-1/rednote-images/2")
            assert missing.status_code == 404
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_destination_image_fallback_is_served_from_local_proxy(tmp_path: Path, monkeypatch):
    app = create_app(trace_dir=tmp_path / "runs")
    monkeypatch.setattr(
        "agent.web.app._fetch_destination_image",
        lambda _destination: (b"destination image", "image/jpeg"),
    )

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/api/destination-image?destination=香格里拉")
            assert response.status_code == 200
            assert response.content == b"destination image"
            assert response.headers["content-type"] == "image/jpeg"
            assert response.headers["x-image-source"] == "Wikimedia Commons"
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_durable_api_survives_restart_and_streams_worker_trace(tmp_path: Path, monkeypatch):
    from agent.llm import router as router_module
    from agent.runtime.service import RunService
    from agent.runtime.worker import Worker
    from agent.storage.db import RunDatabase

    class Router:
        default_profile = "offline"

        def __init__(self):
            self.profiles = {"offline": object()}

        def pick(self, *, profile_id):
            assert profile_id == "offline"
            return object(), "offline-model"

    monkeypatch.setattr(router_module, "get_router", lambda: Router())
    service = RunService(RunDatabase(tmp_path / "jobs.db"))
    trace_dir = tmp_path / "runs"
    app = create_app(trace_dir=trace_dir, run_service=service)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/runs", json={
            "query": "杭州", "session_id": "session-1", "user_id": "forged",
            "idempotency_key": "request-1",
        })
        assert response.status_code == 202
        run_id = response.json()["run_id"]
        assert service.get(run_id)["user_id"] == "local-user"
        again = await client.post("/api/runs", json={"query": "杭州", "idempotency_key": "request-1"})
        assert again.json()["run_id"] == run_id
        conflict = await client.post("/api/runs", json={"query": "北京", "idempotency_key": "request-1"})
        assert conflict.status_code == 409
        assert conflict.json()["error"]["code"] == "RUN_CONFLICT"

    restarted = create_app(trace_dir=trace_dir, run_service=RunService(RunDatabase(tmp_path / "jobs.db")))

    async def execute(job, _should_stop):
        trace = Trace(run_id=job["run_id"], trace_dir=str(trace_dir))
        trace.event("run_start", model="offline-model")
        trace.event("run_end", status="finished")
        trace.close()
        return {"status": "finished", "answer": "离线行程"}

    assert await Worker(service, executor=execute).run_once()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restarted), base_url="http://test") as client:
        current = (await client.get(f"/api/runs/{run_id}")).json()
        assert current["answer"] == "离线行程"
        assert current["status"] == "finished"
        assert current["trace_path"] == f"runs/{run_id}.jsonl"
        assert any(item["run_id"] == run_id for item in (await client.get("/api/runs")).json()["runs"])
        sessions = (await client.get("/api/sessions?user_id=forged")).json()["sessions"]
        assert sessions[0]["user_id"] == "local-user"
        stream = await client.get(f"/api/runs/{run_id}/events", headers={"Last-Event-ID": "1"})
        assert "event: run_end" in stream.text
        assert "id: 2" in stream.text

        queued = await client.post("/api/runs", json={"query": "cancel me"})
        queued_id = queued.json()["run_id"]
        cancelled = await client.post(f"/api/runs/{queued_id}/cancel")
        assert cancelled.json()["status"] == "cancelled"
        assert service.get(queued_id)["status"] == "cancelled"
        cancelled_stream = await client.get(f"/api/runs/{queued_id}/events")
        assert "event: run_end" in cancelled_stream.text
        assert '"status":"cancelled"' in cancelled_stream.text

        budget_job = await client.post("/api/runs", json={"query": "budget test"})
        budget_id = budget_job.json()["run_id"]

        async def budget_executor(_job, _should_stop):
            return {"status": "budget_exceeded", "answer": "预算已耗尽", "itinerary": None}

        assert await Worker(service, executor=budget_executor).run_once()
        budget = (await client.get(f"/api/runs/{budget_id}")).json()
        assert budget["status"] == "budget_exceeded"
        assert budget["itinerary"] is None
        budget_stream = await client.get(f"/api/runs/{budget_id}/events")
        assert '"status":"budget_exceeded"' in budget_stream.text


class _Gateway:
    async def __aexit__(self, *_args):
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
async def test_retry_recovers_failed_request_from_own_session(tmp_path, restart):
    captured = []
    original = "出发地：广东省 / 深圳市\n\n想去厦门玩3天，人数日期未定。"

    async def run(query, *, trace, **kwargs):
        captured.append(query)
        trace.event("run_start", query=query)
        trace.event("memory_loaded", session_id=kwargs["session_id"])
        trace.event("run_end", status="failed")
        return {"status": "failed", "answer": "合成失败"}

    def make_app():
        return create_app(trace_dir=tmp_path / "runs", registry_factory=lambda: (object(), _Gateway()), run_agent_fn=run, memory_factory=lambda: None)

    app = make_app()
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for query, session in [(original, "xiamen-session"), ("重庆三天", "other-session")]:
                created = (await client.post("/api/runs", json={"query": query, "session_id": session})).json()
                await app.state.run_manager.get(created["run_id"]).task
        if restart:
            await app.state.run_manager.shutdown()
            app = make_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            retried = await client.post("/api/runs", json={"query": "出发地：广东省 / 深圳市\n\n重试", "session_id": "xiamen-session"})
            assert retried.status_code == 202
            assert retried.json()["query"] == original
            await app.state.run_manager.get(retried.json()["run_id"]).task
            assert captured[-1] == original
            sessions = (await client.get("/api/sessions")).json()["sessions"]
            assert "厦门" in next(item["title"] for item in sessions if item["session_id"] == "xiamen-session")
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_retry_requires_source_in_current_session_and_respects_selected_run(tmp_path):
    async def run(query, *, trace, **kwargs):
        trace.event("run_start", query=query)
        trace.event("memory_loaded", session_id=kwargs["session_id"])
        trace.event("run_end", status="failed")
        return {"status": "failed"}

    app = create_app(trace_dir=tmp_path / "runs", registry_factory=lambda: (object(), _Gateway()), run_agent_fn=run, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            missing = await client.post("/api/runs", json={"query": "重试", "session_id": "empty-session"})
            assert missing.status_code == 409
            selected = (await client.post("/api/runs", json={"query": "厦门三天", "session_id": "my-session"})).json()
            await app.state.run_manager.get(selected["run_id"]).task
            newer = (await client.post("/api/runs", json={"query": "杭州两天", "session_id": "my-session"})).json()
            await app.state.run_manager.get(newer["run_id"]).task
            wrong_session = await client.post("/api/runs", json={"query": "重试", "session_id": "other-session", "retry_run_id": selected["run_id"]})
            assert wrong_session.status_code == 400
            retry = await client.post("/api/runs", json={"query": "重试", "session_id": "my-session", "retry_run_id": selected["run_id"]})
            assert retry.status_code == 202
            assert retry.json()["query"] == "厦门三天"
            await app.state.run_manager.get(retry.json()["run_id"]).task
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_legacy_retry_wrong_city_is_quarantined_without_rewriting_record(tmp_path):
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    manager = app.state.run_manager
    original = RunRecord("xiamen-old", "厦门三天", "my-session", "local-user", status="failed", created_at="2026-10-12T10:00:00Z")
    wrong = RunRecord("wrong-retry", "重试", "my-session", "local-user", status="submitted", created_at="2026-10-12T11:00:00Z", answer="重庆方案", itinerary={"request_summary": {"destination": "重庆市"}, "answer": "重庆方案"})
    manager.records.update({original.run_id: original, wrong.run_id: wrong})
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            record = (await client.get("/api/runs/wrong-retry")).json()
            assert record["query"] == "厦门三天"
            assert record["status"] == "failed" and record["itinerary"] is None
            assert record["destination_hint"] == "厦门"
            assert "本次需求是厦门" in record["answer"]
            assert (await client.get("/api/runs/wrong-retry/itinerary")).status_code == 409
            assert wrong.status == "submitted" and wrong.itinerary["request_summary"]["destination"] == "重庆市"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_model_list_and_run_profile_are_server_controlled(tmp_path: Path):
    captured = {}

    async def run(_query: str, *, trace, **kwargs):
        captured.update(kwargs)
        trace.event("run_start", model="deepseek-chat", model_profile=kwargs["model_profile"])
        trace.event("run_end", status="finished", steps=0)
        return {"status": "finished", "answer": "好的"}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=run,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            models = (await client.get("/api/models")).json()
            assert [item["id"] for item in models["models"]] == [
                "ollama-qwen3.5-4b",
                "openai-gpt", "deepseek-chat", "glm-4.7-flash",
            ]
            assert all("api_key" not in item and "base_url" not in item for item in models["models"])
            for bad in ({"model_profile": "https://bad.example"}, {"model": "deepseek-chat"}):
                response = await client.post("/api/runs", json={"query": "杭州", **bad})
                assert response.status_code == 400
            response = await client.post("/api/runs", json={"query": "杭州", "model_profile": "deepseek-chat"})
            assert response.status_code == 202
            record = response.json()
            assert record["model_profile"] == "deepseek-chat"
            await app.state.run_manager.records[record["run_id"]].task
            assert captured["model_profile"] == "deepseek-chat"
            persisted = (await client.get(f"/api/runs/{record['run_id']}")).json()
            assert persisted["model_profile"] == "deepseek-chat"
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_unauthenticated_client_cannot_choose_local_identity(tmp_path: Path):
    async def run(_query: str, *, trace, **_kwargs):
        trace.event("run_end", status="finished")
        return {"status": "finished", "answer": "ok"}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=run,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            created = await client.post("/api/runs", json={"query": "杭州", "user_id": "another-user"})
            assert created.status_code == 202
            record = app.state.run_manager.records[created.json()["run_id"]]
            assert record.user_id == "local-user"
            await record.task
            sessions = await client.get("/api/sessions?user_id=another-user")
            assert sessions.status_code == 200
            assert sessions.json()["sessions"][0]["user_id"] == "local-user"
    finally:
        await app.state.run_manager.shutdown()


def _tool_call(arguments: dict) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "submit-1",
                "type": "function",
                "function": {
                    "name": "local__submit_answer",
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        ],
    }


class _FakeLLM:
    """Small deterministic provider used instead of a live model/MCP server."""

    max_context_tokens = 128_000

    def __init__(self, itinerary: dict):
        self.itinerary = itinerary

    async def complete(self, messages, tools=None, *, model, temperature=0.0, **kwargs):
        return LLMResponse(
            message=_tool_call(self.itinerary),
            usage={"prompt_tokens": 10, "completion_tokens": 10, "cached_tokens": 0},
            latency_ms=1,
        )


def _registry_factory():
    async def build():
        return build_test_registry(), _Gateway()

    return build


@pytest.mark.asyncio
async def test_run_get_itinerary_and_sse_are_offline_and_redacted(
    tmp_path: Path, sample_itinerary: dict
):
    llm = _FakeLLM(sample_itinerary)

    async def run(query: str, **kwargs):
        kwargs.update(llm=llm, enable_planning=False)
        return await run_agent(query, **kwargs)

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=_registry_factory(),
        run_agent_fn=run,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/runs", json={"message": "杭州两天", "sessionId": "ui-session"}
            )
            assert response.status_code == 202
            created = response.json()
            run_id = created["run_id"]
            assert created["runId"] == run_id
            assert created["session_id"] == created["sessionId"] == "ui-session"
            assert created["status"] in {"queued", "running"}

            for _ in range(50):
                current = (await client.get(f"/api/runs/{run_id}")).json()
                if current["status"] not in {"queued", "running"}:
                    break
                await asyncio.sleep(0.01)
            assert current["status"] == "failed"
            assert current["itinerary"]["days"]
            assert current["trace_path"] == f"runs/{run_id}.jsonl"
            assert "\\" not in current["trace_path"]

            itinerary = await client.get(f"/api/runs/{run_id}/itinerary")
            assert itinerary.status_code == 200
            assert itinerary.json()["answer"] == current["answer"]
            assert itinerary.json()["answer"].startswith("行程草稿未通过核验：杭州")

            events = await client.get(f"/api/runs/{run_id}/events")
            assert events.status_code == 200
            assert "event: run_start" in events.text
            assert "event: tool_call" in events.text
            assert "event: run_end" in events.text
            assert '"schema_ok":' in events.text
            assert "raw_arguments" not in events.text
            assert "artifact://" not in events.text
            event_names = [
                line.removeprefix("event: ")
                for line in events.text.splitlines()
                if line.startswith("event: ")
            ]
            assert event_names.index("output_validated") < event_names.index("run_end")

            sessions = await client.get("/api/sessions")
            assert sessions.status_code == 200
            assert sessions.json()["sessions"][0]["session_id"] == current["session_id"]
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["submitted", "failed", "timeout"])
async def test_sse_synthesizes_end_for_local_run_without_marker(tmp_path: Path, status):
    async def run(query: str, *, trace, **_kwargs):
        trace.event("run_start", query=query)
        return {"status": status, "answer": "已保存的结果"}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=run,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            created = (await client.post("/api/runs", json={"query": "结束通知测试"})).json()
            run_id = created["run_id"]
            response = await client.get(f"/api/runs/{run_id}/events")
            assert response.text.count("event: run_end") == 1
            assert f'"status":"{status}"' in response.text
            current = (await client.get(f"/api/runs/{run_id}")).json()
            assert current["status"] == status
            assert current["answer"] == "已保存的结果"
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_sse_emits_heartbeat_while_run_is_waiting(tmp_path: Path, monkeypatch):
    async def slow_run(query: str, *, trace, **_kwargs):
        trace.event("run_start", query=query)
        await asyncio.sleep(0.04)
        trace.event("run_end", status="finished", steps=1)
        return {"status": "finished", "answer": "完成"}

    monkeypatch.setattr("agent.web.app.SSE_POLL_SECONDS", 0.005)
    monkeypatch.setattr("agent.web.app.SSE_HEARTBEAT_SECONDS", 0.01)
    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=slow_run,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            created = (await client.post("/api/runs", json={"query": "心跳测试"})).json()
            response = await client.get(f"/api/runs/{created['run_id']}/events")
            assert response.status_code == 200
            assert ": keep-alive" in response.text
            assert "event: run_end" in response.text
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_sse_emits_live_progress_with_elapsed_time(tmp_path: Path, monkeypatch):
    async def slow_run(query: str, *, trace, **_kwargs):
        trace.event("run_start", query=query)
        await asyncio.sleep(0.05)
        trace.event("run_end", status="finished", steps=1)
        return {"status": "finished", "answer": "完成"}

    monkeypatch.setattr("agent.web.app.SSE_POLL_SECONDS", 0.002)
    monkeypatch.setattr("agent.web.app.SSE_PROGRESS_SECONDS", 0.005)
    monkeypatch.setattr("agent.web.app.SSE_HEARTBEAT_SECONDS", 0.01)
    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=slow_run,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            created = (await client.post("/api/runs", json={"query": "实时进度"})).json()
            response = await client.get(f"/api/runs/{created['run_id']}/events")
            assert response.status_code == 200
            blocks = response.text.split("\n\n")
            progress = []
            heartbeat = []
            for block in blocks:
                data = next((line.removeprefix("data: ") for line in block.splitlines() if line.startswith("data: ")), None)
                if not data:
                    continue
                payload = json.loads(data)
                if payload.get("event") == "run_progress":
                    progress.append(payload)
                elif payload.get("event") == "run_heartbeat":
                    heartbeat.append(payload)
            assert len(progress) >= 2
            assert progress[-1]["elapsed_ms"] >= progress[0]["elapsed_ms"]
            assert progress[0]["phase"] in {"starting", "running"}
            assert heartbeat
            assert all("raw_arguments" not in item for item in progress + heartbeat)
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_replay_is_configuration_free_and_rejects_arbitrary_paths(tmp_path: Path):
    trace_dir = tmp_path / "runs"
    trace = Trace(run_id="replay-case", trace_dir=str(trace_dir))
    trace.event("run_start", query="杭州", model="gpt", raw_secret="do-not-send")  # public-scan: synthetic-fixture
    trace.event("run_end", status="finished", steps=1)
    trace.close()

    app = create_app(trace_dir=trace_dir, registry_factory=lambda: (_ for _ in ()).throw(AssertionError()))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/runs", json={"replay": "runs/replay-case.jsonl"}
            )
            assert response.status_code == 202
            payload = response.json()
            assert payload["replay"] is True
            assert payload["status"] == "finished"

            events = await client.get("/api/runs/replay-case/events")
            assert events.status_code == 200
            assert "do-not-send" not in events.text

            rejected = await client.post(
                "/api/runs", json={"replay": "../../outside.jsonl"}
            )
            assert rejected.status_code == 400
            assert rejected.json()["error"]["code"] == "BAD_TRACE_REF"
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_replay_restores_messages_answer_issues_and_projected_events(tmp_path: Path):
    trace_dir = tmp_path / "runs"
    trace = Trace(run_id="history-without-itinerary", trace_dir=str(trace_dir))
    trace.event("run_start", query="历史问题")
    trace.save_messages(
        [
            {"role": "user", "content": "历史问题"},
            {"role": "assistant", "content": "历史回答"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"function": {"arguments": "secret"}}],
            },
            {"role": "tool", "content": "不应发送到浏览器"},
        ]
    )
    trace.event("output_validated", issues=["需要复核"])
    trace.event("run_end", status="finished")
    trace.close()

    app = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            created = await client.post(
                "/api/runs", json={"replay": "runs/history-without-itinerary.jsonl"}
            )
            assert created.status_code == 202
            run_id = created.json()["run_id"]
            record = await client.get(f"/api/runs/{run_id}")
            assert record.status_code == 200
            body = record.json()
            assert body["answer"] == "历史回答"
            assert body["issues"] == ["需要复核"]
            assert body["messages"] == [
                {"role": "user", "content": "历史问题"},
                {"role": "assistant", "content": "历史回答"},
            ]
            assert [event["event"] for event in body["events"]] == [
                "run_start",
                "output_validated",
                "run_end",
            ]
            assert "tool_calls" not in json.dumps(body, ensure_ascii=False)
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_cancel_stops_a_running_task(tmp_path: Path):
    async def slow_run(query: str, *, trace, **_kwargs):
        trace.event("run_start", query=query)
        await asyncio.sleep(5)

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=slow_run,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            created = (await client.post("/api/runs", json={"query": "取消测试"})).json()
            run_id = created["run_id"]
            cancelled = await client.post(f"/api/runs/{run_id}/cancel")
            assert cancelled.status_code == 200
            assert cancelled.json()["status"] == "cancelled"
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_rest_results_are_masked_and_path_fields_are_not_exposed(tmp_path: Path):
    async def unsafe_run(query: str, *, trace, **_kwargs):
        trace.event("run_start", query=query)
        return {
            "status": "submitted",
            "answer": "内部 token sk-abcdef123456 不应出现在浏览器",
            "itinerary": {
                "answer": "内部 token sk-abcdef123456 不应出现在浏览器",
                "request_summary": {"destination": "杭州"},
                "source": {
                    "api_key": "sk-abcdef123456",  # public-scan: synthetic-fixture
                    "artifact_path": "C:/private/secret.json",
                },
            },
            "issues": ["C:/private/trace.json"],
        }

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=_registry_factory(),
        run_agent_fn=unsafe_run,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            created = (await client.post("/api/runs", json={"query": "脱敏测试"})).json()
            run_id = created["run_id"]
            for _ in range(50):
                current = (await client.get(f"/api/runs/{run_id}")).json()
                if current["status"] not in {"queued", "running"}:
                    break
                await asyncio.sleep(0.01)
            body = json.dumps(current, ensure_ascii=False)
            itinerary = await client.get(f"/api/runs/{run_id}/itinerary")
            assert "sk-abcdef123456" not in body
            assert "sk-***" in body
            assert "artifact_path" not in itinerary.text
            assert "C:/private/secret.json" not in itinerary.text
            assert "C:/private/trace.json" not in body
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_cancel_wins_when_runner_swallows_cancelled_error(tmp_path: Path):
    async def stubborn_run(query: str, **_kwargs):
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            return {"status": "submitted", "answer": "迟到的结果"}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=_registry_factory(),
        run_agent_fn=stubborn_run,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            created = (await client.post("/api/runs", json={"query": "取消竞态"})).json()
            run_id = created["run_id"]
            await asyncio.sleep(0.01)
            cancelled = await client.post(f"/api/runs/{run_id}/cancel")
            assert cancelled.status_code == 200
            assert cancelled.json()["status"] == "cancelled"
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_replay_rejects_empty_trace(tmp_path: Path):
    trace_dir = tmp_path / "runs"
    trace_dir.mkdir()
    (trace_dir / "empty.jsonl").write_text("", encoding="utf-8")
    app = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/runs", json={"replay": "runs/empty.jsonl"}
            )
            assert response.status_code == 422
            assert response.json()["error"]["code"] == "INVALID_TRACE"
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("end", "expected_error"),
    [
        ({"status": "submitted", "steps": 1}, None),
        (
            {"status": "failed", "error_code": "InternalServerError"},
            "模型服务端故障，请稍后重试或选择另一个已配置模型",
        ),
    ],
)
async def test_fresh_manager_indexes_server_owned_trace_sessions(
    tmp_path: Path, end: dict, expected_error: str | None
):
    trace_dir = tmp_path / "runs"
    trace = Trace(run_id="persisted-run", trace_dir=str(trace_dir))
    trace.event("run_start", query="已保存的杭州行程")
    trace.event("memory_persisted", session_id="persisted-session", messages_written=2)
    trace.event("run_end", **end)
    trace.close()

    app = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            sessions = await client.get("/api/sessions")
            assert sessions.status_code == 200
            assert sessions.json()["sessions"][0]["session_id"] == "persisted-session"
            runs = await client.get("/api/runs")
            assert runs.status_code == 200
            assert runs.json()["runs"][0]["run_id"] == "persisted-run"
            record = (await client.get("/api/runs/persisted-run")).json()
            assert record["status"] == end["status"]
            assert record["error"] == expected_error
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_capability_report_uses_discovered_tools_and_missing_dependencies(monkeypatch):
    async def unloaded(_):
        return {"id": "ollama", "details": {}}

    monkeypatch.setattr(capabilities, "_ollama_module", unloaded)
    report = await capabilities.inspect_capabilities(registry_ready=True, server_status=[
        {"alias": "rail", "status": "degraded", "selected": 0, "discovered": 0, "error_code": "DEPENDENCY_MISSING"},
        {"alias": "open_meteo", "status": "connected", "selected": 2, "discovered": 10},
    ])
    modules = {module["id"]: module for module in report["modules"]}
    assert modules["rail"]["status"] == "unavailable"
    assert "依赖缺失" in modules["rail"]["reason"]
    assert modules["open_meteo"]["details"]["registered"] == 2
    assert modules["registry"]["status"] == "degraded"


def test_project_relative_settings_paths_are_anchored_to_repo(monkeypatch):
    for name in ("MCP_CONFIG_PATH", "MEMORY_DB_PATH", "EXTERNAL_RATE_LIMIT_DB"):
        monkeypatch.delenv(name, raising=False)
    config = Settings(_env_file=None)
    assert config.mcp_config_path == str(PROJECT_ROOT / "config/mcp_servers.yaml")
    assert config.memory_db_path == str(PROJECT_ROOT / "data/memory.db")
    assert config.external_rate_limit_db == str(PROJECT_ROOT / "data/external_rate_limits.sqlite3")
    assert Settings(_env_file=None, OLLAMA_BASE_URL="http://ollama.example:11434").ollama_base_url == "http://ollama.example:11434"


def test_ollama_report_distinguishes_unloaded_and_missing_context(monkeypatch):
    monkeypatch.setattr(capabilities.settings, "ollama_context_tokens", 24_576)
    unloaded = capabilities._ollama_report({"models": []}, "2026-10-14T00:00:00+00:00")
    assert unloaded["status"] == "degraded"
    assert unloaded["details"]["requested_context_length"] == 24_576
    assert unloaded["details"]["context_length"] is None

    loaded = capabilities._ollama_report(
        {"models": [{"name": "local-model", "size": 100, "size_vram": 75}]},
        "2026-10-14T00:00:00+00:00",
    )
    assert loaded["details"]["context_length"] is None
    assert loaded["details"]["vram_residency_ratio"] == 0.75
    assert "实际上下文长度" in loaded["reason"]


@pytest.mark.parametrize(
    ("installed", "loaded", "expected"),
    [
        ({"models": []}, {"models": []}, "not_installed"),
        ({"models": [{"name": "qwen3.5:4b"}]}, {"models": []}, "installed_not_loaded"),
        ({"models": [{"name": "qwen3.5:4b"}]}, {"models": [{"name": "qwen3.5:4b"}]}, "loaded"),
    ],
)
def test_ollama_model_state_matches_exact_tag(installed, loaded, expected):
    assert capabilities._ollama_model_state("qwen3.5:4b", installed, loaded)["model_state"] == expected


def test_ollama_model_state_does_not_match_a_different_tag():
    state = capabilities._ollama_model_state(
        "qwen3.5:4b", {"models": [{"name": "qwen3.5:8b"}]}, {"models": []},
    )
    assert state["model_state"] == "not_installed"


@pytest.mark.parametrize(
    ("model_state", "contains"),
    [
        ("not_reachable", "ollama serve"),
        ("not_installed", "不会自动下载"),
        ("installed_not_loaded", "首次规划"),
        ("loaded", None),
        (None, None),
    ],
)
def test_ollama_recovery_hint_is_specific_and_never_starts_or_downloads(model_state, contains):
    hint = capabilities._ollama_recovery_hint(model_state)
    if contains is None:
        assert hint is None
    else:
        assert contains in hint


def test_remote_ollama_recovery_does_not_suggest_local_process_start():
    hint = capabilities._ollama_recovery_hint(
        "not_reachable", base_url="https://ollama.example.test",
    )
    assert "网络连通性" in hint
    assert "ollama serve" not in hint


@pytest.mark.asyncio
async def test_capabilities_endpoint_does_not_leak_keys_or_initialize_registry(monkeypatch, tmp_path):
    secret = "test-amap-secret-must-not-leak"
    monkeypatch.setattr(capabilities.settings, "amap_api_key", secret)

    async def ollama(checked_at):
        return capabilities._module(
            "ollama", "Ollama 本地模型", configured=True, reachable=False,
            status="unavailable", reason="无法连接本机 Ollama；请确认服务已启动。",
            checked_at=checked_at,
        )

    monkeypatch.setattr(capabilities, "_ollama_module", ollama)
    app = create_app(trace_dir=tmp_path / "runs", registry_factory=lambda: (_ for _ in ()).throw(AssertionError("registry must stay deferred")), memory_factory=lambda: None)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/capabilities")

    assert response.status_code == 200
    body = response.json()
    assert secret not in response.text
    assert all("api_key" not in module for module in body["modules"])
    assert body["modules"][-1]["id"] == "registry"
    assert body["modules"][-1]["status"] == "unknown"
    assert app.state.run_manager._registry is None


@pytest.mark.asyncio
async def test_ollama_probe_timeout_is_bounded_and_reported(monkeypatch):
    async def slow(_checked_at):
        await asyncio.sleep(1)

    monkeypatch.setattr(capabilities, "_ollama_module", slow)
    monkeypatch.setattr(capabilities, "OLLAMA_PROBE_TIMEOUT_S", 0.01)
    result = await capabilities.inspect_capabilities(registry_ready=False)
    ollama = result["modules"][0]
    assert ollama["status"] == "unavailable"
    assert "超时" in ollama["reason"]


@pytest.mark.asyncio
async def test_missing_amap_key_is_reported_by_name_without_attempting_provider(monkeypatch):
    monkeypatch.setattr(capabilities.settings, "amap_api_key", "")

    async def ollama(checked_at):
        return capabilities._module(
            "ollama", "Ollama 本地模型", configured=True, reachable=False,
            status="unavailable", reason="未连接。", checked_at=checked_at,
        )

    monkeypatch.setattr(capabilities, "_ollama_module", ollama)
    result = await capabilities.inspect_capabilities(registry_ready=False)
    amap = next(module for module in result["modules"] if module["id"] == "amap")
    assert amap["configured"] is False
    assert amap["status"] == "unavailable"
    assert "AMAP_API_KEY" in amap["reason"]
    assert "AMAP_API_KEY" in amap["details"]["setup_hint"]


def saved_trace(directory: Path, run_id: str, session_id: str) -> Path:
    trace = Trace(run_id=run_id, trace_dir=str(directory))
    trace.event("run_start", query="离线历史测试")
    trace.event("memory_persisted", session_id=session_id, messages_written=2)
    trace.event("run_end", status="submitted", steps=1)
    trace.close()
    return directory / f"{run_id}.jsonl"


@pytest.mark.asyncio
async def test_session_list_indexes_summaries_and_loads_details_on_demand(tmp_path, monkeypatch):
    trace_dir = tmp_path / "runs"
    paths = [saved_trace(trace_dir, f"saved-{i}", f"session-{i}") for i in range(60)]
    app = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
    manager = app.state.run_manager
    loaded = []
    original = manager._create_replay

    def track(reference, **kwargs):
        loaded.append(reference)
        return original(reference, **kwargs)

    monkeypatch.setattr(manager, "_create_replay", track)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            sessions = (await client.get("/api/sessions?limit=50")).json()["sessions"]
            assert len(sessions) == 50
            assert not loaded
            selected = sessions[0]
            detail = await client.get(f"/api/runs/{selected['latest_run_id']}")
            assert detail.status_code == 200
            assert detail.json()["session_id"] == selected["session_id"]
            assert detail.json()["events"][-1]["event"] == "run_end"
            assert len(loaded) == 1
            assert len((await client.get("/api/sessions?limit=50")).json()["sessions"]) == 50
            assert len(loaded) == 1
        assert all(path.exists() for path in paths)
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_session_summary_keeps_legacy_query_and_destination_mismatch(tmp_path, sample_itinerary):
    trace_dir = tmp_path / "runs"
    trace = Trace(run_id="legacy-run", trace_dir=str(trace_dir))
    trace.event("run_start")
    trace.event("memory_persisted", session_id="legacy-session", messages_written=1)
    trace.event("run_end", status="submitted")
    trace.save_messages([{"role": "user", "content": "苏州旅行"}])
    trace.save_itinerary(sample_itinerary)
    trace.close()
    app = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            sessions = (await client.get("/api/sessions")).json()["sessions"]
            assert sessions[0]["title"] == "苏州旅行"
            assert sessions[0]["latest_status"] == "failed"
            assert app.state.run_manager.records["legacy-run"].summary_only
            assert (await client.get("/api/runs/legacy-run/itinerary")).status_code == 409
            assert not app.state.run_manager.records["legacy-run"].summary_only
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_summary_with_legacy_run_id_stays_stable_when_details_are_loaded(tmp_path):
    trace_dir = tmp_path / "runs"
    trace_dir.mkdir()
    events = [
        {"event": "run_start", "run_id": "legacy-id", "session_id": "legacy-session", "query": "杭州"},
        {"event": "run_end", "run_id": "legacy-id", "status": "failed"},
    ]
    (trace_dir / "different-filename.jsonl").write_text(
        "\n".join(json.dumps(event, ensure_ascii=False) for event in events), encoding="utf-8"
    )
    app = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            sessions = (await client.get("/api/sessions")).json()["sessions"]
            assert sessions[0]["latest_run_id"] == "legacy-id"
            runs = (await client.get("/api/runs")).json()["runs"]
            assert [run["run_id"] for run in runs] == ["legacy-id"]
            assert (await client.get("/api/runs/legacy-id")).status_code == 200
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_clear_survives_restart_and_undo_preserves_artifacts(tmp_path: Path):
    trace_dir = tmp_path / "runs"
    paths = [saved_trace(trace_dir, f"saved-{i}", f"session-{i}") for i in range(205)]
    originals = {path: path.read_bytes() for path in paths}
    app = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
    restarted = None
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert len((await client.get("/api/sessions?limit=1")).json()["sessions"]) == 1
            response = await client.post("/api/sessions/clear", json={})
            assert response.status_code == 200
            result = response.json()
            assert result["cleared_count"] == 205
            assert result["protected_session_ids"] == []
            assert (await client.get("/api/sessions")).json()["sessions"] == []
            assert (await client.get("/api/runs")).json()["runs"] == []
            assert (await client.post("/api/sessions/clear", json={})).json()["cleared_count"] == 0

        restarted = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restarted), base_url="http://test") as client:
            assert (await client.get("/api/sessions")).json()["sessions"] == []
            assert (await client.get("/api/runs")).json()["runs"] == []
            assert (await client.get("/api/runs/saved-204")).status_code == 200
            response = await client.post("/api/sessions/restore", json={"undo_token": result["undo_token"]})
            assert response.json()["restored_count"] == 205
            assert len((await client.get("/api/sessions?limit=100")).json()["sessions"]) == 100
            assert (await client.post("/api/sessions/restore", json={"undo_token": result["undo_token"]})).json()["restored_count"] == 0
        assert all(path.read_bytes() == content for path, content in originals.items())
    finally:
        await app.state.run_manager.shutdown()
        if restarted is not None:
            await restarted.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_cleanup_preserves_active_sessions_and_is_scoped_to_local_user(tmp_path: Path):
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    manager = app.state.run_manager
    for run_id, session_id, user_id, status in [
        ("closed", "closed-session", "local-user", "submitted"),
        ("active", "active-session", "local-user", "running"),
        ("waiting", "waiting-session", "local-user", "waiting_approval"),
        ("other", "other-session", "another-user", "submitted"),
    ]:
        manager.records[run_id] = RunRecord(run_id, "离线测试", session_id, user_id, status=status)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            result = (await client.post("/api/sessions/clear", json={"user_id": "another-user"})).json()
            assert result["cleared_count"] == 1
            assert set(result["protected_session_ids"]) == {"active-session", "waiting-session"}
            assert {item["session_id"] for item in (await client.get("/api/sessions")).json()["sessions"]} == {"active-session", "waiting-session"}
            assert {item["run_id"] for item in (await client.get("/api/runs")).json()["runs"]} == {"active", "waiting"}
            assert manager.history.restore("another-user", result["undo_token"]) == 0
            assert [item["session_id"] for item in await manager.list_sessions(user_id="another-user")] == ["other-session"]
            assert (await client.post("/api/sessions/restore", json={"undo_token": result["undo_token"]})).json()["restored_count"] == 1
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_memory_only_sessions_are_cleared_and_undo_input_is_validated(tmp_path: Path):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE sessions(session_id TEXT, user_id TEXT, started_at TEXT, ended_at TEXT, turn_count INTEGER)")
    conn.execute("INSERT INTO sessions VALUES ('memory-only', 'local-user', '2026-10-10', NULL, 2)")
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: SimpleNamespace(conn=conn))
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.post("/api/sessions/clear", json=[])).status_code == 400
            result = (await client.post("/api/sessions/clear", json={})).json()
            assert result["cleared_count"] == 1
            assert (await client.get("/api/sessions")).json()["sessions"] == []
            for token in [None, "../private", {}, ""]:
                assert (await client.post("/api/sessions/restore", json={"undo_token": token})).status_code == 400
            assert (await client.post("/api/sessions/restore", json={"undo_token": result["undo_token"]})).json()["restored_count"] == 1
            assert (await client.get("/api/sessions")).json()["sessions"][0]["session_id"] == "memory-only"
    finally:
        await app.state.run_manager.shutdown()
        conn.close()


@pytest.mark.asyncio
async def test_queue_backed_cleanup_keeps_queued_run(tmp_path: Path):
    service = RunService(RunDatabase(tmp_path / "jobs.db"))
    queued = service.create("进行中的离线测试", session_id="queued-session")
    ended = service.create("完成的离线测试", session_id="ended-session")
    with service.db.transaction(write=True) as conn:
        conn.execute("UPDATE runs SET status='finished' WHERE run_id=?", (ended.run_id,))
    app = create_app(trace_dir=tmp_path / "runs", run_service=service, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            result = (await client.post("/api/sessions/clear", json={})).json()
            assert result["cleared_count"] == 1
            assert result["protected_session_ids"] == [queued.session_id]
            assert [item["run_id"] for item in (await client.get("/api/runs")).json()["runs"]] == [queued.run_id]
            assert service.get(ended.run_id)["status"] == "finished"
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_continuing_cleared_conversation_returns_it_to_recent_history(tmp_path: Path):
    async def offline_runner(query, **kwargs):
        return {"status": "submitted", "answer": "离线测试回答", "itinerary": None, "issues": []}

    manager = RunManager(trace_dir=tmp_path / "runs", memory_factory=lambda: None, registry_factory=lambda: object(), run_agent_fn=offline_runner)
    manager.records["old"] = RunRecord("old", "离线测试", "continued-session", "local-user", status="submitted")
    try:
        assert (await manager.clear_history(user_id="local-user"))["cleared_count"] == 1
        record = await manager.create({"query": "继续这次旅行", "session_id": "continued-session"})
        await record.task
        assert [item["session_id"] for item in await manager.list_sessions(user_id="local-user")] == ["continued-session"]
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_mid_run_steer_interrupts_active_run_and_preserves_reply_and_diff(tmp_path: Path, sample_itinerary):
    from copy import deepcopy

    turn1_ready = asyncio.Event()
    calls: list[tuple[str, str | None]] = []

    async def controllable_runner(query, *, trace, steer_check=None, **_kwargs):
        calls.append((query, None))
        trace.event("run_start", query=query)
        trace.event(
            "tool_call",
            call_id="research_111111111111",
            name="rail__get-tickets",
            target_persona="12306",
            call_summary="查 苏州→上海 车次、时刻与票价",
            raw_arguments={"fromStation": "苏州", "toStation": "上海"},
        )
        trace.event(
            "tool_result",
            call_id="research_111111111111",
            name="rail__get-tickets",
            ok=True,
            tool_card={
                "card_type": "rail",
                "persona": "12306",
                "headline": "G9504，苏州南 20:55 至 上海松江 21:10，二等座 ¥45/人",
                "total_count": 1,
                "replyable": True,
                "items": [{"id": "t1", "title": "G9504", "subtitle": "苏州南 20:55 至 上海松江 21:10", "price": "¥45/人"}],
            },
        )
        if "上海虹桥" not in query:
            turn1_ready.set()
            for _ in range(40):
                if steer_check and steer_check():
                    trace.event("run_end", status="cancelled", stop_reason="steered")
                    return {"status": "cancelled", "answer": "", "itinerary": None, "issues": []}
                await asyncio.sleep(0.02)
            first = deepcopy(sample_itinerary)
            first["budget_estimate"] = {"total_cny": 700}
            return {"status": "submitted", "answer": "初稿", "itinerary": first, "issues": []}
        updated = deepcopy(sample_itinerary)
        updated["budget_estimate"] = {"total_cny": 640 if "再便宜" in query else 680}
        trace.event(
            "output_validated",
            schema_ok=True,
            evidence_status="passed",
            experience_status="complete",
            adopted_call_ids=["research_111111111111"],
            validated_call_ids=["research_111111111111"],
        )
        trace.event("run_end", status="submitted", stop_reason="done")
        return {"status": "submitted", "answer": "已改到上海虹桥返程。", "itinerary": updated, "issues": []}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=controllable_runner,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            created = (await client.post("/api/runs", json={"query": "上海出发去苏州1天，预算800"})).json()
            await asyncio.wait_for(turn1_ready.wait(), timeout=2.0)

            steered = await client.post(
                f"/api/runs/{created['run_id']}/steer",
                json={
                    "query": "@本地模型 返程改到上海虹桥，预算还是 ¥800",
                    "reply_to": {
                        "call_id": "research_111111111111",
                        "tool": "rail__get-tickets",
                        "persona": "12306",
                        "card_type": "rail",
                        "summary": "12306 · G9504，苏州南 20:55 至 上海松江 21:10，二等座 ¥45/人",
                    },
                },
            )
            assert steered.status_code == 202
            body = steered.json()
            assert body["steered"] is True
            assert body["pending_sections"] == ["return_rail", "transfer", "budget"]
            next_id = body["run"]["run_id"]
            assert body["run"]["reply_to"]["persona"] == "12306"

            for _ in range(50):
                final_run = (await client.get(f"/api/runs/{next_id}")).json()
                if final_run["status"] == "submitted":
                    break
                await asyncio.sleep(0.02)

            assert final_run["status"] == "submitted"
            assert any(e["event"] == "steer_received" for e in final_run["events"])
            assert any(e["event"] == "tool_result" and e.get("tool_card", {}).get("persona") == "12306" for e in final_run["events"])
            assert any(e["event"] == "output_validated" and e.get("adopted_call_ids") == ["research_111111111111"] for e in final_run["events"])
            # Effective query must preserve the initial trip slots before Turn 1 saved memory.
            assert "苏州" in calls[-1][0] and "上海虹桥" in calls[-1][0]

            followup = await client.post(
                f"/api/runs/{next_id}/steer",
                json={"query": "@本地模型 预算再便宜一点，返程还是上海虹桥"},
            )
            assert followup.status_code == 202
            third_body = followup.json()
            assert third_body["steered"] is False
            third_id = third_body["run"]["run_id"]
            for _ in range(50):
                third_run = (await client.get(f"/api/runs/{third_id}")).json()
                if third_run["status"] == "submitted":
                    break
                await asyncio.sleep(0.02)

            assert third_run["status"] == "submitted"
            assert any(
                e["event"] == "itinerary_diff"
                and e.get("diff", {}).get("budget_before") == 680
                and e.get("diff", {}).get("budget_after") == 640
                for e in third_run["events"]
            )
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_list_sessions_preserves_initial_title_and_extracts_memory_summary(tmp_path: Path):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE sessions(session_id TEXT, user_id TEXT, started_at TEXT, ended_at TEXT, summary TEXT, turn_count INTEGER)"
    )
    conn.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?)",
        (
            "mem-with-summary",
            "local-user",
            "2026-10-10",
            "2026-10-10",
            json.dumps({"goal": "规划重庆至成都两日亲子游，含熊猫基地"}, ensure_ascii=False),
            1,
        ),
    )
    conn.execute(
        "INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?)",
        ("mem-zero-ghost", "local-user", "2026-10-11", None, None, 0),
    )

    async def fast_runner(query, *, trace, **kwargs):
        trace.event("run_start", query=query)
        trace.event("run_end", status="submitted")
        return {"status": "submitted", "answer": "ok"}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=_registry_factory(),
        run_agent_fn=fast_runner,
        memory_factory=lambda: SimpleNamespace(conn=conn),
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r1 = (await client.post("/api/runs", json={"query": "苏州1天游，预算800", "session_id": "multi-turn"})).json()
            await app.state.run_manager.get(r1["run_id"]).task
            r2 = (await client.post("/api/runs", json={"query": "@本地模型 返程改到上海站", "session_id": "multi-turn"})).json()
            await app.state.run_manager.get(r2["run_id"]).task

            sessions = (await client.get("/api/sessions")).json()["sessions"]
            by_id = {s["session_id"]: s for s in sessions}
            assert by_id["multi-turn"]["title"] == "苏州1天游，预算800"
            assert by_id["mem-with-summary"]["title"] == "规划重庆至成都两日亲子游，含熊猫基地"
            assert "mem-zero-ghost" not in by_id
    finally:
        await app.state.run_manager.shutdown()
        conn.close()


class _DirectToolFakeRegistry:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self._specs = {
            "rail__get-tickets": SimpleNamespace(timeout_s=10.0, kind="mcp"),
            "data__amap_geocode": SimpleNamespace(timeout_s=10.0, kind="mcp"),
            "data__amap_route": SimpleNamespace(timeout_s=10.0, kind="mcp"),
            "rednote__search_notes": SimpleNamespace(timeout_s=10.0, kind="mcp"),
            "open_meteo__weather_forecast": SimpleNamespace(timeout_s=10.0, kind="mcp"),
        }

    def get(self, name: str):
        spec = self._specs.get(name)
        return (spec, object()) if spec else None

    async def execute(
        self,
        name: str,
        arguments: dict,
        *,
        status_id: str | None = None,
        result_filter=None,
    ) -> str:
        self.calls.append((name, dict(arguments)))
        if name == "rail__get-tickets":
            env = {
                "ok": True,
                "tool": name,
                "data": [
                    {
                        "train_code": "G7291",
                        "from_station": "苏州",
                        "to_station": "上海虹桥",
                        "start_time": "19:10",
                        "arrive_time": "19:38",
                        "lishi": "00:28",
                        "prices": [{"seat_name": "二等座", "price": 39}],
                    },
                    {
                        "train_code": "G9504",
                        "from_station": "苏州",
                        "to_station": "上海虹桥",
                        "start_time": "20:55",
                        "arrive_time": "21:20",
                        "lishi": "00:25",
                        "prices": [{"seat_name": "二等座", "price": 45}],
                    },
                ],
                "meta": {"fetched_at": "2026-10-16T08:00:00Z"},
            }
            if callable(result_filter):
                env = result_filter(env)
            return json.dumps(env, ensure_ascii=False)
        if name == "data__amap_geocode":
            addr = arguments.get("address", "")
            loc = "120.631,31.318" if "平江路" in addr else "120.610,31.330"
            return json.dumps(
                {
                    "ok": True,
                    "tool": name,
                    "data": [{"name": addr or "苏州", "location": loc, "city": "苏州市"}],
                },
                ensure_ascii=False,
            )
        if name == "data__amap_route":
            return json.dumps(
                {
                    "ok": True,
                    "tool": name,
                    "data": {
                        "mode": arguments.get("mode", "driving"),
                        "routes": [{"duration_s": 720, "distance_m": 4200, "fare_cny": 18, "steps": []}],
                    },
                },
                ensure_ascii=False,
            )
        if name == "rednote__search_notes":
            env = {
                "ok": True,
                "tool": name,
                "data": {
                    "notes": [
                        {
                            "title": "平江路评弹茶馆精选",
                            "url": "https://www.xiaohongshu.com/explore/note_pj01?xsec_token=SECRET_REDNOTE",
                            "liked_count": 320,
                        }
                    ]
                },
            }
            if callable(result_filter):
                env = result_filter(env)
            return json.dumps(env, ensure_ascii=False)
        if name == "open_meteo__weather_forecast":
            return json.dumps(
                {
                    "ok": True,
                    "tool": name,
                    "data": {
                        "daily": {
                            "time": ["2026-10-17"],
                            "temperature_2m_max": [22.0],
                            "temperature_2m_min": [14.0],
                            "precipitation_sum": [3.5],
                        }
                    },
                },
                ensure_ascii=False,
            )
        return json.dumps({"ok": False, "error": {"code": "UNKNOWN", "message": "unknown"}})


@pytest.mark.asyncio
async def test_direct_tool_mention_queries_single_tool_without_mutating_itinerary(
    tmp_path: Path, sample_itinerary: dict
):
    from copy import deepcopy

    fake_registry = _DirectToolFakeRegistry()
    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (fake_registry, _Gateway()),
        memory_factory=lambda: None,
    )
    try:
        seed = RunRecord(
            run_id="seed_001",
            query="杭州1天游，预算800",
            session_id="chat-direct-1",
            user_id="local-user",
            status="submitted",
            created_at="2026-10-16T08:00:00Z",
            ended_at="2026-10-16T08:01:00Z",
            itinerary=deepcopy(sample_itinerary),
        )
        app.state.run_manager.records["seed_001"] = seed

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            rail_created = (
                await client.post(
                    "/api/runs",
                    json={"session_id": "chat-direct-1", "query": "@12306 查明晚 20:00 后苏州到上海虹桥的二等座"},
                )
            ).json()
            rail_task = app.state.run_manager.get(rail_created["run_id"]).task
            if rail_task:
                await rail_task
            rail_run = (await client.get(f"/api/runs/{rail_created['run_id']}")).json()
            assert rail_run["status"] == "finished"
            assert rail_run["itinerary"] is None
            rail_calls = [c for c in fake_registry.calls if c[0] == "rail__get-tickets"]
            assert rail_calls
            assert rail_calls[0][1]["fromStation"] == "苏州"
            assert rail_calls[0][1]["toStation"] == "上海虹桥"
            assert rail_calls[0][1]["earliestStartTime"] == 20
            rail_cards = [e["tool_card"] for e in rail_run["events"] if e.get("event") == "tool_result" and e.get("tool_card")]
            assert len(rail_cards) == 1
            assert rail_cards[0]["card_type"] == "rail"
            assert rail_cards[0]["items"][0]["train_code"] == "G9504"
            assert not any(e["event"] == "steer_received" for e in rail_run["events"])

            amap_created = (
                await client.post(
                    "/api/runs",
                    json={"session_id": "chat-direct-1", "query": "@高德 平江路打车到苏州站要多久"},
                )
            ).json()
            amap_task = app.state.run_manager.get(amap_created["run_id"]).task
            if amap_task:
                await amap_task
            amap_run = (await client.get(f"/api/runs/{amap_created['run_id']}")).json()
            assert amap_run["status"] == "finished"
            assert amap_run["itinerary"] is None
            route_cards = [
                e["tool_card"]
                for e in amap_run["events"]
                if e.get("event") == "tool_result" and (e.get("tool_card") or {}).get("card_type") == "route"
            ]
            assert len(route_cards) == 1
            assert "平江路 → 苏州站" in route_cards[0]["headline"]

            rn_created = (
                await client.post(
                    "/api/runs",
                    json={"session_id": "chat-direct-1", "query": "@小红书 平江路评弹茶馆"},
                )
            ).json()
            rn_task = app.state.run_manager.get(rn_created["run_id"]).task
            if rn_task:
                await rn_task
            rn_run = (await client.get(f"/api/runs/{rn_created['run_id']}")).json()
            assert rn_run["status"] == "finished"
            assert "SECRET_REDNOTE" not in json.dumps(rn_run, ensure_ascii=False)

            wx_created = (
                await client.post(
                    "/api/runs",
                    json={"session_id": "chat-direct-1", "query": "@气象 周六苏州下雨吗"},
                )
            ).json()
            wx_task = app.state.run_manager.get(wx_created["run_id"]).task
            if wx_task:
                await wx_task
            wx_run = (await client.get(f"/api/runs/{wx_created['run_id']}")).json()
            assert wx_run["status"] == "finished"
            assert any((e.get("tool_card") or {}).get("card_type") == "weather" for e in wx_run["events"])

            preserved = app.state.run_manager._latest_session_itinerary("chat-direct-1", "local-user")
            assert preserved == sample_itinerary
            timeline = (await client.get("/api/sessions/chat-direct-1/timeline")).json()
            assert timeline["latest_run_id"] == wx_created["run_id"]
            assert timeline["itinerary_run_id"] == seed.run_id
            assert timeline["itinerary"]["request_summary"]["destination"] == "杭州"
            itinerary_url = f"/api/runs/{timeline['itinerary_run_id']}"
            edited = await client.patch(f"{itinerary_url}/itinerary", json={"title": "西湖慢游"})
            assert edited.status_code == 200
            assert edited.json()["custom_title"] == "西湖慢游"
            export = await client.get(f"{itinerary_url}/export/markdown")
            assert export.status_code == 200
            sessions = (await client.get("/api/sessions")).json()["sessions"]
            assert {s["session_id"]: s["title"] for s in sessions}["chat-direct-1"] == "杭州1天游，预算800"
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "tool_name"),
    [
        ("@12306 查明晚 20:00 后苏州到上海虹桥的二等座", "rail__get-tickets"),
        ("@气象 明天苏州下雨吗", "open_meteo__weather_forecast"),
    ],
)
async def test_public_queue_worker_runs_direct_tools_without_a_model(
    tmp_path: Path, monkeypatch, query: str, tool_name: str,
):
    from agent.llm import router as router_module
    from agent.runtime.service import RunService
    from agent.runtime.worker import Worker, execute_agent
    from agent.storage.db import RunDatabase
    from agent.web.auth import Principal

    class Identity:
        def authenticate(self, _request):
            return Principal("fixture-owner")

    def missing_model(*_args, **_kwargs):
        raise AssertionError("direct tool runs must not build a model")

    fake_registry = _DirectToolFakeRegistry()

    async def build_registry():
        return fake_registry, _Gateway()

    monkeypatch.setenv("AGENT_AUTH_MODE", "public")
    monkeypatch.setenv("AGENT_RUN_DB_PATH", str(tmp_path / "jobs.sqlite3"))
    monkeypatch.setattr(router_module, "build_run_provider", missing_model)
    monkeypatch.setattr("agent.integrations.setup.build_registry", build_registry)
    trace_dir = tmp_path / "runs"
    app = create_app(trace_dir=trace_dir, identity_provider=Identity())

    async def execute(job, should_stop):
        return await execute_agent(job, should_stop, trace_dir=trace_dir)

    service = RunService(RunDatabase(tmp_path / "jobs.sqlite3"))
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            created = await client.post("/api/runs", json={"query": query, "skip_memory": True})
            assert created.status_code == 202
            ref = created.json()
            assert ref["status"] == "queued"
            assert await Worker(service, executor=execute).run_once()
            result = (await client.get(f"/api/runs/{ref['run_id']}")).json()
            assert result["status"] == "finished"
            assert result["itinerary"] is None
            assert result["answer"]
            assert any(name == tool_name for name, _ in fake_registry.calls)
            assert any(
                event.get("event") == "tool_result" and event.get("name") == tool_name and event.get("ok")
                for event in result["events"]
            )
            timeline = (await client.get(f"/api/sessions/{ref['session_id']}/timeline")).json()
            assert timeline["latest_run_id"] == ref["run_id"]
            assert timeline["itinerary_run_id"] is None
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_direct_guide_mentions_anchor_destination_and_strip_filler(tmp_path: Path):
    from agent.integrations.diandian import TOOL_NAME as DIANDIAN_TOOL
    from agent.runtime.direct_tool import run_direct_tool
    from agent.runtime.trace import Trace
    from agent.schemas import ToolSpec

    class _GuideFakeRegistry:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        def get(self, name: str):
            if name in {"rednote__search_notes", DIANDIAN_TOOL}:
                return (
                    ToolSpec(
                        external_name=name,
                        kind="native",
                        namespace="rednote" if name.startswith("rednote__") else "data",
                        real_name=name.split("__", 1)[1],
                        description="stub",
                        parameters={"type": "object", "properties": {}},
                    ),
                    None,
                )
            return None

        async def execute(self, name: str, arguments: dict, *, status_id: str = "", result_filter=None):
            self.calls.append((name, dict(arguments)))
            if name == "rednote__search_notes":
                env = {
                    "ok": True,
                    "tool": name,
                    "data": (
                        "标题: 澳门半岛2日CityWalk指南\n"
                        "作者: 行走君\n"
                        "内容: 大三巴→疯堂斜巷→官也街美食。\n"
                        "点赞: 88\n评论: 6\n"
                        "链接: https://www.xiaohongshu.com/explore/0123456789abcdef01234565"
                    ),
                }
                return json.dumps(result_filter(env) if callable(result_filter) else env, ensure_ascii=False)
            return json.dumps(
                {
                    "ok": True,
                    "tool": name,
                    "data": {
                        "answer": "1. 半岛人文漫步：大三巴与东望洋新街。\n2. 氹仔葡式美食：官也街猪扒包与龙环葡韵。",
                        "sources": [],
                    },
                },
                ensure_ascii=False,
            )

    fake_reg = _GuideFakeRegistry()
    # 1) Direct test via run_direct_tool when prior itinerary context exists.
    trace1 = Trace(trace_dir=str(tmp_path / "t1"))
    macau_itinerary = {"request_summary": {"origin": "深圳", "destination": "澳门", "days": 2}, "days": [{}, {}]}
    from agent.planning.direct_tool import detect_direct_tool_mention

    intent1 = detect_direct_tool_mention("出发地：广东省 / 深圳市\n\n@小红书 找一些资料")
    assert intent1 is not None
    out1 = await run_direct_tool(
        intent1,
        "出发地：广东省 / 深圳市\n\n@小红书 找一些资料",
        registry=fake_reg,
        trace=trace1,
        previous_itinerary=macau_itinerary,
        session_id="macau-s1",
    )
    assert out1["status"] == "finished"
    kw1 = fake_reg.calls[0][1]["keywords"]
    assert "澳门" in kw1 and "旅游攻略" in kw1 and "找一些资料" not in kw1
    events1 = [json.loads(line) for line in Path(out1["trace_path"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    rn_card = next(e["tool_card"] for e in events1 if e.get("event") == "tool_result" and e.get("tool_card"))
    assert "大三巴→疯堂斜巷" in rn_card["items"][0]["subtitle"]
    assert rn_card["items"][0]["subtitle"] != "小红书笔记标题"

    # 2) Specific topic with filler strips filler cleanly while preserving topic & destination.
    intent2 = detect_direct_tool_mention("@小红书 帮忙找点大三巴附近葡挞")
    assert intent2 is not None
    trace2 = Trace(trace_dir=str(tmp_path / "t2"))
    await run_direct_tool(
        intent2,
        "@小红书 帮忙找点大三巴附近葡挞",
        registry=fake_reg,
        trace=trace2,
        previous_itinerary=macau_itinerary,
        session_id="macau-s1",
    )
    kw2 = fake_reg.calls[1][1]["keywords"]
    assert "澳门" in kw2 and "大三巴附近葡挞" in kw2 and "帮忙" not in kw2

    # 3) Diandian vague query anchors destination and duration.
    intent3 = detect_direct_tool_mention("@点点 找一些资料")
    assert intent3 is not None
    trace3 = Trace(trace_dir=str(tmp_path / "t3"))
    await run_direct_tool(
        intent3,
        "@点点 找一些资料",
        registry=fake_reg,
        trace=trace3,
        previous_itinerary=macau_itinerary,
        session_id="macau-s1",
    )
    dd_question = fake_reg.calls[2][1]["question"]
    assert "澳门" in dd_question and "2日游" in dd_question and dd_question.strip() != "找一些资料"

    # 4) Web RunManager falls back to prior session run query even when previous_itinerary is None.
    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (fake_reg, _Gateway()),
        memory_factory=lambda: None,
    )
    try:
        app.state.run_manager.records["failed_seed"] = RunRecord(
            run_id="failed_seed",
            query="我想这周末去澳门玩两天，1个人",
            session_id="macau-pending",
            user_id="local-user",
            status="running",
            created_at="2026-11-22T10:00:00Z",
            itinerary=None,
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            created = (
                await client.post(
                    "/api/runs",
                    json={"session_id": "macau-pending", "query": "出发地：广东省 / 深圳市\n\n@小红书 找一些资料"},
                )
            ).json()
            task = app.state.run_manager.get(created["run_id"]).task
            if task:
                await task
        kw4 = fake_reg.calls[-1][1]["keywords"]
        assert "澳门" in kw4 and "旅游攻略" in kw4 and "找一些资料" not in kw4
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_session_timeline_aggregates_all_turns_and_hydrates_after_restart(
    tmp_path: Path, sample_itinerary: dict
):
    from copy import deepcopy

    async def multi_runner(query: str, *, trace: Trace, **kwargs):
        trace.event("run_start", query=query, session_id=kwargs.get("session_id"), **({"reply_to": {"call_id": "c_turn1", "persona": "12306"}} if "c_turn1" in query or "20:00" in query or "G9504" in query else {}))
        if "@12306" in query:
            trace.event("tool_result", name="rail__get-tickets", call_id="c_turn2", ok=True, tool_card={"card_type": "rail", "persona": "12306", "headline": "12306 直连查询 sk-leak-secret", "items": []})  # public-scan: synthetic-fixture
            trace.save_messages([{"role": "user", "content": query}, {"role": "assistant", "content": "12306 已单独回复，右侧行程未改动。"}])
            trace.event("run_end", status="submitted")
            return {"status": "submitted", "answer": "12306 已单独回复。", "itinerary": None, "preserve_itinerary": True, "issues": []}
        if "改到上海虹桥" in query:
            updated = deepcopy(sample_itinerary)
            updated["budget_estimate"] = {"total_cny": 680}
            trace.event("tool_result", name="rail__get-tickets", call_id="c_turn3", ok=True, tool_card={"card_type": "rail", "persona": "12306", "headline": "12306 返程改签", "items": []})
            trace.save_messages([{"role": "user", "content": f"历史要求：...\n本次补充：{query}"}, {"role": "assistant", "content": "已切换到上海虹桥返程。"}])
            trace.event("run_end", status="submitted")
            return {"status": "submitted", "answer": "已切换到上海虹桥返程。", "itinerary": updated, "issues": []}
        first = deepcopy(sample_itinerary)
        first["budget_estimate"] = {"total_cny": 700}
        trace.event("tool_result", name="rail__get-tickets", call_id="c_turn1", ok=True, tool_card={"card_type": "rail", "persona": "12306", "headline": "12306 初查班次", "items": []})
        trace.save_messages([{"role": "user", "content": query}, {"role": "assistant", "content": "初稿已生成。"}])
        trace.event("run_end", status="submitted")
        return {"status": "submitted", "answer": "初稿已生成。", "itinerary": first, "issues": []}

    trace_dir = tmp_path / "runs"
    app = create_app(
        trace_dir=trace_dir,
        registry_factory=_registry_factory(),
        run_agent_fn=multi_runner,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r1 = (await client.post("/api/runs", json={"query": "上海出发去苏州1天，预算800", "session_id": "timeline-s1"})).json()
            await app.state.run_manager.get(r1["run_id"]).task
            r2 = (
                await client.post(
                    "/api/runs",
                    json={
                        "query": "@12306 只看 20:00 后的车次",
                        "session_id": "timeline-s1",
                        "reply_to": {"call_id": "c_turn1", "persona": "12306", "card_type": "rail", "summary": "12306 初查班次"},
                    },
                )
            ).json()
            await app.state.run_manager.get(r2["run_id"]).task
            r3 = (
                await client.post(
                    "/api/runs",
                    json={
                        "query": "@本地模型 按 G9504 返程改到上海虹桥",
                        "session_id": "timeline-s1",
                        "reply_to": {"call_id": "c_turn1", "persona": "12306", "card_type": "rail", "summary": "12306 初查班次"},
                    },
                )
            ).json()
            await app.state.run_manager.get(r3["run_id"]).task

            timeline = (await client.get("/api/sessions/timeline-s1/timeline")).json()
            assert timeline["run_count"] == 3
            assert timeline["title"] == "上海出发去苏州1天，预算800"
            assert timeline["itinerary"]["budget_estimate"]["total_cny"] == 680
            user_msgs = [m for m in timeline["messages"] if m["role"] == "user"]
            assert [m["content"] for m in user_msgs] == [
                "上海出发去苏州1天，预算800",
                "@12306 只看 20:00 后的车次",
                "@本地模型 按 G9504 返程改到上海虹桥",
            ]
            assert "历史要求" not in json.dumps(timeline["messages"], ensure_ascii=False)
            assert user_msgs[1]["reply_to"]["call_id"] == "c_turn1"
            assert user_msgs[2]["reply_to"]["call_id"] == "c_turn1"
            assert any(e["event"] == "itinerary_diff" and e.get("diff", {}).get("budget_after") == 680 for e in timeline["events"])
            assert "sk-leak-secret" not in json.dumps(timeline, ensure_ascii=False)  # public-scan: synthetic-fixture
            assert len({e["run_id"] for e in timeline["events"]}) == 3
    finally:
        await app.state.run_manager.shutdown()

    restarted = create_app(
        trace_dir=trace_dir,
        registry_factory=_registry_factory(),
        run_agent_fn=multi_runner,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restarted), base_url="http://test") as client:
            restored = (await client.get("/api/sessions/timeline-s1/timeline")).json()
            assert restored["run_count"] == 3
            assert restored["title"] == "上海出发去苏州1天，预算800"
            assert len(restored["messages"]) == 6
            assert restored["itinerary"]["budget_estimate"]["total_cny"] == 680
            assert any(e["event"] == "itinerary_diff" for e in restored["events"])
    finally:
        await restarted.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_background_enrichment_streams_sanitized_cards_and_persists_in_timeline(
    tmp_path: Path, sample_itinerary: dict
):
    from copy import deepcopy

    from agent.runtime.finalization import active_deferred_discovery

    class _BgRegistry:
        def __init__(self) -> None:
            self._specs = {
                "data__diandian_ask": SimpleNamespace(timeout_s=90.0, parameters={}),
                "rednote__search_notes": SimpleNamespace(
                    timeout_s=60.0,
                    parameters={"properties": {"keywords": {"type": "string"}, "limit": {"type": "integer", "maximum": 6}}},
                ),
            }

        def get(self, name: str):
            spec = self._specs.get(name)
            return (spec, object()) if spec else None

        async def execute(self, name: str, arguments: dict, *, status_id=None, result_filter=None) -> str:
            await asyncio.sleep(0.04)
            if name == "data__diandian_ask":
                return json.dumps(
                    {
                        "ok": True,
                        "tool": name,
                        "data": {
                            "answer": "拙政园建议 7:30 错峰入园，平江路可顺路吃蟹粉小笼。",
                            "sources": [],
                            "source_count": 0,
                        },
                    },
                    ensure_ascii=False,
                )
            env = {
                "ok": True,
                "tool": name,
                "data": {
                    "notes": [
                        {
                            "title": "苏州平江路避坑与茶馆推荐",
                            "url": "https://www.xiaohongshu.com/explore/65a1b2c3d4e5f60708091011?xsec_token=SECRET_BG_TOKEN",
                            "liked_count": 512,
                        }
                    ]
                },
            }
            if callable(result_filter):
                env = result_filter(env)
            return json.dumps(env, ensure_ascii=False)

    async def fast_deferred_runner(query: str, *, trace: Trace, **kwargs):
        deferred = active_deferred_discovery.get()
        assert isinstance(deferred, dict)
        deferred["spec"] = {
            "query": query,
            "destination": "苏州",
            "days": 1,
            "preferences": [],
            "city_segments": [],
            "route_stops": [],
            "stay_cities": ["苏州"],
            "multi_city": False,
            "guide_queries": ["苏州 拙政园 攻略"],
            "has_diandian": True,
            "has_rednote": True,
        }
        it = deepcopy(sample_itinerary)
        it["destination"] = "苏州"
        it["request_summary"] = {"origin": "上海", "destination": "苏州"}
        trace.event("run_start", query=query, session_id=kwargs.get("session_id"))
        trace.event("agent_progress", label="点点与小红书正在后台补充攻略", detail="主行程已优先生成", status="running", mode="background_enrichment")
        trace.save_messages([{"role": "user", "content": query}, {"role": "assistant", "content": "苏州 1 日主行程已提交。"}])
        trace.event("run_end", status="submitted")
        return {"status": "submitted", "answer": "苏州 1 日主行程已提交。", "itinerary": it, "issues": []}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (_BgRegistry(), _Gateway()),
        run_agent_fn=fast_deferred_runner,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            created = (await client.post("/api/runs", json={"query": "上海出发去苏州玩1天，预算800", "session_id": "bg-s1"})).json()
            run_id = created["run_id"]
            record = app.state.run_manager.get(run_id)
            if record.task:
                await record.task

            run_snap = (await client.get(f"/api/runs/{run_id}")).json()
            assert run_snap["status"] == "submitted"
            bg = run_snap["background_enrichment"]
            assert bg["status"] == "running"
            assert "started_monotonic" not in json.dumps(bg)

            stream_res = await client.get(f"/api/runs/{run_id}/enrichment/events")
            assert stream_res.status_code == 200
            stream_text = stream_res.text
            assert "data__diandian_ask" in stream_text
            assert "rednote__search_notes" in stream_text
            assert "background_enrichment_done" in stream_text
            assert "SECRET_BG_TOKEN" not in stream_text

            if record.enrichment_task:
                await record.enrichment_task

            done_snap = (await client.get(f"/api/runs/{run_id}")).json()
            assert done_snap["background_enrichment"]["status"] == "done"
            assert done_snap["background_enrichment"]["succeeded"] == ["点点", "小红书"]

            sessions = (await client.get("/api/sessions")).json()["sessions"]
            s1 = next(s for s in sessions if s["session_id"] == "bg-s1")
            assert s1["title"] == "上海出发去苏州玩1天，预算800"
            assert s1["destination"] == "苏州"
            assert s1["days"] == 1

            timeline = (await client.get("/api/sessions/bg-s1/timeline")).json()
            cards = [e.get("tool_card") for e in timeline["events"] if e.get("event") == "tool_result" and e.get("tool_card")]
            assert {c["persona"] for c in cards} == {"点点", "小红书"}
            highlights = [hl for e in timeline["events"] for hl in (e.get("guide_highlights") or [])]
            assert len(highlights) >= 2
            assert any(hl["persona"] == "小红书" and hl["category"] == "tip" for hl in highlights)
            assert "SECRET_BG_TOKEN" not in json.dumps(timeline, ensure_ascii=False)
    finally:
        await app.state.run_manager.shutdown()

    # Cross-user isolation on /enrichment/events in public auth mode.
    from agent.web.auth import Principal

    class _StaticIdentity:
        def authenticate(self, request):
            user = request.headers.get("authorization", "").removeprefix("Bearer ").strip() or "user-a"
            return Principal(user)

    service = RunService(RunDatabase(tmp_path / "runs.db"))
    pub_app = create_app(
        trace_dir=tmp_path / "pub_runs",
        registry_factory=_registry_factory(),
        run_agent_fn=fast_deferred_runner,
        memory_factory=lambda: None,
        run_service=service,
        auth_mode="public",
        identity_provider=_StaticIdentity(),
    )
    try:
        ref = service.create("苏州 1天", session_id="pub-s1", user_id="user-a")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=pub_app), base_url="http://test") as client:
            res = await client.get(f"/api/runs/{ref.run_id}/enrichment/events", headers={"Authorization": "Bearer test-user-b"})  # public-scan: synthetic-fixture
            assert res.status_code == 404
    finally:
        await pub_app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_retry_background_enrichment_recovers_failed_source_and_isolates_users(
    tmp_path: Path, sample_itinerary: dict
):
    from copy import deepcopy

    from agent.runtime.finalization import active_deferred_discovery
    from agent.web.auth import Principal

    attempts = {"rednote": 0}

    class _FlakyBgRegistry:
        def __init__(self) -> None:
            self._specs = {
                "data__diandian_ask": SimpleNamespace(timeout_s=90.0, parameters={}),
                "rednote__search_notes": SimpleNamespace(
                    timeout_s=60.0,
                    parameters={"properties": {"keywords": {"type": "string"}, "limit": {"type": "integer", "maximum": 6}}},
                ),
            }

        def get(self, name: str):
            spec = self._specs.get(name)
            return (spec, object()) if spec else None

        async def execute(self, name: str, arguments: dict, *, status_id=None, result_filter=None) -> str:
            await asyncio.sleep(0.02)
            if name == "data__diandian_ask":
                return json.dumps(
                    {
                        "ok": True,
                        "tool": name,
                        "data": {"answer": "拙政园早上七点半人最少。", "sources": [], "source_count": 0},
                    },
                    ensure_ascii=False,
                )
            attempts["rednote"] += 1
            if attempts["rednote"] == 1:
                return json.dumps(
                    {
                        "ok": False,
                        "tool": name,
                        "error": {"code": "RESEARCH_TIMEOUT", "message": "小红书搜索暂时超时"},
                    },
                    ensure_ascii=False,
                )
            env = {
                "ok": True,
                "tool": name,
                "data": {
                    "notes": [
                        {
                            "title": "重试拿到的平江路茶馆笔记",
                            "url": "https://www.xiaohongshu.com/explore/65a1b2c3d4e5f60708091022?xsec_token=SECRET_RETRY",
                            "liked_count": 210,
                        }
                    ]
                },
            }
            if callable(result_filter):
                env = result_filter(env)
            return json.dumps(env, ensure_ascii=False)

    async def fast_runner(query: str, *, trace: Trace, **kwargs):
        deferred = active_deferred_discovery.get()
        if isinstance(deferred, dict):
            deferred["spec"] = {
                "query": query,
                "destination": "苏州",
                "days": 1,
                "preferences": [],
                "city_segments": [],
                "route_stops": [],
                "stay_cities": ["苏州"],
                "multi_city": False,
                "guide_queries": ["苏州 平江路 攻略"],
                "has_diandian": True,
                "has_rednote": True,
            }
        it = deepcopy(sample_itinerary)
        it["destination"] = "苏州"
        it["request_summary"] = {"origin": "上海", "destination": "苏州"}
        trace.event("run_start", query=query, session_id=kwargs.get("session_id"))
        trace.save_messages([{"role": "user", "content": query}, {"role": "assistant", "content": "主行程已生成。"}])
        trace.event("run_end", status="submitted")
        return {"status": "submitted", "answer": "主行程已生成。", "itinerary": it, "issues": []}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (_FlakyBgRegistry(), _Gateway()),
        run_agent_fn=fast_runner,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            created = (await client.post("/api/runs", json={"query": "上海出发去苏州玩1天", "session_id": "retry-bg"})).json()
            run_id = created["run_id"]
            record = app.state.run_manager.get(run_id)
            if record.task:
                await record.task
            if record.enrichment_task:
                await record.enrichment_task

            first_snap = (await client.get(f"/api/runs/{run_id}")).json()
            assert first_snap["background_enrichment"]["status"] == "done"
            assert first_snap["background_enrichment"]["succeeded"] == ["点点"]
            assert first_snap["background_enrichment"]["failed"] == ["小红书"]

            bad = await client.post(f"/api/runs/{run_id}/enrichment/retry", json={"persona": "12306"})
            assert bad.status_code == 400

            retried = await client.post(f"/api/runs/{run_id}/enrichment/retry", json={"persona": "小红书"})
            assert retried.status_code == 202
            stream = await client.get(f"/api/runs/{run_id}/enrichment/events")
            assert stream.status_code == 200
            assert "rednote__search_notes" in stream.text
            assert "background_enrichment_done" in stream.text
            assert "SECRET_RETRY" not in stream.text

            if record.enrichment_task:
                await record.enrichment_task
            done_snap = (await client.get(f"/api/runs/{run_id}")).json()
            assert done_snap["background_enrichment"]["succeeded"] == ["点点", "小红书"]
            assert done_snap["background_enrichment"]["failed"] == []

            timeline = (await client.get("/api/sessions/retry-bg/timeline")).json()
            assert "重试拿到的平江路茶馆笔记" in json.dumps(timeline, ensure_ascii=False)
            assert "SECRET_RETRY" not in json.dumps(timeline, ensure_ascii=False)
    finally:
        await app.state.run_manager.shutdown()

    class _StaticIdentity:
        def authenticate(self, request):
            user = request.headers.get("authorization", "").removeprefix("Bearer ").strip() or "user-a"
            return Principal(user)

    service = RunService(RunDatabase(tmp_path / "pub.db"))
    pub_app = create_app(
        trace_dir=tmp_path / "pub_runs",
        registry_factory=lambda: (_FlakyBgRegistry(), _Gateway()),
        run_agent_fn=fast_runner,
        memory_factory=lambda: None,
        run_service=service,
        auth_mode="public",
        identity_provider=_StaticIdentity(),
    )
    try:
        ref = service.create("苏州 1天", session_id="pub-bg", user_id="user-a")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=pub_app), base_url="http://test") as client:
            res = await client.post(
                f"/api/runs/{ref.run_id}/enrichment/retry",
                json={"persona": "小红书"},
                headers={"Authorization": "Bearer test-user-b"},  # public-scan: synthetic-fixture
            )
            assert res.status_code == 404
    finally:
        await pub_app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_memory_crud_and_skip_memory_flag(tmp_path: Path):
    from agent.memory.store import MemoryStore
    from agent.web.auth import Principal

    store = MemoryStore(tmp_path / "mem.db")
    seen_memories: list[object] = []

    async def capture_runner(query: str, *, trace: Trace, memory=None, **_kwargs):
        seen_memories.append(memory)
        trace.event("run_start", query=query)
        trace.event("run_end", status="submitted")
        return {"status": "submitted", "answer": "ok"}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=capture_runner,
        memory_factory=lambda: store,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            bad = await client.post("/api/memories", json={"content": "   ", "category": "preference"})
            assert bad.status_code == 400

            created = await client.post(
                "/api/memories", json={"content": "偏爱靠窗高铁座位", "category": "preference"}
            )
            assert created.status_code == 201
            mem = created.json()
            assert mem["content"] == "偏爱靠窗高铁座位"
            assert mem["category"] == "preference"

            listed = await client.get("/api/memories")
            assert listed.status_code == 200
            assert len(listed.json()["memories"]) == 1

            r1 = (await client.post("/api/runs", json={"query": "带记忆查一下"})).json()
            rec1 = app.state.run_manager.get(r1["run_id"])
            if rec1.task:
                await rec1.task
            r2 = (await client.post("/api/runs", json={"query": "本次不带记忆", "skip_memory": True})).json()
            rec2 = app.state.run_manager.get(r2["run_id"])
            if rec2.task:
                await rec2.task
            assert seen_memories[0] is store
            assert seen_memories[1] is None

            deleted = await client.delete(f"/api/memories/{mem['memory_id']}")
            assert deleted.status_code == 200
            assert deleted.json()["deleted"] is True

            missing = await client.delete(f"/api/memories/{mem['memory_id']}")
            assert missing.status_code == 404
    finally:
        await app.state.run_manager.shutdown()

    class _StaticIdentity:
        def authenticate(self, request):
            user = request.headers.get("authorization", "").removeprefix("Bearer ").strip() or "user-a"
            return Principal(user)

    pub_store = MemoryStore(tmp_path / "pub_mem.db")
    pub_service = RunService(RunDatabase(tmp_path / "pub_mem_service.db"))
    pub_app = create_app(
        trace_dir=tmp_path / "pub_mem_runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=capture_runner,
        memory_factory=lambda: pub_store,
        run_service=pub_service,
        auth_mode="public",
        identity_provider=_StaticIdentity(),
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=pub_app), base_url="http://test") as client:
            a_created = await client.post(
                "/api/memories",
                json={"content": "用户A偏好", "category": "preference"},
                headers={"Authorization": "Bearer test-user-a"},  # public-scan: synthetic-fixture
            )
            assert a_created.status_code == 201
            mid = a_created.json()["memory_id"]

            b_list = await client.get(
                "/api/memories",
                headers={"Authorization": "Bearer test-user-b"},  # public-scan: synthetic-fixture
            )
            assert b_list.status_code == 200
            assert b_list.json()["memories"] == []

            b_del = await client.delete(
                f"/api/memories/{mid}",
                headers={"Authorization": "Bearer test-user-b"},  # public-scan: synthetic-fixture
            )
            assert b_del.status_code == 404
    finally:
        await pub_app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_undo_run_restores_previous_itinerary_and_enforces_isolation(
    tmp_path: Path, sample_itinerary: dict
):
    from copy import deepcopy

    from agent.runtime.tool_cards import build_itinerary_diff
    from agent.web.auth import Principal

    itin_v1 = deepcopy(sample_itinerary)
    itin_v1["answer"] = "初版行程 v1"
    itin_v2 = deepcopy(sample_itinerary)
    itin_v2["answer"] = "修改版行程 v2"
    itin_v2["days"][0]["items"][0]["title"] = "西湖新景"

    async def two_turn_runner(query: str, *, trace: Trace, **_kwargs):
        trace.event("run_start", query=query)
        if "修改" in query:
            diff = build_itinerary_diff(itin_v1, itin_v2)
            if diff is not None:
                trace.event("itinerary_diff", diff=diff)
            trace.event("run_end", status="submitted")
            return {"status": "submitted", "answer": "修改版行程 v2", "itinerary": deepcopy(itin_v2)}
        trace.event("run_end", status="submitted")
        return {"status": "submitted", "answer": "初版行程 v1", "itinerary": deepcopy(itin_v1)}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=two_turn_runner,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r1 = (await client.post("/api/runs", json={"query": "杭州 1天", "session_id": "undo-s1"})).json()
            rec1 = app.state.run_manager.get(r1["run_id"])
            if rec1.task:
                await rec1.task

            r2 = (await client.post("/api/runs", json={"query": "修改西湖景点", "session_id": "undo-s1"})).json()
            rec2 = app.state.run_manager.get(r2["run_id"])
            if rec2.task:
                await rec2.task

            undone = await client.post(f"/api/runs/{r2['run_id']}/undo")
            assert undone.status_code == 200
            payload = undone.json()
            assert payload["diff"]["headline"].startswith("已撤销")
            assert payload["itinerary"]["days"][0]["items"][0]["title"] == itin_v1["days"][0]["items"][0]["title"]

            after_itin = (await client.get(f"/api/runs/{r2['run_id']}/itinerary")).json()
            assert after_itin["days"][0]["items"][0]["title"] == itin_v1["days"][0]["items"][0]["title"]

            second_undo = await client.post(f"/api/runs/{r2['run_id']}/undo")
            assert second_undo.status_code == 404
    finally:
        await app.state.run_manager.shutdown()

    class _StaticIdentity:
        def authenticate(self, request):
            user = request.headers.get("authorization", "").removeprefix("Bearer ").strip() or "user-a"
            return Principal(user)

    service = RunService(RunDatabase(tmp_path / "pub_undo.db"))
    pub_app = create_app(
        trace_dir=tmp_path / "pub_undo_runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=two_turn_runner,
        memory_factory=lambda: None,
        run_service=service,
        auth_mode="public",
        identity_provider=_StaticIdentity(),
    )
    try:
        ref = service.create("修改行程", session_id="pub-undo", user_id="user-a")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=pub_app), base_url="http://test") as client:
            res = await client.post(
                f"/api/runs/{ref.run_id}/undo",
                headers={"Authorization": "Bearer test-user-b"},  # public-scan: synthetic-fixture
            )
            assert res.status_code == 404
    finally:
        await pub_app.state.run_manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [False, True])
async def test_usage_summary_keeps_unpriced_cloud_tokens_without_showing_zero_cost(tmp_path: Path, mixed):
    async def metered_runner(query: str, *, trace: Trace, **_kwargs):
        trace.event("run_start", query=query, model="custom-cloud")
        trace.event("llm_response", usage={"prompt_tokens": 1000, "completion_tokens": 20})
        if mixed:
            trace.event("model_fallback", model="deepseek-chat")
            trace.event("llm_response", usage={"prompt_tokens": 1000, "completion_tokens": 1000})
        return {"status": "submitted", "answer": "ok"}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=metered_runner,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            run = (await client.post("/api/runs", json={"query": "杭州两天"})).json()
            record = app.state.run_manager.get(run["run_id"])
            if record.task:
                await record.task
            response = await client.get("/api/usage/summary")

        assert response.status_code == 200
        data = response.json()
        assert data["unpriced_tokens"] == 1020
        assert data["total_tokens"] == (3020 if mixed else 1020)
        assert data["estimated_cost_cny"] == (0.01 if mixed else None)
        models = {row["model"]: row for row in data["by_model"]}
        assert models["custom-cloud"]["estimated_cost_cny"] is None
        assert models["custom-cloud"]["is_free_or_local"] is False
        if mixed:
            assert models["deepseek-chat"]["estimated_cost_cny"] == 0.01
        assert data["recent_runs"][0]["estimated_cost_cny"] is None
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_usage_summary_aggregates_tokens_cost_and_isolates_public_users(tmp_path: Path):
    from agent.runtime.worker import Worker
    from agent.web.auth import Principal

    async def metered_runner(query: str, *, trace: Trace, model_profile=None, **_kwargs):
        if "曼谷" in query:
            trace.event("run_start", query=query, model="qwen3.5:4b-64k", model_profile=model_profile)
            trace.event(
                "llm_response",
                step=1,
                usage={"prompt_tokens": 1500, "completion_tokens": 300, "cached_tokens": 0},
            )
            trace.event(
                "model_fallback",
                status="warning",
                label="切换云端模型",
                model="gpt-4o",
                model_profile="openai-gpt",
                fallback_reason="TimeoutError",
            )
            trace.event(
                "llm_response",
                step=2,
                usage={"prompt_tokens": 1000, "completion_tokens": 500, "cached_tokens": 200},
            )
        else:
            trace.event("run_start", query=query, model="deepseek-chat", model_profile=model_profile)
            trace.event(
                "plan_created",
                steps=[],
                usage={"prompt_tokens": 1000, "completion_tokens": 200, "cached_tokens": 500},
            )
            trace.event(
                "llm_response",
                step=1,
                usage={"prompt_tokens": 1000, "completion_tokens": 800, "cached_tokens": 500},
            )
        trace.event("run_end", status="submitted")
        return {"status": "submitted", "answer": "ok"}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=metered_runner,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r1 = (await client.post("/api/runs", json={"query": "去杭州玩2天", "model_profile": "deepseek-chat"})).json()
            rec1 = app.state.run_manager.get(r1["run_id"])
            if rec1.task:
                await rec1.task

            r2 = (await client.post("/api/runs", json={"query": "去曼谷玩4天", "model_profile": "ollama-qwen3.5-4b"})).json()
            rec2 = app.state.run_manager.get(r2["run_id"])
            if rec2.task:
                await rec2.task

            resp = await client.get("/api/usage/summary")
            assert resp.status_code == 200
            data = resp.json()
            assert data["total_runs"] == 2
            assert data["runs_with_usage"] == 2
            assert data["total_prompt_tokens"] == 4500
            assert data["total_completion_tokens"] == 1800
            assert data["total_cached_tokens"] == 1200
            assert data["total_tokens"] == 6300
            assert data["cache_hit_rate"] == pytest.approx(round(1200 / 4500, 4))
            assert data["estimated_cost_cny"] == pytest.approx(0.0624, abs=1e-4)

            models = {row["model"]: row for row in data["by_model"]}
            assert models["deepseek-chat"]["total_tokens"] == 3000
            assert models["deepseek-chat"]["is_free_or_local"] is False
            assert models["qwen3.5:4b-64k"]["total_tokens"] == 1800
            assert models["qwen3.5:4b-64k"]["estimated_cost_cny"] == 0.0
            assert models["qwen3.5:4b-64k"]["is_free_or_local"] is True
            assert models["gpt-4o"]["total_tokens"] == 1500
            assert len(data["recent_runs"]) == 2
    finally:
        await app.state.run_manager.shutdown()

    class _StaticIdentity:
        def authenticate(self, request):
            user = request.headers.get("authorization", "").removeprefix("Bearer ").strip() or "user-a"
            return Principal(user)

    service = RunService(RunDatabase(tmp_path / "pub_usage.db"))
    pub_trace_dir = tmp_path / "pub_usage_runs"
    pub_app = create_app(
        trace_dir=pub_trace_dir,
        registry_factory=lambda: (object(), _Gateway()),
        run_agent_fn=metered_runner,
        memory_factory=lambda: None,
        run_service=service,
        auth_mode="public",
        identity_provider=_StaticIdentity(),
    )
    try:
        async def pub_exec(job, _should_stop):
            trace = Trace(run_id=job["run_id"], trace_dir=str(pub_trace_dir))
            await metered_runner(
                job["query"],
                trace=trace,
                model_profile=job.get("model_profile"),
            )
            trace.close()
            return {"status": "submitted", "answer": "ok"}

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=pub_app), base_url="http://test") as client:
            created = await client.post(
                "/api/runs",
                json={"query": "去杭州玩2天", "model_profile": "deepseek-chat"},
                headers={"Authorization": "Bearer test-user-a"},  # public-scan: synthetic-fixture
            )
            assert created.status_code == 202
            assert await Worker(service, executor=pub_exec).run_once()

            created_b = await client.post(
                "/api/runs",
                json={"query": "去曼谷玩4天", "model_profile": "ollama-qwen3.5-4b"},
                headers={"Authorization": "Bearer test-user-b"},  # public-scan: synthetic-fixture
            )
            assert created_b.status_code == 202
            assert await Worker(service, executor=pub_exec).run_once()

            own_usage = await client.get(
                "/api/usage/summary",
                headers={"Authorization": "Bearer test-user-a"},  # public-scan: synthetic-fixture
            )
            assert own_usage.status_code == 200
            assert own_usage.json()["total_runs"] == 1
            assert own_usage.json()["total_tokens"] == 3000

            b_usage = await client.get(
                "/api/usage/summary",
                headers={"Authorization": "Bearer test-user-b"},  # public-scan: synthetic-fixture
            )
            assert b_usage.status_code == 200
            assert b_usage.json()["total_runs"] == 1
            assert b_usage.json()["total_tokens"] == 3300

            other_usage = await client.get(
                "/api/usage/summary",
                headers={"Authorization": "Bearer test-user-c"},  # public-scan: synthetic-fixture
            )
            assert other_usage.status_code == 200
            assert other_usage.json()["total_runs"] == 0
            assert other_usage.json()["total_tokens"] == 0
            assert other_usage.json()["estimated_cost_cny"] == 0.0
    finally:
        await pub_app.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_fx_rates_and_overseas_map_center_endpoints(tmp_path: Path):
    from agent.integrations.fx import get_fx_rates
    from agent.maps.overseas import estimate_overseas_route

    live_data = await get_fx_rates(
        refresh=True,
        fetcher=lambda: asyncio.sleep(0, result={"rates": {"JPY": 20.0, "USD": 0.138}}),
    )
    assert live_data["source"] == "live_reference"
    assert live_data["rates"]["JPY"]["unit_base"] == 100
    assert live_data["rates"]["JPY"]["cny_per_base"] == pytest.approx(5.0)
    assert live_data["rates"]["USD"]["cny_per_base"] == pytest.approx(round(1 / 0.138, 4))

    route_est = estimate_overseas_route((139.6917, 35.6895), (139.7966, 35.7148), mode="transit")
    assert route_est["coordinate_system"] == "WGS84"
    assert route_est["distance_m"] > 5000
    assert route_est["duration_min"] >= 10

    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            fx_resp = await client.get("/api/fx/rates")
            assert fx_resp.status_code == 200
            fx_json = fx_resp.json()
            assert fx_json["base"] == "CNY"
            assert "JPY" in fx_json["rates"]
            assert "EUR" in fx_json["rates"]

            map_resp = await client.get("/api/maps/config?destination=东京")
            assert map_resp.status_code == 200
            center = map_resp.json()["center"]
            assert center is not None
            assert center["longitude"] == pytest.approx(139.6917, abs=0.05)
            assert center["latitude"] == pytest.approx(35.6895, abs=0.05)
    finally:
        await app.state.run_manager.shutdown()



