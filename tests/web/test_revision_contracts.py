"""Offline regressions for public records, replay identity and trace tails."""

import asyncio
import json
import logging
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from agent.web.app import create_app
from agent.web.projection import _public_messages, _short_text
from agent.web.runs import RunManager, RunRecord


def write_events(path: Path, *events: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events), encoding="utf-8")


def test_public_query_uses_the_same_redaction_as_trace_queries(tmp_path):
    manager = RunManager(trace_dir=tmp_path / "runs")
    query = "杭州 test@example.com 13800138000 C:\\private\\config.txt"
    record = RunRecord("original", query, "session", "local-user")
    assert manager.public_record(record)["query"] == _short_text(query, 8_000)


def test_public_messages_hide_internal_user_feedback(tmp_path):
    path = tmp_path / "messages.json"
    path.write_text(json.dumps([
        {"role": "user", "content": "旧版真实需求"},
        {"role": "user", "name": "user_request", "content": "杭州"},
        {"role": "user", "name": "internal_feedback", "content": "内部修复反馈"},
        {"role": "assistant", "content": "回答"},
    ]), encoding="utf-8")
    assert _public_messages(path) == [
        {"role": "user", "content": "旧版真实需求"},
        {"role": "user", "content": "杭州"},
        {"role": "assistant", "content": "回答"},
    ]


def test_projection_recovers_after_truncate_and_regrow_between_polls(tmp_path):
    manager = RunManager(trace_dir=tmp_path / "runs")
    path = manager.trace_dir / "regrow.jsonl"
    record = RunRecord("regrow", "杭州", "session", "local-user", trace_path=path)
    write_events(path, {"event": "run_start", "query": "original"})
    manager.public_events(record)
    write_events(path, {"event": "run_start", "query": "replacement" * 20},
                 {"event": "run_end", "status": "finished"})
    events = manager.public_events(record)
    assert [event["event"] for event in events] == ["run_start", "run_end"]
    assert events[0]["query"] == "replacement" * 20


def test_each_replay_has_its_own_identity_and_keeps_original(tmp_path):
    manager = RunManager(trace_dir=tmp_path / "runs")
    original = RunRecord("original", "杭州", "source-session", "local-user", status="finished")
    manager.records[original.run_id] = original
    path = manager.trace_dir / "original.jsonl"
    write_events(path, {"event": "run_start", "run_id": "original", "query": "杭州", "session_id": "source-session"},
                 {"event": "run_end", "run_id": "original", "status": "finished"})
    first = manager._create_replay("runs/original.jsonl")
    second = manager._create_replay("runs/original.jsonl")
    assert len({original.run_id, first.run_id, second.run_id}) == 3
    assert manager.records[original.run_id] is original
    assert original.session_id == "source-session"
    assert first.session_id != original.session_id
    assert manager.public_record(first)["source_run_id"] == "original"
    assert first.trace_path == path


def test_history_restore_retains_original_identity(tmp_path):
    manager = RunManager(trace_dir=tmp_path / "runs")
    path = manager.trace_dir / "original.jsonl"
    write_events(path, {"event": "run_start", "run_id": "original", "query": "杭州", "session_id": "source-session"})
    record = manager._restore_trace_record(path)
    assert list(manager.records) == ["original"]
    assert record.run_id == "original" and not record.replay
    assert record.session_id == "source-session"


def test_projection_retains_complete_lines_and_only_parses_appends(tmp_path, monkeypatch):
    manager = RunManager(trace_dir=tmp_path / "runs")
    path = manager.trace_dir / "incremental.jsonl"
    write_events(path, {"event": "run_start", "run_id": "incremental"})
    record = RunRecord("incremental", "杭州", "session", "local-user", trace_path=path)
    assert len(manager.public_events(record)) == 1
    from agent.web import projection
    original = projection._project_event
    parsed = []

    def project(event):
        parsed.append(event)
        return original(event)

    monkeypatch.setattr(projection, "_project_event", project)
    for _ in range(3):
        assert len(manager.public_events(record)) == 1
    assert parsed == []
    tail = json.dumps({"event": "answer_delta", "text": "杭州"}, ensure_ascii=False).encode("utf-8") + b"\n"
    split = tail.index("杭".encode()) + 1
    with path.open("ab") as stream:
        stream.write(tail[:split])
    assert len(manager.public_events(record)) == 1
    with path.open("ab") as stream:
        stream.write(tail[split:])
    assert manager.public_events(record)[-1]["text"] == "杭州"
    assert len(parsed) == 1


def test_projection_recovers_after_truncate_and_rotation(tmp_path):
    manager = RunManager(trace_dir=tmp_path / "runs")
    path = manager.trace_dir / "rotate.jsonl"
    record = RunRecord("rotate", "杭州", "session", "local-user", trace_path=path)
    write_events(path, {"event": "run_start", "query": "a" * 200})
    manager.public_events(record)
    write_events(path, {"event": "run_start", "query": "短"})
    assert [event["query"] for event in manager.public_events(record)] == ["短"]
    replacement = path.with_suffix(".replacement")
    write_events(replacement, {"event": "run_end", "status": "cancelled"})
    replacement.replace(path)
    assert [event["event"] for event in manager.public_events(record)] == ["run_end"]


def test_polling_reads_only_appended_bytes_and_a_small_rotation_anchor(tmp_path, monkeypatch):
    manager = RunManager(trace_dir=tmp_path / "runs")
    path = manager.trace_dir / "large.jsonl"
    write_events(path, *({"event": "answer_delta", "text": "historical" * 100} for _ in range(500)))
    record = RunRecord("large", "杭州", "session", "local-user", trace_path=path)
    assert len(manager.public_events(record)) == 500
    original_open = Path.open
    reads = []

    @contextmanager
    def tracked_open(candidate, *args, **kwargs):
        with original_open(candidate, *args, **kwargs) as stream:
            class Reader:
                def read(self, size=-1):
                    data = stream.read(size)
                    reads.append(len(data))
                    return data

                def __getattr__(self, name):
                    return getattr(stream, name)

            yield Reader() if candidate == path and args == ("rb",) else stream

    monkeypatch.setattr(Path, "open", tracked_open)
    for _ in range(3):
        assert len(manager.public_events(record)) == 500
    assert reads == []
    appended = b'{"event":"run_end","status":"finished"}\n'
    with original_open(path, "ab") as stream:
        stream.write(appended)
    assert len(manager.public_events(record)) == 501
    assert sum(reads) <= 64 + len(appended)


@pytest.mark.asyncio
async def test_unexpected_api_error_logs_safe_location_and_correlation(tmp_path, caplog, monkeypatch):
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)

    def broken(*args, **kwargs):
        raise RuntimeError("secret-body test@example.com")

    monkeypatch.setattr(app.state.run_manager, "public_record", broken)
    app.state.run_manager.records["original"] = RunRecord("original", "杭州", "session", "local-user")
    with caplog.at_level(logging.ERROR, logger="agent.web.app"):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/runs/original", headers={"X-Request-ID": "secret-header"})
    assert response.status_code == 500
    assert response.json()["error"]["message"] == "操作暂未完成，请稍后重试。"
    assert "RuntimeError" in caplog.text
    assert "agent/web/app.py" in caplog.text and "get_run" in caplog.text
    assert response.headers["X-Request-ID"] in caplog.text
    assert all(secret not in caplog.text for secret in ["secret-body", "secret-header", "test@example.com"])


@pytest.mark.asyncio
@pytest.mark.parametrize("method,route", [("GET", "workspace"), ("POST", "research")])
async def test_other_web_modules_keep_owner_errors_inside_json_boundary(tmp_path, method, route):
    from agent.web.auth import Principal

    class Identity:
        async def authenticate(self, request):
            return Principal(request.headers["x-test-user"])

    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None,
                     identity_provider=Identity())
    app.state.run_manager.records["alice-run"] = RunRecord("alice-run", "杭州", "alice-session", "alice")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.request(method, f"/api/runs/alice-run/{route}", headers={"x-test-user": "bob"})
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "RUN_NOT_FOUND"


@pytest.mark.asyncio
async def test_cancel_keeps_cancelling_while_task_has_not_stopped(tmp_path):
    manager = RunManager(trace_dir=tmp_path / "runs")
    started = asyncio.Event()
    release = asyncio.Event()

    async def resistant_task():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()

    task = asyncio.create_task(resistant_task())
    record = RunRecord("pending", "杭州", "session", "local-user", status="running", task=task)
    manager.records[record.run_id] = record
    await started.wait()
    try:
        result = await manager.cancel(record.run_id)
        assert result.status == "cancelling"
        assert result.ended_at is None
    finally:
        release.set()
        await task


@pytest.mark.asyncio
async def test_sse_complete_lines_resume(tmp_path, monkeypatch):
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    manager = app.state.run_manager
    path = manager.trace_dir / "tail.jsonl"
    write_events(path, {"event": "run_start", "run_id": "tail"})
    record = RunRecord("tail", "杭州", "session", "local-user", status="running", trace_path=path)
    manager.records[record.run_id] = record
    monkeypatch.setattr("agent.web.app.SSE_POLL_SECONDS", 0.001)

    async def finish():
        await asyncio.sleep(0.01)
        with path.open("ab") as stream:
            stream.write(b'{"event":"answer_delta","text":"tail"')
        await asyncio.sleep(0.01)
        with path.open("ab") as stream:
            stream.write(b'}\n{"event":"run_end","status":"finished"}\n')
        record.status = "finished"

    record.task = asyncio.create_task(finish())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/runs/tail/events", headers={"Last-Event-ID": "1"})
    await record.task
    persisted = [block for block in response.text.split("\n\n") if block.startswith("id:")]
    assert len(persisted) == 2
    assert persisted[0].startswith("id: 2\nevent: answer_delta\n")
    assert persisted[1].startswith("id: 3\nevent: run_end\n")
    assert '"text":"tail"' in persisted[0]


@pytest.mark.asyncio
async def test_sse_restarts_persisted_cursor_after_rotation(tmp_path):
    from starlette.requests import Request

    from agent.web.app import event_stream
    from agent.web.auth import Principal

    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    manager = app.state.run_manager
    path = manager.trace_dir / "tail.jsonl"
    write_events(path, {"event": "run_start", "run_id": "tail"})
    record = RunRecord("tail", "杭州", "session", "local-user", status="running", trace_path=path)
    manager.records[record.run_id] = record
    request = Request({"type": "http", "app": app, "headers": [], "path_params": {"run_id": "tail"},
                       "state": {"principal": Principal("local-user")}})
    response = await event_stream(request)
    stream = response.body_iterator
    assert b"id: 1\nevent: run_start" in await anext(stream)
    replacement = path.with_suffix(".replacement")
    write_events(replacement, {"event": "run_end", "status": "finished"})
    replacement.replace(path)
    record.status = "finished"
    remaining = b"".join([chunk async for chunk in stream])
    assert b"id: 1\nevent: run_end" in remaining


@pytest.mark.asyncio
async def test_projection_cache_is_bounded_and_evicted_history_resumes(tmp_path):
    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    manager = app.state.run_manager
    for index in range(40):
        run_id = f"history-{index}"
        path = manager.trace_dir / f"{run_id}.jsonl"
        write_events(path, {"event": "run_start", "run_id": run_id},
                     {"event": "answer_delta", "text": "回答"},
                     {"event": "run_end", "status": "finished"})
        record = RunRecord(run_id, "杭州", "session", "local-user", trace_path=path, status="finished")
        manager.records[run_id] = record
        manager.public_events(record)
    oldest = manager.records["history-0"].trace_path
    newest = manager.records["history-39"].trace_path
    assert len(manager._event_readers) <= 32
    assert oldest not in manager._event_readers and newest in manager._event_readers
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/runs/history-0/events", headers={"Last-Event-ID": "1"})
    persisted = [block for block in response.text.split("\n\n") if block.startswith("id:")]
    assert [block.splitlines()[0] for block in persisted] == ["id: 2", "id: 3"]
    await manager.shutdown()
    assert not manager._event_readers


@pytest.mark.asyncio
async def test_active_sse_keeps_its_cursor_when_manager_cache_evicts_it(tmp_path):
    from starlette.requests import Request

    from agent.web.app import event_stream
    from agent.web.auth import Principal

    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    manager = app.state.run_manager
    path = manager.trace_dir / "active.jsonl"
    write_events(path, {"event": "run_start", "run_id": "active"})
    record = RunRecord("active", "杭州", "session", "local-user", status="running", trace_path=path)
    manager.records[record.run_id] = record
    request = Request({"type": "http", "app": app, "headers": [], "path_params": {"run_id": "active"},
                       "state": {"principal": Principal("local-user")}})
    response = await event_stream(request)
    stream = response.body_iterator
    assert b"id: 1\nevent: run_start" in await anext(stream)
    for index in range(40):
        other_path = manager.trace_dir / f"other-{index}.jsonl"
        write_events(other_path, {"event": "run_start"})
        other = RunRecord(f"other-{index}", "杭州", "session", "local-user", trace_path=other_path)
        manager.public_events(other)
    assert path not in manager._event_readers
    with path.open("ab") as trace:
        trace.write(b'{"event":"run_end","status":"finished"}\n')
    record.status = "finished"
    remaining = b"".join([chunk async for chunk in stream])
    assert remaining.count(b"event: run_start") == 0
    assert b"id: 2\nevent: run_end" in remaining
