"""Related domain regressions with shared imports and explicit fixtures."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.config import settings
from agent.integrations.registry import build_test_registry
from agent.llm.base import LLMResponse
from agent.llm.ollama import OllamaOutputError
from agent.planning.models import TaskPlan
from agent.runtime.service import RunService
from agent.runtime.worker import Worker, execute_agent
from agent.storage.db import RunDatabase
from tests.llm.test_llm_gateway import StubProvider


@pytest.fixture
def service(tmp_path: Path) -> RunService:
    return RunService(RunDatabase(tmp_path / "jobs.sqlite3"))


@pytest.mark.parametrize("explicit_db", [False, True])
def test_worker_cli_uses_the_web_database_by_default(tmp_path, monkeypatch, explicit_db):
    from agent.runtime import worker

    shared = tmp_path / "jobs.db"
    override = tmp_path / "override.db"
    monkeypatch.setenv("AGENT_AUTH_MODE", "public")
    monkeypatch.setenv("AGENT_RUN_DB_PATH", str(shared))
    monkeypatch.setattr(sys, "argv", ["worker", "--db", str(override)] if explicit_db else ["worker"])
    opened = []

    async def run_forever(self):
        opened.append(self.service.db.path)

    monkeypatch.setattr(worker.Worker, "run_forever", run_forever)
    worker.main()

    assert opened == [override if explicit_db else shared]


@pytest.mark.asyncio
async def test_worker_completes_and_persists_result(service: RunService):
    ref = service.create("trip", model_profile="deepseek-chat", max_steps=5)

    async def execute(job, should_stop):
        assert job["query"] == "trip"
        assert job["model_profile"] == "deepseek-chat"
        assert job["max_steps"] == 5
        assert not should_stop()
        return {"status": "submitted", "answer": "done", "itinerary": {"days": 2}}

    worker = Worker(service, executor=execute)
    assert await worker.run_once()
    assert not await worker.run_once()
    assert service.get(ref.run_id)["result"] == {
        "answer": "done", "itinerary": {"days": 2}, "outcome_status": "submitted"
    }
    assert service.get(ref.run_id)["status"] == "finished"
    assert [e["seq"] for e in service.list_events(ref.run_id)] == [1, 2, 3]


@pytest.mark.asyncio
async def test_worker_preserves_timeout_outcome_and_partial_result(service: RunService):
    ref = service.create("timeout fixture")

    async def execute(_job, _stop):
        return {"status": "timeout", "answer": "已查询的资料待整理", "issues": ["deadline"], "itinerary": None}

    await Worker(service, executor=execute).run_once()
    saved = service.get(ref.run_id)
    assert saved["status"] == "timeout"
    assert saved["result"]["answer"] == "已查询的资料待整理"
    assert saved["result"]["outcome_status"] == "timeout"
    assert saved["error_code"] is None


@pytest.mark.asyncio
async def test_running_cancel_is_visible_but_does_not_interrupt_executor(service: RunService):
    ref = service.create("trip")
    started, release = asyncio.Event(), asyncio.Event()

    async def execute(_job, should_stop):
        started.set()
        await release.wait()
        assert should_stop()
        return {"status": "cancelled", "answer": "partial"}

    task = asyncio.create_task(Worker(service, executor=execute, lease_s=3).run_once())
    await started.wait()
    assert service.request_cancel(ref.run_id)
    assert service.get(ref.run_id)["status"] == "cancelling"
    release.set()
    assert await task
    assert service.get(ref.run_id)["status"] == "cancelled"
    assert service.get(ref.run_id)["result"] == {"answer": "partial", "outcome_status": "cancelled"}


@pytest.mark.asyncio
async def test_retryable_failure_then_terminal_failure(service: RunService):
    ref = service.create("trip", max_attempts=2)

    async def retry(_job, _stop):
        raise ConnectionError("never store this detail")

    worker = Worker(service, executor=retry)
    assert await worker.run_once()
    assert service.get(ref.run_id)["status"] == "queued"
    assert await worker.run_once()
    record = service.get(ref.run_id)
    assert record["status"] == "failed"
    assert record["error_code"] == "ConnectionError"
    assert "never store" not in str(record)


@pytest.mark.asyncio
async def test_workers_do_not_execute_same_job_simultaneously(service: RunService):
    ref = service.create("trip")
    started, release = asyncio.Event(), asyncio.Event()
    calls = 0

    async def execute(_job, _stop):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return {"status": "finished"}

    first = asyncio.create_task(Worker(service, executor=execute).run_once())
    await started.wait()
    assert not await Worker(service, executor=execute).run_once()
    release.set()
    assert await first
    assert calls == 1
    assert service.get(ref.run_id)["attempts"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["max_steps", "loop_detected", "replan_limit"])
async def test_partial_orchestrator_status_is_success(service: RunService, reason: str):
    ref = service.create(reason)

    async def execute(_job, _stop):
        return {"status": reason, "answer": "partial"}

    assert await Worker(service, executor=execute).run_once()
    assert service.get(ref.run_id)["status"] == "finished"
    assert service.get(ref.run_id)["result"] == {"answer": "partial", "outcome_status": reason}


@pytest.mark.asyncio
async def test_heartbeat_keeps_long_running_job_claimed(service: RunService):
    ref = service.create("slow")
    started, release = asyncio.Event(), asyncio.Event()

    async def execute(_job, _stop):
        started.set()
        await release.wait()
        return {"status": "finished"}

    task = asyncio.create_task(Worker(service, executor=execute, lease_s=0.3).run_once())
    await started.wait()
    original = service.get(ref.run_id)["lease_expires_at"]
    await asyncio.sleep(0.45)
    assert service.get(ref.run_id)["lease_expires_at"] > original
    assert service.reclaim_stale() == 0
    release.set()
    assert await task
    assert service.get(ref.run_id)["status"] == "finished"


@pytest.mark.asyncio
async def test_reclaimed_worker_cannot_overwrite_new_owner(service: RunService):
    ref = service.create("retry", max_attempts=2)
    started, release = asyncio.Event(), asyncio.Event()

    async def execute(_job, _stop):
        started.set()
        await release.wait()
        return {"status": "finished", "answer": "stale"}

    old = asyncio.create_task(Worker(service, executor=execute).run_once())
    await started.wait()
    assert service.reclaim_stale(now=service.get(ref.run_id)["lease_expires_at"] + 1) == 1
    new_job = service.claim_one("new-owner")
    assert new_job["run_id"] == ref.run_id
    release.set()
    assert await old
    record = service.get(ref.run_id)
    assert record["status"] == "running"
    assert record["worker_id"] == "new-owner"
    assert record["result"] is None


@pytest.mark.asyncio
async def test_late_cancel_keeps_completed_result(service: RunService):
    ref = service.create("late")
    started, release = asyncio.Event(), asyncio.Event()

    async def execute(_job, _stop):
        started.set()
        await release.wait()
        return {"status": "submitted", "answer": "ready"}

    task = asyncio.create_task(Worker(service, executor=execute).run_once())
    await started.wait()
    assert service.request_cancel(ref.run_id)
    release.set()
    assert await task
    assert service.get(ref.run_id)["status"] == "finished"
    assert service.get(ref.run_id)["result"]["outcome_status"] == "submitted"


@pytest.mark.asyncio
async def test_default_worker_stops_after_inflight_model_on_cancel(
    service: RunService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from agent.integrations import setup as tools_setup
    from agent.llm import router
    from agent.runtime import orchestrator
    from agent.runtime.worker import execute_agent

    ref = service.create("cancel at model boundary")
    started, release = asyncio.Event(), asyncio.Event()
    tool_calls = 0

    class Provider:
        async def complete(self, *_args, **_kwargs):
            started.set()
            await release.wait()
            return {"message": "late"}

    class Registry:
        async def execute(self, *_args, **_kwargs):
            nonlocal tool_calls
            tool_calls += 1
            return "tool result"

    class Gateway:
        async def __aexit__(self, *_args):
            return None

    class Router:
        def pick(self, *, profile_id):
            assert profile_id == ref.model_profile
            return Provider(), "offline-model"

    async def build_registry():
        return Registry(), Gateway()

    async def fake_run(_query, *, llm, registry, **_kwargs):
        await llm.complete([])
        await registry.execute("tool", {})
        return {"status": "finished"}

    monkeypatch.setattr(router, "get_router", lambda: Router())
    monkeypatch.setattr(tools_setup, "build_registry", build_registry)
    monkeypatch.setattr(orchestrator, "run_agent", fake_run)

    async def executor(job, should_stop):
        return await execute_agent(job, should_stop, trace_dir=tmp_path / "traces")

    task = asyncio.create_task(Worker(service, executor=executor).run_once())
    await started.wait()
    assert service.request_cancel(ref.run_id)
    release.set()
    assert await task
    assert tool_calls == 0
    assert service.get(ref.run_id)["status"] == "cancelled"


@pytest.mark.asyncio
async def test_default_worker_stops_after_inflight_tool_on_lease_loss(
    service: RunService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    from agent.integrations import setup as tools_setup
    from agent.llm import router
    from agent.runtime import orchestrator
    from agent.runtime.worker import execute_agent

    ref = service.create("lose lease", max_attempts=2)
    started, release = asyncio.Event(), asyncio.Event()
    next_steps = 0

    class Registry:
        async def execute(self, *_args, **_kwargs):
            started.set()
            await release.wait()
            return "tool result"

    class Gateway:
        async def __aexit__(self, *_args):
            return None

    class Router:
        def pick(self, *, profile_id):
            return object(), "offline-model"

    async def build_registry():
        return Registry(), Gateway()

    async def fake_run(_query, *, registry, **_kwargs):
        nonlocal next_steps
        await registry.execute("tool", {})
        next_steps += 1
        return {"status": "finished"}

    monkeypatch.setattr(router, "get_router", lambda: Router())
    monkeypatch.setattr(tools_setup, "build_registry", build_registry)
    monkeypatch.setattr(orchestrator, "run_agent", fake_run)

    async def executor(job, should_stop):
        return await execute_agent(job, should_stop, trace_dir=tmp_path / "traces")

    task = asyncio.create_task(Worker(service, executor=executor).run_once())
    await started.wait()
    assert service.reclaim_stale(now=service.get(ref.run_id)["lease_expires_at"] + 1) == 1
    assert service.claim_one("new-owner")["run_id"] == ref.run_id
    release.set()
    assert await task
    assert next_steps == 0
    assert service.get(ref.run_id)["worker_id"] == "new-owner"
    assert service.get(ref.run_id)["result"] is None


@pytest.mark.asyncio
async def test_worker_uses_run_scoped_fallback_and_persists_answer(tmp_path, monkeypatch):
    local = StubProvider("ollama", [OllamaOutputError("MODEL_OUTPUT_LIMIT")])
    cloud = StubProvider("openai_compat", [LLMResponse({"role": "assistant", "content": "离线云端恢复成功"})])
    router = SimpleNamespace(default_profile="fixture", profiles={"fixture": object()}, pick=lambda **_: (local, "local"),
                             pick_cloud_fallback=lambda _: (cloud, "cloud", "fixture-cloud"))
    monkeypatch.setattr("agent.llm.router.get_router", lambda: router)
    monkeypatch.setattr(settings, "model_fallback_enabled", True)
    monkeypatch.setattr(settings, "memory_enabled", False)

    class Gateway:
        async def __aexit__(self, *_):
            pass

    async def build_registry():
        return build_test_registry(), Gateway()

    async def generate_plan(*_, **__):
        return SimpleNamespace(plan=TaskPlan(goal="fixture"), usage={}, strategy="rules", fallback_reason=None, latency_ms=0)

    monkeypatch.setattr("agent.integrations.setup.build_registry", build_registry)
    monkeypatch.setattr("agent.runtime.orchestrator.generate_plan", generate_plan)
    service = RunService(RunDatabase(tmp_path / "jobs.sqlite3"))
    ref = service.create("hello", model_profile="fixture")

    async def execute(job, should_stop):
        return await execute_agent(job, should_stop, trace_dir=tmp_path / "traces")

    assert await Worker(service, executor=execute).run_once()
    saved = service.get(ref.run_id)
    assert saved["status"] == "finished"
    assert saved["result"]["answer"] == "离线云端恢复成功"
    assert len(local.models) == len(cloud.models) == 1
    events = [json.loads(line) for line in (tmp_path / "traces" / f"{ref.run_id}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(event.get("event") == "model_fallback" for event in events) == 1
