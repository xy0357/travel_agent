"""Targeted P0/P1/P2 regressions for setup, loop, worker, service, tool_cards, direct_tool, finalization, cli."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import ClassVar

import httpx
import pytest
from openai import APIConnectionError, APITimeoutError

from agent import cli
from agent.config import settings
from agent.integrations.registry import build_test_registry
from agent.llm.base import LLMProvider
from agent.llm.ollama import OllamaOutputError
from agent.memory.store import MemoryStore
from agent.planning.direct_tool import detect_direct_tool_mention
from agent.runtime import finalization
from agent.runtime.direct_tool import run_direct_tool
from agent.runtime.orchestrator import run_agent
from agent.runtime.service import RunService
from agent.runtime.setup import _prepare_run, _select_tools
from agent.runtime.tool_cards import extract_adopted_provenance
from agent.runtime.trace import Trace, replay
from agent.runtime.worker import Worker, _CheckedProvider, execute_agent
from agent.schemas import ToolSpec
from agent.storage import source_status
from agent.storage.db import RunDatabase


def test_setup_passes_requested_place_checklist_into_context_inputs(tmp_path):
    trace = Trace(trace_dir=str(tmp_path))
    setup = _prepare_run(
        query="2026年11月21日去杭州玩1天，想去西湖和孤山",
        registry=build_test_registry(),
        llm=SimpleNamespace(name="fake"),
        model="fake",
        model_profile=None,
        max_steps=None,
        trace=trace,
        tool_names=None,
        memory=None,
        session_id=None,
        user_id="u1",
        started_monotonic=None,
    )
    sel = _select_tools(
        query=str(setup.messages[1]["content"]),
        registry=build_test_registry(),
        plan=None,
        setup=setup,
        tool_names=None,
        available_tool_names=setup.available_tool_names,
    )
    trace.close()
    assert "西湖" in sel.context_inputs.system_prompt
    assert "孤山" in sel.context_inputs.system_prompt


@pytest.mark.asyncio
async def test_loop_handles_ollama_output_error_with_run_end_and_closed_trace(tmp_path):
    class FailingActLLM(LLMProvider):
        name = "ollama"

        async def complete(self, messages, tools=None, *, model, **kwargs):
            raise OllamaOutputError("MODEL_CONTEXT_LIMIT", usage={"prompt_tokens": 50, "completion_tokens": 0})

        async def complete_streamed(
            self, messages, tools=None, *, model, on_answer, on_progress=None, defer_submit_generation=False, **kwargs
        ):
            raise OllamaOutputError("MODEL_CONTEXT_LIMIT", usage={"prompt_tokens": 50, "completion_tokens": 0})

        def normalize_message(self, raw_message):
            return raw_message

        def estimate_cost(self, usage, model):
            return 0.0

    trace = Trace(trace_dir=str(tmp_path))
    res = await run_agent(
        "你好",
        registry=build_test_registry(),
        llm=FailingActLLM(),
        model="local",
        trace=trace,
        enable_planning=False,
    )
    assert res["status"] == "failed"
    assert trace._fh.closed
    events = replay(res["trace_path"])
    assert events[-1]["event"] == "run_end"
    assert events[-1]["status"] == "failed"


@pytest.mark.asyncio
async def test_worker_accepts_failed_status_and_retries_transport_errors(tmp_path):
    service = RunService(RunDatabase(tmp_path / "jobs.sqlite3"))

    ref_fail = service.create("failed run")

    async def exec_fail(_job, _stop):
        return {
            "status": "failed",
            "answer": "部分说明",
            "itinerary": {"days": []},
            "issues": ["MODEL_OUTPUT_INVALID: 详情"],
        }

    assert await Worker(service, executor=exec_fail).run_once()
    saved = service.get(ref_fail.run_id)
    assert saved["status"] == "failed"
    assert saved["result"] == {
        "answer": "部分说明",
        "itinerary": {"days": []},
        "issues": ["MODEL_OUTPUT_INVALID: 详情"],
        "outcome_status": "failed",
    }

    req = httpx.Request("POST", "http://localhost/")
    for exc in (
        httpx.ConnectError("conn", request=req),
        APIConnectionError(request=req),
        APITimeoutError(request=req),
    ):
        ref_retry = service.create("retryable", max_attempts=2)

        async def exec_err(_job, _stop, err=exc):
            raise err

        assert await Worker(service, executor=exec_err).run_once()
        assert service.get(ref_retry.run_id)["status"] == "queued"


@pytest.mark.asyncio
async def test_checked_provider_forwards_on_thinking_and_execute_agent_wires_memory(tmp_path, monkeypatch):
    seen_thinking: list[str] = []

    class InnerProvider:
        name = "fake"

        async def complete_streamed(self, *args, on_thinking=None, **kwargs):
            assert on_thinking is not None
            on_thinking("step thinking")
            return {"ok": True}

    checked = _CheckedProvider(InnerProvider(), lambda: False)
    await checked.complete_streamed([], model="m", on_answer=lambda _: None, on_thinking=seen_thinking.append)
    assert seen_thinking == ["step thinking"]

    db_path = tmp_path / "memory.db"
    monkeypatch.setattr(settings, "memory_enabled", True)
    monkeypatch.setattr(settings, "memory_db_path", str(db_path))

    class Gateway:
        async def __aexit__(self, *_):
            return None

    async def build_registry():
        return build_test_registry(), Gateway()

    class StubRouter:
        default_profile = "fixture"
        profiles: ClassVar[dict[str, object]] = {"fixture": object()}

        def pick(self, *, profile_id=None):
            return SimpleNamespace(name="fake", complete=None), "m"

        def pick_cloud_fallback(self, _profile_id):
            return None

    seen_memory = []

    async def fake_run_agent(query, *, memory=None, **_kwargs):
        seen_memory.append(memory)
        assert memory is not None
        return {"status": "finished", "answer": "ok"}

    monkeypatch.setattr("agent.integrations.setup.build_registry", build_registry)
    monkeypatch.setattr("agent.llm.router.get_router", lambda: StubRouter())
    monkeypatch.setattr("agent.runtime.orchestrator.run_agent", fake_run_agent)

    service = RunService(RunDatabase(tmp_path / "jobs.sqlite3"))
    service.create("杭州两天")
    job = service.claim_one("w1")
    out = await execute_agent(job, lambda: False, trace_dir=tmp_path / "runs")
    assert out["status"] == "finished"
    assert len(seen_memory) == 1
    assert isinstance(seen_memory[0], MemoryStore)


def test_run_service_request_cancel_on_waiting_approval(tmp_path):
    service = RunService(RunDatabase(tmp_path / "jobs.sqlite3"))
    ref = service.create("approval run")
    service.claim_one("w1")
    assert service.transition(ref.run_id, expect=("running",), to_status="waiting_approval", worker_id="w1")
    assert service.request_cancel(ref.run_id) is True
    assert service.get(ref.run_id)["status"] == "cancelled"


def test_extract_adopted_provenance_collects_map_place_source_and_travel_quotes():
    provenance = extract_adopted_provenance({
        "map_places": [
            {"id": "p1", "name": "西湖", "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-1"}},
        ],
        "travel_quotes": [
            {"category": "hotel", "status": "exact", "evidence_id": "quote-exact"},
            {"category": "rail", "status": "unknown", "evidence_id": "quote-unknown"},
        ],
    })
    assert "geo-1" in provenance["adopted_call_ids"]
    assert "geo-1" in provenance["verified_call_ids"]
    assert "quote-exact" in provenance["adopted_call_ids"]
    assert "quote-exact" in provenance["verified_call_ids"]
    assert "quote-unknown" in provenance["adopted_call_ids"]
    assert "quote-unknown" not in provenance["verified_call_ids"]


@pytest.mark.asyncio
async def test_direct_tool_closes_trace_on_error_uses_memory_and_no_hardcoded_city_fallback(tmp_path):
    # 1) Missing city in rail/weather returns prompt instead of hardcoded 上海/苏州.
    class FailOnExecReg:
        def get(self, name):
            raise AssertionError("should not execute without city")

    rail_intent = detect_direct_tool_mention("@12306 查明天的车票")
    assert rail_intent is not None
    t_rail = Trace(trace_dir=str(tmp_path / "t1"))
    out_rail = await run_direct_tool(rail_intent, "@12306 查明天的车票", registry=FailOnExecReg(), trace=t_rail)
    assert "请补充出发城市和目的城市" in out_rail["answer"]
    assert t_rail._fh.closed

    weather_intent = detect_direct_tool_mention("@气象 查明天天气")
    assert weather_intent is not None
    t_weather = Trace(trace_dir=str(tmp_path / "t2"))
    out_weather = await run_direct_tool(weather_intent, "@气象 查明天天气", registry=FailOnExecReg(), trace=t_weather)
    assert "请补充要查询天气的城市" in out_weather["answer"]
    assert t_weather._fh.closed

    # 2) Memory context is read and persisted cleanly.
    mem = MemoryStore(tmp_path / "mem.db")
    try:
        mem.ensure_session("s-direct", "u1")
        mem.set_summary("s-direct", {"goal": "从南京去成都玩2天", "constraints": {"出发地": "南京", "目的地": "成都"}})

        class StubReg:
            def __init__(self):
                self.calls = []

            def get(self, name):
                if name in {"data__amap_geocode", "open_meteo__weather_forecast"}:
                    return (
                        ToolSpec(name, "native", "data", name.split("__", 1)[1], "d", {"type": "object"}),
                        None,
                    )
                return None

            async def execute(self, name, args, **_kwargs):
                self.calls.append((name, args))
                if name == "data__amap_geocode":
                    return json.dumps({"ok": True, "tool": name, "data": {"geocodes": [{"formatted_address": "成都市", "city": "成都市", "location": "104.06,30.67"}]}})
                return json.dumps({"ok": True, "tool": name, "data": {"daily": {"time": ["2026-11-26"], "weather_code": [0], "temperature_2m_max": [20], "temperature_2m_min": [10]}}})

        reg = StubReg()
        t_mem = Trace(trace_dir=str(tmp_path / "t3"))
        out_mem = await run_direct_tool(
            weather_intent,
            "@气象 查明天天气",
            registry=reg,
            trace=t_mem,
            session_id="s-direct",
            user_id="u1",
            memory=mem,
        )
        assert "成都" in out_mem["answer"]
        assert reg.calls[0][1]["city"] == "成都"
        assert len(mem.load_messages("s-direct")) >= 2
    finally:
        mem.close()

    # 3) Trace is still closed if an unexpected exception is raised.
    class BoomReg:
        def get(self, name):
            raise RuntimeError("boom")

    t_boom = Trace(trace_dir=str(tmp_path / "t4"))
    with pytest.raises(RuntimeError, match="boom"):
        await run_direct_tool(
            detect_direct_tool_mention("@高德 查外滩"),
            "@高德 查外滩",
            registry=BoomReg(),
            trace=t_boom,
        )
    assert t_boom._fh.closed


@pytest.mark.asyncio
async def test_background_consolidate_enforces_timeout_and_holds_strong_ref(tmp_path, monkeypatch):
    monkeypatch.setattr(finalization, "CONSOLIDATE_TIMEOUT_S", 0.02)
    store = MemoryStore(tmp_path / "mem.db")
    store.ensure_session("s1", "u1")
    trace = Trace(trace_dir=str(tmp_path / "runs"))
    mem_run = finalization._MemoryRun(store, "s1", "u1", SimpleNamespace(name="fake"), "m")

    async def slow_consolidate(*_args, **_kwargs):
        await asyncio.sleep(1.0)
        return {"ok": True}

    try:
        out = finalization._finish(
            trace,
            [{"role": "user", "content": "hi"}],
            "ok",
            "finished",
            memory_run=mem_run,
            background_consolidate=lambda *a: finalization._background_consolidate(
                *a, consolidate_memory=slow_consolidate,
            ),
        )
        task = out["_memory_task"]
        assert task in finalization._BACKGROUND_TASKS
        result = await task
        assert result["ok"] is False
        assert result["error"] == "TimeoutError"
        assert task not in finalization._BACKGROUND_TASKS
    finally:
        store.close()


@pytest.mark.asyncio
async def test_cli_do_run_closes_trace_on_failure_and_dry_run_passes_query(monkeypatch, tmp_path):
    closed_traces: list[Trace] = []

    class TrackingTrace(Trace):
        def close(self):
            closed_traces.append(self)
            super().close()

    async def failing_build_registry():
        raise RuntimeError("registry boom")

    monkeypatch.setattr("agent.runtime.trace.Trace", lambda: TrackingTrace(trace_dir=str(tmp_path)))
    monkeypatch.setattr("agent.integrations.setup.build_registry", failing_build_registry)
    monkeypatch.setattr(settings, "memory_enabled", False)

    with pytest.raises(RuntimeError, match="registry boom"):
        await cli._do_run(cli.build_parser().parse_args(["杭州"]))
    assert len(closed_traces) == 1
    assert closed_traces[0]._fh.closed

    # Verify _do_dry_run passes query to render_memory_context
    seen_queries: list[str] = []

    class PreviewRegistry:
        names: ClassVar[list[str]] = ["local__calculate"]

        def specs(self):
            return []

        def tool_schemas(self, names=None):
            return []

    class Gateway:
        async def __aexit__(self, *_):
            return None

    async def ok_build_registry():
        return PreviewRegistry(), Gateway()

    db_path = tmp_path / "dry_mem.db"
    mem = MemoryStore(db_path)
    mem.close()
    monkeypatch.setattr(settings, "memory_enabled", True)
    monkeypatch.setattr(settings, "memory_db_path", str(db_path))
    monkeypatch.setattr("agent.integrations.setup.build_registry", ok_build_registry)
    monkeypatch.setattr(
        "agent.memory.inject.render_memory_context",
        lambda items, summary, *, budget_chars, query="": (seen_queries.append(query), ("", ""))[1],
    )
    assert await cli._do_dry_run(cli.build_parser().parse_args(["成都三天", "--dry-run", "--json"])) == 0
    assert seen_queries == ["成都三天"]


@pytest.mark.asyncio
async def test_tools_skip_record_content_result_for_local_and_unattempted_tools(tmp_path, monkeypatch):
    from agent.runtime.guard import RunGuard
    from agent.runtime.tools import _run_tool_calls

    calls: list[tuple[str | None, dict]] = []
    monkeypatch.setattr(source_status, "record_content_result", lambda cid, env: calls.append((cid, env)))

    reg = build_test_registry()
    trace = Trace(trace_dir=str(tmp_path))
    guard = RunGuard()
    try:
        # Local tool call: should NOT invoke record_content_result
        await _run_tool_calls(
            [{"id": "c1", "type": "function", "function": {"name": "local__calculate", "arguments": '{"expression":"1+1"}'}}],
            reg, trace, 1, guard,
        )
        # Missing/unattempted MCP tool: should NOT invoke record_content_result
        await _run_tool_calls(
            [{"id": "c2", "type": "function", "function": {"name": "rail__get-tickets", "arguments": "{}"}}],
            reg, trace, 1, guard,
        )
        assert calls == []
    finally:
        trace.close()


def test_memory_context_itinerary_scans_past_origin_dest_for_date_and_days(tmp_path):
    from agent.runtime.direct_tool import _memory_context_itinerary

    mem = MemoryStore(tmp_path / "multi_turn.db")
    try:
        mem.ensure_session("s-multi", "u1")
        mem.save_messages(
            "s-multi",
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "name": "user_request", "content": "2026年12月10日出发玩3天"},
                {"role": "assistant", "content": "请问出发地和目的地？"},
                {"role": "user", "name": "user_request", "content": "从上海去杭州"},
            ],
        )
        ctx = _memory_context_itinerary(mem, "s-multi", "u1")
        assert ctx is not None
        assert ctx["request_summary"] == {
            "origin": "上海",
            "destination": "杭州",
            "start_date": "2026-12-10",
            "days": 3,
        }
        assert len(ctx["days"]) == 3

        # Even when summary already populates origin/destination, history still fills start_date/days.
        mem.set_summary("s-multi", {"constraints": {"出发地": "上海", "目的地": "杭州"}})
        ctx_with_summary = _memory_context_itinerary(mem, "s-multi", "u1")
        assert ctx_with_summary is not None
        assert ctx_with_summary["request_summary"]["start_date"] == "2026-12-10"
        assert ctx_with_summary["request_summary"]["days"] == 3
    finally:
        mem.close()


def test_rail_feedback_request_messages_acquires_store_lock(tmp_path):
    from agent.runtime.rail_feedback import _rail_feedback_request_messages

    store = MemoryStore(tmp_path / "rail_lock.db")
    store.ensure_session("s-lock", "u1")
    store.save_messages(
        "s-lock",
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "name": "user_request", "content": "从上海去杭州玩2天"},
        ],
    )
    real_lock = store._lock
    acquires = [0]

    class SpyLock:
        def __enter__(self):
            acquires[0] += 1
            return real_lock.__enter__()

        def __exit__(self, exc_type, exc, tb):
            return real_lock.__exit__(exc_type, exc, tb)

    store._lock = SpyLock()  # type: ignore[assignment]
    try:
        msgs = _rail_feedback_request_messages(
            [{"role": "system", "content": "sys"}, {"role": "user", "name": "user_request", "content": "补充日期"}],
            SimpleNamespace(store=store, session_id="s-lock"),
        )
        assert acquires[0] >= 1
        assert len(msgs) == 2
    finally:
        store._lock = real_lock
        store.close()
