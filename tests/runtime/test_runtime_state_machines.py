"""M3 regression tests for runtime state machines, worker parity, and evaluation."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from copy import deepcopy
from types import SimpleNamespace

import pytest

from agent.evaluation import runner as eval_runner
from agent.integrations.registry import (
    NativeToolProvider,
    UnifiedRegistry,
    build_test_registry,
)
from agent.itinerary.repairs import AnswerCandidates, RepairState
from agent.llm.base import LLMResponse
from agent.memory.store import MemoryStore
from agent.planning.direct_tool import detect_direct_tool_mention
from agent.planning.messages import DIRECT_TOOL_MESSAGE_NAME
from agent.planning.models import PlanStep, TaskPlan
from agent.runtime import FORCE_TOOL, orchestrator
from agent.runtime.direct_tool import _registry_supports_result_filter, run_direct_tool
from agent.runtime.finalization import (
    _finish,
    _MemoryRun,
    active_deferred_discovery,
    active_previous_itinerary,
    active_reply_to,
    active_reusable_evidence,
    compute_verification_status,
)
from agent.runtime.guard import RunGuard
from agent.runtime.rail_feedback import _rail_feedback_request_messages
from agent.runtime.service import RunService
from agent.runtime.setup import _prepare_run
from agent.runtime.state import _PlanningOutcome
from agent.runtime.tool_cards import build_itinerary_diff
from agent.runtime.tool_policy import _active_tools_for_step
from agent.runtime.trace import Trace, replay
from agent.runtime.worker import (
    Worker,
    _CheckedRegistry,
    _CooperativeStop,
    execute_agent,
)
from agent.schemas import ToolSpec
from agent.storage.db import RunDatabase
from tests.conftest import assistant_text, tool_call
from tests.runtime.test_loop_contract import valid_itinerary


def test_budget_status_normalized_to_budget_exceeded_in_loop_and_worker(tmp_path):
    from agent.runtime.loop import run_agent as run_loop
    from agent.runtime.state import RunHooks

    finish_calls: list[str] = []

    def fake_prepare_run(**_kwargs):
        trace = Trace(trace_dir=str(tmp_path))
        return SimpleNamespace(
            trace=trace,
            provider=SimpleNamespace(name="fake", max_context_tokens=8000),
            model="fake",
            guard=RunGuard(max_steps=1, repair_enabled=False),
            candidates=AnswerCandidates(),
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "name": "user_request", "content": "杭州"},
            ],
            memory_run=None,
            available_tool_names=[],
            profile="",
            summary_text="",
            continuing_trip_clarification=False,
        )

    async def fake_plan_phase(**_kwargs):
        return _PlanningOutcome(None, False, set())

    def fake_select_tools(**_kwargs):
        return SimpleNamespace(tools=[], context_inputs=None)

    def fake_assemble(*_args, **_kwargs):
        return ([{"role": "system", "content": "sys"}, {"role": "user", "content": "杭州"}], [], None)

    def fake_finish(trace, messages, answer, status, **kwargs):
        finish_calls.append(status)
        trace.close()
        return {"status": status, "answer": answer or "", "messages": messages, **kwargs}

    hooks = RunHooks(
        active_tools_for_step=lambda **_kw: (False, []),
        append_repair_prompt=lambda *_a, **_kw: None,
        assemble_request_context=fake_assemble,
        budget_partial=lambda *_a, **_kw: {},
        complete_with_progress=lambda *_a, **_kw: None,
        finish=fake_finish,
        finish_repair_limit=lambda **_kw: None,
        finish_terminal_step=lambda **_kw: (None, False),
        force_partial_answer=lambda *_a, **_kw: {},
        inject_coverage=lambda *_a, **_kw: None,
        interrupted_answer=lambda _m: "",
        is_terminal=lambda _c: False,
        local_travel_cutoff=lambda **_kw: (False, False),
        maybe_replan=lambda *_a, **_kw: (None, False),
        plan_phase=fake_plan_phase,
        prepare_run=fake_prepare_run,
        run_end_fields=lambda status, step, guard, **_kw: {"status": status, "steps": step},
        run_tool_calls=lambda *_a, **_kw: [],
        select_tools=fake_select_tools,
        should_block_submit=lambda *_a, **_kw: False,
        skip_remaining_steps=lambda *_a, **_kw: None,
        skip_routes_for_fallback_geocoding=lambda *_a, **_kw: None,
        tool_envelopes=lambda _m: [],
        append_tool_turn=lambda *_a, **_kw: None,
        validate_messages=lambda _m: None,
    )
    # Trigger check_step returning kind="budget" on step 1
    hooks_check = RunGuard(max_steps=1, repair_enabled=False)
    hooks_check.check_step = lambda *_a, **_kw: {"allow": False, "kind": "budget", "message": "budget"}  # type: ignore[method-assign]
    orig_prepare = hooks.prepare_run

    def prep_with_budget_guard(**kw):
        setup = orig_prepare(**kw)
        setup.guard = hooks_check
        return setup

    hooks = hooks.__class__(**{**vars(hooks), "prepare_run": prep_with_budget_guard})
    result = asyncio.run(
        run_loop(
            "杭州",
            registry=build_test_registry(),
            repair_enabled=False,
            _hooks=hooks,
        )
    )
    assert finish_calls == ["budget_exceeded"]
    assert result["status"] == "budget_exceeded"
    assert result["run_end_fields"]["status"] == "budget_exceeded"


@pytest.mark.asyncio
async def test_force_partial_answer_normalizes_budget_and_worker_accepts_budget(tmp_path):
    trace = Trace(trace_dir=str(tmp_path / "orch"))
    guard = RunGuard(max_steps=3)

    class PartialFakeLLM:
        name = "fake"

        async def complete(self, *_args, **_kwargs):
            return LLMResponse(
                message=tool_call(
                    "p1",
                    FORCE_TOOL,
                    {
                        "answer": "杭州部分行程",
                        "request_summary": {"destination": "杭州"},
                        "days": [],
                        "transport": [],
                    },
                ),
                usage={},
                latency_ms=1,
            )

    try:
        res = await orchestrator._force_partial_answer(
            "budget",
            [
                {"role": "system", "content": "rules"},
                {"role": "user", "name": "user_request", "content": "杭州2天"},
            ],
            build_test_registry(),
            PartialFakeLLM(),
            "fake",
            [],
            trace,
            guard,
            1,
            None,
            None,
            orchestrator._ContextInputs(
                system_prompt="rules",
                profile_text="",
                summary_text="",
                initial_tools_dropped=(),
                required_tool_names=(),
            ),
        )
    finally:
        trace.close()
    assert res["status"] == "budget_exceeded"
    events = replay(res["trace_path"])
    assert any(e.get("event") == "run_end" and e.get("status") == "budget_exceeded" for e in events)

    # Worker.run_once defensively accepts legacy "budget" status from custom executors.
    service = RunService(RunDatabase(tmp_path / "jobs.sqlite3"))
    ref = service.create("legacy budget")

    async def legacy_exec(_job, _stop):
        return {"status": "budget", "answer": "partial"}

    assert await Worker(service, executor=legacy_exec).run_once()
    assert service.get(ref.run_id)["status"] == "finished"
    assert service.get(ref.run_id)["result"]["outcome_status"] == "budget"


@pytest.mark.asyncio
async def test_finish_repair_limit_and_postprocess_rejected_guard_schema_invalid(
    tmp_path, sample_itinerary
):
    bad_draft = deepcopy(sample_itinerary)
    bad_draft["days"] = "not-a-list"
    candidates = AnswerCandidates()
    cid = candidates.save("bad", bad_draft)
    repair = RepairState(max_attempts=3)
    repair.candidate_id = cid
    repair.errors = [{"code": "schema_invalid", "path": "/days"}]
    guard = RunGuard(max_steps=3)
    guard.recovery.attempts = guard.recovery.limit  # can_request() == False

    trace = Trace(trace_dir=str(tmp_path / "t1"))
    try:
        out = await orchestrator._finish_repair_limit(
            query="杭州",
            messages=[{"role": "user", "name": "user_request", "content": "杭州"}],
            candidates=candidates,
            repair=repair,
            registry=build_test_registry(),
            trace=trace,
            guard=guard,
            step=1,
            plan=None,
            memory_run=None,
            provider=SimpleNamespace(name="fake"),
        )
    finally:
        trace.close()
    assert out is None

    # Also verify _postprocess_rejected handles finalize_output/model_validate failure cleanly
    trace2 = Trace(trace_dir=str(tmp_path / "t2"))
    try:
        rejected = orchestrator._postprocess_rejected(
            deepcopy(bad_draft),
            [],
            baseline=deepcopy(sample_itinerary),
            query="杭州",
            messages=[{"role": "user", "name": "user_request", "content": "杭州"}],
            request_messages=[],
            candidates=AnswerCandidates(),
            repair=RepairState(),
            trace=trace2,
        )
    finally:
        trace2.close()
    assert rejected is True


@pytest.mark.asyncio
async def test_coverage_incomplete_does_not_exhaust_recovery_budget_during_research(
    tmp_path, fake_llm_factory, monkeypatch, sample_itinerary
):
    class MultiToolProvider:
        def specs(self):
            return [
                ToolSpec(
                    external_name=name,
                    kind="mcp",
                    namespace="mock",
                    real_name=name.split("__", 1)[1],
                    description=name,
                    parameters={"type": "object", "properties": {}, "required": []},
                    capability=cap,
                )
                for name, cap in (
                    ("mock__geo", "geo"),
                    ("mock__weather", "weather"),
                    ("mock__route", "route"),
                    ("mock__search", "search"),
                )
            ]

        async def call(self, spec, _args):
            return {"ok": True, "tool": spec.external_name, "data": {"ok": True}, "meta": {}}

    plan = TaskPlan(
        goal="杭州游",
        constraints={"destination": "杭州"},
        steps=[
            PlanStep(id="s1", goal="geo", capability="geo"),
            PlanStep(id="s2", goal="weather", capability="weather"),
            PlanStep(id="s3", goal="route", capability="route"),
            PlanStep(id="s4", goal="search", capability="search"),
        ],
    )

    async def fake_plan_phase(**_kw):
        return _PlanningOutcome(plan, True, {"geo", "weather", "route", "search"})

    monkeypatch.setattr(orchestrator, "_plan_phase", fake_plan_phase)
    registry = UnifiedRegistry([NativeToolProvider(), MultiToolProvider()])
    draft = valid_itinerary()
    llm = fake_llm_factory(
        [
            # Early submit rejected by COVERAGE_INCOMPLETE
            (tool_call("early", FORCE_TOOL, draft), None),
            # 4 research tool turns (> recovery limit of 3!)
            (tool_call("c1", "mock__geo", {}), None),
            (tool_call("c2", "mock__weather", {}), None),
            (tool_call("c3", "mock__route", {}), None),
            (tool_call("c4", "mock__search", {}), None),
            # Final submission succeeds cleanly
            (tool_call("final", FORCE_TOOL, draft), None),
        ]
    )
    out = await orchestrator.run_agent(
        "杭州游",
        registry=registry,
        llm=llm,
        max_steps=8,
        trace=Trace(trace_dir=str(tmp_path)),
    )
    assert out["status"] == "submitted"
    end = next(e for e in replay(out["trace_path"]) if e["event"] == "run_end")
    assert end.get("recovery_attempts") == 0


@pytest.mark.asyncio
async def test_budget_fallback_defers_to_final_evidence_repair_errors(tmp_path):
    draft = valid_itinerary()
    draft["request_summary"]["budget_cny"] = 100
    draft["budget_estimate"] = {
        "total_cny": 500,
        "breakdown": [{"id": "meal", "item": "餐饮估算", "amount_cny": 500}],
    }
    draft["days"] = [
        {
            "date": "2026-10-01",
            "weather": {"text": "晴", "temp_min": 18, "temp_max": 25, "source": {"kind": "knowledge"}},
            "items": [
                {"time_slot": "09:00-11:00", "title": "西湖", "kind": "attraction", "duration_min": 120, "tips": "游览。", "source": {"kind": "inference"}},
                {"time_slot": "12:00-13:00", "title": "午餐（就近自选）", "kind": "meal", "duration_min": 60, "tips": "就近用餐。", "source": {"kind": "inference"}},
                {"time_slot": "13:30-15:30", "title": "灵隐寺", "kind": "attraction", "duration_min": 120, "tips": "游览。", "source": {"kind": "inference"}},
            ],
        }
    ]
    draft["transport"] = [
        {
            "mode": "walk",
            "from_name": "西湖",
            "to_name": "灵隐寺",
            "departure_window": "11:00-12:00",
            "duration_min": 60,
            "distance_km": 4.5,
            "day_index": 0,
            "summary": "西湖步行到灵隐寺约4.5公里",
            "route_steps": [
                {
                    "time_window": "11:00-12:00",
                    "mode": "walk",
                    "from_name": "西湖",
                    "to_name": "灵隐寺",
                    "duration_min": 60,
                    "walk_min": 60,
                    "instruction": "沿灵隐路步行前往灵隐寺。",
                    "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r1"},
                }
            ],
            "alternatives": [
                {
                    "time_window": "11:00-11:20",
                    "mode": "taxi",
                    "from_name": "西湖",
                    "to_name": "灵隐寺",
                    "instruction": "雨天或步行较多时改乘出租车。",
                    "source": {"kind": "inference"},
                }
            ],
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r1"},
        }
    ]
    draft["map_places"] = [
        {"id": "p1", "name": "西湖", "geo": {"lng": 120.14, "lat": 30.24}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g1"}},
        {"id": "p2", "name": "灵隐寺", "geo": {"lng": 120.10, "lat": 30.24}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g2"}},
    ]
    draft["unconfirmed"] = []
    geo_msgs = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "g1", "type": "function", "function": {"name": "data__amap_geocode", "arguments": '{"address":"西湖","city":"杭州"}'}}],
        },
        {
            "role": "tool",
            "tool_call_id": "g1",
            "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [{"name": "西湖", "location": "120.14,30.24"}]}, ensure_ascii=False),
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "g2", "type": "function", "function": {"name": "data__amap_geocode", "arguments": '{"address":"灵隐寺","city":"杭州"}'}}],
        },
        {
            "role": "tool",
            "tool_call_id": "g2",
            "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [{"name": "灵隐寺", "location": "120.10,30.24"}]}, ensure_ascii=False),
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "r1", "type": "function", "function": {"name": "data__amap_route", "arguments": '{"origin":"120.10,30.24","destination":"120.14,30.24","mode":"walking"}'}}],
        },
        {
            "role": "tool",
            "tool_call_id": "r1",
            "content": json.dumps({"ok": True, "tool": "data__amap_route", "data": {"mode": "walking", "origin_name": "灵隐寺", "destination_name": "西湖", "routes": [{"duration_s": 3600, "distance_m": 4500}]}}, ensure_ascii=False),
        },
    ]
    query = "杭州1天，总预算100元"
    trace = Trace(trace_dir=str(tmp_path / "bf"))
    guard = RunGuard(max_steps=3)
    repair = RepairState(max_attempts=3)
    candidates = AnswerCandidates()
    submit_msg = {
        "role": "tool",
        "tool_call_id": "sub1",
        "content": json.dumps(
            {"ok": True, "tool": FORCE_TOOL, "data": {"accepted": True, "itinerary": draft}},
            ensure_ascii=False,
        ),
    }
    try:
        res, should_break = await orchestrator._finish_terminal_step(
            tool_messages=[submit_msg],
            envelopes=[json.loads(submit_msg["content"])],
            query=query,
            messages=[
                {"role": "system", "content": "rules"},
                {"role": "user", "name": "user_request", "content": query},
                *geo_msgs,
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "sub1",
                            "type": "function",
                            "function": {"name": FORCE_TOOL, "arguments": "{}"},
                        }
                    ],
                },
                submit_msg,
            ],
            registry=build_test_registry(),
            trace=trace,
            guard=guard,
            step=1,
            plan=None,
            provider=SimpleNamespace(name="fake"),
            model="fake",
            memory_run=None,
            candidates=candidates,
            repair=repair,
            repairing=False,
        )
    finally:
        trace.close()
    assert res is None and should_break is False, (
        f"res_status={res.get('status') if res else None} issues={res.get('issues') if res else None} "
        f"repair_errors={repair.errors} fallback={repair.budget_fallback is not None}"
    )
    assert repair.budget_fallback is None
    assert any(
        e.get("code") in {"route_coverage", "constraint_unverified", "constraint_exceeded", "route_fact_unverified"}
        for e in repair.errors
    ), f"unexpected repair.errors={repair.errors}"

    # Directly verify _finish_budget_repair_fallback refuses a baseline with evidence errors
    repair.budget_fallback = draft
    trace2 = Trace(trace_dir=str(tmp_path / "bf2"))
    try:
        fallback_out = orchestrator._finish_budget_repair_fallback(
            query=query,
            messages=[
                {"role": "user", "name": "user_request", "content": query},
                *geo_msgs,
            ],
            repair=repair,
            trace=trace2,
            guard=guard,
            step=2,
            plan=None,
            memory_run=None,
            render_answer=False,
        )
    finally:
        trace2.close()
    assert fallback_out is None


@pytest.mark.asyncio
async def test_direct_tool_tag_isolates_rail_feedback_and_setup_history(tmp_path):
    mem = MemoryStore(tmp_path / "mem.db")
    try:
        class DirectReg:
            def get(self, name):
                if name == "rail__get-tickets":
                    return (
                        ToolSpec(name, "native", "rail", "get-tickets", "rail", {"type": "object"}),
                        None,
                    )
                return None

            async def execute(self, name, args, **_kwargs):
                return json.dumps({"ok": True, "tool": name, "data": []})

        t_dir = Trace(trace_dir=str(tmp_path / "t1"))
        intent = detect_direct_tool_mention("@12306 2026-10-01 北京到上海")
        assert intent is not None
        out = await run_direct_tool(
            intent,
            "@12306 2026-10-01 北京到上海",
            registry=DirectReg(),
            trace=t_dir,
            session_id="s-mix",
            user_id="u1",
            memory=mem,
        )
        assert out["messages"][0]["name"] == DIRECT_TOOL_MESSAGE_NAME

        # Turn 2: regular planning turn saved in memory
        mem.save_messages(
            "s-mix",
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "name": "user_request", "content": "杭州2天怎么玩"},
                {"role": "assistant", "content": "请补充日期", "trip_clarification": True},
            ],
            batch_id="run-plan-1",
        )
        # Turn 3: another @tool turn in between
        t_dir2 = Trace(trace_dir=str(tmp_path / "t2"))
        intent2 = detect_direct_tool_mention("@12306 2026-10-02 上海到杭州")
        assert intent2 is not None
        await run_direct_tool(
            intent2,
            "@12306 2026-10-02 上海到杭州",
            registry=DirectReg(),
            trace=t_dir2,
            session_id="s-mix",
            user_id="u1",
            memory=mem,
        )

        # _rail_feedback_request_messages recovers Turn 2 + Turn 4 despite Turn 1 & Turn 3 @tool
        mem_run = _MemoryRun(mem, "s-mix", "u1", SimpleNamespace(name="fake"), "m")
        recovered = _rail_feedback_request_messages(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "name": "user_request", "content": "出发地：上海\n\n杭州2天怎么玩\n本次补充：10月2日出发"},
            ],
            mem_run,
        )
        assert len(recovered) == 2
        assert recovered[0]["content"] == "杭州2天怎么玩"
        assert recovered[1]["content"] == "10月2日出发"

        # _prepare_run ignores @tool turns for previous_query & preserves trip_clarification
        setup = _prepare_run(
            query="10月2日出发",
            registry=build_test_registry(),
            llm=SimpleNamespace(name="fake"),
            model="fake",
            model_profile=None,
            max_steps=3,
            trace=Trace(trace_dir=str(tmp_path / "t3")),
            tool_names=None,
            memory=mem,
            session_id="s-mix",
            user_id="u1",
            started_monotonic=None,
        )
        try:
            assert setup.continuing_trip_clarification is True
            assert "目的地：杭州" in setup.messages[1]["content"]
            assert "@12306" not in setup.messages[1]["content"]
            assert "北京" not in setup.messages[1]["content"]
        finally:
            setup.trace.close()
    finally:
        mem.close()


@pytest.mark.asyncio
async def test_worker_execution_context_run_end_retry_isolation_filter_and_stop_event(
    tmp_path, monkeypatch
):
    # 1. _CheckedRegistry preserves result_filter support accurately
    class NoFilterReg:
        async def execute(self, name, args, *, status_id=None):
            return "{}"

    class FilterReg:
        async def execute(self, name, args, *, status_id=None, result_filter=None):
            return "{}"

    assert _registry_supports_result_filter(_CheckedRegistry(NoFilterReg(), lambda: False)) is False
    assert _registry_supports_result_filter(_CheckedRegistry(FilterReg(), lambda: False)) is True

    # 2. execute_agent binds execution_context, emits run_end on error/stop, and isolates retry traces
    observed: dict[str, object] = {}

    class Gateway:
        async def __aexit__(self, *_):
            return None

    async def build_registry():
        return build_test_registry(), Gateway()

    with monkeypatch.context() as m:
        m.setattr("agent.integrations.setup.build_registry", build_registry)
        m.setattr(
            "agent.llm.router.build_run_provider",
            lambda *_a, **_kw: (SimpleNamespace(name="fake"), "m", "p"),
        )
        m.setattr("agent.llm.router.get_router", lambda: None)

        async def capture_run_agent(_q, **kwargs):
            observed["evidence"] = active_reusable_evidence.get()
            observed["deferred"] = active_deferred_discovery.get()
            observed["reply_to"] = active_reply_to.get()
            observed["prev"] = active_previous_itinerary.get()
            observed["started"] = kwargs.get("started_monotonic")
            raise ConnectionError("transient net error")

        m.setattr("agent.runtime.orchestrator.run_agent", capture_run_agent)
        trace_dir = tmp_path / "traces"
        job = {
            "run_id": "run-retry-1",
            "session_id": "s1",
            "user_id": "u1",
            "query": "杭州2天",
            "model_profile": "default",
            "max_steps": 3,
            "attempts": 1,
            "options": {
                "skip_memory": True,
                "reply_to": {"persona": "12306", "summary": "G1"},
                "previous_itinerary": {"request_summary": {"destination": "杭州"}},
                "reusable_evidence": {"cached": True},
            },
        }
        with pytest.raises(ConnectionError):
            await execute_agent(job, lambda: False, trace_dir=trace_dir)
        assert observed["evidence"] == {"cached": True}
        assert observed["deferred"] == {}
        assert observed["reply_to"] == {"persona": "12306", "summary": "G1"}
        assert observed["prev"] == {"request_summary": {"destination": "杭州"}}
        assert isinstance(observed["started"], float)
        attempt1_events = replay(str(trace_dir / "run-retry-1.jsonl"))
        assert attempt1_events[-1]["event"] == "run_end"
        assert attempt1_events[-1]["status"] == "failed"
        assert attempt1_events[-1]["error_code"] == "ConnectionError"

        # Attempt 2 archives attempt 1 trace and emits cancelled run_end on _CooperativeStop
        async def stop_run_agent(_q, **_kw):
            raise _CooperativeStop()

        m.setattr("agent.runtime.orchestrator.run_agent", stop_run_agent)
        job2 = {**job, "attempts": 2}
        with pytest.raises(_CooperativeStop):
            await execute_agent(job2, lambda: False, trace_dir=trace_dir)
        assert (trace_dir / "run-retry-1.attempt-1.jsonl").is_file()
        attempt2_events = replay(str(trace_dir / "run-retry-1.jsonl"))
        assert len(attempt2_events) == 1
        assert attempt2_events[0]["event"] == "run_end"
        assert attempt2_events[0]["status"] == "cancelled"

    # 3. Worker.run_forever wires stop_event into should_stop()
    service = RunService(RunDatabase(tmp_path / "stop_jobs.sqlite3"))
    service.create("stop test")
    stop_event = threading.Event()
    saw_stop = False
    started = asyncio.Event()

    async def stop_aware_exec(_job, should_stop):
        nonlocal saw_stop
        started.set()
        while not should_stop():
            await asyncio.sleep(0.01)
        saw_stop = True
        return {"status": "cancelled"}

    worker = Worker(service, executor=stop_aware_exec)
    task = asyncio.create_task(worker.run_forever(poll_s=0.02, stop_event=stop_event))
    await started.wait()
    stop_event.set()
    await asyncio.wait_for(task, timeout=2.0)
    assert saw_stop is True


def test_tool_policy_uses_plan_constraints_days():
    plan = TaskPlan(
        goal="杭州游",
        constraints={"destination": "杭州", "days": 3, "researched_tools": ["data__guide_search"]},
        steps=[PlanStep(id="s1", goal="geo", capability="geo")],
    )
    tools = [
        {"type": "function", "function": {"name": "data__amap_geocode"}},
        {"type": "function", "function": {"name": "data__guide_search"}},
        {"type": "function", "function": {"name": FORCE_TOOL}},
    ]
    local_travel, active = _active_tools_for_step(
        tools=tools,
        plan=plan,
        registry=build_test_registry(),
        provider_name="ollama",
        repairing=False,
        has_candidates=False,
        messages=[],
        query="还是按之前安排去杭州",  # no days in query string!
        local_collection_expired=False,
        local_ready=False,
    )
    assert local_travel is True
    assert [t["function"]["name"] for t in active] == [FORCE_TOOL]


@pytest.mark.asyncio
async def test_loop_preserves_non_budget_tools_after_temporary_force_tool_narrowing(
    tmp_path, sample_itinerary
):
    from agent.runtime.loop import run_agent as run_loop
    from agent.runtime.state import RunHooks

    class CustomLLM:
        name = "openai_compat"
        max_context_tokens = 8000

    seen_tools: list[list[str]] = []
    plan = TaskPlan(
        goal="杭州游",
        constraints={"destination": "杭州", "days": 2},
        steps=[PlanStep(id="r1", goal="route", capability="route", status="done")],
    )

    def fake_prepare_run(**_kw):
        return SimpleNamespace(
            trace=Trace(trace_dir=str(tmp_path)),
            provider=CustomLLM(),
            model="fake",
            guard=RunGuard(max_steps=4, repair_enabled=True),
            candidates=AnswerCandidates(),
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "name": "user_request", "content": "杭州2天"},
            ],
            memory_run=None,
            available_tool_names=["data__amap_route", FORCE_TOOL],
            profile="",
            summary_text="",
            continuing_trip_clarification=False,
        )

    async def fake_plan_phase(**_kw):
        return _PlanningOutcome(plan, True, {"route"})

    def fake_select_tools(**_kw):
        tools = [
            {"type": "function", "function": {"name": "data__amap_route"}},
            {"type": "function", "function": {"name": FORCE_TOOL}},
        ]
        return SimpleNamespace(tools=tools, context_inputs=None)

    def fake_assemble(msgs, active_tools, *_args, **_kw):
        seen_tools.append([t["function"]["name"] for t in active_tools])
        return msgs, active_tools, None

    responses = [
        # Step 1: cloud_research_complete=True narrows active_tools to [FORCE_TOOL],
        # then block_submit=True rejects and maybe_replan adds a pending step!
        LLMResponse(
            message=tool_call("s1", FORCE_TOOL, deepcopy(sample_itinerary)),
            usage={},
            latency_ms=1,
        ),
        # Step 2: cloud_research_complete=False now; data__amap_route MUST still be in tools!
        LLMResponse(message=assistant_text("完成"), usage={}, latency_ms=1),
    ]

    async def fake_complete(*_a, **_kw):
        return responses.pop(0)

    async def fake_run_tool_calls(*_a, **_kw):
        return [
            {
                "role": "tool",
                "tool_call_id": "s1",
                "content": json.dumps({"ok": False, "tool": FORCE_TOOL, "error": {"code": "COVERAGE_INCOMPLETE"}}),
            }
        ]

    async def fake_replan(current_plan, *_a, **_kw):
        return current_plan, False

    def fake_block(_plan, *_a, **_kw):
        # Flip plan step back to pending on step 1 to simulate replan/incomplete coverage
        _plan.steps[0].status = "pending"
        return True

    def fake_finish(trace, messages, answer, status, **kwargs):
        trace.close()
        return {"status": status, "answer": answer or "", "messages": messages, **kwargs}

    async def fake_finish_terminal_step(**_kw):
        return None, False

    hooks = RunHooks(
        active_tools_for_step=lambda **kw: (False, kw["tools"]),
        append_repair_prompt=lambda *_a, **_kw: None,
        assemble_request_context=fake_assemble,
        budget_partial=lambda *_a, **_kw: {},
        complete_with_progress=fake_complete,
        finish=fake_finish,
        finish_repair_limit=lambda **_kw: None,
        finish_terminal_step=fake_finish_terminal_step,
        force_partial_answer=lambda *_a, **_kw: {},
        inject_coverage=lambda *_a, **_kw: None,
        interrupted_answer=lambda _m: "",
        is_terminal=lambda calls: any(c["function"]["name"] == FORCE_TOOL for c in calls),
        local_travel_cutoff=lambda **_kw: (False, False),
        maybe_replan=fake_replan,
        plan_phase=fake_plan_phase,
        prepare_run=fake_prepare_run,
        run_end_fields=lambda status, step, guard, **_kw: {"status": status, "steps": step},
        run_tool_calls=fake_run_tool_calls,
        select_tools=fake_select_tools,
        should_block_submit=fake_block,
        skip_remaining_steps=lambda *_a, **_kw: None,
        skip_routes_for_fallback_geocoding=lambda *_a, **_kw: None,
        tool_envelopes=lambda msgs: [json.loads(m["content"]) for m in msgs],
        append_tool_turn=lambda msgs, a, t: msgs.extend([a, *t]),
        validate_messages=lambda _m: None,
    )
    await run_loop(
        "杭州2天",
        registry=build_test_registry(),
        repair_enabled=False,
        _hooks=hooks,
    )
    assert seen_tools[0] == [FORCE_TOOL]
    assert "data__amap_route" in seen_tools[1]


def test_misc_p3_diff_rest_service_updated_at_and_runner_cli(tmp_path):
    # P3-B4: build_itinerary_diff skips rest uniformly when comparing slot shifts
    prev = {
        "request_summary": {"destination": "杭州"},
        "days": [
            {
                "date": "2026-10-01",
                "items": [
                    {"title": "西湖", "kind": "attraction", "time_slot": "09:00-11:00"},
                    {"title": "灵隐寺", "kind": "attraction", "time_slot": "14:00-16:00"},
                ],
            }
        ],
    }
    curr = {
        "request_summary": {"destination": "杭州"},
        "days": [
            {
                "date": "2026-10-01",
                "items": [
                    {"title": "西湖", "kind": "attraction", "time_slot": "09:00-11:00"},
                    {"title": "午休", "kind": "rest", "time_slot": "12:00-13:00"},
                    {"title": "灵隐寺", "kind": "attraction", "time_slot": "14:30-16:30"},
                ],
            }
        ],
    }
    diff = build_itinerary_diff(prev, curr)
    assert diff is not None
    assert any("14:00-16:00 → 14:30-16:30" in item["detail"] for item in diff["items"])

    # P3-B5: update_terminal_result refreshes updated_at
    service = RunService(RunDatabase(tmp_path / "svc.sqlite3"))
    ref = service.create("杭州")
    job = service.claim_one("w1")
    assert job is not None
    service.transition(ref.run_id, expect=("running",), to_status="finished", worker_id="w1", result={"answer": "old"})
    before_ts = service.get(ref.run_id)["updated_at"]
    time.sleep(0.02)
    service.update_terminal_result(ref.run_id, {"answer": "new"})
    after_ts = service.get(ref.run_id)["updated_at"]
    assert after_ts > before_ts

    # P2-EVAL-01: parameterized _has_fixture_dependency + parser flags
    custom_fixture = {"tools": {"fixture__geo": {"data": {"lat": 31.23, "lng": 121.47}}}}
    events = [
        {"event": "tool_result", "name": "fixture__geo", "ok": True},
        {"event": "tool_call", "name": "fixture__route", "raw_arguments": '{"from_lat":31.23,"from_lng":121.47}'},
    ]
    assert eval_runner._has_fixture_dependency(events, fixture=custom_fixture) is True
    assert eval_runner._has_fixture_dependency(events) is False
    parsed = eval_runner.build_parser().parse_args(
        ["--output-dir", str(tmp_path / "traces"), "--enable-planning", "--no-repair"]
    )
    assert parsed.output_dir == str(tmp_path / "traces")
    assert parsed.enable_planning is True
    assert parsed.repair_enabled is False


@pytest.mark.parametrize("mode", ["城际铁路", "G123"])
def test_rail_revalidation_flags_chinese_and_train_code_modes_unverified(tmp_path, mode):
    from agent.web.runs import _infer_verification_status_from_itinerary

    itinerary = {
        "answer": "行程已完成：杭州 1天。",
        "request_summary": {"origin": "上海虹桥", "destination": "杭州", "travelers": 1},
        "transport": [
            {
                "mode": mode,
                "from_name": "上海虹桥",
                "to_name": "杭州东",
                "status": "verified",
                "summary": f"{mode} 前往杭州东",
                "source": {"kind": "inference"},
            }
        ],
        "transport_coverage": [],
        "days": [
            {
                "date": "2026-10-01",
                "items": [
                    {
                        "title": "西湖",
                        "kind": "activity",
                        "time_slot": "09:30-11:30",
                        "duration_min": 120,
                        "tips": "游览西湖",
                        "source": {"kind": "inference"},
                    }
                ],
            }
        ],
        "budget_estimate": {
            "total_cny": 100,
            "breakdown": [{"item": "餐饮", "amount_cny": 100, "basis": "估算"}],
        },
        "rail_revalidation": [{"changed": True}],
    }

    assert compute_verification_status(itinerary) == ("pending", "evidence_unverified")
    assert compute_verification_status(itinerary, status="submitted") == ("pending", "evidence_unverified")
    assert _infer_verification_status_from_itinerary(itinerary) == "evidence_unverified"

    trace = Trace(trace_dir=str(tmp_path / f"trace-{mode}"))
    try:
        finished = _finish(
            trace,
            [{"role": "user", "name": "user_request", "content": "杭州一日游"}],
            "行程已完成",
            "submitted",
            itinerary_raw=deepcopy(itinerary),
            issues=[],
        )
    finally:
        trace.close()
    assert finished["verification_status"] == "evidence_unverified"

    # Control: without rail_revalidation change, the same itinerary is verified.
    clean = deepcopy(itinerary)
    clean["rail_revalidation"] = []
    assert compute_verification_status(clean, status="submitted") == ("passed", "complete_verified")
