"""Targeted P1 regressions for planning/phase.py and planning/generation.py."""

from __future__ import annotations

from datetime import date

import pytest

from agent.errors import BudgetExceededError
from agent.integrations.registry import build_test_registry
from agent.llm.base import LLMProvider, LLMResponse
from agent.llm.fallback import LocalInferenceSoftTimeout
from agent.llm.gateway import BudgetExhausted
from agent.llm.ollama import OllamaOutputError
from agent.llm.openai_compat import ModelRequestTimeout
from agent.memory.store import MemoryStore
from agent.planning.generation import enforce_travel_plan_requirements, generate_plan
from agent.planning.models import TaskPlan
from agent.planning.phase import _fill_plan_slots_from_memory
from agent.runtime.orchestrator import run_agent
from agent.runtime.trace import Trace, replay


@pytest.mark.parametrize(
    "exc",
    [
        BudgetExceededError("budget"),
        BudgetExhausted("exhausted"),
        ModelRequestTimeout("timeout"),
        LocalInferenceSoftTimeout("soft"),
    ],
)
@pytest.mark.asyncio
async def test_generate_plan_reraises_budget_and_timeout_errors(exc):
    class RaisingLLM(LLMProvider):
        name = "raising"

        async def complete(self, messages, tools=None, *, model, **kwargs):
            raise exc

        def normalize_message(self, raw_message):
            return raw_message

        def estimate_cost(self, usage, model):
            return 0.0

    with pytest.raises(type(exc)):
        await generate_plan("从杭州去苏州对比两条路线", {"destination": "苏州"}, RaisingLLM(), "m")


def test_fill_plan_slots_validates_types_and_destination_match(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    try:
        store.write_facts(
            "u1",
            [
                {"category": "constraint", "content": "出发日期：预计十一左右", "source": "user_stated"},
                {"category": "constraint", "content": "天数：随便玩几天", "source": "user_stated"},
                {"category": "constraint", "content": "成都出发日期 2026-12-01，成都玩 5 天", "source": "user_stated"},
                {"category": "constraint", "content": "杭州出发日期 2026-11-21", "source": "user_stated"},
                {"category": "constraint", "content": "杭州天数 3天", "source": "user_stated"},
            ],
        )
        plan = TaskPlan(
            goal="去杭州旅游",
            constraints={"destination": "杭州", "current_date": "2026-11-01"},
            missing_slots=["start_date", "days"],
        )
        trace = Trace(trace_dir=str(tmp_path / "runs"))
        _fill_plan_slots_from_memory(plan, store, "u1", trace)
        trace.close()

        assert plan.constraints["start_date"] == "2026-11-21"
        assert date.fromisoformat(plan.constraints["start_date"]) == date(2026, 11, 21)
        assert plan.constraints["days"] == 3
        assert isinstance(plan.constraints["days"], int)
        assert plan.missing_slots == []
        # Must not crash downstream in enforce_travel_plan_requirements
        enforce_travel_plan_requirements(plan, "去杭州旅游", available_capabilities={"search", "weather"})
    finally:
        store.close()


def test_fill_plan_slots_ignores_unparseable_prose(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    try:
        store.write_facts(
            "u1",
            [
                {"category": "constraint", "content": "出发日期：未定", "source": "user_stated"},
                {"category": "constraint", "content": "天数：看心情", "source": "user_stated"},
            ],
        )
        plan = TaskPlan(goal="去杭州旅游", missing_slots=["start_date", "days"])
        trace = Trace(trace_dir=str(tmp_path / "runs"))
        _fill_plan_slots_from_memory(plan, store, "u1", trace)
        trace.close()

        assert "start_date" not in plan.constraints
        assert "days" not in plan.constraints
        assert plan.missing_slots == ["start_date", "days"]
    finally:
        store.close()


@pytest.mark.asyncio
async def test_llm_clarification_marks_trip_clarification_and_skips_memory_write(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")

    class ClarifyLLM(LLMProvider):
        name = "fake"

        async def complete(self, messages, tools=None, *, model, **kwargs):
            return LLMResponse(message={"role": "assistant", "content": "请补充出发日期。"})

        def normalize_message(self, raw_message):
            return raw_message

        def estimate_cost(self, usage, model):
            return 0.0

    try:
        trace = Trace(trace_dir=str(tmp_path / "runs"))
        res = await run_agent(
            "从南京去上海玩2天，2人预算3000元，日期还没有定，请先问我。",
            registry=build_test_registry(),
            llm=ClarifyLLM(),
            model="fake",
            trace=trace,
            memory=store,
            session_id="clarify-s1",
        )
        assert res["status"] == "finished"
        assert res["_memory_task"] is None
        assistant_msgs = [m for m in res["messages"] if m.get("role") == "assistant"]
        assert assistant_msgs[-1].get("trip_clarification") is True
    finally:
        store.close()


@pytest.mark.asyncio
async def test_clarification_ollama_output_error_emits_run_end_and_closes_trace(tmp_path):
    class FailingClarifyLLM(LLMProvider):
        name = "ollama"

        async def complete(self, messages, tools=None, *, model, **kwargs):
            raise OllamaOutputError("MODEL_CONTEXT_LIMIT")

        def normalize_message(self, raw_message):
            return raw_message

        def estimate_cost(self, usage, model):
            return 0.0

    trace = Trace(trace_dir=str(tmp_path / "runs"))
    res = await run_agent(
        "从南京去上海玩2天，日期还没定，请先问我。",
        registry=build_test_registry(),
        llm=FailingClarifyLLM(),
        model="local",
        trace=trace,
    )
    assert res["status"] == "failed"
    assert trace._fh.closed
    events = replay(res["trace_path"])
    assert events[-1]["event"] == "run_end"
    assert events[-1]["status"] == "failed"
