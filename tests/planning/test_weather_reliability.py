"""Weather research respects its bounded provider and requested date range."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from agent.config import settings
from agent.integrations.evidence import EvidenceExecutor
from agent.integrations.registry import UnifiedRegistry
from agent.planning.models import PlanStep, StepStatus, TaskPlan
from agent.planning.phase import _research_tool_timeouts
from agent.planning.research import collect_required_facts
from agent.schemas import ToolSpec


class SlowWeatherProvider:
    def __init__(self, name):
        self.name, self.calls = name, 0

    def specs(self):
        return [ToolSpec(
            external_name=self.name, kind="mcp", namespace="open_meteo",
            real_name=self.name.split("__", 1)[1], description="Weather probe",
            parameters={"type": "object", "properties": {}},
            side_effect="read", timeout_s=0.3, capability="weather",
        )]

    async def call(self, spec, args):
        self.calls += 1
        await asyncio.sleep(0.06)
        return {"ok": True, "tool": self.name, "data": {"complete": True}}


def test_configured_weather_deadline_allows_upstream_timeout_to_return_before_cancellation():
    from agent.integrations.mcp import load_server_configs

    config = next(c for c in load_server_configs() if c.alias == "open_meteo")
    registry = SimpleNamespace(get=lambda name: (SimpleNamespace(timeout_s=config.call_timeout_s), None)
                               if name == "open_meteo__weather_forecast" else None)
    timeouts = _research_tool_timeouts(registry, research_budget_s=60)
    assert 30 < timeouts["open_meteo__weather_forecast"] <= 45


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["open_meteo__weather_forecast", "open_meteo__geocoding"])
async def test_weather_response_survives_generic_deadline_within_its_own_budget(tmp_path, monkeypatch, name):
    monkeypatch.setattr(settings, "source_status_db_path", str(tmp_path / "source-status.sqlite"))
    provider = SlowWeatherProvider(name)
    registry = UnifiedRegistry([provider])
    messages = []
    execute = EvidenceExecutor(registry, messages, limit=1, timeout_s=0.02)
    execute.tool_timeouts = _research_tool_timeouts(registry, research_budget_s=1)

    result = await execute(name, {})

    assert result["ok"] is True
    assert result["data"] == {"complete": True}
    assert provider.calls == execute.count == 1
    assert len(messages) == 2
    assert json.loads(messages[-1]["content"])["ok"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("name,budget", [
    ("open_meteo__weather_forecast", 0.02),
    ("open_meteo__geocoding", 0.02),
    ("open_meteo__elevation", 1),
])
async def test_weather_override_preserves_research_and_other_tools_deadlines(tmp_path, monkeypatch, name, budget):
    monkeypatch.setattr(settings, "source_status_db_path", str(tmp_path / "source-status.sqlite"))
    provider = SlowWeatherProvider(name)
    registry = UnifiedRegistry([provider])
    execute = EvidenceExecutor(registry, [], limit=1, timeout_s=0.02)
    execute.tool_timeouts = _research_tool_timeouts(registry, research_budget_s=budget)

    result = await execute(name, {})

    assert result["ok"] is False
    assert result["error"]["code"] == "RESEARCH_TIMEOUT"
    assert provider.calls == execute.count == 1


async def collect_weather(daily, *, start="2026-11-17", end="2026-11-19"):
    plan = TaskPlan(
        goal="杭州三日天气", constraints={
            "destination": "杭州", "current_date": "2026-11-15",
            "start_date": start, "end_date": end,
        }, steps=[PlanStep(id="weather", goal="天气", capability="weather")],
    )

    class Executor:
        guard = trace = None
        registry = SimpleNamespace(get=lambda name: None)

        def __init__(self):
            self.messages = []

        async def __call__(self, name, args):
            if name == "data__amap_geocode":
                return {"ok": True, "data": [{"formatted_address": "杭州市", "location": "120.15,30.25"}]}
            assert name == "open_meteo__weather_forecast"
            assert args["start_date"] == start
            assert args["end_date"] == min(end, "2026-11-29")
            return {"ok": True, "data": {"daily": daily}}

    await collect_required_facts("杭州三日天气", plan, Executor())
    return plan


@pytest.mark.asyncio
@pytest.mark.parametrize("dates,expected", [
    (["2026-11-17", "2026-11-18", "2026-11-19"], StepStatus.done),
    (["2026-11-17", "2026-11-18"], StepStatus.skipped),
    (["2026-11-16", "2026-11-17", "2026-11-18"], StepStatus.skipped),
    (None, StepStatus.skipped),
    ("2026-11-17,2026-11-18,2026-11-19", StepStatus.skipped),
])
async def test_research_requires_every_requested_weather_date(dates, expected):
    plan = await collect_weather({
        "time": dates, "weather_code": [0, 2, 3],
        "temperature_2m_min": [8, 9, 10], "temperature_2m_max": [15, 16, 17],
    })

    assert plan.steps[0].status == expected
    if expected == StepStatus.skipped:
        assert "天气待确认" in plan.steps[0].notes


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [
    "dates_only", "null_values", "unsupported_code", "non_numeric_code",
    "nonfinite_code", "non_numeric_temp", "duplicate_date", "reversed_temperatures",
])
async def test_research_does_not_verify_invalid_weather_values(invalid):
    daily = {"time": ["2026-11-17", "2026-11-18", "2026-11-19"], "weather_code": [0, 2, 3],
             "temperature_2m_min": [8, 9, 10], "temperature_2m_max": [15, 16, 17]}
    if invalid == "dates_only":
        daily = {"time": daily["time"]}
    elif invalid == "null_values":
        daily.update(weather_code=[None] * 3, temperature_2m_min=[None] * 3, temperature_2m_max=[None] * 3)
    elif invalid in {"unsupported_code", "non_numeric_code", "nonfinite_code"}:
        daily["weather_code"][1] = {"unsupported_code": 999, "non_numeric_code": "晴", "nonfinite_code": float("inf")}[invalid]
    elif invalid == "non_numeric_temp":
        daily["temperature_2m_min"][1] = "unknown"
    elif invalid == "duplicate_date":
        daily["time"].append("2026-11-18")
    elif invalid == "reversed_temperatures":
        daily["temperature_2m_min"][1] = 20

    plan = await collect_weather(daily)

    assert plan.steps[0].status == StepStatus.skipped
    assert "天气待确认" in plan.steps[0].notes


@pytest.mark.asyncio
async def test_valid_clipped_weather_keeps_later_dates_unverified():
    plan = await collect_weather({
        "time": ["2026-11-28", "2026-11-29"], "weather_code": [2, 3],
        "temperature_2m_min": [8, 9], "temperature_2m_max": [15, 16],
    }, start="2026-11-28", end="2026-12-01")

    assert plan.steps[0].status == StepStatus.done
    assert "2026-11-30至2026-12-01天气超出预报窗口，尚未核验" in plan.steps[0].notes
