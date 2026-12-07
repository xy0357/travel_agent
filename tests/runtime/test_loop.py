"""Stage 5 Plan-then-ReAct integration contracts."""

import asyncio
import copy
import json
from collections.abc import Callable
from importlib import import_module
from statistics import mean
from typing import Any

import pytest

from agent.config import settings
from agent.integrations.registry import (
    NativeToolProvider,
    ToolProvider,
    UnifiedRegistry,
)
from agent.planning.models import PlanStep, StepStatus, TaskPlan
from agent.runtime.orchestrator import (
    _assign_plan_steps,
    _ready_plan_capabilities,
    run_agent,
)
from agent.runtime.trace import Trace, replay
from agent.schemas import ToolSpec
from tests.conftest import assistant_text, tool_call
from tests.runtime.test_loop_contract import valid_itinerary


class StubProvider:
    def __init__(
        self,
        specs: list[ToolSpec],
        handler: Callable[[ToolSpec, dict[str, Any]], Any],
    ) -> None:
        self._specs = specs
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def specs(self) -> list[ToolSpec]:
        return self._specs

    async def call(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((spec.external_name, args))
        result = self._handler(spec, args)
        if asyncio.iscoroutine(result):
            result = await result
        return {
            "ok": True,
            "tool": spec.external_name,
            "data": result,
            "meta": {},
        }


def spec(name: str, capability: str, *, required: list[str] | None = None) -> ToolSpec:
    fields = required or []
    return ToolSpec(
        external_name=name,
        kind="mcp",
        namespace=name.split("__", 1)[0],
        real_name=name.split("__", 1)[-1],
        description=name,
        parameters={
            "type": "object",
            "properties": {field: {} for field in fields},
            "required": fields,
        },
        capability=capability,
    )


def registry(*providers: ToolProvider) -> UnifiedRegistry:
    import_module("agent.tools_local.compute")
    import_module("agent.tools_local.control")
    import_module("agent.tools_local.planning")
    return UnifiedRegistry([NativeToolProvider(), *providers])


def plan_message(steps: list[dict[str, Any]]) -> dict:
    return assistant_text(
        json.dumps(
            {"goal": "完成杭州行程", "missing_slots": [], "steps": steps},
            ensure_ascii=False,
        )
    )


def calls(*items: tuple[str, str, dict[str, Any]]) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
            for call_id, name, args in items
        ],
    }


def partial_itinerary(reason: str = "天气服务暂不可用") -> dict[str, Any]:
    itinerary = copy.deepcopy(valid_itinerary())
    itinerary["answer"] = (
        "一句话概览：杭州行程已按现有信息安排。\n"
        "交通方案：优先公共交通。\n"
        "逐日安排：根据已确认信息游览。\n"
        f"提醒与未确认项：{reason}。"
    )
    itinerary["unconfirmed"] = [reason]
    return itinerary


@pytest.mark.asyncio
async def test_rule_plan_keeps_research_and_structured_delivery(tmp_path, fake_llm_factory):
    provider = StubProvider(
        [spec("test__geo", "geo"), spec("test__poi", "poi"), spec("test__search", "search")],
        lambda _tool, _args: {"note": "offline verified tool result"},
    )
    llm = fake_llm_factory([
        (calls(("g", "test__geo", {}), ("s", "test__search", {})), None),
        (calls(("p", "test__poi", {})), None),
        (tool_call("submit", "local__submit_answer", valid_itinerary()), None),
    ])
    trace = Trace(run_id="rule-plan-integration", trace_dir=str(tmp_path))
    result = await run_agent("两个人去杭州玩两天，规划旅行行程", registry=registry(provider), llm=llm, trace=trace)
    assert len(llm.calls) == 3
    assert {name for name, _args in provider.calls} == {"test__geo", "test__poi", "test__search"}
    assert result["itinerary"] is not None
    events = replay(trace.path)
    plan_event = next(event for event in events if event["event"] == "plan_created")
    assert plan_event["strategy"] == "rules"
    assert plan_event["usage"] == {}


@pytest.mark.asyncio
async def test_rule_plan_runs_with_geo_and_search_when_poi_is_not_enabled(tmp_path, fake_llm_factory):
    provider = StubProvider([spec("test__geo", "geo"), spec("test__search", "search")], lambda _tool, _args: {"note": "offline verified result"})
    llm = fake_llm_factory([
        (calls(("g", "test__geo", {}), ("s", "test__search", {})), None),
        (tool_call("submit", "local__submit_answer", valid_itinerary()), None),
    ])
    result = await run_agent("两个人去杭州玩两天，规划旅行行程", registry=registry(provider), llm=llm, trace=Trace(run_id="rule-plan-no-public-poi", trace_dir=str(tmp_path)))
    assert result["itinerary"] is not None
    assert len(llm.calls) == 2
    assert {name for name, _args in provider.calls} == {"test__geo", "test__search"}


def test_tool_names_map_to_distinct_plan_capabilities(tmp_path):
    provider = StubProvider(
        [
            spec("open_meteo__geocoding", "weather"),
            spec("open_meteo__weather_forecast", "weather"),
            spec("osm__routeDistance", "geo"),
            spec("osm__place_details", "geo"),
            spec("rednote__search_notes", "social"),
        ],
        lambda _tool, _args: {},
    )
    plan = TaskPlan(
        goal="杭州行程",
        steps=[
            PlanStep(id="s1", goal="坐标", capability="geo"),
            PlanStep(id="s2", goal="天气", capability="weather"),
            PlanStep(id="s3", goal="路线", capability="route"),
            PlanStep(id="s4", goal="地点", capability="poi"),
            PlanStep(id="s5", goal="搜索", capability="search"),
        ],
    )
    trace = Trace(trace_dir=str(tmp_path))
    try:
        assigned = _assign_plan_steps(
            calls(
                ("geo", "open_meteo__geocoding", {}),
                ("weather", "open_meteo__weather_forecast", {}),
                ("route", "osm__routeDistance", {}),
                ("poi", "osm__place_details", {}),
                ("search", "rednote__search_notes", {}),
            )["tool_calls"],
            registry(provider),
            plan,
            trace,
        )
    finally:
        trace.close()

    assert assigned == {
        "geo": "s1",
        "weather": "s2",
        "route": "s3",
        "poi": "s4",
        "search": "s5",
    }
    assert [step.status for step in plan.steps] == [
        StepStatus.running,
        StepStatus.running,
        StepStatus.running,
        StepStatus.running,
        StepStatus.running,
    ]


def test_geocoding_cannot_complete_a_weather_only_plan_step(tmp_path):
    provider = StubProvider(
        [spec("open_meteo__geocoding", "weather")],
        lambda _tool, _args: {},
    )
    plan = TaskPlan(
        goal="杭州天气",
        steps=[PlanStep(id="s1", goal="查询天气", capability="weather")],
    )
    trace = Trace(trace_dir=str(tmp_path))
    try:
        assigned = _assign_plan_steps(
            calls(("geo", "open_meteo__geocoding", {}))["tool_calls"],
            registry(provider),
            plan,
            trace,
        )
    finally:
        trace.close()

    assert assigned == {}
    assert plan.steps[0].status == StepStatus.pending


def test_local_travel_tools_follow_ready_plan_dependencies():
    plan = TaskPlan(
        goal="深圳到上海旅行",
        steps=[
            PlanStep(id="weather", goal="查询天气", capability="weather"),
            PlanStep(id="social", goal="搜索攻略", capability="search", depends_on=["weather"]),
            PlanStep(id="rail", goal="查铁路", capability="rail", depends_on=["weather"]),
            PlanStep(id="route", goal="查路线", capability="route", depends_on=["rail"]),
        ],
    )

    assert _ready_plan_capabilities(plan) == {"weather"}
    plan.mark("weather", StepStatus.done)
    assert _ready_plan_capabilities(plan) == {"search", "rail"}
    plan.mark("rail", StepStatus.done)
    assert _ready_plan_capabilities(plan) == {"search", "route"}


@pytest.mark.asyncio
async def test_plan_executes_three_dependent_calls_and_finishes_within_six_steps(
    tmp_path, fake_llm_factory
):
    provider = StubProvider(
        [
            spec("geo__locate", "geo", required=["place"]),
            spec("route__distance", "route", required=["origin", "destination"]),
            spec("weather__forecast", "weather", required=["lat", "lng"]),
        ],
        lambda tool, args: {
            "geo__locate": {"lat": 30.27, "lng": 120.15},
            "route__distance": {"duration_min": 30, "distance_km": 12},
            "weather__forecast": {"text": "晴", "temp_max": 28},
        }[tool.external_name],
    )
    itinerary = partial_itinerary("")
    itinerary["unconfirmed"] = []
    llm = fake_llm_factory(
        [
            (
                plan_message(
                    [
                        {"id": "s1", "goal": "定位西湖", "capability": "geo"},
                        {
                            "id": "s2",
                            "goal": "查询路线",
                            "capability": "route",
                            "depends_on": ["s1"],
                        },
                        {
                            "id": "s3",
                            "goal": "查询天气",
                            "capability": "weather",
                            "depends_on": ["s1"],
                        },
                    ]
                ),
                None,
            ),
            (tool_call("c1", "geo__locate", {"place": "西湖"}), None),
            (
                tool_call(
                    "c2",
                    "route__distance",
                    {"origin": "30.27,120.15", "destination": "杭州东站"},
                ),
                None,
            ),
            (
                tool_call(
                    "c3", "weather__forecast", {"lat": 30.27, "lng": 120.15}
                ),
                None,
            ),
            (tool_call("c4", "local__submit_answer", itinerary), None),
        ]
    )

    output = await run_agent(
        "2026年10月20日从杭州东站去西湖并结合天气安排",
        registry=registry(provider),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
    )

    assert output["status"] == "failed"
    assert "request_mismatch: start_date" in output["issues"]
    assert [name for name, _ in provider.calls] == [
        "geo__locate",
        "route__distance",
        "weather__forecast",
    ]
    assert provider.calls[1][1]["origin"] == "30.27,120.15"
    assert provider.calls[2][1] == {"lat": "30.27", "lng": "120.15"}
    events = replay(output["trace_path"])
    done_steps = [
        event["step_id"]
        for event in events
        if event["event"] == "plan_step_update" and event["status"] == "done"
    ]
    assert done_steps == ["s1", "s2", "s3"]
    step_counts = [event["steps"] for event in events if event["event"] == "run_end"]
    assert step_counts == [4]


@pytest.mark.asyncio
async def test_parallel_tools_finish_out_of_order_but_messages_keep_model_order(
    tmp_path, fake_llm_factory
):
    completed: list[str] = []

    async def handler(tool: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        if tool.external_name == "geo__slow":
            await asyncio.sleep(0.03)
        completed.append(tool.external_name)
        return {"value": args["value"]}

    provider = StubProvider(
        [
            spec("geo__slow", "geo", required=["value"]),
            spec("weather__fast", "weather", required=["value"]),
        ],
        handler,
    )
    llm = fake_llm_factory(
        [
            (
                plan_message(
                    [
                        {"id": "s1", "goal": "定位", "capability": "geo"},
                        {"id": "s2", "goal": "天气", "capability": "weather"},
                    ]
                ),
                None,
            ),
            (
                calls(
                    ("slow", "geo__slow", {"value": "a"}),
                    ("fast", "weather__fast", {"value": "b"}),
                ),
                None,
            ),
            (tool_call("submit", "local__submit_answer", partial_itinerary()), None),
        ]
    )

    output = await run_agent(
        "2026年10月20日杭州两日游",
        registry=registry(provider),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
    )

    assert completed == ["weather__fast", "geo__slow"]
    assert [
        message["tool_call_id"]
        for message in output["messages"]
        if message["role"] == "tool"
    ][:2] == ["slow", "fast"]


@pytest.mark.asyncio
async def test_same_batch_rednote_searches_do_not_wait_in_server_queue(
    tmp_path, fake_llm_factory
):
    active = 0
    peak = 0

    async def handler(_tool: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return {"query": args["query"]}

    provider = StubProvider([spec("rednote__search_notes", "search", required=["query"])], handler)
    llm = fake_llm_factory([
        (plan_message([{"id": "s1", "goal": "查询攻略", "capability": "search"}]), None),
        (calls(
            ("first", "rednote__search_notes", {"query": "昆明"}),
            ("second", "rednote__search_notes", {"query": "香格里拉"}),
        ), None),
        (tool_call("submit", "local__submit_answer", partial_itinerary()), None),
    ])

    output = await run_agent(
        "查询旅行攻略", registry=registry(provider), llm=llm,
        model="fake", trace=Trace(trace_dir=str(tmp_path)),
    )

    assert output["status"] == "submitted"
    assert peak == 1
    assert [name for name, _ in provider.calls] == [
        "rednote__search_notes", "rednote__search_notes",
    ]


@pytest.mark.asyncio
async def test_coverage_blocks_early_submit_and_injects_missing_goal(
    tmp_path, fake_llm_factory
):
    provider = StubProvider(
        [spec("weather__forecast", "weather", required=["city"])],
        lambda _tool, _args: {"text": "晴"},
    )
    itinerary = partial_itinerary()
    llm = fake_llm_factory(
        [
            (
                plan_message(
                    [{"id": "s1", "goal": "查询杭州天气", "capability": "weather"}]
                ),
                None,
            ),
            (tool_call("early", "local__submit_answer", itinerary), None),
            (tool_call("weather", "weather__forecast", {"city": "杭州"}), None),
            (tool_call("submit", "local__submit_answer", itinerary), None),
        ]
    )

    output = await run_agent(
        "2026年10月20日杭州天气行程",
        registry=registry(provider),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
    )

    first_tool = next(
        json.loads(message["content"])
        for message in output["messages"]
        if message.get("tool_call_id") == "early"
    )
    assert first_tool["error"]["code"] == "COVERAGE_INCOMPLETE"
    coverage = [event for event in replay(output["trace_path"]) if event["event"] == "coverage_check"]
    assert coverage[0]["uncovered"] == ["s1：查询杭州天气"]
    assert coverage[0]["injected"] is True
    assert output["status"] == "failed"
    assert "request_mismatch: start_date" in output["issues"]
    assert output["messages"][-1]["role"] == "assistant"
    assert output["messages"][-1]["content"] == output["itinerary"]["answer"]
    assert output["itinerary"]["answer"].startswith("行程草稿未通过核验：杭州")


@pytest.mark.asyncio
async def test_undated_intercity_trip_submits_explicit_partial_without_retry_loop(
    tmp_path, fake_llm_factory
):
    rail_goal = "查询深圳至黄山目标日期的铁路班次和票价"
    provider = StubProvider(
        [spec("rednote__search_notes", "search"), spec("rail__get-tickets", "rail")],
        lambda _tool, _args: {"text": "已取得攻略，日期相关数据尚未核验"},
    )
    itinerary = partial_itinerary(rail_goal + "：日期未定，班次和票价尚未核验。")
    itinerary["request_summary"]["destination"] = "黄山"
    llm = fake_llm_factory([
        (plan_message([
            {"id": "s1", "goal": "搜索黄山攻略", "capability": "search"},
            {"id": "s2", "goal": rail_goal, "capability": "rail"},
        ]), None),
        (tool_call("search", "rednote__search_notes", {"query": "黄山徒步"}), None),
        (tool_call("partial", "local__submit_answer", itinerary), None),
    ])
    output = await run_agent(
        "出发地：广东省 / 深圳市\n\n想去黄山玩3天，请规划行程，人数和日期未定。",
        registry=registry(provider), llm=llm, model="fake", trace=Trace(trace_dir=str(tmp_path)),
    )
    assert output["status"] == "submitted"
    assert set(itinerary["unconfirmed"]) <= set(output["itinerary"]["unconfirmed"])
    assert any(note.startswith("s2：日期未定") for note in output["itinerary"]["unconfirmed"])
    assert output["itinerary"]["request_summary"]["start_date"] is None
    assert len(llm.calls) == 3
    assert [name for name, _ in provider.calls] == ["rednote__search_notes"]
    assert not any(event.get("error_code") == "COVERAGE_INCOMPLETE" for event in replay(output["trace_path"]))


@pytest.mark.asyncio
async def test_duplicate_call_is_blocked_and_run_can_still_submit(
    tmp_path, fake_llm_factory, monkeypatch
):
    monkeypatch.setattr(settings, "duplicate_call_threshold", 3)
    provider = StubProvider(
        [spec("search__poi", "search", required=["query"])],
        lambda _tool, _args: {"items": ["西湖"]},
    )
    repeated = {"query": "西湖"}
    llm = fake_llm_factory(
        [
            (plan_message([]), None),
            (tool_call("c1", "search__poi", repeated), None),
            (tool_call("c2", "search__poi", repeated), None),
            (tool_call("c3", "search__poi", repeated), None),
            (tool_call("submit", "local__submit_answer", partial_itinerary()), None),
        ]
    )

    output = await run_agent(
        "杭州景点",
        registry=registry(provider),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
    )

    envelopes = [
        json.loads(message["content"])
        for message in output["messages"]
        if message["role"] == "tool"
    ]
    assert any((item.get("error") or {}).get("code") == "DUPLICATE_CALL" for item in envelopes)
    assert len(provider.calls) == 2
    assert output["status"] == "submitted"


@pytest.mark.asyncio
async def test_same_result_for_different_arguments_forces_partial_answer(
    tmp_path, fake_llm_factory, monkeypatch
):
    monkeypatch.setattr(settings, "max_replans", 0)
    monkeypatch.setattr(settings, "no_progress_rounds", 3)
    provider = StubProvider(
        [spec("search__poi", "search", required=["query"])],
        lambda _tool, _args: {"items": []},
    )
    llm = fake_llm_factory(
        [(plan_message([]), None)]
        + [
            (tool_call(f"c{index}", "search__poi", {"query": f"杭州{index}"}), None)
            for index in range(1, 5)
        ]
        + [(tool_call("submit", "local__submit_answer", partial_itinerary("检索无进展")), None)]
    )

    output = await run_agent(
        "杭州小众景点",
        registry=registry(provider),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
    )

    assert output["status"] == "loop_detected"
    events = replay(output["trace_path"])
    assert any(event.get("code") == "LOOP_DETECTED" for event in events)
    assert llm.request_options[-1]["force_tool"] == "local__submit_answer"
    assert output["itinerary"]["unconfirmed"] == ["检索无进展"]


@pytest.mark.asyncio
async def test_four_parallel_mcp_timeouts_do_not_trigger_loop_in_one_round(
    tmp_path, fake_llm_factory
):
    class FailingProvider(StubProvider):
        async def call(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
            self.calls.append((spec.external_name, args))
            raise TimeoutError("MCP_TIMEOUT")

    provider = FailingProvider(
        [spec("test__search_notes", "search", required=["query"])],
        lambda _tool, _args: {},
    )
    llm = fake_llm_factory(
        [
            (plan_message([]), None),
            (
                calls(
                    *[
                        (f"c{index}", "test__search_notes", {"query": f"问题{index}"})
                        for index in range(4)
                    ]
                ),
                None,
            ),
            (tool_call("submit", "local__submit_answer", partial_itinerary()), None),
        ]
    )

    output = await run_agent(
        "杭州景区信息",
        registry=registry(provider),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
    )

    assert output["status"] == "submitted"
    assert len(provider.calls) == 4
    assert not any(
        event.get("code") == "LOOP_DETECTED" for event in replay(output["trace_path"])
    )


@pytest.mark.asyncio
async def test_two_replans_then_limit_forces_partial_answer(
    tmp_path, fake_llm_factory, monkeypatch
):
    monkeypatch.setattr(settings, "max_replans", 2)
    class FailingProvider(StubProvider):
        async def call(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
            self.calls.append((spec.external_name, args))
            raise RuntimeError("server down")

    provider = FailingProvider(
        [spec("weather__down", "weather", required=["attempt"])],
        lambda _tool, _args: {},
    )
    one_step = [{"id": "s1", "goal": "查询天气", "capability": "weather"}]
    llm = fake_llm_factory(
        [
            (plan_message(one_step), None),
            (tool_call("c1", "weather__down", {"attempt": 1}), None),
            (plan_message(one_step), None),
            (tool_call("c2", "weather__down", {"attempt": 2}), None),
            (plan_message(one_step), None),
            (tool_call("c3", "weather__down", {"attempt": 3}), None),
            (tool_call("submit", "local__submit_answer", partial_itinerary()), None),
        ]
    )

    output = await run_agent(
        "2026年10月20日杭州天气行程",
        registry=registry(provider),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
    )

    assert output["status"] == "replan_limit"
    events = replay(output["trace_path"])
    assert [event["attempt"] for event in events if event["event"] == "replan"] == [1, 2]
    assert any(event.get("code") == "REPLAN_LIMIT" for event in events)
    assert output["plan"]["replan_count"] == 2
    assert output["itinerary"]["unconfirmed"]


@pytest.mark.asyncio
async def test_one_server_failure_keeps_other_server_result_and_finishes(
    tmp_path, fake_llm_factory
):
    class FailingProvider(StubProvider):
        async def call(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
            self.calls.append((spec.external_name, args))
            raise RuntimeError("server down")

    down = FailingProvider(
        [spec("weather__down", "weather", required=["city"])],
        lambda _tool, _args: {},
    )
    healthy = StubProvider(
        [spec("geo__healthy", "geo", required=["place"])],
        lambda _tool, _args: {"lat": 30.27, "lng": 120.15},
    )
    llm = fake_llm_factory(
        [
            (
                plan_message(
                    [
                        {"id": "s1", "goal": "定位", "capability": "geo"},
                        {"id": "s2", "goal": "天气", "capability": "weather"},
                    ]
                ),
                None,
            ),
            (
                calls(
                    ("bad", "weather__down", {"city": "杭州"}),
                    ("good", "geo__healthy", {"place": "西湖"}),
                ),
                None,
            ),
            (plan_message([]), None),
            (tool_call("submit", "local__submit_answer", partial_itinerary()), None),
        ]
    )

    output = await run_agent(
        "2026年10月20日杭州天气行程",
        registry=registry(down, healthy),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
    )

    tool_results = {
        message["tool_call_id"]: json.loads(message["content"])
        for message in output["messages"]
        if message["role"] == "tool"
    }
    assert tool_results["bad"]["error"]["code"] == "TOOL_EXCEPTION"
    assert tool_results["good"]["ok"] is True
    assert tool_results["good"]["data"]["lat"] == 30.27
    assert output["status"] == "failed"
    assert "request_mismatch: start_date" in output["issues"]


@pytest.mark.asyncio
async def test_average_main_loop_steps_stays_below_six(tmp_path, fake_llm_factory):
    observed_steps: list[int] = []

    for tool_rounds in (1, 2, 3):
        provider = StubProvider(
            [spec("search__poi", "search", required=["query"])],
            lambda _tool, args: {"query": args["query"]},
        )
        steps = [
            {
                "id": f"s{index}",
                "goal": f"检索第{index}项",
                "capability": "search",
                "depends_on": [f"s{index - 1}"] if index > 1 else [],
            }
            for index in range(1, tool_rounds + 1)
        ]
        llm = fake_llm_factory(
            [(plan_message(steps), None)]
            + [
                (
                    tool_call(
                        f"c{index}", "search__poi", {"query": f"杭州-{index}"}
                    ),
                    None,
                )
                for index in range(1, tool_rounds + 1)
            ]
            + [
                (
                    tool_call(
                        "submit", "local__submit_answer", partial_itinerary()
                    ),
                    None,
                )
            ]
        )
        trace = Trace(run_id=f"steps-{tool_rounds}", trace_dir=str(tmp_path))

        output = await run_agent(
            "杭州行程",
            registry=registry(provider),
            llm=llm,
            model="fake",
            trace=trace,
        )

        run_end = next(
            event for event in replay(output["trace_path"]) if event["event"] == "run_end"
        )
        observed_steps.append(run_end["steps"])

    assert observed_steps == [2, 3, 4]
    assert mean(observed_steps) <= 6
