"""Related domain regressions with shared imports and explicit fixtures."""

import asyncio
import json
from datetime import date, datetime
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from agent.errors import validate_messages
from agent.integrations.evidence import EvidenceExecutor
from agent.itinerary.rendering import prepare_local_itinerary
from agent.itinerary.validation import check_itinerary, normalize_planned_times
from agent.memory.inject import render_memory_context
from agent.memory.store import MemoryItem
from agent.planning.generation import (
    enforce_travel_plan_requirements,
    extract_json,
    generate_plan,
    rule_plan,
)
from agent.planning.intent import parse_intent, with_weather_sample_date
from agent.planning.models import PlanStep, StepStatus, TaskPlan
from agent.planning.phase import _defer_plan_dates, _research_tool_timeouts
from agent.planning.requests import (
    daily_sight_count_bounds,
    destination_mismatch,
    is_retry_request,
    missing_requested_places,
    requested_place_checklist,
    requested_places,
)
from agent.planning.research import (
    collect_required_facts,
    destination_anchor,
    weather_arguments,
)
from agent.runtime.guard import RunGuard
from agent.runtime.tools import _execute_tool_envelope
from agent.schemas import ToolSpec
from scripts.evaluation.evaluate_travel_prompts import CASES
from tests.conftest import assistant_text


@pytest.mark.parametrize("constraint", [
    "每天步行不超过4公里", "每日步行控制在4000米", "步行不超过4km",
    "车程不超过2小时", "排队控制在30分钟", "每天不超过3个景点",
    "花费3小时游览", "预算4公里", "不超过5000", "控制在2000",
])
def test_parse_intent_does_not_treat_nonmonetary_limits_as_budget(constraint):
    assert "budget_cny" not in parse_intent(f"从上海去杭州，{constraint}")


@pytest.mark.parametrize(("query", "budget"), [
    ("预算5000", 5000), ("预算不超过5000元", 5000),
    ("预算控制在2,000元", 2000), ("总预算：1500元", 1500),
    ("花费2000块", 2000), ("不超过3000元", 3000),
    ("控制在4000人民币", 4000), ("不超过2500RMB", 2500),
    ("每天步行不超过4公里，预算5000元", 5000),
    ("每天控制在3个景点，总花费不超过2000元", 2000),
])
def test_parse_intent_preserves_explicit_money_constraints(query, budget):
    assert parse_intent(query)["budget_cny"] == budget


def test_parse_intent_prefers_rules_for_route_and_constraints():
    slots = parse_intent(
        "周五从萧山机场到西湖怎么走，两个人，预算1,500元，公共交通优先",
        today=date(2026, 9, 23),
    )

    assert slots == {
        "current_date": "2026-09-23",
        "origin": "萧山机场",
        "destination": "西湖",
        "relative_date": "周五",
        "travelers": 2,
        "budget_cny": 1500.0,
        "preferences": ["公共交通优先"],
    }


def test_parse_intent_resolves_this_month_date_from_runtime_date():
    slots = parse_intent(
        "我要在这个月27号从南宁去昆明玩一天",
        today=date(2026, 9, 23),
    )

    assert slots["current_date"] == "2026-09-23"
    assert slots["start_date"] == "2026-09-27"


@pytest.mark.parametrize(("query", "origin", "destination", "travelers"), [
    ("从南京去上海玩2天，2名成人", "南京", "上海", 2),
    ("从上海去苏州当天往返玩1天，1名成人", "上海", "苏州", 1),
    ("2名成人从北京出发，目的地我下一条补充", "北京", None, 2),
    ("从南京出发，去上海还是杭州还没确定", "南京", None, None),
    ("确定不去上海，改去杭州", None, "杭州", None),
])
def test_live_request_does_not_send_trip_suffix_or_origin_as_destination(query, origin, destination, travelers):
    slots = parse_intent(query)
    assert slots.get("origin") == origin
    assert slots.get("destination") == destination
    assert slots.get("travelers") == travelers


@pytest.mark.parametrize(("context", "origin", "destination"), [
    ("江苏省 / 苏州市", "苏州市", "杭州"),
    ("四川省 / 广元市", "广元市", "成都"),
    ("北京市", "北京市", "桂林"),
    ("香港特别行政区 / 香港", "香港", "厦门"),
    ("台湾省 / 台北市", "台北市", "北京"),
])
def test_selected_origin_is_parsed_separately_from_destination(context, origin, destination):
    slots = parse_intent(f"出发地：{context}\n\n想去{destination}玩3天，两人，预算2000元")
    assert slots["origin"] == origin
    assert slots["destination"] == destination
    assert slots["days"] == 3
    assert slots["travelers"] == 2
    assert slots["budget_cny"] == 2000


def test_explicit_route_takes_priority_over_origin_context():
    slots = parse_intent("出发地：江苏省 / 苏州市\n\n从上海到西湖怎么走")
    assert slots["origin"] == "上海"
    assert slots["destination"] == "西湖"


@pytest.mark.parametrize("query", [
    "从周六到周日去杭州玩两天", "从10月12日到14日去杭州",
    "从周末到下周一去杭州玩两天", "从今晚到明天去杭州玩两天", "从这个周末到下周一去杭州",
])
def test_date_range_does_not_replace_selected_origin(query):
    slots = parse_intent(f"出发地：江苏省 / 苏州市\n\n{query}")
    assert slots["origin"] == "苏州市"
    assert slots["destination"] == "杭州"


def test_same_city_with_date_range_does_not_force_railway_research():
    query = "出发地：北京市\n\n从周六到周日去北京玩两天，请规划行程"
    plan = enforce_travel_plan_requirements(TaskPlan(goal=query), query, available_capabilities={"search", "rail"})
    assert {step.capability for step in plan.steps} == {"search"}


@pytest.mark.parametrize(("origin", "destination", "needs_rail"), [
    ("四川省 / 广元市", "成都", True),
    ("江苏省 / 苏州市", "杭州", True),
    ("北京市", "北京", False),
])
def test_selected_origin_preserves_intercity_research_requirement(origin, destination, needs_rail):
    query = f"出发地：{origin}\n\n想去{destination}玩3天，请帮我规划行程"
    plan = enforce_travel_plan_requirements(TaskPlan(goal=query), query, available_capabilities={"search", "rail"})
    capabilities = {step.capability for step in plan.steps}
    assert "search" in capabilities
    assert ("rail" in capabilities) is needs_rail


@pytest.mark.parametrize("destination", [
    "桂林", "成都", "北京", "三亚", "张家界", "重庆", "西安", "厦门",
    "黄山", "上海", "洛阳", "青岛", "大理", "长沙", "大同", "威海",
    "丽江", "武汉", "景德镇", "北海", "九寨沟", "广州", "泉州", "珠海",
    "恩施", "杭州", "开封", "汕头", "香格里拉", "苏州", "南京", "烟台",
])
def test_recommended_destinations_are_recognized_with_selected_origin(destination):
    slots = parse_intent(f"出发地：浙江省 / 宁波市\n\n想去{destination}玩3天")
    assert slots["origin"] == "宁波市"
    assert slots["destination"] == destination


@pytest.mark.parametrize(("query", "days", "travelers"), [
    ("杭州周末两日游，两个人", 2, 2),
    ("一个人去大理玩五天", 5, 1),
    ("成都三日游，两位大人和一个孩子", 3, 3),
])
def test_parse_common_trip_length_and_party(query, days, travelers):
    slots = parse_intent(query, today=date(2026, 10, 10))
    assert slots["days"] == days
    assert slots["travelers"] == travelers


@pytest.mark.parametrize(("query", "expected"), [
    ("明天去杭州玩两天", "2026-10-11"),
    ("后天去杭州玩两天", "2026-10-12"),
    ("本周末杭州两日游", "2026-10-10"),
    ("下周末杭州两日游", "2026-10-17"),
])
def test_relative_dates_use_runtime_calendar(query, expected):
    assert parse_intent(query, today=date(2026, 10, 10))["start_date"] == expected


@pytest.mark.parametrize(("phrase", "expected"), [
    ("这周六", "2026-10-17"),
    ("本星期六", "2026-10-17"),
    ("下周六", "2026-10-24"),
])
def test_qualified_weekday_resolves_from_current_week(phrase, expected):
    assert parse_intent(f"{phrase}出发去大理玩五天", today=date(2026, 10, 14))["start_date"] == expected


def test_this_saturday_trip_date_enables_rail_and_target_weather():
    query = (
        "出发地：广东省 / 深圳市\n\n想去大理玩5天，想看看洱海，"
        "喜欢湖畔休假和安静慢游。2人，这周六出发。"
    )
    slots = parse_intent(query, today=date(2026, 10, 14))
    plan = rule_plan(
        query,
        slots,
        {"geo", "search", "rail", "route", "weather"},
    )

    assert slots["start_date"] == "2026-10-17"
    assert plan is not None and plan.constraints["start_date"] == "2026-10-17"
    assert next(step for step in plan.steps if step.capability == "rail").status == StepStatus.pending
    assert "2026-10-17" in next(step.goal for step in plan.steps if step.capability == "weather")


def test_relative_year_and_ambiguous_dates_are_not_guessed():
    assert parse_intent("明年1月1日去杭州玩两天", today=date(2026, 10, 10))["start_date"] == "2027-01-01"
    assert "start_date" not in parse_intent("明天或者后天去杭州玩两天", today=date(2026, 10, 10))


def test_undated_trip_gets_a_random_weather_reference_date_without_changing_trip_date(monkeypatch):
    monkeypatch.setattr("random.randint", lambda low, high: high)
    query = "两个人去杭州玩三天，帮我规划行程"
    slots = parse_intent(query, today=date(2026, 10, 10))

    planned_slots = with_weather_sample_date(query, slots, {"weather", "geo"})

    assert planned_slots["weather_sample_date"] == "2026-10-17"
    assert "start_date" not in planned_slots
    assert "weather_sample_date" not in slots


def test_explicit_trip_date_clears_an_inherited_weather_reference_date():
    query = "规划杭州2026年10月26日至27日行程"
    slots = {
        "destination": "杭州",
        "start_date": "2026-10-26",
        "weather_sample_date": "2026-10-24",
    }

    planned_slots = with_weather_sample_date(query, slots, {"weather"})

    assert planned_slots["start_date"] == "2026-10-26"
    assert "weather_sample_date" not in planned_slots


def test_weather_reference_date_is_not_added_without_a_trip_or_weather_tool():
    query = "杭州天气怎么样"
    slots = parse_intent(query, today=date(2026, 10, 10))

    assert with_weather_sample_date(query, slots, {"weather"}) == slots
    assert with_weather_sample_date("规划杭州两日游", slots, {"geo"}) == slots


def test_enforce_requirements_does_not_add_weather_outside_forecast_window():
    query = "规划杭州两日游"
    plan = TaskPlan(
        goal=query,
        constraints={
            "current_date": "2026-10-10",
            "start_date": "2026-12-01",
        },
        steps=[PlanStep(id="s1", goal="攻略", capability="search")],
    )

    enforce_travel_plan_requirements(
        plan, query, available_capabilities={"search", "weather"}
    )

    assert "weather" not in {step.capability for step in plan.steps}


@pytest.mark.asyncio
async def test_common_single_city_plan_needs_no_planning_model(fake_llm_factory):
    query = "下周末两个人去杭州玩两天，喜欢散步和美食"
    slots = parse_intent(query, today=date(2026, 10, 10))
    llm = fake_llm_factory([])
    generated = await generate_plan(query, slots, llm, "fake", available_capabilities={"geo", "poi", "search", "route", "weather"})
    assert generated.strategy == "rules"
    assert llm.calls == [] and generated.usage == {}
    assert generated.plan.constraints == slots
    assert {step.capability for step in generated.plan.steps} == {"geo", "poi", "search", "route", "weather"}
    assert [step.capability for step in generated.plan.ready_steps()] == ["geo", "search"]


@pytest.mark.parametrize("query", [
    "从上海到杭州玩两天再去苏州", "杭州还是成都，三日游怎么选择", "杭州两日游后再去苏州",
    "杭州30天行程", "杭州旅游，时间还没确定", "不是杭州，改到西安玩三天",
])
def test_complex_and_ambiguous_requests_keep_model_planning(query):
    assert rule_plan(query, parse_intent(query), {"geo", "poi", "search", "route", "weather"}) is None


@pytest.mark.parametrize("city", ["杭州", "上海", "南京"])
def test_research_order_does_not_turn_a_bounded_trip_into_a_complex_route(city):
    query = (f"出发地：{city}\n\n目的地：{city}。行期：2026-11-10至2026-11-10。玩1天。1人。"
             "总预算1000元。先搜索攻略并读取正文，再参考点点和小红书，核验天气和地点。")
    plan = rule_plan(query, parse_intent(query, today=date(2026, 11, 9)), {"geo", "search", "route", "weather"})
    assert plan is not None
    assert {step.capability for step in plan.steps} == {"geo", "search", "route", "weather"}


def test_form_research_order_is_distinct_from_ordered_visits():
    header = "请按以下路线规划行程。\n出发地：上海\n最终目的地：杭州\n出发日期：2026-11-10\n结束日期：2026-11-11\n玩2天\n旅行偏好："
    query = header + "先核验资料正文，再参考点点和小红书"
    assert rule_plan(query, parse_intent(query), {"geo", "search", "rail"}) is not None
    query = header + "先游览西湖再去灵隐寺"
    assert rule_plan(query, parse_intent(query), {"geo", "search", "rail"}) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("origin", "destination"), [("上海", "杭州"), ("深圳", "香港"), ("南京", "义乌")])
async def test_explicit_form_route_uses_rules_and_keeps_rail_research(fake_llm_factory, origin, destination):
    query = (f"请按以下路线规划行程。\n出发地：{origin}\n最终目的地：{destination}\n"
             "往返安排：安排往返\n出发日期：2026-11-10\n结束日期：2026-11-10\n共2人\n总预算3000元\n"
             "旅行偏好：公共交通为主，读取攻略正文，不编造票价。")
    llm = fake_llm_factory([])
    generated = await generate_plan(query, parse_intent(query, today=date(2026, 11, 9)), llm, "fake",
                                    available_capabilities={"geo", "search", "weather", "rail", "route"})
    assert generated.strategy == "rules" and llm.calls == []
    assert generated.plan.constraints["return_to_origin"] is True
    assert {s.capability for s in generated.plan.steps} == {"geo", "search", "weather", "rail", "route"}
    assert next(s for s in generated.plan.steps if s.capability == "weather").depends_on == ["s1"]


def test_form_with_intermediate_stop_keeps_model_planning():
    query = ("请按以下路线规划行程。\n出发地：上海\n1. 中转：苏州\n最终目的地：杭州\n"
             "往返安排：安排往返\n出发日期：2026-11-10\n结束日期：2026-11-11")
    assert rule_plan(query, parse_intent(query), {"geo", "search", "rail"}) is None


def test_single_direction_form_does_not_plan_a_return_query():
    query = ("请按以下路线规划行程。\n出发地：上海\n最终目的地：杭州\n往返安排：只安排单程\n"
             "出发日期：2026-11-10\n结束日期：2026-11-10")
    plan = rule_plan(query, parse_intent(query), {"geo", "search", "rail"})
    assert plan is not None
    assert "往返" not in next(step.goal for step in plan.steps if step.capability == "rail")


def test_rule_plan_preserves_required_sources_and_does_not_guess_weather():
    query = "1月1日去杭州玩两天"
    slots = parse_intent(query, today=date(2026, 10, 10))
    slots["start_date"] = "2027-01-01"
    plan = rule_plan(query, slots, {"geo", "poi", "search", "weather"})
    assert plan is not None
    assert "weather" not in {step.capability for step in plan.steps}
    assert rule_plan(query, slots, {"geo", "poi"}) is None


def test_rule_plan_weather_waits_for_verified_coordinates():
    query = "周六去九寨沟玩3天"
    slots = parse_intent(query, today=date(2026, 10, 14))
    slots["start_date"] = "2026-10-17"
    plan = rule_plan(query, slots, {"geo", "search", "route", "weather"})

    assert plan is not None
    weather = next(step for step in plan.steps if step.capability == "weather")
    assert weather.depends_on == ["s1"]


def test_rule_plan_respects_current_tool_availability_without_public_poi():
    query = "两个人去杭州玩两天"
    plan = rule_plan(query, parse_intent(query), {"geo", "search", "route"})
    assert plan is not None
    assert {step.capability for step in plan.steps} == {"geo", "search", "route"}
    route = next(step for step in plan.steps if step.capability == "route")
    assert route.depends_on == ["s1"]
    assert "每天主要景点间必要的移动路线" in route.goal
    geo = next(step for step in plan.steps if step.capability == "geo")
    assert "最多6处" in geo.goal and "不用城市中心代替景点" in geo.goal


def test_parse_intent_recognizes_multicity_trip_destination():
    slots = parse_intent(
        "从南宁去昆明，然后去香格里拉玩三天",
        today=date(2026, 9, 24),
    )
    assert slots["origin"] == "南宁"
    assert slots["destination"] == "香格里拉"


def test_travel_plan_requirements_add_social_search_and_intercity_rail():
    plan = TaskPlan(
        goal="多城行程",
        steps=[PlanStep(id="s1", goal="查询景点", capability="poi")],
    )

    enforce_travel_plan_requirements(
        plan,
        "本月27号从南宁去昆明游玩，再去香格里拉，规划行程",
    )

    assert {step.capability for step in plan.steps} >= {"poi", "search", "rail"}


def test_task_plan_resolves_ready_steps_and_rejects_cycles():
    plan = TaskPlan(
        goal="杭州出行",
        steps=[
            PlanStep(id="s1", goal="查询坐标", capability="geo"),
            PlanStep(id="s2", goal="查询天气", capability="weather", depends_on=["s1"]),
        ],
    )

    assert [step.id for step in plan.ready_steps()] == ["s1"]
    plan.mark("s1", StepStatus.done)
    assert [step.id for step in plan.ready_steps()] == ["s2"]

    with pytest.raises(ValidationError, match="循环依赖"):
        TaskPlan(
            goal="坏计划",
            steps=[
                PlanStep(id="s1", goal="one", depends_on=["s2"]),
                PlanStep(id="s2", goal="two", depends_on=["s1"]),
            ],
        )


def test_extract_json_accepts_fenced_content():
    assert extract_json('开场\n```json\n{"goal":"杭州","steps":[]}\n```') == {
        "goal": "杭州",
        "steps": [],
    }


@pytest.mark.asyncio
async def test_generate_plan_caps_steps_and_accounts_usage(fake_llm_factory):
    raw = {
        "goal": "杭州旅行",
        "missing_slots": [],
        "steps": [
            {"id": f"s{index}", "goal": f"步骤{index}", "capability": "search"}
            for index in range(1, 9)
        ],
    }
    llm = fake_llm_factory([(assistant_text(json.dumps(raw, ensure_ascii=False)), None)])

    generated = await generate_plan("杭州怎么玩", {"destination": "杭州"}, llm, "fake")

    assert len(generated.plan.steps) == 6
    assert generated.fallback_reason is None
    assert generated.usage["prompt_tokens"] == 100
    assert llm.request_options[0]["tools"] is None
    assert llm.request_options[0]["max_tokens"] == 1_000


@pytest.mark.asyncio
async def test_generate_plan_falls_back_when_json_is_invalid(fake_llm_factory):
    llm = fake_llm_factory([(assistant_text("不是 JSON"), None)])

    generated = await generate_plan("随便走走", {}, llm, "fake")

    assert generated.plan.steps == []
    assert generated.plan.missing_slots == ["destination"]
    assert generated.fallback_reason == "INVALID_PLAN_JSON"


@pytest.mark.parametrize(("query", "capabilities", "expected"), [
    ("深圳到杭州的高铁多少钱", {"rail"}, "rail"),
    ("从北京去上海，飞机票价", {"flight"}, "flight"),
])
def test_fare_question_keeps_pricing_capability(query, capabilities, expected):
    plan = enforce_travel_plan_requirements(TaskPlan(goal=query), query, available_capabilities=capabilities)
    assert expected in {step.capability for step in plan.steps}


def test_flight_requirement_does_not_invent_unavailable_tool():
    plan = enforce_travel_plan_requirements(TaskPlan(goal="机票"), "飞机去杭州旅行", available_capabilities={"search", "rail"})
    assert "flight" not in {step.capability for step in plan.steps}


def test_full_model_plan_cannot_crowd_out_required_weather_and_search():
    query = "2026年10月29日至30日从重庆去成都玩2天，请查天气、铁路和小红书"
    plan = TaskPlan(
        goal=query,
        constraints=parse_intent(query, today=date(2026, 10, 22)),
        steps=[PlanStep(id=f"s{i}", goal="查询铁路", capability="rail") for i in (1, 2, 3, 4, 7, 8)],
    )

    enforce_travel_plan_requirements(
        plan, query, available_capabilities={"geo", "rail", "search", "weather"},
    )

    assert {"geo", "rail", "search", "weather"} <= {step.capability for step in plan.steps}
    assert len({step.id for step in plan.steps}) == len(plan.steps)
    TaskPlan.model_validate(plan.model_dump())
    count = len(plan.steps)
    enforce_travel_plan_requirements(
        plan, query, available_capabilities={"geo", "rail", "search", "weather"},
    )
    assert len(plan.steps) == count


def test_model_requested_unavailable_flight_is_deferred_without_blocking_route_stage():
    from agent.runtime.tool_policy import _local_travel_cutoff

    query = "2026年12月12日至13日从北京去西安玩2天，比较铁路和航班"
    plan = TaskPlan(
        goal=query,
        constraints={**parse_intent(query, today=date(2026, 10, 22)), "researched_tools": ["rednote__search_notes"]},
        steps=[
            PlanStep(id="flight", capability="flight", goal="查询航班报价"),
            PlanStep(id="route", capability="route", goal="核验接驳", depends_on=["flight"]),
        ],
    )
    enforce_travel_plan_requirements(plan, query, available_capabilities={"route"})

    assert plan.steps[0].status == StepStatus.deferred
    assert "未能核验" in plan.steps[0].notes
    assert "待确认" in plan.steps[0].notes
    assert plan.ready_steps() == [plan.steps[1]]
    expired, force_final = _local_travel_cutoff(
        provider_name="ollama", repairing=False, plan=plan, local_ready=False,
        elapsed_ms=1000, remaining_s=600,
    )
    assert expired and force_final


def test_available_flight_capability_is_not_deferred():
    query = "飞机去杭州旅行"
    plan = TaskPlan(goal=query, steps=[PlanStep(id="flight", capability="flight", goal="查询航班")])
    enforce_travel_plan_requirements(plan, query, available_capabilities={"flight"})
    assert plan.steps[0].status == StepStatus.pending


def test_guard_blocks_duplicate_calls_with_sorted_arguments():
    guard = RunGuard(duplicate_call_threshold=2)
    spec = ToolSpec(
        external_name="test__search",
        kind="mcp",
        namespace="test",
        real_name="search",
        description="search",
        parameters={"type": "object"},
    )

    assert guard.check_tool_call(spec, {"a": 1, "b": 2})["allow"] is True
    verdict = guard.check_tool_call(spec, {"b": 2, "a": 1})

    assert verdict["allow"] is False
    assert verdict["code"] == "DUPLICATE_CALL"


def test_guard_detects_same_result_from_different_arguments():
    guard = RunGuard(no_progress_rounds=2)
    envelope = {"ok": True, "tool": "test__search", "data": {"value": 1}}

    guard.note_results([envelope])
    guard.note_results([envelope])
    assert guard.check_no_progress()["allow"] is True
    guard.note_results([envelope])

    assert guard.check_no_progress()["code"] == "LOOP_DETECTED"


def test_parallel_identical_timeouts_count_as_one_no_progress_round():
    guard = RunGuard(no_progress_rounds=3)
    failure = {
        "ok": False,
        "tool": "rednote__search_notes",
        "error": {"code": "MCP_TIMEOUT"},
    }

    guard.note_results([failure] * 4)
    assert guard.no_progress_rounds == 0
    guard.note_results([failure] * 4)
    assert guard.no_progress_rounds == 1
    assert guard.check_no_progress()["allow"] is True
    guard.note_results([failure] * 4)
    assert guard.no_progress_rounds == 2
    guard.note_results([failure] * 4)
    assert guard.check_no_progress()["code"] == "LOOP_DETECTED"


def test_guard_limits_replans():
    guard = RunGuard(max_replans=2)

    assert guard.start_replan() == 1
    assert guard.start_replan() == 2
    assert guard.can_replan() is False
    assert guard.start_replan() == 2


class Registry:
    def __init__(self, tools):
        self.tools = tools

    def get(self, name):
        spec = self.tools.get(name)
        return (spec, None) if spec is not None else None


def test_initial_unavailable_capability_deferral_is_emitted_for_the_page():
    from agent.planning.models import PlanStep, StepStatus, TaskPlan

    plan = TaskPlan(goal="西安旅行", steps=[
        PlanStep(id="flight", capability="flight", goal="航班", status=StepStatus.deferred, notes="航班报价源未配置，待确认"),
        PlanStep(id="weather", capability="weather", goal="天气"),
    ])
    events = []
    trace = SimpleNamespace(event=lambda event, **fields: events.append({"event": event, **fields}))

    _defer_plan_dates(plan, trace)

    assert {event["step_id"] for event in events} == {"flight", "weather"}
    assert all(event["status"] == "deferred" for event in events)
    assert events[0]["detail"] == "航班报价源未配置，待确认"


def test_rednote_search_respects_slow_mcp_timeout_and_research_budget():
    registry = Registry({
        "rednote__search_notes": SimpleNamespace(timeout_s=240),
        "rednote__get_note_content": SimpleNamespace(timeout_s=240),
    })

    assert _research_tool_timeouts(registry, research_budget_s=240) == {
        "rednote__search_notes": 240,
        "rednote__get_note_content": 45,
    }


def test_rednote_research_timeouts_are_capped_by_remaining_budget():
    registry = Registry({
        "rednote__search_notes": SimpleNamespace(timeout_s=240),
        "rednote__get_note_content": SimpleNamespace(timeout_s=30),
    })

    assert _research_tool_timeouts(registry, research_budget_s=20) == {
        "rednote__search_notes": 20,
        "rednote__get_note_content": 20,
    }


def test_missing_rednote_tools_do_not_add_timeouts():
    assert _research_tool_timeouts(Registry({}), research_budget_s=240) == {}


def test_rail_research_uses_gateway_timeout_instead_of_short_generic_timeout():
    registry = Registry({"rail__get-tickets": SimpleNamespace(timeout_s=30)})
    assert _research_tool_timeouts(registry, research_budget_s=240) == {"rail__get-tickets": 30}
    assert _research_tool_timeouts(registry, research_budget_s=12) == {"rail__get-tickets": 12}


def test_model_rednote_search_uses_configured_mcp_timeout():
    spec = SimpleNamespace(timeout_s=240)

    class Registry:
        def get(self, name):
            return (spec, object()) if name == "rednote__search_notes" else None

        async def execute(self, name, args, **kwargs):
            return json.dumps({"ok": True, "tool": name, "data": {}})

    class Guard:
        timeout_s = None

        async def wait(self, operation, *, observer=None, timeout_s=None):
            self.timeout_s = timeout_s
            return await operation

    async def run():
        guard = Guard()
        envelope, _ = await _execute_tool_envelope(
            name="rednote__search_notes",
            args={},
            registry=Registry(),
            guard=guard,
            candidates=None,
            rednote_lock=asyncio.Lock(),
            run_guard=lambda *_args: None,
        )
        return guard.timeout_s, json.loads(envelope)

    timeout_s, envelope = asyncio.run(run())

    assert envelope["ok"] is True
    assert timeout_s == 240


def test_verified_duration_extends_only_flexible_plan_windows():
    payload = {"days": [{"date": "2026-10-28", "items": [
        {"title": "接驳", "time_slot": "12:00-14:00", "duration_min": 133, "source": {"kind": "tool", "tool": "data__amap_route"}},
        {"title": "休息", "time_slot": "14:00-16:00", "duration_min": 120, "source": {"kind": "inference"}},
    ]}]}
    result = normalize_planned_times(payload, fit_verified=True)
    first, second = result["days"][0]["items"]
    assert first["time_slot"] == "12:00-14:13"
    assert first["duration_min"] == 133
    assert second["time_slot"] == "14:13-16:13"
    assert payload["days"][0]["items"][0]["time_slot"] == "12:00-14:00"
    payload["days"][0]["items"][1]["fixed_time"] = True
    assert normalize_planned_times(payload, fit_verified=True)["days"] == payload["days"]


def test_claimed_train_times_are_not_extended_to_fit_a_different_duration():
    payload = {"days": [{"date": "2026-10-28", "items": [
        {"title": "返程", "time_slot": "12:00-14:00", "duration_min": 133,
         "source": {"kind": "tool", "tool": "rail__get-tickets"}},
        {"title": "休息", "time_slot": "14:00-16:00", "duration_min": 120,
         "source": {"kind": "inference"}},
    ]}]}

    assert normalize_planned_times(payload, fit_verified=True)["days"] == payload["days"]


def test_local_budget_recalculates_sum_without_reducing_prices(sample_itinerary):
    sample_itinerary["budget_estimate"] = {"total_cny": 5800, "breakdown": [{"item": "铁路", "amount_cny": 800}, {"item": "住宿", "amount_cny": 6000}]}
    result = prepare_local_itinerary(sample_itinerary)
    assert result["budget_estimate"]["total_cny"] == 6800
    assert [row["amount_cny"] for row in result["budget_estimate"]["breakdown"]] == [800, 6000]


@pytest.mark.parametrize("case,query", CASES)
def test_original_date_ranges_produce_mandatory_plan(case, query):
    slots = parse_intent(query, today=date(2026, 10, 20))
    assert slots["days"] == {"shanghai": 2, "hangzhou": 3, "xian": 4}[case]
    assert slots["end_date"]
    plan = enforce_travel_plan_requirements(TaskPlan(goal=query, constraints=slots), query, available_capabilities={"geo", "weather", "rail", "search"})
    assert {step.capability for step in plan.steps} >= {"geo", "weather", "rail", "search"}


def test_weather_uses_verified_anchor_and_clips_range():
    slots = {"current_date": "2026-10-20", "start_date": "2026-11-02", "end_date": "2026-11-05"}
    anchor = {"name": "西安", "geo": {"lat": 34.3, "lng": 108.9}, "coordinate_system": "WGS84"}
    args, note = weather_arguments(slots, anchor)
    assert args["latitude"] == 34.3
    assert args["longitude"] == 108.9
    assert args["end_date"] == "2026-11-03"
    assert "2026-11-04" in note and "2026-11-05" in note
    assert destination_anchor([{"name": "北京", "formatted_address": "北京市", "location": "116.4,39.9"}], "西安") is None


def test_destination_anchor_accepts_open_meteo_city_coordinates_as_wgs84():
    anchor = destination_anchor({"results": [{
        "name": "成都", "latitude": 30.5728, "longitude": 104.0668,
        "country_code": "CN", "admin1": "四川省",
    }]}, "成都")

    assert anchor == {
        "name": "成都",
        "geo": {"lng": 104.0668, "lat": 30.5728},
        "coordinate_system": "WGS84",
    }


@pytest.mark.asyncio
async def test_required_queries_retry_empty_default_rail_windows_and_report_failures():
    query = CASES[0][1]
    plan = enforce_travel_plan_requirements(TaskPlan(goal=query, constraints=parse_intent(query, today=date(2026, 10, 20))), query, available_capabilities={"geo", "weather", "rail", "search"})

    class Executor:
        guard = trace = None
        registry = SimpleNamespace(get=lambda name: None)
        def __init__(self):
            self.calls = []
            self.messages = []
            self.messages = []

        async def __call__(self, name, args):
            self.calls.append((name, args))
            if name == "data__amap_geocode":
                return {"ok": True, "data": [{"name": "上海市", "formatted_address": "上海市", "location": "121.47,31.23"}]}
            if name == "open_meteo__weather_forecast":
                return {"ok": True, "data": {"daily": {"time": ["2026-10-24", "2026-10-25"],
                        "weather_code": [0, 2], "temperature_2m_min": [18, 17], "temperature_2m_max": [26, 25]}}}
            if name.startswith("rail__"):
                return {"ok": True, "data": {"trains": []}}
            return {"ok": False, "error": {"code": "LOGIN_REQUIRED"}}

    execute = Executor()
    await collect_required_facts(query, plan, execute)
    names = [name for name, _ in execute.calls]
    assert names.count("rail__get-tickets") == 4
    assert names.count("open_meteo__weather_forecast") == 1
    assert names.count("rednote__search_notes") == 0
    rail_args = [args for name, args in execute.calls if name == "rail__get-tickets"]
    assert [args["limitedNum"] for args in rail_args] == [12] * 4
    assert [args["earliestStartTime"] for args in rail_args] == [6, 0, 18, 0]
    assert [args["latestStartTime"] for args in rail_args] == [12, 24, 24, 24]
    assert set(plan.constraints["researched_tools"]) == {"rail__get-tickets", "open_meteo__weather_forecast"}
    assert any("未自动搜索或读取小红书" in note for note in plan.constraints["research_notes"])
    assert not any(step.status.value == "pending" for step in plan.steps)


@pytest.mark.asyncio
@pytest.mark.parametrize("same_day", [False, True])
async def test_structured_single_trip_prechecks_dated_segments_without_return(same_day):
    end = "2026-10-25" if same_day else "2026-10-28"
    query = (
        "请按以下路线规划行程。\n出发地：上海市\n1. 中转：苏州\n"
        "2. 停留：南京\n最终目的地：杭州\n往返安排：只安排单程\n"
        f"出发日期：2026-10-25\n结束日期：{end}\n旅行偏好：优先高铁，不走北京"
    )
    slots = parse_intent(query, today=date(2026, 10, 24))
    assert (slots["origin"], slots["destination"], slots["return_to_origin"]) == ("上海市", "杭州", False)
    assert slots["route_stops"] == [{"name": "苏州", "kind": "中转"}, {"name": "南京", "kind": "停留"}]
    plan = TaskPlan(goal=query, constraints=slots, steps=[PlanStep(id="rail", goal="查车次", capability="rail")])

    class Executor:
        guard = trace = None
        registry = SimpleNamespace(get=lambda name: None)

        def __init__(self):
            self.messages = []

        async def __call__(self, name, args):
            if name == "rail__get-tickets":
                calls.append(args)
                return {"ok": True, "data": [{
                    "start_train_code": "G1", "start_date": args["date"],
                    "from_station": args["fromStation"], "to_station": args["toStation"],
                }]}
            return {"ok": False}

    calls = []
    await collect_required_facts(query, plan, Executor())
    expected = [("上海市", "苏州", "2026-10-25")]
    if same_day:
        expected.extend([("苏州", "南京", "2026-10-25"), ("南京", "杭州", "2026-10-25")])
    assert [(args["fromStation"], args["toStation"], args["date"]) for args in calls] == expected
    assert ("rail__get-tickets" in plan.constraints.get("researched_tools", [])) is same_day


@pytest.mark.asyncio
@pytest.mark.parametrize("morning_hit", [True, False])
async def test_same_day_transfer_intermediate_rail_uses_morning_window(morning_hit):
    query = "2026-10-25至2026-10-25，从上海出发经苏州中转去南京一日游，往返高铁二等座。"
    slots = parse_intent(query, today=date(2026, 10, 24))
    plan = TaskPlan(goal=query, constraints=slots, steps=[PlanStep(id="rail", goal="查车次", capability="rail")])
    calls = []

    class Executor:
        guard = trace = None
        registry = SimpleNamespace(get=lambda name: None)

        def __init__(self):
            self.messages = []

        async def __call__(self, name, args):
            if name == "rail__get-tickets":
                calls.append(args)
                is_transfer = (args["fromStation"], args["toStation"]) == ("苏州", "南京")
                if is_transfer and not morning_hit and (args["earliestStartTime"], args["latestStartTime"]) != (0, 24):
                    return {"ok": True, "data": []}
                return {
                    "ok": True,
                    "data": [{
                        "start_train_code": "G1",
                        "start_date": args["date"],
                        "from_station": args["fromStation"],
                        "to_station": args["toStation"],
                    }],
                }
            return {"ok": False}

    await collect_required_facts(query, plan, Executor())
    transfer_calls = [c for c in calls if (c["fromStation"], c["toStation"]) == ("苏州", "南京")]
    assert (transfer_calls[0]["earliestStartTime"], transfer_calls[0]["latestStartTime"]) == (6, 14)
    if morning_hit:
        assert len(transfer_calls) == 1
    else:
        assert [(c["earliestStartTime"], c["latestStartTime"]) for c in transfer_calls] == [(6, 14), (0, 24)]


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"ok": True, "data": "[]"}, False),
        ({"ok": True, "data": {"trains": []}}, False),
        ({"ok": True, "data": "not-json"}, False),
        ({"ok": False, "data": [{"train_no": "G1"}]}, False),
        ({"ok": True, "data": '[{"train_no":"G1"}]'}, True),
        ({"ok": True, "data": {"trains": [{"train_no": "G1"}]}}, True),
    ],
)
def test_rail_research_requires_actual_candidates(result, expected):
    from agent.planning.research import _rail_result_has_candidates

    assert _rail_result_has_candidates(result) is expected


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"start_date": "2026-11-21", "from_station": "上海", "to_station": "杭州"}, True),
        ({"start_date": "2026-11-20", "from_station": "上海", "to_station": "杭州"}, False),
        ({"start_date": "2026-11-21", "from_station": "杭州", "to_station": "上海"}, False),
        ({"start_date": "2026-11-21", "from_station": "南京", "to_station": "杭州"}, False),
    ],
)
def test_rail_research_rejects_wrong_date_station_or_direction(row, expected):
    from agent.planning.research import _rail_result_has_candidates

    args = {"date": "2026-11-21", "fromStation": "上海", "toStation": "杭州"}
    assert _rail_result_has_candidates({"ok": True, "data": [row]}, args) is expected


@pytest.mark.asyncio
async def test_weather_uses_open_meteo_geocoding_when_amap_city_lookup_fails():
    query = "2026年10月29日至30日，从重庆去成都玩2天，请核验天气。"
    slots = parse_intent(query, today=date(2026, 10, 22))
    plan = enforce_travel_plan_requirements(
        TaskPlan(goal=query, constraints=slots), query,
        available_capabilities={"geo", "weather", "rail", "search"},
    )

    class Executor:
        guard = trace = None
        registry = SimpleNamespace(get=lambda name: object() if name == "open_meteo__geocoding" else None)

        def __init__(self):
            self.calls = []
            self.messages = []

        async def __call__(self, name, args):
            self.calls.append((name, args))
            if name == "data__amap_geocode":
                return {"ok": False, "error": {"code": "PROVIDER_ERROR"}}
            if name == "open_meteo__geocoding":
                return {"ok": True, "data": {"results": [{
                    "name": "成都", "latitude": 30.5728, "longitude": 104.0668,
                    "country_code": "CN",
                }]}}
            if name == "open_meteo__weather_forecast":
                return {"ok": True, "data": {"daily": {"time": ["2026-10-29", "2026-10-30"],
                        "weather_code": [2, 3], "temperature_2m_min": [16, 15], "temperature_2m_max": [23, 22]}}}
            if name == "rednote__search_notes":
                return {"ok": False, "error": {"code": "LOGIN_REQUIRED"}}
            return {"ok": True, "data": {"trains": [{"train_no": "G1"}]}}

    execute = Executor()
    await collect_required_facts(query, plan, execute)

    geocoding = next(args for name, args in execute.calls if name == "open_meteo__geocoding")
    weather = next(args for name, args in execute.calls if name == "open_meteo__weather_forecast")
    assert geocoding == {"name": "成都", "count": 5, "language": "zh", "countryCode": "CN"}
    assert (weather["latitude"], weather["longitude"]) == (30.5728, 104.0668)
    assert weather["start_date"] == "2026-10-29" and weather["end_date"] == "2026-10-30"
    assert next(step for step in plan.steps if step.capability == "weather").status.value == "done"
    assert any("地图点位仍待高德核验" in note for note in plan.constraints["research_notes"])


@pytest.mark.asyncio
async def test_rail_query_defers_dates_beyond_current_sales_window():
    query = "2026年12月12日至13日，从北京去西安玩2天，查询铁路往返。"
    slots = parse_intent(query, today=date(2026, 10, 22))
    plan = enforce_travel_plan_requirements(
        TaskPlan(goal=query, constraints=slots),
        query,
        available_capabilities={"geo", "weather", "rail", "search"},
    )

    class Executor:
        guard = trace = None
        registry = SimpleNamespace(get=lambda name: None)

        def __init__(self):
            self.calls = []
            self.messages = []

        async def __call__(self, name, args):
            self.calls.append((name, args))
            if name == "data__amap_geocode":
                return {"ok": True, "data": [{"name": "西安市", "formatted_address": "西安市", "location": "108.9,34.3"}]}
            if name == "rednote__search_notes":
                return {"ok": False, "error": {"code": "LOGIN_REQUIRED"}}
            return {"ok": True, "data": {"daily": {"time": []}}}

    execute = Executor()
    await collect_required_facts(query, plan, execute)

    assert not any(name == "rail__get-tickets" for name, _ in execute.calls)
    rail_step = next(step for step in plan.steps if step.capability == "rail")
    assert rail_step.status.value == "deferred"
    assert rail_step.attempts == 0
    assert "2026-12-12" in rail_step.notes
    assert "2026-12-13" in rail_step.notes
    assert "超出当前铁路可查窗口" in rail_step.notes
    assert "rail__get-tickets" not in plan.constraints.get("researched_tools", [])


@pytest.mark.asyncio
async def test_rail_query_checks_available_direction_and_defers_return(monkeypatch):
    query = "2026年11月5日至6日，从北京去西安玩2天，查询铁路往返。"

    class PinnedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 10, 22, 12, 0, tzinfo=tz)

    # Pin "today": with a live clock the 14-day rail window slides past the
    # return date and this scenario stops describing a deferred return leg.
    monkeypatch.setattr("agent.planning.research.datetime", PinnedDatetime)
    slots = parse_intent(query, today=date(2026, 10, 22))
    plan = enforce_travel_plan_requirements(
        TaskPlan(goal=query, constraints=slots),
        query,
        available_capabilities={"geo", "weather", "rail", "search"},
    )

    class Executor:
        guard = trace = None
        registry = SimpleNamespace(get=lambda name: None)

        def __init__(self):
            self.calls = []
            self.messages = []

        async def __call__(self, name, args):
            self.calls.append((name, args))
            if name == "data__amap_geocode":
                return {"ok": True, "data": [{"name": "西安市", "formatted_address": "西安市", "location": "108.9,34.3"}]}
            if name == "rail__get-tickets":
                return {"ok": True, "data": [{
                    "train_no": "G1", "start_date": args["date"],
                    "from_station": args["fromStation"], "to_station": args["toStation"],
                }]}
            if name == "rednote__search_notes":
                return {"ok": False, "error": {"code": "LOGIN_REQUIRED"}}
            return {"ok": True, "data": {"daily": {"time": ["2026-11-05"]}}}

    execute = Executor()
    await collect_required_facts(query, plan, execute)

    rail_calls = [args for name, args in execute.calls if name == "rail__get-tickets"]
    assert [args["date"] for args in rail_calls] == ["2026-11-05"]
    rail_step = next(step for step in plan.steps if step.capability == "rail")
    assert rail_step.status.value == "skipped"
    assert "2026-11-06" in rail_step.notes
    assert "尚未查询" in rail_step.notes


@pytest.mark.asyncio
async def test_research_timeout_preserves_atomic_tool_messages():
    class Registry:
        def get(self, name):
            return True

        async def execute(self, *args, **kwargs):
            await asyncio.Event().wait()

    messages = [{"role": "system", "content": "旅行助手"}, {"role": "user", "content": "查询天气"}]
    result = await EvidenceExecutor(Registry(), messages, timeout_s=.01)("weather__forecast", {})
    assert result["error"]["code"] == "RESEARCH_TIMEOUT"
    assert json.loads(messages[-1]["content"])["ok"] is False
    validate_messages(messages)

@pytest.mark.asyncio
async def test_social_timeout_override_does_not_relax_other_sources():
    class Registry:
        def get(self, name):
            return True

        async def execute(self, *args, **kwargs):
            await asyncio.sleep(.03)
            return json.dumps({"ok": True, "data": []})

    execute = EvidenceExecutor(Registry(), [], timeout_s=.005)
    execute.tool_timeouts = {"rednote__search_notes": .5}
    assert (await execute("rednote__search_notes", {}))["ok"]
    assert (await execute("weather__forecast", {}))["error"]["code"] == "RESEARCH_TIMEOUT"


@pytest.mark.asyncio
async def test_raw_text_search_artifact_is_restored_without_requiring_json(monkeypatch):
    from agent.integrations.evidence import restore_envelope
    from agent.integrations.notes import select_detail_cards

    text = "标题: 上海游玩\n作者: 合成样本\n内容: 提前预约。\n点赞: 1\n评论: 0\n链接: https://www.xiaohongshu.com/explore/fixture?xsec_token=fixture\n---"  # public-scan: synthetic-fixture

    async def read(*args, **kwargs):
        return {"content": text, "has_more": False}

    monkeypatch.setattr("agent.tools_local.planning.read_artifact", read)
    restored = await restore_envelope({"ok": True, "meta": {"raw_ref": "artifact://artifacts/fixture.txt"}})
    assert restored["ok"]
    assert select_detail_cards(restored["data"], destination="上海")[0]["title"] == "上海游玩"


@pytest.mark.parametrize(("title", "missing"), [
    ("北山街（孤山路入口）", ["孤山"]),
    ("孤山路", ["孤山"]),
    ("孤山路入口", ["孤山"]),
    ("孤山公园", []),
    ("孤山游览", []),
])
def test_explicit_wish_requires_the_place_instead_of_a_similar_road(title, missing):
    itinerary = {"days": [{"items": [{"title": "西湖"}, {"title": title}]}]}
    assert missing_requested_places("想去西湖和孤山，不爬山", itinerary) == missing


@pytest.mark.parametrize(("query", "title"), [
    ("想去熊猫基地", "成都大熊猫繁育研究基地"),
    ("想去人民公园", "成都人民公园"),
    ("想去城墙", "西安城墙"),
    ("想去大雁塔", "大雁塔"),
    ("想去兵马俑", "秦始皇兵马俑博物馆"),
    ("想去西湖", "西湖风景名胜区"),
])
def test_official_full_name_satisfies_the_short_wish(query, title):
    itinerary = {"days": [{"items": [{"title": title}]}]}
    assert missing_requested_places(query, itinerary) == []


def test_two_short_wishes_are_both_covered_by_official_names():
    itinerary = {"days": [{"items": [
        {"title": "成都大熊猫繁育研究基地"},
        {"title": "成都人民公园"},
    ]}]}
    assert missing_requested_places("想去熊猫基地和人民公园", itinerary) == []


@pytest.mark.parametrize(("query", "title", "still_missing"), [
    ("想去熊猫基地", "熊猫基地入口", "熊猫基地"),
    ("想去孤山", "孤山路口", "孤山"),
    ("想去西湖", "西湖大道", "西湖"),
    ("想去西湖", "西湖文化广场", "西湖"),
    ("想去孤山", "孤山酒店", "孤山"),
    ("想去孤山", "孤山宾馆", "孤山"),
    ("想去大雁塔", "大雁塔北广场", "大雁塔"),
    ("想去豫园", "豫园商城", "豫园"),
    ("想去西湖", "西湖景区入口", "西湖"),
    ("想去孤山", "不去孤山", "孤山"),
    ("想去孤山", "孤山不去", "孤山"),
    ("想去孤山", "孤山（本次不安排）", "孤山"),
    ("想去孤山", "孤山仅远眺", "孤山"),
])
def test_entrance_road_facility_and_negation_never_satisfy_a_place_wish(query, title, still_missing):
    itinerary = {"days": [{"items": [{"title": title}]}]}
    assert still_missing in missing_requested_places(query, itinerary)


@pytest.mark.parametrize("query", [
    "不想去孤山", "想去西湖或者孤山", "想看日落和夜景", "想去杭州玩2天",
])
def test_ambiguous_wishes_and_themes_do_not_become_required_places(query):
    assert missing_requested_places(query, {"days": []}) == []


def test_wishes_require_activities_instead_of_tips_or_unused_map_points():
    itinerary = {
        "days": [{"items": [{"title": "休息", "kind": "rest", "tips": "之后去孤山"}]}],
        "map_places": [{"name": "孤山", "geo": {"lng": 120, "lat": 30}}],
    }
    assert missing_requested_places("想去孤山", itinerary) == ["孤山"]


def test_parent_scenic_area_can_be_covered_by_a_named_child_activity():
    itinerary = {"days": [{"items": [{"title": "花港观鱼（西湖）"}]}]}
    assert missing_requested_places("想去西湖", itinerary) == []


@pytest.mark.parametrize(("query", "expected"), [
    ("请按前面说的苏州当天往返，安排拙政园和平江路，查天气", ["拙政园", "平江路"]),
    ("请按刚才的日期和预算，安排西湖、孤山，查询天气", ["西湖", "孤山"]),
    ("想去大雁塔、城墙", ["大雁塔", "城墙"]),
    ("想去苏州逛园林，我从上海出发", []),
    ("想看历史文化，目的地我下一条补充", []),
    ("安排接驳和住宿，预算3000元", []),
    ("想去西湖或者孤山", []),
    ("不想去孤山", []),
    ("每天只安排2至3个景点", []),
])
def test_requested_places_covers_imperative_lists_and_rejects_themes(query, expected):
    assert requested_places(query) == expected


@pytest.mark.parametrize(("summary", "expected"), [
    ("游览偏好：外滩和豫园。", ["外滩", "豫园"]),
    ("游览偏好：西湖、断桥。", ["西湖", "断桥"]),
])
def test_multiturn_structured_sight_preferences_are_parsed_as_places(summary, expected):
    assert requested_places(summary) == expected
    assert "偏好：" not in "、".join(requested_places(summary))
    assert requested_place_checklist(summary).startswith(
        "【提交前需求清单】用户明确点名的景点：" + "、".join(expected)
    )

    itinerary = {"days": [{"items": [{"title": name} for name in expected]}]}
    assert missing_requested_places(summary, itinerary) == []


def test_checklist_names_each_sight_and_forbids_silent_omission():
    checklist = requested_place_checklist("安排拙政园和平江路，查天气")
    assert "拙政园、平江路" in checklist
    assert "活动标题必须包含景点名本身" in checklist
    assert "“拙政园·小景点名”" in checklist
    assert "道路、入口、山门、酒店、广场、商场" in checklist
    assert "未安排：景点名（原因）" in checklist
    assert "禁止静默省略" in checklist


def test_checklist_falls_back_to_the_previous_turn_only_when_it_is_supplied():
    previous = "从南京去上海玩2天，2人，想去外滩和豫园，日期还没有定。"
    assert "外滩、豫园" in requested_place_checklist("按前面说的目的地安排，查天气", previous)
    # The caller decides whether a turn refers back; without it the new turn
    # alone carries no named sight, so no checklist is emitted.
    assert requested_place_checklist("按前面说的目的地安排，查天气") == ""


def test_checklist_is_injected_into_the_system_message_only_when_sights_exist():
    from types import SimpleNamespace

    from agent.runtime.setup import _prepare_run
    from agent.runtime.trace import Trace

    registry = SimpleNamespace(names=[])
    setup = _prepare_run(
        query="安排拙政园和平江路，查天气", registry=registry, llm=SimpleNamespace(),
        model="stub", model_profile=None, max_steps=5, trace=Trace(), tool_names=[],
        memory=None, session_id=None, user_id="u", started_monotonic=None,
    )
    assert "【提交前需求清单】" in setup.messages[0]["content"]
    assert "拙政园、平江路" in setup.messages[0]["content"]
    assert setup.messages[1] == {"role": "user", "name": "user_request", "content": "安排拙政园和平江路，查天气"}

    quiet = _prepare_run(
        query="从南京去上海2天", registry=registry, llm=SimpleNamespace(),
        model="stub", model_profile=None, max_steps=5, trace=Trace(), tool_names=[],
        memory=None, session_id=None, user_id="u", started_monotonic=None,
    )
    assert "【提交前需求清单】" not in quiet.messages[0]["content"]


def test_search_prioritizes_requested_sights_over_dates_and_party_slots():
    from agent.planning.requests import compact_search_keywords

    query = "2026年10月24日至25日，从南京去上海玩2天，2名成人，总预算3000元。想去外滩和豫园，公共交通为主。"
    assert compact_search_keywords(query, query=query, destination="上海") == "上海 外滩"


@pytest.mark.parametrize("text", ["重试", "请重试一次。", "再试一次", "重新生成", "出发地：广东省 / 深圳市\n\n重试"])
def test_bare_retry_is_recognized_without_treating_origin_as_destination(text):
    assert is_retry_request(text)


@pytest.mark.parametrize("text", ["重试，改去厦门", "想去厦门玩3天", "继续介绍重庆", ""])
def test_retry_with_new_requirements_is_not_replaced(text):
    assert not is_retry_request(text)


def test_destination_guard_uses_request_after_origin_header():
    query = "出发地：广东省 / 深圳市\n\n想去厦门玩3天"
    assert destination_mismatch(query, "重庆市")
    assert destination_mismatch(query, "深圳市")
    assert destination_mismatch(query, "福建省厦门市") is None
    assert destination_mismatch("请推荐一个地方", "重庆市") is None
    assert destination_mismatch("从杭州东站去西湖并结合天气安排", "杭州") is None


def test_explicit_destination_filters_other_trip_constraints_and_summary():
    def fact(content, category):
        return MemoryItem("test", content, category, "user_stated", 1.0, None, None, "2026-10-12")

    items = [fact("本次目的地重庆，玩3天", "constraint"), fact("居住深圳", "profile"), fact("喜欢海边步行", "preference")]
    summary = {"goal": "从深圳出发去重庆3天", "constraints": {"目的地": "重庆"}}
    profile, recap = render_memory_context(items, summary, budget_chars=1_200, query="出发地：广东省 / 深圳市\n\n想去厦门玩3天")
    assert "重庆" not in profile
    assert "深圳" in profile and "海边步行" in profile
    assert recap == ""
    _, same_recap = render_memory_context(items, summary, budget_chars=1_200, query="调整成四天")
    assert "重庆" in same_recap


def test_parenthetical_hiking_restriction_does_not_negate_a_visit():
    itinerary = {"days": [{"items": [{"title": "孤山游览（不爬山）"}]}]}
    assert missing_requested_places("想去孤山", itinerary) == []


@pytest.mark.parametrize(("query", "expected"), [
    ("不要安排孤山", []),
    ("取消参观兵马俑", []),
    ("避免游览孤山", []),
    ("别再安排孤山", []),
    ("不想去孤山", []),
    ("不要安排参观孤山以及游览西湖", []),
    ("不要安排孤山，安排西湖", ["西湖"]),
    ("避免游览孤山，但是安排西湖", ["西湖"]),
    ("不爬山，安排孤山", ["孤山"]),
    ("安排拙政园以及平江路", ["拙政园", "平江路"]),
    ("安排西湖以及参观孤山", ["西湖", "孤山"]),
    ("安排西湖并游览孤山", ["西湖", "孤山"]),
])
def test_requested_places_respects_negation_scope_and_complete_lists(query, expected):
    assert requested_places(query) == expected


def test_cancelled_sight_is_not_injected_as_a_required_visit():
    assert requested_place_checklist("取消参观兵马俑") == ""
    assert missing_requested_places("不要安排孤山，安排西湖", {
        "days": [{"items": [{"title": "西湖游览"}]}],
    }) == []


def test_latest_cancellation_is_not_resurrected_by_a_reference_to_previous_turn():
    checklist = requested_place_checklist(
        "按前面说的安排，但不要安排孤山", "想去西湖和孤山",
    )
    assert "用户明确点名的景点：西湖。" in checklist
    assert "西湖、孤山" not in checklist
    assert requested_places("想去西湖和孤山，取消参观孤山") == ["西湖"]


def test_suzhou_repair_with_a_meal_keeps_the_required_named_sight():
    itinerary = {"days": [{"items": [
        {"title": "拙政园游览", "kind": "activity"},
        {"title": "平江路漫步与午餐", "kind": "activity"},
    ]}]}
    assert missing_requested_places("安排拙政园以及平江路", itinerary) == []


def _sight_count_itinerary(days):
    return {
        "answer": "按每天景点数量安排。",
        "request_summary": {"destination": "上海"},
        "days": [
            {
                "date": f"2026-10-{25 + day_index}",
                "items": [
                    {
                        "time_slot": f"{9 + item_index:02d}:00-{10 + item_index:02d}:00",
                        "title": title,
                        "kind": kind,
                        "source": {"kind": "inference"},
                    }
                    for item_index, (title, kind) in enumerate(day)
                ],
            }
            for day_index, day in enumerate(days)
        ],
    }


def _daily_sight_count_errors(itinerary, query):
    return [
        error for error in check_itinerary(itinerary, query=query)["field_errors"]
        if error.get("code") == "daily_sight_count"
    ]


def test_daily_sight_count_counts_unique_activities_and_ignores_non_sights():
    itinerary = _sight_count_itinerary([[
        ("西湖游览", "attraction"),
        ("西湖游览", "attraction"),
        ("孤山游览", "attraction"),
        ("午餐", "meal"),
        ("休息", "rest"),
        ("乘车接驳", "transport"),
    ]])

    assert _daily_sight_count_errors(itinerary, "每天只安排2至3个景点") == []


def test_daily_sight_minimum_cannot_be_met_with_meals_rest_or_transport():
    itinerary = _sight_count_itinerary([[
        ("午餐", "meal"),
        ("休息", "rest"),
        ("乘车接驳", "transport"),
        ("抵达上海虹桥站", "arrival"),
    ]])

    errors = _daily_sight_count_errors(itinerary, "每天至少1个景点")

    assert len(errors) == 1
    assert errors[0]["path"] == "/days/0/items"
    assert errors[0]["actual"] == 0
    assert "增加" in errors[0]["message"]


def test_daily_sight_count_is_checked_independently_for_each_day():
    itinerary = _sight_count_itinerary([
        [("西湖游览", "attraction"), ("孤山游览", "attraction")],
        [("西湖游览", "attraction")],
    ])

    errors = _daily_sight_count_errors(itinerary, "每天安排2个景点")

    assert len(errors) == 1
    assert errors[0]["path"] == "/days/1/items"
    assert errors[0]["actual"] == 1
    assert errors[0]["expected"] == {"min": 2, "max": 2}


@pytest.mark.parametrize(("query", "titles", "expected_bounds", "expected_count"), [
    ("每天至少3个景点", [("西湖游览", "attraction")], {"min": 3, "max": None}, 1),
    ("每天只安排2至3个景点", [("西湖游览", "attraction")], {"min": 2, "max": 3}, 1),
])
def test_daily_sight_count_errors_identify_the_exact_day_and_repair_direction(
    query, titles, expected_bounds, expected_count,
):
    itinerary = _sight_count_itinerary([titles])

    errors = _daily_sight_count_errors(itinerary, query)

    assert len(errors) == 1
    error = errors[0]
    assert error["path"] == "/days/0/items"
    assert error["actual"] == expected_count
    assert error["expected"] == expected_bounds
    if expected_bounds["min"] is not None and expected_count < expected_bounds["min"]:
        assert "增加" in error["message"]
    else:
        assert "删减" in error["message"]
    assert all(word in error["message"] for word in ("景点", "餐饮", "休息", "交通", "重复地点"))


@pytest.mark.parametrize("query", [
    "安排2至3个景点即可，不限制每天数量",
    "从上海去杭州玩2天，想去西湖和孤山",
])
def test_non_daily_or_non_numeric_sight_requests_keep_existing_validation(query):
    itinerary = _sight_count_itinerary([[
        ("西湖游览", "attraction"),
        ("孤山游览", "attraction"),
    ]])

    assert _daily_sight_count_errors(itinerary, query) == []


@pytest.mark.parametrize(("query", "expected"), [
    ("每天至少两个景点", (2, None)),
    ("每天安排两到三个景点", (2, 3)),
    ("每天两个景点", (2, 2)),
    ("每日最多三处景点", (None, 3)),
    ("每天至少十二个景点", (12, None)),
    ("每天只安排2至3个景点", (2, 3)),
])
def test_daily_sight_count_bounds_support_chinese_numbers(query, expected):
    assert daily_sight_count_bounds(query) == expected


@pytest.mark.parametrize("query", [
    "不要每天安排2个景点",
    "不要求每天安排两个景点",
    "不应每天安排2个景点",
    "无须每天安排2个景点",
    "每天不要安排2个景点",
])
def test_daily_sight_count_bounds_ignore_explicitly_negated_requirements(query):
    assert daily_sight_count_bounds(query) is None


def test_daily_sight_count_bounds_uses_a_later_positive_requirement_after_a_negation():
    assert daily_sight_count_bounds("不要每天安排2个景点，但每天至少3个景点") == (3, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("origin,destination", [("南京", "上海"), ("上海", "杭州"), ("上海", "苏州")])
async def test_single_destination_round_trip_skips_planning_model(fake_llm_factory, origin, destination):
    query = (f"2026年11月14日至15日，从{origin}去{destination}玩2天，2名成人，含往返铁路。"
             "先核验逐日天气、铁路票价及攻略，能读正文则读取。")
    llm = fake_llm_factory([])
    generated = await generate_plan(query, parse_intent(query, today=date(2026, 11, 14)), llm, "fake",
                                    available_capabilities={"geo", "search", "rail", "weather", "route"})
    assert generated.strategy == "rules" and not llm.calls
    assert {step.capability for step in generated.plan.steps} == {"geo", "search", "rail", "weather", "route"}
    assert generated.plan.constraints["origin"] == origin
    assert generated.plan.constraints["destination"] == destination


@pytest.mark.parametrize("city", ["绍兴", "湖州", "嘉兴"])
def test_direct_rule_plan_does_not_drop_another_domestic_city(city):
    query = f"从上海去杭州玩2天，第一天去{city}，第二天回杭州，含往返铁路。"
    assert rule_plan(query, parse_intent(query), {"geo", "search", "rail"}) is None


@pytest.mark.asyncio
async def test_rail_research_uses_directional_windows_and_reuses_unchanged_direction_cache():
    turn1_query = "2026-10-24至2026-10-25，从上海去杭州玩2天，含往返高铁。"
    follow_return_query = f"{turn1_query}\n本次补充：返程改早一点"
    follow_out_query = f"{turn1_query}\n本次补充：去程改下午出发"

    def _rail_payload(date_str: str, code: str, fs: str, ts: str, dep: str, arr: str) -> dict:
        return {
            "ok": True,
            "tool": "rail__get-tickets",
            "data": [{
                "start_train_code": code,
                "start_date": date_str,
                "from_station": fs,
                "to_station": ts,
                "start_time": dep,
                "arrive_time": arr,
                "prices": [{"seat_name": "二等座", "num": "有", "price": 73.0}],
            }],
        }

    cached_out_msgs = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "cached_out_1",
                "type": "function",
                "function": {
                    "name": "rail__get-tickets",
                    "arguments": json.dumps({
                        "date": "2026-10-24",
                        "fromStation": "上海",
                        "toStation": "杭州",
                        "limitedNum": 12,
                        "format": "json",
                        "trainFilterFlags": "GD",
                        "sortFlag": "duration",
                        "earliestStartTime": 6,
                        "latestStartTime": 12,
                    }, ensure_ascii=False),
                },
            }],
        },
        {
            "role": "tool",
            "tool_call_id": "cached_out_1",
            "content": json.dumps(_rail_payload("2026-10-24", "G7301", "上海虹桥", "杭州东", "08:10", "08:58"), ensure_ascii=False),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "cached_ret_1",
                "type": "function",
                "function": {
                    "name": "rail__get-tickets",
                    "arguments": json.dumps({
                        "date": "2026-10-25",
                        "fromStation": "杭州",
                        "toStation": "上海",
                        "limitedNum": 12,
                        "format": "json",
                        "trainFilterFlags": "GD",
                        "sortFlag": "duration",
                        "earliestStartTime": 18,
                        "latestStartTime": 24,
                    }, ensure_ascii=False),
                },
            }],
        },
        {
            "role": "tool",
            "tool_call_id": "cached_ret_1",
            "content": json.dumps(_rail_payload("2026-10-25", "G7320", "杭州东", "上海虹桥", "19:00", "19:48"), ensure_ascii=False),
        },
    ]

    class Executor:
        guard = trace = None
        registry = SimpleNamespace(get=lambda name: None)

        def __init__(self, messages):
            self.calls = []
            self.messages = list(messages)

        async def __call__(self, name, args):
            self.calls.append((name, dict(args)))
            if name == "rail__get-tickets":
                dep = "15:00" if args["fromStation"] == "杭州" else "14:00"
                return _rail_payload(args["date"], "G7399", args["fromStation"], args["toStation"], dep, "16:00")
            return {"ok": False}

    # Case 1: Only return preference changed -> skips cached outbound (6, 12) and queries return (14, 17).
    slots_ret = parse_intent(follow_return_query, today=date(2026, 10, 20))
    plan_ret = TaskPlan(goal=follow_return_query, constraints=slots_ret, steps=[PlanStep(id="rail", goal="查车次", capability="rail")])
    exec_ret = Executor(cached_out_msgs)
    await collect_required_facts(follow_return_query, plan_ret, exec_ret)
    rail_calls_ret = [args for name, args in exec_ret.calls if name == "rail__get-tickets"]
    assert len(rail_calls_ret) == 1
    assert (rail_calls_ret[0]["fromStation"], rail_calls_ret[0]["toStation"]) == ("杭州", "上海")
    assert (rail_calls_ret[0]["earliestStartTime"], rail_calls_ret[0]["latestStartTime"]) == (14, 17)

    # Case 2: Only outbound preference changed -> skips cached return (18, 24) and queries outbound (12, 18).
    slots_out = parse_intent(follow_out_query, today=date(2026, 10, 20))
    plan_out = TaskPlan(goal=follow_out_query, constraints=slots_out, steps=[PlanStep(id="rail", goal="查车次", capability="rail")])
    exec_out = Executor(cached_out_msgs)
    await collect_required_facts(follow_out_query, plan_out, exec_out)
    rail_calls_out = [args for name, args in exec_out.calls if name == "rail__get-tickets"]
    assert len(rail_calls_out) == 1
    assert (rail_calls_out[0]["fromStation"], rail_calls_out[0]["toStation"]) == ("上海", "杭州")
    assert (rail_calls_out[0]["earliestStartTime"], rail_calls_out[0]["latestStartTime"]) == (12, 18)


def test_self_drive_mode_skips_rail_and_sets_driving_transport_mode():
    from agent.planning.intent import is_self_drive_request

    q_drive = "周末从上海自驾去莫干山玩2天，2人"
    assert is_self_drive_request(q_drive) is True
    slots_drive = parse_intent(q_drive, today=date(2026, 10, 20))
    assert slots_drive.get("transport_mode") == "driving"

    assert is_self_drive_request("不要自驾，坐高铁去苏州") is False
    slots_rail = parse_intent("从上海去苏州玩2天", today=date(2026, 10, 20))
    assert "transport_mode" not in slots_rail

    plan = enforce_travel_plan_requirements(
        TaskPlan(goal=q_drive, constraints=slots_drive, steps=[]),
        q_drive,
        available_capabilities={"geo", "search", "rail", "route", "weather"},
    )
    caps = {step.capability for step in plan.steps}
    assert plan.constraints.get("transport_mode") == "driving"
    assert "rail" not in caps
    assert "route" in caps


def test_overseas_destination_skips_domestic_rail_and_prefers_flight():
    from agent.planning.intent import is_overseas_destination

    assert is_overseas_destination("东京") is True
    assert is_overseas_destination("日本京都") is True
    assert is_overseas_destination("曼谷") is True
    assert is_overseas_destination("巴黎") is True
    assert is_overseas_destination("苏州") is False
    assert is_overseas_destination("香港") is False
    assert is_overseas_destination("澳门") is False

    slots_jp = parse_intent("从上海去东京玩5天", today=date(2026, 10, 20))
    assert slots_jp.get("destination") == "东京"
    assert slots_jp.get("overseas") is True

    slots_hz = parse_intent("从上海去杭州玩2天", today=date(2026, 10, 20))
    assert "overseas" not in slots_hz

    jp_plan = enforce_travel_plan_requirements(
        TaskPlan(goal="从上海去东京玩5天", constraints=slots_jp, steps=[]),
        "从上海去东京玩5天",
        available_capabilities={"geo", "search", "rail", "flight", "route", "weather"},
    )
    jp_caps = {step.capability for step in jp_plan.steps}
    assert "rail" not in jp_caps
    assert "flight" in jp_caps

    hz_plan = enforce_travel_plan_requirements(
        TaskPlan(goal="从上海去杭州玩2天", constraints=slots_hz, steps=[]),
        "从上海去杭州玩2天",
        available_capabilities={"geo", "search", "rail", "flight", "route", "weather"},
    )
    hz_caps = {step.capability for step in hz_plan.steps}
    assert "rail" in hz_caps
    assert "flight" not in hz_caps

    slots_th = parse_intent("从上海去曼谷玩4天", today=date(2026, 10, 20))
    th_plan = rule_plan("从上海去曼谷玩4天", slots_th, {"geo", "poi", "search", "rail", "flight", "route"})
    assert th_plan is not None
    assert th_plan.constraints.get("overseas") is True
    assert "rail" not in {step.capability for step in th_plan.steps}
    assert "flight" in {step.capability for step in th_plan.steps}


def test_ambiguous_or_greeting_query_detection():
    from agent.planning.intent import is_ambiguous_or_greeting_query

    for ambiguous in (
        "1",
        "111",
        "...",
        "出发地：广东省 / 深圳市\n\n1",
        "@本地模型 1",
        "测试",
        "test!",
        "a",
    ):
        assert is_ambiguous_or_greeting_query(ambiguous) is True, ambiguous

    for real_query in (
        "1+1",
        "1+1等于几",
        "hello",
        "杭州2天",
        "明天北京天气",
        "从上海到杭州高铁",
        "想出去玩两天",
    ):
        assert is_ambiguous_or_greeting_query(real_query) is False, real_query


@pytest.mark.asyncio
async def test_bare_digit_turns_ask_clarification_without_llm_or_city_hallucination(fake_llm_factory, tmp_path):
    from agent.integrations.registry import UnifiedRegistry
    from agent.memory.store import MemoryStore
    from agent.runtime.orchestrator import run_agent
    from agent.runtime.trace import Trace

    for query in ("1", "出发地：广东省 / 深圳市\n\n1"):
        llm = fake_llm_factory([])
        trace = Trace(run_id="t_ambig", trace_dir=tmp_path)
        result = await run_agent(
            query,
            registry=UnifiedRegistry([]),
            llm=llm,
            model="fake",
            trace=trace,
        )
        assert llm.calls == []
        assert result["status"] == "finished"
        assert "杭州" not in result["answer"]
        assert "深圳" not in result["answer"]
        assert any(m.get("trip_clarification") is True for m in result["messages"] if m.get("role") == "assistant")

    # Follow-up "1" on a second turn after clarification also stays clean without calling LLM or hallucinating.
    store = MemoryStore(tmp_path / "memory.db")
    store.ensure_session("ambig_sess", "local-user")
    store.save_messages("ambig_sess", [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "1"},
        {"role": "assistant", "content": "我还没有识别到你想去的目的地或具体问题。", "trip_clarification": True},
    ])
    llm2 = fake_llm_factory([])
    trace2 = Trace(run_id="t_ambig_2", trace_dir=tmp_path)
    result2 = await run_agent(
        "1",
        registry=UnifiedRegistry([]),
        llm=llm2,
        model="fake",
        memory=store,
        session_id="ambig_sess",
        trace=trace2,
    )
    assert llm2.calls == []
    assert result2["status"] == "finished"
    assert "杭州" not in result2["answer"]
    assert "深圳" not in result2["answer"]



