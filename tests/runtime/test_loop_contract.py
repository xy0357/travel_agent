"""Related domain regressions with shared imports and explicit fixtures."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.errors import BudgetExceededError, MessageSequenceError, validate_messages
from agent.integrations.registry import build_test_registry
from agent.llm.gateway import BudgetExhausted
from agent.planning.models import PlanStep, StepStatus, TaskPlan
from agent.runtime import orchestrator
from agent.runtime.guard import RunGuard
from agent.runtime.orchestrator import (
    RAIL_REPAIR_GUIDANCE,
    SYSTEM_PROMPT,
    _budget_evidence_projection,
    _budget_partial,
    _required_travel_research_tools,
    _run_tool_calls,
    _should_block_submit,
    run_agent,
)
from agent.runtime.trace import Trace, mask, replay
from agent.web import projection as web_projection
from scripts.maintenance import check_refactor_consistency as contracts
from scripts.maintenance.check_refactor_consistency import compare_exports, trace_events
from tests.conftest import assistant_text, tool_call


def legacy_budget_values(estimate):
    return {"total_cny": estimate["total_cny"], "breakdown": [
        {"item": row["item"], "amount_cny": row["amount_cny"]} for row in estimate["breakdown"]]}


@pytest.mark.asyncio
async def test_wrong_destination_submit_is_rejected_before_corrected_result(tmp_path, fake_llm_factory):
    wrong = {**valid_itinerary(), "request_summary": {"destination": "重庆"}, "answer": "重庆方案"}
    correct = {**valid_itinerary(), "request_summary": {"destination": "厦门"}, "answer": "厦门方案"}
    llm = fake_llm_factory([(tool_call("wrong-city", "local__submit_answer", wrong), None), (tool_call("right-city", "local__submit_answer", correct), None)])
    result = await run_agent(
        "出发地：广东省 / 深圳市\n\n想去厦门玩3天",
        registry=build_test_registry(), llm=llm, model="fake",
        trace=Trace(trace_dir=str(tmp_path)), enable_planning=False,
    )
    assert result["status"] == "submitted"
    assert result["itinerary"]["request_summary"]["destination"] == "厦门"
    assert len(llm.calls) == 2
    events = replay(result["trace_path"])
    assert any(item.get("error_code") == "DESTINATION_MISMATCH" for item in events)


@pytest.mark.asyncio
@pytest.mark.parametrize("planning", [False, True])
@pytest.mark.parametrize("error_type", [BudgetExhausted, BudgetExceededError])
async def test_budget_exhausted_ends_without_invented_itinerary(tmp_path, planning, error_type):
    class ExhaustedLLM:
        async def complete(self, *args, **kwargs):
            raise error_type("test budget exhausted")

    output = await run_agent(
        "杭州两日游", registry=build_test_registry(), llm=ExhaustedLLM(),
        model="fake", trace=Trace(trace_dir=str(tmp_path)), enable_planning=planning,
    )
    assert output["status"] == "budget_exceeded"
    assert output["itinerary"] is None
    assert "预算" in output["answer"]
    assert any(event["event"] == "run_end" and event["status"] == "budget_exceeded"
               for event in replay(output["trace_path"]))


def valid_itinerary() -> dict:
    return {
        "answer": "杭州两日游",
        "request_summary": {"destination": "杭州"},
        "transport": [],
        "days": [],
        "unconfirmed": [],
        "follow_up_questions": [],
    }


@pytest.mark.asyncio
async def test_postmap_time_growth_is_repaired_without_another_model_call(sample_itinerary, tmp_path, fake_llm_factory, monkeypatch):
    from copy import deepcopy

    initial = deepcopy(sample_itinerary)
    initial["transport"] = []
    initial["request_summary"].pop("origin")
    initial["days"][0]["items"] = [
        {"title": "固定活动", "kind": "activity", "time_slot": "08:00-19:00", "duration_min": 660,
         "fixed_time": True, "tips": "按原定时段参加活动，结束后就近游览。", "source": {"kind": "inference"}},
        {"title": "可选夜景", "kind": "activity", "time_slot": "19:00-20:00", "duration_min": 60,
         "fixed_time": False, "tips": "可选游览，按当天体力安排停留。", "source": {"kind": "inference"}},
    ]

    mapped_fixed = []

    async def mapped(payload, *_args, **_kwargs):
        result = deepcopy(payload)
        mapped_fixed.append(deepcopy(result["days"][0]["items"][0]))
        result["days"][0]["items"][1].update(time_slot="19:00-21:00", duration_min=120)
        return result

    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", mapped)
    monkeypatch.setattr(orchestrator, "finalize_output", lambda raw, messages, **kwargs: (deepcopy(raw), []))
    llm = fake_llm_factory([(tool_call("initial", "local__submit_answer", initial), None)])
    result = await run_agent("杭州", registry=build_test_registry(), llm=llm, model="fake",
                             trace=Trace(trace_dir=str(tmp_path)), enable_planning=False)
    assert result["status"] == "submitted" and len(llm.calls) == 1
    assert result["itinerary"]["days"][0]["items"][0] == mapped_fixed[0]
    assert result["itinerary"]["days"][0]["items"][1]["duration_min"] == 60
    assert any(e.get("code") == "POST_MAP_DAY_LIMIT_REPAIRED" for e in replay(result["trace_path"]))


@pytest.mark.asyncio
@pytest.mark.parametrize("rail_query_ok", [False, True])
async def test_submission_defers_overnight_rail_only_after_failed_query(
    tmp_path, sample_itinerary, rail_query_ok
):
    from agent.itinerary.rendering import prepare_local_itinerary

    payload = sample_itinerary
    payload.pop("answer")
    source = {"kind": "tool", "tool": "rail__get-tickets"}
    payload["transport"].append({
        "mode": "rail", "from_name": "深圳站", "to_name": "杭州东站",
        "summary": "跨日铁路", "duration_min": 3540, "source": source,
    })
    payload["days"][0]["items"].insert(0, {
        "title": "抵达杭州", "kind": "transport", "time_slot": "06:00-08:00",
        "duration_min": 3540, "source": source,
    })
    payload["days"][0]["items"][1]["duration_min"] = 180
    evidence = [{"role": "tool", "content": json.dumps({
        "tool": "rail__get-tickets", "ok": rail_query_ok,
    })}]
    tool_messages = await _run_tool_calls(
        tool_call("submit", "local__submit_answer", payload)["tool_calls"],
        build_test_registry(), Trace(trace_dir=str(tmp_path)), 1, RunGuard(),
        prepare_itinerary=prepare_local_itinerary, messages=evidence,
    )
    data = json.loads(tool_messages[0]["content"])["data"]

    if rail_query_ok:
        assert not data["accepted"]
        assert any(error["code"] == "duration_exceeds_window" for error in data["field_errors"])
        return
    assert data["accepted"]
    itinerary = data["itinerary"]
    leg = itinerary["transport"][-1]
    assert leg["source"]["kind"] == "inference" and leg["duration_min"] is None
    assert [item["title"] for item in itinerary["days"][0]["items"]] == ["西湖"]
    assert itinerary["days"][0]["items"][0]["duration_min"] == 120
    assert any("抵达日期待确认" in note for note in itinerary["unconfirmed"])


@pytest.mark.asyncio
@pytest.mark.parametrize("revision", [False, True])
async def test_submission_defers_daily_minimum_to_final_validation(
    tmp_path, sample_itinerary, revision,
):
    from agent.itinerary.repairs import AnswerCandidates
    from agent.itinerary.validation import check_itinerary

    query = "杭州一日游，每天安排2至3个景点。"
    candidates = AnswerCandidates()
    candidates.payloads["draft"] = sample_itinerary
    if revision:
        name = "local__revise_answer"
        args = {"candidate_id": "draft", "changes": [{
            "path": "/days/0/items/0/tips", "value": "午间保留休息时间。",
        }]}
    else:
        name, args = "local__submit_answer", sample_itinerary
    messages = await _run_tool_calls(
        tool_call("submit", name, args)["tool_calls"],
        build_test_registry(), Trace(trace_dir=str(tmp_path)), 1, RunGuard(),
        query=query, candidates=candidates,
    )
    data = json.loads(messages[0]["content"])["data"]

    assert data["accepted"] is True
    checked = check_itinerary(data["itinerary"], query=query)
    assert checked["valid"] is False
    assert any(error["code"] == "daily_sight_count" for error in checked["field_errors"])


def test_deferred_minimum_accepts_advisory_daily_maximum(sample_itinerary):
    from copy import deepcopy

    from agent.itinerary.validation import check_itinerary

    item = sample_itinerary["days"][0]["items"][0]
    second = deepcopy(item)
    second.update(title="孤山", time_slot="14:00-16:00")
    sample_itinerary["days"][0]["items"].append(second)
    checked = check_itinerary(
        sample_itinerary, query="杭州一日游，每天安排1个景点。",
        defer_minimum_sights=True,
    )
    assert checked["valid"]
    assert not any(error["code"] == "daily_sight_count" for error in checked["field_errors"])


@pytest.mark.asyncio
async def test_duplicate_feedback_retains_daily_minimum_after_submission(tmp_path, sample_itinerary):
    from copy import deepcopy

    first = deepcopy(sample_itinerary["days"][0])
    first["date"] = "2026-10-01"
    first["items"] = first["items"][:1]
    first["items"][0].update(title="豫园游览", kind="activity", time_slot="09:00-10:00", duration_min=60)
    extra = deepcopy(first["items"][0])
    extra.update(title="外滩游览", time_slot="11:00-12:00")
    first["items"].append(extra)
    second = deepcopy(first)
    second["date"] = "2026-10-02"
    second["items"][1]["title"] = "南京路步行街漫步"
    payload = {**deepcopy(sample_itinerary), "days": [first, second]}
    payload["request_summary"].update(destination="上海", start_date="2026-10-01", end_date="2026-10-02")
    messages = await _run_tool_calls(
        tool_call("submit", "local__submit_answer", payload)["tool_calls"],
        build_test_registry(), Trace(trace_dir=str(tmp_path)), 1, RunGuard(),
        query="上海两天，每天只安排2至3个景点。",
    )
    envelope = json.loads(messages[0]["content"])
    assert "data" in envelope, envelope.get("error")
    data = envelope["data"]
    duplicates = [error for error in data["field_errors"] if error["code"] == "duplicate_activity"]

    assert data["accepted"] is False
    assert len(duplicates) == 1
    assert duplicates[0]["suggested_changes"][0]["value"]["kind"] != "rest"
    assert not any(error["code"] == "daily_sight_count" for error in data["field_errors"])


@pytest.mark.asyncio
@pytest.mark.parametrize("query,preferences,accepted", [
    ("杭州两天，想去孤山，每天至少1个景点。", [], True),
    ("杭州两天，每天至少1个景点。", ["孤山"], False),
])
async def test_submit_requested_repeat_uses_original_query(
    tmp_path, sample_itinerary, query, preferences, accepted,
):
    from copy import deepcopy

    from agent.planning.requests import active_request_query

    first = sample_itinerary["days"][0]
    first["items"][0]["title"] = "孤山"
    second = deepcopy(first)
    second["date"] = "2026-10-02"
    sample_itinerary["days"].append(second)
    sample_itinerary["request_summary"]["preferences"] = preferences
    sample_itinerary["budget_estimate"] = {
        "total_cny": 200,
        "breakdown": [{"item": "两人餐饮与市内交通参考", "amount_cny": 200}],
    }
    original = deepcopy(sample_itinerary)
    messages = await _run_tool_calls(
        tool_call("submit", "local__submit_answer", sample_itinerary)["tool_calls"],
        build_test_registry(), Trace(trace_dir=str(tmp_path)), 1, RunGuard(), query=query,
    )
    data = json.loads(messages[0]["content"])["data"]

    assert data["accepted"] is accepted
    if accepted:
        for day, expected in zip(data["itinerary"]["days"], original["days"], strict=True):
            assert len(day["items"]) == 1
            for key in ("title", "time_slot", "duration_min"):
                assert day["items"][0][key] == expected["items"][0][key]
    else:
        assert any(error["code"] == "duplicate_activity" for error in data["field_errors"])
    assert active_request_query.get() == ""
    assert sample_itinerary == original


def test_repair_context_seed_drops_prior_tool_payloads():
    from agent.runtime.loop import _repair_context_seed

    messages = [
        {"role": "system", "content": "system rules"},
        {"role": "user", "content": "preserve this request"},
        {"role": "assistant", "tool_calls": [{"id": "route-call"}]},
        {"role": "tool", "content": "ROUTE_PAYLOAD_SENTINEL " * 10_000},
    ]

    seed = _repair_context_seed(messages)

    assert seed == messages[:2]
    assert all("ROUTE_PAYLOAD_SENTINEL" not in message.get("content", "") for message in seed)
    assert "ROUTE_PAYLOAD_SENTINEL" in messages[-1]["content"]


@pytest.mark.asyncio
async def test_rejected_reserve_submission_returns_explanation_instead_of_empty_answer(tmp_path, fake_llm_factory):
    invalid = {"answer": "", "request_summary": {"destination": "杭州"}, "days": "invalid"}
    llm = fake_llm_factory([(tool_call("partial", "local__submit_answer", invalid), None)])
    llm.should_finalize = True
    output = await run_agent(
        "杭州两日游", registry=build_test_registry(), llm=llm, model="fake",
        trace=Trace(trace_dir=str(tmp_path)), enable_planning=False, max_steps=1,
    )
    assert output["status"] == "failed"
    assert output["itinerary"] is None
    assert "尚未通过校验" in output["answer"]
    assert "schema_invalid" in output["answer"]


@pytest.mark.asyncio
async def test_budget_overrun_is_disclosed_without_starting_cost_repairs(tmp_path, fake_llm_factory):
    itinerary = valid_itinerary()
    itinerary["request_summary"]["budget_cny"] = 1000
    itinerary["budget_estimate"] = {
        "total_cny": 1200,
        "breakdown": [{"item": "已知交通", "amount_cny": 900}, {"item": "餐饮", "amount_cny": 300}],
    }
    llm = fake_llm_factory([(tool_call("over-budget", "local__submit_answer", itinerary), None)])
    output = await run_agent(
        "杭州两日游，预算1000元", registry=build_test_registry(), llm=llm, model="fake",
        trace=Trace(trace_dir=str(tmp_path)), enable_planning=False,
    )
    assert output["status"] == "submitted"
    assert legacy_budget_values(output["itinerary"]["budget_estimate"]) == legacy_budget_values(itinerary["budget_estimate"])
    assert len(llm.calls) == 1
    assert any(issue.startswith("budget_exceeded:") for issue in output["issues"])
    assert any("超出预算上限 200 元" in note for note in output["itinerary"]["unconfirmed"])
    events = replay(output["trace_path"])
    run_end = next(event for event in events if event.get("event") == "run_end")
    assert run_end["repair_attempts"] == 0
    validation = next(event for event in events if event.get("event") == "output_validated")
    assert validation["schema_ok"] is True
    assert validation["warnings"]


def test_system_prompt_requires_exact_tool_numbers():
    assert "不得取整、四舍五入或改写" in SYSTEM_PROMPT
    assert "12306铁路班次查询工具" in SYSTEM_PROMPT
    assert "一次点点问答" in SYSTEM_PROMPT
    assert "本次预算" in SYSTEM_PROMPT
    assert "主方案可行即可提交" in SYSTEM_PROMPT
    assert "备选方案可选" in SYSTEM_PROMPT
    assert "每条已提供的备选交通 instruction 至少8个字符" in SYSTEM_PROMPT
    assert "用户明确点名的景点必须作为独立活动地点保留" in SYSTEM_PROMPT
    assert "不是用户明确点名且不是必要交通端点" in SYSTEM_PROMPT
    assert "自由活动或休息" in SYSTEM_PROMPT
    assert "不得猜测分馆或别名来绕过定位" in SYSTEM_PROMPT
    assert "用户明确点名的地点必须保留，不能按此规则删除或替换" in SYSTEM_PROMPT
    assert "不得把‘甲/乙’或‘甲或乙’并列成一个已选点位" in SYSTEM_PROMPT
    assert "除非用户明确要求复访，跨日不要重复同一景点" in SYSTEM_PROMPT
    assert "同一个顶层 transport 方案逐字段一致" in SYSTEM_PROMPT
    assert "time_slot 和 duration_min 必须直接采用该铁路候选" in SYSTEM_PROMPT
    assert "完整起点至终点站名" in SYSTEM_PROMPT
    assert "tips写明同一车次、席别和票价" in SYSTEM_PROMPT
    assert "去程和返程必须分别写入独立的 transport 对象" in SYSTEM_PROMPT
    assert "摘要中提到返程不能代替返程对象" in SYSTEM_PROMPT
    assert "先读取本次 rail__get-tickets 返回的实际候选" in SYSTEM_PROMPT
    assert "车次、日期、方向、发到时刻、席别或票价任一不一致时都不得保留" in SYSTEM_PROMPT
    assert "单程铁路仅在用户未锁定具体车站且上述事实全部一致时" in SYSTEM_PROMPT
    assert "保持已核验的顶层 transport 不变" in RAIL_REPAIR_GUIDANCE
    assert "field_errors 附有 verified_candidate" in RAIL_REPAIR_GUIDANCE
    assert "调整同日活动" in RAIL_REPAIR_GUIDANCE
    assert "发到时刻、历时和 evidence_id" in RAIL_REPAIR_GUIDANCE
    assert "必须先从本次 rail__get-tickets 返回的实际候选中选择" in RAIL_REPAIR_GUIDANCE
    assert "车次、日期、方向、发到时刻、席别或票价任一不一致时不得保留" in RAIL_REPAIR_GUIDANCE


def test_submit_is_blocked_until_every_plan_step_has_been_attempted():
    plan = TaskPlan(
        goal="跨城行程",
        steps=[PlanStep(id="s1", goal="查12306班次", capability="rail")],
    )
    coverage_prompted = {(('s1', 'pending'),)}

    assert _should_block_submit(plan, coverage_prompted)
    plan.steps[0].attempts = 1
    assert not _should_block_submit(plan, coverage_prompted)
    plan.steps[0].status = StepStatus.failed
    coverage_prompted.add((('s1', 'failed'),))
    assert not _should_block_submit(plan, coverage_prompted)


def test_failed_dependency_does_not_block_partial_submission_forever():
    plan = TaskPlan(
        goal="部分行程",
        steps=[
            PlanStep(id="s1", goal="搜索攻略", capability="search", attempts=1),
            PlanStep(id="s2", goal="查询景点", capability="poi", depends_on=["s1"]),
            PlanStep(id="s3", goal="规划接驳", capability="route", depends_on=["s2"]),
        ],
    )
    coverage_prompted = {tuple((item.id, item.status.value) for item in plan.uncovered())}

    assert not _should_block_submit(plan, coverage_prompted)
    plan.steps[0].status = StepStatus.failed
    coverage_prompted.add(tuple((item.id, item.status.value) for item in plan.uncovered()))
    assert not _should_block_submit(plan, coverage_prompted)


@pytest.mark.parametrize("capability", ["rail", "weather"])
@pytest.mark.parametrize("start_date", [None, "2026-10-20"])
def test_date_dependent_submission_requires_explicit_missing_date(capability, start_date):
    goal = "核验目标日期的班次或天气"
    plan = TaskPlan(
        goal="出行日期未定的黄山行程",
        constraints={"start_date": start_date},
        steps=[PlanStep(id="s1", goal=goal, capability=capability)],
    )
    prompted = {(('s1', 'pending'),)}
    note = f"{goal}：日期未定，尚未核验。"
    assert _should_block_submit(plan, prompted)
    assert _should_block_submit(plan, prompted, unconfirmed=["日期未定"])
    assert _should_block_submit(plan, prompted, unconfirmed=[goal + "：已查到"])
    assert _should_block_submit(plan, set(), unconfirmed=[note])
    assert _should_block_submit(plan, prompted, unconfirmed=[note]) is bool(start_date)
    assert _should_block_submit(plan, prompted, unconfirmed=["s1：日期未定，尚未核验。"] ) is bool(start_date)


def test_declaring_unknown_date_does_not_bypass_search_requirement():
    goal = "搜索黄山攻略"
    plan = TaskPlan(goal="黄山行程", steps=[PlanStep(id="s1", goal=goal, capability="search")])
    assert _should_block_submit(plan, {(('s1', 'pending'),)}, unconfirmed=[goal + "：日期未定"])


@pytest.mark.parametrize("capabilities,blocked", [({"search"}, False), ({"search", "poi"}, True)])
def test_unavailable_capability_requires_specific_disclosure(capabilities, blocked):
    goal = "获取黄山景点的开放信息和票价"
    plan = TaskPlan(goal="黄山行程", steps=[PlanStep(id="s1", goal=goal, capability="poi")])
    prompted = {(('s1', 'pending'),)}
    assert _should_block_submit(plan, prompted, unconfirmed=["工具未提供"], available_capabilities=capabilities)
    assert _should_block_submit(plan, prompted, unconfirmed=[goal + "：工具未提供，尚未核验。"], available_capabilities=capabilities) is blocked


def test_origin_picker_context_pins_intercity_rail_tools():
    from agent.schemas import ToolSpec

    ticket = ToolSpec(
        external_name="rail__get-tickets", namespace="rail", real_name="get-tickets",
        kind="mcp", description="查询车次", parameters={"type": "object"}, capability="rail",
    )
    geocode = ToolSpec(
        external_name="data__amap_geocode", namespace="data", real_name="amap_geocode",
        kind="native", description="核验坐标", parameters={"type": "object"}, capability="geo",
    )
    registry = SimpleNamespace(specs=lambda: [ticket, geocode])
    trip = "出发地：广东省 / 深圳市\n\n想去黄山玩3天，请规划行程，日期未定。"
    assert ticket.external_name in _required_travel_research_tools(trip, registry)
    assert geocode.external_name in _required_travel_research_tools(trip, registry)
    same_city = "出发地：广东省 / 深圳市\n\n想去深圳玩3天，请规划行程。"
    assert ticket.external_name not in _required_travel_research_tools(same_city, registry)


@pytest.mark.asyncio
@pytest.mark.parametrize("ok,provider,expected", [
    (True, "openstreetmap", True),
    (False, "openstreetmap", False),
    (True, "local", False),
])
async def test_osm_tool_result_attribution_requires_successful_provider(tmp_path, ok, provider, expected):
    class Registry:
        def get(self, name):
            return (SimpleNamespace(namespace="osm", kind="mcp"), None)

        async def execute(self, name, args, **kwargs):
            return json.dumps({
                "ok": ok, "tool": name,
                "meta": {"provider_id": provider, "attribution_url": "https://www.openstreetmap.org/copyright"},
            })

    trace = Trace(trace_dir=str(tmp_path))
    await _run_tool_calls(
        [tool_call("osm-1", "osm__geocode", {"q": "Hangzhou"})["tool_calls"][0]],
        Registry(), trace, 1, RunGuard(),
    )
    trace.close()
    result = next(event for event in replay(trace.path) if event["event"] == "tool_result")
    assert result["osm_attribution"] is expected


@pytest.mark.asyncio
async def test_single_call_round_trip(tmp_path, fake_llm_factory):
    llm = fake_llm_factory(
        [
            (tool_call("c1", "local__calculate", {"expression": "(120+35)*2"}), None),
            (assistant_text("门票总计 310 元。"), None),
        ]
    )
    output = await run_agent(
        "门票两张一共多少",
        registry=build_test_registry(),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
        enable_planning=False,
    )
    assert [message["role"] for message in output["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert output["messages"][0]["content"] == SYSTEM_PROMPT
    assert output["messages"][3]["tool_call_id"] == "c1"
    assert len(llm.calls) == 2
    assert json.loads(output["messages"][3]["content"])["ok"] is True
    context = next(
        event
        for event in replay(output["trace_path"])
        if event["event"] == "context_assembled"
    )
    assert set(context["breakdown"]) == {
        "system",
        "tools",
        "memory",
        "history",
        "latest",
    }
    assert context["cache_prefix_tokens"] > 0
    assert context["kept_tool_names"] == sorted(context["kept_tool_names"])


@pytest.mark.asyncio
async def test_parallel_calls_keep_model_order(tmp_path, fake_llm_factory):
    llm = fake_llm_factory(
        [
            (
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "local__calculate",
                                "arguments": '{"expression":"1+1"}',
                            },
                        },
                        {
                            "id": "c2",
                            "type": "function",
                            "function": {
                                "name": "local__calculate",
                                "arguments": '{"expression":"2+2"}',
                            },
                        },
                    ],
                },
                None,
            ),
            (assistant_text("好了"), None),
        ]
    )
    output = await run_agent(
        "算两个数",
        registry=build_test_registry(),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
        enable_planning=False,
    )
    assert [
        message["tool_call_id"]
        for message in output["messages"]
        if message["role"] == "tool"
    ] == ["c1", "c2"]


@pytest.mark.asyncio
async def test_tool_failure_is_returned_to_model(tmp_path, fake_llm_factory):
    llm = fake_llm_factory(
        [
            (tool_call("c1", "local__no_such_tool", {}), None),
            (assistant_text("抱歉，该工具不可用。"), None),
        ]
    )
    output = await run_agent(
        "试试",
        registry=build_test_registry(),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
        enable_planning=False,
    )
    envelope = json.loads(
        next(message["content"] for message in output["messages"] if message["role"] == "tool")
    )
    assert envelope["error"]["code"] == "UNKNOWN_TOOL"
    assert output["status"] == "finished"
    event = next(item for item in replay(output["trace_path"]) if item["event"] == "tool_result")
    assert event["error_message"].startswith("未注册的工具")


def test_guard_rejects_step_token_and_wall_clock_limits():
    assert RunGuard(max_steps=1).check_step(2)["code"] == "MAX_STEPS"

    token_guard = RunGuard(max_tokens=1)
    token_guard.account({"prompt_tokens": 2, "completion_tokens": 0})
    assert token_guard.check_step(1)["code"] == "BUDGET_EXCEEDED"

    reserving_guard = RunGuard(max_tokens=240_000)
    reserving_guard.account({"prompt_tokens": 190_000, "completion_tokens": 0})
    assert reserving_guard.check_step(1)["kind"] == "budget"
    assert reserving_guard.finalization_reserve == 50_000

    assert RunGuard(wall_timeout_s=-1).check_step(1)["code"] == "TOOL_TIMEOUT"


def test_budget_evidence_projection_keeps_only_successful_tool_results():
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "规划杭州两日游"},
        {"role": "user", "content": "内部计划和重复上下文"},
        {
            "role": "tool",
            "content": json.dumps({"ok": True, "tool": "rail__get-tickets", "data": {"trains": ["G1"]}}),
        },
        {
            "role": "tool",
            "content": json.dumps({"ok": False, "tool": "rednote__search_notes", "error": {"code": "TOOL_TIMEOUT"}}),
        },
    ]

    projection = _budget_evidence_projection(messages)

    assert [message["role"] for message in projection] == ["system", "user", "user"]
    assert "规划杭州两日游" in projection[1]["content"]
    assert "rail__get-tickets" in projection[2]["content"]
    assert "TOOL_TIMEOUT" not in projection[2]["content"]
    assert "内部计划" not in json.dumps(projection, ensure_ascii=False)


def test_budget_partial_returns_current_result_and_failure_reason(tmp_path):
    trace = Trace(run_id="budget-partial", trace_dir=str(tmp_path))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "规划杭州两日游"},
        {"role": "assistant", "content": "已查到杭州天气，正在补查交通。"},
        {
            "role": "tool",
            "content": json.dumps({
                "ok": True,
                "tool": "open_meteo__weather_forecast",
                "data": {"text": "晴"},
            }, ensure_ascii=False),
        },
        {
            "role": "tool",
            "content": json.dumps({
                "ok": False,
                "tool": "rail__get-tickets",
                "error": {"code": "TOOL_TIMEOUT", "message": "请求超时"},
            }, ensure_ascii=False),
        },
    ]

    output = _budget_partial(trace, messages, None, None)

    assert output["status"] == "budget_exceeded"
    assert "已查到杭州天气" in output["answer"]
    assert "open_meteo__weather_forecast" in output["answer"]
    assert "rail__get-tickets" in output["answer"]
    assert "TOOL_TIMEOUT" in output["answer"]
    assert output["messages"][-1]["role"] == "assistant"


def test_trace_masks_secrets_and_replays_events(tmp_path):
    trace = Trace(run_id="masked", trace_dir=str(tmp_path))
    trace.event("tool_call", detail="sk-secretvalue Bearer bearer.token ?key=raw")
    trace.close()

    line = trace.path.read_text(encoding="utf-8")
    assert "secretvalue" not in line
    assert "bearer.token" not in line
    assert "key=raw" not in line
    assert replay(str(trace.path))[0]["event"] == "tool_call"
    assert mask("sk-abcdefg") == "sk-***"


def test_validate_messages_rejects_unmatched_tool_call():
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
        tool_call("pending", "local__calculate", {"expression": "1+1"}),
    ]

    with pytest.raises(MessageSequenceError, match="缺少 tool 回填"):
        validate_messages(messages)


@pytest.mark.asyncio
async def test_max_steps_forced_answer_validates_each_request(
    tmp_path, fake_llm_factory, monkeypatch
):
    from agent.runtime import orchestrator

    llm = fake_llm_factory(
        [
            (tool_call("c1", "local__calculate", {"expression": "1+1"}), None),
            (assistant_text("已根据现有结果作答。"), None),
        ]
    )
    validated_roles = []

    def validate_spy(messages):
        validate_messages(messages)
        validated_roles.append([message["role"] for message in messages])

    monkeypatch.setattr(orchestrator, "validate_messages", validate_spy)
    output = await orchestrator.run_agent(
        "持续调用工具",
        registry=build_test_registry(),
        llm=llm,
        model="fake",
        max_steps=1,
        trace=Trace(trace_dir=str(tmp_path)),
        enable_planning=False,
    )

    assert output["status"] == "max_steps"
    assert len(llm.calls) == 2
    assert validated_roles[0] == ["system", "user"]
    assert validated_roles[-1][-1] == "user"


@pytest.mark.asyncio
async def test_max_steps_forces_submit_answer_only_for_final_request(
    tmp_path, fake_llm_factory
):
    llm = fake_llm_factory(
        [
            (tool_call("c1", "local__calculate", {"expression": "1+1"}), None),
            (
                tool_call("c2", "local__submit_answer", valid_itinerary()),
                None,
            ),
        ]
    )

    output = await run_agent(
        "持续调用工具",
        registry=build_test_registry(),
        llm=llm,
        model="fake",
        max_steps=1,
        trace=Trace(trace_dir=str(tmp_path)),
        enable_planning=False,
    )

    assert output["status"] == "max_steps"
    assert output["itinerary"]["answer"].startswith("行程已生成：杭州")
    assert output["itinerary_path"]
    assert llm.request_options[0]["force_tool"] is None
    assert llm.request_options[1]["force_tool"] == "local__submit_answer"


@pytest.mark.asyncio
async def test_missing_activity_title_is_returned_for_model_retry(
    tmp_path, fake_llm_factory
):
    invalid = valid_itinerary()
    invalid["days"] = [
        {"date": "2026-10-01", "items": [{"source": {"kind": "knowledge"}}]}
    ]
    valid = valid_itinerary()
    valid["answer"] = (
        "概览：杭州一日行程以西湖为核心，控制活动密度并预留天气变化时的调整空间。\n"
        "交通方案：本用例未提供具体出发地，抵达杭州后应按出发当天官方导航选择交通方式；"
        "如遇降雨或携带行李，可改乘出租车，并为候车和步行预留时间。\n"
        "逐日安排：09:00-11:00 游览西湖，停留约 120 分钟；中午安排用餐和休息，"
        "午后根据体力、天气及返程时间决定是否增加邻近活动，避免跨区域折返。\n"
        "提醒与未确认项：具体线路、站点、票价、开放时间和预约要求尚未核验，"
        "出发前应通过官方渠道复查，工具不可用时不把推测写成确定事实。"
    )
    valid["days"] = [
        {
            "date": "2026-10-01",
            "items": [
                {
                    "time_slot": "09:00-11:00",
                    "title": "西湖游览",
                    "duration_min": 120,
                    "tips": "沿湖滨慢行，雨势增大时缩短户外路段并就近休息。",
                    "source": {"kind": "knowledge"},
                }
            ],
        }
    ]
    invalid["answer"] = valid["answer"]

    class TitleRepair(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if self.calls:
                task = json.loads(next(
                    message["content"].split("\n", 1)[1]
                    for message in reversed(messages)
                    if message.get("role") == "user"
                    and message.get("content", "").startswith("【局部修正任务】\n")
                ))
                self.script.append((tool_call("valid", "local__revise_answer", {
                    "candidate_id": task["candidate_id"],
                    "changes": [{"path": "/days/0/items", "value": valid["days"][0]["items"]}],
                }), None))
            return await super().complete(messages, tools, **kwargs)

    llm = TitleRepair([(tool_call("invalid", "local__submit_answer", invalid), None)])

    output = await run_agent(
        "生成行程",
        registry=build_test_registry(),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
        enable_planning=False,
    )

    envelopes = [
        json.loads(message["content"])
        for message in output["messages"]
        if message["role"] == "tool"
    ]
    assert envelopes[0]["data"]["accepted"] is False
    assert "title" in envelopes[0]["data"]["issues"][0]
    assert envelopes[1]["data"]["accepted"] is True
    assert output["status"] == "failed"
    assert output["issues"] == ["map_coverage: 没有行程点具有已核验坐标"]
    repair_request = llm.calls[1]
    assert [message["role"] for message in repair_request] == [
        "system", "user", "user"
    ]
    assert repair_request[1]["content"] == "生成行程"
    assert repair_request[2]["content"].startswith("【局部修正任务】\n")
    assert any(message["role"] == "tool" for message in output["messages"])
    assert any(event["event"] == "output_validated" for event in replay(output["trace_path"]))


@pytest.mark.asyncio
async def test_long_structured_submit_answer_stays_a_mapping(
    tmp_path, fake_llm_factory
):
    itinerary = valid_itinerary()
    itinerary["answer"] = "行" * 3_000
    llm = fake_llm_factory(
        [(tool_call("c1", "local__submit_answer", itinerary), None)]
    )

    output = await run_agent(
        "生成较长行程",
        registry=build_test_registry(),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
        enable_planning=False,
    )

    assert output["status"] == "submitted"
    assert isinstance(output["itinerary"], dict)
    assert output["itinerary"]["answer"].startswith("行程已生成：杭州")
    assert output["itinerary_path"]


@pytest.mark.asyncio
async def test_large_detailed_submit_answer_survives_registry_result_limit(
    tmp_path, fake_llm_factory, sample_itinerary
):
    """A detailed accepted itinerary must remain available to the caller."""

    sample_itinerary["days"][0]["items"][0]["tips"] = "执行建议：" + ("提前复查并预留缓冲。" * 700)
    serialized = json.dumps(
        {"accepted": True, "itinerary": sample_itinerary}, ensure_ascii=False
    )
    assert len(serialized) > 8_000

    llm = fake_llm_factory(
        [(tool_call("large", "local__submit_answer", sample_itinerary), None)]
    )

    output = await run_agent(
        "生成详细行程",
        registry=build_test_registry(),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path)),
        enable_planning=False,
    )

    assert output["status"] == "failed"
    assert output["itinerary"] is not None
    assert output["itinerary"]["days"][0]["items"][0]["tips"] == sample_itinerary[
        "days"
    ][0]["items"][0]["tips"]
    assert output["itinerary_path"]
    envelope = json.loads(
        next(message["content"] for message in output["messages"] if message["role"] == "tool")
    )
    assert envelope["meta"]["result_chars"] > 8_000
    assert "truncated" not in envelope["meta"]


def test_trace_masks_url_tokens():
    value = (
        "https://example.test/note?id=1&xsec_token=secret"
        "&access_token=access&api_key=key"  # public-scan: synthetic-fixture
    )

    masked = mask(value)

    assert "xsec_token=secret" not in masked
    assert "access_token=access" not in masked  # public-scan: synthetic-fixture
    assert "api_key=***" in masked


@pytest.mark.asyncio
async def test_replan_keeps_original_generate_plan_hook(monkeypatch):
    calls = []
    plan = orchestrator.TaskPlan(
        goal="杭州旅行",
        constraints={"destination": "杭州"},
        steps=[orchestrator.PlanStep(id="weather", goal="查天气", capability="weather",
                                     status=orchestrator.StepStatus.failed)],
    )

    async def generate(query, constraints, provider, model):
        calls.append((query, constraints, provider, model))
        return SimpleNamespace(plan=orchestrator.TaskPlan(goal="重试", steps=[]),
                               usage={}, fallback_reason=None)

    monkeypatch.setattr(orchestrator, "generate_plan", generate)
    events = []
    guard = SimpleNamespace(can_replan=lambda: True, start_replan=lambda: 1,
                            account=lambda usage: None)
    trace = SimpleNamespace(event=lambda name, **fields: events.append((name, fields)))
    replacement, limited = await orchestrator._maybe_replan(
        plan, "杭州旅行", "provider", "model", guard, trace,
    )
    assert not limited
    assert replacement.replan_count == 1
    assert calls == [("杭州旅行\n以下步骤已失败，请换用其它途径：['查天气']",
                      plan.constraints, "provider", "model")]
    assert events == [("replan", {"attempt": 1, "failed_steps": ["weather"],
                                  "failed_goals": ["查天气"], "new_steps": [],
                                  "fallback_reason": None, "usage": {}})]


def test_checker_rejects_symbol_moved_without_original_export():
    before = {"agent.original": "def run(value: int = 2) -> str: pass"}
    after = {"agent.original": "", "agent.moved": before["agent.original"]}
    issues, checked = compare_exports(before, after)
    assert checked == 1
    assert issues == ["missing export: agent.original.run"]
    after["agent.original"] = "from agent.moved import run"
    assert compare_exports(before, after)[0] == []


def test_checker_does_not_hide_signature_drift_behind_same_name():
    before = {"agent.a": "def run(value=1): pass", "agent.b": "def run(value=2): pass"}
    after = {**before, "agent.a": "def run(value=9): pass"}
    assert compare_exports(before, after)[0] == ["signature/kind drift: agent.a.run"]


def test_checker_allows_appended_optional_parameters_but_rejects_required_ones():
    before = {"agent.api": "def run(value: int = 2) -> str: pass"}
    compatible = {"agent.api": "def run(value: int = 2, profile: str | None = None, *, trace: bool = False) -> str: pass"}
    incompatible = {"agent.api": "def run(value: int = 2, *, profile: str) -> str: pass"}
    assert compare_exports(before, compatible)[0] == []
    assert compare_exports(before, incompatible)[0] == ["signature/kind drift: agent.api.run"]


def test_checker_ignores_decorator_metadata_when_python_signature_is_stable():
    before = {"agent.api": "@tool(description='old')\ndef run(value: int) -> str: pass"}
    after = {"agent.api": "@tool(description='updated')\ndef run(value: int) -> str: pass"}
    assert compare_exports(before, after)[0] == []


def test_checker_allows_only_the_recorded_map_query_budget_default_change():
    before = {"agent.maps.enrichment": "async def complete_map_evidence(*, max_calls: int = 24): pass"}
    after = {"agent.maps.enrichment": "async def complete_map_evidence(*, max_calls: int = 40): pass"}
    other_module_before = {"agent.other": before["agent.maps.enrichment"]}
    other_module_after = {"agent.other": after["agent.maps.enrichment"]}
    wrong_default = {"agent.maps.enrichment": "async def complete_map_evidence(*, max_calls: int = 41): pass"}
    assert compare_exports(before, after)[0] == []
    assert compare_exports(before, wrong_default)[0] == [
        "signature/kind drift: agent.maps.enrichment.complete_map_evidence"
    ]
    assert compare_exports(other_module_before, other_module_after)[0] == [
        "signature/kind drift: agent.other.complete_map_evidence"
    ]


@pytest.mark.parametrize("replacement", [
    "def run(value: int = 1) -> str: pass",
    "def run(value: str = 1) -> int: pass",
    "def run(value: int = 2) -> int: pass",
    "async def run(value: int = 1) -> int: pass",
])
def test_checker_checks_annotations_defaults_and_async(replacement):
    before = {"agent.a": "def run(value: int = 1) -> int: pass"}
    assert compare_exports(before, {"agent.a": replacement})[0]


def test_checker_checks_reexported_class_methods_and_aliases():
    source = "class Manager:\n    def create(self, *, query: str) -> dict: pass"
    before = {"agent.original": source}
    after = {"agent.original": "from agent.moved import Manager", "agent.moved": source}
    assert compare_exports(before, after)[0] == []
    after["agent.moved"] = source.replace("query: str", "query: int")
    assert compare_exports(before, after)[0] == ["method drift: agent.original.Manager.create:"]


def test_checker_rejects_missing_import_alias_and_cycles():
    before = {"agent.a": "from pathlib import Path as FilePath"}
    assert compare_exports(before, {"agent.a": ""})[0] == ["missing export: agent.a.FilePath"]
    after = {"agent.a": "from agent.b import FilePath", "agent.b": "from agent.a import FilePath"}
    assert compare_exports(before, after)[0] == ["missing export: agent.a.FilePath"]


def test_checker_resolves_package_submodule_imports_without_init_reexports():
    before = {
        "agent": "",
        "agent.entry": "from agent import feature",
        "agent.feature": "def run(): pass",
    }
    assert compare_exports(before, before)[0] == []
    after = {**before, "agent.entry": ""}
    assert compare_exports(before, after)[0] == ["missing export: agent.entry.feature"]


def test_trace_name_check_does_not_claim_payload_equivalence():
    before = {"agent.a": "trace.event('run_end', status='submitted')"}
    after = {"agent.a": "trace.event('run_end', error='failed')"}
    assert trace_events(before) == trace_events(after) == {"run_end"}


def test_baseline_paths_come_from_revision_tree_not_staged_files(monkeypatch, tmp_path):
    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "original.py").write_text("from agent.moved import run", encoding="utf-8")
    (agent / "moved.py").write_text("def run(): pass", encoding="utf-8")
    calls = []

    def git(*args):
        calls.append(args)
        if args == ("ls-tree", "-r", "--name-only", "baseline", "--", "agent"):
            return "agent/original.py\n"
        if args == ("show", "baseline:agent/original.py"):
            return "def run(): pass"
        raise AssertionError(f"Unexpected Git operation: {args}")

    monkeypatch.setattr(contracts, "ROOT", tmp_path)
    monkeypatch.setattr(contracts, "git", git)
    before, after = contracts.load_sources("baseline")
    assert set(before) == {"agent.original"}
    assert set(after) == {"agent.original", "agent.moved"}
    assert contracts.compare_exports(before, after)[0] == []
    assert all(call[0] != "ls-files" for call in calls)


def test_web_projection_detects_private_fields_without_an_api_facade():
    assert web_projection._SECRET_KEY_RE.search("api_key")
    assert web_projection._PATH_KEY_RE.search("trace_path")
    assert web_projection._PATH_VALUE_RE.search("C:/Users/example/private.txt")
    assert web_projection._ARTIFACT_VALUE_RE.search("artifact://artifacts/private.txt")


def test_budget_partial_keeps_original_finish_replacement_point(monkeypatch):
    captured = []
    monkeypatch.setattr(orchestrator, "_finish", lambda *args, **kwargs: captured.append((args, kwargs)) or {"status": "budget_exceeded"})
    trace = SimpleNamespace(event=lambda *args, **kwargs: None)
    result = orchestrator._budget_partial(trace, [], None, None)
    assert result == {"status": "budget_exceeded"}
    assert captured[0][0][0] is trace
    assert captured[0][0][3] == "budget_exceeded"


@pytest.mark.asyncio
async def test_map_completion_uses_original_dependency_replacement_points(monkeypatch):
    calls, events = [], []

    async def run_tools(*args):
        calls.append(args)
        return [{"ok": True}]

    async def complete(raw, messages, execute, *, timeout_s):
        assert timeout_s == 55
        assert await execute([{"id": "map-call"}]) == [{"ok": True}]
        return raw

    monkeypatch.setattr(orchestrator, "_run_tool_calls", run_tools)
    monkeypatch.setattr(orchestrator, "complete_map_evidence", complete)
    registry = SimpleNamespace(get=lambda _: True)
    trace = SimpleNamespace(event=lambda name, **fields: events.append((name, fields)))
    guard = SimpleNamespace(remaining_s=lambda: 60)
    raw, messages = {"days": []}, []
    assert await orchestrator._complete_itinerary_map(raw, messages, registry, trace, guard, 7) is raw
    assert calls == [([{"id": "map-call"}], registry, trace, 7, guard)]
    assert events == [("run_progress", {"phase": "validating", "label": "正在补全地图地点和必要路线", "status": "running"})]


@pytest.mark.asyncio
async def test_finish_keeps_original_background_hook_and_terminal_event_contract(monkeypatch):
    events, saved, background_calls = [], [], []

    async def background(*args):
        background_calls.append(args)
        return {"ok": True}

    monkeypatch.setattr(orchestrator, "_background_consolidate", background)
    trace = SimpleNamespace(
        run_id="contract-run", path=Path("contract-run.jsonl"),
        event=lambda name, **fields: events.append((name, fields)),
        save_itinerary=lambda _: "contract-run.itinerary.json",
        save_messages=lambda messages: saved.append(list(messages)) or "contract-run.messages.json",
        close=lambda: None,
    )
    store = SimpleNamespace(save_messages=lambda *args, **kwargs: 2)
    memory = orchestrator._MemoryRun(store, "session", "local", None, "model")
    messages = []
    result = orchestrator._finish(
        trace, messages, "已生成", "submitted", itinerary_raw={"days": []}, memory_run=memory,
        run_end_fields={"status": "submitted", "steps": 2},
    )
    assert events == [
        ("output_validated", {"schema_ok": True, "issues": [], "evidence_status": "passed",
                              "experience_status": "not_assessed", "experience_issues": []}),
        ("memory_persisted", {"session_id": "session", "messages_written": 2}),
        ("memory_write_scheduled", {"session_id": "session"}),
        # run_end 现在固定带 stop_reason：只报 status 的话，用户看到结束却不知道
        # 为什么停、下一步该补什么。其余字段仍按调用方传入原样透传。
        ("run_end", {"status": "submitted", "steps": 2,
                     "verification_status": "complete_verified", "stop_reason": "done"}),
    ]
    assert saved == [[{"role": "assistant", "content": "已生成"}]]
    assert await result["_memory_task"] == {"ok": True}
    assert background_calls == [(memory, messages, "contract-run.jsonl", "contract-run")]


@pytest.mark.asyncio
async def test_background_consolidation_keeps_old_consolidate_and_append_hooks(monkeypatch):
    recorded = []

    async def consolidate(*args):
        recorded.append(args)
        return {"ok": True, "facts_written": 3}

    monkeypatch.setattr(orchestrator, "consolidate", consolidate)
    monkeypatch.setattr(orchestrator, "append_event", lambda *args, **fields: recorded.append((args, fields)))
    memory = orchestrator._MemoryRun("store", "session", "user", "llm", "model")
    messages = [{"role": "user", "content": "杭州"}]
    assert await orchestrator._background_consolidate(memory, messages, "trace.jsonl", "run") == {"ok": True, "facts_written": 3}
    assert recorded[1][1]["duration_ms"] >= 0
    recorded[1][1].pop("duration_ms")
    assert recorded == [
        ("store", "session", "user", messages, "llm", "model"),
        (("trace.jsonl", "run", "memory_write"), {"session_id": "session", "ok": True, "facts_written": 3, "error": None}),
    ]


@pytest.mark.parametrize(("issue", "valid"), [
    ("budget_party_total_corrected: explicit per-person unit multiplied by party size", True),
    ("budget_lodging_removed: explicit no-stay request", True),
    ("route_coverage: missing actual route", False),
    ("budget_invalid: negative amount", False),
])
def test_final_validation_separates_applied_budget_corrections_from_unresolved_errors(tmp_path, sample_itinerary, issue, valid):
    from agent.runtime.finalization import _finish
    from agent.runtime.trace import Trace, replay

    trace = Trace(trace_dir=str(tmp_path))
    _finish(trace, [{"role": "user", "content": "杭州一日游"}], "行程", "submitted",
            itinerary_raw=sample_itinerary, issues=[issue])
    event = next(row for row in replay(trace.path) if row["event"] == "output_validated")
    assert event["schema_ok"] is valid
    assert event["issues"] == ([] if valid else [issue])
    assert event.get("normalization_issues", []) == ([issue] if valid else [])


def test_final_validation_separates_structural_success_from_route_evidence_gaps(tmp_path, sample_itinerary):
    from agent.runtime.finalization import _finish

    sample_itinerary["advisories"] = [{"managed_by": "current_findings", "code": "route_duration_unverified",
                                         "message": "西湖到孤山耗时仍待确认"}]
    trace = Trace(trace_dir=str(tmp_path))
    _finish(trace, [{"role": "user", "content": "杭州一日游"}], "行程", "submitted",
            itinerary_raw=sample_itinerary, issues=[])
    event = next(row for row in replay(trace.path) if row["event"] == "output_validated")
    assert event["schema_ok"] is True
    assert event["evidence_status"] == "pending"


@pytest.mark.parametrize("remaining,expected", [(600, 50), (170, 50), (100, 0)])
def test_repair_reserves_finalization_and_bounds_both_model_attempts(monkeypatch, remaining, expected):
    from agent.config import settings
    from agent.runtime.loop import _ollama_stage_timeout
    monkeypatch.setattr(settings, "ollama_repair_timeout_s", 3600)
    monkeypatch.setattr(settings, "ollama_repair_thinking_timeout_s", 20)
    monkeypatch.setattr(settings, "ollama_repair_fallback_timeout_s", 30)
    monkeypatch.setattr(settings, "ollama_finalization_reserve_s", 120)
    assert _ollama_stage_timeout(remaining, repairing=True, finalizing=False) == expected


def test_local_recovery_deadlines_stay_bounded_with_a_long_run_budget(monkeypatch):
    from agent.config import settings
    from agent.runtime.loop import _ollama_stage_timeout

    monkeypatch.setattr(settings, "ollama_repair_timeout_s", 3600)
    monkeypatch.setattr(settings, "ollama_repair_thinking_timeout_s", 600)
    monkeypatch.setattr(settings, "ollama_repair_fallback_timeout_s", 300)
    monkeypatch.setattr(settings, "ollama_generation_timeout_s", 3600)
    assert _ollama_stage_timeout(7200, repairing=True, finalizing=False) == 900
    assert _ollama_stage_timeout(7200, repairing=False, finalizing=True, regenerating=True) == 300


@pytest.mark.asyncio
async def test_timeout_during_recovery_reports_timeout_and_retains_draft(tmp_path, fake_llm_factory):
    draft = valid_itinerary()
    draft["days"] = [{"date": "2026-11-14", "items": [{
        "title": "西湖", "kind": "activity", "time_slot": "08:00-21:00", "duration_min": 780,
        "fixed_time": True, "source": {"kind": "inference"},
    }]}]
    class TimeoutOnRepair(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if self.calls:
                raise TimeoutError("simulated repair deadline")
            return await super().complete(messages, tools, **kwargs)
    llm = TimeoutOnRepair([(tool_call("first", "local__submit_answer", draft), None)])
    result = await run_agent("杭州一日游，西湖固定08:00至21:00", registry=build_test_registry(), llm=llm,
                             model="fake", trace=Trace(trace_dir=str(tmp_path)), enable_planning=False)
    assert result["status"] == "timeout" and result["itinerary"]
    from agent.schemas import Itinerary

    assert result["itinerary"]["days"] == Itinerary.model_validate(draft).model_dump(mode="json")["days"]
    events = replay(result["trace_path"])
    assert any(e.get("code") == "REPAIR_TIMEOUT" for e in events)
    assert not any(e.get("code") == "REPAIR_LIMIT" for e in events)
    assert "修订超时" in result["answer"] and "day_too_long" in result["answer"]
    assert "补充需求" not in result["answer"]
    assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in result["messages"])


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["invalid_output", "empty_output"])
async def test_early_repair_stop_is_not_reported_as_attempt_limit(tmp_path, fake_llm_factory, failure, monkeypatch):
    from agent.config import settings
    from agent.llm.base import LLMResponse
    from agent.llm.ollama import OllamaOutputError

    monkeypatch.setattr(settings, "max_replans", 0)
    draft = valid_itinerary()
    draft["days"] = [{"date": "2026-11-14", "items": [{
        "title": "西湖", "kind": "activity", "time_slot": "08:00-21:00", "duration_min": 780,
        "fixed_time": True, "source": {"kind": "inference"},
    }]}]

    class InvalidRepair(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if self.calls:
                if failure == "invalid_output":
                    raise OllamaOutputError("MODEL_OUTPUT_INVALID")
                return LLMResponse(message={"role": "assistant", "content": ""})
            return await super().complete(messages, tools, **kwargs)

    llm = InvalidRepair([(tool_call("first", "local__submit_answer", draft), None)])
    result = await run_agent("杭州一日游，西湖", registry=build_test_registry(), llm=llm,
        enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    events = list(replay(result["trace_path"]))
    from agent.schemas import Itinerary

    assert result["itinerary"]["days"] == Itinerary.model_validate(draft).model_dump(mode="json")["days"]
    assert not any(e.get("code") == "REPAIR_LIMIT" for e in events)
    assert events[-1]["repair_stop_reason"] == "REPAIR_NO_PROGRESS"
    assert "补充需求" not in result["answer"]
    if failure == "invalid_output":
        assert any(e.get("code") == "MODEL_OUTPUT_INVALID" for e in events)


def test_p0_tool_cards_reasoning_and_amap_route_enrichment(tmp_path, monkeypatch):
    from agent.runtime.tool_cards import (
        build_tool_call_summary,
        build_tool_result_card,
        synthesize_itinerary_reasoning,
    )
    from agent.runtime.tools import _enrich_route_display_args

    monkeypatch.chdir(tmp_path)
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    art_file = art_dir / "data_amap_route_1234abcd.txt"
    art_file.write_text(
        json.dumps(
            {
                "mode": "transit",
                "routes": [
                    {
                        "duration_s": "3560",
                        "distance_m": "16764",
                        "fare_cny": "4.0",
                        "segments": [{"buslines": [{"name": "轨道交通2号线(骑河--桑田岛)"}]}],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    msgs = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "geo1", "type": "function", "function": {"name": "data__amap_geocode", "arguments": json.dumps({"address": "拙政园", "city": "苏州"})}},
                {"id": "geo2", "type": "function", "function": {"name": "data__amap_geocode", "arguments": json.dumps({"address": "平江路", "city": "苏州"})}},
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "geo1",
            "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [{"name": "拙政园", "formatted_address": "苏州市东北街178号", "location": "120.629211,31.324194"}]}),
        },
        {
            "role": "tool",
            "tool_call_id": "geo2",
            "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [{"name": "平江路", "formatted_address": "苏州市平江路", "location": "120.627856,31.322948"}]}),
        },
    ]
    raw_args = {"origin": "120.629211,31.324194", "destination": "120.627856,31.322948", "mode": "walking"}
    display_args = _enrich_route_display_args("data__amap_route", raw_args, msgs)
    assert display_args["origin_name"] == "拙政园"
    assert display_args["destination_name"] == "平江路"
    assert "origin_name" not in raw_args
    assert "拙政园→平江路" in build_tool_call_summary("data__amap_route", display_args)

    # Numeric strings in walking result & externalized artifact:// ref in transit result both build full cards.
    walk_card = build_tool_result_card(
        "data__amap_route",
        display_args,
        {"ok": True, "data": {"mode": "walking", "routes": [{"duration_s": "277", "distance_m": "346", "fare_cny": None}]}},
    )
    assert walk_card is not None
    assert "拙政园 → 平江路" in walk_card["headline"]
    assert "约 5 分钟" in walk_card["headline"]
    assert "346 米" in walk_card["headline"]

    transit_card = build_tool_result_card(
        "data__amap_route",
        {"origin_name": "平江路", "destination_name": "苏州站", "mode": "transit"},
        {
            "ok": True,
            "data": {"summary": "truncated", "preview": "truncated"},
            "meta": {"ref": "artifact://artifacts/data_amap_route_1234abcd.txt"},
        },
    )
    assert transit_card is not None
    assert transit_card["items"][0]["title"] == "轨道交通2号线"
    assert transit_card["items"][0]["price"] == "¥4/人"
    assert "59 分钟" in transit_card["headline"]

    reasoning = synthesize_itinerary_reasoning(
        "从上海去苏州游玩1天，返程到达上海站，预算800元",
        [{
            "function": {
                "name": "local__submit_answer",
                "arguments": json.dumps({"days": [{"sights": [{"name": "拙政园"}, {"name": "平江路"}]}]}, ensure_ascii=False),
            }
        }],
    )
    assert "苏州" in reasoning and "上海站" in reasoning and "¥800" in reasoning and "拙政园" in reasoning


def test_wave9_rednote_and_diandian_tool_card_previews():
    from agent.runtime.tool_cards import build_tool_result_card

    raw_rednote = (
        "标题: 两条CityWalk路线，翻开澳门历史\n"
        "作者: sample_author_a\n"
        "内容: #百年老建筑 #澳门打卡\n"
        "圣老楞左堂→亚婆井前地→主教山小堂，官也街打卡葡国菜与猪扒包。\n"
        "点赞: 7\n评论: 0\n链接: https://www.xiaohongshu.com/explore/0123456789abcdef01234565\n"
        "---\n"
        "标题: \n"
        "作者: Sample Author B\n"
        "内容: 澳门半岛老城漫游推荐。\n大三巴与疯堂斜巷串联拍照很出片。\n"
        "点赞: 15\n评论: 13\n链接: https://www.xiaohongshu.com/explore/6868f0000000000000000001\n"
        "---\n"
        "标题: 澳门官也街美食合集\n"
        "作者: 小食家\n"
        "内容: \n"
        "点赞: 99\n评论: 4\n链接: https://www.xiaohongshu.com/explore/6868f0000000000000000002"
    )
    rn_card = build_tool_result_card(
        "rednote__search_notes",
        {"keywords": "澳门 2日游 旅游攻略"},
        {"ok": True, "data": raw_rednote},
    )
    assert rn_card is not None
    assert rn_card["card_type"] == "rednote"
    assert len(rn_card["items"]) == 3
    first = rn_card["items"][0]
    assert first["title"] == "两条CityWalk路线，翻开澳门历史"
    assert "圣老楞左堂" in first["subtitle"]
    assert "小红书笔记标题" not in first["subtitle"]
    assert "百年老建筑" in first["detail"]
    assert "@sample_author_a" in first["meta"] and "赞 7" in first["meta"]

    empty_title_note = rn_card["items"][1]
    assert empty_title_note["title"] == "澳门半岛老城漫游推荐"
    assert "@Sample Author B" in empty_title_note["meta"] and "评 13" in empty_title_note["meta"]

    no_body_note = rn_card["items"][2]
    assert no_body_note["subtitle"] != "小红书笔记标题"
    assert "搜索接口未返回正文摘要" in no_body_note["subtitle"]

    diandian_card = build_tool_result_card(
        "data__diandian_ask",
        {"question": "澳门2日游攻略"},
        {
            "ok": True,
            "data": {
                "answer": (
                    "1. 半岛历史线：大三巴牌坊、恋爱巷与大炮台上午连走，避开下午旅游团高峰。\n"
                    "2. 氹仔美食与夜景：傍晚去官也街吃猪扒包、水蟹粥，再去龙环葡韵散步拍葡式建筑。\n"
                    "3. 避坑提醒：关闸和酒店免费发财车班次受限，跨岛优先规划轻轨或公交。"
                ),
                "sources": [
                    {"title": "澳门两天一夜不绕路攻略", "url": "https://www.xiaohongshu.com/explore/0123456789abcdef01234565"}
                ],
            },
        },
    )
    assert diandian_card is not None
    assert diandian_card["card_type"] == "diandian"
    assert len(diandian_card["items"]) >= 4
    assert diandian_card["items"][0]["title"] == "半岛历史线"
    assert "大三巴牌坊" in diandian_card["items"][0]["detail"]
    assert diandian_card["items"][-1]["title"] == "澳门两天一夜不绕路攻略"
    assert diandian_card["items"][-1]["url"] == "https://www.xiaohongshu.com/explore/0123456789abcdef01234565"


@pytest.mark.asyncio
async def test_evidence_executor_concurrent_gather_and_timeout_skip_event(tmp_path):
    import asyncio

    from agent.errors import validate_messages
    from agent.integrations.evidence import EvidenceExecutor
    from agent.schemas import ToolSpec

    async def fast_fn(_args):
        await asyncio.sleep(0.01)
        return json.dumps({"ok": True, "data": {"daily": {"time": ["2026-11-25"]}}})

    async def slow_fn(_args):
        await asyncio.sleep(1.0)
        return json.dumps({"ok": True, "data": {"answer": "late"}})

    fast_spec = ToolSpec(
        external_name="open_meteo__weather_forecast", kind="native", namespace="open_meteo",
        real_name="weather_forecast", description="weather", parameters={"type": "object", "properties": {}},
    )
    slow_spec = ToolSpec(
        external_name="data__diandian_ask", kind="native", namespace="data",
        real_name="diandian_ask", description="diandian", parameters={"type": "object", "properties": {}},
    )

    class DualRegistry:
        def get(self, name):
            if name == fast_spec.external_name:
                return fast_spec, None
            if name == slow_spec.external_name:
                return slow_spec, None
            return None

        async def execute(self, name, args, **_kwargs):
            if name == fast_spec.external_name:
                return await fast_fn(args)
            return await slow_fn(args)

    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "query"}]
    trace = Trace(trace_dir=str(tmp_path))
    ex = EvidenceExecutor(DualRegistry(), messages, trace=trace)
    ex.tool_timeouts["data__diandian_ask"] = 0.05

    res_fast, res_slow = await asyncio.gather(
        ex("open_meteo__weather_forecast", {"latitude": 31.3, "longitude": 120.6}),
        ex("data__diandian_ask", {"question": "苏州推荐"}),
    )
    assert res_fast["ok"] is True
    assert res_slow["ok"] is False
    assert res_slow["error"]["code"] == "RESEARCH_TIMEOUT"
    # Concurrent calls must preserve strictly paired assistant(tool_calls) -> tool messages.
    validate_messages(messages)
    trace.close()

    events = list(replay(trace.path))
    skipped = [ev for ev in events if ev.get("event") == "agent_progress" and ev.get("status") == "skipped"]
    assert skipped and skipped[0]["tool"] == "data__diandian_ask"
    assert skipped[0]["code"] == "RESEARCH_TIMEOUT"
