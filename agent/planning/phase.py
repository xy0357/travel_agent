"""计划阶段流程；依赖由公开编排入口传入。"""

import time
from collections.abc import Callable
from datetime import date
from typing import Any

from agent.config import settings
from agent.errors import BudgetExceededError
from agent.integrations.evidence import EvidenceExecutor
from agent.integrations.registry import UnifiedRegistry
from agent.integrations.research_policy import explicit_note_request
from agent.llm.base import LLMProvider
from agent.llm.gateway import BudgetExhausted
from agent.llm.ollama import OllamaOutputError
from agent.memory.store import MemoryStore
from agent.planning.generation import enforce_travel_plan_requirements, render_plan
from agent.planning.intent import (
    CITY_RE,
    automatic_trip_questions,
    clarification_slots,
    destination_options,
    is_ambiguous_or_greeting_query,
    is_travel_request,
    parse_intent,
)
from agent.planning.models import StepStatus, TaskPlan
from agent.planning.requests import destination_mismatch
from agent.prompting.selection import effective_tool_capability
from agent.runtime.finalization import _interrupted_answer
from agent.runtime.guard import RunGuard
from agent.runtime.state import _PlanningOutcome, _RunSetup
from agent.runtime.trace import Trace


def _research_tool_timeouts(
    registry: UnifiedRegistry, *, research_budget_s: float
) -> dict[str, float]:
    """Use source-specific timeouts within the shared planning budget."""

    timeouts: dict[str, float] = {}
    for name in ("open_meteo__weather_forecast", "open_meteo__geocoding"):
        entry = registry.get(name)
        if entry is not None:
            timeouts[name] = min(entry[0].timeout_s, research_budget_s)
    rail_entry = registry.get("rail__get-tickets")
    if rail_entry is not None:
        timeouts["rail__get-tickets"] = min(rail_entry[0].timeout_s, research_budget_s)
    if registry.get("data__diandian_ask"):
        timeouts["data__diandian_ask"] = min(registry.get("data__diandian_ask")[0].timeout_s, research_budget_s)
    guide_entry = registry.get("data__guide_search")
    if guide_entry is not None:
        timeouts["data__guide_search"] = min(guide_entry[0].timeout_s, 20.0, research_budget_s)
    poi_entry = registry.get("data__amap_poi_search")
    if poi_entry is not None:
        timeouts["data__amap_poi_search"] = min(poi_entry[0].timeout_s, 15.0, research_budget_s)
    search_entry = registry.get("rednote__search_notes")
    if search_entry is not None:
        search = search_entry[0]
        timeouts["rednote__search_notes"] = min(
            search.timeout_s, research_budget_s
        )
    detail_entry = registry.get("rednote__get_note_content")
    if detail_entry is not None:
        detail = detail_entry[0]
        timeouts["rednote__get_note_content"] = min(
            detail.timeout_s, 45.0, research_budget_s
        )
    return timeouts


async def _plan_phase(
    *,
    query: str,
    registry: UnifiedRegistry,
    setup: _RunSetup,
    enable_planning: bool,
    memory: MemoryStore | None,
    user_id: str,
    generate_plan: Callable[..., Any],
    _finish: Callable[..., Any],
    _budget_partial: Callable[..., Any],
    _trace_plan_created: Callable[..., Any],
    _fill_plan_slots_from_memory: Callable[..., Any],
    _defer_plan_dates: Callable[..., Any],
) -> _PlanningOutcome:
    """Generate and constrain the task plan, then run required local research."""

    if not enable_planning:
        return _PlanningOutcome(
            plan=None, rule_planned=False, available_capabilities=set()
        )

    trace, provider, model, guard = (
        setup.trace,
        setup.provider,
        setup.model,
        setup.guard,
    )
    messages = setup.messages
    available_names = set(setup.available_tool_names or ())
    available_capabilities = {
        effective_tool_capability(spec.external_name, spec.capability)
        for spec in registry.specs()
        if spec.external_name in available_names
        and (spec.kind == "mcp" or spec.namespace == "data")
    }
    enforce_whitelist = isinstance(setup, _RunSetup) or bool(available_names)

    def _tool_available(name: str) -> bool:
        if enforce_whitelist:
            return name in available_names
        return registry.get(name) is not None

    if _tool_available("data__diandian_ask") or _tool_available("data__guide_search"):
        available_capabilities.add("search")
    if _tool_available("data__amap_poi_search") or _tool_available("data__flyai_poi"):
        available_capabilities.add("poi")
    if _tool_available("data__flyai_flights"):
        available_capabilities.add("flight")
    if _tool_available("data__flyai_hotels"):
        available_capabilities.add("hotel")
    try:
        intent_slots = parse_intent(query)
        automatic = automatic_trip_questions(query, intent_slots, continuing=setup.continuing_trip_clarification)
        if automatic:
            trace.event("run_progress", phase="clarifying", label="等待补充：" + "、".join(automatic), status="running", missing_slots=automatic)
            questions = {
                "具体目的地": "想去哪个城市或地区？",
                "旅行天数": "打算玩几天？",
                "出发日期": "预计什么时候出发？日期没定也可以直接告诉我。",
            }
            destination = intent_slots.get("destination")
            prefix = f"去{destination}的话，" if destination else ""
            if "具体目的地" in automatic and (options := destination_options(query, destination or "")):
                questions["具体目的地"] = f"可以先从{'、'.join(options)}里选一个主要落脚点。你更倾向哪个？"
            answer = prefix + " ".join(questions[item] for item in automatic)
            messages.append({"role": "assistant", "content": answer, "trip_clarification": True})
            return _PlanningOutcome(None, False, available_capabilities, early_result=_finish(
                trace, messages, answer, "finished", memory_run=setup.memory_run, schedule_memory_write=False,
            ))
        if not setup.continuing_trip_clarification and is_ambiguous_or_greeting_query(query, intent_slots):
            trace.event(
                "run_progress",
                phase="clarifying",
                label="等待补充具体目的地或旅行需求",
                status="running",
                missing_slots=["具体目的地"],
            )
            answer = (
                "我还没有识别到你想去的目的地或具体问题。"
                "可以直接告诉我：想去哪座城市、玩几天、大概什么时候出发，"
                "或者直接问我天气、高铁车次、景点路线等问题。"
            )
            messages.append({"role": "assistant", "content": answer, "trip_clarification": True})
            return _PlanningOutcome(
                None,
                False,
                available_capabilities,
                early_result=_finish(
                    trace,
                    messages,
                    answer,
                    "finished",
                    memory_run=setup.memory_run,
                    schedule_memory_write=False,
                ),
            )
        pending = [] if setup.continuing_trip_clarification else clarification_slots(query, intent_slots)
        if pending:
            trace.event("run_progress", phase="clarifying", label="等待补充：" + "、".join(pending), status="running", missing_slots=pending)
            response = await guard.wait(
                provider.complete(
                    [{"role": "system", "content": "用户要求先补充信息。只用简短中文询问列出的缺项，不安排成品行程，不查询或编造天气、价格。"},
                     {"role": "user", "content": f"需求：{query}\n待补充：{'、'.join(pending)}"}],
                    model=model, temperature=0.0,
                    max_tokens=settings.ollama_planning_output_tokens if provider.name == "ollama" else 300,
                ),
                observer=lambda **fields: trace.event("llm_attempt", phase="clarifying", **fields),
            )
            guard.account(response.usage)
            trace.event("llm_response", phase="clarifying", usage=response.usage, latency_ms=response.latency_ms)
            answer = response.message.get("content") or f"请补充{'、'.join(pending)}，我再继续核验和安排。"
            messages.append({"role": "assistant", "content": answer, "trip_clarification": True})
            return _PlanningOutcome(
                None,
                False,
                available_capabilities,
                early_result=_finish(
                    trace,
                    messages,
                    answer,
                    "finished",
                    memory_run=setup.memory_run,
                    schedule_memory_write=False,
                ),
            )
        generated = await guard.wait(
            generate_plan(
                query,
                intent_slots,
                provider,
                model,
                available_capabilities=available_capabilities,
            ),
            observer=lambda **fields: trace.event(
                "llm_attempt", phase="planning", **fields
            ),
        )
    except TimeoutError:
        return _PlanningOutcome(
            None,
            False,
            available_capabilities,
            early_result=_finish(
                trace,
                messages,
                _interrupted_answer(messages),
                "timeout",
                memory_run=setup.memory_run,
            ),
        )
    except (BudgetExhausted, BudgetExceededError):
        return _PlanningOutcome(
            None,
            False,
            available_capabilities,
            early_result=_budget_partial(trace, messages, None, setup.memory_run),
        )
    except OllamaOutputError as error:
        guard.account(getattr(error, "usage", {}))
        return _PlanningOutcome(
            None,
            False,
            available_capabilities,
            early_result=_finish(
                trace,
                messages,
                error.public_message,
                "failed",
                issues=[f"{error.code}: {error.public_message}"],
                memory_run=setup.memory_run,
            ),
        )

    guard.account(generated.usage)
    rule_planned = generated.strategy == "rules"
    plan = enforce_travel_plan_requirements(
        generated.plan,
        query,
        available_capabilities=available_capabilities,
    )
    if (
        not setup.continuing_trip_clarification
        and not is_travel_request(query, intent_slots)
        and not intent_slots.get("destination")
        and not (plan.constraints or {}).get("destination")
        and (
            "destination" in (plan.missing_slots or [])
            or any(
                "杭州" in str(step.goal or "") or "一日游" in str(step.goal or "")
                for step in plan.steps
            )
        )
        and any(
            step.capability in {"geo", "route", "poi", "weather", "flight", "rail", "search"}
            for step in plan.steps
        )
    ):
        trace.event(
            "run_progress",
            phase="clarifying",
            label="等待补充具体目的地或旅行需求",
            status="running",
            missing_slots=["具体目的地"],
        )
        answer = (
            "我还没有识别到你想去的目的地或具体问题。"
            "可以直接告诉我：想去哪座城市、玩几天、大概什么时候出发，"
            "或者直接问我天气、高铁车次、景点路线等问题。"
        )
        messages.append({"role": "assistant", "content": answer, "trip_clarification": True})
        return _PlanningOutcome(
            None,
            False,
            available_capabilities,
            early_result=_finish(
                trace,
                messages,
                answer,
                "finished",
                memory_run=setup.memory_run,
                schedule_memory_write=False,
            ),
        )
    _trace_plan_created(trace, plan, generated)
    _fill_plan_slots_from_memory(plan, memory, user_id, trace)
    _defer_plan_dates(plan, trace)
    messages.append({"role": "user", "name": "internal_feedback", "content": render_plan(plan)})

    travel_request = is_travel_request(query, plan.constraints)
    research_deadline = time.monotonic() + settings.ollama_research_timeout_s
    if (
        travel_request
        and (
            (getattr(provider, "name", "") == "ollama" and registry.get("data__amap_geocode"))
            or registry.get("data__guide_search")
            or registry.get("data__amap_poi_search")
            or registry.get("data__diandian_ask")
            or (registry.get("rednote__search_notes") and explicit_note_request(query))
        )
    ):
        from agent.planning.research import collect_required_facts

        trace.event(
            "run_progress",
            phase="research",
            label="正在核验目的地、天气、铁路与攻略",
            status="running",
        )
        city_segments = plan.constraints.get("city_segments") or []
        has_transfer_stop = any(
            isinstance(stop, dict) and stop.get("kind") == "中转"
            for stop in (plan.constraints.get("route_stops") or [])
        )
        research_limit = (
            9 + 3 * len(city_segments)
            if len(city_segments) >= 2 and not has_transfer_stop
            else 12 if has_transfer_stop
            else 9
        )
        reserve_s = float(settings.ollama_finalization_reserve_s)
        if guard is not None and float(guard.wall_timeout_s) <= reserve_s:
            reserve_s = min(reserve_s, float(guard.wall_timeout_s) * 0.4)
        execute = EvidenceExecutor(registry, messages, trace=trace, guard=guard, limit=research_limit, timeout_s=18,
                                   deadline=research_deadline, reserve_s=reserve_s)
        execute.tool_timeouts = _research_tool_timeouts(
            registry, research_budget_s=settings.ollama_research_timeout_s
        )
        await collect_required_facts(query, plan, execute)
        messages.append({"role": "user", "name": "internal_feedback", "content": render_plan(plan)})

    return _PlanningOutcome(
        plan=plan,
        rule_planned=rule_planned,
        available_capabilities=available_capabilities,
    )


def _trace_plan_created(trace: Trace, plan: TaskPlan, generated: Any) -> None:
    trace.event(
        "plan_created",
        steps=[
            {
                "id": item.id,
                "goal": item.goal,
                "capability": item.capability,
                "depends_on": item.depends_on,
            }
            for item in plan.steps
        ],
        missing_slots=plan.missing_slots,
        fallback_reason=generated.fallback_reason,
        strategy=generated.strategy,
        latency_ms=generated.latency_ms,
        usage=generated.usage,
    )


def _defer_plan_dates(plan: TaskPlan, trace: Trace) -> None:
    plan.defer_missing_dates()
    for item in plan.steps:
        if item.status != StepStatus.deferred:
            continue
        trace.event(
            "plan_step_update",
            step_id=item.id,
            status=item.status.value,
            detail=item.notes,
        )


def _parse_memory_slot_value(slot: str, content: str, plan: TaskPlan) -> tuple[bool, Any]:
    """Validate destination compatibility and parse typed slot values from memory."""
    goal_slots = parse_intent(plan.goal)
    target_destination = str(
        plan.constraints.get("destination") or goal_slots.get("destination") or ""
    )
    target_origin = str(
        plan.constraints.get("origin") or goal_slots.get("origin") or ""
    )
    if CITY_RE.search(target_destination):
        allowed_cities = set(CITY_RE.findall(target_destination)) | set(
            CITY_RE.findall(target_origin)
        )
        content_cities = set(CITY_RE.findall(content))
        if content_cities - allowed_cities:
            return False, None
        if destination_mismatch(target_destination, content):
            return False, None

    parsed = parse_intent(content)
    if slot == "start_date":
        raw_date = parsed.get("start_date")
        if not isinstance(raw_date, str):
            return False, None
        try:
            return True, date.fromisoformat(raw_date).isoformat()
        except ValueError:
            return False, None
    if slot in {"days", "travelers"}:
        value = parsed.get(slot)
        if type(value) is int and value > 0:
            return True, value
        return False, None
    if slot == "budget_cny":
        value = parsed.get("budget_cny")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return True, value
        return False, None
    if slot == "budget":
        value = parsed.get("budget_cny")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return True, content
        return False, None
    if slot in {"destination", "origin"}:
        value = parsed.get(slot)
        if isinstance(value, str) and value.strip():
            if slot == "destination" and plan.goal and destination_mismatch(plan.goal, value):
                return False, None
            return True, value.strip()
        return False, None
    if slot == "preferences":
        prefs = parsed.get("preferences")
        if isinstance(prefs, list) and prefs:
            return True, prefs
        return False, None
    return False, None


def _fill_plan_slots_from_memory(
    plan: TaskPlan,
    memory: MemoryStore | None,
    user_id: str,
    trace: Trace,
) -> None:
    if memory is None or not plan.missing_slots:
        return
    aliases = {
        "budget": "预算",
        "budget_cny": "预算",
        "travelers": "人数",
        "destination": "目的地",
        "origin": "出发地",
        "start_date": "日期",
        "days": "天数",
        "preferences": "偏好",
    }
    cached = memory.search(user_id, category="constraint", limit=20)
    missing: list[str] = []
    for slot in plan.missing_slots:
        alias = aliases.get(slot, slot)
        matched_item = None
        parsed_value: Any = None
        for item in cached:
            if slot not in item.content and alias not in item.content:
                continue
            ok, value = _parse_memory_slot_value(slot, item.content, plan)
            if ok:
                matched_item = item
                parsed_value = value
                break
        if matched_item is None:
            missing.append(slot)
            continue
        plan.constraints[slot] = parsed_value
        trace.event("memory_hit", slot=slot, value=matched_item.content, memory_id=matched_item.memory_id)
    plan.missing_slots = missing


async def _maybe_replan(
    plan: TaskPlan,
    query: str,
    llm: LLMProvider,
    model: str,
    guard: RunGuard,
    trace: Trace,
    *,
    allow_model: bool = True,
    available_tools: set[str] | None = None,
    generate_plan: Callable[..., Any],
) -> tuple[TaskPlan, bool]:
    failed = [item for item in plan.steps if item.status == StepStatus.failed]
    if not failed:
        return plan, False
    if not allow_model:
        fallback_geo_available = bool(
            available_tools and "open_meteo__geocoding" in available_tools
        )
        blocked_ids: set[str] = set()
        for item in failed:
            if (
                item.capability == "geo"
                and item.attempts < 2
                and fallback_geo_available
            ):
                item.status = StepStatus.pending
                item.notes = "高德地理编码失败，改用 Open-Meteo 地理编码重试一次。"
                trace.event(
                    "plan_step_update",
                    step_id=item.id,
                    status=item.status.value,
                    attempts=item.attempts,
                    detail=item.notes,
                )
                continue
            item.status = StepStatus.skipped
            blocked_ids.add(item.id)
            trace.event(
                "plan_step_update",
                step_id=item.id,
                status=item.status.value,
                detail=f"规则计划保留其余步骤；{item.notes}",
            )
        changed = True
        while changed:
            changed = False
            for item in plan.steps:
                if item.status == StepStatus.pending and blocked_ids.intersection(
                    item.depends_on
                ):
                    item.status = StepStatus.skipped
                    item.notes = (
                        "前置地点核验失败，无法安全查询依赖坐标的路线；保留为待确认。"
                    )
                    blocked_ids.add(item.id)
                    changed = True
                    trace.event(
                        "plan_step_update",
                        step_id=item.id,
                        status=item.status.value,
                        detail=item.notes,
                    )
        return plan, False
    if not guard.can_replan():
        trace.event(
            "guard_trigger",
            kind="replan",
            code="REPLAN_LIMIT",
            detail=f"重规划次数达到上限 {guard.max_replans}",
        )
        return plan, True

    attempt = guard.start_replan()
    failed_goals = [item.goal for item in failed]
    generated = await generate_plan(
        f"{query}\n以下步骤已失败，请换用其它途径：{failed_goals}",
        plan.constraints,
        llm,
        model,
    )
    guard.account(generated.usage)
    replacement = generated.plan
    prefix = f"r{attempt}_"
    mapping = {item.id: prefix + item.id for item in replacement.steps}
    replacement_steps = [
        item.model_copy(
            update={
                "id": mapping[item.id],
                "depends_on": [mapping[value] for value in item.depends_on],
            },
            deep=True,
        )
        for item in replacement.steps
    ]
    completed = [
        item.model_copy(deep=True)
        for item in plan.steps
        if item.status == StepStatus.done
    ]
    new_plan = TaskPlan(
        goal=plan.goal,
        constraints=plan.constraints,
        missing_slots=replacement.missing_slots,
        steps=completed + replacement_steps,
        replan_count=attempt,
        server_handles=plan.server_handles,
    )
    trace.event(
        "replan",
        attempt=attempt,
        failed_steps=[item.id for item in failed],
        failed_goals=failed_goals,
        new_steps=[item.id for item in replacement_steps],
        fallback_reason=generated.fallback_reason,
        usage=generated.usage,
    )
    return new_plan, False
