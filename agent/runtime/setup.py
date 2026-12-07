"""准备一次运行的模型、记忆、工具与请求上下文。"""

import re
import uuid
from collections.abc import Callable
from typing import Any

from agent.config import settings
from agent.integrations.registry import UnifiedRegistry
from agent.itinerary.repairs import AnswerCandidates
from agent.llm.base import LLMProvider
from agent.memory.inject import render_memory_context
from agent.memory.store import MemoryStore
from agent.planning.binding import _required_travel_research_tools
from agent.planning.intent import awaiting_trip_details, resolve_followup
from agent.planning.messages import DIRECT_TOOL_MESSAGE_NAME, is_user_request
from agent.planning.models import StepStatus, TaskPlan
from agent.planning.requests import requested_place_checklist
from agent.prompting.assembly import assemble
from agent.prompting.compaction import split_recent_tool_turns
from agent.prompting.metrics import BUDGET_RATIOS, ContextReport
from agent.prompting.route_context import project_route_context
from agent.prompting.selection import (
    capabilities_for_plan,
    effective_tool_capability,
    explicitly_requested_tool_names,
    pick_tool_names,
)
from agent.prompting.system import SYSTEM_PROMPT
from agent.runtime.finalization import _MemoryRun, active_reply_to
from agent.runtime.guard import RunGuard
from agent.runtime.state import _ContextInputs, _RunSetup, _ToolSelection
from agent.runtime.trace import Trace


def _prepare_run(
    *,
    query: str,
    registry: UnifiedRegistry,
    llm: LLMProvider | None,
    model: str | None,
    model_profile: str | None,
    max_steps: int | None,
    trace: Trace | None,
    tool_names: list[str] | None,
    memory: MemoryStore | None,
    session_id: str | None,
    user_id: str,
    started_monotonic: float | None,
    repair_enabled: bool = True,
) -> _RunSetup:
    """Resolve provider, memory context, guard and the canonical message list."""

    owned_trace = trace is None
    trace = trace or Trace()
    try:
        if llm is None:
            from agent.llm.router import build_run_provider

            provider, model, selected_profile = build_run_provider(
                trace,
                profile_id=model_profile,
                model=model,
            )
        else:
            provider = llm
            model = model or settings.model_default or "default"
            selected_profile = None

        session_id = session_id or uuid.uuid4().hex[:12]
        memory_run: _MemoryRun | None = None
        profile = ""
        summary_text = ""
        previous_query = ""
        continuing_trip_clarification = False
        refers_back = bool(re.search(r"前面|刚才|之前|沿用|上一条", query))
        if memory is not None:
            memory.ensure_session(session_id, user_id)
            load_messages = getattr(memory, "load_messages", None)
            if callable(load_messages):
                raw_history = load_messages(session_id)
                history: list[dict] = []
                skipping_direct = False
                for item in raw_history:
                    role = item.get("role")
                    if role in {"system", "user"}:
                        skipping_direct = (
                            role == "user" and item.get("name") == DIRECT_TOOL_MESSAGE_NAME
                        )
                        if skipping_direct:
                            continue
                    elif skipping_direct:
                        continue
                    history.append(item)
                previous_query = next(
                    (str(item.get("content") or "") for item in reversed(history) if is_user_request(item)),
                    "",
                )
                resolved_query = query if "\n本次补充：" in query else resolve_followup(query, history)
                continuing_trip_clarification = awaiting_trip_details(history) and resolved_query != query
                query = resolved_query
            profile_items = memory.search(user_id, limit=6, record_hit=True)
            profile, summary_text = render_memory_context(
                profile_items,
                memory.get_summary(session_id),
                budget_chars=settings.memory_inject_budget,
                query=query,
            )
            memory_run = _MemoryRun(memory, session_id, user_id, provider, model)
    except Exception:
        if owned_trace:
            trace.close()
        raise

    reply_ctx = active_reply_to.get()
    if isinstance(reply_ctx, dict) and (reply_ctx.get("summary") or reply_ctx.get("item_label")):
        r_persona = str(reply_ctx.get("persona") or reply_ctx.get("tool") or "工具卡片")
        r_detail = str(reply_ctx.get("item_label") or reply_ctx.get("summary") or "")[:200]
        reply_note = (
            f"用户正在回复【{r_persona}】结果卡片（{r_detail}）。"
            "请结合该引用内容针对性修改或补充行程，不必重新询问已确认的出发地、日期与景点。"
        )
        summary_text = f"{summary_text}\n{reply_note}".strip() if summary_text else reply_note

    guard = RunGuard(max_steps=max_steps, started_monotonic=started_monotonic, repair_enabled=repair_enabled)
    from agent.integrations.research_policy import allowed_research_tool

    available_tool_names = (
        sorted(set(tool_names) & set(registry.names))
        if tool_names is not None
        else registry.names
    )
    available_tool_names = [name for name in available_tool_names if allowed_research_tool(name, query)]
    # The checklist rides in the system message so no synthetic user turn is
    # persisted into history or memory.
    checklist = requested_place_checklist(query, previous_query if refers_back else "")
    messages: list[dict] = [
        {"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{checklist}" if checklist else SYSTEM_PROMPT},
        {"role": "user", "name": "user_request", "content": query},
    ]
    trace.event(
        "run_start",
        query=query,
        user_id=user_id,
        model=model,
        model_profile=selected_profile,
        llm_provider=getattr(provider, "name", None),
        max_steps=guard.max_steps,
        tools_count=len(available_tool_names),
    )
    if memory is not None:
        trace.event(
            "memory_loaded",
            session_id=session_id,
            profile_chars=len(profile),
            summary_chars=len(summary_text),
        )
    return _RunSetup(
        trace=trace,
        provider=provider,
        model=model,
        guard=guard,
        candidates=AnswerCandidates(),
        messages=messages,
        memory_run=memory_run,
        available_tool_names=available_tool_names,
        profile=profile,
        summary_text=summary_text,
        continuing_trip_clarification=continuing_trip_clarification,
    )


def _select_tools(
    *,
    query: str,
    registry: UnifiedRegistry,
    plan: TaskPlan | None,
    setup: _RunSetup,
    tool_names: list[str] | None,
    available_tool_names: list[str],
) -> _ToolSelection:
    """Pick the tool schemas and context budget inputs for the run."""

    trace = setup.trace
    intent_capabilities = capabilities_for_plan(plan, query)
    explicitly_requested = explicitly_requested_tool_names(query, available_tool_names)
    explicitly_requested.update(_required_travel_research_tools(query, registry))
    if plan is not None:
        active = {
            item.capability for item in plan.steps if item.status != StepStatus.deferred
        }
        for capability, preferred in (
            ("weather", ("open_meteo__weather_forecast", "open_meteo__gfs_forecast")),
            ("route", ("data__amap_route",)),
        ):
            if capability in active:
                name = next(
                    (name for name in preferred if name in available_tool_names), None
                )
                if name:
                    explicitly_requested.add(name)
    plan_capabilities = capabilities_for_plan(plan, query)
    if plan is not None:
        plan_capabilities.update(
            step.capability for step in plan.steps if step.capability
        )
    if tool_names is None:
        selected_tool_names = pick_tool_names(
            registry,
            plan_capabilities,
            extra_always=sorted(explicitly_requested),
        )
    else:
        selected_tool_names = available_tool_names
    # Final submission performs the same checks, so no duplicate full schema is needed.
    selected_tool_names = [
        name
        for name in selected_tool_names
        if name in available_tool_names and (name != "local__validate_itinerary" or name in explicitly_requested)
    ]
    if plan is not None:
        deferred_capabilities = {
            item.capability for item in plan.steps if item.status == StepStatus.deferred
        }
        selected_tool_names = [
            name
            for name in selected_tool_names
            if name in explicitly_requested
            or effective_tool_capability(name, registry.get(name)[0].capability)
            not in deferred_capabilities
        ]
    tools = registry.tool_schemas(selected_tool_names)
    initial_tools_dropped = tuple(
        name for name in available_tool_names if name not in set(selected_tool_names)
    )
    system_prompt = (
        str(setup.messages[0].get("content") or SYSTEM_PROMPT)
        if setup.messages and setup.messages[0].get("role") == "system"
        else SYSTEM_PROMPT
    )
    context_inputs = _ContextInputs(
        system_prompt=system_prompt,
        profile_text=setup.profile,
        summary_text=setup.summary_text,
        initial_tools_dropped=initial_tools_dropped,
        required_tool_names=tuple(sorted(explicitly_requested)),
    )
    trace.event(
        "tools_trimmed",
        phase="intent" if tool_names is None else "explicit",
        capabilities=sorted(intent_capabilities),
        kept=len(tools),
        total=len(available_tool_names),
        dropped=list(initial_tools_dropped),
        explicitly_requested=sorted(explicitly_requested),
    )
    return _ToolSelection(tools=tools, context_inputs=context_inputs)


def _assemble_request_context(
    messages: list[dict],
    tools: list[dict[str, Any]],
    inputs: _ContextInputs,
    provider: LLMProvider,
    trace: Trace,
    *,
    step: int,
    forced_partial: bool = False,
    candidates: AnswerCandidates | None = None,
    validate_messages: Callable[..., Any],
) -> tuple[list[dict], list[dict[str, Any]], ContextReport]:
    """Compile a bounded model view while retaining canonical run messages."""

    provider_limit = int(
        getattr(provider, "max_context_tokens", settings.context_budget)
        or settings.context_budget
    )
    budget = min(settings.context_budget, provider_limit)
    view = candidates.project(messages) if candidates else messages
    view = project_route_context(view, max_tokens=int(budget * BUDGET_RATIOS["latest"]))
    history, latest_results = split_recent_tool_turns(view[1:])
    prepare_tools = getattr(provider, "prepare_context_tools", None)
    context_tools = prepare_tools(tools) if prepare_tools else tools
    request_messages, report = assemble(
        system_prompt=inputs.system_prompt,
        profile_text=inputs.profile_text,
        summary_text=inputs.summary_text,
        tool_schemas=context_tools,
        history=history,
        latest_results=latest_results,
        budget=budget,
        tools_dropped=list(inputs.initial_tools_dropped),
        required_tool_names=set(inputs.required_tool_names),
    )
    retained = set(report.kept_tool_names)
    request_tools = [
        tool
        for tool in tools
        if str((tool.get("function") or {}).get("name") or "") in retained
    ]
    dropped_now = sorted(
        {str((tool.get("function") or {}).get("name") or "") for tool in tools}
        - {
            str((tool.get("function") or {}).get("name") or "")
            for tool in request_tools
        }
    )
    if dropped_now:
        trace.event(
            "tools_trimmed",
            phase="budget",
            kept=len(request_tools),
            total=len(tools),
            dropped=dropped_now,
        )
    trace.event(
        "context_assembled",
        step=step,
        forced_partial=forced_partial,
        **report.as_dict(),
    )
    validate_messages(request_messages)
    return request_messages, request_tools, report
