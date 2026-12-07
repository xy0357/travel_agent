"""计划步骤与实际工具调用、覆盖度及天气日期绑定。"""

from __future__ import annotations

from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from agent.config import settings
from agent.integrations.registry import UnifiedRegistry, parse_arguments
from agent.planning.intent import is_travel_request, parse_intent
from agent.planning.models import PlanStep, StepStatus, TaskPlan
from agent.prompting.selection import effective_tool_capability
from agent.runtime import FORCE_TOOL
from agent.runtime.trace import Trace


def _assign_plan_steps(
    calls: list[dict],
    registry: UnifiedRegistry,
    plan: TaskPlan | None,
    trace: Trace,
) -> dict[str, str]:
    if plan is None:
        return {}
    available = plan.ready_steps()
    assignments: dict[str, str] = {}
    for call in calls:
        call_id = call.get("id")
        name = (call.get("function") or {}).get("name")
        if not call_id or not name or name == FORCE_TOOL:
            continue
        entry = registry.get(name)
        if entry is None:
            continue
        spec = entry[0]
        selected = next((item for item in available if name in item.tool_hint), None)
        capability = _plan_capability(name, spec.capability)
        if selected is None and capability:
            selected = next(
                (item for item in available if item.capability == capability), None
            )
        if selected is None:
            continue
        available.remove(selected)
        selected.status = StepStatus.running
        selected.attempts += 1
        assignments[str(call_id)] = selected.id
        trace.event(
            "plan_step_update",
            step_id=selected.id,
            status=selected.status.value,
            attempts=selected.attempts,
            tool=name,
        )
    return assignments


def _plan_capability(name: str, default: str) -> str:
    return effective_tool_capability(name, default)


def entry_capability(registry: UnifiedRegistry, name: str) -> str:
    entry = registry.get(name)
    return effective_tool_capability(name, entry[0].capability) if entry else ""


def _ready_plan_capabilities(plan: TaskPlan) -> set[str]:
    """Limit local-model tool choices to plan steps whose dependencies are done."""
    return {step.capability for step in plan.ready_steps() if step.capability}


def _update_plan_step(
    plan: TaskPlan, step_id: str, envelope: dict[str, Any], trace: Trace
) -> None:
    item = next((step for step in plan.steps if step.id == step_id), None)
    if item is None:
        return
    error = envelope.get("error") or {}
    if error.get("code") == "TOOL_NOT_AVAILABLE_THIS_PHASE":
        item.status = StepStatus.pending
        item.notes = "前置步骤尚未完成，等待下一取数阶段。"
    elif envelope.get("ok"):
        item.status = StepStatus.done
        item.notes = "工具调用成功"
        item.result_ref = (envelope.get("meta") or {}).get("ref")
    elif error.get("retryable") and item.attempts < settings.plan_step_max_attempts:
        item.status = StepStatus.pending
        item.notes = str(error.get("message") or "工具调用失败，可重试")
    else:
        item.status = StepStatus.failed
        item.notes = str(error.get("message") or "工具调用失败")
    trace.event(
        "plan_step_update",
        step_id=item.id,
        status=item.status.value,
        attempts=item.attempts,
        error_code=error.get("code"),
        result_ref=item.result_ref,
    )


def _capture_server_handles(plan: TaskPlan, envelope: dict[str, Any]) -> None:
    meta = envelope.get("meta") or {}
    handles = meta.get("server_handles")
    if isinstance(handles, dict):
        plan.server_handles.update(
            {str(key): str(value) for key, value in handles.items()}
        )
    handle = meta.get("server_handle")
    if handle is not None:
        plan.server_handles[str(envelope.get("tool") or "unknown")] = str(handle)


def _trace_implicit_dependencies(calls: list[dict], trace: Trace, step: int) -> None:
    call_ids = {str(call.get("id")) for call in calls if call.get("id")}
    arguments = [
        str((call.get("function") or {}).get("arguments") or "") for call in calls
    ]
    warnings: list[str] = []
    for index, raw in enumerate(arguments):
        referenced = sorted(call_id for call_id in call_ids if call_id in raw)
        if referenced:
            warnings.append(f"call[{index}] 参数引用同轮 call id: {referenced}")

    seen_handles: dict[str, int] = {}
    for index, call in enumerate(calls):
        for handle in _argument_handles(
            parse_arguments((call.get("function") or {}).get("arguments"))
        ):
            previous = seen_handles.get(handle)
            if previous is not None:
                warnings.append(f"call[{previous}] 与 call[{index}] 共享 server_handle")
            else:
                seen_handles[handle] = index
    for warning in warnings:
        trace.event("dependency_warning", step=step, detail=warning)


def _bind_weather_reference_date(
    spec: Any, args: dict[str, Any], plan: TaskPlan
) -> dict[str, Any]:
    """Bind date-shaped weather arguments to the plan's explicit sample date."""

    sample_date = (
        plan.constraints.get("weather_sample_date")
        if not plan.constraints.get("start_date")
        else None
    )
    target_date = plan.constraints.get("start_date") or sample_date
    properties = spec.parameters.get("properties", {})
    if not isinstance(properties, dict):
        return args

    bound = dict(args)
    if target_date and "date" in properties:
        bound["date"] = target_date
    if target_date and "start_date" in properties:
        bound["start_date"] = target_date
    if sample_date and "end_date" in properties and "start_date" in properties:
        bound["end_date"] = sample_date
    elif target_date and "end_date" in properties and "start_date" in properties:
        from datetime import date, datetime, timedelta

        from agent.itinerary.time_slots import shanghai_tz

        end_date = plan.constraints.get("end_date")
        if not end_date and plan.constraints.get("days"):
            try:
                end_date = (
                    date.fromisoformat(str(target_date))
                    + timedelta(days=int(plan.constraints["days"]) - 1)
                ).isoformat()
            except (TypeError, ValueError):
                end_date = None
        if end_date:
            try:
                cur_raw = plan.constraints.get("current_date")
                today = (
                    date.fromisoformat(str(cur_raw))
                    if cur_raw
                    else datetime.now(shanghai_tz()).date()
                )
                start_dt = date.fromisoformat(str(target_date))
                end_dt = date.fromisoformat(str(end_date))
                max_end = today + timedelta(days=14)
                if start_dt <= max_end and end_dt > max_end:
                    end_date = max(start_dt, max_end).isoformat()
            except (TypeError, ValueError):
                pass
            bound["end_date"] = end_date
    if getattr(spec, "namespace", "") == "open_meteo" and (
        bound.get("start_date") or bound.get("end_date")
    ):
        bound.pop("forecast_days", None)
        bound.pop("past_days", None)
    if (
        getattr(spec, "namespace", "") == "open_meteo"
        and plan.constraints.get("days")
        and "daily" in properties
        and not any(
            word in plan.goal for word in ("逐小时", "每小时", "当前天气", "实时天气")
        )
    ):
        bound["daily"] = bound.get("daily") or [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "weather_code",
        ]
        for unused in (
            "hourly",
            "minutely_15",
            "current",
            "current_weather",
            "forecast_hours",
        ):
            bound.pop(unused, None)
    return bound


def _normalize_weather_timezone(args: dict[str, Any]) -> dict[str, Any]:
    """Keep forecast dates aligned to China time and replace invalid model aliases."""
    timezone = args.get("timezone")
    if not isinstance(timezone, str) or not timezone.strip():
        return {**args, "timezone": "Asia/Shanghai"}
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        return {**args, "timezone": "Asia/Shanghai"}
    return args


def _argument_handles(value: Any) -> list[str]:
    handles: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if "handle" in str(key).lower() and isinstance(item, (str, int)):
                handles.append(str(item))
            else:
                handles.extend(_argument_handles(item))
    elif isinstance(value, list):
        for item in value:
            handles.extend(_argument_handles(item))
    return handles


def _coverage_key(plan: TaskPlan) -> tuple[tuple[str, str], ...]:
    return tuple(
        (item.id, item.status.value)
        for item in plan.uncovered()
        if item.capability != "validate"
    )


def _should_block_submit(
    plan: TaskPlan,
    coverage_prompted: set[tuple[tuple[str, str], ...]],
    *,
    unconfirmed: list[str] | None = None,
    available_capabilities: set[str] | None = None,
) -> bool:
    def explicitly_deferred(item: PlanStep) -> bool:
        if not isinstance(unconfirmed, list):
            return False
        missing_date = (
            item.capability == "rail" and not plan.constraints.get("start_date")
        ) or (
            item.capability == "weather"
            and not (
                plan.constraints.get("start_date")
                or plan.constraints.get("weather_sample_date")
            )
        )
        unavailable = (
            available_capabilities is not None
            and bool(item.capability)
            and item.capability not in available_capabilities | {"validate"}
        )
        return any(
            isinstance(note, str)
            and (
                item.goal in note
                or note.startswith((f"{item.id}：", f"{item.id}:", f"{item.id} "))
            )
            and (
                (
                    missing_date
                    and any(
                        reason in note
                        for reason in (
                            "日期未定",
                            "日期未知",
                            "未提供出行日期",
                            "缺少日期",
                            "行期未定",
                        )
                    )
                )
                or (
                    unavailable
                    and any(
                        reason in note
                        for reason in (
                            "未提供",
                            "不可用",
                            "缺少工具",
                            "无法查询",
                            "未能核验",
                        )
                    )
                )
            )
            for note in unconfirmed
        )

    done = {
        item.id
        for item in plan.steps
        if item.status in {StepStatus.done, StepStatus.deferred}
    }
    unattempted = any(
        item.status == StepStatus.pending
        and item.attempts == 0
        and item.capability != "validate"
        and set(item.depends_on) <= done
        and not explicitly_deferred(item)
        for item in plan.steps
    )
    key = _coverage_key(plan)
    return unattempted or (bool(key) and key not in coverage_prompted)


def _required_travel_research_tools(query: str, registry: UnifiedRegistry) -> set[str]:
    """Pin required travel research tools so intent trimming cannot hide them."""

    text = query.lower()
    slots = parse_intent(query)
    is_trip_plan = is_travel_request(query, slots)
    if not is_trip_plan:
        return set()

    required = {
        spec.external_name
        for spec in registry.specs()
        if spec.namespace == "rednote"
        and any(word in spec.real_name.lower() for word in ("search", "note"))
    }
    required.update(
        spec.external_name
        for spec in registry.specs()
        if spec.external_name == "data__amap_geocode"
    )
    required.update(
        spec.external_name
        for spec in registry.specs()
        if spec.external_name == "open_meteo__geocoding"
    )
    if any(word in text for word in ("天气", "气温", "降雨")):
        required.update(
            name for name in ("open_meteo__weather_forecast",) if registry.get(name)
        )
    has_intercity_route = (
        "从" in query and any(word in query for word in ("去", "到", "前往"))
    ) or any(word in query for word in ("跨城", "往返", "返程"))
    if slots.get("origin") and slots.get("destination"):
        has_intercity_route = has_intercity_route or (
            slots["origin"].removesuffix("市")
            != slots["destination"].removesuffix("市")
        )
    if has_intercity_route:
        rail_ticket_tools = {
            spec.external_name
            for spec in registry.specs()
            if spec.namespace == "rail"
            and any(
                word in spec.real_name.lower()
                for word in ("ticket", "train", "search", "query")
            )
            and "date" not in spec.real_name.lower()
        }
        required.update(rail_ticket_tools)
    from agent.integrations.research_policy import allowed_research_tool

    return {name for name in required if allowed_research_tool(name, query)}


def _inject_coverage(
    messages: list[dict],
    plan: TaskPlan,
    prompted: set[tuple[tuple[str, str], ...]],
    trace: Trace,
) -> None:
    key = _coverage_key(plan)
    if not key:
        trace.event("coverage_check", uncovered=[], injected=False)
        return
    if key in prompted:
        return
    prompted.add(key)
    uncovered = [
        f"{item.id}：{item.goal}"
        for item in plan.uncovered()
        if item.capability != "validate"
    ]
    messages.append(
        {
            "role": "user", "name": "internal_feedback",
            "content": (
                "以下信息尚未获取："
                + "；".join(uncovered)
                + "。请尝试补取一次；若确认无法获取，请在 unconfirmed 中如实说明后再提交。"
                "日期未定时不猜测示意日期；系统已标为 deferred 的铁路和天气项会自动写入待确认。"
                "本次未提供对应取数能力的事项也应逐项写出完整目标及‘工具未提供’原因，不能声称已核验。"
            ),
        }
    )
    trace.event("coverage_check", uncovered=uncovered, injected=True)


def _skip_routes_for_fallback_geocoding(
    plan: TaskPlan, envelopes: list[dict[str, Any]], trace: Trace
) -> None:
    if not any(
        envelope.get("tool") == "open_meteo__geocoding" and envelope.get("ok")
        for envelope in envelopes
    ):
        return
    geo_step_ids = {
        step.id
        for step in plan.steps
        if step.capability == "geo" and step.status == StepStatus.done
    }
    for step in plan.steps:
        if step.capability != "route" or step.status != StepStatus.pending:
            continue
        if not geo_step_ids.intersection(step.depends_on):
            continue
        step.status = StepStatus.skipped
        step.notes = (
            "仅取得 Open-Meteo 经纬度，不能直接用于高德路线规划；市内路线保留待确认。"
        )
        trace.event(
            "plan_step_update",
            step_id=step.id,
            status=step.status.value,
            detail=step.notes,
        )
