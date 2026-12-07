"""本地模型的取数预算、当前阶段工具过滤与地理编码回退。"""

import json
from typing import Any

from agent.config import settings
from agent.integrations.registry import UnifiedRegistry
from agent.planning.binding import _ready_plan_capabilities, entry_capability
from agent.planning.intent import parse_intent
from agent.planning.models import StepStatus, TaskPlan
from agent.runtime import REVISE_TOOL
from agent.runtime.trace import Trace


def _local_travel_cutoff(
    *,
    provider_name: str,
    repairing: bool,
    plan: TaskPlan | None,
    local_ready: bool,
    elapsed_ms: int,
    remaining_s: float,
) -> tuple[bool, bool]:
    """Return whether local travel research should stop and final submission be forced."""
    is_local_travel = provider_name == "ollama" and not repairing
    bounded_research_done = bool(
        plan is not None
        and plan.constraints.get("researched_tools")
        and all(step.capability in {"poi", "route", "research", "social"} for step in plan.uncovered())
    )
    collection_expired = (
        is_local_travel
        and plan is not None
        and (
            bounded_research_done
            or elapsed_ms >= settings.ollama_research_timeout_s * 1_000
            or remaining_s <= settings.ollama_finalization_reserve_s
        )
    )
    force_final = is_local_travel and (
        local_ready
        or (plan is not None and (not plan.uncovered() or collection_expired))
        or remaining_s <= settings.ollama_finalization_reserve_s
    )
    return collection_expired, force_final


def _skip_remaining_steps(plan: TaskPlan, trace: Trace) -> None:
    """Mark every uncovered step as skipped once the local collection budget ends."""

    for pending in plan.uncovered():
        pending.status = StepStatus.skipped
        pending.notes = (
            "本地必查资料阶段已结束，该项保留待确认；具体点位和路线由行程草稿后的地图补查核验，不继续重复查询。"
        )
        trace.event(
            "plan_step_update", step_id=pending.id, status="skipped", note=pending.notes
        )


def _active_tools_for_step(
    *,
    tools: list[dict],
    plan: TaskPlan | None,
    registry: UnifiedRegistry,
    provider_name: str,
    repairing: bool,
    has_candidates: bool,
    messages: list[dict],
    query: str,
    local_collection_expired: bool,
    local_ready: bool,
) -> tuple[bool, list[dict]]:
    """Narrow the tool list for the current step; returns ``(local_travel, tools)``.

    Repair turns only expose ``revise_answer``.  Local models additionally get
    the capabilities of the plan steps that are ready right now, so a weak model
    cannot jump ahead to routes before places are geocoded.
    """

    active_tools = (
        [tool for tool in tools if tool["function"]["name"] == REVISE_TOOL]
        if repairing
        else tools
    )
    if not repairing and provider_name == "ollama" and not has_candidates:
        active_tools = [
            tool for tool in active_tools if tool["function"]["name"] != REVISE_TOOL
        ]
    local_travel = provider_name == "ollama" and bool(
        (plan is not None and plan.constraints.get("days"))
        or parse_intent(query).get("days")
    )
    researched = set(plan.constraints.get("researched_tools", [])) if plan is not None else set()
    if not local_travel:
        researched.clear()
    if researched:
        active_tools = [
            tool for tool in active_tools if tool["function"]["name"] not in researched
        ]
    if not local_travel or repairing:
        return local_travel, active_tools

    active_tools = [
        tool
        for tool in active_tools
        if tool["function"]["name"] not in {"local__calculate", "local__date_math"}
    ]
    if plan is not None and not local_collection_expired and not local_ready:
        active_tools = _limit_tools_to_ready_capabilities(
            active_tools, plan, registry, messages
        )
    return local_travel, active_tools


def _limit_tools_to_ready_capabilities(
    active_tools: list[dict],
    plan: TaskPlan,
    registry: UnifiedRegistry,
    messages: list[dict],
) -> list[dict]:
    """Keep only tools whose capability matches a currently ready plan step."""

    ready_capabilities = _ready_plan_capabilities(plan)
    if "geo" in ready_capabilities:
        active_tools = _prefer_working_geocoder(active_tools, registry, messages)
    pending_capabilities = ready_capabilities
    if "geo" in pending_capabilities:
        pending_capabilities = {"geo"}
    elif "route" in pending_capabilities:
        pending_capabilities.discard("search")
    active_tools = [
        tool
        for tool in active_tools
        if tool["function"]["name"].startswith("local__")
        or entry_capability(registry, tool["function"]["name"]) in pending_capabilities
    ]
    if "search" not in pending_capabilities:
        active_tools = [
            tool
            for tool in active_tools
            if tool["function"]["name"] != "local__read_artifact"
        ]
    return active_tools


def _prefer_working_geocoder(
    active_tools: list[dict],
    registry: UnifiedRegistry,
    messages: list[dict],
) -> list[dict]:
    """Expose routes only after places resolve, and swap in the fallback geocoder.

    Route planning stays hidden while a ``geo`` step is still ready, and when the
    primary geocoder already failed the fallback geocoder becomes the only choice.
    """

    active_tools = [
        tool
        for tool in active_tools
        if entry_capability(registry, tool["function"]["name"]) != "route"
    ]
    amap_failed = any(
        envelope.get("tool") == "data__amap_geocode" and not envelope.get("ok")
        for envelope in _tool_envelopes(messages)
    )
    geocoder = "open_meteo__geocoding" if amap_failed else "data__amap_geocode"
    if any(tool["function"]["name"] == geocoder for tool in active_tools):
        active_tools = [
            tool
            for tool in active_tools
            if entry_capability(registry, tool["function"]["name"]) != "geo"
            or tool["function"]["name"] == geocoder
        ]
    return active_tools


def _tool_envelopes(tool_messages: list[dict]) -> list[dict[str, Any]]:
    envelopes: list[dict[str, Any]] = []
    for message in tool_messages:
        try:
            value = json.loads(message.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(value, dict):
            envelopes.append(value)
    return envelopes
