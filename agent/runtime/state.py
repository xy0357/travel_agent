"""一次运行的共享类型与显式回调依赖。"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from agent.itinerary.repairs import AnswerCandidates
from agent.llm.base import LLMProvider
from agent.planning.models import TaskPlan
from agent.runtime.finalization import _MemoryRun
from agent.runtime.guard import RunGuard
from agent.runtime.trace import Trace


@dataclass(frozen=True)
class _ContextInputs:
    system_prompt: str
    profile_text: str
    summary_text: str
    initial_tools_dropped: tuple[str, ...] = ()
    required_tool_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class _RunSetup:
    """Per-run collaborators resolved once before the loop starts."""

    trace: Trace
    provider: LLMProvider
    model: str
    guard: RunGuard
    candidates: AnswerCandidates
    messages: list[dict]
    memory_run: _MemoryRun | None
    available_tool_names: list[str]
    profile: str
    summary_text: str
    continuing_trip_clarification: bool = False


@dataclass(frozen=True)
class _PlanningOutcome:
    plan: TaskPlan | None
    rule_planned: bool
    available_capabilities: set[str]
    early_result: dict | None = None


@dataclass(frozen=True)
class _ToolSelection:
    tools: list[dict]
    context_inputs: _ContextInputs


@dataclass(frozen=True)
class RunHooks:
    """Per-run collaborators supplied by the public compatibility entry point."""

    active_tools_for_step: Callable[..., Any]
    append_repair_prompt: Callable[..., Any]
    assemble_request_context: Callable[..., Any]
    budget_partial: Callable[..., Any]
    complete_with_progress: Callable[..., Awaitable[Any]]
    finish: Callable[..., Any]
    finish_repair_limit: Callable[..., Awaitable[Any]]
    finish_terminal_step: Callable[..., Awaitable[Any]]
    force_partial_answer: Callable[..., Awaitable[Any]]
    inject_coverage: Callable[..., Any]
    interrupted_answer: Callable[..., Any]
    is_terminal: Callable[..., Any]
    local_travel_cutoff: Callable[..., Any]
    maybe_replan: Callable[..., Awaitable[Any]]
    plan_phase: Callable[..., Awaitable[Any]]
    prepare_run: Callable[..., Any]
    run_end_fields: Callable[..., Any]
    run_tool_calls: Callable[..., Awaitable[Any]]
    select_tools: Callable[..., Any]
    should_block_submit: Callable[..., Any]
    skip_remaining_steps: Callable[..., Any]
    skip_routes_for_fallback_geocoding: Callable[..., Any]
    tool_envelopes: Callable[..., Any]
    append_tool_turn: Callable[..., Any]
    validate_messages: Callable[..., Any]
