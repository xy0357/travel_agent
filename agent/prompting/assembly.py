"""按预算组装一次模型请求上下文。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent.config import settings
from agent.prompting.compaction import (
    _compact_history,
    _drop_optional_schema,
    _sanitize_note_context,
    _shrink_text,
    _slim_system_prompt,
    compact_tool_results,
)
from agent.prompting.metrics import (
    BUDGET_RATIOS,
    ContextReport,
    _build_messages,
    _copy_messages,
    _report,
    _tool_tokens,
)

DEGRADATION_ORDER = (
    "externalized_results",
    "structured_history_recap",
    "memory_injection",
    "tool_schemas",
    "system_examples",
)


@dataclass
class _ViewState:
    """Mutable working view of what will be sent to the model."""

    system_prompt: str
    profile: str
    summary: str
    schemas: list[dict[str, Any]]
    history: list[dict[str, Any]]
    latest: list[dict[str, Any]]
    dropped: list[str]
    compaction_count: int = 0

    def report(self, budget: int) -> ContextReport:
        return _report(
            self.system_prompt,
            self.profile,
            self.summary,
            self.schemas,
            self.history,
            self.latest,
            budget,
            self.dropped,
            self.compaction_count,
        )

    def recount(self, budget: int) -> ContextReport:
        report = self.report(budget)
        report.compressed = True
        return report


def _resolve_limits(
    budget: int | None, compact_threshold: float | None, max_compactions: int | None
) -> tuple[int, float, int]:
    """Apply settings defaults and reject impossible budgets up front."""

    budget = settings.context_budget if budget is None else budget
    if budget <= 0:
        raise ValueError("context budget 必须为正数")
    threshold = (
        settings.compact_threshold if compact_threshold is None else compact_threshold
    )
    if not 0 < threshold < 1:
        raise ValueError("compact threshold 必须在 0 与 1 之间")
    max_compactions = (
        settings.max_compactions if max_compactions is None else max_compactions
    )
    if max_compactions < 0:
        raise ValueError("max_compactions 不能为负数")
    return int(budget), threshold, max_compactions


def assemble(
    *,
    system_prompt: str,
    profile_text: str,
    summary_text: str,
    tool_schemas: list[dict[str, Any]],
    history: list[dict[str, Any]],
    latest_results: list[dict[str, Any]],
    budget: int | None = None,
    compact_threshold: float | None = None,
    max_compactions: int | None = None,
    tools_dropped: list[str] | None = None,
    required_tool_names: set[str] | None = None,
) -> tuple[list[dict[str, Any]], ContextReport]:
    """Assemble a bounded request view without mutating canonical messages."""

    budget, threshold, max_compactions = _resolve_limits(
        budget, compact_threshold, max_compactions
    )
    state = _ViewState(
        system_prompt=system_prompt,
        profile=profile_text,
        summary=summary_text,
        schemas=list(tool_schemas),
        history=_copy_messages(history),
        latest=_copy_messages(latest_results),
        dropped=list(dict.fromkeys(tools_dropped or [])),
    )
    _sanitize_note_context(state.history)
    _sanitize_note_context(state.latest)
    required_tools = set(required_tool_names or ())
    limit = int(budget * threshold)

    _trim_oversized_tools(state, budget, required_tools)
    report = _shrink_to_limit(
        state,
        state.report(budget),
        budget=budget,
        limit=limit,
        max_compactions=max_compactions,
        required_tools=required_tools,
    )
    report.compressed = report.compressed or state.compaction_count > 0
    messages = _build_messages(
        state.system_prompt,
        state.profile,
        state.summary,
        state.history,
        state.latest,
    )
    return messages, report


def _trim_oversized_tools(
    state: _ViewState, budget: int, required_tools: set[str]
) -> None:
    """Enforce the tools slice separately from the whole-prompt budget.

    Intent selection has already reduced the registry.  This second pass stops a
    short prompt from hiding oversized MCP schemas behind an underused window.
    """

    tool_limit = int(budget * BUDGET_RATIOS["tools"])
    while _tool_tokens(state.schemas) > tool_limit:
        retained, removed = _drop_optional_schema(state.schemas, required_tools)
        if not removed:
            break
        state.schemas = retained
        state.dropped.extend(removed)


def _shrink_to_limit(
    state: _ViewState,
    report: ContextReport,
    *,
    budget: int,
    limit: int,
    max_compactions: int,
    required_tools: set[str],
) -> ContextReport:
    """Shrink in a fixed order until the view fits, or nothing else can go."""

    history_compacted = False
    system_slimmed = False
    while report.total_tokens > limit:
        report.compressed = True
        if not history_compacted and state.compaction_count < max_compactions:
            compacted, changed = _compact_history(
                state.history, keep_recent_tool_turns=0
            )
            history_compacted = True
            if changed:
                state.history = compacted
                state.compaction_count += 1
                report = state.recount(budget)
                continue
        if state.summary:
            state.summary = _shrink_text(state.summary)
            report = state.recount(budget)
            continue
        if state.profile:
            state.profile = _shrink_text(state.profile)
            report = state.recount(budget)
            continue
        retained, removed = _drop_optional_schema(state.schemas, required_tools)
        if removed:
            state.schemas = retained
            state.dropped.extend(removed)
            report = state.recount(budget)
            continue
        if not system_slimmed:
            slimmed = _slim_system_prompt(state.system_prompt)
            system_slimmed = True
            if slimmed != state.system_prompt:
                state.system_prompt = slimmed
                report = state.recount(budget)
                continue
        latest_limit = max(0, limit - report.total_tokens + report.breakdown["latest"])
        bounded = compact_tool_results(state.latest, latest_limit)
        if bounded != state.latest:
            state.latest = bounded
            report = state.recount(budget)
            continue
        break
    return report
