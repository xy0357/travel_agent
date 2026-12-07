"""Compact, budgeted rendering of Stage 6 memory."""

from __future__ import annotations

from typing import Any

from agent.memory.store import MemoryItem
from agent.planning.intent import CITY_RE, parse_intent
from agent.planning.requests import destination_mismatch


def render_summary(summary: dict[str, Any] | None, budget_chars: int = 800) -> str:
    if not summary or budget_chars <= 0:
        return ""
    lines = ["【本次会话已确认的信息】"]
    if summary.get("goal"):
        lines.append(f"目标：{summary['goal']}")
    for decision in (summary.get("decisions") or [])[:4]:
        if isinstance(decision, dict) and decision.get("what"):
            why = f"（{decision.get('why')}）" if decision.get("why") else ""
            lines.append(f"已定：{decision['what']}{why}")
    for fact in (summary.get("facts_gathered") or [])[:6]:
        lines.append(f"已知：{fact}")
    for thread in (summary.get("open_threads") or [])[:3]:
        lines.append(f"待解决：{thread}")
    constraints = summary.get("constraints") or {}
    if isinstance(constraints, dict):
        parts = [f"{key}：{value}" for key, value in constraints.items() if value]
        if parts:
            lines.append("约束：" + "；".join(parts))
    return "\n".join(lines)[:budget_chars]


def render_profile(items: list[MemoryItem], budget_chars: int = 300) -> str:
    if not items or budget_chars <= 0:
        return ""
    lines = ["【用户画像】"]
    for item in items[:6]:
        tag = "（用户明示）" if item.source in {"user_stated", "user_manual"} else "（推断）"
        lines.append(f"- {item.content}{tag}")
    return "\n".join(lines)[:budget_chars]


def render_memory_context(
    items: list[MemoryItem],
    summary: dict[str, Any] | None,
    *,
    budget_chars: int,
    query: str = "",
) -> tuple[str, str]:
    """Return profile and recap with one shared hard character budget."""

    if budget_chars <= 0:
        return "", ""
    slots = parse_intent(query)
    if CITY_RE.search(str(slots.get("destination") or "")):
        places = set(CITY_RE.findall(str(slots.get("destination")))) | set(CITY_RE.findall(str(slots.get("origin") or "")))
        items = [item for item in items if not (
            item.category == "constraint" and set(CITY_RE.findall(item.content)) - places
        )]
        goal = str((summary or {}).get("goal") or "")
        if CITY_RE.search(goal) and destination_mismatch(query, goal):
            summary = None
    profile_budget = min(300, max(0, budget_chars // 3))
    profile = render_profile(items, profile_budget)
    remaining = max(0, budget_chars - len(profile))
    recap = render_summary(summary, remaining)
    return profile, recap
