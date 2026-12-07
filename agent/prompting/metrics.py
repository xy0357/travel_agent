"""Token估算、预算报告和消息组装辅助。"""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from agent.planning.messages import is_user_request

# Ratios describe competition for a model window. ``reserve`` is held back for
# generation and protocol overhead, so it is not added to total_tokens.
BUDGET_RATIOS = {
    "system": 0.09,
    "tools": 0.17,
    "memory": 0.09,
    "history": 0.27,
    "latest": 0.15,
    "reserve": 0.23,
}


_DYNAMIC_PREFIX_PATTERN = re.compile(
    r"\b20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}:\d{2}(?::\d{2})?\b"
)


@dataclass
class ContextReport:
    """Measured context composition for one request to the model."""

    total_tokens: int = 0
    budget: int = 0
    breakdown: dict[str, int] = field(default_factory=dict)
    allocations: dict[str, int] = field(default_factory=dict)
    compressed: bool = False
    compaction_count: int = 0
    cache_prefix_tokens: int = 0
    tools_dropped: list[str] = field(default_factory=list)
    kept_tool_names: list[str] = field(default_factory=list)
    externalized: int = 0
    cache_warnings: list[str] = field(default_factory=list)

    def ratio(self, key: str) -> float:
        return self.breakdown.get(key, 0) / max(1, self.total_tokens)

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_tokens": self.total_tokens,
            "budget": self.budget,
            "breakdown": dict(self.breakdown),
            "allocations": dict(self.allocations),
            "compressed": self.compressed,
            "compaction_count": self.compaction_count,
            "cache_prefix_tokens": self.cache_prefix_tokens,
            "tools_dropped": list(self.tools_dropped),
            "kept_tool_names": list(self.kept_tool_names),
            "externalized": self.externalized,
            "cache_warnings": list(self.cache_warnings),
        }


def estimate_tokens(text: str) -> int:
    """Estimate tokens without an SDK dependency.

    Chinese characters are approximately one token each. Other characters are
    estimated at 3.5 characters per token, which is sufficient for budget
    decisions; provider usage remains the source of truth for billing.
    """

    if not text:
        return 0
    cjk = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    return int(cjk + (len(text) - cjk) / 3.5) + 1


def json_schema_text(tool: dict[str, Any]) -> str:
    return json.dumps(tool, ensure_ascii=False, separators=(",", ":"), default=str)


def _report(
    system_prompt: str,
    profile_text: str,
    summary_text: str,
    tool_schemas: list[dict[str, Any]],
    history: list[dict[str, Any]],
    latest_results: list[dict[str, Any]],
    budget: int,
    tools_dropped: list[str],
    compaction_count: int,
) -> ContextReport:
    breakdown = {
        "system": estimate_tokens(system_prompt),
        "tools": _tool_tokens(tool_schemas),
        "memory": estimate_tokens(profile_text) + estimate_tokens(summary_text),
        "history": _message_tokens(history),
        "latest": _message_tokens(latest_results),
    }
    report = ContextReport(
        total_tokens=sum(breakdown.values()),
        budget=budget,
        breakdown=breakdown,
        allocations={key: int(budget * ratio) for key, ratio in BUDGET_RATIOS.items()},
        compaction_count=compaction_count,
        cache_prefix_tokens=(
            estimate_tokens(_combine_system(system_prompt, profile_text))
            + breakdown["tools"]
        ),
        tools_dropped=list(dict.fromkeys(tools_dropped)),
        kept_tool_names=sorted(_schema_name(item) for item in tool_schemas),
        externalized=_externalized_count(history + latest_results),
        cache_warnings=_cache_warnings(system_prompt, profile_text, tool_schemas),
    )
    return report


def _build_messages(
    system_prompt: str,
    profile_text: str,
    summary_text: str,
    history: list[dict[str, Any]],
    latest_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output = [
        {"role": "system", "content": _combine_system(system_prompt, profile_text)}
    ]
    rendered_history = _copy_messages(history)
    if summary_text:
        first_user = next(
            (
                index
                for index, item in enumerate(rendered_history)
                if is_user_request(item)
            ),
            None,
        )
        if first_user is None:
            rendered_history.insert(
                0,
                {"role": "user", "name": "internal_feedback", "content": f"【会话摘要】\n{summary_text}"},
            )
        else:
            original = str(rendered_history[first_user].get("content") or "")
            rendered_history[first_user]["content"] = (
                f"{original}\n\n【会话摘要】\n{summary_text}"
            )
    output.extend(rendered_history)
    output.extend(_copy_messages(latest_results))
    return output


def _combine_system(system_prompt: str, profile_text: str) -> str:
    return f"{system_prompt}\n\n{profile_text}" if profile_text else system_prompt


def _message_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(
        estimate_tokens(json.dumps(message, ensure_ascii=False, default=str))
        for message in messages
    )


def _tool_tokens(tool_schemas: list[dict[str, Any]]) -> int:
    return sum(estimate_tokens(json_schema_text(item)) for item in tool_schemas)


def _externalized_count(messages: list[dict[str, Any]]) -> int:
    count = 0
    for message in messages:
        if message.get("role") != "tool":
            continue
        try:
            envelope = json.loads(str(message.get("content") or "{}"))
        except json.JSONDecodeError:
            continue
        meta = envelope.get("meta")
        if (
            isinstance(meta, dict)
            and meta.get("truncated") == "externalized"
            and meta.get("ref")
        ):
            count += 1
    return count


def _schema_name(schema: dict[str, Any]) -> str:
    return str((schema.get("function") or {}).get("name") or "")


def _cache_warnings(
    system_prompt: str, profile_text: str, tool_schemas: list[dict[str, Any]]
) -> list[str]:
    """Flag timestamps in the otherwise reusable prompt prefix.

    A changing date or clock value makes an upstream prompt-cache key unstable.
    The value is retained for observability, but the trace records the reason
    rather than silently reporting a misleading cache miss.
    """

    stable_prefix = "\n".join(
        [system_prompt, profile_text]
        + [json_schema_text(item) for item in tool_schemas]
    )
    if _DYNAMIC_PREFIX_PATTERN.search(stable_prefix):
        return ["stable_prefix_contains_timestamp"]
    return []


def _copy_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return deepcopy(messages)
