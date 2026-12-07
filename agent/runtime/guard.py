"""Run-level budgets and Stage 5 loop protection."""

import asyncio
import hashlib
import json
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from agent.config import settings
from agent.integrations.search import SearchSession
from agent.llm.ollama import OllamaOutputError
from agent.llm.runtime import request_runtime
from agent.runtime.recovery import RecoveryBudget
from agent.schemas import ToolSpec

_Result = TypeVar("_Result")


class RunGuard:
    """Protect one run from unbounded steps, tokens, or wall-clock time."""

    def __init__(
        self,
        max_steps: int | None = None,
        max_tokens: int | None = None,
        wall_timeout_s: float | None = None,
        duplicate_call_threshold: int | None = None,
        no_progress_rounds: int | None = None,
        max_replans: int | None = None,
        external_calls_max_per_run: int | None = None,
        amap_calls_max_per_run: int | None = None,
        rednote_calls_max_per_run: int | None = None,
        rednote_search_calls_max_per_run: int | None = None,
        weather_calls_max_per_run: int | None = None,
        rail_calls_max_per_run: int | None = None,
        started_monotonic: float | None = None,
        repair_enabled: bool = True,
    ) -> None:
        self.repair_enabled = repair_enabled
        self.max_steps = max_steps if max_steps is not None else settings.max_steps
        self.max_tokens = max_tokens if max_tokens is not None else settings.max_total_tokens
        self.finalization_reserve = min(50_000, self.max_tokens // 4)
        self.work_token_limit = self.max_tokens - self.finalization_reserve
        self.wall_timeout_s = (
            wall_timeout_s if wall_timeout_s is not None else settings.wall_timeout_s
        )
        self.started = started_monotonic if started_monotonic is not None else time.monotonic()
        self.total_tokens = 0
        self.tool_call_count = 0
        self.external_call_count = 0
        self.external_calls_by_provider: dict[str, int] = {}
        self.external_call_limits = {
            "total": external_calls_max_per_run if external_calls_max_per_run is not None else settings.external_calls_max_per_run,
            "amap": amap_calls_max_per_run if amap_calls_max_per_run is not None else settings.amap_calls_max_per_run,
            "rednote": rednote_calls_max_per_run if rednote_calls_max_per_run is not None else settings.rednote_calls_max_per_run,
            "rednote_search": rednote_search_calls_max_per_run if rednote_search_calls_max_per_run is not None else settings.rednote_search_calls_max_per_run,
            "guide_search": settings.guide_search_calls_max_per_run,
            "flyai": settings.flyai_calls_max_per_run,
            "weather": weather_calls_max_per_run if weather_calls_max_per_run is not None else settings.weather_calls_max_per_run,
            "rail": rail_calls_max_per_run if rail_calls_max_per_run is not None else settings.rail_calls_max_per_run,
        }
        self.duplicate_call_threshold = (
            duplicate_call_threshold
            if duplicate_call_threshold is not None
            else settings.duplicate_call_threshold
        )
        self.max_no_progress_rounds = (
            no_progress_rounds
            if no_progress_rounds is not None
            else settings.no_progress_rounds
        )
        self.max_replans = (
            max_replans if max_replans is not None else settings.max_replans
        )
        self.seen_calls: dict[tuple[str, str], int] = {}
        self.result_hashes: set[str] = set()
        self.no_progress_rounds = 0
        self.replan_count = 0
        self.compaction_count = 0
        self.unavailable_sources: set[str] = set()
        self.search_session = SearchSession()
        self.diandian_attempted = False
        self.recovery = RecoveryBudget(settings.ollama_repair_max_attempts)

    def check_step(self, step: int, *, finalizing: bool = False) -> dict:
        if step > self.max_steps:
            return {
                "allow": False,
                "kind": "max_steps",
                "code": "MAX_STEPS",
                "message": f"已达步数上限 {self.max_steps}",
            }
        if self.total_tokens >= (self.max_tokens if finalizing else self.work_token_limit):
            return {
                "allow": False,
                "kind": "budget",
                "code": "BUDGET_EXCEEDED",
                "message": "本次运行 token 预算已耗尽" if finalizing else "已为提交与修复预留 token 预算，停止继续取数",
            }
        if time.monotonic() - self.started > self.wall_timeout_s:
            return {
                "allow": False,
                "kind": "timeout",
                "code": "TOOL_TIMEOUT",
                "message": "run 级超时",
            }
        return {"allow": True}

    def account(self, usage: dict) -> None:
        self.total_tokens += usage.get("prompt_tokens", 0) + usage.get(
            "completion_tokens", 0
        )

    def remaining_s(self) -> float:
        return max(0.0, self.started + self.wall_timeout_s - time.monotonic())

    async def wait(self, operation: Awaitable[_Result], *, observer: Callable[..., None] | None = None, timeout_s: float | None = None) -> _Result:
        deadline = self.started + self.wall_timeout_s
        if timeout_s is not None:
            deadline = min(deadline, time.monotonic() + max(0, timeout_s))
        with request_runtime(deadline, observer, token_budget=max(0, self.max_tokens - self.total_tokens)):
            try:
                async with asyncio.timeout_at(deadline):
                    return await operation
            except BaseException as error:
                if not isinstance(error, OllamaOutputError):
                    self.account(getattr(error, "usage", {}) or getattr(error.__cause__, "usage", {}))
                raise

    def check_tool_call(self, spec: ToolSpec, args: dict[str, Any]) -> dict:
        if spec.external_name == "data__diandian_ask" and self.diandian_attempted:
            return {"allow": False, "code": "DIANDIAN_ALREADY_ATTEMPTED", "message": "本轮已尝试点点，不重复发送。"}
        if spec.external_name in self.unavailable_sources:
            return {"allow": False, "code": "SOURCE_UNAVAILABLE", "message": "本次搜索来源已明确失败，不再重复访问；请保留待确认并使用已获得资料。"}
        if spec.side_effect == "write" and spec.requires_approval:
            return {
                "allow": False,
                "code": "APPROVAL_DENIED",
                "message": f"{spec.external_name} 会改变外部状态，本项目不自动执行",
            }
        arguments = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
        key = (spec.external_name, arguments)
        self.seen_calls[key] = self.seen_calls.get(key, 0) + 1
        if self.seen_calls[key] >= self.duplicate_call_threshold:
            return {
                "allow": False,
                "code": "DUPLICATE_CALL",
                "message": "该调用已重复多次且没有带来新信息，请更换策略或直接作答。",
            }
        provider = _external_provider(spec)
        is_rednote_search = (
            provider == "rednote" and ("search" in spec.external_name.lower() or spec.external_name == "data__diandian_ask")
        )
        if is_rednote_search and (
            self.external_calls_by_provider.get("rednote_search", 0)
            >= self.external_call_limits["rednote_search"]
        ):
            return {
                "allow": False,
                "code": "TOOL_BUDGET_EXCEEDED",
                "message": "小红书搜索调用额度已达上限，请基于已获取笔记作答。",
            }
        if provider:
            current = self.external_calls_by_provider.get(provider, 0)
            limit = self.external_call_limits.get(provider)
            if self.external_call_count >= self.external_call_limits["total"] or (
                limit is not None and current >= limit
            ):
                return {
                    "allow": False,
                    "code": "TOOL_BUDGET_EXCEEDED",
                    "message": f"{provider} 外部调用额度已达上限，请使用已有结果或基于未确认信息作答。",
                }
            self.external_call_count += 1
            self.external_calls_by_provider[provider] = current + 1
            if is_rednote_search:
                self.external_calls_by_provider["rednote_search"] = (
                    self.external_calls_by_provider.get("rednote_search", 0) + 1
                )
        if spec.external_name == "data__diandian_ask":
            self.diandian_attempted = True
        return {"allow": True}

    def note_results(self, envelopes: list[dict[str, Any]]) -> None:
        """Count one round without new results, regardless of parallel call count."""

        if not envelopes:
            return
        hashes: set[str] = set()
        for envelope in envelopes:
            error = envelope.get("error") or {}
            if envelope.get("tool") == "rednote__search_notes" and envelope.get("ok") is False and error.get("code") == "TOOL_ERROR" and not error.get("retryable"):
                self.unavailable_sources.add("rednote__search_notes")
            payload = {
                "tool": envelope.get("tool"),
                "data": envelope.get("data") if envelope.get("ok") else envelope.get("error"),
            }
            encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
            hashes.add(hashlib.sha1(encoded.encode("utf-8")).hexdigest())
        if hashes - self.result_hashes:
            self.no_progress_rounds = 0
        else:
            self.no_progress_rounds += 1
        self.result_hashes.update(hashes)

    def check_no_progress(self) -> dict:
        if self.no_progress_rounds >= self.max_no_progress_rounds:
            return {
                "allow": False,
                "code": "LOOP_DETECTED",
                "message": "连续多轮没有获得新信息，已终止继续取数。",
            }
        return {"allow": True}

    def can_replan(self) -> bool:
        return self.replan_count < self.max_replans

    def start_replan(self) -> int:
        if not self.can_replan():
            return self.replan_count
        self.replan_count += 1
        return self.replan_count

    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self.started) * 1000)


def _external_provider(spec: ToolSpec) -> str:
    if spec.external_name == "data__diandian_ask":
        return "rednote"
    if spec.namespace == "local":
        return ""
    if spec.namespace == "data":
        if spec.external_name.startswith("data__amap_"):
            return "amap"
        if spec.external_name == "data__guide_search":
            return "guide_search"
        if spec.external_name.startswith("data__flyai_"):
            return "flyai"
        return "other"
    return {
        "rednote": "rednote",
        "open_meteo": "weather",
        "rail": "rail",
    }.get(spec.namespace, "other")
