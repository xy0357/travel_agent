"""Run-scoped, single-hop fallback from local inference to a configured cloud model."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from typing import Any

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError

from agent.config import settings
from agent.errors import BudgetExceededError
from agent.llm.base import AnswerPhase, LLMProvider, LLMResponse
from agent.llm.ollama import OllamaOutputError
from agent.llm.runtime import remaining_seconds, remaining_token_budget
from agent.prompting.metrics import estimate_tokens
from agent.runtime.progress import _accepts_explicit_kwarg


class LocalInferenceSoftTimeout(TimeoutError):
    """Local-only deadline expired while the shared hard deadline still has room."""


RETRYABLE_ERROR_TYPES = (
    OllamaOutputError,
    APIConnectionError,
    APITimeoutError,
    APIStatusError,
    httpx.TransportError,
    TimeoutError,
)


def is_retryable_inference_error(error: BaseException) -> bool:
    if isinstance(error, APIStatusError):
        return error.status_code in {408, 409, 429, 500, 502, 503, 504}
    return isinstance(error, (OllamaOutputError, APIConnectionError, APITimeoutError, httpx.TransportError, TimeoutError))


def _merge_usage(current: dict, prior: dict) -> dict:
    result = dict(current)
    for key in ("prompt_tokens", "completion_tokens"):
        result[key] = result.get(key, 0) + prior.get(key, 0)
    return result


_OLLAMA_ONLY_KWARGS = frozenset({"defer_submit_generation"})


def _cloud_kwargs(
    method: Any,
    kwargs: dict[str, Any],
    *,
    on_thinking: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    filtered = {key: value for key, value in kwargs.items() if key not in _OLLAMA_ONLY_KWARGS}
    if on_thinking is not None and _accepts_explicit_kwarg(method, "on_thinking"):
        filtered["on_thinking"] = on_thinking
    return filtered


def _usage_signature(usage: Mapping[str, Any]) -> str:
    return json.dumps(dict(usage), sort_keys=True, default=str)


@contextmanager
def _carry_failed_usage(error: BaseException) -> Iterator[dict]:
    """Keep completed local attempts even when the cloud request also fails."""
    usage = getattr(error, "usage", {})
    try:
        yield usage
    except BaseException as failure:
        if failure is not error and usage:
            failure.usage = _merge_usage(getattr(failure, "usage", {}), usage)
        raise


class LocalCloudFallbackProvider(LLMProvider):
    """Keep all calls local until an inference failure, then switch once per run."""

    def __init__(
        self,
        local: LLMProvider,
        local_model: str,
        cloud: LLMProvider,
        cloud_model: str,
        cloud_profile: str,
        trace: Any,
    ) -> None:
        self._local = local
        self._local_model = local_model
        self._cloud = cloud
        self._cloud_model = cloud_model
        self._cloud_profile = cloud_profile
        self._trace = trace
        self._active = local
        self._active_model = local_model
        self._switched = False
        self._cloud_tokens = 0
        self._last_prompt_tokens = 0
        self._local_failed_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}
        self._response_billable_usage: dict[int, dict[str, int]] = {}
        self._local_response_usage_ids: set[int] = set()
        self._usage_origins: dict[str, list[tuple[str, dict[str, int], int]]] = {}

    @property
    def name(self) -> str:
        return self._active.name

    @property
    def supports_itinerary_review(self) -> bool:
        return getattr(self._active, "supports_itinerary_review", False)

    @property
    def max_context_tokens(self) -> int:
        # Switching providers must not inflate an already budgeted run's tool context.
        return min(self._local.max_context_tokens, self._active.max_context_tokens)

    def prepare_context_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prepare = getattr(self._active, "prepare_context_tools", None)
        return prepare(tools) if prepare else tools

    @property
    def should_finalize(self) -> bool:
        if not self._switched:
            return False
        remaining = settings.model_fallback_max_tokens - self._cloud_tokens
        # Keep one further input/output turn for a truthful partial itinerary.
        return remaining < 2 * (self._last_prompt_tokens + 8_192)

    def prepare_itinerary(self, payload: dict[str, Any]) -> dict[str, Any]:
        prepare = getattr(self._active, "prepare_itinerary", None)
        return prepare(payload) if prepare else payload

    @asynccontextmanager
    async def _local_window(self, *, generating_itinerary: bool = False) -> AsyncIterator[None]:
        remaining = remaining_seconds()
        if remaining is not None and remaining <= 0:
            raise TimeoutError("模型请求已到硬截止时间")
        # Full drafts need a longer window. Keep one fifth of that phase for fallback.
        if generating_itinerary:
            local_share = 0.8
            timeout = settings.ollama_generation_timeout_s * local_share
        else:
            local_share = 2 / 3
            timeout = settings.ollama_acting_timeout_s * local_share
        if remaining is not None:
            timeout = min(timeout, remaining * local_share)
        window = asyncio.timeout(timeout)
        try:
            async with window:
                yield
        except TimeoutError as error:
            if not window.expired():
                raise
            self._trace.event(
                "llm_attempt", status="timeout", phase="local_soft_timeout",
                elapsed_ms=round(timeout * 1000), model=self._local_model,
            )
            failure = LocalInferenceSoftTimeout("本地推理软时限已到，保留云端回退时间")
            failure.usage = getattr(error, "usage", {}) or getattr(error.__cause__, "usage", {})
            raise failure from error

    def _switch(
        self,
        error: BaseException,
        on_answer: Callable[[str], None] | None,
        on_thinking: Callable[[str], None] | None = None,
    ) -> None:
        remaining = remaining_seconds()
        if self._switched or remaining is not None and remaining <= 0 or not is_retryable_inference_error(error):
            raise error
        self._switched = True
        self._active = self._cloud
        self._active_model = self._cloud_model
        if on_answer is not None:
            on_answer("")
        if on_thinking is not None:
            on_thinking("")
        self._trace.event(
            "model_fallback",
            status="warning",
            label="本地模型失败，切换到云端模型",
            model=self._cloud_model,
            model_profile=self._cloud_profile,
            fallback_reason=type(error).__name__,
        )

    def _cloud_request_budget(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
        requested: int | None, *, prior_usage: dict | None = None,
    ) -> tuple[int, int]:
        serialized = json.dumps({"messages": messages, "tools": tools or []}, ensure_ascii=False, default=str)
        prompt_reserve = int(estimate_tokens(serialized) * 1.5) + 128
        available = settings.model_fallback_max_tokens - self._cloud_tokens - prompt_reserve
        run_tokens = remaining_token_budget()
        if run_tokens is not None:
            used = prior_usage or {}
            available = min(available, run_tokens - used.get("prompt_tokens", 0)
                            - used.get("completion_tokens", 0) - prompt_reserve)
        if available < 256:
            raise BudgetExceededError("云端回退 token 预算不足，已停止额外模型请求")
        output_limit = min(requested or 8_192, available)
        return output_limit, prompt_reserve

    def _record_cloud_usage(self, response: LLMResponse, prompt_reserve: int, output_limit: int) -> None:
        actual = response.usage.get("prompt_tokens", 0) + response.usage.get("completion_tokens", 0)
        self._last_prompt_tokens = response.usage.get("prompt_tokens", 0) or prompt_reserve
        self._cloud_tokens += max(actual, prompt_reserve + output_limit if actual == 0 else actual)

    def _record_usage_origin(
        self,
        origin: str,
        response_usage: dict[str, Any],
        billable_usage: dict[str, Any],
    ) -> None:
        usage_id = id(response_usage)
        copied = dict(billable_usage)
        if origin == "local":
            self._local_response_usage_ids.add(usage_id)
        else:
            self._response_billable_usage[usage_id] = copied
        sig = _usage_signature(response_usage)
        self._usage_origins.setdefault(sig, []).append((origin, copied, usage_id))

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
        *, model: str, temperature: float = 0.0, force_tool: str | None = None,
        max_tokens: int | None = None, **kwargs: Any,
    ) -> LLMResponse:
        if self._switched:
            bounded_tokens, prompt_reserve = self._cloud_request_budget(messages, tools, max_tokens)
            cloud_kwargs = _cloud_kwargs(getattr(self._cloud, "complete", None), kwargs)
            response = await self._cloud.complete(
                messages, tools, model=self._cloud_model or model, temperature=temperature,
                force_tool=force_tool, max_tokens=bounded_tokens, **cloud_kwargs,
            )
            self._record_cloud_usage(response, prompt_reserve, bounded_tokens)
            self._record_usage_origin("cloud", response.usage, response.usage)
            return response
        try:
            async with self._local_window(generating_itinerary=force_tool == "local__submit_answer"):
                response = await self._active.complete(
                    messages, tools, model=self._local_model or model, temperature=temperature,
                    force_tool=force_tool, max_tokens=max_tokens, **kwargs,
                )
                self._record_usage_origin("local", response.usage, response.usage)
                return response
        except RETRYABLE_ERROR_TYPES as error:
            with _carry_failed_usage(error) as usage:
                self._switch(error, None)
                bounded_tokens, prompt_reserve = self._cloud_request_budget(messages, tools, max_tokens, prior_usage=usage)
                cloud_kwargs = _cloud_kwargs(getattr(self._active, "complete", None), kwargs)
                response = await self._active.complete(
                    messages, tools, model=self._cloud_model or model, temperature=temperature,
                    force_tool=force_tool, max_tokens=bounded_tokens, **cloud_kwargs,
                )
                self._record_cloud_usage(response, prompt_reserve, bounded_tokens)
                cloud_usage = dict(response.usage)
                self._local_failed_usage = _merge_usage(self._local_failed_usage, usage)
                response.usage = _merge_usage(response.usage, usage)
                self._record_usage_origin("switch", response.usage, cloud_usage)
                return response

    async def complete_streamed(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
        *, model: str, on_answer: Callable[[str], None], temperature: float = 0.0,
        force_tool: str | None = None, max_tokens: int | None = None,
        on_progress: Callable[[AnswerPhase], None] | None = None,
        on_thinking: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        if self._switched:
            bounded_tokens, prompt_reserve = self._cloud_request_budget(messages, tools, max_tokens)
            cloud_kwargs = _cloud_kwargs(
                getattr(self._cloud, "complete_streamed", None), kwargs, on_thinking=on_thinking,
            )
            response = await self._cloud.complete_streamed(
                messages, tools, model=self._cloud_model or model, on_answer=on_answer,
                temperature=temperature, force_tool=force_tool, max_tokens=bounded_tokens,
                on_progress=on_progress, **cloud_kwargs,
            )
            self._record_cloud_usage(response, prompt_reserve, bounded_tokens)
            self._record_usage_origin("cloud", response.usage, response.usage)
            return response
        try:
            async with self._local_window(generating_itinerary=force_tool == "local__submit_answer"):
                local_kwargs = dict(kwargs)
                if on_thinking is not None and _accepts_explicit_kwarg(
                    getattr(self._active, "complete_streamed", None), "on_thinking"
                ):
                    local_kwargs["on_thinking"] = on_thinking
                response = await self._active.complete_streamed(
                    messages, tools, model=self._local_model or model, on_answer=on_answer,
                    temperature=temperature, force_tool=force_tool, max_tokens=max_tokens,
                    on_progress=on_progress, **local_kwargs,
                )
                self._record_usage_origin("local", response.usage, response.usage)
                return response
        except RETRYABLE_ERROR_TYPES as error:
            with _carry_failed_usage(error) as usage:
                self._switch(error, on_answer, on_thinking)
                bounded_tokens, prompt_reserve = self._cloud_request_budget(messages, tools, max_tokens, prior_usage=usage)
                cloud_kwargs = _cloud_kwargs(
                    getattr(self._active, "complete_streamed", None), kwargs, on_thinking=on_thinking,
                )
                response = await self._active.complete_streamed(
                    messages, tools, model=self._cloud_model or model, on_answer=on_answer,
                    temperature=temperature, force_tool=force_tool, max_tokens=bounded_tokens,
                    on_progress=on_progress, **cloud_kwargs,
                )
                self._record_cloud_usage(response, prompt_reserve, bounded_tokens)
                cloud_usage = dict(response.usage)
                self._local_failed_usage = _merge_usage(self._local_failed_usage, usage)
                response.usage = _merge_usage(response.usage, usage)
                self._record_usage_origin("switch", response.usage, cloud_usage)
                return response

    def normalize_message(self, raw_message: Any) -> dict[str, Any]:
        return self._active.normalize_message(raw_message)

    def estimate_cost(self, usage: dict[str, int], model: str) -> float:
        if not self._switched:
            return self._local.estimate_cost(usage, self._local_model or model)
        usage_id = id(usage)
        sig = _usage_signature(usage)
        entries = self._usage_origins.get(sig)
        if usage_id in self._local_response_usage_ids:
            if entries and len(entries) > 1:
                for idx, (_, _, entry_id) in enumerate(entries):
                    if entry_id == usage_id:
                        entries.pop(idx)
                        break
            return self._local.estimate_cost(usage, self._local_model or model)
        billable = self._response_billable_usage.get(usage_id)
        if billable is not None:
            if entries and len(entries) > 1:
                for idx, (_, _, entry_id) in enumerate(entries):
                    if entry_id == usage_id:
                        entries.pop(idx)
                        break
            return self._cloud.estimate_cost(billable, self._cloud_model or model)
        if entries:
            origin, recorded_billable, _ = entries.pop(0) if len(entries) > 1 else entries[0]
            if origin == "local":
                return self._local.estimate_cost(usage, self._local_model or model)
            return self._cloud.estimate_cost(recorded_billable, self._cloud_model or model)
        if self._local_model and model == self._local_model and self._cloud_model != self._local_model:
            return self._local.estimate_cost(usage, model)
        return self._cloud.estimate_cost(usage, self._cloud_model or model)
