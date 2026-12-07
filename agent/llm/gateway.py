"""Opt-in, in-process endpoint pool implementing the existing provider contract."""

from __future__ import annotations

import logging
import os
import re
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

from agent.config import PROJECT_ROOT  # noqa: F401
from agent.llm.base import AnswerPhase, LLMProvider, LLMResponse
from agent.llm.openai_compat import OpenAICompatProvider
from agent.llm.runtime import RecoveryLimitReached, remaining_seconds
from agent.paths import env_file_path
from agent.runtime.progress import _accepts_explicit_kwarg

log = logging.getLogger(__name__)
FAILURE_THRESHOLD = 3
COOLDOWN_S = 30.0
_ENV_REF = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")
_DEFAULT_ENV_FILE = env_file_path()
ENV_FILE = _DEFAULT_ENV_FILE
_REAL_DOTENV_VALUES = dotenv_values


def _effective_env_file() -> Path:
    if ENV_FILE != _DEFAULT_ENV_FILE:
        return ENV_FILE
    return env_file_path()


def _read_dotenv(path: Path) -> dict[str, str | None]:
    if dotenv_values is _REAL_DOTENV_VALUES:
        return dotenv_values(path, encoding="utf-8", interpolate=False) if path.is_file() else {}
    return dotenv_values(path)


class EndpointState(str, Enum):
    closed = "closed"
    open = "open"
    half_open = "half_open"


@dataclass
class Endpoint:
    id: str
    provider: LLMProvider
    model: str
    tier: str = "primary"
    state: EndpointState = EndpointState.closed
    consecutive_failures: int = 0
    opened_at: float = 0.0
    latencies: list[int] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return self.state is EndpointState.closed

    def p95_ms(self) -> int:
        if not self.latencies:
            return 0
        ordered = sorted(self.latencies)
        return ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]


@dataclass
class Budget:
    tenant_id: str
    limit_cny: float = 50.0
    spent_cny: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0

    @property
    def exhausted(self) -> bool:
        return self.spent_cny >= self.limit_cny

    @property
    def degraded(self) -> bool:
        return self.spent_cny >= self.limit_cny * 0.8


@dataclass
class GatewayResponse(LLMResponse):
    endpoint_id: str = ""
    tier: str = ""
    cost_cny: float = 0.0
    attempt: int = 0


class BudgetExhausted(Exception):
    """In-process tenant allowance has been exhausted."""


class AllEndpointsFailed(Exception):
    """Every configured endpoint is unavailable or failed."""


class CircuitBreaker:
    def __init__(
        self, *, threshold: int = FAILURE_THRESHOLD, cooldown_s: float = COOLDOWN_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if threshold < 1 or cooldown_s < 0:
            raise ValueError("Invalid circuit breaker limits")
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self._probes: set[str] = set()

    def allow(self, ep: Endpoint) -> bool:
        if ep.state is EndpointState.closed:
            return True
        if ep.state is EndpointState.open:
            if self.clock() - ep.opened_at < self.cooldown_s:
                return False
            ep.state = EndpointState.half_open
        if ep.id in self._probes:
            return False
        self._probes.add(ep.id)
        return True

    def release_probe(self, ep: Endpoint) -> None:
        self._probes.discard(ep.id)

    def on_success(self, ep: Endpoint) -> None:
        ep.consecutive_failures = 0
        ep.state = EndpointState.closed
        self._probes.discard(ep.id)

    def on_failure(self, ep: Endpoint) -> None:
        ep.consecutive_failures += 1
        self._probes.discard(ep.id)
        if ep.state is EndpointState.half_open or ep.consecutive_failures >= self.threshold:
            ep.state = EndpointState.open
            ep.opened_at = self.clock()
            log.warning("LLM endpoint %s circuit opened", ep.id)


class LLMGateway(LLMProvider):
    name = "gateway"

    def __init__(
        self, endpoints: list[Endpoint], *, breaker: CircuitBreaker | None = None,
        budgets: dict[str, Budget] | None = None,
    ) -> None:
        if not endpoints or len({ep.id for ep in endpoints}) != len(endpoints):
            raise ValueError("Gateway needs uniquely identified endpoints")
        self.endpoints = endpoints
        self.breaker = breaker if breaker is not None else CircuitBreaker()
        self.budgets = budgets if budgets is not None else {}
        self._rr = 0
        self._usage_endpoints: OrderedDict[int, tuple[Endpoint, dict[str, Any]]] = OrderedDict()

    def _order(self, prefer_tier: str | None, model: str) -> list[Endpoint]:
        self._rr += 1
        groups: dict[tuple[int, int, int], list[Endpoint]] = {}
        for ep in self.endpoints:
            if prefer_tier:
                key = (int(ep.tier != prefer_tier), int(ep.model != model), int(not ep.healthy))
            else:
                key = (int(ep.model != model), int(ep.tier != "primary"), int(not ep.healthy))
            groups.setdefault(key, []).append(ep)
        ordered = []
        for key in sorted(groups):
            group = groups[key]
            offset = (self._rr - 1) % len(group)
            ordered.extend(group[offset:] + group[:offset])
        return ordered

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
        *, model: str, temperature: float = 0.0, force_tool: str | None = None,
        max_tokens: int | None = None, tenant_id: str | None = None,
        on_answer: Callable[[str], None] | None = None,
        on_progress: Callable[[AnswerPhase], None] | None = None,
        on_thinking: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        budget = self.budgets.get(tenant_id or "")
        if budget and budget.exhausted:
            raise BudgetExhausted("Tenant budget exhausted")
        candidates = self._order("secondary" if budget and budget.degraded else None, model)
        for attempt, ep in enumerate(candidates, start=1):
            if not self.breaker.allow(ep):
                continue
            settled = False
            try:
                complete_fn = ep.provider.complete_streamed if on_answer is not None else ep.provider.complete
                extra_kwargs: dict[str, Any] = {}
                if on_answer is not None:
                    extra_kwargs["on_answer"] = on_answer
                    if on_progress is not None:
                        extra_kwargs["on_progress"] = on_progress
                if on_thinking is not None and _accepts_explicit_kwarg(complete_fn, "on_thinking"):
                    extra_kwargs["on_thinking"] = on_thinking
                response = await complete_fn(
                    messages, tools, model=ep.model, temperature=temperature,
                    force_tool=force_tool, max_tokens=max_tokens,
                    **extra_kwargs,
                )
                cost = ep.provider.estimate_cost(response.usage, ep.model)
            except RecoveryLimitReached:
                raise
            except Exception as error:
                remaining = remaining_seconds()
                if remaining is not None and remaining <= 0:
                    raise
                if on_answer is not None:
                    on_answer("")
                if on_thinking is not None:
                    on_thinking("")
                if on_progress is not None:
                    on_progress("model")
                self.breaker.on_failure(ep)
                settled = True
                log.warning("LLM endpoint %s failed: %s", ep.id, type(error).__name__)
                continue
            else:
                self.breaker.on_success(ep)
                settled = True
            finally:
                if not settled:
                    self.breaker.release_probe(ep)
            ep.latencies.append(response.latency_ms)
            del ep.latencies[:-50]
            if isinstance(response.usage, dict):
                self._usage_endpoints[id(response.usage)] = (ep, dict(response.usage))
                self._usage_endpoints.move_to_end(id(response.usage))
                while len(self._usage_endpoints) > 512:
                    self._usage_endpoints.popitem(last=False)
            if budget:
                budget.spent_cny += cost
                budget.tokens_in += response.usage.get("prompt_tokens", 0)
                budget.tokens_out += response.usage.get("completion_tokens", 0)
            return GatewayResponse(
                message=response.message, usage=response.usage, latency_ms=response.latency_ms,
                finish_reason=response.finish_reason, raw=response.raw,
                assembled_sight_plan=bool(getattr(response, "assembled_sight_plan", False)),
                thinking=str(getattr(response, "thinking", "") or ""),
                endpoint_id=ep.id, tier=ep.tier, cost_cny=cost, attempt=attempt,
            )
        raise AllEndpointsFailed("No LLM endpoint is available")

    async def complete_streamed(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
        *, model: str, on_answer: Callable[[str], None], temperature: float = 0.0,
        force_tool: str | None = None, max_tokens: int | None = None,
        on_progress: Callable[[AnswerPhase], None] | None = None,
        on_thinking: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        return await self.complete(
            messages, tools, model=model, on_answer=on_answer, temperature=temperature,
            force_tool=force_tool, max_tokens=max_tokens,
            on_progress=on_progress,
            on_thinking=on_thinking,
        )

    async def complete_stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
        *, model: str, temperature: float = 0.0, tenant_id: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        if tools:
            raise ValueError("Streaming is restricted to final answers without tools")
        budget = self.budgets.get(tenant_id or "")
        if budget and budget.exhausted:
            raise BudgetExhausted("Tenant budget exhausted")
        for ep in self._order("secondary" if budget and budget.degraded else None, model):
            stream = getattr(ep.provider, "complete_stream", None)
            if stream is None or not self.breaker.allow(ep):
                continue
            emitted = False
            settled = False
            try:
                async for chunk in stream(messages, model=ep.model, temperature=temperature):
                    if chunk.get("type") not in {"delta", "usage"}:
                        raise ValueError("Unexpected stream event")
                    emitted = True
                    if chunk["type"] == "usage" and budget:
                        cost = ep.provider.estimate_cost(chunk["usage"], ep.model)
                        budget.spent_cny += cost
                        budget.tokens_in += chunk["usage"].get("prompt_tokens", 0)
                        budget.tokens_out += chunk["usage"].get("completion_tokens", 0)
                        chunk = {**chunk, "cost_cny": cost}
                    yield chunk
            except RecoveryLimitReached:
                raise
            except Exception as error:
                remaining = remaining_seconds()
                if remaining is not None and remaining <= 0:
                    raise
                self.breaker.on_failure(ep)
                settled = True
                log.warning("LLM stream endpoint %s failed: %s", ep.id, type(error).__name__)
                if emitted:
                    yield {"type": "error", "code": "STREAM_FAILED", "message": "Stream interrupted"}
                    return
                continue
            else:
                self.breaker.on_success(ep)
                settled = True
                return
            finally:
                if not settled:
                    self.breaker.release_probe(ep)
        yield {"type": "error", "code": "NO_ENDPOINT", "message": "No streaming endpoint available"}

    @property
    def supports_parallel_tool_calls(self) -> bool:
        return all(ep.provider.supports_parallel_tool_calls for ep in self.endpoints)

    @property
    def supports_native_json_schema(self) -> bool:
        return all(ep.provider.supports_native_json_schema for ep in self.endpoints)

    @property
    def max_context_tokens(self) -> int:
        return min(ep.provider.max_context_tokens for ep in self.endpoints)

    def normalize_message(self, raw_message: Any) -> dict[str, Any]:
        return self.endpoints[0].provider.normalize_message(raw_message)

    def estimate_cost(self, usage: dict[str, int], model: str) -> float:
        tracked = self._usage_endpoints.get(id(usage))
        if tracked is not None and tracked[1] == usage:
            actual_ep = tracked[0]
            return actual_ep.provider.estimate_cost(usage, actual_ep.model)
        ep = next((ep for ep in self.endpoints if ep.model == model), self.endpoints[0])
        return ep.provider.estimate_cost(usage, ep.model)


def build_gateway(
    config_path: str | Path, *, enabled: bool = True,
    fallback: LLMProvider | None = None, environ: Mapping[str, str] | None = None,
    provider_factory: Callable[[str, str], LLMProvider] | None = None,
) -> LLMProvider:
    """Explicit assembly; disabled mode returns the caller's existing v1 provider."""
    if not enabled:
        if fallback is None:
            raise ValueError("Disabled gateway requires a fallback provider")
        return fallback
    data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("providers"), list):
        raise ValueError("Invalid providers configuration")
    env = environ if environ is not None else {**_read_dotenv(_effective_env_file()), **os.environ}
    from agent.config import settings
    factory = provider_factory or (lambda url, key: OpenAICompatProvider(
        base_url=url, api_key=key, timeout_s=max(settings.llm_timeout_s, settings.llm_generation_timeout_s)
    ))
    endpoints = []
    for item in data["providers"]:
        if not isinstance(item, dict) or not all(isinstance(item.get(key), str) and item[key] for key in ("id", "base_url", "key_env", "model", "tier")):
            raise ValueError("Invalid provider entry")
        if item["tier"] not in {"primary", "secondary", "temporary"}:
            raise ValueError("Invalid provider tier")
        match = _ENV_REF.fullmatch(item["base_url"])
        if match is None:
            raise ValueError("Provider URL must reference an environment variable")
        url = (env.get(match.group(1)) or "").strip()
        key = (env.get(item["key_env"]) or "").strip()
        if url and key:
            endpoints.append(Endpoint(item["id"], factory(url, key), item["model"], item["tier"]))
    if not endpoints:
        raise ValueError("No configured LLM endpoints")
    return LLMGateway(endpoints)
