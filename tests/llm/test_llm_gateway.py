"""Related domain regressions with shared imports and explicit fixtures."""

import asyncio
import time

import pytest

from agent.config import settings
from agent.errors import BudgetExceededError
from agent.llm.base import LLMProvider, LLMResponse
from agent.llm.fallback import LocalCloudFallbackProvider
from agent.llm.gateway import (
    AllEndpointsFailed,
    Budget,
    BudgetExhausted,
    CircuitBreaker,
    Endpoint,
    EndpointState,
    GatewayResponse,
    LLMGateway,
    build_gateway,
)
from agent.llm.ollama import OllamaOutputError
from agent.llm.openai_compat import OpenAICompatProvider
from agent.llm.runtime import request_runtime
from agent.runtime.guard import RunGuard
from agent.runtime.trace import Trace
from tests.conftest import FakeLLM


class GatewayStubProvider(FakeLLM):
    async def complete(self, messages, tools=None, *, model, **kwargs):
        self.last_model = model
        return await super().complete(messages, tools, model=model, **kwargs)

    def estimate_cost(self, usage, model):
        return 1.0


class FailingProvider(GatewayStubProvider):
    async def complete(self, *args, **kwargs):
        raise RuntimeError("secret should not be exposed")


def endpoint(name, provider, tier="primary", model="m"):
    return Endpoint(name, provider, model, tier)


def success():
    return [({"role": "assistant", "content": "ok"}, {"prompt_tokens": 3, "completion_tokens": 2})]


@pytest.mark.asyncio
async def test_fallback_preserves_message_and_attributes_response():
    healthy = GatewayStubProvider(success())
    gateway = LLMGateway([endpoint("bad", FailingProvider([])), endpoint("good", healthy, "secondary", "backup-model")])
    messages = [{"role": "user", "content": "hi"}]
    response = await gateway.complete(messages, model="m", force_tool="foo", max_tokens=8)
    assert isinstance(response, GatewayResponse)
    assert isinstance(response, LLMResponse)
    assert response.message == {"role": "assistant", "content": "ok"}
    assert (response.endpoint_id, response.attempt) == ("good", 2)
    assert healthy.last_model == "backup-model"
    assert response.cost_cny == 1.0
    assert healthy.request_options[0]["force_tool"] == "foo"
    assert healthy.request_options[0]["max_tokens"] == 8
    assert messages == [{"role": "user", "content": "hi"}]


@pytest.mark.asyncio
async def test_circuit_opens_after_three_failures_then_one_half_open_probe():
    now = [100.0]
    breaker = CircuitBreaker(clock=lambda: now[0])
    ep = endpoint("bad", FailingProvider([]))
    for _ in range(3):
        assert breaker.allow(ep)
        breaker.on_failure(ep)
    assert ep.state is EndpointState.open
    assert not breaker.allow(ep)
    now[0] += 30
    assert breaker.allow(ep)
    assert ep.state is EndpointState.half_open
    assert not breaker.allow(ep)
    breaker.on_failure(ep)
    assert ep.state is EndpointState.open
    now[0] += 30
    assert breaker.allow(ep)
    breaker.on_success(ep)
    assert ep.state is EndpointState.closed
    assert ep.consecutive_failures == 0


@pytest.mark.asyncio
async def test_unavailable_endpoints_never_expose_upstream_exception():
    gateway = LLMGateway([endpoint("bad", FailingProvider([]))])
    with pytest.raises(AllEndpointsFailed, match="No LLM endpoint") as error:
        await gateway.complete([], model="m")
    assert "secret" not in str(error.value)


@pytest.mark.asyncio
async def test_budget_is_tenant_scoped_and_secondary_preferred_at_80_percent():
    first = GatewayStubProvider(success() * 2)
    second = GatewayStubProvider(success() * 2)
    budget = Budget("alice", limit_cny=1.2, spent_cny=0.96)
    gateway = LLMGateway(
        [endpoint("primary", first), endpoint("secondary", second, "secondary", "other")],
        budgets={"alice": budget},
    )
    response = await gateway.complete([], model="m", tenant_id="alice")
    assert response.endpoint_id == "secondary"
    assert response.cost_cny == 1.0
    assert second.last_model == "other"
    assert (budget.tokens_in, budget.tokens_out) == (3, 2)
    with pytest.raises(BudgetExhausted):
        await gateway.complete([], model="m", tenant_id="alice")
    assert (await gateway.complete([], model="m", tenant_id="bob")).endpoint_id == "primary"


@pytest.mark.asyncio
async def test_round_robin_only_rotates_equivalent_candidates():
    a, b = GatewayStubProvider(success()), GatewayStubProvider(success())
    gateway = LLMGateway([endpoint("a", a), endpoint("b", b)])
    assert (await gateway.complete([], model="m")).endpoint_id == "a"
    assert (await gateway.complete([], model="m")).endpoint_id == "b"


@pytest.mark.asyncio
async def test_explicit_model_profile_precedes_default_tier():
    primary = GatewayStubProvider(success())
    secondary = GatewayStubProvider(success())
    gateway = LLMGateway([
        endpoint("primary", primary, model="first"),
        endpoint("secondary", secondary, "secondary", "second"),
    ])
    assert (await gateway.complete([], model="second")).endpoint_id == "secondary"
    assert secondary.last_model == "second"


class StreamingProvider(GatewayStubProvider):
    async def complete_stream(self, messages, *, model, temperature):
        yield {"type": "delta", "text": "ok"}
        yield {"type": "usage", "usage": {"prompt_tokens": 3, "completion_tokens": 2}}


@pytest.mark.asyncio
async def test_stream_rejects_tools_and_accounts_usage():
    budget = Budget("alice")
    gateway = LLMGateway([endpoint("stream", StreamingProvider([]))], budgets={"alice": budget})
    with pytest.raises(ValueError, match="without tools"):
        await anext(gateway.complete_stream([], [{}], model="m"))
    events = [event async for event in gateway.complete_stream([], model="m", tenant_id="alice")]
    assert events == [
        {"type": "delta", "text": "ok"},
        {"type": "usage", "usage": {"prompt_tokens": 3, "completion_tokens": 2}, "cost_cny": 1.0},
    ]
    assert (budget.spent_cny, budget.tokens_in) == (1.0, 3)


@pytest.mark.asyncio
async def test_stream_without_supported_provider_returns_error():
    gateway = LLMGateway([endpoint("not-streaming", GatewayStubProvider([]))])
    assert [event async for event in gateway.complete_stream([], model="m")] == [
        {"type": "error", "code": "NO_ENDPOINT", "message": "No streaming endpoint available"}
    ]


def test_build_gateway_only_uses_configured_environment_and_can_disable(monkeypatch):
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "config" / "providers.yaml"
    created = []

    def factory(url, key):
        created.append((url, key))
        return GatewayStubProvider([])

    env = {"OPENAI_BASE_URL": "https://example.invalid/v1", "OPENAI_API_KEY": "test-only"}
    gateway = build_gateway(path, environ=env, provider_factory=factory)
    assert [ep.id for ep in gateway.endpoints] == ["openai-gpt"]
    assert created == [("https://example.invalid/v1", "test-only")]
    fallback = GatewayStubProvider([])
    assert build_gateway(path, enabled=False, fallback=fallback) is fallback
    with pytest.raises(ValueError, match="No configured"):
        build_gateway(path, environ={}, provider_factory=factory)


def test_build_gateway_reads_dotenv_with_process_environment_precedence(monkeypatch):
    from pathlib import Path

    from agent.llm import gateway as gateway_module

    path = Path(__file__).resolve().parents[2] / "config" / "providers.yaml"
    dotenv_paths = []

    def read_dotenv(dotenv_path):
        dotenv_paths.append(Path(dotenv_path))
        return {
            "OPENAI_BASE_URL": "https://dotenv.invalid/v1",
            "OPENAI_API_KEY": "dotenv-test-only",  # public-scan: synthetic-fixture
        }

    monkeypatch.setattr(gateway_module, "dotenv_values", read_dotenv)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://environment.invalid/v1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    captured = []

    def factory(url, key):
        captured.append((url, key))
        return GatewayStubProvider([])

    gateway = build_gateway(path, provider_factory=factory)
    assert [ep.id for ep in gateway.endpoints] == ["openai-gpt"]
    assert captured == [("https://environment.invalid/v1", "dotenv-test-only")]
    assert dotenv_paths == [gateway_module.ENV_FILE]
    assert gateway_module.ENV_FILE.is_absolute()


@pytest.mark.asyncio
async def test_gateway_cost_uses_configured_cny_per_million_token_rates(monkeypatch):
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="mock")  # public-scan: synthetic-fixture

    async def create(**payload):
        assert payload["model"] == "gpt-4o"
        return {
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 100_000},
        }

    monkeypatch.setattr(provider._client.chat.completions, "create", create)
    budget = Budget("alice", limit_cny=50.0)
    gateway = LLMGateway([endpoint("priced", provider, model="gpt-4o")], budgets={"alice": budget})
    response = await gateway.complete([], model="requested", tenant_id="alice")
    assert response.cost_cny == 25.2
    assert budget.spent_cny == 25.2
    assert (budget.tokens_in, budget.tokens_out) == (1_000_000, 100_000)


@pytest.mark.asyncio
async def test_gateway_uses_generation_timeout_and_caps_it_at_run_deadline(monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(settings, "llm_timeout_s", 70)
    monkeypatch.setattr(settings, "llm_generation_timeout_s", 173)
    gateway = build_gateway(
        Path(__file__).resolve().parents[2] / "config" / "providers.yaml",
        environ={"OPENAI_BASE_URL": "http://localhost/v1", "OPENAI_API_KEY": "test-only"},
    )
    provider = gateway.endpoints[0].provider
    timeout_options = []

    async def create(**payload):
        timeout_options.append(payload.get("timeout"))
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    monkeypatch.setattr(provider._client.chat.completions, "create", create)
    try:
        assert provider._client.timeout == 173
        with request_runtime(time.monotonic() + 90):
            await gateway.complete([], model="gpt-4o")
        assert 80 < timeout_options[0] <= 90
    finally:
        await provider._client.close()


class StubProvider(LLMProvider):
    def __init__(self, name, outcomes):
        self.name = name
        self.outcomes = list(outcomes)
        self.models = []
        self.options = []
        self.max_tokens = []

    async def complete(self, messages, tools=None, *, model, temperature=0.0,
                       force_tool=None, max_tokens=None):
        self.models.append(model)
        self.max_tokens.append(max_tokens)
        if not self.outcomes:
            raise AssertionError("unexpected completion")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def complete_streamed(self, messages, tools=None, *, model, on_answer,
                                temperature=0.0, force_tool=None, max_tokens=None,
                                on_progress=None, **kwargs):
        self.options.append(kwargs)
        return await self.complete(messages, tools, model=model, temperature=temperature,
                                   force_tool=force_tool, max_tokens=max_tokens)

    def normalize_message(self, raw_message):
        return raw_message

    def estimate_cost(self, usage, model):
        return 0.25


@pytest.mark.asyncio
async def test_local_output_failure_switches_once_and_keeps_cloud_for_run(tmp_path):
    local = StubProvider("ollama", [OllamaOutputError("MODEL_OUTPUT_LIMIT")])
    cloud = StubProvider("openai_compat", [LLMResponse({"role": "assistant", "content": "ok"})] * 2)
    trace = Trace(trace_dir=str(tmp_path))
    provider = LocalCloudFallbackProvider(local, "qwen3.5:4b", cloud, "deepseek-chat", "deepseek-chat", trace)
    try:
        streamed = await provider.complete_streamed([], model="ignored", on_answer=lambda _: None,
                                                    defer_submit_generation=True)
        next_response = await provider.complete([], model="ignored")
        assert streamed.message["content"] == next_response.message["content"] == "ok"
        assert local.models == ["qwen3.5:4b"]
        assert cloud.models == ["deepseek-chat", "deepseek-chat"]
        assert all(isinstance(limit, int) and limit > 0 for limit in cloud.max_tokens)
        assert provider._cloud_tokens > 0
        assert cloud.options == [{}]
        assert provider.name == "openai_compat"
        assert provider.estimate_cost({}, "ignored") == 0.25
        events = [line for line in trace.path.read_text(encoding="utf-8").splitlines()]
        assert sum('"event": "model_fallback"' in line for line in events) == 1
        assert '"fallback_reason": "OllamaOutputError"' in events[0]
    finally:
        trace.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cloud_limit", [8_192, 128_000])
async def test_switch_preserves_smaller_context_window(tmp_path, cloud_limit):
    local = StubProvider("ollama", [OllamaOutputError("MODEL_OUTPUT_LIMIT")])
    local.max_context_tokens = 16_384
    cloud = StubProvider("cloud", [LLMResponse({"role": "assistant", "content": "ok"})])
    cloud.max_context_tokens = cloud_limit
    trace = Trace(trace_dir=str(tmp_path))
    try:
        provider = LocalCloudFallbackProvider(local, "local", cloud, "remote", "fixture", trace)
        await provider.complete([], model="local")
        assert provider.max_context_tokens == min(16_384, cloud_limit)
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_non_inference_programming_error_does_not_switch(tmp_path):
    local = StubProvider("ollama", [ValueError("bad local schema")])
    cloud = StubProvider("openai_compat", [])
    trace = Trace(trace_dir=str(tmp_path))
    provider = LocalCloudFallbackProvider(local, "qwen", cloud, "deepseek", "deepseek-chat", trace)
    try:
        with pytest.raises(ValueError, match="bad local schema"):
            await provider.complete([], model="qwen")
        assert not cloud.models
        assert not provider._switched
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_cloud_budget_signals_finalization_before_exhaustion(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "model_fallback_max_tokens", 48_000)
    local = StubProvider("ollama", [OllamaOutputError("MODEL_OUTPUT_LIMIT")])
    response = LLMResponse({"role": "assistant", "content": "tools checked"}, usage={"prompt_tokens": 10_000, "completion_tokens": 2_000})
    cloud = StubProvider("cloud", [response, response])
    trace = Trace(trace_dir=str(tmp_path))
    try:
        provider = LocalCloudFallbackProvider(local, "local", cloud, "remote", "fixture", trace)
        assert provider.should_finalize is False
        await provider.complete([], model="local")
        assert provider.should_finalize is True
        assert provider._cloud_tokens == 12_000
        await provider.complete([], model="remote", max_tokens=8_000)
        assert provider._cloud_tokens == 24_000
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_cloud_failure_is_not_retried_or_switched_back(tmp_path):
    local = StubProvider("ollama", [OllamaOutputError("MODEL_STREAM_INCOMPLETE")])
    cloud = StubProvider("openai_compat", [RuntimeError("cloud down")])
    trace = Trace(trace_dir=str(tmp_path))
    provider = LocalCloudFallbackProvider(local, "qwen", cloud, "deepseek", "deepseek-chat", trace)
    try:
        with pytest.raises(RuntimeError, match="cloud down"):
            await provider.complete([], model="qwen")
        assert local.models == ["qwen"]
        assert cloud.models == ["deepseek"]
        assert provider._switched
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_cloud_token_budget_bounds_outputs_and_stops_later_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "model_fallback_max_tokens", 1_024)
    local = StubProvider("ollama", [OllamaOutputError("MODEL_OUTPUT_INVALID")])
    cloud = StubProvider("openai_compat", [LLMResponse({"role": "assistant", "content": "ok"})])
    trace = Trace(trace_dir=str(tmp_path))
    provider = LocalCloudFallbackProvider(local, "qwen", cloud, "deepseek", "deepseek-chat", trace)
    try:
        await provider.complete([], model="qwen")
        assert cloud.max_tokens[0] < 1_024
        with pytest.raises(BudgetExceededError, match="云端回退 token 预算不足"):
            await provider.complete([], model="deepseek")
        assert cloud.models == ["deepseek"]
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_local_windows_reserve_cloud_time_for_tools_and_full_itinerary(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_acting_timeout_s", 225)
    monkeypatch.setattr(settings, "ollama_generation_timeout_s", 300)
    monkeypatch.setattr(settings, "llm_timeout_s", 180)
    actual_timeout = asyncio.timeout
    delays = []

    def record_timeout(delay):
        delays.append(delay)
        return actual_timeout(delay)

    monkeypatch.setattr("agent.llm.fallback.asyncio.timeout", record_timeout)
    response = LLMResponse({"role": "assistant", "content": "ok"})
    local = StubProvider("ollama", [response] * 4)
    cloud = StubProvider("cloud", [])
    trace = Trace(trace_dir=str(tmp_path))
    try:
        provider = LocalCloudFallbackProvider(local, "local", cloud, "remote", "fixture", trace)
        for phase_limit in (225, 90):
            await RunGuard(wall_timeout_s=600).wait(provider.complete([], model="local"), timeout_s=phase_limit)
        for phase_limit in (300, 100):
            await RunGuard(wall_timeout_s=600).wait(provider.complete_streamed(
                [], model="local", force_tool="local__submit_answer", on_answer=lambda _: None,
            ), timeout_s=phase_limit)
        assert delays == pytest.approx([150, 60, 240, 80], abs=0.25)
        assert cloud.models == []
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_local_soft_timeout_reserves_phase_time_for_cloud(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_acting_timeout_s", 0.135)

    class SlowLocal(StubProvider):
        async def complete(self, *args, **kwargs):
            self.models.append(kwargs["model"])
            await asyncio.Event().wait()

    local = SlowLocal("ollama", [])
    cloud = StubProvider("cloud", [LLMResponse({"role": "assistant", "content": "recovered"})])
    trace = Trace(trace_dir=str(tmp_path))
    try:
        provider = LocalCloudFallbackProvider(local, "local", cloud, "remote", "fixture", trace)
        result = await RunGuard(wall_timeout_s=5).wait(provider.complete([], model="local"), timeout_s=1)
        assert result.message["content"] == "recovered"
        assert cloud.models == ["remote"]
        assert "local_soft_timeout" in trace.path.read_text(encoding="utf-8")
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_long_local_window_is_not_capped_by_cloud_http_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_acting_timeout_s", 3600)
    monkeypatch.setattr(settings, "llm_timeout_s", 180)
    actual_timeout = asyncio.timeout
    delays = []

    def capture(delay):
        delays.append(delay)
        return actual_timeout(delay)

    monkeypatch.setattr("agent.llm.fallback.asyncio.timeout", capture)
    local = StubProvider("ollama", [LLMResponse({"role": "assistant", "content": "ok"})])
    cloud = StubProvider("cloud", [])
    trace = Trace(trace_dir=str(tmp_path))
    try:
        provider = LocalCloudFallbackProvider(local, "local", cloud, "remote", "fixture", trace)
        with request_runtime(time.monotonic() + 7200):
            await provider.complete([], model="local")
        assert delays == pytest.approx([2400], abs=0.25)
        assert cloud.models == []
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_user_cancel_and_expired_hard_deadline_never_switch(tmp_path):
    started = asyncio.Event()

    class SlowLocal(StubProvider):
        async def complete(self, *args, **kwargs):
            started.set()
            await asyncio.Event().wait()

    cloud = StubProvider("cloud", [])
    trace = Trace(trace_dir=str(tmp_path))
    try:
        provider = LocalCloudFallbackProvider(SlowLocal("ollama", []), "local", cloud, "remote", "fixture", trace)
        task = asyncio.create_task(provider.complete([], model="local"))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        with request_runtime(time.monotonic() - 1), pytest.raises(TimeoutError):
            await provider.complete([], model="local")
        assert cloud.models == []
    finally:
        trace.close()
