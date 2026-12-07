"""Targeted P0/P1/P2 regressions for gateway, fallback, ollama, and openai_compat."""

from __future__ import annotations

import asyncio
import inspect
import json

import httpx
import pytest

from agent.llm.base import LLMProvider, LLMResponse
from agent.llm.fallback import LocalCloudFallbackProvider
from agent.llm.gateway import CircuitBreaker, Endpoint, EndpointState, LLMGateway
from agent.llm.ollama import OllamaOutputError, OllamaProvider
from agent.llm.openai_compat import OpenAICompatProvider
from agent.llm.runtime import RecoveryLimitReached
from agent.runtime.trace import Trace
from agent.tools_local.control import ITINERARY_SCHEMA
from tests.llm.test_llm_gateway import StubProvider


@pytest.mark.asyncio
async def test_gateway_releases_half_open_probe_on_recovery_limit_and_cancel():
    now = [100.0]
    breaker = CircuitBreaker(threshold=1, cooldown_s=10.0, clock=lambda: now[0])

    class AbortProvider(LLMProvider):
        name = "abort"

        def __init__(self, exc: BaseException) -> None:
            self._exc = exc

        async def complete(self, messages, tools=None, *, model, **kwargs):
            raise self._exc

        def normalize_message(self, raw_message):
            return raw_message

        def estimate_cost(self, usage, model):
            return 0.0

    for exc in (RecoveryLimitReached("limit"), asyncio.CancelledError()):
        breaker = CircuitBreaker(threshold=1, cooldown_s=10.0, clock=lambda: now[0])
        ep = Endpoint("ep1", AbortProvider(exc), "m1")
        ep.state = EndpointState.open
        ep.opened_at = 0.0
        gw = LLMGateway([ep], breaker=breaker)
        with pytest.raises(type(exc)):
            await gw.complete([{"role": "user", "content": "hi"}], model="m1")
        assert "ep1" not in breaker._probes
        assert breaker.allow(ep) is True


@pytest.mark.asyncio
async def test_gateway_stream_releases_half_open_probe_on_generator_exit():
    breaker = CircuitBreaker(threshold=1, cooldown_s=10.0, clock=lambda: 100.0)

    class StreamProv(LLMProvider):
        name = "stream"

        async def complete(self, messages, tools=None, *, model, **kwargs):
            raise AssertionError("not used")

        async def complete_stream(self, messages, *, model, temperature):
            yield {"type": "delta", "text": "part1"}
            yield {"type": "delta", "text": "part2"}

        def normalize_message(self, raw_message):
            return raw_message

        def estimate_cost(self, usage, model):
            return 0.0

    ep = Endpoint("ep-stream", StreamProv(), "m1")
    ep.state = EndpointState.open
    ep.opened_at = 0.0
    gw = LLMGateway([ep], breaker=breaker)
    agen = gw.complete_stream([{"role": "user", "content": "hi"}], model="m1")
    first = await anext(agen)
    assert first == {"type": "delta", "text": "part1"}
    assert "ep-stream" in breaker._probes
    await agen.aclose()
    assert "ep-stream" not in breaker._probes
    assert breaker.allow(ep) is True


@pytest.mark.asyncio
async def test_fallback_forwards_on_thinking_and_excludes_local_tokens_from_cloud_cost(tmp_path):
    assert "on_thinking" in inspect.signature(LocalCloudFallbackProvider.complete_streamed).parameters

    class ThinkingLocal(LLMProvider):
        name = "ollama"

        async def complete(self, messages, tools=None, *, model, **kwargs):
            raise AssertionError("streamed expected")

        async def complete_streamed(
            self, messages, tools=None, *, model, on_answer, on_progress=None, on_thinking=None, **kwargs
        ):
            assert on_thinking is not None
            on_thinking("local reasoning")
            raise OllamaOutputError("MODEL_OUTPUT_LIMIT", usage={"prompt_tokens": 100_000, "completion_tokens": 50_000})

        def normalize_message(self, raw_message):
            return raw_message

        def estimate_cost(self, usage, model):
            return 0.0

    cloud = OpenAICompatProvider(base_url="https://cloud.example/v1", api_key="test")
    cloud.complete_streamed = StubProvider(  # type: ignore[method-assign]
        "openai_compat",
        [LLMResponse({"role": "assistant", "content": "ok"}, usage={"prompt_tokens": 1_000, "completion_tokens": 500})],
    ).complete_streamed
    trace = Trace(trace_dir=str(tmp_path))
    thinking_events: list[str] = []
    provider = LocalCloudFallbackProvider(
        ThinkingLocal(), "qwen3.5:4b", cloud, "deepseek-chat", "deepseek-chat", trace,
    )
    try:
        response = await provider.complete_streamed(
            [], model="ignored", on_answer=lambda _: None, on_thinking=thinking_events.append,
        )
        assert thinking_events == ["local reasoning", ""]
        assert response.usage == {"prompt_tokens": 101_000, "completion_tokens": 50_500}
        # Only cloud tokens (1000 input @ 2.0/M + 500 output @ 8.0/M = 0.002 + 0.004 = 0.006) are billed.
        assert provider.estimate_cost(response.usage, "qwen3.5:4b") == pytest.approx(0.006)
        assert provider.estimate_cost(dict(response.usage), "qwen3.5:4b") == pytest.approx(0.006)
    finally:
        await cloud._client.close()
        trace.close()


def test_ollama_payload_guards_malformed_args_and_removes_min_items():
    provider = OllamaProvider()
    payload = provider._payload(
        [{"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "function": {"name": "x", "arguments": "{bad-json"}}
        ]}],
        None,
        model="m",
        temperature=0.0,
        force_tool=None,
        max_tokens=None,
    )
    assert payload["messages"][0]["tool_calls"][0]["function"]["arguments"] == {}

    ans_payload = provider._answer_payload(
        {"messages": [{"role": "user", "content": "杭州2天"}]},
        ITINERARY_SCHEMA,
    )
    t_props = ans_payload["format"]["properties"]["transport"]["items"]["properties"]
    assert "minItems" not in t_props["route_steps"]
    assert "minItems" not in t_props["alternatives"]

    task = {"candidate_id": "c1", "allowed_paths": ["/transport/0/alternatives"], "fields": {}}
    rep_payload = provider._repair_payload(
        {"messages": [{"role": "user", "content": "【局部修正任务】\n" + json.dumps(task)}], "options": {"num_predict": 4096}},
        {"type": "object", "properties": {"candidate_id": {"type": "string"}, "changes": {"type": "array", "items": {"type": "object"}}}},
    )
    assert "minItems" not in rep_payload["format"]["properties"]["changes"]["items"]["properties"]["value"]


@pytest.mark.asyncio
async def test_ollama_stream_rejects_malformed_json_line_and_recovers_json_mode_after_tool_transition(
    sample_itinerary,
):
    bad_provider = OllamaProvider()
    bad_provider._client = httpx.AsyncClient(
        base_url="http://localhost/",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, content="{bad-json\n")),
    )
    try:
        with pytest.raises(OllamaOutputError) as caught:
            await bad_provider.complete([], model="m")
        assert caught.value.code == "MODEL_STREAM_INCOMPLETE"
    finally:
        await bad_provider._client.aclose()

    captured: list[dict] = []

    def handler(request):
        body = json.loads(request.content)
        captured.append(body)
        if len(captured) == 1:
            return httpx.Response(200, content=json.dumps({
                "message": {"tool_calls": [{"function": {"name": "local__submit_answer", "arguments": {}}}]},
                "done": True, "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 2,
            }))
        if len(captured) == 2:
            return httpx.Response(200, content=json.dumps({
                "message": {"content": '{"answer": "truncated'},
                "done": True, "done_reason": "length", "prompt_eval_count": 10, "eval_count": 12288,
            }))
        return httpx.Response(200, content=json.dumps({
            "message": {"content": json.dumps(sample_itinerary, ensure_ascii=False)},
            "done": True, "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 200,
        }))

    provider = OllamaProvider(
        context_tokens=65_536, max_output_tokens=24_576, adaptive_output_tokens=True,
    )
    await provider._client.aclose()
    provider._client = httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handler))
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
    try:
        res = await provider.complete(
            [{"role": "user", "content": "杭州1天"}], tools, model="m",
        )
        assert len(captured) == 3
        assert captured[1]["options"]["num_predict"] == 12_288
        assert captured[2]["options"]["num_predict"] == 24_576
        assert json.loads(res.message["tool_calls"][0]["function"]["arguments"])["days"]
    finally:
        await provider._client.aclose()


def test_ollama_adaptive_output_tokens_flag_controls_scaling():
    fixed = OllamaProvider(context_tokens=65_536, max_output_tokens=24_576, adaptive_output_tokens=False)
    adaptive = OllamaProvider(context_tokens=65_536, max_output_tokens=24_576, adaptive_output_tokens=True)
    fixed_payload = fixed._answer_payload({"messages": [{"role": "user", "content": "杭州1天"}]}, ITINERARY_SCHEMA)
    adaptive_payload = adaptive._answer_payload({"messages": [{"role": "user", "content": "杭州1天"}]}, ITINERARY_SCHEMA)
    assert fixed_payload["options"]["num_predict"] == 24_576
    assert adaptive_payload["options"]["num_predict"] == 12_288


@pytest.mark.asyncio
async def test_openai_compat_resolves_models_yaml_relative_to_project_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    provider = OpenAICompatProvider(base_url="https://cloud.example/v1", api_key="test")
    try:
        assert provider.estimate_cost({"prompt_tokens": 1_000_000, "completion_tokens": 0}, "deepseek-chat") == 2.0
    finally:
        await provider._client.close()


@pytest.mark.asyncio
async def test_fallback_cost_accounting_for_local_switch_and_post_switch_cloud_events(tmp_path):
    class CostedLocal(LLMProvider):
        name = "ollama"

        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, messages, tools=None, *, model, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    {"role": "assistant", "content": "local ok"},
                    usage={"prompt_tokens": 500, "completion_tokens": 100},
                )
            raise OllamaOutputError("MODEL_OUTPUT_LIMIT", usage={"prompt_tokens": 1_000, "completion_tokens": 200})

        def normalize_message(self, raw_message):
            return raw_message

        def estimate_cost(self, usage, model):
            return round((usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)) * 0.000001, 6)

    cloud = OpenAICompatProvider(base_url="https://cloud.example/v1", api_key="test")
    cloud.complete = StubProvider(  # type: ignore[method-assign]
        "openai_compat",
        [
            LLMResponse({"role": "assistant", "content": "switch ok"}, usage={"prompt_tokens": 1_000, "completion_tokens": 500}),
            LLMResponse({"role": "assistant", "content": "cloud ok"}, usage={"prompt_tokens": 2_000, "completion_tokens": 1_000}),
        ],
    ).complete
    trace = Trace(trace_dir=str(tmp_path))
    provider = LocalCloudFallbackProvider(
        CostedLocal(), "qwen3.5:4b", cloud, "deepseek-chat", "deepseek-chat", trace,
    )
    try:
        local_resp = await provider.complete([], model="qwen3.5:4b")
        switch_resp = await provider.complete([], model="qwen3.5:4b")
        cloud_resp = await provider.complete([], model="qwen3.5:4b")

        # Simulate runner.py replaying JSON-decoded trace usage dicts with the initial local model name.
        local_decoded = json.loads(json.dumps(local_resp.usage))
        switch_decoded = json.loads(json.dumps(switch_resp.usage))
        cloud_decoded = json.loads(json.dumps(cloud_resp.usage))

        assert provider.estimate_cost(local_decoded, "qwen3.5:4b") == pytest.approx(0.0006)
        assert provider.estimate_cost(switch_decoded, "qwen3.5:4b") == pytest.approx(0.006)
        assert provider.estimate_cost(cloud_decoded, "qwen3.5:4b") == pytest.approx(0.012)
        # Unseen direct cloud usage after switch is not under-billed by _local_failed_usage.
        assert provider.estimate_cost({"prompt_tokens": 2_000, "completion_tokens": 1_000}, "deepseek-chat") == pytest.approx(0.012)
    finally:
        await cloud._client.close()
        trace.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_fallback_strips_ollama_only_kwargs_for_cloud_complete_and_streamed(tmp_path, streamed):
    class FailingLocal(LLMProvider):
        name = "ollama"

        async def complete(self, messages, tools=None, *, model, **kwargs):
            raise OllamaOutputError("MODEL_OUTPUT_LIMIT", usage={"prompt_tokens": 100, "completion_tokens": 50})

        async def complete_streamed(self, messages, tools=None, *, model, on_answer, on_progress=None, on_thinking=None, **kwargs):
            raise OllamaOutputError("MODEL_OUTPUT_LIMIT", usage={"prompt_tokens": 100, "completion_tokens": 50})

        def normalize_message(self, raw_message):
            return raw_message

        def estimate_cost(self, usage, model):
            return 0.0

    cloud = OpenAICompatProvider(base_url="https://cloud.example/v1", api_key="test")

    async def fake_call_with_retry(payload, **_kwargs):
        return {
            "choices": [{"message": {"role": "assistant", "content": "cloud ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    cloud._call_with_retry = fake_call_with_retry  # type: ignore[method-assign]
    trace = Trace(trace_dir=str(tmp_path))
    provider = LocalCloudFallbackProvider(
        FailingLocal(), "qwen3.5:4b", cloud, "deepseek-chat", "deepseek-chat", trace,
    )
    try:
        if streamed:
            first = await provider.complete_streamed(
                [{"role": "user", "content": "hi"}], model="qwen3.5:4b", on_answer=lambda _: None, defer_submit_generation=True,
            )
            second = await provider.complete_streamed(
                [{"role": "user", "content": "hi"}], model="qwen3.5:4b", on_answer=lambda _: None, defer_submit_generation=True,
            )
        else:
            first = await provider.complete(
                [{"role": "user", "content": "hi"}], model="qwen3.5:4b", defer_submit_generation=True,
            )
            second = await provider.complete(
                [{"role": "user", "content": "hi"}], model="qwen3.5:4b", defer_submit_generation=True,
            )
        assert first.message["content"] == "cloud ok"
        assert second.message["content"] == "cloud ok"
    finally:
        await cloud._client.close()
        trace.close()


@pytest.mark.asyncio
async def test_ollama_non_deferred_retry_resets_answer_and_thinking_callbacks(sample_itinerary):
    calls: list[dict] = []

    def handler(_request):
        calls.append(json.loads(_request.content))
        if len(calls) == 1:
            return httpx.Response(200, content="\n".join([
                json.dumps({"message": {"thinking": "same thinking", "content": "same answer"}, "done": False}),
                json.dumps({"message": {}, "done": True, "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 5}),
            ]))
        return httpx.Response(200, content="\n".join([
            json.dumps({"message": {"thinking": "same thinking", "content": json.dumps(sample_itinerary, ensure_ascii=False)}, "done": False}),
            json.dumps({"message": {}, "done": True, "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 20}),
        ]))

    provider = OllamaProvider()
    await provider._client.aclose()
    provider._client = httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handler))
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
    answers: list[str] = []
    thinkings: list[str] = []
    try:
        res = await provider.complete_streamed(
            [{"role": "user", "content": "杭州2天"}],
            tools,
            model="m",
            on_answer=answers.append,
            on_thinking=thinkings.append,
            defer_submit_generation=False,
        )
        assert len(calls) == 2
        assert "" in answers
        assert thinkings == ["same thinking", "", "same thinking"]
        assert json.loads(res.message["tool_calls"][0]["function"]["arguments"])["days"]
    finally:
        await provider._client.aclose()
