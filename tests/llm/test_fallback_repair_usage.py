"""Completed local repair attempts remain charged when cloud fallback runs."""

import asyncio

import pytest

from agent.errors import BudgetExceededError
from agent.llm.base import LLMResponse
from agent.llm.fallback import LocalCloudFallbackProvider
from agent.llm.ollama import OllamaOutputError
from agent.runtime.guard import RunGuard
from agent.runtime.trace import Trace
from tests.llm.test_llm_gateway import StubProvider


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("outcome", ["success", "cloud_error", "exhausted"])
async def test_fallback_preserves_completed_repair_usage_and_run_budget(tmp_path, streamed, outcome):
    local_usage = {"prompt_tokens": 1000, "completion_tokens": 16384}
    local = StubProvider("ollama", [OllamaOutputError("MODEL_OUTPUT_LIMIT", usage=local_usage)])
    cloud_error = RuntimeError("cloud failed")
    cloud_error.usage = {"prompt_tokens": 200, "completion_tokens": 100}
    cloud = StubProvider("cloud", [cloud_error if outcome == "cloud_error" else
                                  LLMResponse({"role": "assistant", "content": "ok"},
                                              {"prompt_tokens": 200, "completion_tokens": 100})])
    trace = Trace(trace_dir=str(tmp_path))
    provider = LocalCloudFallbackProvider(local, "local", cloud, "cloud", "fixture", trace)
    guard = RunGuard(max_tokens=17000 if outcome == "exhausted" else 20000)
    request = (provider.complete_streamed([], model="ignored", on_answer=lambda _: None, max_tokens=16384)
               if streamed else provider.complete([], model="ignored", max_tokens=16384))
    try:
        if outcome == "success":
            response = await guard.wait(request)
            guard.account(response.usage)
            assert response.usage == {"prompt_tokens": 1200, "completion_tokens": 16484}
            assert 0 < cloud.max_tokens[0] < 20000 - 17384
        else:
            with pytest.raises(BudgetExceededError if outcome == "exhausted" else RuntimeError):
                await guard.wait(request)
        assert guard.total_tokens == (17384 if outcome == "exhausted" else 17684)
        if outcome == "exhausted":
            assert cloud.models == []
    finally:
        trace.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", [False, True])
async def test_phase_timeout_preserves_completed_attempt_usage(tmp_path, monkeypatch, fallback):
    from agent.config import settings

    class InterruptedLocal(StubProvider):
        async def complete(self, *_args, **_kwargs):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as error:
                error.usage = {"prompt_tokens": 1000, "completion_tokens": 16000}
                raise

    provider = InterruptedLocal("ollama", [])
    trace = Trace(trace_dir=str(tmp_path))
    cloud = StubProvider("cloud", [LLMResponse({"role": "assistant", "content": "ok"},
                                              {"prompt_tokens": 200, "completion_tokens": 100})])
    if fallback:
        monkeypatch.setattr(settings, "ollama_acting_timeout_s", 0.01)
        provider = LocalCloudFallbackProvider(provider, "local", cloud, "cloud", "fixture", trace)
    guard = RunGuard(max_tokens=20000)
    try:
        if fallback:
            response = await guard.wait(provider.complete([], model="fixture"))
            guard.account(response.usage)
            assert guard.total_tokens == 17300
        else:
            with pytest.raises(TimeoutError):
                await guard.wait(provider.complete([], model="fixture"), timeout_s=0.01)
            assert guard.total_tokens == 17000
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_timeout_during_cloud_fallback_preserves_completed_local_usage(tmp_path):
    class StalledCloud(StubProvider):
        async def complete(self, *_args, **_kwargs):
            await asyncio.Event().wait()

    local = StubProvider("ollama", [OllamaOutputError("MODEL_OUTPUT_LIMIT", usage={
        "prompt_tokens": 1000, "completion_tokens": 16384,
    })])
    trace = Trace(trace_dir=str(tmp_path))
    provider = LocalCloudFallbackProvider(local, "local", StalledCloud("cloud", []), "cloud", "fixture", trace)
    guard = RunGuard(max_tokens=20000)
    try:
        with pytest.raises(TimeoutError):
            await guard.wait(provider.complete([], model="fixture"), timeout_s=0.02)
        assert guard.total_tokens == 17384
    finally:
        trace.close()
