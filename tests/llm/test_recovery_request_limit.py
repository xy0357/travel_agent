"""Internal inference retries consume the same corrective request allowance."""

import json

import httpx
import pytest

from agent.config import settings
from agent.llm.ollama import OllamaProvider
from agent.llm.openai_compat import OpenAICompatProvider
from agent.runtime.guard import RunGuard
from agent.runtime.recovery import RecoveryLimitReached
from agent.runtime.trace import Trace, replay


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["ollama", "openai", "gateway"])
async def test_last_correction_request_cannot_start_an_internal_retry(tmp_path, monkeypatch, provider_name):
    monkeypatch.setattr(settings, "ollama_repair_max_attempts", 3)
    monkeypatch.setattr(settings, "ollama_repair_output_tokens", 1024)
    monkeypatch.setattr("agent.llm.openai_compat.BACKOFF_BASE", 0)
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        if provider_name != "ollama":
            return httpx.Response(503, json={"error": {"message": "temporarily unavailable"}})
        return httpx.Response(200, content=json.dumps({
            "message": {"content": "{}"}, "done": True, "done_reason": "length",
            "prompt_eval_count": 7, "eval_count": 11,
        }))

    if provider_name == "ollama":
        provider = OllamaProvider()
        await provider._client.aclose()
        provider._client = httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handle))
    else:
        provider = OpenAICompatProvider("http://localhost/v1", "offline-placeholder")  # public-scan: synthetic-fixture
        await provider._client.close()
        from openai import AsyncOpenAI

        provider._client = AsyncOpenAI(base_url="http://localhost/v1", api_key="offline-placeholder", max_retries=0,  # public-scan: synthetic-fixture
                                      http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    adapter = provider
    if provider_name == "gateway":
        from agent.llm.gateway import Endpoint, LLMGateway

        provider = LLMGateway([Endpoint("offline", adapter, "offline")])
    guard, trace = RunGuard(), Trace(trace_dir=str(tmp_path))
    for _ in range(2):
        with guard.recovery.request("repair", trace):
            pass
    tools = [{"type": "function", "function": {"name": "local__revise_answer", "parameters": {
        "type": "object", "properties": {"candidate_id": {"type": "string"}, "changes": {"type": "array"}},
    }}}]
    try:
        with pytest.raises(RecoveryLimitReached), guard.recovery.request("repair", trace):
            await guard.wait(provider.complete(
                [{"role": "system", "content": "rules"}, {"role": "user", "content": "修正草稿"},
                 {"role": "user", "content": "【局部修正任务】\n" + json.dumps({"candidate_id": "draft", "allowed_paths": [], "fields": {}})}],
                tools, model="offline", force_tool="local__revise_answer", max_tokens=4096,
            ))
        assert len(requests) == 1
        assert guard.recovery.attempts == 3
        assert guard.recovery.stop_reason == "RECOVERY_LIMIT"
        completed = [event for event in replay(trace.path) if event["event"] == "recovery_request" and "duration_ms" in event]
        assert completed[-1]["status"] == "failed"
        assert completed[-1]["duration_ms"] >= 0
        if provider_name == "ollama":
            assert guard.total_tokens == 18
    finally:
        trace.close()
        if provider_name == "ollama":
            await adapter._client.aclose()
        else:
            await adapter._client.close()
