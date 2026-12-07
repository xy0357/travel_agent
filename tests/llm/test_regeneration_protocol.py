"""A forced regeneration is one bounded JSON request on compatible providers."""

import asyncio
import json
from copy import deepcopy
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI

from agent.llm.openai_compat import OpenAICompatProvider
from agent.llm.router import ModelRouter
from agent.runtime.guard import RunGuard
from agent.runtime.recovery import RecoveryLimitReached
from agent.runtime.trace import Trace, replay
from tests.conftest import tool_call

SUBMIT = "local__submit_answer"
DRAFT = {"answer": "杭州行程，未确认信息仍待核验。", "request_summary": {"destination": "杭州"},
         "transport": [], "days": []}
TOOLS = [{"type": "function", "function": {"name": SUBMIT, "parameters": {
    "type": "object", "properties": {"request_summary": {"type": "object"},
                                      "transport": {"type": "array"}, "days": {"type": "array"}},
}}}]
MESSAGES = [{"role": "system", "content": "保留真实来源。"},
            {"role": "user", "name": "user_request", "content": "杭州"},
            {"role": "user", "name": "internal_feedback", "content": "【重新生成行程】\n{}"}]


class ChunkStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def close(self):
        self.closed = True


def _provider():
    return OpenAICompatProvider("http://localhost/v1", "offline-placeholder",  # public-scan: synthetic-fixture
                                prefer_json_regeneration=True, disable_thinking_on_forced_tool=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_json_regeneration_is_a_single_request_with_the_real_submission_schema(streamed):
    provider = _provider()
    before = deepcopy((MESSAGES, TOOLS))
    usage = {"prompt_tokens": 17, "completion_tokens": 13, "prompt_cache_hit_tokens": 9}
    content = json.dumps(DRAFT, ensure_ascii=False)
    if streamed:
        stream = ChunkStream([
            {"choices": [{"delta": {"content": content[:30]}}]},
            {"choices": [{"delta": {"content": content[30:]}, "finish_reason": "stop"}]},
            {"choices": [], "usage": usage},
        ])
        raw = stream
    else:
        raw = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
               "usage": usage}
    provider._call_with_retry = AsyncMock(return_value=raw)
    answers = []
    try:
        if streamed:
            response = await provider.complete_streamed(MESSAGES, TOOLS, model="deepseek-chat",
                                                        force_tool=SUBMIT, on_answer=answers.append)
        else:
            response = await provider.complete(MESSAGES, TOOLS, model="deepseek-chat", force_tool=SUBMIT)
        payload = provider._call_with_retry.call_args.args[0]
        assert payload["response_format"] == {"type": "json_object"}
        assert "tools" not in payload and "tool_choice" not in payload
        assert payload["extra_body"] == {"thinking": {"type": "disabled"}}
        assert SUBMIT in payload["messages"][-1]["content"]
        assert "request_summary" in payload["messages"][-1]["content"]
        assert "parameters" in payload["messages"][-1]["content"]
        call = response.message["tool_calls"][0]
        assert call["function"]["name"] == SUBMIT
        assert json.loads(call["function"]["arguments"]) == DRAFT
        assert response.usage == {"prompt_tokens": 17, "completion_tokens": 13, "cached_tokens": 9}
        assert (MESSAGES, TOOLS) == before
        provider._call_with_retry.assert_awaited_once()
        if streamed:
            assert answers[-1] == DRAFT["answer"]
            assert all("request_summary" not in answer for answer in answers)
            assert stream.closed
    finally:
        await provider._client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("messages, forced", [
    (MESSAGES[:2], SUBMIT),
    ([*MESSAGES[:2], {"role": "user", "name": "user_request", "content": "【重新生成行程】"}], SUBMIT),
    (MESSAGES, "local__revise_answer"),
])
async def test_json_protocol_requires_internal_regeneration_and_submit(messages, forced):
    provider = _provider()
    tools = [*TOOLS, {"type": "function", "function": {"name": "local__revise_answer"}}]
    provider._call_with_retry = AsyncMock(return_value={"choices": [{"message": {"content": "ok"}}]})
    try:
        await provider.complete(messages, tools, model="deepseek-chat", force_tool=forced)
        payload = provider._call_with_retry.call_args.args[0]
        assert "response_format" not in payload
        assert payload["tool_choice"] == {"type": "function", "function": {"name": forced}}
    finally:
        await provider._client.close()


@pytest.mark.asyncio
async def test_other_compatible_providers_keep_native_forced_tools():
    provider = OpenAICompatProvider("http://localhost/v1", "offline-placeholder")  # public-scan: synthetic-fixture
    provider._call_with_retry = AsyncMock(return_value={"choices": [{"message": {"content": "ok"}}]})
    try:
        await provider.complete(MESSAGES, TOOLS, model="other", force_tool=SUBMIT)
        payload = provider._call_with_retry.call_args.args[0]
        assert "response_format" not in payload
        assert payload["tool_choice"] == {"type": "function", "function": {"name": SUBMIT}}
    finally:
        await provider._client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["{}", "[]", '{"request_summary":{},"days":"bad"}',
                                          '{"request_summary":{},"days":[]', '```json\n{}\n```'])
async def test_invalid_json_or_missing_itinerary_shape_is_not_forged_into_a_submission(content):
    provider = _provider()
    provider._call_with_retry = AsyncMock(return_value={"choices": [{
        "message": {"role": "assistant", "content": content}, "finish_reason": "stop",
    }], "usage": {"prompt_tokens": 5, "completion_tokens": 8}})
    try:
        response = await provider.complete(MESSAGES, TOOLS, model="deepseek-chat", force_tool=SUBMIT)
        assert not response.message.get("tool_calls")
        assert response.usage["completion_tokens"] == 8
        provider._call_with_retry.assert_awaited_once()
    finally:
        await provider._client.close()


@pytest.mark.asyncio
async def test_complete_json_candidate_survives_wrong_upstream_tool_calls_without_another_request(tmp_path):
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        wrong = tool_call("bad-route", "data__amap_route", {"from": "杭州", "to": "西湖"})
        wrong["content"] = json.dumps(DRAFT, ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"message": wrong, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 17, "completion_tokens": 13}})

    provider = _provider()
    await provider._client.close()
    provider._client = AsyncOpenAI(base_url="http://localhost/v1", api_key="offline-placeholder", max_retries=0,  # public-scan: synthetic-fixture
                                   http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    guard, trace = RunGuard(), Trace(trace_dir=str(tmp_path))
    try:
        for _ in range(2):
            with guard.recovery.request("repair", trace):
                pass
        with guard.recovery.request("regeneration", trace):
            response = await guard.wait(provider.complete(MESSAGES, TOOLS, model="deepseek-chat", force_tool=SUBMIT))
        guard.account(response.usage)
        assert len(requests) == 1
        assert guard.recovery.attempts == 3
        assert guard.total_tokens == 30
        assert [call["function"]["name"] for call in response.message["tool_calls"]] == [SUBMIT]
        assert json.loads(response.message["tool_calls"][0]["function"]["arguments"]) == DRAFT
        assert replay(trace.path)[-1]["status"] == "completed"
    finally:
        trace.close()
        await provider._client.close()


@pytest.mark.asyncio
async def test_json_stream_cancellation_clears_visible_answer_and_closes_stream():
    entered = asyncio.Event()
    block = asyncio.Event()

    class BlockingStream(ChunkStream):
        async def __aiter__(self):
            yield {"choices": [{"delta": {"content": '{"answer":"临时正文'}}]}
            entered.set()
            await block.wait()

    provider, stream = _provider(), BlockingStream([])
    provider._call_with_retry = AsyncMock(return_value=stream)
    answers = []
    task = asyncio.create_task(provider.complete_streamed(MESSAGES, TOOLS, model="deepseek-chat",
                                                         force_tool=SUBMIT, on_answer=answers.append))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert answers == ["临时正文", ""]
        assert stream.closed
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await provider._client.close()


@pytest.mark.asyncio
async def test_json_stream_without_answer_never_displays_structured_payload():
    provider = _provider()
    candidate = {key: value for key, value in DRAFT.items() if key != "answer"}
    content = json.dumps(candidate, ensure_ascii=False)
    stream = ChunkStream([
        {"choices": [{"delta": {"content": character}}]} for character in content
    ] + [{"choices": [{"delta": {}, "finish_reason": "stop"}]},
         {"choices": [], "usage": {"prompt_tokens": 17, "completion_tokens": 13}}])
    provider._call_with_retry = AsyncMock(return_value=stream)
    answers, phases = [], []
    try:
        response = await provider.complete_streamed(MESSAGES, TOOLS, model="deepseek-chat",
                                                    force_tool=SUBMIT, on_answer=answers.append,
                                                    on_progress=phases.append)
        assert answers == []
        assert phases == ["validating"]
        assert json.loads(response.message["tool_calls"][0]["function"]["arguments"]) == candidate
        assert response.usage == {"prompt_tokens": 17, "completion_tokens": 13}
        assert stream.closed
    finally:
        await provider._client.close()


@pytest.mark.asyncio
async def test_only_deepseek_profile_enables_json_regeneration(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT_LLM_GATEWAY_ENABLED", raising=False)
    monkeypatch.setattr("agent.llm.router.dotenv_values", lambda _: {})
    for name in ("DEEPSEEK", "OPENAI", "GLM"):
        monkeypatch.setenv(f"{name}_BASE_URL", "http://localhost/v1")
        monkeypatch.setenv(f"{name}_API_KEY", "offline-placeholder")  # public-scan: synthetic-fixture
    router = ModelRouter()
    providers = {profile: router.pick(profile_id=profile)[0]
                 for profile in ("deepseek-chat", "openai-gpt", "glm-4.7-flash")}
    try:
        assert {profile: provider._prefer_json_regeneration for profile, provider in providers.items()} == {
            "deepseek-chat": True, "openai-gpt": False, "glm-4.7-flash": False,
        }
    finally:
        for provider in providers.values():
            await provider._client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_truncated_json_completion_is_not_forged_into_a_submission(streamed):
    provider = _provider()
    raw = {"choices": [{"message": {"content": json.dumps(DRAFT)}, "finish_reason": "length"}]}
    if streamed:
        raw = ChunkStream([{"choices": [{"delta": {"content": json.dumps(DRAFT)}, "finish_reason": "length"}]}])
    provider._call_with_retry = AsyncMock(return_value=raw)
    try:
        if streamed:
            response = await provider.complete_streamed(MESSAGES, TOOLS, model="deepseek-chat",
                                                        force_tool=SUBMIT, on_answer=lambda _: None)
        else:
            response = await provider.complete(MESSAGES, TOOLS, model="deepseek-chat", force_tool=SUBMIT)
        assert not response.message.get("tool_calls")
        assert response.finish_reason == "length"
    finally:
        await provider._client.close()


@pytest.mark.asyncio
async def test_json_regeneration_cannot_retry_after_the_third_physical_request(tmp_path, monkeypatch):
    from agent.config import settings

    requests = []
    monkeypatch.setattr(settings, "ollama_repair_max_attempts", 3)
    monkeypatch.setattr("agent.llm.openai_compat.BACKOFF_BASE", 0)

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(503, json={"error": {"message": "temporarily unavailable"}})

    provider = _provider()
    await provider._client.close()
    provider._client = AsyncOpenAI(base_url="http://localhost/v1", api_key="offline-placeholder", max_retries=0,  # public-scan: synthetic-fixture
                                   http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    guard, trace = RunGuard(), Trace(trace_dir=str(tmp_path))
    try:
        for _ in range(2):
            with guard.recovery.request("repair", trace):
                pass
        with pytest.raises(RecoveryLimitReached), guard.recovery.request("regeneration", trace):
            await guard.wait(provider.complete(MESSAGES, TOOLS, model="deepseek-chat", force_tool=SUBMIT))
        assert len(requests) == 1
        assert requests[0]["response_format"] == {"type": "json_object"}
        assert guard.recovery.attempts == 3
        assert guard.recovery.stop_reason == "RECOVERY_LIMIT"
    finally:
        trace.close()
        await provider._client.close()
