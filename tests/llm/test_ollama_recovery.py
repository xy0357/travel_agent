"""Offline recovery contracts for Ollama's native tool XML parser failures."""

import asyncio
import json
import time
from copy import deepcopy

import httpx
import pytest
from openai import APIStatusError

from agent.llm.ollama import OllamaOutputError, OllamaProvider
from agent.llm.runtime import request_runtime
from agent.tools_local.control import ITINERARY_SCHEMA

PARSE_BODY = (
    b'{"error":"XML syntax error on line 3: element '
    b'\\u003cfunction\\u003e closed by \\u003c/parameter\\u003e"}'
)


def _tools(*, include_lookup=False):
    tools = [{"type": "function", "function": {
        "name": "local__submit_answer", "parameters": ITINERARY_SCHEMA,
    }}]
    if include_lookup:
        tools.append({"type": "function", "function": {
            "name": "data__amap_geocode", "parameters": {"type": "object"},
        }})
    return tools


def _provider(handler):
    provider = OllamaProvider()
    provider._client = httpx.AsyncClient(
        base_url="http://localhost/", transport=httpx.MockTransport(handler),
    )
    return provider


def _messages():
    return [
        {"role": "user", "content": "从上海去苏州当天往返，安排拙政园。"},
        {"role": "assistant", "tool_calls": [{"id": "rail-evidence", "function": {
            "name": "rail__get-tickets", "arguments": "{}",
        }}]},
        {"role": "tool", "tool_call_id": "rail-evidence", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": {"code": "G1001"},
        })},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("deferred", [False, True])
async def test_xml_only_native_parse_failure_preserves_evidence_and_recovers_once(
    sample_itinerary, deferred,
):
    captured, attempts, answers = [], [], []
    messages = _messages()
    original = deepcopy(messages)

    def handle(request):
        captured.append(json.loads(request.content))
        if len(captured) == 1:
            return httpx.Response(500, content=PARSE_BODY)
        return httpx.Response(200, content=json.dumps({
            "message": {"content": json.dumps(sample_itinerary)},
            "done": True, "done_reason": "stop", "prompt_eval_count": 7,
            "eval_count": 11,
        }))

    provider = _provider(handle)
    try:
        with request_runtime(time.monotonic() + 30, lambda **fields: attempts.append(fields)):
            result = await provider.complete_streamed(
                messages, _tools(), model="local-model", on_answer=answers.append,
                defer_submit_generation=deferred,
            )
        assert messages == original
        assert sum(row["stage"] == "ollama_tool_parse_recovery" for row in attempts) == 1
        call = result.message["tool_calls"][0]
        assert call["function"]["name"] == "local__submit_answer"
        if deferred:
            assert len(captured) == 1
            assert json.loads(call["function"]["arguments"]) == {}
            assert result.message["content"] == ""
            assert answers == [""]
            assert result.usage == {"prompt_tokens": 0, "completion_tokens": 0}
            assert any(row["stage"] == "ollama_tool_parse_deferred" for row in attempts)
        else:
            assert len(captured) == 2
            assert "tools" not in captured[1]
            assert "format" in captured[1]
            evidence = next(message for message in captured[1]["messages"] if message.get("role") == "tool")
            assert json.loads(evidence["content"])["data"]["code"] == "G1001"
            assert result.usage == {"prompt_tokens": 7, "completion_tokens": 11}
        assert all("XML syntax error" not in str(row) for row in attempts)
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_deferred_parse_failure_with_other_tools_still_uses_one_json_recovery(sample_itinerary):
    captured = []

    def handle(request):
        captured.append(json.loads(request.content))
        if len(captured) == 1:
            return httpx.Response(500, content=PARSE_BODY)
        return httpx.Response(200, content=json.dumps({
            "message": {"content": json.dumps(sample_itinerary)}, "done": True,
        }))

    provider = _provider(handle)
    try:
        result = await provider.complete(
            _messages(), _tools(include_lookup=True), model="local-model",
            defer_submit_generation=True,
        )
        assert len(captured) == 2
        assert "tools" not in captured[1]
        arguments = json.loads(result.message["tool_calls"][0]["function"]["arguments"])
        assert arguments.get("days")
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_failed_parse_recovery_stops_after_one_attempt_with_a_safe_error():
    captured, answers, attempts = [], [], []

    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(500, content=PARSE_BODY)

    provider = _provider(handle)
    try:
        with (
            request_runtime(time.monotonic() + 30, lambda **fields: attempts.append(fields)),
            pytest.raises(OllamaOutputError) as caught,
        ):
            await provider.complete_streamed(
                _messages(), _tools(), model="local-model", on_answer=answers.append,
            )
        assert caught.value.code == "MODEL_TOOL_PARSE_FAILED"
        assert "单次恢复未成功" in caught.value.public_message
        assert "<function>" not in caught.value.public_message
        assert len(captured) == 2
        assert answers[-1] == ""
        assert attempts[-1]["error_code"] == "MODEL_TOOL_PARSE_FAILED"
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    {"error": "out of memory"}, {"error": "XML syntax error in configuration"},
])
async def test_unrelated_500_errors_do_not_trigger_tool_recovery(body):
    captured = []

    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(500, json=body)

    provider = _provider(handle)
    try:
        with pytest.raises(APIStatusError):
            await provider.complete(_messages(), _tools(), model="local-model")
        assert len(captured) == 1
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_parse_recovery_does_not_start_another_request_after_deadline(monkeypatch):
    from agent.llm import ollama as ollama_module

    captured = []

    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(500, content=PARSE_BODY)

    monkeypatch.setattr(ollama_module, "remaining_seconds", lambda: 0 if captured else 30)
    provider = _provider(handle)
    try:
        with pytest.raises(TimeoutError):
            await provider.complete(_messages(), _tools(), model="local-model")
        assert len(captured) == 1
    finally:
        await provider._client.aclose()


class ThinkingUntilCancelled(httpx.AsyncByteStream):
    def __init__(self):
        self.closed = False
        self.started = asyncio.Event()
    async def __aiter__(self):
        self.started.set()
        while True:
            yield (json.dumps({"message": {"thinking": "check constraints"}}) + "\n").encode()
            await asyncio.sleep(0.005)
    async def aclose(self):
        self.closed = True


def _repair_request():
    from agent.tools_local.base import NATIVE_REGISTRY
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "保留真实铁路"},
                {"role": "user", "content": "【局部修正任务】\n" + json.dumps({
                    "candidate_id": "same-draft", "allowed_paths": ["/days/0/items/0/time_slot"],
                    "fields": {}, "field_errors": [{"code": "day_too_long"}]})}]
    return messages, [{"type": "function", "function": {
        "name": "local__revise_answer", "parameters": NATIVE_REGISTRY["revise_answer"].parameters}}]


@pytest.mark.asyncio
async def test_thinking_repair_uses_one_request_and_preserves_scope():
    captured, attempts = [], []
    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=json.dumps({"message": {"content": json.dumps({
            "candidate_id": "same-draft", "changes": [{"path": "/days/0/items/0/time_slot", "value": "09:00-10:00"}]})},
            "done": True, "done_reason": "stop"}))
    provider = _provider(handle)
    messages, tools = _repair_request()
    original = deepcopy(messages)
    try:
        with request_runtime(time.monotonic()+0.5, lambda **data: attempts.append(data)):
            result = await provider.complete(messages, tools, model="local", force_tool="local__revise_answer")
        assert [r["think"] for r in captured] == [True]
        schema = captured[0]["format"]["properties"]
        assert schema["candidate_id"]["enum"] == ["same-draft"]
        assert schema["changes"]["items"]["properties"]["path"]["enum"] == ["/days/0/items/0/time_slot"]
        assert messages == original
        assert json.loads(result.message["tool_calls"][0]["function"]["arguments"])["candidate_id"] == "same-draft"
        assert sum(a.get("stage") == "ollama_request" for a in attempts) == 1
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_cancelled_repair_closes_stream_without_retry():
    captured = []
    stream = ThinkingUntilCancelled()
    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, stream=stream)
    provider = _provider(handle)
    messages, tools = _repair_request()
    try:
        task = asyncio.create_task(provider.complete(messages, tools, model="local", force_tool="local__revise_answer"))
        await asyncio.wait_for(stream.started.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(captured) == 1 and stream.closed
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_stalled_repair_stops_at_the_run_guard_phase_deadline():
    from agent.runtime.guard import RunGuard

    captured, streams = [], []
    def handle(request):
        captured.append(json.loads(request.content)); stream=ThinkingUntilCancelled(); streams.append(stream)
        return httpx.Response(200, stream=stream)
    provider = _provider(handle)
    messages, tools = _repair_request()
    try:
        guard = RunGuard(wall_timeout_s=1)
        with pytest.raises(TimeoutError):
            await guard.wait(provider.complete(messages, tools, model="local", force_tool="local__revise_answer"), timeout_s=0.03)
        assert len(captured) == 1 and all(s.closed for s in streams)
    finally:
        await provider._client.aclose()


class _FixedThinkingStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[str]):
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for text in self._chunks:
            yield (json.dumps({"message": {"thinking": text}}, ensure_ascii=False) + "\n").encode()
            await asyncio.sleep(0)

    async def aclose(self):
        self.closed = True


@pytest.mark.asyncio
async def test_thinking_loop_aborts_stream_and_recovers_with_think_false():
    captured, attempts = [], []
    streams = []
    clause = "However, the instruction says若 path 是 /days/N/items，value 必须一次包含该日修订后的完整 items 数组。\n"
    loop_stream = _FixedThinkingStream([clause for _ in range(40)])

    def handle(request):
        req = json.loads(request.content)
        captured.append(req)
        if len(captured) == 1:
            streams.append(loop_stream)
            return httpx.Response(200, stream=loop_stream)
        return httpx.Response(
            200,
            content=json.dumps({
                "message": {
                    "content": json.dumps({
                        "candidate_id": "same-draft",
                        "changes": [{"path": "/days/0/items/0/time_slot", "value": "09:00-10:00"}],
                    })
                },
                "done": True,
                "done_reason": "stop",
            }),
        )

    provider = _provider(handle)
    messages, tools = _repair_request()
    try:
        with request_runtime(time.monotonic() + 30, lambda **fields: attempts.append(fields)):
            result = await provider.complete_streamed(
                messages,
                tools,
                model="local",
                on_answer=lambda _t: None,
                force_tool="local__revise_answer",
            )
        assert len(captured) == 2
        assert captured[0]["think"] is True
        assert captured[1]["think"] is False
        assert streams[0].closed is True
        assert any(
            row.get("stage") == "ollama_thinking_recovery" and row.get("reason") == "thinking_loop"
            for row in attempts
        )
        assert json.loads(result.message["tool_calls"][0]["function"]["arguments"])["candidate_id"] == "same-draft"
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_thinking_char_limit_aborts_stream_and_recovers_with_think_false():
    captured, attempts = [], []
    # Unique chunks totaling > 3600 chars to exercise char-limit breaker rather than repetition
    unique_chunks = [f"step-{idx:04d}-" + ("x" * 110) + "\n" for idx in range(45)]
    char_stream = _FixedThinkingStream(unique_chunks)

    def handle(request):
        req = json.loads(request.content)
        captured.append(req)
        if len(captured) == 1:
            return httpx.Response(200, stream=char_stream)
        return httpx.Response(
            200,
            content=json.dumps({
                "message": {
                    "content": json.dumps({
                        "candidate_id": "same-draft",
                        "changes": [{"path": "/days/0/items/0/time_slot", "value": "09:00-10:00"}],
                    })
                },
                "done": True,
                "done_reason": "stop",
            }),
        )

    provider = _provider(handle)
    messages, tools = _repair_request()
    try:
        with request_runtime(time.monotonic() + 30, lambda **fields: attempts.append(fields)):
            result = await provider.complete_streamed(
                messages,
                tools,
                model="local",
                on_answer=lambda _t: None,
                force_tool="local__revise_answer",
            )
        assert len(captured) == 2
        assert captured[1]["think"] is False
        assert char_stream.closed is True
        assert any(
            row.get("stage") == "ollama_thinking_recovery" and row.get("reason") == "thinking_char_limit"
            for row in attempts
        )
        assert json.loads(result.message["tool_calls"][0]["function"]["arguments"])["candidate_id"] == "same-draft"
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_progress_thinking_delta_bounds_snapshot_size():
    from agent.llm.base import LLMResponse
    from agent.runtime.progress import _complete_with_progress

    emitted: list[str] = []

    class _FakeTrace:
        def event(self, name: str, **fields):
            if name == "thinking_delta":
                emitted.append(str(fields.get("text") or ""))

    class _FakeProvider:
        async def complete_streamed(self, *, on_answer, on_progress, on_thinking):
            on_progress("thinking")
            on_thinking("A" * 5000)
            on_answer("done")
            return LLMResponse(message={"role": "assistant", "content": "done"})

    await _complete_with_progress(_FakeProvider(), _FakeTrace())
    assert emitted
    assert max(len(item) for item in emitted) <= 1205
