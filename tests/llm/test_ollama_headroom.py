"""Repair output allowances and real native-schema context boundaries."""

import asyncio
import json
from copy import deepcopy

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError

from agent.config import settings
from agent.errors import BudgetExceededError
from agent.llm.ollama import OllamaOutputError, OllamaProvider
from agent.llm.runtime import remaining_token_budget, request_runtime
from agent.prompting.metrics import estimate_tokens
from agent.runtime.guard import RunGuard
from agent.tools_local.base import NATIVE_REGISTRY
from agent.tools_local.control import (
    ITINERARY_SCHEMA,
    revise_answer,  # noqa: F401 - registers the native schema
)


def repair_request():
    task = {"candidate_id": "real-candidate", "allowed_paths": ["/days/0/items"],
            "fields": {"/days/0/items": []}, "field_errors": []}
    messages = [{"role": "system", "content": "保留证据"},
                {"role": "user", "content": "上海到杭州，保留西湖和孤山"},
                {"role": "user", "content": "【局部修正任务】\n" + json.dumps(task)}]
    tools = [{"type": "function", "function": {
        "name": "local__revise_answer", "parameters": NATIVE_REGISTRY["revise_answer"].parameters}}]
    patch = {"candidate_id": "real-candidate", "changes": [{"path": "/days/0/items", "value": []}]}
    return messages, tools, patch


async def provider_for(handler, **kwargs):
    provider = OllamaProvider(context_tokens=65_536, max_output_tokens=24_576,
                              adaptive_output_tokens=True, **kwargs)
    await provider._client.aclose()
    provider._client = httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handler))
    return provider


def completed(patch, *, reason="stop"):
    return httpx.Response(200, content=json.dumps({"message": {"content": json.dumps(patch)},
                                                  "done": True, "done_reason": reason,
                                                  "prompt_eval_count": 11, "eval_count": 3000}))


def input_tokens(body):
    return sum(estimate_tokens(json.dumps(message, ensure_ascii=False)) for message in body["messages"]) + estimate_tokens(
        json.dumps(body.get("format") or body.get("tools") or [], ensure_ascii=False))


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_limit,expected", [(None, 16_384), (1024, 1024), (512, 512)])
async def test_repair_allowance_uses_configured_cap_and_respects_explicit_caller(monkeypatch, caller_limit, expected):
    monkeypatch.setattr(settings, "ollama_repair_output_tokens", 16_384)
    captured = []
    messages, tools, patch = repair_request()
    provider = await provider_for(lambda request: (captured.append(json.loads(request.content)), completed(patch))[1])
    try:
        await provider.complete(messages, tools, model="local", force_tool="local__revise_answer", max_tokens=caller_limit)
        assert captured[0]["options"]["num_predict"] == expected
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_repair_compacts_tool_data_and_old_history_before_reducing_allowance(monkeypatch):
    monkeypatch.setattr(settings, "ollama_repair_output_tokens", 16_384)
    captured = []
    messages, tools, patch = repair_request()
    messages[2:2] = [{"role": "assistant", "content": "较早推演" * 15_000},
                     {"role": "tool", "tool_call_id": "real-rail-call", "content": json.dumps({
                         "ok": True, "tool": "rail__get-tickets", "data": {"code": "G1001", "details": "资料" * 25_000}})}]
    original = deepcopy(messages)
    provider = await provider_for(lambda request: (captured.append(json.loads(request.content)), completed(patch))[1])
    try:
        await provider.complete(messages, tools, model="local", force_tool="local__revise_answer")
        body = captured[0]
        assert body["options"]["num_predict"] == 16_384
        assert input_tokens(body) + 16_384 + 512 <= 65_536
        assert messages == original
        assert original[1] in body["messages"] and original[-1] in body["messages"]
        evidence = next(m for m in body["messages"] if m.get("tool_call_id") == "real-rail-call")
        assert json.loads(evidence["content"])["data"]["code"] == "G1001"
        assert body["format"]["properties"]["candidate_id"]["enum"] == ["real-candidate"]
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_native_schema_counts_toward_context_and_only_real_headroom_is_sent(monkeypatch):
    monkeypatch.setattr(settings, "ollama_repair_output_tokens", 16_384)
    captured = []
    messages, tools, patch = repair_request()
    messages[0]["content"] += "规则" * 24_000
    tools[0]["function"]["parameters"] = deepcopy(tools[0]["function"]["parameters"])
    tools[0]["function"]["parameters"]["description"] = "结构约束" * 1500
    provider = await provider_for(lambda request: (captured.append(json.loads(request.content)), completed(patch))[1])
    try:
        await provider.complete(messages, tools, model="local", force_tool="local__revise_answer")
        body = captured[0]
        assert 4096 <= body["options"]["num_predict"] < 16_384
        assert input_tokens(body) + body["options"]["num_predict"] + 512 <= 65_536
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_length_limited_repair_retries_once_with_larger_allowance(monkeypatch):
    monkeypatch.setattr(settings, "ollama_repair_output_tokens", 16_384)
    captured = []
    messages, tools, patch = repair_request()
    def handle(request):
        captured.append(json.loads(request.content))
        return completed(patch, reason="length" if len(captured) == 1 else "stop")
    provider = await provider_for(handle)
    try:
        response = await provider.complete(messages, tools, model="local", force_tool="local__revise_answer")
        assert [body["options"]["num_predict"] for body in captured] == [16_384, 24_576]
        assert response.usage["completion_tokens"] == 6000
        assert json.loads(response.message["tool_calls"][0]["function"]["arguments"]) == patch
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_limit,request_count", [(None, 2), (1024, 1)])
async def test_length_retry_stops_at_provider_or_caller_limit(monkeypatch, caller_limit, request_count):
    monkeypatch.setattr(settings, "ollama_repair_output_tokens", 16_384)
    captured = []
    messages, tools, patch = repair_request()
    provider = await provider_for(lambda request: (captured.append(json.loads(request.content)), completed(patch, reason="length"))[1])
    try:
        with pytest.raises(OllamaOutputError, match="长度上限"):
            await provider.complete(messages, tools, model="local", force_tool="local__revise_answer", max_tokens=caller_limit)
        assert len(captured) == request_count
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_cancelled_repair_never_retries():
    messages, tools, _ = repair_request()
    captured = []
    async def handle(request):
        captured.append(json.loads(request.content))
        raise asyncio.CancelledError
    provider = await provider_for(handle)
    try:
        with pytest.raises(asyncio.CancelledError):
            await provider.complete(messages, tools, model="local", force_tool="local__revise_answer")
        assert len(captured) == 1
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_repair_stream_can_deliver_more_than_2048_tokens_without_losing_patch_scope():
    messages, tools, patch = repair_request()
    patch["changes"][0]["value"] = [{"title": "西湖", "tips": "保留真实查询证据" * 400}]
    text = json.dumps(patch, ensure_ascii=False)
    assert estimate_tokens(text) > 2048
    captured = []
    def handle(request):
        captured.append(json.loads(request.content))
        chunks = [{"message": {"content": text[:len(text) // 2]}},
                  {"message": {"content": text[len(text) // 2:]}, "done": True,
                   "done_reason": "stop", "eval_count": estimate_tokens(text)}]
        return httpx.Response(200, content="\n".join(json.dumps(chunk) for chunk in chunks))
    provider = await provider_for(handle)
    try:
        response = await provider.complete(messages, tools, model="local", force_tool="local__revise_answer")
        assert json.loads(response.message["tool_calls"][0]["function"]["arguments"]) == patch
        assert response.usage["completion_tokens"] > 2048
        assert len(captured) == 1
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_oversized_native_schema_is_rejected_before_http():
    messages, tools, patch = repair_request()
    tools = deepcopy(tools)
    tools[0]["function"]["parameters"]["description"] = "结构规则" * 20_000
    captured = []
    provider = await provider_for(lambda request: (captured.append(request), completed(patch))[1])
    try:
        with pytest.raises(OllamaOutputError) as caught:
            await provider.complete(messages, tools, model="local", force_tool="local__revise_answer")
        assert caught.value.code == "MODEL_CONTEXT_LIMIT"
        assert captured == []
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_context_bound_length_failure_does_not_repeat_same_allowance():
    messages, tools, patch = repair_request()
    messages[0]["content"] += "规则" * 25_000
    captured = []
    provider = await provider_for(lambda request: (captured.append(json.loads(request.content)), completed(patch, reason="length"))[1])
    try:
        with pytest.raises(OllamaOutputError) as caught:
            await provider.complete(messages, tools, model="local", force_tool="local__revise_answer")
        assert caught.value.code == "MODEL_OUTPUT_LIMIT"
        assert len(captured) == 1
        assert input_tokens(captured[0]) + captured[0]["options"]["num_predict"] + 512 <= 65_536
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_two_day_final_itinerary_retries_after_output_length_with_headroom(sample_itinerary):
    from agent.tools_local.control import ITINERARY_SCHEMA

    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(start_date="2026-11-21", end_date="2026-11-22")
    second_day = deepcopy(draft["days"][0])
    second_day["date"] = "2026-11-22"
    draft["days"].append(second_day)
    text = json.dumps(draft, ensure_ascii=False)
    captured = []

    def handle(request):
        captured.append(json.loads(request.content))
        limited = len(captured) == 1
        return httpx.Response(200, content=json.dumps({
            "message": {"content": "{" if limited else text},
            "done": True, "done_reason": "length" if limited else "stop",
            "prompt_eval_count": 100, "eval_count": 16_384 if limited else 100,
        }))

    provider = await provider_for(handle)
    messages = [
        {"role": "system", "content": "输出完整行程 JSON"},
        {"role": "user", "content": "杭州玩两天，2026-11-21出发"},
    ]
    tools = [{"type": "function", "function": {
        "name": "local__submit_answer", "parameters": deepcopy(ITINERARY_SCHEMA),
    }}]
    try:
        response = await provider.complete(
            messages, tools, model="local", force_tool="local__submit_answer",
        )
        assert len(captured) == 2
        assert captured[0]["options"]["num_predict"] >= 16_384
        assert captured[1]["options"]["num_predict"] > captured[0]["options"]["num_predict"]
        result = json.loads(response.message["tool_calls"][0]["function"]["arguments"])
        assert len(result["days"]) == 2
        assert result["request_summary"]["start_date"] == "2026-11-21"
        assert result["request_summary"]["end_date"] == "2026-11-22"
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_failed_length_recovery_keeps_both_attempts_usage_for_run_budget():
    messages, tools, patch = repair_request()
    captured = []
    provider = await provider_for(lambda request: (captured.append(request), completed(patch, reason="length"))[1])
    try:
        with pytest.raises(OllamaOutputError) as caught:
            await provider.complete(messages, tools, model="local", force_tool="local__revise_answer")
        assert len(captured) == 2
        assert caught.value.usage == {"prompt_tokens": 22, "completion_tokens": 6000}
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("run_budget,prior_usage,request_count", [(100_000, 1000, 2), (23_000, 1000, 1), (40_000, 1000, 2)])
async def test_repair_retry_deducts_completed_usage_and_next_prompt_from_run_budget(run_budget, prior_usage, request_count):
    messages, tools, patch = repair_request()
    captured = []
    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=json.dumps({
            "message": {"content": json.dumps(patch)}, "done": True,
            "done_reason": "length" if len(captured) == 1 else "stop",
            "prompt_eval_count": 1000, "eval_count": 16_384 if len(captured) == 1 else 1000,
        }))
    provider = await provider_for(handle)
    guard = RunGuard(max_tokens=run_budget)
    guard.account({"completion_tokens": prior_usage})
    try:
        if request_count == 1:
            with pytest.raises(OllamaOutputError) as caught:
                await guard.wait(provider.complete(messages, tools, model="local", force_tool="local__revise_answer"))
            assert caught.value.usage == {"prompt_tokens": 1000, "completion_tokens": 16_384}
            assert guard.total_tokens == prior_usage
        else:
            response = await guard.wait(provider.complete(messages, tools, model="local", force_tool="local__revise_answer"))
            assert response.usage == {"prompt_tokens": 2000, "completion_tokens": 17_384}
            retry = captured[1]
            expected_cap = min(24_576, run_budget - prior_usage - 17_384 - input_tokens(retry) - 512)
            assert retry["options"]["num_predict"] == expected_cap
        assert len(captured) == request_count
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,expected", [("timeout", APITimeoutError), ("connect", APIConnectionError), ("status", APIStatusError)])
async def test_failed_second_request_keeps_completed_usage_and_guard_accounts_once(failure, expected):
    messages, tools, patch = repair_request()
    captured = []
    def handle(request):
        captured.append(request)
        if len(captured) == 1:
            return completed(patch, reason="length")
        if failure == "timeout":
            raise httpx.ReadTimeout("stalled", request=request)
        if failure == "connect":
            raise httpx.ConnectError("offline", request=request)
        return httpx.Response(503, json={"error": "unavailable"})
    provider = await provider_for(handle)
    guard = RunGuard(max_tokens=100_000)
    guard.account({"completion_tokens": 1000})
    try:
        with pytest.raises(expected) as caught:
            await guard.wait(provider.complete(messages, tools, model="local", force_tool="local__revise_answer"))
        assert caught.value.usage == {"prompt_tokens": 11, "completion_tokens": 3000}
        assert guard.total_tokens == 4011
        assert len(captured) == 2
    finally:
        await provider._client.aclose()


def test_request_token_budget_is_optional_and_restored_after_nested_contexts():
    assert remaining_token_budget() is None
    with request_runtime(float("inf"), token_budget=40_000):
        assert remaining_token_budget() == 40_000
        with request_runtime(float("inf"), token_budget=20_000):
            assert remaining_token_budget() == 20_000
        assert remaining_token_budget() == 40_000
    assert remaining_token_budget() is None


@pytest.mark.asyncio
async def test_guard_never_exposes_negative_remaining_token_budget():
    async def observed_budget():
        return remaining_token_budget()

    guard = RunGuard(max_tokens=1000)
    guard.account({"completion_tokens": 1200})
    assert await guard.wait(observed_budget()) == 0
    assert remaining_token_budget() is None


@pytest.mark.asyncio
async def test_cancelled_second_attempt_keeps_only_completed_usage():
    messages, tools, patch = repair_request()
    captured = []
    def handle(request):
        captured.append(request)
        if len(captured) == 1:
            return completed(patch, reason="length")
        raise asyncio.CancelledError

    provider = await provider_for(handle)
    try:
        with pytest.raises(asyncio.CancelledError) as caught:
            await provider.complete(messages, tools, model="local", force_tool="local__revise_answer")
        assert caught.value.usage == {"prompt_tokens": 11, "completion_tokens": 3000}
        assert len(captured) == 2
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["repair", "itinerary", "tools"])
async def test_first_request_full_schema_and_output_fit_remaining_run_budget(mode):
    messages, tools, patch = repair_request()
    force_tool = "local__revise_answer"
    if mode == "itinerary":
        tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
        messages = messages[:2]
        force_tool = "local__submit_answer"
        patch = {"answer": "摘要", "days": []}
    elif mode == "tools":
        tools = [{"type": "function", "function": {"name": "rail__get-tickets", "description": "铁路参数" * 800,
                                                    "parameters": {"type": "object"}}}]
        messages = messages[:2]
        force_tool = None
    captured = []
    provider = await provider_for(lambda request: (captured.append(json.loads(request.content)), completed(patch))[1])
    guard = RunGuard(max_tokens=11_000)
    guard.account({"completion_tokens": 1000})
    try:
        await guard.wait(provider.complete(messages, tools, model="local", force_tool=force_tool, max_tokens=8709))
        body = captured[0]
        assert input_tokens(body) + body["options"]["num_predict"] + 512 <= 10_000
        assert body["options"]["num_predict"] <= 8709
        assert len(captured) == 1
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_first_request_with_insufficient_schema_budget_raises_budget_error_before_http():
    messages, tools, patch = repair_request()
    captured = []
    provider = await provider_for(lambda request: (captured.append(request), completed(patch))[1])
    try:
        with pytest.raises(BudgetExceededError) as caught:
            await RunGuard(max_tokens=1000).wait(provider.complete(messages, tools, model="local", force_tool="local__revise_answer"))
        assert captured == []
        assert caught.value.usage == {"prompt_tokens": 0, "completion_tokens": 0}
    finally:
        await provider._client.aclose()


