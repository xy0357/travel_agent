"""Capture actual SDK/native request payloads without network access."""

import json
from copy import deepcopy

import httpx
import pytest

from agent.llm.ollama import OllamaProvider
from agent.llm.openai_compat import OpenAICompatProvider
from agent.memory.consolidate import build_summary

EMAIL = "visitor@example.test"
PASSWORD = "synthetic-password-value"


def conversation():
    args = json.dumps({"password": PASSWORD, "email": EMAIL, "phone": "13812345678",  # public-scan: synthetic-fixture
                       "map_places": [{"id": "place-a13812345678"}],  # public-scan: synthetic-fixture
                       "place_ids": ["place-a13812345678", "13812345678"]})  # public-scan: synthetic-fixture
    return [
        {"role": "user", "content": f"杭州两日游 {EMAIL} password={PASSWORD}"},
        {"role": "user", "name": "internal_feedback", "content": "预算1800元"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_a13812345678", "type": "function",  # public-scan: synthetic-fixture
            "function": {"name": "lookup", "arguments": args}}]},
        {"role": "tool", "tool_call_id": "call_a13812345678", "content": args},  # public-scan: synthetic-fixture
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("base_url,keep_pii", [("https://cloud.example.test/v1", False),
                                               ("http://127.0.0.1:11434/v1", True),
                                               ("http://[::1]:11434/v1", True)])
async def test_sdk_boundary_redacts_payload_without_mutating_history(base_url, keep_pii, streamed):
    captured = []

    def handle(request):
        captured.append(json.loads(request.content))
        if captured[-1].get("stream"):
            chunk = {"id": "test", "object": "chat.completion.chunk", "created": 0, "model": "test",
                     "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json={"id": "test", "object": "chat.completion", "created": 0,
            "model": "test", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                            "finish_reason": "stop"}]})

    provider = OpenAICompatProvider(base_url, api_key="offline-test")  # public-scan: synthetic-fixture
    original_client = provider._client
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider._client = original_client.with_options(http_client=client)
        messages = conversation()
        tools = [{"type": "function", "function": {"name": "lookup", "description": EMAIL,
                  "parameters": {"type": "object", "properties": {"password": {"type": "string", "default": PASSWORD}}}}}]
        original = deepcopy((messages, tools))
        try:
            if streamed:
                await provider.complete_streamed(messages, tools, model="test", on_answer=lambda _: None)
            else:
                await provider.complete(messages, tools, model="test")
        finally:
            await original_client.close()
    payload = captured[0]
    rendered = json.dumps(payload)
    assert PASSWORD not in rendered
    assert (EMAIL in rendered) is keep_pii
    assert messages == original[0] and tools == original[1]
    assert payload["messages"][1]["name"] == "internal_feedback"
    assert payload["messages"][2]["tool_calls"][0]["id"] == payload["messages"][3]["tool_call_id"]
    assert json.loads(payload["messages"][2]["tool_calls"][0]["function"]["arguments"])["password"] != PASSWORD
    arguments = json.loads(payload["messages"][2]["tool_calls"][0]["function"]["arguments"])
    assert arguments["place_ids"][0] == arguments["map_places"][0]["id"] == "place-a13812345678"  # public-scan: synthetic-fixture
    if not keep_pii:
        assert arguments["place_ids"][1] != "13812345678"  # public-scan: synthetic-fixture


@pytest.mark.asyncio
async def test_cloud_summary_uses_the_same_privacy_boundary():
    captured = []

    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "{}"}}]})

    provider = OpenAICompatProvider("https://cloud.example.test/v1", api_key="offline-test")  # public-scan: synthetic-fixture
    original_client = provider._client
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        provider._client = original_client.with_options(http_client=client)
        try:
            await build_summary(conversation(), provider, "test")
        finally:
            await original_client.close()
    assert EMAIL not in json.dumps(captured) and PASSWORD not in json.dumps(captured)


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url,keep_pii", [("http://localhost:11434", True),
                                               ("https://remote.example.test", False),
                                               ("http://10.0.0.9:11434", False)])
async def test_native_boundary_keeps_pii_only_on_loopback_and_removes_credentials(base_url, keep_pii):
    captured = []

    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=json.dumps({"message": {"content": "ok"}, "done": True, "done_reason": "stop"}))

    provider = OllamaProvider(base_url)
    await provider._client.aclose()
    async with httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handle)) as client:
        provider._client = client
        messages = conversation()
        original = deepcopy(messages)
        await provider.complete(messages, model="test")
    assert (EMAIL in json.dumps(captured)) is keep_pii
    assert PASSWORD not in json.dumps(captured)
    assert messages == original
