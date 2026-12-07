"""Related domain regressions with shared imports and explicit fixtures."""

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import RateLimitError

from agent.config import normalize_proxy_env
from agent.errors import ConfigError
from agent.llm.base import answer_snapshot, partial_answer
from agent.llm.openai_compat import OpenAICompatProvider
from agent.llm.router import ModelRouter
from agent.runtime.orchestrator import _complete_with_progress
from agent.runtime.trace import Trace, replay
from agent.web.app import create_app
from agent.web.projection import _project_event
from tests.conftest import FakeLLM, assistant_text


def test_normalize_proxy_env_removes_ipv6_cidr_tokens(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost,::1,127.0.0.0/8,::1/128")
    normalize_proxy_env()
    assert "::1/128" not in __import__("os").environ["NO_PROXY"]
    assert "::1" in __import__("os").environ["NO_PROXY"]


@pytest.mark.asyncio
async def test_openai_provider_uses_direct_connections_with_inherited_proxy(monkeypatch):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    provider = OpenAICompatProvider(base_url="https://cloud.example/v1", api_key="test")
    try:
        assert provider._client._client.trust_env is False
    finally:
        await provider._client.close()


@pytest.mark.parametrize(("arguments", "expected"), [
    ('{"answer":"中文正文', "中文正文"),
    ('{"answer":"第一行\\n第二行\\', "第一行\n第二行"),
    ('{"answer":"引用\\"内容\\""}', '引用"内容"'),
    ('{"answer":"\\u4e2d\\u65', "中"),
    ('{"answer":"\\ud83d', ""),
    ('{"answer":"\\ud83d\\ude80', "🚀"),
    ('{"nested":{"answer":"不应显示"},"answer":"正文', "正文"),
    ('{"nested":{"answer":"不应显示"}', ""),
    ('{"note":"answer","answer":null}', ""),
])
def test_incomplete_json_exposes_only_answer(arguments, expected):
    assert partial_answer(arguments) == expected


def test_answer_closure_is_separate_from_submission_completion():
    assert answer_snapshot('{"answer":"正文') == ("正文", False)
    assert answer_snapshot('{"answer":"正文", "days":[') == ("正文", True)
    assert answer_snapshot('{"nested":{"answer":"其他内容"}') == ("", False)
    assert answer_snapshot('{"answer":"引用\\"') == ('引用"', False)


class ChunkStream:
    def __init__(self, chunks, error=None):
        self.chunks = chunks
        self.error = error
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.error:
            raise self.error

    async def close(self):
        self.closed = True


def chunk(delta, finish=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


@pytest.mark.asyncio
async def test_streamed_submission_reassembles_arguments_and_usage():
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")
    arguments = json.dumps({"answer": "第一行\n第二行中文", "transport": []}, ensure_ascii=True)
    chunks = [chunk({"reasoning_content": "private reasoning", "tool_calls": [{"index": 0, "id": "c1", "function": {"name": "local__submit_answer", "arguments": ""}}]})]
    chunks += [chunk({"tool_calls": [{"index": 0, "function": {"arguments": char}}]}) for char in arguments]
    chunks += [chunk({}, "tool_calls"), {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 7}}]
    stream = ChunkStream(chunks)
    provider._call_with_retry = AsyncMock(return_value=stream)
    snapshots = []
    result = await provider.complete_streamed([], model="test", on_answer=snapshots.append)
    assert snapshots[-1] == "第一行\n第二行中文"
    assert len(snapshots) > 2
    assert all("private" not in text for text in snapshots)
    assert result.message["tool_calls"][0]["function"]["arguments"] == arguments
    assert result.usage["completion_tokens"] == 7
    assert stream.closed
    assert provider._call_with_retry.call_args.args[0]["stream_options"] == {"include_usage": True}


@pytest.mark.asyncio
async def test_transient_stream_disconnect_reopens_once_and_preserves_usage():
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")
    usage = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 7}}
    first = ChunkStream([chunk({"content": "old draft"}), usage], httpx.ReadError("interrupted"))
    second = ChunkStream([chunk({"content": "new draft"}, "stop"), usage])
    provider._call_with_retry = AsyncMock(side_effect=[first, second])
    snapshots = []
    async with provider._client:
        result = await provider.complete_streamed([], model="test", on_answer=snapshots.append)
    assert first.closed and second.closed
    assert snapshots == ["old draft", "", "new draft"]
    assert result.message["content"] == "new draft"
    assert result.usage == {"prompt_tokens": 20, "completion_tokens": 14}
    assert provider._call_with_retry.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [None, RuntimeError("interrupted")])
async def test_interrupted_stream_clears_draft_and_closes(error):
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")
    stream = ChunkStream([chunk({"content": "partial"})], error)
    provider._call_with_retry = AsyncMock(return_value=stream)
    snapshots = []
    with pytest.raises((RuntimeError, TypeError)):
        await provider.complete_streamed([], model="test", on_answer=snapshots.append)
    assert snapshots == ["partial", ""]
    assert stream.closed


@pytest.mark.asyncio
async def test_compatible_service_that_ignores_stream_retains_completed_result():
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")
    response = {"choices": [{"message": {"role": "assistant", "content": "complete"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 3}}
    provider._call_with_retry = AsyncMock(return_value=json.dumps(response))
    result = await provider.complete_streamed([], model="test", on_answer=lambda _: None)
    assert result.message["content"] == "complete"
    assert result.usage["completion_tokens"] == 3


@pytest.mark.asyncio
async def test_orchestrator_writes_live_snapshots(tmp_path):
    class StreamingFake(FakeLLM):
        async def complete_streamed(self, *args, on_answer, on_progress=None, **kwargs):
            on_answer("实时")
            on_answer("实时正文")
            return await self.complete(*args, **kwargs)

    provider = StreamingFake([(assistant_text("实时正文"), None)])
    trace = Trace("stream-test", str(tmp_path))
    await _complete_with_progress(provider, trace, [], model="test")
    trace.close()
    assert [event["text"] for event in replay(str(trace.path))] == ["", "实时", "实时正文"]


@pytest.mark.asyncio
async def test_closed_answer_is_flushed_before_slow_itinerary_finishes(tmp_path):
    reached_details = asyncio.Event()
    release_details = asyncio.Event()

    class SlowDetailsStream(ChunkStream):
        async def __aiter__(self):
            yield chunk({"tool_calls": [{"index": 0, "id": "submit", "function": {"name": "local__submit_answer", "arguments": '{"answer":"正文'}}]})
            yield chunk({"tool_calls": [{"index": 0, "function": {"arguments": '末尾。","days":['}}]})
            reached_details.set()
            await release_details.wait()
            yield chunk({"tool_calls": [{"index": 0, "function": {"arguments": ']}'}}]})
            yield chunk({}, "tool_calls")

    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")
    stream = SlowDetailsStream([])
    provider._call_with_retry = AsyncMock(return_value=stream)
    trace = Trace("slow-details", str(tmp_path))
    task = asyncio.create_task(_complete_with_progress(provider, trace, [], model="test"))
    try:
        await asyncio.wait_for(reached_details.wait(), timeout=1)
        events = replay(str(trace.path))
        assert not task.done()
        assert [e["text"] for e in events if e["event"] == "answer_delta"][-1] == "正文末尾。"
        assert events[-1]["event"] == "run_progress" and events[-1]["phase"] == "itinerary"
        assert "days" not in json.dumps(events)
        release_details.set()
        response = await task
        assert json.loads(response.message["tool_calls"][0]["function"]["arguments"])["days"] == []
        assert replay(str(trace.path))[-1]["phase"] == "validating"
        assert stream.closed
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        trace.close()


@pytest.mark.asyncio
async def test_throttled_tail_flushes_while_provider_is_waiting_and_cancel_clears(tmp_path):
    reached_tail = asyncio.Event()

    class PausedProvider(FakeLLM):
        async def complete_streamed(self, *args, on_answer, **kwargs):
            on_answer("正文")
            on_answer("正文末尾")
            reached_tail.set()
            await asyncio.Event().wait()

    trace = Trace("tail-flush", str(tmp_path))
    task = asyncio.create_task(_complete_with_progress(PausedProvider([]), trace, [], model="test"))
    try:
        await asyncio.wait_for(reached_tail.wait(), timeout=1)
        await asyncio.sleep(0.18)
        assert replay(str(trace.path))[-1]["text"] == "正文末尾"
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert replay(str(trace.path))[-1]["text"] == ""
        count = len(replay(str(trace.path)))
        await asyncio.sleep(0.15)
        assert len(replay(str(trace.path))) == count
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        trace.close()


def test_snapshot_projection_preserves_long_text_and_redacts_secrets():
    event = _project_event({"event": "answer_delta", "text": "文" * 1500 + " sk-privatecredential", "raw_arguments": "private"})
    assert event["text"].startswith("文" * 1500)
    assert "privatecredential" not in event["text"]
    assert "raw_arguments" not in event


@pytest.mark.asyncio
async def test_gateway_discards_failed_endpoint_draft_before_fallback():
    from agent.llm.gateway import Endpoint, LLMGateway

    class FailingStream(FakeLLM):
        async def complete_streamed(self, *args, on_answer, on_progress, **kwargs):
            on_answer("失败端点的草稿")
            on_progress("itinerary")
            raise RuntimeError("synthetic upstream interruption")

    class HealthyStream(FakeLLM):
        async def complete_streamed(self, *args, on_answer, on_progress, **kwargs):
            on_answer("成功端点的新回答")
            on_progress("answer")
            return await self.complete(*args, **kwargs)

    healthy = HealthyStream([(assistant_text("成功端点的新回答"), None)])
    gateway = LLMGateway([
        Endpoint("failed", FailingStream([]), "test", "primary"),
        Endpoint("healthy", healthy, "test", "secondary"),
    ])
    snapshots = []
    phases = []
    result = await gateway.complete_streamed([], model="test", on_answer=snapshots.append, on_progress=phases.append)
    assert snapshots == ["失败端点的草稿", "", "成功端点的新回答"]
    assert phases == ["itinerary", "model", "answer"]
    assert result.message["content"] == "成功端点的新回答"


@pytest.mark.asyncio
async def test_sse_delivers_snapshots_and_reconnect_resumes_after_event_id(tmp_path):
    class Gateway:
        async def __aexit__(self, *_args):
            pass

    async def run(query, *, trace, **_kwargs):
        trace.event("run_start", query=query)
        trace.event("answer_delta", text="正文第一段")
        await asyncio.sleep(0.01)
        trace.event("answer_delta", text="正文第一段\n第二段")
        trace.event("run_progress", phase="itinerary", label="正在整理行程详情", status="running")
        return {"status": "finished", "answer": "正文第一段\n第二段"}

    app = create_app(trace_dir=tmp_path / "runs", registry_factory=lambda: (object(), Gateway()), run_agent_fn=run, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            created = (await client.post("/api/runs", json={"query": "离线流式测试"})).json()
            url = f"/api/runs/{created['run_id']}/events"
            response = await client.get(url)
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            assert [event["text"] for event in events if event["event"] == "answer_delta"] == ["正文第一段", "正文第一段\n第二段"]
            assert any(event.get("phase") == "itinerary" for event in events)
            resumed = await client.get(url, headers={"Last-Event-ID": "2"})
            events = [json.loads(line[6:]) for line in resumed.text.splitlines() if line.startswith("data: ")]
            assert [event["text"] for event in events if event["event"] == "answer_delta"] == ["正文第一段\n第二段"]
    finally:
        await app.state.run_manager.shutdown()


@pytest.mark.parametrize("phase", ["answer", "itinerary", "validating"])
def test_synthetic_progress_keeps_stream_phase(phase):
    from agent.web.app import RunManager

    actual, tool, label = RunManager._progress_phase({"event": "run_progress", "phase": phase}, "running")
    assert actual == phase and tool is None
    assert label == {"answer": "正在生成回答", "itinerary": "正在整理行程详情", "validating": "正在校验输出"}[phase]


def test_provider_normalize_keeps_tool_calls():
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")

    class Message:
        def model_dump(self, **kwargs):
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "function": {"name": "f", "arguments": "{}"}}
                ],
            }

    message = provider.normalize_message(Message())
    assert message["tool_calls"][0]["id"] == "c1"
    assert message["tool_calls"][0]["type"] == "function"
    assert "content" not in message


def test_zero_cost_with_cache_usage():
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")
    cost = provider.estimate_cost(
        {
            "prompt_tokens": 1_000_000,
            "completion_tokens": 100_000,
            "cached_tokens": 600_000,
        },
        "configured-model",
    )
    assert cost == 0.0


def test_gpt_4o_mini_cost_uses_cached_input_discount():
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")

    cost = provider.estimate_cost(
        {
            "prompt_tokens": 4_400,
            "completion_tokens": 15,
            "cached_tokens": 3_840,
        },
        "gpt-4o-mini",
    )

    assert cost == 0.00254


@pytest.mark.parametrize(("model", "expected"), [
    ("gpt-4o", 25.2),
    ("deepseek-chat", 2.8),
])
def test_current_profile_models_have_nonzero_costs(model, expected):
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")

    assert provider.estimate_cost(
        {"prompt_tokens": 1_000_000, "completion_tokens": 100_000}, model
    ) == expected


def test_cost_without_cache_discount_uses_input_rate():
    from agent.llm.pricing import estimate_usage_cost_cny

    cost = estimate_usage_cost_cny(
        {
            "prompt_tokens": 1_000_000,
            "completion_tokens": 100_000,
            "cached_tokens": 600_000,
        },
        "flat-model",
        prices={"flat-model": {"input": 2.0, "output": 10.0}},
    )

    assert cost == 3.0


@pytest.mark.asyncio
async def test_fake_llm_records_message_snapshot():
    llm = FakeLLM([(assistant_text("好的"), {"prompt_tokens": 1, "completion_tokens": 1})])
    messages = [{"role": "user", "content": "hi"}]
    response = await llm.complete(messages, model="m")
    messages[0]["content"] = "changed"
    assert response.message["content"] == "好的"
    assert llm.calls == [[{"role": "user", "content": "hi"}]]


def test_force_tool_requires_tools():
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")

    async def run():
        await provider.complete(
            [{"role": "user", "content": "hi"}],
            model="m",
            force_tool="submit_answer",
        )

    with pytest.raises(ValueError, match="force_tool"):
        asyncio.run(run())


def test_model_router_ignores_task_but_selects_profile(monkeypatch):
    from agent.config import settings

    monkeypatch.setattr(settings, "llm_base_url", "http://localhost/v1")
    monkeypatch.setattr(settings, "llm_api_key", "test")
    monkeypatch.setenv("AGENT_MODEL_PROFILE_DEFAULT", "openai-gpt")
    router = ModelRouter()
    _, default_model = router.pick("default")
    _, planner_model = router.pick("planner")
    assert default_model == router.profiles["openai-gpt"].model
    assert planner_model == default_model


def test_openai_gpt_profile_uses_project_model_identifier():
    profile = ModelRouter().profiles["openai-gpt"]
    assert profile.model == "gpt-4o"
    assert profile.label == "OpenAI GPT-4o"


def test_model_router_defaults_to_local_qwen_without_env(monkeypatch, tmp_path):
    from agent.llm import router as router_module

    monkeypatch.setattr(router_module, "dotenv_values", lambda _: {})
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT_MODEL_PROFILE_DEFAULT", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost/gpt/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "http://localhost/deepseek/v1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")

    router = ModelRouter()
    assert router.default_profile == "ollama-qwen3.5-4b"
    assert router.pick()[1] == "qwen3.5:4b-64k"
    assert router.pick(profile_id="openai-gpt")[1] == "gpt-4o"
    assert router.pick(profile_id="deepseek-chat")[1] == "deepseek-chat"

    monkeypatch.setenv("AGENT_MODEL_PROFILE_DEFAULT", "deepseek-chat")
    assert ModelRouter().pick()[1] == "deepseek-chat"


def test_model_router_rejects_invalid_explicit_default(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_MODEL_PROFILE_DEFAULT", "removed-profile")
    with pytest.raises(ConfigError, match="默认模型档案不在允许列表中"):
        ModelRouter()


def test_router_passes_configured_llm_timeout(monkeypatch):
    from agent import config
    from agent.llm import router as router_module

    captured = {}

    class Provider:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(config.settings, "llm_base_url", "http://localhost/v1")
    monkeypatch.setattr(config.settings, "llm_api_key", "test")
    monkeypatch.setattr(config.settings, "llm_timeout_s", 180.0)
    monkeypatch.setattr(config.settings, "llm_generation_timeout_s", 420.0)
    monkeypatch.setattr(router_module, "OpenAICompatProvider", Provider)

    monkeypatch.setenv("AGENT_MODEL_PROFILE_DEFAULT", "openai-gpt")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    router_module.ModelRouter().pick()

    assert captured == {
        "base_url": "http://localhost/v1",
        "api_key": "test",
        "timeout_s": 420.0,
        "disable_thinking_on_forced_tool": False,
    }


def test_profiles_select_independent_url_and_key(monkeypatch, tmp_path):
    from agent.llm import router as router_module

    monkeypatch.setattr(router_module, "dotenv_values", lambda _: {})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_MODEL_PROFILE_DEFAULT", "openai-gpt")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gpt.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "gpt-test")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://deepseek.example")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-test")
    monkeypatch.delenv("GLM_API_KEY", raising=False)
    created = []

    class Provider:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr(router_module, "OpenAICompatProvider", Provider)
    router = ModelRouter()
    assert {item["id"]: item["configured"] for item in router.list_profiles()} == {
        "ollama-qwen3.5-4b": True,
        "openai-gpt": True, "deepseek-chat": True, "glm-4.7-flash": False,
    }
    assert router.pick(profile_id="openai-gpt")[1] == router.profiles["openai-gpt"].model
    assert router.pick(profile_id="deepseek-chat")[1] == "deepseek-chat"
    assert [item["base_url"] for item in created] == [
        "https://gpt.example/v1", "https://deepseek.example"
    ]
    assert [item["api_key"] for item in created] == ["gpt-test", "deepseek-test"]
    assert [item["disable_thinking_on_forced_tool"] for item in created] == [False, True]
    router.pick(profile_id="deepseek-chat")
    assert len(created) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("profile_id", "force_tool", "expect_thinking_disabled"),
    [
        ("openai-gpt", "submit_answer", False),
        ("deepseek-chat", None, False),
        ("deepseek-chat", "submit_answer", True),
    ],
)
async def test_profile_tool_choice_controls_thinking(
    monkeypatch, tmp_path, profile_id, force_tool, expect_thinking_disabled
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_MODEL_PROFILE_DEFAULT", "openai-gpt")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost/gpt/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "http://localhost/deepseek/v1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test")
    provider, model = ModelRouter().pick(profile_id=profile_id)
    payloads = []

    async def create(**payload):
        payloads.append(payload)
        return SimpleNamespace(
            choices=[SimpleNamespace(message={"role": "assistant", "content": "ok"})],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    monkeypatch.setattr(provider._client.chat.completions, "create", create)
    messages = [
        {"role": "assistant", "content": "", "reasoning_content": "reasoned", "tool_calls": []},
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
    ]
    await provider.complete(
        messages,
        [{"type": "function", "function": {"name": "submit_answer"}}],
        model=model,
        force_tool=force_tool,
    )

    assert payloads[0]["messages"] == messages
    assert payloads[0]["tool_choice"] == (
        {"type": "function", "function": {"name": force_tool}}
        if force_tool else "auto"
    )
    assert payloads[0].get("extra_body") == (
        {"thinking": {"type": "disabled"}} if expect_thinking_disabled else None
    )


def test_profile_missing_credentials_and_unknown_name(monkeypatch, tmp_path):
    from agent.llm import router as router_module

    monkeypatch.setattr(router_module, "dotenv_values", lambda _: {})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_MODEL_PROFILE_DEFAULT", "openai-gpt")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    router = ModelRouter()
    with pytest.raises(ConfigError, match="未知模型档案"):
        router.pick(profile_id="arbitrary-url")
    with pytest.raises(ConfigError, match="DEEPSEEK_API_KEY"):
        router.pick(profile_id="deepseek-chat")


@pytest.mark.asyncio
async def test_complete_builds_payload_and_usage(monkeypatch):
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")
    captured = {}

    async def create(**payload):
        captured.update(payload)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message={"role": "assistant", "content": "杭州"},
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=2,
                prompt_tokens_details=SimpleNamespace(cached_tokens=3),
            ),
        )

    monkeypatch.setattr(provider._client.chat.completions, "create", create)
    response = await provider.complete(
        [{"role": "user", "content": "杭州西湖在哪？"}],
        model="m",
    )

    assert captured == {
        "model": "m",
        "messages": [{"role": "user", "content": "杭州西湖在哪？"}],
        "temperature": 0.0,
    }
    assert response.message == {"role": "assistant", "content": "杭州"}
    assert response.usage == {
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "cached_tokens": 3,
    }


@pytest.mark.asyncio
async def test_complete_decodes_json_string_response(monkeypatch):
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")

    async def create(**_payload):
        return json.dumps(
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "杭州"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2},
            },
            ensure_ascii=False,
        )

    monkeypatch.setattr(provider._client.chat.completions, "create", create)
    response = await provider.complete(
        [{"role": "user", "content": "杭州西湖在哪？"}],
        model="m",
    )

    assert response.message == {"role": "assistant", "content": "杭州"}
    assert response.usage == {
        "prompt_tokens": 8,
        "completion_tokens": 2,
    }


@pytest.mark.asyncio
async def test_complete_rejects_plain_text_response(monkeypatch):
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")

    async def create(**_payload):
        return "杭州"

    monkeypatch.setattr(provider._client.chat.completions, "create", create)

    with pytest.raises(TypeError, match="服务端返回纯文本"):
        await provider.complete(
            [{"role": "user", "content": "杭州西湖在哪？"}],
            model="m",
        )


@pytest.mark.asyncio
async def test_complete_retries_http_429(monkeypatch):
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="test")
    attempts = 0

    async def create(**_payload):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            request = httpx.Request("POST", "http://localhost/v1/chat/completions")
            response = httpx.Response(429, request=request)
            raise RateLimitError("rate limited", response=response, body={})
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message={"role": "assistant", "content": "恢复成功"},
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    monkeypatch.setattr(provider._client.chat.completions, "create", create)
    monkeypatch.setattr("agent.llm.openai_compat.BACKOFF_BASE", 0)

    response = await provider.complete(
        [{"role": "user", "content": "重试"}],
        model="m",
    )

    assert attempts == 2
    assert response.message["content"] == "恢复成功"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [408, 409, 429, 500, 503])
async def test_transient_failure_has_one_retry_owner(monkeypatch, status):
    from openai import APIStatusError

    attempts = 0

    def unavailable(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(status, request=request, json={"error": {"message": "offline test"}})

    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="offline-test")  # public-scan: synthetic-fixture
    provider._client = provider._client.with_options(http_client=httpx.AsyncClient(transport=httpx.MockTransport(unavailable)))
    monkeypatch.setattr("agent.llm.openai_compat.BACKOFF_BASE", 0)
    try:
        with pytest.raises(APIStatusError):
            await provider.complete([{"role": "user", "content": "offline retry test"}], model="fake")
        assert attempts == 3
    finally:
        await provider._client.close()


def test_model_router_gateway_is_explicit_opt_in(monkeypatch):
    from agent.llm import gateway as gateway_module

    selected = object()
    paths = []

    def build(path):
        paths.append(path)
        return selected

    monkeypatch.setattr(gateway_module, "build_gateway", build)
    monkeypatch.setenv("AGENT_LLM_GATEWAY_ENABLED", "1")
    router = ModelRouter()
    assert router.pick(profile_id="deepseek-chat") == (selected, "deepseek-chat")
    assert router.pick(profile_id="openai-gpt") == (selected, router.profiles["openai-gpt"].model)
    assert len(paths) == 1


def test_model_router_reads_dotenv_from_project_root_outside_repo_cwd(monkeypatch, tmp_path):
    from pathlib import Path

    from agent.llm import router as router_module

    dotenv_paths = []
    monkeypatch.setattr(
        router_module, "dotenv_values",
        lambda path: (dotenv_paths.append(Path(path)) or {}),
    )
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    monkeypatch.chdir(tmp_path)

    provider, model = ModelRouter().pick(profile_id="deepseek-chat")

    assert isinstance(provider, OpenAICompatProvider)
    assert model == "deepseek-chat"
    assert dotenv_paths and set(dotenv_paths) == {router_module.ENV_FILE}
    assert router_module.ENV_FILE.is_absolute()


def test_model_router_gateway_rejects_missing_endpoints_without_leaking(monkeypatch):
    from agent.errors import ConfigError
    from agent.llm import gateway as gateway_module

    monkeypatch.setenv("AGENT_LLM_GATEWAY_ENABLED", "1")
    monkeypatch.setenv("AGENT_MODEL_PROFILE_DEFAULT", "openai-gpt")

    def fail(_path):
        raise ValueError("sensitive upstream detail")

    monkeypatch.setattr(gateway_module, "build_gateway", fail)
    with pytest.raises(ConfigError, match="模型网关未配置") as error:
        ModelRouter().pick()
    assert "sensitive" not in str(error.value)


GLM_URL = "https://open.bigmodel.cn/api/paas/v4/"


@pytest.fixture
def glm_provider(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT_LLM_GATEWAY_ENABLED", raising=False)
    monkeypatch.setenv("GLM_BASE_URL", GLM_URL)
    monkeypatch.setenv("GLM_API_KEY", "offline-glm-key")
    provider, model = ModelRouter().pick(profile_id="glm-4.7-flash")
    assert model == "glm-4.7-flash"
    return provider


def test_glm_profile_selects_independent_credentials_and_caches_provider(monkeypatch, tmp_path):
    from agent.llm import router as router_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENT_LLM_GATEWAY_ENABLED", raising=False)
    monkeypatch.setenv("GLM_BASE_URL", GLM_URL)
    monkeypatch.setenv("GLM_API_KEY", "offline-glm-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gpt.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-gpt-key")
    created = []

    class Provider:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr(router_module, "OpenAICompatProvider", Provider)
    router = ModelRouter()
    provider, model = router.pick(profile_id="glm-4.7-flash")
    assert model == "glm-4.7-flash"
    assert created == [{
        "base_url": GLM_URL,
        "api_key": "offline-glm-key",  # public-scan: synthetic-fixture
        "timeout_s": max(router_module.settings.llm_timeout_s, router_module.settings.llm_generation_timeout_s),
        "disable_thinking_on_forced_tool": False,
        "disable_thinking": True,
        "supports_forced_tool_choice": False,
    }]
    assert router.pick("planner", profile_id="glm-4.7-flash") == (provider, model)
    assert len(created) == 1
    public = next(item for item in router.list_profiles() if item["id"] == model)
    assert public == {
        "id": model, "label": "GLM-4.7-Flash", "model": model, "configured": True,
    }
    assert "offline-glm-key" not in str(router.list_profiles())


def test_glm_empty_key_does_not_fall_back_to_another_profile(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("agent.llm.router.dotenv_values", lambda _path: {})
    monkeypatch.setenv("GLM_BASE_URL", GLM_URL)
    monkeypatch.delenv("GLM_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_LLM_GATEWAY_ENABLED", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-gpt-key")
    router = ModelRouter()
    public = next(item for item in router.list_profiles() if item["id"] == "glm-4.7-flash")
    assert public["configured"] is False
    with pytest.raises(ConfigError, match="GLM_API_KEY") as error:
        router.pick(profile_id="glm-4.7-flash")
    assert "offline-gpt-key" not in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("force_tool", [None, "local__submit_answer", "submit_plan"])
async def test_glm_tool_payload_is_auto_only_and_keeps_caller_context(
    glm_provider, streamed, force_tool,
):
    messages = [{"role": "user", "content": "杭州两日，来源不足请说明"}]
    tools = [
        {"type": "function", "function": {"name": name}}
        for name in ("local__submit_answer", "submit_plan", "osm__search_places")
    ]
    before = deepcopy((messages, tools))
    response = {"choices": [{
        "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop",
    }]}
    glm_provider._call_with_retry = AsyncMock(return_value=response)
    if streamed:
        await glm_provider.complete_streamed(
            messages, tools, model="glm-4.7-flash", force_tool=force_tool,
            on_answer=lambda _: None, max_tokens=128,
        )
    else:
        await glm_provider.complete(
            messages, tools, model="glm-4.7-flash", force_tool=force_tool, max_tokens=128,
        )
    payload = glm_provider._call_with_retry.call_args.args[0]
    assert payload["tool_choice"] == "auto"
    assert payload["extra_body"] == {"thinking": {"type": "disabled"}}
    assert payload["model"] == "glm-4.7-flash"
    assert payload["max_tokens"] == 128
    if force_tool:
        assert [tool["function"]["name"] for tool in payload["tools"]] == [force_tool]
        assert payload["messages"][:-1] == messages
        assert force_tool in payload["messages"][-1]["content"]
    else:
        assert payload["tools"] == tools and payload["messages"] == messages
    assert (messages, tools) == before
    if streamed:
        assert payload["stream"] is True
        assert payload["stream_options"] == {"include_usage": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_glm_no_tool_calls_still_disable_thinking(glm_provider, streamed):
    glm_provider._call_with_retry = AsyncMock(return_value={"choices": [{
        "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop",
    }]})
    if streamed:
        await glm_provider.complete_streamed([], model="glm-4.7-flash", on_answer=lambda _: None)
    else:
        await glm_provider.complete([], model="glm-4.7-flash")
    payload = glm_provider._call_with_retry.call_args.args[0]
    assert "tools" not in payload and "tool_choice" not in payload
    assert payload["extra_body"] == {"thinking": {"type": "disabled"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("tools", [None, [{"type": "function", "function": {"name": "other"}}]])
async def test_glm_unknown_forced_tool_fails_before_request(glm_provider, streamed, tools):
    glm_provider._call_with_retry = AsyncMock()
    with pytest.raises(ValueError, match="force_tool"):
        if streamed:
            await glm_provider.complete_streamed(
                [], tools, model="glm-4.7-flash", force_tool="missing", on_answer=lambda _: None,
            )
        else:
            await glm_provider.complete([], tools, model="glm-4.7-flash", force_tool="missing")
    glm_provider._call_with_retry.assert_not_called()


@pytest.mark.asyncio
async def test_glm_sdk_uses_standard_chat_completions_path(glm_provider):
    captured = []

    def create(request):
        captured.append(str(request.url))
        return httpx.Response(200, json={"choices": [{
            "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop",
        }]})

    glm_provider._client = glm_provider._client.with_options(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(create)),
    )
    try:
        await glm_provider.complete([], model="glm-4.7-flash")
        assert captured == [f"{GLM_URL}chat/completions"]
    finally:
        await glm_provider._client.close()


def test_glm_cost_is_zero():
    provider = OpenAICompatProvider(base_url="http://localhost/v1", api_key="offline-test")  # public-scan: synthetic-fixture
    assert provider.estimate_cost(
        {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}, "glm-4.7-flash",
    ) == 0.0
