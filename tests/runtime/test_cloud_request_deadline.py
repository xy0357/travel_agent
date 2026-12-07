"""Cloud request deadlines cover active SSE streams and cancellation cleanup."""

import asyncio
import json
import time
from copy import deepcopy

import httpx
import pytest

from agent.config import settings
from agent.integrations.registry import build_test_registry
from agent.llm.openai_compat import OpenAICompatProvider
from agent.runtime import orchestrator
from agent.runtime.guard import RunGuard
from agent.runtime.trace import Trace, replay
from tests.conftest import tool_call


def _frame(delta=None, *, finish=None, usage=None):
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish}]
    return ("data: " + json.dumps({"choices": choices, "usage": usage}) + "\n\n").encode()


class ActiveSSE(httpx.AsyncByteStream):
    def __init__(self, frames, *, tail=None, close_delay=0.0):
        self.frames = frames
        self.tail = tail
        self.close_delay = close_delay
        self.activity = 0
        self.closed = False
        self.close_cancelled = False

    async def __aiter__(self):
        for frame in self.frames:
            yield frame
        while self.tail is not None:
            await asyncio.sleep(0.005)
            self.activity += 1
            yield self.tail

    async def aclose(self):
        try:
            await asyncio.sleep(self.close_delay)
        except asyncio.CancelledError:
            self.close_cancelled = True
            raise
        finally:
            self.closed = True


async def _provider(stream, *, timeout=0.06):
    provider = OpenAICompatProvider("http://localhost/v1", "offline-test", timeout_s=timeout)
    await provider._client._client.aclose()
    requests = []

    async def serve(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

    provider._client._client = httpx.AsyncClient(transport=httpx.MockTransport(serve))
    _ = provider._client.chat.completions
    return provider, requests


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", [
    b": heartbeat\n\n",
    _frame({"reasoning_content": "ignored reasoning"}),
    _frame({"tool_calls": [{"index": 0, "function": {"arguments": " "}}]}),
])
async def test_active_cloud_stream_stops_at_configured_absolute_deadline(tail):
    stream = ActiveSSE([_frame({"content": "provisional"})], tail=tail)
    provider, requests = await _provider(stream, timeout=0.18)
    snapshots = []
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError) as failure:
            await RunGuard(wall_timeout_s=0.9).wait(provider.complete_streamed(
                [], model="fixture", on_answer=snapshots.append,
            ))
        assert time.monotonic() - started < 0.5
        assert failure.value.code == "MODEL_REQUEST_TIMEOUT"
        assert snapshots[-1] == ""
        assert stream.activity > 1 and stream.closed
        assert len(requests) == 1
    finally:
        await provider._client.close()


@pytest.mark.asyncio
async def test_terminal_choice_keeps_following_usage_and_exact_arguments():
    arguments = json.dumps({"answer": "正文", "days": [], "transport": []}, ensure_ascii=False)
    stream = ActiveSSE([
        _frame({"tool_calls": [{"index": 0, "id": "draft", "function": {
            "name": "local__submit_answer", "arguments": arguments[:14],
        }}]}),
        _frame({"tool_calls": [{"index": 0, "function": {"arguments": arguments[14:]}}]}),
        _frame({}, finish="tool_calls"),
        _frame(usage={"prompt_tokens": 17, "completion_tokens": 23}),
        b"data: [DONE]\n\n",
    ])
    provider, requests = await _provider(stream, timeout=0.3)
    try:
        response = await RunGuard(wall_timeout_s=1).wait(provider.complete_streamed(
            [], model="fixture", on_answer=lambda _text: None,
        ))
        assert response.message["tool_calls"][0]["function"]["arguments"] == arguments
        assert response.usage == {"prompt_tokens": 17, "completion_tokens": 23}
        assert stream.closed and len(requests) == 1
    finally:
        await provider._client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["heartbeats", "missing_finish", "cancel"])
async def test_failed_cloud_stream_accounts_received_usage_and_clears_answer(ending):
    frames = [_frame({"content": "provisional"})]
    if ending == "heartbeats":
        frames.append(_frame({}, finish="stop"))
    frames.append(_frame(usage={"prompt_tokens": 17, "completion_tokens": 23}))
    stream = ActiveSSE(frames, tail=None if ending == "missing_finish" else b": heartbeat\n\n")
    provider, requests = await _provider(stream)
    guard = RunGuard(wall_timeout_s=0.6)
    snapshots = []
    try:
        task = asyncio.create_task(guard.wait(provider.complete_streamed(
            [], model="fixture", on_answer=snapshots.append,
        )))
        if ending == "cancel":
            while stream.activity == 0:
                await asyncio.sleep(0.001)
            task.cancel()
        expected = TypeError if ending == "missing_finish" else asyncio.CancelledError if ending == "cancel" else TimeoutError
        with pytest.raises(expected):
            await task
        assert guard.total_tokens == 40
        assert snapshots[-1] == ""
        assert stream.closed and len(requests) == 1
    finally:
        await provider._client.close()


@pytest.mark.asyncio
async def test_sdk_cleanup_after_deadline_is_bounded():
    stream = ActiveSSE([_frame({"content": "provisional"})], tail=b": heartbeat\n\n", close_delay=0.4)
    provider, requests = await _provider(stream)
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            await RunGuard(wall_timeout_s=0.6).wait(provider.complete_streamed(
                [], model="fixture", on_answer=lambda _text: None,
            ))
        assert time.monotonic() - started < 0.3
        assert stream.closed and stream.close_cancelled
        assert len(requests) == 1
    finally:
        await provider._client.close()


@pytest.mark.asyncio
async def test_nonstreaming_headers_obey_absolute_request_timeout():
    provider = OpenAICompatProvider("http://localhost/v1", "offline-test", timeout_s=0.06)
    await provider._client._client.aclose()
    requests = []

    async def stalled_headers(request):
        requests.append(request)
        await asyncio.Event().wait()

    provider._client._client = httpx.AsyncClient(transport=httpx.MockTransport(stalled_headers))
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            await RunGuard(wall_timeout_s=0.6).wait(provider.complete([], model="fixture"))
        assert time.monotonic() - started < 0.3
        assert len(requests) == 1
    finally:
        await provider._client.close()


@pytest.mark.asyncio
async def test_shorter_run_deadline_accounts_usage_without_waiting_for_request_cap():
    stream = ActiveSSE([
        _frame({"content": "provisional"}),
        _frame(usage={"prompt_tokens": 17, "completion_tokens": 23}),
    ], tail=b": heartbeat\n\n")
    provider, requests = await _provider(stream, timeout=1)
    guard = RunGuard(wall_timeout_s=0.06)
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            await guard.wait(provider.complete_streamed([], model="fixture", on_answer=lambda _text: None))
        assert time.monotonic() - started < 0.3
        assert guard.total_tokens == 40
        assert stream.closed and len(requests) == 1
    finally:
        await provider._client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("route_done", [True, False])
async def test_cloud_planned_run_submits_after_verified_collection(
    tmp_path, monkeypatch, sample_itinerary, fake_llm_factory, route_done,
):
    from agent.planning.models import PlanStep, StepStatus, TaskPlan
    from agent.runtime.state import _PlanningOutcome

    query = "上海去杭州玩一天，帮我查地点、交通并排行程。"
    route = StepStatus.done if route_done else StepStatus.pending
    plan = TaskPlan(goal=query, steps=[
        PlanStep(id="geo", goal="定位地点", capability="geo", status=StepStatus.done),
        PlanStep(id="route", goal="查询路线", capability="route", status=route),
    ])

    async def planning(**_kwargs):
        return _PlanningOutcome(plan, True, {"geo"})

    class Cloud(fake_llm_factory):
        name = "openai_compat"

    model = Cloud([(tool_call(f"draft-{index}", "local__submit_answer", sample_itinerary), None)
                   for index in range(2)])
    monkeypatch.setattr(orchestrator, "_plan_phase", planning)
    await orchestrator.run_agent(query, registry=build_test_registry(), llm=model, max_steps=1,
                                 trace=Trace(trace_dir=str(tmp_path)))
    assert model.request_options[0]["force_tool"] == ("local__submit_answer" if route_done else None)


@pytest.mark.asyncio
async def test_cloud_loop_keeps_finalization_reserve_without_starting_request(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "wall_timeout_s", 60)
    provider, requests = await _provider(ActiveSSE([]))
    try:
        result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=provider,
                                              enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
        assert result["status"] == "timeout"
        assert requests == []
    finally:
        await provider._client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_name", ["fake", "unknown-offline"])
async def test_generic_provider_reaches_model_before_whole_run_cancellation(
    tmp_path, monkeypatch, fake_llm_factory, provider_name,
):
    monkeypatch.setattr(settings, "wall_timeout_s", 0.04)
    cancelled = asyncio.Event()

    class SlowProvider(fake_llm_factory):
        name = provider_name

        async def complete(self, *_args, **_kwargs):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=SlowProvider([]),
                                          enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert result["status"] == "timeout"
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_third_correction_deadline_retains_candidate_without_fourth_request(
    tmp_path, monkeypatch, sample_itinerary,
):
    monkeypatch.setattr(settings, "ollama_repair_max_attempts", 3)
    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"][0].update(time_slot="08:00-21:00", duration_min=780, fixed_time=True)
    stream = ActiveSSE([_frame({"content": "provisional"})], tail=b": heartbeat\n\n")
    provider, requests = await _provider(stream)
    original_serve = provider._client._client._transport.handler

    async def scripted(request):
        if len(requests) == 3:
            return await original_serve(request)
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            message = tool_call("draft", "local__submit_answer", draft)
        else:
            prompt = next(json.loads(m["content"].split("\n", 1)[1]) for m in payload["messages"]
                          if str(m.get("content") or "").startswith("【局部修正任务】\n"))
            message = tool_call(str(len(requests)), "local__revise_answer", {
                "candidate_id": prompt["candidate_id"], "changes": [],
            })
        delta = deepcopy(message)
        delta["tool_calls"][0]["index"] = 0
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=ActiveSSE([
            _frame(delta, finish="tool_calls"),
            _frame(usage={"prompt_tokens": 10, "completion_tokens": 5}),
            b"data: [DONE]\n\n",
        ]))

    provider._client._client._transport = httpx.MockTransport(scripted)

    async def identity(raw, *_args, **_kwargs):
        return raw

    monkeypatch.setattr(settings, "llm_timeout_s", 0.06)
    monkeypatch.setattr(settings, "wall_timeout_s", 120)
    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", identity)
    trace = Trace(trace_dir=str(tmp_path))
    try:
        async with asyncio.timeout(1):
            result = await orchestrator.run_agent("杭州一日游", registry=build_test_registry(), llm=provider,
                                                  model="fixture", enable_planning=False, trace=trace)
        end = next(event for event in replay(result["trace_path"]) if event["event"] == "run_end")
        assert len(requests) == 4
        assert end["recovery_attempts"] == 3
        assert end["repair_stop_reason"] == "REPAIR_TIMEOUT"
        assert any(event.get("code") == "MODEL_REQUEST_TIMEOUT" for event in replay(result["trace_path"]))
        assert result["itinerary"] is not None
        assert result["itinerary"]["days"][0]["items"][0]["title"] == draft["days"][0]["items"][0]["title"]
        assert result["status"] in {"timeout", "failed"}
        assert result["issues"]
        assert stream.closed
    finally:
        trace.close()
        await provider._client.close()
