"""Regeneration evidence cannot authorize another data-tool phase."""

import json
from copy import deepcopy

import httpx
import pytest
from openai import AsyncOpenAI

from agent.config import settings
from agent.errors import validate_messages
from agent.integrations.registry import build_test_registry
from agent.llm.openai_compat import OpenAICompatProvider
from agent.runtime import orchestrator
from agent.runtime.recovery import regeneration_context
from agent.runtime.trace import Trace, replay
from tests.conftest import tool_call


def test_regeneration_keeps_source_ids_arguments_and_results_as_inert_evidence():
    messages = [
        {"role": "system", "content": "rules"}, {"role": "user", "content": "重庆到成都"},
        tool_call("rail-evidence", "rail__get-tickets", {"date": "2026-11-21", "from": "重庆北"}),
        {"role": "tool", "tool_call_id": "rail-evidence", "content": '{"ok":true,"data":{"train":"G8612","fare":148}}'},
        tool_call("rejected-draft", "local__submit_answer", {"old_draft": "must not survive"}),
        {"role": "tool", "tool_call_id": "rejected-draft", "content": '{"ok":false}'},
    ]
    before = deepcopy(messages)
    context = regeneration_context(messages, {"reason": "repair_no_progress"})
    rendered = json.dumps(context, ensure_ascii=False)
    assert not any(message.get("tool_calls") or message.get("role") == "tool" for message in context)
    assert all(message.get("name") == "internal_feedback" for message in context[2:])
    assert "rail-evidence" in rendered and "2026-11-21" in rendered and "G8612" in rendered and "148" in rendered
    assert "rejected-draft" not in rendered and "old_draft" not in rendered
    assert "local__submit_answer" in context[-1]["content"]
    assert context[:2] == messages[:2] and messages == before
    validate_messages(context)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_response", ["unavailable_calls", "empty", "mixed_calls"])
async def test_noncompliant_regeneration_is_rejected_before_dispatch_with_usage_and_cap_intact(
    tmp_path, fake_llm_factory, monkeypatch, bad_response,
):
    monkeypatch.setattr(settings, "max_replans", 1)
    monkeypatch.setattr(settings, "ollama_repair_max_attempts", 3)
    monkeypatch.setattr(settings, "ollama_repair_no_progress_rounds", 100)
    draft = {"answer": "杭州草稿", "request_summary": {"destination": "杭州"}, "days": "invalid"}
    routed = []
    original_dispatch = orchestrator._run_tool_calls

    async def dispatch(calls, *args, **kwargs):
        routed.extend(call["id"] for call in calls)
        return await original_dispatch(calls, *args, **kwargs)

    monkeypatch.setattr(orchestrator, "_run_tool_calls", dispatch)

    class Model(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            forced = kwargs.get("force_tool")
            if forced == "local__revise_answer":
                task = next(json.loads(m["content"].split("\n", 1)[1]) for m in messages
                            if str(m.get("content") or "").startswith("【局部修正任务】\n"))
                self.script.append((tool_call(str(len(self.calls)), forced, {
                    "candidate_id": task["candidate_id"], "changes": [],
                }), None))
            elif forced == "local__submit_answer":
                response = tool_call("bad-route", "data__amap_route", {"from": "杭州", "to": "西湖"})
                if bad_response == "empty":
                    response = {"role": "assistant", "content": "{}"}
                elif bad_response == "mixed_calls":
                    response["tool_calls"] += tool_call("bad-submit", forced, {**draft, "days": []})["tool_calls"]
                self.script.append((response, {"prompt_tokens": 17, "completion_tokens": 13}))
            return await super().complete(messages, tools, **kwargs)

    llm = Model([(tool_call("draft", "local__submit_answer", draft), None)])
    result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=llm,
                                          enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    events = replay(result["trace_path"])
    assert len(llm.calls) == 4
    assert result["status"] == "failed"
    assert "bad-route" not in routed and "bad-submit" not in routed
    assert any(event.get("code") == "REGENERATION_PROTOCOL_INVALID" for event in events)
    assert not any(event.get("code") == "TOOL_NOT_AVAILABLE_THIS_PHASE" for event in events)
    end = next(event for event in events if event["event"] == "run_end")
    assert end["recovery_attempts"] == 3
    assert end["recovery_requests_by_phase"] == {"repair": 2, "regeneration": 1}
    assert end["repair_stop_reason"] == "RECOVERY_LIMIT"
    assert end["total_tokens"] == 390
    validate_messages(result["messages"])


@pytest.mark.asyncio
@pytest.mark.parametrize("days, expected_status", [([], "submitted"), ([{"date": "bad", "items": []}], "failed")])
async def test_mock_http_json_regeneration_uses_the_same_real_submission_validation(
    tmp_path, monkeypatch, days, expected_status,
):
    monkeypatch.setattr(settings, "max_replans", 1)
    monkeypatch.setattr(settings, "ollama_repair_max_attempts", 3)
    monkeypatch.setattr(settings, "ollama_repair_no_progress_rounds", 100)
    draft = {"answer": "杭州草稿", "request_summary": {"destination": "杭州"}, "transport": [], "days": "invalid"}
    requests = []

    async def identity(raw, *_args, **_kwargs):
        return raw

    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", identity)
    monkeypatch.setattr(orchestrator, "finalize_output", lambda raw, *_args, **_kwargs: (deepcopy(raw), []))

    def handle(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            message = tool_call("initial", "local__submit_answer", draft)
        elif payload.get("response_format"):
            message = {"role": "assistant", "content": json.dumps({**draft, "days": days}, ensure_ascii=False)}
        else:
            task = next(json.loads(m["content"].split("\n", 1)[1]) for m in payload["messages"]
                        if str(m.get("content") or "").startswith("【局部修正任务】\n"))
            message = tool_call(str(len(requests)), "local__revise_answer", {
                "candidate_id": task["candidate_id"], "changes": [],
            })
        delta = {"content": message.get("content")}
        if message.get("tool_calls"):
            delta["tool_calls"] = [{"index": index, **call} for index, call in enumerate(message["tool_calls"])]
        chunks = [{"choices": [{"index": 0, "delta": delta, "finish_reason": "stop"}]},
                  {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 11}}]
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text="".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n")

    provider = OpenAICompatProvider("http://localhost/v1", "offline-placeholder",  # public-scan: synthetic-fixture
                                    prefer_json_regeneration=True, disable_thinking_on_forced_tool=True)
    await provider._client.close()
    provider._client = AsyncOpenAI(base_url="http://localhost/v1", api_key="offline-placeholder", max_retries=0,  # public-scan: synthetic-fixture
                                   http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    try:
        result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=provider,
                                              model="deepseek-chat", enable_planning=False,
                                              trace=Trace(trace_dir=str(tmp_path)))
        events = replay(result["trace_path"])
        assert len(requests) == 4
        assert result["status"] == expected_status
        assert requests[-1]["response_format"] == {"type": "json_object"}
        assert "tools" not in requests[-1] and "tool_choice" not in requests[-1]
        end = next(event for event in events if event["event"] == "run_end")
        assert end["recovery_attempts"] == 3
        assert end["recovery_requests_by_phase"] == {"repair": 2, "regeneration": 1}
        assert end["total_tokens"] == 72
        if expected_status == "submitted":
            assert result["itinerary"]["days"] == []
        else:
            rejection = next(json.loads(message["content"]) for message in reversed(result["messages"])
                             if str(message.get("tool_call_id") or "").startswith("json-regeneration-"))
            assert rejection["data"]["accepted"] is False
            assert any(error["code"] == "invalid_date" for error in rejection["data"]["field_errors"])
    finally:
        await provider._client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("with_evidence_proof", [False, True])
async def test_regeneration_does_not_require_a_server_rejected_fact_to_be_preserved(
    tmp_path, fake_llm_factory, monkeypatch, sample_itinerary, with_evidence_proof,
):
    monkeypatch.setattr(settings, "max_replans", 1)
    monkeypatch.setattr(settings, "ollama_repair_no_progress_rounds", 100)
    draft = deepcopy(sample_itinerary)
    draft["transport"][0]["source"]["evidence_id"] = "unmatched-route"
    issue = "route_fact_unverified: transport[0]"
    seen_feedback = []

    async def identity(raw, *_args, **_kwargs):
        return raw

    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", identity)
    monkeypatch.setattr(orchestrator, "finalize_output", lambda raw, *_args, **_kwargs: (deepcopy(raw), [issue]))
    evidence_errors = orchestrator._final_evidence_repair_errors

    def server_findings(*args, **kwargs):
        errors = evidence_errors(*args, **kwargs)
        if with_evidence_proof:
            errors = [{**error, "invalid_evidence_id": "unmatched-route"} for error in errors]
        return errors

    monkeypatch.setattr(orchestrator, "_final_evidence_repair_errors", server_findings)

    class Model(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            forced = kwargs.get("force_tool")
            if forced == "local__revise_answer":
                task = next(json.loads(m["content"].split("\n", 1)[1]) for m in messages
                            if str(m.get("content") or "").startswith("【局部修正任务】\n"))
                self.script.append((tool_call(str(len(self.calls)), forced, {
                    "candidate_id": task["candidate_id"], "changes": [],
                }), None))
            elif forced == "local__submit_answer":
                task = next(json.loads(m["content"].split("\n", 1)[1]) for m in messages
                            if str(m.get("content") or "").startswith("【重新生成行程】"))
                seen_feedback.append(task)
                assert bool(task["preserved_transport"]) is (not with_evidence_proof)
                self.script.append((tool_call("bad-route", "data__amap_route", {}), None))
            return await super().complete(messages, tools, **kwargs)

    model = Model([(tool_call("draft", "local__submit_answer", draft), None)])
    result = await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=model,
                                          enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert seen_feedback
    assert result["status"] == "failed"
    assert result["itinerary"]["transport"][0]["source"]["evidence_id"] == "unmatched-route"
    assert issue in result["issues"]
