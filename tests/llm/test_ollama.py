"""Offline protocol, isolation, streaming and deadline checks for local models."""

import json
import time
from copy import deepcopy

import httpx
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError
from pydantic import ValidationError

from agent.config import Settings, settings
from agent.llm.ollama import (
    OllamaOutputError,
    OllamaProvider,
    _local_tool_schemas,
    _reconcile_budget,
)
from agent.llm.router import ModelRouter
from agent.llm.runtime import request_runtime
from agent.tools_local.control import ITINERARY_SCHEMA


def provider_with_chunks(chunks, captured):
    provider = OllamaProvider()

    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks))

    provider._client = httpx.AsyncClient(
        base_url="http://localhost/", transport=httpx.MockTransport(handle),
    )
    return provider


@pytest.mark.asyncio
async def test_ollama_request_attempt_records_numeric_num_ctx_without_payload(monkeypatch):
    captured = []
    provider = provider_with_chunks(
        [{"message": {"content": "ok"}, "done": True, "done_reason": "stop"}],
        captured,
    )
    attempts = []
    with request_runtime(time.monotonic() + 30, lambda **fields: attempts.append(fields)):
        await provider.complete([], [], model="qwen3.5:4b")

    request_start = next(row for row in attempts if row.get("stage") == "ollama_request_start")
    assert request_start["num_ctx"] == captured[0]["options"]["num_ctx"]
    assert request_start["num_predict"] == captured[0]["options"]["num_predict"]
    assert all(key not in request_start for key in ("messages", "url", "credentials"))
    await provider._client.aclose()


@pytest.mark.asyncio
async def test_itinerary_request_uses_generation_timeout_within_deadline(sample_itinerary, monkeypatch):
    monkeypatch.setattr(settings, "ollama_generation_timeout_s", 300)
    read_timeouts = []

    def handle(request):
        read_timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(200, content=json.dumps({
            "message": {"content": json.dumps(sample_itinerary)}, "done": True, "done_reason": "stop",
        }))

    provider = OllamaProvider(timeout_s=180)
    await provider._client.aclose()
    async with httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handle)) as client:
        provider._client = client
        tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
        for remaining in (400, 210):
            with request_runtime(time.monotonic() + remaining):
                await provider.complete([], tools, model="qwen3.5:4b", force_tool="local__submit_answer")
    assert read_timeouts == pytest.approx([300, 210], abs=0.25)


@pytest.mark.asyncio
async def test_native_tool_parse_failure_recovers_once_with_local_json(sample_itinerary):
    captured = []

    def handle(request):
        captured.append(json.loads(request.content))
        if len(captured) == 1:
            return httpx.Response(500, json={"error": "error parsing tool call: XML syntax error"})
        return httpx.Response(200, content=json.dumps({"message": {"content": json.dumps(sample_itinerary)}, "done": True, "done_reason": "stop"}))

    provider = OllamaProvider()
    provider._client = httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handle))
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
    result = await provider.complete([{"role": "user", "content": "安排杭州2天旅行"}], tools, model="qwen3.5:4b")
    assert len(captured) == 2
    assert captured[0].get("tools") and "tools" not in captured[1]
    assert captured[1].get("format")
    assert result.message["tool_calls"][0]["function"]["name"] == "local__submit_answer"
    await provider._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("status,error", [(500, "out of memory"), (404, "model not found"), (500, "error parsing tool call")])
async def test_parse_recovery_does_not_retry_other_errors_or_json(status, error):
    captured = []

    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(status, json={"error": error})

    provider = OllamaProvider()
    provider._client = httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handle))
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
    with pytest.raises(APIStatusError):
        await provider.complete([], tools, model="qwen3.5:4b", force_tool="local__submit_answer" if "parsing" in error else None)
    assert len(captured) == 1
    await provider._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(("payload", "expected"), [
    ({"error": "out of memory: failed to allocate KV cache"}, "out of memory"),
    ({"error": "api_key=sk-live-abcdef123456 rejected"}, "[REDACTED:credential]"),  # public-scan: synthetic-fixture
])
async def test_service_rejection_keeps_a_redacted_provider_detail(payload, expected):
    def handle(request):
        return httpx.Response(500, json=payload)

    provider = OllamaProvider()
    provider._client = httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handle))
    with pytest.raises(APIStatusError) as caught:
        await provider.complete([], [], model="qwen3.5:4b")
    assert caught.value.status_code == 500
    assert expected in (caught.value.body or "")
    if "sk-live-abcdef123456" in json.dumps(payload):
        assert "sk-live-abcdef123456" not in (caught.value.body or "")
    await provider._client.aclose()


def test_failure_stage_separates_transport_service_and_output_faults():
    from agent.web.runs import _failure_stage

    request = httpx.Request("POST", "http://localhost/api/chat")
    connection = APIConnectionError(request=request)
    assert _failure_stage(connection) == "llm_connection"
    timeout = APITimeoutError(request=request)
    assert _failure_stage(timeout) == "llm_timeout"
    response = httpx.Response(500, request=request)
    assert _failure_stage(APIStatusError("boom", response=response, body="oops")) == "llm_service"
    assert _failure_stage(OllamaOutputError("MODEL_OUTPUT_LIMIT")) == "llm_output"


def test_local_profile_needs_no_key_and_bypasses_cloud_gateway(monkeypatch, tmp_path):
    from agent.llm import gateway as gateway_module

    monkeypatch.setattr(settings, "ollama_context_tokens", 16384)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_MODEL_PROFILE_DEFAULT", "ollama-qwen3.5-4b")
    monkeypatch.setenv("AGENT_LLM_GATEWAY_ENABLED", "1")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")

    def unexpected_gateway(*_args, **_kwargs):
        raise AssertionError("本地档案不得调用云模型网关")

    monkeypatch.setattr(gateway_module, "build_gateway", unexpected_gateway)
    router = ModelRouter()
    provider, model = router.pick()
    assert isinstance(provider, OllamaProvider)
    assert model == "qwen3.5:4b-64k"
    assert router.pick()[0] is provider
    assert str(provider._client.base_url) == "http://localhost:11434/"
    assert provider.max_context_tokens == 16_384
    public = next(p for p in router.list_profiles() if p["id"] == "ollama-qwen3.5-4b")
    assert public["configured"] is True
    assert "localhost" not in str(public)


@pytest.mark.parametrize("context", [24576, 32768, 65536])
def test_local_profile_uses_configured_context(monkeypatch, context):
    monkeypatch.setenv("OLLAMA_CONTEXT_TOKENS", str(context))
    configured = Settings(_env_file=None)
    assert configured.ollama_context_tokens == context
    monkeypatch.setattr(settings, "ollama_context_tokens", configured.ollama_context_tokens)
    provider, _model = ModelRouter().pick(profile_id="ollama-qwen3.5-4b")
    assert provider.max_context_tokens == context


@pytest.mark.parametrize("context", [0, 4096, 262145, "invalid"])
def test_local_context_setting_rejects_invalid_values(monkeypatch, context):
    monkeypatch.setenv("OLLAMA_CONTEXT_TOKENS", str(context))
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.asyncio
async def test_native_stream_normalizes_tools_and_preserves_history():
    captured = []
    provider = provider_with_chunks([
        {"message": {"tool_calls": [{"function": {"name": "local__calculate", "arguments": {"expression": "2+3"}}}]}},
        {"done": True, "done_reason": "stop", "prompt_eval_count": 12, "eval_count": 7},
    ], captured)
    messages = [{"role": "assistant", "tool_calls": [{"id": "old", "function": {"name": "f", "arguments": "{}"}}]}]
    original = deepcopy(messages)
    response = await provider.complete(messages, model="qwen3.5:4b")
    assert messages == original
    assert captured[0]["messages"][0]["tool_calls"][0]["function"]["arguments"] == {}
    assert captured[0]["think"] is False
    assert captured[0]["options"]["num_ctx"] == 16_384
    assert response.message["tool_calls"][0]["id"].startswith("ollama_")
    assert json.loads(response.message["tool_calls"][0]["function"]["arguments"]) == {"expression": "2+3"}
    assert response.usage == {"prompt_tokens": 12, "completion_tokens": 7}
    assert response.finish_reason == "tool_calls"
    assert provider.estimate_cost(response.usage, "qwen3.5:4b") == 0
    await provider._client.aclose()


@pytest.mark.asyncio
async def test_forced_tool_filters_schema_and_caps_output():
    captured = []
    provider = provider_with_chunks([{"done": True}], captured)
    tools = [{"type": "function", "function": {"name": name}} for name in ("f", "submit_answer")]
    await provider.complete([], tools, model="m", force_tool="submit_answer", max_tokens=100)
    assert captured[0]["tools"] == [tools[1]]
    assert any("submit_answer" in m["content"] for m in captured[0]["messages"])
    assert captured[0]["options"]["num_predict"] == 100
    assert provider._payload([], None, "m", 0, None, 100_000)["options"]["num_predict"] == 8192
    with pytest.raises(ValueError, match="force_tool"):
        await provider.complete([], model="m", force_tool="missing")
    await provider._client.aclose()


@pytest.mark.asyncio
async def test_streamed_answer_and_validation_progress():
    provider = provider_with_chunks([
        {"message": {"content": "你好"}}, {"message": {"content": "，厦门"}}, {"done": True},
    ], [])
    answers, phases = [], []
    response = await provider.complete_streamed([], model="m", on_answer=answers.append, on_progress=phases.append)
    assert answers == ["你好", "你好，厦门"]
    assert phases == ["answer", "validating"]
    assert response.message["content"] == "你好，厦门"
    await provider._client.aclose()


@pytest.mark.asyncio
async def test_submit_answer_stream_projects_answer():
    provider = provider_with_chunks([
        {"message": {"tool_calls": [{"function": {"name": "local__submit_answer", "arguments": {"answer": "行程方案", "days": []}}}]}},
        {"done": True},
    ], [])
    answers = []
    await provider.complete_streamed([], model="m", on_answer=answers.append)
    assert answers == ["行程方案"]
    await provider._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks,error", [
    ([{"message": {"content": "未完成"}}], OllamaOutputError),
    ([{"error": "failed"}], OllamaOutputError),
])
async def test_incomplete_or_failed_stream_clears_answer(chunks, error):
    provider = provider_with_chunks(chunks, [])
    answers = []
    with pytest.raises(error):
        await provider.complete_streamed([], model="m", on_answer=answers.append)
    assert answers[-1] == ""
    await provider._client.aclose()


@pytest.mark.asyncio
async def test_expired_deadline_sends_no_request():
    captured = []
    provider = provider_with_chunks([], captured)
    with request_runtime(0), pytest.raises(TimeoutError):
        await provider.complete([], model="m")
    assert captured == []
    await provider._client.aclose()


def test_local_schema_relaxes_only_optional_metadata_without_mutating_shared_schema():
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": deepcopy(ITINERARY_SCHEMA)}}]
    original = deepcopy(tools)
    adapted = _local_tool_schemas(tools)
    assert tools == original
    schema = adapted[0]["function"]["parameters"]
    item = schema["properties"]["days"]["items"]["properties"]["items"]["items"]
    assert {"title", "time_slot", "duration_min", "tips", "source"} <= set(item["required"])
    assert "geo" not in item["required"]
    assert "confidence" not in item["properties"]["source"]["required"]
    assert "confidence" not in item["properties"]["source"]["properties"]
    assert {"kind", "tool"} <= set(item["properties"]["source"]["required"])


@pytest.mark.asyncio
async def test_empty_submit_switches_to_json_stream_without_exposing_raw_json():
    captured = []

    def handle(request):
        body = json.loads(request.content)
        captured.append(body)
        chunks = [
            {"message": {"tool_calls": [{"function": {"name": "local__submit_answer", "arguments": {}}}]}},
            {"done": True, "prompt_eval_count": 10, "eval_count": 2},
        ] if len(captured) == 1 else [
            {"message": {"content": '{"answer":"厦门'}},
            {"message": {"content": '行程","days":[]}' }},
            {"done": True, "prompt_eval_count": 15, "eval_count": 5},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(c) for c in chunks))

    provider = OllamaProvider()
    provider._client = httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handle))
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
    answers = []
    response = await provider.complete_streamed([], tools, model="m", on_answer=answers.append)
    assert captured[0]["tools"][0]["function"]["parameters"]["properties"] == {}
    assert "tools" not in captured[1] and "format" in captured[1]
    assert answers == ["厦门", "厦门行程"]
    args = json.loads(response.message["tool_calls"][0]["function"]["arguments"])
    assert args == {"answer": "厦门行程", "days": []}
    assert response.usage["prompt_tokens"] == 25
    assert response.usage["completion_tokens"] == 7
    await provider._client.aclose()


def test_local_auxiliary_calculations_are_bounded_without_mutating_history():
    provider = OllamaProvider()
    messages = [{"role": "tool", "content": json.dumps({"tool": "local__calculate", "ok": True})} for _ in range(2)]
    original = deepcopy(messages)
    tools = [{"type": "function", "function": {"name": name, "parameters": {}}} for name in ("local__calculate", "local__submit_answer", "local__revise_answer")]
    payload = provider._payload(messages, tools, "m", 0, None, None)
    assert "local__calculate" not in [t["function"]["name"] for t in payload["tools"]]
    assert messages == original


def test_final_schema_preserves_user_slots_and_unknown_dates():
    provider = OllamaProvider()
    payload = {"messages": [{"role": "user", "content": "出发地：广东省 / 深圳市\n想去厦门玩3天，2人，预算3000元，日期未定"}]}
    result = provider._answer_payload(payload, ITINERARY_SCHEMA)
    summary = result["format"]["properties"]["request_summary"]["properties"]
    assert summary["destination"]["enum"] == ["厦门"]
    assert summary["travelers"]["enum"] == [2]
    assert summary["budget_cny"]["enum"] == [3000]
    assert summary["start_date"]["enum"] == [None]
    assert summary["end_date"]["enum"] == [None]
    assert result["format"]["properties"]["days"]["minItems"] == 3
    assert "enum" not in ITINERARY_SCHEMA["properties"]["request_summary"]["properties"]["start_date"]


def test_final_generation_repeats_user_wishes_after_source_material():
    query = "2026年10月26日上海到杭州玩1天，想去西湖和孤山"
    payload = {"messages": [
        {"role": "user", "content": query},
        {"role": "tool", "content": "攻略推荐其他景点"},
    ]}
    result = OllamaProvider()._answer_payload(payload, ITINERARY_SCHEMA)
    instruction = result["messages"][-1]["content"]
    assert instruction.endswith(query)
    assert "用户明确想去的景点必须保留并各自单列" in instruction
    assert "景点标题只写地点名" in instruction
    assert payload["messages"][-1]["role"] == "tool"


@pytest.mark.parametrize(
    ("error_code", "expected_instruction"),
    [
        (
            "ambiguous_activity_place",
            "必须把并列的真实地点拆成当天独立活动",
        ),
        (
            "requested_place_missing",
            "必须在日程中实际安排field_errors指出的指定景点",
        ),
    ],
)
def test_repair_prompt_preserves_sights_and_splits_multi_place_activities(
    error_code, expected_instruction
):
    task = {
        "candidate_id": "candidate-1",
        "allowed_paths": ["/days/0/items"],
        "field_errors": [{"code": error_code, "path": "/days/0/items"}],
        "messages": [],
    }
    revise_schema = {
        "type": "object",
        "properties": {
            "candidate_id": {"type": "string"},
            "changes": {"type": "array", "items": {"type": "object"}},
        },
    }

    result = OllamaProvider()._repair_payload(
        {
            "messages": [{"role": "user", "content": "【局部修正任务】\n" + json.dumps(task)}],
            "options": {"num_predict": 4096},
        },
        revise_schema,
    )

    repair_instruction = result["messages"][-1]["content"]
    assert expected_instruction in repair_instruction
    assert result["format"]["properties"]["changes"]["maxItems"] == 1
    assert "value必须一次包含该日修订后的完整items数组" in repair_instruction
    assert "未重新核实的字段留空或降级" in repair_instruction
    assert "住宿建议保留或补充到unconfirmed" in repair_instruction
    assert "保留其中所有既有铁路、天气等待确认事项" in repair_instruction
    assert "不要放入活动tips" in repair_instruction


def test_duplicate_activity_repair_schema_keeps_target_item_schema_compatible():
    suggested = {
        "time_slot": "10:30-12:00",
        "title": "自由活动/休息",
        "kind": "rest",
        "duration_min": 90,
        "place_ids": [],
        "fixed_time": False,
        "tips": "留作休息或机动调整。",
        "source": {"kind": "inference", "tool": None},
        "geo": None,
    }
    task = {
        "candidate_id": "candidate-duplicate",
        "allowed_paths": ["/days/1/items/1"],
        "field_errors": [{
            "code": "duplicate_activity",
            "path": "/days/1/items/1/title",
            "suggested_changes": [{
                "path": "/days/1/items/1",
                "value": suggested,
            }],
        }],
    }
    revise_schema = {
        "type": "object",
        "properties": {
            "candidate_id": {"type": "string"},
            "changes": {"type": "array", "items": {"type": "object"}},
        },
    }

    result = OllamaProvider()._repair_payload(
        {
            "messages": [{
                "role": "user",
                "content": "【局部修正任务】\n" + json.dumps(task, ensure_ascii=False),
            }],
            "options": {"num_predict": 2048},
        },
        revise_schema,
    )

    value_schema = result["format"]["properties"]["changes"]["items"]["properties"]["value"]
    assert "enum" not in value_schema
    assert value_schema["type"] == "object"
    assert "place_ids" not in value_schema["properties"]
    assert "source" in value_schema["properties"]
    assert "field_errors" not in value_schema["properties"]
    assert result["format"]["properties"]["changes"]["maxItems"] == 1


@pytest.mark.parametrize("people", ["两位成人", "2名成年人"])
def test_final_schema_does_not_erase_explicit_adult_counts(people):
    provider = OllamaProvider()
    result = provider._answer_payload({"messages": [{"role": "user", "content": f"想去厦门玩3天，{people}，日期未定"}]}, ITINERARY_SCHEMA)
    assert result["format"]["properties"]["request_summary"]["properties"]["travelers"]["enum"] == [2]


def test_budget_reconciliation_preserves_line_prices_and_does_not_hide_over_budget():
    args = {"answer": "参考开销", "request_summary": {"budget_cny": 100},
            "budget_estimate": {"total_cny": 100, "breakdown": [{"item": "住宿", "amount_cny": 80}, {"item": "餐饮", "amount_cny": 50}]}}
    _reconcile_budget(args)
    assert args["budget_estimate"]["total_cny"] == 130
    assert args["budget_estimate"]["breakdown"][0]["amount_cny"] == 80
    assert args["request_summary"]["budget_cny"] == 100
    assert "130" in args["answer"]


def test_context_budget_uses_actual_local_tool_schema(tmp_path):
    from agent.runtime.orchestrator import _assemble_request_context, _ContextInputs
    from agent.runtime.trace import Trace

    provider = OllamaProvider()
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
    tools += [{"type": "function", "function": {"name": "fixture__weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
    trace = Trace(trace_dir=str(tmp_path))
    _, retained, report = _assemble_request_context(
        [{"role": "system", "content": "system"}, {"role": "user", "content": "规划杭州"}], tools,
        _ContextInputs("system", "", ""), provider, trace, step=1,
    )
    trace.close()
    assert retained == tools
    assert retained[0]["function"]["parameters"] == ITINERARY_SCHEMA
    assert report.breakdown["tools"] < 200


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["connect", "timeout", "status"])
async def test_local_network_errors_reuse_public_error_contract(kind):
    from openai import APIConnectionError, APIStatusError, APITimeoutError

    def handle(request):
        if kind == "connect":
            raise httpx.ConnectError("offline", request=request)
        if kind == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(404, json={"error": "model missing"})

    provider = OllamaProvider()
    provider._client = httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handle))
    expected = {"connect": APIConnectionError, "timeout": APITimeoutError, "status": APIStatusError}[kind]
    with pytest.raises(expected):
        await provider.complete([], model="m")
    await provider._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("content,reason,code", [
    ('{"answer":"未完整","days":[', "length", "MODEL_OUTPUT_LIMIT"),
    ('{"answer":"未完整","days":[', "stop", "MODEL_OUTPUT_INVALID"),
    ('[]', "stop", "MODEL_OUTPUT_INVALID"),
])
async def test_structured_output_failure_reports_reason_and_clears_draft(content, reason, code):
    provider = provider_with_chunks([
        {"message": {"content": content}},
        {"done": True, "done_reason": reason, "eval_count": 8192},
    ], [])
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
    answers, attempts = [], []
    with request_runtime(time.monotonic() + 30, lambda **fields: attempts.append(fields)), pytest.raises(OllamaOutputError) as caught:
        await provider.complete_streamed([], tools, model="m", force_tool="local__submit_answer", on_answer=answers.append)
    assert caught.value.code == code
    assert answers[-1] == ""
    assert attempts[-1]["error_code"] == code
    assert attempts[-1]["done_reason"] == reason
    assert attempts[-1]["completion_tokens"] == 8192
    await provider._client.aclose()


@pytest.mark.asyncio
async def test_null_optional_usage_counts_do_not_crash_completed_stream():
    provider = provider_with_chunks([
        {"message": {"content": "完成"}},
        {"done": True, "prompt_eval_count": None, "prompt_eval_cached_count": None, "eval_count": 2},
    ], [])
    response = await provider.complete([], model="m")
    assert response.usage == {"prompt_tokens": 0, "completion_tokens": 2}
    await provider._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("measurement,expected", [(None, None), (0, 0), (5, 5), (-1, None), (True, None), ("3", None)])
async def test_cached_usage_distinguishes_measured_zero_from_unknown(measurement, expected):
    provider = provider_with_chunks([{"message": {"content": "ok"}, "done": True,
        "prompt_eval_cached_count": measurement}], [])
    try:
        response = await provider.complete([], model="m")
        assert response.usage.get("cached_tokens") == expected
        assert ("cached_tokens" in response.usage) is (expected is not None)
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("measurements,expected", [([2, 3], 5), ([2, None], None), ([None, 3], None)])
async def test_cache_usage_across_generations_requires_every_measurement(sample_itinerary, measurements, expected):
    attempts = []

    def handle(request):
        attempts.append(request)
        message = {"tool_calls": [{"function": {"name": "local__submit_answer", "arguments": {}}}]} if len(attempts) == 1 else {"content": json.dumps(sample_itinerary)}
        return httpx.Response(200, content=json.dumps({"message": message, "done": True,
            "prompt_eval_cached_count": measurements[len(attempts) - 1]}))

    provider = OllamaProvider()
    await provider._client.aclose()
    provider._client = httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handle))
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
    try:
        response = await provider.complete([{"role": "user", "content": "杭州两日游"}], tools, model="m")
        assert len(attempts) == 2
        assert response.usage.get("cached_tokens") == expected
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_uncompressible_local_context_is_rejected_before_http_request():
    captured = []
    provider = provider_with_chunks([], captured)
    with pytest.raises(OllamaOutputError) as caught:
        await provider.complete([{"role": "user", "content": "需求" * 9000}], model="m")
    assert caught.value.code == "MODEL_CONTEXT_LIMIT"
    assert captured == []
    await provider._client.aclose()


@pytest.mark.asyncio
async def test_large_evidence_leaves_room_for_final_generation_without_mutating_history():
    from agent.prompting.metrics import estimate_tokens

    captured = []
    provider = provider_with_chunks([
        {"message": {"content": '{"answer":"摘要","days":[]}'}}, {"done": True},
    ], captured)
    messages = [{"role": "system", "content": "规则"}, {"role": "user", "content": "张家界4天2人"}]
    messages += [{"role": "tool", "tool_call_id": "lookup", "content": json.dumps({
        "ok": True, "tool": "rail__get-tickets", "data": {"trains": [{"code": "G6058", "details": "资料" * 12000}]}, "meta": {},
    }, ensure_ascii=False)}]
    original = deepcopy(messages)
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
    await provider.complete(messages, tools, model="m", force_tool="local__submit_answer")
    assert messages == original
    body = captured[0]
    size = sum(estimate_tokens(json.dumps(m, ensure_ascii=False)) for m in body["messages"])
    assert size + body["options"]["num_predict"] + 512 <= 16384
    envelope = json.loads(next(m["content"] for m in body["messages"] if m["role"] == "tool"))
    assert envelope["data"]["trains"][0]["code"] == "G6058"
    assert envelope["meta"]["context_truncated"] is True
    assert "answer" not in body["format"]["properties"]
    assert "maxItems" not in body["format"]["properties"]["days"]["items"]["properties"]["items"]
    await provider._client.aclose()


@pytest.mark.asyncio
async def test_native_repair_outputs_scoped_patch_with_real_id_instead_of_full_itinerary():
    from agent.tools_local.base import NATIVE_REGISTRY

    captured = []
    arguments = {"candidate_id": "real-id", "changes": [{"path": "/days/0/items", "value": []}]}
    provider = provider_with_chunks([{"message": {"content": json.dumps(arguments)}}, {"done": True}], captured)
    task = {"candidate_id": "real-id", "allowed_paths": ["/days/0/items"], "fields": {"/days/0/items": []}}
    messages = [{"role": "user", "content": "张家界四天"}, {"role": "user", "content": "【局部修正任务】\n" + json.dumps(task)}]
    tools = [{"type": "function", "function": {"name": "local__revise_answer", "parameters": NATIVE_REGISTRY["revise_answer"].parameters}}]
    response = await provider.complete(messages, tools, model="m", force_tool="local__revise_answer")
    call = response.message["tool_calls"][0]
    assert call["function"]["name"] == "local__revise_answer"
    assert json.loads(call["function"]["arguments"]) == arguments
    body = captured[0]
    assert "tools" not in body and body["options"]["num_predict"] == min(
        provider._max_output_tokens, settings.ollama_repair_output_tokens,
    )
    assert body["format"]["properties"]["candidate_id"]["enum"] == ["real-id"]
    assert body["format"]["properties"]["changes"]["items"]["properties"]["path"]["enum"] == ["/days/0/items"]
    repair_instruction = body["messages"][-1]["content"]
    assert "优先采用完整给定value" in repair_instruction
    assert "duplicate_activity" in repair_instruction
    await provider._client.aclose()


def test_known_departure_date_sets_return_date_by_days_without_model_math():
    provider = OllamaProvider()
    payload = provider._answer_payload({"messages": [{"role": "user", "content": "张家界玩4天，2人，2026-10-16出发"}]}, ITINERARY_SCHEMA)
    summary = payload["format"]["properties"]["request_summary"]["properties"]
    assert summary["start_date"]["enum"] == ["2026-10-16"]
    assert summary["end_date"]["enum"] == ["2026-10-19"]


def test_final_schema_bounds_only_sights_and_lists_requested_places():
    query = "2026-11-21到杭州玩2天，想去西湖和孤山，每天只安排2至3个景点，午间休息"
    payload = OllamaProvider()._answer_payload({"messages": [{"role": "user", "content": query}]}, ITINERARY_SCHEMA)
    fields = payload["format"]["properties"]["days"]["items"]["properties"]
    assert fields["date"]["enum"] == ["2026-11-21", "2026-11-22"]
    assert fields["sights"]["minItems"] == 2 and fields["sights"]["maxItems"] == 3
    assert fields["sights"]["items"]["type"] == "string"
    assert fields["items"]["items"]["properties"]["kind"]["enum"] == [
        "attraction", "activity", "transport", "meal", "rest",
    ]
    assert "maxItems" not in fields["items"]
    assert "西湖、孤山" in payload["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_sight_plan_leaves_one_canonical_timeline_before_submission():
    items = [
        {"title": "西湖", "time_slot": "09:00-10:00", "kind": "attraction", "fixed_time": True},
        {"title": "午餐", "time_slot": "12:00-13:00", "kind": "meal"},
        {"title": "孤山", "time_slot": "14:00-15:00", "kind": "attraction"},
    ]
    draft = {"days": [{"date": "2026-11-21", "sights": ["西湖", "孤山"], "items": items}]}
    captured = []
    provider = provider_with_chunks([
        {"message": {"thinking": "核对景点和时段"}},
        {"message": {"content": json.dumps(draft, ensure_ascii=False)}}, {"done": True},
    ], captured)
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
    try:
        response = await provider.complete(
            [{"role": "user", "content": "杭州2026-11-21玩1天，每天只安排2至3个景点"}],
            tools, model="m", force_tool="local__submit_answer",
        )
    finally:
        await provider._client.aclose()
    assert captured[0]["think"] is True
    day = json.loads(response.message["tool_calls"][0]["function"]["arguments"])["days"][0]
    assert day == {"date": "2026-11-21", "items": items}


@pytest.mark.asyncio
async def test_agent_defers_marker_until_it_can_start_one_complete_generation():
    captured = []
    provider = provider_with_chunks([
        {"message": {"tool_calls": [{"function": {"name": "local__submit_answer", "arguments": {}}}]}}, {"done": True},
    ], captured)
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
    response = await provider.complete([{"role": "user", "content": "张家界4天"}], tools, model="m", defer_submit_generation=True)
    assert len(captured) == 1
    assert json.loads(response.message["tool_calls"][0]["function"]["arguments"]) == {}
    await provider._client.aclose()


def test_final_native_format_restores_nested_types_lost_in_discovery():
    from agent.integrations.schema import downgrade_schema

    provider = OllamaProvider()
    schema = downgrade_schema(ITINERARY_SCHEMA)
    payload = provider._answer_payload({"messages": [{"role": "user", "content": "厦门3天2人"}]}, schema)
    item = payload["format"]["properties"]["days"]["items"]["properties"]["items"]["items"]
    assert item["properties"]["geo"]["properties"]["lng"]["type"] == "number"
    assert item["properties"]["source"]["properties"]["kind"]["enum"]
    assert payload["options"]["num_predict"] == 8192
    assert "maxItems" not in payload["format"]["properties"]["days"]["items"]["properties"]["items"]


def test_two_day_final_answer_has_room_beyond_the_old_6144_token_cap():
    provider = OllamaProvider(context_tokens=65_536, max_output_tokens=24_576,
                              adaptive_output_tokens=True)
    payload = provider._answer_payload({
        "messages": [{"role": "user", "content": "杭州游玩两天，2026-11-21出发"}],
        "options": {"num_predict": 24_576},
    }, ITINERARY_SCHEMA)

    assert payload["options"]["num_predict"] >= 16_384


@pytest.mark.asyncio
async def test_stalled_request_records_duration_before_raising_timeout():
    """A hung call must leave duration_ms behind, not a silent gap."""
    attempts: list[dict] = []

    def handler(request):
        raise httpx.ReadTimeout("stalled", request=request)

    provider = OllamaProvider()
    provider._client = httpx.AsyncClient(
        base_url="http://localhost/", transport=httpx.MockTransport(handler),
    )
    with (
        pytest.raises(APITimeoutError),
        request_runtime(time.monotonic() + 60, observer=lambda **fields: attempts.append(fields)),
    ):
        await provider.complete(
            [{"role": "user", "content": "去苏州两天"}], tools=[], model="qwen3.5:4b-64k",
        )
    failures = [a for a in attempts if a.get("stage") == "ollama_request_failed"]
    assert failures, attempts
    assert failures[-1]["error_code"] == "TIMEOUT"
    assert isinstance(failures[-1]["duration_ms"], int)
    assert failures[-1]["duration_ms"] >= 0


@pytest.mark.asyncio
async def test_staged_reasoning_upgrades_sight_plan_retry_and_streams_thinking(sample_itinerary):
    from agent.tools_local.control import ITINERARY_SCHEMA

    captured = []
    thinking_updates = []
    good_plan = json.dumps({
        "sights": [{"name": "西湖", "tips": "沿湖漫步感受江南湖光山色"}, {"name": "灵隐寺", "tips": "游览古刹感受清幽山林"}],
        "meal_tip": "可品尝杭帮菜，现场按口味自选。",
        "notes": [],
    }, ensure_ascii=False)

    def handle(request):
        body = json.loads(request.content)
        captured.append(body)
        if len(captured) == 1:
            return httpx.Response(200, content=json.dumps({
                "message": {"content": '{"sights": ['},
                "done": True, "done_reason": "length", "eval_count": 768,
            }))
        return httpx.Response(200, content="\n".join([
            json.dumps({"message": {"thinking": "先排上午西湖，", "content": ""}}),
            json.dumps({"message": {"thinking": "下午安排灵隐寺。", "content": good_plan}, "done": True, "done_reason": "stop", "eval_count": 120}),
        ]))

    provider = OllamaProvider()
    await provider._client.aclose()
    provider._client = httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handle))
    messages = [
        {"role": "system", "content": "planner"},
        {"role": "user", "name": "user_request", "content": "2026-11-21 杭州1日游，预算500元，想去西湖"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "dd1", "type": "function", "function": {"name": "data__diandian_ask", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "dd1", "content": json.dumps({"ok": True, "tool": "data__diandian_ask", "data": {"answer": "推荐西湖和灵隐寺。"}})},
    ]
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": deepcopy(ITINERARY_SCHEMA)}}]
    try:
        response = await provider.complete_streamed(
            messages, tools, model="qwen3.5:4b", force_tool="local__submit_answer",
            on_answer=lambda _: None, on_thinking=thinking_updates.append,
        )
    finally:
        await provider._client.aclose()

    assert len(captured) == 2
    assert captured[0]["think"] is False
    assert captured[1]["think"] is True
    assert captured[1]["options"]["num_predict"] > captured[0]["options"]["num_predict"]
    assert response.thinking == "先排上午西湖，下午安排灵隐寺。"
    assert thinking_updates[-1] == "先排上午西湖，下午安排灵隐寺。"
    assert response.assembled_sight_plan is True
    submitted = json.loads(response.message["tool_calls"][0]["function"]["arguments"])
    assert submitted["request_summary"]["destination"] == "杭州"


def test_build_payload_uses_false_while_native_and_repair_keep_thinking():
    from agent.tools_local.control import ITINERARY_SCHEMA

    provider = OllamaProvider()
    regular = provider._payload(
        [{"role": "user", "content": "查询杭州天气"}],
        [{"type": "function", "function": {"name": "open_meteo__weather_forecast", "parameters": {"type": "object", "properties": {}}}}],
        model="qwen3.5:4b", temperature=0.0, force_tool=None, max_tokens=None,
    )
    assert regular["think"] is False
    native = provider._answer_payload({"messages": [{"role": "user", "content": "杭州2天"}]}, ITINERARY_SCHEMA)
    assert native["think"] is True
