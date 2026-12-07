"""Related domain regressions with shared imports and explicit fixtures."""

from copy import deepcopy
from pathlib import Path

import httpx
import pytest

from scripts.diagnostics.probe_llm import probe_one, targets_from_config
from scripts.diagnostics.test_ollama_tasks import scenario_query, summarize_result

CONFIG = Path(__file__).resolve().parents[2] / "config" / "providers.yaml"


def test_config_uses_only_environment_references():
    targets, skipped = targets_from_config(CONFIG, {})
    assert targets == []
    assert skipped == ["openai-gpt", "deepseek-chat"]
    targets, skipped = targets_from_config(CONFIG, {
        "OPENAI_BASE_URL": "https://example.invalid/v1", "OPENAI_API_KEY": "mock",  # public-scan: synthetic-fixture
    })
    assert targets == [("openai-gpt", "https://example.invalid/v1", "gpt-4o", "mock")]
    assert skipped == ["deepseek-chat"]


@pytest.mark.asyncio
async def test_probe_success_checks_tools_replay_parallel_and_usage():
    bodies = []

    def respond(request):
        import json

        body = json.loads(request.content)
        bodies.append(body)
        if len(bodies) <= 3:
            return httpx.Response(200, json={"usage": {
                "prompt_tokens": 4, "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 0},
            }})
        if len(bodies) == 4:
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "one", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}],
            }}]})
        if len(bodies) == 5:
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [{"id": "a"}, {"id": "b"}]}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await probe_one("mock", "https://example.invalid/v1", "m", "secret", client=client)
    assert len(bodies) == 6
    assert bodies[4]["messages"][-1]["role"] == "tool"
    assert bodies[5]["parallel_tool_calls"] is True
    assert result.reachable and result.auth_ok and result.tool_calling
    assert result.tool_role_accepted and result.structured_content_null_ok
    assert result.parallel_tool_calls and result.usage_reported and result.cached_tokens_reported
    assert "secret" not in str(result.summary())


@pytest.mark.asyncio
@pytest.mark.parametrize("status,kind", [(401, "AUTH"), (404, "ENDPOINT"), (500, "HTTP")])
async def test_probe_classifies_http_errors_without_response_body(status, kind):
    async with httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(status, text="secret response"),
    )) as client:
        result = await probe_one("mock", "https://example.invalid/v1", "m", "secret", client=client)
    assert result.error_kind == kind
    assert "secret" not in str(result.summary())


@pytest.mark.asyncio
async def test_probe_classifies_network_error():
    def fail(request):
        raise httpx.ConnectError("sensitive endpoint", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
        result = await probe_one("mock", "https://example.invalid/v1", "m", "secret", client=client)
    assert result.error_kind == "NETWORK"
    assert result.error_detail == "ConnectError"


@pytest.mark.asyncio
async def test_probe_rejects_text_in_place_of_native_tool_call():
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        if calls <= 3:
            return httpx.Response(200, json={"usage": {"prompt_tokens": 1, "completion_tokens": 1}})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "Try the weather"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await probe_one("mock", "https://example.invalid/v1", "m", "secret", client=client)
    assert result.error_kind == "NO_TOOL_CALLS"
    assert not result.tool_calling


@pytest.mark.asyncio
async def test_probe_classifies_tool_request_rejection():
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        if calls <= 3:
            return httpx.Response(200, json={"usage": {"prompt_tokens": 1, "completion_tokens": 1}})
        return httpx.Response(400, text="upstream sensitive message")

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await probe_one("mock", "https://example.invalid/v1", "m", "secret", client=client)
    assert result.error_kind == "TOOLS_UNSUPPORTED"
    assert "sensitive" not in str(result.summary())


@pytest.mark.asyncio
async def test_probe_rejects_malformed_tool_replay_even_with_http_200():
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        if calls <= 3:
            return httpx.Response(200, json={"usage": {"prompt_tokens": 1, "completion_tokens": 1}})
        if calls == 4:
            return httpx.Response(200, json={"choices": [{"message": {
                "role": "assistant", "content": None, "tool_calls": [{"id": "one"}],
            }}]})
        return httpx.Response(200, json={"unexpected": "body"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await probe_one("mock", "https://example.invalid/v1", "m", "secret", client=client)
    assert result.error_kind == "PROTOCOL"
    assert not result.tool_role_accepted


def test_clean_structure_does_not_hide_failed_sources(sample_itinerary):
    itinerary = deepcopy(sample_itinerary)
    itinerary["transport"][0]["source"] = {"kind": "inference"}
    result = {"status": "submitted", "itinerary": itinerary, "issues": []}
    events = [{"event": "tool_result", "name": "rednote__search_notes", "ok": False, "error_code": "TOOL_ERROR"}]
    report = summarize_result("zhangjiajie", result, events, 120)
    assert report["structure_passed"] and report["time_passed"]
    assert not report["source_passed"] and not report["quality_passed"]


def test_invalid_time_cannot_pass_benchmark_even_if_status_is_submitted(sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["duration_min"] = 570
    report = summarize_result("xiamen", {"status": "submitted", "itinerary": sample_itinerary, "issues": []}, [], 100)
    assert report["structure_passed"] and not report["time_passed"] and not report["passed"]


def test_request_metadata_counts_native_generations_without_double_counting_wrapper(sample_itinerary):
    events = [
        {"event": "llm_attempt", "stage": "ollama_request", "mode": "itinerary", "duration_ms": 50000, "prompt_tokens": 3000, "completion_tokens": 2000},
        {"event": "llm_attempt", "stage": "ollama_request", "mode": "repair", "duration_ms": 10000, "prompt_tokens": 1000, "completion_tokens": 200},
        {"event": "llm_attempt", "stage": "ollama", "duration_ms": 60000, "prompt_tokens": 4000, "completion_tokens": 2200},
    ]
    report = summarize_result("chongqing", {"status": "submitted", "itinerary": sample_itinerary, "issues": []}, events, 60)
    assert report["full_generations"] == 1 and report["repair_generations"] == 1
    assert report["prompt_tokens"] == 4000 and report["completion_tokens"] == 2200
    assert report["model_stage_ms"]["itinerary"] == 50000


def test_max_steps_and_source_skips_are_not_success(sample_itinerary):
    result = {"status": "max_steps", "itinerary": sample_itinerary, "issues": [], "plan": {"steps": [{"id": "s1", "status": "skipped", "capability": "weather"}]}}
    report = summarize_result("xiamen", result, [], 180)
    assert not report["structure_passed"] and not report["passed"]
    assert report["incomplete_sources"][0]["capability"] == "weather"


def test_live_cases_keep_unknown_dates_and_explicit_party_size():
    assert "日期未定" in scenario_query("xiamen") and "2人" in scenario_query("chongqing")
    assert "2个人" in scenario_query("zhangjiajie") and "玩4天" in scenario_query("zhangjiajie")


def test_incomplete_native_request_counts_as_attempt_not_zero_generations():
    events = [{"event": "llm_attempt", "stage": "ollama_request_start", "mode": "itinerary"}]
    report = summarize_result("zhangjiajie", {"status": "timeout"}, events, 120)
    assert report["full_generations"] == 1 and report["aborted_requests"] == 1 and not report["passed"]
