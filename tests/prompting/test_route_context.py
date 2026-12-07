"""Route model views preserve canonical evidence and the existing context budget."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from agent.errors import validate_messages
from agent.prompting.metrics import BUDGET_RATIOS, estimate_tokens
from agent.runtime.setup import _assemble_request_context
from agent.runtime.state import _ContextInputs
from agent.runtime.trace import Trace


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "artifacts").mkdir()
    return tmp_path


def semantic_route():
    return {
        "mode": "transit",
        "routes": [{
            "duration_s": "1234", "distance_m": "4321", "fare_cny": "4.0",
            "walking_distance_m": "321", "taxi_estimate_cny": None,
            "segments": [{
                "walking": {"distance_m": "321", "duration_s": "234", "steps": [
                    {"instruction": "从南门步行到站口", "distance_m": "321", "duration_s": "234"},
                ]},
                "buslines": [{
                    "name": "地铁2号线", "departure_stop": "人民公园", "arrival_stop": "春熙路",
                    "via_stops": ["天府广场"], "start_time": "06:10", "end_time": "23:20",
                    "duration_s": "1000", "distance_m": "4000",
                }],
            }],
        }],
        "source_id": "route-source-1", "unknown_field": {"keep": [0, False, None, "原文"]},
    }


def save_artifact(workspace, payload, name="data_amap_route_1234abcd.txt"):
    path = workspace / "artifacts" / name
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path, f"artifact://artifacts/{name}"


def route_messages(reference, *, tool="data__amap_route"):
    return [
        {"role": "system", "content": "核验来源"},
        {"role": "user", "content": "请根据实际路线安排交通。"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "route-call-1", "type": "function",
            "function": {"name": tool, "arguments": '{"mode":"transit"}'},
        }]},
        {"role": "tool", "tool_call_id": "route-call-1", "name": tool,
         "content": json.dumps({
             "ok": True, "tool": tool, "data": {"summary": "路线结果摘要", "preview": "部分原文"},
             "meta": {"ref": reference, "truncated": "externalized", "result_chars": 10000,
                      "evidence_id": "route-call-1", "fetched_at": "2026-11-14T00:00:00Z",
                      "untrusted_content": True},
             "extra_envelope_field": {"preserve": True},
         }, ensure_ascii=False, indent=2)},
    ]


def request_view(messages, workspace, *, budget=128000):
    trace = Trace(trace_dir=str(workspace / "traces"))
    try:
        request, _, report = _assemble_request_context(
            messages, [], _ContextInputs("核验来源", "", ""),
            SimpleNamespace(max_context_tokens=budget), trace, step=1,
            validate_messages=validate_messages,
        )
    finally:
        trace.close()
    return request, report


def result_envelopes(messages):
    return [json.loads(message["content"]) for message in messages if message["role"] == "tool"]


@pytest.mark.parametrize("encoded", [False, True])
def test_request_restores_all_route_semantics_without_mutating_evidence(workspace, encoded):
    expected = semantic_route()
    payload = deepcopy(expected)
    payload["geometry"] = "104.00,30.00;" * 1000
    payload["routes"][0]["geometry"] = "104.01,30.01;" * 1000
    payload["routes"][0]["segments"][0]["walking"]["steps"][0]["geometry"] = "104.02,30.02"
    payload["routes"][0]["segments"][0]["buslines"][0]["geometry"] = {"coordinates": [[104.0, 30.0]]}
    path, reference = save_artifact(workspace, json.dumps(payload, ensure_ascii=False) if encoded else payload)
    original_bytes = path.read_bytes()
    messages = route_messages(reference)
    original_messages = deepcopy(messages)
    original_envelope = json.loads(messages[-1]["content"])

    request, report = request_view(messages, workspace)

    restored = result_envelopes(request)[0]
    assert restored == {**original_envelope, "data": json.dumps(expected, ensure_ascii=False) if encoded else expected}
    assert request[-1]["tool_call_id"] == "route-call-1"
    assert request[-1]["name"] == "data__amap_route"
    assert messages == original_messages
    assert path.read_bytes() == original_bytes
    assert b"geometry" in original_bytes
    assert report.total_tokens < report.budget
    restored["meta"]["evidence_id"] = "changed-copy"
    assert messages == original_messages


def test_geometry_inside_string_encoded_data_is_removed_without_changing_other_strings(workspace):
    payload = semantic_route()
    payload["data"] = json.dumps({"keep": [1, {"geometry": "hidden", "name": "公交"}]}, ensure_ascii=False)
    payload["instruction"] = '{"geometry": "这是指令中的字面引文"}'
    _, reference = save_artifact(workspace, payload)

    request, _ = request_view(route_messages(reference), workspace)

    data = result_envelopes(request)[0]["data"]
    assert json.loads(data["data"]) == {"keep": [1, {"name": "公交"}]}
    assert data["instruction"] == payload["instruction"]


@pytest.mark.parametrize("reference", [
    "artifact://artifacts/../data_amap_route_1234abcd.txt",
    "artifact://artifacts/%2e%2e/data_amap_route_1234abcd.txt",
    "artifact://artifacts/data_amap_route_deadbeef.txt",
    "artifact://artifacts/rednote_search_1234abcd.txt",
    "file:///tmp/data_amap_route_1234abcd.txt",
    "C:/private/data_amap_route_1234abcd.txt",
])
def test_invalid_or_missing_artifact_reference_keeps_original_model_result(workspace, reference):
    save_artifact(workspace, semantic_route())
    messages = route_messages(reference)

    request, _ = request_view(messages, workspace)

    assert request[-1] == messages[-1]


@pytest.mark.parametrize("contents", [
    b"not-json", b"\xff", b"[]", b"null",
    b'{"mode":"transit","routes":[]}',
    b'{"mode":"transit","routes":[null]}',
    b'{"mode":"transit","routes":[{}]}',
    b'{"mode":"unknown","routes":[{"duration_s":1,"distance_m":2}]}',
    b'{"mode":"transit","mode":"walking","routes":[{"duration_s":1,"distance_m":2}]}',
    b'{"mode":"transit","routes":[{"duration_s":NaN,"distance_m":2}]}',
    b'{"tool":"other__route","data":{"mode":"transit","routes":[]}}',
    b" " * 200001,
], ids=["text", "encoding", "list", "null", "empty_routes", "null_route", "empty_route",
        "unknown_mode", "duplicate_key", "nonfinite", "wrong_tool_envelope", "oversized_raw"])
def test_unusable_raw_artifact_keeps_original_model_result_and_bytes(workspace, contents):
    path, reference = save_artifact(workspace, {})
    path.write_bytes(contents)
    messages = route_messages(reference)

    request, _ = request_view(messages, workspace)

    assert request[-1] == messages[-1]
    assert path.read_bytes() == contents


@pytest.mark.parametrize("change", ["failed", "other_tool", "inline", "bad_meta"])
def test_only_successful_externalized_amap_results_are_restored(workspace, change):
    _, reference = save_artifact(workspace, semantic_route())
    messages = route_messages(reference, tool="other__route" if change == "other_tool" else "data__amap_route")
    envelope = json.loads(messages[-1]["content"])
    if change == "failed":
        envelope["ok"] = False
    elif change == "inline":
        envelope["meta"].pop("truncated")
    elif change == "bad_meta":
        envelope["meta"] = []
    messages[-1]["content"] = json.dumps(envelope, ensure_ascii=False)

    request, _ = request_view(messages, workspace)

    assert request[-1] == messages[-1]


def test_oversized_semantics_keep_the_original_summary_instead_of_partial_facts(workspace):
    payload = semantic_route()
    payload["routes"][0]["steps"] = [{"instruction": "完整说明" * 5000}]
    _, reference = save_artifact(workspace, payload)
    messages = route_messages(reference)

    request, _ = request_view(messages, workspace)

    assert request[-1] == messages[-1]


def test_small_context_budget_keeps_summary_when_full_semantics_do_not_fit(workspace):
    payload = semantic_route()
    payload["routes"][0]["steps"] = [{"instruction": "完整说明" * 500}]
    _, reference = save_artifact(workspace, payload)
    messages = route_messages(reference)

    large, _ = request_view(messages, workspace)
    small, report = request_view(messages, workspace, budget=8192)

    assert result_envelopes(large)[0]["data"] == payload
    assert small[-1] == messages[-1]
    assert report.budget == 8192
    assert report.total_tokens <= 8192


def test_restored_route_messages_share_one_context_allocation(workspace):
    payload = semantic_route()
    payload["routes"][0]["steps"] = [{"instruction": "完整说明" * 120}]
    _, reference = save_artifact(workspace, payload)
    messages = route_messages(reference)
    for index in range(2, 5):
        batch = deepcopy(messages[2:4])
        batch[0]["tool_calls"][0]["id"] = f"route-call-{index}"
        batch[1]["tool_call_id"] = f"route-call-{index}"
        messages.extend(batch)
    original = deepcopy(messages)

    request, report = request_view(messages, workspace, budget=8192)

    restored = [message for message in request if message["role"] == "tool"
                and "routes" in json.loads(message["content"])["data"]]
    assert 0 < len(restored) < 4
    assert sum(estimate_tokens(json.dumps(message, ensure_ascii=False)) for message in restored) <= int(8192 * BUDGET_RATIOS["latest"])
    assert messages == original
    assert report.budget == 8192
    validate_messages(request)
