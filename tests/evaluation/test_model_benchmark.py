"""Offline tests for the multi-model benchmark matrix script."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.llm.base import LLMResponse
from scripts.evaluation import benchmark_models


class _StubProvider:
    def __init__(self, *, mode: str = "ok") -> None:
        self.mode = mode

    async def complete(self, messages, tools=None, *, model: str, temperature: float = 0.0, force_tool=None, max_tokens=None):
        if self.mode == "fail":
            raise TimeoutError("timed out calling provider sk-test-secret-key-should-redact")  # public-scan: synthetic-fixture
        if tools:
            return LLMResponse(
                message={
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "query_tickets",
                                "arguments": json.dumps(
                                    {"from_city": "上海", "to_city": "苏州", "date": "2026-11-28"},
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                },
                usage={"prompt_tokens": 120, "completion_tokens": 30},
                latency_ms=420,
            )
        return LLMResponse(
            message={"role": "assistant", "content": '```json\n{"action":"time_shift","target":"拙政园","delta_min":30}\n```'},
            usage={"prompt_tokens": 80, "completion_tokens": 20},
            latency_ms=310,
        )

    def estimate_cost(self, usage: dict[str, int], model: str) -> float:
        return round((usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)) * 0.000001, 6)


class _StubRouter:
    def list_profiles(self):
        return [
            {"id": "stub-ok", "label": "Stub OK", "model": "stub-model-ok", "configured": True},
            {"id": "stub-fail", "label": "Stub Fail", "model": "stub-model-fail", "configured": True},
            {"id": "stub-unset", "label": "Stub Unset", "model": "stub-model-unset", "configured": False},
        ]

    def pick(self, *, profile_id: str):
        if profile_id == "stub-ok":
            return _StubProvider(mode="ok"), "stub-model-ok"
        if profile_id == "stub-fail":
            return _StubProvider(mode="fail"), "stub-model-fail"
        raise RuntimeError("missing profile")


@pytest.mark.asyncio
async def test_benchmark_models_collects_json_tool_and_redacts_errors(tmp_path: Path, monkeypatch):
    stub_router = _StubRouter()
    report = await benchmark_models.run_model_benchmark(timeout_s=5.0, router=stub_router)
    assert report["partial_patch_0llm_ms"] >= 0.0

    by_id = {row["profile_id"]: row for row in report["results"]}
    assert by_id["stub-ok"]["reachable"] is True
    assert by_id["stub-ok"]["json_format_ok"] is True
    assert by_id["stub-ok"]["tool_call_ok"] is True
    assert by_id["stub-ok"]["total_tokens"] == 250
    assert by_id["stub-ok"]["est_cost_cny"] > 0

    assert by_id["stub-fail"]["reachable"] is False
    assert "TimeoutError" in by_id["stub-fail"]["error"]
    assert "sk-test-secret-key" not in by_id["stub-fail"]["error"]

    assert by_id["stub-unset"]["error"] == "not_configured"

    table = benchmark_models.format_markdown_table(report)
    assert "| `stub-ok` |" in table
    assert "0-LLM" in table


def test_benchmark_cli_writes_json_report(tmp_path: Path, monkeypatch):
    out_file = tmp_path / "bench.json"
    monkeypatch.setattr(benchmark_models, "get_router", lambda: _StubRouter())
    rc = benchmark_models.main(["--profiles", "stub-ok", "--output", str(out_file), "--markdown"])
    assert rc == 0
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(saved["results"]) == 1
    assert saved["results"][0]["profile_id"] == "stub-ok"
