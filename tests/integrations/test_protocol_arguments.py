"""Tool protocol regressions for nullable and encoded structured arguments."""

import json

import pytest

from agent.integrations.registry import (
    NativeToolProvider,
    UnifiedRegistry,
    validate_and_coerce,
)
from agent.tools_local import planning  # noqa: F401 - register native artifact reader


@pytest.mark.asyncio
async def test_read_artifact_accepts_explicit_null_optional_locators(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "agent.storage.source_status.settings.source_status_db_path",
        str(tmp_path / "source-status.db"),
    )
    (tmp_path / "evidence.txt").write_text("完整证据", encoding="utf-8")
    registry = UnifiedRegistry([NativeToolProvider({"artifacts": tmp_path})])

    result = json.loads(await registry.execute("local__read_artifact", {
        "ref": "artifact://artifacts/evidence.txt", "offset": None,
        "query": None, "item_ids": None, "max_chars": 8000,
    }))

    assert result["ok"] is True
    assert result["data"]["content"] == "完整证据"


@pytest.mark.asyncio
async def test_artifact_search_accepts_default_offset_and_reports_conflicts(tmp_path):
    (tmp_path / "evidence.txt").write_text("周一闭馆，需另选日期。", encoding="utf-8")
    registry = UnifiedRegistry([NativeToolProvider({"artifacts": tmp_path})])
    args = {"ref": "artifact://artifacts/evidence.txt", "query": "闭馆", "offset": 0}

    searched = json.loads(await registry.execute("local__read_artifact", args))
    assert searched["ok"] is True
    assert "周一闭馆" in searched["data"]["content"]
    assert searched["data"]["matched_ranges"]

    rejected = json.loads(await registry.execute("local__read_artifact", {**args, "offset": 2}))
    assert rejected["ok"] is False
    assert rejected["error"]["code"] == "BAD_ARGUMENTS"
    assert "offset" in rejected["error"]["message"]
    assert "query" in rejected["error"]["message"]
    assert "非零" in rejected["error"]["message"]


@pytest.mark.parametrize("raw", ['{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'])
def test_structured_arguments_reject_non_json_and_duplicate_keys(raw):
    _, error = validate_and_coerce({"value": raw}, {"properties": {"value": {"type": "object"}}})
    assert error is not None


@pytest.mark.parametrize("kind, raw, expected", [
    ("array", '[{"name":"西湖"}]', [{"name": "西湖"}]),
    ("object", '{"name":"西湖"}', {"name": "西湖"}),
    (["array", "null"], None, None),
    (["object", "null"], None, None),
])
def test_structured_arguments_decode_only_expected_json_containers(kind, raw, expected):
    result, error = validate_and_coerce(
        {"value": raw}, {"properties": {"value": {"type": kind}}},
    )

    assert error is None
    assert result["value"] == expected


@pytest.mark.parametrize("kind, raw", [
    ("array", "not JSON"), ("array", '{"name":"西湖"}'),
    ("object", "not JSON"), ("object", '["西湖"]'),
])
def test_structured_arguments_reject_arbitrary_strings_and_wrong_containers(kind, raw):
    _, error = validate_and_coerce(
        {"value": raw}, {"properties": {"value": {"type": kind}}},
    )

    assert error is not None
