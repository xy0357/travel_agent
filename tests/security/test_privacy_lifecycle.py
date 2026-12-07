"""Offline regression checks for shareable records and persisted memory."""

import json
from pathlib import Path

import pytest

from agent.itinerary.exports import _redact
from agent.memory.consolidate import consolidate
from agent.memory.store import MemoryStore
from agent.runtime.trace import Trace, append_event, replay
from agent.security import redact_credentials, redact_sensitive, redact_value

PRIVATE = "visitor@example.test 13812345678 11010519491231002X"  # public-scan: synthetic-fixture
PASSWORD = "synthetic-password-value"


def assert_private_removed(value):
    text = json.dumps(value, ensure_ascii=False)
    for secret in (*PRIVATE.split(), PASSWORD):
        assert secret not in text


def test_redaction_keeps_nested_json_parseable_and_preserves_useful_numbers():
    original = {"password": PASSWORD, "api_key": "synthetic-key-value", "note": PRIVATE,
                "duration_min": 120, "budget": 1800,
                "arguments": json.dumps({"password": PASSWORD, "note": PRIVATE})}
    result = json.loads(redact_sensitive(json.dumps(original)))
    assert_private_removed(result)
    assert "synthetic-key-value" not in result["api_key"]
    assert_private_removed(json.loads(result["arguments"]))
    assert result["duration_min"] == 120 and result["budget"] == 1800


def test_trace_files_and_replay_remove_pii_and_quoted_credentials(tmp_path):
    trace = Trace("privacy", str(tmp_path))
    data = {"password": PASSWORD, "note": PRIVATE, "count": 3}
    trace.event("tool_result", data=data)
    messages = trace.save_messages([{"role": "user", "content": json.dumps(data)}])
    itinerary = trace.save_itinerary(data)
    trace.close()
    append_event(trace.path, trace.run_id, "finished", data=data)
    for path in (trace.path, Path(messages), Path(itinerary)):
        assert_private_removed(path.read_text(encoding="utf-8"))
    assert len(replay(str(trace.path))) == 2
    trace.path.write_text(json.dumps({"event": "legacy", "data": data}) + "\n", encoding="utf-8")
    assert_private_removed(replay(str(trace.path)))


def test_all_memory_payloads_are_redacted_before_persistence(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    try:
        store.ensure_session("session", "user")
        data = {"password": PASSWORD, "note": PRIVATE}
        store.save_messages("session", [{"role": "user", "content": json.dumps(data)}])
        store.set_summary("session", data)
        store.write_facts("user", [{"content": PRIVATE, "raw_text": json.dumps(data),
                                    "evidence": PRIVATE, "subject": PRIVATE}])
        store.add_episode("user", "session", PRIVATE + " password=" + PASSWORD,
                          city=PRIVATE, artifact_ref="https://example.test/?api_key=" + PASSWORD)
        assert_private_removed(store.load_messages("session"))
        assert_private_removed(store.get_summary("session"))
        for table in ("messages", "sessions", "memories", "episodes"):
            rows = [dict(row) for row in store.conn.execute(f"SELECT * FROM {table}")]
            assert_private_removed(rows)
    finally:
        store.close()


def test_shareable_export_hides_pii_and_json_credentials():
    assert_private_removed(_redact(json.dumps({"password": PASSWORD, "note": PRIVATE})))


def test_credential_only_redaction_preserves_pii_and_nested_container_shapes():
    value = {"password": {"nested": [PASSWORD, PASSWORD]}, "note": PRIVATE}
    result = json.loads(redact_credentials(json.dumps(value)))
    assert PASSWORD not in json.dumps(result)
    assert result["note"] == PRIVATE
    assert isinstance(result["password"], dict) and len(result["password"]["nested"]) == 2


def test_protocol_identifiers_remain_usable_when_they_contain_phone_like_digits():
    value = {"run_id": "a18545419148", "tool_call_id": "call_a13812345678",  # public-scan: synthetic-fixture
             "evidence_id": "map_f18545419148", "note": "联系电话18545419148"}  # public-scan: synthetic-fixture
    result = redact_value(value)
    for key in ("run_id", "tool_call_id", "evidence_id"):
        assert result[key] == value[key]
    assert "18545419148" not in result["note"]  # public-scan: synthetic-fixture


def test_cookie_header_and_url_credentials_do_not_survive_text_redaction():
    for text in (f"Cookie: first=abc; session={PASSWORD}",  # public-scan: synthetic-fixture
                 f"https://account:{PASSWORD}@example.test/path"):
        assert PASSWORD not in redact_credentials(text)


def test_prefixed_credential_field_names_are_redacted():
    value = {"amap_api_key": PASSWORD, "amap_js_security_code": PASSWORD,
             "MY_ACCESS_TOKEN": PASSWORD}
    assert PASSWORD not in json.dumps(redact_value(value))
    assert PASSWORD not in redact_credentials("amap_api_key='" + PASSWORD + "'")  # public-scan: synthetic-fixture


def test_nullable_credential_schema_does_not_break_request_sanitization():
    value = {"password": {"type": ["string", "null"], "default": PASSWORD}}
    result = redact_value(value)
    assert result["password"]["type"] == ["string", "null"]
    assert PASSWORD not in json.dumps(result)


def test_trace_roundtrip_preserves_generated_place_references_but_redacts_arbitrary_pii(tmp_path):
    identifier = "place-a13812345678"  # public-scan: synthetic-fixture
    value = {"map_places": [{"id": identifier, "name": "合成公园"}],
             "days": [{"items": [{"place_ids": [identifier, "13812345678", "visitor@example.test"]}]}]}  # public-scan: synthetic-fixture
    trace = Trace("references", str(tmp_path))
    try:
        path = Path(trace.save_itinerary(value))
    finally:
        trace.close()
    loaded = json.loads(path.read_text(encoding="utf-8"))
    references = loaded["days"][0]["items"][0]["place_ids"]
    assert references[0] == loaded["map_places"][0]["id"] == identifier
    assert references[1] != "13812345678" and references[2] != "visitor@example.test"  # public-scan: synthetic-fixture


@pytest.mark.asyncio
async def test_internal_feedback_cannot_become_summary_user_request_or_stable_fact(tmp_path, fake_llm_factory):
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.ensure_session("session", "user")
    llm = fake_llm_factory([({"role": "assistant", "content": json.dumps({
        "goal": "杭州旅行", "user_stated_facts": [{"category": "constraint", "content": "预算1800元",
                                                     "evidence_msg_index": 1}]})}, None)])
    messages = [{"role": "user", "name": "internal_feedback", "content": "budget repair instruction"},
                {"role": "user", "content": "2026-12-01去杭州玩2天预算1800元"},
                {"role": "user", "name": "internal_feedback", "content": "another synthetic instruction"}]
    try:
        await consolidate(store, "session", "user", messages, llm, "test")
        brief = json.loads(llm.calls[0][1]["content"])
        assert [item["content"] for item in brief if item["role"] == "user"] == [messages[1]["content"]]
        assert store.search("user") == []
    finally:
        store.close()
