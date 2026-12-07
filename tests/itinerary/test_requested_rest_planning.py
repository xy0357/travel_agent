"""Midday rest is optional advice; bookings and real transport remain protected."""

import json
import re
from copy import deepcopy

import httpx
import pytest

from agent.config import settings
from agent.integrations.registry import build_test_registry
from agent.itinerary.experience import _rest_minutes, experience_findings
from agent.itinerary.repairs import AnswerCandidates
from agent.itinerary.validation import check_itinerary
from agent.llm.ollama import OllamaProvider
from agent.planning.requests import active_request_query
from agent.runtime import orchestrator
from agent.runtime.guard import RunGuard
from agent.runtime.trace import Trace
from agent.tools_local.control import ITINERARY_SCHEMA
from tests.conftest import tool_call

QUERY = "杭州一日游，带老人，午休至少90分钟，保留西湖预约时段"


def _item(title, slot, kind="activity", **extra):
    start, end = slot.split("-")
    minutes = lambda value: int(value[:2]) * 60 + int(value[3:])
    return {"title": title, "time_slot": slot, "kind": kind,
            "duration_min": minutes(end) - minutes(start),
            "tips": "按体力慢行，提前确认开放安排，预留排队与接驳时间。",
            "source": {"kind": "inference"}, **extra}


@pytest.fixture
def rest_draft(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["days"][0]["items"] = [
        _item("西湖", "09:30-11:30", fixed_time=True),
        _item("就近午餐", "11:30-12:30", "meal"),
        _item("浙江省博物馆", "14:20-15:50"),
    ]
    return draft


def _rest_errors(draft, query=QUERY):
    return [error for error in check_itinerary(draft, query=query).get("warnings", [])
            if error.get("code") == "missing_requested_rest"]


def test_missing_explicit_rest_remains_actionable_advice(rest_draft):
    before = deepcopy(rest_draft)
    rest_draft["transport"][0]["day_index"] = 0
    errors = _rest_errors(rest_draft)
    assert len(errors) == 1
    assert errors[0]["path"] == "/days/0/items"
    assert "/transport/0/departure_window" in errors[0]["related_paths"]
    assert "90" in errors[0]["message"] and "锁定" in errors[0]["message"]
    assert not any(error.get("code") == "missing_requested_rest"
                   for error in check_itinerary(rest_draft, query=QUERY)["field_errors"])
    assert rest_draft["days"] == before["days"]


@pytest.mark.parametrize("title,slot,kind,missing", [
    ("午休", "12:30-13:30", "rest", True),
    ("午休", "12:30-14:00", "rest", False),
    ("午餐与午休", "11:30-14:00", "meal", False),
    ("午餐", "11:30-14:00", "meal", True),
    ("晚间休息", "18:00-19:30", "rest", True),
])
def test_rest_keeps_existing_duration_and_midday_semantics(rest_draft, title, slot, kind, missing):
    rest_draft["days"][0]["items"][1] = _item(title, slot, kind)
    assert bool(_rest_errors(rest_draft)) is missing


def test_rest_uses_only_real_request_context(rest_draft):
    assert not _rest_errors(rest_draft, "杭州游览")
    token = active_request_query.set(QUERY)
    try:
        assert _rest_errors(rest_draft, "")
    finally:
        active_request_query.reset(token)
    assert not _rest_errors(rest_draft, "")


@pytest.mark.parametrize("query,wanted", [
    ("杭州全天，需要午休90分钟", True),
    ("杭州全天，不要午休", False),
    ("杭州全天，不需要午间休息", False),
    ("杭州全天，无需安排午饭休息", False),
    ("杭州全天，午休不用安排", False),
    ("之前不要午休，现在需要午休90分钟", True),
    ("之前需要午休90分钟，现在不需要午休", False),
    ("杭州全天，老人同行，不特别要求休息", False),
])
def test_explicit_rest_negation_and_latest_clause_are_shared(rest_draft, query, wanted):
    assert bool(_rest_errors(rest_draft, query)) is wanted
    findings = experience_findings(rest_draft, query)
    assert any(finding["code"] == "missing_requested_rest" for finding in findings) is wanted
    provider = OllamaProvider()
    payload = provider._answer_payload({"messages": [{"role": "user", "content": query}]}, ITINERARY_SCHEMA)
    items = payload["format"]["properties"]["days"]["items"]["properties"]["items"]
    assert "maxItems" not in items


@pytest.mark.parametrize("lock", ["fixed_time", "tool", "tips", "rail"])
@pytest.mark.parametrize("change", ["move", "drop"])
def test_rest_replanning_cannot_move_or_drop_locked_items(rest_draft, lock, change):
    first = rest_draft["days"][0]["items"][0]
    first.pop("fixed_time")
    if lock == "fixed_time":
        first["fixed_time"] = True
    elif lock == "tips":
        first["tips"] = "已预订固定预约，必须保留"
    else:
        first["source"] = {"kind": "tool", "tool": "rail__get-tickets" if lock == "rail" else "official__booking", "evidence_id": "locked-evidence"}
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", rest_draft)
    candidates.restrict_repair(candidate_id, [{"code": "missing_requested_rest", "path": "/days/0/items"}])
    items = deepcopy(rest_draft["days"][0]["items"])
    if change == "move":
        items[0].update(time_slot="09:00-11:00")
    else:
        items.pop(0)
    items.insert(1, _item("午休", "12:35-14:05", "rest"))
    with pytest.raises(ValueError, match="修订.*锁定"):
        candidates.resolve({"candidate_id": candidate_id, "changes": [{"path": "/days/0/items", "value": items}]}, query=QUERY)
    assert candidates.payloads[candidate_id] == rest_draft


def test_rest_replanning_accepts_equivalent_normalized_lock_metadata(rest_draft):
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", rest_draft)
    candidates.restrict_repair(candidate_id, [{"code": "missing_requested_rest", "path": "/days/0/items"}])
    items = deepcopy(rest_draft["days"][0]["items"])
    items[0].update(geo=None, place_ids=[])
    items[0]["source"].update(tool=None, evidence_id=None, confidence=0.7)
    items.insert(2, _item("午休", "12:35-14:05", "rest"))
    result = candidates.resolve({"candidate_id": candidate_id, "changes": [{"path": "/days/0/items", "value": items}]}, query=QUERY)
    assert len(result["days"][0]["items"]) == 4


def test_explicit_long_rest_keeps_an_advisory(rest_draft):
    rest_draft["days"][0]["items"].insert(2, _item("午休", "12:30-14:00", "rest"))
    assert _rest_errors(rest_draft, "杭州全天，午休两小时")


@pytest.mark.parametrize("query,minutes", [
    ("杭州全天，之前午休30分钟，现在改为午休90分钟", 90),
    ("杭州全天，晚间休息30分钟，午休90分钟", 90),
    ("杭州全天，午休90分钟，晚间休息30分钟", 90),
    ("杭州全天，之前午休30分钟，现在安排午间休息", 60),
    ("杭州全天，午休，晚上休息30分钟", 60),
    ("杭州全天，午饭休息至少120分钟", 120),
    ("杭州全天，午休九十分钟", 90),
    ("杭州全天，午休1.5小时", 90),
])
def test_rest_duration_belongs_to_latest_midday_request(rest_draft, query, minutes):
    assert _rest_minutes(query) == minutes
    rest_draft["days"][0]["items"].insert(2, _item("午休", "12:30-13:30", "rest"))
    assert bool(_rest_errors(rest_draft, query)) is (minutes > 60)


@pytest.mark.parametrize("title,kind,slot,missing", [
    ("午休", "rest", "14:59-17:00", True),
    ("午休", "rest", "11:00-12:01", True),
    ("午休", "rest", "14:00-16:00", True),
    ("午休", "rest", "11:30-13:30", False),
    ("午休", "rest", "13:30-15:00", False),
    ("午餐与午休", "meal", "11:30-14:00", False),
])
def test_required_rest_minutes_must_fall_within_midday(rest_draft, title, kind, slot, missing):
    rest_draft["days"][0]["items"][1] = _item(title, slot, kind)
    assert bool(_rest_errors(rest_draft)) is missing


def test_rest_feedback_exposes_required_window_and_actual_overlap(rest_draft):
    rest_draft["days"][0]["items"][1] = _item("午餐与午休", "11:30-12:30", "meal")
    error, = _rest_errors(rest_draft, "杭州全天，需要午休60分钟")
    assert error["actual"] == 30
    assert error["expected"] == 60
    assert error["allowed_window"] == "12:00-15:00"
    assert "不影响交付" in error["message"]


def test_rest_replanning_cannot_change_verified_rail_transport(rest_draft):
    rest_draft["transport"][0]["source"] = {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train-proof"}
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", rest_draft)
    candidates.restrict_repair(candidate_id, [{"code": "missing_requested_rest", "path": "/days/0/items", "related_paths": ["/transport/0"]}])
    rail = deepcopy(rest_draft["transport"][0])
    rail["departure_window"] = "09:00-09:30"
    with pytest.raises(ValueError, match="修订.*锁定"):
        candidates.resolve({"candidate_id": candidate_id, "changes": [{"path": "/transport/0", "value": rail}]})


@pytest.mark.parametrize("lock", [None, "evidence", "verified", "explicit", "unoffered"])
def test_rest_guard_allows_only_suggested_correction_of_unverified_rail(rest_draft, lock):
    old_leg = rest_draft["transport"][0]
    old_leg.update(mode="rail", status="pending", source={"kind": "tool", "tool": "rail__get-tickets"})
    if lock == "evidence":
        old_leg["source"]["evidence_id"] = "prior-verified-ticket"
    elif lock == "verified":
        old_leg["status"] = "verified"
    elif lock == "explicit":
        old_leg["summary"] = "已预订锁定原车次"
    replacement = deepcopy(old_leg)
    replacement.update(from_name="金山北站", to_name="杭州东站", summary="实际候选车次与车站",
                       source={"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "actual-ticket"})
    change = {"path": "/transport/0", "value": replacement}
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", rest_draft)
    candidates.restrict_repair(candidate_id, [
        {"code": "missing_requested_rest", "path": "/days/0/items"},
        {"code": "rail_evidence_mismatch", "path": "/transport/0",
         "available_candidates": [] if lock == "unoffered" else [{"suggested_change": change}]},
    ])
    if lock in {"evidence", "explicit", "unoffered"}:
        with pytest.raises(ValueError, match="修订.*锁定"):
            candidates.resolve({"candidate_id": candidate_id, "changes": [change]})
    else:
        revised = candidates.resolve({"candidate_id": candidate_id, "changes": [change]})
        assert revised["transport"][0]["source"]["evidence_id"] == "actual-ticket"
    assert candidates.payloads[candidate_id] == rest_draft


@pytest.mark.asyncio
async def test_schema_invalid_rest_revision_keeps_rollback_field_feedback(rest_draft, tmp_path):
    rest_draft["transport"] = [deepcopy(rest_draft["transport"][0]) for _ in range(13)]
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", rest_draft)
    errors = [{"code": "missing_requested_rest", "path": "/days/0/items", "related_paths": ["/transport/12"]}]
    candidates.restrict_repair(candidate_id, errors)
    invalid_leg = {"status": "self_arranged", "mode": "taxi", "from_name": "西湖", "to_name": "浙江省博物馆",
                   "departure_window": "12:00-12:00", "source": {"kind": "inference"}}
    trace = Trace(trace_dir=str(tmp_path))
    try:
        messages = await orchestrator._run_tool_calls(
            tool_call("invalid-rest-route", "local__revise_answer", {
                "candidate_id": candidate_id, "changes": [{"path": "/transport/12", "value": invalid_leg}],
            })["tool_calls"], build_test_registry(), trace, 1, RunGuard(), candidates=candidates,
        )
    finally:
        trace.close()
    data = json.loads(messages[0]["content"])["data"]
    assert data["accepted"] is False
    assert data["revision_rolled_back"] is True
    assert data["field_errors"] == data["rejected_revision_errors"]
    assert data["retained_candidate_errors"] == errors
    assert any(error["path"] == "/transport/12" and "self_arranged requires" in error["message"]
               for error in data["rejected_revision_errors"])
    assert candidates.payloads == {candidate_id: rest_draft}


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["qwen3.5:4b", "qwen2.5:7b", "llama3.1:8b"])
@pytest.mark.parametrize("query", ["杭州1天，每天3个景点，需要午休", "杭州1天，每天5个景点"])
async def test_native_model_schema_can_fit_required_visits_and_breaks(model, query, rest_draft):
    captured = []

    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": json.dumps(rest_draft)}, "done": True})

    provider = OllamaProvider()
    await provider._client.aclose()
    async with httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handle)) as client:
        provider._client = client
        tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
        await provider.complete([{"role": "user", "content": query}], tools,
                                model=model, force_tool="local__submit_answer")
    items = captured[0]["format"]["properties"]["days"]["items"]["properties"]["items"]
    assert items.get("maxItems", 20) >= 7
    instruction = captured[0]["messages"][-1]["content"]
    assert "午休" in instruction and "3至4项主要安排" not in instruction


@pytest.mark.asyncio
@pytest.mark.parametrize("whole_leg", [False, True])
@pytest.mark.parametrize("status", ["self_arranged", "pending", "verified"])
async def test_native_repair_constrains_only_known_self_arranged_windows(rest_draft, whole_leg, status):
    captured = []
    leg = {"status": status, "mode": "taxi", "day_index": 1,
           "from_name": "小河直街", "to_name": "杭州东站", "departure_window": "16:30-17:00",
           "source": {"kind": "inference"}}
    rest_draft["transport"] = [deepcopy(leg) for _ in range(13)]
    rest_draft["days"].append({"date": "2026-10-02", "items": []})
    path = "/transport/12" + ("" if whole_leg else "/departure_window")
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", rest_draft)
    candidates.restrict_repair(candidate_id, [{"code": "detail_incomplete", "path": path}])
    task = candidates.repair_task(candidate_id)
    if whole_leg:
        task["context"].pop("/transport/12", None)  # Read the status from whole-leg fields.

    def handle(request):
        captured.append(json.loads(request.content))
        revision = {"candidate_id": candidate_id, "changes": [{"path": path, "value": leg if whole_leg else "16:45-17:15"}]}
        return httpx.Response(200, json={"message": {"content": json.dumps(revision)}, "done": True})

    provider = OllamaProvider()
    await provider._client.aclose()
    async with httpx.AsyncClient(base_url="http://localhost/", transport=httpx.MockTransport(handle)) as client:
        provider._client = client
        await provider.complete(
            [{"role": "user", "content": "【局部修正任务】\n" + json.dumps(task)}],
            build_test_registry().tool_schemas(["local__revise_answer"]),
            model="qwen3.5:4b", force_tool="local__revise_answer",
        )
    value_schema = captured[0]["format"]["properties"]["changes"]["items"]["properties"]["value"]
    window_schema = value_schema["properties"]["departure_window"] if whole_leg else value_schema
    if status == "self_arranged":
        assert window_schema["type"] == "string"
        pattern = window_schema["pattern"]
        assert re.fullmatch(pattern, "16:45-17:15")
        assert not re.fullmatch(pattern, "第2天，游览运河小河直街后")
        assert "day_index=1" in window_schema["description"]
        assert "2026-10-02" in window_schema["description"]
    else:
        assert "pattern" not in window_schema
    instruction = captured[0]["messages"][-1]["content"]
    assert "不能填写第1天" in instruction


@pytest.mark.asyncio
async def test_orchestrator_does_not_spend_a_repair_on_missing_rest(rest_draft, fake_llm_factory, tmp_path, monkeypatch):
    async def identity(raw, *_args, **_kwargs):
        return raw

    monkeypatch.setattr(orchestrator, "_complete_itinerary_map", identity)
    monkeypatch.setattr(orchestrator, "finalize_output", lambda raw, *_args, **_kwargs: (deepcopy(raw), []))
    monkeypatch.setattr(settings, "source_status_db_path", str(tmp_path / "sources.db"))
    monkeypatch.setattr(settings, "external_rate_limit_db", str(tmp_path / "rate.db"))
    monkeypatch.setattr(settings, "max_replans", 0)
    original = deepcopy(rest_draft)

    model = fake_llm_factory([(tool_call("initial", "local__submit_answer", rest_draft), None)])
    result = await orchestrator.run_agent(QUERY, registry=build_test_registry(), llm=model,
                                          model="fake", enable_planning=False,
                                          trace=Trace(trace_dir=str(tmp_path)))
    assert result["status"] == "submitted"
    assert len(model.calls) == 1
    items = result["itinerary"]["days"][0]["items"]
    assert items[0]["time_slot"] == original["days"][0]["items"][0]["time_slot"]
    assert not any(item["kind"] == "rest" for item in items)
    assert rest_draft == original
def test_safe_break_repair_uses_real_empty_slots_and_preserves_bookings():
    from copy import deepcopy

    from agent.itinerary.experience import apply_safe_break_repairs
    from agent.itinerary.validation import check_itinerary

    payload = {"answer": "杭州", "request_summary": {"destination": "杭州"}, "transport": [],
               "days": [{"date": "2026-11-21", "items": [
                   {"title": "西湖", "kind": "attraction", "time_slot": "09:00-11:00", "duration_min": 120,
                    "fixed_time": True, "tips": "保留已预订时段。", "source": {"kind": "inference"}},
               ]}]}
    before = deepcopy(payload)
    query = "杭州一日游，需要午休90分钟"
    updated = apply_safe_break_repairs(payload, query=query, messages=[])
    assert payload == before
    assert updated["days"][0]["items"][0] == before["days"][0]["items"][0]
    errors = check_itinerary(updated, query=query, require_answer_structure=False,
                             require_experience=True)["field_errors"]
    assert not any(e["code"] in {"missing_meal", "missing_requested_rest", "time_overlap"} for e in errors)
    assert any(i["kind"] == "meal" and i["source"]["kind"] == "inference" for i in updated["days"][0]["items"])


def test_safe_break_repair_cannot_squeeze_into_a_fully_booked_day():
    from agent.itinerary.experience import apply_safe_break_repairs

    payload = {"answer": "杭州", "request_summary": {"destination": "杭州"}, "transport": [],
               "days": [{"date": "2026-11-21", "items": [{
                   "title": "西湖", "kind": "attraction", "time_slot": "09:00-18:00", "duration_min": 540,
                   "fixed_time": True, "tips": "已预订活动。", "source": {"kind": "inference"},
               }]}]}
    assert apply_safe_break_repairs(payload, query="杭州一日游，需要午休90分钟", messages=[]) == payload

