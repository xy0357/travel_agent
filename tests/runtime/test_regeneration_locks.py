"""Regeneration must use and expose the latest retained facts."""

import json
from copy import deepcopy

import pytest

from agent.config import settings
from agent.integrations.registry import build_test_registry
from agent.itinerary.repairs import AnswerCandidates
from agent.runtime import orchestrator
from agent.runtime.tools import _prepare_call_arguments
from agent.runtime.trace import Trace
from tests.conftest import tool_call


def test_regeneration_preserves_canonical_preferences_without_rejecting_paraphrases(sample_itinerary):
    before = deepcopy(sample_itinerary)
    before["request_summary"]["preferences"] = ["避免早晚长距离接驳", "儿童优惠待确认"]
    after = deepcopy(before)
    after["request_summary"]["preferences"] = ["少折腾，儿童票价出发前复核"]
    registry, candidates = build_test_registry(), AnswerCandidates()
    candidates.save("latest", before)
    prepared, error = _prepare_call_arguments(
        name="local__submit_answer", raw_arguments=after, entry=registry.get("local__submit_answer"),
        registry=registry, plan=None, query="杭州", candidates=candidates, prepare_itinerary=None,
    )
    assert error is None
    assert prepared["request_summary"]["preferences"] == before["request_summary"]["preferences"]


def _semantic_lock_draft(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["transport"] = [{"leg_id": "return-rail", "mode": "rail", "day_index": 0,
        "from_name": "杭州东站", "to_name": "上海虹桥站", "duration_min": 60,
        "departure_window": "18:00-19:00", "fare_cny": 100,
        "summary": "2026-10-01，G100次，二等座100元/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "ticket", "note": "票据"}}]
    draft["days"][0]["items"] = [
        {"title": "西湖", "kind": "attraction", "time_slot": "09:00-11:00", "duration_min": 120,
         "place_ids": ["west-lake"], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "poi"}},
        {"title": "杭州东站→上海虹桥站", "kind": "transport", "time_slot": "18:00-19:00", "duration_min": 60,
         "tips": "G100次，二等座100元/人。", "source": deepcopy(draft["transport"][0]["source"])},
    ]
    return draft


@pytest.mark.parametrize("change, allowed", [
    ("summary", True), ("note", True), ("confidence", True), ("move_visit", True),
    ("insert_lunch", True), ("remove_alternative", True), ("omit_metadata", True),
    ("fare", False), ("date", False), ("train", False), ("seat", False),
    ("station", False), ("evidence", False), ("time", False), ("duration", False),
    ("booked_time", False), ("text_fare", False), ("official_booking_time", False),
    ("new_text_train", False), ("note_train", False),
])
def test_local_revision_and_regeneration_share_semantic_locks(sample_itinerary, change, allowed):
    from agent.itinerary.review import _preservation_errors

    before = _semantic_lock_draft(sample_itinerary)
    before["transport"][0]["alternatives"] = [{"mode": "rail", "from_name": "杭州东站",
        "to_name": "上海虹桥站", "instruction": "另一个已核验备选", "source": {
            "kind": "tool", "tool": "rail__get-tickets", "evidence_id": "optional-ticket"}}]
    if change == "booked_time":
        before["days"][0]["items"][0]["tips"] = "已预订固定时段。"
    elif change == "official_booking_time":
        before["days"][0]["items"][0]["source"] = {
            "kind": "tool", "tool": "official__booking", "evidence_id": "booking"}
    after = deepcopy(before)
    leg = after["transport"][0]
    visit = after["days"][0]["items"][0]
    if change == "summary":
        leg["summary"] += "请提前到站，随身携带证件。"
    elif change in {"note", "confidence"}:
        leg["source"][change] = "更新展示说明" if change == "note" else 0.8
    elif change in {"move_visit", "booked_time", "official_booking_time"}:
        visit["time_slot"] = "10:00-12:00"
    elif change == "insert_lunch":
        after["days"][0]["items"].insert(1, {"title": "午餐", "kind": "meal", "time_slot": "12:00-13:00",
            "duration_min": 60, "source": {"kind": "inference"}})
    elif change == "remove_alternative":
        leg["alternatives"] = []
    elif change == "omit_metadata":
        leg["source"].pop("evidence_id")
        leg.pop("duration_min")
    elif change == "fare":
        leg["fare_cny"] = 200
    elif change == "date":
        leg["summary"] = leg["summary"].replace("2026-10-01", "2026-10-02")
    elif change in {"train", "seat", "text_fare"}:
        old, new = {"train": ("G100", "G200"), "seat": ("二等座", "一等座"), "text_fare": ("100元", "200元")}[change]
        leg["summary"] = leg["summary"].replace(old, new)
    elif change == "station":
        leg["from_name"] = "杭州南站"
    elif change == "evidence":
        leg["source"]["evidence_id"] = "other-ticket"
    elif change == "time":
        leg["departure_window"] = "18:30-19:30"
    elif change == "duration":
        leg["duration_min"] = 70
    elif change == "new_text_train":
        leg["source"]["note"] = "补充说明"
        after["days"][0]["items"][1]["tips"] += "换乘G200次。"
    elif change == "note_train":
        leg["source"]["note"] = "本车次为G200。"
    local_errors = _preservation_errors(before, deepcopy(after), allow_route_rebuild=True)
    registry = build_test_registry()
    candidates = AnswerCandidates()
    candidates.save("latest", before)
    prepared, regeneration_error = _prepare_call_arguments(
        name="local__submit_answer", raw_arguments=after, entry=registry.get("local__submit_answer"),
        registry=registry, plan=None, query="杭州", candidates=candidates, prepare_itinerary=None,
    )
    assert (not local_errors) == allowed
    assert (regeneration_error is None) == allowed
    if change == "omit_metadata":
        assert prepared["transport"][0]["source"]["evidence_id"] == "ticket"
        assert prepared["transport"][0]["duration_min"] == 60
    if not allowed:
        assert all({"path", "expected", "actual", "message"} <= error.keys() for error in local_errors)
    assert candidates.payloads[candidates.calls["latest"]] == before


@pytest.mark.parametrize("source", ["bad", ["bad"], None])
def test_regeneration_snapshot_cannot_crash_on_a_corrupt_source(source):
    from agent.itinerary.locks import preservation_snapshot

    result = preservation_snapshot({"transport": [{"source": source}],
                                    "days": [{"items": [{"source": source}]}]})
    assert result == {"preserved_transport": [], "preserved_days": []}


def test_regeneration_protects_the_latest_candidate_instead_of_the_first(sample_itinerary):
    registry = build_test_registry()
    candidates = AnswerCandidates()
    initial = deepcopy(sample_itinerary)
    initial["transport"] = []
    candidates.save("initial", initial)
    latest = deepcopy(initial)
    latest["transport"] = [{"mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站",
        "departure_window": "18:00-19:00", "duration_min": 60, "fare_cny": 100,
        "summary": "G100次，二等座100元/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "latest-ticket"}}]
    candidates.save("latest", latest)
    changed = deepcopy(latest)
    changed["transport"][0]["fare_cny"] = 200
    _, error = _prepare_call_arguments(
        name="local__submit_answer", raw_arguments=changed, entry=registry.get("local__submit_answer"),
        registry=registry, plan=None, query="杭州", candidates=candidates, prepare_itinerary=None,
    )
    assert error and "锁定" in str(error)
    assert candidates.payloads[candidates.calls["latest"]] == latest


@pytest.mark.parametrize("protection", ["estimate", "booked", "verified_line", "quote", "quote_price", "ceiling", "rail"])
def test_regeneration_corrects_estimates_but_preserves_sourced_and_booked_prices(sample_itinerary, protection):
    before = _semantic_lock_draft(sample_itinerary)
    before["request_summary"]["budget_cny"] = 500
    line = {"id": "meal", "item": "午餐估算", "unit_price_cny": 40, "quantity": 2,
            "amount_cny": 100, "unit": "人", "basis": "按每人40元暂估，非实际报价"}
    before["budget_estimate"] = {"total_cny": 100, "breakdown": [line]}
    if protection == "booked":
        line.update(item="午餐（已预订已支付）", basis="用户确认预订金额100元")
    elif protection == "verified_line":
        before["advisories"] = [{"code": "budget_line_provenance", "line_id": "meal", "line_index": 0,
            "status": "verified", "sources": [{"kind": "tool", "tool": "official__booking", "evidence_id": "meal-proof"}]}]
    elif protection in {"quote", "quote_price"}:
        line["product_id"] = "lunch-ticket"
        before["travel_quotes"] = [{"category": "attraction", "status": "exact", "currency": "CNY",
            "amount": 50, "quantity": 2, "unit": "ticket", "provider_id": "official", "product_id": "lunch-ticket",
            "fetched_at": "2026-11-14T12:30:00+08:00", "evidence_id": "meal-proof"}]
    after = deepcopy(before)
    after["budget_estimate"]["total_cny"] = after["budget_estimate"]["breakdown"][0]["amount_cny"] = 80
    if protection == "ceiling":
        after["request_summary"]["budget_cny"] = 1000
    elif protection == "rail":
        after["transport"][0]["fare_cny"] = 80
    elif protection == "quote_price":
        after["travel_quotes"][0]["amount"] = 40
    registry = build_test_registry()
    candidates = AnswerCandidates()
    cid = candidates.save("latest", before)
    prepared, error = _prepare_call_arguments(
        name="local__submit_answer", raw_arguments=after, entry=registry.get("local__submit_answer"),
        registry=registry, plan=None, query="杭州", candidates=candidates, prepare_itinerary=None,
    )
    assert (error is None) == (protection == "estimate")
    if protection == "estimate":
        assert prepared["budget_estimate"]["total_cny"] == 80
        assert prepared["request_summary"]["budget_cny"] == 500
    assert candidates.payloads[cid] == before


def test_regeneration_can_correct_estimates_among_unchanged_duplicate_sourced_items(sample_itinerary):
    before = deepcopy(sample_itinerary)
    before["budget_estimate"] = {"total_cny": 300, "breakdown": [
        {"id": "day-1-meal", "item": "午餐（已预订）", "amount_cny": 100},
        {"id": "day-2-meal", "item": "午餐（已预订）", "amount_cny": 100},
        {"id": "estimate", "item": "晚餐估算", "unit_price_cny": 40, "quantity": 2,
         "amount_cny": 100, "basis": "不代表已核验报价", "unit": "人"},
    ]}
    after = deepcopy(before)
    after["budget_estimate"]["total_cny"] = 280
    after["budget_estimate"]["breakdown"][2]["amount_cny"] = 80
    registry = build_test_registry()
    candidates = AnswerCandidates()
    candidates.save("latest", before)
    _, error = _prepare_call_arguments(
        name="local__submit_answer", raw_arguments=after, entry=registry.get("local__submit_answer"),
        registry=registry, plan=None, query="杭州", candidates=candidates, prepare_itinerary=None,
    )
    assert error is None


@pytest.mark.asyncio
async def test_rejected_regeneration_keeps_candidate_and_repair_state(tmp_path, sample_itinerary):
    from agent.runtime.guard import RunGuard

    draft = _semantic_lock_draft(sample_itinerary)
    candidates = AnswerCandidates()
    cid = candidates.save("draft", draft)
    candidates.restrict_repair(cid, [{"code": "missing_meal", "path": "/days/0/items"}])
    state = deepcopy(vars(candidates))
    changed = deepcopy(draft)
    changed["transport"][0]["fare_cny"] = 200
    trace = Trace(trace_dir=str(tmp_path))
    try:
        messages = await orchestrator._run_tool_calls(
            tool_call("regenerate", "local__submit_answer", changed)["tool_calls"], build_test_registry(), trace,
            3, RunGuard(), candidates=candidates, query="杭州",
        )
    finally:
        trace.close()
    envelope = json.loads(messages[0]["content"])
    assert envelope["error"]["code"] == "CANDIDATE_INVALID"
    data = envelope["data"]
    assert data["regeneration_rolled_back"] and data["candidate_id"] == cid
    error = next(error for error in data["field_errors"] if error["path"] == "/transport/0/fare_cny")
    assert (error["expected"], error["actual"]) == (100, 200)
    assert data["retained_candidate_errors"] == candidates.repair_errors[cid]
    assert vars(candidates) == state


@pytest.mark.asyncio
async def test_last_regeneration_request_receives_the_preserved_ticket(
    tmp_path, fake_llm_factory, monkeypatch,
):
    monkeypatch.setattr(settings, "max_replans", 1)
    monkeypatch.setattr(settings, "ollama_repair_max_attempts", 3)
    monkeypatch.setattr(settings, "ollama_repair_no_progress_rounds", 100)
    ticket = {"mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站",
              "summary": "G100次，二等座100元/人。", "fare_cny": 100,
              "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "kept-ticket"}}
    draft = {"answer": "杭州", "request_summary": {"destination": "杭州"}, "days": "bad", "transport": [ticket]}

    class Model(fake_llm_factory):
        async def complete(self, messages, tools=None, **kwargs):
            if kwargs.get("force_tool") == "local__revise_answer":
                task = next(json.loads(m["content"].split("\n", 1)[1]) for m in messages
                            if str(m.get("content") or "").startswith("【局部修正任务】\n"))
                self.script.append((tool_call(str(len(self.calls)), "local__revise_answer", {
                    "candidate_id": task["candidate_id"], "changes": [],
                }), None))
            elif kwargs.get("force_tool") == "local__submit_answer":
                task = json.loads(messages[-1]["content"].split("\n", 1)[1])
                facts = task["preserved_transport"][0]
                assert facts["source"]["evidence_id"] == "kept-ticket"
                assert facts["fare_cny"] == 100
                assert facts["rail_claims"]["summary"]["train"] == ["G100"]
                assert "summary" not in facts
                self.script.append((tool_call("retry", "local__submit_answer", draft), None))
            return await super().complete(messages, tools, **kwargs)

    model = Model([(tool_call("initial", "local__submit_answer", draft), None)])
    await orchestrator.run_agent("杭州", registry=build_test_registry(), llm=model,
                                  enable_planning=False, trace=Trace(trace_dir=str(tmp_path)))
    assert len(model.calls) == 4
