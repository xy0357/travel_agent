import asyncio
import json
from copy import deepcopy

import pytest

from agent.config import settings
from agent.itinerary.review import quality_findings, refine_itinerary
from agent.llm.base import LLMResponse
from agent.runtime.guard import RunGuard
from agent.runtime.trace import Trace, replay


@pytest.fixture
def review_itinerary(sample_itinerary):
    result = deepcopy(sample_itinerary)
    item = result["days"][0]["items"][0]
    item.update(kind="activity", place_ids=["west-lake"], source={"kind": "inference"})
    result["request_summary"].update(start_date="2026-10-01", end_date="2026-10-02")
    second = deepcopy(result["days"][0])
    second["date"] = "2026-10-02"
    other = deepcopy(item)
    other.update(title="灵隐寺", place_ids=["lingyin"], time_slot="13:00-15:00")
    second["items"].append(other)
    result["days"].append(second)
    for day in result["days"]:
        day["items"].append({"title": "午餐", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60,
                             "source": {"kind": "inference"}, "tips": "就近用餐。"})
        day["items"].sort(key=lambda entry: entry["time_slot"])
    return result


def make_provider(factory, replies):
    provider = factory([({"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)}, None) for reply in replies])
    provider.name = "ollama"
    provider.supports_itinerary_review = True
    complete = provider.complete
    pending_changes = []

    async def with_revision(messages, tools=None, *, model, temperature=0.0, force_tool=None, max_tokens=None):
        nonlocal pending_changes
        if force_tool == "local__choose_itinerary_proposal":
            provider.calls.append(deepcopy(messages))
            provider.request_options.append({"force_tool": force_tool, "tools": tools})
            payload = json.loads(messages[-1]["content"])
            choice = payload["proposals"][0]["proposal_id"]
            return LLMResponse(message={"role": "assistant", "tool_calls": [{"function": {
                "name": force_tool, "arguments": json.dumps({"proposal_id": choice}),
            }}]})
        if force_tool == "local__propose_itinerary_patch":
            provider.calls.append(deepcopy(messages))
            provider.request_options.append({"force_tool": force_tool, "tools": tools})
            task = json.loads(messages[-1]["content"].split("\n", 1)[1])
            return LLMResponse(message={"role": "assistant", "tool_calls": [{"function": {
                "name": force_tool, "arguments": json.dumps({"candidate_id": task["candidate_id"], "changes": pending_changes}),
            }}]})
        result = await complete(messages, tools, model=model, temperature=temperature, force_tool=force_tool, max_tokens=max_tokens)
        payload = json.loads(result.message["content"])
        pending_changes = payload.get("changes", []) if isinstance(payload, dict) else []
        if force_tool == "local__review_itinerary":
            result.message = {"role": "assistant", "tool_calls": [{"function": {
                "name": force_tool, "arguments": json.dumps(payload),
            }}]}
        return result

    provider.complete = with_revision
    return provider


async def valid(proposal):
    return proposal, [], True


def test_quality_feedback_distinguishes_revisits_meals_and_station_restart(review_itinerary):
    assert [x["code"] for x in quality_findings(review_itinerary, "杭州两日游")] == ["repeated_visit"]
    assert not quality_findings(review_itinerary, "杭州两日游，希望重游西湖")
    second = review_itinerary["days"][1]
    second["items"].insert(0, {"kind": "transport", "title": "杭州东站接驳至西湖", "source": {"kind": "inference"}})
    assert "station_restart" in [x["code"] for x in quality_findings(review_itinerary, "杭州两日游")]
    review_itinerary["transport"].append({"day_index": 1, "to_name": "杭州东站", "source": {"kind": "tool", "tool": "rail__get-tickets"}})
    assert "station_restart" not in [x["code"] for x in quality_findings(review_itinerary, "杭州两日游")]


def test_combination_overlap_reports_only_shared_poi_and_keeps_exclusive_places(review_itinerary):
    from agent.itinerary.review import improvement_proposals

    review_itinerary["days"][0]["items"][0].update(title="西湖", place_ids=["west-lake"])
    review_itinerary["days"][1]["items"][0].update(title="西湖与孤山", place_ids=["west-lake", "gushan"])
    finding = next(f for f in quality_findings(review_itinerary, "杭州两日游") if f["code"] == "repeated_visit")
    assert finding["poi_keys"] == [["id", "west-lake"]]
    assert improvement_proposals(review_itinerary, "杭州两日游", [finding]) == []


def test_same_day_adjacent_repeat_is_advisory_but_explicit_day_night_intent_is_kept(review_itinerary):
    from agent.itinerary.review import experience_assessment, improvement_proposals

    review_itinerary["days"] = review_itinerary["days"][:1]
    first = review_itinerary["days"][0]["items"][0]
    first.update(title="外滩", time_slot="15:00-16:00", place_ids=["bund"])
    night = deepcopy(first)
    night.update(title="外滩夜景", time_slot="18:00-19:00")
    review_itinerary["days"][0]["items"] = [first, night]
    finding = next(f for f in quality_findings(review_itinerary, "上海一日游，不安排用餐") if f["code"] == "repeated_visit")
    assert finding["day_index"] == 0 and finding["item_index"] == 1
    assert experience_assessment(review_itinerary, "上海一日游，不安排用餐")["status"] == "attention"
    assert improvement_proposals(review_itinerary, "上海一日游，不安排用餐", [finding]) == []
    query = "上海一日游，外滩白天和夜晚分别体验，不安排用餐"
    assert not any(f["code"] == "repeated_visit" for f in quality_findings(review_itinerary, query))
    night["fixed_time"] = True
    assert improvement_proposals(review_itinerary, "上海一日游", [finding]) == []


def test_partial_overlap_can_remove_only_a_fully_covered_later_single_poi(review_itinerary):
    from agent.itinerary.review import _apply_program_proposal, improvement_proposals

    review_itinerary["days"][0]["items"][0].update(title="西湖与孤山", place_ids=["west-lake", "gushan"])
    original_combo = deepcopy(review_itinerary["days"][0]["items"][0])
    finding = next(f for f in quality_findings(review_itinerary, "杭州两日游") if f["code"] == "repeated_visit")
    proposals = improvement_proposals(review_itinerary, "杭州两日游", [finding])
    assert proposals
    result = _apply_program_proposal(review_itinerary, proposals[0]["changes"])
    assert result["days"][0]["items"][0] == original_combo
    assert [i["title"] for i in result["days"][1]["items"]] == ["午餐", "灵隐寺"]


@pytest.mark.parametrize("protection", ["fixed_time", "source", "tips"])
def test_repeated_visit_does_not_propose_replacing_a_protected_target(review_itinerary, protection):
    from agent.itinerary.review import improvement_proposals

    target = review_itinerary["days"][1]["items"][0]
    target[protection] = True if protection == "fixed_time" else {"kind": "tool"} if protection == "source" else "已预订固定安排"
    optional = deepcopy(review_itinerary["days"][0]["items"][0])
    optional.update(title="孤山", place_ids=["gushan"], time_slot="13:00-14:00")
    review_itinerary["days"][0]["items"].append(optional)
    finding = next(f for f in quality_findings(review_itinerary, "杭州两日游") if f["code"] == "repeated_visit")
    assert improvement_proposals(review_itinerary, "杭州两日游", [finding]) == []


def test_over_recommended_sight_count_is_visible_without_removing_named_places(review_itinerary):
    from agent.itinerary.review import experience_assessment, improvement_proposals

    review_itinerary["days"] = review_itinerary["days"][:1]
    review_itinerary["days"][0]["items"][0].update(title="西湖与孤山与断桥与雷峰塔", place_ids=["lake", "hill", "bridge", "tower"])
    original = deepcopy(review_itinerary)
    query = "杭州一日游，想去西湖、孤山、断桥和雷峰塔，每天推荐2至3个景点"
    assessment = experience_assessment(review_itinerary, query)
    finding = next(f for f in assessment["advisories"] if f["code"] == "over_recommendation")
    assert assessment["status"] == "attention" and not assessment["issues"]
    assert "4" in finding["message"] and "3" in finding["message"]
    assert improvement_proposals(review_itinerary, query, [finding]) == []
    assert review_itinerary == original


@pytest.mark.asyncio
@pytest.mark.parametrize("new_finding", ["missing_meal", "early_venue_visit"])
async def test_weight_decrease_cannot_mask_a_new_finding(review_itinerary, fake_llm_factory, tmp_path, monkeypatch, new_finding):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 1)
    review_itinerary["map_pending"] = ["灵隐寺"]
    review_itinerary["days"][0]["items"][0]["title"] = "博物馆"
    provider = make_provider(fake_llm_factory, [{"feedback": ["处理体验问题"]}])

    async def regress(proposal):
        if new_finding == "missing_meal":
            proposal["days"][0]["items"] = [i for i in proposal["days"][0]["items"] if i["kind"] != "meal"]
        else:
            proposal["days"][0]["items"][0]["time_slot"] = "06:00-08:00"
        return proposal, [], True

    trace = Trace(trace_dir=tmp_path)
    result, _ = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=regress)
    assert result["days"] == review_itinerary["days"]
    assert not any(e.get("status") == "accepted" for e in replay(str(trace.path)))
    trace.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("hidden_by", ["place_ids", "title", "kind"])
async def test_evaluation_cannot_hide_a_surviving_visit_to_reduce_findings(review_itinerary, fake_llm_factory, tmp_path, monkeypatch, hidden_by):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 1)
    review_itinerary["map_pending"] = ["灵隐寺"]
    review_itinerary["days"][1]["items"][0]["title"] = "西湖湖滨"
    provider = make_provider(fake_llm_factory, [{"feedback": ["移除未定位可选点"]}])

    async def hide_visit(proposal):
        visit = next(item for item in proposal["days"][1]["items"] if item.get("kind") == "activity")
        if hidden_by == "place_ids":
            visit.pop("place_ids")
        elif hidden_by == "title":
            visit["title"] = "自由活动"
        else:
            visit["kind"] = "rest"
        return proposal, [], True

    trace = Trace(trace_dir=tmp_path)
    result, _ = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=hide_visit)
    assert result["days"] == review_itinerary["days"]
    assert not any(e.get("status") == "accepted" for e in replay(str(trace.path)))
    trace.close()


def test_finding_comparison_matches_same_poi_after_index_shift_and_rejects_new_blockers(review_itinerary):
    from agent.itinerary.review import _quality_improved

    original = deepcopy(review_itinerary)
    before = [{"code": "unlocated_optional", "day_index": 1, "item_index": 2, "weight": 8},
              {"code": "repeated_visit", "day_index": 1, "item_index": 0, "poi_keys": [["id", "west-lake"]], "weight": 2}]
    updated = deepcopy(original)
    updated["days"][1]["items"].pop(0)
    after = [{"code": "unlocated_optional", "day_index": 1, "item_index": 1, "weight": 8}]
    assert _quality_improved(before, after, original, updated)
    after.append({"code": "missing_meal", "day_index": 0, "weight": 1})
    assert not _quality_improved(before, after, original, updated)


@pytest.mark.parametrize("ids,retained", [([], False), (["other"], False), (["garden"], True), (["garden", "temple"], True)])
def test_evaluation_preserves_partial_bound_ids_and_allows_new_binding(ids, retained):
    from agent.itinerary.review import _preserves_sight_visits

    proposed = {"days": [{"items": [{"title": "豫园与城隍庙", "kind": "attraction", "place_ids": ["garden"]}]}]}
    evaluated = deepcopy(proposed)
    evaluated["days"][0]["items"][0]["place_ids"] = ids
    assert _preserves_sight_visits(proposed, evaluated) is retained


@pytest.mark.parametrize("title,source,expected", [
    ("博物馆参观", "inference", True), ("博物馆参观", "tool", False), ("博物馆门外广场", "inference", False),
])
def test_early_venue_warning_is_a_risk_not_an_assertion_of_opening_hours(review_itinerary, title, source, expected):
    item = review_itinerary["days"][0]["items"][0]
    item.update(title=title, time_slot="06:30-07:30", source={"kind": source})
    early = [f for f in quality_findings(review_itinerary, "杭州两日游") if f["code"] == "early_venue_visit"]
    assert bool(early) is expected
    if early:
        assert "需核对开放时间" in early[0]["message"]


@pytest.mark.asyncio
async def test_review_revises_only_after_program_feedback_and_checks_again(review_itinerary, fake_llm_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 2)
    replacement = [review_itinerary["days"][1]["items"][1]]
    provider = make_provider(fake_llm_factory, [
        {"feedback": ["第二天不要重复西湖，保留灵隐寺。"], "changes": [{"path": "/days/1/items", "value": replacement}]},
        {"feedback": ["重复已解决。"], "changes": []},
    ])
    original = deepcopy(review_itinerary)
    trace = Trace(trace_dir=tmp_path)
    result, issues = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=valid)
    assert not issues and not quality_findings(result, "杭州两日游")
    assert review_itinerary == original
    assert result["transport"] == original["transport"]
    assert len(provider.calls) == 3
    assert provider.request_options[0]["force_tool"] == "local__review_itinerary"
    assert provider.request_options[1]["force_tool"] == "local__choose_itinerary_proposal"
    payload = json.loads(provider.calls[0][1]["content"])
    assert payload["program_findings"][0]["code"] == "repeated_visit"
    next_review = json.loads(provider.calls[-1][-1]["content"])
    assert any(text.startswith("已采纳并重新校验：") for text in next_review["previous_feedback"])
    assert "第二天不要重复西湖，保留灵隐寺。" not in next_review["previous_feedback"]
    assert any(e.get("status") == "accepted" for e in replay(str(trace.path)))
    trace.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [True, False])
async def test_reviewer_keeps_best_when_patch_is_invalid_or_does_not_improve(review_itinerary, fake_llm_factory, tmp_path, monkeypatch, invalid):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 2)
    replacement = deepcopy(review_itinerary["days"][1]["items"])
    replacement[-1]["tips"] = "修改措辞不能解决重复景点。"
    provider = make_provider(fake_llm_factory, [
        {"feedback": ["尝试修改"], "changes": [{"path": "/days/1/items", "value": replacement}]},
        {"feedback": ["保留原方案"], "changes": []},
    ])

    async def evaluate(proposal):
        return (proposal, ["route_coverage: missing edge"], False) if invalid else (deepcopy(review_itinerary), [], True)

    trace = Trace(trace_dir=tmp_path)
    result, _ = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=evaluate)
    assert result["days"] == review_itinerary["days"]
    assert any(note.startswith("行程体验待优化：") for note in result["unconfirmed"])
    assert len(provider.calls) == 1
    assert any(e.get("reason") == "no_progress" for e in replay(str(trace.path)))
    trace.close()


@pytest.mark.asyncio
async def test_verified_activity_cannot_be_modified_by_reviewer(review_itinerary, fake_llm_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 1)
    monkeypatch.setattr("agent.itinerary.review.improvement_proposals", lambda *args: [])
    review_itinerary["days"][0]["items"][0]["source"] = {"kind": "tool", "tool": "verified"}
    replacement = deepcopy(review_itinerary["days"][0]["items"])
    replacement[0]["time_slot"] = "12:00-13:00"
    provider = make_provider(fake_llm_factory, [{"feedback": ["改时刻"], "changes": [{"path": "/days/0/items", "value": replacement}]}])

    async def should_not_evaluate(_proposal):
        pytest.fail("A modified verified activity must be rejected before map queries")

    trace = Trace(trace_dir=tmp_path)
    result, _ = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=should_not_evaluate)
    assert result["days"] == review_itinerary["days"]
    trace.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [{"changes": [{"path": "/transport/0", "value": [{}]}]}, "not JSON"])
async def test_out_of_scope_or_malformed_review_preserves_original(review_itinerary, fake_llm_factory, tmp_path, monkeypatch, reply):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 1)
    monkeypatch.setattr("agent.itinerary.review.improvement_proposals", lambda *args: [])
    provider = make_provider(fake_llm_factory, [reply])
    trace = Trace(trace_dir=tmp_path)
    result, _ = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=valid)
    assert result["days"] == review_itinerary["days"] and result["transport"] == review_itinerary["transport"]
    trace.close()


@pytest.mark.asyncio
async def test_zero_rounds_disable_extra_model_calls(review_itinerary, fake_llm_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 0)
    provider = make_provider(fake_llm_factory, [])
    trace = Trace(trace_dir=tmp_path)
    result, _ = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=valid)
    assert not provider.calls and result == review_itinerary
    trace.close()


@pytest.mark.asyncio
async def test_review_cancellation_propagates(review_itinerary, fake_llm_factory, tmp_path):
    provider = make_provider(fake_llm_factory, [])

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError

    provider.complete = cancelled
    trace = Trace(trace_dir=tmp_path)
    with pytest.raises(asyncio.CancelledError):
        await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
            model="fake", guard=RunGuard(), trace=trace, evaluate=valid)
    trace.close()


@pytest.mark.asyncio
async def test_fixed_time_field_is_protected_without_textual_lock(review_itinerary, fake_llm_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 1)
    monkeypatch.setattr("agent.itinerary.review.improvement_proposals", lambda *args: [])
    review_itinerary["days"][0]["items"][0]["fixed_time"] = True
    replacement = deepcopy(review_itinerary["days"][0]["items"])
    replacement[0]["time_slot"] = "10:00-12:00"
    provider = make_provider(fake_llm_factory, [{"feedback": ["移动游览"], "changes": [{"path": "/days/0/items", "value": replacement}]}])

    async def must_not_evaluate(_proposal):
        pytest.fail("fixed_time must be protected before mapping or validation")

    trace = Trace(trace_dir=tmp_path)
    result, _ = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=must_not_evaluate)
    view = json.loads(provider.calls[0][1]["content"])
    assert view["itinerary"]["days"][0]["items"][0]["fixed"] is True
    assert result["days"] == review_itinerary["days"]
    trace.close()


@pytest.mark.asyncio
async def test_critic_exhausting_token_budget_prevents_revision_request(review_itinerary, fake_llm_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 1)
    provider = make_provider(fake_llm_factory, [{"feedback": ["删除重复"], "changes": [{
        "path": "/days/1/items", "value": [review_itinerary["days"][1]["items"][1]],
    }]}])
    trace = Trace(trace_dir=tmp_path)
    await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(max_tokens=10), trace=trace, evaluate=valid)
    assert len(provider.calls) == 1
    assert any(e.get("reason") == "run_budget" for e in replay(str(trace.path)))
    trace.close()


@pytest.mark.asyncio
async def test_early_visit_revision_only_opens_time_fields(review_itinerary, fake_llm_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 1)
    item = review_itinerary["days"][0]["items"][0]
    item.update(title="博物馆", time_slot="06:30-08:30", place_ids=["museum"])
    provider = make_provider(fake_llm_factory, [{"feedback": ["游览顺延到08:30"], "changes": [{
        "path": "/days/0/items/0/time_slot", "value": "08:30-10:30",
    }]}])
    trace = Trace(trace_dir=tmp_path)
    result, _ = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=valid)
    task = json.loads(provider.calls[1][-1]["content"])
    assert task["proposals"][0]["changes"][0]["path"] == "/days/0/items/0/time_slot"
    assert result["days"][0]["items"][0]["time_slot"] == "08:00-10:00"
    trace.close()


def test_program_proposals_shift_inferred_visit_without_changing_fixed_activity(review_itinerary):
    from agent.itinerary.review import improvement_proposals

    item = review_itinerary["days"][0]["items"][0]
    item.update(title="博物馆", time_slot="06:30-08:30")
    proposals = improvement_proposals(review_itinerary, "杭州两日游", quality_findings(review_itinerary, "杭州两日游"))
    assert proposals[0]["changes"] == [{"path": "/days/0/items/0/time_slot", "value": "08:00-10:00"}]
    item["fixed_time"] = True
    assert improvement_proposals(review_itinerary, "杭州两日游", quality_findings(review_itinerary, "杭州两日游")) == []


def test_preservation_boundary_checks_fixed_time_and_verified_items(review_itinerary):
    from agent.itinerary.review import _preserves_verified_items

    for kind in ("fixed_time", "source"):
        original = deepcopy(review_itinerary)
        if kind == "fixed_time":
            original["days"][0]["items"][0]["fixed_time"] = True
        else:
            original["days"][0]["items"][0]["source"] = {
                "kind": "tool", "tool": "official__booking", "evidence_id": "booking"}
        changed = deepcopy(original)
        changed["days"][0]["items"][0]["time_slot"] = "12:00-13:00"
        assert not _preserves_verified_items(original, changed)
    for tool in ("data__amap_geocode", "osm__routeDistance"):
        original = deepcopy(review_itinerary)
        original["days"][0]["items"][0]["source"] = {"kind": "tool", "tool": tool, "evidence_id": "place-or-route"}
        changed = deepcopy(original)
        changed["days"][0]["items"][0]["time_slot"] = "12:00-14:00"
        assert _preserves_verified_items(original, changed)
    changed = deepcopy(review_itinerary)
    changed["transport"][0]["duration_min"] = 1
    assert not _preserves_verified_items(review_itinerary, changed)


def test_redistribution_keeps_named_sight_and_daily_minimum(review_itinerary):
    from agent.itinerary.review import _apply_program_proposal, improvement_proposals

    first = review_itinerary["days"][0]
    optional = deepcopy(first["items"][0])
    optional.update(title="孤山", place_ids=["gushan"], time_slot="13:00-14:00")
    first["items"].append(optional)
    query = "杭州两日游，想去西湖，每天推荐安排1至2个景点"
    finding = next(f for f in quality_findings(review_itinerary, query) if f["code"] == "repeated_visit")
    proposal = improvement_proposals(review_itinerary, query, [finding])[0]
    result = _apply_program_proposal(review_itinerary, proposal["changes"])
    assert proposal["proposal_id"] == "redistribute-existing-sights"
    assert [i["title"] for i in result["days"][0]["items"]] == ["西湖", "午餐"]
    assert [i["title"] for i in result["days"][1]["items"]] == ["孤山", "午餐", "灵隐寺"]
    assert not quality_findings(result, query)
    assert result["transport"] == review_itinerary["transport"]


@pytest.mark.asyncio
@pytest.mark.parametrize("change_fixed", ["budget", "rail"])
async def test_final_enrichment_cannot_change_protected_facts(review_itinerary, fake_llm_factory, tmp_path, monkeypatch, change_fixed):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 1)
    review_itinerary["budget_estimate"] = {"total_cny": 100, "breakdown": [{"item": "餐饮", "amount_cny": 100}]}
    review_itinerary["transport"].append({"from_name": "上海站", "to_name": "杭州东站", "mode": "rail", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "real-rail"}})
    provider = make_provider(fake_llm_factory, [{"feedback": ["删除重复"], "changes": []}])

    async def corrupt(proposal):
        if change_fixed == "budget":
            proposal["budget_estimate"]["total_cny"] = 10
        else:
            proposal["transport"].pop()
        return proposal, [], True

    trace = Trace(trace_dir=tmp_path)
    result, _ = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=corrupt)
    assert result["days"] == review_itinerary["days"]
    assert result["budget_estimate"] == review_itinerary["budget_estimate"]
    assert result["transport"] == review_itinerary["transport"]
    trace.close()


@pytest.mark.parametrize("query", ["苏州两天，不住宿，每天往返", "第二天每天往返，不住酒店", "苏州两天，已订酒店在平江路"])
def test_station_suggestion_does_not_override_no_stay_or_known_hotel(review_itinerary, query):
    from agent.itinerary.review import improvement_proposals

    finding = {"code": "station_restart", "day_index": 1}
    assert improvement_proposals(review_itinerary, query, [finding]) == []


@pytest.mark.asyncio
async def test_review_combines_safe_findings_in_one_choice_within_total_limit(review_itinerary, fake_llm_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 6)
    first = review_itinerary["days"][0]["items"][0]
    first.update(title="博物馆参观", time_slot="06:30-08:30")
    second = review_itinerary["days"][1]
    second["items"][0].update(title="博物馆参观", time_slot="06:30-08:30")
    second["items"].insert(0, {"kind": "transport", "title": "杭州东站接驳至西湖", "source": {"kind": "inference"}})
    provider = make_provider(fake_llm_factory, [{"feedback": ["处理当前问题"]}] * 6)
    trace = Trace(trace_dir=tmp_path)
    result, issues = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=valid)
    events = list(replay(str(trace.path)))
    assert sum(e.get("event") == "quality_review" and e.get("status") == "accepted" for e in events) == 1
    assert len(provider.calls) <= 3
    assert not issues and not quality_findings(result, "杭州两日游")
    assert any("开放时间待核验" in note for note in result["unconfirmed"])
    trace.close()


@pytest.mark.asyncio
async def test_review_cannot_take_a_selection_request_after_prior_repairs_use_two(
    review_itinerary, fake_llm_factory, tmp_path, monkeypatch,
):
    monkeypatch.setattr(settings, "ollama_repair_max_attempts", 3)
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 6)
    provider = make_provider(fake_llm_factory, [{"feedback": ["合并处理重复游览"]}])
    guard, trace = RunGuard(), Trace(trace_dir=str(tmp_path))
    for _ in range(2):
        with guard.recovery.request("repair", trace):
            pass
    try:
        result, _ = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
                                           model="fake", guard=guard, trace=trace, evaluate=valid)
        assert result["days"] == review_itinerary["days"]
        assert len(provider.calls) == 1
        assert provider.request_options[0]["force_tool"] == "local__review_itinerary"
        assert guard.recovery.attempts == 3
        assert guard.recovery.by_phase == {"repair": 2, "quality_review": 1}
        assert any(event.get("reason") == "recovery_limit" for event in replay(trace.path))
    finally:
        trace.close()


@pytest.mark.asyncio
async def test_unfixable_first_finding_does_not_starve_another_of_same_kind(review_itinerary, fake_llm_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 6)
    first = review_itinerary["days"][0]["items"][0]
    first.update(title="博物馆", time_slot="06:30-08:30", fixed_time=True)
    second = review_itinerary["days"][1]["items"]
    second[0].update(title="另一个博物馆", place_ids=["another"], time_slot="06:30-08:30")
    provider = make_provider(fake_llm_factory, [{"feedback": ["处理可调整的早场"]}] * 6)
    trace = Trace(trace_dir=tmp_path)
    result, _ = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=valid)
    assert result["days"][0]["items"][0] == first
    assert result["days"][1]["items"][0]["time_slot"] == "08:00-10:00"
    assert len(provider.calls) < 6
    assert any(e.get("reason") in {"no_progress", "recovery_limit"} for e in replay(str(trace.path)))
    trace.close()


def test_evidence_allocation_uses_headroom_without_cutting_records():
    from agent.itinerary.review import _allocate_review_evidence
    from agent.prompting.metrics import estimate_tokens

    itinerary = {"attraction_rules": [{"name": f"场馆{i}", "rules": "景点开放规则需要核验。" * 180,
        "source": {"kind": "tool", "evidence_id": f"rule-{i}"}} for i in range(12)],
        "transport": [{"route_geometry": "不要加入大段坐标", "route_steps": [{"instruction": "步行到入口", "source": {"kind": "tool"}}]}]}
    payload = {"original_request": "两日游", "itinerary": {"days": []}}
    small = _allocate_review_evidence(payload, itinerary, 8192)
    large = _allocate_review_evidence(payload, itinerary, 65536)
    assert len(small["evidence"]) < len(large["evidence"])
    assert large["evidence_omitted"] == 0
    assert estimate_tokens(json.dumps(small, ensure_ascii=False)) <= 8192 - 4096 - 2048
    assert all(record["value"] in itinerary["attraction_rules"] for record in large["evidence"] if record["kind"] == "attraction_rule")
    assert "不要加入大段坐标" not in json.dumps(large, ensure_ascii=False)
    assert "evidence" not in payload


def test_quality_round_default_is_six_with_explicit_disable_retained():
    from agent.config import Settings

    assert Settings.model_fields["ollama_quality_review_rounds"].default == 6


@pytest.mark.asyncio
async def test_review_rerenders_answer_after_adding_pending_opening_hours(review_itinerary, fake_llm_factory, tmp_path, monkeypatch):
    from agent.itinerary.rendering import render_itinerary_answer

    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 1)
    review_itinerary["days"] = review_itinerary["days"][:1]
    review_itinerary["days"][0]["items"][0].update(title="博物馆", time_slot="06:30-08:30")
    review_itinerary["unconfirmed"] = []
    review_itinerary["answer"] = "行程已完成"
    provider = make_provider(fake_llm_factory, [{"feedback": ["推后早场"]}])

    async def rendered(proposal):
        proposal["answer"] = "行程已完成"
        return proposal, [], True

    trace = Trace(trace_dir=tmp_path)
    result, _ = await refine_itinerary(review_itinerary, [], query="杭州一日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=rendered)
    assert any("开放时间待核验" in note for note in result["unconfirmed"])
    assert result["answer"] == render_itinerary_answer(result)
    assert "行程已完成" not in result["answer"]
    trace.close()


@pytest.mark.asyncio
async def test_unsupported_model_advice_stays_in_trace_not_user_pending(review_itinerary, fake_llm_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 6)
    review_itinerary["days"] = review_itinerary["days"][:1]
    assert not quality_findings(review_itinerary, "杭州一日游")
    advice = "第二天西湖重复，应移除。"
    provider = make_provider(fake_llm_factory, [{"verdict": "revise", "feedback": [advice]}])
    trace = Trace(trace_dir=tmp_path)
    result, _ = await refine_itinerary(review_itinerary, [], query="杭州一日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=valid)
    assert result["unconfirmed"] == review_itinerary["unconfirmed"]
    assert any(advice in e.get("feedback", []) for e in replay(str(trace.path)))
    assert len(provider.calls) == 1
    trace.close()


@pytest.mark.asyncio
async def test_selection_timeout_keeps_last_valid_itinerary(review_itinerary, fake_llm_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 1)
    review_itinerary["budget_estimate"] = {"total_cny": 100, "breakdown": [{"item": "餐饮", "amount_cny": 100}]}
    provider = make_provider(fake_llm_factory, [{"feedback": ["处理重复游览"]}])
    complete = provider.complete
    options = []

    async def timeout_selection(messages, tools=None, **kwargs):
        if kwargs.get("force_tool") == "local__choose_itinerary_proposal":
            options.append(kwargs)
            raise TimeoutError("候选选择超时")
        return await complete(messages, tools, **kwargs)

    provider.complete = timeout_selection
    original = deepcopy(review_itinerary)
    trace = Trace(trace_dir=tmp_path)
    result, issues = await refine_itinerary(review_itinerary, [], query="杭州两日游", provider=provider,
        model="fake", guard=RunGuard(), trace=trace, evaluate=valid)
    assert len(options) == 1 and options[0]["max_tokens"] == 1024
    assert result["days"] == original["days"]
    assert result["transport"] == original["transport"]
    assert result["budget_estimate"] == original["budget_estimate"]
    assert not issues
    assert any(e.get("status") == "unavailable" and e.get("reason") == "TimeoutError" for e in replay(str(trace.path)))
    assert review_itinerary == original
    trace.close()
