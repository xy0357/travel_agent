from copy import deepcopy

import pytest

from agent.itinerary.experience import apply_safe_break_repairs
from agent.itinerary.review import experience_assessment
from agent.itinerary.validation import check_itinerary


def test_missing_midday_rest_is_advice_and_does_not_force_a_repair(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["origin"] = None
    draft["transport"] = []
    draft["days"][0]["items"].append({
        "title": "午餐", "kind": "meal", "time_slot": "11:30-12:30", "duration_min": 60,
        "tips": "就近自选用餐，费用待确认。", "source": {"kind": "inference"},
    })
    query = "杭州一日游，想去西湖，午间休息"

    checked = check_itinerary(draft, query=query, require_answer_structure=False, require_experience=True)

    assert checked["valid"], checked["issues"]
    assert any(w["code"] == "missing_requested_rest" for w in checked.get("warnings", []))
    assessment = experience_assessment(draft, query)
    assert assessment["status"] == "attention"
    assert assessment["issues"] == []
    assert apply_safe_break_repairs(draft, query=query, messages=[]) == draft


@pytest.mark.asyncio
async def test_optional_rest_does_not_consume_a_quality_review_request(sample_itinerary, fake_llm_factory, tmp_path, monkeypatch):
    from agent.config import settings
    from agent.itinerary.review import refine_itinerary
    from agent.runtime.guard import RunGuard
    from agent.runtime.trace import Trace

    draft = deepcopy(sample_itinerary)
    draft["transport"] = []
    draft["days"][0]["items"].append({
        "title": "午餐", "kind": "meal", "time_slot": "11:30-12:30", "duration_min": 60,
        "source": {"kind": "inference"},
    })
    provider = fake_llm_factory([])
    provider.name = "ollama"
    provider.supports_itinerary_review = True
    monkeypatch.setattr(settings, "ollama_quality_review_rounds", 1)

    async def evaluate(payload):
        return payload, [], True

    trace = Trace(trace_dir=str(tmp_path))
    try:
        result, _ = await refine_itinerary(draft, [], query="杭州一日游，午间休息", provider=provider,
            model="fake", guard=RunGuard(), trace=trace, evaluate=evaluate)
    finally:
        trace.close()
    assert provider.calls == []
    assert result["days"] == draft["days"]
