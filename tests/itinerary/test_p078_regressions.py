"""p078 暴露的景点删减、研究重试和最终新增接驳边回归。"""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from agent.integrations.search import SearchSession
from agent.itinerary.validation import apply_safe_sight_count_repairs
from agent.maps.places import activity_places, place_alias_matches
from agent.planning.models import PlanStep, TaskPlan
from agent.planning.requests import active_request_query
from agent.planning.research import collect_required_facts
from agent.tools_local.control import submit_answer
from scripts.evaluation.evaluate_travel_prompts import quality_report
from tests.itinerary.test_sight_count_repairs import _payload, _sight


def test_activity_description_and_atomic_landmark_are_resolved():
    assert activity_places("回民街美食体验") == ["回民街"]
    assert activity_places("六和塔") == ["六和塔"]
    assert activity_places("午餐与午间休息") == []


def test_xian_aliases_match_exact_landmarks_without_promoting_services():
    assert place_alias_matches("玄奘像", "大雁塔文化休闲景区-玄奘雕像")
    assert place_alias_matches("永宁门", "西安城墙永宁门城楼")
    assert not place_alias_matches("永宁门", "永宁门北入口讲解处")
    assert not place_alias_matches("浙江省博物馆", "浙江省博物馆(之江馆区)")


def test_sight_limit_preserves_meals_and_last_requested_parent():
    payload = _payload([
        _sight("西湖断桥残雪", "09:00-10:00"),
        _sight("西湖三潭印月", "10:00-11:00"),
        _sight("孤山", "11:00-12:00"),
        _sight("午餐与午间休息", "12:00-13:00", kind="activity"),
        _sight("西湖花港观鱼", "14:00-15:00"),
    ])
    result = apply_safe_sight_count_repairs(payload, query="杭州一天，想去西湖和孤山，每天安排2至3个景点")
    titles = [item["title"] for item in result["days"][0]["items"]]
    assert "午餐与午间休息" in titles
    assert "孤山" in titles
    assert "西湖断桥残雪" in titles
    assert len(titles) == 5
    assert payload["days"][0]["items"][-1]["title"] == "西湖花港观鱼"


def test_spaced_multi_stop_titles_split_without_losing_requested_gushan():
    from agent.itinerary.repairs import split_requested_multi_place_activities
    from agent.maps.places import activity_places, place_name_matches

    query = "杭州想去西湖和孤山，每天安排2至3个景点"
    payload = _payload([
        _sight("断桥 - 白堤 - 孤山公园", "10:30-12:00", duration_min=90),
        _sight("午餐休息", "12:00-13:30", kind="rest", duration_min=90),
        _sight("曲院风荷 - 花港观鱼 - 三潭印月", "14:00-16:30", duration_min=150),
    ])
    split = split_requested_multi_place_activities(payload, request_text=query)
    result = apply_safe_sight_count_repairs(split, query=query)
    items = result["days"][0]["items"]
    places = [place for item in items for place in activity_places(item["title"], item["kind"])]
    assert any(place_name_matches("孤山", place) for place in places)
    assert len(set(places)) == 6
    assert any(item["title"] == "午餐休息" for item in items)


@pytest.mark.asyncio
async def test_submit_splits_and_keeps_sights_using_original_request():
    payload = _payload([
        _sight("西湖断桥残雪与白堤漫步", "09:00-11:00", duration_min=120),
        _sight("午餐与午间休息", "12:00-13:00", kind="activity"),
        _sight("孤山游览与浙江省博物馆", "14:00-16:00", duration_min=120),
    ], preferences=["长辈慢游"])
    payload["request_summary"]["origin"] = None
    token = active_request_query.set("杭州一日游，想去西湖和孤山，每天安排2至3个景点")
    try:
        result = await submit_answer(**payload)
    finally:
        active_request_query.reset(token)
    assert result["accepted"], result
    titles = [item["title"] for item in result["itinerary"]["days"][0]["items"]]
    assert "孤山" in titles
    assert "午餐与午间休息" in titles
    assert "浙江省博物馆" in titles


@pytest.mark.asyncio
@pytest.mark.parametrize("observed_by_executor", [False, True])
async def test_empty_search_changes_keywords_and_is_observed_once(observed_by_executor):
    session = SearchSession(seed=1)

    class Executor:
        trace = None
        registry = SimpleNamespace(get=lambda name: (SimpleNamespace(parameters={"properties": {"keywords": {"type": "string"}}}), None) if name == "rednote__search_notes" else None)
        guard = SimpleNamespace(search_session=session, remaining_s=lambda: 600)

        def __init__(self):
            self.calls, self.messages = [], []

        async def __call__(self, name, args, **kwargs):
            if name == "rednote__search_notes":
                self.calls.append(args["keywords"])
                if observed_by_executor:
                    session.observe([])
                return {"ok": True, "data": {"results": []}}
            return {"ok": False, "error": {"code": "UNAVAILABLE"}}

    execute = Executor()
    await collect_required_facts(
        "杭州 西湖，请搜索小红书", TaskPlan(goal="杭州", constraints={"destination": "杭州"}, steps=[PlanStep(id="search", goal="攻略", capability="search")]), execute,
    )
    assert len(execute.calls) == 2
    assert len(set(execute.calls)) == 2
    assert session.observations == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("code,remaining,attempts", [
    ("REDNOTE_NETWORK_ERROR", 600, 3),
    ("REDNOTE_NETWORK_ERROR", 156, 1),
    ("LOGIN_REQUIRED", 600, 1),
    ("RISK_CONTROL", 600, 1),
])
async def test_search_network_retries_are_bounded_and_respect_budget(
    monkeypatch, code, remaining, attempts,
):
    delays = []

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr("agent.planning.research.asyncio.sleep", sleep)
    monkeypatch.setattr("agent.config.settings.ollama_finalization_reserve_s", 155.0)

    class Executor:
        trace = None
        registry = SimpleNamespace(get=lambda name: (SimpleNamespace(parameters={"properties": {"keywords": {"type": "string"}}}), None) if name == "rednote__search_notes" else None)

        def __init__(self):
            self.calls, self.messages = [], []
            self.guard = SimpleNamespace(search_session=SearchSession(seed=1), remaining_s=lambda: remaining)

        async def __call__(self, name, args, **kwargs):
            if name == "rednote__search_notes":
                self.calls.append(args)
            return {"ok": False, "error": {"code": code}}

    execute = Executor()
    await collect_required_facts(
        "杭州 西湖，请搜索小红书", TaskPlan(goal="杭州", constraints={"destination": "杭州"}, steps=[PlanStep(id="search", goal="攻略", capability="search")]), execute,
    )
    assert len(execute.calls) == attempts
    assert delays == ([1.5, 3.0] if attempts == 3 else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("new_edge", [False, True])
async def test_finalized_new_edges_get_one_bounded_map_pass(monkeypatch, new_edge):
    from agent.runtime import tools

    mapped = _payload([_sight("西湖", "09:00-10:00")])
    mapped["request_summary"]["origin"] = None
    mapped["map_places"] = [{"id": name, "name": name, "geo": {"lng": lng, "lat": 30.2}, "source": {"kind": "inference"}} for name, lng in [("西湖", 120.1), ("孤山", 120.2)]]
    normalized = deepcopy(mapped)
    if new_edge:
        normalized["days"][0]["items"].append(_sight("孤山", "11:00-12:00"))
    calls = []

    async def complete(raw, messages, execute, **kwargs):
        calls.append((deepcopy(raw), kwargs["timeout_s"]))
        return mapped if len(calls) == 1 else raw

    monkeypatch.setattr(tools, "complete_map_evidence", complete)
    monkeypatch.setattr("agent.itinerary.pipeline.finalize_output", lambda *a, **kw: (normalized, []))
    await tools._complete_itinerary_map(
        mapped, [], SimpleNamespace(get=lambda _: True), SimpleNamespace(event=lambda *a, **kw: None),
        SimpleNamespace(remaining_s=lambda: 60), 1,
    )
    assert len(calls) == (2 if new_edge else 1)
    if new_edge:
        assert calls[1][0]["days"][0]["items"][-1]["title"] == "孤山"
        assert 3 <= calls[1][1] <= calls[0][1]


def test_failed_run_cannot_disappear_from_gate_failure_frequency():
    result = quality_report({"status": "loop_detected", "itinerary": None}, {}, [])
    assert result["classification"] == "failed"
    assert result["content"]["gate_failures"] == ["flow_passed"]


@pytest.mark.parametrize("verified", [False, True])
def test_linked_parent_and_child_do_not_invent_visit_order(verified):
    from agent.itinerary.schedule import ordered_route_edges, required_transport
    from agent.schemas import Itinerary

    payload = _payload([_sight("游览西安城墙（永宁门段）", "09:00-11:00")])
    payload["request_summary"].update(origin=None, destination="西安")
    payload["days"][0]["items"][0]["place_ids"] = ["wall", "gate"]
    payload["map_places"] = [
        {"id": pid, "name": name, "geo": {"lng": 108.94, "lat": 34.25},
         "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": pid}
         if verified else {"kind": "inference"}}
        for pid, name in [("wall", "西安城墙"), ("gate", "西安城墙永宁门城楼")]
    ]
    requirements = required_transport(Itinerary.model_validate(payload))
    assert requirements == []
    edges, warnings = ordered_route_edges(Itinerary.model_validate(payload))
    assert edges == []
    assert warnings and warnings[0]["code"] == "route_order_unverified"
