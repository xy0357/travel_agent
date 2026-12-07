"""Tests for mandatory discovery gate, deep research toggle, disclosure, and @攻略."""

from __future__ import annotations

import json
from typing import Any

import pytest

from agent.itinerary.assembler import (
    _collect_inspiration_records,
    _compact_inspiration_text,
)
from agent.planning.direct_tool import detect_direct_tool_mention
from agent.planning.models import PlanStep, TaskPlan
from agent.planning.research import (
    collect_required_facts,
    needs_mandatory_discovery,
    recommendations_available,
)
from agent.runtime.direct_tool import run_direct_tool
from agent.runtime.finalization import active_deep_research, active_deferred_discovery
from agent.runtime.orchestrator import _append_discovery_failure_disclosure
from agent.runtime.tool_cards import build_tool_result_card
from agent.runtime.trace import Trace
from agent.schemas import ToolSpec


class FakeRegistry:
    def __init__(self, tools: dict[str, tuple[ToolSpec, Any]]):
        self._tools = tools

    def get(self, name: str):
        return self._tools.get(name)


def _spec(name: str, capability: str) -> ToolSpec:
    return ToolSpec(
        external_name=name,
        kind="native",
        namespace="data" if name.startswith("data__") else "mcp",
        real_name=name,
        capability=capability,
        side_effect="read",
        description=name,
        parameters={"type": "object", "properties": {}},
    )


class FakeExecute:
    def __init__(self, registry: FakeRegistry, responses: dict[str, dict[str, Any]]):
        self.registry = registry
        self.responses = responses
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.messages: list[dict[str, Any]] = []
        self.trace = None
        self.guard = None
        self.count = 0
        self.limit = 12
        self.tool_timeouts: dict[str, float] = {}

    async def __call__(self, name: str, args: dict[str, Any], **_opts: Any) -> dict[str, Any]:
        self.calls.append((name, args))
        self.count += 1
        env = {"tool": name, **self.responses.get(name, {"ok": False, "error": {"code": "MISSING"}})}
        self.messages.append({"role": "tool", "tool_call_id": f"call_{self.count}", "content": json.dumps(env, ensure_ascii=False)})
        return env


@pytest.mark.asyncio
async def test_open_ended_trip_runs_sync_poi_and_guide_search_while_deferring_rednote():
    registry = FakeRegistry({
        "data__amap_poi_search": (_spec("data__amap_poi_search", "poi"), object()),
        "data__guide_search": (_spec("data__guide_search", "search"), object()),
        "rednote__search_notes": (_spec("rednote__search_notes", "search"), object()),
    })
    plan = TaskPlan(
        goal="成都 3 天亲子游",
        constraints={"destination": "成都", "days": 3, "preferences": ["亲子"]},
        steps=[PlanStep(id="s1", capability="search", goal="搜索成都攻略")],
    )
    execute = FakeExecute(
        registry,
        {
            "data__amap_poi_search": {
                "ok": True,
                "data": [{"name": "成都大熊猫繁育研究基地", "district": "成华区", "location": "104.14,30.73", "rating": "4.9"}],
            },
            "data__guide_search": {
                "ok": True,
                "data": {
                    "destination": "成都",
                    "backend": "wikivoyage_zh",
                    "backend_label": "Wikivoyage 中文导游",
                    "answer": "成都三日游可串联大熊猫基地、宽窄巷子与都江堰。",
                    "items": [{"title": "成都", "url": "https://zh.wikivoyage.org/wiki/成都", "snippet": "巴蜀美食与熊猫文化", "source_name": "Wikivoyage"}],
                },
            },
        },
    )
    deferred_slot: dict[str, Any] = {}
    t_def = active_deferred_discovery.set(deferred_slot)
    t_deep = active_deep_research.set(False)
    try:
        await collect_required_facts("去成都玩3天，亲子游", plan, execute)
    finally:
        active_deep_research.reset(t_deep)
        active_deferred_discovery.reset(t_def)

    called_tools = [name for name, _ in execute.calls]
    assert "data__amap_poi_search" in called_tools
    assert "data__guide_search" in called_tools
    assert "rednote__search_notes" not in called_tools
    assert deferred_slot.get("spec") is not None
    assert recommendations_available(plan, execute.messages)
    assert "discovery_failed_disclosure" not in plan.constraints
    ans, cards, _ = _collect_inspiration_records(execute.messages)
    assert ans and any(c["title"] == "成都" for c in cards)
    assert "[公开攻略]" in _compact_inspiration_text(execute.messages)

    # deep_research=True runs community tools synchronously even when deferred slot is present
    deep_slot: dict[str, Any] = {}
    deep_plan = TaskPlan(
        goal="成都 3 天深度游",
        constraints={"destination": "成都", "days": 3},
        steps=[PlanStep(id="s1", capability="search", goal="深度搜索成都攻略")],
    )
    deep_exec = FakeExecute(
        registry,
        {
            "data__amap_poi_search": {"ok": True, "data": [{"name": "杜甫草堂", "location": "104.03,30.66"}]},
            "data__guide_search": {"ok": True, "data": {"destination": "成都", "items": [{"title": "成都", "url": "https://zh.wikivoyage.org/wiki/成都"}]}},
            "rednote__search_notes": {"ok": True, "data": {"items": [{"title": "成都红书实测", "url": "https://www.xiaohongshu.com/explore/0123456789abcdef01234567"}]}},
        },
    )
    t_def2 = active_deferred_discovery.set(deep_slot)
    t_deep2 = active_deep_research.set(True)
    try:
        await collect_required_facts("去成都玩3天，深度游", deep_plan, deep_exec)
    finally:
        active_deep_research.reset(t_deep2)
        active_deferred_discovery.reset(t_def2)
    assert any(name == "rednote__search_notes" for name, _ in deep_exec.calls)
    assert "spec" not in deep_slot


@pytest.mark.asyncio
async def test_failed_discovery_adds_transparent_unconfirmed_disclosure():
    registry = FakeRegistry({
        "data__amap_poi_search": (_spec("data__amap_poi_search", "poi"), object()),
        "data__guide_search": (_spec("data__guide_search", "search"), object()),
    })
    plan = TaskPlan(
        goal="成都 2 天游",
        constraints={"destination": "成都", "days": 2},
        steps=[PlanStep(id="s1", capability="search", goal="搜索成都攻略")],
    )
    execute = FakeExecute(
        registry,
        {
            "data__amap_poi_search": {"ok": False, "error": {"code": "PROVIDER_ERROR"}},
            "data__guide_search": {"ok": False, "error": {"code": "GUIDE_SEARCH_UNAVAILABLE"}},
        },
    )
    await collect_required_facts("成都2天游推荐", plan, execute)
    assert plan.constraints.get("discovery_failed_disclosure")

    itinerary = {"title": "成都2日游", "days": [], "unconfirmed": [], "answer": "旧答案"}
    _append_discovery_failure_disclosure(itinerary, plan)
    assert any("公开攻略检索与高德景点检索暂未返回有效结果" in note for note in itinerary["unconfirmed"])


def test_needs_mandatory_discovery_skips_only_localized_followup():
    slots = {"destination": "成都", "days": 3}
    assert needs_mandatory_discovery("成都3日游，怎么玩", slots)
    assert not needs_mandatory_discovery(
        "成都3日游\n本次补充：返程高铁改晚一小时",
        slots,
        previous_itinerary={"destination": "成都", "days": [{"date": "2026-10-01"}, {"date": "2026-10-02"}, {"date": "2026-10-03"}]},
    )


@pytest.mark.asyncio
async def test_direct_guide_mention_runs_guide_search_and_builds_card(tmp_path):
    intent = detect_direct_tool_mention("@攻略 成都三日游必去景点")
    assert intent is not None
    assert intent.target == "guide_search"
    assert intent.persona == "攻略搜索"

    spec = _spec("data__guide_search", "search")

    class DirectRegistry:
        def get(self, name: str):
            return (spec, object()) if name == "data__guide_search" else None

        async def execute(self, name: str, args: dict[str, Any], **_kwargs: Any):
            return json.dumps({
                "ok": True,
                "tool": name,
                "data": {
                    "query": args["query"],
                    "destination": "成都",
                    "backend": "bocha",
                    "backend_label": "博查全网攻略",
                    "answer": "推荐大熊猫基地、武侯祠与杜甫草堂。",
                    "items": [
                        {"title": "成都三日经典玩法", "url": "https://example.test/cd", "snippet": "上午看熊猫，下午逛宽窄巷子", "source_name": "马蜂窝"}
                    ],
                },
            }, ensure_ascii=False)

    trace = Trace(run_id="direct-guide", trace_dir=str(tmp_path))
    out = await run_direct_tool(intent, "@攻略 成都三日游必去景点", registry=DirectRegistry(), trace=trace)
    assert out["status"] == "finished"
    assert out["preserve_itinerary"] is True
    assert "未改动右侧当前行程" in out["answer"]

    card = build_tool_result_card(
        "data__guide_search",
        {"destination": "成都"},
        {"ok": True, "data": {"destination": "成都", "backend_label": "博查", "items": [{"title": "成都攻略", "snippet": "宽窄巷子", "url": "https://example.test/1", "source_name": "博查"}]}},
    )
    assert card is not None and card["card_type"] == "guide" and card["persona"] == "攻略搜索"

    poi_card = build_tool_result_card(
        "data__amap_poi_search",
        {"city": "成都", "keywords": "热门景点"},
        {"ok": True, "data": [{"name": "宽窄巷子", "district": "青羊区", "location": "104.05,30.66", "rating": "4.8"}]},
    )
    assert poi_card is not None and poi_card["card_type"] == "place"
    _ = tmp_path


@pytest.mark.asyncio
async def test_direct_flyai_mention_routes_flights_and_hotels_and_cards(tmp_path):
    flight_intent = detect_direct_tool_mention("@飞猪 上海到成都 2026-12-10 机票")
    assert flight_intent is not None and flight_intent.target == "flyai"
    hotel_intent = detect_direct_tool_mention("@飞猪 成都宽窄巷子附近 400 元酒店")
    assert hotel_intent is not None and hotel_intent.target == "flyai"

    flight_spec = _spec("data__flyai_flights", "flyai_flight")
    hotel_spec = _spec("data__flyai_hotels", "flyai_hotel")

    class FlyAIRegistry:
        def get(self, name: str):
            if name == "data__flyai_flights":
                return (flight_spec, object())
            if name == "data__flyai_hotels":
                return (hotel_spec, object())
            return None

        async def execute(self, name: str, args: dict[str, Any], **_kwargs: Any):
            if name == "data__flyai_flights":
                return json.dumps({
                    "ok": True,
                    "tool": name,
                    "data": {
                        "origin": args["origin"],
                        "destination": args["destination"],
                        "flights": [
                            {"flight_no": "3U6996", "airline": "川航", "dep_time": "18:45", "arr_time": "21:55", "dep_airport": "浦东T2", "arr_airport": "天府T2", "duration_min": 190, "cabin": "经济舱", "price_cny": 400.0, "tags": ["价格最低"]},
                        ],
                    },
                }, ensure_ascii=False)
            return json.dumps({
                "ok": True,
                "tool": name,
                "data": {
                    "destination": args["destination"],
                    "poi_name": args.get("poi_name", ""),
                    "hotels": [
                        {"name": "成都宽窄巷子希尔顿花园酒店", "star": "豪华型", "nearby_poi": "近宽窄巷子", "address": "西安南路63号", "price_cny": 322.0, "geo": {"lng": 104.046, "lat": 30.665}},
                    ],
                },
            }, ensure_ascii=False)

    tr1 = Trace(run_id="direct-flyai-flight", trace_dir=str(tmp_path))
    f_out = await run_direct_tool(flight_intent, "@飞猪 上海到成都 2026-12-10 机票", registry=FlyAIRegistry(), trace=tr1)
    assert "3U6996" in f_out["answer"] or "实时机票" in f_out["answer"] or "400" in f_out["answer"]
    tr2 = Trace(run_id="direct-flyai-hotel", trace_dir=str(tmp_path))
    h_out = await run_direct_tool(hotel_intent, "@飞猪 成都宽窄巷子附近 400 元酒店", registry=FlyAIRegistry(), trace=tr2)
    assert "希尔顿花园酒店" in h_out["answer"] or "实时查询酒店" in h_out["answer"]

    flight_card = build_tool_result_card(
        "data__flyai_flights",
        {"origin": "上海", "destination": "成都"},
        {"ok": True, "data": {"origin": "上海", "destination": "成都", "flights": [{"flight_no": "3U6996", "airline": "川航", "dep_time": "18:45", "arr_time": "21:55", "price_cny": 400}]}},
    )
    hotel_card = build_tool_result_card(
        "data__flyai_hotels",
        {"destination": "成都"},
        {"ok": True, "data": {"destination": "成都", "hotels": [{"name": "测试酒店", "price_cny": 299}]}},
    )
    assert flight_card and flight_card["card_type"] == "flight" and flight_card["persona"] == "飞猪旅行"
    assert hotel_card and hotel_card["card_type"] == "hotel" and hotel_card["persona"] == "飞猪旅行"
