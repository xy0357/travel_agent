"""Tests for overnight rail widening in pre-research and demoted-rail termination."""

from __future__ import annotations

import asyncio
import json

from agent.planning.models import PlanStep, TaskPlan
from agent.planning.research import (
    _rail_result_has_same_day_candidates,
    collect_required_facts,
)
from agent.runtime.orchestrator import _is_unfixable_demoted_rail_only


def test_rail_result_has_same_day_candidates_distinguishes_overnight_sleepers():
    overnight_only = {
        "ok": True,
        "tool": "rail__get-tickets",
        "data": [
            {
                "start_train_code": "D941",
                "from_station": "上海虹桥",
                "to_station": "深圳北",
                "start_date": "2026-11-30",
                "arrive_date": "2026-12-01",
                "start_time": "19:55",
                "arrive_time": "06:15",
            }
        ],
    }
    daytime_present = {
        "ok": True,
        "tool": "rail__get-tickets",
        "data": [
            {
                "start_train_code": "G270",
                "from_station": "上海虹桥",
                "to_station": "深圳北",
                "start_date": "2026-11-30",
                "arrive_date": "2026-11-30",
                "start_time": "07:43",
                "arrive_time": "14:17",
            }
        ],
    }
    args = {"date": "2026-11-30", "fromStation": "上海", "toStation": "深圳"}
    assert _rail_result_has_same_day_candidates(overnight_only, args) is False
    assert _rail_result_has_same_day_candidates(daytime_present, args) is True


def test_collect_required_facts_widens_evening_window_when_only_overnight_trains_returned():
    recorded_windows: list[tuple[int, int, str]] = []

    async def execute(name: str, args: dict, **_kwargs):
        if name == "data__amap_geocode":
            return {
                "ok": True,
                "tool": name,
                "data": {"geocodes": [{"location": "121.4737,31.2304", "city": "上海市"}]},
            }
        if name == "rail__get-tickets":
            recorded_windows.append((args["earliestStartTime"], args["latestStartTime"], args["date"]))
            if args["date"] == "2026-11-30" and args["earliestStartTime"] >= 18:
                rows = [
                    {
                        "start_train_code": "D941",
                        "from_station": "上海虹桥",
                        "to_station": "深圳北",
                        "start_date": "2026-11-30",
                        "arrive_date": "2026-12-01",
                        "start_time": "19:55",
                        "arrive_time": "06:15",
                    }
                ]
            else:
                rows = [
                    {
                        "start_train_code": "G902",
                        "from_station": "上海虹桥",
                        "to_station": "深圳北",
                        "start_date": args["date"],
                        "arrive_date": args["date"],
                        "start_time": "11:57",
                        "arrive_time": "19:43",
                    }
                ]
            return {"ok": True, "tool": name, "data": json.dumps(rows, ensure_ascii=False)}
        return {"ok": True, "tool": name, "data": {}}

    class _Registry:
        @staticmethod
        def get(_name):
            return None

    execute.registry = _Registry()
    execute.messages = []
    execute.trace = None
    execute.guard = None

    plan = TaskPlan(
        goal="深圳市到上海2天",
        steps=[PlanStep(id="s4", goal="查铁路", capability="rail")],
        constraints={
            "origin": "深圳市",
            "destination": "上海",
            "start_date": "2026-11-29",
            "end_date": "2026-11-30",
            "days": 2,
            "current_date": "2026-11-26",
        },
    )

    asyncio.run(collect_required_facts("深圳市到上海2天", plan, execute))
    # Return date (2026-11-30) started at (18, 24) and widened to (0, 24) after overnight-only hit
    assert (18, 24, "2026-11-30") in recorded_windows
    assert (0, 24, "2026-11-30") in recorded_windows


def test_is_unfixable_demoted_rail_only():
    itinerary = {
        "transport": [
            {
                "mode": "rail",
                "departure_window": "07:43-14:17",
                "duration_min": 394,
                "fare_cny": 862.0,
                "source": {"kind": "tool", "tool": "rail__get-tickets"},
            },
            {
                "mode": "rail",
                "departure_window": None,
                "duration_min": None,
                "fare_cny": None,
                "source": {"kind": "knowledge"},
            },
        ]
    }
    unfixable = [{"code": "rail_evidence_mismatch", "path": "/transport/1", "message": "缺车次"}]
    assert _is_unfixable_demoted_rail_only(itinerary, unfixable) is True

    with_candidates = [
        {
            "code": "rail_evidence_mismatch",
            "path": "/transport/1",
            "available_candidates": [{"train_code": "G902"}],
        }
    ]
    assert _is_unfixable_demoted_rail_only(itinerary, with_candidates) is False

    verified_leg = [{"code": "rail_evidence_mismatch", "path": "/transport/0", "message": "冲突"}]
    assert _is_unfixable_demoted_rail_only(itinerary, verified_leg) is False


def test_is_domestic_flight_preferred_routes():
    from agent.planning.intent import is_domestic_flight_preferred

    assert is_domestic_flight_preferred("深圳市", "拉萨") is True
    assert is_domestic_flight_preferred("北京", "三亚") is True
    assert is_domestic_flight_preferred("上海", "乌鲁木齐") is True
    # Short-haul / rail-dominant / same-island / explicit rail must stay rail
    assert is_domestic_flight_preferred("海口", "三亚") is False
    assert is_domestic_flight_preferred("上海", "杭州") is False
    assert is_domestic_flight_preferred("上海", "北京") is False
    assert is_domestic_flight_preferred("上海", "深圳") is False
    assert is_domestic_flight_preferred("深圳市", "拉萨", query="深圳市坐火车去拉萨") is False


def test_rule_plan_uses_flight_instead_of_rail_for_shenzhen_lhasa():
    from agent.planning.generation import rule_plan
    from agent.planning.intent import parse_intent

    caps = {"geo", "poi", "search", "rail", "flight", "route", "weather"}
    for query in (
        "2026-11-29从深圳出发去拉萨玩4天，2人",
        "出发地：深圳市\n\n目的地：拉萨。\n行期：2026-11-29至2026-12-02。\n4天。\n2人。\n本次补充：出发地：广东省 / 深圳市\n\n拉萨",
    ):
        plan = rule_plan(query, parse_intent(query), capabilities=caps)
        assert plan is not None
        step_caps = [s.capability for s in plan.steps]
        assert "flight" in step_caps
        assert "rail" not in step_caps
        assert plan.constraints.get("transport_mode") == "flight"


def test_assembler_flight_preferred_trip_finishes_submitted_without_pending_rail_failure():
    from agent.itinerary.assembler import (
        assemble_provisional_itinerary,
        supports_deterministic_assembly,
    )
    from agent.itinerary.pipeline import finalize_output
    from agent.itinerary.validation import check_itinerary
    from agent.runtime.finalization import _pending_required_rail_issues

    query = "出发地：深圳市\n目的地：拉萨。\n行期：2026-11-29至2026-12-02。\n4天。\n2人。"
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        {
            "role": "tool",
            "tool_call_id": "fly_1",
            "content": json.dumps({
                "ok": True,
                "tool": "data__flyai_flights",
                "data": {
                    "flights": [
                        {
                            "airline": "西藏航空",
                            "flight_no": "TV9884",
                            "dep_time": "08:15",
                            "arr_time": "14:20",
                            "dep_airport": "宝安T3",
                            "arr_airport": "贡嘎T3",
                            "journey_type": "经停",
                            "duration_min": 365,
                            "price_cny": 1380,
                        }
                    ]
                },
            }, ensure_ascii=False),
        },
        {
            "role": "user",
            "name": "internal_feedback",
            "content": "系统已执行必查资料；已完成",
        },
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    assert ctx.flight_preferred is True
    assert ctx.is_cross_city is False
    raw_plan = {
        "days": [
            {"date": "2026-11-29", "sights": ["布达拉宫", "大昭寺"]},
            {"date": "2026-11-30", "sights": ["色拉寺", "罗布林卡"]},
            {"date": "2026-12-01", "sights": ["纳木错", "宗角禄康公园"]},
            {"date": "2026-12-02", "sights": ["八廓街", "扎基寺"]},
        ]
    }
    provisional = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    itinerary, issues = finalize_output(provisional, msgs, render_answer=True)
    assert itinerary["transport"]
    assert all(leg["mode"] == "flight" for leg in provisional["transport"])
    assert not any(leg["mode"] == "rail" for leg in itinerary["transport"])
    assert itinerary["transport"][0]["source"]["tool"] == "data__flyai_flights"
    assert itinerary["transport"][0]["fare_cny"] == 1380.0
    assert _pending_required_rail_issues(itinerary, msgs) == []
    checked = check_itinerary(itinerary, query=query, messages=msgs)
    assert checked["valid"] is True, checked
    assert not any(issue.startswith("rail_query_pending:") for issue in issues)


def test_enforce_travel_plan_requirements_strips_rail_and_adds_flight_for_model_lhasa_plan():
    from agent.planning.generation import enforce_travel_plan_requirements

    query = "出发地：广东省 / 深圳市\n\n目的地：拉萨。行期：2026-11-29至2026-12-02。4天。2人。"
    model_plan = TaskPlan(
        goal=query,
        steps=[
            PlanStep(id="s1", goal="查询深圳往返拉萨铁路车次", capability="rail"),
            PlanStep(id="s2", goal="查询拉萨天气", capability="weather", depends_on=["s1"]),
            PlanStep(id="s3", goal="搜索拉萨攻略", capability="search", depends_on=["s1", "s4"]),
            PlanStep(id="s4", goal="核验拉萨坐标", capability="geo"),
        ],
        constraints={
            "start_date": "2026-11-29",
            "end_date": "2026-12-02",
            "days": 4,
            "people": 2,
            "current_date": "2026-11-26",
        },
    )
    caps = {"geo", "poi", "search", "rail", "flight", "route", "weather"}
    enforced = enforce_travel_plan_requirements(
        model_plan, query, available_capabilities=caps
    )

    step_caps = [step.capability for step in enforced.steps]
    assert "rail" not in step_caps
    assert "flight" in step_caps
    assert enforced.constraints.get("transport_mode") == "flight"
    weather_step = next(step for step in enforced.steps if step.capability == "weather")
    search_step = next(step for step in enforced.steps if step.capability == "search")
    assert weather_step.depends_on == []
    assert search_step.depends_on == ["s4"]


def test_collect_required_facts_skips_rail_and_fetches_outbound_and_return_flights_for_lhasa():
    from agent.planning.models import StepStatus

    query = "出发地：广东省 / 深圳市\n\n目的地：拉萨。行期：2026-11-29至2026-12-02。4天。2人。"
    rail_calls: list[dict] = []
    flight_calls: list[dict] = []

    async def execute(name: str, args: dict, **_kwargs):
        if name == "data__amap_geocode":
            return {
                "ok": True,
                "tool": name,
                "data": {"geocodes": [{"location": "91.1721,29.6535", "city": "拉萨市"}]},
            }
        if name == "rail__get-tickets":
            rail_calls.append(dict(args))
            return {"ok": True, "tool": name, "data": "[]"}
        if name == "data__flyai_flights":
            flight_calls.append(dict(args))
            flights = (
                []
                if args.get("direct_only")
                else [
                    {
                        "airline": "西藏航空",
                        "flight_no": "TV9884" if args["origin"] == "深圳" else "TV9883",
                        "dep_time": "08:15" if args["origin"] == "深圳" else "15:10",
                        "arr_time": "14:20" if args["origin"] == "深圳" else "21:05",
                        "dep_airport": "宝安T3" if args["origin"] == "深圳" else "贡嘎T3",
                        "arr_airport": "贡嘎T3" if args["origin"] == "深圳" else "宝安T3",
                        "journey_type": "经停",
                        "duration_min": 365,
                        "price_cny": 1380.0,
                    }
                ]
            )
            env = {
                "ok": True,
                "tool": name,
                "data": {
                    "origin": args["origin"],
                    "destination": args["destination"],
                    "dep_date": args["dep_date"],
                    "flights": flights,
                },
            }
            execute.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": f"fly_{len(flight_calls)}",
                    "content": json.dumps(env, ensure_ascii=False),
                }
            )
            return env
        return {"ok": True, "tool": name, "data": {}}

    class _Registry:
        @staticmethod
        def get(name: str):
            return object() if name == "data__flyai_flights" else None

    execute.registry = _Registry()
    execute.messages = []
    execute.trace = None
    execute.guard = None

    # Even when a model plan still has a rail step and no flight step, research must skip rail and fetch both flight legs
    model_plan = TaskPlan(
        goal=query,
        steps=[
            PlanStep(id="s1", goal="查铁路", capability="rail"),
            PlanStep(id="s2", goal="查坐标", capability="geo"),
        ],
        constraints={
            "origin": "深圳市",
            "destination": "拉萨",
            "start_date": "2026-11-29",
            "end_date": "2026-12-02",
            "days": 4,
            "people": 2,
            "current_date": "2026-11-26",
        },
    )

    asyncio.run(collect_required_facts(query, model_plan, execute))

    assert rail_calls == []
    research_notes = model_plan.constraints.get("research_notes") or []
    assert not any("铁路" in note for note in research_notes)
    assert flight_calls == [
        {
            "origin": "深圳",
            "destination": "拉萨",
            "dep_date": "2026-11-29",
            "direct_only": True,
            "limit": 6,
        },
        {
            "origin": "深圳",
            "destination": "拉萨",
            "dep_date": "2026-11-29",
            "direct_only": False,
            "limit": 6,
        },
        {
            "origin": "拉萨",
            "destination": "深圳",
            "dep_date": "2026-12-02",
            "direct_only": True,
            "limit": 6,
        },
        {
            "origin": "拉萨",
            "destination": "深圳",
            "dep_date": "2026-12-02",
            "direct_only": False,
            "limit": 6,
        },
    ]

    # Also verify that when a flight step exists in the plan, mark("flight", True, ...) marks it done
    flight_calls.clear()
    execute.messages = []
    flight_plan = TaskPlan(
        goal=query,
        steps=[
            PlanStep(id="s1", goal="查坐标", capability="geo"),
            PlanStep(id="s2", goal="查航班", capability="flight"),
        ],
        constraints={
            "origin": "深圳市",
            "destination": "拉萨",
            "start_date": "2026-11-29",
            "end_date": "2026-12-02",
            "days": 4,
            "people": 2,
            "transport_mode": "flight",
            "current_date": "2026-11-26",
        },
    )
    asyncio.run(collect_required_facts(query, flight_plan, execute))
    flight_step = next(step for step in flight_plan.steps if step.capability == "flight")
    assert flight_step.status == StepStatus.done
    assert len(flight_calls) == 4
