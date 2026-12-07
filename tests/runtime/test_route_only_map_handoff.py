"""A saved Suzhou-shaped draft reaches bounded route evidence before repairs."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from agent.itinerary.rendering import submission_defaults
from agent.planning.models import PlanStep, StepStatus, TaskPlan
from agent.runtime import orchestrator
from agent.runtime.state import _PlanningOutcome
from agent.runtime.trace import Trace, replay
from agent.schemas import Itinerary
from tests.conftest import assistant_text, tool_call
from tests.runtime.test_loop import StubProvider, registry, spec


@pytest.fixture
def suzhou_draft():
    # Sanitized shape of 841ed528f7ab: one day, no hotel, two named attractions,
    # and no attached map places. Note bodies and optional train facts are omitted.
    return {
        "request_summary": {"origin": "上海", "destination": "苏州", "start_date": "2026-11-23",
                            "end_date": "2026-11-23", "travelers": 1, "budget_cny": 800,
                            "preferences": ["当天往返", "不住酒店"]},
        "days": [{"date": "2026-11-23", "items": [
            {"title": "拙政园", "kind": "attraction", "time_slot": "09:30-11:30", "duration_min": 120,
             "tips": "按实际开放及预约情况游览园林，安排为建议时段。", "source": {"kind": "inference"}},
            {"title": "午餐", "kind": "meal", "time_slot": "11:30-12:30", "duration_min": 60,
             "tips": "在附近按实际营业情况选择餐饮，费用未核验。", "source": {"kind": "inference"}},
            {"title": "平江路", "kind": "attraction", "time_slot": "13:00-15:00", "duration_min": 120,
             "tips": "根据体力在街区慢行，具体消费及开放事项待确认。", "source": {"kind": "inference"}},
        ]}],
        "transport": [], "unconfirmed": ["门票、预约、餐饮费用待核验；铁路仅有候选，尚未选定。"],
    }


def route_plan():
    return TaskPlan(goal="苏州当天往返", constraints={"start_date": "2026-11-23"}, steps=[
        PlanStep(id="s1", goal="核验地点", capability="geo", status=StepStatus.done, attempts=1),
        PlanStep(id="s2", goal="核验攻略", capability="search", status=StepStatus.done, attempts=1),
        PlanStep(id="s3", goal="查询往返铁路", capability="rail", status=StepStatus.done, attempts=1),
        PlanStep(id="s4", goal="核验接驳与景点间路线", capability="route", depends_on=["s1"]),
        PlanStep(id="s5", goal="核验天气", capability="weather", status=StepStatus.done, attempts=1),
    ])


def map_provider(*, route_available=True, route_failure=False):
    specs = [spec("data__amap_geocode", "geo", required=["address", "city"])]
    if route_available:
        specs.append(spec("data__amap_route", "route", required=["origin", "destination", "mode", "city"]))
    specs = [replace(item, kind="native") for item in specs]

    def answer(tool, args):
        if tool.capability == "geo":
            name = "拙政园" if "拙政园" in args["address"] else "平江路"
            return [{"name": name, "formatted_address": f"苏州市姑苏区{name}", "city": "苏州市",
                     "district": "姑苏区", "adcode": "320508", "level": "兴趣点",
                     "location": "120.629211,31.324194" if name == "拙政园" else "120.632339,31.318770"}]
        return {"mode": args["mode"], "routes": [{
            "duration_s": "600", "distance_m": "800", "walking_distance_m": "800", "fare_cny": "0",
            "steps": [{"instruction": "沿实际规划道路步行前往目的地", "duration_s": "600", "distance_m": "800"}],
            "segments": [{"walking": {"distance_m": "800", "duration_s": "600", "steps": [
                {"instruction": "沿实际规划道路步行前往目的地", "duration_s": "600", "distance_m": "800"},
            ]}, "buslines": []}], "geometry": args["origin"] + ";" + args["destination"],
        }]}

    class OfflineMaps(StubProvider):
        async def call(self, tool, args):
            if route_failure and tool.capability == "route":
                self.calls.append((tool.external_name, args))
                return {"ok": False, "tool": tool.external_name,
                        "error": {"code": "PROVIDER_ERROR", "message": "offline route unavailable"}}
            return await super().call(tool, args)

    return OfflineMaps(specs, answer)


async def run_saved_shape(draft, plan, provider, tmp_path, monkeypatch, fake_llm_factory, *, revision=None):
    first = tool_call("saved-suzhou-submit", "local__submit_answer", draft)

    async def planned(**_kwargs):
        if revision:
            candidate_id = _kwargs["setup"].candidates.save("saved-draft", submission_defaults(draft))
            first["tool_calls"][0]["function"] = {
                "name": "local__revise_answer", "arguments": json.dumps({
                    "candidate_id": candidate_id if revision == "known" else "unknown-candidate",
                    "changes": [{"path": "/unconfirmed", "value": [
                        *draft["unconfirmed"], "s4：接驳与景点间路线仍待系统地图补证，尚未核验。",
                    ]}],
                }),
            }
        return _PlanningOutcome(plan, True, {"geo", "route", "rail", "weather", "search"})

    monkeypatch.setattr(orchestrator, "_plan_phase", planned)
    llm = fake_llm_factory([
        (first, None),
        (assistant_text("保留尚未核验的信息。"), None),
    ])
    result = await orchestrator.run_agent(
        "2026年11月23日，从上海去苏州当天往返玩1天，1名成人，预算800元，不住酒店，想去拙政园和平江路。",
        registry=registry(provider), llm=llm, model="fake", max_steps=1, trace=Trace(trace_dir=str(tmp_path)),
    )
    return result, llm, replay(result["trace_path"])


@pytest.mark.asyncio
async def test_unattempted_route_only_saved_shape_reaches_real_map_executor(
    suzhou_draft, tmp_path, monkeypatch, fake_llm_factory,
):
    plan, provider = route_plan(), map_provider()
    before = deepcopy(suzhou_draft)
    result, llm, events = await run_saved_shape(suzhou_draft, plan, provider, tmp_path, monkeypatch, fake_llm_factory)

    assert any(name == "data__amap_route" for name, _ in provider.calls)
    assert any(e.get("label") == "正在补全地图地点和必要路线" for e in events)
    assert not any(e.get("error_message") == "计划仍有未覆盖项，请补取或写入 unconfirmed 后重新提交。" for e in events)
    assert suzhou_draft == before
    assert plan.steps[3].status == StepStatus.pending and plan.steps[3].attempts == 0
    assert len(llm.calls) == 1
    assert result["itinerary"]
    assert len(result["itinerary"]["map_places"]) >= 2
    assert any(leg["source"].get("evidence_id") for leg in result["itinerary"]["transport"]
               if leg["source"].get("tool") == "data__amap_route")


@pytest.mark.asyncio
@pytest.mark.parametrize("ledger", ["place_coverage", "inspiration_refs"])
async def test_model_supplied_place_ledger_does_not_block_route_handoff(
    suzhou_draft, tmp_path, monkeypatch, fake_llm_factory, ledger,
):
    suzhou_draft[ledger] = [{"name": "伪造地点", "status": "model-guessed"}]
    before = deepcopy(suzhou_draft)
    provider = map_provider()

    result, _, _ = await run_saved_shape(suzhou_draft, route_plan(), provider, tmp_path, monkeypatch, fake_llm_factory)

    assert any(name == "data__amap_route" for name, _ in provider.calls)
    assert result["itinerary"]["map_places"]
    assert not any(row.get("status") == "model-guessed" for row in result["itinerary"].get(ledger, []))
    assert suzhou_draft == before


@pytest.mark.asyncio
@pytest.mark.parametrize("identity", ["known", "unknown"])
async def test_revision_handoff_requires_a_resolvable_candidate_identity(
    suzhou_draft, tmp_path, monkeypatch, fake_llm_factory, identity,
):
    provider = map_provider()
    result, _, events = await run_saved_shape(
        suzhou_draft, route_plan(), provider, tmp_path, monkeypatch, fake_llm_factory, revision=identity,
    )

    assert any(name == "data__amap_route" for name, _ in provider.calls) is (identity == "known")
    if identity == "known":
        assert result["itinerary"]["map_places"]
    else:
        envelopes = [json.loads(m["content"]) for m in result["messages"] if m.get("role") == "tool"]
        assert any((e.get("error") or {}).get("code") == "CANDIDATE_INVALID" for e in envelopes)
        assert not any(e.get("label") == "正在补全地图地点和必要路线" for e in events)


@pytest.mark.asyncio
async def test_real_route_failure_stays_pending_after_handoff(
    suzhou_draft, tmp_path, monkeypatch, fake_llm_factory,
):
    provider = map_provider(route_failure=True)
    result, _, events = await run_saved_shape(suzhou_draft, route_plan(), provider, tmp_path, monkeypatch, fake_llm_factory)

    assert any(name == "data__amap_route" for name, _ in provider.calls)
    assert any(e.get("name") == "data__amap_route" and e.get("ok") is False for e in events)
    raw = result["itinerary"]
    assert not any(leg["source"].get("tool") == "data__amap_route" and leg["source"].get("evidence_id")
                   for leg in raw.get("transport", []))
    assert any("路线" in issue for issue in result.get("issues", []) + raw.get("unconfirmed", []))


@pytest.mark.asyncio
@pytest.mark.parametrize("gap", ["schema", "empty_days", "research", "failed_research", "missing_slot", "failed_route", "attempted_route", "no_route_tool", "no_geocoder", "mcp_maps"])
async def test_genuine_gaps_do_not_take_the_route_only_handoff(
    suzhou_draft, tmp_path, monkeypatch, fake_llm_factory, gap,
):
    plan = route_plan()
    if gap == "schema":
        suzhou_draft["days"] = "invalid"
    elif gap == "empty_days":
        suzhou_draft["days"] = []
    elif gap in {"research", "failed_research"}:
        plan.steps[1].status = StepStatus.pending if gap == "research" else StepStatus.failed
    elif gap == "missing_slot":
        plan.missing_slots = ["出发日期"]
    elif gap == "failed_route":
        plan.steps[3].status, plan.steps[3].attempts = StepStatus.failed, 1
    elif gap == "attempted_route":
        plan.steps[3].attempts = 1
    provider = map_provider(route_available=gap != "no_route_tool")
    if gap == "no_geocoder":
        provider._specs = [item for item in provider.specs() if item.capability != "geo"]
    elif gap == "mcp_maps":
        provider._specs = [replace(item, kind="mcp") for item in provider.specs()]
    _, _, events = await run_saved_shape(suzhou_draft, plan, provider, tmp_path, monkeypatch, fake_llm_factory)

    assert not provider.calls
    assert not any(e.get("label") == "正在补全地图地点和必要路线" for e in events)
    assert any(e.get("error_message") == "计划仍有未覆盖项，请补取或写入 unconfirmed 后重新提交。" for e in events)


def test_saved_shape_is_nonempty_and_structurally_valid(suzhou_draft):
    plan = Itinerary.model_validate(submission_defaults(suzhou_draft))
    assert len(plan.days) == 1
    assert len(plan.days[0].items) == 3
    assert plan.map_places == []
    assert not any(item.kind == "hotel" for item in plan.days[0].items)
