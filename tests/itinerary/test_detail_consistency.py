"""Selected evidence, transfer buffers and route details remain consistent."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.budget_provenance import _demote_conflicting_planning_formulas
from agent.itinerary.evidence import _amap_evidence
from agent.itinerary.pipeline import _verify_fact_sources
from agent.itinerary.quality import _transport_issues
from agent.itinerary.rail_preparation import (
    _prepare_rail_facts,
    _reconcile_roundtrip_rail_budget,
)
from agent.itinerary.repairs import (
    _apply_station_transfer_repairs,
    _apply_time_shift_repairs,
    normalize_self_arranged_payload,
)
from agent.itinerary.routes import (
    _bind_missing_amap_route_ids,
    normalize_station_transfer_endpoints,
)
from agent.itinerary.schedule import route_schedule_check
from agent.maps.enrichment import (
    _restore_demoted_route_legs,
    _reusable_generated_route,
    complete_map_evidence,
)
from agent.schemas import Itinerary, TransportItem
from tests.itinerary.test_budget_disclosure import _budget_case, _rail_evidence
from tests.itinerary.test_route_schedule import _planned


def test_executable_primary_transport_does_not_require_an_alternative():
    leg = TransportItem.model_validate({
        "mode": "walking", "from_name": "武侯祠出口", "to_name": "锦里入口",
        "summary": "从武侯祠出口步行前往锦里入口。", "departure_window": "14:00-14:15",
        "duration_min": 15, "source": {"kind": "inference"},
        "route_steps": [{"mode": "walking", "from_name": "武侯祠出口", "to_name": "锦里入口",
                         "instruction": "从出口步行前往入口，现场复核指引。", "source": {"kind": "inference"}}],
        "alternatives": [],
    })
    assert _transport_issues(leg, 0) == []
    leg.route_steps = []
    assert any("主方案" in issue for issue in _transport_issues(leg, 0))


def test_selecting_actual_train_replaces_stale_code_in_parent_and_step_mode():
    itinerary = _budget_case()
    messages = _rail_evidence(itinerary)
    leg = itinerary.transport[0]
    leg.mode, leg.summary = "G9999", "G9999次二等座156元/人。"
    leg.fare_cny = 156
    line = itinerary.budget_estimate.breakdown[0]
    line.amount_cny, line.unit_price_cny, line.quantity = 2838, 156, 2
    _prepare_rail_facts(itinerary, messages)
    assert leg.mode == "rail"
    assert leg.route_steps[0].mode == "rail"
    assert leg.route_steps[0].route_name == "G100"
    assert leg.route_steps[0].fare_cny == leg.fare_cny == 100
    issues = []
    _verify_fact_sources(itinerary, messages, issues)
    assert not any(issue.startswith("rail_fact_unverified:") for issue in issues)
    assert _reconcile_roundtrip_rail_budget(itinerary, messages)
    assert line.amount_cny == line.unit_price_cny * line.quantity == 480


@pytest.mark.parametrize("free_minutes,occupied,conflict", [
    (0, False, True), (4, False, True), (5, False, False), (10, False, False), (5, True, True),
])
def test_buffer_can_use_idle_time_outside_the_measured_transfer(free_minutes, occupied, conflict):
    end = 21 + free_minutes
    raw = _planned(next_start=f"10:{end:02d}-11:00", route_duration=21, next_fixed=True)
    raw["transport"][0]["mode"] = "walking"
    raw["days"][0]["items"].insert(1, {
        "title": "步行前往灵隐寺", "kind": "transport", "time_slot": "10:00-10:21",
        "duration_min": 21, "source": {"kind": "inference"},
    })
    if occupied:
        raw["days"][0]["items"].insert(2, {
            "title": "休息", "kind": "rest", "time_slot": "10:21-10:26", "source": {"kind": "inference"},
        })
    itinerary = Itinerary.model_validate(raw)
    before = itinerary.model_dump(mode="json")
    conflicts, _ = route_schedule_check(itinerary)
    assert bool([row for row in conflicts if row["code"] == "gap_insufficient"]) is conflict
    assert itinerary.model_dump(mode="json") == before


def test_idle_time_does_not_hide_an_explicit_window_shorter_than_actual_route():
    raw = _planned(next_start="11:00-12:00", route_duration=21)
    raw["transport"][0]["mode"] = "walking"
    raw["days"][0]["items"].insert(1, {
        "title": "步行前往灵隐寺", "kind": "transport", "time_slot": "10:00-10:20",
        "source": {"kind": "inference"},
    })
    conflicts, _ = route_schedule_check(Itinerary.model_validate(raw))
    assert conflicts[0]["available_min"] == 20


async def _completed_route(sample_itinerary, walking):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(origin=None, destination="杭州")
    raw["transport"] = []
    raw["days"] = [{"date": "2026-11-21", "items": [
        {"title": "西湖", "time_slot": "09:00-10:00", "source": {"kind": "inference"}},
        {"title": "孤山", "time_slot": "11:00-12:00", "source": {"kind": "inference"}},
    ]}]
    messages = []

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_geocode":
                first = "西湖" in args["address"]
                data = [{"name": "西湖" if first else "孤山", "level": "兴趣点",
                         "location": "120.15,30.25" if first else (
                             "120.16,30.25" if walking else "120.19,30.25")}]
            else:
                data = {"mode": args["mode"], "routes": [{"duration_s": 1200, "distance_m": 6000}]}
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({
                "ok": True, "tool": name, "data": data,
            }, ensure_ascii=False)})
        return results

    return await complete_map_evidence(raw, messages, execute), messages


@pytest.mark.asyncio
@pytest.mark.parametrize("walking", [True, False])
@pytest.mark.parametrize("missing", ["steps", "alternatives", "both"])
@pytest.mark.parametrize("missing_id", [False, True])
async def test_unique_existing_route_fills_only_missing_details_without_another_query(
    sample_itinerary, walking, missing, missing_id,
):
    raw, messages = await _completed_route(sample_itinerary, walking)
    leg = raw["transport"][0]
    expected_id = leg["source"]["evidence_id"]
    leg["summary"] = "原方案保留，仅补缺少的执行说明。"
    leg["source"]["note"] = "路线返回1200秒、6000米"
    if missing_id:
        leg["source"]["evidence_id"] = None
    if missing in {"steps", "both"}:
        leg["route_steps"] = []
    if missing in {"alternatives", "both"}:
        leg["alternatives"] = []
    before = deepcopy(raw)

    async def no_query(calls):
        pytest.fail("Already selected exact evidence must not be queried again")

    completed = await complete_map_evidence(raw, messages, no_query)
    assert len(completed["transport"]) == 1
    actual = completed["transport"][0]
    assert actual["route_steps"] and actual["alternatives"]
    for field in leg.keys() - {"route_steps", "alternatives", "source"}:
        assert actual[field] == leg[field]
    assert actual["source"] == {**leg["source"], "evidence_id": expected_id}
    assert not _transport_issues(TransportItem.model_validate(actual), 0)
    if missing == "alternatives":
        assert actual["route_steps"] == leg["route_steps"]
    if missing == "steps":
        assert actual["alternatives"] == leg["alternatives"]
    checked = Itinerary.model_validate(completed)
    issues = []
    _verify_fact_sources(checked, messages, issues)
    assert checked.transport[0].route_steps[0].source.kind == "tool"
    assert not any("transport[0]" in issue for issue in issues)
    repeated = await complete_map_evidence(completed, messages, no_query)
    assert repeated["transport"] == completed["transport"]
    assert raw == before


@pytest.mark.asyncio
async def test_missing_route_id_is_bound_before_fact_validation_can_demote_the_route(sample_itinerary):
    raw, messages = await _completed_route(sample_itinerary, False)
    parent = raw["transport"][0]
    expected_id = parent["source"]["evidence_id"]
    parent["source"]["evidence_id"] = None
    parent["route_steps"], parent["alternatives"] = [], []
    checked = Itinerary.model_validate(raw)
    issues = []
    _verify_fact_sources(checked, messages, issues)
    assert checked.transport[0].source.evidence_id == expected_id
    assert checked.transport[0].source.kind == "tool"
    assert checked.transport[0].duration_min == 20
    assert not any("transport[0]" in issue for issue in issues)


@pytest.mark.asyncio
async def test_route_measurements_stated_in_summary_can_bind_one_saved_result(sample_itinerary):
    raw, messages = await _completed_route(sample_itinerary, False)
    parent = raw["transport"][0]
    expected_id = parent["source"]["evidence_id"]
    parent["source"].update(evidence_id=None, note="路线结果已外置，分步尚未读取")
    parent["summary"] = "已查询公交总耗时1200秒、6公里，具体步骤待补齐。"
    parent["route_steps"], parent["alternatives"] = [], []
    for field in ("duration_min", "distance_km", "fare_cny"):
        parent[field] = None
    checked = Itinerary.model_validate(raw)
    _bind_missing_amap_route_ids(checked, messages)
    assert checked.transport[0].source.evidence_id == expected_id

    async def no_query(calls):
        pytest.fail("Summary already selects one saved route")

    completed = await complete_map_evidence(raw, messages, no_query)
    assert len(completed["transport"]) == 1
    assert completed["transport"][0]["duration_min"] == 20
    assert completed["transport"][0]["distance_km"] == 6
    assert completed["transport"][0]["fare_cny"] is None


def test_conflicting_planning_formula_keeps_subtotal_and_clears_only_uncertain_unit_price():
    item = _budget_case()
    line = item.budget_estimate.breakdown[0]
    line.amount_cny, line.unit_price_cny, line.quantity, line.unit = 2838, 156, 3, "人"
    changed = _demote_conflicting_planning_formulas(item, [])
    assert changed == [line.item]
    assert line.amount_cny == 2838
    assert line.unit_price_cny is None and line.quantity == 3 and line.unit == "人"
    assert "待重新核算" in (line.basis or "")
    assert any("保留原小计" in note for note in item.unconfirmed)


def test_verified_rail_formula_is_not_demoted():
    item = _budget_case()
    messages = _rail_evidence(item)
    line = item.budget_estimate.breakdown[0]
    line.amount_cny, line.unit_price_cny, line.quantity = 480, 40, 2
    assert _demote_conflicting_planning_formulas(item, messages) == []
    assert line.amount_cny == 480 and line.unit_price_cny == 40


@pytest.mark.asyncio
async def test_stale_demoted_route_placeholder_is_removed_after_exact_route_is_kept(sample_itinerary):
    raw, messages = await _completed_route(sample_itinerary, False)
    parent = raw["transport"][0]
    raw["transport"].append({
        "mode": parent["mode"], "from_name": parent["from_name"], "to_name": parent["to_name"],
        "day_index": None, "summary": "此交通段未能绑定到对应起终点的地图路线，待核验。",
        "route_steps": [{"mode": "transit", "from_name": parent["from_name"], "to_name": parent["to_name"],
                         "instruction": "旧占位待核验", "source": {"kind": "knowledge"}}],
        "source": {"kind": "knowledge", "note": "路线查询端点与此交通段不匹配；该段待核验。"},
    })

    async def no_query(calls):
        pytest.fail("The exact saved route should be reused")

    completed = await complete_map_evidence(raw, messages, no_query)
    legs = [leg for leg in completed["transport"] if leg["from_name"] == parent["from_name"]
            and leg["to_name"] == parent["to_name"]]
    assert len(legs) == 1
    assert legs[0]["route_steps"] and legs[0]["alternatives"]


@pytest.mark.asyncio
async def test_demoted_route_is_restored_only_from_one_exact_saved_response(sample_itinerary):
    raw, messages = await _completed_route(sample_itinerary, False)
    parent = raw["transport"][0]
    parent.update(duration_min=None, distance_km=None, fare_cny=None, route_steps=[], alternatives=[])
    parent["source"] = {"kind": "knowledge", "note": "路线查询端点与此交通段不匹配；该段待核验。"}
    itinerary = Itinerary.model_validate(raw)
    _restore_demoted_route_legs(itinerary, messages)
    assert itinerary.transport[0].source.kind == "tool"
    assert itinerary.transport[0].source.evidence_id
    assert itinerary.transport[0].duration_min == 20
    assert itinerary.transport[0].route_steps and itinerary.transport[0].alternatives


def test_self_arranged_repair_normalizes_model_arrays_without_dropping_verified_facts():
    payload = {
        "transport": [{
            "status": "self_arranged", "mode": "transit", "from_name": "西湖", "to_name": "孤山",
            "departure_window": "10:00-11:00", "route_steps": [{"mode": "transit"}],
            "alternatives": [{"mode": "taxi"}], "source": {"kind": "inference"},
        }, {
            "status": "self_arranged", "mode": "transit", "from_name": "西湖", "to_name": "杭州东站",
            "departure_window": "18:00-19:00", "route_steps": [{"mode": "transit"}],
            "alternatives": [], "duration_min": 20,
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route"},
        }],
        "days": [{"items": [{"title": "接驳", "transfer_status": "pending"}]}],
    }
    normalized = normalize_self_arranged_payload(payload)
    assert normalized["transport"][0]["status"] == "self_arranged"
    assert normalized["transport"][0]["route_steps"] == []
    assert normalized["transport"][0]["alternatives"] == []
    assert normalized["transport"][1]["status"] == "pending"
    assert normalized["transport"][1]["route_steps"]
    assert normalized["days"][0]["items"][0]["transfer_status"] is None


def test_unverified_local_route_uses_manual_transfer_marker_after_demotion():
    payload = {
        "transport": [{
            "status": "verified", "mode": "transit", "from_name": "成都东站",
            "to_name": "人民公园", "departure_window": "11:50-12:00",
            "route_steps": [{"mode": "transit", "from_name": "成都东站", "to_name": "人民公园"}],
            "source": {"kind": "knowledge", "note": "路线查询端点与此交通段不匹配；该段待核验。"},
        }],
    }
    normalized = normalize_self_arranged_payload(payload)
    leg = normalized["transport"][0]
    assert leg["status"] == "self_arranged"
    assert leg["source"]["note"] == "本地接驳的自由安排窗口；不是已核验路线。"
    assert leg["route_steps"] == [] and leg["alternatives"] == []


@pytest.mark.parametrize("window", [None, "12:00-13:00"])
def test_pending_manual_route_does_not_require_invented_steps(window):
    leg = TransportItem.model_validate({
        "status": "pending", "mode": "self_arranged", "from_name": "西湖", "to_name": "孤山",
        "departure_window": window, "summary": "自行安排，具体窗口、路线、耗时和费用待确认。",
        "source": {"kind": "inference"},
    })
    assert _transport_issues(leg, 0) == []


def test_pending_manual_label_cannot_hide_tool_route_details():
    leg = TransportItem.model_validate({
        "status": "pending", "mode": "self_arranged", "from_name": "西湖", "to_name": "孤山",
        "summary": "实际路线必须继续核验。", "duration_min": 30,
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "real-route"},
    })
    assert any("主方案" in issue for issue in _transport_issues(leg, 0))


def test_locked_departure_repair_compresses_latest_activity_when_target_is_at_floor():
    payload = {
        "days": [{"items": []}, {"items": [
            {"title": "游览", "kind": "activity", "time_slot": "16:00-18:00", "source": {"kind": "inference"}},
            {"title": "晚餐", "kind": "activity", "time_slot": "18:00-20:00", "source": {"kind": "inference"}},
        ]}],
        "transport": [{
            "mode": "rail", "from_name": "成都东站", "to_name": "重庆西站",
            "departure_window": "18:57-20:05", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train"},
        }],
    }
    _apply_time_shift_repairs(payload, [{
        "code": "departure_before_activity_end", "path": "/days/1/items/1/time_slot",
        "deficit_min": 73, "evidence_id": "train",
    }])
    assert payload["days"][1]["items"][1]["time_slot"] == "18:00-18:47"


def test_locked_arrival_repair_shifts_unlocked_activities_together():
    payload = {
        "days": [{"items": [
            {"title": "抵达后游览", "kind": "activity", "time_slot": "09:00-10:00", "source": {"kind": "inference"}},
            {"title": "午餐", "kind": "meal", "time_slot": "10:00-11:00", "source": {"kind": "inference"}},
        ]}],
        "transport": [],
    }
    _apply_time_shift_repairs(payload, [{
        "code": "arrival_after_activity", "path": "/days/0/items/0/time_slot", "deficit_min": 60,
    }])
    assert [item["time_slot"] for item in payload["days"][0]["items"]] == ["10:00-11:00", "11:00-12:00"]


def test_manual_return_transfer_uses_verified_train_station_endpoint():
    payload = {"transport": [{
        "status": "self_arranged", "mode": "self_arranged", "from_name": "西湖",
        "to_name": "杭州东站出发至上海松江站", "departure_window": "18:00-19:00",
        "source": {"kind": "inference"}, "route_steps": [], "alternatives": [],
    }]}
    _apply_station_transfer_repairs(payload, [{
        "code": "station_transfer_destination_mismatch", "path": "/transport/0/to_name",
        "actual": "杭州东站出发至上海松江站", "expected": "杭州东站",
    }])
    assert payload["transport"][0]["to_name"] == "杭州东站"


def test_station_endpoint_normalization_updates_generated_activity_title():
    payload = {
        "answer": "杭州返程安排",
        "request_summary": {"destination": "杭州"},
        "days": [{"date": "2026-11-22", "items": [{
            "title": "杭州东站出发至上海松江站", "kind": "rail", "time_slot": "19:00-20:00",
            "source": {"kind": "inference"},
        }]}],
        "transport": [{
            "status": "verified", "mode": "train", "from_name": "杭州东站",
            "to_name": "上海松江站", "departure_window": "19:49-20:33",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train"},
        }, {
            "status": "self_arranged", "mode": "self_arranged", "from_name": "西湖",
            "to_name": "杭州东站出发至上海松江站", "day_index": 0,
            "departure_window": "18:00-19:49", "source": {"kind": "inference"},
        }],
    }
    itinerary = Itinerary.model_validate(payload)
    normalize_station_transfer_endpoints(itinerary)
    assert itinerary.transport[1].to_name == "杭州东站"
    assert itinerary.days[0].items[0].title == "杭州东站（返程）"


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["ambiguous", "wrong_endpoint", "missing_result"])
async def test_missing_details_cannot_select_ambiguous_or_unbound_evidence(sample_itinerary, invalid):
    raw, messages = await _completed_route(sample_itinerary, False)
    leg = raw["transport"][0]
    leg["route_steps"] = []
    leg["source"]["note"] = "路线返回1200秒、6000米"
    route_id = leg["source"]["evidence_id"]
    if invalid == "ambiguous":
        result = next(m for m in messages if m.get("tool_call_id") == route_id)
        data = json.loads(result["content"])
        data["data"]["routes"] *= 2
        result["content"] = json.dumps(data)
    elif invalid == "wrong_endpoint":
        call = next(c for m in messages for c in m.get("tool_calls", []) if c["id"] == route_id)
        args = json.loads(call["function"]["arguments"])
        args["origin"] = "120.5,30.5"
        call["function"]["arguments"] = json.dumps(args)
    else:
        messages[:] = [m for m in messages if m.get("tool_call_id") != route_id]
    assert _reusable_generated_route(TransportItem.model_validate(leg), Itinerary.model_validate(raw), messages) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [
    "ambiguous", "wrong_endpoint", "missing_result", "duplicate_call", "duplicate_result",
    "foreign_id", "no_measurement", "wrong_duration", "wrong_fare", "inference",
])
async def test_omitted_route_id_requires_one_exact_evidence_candidate(sample_itinerary, invalid):
    raw, messages = await _completed_route(sample_itinerary, False)
    parent = raw["transport"][0]
    route_id = parent["source"]["evidence_id"]
    parent["source"]["evidence_id"] = "foreign" if invalid == "foreign_id" else None
    parent["route_steps"], parent["alternatives"] = [], []
    call = next(c for m in messages for c in m.get("tool_calls", []) if c["id"] == route_id)
    result = next(m for m in messages if m.get("tool_call_id") == route_id)
    if invalid == "ambiguous":
        data = json.loads(result["content"])
        data["data"]["routes"] *= 2
        result["content"] = json.dumps(data)
    elif invalid == "wrong_endpoint":
        args = json.loads(call["function"]["arguments"])
        args["origin"] = "120.5,30.5"
        call["function"]["arguments"] = json.dumps(args)
    elif invalid == "missing_result":
        messages.remove(result)
    elif invalid == "duplicate_call":
        messages.append({"role": "assistant", "tool_calls": [deepcopy(call)]})
    elif invalid == "duplicate_result":
        messages.append(deepcopy(result))
    elif invalid == "no_measurement":
        for field in ("duration_min", "distance_km", "fare_cny"):
            parent[field] = None
        parent["source"]["note"], parent["summary"] = "", "公共交通待查询"
    elif invalid == "wrong_duration":
        parent["duration_min"] = 21
    elif invalid == "wrong_fare":
        parent["fare_cny"] = 100
    elif invalid == "inference":
        parent["source"]["kind"] = "inference"
    checked = Itinerary.model_validate(raw)
    before = checked.model_dump(mode="json")
    _bind_missing_amap_route_ids(checked, messages)
    assert checked.model_dump(mode="json") == before


@pytest.mark.asyncio
async def test_summary_step_verification_rejects_altered_duration_and_new_line_claim(sample_itinerary):
    raw, messages = await _completed_route(sample_itinerary, False)
    step = Itinerary.model_validate(raw).transport[0].route_steps[0]
    result = next(m for m in messages if m.get("tool_call_id") == step.source.evidence_id)
    data = json.dumps(json.loads(result["content"])["data"])
    assert _amap_evidence(step, data)
    step.duration_min = 21
    assert not _amap_evidence(step, data)
    step.duration_min = 20
    step.route_name = "地铁999号线"
    assert not _amap_evidence(step, data)
    step.route_name = None
    step.time_window = "09:00-09:20"
    assert not _amap_evidence(step, data)
