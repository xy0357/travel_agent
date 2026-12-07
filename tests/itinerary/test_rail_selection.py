"""Regressions for selecting a real train after an unsupported choice is demoted."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from agent.itinerary.evidence import _bind_rail_candidate
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.rail_selection import ordered_rail_candidates
from agent.itinerary.repairs import RepairState
from agent.itinerary.schedule import _rail_fact_result_is_unique, required_transport
from agent.runtime.orchestrator import (
    _auto_select_changed_station_rail,
    _auto_select_existing_station_rail,
    _rail_repair_fingerprint,
)
from agent.schemas import Itinerary, TransportItem
from tests.conftest import tool_call


@pytest.fixture
def rail_case(sample_itinerary):
    fixture = json.loads(
        (Path(__file__).parents[1] / "fixtures" / "p088_hangzhou_rail_redacted.json").read_text(encoding="utf-8")
    )
    query = "2026年11月7日至11月8日，从上海到杭州往返，3人，预算5000元。"
    requests = [{"role": "user", "content": query}]
    messages = deepcopy(requests)
    for index, exchange in enumerate(fixture["queries"]):
        call_id = f"rail-{index}"
        messages.extend([
            tool_call(call_id, "rail__get-tickets", exchange["arguments"]),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": exchange["rows"],
            }, ensure_ascii=False)},
        ])
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(
        origin="上海", destination="杭州", start_date="2026-11-07", end_date="2026-11-08",
        travelers=3, budget_cny=5000,
    )
    raw["days"][0]["date"] = "2026-11-07"
    raw["days"].append(deepcopy(raw["days"][0]))
    raw["days"][1]["date"] = "2026-11-08"
    raw["days"][1]["items"][0].update(title="雷峰塔", time_slot="10:00-12:00")
    raw["transport"] = [
        {"mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站",
         "day_index": 0, "summary": "G219次，07:04-07:49，二等座78元/人。",
         "departure_window": "07:04-07:49", "duration_min": 45, "fare_cny": 78,
         "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-0"},
         "route_steps": [{"mode": "rail", "from_name": "上海虹桥站", "to_name": "杭州东站",
                          "route_name": "G219", "time_window": "07:04-07:49",
                          "duration_min": 45, "fare_cny": 78, "instruction": "乘坐G219次列车二等座前往杭州东站。",
                          "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-0"}}]},
        {"mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站",
         "day_index": 1, "summary": "返程铁路待核验", "source": {"kind": "knowledge"}},
    ]
    raw["budget_estimate"] = {"total_cny": 1000, "breakdown": [
        {"item": "往返铁路", "amount_cny": 200}, {"item": "其他旅行费用", "amount_cny": 800},
    ]}
    from agent.maps.places import attach_map_places

    for name, coordinate, kind in (
        ("西湖", "120.14,30.25", "风景名胜;景区"),
        ("雷峰塔", "120.14,30.23", "风景名胜;景区"),
        ("杭州东站", "120.21,30.29", "交通设施服务;火车站;火车站"),
    ):
        call_id = "geo-" + name
        messages.extend([
            tool_call(call_id, "data__amap_geocode", {"address": name, "city": "杭州"}),
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps({
                "ok": True, "tool": "data__amap_geocode", "data": [{
                    "name": name, "formatted_address": "杭州市西湖区" + name,
                    "location": coordinate, "level": "兴趣点", "type": kind,
                }],
            }, ensure_ascii=False)},
        ])
    mapped = Itinerary.model_validate(raw)
    mapped.transport_coverage = required_transport(mapped)
    attach_map_places(mapped, messages)
    place_ids = {place.name: place.id for place in mapped.map_places}
    args = {"origin": "120.14,30.23", "destination": "120.21,30.29", "mode": "transit", "city": "杭州"}
    messages.extend([
        tool_call("transfer-return", "data__amap_route", args),
        {"role": "tool", "tool_call_id": "transfer-return", "content": json.dumps({
            "ok": True, "tool": "data__amap_route", "data": {"mode": "transit", "routes": [{
                "duration_s": 1800, "distance_m": 10000, "fare_cny": 5, "walking_distance_m": 200,
            }]},
        }, ensure_ascii=False)},
    ])
    mapped.transport.append(TransportItem.model_validate({
        "mode": "transit", "from_name": "雷峰塔", "to_name": "杭州东站", "day_index": 1,
        "from_place_id": place_ids["雷峰塔"], "to_place_id": place_ids["杭州东站"],
        "duration_min": 30, "distance_km": 10, "fare_cny": 5,
        "summary": "从雷峰塔乘公共交通前往杭州东站，票价待出行前复核。",
        "departure_window": "第2天，游览雷峰塔后",
        "route_steps": [{"mode": "transit", "from_name": "雷峰塔", "to_name": "杭州东站",
                         "instruction": "按照核验的公共交通路线前往杭州东站。", "source": {"kind": "inference"}}],
        "alternatives": [{"mode": "taxi", "from_name": "雷峰塔", "to_name": "杭州东站",
                          "instruction": "必要时查询出租车作为备选交通方式。", "source": {"kind": "inference"}}],
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "transfer-return",
                   "note": "查询返回 1800 秒、10000 米"},
    }))
    raw = mapped.model_dump(mode="json")
    finalized, issues = finalize_output(raw, messages, render_answer=True)
    return finalized, issues, query, messages, requests


def test_p088_available_return_is_selected_atomically(rail_case):
    itinerary, issues, query, messages, requests = rail_case
    before = deepcopy(itinerary)
    selected = _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=messages, request_messages=requests, render_answer=True,
    )

    assert selected is not None
    result, result_issues, checked = selected
    leg = result["transport"][1]
    assert checked["valid"]
    assert (leg["from_name"], leg["to_name"]) == ("杭州东站", "上海虹桥站")
    assert leg["departure_window"] == "18:40-19:25"
    assert leg["fare_cny"] == 87
    assert leg["source"]["evidence_id"] == "rail-1"
    assert leg["route_steps"][0]["route_name"] == "G248"
    assert result["budget_estimate"]["breakdown"][0]["amount_cny"] == 495
    assert result["budget_estimate"]["total_cny"] == 1295
    assert not any(issue.startswith("rail_fact_unverified:") for issue in result_issues)
    assert itinerary == before
    assert _auto_select_existing_station_rail(
        result, result_issues, query=query, messages=messages,
        request_messages=requests, render_answer=True,
    ) is None


def test_city_level_rail_placeholder_selects_exact_station_candidate(rail_case):
    itinerary, issues, query, messages, requests = rail_case
    itinerary["transport"][0].update(
        from_name="上海（出发站待选）",
        to_name="杭州（到达站待选）",
        day_index=0,
        departure_window=None,
        duration_min=None,
        fare_cny=None,
        summary="真实车次、方向、时刻和票价未能绑定到同一条铁路结果，待核验。",
        route_steps=[],
        source={"kind": "knowledge", "note": "未找到可核验的来源；此项仅作规划建议。"},
    )

    selected = _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=messages,
        request_messages=requests, render_answer=True,
    )

    assert selected is not None
    leg = selected[0]["transport"][0]
    assert (leg["from_name"], leg["to_name"]) == ("上海虹桥站", "杭州东站")
    assert leg["source"]["evidence_id"] == "rail-0"


@pytest.mark.parametrize("blocked", [None, "many_early", "locked_train", "no_transfer", "sold_out", "over_budget"])
def test_verified_return_conflict_tries_a_real_later_train(rail_case, blocked):
    from agent.itinerary.validation import check_itinerary

    itinerary, issues, query, messages, requests = rail_case
    selected = _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=messages, request_messages=requests,
        render_answer=True,
    )
    assert selected is not None
    draft, issues, _ = selected
    draft["days"][1]["items"][0].update(
        time_slot="18:20-18:50", duration_min=30, fixed_time=True,
    )
    assert [error["code"] for error in check_itinerary(
        draft, query=query, messages=messages,
    )["field_errors"]] == ["departure_before_activity_end"]
    if blocked == "locked_train":
        requests = [{"role": "user", "content": query + "返程已订G248，不要换车。"}]
    elif blocked == "no_transfer":
        draft["transport"] = [leg for leg in draft["transport"] if leg["mode"] != "transit"]
    elif blocked in {"sold_out", "over_budget"}:
        response = next(row for row in messages if row.get("tool_call_id") == "rail-1")
        envelope = json.loads(response["content"])
        candidate = next(row for row in envelope["data"] if row["start_train_code"] == "G7562")
        candidate["prices"][0]["num" if blocked == "sold_out" else "price"] = "无" if blocked == "sold_out" else 5000
        response["content"] = json.dumps(envelope, ensure_ascii=False)
    elif blocked == "many_early":
        response = next(row for row in messages if row.get("tool_call_id") == "rail-1")
        envelope = json.loads(response["content"])
        for code, start, end in [("G250", "18:46", "19:31"), ("G252", "18:47", "19:32")]:
            candidate = deepcopy(envelope["data"][0])
            candidate.update(start_train_code=code, start_time=start, arrive_time=end)
            envelope["data"].append(candidate)
        response["content"] = json.dumps(envelope, ensure_ascii=False)
    before = deepcopy(draft)

    repaired = _auto_select_existing_station_rail(
        draft, issues, query=query, messages=messages, request_messages=requests,
        render_answer=True,
    )

    assert draft == before
    if blocked not in {None, "many_early"}:
        assert repaired is None
    else:
        assert repaired is not None
        result, _, checked = repaired
        assert checked["valid"]
        assert result["transport"][1]["departure_window"] == "19:38-20:23"
        assert result["transport"][1]["route_steps"][0]["route_name"] == "G7562"
        assert result["days"][1]["items"][0]["time_slot"] == "18:20-18:50"


def test_externalized_large_rail_result_remains_available_for_verified_selection(rail_case, tmp_path, monkeypatch):
    from agent.integrations.registry import post_process
    from agent.schemas import ToolSpec

    monkeypatch.chdir(tmp_path)
    itinerary, issues, query, messages, requests = rail_case
    rail_result = next(row for row in messages if row.get("tool_call_id") == "rail-1")
    envelope = json.loads(rail_result["content"])
    for row in envelope["data"]:
        for price in row["prices"]:
            price.update(short="x" * 1200, seat_type_code="O")
    spec = ToolSpec(external_name="rail__get-tickets", kind="mcp", namespace="rail",
                    real_name="get-tickets", description="rail", parameters={"type": "object"},
                    max_result_chars=2000)
    normalized = post_process(envelope, spec)
    assert isinstance(normalized["data"], list) and "raw_ref" in normalized["meta"]
    rail_result["content"] = json.dumps(normalized, ensure_ascii=False)

    selected = _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=messages, request_messages=requests, render_answer=True,
    )
    assert selected is not None
    assert selected[0]["transport"][1]["route_steps"][0]["route_name"] == "G248"
    assert selected[0]["transport"][1]["source"]["evidence_id"] == "rail-1"


def test_rail_repair_budget_is_shared_and_repeated_input_does_not_consume_a_round(rail_case):
    itinerary, _, _, messages, requests = rail_case
    state = RepairState()
    first = _rail_repair_fingerprint(itinerary, messages, requests)
    unrelated = messages + [{"role": "assistant", "content": "继续检查"}]
    assert _rail_repair_fingerprint(itinerary, unrelated, requests) == first
    assert state.begin_rail_repair(first)
    assert not state.begin_rail_repair(first)

    changed = deepcopy(itinerary)
    changed["request_summary"]["budget_cny"] += 100
    second = _rail_repair_fingerprint(changed, messages, requests)
    assert second != first and state.begin_rail_repair(second)
    changed["request_summary"]["budget_cny"] += 100
    assert not state.begin_rail_repair(_rail_repair_fingerprint(changed, messages, requests))


def test_rail_repair_fingerprint_changes_with_candidate_evidence(rail_case):
    itinerary, _, _, messages, requests = rail_case
    changed = deepcopy(messages)
    result = next(row for row in changed if row.get("tool_call_id") == "rail-1")
    envelope = json.loads(result["content"])
    envelope["data"][0]["prices"][0]["num"] = "无"
    result["content"] = json.dumps(envelope, ensure_ascii=False)
    assert _rail_repair_fingerprint(itinerary, changed, requests) != _rail_repair_fingerprint(
        itinerary, messages, requests
    )


def test_missing_return_is_synthesized_and_selected_only_after_transfer_validation(rail_case):
    itinerary, _, query, messages, requests = rail_case
    draft = deepcopy(itinerary)
    draft["transport"].pop(1)
    updated_messages = deepcopy(messages)
    updated_messages[0]["content"] += "去返程均乘坐二等座。"
    updated_requests = deepcopy(requests)
    updated_requests[0]["content"] += "去返程均乘坐二等座。"
    pending, issues = finalize_output(draft, updated_messages, render_answer=True)
    returns = [
        leg for leg in pending["transport"]
        if leg["mode"] == "rail" and leg["day_index"] == 1
    ]
    assert len(returns) == 1 and returns[0]["source"]["kind"] == "knowledge"

    selected = _auto_select_existing_station_rail(
        pending, issues, query=query, messages=updated_messages,
        request_messages=updated_requests, render_answer=True,
    )
    assert selected is not None
    returns = [
        leg for leg in selected[0]["transport"]
        if leg["mode"] == "rail" and leg["day_index"] == 1
    ]
    assert len(returns) == 1 and returns[0]["route_steps"][0]["route_name"] == "G248"


def test_absent_roundtrip_directions_are_pending_and_idempotent(rail_case):
    itinerary, _, _, messages, _ = rail_case
    draft = deepcopy(itinerary)
    draft["transport"] = [leg for leg in draft["transport"] if leg["mode"] != "rail"]
    updated_messages = deepcopy(messages)
    updated_messages[0]["content"] += "去返程均乘坐铁路。"

    pending, _ = finalize_output(draft, updated_messages, render_answer=True)
    again, _ = finalize_output(pending, updated_messages, render_answer=True)
    for result in (pending, again):
        rail = [leg for leg in result["transport"] if leg["mode"] == "rail"]
        assert len(rail) == 2
        assert {(leg["from_name"], leg["to_name"]) for leg in rail} == {("上海", "杭州"), ("杭州", "上海")}
        assert all(leg["source"]["kind"] == "knowledge" and not leg["source"]["evidence_id"] for leg in rail)
        assert all(not leg["departure_window"] and not leg["route_steps"] for leg in rail)
        assert any("去程铁路尚未选择" in note for note in result["unconfirmed"])
        assert any("返程铁路尚未选择" in note for note in result["unconfirmed"])


@pytest.mark.parametrize("query", ["从上海到杭州只安排去程高铁。", "从上海到杭州往返，不指定交通方式。"])
def test_no_placeholder_without_an_explicit_roundtrip_rail_request(rail_case, query):
    itinerary, _, _, messages, _ = rail_case
    draft = deepcopy(itinerary)
    draft["transport"] = [leg for leg in draft["transport"] if leg["mode"] != "rail"]
    updated_messages = deepcopy(messages)
    updated_messages[0]["content"] = query
    result, _ = finalize_output(draft, updated_messages, render_answer=True)
    assert not any(leg["mode"] == "rail" for leg in result["transport"])


@pytest.mark.asyncio
async def test_absent_outbound_can_be_selected_after_station_transfer_is_rebuilt(rail_case, monkeypatch):
    from types import SimpleNamespace

    itinerary, _, query, messages, requests = rail_case
    draft = deepcopy(itinerary)
    draft["transport"] = [leg for leg in draft["transport"] if not (leg["mode"] == "rail" and leg["day_index"] == 0)]
    updated_messages, updated_requests = deepcopy(messages), deepcopy(requests)
    updated_messages[0]["content"] += "去返程均乘坐铁路。"
    updated_requests[0]["content"] += "去返程均乘坐铁路。"
    pending, issues = finalize_output(draft, updated_messages, render_answer=True)
    calls = []

    async def complete(raw, trial_messages, *_args):
        calls.append(True)
        mapped = Itinerary.model_validate(raw)
        places = {place.name: place.id for place in mapped.map_places}
        args = {"origin": "120.21,30.29", "destination": "120.14,30.25", "mode": "transit", "city": "杭州"}
        trial_messages.extend([
            tool_call("new-arrival", "data__amap_route", args),
            {"role": "tool", "tool_call_id": "new-arrival", "content": json.dumps({
                "ok": True, "tool": "data__amap_route", "data": {"mode": "transit", "routes": [{
                    "duration_s": 1800, "distance_m": 10000, "fare_cny": 5, "walking_distance_m": 200,
                }]},
            }, ensure_ascii=False)},
        ])
        mapped.transport.append(TransportItem.model_validate({
            "mode": "transit", "from_name": "杭州东站", "to_name": "西湖", "day_index": 0,
            "from_place_id": places["杭州东站"], "to_place_id": places["西湖"],
            "duration_min": 30, "distance_km": 10, "fare_cny": 5,
            "summary": "按实际查询结果从杭州东站前往西湖。", "departure_window": "到站后",
            "route_steps": [{"mode": "transit", "from_name": "杭州东站", "to_name": "西湖",
                             "instruction": "按照核验的公共交通路线前往西湖。", "source": {"kind": "inference"}}],
            "alternatives": [{"mode": "taxi", "from_name": "杭州东站", "to_name": "西湖",
                              "instruction": "必要时查询出租车作为备选交通方式。", "source": {"kind": "inference"}}],
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "new-arrival",
                       "note": "查询返回 1800 秒、10000 米"},
        }))
        mapped.transport_coverage = required_transport(mapped)
        return mapped.model_dump(mode="json")

    monkeypatch.setattr("agent.runtime.orchestrator._complete_itinerary_map", complete)
    selected = await _auto_select_changed_station_rail(
        pending, issues, query=query, messages=updated_messages, request_messages=updated_requests,
        registry=SimpleNamespace(get=lambda _name: object()), trace=None,
        guard=SimpleNamespace(remaining_s=lambda: 200), step=1, render_answer=True,
    )
    assert calls == [True]
    assert selected is not None
    outbound = next(leg for leg in selected[0]["transport"] if leg["mode"] == "rail" and leg["day_index"] == 0)
    assert outbound["route_steps"][0]["route_name"] == "G219"
    assert outbound["source"]["evidence_id"] == "rail-0"
    assert any(leg["day_index"] == 0 and leg["duration_min"] == 30
               and leg["from_name"] == "杭州东站" and leg["source"]["evidence_id"] == "new-arrival"
               for leg in selected[0]["transport"])
    assert not any("去程铁路尚未选择" in note for note in selected[0]["unconfirmed"])


@pytest.mark.asyncio
async def test_absent_outbound_without_verified_transfer_remains_pending(rail_case, monkeypatch):
    from types import SimpleNamespace

    itinerary, _, query, messages, requests = rail_case
    draft = deepcopy(itinerary)
    draft["transport"] = [leg for leg in draft["transport"] if not (leg["mode"] == "rail" and leg["day_index"] == 0)]
    updated_messages, updated_requests = deepcopy(messages), deepcopy(requests)
    updated_messages[0]["content"] += "去返程均乘坐铁路。"
    updated_requests[0]["content"] += "去返程均乘坐铁路。"
    pending, issues = finalize_output(draft, updated_messages, render_answer=True)
    before, before_messages = deepcopy(pending), deepcopy(updated_messages)

    async def no_transfer(raw, trial_messages, *_args):
        trial_messages.append({"role": "tool", "tool_call_id": "failed-map", "content": "{}"})
        return raw

    monkeypatch.setattr("agent.runtime.orchestrator._complete_itinerary_map", no_transfer)
    selected = await _auto_select_changed_station_rail(
        pending, issues, query=query, messages=updated_messages, request_messages=updated_requests,
        registry=SimpleNamespace(get=lambda _name: object()), trace=None,
        guard=SimpleNamespace(remaining_s=lambda: 200), step=1, render_answer=True,
    )
    assert selected is None
    assert pending == before and updated_messages == before_messages
    assert any("去程铁路尚未选择" in note for note in pending["unconfirmed"])


def test_no_available_candidate_preserves_pending(rail_case):
    itinerary, issues, query, messages, requests = rail_case
    modified = deepcopy(messages)
    rail_result = next(row for row in modified if row.get("tool_call_id") == "rail-1")
    envelope = json.loads(rail_result["content"])
    for row in envelope["data"]:
        row["prices"][0]["num"] = "无"
    rail_result["content"] = json.dumps(envelope, ensure_ascii=False)
    assert _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=modified, request_messages=requests, render_answer=True,
    ) is None


def test_candidate_exceeding_budget_is_skipped_for_affordable_later_train(rail_case):
    itinerary, issues, query, messages, requests = rail_case
    modified = deepcopy(messages)
    rail_result = next(row for row in modified if row.get("tool_call_id") == "rail-1")
    envelope = json.loads(rail_result["content"])
    envelope["data"][0]["prices"][0]["price"] = 5000
    rail_result["content"] = json.dumps(envelope, ensure_ascii=False)
    selected = _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=modified, request_messages=requests, render_answer=True,
    )
    assert selected is not None
    assert selected[0]["transport"][1]["route_steps"][0]["route_name"] == "G7562"


def test_missing_rail_budget_breakdown_does_not_silently_select(rail_case):
    itinerary, issues, query, messages, requests = rail_case
    itinerary["budget_estimate"]["breakdown"][0]["item"] = "其他费用"
    assert _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=messages, request_messages=requests, render_answer=True,
    ) is None


def test_roundtrip_seat_label_allows_selection_and_reconciles_budget(rail_case):
    itinerary, issues, query, messages, requests = rail_case
    itinerary["budget_estimate"]["breakdown"][0]["item"] = "往返二等座"
    selected = _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=messages, request_messages=requests, render_answer=True,
    )
    assert selected is not None
    assert selected[0]["transport"][1]["route_steps"][0]["route_name"] == "G248"
    assert selected[0]["budget_estimate"]["breakdown"][0]["amount_cny"] == 495
    assert selected[0]["budget_estimate"]["total_cny"] == 1295


def test_missing_verified_station_transfer_keeps_rail_pending(rail_case):
    itinerary, issues, query, messages, requests = rail_case
    itinerary["transport"] = [leg for leg in itinerary["transport"] if leg["mode"] != "transit"]
    assert _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=messages, request_messages=requests, render_answer=True,
    ) is None


def test_train_selection_accounts_for_transfer_and_last_activity(rail_case):
    itinerary, issues, query, messages, requests = rail_case
    itinerary["days"][1]["items"][0]["time_slot"] = "17:30-19:00"
    assert _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=messages, request_messages=requests, render_answer=True,
    ) is None


@pytest.mark.asyncio
async def test_changed_destination_station_rebuilds_transfer_before_selection(rail_case, monkeypatch):
    from types import SimpleNamespace

    from agent.maps.places import attach_map_places

    itinerary, issues, query, messages, requests = rail_case
    modified = deepcopy(messages)
    rail_result = next(row for row in modified if row.get("tool_call_id") == "rail-1")
    envelope = json.loads(rail_result["content"])
    envelope["data"][0]["from_station"] = "杭州南"
    envelope["data"][2]["prices"][0]["num"] = "无"
    rail_result["content"] = json.dumps(envelope, ensure_ascii=False)
    calls = []

    async def complete(raw, trial_messages, *_args):
        calls.append(True)
        trial_messages.extend([
            tool_call("geo-south", "data__amap_geocode", {"address": "杭州南站", "city": "杭州"}),
            {"role": "tool", "tool_call_id": "geo-south", "content": json.dumps({
                "ok": True, "tool": "data__amap_geocode", "data": [{
                    "name": "杭州南站", "formatted_address": "杭州市萧山区杭州南站",
                    "location": "120.27,30.16", "level": "兴趣点", "type": "交通设施服务;火车站;火车站",
                }],
            }, ensure_ascii=False)},
        ])
        mapped = Itinerary.model_validate(raw)
        mapped.transport_coverage = required_transport(mapped)
        attach_map_places(mapped, trial_messages)
        places = {place.name: place.id for place in mapped.map_places}
        assert "杭州南站" in places
        args = {"origin": "120.14,30.23", "destination": "120.27,30.16", "mode": "transit", "city": "杭州"}
        trial_messages.extend([
            tool_call("new-transfer", "data__amap_route", args),
            {"role": "tool", "tool_call_id": "new-transfer", "content": json.dumps({
                "ok": True, "tool": "data__amap_route", "data": {"mode": "transit", "routes": [{
                    "duration_s": 2400, "distance_m": 16000, "fare_cny": 8, "walking_distance_m": 300,
                }]},
            }, ensure_ascii=False)},
        ])
        mapped.transport.append(TransportItem.model_validate({
            "mode": "transit", "from_name": "雷峰塔", "to_name": "杭州南站", "day_index": 1,
            "from_place_id": places["雷峰塔"], "to_place_id": places["杭州南站"],
            "duration_min": 40, "distance_km": 16, "fare_cny": 8,
            "summary": "从雷峰塔乘公共交通前往杭州南站。", "departure_window": "第2天，游览雷峰塔后",
            "route_steps": [{"mode": "transit", "from_name": "雷峰塔", "to_name": "杭州南站",
                             "instruction": "按照核验的公共交通路线前往杭州南站。", "source": {"kind": "inference"}}],
            "alternatives": [{"mode": "taxi", "from_name": "雷峰塔", "to_name": "杭州南站",
                              "instruction": "必要时查询出租车作为备选交通方式。", "source": {"kind": "inference"}}],
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "new-transfer",
                       "note": "查询返回 2400 秒、16000 米"},
        }))
        return mapped.model_dump(mode="json")

    monkeypatch.setattr("agent.runtime.orchestrator._complete_itinerary_map", complete)
    selected = await _auto_select_changed_station_rail(
        itinerary, issues, query=query, messages=modified, request_messages=requests,
        registry=SimpleNamespace(get=lambda _name: object()), trace=None,
        guard=SimpleNamespace(remaining_s=lambda: 200), step=1, render_answer=True,
    )

    assert selected is not None and len(calls) == 1
    result = selected[0]
    assert result["transport"][1]["from_name"] == "杭州南站"
    assert result["transport"][1]["route_steps"][0]["route_name"] == "G248"
    assert any(leg["to_name"] == "杭州南站" and leg["source"].get("evidence_id") == "new-transfer"
               for leg in result["transport"])
    assert not any(leg["source"].get("evidence_id") == "transfer-return" for leg in result["transport"])
    assert any(row.get("tool_call_id") == "new-transfer" for row in modified)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["locked_station", "mapping_failed", "insufficient_time"])
async def test_changed_station_is_rolled_back_without_safe_mapping(rail_case, monkeypatch, case):
    from types import SimpleNamespace

    itinerary, issues, query, messages, requests = rail_case
    modified = deepcopy(messages)
    rail_result = next(row for row in modified if row.get("tool_call_id") == "rail-1")
    envelope = json.loads(rail_result["content"])
    envelope["data"][0]["from_station"] = "杭州南"
    envelope["data"][2]["prices"][0]["num"] = "无"
    rail_result["content"] = json.dumps(envelope, ensure_ascii=False)
    if case == "locked_station":
        requests = [{"role": "user", "content": query + "必须从杭州东站返程。"}]
    before_messages, before_itinerary = deepcopy(modified), deepcopy(itinerary)
    calls = []

    async def failed_map(raw, trial_messages, *_args):
        calls.append(True)
        trial_messages.append({"role": "tool", "tool_call_id": "failed-map", "content": "{}"})
        return raw

    monkeypatch.setattr("agent.runtime.orchestrator._complete_itinerary_map", failed_map)
    selected = await _auto_select_changed_station_rail(
        itinerary, issues, query=query, messages=modified, request_messages=requests,
        registry=SimpleNamespace(get=lambda _name: object()), trace=None,
        guard=SimpleNamespace(remaining_s=lambda: 30 if case == "insufficient_time" else 200),
        step=1, render_answer=True,
    )

    assert selected is None
    assert len(calls) == (1 if case == "mapping_failed" else 0)
    assert modified == before_messages
    assert itinerary == before_itinerary


def test_too_few_seats_do_not_close_intercity_coverage(rail_case):
    itinerary, issues, query, messages, requests = rail_case
    selected = _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=messages, request_messages=requests, render_answer=True,
    )
    assert selected is not None
    changed_messages = deepcopy(messages)
    rail_result = next(row for row in changed_messages if row.get("tool_call_id") == "rail-1")
    envelope = json.loads(rail_result["content"])
    envelope["data"][0]["prices"][0]["num"] = "2"
    rail_result["content"] = json.dumps(envelope, ensure_ascii=False)

    draft = deepcopy(selected[0])
    draft["transport_coverage"] = [
        leg.model_dump(mode="json") for leg in required_transport(Itinerary.model_validate(draft))
    ]
    result, _ = finalize_output(draft, changed_messages, render_answer=True)

    returns = [leg for leg in result["transport_coverage"] if leg["kind"] == "intercity" and leg["day_index"] == 1]
    assert returns and all(leg["status"] != "verified" for leg in returns)


@pytest.mark.parametrize("requirement", ["必须乘G264次", "返程18:45出发", "下午返程", "必须从上海站出发", "不要无座"])
def test_explicit_train_or_time_is_not_overridden(rail_case, requirement):
    itinerary, issues, query, messages, _ = rail_case
    request = [{"role": "user", "content": query + requirement}]
    assert _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=messages, request_messages=request, render_answer=True,
    ) is None


def test_ordering_does_not_offer_unrequested_standing_seat():
    candidates = [
        {"seat": "无座", "departure_time": "18:00", "train_code": "G1"},
        {"seat": "二等座", "departure_time": "19:00", "train_code": "G2"},
    ]
    assert [item["train_code"] for item in ordered_rail_candidates(candidates, [{"role": "user", "content": "杭州往返上海"}])] == ["G2"]


def test_three_travelers_cannot_select_one_or_two_remaining_seats(rail_case):
    itinerary, issues, query, messages, requests = rail_case
    modified = deepcopy(messages)
    rail_result = next(row for row in modified if row.get("tool_call_id") == "rail-1")
    envelope = json.loads(rail_result["content"])
    for index, row in enumerate(envelope["data"]):
        row["prices"][0]["num"] = str(1 + index % 2)
    rail_result["content"] = json.dumps(envelope, ensure_ascii=False)
    assert _auto_select_existing_station_rail(
        itinerary, issues, query=query, messages=modified, request_messages=requests, render_answer=True,
    ) is None


@pytest.mark.parametrize("availability", ["1", "2", "未知", "待确认", "无", 0])
def test_binding_and_schedule_reject_unavailable_party_seats(rail_case, availability):
    itinerary, _, _, messages, _ = rail_case
    modified = deepcopy(messages)
    rail_result = next(row for row in modified if row.get("tool_call_id") == "rail-1")
    envelope = json.loads(rail_result["content"])
    envelope["data"] = [envelope["data"][0]]
    envelope["data"][0]["prices"][0]["num"] = availability
    rail_result["content"] = json.dumps(envelope, ensure_ascii=False)
    leg = TransportItem.model_validate(itinerary["transport"][1])
    leg.source.kind = "tool"
    leg.source.tool = "rail__get-tickets"
    assert not _bind_rail_candidate(
        leg, modified, "2026-11-08", "二等座", "杭州", "上海", travelers=3,
    )
    selected = TransportItem.model_validate({
        "mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站",
        "summary": "G248次二等座", "departure_window": "18:40-19:25", "duration_min": 45,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-1"},
    })
    assert not _rail_fact_result_is_unique(selected, modified, "rail-1", "2026-11-08", 3)
