"""Local handoff windows close plans without inventing verified route facts."""

import pytest
from pydantic import ValidationError

from agent.itinerary.pipeline import finalize_output
from agent.itinerary.quality import detail_issues
from agent.itinerary.rendering import render_itinerary_answer
from agent.itinerary.routes import _verify_route_coverage
from agent.itinerary.schedule import required_transport, route_schedule_check
from agent.itinerary.validation import active_itinerary_repair
from agent.schemas import Itinerary, TransportItem
from tests.itinerary.test_route_schedule import _bind_test_rail_evidence, _planned


def _local():
    raw = _planned(next_start="11:00-12:00")
    raw["transport"] = []
    return raw


def _close(raw, messages=None):
    itinerary = Itinerary.model_validate(raw)
    itinerary.transport_coverage = required_transport(itinerary)
    issues = []
    _verify_route_coverage(itinerary, [], issues, messages)
    return itinerary, issues


def _return(*, activity_end="19:00", transfer_source="inference"):
    raw = _local()
    raw["request_summary"]["origin"] = "上海"
    raw["days"][0]["items"][1]["time_slot"] = f"15:00-{activity_end}"
    raw["transport"] = [{
        "mode": "rail", "from_name": "杭州东", "to_name": "上海虹桥",
        "day_index": 0, "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return-train"},
    }]
    raw["days"][0]["items"].append({
        "title": "返回杭州东站", "kind": "transport", "time_slot": "19:14-22:14",
        "source": {"kind": transfer_source},
    })
    messages = _bind_test_rail_evidence(raw, 0, evidence_id="return-train", train_code="G1951",
                                        departure="20:51", arrival="21:40", duration=49)
    return raw, messages


def test_missing_city_handoff_becomes_explicit_window_not_verified_route():
    itinerary, issues = _close(_local())
    assert not any(issue.startswith("route_coverage:") for issue in issues)
    leg = itinerary.transport[0]
    assert leg.status == "self_arranged"
    assert (leg.from_name, leg.to_name, leg.departure_window) == ("西湖", "灵隐寺", "10:00-11:00")
    assert leg.duration_min is None and leg.route_geometry is None and leg.fare_cny is None
    assert leg.recommended_mode
    assert leg.source.kind == "inference" and leg.source.evidence_id is None
    assert itinerary.transport_coverage[0].status == "self_arranged"
    assert route_schedule_check(itinerary) == ([], [])
    assert not any("transport[0]" in issue for issue in detail_issues(itinerary, require_answer_structure=False))
    answer = render_itinerary_answer(itinerary.model_dump(mode="json"))
    assert "自行衔接 1 段" in answer and "已核验 0/1" in answer


@pytest.mark.parametrize("repair_enabled", [True, False])
def test_return_window_uses_real_train_deadline_and_repairs_only_allocated_window(repair_enabled):
    raw, messages = _return()
    token = active_itinerary_repair.set(repair_enabled)
    try:
        output, _ = finalize_output(raw, messages, render_answer=True)
    finally:
        active_itinerary_repair.reset(token)
    itinerary = Itinerary.model_validate(output)
    leg = next(leg for leg in itinerary.transport if leg.to_name == "杭州东")
    assert leg.status == "self_arranged"
    assert leg.arrival_deadline == "20:41"
    assert leg.departure_window == "19:00-20:41"
    transfer = itinerary.days[0].items[-1]
    assert transfer.time_slot == ("19:14-20:41" if repair_enabled else "19:14-22:14")
    if repair_enabled:
        assert "到站截止20:41" in transfer.tips
    conflicts, _ = route_schedule_check(itinerary, messages=messages)
    assert any(row["code"] == "station_transfer_after_departure" for row in conflicts) is not repair_enabled
    assert itinerary.transport[0].departure_window == "20:51-21:40"


@pytest.mark.parametrize("activity_end", ["20:46", "21:10"])
def test_activity_after_station_deadline_remains_conflict(activity_end):
    raw, messages = _return(activity_end=activity_end)
    itinerary, _ = _close(raw, messages)
    assert not any(leg.status == "self_arranged" and leg.to_name == "杭州东" for leg in itinerary.transport)
    conflicts, _ = route_schedule_check(itinerary, messages=messages)
    assert any(row["code"] in {"departure_before_activity_end", "station_transfer_after_departure"} for row in conflicts)


def test_known_route_duration_cannot_be_replaced_by_self_arrangement():
    raw = _planned(next_start="10:10-11:00", route_duration=50)
    itinerary, _ = _close(raw)
    assert itinerary.transport[0].status != "self_arranged"
    conflicts, _ = route_schedule_check(itinerary)
    assert any(row["code"] == "gap_insufficient" for row in conflicts)


def test_unknown_time_or_endpoints_cannot_close_local_coverage():
    raw = _local()
    raw["days"][0]["items"][1]["time_slot"] = ""
    itinerary, issues = _close(raw)
    assert itinerary.transport_coverage[0].status == "pending"
    assert any(issue.startswith("route_coverage:") for issue in issues)


def test_intercity_cannot_be_declared_self_arranged():
    with pytest.raises(ValidationError, match="self_arranged"):
        TransportItem.model_validate({
            "mode": "rail", "from_name": "杭州东", "to_name": "上海虹桥",
            "status": "self_arranged", "departure_window": "19:00-20:41",
            "source": {"kind": "inference"},
        })


@pytest.mark.parametrize("mode", ["G1974", "g1974", "D100"])
def test_train_code_used_as_mode_is_intercity_and_cannot_be_manual_local_handoff(mode):
    from agent.itinerary.schedule import _is_intercity_mode

    assert _is_intercity_mode(mode)
    with pytest.raises(ValidationError, match="self_arranged"):
        TransportItem.model_validate({"mode": mode, "from_name": "上海虹桥", "to_name": "苏州北",
            "status": "self_arranged", "departure_window": "09:00-10:00", "source": {"kind": "inference"}})


def test_declared_station_deadline_cannot_exceed_real_train_deadline():
    raw, messages = _return()
    itinerary, _ = _close(raw, messages)
    leg = next(leg for leg in itinerary.transport if leg.to_name == "杭州东")
    leg.arrival_deadline = "20:50"
    conflicts, _ = route_schedule_check(itinerary, messages=messages)
    assert any(row["code"] == "self_arranged_window_conflict" for row in conflicts)


def test_known_station_route_cannot_be_shrunk_into_self_arranged_window():
    from agent.itinerary.routes import normalize_self_arranged_transfers

    raw, messages = _return()
    raw["transport"].append({
        "mode": "transit", "from_name": "灵隐寺", "to_name": "杭州东", "day_index": 0,
        "from_place_id": "poi-b", "duration_min": 200,
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "known-local"},
    })
    itinerary = Itinerary.model_validate(raw)
    normalize_self_arranged_transfers(itinerary, messages)
    assert itinerary.days[0].items[-1].time_slot == "19:14-22:14"
    assert itinerary.transport[1].duration_min == 200
    conflicts, _ = route_schedule_check(itinerary, messages=messages)
    assert any(row["code"] == "departure_before_activity_end" for row in conflicts)


def test_self_arrangement_does_not_verify_walking_limit():
    from agent.itinerary.walking import build_daily_walking_coverage

    itinerary, _ = _close(_local())
    coverage = build_daily_walking_coverage(itinerary, [], limit_m=1000)
    assert coverage[0].status == "pending"
    assert any(segment.status == "pending" and segment.scope == "transfer" for segment in coverage[0].segments)


def test_markdown_export_keeps_self_arranged_window_and_deadline():
    from agent.itinerary.exports import format_itinerary_markdown

    raw, messages = _return()
    itinerary, _ = _close(raw, messages)
    text = format_itinerary_markdown({}, itinerary.model_dump(mode="json"))
    assert "自行衔接" in text and "可用窗口：19:00-20:41" in text
    assert "到站截止：20:41" in text


def test_rechecking_cannot_accept_a_self_arranged_window_after_activities_change():
    itinerary, _ = _close(_local())
    itinerary.days[0].items[0].time_slot = "09:00-10:50"
    conflicts, _ = route_schedule_check(itinerary)
    assert any(row["code"] == "self_arranged_window_conflict" for row in conflicts)


@pytest.mark.asyncio
async def test_map_completion_keeps_explicit_self_arrangement_closed():
    import json

    from agent.maps.enrichment import complete_map_evidence

    itinerary, _ = _close(_local())
    called = []

    async def execute(calls):
        called.extend(call["function"]["name"] for call in calls)
        return [{"role": "tool", "tool_call_id": call["id"], "name": call["function"]["name"],
                 "content": json.dumps({"ok": False, "error": {"code": "TEST_OFFLINE"}})} for call in calls]

    result = await complete_map_evidence(itinerary.model_dump(mode="json"), [], execute)
    assert result["transport_coverage"][0]["status"] == "self_arranged"
    assert "data__amap_route" not in called


def test_adjacent_flexible_visits_share_next_window_with_handoff():
    raw = _local()
    raw["days"][0]["items"][1]["time_slot"] = "10:00-12:00"
    itinerary, issues = _close(raw)
    assert not any(issue.startswith("route_coverage:") for issue in issues)
    leg = itinerary.transport[0]
    assert leg.status == "self_arranged" and leg.departure_window == "10:00-12:00"
    assert leg.window_scope == "shared_activity"
    assert "共享" in itinerary.days[0].items[1].tips
    assert leg.duration_min is None


def test_meal_time_is_preserved_before_shared_sightseeing_handoff():
    raw = _local()
    raw["days"][0]["items"][1]["time_slot"] = "11:00-12:00"
    raw["days"][0]["items"].insert(1, {"title": "午餐", "kind": "meal", "time_slot": "10:00-11:00", "source": {"kind": "inference"}})
    itinerary, _ = _close(raw)
    assert itinerary.transport[0].status == "self_arranged"
    assert itinerary.transport[0].departure_window == "11:00-12:00"
    assert itinerary.days[0].items[1].time_slot == "10:00-11:00"


@pytest.mark.parametrize("locked,query", [(True, ""), (False, "灵隐寺必须游览2小时"), (False, "每个景点至少游览两小时"),
    (False, "灵隐寺游览时间10:00-12:00"), (False, "灵隐寺必须玩两钟头"),
    (False, "每个景点至少玩2个钟头"), (False, "灵隐寺必须游览2h")])
def test_shared_handoff_does_not_consume_locked_or_requested_visit_time(locked, query):
    raw = _local()
    raw["days"][0]["items"][1].update(time_slot="10:00-12:00", fixed_time=locked)
    itinerary, issues = _close(raw, [{"role": "user", "content": query}])
    assert not any(leg.status == "self_arranged" for leg in itinerary.transport)
    assert any(issue.startswith("route_coverage:") for issue in issues)


def test_verified_alternative_is_preserved_when_primary_is_inference():
    raw = _local()
    raw["transport"] = [{"mode": "transit", "from_name": "西湖", "to_name": "灵隐寺", "day_index": 0,
        "source": {"kind": "inference"}, "alternatives": [{"mode": "transit", "from_name": "西湖", "to_name": "灵隐寺",
        "duration_min": 80, "instruction": "已核验的备选路线应当保留。", "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "alternative"}}]}]
    itinerary, _ = _close(raw)
    assert itinerary.transport[0].alternatives[0].source.evidence_id == "alternative"
    assert itinerary.transport[0].status != "self_arranged"


def test_known_return_route_allows_shrinking_only_excess_allocated_window():
    from agent.itinerary.routes import normalize_self_arranged_transfers

    raw, messages = _return()
    raw["transport"].append({"mode": "transit", "from_name": "灵隐寺", "to_name": "杭州东", "day_index": 0,
        "from_place_id": "poi-b", "duration_min": 55,
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "known-local"}})
    itinerary = Itinerary.model_validate(raw)
    normalize_self_arranged_transfers(itinerary, messages)
    assert itinerary.days[0].items[-1].time_slot == "19:14-20:41"
    assert itinerary.transport[1].duration_min == 55
    assert itinerary.transport[1].source.evidence_id == "known-local"


def test_user_locked_return_window_is_not_clamped_when_model_omits_flag():
    from agent.itinerary.routes import normalize_self_arranged_transfers

    raw, messages = _return()
    messages.append({"role": "user", "content": "返回杭州东站时间19:14-22:14"})
    itinerary = Itinerary.model_validate(raw)
    normalize_self_arranged_transfers(itinerary, messages)
    assert itinerary.days[0].items[-1].time_slot == "19:14-22:14"


def test_user_requested_transfer_duration_is_not_shortened_to_fit_train():
    from agent.itinerary.routes import normalize_self_arranged_transfers

    raw, messages = _return()
    messages.append({"role": "user", "content": "返回杭州东站的接驳请预留3小时"})
    raw["transport"].append({"mode": "transit", "from_name": "灵隐寺", "to_name": "杭州东", "day_index": 0,
        "from_place_id": "poi-b", "duration_min": 55,
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "known-local"}})
    itinerary = Itinerary.model_validate(raw)
    normalize_self_arranged_transfers(itinerary, messages)
    assert itinerary.days[0].items[-1].time_slot == "19:14-22:14"


def test_generated_station_window_expires_when_its_train_anchor_is_removed():
    from agent.itinerary.routes import normalize_self_arranged_transfers

    raw, messages = _return()
    itinerary, _ = _close(raw, messages)
    itinerary.transport = [leg for leg in itinerary.transport if leg.mode != "rail"]
    itinerary.transport_coverage = required_transport(itinerary)
    normalize_self_arranged_transfers(itinerary, messages)
    assert not any(leg.status == "self_arranged" and leg.to_name == "杭州东" for leg in itinerary.transport)
    assert not any(row["code"] == "self_arranged_window_conflict" for row in route_schedule_check(itinerary, messages=messages)[0])


@pytest.mark.parametrize("query", ["灵隐寺到杭州东衔接窗口19:00-20:41", "灵隐寺到杭州东的接驳预留2小时"])
def test_orphan_user_station_window_is_preserved_as_conflict(query):
    from agent.itinerary.routes import normalize_self_arranged_transfers

    raw, messages = _return()
    itinerary, _ = _close(raw, messages)
    messages.append({"role": "user", "content": query})
    itinerary.transport = [leg for leg in itinerary.transport if leg.mode != "rail"]
    itinerary.transport_coverage = required_transport(itinerary)
    normalize_self_arranged_transfers(itinerary, messages)
    assert any(leg.status == "self_arranged" and leg.to_name == "杭州东" for leg in itinerary.transport)
    assert any(row["code"] == "self_arranged_window_conflict" for row in route_schedule_check(itinerary, messages=messages)[0])


def test_orphan_unmanaged_station_window_is_not_silently_removed():
    from agent.itinerary.routes import normalize_self_arranged_transfers

    raw, messages = _return()
    itinerary, _ = _close(raw, messages)
    next(leg for leg in itinerary.transport if leg.to_name == "杭州东").source.note = "用户自选衔接，尚需核对。"
    itinerary.transport = [leg for leg in itinerary.transport if leg.mode != "rail"]
    itinerary.transport_coverage = required_transport(itinerary)
    normalize_self_arranged_transfers(itinerary, messages)
    assert any(leg.status == "self_arranged" and leg.to_name == "杭州东" for leg in itinerary.transport)
