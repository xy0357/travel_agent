"""Explicit station transfers must fit the selected verified train."""

from copy import deepcopy

import pytest

from agent.itinerary.schedule import route_schedule_check
from agent.schemas import Itinerary
from tests.itinerary.test_route_schedule import _bind_test_rail_evidence, _planned


def _station_train_activity():
    raw = _planned(next_start="15:00-16:00")
    raw["request_summary"].update(origin="上海", start_date="2026-10-16", end_date="2026-10-16")
    raw["transport"] = [{
        "mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站", "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return-train"},
    }]
    messages = _bind_test_rail_evidence(raw, 0, evidence_id="return-train", train_code="G1951",
                                      departure="20:51", arrival="21:40", duration=49)
    raw["days"][0]["items"].append({
        "title": "杭州东站出发", "kind": "transport", "time_slot": "20:51-21:40", "duration_min": 49,
        "tips": "G1951次，二等座100元/人，杭州东站至上海虹桥站。",
        "source": {"kind": "inference"},
    })
    return raw, messages


def test_exact_train_activity_is_not_a_station_handoff_even_when_source_is_inference():
    raw, messages = _station_train_activity()
    itinerary = Itinerary.model_validate(raw)
    before = itinerary.model_dump(mode="json")
    conflicts, _ = route_schedule_check(itinerary, messages=messages)
    assert not any(row["code"] == "station_transfer_after_departure" for row in conflicts)
    assert itinerary.model_dump(mode="json") == before


@pytest.mark.parametrize("outbound", [True, False])
def test_geocoded_selected_train_is_not_a_ground_visit_at_its_own_boundary(outbound):
    from agent.itinerary.schedule import _journey_boundary_conflicts
    from tests.itinerary.test_verification_issue_refresh import scheduled_rail

    if outbound:
        raw, messages = _station_train_activity()
        raw["days"][0]["items"][-1]["place_ids"] = ["departure-station"]
        itinerary = Itinerary.model_validate(raw)
    else:
        itinerary, messages = scheduled_rail()
        itinerary.days[0].items[0].place_ids = ["arrival-station"]
        from agent.schemas import DayItem

        itinerary.days[0].items.append(DayItem.model_validate({
            "title": "人民公园", "kind": "attraction", "time_slot": "13:00-14:00",
            "duration_min": 60, "place_ids": ["park"], "tips": "抵达后游览。", "source": {"kind": "inference"},
        }))
    assert not any(e["code"] in {"arrival_after_activity", "departure_before_activity_end"}
                   for e in _journey_boundary_conflicts(itinerary, messages=messages))
    visit = itinerary.days[0].items[0 if outbound else -1]
    visit.time_slot = "21:00-22:00" if outbound else "10:00-11:00"
    assert any(e["code"] == ("departure_before_activity_end" if outbound else "arrival_after_activity")
               for e in _journey_boundary_conflicts(itinerary, messages=messages))


@pytest.mark.parametrize("conflict", [None, "date", "direction", "fare", "evidence"])
def test_city_query_schedule_gate_requires_the_exact_direction_and_facts(conflict):
    import json

    from agent.itinerary.schedule import _verified_rail_schedule_fact
    from tests.itinerary.test_verification_issue_refresh import scheduled_rail

    itinerary, messages = scheduled_rail()
    leg = itinerary.transport[0]
    arguments = json.loads(messages[0]["tool_calls"][0]["function"]["arguments"])
    if conflict == "date":
        arguments["date"] = "2026-11-22"
    elif conflict == "direction":
        arguments.update(fromStation="成都", toStation="重庆")
    elif conflict == "fare":
        leg.fare_cny = 1
    elif conflict == "evidence":
        leg.source.evidence_id = "different-call"
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(arguments)
    assert _verified_rail_schedule_fact(leg, itinerary.days[0].date, messages,
                                      itinerary.request_summary.travelers, itinerary=itinerary) is (conflict is None)


@pytest.mark.parametrize("title", ["杭州东站出发", "杭州东出发"])
def test_station_departure_activity_is_bound_to_the_exact_selected_train(title):
    from agent.itinerary.rail_preparation import _sync_verified_rail_day_items

    raw, messages = _station_train_activity()
    raw["days"][0]["items"][-1]["title"] = title
    itinerary = Itinerary.model_validate(raw)
    _sync_verified_rail_day_items(itinerary, messages)
    item = itinerary.days[0].items[-1]
    assert item.source.kind == "tool" and item.source.evidence_id == "return-train"
    assert item.time_slot == "20:51-21:40" and item.duration_min == 49


def test_identical_verified_train_activities_are_kept_once_after_synchronization():
    from agent.itinerary.rail_preparation import _sync_verified_rail_day_items

    raw, messages = _station_train_activity()
    raw["days"][0]["items"] = [raw["days"][0]["items"][-1]]
    itinerary = Itinerary.model_validate(raw)
    _sync_verified_rail_day_items(itinerary, messages)
    expected = itinerary.days[0].items[0].model_dump(mode="json")
    itinerary.days[0].items.append(itinerary.days[0].items[0].model_copy(deep=True))

    _sync_verified_rail_day_items(itinerary, messages)

    assert [item.model_dump(mode="json") for item in itinerary.days[0].items] == [expected]
    _sync_verified_rail_day_items(itinerary, messages)
    assert [item.model_dump(mode="json") for item in itinerary.days[0].items] == [expected]


@pytest.mark.parametrize("difference", ["booking", "tips", "note", "fixed", "places", "other_evidence", "ambiguous_result"])
def test_train_deduplication_preserves_independent_or_unproven_activities(difference):
    from agent.itinerary.rail_preparation import _sync_verified_rail_day_items

    raw, messages = _station_train_activity()
    raw["days"][0]["items"] = [raw["days"][0]["items"][-1]]
    itinerary = Itinerary.model_validate(raw)
    _sync_verified_rail_day_items(itinerary, messages)
    other = itinerary.days[0].items[0].model_copy(deep=True)
    if difference == "booking":
        other.source.note = "已预约接送，需在到站后联系司机。"
    elif difference == "tips":
        other.tips += "到站后领取寄存行李。"
    elif difference == "note":
        other.source.note = "到站后领取寄存行李。"
    elif difference == "fixed":
        other.fixed_time = True
    elif difference == "places":
        other.place_ids = ["arrival-station"]
    elif difference == "other_evidence":
        other.source.evidence_id = "another-query"
    else:
        messages.append(deepcopy(messages[-1]))
    itinerary.days[0].items.append(other)
    expected_other = other.model_dump(mode="json")

    _sync_verified_rail_day_items(itinerary, messages)

    assert len(itinerary.days[0].items) == 2
    if difference == "booking":
        assert itinerary.days[0].items[-1].source.note == "已预约接送，需在到站后联系司机。"
    if difference in {"tips", "note"}:
        assert itinerary.days[0].items[-1].model_dump(mode="json") == expected_other
        _sync_verified_rail_day_items(itinerary, messages)
        assert len(itinerary.days[0].items) == 2
        assert itinerary.days[0].items[-1].model_dump(mode="json") == expected_other


@pytest.mark.parametrize("conflict", ["date", "code", "station", "fare", "time", "duration", "evidence_id", "ambiguous"])
def test_train_activity_matching_cannot_hide_unproven_or_conflicting_claims(conflict):
    from agent.itinerary.rail_preparation import (
        _day_item_rail_evidence_id,
        _sync_verified_rail_day_items,
    )

    raw, messages = _station_train_activity()
    item = raw["days"][0]["items"][-1]
    if conflict == "date":
        raw["days"][0]["date"] = "2026-10-17"
    elif conflict == "code":
        item["tips"] = item["tips"].replace("G1951", "G9999")
    elif conflict == "station":
        item["title"] = "杭州西站出发"
    elif conflict == "fare":
        item["tips"] = item["tips"].replace("100元", "1元")
    elif conflict == "time":
        item["time_slot"] = "20:55-21:40"
    elif conflict == "duration":
        item["duration_min"] = 48
    elif conflict == "evidence_id":
        item["source"] = {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "different-call"}
    else:
        raw["transport"].append(deepcopy(raw["transport"][0]))
    itinerary = Itinerary.model_validate(raw)
    target = itinerary.days[0].items[-1]
    before = target.model_dump(mode="json")
    assert _day_item_rail_evidence_id(target, itinerary.days[0].date, itinerary, messages) is None
    _sync_verified_rail_day_items(itinerary, messages)
    assert target.model_dump(mode="json") == before


def test_real_station_handoff_is_still_checked_even_when_tips_mention_the_selected_train():
    raw, messages = _station_train_activity()
    raw["days"][0]["items"][-1].update(title="返回杭州东站", time_slot="20:30-20:50", duration_min=20)
    conflicts, _ = route_schedule_check(Itinerary.model_validate(raw), messages=messages)
    assert any(row["code"] == "station_transfer_after_departure" for row in conflicts)


def test_explicit_return_to_station_cannot_finish_after_train_departure():
    raw = _planned(next_start="15:00-16:00")
    raw["request_summary"]["origin"] = "上海"
    raw["transport"] = [{
        "mode": "rail", "from_name": "杭州东", "to_name": "上海虹桥",
        "departure_window": "20:51-21:40", "day_index": 0,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return-train"},
    }]
    raw["days"][0]["items"].append({
        "title": "返回杭州东站", "kind": "transport", "time_slot": "19:14-22:14",
        "source": {"kind": "inference"},
    })
    messages = _bind_test_rail_evidence(raw, 0, evidence_id="return-train", train_code="G1951",
                                        departure="20:51", arrival="21:40", duration=49)
    conflicts, _ = route_schedule_check(Itinerary.model_validate(raw), messages=messages)
    assert any(row["code"] == "station_transfer_after_departure" for row in conflicts)


def test_unverified_train_cannot_create_a_hard_station_transfer_conflict():
    raw = _planned(next_start="15:00-16:00")
    raw["request_summary"]["origin"] = "上海"
    raw["transport"] = [{
        "mode": "rail", "from_name": "杭州东", "to_name": "上海虹桥",
        "departure_window": "20:51-21:40", "day_index": 0,
        "source": {"kind": "inference"},
    }]
    raw["days"][0]["items"].append({
        "title": "返回杭州东站", "kind": "transport", "time_slot": "19:14-22:14",
        "source": {"kind": "inference"},
    })
    conflicts, _ = route_schedule_check(Itinerary.model_validate(raw))
    assert not any(row["code"] == "station_transfer_after_departure" for row in conflicts)


def test_return_handoff_to_a_different_station_is_an_actionable_conflict():
    raw = _planned(next_start="15:00-16:00")
    raw["request_summary"]["origin"] = "上海"
    raw["transport"] = [{"mode": "rail", "from_name": "杭州东", "to_name": "上海虹桥",
        "day_index": 0, "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "return-train"}}]
    messages = _bind_test_rail_evidence(raw, 0, evidence_id="return-train", train_code="G1951",
                                        departure="20:51", arrival="21:40", duration=49)
    raw["transport"].append({"mode": "transit", "from_name": "灵隐寺", "to_name": "杭州西站", "day_index": 0,
        "from_place_id": "poi-b", "departure_window": "16:00-18:00", "status": "self_arranged",
        "source": {"kind": "inference"}})
    conflicts, _ = route_schedule_check(Itinerary.model_validate(raw), messages=messages)
    wrong = next(row for row in conflicts if row["code"] == "station_transfer_destination_mismatch")
    assert wrong["path"] == "/transport/1/to_name"
    assert wrong["expected"] == "杭州东" and wrong["actual"] == "杭州西站"
    assert wrong["evidence_id"] == "return-train"
