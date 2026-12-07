"""Manual local handoffs preserve facts and never excuse known conflicts."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.disclosures import is_disclosed_issue
from agent.itinerary.routes import _verify_route_coverage
from agent.itinerary.schedule import required_transport, route_schedule_check
from agent.schemas import Itinerary
from tests.itinerary.test_self_arranged_transfers import _close, _local, _return


def _pending_local():
    raw = _local()
    raw["days"][0]["items"][1].update(time_slot="10:00-12:00", fixed_time=True)
    return _close(raw)[0].model_dump(mode="json")


def _fallback(raw, messages=None, *, conflict_paths=None):
    from agent.itinerary.manual_transfers import apply_manual_transfer_fallback

    return apply_manual_transfer_fallback(raw, messages, conflict_paths=conflict_paths)


def _manual(raw):
    return [row for row in raw["advisories"] if row.get("code") == "local_transfer_manual_arrangement"]


def test_valid_self_arranged_window_is_preserved_when_other_repairs_are_exhausted():
    itinerary, _ = _close(_local())
    raw = itinerary.model_dump(mode="json")
    assert raw["transport"][0]["status"] == "self_arranged"
    result = _fallback(raw)
    assert result["transport"] == raw["transport"]
    assert result["transport_coverage"][0]["status"] == "self_arranged"
    assert not _manual(result)


def test_repeated_window_conflict_can_be_disclosed_as_a_user_planned_handoff():
    itinerary, _ = _close(_local())
    raw = itinerary.model_dump(mode="json")
    raw["transport"][0]["departure_window"] = "08:00-09:00"
    conflict_path = "/transport/0/departure_window"

    result = _fallback(raw, conflict_paths={conflict_path})

    leg = result["transport"][0]
    assert leg["status"] == "pending"
    assert leg["departure_window"] is None
    assert (leg["from_name"], leg["to_name"]) == ("西湖", "灵隐寺")
    assert leg["duration_min"] is None and leg["route_steps"] == [] and leg["alternatives"] == []
    assert "未核验" in leg["source"]["note"]
    assert _manual(result)[0]["departure_window"] is None
    assert route_schedule_check(Itinerary.model_validate(result))[0] == []


def test_no_window_is_disclosed_as_pending_without_inventing_route_facts():
    raw = _pending_local()
    before = deepcopy(raw)
    result = _fallback(raw)
    note = _manual(result)[0]
    assert raw == before
    assert result["days"] == before["days"]
    assert note["managed_by"] == "manual_transfer_fallback"
    assert (note["date"], note["from_name"], note["to_name"]) == ("2026-10-16", "西湖", "灵隐寺")
    assert note["departure_window"] is None and note["arrival_deadline"] is None
    assert note["recommended_mode"]
    assert "自行安排" in note["message"] and "待确认" in note["message"]
    assert result["transport_coverage"][0]["status"] == "pending"
    assert result["transport_coverage"][0]["evidence_id"] is None
    assert not any(leg["status"] == "self_arranged" for leg in result["transport"])
    assert _fallback(result) == result


def test_manual_handoff_survives_revalidation_without_placeholder_or_verified_status():
    result = _fallback(_pending_local())
    itinerary = Itinerary.model_validate(result)
    itinerary.transport_coverage = required_transport(itinerary)
    issues = []
    _verify_route_coverage(itinerary, [], issues, [])
    result = itinerary.model_dump(mode="json")
    assert itinerary.transport_coverage[0].status == "pending"
    assert not itinerary.transport
    assert issues and all(is_disclosed_issue(issue, result) for issue in issues)
    assert route_schedule_check(itinerary)[0] == []


def test_area_endpoints_remain_pending_without_fabricated_coordinate_identity():
    raw = _pending_local()
    raw["days"][0]["items"][0].update(title="西湖湖滨区域", place_ids=[])
    raw["map_places"] = raw["map_places"][1:]
    raw["map_pending"] = ["西湖湖滨区域"]
    result = _fallback(raw)
    assert _manual(result)[0]["from_name"] == "西湖湖滨区域"
    assert result["map_pending"] == ["西湖湖滨区域"]
    assert result["map_places"] == raw["map_places"]
    assert "唯一" not in _manual(result)[0]["message"]


def test_manual_station_deadline_requires_current_exact_train_evidence():
    raw, messages = _return(activity_end="20:46")
    raw["days"][0]["items"].pop()
    pending = _close(raw, messages)[0].model_dump(mode="json")
    result = _fallback(pending, messages)
    note = next(row for row in _manual(result) if row["to_name"] == "杭州东")
    assert note["arrival_deadline"] == "20:41"
    assert note["deadline_evidence_id"] == "return-train"
    assert note["departure_window"] is None
    assert "20:41" in note["message"]
    assert any(row["code"] == "departure_before_activity_end" for row in route_schedule_check(
        Itinerary.model_validate(result), messages=messages,
    )[0])
    no_evidence = _fallback(result, [])
    note = next(row for row in _manual(no_evidence) if row["to_name"] == "杭州东")
    assert note["arrival_deadline"] is None and note["deadline_evidence_id"] is None
    assert no_evidence["transport"][0] == pending["transport"][0]


@pytest.mark.parametrize("mutation", ["owner", "date", "endpoint", "missing_message", "intercity"])
def test_only_current_system_local_disclosure_can_excuse_route_coverage(mutation):
    result = _fallback(_pending_local())
    note = _manual(result)[0]
    if mutation == "owner":
        note["managed_by"] = "model"
    elif mutation == "date":
        note["date"] = "2026-10-17"
    elif mutation == "endpoint":
        note["to_name"] = "另一个地点"
    elif mutation == "missing_message":
        note["message"] = ""
    else:
        note["kind"] = "intercity"
        result["transport_coverage"][0]["kind"] = "intercity"
    assert not is_disclosed_issue("route_coverage: 第1天缺少已核验路线 西湖→灵隐寺", result)


def test_manual_disclosure_does_not_excuse_facts_missing_places_or_real_conflicts():
    result = _fallback(_pending_local())
    for issue in ("rail_fact_unverified: transport[0]", "route_fact_unverified: transport[0]",
                  "requested_place_missing: 灵隐寺", "map_coverage: 没有已核验坐标",
                  "schedule_conflict: 真实赶不上车", "time_overlap: 两活动重叠",
                  "route_coverage: 第2天缺少已核验路线 西湖→灵隐寺"):
        assert not is_disclosed_issue(issue, result)


def test_manual_fallback_does_not_replace_known_route_or_double_count_alternatives():
    raw = _local()
    raw["transport"] = [{"mode": "transit", "from_name": "西湖", "to_name": "灵隐寺", "day_index": 0,
                         "duration_min": 80, "fare_cny": 8,
                         "alternatives": [{"mode": "driving", "from_name": "西湖", "to_name": "灵隐寺",
                                           "fare_cny": 50, "instruction": "备用打车方案费用保持独立。",
                                           "source": {"kind": "inference"}}],
                         "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "known"}}]
    result = _fallback(raw)
    assert result["transport"] == Itinerary.model_validate(raw).model_dump(mode="json")["transport"]
    assert not _manual(result)


def test_obsolete_manual_disclosure_is_removed_after_local_requirement_disappears():
    result = _fallback(_pending_local())
    result["days"][0]["items"].pop()
    updated = _fallback(result)
    assert not _manual(updated)
    assert not any(note.startswith("本地接驳待自行安排：") for note in updated["unconfirmed"])


def test_route_revalidation_removes_manual_note_when_that_segment_is_verified():
    result = _fallback(_pending_local())
    result["transport"] = [{"mode": "transit", "from_name": "西湖", "to_name": "灵隐寺", "day_index": 0,
                            "duration_min": 20, "source": {"kind": "tool", "tool": "data__amap_route",
                                                           "evidence_id": "resolved-route"}}]
    itinerary = Itinerary.model_validate(result)
    _verify_route_coverage(itinerary, [], [], None)
    assert itinerary.transport_coverage[0].status == "verified"
    assert not _manual(itinerary.model_dump(mode="json"))
    assert not any(note.startswith("本地接驳待自行安排：") for note in itinerary.unconfirmed)


def test_route_revalidation_clears_manual_deadline_if_train_evidence_is_unavailable():
    raw, messages = _return(activity_end="20:46")
    raw["days"][0]["items"].pop()
    result = _fallback(_close(raw, messages)[0].model_dump(mode="json"), messages)
    itinerary = Itinerary.model_validate(result)
    _verify_route_coverage(itinerary, [], [], [])
    note = next(row for row in _manual(itinerary.model_dump(mode="json")) if row["to_name"] == "杭州东")
    assert note["arrival_deadline"] is None and note["deadline_evidence_id"] is None
    assert "20:41" not in note["message"]


def test_revalidation_does_not_assign_new_unresolved_segments_without_recovery():
    result = _fallback(_pending_local())
    result["days"].append({"date": "2026-10-17", "items": deepcopy(result["days"][0]["items"])})
    for place in result["map_places"]:
        place["day_indexes"] = [0, 1]
    itinerary = Itinerary.model_validate(result)
    itinerary.transport_coverage = required_transport(itinerary)
    issues = []
    _verify_route_coverage(itinerary, [], issues, [])
    result = itinerary.model_dump(mode="json")
    assert len(_manual(result)) == 1
    assert not is_disclosed_issue("route_coverage: 第2天缺少已核验路线 西湖→灵隐寺", result)


def test_pending_manual_handoff_passes_finalizer_and_structure_without_fake_windows():
    from agent.itinerary.pipeline import finalize_output
    from agent.itinerary.validation import check_itinerary
    from tests.conftest import tool_call

    raw = _pending_local()
    for item, duration in zip(raw["days"][0]["items"], [60, 120], strict=True):
        item.update(duration_min=duration, tips="保留用户锁定的游览时段，接驳可行性需单独确认。")
    raw["days"][0]["items"].append({
        "title": "午餐", "kind": "meal", "time_slot": "12:00-12:40", "duration_min": 40,
        "tips": "就近安排用餐，餐厅和价格待确认。", "source": {"kind": "inference"},
    })
    messages = [{"role": "user", "content": "杭州，灵隐寺游览时间10:00-12:00固定，西湖09:00-10:00。"}]
    for place in raw["map_places"]:
        evidence_id = place["source"]["evidence_id"]
        messages.extend([
            tool_call(evidence_id, "data__amap_geocode", {"address": place["name"], "city": "杭州"}),
            {"role": "tool", "tool_call_id": evidence_id, "content": json.dumps({
                "ok": True, "tool": "data__amap_geocode", "data": [{
                    "name": place["name"], "formatted_address": "杭州市" + place["name"],
                    "location": f"{place['geo']['lng']},{place['geo']['lat']}", "level": "兴趣点",
                }],
            }, ensure_ascii=False)},
        ])
    finalized, issues = finalize_output(_fallback(raw, messages), messages, render_answer=True)
    checked = check_itinerary(finalized, query=messages[0]["content"], messages=messages)
    assert checked["valid"] is True, checked["issues"]
    assert all(is_disclosed_issue(issue, finalized) for issue in issues), issues
    assert finalized["transport_coverage"][0]["status"] == "pending"
    assert _manual(finalized)[0]["departure_window"] is None
    assert finalized["days"][0]["items"][1]["fixed_time"] is True


@pytest.mark.parametrize("day_date", ["", "日期待确认", "2026-02-30", "2026-13-01"])
def test_manual_arrangement_requires_a_real_calendar_date(day_date):
    raw = _pending_local()
    raw["days"][0]["date"] = day_date
    assert not _manual(_fallback(raw))


def test_changed_place_identity_cannot_reuse_old_manual_disclosure():
    result = _fallback(_pending_local())
    result["days"][0]["items"][0]["place_ids"] = ["missing-place-id"]
    assert not is_disclosed_issue("route_coverage: 第1天缺少已核验路线 西湖→灵隐寺", result)


@pytest.mark.parametrize("identifier", [[], {}, None])
def test_malformed_manual_identifier_is_rejected_and_removed_without_crashing(identifier):
    result = _fallback(_pending_local())
    _manual(result)[0]["leg_id"] = identifier
    assert not is_disclosed_issue("route_coverage: 第1天缺少已核验路线 西湖→灵隐寺", result)
    itinerary = Itinerary.model_validate(result)
    _verify_route_coverage(itinerary, [], [], [])
    assert not _manual(itinerary.model_dump(mode="json"))
