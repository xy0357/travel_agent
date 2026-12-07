"""November 14 regressions: false booking locks and repeated schedule shifts."""

from copy import deepcopy

import pytest

from agent.itinerary.experience import (
    experience_findings,
    experience_proposals,
    movable,
)
from agent.itinerary.repairs import AnswerCandidates
from agent.itinerary.review import _apply_program_proposal, _preservation_errors
from tests.itinerary.test_experience import item


@pytest.mark.parametrize("note,allowed", [
    ("发车时间已变更为17:00，乘车日期2026-11-22。", False),
    ("乘车日期2026-11-22。", False), ("发车时间17:00。", False),
    ("发车时间11:32，到达时间10:30。", False),
    ("改为17:00发车。", False), ("列车17:00抵达。", False),
    ("实际车次G9999。", False), ("席别一等座。", False), ("票价100元/人。", False),
    ("查询于2026-11-14T12:30，已取得城市范围查询结果。", True),
    ("查询时间：2026-11-14 12:30；乘车日期2026-11-21，10:30发车，11:32到达。", True),
    ("本次城市范围查询的实际车站已确认，请携带证件。", True),
    ("请10:10到站候车，预留20分钟检票。", True),
    ("建议10:10进站安检，10:30发车，11:32抵达。", True),
    ("请10:10到站候车，列车17:00抵达。", False),
    ("请17:00到站候车。", False),
    ("二等座156元/人，3人合计468元。", True),
    ("二等座156元/人，3人合计469元。", False),
    ("二等座156元/人，2人合计312元。", False),
    ("3人合计468元/人。", False),
    (None, True),
])
def test_rail_source_notes_are_checked_in_preparation_and_full_finalization(note, allowed):
    from agent.integrations.registry import build_test_registry
    from agent.itinerary.pipeline import finalize_output
    from agent.runtime.tools import _prepare_call_arguments
    from tests.itinerary.test_verification_issue_refresh import city_departure

    before, messages = city_departure()
    before["transport"][0]["source"].update(evidence_id="outbound", note="2026-11-21 G8612 二等座156元/人，10:30发车11:32到达。")
    after = deepcopy(before)
    after["transport"][0]["source"]["note"] = note
    registry = build_test_registry()
    candidates = AnswerCandidates()
    candidates.save("draft", before)
    _, error = _prepare_call_arguments(
        name="local__submit_answer", raw_arguments=after, entry=registry.get("local__submit_answer"),
        registry=registry, plan=None, query="重庆到成都", candidates=candidates, prepare_itinerary=None, messages=messages,
    )
    finalized, issues = finalize_output(deepcopy(after), messages, render_answer=False)
    assert (not _preservation_errors(before, deepcopy(after), allow_route_rebuild=True)) == allowed
    assert (error is None) == allowed
    assert (not any(issue.startswith("rail_fact_unverified:") for issue in issues)) == allowed
    if not allowed:
        assert any(conflict["path"] == "/transport/0/source/note" for conflict in getattr(error, "field_errors", []))
        assert finalized["transport"][0]["source"]["note"]


def test_rail_group_total_requires_a_known_party_size():
    from agent.itinerary.pipeline import finalize_output
    from tests.itinerary.test_verification_issue_refresh import city_departure

    before, messages = city_departure()
    before["request_summary"].pop("travelers")
    before["transport"][0]["source"]["evidence_id"] = "outbound"
    after = deepcopy(before)
    after["transport"][0]["source"]["note"] = "3人合计468元。"
    assert _preservation_errors(before, deepcopy(after), allow_route_rebuild=True)
    _, issues = finalize_output(after, messages, render_answer=False)
    assert "rail_fact_unverified: transport[0]" in issues


@pytest.mark.parametrize("note", [
    "不把茶馆、采耳或消费项目视为已预订；可根据儿童体力提前结束。",
    "本活动未锁定，时间不固定，可按体力调整。",
    "本次安排不是固定预约，不代表已预订。",
])
def test_explicit_booking_denial_does_not_lock_an_inferred_visit(note):
    visit = item("人民公园", "19:20-20:20", tips=note)
    before = {"days": [{"date": "2026-11-21", "items": [visit]}], "transport": []}
    after = deepcopy(before)
    after["days"][0]["items"][0]["time_slot"] = "18:20-19:20"
    assert movable(visit)
    assert _preservation_errors(before, after, allow_route_rebuild=True) == []


@pytest.mark.parametrize("note", ["已预订，不可退。", "景点未预订，但此活动已支付。", "用户锁定时段，不要取消锁定。", "不允许解除锁定。"])
def test_positive_booking_clause_still_protects_the_visit(note):
    visit = item("人民公园", "19:20-20:20", tips=note)
    assert not movable(visit)
    before = {"days": [{"date": "2026-11-21", "items": [visit]}], "transport": []}
    after = deepcopy(before)
    after["days"][0]["items"][0]["time_slot"] = "18:20-19:20"
    assert _preservation_errors(before, after, allow_route_rebuild=True)


def test_model_corrected_arrival_is_not_shifted_again_using_the_old_deficit(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["transport"] = []
    draft["days"][0]["items"] = [item("西湖", "09:00-11:00", duration_min=120)]
    candidates = AnswerCandidates()
    cid = candidates.save("initial", draft)
    candidates.restrict_repair(cid, [{"code": "arrival_after_activity", "path": "/days/0/items/0/time_slot", "deficit_min": 180}])
    revised = candidates.resolve({"candidate_id": cid, "changes": [{
        "path": "/days/0/items/0/time_slot", "value": "12:00-14:00",
    }]})
    assert revised["days"][0]["items"][0]["time_slot"] == "12:00-14:00"
    assert candidates.payloads[cid] == draft


def test_arrival_shift_does_not_commit_a_time_after_midnight(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["transport"] = []
    draft["days"][0]["items"] = [item("西湖", "20:00-22:00", duration_min=120)]
    candidates = AnswerCandidates()
    cid = candidates.save("initial", draft)
    candidates.restrict_repair(cid, [{"code": "arrival_after_activity", "path": "/days/0/items/0/time_slot", "deficit_min": 180}])
    revised = candidates.resolve({"candidate_id": cid, "changes": [{
        "path": "/days/0/items/0/tips", "value": "此晚间活动仍需重新规划。",
    }]})
    assert revised["days"][0]["items"][0]["time_slot"] == "20:00-22:00"


@pytest.mark.parametrize("protected", [False, True, "booking", "duration", "transport"])
def test_late_lunch_can_be_planned_by_shortening_only_an_unlocked_visit(protected):
    visit = item("熊猫基地", "11:27-15:27", "attraction", duration_min=240, place_ids=["panda"], fixed_time=protected is True)
    meal = item("午餐休息", "15:27-16:57", "meal", duration_min=90)
    park = item("人民公园", "18:11-21:11", "attraction", duration_min=180, place_ids=["park"])
    draft = {"transport": [], "days": [{"date": "2026-11-21", "items": [visit, meal, park]}]}
    query = "成都全天游览，想去熊猫基地和人民公园"
    if protected == "booking":
        visit["tips"] = "已预订固定安排，不能调整。"
    elif protected == "duration":
        query += "，熊猫基地游览至少4小时。"
    elif protected == "transport":
        draft["transport"] = [{"day_index": 0, "departure_window": "13:00-15:00", "source": {"kind": "tool", "evidence_id": "unchanged-transfer"}}]
    original = deepcopy(draft)
    proposals = experience_proposals(draft, query, {"code": "missing_meal", "day_index": 0})
    if protected:
        assert proposals == []
    else:
        assert proposals
        revised = _apply_program_proposal(draft, proposals[0]["changes"])
        assert revised["days"][0]["items"][-1] == park
        assert not any(f["code"] == "missing_meal" for f in experience_findings(revised, "成都全天游览"))
        assert len([entry for entry in revised["days"][0]["items"] if entry["kind"] == "meal"]) == 1
        assert revised["days"][0]["items"][0]["duration_min"] >= 60
    assert draft == original


@pytest.mark.parametrize("window, verified", [
    ("11:57-12:31", True), ("11:57-11:57", False), ("11:57-14:00", False), ("11:57", False),
])
def test_rail_parent_window_must_match_the_full_verified_interval(window, verified):
    from agent.itinerary.evidence import _rail_fact_evidence_id
    from tests.itinerary.test_rail_policy import _city_station_selection

    fact, messages, evidence_id = _city_station_selection()
    fact.from_name = "金山北站"
    fact.route_steps[0].from_name = "金山北站"
    fact.departure_window = window
    actual = _rail_fact_evidence_id(fact, messages, evidence_id, "2026-10-26", "上海", "杭州")
    assert actual == (evidence_id if verified else None)


@pytest.mark.parametrize("conflicting_id", [False, True])
def test_day_replacement_retains_the_source_of_an_unchanged_verified_item(sample_itinerary, conflicting_id):
    draft = deepcopy(sample_itinerary)
    draft["transport"] = []
    train = item("杭州东站→上海虹桥站", "09:00-10:00", "transport", duration_min=60,
                 tips="G100次，二等座100元/人。", source={"kind": "tool", "tool": "rail__get-tickets",
                 "evidence_id": "confirmed", "confidence": 0.95, "note": "原始票据证据。"})
    draft["days"][0]["items"] = [train]
    candidates = AnswerCandidates()
    cid = candidates.save("draft", draft)
    candidates.restrict_repair(cid, [{"code": "missing_meal", "path": "/days/0/items"}])
    copied = deepcopy(train)
    copied["source"] = {"kind": "tool", "tool": "rail__get-tickets", "confidence": 0.7}
    if conflicting_id:
        copied["source"]["evidence_id"] = "a-different-ticket"
    changes = [{"path": "/days/0/items", "value": [copied, item("午餐", "12:00-13:00", "meal", duration_min=60)]}]
    if conflicting_id:
        with pytest.raises(ValueError, match="锁定"):
            candidates.resolve({"candidate_id": cid, "changes": changes})
    else:
        revised = candidates.resolve({"candidate_id": cid, "changes": changes})
        assert revised["days"][0]["items"][0]["source"] == {**train["source"], "confidence": 0.7}
    assert candidates.payloads[cid] == draft


@pytest.mark.parametrize("verified_alternative", [False, True])
def test_optional_rail_alternative_can_change_without_unlocking_the_primary(sample_itinerary, verified_alternative):
    draft = deepcopy(sample_itinerary)
    draft["transport"] = [{"mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站",
        "summary": "G100次，二等座100元/人。", "fare_cny": 100,
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "primary"},
        "alternatives": [{"mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站",
            "instruction": "备选车次未核验，待重新查询。", "source": {"kind": "inference"}}]}]
    if verified_alternative:
        draft["transport"][0]["alternatives"][0]["source"] = {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "confirmed-alternative"}
    candidates = AnswerCandidates()
    cid = candidates.save("draft", draft)
    candidates.restrict_repair(cid, [{"code": "rail_alternative_unverified", "path": "/transport/0/alternatives/0"}])
    replacement = {"mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站",
                   "instruction": "其他班次、时刻及价格均待重新查询，尚无可推荐的已核验备选。", "source": {"kind": "inference"}}
    patch = {"candidate_id": cid, "changes": [{"path": "/transport/0/alternatives/0", "value": replacement}]}
    revised = candidates.resolve(patch)
    assert revised["transport"][0]["alternatives"][0] == replacement
    assert revised["transport"][0]["source"] == draft["transport"][0]["source"]
    assert revised["transport"][0]["fare_cny"] == 100
    assert candidates.payloads[cid] == draft
@pytest.mark.parametrize("duration,expected", [("01:04", False), ("01:08", True)])
def test_rail_note_duration_is_not_a_departure_clock(duration, expected):
    from agent.itinerary.locks import rail_note_conflicts

    row = {"summary": "G8608次二等座156元/人", "departure_window": "09:13-10:17", "duration_min": 64,
           "fare_cny": 156, "source": {"kind": "tool", "tool": "rail__get-tickets", "note": f"历时{duration}"}}
    assert bool(rail_note_conflicts(row, travel_date="2026-11-21")) is expected


@pytest.mark.parametrize("verified,changed", [(False, "unknown"), (True, "metadata"), (True, "temperature")])
def test_weather_lock_protects_forecast_facts_instead_of_unknown_placeholders(verified, changed):
    from copy import deepcopy

    from agent.itinerary.locks import preservation_errors

    before = {"request_summary": {}, "transport": [], "days": [{"date": "2026-11-21", "items": [],
              "weather": {"text": "晴" if verified else "天气待查询", "temp_min": 10 if verified else None,
                          "temp_max": 20 if verified else None, "alerts": [], "source": {
                              "kind": "tool" if verified else "inference", "tool": "weather" if verified else None,
                              "evidence_id": "forecast" if verified else None, "confidence": 0.7}}}]}
    after = deepcopy(before)
    if changed == "unknown":
        after["days"][0]["weather"] = None
    elif changed == "metadata":
        after["days"][0]["weather"]["source"].update(confidence=0.8, note="出行前复查")
    else:
        after["days"][0]["weather"]["temp_max"] = 30
    assert bool(preservation_errors(before, after, allow_route_rebuild=True)) is (changed == "temperature")

