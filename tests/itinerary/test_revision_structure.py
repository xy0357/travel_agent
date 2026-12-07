"""Revisions must not corrupt drafts before schema checking or repair context."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.repairs import AnswerCandidates


@pytest.mark.parametrize("change_kind", ["endpoint", "window", "locked_window"])
def test_activity_revision_refreshes_only_stale_inherited_transfer(sample_itinerary, change_kind):
    from agent.itinerary.routes import normalize_self_arranged_transfers
    from agent.itinerary.schedule import route_schedule_check
    from agent.schemas import Itinerary

    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {"title": "孤山", "kind": "sight", "time_slot": "09:00-10:00", "source": {"kind": "knowledge"}},
        {"title": "西泠印社", "kind": "sight", "time_slot": "10:30-11:30", "source": {"kind": "knowledge"}},
    ]
    original = Itinerary.model_validate(sample_itinerary)
    normalize_self_arranged_transfers(original)
    assert original.transport[0].departure_window == "10:00-10:30"
    if change_kind == "locked_window":
        original.transport[0].summary += "时段已锁定。"
    draft = original.model_dump(mode="json")
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", draft)
    candidates.restrict_repair(candidate_id, [{"code": "daily_sight_count", "path": "/days/0/items"}])
    change = (
        {"path": "/days/0/items/1/title", "value": "岳王庙"} if change_kind == "endpoint"
        else {"path": "/days/0/items/1/time_slot", "value": "10:15-11:30"}
    )

    revised = Itinerary.model_validate(candidates.resolve({"candidate_id": candidate_id, "changes": [change]}))
    conflicts, _ = route_schedule_check(revised)
    if change_kind == "locked_window":
        assert revised.transport[0] == original.transport[0]
        assert any(error["code"] == "self_arranged_window_conflict" for error in conflicts)
    else:
        assert not conflicts
        normalize_self_arranged_transfers(revised)
        expected = ("岳王庙", "10:00-10:30") if change_kind == "endpoint" else ("西泠印社", "10:00-10:15")
        assert [(leg.to_name, leg.departure_window) for leg in revised.transport] == [expected]
        assert revised.transport[0].source.evidence_id is None
    assert candidates.payloads[candidate_id] == draft


@pytest.mark.parametrize("route_is_editable", [False, True])
def test_day_only_repair_omits_read_only_map_steps_but_keeps_exact_rail_context(sample_itinerary, route_is_editable):
    route = sample_itinerary["transport"][0]
    route["source"] = {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map-1"}
    rail = deepcopy(route)
    rail.update(mode="rail", source={"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail-1"})
    sample_itinerary["transport"].append(rail)
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", sample_itinerary)
    errors = [{"code": "constraint_exceeded", "path": "/days/0/items"}]
    if route_is_editable:
        errors.append({"code": "route_fact_unverified", "path": "/transport/0"})
    drafts.restrict_repair(candidate_id, errors)

    task = drafts.repair_task(candidate_id)

    assert task["fields"]["/days/0/items"] == sample_itinerary["days"][0]["items"]
    assert task["context"]["/transport/0"]["duration_min"] == 30
    assert task["context"]["/transport/0"]["source"]["evidence_id"] == "map-1"
    assert task["context"]["/transport/1"]["route_steps"] == rail["route_steps"]
    if route_is_editable:
        assert task["fields"]["/transport/0"] == route
        assert task["context"]["/transport/0"]["route_steps"] == route["route_steps"]
    else:
        assert "route_steps" not in task["context"]["/transport/0"]
        assert "alternatives" not in task["context"]["/transport/0"]
        assert "/days/0/items" not in task["context"]
    assert drafts.payloads[candidate_id] == sample_itinerary


def test_missing_answer_can_be_restored_even_when_rendered_text_is_unchanged(sample_itinerary):
    from agent.itinerary.rendering import prepare_local_itinerary

    draft = prepare_local_itinerary(deepcopy(sample_itinerary))
    draft.pop("answer")
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", draft)
    drafts.restrict_repair(candidate_id, [{"path": "/answer"}])

    revised = drafts.resolve({"candidate_id": candidate_id, "changes": [
        {"path": "/answer", "value": sample_itinerary["answer"]},
    ]})

    assert revised["answer"] == sample_itinerary["answer"]
    assert "answer" not in drafts.payloads[candidate_id]


def test_unchanged_answer_still_rejects_no_progress(sample_itinerary):
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", sample_itinerary)
    drafts.restrict_repair(candidate_id, [{"path": "/answer"}])

    with pytest.raises(ValueError, match="修订无进展"):
        drafts.resolve({"candidate_id": candidate_id, "changes": [
            {"path": "/answer", "value": sample_itinerary["answer"]},
        ]})


def test_correcting_duration_is_progress_even_when_renderer_would_derive_it(sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["duration_min"] = 60
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", sample_itinerary)
    drafts.restrict_repair(candidate_id, [{"code": "duration_mismatch", "path": "/days/0/items/0/duration_min"}])
    revised = drafts.resolve({"candidate_id": candidate_id, "changes": [
        {"path": "/days/0/items/0/duration_min", "value": 120},
    ]})
    assert revised["days"][0]["items"][0]["duration_min"] == 120
    assert drafts.payloads[candidate_id]["days"][0]["items"][0]["duration_min"] == 60


@pytest.mark.parametrize("path", ["/transport", "/transport/0", "/transport/0/source"])
def test_revision_decodes_json_containers_before_repair_helpers(sample_itinerary, path):
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", sample_itinerary)
    transport = deepcopy(sample_itinerary["transport"])
    transport[0]["summary"] = "交通时刻仍待核验"
    transport[0]["source"] = {"kind": "inference", "note": "重新核验"}
    value = {"/transport": transport, "/transport/0": transport[0],
             "/transport/0/source": transport[0]["source"]}[path]
    drafts.restrict_repair(candidate_id, [{"path": path}])

    revised = drafts.resolve({"candidate_id": candidate_id, "changes": [
        {"path": path, "value": json.dumps(value, ensure_ascii=False)},
    ]})

    assert isinstance(revised["transport"], list)
    assert isinstance(revised["transport"][0], dict)
    assert revised["transport"][0]["source"] == {"kind": "inference", "note": "重新核验"}
    assert drafts.payloads[candidate_id] == sample_itinerary


@pytest.mark.parametrize("value", ["not JSON", '"text"', '["bad leg"]', {"mode": "rail"}, None])
def test_revision_rejects_malformed_transport_atomically(sample_itinerary, value):
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", sample_itinerary)
    drafts.restrict_repair(candidate_id, [{"path": "/transport"}])

    with pytest.raises(ValueError, match="/transport"):
        drafts.resolve({"candidate_id": candidate_id, "changes": [
            {"path": "/transport/0/summary", "value": "不得写入的局部变化"},
            {"path": "/transport", "value": value},
        ]})

    assert drafts.calls == {"draft": candidate_id}
    assert drafts.payloads == {candidate_id: sample_itinerary}


def test_encoded_parent_revision_still_projects_only_allowed_children(sample_itinerary):
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", sample_itinerary)
    drafts.restrict_repair(candidate_id, [{"path": "/transport/0/summary"}])
    leg = deepcopy(sample_itinerary["transport"][0])
    leg.update(summary="已调整交通说明", from_name="不允许修改的起点")

    revised = drafts.resolve({"candidate_id": candidate_id, "changes": [
        {"path": "/transport/0", "value": json.dumps(leg, ensure_ascii=False)},
    ]})

    assert revised["transport"][0]["summary"] == "已调整交通说明"
    assert revised["transport"][0]["from_name"] == "杭州东站"


@pytest.mark.parametrize("encoded", [
    '{"kind":"inference","kind":"tool"}',
    '{"kind":"inference","note":NaN}',
    '{"kind":"inference","note":Infinity}',
])
def test_encoded_revision_rejects_ambiguous_or_non_json_values_atomically(sample_itinerary, encoded):
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", sample_itinerary)
    drafts.restrict_repair(candidate_id, [{"path": "/transport/0/source"}])
    before = deepcopy(drafts.payloads)

    with pytest.raises(ValueError, match="/transport/0/source"):
        drafts.resolve({"candidate_id": candidate_id, "changes": [
            {"path": "/transport/0/source", "value": encoded},
        ]})

    assert drafts.payloads == before


def test_any_repair_preserves_locked_activities(sample_itinerary):
    drafts = AnswerCandidates()
    sample_itinerary["days"][0]["items"][0]["fixed_time"] = True
    candidate_id = drafts.save("draft", sample_itinerary)
    drafts.restrict_repair(candidate_id, [{"code": "duration_mismatch", "path": "/days/0/items"}])
    items = deepcopy(sample_itinerary["days"][0]["items"])
    items[0]["time_slot"] = "10:30-12:30"

    with pytest.raises(ValueError, match="锁定"):
        drafts.resolve({"candidate_id": candidate_id, "changes": [{"path": "/days/0/items", "value": items}]})

    assert drafts.payloads[candidate_id] == sample_itinerary


@pytest.mark.parametrize("tool", ["data__amap_geocode", "osm__routeDistance"])
def test_local_repair_can_move_a_located_activity_without_changing_its_place(sample_itinerary, tool):
    draft = deepcopy(sample_itinerary)
    draft["transport"] = []
    visit = draft["days"][0]["items"][0]
    visit.update(place_ids=["west-lake"], source={"kind": "tool", "tool": tool, "evidence_id": "place-or-route"})
    drafts = AnswerCandidates()
    cid = drafts.save("draft", draft)
    drafts.restrict_repair(cid, [{"path": "/days/0/items"}])
    items = deepcopy(draft["days"][0]["items"])
    items[0]["time_slot"] = "10:30-12:30"
    revised = drafts.resolve({"candidate_id": cid, "changes": [{"path": "/days/0/items", "value": items}]})
    assert revised["days"][0]["items"][0]["time_slot"] == "10:30-12:30"
    assert revised["days"][0]["items"][0]["place_ids"] == ["west-lake"]
    assert drafts.payloads[cid] == draft


def test_local_parent_replacement_keeps_rail_identity_after_lunch_insertion(sample_itinerary):
    from tests.runtime.test_regeneration_locks import _semantic_lock_draft

    draft = _semantic_lock_draft(sample_itinerary)
    drafts = AnswerCandidates()
    cid = drafts.save("draft", draft)
    drafts.restrict_repair(cid, [{"path": "/days/0/items"}, {"path": "/transport/0"}])
    items = deepcopy(draft["days"][0]["items"])
    items[1]["tips"] += "请随身携带证件。"
    items[1]["source"].pop("evidence_id")
    items[1]["source"]["note"] = "更新展示说明"
    items.insert(1, {"title": "午餐", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60,
                     "source": {"kind": "inference"}})
    leg = deepcopy(draft["transport"][0])
    leg["source"].pop("evidence_id")
    leg["summary"] += "请提前到站。"
    revised = drafts.resolve({"candidate_id": cid, "changes": [
        {"path": "/days/0/items", "value": items}, {"path": "/transport/0", "value": leg}]})
    assert revised["days"][0]["items"][2]["source"]["evidence_id"] == "ticket"
    assert revised["days"][0]["items"][2]["source"]["note"] == "更新展示说明"
    assert revised["transport"][0]["source"]["evidence_id"] == "ticket"
    assert drafts.payloads[cid] == draft


def test_replacing_day_items_keeps_existing_nonconflicting_lunch(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["transport"] = []
    lunch = {"title": "就近午餐", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60,
             "tips": "地点和价格待确认。", "source": {"kind": "inference"}}
    draft["days"][0]["items"].append(lunch)
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", draft)
    drafts.restrict_repair(candidate_id, [{"code": "empty_day", "path": "/days/0/items"}])
    items = deepcopy(draft["days"][0]["items"][:1])
    items[0]["tips"] = "修复只改这条游览说明，已落实的餐休继续保留。"
    revised = drafts.resolve({"candidate_id": candidate_id, "changes": [{"path": "/days/0/items", "value": items}]}, query="杭州全天游览")
    assert lunch in revised["days"][0]["items"]
    assert drafts.payloads[candidate_id] == draft


@pytest.mark.parametrize("blocking", ["activity", "rail", "exempt", "cancel_rest"])
def test_break_restoration_respects_conflicts_and_explicit_cancellation(sample_itinerary, blocking):
    draft = deepcopy(sample_itinerary)
    draft["transport"] = []
    title = "午间休息" if blocking == "cancel_rest" else "就近午餐"
    planned_break = {"title": title, "kind": "rest" if blocking == "cancel_rest" else "meal",
                     "time_slot": "12:00-13:00", "duration_min": 60, "source": {"kind": "inference"}}
    draft["days"][0]["items"].append(planned_break)
    if blocking == "rail":
        draft["transport"] = [{"mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站",
            "departure_window": "12:00-13:00", "day_index": 0,
            "summary": "G100次，二等座100元。", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail"}}]
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", draft)
    drafts.restrict_repair(candidate_id, [{"code": "empty_day", "path": "/days/0/items"}])
    items = deepcopy(draft["days"][0]["items"][:1])
    items[0]["tips"] = "保留上午游览，调整其余日程。"
    if blocking == "activity":
        items.append({"title": "中国丝绸博物馆", "time_slot": "12:00-13:00", "duration_min": 60,
                      "source": {"kind": "inference"}})
    query = {"exempt": "杭州全天游览，不安排午餐。", "cancel_rest": "杭州全天游览，需要午休，现在取消午休。"}.get(blocking, "杭州全天游览")
    revised = drafts.resolve({"candidate_id": candidate_id, "changes": [{"path": "/days/0/items", "value": items}]}, query=query)
    assert planned_break not in revised["days"][0]["items"]
    assert revised["transport"] == draft["transport"]
    assert drafts.payloads[candidate_id] == draft


def test_adding_unoffered_rail_still_cannot_bypass_preservation(sample_itinerary):
    drafts = AnswerCandidates()
    sample_itinerary["transport"] = []
    candidate_id = drafts.save("draft", sample_itinerary)
    drafts.restrict_repair(candidate_id, [{"code": "rail_evidence_mismatch", "path": "/transport/0"}])
    invented = {"mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站", "summary": "G100 二等座100元",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "invented"}}
    with pytest.raises(ValueError, match="锁定"):
        drafts.resolve({"candidate_id": candidate_id, "changes": [{"path": "/transport/0", "value": invented}]})
    assert drafts.payloads[candidate_id] == sample_itinerary


def test_adding_a_suggested_ticket_is_not_changing_an_existing_locked_ticket(sample_itinerary):
    from agent.schemas import TransportItem

    draft = deepcopy(sample_itinerary)
    draft["transport"] = []
    replacement = TransportItem.model_validate({
        "mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站", "day_index": 0,
        "departure_window": "18:00-19:00", "duration_min": 60, "fare_cny": 100,
        "summary": "G100次，2026-10-01，18:00-19:00，二等座100元/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "ticket"},
    }).model_dump(mode="json")
    change = {"path": "/transport/0", "value": replacement}
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", draft)
    drafts.restrict_repair(candidate_id, [{"code": "rail_evidence_mismatch", "path": "/transport/0",
                                          "available_candidates": [{"suggested_change": change}]}])
    revised = drafts.resolve({"candidate_id": candidate_id, "changes": [change]})
    assert revised["transport"] == [replacement]


@pytest.mark.parametrize("difference", ["metadata", "wrong_day", "fare", "evidence"])
def test_selected_rail_compares_ticket_facts_and_resolves_day_from_its_date(sample_itinerary, difference):
    from agent.schemas import TransportItem

    draft = deepcopy(sample_itinerary)
    draft["transport"] = [{"mode": "rail", "from_name": "杭州", "to_name": "上海", "summary": "待核验",
                           "source": {"kind": "knowledge"}}]
    ticket = {"date": "2026-10-01", "from_station": "杭州东", "to_station": "上海虹桥", "train_code": "G100",
              "seat": "二等座", "fare_cny_per_person": 100, "departure_time": "18:00", "arrival_time": "19:00",
              "duration_min": 60, "evidence_id": "verified-ticket"}
    leg = TransportItem.model_validate({"status": "verified", "mode": "rail", "from_name": "杭州东站",
        "to_name": "上海虹桥站", "departure_window": "18:00-19:00", "duration_min": 60, "fare_cny": 100,
        "summary": "G100次，2026-10-01，18:00-19:00，二等座，票价100元/人。",
        "route_steps": [{"mode": "rail", "from_name": "杭州东站", "to_name": "上海虹桥站", "instruction": "乘坐G100次，二等座100元/人。",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "verified-ticket"}}],
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "verified-ticket"},
    }).model_dump(mode="json")
    ticket["suggested_change"] = {"path": "/transport/0", "value": deepcopy(leg)}
    leg["day_index"] = 0
    leg["source"]["confidence"] = leg["route_steps"][0]["source"]["confidence"] = 1
    if difference == "wrong_day":
        draft["days"][0]["date"] = "2026-10-02"
    elif difference == "fare":
        leg["fare_cny"] = 99
    elif difference == "evidence":
        leg["source"]["evidence_id"] = "another-ticket"
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", draft)
    drafts.restrict_repair(candidate_id, [{"code": "rail_evidence_mismatch", "path": "/transport/0",
                                          "available_candidates": [ticket]}])
    patch = {"candidate_id": candidate_id, "changes": [{"path": "/transport/0", "value": leg}]}
    if difference == "metadata":
        revised = drafts.resolve(patch)
        assert revised["transport"][0] == leg
    else:
        with pytest.raises(ValueError, match="锁定"):
            drafts.resolve(patch)
    assert drafts.payloads[candidate_id] == draft


def test_lock_rejection_identifies_exact_field_and_original_value(sample_itinerary):
    drafts = AnswerCandidates()
    sample_itinerary["days"][0]["items"][0]["fixed_time"] = True
    candidate_id = drafts.save("draft", sample_itinerary)
    drafts.restrict_repair(candidate_id, [{"path": "/days/0/items"}])
    items = deepcopy(sample_itinerary["days"][0]["items"])
    items[0]["time_slot"] = "10:30-12:30"
    with pytest.raises(ValueError) as caught:
        drafts.resolve({"candidate_id": candidate_id, "changes": [{"path": "/days/0/items", "value": items}]})
    errors = getattr(caught.value, "field_errors", [])
    conflict = next(error for error in errors if error["path"] == "/days/0/items/0/time_slot")
    assert conflict["expected"] == "09:30-11:30"
    assert conflict["actual"] == "10:30-12:30"
    assert "锁定" in conflict["message"]
    assert drafts.payloads[candidate_id] == sample_itinerary


@pytest.mark.parametrize("protection", ["unbound", "evidence", "nested_evidence", "booked"])
def test_declared_verified_rail_can_use_exact_candidate_when_error_says_it_is_unverified(sample_itinerary, protection):
    from agent.schemas import TransportItem

    raw = deepcopy(sample_itinerary)
    raw["transport"] = [{"status": "verified", "mode": "rail", "from_name": "上海虹桥站",
        "to_name": "杭州东站", "summary": "G100 二等座，班次待核验", "source": {"kind": "tool", "tool": "rail__get-tickets"}}]
    if protection == "evidence":
        raw["transport"][0]["source"]["evidence_id"] = "existing"
    elif protection == "nested_evidence":
        raw["transport"][0]["route_steps"] = [{"mode": "rail", "instruction": "已取得的实际铁路班次证据。",
            "from_name": "上海虹桥站", "to_name": "杭州东站",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "existing"}}]
    elif protection == "booked":
        raw["transport"][0]["summary"] = "已预订G100二等座"
    corrected = TransportItem.model_validate({"status": "verified", "mode": "rail", "from_name": "上海虹桥站",
        "to_name": "杭州东站", "summary": "G100 二等座，08:00-09:00，100元/人", "departure_window": "08:00-09:00",
        "duration_min": 60, "fare_cny": 100, "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "actual"},
    }).model_dump(mode="json")
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", raw)
    drafts.restrict_repair(candidate_id, [{"code": "rail_evidence_mismatch", "path": "/transport/0",
        "available_candidates": [{"suggested_change": {"path": "/transport/0", "value": corrected}}]}])
    patch = {"candidate_id": candidate_id, "changes": [{"path": "/transport/0", "value": corrected}]}
    if protection == "unbound":
        assert drafts.resolve(patch)["transport"][0] == corrected
    else:
        with pytest.raises(ValueError, match="锁定"):
            drafts.resolve(patch)
    assert drafts.payloads[candidate_id] == raw


@pytest.mark.parametrize("transport, days", [
    ('[{"mode":"rail"}]', [{"date": "2026-10-01", "items": []}]),
    (["broken leg", {"day_index": 0}], ["broken day"]),
    ([{"day_index": 0}], [{"date": "2026-10-01", "items": "broken items"}]),
    ([{"day_index": 0}], [{"date": "2026-10-01", "items": ["broken item"]}]),
    ({"unexpected": "object"}, {"unexpected": "object"}),
])
def test_legacy_corrupt_drafts_produce_repair_context_without_crashing(transport, days):
    drafts = AnswerCandidates()
    candidate_id = drafts.save("draft", {"transport": transport, "days": days})
    drafts.restrict_repair(candidate_id, [{"path": "/transport"}, {"path": "/days/0/items"}])

    task = drafts.repair_task(candidate_id)

    assert task["fields"]["/transport"] == transport
    assert task["allowed_paths"] == ["/days/0/items", "/transport"]
    assert isinstance(task["context"], dict)
