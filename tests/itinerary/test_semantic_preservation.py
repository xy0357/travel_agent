"""Preserve travel facts while allowing presentation and invalid-source repairs."""

from copy import deepcopy

import pytest

from agent.itinerary.locks import has_explicit_lock, preservation_errors


@pytest.mark.parametrize("note", ["非固定班次，具体接驳尚待确认", "非锁定时段，仅作规划建议"])
def test_nonfixed_inferred_arrival_can_be_replanned_without_a_booking(sample_itinerary, note):
    before = deepcopy(sample_itinerary)
    item = before["days"][0]["items"][0]
    item.update(title="苏州南站到达", kind="transport", fixed_time=False,
                source={"kind": "inference", "note": note})
    after = deepcopy(before)
    after["days"][0]["items"][0].update(title="到站后接驳准备", time_slot="10:00-11:00", duration_min=60)
    assert preservation_errors(before, after, allow_route_rebuild=True) == []
from agent.itinerary.repairs import AnswerCandidates


def _rail_draft(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["travelers"] = 3
    draft["transport"] = [{
        "mode": "rail", "day_index": 0, "from_name": "重庆西站", "to_name": "成都东站",
        "departure_window": "10:40-11:46", "duration_min": 66, "fare_cny": 158,
        "summary": "G8614次，二等座158元/人。",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"},
    }]
    draft["days"][0]["items"] = [{
        "title": "重庆西站→成都东站（G8614）", "kind": "transport", "time_slot": "10:40-11:46",
        "duration_min": 66, "fixed_time": True, "tips": "G8614次，二等座158元/人。",
        "source": deepcopy(draft["transport"][0]["source"]),
    }]
    return draft


def test_rail_text_can_add_matching_date_and_per_person_label_when_day_index_is_missing(sample_itinerary):
    before = _rail_draft(sample_itinerary)
    before["request_summary"].update(
        origin="重庆", destination="成都", start_date="2026-11-24", end_date="2026-11-25",
    )
    before["days"] = [{"date": "2026-11-24", "items": []}, {"date": "2026-11-25", "items": []}]
    before["days"][0]["items"] = []
    before["transport"] = [{
        "mode": "rail", "day_index": None, "from_name": "重庆西站", "to_name": "成都东站",
        "departure_window": "09:13-10:17", "duration_min": 64, "fare_cny": 149,
        "summary": "G8608次，09:13-10:17，二等座，149元。",
        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"},
    }]
    after = deepcopy(before)
    after["transport"][0]["summary"] = "G8608次，2026-11-24，09:13-10:17，二等座，票价149元/人。"

    assert preservation_errors(before, after, allow_route_rebuild=True) == []


def test_rail_text_still_rejects_a_date_that_conflicts_with_the_selected_direction(sample_itinerary):
    before = _rail_draft(sample_itinerary)
    before["request_summary"].update(
        origin="重庆", destination="成都", start_date="2026-11-24", end_date="2026-11-25",
    )
    before["transport"][0].update(
        day_index=None, from_name="重庆西站", to_name="成都东站", fare_cny=149,
        summary="G8608次，09:13-10:17，二等座，149元。",
    )
    after = deepcopy(before)
    after["transport"][0]["summary"] = "G8608次，2026-11-25，09:13-10:17，二等座，票价149元/人。"

    errors = preservation_errors(before, after, allow_route_rebuild=True)
    assert any(error["path"] == "/transport/0/summary" for error in errors)


def test_budget_line_identity_is_not_misread_as_a_product_reference():
    line_id = "budget-1234567890abcdef"
    before = {
        "request_summary": {}, "transport": [], "days": [],
        "budget_estimate": {"total_cny": 300, "breakdown": [{
            "id": line_id, "item": "往返铁路", "amount_cny": 300,
            "unit_price_cny": 150, "quantity": 2, "unit": "人", "product_id": None,
            "basis": "G1001/G1002二等座各150元/人",
        }]},
        "advisories": [{"code": "budget_line_provenance", "line_id": line_id,
                        "line_index": 0, "status": "planning_estimate",
                        "sources": [{"kind": "tool", "tool": "rail__get-tickets",
                                     "evidence_id": "rail-source"}]}],
    }
    after = deepcopy(before)
    after_line = after["budget_estimate"]["breakdown"][0]
    after_line.pop("id")
    after_line["product_id"] = line_id

    errors = preservation_errors(before, after, allow_route_rebuild=True, allow_budget_rebuild=True)

    assert errors == []
    assert after_line["id"] == line_id
    assert after_line["product_id"] is None


@pytest.mark.parametrize("note,locked", [
    ("采耳建议选茶社内固定摊位，费用未核验。", False),
    ("酒店有固定停车位。", False), ("活动时间固定，不可调整。", True),
    ("已固定活动时段。", True), ("固定预约，已支付。", True),
])
def test_fixed_amenities_do_not_claim_a_booking(note, locked):
    assert has_explicit_lock(note) is locked


@pytest.mark.parametrize("note,locked", [
    ("酒店已订。", True), ("景点已预约。", True), ("预约成功，请准时到场。", True),
    ("预订成功，请保留凭证。", True), ("车票已预订。", True),
    ("酒店并非已订。", False), ("地点核验不代表已预约。", False),
    ("该景点尚未预约成功。", False), ("酒店未预订成功。", False),
    ("不把路线查询当作已订。", False),
    ("不把查询结果视为预约成功。", False),
    ("已确认坐标，已确认路线，具体预订待处理。", False),
    ("已确认路线和票价，尚未预约成功。", False),
])
def test_booking_synonyms_protect_reservations_without_locking_ordinary_facts(note, locked):
    assert has_explicit_lock(note) is locked


@pytest.mark.parametrize("note,booked", [
    ("用户已预订，不可退。", True), ("本次查询结果不代表已预订。", False),
])
def test_invalid_fact_repair_respects_explicit_booking_in_source_note(sample_itinerary, note, booked):
    from agent.itinerary.locks import preservation_snapshot

    before = _rail_draft(sample_itinerary)
    before["days"][0]["items"][0]["source"]["note"] = note
    after = deepcopy(before)
    after["days"][0]["items"][0]["time_slot"] = "10:41-11:47"
    after["days"][0]["items"][0]["source"]["evidence_id"] = "requeried-ticket"
    invalid_paths = {"/days/0/items/0": "outbound"}
    errors = preservation_errors(before, after, allow_route_rebuild=True, invalid_fact_paths=invalid_paths)
    assert bool(errors) is booked
    snapshot = preservation_snapshot(before, invalid_fact_paths=invalid_paths)
    assert bool(snapshot["preserved_days"]) is booked


@pytest.mark.parametrize("mutation", [None, "station", "direction", "train", "fare", "time", "evidence"])
def test_rail_day_label_can_change_only_when_the_journey_is_unchanged(sample_itinerary, mutation):
    before = _rail_draft(sample_itinerary)
    after = deepcopy(before)
    train = after["days"][0]["items"][0]
    train["title"] = "重庆西站出发"
    train["tips"] = "G8614次，重庆西站至成都东站，10:40-11:46，历时66分钟，二等座158元/人；建议10:00到站候车。"
    train["source"].pop("evidence_id")
    if mutation == "station":
        train["title"] = "重庆北站出发"
    elif mutation == "direction":
        train["title"] = "成都东站出发"
    elif mutation == "train":
        train["tips"] = train["tips"].replace("G8614", "G8618")
    elif mutation == "fare":
        train["tips"] = train["tips"].replace("158元", "159元")
    elif mutation == "time":
        train["time_slot"] = "10:41-11:47"
    elif mutation == "evidence":
        train["source"]["evidence_id"] = "different-ticket"
    errors = preservation_errors(before, after, allow_route_rebuild=True)
    assert bool(errors) is (mutation is not None)
    if mutation is None:
        assert train["title"] == "重庆西站出发"
        assert train["source"]["evidence_id"] == "outbound"
    assert before["days"][0]["items"][0]["title"] == "重庆西站→成都东站（G8614）"


@pytest.mark.parametrize("mutation", [None, "amount_cny", "unit_price_cny", "quantity", "unit", "applies_to", "train"])
def test_sourced_rail_budget_matches_unique_unchanged_prices_after_relabeling(sample_itinerary, mutation):
    before = _rail_draft(sample_itinerary)
    line = {"id": "outbound-budget", "item": "去程铁路", "amount_cny": 474,
            "unit_price_cny": 158, "quantity": 3, "unit": "人", "applies_to": "2成人和1儿童",
            "basis": "G8614二等座158元/人，儿童优惠待确认。"}
    before["budget_estimate"] = {"total_cny": 474, "breakdown": [line]}
    before["advisories"] = [{"code": "budget_line_provenance", "line_id": "outbound-budget",
                            "line_index": 0, "status": "verified", "sources": []}]
    after = deepcopy(before)
    replacement = after["budget_estimate"]["breakdown"][0]
    replacement.pop("id")
    replacement.update(item="去程二等座参考预留", unit="人次", applies_to="2成人及1儿童",
                       basis="来源rail__get-tickets：G8614成人158元/单程。儿童优惠待确认。")
    if mutation in {"amount_cny", "unit_price_cny", "quantity"}:
        replacement[mutation] += 1
    elif mutation == "unit":
        replacement["unit"] = "家庭"
    elif mutation == "applies_to":
        replacement["applies_to"] = "1成人及2儿童"
    elif mutation == "train":
        replacement["basis"] = replacement["basis"].replace("G8614", "G8618")
    errors = preservation_errors(before, after, allow_route_rebuild=True, allow_budget_rebuild=True)
    assert bool(errors) is (mutation is not None)


def test_invalid_rail_source_can_be_corrected_without_releasing_other_facts(sample_itinerary):
    draft = _rail_draft(sample_itinerary)
    train = draft["days"][0]["items"][0]
    train["title"] = "重庆西站出发（G8608次）"
    train["time_slot"] = "09:13-10:17"
    train["duration_min"] = 64
    train["tips"] = "G8608次，二等座149元/人。"
    train["source"]["evidence_id"] = "unsupported"
    candidates = AnswerCandidates()
    cid = candidates.save("draft", draft)
    candidates.restrict_repair(cid, [{"code": "rail_evidence_mismatch", "path": "/days/0/items/0",
                                    "invalid_evidence_id": "unsupported"}])
    corrected = deepcopy(_rail_draft(sample_itinerary)["days"][0]["items"][0])
    repaired = candidates.resolve({"candidate_id": cid, "changes": [{"path": "/days/0/items/0", "value": corrected}]})
    assert repaired["days"][0]["items"][0] == corrected
    assert repaired["transport"] == draft["transport"]
    assert candidates.payloads[cid] == draft


@pytest.mark.parametrize("booked", [False, True])
def test_invalid_route_source_can_be_corrected_but_an_actual_booking_stays_locked(sample_itinerary, booked):
    draft = _rail_draft(sample_itinerary)
    route = {"mode": "taxi", "from_name": "成都东站", "to_name": "人民公园", "duration_min": 35,
             "fare_cny": 40, "summary": "已预订不可退。" if booked else "市内路线待重新核验。",
             "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "unsupported-route"}}
    draft["transport"].append(route)
    candidates = AnswerCandidates()
    cid = candidates.save("draft", draft)
    candidates.restrict_repair(cid, [{"code": "route_fact_unverified", "path": "/transport/1",
                                    "invalid_evidence_id": "unsupported-route"}])
    corrected = deepcopy(route)
    corrected["source"]["evidence_id"] = "requeried-route"
    patch = {"candidate_id": cid, "changes": [{"path": "/transport/1", "value": corrected}]}
    if booked:
        with pytest.raises(ValueError, match="锁定"):
            candidates.resolve(patch)
    else:
        repaired = candidates.resolve(patch)
        assert repaired["transport"][1]["source"]["evidence_id"] == "requeried-route"
        assert repaired["transport"][0] == draft["transport"][0]
    assert candidates.payloads[cid] == draft


@pytest.mark.parametrize("booking", [None, "text", "tool"])
def test_regeneration_snapshot_releases_only_invalid_nonbooked_facts(sample_itinerary, booking):
    from agent.itinerary.locks import (
        invalid_fact_paths_from_errors,
        preservation_snapshot,
    )

    draft = _rail_draft(sample_itinerary)
    train = draft["days"][0]["items"][0]
    if booking == "text":
        train["tips"] += "已预订不可退。"
    elif booking == "tool":
        train["source"].update(tool="official__booking", evidence_id="booking")
    paths = invalid_fact_paths_from_errors([
        {"code": "rail_evidence_mismatch", "path": "/days/0/items/0",
         "invalid_evidence_id": train["source"]["evidence_id"]},
        {"code": "rail_evidence_mismatch", "path": "/transport"},
        {"code": "missing_meal", "path": "/transport/0"},
        {"code": "revision_invalid", "path": "/transport/0"},
    ])
    assert paths == {"/days/0/items/0": train["source"]["evidence_id"]}
    snapshot = preservation_snapshot(draft, invalid_fact_paths=paths)
    assert bool(snapshot["preserved_days"]) is (booking is not None)
    assert snapshot["preserved_transport"][0]["source"]["evidence_id"] == "outbound"


def test_invalid_source_omission_is_not_restored_or_upgraded(sample_itinerary):
    from agent.itinerary.pipeline import finalize_output

    draft = _rail_draft(sample_itinerary)
    draft["days"][0]["items"][0]["source"]["evidence_id"] = "unsupported"
    candidates = AnswerCandidates()
    cid = candidates.save("draft", draft)
    candidates.restrict_repair(cid, [{"code": "rail_evidence_mismatch", "path": "/days/0/items/0",
                                    "invalid_evidence_id": "unsupported"}])
    repaired = candidates.resolve({"candidate_id": cid, "changes": [
        {"path": "/days/0/items/0/source", "value": {"kind": "tool", "tool": "rail__get-tickets"}},
        {"path": "/days/0/items/0/tips", "value": "G8614次，二等座158元/人；实际证据须重新核验。"},
    ]})
    assert repaired["days"][0]["items"][0]["source"].get("evidence_id") is None
    _, issues = finalize_output(repaired, [], render_answer=False)
    assert "rail_fact_unverified: days[0].items[0]" in issues


@pytest.mark.parametrize("booking", ["text", "tool", "other-valid-train"])
def test_invalid_fact_repair_cannot_release_actual_bookings_or_other_valid_trains(sample_itinerary, booking):
    draft = _rail_draft(sample_itinerary)
    train = draft["days"][0]["items"][0]
    if booking == "text":
        train["tips"] += "已预订不可退。"
    elif booking == "tool":
        train["source"].update(tool="official__booking", evidence_id="booking")
    candidates = AnswerCandidates()
    cid = candidates.save("draft", draft)
    paths = [{"code": "rail_evidence_mismatch", "path": "/days/0/items/0"}]
    if booking == "other-valid-train":
        paths = [{"code": "route_fact_unverified", "path": "/transport/0"}]
    candidates.restrict_repair(cid, paths)
    corrected = deepcopy(train)
    corrected["time_slot"] = "10:41-11:47"
    with pytest.raises(ValueError, match="锁定|未开放"):
        candidates.resolve({"candidate_id": cid, "invalid_fact_paths": ["/days/0/items/0"],
                            "changes": [{"path": "/days/0/items/0", "value": corrected}]})
    assert candidates.payloads[cid] == draft


def test_relabeling_cannot_guess_between_duplicate_sourced_budget_facts(sample_itinerary):
    before = _rail_draft(sample_itinerary)
    line = {"id": "outbound-budget", "item": "去程铁路", "amount_cny": 474,
            "unit_price_cny": 158, "quantity": 3, "unit": "人", "basis": "G8614二等座158元/人。"}
    before["budget_estimate"] = {"total_cny": 474, "breakdown": [line]}
    before["advisories"] = [{"code": "budget_line_provenance", "line_id": "outbound-budget", "status": "verified"}]
    after = deepcopy(before)
    for index in range(2):
        replacement = {**line, "item": f"铁路预留{index}"}
        replacement.pop("id")
        if index == 0:
            after["budget_estimate"]["breakdown"][0] = replacement
        else:
            after["budget_estimate"]["breakdown"].append(replacement)
    assert preservation_errors(before, after, allow_route_rebuild=True, allow_budget_rebuild=True)


@pytest.mark.parametrize("change,allowed", [
    ("omit", True), ("redirect", True), ("same-evidence-tamper", False),
    ("still-required", False), ("unknown-order", False), ("no-places", False),
    ("booked", False), ("route-rebuild-forbidden", False),
])
def test_only_proven_orphan_local_routes_can_leave_the_selected_plan(sample_itinerary, change, allowed):
    before = _rail_draft(sample_itinerary)
    before["request_summary"].update(origin="重庆", destination="成都")
    for title, slot in (("春熙路", "12:00-13:00"), ("人民公园", "14:00-15:00")):
        before["days"][0]["items"].append({"title": title, "kind": "attraction", "time_slot": slot,
            "duration_min": 60, "source": {"kind": "inference"}})
    orphan = {"mode": "transit", "day_index": 0, "from_name": "成都东站", "to_name": "人民公园",
              "duration_min": 35, "fare_cny": 4, "summary": "查询所得的可用路线。",
              "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "optional-route"}}
    if change == "booked":
        orphan["summary"] = "已预订，不可退。"
    before["transport"].append(orphan)
    after = deepcopy(before)
    after["transport"].pop()
    if change in {"redirect", "same-evidence-tamper"}:
        redirected = deepcopy(orphan)
        redirected.update(to_name="春熙路", duration_min=33)
        if change == "redirect":
            redirected["source"] = {"kind": "inference"}
        after["transport"].append(redirected)
    elif change == "still-required":
        after["days"][0]["items"].pop(1)
    elif change == "unknown-order":
        after["days"][0]["items"][1]["place_ids"] = ["unknown-place"]
    elif change == "no-places":
        after["days"][0]["items"] = [after["days"][0]["items"][0]]
    errors = preservation_errors(before, after, allow_route_rebuild=change != "route-rebuild-forbidden")
    assert bool(errors) is (not allowed)
