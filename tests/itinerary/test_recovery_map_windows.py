"""Recovery reuses raw map responses without treating rejected POIs as evidence."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.pipeline import finalize_output
from agent.itinerary.schedule import route_schedule_check
from agent.maps.enrichment import _successful_geocode_queries, complete_map_evidence
from agent.schemas import Itinerary, Source, TransportItem
from tests.itinerary.test_self_arranged_transfers import _close, _local, _return


@pytest.mark.asyncio
async def test_removed_visit_refreshes_route_projections_and_budget_without_erasing_tool_evidence(sample_itinerary):
    raw = sample_itinerary
    raw["request_summary"].update(origin=None, destination="苏州")
    raw["transport"] = []
    names = ["苏州博物馆", "七里山塘", "苏州北站"]
    coordinates = dict(zip(names, ("120.61,31.33", "120.59,31.34", "120.64,31.42"), strict=True))
    raw["days"][0]["items"] = [
        {"title": name, "time_slot": f"{hour:02}:00-{hour:02}:45", "duration_min": 45,
         "tips": "出发前确认开放情况与路线。", "source": {"kind": "inference"}}
        for name, hour in zip(names, (9, 10, 11), strict=True)
    ]
    messages = [{"role": "user", "content": "去苏州，当天步行不超过5公里"}]
    route_queries = []

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_route":
                route_queries.append((args["origin"], args["destination"]))
                data = {"mode": args["mode"], "routes": [{
                    "duration_s": 300, "distance_m": 800, "fare_cny": 5, "walking_distance_m": 100,
                }]}
            else:
                place = args["address"]
                data = [{"id": place, "name": place, "location": coordinates[place],
                         "formatted_address": "苏州市" + place, "level": "兴趣点"}] if place in coordinates else []
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(
                {"ok": True, "tool": name, "data": data}, ensure_ascii=False,
            )})
        return results

    mapped = await complete_map_evidence(raw, messages, execute)
    old_legs = [leg for leg in mapped["transport"] if leg["source"]["tool"] == "data__amap_route"]
    assert len(old_legs) == 2
    history = deepcopy(messages)
    del mapped["days"][0]["items"][1]
    mapped["budget_estimate"] = {"total_cny": 66, "breakdown": [
        {"item": "市内接驳", "amount_cny": 6, "applies_to": old_legs[0]["leg_id"]},
        {"item": "市内交通预留", "amount_cny": 20},
        {"item": "已支付接驳", "amount_cny": 10, "applies_to": old_legs[1]["leg_id"]},
        {"item": "餐饮", "amount_cny": 30},
    ]}
    finalized, _ = finalize_output(mapped, messages)
    assert messages == history
    assert not any("七里山塘" in leg["from_name"] + leg["to_name"] for leg in finalized["transport"])
    assert not any("七里山塘" in p["name"] for p in finalized["map_places"])
    assert not any("七里山塘" in row["from_name"] + (row["to_name"] or "")
                   for day in finalized["walking_coverage"] for row in day["segments"])
    assert finalized["budget_estimate"]["total_cny"] == 60
    assert finalized["budget_estimate"]["unpriced_count"] == 1
    assert [line["amount_cny"] for line in finalized["budget_estimate"]["breakdown"]] == [None, 20, 10, 30]
    assert [(row["from_name"], row["to_name"]) for row in finalized["transport_coverage"]] == [
        ("苏州博物馆", "苏州北站"),
    ]
    assert finalized["transport_coverage"][0]["status"] != "verified"

    # A fresh evidence pass must query the new edge rather than reuse either old result.
    queries_before = len(route_queries)
    rechecked = await complete_map_evidence(mapped, messages, execute)
    assert route_queries[queries_before:] == [(coordinates[names[0]], coordinates[names[2]])]
    new_route = next(row for row in rechecked["transport_coverage"] if row["status"] == "verified")
    assert new_route["evidence_id"] not in {leg["source"]["evidence_id"] for leg in old_legs}
    assert messages[:len(history)] == history


@pytest.mark.asyncio
async def test_repeated_rejected_geocode_queries_reuse_success_without_promoting_place(sample_itinerary):
    raw = sample_itinerary
    raw["transport"] = []
    raw["request_summary"]["origin"] = "杭州"
    raw["days"][0]["items"] = [{
        "title": "运河小河直街", "time_slot": "09:00-10:30", "kind": "activity",
        "source": {"kind": "inference"},
    }]
    messages = []
    queries = []

    async def execute(calls):
        results = []
        for call in calls:
            assert call["function"]["name"] == "data__amap_geocode"
            queries.append(json.loads(call["function"]["arguments"]))
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({
                "ok": True, "tool": "data__amap_geocode", "data": [{
                    "id": "other-poi", "name": "中国京杭大运河博物馆", "location": "120.141330,30.317404",
                    "formatted_address": "杭州市拱墅区金华路34号", "type": "科教文化服务;博物馆", "level": "兴趣点",
                }],
            }, ensure_ascii=False)})
        return results

    first = await complete_map_evidence(raw, messages, execute)
    first_queries = list(queries)
    original_ids = [m["tool_call_id"] for m in messages if m.get("role") == "tool"]
    second = await complete_map_evidence(first, messages, execute)
    assert queries == first_queries
    assert [m["tool_call_id"] for m in messages if m.get("role") == "tool"] == original_ids
    assert "运河小河直街" in second["map_pending"]
    assert not second["map_places"]


def test_missing_self_arranged_day_index_has_a_complete_actionable_repair():
    raw = _local()
    raw["days"][0]["items"][1]["time_slot"] = "10:00-12:00"
    itinerary, _ = _close(raw)
    itinerary.transport[0].day_index = None
    conflict = next(c for c in route_schedule_check(itinerary)[0] if c["code"] == "self_arranged_window_conflict")
    assert conflict["allowed_window"] == "10:00-12:00"
    assert conflict["actual_window"] == "10:00-12:00"
    assert "/days/0/items/1/time_slot" in conflict["related_paths"]
    changes = {c["path"]: c["value"] for c in conflict["suggested_changes"]}
    assert changes["/transport/0/day_index"] == 0
    raw = itinerary.model_dump(mode="json")
    for path, value in changes.items():
        raw["transport"][0][path.rsplit("/", 1)[1]] = value
    assert not any(c["code"] == "self_arranged_window_conflict" for c in route_schedule_check(Itinerary.model_validate(raw))[0])


def test_repeated_endpoint_pair_across_days_cannot_guess_missing_day_index():
    itinerary, _ = _close(_local())
    itinerary.days.append(itinerary.days[0].model_copy(deep=True))
    itinerary.transport[0].day_index = None
    conflict = next(c for c in route_schedule_check(itinerary)[0] if c["code"] == "self_arranged_window_conflict")
    assert conflict["allowed_window"] is None
    assert not conflict["suggested_changes"]


def test_unavailable_self_arranged_gap_identifies_occupied_activity_without_guessing_window():
    itinerary, _ = _close(_local())
    itinerary.days[0].items.insert(1, itinerary.days[0].items[0].model_copy(update={
        "title": "午餐休息", "kind": "meal", "time_slot": "10:00-11:00",
    }))
    itinerary.days[0].items[2].fixed_time = True
    conflict = next(c for c in route_schedule_check(itinerary)[0] if c["code"] == "self_arranged_window_conflict")
    assert conflict["allowed_window"] is None
    assert "/days/0/items/1/time_slot" in conflict["related_paths"]
    assert not conflict["suggested_changes"]


def test_station_deadline_repair_updates_deadline_and_window_together():
    raw, messages = _return()
    itinerary, _ = _close(raw, messages)
    index, leg = next((i, leg) for i, leg in enumerate(itinerary.transport) if leg.to_name == "杭州东")
    leg.departure_window = "19:00-21:00"
    leg.arrival_deadline = "21:00"
    conflict = next(c for c in route_schedule_check(itinerary, messages=messages)[0] if c["code"] == "self_arranged_window_conflict")
    changes = {c["path"]: c["value"] for c in conflict["suggested_changes"]}
    assert changes[f"/transport/{index}/departure_window"] == "19:00-20:41"
    assert changes[f"/transport/{index}/arrival_deadline"] == "20:41"
    assert itinerary.transport[0].departure_window == "20:51-21:40"


@pytest.mark.parametrize("query", ["灵隐寺到杭州东的衔接时间19:00-21:00", "返回杭州东的接驳请预留2小时"])
def test_station_conflict_does_not_suggest_changing_a_user_locked_window(query):
    raw, messages = _return()
    itinerary, _ = _close(raw, messages)
    leg = next(leg for leg in itinerary.transport if leg.to_name == "杭州东")
    leg.departure_window = "19:00-21:00"
    messages.append({"role": "user", "content": query})
    conflict = next(c for c in route_schedule_check(itinerary, messages=messages)[0] if c["code"] == "self_arranged_window_conflict")
    assert not conflict["suggested_changes"]


@pytest.mark.parametrize("case", ["failed", "pending", "malformed", "duplicate_call", "duplicate_result"])
def test_geocode_reuse_requires_one_exact_successful_raw_response(case):
    args = {"address": "西湖东门", "city": "杭州"}
    messages = [{"role": "assistant", "tool_calls": [{"id": "geo", "function": {
        "name": "data__amap_geocode", "arguments": json.dumps(args),
    }}]}, {"role": "tool", "tool_call_id": "geo", "content": json.dumps({
        "ok": case != "failed", "tool": "data__amap_geocode", "data": [] if case != "malformed" else "broken-json",
    })}]
    if case == "pending":
        messages.pop()
    elif case == "duplicate_call":
        messages.append(messages[0])
    elif case == "duplicate_result":
        messages.append(messages[1])
    assert not _successful_geocode_queries(messages)


@pytest.mark.parametrize("protected", [False, True])
def test_verified_route_replaces_only_unlocked_system_arranged_placeholder(protected):
    from agent.itinerary.routes import normalize_self_arranged_transfers

    itinerary, _ = _close(_local())
    placeholder = itinerary.transport[0]
    verified = TransportItem(
        mode="walking", from_name=placeholder.from_name, to_name=placeholder.to_name,
        day_index=placeholder.day_index, departure_window="10:00-10:15", duration_min=15,
        source=Source(kind="tool", tool="data__amap_route", evidence_id="selected-route"),
    )
    itinerary.transport.append(verified)
    requirement = itinerary.transport_coverage[0]
    requirement.status, requirement.evidence_id = "verified", "selected-route"
    before = verified.model_dump(mode="json")
    messages = [{"role": "user", "content": f"{placeholder.from_name}到{placeholder.to_name}的接驳请预留2小时"}] if protected else []
    normalize_self_arranged_transfers(itinerary, messages)
    assert verified.model_dump(mode="json") == before
    assert (placeholder in itinerary.transport) is protected


@pytest.mark.parametrize("condition", ["unselected", "ambiguous", "user_created"])
def test_route_cleanup_does_not_assume_a_replacement_for_unproven_or_user_arrangement(condition):
    from agent.itinerary.routes import normalize_self_arranged_transfers

    itinerary, _ = _close(_local())
    placeholder = itinerary.transport[0]
    itinerary.transport.append(TransportItem(
        mode="walking", from_name=placeholder.from_name, to_name=placeholder.to_name,
        day_index=placeholder.day_index, duration_min=15,
        source=Source(kind="tool", tool="data__amap_route", evidence_id="route"),
    ))
    if condition != "unselected":
        itinerary.transport_coverage[0].status = "verified"
        itinerary.transport_coverage[0].evidence_id = "route"
    if condition == "ambiguous":
        itinerary.transport.append(itinerary.transport[-1].model_copy(deep=True))
    elif condition == "user_created":
        placeholder.source.note = "用户自行安排的接驳"
    normalize_self_arranged_transfers(itinerary, [])
    assert placeholder in itinerary.transport


@pytest.mark.parametrize("following_fixed", [False, True])
def test_meal_between_visits_keeps_the_free_handoff_window_after_it(following_fixed):
    raw = _local()
    raw["days"][0]["items"][1]["fixed_time"] = following_fixed
    raw["days"][0]["items"].insert(1, {
        "title": "午餐休息", "kind": "meal", "time_slot": "10:00-10:30",
        "source": {"kind": "inference"},
    })
    itinerary, _ = _close(raw)
    leg = next(leg for leg in itinerary.transport if leg.status == "self_arranged")
    assert leg.departure_window == "10:30-11:00"
    assert leg.window_scope == "transfer"
    assert route_schedule_check(itinerary) == ([], [])
