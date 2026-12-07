from copy import deepcopy

import pytest

from agent.itinerary.experience import (
    add_experience_questions,
    add_lodging_question,
    experience_findings,
    experience_proposals,
    sight_count,
)
from agent.itinerary.rendering import render_itinerary_answer
from agent.itinerary.review import _apply_program_proposal, _preserves_verified_items


def item(title, slot, kind="activity", **extra):
    return {"title": title, "time_slot": slot, "kind": kind, "source": {"kind": "inference"}, **extra}


def test_distinct_sight_count_flattens_combinations_and_repeated_single_places():
    entries = [
        item("豫园与城隍庙", "09:00-11:00", place_ids=["garden", "temple"]),
        item("豫园", "11:00-12:00", place_ids=["garden"]),
        item("外滩", "14:00-15:00", place_ids=["bund"]),
        item("外滩夜景", "18:00-19:00", place_ids=["bund"]),
    ]
    assert sight_count(entries[:1]) == 2
    assert sight_count(entries) == 3


def test_name_fallback_only_binds_to_a_unique_identified_single_poi():
    entries = [item("外滩", "09:00-10:00", place_ids=["bund"]),
               item("外滩夜景", "18:00-19:00")]
    assert sight_count(entries) == 1
    entries.append(item("外滩", "15:00-16:00", place_ids=["another-bund"]))
    assert sight_count(entries) == 3


@pytest.mark.parametrize("ids", [[], ["garden"], ["temple"], ["garden", "temple"]])
def test_partial_combination_binding_keeps_all_explicit_places_without_guessing_id_order(ids):
    from agent.itinerary.experience import sight_keys

    entry = item("豫园与城隍庙", "09:00-11:00", "attraction", place_ids=ids)
    assert sight_count([entry]) == 2
    assert sight_keys(entry) == (frozenset({("id", "garden"), ("id", "temple")}) if len(ids) == 2
                               else frozenset({("name", "豫园"), ("name", "城隍庙")}))


def test_partial_combination_resolves_only_independently_identified_singleton_names():
    from agent.itinerary.experience import sight_visit_keys

    entries = [item("豫园与城隍庙", "09:00-11:00", place_ids=["temple"]),
               item("城隍庙", "14:00-15:00", place_ids=["temple"])]
    assert sight_count(entries) == 2
    assert sight_visit_keys(entries)[0] == frozenset({("name", "豫园"), ("id", "temple")})


def test_sight_keys_keep_parent_entrance_and_venue_branches_distinct():
    from agent.itinerary.experience import sight_keys

    assert sight_keys(item("豫园与城隍庙", "09:00-11:00", place_ids=["garden", "temple"])) == frozenset({
        ("id", "garden"), ("id", "temple"),
    })
    assert sight_count([item(title, "09:00-10:00") for title in [
        "豫园", "豫园入口", "苏州博物馆本馆", "苏州博物馆西馆",
    ]]) == 4


@pytest.fixture
def short_visit():
    return {"request_summary": {}, "budget_estimate": {}, "transport": [], "days": [{"date": "2026-11-12", "items": [
        item("午餐休息", "12:32-14:32", "meal"), item("博物馆游览", "14:58-15:35", place_ids=["museum"]),
        item("晚餐", "15:35-17:13", "meal"),
    ]}]}


def test_rebalance_short_visit_preserves_gaps_and_fixed_transport(short_visit):
    original = deepcopy(short_visit)
    findings = experience_findings(short_visit, "慢游两天")
    finding = next(f for f in findings if f["code"] == "short_visit")
    proposal = experience_proposals(short_visit, "慢游两天", finding)[0]
    result = _apply_program_proposal(short_visit, proposal["changes"])
    items = result["days"][0]["items"]
    assert items[0]["time_slot"] == "12:32-13:39"
    assert items[1]["time_slot"] == "14:05-15:35" and items[1]["duration_min"] == 90
    assert items[2] == original["days"][0]["items"][2]
    assert _preserves_verified_items(original, result)
    assert not any(f["code"] == "short_visit" for f in experience_findings(result, "慢游两天"))
    assert short_visit == original


@pytest.mark.parametrize("lock", ["fixed_time", "source", "tips"])
def test_rebalance_keeps_locked_activity_and_meal(short_visit, lock):
    for entry in short_visit["days"][0]["items"]:
        entry[lock] = True if lock == "fixed_time" else {"kind": "tool"} if lock == "source" else "已预订固定安排"
    finding = next(f for f in experience_findings(short_visit, "两天") if f["code"] == "short_visit")
    assert experience_proposals(short_visit, "两天", finding) == []


def test_explicit_brief_visit_and_senior_rest_are_respected(short_visit):
    assert not any(f["code"] == "short_visit" for f in experience_findings(short_visit, "快速打卡"))
    finding = next(f for f in experience_findings(short_visit, "带长辈午休") if f["code"] == "short_visit")
    assert experience_proposals(short_visit, "带长辈午休", finding) == []
    assert not any(f["code"] == "extended_rest" for f in experience_findings(short_visit, "带长辈午休"))


@pytest.mark.parametrize("query", ["需要长时间休息，每天休息至少两小时", "午间休息", "午饭休息至少120分钟"])
def test_explicit_rest_duration_is_not_donated_to_a_visit(short_visit, query):
    finding = next(f for f in experience_findings(short_visit, query) if f["code"] == "short_visit")
    assert experience_proposals(short_visit, query, finding) == []


@pytest.mark.parametrize("proof", [False, True])
def test_large_gap_requires_exact_sourced_route_before_moving(proof):
    plan = {"transport": [], "days": [{"items": [item("园林", "09:00-11:00", place_ids=["garden"]),
        item("博物馆", "14:00-16:00", place_ids=["museum"])]}]}
    if proof:
        plan["transport"] = [{"day_index": 0, "from_place_id": "garden", "to_place_id": "museum", "duration_min": 20,
                              "source": {"kind": "tool", "evidence_id": "real-route"}}]
    finding = next(f for f in experience_findings(plan, "游览") if f["code"] == "idle_gap")
    proposals = experience_proposals(plan, "游览", finding)
    assert bool(proposals) is proof
    if proof:
        updated = _apply_program_proposal(plan, proposals[0]["changes"])
        assert updated["days"][0]["items"][1]["time_slot"] == "11:50-13:50"
        assert updated["transport"] == plan["transport"]


def test_known_long_trip_is_not_an_idle_gap():
    plan = {"transport": [{"day_index": 0, "from_place_id": "a", "to_place_id": "b", "duration_min": 160,
                          "source": {"kind": "tool", "evidence_id": "route"}}], "days": [{"items": [
        item("景区甲", "09:00-11:00", place_ids=["a"]), item("景区乙", "14:00-16:00", place_ids=["b"])]}]}
    assert not any(f["code"] == "idle_gap" for f in experience_findings(plan, "游览"))


def test_pending_lodging_becomes_a_visible_question_not_a_guessed_hotel():
    plan = {"days": [{"items": []}, {"items": [item("住宿区出发（住宿地点待确认）", "09:00-10:00", "transport")]}]}
    add_lodging_question(plan)
    add_lodging_question(plan)
    assert len(plan["follow_up_questions"]) == 1
    assert "请补充第1晚的住宿地址" in render_itinerary_answer(plan)


def test_last_short_visit_uses_free_time_without_taking_midday_rest():
    plan = {"days": [{"items": [item("豫园", "10:59-11:29", duration_min=30)]}]}
    finding = next(f for f in experience_findings(plan, "亲子游，要午间休息") if f["code"] == "short_visit")
    proposal = experience_proposals(plan, "亲子游，要午间休息", finding)[0]
    updated = _apply_program_proposal(plan, proposal["changes"])
    assert updated["days"][0]["items"][0]["time_slot"] == "10:59-11:59"
    assert plan["days"][0]["items"][0]["time_slot"] == "10:59-11:29"


@pytest.mark.parametrize("blocked", ["following_rest", "explicit_time", "booked", "midnight"])
def test_free_time_extension_preserves_existing_constraints(blocked):
    plan = {"days": [{"items": [item("豫园", "10:59-11:29", duration_min=30)]}]}
    query = "游览"
    if blocked == "following_rest":
        plan["days"][0]["items"].append(item("午间休息", "11:29-12:29", "rest", tips="午休"))
    elif blocked == "explicit_time":
        query = "11:29准时离开"
    elif blocked == "booked":
        plan["days"][0]["items"][0]["tips"] = "已预订固定时段"
    else:
        plan["days"][0]["items"][0]["time_slot"] = "23:15-23:45"
    finding = next(f for f in experience_findings(plan, query) if f["code"] == "short_visit")
    assert experience_proposals(plan, query, finding) == []


def test_pending_lodging_note_and_empty_day_ask_visible_questions_once():
    plan = {"days": [{"items": [item("豫园", "10:00-11:00")]}, {"items": []}],
            "unconfirmed": ["住宿地址未确定，需用户选择"]}
    findings = [{"code": "under_recommendation", "day_index": 1}]
    add_experience_questions(plan, findings)
    add_experience_questions(plan, findings)
    assert len(plan["follow_up_questions"]) == 2
    answer = render_itinerary_answer(plan)
    assert "第2天尚未安排游览" in answer and "请补充住宿地址" in answer


def test_lodging_price_uncertainty_does_not_ask_for_an_address():
    plan = {"days": [{"items": []}, {"items": []}], "unconfirmed": ["住宿价格待确认"]}
    add_lodging_question(plan)
    assert not plan.get("follow_up_questions")


@pytest.mark.parametrize("query", ["豫园只游览30分钟，其余时间休息", "博物馆仅参观半小时", "豫园只游玩三十分钟"])
def test_explicit_short_visit_duration_is_not_extended(query):
    plan = {"days": [{"items": [item("豫园", "10:00-10:30", duration_min=30)]}]}
    assert not any(f["code"] == "short_visit" for f in experience_findings(plan, query))
    assert experience_proposals(plan, query, {"code": "short_visit", "day_index": 0, "item_index": 0}) == []


def test_meal_and_requested_rest_fill_free_time_without_moving_visits():
    plan = {"days": [{"items": [item("豫园", "10:00-11:30", duration_min=90)]}]}
    query = "上海全天亲子游，要午间休息两小时"
    before = deepcopy(plan["days"][0]["items"][0])
    for code in ["missing_meal", "missing_requested_rest"]:
        finding = next(f for f in experience_findings(plan, query) if f["code"] == code)
        proposal = experience_proposals(plan, query, finding)[0]
        plan = _apply_program_proposal(plan, proposal["changes"])
    assert plan["days"][0]["items"][0] == before
    assert [(i["kind"], i["duration_min"]) for i in plan["days"][0]["items"][1:]] == [("meal", 60), ("rest", 120)]
    assert not experience_findings(plan, query)


def test_empty_day_redistribution_retains_named_places_and_fills_meal_rest():
    from agent.itinerary.review import experience_assessment

    plan = {"request_summary": {}, "transport": [], "budget_estimate": {}, "days": [
        {"date": "2026-11-12", "items": [item("外滩", "09:00-10:00", duration_min=60, place_ids=["bund"]),
                                           item("豫园", "10:30-12:00", duration_min=90, place_ids=["garden"])]},
        {"date": "2026-11-13", "items": []},
    ]}
    query = "上海两天，想去外滩和豫园，要午间休息"
    finding = next(f for f in experience_findings(plan, query) if f["code"] == "empty_day")
    result = _apply_program_proposal(plan, experience_proposals(plan, query, finding)[0]["changes"])
    assert [i["title"] for i in result["days"][0]["items"]] == ["外滩"]
    assert [i["kind"] for i in result["days"][1]["items"]] == ["activity", "meal", "rest"]
    assert result["days"][1]["items"][0]["place_ids"] == ["garden"]
    assert _preserves_verified_items(plan, result)
    assert not any(f["code"] == "empty_day" for f in experience_assessment(result, query)["issues"])


def test_partly_late_lunch_moves_only_the_minimum_needed_without_shortening_rest():
    from agent.itinerary.experience import (
        _shorten_visit_for_lunch,
        apply_safe_break_repairs,
    )

    plan = {"answer": "成都", "request_summary": {"destination": "成都"}, "transport": [], "days": [{
        "date": "2026-11-21", "items": [
            item("熊猫基地", "12:08-14:38", "attraction", duration_min=150, place_ids=["panda"], tips="按体力游览。"),
            item("午餐与休息", "14:38-16:08", "meal_rest", duration_min=90, tips="就近自选，费用待确认。"),
        ],
    }]}
    updated = apply_safe_break_repairs(plan, query="成都全天游览，想去熊猫基地", messages=[])
    assert updated == plan  # A flexible late meal is advice, so it need not force a replan.
    proposed = _shorten_visit_for_lunch(plan, "成都全天游览，想去熊猫基地", 0)
    assert [i["time_slot"] for i in proposed] == ["12:08-14:30", "14:30-16:00"]
    assert proposed[1]["duration_min"] == 90
    assert plan["days"][0]["items"][0]["duration_min"] == 150


def test_empty_day_can_replace_inferred_free_time_but_keeps_lunch_and_real_locks():
    plan = {"answer": "杭州行程", "request_summary": {}, "transport": [], "days": [
        {"date": "2026-11-21", "items": [item("熊猫基地", "10:00-12:00", duration_min=120, place_ids=["panda"]),
                                          item("人民公园", "16:00-17:00", duration_min=60, place_ids=["park"])]},
        {"date": "2026-11-22", "items": [item("市区自由活动与午餐", "09:30-12:30", "leisure", duration_min=180),
                                          item("已预订活动", "15:00-18:00", "booking", fixed_time=True)]},
    ]}
    query = "成都两天，想去熊猫基地和人民公园"
    proposals = experience_proposals(plan, query, {"code": "empty_day", "day_index": 1})
    assert proposals
    result = _apply_program_proposal(plan, proposals[0]["changes"])
    assert result["days"][1]["items"][-1] == plan["days"][1]["items"][-1]
    assert any(i["title"] == "人民公园" for i in result["days"][1]["items"])
    assert not any(f["code"] in {"empty_day", "missing_meal"}
                   for f in experience_findings(result, query) if f["day_index"] == 1)
    assert {c["path"] for c in proposals[0]["changes"]} == {"/days/0/items", "/days/1/items"}


def test_missing_meal_can_use_arrival_gap_without_route_evidence_when_buffer_remains():
    plan = {
        "request_summary": {"destination": "成都"},
        "transport": [],
        "days": [{"date": "2026-11-24", "items": [
            item("沙坪坝站→成都东站", "10:30-11:32", "rail"),
            item("成都大熊猫繁育研究基地", "13:30-16:30", "attraction", place_ids=["panda"]),
        ]}],
    }
    finding = next(f for f in experience_findings(plan, "成都全天游览，安排午餐") if f["code"] == "missing_meal")

    proposals = experience_proposals(plan, "成都全天游览，安排午餐", finding)

    assert proposals
    updated = _apply_program_proposal(plan, proposals[0]["changes"])
    lunch = next(i for i in updated["days"][0]["items"] if i["kind"] == "meal")
    assert lunch["time_slot"].startswith("12:00-")
    assert 30 <= lunch["duration_min"] <= 60
    assert any(i["title"] == "成都大熊猫繁育研究基地" for i in updated["days"][0]["items"])


def test_missing_meal_shortens_unlocked_visit_after_long_verified_arrival_route():
    plan = {
        "request_summary": {"destination": "成都"},
        "transport": [{
            "day_index": 0,
            "from_place_id": "station",
            "to_place_id": "panda",
            "from_name": "成都东站",
            "to_name": "成都大熊猫繁育研究基地",
            "duration_min": 100,
            "mode": "transit",
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "arrival-route"},
        }],
        "days": [{"date": "2026-11-24", "items": [
            item("成都东站到达", "10:30-10:31", "transport", duration_min=1,
                 tips="拟选G8608抵达成都东站；后续市内移动按路线查询结果规划。"),
            item("成都大熊猫繁育研究基地", "11:00-16:00", "attraction",
                 place_ids=["panda"], duration_min=300),
        ]}],
    }
    query = "成都全天游览，安排午餐"
    finding = next(f for f in experience_findings(plan, query) if f["code"] == "missing_meal")

    proposals = experience_proposals(plan, query, finding)

    assert proposals
    result = _apply_program_proposal(plan, proposals[0]["changes"])
    lunch = next(entry for entry in result["days"][0]["items"] if entry["kind"] == "meal")
    visit = next(entry for entry in result["days"][0]["items"] if entry["title"] == "成都大熊猫繁育研究基地")
    assert lunch["duration_min"] >= 30
    assert lunch["time_slot"].endswith("-" + visit["time_slot"].split("-")[0])
    assert visit["duration_min"] >= 60
    assert result["transport"] == plan["transport"]
    assert not any(f["code"] == "missing_meal" for f in experience_findings(result, query))


def test_early_lunch_moves_after_verified_arrival_route_before_shortening_visit():
    plan = {
        "request_summary": {"destination": "成都"},
        "transport": [{
            "day_index": 0,
            "from_place_id": "station",
            "to_place_id": "panda",
            "from_name": "成都东站",
            "to_name": "成都大熊猫繁育研究基地",
            "duration_min": 100,
            "mode": "transit",
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "arrival-route"},
        }],
        "days": [{"date": "2026-11-24", "items": [
            item("成都东站到达", "10:30-10:31", "transport", duration_min=1),
            item("午餐（就近简餐）", "10:31-11:16", "meal", duration_min=45),
            item("成都大熊猫繁育研究基地", "11:16-16:00", "attraction",
                 place_ids=["panda"], duration_min=284),
        ]}],
    }
    query = "成都全天游览，安排午餐"
    finding = next(f for f in experience_findings(plan, query) if f["code"] == "missing_meal")

    proposals = experience_proposals(plan, query, finding)

    assert proposals
    result = _apply_program_proposal(plan, proposals[0]["changes"])
    lunch = next(entry for entry in result["days"][0]["items"] if entry["kind"] == "meal")
    visit = next(entry for entry in result["days"][0]["items"] if entry["title"] == "成都大熊猫繁育研究基地")
    assert lunch["time_slot"].startswith("12:")
    assert lunch["duration_min"] == 45
    assert lunch["time_slot"].endswith("-" + visit["time_slot"].split("-")[0])
    assert visit["duration_min"] >= 60
    assert result["transport"] == plan["transport"]
    assert not any(f["code"] == "missing_meal" for f in experience_findings(result, query))


@pytest.mark.parametrize("locked", [False, True])
def test_existing_lunch_can_extend_to_the_earliest_valid_boundary(locked):
    plan = {"days": [{"items": [
        item("西湖", "09:00-10:30"),
        item("午餐与午休", "10:30-11:25", "rest", fixed_time=locked),
        item("孤山", "11:45-13:30"),
    ]}]}
    query = "杭州全天游览"
    finding = next(f for f in experience_findings(plan, query) if f["code"] == "missing_meal")
    proposals = experience_proposals(plan, query, finding)
    if locked:
        assert all(_apply_program_proposal(plan, proposal["changes"])["days"][0]["items"][1]
                   == plan["days"][0]["items"][1] for proposal in proposals)
        return
    result = _apply_program_proposal(plan, proposals[0]["changes"])
    first, lunch, last = result["days"][0]["items"]
    assert (first, last) == (plan["days"][0]["items"][0], plan["days"][0]["items"][2])
    assert lunch["title"] == "午餐与午休" and lunch["time_slot"] == "10:30-11:30"
    assert not any(f["code"] == "missing_meal" for f in experience_findings(result, query))


def test_lunch_extension_refreshes_the_inferred_shared_window(sample_itinerary):
    from agent.itinerary.experience import apply_safe_break_repairs
    from agent.itinerary.routes import normalize_self_arranged_transfers
    from agent.itinerary.schedule import route_schedule_check
    from agent.schemas import Itinerary

    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(origin=None, destination="杭州")
    raw["transport"] = []
    raw["days"][0]["items"] = [
        item("西湖", "09:00-10:30", duration_min=90, tips="优先平路游览。"),
        item("午餐与午休", "10:30-11:25", "rest", duration_min=55, tips="就近用餐。"),
        item("北山街", "11:25-12:00", duration_min=35, tips="浏览沿街建筑。"),
        item("休息", "12:00-13:30", "rest", duration_min=90, tips="按体力调整。"),
    ]
    query = "杭州全天游览"
    messages = [{"role": "user", "content": query}]
    original = Itinerary.model_validate(raw)
    normalize_self_arranged_transfers(original, messages)
    assert original.transport[0].departure_window == "11:25-12:00"

    result = apply_safe_break_repairs(original.model_dump(mode="json"), query=query, messages=messages)
    adjusted = Itinerary.model_validate(result)
    assert adjusted.days[0].items[1].time_slot == "10:30-11:30"
    assert adjusted.days[0].items[2].time_slot == "11:30-12:00"
    leg = adjusted.transport[0]
    assert leg.departure_window == adjusted.transport_coverage[0].departure_window == "11:30-12:00"
    assert leg.status == "self_arranged" and not leg.source.evidence_id and leg.duration_min is None
    assert route_schedule_check(adjusted, messages=messages) == ([], [])


def test_empty_day_repair_is_kept_when_it_opens_a_followup_sight_count_repair():
    plan = {"answer": "杭州行程", "request_summary": {}, "transport": [], "days": [
        {"date": "2026-11-21", "items": [
            item("西湖", "09:00-11:00", "attraction", place_ids=["west-lake"]),
            item("孤山", "14:00-16:00", "attraction", place_ids=["gushan"]),
        ]},
        {"date": "2026-11-22", "items": [item("午餐", "12:00-13:00", "meal") ]},
    ]}
    query = "杭州两天，每天安排2至3个景点，想去西湖和孤山"

    from agent.itinerary.experience import apply_safe_break_repairs

    updated = apply_safe_break_repairs(plan, query=query, messages=[])

    assert updated != plan
    assert any(i["title"] in {"西湖", "孤山"} for i in updated["days"][1]["items"])


def test_safe_program_adopts_a_complete_two_day_reallocation_without_a_model_call():
    from agent.itinerary.experience import apply_safe_break_repairs, is_sight_activity
    from agent.itinerary.validation import check_itinerary

    plan = {"answer": "成都", "request_summary": {"destination": "成都"}, "transport": [],
            "budget_estimate": {"total_cny": 1000, "breakdown": [{"item": "参考费用", "amount_cny": 1000}]},
            "days": [
                {"date": "2026-11-21", "items": [item("熊猫基地", "10:00-12:00", duration_min=120, place_ids=["panda"], tips="按体力游览。"),
                                                  item("人民公园", "16:00-17:00", duration_min=60, place_ids=["park"], tips="按体力游览。")]},
                {"date": "2026-11-22", "items": [item("市区自由活动与午餐", "09:30-12:30", "leisure", duration_min=180, tips="可调整。"),
                                                  item("已预订接驳", "15:00-18:00", "transport", duration_min=180, tips="保留已预订时段。", fixed_time=True)]},
            ]}
    query = "成都两天旅行，想去熊猫基地和人民公园"
    updated = apply_safe_break_repairs(plan, query=query, messages=[])
    assert [i["title"] for i in updated["days"][0]["items"] if is_sight_activity(i)] == ["熊猫基地"]
    assert any(i["title"] == "人民公园" for i in updated["days"][1]["items"])
    assert updated["days"][1]["items"][-1] == plan["days"][1]["items"][-1]
    assert check_itinerary(updated, query=query,
                           require_answer_structure=False, require_experience=True)["valid"]


@pytest.mark.parametrize("query", ["第二天只返程，其余时间休息", "第2天全天自由活动", "只安排交通"])
def test_explicit_free_or_transport_day_is_not_empty(query):
    plan = {"days": [{"items": [item("公园", "10:00-11:00")]}, {"items": []}]}
    assert not any(f["code"] == "empty_day" for f in experience_findings(plan, query))


def test_all_day_verified_rail_does_not_require_sightseeing():
    source = {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "ticket"}
    rail = {"source": source, "from_name": "深圳北站", "to_name": "上海虹桥站", "departure_window": "06:00-20:00"}
    plan = {"request_summary": {"origin": "深圳", "destination": "上海"}, "transport": [rail],
            "days": [{"items": [item("深圳北站→上海虹桥站", "06:00-20:00", "transport", source=source)]}]}
    assert not any(f["code"] == "empty_day" for f in experience_findings(plan, "上海游玩"))


def test_meal_cannot_consume_unverified_transfer_gap():
    plan = {"transport": [], "days": [{"items": [item("公园", "11:00-12:00", place_ids=["a"]),
        item("博物馆", "13:00-17:00", place_ids=["b"])]}]}
    finding = next(f for f in experience_findings(plan, "全天游览") if f["code"] == "missing_meal")
    assert experience_proposals(plan, "全天游览", finding) == []


def test_arrival_route_evidence_closes_gap_but_preserves_lunch_and_train():
    source = {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "ticket"}
    plan = {"map_places": [{"id": "station", "name": "上海虹桥站"}], "transport": [
        {"from_place_id": "station", "to_place_id": "bund", "day_index": 0, "duration_min": 61,
         "source": {"kind": "tool", "evidence_id": "route"}}], "days": [{"items": [
            item("南京南站→上海虹桥站（G1）", "06:14-07:29", "transport", source=source),
            item("外滩", "10:13-11:13", place_ids=["bund"]), item("午餐", "12:00-13:00", "meal"),
            item("返程", "20:00-21:00", "transport", source=source)]}]}
    finding = next(f for f in experience_findings(plan, "午间休息") if f["code"] == "idle_gap")
    result = _apply_program_proposal(plan, experience_proposals(plan, "午间休息", finding)[0]["changes"])
    assert result["days"][0]["items"][1]["time_slot"] == "09:00-10:00"
    assert result["days"][0]["items"][2:] == plan["days"][0]["items"][2:]


def test_verified_intermediate_rail_day_has_no_false_empty_day():
    source = {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "ticket"}
    plan = {"request_summary": {"origin": "北京", "destination": "上海"}, "transport": [], "days": [
        {"items": [item("北京南站→南京南站", "06:00-18:30", "transport", source=source)]}]}
    assert not experience_findings(plan, "北京经南京去上海游览")


def test_iso_dated_sight_cannot_move_to_another_day():
    plan = {"days": [{"items": [item("豫园", "10:00-11:00", place_ids=["a"]),
        item("外滩", "14:00-15:00", place_ids=["b"])]}, {"items": []}]}
    assert experience_proposals(plan, "上海两天，2026-11-12参观豫园和外滩", {"code": "empty_day", "day_index": 1}) == []


@pytest.mark.parametrize("title,slot", [("早餐", "08:00-09:00"), ("晚餐", "17:30-18:30"), ("午餐", "08:00-09:00")])
def test_other_meal_or_wrong_time_cannot_hide_missing_lunch(title, slot):
    plan = {"days": [{"items": [item("豫园", "09:00-12:00"), item("博物馆", "13:30-17:00"), item(title, slot, "meal")]}]}
    assert any(f["code"] == "missing_meal" for f in experience_findings(plan, "全天游览"))


def test_meals_stations_and_different_titles_share_correct_sight_identity():
    from agent.itinerary.experience import is_sight_activity, sight_count
    from agent.itinerary.review import quality_findings

    views = [item("外滩游览", "10:00-11:00", place_ids=["bund"]), item("外滩夜景", "18:00-19:00", place_ids=["bund"])]
    assert sight_count(views + [item("晚餐", "17:00-18:00"), item("前往南京南站", "19:00-20:00")]) == 1
    assert is_sight_activity(item("豫园（含午餐）", "10:00-12:00"))
    plan = {"days": [{"items": views[:1]}, {"items": views[1:]}]}
    assert any(f["code"] == "repeated_visit" for f in quality_findings(plan, "上海两天"))
    assert not any(f["code"] == "repeated_visit" for f in quality_findings(plan, "每天都去外滩"))
    plan["days"][1]["items"][0]["place_ids"] = ["other-subplace"]
    assert not any(f["code"] == "repeated_visit" for f in quality_findings(plan, "上海两天"))


@pytest.mark.parametrize("query", ["2026年11月12日至13日，从南京去上海玩2天", "2026-11-12至2026-11-13从南京去上海玩2天"])
def test_trip_date_range_does_not_lock_every_sight_to_the_first_day(query):
    from agent.itinerary.experience import has_dated_visits

    assert not has_dated_visits(query)
    assert has_dated_visits("2026-11-12去上海博物馆，第二天自由活动")


@pytest.mark.parametrize("protected", [False, True])
def test_unlocated_optional_can_defer_only_without_losing_named_or_minimum_sights(protected):
    plan = {"map_pending": ["可选公园"], "days": [{"items": [item("外滩", "09:00-10:00", place_ids=["bund"]),
        item("豫园", "10:30-12:00", place_ids=["garden"]), item("可选公园", "14:00-15:00")]}]}
    query = "上海一日游，想去外滩和豫园，每天推荐2至3个景点。" + ("必须去可选公园。" if protected else "")
    finding = {"code": "unlocated_optional", "day_index": 0, "item_index": 2}
    proposals = experience_proposals(plan, query, finding)
    assert bool(proposals) is not protected
    if proposals:
        result = _apply_program_proposal(plan, proposals[0]["changes"])
        assert result["days"][0]["items"][:2] == plan["days"][0]["items"][:2]
        assert result["days"][0]["items"][2]["kind"] == "rest"
    plan["days"][0]["items"] = plan["days"][0]["items"][1:]
    finding["item_index"] = 1
    assert experience_proposals(plan, query, finding) == []


def test_unlocated_optional_is_advisory_when_named_places_are_resolved():
    from agent.itinerary.review import experience_assessment

    plan = {"map_pending": ["可选公园"], "days": [{"items": [
        item("外滩", "09:00-10:00", place_ids=["bund"]),
        item("豫园", "10:30-12:00", place_ids=["garden"]),
        item("午餐", "12:00-13:00", "meal"),
        item("可选公园", "14:00-15:00"),
    ]}]}
    query = "上海一日游，想去外滩和豫园，每天推荐2至3个景点。"

    assessment = experience_assessment(plan, query)

    assert assessment["status"] == "attention"
    assert not assessment["issues"]
    assert any(finding["code"] == "unlocated_optional" for finding in assessment["advisories"])


def test_long_rest_and_missing_midday_rest_are_advice():
    from agent.itinerary.review import experience_assessment

    plan = {"days": [{"items": [item("豫园", "09:00-11:30"), item("午餐", "12:00-13:00", "meal"),
                                item("自由活动/休息", "13:00-16:00", "rest")]}]}
    assert experience_assessment(plan, "全天游览")["status"] == "attention"
    plan["days"][0]["items"].pop()
    assert experience_assessment(plan, "全天游览，要求午间休息")["status"] == "attention"


@pytest.mark.parametrize("title,wish", [("西园寺", "西园戒幢律寺"), ("西园戒幢律寺", "西园寺")])
def test_must_visit_alias_cannot_be_deferred(title, wish):
    plan = {"map_pending": [title], "days": [{"items": [item("留园", "09:00-10:30", place_ids=["garden"]), item(title, "11:00-12:00")]}]}
    query = "苏州一日游，必须去" + wish
    assert not any(f["code"] == "unlocated_optional" for f in experience_findings(plan, query))
    assert experience_proposals(plan, query, {"code": "unlocated_optional", "day_index": 0, "item_index": 1}) == []


def free_activity_day(slot="12:00-15:00", **extra):
    return {"transport": [{"day_index": 0, "from_place_id": "a", "to_place_id": "b", "duration_min": 20,
                           "source": {"kind": "tool", "evidence_id": "route"}}], "days": [{"items": [
        item("公园", "09:00-12:00", place_ids=["a"]), item("休息与自由活动", slot, **extra),
        item("博物馆", "15:30-17:00", place_ids=["b"]),
    ]}]}


@pytest.mark.parametrize("code,query,duration", [
    ("missing_meal", "全天游览", 60),
    ("missing_requested_rest", "全天游览，午间休息两小时", 120),
])
def test_breaks_split_unlocked_inferred_free_activity(code, query, duration):
    plan = free_activity_day()
    before = deepcopy(plan)
    finding = next(f for f in experience_findings(plan, query) if f["code"] == code)
    proposals = experience_proposals(plan, query, finding)
    assert proposals
    result = _apply_program_proposal(plan, proposals[0]["changes"])
    entries = result["days"][0]["items"]
    assert entries[0] == before["days"][0]["items"][0]
    assert entries[-1] == before["days"][0]["items"][-1]
    assert entries[1]["duration_min"] == duration
    assert entries[1]["source"]["kind"] == "inference"
    assert not any(f["code"] == code for f in experience_findings(result, query))
    assert result["transport"] == before["transport"]
    assert plan == before


@pytest.mark.parametrize("slot,expected", [("12:00-12:45", 45), ("12:00-12:30", 30), ("12:00-12:29", None)])
def test_short_lunch_fallback_is_disclosed_and_never_below_thirty_minutes(slot, expected):
    plan = free_activity_day(slot)
    # The following visit occupies every later lunch opportunity.
    plan["days"][0]["items"][-1]["time_slot"] = slot[-5:] + "-17:00"
    plan["transport"][0]["duration_min"] = 0
    plan["days"][0]["items"][-1]["place_ids"] = ["a"]
    proposals = experience_proposals(plan, "全天游览", {"code": "missing_meal", "day_index": 0})
    assert bool(proposals) is (expected is not None)
    if expected is not None:
        result = _apply_program_proposal(plan, proposals[0]["changes"])
        lunch = next(i for i in result["days"][0]["items"] if i["kind"] == "meal")
        assert lunch["duration_min"] == expected
        assert "不足60分钟" in lunch["tips"]
        assert not any(f["code"] == "missing_meal" for f in experience_findings(result, "全天游览"))


@pytest.mark.parametrize("blocked", ["fixed", "verified", "knowledge", "place", "geo", "named", "booked", "transfer", "requested", "requested_rest", "unknown_route"])
def test_free_activity_donation_preserves_protected_items_and_unknown_connections(blocked):
    plan = free_activity_day()
    donor = plan["days"][0]["items"][1]
    query = "全天游览"
    if blocked == "fixed":
        donor["fixed_time"] = True
    elif blocked in {"verified", "knowledge"}:
        donor["source"] = {"kind": "tool" if blocked == "verified" else "knowledge"}
    elif blocked == "place":
        donor["place_ids"] = ["poi"]
    elif blocked == "geo":
        donor["geo"] = {"lng": 121.0, "lat": 31.0}
    elif blocked == "named":
        donor["title"] = "豫园自由活动"
    elif blocked == "booked":
        donor["tips"] = "已预约固定安排"
    elif blocked == "transfer":
        donor.update(kind="transport", tips="车站接驳")
    elif blocked == "requested":
        query += "，12点至15点自由活动不能调整"
    elif blocked == "requested_rest":
        donor.update(kind="rest", title="午间休息")
        query += "，午间休息三小时"
    else:
        plan["transport"] = []
    original = deepcopy(plan)
    assert experience_proposals(plan, query, {"code": "missing_meal", "day_index": 0}) == []
    assert plan == original


@pytest.mark.parametrize("query", ["全天游览，不吃午餐", "全天游览，不用安排午饭", "全天游览，午餐无需安排", "全天游览，不安排用餐"])
def test_explicit_lunch_exemption_does_not_repeat_a_missing_meal_or_offer_one(query):
    plan = free_activity_day()
    assert not any(f["code"] == "missing_meal" for f in experience_findings(plan, query))
    assert experience_proposals(plan, query, {"code": "missing_meal", "day_index": 0}) == []


def test_lunch_can_reorder_an_adjacent_flexible_visit_without_changing_connections():
    # Minimal Shanghai failure: the free block starts too late for 30 lunch minutes before 15:00.
    plan = {"budget_estimate": {"status": "estimate"}, "transport": [
        {"day_index": 0, "from_place_id": "garden", "to_place_id": "street", "duration_min": 36,
         "source": {"kind": "tool", "evidence_id": "route-in"}},
        {"day_index": 0, "from_place_id": "street", "to_place_id": "station", "duration_min": 50,
         "source": {"kind": "tool", "evidence_id": "route-out"}},
    ], "days": [{"items": [
        item("豫园", "10:00-12:30", place_ids=["garden"], duration_min=150),
        item("南京路步行街游览", "13:16-14:46", place_ids=["street"], duration_min=90),
        item("自由活动", "14:46-17:16", duration_min=150),
        item("前往车站", "17:16-18:36", "transport", place_ids=["station"], duration_min=80),
    ]}]}
    original = deepcopy(plan)
    finding = {"code": "missing_meal", "day_index": 0}
    proposals = experience_proposals(plan, "全天游览，想去豫园和南京路步行街", finding)
    assert proposals
    result = _apply_program_proposal(plan, proposals[0]["changes"])
    entries = result["days"][0]["items"]
    assert entries[0] == original["days"][0]["items"][0]
    assert entries[-1] == original["days"][0]["items"][-1]
    assert [(i["kind"], i["time_slot"]) for i in entries[1:4]] == [
        ("meal", "13:16-14:16"), ("activity", "14:16-15:46"), ("activity", "15:46-17:16")]
    assert entries[2]["duration_min"] == 90
    assert entries[1]["place_ids"] == ["street"]
    assert result["budget_estimate"] == original["budget_estimate"]
    assert result["transport"] == original["transport"]
    assert not any(f["code"] == "missing_meal" for f in experience_findings(result, "全天游览"))
    for blocked in ("before_route", "after_route", "fixed_visit", "explicit_time", "connection_too_short"):
        trial = deepcopy(original)
        query = "全天游览"
        if blocked == "before_route":
            trial["transport"] = trial["transport"][1:]
        elif blocked == "after_route":
            trial["transport"] = trial["transport"][:1]
        elif blocked == "fixed_visit":
            trial["days"][0]["items"][1]["fixed_time"] = True
        elif blocked == "connection_too_short":
            trial["transport"][1]["duration_min"] = 81
        else:
            query += "，13:16开始游览南京路"
        assert experience_proposals(trial, query, finding) == []


def test_requested_midday_rest_cannot_be_filled_only_after_fifteen():
    plan = {"days": [{"items": [item("公园", "09:00-15:00", place_ids=["a"])]}]}
    finding = {"code": "missing_requested_rest", "day_index": 0}
    assert experience_proposals(plan, "全天游览，午间休息一小时", finding) == []


def test_lunch_donation_does_not_consume_the_required_rest_duration():
    plan = free_activity_day("12:00-14:00")
    plan["days"][0]["items"][-1]["time_slot"] = "14:00-17:00"
    assert experience_proposals(plan, "全天游览，午间休息两小时", {"code": "missing_meal", "day_index": 0}) == []


def test_suzhou_free_block_keeps_existing_station_transfer_and_earlier_meal():
    plan = {"map_places": [{"id": "station", "name": "苏州北站"}], "transport": [
        {"day_index": 0, "from_place_id": "street", "to_place_id": "station", "duration_min": 55,
         "source": {"kind": "tool", "evidence_id": "route-out"}},
    ], "days": [{"items": [
        item("拙政园游览", "07:41-08:41", place_ids=["garden"], duration_min=60),
        item("午餐（苏式汤面）", "08:41-09:41", duration_min=60),
        item("平江路漫步", "10:07-12:07", place_ids=["street"], duration_min=120),
        item("休息与自由活动", "12:07-16:07", duration_min=240),
        item("返程准备", "16:07-17:07", tips="前往苏州北站，预留1小时应对交通延误。"),
    ]}]}
    original = deepcopy(plan)
    finding = next(f for f in experience_findings(plan, "苏州一日游") if f["code"] == "missing_meal")
    proposals = experience_proposals(plan, "苏州一日游", finding)
    assert proposals
    result = _apply_program_proposal(plan, proposals[0]["changes"])
    entries = result["days"][0]["items"]
    assert entries[:3] == original["days"][0]["items"][:3]
    assert entries[3]["time_slot"] == "12:07-13:07"
    assert entries[4]["time_slot"] == "13:07-16:07"
    assert entries[-1] == original["days"][0]["items"][-1]
    assert not any(f["code"] == "missing_meal" for f in experience_findings(result, "苏州一日游"))
    plan["transport"][0]["source"].pop("evidence_id")
    assert experience_proposals(plan, "苏州一日游", finding) == []
