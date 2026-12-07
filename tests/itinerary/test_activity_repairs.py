"""Related domain regressions, sharing imports and explicit test helpers."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from agent.itinerary.evidence import _rail_fact_evidence_id
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.repairs import (
    AnswerCandidates,
    _apply_time_shift_repairs,
    _split_unverified_composite_activity_repairs,
    normalize_requested_ambiguous_entrance,
    safe_postmap_departure_repair,
)
from agent.itinerary.schedule import _rail_fact_result_is_unique
from agent.itinerary.validation import ambiguous_activity_place_title, check_itinerary
from agent.maps.places import activity_places
from agent.planning.requests import missing_requested_places
from agent.runtime.orchestrator import _rail_evidence_repair_errors
from agent.schemas import TransportItem


def _composite_draft(
    sample_itinerary: dict,
    *,
    fixed_time: bool = False,
    source_kind: str = "inference",
) -> dict:
    draft = deepcopy(sample_itinerary)
    item = draft["days"][0]["items"][0]
    item.update(
        kind="activity",
        title="西湖晨景与龙井村",
        time_slot="09:30-11:30",
        duration_min=120,
        fixed_time=fixed_time,
        geo=None,
        place_ids=[],
        source={
            "kind": source_kind,
            "tool": "rail__get-tickets" if source_kind == "tool" else None,
            "evidence_id": "tool-result" if source_kind == "tool" else None,
        },
    )
    draft["request_summary"]["preferences"] = ["必须去西湖和龙井村"]
    return draft


def _ambiguous_title_error() -> dict:
    return {
        "code": "ambiguous_activity_place",
        "path": "/days/0/items/0/title",
        "message": "活动标题包含多个地点。",
    }


def test_experience_choices_in_one_place_are_not_treated_as_alternative_places():
    assert not ambiguous_activity_place_title("人民公园（喝茶/散步）")


def test_unselected_generated_entrances_keep_requested_sight_pending(sample_itinerary):
    draft = _composite_draft(sample_itinerary)
    item = draft["days"][0]["items"][0]
    item.update(title="西湖景区入口（龙翔桥/集贤亭）", tips="从龙翔桥或集贤亭进入。")
    result = normalize_requested_ambiguous_entrance(draft, request_text="想去西湖和孤山")
    normalized = result["days"][0]["items"][0]
    assert normalized["title"] == "西湖"
    assert normalized["time_slot"] == item["time_slot"]
    assert normalized["source"]["kind"] == "inference"
    assert normalized["source"]["evidence_id"] is None and not normalized["place_ids"]
    assert "龙翔桥" not in normalized["tips"] and "集贤亭" not in normalized["tips"]
    assert any("入口尚未选定" in note for note in result["unconfirmed"])
    assert draft["days"][0]["items"][0]["title"] == "西湖景区入口（龙翔桥/集贤亭）"


@pytest.mark.asyncio
async def test_submit_normalizes_requested_sight_before_entrance_ambiguity_check(sample_itinerary):
    from agent.planning.requests import active_request_query
    from agent.tools_local.control import submit_answer

    draft = _composite_draft(sample_itinerary)
    draft["request_summary"]["preferences"] = []
    draft["days"][0]["items"][0]["title"] = "西湖景区入口（龙翔桥/集贤亭）"
    token = active_request_query.set("想去西湖")
    try:
        result = await submit_answer(**draft)
    finally:
        active_request_query.reset(token)
    assert result["accepted"]
    assert result["itinerary"]["days"][0]["items"][0]["title"] == "西湖"
    assert any("入口尚未选定" in note for note in result["itinerary"]["unconfirmed"])


@pytest.mark.parametrize("protected", ["explicit_entrance", "fixed_time", "geo", "place_ids", "verified", "no_requested_region"])
def test_requested_entrance_repair_preserves_user_choices_and_evidence(sample_itinerary, protected):
    draft = _composite_draft(sample_itinerary)
    item = draft["days"][0]["items"][0]
    item["title"] = "西湖景区入口（龙翔桥/集贤亭）"
    query = "想去西湖和孤山"
    if protected == "explicit_entrance":
        query += "，从龙翔桥进入"
    elif protected == "fixed_time":
        item["fixed_time"] = True
    elif protected == "geo":
        item["geo"] = {"lng": 120.1, "lat": 30.2}
    elif protected == "place_ids":
        item["place_ids"] = ["existing-place"]
    elif protected == "verified":
        item["source"] = {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo"}
    else:
        query = "想去孤山"
    assert normalize_requested_ambiguous_entrance(draft, request_text=query) == draft


def test_repair_splits_suffixed_composite_by_the_same_place_parser(sample_itinerary):
    query = "想去西湖和龙井村"
    draft = _composite_draft(sample_itinerary)
    candidates = AnswerCandidates()
    candidate_id = candidates.save("suffixed-composite", draft)
    candidates.restrict_repair(candidate_id, [_ambiguous_title_error()])

    resolved = candidates.resolve(
        {
            "candidate_id": candidate_id,
            "changes": [{
                "path": "/days/0/items/0/title",
                "value": "西湖晨景",
            }],
        },
        query=query,
    )

    items = resolved["days"][0]["items"]
    assert len(items) == 2
    assert [activity_places(item["title"], item["kind"]) for item in items] == [
        ["西湖"],
        ["龙井村"],
    ]
    assert [item["time_slot"] for item in items] == [
        "09:30-10:30",
        "10:30-11:30",
    ]
    assert [item["duration_min"] for item in items] == [60, 60]
    assert all(
        item.get("geo") is None
        and item.get("place_ids") == []
        and item["source"].get("kind") == "inference"
        and item["source"].get("tool") is None
        and item["source"].get("evidence_id") is None
        for item in items
    )
    assert missing_requested_places(query, resolved) == []

    checked = check_itinerary(resolved, query=query)
    assert not any(
        error["code"] in {"ambiguous_activity_place", "requested_place_missing"}
        for error in checked["field_errors"]
    )


def test_entrance_title_does_not_satisfy_requested_west_lake(sample_itinerary):
    query = "想去西湖和龙井村"
    draft = _composite_draft(sample_itinerary)
    entrance_title = "西湖景区（湖滨路入口）"
    entrance_itinerary = deepcopy(draft)
    entrance_itinerary["days"][0]["items"][0]["title"] = entrance_title

    assert missing_requested_places("想去西湖", entrance_itinerary) == ["西湖"]
    assert activity_places(entrance_title, "activity") == [entrance_title]

    candidates = AnswerCandidates()
    candidate_id = candidates.save("entrance-is-not-sight", draft)
    candidates.restrict_repair(candidate_id, [_ambiguous_title_error()])

    with pytest.raises(ValueError, match="修订不得丢弃用户明确要求的地点“西湖”"):
        candidates.resolve(
            {
                "candidate_id": candidate_id,
                "changes": [{
                    "path": "/days/0/items/0/title",
                    "value": entrance_title,
                }],
            },
            query=query,
        )


@pytest.mark.parametrize(
    ("fixed_time", "source_kind"),
    [(True, "inference"), (False, "tool")],
)
def test_fixed_or_tool_sourced_composite_is_not_auto_split(
    sample_itinerary, fixed_time, source_kind,
):
    draft = _composite_draft(
        sample_itinerary,
        fixed_time=fixed_time,
        source_kind=source_kind,
    )
    payload = deepcopy(draft)
    payload["days"][0]["items"][0]["title"] = "西湖晨景"

    _split_unverified_composite_activity_repairs(
        draft,
        payload,
        [_ambiguous_title_error()],
        request_text="想去西湖和龙井村",
    )

    assert len(payload["days"][0]["items"]) == 1
    assert payload["days"][0]["items"][0]["title"] == "西湖晨景"


def test_knowledge_composite_without_evidence_is_auto_split(sample_itinerary):
    query = "想去西湖和龙井村"
    draft = _composite_draft(sample_itinerary, source_kind="knowledge")
    candidates = AnswerCandidates()
    candidate_id = candidates.save("knowledge-composite", draft)
    candidates.restrict_repair(candidate_id, [_ambiguous_title_error()])

    resolved = candidates.resolve(
        {
            "candidate_id": candidate_id,
            "changes": [{
                "path": "/days/0/items/0/title",
                "value": "西湖与龙井村",
            }],
        },
        query=query,
    )

    assert [item["title"] for item in resolved["days"][0]["items"]] == [
        "西湖", "龙井村",
    ]
    assert all(
        item["source"]["kind"] == "inference"
        and item.get("geo") is None
        and item.get("place_ids") == []
        for item in resolved["days"][0]["items"]
    )
    assert not any(
        error["code"] == "ambiguous_activity_place"
        for error in check_itinerary(resolved, query=query)["field_errors"]
    )


@pytest.mark.parametrize("source_kind", ["inference", "knowledge"])
@pytest.mark.parametrize(
    ("title", "places"),
    [
        ("西湖漫步（含孤山）", ["西湖", "孤山"]),
        ("灵隐寺（含法云古寺）", ["灵隐寺", "法云古寺"]),
        ("西湖(包括孤山)", ["西湖", "孤山"]),
        ("西湖（包含孤山、断桥）", ["西湖", "孤山", "断桥"]),
        ("西湖（孤山）", ["西湖", "孤山"]),
    ],
)
def test_included_places_share_parser_validation_and_safe_split(
    sample_itinerary, source_kind, title, places,
):
    query = "想去" + "和".join(places)
    draft = _composite_draft(sample_itinerary, source_kind=source_kind)
    draft["request_summary"]["preferences"] = places
    draft["days"][0]["items"][0]["title"] = title
    assert activity_places(title) == places
    errors = check_itinerary(draft, query=query)["field_errors"]
    assert any(error["code"] == "ambiguous_activity_place" for error in errors)
    candidates = AnswerCandidates()
    candidate_id = candidates.save("included-places", draft)
    candidates.restrict_repair(candidate_id, errors)

    resolved = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items/0/title", "value": title}],
    }, query=query)

    items = resolved["days"][0]["items"]
    assert [item["title"] for item in items] == places
    assert sum(item["duration_min"] for item in items) == 120
    assert all(
        item["geo"] is None
        and item["place_ids"] == []
        and item["source"]["kind"] == "inference"
        and item["source"].get("evidence_id") is None
        for item in items
    )
    assert missing_requested_places(query, resolved) == []
    assert not any(
        error["code"] in {"ambiguous_activity_place", "requested_place_missing"}
        for error in check_itinerary(resolved, query=query)["field_errors"]
    )


@pytest.mark.parametrize("note", [
    "含午餐", "含门票", "含预约", "含60分钟休息", "含不去孤山", "含孤山附近", "需提前预约",
])
def test_travel_notes_are_not_included_sights(sample_itinerary, note):
    title = f"西湖漫步（{note}）"
    assert activity_places(title) == ["西湖"]
    draft = _composite_draft(sample_itinerary)
    draft["days"][0]["items"][0]["title"] = title
    assert missing_requested_places("想去孤山", draft) == ["孤山"]


def _located_places(*names: str) -> list[dict]:
    return [
        {
            "id": f"place-{index}",
            "name": name,
            "query_name": name,
            "geo": {"lng": 120.1 + index / 1000, "lat": 30.2 + index / 1000},
            "day_indexes": [0],
            "source": {"kind": "tool", "tool": "data__amap_geocode"},
        }
        for index, name in enumerate(names)
    ]


def _multi_place_draft(sample_itinerary, title: str) -> dict:
    draft = _composite_draft(sample_itinerary)
    draft["request_summary"]["preferences"] = []
    draft["days"][0]["items"][0].update(
        title=title,
        geo=None,
        place_ids=[],
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )
    return draft


def test_duplicate_sight_across_days_turns_into_rest_with_reason(sample_itinerary):
    """跨日重复的景点由系统直接降级为自由活动，并写明原因。"""
    from agent.itinerary.repairs import repair_duplicate_sight_activities

    draft = deepcopy(sample_itinerary)
    draft["days"][0]["date"] = "2026-10-26"
    first_item = deepcopy(draft["days"][0]["items"][0])
    first_item.update(title="郭庄", kind="activity", time_slot="09:30-11:30", duration_min=120)
    draft["days"][0]["items"] = [first_item]

    second_day = deepcopy(draft["days"][0])
    second_day["date"] = "2026-10-27"
    duplicate = deepcopy(first_item)
    other = deepcopy(first_item)
    other.update(title="灵隐寺", time_slot="13:00-15:00")
    second_day["items"] = [duplicate, other]
    draft["days"] = [draft["days"][0], second_day]

    repaired = repair_duplicate_sight_activities(draft)

    titles = [item["title"] for item in repaired["days"][1]["items"]]
    assert titles[0] == "自由活动/休息"
    assert titles[1] == "灵隐寺"
    rest = repaired["days"][1]["items"][0]
    assert rest["kind"] == "rest"
    assert rest["geo"] is None and rest["place_ids"] == []
    assert rest["source"]["kind"] == "inference"
    assert "已在第1天安排" in rest["tips"]
    assert any("重复" in note for note in repaired["unconfirmed"])


def test_duplicate_kept_when_it_is_the_only_sight_of_that_day(sample_itinerary):
    """当天只剩这一个景点时不降级，避免触发“每天至少安排景点”的下限。"""
    from agent.itinerary.repairs import repair_duplicate_sight_activities

    draft = deepcopy(sample_itinerary)
    draft["days"][0]["date"] = "2026-10-26"
    first_item = deepcopy(draft["days"][0]["items"][0])
    first_item.update(title="郭庄", kind="activity", time_slot="09:30-11:30", duration_min=120)
    draft["days"][0]["items"] = [first_item]

    second_day = deepcopy(draft["days"][0])
    second_day["date"] = "2026-10-27"
    second_day["items"] = [deepcopy(first_item)]
    draft["days"] = [draft["days"][0], second_day]

    repaired = repair_duplicate_sight_activities(draft)

    assert repaired["days"][1]["items"][0]["title"] == "郭庄"


def test_unrequested_multi_place_activity_is_allowed_before_locations_are_attached(
    sample_itinerary,
):
    """提交阶段地图点尚未回填，名字可唯一定位的同游组合直接放行。

    坐标由后续地图补全负责；未定位到的地点会在绑定阶段写入待确认项，
    因此放行不等于声称已核验。
    """
    draft = _multi_place_draft(sample_itinerary, "苏堤春晓与花港观鱼")

    errors = check_itinerary(draft, query="")["field_errors"]

    assert not any(error["code"] == "ambiguous_activity_place" for error in errors)


def test_unlocatable_multi_place_title_still_requires_split(sample_itinerary):
    """名字本身无法唯一定位时仍拒绝，例如"古城"这类泛称。"""
    draft = _multi_place_draft(sample_itinerary, "游览西湖与古城")

    errors = check_itinerary(draft, query="")["field_errors"]

    ambiguous = [
        error for error in errors if error["code"] == "ambiguous_activity_place"
    ]
    assert ambiguous
    assert ambiguous[0].get("reason") == "unlocatable_name"
    assert "古城" in ambiguous[0]["expected"]


def test_unrequested_multi_place_activity_with_locations_is_allowed(sample_itinerary):
    """每个地点都已定位时，同一景区内的同游组合保留为一个活动。"""
    draft = _multi_place_draft(sample_itinerary, "苏堤春晓与花港观鱼")
    draft["map_places"] = _located_places("苏堤春晓", "花港观鱼")
    draft["days"][0]["items"][0]["place_ids"] = ["place-0", "place-1"]

    errors = check_itinerary(draft, query="")["field_errors"]

    assert not any(error["code"] == "ambiguous_activity_place" for error in errors)


def test_requested_multi_place_activity_without_locations_requires_split(
    sample_itinerary,
):
    """点名地点还没定位时要求拆分，好让每个点各自核验坐标。"""
    draft = _multi_place_draft(sample_itinerary, "白堤与平湖秋月")

    errors = check_itinerary(draft, query="想去白堤和平湖秋月")["field_errors"]

    ambiguous = [
        error for error in errors if error["code"] == "ambiguous_activity_place"
    ]
    assert ambiguous
    assert set(ambiguous[0]["expected"]) == {"白堤", "平湖秋月"}


def test_requested_multi_place_activity_with_all_locations_is_allowed(
    sample_itinerary,
):
    """点名的地点都已定位时不再强拆：地图上每点都在，拆反而与已核验坐标冲突。"""
    draft = _multi_place_draft(sample_itinerary, "白堤与平湖秋月")
    draft["map_places"] = _located_places("白堤", "平湖秋月")
    draft["days"][0]["items"][0]["place_ids"] = ["place-0", "place-1"]

    errors = check_itinerary(draft, query="想去白堤和平湖秋月")["field_errors"]

    assert not any(error["code"] == "ambiguous_activity_place" for error in errors)


def _saved_fixture():
    path = Path(__file__).resolve().parents[1] / "fixtures" / "hangzhou-v66-activities.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _draft(sample_itinerary, title, source_kind="inference", source_tool=None):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(origin=None, destination="杭州", preferences=[])
    draft["transport"] = []
    item = draft["days"][0]["items"][0]
    item.update(
        title=title, kind="activity", time_slot="09:00-11:00", duration_min=120,
        fixed_time=False, geo=None, place_ids=[],
        source={"kind": source_kind, "tool": source_tool, "evidence_id": None},
    )
    return draft


@pytest.mark.parametrize("source_kind", ["knowledge", "inference"])
@pytest.mark.parametrize("source_tool", [None, "data__amap_geocode"])
@pytest.mark.parametrize(("title", "expected"), [
    ("西湖晨游（苏堤、孤山）", ["西湖", "苏堤", "孤山"]),
    ("西湖西线（郭庄、净慈寺）", ["西湖", "郭庄", "净慈寺"]),
    ("西湖晨游(苏堤，孤山)", ["西湖", "苏堤", "孤山"]),
    ("孤山路citywalk（最美转角、西泠印社）", ["西泠印社"]),
    ("白堤、北山街漫步", ["白堤", "北山街"]),
    ("法喜寺 & 龙井村", ["法喜寺", "龙井村"]),
    ("植物园（玉泉鱼跃、百草园）", ["植物园", "玉泉鱼跃", "百草园"]),
])
def test_real_title_forms_split_without_inheriting_map_claims(
    sample_itinerary, source_kind, source_tool, title, expected,
):
    draft = _draft(sample_itinerary, title, source_kind, source_tool)
    candidates = AnswerCandidates()
    candidate_id = candidates.save("v66-title", draft)
    candidates.restrict_repair(candidate_id, [{
        "code": "ambiguous_activity_place", "path": "/days/0/items/0/title",
    }])

    result = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": "/days/0/items/0/title", "value": title}],
    }, query="想去西湖和孤山")

    items = result["days"][0]["items"]
    assert [item["title"] for item in items] == expected
    assert sum(item["duration_min"] for item in items) == 120
    assert items[0]["time_slot"].startswith("09:00-")
    assert items[-1]["time_slot"].endswith("-11:00")
    assert all(
        item["source"]["kind"] == "inference"
        and item["source"].get("tool") is None
        and item["source"].get("evidence_id") is None
        and item["geo"] is None
        and item["place_ids"] == []
        for item in items
    )
    assert candidates.payloads[candidate_id] == draft


@pytest.mark.parametrize("protected", ["fixed_time", "geo", "place_ids", "evidence_id", "verified_source", "other_tool", "short_window"])
def test_stale_map_tool_exception_does_not_split_protected_items(sample_itinerary, protected):
    draft = _draft(sample_itinerary, "西湖（苏堤、孤山）", source_tool="data__amap_geocode")
    item = draft["days"][0]["items"][0]
    if protected == "fixed_time":
        item["fixed_time"] = True
    elif protected == "geo":
        item["geo"] = {"lng": 120.14, "lat": 30.25}
    elif protected == "place_ids":
        item["place_ids"] = ["saved-place"]
    elif protected == "evidence_id":
        item["source"]["evidence_id"] = "saved-geocode"
    elif protected == "verified_source":
        item["source"]["kind"] = "tool"
    elif protected == "other_tool":
        item["source"]["tool"] = "rail__get-tickets"
    else:
        item.update(time_slot="09:00-09:30", duration_min=30)
    result = deepcopy(draft)

    _split_unverified_composite_activity_repairs(draft, result, [{
        "code": "ambiguous_activity_place", "path": "/days/0/items/0/title",
    }], request_text="想去西湖和孤山")

    assert result == draft


def test_user_named_turning_point_is_not_removed_as_a_description(sample_itinerary):
    draft = _draft(sample_itinerary, "孤山路citywalk（最美转角、西泠印社）")
    result = deepcopy(draft)
    _split_unverified_composite_activity_repairs(draft, result, [{
        "code": "ambiguous_activity_place", "path": "/days/0/items/0/title",
    }], request_text="我要求去最美转角和西泠印社")
    assert [item["title"] for item in result["days"][0]["items"]] == ["最美转角", "西泠印社"]


def test_saved_v66_activities_resolve_all_list_titles_and_keep_requested_places(sample_itinerary):
    fixture = _saved_fixture()
    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(origin=None, destination="杭州", preferences=[])
    draft["transport"] = []
    draft["days"] = deepcopy(fixture["days"])
    errors = check_itinerary(draft, query=fixture["query"])["field_errors"]
    title_errors = [error for error in errors if error["code"] == "ambiguous_activity_place"]
    # 两条仍要求拆分：含用户点名的孤山，以及"西湖西线（郭庄、净慈寺）"（郭庄、
    # 净慈寺的官方全名都落在西湖景区内，仍算用户点名的西湖）。其余多地点标题放行。
    assert len(title_errors) == 2
    assert all(error.get("reason") == "requested_place" for error in title_errors)
    candidates = AnswerCandidates()
    candidate_id = candidates.save("saved-v66-activities", draft)
    candidates.restrict_repair(candidate_id, errors)

    result = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [
            {"path": error["path"], "value": draft["days"][int(error["path"].split("/")[2])]["items"][int(error["path"].split("/")[4])]["title"]}
            for error in title_errors
        ],
    }, query=fixture["query"])

    assert missing_requested_places(fixture["query"], result) == []
    assert not any(
        error["code"] in {"ambiguous_activity_place", "requested_place_missing", "duplicate_activity"}
        for error in check_itinerary(result, query=fixture["query"])["field_errors"]
    )
    # 「西湖晨游（苏堤、孤山）」与「西湖西线（郭庄、净慈寺）」分属西湖两侧，
    # 拆开后各含一条「西湖」活动是字面结果；跨日重复另有校验与自动降级。
    assert sum(item["title"] == "西湖" for day in result["days"] for item in day["items"]) == 2
    for before, after in zip(draft["days"], result["days"], strict=True):
        assert [item for item in after["items"] if item["kind"] in {"meal", "rest"}] == [
            item for item in before["items"] if item["kind"] in {"meal", "rest"}
        ]


def test_saved_v66_rail_suggestions_apply_both_actual_station_pairs(sample_itinerary):
    fixture = _saved_fixture()
    draft = deepcopy(sample_itinerary)
    draft["request_summary"] = deepcopy(fixture["request_summary"])
    draft["days"] = deepcopy(fixture["days"])
    draft["transport"] = deepcopy(fixture["transport"])
    messages = fixture["rail_messages"]
    errors = _rail_evidence_repair_errors(
        ["rail_fact_unverified: transport[0]", "rail_fact_unverified: transport[1]"],
        itinerary=draft, messages=messages,
    )
    assert len(errors) == 2
    assert all(len(error["available_candidates"]) == 1 for error in errors)
    choices = [error["available_candidates"][0] for error in errors]
    assert [option["train_code"] for option in choices] == ["G2189", "G7550"]
    candidates = AnswerCandidates()
    candidate_id = candidates.save("saved-v66-rail", draft)
    candidates.restrict_repair(candidate_id, errors)

    result = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [option["suggested_change"] for option in choices],
    })

    assert [(leg["from_name"], leg["to_name"]) for leg in result["transport"]] == [
        ("金山北站", "杭州东站"), ("杭州东站", "金山北站"),
    ]
    assert [leg["departure_window"] for leg in result["transport"]] == [
        "07:48-08:27", "18:52-19:24",
    ]
    for leg, choice, scope in zip(result["transport"], choices, [("上海", "杭州"), ("杭州", "上海")], strict=True):
        fact = TransportItem.model_validate(leg)
        assert _rail_fact_evidence_id(
            fact, messages, choice["evidence_id"], choice["date"], *scope,
        ) == choice["evidence_id"]
        assert _rail_fact_result_is_unique(fact, messages, choice["evidence_id"], choice["date"])
    assert candidates.payloads[candidate_id] == draft


def test_saved_v66_combined_repair_survives_finalization(sample_itinerary):
    fixture = _saved_fixture()
    draft = deepcopy(sample_itinerary)
    draft["request_summary"] = deepcopy(fixture["request_summary"])
    draft["days"] = deepcopy(fixture["days"])
    draft["transport"] = deepcopy(fixture["transport"])
    # 保存的草稿不含预算；两天行程缺预算必然触发 detail_incomplete，
    # 这里补上提交契约要求的估算，测试才聚焦"合并修订能否存活到最终化"。
    draft["budget_estimate"] = {
        "total_cny": 3000.0,
        "breakdown": [{"item": "交通与住宿估算", "amount_cny": 3000.0}],
    }
    messages = fixture["rail_messages"]
    checked = check_itinerary(draft, query=fixture["query"], messages=messages)
    errors = [*checked["field_errors"], *_rail_evidence_repair_errors(
        ["rail_fact_unverified: transport[0]", "rail_fact_unverified: transport[1]"],
        itinerary=draft, messages=messages,
    )]
    changes = []
    for error in errors:
        if error["code"] == "ambiguous_activity_place":
            parts = error["path"].split("/")
            changes.append({
                "path": error["path"],
                "value": draft["days"][int(parts[2])]["items"][int(parts[4])]["title"],
            })
        elif error["code"] == "rail_evidence_mismatch":
            options = error["available_candidates"]
            assert len(options) == 1
            changes.append(options[0]["suggested_change"])
    candidates = AnswerCandidates()
    candidate_id = candidates.save("saved-v66-combined", draft)
    candidates.restrict_repair(candidate_id, errors)

    revised = candidates.resolve({
        "candidate_id": candidate_id, "changes": changes,
    }, query=fixture["query"])
    result, issues = finalize_output(revised, messages, render_answer=True)

    assert missing_requested_places(fixture["query"], result) == []
    # 午休保持可选，不再占用模型修复额度。
    remaining = check_itinerary(result, query=fixture["query"], messages=messages)
    assert remaining["valid"]
    assert any(warning["code"] == "missing_requested_rest" for warning in remaining.get("warnings", []))
    assert not any(issue.startswith("rail_fact_unverified:") for issue in issues)


def _payload(items):
    return {"days": [{"date": "2026-11-06", "items": items}]}


def _error(code, index=0, deficit=60):
    return {
        "code": code,
        "path": f"/days/0/items/{index}/time_slot",
        "deficit_min": deficit,
    }


def test_departure_conflict_shortens_the_movable_activity():
    payload = _payload([
        {"title": "拙政园", "kind": "activity", "time_slot": "09:00-17:00", "duration_min": 480},
    ])
    _apply_time_shift_repairs(payload, [_error("departure_before_activity_end", deficit=120)])
    item = payload["days"][0]["items"][0]
    assert item["time_slot"] == "09:00-15:00"
    assert item["duration_min"] == 360


def test_postmap_departure_repair_requires_validator_suggestion_and_preserves_original():
    payload = _payload([{"title": "拙政园", "kind": "activity", "time_slot": "09:00-17:00", "duration_min": 480}])
    error = _error("departure_before_activity_end", deficit=72)
    error["suggested_changes"] = [{"kind": "shorten_optional_activity", "path": error["path"], "by_min": 72}]
    repaired = safe_postmap_departure_repair(payload, [error])
    assert repaired["days"][0]["items"][0]["time_slot"] == "09:00-15:48"
    assert payload["days"][0]["items"][0]["time_slot"] == "09:00-17:00"
    payload["days"][0]["items"][0]["fixed_time"] = True
    assert safe_postmap_departure_repair(payload, [error]) is None
    error["suggested_changes"] = []
    assert safe_postmap_departure_repair(payload, [error]) is None


def test_postmap_departure_repair_handles_mixed_errors_and_floor_activity():
    payload = {
        "days": [{"items": [{"title": "午餐", "kind": "meal", "time_slot": "12:00-13:00",
                               "source": {"kind": "inference"}}]}, {"items": [
            {"title": "游览", "kind": "activity", "time_slot": "16:00-18:00",
             "source": {"kind": "inference"}},
            {"title": "晚餐", "kind": "activity", "time_slot": "18:00-20:00",
             "source": {"kind": "inference"}},
        ]}],
        "transport": [{
            "mode": "rail", "from_name": "成都东站", "to_name": "重庆西站",
            "departure_window": "18:57-20:05",
            "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "train"},
        }],
    }
    repaired = safe_postmap_departure_repair(payload, [
        {"code": "missing_meal", "path": "/days/0/items"},
        {"code": "departure_before_activity_end", "path": "/days/1/items/1/time_slot",
         "deficit_min": 73, "evidence_id": "train", "suggested_changes": []},
    ])
    assert repaired is not None
    assert repaired["days"][1]["items"][1]["time_slot"] == "18:00-18:47"


def test_arrival_conflict_shifts_the_activity_later():
    payload = _payload([
        {"title": "平江路", "kind": "activity", "time_slot": "13:00-15:00", "duration_min": 120},
    ])
    _apply_time_shift_repairs(payload, [_error("arrival_after_activity", deficit=90)])
    item = payload["days"][0]["items"][0]
    assert item["time_slot"] == "14:30-16:30"
    assert item["duration_min"] == 120


def test_fixed_activity_is_never_moved():
    payload = _payload([
        {"title": "拙政园", "kind": "activity", "fixed_time": True,
         "time_slot": "09:00-17:00", "duration_min": 480},
    ])
    _apply_time_shift_repairs(payload, [_error("departure_before_activity_end")])
    assert payload["days"][0]["items"][0]["time_slot"] == "09:00-17:00"


def test_transport_item_is_never_moved():
    payload = _payload([
        {"title": "返程", "kind": "transport", "time_slot": "09:00-17:00", "duration_min": 480},
    ])
    _apply_time_shift_repairs(payload, [_error("departure_before_activity_end")])
    assert payload["days"][0]["items"][0]["time_slot"] == "09:00-17:00"


def test_shortest_window_keeps_thirty_minutes():
    payload = _payload([
        {"title": "外滩", "kind": "activity", "time_slot": "09:00-09:40", "duration_min": 40},
    ])
    _apply_time_shift_repairs(payload, [_error("departure_before_activity_end", deficit=120)])
    item = payload["days"][0]["items"][0]
    assert item["time_slot"] == "09:00-09:30"
    assert item["duration_min"] == 30


def test_unrelated_errors_are_left_alone():
    payload = _payload([
        {"title": "外滩", "kind": "activity", "time_slot": "09:00-11:00", "duration_min": 120},
    ])
    _apply_time_shift_repairs(payload, [{"code": "duplicate_activity", "path": "/days/0/items/0/title"}])
    assert payload["days"][0]["items"][0]["time_slot"] == "09:00-11:00"
