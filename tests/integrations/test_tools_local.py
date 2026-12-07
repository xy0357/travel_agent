"""Related domain regressions with shared imports and explicit fixtures."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from agent.integrations.registry import NativeToolProvider, UnifiedRegistry
from agent.tools_local.base import NATIVE_REGISTRY
from agent.tools_local.compute import UnsafeExpression, calculate
from agent.tools_local.control import ITINERARY_SCHEMA, submit_answer
from agent.tools_local.planning import date_math, read_artifact, validate_itinerary
from tests.runtime.test_loop_contract import valid_itinerary


def test_minimal_local_tools_are_registered_under_external_names():
    assert {"calculate", "submit_answer"}.issubset(NATIVE_REGISTRY)
    assert NATIVE_REGISTRY["calculate"].fn is calculate
    assert NATIVE_REGISTRY["submit_answer"].fn is submit_answer


def test_submit_answer_description_preserves_explicit_places_as_single_points():
    description = NATIVE_REGISTRY["submit_answer"].description

    assert "用户明确点名的景点要逐个保留" in description
    assert "不用斜线并列地点冒充一个已选点位" in description


def test_submit_answer_schema_requires_structured_schedule_without_answer():
    properties = ITINERARY_SCHEMA["properties"]
    item = properties["days"]["items"]["properties"]["items"]["items"]

    assert "answer" not in properties
    assert properties["days"]["type"] == "array"
    assert properties["transport"]["type"] == "array"
    assert item["type"] == "object"
    assert item["properties"]["time_slot"]["pattern"].startswith("^")
    assert item["properties"]["duration_min"]["type"] == "integer"
    assert item["properties"]["duration_min"]["minimum"] == 1

    from agent.integrations.registry import NativeToolProvider

    exposed = next(
        spec.parameters for spec in NativeToolProvider().specs()
        if spec.real_name == "submit_answer"
    )
    assert exposed == ITINERARY_SCHEMA


@pytest.mark.asyncio
async def test_calculate_returns_arithmetic_result():
    assert await NATIVE_REGISTRY["calculate"].fn("(120+35)*2") == {
        "expression": "(120+35)*2",
        "result": 310,
    }


@pytest.mark.asyncio
async def test_calculate_rejects_unsafe_syntax():
    with pytest.raises(UnsafeExpression):
        await calculate("__import__('os')")


@pytest.mark.asyncio
async def test_submit_answer_validates_and_preserves_itinerary(sample_itinerary):
    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is True
    assert payload["itinerary"]["answer"].startswith("概览：")
    assert payload["itinerary"]["transport"][0]["source"]["kind"] == "tool"


@pytest.mark.asyncio
async def test_submit_answer_clears_unverified_placeholder_before_schedule_check(sample_itinerary):
    transfer = {
        "mode": "self_arranged", "status": "self_arranged", "day_index": 0,
        "from_name": "西湖", "to_name": "返回酒店", "departure_window": "16:00-17:30",
        "source": {"kind": "inference", "note": "路线与费用待确认，由用户自行安排。"},
    }
    sample_itinerary["transport"].append(transfer)

    submitted = await submit_answer(**sample_itinerary)

    assert submitted["accepted"] is True
    assert all(leg["to_name"] != "返回酒店" for leg in submitted["itinerary"]["transport"])


@pytest.mark.asyncio
async def test_submit_answer_accepts_structured_payload_without_model_answer(
    sample_itinerary,
):
    sample_itinerary.pop("answer")

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is True
    # 模型可以不写 answer，但对外不能是空解答：由系统统一渲染摘要。
    answer = payload["itinerary"]["answer"]
    assert answer.strip()
    assert "行程已生成" in answer


@pytest.mark.asyncio
async def test_submit_answer_fills_derivable_time_and_moves_lodging(
    sample_itinerary,
):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(time_slot="", duration_min=90, fixed_time=False)
    lodging = dict(first)
    lodging.update(
        title="酒店住宿",
        kind="hotel",
        time_slot="20:00-23:00",
        duration_min=180,
        tips="酒店位置与价格待确认",
    )
    sample_itinerary["days"][0]["items"].append(lodging)

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is True
    item = payload["itinerary"]["days"][0]["items"][0]
    assert item["time_slot"] == "09:00-10:30"
    assert item["duration_min"] == 90
    assert all(
        entry["kind"] != "hotel"
        for entry in payload["itinerary"]["days"][0]["items"]
    )
    assert any(
        "住宿建议" in note and "酒店住宿" in note
        for note in payload["itinerary"]["unconfirmed"]
    )


@pytest.mark.asyncio
async def test_submit_answer_shortens_only_flexible_activity_for_daily_limit(
    sample_itinerary,
):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(
        title="已核验铁路",
        kind="transport",
        time_slot="08:00-19:00",
        duration_min=660,
        fixed_time=True,
        source={
            "kind": "tool",
            "tool": "rail__get-tickets",
            "evidence_id": "rail-1",
        },
    )
    optional = dict(first)
    optional.update(
        title="可选夜景",
        kind="attraction",
        time_slot="19:00-21:00",
        duration_min=120,
        fixed_time=False,
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )
    sample_itinerary["days"][0]["items"].append(optional)

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is True
    items = payload["itinerary"]["days"][0]["items"]
    assert items[0]["time_slot"] == "08:00-19:00"
    assert items[0]["duration_min"] == 660
    assert items[1]["time_slot"] == "19:00-20:00"
    assert items[1]["duration_min"] == 60


@pytest.mark.asyncio
async def test_submit_answer_downgrades_rednote_activity_to_inference(sample_itinerary):
    item = sample_itinerary["days"][0]["items"][0]
    item["source"] = {"kind": "tool", "tool": "rednote__get_note_content", "evidence_id": "note-1"}

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is True
    source = payload["itinerary"]["days"][0]["items"][0]["source"]
    assert source["kind"] == "inference"
    assert source["tool"] is None
    assert source["evidence_id"] is None
    assert "小红书笔记仅提供游览灵感" in source["note"]


@pytest.mark.asyncio
async def test_submit_answer_returns_issues_for_missing_source(sample_itinerary):
    del sample_itinerary["transport"][0]["source"]

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is False
    assert payload["issues"]


@pytest.mark.asyncio
async def test_submit_answer_rejects_missing_day_item_title(sample_itinerary):
    sample_itinerary["days"][0]["items"][0].pop("title")

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is False
    assert "title" in payload["issues"][0]


@pytest.mark.asyncio
async def test_submit_answer_rejects_multiple_alternative_places_in_one_activity(sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["title"] = "陆家嘴/东方明珠"

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is False
    assert any(issue.startswith("ambiguous_activity_place:") for issue in payload["issues"])


@pytest.mark.asyncio
async def test_submit_answer_allows_one_place_with_slash_separated_experiences(sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["title"] = "大雁塔（外观/喷泉）"

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is True


@pytest.mark.asyncio
async def test_submit_answer_allows_one_place_with_alternative_visit_modes(sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["title"] = "城墙骑行/步行"

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is True


@pytest.mark.asyncio
async def test_submit_answer_splits_requested_multi_place_title_deterministically(
    sample_itinerary,
):
    """用户点名的多地点标题在提交入口就被拆分，不靠模型反复重写。"""
    item = sample_itinerary["days"][0]["items"][0]
    item.update(
        kind="activity",
        title="白堤与平湖秋月",
        time_slot="09:30-11:30",
        duration_min=120,
        geo=None,
        place_ids=[],
        source={"kind": "inference", "tool": None, "evidence_id": None},
    )
    sample_itinerary["request_summary"]["preferences"] = ["白堤", "平湖秋月"]

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is True
    items = payload["itinerary"]["days"][0]["items"]
    titles = [entry["title"] for entry in items]
    assert "白堤与平湖秋月" not in titles
    split_items = [entry for entry in items if entry["title"] in {"白堤", "平湖秋月"}]
    assert [entry["title"] for entry in split_items] == ["白堤", "平湖秋月"]
    assert [entry["time_slot"] for entry in split_items] == ["09:30-10:30", "10:30-11:30"]
    assert [entry["duration_min"] for entry in split_items] == [60, 60]
    assert all(
        entry["source"]["kind"] == "inference"
        and entry["source"].get("tool") is None
        and entry["source"].get("evidence_id") is None
        and entry.get("geo") is None
        and entry.get("place_ids") == []
        for entry in split_items
    )


@pytest.mark.asyncio
async def test_submit_answer_splits_unrequested_multi_place_title_too(sample_itinerary):
    """未点名的同游组合也在提交入口拆开：每个地点各自定位，不再存在
    “一个标题多个地图点”的不确定状态。"""
    item = sample_itinerary["days"][0]["items"][0]
    item.update(
        kind="activity",
        title="苏堤春晓与花港观鱼",
        time_slot="09:30-11:30",
        duration_min=120,
        geo=None,
        place_ids=[],
    )
    sample_itinerary["request_summary"]["preferences"] = []

    payload = await submit_answer(**sample_itinerary)

    titles = [entry["title"] for entry in payload["itinerary"]["days"][0]["items"]]
    assert "苏堤春晓与花港观鱼" not in titles
    split_items = [
        entry for entry in payload["itinerary"]["days"][0]["items"]
        if entry["title"] in {"苏堤春晓", "花港观鱼"}
    ]
    assert [entry["time_slot"] for entry in split_items] == ["09:30-10:30", "10:30-11:30"]


@pytest.mark.asyncio
@pytest.mark.parametrize("title", [
    "西湖东线（孤山→白堤）",
    "西湖周边休闲（植物园→孤山路）",
    "断桥残雪与白堤漫步",
    "苏堤春晓与花港观鱼",
])
async def test_submit_answer_allows_two_locatable_sights_in_one_activity(
    sample_itinerary, title
):
    """同一景区内的同游组合保留为一个活动；坐标由地图补全负责。

    用户点名的地点仍必须各自独立（见 test_activity_place_repairs 与
    test_hangzhou_v66_repairs）；无法唯一定位的名字仍被拒绝。
    """
    sample_itinerary["days"][0]["items"][0]["title"] = title

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is True
    assert not any(
        issue.startswith("ambiguous_activity_place:")
        for issue in payload.get("issues", [])
    )


@pytest.mark.asyncio
async def test_submit_answer_rejects_distinct_places_with_alternative_visit_modes(sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["title"] = "西安博物院/回民街"

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is False
    assert any(issue.startswith("ambiguous_activity_place:") for issue in payload["issues"])


@pytest.mark.asyncio
async def test_submit_answer_rejects_alternative_places_inside_parentheses(sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["title"] = "西湖（断桥/孤山）"

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is False
    assert any(issue.startswith("ambiguous_activity_place:") for issue in payload["issues"])


@pytest.mark.asyncio
async def test_submit_answer_allows_food_options_in_meal_title(sample_itinerary):
    item = sample_itinerary["days"][0]["items"][0]
    item["title"] = "午餐（豫园/城隍庙）"
    item["kind"] = "activity"

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is True


@pytest.mark.asyncio
async def test_submit_answer_rejects_repeating_the_same_activity_on_another_day(sample_itinerary):
    from copy import deepcopy

    sample_itinerary["days"][0]["items"][0]["title"] = "豫园游览"
    repeated_day = deepcopy(sample_itinerary["days"][0])
    repeated_day["date"] = "2026-10-02"
    repeated_day["items"] = [deepcopy(repeated_day["items"][0])]
    sample_itinerary["days"] = [sample_itinerary["days"][0], repeated_day]
    sample_itinerary["days"][0]["date"] = "2026-10-01"

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is False
    duplicate_issue = next(
        issue for issue in payload["issues"] if issue.startswith("duplicate_activity:")
    )
    assert "豫园" in duplicate_issue
    assert "第1天" in duplicate_issue
    error = next(error for error in payload["field_errors"] if error["code"] == "duplicate_activity")
    change = error["suggested_changes"][0]
    assert change["path"] == "/days/1/items/0"
    replacement = change["value"]
    assert replacement["title"] == "自由活动/休息"
    assert replacement["kind"] == "rest"
    assert replacement["source"]["kind"] == "inference"


@pytest.mark.asyncio
async def test_submit_does_not_silently_remove_a_revised_sight(sample_itinerary):
    from copy import deepcopy

    first = deepcopy(sample_itinerary["days"][0])
    first["date"] = "2026-10-01"
    first["items"][0].update(title="豫园游览", kind="activity")
    first["items"] = first["items"][:1]
    second = deepcopy(first)
    second["date"] = "2026-10-02"
    other = deepcopy(second["items"][0])
    other.update(title="南京路步行街漫步", time_slot="14:00-15:00", duration_min=60)
    second["items"].append(other)
    sample_itinerary["days"] = [first, second]

    result = await submit_answer(**sample_itinerary)

    assert result["accepted"] is False
    assert any(error["code"] == "duplicate_activity" for error in result["field_errors"])
    assert second["items"][0]["title"] == "豫园游览"


@pytest.mark.asyncio
async def test_submit_answer_rejects_vague_transport(sample_itinerary):
    sample_itinerary["transport"][0]["departure_window"] = None
    sample_itinerary["transport"][0]["route_steps"] = []
    sample_itinerary["transport"][0]["alternatives"] = []

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is False
    assert any("缺少主方案分步说明" in issue for issue in payload["issues"])
    assert not any("缺少备选交通方案" in issue for issue in payload["issues"])


@pytest.mark.asyncio
async def test_submit_answer_accepts_detailed_unconfirmed_transport_fallback(
    sample_itinerary,
):
    transport = sample_itinerary["transport"][0]
    transport.update(
        {
            "duration_min": None,
            "distance_km": None,
            "summary": "路线工具不可用；保留可执行的核验步骤和出租车备选方案。",
            "source": {"kind": "inference"},
        }
    )
    sample_itinerary["unconfirmed"] = [
        "路线工具不可用，具体线路、耗时和费用需出发当天复查。"
    ]

    payload = await submit_answer(**sample_itinerary)

    assert payload["accepted"] is True
    assert payload["itinerary"]["transport"][0]["duration_min"] is None
    assert payload["itinerary"]["unconfirmed"]


def test_itinerary_schema_is_strict_and_has_no_references():
    def walk(node):
        if isinstance(node, dict):
            assert "$defs" not in node
            assert "$ref" not in node
            assert "anyOf" not in node
            if node.get("type") == "object" or "properties" in node:
                assert node["additionalProperties"] is False
                assert node["required"] == list(node.get("properties", {}))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(ITINERARY_SCHEMA)

    item_schema = ITINERARY_SCHEMA["properties"]["days"]["items"]["properties"][
        "items"
    ]["items"]
    assert "title" in item_schema["properties"]
    assert "title" in item_schema["required"]


@pytest.mark.asyncio
@pytest.mark.parametrize("light", ["夕照", "日落", "日出", "晚霞"])
async def test_submit_answer_allows_one_sight_and_light_description(sample_itinerary, light):
    sample_itinerary["days"][0]["items"][0]["title"] = f"雷峰塔与{light}"
    payload = await submit_answer(**sample_itinerary)
    assert payload["accepted"] is True


def test_transport_index_at_tail_is_appended_instead_of_failing(sample_itinerary):
    """行程只有 1 条交通时，模型改 /transport/1（它以为有返程）不应整轮作废。"""
    from agent.itinerary.repairs import AnswerCandidates

    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(origin="上海", destination="杭州")
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", draft)
    candidates.restrict_repair(
        candidate_id, [{"code": "rail_fact_unverified", "path": "/transport"}]
    )
    leg = {
        "mode": "高铁",
        "from_name": "杭州东站",
        "to_name": "上海虹桥站",
        "summary": "返程待核验",
        "source": {"kind": "inference"},
    }
    index = len(draft["transport"])

    result = candidates.resolve({
        "candidate_id": candidate_id,
        "changes": [{"path": f"/transport/{index}", "value": leg}],
    })

    assert len(result["transport"]) == index + 1
    assert result["transport"][-1]["to_name"] == "上海虹桥站"


def test_transport_index_past_the_tail_is_still_rejected(sample_itinerary):
    from agent.itinerary.repairs import AnswerCandidates

    draft = deepcopy(sample_itinerary)
    draft["request_summary"].update(origin="上海", destination="杭州")
    candidates = AnswerCandidates()
    candidate_id = candidates.save("draft", draft)
    candidates.restrict_repair(
        candidate_id, [{"code": "rail_fact_unverified", "path": "/transport"}]
    )
    leg = {"mode": "高铁", "from_name": "杭州东站", "to_name": "上海虹桥站",
           "summary": "返程待核验", "source": {"kind": "inference"}}

    with pytest.raises(ValueError, match="path 不存在或无法替换"):
        candidates.resolve({
            "candidate_id": candidate_id,
            "changes": [{"path": f"/transport/{len(draft['transport']) + 3}", "value": leg}],
        })


@pytest.mark.asyncio
async def test_date_math_crosses_year_and_returns_weekday():
    result = await date_math("2026-12-31", 1)

    assert result["date"] == "2027-01-01"
    assert result["weekday"] == "星期五"


@pytest.mark.asyncio
async def test_validate_itinerary_checks_duration_dates_and_budget():
    itinerary = valid_itinerary()
    itinerary["request_summary"]["budget_cny"] = 100
    itinerary["days"] = [
        {
            "date": "2026-10-01",
            "items": [
                {
                    "title": "长线游览",
                    "duration_min": 721,
                    "source": {"kind": "knowledge"},
                }
            ],
        },
        {"date": "2026-10-03", "items": []},
    ]
    itinerary["budget_estimate"] = {
        "total_cny": 120,
        "breakdown": [{"item": "交通", "amount_cny": 110}],
    }

    result = await validate_itinerary(**itinerary)

    assert result["valid"] is False
    assert {
        "day_too_long",
        "date_not_contiguous",
    }.issubset({issue.split(":", 1)[0] for issue in result["issues"]})
    assert any(warning["code"] == "budget_exceeded" and warning["actual"] == 110
               for warning in result["warnings"])


@pytest.mark.asyncio
async def test_budget_warning_preserves_breakdown_total(sample_itinerary):
    from agent.itinerary.rendering import prepare_local_itinerary
    from agent.itinerary.validation import check_itinerary

    itinerary = deepcopy(sample_itinerary)
    itinerary["request_summary"]["budget_cny"] = 6000
    itinerary["budget_estimate"] = {
        "total_cny": 6000,
        "breakdown": [{"item": "已核验车票", "amount_cny": 2000}, {"item": "估算费用", "amount_cny": 5000}],
    }
    prepared = prepare_local_itinerary(itinerary)
    result = check_itinerary(prepared)
    warning = next(item for item in result["warnings"] if item["code"] == "budget_exceeded")

    assert prepared["budget_estimate"]["total_cny"] == 7000
    assert warning["actual"] == 7000
    assert warning["expected"] == 6000
    assert warning["breakdown_total"] == 7000
    assert not any(item["code"] == "budget_exceeded" for item in result["field_errors"])


@pytest.mark.asyncio
async def test_validate_itinerary_rejects_blank_activity_title():
    itinerary = valid_itinerary()
    itinerary["days"] = [
        {"date": "2026-10-01", "items": [{"title": "  ", "source": {"kind": "knowledge"}}]}
    ]

    result = await validate_itinerary(**itinerary)

    assert result["valid"] is False
    assert result["issues"][0].startswith("schema_invalid:")
    assert "title" in result["issues"][0]


@pytest.mark.asyncio
async def test_validate_itinerary_rejects_missing_activity_title():
    itinerary = valid_itinerary()
    itinerary["days"] = [
        {"date": "2026-10-01", "items": [{"source": {"kind": "knowledge"}}]}
    ]

    result = await validate_itinerary(**itinerary)

    assert result["valid"] is False
    assert result["issues"][0].startswith("schema_invalid:")


@pytest.mark.asyncio
async def test_validate_itinerary_accepts_detailed_transport(sample_itinerary):
    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}

    result = await validate_itinerary(**sample_itinerary)

    assert result == {"valid": True, "issues": []}


def test_submit_schema_keeps_fixed_time_editable_and_route_links_system_filled():
    from agent.tools_local.base import NATIVE_REGISTRY

    transport = ITINERARY_SCHEMA["properties"]["transport"]["items"]["properties"]
    day_item = ITINERARY_SCHEMA["properties"]["days"]["items"]["properties"]["items"]["items"]["properties"]
    assert {"leg_id", "from_place_id", "to_place_id", "route_geometry"}.isdisjoint(transport)
    assert "fixed_time" in day_item
    description = NATIVE_REGISTRY["submit_answer"].description
    assert "开园时间、接驳估算、攻略建议" in description
    assert "都不是固定时段" in description


@pytest.mark.asyncio
@pytest.mark.parametrize("start_date,day_label,valid", [(None, "第1天", True), (None, "第3天", False), ("2026-10-20", "第1天", False)])
async def test_relative_day_requires_unknown_start_and_correct_order(sample_itinerary, start_date, day_label, valid):
    sample_itinerary["request_summary"]["start_date"] = start_date
    sample_itinerary["days"][0]["date"] = day_label
    sample_itinerary["transport"][0]["source"] = {"kind": "knowledge"}
    result = await validate_itinerary(**sample_itinerary)
    invalid_date = any(issue.startswith("invalid_date:") for issue in result["issues"])
    assert invalid_date is (not valid)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool",
    ["osm__search_places", "osm__geocode", "open_meteo__geocoding"],
)
async def test_validate_itinerary_rejects_location_tool_as_whole_schedule_source(
    tool,
):
    itinerary = valid_itinerary()
    itinerary["days"] = [
        {
            "date": "2026-10-01",
            "items": [
                {
                    "time_slot": "09:30-10:00",
                    "title": "杭州东站出发",
                    "kind": "transport",
                    "duration_min": 30,
                    "tips": "集合、寄存行李并按实时交通出发。",
                    "geo": {"lat": 30.2935486, "lng": 120.2082034},
                    "source": {
                        "kind": "tool",
                        "tool": tool,
                        "note": "地点工具确认坐标",
                    },
                }
            ],
        }
    ]

    result = await validate_itinerary(**itinerary)

    assert result["valid"] is False
    assert any(
        issue.startswith("mixed_source: 2026-10-01 items[0]")
        for issue in result["issues"]
    )


@pytest.mark.asyncio
async def test_submit_demotes_geocode_as_activity_source_but_keeps_submission_valid(sample_itinerary):
    from agent.tools_local.control import submit_answer

    itinerary = deepcopy(sample_itinerary)
    itinerary["days"][0]["items"][0]["source"] = {
        "kind": "tool", "tool": "data__amap_geocode", "confidence": 0.9,
    }
    result = await submit_answer(**itinerary)

    assert result["accepted"] is True
    source = result["itinerary"]["days"][0]["items"][0]["source"]
    assert source["kind"] == "inference"
    assert source["tool"] is None
    assert source["confidence"] == 0.5


@pytest.mark.asyncio
async def test_read_artifact_reads_only_inside_configured_root(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "result.txt").write_text("abcdef", encoding="utf-8")

    result = await read_artifact(
        "artifact://artifacts/result.txt", 3, artifacts=root
    )

    assert result["ref"] == "artifact://artifacts/result.txt"
    assert result["content"] == "abc"
    assert result["chars"] == 6
    assert result["truncated"] is True
    assert result["next_offset"] == 3


@pytest.mark.asyncio
async def test_read_artifact_does_not_externalize_ten_kilobyte_content(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    content = "x" * 10_000
    (root / "weather.txt").write_text(content, encoding="utf-8")
    registry = UnifiedRegistry([NativeToolProvider({"artifacts": root})])

    result = json.loads(
        await registry.execute(
            "local__read_artifact",
            {"ref": "artifact://artifacts/weather.txt", "max_chars": 12_000},
        )
    )

    assert result["ok"] is True
    assert result["data"]["content"] == content
    assert result["meta"]["result_chars"] > 8_000
    assert "truncated" not in result["meta"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ref",
    [
        "../../secret.txt",
        "artifact://artifacts/../secret.txt",
        "artifact://artifacts/%2e%2e/secret.txt",
        "artifact://artifacts/..\\secret.txt",
    ],
)
async def test_read_artifact_rejects_path_traversal(ref, tmp_path):
    with pytest.raises(ValueError):
        await read_artifact(ref, artifacts=Path(tmp_path))
