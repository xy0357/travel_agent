"""本地最终答案提交工具。"""

from copy import deepcopy
from typing import Any

from agent.itinerary.validation import check_itinerary
from agent.schemas import Itinerary
from agent.tools_local.base import native_tool


def _to_strict_schema(model: type[Itinerary]) -> dict[str, Any]:
    """把 Pydantic Schema 转成 function calling 可用的无引用严格 Schema。"""

    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})
    for field in (
        "answer",
        "map_places",
        "map_pending",
        "place_coverage",
        "travel_quotes",
        "transport_coverage",
        "walking_coverage",
        "advisories",
        "hotel_search",
        "attraction_rules",
        "rail_revalidation",
        "inspiration_refs",
    ):
        schema.get("properties", {}).pop(field, None)
    definitions.get("DayItem", {}).get("properties", {}).pop("place_ids", None)
    definitions.get("RequestSummary", {}).get("properties", {}).pop("room_count", None)
    definitions.get("BudgetLine", {}).get("properties", {}).pop("id", None)
    definitions.get("BudgetEstimate", {}).get("properties", {}).pop("unpriced_count", None)
    definitions.get("Source", {}).get("properties", {}).pop("evidence_id", None)
    for field in (
        "coordinate_system",
        "day_index",
        "fare_cny",
        "leg_id",
        "from_place_id",
        "to_place_id",
        "route_geometry",
    ):
        definitions.get("TransportItem", {}).get("properties", {}).pop(field, None)

    def resolve(node: Any, *, properties_map: bool = False) -> Any:
        if isinstance(node, list):
            return [resolve(item) for item in node]
        if not isinstance(node, dict):
            return node

        if "$ref" in node:
            reference = str(node["$ref"]).rsplit("/", maxsplit=1)[-1]
            resolved = deepcopy(definitions.get(reference, {}))
            resolved.update({key: value for key, value in node.items() if key != "$ref"})
            return resolve(resolved)

        variants = node.pop("anyOf", None)
        if isinstance(variants, list):
            nullable = any(item == {"type": "null"} for item in variants)
            non_null = [item for item in variants if item != {"type": "null"}]
            if len(non_null) == 1:
                resolved = resolve(non_null[0])
                if nullable and isinstance(resolved, dict):
                    value_type = resolved.get("type")
                    if isinstance(value_type, str):
                        resolved["type"] = [value_type, "null"]
                resolved.update(node)
                node = resolved

        if not properties_map:
            for key in ("title", "examples", "minLength", "maxLength"):
                node.pop(key, None)
        for key, value in list(node.items()):
            node[key] = resolve(value, properties_map=key == "properties")
        if node.get("type") == "object" or "properties" in node:
            node["additionalProperties"] = False
            node["required"] = list((node.get("properties") or {}).keys())
        return node

    strict_schema = resolve(schema)
    strict_schema.pop("title", None)
    day_item = (
        strict_schema.get("properties", {})
        .get("days", {})
        .get("items", {})
        .get("properties", {})
        .get("items", {})
        .get("items", {})
    )
    item_properties = day_item.get("properties", {})
    item_properties.get("time_slot", {}).update({
        "type": "string",
        "pattern": r"^(?:[01]\d|2[0-3]):[0-5]\d-(?:[01]\d|2[0-3]):[0-5]\d$",
    })
    item_properties.get("duration_min", {}).update({
        "type": "integer",
        "minimum": 1,
    })
    item_properties.get("time_slot", {}).pop("default", None)
    item_properties.get("duration_min", {}).pop("default", None)
    return strict_schema


ITINERARY_SCHEMA = _to_strict_schema(Itinerary)


@native_tool(
    name = "submit_answer",
    description=(
        "提交最终旅行方案。当信息收集完成时必须调用本工具，不要用普通文本回答。"
        "未确认信息必须如实写入 unconfirmed；每条事实必须"
        "填写 source，工具结果为 tool、常识为 knowledge、推断为 inference。"
        "小红书笔记只能作为游览灵感；模型安排的活动时段与停留时长必须标为 inference，清空 source.tool 和 source.evidence_id。"
        "每天每个 items 条目必须填写 title；title 是活动名称，kind 只填写活动类型，不能互相替代。"
        "用户明确点名的景点要逐个保留，不得用附近地点替换；每项活动 title 只写一个具体地点，不用斜线并列地点冒充一个已选点位。"
        "除非用户明确要求复访，跨日不要重复相同景点；若同一地点安排不同体验，在 title 写明区别。"
        "每天活动必须填写 HH:MM-HH:MM 起止时间、正整数停留分钟数和执行建议；"
        "days.items 与 transport 必须直接传 JSON 对象数组，不能再次编码成字符串。"
        "fixed_time 只有在用户明确要求保留该时段，或已核验的预约/班次确实占用该时段时才为 true；"
        "开园时间、接驳估算、攻略建议和模型生成的计划时间都不是固定时段，必须保持 false。"
        "已核验或待核验的主要交通段填写建议出发时间、带独立 source 的主路线步骤；"
        "备选步骤可选，主方案可行即可提交，没有可靠备选时 alternatives 填[]；"
        "status=self_arranged是本地自行安排的例外：route_steps和alternatives必须都为[]，"
        "duration_min、distance_km和fare_cny为null，只给起终点、可用窗口及recommended_mode建议；无窗口时status=pending。"
        "步骤需写清方式、上下车点、换乘/步行方法；每条备选 instruction 至少8个字符。线路、票价或耗时未核验时填 null 并写入 unconfirmed，"
        "不得为了完整而猜测。"
        "铁路段（mode=rail）的 summary 必须写明具体车次号与发到时刻（例如「G3091次，06:38-06:53」），"
        "并保留出发站、到达站与日期；只写「二等座约61元/人」这类不含车次的描述无法与查询结果绑定，"
        "会被判为未核验铁路，请在提交前补上车次。"
        "市内接驳段（mode=walking/transit）只有在本轮 data__amap_route 结果里确实包含该起终点的路线时，"
        "才能把 source 标为 tool；查询失败、延后或结果里没有这条路线时，必须标为 inference，"
        "把耗时与费用写进 unconfirmed。标了 tool 却与查询结果对不上，会被判为无依据声明。"
        "地点工具只"
        "返回名称或坐标时，活动内容、集合、出发、寄存、排队、游览时长和建议不能标为 tool，"
        "应标为 inference 或 knowledge。工具失败、超时或"
        "结果无法读取时，未能核验的占位信息不能标为 tool，source.tool 必须为空。"
    ),
    parameters=ITINERARY_SCHEMA,
    category="control",
    # The accepted itinerary is the terminal structured result consumed by
    # the orchestrator; externalizing it would hide the JSON from callers.
    max_result_chars=50_000,
)
async def submit_answer(**kwargs: Any) -> dict[str, Any]:
    from agent.itinerary.budget_provenance import calculate_planning_subtotals
    from agent.itinerary.rendering import coerce_types, submission_defaults
    from agent.itinerary.repairs import (
        build_request_text,
        normalize_requested_ambiguous_entrance,
        normalize_self_arranged_payload,
        split_requested_multi_place_activities,
    )
    from agent.itinerary.validation import (
        active_itinerary_repair,
        apply_safe_day_limit_repairs,
        demote_location_only_activity_sources,
        move_accommodation_to_unconfirmed,
        normalize_submission_times,
    )
    from agent.planning.requests import active_request_query

    kwargs = coerce_types(kwargs)
    summary = kwargs.get("request_summary")
    preferences = (summary.get("preferences") or []) if isinstance(summary, dict) else []
    request_text = active_request_query.get() or build_request_text(preferences)
    kwargs = submission_defaults(kwargs, request_text=request_text)
    kwargs.pop("inspiration_refs", None)
    kwargs.pop("place_coverage", None)
    repair_enabled = active_itinerary_repair.get()
    # 先降级"地点工具≠日程证据"，再拆分；否则 source.kind == "tool" 的活动
    # 会被拆分逻辑当作已核验而跳过。
    normalized = demote_location_only_activity_sources(kwargs)
    normalized = move_accommodation_to_unconfirmed(normalized)
    normalized = normalize_submission_times(normalized)
    if repair_enabled:
        normalized = normalize_requested_ambiguous_entrance(normalized, request_text=request_text)
        normalized = split_requested_multi_place_activities(normalized, request_text=request_text)
    normalized = normalize_self_arranged_payload(normalized)
    if repair_enabled:
        normalized = apply_safe_day_limit_repairs(normalized, request_text=request_text)
    from pydantic import ValidationError

    from agent.itinerary.routes import discard_placeholder_transfers
    from agent.itinerary.validation import (
        active_validation_messages,
        normalize_planned_times,
    )

    evidence = active_validation_messages.get()
    try:
        candidate = Itinerary.model_validate(normalized)
    except ValidationError:
        pass
    else:
        if discard_placeholder_transfers(candidate, evidence or []):
            normalized = candidate.model_dump(mode="json")
        timing_check = check_itinerary(normalized, require_answer_structure=False)
        if repair_enabled and any(error.get("code") == "time_overlap" for error in timing_check.get("field_errors", [])):
            normalized = normalize_planned_times(normalized, fit_verified=True)

    try:
        candidate = Itinerary.model_validate(normalized)
    except ValidationError:
        pass  # Preserve exact schema feedback for malformed drafts.
    else:
        budget_messages = [*(evidence or []), {"role": "user", "content": request_text}]
        calculated = calculate_planning_subtotals(candidate, budget_messages)
        if evidence:
            from agent.itinerary.budget_provenance import (
                _demote_conflicting_planning_formulas,
                _explain_budget_sources,
            )
            from agent.itinerary.rail_preparation import (
                _prepare_rail_facts,
                _reconcile_roundtrip_rail_budget,
            )

            _prepare_rail_facts(candidate, evidence)
            if _reconcile_roundtrip_rail_budget(candidate, evidence):
                _explain_budget_sources(candidate, evidence)
            else:
                _demote_conflicting_planning_formulas(candidate, evidence)
        if calculated or evidence:
            normalized = candidate.model_dump(mode="json")
    # answer 的篇幅与四节结构会在最终输出时由系统统一渲染，
    # 这里不对中间草稿提要求，避免模型为了猜格式反复被拒。
    # 注意：最终判定不传 query——每日景点数等需求项按设计推迟到最终校验，
    # 提交阶段提前检查会让中间草稿被反复拒绝。
    probe = check_itinerary(
        normalized, query=request_text, require_answer_structure=False, require_experience=True
    )
    missing_places = [
        error
        for error in (probe.get("field_errors") or [])
        if error.get("code") == "requested_place_missing"
    ]
    if repair_enabled and missing_places:
        # 用户点名的地点被漏排时，系统先插一条"待核验占位"再判定：模型在这一点
        # 上反复改不动，直接拒绝只会把整轮拖进 REPAIR_LIMIT。占位没有坐标、
        # 标为 inference，并如实写进 unconfirmed。
        from copy import deepcopy

        from agent.itinerary.repairs import _insert_requested_place_placeholder

        patched = deepcopy(normalized)
        _insert_requested_place_placeholder(patched, missing_places)
        normalized = patched
    result = check_itinerary(normalized, require_answer_structure=False)
    if not result["valid"]:
        return {"accepted": False, "issues": result["issues"][:20], "field_errors": result.get("field_errors", []),
                "itinerary": result.get("itinerary", normalized)}
    itinerary = result["itinerary"]
    if not str(itinerary.get("answer") or "").strip():
        # 提交阶段不再要求模型写长文，但对外必须给出可读摘要：由系统统一渲染，
        # 否则用户会拿到一个空解答。
        from agent.itinerary.rendering import render_itinerary_answer

        itinerary["answer"] = render_itinerary_answer(itinerary)
    return {"accepted": True, "itinerary": itinerary}


@native_tool(
    name="revise_answer",
    description=("修改本次运行已保存的 candidate_id 并重新提交。只发送失败字段的 changes，path 使用 JSON Pointer，"
                 "例如 /transport/0/departure_window。每个 JSON Pointer 在 changes 中只能有一个最终条目；"
                 "同一交通对象的多字段改动应合并为一个完整对象 value，并保留其他字段。不同对象按 fields/context 中的索引分别修改。"
                 "value 填修正后的 JSON 值。changes 必须非空；空 changes 会被拒绝，请提交至少一项有实际变化的修改。仍执行完整校验。"),
    parameters={
        "type": "object",
        "properties": {
            "candidate_id": {"type": "string"},
            "changes": {"type": "array", "minItems": 1, "maxItems": 20,
                        "description": "必须非空；每个 JSON Pointer 路径最多一个最终修改条目。",
                        "items": {"type": "object", "properties": {
                "path": {"type": "string", "description": "本次修正中唯一的 JSON Pointer 路径。"}, "value": {},
            }, "required": ["path", "value"], "additionalProperties": False}},
        },
        "required": ["candidate_id", "changes"], "additionalProperties": False,
    },
    category="control", max_result_chars=50_000,
)
async def revise_answer(candidate_id: str, changes: list[dict[str, Any]]) -> dict[str, Any]:
    return {"accepted": False, "issues": ["candidate_id 仅在创建草稿的当前运行中有效。"]}
