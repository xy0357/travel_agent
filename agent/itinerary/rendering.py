"""本地行程规范化与简短结果文案。"""

import json
import math
import re
from copy import deepcopy
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from pydantic import ValidationError

from agent.itinerary.quality import COMPLETION_MAX_CHARS
from agent.itinerary.routes import _is_local_route_source
from agent.itinerary.validation import (
    active_itinerary_repair,
    fit_flexible_arrival,
    is_overnight_stay,
    normalize_day_date_labels,
    normalize_planned_times,
)
from agent.schemas import Itinerary


def submission_defaults(payload: dict[str, Any], *, request_text: str = "") -> dict[str, Any]:
    """Fill system-owned defaults before schema and evidence validation."""
    from agent.planning.intent import parse_intent, requested_day_dates

    result = (
        normalize_day_date_labels(payload, expected_dates=requested_day_dates(parse_intent(request_text)))
        if request_text else deepcopy(payload)
    )
    result.setdefault("answer", "")
    for name, field in Itinerary.model_fields.items():
        if name not in result and field.default_factory is list:
            result[name] = []
    budget = result.get("budget_estimate")
    lines = budget.get("breakdown") if isinstance(budget, dict) else None
    if isinstance(lines, list) and lines and all(
        isinstance(line, dict) and type(line.get("amount_cny")) in {int, float}
        and math.isfinite(line["amount_cny"]) and line["amount_cny"] >= 0 for line in lines
    ):
        total = float(
            sum((Decimal(str(line["amount_cny"])) for line in lines), Decimal(0)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
        )
        if budget.get("total_cny") != total:
            budget["total_cny"] = total
            if isinstance(result.get("unconfirmed"), list):
                note = "预算合计已按现有分项重新相加；各项金额及核验、估算来源保持原样。"
                if note not in result["unconfirmed"]:
                    result["unconfirmed"].append(note)
    return result


def prepare_local_itinerary(payload: dict[str, Any]) -> dict[str, Any]:
    """Calculate planned time and preserve overnight advice outside day activities."""
    if not active_itinerary_repair.get():
        return coerce_types(payload)
    try:
        Itinerary.model_validate({"answer": "", **payload})
    except ValidationError:
        return coerce_types(payload)
    result = normalize_planned_times(payload, fit_verified=True)
    if not result.get("days") or not isinstance(result.get("request_summary"), dict):
        return result
    notes = result.setdefault("unconfirmed", [])
    estimate = result.get("budget_estimate") or {}
    amounts = [
        item.get("amount_cny")
        for item in estimate.get("breakdown", [])
        if isinstance(item, dict)
    ]
    if amounts and all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
        for value in amounts
    ):
        total = round(sum(amounts), 2)
        if estimate.get("total_cny") != total:
            estimate["total_cny"] = total
            notes.append(
                "费用总额已按分项重新相加；单价的核验或估算状态保持原样，超预算时仍需调整方案。"
            )
    summary = result["request_summary"]
    start = summary.get("start_date")
    try:
        first_day = date.fromisoformat(start) if isinstance(start, str) else None
    except ValueError:
        first_day = None
    if first_day and not summary.get("end_date"):
        summary["end_date"] = (
            first_day + timedelta(days=len(result["days"]) - 1)
        ).isoformat()
    for index, day in enumerate(result["days"]):
        if not first_day:
            day["date"] = f"第{index + 1}天"
        retained = []
        for item in day.get("items") or []:
            if is_overnight_stay(item):
                note = f"住宿建议（{day['date']}）：{item.get('title', '住宿')}；{item.get('tips') or '住宿地点和价格仍需确认'}"
                if note not in notes:
                    notes.append(note)
            else:
                retained.append(item)
        day["items"] = retained
    result = fit_flexible_arrival(result)
    try:
        result = Itinerary.model_validate(result).model_dump(mode="json")
    except ValidationError:
        pass  # Keep invalid fields visible to the shared validator and repair loop.
    result["answer"] = render_itinerary_answer(result)
    return result


def render_itinerary_answer(payload: dict[str, Any]) -> str:
    """Render a compact completion note; structured details live in the itinerary."""
    summary = payload.get("request_summary") or {}
    days = payload.get("days") or []
    people = (
        f"{summary['travelers']}人"
        if summary.get("travelers") is not None
        else "人数待确认"
    )
    dates = (
        f"{summary['start_date']}—{summary.get('end_date') or '返程日期待确认'}"
        if summary.get("start_date")
        else "日期未定"
    )
    destination = summary.get("destination") or "目的地待确认"
    transport = payload.get("transport") or []
    verified_legs = sum(
        (leg.get("source") or {}).get("kind") == "tool" for leg in transport
    )
    mapped_items = len(payload.get("map_places") or []) or sum(
        isinstance(item.get("geo"), dict)
        for day in days
        for item in day.get("items", []) or []
    )
    mapped_routes = sum(
        bool(leg.get("route_geometry"))
        and (leg.get("source") or {}).get("kind") == "tool"
        for leg in transport
    )
    local_routes = sum(
        (leg.get("source") or {}).get("kind") == "tool"
        and _is_local_route_source((leg.get("source") or {}).get("tool"))
        for leg in transport
    )
    weather_days = sum(
        isinstance(day.get("weather"), dict)
        and (day["weather"].get("source") or {}).get("kind") == "tool"
        for day in days
    )
    map_ready = mapped_items > 0 or mapped_routes > 0
    coverage = payload.get("transport_coverage") or []
    manual_count = sum(isinstance(a, dict) and a.get("code") == "local_transfer_manual_arrangement"
                       and a.get("managed_by") == "manual_transfer_fallback" for a in payload.get("advisories") or [])
    route_ready = len(days) <= 1 or local_routes > 0
    if coverage:
        route_ready = all(
            leg.get("status") in {"verified", "not_required", "self_arranged"}
            for leg in coverage
        )
    state = (
        "行程已完成"
        if map_ready and route_ready and not payload.get("unconfirmed")
        else "行程已生成"
    )
    lines = [f"{state}：{destination} · {len(days)}天 · {people} · {dates}。"]
    if manual_count:
        lines.append(f"{manual_count}段本地接驳请自行安排，起终点和到达要求见交通详情，路线仍待核验。")
    not_required = sum(leg.get("status") == "not_required" for leg in coverage)
    required_coverage = [leg for leg in coverage if leg.get("status") != "not_required"]
    if required_coverage:
        verified = sum(leg.get("status") == "verified" for leg in required_coverage)
        arranged = sum(leg.get("status") == "self_arranged" for leg in required_coverage)
        pending = len(required_coverage) - verified - arranged
        suffix = f"另有{not_required}段无需单独路线查询。" if not_required else ""
        lines.append(f"交通已核验 {verified}/{len(required_coverage)} 段。"
                     + (f"自行衔接 {arranged} 段，时间窗口见交通详情。" if arranged else "")
                     + ("其余请查看待补全清单。" if pending else "") + suffix)
    elif not_required:
        lines.append(f"交通{not_required}段无需单独路线查询。")
    elif transport:
        lines.append(
            f"交通已核验 {verified_legs}/{len(transport)} 段。"
            if verified_legs < len(transport)
            else f"交通已核验 {verified_legs} 段。"
        )
    if days:
        if mapped_items >= 2:
            lines.append(f"地图已定位 {mapped_items} 个行程点。")
        elif mapped_items == 1:
            lines.append("地图已定位 1 个行程点，尚不足以展示景点间路线。")
        elif mapped_routes:
            lines.append(f"地图已加载 {mapped_routes} 条已核验路线。")
        else:
            lines.append("地图暂不可用：景点坐标尚未核验。")
        if len(days) > 1 and not local_routes:
            lines.append("景点接驳和市内路线尚未核验。")
    if days:
        lines.append(
            f"天气已核验 {weather_days}/{len(days)} 天。"
            if weather_days
            else "天气尚未核验。"
        )
    estimate = payload.get("budget_estimate")
    if isinstance(estimate, dict):
        partial = any(isinstance(line, dict) and line.get("amount_cny") is None for line in estimate.get("breakdown") or [])
        lines.append(f"{'已知部分预算' if partial else '参考预算'} ¥{estimate.get('total_cny')}（逐项来源见预算详情）。")
    else:
        lines.append("预算尚未完整估算。")
    walking_notes = []
    for coverage in payload.get("walking_coverage") or []:
        if not isinstance(coverage, dict):
            continue
        known, limit = coverage.get("known_distance_m"), coverage.get("limit_m")
        if not isinstance(known, (int, float)) or not isinstance(limit, (int, float)):
            continue
        missing = len(coverage.get("missing_segment_ids") or [])
        prefix = "步行上限已超出：" if known > limit else "步行上限待核验：" if missing else "步行已核验："
        note = f"{prefix}{coverage.get('date')}已知{known / 1000:g}公里/每日建议{limit / 1000:g}公里"
        if known > limit:
            note += f"，至少超出{(known - limit) / 1000:g}公里"
        if missing:
            note += f"，{missing}段待核验"
        walking_notes.append(note + "。")
    ledger_available = bool(walking_notes)
    walking_notes = walking_notes or [
        note for note in payload.get("unconfirmed") or []
        if isinstance(note, str) and note.startswith(("步行上限已超出：", "步行上限待核验："))
    ]
    priority_unconfirmed = [
        note for note in payload.get("unconfirmed") or []
        if isinstance(note, str) and note.startswith(("席别说明：", "原返程车次", "原去程车次"))
    ]
    notes = [*list(walking_notes), *priority_unconfirmed]
    notes.extend(
        str(item["message"]) for item in payload.get("advisories") or []
        if isinstance(item, dict) and item.get("message")
        and item.get("code") not in {"budget_line_provenance", "budget_exceeded", "budget_provenance_incomplete"}
    )
    budget_notes = []
    for advisory in payload.get("advisories") or []:
        if not isinstance(advisory, dict):
            continue
        if advisory.get("code") == "budget_line_provenance":
            amount = advisory.get("amount_cny")
            amount = f"{amount:g}" if isinstance(amount, (int, float)) else "待确认"
            status = advisory.get("status")
            explanation = "用途未说明" if status == "unknown" else "用户提供，未核验报价" if status == "user_provided" else "规划估算"
            if status == "verified":
                rail_source = any(isinstance(s, dict) and s.get("tool") == "rail__get-tickets"
                                  for s in advisory.get("sources") or [])
                explanation = "本轮铁路查询；" if rail_source else "本轮报价；"
                explanation += str(advisory.get("calculation") or "")
            budget_notes.append(f"{advisory.get('item')}¥{amount}（{explanation}）")
        elif advisory.get("code") == "budget_exceeded":
            expected = advisory.get("expected", advisory.get("recommended_max"))
            excess = advisory.get("excess")
            if isinstance(expected, (int, float)) and isinstance(excess, (int, float)):
                budget_notes.insert(0, f"预算上限¥{expected:g}，超出¥{excess:g}")
            elif advisory.get("message"):
                budget_notes.insert(0, str(advisory["message"]))
    budget_text = "；".join(budget_notes) + ("。" if budget_notes else "")
    details = (
        "打开「行程详情」查看地图、每日安排、交通、费用和来源。"
        if mapped_items
        else "打开「行程详情」查看每日安排、交通、费用和来源；地图点位待核验。"
    )
    questions = [q for q in payload.get("follow_up_questions") or []
                 if isinstance(q, str) and (q.startswith("请补充") and "住宿地址" in q
                                           or q.startswith("第") and "天尚未安排游览" in q)]
    details += "".join(q[:90] for q in questions[:2])
    summary_text = "".join(lines)
    expanded_notes = budget_text + "".join(notes)
    if len(summary_text) + len(expanded_notes) + len(details) > COMPLETION_MAX_CHARS:
        max_budget_len = max(0, COMPLETION_MAX_CHARS - len(details) - 40)
        if len(budget_text) > max_budget_len > 1:
            budget_text = budget_text[: max_budget_len - 1] + "…"
        elif max_budget_len <= 1:
            budget_text = ""
        # 用户点名的步行、预算差额以及席别/改签限制说明必须直接披露。
        base_critical = walking_notes if ledger_available else [
            note for note in notes if note.startswith("步行上限已超出：")
        ] or [note for note in notes if note.startswith("步行上限待核验：")]
        critical = [*base_critical, *priority_unconfirmed]
        if critical:
            budget = min(200, max(0, COMPLETION_MAX_CHARS - len(budget_text) - len(details) - 60))
            kept = "".join(critical) if (ledger_available or not base_critical) else critical[0]
            if len(kept) > budget > 1:
                kept = kept[: max(0, budget - 1)] + "…"
            shown_count = len(critical) if (ledger_available or not base_critical) else 1
            remaining = max(0, len(notes) - shown_count)
            expanded_notes = budget_text + kept + (
                f"另有 {remaining} 项安排提示，详见行程详情。" if remaining else ""
            )
        else:
            expanded_notes = budget_text + (
                f"另有 {len(notes)} 项安排提示，详见行程详情。" if notes else ""
            )
    available = COMPLETION_MAX_CHARS - len(expanded_notes) - len(details)
    if len(summary_text) > available:
        summary_text = summary_text[: available - 1] + "…" if available > 1 else ""
    return summary_text + expanded_notes + details


_DATE_FIELDS = frozenset({"date", "start_date", "end_date", "travel_date", "return_date"})
_CEIL_MINUTE_FIELDS = frozenset({"duration_min", "walk_min"})
_SCALAR_NUMERIC_FIELDS = frozenset({
    "duration_min",
    "walk_min",
    "distance_km",
    "fare_cny",
    "amount_cny",
    "unit_price_cny",
    "quantity",
    "total_cny",
    "unpriced_count",
    "temp_min",
    "temp_max",
    "lng",
    "lat",
    "travelers",
    "budget_cny",
    "room_count",
    "day_index",
    "day_indexes",
    "confidence",
    "amount",
    "minimum",
    "maximum",
    "distance_m",
    "limit_m",
    "known_distance_m",
    "route_index",
})


def _build_schema_metadata() -> tuple[
    dict[str, type[Any]],
    dict[str, Any],
    frozenset[str],
    frozenset[str],
]:
    import types
    from typing import Literal, Union, get_args, get_origin

    from pydantic import BaseModel

    models: dict[str, type[BaseModel]] = {}
    queue: list[type[BaseModel]] = [Itinerary]
    while queue:
        model_cls = queue.pop()
        if model_cls.__name__ in models:
            continue
        models[model_cls.__name__] = model_cls
        for field in model_cls.model_fields.values():
            stack = [field.annotation]
            while stack:
                ann = stack.pop()
                if ann is None:
                    continue
                if isinstance(ann, type) and issubclass(ann, BaseModel):
                    if ann.__name__ not in models:
                        queue.append(ann)
                    continue
                stack.extend(get_args(ann))

    submodel_candidates: dict[str, set[type[BaseModel]]] = {}
    list_elem_candidates: dict[str, list[Any]] = {}
    str_fields: set[str] = set()
    structured_fields: set[str] = set()

    def _classify_ann(ann: Any) -> tuple[bool, bool, type[BaseModel] | None, Any | None]:
        """Return (is_str, is_structured, single_submodel, list_elem_ann)."""
        if ann is None:
            return False, False, None, None
        origin = get_origin(ann)
        if origin is Union or origin is types.UnionType:
            parts = [arg for arg in get_args(ann) if arg is not type(None)]
            is_str = False
            is_struct = False
            submodels: list[type[BaseModel]] = []
            list_elems: list[Any] = []
            for part in parts:
                p_str, p_struct, p_sub, p_elem = _classify_ann(part)
                is_str = is_str or p_str
                is_struct = is_struct or p_struct
                if p_sub is not None:
                    submodels.append(p_sub)
                if p_elem is not None:
                    list_elems.append(p_elem)
            return (
                is_str,
                is_struct,
                submodels[0] if len(submodels) == 1 else None,
                list_elems[0] if len(list_elems) == 1 else None,
            )
        if origin is Literal:
            return True, False, None, None
        if origin is list:
            args = get_args(ann)
            return False, True, None, (args[0] if args else Any)
        if origin is dict or ann is dict:
            return False, True, None, None
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            return False, True, ann, None
        if ann is str:
            return True, False, None, None
        return False, False, None, None

    for model_cls in models.values():
        for name, field in model_cls.model_fields.items():
            is_str, is_struct, submodel, list_elem = _classify_ann(field.annotation)
            if is_str:
                str_fields.add(name)
            if is_struct:
                structured_fields.add(name)
            if submodel is not None:
                submodel_candidates.setdefault(name, set()).add(submodel)
            if list_elem is not None:
                list_elem_candidates.setdefault(name, []).append(list_elem)

    unique_submodels = {
        name: next(iter(candidates))
        for name, candidates in submodel_candidates.items()
        if len(candidates) == 1
    }
    unique_list_elems = {
        name: elems[0]
        for name, elems in list_elem_candidates.items()
        if len({repr(elem) for elem in elems}) == 1
    }
    return (
        unique_submodels,
        unique_list_elems,
        frozenset(str_fields - structured_fields),
        frozenset(structured_fields),
    )


(
    _SUBMODEL_BY_FIELD,
    _LIST_ELEM_BY_FIELD,
    _STR_ONLY_FIELDS,
    _STRUCTURED_FIELDS,
) = _build_schema_metadata()


def coerce_types(raw: dict[str, Any]) -> dict[str, Any]:
    """修复常见的数字字符串和斜杠日期，严格受 Itinerary Schema 白名单约束。"""
    import types
    from typing import Literal, Union, get_args, get_origin

    from pydantic import BaseModel

    def _unwrap_annotation(ann: Any) -> tuple[bool, bool, bool, bool, type[BaseModel] | None, Any | None]:
        """Return (expects_str, expects_int, expects_float, expects_structured, submodel, list_elem)."""
        if ann is None:
            return False, False, False, False, None, None
        origin = get_origin(ann)
        if origin is Union or origin is types.UnionType:
            parts = [arg for arg in get_args(ann) if arg is not type(None)]
            e_str = e_int = e_float = e_struct = False
            submodels: list[type[BaseModel]] = []
            list_elems: list[Any] = []
            for part in parts:
                ps, pi, pf, pst, psub, pelem = _unwrap_annotation(part)
                e_str = e_str or ps
                e_int = e_int or pi
                e_float = e_float or pf
                e_struct = e_struct or pst
                if psub is not None:
                    submodels.append(psub)
                if pelem is not None:
                    list_elems.append(pelem)
            return (
                e_str,
                e_int,
                e_float,
                e_struct,
                submodels[0] if len(submodels) == 1 else None,
                list_elems[0] if len(list_elems) == 1 else None,
            )
        if origin is Literal or ann is str:
            return True, False, False, False, None, None
        if ann is int:
            return False, True, False, False, None, None
        if ann is float:
            return False, False, True, False, None, None
        if origin is list:
            args = get_args(ann)
            return False, False, False, True, None, (args[0] if args else Any)
        if origin is dict or ann is dict:
            return False, False, False, True, None, None
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            return False, False, False, True, ann, None
        return False, False, False, False, None, None

    def _normalize_date(stripped: str, original: str) -> str:
        match = re.fullmatch(r"(\d{4})/(\d{1,2})/(\d{1,2})", stripped)
        if match:
            return f"{match.group(1)}-{int(match.group(2)):02d}-{int(match.group(3)):02d}"
        return original

    def _coerce_numeric_scalar(value: Any, field: str) -> Any:
        if (
            field in _CEIL_MINUTE_FIELDS
            and type(value) in {int, float}
            and math.isfinite(value)
            and value >= 0
        ):
            return math.ceil(value)
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        if re.fullmatch(r"-?\d+", stripped):
            return int(stripped)
        if re.fullmatch(r"-?\d+\.\d+", stripped):
            fval = float(stripped)
            if field in _CEIL_MINUTE_FIELDS and math.isfinite(fval) and fval >= 0:
                return math.ceil(fval)
            return fval
        return value

    def fix(
        value: Any,
        field: str = "",
        ann: Any = None,
        model_cls: type[BaseModel] | None = None,
    ) -> Any:
        expects_str, expects_int, expects_float, expects_structured, submodel, list_elem = (
            _unwrap_annotation(ann)
        )

        if isinstance(value, dict):
            next_model = (
                submodel
                if submodel is not None
                else (None if expects_structured else _SUBMODEL_BY_FIELD.get(field))
            )
            if field == "" and model_cls is not None:
                next_model = model_cls
            out: dict[str, Any] = {}
            for key, item in value.items():
                child_ann = (
                    next_model.model_fields[key].annotation
                    if next_model is not None and key in next_model.model_fields
                    else None
                )
                out[key] = fix(item, key, child_ann, next_model)
            return out

        if isinstance(value, list):
            elem_ann = list_elem if list_elem is not None else _LIST_ELEM_BY_FIELD.get(field)
            return [fix(item, field, elem_ann, None) for item in value]

        if (
            field in _CEIL_MINUTE_FIELDS
            and type(value) in {int, float}
            and math.isfinite(value)
            and value >= 0
        ):
            return math.ceil(value)

        if not isinstance(value, str):
            return value

        stripped = value.strip()

        if ann is not None:
            if expects_str and not expects_structured:
                if field in _DATE_FIELDS:
                    return _normalize_date(stripped, value)
                return value
            if expects_structured:
                if field == "days" and re.fullmatch(r"-?\d+", stripped):
                    return int(stripped)
                if stripped[:1] in {"{", "["}:
                    try:
                        decoded = json.loads(stripped)
                    except ValueError:
                        decoded = None
                    if isinstance(decoded, (dict, list)):
                        return fix(decoded, field, ann, model_cls)
                return value
            if expects_int or expects_float:
                return _coerce_numeric_scalar(value, field)
            return value

        # Flat / partial-dict / untyped-container fallback:
        if field in _STR_ONLY_FIELDS:
            if field in _DATE_FIELDS:
                return _normalize_date(stripped, value)
            return value
        if field in _STRUCTURED_FIELDS:
            if field == "days" and re.fullmatch(r"-?\d+", stripped):
                return int(stripped)
            if stripped[:1] in {"{", "["}:
                try:
                    decoded = json.loads(stripped)
                except ValueError:
                    decoded = None
                if isinstance(decoded, (dict, list)):
                    return fix(decoded, field, None, None)
            return value
        if field in _SCALAR_NUMERIC_FIELDS or (field == "days" and re.fullmatch(r"-?\d+", stripped)):
            return _coerce_numeric_scalar(value, field)
        if field in _DATE_FIELDS:
            return _normalize_date(stripped, value)
        return value

    return fix(raw, "", Itinerary, Itinerary)
