"""Deterministic completeness checks for detailed itinerary delivery."""

from __future__ import annotations

import re
from typing import Any

from agent.itinerary.time_slots import parse_time_range
from agent.schemas import Itinerary, TransportItem

ANSWER_MIN_CHARS = 240
ANSWER_MAX_CHARS = 5_000
COMPLETION_MAX_CHARS = 500
ANSWER_SECTIONS = ("概览", "交通方案", "逐日安排", "提醒与未确认项")
_RAIL_BUDGET_EXCLUDED_NOTE = (
    "铁路车次、票价或时刻缺少日期、方向及席别的精确证据；预算不计入未核验车票。"
)
_CURRENT_RAIL_BUDGET_EXCLUDED_NOTE = (
    "铁路车次、票价或时刻缺少日期、方向及席别的精确证据；"
    "铁路费用仅为待确认估算，不代表已核验票价。"
)
RAIL_BUDGET_EXCLUDED_NOTES = (
    _RAIL_BUDGET_EXCLUDED_NOTE,
    _CURRENT_RAIL_BUDGET_EXCLUDED_NOTE,
)


_EXPERIENCE_NOTE_TEMPLATES = (
    r"第\d+天缺少午餐时段；预留就近用餐，不编造餐厅或价格。",
    r"第\d+天尚未落实用户要求的午间休息。",
    r"第\d+天有可用白天时段，但没有游览安排；应补排或向用户确认休息交通日。",
    r".+仅安排\d+分钟，建议预留至少60分钟；这是体验建议，不是官方最短游览时长。",
    r".+安排\d+分钟，可考虑把未锁定的部分时间分给游览；保留实际休息需求。",
    r".+前有\d+分钟未说明的空档；有接驳证据才能缩短，否则说明用途或补查路线。",
    r"可选地点.+尚未定位，可暂不安排并重新核验相邻接驳；用户点名地点保留。",
    r".+与第\d+天重复，可在两天间重新分配现有景点。",
    r".+中的地点与第\d+天已有安排重复或连续访问；可确认复访或分时体验意图，保留组合中的独有地点。",
    r"第\d+天仅\d+个景点，低于用户推荐\d+个；优先重新分配。",
    r"第\d+天安排\d+个独立景点，超过每日推荐上限\d+个；保留点名及固定安排，建议确认节奏和取舍。",
    r"第\d+天重复安排午餐，应合并并优化餐休时段。",
    r"第\d+天从车站重新开始，但未见当日抵达班次；请检查与前一晚住宿的衔接。",
    r".+安排在08:00前，需核对开放时间，或调整尚未固定的游览次序；不能凭空断言已开门。",
)

def is_system_experience_note(note: str) -> bool:
    """Recognize only complete generated templates, preserving unknown legacy notes."""
    prefix = "行程体验待优化："
    return note.startswith(prefix) and any(re.fullmatch(pattern, note[len(prefix):]) for pattern in _EXPERIENCE_NOTE_TEMPLATES)


def detail_issues(
    itinerary: Itinerary, *, require_answer_structure: bool = True,
    messages: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Return stable quality issues without inventing missing travel facts."""

    if not itinerary.days:
        return []

    # 提交阶段的 answer 只是中间产物：最终 answer 由 render_itinerary_answer
    # 统一重写，因此不应对模型的草稿篇幅与分节提最终要求。否则模型必须猜中
    # 一套随后会被覆盖的格式，猜不中就被反复拒绝。
    issues = _answer_issues(itinerary.answer) if require_answer_structure else []
    rail_budget_excluded = any(
        note.startswith(RAIL_BUDGET_EXCLUDED_NOTES)
        for note in itinerary.unconfirmed
    )
    if (
        len(itinerary.days) > 1
        and itinerary.budget_estimate is None
        and not rail_budget_excluded
    ):
        issues.append("detail_incomplete: budget_estimate 缺少按本次同行人数计算的参考开销")
    elif len(itinerary.days) > 1 and itinerary.budget_estimate is not None and not itinerary.budget_estimate.breakdown:
        issues.append("detail_incomplete: budget_estimate 缺少分项估算")
    for index, transport in enumerate(itinerary.transport):
        issues.extend(_transport_issues(transport, index))
    issues.extend(_origin_coverage_issues(itinerary, messages))

    for day_index, day in enumerate(itinerary.days):
        for item_index, item in enumerate(day.items):
            path = f"days[{day_index}].items[{item_index}]"
            if not _has_time_range(item.time_slot):
                issues.append(f"detail_incomplete: {path} 缺少明确起止时间")
            if item.duration_min is None or item.duration_min <= 0:
                issues.append(f"detail_incomplete: {path} 缺少正数停留时长")
            if not (item.tips or "").strip():
                issues.append(f"detail_incomplete: {path} 缺少执行建议或衔接说明")
    return issues


def _answer_issues(answer: str) -> list[str]:
    issues: list[str] = []
    text = answer.strip()
    if text.startswith(("行程已完成：", "行程已生成：", "行程草稿未通过核验：")) and "行程详情" in text:
        if len(text) > COMPLETION_MAX_CHARS:
            issues.append(f"detail_incomplete: 简短完成摘要超过 {COMPLETION_MAX_CHARS} 字")
        return issues
    if len(text) < ANSWER_MIN_CHARS:
        issues.append(
            f"detail_incomplete: answer 少于 {ANSWER_MIN_CHARS} 字符，信息过于简略"
        )
    if len(text) > ANSWER_MAX_CHARS:
        issues.append(
            f"detail_incomplete: answer 超过 {ANSWER_MAX_CHARS} 字符上限"
        )
    positions = [text.find(section) for section in ANSWER_SECTIONS]
    if any(position < 0 for position in positions) or positions != sorted(positions):
        issues.append("detail_incomplete: answer 缺少按序排列的四节结构")
    return issues


def _transport_issues(transport: TransportItem, index: int) -> list[str]:
    from agent.itinerary.schedule import _is_rail_mode

    path = f"transport[{index}]"
    issues: list[str] = []
    if transport.status == "self_arranged":
        if not _has_time_range(transport.departure_window or ""):
            issues.append(f"detail_incomplete: {path} 自行衔接缺少可用时间窗口")
        return issues
    if (transport.status == "pending" and transport.mode in {"self_arranged", "driving"}
            and transport.from_name.strip() and transport.to_name.strip()
            and transport.source.kind in {"knowledge", "inference"} and not transport.source.evidence_id
            and not transport.route_steps and not transport.alternatives
            and all(value is None for value in (transport.duration_min, transport.distance_km,
                                                transport.fare_cny, transport.route_geometry))):
        return issues
    is_rail = _is_rail_mode(transport.mode)
    is_flight = "flight" in transport.mode.lower() or "航班" in transport.mode or "飞机" in transport.mode
    intercity_pending = (is_rail or is_flight) and transport.source.kind != "tool"
    for field, value in (
        ("mode", transport.mode),
        ("from_name", transport.from_name),
        ("to_name", transport.to_name),
        ("summary", transport.summary),
    ):
        if not value.strip():
            issues.append(f"detail_incomplete: {path}.{field} 不能为空")
    if not intercity_pending and not (transport.departure_window or "").strip():
        issues.append(f"detail_incomplete: {path} 缺少建议出发时间")
    if not is_rail and not intercity_pending and not transport.route_steps:
        issues.append(f"detail_incomplete: {path} 缺少主方案分步说明")
    for group_name, steps in (
        ("route_steps", transport.route_steps),
        ("alternatives", transport.alternatives),
    ):
        for step_index, step in enumerate(steps):
            step_path = f"{path}.{group_name}[{step_index}]"
            if not step.mode.strip() or not step.from_name.strip() or not step.to_name.strip():
                issues.append(f"detail_incomplete: {step_path} 缺少方式或上下车点")
            if len(step.instruction.strip()) < 8:
                issues.append(f"detail_incomplete: {step_path} 执行说明过短（不足8字）；请补充简短操作说明，不要添加未经核验的时刻或价格")
    return issues


def _origin_coverage_issues(
    itinerary: Itinerary, messages: list[dict[str, Any]] | None = None,
) -> list[str]:
    origin = (itinerary.request_summary.origin or "").strip()
    if not origin:
        return []
    normalized_origin = _normalize_place(origin)
    city = re.sub(r"^.*?(?:省|自治区)", "", normalized_origin.rsplit("/", 1)[-1]).removesuffix("市")
    normalized_origin = city or normalized_origin
    if any(
        normalized_origin in _normalize_place(item.from_name)
        or _normalize_place(item.from_name) in normalized_origin
        for item in itinerary.transport
        if item.from_name.strip()
    ):
        return []
    if any(
        _verified_city_departure_id(itinerary, item, messages or [])
        for item in itinerary.transport
    ):
        return []
    return ["detail_incomplete: transport 缺少从用户出发地开始的首段交通"]


def _verified_city_departure_id(
    itinerary: Itinerary, leg: TransportItem, messages: list[dict[str, Any]],
) -> str | None:
    from agent.itinerary.evidence import (
        _bind_rail_candidate,
        _rail_fact_evidence_id,
        _rail_station_key,
    )
    from agent.itinerary.rail_preparation import _rail_claimed_seat

    request = itinerary.request_summary
    if not (request.origin and request.destination and request.start_date
            and leg.source.kind == "tool" and leg.source.tool == "rail__get-tickets"):
        return None
    trial = leg.model_copy(deep=True)
    if not _bind_rail_candidate(
        trial, messages, request.start_date, _rail_claimed_seat(leg),
        request.origin, request.destination, travelers=request.travelers,
    ):
        return None
    if (leg.source.evidence_id not in (None, trial.source.evidence_id)
            or _rail_station_key(leg.from_name) != _rail_station_key(trial.from_name)
            or _rail_station_key(leg.to_name) != _rail_station_key(trial.to_name)):
        return None
    return _rail_fact_evidence_id(
        trial, messages, trial.source.evidence_id, request.start_date,
        request.origin, request.destination,
    )


def _normalize_place(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def _has_time_range(value: str) -> bool:
    return parse_time_range(value) is not None
