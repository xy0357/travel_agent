"""公开编排入口与兼容接线；主循环见 agent/runtime/loop.py。"""
# ruff: noqa: F401 - preserve historical exports

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import time
import uuid

# Preserve names previously importable from this module.
from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import ValidationError

from agent.config import settings
from agent.errors import BudgetExceededError, MessageSequenceError, validate_messages
from agent.itinerary.disclosures import is_disclosed_issue
from agent.itinerary.repairs import AnswerCandidates, RepairState
from agent.llm.base import AnswerPhase, LLMProvider, LLMResponse
from agent.llm.gateway import BudgetExhausted
from agent.llm.ollama import OllamaOutputError
from agent.maps.enrichment import complete_map_evidence
from agent.memory.consolidate import consolidate
from agent.memory.inject import render_memory_context
from agent.memory.store import MemoryStore
from agent.planning import phase as planning_phase
from agent.planning.binding import (
    _argument_handles,
    _assign_plan_steps,
    _bind_weather_reference_date,
    _capture_server_handles,
    _coverage_key,
    _inject_coverage,
    _normalize_weather_timezone,
    _plan_capability,
    _ready_plan_capabilities,
    _required_travel_research_tools,
    _should_block_submit,
    _skip_routes_for_fallback_geocoding,
    _trace_implicit_dependencies,
    _update_plan_step,
    entry_capability,
)
from agent.planning.generation import (
    enforce_travel_plan_requirements,
    generate_plan,
    render_plan,
)
from agent.planning.intent import is_travel_request, parse_intent
from agent.planning.messages import is_user_request
from agent.planning.models import PlanStep, StepStatus, TaskPlan
from agent.planning.phase import (
    _defer_plan_dates,
    _fill_plan_slots_from_memory,
    _trace_plan_created,
)
from agent.prompting.assembly import assemble
from agent.prompting.compaction import split_recent_tool_turns
from agent.prompting.metrics import ContextReport
from agent.prompting.selection import (
    capabilities_for_plan,
    effective_tool_capability,
    explicitly_requested_tool_names,
    pick_tool_names,
)
from agent.prompting.system import SYSTEM_PROMPT
from agent.runtime import finalization as run_finalizer
from agent.runtime import tools as tool_execution
from agent.runtime.guard import RunGuard

RAIL_REPAIR_GUIDANCE = (
    "只修改 field_errors 指定的 allowed_paths。即使 allowed_paths 收敛到 days[i].items 整数组，"
    "也要按 field_errors 的具体条目路径逐项对应；同日往返按各自 verified_candidate 的 evidence_id 与方向修正，不得交换。"
    "若路径指向 days[i].items[j]，"
    "保持已核验的顶层 transport 不变，修正对应日程项并调整同日活动，使出发前后的时间和地点符合车次方向；"
    "若 field_errors 附有 verified_candidate，它是代码已核验的唯一候选，日程项必须逐字段采用其日期、方向、车站、车次、"
    "席别、票价、发到时刻、历时和 evidence_id。日程项时段及历时照抄候选；标题严格写成‘出发站→到达站’，"
    "不要在标题附加车次或席别；tips列明同一车次、席别和每人票价。"
    "同一趟车的出发与到达两项若对应相同日期、方向、车次和 evidence_id，只保留一条完整列车行程；"
    "原有候车与出站窗口可保留为推断安排，不要各复制一次列车。若附有完整 suggested_changes，可在其基础上修正其他错误。"
    "铁路与日程错误同时存在时，需在一次修订中逐项处理全部 field_errors；如有 verified_candidate，将其日期、时刻和实际历时视作固定约束，"
    "结合 suggested_changes 重排其余可调整活动，并复核时长、重叠与每日720分钟上限。"
    "每个 JSON Pointer 在 changes 中只提交一个最终条目；若 allowed_paths 开放交通对象根路径，同一对象的多字段改动合并为该路径的一个完整对象 value，"
    "若只开放子字段，则每个不同子路径各提交一次。不同交通对象按 fields/context 中各自的零起始索引对应。"
    "冲突重复路径会被拒绝，不得依赖 resolver 自动合并或覆盖。"
    "若某条 field_error 附有 available_candidates，可从中选择一条符合行程时段的候选，并将其日期、方向、车站、车次、席别、票价、"
    "发到时刻、历时和 evidence_id 完整绑定到对应交通段；若 available_candidates_truncated 为 true，只能选择已列出的候选。"
    "若候选附有 suggested_change，选择该候选后完整采用其 value；from_name/to_name 必须分别等于候选实际 from_station/to_station 加‘站’后缀，"
    "departure_window、duration_min、fare_cny、route_steps 和 source 必须一起采用同一候选，不能只改时刻票价而保留原车站、旧窗口或备选车次。"
    "候选建议不代表用户同意更换锁定车站；若原始需求锁定的车站不符，保留待确认，不采用该建议。"
    "必须先从本次 rail__get-tickets 返回的实际候选中选择，禁止先写车次或站点再按城市查询；station_pair_alternatives 是人工城市范围允许的其他实际站对，不是原站对的核验依据。采用时必须完整替换对应铁路段的实际车站、同一候选车次及全部字段，"
    "清除原错误班次和无依据备选，并在 related_paths 对应日重排活动，保留指定景点；随后由系统重新定位实际车站、查询接驳并复核时间和预算。不得修改其他日或已核验返程。"
    "只有没有可匹配候选或无法在保留明确需求的同时排好日程时，才将对应事实降为待确认；车次、日期、方向、发到时刻、席别或票价任一不一致时不得保留 tool/evidence_id；不得保留不匹配的 tool 声明。单程仅在用户未锁站且其他铁路事实全部一致时允许改写实际站点。"
)

STATION_PAIR_ALTERNATIVE_GUIDANCE = (
    "当 transport 错误带有 station_pair_alternatives 时，原站对没有可核验证据；只能从该列表选择完整候选替换。"
    "不得复用相反方向查询中的车次，也不得保留原站对的 tool 声明。保持已核验的另一方向不变；"
    "若列表候选无法满足同日安排或保留指定景点，再按要求降级为待确认。"
)

REPAIR_TARGET_GUIDANCE = (
    "repair_targets 是本轮唯一的修改布局。每个 repair_targets.path 必须且只能有一条 changes 条目；"
    "field_error_indices 指向的全部错误都要在该目标的一次修改中处理。"
    "若目标是对象或数组根路径，value 必须是基于 fields 中原值构造的唯一最终完整对象或数组，保留未涉及错误的字段；"
    "不得为同一目标分别提交多个对象，也不得依赖代码合并或覆盖冲突值。"
    "证据 ID 只能来自该目标 field_errors 中列出的已核验候选；查询成功本身不能自动赋予证据 ID，"
    "没有唯一匹配时应保持待核验或按错误要求降级。"
)

AMBIGUOUS_ACTIVITY_REPAIR_GUIDANCE = (
    "针对 ambiguous_activity_place：先判断用户原话是要求多个地点都去，还是提供‘或/任选/二选一’等备选。"
    "明确要求的每个地点都必须保留，并拆成各自独立的活动项；不得删除其中一个来消除错误。"
    "若用户提供的是备选且尚未选定，不要把互斥选项并写成同一活动，也不要把所有备选都当成必去地点，应先澄清或请用户选择。"
    "拆分后重新安排不重叠的起止时间并按时段重算 duration_min，同时服从已核验交通顺序。"
    "拆分地点没有各自独立的地图证据时，不得复制合并项的 geo、place_ids、evidence_id 或 tool 来源；清空未绑定证据并标为推断/常识，等待独立核验。"
)

REQUESTED_PLACE_REPAIR_GUIDANCE = (
    "针对 requested_place_missing：field_errors.expected 中的每个明确指定地点都必须出现在对应日期的 days[i].items 活动标题中；"
    "若缺失项是景区、园区或目的地区域，只有子景点、周边/附近、前往/抵达等文字不算实际游览；至少一项活动须以 expected 原文明确命名该区域，"
    "子景点须另列为独立活动，不要与区域名并入同一标题；同时保留其他明确要求的地点。"
    "不得用道路、入口、附近地点或其他景点代替，也不得只写入 answer、tips 或 unconfirmed。"
    "多个明确指定地点必须各自保留为独立活动，安排不重叠时段；新增或拆分活动没有独立地图证据时，"
    "不得复制其他地点的 geo、place_ids、evidence_id 或 tool 来源，留待系统重新核验。"
    "仅修改 allowed_paths，并保留其他已确认活动与交通顺序。"
)

DAILY_SIGHT_COUNT_REPAIR_GUIDANCE = (
    "针对 daily_sight_count：逐日按 field_errors.expected 核对唯一景点数量，"
    "并补入或删减具体地点以满足用户范围。若 suggested_changes 提供了具体活动项路径，"
    "只替换这些时段，不要整天重写或删除其余活动。重复活动不能改成休息或删除；"
    "应在原时段换成其他本日未安排的具体景点，并保留所有明确指定地点。"
    "有 candidate_visit_window 时，优先在该空档补入行程中未出现的具体地点；该时段仅供试排，"
    "保留原有午餐、午休和真实班次，预留接驳时间，由系统核验新增地点和相邻路线。"
    "新地点须清除旧 geo、place_ids 和 tool 来源，标为推断并等待系统重新定位；"
    "餐饮、休息、交通和重复地点不计数，不得为凑数复用证据。"
)

BUDGET_REPAIR_GUIDANCE = (
    "只修正预算上限超出的估算，request_summary.budget_cny 是用户约束，不得修改。"
    "只能调整 allowed_paths 中明确可调的餐饮、备用/机动金或明确标注为估算的其他分项；"
    "不得改写已核验或混合的铁路、车票、门票、酒店、已付、固定费用，也不得改交通事实。"
    "调整金额后必须按所有 breakdown.amount_cny 重新计算 total_cny，不能只降低总额或保留不一致分项。"
    "若没有安全可调项目能满足上限，就保持金额和分项如实不变，让用户调整需求或预算。"
)
_LOCKED_MEAL_COST = re.compile(
    r"(?:早餐|午餐|午饭|晚餐|晚饭|餐饮|用餐|餐费).{0,10}"
    r"(?:已|已经)?(?:订|预订|预定|预约|支付|付款|付费|预付|买好|订好|定好|锁定|结清)"
    r"|(?:已|已经|提前|预先)?(?:订|预订|预定|预约|支付|付款|付费|预付|买好|订好|定好|锁定|结清)"
    r".{0,10}(?:早餐|午餐|午饭|晚餐|晚饭|餐饮|用餐|餐费)"
    r"|(?:早餐|午餐|午饭|晚餐|晚饭|餐饮|用餐|餐费).{0,10}"
    r"(?:固定|不可调整|不得调整|不允许调整|不能调整|不可减|不得减)"
    r"|(?:固定|不可调整|不得调整|不允许调整|不能调整|不可减|不得减).{0,10}"
    r"(?:早餐|午餐|午饭|晚餐|晚饭|餐饮|用餐|餐费)"
    r"|(?:早餐|午餐|午饭|晚餐|晚饭|餐饮|用餐|餐费).{0,10}"
    r"(?:至少|不少于|不低于|最低).{0,6}\d+(?:\.\d+)?\s*(?:元|块|人民币)"
    r"|(?:至少|不少于|不低于|最低).{0,6}\d+(?:\.\d+)?\s*(?:元|块|人民币)"
    r".{0,10}(?:早餐|午餐|午饭|晚餐|晚饭|餐饮|用餐|餐费)",
)

ACTIVITY_LIST_REPAIR_INVARIANT_GUIDANCE = (
    "若 allowed_paths 包含具体活动标题或单项活动路径，只改这些活动项，不要整段重写活动数组。"
    "若 allowed_paths 包含活动数组根路径，整段替换时必须保留每个明确必去地点，"
    "并且将用户明确要求都去的复合地点拆成独立活动项；不得通过删掉必去地点或合并地点来消除校验错误。"
    "若用户表达的是未选定备选项，仍应先澄清，不能把所有备选都当成必去地点。"
)
from agent.integrations.notes import (
    build_note_evidence,
    extract_source_fields,
    resolve_search_cards,
    select_detail_cards,
)
from agent.integrations.registry import UnifiedRegistry, parse_arguments
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.rail_candidates import (
    _rail_candidate_transfer_fits,
    _rail_day_item_facts_match_candidate,
    _rail_day_item_request_allows_station_correction,
    _rail_seats_available,
    _verified_rail_candidate_for_day,
    _verified_rail_candidates_for_transport,
)
from agent.planning.requests import compact_search_keywords, destination_mismatch
from agent.runtime import FORCE_TOOL, REVISE_TOOL, TERMINAL_TOOLS
from agent.runtime import loop as run_loop
from agent.runtime import setup as runtime_context
from agent.runtime.finalization import (
    _budget_evidence_projection,
    _ensure_assistant_answer,
    _interrupted_answer,
    _latest_assistant_content,
    _MemoryRun,
    _pending_required_rail_issues,
    _tool_outcome_summary,
)
from agent.runtime.progress import _complete_with_progress
from agent.runtime.rail_feedback import (
    _SYNTHESIZED_RETURN_SOURCE_NOTE,
    _add_paired_rail_endpoint_suggestions,
    _city_scope_copy,
    _is_missing_rail_direction_placeholder,
    _is_rail_day_item,
    _is_synthesized_pending_return,
    _rail_candidate_changes,
    _rail_claim_has_train_code,
    _rail_day_feedback_context,
    _rail_evidence_repair_errors,
    _rail_feedback_request_messages,
    _rail_probe,
    _rail_repair_fingerprint,
    _rail_station_pair_alternatives,
    _rail_train_code_candidate_feedback,
)
from agent.runtime.setup import _prepare_run, _select_tools
from agent.runtime.state import (
    RunHooks,
    _ContextInputs,
    _PlanningOutcome,
    _RunSetup,
    _ToolSelection,
)
from agent.runtime.tool_policy import (
    _active_tools_for_step,
    _limit_tools_to_ready_capabilities,
    _local_travel_cutoff,
    _prefer_working_geocoder,
    _skip_remaining_steps,
    _tool_envelopes,
)
from agent.runtime.tools import _extract_itinerary, _run_tool_calls, build_tool_message
from agent.runtime.trace import Trace, append_event

log = logging.getLogger(__name__)


def _assemble_request_context(
    messages: list[dict],
    tools: list[dict[str, Any]],
    inputs: _ContextInputs,
    provider: LLMProvider,
    trace: Trace,
    *,
    step: int,
    forced_partial: bool = False,
    candidates: AnswerCandidates | None = None,
) -> tuple[list[dict], list[dict[str, Any]], ContextReport]:
    """Preserve this entry point and its replaceable dependencies."""
    return runtime_context._assemble_request_context(
        messages,
        tools,
        inputs,
        provider,
        trace,
        step=step,
        forced_partial=forced_partial,
        candidates=candidates,
        validate_messages=validate_messages,
    )


async def _plan_phase(
    *,
    query: str,
    registry: UnifiedRegistry,
    setup: _RunSetup,
    enable_planning: bool,
    memory: MemoryStore | None,
    user_id: str,
) -> _PlanningOutcome:
    """Preserve this entry point and its replaceable dependencies."""
    return await planning_phase._plan_phase(
        query=query,
        registry=registry,
        setup=setup,
        enable_planning=enable_planning,
        memory=memory,
        user_id=user_id,
        generate_plan=generate_plan,
        _finish=_finish,
        _budget_partial=_budget_partial,
        _trace_plan_created=_trace_plan_created,
        _fill_plan_slots_from_memory=_fill_plan_slots_from_memory,
        _defer_plan_dates=_defer_plan_dates,
    )


async def _complete_itinerary_map(raw, messages, registry, trace, guard, step):
    """Keep the original dependency replacement points after module extraction."""
    return await tool_execution._complete_itinerary_map(
        raw,
        messages,
        registry,
        trace,
        guard,
        step,
        execute_tool_calls=_run_tool_calls,
        complete_evidence=complete_map_evidence,
    )


def _budget_partial(
    trace: Trace,
    messages: list[dict],
    plan: TaskPlan | None,
    memory_run: _MemoryRun | None,
) -> dict:
    return run_finalizer._budget_partial(
        trace,
        messages,
        plan,
        memory_run,
        finish_run=_finish,
    )


def _finish(
    trace: Trace,
    messages: list[dict],
    answer: str | None,
    status: str,
    *,
    itinerary_raw: dict[str, Any] | None = None,
    issues: list[str] | None = None,
    plan: TaskPlan | None = None,
    memory_run: _MemoryRun | None = None,
    run_end_fields: dict[str, Any] | None = None,
    schedule_memory_write: bool = True,
) -> dict:
    return run_finalizer._finish(
        trace,
        messages,
        answer,
        status,
        itinerary_raw=itinerary_raw,
        issues=issues,
        plan=plan,
        memory_run=memory_run,
        run_end_fields=run_end_fields,
        schedule_memory_write=schedule_memory_write,
        background_consolidate=_background_consolidate,
    )


async def _background_consolidate(
    memory_run: _MemoryRun,
    messages: list[dict[str, Any]],
    trace_path: str,
    run_id: str,
) -> dict[str, Any]:
    return await run_finalizer._background_consolidate(
        memory_run,
        messages,
        trace_path,
        run_id,
        consolidate_memory=consolidate,
        append_trace_event=append_event,
    )


def append_tool_turn(
    messages: list[dict], assistant_msg: dict, tool_messages: list[dict]
) -> None:
    """原子追加 assistant tool_calls 及其按序对应的 tool 结果。"""

    calls = assistant_msg.get("tool_calls") or []
    if not calls:
        raise MessageSequenceError("append_tool_turn 收到没有 tool_calls 的消息")
    if len(calls) != len(tool_messages):
        raise MessageSequenceError(
            f"I4: {len(calls)} 个调用只回填了 {len(tool_messages)} 个结果"
        )
    try:
        expected = [call["id"] for call in calls]
    except (KeyError, TypeError):
        raise MessageSequenceError("I3: assistant.tool_calls 缺少 id") from None
    received = [message.get("tool_call_id") for message in tool_messages]
    if expected != received:
        raise MessageSequenceError(
            f"I4: 回填顺序不一致 expect={expected} got={received}"
        )
    messages.append(assistant_msg)
    messages.extend(tool_messages)


def _run_end_fields(
    status: str,
    step: int,
    guard: RunGuard,
    **extra: Any,
) -> dict[str, Any]:
    """Build the ``run_end`` trace payload shared by every terminal path."""

    return {
        "status": status,
        "steps": step,
        "tool_call_count": guard.tool_call_count,
        "total_tokens": guard.total_tokens,
        "duration_ms": guard.elapsed_ms(),
        "repair_attempts": guard.recovery.attempts,
        "recovery_attempts": guard.recovery.attempts,
        "recovery_limit": guard.recovery.limit,
        "regeneration_attempts": guard.recovery.by_phase.get("regeneration", 0),
        "recovery_requests_by_phase": dict(guard.recovery.by_phase),
        "recovery_phase_duration_ms": dict(guard.recovery.duration_ms),
        **({"repair_stop_reason": guard.recovery.stop_reason} if guard.recovery.stop_reason else {}),
        **extra,
    }


async def run_agent(
    query: str,
    *,
    registry: UnifiedRegistry,
    llm: LLMProvider | None = None,
    model: str | None = None,
    model_profile: str | None = None,
    max_steps: int | None = None,
    trace: Trace | None = None,
    tool_names: list[str] | None = None,
    enable_planning: bool = True,
    memory: MemoryStore | None = None,
    session_id: str | None = None,
    user_id: str = "local-user",
    started_monotonic: float | None = None,
    repair_enabled: bool = True,
    steer_check: Callable[[], dict[str, Any] | None] | None = None,
) -> dict:
    """Public entry point; runtime/loop.py owns the execution workflow."""
    hooks = RunHooks(
        active_tools_for_step=_active_tools_for_step,
        append_repair_prompt=_append_repair_prompt,
        assemble_request_context=_assemble_request_context,
        budget_partial=_budget_partial,
        complete_with_progress=_complete_with_progress,
        finish=_finish,
        finish_repair_limit=_finish_repair_limit,
        finish_terminal_step=_finish_terminal_step,
        force_partial_answer=_force_partial_answer,
        inject_coverage=_inject_coverage,
        interrupted_answer=_interrupted_answer,
        is_terminal=_is_terminal,
        local_travel_cutoff=_local_travel_cutoff,
        maybe_replan=_maybe_replan,
        plan_phase=_plan_phase,
        prepare_run=_prepare_run,
        run_end_fields=_run_end_fields,
        run_tool_calls=_run_tool_calls,
        select_tools=_select_tools,
        should_block_submit=_should_block_submit,
        skip_remaining_steps=_skip_remaining_steps,
        skip_routes_for_fallback_geocoding=_skip_routes_for_fallback_geocoding,
        tool_envelopes=_tool_envelopes,
        append_tool_turn=append_tool_turn,
        validate_messages=validate_messages,
    )
    from agent.itinerary.validation import active_itinerary_repair

    owned_trace = trace is None
    active_trace = Trace() if owned_trace else trace
    token = active_itinerary_repair.set(repair_enabled)
    try:
        return await run_loop.run_agent(
            query,
            registry=registry,
            llm=llm,
            model=model,
            model_profile=model_profile,
            max_steps=max_steps,
            trace=active_trace,
            tool_names=tool_names,
            enable_planning=enable_planning,
            memory=memory,
            session_id=session_id,
            user_id=user_id,
            started_monotonic=started_monotonic,
            repair_enabled=repair_enabled,
            steer_check=steer_check,
            _hooks=hooks,
        )
    finally:
        if owned_trace and active_trace is not None:
            active_trace.close()
        active_itinerary_repair.reset(token)


def _append_repair_prompt(
    request_messages: list[dict],
    repair: RepairState,
    candidates: AnswerCandidates,
    trace: Trace,
) -> None:
    """Append the constrained field-repair instruction for the next model turn."""

    error_codes = {
        str(error.get("code") or "")
        for error in repair.errors
        if isinstance(error, dict)
    }
    repair_guidance = []
    if error_codes & {"ambiguous_activity_place", "requested_place_missing"}:
        repair_guidance.append(ACTIVITY_LIST_REPAIR_INVARIANT_GUIDANCE)
    if "ambiguous_activity_place" in error_codes:
        repair_guidance.append(AMBIGUOUS_ACTIVITY_REPAIR_GUIDANCE)
    if "requested_place_missing" in error_codes:
        repair_guidance.append(REQUESTED_PLACE_REPAIR_GUIDANCE)
    if "daily_sight_count" in error_codes:
        repair_guidance.append(DAILY_SIGHT_COUNT_REPAIR_GUIDANCE)
    if "budget_exceeded" in error_codes:
        repair_guidance.append(BUDGET_REPAIR_GUIDANCE)
    if any(code.startswith("rail_") for code in error_codes):
        repair_guidance.append(RAIL_REPAIR_GUIDANCE)
    if any(
        isinstance(error, dict) and error.get("station_pair_alternatives")
        for error in repair.errors
    ):
        repair_guidance.append(STATION_PAIR_ALTERNATIVE_GUIDANCE)
    task = candidates.repair_task(repair.candidate_id)
    context_values = [*(task.get("fields") or {}).values(), *(task.get("context") or {}).values()]
    if any(leg.get("status") == "self_arranged" for value in context_values
           for leg in (value if isinstance(value, list) else [value]) if isinstance(leg, dict)):
        repair_guidance.append(
            "自行衔接的departure_window必须是HH:MM-HH:MM的正时间范围，与同日活动可用时段一致；"
            "窗口不代表实测耗时，也不要求确定具体交通方式。不能填写第几天、游览后、不适用或待确认等文字；"
            "缺少路线事实仍保留待确认说明，不得以文字占位替代这个可用窗口。"
        )
    repair_targets = _build_repair_targets(
        task.get("allowed_paths") or [], repair.errors
    )
    has_overlapping_target = any(
        len(target["field_error_indices"]) > 1 for target in repair_targets
    )
    if has_overlapping_target:
        task["repair_targets"] = repair_targets
        repair_guidance.append(REPAIR_TARGET_GUIDANCE)
    if repair_guidance:
        task["repair_guidance"] = repair_guidance
    task.update(field_errors=repair.revision_errors or repair.errors, issues=repair.issues)
    from agent.itinerary.experience import experience_proposals
    from agent.planning.messages import is_user_request

    request_text = "\n".join(str(message.get("content") or "") for message in request_messages
                             if is_user_request(message))
    task["field_errors"] = deepcopy(task["field_errors"])
    for error in task["field_errors"]:
        match = re.fullmatch(r"/days/(\d+)/items", str(error.get("path") or ""))
        if error.get("code") not in {"missing_meal", "missing_requested_rest", "empty_day"} or match is None:
            continue
        draft = candidates.payloads[repair.candidate_id]
        day_index = int(match[1])
        if day_index >= len(draft.get("days") or []):
            continue
        proposals = experience_proposals(draft, request_text, {**error, "day_index": day_index})
        if proposals:
            error["suggested_changes"] = proposals[0]["changes"]
            error["suggestion_reason"] = proposals[0]["reason"]
            task.setdefault("repair_guidance", []).append(
                "suggested_changes是基于当前日程的完整候选，可结合原需求采用或另作规划；"
                "空白日可跨日分配已有的指定景点，使用所有列出的changes并重新核对接驳；"
                "写入整个items数组时保留原有已落实的餐休和锁项，不要只重交fields原值。"
            )
    if repair.retained_errors:
        task["retained_candidate_errors"] = repair.retained_errors
    if repair.revision_errors:
        task["rejected_revision_errors"] = repair.revision_errors
        task.setdefault("repair_guidance", []).append(
            "上一修订的独立有效修改已保存；fields是新草稿当前值。仅重试rejected_revision_errors中的字段，"
            "并处理retained_candidate_errors中的当前剩余问题；不要撤销已经保存的修改。"
            if repair.partial_revision_retained else
            "上一修订因rejected_revision_errors中的错误已撤销；fields仍为原值。锁定字段保留expected，类型错误按expected_type处理。"
            "field_errors是本次实际拒绝原因，先修正合法JSON结构；retained_candidate_errors仅为旧稿背景。"
        )
    request_messages.append(
        {
            "role": "user", "name": "internal_feedback",
            "content": "【局部修正任务】\n"
            + json.dumps(task, ensure_ascii=False),
        }
    )
    trace.event(
        "run_progress",
        phase="validating",
        label="正在修正具体日程字段",
        status="running",
    )


def _build_repair_targets(
    allowed_paths: list[str], field_errors: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Group overlapping validator errors under each authorized patch path."""
    targets = []
    for allowed_path in allowed_paths:
        matching_errors = []
        for index, error in enumerate(field_errors):
            if not isinstance(error, dict):
                continue
            error_paths = [error.get("path"), *(error.get("related_paths") or [])]
            error_paths.extend(
                change.get("path")
                for change in error.get("suggested_changes") or []
                if isinstance(change, dict)
            )
            if any(
                isinstance(error_path, str)
                and (
                    error_path == allowed_path
                    or error_path.startswith(allowed_path + "/")
                )
                for error_path in error_paths
            ):
                matching_errors.append(index)
        targets.append(
            {"path": allowed_path, "field_error_indices": matching_errors}
        )
    return targets


def _finish_budget_repair_fallback(
    *,
    query: str,
    messages: list[dict],
    repair: RepairState,
    trace: Trace,
    guard: RunGuard,
    step: int,
    plan: TaskPlan | None,
    memory_run: _MemoryRun | None,
    render_answer: bool,
) -> dict | None:
    baseline = repair.budget_fallback
    if baseline is None:
        return None
    finalized, issues = finalize_output(
        deepcopy(baseline), messages, render_answer=render_answer
    )
    from agent.itinerary.validation import check_itinerary

    checked = check_itinerary(finalized, query=query, messages=messages)
    rail_errors = _rail_evidence_repair_errors(
        issues, itinerary=finalized, messages=messages
    )
    evidence_errors = _final_evidence_repair_errors(
        issues, checked, finalized, query=query
    )
    has_rail_issue = any(
        issue.startswith(("rail_fact_unverified:", "rail_evidence_mismatch:"))
        for issue in issues
    )
    budget_warning = next(
        (
            warning
            for warning in checked.get("warnings", [])
            if warning.get("code") == "budget_exceeded"
        ),
        None,
    )
    estimate = finalized.get("budget_estimate")
    summary = finalized.get("request_summary") or {}
    total = estimate.get("total_cny") if isinstance(estimate, dict) else None
    limit = summary.get("budget_cny") if isinstance(summary, dict) else None
    breakdown = estimate.get("breakdown") if isinstance(estimate, dict) else None
    breakdown_total = (
        sum(line.get("amount_cny") for line in breakdown if isinstance(line, dict))
        if isinstance(breakdown, list)
        and all(
            isinstance(line, dict)
            and isinstance(line.get("amount_cny"), (int, float))
            and not isinstance(line.get("amount_cny"), bool)
            and math.isfinite(line["amount_cny"])
            and line["amount_cny"] >= 0
            for line in breakdown
        )
        else None
    )
    if (
        not checked.get("valid")
        or rail_errors
        or evidence_errors
        or has_rail_issue
        or isinstance(total, bool)
        or not isinstance(total, (int, float))
        or not math.isfinite(total)
        or isinstance(limit, bool)
        or not isinstance(limit, (int, float))
        or not math.isfinite(limit)
        or breakdown_total is None
        or not math.isclose(float(total), breakdown_total, abs_tol=0.01, rel_tol=0)
        or (budget_warning is not None and total <= limit)
        or (budget_warning is None and total > limit)
    ):
        return None
    if budget_warning is None:
        code = "BUDGET_REPAIR_BASELINE_WITHIN_LIMIT"
        detail = "预算回退候选重新校验后已满足上限，保留该有效行程"
    else:
        code = "BUDGET_REPAIR_PARTIAL"
        detail = (
            "有限预算修订未能在保留安全费用的前提下满足上限；"
            "已重新校验并保留最近有效行程，预算仍明确标记超限"
        )
    trace.event(
        "guard_trigger",
        kind="repair",
        code=code,
        detail=detail,
        actual=total,
        expected=limit,
    )
    return _finish(
        trace,
        messages,
        finalized.get("answer"),
        "submitted",
        itinerary_raw=finalized,
        issues=issues,
        plan=plan,
        memory_run=memory_run,
        run_end_fields=_run_end_fields(
            "submitted", step, guard, repair_attempts=repair.attempts
        ),
    )


def _has_locked_meal_cost(messages: list[dict]) -> bool:
    user_texts = [
        message.get("content")
        for message in messages
        if is_user_request(message)
        and isinstance(message.get("content"), str)
    ]
    return bool(_LOCKED_MEAL_COST.search("\n".join(user_texts)))


async def _finish_terminal_step(
    *,
    tool_messages: list[dict],
    envelopes: list[dict[str, Any]],
    query: str,
    messages: list[dict],
    registry: UnifiedRegistry,
    trace: Trace,
    guard: RunGuard,
    step: int,
    plan: TaskPlan | None,
    provider: LLMProvider,
    model: str,
    memory_run: _MemoryRun | None,
    candidates: AnswerCandidates,
    repair: RepairState,
    repairing: bool,
    assembled_sight_plan: bool = False,
    partial_patched: bool = False,
) -> tuple[dict | None, bool]:
    """Handle a terminal submit/revise turn.

    Returns ``(result, should_break)``: a result dict ends the run, otherwise the
    caller continues the loop — or breaks when the repair allowance is exhausted.
    """

    request_messages = _rail_feedback_request_messages(messages, memory_run)
    itinerary_raw = _extract_itinerary(tool_messages)
    rejected = next((envelope.get("data") for envelope in envelopes
                     if isinstance(envelope.get("data"), dict) and envelope["data"].get("candidate_id")), None)
    premap_errors = rejected.get("field_errors") or [] if rejected else []

    def fail_first_draft(
        stage: str, draft: dict | None, errors: list[dict], issues: list[str],
    ) -> tuple[dict, bool]:
        errors = [
            {"code": error.get("code") or "itinerary_invalid",
             "path": error.get("path") or "", "message": error.get("message") or ""}
            for error in errors
        ]
        issues = list(dict.fromkeys([
            *issues,
            *(f"{error['code']}: {error.get('message', '')}" for error in errors
              if error.get("code") and not any(issue.startswith(f"{error['code']}:") for issue in issues)),
        ]))
        return _finish(
            trace, messages, "行程校验失败。\n" + "\n".join(issues), "failed",
            itinerary_raw=draft, issues=issues, plan=plan, memory_run=memory_run,
            run_end_fields=_run_end_fields("failed", step, guard, failure_stage=stage, field_errors=errors),
        ), False

    if itinerary_raw is None and not guard.repair_enabled:
        from agent.itinerary.rendering import submission_defaults
        from agent.schemas import Itinerary

        draft = candidates.payloads.get(rejected["candidate_id"]) if rejected else None
        if draft is not None:
            try:
                draft = Itinerary.model_validate(submission_defaults(draft)).model_dump(mode="json")
            except ValidationError:
                draft = None
        data = rejected or next(
            (envelope["data"] for envelope in envelopes
             if envelope.get("tool") in TERMINAL_TOOLS and isinstance(envelope.get("data"), dict)),
            {},
        )
        errors = data.get("field_errors") or [
            error for envelope in envelopes if envelope.get("tool") in TERMINAL_TOOLS
            and isinstance(error := envelope.get("error"), dict)
        ]
        return fail_first_draft("submission", draft, errors, data.get("issues") or [])

    evidence_can_help = bool(premap_errors) and not any(
        error.get("code") in {"schema_invalid", "revision_invalid", "coverage_incomplete"}
        for error in premap_errors
    )
    if (itinerary_raw is None and rejected and evidence_can_help and not rejected.get("revision_rolled_back")
            and repair.budget_fallback is None and registry.get("data__amap_geocode") and registry.get("data__amap_route")):
        from agent.itinerary.rendering import submission_defaults
        from agent.schemas import Itinerary

        draft = candidates.payloads.get(rejected["candidate_id"])
        if isinstance(draft, dict):
            try:
                candidate = Itinerary.model_validate(submission_defaults(draft))
            except ValidationError:
                pass
            else:
                # Route details and cost errors must not prevent the evidence phase that can resolve them.
                itinerary_raw = candidate.model_dump(mode="json")
                trace.event("run_progress", phase="validating", status="running",
                            label="草稿结构可用，先补证再合并反馈剩余问题")
    if itinerary_raw is None:
        data = next(
            (
                envelope.get("data")
                for envelope in envelopes
                if isinstance(envelope.get("data"), dict)
                and envelope["data"].get("candidate_id")
            ),
            None,
        )
        if repair.budget_fallback is not None:
            if repairing and data is None:
                repair.rejected({"candidate_id": repair.candidate_id,
                                 "field_errors": repair.errors, "issues": repair.issues})
            if repairing and repair.should_stop():
                fallback = _finish_budget_repair_fallback(
                    query=query,
                    messages=messages,
                    repair=repair,
                    trace=trace,
                    guard=guard,
                    step=step,
                    plan=plan,
                    memory_run=memory_run,
                    render_answer=getattr(provider, "name", "") == "ollama",
                )
                if fallback is not None:
                    return fallback, False
                return None, True
            return None, False
        if data is not None:
            data = data if data.get("revision_rolled_back") or data.get("regeneration_rolled_back") else _refresh_rail_repair_errors(
                data,
                candidates=candidates,
                messages=messages,
                render_answer=getattr(provider, "name", "") == "ollama",
                request_messages=request_messages,
            )
            repair.rejected(data)
            candidates.restrict_repair(repair.candidate_id, repair.retained_errors or repair.errors)
            trace.event(
                "guard_trigger",
                kind="repair",
                code="ITINERARY_INVALID",
                detail="行程未通过校验，下一轮只修正错误字段",
            )
            if repairing and repair.should_stop() and repair.candidate_id:
                fallback = await _safe_duplicate_activity_downgrade(
                    candidates.payloads.get(repair.candidate_id),
                    query=query,
                    messages=messages,
                    render_answer=getattr(provider, "name", "") == "ollama",
                    prior_errors=repair.retained_errors or repair.errors,
                    registry=registry,
                    trace=trace,
                    guard=guard,
                    step=step,
                )
                if fallback is not None:
                    itinerary, issues = fallback
                    trace.event(
                        "guard_trigger",
                        kind="repair",
                        code="DUPLICATE_ACTIVITY_DEMOTED",
                        detail="重复活动经两次有界修订仍未解决；仅将服务端重新校验确认的后续重复时段改为休息，并完整复核行程",
                    )
                    return _finish(
                        trace,
                        messages,
                        itinerary.get("answer"),
                        "submitted",
                        itinerary_raw=itinerary,
                        issues=issues,
                        plan=plan,
                        memory_run=memory_run,
                        run_end_fields=_run_end_fields(
                            "submitted", step, guard, repair_attempts=repair.attempts
                        ),
                    ), False
        if (
            repairing
            and data is None
            and repair.attempts >= repair.max_attempts
            and repair.candidate_id
            and repair.errors
            and all(error.get("code") == "rail_evidence_mismatch" for error in repair.errors)
        ):
            last_candidate = candidates.payloads.get(repair.candidate_id)
            if last_candidate is not None:
                fallback, fallback_issues = finalize_output(
                    last_candidate,
                    messages,
                    render_answer=getattr(provider, "name", "") == "ollama",
                )
                fallback_issues = list(
                    dict.fromkeys([*fallback_issues, *_pending_required_rail_issues(fallback, messages)])
                )
                from agent.itinerary.validation import check_itinerary

                fallback_check = check_itinerary(fallback, query=query, messages=messages)
                fallback_rail_errors = _rail_evidence_repair_errors(
                    fallback_issues, itinerary=fallback, messages=messages
                )
                if fallback_check["valid"] and fallback_rail_errors:
                    trace.event(
                        "guard_trigger",
                        kind="repair",
                        code="RAIL_FACTS_DEMOTED",
                        detail="铁路字段修订无进展且已达上限；保留草稿其余部分，未核验班次未能通过最终核验（终态记为 failed）",
                    )
                    return _finish(
                        trace,
                        messages,
                        fallback.get("answer"),
                        "failed",
                        itinerary_raw=fallback,
                        issues=fallback_issues,
                        plan=plan,
                        memory_run=memory_run,
                        run_end_fields=_run_end_fields(
                            "failed", step, guard, repair_attempts=repair.attempts
                        ),
                    ), False
        if repairing and data is None:
            repair.rejected({"candidate_id": repair.candidate_id,
                             "field_errors": repair.errors, "issues": repair.issues})
        return None, bool(repairing and data is None and repair.should_stop())

    itinerary_raw = await _complete_itinerary_map(
        itinerary_raw, messages, registry, trace, guard, step
    )
    if partial_patched and isinstance(itinerary_raw, dict):
        from agent.itinerary.partial_patch import reconcile_ground_budget_after_map

        reconcile_ground_budget_after_map(itinerary_raw)
    if assembled_sight_plan:
        from agent.itinerary.assembler import (
            drop_unlocated_optional_sights,
            finalize_assembled_itinerary,
            prune_excess_walking_optional_sights,
        )

        itinerary_raw, dropped_unlocated = drop_unlocated_optional_sights(
            itinerary_raw, query, messages=messages
        )
        if dropped_unlocated:
            itinerary_raw = await _complete_itinerary_map(
                itinerary_raw, messages, registry, trace, guard, step
            )
        for _ in range(2):
            itinerary_raw, pruned_walking = prune_excess_walking_optional_sights(
                itinerary_raw, query=query, messages=messages
            )
            if not pruned_walking:
                break
            itinerary_raw = await _complete_itinerary_map(
                itinerary_raw, messages, registry, trace, guard, step
            )
        itinerary_raw = finalize_assembled_itinerary(
            itinerary_raw, query=query, messages=messages
        )
    itinerary, issues = finalize_output(
        itinerary_raw, messages, render_answer=getattr(provider, "name", "") == "ollama"
    )
    if (
        assembled_sight_plan
        and any(issue.startswith("route_coverage:") for issue in issues)
        and not any(issue.startswith(("rail_", "route_fact_unverified:")) for issue in issues)
    ):
        from agent.itinerary.manual_transfers import apply_manual_transfer_fallback

        fallback = apply_manual_transfer_fallback(itinerary, messages)
        itinerary, issues = finalize_output(
            fallback, messages, render_answer=getattr(provider, "name", "") == "ollama"
        )
    from agent.itinerary.validation import check_itinerary

    async def finalize_schedule_change(adjusted: dict) -> tuple[dict, list[str]]:
        from agent.itinerary.schedule import required_transport
        from agent.schemas import Itinerary

        def edges(payload: dict) -> set[tuple[int, str, str, str]]:
            return {
                (row.day_index, row.date, row.from_name, row.to_name)
                for row in required_transport(Itinerary.model_validate(payload)) if row.kind != "intercity"
            }

        if edges(adjusted) - edges(itinerary):
            adjusted = await _complete_itinerary_map(adjusted, messages, registry, trace, guard, step)
        return finalize_output(adjusted, messages, render_answer=getattr(provider, "name", "") == "ollama")

    checked = check_itinerary(itinerary, query=query, messages=messages, require_experience=True)
    if guard.repair_enabled and not checked["valid"] and any(error.get("code") == "day_too_long" for error in checked.get("field_errors", [])):
        from agent.itinerary.validation import apply_safe_day_limit_repairs

        adjusted = apply_safe_day_limit_repairs(itinerary, request_text=query)
        if adjusted != itinerary:
            updated, updated_issues = await finalize_schedule_change(adjusted)
            updated_check = check_itinerary(updated, query=query, messages=messages, require_experience=True)
            before_errors = {(e.get("code"), e.get("path")) for e in checked.get("field_errors", [])}
            after_errors = {(e.get("code"), e.get("path")) for e in updated_check.get("field_errors", [])}
            if not after_errors - before_errors and sum(code == "day_too_long" for code, _ in after_errors) < sum(code == "day_too_long" for code, _ in before_errors):
                itinerary, issues, checked = updated, updated_issues, updated_check
                trace.event("guard_trigger", kind="repair", code="POST_MAP_DAY_LIMIT_REPAIRED",
                            detail="按校验建议压缩未锁定的可选游览；其余字段继续按原规则校验")
    if guard.repair_enabled and not checked["valid"]:
        from agent.itinerary.repairs import safe_postmap_departure_repair

        adjusted = safe_postmap_departure_repair(itinerary, checked.get("field_errors", []))
        if adjusted is not None:
            updated, updated_issues = await finalize_schedule_change(adjusted)
            updated_check = check_itinerary(updated, query=query, messages=messages, require_experience=True)
            departure_paths = {
                (error.get("code"), error.get("path"))
                for error in checked.get("field_errors", [])
                if error.get("code") == "departure_before_activity_end"
            }
            remaining_departures = {
                (error.get("code"), error.get("path"))
                for error in updated_check.get("field_errors", [])
                if error.get("code") == "departure_before_activity_end"
            }
            if updated_check["valid"] or departure_paths.isdisjoint(remaining_departures):
                itinerary, issues, checked = updated, updated_issues, updated_check
                trace.event("guard_trigger", kind="repair", code="POST_MAP_SCHEDULE_REPAIRED",
                            detail=("按校验建议调整可移动活动，并重新校验行程；"
                                    "其他独立体验问题继续进入同一纠错入口"))
    from agent.itinerary.experience import apply_safe_break_repairs

    adjusted = apply_safe_break_repairs(itinerary, query=query, messages=messages) if guard.repair_enabled else itinerary
    if adjusted != itinerary:
        itinerary, issues = await finalize_schedule_change(adjusted)
        checked = check_itinerary(itinerary, query=query, messages=messages, require_experience=True)
        trace.event("guard_trigger", kind="repair", code="POST_MAP_BREAK_REPAIRED",
                    detail="在可调整活动内落实餐休或跨日分配已有景点，保留真实班次与预订并重新完整核验")
    if guard.repair_enabled and not checked["valid"]:
        transfer_paths = {
            error["path"]
            for error in checked.get("field_errors", [])
            if error.get("code") == "self_arranged_window_conflict"
            and isinstance(error.get("path"), str)
        }
        if transfer_paths:
            from agent.itinerary.manual_transfers import apply_manual_transfer_fallback

            adjusted = apply_manual_transfer_fallback(
                itinerary, messages, conflict_paths=transfer_paths
            )
            updated, updated_issues = await finalize_schedule_change(adjusted)
            updated_check = check_itinerary(
                updated, query=query, messages=messages, require_experience=True
            )
            before_codes = {error.get("code") for error in checked.get("field_errors", [])}
            after_codes = {error.get("code") for error in updated_check.get("field_errors", [])}
            if not (after_codes - before_codes) and sum(
                error.get("code") == "self_arranged_window_conflict"
                for error in updated_check.get("field_errors", [])
            ) < len(transfer_paths):
                itinerary, issues, checked = updated, updated_issues, updated_check
                trace.event(
                    "guard_trigger",
                    kind="repair",
                    code="POST_MAP_MANUAL_TRANSFER_REPAIRED",
                    detail="不可定位的自行接驳窗口冲突已降级为保留起终点的待确认事项，其余安排重新校验",
                )
    if (
        guard.repair_enabled
        and (checked["valid"] or checked.get("field_errors") and all(
            error.get("code") == "departure_before_activity_end"
            for error in checked["field_errors"]
        ))
        and repair.budget_fallback is None
        and repair.begin_rail_repair(_rail_repair_fingerprint(itinerary, messages, request_messages))
    ):
        for _ in range(3):
            selected = _auto_select_existing_station_rail(
                itinerary, issues, query=query, messages=messages,
                request_messages=request_messages,
                render_answer=getattr(provider, "name", "") == "ollama",
            )
            if selected is None:
                break
            itinerary, issues, checked = selected
            trace.event(
                "guard_trigger", kind="repair", code="RAIL_CANDIDATE_SELECTED",
                detail="按已核验候选修复铁路段并重新检查日程、预算与证据",
            )
        changed_station = await _auto_select_changed_station_rail(
            itinerary, issues, query=query, messages=messages, request_messages=request_messages,
            registry=registry, trace=trace, guard=guard, step=step,
            render_answer=getattr(provider, "name", "") == "ollama",
        )
        if changed_station is not None:
            itinerary, issues, checked = changed_station
            trace.event(
                "guard_trigger", kind="repair", code="RAIL_STATION_CANDIDATE_SELECTED",
                detail="按实际候选更新车站，并重新核验接驳、时段和预算",
            )
    issues = list(dict.fromkeys([*issues, *_pending_required_rail_issues(itinerary, messages)]))
    rail_errors = _rail_evidence_repair_errors(
        issues, itinerary=itinerary, messages=messages, request_messages=request_messages,
        raw_itinerary=itinerary_raw,
    )
    has_rail_issue = any(
        issue.startswith(("rail_fact_unverified:", "rail_evidence_mismatch:"))
        for issue in issues
    )
    budget_warning = next(
        (
            warning
            for warning in checked.get("warnings", [])
            if warning.get("code") == "budget_exceeded"
        ),
        None,
    )
    evidence_errors = _final_evidence_repair_errors(issues, checked, itinerary, query=query)
    if repair.budget_fallback is not None and (
        not checked.get("valid") or rail_errors or has_rail_issue or evidence_errors
    ):
        fallback = _finish_budget_repair_fallback(
            query=query,
            messages=messages,
            repair=repair,
            trace=trace,
            guard=guard,
            step=step,
            plan=plan,
            memory_run=memory_run,
            render_answer=getattr(provider, "name", "") == "ollama",
        )
        if fallback is not None:
            return fallback, False
        return None, True
    if (
        checked.get("valid")
        and not rail_errors
        and not evidence_errors
        and not has_rail_issue
        and budget_warning is not None
        and not is_disclosed_issue("budget_exceeded:", itinerary)
    ):
        if not guard.repair_enabled:
            return fail_first_draft("post_map", itinerary, [budget_warning], issues)
        # Refresh after every fully valid over-budget estimate so fallback
        # preserves the latest safe improvement, not the original amount.
        repair.budget_fallback = deepcopy(itinerary)
        candidate_id = candidates.save(
            "budget_postmap_" + uuid.uuid4().hex[:12], itinerary
        )
        rejection = {
            "candidate_id": candidate_id,
            "field_errors": [budget_warning],
            "issues": [
                issue for issue in issues
                if issue.startswith("budget_exceeded:")
            ],
        }
        repair.rejected(rejection)
        allowed_paths = candidates.restrict_budget_repair(
            candidate_id,
            budget_warning,
            food_cost_locked=_has_locked_meal_cost(messages),
        )
        trace.event(
            "guard_trigger",
            kind="repair",
            code="BUDGET_EXCEEDED",
            detail="预算超过上限，进入仅调整安全估算分项的有界修订",
            actual=budget_warning.get("actual"),
            expected=budget_warning.get("expected"),
            adjustable_path_count=len(allowed_paths),
        )
        if not allowed_paths or repair.should_stop():
            fallback = _finish_budget_repair_fallback(
                query=query,
                messages=messages,
                repair=repair,
                trace=trace,
                guard=guard,
                step=step,
                plan=plan,
                memory_run=memory_run,
                render_answer=getattr(provider, "name", "") == "ollama",
            )
            if fallback is not None:
                return fallback, False
            return None, True
        return None, False
    if not checked["valid"] or rail_errors or evidence_errors:
        field_errors = [*checked.get("field_errors", []), *rail_errors, *evidence_errors]
        if not guard.repair_enabled:
            return fail_first_draft("post_map", itinerary, field_errors, [*checked.get("issues", []), *issues])
        from agent.itinerary.attractions import unsolvable_closure_conflicts

        unsolvable = unsolvable_closure_conflicts(itinerary, query, field_errors)
        if unsolvable:
            summary = "；".join(f"{c['name']}（{c['date']}闭馆）" for c in unsolvable)
            closure_note = f"闭馆日期冲突无法通过重排解决：{summary}；建议调整出行日期避开闭馆日，或替换为其他开放景点。"
            itinerary_unconfirmed = itinerary.setdefault("unconfirmed", [])
            if closure_note not in itinerary_unconfirmed:
                itinerary_unconfirmed.append(closure_note)
            fail_answer = f"行程草稿未通过核验：{closure_note}"
            itinerary["answer"] = fail_answer
            trace.event(
                "guard_trigger",
                kind="repair",
                code="UNSOLVABLE_CLOSURE_CONFLICT",
                detail=closure_note,
            )
            return _finish(
                trace,
                messages,
                fail_answer,
                "failed",
                itinerary_raw=itinerary,
                issues=list(dict.fromkeys([*checked.get("issues", []), *issues])),
                plan=plan,
                memory_run=memory_run,
                run_end_fields=_run_end_fields(
                    "failed",
                    step,
                    guard,
                    stop_reason="unsolvable_closure_conflict",
                    repair_attempts=repair.attempts,
                ),
            ), False
        candidate_payload = itinerary_raw if rail_errors and checked["valid"] else itinerary
        if rail_errors and checked["valid"]:
            candidate_payload, rail_errors = _include_synthesized_return_repair_base(
                candidate_payload, itinerary, rail_errors
            )
            field_errors = [*checked.get("field_errors", []), *rail_errors, *evidence_errors]
        candidate_id = candidates.save("postmap_" + uuid.uuid4().hex[:12], candidate_payload)
        rejection = {
            **checked,
            "candidate_id": candidate_id,
            "field_errors": field_errors,
            "issues": list(dict.fromkeys([*checked.get("issues", []), *[
                issue for issue in issues if issue.startswith(("rail_fact_unverified:", "route_coverage:",
                                                              "route_fact_unverified:", "constraint_unverified:",
                                                              "constraint_exceeded:", "map_coverage:"))
            ]])),
        }
        repair.rejected(rejection)
        if rail_errors and not evidence_errors and checked["valid"] and (
            (repairing and repair.should_stop())
            or _is_unfixable_demoted_rail_only(itinerary, rail_errors)
        ):
            trace.event(
                "guard_trigger",
                kind="repair",
                code="RAIL_FACTS_DEMOTED",
                detail="铁路字段修正已达上限；保留草稿其余部分，未核验班次未能通过最终核验（终态记为 failed）",
            )
            return _finish(
                trace,
                messages,
                itinerary.get("answer"),
                "failed",
                itinerary_raw=itinerary,
                issues=issues,
                plan=plan,
                memory_run=memory_run,
                run_end_fields=_run_end_fields("failed", step, guard, repair_attempts=repair.attempts),
            ), False
        candidates.restrict_repair(candidate_id, repair.errors)
        messages.append(
            {
                "role": "user", "name": "internal_feedback",
                "content": (
                    "最终校验发现字段冲突；只修正指出的字段。对于铁路资料，必须从本轮查询结果选择同一条候选，"
                    "保持日期、方向、车站、车次、席别、发到时刻、历时和票价全部一致，禁止把不同候选拼在一起。"
                    + RAIL_REPAIR_GUIDANCE
                    + "若没有一条候选能匹配，就将对应事实标为 inference/knowledge、清空未核实的车次/时刻/票价/耗时，"
                    "并写入 unconfirmed；不得保留 tool 来源。保持其他已核验路线和行程字段不变。"
                ),
            }
        )
        trace.event(
            "guard_trigger",
            kind="repair",
            code="FACT_EVIDENCE_INVALID" if rail_errors and checked["valid"] else "POST_MAP_INVALID",
            detail="最终证据或排期检查未通过，进入有限字段修正",
        )
        return None, False
    if guard.repair_enabled and getattr(provider, "supports_itinerary_review", False) and settings.ollama_quality_review_rounds:
        from agent.itinerary.review import refine_itinerary

        research_evidence = []

        async def evaluate_quality_change(proposal: dict) -> tuple[dict, list[str], bool]:
            mapped = await _complete_itinerary_map(proposal, messages, registry, trace, guard, step)
            updated, updated_issues = finalize_output(mapped, messages, render_answer=True)
            validation = check_itinerary(updated, query=query, messages=messages, require_experience=True)
            return updated, updated_issues, validation["valid"]

        before_review = deepcopy(itinerary)
        itinerary, issues = await refine_itinerary(
            itinerary, issues, query=query, provider=provider, model=model, guard=guard,
            trace=trace, evaluate=evaluate_quality_change, research_evidence=research_evidence,
        )
        if _postprocess_rejected(itinerary, issues, baseline=before_review, query=query, messages=messages,
                                 request_messages=request_messages, candidates=candidates, repair=repair, trace=trace):
            return None, False
        if itinerary.get("days") != before_review.get("days"):
            messages.append({"role": "assistant", "content": "本次质量复核后的最终安排，以此为准：" + json.dumps([
                {"date": day.get("date"), "places": [item.get("title") for item in day.get("items", [])]}
                for day in itinerary.get("days", [])
            ], ensure_ascii=False)})
    if registry.get("rollinggo__searchHotels") and guard.remaining_s() > 40:
        from agent.integrations.evidence import EvidenceExecutor
        from agent.integrations.hotels import search_hotels

        trace.event(
            "run_progress",
            phase="validating",
            label="正在核验住宿区域与房价",
            status="running",
        )
        before_hotels = deepcopy(itinerary)
        itinerary = await search_hotels(
            itinerary,
            EvidenceExecutor(registry, messages, trace=trace, guard=guard, limit=4),
            query=query,
        )
        if _postprocess_rejected(itinerary, issues, baseline=before_hotels, query=query, messages=messages,
                                 request_messages=request_messages, candidates=candidates, repair=repair, trace=trace):
            if not guard.repair_enabled:
                return fail_first_draft("post_map", itinerary, repair.errors, repair.issues)
            return None, False
    if (itinerary.get("hotel_search") or {}).get("status") != "ready":
        from agent.integrations.hotels import populate_flyai_hotel_search

        itinerary = populate_flyai_hotel_search(itinerary, messages, query=query)
    _append_rail_shift_miss_disclosure(
        itinerary,
        query=query,
        request_messages=request_messages,
    )
    _append_discovery_failure_disclosure(itinerary, plan)
    return _finish(
        trace,
        messages,
        itinerary.get("answer"),
        "submitted",
        itinerary_raw=itinerary,
        issues=issues,
        plan=plan,
        memory_run=memory_run,
        run_end_fields=_run_end_fields("submitted", step, guard, repair_attempts=repair.attempts),
    ), False


def _postprocess_rejected(
    itinerary: dict, issues: list[str], *, baseline: dict, query: str, messages: list[dict],
    request_messages: list[dict], candidates: AnswerCandidates, repair: RepairState, trace: Trace,
) -> bool:
    """Review and quote enrichment must rejoin the existing final-repair path."""
    from agent.itinerary.validation import check_itinerary

    checked = check_itinerary(itinerary, query=query, messages=messages, require_experience=True)
    schema_invalid = any(issue.startswith("schema_invalid:") for issue in checked.get("issues", []))
    if not schema_invalid:
        normalized, final_issues = finalize_output(itinerary, messages, render_answer=False)
        from agent.itinerary.pipeline import _current_source_issues
        from agent.schemas import Itinerary

        try:
            validated_itinerary = Itinerary.model_validate(normalized)
        except (TypeError, ValueError) as exc:
            schema_invalid = True
            checked = {
                "valid": False,
                "issues": [*checked.get("issues", []), f"schema_invalid: {exc}"],
                "field_errors": [
                    *checked.get("field_errors", []),
                    {"code": "schema_invalid", "path": "", "message": str(exc)},
                ],
            }
        else:
            itinerary.clear()
            itinerary.update(normalized)
            issues[:] = _current_source_issues(
                validated_itinerary, list(dict.fromkeys([*issues, *final_issues])), messages,
            )
            checked = check_itinerary(itinerary, query=query, messages=messages, require_experience=True)
    if not schema_invalid:
        issues[:] = list(dict.fromkeys([*issues, *_pending_required_rail_issues(itinerary, messages)]))
    rail_errors = [] if schema_invalid else _rail_evidence_repair_errors(
        issues, itinerary=itinerary, messages=messages, request_messages=request_messages,
    )
    errors = [*checked.get("field_errors", []), *rail_errors,
              *_final_evidence_repair_errors(issues, checked, itinerary, query=query if not schema_invalid else "")]
    if checked["valid"] and not errors:
        return False
    candidate_id = candidates.save("postprocess_" + uuid.uuid4().hex[:12], baseline if schema_invalid else itinerary)
    repair.rejected({"candidate_id": candidate_id, "field_errors": errors,
                     "issues": list(dict.fromkeys([*checked.get("issues", []), *issues]))})
    candidates.restrict_repair(candidate_id, repair.errors)
    trace.event("guard_trigger", kind="repair", code="POST_MAP_INVALID",
                detail="后置审查或报价更新未通过最终校验，保留可用草稿并进入同一纠错入口")
    return True


def _final_evidence_repair_errors(
    issues: list[str], checked: dict[str, Any], itinerary: dict | None = None, *, query: str = "",
) -> list[dict[str, Any]]:
    """Final evidence checks must use the same bounded repair entry as schema checks."""
    from agent.itinerary.constraints import requested_walking_limit_m

    itinerary = itinerary or checked.get("itinerary") or {}
    present = {error.get("code") for error in checked.get("field_errors", [])}
    errors = []
    if "constraint_exceeded: walking_limit" in issues and (limit := requested_walking_limit_m(query)) is not None:
        for day in itinerary.get("walking_coverage", []):
            if day["status"] != "exceeded" or day["limit_m"] != limit:
                continue
            distance = day["known_distance_m"]
            segments = sorted(
                (row for row in day.get("segments", []) if row.get("status") == "verified"
                 and row.get("scope") == "transfer" and row.get("to_name") and row.get("distance_m")),
                key=lambda row: row["distance_m"],
                reverse=True,
            )[:3]
            walking_segments = [{key: row[key] for key in ("from_name", "to_name", "distance_m", "evidence_id")}
                                for row in segments]
            longest = "、".join(f"{row['from_name']}→{row['to_name']} {row['distance_m']:g}米" for row in segments)
            errors.append({
                "code": "constraint_exceeded", "path": f"/days/{day['day_index']}/items",
                "actual": distance, "expected": limit,
                "walking_segments": walking_segments,
                "message": f"{day['date']} 已核验步行至少{distance:g}米，超过用户上限{limit:g}米。"
                           + (f"优先调整这些路段的相邻活动：{longest}。" if longest else "")
                           + "调整可选景点或使用已核验的其他接驳方式，保留点名地点和预订，重新核验步行总量。",
            })
    for issue in issues:
        if is_disclosed_issue(issue, itinerary):
            continue
        code = issue.split(":", 1)[0]
        if code not in {"route_coverage", "route_fact_unverified", "constraint_unverified",
                        "rail_alternative_unverified"} or code in present:
            continue
        match = re.match(r"\s*((?:transport|days)\[\d+\](?:\.\w+|\[\d+\])*)", issue.split(":", 1)[-1])
        path = "/" + re.sub(r"\[(\d+)\]", r"/\1", match[1]).replace(".", "/") if match else "/transport"
        errors.append({
            "code": code,
            "path": path,
            **({"related_paths": ["/days"]} if path == "/transport" else {}),
            "message": issue + "；只可使用已有证据或明确自由衔接窗口，不得编造核验结果或删除用户约束。",
        })
    return errors


def _include_synthesized_return_repair_base(
    raw_candidate: dict[str, Any],
    finalized: dict[str, Any],
    errors: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Add only finalizer-created pending return legs to the restricted raw draft."""
    candidate = deepcopy(raw_candidate)
    candidate_legs = candidate.get("transport")
    finalized_legs = finalized.get("transport")
    if not isinstance(candidate_legs, list) or not isinstance(finalized_legs, list):
        return candidate, errors

    aligned_errors = deepcopy(errors)
    for error in aligned_errors:
        match = re.fullmatch(r"/transport/(\d+)", str(error.get("path") or ""))
        if match is None:
            continue
        finalized_index = int(match[1])
        if finalized_index >= len(finalized_legs):
            continue
        leg = finalized_legs[finalized_index]
        if not (_is_synthesized_pending_return(leg) or _is_missing_rail_direction_placeholder(leg)):
            continue

        existing_index = next(
            (index for index, existing in enumerate(candidate_legs)
             if (_is_synthesized_pending_return(existing) or _is_missing_rail_direction_placeholder(existing))
             and existing.get("from_name") == leg.get("from_name")
             and existing.get("to_name") == leg.get("to_name")
             and existing.get("day_index") == leg.get("day_index")),
            None,
        )
        if existing_index is None:
            existing_index = len(candidate_legs)
            candidate_legs.append(deepcopy(leg))
        old_path = error["path"]
        error["path"] = f"/transport/{existing_index}"
        for option in error.get("available_candidates", []):
            change = option.get("suggested_change") or {}
            if change.get("path") == old_path:
                change["path"] = error["path"]
    return candidate, aligned_errors


def _resolved_rail_shift_targets(
    query: str,
    request_messages: list[dict[str, Any]],
) -> dict[str, dict[str, int | None]]:
    from agent.itinerary.partial_patch import (
        _apply_relative_rail_target,
        _is_rail_leg,
        _leg_depart_min,
        _parse_relative_rail_shift,
    )
    from agent.planning.intent import parse_rail_time_targets
    from agent.runtime.finalization import active_previous_itinerary

    prev = active_previous_itinerary.get()
    supplement = query.rsplit("\n本次补充：", 1)[-1].strip() if "\n本次补充：" in query else ""
    if not supplement and request_messages:
        supplement = next(
            (str(m.get("content") or "") for m in reversed(request_messages) if m.get("role") == "user"),
            "",
        )
    rel_shifts = _parse_relative_rail_shift(supplement)
    base_targets = parse_rail_time_targets(query)
    prev_legs = (
        [leg for leg in (prev.get("transport") or []) if isinstance(leg, dict) and _is_rail_leg(leg)]
        if isinstance(prev, dict)
        else []
    )
    out_dep = _leg_depart_min(prev_legs[0]) if prev_legs else None
    ret_dep = _leg_depart_min(prev_legs[-1]) if len(prev_legs) >= 2 else None
    out_target, _ = _apply_relative_rail_target(
        base_targets.get("outbound"),
        rel_shifts.get("outbound") or rel_shifts.get("any"),
        out_dep,
    )
    ret_target, _ = _apply_relative_rail_target(
        base_targets.get("return"),
        rel_shifts.get("return") or rel_shifts.get("any"),
        ret_dep,
    )
    resolved: dict[str, dict[str, int | None]] = {}
    if out_target:
        resolved["outbound"] = out_target
    if ret_target:
        resolved["return"] = ret_target
    return resolved


def _append_rail_shift_miss_disclosure(
    itinerary: dict[str, Any],
    *,
    query: str,
    request_messages: list[dict[str, Any]],
) -> None:
    from agent.itinerary.partial_patch import (
        _is_rail_leg,
        _leg_depart_min,
        _leg_train_code,
    )
    from agent.itinerary.rendering import render_itinerary_answer
    from agent.runtime.finalization import active_previous_itinerary

    prev = active_previous_itinerary.get()
    if not isinstance(prev, dict):
        return
    resolved = _resolved_rail_shift_targets(query, request_messages)
    if not resolved:
        return
    prev_legs = [leg for leg in (prev.get("transport") or []) if isinstance(leg, dict) and _is_rail_leg(leg)]
    cur_legs = [
        leg
        for leg in (itinerary.get("transport") or [])
        if isinstance(leg, dict) and _is_rail_leg(leg)
    ]
    if not prev_legs or not cur_legs:
        return

    pairs: list[tuple[str, str, dict[str, int | None], dict[str, Any], dict[str, Any]]] = []
    if "outbound" in resolved:
        pairs.append(("去程", "原去程车次", resolved["outbound"], prev_legs[0], cur_legs[0]))
    if "return" in resolved and len(prev_legs) >= 2 and len(cur_legs) >= 2:
        pairs.append(("返程", "原返程车次", resolved["return"], prev_legs[-1], cur_legs[-1]))

    unconfirmed = itinerary.setdefault("unconfirmed", [])
    if not isinstance(unconfirmed, list):
        return
    changed = False
    for label, prefix, target, p_leg, c_leg in pairs:
        p_code, c_code = _leg_train_code(p_leg), _leg_train_code(c_leg)
        p_win, c_win = str(p_leg.get("departure_window") or ""), str(c_leg.get("departure_window") or "")
        p_dep = _leg_depart_min(p_leg)
        if not (p_code and p_code == c_code and p_win == c_win and p_dep is not None):
            continue
        direction = "更早" if target.get("earlier_than") is not None else "更晚" if target.get("later_than") is not None else ""
        if not direction:
            continue
        if any(isinstance(u, str) and u.startswith(prefix) for u in unconfirmed):
            continue
        dep_hhmm = p_win.split("-", 1)[0]
        unconfirmed.append(
            f"{prefix}{p_code}（{dep_hhmm}出发）已是当前已核验车次中最适配方案，"
            f"12306暂未查到{direction}且有余票并可衔接行程的{label}车次，暂保留原车次。"
        )
        changed = True
    if changed:
        itinerary["answer"] = render_itinerary_answer(itinerary)


def _append_discovery_failure_disclosure(
    itinerary: dict[str, Any],
    plan: Any,
) -> None:
    if plan is None:
        return
    constraints = getattr(plan, "constraints", None) or {}
    note = constraints.get("discovery_failed_disclosure")
    if not isinstance(note, str) or not note.strip():
        return
    unconfirmed = itinerary.setdefault("unconfirmed", [])
    if not isinstance(unconfirmed, list) or note in unconfirmed:
        return
    unconfirmed.append(note)
    from agent.itinerary.rendering import render_itinerary_answer

    itinerary["answer"] = render_itinerary_answer(itinerary)


def _auto_select_existing_station_rail(
    itinerary: dict[str, Any],
    issues: list[str],
    *,
    query: str,
    messages: list[dict[str, Any]],
    request_messages: list[dict[str, Any]],
    render_answer: bool,
) -> tuple[dict[str, Any], list[str], dict[str, Any]] | None:
    """Select a same-station candidate only after a complete trial validation."""
    from agent.itinerary.evidence import (
        _rail_fact_evidence_id,
        _rail_station_specific,
        _user_locks_rail_selection,
    )
    from agent.itinerary.partial_patch import _clock_to_min
    from agent.itinerary.pipeline import _is_rail_budget_line, _transport_fact_date
    from agent.itinerary.rail_selection import ordered_rail_candidates
    from agent.itinerary.schedule import _is_rail_mode, _rail_fact_result_is_unique
    from agent.itinerary.validation import check_itinerary
    from agent.schemas import Itinerary, TransportItem

    if not request_messages:
        return None
    try:
        parsed = Itinerary.model_validate(itinerary)
    except (TypeError, ValueError):
        return None
    origin, destination = parsed.request_summary.origin, parsed.request_summary.destination
    if not origin or not destination or _user_locks_rail_selection(request_messages, origin, destination):
        return None
    if parsed.request_summary.budget_cny is not None:
        estimate = parsed.budget_estimate
        if not estimate or not any(
            _is_rail_budget_line(line.item)
            for line in estimate.breakdown
        ):
            return None
    shift_targets = _resolved_rail_shift_targets(query, request_messages)
    rail_leg_indices = [i for i, leg_item in enumerate(parsed.transport) if _is_rail_mode(leg_item.mode)]
    original = check_itinerary(itinerary, query=query, messages=messages)
    departure_evidence = set()
    if not original.get("valid"):
        errors = original.get("field_errors") or []
        selectable_with_rail = {
            "departure_before_activity_end",
            "self_arranged_window_conflict",
            "rail_evidence_mismatch",
            "route_coverage",
            "route_fact_unverified",
        }
        if not errors or any(error.get("code") not in selectable_with_rail for error in errors):
            return None
        departure_evidence = {
            error["evidence_id"] for error in errors if error.get("code") == "departure_before_activity_end"
            and error.get("evidence_id")
        }
    critical = ("schedule_conflict:", "constraint_exceeded:", "budget_exceeded:")
    baseline_critical = {issue for issue in issues if issue.startswith(critical)}
    result = None
    for index, leg in enumerate(parsed.transport):
        if not _is_rail_mode(leg.mode):
            continue
        travel_date = _transport_fact_date(f"transport[{index}]", leg, parsed, messages)
        if not travel_date:
            continue
        if leg.source.kind == "tool" and leg.source.tool not in (None, "rail__get-tickets"):
            continue
        evidence_id = leg.source.evidence_id
        if departure_evidence and evidence_id not in departure_evidence:
            continue
        if (
            not departure_evidence and leg.source.kind == "tool" and evidence_id
            and _rail_fact_evidence_id(leg, messages, evidence_id, travel_date, leg.from_name, leg.to_name) == evidence_id
            and _rail_fact_result_is_unique(leg, messages, evidence_id, travel_date, parsed.request_summary.travelers)
        ):
            continue
        days = [i for i, day in enumerate(parsed.days) if day.date == travel_date]
        if len(days) != 1:
            continue
        path = f"/transport/{index}"
        placeholder_station = bool(re.search(r"待选|待核验|待确认|未选", f"{leg.from_name} {leg.to_name}"))
        city_scope = placeholder_station or not (
            _rail_station_specific(leg.from_name) or _rail_station_specific(leg.to_name)
        )
        options, _ = _verified_rail_candidates_for_transport(
            path, itinerary, messages, city_scope=city_scope,
        )
        options = ordered_rail_candidates(options, request_messages)
        leg_dir_target: dict[str, int | None] | None = None
        if rail_leg_indices:
            if index == rail_leg_indices[0]:
                leg_dir_target = shift_targets.get("outbound")
            elif len(rail_leg_indices) >= 2 and index == rail_leg_indices[-1]:
                leg_dir_target = shift_targets.get("return")
        attempts = 0
        for option in options:
            change = _rail_candidate_changes(path, itinerary, [option])[0]["suggested_change"]["value"]
            if leg_dir_target:
                dep_hhmm = str(change.get("departure_window") or "").split("-", 1)[0].strip()
                cand_dep = _clock_to_min(dep_hhmm)
                earlier_than = leg_dir_target.get("earlier_than")
                later_than = leg_dir_target.get("later_than")
                if cand_dep is not None and (
                    (earlier_than is not None and cand_dep >= earlier_than)
                    or (later_than is not None and cand_dep <= later_than)
                ):
                    continue
            # The candidate lookup is exact-station; retain those place bindings.
            change["from_place_id"] = leg.from_place_id
            change["to_place_id"] = leg.to_place_id
            change["day_index"] = days[0]
            if departure_evidence and not _rail_candidate_transfer_fits(
                parsed, TransportItem.model_validate(change), messages
            ):
                continue
            if attempts >= 3:
                break
            attempts += 1
            trial = deepcopy(itinerary)
            trial["transport"][index] = change
            if departure_evidence:
                trial["unconfirmed"].append(
                    "原返程车次无法衔接日程，已按同站点的实际查询结果重新选择车次；"
                    "具体班次、时刻和票价请查看交通方案，购票前须重新确认。"
                )
            finalized, trial_issues = finalize_output(trial, messages, render_answer=render_answer)
            checked = check_itinerary(finalized, query=query, messages=messages, require_experience=True)
            if not checked.get("valid") or any(
                warning.get("code") == "budget_exceeded" for warning in checked.get("warnings", [])
            ):
                continue
            if any(issue.startswith(critical) and issue not in baseline_critical for issue in trial_issues):
                continue
            try:
                finalized_itinerary = Itinerary.model_validate(finalized)
                if city_scope:
                    trial_leg = next(
                        candidate
                        for candidate in finalized_itinerary.transport
                        if candidate.source.evidence_id == option["evidence_id"]
                        and option["train_code"] in {
                            code.upper()
                            for code in re.findall(
                                r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)",
                                candidate.summary or "",
                                re.IGNORECASE,
                            )
                        }
                    )
                else:
                    trial_leg = finalized_itinerary.transport[index]
            except (StopIteration, IndexError, TypeError, ValueError):
                continue
            evidence_id = trial_leg.source.evidence_id
            if not (
                trial_leg.source.kind == "tool"
                and evidence_id
                and _rail_fact_evidence_id(trial_leg, messages, evidence_id, travel_date,
                                           trial_leg.from_name, trial_leg.to_name) == evidence_id
                and _rail_fact_result_is_unique(trial_leg, messages, evidence_id, travel_date, parsed.request_summary.travelers)
            ):
                continue
            if (departure_evidence or not city_scope) and not _rail_candidate_transfer_fits(
                Itinerary.model_validate(finalized), trial_leg, messages
            ):
                continue
            itinerary, issues, result = finalized, trial_issues, checked
            parsed = Itinerary.model_validate(itinerary)
            break
    return (itinerary, issues, result) if result is not None else None


async def _auto_select_changed_station_rail(
    itinerary: dict[str, Any],
    issues: list[str],
    *,
    query: str,
    messages: list[dict[str, Any]],
    request_messages: list[dict[str, Any]],
    registry: UnifiedRegistry,
    trace: Trace,
    guard: RunGuard,
    step: int,
    render_answer: bool,
) -> tuple[dict[str, Any], list[str], dict[str, Any]] | None:
    """Try a destination-city station change on a mapped, isolated draft."""
    from agent.itinerary.evidence import (
        _rail_fact_evidence_id,
        _rail_station_key,
        _user_locks_rail_selection,
    )
    from agent.itinerary.pipeline import (
        _MISSING_RAIL_DIRECTION_NOTE,
        _is_rail_budget_line,
        _rail_scope_for_fact,
        _transport_fact_date,
    )
    from agent.itinerary.rail_selection import ordered_rail_candidates
    from agent.itinerary.schedule import _is_rail_mode, _rail_fact_result_is_unique
    from agent.itinerary.validation import check_itinerary
    from agent.schemas import Itinerary

    if not request_messages or guard.remaining_s() < 65:
        return None
    if not registry.get("data__amap_geocode") or not registry.get("data__amap_route"):
        return None
    try:
        parsed = Itinerary.model_validate(itinerary)
    except (TypeError, ValueError):
        return None
    request = parsed.request_summary
    if not request.origin or not request.destination or _user_locks_rail_selection(
        request_messages, request.origin, request.destination
    ):
        return None
    if request.budget_cny is not None and (
        not parsed.budget_estimate or not any(
            _is_rail_budget_line(line.item)
            for line in parsed.budget_estimate.breakdown
        )
    ):
        return None
    if not check_itinerary(itinerary, query=query, messages=messages).get("valid"):
        return None
    critical = ("schedule_conflict:", "constraint_exceeded:", "budget_exceeded:")
    baseline_critical = {issue for issue in issues if issue.startswith(critical)}
    attempts = 0
    for index, leg in enumerate(parsed.transport):
        if not _is_rail_mode(leg.mode) or leg.source.tool not in (None, "rail__get-tickets"):
            continue
        date = _transport_fact_date(f"transport[{index}]", leg, parsed, messages)
        scope = _rail_scope_for_fact(parsed, leg, messages)
        if not date or scope not in {(request.origin, request.destination), (request.destination, request.origin)}:
            continue
        evidence_id = leg.source.evidence_id
        if (
            leg.source.kind == "tool" and evidence_id
            and _rail_fact_evidence_id(leg, messages, evidence_id, date, *scope) == evidence_id
            and _rail_fact_result_is_unique(leg, messages, evidence_id, date, request.travelers)
        ):
            continue
        day_indexes = [i for i, day in enumerate(parsed.days) if day.date == date]
        scoped = _city_scope_copy(f"/transport/{index}", itinerary)
        if len(day_indexes) != 1 or scoped is None:
            continue
        options, _ = _verified_rail_candidates_for_transport(
            f"/transport/{index}", scoped, messages, city_scope=True,
        )
        options = ordered_rail_candidates(options, request_messages)
        inbound = scope == (request.origin, request.destination)
        old_station = leg.to_name if inbound else leg.from_name
        for option in options:
            same_origin_city_station = (
                _rail_station_key(option["from_station"]) == _rail_station_key(leg.from_name)
                if inbound else _rail_station_key(option["to_station"]) == _rail_station_key(leg.to_name)
            )
            if (
                leg.source.kind == "knowledge"
                and leg.source.note == _MISSING_RAIL_DIRECTION_NOTE
                and _rail_station_key(leg.from_name if inbound else leg.to_name)
                == _rail_station_key(request.origin)
            ):
                same_origin_city_station = True
            new_station = option["to_station"] if inbound else option["from_station"]
            if not same_origin_city_station or _rail_station_key(new_station) == _rail_station_key(old_station):
                continue
            if attempts >= 2 or guard.remaining_s() < 65:
                return None
            affected = [
                (i, other) for i, other in enumerate(parsed.transport)
                if i != index and other.day_index == day_indexes[0]
                and not _is_rail_mode(other.mode)
                and _rail_station_key(other.from_name if inbound else other.to_name) == _rail_station_key(old_station)
            ]
            if any(not (other.source.note or "").startswith(("查询返回 ", "系统识别的待查询路段"))
                   for _, other in affected):
                continue
            attempts += 1
            trial = deepcopy(itinerary)
            if leg.source.kind == "knowledge" and leg.source.note == _MISSING_RAIL_DIRECTION_NOTE:
                pending_note = f"{'去程' if inbound else '返程'}铁路尚未选择可核验的车次和车站，具体接驳待确认。"
                trial["unconfirmed"] = [
                    note for note in trial.get("unconfirmed") or [] if note != pending_note
                ]
            change = _rail_candidate_changes(f"/transport/{index}", itinerary, [option])[0]["suggested_change"]["value"]
            change["day_index"] = day_indexes[0]
            trial["transport"][index] = change
            removed = {i for i, _ in affected}
            trial["transport"] = [item for i, item in enumerate(trial["transport"]) if i not in removed]
            trial["transport_coverage"] = []
            trial_messages = deepcopy(messages)
            mapped = await _complete_itinerary_map(trial, trial_messages, registry, trace, guard, step)
            finalized, trial_issues = finalize_output(mapped, trial_messages, render_answer=render_answer)
            checked = check_itinerary(finalized, query=query, messages=trial_messages)
            if not checked.get("valid") or any(
                warning.get("code") == "budget_exceeded" for warning in checked.get("warnings", [])
            ) or any(issue.startswith(critical) and issue not in baseline_critical for issue in trial_issues):
                continue
            try:
                trial_itinerary = Itinerary.model_validate(finalized)
            except (TypeError, ValueError):
                continue
            previous_places = {place_id for day in parsed.days for item in day.items for place_id in item.place_ids}
            current_places = {place_id for day in trial_itinerary.days for item in day.items for place_id in item.place_ids}
            if not previous_places.issubset(current_places):
                continue
            selected = [
                item for item in trial_itinerary.transport
                if item.source.kind == "tool" and item.source.evidence_id == option["evidence_id"]
                and item.day_index == day_indexes[0]
                and option["train_code"] in {
                    code.upper() for code in re.findall(
                        r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", item.summary or "", re.IGNORECASE
                    )
                }
            ]
            if len(selected) != 1 or not (
                _rail_fact_evidence_id(selected[0], trial_messages, option["evidence_id"], date, *scope) == option["evidence_id"]
                and _rail_fact_result_is_unique(selected[0], trial_messages, option["evidence_id"], date, request.travelers)
                and _rail_candidate_transfer_fits(trial_itinerary, selected[0], trial_messages)
            ):
                continue
            messages.extend(trial_messages[len(messages):])
            return finalized, trial_issues, checked
    return None


def _refresh_rail_repair_errors(
    data: dict[str, Any],
    *,
    candidates: AnswerCandidates,
    messages: list[dict[str, Any]],
    render_answer: bool,
    request_messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Keep railway mismatches current when a later validator reports other errors."""
    candidate_id = data.get("candidate_id")
    candidate = candidates.payloads.get(candidate_id) if isinstance(candidate_id, str) else None
    if candidate is None:
        return data

    rail_call_ids = {
        call.get("id")
        for message in messages
        for call in message.get("tool_calls", [])
        if isinstance(call, dict)
        and call.get("function", {}).get("name") == "rail__get-tickets"
        and isinstance(call.get("id"), str)
    }
    rail_messages = []
    for message in messages:
        if is_user_request(message) or (
            message.get("role") == "tool"
            and message.get("tool_call_id") in rail_call_ids
        ):
            rail_messages.append(message)
        elif message.get("role") == "assistant" and message.get("tool_calls"):
            rail_calls = [
                call for call in message["tool_calls"]
                if isinstance(call, dict)
                and call.get("function", {}).get("name") == "rail__get-tickets"
            ]
            if rail_calls:
                rail_messages.append({**message, "tool_calls": rail_calls})

    try:
        _finalized, issues = finalize_output(
            candidate, rail_messages, render_answer=render_answer
        )
    except (TypeError, ValueError, ValidationError):
        return data

    current_rail_errors = _rail_evidence_repair_errors(
        issues, itinerary=_finalized, messages=rail_messages, request_messages=request_messages,
        raw_itinerary=candidate,
    )
    refreshed = dict(data)
    existing_errors = data.get("field_errors")
    non_rail_errors = [
        error for error in existing_errors or []
        if isinstance(error, dict) and error.get("code") != "rail_evidence_mismatch"
    ]
    refreshed["field_errors"] = [*non_rail_errors, *current_rail_errors]

    existing_issues = data.get("issues")
    non_rail_issues = [
        issue for issue in existing_issues or []
        if isinstance(issue, str) and not issue.startswith("rail_fact_unverified:")
    ]
    refreshed["issues"] = list(dict.fromkeys([
        *non_rail_issues,
        *(issue for issue in issues if issue.startswith("rail_fact_unverified:")),
    ]))
    return refreshed


async def _safe_duplicate_activity_downgrade(
    candidate: dict[str, Any] | None,
    *,
    query: str,
    messages: list[dict],
    render_answer: bool,
    prior_errors: list[dict[str, Any]],
    registry: UnifiedRegistry,
    trace: Trace,
    guard: RunGuard,
    step: int,
) -> tuple[dict[str, Any], list[str]] | None:
    """Apply only a fresh server-generated rest suggestion after bounded repair fails."""
    if candidate is None or _explicit_repeat_visit(query):
        return None
    duplicate_errors = [
        error for error in prior_errors if error.get("code") == "duplicate_activity"
    ]
    if len(duplicate_errors) != 1 or any(
        error.get("code") not in {
            "duplicate_activity", "day_too_long", "rail_evidence_mismatch"
        }
        for error in prior_errors
    ):
        return None

    from agent.itinerary.validation import check_itinerary
    from agent.schemas import Itinerary

    current_check = check_itinerary(candidate, query=query, messages=messages, require_answer_structure=False)
    current_errors = current_check.get("field_errors", [])
    fresh_errors = [
        error for error in current_errors
        if error.get("code") == "duplicate_activity"
    ]
    if (
        len(fresh_errors) != 1
        or any(
            error.get("code") not in {"duplicate_activity", "day_too_long"}
            for error in current_errors
        )
    ):
        return None
    fresh = fresh_errors[0]
    if fresh.get("path") != duplicate_errors[0].get("path"):
        return None
    suggestions = fresh.get("suggested_changes") or []
    if len(suggestions) != 1 or not isinstance(suggestions[0], dict):
        return None
    suggestion = suggestions[0]
    path, replacement = suggestion.get("path"), suggestion.get("value")
    match = re.fullmatch(r"/days/(\d+)/items/(\d+)", str(path))
    if match is None or not isinstance(replacement, dict):
        return None
    day_index, item_index = map(int, match.groups())
    days = candidate.get("days")
    if not isinstance(days, list) or day_index >= len(days):
        return None
    items = days[day_index].get("items") if isinstance(days[day_index], dict) else None
    if not isinstance(items, list) or item_index >= len(items):
        return None
    original = items[item_index]
    if not isinstance(original, dict) or fresh.get("path") != f"{path}/title":
        return None
    if replacement.get("title") != "自由活动/休息" or replacement.get("kind") != "rest":
        return None
    mutable = {"title", "kind", "fixed_time", "tips", "geo", "place_ids", "source"}
    if any(
        original.get(key) != replacement.get(key)
        for key in (original.keys() | replacement.keys()) - mutable
    ):
        return None
    if (
        replacement.get("fixed_time") is not False
        or replacement.get("geo") is not None
        or replacement.get("place_ids") != []
        or not isinstance(replacement.get("tips"), str)
        or not isinstance(replacement.get("source"), dict)
        or replacement["source"].get("kind") != "inference"
    ):
        return None
    if _explicit_day_place_request(
        query,
        original.get("title", ""),
        day_index,
        str(days[day_index].get("date", "")),
    ):
        return None

    modified = json.loads(json.dumps(candidate, ensure_ascii=False))
    modified["days"][day_index]["items"][item_index] = replacement
    try:
        normalized = Itinerary.model_validate(modified).model_dump(mode="json")
    except ValidationError:
        return None
    mapped = await _complete_itinerary_map(
        normalized, messages, registry, trace, guard, step
    )
    finalized, issues = finalize_output(
        mapped, messages, render_answer=render_answer
    )
    shortened = _shorten_day_overages_from_suggestions(
        finalized, query=query, messages=messages
    )
    if shortened is None:
        return None
    if shortened is not finalized:
        finalized, final_issues = finalize_output(
            shortened, messages, render_answer=render_answer
        )
        issues = list(dict.fromkeys([*issues, *final_issues]))
    checked = check_itinerary(finalized, query=query, messages=messages)
    remaining_rail_errors = _rail_evidence_repair_errors(
        issues, itinerary=finalized, messages=messages
    )
    had_rail_errors = any(
        error.get("code") == "rail_evidence_mismatch" for error in prior_errors
    )
    has_demoted_rail_issue = any(
        issue.startswith("rail_fact_unverified:") for issue in issues
    )
    if (
        not checked.get("valid")
        or (had_rail_errors and (not remaining_rail_errors or not has_demoted_rail_issue))
    ):
        trace.event(
            "guard_trigger",
            kind="repair",
            code="DUPLICATE_ACTIVITY_DEMOTION_POSTCHECK",
            errors=[error.get("code") for error in checked.get("field_errors", [])],
            issue_count=len(issues),
        )
        return None
    if any(error.get("code") == "duplicate_activity" for error in checked.get("field_errors", [])):
        return None
    from agent.planning.requests import missing_requested_places

    if missing_requested_places(query, finalized):
        return None
    return finalized, issues


_EXPLICIT_DURATION_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"半(?:个)?小时|半天|半日|全天|整天|整日|"
    r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+)"
    r"(?:个)?(?:半)?\s*(?:小时|钟头|分钟|分|刻钟)(?:半)?|"
    r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+)"
    r"(?:个)?(?:整)?(?:天|日)(?:半)?"
    r")(?![A-Za-z0-9])"
)


def _parse_explicit_duration_minutes(value: str) -> int | None:
    """Parse one common Chinese or numeric activity-duration expression."""
    normalized = re.sub(r"\s+", "", value)
    if _EXPLICIT_DURATION_PATTERN.fullmatch(normalized) is None:
        return None
    if normalized in {"半天", "半日"}:
        return 12 * 60
    if normalized in {"全天", "整天", "整日"}:
        return 24 * 60
    if normalized.startswith("半"):
        if "小时" in normalized:
            return 30
        if "刻钟" in normalized:
            return 8

    number_pattern = re.compile(
        r"^(?P<number>\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百]+)"
        r"(?:个)?(?P<half>半)?(?:整)?"
    )
    number_match = number_pattern.match(normalized)
    if number_match is None:
        return None
    raw_number = number_match.group("number")
    if raw_number[0].isdigit():
        number = float(raw_number)
    else:
        digits = {
            "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3,
            "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
        }
        number = 0
        current = 0
        for character in raw_number:
            if character in digits:
                current = digits[character]
            elif character == "十":
                number += (current or 1) * 10
                current = 0
            elif character == "百":
                number += (current or 1) * 100
                current = 0
        number += current

    unit = next(
        (unit for unit in ("分钟", "钟头", "小时", "刻钟", "天", "日", "分") if unit in normalized),
        None,
    )
    if unit is None:
        return None
    unit_minutes = {
        "分钟": 1, "分": 1, "刻钟": 15, "小时": 60, "钟头": 60,
        "天": 24 * 60, "日": 24 * 60,
    }[unit]
    minutes = number * unit_minutes
    if number_match.group("half") or normalized.endswith("半"):
        minutes += unit_minutes / 2
    return math.ceil(minutes)


def _shorten_day_overages_from_suggestions(
    itinerary: dict[str, Any],
    *,
    query: str,
    messages: list[dict[str, Any]] | None = None,
    max_changes: int = 12,
) -> dict[str, Any] | None:
    """Use the shared safe cutter, preserving latest explicit duration requirements."""
    from agent.itinerary.validation import (
        _contains_title,
        _day_limit_candidate_improves,
        _fixed_title_variants,
        apply_safe_day_limit_repairs,
        check_itinerary,
        time_range,
    )

    result = json.loads(json.dumps(itinerary, ensure_ascii=False))
    request_texts = [query]
    for message in messages or []:
        content = message.get("content")
        if not is_user_request(message):
            continue
        request_texts.append(content)
    request_texts = list(dict.fromkeys(text for text in request_texts if text))
    def latest_requested_duration(item: dict[str, Any]) -> int | None:
        from agent.maps.places import activity_places

        title = str(item.get("title") or "")
        variants = list(_fixed_title_variants(title))
        for place in activity_places(title, str(item.get("kind") or "activity")):
            variants.extend(_fixed_title_variants(place))
        variants = tuple(dict.fromkeys(variants))
        if not variants:
            return None
        latest_duration = None
        for text in request_texts:
            sentence_start = 0
            sentence_ends = [
                match.start() for match in re.finditer(r"[。.!?！？；;\r\n]", text)
            ]
            for sentence_end in [*sentence_ends, len(text)]:
                sentence = text[sentence_start:sentence_end]
                if _contains_title(sentence, variants):
                    duration_matches = list(_EXPLICIT_DURATION_PATTERN.finditer(sentence))
                    for duration_match in duration_matches:
                        duration_text = duration_match.group()
                        prefix = sentence[:duration_match.start()].rstrip()
                        suffix = sentence[duration_match.end():]
                        if (
                            re.search(r"(?:天|日)", duration_text)
                            and re.match(r"(?:游|行程|旅行|之旅)", suffix)
                            and not re.search(
                                r"(?:停留|游览|游玩|逗留|待|玩|安排)"
                                r"[\u4e00-\u9fff]{0,8}$",
                                prefix,
                            )
                        ):
                            continue
                        if re.search(
                            r"(?:取消|不再|不要|不需要|无需|不含|不安排|不想|不是)"
                            r"\s*(?:停留|游览|逗留|安排|要求)?\s*$",
                            prefix,
                        ):
                            continue
                        parsed = _parse_explicit_duration_minutes(duration_text)
                        if parsed is not None:
                            latest_duration = parsed
                sentence_start = sentence_end + (sentence_end < len(text))
        return latest_duration

    passthrough_codes = {
        "duplicate_activity", "day_too_long", "daily_sight_count",
        "daily_sight_count_over_constrained",
    }
    before = check_itinerary(result, query=query, messages=messages).get("field_errors", [])
    if any(error.get("code") not in passthrough_codes for error in before):
        return None
    overlong_days = [error for error in before if error.get("code") == "day_too_long"]
    if not overlong_days:
        return itinerary

    result = apply_safe_day_limit_repairs(result, request_text=query)
    changes = 0
    for old_day, new_day in zip(itinerary["days"], result["days"], strict=True):
        for original, changed in zip(old_day["items"], new_day["items"], strict=True):
            if original.get("time_slot") == changed.get("time_slot"):
                continue
            changes += 1
            requested = latest_requested_duration(original)
            interval = time_range(str(changed.get("time_slot") or ""))
            if interval is None or requested is not None and interval[1] - interval[0] < requested:
                return None
    if not changes or changes > max_changes:
        return None
    after = check_itinerary(result, query=query, messages=messages).get("field_errors", [])
    if any(error.get("code") == "day_too_long" for error in after):
        return None
    if not all(_day_limit_candidate_improves(before, after, error["path"]) for error in overlong_days):
        return None
    return result


async def _finish_repair_limit(
    *,
    query: str,
    messages: list[dict],
    candidates: AnswerCandidates,
    repair: RepairState,
    registry: UnifiedRegistry,
    trace: Trace,
    guard: RunGuard,
    step: int,
    plan: TaskPlan | None,
    memory_run: _MemoryRun | None,
    provider: LLMProvider,
) -> dict | None:
    """Return a strictly revalidated partial candidate after repairs stop."""
    repeated_transfer_paths = repair.repeated_manual_transfer_conflict_paths()
    if guard is not None and (not guard.recovery.can_request() or repeated_transfer_paths):
        from agent.itinerary.manual_transfers import apply_manual_transfer_fallback
        from agent.itinerary.validation import check_itinerary
        from agent.schemas import Itinerary

        for candidate in reversed(list(candidates.payloads.values())):
            try:
                current = check_itinerary(candidate, query=query, messages=messages, require_experience=True)
                current_window_paths = {
                    error["path"] for error in current.get("field_errors", [])
                    if error.get("code") == "self_arranged_window_conflict"
                    and isinstance(error.get("path"), str)
                }
                conflict_paths = (
                    current_window_paths & repeated_transfer_paths if repeated_transfer_paths
                    else current_window_paths if not guard.recovery.can_request()
                    else set()
                )
                fallback = apply_manual_transfer_fallback(candidate, messages, conflict_paths=conflict_paths)
            except (TypeError, ValueError):
                continue
            background_errors = repair.retained_errors or repair.errors
            if any(error.get("code") == "duplicate_activity" for error in background_errors):
                safe = await _safe_duplicate_activity_downgrade(
                    candidate, query=query, messages=messages, render_answer=True, prior_errors=background_errors,
                    registry=registry, trace=trace, guard=guard, step=step,
                )
                if safe is not None:
                    fallback, _ = safe
                    fallback = apply_manual_transfer_fallback(fallback, messages, conflict_paths=conflict_paths)
            finalized, issues = finalize_output(fallback, messages, render_answer=True)
            checked = check_itinerary(finalized, query=query, messages=messages, require_experience=True)
            retained_fact_issues = [issue for issue in repair.candidate_issues
                                    if issue.startswith(("rail_fact_unverified:", "rail_alternative_unverified:",
                                                         "route_fact_unverified:"))]
            from agent.itinerary.pipeline import _current_source_issues

            try:
                validated_finalized = Itinerary.model_validate(finalized)
            except (TypeError, ValueError):
                continue
            residual = _current_source_issues(
                validated_finalized,
                list(dict.fromkeys([*issues, *checked.get("issues", []), *retained_fact_issues])), messages,
            )
            blocking = [issue for issue in residual if not is_disclosed_issue(issue, finalized)
                        and not issue.startswith(("budget_party_total_corrected:", "budget_total_corrected:",
                                                  "budget_lodging_removed:", "budget_reserve_reduced:"))]
            status = ("timeout" if guard.recovery.stop_reason == "REPAIR_TIMEOUT" else
                      "budget_exceeded" if guard.recovery.stop_reason == "REPAIR_BUDGET" else
                      "failed" if blocking else "submitted")
            guard.recovery.stop_reason = guard.recovery.stop_reason or "RECOVERY_LIMIT"
            manual_handoff = bool(conflict_paths)
            trace.event(
                "guard_trigger", kind="recovery",
                code="REPEATED_TRANSFER_WINDOW_MANUAL_HANDOFF" if manual_handoff else "RECOVERY_LIMIT",
                recovery_attempts=guard.recovery.attempts,
                detail=("重复接驳窗口冲突已降级为保留起终点的待确认事项；最终候选已重新完整校验。"
                        if manual_handoff else "自动纠错总额已用尽；保留已完成部分，未细化的本地接驳按具体路段披露，继续保留所有事实与排期冲突"),
            )
            answer = finalized.get("answer")
            if status != "submitted":
                answer = repair.explanation(guard.recovery.stop_reason)
            return _finish(trace, messages, answer, status, itinerary_raw=finalized,
                           issues=residual, plan=plan, memory_run=memory_run,
                           run_end_fields=_run_end_fields(status, step, guard))
        return None
    if repair.budget_fallback is not None:
        return _finish_budget_repair_fallback(
            query=query,
            messages=messages,
            repair=repair,
            trace=trace,
            guard=guard,
            step=step,
            plan=plan,
            memory_run=memory_run,
            render_answer=getattr(provider, "name", "") == "ollama",
        )
    candidate = candidates.payloads.get(repair.candidate_id or "")
    if candidate is None or not repair.errors:
        trace.event(
            "guard_trigger",
            kind="repair",
            code="REPAIR_LIMIT_SKIPPED",
            detail=(
                f"candidate_missing={candidate is None} "
                f"errors={sorted({e.get('code') for e in repair.errors if e.get('code')})}"
            ),
        )
        return None
    if all(error.get("code") in {"route_coverage", "constraint_unverified"} for error in repair.errors):
        from agent.itinerary.validation import check_itinerary
        from agent.schemas import Itinerary

        finalized, issues = finalize_output(candidate, messages, render_answer=getattr(provider, "name", "") == "ollama")
        try:
            Itinerary.model_validate(finalized)
        except (TypeError, ValueError):
            return None
        checked = check_itinerary(finalized, query=query, messages=messages)
        residual = list(dict.fromkeys([*issues, *checked.get("issues", [])]))
        return _finish(
            trace, messages, finalized.get("answer"), "failed" if residual else "submitted",
            itinerary_raw=finalized, issues=residual, plan=plan, memory_run=memory_run,
            run_end_fields=_run_end_fields("failed" if residual else "submitted", step, guard,
                                           repair_attempts=repair.attempts),
        )
    allowed_codes = {
        "duplicate_activity",
        "day_too_long",
        "rail_evidence_mismatch",
        # 每日景点数只是内容配额，不该因为修不动就整轮判 loop：
        # 保留已核验交通与其余安排、以 partial 收场，比丢掉整份行程好。
        "daily_sight_count",
        # 超额且无可降级候选（全是点名/固定项）属过约束：行程本身有效，
        # 应以 partial 收场并把"保留哪几个"留给用户确认，而非反复重排。
        "daily_sight_count_over_constrained",
        # 路线距离与直线距离不符属于地点身份/来源质量问题：模型无法通过重排修正，
        # 反复生成只会循环；保留行程并标注待核验更诚实。
        "route_distance_inconsistent",
    }
    if any(error.get("code") not in allowed_codes for error in repair.errors):
        return None

    render_answer = getattr(provider, "name", "") == "ollama"
    fallback = None
    if any(error.get("code") == "duplicate_activity" for error in repair.errors):
        fallback = await _safe_duplicate_activity_downgrade(
            candidate,
            query=query,
            messages=messages,
            render_answer=render_answer,
            prior_errors=repair.errors,
            registry=registry,
            trace=trace,
            guard=guard,
            step=step,
        )
        if fallback is None:
            return None
        itinerary, issues = fallback
        trace.event(
            "guard_trigger",
            kind="repair",
            code="DUPLICATE_ACTIVITY_DEMOTED",
            detail="修订停止后，仅将服务端重新校验确认的后续重复时段改为休息，并完整复核行程",
        )
    else:
        finalized, issues = finalize_output(
            candidate, messages, render_answer=render_answer
        )
        route_downgraded = False
        if any(error.get("code") == "route_distance_inconsistent" for error in repair.errors):
            from agent.itinerary.routes import _demote_inconsistent_amap_route_facts
            from agent.schemas import Itinerary

            try:
                route_trial = Itinerary.model_validate(finalized)
            except (TypeError, ValueError):
                return None
            route_issues: list[str] = []
            route_downgraded = _demote_inconsistent_amap_route_facts(route_trial, route_issues)
            if route_downgraded:
                finalized, issues = finalize_output(
                    route_trial.model_dump(mode="json"), messages, render_answer=render_answer
                )
                issues = list(dict.fromkeys([*issues, *route_issues]))
        shortened = _shorten_day_overages_from_suggestions(
            finalized, query=query, messages=messages
        )
        if shortened is None:
            return None
        if shortened is not finalized:
            finalized, final_issues = finalize_output(
                shortened, messages, render_answer=render_answer
            )
            issues = list(dict.fromkeys([*issues, *final_issues]))
        from agent.itinerary.validation import check_itinerary

        checked = check_itinerary(finalized, query=query, messages=messages)
        current_rail_errors = _rail_evidence_repair_errors(
            issues, itinerary=finalized, messages=messages
        )
        has_prior_rail_errors = any(
            error.get("code") == "rail_evidence_mismatch"
            for error in repair.errors
        )
        residual = {
            error.get("code")
            for error in (checked.get("field_errors") or [])
            if error.get("code")
        }
        # 只剩"每日景点配额"类错误时，行程本身仍可用：超额部分已全部带定位证据
        # 或为用户点名，按策略一个都不能删。此时以 partial 收场并写明冲突，
        # 比丢掉整份行程（loop）更符合用户利益。
        quota_codes = {
            "daily_sight_count",
            "daily_sight_count_over_constrained",
            # 地点身份/来源质量类：重排不会改善，保留并标注比循环更诚实。
            "route_distance_inconsistent",
        }
        if checked.get("valid") and not residual:
            # 修订到最后一轮时计划其实已经合法（例如日程过长已被压平）。
            # 此时不该因为"没有铁路错误可降级"而把整份行程丢掉。
            trace.event(
                "guard_trigger",
                kind="repair",
                code="REPAIR_LIMIT_RECOVERED",
                detail="修订末轮计划已通过校验，直接以该版本收场",
            )
        elif residual and residual <= quota_codes:
            from agent.planning.requests import daily_sight_count_bounds

            note = "行程尚有待确认的校验问题：" + "；".join(
                str(error.get("message") or error.get("code"))
                for error in checked.get("field_errors", [])
                if error.get("code") in residual
            )
            unconfirmed = finalized.setdefault("unconfirmed", [])
            if isinstance(unconfirmed, list) and note not in unconfirmed:
                unconfirmed.append(note)
            cap = daily_sight_count_bounds(query, explicit_maximum=True)
            if cap and (maximum := cap[1]) is not None:
                issues = list(dict.fromkeys([
                    *issues,
                    *(f"daily_sight_count: {error['message']}" for error in checked.get("field_errors", [])
                      if error.get("code") == "daily_sight_count" and error.get("actual", 0) > maximum),
                ]))
        elif checked.get("valid") and route_downgraded and not current_rail_errors:
            pass
        elif not checked.get("valid") or not has_prior_rail_errors or not current_rail_errors:
            trace.event(
                "guard_trigger",
                kind="repair",
                code="REPAIR_LIMIT_SKIPPED",
                detail=(
                    f"residual={sorted(residual)} valid={bool(checked.get('valid'))} "
                    f"prior_rail={has_prior_rail_errors} current_rail={bool(current_rail_errors)}"
                ),
            )
            return None
        from agent.planning.requests import missing_requested_places

        if missing_requested_places(query, finalized):
            return None
        itinerary = finalized
        has_unresolved_rail = any(
            issue.startswith(("rail_fact_unverified:", "rail_evidence_mismatch:"))
            for issue in issues
        )
        demote_status = "failed" if has_unresolved_rail else "submitted"
        trace.event(
            "guard_trigger",
            kind="repair",
            code="REPAIR_FACTS_DEMOTED",
            detail=(
                "修订停止后保留重新校验的草稿，未核验铁路问题未能通过最终核验（终态记为 failed）"
                if has_unresolved_rail
                else "修订停止后保留重新校验的候选，未解决的问题列为待确认"
            ),
        )

    demote_status = locals().get("demote_status", "submitted")
    return _finish(
        trace,
        messages,
        itinerary.get("answer"),
        demote_status,
        itinerary_raw=itinerary,
        issues=issues,
        plan=plan,
        memory_run=memory_run,
        run_end_fields=_run_end_fields(
            demote_status, step, guard, repair_attempts=repair.attempts
        ),
    )


def _explicit_repeat_visit(query: str) -> bool:
    return bool(re.search(
        r"复访|重游|第二次|再次(?:去|游览|参观|打卡)|再(?:去|游览|参观|打卡).{0,8}(?:一次|一遍)|"
        r"(?:两次|二次|第二天再|两天都|每天都|连续两天|分别安排|两天分别).{0,12}(?:去|游览|参观|打卡|安排|到访)|"
        r"(?:去|游览|参观|打卡|安排|到访).{0,12}(?:两次|二次|第二天再|两天都|每天都|连续两天|分别安排|两天分别)|"
        r"第一天和第二天都",
        query,
    ))


def _explicit_day_place_request(
    query: str, title: str, day_index: int, day_date: str
) -> bool:
    from agent.maps.places import activity_places, place_name_matches

    places = activity_places(title)
    clauses = re.split(r"[，,。！？；;\n]", query)
    expected_day = day_index + 1
    chinese_numbers = {
        "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
        "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
    }
    for clause in clauses:
        if not any(place_name_matches(place, clause) for place in places):
            continue
        for match in re.finditer(r"第?([一二两三四五六七八九十\d]+)[天日]", clause):
            raw_day = match.group(1)
            requested_day = int(raw_day) if raw_day.isdecimal() else chinese_numbers.get(raw_day)
            if requested_day == expected_day:
                return True
        date_match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", day_date)
        if date_match:
            year, month, day = date_match.groups()
            variants = (
                day_date,
                f"{year}年{int(month)}月{int(day)}日",
                f"{int(month)}月{int(day)}日",
            )
            if any(variant in clause for variant in variants):
                return True
    return False


PARTIAL_REASONS = {
    "max_steps": "已达到主循环步数上限",
    "loop_detected": "继续调用工具未获得新信息",
    "replan_limit": "重规划次数已达到上限",
    "budget": "已达到本次取数 token 预算边界",
}


def _partial_answer_request(
    *,
    status: str,
    messages: list[dict],
    provider: LLMProvider,
    tools: list[dict],
    context_inputs: _ContextInputs,
    trace: Trace,
    step: int,
    plan: TaskPlan | None,
    candidates: AnswerCandidates | None,
) -> tuple[list[dict], list[dict], str | None]:
    """Build the forced-finalization request; returns messages, tools, force_tool."""

    uncovered = [item.goal for item in plan.uncovered()] if plan else []
    detail = "；".join(uncovered)
    request_source_messages = (
        _budget_evidence_projection(messages) if status == "budget" else messages
    )
    if status == "budget":
        tools = [
            tool
            for tool in tools
            if (tool.get("function") or {}).get("name") == FORCE_TOOL
        ]
    request_source_messages.append(
        {
            "role": "user", "name": "internal_feedback",
            "content": (
                f"{PARTIAL_REASONS.get(status, status)}。请基于现有信息调用 submit_answer 提交部分方案，"
                "并将未确认信息如实写入 unconfirmed。"
                + (f"尚未覆盖：{detail}。" if detail else "")
            ),
        }
    )
    validate_messages(request_source_messages)
    request_messages, tools, _ = _assemble_request_context(
        request_source_messages,
        tools,
        context_inputs,
        provider,
        trace,
        step=step,
        forced_partial=True,
        candidates=candidates,
    )
    active_tool_names = {
        str((tool.get("function") or {}).get("name") or "") for tool in tools
    }
    force_tool = FORCE_TOOL if FORCE_TOOL in active_tool_names else None
    trace.event(
        "llm_request",
        step=step,
        message_count=len(request_messages),
        canonical_message_count=len(messages),
        tools_count=len(tools),
        forced_partial=True,
    )
    return request_messages, tools, force_tool


async def _apply_partial_response(
    *,
    response: LLMResponse,
    messages: list[dict],
    registry: UnifiedRegistry,
    provider: LLMProvider,
    trace: Trace,
    guard: RunGuard,
    step: int,
    plan: TaskPlan | None,
    candidates: AnswerCandidates | None,
) -> tuple[str | None, dict[str, Any] | None, list[str]]:
    """Run whatever tool calls the finalization turn produced."""

    calls = response.message.get("tool_calls") or []
    answer = response.message.get("content")
    itinerary: dict[str, Any] | None = None
    issues: list[str] = []
    if calls:
        tool_messages = await _run_tool_calls(
            calls,
            registry,
            trace,
            step,
            guard,
            plan=plan,
            block_submit=False,
            query=next(
                (item["content"] for item in messages if is_user_request(item)), ""
            ),
            candidates=candidates,
            prepare_itinerary=getattr(provider, "prepare_itinerary", None),
            messages=messages,
        )
        append_tool_turn(messages, response.message, tool_messages)
        validate_messages(messages)
        itinerary_raw = _extract_itinerary(tool_messages)
        if itinerary_raw is not None:
            itinerary_raw = await _complete_itinerary_map(
                itinerary_raw, messages, registry, trace, guard, step
            )
            itinerary, issues = finalize_output(
                itinerary_raw,
                messages,
                render_answer=getattr(provider, "name", "") == "ollama",
            )
            answer = itinerary.get("answer")
    else:
        messages.append(response.message)
    return answer, itinerary, issues


async def _force_partial_answer(
    status: str,
    messages: list[dict],
    registry: UnifiedRegistry,
    provider: LLMProvider,
    model: str,
    tools: list[dict],
    trace: Trace,
    guard: RunGuard,
    step: int,
    plan: TaskPlan | None,
    memory_run: _MemoryRun | None,
    context_inputs: _ContextInputs,
    candidates: AnswerCandidates | None = None,
) -> dict:
    """Ask the model for the best possible partial submission."""

    request_messages, tools, force_tool = _partial_answer_request(
        status=status,
        messages=messages,
        provider=provider,
        tools=tools,
        context_inputs=context_inputs,
        trace=trace,
        step=step,
        plan=plan,
        candidates=candidates,
    )
    with guard.recovery.request("forced_partial", trace) if candidates and candidates.payloads else nullcontext():
        response = await guard.wait(
            _complete_with_progress(
                provider,
                trace,
                request_messages,
                tools,
                model=model,
                temperature=settings.temperature,
                force_tool=force_tool,
                max_tokens=8_000 if status == "budget" else None,
            ),
            observer=lambda **fields: trace.event(
                "llm_attempt", phase="finalizing", step=step, **fields
            ),
        )
    guard.account(response.usage)
    calls = response.message.get("tool_calls") or []
    trace.event(
        "llm_response",
        step=step,
        latency_ms=response.latency_ms,
        has_tool_calls=bool(calls),
        usage=response.usage,
        tool_call_names=[call.get("function", {}).get("name") for call in calls],
        content_preview=(response.message.get("content") or "")[:200],
        forced_partial=True,
    )

    answer, itinerary, issues = await _apply_partial_response(
        response=response,
        messages=messages,
        registry=registry,
        provider=provider,
        trace=trace,
        guard=guard,
        step=step,
        plan=plan,
        candidates=candidates,
    )
    if status == "budget" and itinerary is None:
        return _budget_partial(trace, messages, plan, memory_run)

    terminal_status = "budget_exceeded" if status == "budget" else status
    return _finish(
        trace,
        messages,
        answer,
        terminal_status,
        itinerary_raw=itinerary,
        issues=issues,
        plan=plan,
        memory_run=memory_run,
        run_end_fields=_run_end_fields(terminal_status, step, guard),
    )


async def _maybe_replan(
    plan: TaskPlan,
    query: str,
    llm: LLMProvider,
    model: str,
    guard: RunGuard,
    trace: Trace,
    *,
    allow_model: bool = True,
    available_tools: set[str] | None = None,
) -> tuple[TaskPlan, bool]:
    return await planning_phase._maybe_replan(
        plan,
        query,
        llm,
        model,
        guard,
        trace,
        allow_model=allow_model,
        available_tools=available_tools,
        generate_plan=generate_plan,
    )


def _is_unfixable_demoted_rail_only(
    itinerary: dict[str, Any], rail_errors: list[dict[str, Any]]
) -> bool:
    """Return True when only already-demoted rail legs remain and zero verified candidates exist."""
    if not rail_errors:
        return False
    transport = itinerary.get("transport")
    if not isinstance(transport, list):
        return False
    for error in rail_errors:
        if not isinstance(error, dict) or error.get("code") != "rail_evidence_mismatch":
            return False
        if (
            error.get("available_candidates")
            or error.get("station_pair_alternatives")
            or error.get("verified_candidate")
        ):
            return False
        match = re.fullmatch(r"/transport/(\d+)", str(error.get("path") or ""))
        if not match:
            return False
        index = int(match.group(1))
        if not 0 <= index < len(transport) or not isinstance(transport[index], dict):
            return False
        leg = transport[index]
        source = leg.get("source")
        if isinstance(source, dict) and source.get("kind") == "tool":
            return False
        if (
            leg.get("departure_window") is not None
            or leg.get("duration_min") is not None
            or leg.get("fare_cny") is not None
        ):
            return False
    return True


def _is_terminal(calls: list[dict]) -> bool:
    return any(
        (call.get("function") or {}).get("name") in TERMINAL_TOOLS for call in calls
    )
