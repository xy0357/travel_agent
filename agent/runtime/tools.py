"""工具参数规整、前置守卫、并发执行和结果回填。"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from copy import deepcopy
from typing import Any
from uuid import uuid4
from weakref import WeakKeyDictionary

from agent.errors import MessageSequenceError
from agent.integrations.notes import (
    build_note_evidence,
    extract_source_fields,
    resolve_search_cards,
    select_detail_cards,
)
from agent.integrations.registry import UnifiedRegistry, parse_arguments
from agent.itinerary.evidence import defer_failed_overnight_rail
from agent.itinerary.locks import (
    invalid_fact_paths_from_errors,
    preservation_errors,
    restore_preserved_metadata,
)
from agent.itinerary.repairs import AnswerCandidates
from agent.itinerary.validation import active_validation_messages
from agent.maps.enrichment import complete_map_evidence
from agent.planning.binding import (
    _assign_plan_steps,
    _bind_weather_reference_date,
    _capture_server_handles,
    _normalize_weather_timezone,
    _trace_implicit_dependencies,
    _update_plan_step,
    entry_capability,
)
from agent.planning.models import StepStatus, TaskPlan
from agent.planning.requests import (
    active_request_query,
    compact_search_keywords,
    destination_mismatch,
    travel_research_keywords,
)
from agent.runtime import FORCE_TOOL, REVISE_TOOL, TERMINAL_TOOLS
from agent.runtime.guard import RunGuard
from agent.runtime.tool_cards import (
    build_tool_call_summary,
    build_tool_result_card,
    tool_persona,
)
from agent.runtime.trace import Trace

_active_map_messages: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "_active_map_messages", default=None
)


def build_tool_message(call_id: str, envelope_str: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": envelope_str}


def _parse_coord_pair(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, str):
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def _match_place_label(coord: tuple[float, float], places: list[dict[str, Any]]) -> str:
    best_dist = float("inf")
    best_name = ""
    lng0, lat0 = coord
    for place in places:
        if not isinstance(place, dict):
            continue
        geo = place.get("geo")
        if not isinstance(geo, dict):
            continue
        lng1, lat1 = geo.get("lng"), geo.get("lat")
        if not isinstance(lng1, (int, float)) or not isinstance(lat1, (int, float)):
            continue
        dlng, dlat = abs(float(lng1) - lng0), abs(float(lat1) - lat0)
        if dlng > 0.0008 or dlat > 0.0008:
            continue
        dist = dlng * dlng + dlat * dlat
        label = str(place.get("name") or place.get("query_name") or "").strip()
        if label and dist < best_dist:
            best_dist = dist
            best_name = label
    return best_name


def _enrich_route_display_args(
    name: str | None, args: Any, messages: list[dict[str, Any]] | None
) -> Any:
    if (
        name not in {"data__amap_route", "osm__route_details"}
        or not isinstance(args, dict)
        or not messages
    ):
        return args
    need_origin = not (args.get("origin_name") or args.get("from_name"))
    need_dest = not (args.get("destination_name") or args.get("to_name"))
    if not need_origin and not need_dest:
        return args
    origin_coord = _parse_coord_pair(args.get("origin")) if need_origin else None
    dest_coord = _parse_coord_pair(args.get("destination")) if need_dest else None
    if origin_coord is None and dest_coord is None:
        return args
    from agent.maps.places import geocode_evidence

    places = geocode_evidence(messages)
    if not places:
        return args
    display = dict(args)
    if origin_coord is not None:
        label = _match_place_label(origin_coord, places)
        if label:
            display["origin_name"] = label
    if dest_coord is not None:
        label = _match_place_label(dest_coord, places)
        if label:
            display["destination_name"] = label
    return display


def _error_envelope(
    tool: str,
    code: str,
    message: str,
    *,
    retryable: bool,
) -> str:
    """Render the single error-envelope shape used for rejected tool calls."""

    return json.dumps(
        {
            "ok": False,
            "tool": tool,
            "error": {"code": code, "message": message, "retryable": retryable},
            "meta": {},
        },
        ensure_ascii=False,
    )


async def _complete_itinerary_map(
    raw,
    messages,
    registry,
    trace,
    guard,
    step,
    *,
    execute_tool_calls: Callable[..., Awaitable[list[dict[str, Any]]]] | None = None,
    complete_evidence: Callable[..., Awaitable[dict[str, Any]]] | None = None,
):
    if not registry.get("data__amap_geocode") or not registry.get("data__amap_route"):
        return raw
    remaining = min(60.0, max(0.0, guard.remaining_s() - 5))
    if remaining < 3:
        return raw
    trace.event(
        "run_progress",
        phase="validating",
        label="正在补全地图地点和必要路线",
        status="running",
    )

    async def execute(calls):
        runner = execute_tool_calls or _run_tool_calls
        token = _active_map_messages.set(messages)
        try:
            return await runner(calls, registry, trace, step, guard)
        finally:
            _active_map_messages.reset(token)

    complete = complete_evidence or complete_map_evidence
    if complete is complete_map_evidence:
        started = time.monotonic()
        completed = await complete(
            raw,
            messages,
            execute,
            timeout_s=remaining,
            on_places=lambda preview: trace.event("map_preview", map_preview=preview),
            diagnostics_callback=lambda summary: trace.event(
                "run_progress",
                phase="validating",
                status="running",
                diagnostic_kind="map_completion",
                **summary,
            ),
        )
        if completed.get("days"):
            from agent.itinerary.pipeline import finalize_output
            from agent.itinerary.routes import _GENERATED_TRANSFER_NOTE
            from agent.itinerary.schedule import required_transport
            from agent.maps.places import queryable_place
            from agent.schemas import Itinerary

            normalized, _ = finalize_output(completed, messages)
            itinerary = Itinerary.model_validate(normalized)
            covered = {
                (row.get("day_index"), row.get("date"), row.get("from_name"), row.get("to_name"))
                for row in completed.get("transport_coverage") or []
            }
            missing = [
                row for row in required_transport(itinerary)
                if row.kind != "intercity" and row.status != "verified"
                and (row.day_index, row.date, row.from_name, row.to_name) not in covered
                and queryable_place(row.from_name) and queryable_place(row.to_name)
            ]
            reserve = min(remaining - (time.monotonic() - started), guard.remaining_s() - 5)
            if missing and reserve >= 3:
                # 最终整理可能补入活动或改变顺序；只在原预算内再补一次新增的边。
                new_ids = {row.id for row in missing}
                generated = {
                    leg.leg_id for leg in itinerary.transport
                    if leg.leg_id in new_ids and leg.source.note == _GENERATED_TRANSFER_NOTE
                }
                itinerary.transport = [leg for leg in itinerary.transport if leg.leg_id not in generated]
                itinerary.transport_coverage = [row for row in itinerary.transport_coverage if row.id not in generated]
                return await complete(itinerary.model_dump(mode="json"), messages, execute, timeout_s=reserve)
        return completed
    return await complete(raw, messages, execute, timeout_s=remaining)


_COVERAGE_REJECTED_IDS: WeakKeyDictionary[AnswerCandidates, set[str]] = WeakKeyDictionary()


def _rejection_envelope(
    *,
    name: str,
    registry: UnifiedRegistry,
    plan: TaskPlan | None,
    allowed_tools: set[str] | None,
    resolution_error: str | ValueError | None,
    mismatch: str | None,
    block_submit: bool,
    repair_enabled: bool,
) -> str | None:
    """Return the envelope that rejects a call before execution, if any.

    The pre-execution guards are ordered: phase availability, draft resolution,
    destination agreement, date preconditions and plan coverage.  ``None`` means
    the call is allowed to reach the registry.
    """

    if name == REVISE_TOOL and not repair_enabled:
        return _error_envelope(name, "REPAIR_DISABLED", "评测只校验首份行程，不运行修订。", retryable=False)
    if allowed_tools is not None and name not in allowed_tools:
        return _error_envelope(
            name,
            "TOOL_NOT_AVAILABLE_THIS_PHASE",
            # 这句话必须明确"该阶段不提供、不要重试"，否则模型会把"请先核验地点"
            # 读成"现在就去核验"，反复调用同一个被裁掉的工具直到整轮超时。
            f"本阶段不提供 {name}；地理编码已由系统按活动地点预取，直接引用已有的"
            "定位结果即可。不要在本阶段重复调用该工具，请继续提交或修订行程。",
            retryable=False,
        )
    if resolution_error:
        return _error_envelope(
            name, "CANDIDATE_INVALID", str(resolution_error), retryable=True
        )
    if mismatch:
        return _error_envelope(name, "DESTINATION_MISMATCH", mismatch, retryable=True)
    if plan is not None and _missing_required_date(registry, name, plan):
        return _error_envelope(
            name,
            "DATE_REQUIRED",
            "铁路查询必须提供实际出行日期；天气查询需使用计划中给定的参考日期",
            retryable=False,
        )
    if block_submit and name in TERMINAL_TOOLS:
        return _error_envelope(
            name,
            "COVERAGE_INCOMPLETE",
            "计划仍有未覆盖项，请补取或写入 unconfirmed 后重新提交。",
            retryable=True,
        )
    return None


def _missing_required_date(
    registry: UnifiedRegistry, name: str, plan: TaskPlan
) -> bool:
    """Rail needs a real travel date; weather also accepts the sample date."""

    capability = entry_capability(registry, name)
    if capability == "rail":
        return not plan.constraints.get("start_date")
    if capability == "weather":
        return not (
            plan.constraints.get("start_date")
            or plan.constraints.get("weather_sample_date")
        )
    return False


def _prepare_call_arguments(
    *,
    name: str,
    raw_arguments: Any,
    entry: Any,
    registry: UnifiedRegistry,
    plan: TaskPlan | None,
    query: str | None,
    candidates: AnswerCandidates | None,
    prepare_itinerary: Callable[[dict[str, Any]], dict[str, Any]] | None,
    messages: list[dict[str, Any]] | None = None,
) -> tuple[Any, str | ValueError | None]:
    """Normalize model-supplied arguments before the call is guarded or executed.

    Keyword compaction, weather date binding, draft resolution, provider
    preparation and the plan's ``unconfirmed`` notes all happen here so the
    execution path stays a straight line.  Returns ``(args, resolution_error)``.
    """

    args = parse_arguments(raw_arguments)
    if name == "rednote__search_notes" and entry is not None and isinstance(args, dict):
        properties = entry[0].parameters.get("properties", {})
        for key in ("keywords", "keyword", "query"):
            if key in properties and isinstance(args.get(key), str):
                args = {
                    **args,
                    key: compact_search_keywords(
                        args[key],
                        query=query or "",
                        destination=str(plan.constraints.get("destination") or "")
                        if plan
                        else "",
                    ),
                }
    if (
        plan is not None
        and entry is not None
        and isinstance(args, dict)
        and entry_capability(registry, name) == "weather"
    ):
        args = _bind_weather_reference_date(entry[0], args, plan)
        args = _normalize_weather_timezone(args)
    resolution_error = None
    if name == REVISE_TOOL and candidates is not None:
        try:
            args = candidates.resolve(args, query=query, messages=messages)
        except ValueError as error:
            resolution_error = error
    if name in TERMINAL_TOOLS | {"local__validate_itinerary"} and isinstance(args, dict) and not resolution_error:
        from agent.itinerary.rendering import submission_defaults

        args = submission_defaults(args, request_text=(query or "") if name == FORCE_TOOL else "")
    if name == FORCE_TOOL and candidates is not None and candidates.payloads and isinstance(args, dict):
        from agent.schemas import Itinerary

        try:
            coverage_rejected_ids = _COVERAGE_REJECTED_IDS.get(candidates, set())
            for candidate_id, candidate in reversed(list(candidates.payloads.items())):
                if candidate_id in coverage_rejected_ids and candidate_id not in candidates.repair_errors:
                    continue
                try:
                    before = Itinerary.model_validate(candidate).model_dump(mode="json")
                except (TypeError, ValueError):
                    continue
                invalid_paths = invalid_fact_paths_from_errors(candidates.repair_errors.get(candidate_id, []))
                restore_preserved_metadata(before, args, invalid_fact_paths=invalid_paths)
                after = Itinerary.model_validate(args).model_dump(mode="json")
                after["request_summary"]["preferences"] = deepcopy(before["request_summary"]["preferences"])
                args["request_summary"]["preferences"] = deepcopy(before["request_summary"]["preferences"])
                conflicts = preservation_errors(before, after, allow_route_rebuild=True, allow_budget_rebuild=True,
                                                invalid_fact_paths=invalid_paths, messages=messages)
                if conflicts:
                    from agent.itinerary.repairs import RevisionError

                    resolution_error = RevisionError("重新生成必须保留锁定事实；冲突字段："
                                                     + "、".join(error["path"] for error in conflicts), conflicts)
                break
        except (TypeError, ValueError):
            pass  # The submission schema supplies exact field errors.
    if name in TERMINAL_TOOLS and isinstance(args, dict) and not resolution_error:
        if messages:
            args = defer_failed_overnight_rail(args, messages)
        if prepare_itinerary is not None:
            args = prepare_itinerary(args)
    if plan is not None and name in TERMINAL_TOOLS and isinstance(args, dict):
        _merge_plan_unconfirmed(args, plan)
    return args, resolution_error


def _merge_plan_unconfirmed(args: dict[str, Any], plan: TaskPlan) -> None:
    """Copy plan-level caveats into the submission's ``unconfirmed`` list."""

    notes = args.get("unconfirmed")
    if not isinstance(notes, list):
        return
    for note in plan.constraints.get("research_notes", []):
        if note not in notes:
            notes.append(note)
    weather_sample_date = plan.constraints.get("weather_sample_date")
    if weather_sample_date and not plan.constraints.get("start_date"):
        weather_note = (
            f"天气参考日期为 {weather_sample_date}，这是系统随机示例，不代表已确认的行程日期；"
            "确定行期后应重新查询。"
        )
        if weather_note not in notes:
            notes.append(weather_note)
    for item in plan.steps:
        if item.status == StepStatus.deferred:
            note = item.notes
        elif item.status == StepStatus.skipped:
            note = f"{item.id}：{item.goal}未能核验；{item.notes}"
        else:
            note = ""
        if note and note not in notes:
            notes.append(note)


def _submission_destination_mismatch(
    query: str | None, name: str, args: Any
) -> str | None:
    """Reject submissions whose destination contradicts the user request."""

    if not query or name not in TERMINAL_TOOLS or not isinstance(args, dict):
        return None
    summary = args.get("request_summary")
    actual_destination = (
        str(summary.get("destination") or "") if isinstance(summary, dict) else ""
    )
    return destination_mismatch(query, actual_destination)


async def _execute_tool_envelope(
    *,
    name: str,
    args: Any,
    registry: UnifiedRegistry,
    guard: RunGuard,
    candidates: AnswerCandidates | None,
    rednote_lock: asyncio.Lock,
    run_guard: Callable[[Any, Any], Any],
    status_id: str | None = None,
) -> tuple[str, float | None]:
    """Execute one tool call and return ``(envelope_json, execution_started)``."""

    execution_started: float | None = None

    async def execute() -> str:
        nonlocal execution_started
        target = FORCE_TOOL if name == REVISE_TOOL and candidates is not None else name
        if name.startswith("rednote__"):
            async with rednote_lock:
                execution_started = time.perf_counter()
                return await registry.execute(target, args, status_id=status_id, guard_check=run_guard)
        execution_started = time.perf_counter()
        return await registry.execute(target, args, status_id=status_id, guard_check=run_guard)

    timeout_s = None
    if name == "rednote__search_notes":
        entry = registry.get(name)
        timeout_s = entry[0].timeout_s if entry is not None else 12.0

    try:
        envelope = await guard.wait(execute(), timeout_s=timeout_s)
    except TimeoutError:
        optional = name == "rednote__search_notes"
        envelope = _error_envelope(
            name,
            "OPTIONAL_SEARCH_TIMEOUT" if optional else "RUN_TIMEOUT",
            "攻略搜索超过独立时间预算，继续完成地点和路线"
            if optional
            else "任务剩余时间耗尽，工具已停止等待",
            retryable=False,
        )
    return envelope, execution_started


async def _attach_strategy_notes(
    envelope_obj: dict[str, Any],
    *,
    call_id: str,
    registry: UnifiedRegistry,
    plan: TaskPlan | None,
    trace: Trace,
    guard: RunGuard,
    step: int,
    rednote_lock: asyncio.Lock,
    run_guard: Callable[[Any, Any], Any],
    search_intent: str = "",
) -> None:
    """Resolve search cards, deep-read a couple of notes and attach the evidence."""

    detail_name = "rednote__get_note_content"
    detail_entry = registry.get(detail_name)
    destination = str(plan.constraints.get("destination") or "") if plan else ""
    card_data, card_source = await resolve_search_cards(
        envelope_obj, destination=destination
    )
    note_evidence = build_note_evidence(card_data, destination=destination)
    ranked_cards = select_detail_cards(card_data, destination=destination, limit=6,
                                       intent=search_intent, preferred_note_ids=guard.search_session.reference_note_ids)
    guard.search_session.observe(ranked_cards)
    note_evidence.update(
        {
            "card_source": card_source,
            "selected_count": 0,
            "attempted_count": 0,
            "body_success_count": 0,
            "evidence_bound_count": 0,
        }
    )
    if detail_entry is not None:
        note_evidence["detail_capability"] = "available"
        note_evidence["replacement_count"] = 0
        note_evidence["detail_status"] = "no_new_notes" if ranked_cards else "no_cards"
        note_evidence["notes"] = []
        verified = 0
        for card in ranked_cards:
            attempted = note_evidence["attempted_count"]
            if verified >= 2 or attempted >= 3 or guard.remaining_s() <= 0:
                break
            replacement = attempted >= 2
            if not guard.search_session.claim_detail(card, replacement=replacement):
                continue
            note_evidence["selected_count"] += 1
            note_evidence["attempted_count"] += 1
            note_evidence["replacement_count"] += int(replacement)
            note_trace_id = f"{call_id}:detail:{len(note_evidence['notes']) + 1}"
            source_status_id = uuid4().hex
            trace.event(
                "tool_call",
                step=step,
                call_id=note_trace_id,
                name=detail_name,
                raw_arguments={"url": card["url"]},
                implicit=True,
            )
            started = time.perf_counter()
            detail_envelope = await _read_note_detail(
                card["url"], detail_name, registry, guard, rednote_lock, run_guard,
                status_id=source_status_id,
            )
            detail_ok = detail_envelope.get("ok") is True
            note_record = extract_source_fields(
                detail_envelope.get("data") if detail_ok else "", card=card
            )
            if not detail_ok:
                note_record["source_status"] = "detail_unavailable"
                note_record["unavailable_reason"] = "source_error"
                note_record["error_code"] = (detail_envelope.get("error") or {}).get(
                    "code", "DETAIL_UNAVAILABLE"
                )
            guard.search_session.complete_detail(
                card, evidence_bound=note_record["evidence_bound"], error_code=note_record.get("error_code"),
            )
            verified += int(note_record["evidence_bound"])
            trace.event(
                "tool_result",
                step=step,
                call_id=note_trace_id,
                name=detail_name,
                kind=detail_entry[0].kind,
                ok=detail_ok,
                error_code=(detail_envelope.get("error") or {}).get("code"),
                result_chars=(detail_envelope.get("meta") or {}).get("result_chars"),
                body_available=note_record["source_status"] == "body_available",
                identity_status=note_record["identity_status"],
                evidence_bound=note_record["evidence_bound"],
                unavailable_reason=note_record["unavailable_reason"],
                replacement=replacement,
                duration_ms=int((time.perf_counter() - started) * 1000),
                implicit=True,
            )
            note_evidence["notes"].append(note_record)
        note_evidence["body_success_count"] = sum(
            note.get("source_status") == "body_available"
            for note in note_evidence["notes"]
        )
        note_evidence["evidence_bound_count"] = sum(
            note.get("evidence_bound") is True for note in note_evidence["notes"]
        )
        if note_evidence["attempted_count"]:
            note_evidence["detail_status"] = (
                "body_available"
                if note_evidence["body_success_count"]
                else "body_unavailable"
            )
    data = envelope_obj.get("data")
    if isinstance(data, dict):
        data["strategy_notes"] = note_evidence
    else:
        envelope_obj["data"] = {"search_results": data, "strategy_notes": note_evidence}


async def _read_note_detail(
    url: str,
    detail_name: str,
    registry: UnifiedRegistry,
    guard: RunGuard,
    rednote_lock: asyncio.Lock,
    run_guard: Callable[[Any, Any], Any],
    *,
    status_id: str | None = None,
) -> dict[str, Any]:
    """Deep-read one note body within its own short timeout budget."""

    attempted = False

    async def read_note() -> str:
        nonlocal attempted
        async with rednote_lock:
            if guard.search_session.stop_reason:
                return _error_envelope(detail_name, "SOURCE_UNAVAILABLE", "攻略来源已停止，本次不再读取其他笔记。", retryable=False)
            attempted = True
            return await registry.execute(
                detail_name, {"url": url}, status_id=status_id, guard_check=run_guard
            )

    try:
        from agent.integrations.evidence import restore_envelope

        entry = registry.get(detail_name)
        detail_timeout = min(entry[0].timeout_s, 45.0) if entry else 45.0
        envelope = json.loads(await guard.wait(read_note(), timeout_s=detail_timeout))
        envelope = await restore_envelope(envelope)
    except TimeoutError:
        envelope = {"ok": False, "error": {"code": "OPTIONAL_DETAIL_TIMEOUT"}}
    except (json.JSONDecodeError, TypeError, ValueError):
        envelope = {"ok": False, "error": {"code": "OPTIONAL_DETAIL_INVALID_RESULT"}}
    if attempted and status_id:
        try:
            from agent.storage.source_status import record_content_result

            record_content_result(status_id, envelope)
        except (OSError, sqlite3.Error):
            pass
    return envelope


def _trace_tool_result(
    *,
    trace: Trace,
    envelope_obj: dict[str, Any],
    entry: Any,
    name: str,
    call_id: str,
    step: int,
    data: Any,
    queued_at: float,
    execution_started: float | None,
    args: Any = None,
) -> None:
    """Emit the projected ``tool_result`` event for one executed call."""

    error_code = (envelope_obj.get("error") or {}).get("code")
    meta = envelope_obj.get("meta") or {}
    validation_rejected = (
        isinstance(data, dict)
        and name in TERMINAL_TOOLS | {"local__validate_itinerary"}
        and (data.get("accepted") is False or data.get("valid") is False)
    )
    osm_attribution = (
        envelope_obj.get("ok") is True
        and entry is not None
        and entry[0].namespace == "osm"
        and meta.get("provider_id") == "openstreetmap"
        and meta.get("attribution_url") == "https://www.openstreetmap.org/copyright"
    )
    tool_card = None if validation_rejected else build_tool_result_card(name, args, envelope_obj)
    trace.event(
        "tool_result",
        step=step,
        call_id=call_id,
        name=name,
        kind=entry[0].kind if entry else "?",
        ok=bool(envelope_obj.get("ok")) and not validation_rejected,
        error_code="ITINERARY_INVALID" if validation_rejected else error_code,
        error_message=(
            "；".join(data.get("issues", [])[:3])
            if validation_rejected
            else (envelope_obj.get("error") or {}).get("message", "")
        )[:500],
        result_chars=meta.get("result_chars"),
        **({"tool_card": tool_card} if tool_card is not None else {}),
        **({"body_available": envelope_obj.get("ok") is True and meta.get("body_available") is True}
           if name == "rednote__get_note_content" else {}),
        osm_attribution=osm_attribution,
        duration_ms=int((time.perf_counter() - execution_started) * 1000)
        if execution_started is not None
        else 0,
        queue_ms=int((execution_started - queued_at) * 1000)
        if execution_started is not None
        else 0,
    )
    if error_code in {"DUPLICATE_CALL", "APPROVAL_DENIED"}:
        trace.event(
            "guard_trigger",
            kind="tool_call",
            code=error_code,
            detail=(envelope_obj.get("error") or {}).get("message", ""),
        )


def _apply_plan_updates(
    plan: TaskPlan,
    calls: list[dict],
    tool_messages: list[dict],
    registry: UnifiedRegistry,
    trace: Trace,
    assignments: dict[str, str],
) -> None:
    """Fold tool outcomes back into the plan steps that produced them."""

    for message in tool_messages:
        envelope = json.loads(message["content"])
        step_id = assignments.get(message["tool_call_id"])
        if step_id:
            _update_plan_step(plan, step_id, envelope, trace)
        _capture_server_handles(plan, envelope)
    unmatched = [call for call in calls if str(call.get("id")) not in assignments]
    late_assignments = _assign_plan_steps(unmatched, registry, plan, trace)
    for message in tool_messages:
        step_id = late_assignments.get(message["tool_call_id"])
        if step_id:
            _update_plan_step(plan, step_id, json.loads(message["content"]), trace)
    if _extract_itinerary(tool_messages) is not None:
        for item in plan.steps:
            if item.capability == "validate":
                plan.mark(item.id, StepStatus.done, "最终提交已执行完整本地校验")
                trace.event(
                    "plan_step_update",
                    step_id=item.id,
                    status=item.status.value,
                    detail=item.notes,
                )


async def _run_tool_calls(
    calls: list[dict],
    registry: UnifiedRegistry,
    trace: Trace,
    step: int,
    guard: RunGuard,
    *,
    plan: TaskPlan | None = None,
    block_submit: bool = False,
    query: str | None = None,
    candidates: AnswerCandidates | None = None,
    prepare_itinerary: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    allowed_tools: set[str] | None = None,
    messages: list[dict[str, Any]] | None = None,
) -> list[dict]:
    """并发执行工具，但保留模型返回的调用顺序。"""

    _trace_implicit_dependencies(calls, trace, step)
    assignments = _assign_plan_steps(calls, registry, plan, trace)
    rednote_lock = asyncio.Lock()

    async def run_guard(spec, args):
        return guard.check_tool_call(spec, args)

    async def one(call: dict) -> dict:
        function = call.get("function") or {}
        call_id = call.get("id")
        name = function.get("name")
        if not call_id or not name:
            raise MessageSequenceError("I3: tool_call 必须包含 id 和 function.name")
        guard.tool_call_count += 1
        queued_at = time.perf_counter()
        execution_started: float | None = None
        raw_arguments = function.get("arguments")
        entry = registry.get(name)
        from agent.storage.source_status import _tracked

        source_status_id = uuid4().hex if entry is not None and _tracked(entry[0]) else None
        args, resolution_error = _prepare_call_arguments(
            name=name,
            raw_arguments=raw_arguments,
            entry=entry,
            registry=registry,
            plan=plan,
            query=query,
            candidates=candidates,
            prepare_itinerary=prepare_itinerary,
            messages=messages,
        )
        search_rejection = None
        if name == "rednote__search_notes" and entry is not None and isinstance(args, dict):
            original = parse_arguments(raw_arguments)
            for key in ("keywords", "keyword", "query"):
                if key not in entry[0].parameters.get("properties", {}) or not isinstance(args.get(key), str):
                    continue
                if guard.search_session.no_gain >= 2 or guard.search_session.stop_reason:
                    search_rejection = _error_envelope(
                        name, "SEARCH_STOPPED", "搜索已因无新增资料或来源失败停止，使用已有资料并保留待确认项。",
                        retryable=False,
                    )
                    break
                destination = str(plan.constraints.get("destination") or "") if plan else ""
                if query and destination:
                    selected = guard.search_session.choose_candidates(
                        travel_research_keywords(query, destination, days=plan.constraints.get("days"))
                    )
                else:
                    selected = guard.search_session.choose(
                        original.get(key, args[key]) if isinstance(original, dict) else args[key],
                        query=query or "",
                    )
                if selected is None:
                    search_rejection = _error_envelope(
                        name, "SEARCH_QUERIES_EXHAUSTED", "相关搜索词已使用，避免重复查询；请使用已有资料。",
                        retryable=False,
                    )
                    break
                args = {**args, key: selected}
                properties = entry[0].parameters.get("properties", {})
                if "limit" in properties and "limit" not in args:
                    maximum = properties["limit"].get("maximum", 6)
                    ceiling = min(6, maximum) if isinstance(maximum, (int, float)) else 6
                    args["limit"] = ceiling
                break
        display_messages = messages if messages is not None else _active_map_messages.get()
        display_args = _enrich_route_display_args(name, args, display_messages)
        trace.event(
            "tool_call",
            step=step,
            call_id=call_id,
            name=name,
            target_persona=tool_persona(name),
            call_summary=build_tool_call_summary(name, display_args),
            raw_arguments=raw_arguments,
            **({"effective_arguments": args, "search_seed": guard.search_session.seed}
               if name == "rednote__search_notes" else {}),
        )
        mismatch = _submission_destination_mismatch(query, name, args)
        envelope = search_rejection or _rejection_envelope(
            name=name,
            registry=registry,
            plan=plan,
            allowed_tools=allowed_tools,
            resolution_error=resolution_error,
            mismatch=mismatch,
            block_submit=block_submit,
            repair_enabled=guard.repair_enabled,
        )
        if envelope is None:
            query_token = active_request_query.set(query or "")
            validation_token = active_validation_messages.set(messages)
            try:
                envelope, execution_started = await _execute_tool_envelope(
                    name=name,
                    args=args,
                    registry=registry,
                    guard=guard,
                    candidates=candidates,
                    rednote_lock=rednote_lock,
                    run_guard=run_guard,
                    status_id=source_status_id,
                )
            finally:
                active_validation_messages.reset(validation_token)
                active_request_query.reset(query_token)
        envelope_obj = json.loads(envelope)
        if ((envelope_obj.get("error") or {}).get("code") == "COVERAGE_INCOMPLETE"
                and candidates is not None and isinstance(args, dict) and args.get("days")):
            envelope_obj["data"] = {
                "accepted": False,
                "issues": [envelope_obj["error"]["message"]],
                "field_errors": [{"code": "coverage_incomplete", "path": "/unconfirmed",
                                  "message": envelope_obj["error"]["message"]}],
            }
        if name in {REVISE_TOOL, FORCE_TOOL} and resolution_error and candidates is not None:
            original = parse_arguments(raw_arguments)
            prior_id = original.get("candidate_id") if isinstance(original, dict) else None
            if prior_id not in candidates.payloads:
                prior_id = next(reversed(candidates.payloads), None)
            if prior_id in candidates.payloads:
                latest = getattr(resolution_error, "field_errors", None) or [{"code": "revision_invalid", "message": str(resolution_error)}]
                retained = getattr(resolution_error, "retained_payload", None)
                envelope_obj["data"] = {
                    "accepted": False, "candidate_id": prior_id,
                    "revision_rolled_back" if name == REVISE_TOOL else "regeneration_rolled_back": retained is None,
                    "field_errors": latest, "rejected_revision_errors": latest,
                    "retained_candidate_errors": deepcopy(candidates.repair_errors.get(prior_id, [])),
                    "issues": ["revision_invalid: " + str(resolution_error)],
                }
                if retained is not None:
                    from agent.itinerary.validation import check_itinerary

                    checked = check_itinerary(retained, query=query or "", messages=messages,
                                              require_answer_structure=False, require_experience=True)
                    envelope_obj["data"].update(
                        partial_revision_retained=True, itinerary=retained,
                        applied_paths=resolution_error.applied_paths,
                        retained_candidate_errors=checked.get("field_errors", []),
                        issues=[*envelope_obj["data"]["issues"], *checked.get("issues", [])],
                        message="独立有效修改已保存到新草稿；仅重试被拒字段，并继续核验剩余业务问题。",
                    )
        submitted = envelope_obj.get("data")
        normalized_candidate = submitted.get("itinerary") if isinstance(submitted, dict) else None
        if name == "rednote__search_notes" and envelope_obj.get("ok") is not True:
            guard.search_session.stop_reason = guard.search_session.stop_reason or str((envelope_obj.get("error") or {}).get("code") or "SEARCH_FAILED")
        if (
            name in TERMINAL_TOOLS
            and isinstance(args, dict)
            and (envelope_obj.get("error") or {}).get("code") == "BAD_ARGUMENTS"
        ):
            from agent.itinerary.validation import check_itinerary

            checked = check_itinerary(args, require_answer_structure=False)
            if not checked["valid"]:
                envelope_obj["data"] = {
                    "accepted": False,
                    "issues": checked["issues"],
                    "field_errors": checked.get("field_errors", []),
                }
        if (
            envelope_obj.get("ok") is True
            and name in TERMINAL_TOOLS
            and isinstance(args, dict)
            and query
        ):
            from agent.itinerary.validation import check_itinerary

            data = envelope_obj.get("data")
            normalized = data.get("itinerary") if isinstance(data, dict) else None
            checked = check_itinerary(
                normalized if isinstance(normalized, dict) else args,
                query=query,
                require_answer_structure=False,
                defer_minimum_sights=True,
            )
            query_codes = {"requested_place_missing", "daily_sight_count", "duplicate_activity"}
            query_errors = [
                error
                for error in checked.get("field_errors", [])
                if error.get("code") in query_codes
            ]
            if query_errors:
                data = envelope_obj.setdefault("data", {})
                if not isinstance(data, dict):
                    data = {}
                    envelope_obj["data"] = data
                field_errors = [
                    error for error in data.get("field_errors") or []
                    if error.get("code") not in query_codes
                ]
                field_errors.extend(query_errors)
                existing_issues = data.get("issues")
                query_issues = [
                    issue
                    for issue in checked.get("issues", [])
                    if issue.split(":", 1)[0] in query_codes
                ]
                data.update(
                    accepted=False,
                    issues=list(dict.fromkeys([
                        *[
                            issue for issue in existing_issues or []
                            if isinstance(issue, str) and issue.split(":", 1)[0] not in query_codes
                        ],
                        *query_issues,
                    ])),
                    field_errors=field_errors,
                )
                data.pop("itinerary", None)
        envelope_obj["tool"] = name
        data = envelope_obj.get("data")
        if name == "rednote__search_notes" and envelope_obj.get("ok") is True:
            await _attach_strategy_notes(
                envelope_obj,
                call_id=call_id,
                registry=registry,
                plan=plan,
                trace=trace,
                guard=guard,
                step=step,
                rednote_lock=rednote_lock,
                run_guard=run_guard,
                search_intent=next((args.get(k) for k in ("keywords", "keyword", "query") if isinstance(args, dict) and isinstance(args.get(k), str)), ""),
            )
            data = envelope_obj.get("data")
        if (
            candidates is not None
            and isinstance(args, dict)
            and isinstance(data, dict)
            and (name in TERMINAL_TOOLS or name == "local__validate_itinerary")
        ):
            original = parse_arguments(raw_arguments) if name == REVISE_TOOL else None
            prior_id = (data.get("candidate_id") if data.get("revision_rolled_back") or data.get("regeneration_rolled_back") else
                        original.get("candidate_id") if isinstance(original, dict) else
                        next(reversed(candidates.payloads), None) if name == FORCE_TOOL else None)
            schema_rejected = any(str(issue).startswith("schema_invalid:") for issue in data.get("issues") or [])
            if (name in {REVISE_TOOL, FORCE_TOOL} and (schema_rejected or resolution_error)
                    and prior_id in candidates.payloads and not data.get("partial_revision_retained")):
                candidate_id = prior_id
                data["revision_rolled_back" if name == REVISE_TOOL else "regeneration_rolled_back"] = True
                data["rejected_revision_errors"] = data.get("field_errors") or []
                retained_errors = candidates.repair_errors.get(prior_id)
                if retained_errors:
                    data["retained_candidate_errors"] = deepcopy(retained_errors)
                data["message"] = "本次修订未通过校验，已保留上一份草稿；按rejected_revision_errors中的path和原因修正。锁定字段保留expected原值，类型错误按expected_type处理。"
            else:
                candidate_id = candidates.save(str(call_id), normalized_candidate if isinstance(normalized_candidate, dict) else args)
                if (envelope_obj.get("error") or {}).get("code") == "COVERAGE_INCOMPLETE":
                    _COVERAGE_REJECTED_IDS.setdefault(candidates, set()).add(candidate_id)
            if data.get("accepted") is not True:
                data["candidate_id"] = candidate_id
        if execution_started is not None and source_status_id is not None:
            try:
                from agent.storage.source_status import record_content_result

                record_content_result(source_status_id, envelope_obj)
            except (OSError, sqlite3.Error):
                pass
        envelope = json.dumps(envelope_obj, ensure_ascii=False)
        _trace_tool_result(
            trace=trace,
            envelope_obj=envelope_obj,
            entry=registry.get(name),
            name=name,
            call_id=call_id,
            step=step,
            data=data,
            queued_at=queued_at,
            execution_started=execution_started,
            args=display_args,
        )
        return build_tool_message(call_id, envelope)

    tool_messages = list(await asyncio.gather(*(one(call) for call in calls)))
    if plan is not None:
        _apply_plan_updates(plan, calls, tool_messages, registry, trace, assignments)
    return tool_messages


def _extract_itinerary(tool_messages: list[dict]) -> dict[str, Any] | None:
    for message in tool_messages:
        try:
            envelope = json.loads(message["content"])
        except (KeyError, TypeError, json.JSONDecodeError):
            continue
        if envelope.get("tool") not in TERMINAL_TOOLS or not envelope.get("ok"):
            continue
        data = envelope.get("data")
        if not isinstance(data, dict):
            continue
        if data.get("accepted") is True and isinstance(data.get("itinerary"), dict):
            return data["itinerary"]
    return None
