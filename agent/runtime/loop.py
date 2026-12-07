"""计划—模型—工具—修正—提交的主执行循环。"""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from typing import Any

from agent.config import settings
from agent.errors import BudgetExceededError
from agent.integrations.registry import UnifiedRegistry, parse_arguments
from agent.itinerary.locks import invalid_fact_paths_from_errors, preservation_snapshot
from agent.itinerary.repairs import RepairState
from agent.llm.base import LLMProvider
from agent.llm.gateway import BudgetExhausted
from agent.llm.ollama import OllamaOutputError
from agent.memory.store import MemoryStore
from agent.planning.intent import is_travel_request
from agent.planning.models import StepStatus, TaskPlan
from agent.prompting.metrics import estimate_tokens
from agent.runtime import FORCE_TOOL, REVISE_TOOL, TERMINAL_TOOLS
from agent.runtime.finalization import _budget_evidence_projection
from agent.runtime.recovery import RecoveryLimitReached, regeneration_context
from agent.runtime.state import RunHooks
from agent.runtime.tools import build_tool_message
from agent.runtime.trace import Trace


@contextmanager
def _checkpoint_messages_on_abort(trace: Trace, messages: list[dict[str, Any]]) -> Iterator[None]:
    """Best-effort checkpoint of gathered tool evidence when interrupted mid-run."""
    try:
        yield
    except BaseException:
        if any(isinstance(m, dict) and m.get("role") == "tool" for m in messages):
            with suppress(OSError, TypeError, ValueError):
                trace.save_messages(messages)
        raise


def _repair_context_seed(messages: list[dict]) -> list[dict]:
    """Keep the original request while leaving prior tool payloads in canonical history."""

    if (
        len(messages) < 2
        or messages[0].get("role") != "system"
        or messages[1].get("role") != "user"
    ):
        raise ValueError("修订上下文缺少初始系统提示或用户请求")
    return messages[:2]


def _ollama_stage_timeout(remaining_s: float, *, repairing: bool, finalizing: bool, regenerating: bool = False) -> float:
    if repairing:
        # A bounded repair still rewrites a day block; 45s never produced a
        # single token for a 4B model, so the bound must leave room to answer.
        # 实测一次修订约 100–160 秒，硬编码 120 秒会在第三次修订中途切断；
        # 改用配置上限，仍受 thinking+fallback 与整轮剩余预算约束。
        cap = min(settings.ollama_repair_timeout_s,
                  settings.ollama_repair_thinking_timeout_s + settings.ollama_repair_fallback_timeout_s)
        reserve = settings.ollama_finalization_reserve_s
    elif regenerating:
        cap, reserve = min(300.0, settings.ollama_generation_timeout_s), 60.0
    elif finalizing:
        cap, reserve = settings.ollama_generation_timeout_s, 60.0
    else:
        cap, reserve = settings.ollama_acting_timeout_s, settings.ollama_finalization_reserve_s
    return min(cap, max(0.0, remaining_s - reserve))


def _can_handoff_unattempted_routes(plan: TaskPlan, submission: object, registry: UnifiedRegistry) -> bool:
    """Let a usable draft reach the evidence phase that owns its pending routes."""
    if plan.missing_slots or not isinstance(submission, dict):
        return False
    uncovered = [item for item in plan.uncovered() if item.capability != "validate"]
    if not uncovered or any(
        item.capability != "route" or item.status != StepStatus.pending or item.attempts != 0
        for item in uncovered
    ):
        return False
    for name, capability in (("data__amap_geocode", "geo"), ("data__amap_route", "route")):
        entry = registry.get(name)
        if entry is None or entry[0].kind != "native" or entry[0].capability != capability:
            return False
    from agent.itinerary.rendering import submission_defaults
    from agent.schemas import Itinerary

    try:
        normalized = submission_defaults(submission, request_text=plan.goal)
        normalized.pop("inspiration_refs", None)
        normalized.pop("place_coverage", None)  # The finalizer rebuilds this system-owned ledger.
        draft = Itinerary.model_validate(normalized)
    except (TypeError, ValueError):
        return False
    return bool(draft.days) and all(day.items for day in draft.days)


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
    _hooks: RunHooks,
) -> dict:
    """Execute one Plan-then-ReAct run and return its replay artifacts."""

    setup = _hooks.prepare_run(
        query=query,
        registry=registry,
        llm=llm,
        model=model,
        model_profile=model_profile,
        max_steps=max_steps,
        trace=trace,
        tool_names=tool_names,
        memory=memory,
        session_id=session_id,
        user_id=user_id,
        started_monotonic=started_monotonic,
        repair_enabled=repair_enabled,
    )
    trace = setup.trace
    provider = setup.provider
    model = setup.model
    guard = setup.guard
    candidates = setup.candidates
    messages = setup.messages
    memory_run = setup.memory_run
    available_tool_names = setup.available_tool_names
    query = str(messages[1]["content"])

    with _checkpoint_messages_on_abort(trace, messages):
        return await _run_loop_body(
            query=query,
            registry=registry,
            setup=setup,
            provider=provider,
            model=model,
            guard=guard,
            candidates=candidates,
            messages=messages,
            memory_run=memory_run,
            available_tool_names=available_tool_names,
            enable_planning=enable_planning,
            memory=memory,
            user_id=user_id,
            tool_names=tool_names,
            repair_enabled=repair_enabled,
            steer_check=steer_check,
            _hooks=_hooks,
        )


async def _run_loop_body(
    *,
    query: str,
    registry: UnifiedRegistry,
    setup: Any,
    provider: LLMProvider,
    model: str,
    guard: Any,
    candidates: Any,
    messages: list[dict[str, Any]],
    memory_run: Any,
    available_tool_names: list[str],
    enable_planning: bool,
    memory: MemoryStore | None,
    user_id: str,
    tool_names: list[str] | None,
    repair_enabled: bool,
    steer_check: Callable[[], dict[str, Any] | None] | None,
    _hooks: RunHooks,
) -> dict:
    trace = setup.trace
    planning = await _hooks.plan_phase(
        query=query,
        registry=registry,
        setup=setup,
        enable_planning=enable_planning,
        memory=memory,
        user_id=user_id,
    )
    if planning.early_result is not None:
        return planning.early_result
    plan = planning.plan
    rule_planned = planning.rule_planned
    available_capabilities = planning.available_capabilities

    selection = _hooks.select_tools(
        query=query,
        registry=registry,
        plan=plan,
        setup=setup,
        tool_names=tool_names,
        available_tool_names=available_tool_names,
    )
    tools = selection.tools
    if not repair_enabled:
        tools = [tool for tool in tools if tool["function"]["name"] != REVISE_TOOL]
    revision_tools = [tool for tool in tools if tool["function"]["name"] == REVISE_TOOL]
    context_inputs = selection.context_inputs

    status = "finished"
    last_step = 0
    coverage_prompted: set[tuple[tuple[str, str], ...]] = set()
    # Keep the existing setting names for compatibility across local/cloud switches.
    repair = RepairState(max_attempts=guard.recovery.limit,
                         max_repeated=settings.ollama_repair_no_progress_rounds)
    local_ready = False
    collection_closed = False
    consecutive_coverage_blocks = 0
    regeneration_feedback: dict | None = None
    last_repair: RepairState | None = None

    def regenerate(reason: str) -> bool:
        nonlocal repair, last_repair, regeneration_feedback
        if (not repair_enabled or not guard.recovery.can_request() or not guard.can_replan() or guard.total_tokens >= guard.max_tokens
                or guard.remaining_s() <= 60 or repair.budget_fallback is not None):
            return False
        if any(
            error.get("code") == "revision_invalid"
            and error.get("reason") not in {"行期", "用户请求行期"}
            and (error.get("reason") or "锁定事实" in str(error.get("message") or ""))
            for error in repair.revision_errors
        ):
            # A full rewrite after a rejected locked-fact edit repeats the same
            # conflict and discards the useful field-repair transaction.
            return False
        if getattr(provider, "name", "") == "ollama" and guard.recovery.by_phase.get("regeneration", 0):
            return False
        regeneration_feedback = {"reason": reason, "field_errors": repair.revision_errors or repair.errors,
                                 "rejected_revision_errors": repair.revision_errors,
                                 "retained_candidate_errors": repair.retained_errors,
                                 "issues": repair.issues}
        candidate_id = repair.candidate_id or next(reversed(candidates.payloads), None)
        if candidate_id in candidates.payloads:
            invalid_fact_paths = invalid_fact_paths_from_errors(candidates.repair_errors.get(candidate_id, []))
            regeneration_feedback.update(preservation_snapshot(candidates.payloads[candidate_id],
                                                               invalid_fact_paths=invalid_fact_paths))
        if repair.candidate_id:
            last_repair = repair
        repair = RepairState(max_attempts=guard.recovery.limit,
                             max_repeated=settings.ollama_repair_no_progress_rounds)
        repair.attempts = guard.recovery.attempts
        attempt = guard.start_replan()
        guard.no_progress_rounds = 0
        trace.event("guard_trigger", kind="recovery", code="ITINERARY_REGENERATE", attempt=attempt,
                    reason=reason, detail="局部修复未收敛，保留需求与原始证据，重新生成行程并完整复核")
        trace.event("run_progress", phase="planning", label="正在根据失败原因重新生成行程", status="running")
        return True

    def _finish_on_steer(current_step: int) -> dict | None:
        if steer_check is None:
            return None
        steer = steer_check()
        if not steer:
            return None
        trace.event(
            "agent_progress",
            label="当前步骤已完成，正在按新要求重新查询",
            detail=str(steer.get("ack_message") or ""),
            pending_sections=list(steer.get("pending_sections") or []),
            status="running",
        )
        return _hooks.finish(
            trace,
            messages,
            "已收到你的新要求，正在按最新要求继续规划。",
            "cancelled",
            plan=plan,
            memory_run=memory_run,
            schedule_memory_write=False,
            run_end_fields=_hooks.run_end_fields(
                "cancelled", current_step, guard, stop_reason="steered"
            ),
        )

    for step in range(1, guard.max_steps + 1):
        last_step = step
        if (steered_result := _finish_on_steer(step)) is not None:
            return steered_result
        if (repair.candidate_id is not None or regeneration_feedback is not None or candidates.repair_errors) and not guard.recovery.can_request():
            guard.recovery.stop_reason = "RECOVERY_LIMIT"
            break
        stalled = (repair.attempts >= 2 and (repair.repeated >= 2 or repair.business_repeated >= 2)
                   and guard.recovery.can_request() and guard.can_replan())
        manual_transfer_conflicts = repair.repeated_manual_transfer_conflict_paths()
        if repair.candidate_id and manual_transfer_conflicts:
            guard.recovery.stop_reason = "REPAIR_NO_PROGRESS"
            trace.event(
                "guard_trigger", kind="repair", code="REPEATED_TRANSFER_WINDOW_MANUAL_HANDOFF",
                paths=sorted(manual_transfer_conflicts),
                detail="三次修订仍未解决自行接驳窗口；停止整稿重生成，保留起终点并交由用户安排。",
            )
            break
        if (repair.candidate_id and (repair.should_stop() or stalled)
                and not regenerate("repair_no_progress" if stalled or repair.repeated >= repair.max_repeated else "repair_limit")):
            break
        repairing = repair.candidate_id is not None
        regenerating = regeneration_feedback is not None
        if regenerating and getattr(provider, "name", "") == "ollama" and guard.recovery.by_phase.get("regeneration", 0):
            break
        verdict = guard.check_step(step, finalizing=repairing or collection_closed or regenerating)
        reserve_reached = (not verdict["allow"] and verdict["kind"] == "budget"
                           and guard.total_tokens < guard.max_tokens)
        if not collection_closed and (reserve_reached or getattr(provider, "should_finalize", False)):
            collection_closed = True
            trace.event("guard_trigger", kind="budget_reserve", code="RESEARCH_CLOSED",
                        detail="取数预算已到预留边界；使用已有证据提交并执行有界修复")
            verdict = guard.check_step(step, finalizing=True)
        if not verdict["allow"]:
            status = verdict["kind"]
            trace.event(
                "guard_trigger", kind=verdict["kind"], detail=verdict["message"]
            )
            break

        _hooks.validate_messages(messages)
        local_collection_expired, local_final = _hooks.local_travel_cutoff(
            provider_name=getattr(provider, "name", ""),
            repairing=repairing,
            plan=plan,
            local_ready=local_ready,
            elapsed_ms=guard.elapsed_ms(),
            remaining_s=guard.remaining_s(),
        )
        if local_collection_expired and plan is not None:
            _hooks.skip_remaining_steps(plan, trace)
        local_travel, active_tools = _hooks.active_tools_for_step(
            tools=revision_tools if repairing else tools,
            plan=plan,
            registry=registry,
            provider_name=getattr(provider, "name", ""),
            repairing=repairing,
            has_candidates=bool(candidates.payloads),
            messages=messages,
            query=query,
            local_collection_expired=local_collection_expired,
            local_ready=local_ready,
        )
        cloud_research_complete = (
            getattr(provider, "name", "") in {"openai_compat", "gateway"}
            and plan is not None and not plan.missing_slots
            and any(item.capability == "route" for item in plan.steps)
            and all(item.status == StepStatus.done for item in plan.steps if item.capability != "validate")
        )
        phase_restricted = (collection_closed or regenerating or cloud_research_complete) and not repairing
        if phase_restricted:
            active_tools = [tool for tool in tools if tool["function"]["name"] == FORCE_TOOL]
            local_final = True
        request_source = (regeneration_context(messages, regeneration_feedback) if regenerating else
                          _repair_context_seed(messages) if repairing else
                          _budget_evidence_projection(messages) if collection_closed else messages)
        request_messages, retained_tools, _ = _hooks.assemble_request_context(
            request_source,
            active_tools,
            context_inputs,
            provider,
            trace,
            step=step,
            candidates=None if repairing or regenerating else candidates,
        )
        if not repairing:
            if not local_travel and not phase_restricted:
                tools = retained_tools
        else:
            repair.attempts = guard.recovery.attempts
            _hooks.append_repair_prompt(request_messages, repair, candidates, trace)
            if not any(tool["function"]["name"] == REVISE_TOOL for tool in retained_tools):
                trace.event("guard_trigger", kind="repair", code="REPAIR_TOOL_UNAVAILABLE", detail="无法提交行程修订，保留本轮校验结果。")
                if regenerate("repair_tool_unavailable"):
                    continue
                break
        local_final = local_final and FORCE_TOOL in {
            tool["function"]["name"] for tool in retained_tools
        }
        partial_patched = False
        response: Any = None
        patched_draft: dict[str, Any] | None = None
        if (
            step == 1
            and not repairing
            and not regenerating
            and (local_final or cloud_research_complete)
            and FORCE_TOOL in {tool["function"]["name"] for tool in retained_tools}
        ):
            from agent.itinerary.partial_patch import try_partial_itinerary_patch
            from agent.runtime.finalization import active_previous_itinerary

            prev_itinerary = active_previous_itinerary.get()
            if isinstance(prev_itinerary, dict):
                patched_draft = try_partial_itinerary_patch(
                    query, prev_itinerary, messages, plan
                )
        if patched_draft is not None:
            import uuid

            partial_patched = True
            calls = [
                {
                    "id": f"patch_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": FORCE_TOOL,
                        "arguments": json.dumps(patched_draft, ensure_ascii=False),
                    },
                }
            ]
            assistant_message = {"role": "assistant", "content": "", "tool_calls": calls}
            trace.event(
                "agent_progress",
                label="命中局部增量更新，跳过整稿重生成",
                detail="已继承上轮未变更行程，仅重查变更车次与接驳并校验",
                status="running",
            )
            from agent.runtime.tool_cards import synthesize_itinerary_reasoning

            synthetic = synthesize_itinerary_reasoning(query, calls)
            if synthetic:
                trace.event(
                    "llm_reasoning",
                    step=step,
                    text=synthetic,
                    source="plan",
                    mode="itinerary",
                    latency_ms=0,
                )
        else:
            trace.event(
                "llm_request",
                step=step,
                message_count=len(request_messages),
                canonical_message_count=len(messages),
                tools_count=len(retained_tools),
                repairing=repairing,
                repair_context_isolated=repairing,
            )
            force_tool = REVISE_TOOL if repairing else FORCE_TOOL if local_final else None
            output_options = {}
            if collection_closed or regenerating or repairing:
                prompt_estimate = estimate_tokens(json.dumps({"messages": request_messages, "tools": retained_tools}, ensure_ascii=False))
                remaining_output = guard.max_tokens - guard.total_tokens - prompt_estimate - 1024
                if remaining_output <= 0:
                    status = "budget"
                    break
                output_options["max_tokens"] = min(settings.ollama_max_output_tokens, remaining_output)
            stage_timeout = (
                _ollama_stage_timeout(
                    guard.remaining_s(), repairing=repairing, finalizing=local_final, regenerating=regenerating,
                )
                if getattr(provider, "name", "") == "ollama"
                else (min(settings.llm_generation_timeout_s
                          if (local_final or repairing or regenerating) else settings.llm_timeout_s,
                          max(0.0, guard.remaining_s() - 60.0))
                      if getattr(provider, "name", "") in {"openai_compat", "gateway"} else None)
            )
            if stage_timeout is not None and stage_timeout <= 0:
                status = "timeout"
                trace.event("guard_trigger", kind="timeout", detail="预留最终校验与结果保存时间，不再启动模型修订")
                break
            try:
                correction_phase = "regeneration" if regenerating else "repair" if repairing else "candidate_correction"
                with guard.recovery.request(correction_phase, trace) if (repairing or regenerating) else nullcontext():
                    repair.attempts = guard.recovery.attempts
                    response = await guard.wait(
                        _hooks.complete_with_progress(
                            provider,
                            trace,
                            request_messages,
                            retained_tools,
                            model=model,
                            temperature=settings.temperature,
                            **({"force_tool": force_tool} if force_tool else {}),
                            **output_options,
                            **(
                                {"defer_submit_generation": True}
                                if getattr(provider, "name", "") == "ollama"
                                else {}
                            ),
                        ),
                        timeout_s=stage_timeout,
                        observer=lambda current_step=step, **fields: trace.event(
                            "llm_attempt", phase="acting", step=current_step, **fields
                        ),
                    )
            except RecoveryLimitReached:
                break
            except TimeoutError as error:
                if (repairing or regenerating) and regenerate("repair_phase_timeout"):
                    continue
                status = "timeout"
                trace.event(
                    "guard_trigger", kind="timeout", code=getattr(error, "code", "MODEL_REQUEST_TIMEOUT"),
                    detail="模型请求达到绝对时限，保留已有结果",
                )
                break
            except (BudgetExhausted, BudgetExceededError):
                return _hooks.budget_partial(trace, messages, plan, memory_run)
            except OllamaOutputError as error:
                guard.account(getattr(error, "usage", {}))
                if not repair_enabled or (not repairing and not regenerating):
                    if guard.total_tokens >= guard.max_tokens:
                        return _hooks.budget_partial(trace, messages, plan, memory_run)
                    return _hooks.finish(
                        trace, messages, error.public_message, "failed",
                        issues=[f"{error.code}: {error.public_message}"], plan=plan, memory_run=memory_run,
                        run_end_fields=_hooks.run_end_fields(
                            "failed", step, guard, failure_stage="generation",
                            field_errors=[{"code": error.code, "path": "", "message": error.public_message}],
                        ),
                    )
                if guard.total_tokens >= guard.max_tokens:
                    status = "budget"
                repair.issues.append(error.public_message)
                trace.event("guard_trigger", kind="repair", code=error.code, detail=error.public_message,
                            usage=getattr(error, "usage", {}))
                if regenerate(error.code):
                    continue
                break
            finally:
                repair.attempts = guard.recovery.attempts
            guard.account(response.usage)
            assistant_message = response.message
            calls = assistant_message.get("tool_calls") or []
            trace.event(
                "llm_response",
                step=step,
                latency_ms=response.latency_ms,
                has_tool_calls=bool(calls),
                usage=response.usage,
                tool_call_names=[call.get("function", {}).get("name") for call in calls],
                content_preview=(assistant_message.get("content") or "")[:200],
            )
            thinking_text = str(getattr(response, "thinking", "") or "").strip()
            if thinking_text:
                trace.event(
                    "llm_reasoning",
                    step=step,
                    text=thinking_text[:2000],
                    source="model",
                    mode="repair" if repairing else "itinerary" if local_final else "acting",
                    latency_ms=response.latency_ms,
                )
            elif calls and not repairing and not local_final:
                from agent.runtime.tool_cards import synthesize_call_reasoning

                synthetic = synthesize_call_reasoning(calls)
                if synthetic:
                    trace.event(
                        "llm_reasoning",
                        step=step,
                        text=synthetic,
                        source="plan",
                        mode="acting",
                        latency_ms=response.latency_ms,
                    )
            elif calls and local_final:
                from agent.runtime.tool_cards import synthesize_itinerary_reasoning

                synthetic = synthesize_itinerary_reasoning(query, calls)
                if synthetic:
                    trace.event(
                        "llm_reasoning",
                        step=step,
                        text=synthetic,
                        source="plan",
                        mode="itinerary",
                        latency_ms=response.latency_ms,
                    )
        if regenerating and (len(calls) != 1 or calls[0].get("function", {}).get("name") != FORCE_TOOL):
            trace.event("guard_trigger", kind="recovery", code="REGENERATION_PROTOCOL_INVALID",
                        detail="重新生成未返回单个完整行程提交；保留原候选，不执行阶段外工具。",
                        tool_call_names=[call.get("function", {}).get("name") for call in calls])
            if calls:
                rejected = [build_tool_message(call["id"], json.dumps({
                    "ok": False, "tool": call.get("function", {}).get("name"),
                    "error": {"code": "REGENERATION_REQUIRED", "message": "当前只允许提交一个重新生成的完整行程。"},
                }, ensure_ascii=False)) for call in calls]
                _hooks.append_tool_turn(messages, assistant_message, rejected)
            else:
                messages.append(assistant_message)
            if getattr(provider, "name", "") != "ollama" and guard.recovery.can_request():
                continue
            break
        if not calls:
            messages.append(assistant_message)
            if repair_enabled and candidates.payloads and not repairing and not regenerating:
                repair.candidate_id = next(reversed(candidates.payloads))
                repair.errors = candidates.repair_errors.get(repair.candidate_id, [])
                repair.issues = ["已有行程候选尚未通过提交校验；不能退回缺少用户信息的答复。"]
                if regenerate("candidate_abandoned"):
                    continue
                break
            if repairing or regenerating:
                if regenerate("repair_empty_response"):
                    continue
                break
            if (
                local_travel
                and plan is not None
                and is_travel_request(query, plan.constraints)
            ):
                status = "max_steps"
                break
            return _hooks.finish(
                trace,
                messages,
                assistant_message.get("content"),
                "finished",
                plan=plan,
                memory_run=memory_run,
                run_end_fields=_hooks.run_end_fields("finished", step, guard),
            )

        if repairing and (
            len(calls) != 1 or calls[0].get("function", {}).get("name") != REVISE_TOOL
        ):
            rejected = [
                build_tool_message(
                    call["id"],
                    json.dumps(
                        {
                            "ok": False,
                            "tool": call.get("function", {}).get("name"),
                            "error": {
                                "code": "REPAIR_REQUIRED",
                                "message": "当前只允许修改本次草稿的失败字段。",
                            },
                        },
                        ensure_ascii=False,
                    ),
                )
                for call in calls
            ]
            _hooks.append_tool_turn(messages, assistant_message, rejected)
            if repair.attempts >= repair.max_attempts and not regenerate("repair_tool_mismatch"):
                break
            continue

        block_submit = False
        if (
            plan is not None
            and not collection_closed
            and not regenerating
            and _hooks.is_terminal(calls)
            and not consecutive_coverage_blocks
        ):
            submission = next(
                (
                    parse_arguments((call.get("function") or {}).get("arguments"))
                    for call in calls
                    if (call.get("function") or {}).get("name") in TERMINAL_TOOLS
                ),
                None,
            )
            if any(
                (call.get("function") or {}).get("name") == REVISE_TOOL
                for call in calls
            ):
                try:
                    submission = candidates.resolve(submission)
                except ValueError:
                    submission = None
            block_submit = _hooks.should_block_submit(
                plan,
                coverage_prompted,
                unconfirmed=submission.get("unconfirmed")
                if isinstance(submission, dict)
                else None,
                available_capabilities=available_capabilities,
            )
            if block_submit and len(calls) == 1 and _can_handoff_unattempted_routes(plan, submission, registry):
                block_submit = False
            if not block_submit:
                trace.event(
                    "coverage_check",
                    uncovered=[item.goal for item in plan.uncovered()],
                    injected=False,
                )

        native_marker = (
            getattr(provider, "name", "") == "ollama"
            and not repairing
            and len(calls) == 1
            and calls[0].get("function", {}).get("name") == FORCE_TOOL
            and parse_arguments(calls[0]["function"].get("arguments")) == {}
        )
        if native_marker and not block_submit:
            _hooks.append_tool_turn(
                messages,
                assistant_message,
                [
                    build_tool_message(
                        calls[0]["id"],
                        json.dumps(
                            {
                                "ok": True,
                                "tool": FORCE_TOOL,
                                "data": {
                                    "ready": True,
                                    "message": "下一轮由系统生成结构化行程并执行校验。",
                                },
                            },
                            ensure_ascii=False,
                        ),
                    )
                ],
            )
            local_ready = True
            continue

        if regenerating:
            regeneration_feedback = None
        tool_messages = await _hooks.run_tool_calls(
            calls,
            registry,
            trace,
            step,
            guard,
            plan=plan,
            block_submit=block_submit,
            query=query,
            candidates=candidates,
            prepare_itinerary=getattr(provider, "prepare_itinerary", None),
            messages=messages,
            allowed_tools={tool["function"]["name"] for tool in retained_tools}
            if local_travel or collection_closed or regenerating or cloud_research_complete
            else None,
        )
        _hooks.append_tool_turn(messages, assistant_message, tool_messages)
        _hooks.validate_messages(messages)
        if any(isinstance(m, dict) and m.get("role") == "tool" for m in tool_messages):
            with suppress(OSError, TypeError, ValueError):
                for tm in tool_messages:
                    raw = tm.get("content") if isinstance(tm, dict) else None
                    if isinstance(raw, str) and json.loads(raw).get("ok") is True:
                        trace.save_messages(messages)
                        break
        if not _hooks.is_terminal(calls) and (steered_result := _finish_on_steer(step)) is not None:
            return steered_result

        envelopes = _hooks.tool_envelopes(tool_messages)
        if plan is not None:
            _hooks.skip_routes_for_fallback_geocoding(plan, envelopes, trace)
        if any(
            (envelope.get("error") or {}).get("code") == "RUN_TIMEOUT"
            for envelope in envelopes
        ):
            status = "timeout"
            break
        guard.note_results(
            [
                envelope
                for envelope in envelopes
                if envelope.get("tool") != FORCE_TOOL
                and (envelope.get("error") or {}).get("code") != "COVERAGE_INCOMPLETE"
            ]
        )

        if block_submit and plan is not None and (repair_enabled or native_marker):
            _hooks.inject_coverage(messages, plan, coverage_prompted, trace)
            consecutive_coverage_blocks += 1
            continue
        consecutive_coverage_blocks = 0

        if _hooks.is_terminal(calls):
            result, should_break = await _hooks.finish_terminal_step(
                model=model,
                tool_messages=tool_messages,
                envelopes=envelopes,
                query=query,
                messages=messages,
                registry=registry,
                trace=trace,
                guard=guard,
                step=step,
                plan=plan,
                provider=provider,
                memory_run=memory_run,
                candidates=candidates,
                repair=repair,
                repairing=repairing,
                **({"partial_patched": True} if partial_patched else {}),
                **({"assembled_sight_plan": True} if getattr(response, "assembled_sight_plan", False) else {}),
            )
            if result is not None:
                return result
            if should_break:
                if regenerate("repair_rejected"):
                    continue
                break
            continue

        no_progress = guard.check_no_progress()
        if not no_progress["allow"]:
            if regenerate("tool_no_progress"):
                continue
            status = "loop_detected"
            trace.event(
                "guard_trigger",
                kind="loop",
                code=no_progress["code"],
                detail=no_progress["message"],
            )
            break

        if plan is not None:
            try:
                plan, replan_limited = await guard.wait(
                    _hooks.maybe_replan(
                        plan,
                        query,
                        provider,
                        model,
                        guard,
                        trace,
                        allow_model=not rule_planned,
                        available_tools=set(available_tool_names),
                    ),
                    observer=lambda **fields: trace.event(
                        "llm_attempt", phase="replanning", **fields
                    ),
                    timeout_s=(min(settings.llm_timeout_s, max(0.0, guard.remaining_s() - 60.0))
                               if getattr(provider, "name", "") in {"openai_compat", "gateway"} else None),
                )
                plan.defer_missing_dates()
            except TimeoutError:
                status = "timeout"
                break
            except (BudgetExhausted, BudgetExceededError):
                return _hooks.budget_partial(trace, messages, plan, memory_run)
            if replan_limited:
                status = "replan_limit"
                break
            _hooks.inject_coverage(messages, plan, coverage_prompted, trace)

    if not repair.candidate_id and last_repair is not None:
        repair = last_repair
    repair.attempts = guard.recovery.attempts
    if repair_enabled and repair.candidate_id:
        repair_stop_code = ("REPAIR_TIMEOUT" if status == "timeout" else
                            "REPAIR_BUDGET" if status == "budget" else
                            "RECOVERY_LIMIT" if not guard.recovery.can_request() else
                            "REPAIR_LIMIT" if repair.attempts >= repair.max_attempts else "REPAIR_NO_PROGRESS")
        answer = repair.explanation(repair_stop_code)
        guard.recovery.stop_reason = repair_stop_code
        trace.event("guard_trigger", kind="repair", code=repair_stop_code, detail=answer,
                    repair_attempts=repair.attempts, residual_codes=sorted({e.get("code") for e in repair.errors if e.get("code")}))
        partial = await _hooks.finish_repair_limit(
            query=query,
            messages=messages,
            candidates=candidates,
            repair=repair,
            registry=registry,
            trace=trace,
            guard=guard,
            step=last_step,
            plan=plan,
            memory_run=memory_run,
            provider=provider,
        )
        if partial is not None:
            return partial
        final_status = ("timeout" if status == "timeout" else "budget_exceeded" if status == "budget"
                        else "loop_detected" if repair.repeated >= repair.max_repeated else "failed")
        from agent.schemas import Itinerary

        retained_candidate = None
        for candidate in reversed(list(candidates.payloads.values())):
            try:
                Itinerary.model_validate(candidate)
            except (TypeError, ValueError):
                continue
            retained_candidate = candidate
            break
        return _hooks.finish(
            trace,
            messages,
            answer,
            final_status,
            plan=plan,
            memory_run=memory_run,
            issues=repair.issues,
            itinerary_raw=retained_candidate,
            run_end_fields=_hooks.run_end_fields(
                final_status, last_step, guard, repair_attempts=repair.attempts,
                repair_stop_reason=repair_stop_code,
            ),
        )
    if status == "finished":
        status = "max_steps"
        trace.event("guard_trigger", kind="max_steps",
                    detail="进入强制作答路径" if repair_enabled else "已用完步数，仍未提交首稿")
    if repair_enabled and status in {"max_steps", "loop_detected", "replan_limit", "budget"}:
        if guard.total_tokens >= guard.max_tokens:
            return _hooks.budget_partial(trace, messages, plan, memory_run)
        try:
            return await _hooks.force_partial_answer(
                status,
                messages,
                registry,
                provider,
                model,
                tools,
                trace,
                guard,
                last_step,
                plan,
                memory_run,
                context_inputs,
                candidates,
            )
        except (BudgetExhausted, BudgetExceededError):
            return _hooks.budget_partial(trace, messages, plan, memory_run)
        except RecoveryLimitReached:
            repair.candidate_id = next(reversed(candidates.payloads), None)
            partial = await _hooks.finish_repair_limit(
                query=query, messages=messages, candidates=candidates, repair=repair, registry=registry,
                trace=trace, guard=guard, step=last_step, plan=plan, memory_run=memory_run, provider=provider,
            )
            if partial is not None:
                return partial
            status = "failed"
        except TimeoutError:
            status = "timeout"
        except OllamaOutputError as error:
            guard.account(getattr(error, "usage", {}))
            if guard.total_tokens >= guard.max_tokens:
                return _hooks.budget_partial(trace, messages, plan, memory_run)
            return _hooks.finish(
                trace,
                messages,
                error.public_message,
                "failed",
                issues=[f"{error.code}: {error.public_message}"],
                plan=plan,
                memory_run=memory_run,
                run_end_fields=_hooks.run_end_fields(
                    "failed",
                    last_step,
                    guard,
                    failure_stage="generation",
                    field_errors=[{"code": error.code, "path": "", "message": error.public_message}],
                ),
            )
    terminal_status = "budget_exceeded" if status == "budget" else status
    return _hooks.finish(
        trace,
        messages,
        _hooks.interrupted_answer(messages) if terminal_status == "timeout" else "",
        terminal_status,
        plan=plan,
        memory_run=memory_run,
        run_end_fields=_hooks.run_end_fields(terminal_status, last_step, guard),
    )
