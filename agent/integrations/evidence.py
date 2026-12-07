"""System research uses the same registry, guard and evidence protocol as the agent."""

import asyncio
import json
import sqlite3
import time
import uuid


async def restore_envelope(envelope):
    metadata = envelope.get("meta") or {}
    reference = metadata.get("raw_ref") or metadata.get("ref")
    if reference:
        from agent.tools_local.planning import read_artifact

        chunks, items = [], []
        offset, size, item_mode = 0, 0, None
        try:
            for _ in range(4):
                part = await read_artifact(reference, max_chars=50_000, offset=offset)
                is_items = "items" in part
                if item_mode is not None and item_mode != is_items:
                    raise ValueError("Artifact pagination changed type")
                item_mode = is_items
                content = part["content"]
                if not isinstance(content, str):
                    raise TypeError("Invalid artifact content")
                size += len(content)
                if size > 200_000:
                    raise ValueError("Artifact exceeds restoration bound")
                if is_items:
                    if not isinstance(part["items"], list):
                        raise ValueError("Invalid artifact items")
                    items.extend(part["items"])
                    consumed = len(part["items"])
                else:
                    chunks.append(content)
                    consumed = len(content)
                if part.get("has_more") is False:
                    break
                next_offset = part.get("next_offset")
                if type(next_offset) is not int or next_offset <= offset or next_offset != offset + consumed:
                    raise ValueError("Invalid artifact cursor")
                offset = next_offset
            else:
                raise ValueError("Artifact restoration incomplete")
            if item_mode:
                envelope["data"] = items
            else:
                content = "".join(chunks)
                envelope["data"] = json.loads(content) if content.lstrip().startswith(("{", "[")) else content
        except (OSError, ValueError, TypeError, KeyError):
            return {"ok": False, "error": {"code": "EVIDENCE_INCOMPLETE"}}
    return envelope


class EvidenceExecutor:
    def __init__(self, registry, messages, *, trace=None, guard=None, limit=10, timeout_s=None,
                 deadline=None, reserve_s=0):
        self.registry, self.messages, self.trace, self.guard = registry, messages, trace, guard
        self.limit, self.count = limit, 0
        self.timeout_s = timeout_s
        self.deadline, self.reserve_s = deadline, reserve_s
        self.tool_timeouts: dict[str, float] = {}

    def available_s(self):
        budgets = []
        if self.guard:
            budgets.append(self.guard.remaining_s() - self.reserve_s)
        if self.deadline is not None:
            budgets.append(self.deadline - time.monotonic())
        return max(0, min(budgets)) if budgets else None

    async def __call__(self, name, args, *, private_args=None, result_filter=None):
        if self.count >= self.limit or not self.registry.get(name):
            return {"ok": False, "error": {"code": "RESEARCH_UNAVAILABLE"}}
        timeout = self.tool_timeouts.get(name, self.timeout_s)
        budgets = [timeout] if timeout is not None else []
        available = self.available_s()
        if available is not None:
            budgets.append(available)
        timeout = min(budgets) if budgets else None
        if timeout is not None and timeout <= 0:
            if self.trace:
                self.trace.event("research_skipped", name=name, reason="RESEARCH_TIME_RESERVED")
            return {"ok": False, "error": {"code": "RESEARCH_TIME_RESERVED"}}
        self.count += 1
        identifier = "research_" + uuid.uuid4().hex[:12]
        safe_args = dict(args)
        assistant_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": identifier,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                }
            ],
        }
        started = time.monotonic()

        async def check(spec, fixed):
            return self.guard.check_tool_call(spec, fixed)

        cancelled = False
        timed_out = False
        try:
            if self.trace:
                from agent.runtime.tool_cards import (
                    build_tool_call_summary,
                    tool_persona,
                )

                self.trace.event(
                    "tool_call",
                    name=name,
                    call_id=identifier,
                    target_persona=tool_persona(name),
                    call_summary=build_tool_call_summary(name, safe_args),
                    raw_arguments=safe_args,
                    **({"phase": "research", "timeout_s": timeout} if timeout is not None else {}),
                )
            options = {}
            if result_filter is not None:
                options["result_filter"] = result_filter
            elif private_args is not None:
                from agent.integrations.diandian import public_detail_result

                options["result_filter"] = public_detail_result
            operation = self.registry.execute(
                name, private_args if private_args is not None else args, status_id=identifier,
                guard_check=check if self.guard else None,
                **options,
            )
            content = await asyncio.wait_for(operation, timeout) if timeout is not None else await operation
            envelope = json.loads(content)
            if not isinstance(envelope, dict):
                raise TypeError("Invalid tool envelope")
        except TimeoutError:
            timed_out = True
            content = json.dumps({"ok": False, "tool": name, "error": {"code": "RESEARCH_TIMEOUT", "message": "本次资料查询超时，已自动跳过，结果未核验。", "retryable": False}}, ensure_ascii=False)
        except asyncio.CancelledError:
            cancelled = True
            content = json.dumps({"ok": False, "tool": name, "error": {"code": "RESEARCH_CANCELLED", "message": "本次资料查询已取消，结果未核验。"}}, ensure_ascii=False)
        except Exception as error:  # noqa: BLE001 - preserve the paired tool protocol
            content = json.dumps({"ok": False, "tool": name, "error": {"code": "TOOL_EXCEPTION", "message": type(error).__name__}}, ensure_ascii=False)
        # Keep assistant(tool_calls) and matching tool message atomic across concurrent gather tasks.
        self.messages.extend((assistant_msg, {"role": "tool", "tool_call_id": identifier, "content": content}))
        if cancelled:
            raise asyncio.CancelledError
        envelope = json.loads(content)
        envelope = await restore_envelope(envelope)
        if self.trace is not None and envelope.get("ok") is True:
            save_messages = getattr(self.trace, "save_messages", None)
            if callable(save_messages):
                try:
                    save_messages(self.messages)
                except (OSError, TypeError, ValueError):
                    pass
        if self.guard:
            self.guard.note_results([envelope])
        body_state = {}
        if name == "rednote__get_note_content":
            from agent.integrations.notes import extract_source_fields

            body_state["body_available"] = (
                envelope.get("ok") is True
                and extract_source_fields(envelope.get("data"), card={})["source_status"] == "body_available"
            )
        if self.trace:
            from agent.runtime.tool_cards import build_tool_result_card, tool_persona

            tool_card = build_tool_result_card(name, safe_args, envelope)
            self.trace.event(
                "tool_result",
                name=name,
                call_id=identifier,
                ok=envelope.get("ok", False),
                error_code=(envelope.get("error") or {}).get("code"),
                result_chars=(envelope.get("meta") or {}).get("result_chars"),
                duration_ms=round((time.monotonic() - started) * 1000),
                **({"status": "skipped"} if timed_out else {}),
                **({"tool_card": tool_card} if tool_card is not None else {}),
                **body_state,
            )
            if timed_out:
                persona = tool_persona(name)
                wait_s = round(timeout) if timeout is not None else 0
                self.trace.event(
                    "agent_progress",
                    label=f"{persona} 查询超时，已自动跳过",
                    detail=f"{persona} 超过 {wait_s}s 未返回，已自动跳过以保障车次与地图出图",
                    status="skipped",
                    tool=name,
                    code="RESEARCH_TIMEOUT",
                )
        try:
            from agent.storage.source_status import record_content_result

            record_content_result(identifier, envelope)
        except (OSError, sqlite3.Error):
            pass
        envelope["evidence_id"] = identifier
        return envelope
