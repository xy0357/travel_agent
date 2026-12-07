"""浏览器允许看到的字段、事件和脱敏规则。"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from openai import APIConnectionError, APIStatusError, APITimeoutError

from agent.errors import BudgetExceededError
from agent.llm.ollama import OllamaOutputError
from agent.planning.messages import is_user_request
from agent.runtime.trace import mask
from agent.security import redact_sensitive

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


USER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


MAX_QUERY_CHARS = 8_000


MAX_SESSION_CHARS = 64


MAX_ANSWER_CHARS = 12_000


LOCAL_USER_ID = "local-user"


# Event fields are intentionally projected instead of forwarding the JSONL
# record wholesale.  ``raw_arguments`` and ``result_ref`` can contain secrets
# or local filesystem references, and are not part of the browser contract.
PUBLIC_FIELDS = {
    "text",
    "ts",
    "event",
    "run_id",
    "step",
    "call_id",
    "name",
    "kind",
    "ok",
    "error_code",
    "error_message",
    "result_chars",
    "osm_attribution",
    "status",
    "phase",
    "label",
    "elapsed_ms",
    "active_tool",
    "model",
    "model_profile",
    "max_steps",
    "tools_count",
    "tool_call_count",
    "duration_ms",
    "latency_ms",
    "usage",
    "map_preview",
    "has_tool_calls",
    "tool_call_names",
    "content_preview",
    "forced_partial",
    "message_count",
    "canonical_message_count",
    "steps",
    "missing_slots",
    "uncovered",
    "injected",
    "capabilities",
    "kept",
    "total",
    "dropped",
    "kept_tool_names",
    "breakdown",
    "allocations",
    "budget",
    "total_tokens",
    "compressed",
    "compaction_count",
    "cache_prefix_tokens",
    "cache_warnings",
    "externalized",
    "schema_ok",
    "evidence_status",
    "experience_status",
    "experience_issues",
    "issues",
    "code",
    "detail",
    "step_id",
    "attempts",
    "tool",
    "failed_goals",
    "failed_steps",
    "new_steps",
    "fallback_reason",
    "messages_written",
    "facts_written",
    "query",
    "tools_dropped",
    "session_id",
    "target_persona",
    "call_summary",
    "tool_card",
    "guide_highlights",
    "adopted_call_ids",
    "validated_call_ids",
    "adopted_trains",
    "reply_to",
    "pending_sections",
    "diff",
    "source",
    "mode",
    "superseded_run_id",
    "next_run_id",
    "stop_reason",
    "next_step",
}


EVENT_NAMES = {
    "answer_delta",
    "thinking_delta",
    "llm_reasoning",
    "agent_progress",
    "steer_received",
    "itinerary_diff",
    "run_start",
    "plan_created",
    "context_assembled",
    "tools_trimmed",
    "llm_request",
    "llm_attempt",
    "llm_response",
    "tool_call",
    "tool_result",
    "coverage_check",
    "output_validated",
    "run_end",
    "guard_trigger",
    "plan_step_update",
    "replan",
    "dependency_warning",
    "model_fallback",
    "memory_loaded",
    "memory_hit",
    "memory_persisted",
    "memory_write_scheduled",
    "memory_write",
    "run_progress",
    "run_heartbeat",
    "map_preview",
}


_SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:api[_-]?key|token|secret|password|authorization|credential)(?:$|_)",
    re.IGNORECASE,
)


_PATH_KEY_RE = re.compile(r"(?:path|file|artifact|raw_arguments?)", re.IGNORECASE)


_PATH_VALUE_RE = re.compile(
    r"(?<![\w\u4e00-\u9fff])(?:"
    r"[A-Za-z]:[\\/](?:[^\s\"']+[\\/])*[^\s\"']+|"
    r"/(?:[^\s\"']+[\\/])+[^\s\"']+"
    r")"
)


_ARTIFACT_VALUE_RE = re.compile(r"artifact://[^\s\"']+", re.IGNORECASE)


# Link-valued fields must survive the text sanitizers intact: rewriting a note
# URL into ``[redacted-path]`` silently breaks both the browser link and any
# identity check derived from it.
_URL_KEY_RE = re.compile(r"(?:url|uri|link|href|permalink)s?$", re.IGNORECASE)


_HTTP_URL_RE = re.compile(r"^https?://[^\s\"'<>]+$", re.IGNORECASE)


# Preserve the generated identifier formats, not arbitrary text in *_id fields.
_OPAQUE_ID_KEYS = {
    "id", "evidence_id", "call_id", "tool_call_id", "run_id", "session_id",
    "leg_id", "place_id", "place_ids", "from_place_id", "to_place_id",
    "adopted_call_ids", "validated_call_ids", "superseded_run_id", "next_run_id",
}
_OPAQUE_ID_RE = re.compile(
    r"(?:(?:map_|research_|bg_|direct_|patch_|place-|ollama_)[a-f0-9]{12}|leg_[a-f0-9]{20}"
    r"|call_[a-f0-9]{32}|[a-f0-9]{12}(?:[a-f0-9]{20})?)"
)


def _now() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="milliseconds")


def _valid_id(value: Any, *, user: bool = False) -> str | None:
    if not isinstance(value, str):
        return None
    if len(value) > (MAX_SESSION_CHARS if user else 64):
        return None
    pattern = USER_ID_RE if user else RUN_ID_RE
    return value if pattern.fullmatch(value) else None


def _short_text(value: Any, limit: int = 1_000) -> str:
    text = redact_sensitive(mask(str(value)))
    text = _ARTIFACT_VALUE_RE.sub("[redacted-artifact]", text)
    return _PATH_VALUE_RE.sub("[redacted-path]", text)[:limit]


def _public_url(value: str, limit: int = 1_000) -> str:
    """Keep an http(s) link usable while dropping its query and fragment.

    The path sanitizer treats ``https://host/path`` as a local path and would
    replace it with ``[redacted-path]``. Query strings and fragments are where
    tokens and personal data can hide, so they are still removed here.
    """

    text = value.strip()
    if len(value) > limit or _HTTP_URL_RE.fullmatch(text) is None:
        return _short_text(value, limit)
    try:
        parsed = urlsplit(text)
        host = (parsed.hostname or "").casefold()
        port = parsed.port
    except ValueError:
        return _short_text(value, limit)
    if not host or parsed.username or parsed.password:
        return _short_text(value, limit)
    scheme = parsed.scheme.casefold()
    authority = f"[{host}]" if ":" in host else host
    default_port = 80 if scheme == "http" else 443
    netloc = authority if port in (None, default_port) else f"{authority}:{port}"
    candidate = f"{scheme}://{netloc}{parsed.path or '/'}"
    # A path must never be the place where credentials or personal data escape.
    inspected = candidate
    while True:
        if redact_sensitive(mask(inspected)) != inspected or any(
            ord(char) < 32 or ord(char) == 127 for char in inspected
        ):
            return _short_text(value, limit)
        try:
            decoded = unquote(inspected, errors="strict")
        except UnicodeDecodeError:
            return _short_text(value, limit)
        if decoded == inspected:
            break
        inspected = decoded
    return candidate[:limit]


def _run_error_message(error: Exception) -> str:
    if isinstance(error, BudgetExceededError):
        return str(error)
    if isinstance(error, OllamaOutputError):
        return error.public_message
    if isinstance(error, APITimeoutError):
        return "模型请求超时，请稍后重试"
    if isinstance(error, APIConnectionError):
        return "无法连接模型服务，请检查后端网络连接后重试"
    if isinstance(error, APIStatusError):
        status = error.status_code
        if status in {401, 403}:
            return f"模型服务拒绝授权（HTTP {status}），请检查所选模型的后台凭据"
        if status == 429:
            return "模型服务限流或额度受限（HTTP 429），请稍后重试或检查服务额度"
        if status >= 500:
            return (
                f"模型服务暂时不可用（HTTP {status}），请稍后重试或选择另一个已配置模型"
            )
        if status == 400:
            body = error.body
            if isinstance(body, dict):
                body = body.get("error", body)
                body = body.get("message") if isinstance(body, dict) else body
            detail = body.lower() if isinstance(body, str) else ""
            if "reasoning_content" in detail and re.search(r"required|missing|must be", detail):
                return "模型服务拒绝了请求（HTTP 400），工具调用后的请求缺少该模型要求的推理历史字段"
            if re.search(r"maximum context length|context length exceeded|context_length_exceeded", detail):
                return "模型服务拒绝了请求（HTTP 400），输入超过模型允许的上下文长度"
            return "模型服务拒绝了请求（HTTP 400），运行记录中没有可确认的具体拒绝原因"
        return f"模型服务拒绝本次请求（HTTP {status}），请核对模型名称与接口配置"
    return type(error).__name__


def _saved_run_error(end: dict[str, Any]) -> str | None:
    message = end.get("error_message")
    if isinstance(message, str) and message:
        return _short_text(message)
    code = end.get("error_code")
    legacy = {
        "InternalServerError": "模型服务端故障，请稍后重试或选择另一个已配置模型",
        "APITimeoutError": "模型请求超时，请稍后重试",
        "APIConnectionError": "无法连接模型服务，请检查后端网络连接后重试",
    }
    return (
        legacy.get(code, _short_text(code)) if isinstance(code, str) and code else None
    )


def _public_value(value: Any, *, key: str = "", text_limit: int = 1_000) -> Any:
    """Recursively cap and redact values before they cross the HTTP boundary."""

    lowered = key.lower()
    if _SECRET_KEY_RE.search(lowered) or _PATH_KEY_RE.search(lowered):
        return None
    if isinstance(value, str):
        if (
            lowered in _OPAQUE_ID_KEYS
            and len(value) <= text_limit
            and _OPAQUE_ID_RE.fullmatch(value)
        ):
            return value
        if lowered in {"revision", "base_revision"} and re.fullmatch(r"[a-f0-9]{64}", value):
            return value
        if _URL_KEY_RE.search(key):
            return _public_url(value, text_limit) if _HTTP_URL_RE.fullmatch(value.strip()) else None
        return _short_text(value, text_limit)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    if isinstance(value, list):
        return [
            _public_value(item, key=key, text_limit=text_limit) for item in value[:50]
        ]
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        for child_key, child_value in value.items():
            if _SECRET_KEY_RE.search(str(child_key)) or _PATH_KEY_RE.search(
                str(child_key)
            ):
                continue
            child_limit = (
                MAX_ANSWER_CHARS if str(child_key).lower() == "answer" else text_limit
            )
            output[str(child_key)] = _public_value(
                child_value, key=str(child_key), text_limit=child_limit
            )
        return output
    return _short_text(value)


def _project_event(event: dict[str, Any]) -> dict[str, Any] | None:
    if event.get("event") == "llm_attempt" and event.get("phase") != "local_soft_timeout":
        return None
    name = str(event.get("event") or "")
    if name not in EVENT_NAMES:
        return None
    projected: dict[str, Any] = {}
    for key, value in event.items():
        if key not in PUBLIC_FIELDS:
            continue
        if key == "query":
            projected[key] = _short_text(value, MAX_QUERY_CHARS)
        elif key == "text" and name in {"answer_delta", "thinking_delta", "llm_reasoning"}:
            projected[key] = _short_text(value, MAX_ANSWER_CHARS)
        else:
            projected[key] = _public_value(value, key=key)
    # The event name and run id are required even if an old trace omitted
    # optional fields.
    projected["event"] = name
    if event.get("run_id") is not None:
        projected["run_id"] = _public_value(event["run_id"], key="run_id", text_limit=64)
    if event.get("ts") is not None:
        projected["ts"] = _short_text(event["ts"], 64)
    return projected


class _ProjectedEventReader:
    """Keep a byte cursor; an incomplete UTF-8/JSON line waits for its newline."""

    def __init__(self, path: Path):
        self.path = path
        self.events: list[dict[str, Any]] = []
        self.offset = 0
        self.pending = b""
        self.identity: tuple[int, int] | None = None
        self.modified_ns: int | None = None
        self.anchor = b""

    def read(self) -> list[dict[str, Any]]:
        try:
            stat = self.path.stat()
            identity = (stat.st_dev, stat.st_ino)
            if self.identity != identity or stat.st_size < self.offset or (
                stat.st_size == self.offset and self.modified_ns != stat.st_mtime_ns
            ):
                self.events = []
                self.offset = 0
                self.pending = b""
                self.anchor = b""
            self.identity = identity
            self.modified_ns = stat.st_mtime_ns
            if stat.st_size == self.offset:
                return self.events
            with self.path.open("rb") as stream:
                if self.offset:
                    stream.seek(self.offset - len(self.anchor))
                    if stream.read(len(self.anchor)) != self.anchor:
                        self.events = []
                        self.offset = 0
                        self.pending = b""
                        self.anchor = b""
                stream.seek(self.offset)
                chunk = stream.read()
                self.offset = stream.tell()
                self.anchor = (self.anchor + chunk)[-64:]
        except OSError:
            return self.events
        lines = (self.pending + chunk).split(b"\n")
        self.pending = lines.pop()
        for line in lines:
            try:
                event = json.loads(line.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError):
                continue
            if isinstance(event, dict):
                projected = _project_event(event)
                if projected is not None:
                    self.events.append(projected)
        return self.events


def _read_events(path: Path) -> list[dict[str, Any]]:
    return _ProjectedEventReader(path).read()


def _public_messages(path: Path | None) -> list[dict[str, str]]:
    """Project persisted messages without forwarding tool payloads."""

    output: list[dict[str, str]] = []
    for value in _load_json_list(path):
        if not isinstance(value, dict):
            continue
        role = value.get("role")
        content = value.get("content")
        # Tool messages and assistant tool-call envelopes can contain raw
        # arguments or result payloads.  The web contract only needs the
        # human-readable conversation turns.
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        if role == "user" and not is_user_request(value):
            continue
        if value.get("tool_calls"):
            continue
        content = _short_text(content, MAX_ANSWER_CHARS)
        if content:
            output.append({"role": role, "content": content})
    return output[-100:]


def _load_json_object(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _load_json_list(path: Path | None) -> list[Any]:
    if path is None:
        return []
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return []
    return value if isinstance(value, list) else []
