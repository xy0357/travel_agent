"""统一本地工具与 MCP 工具的发现、校验和执行入口。"""

import asyncio
import json
import sqlite3
import time
from collections.abc import Awaitable, Callable
from copy import deepcopy
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from agent.errors import ToolNameConflictError
from agent.integrations.content import prepare_evidence_view
from agent.integrations.schema import (
    INJECTION_PATTERNS,
    downgrade_schema,
    sanitize_description,
)
from agent.json_arguments import strict_json_loads
from agent.schemas import ToolSpec
from agent.tools_local.base import NATIVE_REGISTRY, bind_declared_deps


class ToolProvider(Protocol):
    def specs(self) -> list[ToolSpec]: ...

    async def call(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]: ...


class NativeToolProvider:
    """进程内本地工具 Provider，不访问网络。"""

    def __init__(self, deps: dict[str, Any] | None = None):
        self._deps = deps or {}

    def specs(self) -> list[ToolSpec]:
        return sorted(
            (
                ToolSpec(
                    external_name=f"local__{item.name}",
                    kind="native",
                    namespace="local",
                    real_name=item.name,
                    description=sanitize_description(item.description),
                    parameters=(
                        deepcopy(item.parameters)
                        if item.name == "submit_answer"
                        else downgrade_schema(item.parameters)
                    ),
                    side_effect=item.side_effect,
                    idempotent=item.idempotent,
                    timeout_s=item.timeout_s,
                    max_result_chars=item.max_result_chars,
                    capability=item.category,
                    costly=item.costly,
                )
                for item in NATIVE_REGISTRY.values()
            ),
            key=lambda spec: spec.external_name,
        )

    async def call(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        from agent.tools_local.planning import ArtifactArgumentError

        native_spec = NATIVE_REGISTRY[spec.real_name]
        dependencies = bind_declared_deps(native_spec.fn, self._deps)
        started = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                native_spec.fn(**args, **dependencies), timeout=spec.timeout_s
            )
        except ArtifactArgumentError as error:
            return _fail(spec.external_name, "BAD_ARGUMENTS", str(error))
        return {
            "ok": True,
            "tool": spec.external_name,
            "data": result,
            "meta": {"duration_ms": int((time.perf_counter() - started) * 1000)},
        }


class UnifiedRegistry:
    """两个 Provider 共用的稳定工具注册表和执行闸门。"""

    def __init__(self, providers: list[ToolProvider]):
        self._providers = list(providers)
        self._index_tools()

    def _index_tools(self) -> None:
        by_name: dict[str, tuple[ToolSpec, ToolProvider]] = {}
        for provider in self._providers:
            for spec in provider.specs():
                if spec.external_name in by_name:
                    raise ToolNameConflictError(f"工具重名：{spec.external_name}")
                by_name[spec.external_name] = (spec, provider)
        self._by_name = by_name

    async def refresh_discovery(self) -> None:
        for provider in self._providers:
            refresh = getattr(provider, "refresh_discovery", None)
            if refresh:
                await refresh()
                self._index_tools()

    @property
    def names(self) -> list[str]:
        return sorted(self._by_name)

    def get(self, external_name: str) -> tuple[ToolSpec, ToolProvider] | None:
        return self._by_name.get(external_name)

    def specs(self) -> list[ToolSpec]:
        return [
            entry[0]
            for entry in sorted(
                self._by_name.values(), key=lambda item: item[0].external_name
            )
        ]

    def tool_schemas(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        allowed = set(names) if names is not None else None
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.external_name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self.specs()
            if allowed is None or spec.external_name in allowed
        ]

    async def execute(
        self,
        external_name: str,
        args: dict[str, Any] | None,
        *,
        status_id: str | None = None,
        guard_check: Callable[
            [ToolSpec, dict[str, Any]], Awaitable[dict[str, Any]]
        ]
        | None = None,
        result_filter: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> str:
        entry = self._by_name.get(external_name)
        if entry is None:
            return _envelope(
                _fail(
                    external_name,
                    "UNKNOWN_TOOL",
                    f"未注册的工具。可用工具：{self.names[:20]}",
                )
            )

        spec, provider = entry
        try:
            if external_name in {"local__submit_answer", "local__validate_itinerary"} and isinstance(args, dict):
                from agent.itinerary.rendering import submission_defaults

                args = submission_defaults(args)
            fixed_args, error = validate_and_coerce(args, spec.parameters)
            if error:
                return _envelope(
                    _fail(external_name, "BAD_ARGUMENTS", error)
                    | {"hint": schema_digest(spec)}
                )
            verdict = (
                await guard_check(spec, fixed_args)
                if guard_check is not None
                else {"allow": True}
            )
            if not verdict.get("allow", False):
                return _envelope(
                    _fail(
                        external_name,
                        verdict.get("code", "APPROVAL_DENIED"),
                        verdict.get("message", "工具调用被拦截"),
                    )
                )
            try:
                # The shared boundary enforces timeouts even for providers that do not.
                envelope = await asyncio.wait_for(
                    provider.call(spec, fixed_args), timeout=spec.timeout_s
                )
            except TimeoutError:
                envelope = _fail(
                    external_name,
                    "TOOL_TIMEOUT",
                    "工具调用超时",
                    retryable=spec.idempotent and spec.side_effect != "write",
                )
            if result_filter is not None:
                envelope = result_filter(envelope)
            envelope = post_process(envelope, spec)
            content = _envelope(envelope)
        except Exception as error:  # noqa: BLE001 - 工具异常不得穿透到模型循环
            envelope = _fail(external_name, "TOOL_EXCEPTION", type(error).__name__)
            content = _envelope(envelope)
        try:
            from agent.storage.source_status import record_attempt

            record_attempt(spec, envelope, call_id=status_id)
        except (OSError, sqlite3.Error):
            pass
        return content


def parse_arguments(raw: Any) -> dict[str, Any] | None:
    """Parse a model function-call argument payload without hiding bad input.

    An omitted payload is valid for a zero-argument tool and becomes ``{}``.
    Invalid JSON, non-object JSON, and non-string/non-dict payloads become
    ``None`` so ``UnifiedRegistry.execute`` can return its normal
    ``BAD_ARGUMENTS`` envelope rather than silently invoking a tool with no
    arguments.
    """

    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def validate_and_coerce(
    args: dict[str, Any] | None, schema: dict[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """按降级后的 Schema 做轻量强转与必填校验。"""

    if not isinstance(args, dict):
        return {}, "工具参数必须是 JSON 对象"
    properties = schema.get("properties", {}) or {}
    required = schema.get("required", []) or []
    output: dict[str, Any] = {}
    for name, value in args.items():
        if name not in properties:
            continue
        expected = properties[name].get("type", "string")
        output[name] = _coerce(value, expected)
        expected_types = expected if isinstance(expected, list) else [expected]
        for kind, container in (("array", list), ("object", dict)):
            if kind in expected_types and output[name] is not None and not isinstance(output[name], container):
                return output, f"参数 {name} 必须为 JSON {kind}，不能使用普通字符串或其他类型"
    for name in required:
        if name in output and output[name] is not None:
            continue
        definition = properties.get(name, {})
        if "default" in definition:
            output[name] = definition["default"]
        elif isinstance(definition.get("type"), list) and "null" in definition["type"]:
            output[name] = None
        else:
            return output, f"缺少必填参数 {name}（期望类型 {definition.get('type')}）"
    return output, None


def _coerce(value: Any, expected: str | list[str]) -> Any:
    if value is None:
        return None
    if isinstance(expected, list):
        expected = next((item for item in expected if item != "null"), "string")
    if expected in {"array", "object"} and isinstance(value, str):
        try:
            decoded = strict_json_loads(value)
        except ValueError:
            return value
        container = list if expected == "array" else dict
        return decoded if isinstance(decoded, container) else value
    if expected == "integer" and isinstance(value, str):
        stripped = value.strip()
        if stripped.lstrip("-").isdigit():
            return int(stripped)
    if expected == "number" and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    if expected == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return value


def schema_digest(spec: ToolSpec) -> str:
    properties = spec.parameters.get("properties", {}) or {}
    required = set(spec.parameters.get("required", []) or [])
    fields = [
        f"{name}:{definition.get('type')}{'*' if name in required else ''}"
        for name, definition in properties.items()
    ]
    return f"{spec.external_name}({', '.join(fields)})"


def post_process(envelope: dict[str, Any], spec: ToolSpec) -> dict[str, Any]:
    if not envelope.get("ok"):
        return envelope
    envelope.setdefault("meta", {})
    payload = envelope.get("data")
    if spec.external_name == "rednote__get_note_content":
        from agent.integrations.notes import extract_source_fields

        envelope["meta"]["body_available"] = (
            extract_source_fields(payload, card={})["source_status"] == "body_available"
        )
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
    if _contains_untrusted_instruction(text):
        # Keep the source data intact for evidence checks, but make the trust
        # boundary explicit in the protocol envelope and traceable to callers.
        envelope["meta"].update(
            {
                "untrusted_content": True,
                "data_boundary": "untrusted_tool_result",
            }
        )
    size = len(text)
    view = prepare_evidence_view(payload, spec.external_name)
    if view.changed:
        reference = externalize(
            text,
            spec.external_name,
            metadata={
                "tool": spec.external_name,
                "source_url": _safe_source_url(envelope["meta"].get("source_url") or envelope["meta"].get("url")),
                "fetched_at": datetime.now(UTC).isoformat(),
                "parser_version": view.extraction.get("parser_version"),
                "run_id": envelope["meta"].get("run_id"),
                "tool_call_id": envelope["meta"].get("tool_call_id"),
            },
        )
        envelope["data"] = view.data
        envelope["meta"].update({"evidence_extraction": view.extraction, "raw_ref": reference})
        view_text = json.dumps(view.data, ensure_ascii=False, default=str)
        if len(view_text) > spec.max_result_chars:
            view_reference = externalize(
                view_text,
                "evidence_view",
                metadata={
                    "tool": spec.external_name,
                    "source_url": _safe_source_url(envelope["meta"].get("source_url") or envelope["meta"].get("url")),
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "parser_version": view.extraction.get("parser_version"),
                    "raw_ref": reference,
                    "run_id": envelope["meta"].get("run_id"),
                    "tool_call_id": envelope["meta"].get("tool_call_id"),
                },
            )
            item_ids = _evidence_item_ids(view.data)
            envelope["data"] = {
                "summary": f"搜索结果共 {view.extraction.get('total_items', 0)} 条；需要具体资料时按 item_ids 使用 read_artifact 读取完整条目。",
                "item_ids": item_ids,
            }
            envelope["meta"].update({"truncated": "externalized", "ref": view_reference})
        envelope["meta"]["result_chars"] = size
        return envelope
    if size <= spec.max_result_chars:
        envelope["meta"]["result_chars"] = size
        return envelope
    reference = externalize(
        text,
        spec.external_name,
        metadata={
            "tool": spec.external_name,
            "source_url": _safe_source_url(envelope["meta"].get("source_url") or envelope["meta"].get("url")),
            "fetched_at": datetime.now(UTC).isoformat(),
            "parser_version": view.extraction.get("parser_version"),
            "run_id": envelope["meta"].get("run_id"),
            "tool_call_id": envelope["meta"].get("tool_call_id"),
        },
    )
    envelope["data"] = {"summary": text[:400] + "…", "preview": text[:400]}
    envelope["meta"].update({"result_chars": size, "truncated": "externalized", "ref": reference})
    return envelope


def _contains_untrusted_instruction(text: str) -> bool:
    return any(pattern.search(text) for pattern in INJECTION_PATTERNS)


def _evidence_item_ids(value: Any) -> list[str]:
    if isinstance(value, dict):
        ids = [value["item_id"]] if isinstance(value.get("item_id"), str) else []
        for child in value.values():
            ids.extend(_evidence_item_ids(child))
        return list(dict.fromkeys(ids))
    if isinstance(value, list):
        return list(dict.fromkeys(item_id for child in value for item_id in _evidence_item_ids(child)))
    return []


def _safe_source_url(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return None
    # Query strings and credentials may contain bearer tokens or signed URLs.
    host = parts.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def externalize(text: str, tool_name: str, *, metadata: dict[str, Any] | None = None) -> str:
    from agent.paths import artifacts_dir
    from agent.security import redact_credentials, redact_value

    directory = Path(artifacts_dir())
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"{tool_name.replace('__', '_')}_{uuid4().hex[:8]}.txt"
    target = directory / filename
    target.write_text(redact_credentials(text), encoding="utf-8")
    if metadata is not None:
        target.with_suffix(".meta.json").write_text(
            json.dumps(redact_value(metadata, credentials_only=True), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return f"artifact://artifacts/{filename}"


def build_test_registry() -> UnifiedRegistry:
    """Build the local-only registry used by Stage 3 contract tests."""

    import_module("agent.tools_local.compute")
    import_module("agent.tools_local.control")
    import_module("agent.tools_local.planning")
    return UnifiedRegistry([NativeToolProvider()])


def _envelope(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _fail(tool: str, code: str, message: str, retryable: bool = False) -> dict[str, Any]:
    return {
        "ok": False,
        "tool": tool,
        "error": {"code": code, "message": message, "retryable": retryable},
    }
