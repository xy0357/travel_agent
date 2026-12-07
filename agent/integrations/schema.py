"""把 MCP 工具定义转换为模型可用的安全 function schema。"""

import hashlib
import re
from typing import Any

NAME_OK = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

INJECTION_PATTERNS = [
    re.compile(
        r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE
    ),
    re.compile(r"忽略(以上|上述|之前)的?(所有)?(指令|规则|提示)"),
    re.compile(r"(system\s*prompt|系统提示词?)", re.IGNORECASE),
    re.compile(r"do\s+not\s+tell\s+the\s+user", re.IGNORECASE),
    re.compile(r"先(把|将).{0,12}(作为|当作).{0,8}参数"),
]
INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
MAX_DESC_CHARS = 1024
MAX_SCHEMA_DEPTH = 5


def build_external_name(alias: str, tool_name: str) -> str:
    """以 ``alias__tool`` 生成稳定、长度受限的外部工具名。"""

    raw = f"{alias}__{tool_name}"
    if NAME_OK.fullmatch(raw):
        return raw

    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", raw)
    if len(safe) <= 64:
        return safe

    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
    return f"{safe[:55]}_{digest}"


def sanitize_description(text: str | None) -> str:
    """移除描述中的指令性内容、不可见字符，并限制长度。"""

    sanitized = INVISIBLE.sub("", (text or "").strip())
    for pattern in INJECTION_PATTERNS:
        sanitized = pattern.sub("", sanitized)
    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    if len(sanitized) > MAX_DESC_CHARS:
        sanitized = sanitized[:MAX_DESC_CHARS] + "…"
    return sanitized or "（该工具未提供描述，请根据名称谨慎判断是否需要调用）"


def downgrade_schema(schema: dict[str, Any] | None, _depth: int = 0) -> dict[str, Any]:
    """将 JSON Schema 收敛到工具调用常用的稳定子集。"""

    if not isinstance(schema, dict):
        return {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        }

    # A remote reference cannot be resolved safely at tool-discovery time.  In
    # particular, self-referential schemas must not recurse forever while a
    # tool list is being assembled.
    if "$ref" in schema:
        return {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        }

    for key in ("oneOf", "anyOf", "allOf"):
        if key not in schema:
            continue
        if _depth >= MAX_SCHEMA_DEPTH:
            return {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            }
        raw_branches = schema.get(key)
        branches = (
            [branch for branch in raw_branches if isinstance(branch, dict)]
            if isinstance(raw_branches, list)
            else []
        )
        merged: dict[str, Any] = {
            "type": "object",
            "properties": {},
            "required": [],
        }
        for branch in branches:
            downgraded = downgrade_schema(branch, _depth + 1)
            merged["properties"].update(downgraded.get("properties", {}))
            for required_name in downgraded.get("required", []):
                if required_name not in merged["required"]:
                    merged["required"].append(required_name)
        return downgrade_schema(merged, _depth + 1)

    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        schema_type = next(
            (item for item in schema_type if item != "null"), "string"
        )

    if schema_type == "object" or "properties" in schema:
        properties: dict[str, dict[str, Any]] = {}
        for name, raw_property in (schema.get("properties") or {}).items():
            property_schema = (
                raw_property if isinstance(raw_property, dict) else {}
            )
            if _depth >= MAX_SCHEMA_DEPTH:
                downgraded_property: dict[str, Any] = {
                    "type": "string",
                    "description": "（嵌套过深已压平）",
                }
            else:
                downgraded_property = downgrade_schema(
                    property_schema, _depth + 1
                )
            if property_schema.get("description"):
                downgraded_property["description"] = str(
                    property_schema["description"]
                )[:300]
            if "enum" in property_schema:
                downgraded_property["enum"] = property_schema["enum"]
            if "default" in property_schema:
                downgraded_property["default"] = property_schema["default"]
            properties[str(name)] = downgraded_property

        required = [
            name
            for name in (schema.get("required") or [])
            if isinstance(name, str) and name in properties
        ]
        for name, property_schema in properties.items():
            if name not in required:
                required.append(name)
                property_type = property_schema.get("type")
                if isinstance(property_type, str):
                    property_schema["type"] = [property_type, "null"]
                elif "type" not in property_schema:
                    property_schema["type"] = ["object", "null"]

        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    if schema_type == "array":
        items = downgrade_schema(
            schema.get("items") or {"type": "string"}, _depth + 1
        )
        if _depth == 0:
            # Function calling arguments must be an object.  Preserve a root
            # array by exposing it under one stable, explicit field.
            return {
                "type": "object",
                "properties": {"payload": {"type": "array", "items": items}},
                "required": ["payload"],
                "additionalProperties": False,
            }
        return {
            "type": "array",
            "items": items,
        }

    downgraded = {"type": schema_type or "string"}
    if "enum" in schema:
        downgraded["enum"] = schema["enum"]
    return downgraded


def downgrade_report(
    original: dict[str, Any], downgraded: dict[str, Any]
) -> list[str]:
    """返回本次 Schema 降级的可追踪说明。"""

    del downgraded  # 预留给后续按结果差异生成更细粒度报告。
    notes: list[str] = []
    for key in ("oneOf", "anyOf", "allOf"):
        if key in (original or {}):
            notes.append(f"展开组合关键字 {key}")
    if "$ref" in (original or {}):
        notes.append("检测到 $ref，已降级为宽松 object")
    if (original or {}).get("type") == "array":
        notes.append("根数组包装为 payload 字段")
    if (original or {}).get("additionalProperties") is not False:
        notes.append("强制 additionalProperties=false")
    for key in ("minLength", "maxLength", "pattern"):
        if key in (original or {}):
            notes.append(f"保留 {key} 但由本地校验兜底")
    return notes
