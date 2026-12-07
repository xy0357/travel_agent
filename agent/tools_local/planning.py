"""Stage 5 deterministic planning and validation tools."""

import json
from datetime import date, timedelta
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote

from agent.integrations.content import find_text_matches, parse_artifact_items
from agent.itinerary.validation import check_itinerary
from agent.tools_local.base import native_tool
from agent.tools_local.control import ITINERARY_SCHEMA

_WEEKDAYS = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
_ARTIFACT_PREFIX = "artifact://artifacts/"


class ArtifactArgumentError(ValueError):
    """Only controlled artifact parameter feedback is exposed to callers."""



@native_tool(
    name="date_math",
    description=(
        "对 ISO 日期执行天数偏移并返回日期和星期。处理相对日期、跨月和跨年时使用，"
        "不要让模型自行心算日期。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "base_date": {"type": "string", "description": "ISO 日期，如 2026-09-21"},
            "offset_days": {"type": "integer", "description": "相对 base_date 的天数偏移"},
        },
        "required": ["base_date", "offset_days"],
        "additionalProperties": False,
    },
    category="validate",
)
async def date_math(base_date: str, offset_days: int) -> dict[str, Any]:
    target = date.fromisoformat(base_date) + timedelta(days=offset_days)
    return {
        "base_date": base_date,
        "offset_days": offset_days,
        "date": target.isoformat(),
        "weekday": _WEEKDAYS[target.weekday()],
    }


@native_tool(
    name="validate_itinerary",
    description=(
        "提交前校验完整行程：日期连续、单日活动总时长不超过 12 小时、每条事实有来源、"
        "预算超限会作为 warning 返回，不改写费用分项，也不单独阻断其余校验有效的行程。返回 valid、issues 与 warnings。"
    ),
    parameters=ITINERARY_SCHEMA,
    category="validate",
    max_result_chars=4_000,
)
async def validate_itinerary(**kwargs: Any) -> dict[str, Any]:
    from agent.itinerary.rendering import submission_defaults

    kwargs = submission_defaults(kwargs)
    result = check_itinerary(kwargs, require_answer_structure=False)
    return {key: value for key, value in result.items() if key != "itinerary" and (key != "field_errors" or value)}



@native_tool(
    name="read_artifact",
    description=(
        "读取工具结果外部化后的 artifact 引用。ref 必须以 artifact://artifacts/ 开头；"
        "拒绝绝对路径和路径穿越。可按字符 offset 分页、用 query 搜索附近原文，"
        "或用 item_ids 读取完整搜索卡片；每次只能选择一种定位方式。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "ref": {"type": "string", "description": "artifact://artifacts/<filename>"},
            "max_chars": {
                "type": "integer",
                "description": "最多返回的字符数",
                "default": 8_000,
            },
            "offset": {"type": "integer", "description": "纯文本按字符分页的位置；搜索卡片文件按条目序号分页"},
            "query": {"type": "string", "description": "在证据中查找关键词，返回带上下文的原文命中"},
            "item_ids": {"type": "array", "items": {"type": "string"}, "description": "读取搜索卡片的稳定条目 ID"},
        },
        "required": ["ref"],
        "additionalProperties": False,
    },
    category="search",
    max_result_chars=50_000,
)
async def read_artifact(
    ref: str,
    max_chars: int = 8_000,
    offset: int | None = None,
    query: str | None = None,
    item_ids: list[str] | None = None,
    *,
    artifacts: Any = None,
) -> dict[str, Any]:
    if not ref.startswith(_ARTIFACT_PREFIX):
        raise ArtifactArgumentError("只允许 artifact://artifacts/ 引用")
    relative = unquote(ref[len(_ARTIFACT_PREFIX) :]).replace("\\", "/")
    parts = PurePosixPath(relative).parts
    if not relative or PurePosixPath(relative).is_absolute() or ".." in parts:
        raise ArtifactArgumentError("artifact 引用包含非法路径")
    if len(parts) != 1 or not parts[0] or parts[0].endswith(".meta.json"):
        raise ArtifactArgumentError("artifact 引用仅允许单级有效产物文件名")

    from agent.paths import artifacts_dir

    root = Path(artifacts) if isinstance(artifacts, (str, Path)) else Path(artifacts_dir())
    resolved_root = root.resolve()
    target = (resolved_root / Path(*parts)).resolve()
    if target != resolved_root and resolved_root not in target.parents:
        raise ArtifactArgumentError("artifact 引用越过允许目录")
    if not target.is_file():
        raise FileNotFoundError("artifact 不存在")
    if max_chars <= 0 or max_chars > 50_000:
        raise ArtifactArgumentError("max_chars 必须在 1 到 50000 之间")
    if offset is not None and offset < 0:
        raise ArtifactArgumentError("offset 不能为负数")
    if query and offset == 0:
        offset = None
    if query and offset is not None:
        raise ArtifactArgumentError("query 搜索不能同时使用非零 offset；请移除 offset 或设为 0。")
    selected_modes = sum((offset is not None, bool(query), bool(item_ids)))
    if selected_modes > 1:
        raise ArtifactArgumentError("offset、query、item_ids 每次只能使用一种；按条目 ID 读取时请移除 offset 和 query。")
    if item_ids is not None and (not item_ids or len(item_ids) > 100 or any(not isinstance(value, str) or not value for value in item_ids)):
        raise ArtifactArgumentError("item_ids 必须包含 1 到 100 个非空条目 ID")

    content = target.read_text(encoding="utf-8")
    cards = parse_artifact_items(content)
    if cards is not None:
        return _read_search_cards(ref, cards, len(content), max_chars, offset, query, item_ids)
    if item_ids:
        raise ArtifactArgumentError("此 artifact 不包含带稳定 ID 的搜索条目")
    if query:
        matches = find_text_matches(content, query)
        selected: list[dict[str, int]] = []
        chunks: list[str] = []
        used = 0
        for start, end, snippet in matches:
            if used + len(snippet) > max_chars:
                break
            selected.append({"start": start, "end": end})
            chunks.append(snippet)
            used += len(snippet)
        return {
            "ref": ref,
            "content": "\n[…]\n".join(chunks),
            "chars": len(content),
            "truncated": len(chunks) < len(matches),
            "total_items": len(matches),
            "returned_items": len(chunks),
            "next_offset": None,
            "has_more": len(chunks) < len(matches),
            "matched_ranges": selected,
        }
    start = offset or 0
    end = min(len(content), start + max_chars)
    return {
        "ref": ref,
        "content": content[start:end],
        "chars": len(content),
        "truncated": end < len(content),
        "total_items": len(content),
        "returned_items": end - start,
        "next_offset": end if end < len(content) else None,
        "has_more": end < len(content),
        "matched_ranges": [],
    }


def _read_search_cards(
    ref: str,
    cards: list[dict[str, Any]],
    source_chars: int,
    max_chars: int,
    offset: int | None,
    query: str | None,
    item_ids: list[str] | None,
) -> dict[str, Any]:
    if item_ids is not None:
        wanted = set(item_ids)
        selected = [card for card in cards if card.get("item_id") in wanted]
    elif query:
        needle = query.casefold().strip()
        selected = [
            card for card in cards
            if needle and needle in json.dumps(card, ensure_ascii=False, default=str).casefold()
        ]
    else:
        selected = cards
    start = offset or 0
    if offset is not None:
        selected = selected[start:]
    output: list[dict[str, Any]] = []
    used = 2
    for card in selected:
        encoded = json.dumps(card, ensure_ascii=False, separators=(",", ":"))
        extra = len(encoded) + (1 if output else 0)
        if used + extra > max_chars:
            if not output and extra > max_chars:
                raise ValueError("单条搜索结果超过 max_chars；请提高上限后读取完整条目")
            break
        output.append(card)
        used += extra
    consumed = len(output)
    total = len(cards)
    remaining = len(selected) > consumed
    next_offset = (start + consumed) if offset is not None and remaining else (consumed if remaining and not query and item_ids is None else None)
    return {
        "ref": ref,
        "content": json.dumps(output, ensure_ascii=False),
        "items": output,
        "chars": source_chars,
        "truncated": remaining,
        "total_items": total,
        "returned_items": consumed,
        "next_offset": next_offset,
        "has_more": remaining,
        "matched_ranges": [],
    }
