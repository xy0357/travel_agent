"""Detect direct group-chat @tool mentions for lightweight single-tool execution."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from agent.planning.intent import ORIGIN_CONTEXT_RE, strip_chat_mentions

_DIRECT_MENTION_RE = re.compile(
    r"@(本地模型|旅程助手|旅行助手|12306|高德地图|高德|小红书|气象|点点|攻略搜索|攻略|飞猪旅行|飞猪)"
    r"(?=$|[\s，,。；;！？!?\u4e00-\u9fffA-Za-z0-9])"
)
_ITINERARY_UPDATE_CUE_RE = re.compile(
    r"更新(?:到)?行程|采用到行程|改用这班|改用此项|加入行程|加到行程|改到行程"
    r"|写入行程|放进行程|重排|修改行程|调整行程|整稿|生成完整行程|预算控制在|预算还是"
)

_PERSONA_TO_TARGET: dict[str, tuple[str, str]] = {
    "12306": ("rail", "12306"),
    "高德地图": ("amap", "高德地图"),
    "高德": ("amap", "高德地图"),
    "小红书": ("rednote", "小红书"),
    "气象": ("weather", "气象"),
    "点点": ("diandian", "点点"),
    "攻略搜索": ("guide_search", "攻略搜索"),
    "攻略": ("guide_search", "攻略搜索"),
    "飞猪旅行": ("flyai", "飞猪旅行"),
    "飞猪": ("flyai", "飞猪旅行"),
}


@dataclass(frozen=True, slots=True)
class DirectToolIntent:
    target: str
    persona: str
    clean_query: str
    mention: str


def detect_direct_tool_mention(
    query: str,
    reply_to: dict[str, Any] | None = None,
) -> DirectToolIntent | None:
    """Return a single-tool routing intent when user directly @mentions one tool Bot."""
    if not isinstance(query, str) or not query.strip():
        return None
    origin_match = ORIGIN_CONTEXT_RE.match(query)
    body = query[origin_match.end() :] if origin_match else query
    mentions = _DIRECT_MENTION_RE.findall(body)
    if not mentions:
        return None
    if any(token in {"本地模型", "旅程助手", "旅行助手"} for token in mentions):
        return None
    targets: list[tuple[str, str, str]] = []
    for raw_token in mentions:
        mapped = _PERSONA_TO_TARGET.get(raw_token)
        if mapped and all(existing[0] != mapped[0] for existing in targets):
            targets.append((mapped[0], mapped[1], f"@{raw_token}"))
    if len(targets) != 1:
        return None
    clean_query = strip_chat_mentions(body).strip()
    if not clean_query or _ITINERARY_UPDATE_CUE_RE.search(clean_query):
        return None
    target, persona, mention = targets[0]
    return DirectToolIntent(
        target=target,
        persona=persona,
        clean_query=clean_query,
        mention=mention,
    )
