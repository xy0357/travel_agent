"""One request view for business rules and persisted legacy conversations."""

from collections.abc import Iterable, Mapping
from typing import Any

DIRECT_TOOL_MESSAGE_NAME = "direct_tool_request"

LEGACY_INTERNAL_PREFIXES = (
    "【局部修正任务】", "当前待修正草稿", "最终校验", "【最终校验】",
    "【提交前需求清单】", "执行计划", "系统已执行", "以下信息尚未获取：",
    "本轮资料未取得可用旅行正文。", "以下为本次运行已成功取得的工具结果",
    "【会话摘要】",
    *(reason + "。请基于现有信息调用 submit_answer 提交部分方案" for reason in (
        "已达到主循环步数上限", "继续调用工具未获得新信息", "重规划次数已达到上限",
        "已达到本次取数 token 预算边界",
    )),
)


def is_user_request(message: Any) -> bool:
    if not isinstance(message, Mapping) or message.get("role") != "user":
        return False
    content = message.get("content")
    if not isinstance(content, str):
        return False
    if message.get("name") in {"internal_feedback", DIRECT_TOOL_MESSAGE_NAME}:
        return False
    if message.get("name") == "user_request":
        return True
    return not content.lstrip().startswith(LEGACY_INTERNAL_PREFIXES)


def user_request_texts(messages: Iterable[dict[str, Any]] | None) -> list[str]:
    return [message["content"] for message in messages or () if is_user_request(message)]
