"""Provider response contracts and incremental answer decoding."""

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

AnswerPhase = Literal["model", "thinking", "answer", "itinerary", "validating"]


@dataclass
class LLMResponse:
    """归一化后的模型响应。"""

    message: dict[str, Any]
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: int = 0
    finish_reason: str = ""
    raw: Any = None
    assembled_sight_plan: bool = False
    thinking: str = ""


class LLMProvider(ABC):
    """所有 LLM 服务实现必须遵循的接口。"""

    name: str = "base"
    supports_parallel_tool_calls: bool = True
    supports_native_json_schema: bool = False
    supports_itinerary_review: bool = False
    max_context_tokens: int = 128_000

    @abstractmethod
    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str,
        temperature: float = 0.0,
        force_tool: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """发起一次 chat completion 请求。"""

    @abstractmethod
    def normalize_message(self, raw_message: Any) -> dict[str, Any]:
        """把服务商消息转换成可回写的纯字典。"""

    async def complete_streamed(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
        *, model: str, on_answer: Callable[[str], None], temperature: float = 0.0,
        force_tool: str | None = None, max_tokens: int | None = None,
        on_progress: Callable[[AnswerPhase], None] | None = None,
        on_thinking: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        """Providers without streaming retain the ordinary completion contract."""
        return await self.complete(
            messages, tools, model=model, temperature=temperature,
            force_tool=force_tool, max_tokens=max_tokens,
        )

    @abstractmethod
    def estimate_cost(self, usage: dict[str, int], model: str) -> float:
        """按单价表估算本次调用金额，单位为人民币元。"""


def partial_answer(arguments: str) -> str:
    return answer_snapshot(arguments)[0]


def answer_snapshot(arguments: str) -> tuple[str, bool]:
    """Return the visible answer and whether its JSON string has closed."""
    decoder = json.JSONDecoder()
    depth = 0
    index = 0
    while index < len(arguments):
        char = arguments[index]
        if char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
        elif char == '"':
            try:
                value, end = decoder.raw_decode(arguments, index)
            except json.JSONDecodeError:
                return "", False
            suffix = arguments[end:].lstrip()
            if depth == 1 and value == "answer" and suffix.startswith(":"):
                start = end + len(arguments[end:]) - len(suffix) + 1
                while start < len(arguments) and arguments[start].isspace():
                    start += 1
                if start >= len(arguments) or arguments[start] != '"':
                    return "", False
                return _partial_string(arguments, start)
            index = end
            continue
        index += 1
    return "", False


def _partial_string(value: str, start: int) -> tuple[str, bool]:
    index = start + 1
    end = index
    while index < len(value):
        char = value[index]
        if char == '"':
            return json.loads(value[start:index + 1]), True
        if char == "\\":
            if index + 1 >= len(value):
                break
            if value[index + 1] == "u":
                if index + 6 > len(value):
                    break
                try:
                    code = int(value[index + 2:index + 6], 16)
                except ValueError:
                    return "", False
                # Wait for the entire surrogate pair before exposing a character.
                if 0xD800 <= code <= 0xDBFF:
                    if index + 12 > len(value):
                        break
                    index += 12
                else:
                    index += 6
            else:
                index += 2
        else:
            index += 1
        end = index
    try:
        return json.loads(value[start:end] + '"'), False
    except json.JSONDecodeError:
        return "", False
