"""模型流式正文节流与执行进度事件。"""

import asyncio
import inspect
import time
from typing import Any

from agent.llm.base import AnswerPhase, LLMProvider, LLMResponse
from agent.runtime.trace import Trace


def _accepts_explicit_kwarg(fn: Any, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


async def _complete_with_progress(
    provider: LLMProvider, trace: Trace, *args: Any, **kwargs: Any
) -> LLMResponse:
    trace.event("answer_delta", text="")
    last_text = ""
    pending = ""
    last_emit = 0.0
    timer: asyncio.TimerHandle | None = None

    last_thinking = ""
    pending_thinking = ""
    last_thinking_emit = 0.0
    thinking_timer: asyncio.TimerHandle | None = None

    def flush_answer() -> None:
        nonlocal last_text, last_emit, timer
        if timer is not None:
            timer.cancel()
            timer = None
        if pending != last_text:
            trace.event("answer_delta", text=pending)
            last_text = pending
            last_emit = time.monotonic()

    _MAX_THINKING_DELTA_CHARS = 1200

    def flush_thinking() -> None:
        nonlocal last_thinking, last_thinking_emit, thinking_timer
        if thinking_timer is not None:
            thinking_timer.cancel()
            thinking_timer = None
        if pending_thinking != last_thinking:
            preview = (
                "…" + pending_thinking[-_MAX_THINKING_DELTA_CHARS:]
                if len(pending_thinking) > _MAX_THINKING_DELTA_CHARS
                else pending_thinking
            )
            trace.event("thinking_delta", text=preview)
            last_thinking = pending_thinking
            last_thinking_emit = time.monotonic()

    def on_answer(text: str) -> None:
        nonlocal pending, timer
        pending = text
        now = time.monotonic()
        if text != last_text and (
            not text
            or not last_text
            or now - last_emit >= 0.12
            or abs(len(text) - len(last_text)) >= 64
        ):
            flush_answer()
        elif text != last_text and timer is None:
            timer = asyncio.get_running_loop().call_later(
                max(0.0, 0.12 - (now - last_emit)), flush_answer
            )

    def on_thinking(text: str) -> None:
        nonlocal pending_thinking, thinking_timer
        pending_thinking = text
        now = time.monotonic()
        if text != last_thinking and (
            not text
            or not last_thinking
            or now - last_thinking_emit >= 0.45
            or abs(len(text) - len(last_thinking)) >= 256
        ):
            flush_thinking()
        elif text != last_thinking and thinking_timer is None:
            thinking_timer = asyncio.get_running_loop().call_later(
                max(0.0, 0.45 - (now - last_thinking_emit)), flush_thinking
            )

    def on_progress(phase: AnswerPhase) -> None:
        flush_answer()
        flush_thinking()
        labels = {
            "model": "正在请求模型",
            "thinking": "本地模型正在推理",
            "answer": "正在生成回答",
            "itinerary": "正在整理行程详情",
            "validating": "正在校验输出",
        }
        trace.event("run_progress", phase=phase, label=labels[phase], status="running")

    try:
        streamed = getattr(provider, "complete_streamed", None)
        if streamed is None:
            return await provider.complete(*args, **kwargs)
        stream_kwargs = dict(kwargs)
        if _accepts_explicit_kwarg(streamed, "on_thinking"):
            stream_kwargs["on_thinking"] = on_thinking
        response = await streamed(
            *args, on_answer=on_answer, on_progress=on_progress, **stream_kwargs
        )
        flush_answer()
        flush_thinking()
        return response
    except BaseException:
        on_answer("")
        on_thinking("")
        raise
    finally:
        if timer is not None:
            timer.cancel()
        if thinking_timer is not None:
            thinking_timer.cancel()
