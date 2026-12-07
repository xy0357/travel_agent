"""OpenAI-compatible Provider。"""

import asyncio
import json
import logging
import time
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

import httpx
import yaml
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    DefaultAsyncHttpxClient,
)

from agent.llm.base import AnswerPhase, LLMProvider, LLMResponse, answer_snapshot
from agent.llm.runtime import before_model_request, record_attempt, remaining_seconds
from agent.security import (
    is_local_model_url,
    make_pinned_async_transport,
    redact_value,
)

log = logging.getLogger(__name__)
_REAL_HTTPX_HANDLE_ASYNC_REQUEST = httpx.AsyncHTTPTransport.handle_async_request

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
MAX_RETRIES = 3
BACKOFF_BASE = 1.0
_Result = TypeVar("_Result")


class ModelRequestTimeout(TimeoutError):
    code = "MODEL_REQUEST_TIMEOUT"


def _transient_stream_error(error: BaseException) -> bool:
    return isinstance(error, (httpx.ReadError, httpx.ReadTimeout, httpx.RemoteProtocolError, APIConnectionError)) or (
        type(error) is APIError and error.code in {"server_error", "service_unavailable", "overloaded"}
    )


def _default_openai_transport_kwargs() -> dict[str, Any]:
    """Preserve DefaultAsyncHttpxClient truststore SSL verification and connection limits."""
    kwargs: dict[str, Any] = {}
    try:
        import ssl

        import truststore

        kwargs["verify"] = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        pass
    try:
        from openai._constants import DEFAULT_CONNECTION_LIMITS

        kwargs["limits"] = DEFAULT_CONNECTION_LIMITS
    except ImportError:
        kwargs["limits"] = httpx.Limits(max_connections=1000, max_keepalive_connections=100)
    return kwargs


class OpenAICompatProvider(LLMProvider):
    """通过 OpenAI SDK 访问 OpenAI-compatible 服务。"""

    name = "openai_compat"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_s: float = 60.0,
        price_file: str = "config/models.yaml",
        disable_thinking_on_forced_tool: bool = False,
        disable_thinking: bool = False,
        supports_forced_tool_choice: bool = True,
        prefer_json_regeneration: bool = False,
    ) -> None:
        from agent.config import normalize_proxy_env

        normalize_proxy_env()
        self._local_privacy = is_local_model_url(base_url)
        transport = (
            None
            if self._local_privacy
            else make_pinned_async_transport(
                httpx.AsyncHTTPTransport,
                real_base_handler=_REAL_HTTPX_HANDLE_ASYNC_REQUEST,
                transport_kwargs=_default_openai_transport_kwargs(),
            )
        )
        client_kwargs: dict[str, Any] = {"trust_env": False, "follow_redirects": False}
        if transport is not None:
            client_kwargs["transport"] = transport
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout_s,
            http_client=DefaultAsyncHttpxClient(**client_kwargs),
            # The application owns retries; SDK retries would multiply attempts.
            max_retries=0,
        )
        self._price: dict[str, dict[str, float]] = {}
        self._timeout_s = timeout_s
        self._disable_thinking_on_forced_tool = disable_thinking_on_forced_tool
        self._disable_thinking = disable_thinking
        self._supports_forced_tool_choice = supports_forced_tool_choice
        self._prefer_json_regeneration = prefer_json_regeneration
        path = Path(price_file)
        if not path.is_absolute() and not path.exists():
            from agent.config import PROJECT_ROOT

            path = PROJECT_ROOT / path
        if path.exists():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            self._price = data.get("models", {}) or {}

    def _apply_tool_options(
        self,
        payload: dict[str, Any],
        tools: list[dict[str, Any]] | None,
        force_tool: str | None,
    ) -> bool:
        if force_tool and not tools:
            raise ValueError("force_tool 需要同时提供 tools")
        json_regeneration = self._prefer_json_regeneration and force_tool == "local__submit_answer" and any(
            message.get("role") == "user" and message.get("name") == "internal_feedback"
            and str(message.get("content") or "").startswith("【重新生成行程】")
            for message in payload["messages"]
        )
        if json_regeneration:
            selected = next((tool["function"] for tool in tools or []
                             if (tool.get("function") or {}).get("name") == force_tool), None)
            if selected is None:
                raise ValueError("force_tool 指定的工具不在 tools 中")
            # Some compatible services ignore named tool_choice; JSON mode avoids that protocol path.
            payload["response_format"] = {"type": "json_object"}
            payload["messages"] = [*payload["messages"], {
                "role": "user", "name": "internal_feedback",
                "content": (
                    "【重新生成输出协议】只输出一个完整 JSON 行程对象，内容直接作为 "
                    f"{force_tool} 的参数，必须包含 request_summary 对象、days 数组和 transport 数组。"
                    "可附 answer 字符串；不要输出工具调用、工具名称包装或 Markdown。"
                    "按已有证据修正失败字段，保留用户需求与受保护事实，未知信息仍待确认。"
                    "下面是本轮真实提交工具的参数与来源规则：\n"
                    + json.dumps(selected, ensure_ascii=False)
                ),
            }]
        elif tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
            if force_tool:
                if self._supports_forced_tool_choice:
                    payload["tool_choice"] = {
                        "type": "function", "function": {"name": force_tool}
                    }
                else:
                    # Auto-only providers cannot guarantee a forced call; the loop still validates it.
                    selected = [
                        tool for tool in tools
                        if (tool.get("function") or {}).get("name") == force_tool
                    ]
                    if not selected:
                        raise ValueError("force_tool 指定的工具不在 tools 中")
                    payload["tools"] = selected
                    payload["messages"] = [
                        *payload["messages"],
                        {"role": "user", "content": (
                            f"本轮请仅调用工具 {force_tool}，不要以普通文本作答。"
                            "遵守现有数据来源和校验要求，未确认信息必须如实披露。"
                        )},
                    ]
        if self._disable_thinking or (force_tool and self._disable_thinking_on_forced_tool):
            payload["extra_body"] = {"thinking": {"type": "disabled"}}
        return json_regeneration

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
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        json_regeneration = self._apply_tool_options(payload, tools, force_tool)
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        started = time.perf_counter()
        raw_response = await self._wait_request(self._call_with_retry(payload))
        latency_ms = int((time.perf_counter() - started) * 1000)
        return self._completion_response(raw_response, latency_ms, json_regeneration=json_regeneration)

    def _completion_response(self, raw_response: Any, latency_ms: int, *, json_regeneration: bool = False) -> LLMResponse:
        response = _decode_completion_response(raw_response)
        choices = _response_field(response, "choices")
        if not isinstance(choices, (list, tuple)) or not choices:
            raise TypeError("LLM 响应协议错误：缺少非空 choices")
        choice = choices[0]
        message = _response_field(choice, "message")
        if message is None:
            raise TypeError("LLM 响应协议错误：choices[0] 缺少 message")
        normalized = self.normalize_message(message)
        finish_reason = _response_field(choice, "finish_reason", "") or ""
        return LLMResponse(
            message=_json_regeneration_submission(normalized, finish_reason) if json_regeneration else normalized,
            usage=_completion_usage(_response_field(response, "usage")),
            latency_ms=latency_ms,
            finish_reason=finish_reason,
            raw=raw_response,
        )

    async def complete_streamed(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
        *, model: str, on_answer: Callable[[str], None], temperature: float = 0.0,
        force_tool: str | None = None, max_tokens: int | None = None,
        on_progress: Callable[[AnswerPhase], None] | None = None,
    ) -> LLMResponse:
        budget = [MAX_RETRIES]

        def request():
            return self._stream_response(
                messages, tools, model=model, on_answer=on_answer, temperature=temperature,
                force_tool=force_tool, max_tokens=max_tokens, on_progress=on_progress, request_budget=budget,
            )

        async def complete() -> LLMResponse:
            try:
                return await request()
            except Exception as error:
                if (getattr(error, "llm_failure_stage", None) != "llm_stream"
                        or not _transient_stream_error(error) or not budget[0]
                        or remaining_seconds() == 0):
                    raise
                prior = getattr(error, "usage", {})
                budget[0] = 1
                try:
                    response = await request()
                except BaseException as failure:
                    failure.usage = _sum_request_usage(getattr(failure, "usage", {}), prior)
                    raise
                response.usage = _sum_request_usage(response.usage, prior)
                return response

        return await self._wait_request(complete())

    async def _wait_request(self, request: Coroutine[Any, Any, _Result]) -> _Result:
        remaining = remaining_seconds()
        timeout_s = self._timeout_s if remaining is None else min(self._timeout_s, remaining)
        task = asyncio.create_task(request)
        try:
            completed, _ = await asyncio.wait({task}, timeout=max(0.0, timeout_s))
            if task in completed:
                return task.result()
            raise ModelRequestTimeout("云端模型请求达到绝对时限，保留已有结果")
        except BaseException as error:
            if not task.done():
                task.cancel()
                try:
                    # SDK iteration can await response closure while unwinding cancellation.
                    async with asyncio.timeout(min(1.0, self._timeout_s)):
                        await task
                except BaseException as failure:
                    usage = getattr(failure, "usage", {}) or getattr(failure.__cause__, "usage", {})
                    if usage:
                        error.usage = usage
                    raise error from failure
            raise

    async def _stream_response(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
        *, model: str, on_answer: Callable[[str], None], temperature: float = 0.0,
        force_tool: str | None = None, max_tokens: int | None = None,
        on_progress: Callable[[AnswerPhase], None] | None = None,
        request_budget: list[int] | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model, "messages": messages, "temperature": temperature,
            "stream": True, "stream_options": {"include_usage": True},
        }
        json_regeneration = self._apply_tool_options(payload, tools, force_tool)
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        started = time.perf_counter()
        stream = await self._call_with_retry(payload, request_budget=request_budget)
        if not hasattr(stream, "__aiter__"):
            return self._completion_response(stream, int((time.perf_counter() - started) * 1000),
                                             json_regeneration=json_regeneration)
        content = ""
        calls: dict[int, dict[str, Any]] = {}
        usage: dict[str, int] = {}
        finish_reason = ""
        last_answer = ""
        last_phase: AnswerPhase = "model"
        outcome = "success"
        try:
            async for chunk in stream:
                usage_obj = _response_field(chunk, "usage")
                if usage_obj:
                    usage = _completion_usage(usage_obj)
                for choice in _response_field(chunk, "choices", []) or []:
                    if _response_field(choice, "index", 0) != 0:
                        continue
                    finish_reason = _response_field(choice, "finish_reason") or finish_reason
                    delta = _response_field(choice, "delta")
                    content += _response_field(delta, "content", "") or ""
                    for fragment in _response_field(delta, "tool_calls", []) or []:
                        index = _response_field(fragment, "index", 0)
                        call = calls.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                        call["id"] += _response_field(fragment, "id", "") or ""
                        function = _response_field(fragment, "function")
                        call["function"]["name"] += _response_field(function, "name", "") or ""
                        call["function"]["arguments"] += _response_field(function, "arguments", "") or ""
                    answers = ([answer_snapshot(content)] if json_regeneration else
                               [answer_snapshot(call["function"]["arguments"]) for call in calls.values()
                                if call["function"]["name"] in {"submit_answer", "local__submit_answer"}])
                    answer = answers[0][0] if answers else content if not calls else ""
                    if answer != last_answer:
                        on_answer(answer)
                        last_answer = answer
                    phase: AnswerPhase = "itinerary" if answers and answers[0][1] else "answer" if answer else "model"
                    if on_progress is not None and phase != last_phase:
                        on_progress(phase)
                        last_phase = phase
        except BaseException as error:
            outcome = type(error).__name__
            if isinstance(error, (APIError, httpx.TransportError)):
                error.llm_failure_stage = "llm_stream"
            on_answer("")
            error.usage = usage
            raise
        finally:
            record_attempt(stage="stream", outcome=outcome, duration_ms=int((time.perf_counter() - started) * 1000), remaining_s=remaining_seconds())
            try:
                await stream.close()
            except BaseException as error:
                on_answer("")
                error.usage = usage
                raise
        if not finish_reason:
            on_answer("")
            error = TypeError("LLM 流式响应提前结束，缺少 finish_reason")
            error.usage = usage
            raise error
        if on_progress is not None:
            on_progress("validating")
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = [calls[index] for index in sorted(calls)]
        if json_regeneration:
            message = _json_regeneration_submission(message, finish_reason)
            if not message.get("tool_calls"):
                on_answer("")
        return LLMResponse(message=message, usage=usage, latency_ms=int((time.perf_counter() - started) * 1000), finish_reason=finish_reason)

    async def _call_with_retry(self, payload: dict[str, Any], *, request_budget: list[int] | None = None) -> Any:
        """仅对限流、服务端错误和网络瞬态错误进行指数退避重试。"""
        payload = redact_value(payload, credentials_only=self._local_privacy)
        last_error: Exception | None = None
        attempts = MAX_RETRIES if request_budget is None else request_budget[0]
        for attempt in range(attempts):
            remaining = remaining_seconds()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("任务剩余时间已耗尽")
            started = time.perf_counter()
            outcome = "success"
            status_code = None
            try:
                before_model_request()
                if request_budget is not None:
                    request_budget[0] -= 1
                options = {"timeout": min(self._timeout_s, remaining)} if remaining is not None else {}
                return await self._client.chat.completions.create(**payload, **options)
            except APIStatusError as error:
                outcome = type(error).__name__
                status_code = error.status_code
                if error.status_code not in RETRYABLE_STATUS:
                    raise
                last_error = error
                log.warning(
                    "LLM status %s, retry %d/%d",
                    error.status_code,
                    attempt + 1,
                    MAX_RETRIES,
                )
            except (APITimeoutError, APIConnectionError) as error:
                outcome = type(error).__name__
                last_error = error
                log.warning(
                    "LLM connection error %s, retry %d/%d",
                    type(error).__name__,
                    attempt + 1,
                    MAX_RETRIES,
                )
            except BaseException as error:
                outcome = type(error).__name__
                raise
            finally:
                record_attempt(stage="headers" if payload.get("stream") else "completion", attempt=attempt + 1, duration_ms=int((time.perf_counter() - started) * 1000), outcome=outcome, status_code=status_code, remaining_s=remaining_seconds())
            if attempt < attempts - 1:
                delay = BACKOFF_BASE * (2**attempt)
                remaining = remaining_seconds()
                if remaining is not None and remaining <= delay:
                    raise TimeoutError("任务剩余时间不足以继续重试") from None
                await asyncio.sleep(delay)

        if last_error is None:
            raise RuntimeError("LLM request failed without an error")
        raise last_error

    def normalize_message(self, raw_message: Any) -> dict[str, Any]:
        """转换为纯字典，保留 tool_calls 并去除 None 字段。"""
        if isinstance(raw_message, dict):
            message = dict(raw_message)
        elif hasattr(raw_message, "model_dump"):
            message = raw_message.model_dump(exclude_none=True)
        elif hasattr(raw_message, "dict"):
            message = raw_message.dict(exclude_none=True)
        else:
            raise TypeError("模型消息必须是 dict 或支持 model_dump 的对象")

        message = {key: value for key, value in message.items() if value is not None}
        message.setdefault("role", "assistant")
        for tool_call in message.get("tool_calls", []) or []:
            if isinstance(tool_call, dict):
                tool_call.setdefault("type", "function")
        return message

    def estimate_cost(self, usage: dict[str, int], model: str) -> float:
        """按模型单价计算成本，未登记模型时回退到 default。"""
        price = self._price.get(model) or self._price.get("default")
        if not price:
            return 0.0
        cached = usage.get("cached_tokens", 0) or 0
        prompt_tokens = usage.get("prompt_tokens", 0) or 0
        fresh_input = max(0, prompt_tokens - cached)
        return round(
            fresh_input / 1_000_000 * price.get("input", 0.0)
            + cached
            / 1_000_000
            * price.get("cached_input", price.get("input", 0.0))
            + (usage.get("completion_tokens", 0) or 0)
            / 1_000_000
            * price.get("output", 0.0),
            6,
        )


def _json_regeneration_submission(message: dict[str, Any], finish_reason: str) -> dict[str, Any]:
    if finish_reason in {"length", "content_filter"}:
        return {key: value for key, value in message.items() if key != "tool_calls"}
    content = message.get("content")
    if not isinstance(content, str):
        return message
    try:
        candidate = json.loads(content)
    except json.JSONDecodeError:
        return message
    if (not isinstance(candidate, dict) or not isinstance(candidate.get("request_summary"), dict)
            or not isinstance(candidate.get("days"), list) or not isinstance(candidate.get("transport"), list)
            or ("answer" in candidate and not isinstance(candidate["answer"], str))):
        return message
    # This is a candidate submission; all existing schema, evidence and lock checks still run.
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": f"json-regeneration-{uuid4().hex}", "type": "function",
        "function": {"name": "local__submit_answer", "arguments": content},
    }]}


def _sum_request_usage(current: dict[str, int], prior: dict[str, int]) -> dict[str, int]:
    usage = dict(current)
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
        if key != "cached_tokens" or key in current and key in prior:
            usage[key] = current.get(key, 0) + prior.get(key, 0)
        else:
            usage.pop(key, None)
    return usage


def _completion_usage(usage: Any) -> dict[str, int]:
    result = {
        "prompt_tokens": _response_field(usage, "prompt_tokens", 0) or 0,
        "completion_tokens": _response_field(usage, "completion_tokens", 0) or 0,
    }
    for path in (
        ("prompt_tokens_details", "cached_tokens"),
        ("prompt_cache_hit_tokens",),
        ("cached_tokens",),
    ):
        current = usage
        for key in path:
            current = _response_field(current, key)
            if current is None:
                break
        if type(current) is int and current >= 0:
            result["cached_tokens"] = current
            break
    return result


def _decode_completion_response(response: Any) -> Any:
    """Decode providers that return a JSON-encoded ChatCompletion string."""

    if not isinstance(response, str):
        return response
    try:
        decoded = json.loads(response)
    except json.JSONDecodeError as error:
        raise TypeError(
            "LLM 响应协议错误：服务端返回纯文本，期望 ChatCompletion JSON"
        ) from error
    if not isinstance(decoded, dict):
        raise TypeError("LLM 响应协议错误：JSON 顶层必须是对象")
    return decoded


def _response_field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)
