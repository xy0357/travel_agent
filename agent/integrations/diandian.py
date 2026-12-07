"""Optional OpenCLI 点点 adapter; generated answers are discovery hints only."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from agent.config import settings
from agent.integrations.content import note_identity_from_url
from agent.integrations.shared_browser import ensure_shared_browser
from agent.runtime.trace import mask
from agent.schemas import ToolSpec
from agent.security import redact_sensitive, safe_subprocess_env

TOOL_NAME = "data__diandian_ask"
TIMEOUT_S = 90
INNER_TIMEOUT_S = TIMEOUT_S - 18
SOURCE_LIMIT = 8


def clean_text(value: Any, limit: int = 6000) -> str:
    text = value if isinstance(value, str) else ""
    text = re.sub(r"https?://[^\s<>\"']+", lambda m: m.group().split("?")[0].split("#")[0], text)
    text = re.sub(r"(?i)\b(?:xsec_token|token|cookie)\s*[=:]\s*[^\s,;]+", "[redacted]", text)
    return redact_sensitive(mask(text))[:limit].strip()


def resolve_command() -> tuple[str, ...] | None:
    """Resolve npm's Windows shim to Node's JS entry, without cmd.exe."""
    executable = shutil.which("opencli")
    if not executable:
        return None
    if os.name != "nt":
        return (executable,)
    entry = Path(executable).parent / "node_modules/@jackwener/opencli/dist/src/main.js"
    node = shutil.which("node")
    return (node, str(entry)) if node and entry.is_file() else None


def tool_spec() -> ToolSpec:
    return ToolSpec(
        external_name=TOOL_NAME, kind="native", namespace="data", real_name="diandian_ask",
        description="系统预取专用：向小红书点点提问一次，返回未独立核验的建议和笔记线索，不能证明实时事实。",
        parameters={"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"], "additionalProperties": False},
        side_effect="write", idempotent=False, requires_approval=False,
        timeout_s=TIMEOUT_S + 10, max_result_chars=12_000, capability="search", costly=True,
    )


def _failure(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "tool": TOOL_NAME, "error": {"code": code, "message": message, "retryable": False}}


def normalize_result(raw: Any, *, expected_question: str | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    if isinstance(raw, dict) and raw.get("ok") is True and "data" in raw:
        raw = raw["data"]
    if isinstance(raw, list) and len(raw) == 1:
        raw = raw[0]
    if not isinstance(raw, dict):
        raise TypeError("response shape")
    if expected_question is not None and " ".join(str(raw.get("query") or "").split()) != " ".join(expected_question.split()):
        raise ValueError("question mismatch")
    answer = clean_text(raw.get("answer"))
    if not answer or not raw.get("message_id") or not raw.get("conversation_id"):
        raise ValueError("missing answer identity")
    if not isinstance(raw.get("sources", []), list):
        raise TypeError("sources shape")
    sources, private_urls, seen = [], {}, set()
    for item in (raw.get("sources") or [])[:SOURCE_LIMIT]:
        if not isinstance(item, dict):
            continue
        value = item.get("url")
        if not isinstance(value, str) or len(value) > 8192 or any(ord(c) < 32 for c in value):
            continue
        try:
            parsed = urlsplit(value)
            match = re.fullmatch(r"/explore/([0-9a-f]{24})/?", parsed.path, re.IGNORECASE)
            if (parsed.scheme != "https" or parsed.hostname not in {"xiaohongshu.com", "www.xiaohongshu.com"}
                    or parsed.username or parsed.password or parsed.port not in (None, 443) or not match):
                continue
        except ValueError:
            continue
        note_id = match[1].lower()
        if item.get("note_id") and str(item["note_id"]).lower() != note_id:
            continue
        canonical = f"https://{parsed.hostname}/explore/{note_id}"
        identity = note_identity_from_url(canonical)
        if identity in seen:
            continue
        seen.add(identity)
        token = parse_qs(parsed.query).get("xsec_token", [""])[0]
        if token:
            private_urls[identity] = value
        sources.append({
            "url": canonical, "note_id": note_id, "title": clean_text(item.get("title"), 150),
            "note_identity": identity, "source_access": "signed" if token else "unsigned",
        })
    return {
        "answer": answer, "sources": sources, "source_count": len(sources),
        "warning": clean_text(raw.get("warning"), 400), "independently_verified": False,
        "data_boundary": "untrusted_generated_advice",
    }, private_urls


def protect_rednote_search_result(envelope: dict[str, Any], private_urls: dict[str, str]) -> dict[str, Any]:
    from agent.integrations.content import search_card_items

    for card in search_card_items(envelope.get("data")):
        url = card.get("url") or card.get("link")
        identity = note_identity_from_url(url)
        if not identity:
            continue
        try:
            if parse_qs(urlsplit(url).query).get("xsec_token"):
                private_urls[identity] = url
        except ValueError:
            continue
    return public_detail_result(envelope)


def public_detail_result(value: Any) -> Any:
    """Strip private link parameters before registry externalization, not after it."""
    if isinstance(value, dict):
        return {key: public_detail_result(child) for key, child in value.items()
                if key.lower() not in {"xsec_token", "token", "cookie", "authorization", "xsec_source"}}
    if isinstance(value, list):
        return [public_detail_result(child) for child in value]
    if isinstance(value, str):
        # Some MCP versions wrap detail objects in a JSON string.
        try:
            decoded = json.loads(value)
        except ValueError:
            return clean_text(value, 200_000)
        if isinstance(decoded, (dict, list)):
            return json.dumps(public_detail_result(decoded), ensure_ascii=False)
        return clean_text(value, 200_000)
    return value


async def _read_bounded(
    stream: asyncio.StreamReader, limit: int, *, truncate: bool = False
) -> bytes:
    chunks, size = [], 0
    while chunk := await stream.read(8192):
        if truncate:
            if size < limit:
                take = min(len(chunk), limit - size)
                chunks.append(chunk[:take])
                size += take
            continue
        size += len(chunk)
        if size > limit:
            raise ValueError("output limit")
        chunks.append(chunk)
    return b"".join(chunks)


class DiandianProvider:
    def __init__(self, command: tuple[str, ...], limiter: Any = None, *, profile: str = ""):
        if profile and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}", profile):
            raise ValueError("invalid OpenCLI profile")
        self.command, self.limiter = command, limiter
        self.profile = profile
        self._initial_settings_profile = str(
            getattr(settings, "diandian_opencli_profile", "") or ""
        ).strip()
        self._fallback = _RequestState()
        self._request: ContextVar[_RequestState | None] = ContextVar("diandian_request", default=None)
        self._lock = asyncio.Lock()

    def _effective_profile(self) -> str:
        live_profile = str(getattr(settings, "diandian_opencli_profile", "") or "").strip()
        if self.profile and self.profile != self._initial_settings_profile:
            return self.profile
        return live_profile

    def _state(self) -> _RequestState:
        return self._request.get() or self._fallback

    @property
    def _private_urls(self) -> dict[str, str]:
        return self._state().urls

    @_private_urls.setter
    def _private_urls(self, value: dict[str, str]) -> None:
        self._state().urls = value

    @contextmanager
    def request_scope(self):
        state = _RequestState()
        token = self._request.set(state)
        try:
            yield
        finally:
            state.urls.clear()
            self._request.reset(token)

    def specs(self) -> list[ToolSpec]:
        return [tool_spec()]

    def detail_url(self, card: dict[str, Any]) -> str | None:
        return self._state().urls.get(card.get("note_identity"))

    async def call(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        if not bool(getattr(settings, "diandian_enabled", False)):
            return _failure("DIANDIAN_DISABLED", "点点发现功能已关闭。")
        async with self._lock:
            return await self._call(spec, args)

    async def _call(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        state = self._state()
        if state.used:
            return _failure("DIANDIAN_ALREADY_ATTEMPTED", "本轮已尝试点点，不重复发送。")
        question = clean_text(args.get("question"), 600)
        if not question or question.startswith("-"):
            return _failure("BAD_ARGUMENTS", "点点问题为空或无效。")
        profile = self._effective_profile()
        if profile and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}", profile):
            return _failure("BAD_ARGUMENTS", "无效的 OpenCLI profile。")
        state.used = True
        state.urls.clear()
        if self.limiter:
            await self.limiter.acquire("rednote")
        extra_env = {"NODE_USE_ENV_PROXY": "0"}
        if settings.rednote_cdp_endpoint:
            extra_env["REDNOTE_CDP_ENDPOINT"] = settings.rednote_cdp_endpoint
        for key in (
            "NODE_PATH",
            "PLAYWRIGHT_BROWSERS_PATH",
            "PLAYWRIGHT_MODULE_PATH",
            "REDNOTE_PLAYWRIGHT_MODULE",
            "TRAVEL_AGENT_DATA_ROOT",
            "OPENCLI_PROFILE_DIR",
        ):
            if key in os.environ:
                extra_env[key] = os.environ[key]
        env = safe_subprocess_env(extra_env, clear_proxy=True)
        process = None
        timed_out = False
        try:
            command = (*self.command, *(["--profile", profile] if profile else []),
                       "xiaohongshu", "ask", question, "--timeout", str(INNER_TIMEOUT_S),
                       "--source-limit", str(SOURCE_LIMIT), "-f", "json", "--trace", "off", "--window", "background")
            if settings.rednote_cdp_endpoint and not profile and len(self.command) == 2:
                entry = Path(self.command[1]).resolve()
                adapter = entry.parents[2] / "clis/xiaohongshu/ask.js"
                if adapter.is_file():
                    if not await ensure_shared_browser(settings.rednote_cdp_endpoint):
                        return _failure("DIANDIAN_BROWSER_UNAVAILABLE", "专用浏览器未就绪，自动恢复未完成；请检查专用窗口。")
                    from agent.paths import resource_root

                    script = resource_root() / "scripts/rednote/diandian_ask.cjs"
                    command = (self.command[0], str(script), str(adapter), settings.rednote_cdp_endpoint,
                               question, str(INNER_TIMEOUT_S), str(SOURCE_LIMIT))
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            async with asyncio.timeout(TIMEOUT_S + 5):
                out, err, _ = await asyncio.gather(
                    _read_bounded(process.stdout, 1_048_576),
                    _read_bounded(process.stderr, 65_536, truncate=True),
                    process.wait(),
                )
            if process.returncode:
                raw_diag = (out + err).decode("utf-8", errors="replace")
                diagnostic = raw_diag.lower()
                structured_code = ""
                for candidate_stream in (out, err):
                    try:
                        parsed = json.loads(candidate_stream.decode("utf-8-sig", errors="replace"))
                        if isinstance(parsed, dict):
                            err_obj = parsed.get("error")
                            if isinstance(err_obj, dict) and isinstance(err_obj.get("code"), str):
                                structured_code = err_obj["code"].strip().lower()
                                break
                    except (ValueError, TypeError):
                        pass
                diag_blob = f"{structured_code}\n{diagnostic}"
                code = "DIANDIAN_COMMAND_FAILED"
                if "extension" in diag_blob and ("not connected" in diag_blob or "missing" in diag_blob):
                    code = "DIANDIAN_BRIDGE_UNAVAILABLE"
                elif "auth_required" in diag_blob or "check login" in diag_blob:
                    code = "AUTH_REQUIRED"
                elif "security" in diag_blob or "安全验证" in diag_blob or "风控" in diag_blob:
                    code = "REDNOTE_ACCESS_RESTRICTED"
                elif "timeout" in diag_blob or "超时" in diag_blob:
                    code = "DIANDIAN_TIMEOUT"
                elif "diandian_page_changed" in diag_blob:
                    code = "DIANDIAN_PAGE_CHANGED"
                elif "diandian_playwright_missing" in diag_blob:
                    code = "DIANDIAN_PLAYWRIGHT_MISSING"
                elif "rednote_cdp_invalid" in diag_blob:
                    code = "REDNOTE_CDP_INVALID"
                elif "rednote_shared_browser_unavailable" in diag_blob:
                    code = "REDNOTE_SHARED_BROWSER_UNAVAILABLE"
                elif "diandian_browser_error" in diag_blob:
                    code = "DIANDIAN_BROWSER_ERROR"
                return _failure(code, "点点未完成提问，请检查浏览器连接、登录和页面状态；本轮不重发。")
            data, urls = normalize_result(json.loads(out.decode("utf-8-sig")), expected_question=question)
            state.urls = urls
            return {"ok": True, "tool": TOOL_NAME, "data": data, "meta": {"untrusted_content": True}}
        except TimeoutError:
            timed_out = True
            return _failure("DIANDIAN_TIMEOUT", "点点提问超时，本轮不重发。")
        except (ValueError, TypeError, OSError):
            return _failure("DIANDIAN_INVALID_RESPONSE", "点点响应格式异常或命令不可用，本轮不重发。")
        finally:
            if process is not None and process.returncode is None:
                stdin = getattr(process, "stdin", None)
                if stdin is not None:
                    with suppress(OSError, AttributeError):
                        stdin.close()
                if timed_out:
                    terminate = getattr(process, "terminate", None)
                    if os.name != "nt" and callable(terminate):
                        with suppress(ProcessLookupError):
                            terminate()
                    with suppress(TimeoutError):
                        await asyncio.wait_for(asyncio.shield(process.wait()), timeout=1.0)
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    await process.wait()


@dataclass
class _RequestState:
    used: bool = False
    urls: dict[str, str] = field(default_factory=dict)
