"""Multi-backend public travel guide search (Bocha -> Tavily -> Wikivoyage/Wikipedia)."""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import os
import re
import socket
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from agent.config import DATA_ROOT, PROJECT_ROOT, settings  # noqa: F401
from agent.integrations.providers import ProviderMeta, ProviderResult, SQLiteRateLimiter
from agent.integrations.quota import get_quota_store
from agent.paths import data_root
from agent.schemas import ToolSpec
from agent.security import (
    make_pinned_async_transport,
    order_pinned_ips,
    redact_credentials,
    resolve_and_validate_outbound_url,
    validate_outbound_url,
)

_DEFAULT_DATA_ROOT = DATA_ROOT


def _effective_data_root() -> Path:
    return DATA_ROOT if DATA_ROOT != _DEFAULT_DATA_ROOT else data_root()

TOOL_NAME = "data__guide_search"
CAPABILITY = "search"
CACHE_TTL_S = 48 * 3600

_BOCHA_URL = "https://api.bochaai.com/v1/web-search"
_TAVILY_URL = "https://api.tavily.com/search"
_WIKIVOYAGE_ZH_URL = "https://zh.wikivoyage.org/w/api.php"
_WIKIPEDIA_ZH_URL = "https://zh.wikipedia.org/w/api.php"
_WIKIVOYAGE_EN_URL = "https://en.wikivoyage.org/w/api.php"

_ATTRIBUTION = "公开旅游攻略与百科检索（仅供路线与灵感参考）"
_USER_AGENT = "TravelAgent/1.0 (Public Travel Guide Discovery; +https://localhost)"
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_REAL_ASYNC_CLIENT = httpx.AsyncClient
_REAL_HTTPX_HANDLE_ASYNC_REQUEST = httpx.AsyncHTTPTransport.handle_async_request


def _default_resolve_host(host: str) -> list[str]:
    return [info[4][0] for info in socket.getaddrinfo(host, None) if info[4]]


_resolve_host = _default_resolve_host


async def _validated_outbound_url(url: str) -> str:
    if httpx.AsyncClient is _REAL_ASYNC_CLIENT or _resolve_host is not _default_resolve_host:
        return await asyncio.to_thread(validate_outbound_url, url, resolve=_resolve_host)
    return validate_outbound_url(url, resolve=lambda _host: ["93.184.216.34"])


async def _resolve_validated_outbound_url(url: str) -> tuple[str, list[str]]:
    if httpx.AsyncClient is _REAL_ASYNC_CLIENT or _resolve_host is not _default_resolve_host:
        return await asyncio.to_thread(resolve_and_validate_outbound_url, url, resolve=_resolve_host)
    return resolve_and_validate_outbound_url(url, resolve=lambda _host: ["93.184.216.34"])


def _clean_snippet(raw: Any, limit: int = 320) -> str:
    text = html.unescape(_HTML_TAG_RE.sub("", str(raw or "")))
    text = re.sub(r"\s+", " ", text).strip()
    return redact_credentials(text)[:limit]


def _safe_public_url(raw: Any) -> str:
    url = str(raw or "").strip()
    if not url or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        return ""
    try:
        parsed = urlsplit(url)
    except ValueError:
        return ""
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return ""
    if parsed.username or parsed.password or "@" in parsed.netloc:
        return ""
    return url[:300]


def guide_search_configuration() -> dict[str, Any]:
    """Return non-secret runtime configuration summary for public guide search."""
    enabled = bool(getattr(settings, "guide_search_enabled", True))
    has_bocha = bool(str(getattr(settings, "bocha_api_key", "") or "").strip())
    has_tavily = bool(str(getattr(settings, "tavily_api_key", "") or "").strip())
    backends: list[str] = []
    if has_bocha:
        backends.append("bocha")
    if has_tavily:
        backends.append("tavily")
    if enabled:
        backends.extend(["wikivoyage_zh", "wikipedia_zh", "wikivoyage_en"])
    if not enabled:
        primary = "disabled"
        label = "已禁用"
        reason = "GUIDE_SEARCH_ENABLED=false，公开攻略搜索已关闭。"
    elif has_bocha:
        primary = "bocha"
        label = "博查全网攻略检索 + 百科兜底"
        reason = "已配置 BOCHA_API_KEY，优先使用博查中文全网攻略检索，失败时自动降级到开源百科。"
    elif has_tavily:
        primary = "tavily"
        label = "Tavily 全网攻略检索 + 百科兜底"
        reason = "已配置 TAVILY_API_KEY，优先使用 Tavily 攻略检索，失败时自动降级到开源百科。"
    else:
        primary = "wikivoyage"
        label = "Wikivoyage / 维基百科零配置攻略"
        reason = "零 Key 开源旅行百科就绪；如需中文全网攻略检索，可在 .env 选填 BOCHA_API_KEY 或 TAVILY_API_KEY。"
    daily_or_monthly = {}
    try:
        tavily_snap = get_quota_store().snapshot().get("tavily", {})
        daily_or_monthly = {
            "monthly_used": int(tavily_snap.get("used", 0)),
            "monthly_limit": int(tavily_snap.get("limit", int(getattr(settings, "tavily_monthly_limit", 1000) or 0))),
            "monthly_remaining": int(tavily_snap.get("remaining", 0)),
        }
    except Exception:  # noqa: BLE001
        daily_or_monthly = {}
    return {
        "enabled": enabled,
        "configured": enabled,
        "has_bocha": has_bocha,
        "has_tavily": has_tavily,
        "backend": primary,
        "backend_label": label,
        "backends": backends,
        "reason": reason,
        **daily_or_monthly,
    }


def guide_search_spec() -> ToolSpec:
    """Return the native ToolSpec for zero-login public travel guide discovery."""
    timeout_s = max(5, min(60, int(float(getattr(settings, "guide_search_timeout_s", 12.0) or 12.0))))
    return ToolSpec(
        external_name=TOOL_NAME,
        kind="native",
        namespace="data",
        real_name="guide_search",
        capability=CAPABILITY,
        side_effect="read",
        description=(
            "免登录搜索目的地公开旅游攻略、必去景点、地道美食与游玩动线参考（支持中文全网检索与 Wikivoyage/Wikipedia 旅游百科兜底）；"
            "仅提供景点口碑与路线灵感，不作为实时票价、车次或天气核验依据。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1, "description": "攻略搜索关键词，如「成都 3日游 必去景点 美食攻略」"},
                "destination": {"type": "string", "description": "目的地城市或景区名，如「成都」"},
                "days": {"type": "integer", "minimum": 1, "maximum": 30, "description": "行程天数（可选）"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 8, "description": "返回条目数上限"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        timeout_s=timeout_s,
        max_result_chars=8_000,
    )


class GuideSearchProvider:
    """Waterfall public travel guide searcher with SSRF checks and 6h disk cache."""

    def __init__(
        self,
        *,
        timeout_s: float | None = None,
        cache_dir: Path | str | None = None,
        limiter: SQLiteRateLimiter | None = None,
        quota_db: str | Path | None = None,
    ) -> None:
        self.timeout_s = float(timeout_s or getattr(settings, "guide_search_timeout_s", 12.0) or 12.0)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.limiter = limiter
        self.quota_db = quota_db
        self.meta = ProviderMeta(
            id="guide_search",
            capability=CAPABILITY,
            tier="T2",
            freshness_ttl_s=CACHE_TTL_S,
            cache_ttl_s=CACHE_TTL_S,
            quota_per_min=30,
            license_note="公开网页攻略与 Wikivoyage/Wikipedia 旅游指南检索",
        )

    def is_enabled(self) -> bool:
        return bool(getattr(settings, "guide_search_enabled", True))

    async def health(self) -> bool:
        return self.is_enabled()

    def _cache_file(self, params: dict[str, Any]) -> Path | None:
        env_root = os.environ.get("GUIDE_SEARCH_CACHE_DIR", "").strip()
        root_base = _effective_data_root()
        if self.cache_dir is not None:
            root = self.cache_dir
        elif env_root:
            candidate = Path(env_root).expanduser()
            root = candidate if candidate.is_absolute() else (root_base / candidate).resolve()
        else:
            root = root_base / "data" / "cache" / "guide_search"
        digest = hashlib.sha256(
            json.dumps(params, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return root / f"{digest}.json"

    def _read_cache_with_meta(self, cache_file: Path | None) -> tuple[dict[str, Any], float] | None:
        if cache_file is None or not cache_file.exists():
            return None
        try:
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(raw, dict):
            return None
        stored_at = raw.get("stored_at")
        payload = raw.get("payload")
        if not isinstance(stored_at, (int, float)) or not isinstance(payload, dict):
            return None
        ttl_s = raw.get("ttl_s")
        effective_ttl = float(ttl_s) if isinstance(ttl_s, (int, float)) and ttl_s > 0 else CACHE_TTL_S
        if time.time() - float(stored_at) > effective_ttl:
            return None
        if not payload.get("items") and not payload.get("answer"):
            return None
        return payload, min(float(stored_at), time.time())

    def _read_cache(self, cache_file: Path | None) -> dict[str, Any] | None:
        entry = self._read_cache_with_meta(cache_file)
        return entry[0] if entry is not None else None

    def _write_cache(self, cache_file: Path | None, payload: dict[str, Any], *, ttl_s: int | None = None) -> None:
        if cache_file is None:
            return
        if not payload.get("items") and not payload.get("answer"):
            return
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_name(f".{cache_file.name}.{uuid.uuid4().hex}.tmp")
            try:
                body: dict[str, Any] = {"stored_at": time.time(), "payload": payload}
                if ttl_s is not None and ttl_s > 0:
                    body["ttl_s"] = int(ttl_s)
                tmp.write_text(
                    json.dumps(body, ensure_ascii=False),
                    encoding="utf-8",
                )
                os.replace(tmp, cache_file)
            finally:
                tmp.unlink(missing_ok=True)
            files = sorted(
                cache_file.parent.glob("*.json"),
                key=lambda p: p.stat().st_mtime,
            )
            for stale in files[:-256]:
                stale.unlink(missing_ok=True)
        except OSError:
            return

    async def _request_json(
        self,
        method: str,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        target_url, pinned_ips = await _resolve_validated_outbound_url(url)
        if self.limiter is not None:
            await self.limiter.acquire("guide_search")
        req_headers = {"User-Agent": _USER_AGENT, **(headers or {})}
        client_kwargs: dict[str, Any] = {
            "timeout": self.timeout_s,
            "follow_redirects": False,
            "trust_env": False,
        }
        if pinned_ips and httpx.AsyncClient is _REAL_ASYNC_CLIENT:
            host = (urlsplit(target_url).hostname or "").rstrip(".").lower()
            if host:
                client_kwargs["transport"] = make_pinned_async_transport(
                    httpx.AsyncHTTPTransport,
                    pinned_ips={host: order_pinned_ips(pinned_ips)},
                    resolve=_resolve_host,
                    real_base_handler=_REAL_HTTPX_HANDLE_ASYNC_REQUEST,
                )
        async with httpx.AsyncClient(**client_kwargs) as client:
            if method == "POST":
                response = await client.post(target_url, json=json_body, headers=req_headers)
            else:
                response = await client.get(target_url, params=params, headers=req_headers)
            response.raise_for_status()
            payload = response.json()
        if not isinstance(payload, dict):
            raise TypeError("invalid guide search response")
        return payload

    async def _search_bocha(self, search_query: str, destination: str, limit: int) -> dict[str, Any] | None:
        api_key = str(getattr(settings, "bocha_api_key", "") or "").strip()
        if not api_key:
            return None
        payload = await self._request_json(
            "POST",
            _BOCHA_URL,
            json_body={
                "query": search_query,
                "freshness": "noLimit",
                "summary": True,
                "count": limit,
            },
            headers={"Authorization": f"Bearer {api_key}"},
        )
        data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
        web_pages = (data.get("webPages") or {}) if isinstance(data, dict) else {}
        rows = web_pages.get("value") if isinstance(web_pages, dict) else None
        if not isinstance(rows, list):
            return None
        items: list[dict[str, Any]] = []
        for row in rows[:limit]:
            if not isinstance(row, dict):
                continue
            title = _clean_snippet(row.get("name") or row.get("title"), 80)
            url = _safe_public_url(row.get("url"))
            snippet = _clean_snippet(row.get("summary") or row.get("snippet") or "", 320)
            if not title or not url:
                continue
            items.append({
                "title": title,
                "url": url,
                "snippet": snippet,
                "source_name": _clean_snippet(row.get("siteName") or "公开攻略网页", 40) or "公开攻略网页",
                "backend": "bocha",
                "published_at": _clean_snippet(row.get("dateLastCrawled") or row.get("datePublished"), 32),
                "source_access": "public",
            })
        if not items:
            return None
        return _build_guide_payload(
            query=search_query,
            destination=destination,
            backend="bocha",
            backend_label="博查全网攻略",
            items=items,
        )

    async def _search_tavily(self, search_query: str, destination: str, limit: int) -> dict[str, Any] | None:
        api_key = str(getattr(settings, "tavily_api_key", "") or "").strip()
        if not api_key:
            return None
        monthly_limit = int(getattr(settings, "tavily_monthly_limit", 1000) or 0)
        quota_store = get_quota_store(self.quota_db)
        reserved_at = datetime.now(UTC)
        allowed, _used = await asyncio.to_thread(
            quota_store.allow_and_reserve,
            "tavily",
            period="month",
            limit=monthly_limit,
            now=reserved_at,
        )
        if not allowed:
            return None
        try:
            payload = await self._request_json(
                "POST",
                _TAVILY_URL,
                json_body={
                    "api_key": api_key,
                    "query": search_query,
                    "search_depth": "basic",
                    "include_answer": True,
                    "max_results": limit,
                    "topic": "general",
                },
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code >= 500 or exc.response.status_code == 429:
                await asyncio.to_thread(quota_store.release, "tavily", period="month", now=reserved_at)
            raise
        except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPError, ValueError):
            await asyncio.to_thread(quota_store.release, "tavily", period="month", now=reserved_at)
            raise
        rows = payload.get("results")
        if not isinstance(rows, list):
            rows = []
        items: list[dict[str, Any]] = []
        for row in rows[:limit]:
            if not isinstance(row, dict):
                continue
            title = _clean_snippet(row.get("title"), 80)
            url = _safe_public_url(row.get("url"))
            snippet = _clean_snippet(row.get("content") or row.get("snippet") or "", 320)
            if not title or not url:
                continue
            items.append({
                "title": title,
                "url": url,
                "snippet": snippet,
                "source_name": "Tavily 网页攻略",
                "backend": "tavily",
                "published_at": _clean_snippet(row.get("published_date"), 32),
                "source_access": "public",
            })
        answer = _clean_snippet(payload.get("answer"), 600)
        if not items and not answer:
            return None
        return _build_guide_payload(
            query=search_query,
            destination=destination,
            backend="tavily",
            backend_label="Tavily 全网攻略",
            items=items,
            answer=answer,
        )

    async def _query_mediawiki(
        self,
        endpoint: str,
        *,
        host: str,
        backend: str,
        source_name: str,
        search_terms: list[str],
        limit: int,
    ) -> list[dict[str, Any]]:
        seen_titles: set[str] = set()
        items: list[dict[str, Any]] = []
        for term in search_terms:
            clean_term = term.strip()
            if not clean_term or len(items) >= limit:
                continue
            payload = await self._request_json(
                "GET",
                endpoint,
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": clean_term,
                    "format": "json",
                    "utf8": "1",
                    "srlimit": str(limit),
                },
            )
            query_obj = payload.get("query") if isinstance(payload.get("query"), dict) else {}
            rows = query_obj.get("search") if isinstance(query_obj.get("search"), list) else []
            for row in rows:
                if not isinstance(row, dict) or len(items) >= limit:
                    continue
                title = _clean_snippet(row.get("title"), 80)
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)
                snippet = _clean_snippet(row.get("snippet"), 280)
                article_url = f"https://{host}/wiki/{quote(title.replace(' ', '_'))}"
                items.append({
                    "title": title,
                    "url": article_url,
                    "snippet": snippet,
                    "source_name": source_name,
                    "backend": backend,
                    "published_at": _clean_snippet(row.get("timestamp"), 32),
                    "source_access": "public",
                })
        return items

    async def _search_open_wiki(self, search_query: str, destination: str, limit: int) -> dict[str, Any] | None:
        dest = destination.strip() or search_query.strip()
        dest_short = dest.removesuffix("市")
        zh_terms = list(dict.fromkeys([dest, dest_short, f"{dest_short} 旅游", search_query]))
        items: list[dict[str, Any]] = []
        primary_backend = "wikivoyage_zh"
        label = "Wikivoyage 中文导游"
        try:
            wv_items = await self._query_mediawiki(
                _WIKIVOYAGE_ZH_URL,
                host="zh.wikivoyage.org",
                backend="wikivoyage_zh",
                source_name="Wikivoyage 中文",
                search_terms=zh_terms[:3],
                limit=limit,
            )
            items.extend(wv_items)
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            pass
        if len(items) < min(3, limit):
            try:
                wp_items = await self._query_mediawiki(
                    _WIKIPEDIA_ZH_URL,
                    host="zh.wikipedia.org",
                    backend="wikipedia_zh",
                    source_name="维基百科",
                    search_terms=[f"{dest_short} 旅游景点", dest_short][:2],
                    limit=max(1, limit - len(items)),
                )
                if not items and wp_items:
                    primary_backend = "wikipedia_zh"
                    label = "维基百科目的地指南"
                items.extend(wp_items)
            except (httpx.HTTPError, KeyError, TypeError, ValueError):
                pass
        if not items:
            try:
                en_items = await self._query_mediawiki(
                    _WIKIVOYAGE_EN_URL,
                    host="en.wikivoyage.org",
                    backend="wikivoyage_en",
                    source_name="Wikivoyage",
                    search_terms=[dest_short, search_query][:2],
                    limit=limit,
                )
                if en_items:
                    primary_backend = "wikivoyage_en"
                    label = "Wikivoyage Guide"
                    items.extend(en_items)
            except (httpx.HTTPError, KeyError, TypeError, ValueError):
                pass
        if not items:
            return None
        deduped: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for item in items:
            if item["url"] in seen_urls:
                continue
            seen_urls.add(item["url"])
            deduped.append(item)
        return _build_guide_payload(
            query=search_query,
            destination=destination,
            backend=primary_backend,
            backend_label=label,
            items=deduped[:limit],
        )

    async def fetch(self, **kwargs: Any) -> ProviderResult:
        if not bool(getattr(settings, "guide_search_enabled", True)):
            return ProviderResult(
                False,
                error_code="GUIDE_SEARCH_DISABLED",
                error_detail="GUIDE_SEARCH_DISABLED",
                attribution=_ATTRIBUTION,
            )
        raw_query = str(kwargs.get("query") or "").strip()
        destination = str(kwargs.get("destination") or "").strip()
        days_raw = kwargs.get("days")
        days = int(days_raw) if isinstance(days_raw, int) and not isinstance(days_raw, bool) and days_raw > 0 else None
        try:
            limit = max(1, min(8, int(kwargs.get("limit") or 6)))
        except (TypeError, ValueError):
            limit = 6
        if not raw_query and not destination:
            return ProviderResult(
                False,
                error_code="BAD_ARGUMENTS",
                error_detail="GUIDE_QUERY_REQUIRED",
                attribution=_ATTRIBUTION,
            )
        search_query = raw_query or f"{destination} 旅游攻略 必去景点 美食"
        active_backend = _active_guide_backend_key()
        cache_key = _normalized_guide_cache_key(
            search_query,
            destination,
            limit,
            days=days,
            backend_key=active_backend,
        )
        cache_file = self._cache_file(cache_key)
        cached_entry = self._read_cache_with_meta(cache_file)
        if cached_entry is not None:
            cached_payload, cached_at = cached_entry
            return ProviderResult(
                True,
                data=cached_payload,
                provider_id="guide_search",
                fetched_at=datetime.fromtimestamp(cached_at, UTC),
                attribution=_ATTRIBUTION,
                extra={"cached": True},
            )

        last_error = "GUIDE_SEARCH_EMPTY"
        for runner in (
            lambda: self._search_bocha(search_query, destination, limit),
            lambda: self._search_tavily(search_query, destination, limit),
            lambda: self._search_open_wiki(search_query, destination, limit),
        ):
            try:
                result_payload = await runner()
            except httpx.TimeoutException:
                last_error = "GUIDE_SEARCH_TIMEOUT"
                continue
            except httpx.ConnectError:
                last_error = "GUIDE_SEARCH_CONNECTION_ERROR"
                continue
            except httpx.HTTPStatusError as exc:
                last_error = f"GUIDE_SEARCH_HTTP_{exc.response.status_code}"
                continue
            except (httpx.HTTPError, KeyError, TypeError, ValueError):
                last_error = "GUIDE_SEARCH_FAILED"
                continue
            if result_payload is not None and (result_payload.get("items") or result_payload.get("answer")):
                actual_backend = str(result_payload.get("backend") or active_backend)
                degraded_fallback = (
                    actual_backend.startswith(("wikivoyage", "wikipedia"))
                    and active_backend != "wikivoyage"
                )
                self._write_cache(cache_file, result_payload, ttl_s=300 if degraded_fallback else None)
                if degraded_fallback:
                    fallback_cache_file = self._cache_file(
                        _normalized_guide_cache_key(
                            search_query,
                            destination,
                            limit,
                            days=days,
                            backend_key="wikivoyage",
                        )
                    )
                    self._write_cache(fallback_cache_file, result_payload)
                return ProviderResult(
                    True,
                    data=result_payload,
                    provider_id=self.meta.id,
                    fetched_at=datetime.now(UTC),
                    attribution=_ATTRIBUTION,
                    extra={"backend": actual_backend},
                )

        return ProviderResult(
            False,
            error_code="GUIDE_SEARCH_UNAVAILABLE",
            error_detail=last_error,
            provider_id="guide_search",
            attribution=_ATTRIBUTION,
        )


_GUIDE_TOPIC_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("food", ("美食", "吃", "小吃", "夜市", "火锅", "早茶", "馆子", "餐馆")),
    ("family", ("亲子", "孩子", "儿童", "遛娃", "老人", "长辈", "家庭")),
    ("museum", ("博物馆", "美术馆", "古迹", "文物", "历史", "文化")),
    ("pitfall", ("避坑", "踩雷", "预约", "门票", "闭馆", "防坑")),
    ("night", ("夜景", "夜市", "夜游", "清吧", "酒吧")),
    ("classic", ("必去", "经典", "游玩", "攻略", "景点", "路线", "几日游", "日游", "旅游")),
)


def _active_guide_backend_key() -> str:
    if str(getattr(settings, "bocha_api_key", "") or "").strip():
        return "bocha"
    if str(getattr(settings, "tavily_api_key", "") or "").strip():
        return "tavily"
    return "wikivoyage"


_CN_DURATION_DIGITS: dict[str, int] = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}
_DURATION_TOKEN_RE = re.compile(r"([一二两三四五六七八九十\d]+)\s*(天|日游?|晚)")


def _parse_duration_count(token: str) -> int | str:
    if token.isdigit():
        return int(token)
    if token in _CN_DURATION_DIGITS:
        return _CN_DURATION_DIGITS[token]
    if len(token) == 2 and token.startswith("十") and token[1] in _CN_DURATION_DIGITS:
        return 10 + _CN_DURATION_DIGITS[token[1]]
    if len(token) == 2 and token.endswith("十") and token[0] in _CN_DURATION_DIGITS:
        return _CN_DURATION_DIGITS[token[0]] * 10
    if (
        len(token) == 3
        and token[1] == "十"
        and token[0] in _CN_DURATION_DIGITS
        and token[2] in _CN_DURATION_DIGITS
    ):
        return _CN_DURATION_DIGITS[token[0]] * 10 + _CN_DURATION_DIGITS[token[2]]
    return token


def _normalized_guide_cache_key(
    search_query: str,
    destination: str,
    limit: int,
    *,
    days: int | None = None,
    backend_key: str | None = None,
) -> dict[str, Any]:
    dest_short = (destination or "").strip().removesuffix("市")
    extra: dict[str, Any] = {}
    extracted_days: list[int | str] = []
    extracted_nights: list[int | str] = []
    for raw_num, unit in _DURATION_TOKEN_RE.findall(search_query):
        parsed_val = _parse_duration_count(raw_num)
        if unit == "晚":
            extracted_nights.append(parsed_val)
        else:
            extracted_days.append(parsed_val)
    if days is not None:
        extra["days"] = days
    elif extracted_days:
        extra["days"] = extracted_days[0] if len(extracted_days) == 1 else extracted_days
    if extracted_nights:
        extra["nights"] = extracted_nights[0] if len(extracted_nights) == 1 else extracted_nights
    if backend_key:
        extra["backend"] = backend_key
    if not dest_short:
        return {"query": search_query, "destination": "", "limit": limit, **extra}
    matched_topics = [
        tag for tag, keywords in _GUIDE_TOPIC_RULES if any(kw in search_query for kw in keywords)
    ]
    topic = "+".join(sorted(matched_topics)) if matched_topics else "general"
    stripped = re.sub(
        r"(?:[一二两三四五六七八九十\d]+\s*(?:天|日游?|晚)|旅游|旅行|攻略|推荐|必去|景点|美食|游玩|打卡|经典|线路|路线|怎么玩|亲子|避坑|\s)+",
        "",
        search_query.replace(destination, "").replace(dest_short, ""),
    ).strip()
    if stripped:
        return {"query": search_query, "destination": dest_short, "limit": limit, **extra}
    return {"destination": dest_short, "topic": topic, "limit": limit, **extra}


def _build_guide_payload(
    *,
    query: str,
    destination: str,
    backend: str,
    backend_label: str,
    items: list[dict[str, Any]],
    answer: str = "",
) -> dict[str, Any]:
    lines = [
        f"- {item['title']}：{item['snippet'][:140]}"
        if item.get("snippet")
        else f"- {item['title']}"
        for item in items[:5]
    ]
    summary = answer.strip() if answer.strip() else "\n".join(lines)
    return {
        "query": query[:120],
        "destination": destination[:60],
        "backend": backend,
        "backend_label": backend_label,
        "answer": redact_credentials(summary)[:1200],
        "items": items,
    }
