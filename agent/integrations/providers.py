"""Data provider contracts, routing and shared request limits."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

from agent.config import DATA_ROOT
from agent.operations.flags import FeatureFlags
from agent.paths import data_root, resolve_data_path
from agent.schemas import ToolSpec

_DEFAULT_DATA_ROOT = DATA_ROOT
_DEFAULT_RATE_LIMIT_DB_SETTING = str(
    (_DEFAULT_DATA_ROOT / "data" / "external_rate_limits.sqlite3").resolve()
)
_LIMITER_INIT_LOCK = threading.Lock()
_INITIALIZED_LIMITER_PATHS: set[Path] = set()


def _effective_data_root() -> Path:
    return DATA_ROOT if DATA_ROOT != _DEFAULT_DATA_ROOT else data_root()

Tier = Literal["T1", "T2", "T3", "FORBIDDEN_PROD"]
Clock = Callable[[], datetime]


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class ProviderMeta:
    id: str
    capability: str
    tier: Tier
    freshness_ttl_s: int
    cache_ttl_s: int
    quota_per_min: int
    license_note: str = ""
    enabled: bool = True
    sla: str = ""

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.capability.strip():
            raise ValueError("provider id and capability must be non-empty")
        if self.tier not in ("T1", "T2", "T3", "FORBIDDEN_PROD"):
            raise ValueError("unknown provider tier")
        if type(self.enabled) is not bool:
            raise ValueError("provider enabled must be a boolean")
        if self.tier == "FORBIDDEN_PROD" and self.enabled:
            raise ValueError("forbidden provider must be disabled")
        for value in (self.freshness_ttl_s, self.cache_ttl_s, self.quota_per_min):
            if type(value) is not int or value < 0:
                raise ValueError(
                    "provider TTLs and quota must be non-negative integers"
                )


@dataclass(frozen=True)
class ProviderResult:
    ok: bool
    data: dict[str, Any] | list[Any] | None = None
    provider_id: str = ""
    fetched_at: datetime | None = None
    stale: bool = False
    degraded: bool = False
    error_code: str = ""
    error_detail: str = ""
    attribution: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class DataProvider(Protocol):
    meta: ProviderMeta

    async def health(self) -> bool: ...

    async def fetch(self, **kwargs: Any) -> ProviderResult: ...


class ProviderCache(Protocol):
    async def get(
        self, provider_id: str, params: dict[str, Any]
    ) -> ProviderResult | None: ...

    async def put(
        self,
        provider_id: str,
        params: dict[str, Any],
        result: ProviderResult,
        *,
        ttl_s: int,
    ) -> None: ...


class MemoryProviderCache:
    """Per-process cache for offline tests; not a cross-instance production cache."""

    def __init__(self, *, clock: Clock = _now) -> None:
        self._clock = clock
        self._entries: dict[tuple[str, str], tuple[ProviderResult, datetime]] = {}

    @staticmethod
    def _key(provider_id: str, params: dict[str, Any]) -> tuple[str, str]:
        return provider_id, json.dumps(
            params, sort_keys=True, ensure_ascii=False, allow_nan=False
        )

    async def get(
        self, provider_id: str, params: dict[str, Any]
    ) -> ProviderResult | None:
        entry = self._entries.get(self._key(provider_id, params))
        if entry is None:
            return None
        result, expires_at = entry
        if self._clock() >= expires_at:
            self._entries.pop(self._key(provider_id, params), None)
            return None
        return result

    async def put(
        self,
        provider_id: str,
        params: dict[str, Any],
        result: ProviderResult,
        *,
        ttl_s: int,
    ) -> None:
        if ttl_s > 0 and result.ok and result.data not in (None, [], {}):
            self._entries[self._key(provider_id, params)] = (
                result,
                self._clock() + timedelta(seconds=ttl_s),
            )


class ProviderRouter:
    """Prefer fresh primary data, then stale primary cache, then enabled backups."""

    def __init__(
        self,
        providers: dict[str, list[DataProvider]],
        cache: ProviderCache | None = None,
        *,
        clock: Clock = _now,
    ) -> None:
        for capability, chain in providers.items():
            if any(provider.meta.capability != capability for provider in chain):
                raise ValueError(f"provider capability mismatch: {capability}")
            ids = [provider.meta.id for provider in chain]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate provider in {capability}")
        self._providers = providers
        self._cache = cache
        self._clock = clock

    def _dated(self, result: ProviderResult, meta: ProviderMeta) -> ProviderResult:
        fetched_at = result.fetched_at or self._clock()
        if fetched_at.tzinfo is None or fetched_at.utcoffset() is None:
            raise ValueError("fetched_at must be timezone-aware")
        age = max(0.0, (self._clock() - fetched_at).total_seconds())
        return replace(
            result,
            provider_id=meta.id,
            fetched_at=fetched_at,
            stale=result.stale or age > meta.freshness_ttl_s,
        )

    async def _safe_fetch(
        self, provider: DataProvider, params: dict[str, Any]
    ) -> ProviderResult:
        try:
            if not await provider.health():
                return ProviderResult(
                    False, provider_id=provider.meta.id, error_code="PROVIDER_UNHEALTHY"
                )
            result = await provider.fetch(**params)
            if not isinstance(result, ProviderResult):
                raise TypeError("provider returned an invalid result")
            if result.provider_id and result.provider_id != provider.meta.id:
                raise ValueError("provider identity mismatch")
            return (
                self._dated(result, provider.meta)
                if result.ok
                else replace(result, provider_id=provider.meta.id)
            )
        except Exception as error:  # noqa: BLE001 - isolate arbitrary third-party providers
            # Exception messages can contain URLs, tokens, or request parameters.
            return ProviderResult(
                False,
                provider_id=provider.meta.id,
                error_code="PROVIDER_ERROR",
                error_detail=type(error).__name__,
            )

    @staticmethod
    def _is_enabled(provider: DataProvider) -> bool:
        if not provider.meta.enabled:
            return False
        checker = getattr(provider, "is_enabled", None)
        return bool(checker()) if callable(checker) else True

    async def fetch(self, capability: str, **kwargs: Any) -> ProviderResult:
        chain = [
            provider
            for provider in self._providers.get(capability, ())
            if self._is_enabled(provider)
        ]
        if not chain:
            return ProviderResult(False, error_code="NO_PROVIDER")

        primary = chain[0]
        cached: ProviderResult | None = None
        if self._cache is not None:
            cache_params = {**kwargs, "_capability": capability}
            try:
                hit = await self._cache.get(primary.meta.id, cache_params)
                if (
                    hit is not None
                    and hit.ok
                    and hit.provider_id == primary.meta.id
                    and hit.fetched_at
                ):
                    cached = replace(
                        self._dated(hit, primary.meta),
                        extra={**hit.extra, "cached": True},
                    )
                    if not cached.stale:
                        return cached
            except Exception:  # noqa: BLE001 - cache backends are caller-owned
                cached = None  # Cache outages must not prevent a provider request.

        result = await self._safe_fetch(primary, kwargs)
        if result.ok:
            if self._cache is not None and result.data not in (None, [], {}):
                cache_params = {**kwargs, "_capability": capability}
                try:
                    await self._cache.put(
                        primary.meta.id, cache_params, result, ttl_s=primary.meta.cache_ttl_s
                    )
                except Exception:  # noqa: BLE001 - cache backends are caller-owned
                    return result  # The fetched answer remains usable without a cache.
            return result
        if (
            cached is not None
            and self._is_enabled(primary)
            and not str(result.error_code or "").endswith("_DISABLED")
            and not str(result.error_detail or "").endswith(("_DISABLED", "_KEY_MISSING"))
        ):
            return replace(
                cached, degraded=True, extra={**cached.extra, "stale_fallback": True}
            )
        for backup in chain[1:]:
            alternative = await self._safe_fetch(backup, kwargs)
            if alternative.ok:
                return replace(
                    alternative,
                    degraded=True,
                    extra={**alternative.extra, "fallback_from": primary.meta.id},
                )
        return result


class RoutedToolProvider:
    """Expose explicitly supplied data capabilities to the shared tool registry."""

    def __init__(
        self, router: ProviderRouter, specs: list[ToolSpec],
        flags: FeatureFlags, tenant_id: str,
    ) -> None:
        for spec in specs:
            if (
                spec.kind != "native"
                or spec.namespace != "data"
                or not spec.external_name.startswith("data__")
                or not spec.real_name
                or spec.side_effect != "read"
                or not spec.capability
            ):
                raise ValueError("data tool spec must declare a read-only data capability")
        self._router = router
        self._specs = list(specs)
        self._flags = flags
        self._tenant_id = tenant_id

    def specs(self) -> list[ToolSpec]:
        return list(self._specs)

    async def call(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        if not await self._flags.is_on("provider_routing", tenant_id=self._tenant_id):
            return {
                "ok": False,
                "tool": spec.external_name,
                "error": {
                    "code": "FEATURE_DISABLED",
                    "message": "数据工具已关闭",
                    "retryable": False,
                },
            }
        result = await self._router.fetch(spec.capability, **args)
        meta = {
            "provider_id": result.provider_id,
            "fetched_at": result.fetched_at.isoformat() if result.fetched_at else None,
            "attribution": result.attribution,
            "stale": result.stale,
            "degraded": result.degraded,
            "cached": result.extra.get("cached", False),
            "stale_fallback": result.extra.get("stale_fallback", False),
            "fallback_from": result.extra.get("fallback_from"),
        }
        if result.ok:
            return {"ok": True, "tool": spec.external_name, "data": result.data, "meta": meta}
        detail = result.error_detail
        if detail in {
            "AMAP_TIMEOUT",
            "AMAP_CONNECTION_ERROR",
            "AMAP_REQUEST_FAILED",
            "AMAP_API_REJECTED",
            "AMAP_ABROAD_QUOTA_EXCEEDED",
            "NOMINATIM_NO_RESULTS",
            "AMAP_ROUTE_IDENTICAL_ENDPOINTS",
            "AMAP_TRANSIT_CITY_REQUIRED",
            "FLYAI_DAILY_QUOTA_EXCEEDED",
            "FLYAI_TIMEOUT",
            "FLYAI_INVALID_RESPONSE",
        } or (
            detail.startswith("AMAP_HTTP_") and detail.removeprefix("AMAP_HTTP_").isdigit()
        ):
            meta["error_detail"] = detail
        err_msg = (
            "公交规划必须提供城市名"
            if detail == "AMAP_TRANSIT_CITY_REQUIRED"
            else "飞猪 FlyAI 今日调用额度已达上限，已跳过继续查询"
            if detail == "FLYAI_DAILY_QUOTA_EXCEEDED"
            else "数据源不可用"
        )
        return {
            "ok": False,
            "tool": spec.external_name,
            "error": {
                "code": result.error_code
                if result.error_code in {"NO_PROVIDER", "PROVIDER_UNHEALTHY", "PROVIDER_ERROR", "BAD_ARGUMENTS"}
                else "PROVIDER_ERROR",
                "message": err_msg,
                "retryable": False,
            },
            "meta": meta,
        }


class SQLiteRateLimiter:
    def __init__(self, path: str | Path, *, min_interval_s: float = 1.0) -> None:
        if min_interval_s < 0:
            raise ValueError("min_interval_s must be non-negative")
        self.path = resolve_data_path(
            path,
            default_relative=Path("data") / "external_rate_limits.sqlite3",
            default_setting=_DEFAULT_RATE_LIMIT_DB_SETTING,
            effective_root=_effective_data_root(),
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.min_interval_s = min_interval_s
        with _LIMITER_INIT_LOCK:
            resolved = self.path.resolve()
            existed = resolved.exists() and resolved.stat().st_size > 0
            if resolved not in _INITIALIZED_LIMITER_PATHS or not existed:
                with closing(sqlite3.connect(resolved, timeout=10)) as conn, conn:
                    conn.execute("PRAGMA busy_timeout=10000")
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS provider_rate_limit ("
                        "provider TEXT PRIMARY KEY, next_allowed REAL NOT NULL)"
                    )
                _INITIALIZED_LIMITER_PATHS.add(resolved)

    def _reserve(self, provider: str) -> float:
        now = time.time()
        with closing(sqlite3.connect(self.path, timeout=10)) as conn, conn:
            conn.execute("PRAGMA busy_timeout=10000")
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT next_allowed FROM provider_rate_limit WHERE provider = ?",
                    (provider,),
                ).fetchone()
                start = max(now, float(row[0]) if row else now)
                conn.execute(
                    "INSERT INTO provider_rate_limit(provider, next_allowed) VALUES (?, ?) "
                    "ON CONFLICT(provider) DO UPDATE SET next_allowed=excluded.next_allowed",
                    (provider, start + self.min_interval_s),
                )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return start

    async def acquire(self, provider: str) -> None:
        if not provider.strip():
            raise ValueError("provider must be non-empty")
        start = await asyncio.to_thread(self._reserve, provider)
        delay = start - time.time()
        if delay > 0:
            await asyncio.sleep(delay)
