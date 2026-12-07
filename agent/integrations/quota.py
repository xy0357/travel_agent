"""Persistent SQLite daily/monthly API quota ledger for bounded external tools."""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from agent.config import DATA_ROOT, PROJECT_ROOT, settings  # noqa: F401
from agent.itinerary.time_slots import shanghai_tz
from agent.paths import data_root, resolve_data_path

_DEFAULT_DATA_ROOT = DATA_ROOT
_DEFAULT_QUOTA_DB_SETTING = str((_DEFAULT_DATA_ROOT / "data" / "external_quotas.sqlite3").resolve())
_QUOTA_INIT_LOCK = threading.Lock()
_INITIALIZED_QUOTA_PATHS: set[Path] = set()
QuotaPeriod = Literal["day", "month"]


def _effective_data_root() -> Path:
    return DATA_ROOT if DATA_ROOT != _DEFAULT_DATA_ROOT else data_root()


def period_key(period: QuotaPeriod, *, now: datetime | None = None) -> str:
    """Return local calendar bucket key (`YYYY-MM-DD` or `YYYY-MM`)."""
    tz = shanghai_tz()
    dt = now or datetime.now(tz)
    if dt.tzinfo is not None and dt.utcoffset() is not None:
        dt = dt.astimezone(tz)
    return dt.strftime("%Y-%m-%d") if period == "day" else dt.strftime("%Y-%m")


class QuotaStore:
    """Thread/process-safe SQLite quota counter using atomic reservation."""

    def __init__(self, path: str | Path | None = None) -> None:
        effective = _effective_data_root()
        if path is not None:
            self.path = resolve_data_path(
                path,
                default_relative=Path("data") / "external_quotas.sqlite3",
                effective_root=effective,
            )
        else:
            raw = getattr(settings, "external_quota_db", "data/external_quotas.sqlite3")
            self.path = resolve_data_path(
                raw,
                default_relative=Path("data") / "external_quotas.sqlite3",
                default_setting=_DEFAULT_QUOTA_DB_SETTING,
                effective_root=effective,
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _QUOTA_INIT_LOCK:
            resolved = self.path.resolve()
            existed = resolved.exists() and resolved.stat().st_size > 0
            if resolved not in _INITIALIZED_QUOTA_PATHS or not existed:
                with closing(sqlite3.connect(resolved, timeout=10)) as conn, conn:
                    conn.execute("PRAGMA busy_timeout=10000")
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute(
                        "CREATE TABLE IF NOT EXISTS api_quota_usage ("
                        "provider TEXT NOT NULL, "
                        "period_key TEXT NOT NULL, "
                        "count INTEGER NOT NULL DEFAULT 0, "
                        "updated_at REAL NOT NULL, "
                        "PRIMARY KEY (provider, period_key))"
                    )
                _INITIALIZED_QUOTA_PATHS.add(resolved)

    def get_count(self, provider: str, period: QuotaPeriod, *, now: datetime | None = None) -> int:
        bucket = period_key(period, now=now)
        with closing(sqlite3.connect(self.path, timeout=10)) as conn:
            conn.execute("PRAGMA busy_timeout=10000")
            row = conn.execute(
                "SELECT count FROM api_quota_usage WHERE provider = ? AND period_key = ?",
                (provider, bucket),
            ).fetchone()
        return int(row[0]) if row else 0

    def allow_and_reserve(
        self,
        provider: str,
        *,
        period: QuotaPeriod,
        limit: int,
        now: datetime | None = None,
    ) -> tuple[bool, int]:
        """Atomically check quota limit and increment by 1 if permitted."""
        if limit <= 0:
            return False, self.get_count(provider, period, now=now)
        bucket = period_key(period, now=now)
        ts = time.time()
        with closing(sqlite3.connect(self.path, timeout=10)) as conn, conn:
            conn.execute("PRAGMA busy_timeout=10000")
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT count FROM api_quota_usage WHERE provider = ? AND period_key = ?",
                    (provider, bucket),
                ).fetchone()
                current = int(row[0]) if row else 0
                if current >= limit:
                    conn.rollback()
                    return False, current
                next_count = current + 1
                conn.execute(
                    "INSERT INTO api_quota_usage(provider, period_key, count, updated_at) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(provider, period_key) DO UPDATE SET count=excluded.count, updated_at=excluded.updated_at",
                    (provider, bucket, next_count, ts),
                )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return True, next_count

    def release(
        self,
        provider: str,
        *,
        period: QuotaPeriod,
        now: datetime | None = None,
    ) -> int:
        """Best-effort refund of one reserved unit on transient upstream failure."""
        bucket = period_key(period, now=now)
        ts = time.time()
        with closing(sqlite3.connect(self.path, timeout=10)) as conn, conn:
            conn.execute("PRAGMA busy_timeout=10000")
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT count FROM api_quota_usage WHERE provider = ? AND period_key = ?",
                    (provider, bucket),
                ).fetchone()
                current = int(row[0]) if row else 0
                next_count = max(0, current - 1)
                if row is not None:
                    conn.execute(
                        "UPDATE api_quota_usage SET count = ?, updated_at = ? "
                        "WHERE provider = ? AND period_key = ?",
                        (next_count, ts, provider, bucket),
                    )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        return next_count

    def snapshot(self, *, now: datetime | None = None) -> dict[str, Any]:
        """Return current daily FlyAI and monthly Tavily quota utilization."""
        flyai_limit = int(getattr(settings, "flyai_daily_limit", 100) or 0)
        tavily_limit = int(getattr(settings, "tavily_monthly_limit", 1000) or 0)
        flyai_used = self.get_count("flyai", "day", now=now)
        tavily_used = self.get_count("tavily", "month", now=now)
        return {
            "flyai": {
                "period": "day",
                "period_key": period_key("day", now=now),
                "used": flyai_used,
                "limit": flyai_limit,
                "remaining": max(0, flyai_limit - flyai_used),
            },
            "tavily": {
                "period": "month",
                "period_key": period_key("month", now=now),
                "used": tavily_used,
                "limit": tavily_limit,
                "remaining": max(0, tavily_limit - tavily_used),
            },
        }


def get_quota_store(path: str | Path | None = None) -> QuotaStore:
    """Return a QuotaStore bound to configured SQLite quota ledger."""
    return QuotaStore(path)
