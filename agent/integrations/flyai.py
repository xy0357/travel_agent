"""Read-only Fliggy FlyAI adapter for domestic flights, hotels, and POIs."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import shutil
import time
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from agent.config import DATA_ROOT, PROJECT_ROOT, settings
from agent.integrations.providers import ProviderMeta, ProviderResult, SQLiteRateLimiter
from agent.integrations.quota import get_quota_store
from agent.integrations.quotes import HOTEL_PRICE_TTL_SECONDS
from agent.paths import data_root
from agent.schemas import ToolSpec
from agent.security import redact_credentials, safe_subprocess_env

_DEFAULT_DATA_ROOT = DATA_ROOT


def _effective_data_root() -> Path:
    return DATA_ROOT if DATA_ROOT != _DEFAULT_DATA_ROOT else data_root()

FLIGHT_TOOL_NAME = "data__flyai_flights"
HOTEL_TOOL_NAME = "data__flyai_hotels"
POI_TOOL_NAME = "data__flyai_poi"

CAPABILITY_FLIGHT = "flyai_flight"
CAPABILITY_HOTEL = "flyai_hotel"
CAPABILITY_POI = "flyai_poi"

_ATTRIBUTION = "飞猪旅行 FlyAI 实时查询"
CACHE_TTLS: dict[str, int] = {
    CAPABILITY_FLIGHT: 3600,
    CAPABILITY_HOTEL: HOTEL_PRICE_TTL_SECONDS,
    CAPABILITY_POI: 86_400,
}

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PRICE_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")
_DEFAULT_ALLOWED_ARGS = re.compile(r"^[^-\x00-\x1f\x7f][^\x00-\x1f\x7f]*$")


def _clean_text(value: Any, limit: int = 220) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return redact_credentials(text)[:limit]


def _safe_url(raw: Any) -> str:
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


def _parse_price(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return round(float(raw), 2) if float(raw) >= 0 else None
    m = _PRICE_NUM_RE.search(str(raw))
    if not m:
        return None
    try:
        val = float(m.group(1))
        return round(val, 2) if val >= 0 else None
    except ValueError:
        return None


def _safe_coord(lng_raw: Any, lat_raw: Any) -> dict[str, float] | None:
    try:
        lng = float(lng_raw)
        lat = float(lat_raw)
    except (TypeError, ValueError):
        return None
    if not (-180.0 <= lng <= 180.0 and -90.0 <= lat <= 90.0) or (lng == 0.0 and lat == 0.0):
        return None
    return {"lng": round(lng, 6), "lat": round(lat, 6)}


def resolve_flyai_command() -> tuple[str, ...] | None:
    """Resolve local or installed `@fly-ai/flyai-cli` Node entry without shell shims."""
    node = shutil.which("node")
    local_bundle = (
        PROJECT_ROOT / ".mcp" / "flyai" / "node_modules" / "@fly-ai" / "flyai-cli" / "dist" / "flyai-bundle.cjs"
    )
    if node and local_bundle.is_file():
        return (node, str(local_bundle))
    executable = shutil.which("flyai")
    if executable:
        if os.name != "nt":
            return (executable,)
        bundle = Path(executable).parent / "node_modules/@fly-ai/flyai-cli/dist/flyai-bundle.cjs"
        if node and bundle.is_file():
            return (node, str(bundle))
    if node and os.name == "nt":
        npx_root = Path.home() / "AppData/Local/npm-cache/_npx"
        if npx_root.is_dir():
            for match in npx_root.glob("*/node_modules/@fly-ai/flyai-cli/dist/flyai-bundle.cjs"):
                if match.is_file():
                    return (node, str(match))
    return None


def flyai_configuration() -> dict[str, Any]:
    """Return non-secret runtime configuration & daily quota status for Fliggy FlyAI."""
    enabled = bool(getattr(settings, "flyai_enabled", True))
    has_key = bool(str(getattr(settings, "flyai_api_key", "") or "").strip())
    cli_ready = resolve_flyai_command() is not None
    daily_limit = int(getattr(settings, "flyai_daily_limit", 100) or 0)
    try:
        quota_snap = get_quota_store().snapshot().get("flyai", {})
        daily_used = int(quota_snap.get("used", 0))
    except Exception:  # noqa: BLE001 - inspect_capabilities must stay defensive
        daily_used = 0
    configured = enabled and has_key and cli_ready
    if not enabled:
        reason = "FLYAI_ENABLED=false，飞猪旅行查询已关闭。"
    elif not has_key:
        reason = "未配置 FLYAI_API_KEY；可在 .env 填写飞猪 FlyAI Key 开启国内实时机票、酒店与景区查询。"
    elif not cli_ready:
        reason = "未检测到本地 @fly-ai/flyai-cli（请运行 npm install --prefix .mcp/flyai）。"
    elif daily_used >= daily_limit > 0:
        reason = f"今日飞猪 FlyAI 额度已用完（{daily_used}/{daily_limit}），已自动保护熔断，明日重置。"
    else:
        reason = f"飞猪旅行 FlyAI 已就绪（今日已用 {daily_used}/{daily_limit} 次，含机票/酒店/景区与缓存保护）。"
    return {
        "enabled": enabled,
        "configured": configured,
        "has_key": has_key,
        "cli_ready": cli_ready,
        "daily_used": daily_used,
        "daily_limit": daily_limit,
        "daily_remaining": max(0, daily_limit - daily_used),
        "reason": reason,
    }


def flyai_specs() -> list[ToolSpec]:
    """Return read-only native ToolSpecs for Fliggy FlyAI flights, hotels, and POIs."""
    timeout_s = max(8, min(90, int(float(getattr(settings, "flyai_timeout_s", 25.0) or 25.0))))
    return [
        ToolSpec(
            external_name=FLIGHT_TOOL_NAME,
            kind="native",
            namespace="data",
            real_name="flyai_flights",
            capability=CAPABILITY_FLIGHT,
            side_effect="read",
            description=(
                "使用飞猪旅行 FlyAI 查询国内/出入境实时航班时刻、机场航站楼、航空公司、耗时与参考最低票价；"
                "支持直接传入中文城市名（如上海、成都），返回实时查询参考价，不代表已锁价或出票。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "minLength": 1, "description": "出发城市名或三字码，如「上海」"},
                    "destination": {"type": "string", "minLength": 1, "description": "到达城市名或三字码，如「成都」"},
                    "dep_date": {"type": "string", "description": "出发日期 YYYY-MM-DD"},
                    "back_date": {"type": "string", "description": "可选返程日期 YYYY-MM-DD"},
                    "direct_only": {"type": "boolean", "description": "是否优先直飞"},
                    "max_price": {"type": "integer", "minimum": 1, "description": "最高票价上限（人民币元）"},
                    "dep_hour_start": {"type": "integer", "minimum": 0, "maximum": 23},
                    "dep_hour_end": {"type": "integer", "minimum": 1, "maximum": 24},
                    "sort": {"type": "string", "enum": ["price", "duration", "early", "late", "direct"]},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["origin", "destination", "dep_date"],
                "additionalProperties": False,
            },
            timeout_s=timeout_s,
            max_result_chars=8_000,
        ),
        ToolSpec(
            external_name=HOTEL_TOOL_NAME,
            kind="native",
            namespace="data",
            real_name="flyai_hotels",
            capability=CAPABILITY_HOTEL,
            side_effect="read",
            description=(
                "使用飞猪旅行 FlyAI 查询国内真实酒店、民宿与客栈房态及参考价；"
                "支持按目的地与核心景点附近（poi_name）搜索，并可按预算上限、星级或距离排序。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "destination": {"type": "string", "minLength": 1, "description": "目的地城市，如「成都」"},
                    "poi_name": {"type": "string", "description": "附近核心景点或商圈名，如「宽窄巷子」"},
                    "keywords": {"type": "string", "description": "可选关键词，如「亲子」「近地铁」"},
                    "check_in_date": {"type": "string", "description": "入住日期 YYYY-MM-DD"},
                    "check_out_date": {"type": "string", "description": "离店日期 YYYY-MM-DD"},
                    "hotel_type": {"type": "string", "enum": ["hotel", "homestay", "inn"]},
                    "max_price": {"type": "integer", "minimum": 1, "description": "每晚最高价（人民币元）"},
                    "sort": {"type": "string", "enum": ["distance_asc", "rate_desc", "price_asc", "price_desc"]},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["destination"],
                "additionalProperties": False,
            },
            timeout_s=timeout_s,
            max_result_chars=8_000,
        ),
        ToolSpec(
            external_name=POI_TOOL_NAME,
            kind="native",
            namespace="data",
            real_name="flyai_poi",
            capability=CAPABILITY_POI,
            side_effect="read",
            description=(
                "使用飞猪旅行 FlyAI 检索城市景点等级（1-5A）、类别与门票产品线索。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "minLength": 1, "description": "城市名，如「成都」"},
                    "keyword": {"type": "string", "description": "景点关键词"},
                    "category": {"type": "string", "description": "景点英文分类，如 zoo, museum, historic site, lake"},
                    "poi_level": {"type": "integer", "minimum": 1, "maximum": 5},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["city"],
                "additionalProperties": False,
            },
            timeout_s=timeout_s,
            max_result_chars=8_000,
        ),
    ]


def _extract_json_payload(stdout_text: str) -> dict[str, Any] | None:
    stripped = (stdout_text or "").strip()
    if not stripped:
        return None
    for candidate in (stripped, *reversed(stripped.splitlines())):
        chunk = candidate.strip()
        if not chunk.startswith("{"):
            continue
        try:
            parsed = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return parsed
    idx = stripped.rfind("{")
    if idx >= 0:
        try:
            parsed = json.loads(stripped[idx:])
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            return None
    return None


async def _read_bounded(stream: asyncio.StreamReader | None, limit: int) -> bytes:
    if stream is None:
        return b""
    chunks, total = [], 0
    while True:
        chunk = await stream.read(16_384)
        if not chunk:
            break
        if total < limit:
            keep = chunk[: limit - total]
            chunks.append(keep)
            total += len(keep)
    return b"".join(chunks)


def _normalize_flights(raw: dict[str, Any], args: dict[str, Any], limit: int) -> dict[str, Any]:
    rows = ((raw.get("data") or {}).get("itemList") if isinstance(raw.get("data"), dict) else None) or []
    flights: list[dict[str, Any]] = []
    for row in rows[:limit]:
        if not isinstance(row, dict):
            continue
        journeys = row.get("journeys") if isinstance(row.get("journeys"), list) else []
        first_journey = journeys[0] if journeys and isinstance(journeys[0], dict) else {}
        segments = first_journey.get("segments") if isinstance(first_journey.get("segments"), list) else []
        first_seg = segments[0] if segments and isinstance(segments[0], dict) else {}
        last_seg = segments[-1] if segments and isinstance(segments[-1], dict) else first_seg
        airline = _clean_text(first_seg.get("marketingTransportName"), 24)
        flight_no = _clean_text(first_seg.get("marketingTransportNo"), 16)
        dep_dt = str(first_seg.get("depDateTime") or "").strip()
        arr_dt = str(last_seg.get("arrDateTime") or "").strip()
        dep_time = dep_dt[11:16] if len(dep_dt) >= 16 else dep_dt[:16]
        arr_time = arr_dt[11:16] if len(arr_dt) >= 16 else arr_dt[:16]
        dep_airport = _clean_text(
            f"{first_seg.get('depStationName') or first_seg.get('depCityName') or ''}{first_seg.get('depTerm') or ''}",
            36,
        )
        arr_airport = _clean_text(
            f"{last_seg.get('arrStationName') or last_seg.get('arrCityName') or ''}{last_seg.get('arrTerm') or ''}",
            36,
        )
        try:
            dur_min = int(float(row.get("totalDuration") or first_journey.get("totalDuration") or first_seg.get("duration") or 0))
        except (TypeError, ValueError):
            dur_min = None
        price_cny = _parse_price(row.get("ticketPrice"))
        tags = [str(t).strip() for t in (row.get("tags") or []) if isinstance(t, str) and t.strip()][:3]
        flights.append({
            "flight_no": flight_no or "航班",
            "airline": airline,
            "journey_type": _clean_text(first_journey.get("journeyType") or "直达", 16),
            "dep_time": dep_time,
            "arr_time": arr_time,
            "dep_datetime": dep_dt[:19],
            "arr_datetime": arr_dt[:19],
            "dep_city": _clean_text(first_seg.get("depCityName"), 36),
            "arr_city": _clean_text(last_seg.get("arrCityName"), 36),
            "dep_airport": dep_airport,
            "arr_airport": arr_airport,
            "cabin": _clean_text(first_seg.get("seatClassName") or "经济舱", 16),
            "duration_min": dur_min,
            "price_cny": price_cny,
            "tags": tags,
            "url": _safe_url(row.get("jumpUrl")),
        })
    return {
        "origin": str(args.get("origin") or ""),
        "destination": str(args.get("destination") or ""),
        "dep_date": str(args.get("dep_date") or ""),
        "back_date": str(args.get("back_date") or ""),
        "flights": flights,
    }


def _hotel_source_date(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return None


def _normalize_hotels(raw: dict[str, Any], args: dict[str, Any], limit: int) -> dict[str, Any]:
    data = raw["data"] if isinstance(raw.get("data"), dict) else {}
    rows = data.get("itemList") or []
    check_in = _hotel_source_date(data.get("checkInDate"))
    check_out = _hotel_source_date(data.get("checkOutDate"))
    hotels: list[dict[str, Any]] = []
    for row in rows[:limit]:
        if not isinstance(row, dict):
            continue
        name = _clean_text(row.get("name"), 64)
        if not name:
            continue
        geo = _safe_coord(row.get("longitude"), row.get("latitude"))
        price_cny = _parse_price(row.get("price"))
        # An explicit row date takes precedence as a pair. Query arguments are not price evidence.
        if "checkInDate" in row or "checkOutDate" in row:
            row_check_in = _hotel_source_date(row.get("checkInDate"))
            row_check_out = _hotel_source_date(row.get("checkOutDate"))
        else:
            row_check_in, row_check_out = check_in, check_out
        hotels.append({
            "id": str(row.get("shId") or ""),
            "name": name,
            "star": _clean_text(row.get("star"), 20),
            "brand": _clean_text(row.get("brandName"), 24),
            "address": _clean_text(row.get("address"), 90),
            "nearby_poi": _clean_text(row.get("interestsPoi"), 50),
            "price_cny": price_cny,
            "check_in_date": row_check_in,
            "check_out_date": row_check_out,
            "rating": _clean_text(row.get("rate"), 12) if row.get("rate") is not None else "",
            "decoration_year": _clean_text(row.get("decorationTime"), 12),
            **({"geo": geo} if geo is not None else {}),
            "url": _safe_url(row.get("detailUrl")),
        })
    return {
        "destination": str(args.get("destination") or ""),
        "poi_name": str(args.get("poi_name") or ""),
        "check_in_date": check_in,
        "check_out_date": check_out,
        "hotels": hotels,
    }


def _normalize_pois(raw: dict[str, Any], args: dict[str, Any], limit: int) -> dict[str, Any]:
    rows = ((raw.get("data") or {}).get("itemList") if isinstance(raw.get("data"), dict) else None) or []
    pois: list[dict[str, Any]] = []
    for row in rows[:limit]:
        if not isinstance(row, dict):
            continue
        name = _clean_text(row.get("name") or row.get("poiName") or row.get("title"), 64)
        address = _clean_text(row.get("address"), 90)
        desc = _clean_text(row.get("description"), 200)
        category = _clean_text(row.get("category"), 24)
        if not name and not desc:
            continue
        if not name:
            # Some FlyAI search-poi payloads put the landmark name at the start of description/address
            first_clause = re.split(r"[内，,。；;]", desc, maxsplit=1)[0].strip()
            name = first_clause[:32] or category or "景区推荐"
        pois.append({
            "name": name,
            "category": category,
            "address": address,
            "summary": desc,
            "level": _clean_text(row.get("poiLevel") or row.get("level"), 16),
            "price_cny": _parse_price(row.get("price")),
            "url": _safe_url(row.get("detailUrl") or row.get("jumpUrl")),
        })
    return {"city": str(args.get("city") or ""), "pois": pois}


class FlyAIProvider:
    """DataProvider wrapping Fliggy `@fly-ai/flyai-cli` with cache & daily quota guards."""

    def __init__(
        self,
        capability: str,
        *,
        api_key: str | None = None,
        limiter: SQLiteRateLimiter | None = None,
        cache_dir: Path | str | None = None,
        quota_db: Path | str | None = None,
        command: tuple[str, ...] | None = None,
        timeout_s: float | None = None,
    ) -> None:
        if capability not in CACHE_TTLS:
            raise ValueError(f"Unsupported FlyAI capability: {capability}")
        self.capability = capability
        self.api_key_override = api_key
        self.limiter = limiter
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.quota_db = quota_db
        self.command_override = command
        self.timeout_s = float(timeout_s or getattr(settings, "flyai_timeout_s", 25.0) or 25.0)
        ttl_s = CACHE_TTLS[capability]
        self.meta = ProviderMeta(
            id="flyai",
            capability=capability,
            tier="T1",
            freshness_ttl_s=ttl_s,
            cache_ttl_s=ttl_s,
            quota_per_min=20,
            license_note="飞猪旅行 FlyAI 开放平台只读查询（受日配额限制）",
        )

    def _effective_key(self) -> str:
        if self.api_key_override is not None:
            return self.api_key_override.strip()
        return str(getattr(settings, "flyai_api_key", "") or "").strip()

    def is_enabled(self) -> bool:
        return bool(getattr(settings, "flyai_enabled", True)) and bool(self._effective_key())

    async def health(self) -> bool:
        cmd = self.command_override or resolve_flyai_command()
        return self.is_enabled() and cmd is not None

    def _cache_file(self, params: dict[str, Any]) -> Path:
        env_root = os.environ.get("FLYAI_CACHE_DIR", "").strip()
        root_base = _effective_data_root()
        if self.cache_dir is not None:
            root = self.cache_dir
        elif env_root:
            candidate = Path(env_root).expanduser()
            root = candidate if candidate.is_absolute() else (root_base / candidate).resolve()
        else:
            root = root_base / "data" / "cache" / "flyai"
        digest = hashlib.sha256(
            json.dumps([self.capability, params], sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return root / f"{digest}.json"

    def _read_cache_with_meta(self, cache_file: Path) -> tuple[dict[str, Any], float] | None:
        if not cache_file.exists():
            return None
        try:
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(raw, dict):
            return None
        stored_at = raw.get("stored_at")
        payload = raw.get("payload")
        if type(stored_at) not in (int, float) or not isinstance(payload, dict):
            return None
        if not 0 <= time.time() - stored_at <= CACHE_TTLS[self.capability]:
            return None
        if self.capability == CAPABILITY_HOTEL:
            hotels = payload.get("hotels")
            # Legacy cache entries used query dates and did not store dates on each row.
            if not isinstance(hotels, list) or any(
                not isinstance(row, dict) or "check_in_date" not in row or "check_out_date" not in row
                for row in hotels
            ):
                return None
        return payload, float(stored_at)

    def _read_cache(self, cache_file: Path) -> dict[str, Any] | None:
        entry = self._read_cache_with_meta(cache_file)
        return entry[0] if entry is not None else None

    def _write_cache(
        self, cache_file: Path, payload: dict[str, Any], *, fetched_at: datetime | None = None,
    ) -> None:
        has_rows = any(bool(payload.get(k)) for k in ("flights", "hotels", "pois"))
        if not has_rows:
            return
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_name(f".{cache_file.name}.{uuid.uuid4().hex}.tmp")
            try:
                tmp.write_text(
                    json.dumps(
                        {"stored_at": fetched_at.timestamp() if fetched_at else time.time(), "payload": payload},
                        ensure_ascii=False,
                    ),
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

    def _build_cli_args(self, kwargs: dict[str, Any]) -> tuple[list[str], dict[str, Any], int] | str:
        try:
            limit = max(1, min(10, int(kwargs.get("limit") or 6)))
        except (TypeError, ValueError):
            limit = 6

        def _opt(name: str, val: Any, args_out: list[str]) -> bool:
            s = str(val or "").strip()
            if not s:
                return True
            if not _DEFAULT_ALLOWED_ARGS.fullmatch(s):
                return False
            args_out.extend([name, s[:80]])
            return True

        if self.capability == CAPABILITY_FLIGHT:
            origin = str(kwargs.get("origin") or "").strip().removesuffix("市")
            destination = str(kwargs.get("destination") or "").strip().removesuffix("市")
            dep_date = str(kwargs.get("dep_date") or "").strip()
            if not origin or not destination or not _DATE_RE.match(dep_date):
                return "BAD_FLIGHT_ARGS"
            cli = ["search-flight"]
            if not _opt("--origin", origin, cli) or not _opt("--destination", destination, cli):
                return "BAD_FLIGHT_ARGS"
            cli.extend(["--dep-date", dep_date])
            back_date = str(kwargs.get("back_date") or "").strip()
            if back_date:
                if not _DATE_RE.match(back_date):
                    return "BAD_FLIGHT_ARGS"
                cli.extend(["--back-date", back_date])
            if kwargs.get("direct_only"):
                cli.extend(["--journey-type", "1"])
            try:
                if kwargs.get("max_price"):
                    cli.extend(["--max-price", str(int(kwargs["max_price"]))])
                if kwargs.get("dep_hour_start") is not None:
                    cli.extend(["--dep-hour-start", str(int(kwargs["dep_hour_start"]))])
                if kwargs.get("dep_hour_end") is not None:
                    cli.extend(["--dep-hour-end", str(int(kwargs["dep_hour_end"]))])
            except (TypeError, ValueError):
                return "BAD_FLIGHT_ARGS"
            sort_map = {"price": "3", "duration": "4", "early": "6", "late": "7", "direct": "8"}
            sort_key = str(kwargs.get("sort") or ("direct" if kwargs.get("direct_only") else "price"))
            cli.extend(["--sort-type", sort_map.get(sort_key, "3")])
            norm_args = {
                "origin": origin,
                "destination": destination,
                "dep_date": dep_date,
                "back_date": back_date,
                "direct_only": bool(kwargs.get("direct_only", False)),
                "max_price": kwargs.get("max_price"),
                "dep_hour_start": kwargs.get("dep_hour_start"),
                "dep_hour_end": kwargs.get("dep_hour_end"),
                "sort": sort_key,
                "limit": limit,
            }
            return cli, norm_args, limit

        if self.capability == CAPABILITY_HOTEL:
            dest = str(kwargs.get("destination") or "").strip().removesuffix("市")
            if not dest:
                return "BAD_HOTEL_ARGS"
            cli = ["search-hotel"]
            if not _opt("--dest-name", dest, cli):
                return "BAD_HOTEL_ARGS"
            if kwargs.get("poi_name") and not _opt("--poi-name", kwargs.get("poi_name"), cli):
                return "BAD_HOTEL_ARGS"
            if kwargs.get("keywords") and not _opt("--key-words", kwargs.get("keywords"), cli):
                return "BAD_HOTEL_ARGS"
            ci = str(kwargs.get("check_in_date") or "").strip()
            co = str(kwargs.get("check_out_date") or "").strip()
            if ci:
                if not _DATE_RE.match(ci):
                    return "BAD_HOTEL_ARGS"
                cli.extend(["--check-in-date", ci])
            if co:
                if not _DATE_RE.match(co):
                    return "BAD_HOTEL_ARGS"
                cli.extend(["--check-out-date", co])
            if kwargs.get("hotel_type") and not _opt("--hotel-types", kwargs.get("hotel_type"), cli):
                return "BAD_HOTEL_ARGS"
            try:
                if kwargs.get("max_price"):
                    cli.extend(["--max-price", str(int(kwargs["max_price"]))])
            except (TypeError, ValueError):
                return "BAD_HOTEL_ARGS"
            if kwargs.get("sort") and not _opt("--sort", kwargs.get("sort"), cli):
                return "BAD_HOTEL_ARGS"
            norm_args = {
                "destination": dest,
                "poi_name": str(kwargs.get("poi_name") or "").strip(),
                "keywords": str(kwargs.get("keywords") or "").strip(),
                "check_in_date": ci,
                "check_out_date": co,
                "hotel_type": str(kwargs.get("hotel_type") or "").strip(),
                "max_price": kwargs.get("max_price"),
                "sort": str(kwargs.get("sort") or "").strip(),
                "limit": limit,
            }
            return cli, norm_args, limit

        city = str(kwargs.get("city") or "").strip().removesuffix("市")
        if not city:
            return "BAD_POI_ARGS"
        cli = ["search-poi"]
        if not _opt("--city-name", city, cli):
            return "BAD_POI_ARGS"
        if kwargs.get("keyword") and not _opt("--keyword", kwargs.get("keyword"), cli):
            return "BAD_POI_ARGS"
        if kwargs.get("category") and not _opt("--category", kwargs.get("category"), cli):
            return "BAD_POI_ARGS"
        try:
            if kwargs.get("poi_level") is not None:
                cli.extend(["--poi-level", str(int(kwargs["poi_level"]))])
        except (TypeError, ValueError):
            return "BAD_POI_ARGS"
        norm_args = {
            "city": city,
            "keyword": str(kwargs.get("keyword") or "").strip(),
            "category": str(kwargs.get("category") or "").strip(),
            "poi_level": kwargs.get("poi_level"),
            "limit": limit,
        }
        return cli, norm_args, limit

    async def fetch(self, **kwargs: Any) -> ProviderResult:
        if not bool(getattr(settings, "flyai_enabled", True)):
            return ProviderResult(
                False,
                error_code="FLYAI_DISABLED",
                error_detail="FLYAI_DISABLED",
                provider_id="flyai",
                attribution=_ATTRIBUTION,
            )
        api_key = self._effective_key()
        if not api_key:
            return ProviderResult(
                False,
                error_code="PROVIDER_UNHEALTHY",
                error_detail="FLYAI_KEY_MISSING",
                provider_id="flyai",
                attribution=_ATTRIBUTION,
            )
        cmd = self.command_override or resolve_flyai_command()
        if cmd is None:
            return ProviderResult(
                False,
                error_code="PROVIDER_UNHEALTHY",
                error_detail="FLYAI_CLI_MISSING",
                provider_id="flyai",
                attribution=_ATTRIBUTION,
            )
        built = self._build_cli_args(kwargs)
        if isinstance(built, str):
            return ProviderResult(
                False,
                error_code="BAD_ARGUMENTS",
                error_detail=built,
                provider_id="flyai",
                attribution=_ATTRIBUTION,
            )
        cli_args, norm_args, limit = built

        cache_file = self._cache_file(norm_args)
        cached_entry = self._read_cache_with_meta(cache_file)
        if cached_entry is not None:
            cached, cached_at = cached_entry
            return ProviderResult(
                True,
                data=cached,
                provider_id="flyai",
                fetched_at=datetime.fromtimestamp(cached_at, UTC),
                attribution=_ATTRIBUTION,
                extra={"cached": True},
            )

        if self.limiter is not None:
            await self.limiter.acquire("flyai")

        daily_limit = int(getattr(settings, "flyai_daily_limit", 100) or 0)
        quota_store = get_quota_store(self.quota_db)
        reserved_at = datetime.now(UTC)
        allowed, _used = await asyncio.to_thread(
            quota_store.allow_and_reserve,
            "flyai",
            period="day",
            limit=daily_limit,
            now=reserved_at,
        )
        if not allowed:
            return ProviderResult(
                False,
                error_code="PROVIDER_ERROR",
                error_detail="FLYAI_DAILY_QUOTA_EXCEEDED",
                provider_id="flyai",
                attribution=_ATTRIBUTION,
            )

        extra_env: dict[str, str] = {"FLYAI_API_KEY": api_key}
        for key in ("NO_COLOR", "FLYAI_BIN", "NODE_PATH", "TRAVEL_AGENT_DATA_ROOT"):
            if key in os.environ:
                extra_env[key] = os.environ[key]
        env = safe_subprocess_env(extra_env)
        process: asyncio.subprocess.Process | None = None
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                *cli_args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            async with asyncio.timeout(self.timeout_s):
                out_bytes, _err_bytes, _rc = await asyncio.gather(
                    _read_bounded(process.stdout, 1_048_576),
                    _read_bounded(process.stderr, 65_536),
                    process.wait(),
                )
        except TimeoutError:
            if process is not None and process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
            await asyncio.to_thread(quota_store.release, "flyai", period="day", now=reserved_at)
            return ProviderResult(
                False,
                error_code="PROVIDER_ERROR",
                error_detail="FLYAI_TIMEOUT",
                provider_id="flyai",
                attribution=_ATTRIBUTION,
            )
        except OSError:
            await asyncio.to_thread(quota_store.release, "flyai", period="day", now=reserved_at)
            raise
        except BaseException:
            if process is not None and process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
            await asyncio.to_thread(quota_store.release, "flyai", period="day", now=reserved_at)
            raise

        stdout_text = out_bytes.decode("utf-8", errors="replace")
        raw_payload = _extract_json_payload(stdout_text)
        # Note: On Windows Node 24, @fly-ai/flyai-cli may flush valid JSON before a libuv exit crash.
        if raw_payload is None or not isinstance(raw_payload.get("data"), dict):
            return ProviderResult(
                False,
                error_code="PROVIDER_ERROR",
                error_detail="FLYAI_INVALID_RESPONSE",
                provider_id="flyai",
                attribution=_ATTRIBUTION,
            )

        if self.capability == CAPABILITY_FLIGHT:
            normalized = _normalize_flights(raw_payload, norm_args, limit)
        elif self.capability == CAPABILITY_HOTEL:
            normalized = _normalize_hotels(raw_payload, norm_args, limit)
        else:
            normalized = _normalize_pois(raw_payload, norm_args, limit)

        fetched_at = datetime.now(UTC)
        self._write_cache(cache_file, normalized, fetched_at=fetched_at)
        return ProviderResult(
            True,
            data=normalized,
            provider_id="flyai",
            fetched_at=fetched_at,
            attribution=_ATTRIBUTION,
        )
