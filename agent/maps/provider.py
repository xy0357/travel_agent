"""Read-only adapters for AMap Web Service geocoding and route planning."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import socket
import time
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from agent.config import DATA_ROOT, settings
from agent.integrations.providers import ProviderMeta, ProviderResult, SQLiteRateLimiter
from agent.maps.navigation import gcj02_to_wgs84
from agent.maps.overseas import overseas_distance_km, resolve_overseas_center
from agent.maps.places import cross_prefecture_search_city
from agent.paths import data_root
from agent.security import (
    make_pinned_async_transport,
    order_pinned_ips,
    resolve_and_validate_outbound_url,
    validate_outbound_url,
)

_DEFAULT_DATA_ROOT = DATA_ROOT


def _effective_data_root() -> Path:
    return DATA_ROOT if DATA_ROOT != _DEFAULT_DATA_ROOT else data_root()

_BASE_URL = "https://restapi.amap.com"
_NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
_OVERPASS_URL = "https://overpass-api.de/api/interpreter"
_ATTRIBUTION = "高德地图 Web 服务 API"
_NOMINATIM_ATTRIBUTION = "OpenStreetMap Nominatim (AMap 海外/港澳配额受限回退)"
_REAL_ASYNC_CLIENT = httpx.AsyncClient
_REAL_HTTPX_HANDLE_ASYNC_REQUEST = httpx.AsyncHTTPTransport.handle_async_request
_FETCH_CACHE_TS: ContextVar[list[float | None] | None] = ContextVar("amap_fetch_cache_ts", default=None)


def _is_overseas_or_sar_tw_city(city_short: str) -> bool:
    if not city_short:
        return False
    return resolve_overseas_center(city_short) is not None or any(
        sar in city_short for sar in ("香港", "澳门", "台北", "高雄", "台湾")
    )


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


def _pinned_client_kwargs(url: str, ips: list[str], **base: Any) -> dict[str, Any]:
    from urllib.parse import urlsplit

    kwargs = dict(base)
    if ips and not kwargs.get("trust_env") and httpx.AsyncClient is _REAL_ASYNC_CLIENT:
        host = (urlsplit(url).hostname or "").rstrip(".").lower()
        if host:
            kwargs["transport"] = make_pinned_async_transport(
                httpx.AsyncHTTPTransport,
                pinned_ips={host: order_pinned_ips(ips)},
                resolve=_resolve_host,
                real_base_handler=_REAL_HTTPX_HANDLE_ASYNC_REQUEST,
            )
    return kwargs


def _is_osm_disabled() -> bool:
    disabled = {
        part.strip().lower()
        for part in str(getattr(settings, "disabled_mcp_servers", "") or "").split(",")
        if part.strip()
    }
    return "osm" in disabled


class AMapProvider:
    def __init__(
        self,
        capability: str,
        api_key: str,
        limiter: SQLiteRateLimiter,
        *,
        timeout_s: float = 12.0,
    ) -> None:
        if capability not in {"geo", "route", "poi"}:
            raise ValueError("AMap capability must be geo, route or poi")
        if not api_key.strip():
            raise ValueError("AMAP_API_KEY is required")
        self.capability = capability
        initial_settings_key = str(getattr(settings, "amap_api_key", "") or "").strip()
        self._api_key_override: str | None = (
            api_key if api_key.strip() != initial_settings_key else None
        )
        self.api_key = api_key
        self.limiter = limiter
        self.timeout_s = timeout_s
        self.meta = ProviderMeta(
            id="amap_web",
            capability=capability,
            tier="T1",
            freshness_ttl_s=900 if capability == "route" else 86_400,
            cache_ttl_s=300 if capability == "route" else 86_400,
            quota_per_min=60,
            license_note="按高德开放平台 Web 服务 API 授权及配额使用",
        )

    def _effective_api_key(self) -> str:
        if self._api_key_override is not None:
            return self._api_key_override.strip()
        return str(getattr(settings, "amap_api_key", "") or "").strip()

    def is_enabled(self) -> bool:
        return bool(getattr(settings, "amap_enabled", True)) and bool(self._effective_api_key())

    async def health(self) -> bool:
        return self.is_enabled()

    def _cache_file(self, path: str, params: dict[str, Any]) -> Path | None:
        """Quota is the scarce resource: identical questions must not be re-billed."""
        root = os.environ.get("AMAP_CACHE_DIR", "").strip()
        if not root:
            return None
        root_path = Path(root).expanduser()
        if not root_path.is_absolute():
            root_path = (_effective_data_root() / root_path).resolve()
        digest = hashlib.sha256(
            json.dumps([path, params], sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return root_path / f"{digest}.json"

    def _read_cache_with_meta(
        self, cache_file: Path | None, ttl_s: int
    ) -> tuple[dict[str, Any], float] | None:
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
        if time.time() - float(stored_at) > ttl_s:
            return None
        return payload, min(float(stored_at), time.time())

    def _read_cache(self, cache_file: Path | None, ttl_s: int) -> dict[str, Any] | None:
        entry = self._read_cache_with_meta(cache_file, ttl_s)
        return entry[0] if entry is not None else None

    def _write_cache(self, cache_file: Path | None, payload: dict[str, Any]) -> None:
        if cache_file is None:
            return
        try:
            cache_dir = cache_file.parent
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = cache_file.with_name(f"{cache_file.name}.{uuid.uuid4().hex}.tmp")
            try:
                tmp_file.write_text(
                    json.dumps({"stored_at": time.time(), "payload": payload}, ensure_ascii=False),
                    encoding="utf-8",
                )
                os.replace(tmp_file, cache_file)
            finally:
                tmp_file.unlink(missing_ok=True)
            files = sorted(
                (p for p in cache_dir.iterdir() if p.is_file() and p.suffix == ".json"),
                key=lambda p: p.stat().st_mtime,
            )
            if len(files) > 256:
                for old in files[: len(files) - 256]:
                    old.unlink(missing_ok=True)
        except OSError:
            return

    async def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        cache_file = self._cache_file(path, params)
        cached_entry = self._read_cache_with_meta(cache_file, int(self.meta.cache_ttl_s))
        ts_box = _FETCH_CACHE_TS.get()
        if cached_entry is not None:
            cached, stored_at = cached_entry
            if ts_box is not None:
                ts_box[0] = stored_at
            return cached
        if ts_box is not None:
            ts_box[0] = None
        target_url, pinned_ips = await _resolve_validated_outbound_url(f"{_BASE_URL}{path}")
        await self.limiter.acquire("amap")
        async with httpx.AsyncClient(
            **_pinned_client_kwargs(target_url, pinned_ips, timeout=self.timeout_s, follow_redirects=False, trust_env=False)
        ) as client:
            response = await client.get(
                target_url, params={**params, "key": self._effective_api_key()}
            )
            response.raise_for_status()
            payload = response.json()
        if not isinstance(payload, dict):
            raise TypeError("invalid provider response")
        # 只缓存明确成功的响应；失败/风控(code 非 1)不落盘，避免把错误钉住。
        if str(payload.get("status")) == "1":
            self._write_cache(cache_file, payload)
        return payload

    async def _nominatim_geocode(self, address: str, city: str) -> list[dict[str, Any]] | None:
        """Fallback geocoder via OpenStreetMap Nominatim when AMap abroad quota is exhausted."""
        if _is_osm_disabled():
            return None
        raw_addr = str(address or "").strip()
        raw_city = str(city or "").strip()
        city_short = raw_city.removesuffix("市")
        if not raw_addr:
            return None
        query = f"{raw_addr} {city_short}".strip() if (city_short and city_short not in raw_addr) else raw_addr
        center = resolve_overseas_center(city_short)
        cache_params = {"q": query, "city": city_short, "v": 2}
        cache_file = self._cache_file("/nominatim/search", cache_params)
        cached_entry = self._read_cache_with_meta(cache_file, int(self.meta.cache_ttl_s))
        ts_box = _FETCH_CACHE_TS.get()
        if cached_entry is not None:
            cached, stored_at = cached_entry
            if isinstance(cached, dict) and isinstance(cached.get("candidates"), list):
                if ts_box is not None:
                    ts_box[0] = stored_at
                return cached["candidates"] or None
        if ts_box is not None:
            ts_box[0] = None

        target_url, pinned_ips = await _resolve_validated_outbound_url(_NOMINATIM_URL)
        headers = {"User-Agent": "travel-agent/1.0 (+https://localhost)"}
        has_proxy = any(
            str(os.environ.get(name) or "").strip()
            for name in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")
        )
        viewbox_params: dict[str, Any] = {}
        query_attempts: list[tuple[str, dict[str, Any]]] = []
        if center is not None:
            dlng, dlat = (0.45, 0.35) if city_short in {"香港", "澳门"} else (0.65, 0.55)
            viewbox_params = {
                "viewbox": (
                    f"{center['longitude'] - dlng:.4f},{center['latitude'] + dlat:.4f},"
                    f"{center['longitude'] + dlng:.4f},{center['latitude'] - dlat:.4f}"
                ),
                "bounded": 1,
            }
            local_addr = re.sub(rf"^{re.escape(city_short)}(?:市|特别行政区)?[\s·・]+", "", raw_addr).strip()
            if local_addr and local_addr != query:
                query_attempts.append((local_addr, viewbox_params))
            query_attempts.append((query, viewbox_params))
        else:
            query_attempts.append((query, {}))

        for q_text, extra_params in query_attempts:
            await self.limiter.acquire("nominatim")
            req_params = {
                "q": q_text,
                "format": "jsonv2",
                "limit": 5,
                "addressdetails": 1,
                "accept-language": "zh-CN,zh,en",
                **extra_params,
            }
            candidate_rows: Any = None
            for use_env, step_timeout in ((False, min(4.0, self.timeout_s)), *([(True, min(8.0, self.timeout_s))] if has_proxy else [])):
                try:
                    async with httpx.AsyncClient(
                        **_pinned_client_kwargs(
                            target_url,
                            pinned_ips,
                            timeout=step_timeout,
                            follow_redirects=False,
                            trust_env=use_env,
                            headers=headers,
                        )
                    ) as client:
                        response = await client.get(target_url, params=req_params)
                        response.raise_for_status()
                        candidate_rows = response.json()
                        break
                except (httpx.HTTPError, ValueError):
                    continue
            if not isinstance(candidate_rows, list) or not candidate_rows:
                continue
            candidates: list[dict[str, Any]] = []
            for row in candidate_rows[:5]:
                if not isinstance(row, dict):
                    continue
                lat, lon = row.get("lat"), row.get("lon")
                if lat is None or lon is None:
                    continue
                try:
                    lat_f, lon_f = float(lat), float(lon)
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
                    continue
                display_name = str(row.get("display_name") or "").strip()
                if city_short in {"香港", "澳门"} and re.search(r"[\u4e00-\u9fff]{2,4}省", display_name):
                    continue
                if center is not None and overseas_distance_km(lon_f, lat_f, center["longitude"], center["latitude"]) > 65.0:
                    continue
                short_name = str(row.get("name") or "").strip() or display_name.split(",", 1)[0].strip()
                osm_cls = str(row.get("class") or "")
                osm_type_name = str(row.get("type") or "")
                candidates.append(
                    {
                        "id": f"osm-{row.get('osm_type', 'n')}-{row.get('osm_id', '')}",
                        "name": short_name,
                        "formatted_address": display_name,
                        "location": f"{lon_f},{lat_f}",
                        "level": "市" if osm_cls in {"boundary", "place"} and osm_type_name in {"city", "administrative", "town"} else "兴趣点",
                        "type": f"{osm_cls};{osm_type_name}".strip(";"),
                        "coordinate_system": "WGS84",
                    }
                )
            if candidates:
                self._write_cache(cache_file, {"candidates": candidates})
                return candidates
        return None

    async def fetch(self, **kwargs: Any) -> ProviderResult:
        if not bool(getattr(settings, "amap_enabled", True)):
            return ProviderResult(
                False,
                error_code="AMAP_DISABLED",
                error_detail="AMAP_DISABLED",
                attribution=_ATTRIBUTION,
            )
        if not self._effective_api_key():
            return ProviderResult(
                False,
                error_code="PROVIDER_UNHEALTHY",
                error_detail="AMAP_KEY_MISSING",
                attribution=_ATTRIBUTION,
            )
        ts_box: list[float | None] = [None]
        ts_token = _FETCH_CACHE_TS.set(ts_box)

        def _fetched_at() -> datetime:
            return datetime.fromtimestamp(ts_box[0], UTC) if ts_box[0] is not None else datetime.now(UTC)

        try:
            if self.capability == "geo":
                search_city = cross_prefecture_search_city(str(kwargs.get("city", "")), str(kwargs["address"]))
                poi_payload = await self._get(
                    "/v3/place/text",
                    {"keywords": kwargs["address"], "city": search_city, "citylimit": "true", "offset": 10, "page": 1, "extensions": "base"},
                )
                pois = _place_candidates(poi_payload.get("pois") or [], kwargs["address"])
                district_query = kwargs["address"].replace("路历史街区", "历史街区")
                if district_query != kwargs["address"] and not (
                    len(pois) == 1 and pois[0].get("name") == kwargs["address"]
                ):
                    district_payload = await self._get(
                        "/v3/place/text",
                        {"keywords": district_query, "city": search_city, "citylimit": "true", "offset": 10, "page": 1, "extensions": "base"},
                    )
                    for canonical_query in (district_query, kwargs["address"].removesuffix("历史街区")):
                        district_pois = _place_candidates(district_payload.get("pois") or [], canonical_query)
                        if district_payload.get("status") == "1" and len(district_pois) == 1 and district_pois[0].get("name") == canonical_query and str(district_pois[0].get("type", "")).startswith("风景名胜;"):
                            pois = district_pois
                            break
                if poi_payload.get("status") == "1" and pois:
                    return ProviderResult(True, data=pois, fetched_at=_fetched_at(), attribution=_ATTRIBUTION)
                address = kwargs["address"]
                city = kwargs.get("city", "")
                poi_infocode = str(poi_payload.get("infocode") or "")
                abroad_limited = poi_infocode == "10045"
                payload: dict[str, Any] = {}
                if not abroad_limited:
                    payload = await self._get(
                        "/v3/geocode/geo",
                        {"address": address, "city": search_city},
                    )
                    if (
                        payload.get("status") != "1"
                        and str(payload.get("infocode")) == "30001"
                        and isinstance(address, str) and address.strip()
                        and isinstance(search_city, str) and search_city.strip()
                        and search_city.strip().removesuffix("市") not in address
                    ):
                        payload = await self._get(
                            "/v3/geocode/geo",
                            {"address": f"{search_city.strip()} {address.strip()}", "city": search_city},
                        )
                    abroad_limited = str(payload.get("infocode") or "") == "10045"
                if abroad_limited or payload.get("status") != "1":
                    city_short = str(city or "").strip().removesuffix("市")
                    addr_short = str(address or "").strip().removesuffix("市")
                    if addr_short and city_short and addr_short == city_short:
                        center = resolve_overseas_center(city_short)
                        if center is not None:
                            return ProviderResult(
                                True,
                                data=[
                                    {
                                        "formatted_address": city_short,
                                        "location": f"{center['longitude']},{center['latitude']}",
                                        "level": "市",
                                        "coordinate_system": "WGS84",
                                    }
                                ],
                                fetched_at=datetime.now(UTC),
                                attribution=_ATTRIBUTION,
                            )
                    if abroad_limited or _is_overseas_or_sar_tw_city(city_short):
                        nom_data = await self._nominatim_geocode(str(address or ""), str(city or ""))
                        if nom_data:
                            return ProviderResult(
                                True,
                                data=nom_data,
                                fetched_at=_fetched_at(),
                                attribution=_NOMINATIM_ATTRIBUTION,
                            )
                        osm_disabled = _is_osm_disabled()
                        return ProviderResult(
                            False,
                            error_code="PROVIDER_ERROR",
                            error_detail="OSM_DISABLED" if osm_disabled else "NOMINATIM_NO_RESULTS",
                            attribution=_ATTRIBUTION if osm_disabled else _NOMINATIM_ATTRIBUTION,
                        )
                    return ProviderResult(
                        False,
                        error_code="PROVIDER_ERROR",
                        error_detail="AMAP_API_REJECTED",
                        attribution=_ATTRIBUTION,
                    )
                geocodes = payload.get("geocodes") or []
                data = [
                    {
                        "formatted_address": item.get("formatted_address"),
                        "location": item.get("location"),
                        "level": item.get("level"),
                    }
                    for item in geocodes[:5]
                    if isinstance(item, dict)
                ]
                city_short = str(city or "").strip().removesuffix("市")
                addr_short = str(address or "").strip().removesuffix("市")
                if _is_overseas_or_sar_tw_city(city_short) and (
                    not data
                    or (
                        addr_short
                        and addr_short != city_short
                        and all(str(item.get("level") or "") in {"省", "市"} for item in data)
                    )
                ):
                    if not data and addr_short and addr_short == city_short:
                        center = resolve_overseas_center(city_short)
                        if center is not None:
                            return ProviderResult(
                                True,
                                data=[
                                    {
                                        "formatted_address": city_short,
                                        "location": f"{center['longitude']},{center['latitude']}",
                                        "level": "市",
                                        "coordinate_system": "WGS84",
                                    }
                                ],
                                fetched_at=datetime.now(UTC),
                                attribution=_ATTRIBUTION,
                            )
                    nom_data = await self._nominatim_geocode(str(address or ""), str(city or ""))
                    if nom_data:
                        return ProviderResult(
                            True,
                            data=nom_data,
                            fetched_at=_fetched_at(),
                            attribution=_NOMINATIM_ATTRIBUTION,
                        )
            elif self.capability == "poi":
                keywords = str(kwargs.get("keywords") or "").strip()
                city = str(kwargs.get("city") or "").strip()
                if not keywords or not city:
                    return ProviderResult(
                        False,
                        error_code="BAD_ARGUMENTS",
                        error_detail="AMAP_POI_KEYWORDS_AND_CITY_REQUIRED",
                        attribution=_ATTRIBUTION,
                    )
                category = str(kwargs.get("category") or "").strip().lower()
                poi_types = _POI_CATEGORY_TYPES.get(category, _DEFAULT_POI_TYPES)
                limit = max(1, min(15, int(kwargs.get("limit") or 10)))
                payload = await self._get(
                    "/v3/place/text",
                    {
                        "keywords": keywords,
                        "city": city,
                        "citylimit": "true",
                        "types": poi_types,
                        "offset": min(20, limit + 6),
                        "page": 1,
                        "extensions": "all",
                    },
                )
                if payload.get("status") != "1":
                    return ProviderResult(
                        False,
                        error_code="PROVIDER_ERROR",
                        error_detail=(
                            "AMAP_ABROAD_QUOTA_EXCEEDED"
                            if str(payload.get("infocode") or "") == "10045"
                            else "AMAP_API_REJECTED"
                        ),
                        attribution=_ATTRIBUTION,
                    )
                data = _filter_city_pois(payload.get("pois") or [], query=keywords, limit=limit)
            else:
                mode = kwargs["mode"]
                if _same_coordinate(kwargs["origin"], kwargs["destination"]):
                    return ProviderResult(
                        False,
                        error_code="PROVIDER_ERROR",
                        error_detail="AMAP_ROUTE_IDENTICAL_ENDPOINTS",
                        attribution=_ATTRIBUTION,
                    )
                endpoints = {
                    "transit": ("/v3/direction/transit/integrated", True),
                    "walking": ("/v3/direction/walking", False),
                    "driving": ("/v3/direction/driving", False),
                    "cycling": ("/v4/direction/bicycling", False),
                }
                endpoint, needs_city = endpoints[mode]
                params: dict[str, Any] = {
                    "origin": kwargs["origin"],
                    "destination": kwargs["destination"],
                }
                if needs_city:
                    city = str(kwargs.get("city") or "").strip()
                    if not city:
                        return ProviderResult(
                            False,
                            error_code="BAD_ARGUMENTS",
                            error_detail="AMAP_TRANSIT_CITY_REQUIRED",
                            attribution=_ATTRIBUTION,
                        )
                    params["city"] = city
                    params["extensions"] = "all"
                if mode == "driving":
                    params["extensions"] = "all"
                payload = await self._get(endpoint, params)
                if mode == "cycling":
                    success = payload.get("errcode") == 0
                    route_payload = payload.get("data") or payload.get("route") or {}
                else:
                    success = payload.get("status") == "1"
                    route_payload = payload
                if not success:
                    return ProviderResult(
                        False,
                        error_code="PROVIDER_ERROR",
                        error_detail=(
                            "AMAP_ABROAD_QUOTA_EXCEEDED"
                            if str(payload.get("infocode") or "") == "10045"
                            else "AMAP_API_REJECTED"
                        ),
                        attribution=_ATTRIBUTION,
                    )
                data = _route_summary(route_payload, mode)
            return ProviderResult(
                True,
                data=data,
                fetched_at=_fetched_at(),
                attribution=_ATTRIBUTION,
            )
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as error:
            if isinstance(error, httpx.TimeoutException):
                detail = "AMAP_TIMEOUT"
            elif isinstance(error, httpx.ConnectError):
                detail = "AMAP_CONNECTION_ERROR"
            elif isinstance(error, httpx.HTTPStatusError):
                detail = f"AMAP_HTTP_{error.response.status_code}"
            else:
                detail = "AMAP_REQUEST_FAILED"
            return ProviderResult(
                False,
                error_code="PROVIDER_ERROR",
                error_detail=detail,
                attribution=_ATTRIBUTION,
            )
        finally:
            _FETCH_CACHE_TS.reset(ts_token)


_DEFAULT_POI_TYPES = "110000|140000|050000"
_POI_CATEGORY_TYPES = {
    "景点": "110000|140000",
    "scenic": "110000|140000",
    "美食": "050000",
    "food": "050000",
    "住宿": "100000",
    "hotel": "100000",
    "休闲": "080000|110000",
    "leisure": "080000|110000",
    "博物馆": "140100|140200|140300",
}
_POI_NOISE_KINDS = ("公交车站", "地铁站", "商务住宅", "公司企业", "通行设施")
_POI_NOISE_NAMES = ("停车场", "售票处", "乘车点", "游客服务中心", "卫生间", "厕所", "母婴室", "消防", "派出所", "公安局")


def _filter_city_pois(pois: list[Any], *, query: str, limit: int) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for poi in pois:
        if not isinstance(poi, dict):
            continue
        name = str(poi.get("name") or "").strip()
        location = str(poi.get("location") or "").strip()
        if not name or not location or name in seen:
            continue
        kind = str(poi.get("type") or "")
        if any(tok in kind for tok in _POI_NOISE_KINDS) and name != query:
            continue
        if any(tok in name and tok not in query for tok in _POI_NOISE_NAMES):
            continue
        seen.add(name)
        biz = poi.get("biz_ext") if isinstance(poi.get("biz_ext"), dict) else {}
        rating = str(biz.get("rating") or "").strip()
        results.append({
            "id": poi.get("id"),
            "name": name,
            "address": str(poi.get("address") or "").strip(),
            "location": location,
            "type": kind,
            "district": str(poi.get("adname") or "").strip(),
            "rating": rating if rating and rating != "[]" else "",
        })
        if len(results) >= limit:
            break
    return results


def _route_summary(payload: dict[str, Any], mode: str) -> dict[str, Any]:
    route = payload.get("route") or payload
    if mode == "transit":
        paths = route.get("transits") or []
        routes = [
                {
                    "duration_s": path.get("duration"),
                    "distance_m": path.get("distance"),
                    "walking_distance_m": path.get("walking_distance"),
                    "fare_cny": path.get("cost"),
                    "taxi_estimate_cny": route.get("taxi_cost"),
                    "segments": [
                        {
                            "walking": {
                                "distance_m": (segment.get("walking") or {}).get("distance"),
                                "duration_s": (segment.get("walking") or {}).get("duration"),
                                "steps": [
                                    {
                                        "instruction": step.get("instruction"),
                                        "distance_m": step.get("distance"),
                                        "duration_s": step.get("duration"),
                                    }
                                    for step in ((segment.get("walking") or {}).get("steps") or [])
                                    if isinstance(step, dict)
                                ],
                            },
                            "buslines": [
                                {
                                    "name": line.get("name"),
                                    "distance_m": line.get("distance"),
                                    "duration_s": line.get("duration"),
                                    "departure_stop": (line.get("departure_stop") or {}).get("name"),
                                    "arrival_stop": (line.get("arrival_stop") or {}).get("name"),
                                    "via_stops": [
                                        stop.get("name")
                                        for stop in (line.get("via_stops") or [])
                                        if isinstance(stop, dict)
                                    ],
                                    "start_time": _station_time(line.get("station_start_time")),
                                    "end_time": _station_time(line.get("station_end_time")),
                                }
                                for line in ((segment.get("bus") or {}).get("buslines") or [])
                                if isinstance(line, dict)
                            ],
                        }
                        for segment in (path.get("segments") or [])
                        if isinstance(segment, dict)
                    ],
                    **_route_geometry(path),
                }
                for path in paths[:3]
                if isinstance(path, dict)
            ]
        return {"mode": mode, "routes": routes}
    paths = route.get("paths") or []
    routes = [
            {
                "duration_s": path.get("duration"),
                "distance_m": path.get("distance"),
                "tolls_cny": path.get("tolls"),
                "taxi_estimate_cny": route.get("taxi_cost"),
                "steps": [
                    {
                        "instruction": step.get("instruction"),
                        "road": step.get("road"),
                        "distance_m": step.get("distance"),
                        "duration_s": step.get("duration"),
                    }
                    for step in (path.get("steps") or [])
                    if isinstance(step, dict)
                ],
                **_route_geometry(path),
            }
            for path in paths[:3]
            if isinstance(path, dict)
        ]
    return {"mode": mode, "routes": routes}


def _route_geometry(route: dict[str, Any], *, max_points: int = 256) -> dict[str, str]:
    """Keep a compact, validated, evenly sampled route line for map rendering."""
    points: list[tuple[float, float]] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            polyline = value.get("polyline")
            if isinstance(polyline, str):
                for pair in polyline.split(";"):
                    parts = pair.split(",")
                    if len(parts) != 2:
                        continue
                    try:
                        lng, lat = float(parts[0]), float(parts[1])
                    except ValueError:
                        continue
                    if not (math.isfinite(lng) and math.isfinite(lat) and -180 <= lng <= 180 and -90 <= lat <= 90):
                        continue
                    point = (lng, lat)
                    if not points or points[-1] != point:
                        points.append(point)
            for key, child in value.items():
                if key != "polyline":
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(route)
    if len(points) < 2:
        return {}
    if len(points) > max_points:
        last = len(points) - 1
        points = [points[round(index * last / (max_points - 1))] for index in range(max_points)]
    return {"geometry": ";".join(f"{lng:.6f},{lat:.6f}" for lng, lat in points)}


def _place_candidates(pois: list[Any], query: str) -> list[dict[str, Any]]:
    from agent.maps.places import _unrequested_road_entrance

    candidates = []
    city_prefixed = []
    lodging_city_stripped: list[dict[str, Any]] = []
    station_requested = bool(re.search(r"站|公交|地铁", query))
    lodging_requested = any(
        word in query for word in ("酒店", "住宿", "民宿", "宾馆", "饭店", "客栈", "旅馆")
    )
    for poi in pois:
        if not isinstance(poi, dict) or not poi.get("location"):
            continue
        kind = str(poi.get("type") or "")
        name = str(poi.get("name") or "")
        if _unrequested_road_entrance(name, kind, query, str(poi.get("cityname") or "")):
            continue
        if any(word in name and word not in query for word in ("消防", "派出所", "警务", "公安局", "居委会", "街道办")):
            continue
        if ("公交车站" in kind or "地铁站" in kind or "公交站" in name) and not station_requested:
            continue
        if "住宿服务" in kind and not lodging_requested:
            continue
        if any(word in kind for word in ("商务住宅", "公司企业")) and name != query:
            continue
        if (
            any(word in kind for word in ("购物服务", "餐饮服务"))
            and name != query
            and not (lodging_requested and "住宿服务" in kind)
            and not any(word in query for word in ("餐厅", "商场", "餐馆", "购物"))
        ):
            continue
        if any(word in name for word in ("停车场", "售票处", "乘车点", "游客服务中心")) and not any(word in query for word in ("停车", "售票", "乘车", "服务中心")):
            continue
        if any(word in name for word in ("卫生间", "厕所", "母婴室")) and not any(word in query for word in ("卫生间", "厕所", "母婴室")):
            continue
        city = poi.get("cityname") or ""
        district = poi.get("adname") or ""
        address = poi.get("address") or ""
        formatted = "".join(value for value in (city, district, address, name) if isinstance(value, str))
        candidate = {"id": poi.get("id"), "name": name, "formatted_address": formatted, "location": poi["location"], "level": "兴趣点", "type": kind}
        candidates.append(candidate)
        if isinstance(city, str) and city and name == city.removesuffix("市") + query and kind.startswith("风景名胜;"):
            city_prefixed.append(candidate)
        if (
            lodging_requested
            and "住宿服务" in kind
            and ("暂停营业" not in name or "暂停营业" in query)
            and isinstance(city, str)
            and city
        ):
            city_base = city.removesuffix("市")
            if city_base and query.startswith(city_base):
                stripped = query.removeprefix(city_base)
                if stripped and re.sub(r"[\W_]+", "", name) == re.sub(r"[\W_]+", "", stripped):
                    lodging_city_stripped.append(candidate)
    normalize = lambda value: re.sub(r"[\W_]+", "", value)
    exact = [poi for poi in candidates if normalize(poi["name"]) == normalize(query)]
    if len(exact) == 1:
        return exact
    if lodging_requested:
        lodging_exact = [poi for poi in exact if "住宿服务" in str(poi["type"])]
        if len(lodging_exact) == 1:
            return lodging_exact
    scenic_exact = [poi for poi in exact if str(poi["type"]).startswith("风景名胜;")]
    if len(scenic_exact) == 1:
        return scenic_exact
    if len(city_prefixed) == 1:
        return city_prefixed
    canonical = [poi for poi in candidates if str(poi["type"]).startswith("风景名胜;") and (
        normalize(poi["name"]) in {normalize(query + suffix) for suffix in ("景区", "风景区", "风景名胜区")}
        or normalize(poi["name"].rsplit("-", 1)[-1]) == normalize(query)
    )]
    if len(canonical) == 1:
        return canonical
    stations = [poi for poi in candidates if poi["name"] == query + "站" and str(poi["type"]).endswith(";火车站")]
    if len(stations) == 1:
        return stations
    if lodging_requested and len(lodging_city_stripped) == 1:
        return lodging_city_stripped
    matching = [
        poi for poi in candidates
        if query in poi["name"]
        and "-" not in poi["name"]
        and (not lodging_requested or "暂停营业" not in poi["name"] or "暂停营业" in query)
    ]
    if lodging_requested and len(matching) != 1:
        lodging_matching = [poi for poi in matching if "住宿服务" in str(poi["type"])]
        if len(lodging_matching) == 1:
            return lodging_matching
    return matching if len(matching) == 1 else candidates[:5]


def _station_time(value: Any) -> str | None:
    if isinstance(value, str) and len(value) == 4 and value.isdigit():
        return f"{value[:2]}:{value[2:]}"
    return None


def _same_coordinate(origin: Any, destination: Any) -> bool:
    try:
        first = tuple(float(value) for value in str(origin).split(","))
        second = tuple(float(value) for value in str(destination).split(","))
    except ValueError:
        return False
    return len(first) == len(second) == 2 and first == second


_NEARBY_CATEGORY_SPECS: dict[str, dict[str, str]] = {
    "food": {
        "label": "美食小吃",
        "amap_types": "050000",
        "amap_keywords": "美食",
        "osm_filter": '["amenity"~"restaurant|fast_food|food_court|biergarten"]',
    },
    "cafe": {
        "label": "咖啡茶饮",
        "amap_types": "050500|050600",
        "amap_keywords": "咖啡 茶馆",
        "osm_filter": '["amenity"~"cafe|tea"]',
    },
    "indoor": {
        "label": "避雨室内",
        "amap_types": "140000|060100|080600",
        "amap_keywords": "博物馆 美术馆 商场",
        "osm_filter": '["tourism"~"museum|gallery"]',
    },
    "convenience": {
        "label": "便利药店",
        "amap_types": "060200|090600",
        "amap_keywords": "便利店 药店",
        "osm_filter": '["shop"~"convenience|supermarket"]',
    },
}


def _haversine_meters(lat1: float, lng1: float, lat2: float, lng2: float) -> int:
    rad = math.pi / 180.0
    dlat = (lat2 - lat1) * rad
    dlng = (lng2 - lng1) * rad
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1 * rad) * math.cos(lat2 * rad) * math.sin(dlng / 2) ** 2
    )
    return max(1, round(2 * 6_371_000 * math.asin(min(1.0, math.sqrt(a)))))


def _is_domestic_point(lat: float, lng: float, destination: str = "") -> bool:
    from agent.maps.overseas import resolve_overseas_center

    if destination and (
        resolve_overseas_center(destination) is not None
        or any(sar in destination for sar in ("香港", "澳门", "台北", "高雄", "台湾"))
    ):
        return False
    if 21.8 <= lat <= 25.35 and 119.3 <= lng <= 122.1:
        return False
    # Macau Peninsula / Taipa / Coloane (keeps adjacent mainland Zhuhai domestic).
    if (22.180 <= lat <= 22.215 and 113.530 <= lng <= 113.560) or (
        22.108 <= lat <= 22.180 and 113.548 <= lng <= 113.595
    ):
        return False
    # Hong Kong Island, Kowloon, Lantau & New Territories (south of Shenzhen River/Bay).
    if (22.15 <= lat <= 22.44 and 113.83 <= lng <= 114.45) or (
        22.44 < lat <= 22.505 and 113.95 <= lng <= 114.36
    ):
        return False
    return 18.0 <= lat <= 54.0 and 72.004 <= lng <= 137.8347


def _parse_amap_nearby_items(
    pois: list[Any],
    *,
    category: str,
    origin_lat: float,
    origin_lng: float,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in pois:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "").strip()
        loc = str(raw.get("location") or "").strip()
        if not name or "," not in loc:
            continue
        if name in seen:
            continue
        try:
            plng, plat = map(float, loc.split(",", 1))
        except ValueError:
            continue
        if not (math.isfinite(plat) and math.isfinite(plng)):
            continue
        seen.add(name)
        dist_raw = raw.get("distance")
        try:
            distance_m = int(float(dist_raw)) if dist_raw not in (None, "") else _haversine_meters(
                origin_lat, origin_lng, plat, plng
            )
        except (TypeError, ValueError):
            distance_m = _haversine_meters(origin_lat, origin_lng, plat, plng)
        addr_raw = raw.get("address")
        address = (
            addr_raw.strip()
            if isinstance(addr_raw, str)
            else " ".join(str(x) for x in addr_raw if x)
            if isinstance(addr_raw, list)
            else ""
        )
        type_raw = str(raw.get("type") or "").split(";", 1)[-1].strip()
        items.append(
            {
                "id": str(raw.get("id") or f"amap-{len(items)}"),
                "name": name,
                "address": address or str(raw.get("adname") or ""),
                "category": category,
                "distance_m": distance_m,
                "geo": {"latitude": plat, "longitude": plng},
                "coordinate_system": "GCJ-02",
                "source": "amap",
                "type_label": type_raw or _NEARBY_CATEGORY_SPECS[category]["label"],
            }
        )
        if len(items) >= 8:
            break
    items.sort(key=lambda row: int(row.get("distance_m") or 0))
    return items


def _parse_overpass_nearby_items(
    elements: list[Any],
    *,
    category: str,
    origin_lat: float,
    origin_lng: float,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in elements:
        if not isinstance(raw, dict):
            continue
        tags = raw.get("tags") if isinstance(raw.get("tags"), dict) else {}
        name = str(tags.get("name") or tags.get("name:en") or "").strip()
        if not name or name in seen:
            continue
        center = raw.get("center") if isinstance(raw.get("center"), dict) else {}
        plat = raw.get("lat") if raw.get("lat") is not None else center.get("lat")
        plng = raw.get("lon") if raw.get("lon") is not None else center.get("lon")
        try:
            flat, flng = float(plat), float(plng)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(flat) and math.isfinite(flng)):
            continue
        seen.add(name)
        address = " ".join(
            part
            for part in (
                str(tags.get("addr:street") or "").strip(),
                str(tags.get("addr:housenumber") or "").strip(),
            )
            if part
        )
        kind_tag = str(
            tags.get("cuisine")
            or tags.get("amenity")
            or tags.get("tourism")
            or tags.get("shop")
            or _NEARBY_CATEGORY_SPECS[category]["label"]
        )
        items.append(
            {
                "id": f"osm-{raw.get('id', len(items))}",
                "name": name,
                "address": address,
                "category": category,
                "distance_m": _haversine_meters(origin_lat, origin_lng, flat, flng),
                "geo": {"latitude": flat, "longitude": flng},
                "coordinate_system": "WGS84",
                "source": "osm",
                "type_label": kind_tag,
            }
        )
        if len(items) >= 12:
            break
    items.sort(key=lambda row: int(row.get("distance_m") or 0))
    return items[:8]


async def search_nearby_pois(
    lat: float,
    lng: float,
    *,
    category: str = "food",
    radius_m: int = 1000,
    city: str = "",
    destination: str = "",
    api_key: str = "",
    limiter: SQLiteRateLimiter | None = None,
    timeout_s: float = 8.0,
    coordinate_system: str = "",
) -> dict[str, Any]:
    """Search nearby POIs within ``radius_m`` via AMap or keyless OSM Overpass fallback."""
    cat = category if category in _NEARBY_CATEGORY_SPECS else "food"
    spec = _NEARBY_CATEGORY_SPECS[cat]
    clamped_radius = max(200, min(3000, int(radius_m)))
    amap_active = bool(getattr(settings, "amap_enabled", True))
    use_amap = (
        amap_active
        and bool(api_key.strip())
        and coordinate_system != "WGS84"
        and (
            _is_domestic_point(lat, lng, destination or city)
            or (
                coordinate_system == "GCJ-02"
                and 18.0 <= lat <= 54.0
                and 72.004 <= lng <= 137.8347
            )
        )
    )

    if use_amap:
        try:
            params: dict[str, Any] = {
                "location": f"{lng:.6f},{lat:.6f}",
                "radius": clamped_radius,
                "types": spec["amap_types"],
                "keywords": spec["amap_keywords"],
                "offset": 8,
                "page": 1,
                "sortrule": "distance",
                "extensions": "base",
            }
            if city.strip():
                params["city"] = city.strip()
            if limiter is not None:
                helper = AMapProvider("geo", api_key, limiter, timeout_s=timeout_s)
                payload = await helper._get("/v3/place/around", params)
            else:
                amap_url, amap_ips = await _resolve_validated_outbound_url(f"{_BASE_URL}/v3/place/around")
                async with httpx.AsyncClient(
                    **_pinned_client_kwargs(amap_url, amap_ips, timeout=timeout_s, follow_redirects=False, trust_env=False)
                ) as client:
                    resp = await client.get(
                        amap_url,
                        params={**params, "key": api_key},
                    )
                    resp.raise_for_status()
                    payload = resp.json()
            if isinstance(payload, dict) and str(payload.get("status")) == "1":
                items = _parse_amap_nearby_items(
                    payload.get("pois") or [],
                    category=cat,
                    origin_lat=lat,
                    origin_lng=lng,
                )
                return {
                    "ok": True,
                    "source": "amap",
                    "category": cat,
                    "radius_m": clamped_radius,
                    "items": items,
                }
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            pass

    if _is_osm_disabled():
        both_disabled = not amap_active or not api_key.strip()
        return {
            "ok": False,
            "source": "disabled",
            "category": cat,
            "radius_m": clamped_radius,
            "items": [],
            "error_code": "NEARBY_SEARCH_DISABLED" if both_disabled else "OSM_DISABLED",
            "degraded_note": (
                "高德与 OpenStreetMap 附近搜索均已关闭，暂无法查询周边地点。"
                if both_disabled
                else "OpenStreetMap 附近搜索已关闭，当前区域暂无可用的周边搜索服务。"
            ),
        }

    is_gcj_input = coordinate_system == "GCJ-02" or (
        not coordinate_system and _is_domestic_point(lat, lng, destination or city)
    )
    q_lng, q_lat = gcj02_to_wgs84(lng, lat) if is_gcj_input else (lng, lat)
    overpass_query = (
        f"[out:json][timeout:5];"
        f"nwr(around:{clamped_radius},{q_lat:.6f},{q_lng:.6f}){spec['osm_filter']};"
        f"out center 12;"
    )
    try:
        overpass_url, overpass_ips = await _resolve_validated_outbound_url(_OVERPASS_URL)
        if limiter is not None:
            await limiter.acquire("overpass")
        async with httpx.AsyncClient(
            **_pinned_client_kwargs(overpass_url, overpass_ips, timeout=min(timeout_s, 6.0), follow_redirects=False, trust_env=False)
        ) as client:
            resp = await client.post(
                overpass_url,
                data={"data": overpass_query},
                headers={"User-Agent": "travel-agent-nearby/1.0"},
            )
            resp.raise_for_status()
            payload = resp.json()
        if isinstance(payload, dict):
            items = _parse_overpass_nearby_items(
                payload.get("elements") or [],
                category=cat,
                origin_lat=q_lat,
                origin_lng=q_lng,
            )
            return {
                "ok": True,
                "source": "osm",
                "category": cat,
                "radius_m": clamped_radius,
                "items": items,
            }
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        pass

    return {
        "ok": False,
        "source": "fallback",
        "category": cat,
        "radius_m": clamped_radius,
        "items": [],
        "degraded_note": "附近搜索服务暂不可用，可点击「问小红书避坑」改用攻略检索。",
    }
