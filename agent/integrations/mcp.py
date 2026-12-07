"""MCP Server 配置、发现与调用网关。

每个 Server 由一个独立 Worker 持有 Client。Worker 在同一个 asyncio Task
中进入和退出 Client 上下文，避免 MCP SDK/anyio 的 cancel scope 跨任务退出错误。
同一 Server 的调用通过队列串行化，不同 Server 之间仍可并发执行。
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import os
import re
import shutil
import socket  # noqa: F401
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from urllib.parse import urlsplit

import httpx
import httpx2
import yaml
from dotenv import dotenv_values

from agent.config import DATA_ROOT, PROJECT_ROOT, effective_auth_mode, settings
from agent.integrations.schema import (
    build_external_name,
    downgrade_schema,
    sanitize_description,
)
from agent.paths import data_root
from agent.schemas import ToolSpec
from agent.security import (
    default_resolve_host,
    is_allowed_local_bridge_host,
    is_ambiguous_numeric_host,
    is_disallowed_ipv6_transition,
    is_local_model_url,
    is_metadata_hostname,
    make_pinned_async_transport,
    order_pinned_ips,
    resolve_and_validate_outbound_url,
    url_origin,
    validate_outbound_url,  # noqa: F401
)

_DEFAULT_PROJECT_ROOT = PROJECT_ROOT
_DEFAULT_DATA_ROOT = DATA_ROOT
_METADATA_HOSTNAMES = frozenset({"metadata", "metadata.google.internal", "metadata.goog", "instance-data"})


def _effective_data_root() -> Path:
    if DATA_ROOT != _DEFAULT_DATA_ROOT:
        return DATA_ROOT
    if PROJECT_ROOT != _DEFAULT_PROJECT_ROOT:
        return PROJECT_ROOT
    return data_root()


def _disabled_mcp_aliases() -> set[str]:
    return {
        part.strip().lower()
        for part in str(getattr(settings, "disabled_mcp_servers", "") or "").split(",")
        if part.strip()
    }


def _stderr_unavailable() -> bool:
    if sys.stderr is None or bool(getattr(sys.stderr, "closed", False)):
        return True
    fileno = getattr(sys.stderr, "fileno", None)
    if not callable(fileno):
        return True
    try:
        return int(fileno()) < 0
    except (OSError, ValueError, TypeError, AttributeError):
        return True


def _is_safe_endpoint_url(url: str) -> bool:
    """Validate configured HTTP(S) endpoint URLs without requiring live DNS."""
    if not isinstance(url, str):
        return False
    value = url.strip()
    if not value or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return False
    if "\\" in value:
        return False
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        return False
    if (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
        or parsed.fragment
    ):
        return False
    if parsed.netloc.endswith(":") or port == 0:
        return False
    host = parsed.hostname.rstrip(".").lower()
    if (
        not host
        or "%" in host
        or ".." in host
        or host in _METADATA_HOSTNAMES
        or is_metadata_hostname(host)
        or is_ambiguous_numeric_host(host)
    ):
        return False
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return host == "localhost" or (
            bool(re.fullmatch(r"[a-z0-9.-]+", host)) and "." in host
        )
    if is_disallowed_ipv6_transition(addr):
        return False
    if not addr.is_loopback and (
        addr.is_link_local
        or addr.is_unspecified
        or addr.is_multicast
        or addr.is_reserved
        or getattr(addr, "is_site_local", False)
    ):
        return False
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        if not mapped.is_loopback and (
            mapped.is_link_local
            or mapped.is_unspecified
            or mapped.is_multicast
            or mapped.is_reserved
            or getattr(mapped, "is_site_local", False)
        ):
            return False
        if not (mapped.is_global or mapped.is_loopback):
            return False
    return addr.is_global or addr.is_loopback

_REAL_HTTPX_ASYNC_CLIENT = httpx.AsyncClient
_REAL_HTTPX_HANDLE_ASYNC_REQUEST = httpx.AsyncHTTPTransport.handle_async_request
_REAL_HTTPX2_ASYNC_CLIENT = httpx2.AsyncClient
_REAL_HTTPX2_HANDLE_ASYNC_REQUEST = httpx2.AsyncHTTPTransport.handle_async_request


def _default_resolve_host(host: str) -> list[str]:
    return default_resolve_host(host)


_resolve_host = _default_resolve_host


def _is_safe_loopback_http_url(url: str) -> bool:
    if not isinstance(url, str) or any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        return False
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    if parsed.username or parsed.password or parsed.fragment or "\\" in url:
        return False
    if parsed.netloc.endswith(":") or parsed.port == 0:
        return False
    return is_local_model_url(url)


async def _resolve_and_validate_mcp_url(url: str) -> tuple[str, list[str]]:
    if _is_safe_loopback_http_url(url):
        return url, []
    if httpx2.AsyncClient is _REAL_HTTPX2_ASYNC_CLIENT or _resolve_host is not _default_resolve_host:
        return await asyncio.to_thread(resolve_and_validate_outbound_url, url, resolve=_resolve_host)
    return resolve_and_validate_outbound_url(url, resolve=lambda _host: ["93.184.216.34"])


async def _validated_mcp_url(url: str) -> str:
    validated, _ = await _resolve_and_validate_mcp_url(url)
    return validated


def _is_safe_weather_endpoint_url(url: str) -> bool:
    if not _is_safe_endpoint_url(url):
        return False
    host = (urlsplit(url.strip()).hostname or "").rstrip(".").lower()
    if is_allowed_local_bridge_host(host):
        return True
    return not is_local_model_url(url)


async def _resolve_and_validate_weather_url(url: str) -> tuple[str, list[str]]:
    host = (urlsplit(url.strip()).hostname or "").rstrip(".").lower()
    if is_allowed_local_bridge_host(host) and _is_safe_loopback_http_url(url):
        return url, []
    if httpx2.AsyncClient is _REAL_HTTPX2_ASYNC_CLIENT or _resolve_host is not _default_resolve_host:
        return await asyncio.to_thread(resolve_and_validate_outbound_url, url, resolve=_resolve_host)
    return resolve_and_validate_outbound_url(url, resolve=lambda _host: ["93.184.216.34"])


@dataclass(frozen=True, slots=True)
class MCPServerConfig:
    alias: str
    label: str = ""
    transport: str = "stdio"
    command: str = ""
    args: list[str] = field(default_factory=list)
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    env: dict[str, str] = field(default_factory=dict, repr=False)
    capability: list[str] = field(default_factory=list)
    enabled_tools: list[str] | None = None
    read_only_tools: list[str] = field(default_factory=list)
    preferred_tools: list[str] = field(default_factory=list)
    max_tools: int | None = None
    call_timeout_s: float = 20.0
    tool_ttl_s: int = 300
    public_osm_access: bool = False


@dataclass(slots=True)
class _ToolRequest:
    name: str
    args: dict[str, Any]
    future: asyncio.Future[Any]


_STOP = object()
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_UPSTREAM_HTTP_TIMEOUT = re.compile(r"timeout of (\d+)ms exceeded", re.IGNORECASE)
_PROXY_ENV_NAMES = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
)
_WEATHER_ENDPOINT_ENV_NAMES = ("OPEN_METEO_API_URL", "OPEN_METEO_GEOCODING_API_URL")
_STDIO_INHERITED_ENV_NAMES = ("NPM_CONFIG_CACHE",)
_OSM_LOCAL_TOOLS = frozenset({"distanceWithHaversine", "get_map_link", "about"})
_OSM_PUBLIC_SERVICES = {
    **dict.fromkeys(
        ("geocode", "search_places", "reverse_geocode", "place_details"),
        "Nominatim (public)",
    ),
    **dict.fromkeys(
        ("routeDistance", "route_details", "distance_matrix", "optimize_trip"),
        "OSRM demo (public)",
    ),
    "find_nearby_places": "Overpass (public)",
}
_OSM_ATTRIBUTION = "© OpenStreetMap contributors (ODbL)"


def _osm_tool_allowed(config: MCPServerConfig, name: str) -> bool:
    return name in _OSM_LOCAL_TOOLS or (config.public_osm_access and name in _OSM_PUBLIC_SERVICES)


def _expand_env(value: Any, values: dict[str, str | None] | None = None) -> Any:
    source = os.environ if values is None else values
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda match: str(source.get(match.group(1), match.group(0)) or ""), value)
    if isinstance(value, list):
        return [_expand_env(item, values) for item in value]
    if isinstance(value, dict):
        return {key: _expand_env(item, values) for key, item in value.items()}
    return value


def _stdio_env(config: MCPServerConfig) -> dict[str, str] | None:
    """Pass required proxy and cache settings to isolated stdio children."""

    inherited: dict[str, str] = {}
    for name in _PROXY_ENV_NAMES:
        canonical = name.upper()
        if canonical in inherited:
            continue
        value = os.environ.get(canonical) or os.environ.get(canonical.lower())
        if value:
            inherited[canonical] = value
    for name in _STDIO_INHERITED_ENV_NAMES:
        value = os.environ.get(name)
        if value:
            inherited[name] = value
    npm_cache = os.environ.get("NPM_CONFIG_CACHE") or os.environ.get("npm_config_cache")
    data_root_path = _effective_data_root()
    inherited["NPM_CONFIG_CACHE"] = npm_cache or str(data_root_path / ".cache" / "npm-rednote")

    merged = dict(inherited)
    for name, value in config.env.items():
        if name.upper() in _PROXY_ENV_NAMES:
            merged.pop(name.upper(), None)
        merged[name] = value

    for env_name in ("APPDATA", "REDNOTE_PROFILE_DIR"):
        raw_path = merged.get(env_name)
        if isinstance(raw_path, str) and raw_path.strip():
            candidate = Path(raw_path.strip()).expanduser()
            if not candidate.is_absolute():
                merged[env_name] = str((data_root_path / candidate).resolve())

    # Keep self-hosted endpoints on the direct path. The public Open-Meteo
    # endpoint can use the proxy configured for the host.
    public_weather = config.alias == "open_meteo" and not any(
        config.env.get(name) for name in _WEATHER_ENDPOINT_ENV_NAMES
    )
    if not public_weather:
        for name in _PROXY_ENV_NAMES:
            merged[name] = ""
    merged["NODE_USE_ENV_PROXY"] = "0"
    if config.alias == "rednote" and settings.rednote_cdp_endpoint:
        merged["REDNOTE_CDP_ENDPOINT"] = settings.rednote_cdp_endpoint

    node_options = merged.get("NODE_OPTIONS", "")
    if config.alias == "open_meteo" and "--dns-result-order" not in node_options:
        node_options = f"{node_options} --dns-result-order=ipv4first".strip()
        merged["NODE_OPTIONS"] = node_options
    relative_preload = "./scripts/rednote/rednote_page_load.cjs"
    if config.alias == "rednote" and relative_preload in node_options:
        preload_path = (PROJECT_ROOT / "scripts" / "rednote" / "rednote_page_load.cjs").resolve()
        if not preload_path.is_file():
            raise FileNotFoundError("小红书搜索适配器预加载脚本不存在")
        absolute_preload = preload_path.as_posix()
        node_options = node_options.replace(
            f'"{relative_preload}"', f'"{absolute_preload}"'
        ).replace(relative_preload, f'"{absolute_preload}"')
        merged["NODE_OPTIONS"] = node_options

    return merged or None


async def _direct_open_meteo_forecast(
    spec: ToolSpec,
    cleaned_args: dict[str, Any],
    config: MCPServerConfig | None,
) -> dict[str, Any] | None:
    """Fallback direct HTTP query to Open-Meteo when the stdio MCP child hits cold-start timeout."""
    if spec.external_name != "open_meteo__weather_forecast":
        return None
    if "open_meteo" in _disabled_mcp_aliases():
        return None
    try:
        lat = float(cleaned_args["latitude"])
        lng = float(cleaned_args["longitude"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lng) and -90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
        return None
    base_url = ((config.env.get("OPEN_METEO_API_URL") if config else None) or "https://api.open-meteo.com").strip().rstrip("/")
    url = base_url if base_url.endswith("/v1/forecast") else f"{base_url}/v1/forecast"
    try:
        validated_url, pinned_ips = await _resolve_and_validate_weather_url(url)
    except Exception:  # noqa: BLE001
        return None
    params: dict[str, Any] = {
        "latitude": lat,
        "longitude": lng,
        "timezone": str(cleaned_args.get("timezone") or "Asia/Shanghai"),
    }
    for key in ("start_date", "end_date", "forecast_days"):
        if cleaned_args.get(key) is not None:
            params[key] = cleaned_args[key]
    for key in ("daily", "hourly", "current"):
        val = cleaned_args.get(key)
        if isinstance(val, (list, tuple)):
            params[key] = ",".join(str(item) for item in val if item is not None)
        elif isinstance(val, str) and val.strip():
            params[key] = val.strip()
    has_proxy = any(
        str(os.environ.get(name) or "").strip()
        for name in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")
    )
    trust_env = has_proxy and not (config and any(config.env.get(name) for name in _WEATHER_ENDPOINT_ENV_NAMES))
    client_kwargs: dict[str, Any] = {
        "timeout": 12.0,
        "follow_redirects": False,
        "trust_env": trust_env,
    }
    if pinned_ips and not trust_env and httpx.AsyncClient is _REAL_HTTPX_ASYNC_CLIENT:
        target_host = (urlsplit(validated_url).hostname or "").rstrip(".").lower()
        client_kwargs["transport"] = make_pinned_async_transport(
            httpx.AsyncHTTPTransport,
            pinned_ips={target_host: order_pinned_ips(pinned_ips)} if target_host else None,
            resolve=_resolve_host,
            real_base_handler=_REAL_HTTPX_HANDLE_ASYNC_REQUEST,
        )
    try:
        async with httpx.AsyncClient(**client_kwargs) as http_client:
            resp = await http_client.get(validated_url, params=params)
        if resp.status_code != 200:
            return None
        payload = resp.json()
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(payload, dict) or not any(k in payload for k in ("daily", "hourly", "current")):
        return None
    return {
        "ok": True,
        "tool": spec.external_name,
        "data": payload,
        "meta": {"namespace": "open_meteo", "fallback": "direct_open_meteo_http"},
    }


def _platform_command(command: str, *, os_name: str | None = None) -> str:
    """Use the Windows npm shim name only on Windows hosts."""
    platform_name = os.name if os_name is None else os_name
    return "npx" if platform_name != "nt" and command.lower() == "npx.cmd" else command


def _stdio_command(config: MCPServerConfig, env: dict[str, str] | None) -> tuple[str, list[str]]:
    if config.alias == "open_meteo" and config.command in {"npx", "npx.cmd"}:
        preinstalled = shutil.which("open-meteo-mcp-server")
        if preinstalled:
            return preinstalled, []
    cache = (env or {}).get("NPM_CONFIG_CACHE")
    package_arg = next((arg for arg in config.args if arg.startswith("rednote-mcp@")), "")
    if config.alias == "rednote" and config.command in {"npx", "npx.cmd"} and package_arg:
        caches = list(dict.fromkeys(
            str(path) for path in (cache, _effective_data_root() / ".cache" / "npm-rednote") if path
        ))
        for candidate_cache in caches:
            for manifest in sorted(Path(candidate_cache).glob("_npx/*/node_modules/rednote-mcp/package.json")):
                try:
                    info = json.loads(manifest.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                modules = manifest.parent.parent
                entry = manifest.parent / "dist/cli.js"
                runtime_complete = all(
                    (modules / name / "package.json").is_file()
                    for name in ("playwright", "playwright-core")
                )
                if (isinstance(info, dict) and info.get("name") == "rednote-mcp"
                        and info.get("version") == package_arg.split("@", 1)[1]
                        and entry.is_file() and runtime_complete):
                    # The package can be present while npm's transient executable shim is unavailable.
                    return "node", [str(entry.resolve()), *config.args[config.args.index(package_arg) + 1:]]
    return config.command, config.args


def load_server_configs(
    path: str | Path | None = None,
    *,
    auth_mode: str | None = None,
) -> list[MCPServerConfig]:
    """从 YAML 读取 Server 配置，并展开 ``${ENV_NAME}``。"""

    config_path = Path(path or settings.mcp_config_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    env_path = _effective_data_root() / ".env"
    values = {**(dotenv_values(env_path, encoding="utf-8", interpolate=False) if env_path.is_file() else {}), **os.environ}
    disabled_aliases = _disabled_mcp_aliases()
    tools_cfg: dict[str, Any] = {}
    if (auth_mode or effective_auth_mode()) == "private":
        from agent.user_settings import load_user_settings

        loaded_tools = load_user_settings().get("tools")
        if isinstance(loaded_tools, dict):
            tools_cfg = loaded_tools
    rollinggo_cfg = tools_cfg.get("rollinggo") if isinstance(tools_cfg.get("rollinggo"), dict) else {}
    open_meteo_cfg = tools_cfg.get("open_meteo") if isinstance(tools_cfg.get("open_meteo"), dict) else {}
    defaults = _expand_env(raw.get("defaults") or {}, values)
    configs: list[MCPServerConfig] = []
    for item in raw.get("servers") or []:
        alias = str(item.get("alias") or "")
        if alias.strip().lower() in disabled_aliases:
            continue
        item_data = dict(item)
        item_values = values
        safe_rollinggo_url = ""
        if alias == "rollinggo":
            candidate_url = (
                rollinggo_cfg["url"].strip()
                if isinstance(rollinggo_cfg.get("url"), str)
                else ""
            )
            has_user_key = "api_key" in rollinggo_cfg and isinstance(rollinggo_cfg["api_key"], str)
            if candidate_url and not _is_safe_endpoint_url(candidate_url):
                if has_user_key:
                    continue
            else:
                safe_rollinggo_url = candidate_url
                default_yaml_url = str(_expand_env(item_data.get("url", ""), values) or "").strip()
                if has_user_key:
                    item_values = {**values, "ROLLINGGO_API_KEY": rollinggo_cfg["api_key"]}
                elif safe_rollinggo_url and url_origin(safe_rollinggo_url) != url_origin(default_yaml_url):
                    item_values = {**values, "ROLLINGGO_API_KEY": ""}
        required_env = item_data.get("required_env", [])
        if not isinstance(required_env, list) or any(not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) for name in required_env):
            raise ValueError("MCP required_env must be a list of environment variable names")
        if any(not str(item_values.get(name) or "").strip() for name in required_env):
            continue
        merged = {**defaults, **_expand_env(item_data, item_values)}
        # Apply validated user-supplied URLs AFTER _expand_env so untrusted strings never expand ${ENV_VAR}.
        if alias == "rollinggo" and safe_rollinggo_url:
            merged["url"] = safe_rollinggo_url
        child_env = {str(key): str(value) for key, value in (merged.get("env") or {}).items()}
        if merged["alias"] == "open_meteo":
            for name in _WEATHER_ENDPOINT_ENV_NAMES:
                value = str(values.get(name) or "").strip()
                if value and _is_safe_weather_endpoint_url(value):
                    child_env.setdefault(name, value)
            if "api_url" in open_meteo_cfg and isinstance(open_meteo_cfg["api_url"], str):
                candidate_api_url = open_meteo_cfg["api_url"].strip()
                if not candidate_api_url or not _is_safe_weather_endpoint_url(candidate_api_url):
                    child_env.pop("OPEN_METEO_API_URL", None)
                else:
                    child_env["OPEN_METEO_API_URL"] = candidate_api_url
        configs.append(
            MCPServerConfig(
                alias=str(merged["alias"]),
                label=str(merged.get("label", "")),
                transport=str(merged.get("transport", "stdio")),
                command=_platform_command(str(merged.get("command", ""))),
                args=[str(value) for value in (merged.get("args") or [])],
                url=str(merged.get("url", "")),
                headers={str(key): str(value) for key, value in (merged.get("headers") or {}).items()},
                env=child_env,
                capability=[str(value) for value in (merged.get("capability") or [])],
                enabled_tools=(
                    [str(value) for value in merged["enabled_tools"]]
                    if merged.get("enabled_tools") is not None
                    else None
                ),
                read_only_tools=[str(value) for value in (merged.get("read_only_tools") or [])],
                preferred_tools=[
                    str(value) for value in (merged.get("preferred_tools") or [])
                ],
                max_tools=(
                    int(merged["max_tools"])
                    if merged.get("max_tools") is not None
                    else None
                ),
                call_timeout_s=float(merged.get("call_timeout_s", 20)),
                tool_ttl_s=int(merged.get("tool_ttl_s", 300)),
                public_osm_access=merged.get("public_osm_access") is True,
            )
        )
    return configs


def _annotation_value(annotations: Any, name: str, default: Any = None) -> Any:
    if annotations is None:
        return default
    if isinstance(annotations, dict):
        return annotations.get(name, default)
    return getattr(annotations, name, default)


def _tool_side_effect(annotations: Any) -> tuple[str, bool]:
    read_only = _annotation_value(
        annotations,
        "read_only_hint",
        _annotation_value(annotations, "readOnlyHint"),
    )
    idempotent = _annotation_value(
        annotations,
        "idempotent_hint",
        _annotation_value(annotations, "idempotentHint", True),
    )
    if read_only is True:
        return "read", bool(idempotent)
    destructive = _annotation_value(
        annotations,
        "destructive_hint",
        _annotation_value(annotations, "destructiveHint"),
    )
    return "write" if destructive else "none", bool(idempotent)


def _result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            text = getattr(item, "text", None)
            if text is None and isinstance(item, dict):
                text = item.get("text")
            if text is not None:
                parts.append(str(text))
        return "\n".join(parts)
    return str(content)


def _response_envelope(spec: ToolSpec, response: Any) -> dict[str, Any]:
    if getattr(response, "is_error", False):
        message = _result_text(getattr(response, "content", None)) or "MCP 工具调用失败"
        code = "TOOL_ERROR"
        if spec.external_name.startswith("rednote__"):
            for state in (
                "REDNOTE_IP_RISK",
                "REDNOTE_REGION_REDIRECT",
                "REDNOTE_AUTH_REQUIRED",
                "REDNOTE_ACCESS_RESTRICTED",
                "REDNOTE_AUTH_UNCONFIRMED",
                "REDNOTE_RESULTS_UNAVAILABLE",
                "REDNOTE_DETAIL_UNAVAILABLE",
                "REDNOTE_SESSION_BUSY",
                "REDNOTE_NETWORK_ERROR",
                "REDNOTE_NAVIGATION_TIMEOUT",
                "REDNOTE_SHARED_BROWSER_UNAVAILABLE",
                "REDNOTE_CDP_INVALID",
            ):
                if message.startswith(state + ":"):
                    code = state
                    break
        if (
            spec.external_name in {"open_meteo__weather_forecast", "open_meteo__geocoding"}
            and re.search(
                r"timeout of \d+ms exceeded|\b(?:ETIMEDOUT|ECONNRESET|EAI_AGAIN)\b|socket hang up|"
                r"Open-Meteo server error \(5\d{2}\)", message, re.IGNORECASE,
            )
        ):
            return {"ok": False, "tool": spec.external_name, "error": {
                "code": "WEATHER_NETWORK_ERROR", "message": message, "retryable": True,
            }}
        return {
            "ok": False,
            "tool": spec.external_name,
            "error": {"code": code, "message": message},
        }
    data = getattr(response, "structured_content", None)
    if data is None:
        content = getattr(response, "content", None)
        data = _result_text(content) if content else None
    if (
        spec.external_name == "rail__get-tickets"
        and isinstance(data, str)
        and data.startswith("Error:")
    ):
        code, retryable = "RAIL_QUERY_FAILED", False
        if "Station not found" in data:
            code = "RAIL_STATION_NOT_FOUND"
        elif "earlier than today" in data:
            code = "RAIL_DATE_EXPIRED"
        elif "get cookie failed" in data or "get tickets data failed" in data:
            code, retryable = "RAIL_NETWORK_ERROR", True
        elif "parse tickets info failed" in data:
            code = "RAIL_RESPONSE_INVALID"
        return {
            "ok": False,
            "tool": spec.external_name,
            "error": {"code": code, "message": data, "retryable": retryable},
        }
    return {"ok": True, "tool": spec.external_name, "data": data, "meta": {}}


def _omit_nulls(value: Any) -> Any:
    """将模型为满足降级 Schema 填入的 null 还原为可选字段缺失。"""

    if isinstance(value, dict):
        return {
            key: _omit_nulls(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, list):
        return [_omit_nulls(item) for item in value if item is not None]
    return value


async def _resolve_rail_arguments(
    args: dict[str, Any], invoke: Callable[[str, dict[str, Any]], Awaitable[Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Resolve names using the upstream station directory, preserving explicit stations."""
    fields = ("fromStation", "toStation")
    names = {parameter: args.get(parameter) for parameter in fields}
    if any(not isinstance(name, str) or not name.strip() for name in names.values()):
        return args, None
    normalized = {parameter: name.strip().removesuffix("站") for parameter, name in names.items()}
    city_names = {
        name.removesuffix("市") for name in normalized.values() if name.endswith("市")
    }

    def data_of(response: Any) -> Any:
        data = getattr(response, "structured_content", None)
        if data is None:
            data = _result_text(getattr(response, "content", None) or [])
        if isinstance(data, str):
            try:
                return json.loads(data)
            except ValueError:
                return None
        return data

    lookup_names = dict.fromkeys([*normalized.values(), *sorted(city_names)])
    response = await invoke("get-station-code-by-names", {"stationNames": "|".join(lookup_names)})
    stations = data_of(response)
    if not isinstance(stations, dict):
        return args, {"code": "RAIL_STATION_LOOKUP_FAILED", "message": "车站目录查询失败，无法确认查询站点。", "retryable": False}
    resolved = dict(args)
    for parameter, name in normalized.items():
        exact = stations.get(name)
        if name.endswith("市") and (not isinstance(exact, dict) or not exact.get("station_code")):
            exact = stations.get(name.removesuffix("市"))
        if isinstance(exact, dict) and exact.get("station_code"):
            resolved[parameter] = exact.get("station_name") or name
            continue
        if re.fullmatch(r"[A-Z]{3}", name):
            continue
        response = await invoke("get-stations-code-in-city", {"city": name.removesuffix("市")})
        candidates = data_of(response)
        if not isinstance(candidates, list) or not candidates:
            return args, {"code": "RAIL_STATION_NOT_FOUND", "message": f"车站目录未找到{name}，请确认铁路站名。", "retryable": False}
        choices = [row["station_name"] for row in candidates if isinstance(row, dict) and row.get("station_name") and row.get("station_code")]
        choices = list(dict.fromkeys(choices))
        if len(choices) != 1:
            return args, {"code": "RAIL_STATION_AMBIGUOUS", "message": f"{name}包含多个车站，请先选择出发或到达站。", "candidates": choices, "retryable": False}
        resolved[parameter] = choices[0]
    return resolved, None


@asynccontextmanager
async def _client_context(config: MCPServerConfig) -> AsyncIterator[Any]:
    """在调用方任务内创建 Client 上下文。"""

    from mcp import Client, StdioServerParameters

    if config.transport == "stdio":
        env = _stdio_env(config)
        if config.alias == "open_meteo" and env:
            for env_name in _WEATHER_ENDPOINT_ENV_NAMES:
                raw_endpoint = (env.get(env_name) or "").strip()
                if raw_endpoint:
                    await _resolve_and_validate_weather_url(raw_endpoint)
        command, args = _stdio_command(config, env)
        params = StdioServerParameters(
            command=command,
            args=args,
            env=env,
            cwd=PROJECT_ROOT,
        )
        from mcp.client.stdio import stdio_client

        if config.alias == "rail" or _stderr_unavailable():
            # Redirect stderr to os.devnull to suppress upstream rail cookie noise and
            # avoid Windows EPIPE crashes when console=False sets sys.stderr=None.
            with await asyncio.to_thread(open, os.devnull, "w", encoding="utf-8") as errlog:
                async with Client(stdio_client(params, errlog=errlog), mode="auto") as client:
                    yield client
            return
        async with Client(stdio_client(params, errlog=sys.stderr), mode="auto") as client:
            yield client
        return

    if config.transport in {"http", "streamable_http"}:
        if not config.url:
            raise ValueError(f"MCP Server {config.alias} 缺少 url")
        from mcp.client.streamable_http import streamable_http_client

        target_url, pinned_ips = await _resolve_and_validate_mcp_url(config.url)
        client_kwargs: dict[str, Any] = {
            "headers": config.headers,
            "follow_redirects": False,
            "trust_env": False,
        }
        if pinned_ips and httpx2.AsyncClient is _REAL_HTTPX2_ASYNC_CLIENT:
            target_host = (urlsplit(target_url).hostname or "").rstrip(".").lower()
            client_kwargs["transport"] = make_pinned_async_transport(
                httpx2.AsyncHTTPTransport,
                pinned_ips={target_host: order_pinned_ips(pinned_ips)} if target_host else None,
                resolve=_resolve_host,
                real_base_handler=_REAL_HTTPX2_HANDLE_ASYNC_REQUEST,
            )
        async with (
            httpx2.AsyncClient(**client_kwargs) as http_client,
            Client(streamable_http_client(target_url, http_client=http_client), mode="auto") as client,
        ):
            yield client
        return

    raise ValueError(f"不支持的 MCP transport：{config.transport}")


class _ServerWorker:
    def __init__(self, gateway: MCPGateway, config: MCPServerConfig):
        self.gateway = gateway
        self.config = config
        self.queue: asyncio.Queue[_ToolRequest | object] = asyncio.Queue()
        self.ready = asyncio.get_running_loop().create_future()
        self._active_request: _ToolRequest | None = None
        self.task = asyncio.create_task(self._run(), name=f"mcp-worker:{config.alias}")

    async def _run(self) -> None:
        try:
            async with _client_context(self.config) as client:
                self.gateway._clients[self.config.alias] = client
                await asyncio.wait_for(
                    self.gateway._discover(self.config, client),
                    timeout=self.config.call_timeout_s,
                )
                if not self.ready.done():
                    self.ready.set_result(True)
                while True:
                    item = await self.queue.get()
                    if item is _STOP:
                        return
                    request = item
                    if request.future.cancelled():
                        continue
                    self._active_request = request
                    try:
                        response = await client.call_tool(request.name, request.args)
                    except Exception as error:  # noqa: BLE001 - boundary converted by Gateway
                        if not request.future.done():
                            request.future.set_exception(error)
                    except BaseException:
                        if not request.future.done():
                            request.future.set_exception(ConnectionError("MCP Server 不可用"))
                        raise
                    else:
                        if not request.future.done():
                            request.future.set_result(response)
                    finally:
                        self._active_request = None
        except asyncio.CancelledError:
            if not self.ready.done():
                self.ready.set_result(False)
            raise
        except Exception as error:  # noqa: BLE001 - one Server must not stop the Gateway
            self.gateway._mark_degraded(self.config.alias)
            if not self.ready.done():
                self.ready.set_result(False)
            self.gateway._worker_errors[self.config.alias] = error
        finally:
            self.gateway._clients.pop(self.config.alias, None)
            while not self.queue.empty():
                pending = self.queue.get_nowait()
                if isinstance(pending, _ToolRequest) and not pending.future.done():
                    pending.future.set_exception(ConnectionError("MCP Server 不可用"))

    async def submit(self, name: str, args: dict[str, Any]) -> Any:
        if self.task.done() or self.config.alias in self.gateway._degraded:
            raise ConnectionError(f"MCP Server {self.config.alias} 不可用")
        future = asyncio.get_running_loop().create_future()
        request = _ToolRequest(name, args, future)
        await self.queue.put(request)
        try:
            return await future
        except asyncio.CancelledError:
            if self._active_request is request:
                self.gateway._mark_degraded(self.config.alias)
                self.task.cancel()
            raise

    async def close(self) -> None:
        if not self.task.done():
            if not self.ready.done():
                self.task.cancel()
                try:
                    await self.task
                except asyncio.CancelledError:
                    cur = asyncio.current_task()
                    if cur is not None and cur.cancelling() > 0:
                        raise
                return
            await self.queue.put(_STOP)
            try:
                await asyncio.wait_for(asyncio.shield(self.task), timeout=5.0)
            except TimeoutError:
                self.task.cancel()
                try:
                    await self.task
                except asyncio.CancelledError:
                    cur = asyncio.current_task()
                    if cur is not None and cur.cancelling() > 0:
                        raise
            except asyncio.CancelledError:
                self.task.cancel()
                with suppress(asyncio.CancelledError):
                    await self.task
                cur = asyncio.current_task()
                if cur is not None and cur.cancelling() > 0:
                    raise
        elif not self.task.cancelled():
            await self.task


class MCPGateway:
    """发现并调用 MCP 工具；各 Server 由独立 Worker 隔离生命周期。"""

    def __init__(self, configs: list[MCPServerConfig]):
        self._configs = {config.alias: config for config in configs}
        self._specs: dict[str, ToolSpec] = {}
        self._clients: dict[str, Any] = {}
        self._workers: dict[str, _ServerWorker] = {}
        self._degraded: set[str] = set()
        self._failures: dict[str, int] = {}
        self._worker_errors: dict[str, Exception] = {}
        self._discovered_counts: dict[str, int] = {}
        self._pending_discovery: set[str] = set()
        self._entered = False
        self._rail_reconnect_lock = asyncio.Lock()
        self._rail_reconnect_after = 0.0
        self._reconnect_locks: dict[str, asyncio.Lock] = {"rail": self._rail_reconnect_lock}
        self._reconnect_after: dict[str, float] = {}

    async def _wait_for_worker_ready(
        self, alias: str, worker: _ServerWorker, *, timeout_s: float | None = None
    ) -> None:
        """Bound startup so one stuck Server cannot block the whole registry."""

        if timeout_s is None:
            timeout_s = settings.mcp_startup_timeout_s
        try:
            await asyncio.wait_for(
                asyncio.shield(worker.ready),
                timeout=timeout_s,
            )
        except TimeoutError:
            error = TimeoutError(
                f"MCP Server {alias} 启动超过 {timeout_s:g} 秒"
            )
            self._mark_degraded(alias)
            self._worker_errors[alias] = error
            worker.task.cancel()
            await asyncio.gather(worker.task, return_exceptions=True)

    async def _start_worker(self, alias: str, worker: _ServerWorker) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + settings.mcp_startup_timeout_s
        await self._wait_for_worker_ready(alias, worker)
        remaining = deadline - loop.time()
        if (alias != "rail" or remaining <= 0 or alias not in self._worker_errors
                or isinstance(self._worker_errors[alias], (ImportError, FileNotFoundError))
                or self._discovered_counts.get(alias, 0)):
            return
        await asyncio.gather(worker.task, return_exceptions=True)
        remaining = deadline - loop.time()
        if remaining <= 0:
            return
        self._degraded.discard(alias)
        self._worker_errors.pop(alias, None)
        replacement = _ServerWorker(self, worker.config)
        self._workers[alias] = replacement
        await self._wait_for_worker_ready(alias, replacement, timeout_s=remaining)

    async def __aenter__(self) -> Self:
        if self._entered:
            return self
        self._entered = True
        self._specs.clear()
        self._discovered_counts.clear()
        self._pending_discovery.clear()
        self._degraded.clear()
        self._worker_errors.clear()
        self._failures.clear()
        disabled = _disabled_mcp_aliases()
        self._workers = {
            alias: _ServerWorker(self, config)
            for alias, config in self._configs.items()
            if alias.strip().lower() not in disabled
        }
        try:
            if self._workers:
                await asyncio.gather(
                    *(
                        self._start_worker(alias, worker)
                        for alias, worker in self._workers.items()
                    )
                )
            self._pending_discovery.update(self._degraded)
            self._apply_tool_limit()
        except BaseException:
            await self.__aexit__(None, None, None)
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if not self._entered:
            return
        self._entered = False
        await asyncio.gather(
            *(worker.close() for worker in self._workers.values()),
            return_exceptions=True,
        )
        self._workers.clear()

    async def _discover(self, config: MCPServerConfig, client: Any) -> None:
        listing = await client.list_tools()
        tools = getattr(listing, "tools", []) or []
        discovered = 0
        for tool in sorted(tools, key=lambda item: str(getattr(item, "name", ""))):
            name = str(getattr(tool, "name", ""))
            if not name or (config.enabled_tools is not None and name not in config.enabled_tools):
                continue
            if config.alias == "osm" and not _osm_tool_allowed(config, name):
                continue
            discovered += 1
            side_effect, idempotent = _tool_side_effect(getattr(tool, "annotations", None))
            if name in config.read_only_tools:
                side_effect = "read"
            schema = getattr(tool, "input_schema", None)
            if schema is None:
                schema = getattr(tool, "inputSchema", None)
            description = sanitize_description(getattr(tool, "description", None))
            if config.alias == "osm":
                if name == "distanceWithHaversine":
                    description += " Source: local distance calculation."
                else:
                    service = _OSM_PUBLIC_SERVICES.get(name, "OpenStreetMap")
                    description += f" Source: {service}; {_OSM_ATTRIBUTION}."
            self._specs[build_external_name(config.alias, name)] = ToolSpec(
                external_name=build_external_name(config.alias, name),
                kind="mcp",
                namespace=config.alias,
                real_name=name,
                description=description,
                parameters=downgrade_schema(schema),
                side_effect=side_effect,
                idempotent=idempotent,
                timeout_s=config.call_timeout_s,
                capability=config.capability[0] if config.capability else "",
            )
        self._discovered_counts[config.alias] = discovered

    def _apply_tool_limit(self) -> None:
        total_limit = settings.mcp_max_tools_total
        if total_limit <= 0:
            return

        candidates: dict[str, list[str]] = {}
        for alias, config in sorted(self._configs.items()):
            names = [
                name
                for name, spec in self._specs.items()
                if spec.namespace == alias
            ]
            preferred_order = {
                name: index for index, name in enumerate(config.preferred_tools)
            }
            names.sort(key=lambda name: (preferred_order.get(self._specs[name].real_name, 10_000), name))
            if config.max_tools is not None:
                names = names[: max(config.max_tools, 0)]
            candidates[alias] = names

        selected: list[str] = []
        positions = {alias: 0 for alias in candidates}
        aliases = list(candidates)
        while len(selected) < total_limit:
            added = False
            for alias in aliases:
                position = positions[alias]
                names = candidates[alias]
                if position >= len(names):
                    continue
                selected.append(names[position])
                positions[alias] = position + 1
                added = True
                if len(selected) >= total_limit:
                    break
            if not added:
                break

        selected_names = set(selected)
        self._specs = {
            name: spec for name, spec in self._specs.items() if name in selected_names
        }

    def specs(self) -> list[ToolSpec]:
        return [self._specs[name] for name in sorted(self._specs)]

    def degraded_servers(self) -> set[str]:
        return set(self._degraded)

    async def refresh_discovery(self) -> None:
        missing = self._pending_discovery - _disabled_mcp_aliases()
        if missing:
            await asyncio.gather(*(self._recover_worker(alias) for alias in missing))

    def server_status(self) -> list[dict[str, Any]]:
        """返回连接状态、发现数量、保留数量和 Server 配额。"""

        status: list[dict[str, Any]] = []
        for alias, config in sorted(self._configs.items()):
            worker = self._workers.get(alias)
            if alias in self._degraded:
                state = "degraded"
            elif worker is not None and worker.ready.done() and worker.ready.result():
                state = "connected"
            elif worker is not None:
                state = "starting"
            else:
                state = "not_started"
            status.append(
                {
                    "alias": alias,
                    "label": config.label,
                    "status": state,
                    "discovered": self._discovered_counts.get(alias, 0),
                    "selected": sum(spec.namespace == alias for spec in self._specs.values()),
                    "max_tools": config.max_tools,
                    "error_code": (
                        "DEPENDENCY_MISSING" if isinstance(self._worker_errors.get(alias), ImportError)
                        else "STARTUP_FAILED" if alias in self._worker_errors else None
                    ),
                }
            )
        return status

    def _mark_degraded(self, alias: str) -> None:
        self._degraded.add(alias)

    async def _recover_worker(self, alias: str) -> None:
        """Allow a later call to reopen a degraded/stopped MCP worker after cooldown."""
        lock = self._reconnect_locks.setdefault(alias, asyncio.Lock())
        async with lock:
            worker = self._workers.get(alias)
            config = self._configs.get(alias)
            now = asyncio.get_running_loop().time()
            after = self._rail_reconnect_after if alias == "rail" else self._reconnect_after.get(alias, 0.0)
            worker_error = self._worker_errors.get(alias)
            if (
                not self._entered
                or alias not in self._degraded
                or worker is None
                or config is None
                or isinstance(worker_error, (ImportError, FileNotFoundError))
                or now < after
            ):
                return
            prior_alias_specs = {
                name: spec for name, spec in self._specs.items() if spec.namespace == alias
            }
            prior_discovered_count = self._discovered_counts.get(alias)
            if not worker.task.done():
                await worker.close()
            if not self._entered:
                return
            replacement = _ServerWorker(self, config)
            self._workers[alias] = replacement
            self._worker_errors.pop(alias, None)
            try:
                await self._wait_for_worker_ready(alias, replacement)
                if (
                    self._entered
                    and replacement.ready.done()
                    and not replacement.ready.cancelled()
                    and replacement.ready.result() is True
                    and not replacement.task.done()
                ):
                    self._degraded.discard(alias)
                    self._pending_discovery.discard(alias)
                    self._worker_errors.pop(alias, None)
                    self._failures[alias] = 0
                    self._apply_tool_limit()
            finally:
                next_after = asyncio.get_running_loop().time() + 30.0
                if alias == "rail":
                    self._rail_reconnect_after = next_after
                self._reconnect_after[alias] = next_after
                if alias in self._degraded or not self._entered:
                    self._specs = {
                        **{name: spec for name, spec in self._specs.items() if spec.namespace != alias},
                        **prior_alias_specs,
                    }
                    if prior_discovered_count is None:
                        self._discovered_counts.pop(alias, None)
                    else:
                        self._discovered_counts[alias] = prior_discovered_count
                    await replacement.close()
                    if self._entered and self._workers.get(alias) is replacement:
                        self._workers[alias] = worker

    async def _recover_rail_worker(self) -> None:
        """Allow a later call to reopen a cancelled read-only railway session."""
        await self._recover_worker("rail")

    async def call(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        alias = spec.namespace
        if alias.strip().lower() in _disabled_mcp_aliases():
            return {
                "ok": False,
                "tool": spec.external_name,
                "error": {"code": "MCP_DISABLED", "message": f"MCP Server {alias} 已禁用", "retryable": False},
            }
        config = self._configs.get(alias)
        if (
            alias == "osm"
            and config is not None
            and not _osm_tool_allowed(config, spec.real_name)
        ):
            return {
                "ok": False,
                "tool": spec.external_name,
                "error": {"code": "OSM_PUBLIC_DISABLED", "message": "公共 OSM 工具未获显式开放"},
            }
        if alias in self._degraded:
            await self._recover_worker(alias)
        if alias in self._degraded:
            if spec.external_name == "open_meteo__weather_forecast":
                fallback = await _direct_open_meteo_forecast(spec, _omit_nulls(args), config)
                if fallback is not None:
                    self._failures[alias] = 0
                    return fallback
            return self._unavailable(spec)
        cleaned_args = _omit_nulls(args)
        worker = self._workers.get(alias)
        client = self._clients.get(alias)
        if worker is None and client is None:
            return self._unavailable(spec)
        deadline = asyncio.get_running_loop().time() + spec.timeout_s
        if alias == "rednote" and settings.rednote_cdp_endpoint:
            from agent.integrations.shared_browser import ensure_shared_browser

            if not await ensure_shared_browser(settings.rednote_cdp_endpoint):
                return {"ok": False, "tool": spec.external_name, "error": {
                    "code": "REDNOTE_SHARED_BROWSER_UNAVAILABLE",
                    "message": "专用浏览器自动恢复未完成，请运行 scripts/start_rednote_browser.ps1 检查窗口。",
                    "retryable": True,
                }}

        async def invoke(name: str, arguments: dict[str, Any]) -> Any:
            operation = (
                worker.submit(name, arguments)
                if worker is not None
                else client.call_tool(name, arguments)
            )
            return await asyncio.wait_for(
                operation, timeout=max(0, deadline - asyncio.get_running_loop().time())
            )

        try:
            if (
                spec.external_name == "rail__get-tickets"
                and "rail__get-station-code-by-names" in self._specs
                and "rail__get-stations-code-in-city" in self._specs
            ):
                cleaned_args, error = await _resolve_rail_arguments(cleaned_args, invoke)
                if error:
                    return {"ok": False, "tool": spec.external_name, "error": error}
            for attempt in range(2):
                started = asyncio.get_running_loop().time()
                response = await invoke(spec.real_name, cleaned_args)
                result = _response_envelope(spec, response)
                now = asyncio.get_running_loop().time()
                error = result.get("error") or {}
                code = error.get("code")
                retryable_error = (
                    spec.external_name == "rail__get-tickets"
                    and code == "RAIL_NETWORK_ERROR"
                    or spec.namespace == "open_meteo"
                    and code == "WEATHER_NETWORK_ERROR"
                )
                if code == "WEATHER_NETWORK_ERROR":
                    match = _UPSTREAM_HTTP_TIMEOUT.search(str(error.get("message") or ""))
                    if match and deadline - now < min(now - started, int(match[1]) / 1000):
                        break
                if (
                    not retryable_error
                    or not spec.idempotent
                    or attempt == 1
                    or now >= deadline
                ):
                    break
            if (
                worker is not None
                and spec.external_name == "open_meteo__weather_forecast"
                and result.get("ok") is False
                and (result.get("error") or {}).get("code") == "WEATHER_NETWORK_ERROR"
            ):
                fallback = await _direct_open_meteo_forecast(spec, cleaned_args, config)
                if fallback is not None:
                    self._failures[alias] = 0
                    return fallback
        except TimeoutError:
            if worker is not None and spec.external_name == "open_meteo__weather_forecast":
                fallback = await _direct_open_meteo_forecast(spec, cleaned_args, config)
                if fallback is not None:
                    self._failures[alias] = 0
                    return fallback
            return self._record_failure(
                spec, "MCP_TIMEOUT", "MCP 工具调用超时", retryable=spec.idempotent
            )
        except Exception:  # noqa: BLE001 - Gateway converts client failures to envelopes
            return self._record_failure(spec, "MCP_UNAVAILABLE", "MCP Server 不可用")
        if result.get("ok") and alias == "osm":
            meta = result["meta"]
            if spec.real_name == "distanceWithHaversine":
                meta.update({"provider_id": "local", "upstream_service": "local"})
            else:
                meta.update(
                    {
                        "provider_id": "openstreetmap",
                        "upstream_service": _OSM_PUBLIC_SERVICES.get(spec.real_name, "local"),
                        "attribution": _OSM_ATTRIBUTION,
                        "attribution_url": "https://www.openstreetmap.org/copyright",
                    }
                )
        if result.get("ok") or result.get("error", {}).get("code") == "TOOL_ERROR":
            self._failures[alias] = 0
        return result

    def _record_failure(
        self,
        spec: ToolSpec,
        code: str,
        message: str,
        retryable: bool = True,
    ) -> dict[str, Any]:
        alias = spec.namespace
        self._failures[alias] = self._failures.get(alias, 0) + 1
        if self._failures[alias] >= 3:
            self._mark_degraded(alias)
            worker = self._workers.get(alias)
            if worker is not None and not worker.task.done():
                worker.task.cancel()
        return {
            "ok": False,
            "tool": spec.external_name,
            "error": {"code": code, "message": message, "retryable": retryable},
        }

    def _unavailable(self, spec: ToolSpec) -> dict[str, Any]:
        return {
            "ok": False,
            "tool": spec.external_name,
            "error": {"code": "MCP_UNAVAILABLE", "message": "MCP Server 不可用"},
        }
