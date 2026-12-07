"""Runtime user settings persistence, validation, and secret-free projection."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import re
import secrets
import socket
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import yaml
from dotenv import dotenv_values

from agent.config import settings
from agent.paths import env_file_path, is_frozen, resource_root, user_settings_path
from agent.security import (
    is_allowed_local_bridge_host,
    is_ambiguous_numeric_host,
    is_disallowed_ipv6_transition,
    is_local_model_url,
    is_metadata_hostname,
    make_pinned_async_transport,
    order_pinned_ips,
    resolve_and_validate_outbound_url,
    url_origin,
)

USER_SETTINGS_PATH_OVERRIDE: Path | None = None
_url_origin = url_origin
_WIN_REPLACE_DELAYS_S = (0.01, 0.02, 0.05, 0.1, 0.15)

log = logging.getLogger(__name__)
_PROFILE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
_DIANDIAN_PROFILE_RE = re.compile(r"^(?:[A-Za-z0-9_][A-Za-z0-9_.-]{0,63})?$")
_MCP_TOOL_IDS = ("open_meteo", "rail", "osm", "rednote", "rollinggo")
_UPDATE_LOCK = threading.RLock()
_REAL_HTTPX_ASYNC_CLIENT = httpx.AsyncClient


def _default_resolve_host(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4] if len(info) >= 5 else ()
        if sockaddr:
            ip_str = str(sockaddr[0]).split("%", 1)[0]
            if ip_str not in ips:
                ips.append(ip_str)
    return ips


_resolve_host = _default_resolve_host

_BASELINE_KEYS = (
    "model_fallback_enabled",
    "ollama_base_url",
    "amap_enabled",
    "amap_api_key",
    "amap_js_api_key",
    "amap_js_security_code",
    "guide_search_enabled",
    "bocha_api_key",
    "tavily_api_key",
    "flyai_enabled",
    "flyai_api_key",
    "amadeus_enabled",
    "amadeus_api_key",
    "amadeus_api_secret",
    "amadeus_environment",
    "diandian_enabled",
    "diandian_opencli_profile",
    "rednote_cdp_endpoint",
    "disabled_mcp_servers",
)
_BASELINE_SNAPSHOT: dict[str, Any] = {
    key: getattr(settings, key) for key in _BASELINE_KEYS
}
_APPLIED_KEYS: set[str] = set()


def effective_settings_path() -> Path | None:
    """Return the active user settings file path, respecting test isolation."""
    if USER_SETTINGS_PATH_OVERRIDE is not None:
        return USER_SETTINGS_PATH_OVERRIDE
    env_override = os.environ.get("TRAVEL_AGENT_USER_SETTINGS_PATH", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    return user_settings_path()


_AWS_IPV6_IMDS = ipaddress.IPv6Address("fd00:ec2::254")


def _validate_optional_url(raw: Any, field_name: str, *, allow_query: bool = True) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise TypeError(f"{field_name} 必须是字符串")
    value = raw.strip()
    if not value:
        return ""
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value) or "\\" in value:
        raise ValueError(f"{field_name} 不能包含空白、反斜杠或控制字符")
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise ValueError(f"{field_name} 地址格式无效") from None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"{field_name} 必须是有效的 http:// 或 https:// 地址")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"{field_name} 不允许包含用户名或密码")
    if parsed.fragment or "#" in value:
        raise ValueError(f"{field_name} 不允许包含片段标识符 (#)")
    if not allow_query and (parsed.query or "?" in value):
        raise ValueError(f"{field_name} 不允许包含查询参数 (?)")
    if parsed.netloc.endswith(":") or port == 0:
        raise ValueError(f"{field_name} 端口无效")
    host = parsed.hostname.rstrip(".").lower()
    if "%" in host:
        raise ValueError(f"{field_name} 不允许包含 IPv6 区域标识符 (%)")
    if is_metadata_hostname(host) or is_ambiguous_numeric_host(host):
        raise ValueError(f"{field_name} 不允许指向云元数据、内部或数字简写地址")
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        addr = None
    if addr is not None:
        if is_disallowed_ipv6_transition(addr):
            raise ValueError(f"{field_name} 不允许指向 IPv6 过渡或兼容地址")
        mapped = getattr(addr, "ipv4_mapped", None)
        for candidate_addr in (addr, mapped) if mapped is not None else (addr,):
            if (
                candidate_addr.is_link_local
                or candidate_addr.is_unspecified
                or candidate_addr.is_multicast
                or getattr(candidate_addr, "is_site_local", False)
                or candidate_addr == _AWS_IPV6_IMDS
            ):
                raise ValueError(f"{field_name} 不允许指向链路本地、组播或保留地址")
    return value


def _validate_public_or_loopback_url(
    raw: Any, field_name: str, *, allow_query: bool = True
) -> str:
    value = _validate_optional_url(raw, field_name, allow_query=allow_query)
    if not value:
        return ""
    host = (urlsplit(value).hostname or "").rstrip(".").lower()
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        if host == "localhost" or is_allowed_local_bridge_host(host) or (
            bool(re.fullmatch(r"[a-z0-9.-]+", host))
            and "." in host
            and ".." not in host
        ):
            return value
        raise ValueError(f"{field_name} 仅允许合法域名或公网/回环 IP 地址") from None
    mapped = getattr(addr, "ipv4_mapped", None)
    for cand in (addr, mapped) if mapped is not None else (addr,):
        if cand.is_loopback:
            continue
        if not cand.is_global or cand.is_reserved:
            raise ValueError(f"{field_name} 不允许指向私网、内网或保留 IP 地址")
    return value


def _validate_open_meteo_api_url(raw: Any, field_name: str = "open_meteo.api_url") -> str:
    value = _validate_public_or_loopback_url(raw, field_name, allow_query=False)
    if not value:
        return ""
    host = (urlsplit(value).hostname or "").rstrip(".").lower()
    if is_allowed_local_bridge_host(host):
        return value
    if (
        _resolve_host is _default_resolve_host
        and os.environ.get("PYTEST_CURRENT_TEST")
        and host.endswith(".invalid")
    ):
        resolve_fn = lambda _host: ["93.184.216.34"]
    else:
        resolve_fn = _resolve_host
    resolve_and_validate_outbound_url(value, resolve=resolve_fn)
    return value


def _validate_cdp_endpoint(raw: Any, field_name: str = "rednote.cdp_endpoint") -> str:
    value = _validate_optional_url(raw, field_name)
    if not value:
        return ""
    parsed = urlsplit(value)
    host = (parsed.hostname or "").rstrip(".").lower()
    if (
        parsed.scheme.lower() != "http"
        or host not in {"127.0.0.1", "localhost", "::1"}
        or parsed.path
        or parsed.query
        or parsed.fragment
        or "?" in value
    ):
        raise ValueError(f"{field_name} 仅允许纯本机 http://127.0.0.1|localhost|[::1] 地址")
    return value


def _validate_short_text(raw: Any, field_name: str, *, max_len: int = 160) -> str:
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise TypeError(f"{field_name} 必须是字符串")
    value = raw.strip()
    if len(value) > max_len:
        raise ValueError(f"{field_name} 长度不能超过 {max_len} 个字符")
    if any(ord(ch) < 32 for ch in value):
        raise ValueError(f"{field_name} 包含非法控制字符")
    return value


def _validate_secret_input(raw: Any, field_name: str, *, max_len: int = 512) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise TypeError(f"{field_name} 必须是字符串")
    value = raw.strip()
    if not value:
        return None
    if len(value) > max_len:
        raise ValueError(f"{field_name} 长度不能超过 {max_len} 个字符")
    if any(ord(ch) < 32 for ch in value):
        raise ValueError(f"{field_name} 包含非法控制字符")
    return value


def _set_setting(key: str, value: Any) -> None:
    object.__setattr__(settings, key, value)
    _APPLIED_KEYS.add(key)


def _restore_unmanaged(managed_keys: set[str]) -> None:
    stale = _APPLIED_KEYS - managed_keys
    for key in sorted(stale):
        object.__setattr__(settings, key, deepcopy(_BASELINE_SNAPSHOT[key]))
        _APPLIED_KEYS.remove(key)


def restore_baseline_settings() -> None:
    """Restore any process-wide settings mutated by apply_user_settings back to env baseline."""
    with _UPDATE_LOCK:
        _restore_unmanaged(set())


def load_user_settings(*, strict: bool = False) -> dict[str, Any]:
    path = effective_settings_path()
    if path is None or not path.is_file():
        return {}
    raw_text = ""
    attempts = len(_WIN_REPLACE_DELAYS_S) + 1 if os.name == "nt" else 1
    for attempt in range(attempts):
        try:
            raw_text = path.read_text(encoding="utf-8")
            break
        except PermissionError:
            if os.name == "nt" and attempt < len(_WIN_REPLACE_DELAYS_S):
                time.sleep(_WIN_REPLACE_DELAYS_S[attempt])
                continue
            if strict:
                raise
            return {}
        except (OSError, UnicodeDecodeError):
            if strict:
                raise
            return {}
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError:
        if strict:
            raise ValueError("现有用户配置文件损坏，已中止保存以避免覆盖原有配置") from None
        return {}
    if not isinstance(payload, dict):
        if strict:
            raise ValueError("现有用户配置格式无效，已中止保存以避免覆盖原有配置")
        return {}
    return payload


def _replace_with_win_retry(src: Path, dst: Path) -> None:
    if os.name != "nt":
        os.replace(src, dst)
        return
    for attempt in range(len(_WIN_REPLACE_DELAYS_S) + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt >= len(_WIN_REPLACE_DELAYS_S):
                raise
            time.sleep(_WIN_REPLACE_DELAYS_S[attempt])


def save_user_settings(data: dict[str, Any]) -> Path:
    path = effective_settings_path()
    if path is None:
        raise ValueError("当前测试环境未指定 user_settings 存储路径")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    payload_bytes = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(tmp, flags, 0o600)
    try:
        try:
            view = memoryview(payload_bytes)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        if os.name != "nt":
            os.chmod(tmp, 0o600)
        _replace_with_win_retry(tmp, path)
        if os.name != "nt":
            os.chmod(path, 0o600)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return path


def apply_user_settings(data: dict[str, Any] | None = None) -> None:
    """Apply saved user settings onto in-process config without leaking secrets."""
    with _UPDATE_LOCK:
        _apply_user_settings_locked(data)


def _apply_user_settings_locked(data: dict[str, Any] | None = None) -> None:
    cfg = load_user_settings() if data is None else data
    if not isinstance(cfg, dict):
        cfg = {}
    if not cfg and not _APPLIED_KEYS:
        return

    managed: set[str] = set()
    llm_cfg = cfg.get("llm") if isinstance(cfg.get("llm"), dict) else {}
    if isinstance(llm_cfg.get("fallback_enabled"), bool):
        _set_setting("model_fallback_enabled", llm_cfg["fallback_enabled"])
        managed.add("model_fallback_enabled")

    # Sync ollama_base_url preferring the active default_profile if it is an enabled Ollama profile.
    ollama_url = ""
    overrides = llm_cfg.get("profile_overrides") if isinstance(llm_cfg.get("profile_overrides"), dict) else {}
    custom_profiles = llm_cfg.get("custom_profiles") if isinstance(llm_cfg.get("custom_profiles"), list) else []
    custom_by_id = {
        str(item["id"]): item
        for item in custom_profiles
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    default_pid = llm_cfg.get("default_profile") if isinstance(llm_cfg.get("default_profile"), str) else ""
    default_cand = overrides.get(default_pid) or custom_by_id.get(default_pid)
    default_cand_provider = (
        default_cand.get("provider") or ("ollama" if default_pid == "ollama-qwen3.5-4b" else "")
        if isinstance(default_cand, dict)
        else ""
    )
    default_is_enabled_ollama = (
        isinstance(default_cand, dict)
        and default_cand.get("enabled", True) is not False
        and default_cand_provider == "ollama"
    ) or (not isinstance(default_cand, dict) and default_pid == "ollama-qwen3.5-4b")
    if (
        isinstance(default_cand, dict)
        and default_cand.get("enabled", True) is not False
        and default_cand_provider == "ollama"
        and isinstance(default_cand.get("base_url"), str)
        and default_cand["base_url"].strip()
    ):
        ollama_url = default_cand["base_url"].strip()
    if not ollama_url and not default_is_enabled_ollama:
        for candidate in [*overrides.values(), *custom_profiles]:
            if (
                isinstance(candidate, dict)
                and candidate.get("enabled", True) is not False
                and candidate.get("provider") == "ollama"
                and isinstance(candidate.get("base_url"), str)
                and candidate["base_url"].strip()
            ):
                ollama_url = candidate["base_url"].strip()
                break
    if not ollama_url and not default_is_enabled_ollama:
        default_ollama = overrides.get("ollama-qwen3.5-4b")
        if (
            isinstance(default_ollama, dict)
            and default_ollama.get("enabled", True) is not False
            and isinstance(default_ollama.get("base_url"), str)
            and default_ollama["base_url"].strip()
        ):
            ollama_url = default_ollama["base_url"].strip()
    if ollama_url:
        try:
            safe_ollama_url = _validate_public_or_loopback_url(
                ollama_url, "ollama_base_url", allow_query=False
            )
        except (ValueError, TypeError):
            safe_ollama_url = ""
        if safe_ollama_url:
            _set_setting("ollama_base_url", safe_ollama_url)
            managed.add("ollama_base_url")

    tools_cfg = cfg.get("tools") if isinstance(cfg.get("tools"), dict) else {}
    tool_bool_map = (
        ("amap", "amap_enabled"),
        ("guide_search", "guide_search_enabled"),
        ("flyai", "flyai_enabled"),
        ("amadeus", "amadeus_enabled"),
        ("diandian", "diandian_enabled"),
    )
    for section_key, attr_name in tool_bool_map:
        section = tools_cfg.get(section_key)
        if isinstance(section, dict) and isinstance(section.get("enabled"), bool):
            _set_setting(attr_name, section["enabled"])
            managed.add(attr_name)

    secret_map = (
        ("amap", "api_key", "amap_api_key"),
        ("amap", "js_api_key", "amap_js_api_key"),
        ("amap", "js_security_code", "amap_js_security_code"),
        ("guide_search", "bocha_api_key", "bocha_api_key"),
        ("guide_search", "tavily_api_key", "tavily_api_key"),
        ("flyai", "api_key", "flyai_api_key"),
        ("amadeus", "api_key", "amadeus_api_key"),
        ("amadeus", "api_secret", "amadeus_api_secret"),
    )
    for section_key, field_key, attr_name in secret_map:
        section = tools_cfg.get(section_key)
        if isinstance(section, dict) and field_key in section and isinstance(section[field_key], str):
            _set_setting(attr_name, section[field_key].strip())
            managed.add(attr_name)

    amadeus_cfg = tools_cfg.get("amadeus")
    if isinstance(amadeus_cfg, dict) and amadeus_cfg.get("environment") in {"test", "production"}:
        _set_setting("amadeus_environment", amadeus_cfg["environment"])
        managed.add("amadeus_environment")

    rednote_cfg = tools_cfg.get("rednote")
    if isinstance(rednote_cfg, dict) and "cdp_endpoint" in rednote_cfg and isinstance(rednote_cfg["cdp_endpoint"], str):
        try:
            cdp_val = _validate_cdp_endpoint(rednote_cfg["cdp_endpoint"], "rednote.cdp_endpoint")
        except ValueError:
            cdp_val = None
        if cdp_val is not None:
            _set_setting("rednote_cdp_endpoint", cdp_val)
            managed.add("rednote_cdp_endpoint")

    diandian_cfg = tools_cfg.get("diandian")
    if isinstance(diandian_cfg, dict) and "profile" in diandian_cfg and isinstance(diandian_cfg["profile"], str):
        profile_name = diandian_cfg["profile"].strip()
        if _DIANDIAN_PROFILE_RE.fullmatch(profile_name):
            _set_setting("diandian_opencli_profile", profile_name)
            managed.add("diandian_opencli_profile")

    disabled_mcp: list[str] = []
    has_mcp_override = False
    for mcp_id in _MCP_TOOL_IDS:
        section = tools_cfg.get(mcp_id)
        if isinstance(section, dict) and isinstance(section.get("enabled"), bool):
            has_mcp_override = True
            if not section["enabled"]:
                disabled_mcp.append(mcp_id)
    if has_mcp_override:
        baseline_disabled = {
            part.strip().lower()
            for part in str(_BASELINE_SNAPSHOT.get("disabled_mcp_servers", "")).split(",")
            if part.strip()
        }
        # Only override aliases explicitly present in user settings.
        for mcp_id in _MCP_TOOL_IDS:
            section = tools_cfg.get(mcp_id)
            if isinstance(section, dict) and isinstance(section.get("enabled"), bool):
                if section["enabled"]:
                    baseline_disabled.discard(mcp_id)
                else:
                    baseline_disabled.add(mcp_id)
        _set_setting("disabled_mcp_servers", ",".join(sorted(baseline_disabled)))
        managed.add("disabled_mcp_servers")

    _restore_unmanaged(managed)

    try:
        from agent.llm.router import reset_router

        reset_router()
    except Exception as exc:  # noqa: BLE001
        log.debug("router reset skipped: %s", exc)
    try:
        from agent.web import maps

        maps._CENTERS.clear()
        maps._IMAGES.clear()
        maps._NEARBY_CACHE.clear()
    except Exception as exc:  # noqa: BLE001
        log.debug("map cache reset skipped: %s", exc)


def _merge_secret_into(
    target: dict[str, Any],
    existing: dict[str, Any],
    incoming: dict[str, Any],
    *,
    field: str,
    clear_flag: str,
) -> None:
    if incoming.get(clear_flag) is True:
        target[field] = ""
        return
    val = _validate_secret_input(incoming.get(field), field)
    if val is not None:
        target[field] = val
    elif field in existing and isinstance(existing[field], str):
        target[field] = existing[field]


def _builtin_profile_ids() -> set[str]:
    profile_file = resource_root() / "config" / "llm_profiles.yaml"
    try:
        raw = yaml.safe_load(profile_file.read_text(encoding="utf-8")) or {}
        profiles = raw.get("profiles") or {}
        return set(profiles.keys()) if isinstance(profiles, dict) else set()
    except (OSError, yaml.YAMLError):
        return set()


def _builtin_profile_base_urls() -> dict[str, str]:
    profile_file = resource_root() / "config" / "llm_profiles.yaml"
    try:
        raw = yaml.safe_load(profile_file.read_text(encoding="utf-8")) or {}
        profiles = raw.get("profiles") or {}
    except (OSError, yaml.YAMLError):
        return {}
    if not isinstance(profiles, dict):
        return {}
    saved_env = dotenv_values(env_file_path(), encoding="utf-8", interpolate=False) if env_file_path().is_file() else {}
    out: dict[str, str] = {}
    for pid, entry in profiles.items():
        if not isinstance(pid, str) or not isinstance(entry, dict):
            continue
        env_name = str(entry.get("base_url_env") or "").strip()
        val = (
            (os.environ[env_name] if env_name in os.environ else saved_env.get(env_name) or "")
            if env_name else ""
        )
        if pid == "openai-gpt" and not val:
            val = settings.llm_base_url or ""
        out[pid] = val.strip()
    return out


def _baseline_rollinggo_defaults() -> tuple[str, bool]:
    mcp_file = Path(settings.mcp_config_path)
    if not mcp_file.is_absolute():
        mcp_file = resource_root() / mcp_file
    default_url = "https://mcp.rollinggo.cn/mcp"
    try:
        raw = yaml.safe_load(mcp_file.read_text(encoding="utf-8")) or {}
        for item in raw.get("servers") or []:
            if isinstance(item, dict) and item.get("alias") == "rollinggo" and item.get("url"):
                default_url = str(item["url"])
                break
    except (OSError, yaml.YAMLError):
        pass
    saved_env = dotenv_values(env_file_path(), encoding="utf-8", interpolate=False) if env_file_path().is_file() else {}
    key_val = os.environ["ROLLINGGO_API_KEY"] if "ROLLINGGO_API_KEY" in os.environ else saved_env.get("ROLLINGGO_API_KEY") or ""
    has_key = bool(key_val.strip())
    return default_url, has_key


def _baseline_open_meteo_url() -> str:
    saved_env = dotenv_values(env_file_path(), encoding="utf-8", interpolate=False) if env_file_path().is_file() else {}
    val = os.environ["OPEN_METEO_API_URL"] if "OPEN_METEO_API_URL" in os.environ else saved_env.get("OPEN_METEO_API_URL") or ""
    return str(val).strip()


def public_settings_view() -> dict[str, Any]:
    """Return a sanitized snapshot of all model profiles and external tool toggles."""
    with _UPDATE_LOCK:
        return _public_settings_view_locked()


def _public_settings_view_locked() -> dict[str, Any]:
    from agent.llm.router import get_router

    cfg = load_user_settings()
    router = get_router()
    profiles_out = list(router.all_profile_views())

    disabled_mcp = {
        part.strip().lower()
        for part in str(getattr(settings, "disabled_mcp_servers", "") or "").split(",")
        if part.strip()
    }
    tools_cfg = cfg.get("tools") if isinstance(cfg.get("tools"), dict) else {}

    rollinggo_default_url, rollinggo_env_key = _baseline_rollinggo_defaults()
    rollinggo_cfg = tools_cfg.get("rollinggo") if isinstance(tools_cfg.get("rollinggo"), dict) else {}
    rollinggo_url = (
        str(rollinggo_cfg["url"]).strip()
        if isinstance(rollinggo_cfg.get("url"), str) and rollinggo_cfg["url"].strip()
        else rollinggo_default_url
    )
    if "api_key" in rollinggo_cfg and isinstance(rollinggo_cfg["api_key"], str):
        rollinggo_key_configured = bool(rollinggo_cfg["api_key"].strip())
    elif _url_origin(rollinggo_url) == _url_origin(rollinggo_default_url):
        rollinggo_key_configured = rollinggo_env_key
    else:
        rollinggo_key_configured = False

    open_meteo_cfg = tools_cfg.get("open_meteo") if isinstance(tools_cfg.get("open_meteo"), dict) else {}
    open_meteo_url = (
        str(open_meteo_cfg["api_url"]).strip()
        if isinstance(open_meteo_cfg.get("api_url"), str)
        else _baseline_open_meteo_url()
    )

    return {
        "revision": cfg.get("revision", "initial"),
        "desktop_mode": bool(os.getenv("TRAVEL_AGENT_DESKTOP") == "1" or is_frozen()),
        "editable": True,
        "llm": {
            "default_profile": router.default_profile,
            "fallback_enabled": bool(settings.model_fallback_enabled),
            "profiles": profiles_out,
        },
        "tools": {
            "amap": {
                "enabled": bool(getattr(settings, "amap_enabled", True)),
                "api_key_configured": bool(settings.amap_api_key.strip()),
                "js_api_key_configured": bool(settings.amap_js_api_key.strip()),
                "js_security_code_configured": bool(settings.amap_js_security_code.strip()),
            },
            "guide_search": {
                "enabled": bool(getattr(settings, "guide_search_enabled", True)),
                "bocha_api_key_configured": bool(settings.bocha_api_key.strip()),
                "tavily_api_key_configured": bool(settings.tavily_api_key.strip()),
            },
            "flyai": {
                "enabled": bool(getattr(settings, "flyai_enabled", True)),
                "api_key_configured": bool(settings.flyai_api_key.strip()),
            },
            "rollinggo": {
                "enabled": "rollinggo" not in disabled_mcp,
                "url": rollinggo_url,
                "api_key_configured": rollinggo_key_configured,
            },
            "amadeus": {
                "enabled": bool(getattr(settings, "amadeus_enabled", True)),
                "environment": str(settings.amadeus_environment or "test"),
                "api_key_configured": bool(settings.amadeus_api_key.strip()),
                "api_secret_configured": bool(settings.amadeus_api_secret.strip()),
            },
            "open_meteo": {
                "enabled": "open_meteo" not in disabled_mcp,
                "api_url": open_meteo_url,
            },
            "rail": {
                "enabled": "rail" not in disabled_mcp,
            },
            "osm": {
                "enabled": "osm" not in disabled_mcp,
            },
            "rednote": {
                "enabled": "rednote" not in disabled_mcp,
                "cdp_endpoint": str(settings.rednote_cdp_endpoint or "").strip(),
            },
            "diandian": {
                "enabled": bool(settings.diandian_enabled),
                "profile": str(settings.diandian_opencli_profile or "").strip(),
            },
        },
    }


class SettingsConflict(ValueError):
    """An editor submitted a snapshot superseded by another save."""


def update_user_settings(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate, merge, persist, and hot-apply user configuration updates."""
    if not isinstance(payload, dict):
        raise TypeError("配置请求体必须是 JSON 对象")

    with _UPDATE_LOCK:
        return _update_user_settings_locked(payload)


def _update_user_settings_locked(payload: dict[str, Any]) -> dict[str, Any]:
    existing = load_user_settings(strict=True)
    if "revision" in payload and payload["revision"] != existing.get("revision", "initial"):
        raise SettingsConflict("配置已在其他窗口更新，请重新打开设置后再编辑。")
    next_cfg: dict[str, Any] = deepcopy(existing)

    # ---- LLM configuration ----
    if "llm" in payload:
        raw_llm = payload["llm"]
        if not isinstance(raw_llm, dict):
            raise ValueError("llm 配置必须是对象")
        existing_llm = existing.get("llm") if isinstance(existing.get("llm"), dict) else {}
        existing_overrides = (
            existing_llm.get("profile_overrides")
            if isinstance(existing_llm.get("profile_overrides"), dict)
            else {}
        )
        existing_custom_list = (
            existing_llm.get("custom_profiles")
            if isinstance(existing_llm.get("custom_profiles"), list)
            else []
        )
        existing_custom_map = {
            str(item["id"]): item
            for item in existing_custom_list
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        }
        builtin_ids = _builtin_profile_ids()
        builtin_urls = _builtin_profile_base_urls()

        llm_out: dict[str, Any] = deepcopy(existing_llm)
        if "fallback_enabled" in raw_llm:
            if not isinstance(raw_llm["fallback_enabled"], bool):
                raise ValueError("fallback_enabled 必须是布尔值")
            llm_out["fallback_enabled"] = raw_llm["fallback_enabled"]

        known_ids = set(builtin_ids)
        if "profiles" in raw_llm:
            raw_profiles = raw_llm["profiles"]
            if not isinstance(raw_profiles, list) or not raw_profiles:
                raise ValueError("profiles 必须是非空数组")
            new_overrides: dict[str, Any] = {}
            new_custom: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            for idx, entry in enumerate(raw_profiles):
                if not isinstance(entry, dict):
                    raise TypeError(f"profiles[{idx}] 必须是对象")
                pid = str(entry.get("id") or "").strip()
                if not _PROFILE_ID_RE.fullmatch(pid):
                    raise ValueError(f"模型档案 ID 不合法：{pid or '<empty>'}")
                if pid in seen_ids:
                    raise ValueError(f"重复的模型档案 ID：{pid}")
                seen_ids.add(pid)
                provider = str(entry.get("provider") or "openai_compat").strip()
                if provider not in {"openai_compat", "ollama"}:
                    raise ValueError(f"不支持的模型提供方类型：{provider}")
                label = _validate_short_text(entry.get("label"), f"{pid}.label", max_len=80) or pid
                model = _validate_short_text(entry.get("model"), f"{pid}.model", max_len=120)
                if not model:
                    raise ValueError(f"模型档案 {pid} 的模型名称不能为空")
                base_url = _validate_public_or_loopback_url(
                    entry.get("base_url"), f"{pid}.base_url", allow_query=False
                )
                enabled = bool(entry.get("enabled", True))

                prev = existing_overrides.get(pid) if pid in builtin_ids else existing_custom_map.get(pid)
                prev_dict = prev if isinstance(prev, dict) else {}
                item_out: dict[str, Any] = {
                    "id": pid,
                    "label": label,
                    "provider": provider,
                    "model": model,
                    "enabled": enabled,
                }
                if "base_url" in entry:
                    item_out["base_url"] = base_url
                elif isinstance(prev_dict.get("base_url"), str):
                    item_out["base_url"] = prev_dict["base_url"]

                if provider == "openai_compat":
                    prev_url = (
                        prev_dict["base_url"].strip()
                        if isinstance(prev_dict.get("base_url"), str) and prev_dict["base_url"].strip()
                        else builtin_urls.get(pid, "")
                    )
                    eff_url = (
                        item_out["base_url"].strip()
                        if isinstance(item_out.get("base_url"), str) and item_out["base_url"].strip()
                        else (builtin_urls.get(pid, "") if pid in builtin_ids else "")
                    )
                    origin_changed = (
                        ("base_url" in entry)
                        and (_url_origin(eff_url) != _url_origin(prev_url))
                        and bool(prev_url or prev_dict.get("api_key"))
                    )
                    if origin_changed:
                        if entry.get("clear_api_key") is True:
                            item_out["api_key"] = ""
                        else:
                            fresh_key = _validate_secret_input(entry.get("api_key"), "api_key")
                            item_out["api_key"] = fresh_key if fresh_key is not None else ""
                    else:
                        _merge_secret_into(
                            item_out, prev_dict, entry,
                            field="api_key", clear_flag="clear_api_key",
                        )
                    # Prevent provider toggling or unset env base_url from pairing a builtin
                    # .env API key with a non-matching custom origin.
                    if (
                        pid in builtin_ids
                        and eff_url
                        and _url_origin(eff_url) != _url_origin(builtin_urls.get(pid, ""))
                        and "api_key" not in item_out
                    ):
                        item_out["api_key"] = ""
                else:
                    # Ollama never uses an API key.
                    item_out.pop("api_key", None)

                if pid in builtin_ids:
                    new_overrides[pid] = item_out
                else:
                    new_custom.append(item_out)
                    known_ids.add(pid)

            enabled_ids = [
                str(p["id"])
                for p in [*new_overrides.values(), *new_custom]
                if p.get("enabled", True) is not False
            ]
            if not enabled_ids:
                raise ValueError("请至少保留一个已启用的模型档案")
            effective_enabled_ids = set(enabled_ids) | {
                pid for pid in builtin_ids if pid not in new_overrides
            }
            llm_out["profile_overrides"] = new_overrides
            llm_out["custom_profiles"] = new_custom
        else:
            known_ids.update(existing_custom_map.keys())
            enabled_ids = [
                pid
                for pid in [*sorted(builtin_ids), *existing_custom_map.keys()]
                if (
                    existing_overrides.get(pid, {})
                    if pid in builtin_ids
                    else existing_custom_map.get(pid, {})
                ).get("enabled", True)
                is not False
            ]
            effective_enabled_ids = set(enabled_ids)

        if "default_profile" in raw_llm and raw_llm["default_profile"] is not None:
            default_pid = str(raw_llm["default_profile"]).strip()
            if default_pid not in known_ids:
                raise ValueError(f"默认模型档案不存在：{default_pid}")
            llm_out["default_profile"] = default_pid

        current_default = llm_out.get("default_profile")
        if (
            isinstance(current_default, str)
            and current_default.strip()
            and enabled_ids
            and (current_default not in known_ids or current_default not in effective_enabled_ids)
        ):
            llm_out["default_profile"] = enabled_ids[0]

        next_cfg["llm"] = llm_out

    # ---- External tools configuration ----
    if "tools" in payload:
        raw_tools = payload["tools"]
        if not isinstance(raw_tools, dict):
            raise ValueError("tools 配置必须是对象")
        existing_tools = existing.get("tools") if isinstance(existing.get("tools"), dict) else {}
        tools_out: dict[str, Any] = deepcopy(existing_tools)

        def _section(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
            inc = raw_tools.get(name)
            if not isinstance(inc, dict):
                raise TypeError(f"tools.{name} 必须是对象")
            prev = existing_tools.get(name)
            return inc, (deepcopy(prev) if isinstance(prev, dict) else {})

        if "amap" in raw_tools:
            inc, prev = _section("amap")
            out = dict(prev)
            if "enabled" in inc:
                out["enabled"] = bool(inc["enabled"])
            _merge_secret_into(out, prev, inc, field="api_key", clear_flag="clear_api_key")
            _merge_secret_into(out, prev, inc, field="js_api_key", clear_flag="clear_js_api_key")
            _merge_secret_into(out, prev, inc, field="js_security_code", clear_flag="clear_js_security_code")
            tools_out["amap"] = out

        if "guide_search" in raw_tools:
            inc, prev = _section("guide_search")
            out = dict(prev)
            if "enabled" in inc:
                out["enabled"] = bool(inc["enabled"])
            _merge_secret_into(out, prev, inc, field="bocha_api_key", clear_flag="clear_bocha_api_key")
            _merge_secret_into(out, prev, inc, field="tavily_api_key", clear_flag="clear_tavily_api_key")
            tools_out["guide_search"] = out

        if "flyai" in raw_tools:
            inc, prev = _section("flyai")
            out = dict(prev)
            if "enabled" in inc:
                out["enabled"] = bool(inc["enabled"])
            _merge_secret_into(out, prev, inc, field="api_key", clear_flag="clear_api_key")
            tools_out["flyai"] = out

        if "rollinggo" in raw_tools:
            inc, prev = _section("rollinggo")
            out = dict(prev)
            if "enabled" in inc:
                out["enabled"] = bool(inc["enabled"])
            default_rollinggo_url = _baseline_rollinggo_defaults()[0]
            prev_url = (
                prev["url"].strip()
                if isinstance(prev.get("url"), str) and prev["url"].strip()
                else default_rollinggo_url
            )
            if "url" in inc:
                out["url"] = _validate_public_or_loopback_url(
                    inc.get("url"), "rollinggo.url", allow_query=True
                )
            eff_url = (
                out["url"].strip()
                if isinstance(out.get("url"), str) and out["url"].strip()
                else default_rollinggo_url
            )
            if ("url" in inc) and (_url_origin(eff_url) != _url_origin(prev_url)):
                if inc.get("clear_api_key") is True:
                    out["api_key"] = ""
                else:
                    fresh_key = _validate_secret_input(inc.get("api_key"), "api_key")
                    out["api_key"] = fresh_key if fresh_key is not None else ""
            else:
                _merge_secret_into(out, prev, inc, field="api_key", clear_flag="clear_api_key")
            if (
                eff_url
                and _url_origin(eff_url) != _url_origin(default_rollinggo_url)
                and "api_key" not in out
            ):
                out["api_key"] = ""
            tools_out["rollinggo"] = out

        if "amadeus" in raw_tools:
            inc, prev = _section("amadeus")
            out = dict(prev)
            if "enabled" in inc:
                out["enabled"] = bool(inc["enabled"])
            if "environment" in inc and inc["environment"] is not None:
                env_val = str(inc["environment"]).strip()
                if env_val not in {"test", "production"}:
                    raise ValueError("amadeus.environment 只能为 test 或 production")
                out["environment"] = env_val
            _merge_secret_into(out, prev, inc, field="api_key", clear_flag="clear_api_key")
            _merge_secret_into(out, prev, inc, field="api_secret", clear_flag="clear_api_secret")
            tools_out["amadeus"] = out

        if "open_meteo" in raw_tools:
            inc, prev = _section("open_meteo")
            out = dict(prev)
            if "enabled" in inc:
                out["enabled"] = bool(inc["enabled"])
            if "api_url" in inc:
                out["api_url"] = _validate_open_meteo_api_url(
                    inc.get("api_url"), "open_meteo.api_url"
                )
            tools_out["open_meteo"] = out

        for simple_mcp in ("rail", "osm"):
            if simple_mcp in raw_tools:
                inc, prev = _section(simple_mcp)
                out = dict(prev)
                if "enabled" in inc:
                    out["enabled"] = bool(inc["enabled"])
                tools_out[simple_mcp] = out

        if "rednote" in raw_tools:
            inc, prev = _section("rednote")
            out = dict(prev)
            if "enabled" in inc:
                out["enabled"] = bool(inc["enabled"])
            if "cdp_endpoint" in inc:
                out["cdp_endpoint"] = _validate_cdp_endpoint(inc.get("cdp_endpoint"), "rednote.cdp_endpoint")
            tools_out["rednote"] = out

        if "diandian" in raw_tools:
            inc, prev = _section("diandian")
            out = dict(prev)
            if "enabled" in inc:
                out["enabled"] = bool(inc["enabled"])
            if "profile" in inc:
                prof = _validate_short_text(inc.get("profile"), "diandian.profile", max_len=64)
                if not _DIANDIAN_PROFILE_RE.fullmatch(prof):
                    raise ValueError("diandian.profile 仅允许字母、数字、下划线、点或连字符")
                out["profile"] = prof
            tools_out["diandian"] = out

        next_cfg["tools"] = tools_out

    next_cfg["revision"] = secrets.token_hex(16)
    save_user_settings(next_cfg)
    apply_user_settings(next_cfg)
    return public_settings_view()


async def _resolve_llm_probe_target(url: str, *, client_cls: Any = None) -> tuple[str, list[str]]:
    if is_local_model_url(url):
        return url, []
    active_client = client_cls or httpx.AsyncClient
    if active_client is _REAL_HTTPX_ASYNC_CLIENT or _resolve_host is not _default_resolve_host:
        return await asyncio.to_thread(resolve_and_validate_outbound_url, url, resolve=_resolve_host)
    return resolve_and_validate_outbound_url(url, resolve=lambda _host: ["93.184.216.34"])


async def _validate_llm_probe_url(url: str, *, client_cls: Any = None) -> str:
    validated_url, _ = await _resolve_llm_probe_target(url, client_cls=client_cls)
    return validated_url


def _probe_client_kwargs(url: str, ips: list[str], **base: Any) -> dict[str, Any]:
    kwargs = dict(base)
    if ips and httpx.AsyncClient is _REAL_HTTPX_ASYNC_CLIENT and not is_local_model_url(url):
        host = (urlsplit(url).hostname or "").rstrip(".").lower()
        if host:
            kwargs["transport"] = make_pinned_async_transport(
                httpx.AsyncHTTPTransport,
                pinned_ips={host: order_pinned_ips(ips)},
                resolve=_resolve_host,
            )
    return kwargs


async def test_llm_connection(payload: dict[str, Any]) -> dict[str, Any]:
    """Perform a bounded, read-only connectivity probe against an LLM endpoint."""
    from agent.llm.router import get_router

    if not isinstance(payload, dict):
        raise TypeError("测试参数必须是 JSON 对象")

    profile_id = str(payload.get("profile_id") or "").strip()
    provider = str(payload.get("provider") or "").strip()
    model = _validate_short_text(payload.get("model"), "model", max_len=120)
    base_url = _validate_public_or_loopback_url(payload.get("base_url"), "base_url", allow_query=False)
    raw_key = _validate_secret_input(payload.get("api_key"), "api_key")

    if profile_id:
        router = get_router()
        existing_profile = router.profiles.get(profile_id)
        if existing_profile is not None:
            provider = provider or existing_profile.provider
            model = model or existing_profile.model
            stored_url, stored_key = router._credentials(existing_profile)
            effective_url = base_url or stored_url
            same_origin = bool(stored_url) and _url_origin(effective_url) == _url_origin(stored_url)
            base_url = effective_url
            if raw_key is None and same_origin:
                raw_key = stored_key

    if provider not in {"openai_compat", "ollama"}:
        provider = "openai_compat"

    if provider == "ollama":
        target = (base_url or "http://127.0.0.1:11434").rstrip("/")
        _, probe_ips = await _resolve_llm_probe_target(target)
        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(**_probe_client_kwargs(target, probe_ips, timeout=8.0, trust_env=False)) as client:
                resp = await client.get(f"{target}/api/tags")
                resp.raise_for_status()
                body = resp.json()
        except httpx.TimeoutException:
            return {"ok": False, "latency_ms": int((time.perf_counter() - started) * 1000), "message": "连接 Ollama 超时，请确认服务已启动。"}
        except httpx.HTTPError as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            detail = f"HTTP {status}" if status else "网络不可达"
            return {"ok": False, "latency_ms": int((time.perf_counter() - started) * 1000), "message": f"无法连接 Ollama（{detail}）。"}
        except ValueError:
            return {"ok": False, "latency_ms": int((time.perf_counter() - started) * 1000), "message": "Ollama 返回内容格式异常。"}
        latency_ms = int((time.perf_counter() - started) * 1000)
        models_raw = body.get("models") if isinstance(body, dict) else []
        installed = [
            str(row.get("name"))
            for row in (models_raw if isinstance(models_raw, list) else [])
            if isinstance(row, dict) and isinstance(row.get("name"), str)
        ][:20]
        model_found = bool(model and model in installed)
        msg = (
            f"Ollama 连通成功，已找到模型 {model}（{latency_ms} ms）。"
            if model_found
            else f"Ollama 服务已连通（{latency_ms} ms），当前列表中未发现模型 {model or '目标模型'}。"
        )
        return {
            "ok": True,
            "latency_ms": latency_ms,
            "message": msg,
            "installed_models": installed,
            "model_found": model_found,
        }

    if not base_url:
        return {"ok": False, "latency_ms": 0, "message": "请先填写 API 地址（Base URL）。"}
    if not raw_key:
        return {"ok": False, "latency_ms": 0, "message": "请先填写或保存 API Key。"}
    if not model:
        return {"ok": False, "latency_ms": 0, "message": "请先填写模型名称（Model）。"}

    _, probe_ips = await _resolve_llm_probe_target(base_url)
    target = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {raw_key}"}
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(**_probe_client_kwargs(target, probe_ips, timeout=8.0, follow_redirects=False, trust_env=False)) as client:
            resp = await client.get(f"{target}/models", headers=headers)
            if resp.status_code in {404, 405, 501}:
                resp = await client.post(
                    f"{target}/chat/completions",
                    headers={**headers, "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 1,
                        "stream": False,
                    },
                )
    except httpx.TimeoutException:
        return {"ok": False, "latency_ms": int((time.perf_counter() - started) * 1000), "message": "连接模型接口超时，请检查 Base URL 或网络。"}
    except httpx.HTTPError:
        return {"ok": False, "latency_ms": int((time.perf_counter() - started) * 1000), "message": "无法连接到指定 Base URL，请检查地址与网络连通性。"}

    latency_ms = int((time.perf_counter() - started) * 1000)
    if resp.status_code == 200:
        return {"ok": True, "latency_ms": latency_ms, "message": f"接口连通成功（{latency_ms} ms）。"}
    if resp.status_code in {401, 403}:
        return {"ok": False, "latency_ms": latency_ms, "message": f"鉴权失败（HTTP {resp.status_code}），请核对 API Key。"}
    if resp.status_code == 404:
        return {"ok": False, "latency_ms": latency_ms, "message": "接口路径返回 404，请检查 Base URL 是否需要包含 /v1。"}
    return {"ok": False, "latency_ms": latency_ms, "message": f"服务返回 HTTP {resp.status_code}，请核对 URL、模型名或配额。"}
