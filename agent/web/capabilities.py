"""Bounded, read-only capability checks for the settings panel."""

from __future__ import annotations

import asyncio
import inspect
import shutil
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from agent.config import DATA_ROOT, PROJECT_ROOT, settings
from agent.integrations.mcp import load_server_configs

OLLAMA_PROBE_TIMEOUT_S = 2.0
_DEFAULT_PROJECT_ROOT = PROJECT_ROOT


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _module(
    module_id: str,
    label: str,
    *,
    configured: bool | None,
    reachable: bool | None,
    status: str,
    reason: str,
    checked_at: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": module_id,
        "label": label,
        "configured": configured,
        "reachable": reachable,
        "status": status,
        "reason": reason,
        "last_checked": checked_at,
        "details": details or {},
    }


def _ollama_model_state(
    target_model: str, installed_payload: Any, loaded_payload: Any,
) -> dict[str, Any]:
    def names(payload: Any, key: str) -> set[str]:
        rows = payload.get(key) if isinstance(payload, dict) else None
        return {
            str(row.get("name", "")) for row in rows
            if isinstance(row, dict) and isinstance(row.get("name"), str)
        } if isinstance(rows, list) else set()

    installed = names(installed_payload, "models")
    loaded = names(loaded_payload, "models")
    target = target_model.strip()
    installed_match = target in installed
    loaded_match = target in loaded
    state = "loaded" if loaded_match else "installed_not_loaded" if installed_match else "not_installed"
    return {"target_model": target, "model_state": state, "installed": installed_match, "loaded": loaded_match}


def _ollama_recovery_hint(
    model_state: str | None = None, *, base_url: str | None = None,
) -> str | None:
    if model_state == "not_installed":
        return "所选模型尚未安装；请在本机 Ollama 中安装后刷新状态。本应用不会自动下载模型。"
    if model_state == "installed_not_loaded":
        return "模型已安装；首次规划时会由 Ollama 冷启动，完成后可刷新状态确认。"
    if model_state == "not_reachable":
        try:
            host = urlsplit(base_url or settings.ollama_base_url).hostname
        except ValueError:
            host = None
        if host in {"127.0.0.1", "localhost", "::1"}:
            return "请在本机启动 Ollama 服务（常用命令：ollama serve），再刷新状态。"
        return "请检查所选 Ollama 服务地址和网络连通性，再刷新状态。"
    return None


async def _ollama_module(
    checked_at: str, profile_id: str | None = None, *, auth_mode: str | None = None
) -> dict[str, Any]:
    from agent.llm.router import get_router

    base_url = settings.ollama_base_url.rstrip("/")
    target_model: str | None = None
    try:
        router = get_router(auth_mode=auth_mode)
    except TypeError:
        router = get_router()
    if profile_id:
        profile = router.profiles.get(profile_id)
        if profile is None:
            return _module(
                "ollama", "Ollama 本地模型", configured=False, reachable=None,
                status="unavailable", reason="所选模型档案不存在。", checked_at=checked_at,
                details={"profile_id": profile_id},
            )
        if profile.provider != "ollama":
            return _module(
                "ollama", "Ollama 本地模型", configured=False, reachable=None,
                status="unknown", reason="当前选择的是云端模型，无需检查 Ollama。", checked_at=checked_at,
                details={"profile_id": profile_id},
            )
        if not profile.enabled:
            return _module(
                "ollama", "Ollama 本地模型", configured=False, reachable=None,
                status="unavailable", reason="所选本地模型档案已由用户关闭，可在设置中随时开启。",
                checked_at=checked_at,
                details={"profile_id": profile_id, "disabled_by_user": True},
            )
        base_url = router._credentials(profile)[0].rstrip("/")
        target_model = profile.model
    elif not any(p.provider == "ollama" and p.enabled for p in router.profiles.values()):
        return _module(
            "ollama", "Ollama 本地模型", configured=False, reachable=None,
            status="unavailable", reason="本地 Ollama 模型已由用户关闭，可在设置中随时开启。",
            checked_at=checked_at,
            details={"disabled_by_user": True},
        )
    from agent.user_settings import (
        _probe_client_kwargs,
        _resolve_llm_probe_target,
    )

    try:
        validated_base_url, probe_ips = await _resolve_llm_probe_target(base_url, client_cls=httpx.AsyncClient)
    except (ValueError, TypeError):
        return _module(
            "ollama", "Ollama 本地模型", configured=False, reachable=False,
            status="unavailable", reason="Ollama 服务地址未通过安全校验。",
            checked_at=checked_at,
            details={"requested_context_length": settings.ollama_context_tokens},
        )
    try:
        async with httpx.AsyncClient(
            **_probe_client_kwargs(validated_base_url, probe_ips, timeout=OLLAMA_PROBE_TIMEOUT_S, trust_env=False)
        ) as client:
            installed_response = await client.get(f"{validated_base_url}/api/tags")
            installed_response.raise_for_status()
            installed_payload = installed_response.json()
            response = await client.get(f"{validated_base_url}/api/ps")
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError):
        return _module(
            "ollama", "Ollama 本地模型", configured=True, reachable=False,
            status="unavailable", reason="无法连接本机 Ollama；请确认服务已启动。",
            checked_at=checked_at,
            details={
                "requested_context_length": settings.ollama_context_tokens,
                "recovery_hint": _ollama_recovery_hint("not_reachable", base_url=base_url),
            },
        )

    report = _ollama_report(payload, checked_at)
    if target_model:
        state = _ollama_model_state(target_model, installed_payload, payload)
        report["details"].update(state)
        if state["model_state"] == "not_installed":
            report.update(
                status="degraded",
                reason=f"目标模型 {target_model} 尚未安装；不会自动下载。",
            )
        elif state["model_state"] == "installed_not_loaded":
            report.update(status="ready", reason=f"目标模型 {target_model} 已安装，尚未加载；首次规划时由 Ollama 冷启动。")
        else:
            report["reason"] = f"目标模型 {target_model} 已加载。"
        report["details"]["recovery_hint"] = _ollama_recovery_hint(
            state["model_state"], base_url=base_url,
        )
    return report


def _ollama_report(payload: Any, checked_at: str) -> dict[str, Any]:
    rows = payload.get("models") if isinstance(payload, dict) else None
    models = [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
    loaded = models[0] if models else None
    if loaded is None:
        return _module(
            "ollama", "Ollama 本地模型", configured=True, reachable=True,
            status="degraded", reason="Ollama 已连接，但目前没有已加载模型；实际上下文未知。",
            checked_at=checked_at,
            details={
                "requested_context_length": settings.ollama_context_tokens,
                "loaded": False,
                "context_length": None,
                "size": None,
                "size_vram": None,
                "vram_residency_ratio": None,
            },
        )

    context_length = loaded.get("context_length")
    context_length = context_length if type(context_length) is int and context_length > 0 else None
    size = loaded.get("size")
    size = size if type(size) is int and size > 0 else None
    size_vram = loaded.get("size_vram")
    size_vram = size_vram if type(size_vram) is int and size_vram >= 0 else None
    ratio = round(size_vram / size, 3) if size and size_vram is not None else None
    details = {
        "loaded": True,
        "model": str(loaded.get("name", ""))[:120],
        "requested_context_length": settings.ollama_context_tokens,
        "context_length": context_length,
        "size": size,
        "size_vram": size_vram,
        "vram_residency_ratio": ratio,
    }
    if context_length is None:
        reason = "已加载模型；Ollama 未报告实际上下文长度。显存占比仅为驻留参考。"
        status = "degraded"
    else:
        reason = "已加载模型的实际参数已读取；显存占比仅为驻留参考。"
        status = "ready"
    return _module(
        "ollama", "Ollama 本地模型", configured=True, reachable=True,
        status=status, reason=reason, checked_at=checked_at, details=details,
    )


def _mcp_modules(checked_at: str, *, auth_mode: str | None = None) -> list[dict[str, Any]]:
    labels = {
        "open_meteo": ("天气预报", "weather"),
        "osm": ("OpenStreetMap 地图", "map"),
        "rail": ("12306 铁路", "rail"),
        "rednote": ("小红书攻略", "social"),
        "rollinggo": ("酒店参考报价", "hotel_quote"),
    }
    try:
        config_path = Path(settings.mcp_config_path)
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path
        try:
            configs = load_server_configs(config_path, auth_mode=auth_mode)
        except TypeError:
            configs = load_server_configs(config_path)
    except (OSError, ValueError, KeyError, TypeError):
        return [
            _module(key, label, configured=None, reachable=None, status="unknown",
                    reason="MCP 配置无法读取。", checked_at=checked_at)
            for key, (label, _) in labels.items()
        ]
    setup_hints = {
        "open_meteo": "首次调用需联网通过 npx 启动 Open-Meteo MCP。",
        "osm": "首次使用请运行：npm --prefix .mcp/osm ci",
        "rail": "首次使用请运行：npm --prefix .mcp/rail ci",
        "rednote": "需运行 ./scripts/start_rednote_browser.ps1 登录专用浏览器并设置 REDNOTE_CDP_ENDPOINT。",
        "rollinggo": "可选服务：在 .env 填写 ROLLINGGO_API_KEY 后启用酒店参考报价。",
    }
    disabled_aliases = {
        part.strip().lower()
        for part in str(getattr(settings, "disabled_mcp_servers", "") or "").split(",")
        if part.strip()
    }
    by_alias = {config.alias: config for config in configs}
    output = []
    for key, (label, capability) in labels.items():
        config = by_alias.get(key)
        setup_hint = setup_hints.get(key, "")
        if key in disabled_aliases:
            output.append(_module(
                key, label, configured=False, reachable=None, status="unavailable",
                reason="已由用户关闭，可在规划设置中随时开启。", checked_at=checked_at,
                details={"capability": capability, "disabled_by_user": True, "setup_hint": ""},
            ))
            continue
        if config is None:
            output.append(_module(
                key, label, configured=False, reachable=None, status="unavailable",
                reason="未配置此数据模块。", checked_at=checked_at,
                details={"setup_hint": setup_hint},
            ))
            continue
        command_found = bool(config.url) if config.transport != "stdio" else bool(shutil.which(config.command))
        if not command_found:
            output.append(_module(
                key, label, configured=True, reachable=False, status="unavailable",
                reason="配置已找到，但启动命令不在 PATH 中。", checked_at=checked_at,
                details={"capability": capability, "setup_hint": setup_hint},
            ))
        elif key == "rednote" and not (
            settings.rednote_cdp_endpoint.strip()
            or (PROJECT_ROOT / "web" / "node_modules" / "playwright").exists()
            or ((DATA_ROOT if PROJECT_ROOT == _DEFAULT_PROJECT_ROOT else PROJECT_ROOT) / "artifacts" / "rednote-browser").exists()
        ):
            output.append(_module(
                key, label, configured=False, reachable=None, status="unavailable",
                reason="未配置 REDNOTE_CDP_ENDPOINT 且未检测到本地小红书浏览器运行环境。",
                checked_at=checked_at, details={"capability": capability, "setup_hint": setup_hint},
            ))
        elif key == "osm" and not config.public_osm_access:
            output.append(_module(
                key, label, configured=True, reachable=None, status="degraded",
                reason="仅启用本地距离和地图链接工具；在线地点与道路服务已关闭。",
                checked_at=checked_at, details={"capability": capability, "setup_hint": setup_hint},
            ))
        else:
            output.append(_module(
                key, label, configured=True, reachable=None, status="unknown",
                reason="配置和启动命令可用；未启动 MCP 子进程，运行状态将在首次调用时确认。",
                checked_at=checked_at, details={"capability": capability, "setup_hint": setup_hint},
            ))
    return output


async def inspect_capabilities(
    *, registry_ready: bool, server_status: list[dict[str, Any]] | None = None,
    profile_id: str | None = None, registry_dirty: bool = False,
    auth_mode: str | None = None,
) -> dict[str, Any]:
    """Inspect local availability without starting MCPs, models, or paid queries."""
    from agent.config import active_auth_mode

    auth_mode_ctx = (
        active_auth_mode.set(auth_mode)  # type: ignore[arg-type]
        if auth_mode in {"private", "public"}
        else None
    )
    checked_at = _now()
    try:
        try:
            ollama_kwargs: dict[str, Any] = {}
            try:
                ollama_params = inspect.signature(_ollama_module).parameters
                if "auth_mode" in ollama_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD
                    for p in ollama_params.values()
                ):
                    ollama_kwargs["auth_mode"] = auth_mode
            except (TypeError, ValueError):
                pass
            probe = (
                _ollama_module(checked_at, profile_id, **ollama_kwargs)
                if profile_id
                else _ollama_module(checked_at, **ollama_kwargs)
            )
            ollama = await asyncio.wait_for(probe, timeout=OLLAMA_PROBE_TIMEOUT_S + 0.2)
        except TimeoutError:
            ollama = _module(
                "ollama", "Ollama 本地模型", configured=True, reachable=False,
                status="unavailable", reason="本机探测超时；未加载模型或更改 Ollama 参数。",
                checked_at=checked_at,
                details={
                    "requested_context_length": settings.ollama_context_tokens,
                    "recovery_hint": "请检查所选 Ollama 服务是否可访问，再刷新状态。",
                },
            )
        from agent.integrations.flights import flight_configuration
        from agent.integrations.flyai import flyai_configuration
        from agent.integrations.guide_search import guide_search_configuration

        flight = flight_configuration()
        guide = guide_search_configuration()
        flyai = flyai_configuration()
        amap_enabled = bool(getattr(settings, "amap_enabled", True))
        amap_key_set = bool(settings.amap_api_key.strip())
        amap_active = amap_enabled and amap_key_set
        modules = [
            ollama,
            _module(
                "amap", "高德地图", configured=amap_active,
                reachable=None, status="configured" if amap_active else "unavailable",
                reason=(
                    "高德地图已由用户关闭，可在规划设置中开启。"
                    if not amap_enabled
                    else "Web 服务 Key 已配置；未发送额外计费请求。"
                    if amap_key_set
                    else "未配置 AMAP_API_KEY。"
                ),
                checked_at=checked_at,
                details={
                    "disabled_by_user": not amap_enabled,
                    "setup_hint": (
                        "在规划设置或 .env 填写 AMAP_API_KEY（Web 服务 Key）与 AMAP_JS_API_KEY（浏览器底图）；未配置时仍可使用免费天气、12306 与本地距离计算。"
                        if amap_enabled and not amap_key_set else ""
                    ),
                },
            ),
            _module(
                "guide_search", "公开攻略检索", configured=guide["configured"],
                reachable=None, status="configured" if guide["configured"] else "unavailable",
                reason=guide["reason"],
                checked_at=checked_at,
                details={
                    "backend": guide["backend"],
                    "backend_label": guide["backend_label"],
                    "backends": guide["backends"],
                    **(
                        {
                            "monthly_used": guide["monthly_used"],
                            "monthly_limit": guide["monthly_limit"],
                            "monthly_remaining": guide["monthly_remaining"],
                        }
                        if "monthly_limit" in guide
                        else {}
                    ),
                },
            ),
            _module(
                "flyai", "飞猪旅行 FlyAI", configured=flyai["configured"],
                reachable=None, status="configured" if flyai["configured"] else "unavailable",
                reason=flyai["reason"],
                checked_at=checked_at,
                details={
                    "cli_ready": flyai["cli_ready"],
                    "daily_used": flyai["daily_used"],
                    "daily_limit": flyai["daily_limit"],
                    "daily_remaining": flyai["daily_remaining"],
                },
            ),
            *_mcp_modules(checked_at, auth_mode=auth_mode),
            _module("flight", "航班参考报价", configured=flight["configured"], reachable=None,
                    status="configured" if flight["configured"] else "unavailable", reason=flight["message"],
                    checked_at=checked_at, details={"environment": flight["environment"]}),
            _module(
                "registry", "工具注册表", configured=True,
                reachable=bool(registry_ready and not registry_dirty),
                status="ready" if (registry_ready and not registry_dirty) else "unknown",
                reason=(
                    "配置已更新，工具注册表将在下次运行时重新初始化。"
                    if registry_dirty
                    else "工具注册表已初始化。"
                    if registry_ready
                    else "注册表按需初始化；状态探测不会启动 MCP 子进程。"
                ),
                checked_at=checked_at,
            ),
        ]
        statuses = {} if registry_dirty else {row["alias"]: row for row in server_status or []}
        for module in modules:
            if (module.get("details") or {}).get("disabled_by_user") is True:
                continue
            row = statuses.get(module["id"])
            if row is None:
                continue
            selected = row.get("selected", 0)
            connected = row.get("status") == "connected" and selected > 0
            module.update(reachable=connected, status="ready" if connected else "unavailable")
            module["details"].update(discovered=row.get("discovered", 0), registered=selected, error_code=row.get("error_code"))
            module["reason"] = (
                f"服务已连接，已注册 {selected} 个工具；具体查询仍可能受上游限制。" if connected
                else "运行依赖缺失，请安装后端依赖并重启服务。" if row.get("error_code") == "DEPENDENCY_MISSING"
                else "服务启动或工具发现失败，本次无法核验此类资料；请检查运行环境后重启服务。"
            )
            if connected and module["id"] == "osm":
                module["reason"] += " 当前仅开放配置允许的本地距离和地图链接能力。"
        disabled_ids = {
            m["id"] for m in modules if (m.get("details") or {}).get("disabled_by_user") is True
        }
        active_statuses = {k: row for k, row in statuses.items() if k not in disabled_ids}
        if active_statuses and any(
            row.get("status") != "connected" or not row.get("selected")
            for row in active_statuses.values()
        ):
            modules[-1].update(status="degraded", reason="工具注册表已初始化，但有数据服务不可用；请查看各模块状态。")
        try:
            from agent.storage.source_status import latest_statuses

            recent = latest_statuses()
        except (OSError, sqlite3.Error):
            recent = {}
        module_capabilities = {
            "open_meteo": ("open_meteo", "weather"),
            "osm": ("osm", "map"),
            "rail": ("rail", "rail"),
            "rednote": ("rednote", "social_search"),
            "rollinggo": ("rollinggo", "hotel_quote"),
        }
        for module in modules:
            source = module_capabilities.get(module["id"])
            if source:
                module["details"]["last_query"] = recent.get(f"{source[0]}:{source[1]}")
            if module["id"] == "rednote":
                module["details"]["last_detail"] = recent.get("rednote:social_detail")
        return {"checked_at": checked_at, "modules": modules}
    finally:
        if auth_mode_ctx is not None:
            active_auth_mode.reset(auth_mode_ctx)
