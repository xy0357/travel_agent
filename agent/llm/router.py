"""Server model profiles and run-scoped provider selection."""

import asyncio
import logging
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import dotenv_values

from agent.config import (
    PROJECT_ROOT,  # noqa: F401
    effective_auth_mode,
    settings,
)
from agent.errors import ConfigError
from agent.llm.base import LLMProvider
from agent.llm.openai_compat import OpenAICompatProvider
from agent.paths import env_file_path, resource_root
from agent.security import is_local_model_url, url_origin
from agent.user_settings import _validate_public_or_loopback_url

log = logging.getLogger(__name__)
PROFILE_FILE = resource_root() / "config" / "llm_profiles.yaml"
GATEWAY_FILE = resource_root() / "config" / "providers.yaml"
_DEFAULT_ENV_FILE = env_file_path()
ENV_FILE = _DEFAULT_ENV_FILE
_REAL_DOTENV_VALUES = dotenv_values


def _effective_env_file() -> Path:
    if ENV_FILE != _DEFAULT_ENV_FILE:
        return ENV_FILE
    return env_file_path()


def _read_dotenv(path: Path) -> dict[str, str | None]:
    if dotenv_values is _REAL_DOTENV_VALUES:
        return dotenv_values(path, encoding="utf-8", interpolate=False) if path.is_file() else {}
    return dotenv_values(path)


@dataclass(frozen=True)
class ModelProfile:
    profile_id: str
    label: str
    model: str
    base_url_env: str
    api_key_env: str
    provider: str = "openai_compat"
    enabled: bool = True
    builtin: bool = True
    base_url_override: str | None = None
    api_key_override: str | None = None


class ModelRouter:
    """Resolve allowed profiles without exposing credentials to callers."""

    def __init__(
        self,
        profile_file: str | Path = PROFILE_FILE,
        *,
        auth_mode: str | None = None,
    ) -> None:
        self._auth_mode = auth_mode or effective_auth_mode()
        data = yaml.safe_load(Path(profile_file).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
            raise ConfigError("模型档案配置格式无效")
        self.profiles: dict[str, ModelProfile] = {}
        for profile_id, entry in data["profiles"].items():
            if not isinstance(profile_id, str) or not isinstance(entry, dict):
                raise ConfigError("模型档案条目格式无效")
            try:
                self.profiles[profile_id] = ModelProfile(
                    profile_id,
                    *(str(entry[key]) for key in ("label", "model", "base_url_env", "api_key_env")),
                    provider=str(entry.get("provider", "openai_compat")),
                )
            except KeyError as error:
                raise ConfigError(f"模型档案 {profile_id} 缺少 {error.args[0]}") from error
        user_llm: Any = None
        if self._auth_mode == "private":
            from agent.user_settings import load_user_settings

            user_llm = load_user_settings().get("llm")
        if isinstance(user_llm, dict):
            overrides = user_llm.get("profile_overrides")
            if isinstance(overrides, dict):
                for pid, ov in overrides.items():
                    base_prof = self.profiles.get(pid)
                    if base_prof is None or not isinstance(ov, dict):
                        continue
                    prov = str(ov.get("provider") or base_prof.provider)
                    if prov not in {"openai_compat", "ollama"}:
                        prov = base_prof.provider
                    self.profiles[pid] = ModelProfile(
                        profile_id=base_prof.profile_id,
                        label=str(ov.get("label") or base_prof.label),
                        model=str(ov.get("model") or base_prof.model),
                        base_url_env=base_prof.base_url_env,
                        api_key_env=base_prof.api_key_env,
                        provider=prov,
                        enabled=bool(ov.get("enabled", True)),
                        builtin=True,
                        base_url_override=str(ov["base_url"]) if isinstance(ov.get("base_url"), str) else None,
                        api_key_override=str(ov["api_key"]) if isinstance(ov.get("api_key"), str) else None,
                    )
            custom_rows = user_llm.get("custom_profiles")
            if isinstance(custom_rows, list):
                for row in custom_rows:
                    if not isinstance(row, dict):
                        continue
                    pid = str(row.get("id") or "").strip()
                    if not pid or pid in self.profiles:
                        continue
                    prov = str(row.get("provider") or "openai_compat")
                    if prov not in {"openai_compat", "ollama"}:
                        prov = "openai_compat"
                    model_name = str(row.get("model") or "").strip()
                    if not model_name:
                        continue
                    self.profiles[pid] = ModelProfile(
                        profile_id=pid,
                        label=str(row.get("label") or pid),
                        model=model_name,
                        base_url_env="",
                        api_key_env="",
                        provider=prov,
                        enabled=bool(row.get("enabled", True)),
                        builtin=False,
                        base_url_override=str(row.get("base_url") or ""),
                        api_key_override=str(row["api_key"]) if isinstance(row.get("api_key"), str) else None,
                    )

        user_default = user_llm.get("default_profile") if isinstance(user_llm, dict) else None
        user_default_id = (
            str(user_default).strip()
            if isinstance(user_default, str) and user_default.strip()
            else None
        )
        if user_default_id and user_default_id not in self.profiles:
            log.warning("Persisted default_profile %r no longer exists; falling back", user_default_id)
            user_default_id = None
        env_values = _read_dotenv(_effective_env_file())
        env_default = os.environ["AGENT_MODEL_PROFILE_DEFAULT"] if "AGENT_MODEL_PROFILE_DEFAULT" in os.environ else env_values.get("AGENT_MODEL_PROFILE_DEFAULT")
        self.default_profile = (
            user_default_id
            or env_default
            or data.get("default_profile")
        )
        if self.default_profile not in self.profiles:
            raise ConfigError("默认模型档案不在允许列表中")
        if not self.profiles[self.default_profile].enabled:
            enabled_list = [p for p in self.profiles.values() if p.enabled]
            configured_enabled = [
                p for p in enabled_list
                if (bool(self._credentials(p)[0]) if p.provider == "ollama" else all(self._credentials(p)))
            ]
            fallback_choice = configured_enabled[0] if configured_enabled else (enabled_list[0] if enabled_list else None)
            if fallback_choice is None:
                raise ConfigError("没有可用的已启用模型档案")
            self.default_profile = fallback_choice.profile_id
        self._providers: dict[str, LLMProvider] = {}
        self._gateway: LLMProvider | None = None
        self._active_leases: int = 0
        self._lock = threading.RLock()

    def _instance_lock(self) -> threading.RLock:
        return getattr(self, "_lock", _ROUTER_LOCK)

    def _is_gateway_managed_profile(self, profile: ModelProfile) -> bool:
        if not profile.builtin or profile.provider == "ollama":
            return False
        if (profile.base_url_override or "").strip() or profile.api_key_override is not None:
            return False
        try:
            data = yaml.safe_load(GATEWAY_FILE.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            return False
        providers = data.get("providers") if isinstance(data, dict) else None
        if not isinstance(providers, list):
            return False
        for entry in providers:
            if not isinstance(entry, dict) or entry.get("id") != profile.profile_id:
                continue
            return (
                entry.get("model") == profile.model
                and entry.get("key_env") == profile.api_key_env
                and entry.get("base_url") == f"${{{profile.base_url_env}}}"
            )
        return False

    def _credentials(self, profile: ModelProfile) -> tuple[str, str]:
        saved = _read_dotenv(_effective_env_file())
        env_base = (
            (os.environ[profile.base_url_env] if profile.base_url_env in os.environ else saved.get(profile.base_url_env) or "")
            if profile.base_url_env else ""
        )
        env_key = (
            (os.environ[profile.api_key_env] if profile.api_key_env in os.environ else saved.get(profile.api_key_env) or "")
            if profile.api_key_env else ""
        )
        effective_env_base = (
            env_base or settings.llm_base_url
            if profile.profile_id == "openai-gpt"
            else env_base
        )
        base_url = (
            profile.base_url_override
            if profile.base_url_override is not None and (profile.base_url_override.strip() or not profile.builtin)
            else env_base
        )
        if profile.provider == "ollama":
            return (base_url or "http://127.0.0.1:11434").strip(), ""
        if profile.profile_id == "openai-gpt":
            base_url = base_url or settings.llm_base_url
        api_key = profile.api_key_override
        if api_key is None:
            override_url = (profile.base_url_override or "").strip()
            if override_url and url_origin(override_url) != url_origin(effective_env_base):
                api_key = ""
            elif profile.profile_id == "openai-gpt":
                api_key = env_key or settings.llm_api_key
            else:
                api_key = env_key
        return base_url.strip(), api_key.strip()

    def _is_configured(self, item: ModelProfile) -> bool:
        base_url, api_key = self._credentials(item)
        if item.provider == "ollama":
            return bool(base_url)
        return bool(base_url and api_key and item.model.strip())

    def list_profiles(self) -> list[dict[str, str | bool]]:
        return [
            {
                "id": item.profile_id,
                "label": item.label,
                "model": item.model,
                "configured": self._is_configured(item),
            }
            for item in self.profiles.values()
            if item.enabled
        ]

    def all_profile_views(self) -> list[dict[str, Any]]:
        saved = _read_dotenv(_effective_env_file())
        rows: list[dict[str, Any]] = []
        for item in self.profiles.values():
            base_url, api_key = self._credentials(item)
            if item.provider == "ollama":
                env_base = (
                    (os.environ[item.base_url_env] if item.base_url_env in os.environ else saved.get(item.base_url_env) or "")
                    if item.base_url_env else ""
                )
                default_base_url = (env_base or "http://127.0.0.1:11434").strip() if item.builtin else ""
            else:
                env_base = (
                    (os.environ[item.base_url_env] if item.base_url_env in os.environ else saved.get(item.base_url_env) or "")
                    if item.base_url_env else ""
                )
                if item.profile_id == "openai-gpt":
                    env_base = env_base or settings.llm_base_url
                default_base_url = env_base.strip() if item.builtin else ""
            rows.append({
                "id": item.profile_id,
                "label": item.label,
                "provider": item.provider,
                "model": item.model,
                "base_url": base_url,
                "default_base_url": default_base_url,
                "enabled": item.enabled,
                "builtin": item.builtin,
                "configured": self._is_configured(item),
                "api_key_configured": False if item.provider == "ollama" else bool(api_key),
            })
        return rows

    def validate_profile_configured(self, profile_id: str | None = None) -> None:
        """Validate profile credentials without instantiating HTTP clients."""
        selected = profile_id or self.default_profile
        if selected not in self.profiles:
            raise ConfigError(f"未知模型档案：{selected}")
        profile = self.profiles[selected]
        if not profile.enabled:
            raise ConfigError(f"模型档案 {selected} 已停用")
        if profile.provider == "ollama":
            base_url, _ = self._credentials(profile)
            if not base_url:
                raise ConfigError(f"模型档案 {selected} 缺少配置：Base URL")
            if not is_local_model_url(base_url):
                try:
                    _validate_public_or_loopback_url(base_url, f"{selected}.base_url", allow_query=False)
                except (ValueError, TypeError) as error:
                    raise ConfigError(f"模型档案 {selected} 地址不合法：{error}") from error
            return
        if os.getenv("AGENT_LLM_GATEWAY_ENABLED") == "1" and self._is_gateway_managed_profile(profile):
            with self._instance_lock():
                if self._gateway is None:
                    from agent.llm.gateway import build_gateway

                    try:
                        self._gateway = build_gateway(GATEWAY_FILE)
                    except ValueError as error:
                        raise ConfigError("模型网关未配置可用端点") from error
                gateway = self._gateway
            endpoints = getattr(gateway, "endpoints", None)
            if endpoints is None or any(getattr(ep, "model", None) == profile.model for ep in endpoints):
                return
        base_url, api_key = self._credentials(profile)
        missing = [
            name for name, value in (
                (profile.base_url_env or "Base URL", base_url),
                (profile.api_key_env or "API Key", api_key),
            )
            if not value
        ]
        if missing:
            raise ConfigError(f"模型档案 {selected} 缺少配置：{', '.join(missing)}")
        if not is_local_model_url(base_url):
            try:
                _validate_public_or_loopback_url(base_url, f"{selected}.base_url", allow_query=False)
            except (ValueError, TypeError) as error:
                raise ConfigError(f"模型档案 {selected} 地址不合法：{error}") from error

    def pick(
        self, task: str = "default", *, profile_id: str | None = None
    ) -> tuple[LLMProvider, str]:
        del task  # No automatic task/role routing.
        selected = profile_id or self.default_profile
        if selected not in self.profiles:
            raise ConfigError(f"未知模型档案：{selected}")
        profile = self.profiles[selected]
        if not profile.enabled:
            raise ConfigError(f"模型档案 {selected} 已停用")
        if profile.provider == "ollama":
            base_url = self._credentials(profile)[0]
            if not base_url:
                raise ConfigError(f"模型档案 {selected} 缺少配置：Base URL")
            if not is_local_model_url(base_url):
                try:
                    _validate_public_or_loopback_url(base_url, f"{selected}.base_url", allow_query=False)
                except (ValueError, TypeError) as error:
                    raise ConfigError(f"模型档案 {selected} 地址不合法：{error}") from error
            with self._instance_lock():
                if selected not in self._providers:
                    from agent.llm.ollama import OllamaProvider

                    self._providers[selected] = OllamaProvider(
                        base_url=base_url, timeout_s=settings.ollama_acting_timeout_s,
                        context_tokens=settings.ollama_context_tokens,
                        max_output_tokens=min(settings.ollama_max_output_tokens, settings.ollama_context_tokens // 2),
                        adaptive_output_tokens=settings.ollama_adaptive_output_enabled,
                    )
                return self._providers[selected], profile.model
        if os.getenv("AGENT_LLM_GATEWAY_ENABLED") == "1" and self._is_gateway_managed_profile(profile):
            with self._instance_lock():
                if self._gateway is None:
                    from agent.llm.gateway import build_gateway

                    try:
                        self._gateway = build_gateway(GATEWAY_FILE)
                    except ValueError as error:
                        raise ConfigError("模型网关未配置可用端点") from error
                gateway = self._gateway
            endpoints = getattr(gateway, "endpoints", None)
            if endpoints is None or any(getattr(ep, "model", None) == profile.model for ep in endpoints):
                return gateway, profile.model
        base_url, api_key = self._credentials(profile)
        missing = [
            name for name, value in (
                (profile.base_url_env or "Base URL", base_url),
                (profile.api_key_env or "API Key", api_key),
            )
            if not value
        ]
        if missing:
            raise ConfigError(f"模型档案 {selected} 缺少配置：{', '.join(missing)}")
        if not is_local_model_url(base_url):
            try:
                _validate_public_or_loopback_url(base_url, f"{selected}.base_url", allow_query=False)
            except (ValueError, TypeError) as error:
                raise ConfigError(f"模型档案 {selected} 地址不合法：{error}") from error
        with self._instance_lock():
            if selected not in self._providers:
                compatibility = (
                    {"disable_thinking": True, "supports_forced_tool_choice": False}
                    if selected == "glm-4.7-flash" else {}
                )
                if selected == "deepseek-chat":
                    compatibility["prefer_json_regeneration"] = True
                self._providers[selected] = OpenAICompatProvider(
                    base_url=base_url,
                    api_key=api_key,
                    timeout_s=max(settings.llm_timeout_s, settings.llm_generation_timeout_s),
                    disable_thinking_on_forced_tool=selected == "deepseek-chat",
                    **compatibility,
                )
            return self._providers[selected], profile.model

    def pick_cloud_fallback(self, primary_profile: str) -> tuple[LLMProvider, str, str] | None:
        """Choose one configured cloud profile for a failed local inference run."""
        primary = self.profiles.get(primary_profile)
        if primary is None or primary.provider != "ollama":
            return None
        saved = _read_dotenv(_effective_env_file())
        requested = (
            os.environ["AGENT_LLM_FALLBACK_PROFILE"]
            if "AGENT_LLM_FALLBACK_PROFILE" in os.environ
            else saved.get("AGENT_LLM_FALLBACK_PROFILE")
        )
        if requested:
            candidates = [requested]
        else:
            builtin_order = ["deepseek-chat", "glm-4.7-flash", "openai-gpt"]
            extra_cloud = [
                pid
                for pid, prof in self.profiles.items()
                if pid not in builtin_order and prof.enabled and prof.provider != "ollama"
            ]
            candidates = [*builtin_order, *extra_cloud]
        for candidate in candidates:
            if not candidate or candidate == primary_profile or candidate not in self.profiles:
                continue
            profile = self.profiles[candidate]
            if not profile.enabled or profile.provider == "ollama":
                continue
            base_url, api_key = self._credentials(profile)
            if base_url and api_key:
                try:
                    provider, model = self.pick(profile_id=candidate)
                except ConfigError as err:
                    log.warning("Skipping invalid cloud fallback profile %s: %s", candidate, err)
                    continue
                return provider, model, candidate
        return None


    async def aclose(self) -> None:
        """Best-effort close of cached provider and gateway HTTP clients."""
        with self._instance_lock():
            providers = list(self._providers.values())
            self._providers.clear()
            gateway = self._gateway
            self._gateway = None
        if gateway is not None:
            for endpoint in getattr(gateway, "endpoints", None) or ():
                ep_provider = getattr(endpoint, "provider", None)
                if ep_provider is not None:
                    providers.append(ep_provider)
        for provider in providers:
            client = getattr(provider, "_client", None)
            if client is None:
                continue
            for method_name in ("aclose", "close"):
                closer = getattr(client, method_name, None)
                if callable(closer):
                    try:
                        res = closer()
                        if asyncio.iscoroutine(res):
                            await res
                    except Exception as exc:  # noqa: BLE001
                        log.debug("provider client close failed: %s", exc)
                    break


_ROUTER_LOCK = threading.RLock()
_router: ModelRouter | None = None
_public_router: ModelRouter | None = None
_RETIRED_ROUTERS: list[ModelRouter] = []


def get_router(*, auth_mode: str | None = None) -> ModelRouter:
    """获取进程级 Router 单例。"""
    global _router, _public_router
    with _ROUTER_LOCK:
        mode = auth_mode or effective_auth_mode()
        if mode == "public":
            if _public_router is None:
                _public_router = ModelRouter(auth_mode="public")
            return _public_router
        if _router is None or getattr(_router, "_auth_mode", "private") != mode:
            if _router is not None and (_router._providers or _router._gateway is not None or getattr(_router, "_active_leases", 0) > 0):
                _RETIRED_ROUTERS.append(_router)
            _router = ModelRouter(auth_mode=mode)
        return _router


def reset_router() -> None:
    """重置进程级 Router 单例，延迟至空闲时再关闭旧 HTTP 客户端以避免打断在途请求。"""
    global _router, _public_router
    with _ROUTER_LOCK:
        for old in (_router, _public_router):
            if old is not None and (old._providers or old._gateway is not None or getattr(old, "_active_leases", 0) > 0):
                _RETIRED_ROUTERS.append(old)
        _router = None
        _public_router = None


def acquire_router_lease(router: Any) -> None:
    with _ROUTER_LOCK:
        if router is not None and hasattr(router, "_active_leases"):
            router._active_leases += 1


def release_router_lease(router: Any) -> None:
    with _ROUTER_LOCK:
        if router is not None and hasattr(router, "_active_leases"):
            router._active_leases = max(0, router._active_leases - 1)


@contextmanager
def router_lease(router: Any) -> Iterator[None]:
    """Track an active in-flight consumer so retired HTTP clients stay open until drained."""
    acquire_router_lease(router)
    try:
        yield
    finally:
        release_router_lease(router)


def has_retired_routers() -> bool:
    with _ROUTER_LOCK:
        return bool(_RETIRED_ROUTERS)


def pop_idle_retired_routers() -> list[ModelRouter]:
    """Pop retired routers with no active leases synchronously under caller lock."""
    with _ROUTER_LOCK:
        idle: list[ModelRouter] = []
        busy: list[ModelRouter] = []
        for router in _RETIRED_ROUTERS:
            if getattr(router, "_active_leases", 0) > 0:
                busy.append(router)
            else:
                idle.append(router)
        _RETIRED_ROUTERS[:] = busy
        return idle


async def aclose_routers(routers: list[ModelRouter]) -> None:
    if not routers:
        return
    await asyncio.gather(*(router.aclose() for router in routers), return_exceptions=True)


async def aclose_retired_routers() -> None:
    """Close retired router HTTP clients that have no active in-flight leases."""
    pending = pop_idle_retired_routers()
    await aclose_routers(pending)


def build_run_provider(
    trace: Any, *, profile_id: str | None = None, model: str | None = None,
    wrap: Callable[[LLMProvider], LLMProvider] | None = None,
) -> tuple[LLMProvider, str, str]:
    router = get_router()
    selected_profile = profile_id or router.default_profile
    primary, selected_model = router.pick(profile_id=selected_profile)
    selected_model = model or selected_model
    provider = wrap(primary) if wrap else primary
    if settings.model_fallback_enabled and getattr(primary, "name", "") == "ollama":
        fallback = router.pick_cloud_fallback(selected_profile)
        if fallback is not None:
            from agent.llm.fallback import LocalCloudFallbackProvider

            cloud, cloud_model, cloud_profile = fallback
            provider = LocalCloudFallbackProvider(
                provider, selected_model, wrap(cloud) if wrap else cloud,
                cloud_model, cloud_profile, trace,
            )
    return provider, selected_model, selected_profile
