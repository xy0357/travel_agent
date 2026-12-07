"""配置加载与校验。Stage 0 只负责环境配置，不包含业务逻辑。"""

import os
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from agent.errors import ConfigError
from agent.paths import data_root, env_file_path, resource_root

PROJECT_ROOT = resource_root()
DATA_ROOT = data_root()


def normalize_proxy_env() -> None:
    """把 NO_PROXY 里的 ``[::1]`` 规范成 ``::1``。

    httpx2 2.13 解析 NO_PROXY 时会把方括号里的 ``:1]`` 当成端口号，抛
    ``invalid literal for int()``，导致所有 HTTP 客户端在发起请求前就崩溃。
    方括号在这里没有语义差别，去掉即可，同时去重保持稳定。
    """
    for key in ("NO_PROXY", "no_proxy"):
        raw = os.environ.get(key)
        if not raw:
            continue
        items: list[str] = []
        for part in raw.split(","):
            item = part.strip().removeprefix("[").removesuffix("]")
            # httpx parses IPv6 CIDR tokens such as ``::1/128`` as a host
            # with an invalid port.  Keep the plain loopback entry and drop
            # the redundant CIDR form; IPv4 CIDRs remain supported.
            if ":" in item and "/" in item:
                continue
            if item and item not in items:
                items.append(item)
        os.environ[key] = ",".join(items)


normalize_proxy_env()


class Settings(BaseSettings):
    """从仓库根目录的 .env 和系统环境变量读取配置。"""

    model_config = SettingsConfigDict(
        env_file=env_file_path(),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    llm_base_url: str = Field("", alias="LLM_BASE_URL")
    llm_api_key: str = Field("", alias="LLM_API_KEY", repr=False)
    llm_timeout_s: float = Field(180.0, gt=0, alias="LLM_TIMEOUT_S")
    # 最终行程提交/修订是一次长结构化生成，实测可超过普通工具调用的 180 秒；
    # 单独放宽，避免把整段研究证据在提交前一刻丢弃。
    llm_generation_timeout_s: float = Field(420.0, gt=0, alias="LLM_GENERATION_TIMEOUT_S")
    ollama_base_url: str = Field("http://127.0.0.1:11434", alias="OLLAMA_BASE_URL")
    ollama_context_tokens: int = Field(65_536, ge=8_192, le=262_144, alias="OLLAMA_CONTEXT_TOKENS")
    model_fallback_enabled: bool = Field(True, alias="AGENT_LLM_FAILURE_FALLBACK_ENABLED")
    model_fallback_max_tokens: int = Field(48_000, ge=1_024, alias="AGENT_LLM_FALLBACK_MAX_TOKENS")
    model_default: str = Field("", alias="AGENT_MODEL_DEFAULT")

    max_steps: int = Field(10, alias="AGENT_MAX_STEPS")
    wall_timeout_s: float = Field(600.0, alias="AGENT_WALL_TIMEOUT_S")
    ollama_generation_timeout_s: float = Field(300.0, gt=0, alias="OLLAMA_GENERATION_TIMEOUT_S")
    ollama_acting_timeout_s: float = Field(225.0, gt=0, alias="OLLAMA_ACTING_TIMEOUT_S")
    ollama_repair_timeout_s: float = Field(120.0, gt=0, alias="OLLAMA_REPAIR_TIMEOUT_S")
    ollama_research_timeout_s: float = Field(240.0, gt=0, alias="OLLAMA_RESEARCH_TIMEOUT_S")
    ollama_finalization_reserve_s: float = Field(150.0, gt=0, alias="OLLAMA_FINALIZATION_RESERVE_S")
    max_total_tokens: int = Field(360_000, alias="AGENT_MAX_TOTAL_TOKENS")
    temperature: float = Field(0.0, alias="AGENT_TEMPERATURE")
    context_budget: int = Field(128_000, gt=0, alias="AGENT_CONTEXT_BUDGET")
    compact_threshold: float = Field(
        0.75, gt=0, lt=1, alias="AGENT_COMPACT_THRESHOLD"
    )

    memory_enabled: bool = Field(True, alias="MEMORY_ENABLED")
    memory_db_path: str = Field("data/memory.db", alias="MEMORY_DB_PATH")
    memory_inject_budget: int = Field(
        1_200, ge=0, le=1_200, alias="MEMORY_INJECT_BUDGET"
    )
    memory_retention_days: int = Field(180, ge=1, alias="MEMORY_RETENTION_DAYS")

    mcp_config_path: str = Field("config/mcp_servers.yaml", alias="MCP_CONFIG_PATH")
    disabled_mcp_servers: str = Field("", alias="DISABLED_MCP_SERVERS")
    mcp_startup_timeout_s: float = Field(60.0, gt=0, alias="MCP_STARTUP_TIMEOUT_S")
    mcp_max_tools_per_intent: int = Field(8, alias="MCP_MAX_TOOLS_PER_INTENT")
    mcp_max_tools_total: int = Field(40, alias="MCP_MAX_TOOLS_TOTAL")
    api_allowed_hosts: str = Field("", alias="AGENT_ALLOWED_HOSTS")
    auth_mode: Literal["private", "public"] = Field("private", alias="AGENT_AUTH_MODE")
    run_db_path: str = Field("", alias="AGENT_RUN_DB_PATH")
    public_auth_secret: str = Field("", alias="AGENT_PUBLIC_AUTH_SECRET", repr=False)
    trusted_proxy_header: str = Field("", alias="AGENT_TRUSTED_PROXY_HEADER")
    trusted_proxies: str = Field("", alias="AGENT_TRUSTED_PROXIES")

    amap_enabled: bool = Field(True, alias="AMAP_ENABLED")
    amap_api_key: str = Field("", alias="AMAP_API_KEY", repr=False)
    amap_js_api_key: str = Field("", alias="AMAP_JS_API_KEY", repr=False)
    amap_js_security_code: str = Field("", alias="AMAP_JS_SECURITY_CODE", repr=False)
    amadeus_enabled: bool = Field(True, alias="AMADEUS_ENABLED")
    amadeus_api_key: str = Field("", alias="AMADEUS_API_KEY", repr=False)
    amadeus_api_secret: str = Field("", alias="AMADEUS_API_SECRET", repr=False)
    amadeus_environment: str = Field("test", pattern="^(test|production)$", alias="AMADEUS_ENVIRONMENT")
    external_calls_max_per_run: int = Field(80, ge=1, alias="EXTERNAL_CALLS_MAX_PER_RUN")
    amap_calls_max_per_run: int = Field(40, ge=0, alias="AMAP_CALLS_MAX_PER_RUN")
    rednote_calls_max_per_run: int = Field(20, ge=0, alias="REDNOTE_CALLS_MAX_PER_RUN")
    rednote_search_calls_max_per_run: int = Field(5, ge=0, alias="REDNOTE_SEARCH_CALLS_MAX_PER_RUN")
    # 小红书与点点共用同一个常驻 CDP 浏览器（scripts/start_rednote_browser.ps1 建立）。
    # 缺这个字段会让 mcp.py / diandian.py 读取时抛 AttributeError，表现为
    # rednote server 启动失败、所有 rednote 工具未注册（NOT_REGISTERED）。
    rednote_cdp_endpoint: str = Field("", alias="REDNOTE_CDP_ENDPOINT")

    # ---- Ollama 输出预算与修复流程 ----
    # 这些字段曾被误删，导致 settings 读取时 AttributeError：表现为模型调用
    # 直接失败（rednote 未注册、repair 无法启动）。默认值以 .env 现有值为准。
    ollama_adaptive_output_enabled: bool = Field(True, alias="OLLAMA_ADAPTIVE_OUTPUT_ENABLED")
    ollama_max_output_tokens: int = Field(24_576, ge=1_024, le=49_152, alias="OLLAMA_MAX_OUTPUT_TOKENS")
    ollama_tool_output_tokens: int = Field(8_192, ge=1_024, le=49_152, alias="OLLAMA_TOOL_OUTPUT_TOKENS")
    ollama_repair_output_tokens: int = Field(16_384, ge=1_024, le=49_152, alias="OLLAMA_REPAIR_OUTPUT_TOKENS")
    ollama_planning_output_tokens: int = Field(8_192, ge=1_024, le=49_152, alias="OLLAMA_PLANNING_OUTPUT_TOKENS")
    ollama_repair_thinking_timeout_s: float = Field(600.0, ge=0, alias="OLLAMA_REPAIR_THINKING_TIMEOUT_S")
    ollama_repair_fallback_timeout_s: float = Field(300.0, ge=0, alias="OLLAMA_REPAIR_FALLBACK_TIMEOUT_S")
    ollama_repair_max_attempts: int = Field(3, ge=1, alias="OLLAMA_REPAIR_MAX_ATTEMPTS")
    ollama_repair_no_progress_rounds: int = Field(4, ge=1, alias="OLLAMA_REPAIR_NO_PROGRESS_ROUNDS")
    ollama_quality_review_rounds: int = Field(6, ge=0, alias="OLLAMA_QUALITY_REVIEW_ROUNDS")

    diandian_enabled: bool = Field(False, alias="DIANDIAN_ENABLED")
    diandian_opencli_profile: str = Field("", pattern=r"^(?:[A-Za-z0-9_][A-Za-z0-9_.-]{0,63})?$", alias="DIANDIAN_OPENCLI_PROFILE")
    bocha_api_key: str = Field("", alias="BOCHA_API_KEY", repr=False)
    tavily_api_key: str = Field("", alias="TAVILY_API_KEY", repr=False)
    guide_search_enabled: bool = Field(True, alias="GUIDE_SEARCH_ENABLED")
    guide_search_timeout_s: float = Field(12.0, ge=3.0, le=60.0, alias="GUIDE_SEARCH_TIMEOUT_S")
    guide_search_calls_max_per_run: int = Field(10, ge=0, le=30, alias="GUIDE_SEARCH_CALLS_MAX_PER_RUN")
    tavily_monthly_limit: int = Field(1000, ge=0, le=100_000, alias="TAVILY_MONTHLY_LIMIT")
    flyai_api_key: str = Field("", alias="FLYAI_API_KEY", repr=False)
    flyai_enabled: bool = Field(True, alias="FLYAI_ENABLED")
    flyai_daily_limit: int = Field(100, ge=0, le=10_000, alias="FLYAI_DAILY_LIMIT")
    flyai_calls_max_per_run: int = Field(6, ge=0, le=30, alias="FLYAI_CALLS_MAX_PER_RUN")
    flyai_timeout_s: float = Field(25.0, ge=5.0, le=90.0, alias="FLYAI_TIMEOUT_S")
    weather_calls_max_per_run: int = Field(12, ge=0, alias="WEATHER_CALLS_MAX_PER_RUN")
    rail_calls_max_per_run: int = Field(12, ge=0, alias="RAIL_CALLS_MAX_PER_RUN")
    external_rate_limit_s: float = Field(1.0, ge=0, alias="EXTERNAL_RATE_LIMIT_S")
    external_rate_limit_db: str = Field(
        "data/external_rate_limits.sqlite3", alias="EXTERNAL_RATE_LIMIT_DB"
    )
    external_quota_db: str = Field(
        "data/external_quotas.sqlite3", alias="EXTERNAL_QUOTA_DB"
    )
    source_status_db_path: str = Field(
        "data/source_status.sqlite3", alias="SOURCE_STATUS_DB_PATH"
    )
    source_status_retention_days: int = Field(
        30, ge=1, le=365, alias="SOURCE_STATUS_RETENTION_DAYS"
    )

    max_replans: int = Field(2, ge=0, alias="AGENT_MAX_REPLANS")
    max_compactions: int = Field(3, ge=0, alias="AGENT_MAX_COMPACTIONS")
    duplicate_call_threshold: int = Field(
        3, ge=2, alias="AGENT_DUPLICATE_CALL_THRESHOLD"
    )
    no_progress_rounds: int = Field(3, ge=1, alias="AGENT_NO_PROGRESS_ROUNDS")
    plan_step_max_attempts: int = Field(2, ge=1, alias="AGENT_PLAN_STEP_MAX_ATTEMPTS")

    def model_post_init(self, __context: object, /) -> None:
        """Anchor project-owned relative paths to bundle vs writable roots, not the caller's cwd."""
        mcp_value = Path(self.mcp_config_path).expanduser()
        if not mcp_value.is_absolute():
            self.mcp_config_path = str((PROJECT_ROOT / mcp_value).resolve())
        for name in (
            "memory_db_path", "external_rate_limit_db",
            "external_quota_db", "source_status_db_path",
        ):
            value = Path(getattr(self, name)).expanduser()
            if not value.is_absolute():
                setattr(self, name, str((DATA_ROOT / value).resolve()))

    def validate_required(self) -> None:
        """校验 Stage 0 已约定的三个必填变量。"""
        missing = [
            name
            for name, value in {
                "LLM_BASE_URL": self.llm_base_url,
                "LLM_API_KEY": self.llm_api_key,
                "AGENT_MODEL_DEFAULT": self.model_default,
            }.items()
            if not value.strip()
        ]
        if missing:
            raise ConfigError(f"缺少必填配置：{', '.join(missing)}")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
active_auth_mode: ContextVar[Literal["private", "public"] | None] = ContextVar(
    "active_auth_mode",
    default=None,
)


def configured_env(env_name: str, setting_attr: str) -> str:
    """Return process env override when present, falling back to Settings (.env)."""
    if env_name in os.environ:
        return os.environ[env_name].strip()
    return str(getattr(settings, setting_attr, "") or "").strip()


def effective_auth_mode() -> Literal["private", "public"]:
    """Return active auth mode honoring request-scoped and live AGENT_AUTH_MODE overrides."""
    scoped = active_auth_mode.get()
    if scoped in {"private", "public"}:
        return scoped
    raw = os.environ.get("AGENT_AUTH_MODE", "").strip().lower()
    if raw in {"private", "public"}:
        return raw  # type: ignore[return-value]
    return settings.auth_mode
