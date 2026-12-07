"""Stage 2 工具装配入口。"""

from dataclasses import replace
from importlib import import_module
from typing import Any

from agent.config import settings
from agent.integrations.mcp import (
    MCPGateway,
    _disabled_mcp_aliases,
    load_server_configs,
)
from agent.integrations.providers import (
    MemoryProviderCache,
    ProviderRouter,
    RoutedToolProvider,
    SQLiteRateLimiter,
)
from agent.integrations.registry import (
    NativeToolProvider,
    ToolProvider,
    UnifiedRegistry,
)
from agent.operations.flags import FeatureFlags
from agent.schemas import ToolSpec


def _load_native_tools() -> None:
    """导入模块以触发 native_tool 装饰器注册。"""

    import_module("agent.tools_local.compute")
    import_module("agent.tools_local.control")
    import_module("agent.tools_local.planning")


_load_native_tools()


class _GatewayProvider:
    def __init__(self, gateway: MCPGateway, limiter: SQLiteRateLimiter):
        self._gateway = gateway
        self._limiter = limiter

    def specs(self):
        return self._gateway.specs()

    async def refresh_discovery(self) -> None:
        await self._gateway.refresh_discovery()

    async def call(self, spec, args):
        alias = (spec.namespace or spec.external_name.split("__", 1)[0]).strip().lower()
        if alias in _disabled_mcp_aliases():
            return {
                "ok": False,
                "tool": spec.external_name,
                "error": {"code": "MCP_DISABLED", "message": f"MCP Server {alias} 已禁用", "retryable": False},
            }
        await self._limiter.acquire(spec.namespace or spec.external_name.split("__", 1)[0])
        result = await self._gateway.call(spec, args)
        return result


def _amap_specs() -> list[ToolSpec]:
    return [
        ToolSpec(
            external_name="data__amap_geocode",
            kind="native",
            namespace="data",
            real_name="geo",
            capability="geo",
            side_effect="read",
            description="使用高德 POI 搜索优先核验具体景点、入口或车站；必须提供完整地点名和城市。多候选须消歧，景点不能用同名公交站替代。",
            parameters={
                "type": "object",
                "properties": {
                    "address": {"type": "string", "minLength": 1},
                    "city": {"type": "string"},
                },
                "required": ["address", "city"],
                "additionalProperties": False,
            },
            timeout_s=15,
            max_result_chars=4_000,
        ),
        ToolSpec(
            external_name="data__amap_route",
            kind="native",
            namespace="data",
            real_name="route",
            capability="route",
            side_effect="read",
            description=(
                "使用高德 Web 服务规划两个已核实坐标之间的公共交通、步行、驾车或骑行路线。"
                "transit 必须提供城市名；路线时间为查询时估算，不代表实时交通保证。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "起点经度,纬度"},
                    "destination": {"type": "string", "description": "终点经度,纬度"},
                    "mode": {
                        "type": "string",
                        "enum": ["transit", "walking", "driving", "cycling"],
                    },
                    "city": {"type": "string", "description": "公交/地铁规划城市名（mode 为 transit 时必填，如「杭州」）"},
                },
                "required": ["origin", "destination", "mode"],
                "additionalProperties": False,
            },
            timeout_s=15,
            max_result_chars=8_000,
        ),
        ToolSpec(
            external_name="data__amap_poi_search",
            kind="native",
            namespace="data",
            real_name="poi_search",
            capability="poi",
            side_effect="read",
            description="使用高德关键词/分类搜索城市内真实景点、博物馆或美食地标（含区域、评分与精确坐标）。",
            parameters={
                "type": "object",
                "properties": {
                    "keywords": {"type": "string", "minLength": 1, "description": "搜索关键词，如「景点」「博物馆」「地道美食」"},
                    "city": {"type": "string", "minLength": 1, "description": "城市名，如「成都」"},
                    "category": {"type": "string", "description": "可选分类：景点/美食/住宿/休闲/博物馆"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 15, "description": "返回结果数量上限"},
                },
                "required": ["keywords", "city"],
                "additionalProperties": False,
            },
            timeout_s=15,
            max_result_chars=8_000,
        ),
    ]


async def _default_data_tools() -> tuple[ProviderRouter, list[ToolSpec], FeatureFlags, str] | None:
    flight_enabled = bool(
        getattr(settings, "amadeus_enabled", True)
        and settings.amadeus_api_key
        and settings.amadeus_api_secret
        and settings.amadeus_environment == "production"
    )
    guide_enabled = bool(getattr(settings, "guide_search_enabled", True))
    amap_enabled = bool(getattr(settings, "amap_enabled", True) and settings.amap_api_key.strip())
    flyai_active = bool(getattr(settings, "flyai_enabled", True) and str(getattr(settings, "flyai_api_key", "") or "").strip())
    if not amap_enabled and not flight_enabled and not guide_enabled and not flyai_active:
        return None
    from agent.maps.provider import AMapProvider
    from agent.operations.flags import Flag, MemoryFlagStore

    limiter = SQLiteRateLimiter(
        settings.external_rate_limit_db,
        min_interval_s=settings.external_rate_limit_s,
    )
    flags = FeatureFlags(MemoryFlagStore())
    # The provider is opt-in through a locally supplied API key.
    await flags.set(Flag("provider_routing", enabled=True, rollout_pct=100))
    providers: dict[str, list[Any]] = (
        {
            capability: [AMapProvider(capability, settings.amap_api_key, limiter)]
            for capability in ("geo", "route", "poi")
        }
        if amap_enabled
        else {}
    )
    specs = _amap_specs() if amap_enabled else []
    if guide_enabled:
        from agent.integrations.guide_search import (
            GuideSearchProvider,
            guide_search_spec,
        )

        providers["search"] = [GuideSearchProvider(limiter=limiter)]
        specs.append(guide_search_spec())
    if flight_enabled:
        from agent.integrations.flights import AmadeusFlightProvider
        from agent.integrations.quotes import quote_tool_specs

        providers["flight_quote"] = [AmadeusFlightProvider()]
        flight_spec = replace(quote_tool_specs()[0],
            description="查询授权 Amadeus 生产源机票报价；origin/destination 必须为实际3位大写IATA代码，禁止猜测机场。返回全体成人本次查询总额，非已出票或锁价。",
            timeout_s=30,
        )
        specs.append(flight_spec)
    if getattr(settings, "flyai_enabled", True) and str(getattr(settings, "flyai_api_key", "") or "").strip():
        from agent.integrations.flyai import (
            CAPABILITY_FLIGHT,
            CAPABILITY_HOTEL,
            CAPABILITY_POI,
            FlyAIProvider,
            flyai_specs,
            resolve_flyai_command,
        )

        if resolve_flyai_command() is not None:
            for cap in (CAPABILITY_FLIGHT, CAPABILITY_HOTEL, CAPABILITY_POI):
                providers[cap] = [FlyAIProvider(cap, limiter=limiter)]
            specs.extend(flyai_specs())
    if not specs:
        return None
    return ProviderRouter(providers, MemoryProviderCache()), specs, flags, "local"


async def build_registry(
    memory: Any = None,
    plan: Any = None,
    artifacts: Any = None,
    *,
    data_router: ProviderRouter | None = None,
    data_specs: list[ToolSpec] | None = None,
    feature_flags: FeatureFlags | None = None,
    tenant_id: str | None = None,
    auth_mode: str | None = None,
) -> tuple[UnifiedRegistry, MCPGateway]:
    """建立注册表；显式注入的数据工具须经过租户旗标，Gateway 由调用方关闭。"""

    default_data = (
        await _default_data_tools()
        if data_router is None and data_specs is None and feature_flags is None
        else None
    )
    if default_data is not None:
        data_router, data_specs, feature_flags, tenant_id = default_data
    data_provider: RoutedToolProvider | None = None
    if data_router is not None or data_specs is not None:
        if data_router is None or not data_specs or feature_flags is None or not tenant_id:
            raise ValueError("data tools require router, specs, flags and tenant_id")
        if await feature_flags.is_on("provider_routing", tenant_id=tenant_id):
            data_provider = RoutedToolProvider(data_router, data_specs, feature_flags, tenant_id)

    limiter = SQLiteRateLimiter(
        settings.external_rate_limit_db,
        min_interval_s=settings.external_rate_limit_s,
    )
    if auth_mode is None:
        configs = load_server_configs()
    else:
        try:
            configs = load_server_configs(auth_mode=auth_mode)
        except TypeError:
            configs = load_server_configs()
    gateway = await MCPGateway(configs).__aenter__()
    dependencies = {"memory": memory, "plan": plan, "artifacts": artifacts}
    providers: list[ToolProvider] = [
        NativeToolProvider(dependencies),
        _GatewayProvider(gateway, limiter),
    ]
    if data_provider is not None:
        providers.append(data_provider)
    if settings.diandian_enabled:
        from agent.integrations.diandian import DiandianProvider, resolve_command

        command = resolve_command()
        if command:
            providers.append(DiandianProvider(command, limiter, profile=settings.diandian_opencli_profile))
    try:
        return UnifiedRegistry(providers), gateway
    except BaseException:
        await gateway.__aexit__(None, None, None)
        raise
