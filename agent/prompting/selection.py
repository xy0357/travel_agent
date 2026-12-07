"""按需求与计划选择可用工具。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agent.config import settings

if TYPE_CHECKING:
    from agent.integrations.registry import UnifiedRegistry


_CONTROL_TOOLS = {
    "local__submit_answer",
    "local__validate_itinerary",
    "local__revise_answer",
}


_PROMPT_TOOL_ALIASES = {
    "rednote__search_notes": ("小红书", "rednote", "red note"),
}


_CAPABILITY_ORDER = (
    "geo",
    "weather",
    "route",
    "poi",
    "rail",
    "flight",
    "search",
    "validate",
    "compute",
    "social",
    "research",
    "air_quality",
    "map",
    "transport",
)


def effective_tool_capability(name: str, default: str = "") -> str:
    """Normalize coarse MCP categories into the Stage 5 planning capabilities."""

    if name.startswith("open_meteo__"):
        suffix = name.removeprefix("open_meteo__")
        if suffix == "geocoding":
            return "geo"
        if "weather" in suffix or "forecast" in suffix:
            return "weather"
    if name.startswith("rednote__") and "search" in name:
        return "search"
    if name == "data__amap_geocode":
        return "geo"
    if name == "data__amap_poi_search":
        return "poi"
    if name == "data__amap_route":
        return "route"
    if name == "data__guide_search":
        return "search"
    if name == "data__flyai_flights":
        return "flight"
    if name == "data__flyai_hotels":
        return "hotel"
    if name == "data__flyai_poi":
        return "poi"
    if name == "data__flight_quotes":
        return "flight"
    if name.startswith("osm__"):
        suffix = name.removeprefix("osm__")
        if suffix in {
            "routeDistance",
            "route_details",
            "distance_matrix",
            "optimize_trip",
        }:
            return "route"
        if suffix in {"place_details", "find_nearby_places"}:
            return "poi"
        if suffix in {"geocode", "search_places", "reverse_geocode"}:
            return "geo"
    if name == "local__read_artifact":
        return "search"
    if name in {"local__date_math", "local__validate_itinerary"}:
        return "validate"
    if name == "local__calculate":
        return "compute"
    return default


def infer_intent_capabilities(query: str) -> set[str]:
    """Provide a deterministic fallback when planner output has no steps."""

    text = query.lower()
    if any(word in text for word in ("计算", "合计", "总价", "多少钱")) and not any(
        word in text
        for word in (
            "机票",
            "飞机",
            "航班",
            "高铁",
            "火车",
            "车票",
            "交通",
            "旅行",
            "行程",
        )
    ):
        return {"compute"}

    capabilities = {"geo", "poi"}
    if any(word in text for word in ("天气", "温度", "降雨", "空气")):
        capabilities.update({"weather", "geo"})
    if any(
        word in text
        for word in ("交通", "路线", "怎么去", "出发", "地铁", "公交", "打车")
    ):
        capabilities.update({"route", "rail", "geo"})
    if any(word in text for word in ("高铁", "火车", "车次", "12306")):
        capabilities.add("rail")
    if any(word in text for word in ("机票", "飞机", "航班", "航空")):
        capabilities.add("flight")
    if any(word in text for word in ("攻略", "评价", "小红书", "餐厅", "美食", "搜索", "联网", "官网")):
        capabilities.add("search")
    if capabilities == {"geo", "poi"}:
        capabilities.update({"route", "weather", "search"})
    return capabilities


def capabilities_for_plan(plan: Any, query: str) -> set[str]:
    """Return stable capabilities from a plan, with a query-based fallback."""

    capabilities = {
        str(step.capability)
        for step in getattr(plan, "steps", []) or []
        if getattr(step, "capability", "")
    }
    return capabilities or infer_intent_capabilities(query)


def pick_tool_names(
    registry: UnifiedRegistry,
    intent_capabilities: set[str],
    extra_always: list[str] | None = None,
    max_tools: int | None = None,
) -> list[str]:
    """Pick a deterministic, capability-matched tool set.

    Native tools remain available because they implement local control and
    validation. MCP tools are balanced across requested capabilities before
    filling remaining slots in stable name order.
    """

    specs = registry.specs()
    known_names = {spec.external_name for spec in specs}
    always = {
        spec.external_name
        for spec in specs
        if (spec.kind == "native" and spec.namespace != "data")
        or spec.external_name in _CONTROL_TOOLS
    }
    always.update(name for name in extra_always or [] if name in known_names)

    capabilities = set(intent_capabilities)
    all_capabilities = "*" in capabilities
    candidates = [
        spec
        for spec in specs
        if (spec.kind == "mcp" or spec.namespace == "data")
        and spec.external_name != "data__diandian_ask"
        and (
            all_capabilities
            or effective_tool_capability(spec.external_name, spec.capability)
            in capabilities
        )
    ]
    limit = settings.mcp_max_tools_per_intent if max_tools is None else max_tools
    limit = max(0, limit)

    selected_external: list[str] = []
    used: set[str] = set()
    for capability in _ordered_capabilities(capabilities):
        first = next(
            (
                spec
                for spec in candidates
                if spec.external_name not in used
                and effective_tool_capability(spec.external_name, spec.capability)
                == capability
            ),
            None,
        )
        if first is not None and len(selected_external) < limit:
            selected_external.append(first.external_name)
            used.add(first.external_name)

    for spec in candidates:
        if len(selected_external) >= limit:
            break
        if spec.external_name not in used:
            selected_external.append(spec.external_name)
            used.add(spec.external_name)
    return sorted((always | set(selected_external)) - {"data__diandian_ask"})


def explicitly_requested_tool_names(query: str, tool_names: list[str]) -> set[str]:
    """Find tools explicitly named by the user, including known product aliases."""

    normalized_query = query.casefold()
    requested = {name for name in tool_names if name.casefold() in normalized_query}
    for name, aliases in _PROMPT_TOOL_ALIASES.items():
        if name in tool_names and any(
            alias.casefold() in normalized_query for alias in aliases
        ):
            requested.add(name)
    return requested


def _ordered_capabilities(capabilities: set[str]) -> list[str]:
    ordered = [item for item in _CAPABILITY_ORDER if item in capabilities]
    ordered.extend(sorted(capabilities - set(ordered) - {"*"}))
    return ordered
