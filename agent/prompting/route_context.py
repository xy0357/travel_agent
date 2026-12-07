"""Restore bounded route semantics only in the copied model request view."""

import json
from copy import deepcopy
from typing import Any

from agent.itinerary.evidence import _amap_artifact
from agent.json_arguments import strict_json_loads
from agent.prompting.metrics import estimate_tokens

MAX_ROUTE_VIEW_CHARS = 16_000


def _without_geometry(value: Any, *, encoded_data: bool = False) -> Any:
    if encoded_data and isinstance(value, str):
        try:
            decoded = strict_json_loads(value)
        except ValueError:
            return value
        projected = _without_geometry(decoded)
        return json.dumps(projected, ensure_ascii=False) if projected != decoded else value
    if isinstance(value, dict):
        return {key: _without_geometry(child, encoded_data=key == "data")
                for key, child in value.items() if key != "geometry"}
    if isinstance(value, list):
        return [_without_geometry(child) for child in value]
    return value


def _route_data(text: str) -> Any:
    value = strict_json_loads(text)
    encoded = isinstance(value, str)
    route = strict_json_loads(value) if encoded else value
    if not isinstance(route, dict) or route.get("mode") not in {"transit", "walking", "driving", "cycling"}:
        return None
    routes = route.get("routes")
    if not isinstance(routes, list) or not routes or any(
        not isinstance(item, dict) or not {"duration_s", "distance_m"} <= item.keys()
        for item in routes
    ):
        return None
    projected = _without_geometry(route)
    return json.dumps(projected, ensure_ascii=False) if encoded else projected


def project_route_context(messages: list[dict[str, Any]], *, max_tokens: int) -> list[dict[str, Any]]:
    """Keep each semantic result whole, or retain its original artifact summary."""
    view = deepcopy(messages)
    remaining = max_tokens
    for index, message in enumerate(view):
        if message.get("role") != "tool":
            continue
        try:
            envelope = strict_json_loads(message.get("content") or "{}")
            if not isinstance(envelope, dict) or envelope.get("ok") is not True or envelope.get("tool") != "data__amap_route":
                continue
            meta = envelope.get("meta")
            if not isinstance(meta, dict) or meta.get("truncated") != "externalized" or not isinstance(meta.get("ref"), str):
                continue
            original = _amap_artifact(meta["ref"])
            data = _route_data(original) if original is not None else None
            if data is None:
                continue
            content = json.dumps({**envelope, "data": data}, ensure_ascii=False)
            if len(content) > MAX_ROUTE_VIEW_CHARS:
                continue
            projected = {**message, "content": content}
            tokens = estimate_tokens(json.dumps(projected, ensure_ascii=False))
            if tokens > remaining:
                continue
        except (OSError, ValueError, TypeError, RecursionError):
            continue
        view[index] = projected
        remaining -= tokens
    return view
