"""Read-only live hotel acceptance through the production registry, no model."""

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.config import settings
from agent.integrations.evidence import EvidenceExecutor
from agent.integrations.hotels import search_hotels, select_hotel
from agent.integrations.mcp import MCPGateway, load_server_configs
from agent.integrations.providers import SQLiteRateLimiter
from agent.integrations.registry import UnifiedRegistry
from agent.integrations.setup import _GatewayProvider
from agent.maps.provider import AMapProvider

DEFAULT_OUTPUT = Path("artifacts/journey-features/hotel-live.json")


def _report(
    status: Literal["success", "query_failed", "not_configured"],
    *,
    output: Path = DEFAULT_OUTPUT,
    **checks: Any,
) -> int:
    report = {
        "status": status,
        "ready": status == "success",
        "checked_at": datetime.now(UTC).isoformat(),
        **checks,
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return {"success": 0, "query_failed": 1, "not_configured": 2}[status]


async def main(*, output: Path = DEFAULT_OUTPUT) -> int:
    configs = [c for c in load_server_configs() if c.alias == "rollinggo"]
    if not configs:
        return _report("not_configured", output=output, reason="RollingGo hotel service is not configured")
    if not settings.amap_api_key.strip():
        return _report("not_configured", output=output, reason="AMap geocoding is not configured")
    limiter = SQLiteRateLimiter(settings.external_rate_limit_db, min_interval_s=settings.external_rate_limit_s)
    anchor = await AMapProvider("geo", settings.amap_api_key, limiter).fetch(address="天府广场", city="成都")
    places = anchor.data if anchor.ok and isinstance(anchor.data, list) else []
    match = next((p for p in places if isinstance(p, dict) and p.get("name") == "天府广场"), None)
    if not match:
        return _report("query_failed", output=output, reason="Landmark not resolved")
    try:
        lng, lat = map(float, str(match.get("location") or "").split(","))
    except ValueError:
        return _report("query_failed", output=output, reason="Landmark coordinates are invalid")
    check_in = (datetime.now(UTC) + timedelta(days=7)).date()
    raw = {
        "request_summary": {
            "destination": "成都",
            "travelers": 2,
            "start_date": str(check_in),
            "end_date": str(check_in + timedelta(days=2)),
        },
        "map_places": [{
            "id": "anchor",
            "name": "天府广场",
            "geo": {"lng": lng, "lat": lat},
            "coordinate_system": "GCJ-02",
            "source": {"kind": "tool", "tool": "data__amap_geocode"},
        }],
        "days": [{"items": [{"title": "天府广场", "kind": "attraction", "place_ids": ["anchor"]}]}],
        "budget_estimate": {"total_cny": 200, "breakdown": [{"item": "餐饮", "amount_cny": 200}]},
    }
    async with MCPGateway(configs) as gateway:
        registry = UnifiedRegistry([_GatewayProvider(gateway, limiter)])
        messages = []
        result = await search_hotels(raw, EvidenceExecutor(registry, messages, limit=4), rooms=1)
    state = result["hotel_search"]
    offers = state["offers"]
    checks = {
        "hotel_status": state["status"],
        "offers": len(offers),
        "read_only_calls": len(messages) // 2,
        "notes": state["notes"],
    }
    if state["status"] != "ready" or not offers:
        return _report("query_failed", output=output, reason="No verifiable hotel offer", **checks)
    first = offers[0]
    try:
        selected = select_hotel(result, first["id"])
    except ValueError:
        return _report("query_failed", output=output, reason="Hotel offer could not be selected", **checks)
    quote = first["quote"]
    return _report(
        "success",
        output=output,
        per_night=quote["amount"],
        quantity=quote["quantity"],
        hotel_total=first["total_reference"],
        budget_total=selected["budget_estimate"]["total_cny"],
        distance_km=first["distance_km"],
        **checks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli_args = parser.parse_args()
    raise SystemExit(asyncio.run(main(output=cli_args.output)))
