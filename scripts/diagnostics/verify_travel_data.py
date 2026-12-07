"""Bounded live acceptance on copies of saved itineraries; never edits runs."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.integrations.evidence import restore_envelope
from agent.integrations.setup import build_registry
from agent.maps.enrichment import complete_map_evidence


def saved_examples(root: Path, destinations: list[str]) -> list[tuple[Path, dict[str, Any]]]:
    selected = []
    files = sorted(root.glob("*.itinerary.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    for destination in destinations:
        for path in files:
            raw = json.loads(path.read_text(encoding="utf-8"))
            name = str(raw.get("request_summary", {}).get("destination", ""))
            if destination in name:
                selected.append((path, raw))
                break
    return selected


def coverage(raw: dict[str, Any]) -> dict[str, Any]:
    places = raw.get("map_places", [])
    requirements = raw.get("transport_coverage", [])
    routes = raw.get("transport", [])
    return {
        "places": len(places),
        "located_places": sum(bool(place.get("geo")) for place in places),
        "pending_places": raw.get("map_pending", []),
        "required_legs": sum(leg.get("status") != "not_required" for leg in requirements),
        "not_required_legs": sum(leg.get("status") == "not_required" for leg in requirements),
        "verified_legs": sum(leg.get("status") == "verified" for leg in requirements),
        "routes_with_geometry": sum(bool(leg.get("route_geometry")) for leg in routes),
        "routes_with_duration": sum(isinstance(leg.get("duration_min"), (float, int)) for leg in routes),
        "routes_with_fare": sum(isinstance(leg.get("fare_cny"), (float, int)) for leg in routes),
        "pending": [{key: leg.get(key) for key in ("from_name", "to_name", "reason")} for leg in requirements if leg.get("status") not in {"verified", "not_required"}],
    }


async def verify(args: argparse.Namespace) -> dict[str, Any]:
    report: dict[str, Any] = {"checked_at": datetime.now(UTC).isoformat(), "model_calls": 0, "runs_modified": False, "destinations": []}
    registry, gateway = await build_registry()
    try:
        report["services"] = gateway.server_status()
        report["tools"] = [spec.external_name for spec in registry.specs()]
        report["startup_errors"] = {alias: type(error).__name__ for alias, error in gateway._worker_errors.items()}
        for path, raw in saved_examples(Path("runs"), args.destinations):
            message_path = path.with_name(path.name.removesuffix(".itinerary.json") + ".messages.json")
            stored = json.loads(message_path.read_text(encoding="utf-8")) if message_path.is_file() else []
            messages: list[dict[str, Any]] = stored if isinstance(stored, list) else stored.get("messages", [])
            for message in messages:
                if message.get("role") == "tool":
                    envelope = await restore_envelope(json.loads(message["content"]))
                    message["content"] = json.dumps(envelope, ensure_ascii=False)
            initial_count = len(messages)
            calls_executed = 0

            async def execute(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
                nonlocal calls_executed
                results = []
                for call in calls:
                    calls_executed += 1
                    function = call["function"]
                    content = await registry.execute(function["name"], json.loads(function["arguments"]))
                    envelope = await restore_envelope(json.loads(content))
                    results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(envelope, ensure_ascii=False)})
                return results

            row: dict[str, Any] = {"run_id": path.name.removesuffix(".itinerary.json"), "destination": raw["request_summary"]["destination"], "before": coverage(raw)}
            try:
                completed = await complete_map_evidence(raw, messages, execute, timeout_s=args.timeout, max_calls=args.max_calls)
                row["after"] = coverage(completed)
                row["tool_calls"] = calls_executed
                row["tool_errors"] = [json.loads(message["content"]).get("error", {}).get("code") for message in messages[initial_count:] if message["role"] == "tool" and not json.loads(message["content"]).get("ok")]
                (args.output.parent / (row["run_id"] + ".verified.json")).write_text(json.dumps(completed, ensure_ascii=False, indent=2), encoding="utf-8")
            except (ValueError, TypeError, OSError, TimeoutError) as error:
                row["error_type"] = type(error).__name__
            report["destinations"].append(row)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        await gateway.__aexit__(None, None, None)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destinations", nargs="+", default=["上海", "杭州", "西安", "桂林", "九寨沟", "大理"])
    parser.add_argument("--timeout", type=float, default=45)
    parser.add_argument("--max-calls", type=int, default=18)
    parser.add_argument("--output", type=Path, default=Path("artifacts/review-20261020/map-live.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = asyncio.run(verify(args))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(args.output), "destinations": len(report["destinations"]), "services": report["services"]}, ensure_ascii=False))
    if report.get("startup_errors") or not report.get("destinations"):
        return 1
    for row in report["destinations"]:
        if row.get("error_type") or row.get("tool_errors"):
            return 1
        after = row.get("after") or {}
        if after.get("pending") or after.get("pending_places"):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
