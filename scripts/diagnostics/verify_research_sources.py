"""Bounded railway and RedNote acceptance with sanitized results and no model."""

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.integrations.evidence import EvidenceExecutor
from agent.integrations.setup import build_registry
from agent.planning.models import PlanStep, TaskPlan
from agent.runtime.guard import RunGuard
from agent.runtime.orchestrator import _run_tool_calls
from agent.runtime.trace import Trace


async def main(*, rednote_only=False, output="artifacts/review-20261020", timeout=240):
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    if rednote_only:
        from agent.integrations.mcp import MCPGateway, load_server_configs
        from agent.integrations.registry import UnifiedRegistry

        gateway = await MCPGateway([config for config in load_server_configs() if config.alias == "rednote"]).__aenter__()
        registry = UnifiedRegistry([gateway])
    else:
        registry, gateway = await build_registry()
    report = {"checked_at": datetime.now(UTC).isoformat(), "model_calls": 0}
    try:
        if not rednote_only:
            messages = []
            execute = EvidenceExecutor(registry, messages, limit=2)
            query_day = (datetime.now(UTC) + timedelta(hours=8, days=2)).date().isoformat()
            async with asyncio.timeout(40):
                rail = await execute("rail__get-tickets", {"date": query_day, "fromStation": "上海", "toStation": "杭州",
                    "trainFilterFlags": "G", "earliestStartTime": 0, "latestStartTime": 24,
                    "sortFlag": "duration", "sortReverse": False, "limitedNum": 3, "format": "json"})
            data = rail.get("data")
            if isinstance(data, str):
                try:
                    data = json.loads(data)
                except ValueError:
                    pass
            report["rail"] = {"ok": rail.get("ok", False), "date": query_day, "error_code": (rail.get("error") or {}).get("code"), "data": data}
        trace = Trace(run_id="rednote-live-review", trace_dir=str(folder))
        started = time.monotonic()
        try:
            result = await _run_tool_calls([{"id": "search-live", "type": "function", "function": {
                "name": "rednote__search_notes", "arguments": json.dumps({"keywords": "杭州 西湖 漫步", "limit": 3}, ensure_ascii=False)}}],
                registry, trace, 1, RunGuard(wall_timeout_s=timeout),
                plan=TaskPlan(goal="杭州游玩攻略", constraints={"destination": "杭州"}, steps=[PlanStep(id="search", goal="搜索攻略", capability="search")]), query="杭州西湖漫步旅行攻略")
            envelope = json.loads(result[0]["content"])
            notes = (envelope.get("data") or {}).get("strategy_notes", {}) if isinstance(envelope.get("data"), dict) else {}
            report["rednote"] = {"ok": envelope.get("ok", False), "error_code": (envelope.get("error") or {}).get("code"),
                **{key: notes.get(key) for key in ("detail_status", "selected_count", "attempted_count", "body_success_count")}}
            diagnostic = re.search(r"diagnostics=(\{[^\n]*\})", (envelope.get("error") or {}).get("message", ""))
            if diagnostic:
                report["rednote"]["page_state"] = json.loads(diagnostic.group(1))
            report["rednote"]["elapsed_s"] = round(time.monotonic() - started, 2)
        finally:
            trace.close()
    finally:
        await gateway.__aexit__(None, None, None)
    from agent.runtime.trace import mask
    safe = mask(json.dumps(report, ensure_ascii=False, indent=2))
    (folder / "research-live.json").write_text(safe, encoding="utf-8")
    print(safe)
    rail_ok = True if rednote_only else bool((report.get("rail") or {}).get("ok"))
    rednote_ok = bool((report.get("rednote") or {}).get("ok"))
    return 0 if (rail_ok and rednote_ok) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rednote-only", action="store_true", help="Only start and verify RedNote MCP")
    parser.add_argument("--output", default="artifacts/review-20261020")
    parser.add_argument("--timeout", type=int, default=240, help="Total search and detail budget in seconds")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    raise SystemExit(asyncio.run(main(rednote_only=args.rednote_only, output=args.output, timeout=args.timeout)))
