"""Bounded multi-model benchmark matrix across local Ollama and configured cloud profiles."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.itinerary.partial_patch import try_partial_itinerary_patch
from agent.llm.router import get_router
from agent.planning.intent import resolve_followup
from agent.security import redact_sensitive

JSON_PROBE_MESSAGES = [
    {
        "role": "system",
        "content": "你是一个严格输出 JSON 对象的助手，只输出一行合法 JSON，不输出 Markdown 代码块或额外解释。",
    },
    {
        "role": "user",
        "content": '请输出且仅输出如下结构的 JSON 对象：{"action":"time_shift","target":"拙政园","delta_min":30}',
    },
]

TOOL_PROBE_MESSAGES = [
    {
        "role": "user",
        "content": "请调用工具查询 2026-11-28 上海到苏州的高铁车次。",
    }
]

TOOL_PROBE_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "query_tickets",
            "description": "Query intercity rail tickets between two Chinese cities on a specific date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_city": {"type": "string"},
                    "to_city": {"type": "string"},
                    "date": {"type": "string"},
                },
                "required": ["from_city", "to_city", "date"],
                "additionalProperties": False,
            },
        },
    }
]


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    for candidate in (text,):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            return None
    return None


def _short_error(error: BaseException) -> str:
    clean = redact_sensitive(" ".join(str(error).split()))
    label = type(error).__name__
    return f"{label}: {clean[:100]}" if clean else label


def measure_partial_patch_ms() -> float:
    """Measure host-local deterministic 0-LLM micro-patch latency."""
    travel_day = (datetime.now(UTC).date() + timedelta(days=3)).isoformat()
    base_query = f"{travel_day}，上海出发去苏州玩1天，1名成人，预算800元，往返高铁二等座，想去拙政园、平江路。"
    prev = {
        "answer": "旧方案",
        "request_summary": {
            "origin": "上海",
            "destination": "苏州",
            "start_date": travel_day,
            "end_date": travel_day,
            "travelers": 1,
            "budget_cny": 800.0,
            "preferences": [],
        },
        "transport": [
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "上海虹桥站",
                "to_name": "苏州北站",
                "day_index": 0,
                "departure_window": "07:22-07:45",
                "duration_min": 23,
                "fare_cny": 40.0,
                "summary": f"G550次，{travel_day}，07:22-07:45，二等座 ¥40",
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"},
            },
            {
                "status": "verified",
                "mode": "rail",
                "from_name": "苏州北站",
                "to_name": "上海虹桥站",
                "day_index": 0,
                "departure_window": "18:52-19:15",
                "duration_min": 23,
                "fare_cny": 40.0,
                "summary": f"G2193次，{travel_day}，18:52-19:15，二等座 ¥40",
                "route_steps": [],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret"},
            },
        ],
        "days": [
            {
                "date": travel_day,
                "weather": None,
                "items": [
                    {"title": "拙政园", "kind": "attraction", "time_slot": "09:00-11:30", "duration_min": 150, "source": {"kind": "inference"}},
                    {"title": "午餐（就近自选）", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60, "source": {"kind": "inference"}},
                    {"title": "平江路", "kind": "attraction", "time_slot": "13:30-16:30", "duration_min": 180, "source": {"kind": "inference"}},
                ],
            }
        ],
        "budget_estimate": {"total_cny": 340.0, "breakdown": [{"item": "往返高铁二等座", "amount_cny": 80.0, "applies_to": "往返交通"}]},
        "map_places": [],
        "unconfirmed": [],
    }
    followup = resolve_followup("@本地模型 拙政园多玩半小时", [{"role": "user", "name": "user_request", "content": base_query}])
    messages = [{"role": "user", "name": "user_request", "content": followup}]
    started = time.perf_counter()
    patched = try_partial_itinerary_patch(followup, prev, messages)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    if patched is None:
        raise RuntimeError("Deterministic partial patch baseline returned None")
    return elapsed_ms


async def _probe_single_profile(router: Any, meta: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    profile_id = str(meta["id"])
    row: dict[str, Any] = {
        "profile_id": profile_id,
        "label": str(meta.get("label") or profile_id),
        "model": str(meta.get("model") or ""),
        "configured": bool(meta.get("configured")),
        "reachable": False,
        "json_format_ok": False,
        "json_latency_ms": None,
        "tool_call_ok": False,
        "tool_latency_ms": None,
        "avg_latency_ms": None,
        "total_tokens": 0,
        "est_cost_cny": 0.0,
        "error": "",
    }
    if not row["configured"]:
        row["error"] = "not_configured"
        return row

    try:
        provider, model = router.pick(profile_id=profile_id)
    except Exception as exc:  # noqa: BLE001 - benchmark must isolate per-profile failures
        row["error"] = _short_error(exc)
        return row

    latencies: list[int] = []
    errors: list[str] = []

    # Probe 1: strict JSON output
    try:
        t0 = time.perf_counter()
        resp = await asyncio.wait_for(
            provider.complete(JSON_PROBE_MESSAGES, None, model=model, temperature=0.0, max_tokens=1024),
            timeout=timeout_s,
        )
        ms = int(resp.latency_ms or round((time.perf_counter() - t0) * 1000))
        row["reachable"] = True
        row["json_latency_ms"] = ms
        latencies.append(ms)
        usage = resp.usage or {}
        row["total_tokens"] += int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
        row["est_cost_cny"] = round(row["est_cost_cny"] + float(provider.estimate_cost(usage, model)), 6)
        parsed = _extract_json_object(str((resp.message or {}).get("content") or ""))
        row["json_format_ok"] = bool(
            isinstance(parsed, dict)
            and parsed.get("action") == "time_shift"
            and parsed.get("target") == "拙政园"
            and int(parsed.get("delta_min") or 0) == 30
        )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"json:{_short_error(exc)}")

    # Probe 2: tool calling schema adherence
    try:
        t0 = time.perf_counter()
        resp = await asyncio.wait_for(
            provider.complete(TOOL_PROBE_MESSAGES, TOOL_PROBE_SCHEMA, model=model, temperature=0.0, max_tokens=1024),
            timeout=timeout_s,
        )
        ms = int(resp.latency_ms or round((time.perf_counter() - t0) * 1000))
        row["reachable"] = True
        row["tool_latency_ms"] = ms
        latencies.append(ms)
        usage = resp.usage or {}
        row["total_tokens"] += int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
        row["est_cost_cny"] = round(row["est_cost_cny"] + float(provider.estimate_cost(usage, model)), 6)
        calls = (resp.message or {}).get("tool_calls") or []
        valid_call = False
        for call in calls:
            fn = (call.get("function") or {}) if isinstance(call, dict) else {}
            if fn.get("name") == "query_tickets":
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = None
                if isinstance(args, dict) and {"from_city", "to_city", "date"}.issubset(args.keys()):
                    valid_call = True
                    break
        row["tool_call_ok"] = valid_call
    except Exception as exc:  # noqa: BLE001
        errors.append(f"tool:{_short_error(exc)}")

    if latencies:
        row["avg_latency_ms"] = round(sum(latencies) / len(latencies))
    if errors:
        row["error"] = " | ".join(errors)
    return row


async def run_model_benchmark(
    *,
    profile_ids: list[str] | None = None,
    timeout_s: float = 45.0,
    router: Any | None = None,
) -> dict[str, Any]:
    """Run bounded live probes on configured model profiles plus 0-LLM baseline."""
    active_router = router or get_router()
    profiles = active_router.list_profiles()
    if profile_ids:
        selected = set(profile_ids)
        profiles = [row for row in profiles if row["id"] in selected]

    results = []
    for meta in profiles:
        results.append(await _probe_single_profile(active_router, meta, timeout_s))

    return {
        "checked_at": datetime.now(UTC).isoformat(),
        "timeout_s": timeout_s,
        "partial_patch_0llm_ms": measure_partial_patch_ms(),
        "results": results,
    }


def format_markdown_table(report: dict[str, Any]) -> str:
    """Format a model benchmark report as a Markdown comparison table."""
    lines = [
        "| Profile | Model | Reachable | JSON Probe | Tool Call | Avg Latency | Tokens | Est Cost (CNY) | Note |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report.get("results") or []:
        reachable = "是" if row.get("reachable") else "否"
        json_ok = "通过" if row.get("json_format_ok") else "未通过"
        tool_ok = "通过" if row.get("tool_call_ok") else "未通过"
        avg_ms = f"{row['avg_latency_ms']} ms" if row.get("avg_latency_ms") is not None else "-"
        tokens = str(row.get("total_tokens") or 0)
        cost = f"¥{float(row.get('est_cost_cny') or 0.0):.5f}"
        note = str(row.get("error") or "-")
        lines.append(
            f"| `{row.get('profile_id')}` | `{row.get('model')}` | {reachable} | {json_ok} | {tool_ok} | {avg_ms} | {tokens} | {cost} | {note} |"
        )
    lines.append(f"\n> 确定性 0-LLM 局部快改对照（`try_partial_itinerary_patch`）：**{report.get('partial_patch_0llm_ms')} ms**")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python scripts/evaluation/benchmark_models.py")
    parser.add_argument("--profiles", help="Comma-separated model profile IDs (defaults to all configured)")
    parser.add_argument("--timeout", type=float, default=45.0, help="Per-probe timeout in seconds")
    parser.add_argument("--output", help="Optional JSON output report path")
    parser.add_argument("--markdown", action="store_true", help="Print Markdown comparison table")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    profile_ids = [item.strip() for item in (args.profiles or "").split(",") if item.strip()] or None
    report = asyncio.run(run_model_benchmark(profile_ids=profile_ids, timeout_s=args.timeout))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.markdown:
        print(format_markdown_table(report))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
