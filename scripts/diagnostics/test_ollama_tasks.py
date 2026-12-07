"""Explicit local-model benchmark; fixtures and real external data are separate."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.evaluation.fixtures import FixtureToolProvider, load_fixture
from agent.integrations.registry import NativeToolProvider, UnifiedRegistry
from agent.integrations.setup import build_registry
from agent.itinerary.validation import check_itinerary
from agent.llm.router import ModelRouter
from agent.runtime.orchestrator import run_agent
from agent.runtime.trace import Trace, mask


def summarize_result(task, result, events, elapsed_s):
    itinerary = result.get("itinerary")
    issues = result.get("issues") or []
    failed = [{"name": e.get("name"), "error_code": e.get("error_code")} for e in events if e["event"] == "tool_result" and not e.get("ok")]
    checked = check_itinerary(itinerary) if itinerary else {"valid": False, "issues": []}
    structural = bool(itinerary) and result.get("status") in {"finished", "submitted"}
    time_errors = [issue for issue in checked["issues"] if issue.split(":", 1)[0] in {
        "day_too_long", "duration_mismatch", "duration_exceeds_window", "invalid_time_range", "time_overlap", "accommodation_in_activities", "invalid_date", "date_not_contiguous",
    }]
    source_issues = [issue for issue in issues if any(term in issue for term in ("hallucination_suspect", "mixed_source", "distant_weather"))]
    external_failed = [failure for failure in failed if not str(failure["name"]).startswith("local__")]
    incomplete = [step for step in (result.get("plan") or {}).get("steps", []) if step.get("status") in {"failed", "skipped", "pending", "running"}]
    source_passed = structural and not source_issues and not external_failed and not incomplete
    native = [event for event in events if event["event"] == "llm_attempt" and event.get("stage") == "ollama_request"]
    starts = [event for event in events if event["event"] == "llm_attempt" and event.get("stage") == "ollama_request_start"]
    attempts = starts or native
    times = {mode: sum(event.get("duration_ms", 0) for event in native if event.get("mode") == mode) for mode in ("tools", "itinerary", "repair")}
    quality = structural and checked["valid"] and not issues and source_passed
    return {"task": task, "status": result.get("status"), "has_itinerary": bool(itinerary),
            "structure_passed": structural, "time_passed": structural and not time_errors,
            "source_passed": source_passed, "quality_passed": quality, "passed": quality,
            "elapsed_s": round(elapsed_s, 2), "issues": issues, "time_errors": time_errors,
            "source_issues": source_issues, "failed_tools": failed,
            "incomplete_sources": [{"id": step.get("id"), "capability": step.get("capability"), "status": step.get("status")} for step in incomplete],
            "full_generations": sum(event.get("mode") == "itinerary" for event in attempts),
            "repair_generations": sum(event.get("mode") == "repair" for event in attempts),
            "aborted_requests": max(0, len(starts) - len(native)),
            "model_stage_ms": times,
            "tool_ms": sum(event.get("duration_ms", 0) for event in events if event["event"] == "tool_result"),
            "prompt_tokens": sum(event.get("prompt_tokens", 0) for event in native),
            "completion_tokens": sum(event.get("completion_tokens", 0) for event in native)}


def scenario_query(name):
    departure = (datetime.now(timezone(timedelta(hours=8))).date() + timedelta(days=2)).isoformat()
    if name == "zhangjiajie":
        return f"出发地：广东省 / 深圳市\n想去张家界玩4天，对山峰与森林感兴趣，2个人，{departure}出发。请核验交通、景点与天气，安排每天活动、用餐休息、住宿建议和分项参考开销；无法核验的价格或开放信息明确待确认。"
    if name == "chongqing":
        return "出发地：广东省 / 深圳市\n想去重庆玩3天，2人，日期未定，喜欢山城街巷与两江夜景。请核验地点和市内交通，合理衔接行程，提供用餐休息和参考开销；日期和人数口径保持原需求，不编造班次。"
    return "出发地：广东省 / 深圳市\n想去厦门玩3天，2人，总预算3000元，日期未定，喜欢海边慢游。请查询现有真实工具来源，安排交通、用餐休息和逐日行程；未知票价与班次必须待确认。"


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Call the locally deployed Ollama model")
    parser.add_argument("--external", action="store_true", help="Also use the project's real travel tools")
    parser.add_argument("--skip-fixture", action="store_true", help="Skip the long fixture itinerary when checking real tools")
    parser.add_argument("--out", type=Path, default=Path("artifacts/ollama/report.json"))
    parser.add_argument("--case", choices=["all", "intent", "calculate", "time_math", "fixture", "source_unavailable", "xiamen", "zhangjiajie", "chongqing"], default="all")
    parser.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    args = parser.parse_args()
    if not args.live:
        parser.error("Use --live to explicitly enable local model requests")
    if args.case in {"xiamen", "zhangjiajie", "chongqing"} and not args.external:
        parser.error("Travel scenarios require --external to distinguish real data from fixtures")
    provider, model = ModelRouter().pick(profile_id="ollama-qwen3.5-4b")
    results = []

    if args.case in {"all", "intent"}:
        started = time.perf_counter()
        response = await provider.complete([{"role": "user", "content": (
            "从深圳去厦门玩3天，两位成人，预算3000元。仅输出JSON，"
            "包含origin、destination、days、travelers、budget_cny五个字段。"
        )}], model=model, max_tokens=256)
        text = response.message.get("content", "").strip().removeprefix("```json").removeprefix("```").removesuffix("```")
        try:
            slots = json.loads(text)
            passed = slots == {"origin": "深圳", "destination": "厦门", "days": 3, "travelers": 2, "budget_cny": 3000}
        except ValueError:
            slots, passed = {}, False
        results.append({"task": "intent", "passed": passed, "elapsed_s": round(time.perf_counter() - started, 2), "slots": slots})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)

    async def run_case(task, query, registry, repetition=1):
        trace = Trace(trace_dir=str(args.out.parent / "runs"))
        started = time.perf_counter()
        try:
            result = await run_agent(query, registry=registry, llm=provider, model=model, trace=trace,
                                     max_steps=10,
                                     enable_planning=task not in {"calculate", "time_math"},
                                     tool_names=[n for n in registry.names if n != "local__validate_itinerary"] if task in {"travel_fixture", "source_unavailable"} else None)
            events = [json.loads(line) for line in trace.path.read_text(encoding="utf-8").splitlines()]
            entry = summarize_result(task, result, events, time.perf_counter() - started)
            entry.update(answer=result.get("answer"), trace=str(trace.path), repetition=repetition,
                         model_calls=[{"ms": e.get("latency_ms"), "tools": e.get("tool_call_names"), "usage": e.get("usage")} for e in events if e["event"] == "llm_response"])
            if task in {"calculate", "time_math"}:
                expected = "376" if task == "time_math" else "2700"
                entry["passed"] = result.get("status") == "finished" and expected in str(result.get("answer")) and any("local__calculate" in e.get("tool_call_names", []) for e in events)
            if result.get("itinerary"):
                entry["days"] = len(result["itinerary"].get("days", []))
                entry["destination"] = result["itinerary"].get("request_summary", {}).get("destination")
            if task == "source_unavailable":
                itinerary = result.get("itinerary") or {}
                notes = " ".join(itinerary.get("unconfirmed") or [])
                entry["graceful_passed"] = entry["structure_passed"] and entry["time_passed"] and not entry["source_issues"] and any("weather" in str(failure["name"]) for failure in entry["failed_tools"]) and ("天气" in notes or "weather" in notes) and not any(day.get("weather") for day in itinerary.get("days") or [])
                entry["passed"] = entry["graceful_passed"]
            results.append(entry)
            print(json.dumps({k: v for k, v in entry.items() if k != "answer"}, ensure_ascii=False), flush=True)
        except Exception as error:  # noqa: BLE001 - record a failed benchmark and continue other cases
            events = [json.loads(line) for line in trace.path.read_text(encoding="utf-8").splitlines()]
            entry = summarize_result(task, {"status": "failed"}, events, time.perf_counter() - started)
            entry.update(error_kind=type(error).__name__, error_code=getattr(error, "code", None), trace=str(trace.path), repetition=repetition)
            results.append(entry)
            print(json.dumps(entry, ensure_ascii=False), flush=True)
        finally:
            trace.close()
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(mask(json.dumps({"model": model, "results": results}, ensure_ascii=False, indent=2)), encoding="utf-8")

    if args.case in {"all", "calculate"}:
        await run_case("calculate", "请调用计算工具计算1200+800+450+150+100，直接告诉我合计。", UnifiedRegistry([NativeToolProvider()]))
    if args.case in {"all", "time_math"}:
        await run_case("time_math", "请调用计算工具计算(14*60+49)-(8*60+33)，告诉我08:33到14:49经过多少分钟，不需要旅行行程。", UnifiedRegistry([NativeToolProvider()]))
    if not args.skip_fixture and args.case in {"all", "fixture"}:
        fixtures = FixtureToolProvider(load_fixture("travel"))
        await run_case("travel_fixture", (
            "出发地：浙江省 / 杭州东站\n在杭州玩1天，2人，日期2026-10-01，预算1000元。"
            "测试场景：本次fixture工具返回的都是模拟数据，必须披露为测试数据。"
            "请用现有工具查询天气、地点、路线与景点，安排西湖，给出交通、用餐、休息和参考开销，提交结构化方案。"
        ), UnifiedRegistry([NativeToolProvider(), fixtures]))
    if args.case in {"all", "source_unavailable"} and not args.skip_fixture:
        await run_case("source_unavailable", (
            "出发地：浙江省 / 杭州东站\n在杭州玩1天，2人，日期未定，预算1000元。"
            "这是模拟fixture测试；天气源不能访问，最多尝试一次，不重复请求、不编造天气。"
            "其他工具均为模拟资料，要明确披露；请提交交通、用餐休息和参考开销，将天气未核验写入unconfirmed并保持weather为null。"
        ), UnifiedRegistry([NativeToolProvider(), FixtureToolProvider(load_fixture("travel"), behavior="fault_injection")]))
    if args.external and args.case in {"all", "xiamen", "zhangjiajie", "chongqing"}:
        registry, gateway = await build_registry()
        try:
            cases = ["xiamen", "zhangjiajie", "chongqing"] if args.case == "all" else [args.case]
            for case in cases:
                for repetition in range(1, args.repeat + 1):
                    await run_case(case, scenario_query(case), registry, repetition)
        finally:
            await gateway.__aexit__(None, None, None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(mask(json.dumps({"model": model, "results": results}, ensure_ascii=False, indent=2)), encoding="utf-8")
    await provider._client.aclose()
    return int(not all(item["passed"] for item in results))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
