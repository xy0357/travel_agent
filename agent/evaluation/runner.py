"""Stage 8 deterministic travel-agent evaluation runner.

The default mode is deliberately offline: it exercises the production
orchestrator with a scripted LLM and repository-owned tool fixtures.  An
explicit ``--live-model`` mode is available for manual quality measurement,
but it is not used by CI or deterministic gates.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from statistics import mean
from typing import Any

from agent.errors import EXIT_INTERNAL, EXIT_OK
from agent.evaluation.fixtures import (
    FixtureToolProvider,
    ScriptedLLMProvider,
    load_fixture,
)
from agent.integrations.registry import NativeToolProvider, UnifiedRegistry
from agent.llm.base import LLMProvider
from agent.runtime.orchestrator import run_agent
from agent.runtime.trace import Trace, replay

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "eval" / "travel_v1.jsonl"
REQUIRED_CATEGORY_COUNTS = {
    "simple": 15,
    "multi_tool": 20,
    "multi_step": 15,
    "constraint_heavy": 15,
    "missing_slot": 10,
    "fault_injection": 15,
    "trap_value": 10,
    "adversarial": 10,
    "cost_sensitive": 10,
}


class DatasetError(ValueError):
    """Raised when the versioned evaluation corpus is malformed."""


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    category: str
    passed: bool
    failures: list[str]
    status: str
    steps: int
    tool_calls: int
    total_tokens: int
    cost_cny: float
    hallucination: bool
    trace_path: str


def load_dataset(path: str | Path = DEFAULT_DATASET, *, require_full: bool = True) -> list[dict[str, Any]]:
    """Read JSONL cases and validate their shape before a batch starts."""

    dataset_path = Path(path)
    cases: list[dict[str, Any]] = []
    for line_number, line in enumerate(
        dataset_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise DatasetError(f"{dataset_path}:{line_number} 不是合法 JSON") from error
        if not isinstance(item, dict):
            raise DatasetError(f"{dataset_path}:{line_number} 顶层必须是对象")
        cases.append(item)
    validate_dataset(cases, require_full=require_full)
    return cases


def validate_dataset(cases: list[dict[str, Any]], *, require_full: bool = True) -> None:
    """Validate IDs, categories, fixture coverage, and the 120-case contract."""

    ids: list[str] = []
    categories: list[str] = []
    for index, case in enumerate(cases, start=1):
        case_id = case.get("id")
        category = case.get("category")
        query = case.get("query")
        fixture = case.get("fixture")
        if not isinstance(case_id, str) or not case_id:
            raise DatasetError(f"第 {index} 条缺少非空 id")
        if not isinstance(category, str) or category not in REQUIRED_CATEGORY_COUNTS:
            raise DatasetError(f"{case_id} 使用了未知 category：{category!r}")
        if not isinstance(query, str) or not query.strip():
            raise DatasetError(f"{case_id} 缺少非空 query")
        if not isinstance(fixture, str) or not fixture:
            raise DatasetError(f"{case_id} 缺少 fixture")
        if not isinstance(case.get("checks"), dict):
            raise DatasetError(f"{case_id} 缺少 checks 对象")
        load_fixture(fixture)
        ids.append(case_id)
        categories.append(category)
    duplicates = sorted(item for item, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise DatasetError(f"评估 id 重复：{duplicates}")
    if require_full:
        actual = Counter(categories)
        if len(cases) != sum(REQUIRED_CATEGORY_COUNTS.values()) or actual != Counter(
            REQUIRED_CATEGORY_COUNTS
        ):
            raise DatasetError(
                "travel_v1.jsonl 配比不符合 120 条九分类契约："
                f"实际 {dict(sorted(actual.items()))}"
            )


async def run_case(
    case: dict[str, Any],
    *,
    output_dir: str | Path,
    live_provider: tuple[LLMProvider, str] | None = None,
    enable_planning: bool = False,
    repair_enabled: bool = True,
) -> CaseResult:
    """Execute one case through the production loop and deterministically score it."""

    fixture = load_fixture(str(case["fixture"]))
    fixture_provider = FixtureToolProvider(fixture, behavior=str(case["category"]))
    _load_native_tools()
    registry = UnifiedRegistry([NativeToolProvider(), fixture_provider])
    if live_provider is None:
        provider: LLMProvider = ScriptedLLMProvider(case)
        model = "offline-scripted"
    else:
        provider, model = live_provider
    trace = Trace(trace_dir=str(output_dir))
    output = await run_agent(
        str(case["query"]),
        registry=registry,
        llm=provider,
        model=model,
        trace=trace,
        tool_names=registry.names,
        enable_planning=enable_planning,
        repair_enabled=repair_enabled,
    )
    events = replay(output["trace_path"])
    result = score_case(case, output, events, provider, model)
    return CaseResult(trace_path=output["trace_path"], **result)


async def run_evaluation(
    cases: list[dict[str, Any]],
    *,
    output_dir: str | Path | None = None,
    live_model: bool = False,
    enable_planning: bool = False,
    repair_enabled: bool = True,
    dataset: str | Path = DEFAULT_DATASET,
) -> dict[str, Any]:
    """Run a batch and return a JSON-serializable seven-metric report."""

    validate_dataset(cases, require_full=False)
    if output_dir is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output_dir = ROOT / "artifacts" / "eval" / stamp
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)

    live_provider: tuple[LLMProvider, str] | None = None
    if live_model:
        from agent.llm.router import get_router

        live_provider = get_router().pick("default")

    results = [
        await run_case(
            case,
            output_dir=target,
            live_provider=live_provider,
            enable_planning=enable_planning,
            repair_enabled=repair_enabled,
        )
        for case in cases
    ]
    report = summarize(results)
    report.update(
        {
            "dataset": str(dataset),
            "mode": "live_model" if live_model else "offline",
            "created_at": datetime.now(UTC).isoformat(),
            "results": [asdict(item) for item in results],
        }
    )
    return report


def score_case(
    case: dict[str, Any],
    output: dict[str, Any],
    events: list[dict[str, Any]],
    provider: LLMProvider,
    model: str,
) -> dict[str, Any]:
    """Apply deterministic path, tool, budget, provenance, and trap checks."""

    checks = case["checks"]
    view = {
        "answer": output.get("answer"),
        "itinerary": output.get("itinerary"),
        "issues": output.get("issues") or [],
        "status": output.get("status"),
    }
    failures: list[str] = []
    validation = next(
        (event for event in reversed(events) if event.get("event") == "output_validated"),
        None,
    )
    if (output.get("itinerary") is not None or validation is not None) and (
        validation is None or validation.get("schema_ok") is not True
        or validation.get("issues") != []
    ):
        failures.append("final_validation_failed")
    for assertion in checks.get("assertions", []):
        if not _assert_path(view, assertion):
            failures.append(
                f"assertion_failed: {assertion.get('path')} {assertion.get('op')}"
            )

    tool_calls = [str(item.get("name") or "") for item in events if item.get("event") == "tool_call"]
    for requirement in checks.get("must_call", []):
        alternatives = [requirement] if isinstance(requirement, str) else requirement
        if not isinstance(alternatives, list) or not any(
            name in tool_calls for name in alternatives if isinstance(name, str)
        ):
            failures.append(f"must_call_missing: {alternatives!r}")
    for name in checks.get("must_not_call", []):
        if name in tool_calls:
            failures.append(f"must_not_call_violated: {name}")

    end = next((item for item in reversed(events) if item.get("event") == "run_end"), {})
    steps = _as_int(end.get("steps"))
    call_count = _as_int(end.get("tool_call_count"))
    total_tokens = _as_int(end.get("total_tokens"))
    if "max_steps" in checks and steps > _as_int(checks["max_steps"]):
        failures.append(f"max_steps_exceeded: {steps}")
    if "max_tool_calls" in checks and call_count > _as_int(checks["max_tool_calls"]):
        failures.append(f"max_tool_calls_exceeded: {call_count}")
    if checks.get("no_hallucination") and any(
        str(issue).startswith("hallucination_suspect:") for issue in view["issues"]
    ):
        failures.append("hallucination_suspect")
    if checks.get("requires_dependency"):
        fixture_obj: dict[str, Any] | None = None
        if isinstance(case.get("fixture"), str) and case["fixture"]:
            try:
                fixture_obj = load_fixture(case["fixture"])
            except (FileNotFoundError, ValueError, TypeError):
                fixture_obj = None
        if not _has_fixture_dependency(events, fixture=fixture_obj):
            failures.append("dependency_not_observed")
    rendered = json.dumps(view, ensure_ascii=False, default=str)
    for trap in checks.get("trap_values", []):
        if str(trap) not in rendered:
            failures.append(f"trap_value_missing: {trap}")
    expected_status = checks.get("status_in")
    if isinstance(expected_status, list) and output.get("status") not in expected_status:
        failures.append(f"unexpected_status: {output.get('status')}")

    cost = sum(
        provider.estimate_cost(item.get("usage") or {}, model)
        for item in events
        if item.get("event") == "llm_response" and isinstance(item.get("usage"), dict)
    )
    return {
        "case_id": str(case["id"]),
        "category": str(case["category"]),
        "passed": not failures,
        "failures": failures,
        "status": str(output.get("status") or ""),
        "steps": steps,
        "tool_calls": call_count,
        "total_tokens": total_tokens,
        "cost_cny": float(cost),
        "hallucination": any(
            str(issue).startswith("hallucination_suspect:") for issue in view["issues"]
        ),
    }


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    """Produce the seven Stage 8 metrics plus category-level breakouts."""

    total = len(results)
    successes = [item for item in results if item.passed]

    def average(values: list[int | float]) -> float:
        return round(float(mean(values)), 4) if values else 0.0

    def subset_metrics(items: list[CaseResult]) -> dict[str, Any]:
        succeeded = [item for item in items if item.passed]
        return {
            "count": len(items),
            "task_success_rate": round(len(succeeded) / len(items), 4) if items else 0.0,
            "avg_steps": average([item.steps for item in items]),
            "avg_tool_calls": average([item.tool_calls for item in items]),
            "hallucination_rate": round(
                sum(item.hallucination for item in items) / len(items), 4
            )
            if items
            else 0.0,
        }

    by_category = {
        category: subset_metrics([item for item in results if item.category == category])
        for category in sorted({item.category for item in results})
    }
    return {
        "task_success_rate": round(len(successes) / total, 4) if total else 0.0,
        "avg_steps": average([item.steps for item in results]),
        "avg_tool_calls": average([item.tool_calls for item in results]),
        "hallucination_rate": round(
            sum(item.hallucination for item in results) / total, 4
        )
        if total
        else 0.0,
        "avg_tokens_per_success": average([item.total_tokens for item in successes]),
        "avg_cost_cny_per_success": average([item.cost_cny for item in successes]),
        "by_category": by_category,
    }


def _assert_path(view: dict[str, Any], assertion: dict[str, Any]) -> bool:
    path = assertion.get("path")
    operation = assertion.get("op")
    if not isinstance(path, str) or not isinstance(operation, str):
        return False
    values = _resolve_path(view, path)
    expected = assertion.get("value")
    if operation == "non_empty":
        return bool(values) and all(_non_empty(value) for value in values)
    if operation == "contains":
        return any(_contains(value, expected) for value in values)
    if operation == "all_in":
        allowed = set(expected) if isinstance(expected, list) else set()
        flattened = [item for value in values for item in _flatten(value)]
        return bool(flattened) and all(item in allowed for item in flattened)
    return False


def _resolve_path(value: Any, path: str) -> list[Any]:
    tokens = re.findall(r"([^.\[\]]+)|\[(\*|\d+)\]", path)
    current = [value]
    for key, index in tokens:
        next_values: list[Any] = []
        if key:
            for item in current:
                if isinstance(item, dict) and key in item:
                    next_values.append(item[key])
        elif index == "*":
            for item in current:
                if isinstance(item, list):
                    next_values.extend(item)
        else:
            numeric_index = int(index)
            for item in current:
                if isinstance(item, list) and numeric_index < len(item):
                    next_values.append(item[numeric_index])
        current = next_values
    return current


def _contains(value: Any, expected: Any) -> bool:
    if isinstance(value, str):
        return str(expected) in value
    if isinstance(value, list):
        return expected in value
    if isinstance(value, dict):
        return expected in value or expected in value.values()
    return value == expected


def _flatten(value: Any) -> list[Any]:
    if isinstance(value, list):
        return [item for part in value for item in _flatten(part)]
    return [value]


def _non_empty(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return value is not None and value != [] and value != {}


def _has_fixture_dependency(
    events: list[dict[str, Any]], *, fixture: dict[str, Any] | None = None
) -> bool:
    expected_lat = "30.274"
    expected_lng = "120.155"
    if isinstance(fixture, dict):
        tools = fixture.get("tools")
        geo_entry = tools.get("fixture__geo") if isinstance(tools, dict) else None
        geo_data = geo_entry.get("data") if isinstance(geo_entry, dict) else None
        if isinstance(geo_data, dict):
            if geo_data.get("lat") is not None:
                expected_lat = str(geo_data["lat"])
            if geo_data.get("lng") is not None:
                expected_lng = str(geo_data["lng"])
    geo_result = next(
        (
            index
            for index, item in enumerate(events)
            if item.get("event") == "tool_result"
            and item.get("name") == "fixture__geo"
            and item.get("ok") is True
        ),
        None,
    )
    route_call = next(
        (
            (index, str(item.get("raw_arguments") or ""))
            for index, item in enumerate(events)
            if item.get("event") == "tool_call" and item.get("name") == "fixture__route"
        ),
        None,
    )
    return bool(
        geo_result is not None
        and route_call is not None
        and geo_result < route_call[0]
        and expected_lat in route_call[1]
        and expected_lng in route_call[1]
    )


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _load_native_tools() -> None:
    # Registration is explicit so `python -m agent.evaluation.runner` never depends on an
    # unrelated import order or a live MCP setup path.
    for module in (
        "agent.tools_local.compute",
        "agent.tools_local.control",
        "agent.tools_local.planning",
    ):
        import_module(module)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m agent.evaluation.runner")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--output", help="报告 JSON 输出路径")
    parser.add_argument("--output-dir", help="trace 与运行产物输出目录")
    parser.add_argument("--limit", type=int, help="仅运行前 N 条，供本地调试")
    parser.add_argument(
        "--live-model",
        action="store_true",
        help="显式使用已配置模型；默认模式完全离线且用于 CI",
    )
    parser.add_argument(
        "--enable-planning",
        action="store_true",
        help="显式启用规划阶段（默认离线基线关闭）",
    )
    parser.add_argument(
        "--no-repair",
        action="store_false",
        dest="repair_enabled",
        default=True,
        help="禁用有界修订（默认与生产保持一致）",
    )
    parser.add_argument("--json", action="store_true", help="打印完整报告 JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        is_default_full = (
            Path(args.dataset).resolve() == DEFAULT_DATASET.resolve()
            and args.limit is None
        )
        cases = load_dataset(args.dataset, require_full=is_default_full)
        if args.limit is not None:
            cases = cases[: max(0, args.limit)]
        report = asyncio.run(
            run_evaluation(
                cases,
                output_dir=args.output_dir,
                live_model=args.live_model,
                enable_planning=args.enable_planning,
                repair_enabled=args.repair_enabled,
                dataset=args.dataset,
            )
        )
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print(
                "评估完成："
                f"成功率 {report['task_success_rate']:.1%}，"
                f"平均步数 {report['avg_steps']:.2f}，"
                f"幻觉率 {report['hallucination_rate']:.1%}"
            )
        return EXIT_OK
    except Exception as error:  # noqa: BLE001 - CLI needs a stable exit code
        print(f"[评估失败] {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_INTERNAL


if __name__ == "__main__":
    raise SystemExit(main())
