"""Stage 8 regression gate for deterministic evaluation reports."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.evaluation.runner import DEFAULT_DATASET, load_dataset, run_evaluation
from scripts.evaluation.evaluate_group_chat import (
    DEFAULT_BASELINE as DEFAULT_GROUP_CHAT_BASELINE,
)
from scripts.evaluation.evaluate_group_chat import (
    DEFAULT_DATASET as DEFAULT_GROUP_CHAT_DATASET,
)
from scripts.evaluation.evaluate_group_chat import (
    group_chat_gate_failures,
    run_group_chat_evaluation,
)

DEFAULT_BASELINE = ROOT / "eval" / "baseline.json"
REQUIRED_METRICS = (
    "task_success_rate",
    "avg_steps",
    "avg_tool_calls",
    "hallucination_rate",
    "avg_tokens_per_success",
    "avg_cost_cny_per_success",
    "by_category",
)


def gate_failures(report: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Return human-readable regression failures without terminating the process."""

    baseline_metrics = baseline.get("metrics", baseline)
    missing = [name for name in REQUIRED_METRICS if name not in report]
    if missing:
        return [f"报告缺少指标：{', '.join(missing)}"]
    baseline_missing = [name for name in REQUIRED_METRICS if name not in baseline_metrics]
    if baseline_missing:
        return [f"基线缺少指标：{', '.join(baseline_missing)}"]

    failures: list[str] = []
    success_floor = _number(baseline_metrics["task_success_rate"]) - 0.02
    if _number(report["task_success_rate"]) < success_floor:
        failures.append(
            "task_success_rate 回归超过 2 个百分点："
            f"{_number(report['task_success_rate']):.2%} < {success_floor:.2%}"
        )
    step_ceiling = _number(baseline_metrics["avg_steps"]) + 0.5
    if _number(report["avg_steps"]) > step_ceiling:
        failures.append(
            f"avg_steps 超过基线 +0.5：{_number(report['avg_steps']):.2f} > {step_ceiling:.2f}"
        )
    thresholds = baseline.get("thresholds") or {}
    hallucination_ceiling = _number(
        thresholds.get("hallucination_rate_max", baseline_metrics["hallucination_rate"])
    )
    if _number(report["hallucination_rate"]) > hallucination_ceiling:
        failures.append(
            "hallucination_rate 超过阈值："
            f"{_number(report['hallucination_rate']):.2%} > {hallucination_ceiling:.2%}"
        )
    return failures


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python scripts/evaluation/gate.py")
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--report", help="已有评估报告；省略时运行离线 120 条评估")
    parser.add_argument("--output-dir", help="省略 --report 时离线评估 trace 输出目录")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument(
        "--include-group-chat",
        action="store_true",
        help="同时执行 4 类多轮群聊专项评测门禁",
    )
    parser.add_argument("--group-chat-baseline", default=str(DEFAULT_GROUP_CHAT_BASELINE))
    parser.add_argument("--group-chat-dataset", default=str(DEFAULT_GROUP_CHAT_DATASET))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        if not isinstance(baseline, dict):
            raise TypeError("baseline 顶层必须是对象")
        if args.report:
            report = json.loads(Path(args.report).read_text(encoding="utf-8"))
        else:
            report = asyncio.run(
                run_evaluation(load_dataset(args.dataset), output_dir=args.output_dir)
            )
        if not isinstance(report, dict):
            raise TypeError("report 顶层必须是对象")
    except Exception as error:  # noqa: BLE001 - a bad gate input must fail CI
        print(f"[gate 配置错误] {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    failures = gate_failures(report, baseline)
    if args.include_group_chat:
        try:
            gc_baseline = json.loads(Path(args.group_chat_baseline).read_text(encoding="utf-8"))
            gc_report = asyncio.run(run_group_chat_evaluation(args.group_chat_dataset))
            failures.extend(group_chat_gate_failures(gc_report, gc_baseline))
        except Exception as error:  # noqa: BLE001 - a bad gate input must fail CI
            print(f"[group-chat gate 配置错误] {type(error).__name__}: {error}", file=sys.stderr)
            return 1

    if failures:
        for failure in failures:
            print(f"[gate 失败] {failure}", file=sys.stderr)
        return 1
    print("[gate 通过] 评估指标未回归")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
