"""Offline 10/30-thread SQLite run-store check; uses only synthetic inputs."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.runtime.service import RunService
from agent.storage.db import RunDatabase


def _p95(samples: list[float]) -> int:
    ordered = sorted(samples)
    return round(ordered[(95 * len(ordered) + 99) // 100 - 1])


def run_phase(concurrency: int, db_path: Path) -> dict[str, int | float | dict[str, int]]:
    if concurrency not in (10, 30):
        raise ValueError("concurrency must be 10 or 30")
    service = RunService(RunDatabase(db_path))
    gate = Barrier(concurrency)

    def create(index: int) -> tuple[str, float]:
        gate.wait(timeout=10)
        started = time.perf_counter()
        first = service.create("synthetic itinerary", idempotency_key=f"synthetic-{index}")
        duplicate = service.create("synthetic itinerary", idempotency_key=f"synthetic-{index}")
        if duplicate.run_id != first.run_id or not duplicate.duplicate:
            raise AssertionError("idempotent create mismatch")
        return first.run_id, (time.perf_counter() - started) * 1000

    def claim(index: int) -> tuple[str, float]:
        started = time.perf_counter()
        job = service.claim_one(f"synthetic-worker-{index}")
        if job is None:
            raise AssertionError("expected one claim per worker")
        return job["run_id"], (time.perf_counter() - started) * 1000

    errors: dict[str, int] = {}
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(create, index) for index in range(concurrency)]
        created = []
        for future in futures:
            try:
                created.append(future.result())
            except Exception as exc:  # noqa: BLE001 - report only exception class, never request/DB details
                name = type(exc).__name__
                errors[name] = errors.get(name, 0) + 1
        if len(created) == concurrency:
            futures = [pool.submit(claim, index) for index in range(concurrency)]
            claimed = []
            for future in futures:
                try:
                    claimed.append(future.result())
                except Exception as exc:  # noqa: BLE001 - no error messages or synthetic identifiers in output
                    name = type(exc).__name__
                    errors[name] = errors.get(name, 0) + 1
        else:
            claimed = []
    elapsed = time.perf_counter() - started
    created_ids = {run_id for run_id, _ in created}
    claimed_ids = {run_id for run_id, _ in claimed}
    if len(created_ids) != concurrency or claimed_ids != created_ids:
        errors["InvariantError"] = errors.get("InvariantError", 0) + 1
    samples = [latency for _, latency in created + claimed]
    return {
        "concurrency": concurrency,
        "created": len(created),
        "claimed": len(claimed),
        "elapsed_ms": round(elapsed * 1000),
        "p50_ms": round(statistics.median(samples)) if samples else 0,
        "p95_ms": _p95(samples) if samples else 0,
        "completed_per_second": round(len(created + claimed) / elapsed, 1) if elapsed else 0,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline synthetic run-store concurrency check")
    parser.add_argument("--concurrency", type=int, choices=(10, 30), nargs="+", default=[10, 30])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="travel-stress-") as directory:
        results = [run_phase(size, Path(directory) / f"{size}.sqlite3") for size in args.concurrency]
    print(json.dumps({"scope": "local SQLite only; no network, model, or user data", "results": results}))
    return int(any(result["errors"] for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
