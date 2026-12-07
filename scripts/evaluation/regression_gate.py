"""Three-layer regression gate runner:
Layer 1: Non-live backend pytest + 4-category multi-turn group-chat eval gate
Layer 2: Frontend unit tests + TypeScript/Vite build + Edge Playwright contracts
Layer 3 (opt-in): AMAP_LIVE_TEST=1 real-map contract + local live Edge E2E smoke test
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = ROOT / "web"
DEFAULT_LIVE_SMOKE_SCRIPT = ROOT / "scripts" / "evaluation" / "live_group_chat_smoke.mjs"


def _is_backend_healthy(url: str) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{url}/api/health", timeout=1.5) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def _ensure_local_backend() -> Iterator[str]:
    default_target = "http://127.0.0.1:8000"
    if _is_backend_healthy(default_target):
        yield default_target
        return

    port = _pick_free_port()
    target = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "agent.web.app:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if _is_backend_healthy(target):
                break
            if proc.poll() is not None:
                raise RuntimeError(f"Temporary backend exited early with code {proc.returncode}")
            time.sleep(0.25)
        else:
            raise RuntimeError(f"Timed out waiting for temporary backend at {target}")
        yield target
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _run_step(name: str, cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> tuple[str, int]:
    print(f"\n[regression-gate] >>> {name}: {' '.join(cmd)}")
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=merged_env,
        shell=(os.name == "nt" and cmd[0] == "npm"),
        check=False,
    )
    status = "PASS" if proc.returncode == 0 else f"FAIL({proc.returncode})"
    print(f"[regression-gate] <<< {name}: {status}")
    return name, proc.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python scripts/evaluation/regression_gate.py")
    parser.add_argument("--skip-backend", action="store_true", help="跳过 Layer 1 后端 pytest 与专项评测")
    parser.add_argument("--skip-frontend", action="store_true", help="跳过 Layer 2 前端单测、构建与 Edge Playwright")
    parser.add_argument("--live-amap", action="store_true", help="运行 Layer 3 高德实图 Playwright 契约 (AMAP_LIVE_TEST=1)")
    parser.add_argument("--live-smoke", action="store_true", help="运行 Layer 3 本地真机 Edge E2E 冒烟")
    parser.add_argument("--live-smoke-script", help="Layer 3 本地真机 Edge E2E 脚本路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary: list[tuple[str, int]] = []
    temp_root = Path(tempfile.mkdtemp(prefix="ta_regression_gate_"))

    try:
        if not args.skip_backend:
            summary.append(
                _run_step(
                    "Layer1: ruff check",
                    [sys.executable, "-m", "ruff", "check", "agent", "scripts", "tests", "desktop"],
                    cwd=ROOT,
                )
            )
            summary.append(
                _run_step(
                    "Layer1: check_public_tree --history",
                    [sys.executable, "-m", "scripts.maintenance.check_public_tree", "--history"],
                    cwd=ROOT,
                )
            )
            summary.append(
                _run_step(
                    "Layer1: check_refactor_consistency",
                    [sys.executable, "-m", "scripts.maintenance.check_refactor_consistency"],
                    cwd=ROOT,
                )
            )
            summary.append(
                _run_step(
                    "Layer1: group-chat eval gate",
                    [sys.executable, "scripts/evaluation/evaluate_group_chat.py", "--gate"],
                    cwd=ROOT,
                )
            )
            eval_report = temp_root / "eval-report.json"
            eval_traces = temp_root / "eval-traces"
            summary.append(
                _run_step(
                    "Layer1: evaluation runner",
                    [
                        sys.executable,
                        "-m",
                        "agent.evaluation.runner",
                        "--output-dir",
                        str(eval_traces),
                        "--output",
                        str(eval_report),
                    ],
                    cwd=ROOT,
                )
            )
            summary.append(
                _run_step(
                    "Layer1: evaluation gate",
                    [sys.executable, "scripts/evaluation/gate.py", "--report", str(eval_report)],
                    cwd=ROOT,
                )
            )
            summary.append(
                _run_step(
                    "Layer1: pytest (not live)",
                    [
                        sys.executable,
                        "-m",
                        "pytest",
                        "-m",
                        "not live",
                        "-o",
                        f"cache_dir={temp_root / 'pytest-cache'}",
                        "--basetemp",
                        str(temp_root / "pytest-basetemp"),
                    ],
                    cwd=ROOT,
                )
            )

        browser_channel = os.environ.get("PLAYWRIGHT_CHANNEL") or ("msedge" if sys.platform == "win32" else "")
        browser_env = {"PLAYWRIGHT_CHANNEL": browser_channel} if browser_channel else None

        if not args.skip_frontend:
            summary.append(_run_step("Layer2: frontend npm test", ["npm", "test"], cwd=WEB_ROOT))
            summary.append(
                _run_step(
                    "Layer2: browser adapter tests",
                    ["node", "--test", *sorted(str(p) for p in (ROOT / "tests" / "browser").glob("*.test.cjs"))],
                    cwd=ROOT,
                )
            )
            summary.append(_run_step("Layer2: frontend npm run build", ["npm", "run", "build"], cwd=WEB_ROOT))
            summary.append(
                _run_step(
                    "Layer2: Edge Playwright browser suite",
                    ["npm", "run", "test:browser"],
                    cwd=WEB_ROOT,
                    env=browser_env,
                )
            )

        if args.live_amap:
            with _ensure_local_backend() as api_target:
                live_env = {"AMAP_LIVE_TEST": "1", "VITE_API_TARGET": api_target}
                if browser_channel:
                    live_env["PLAYWRIGHT_CHANNEL"] = browser_channel
                summary.append(
                    _run_step(
                        "Layer3: Edge AMAP_LIVE_TEST=1",
                        [
                            "node",
                            "--test",
                            "--test-concurrency=1",
                            "--test-name-pattern=session-map|real-map",
                            "tests/browser.test.mjs",
                        ],
                        cwd=WEB_ROOT,
                        env=live_env,
                    )
                )

        if args.live_smoke:
            script = Path(args.live_smoke_script) if args.live_smoke_script else DEFAULT_LIVE_SMOKE_SCRIPT
            if not script.is_file():
                print("[regression-gate] --live-smoke 需要提供有效的 --live-smoke-script", file=sys.stderr)
                summary.append(("Layer3: live-smoke", 2))
            else:
                with _ensure_local_backend() as api_target:
                    summary.append(
                        _run_step(
                            "Layer3: live Edge E2E smoke",
                            ["node", str(script), "--output-dir", str(temp_root / "live-smoke")],
                            cwd=ROOT,
                            env={
                                "PLAYWRIGHT_CHANNEL": browser_channel or "msedge",
                                "VITE_API_TARGET": api_target,
                            },
                        )
                    )
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    print("\n=== Three-Layer Regression Gate Summary ===")
    failed = 0
    for step_name, code in summary:
        print(f"- {step_name}: {'PASS' if code == 0 else f'FAIL ({code})'}")
        if code != 0:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
