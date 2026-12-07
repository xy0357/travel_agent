"""Opt-in 点点 probe. Prints counts only; never prints signed source URLs."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

from agent.config import settings
from agent.integrations.diandian import TOOL_NAME, DiandianProvider, resolve_command
from agent.integrations.registry import UnifiedRegistry
from agent.runtime.guard import RunGuard

QUESTION = "杭州三日游，有哪些值得安排的特色体验和风景？请给出推荐理由和参考笔记，不要推测实时天气、车次或票价。"


async def probe(*, ask: bool) -> dict:
    command = resolve_command()
    report = {"command_available": bool(command), "enabled_in_application": settings.diandian_enabled,
              "asked": False, "model_calls": 0, "browser_proxy_verified": False,
              "scope": "点点最小提问，不代表原文读取或完整行程验收"}
    if not ask or not command:
        return report
    root = Path(__file__).resolve().parents[2]
    files = ["agent/integrations/diandian.py", "agent/config.py", "agent/integrations/setup.py", "agent/runtime/guard.py",
             "agent/planning/research.py", "agent/planning/phase.py", "agent/integrations/registry.py",
             "agent/integrations/evidence.py", "agent/itinerary/inspiration.py", "agent/itinerary/evidence.py",
             "agent/prompting/selection.py", "agent/prompting/system.py", "agent/storage/source_status.py"]

    def snapshot():
        return {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in files}

    before, started = snapshot(), time.monotonic()
    registry, guard = UnifiedRegistry([DiandianProvider(command, profile=settings.diandian_opencli_profile)]), RunGuard()

    async def check(spec, args):
        return guard.check_tool_call(spec, args)

    response = json.loads(await registry.execute(TOOL_NAME, {"question": QUESTION}, guard_check=check))
    data = response.get("data") if isinstance(response.get("data"), dict) else {}
    sources = data.get("sources", [])
    report.update(asked=True, ok=response.get("ok") is True,
                  error_code=(response.get("error") or {}).get("code"),
                  answer_chars=len(data.get("answer") or ""), source_count=len(sources),
                  signed_source_count=sum(s.get("source_access") == "signed" for s in sources),
                  elapsed_s=round(time.monotonic() - started, 2), source_snapshot=before,
                  source_snapshot_valid=before == snapshot())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ask", action="store_true", help="实际向点点发送一次固定旅行问题")
    parser.add_argument("--session-confirmed", action="store_true", help="已确认专用 Edge 直连、登录状态和会话重置影响")
    parser.add_argument("--output", type=Path, help="仅保存状态、数量及源码指纹，不保存回答和签名")
    args = parser.parse_args()
    if args.ask and not args.session_confirmed:
        parser.error("--ask需要--session-confirmed；请先完成 README 中的专用浏览器登录与会话检查。")
    report = asyncio.run(probe(ask=args.ask))
    content = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + "\n", encoding="utf-8")
    print(content)
    return 0 if report["command_available"] and (not args.ask or report.get("ok")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
