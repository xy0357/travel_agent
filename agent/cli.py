"""CLI 入口。"""

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from typing import Any

from agent import __version__
from agent.errors import EXIT_CONFIG, EXIT_EXTERNAL, EXIT_INTERNAL, EXIT_OK, ConfigError


def _settings():
    """Load runtime configuration only for commands that need it.

    ``--replay`` must remain usable when a machine has no `.env` file or live
    service configuration, so this module intentionally avoids importing the
    settings singleton at import time.
    """

    from agent.config import settings

    return settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="旅游 LLM Agent - 自然语言旅行规划",
    )
    parser.add_argument("query", nargs="?", help="用户提问，如：杭州两天怎么玩")
    parser.add_argument("--version", action="store_true", help="打印版本号")
    parser.add_argument("--ping", action="store_true", help="S1：测一次模型调用")
    parser.add_argument("--list-models", action="store_true", help="列出可选模型与配置状态")
    parser.add_argument("--model-profile", metavar="ID", help="选择本次运行的模型档案")
    parser.add_argument("--ping-model", metavar="ID", help="测试指定模型档案的连接")
    parser.add_argument("--list-tools", action="store_true", help="S2：列出全部可用工具")
    parser.add_argument(
        "--list-mcp-tools",
        action="store_true",
        help="S2：只列 MCP 工具（按 Server 分组）",
    )
    parser.add_argument("--show-messages", action="store_true", help="S3：打印完整 messages")
    parser.add_argument("--show-context", action="store_true", help="S7：打印上下文构成报告")
    parser.add_argument("--show-memory", action="store_true", help="S6：查看当前用户记忆")
    parser.add_argument("--forget", metavar="KEYWORD", help="S6：按主题删除记忆")
    parser.add_argument("--replay", metavar="TRACE", help="S8：回放一次 trace，不发网络请求")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出结构化结果")
    parser.add_argument("--dry-run", action="store_true", help="只组装上下文，不调模型")
    parser.add_argument("--max-steps", type=int, default=None, help="覆盖 max_steps")
    parser.add_argument("--session", metavar="ID", help="会话 id，用于记忆续接")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印调试日志到 stderr")
    return parser


async def _do_ping(profile_id: str | None = None) -> int:
    from agent.llm.router import get_router

    runtime_settings = _settings()
    provider, model = get_router().pick(profile_id=profile_id)
    response = await provider.complete(
        [{"role": "user", "content": "用一句话回答：杭州西湖在哪个城市？"}],
        model=model,
        temperature=runtime_settings.temperature,
    )
    cost = provider.estimate_cost(response.usage, model)
    print(f"模型    : {model} ({profile_id or get_router().default_profile})")
    print(f"延迟    : {response.latency_ms} ms")
    print(f"用量    : {response.usage}")
    print(f"估算成本: ¥{cost:.6f}（以实际服务商账单为准）")
    print(f"回复    : {response.message.get('content')}")
    return EXIT_OK


async def _do_list_tools(only_mcp: bool = False) -> int:
    from agent.integrations.setup import build_registry

    registry, gateway = await build_registry()
    try:
        status_fn = getattr(gateway, "server_status", None)
        if callable(status_fn):
            status_names = {
                "connected": "已连接",
                "degraded": "已降级",
                "starting": "连接中",
                "not_started": "未启动",
            }
            print("\n=== MCP Server 状态 ===")
            for item in status_fn():
                state = status_names.get(item["status"], item["status"])
                quota = item["max_tools"] if item["max_tools"] is not None else "不限"
                print(
                    f"  {item['alias']}: {state}，发现 {item['discovered']} 个，"
                    f"保留 {item['selected']} 个，上限 {quota}"
                )
        specs = registry.specs()
        if only_mcp:
            specs = [spec for spec in specs if spec.kind == "mcp"]
        current_namespace = None
        for spec in specs:
            if spec.namespace != current_namespace:
                current_namespace = spec.namespace
                title = "本地工具" if spec.namespace == "local" else f"MCP · {spec.namespace}"
                print(f"\n=== {title} ===")
            approval = " [需审批]" if spec.requires_approval else ""
            print(f"  {spec.external_name}{approval}  超时 {spec.timeout_s:g}s")
            print(f"      {spec.description[:90]}")
            names = ", ".join(spec.parameters.get("properties", {})) or "无"
            print(f"      参数: {names}")
        native_count = sum(spec.kind == "native" for spec in specs)
        mcp_count = sum(spec.kind == "mcp" for spec in specs)
        print(f"\n合计 {len(specs)} 个工具（本地 {native_count}，MCP {mcp_count}）")
        if gateway.degraded_servers():
            print(f"[警告] 以下 Server 已降级：{sorted(gateway.degraded_servers())}")
        return EXIT_OK
    finally:
        await gateway.__aexit__(None, None, None)


async def _do_run(args) -> int:
    from agent.integrations.setup import build_registry
    from agent.memory.store import MemoryStore
    from agent.runtime.orchestrator import run_agent
    from agent.runtime.trace import Trace

    runtime_settings = _settings()
    trace = Trace()
    memory = MemoryStore() if runtime_settings.memory_enabled else None
    try:
        registry, gateway = await build_registry()
        try:
            output = await run_agent(
                args.query,
                registry=registry,
                max_steps=args.max_steps,
                trace=trace,
                memory=memory,
                session_id=args.session,
                model_profile=args.model_profile,
            )
        finally:
            await gateway.__aexit__(None, None, None)
        context = _context_from_trace(output["trace_path"]) if args.show_context else None
        if args.json:
            payload = {
                "run_id": output["run_id"],
                "session_id": output["session_id"],
                "status": output["status"],
                "answer": output["answer"],
                "itinerary": output["itinerary"],
                "issues": output["issues"],
                "trace_path": output["trace_path"],
                "messages_path": output["messages_path"],
                "itinerary_path": output["itinerary_path"],
            }
            if args.show_context:
                payload["context"] = context
            print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
        else:
            print(output["answer"] or "（模型未返回文本答案）")
            print(f"\n--- run {output['run_id']} · status={output['status']} ---")
            if output["session_id"]:
                print(f"session  : {output['session_id']}")
            print(f"trace    : {output['trace_path']}")
            print(f"messages : {output['messages_path']}")
            if output["itinerary_path"]:
                print(f"itinerary: {output['itinerary_path']}", flush=True)
            if args.show_context:
                _print_context_report(context)
        if args.show_messages:
            print("\n=== messages ===")
            print(json.dumps(output["messages"], ensure_ascii=False, indent=2), flush=True)
        memory_task = output.get("_memory_task")
        if memory_task is not None:
            await memory_task
        return EXIT_OK if output["status"] in ("finished", "submitted") else EXIT_EXTERNAL
    finally:
        trace.close()
        if memory is not None:
            memory.close()


def _context_from_trace(trace_path: str) -> dict[str, Any] | None:
    """Return the final assembled-context report and aggregate cache usage."""

    from agent.runtime.trace import replay

    events = replay(trace_path)
    reports = [item for item in events if item.get("event") == "context_assembled"]
    if not reports:
        return None
    report = dict(reports[-1])
    prompt_tokens = 0
    cached_tokens = 0
    for event in events:
        usage = event.get("usage")
        if not isinstance(usage, dict):
            continue
        prompt_tokens += _usage_number(usage.get("prompt_tokens"))
        cached_tokens += _usage_number(usage.get("cached_tokens"))
    report["cache_usage"] = {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "hit_rate": cached_tokens / prompt_tokens if prompt_tokens else None,
    }
    return report


def _usage_number(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _print_context_report(report: dict[str, Any] | None) -> None:
    print("\n=== 上下文报告 ===")
    if report is None:
        print("本次没有模型上下文装配记录。")
        return
    total = _usage_number(report.get("total_tokens"))
    budget = _usage_number(report.get("budget"))
    percentage = total / budget * 100 if budget else 0.0
    print(f"估算窗口占用: {total} / {budget} tokens ({percentage:.1f}%)")
    breakdown = report.get("breakdown") if isinstance(report.get("breakdown"), dict) else {}
    allocations = report.get("allocations") if isinstance(report.get("allocations"), dict) else {}
    labels = {
        "system": "系统",
        "tools": "工具定义",
        "memory": "记忆",
        "history": "历史",
        "latest": "最近工具回合",
        "reserve": "生成预留",
    }
    for key in ("system", "tools", "memory", "history", "latest", "reserve"):
        used = _usage_number(breakdown.get(key))
        allocated = _usage_number(allocations.get(key))
        print(f"  {labels[key]}: {used} / {allocated} tokens")
    print(f"缓存稳定前缀: {_usage_number(report.get('cache_prefix_tokens'))} tokens")
    print(
        "压缩: "
        f"{'已触发' if report.get('compressed') else '未触发'}"
        f"，次数 {_usage_number(report.get('compaction_count'))}"
        f"，已外部化结果 {_usage_number(report.get('externalized'))} 个"
    )
    dropped = report.get("tools_dropped")
    if isinstance(dropped, list) and dropped:
        print("裁剪工具: " + ", ".join(str(item) for item in dropped))
    cache = report.get("cache_usage")
    if isinstance(cache, dict) and cache.get("hit_rate") is not None:
        print(
            "缓存命中: "
            f"{_usage_number(cache.get('cached_tokens'))} / "
            f"{_usage_number(cache.get('prompt_tokens'))} tokens "
            f"({float(cache['hit_rate']) * 100:.1f}%)"
        )
    warnings = report.get("cache_warnings")
    if isinstance(warnings, list) and warnings:
        print("缓存警告: " + ", ".join(str(item) for item in warnings))


async def _do_dry_run(args) -> int:
    """Assemble a real registry-backed context view without calling an LLM."""

    from agent.integrations.setup import build_registry
    from agent.memory.inject import render_memory_context
    from agent.memory.store import MemoryStore
    from agent.prompting.assembly import assemble
    from agent.prompting.selection import capabilities_for_plan, pick_tool_names
    from agent.runtime.orchestrator import SYSTEM_PROMPT
    from agent.runtime.trace import Trace

    runtime_settings = _settings()
    trace = Trace()
    memory = MemoryStore() if runtime_settings.memory_enabled else None
    try:
        registry, gateway = await build_registry()
        try:
            profile = ""
            summary_text = ""
            if memory is not None:
                profile_items = memory.search("local-user", limit=6, record_hit=False)
                summary = memory.get_summary(args.session) if args.session else None
                profile, summary_text = render_memory_context(
                    profile_items,
                    summary,
                    budget_chars=runtime_settings.memory_inject_budget,
                    query=args.query,
                )
            available = registry.names
            selected = pick_tool_names(
                registry,
                capabilities_for_plan(None, args.query),
            )
            tools = registry.tool_schemas(selected)
            dropped = [name for name in available if name not in set(selected)]
            messages, report = assemble(
                system_prompt=SYSTEM_PROMPT,
                profile_text=profile,
                summary_text=summary_text,
                tool_schemas=tools,
                history=[{"role": "user", "content": args.query}],
                latest_results=[],
                tools_dropped=dropped,
            )
            trace.event("run_start", query=args.query, dry_run=True, tools_count=len(available))
            trace.event(
                "tools_trimmed",
                phase="intent",
                capabilities=sorted(capabilities_for_plan(None, args.query)),
                kept=len(tools),
                total=len(available),
                dropped=dropped,
            )
            trace.event(
                "context_assembled",
                step=0,
                forced_partial=False,
                **report.as_dict(),
            )
            trace.event("run_end", status="dry_run", steps=0)
            messages_path = trace.save_messages(messages)
        finally:
            await gateway.__aexit__(None, None, None)
        trace.close()
        context = _context_from_trace(str(trace.path))
        if args.json:
            print(
                json.dumps(
                    {
                        "run_id": trace.run_id,
                        "status": "dry_run",
                        "trace_path": str(trace.path),
                        "messages_path": messages_path,
                        "context": context,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                flush=True,
            )
        else:
            print("已组装上下文，未调用模型。")
            print(f"trace    : {trace.path}")
            print(f"messages : {messages_path}")
            _print_context_report(context)
        if args.show_messages:
            print("\n=== messages ===")
            print(json.dumps(messages, ensure_ascii=False, indent=2), flush=True)
        return EXIT_OK
    finally:
        trace.close()
        if memory is not None:
            memory.close()


def _do_show_memory() -> int:
    from agent.memory.store import MemoryStore

    store = MemoryStore()
    try:
        items = store.search("local-user", limit=50)
        print(f"当前用户记忆 {len(items)} 条：")
        for item in items:
            tag = "用户明示" if item.source in {"user_stated", "user_manual"} else "推断"
            print(
                f"  [{item.category}][{tag} c={item.confidence:.1f}] "
                f"{item.content}"
            )
        return EXIT_OK
    finally:
        store.close()


def _do_forget(keyword: str) -> int:
    from agent.memory.store import MemoryStore

    store = MemoryStore()
    try:
        count = store.forget("local-user", keyword)
        print(f"已删除 {count} 条与「{keyword}」相关的记忆")
        return EXIT_OK
    finally:
        store.close()


def _do_replay(trace_path: str, *, json_output: bool) -> int:
    """Print a saved trace without loading configuration or contacting services."""

    from agent.runtime.trace import replay

    events = replay(trace_path)
    if json_output:
        print(
            json.dumps(
                {"trace_path": trace_path, "events": events},
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
    else:
        for event in events:
            print(json.dumps(event, ensure_ascii=False, separators=(",", ":")))
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.version:
        print(f"travel-agent {__version__}")
        return EXIT_OK

    if args.replay:
        try:
            return _do_replay(args.replay, json_output=args.json)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
            print(f"[回放失败] {type(error).__name__}: {error}", file=sys.stderr)
            return EXIT_INTERNAL

    if args.list_models:
        try:
            from agent.llm.router import get_router

            for item in get_router().list_profiles():
                state = "已配置" if item["configured"] else "未配置"
                print(f"{item['id']}: {item['label']} ({item['model']}) [{state}]")
            return EXIT_OK
        except (ConfigError, OSError, ValueError) as error:
            print(f"[配置错误] {error}", file=sys.stderr)
            return EXIT_CONFIG

    if args.show_memory or args.forget is not None:
        try:
            return _do_show_memory() if args.show_memory else _do_forget(args.forget)
        except Exception as error:  # noqa: BLE001 - CLI must return readable errors
            print(f"[记忆操作失败] {type(error).__name__}: {error}", file=sys.stderr)
            return EXIT_INTERNAL

    if args.dry_run:
        if not args.query:
            build_parser().print_help()
            return EXIT_OK
        try:
            return asyncio.run(_do_dry_run(args))
        except Exception as error:  # noqa: BLE001 - CLI must return readable errors
            print(f"[上下文预览失败] {type(error).__name__}: {error}", file=sys.stderr)
            return EXIT_INTERNAL

    if args.ping or args.ping_model:
        try:
            return asyncio.run(_do_ping(args.ping_model or args.model_profile))
        except ConfigError as error:
            print(f"[配置错误] 请检查 .env：{error}", file=sys.stderr)
            return EXIT_CONFIG
        except Exception as error:  # noqa: BLE001 - CLI must return readable errors
            print(f"[模型调用失败] {type(error).__name__}: {error}", file=sys.stderr)
            return EXIT_INTERNAL
    if args.list_tools or args.list_mcp_tools:
        try:
            return asyncio.run(_do_list_tools(only_mcp=args.list_mcp_tools))
        except Exception as error:  # noqa: BLE001 - CLI must return readable errors
            print(f"[工具清单失败] {type(error).__name__}: {error}", file=sys.stderr)
            return EXIT_INTERNAL
    if not args.query:
        build_parser().print_help()
        return EXIT_OK
    try:
        from agent.llm.router import get_router

        get_router().pick(profile_id=args.model_profile)
        return asyncio.run(_do_run(args))
    except ConfigError as error:
        print(f"[配置错误] 请检查 .env：{error}", file=sys.stderr)
        return EXIT_CONFIG
    except Exception as error:  # noqa: BLE001 - CLI must return readable errors
        print(f"[运行失败] {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_INTERNAL


if __name__ == "__main__":
    raise SystemExit(main())
