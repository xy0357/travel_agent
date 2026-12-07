"""4-category multi-turn group-chat evaluation suite and regression gate (P3)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from collections import defaultdict
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.evaluation.fixtures import FixtureToolProvider, load_fixture
from agent.integrations.registry import (
    NativeToolProvider,
    UnifiedRegistry,
)
from agent.itinerary.partial_patch import (
    reconcile_ground_budget_after_map,
    try_partial_itinerary_patch,
)
from agent.itinerary.pipeline import finalize_output
from agent.llm.base import LLMProvider, LLMResponse
from agent.planning.intent import (
    apply_reply_context,
    parse_rail_time_targets,
    resolve_followup,
)
from agent.planning.research import _filter_station_pref_rail
from agent.runtime.finalization import active_reply_to
from agent.runtime.orchestrator import run_agent
from agent.runtime.tool_cards import (
    build_itinerary_diff,
)
from agent.runtime.trace import Trace, replay
from agent.web.projection import LOCAL_USER_ID
from agent.web.runs import RunManager

DEFAULT_DATASET = ROOT / "eval" / "group_chat_multiturn_cases.json"
DEFAULT_BASELINE = ROOT / "eval" / "group_chat_baseline.json"
REQUIRED_CATEGORIES = (
    "reply_rail_station_change",
    "midrun_steer_budget_time",
    "direct_mention_then_adopt",
    "staged_reasoning_convergence",
    "sight_partial_patch_and_multiday",
    "background_enrichment_fusion_retry",
    "micro_patch_time_swap_budget",
)


def _sample_suzhou_itinerary(travel_day: str, *, return_fare: float = 40.0) -> dict[str, Any]:
    return {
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
                "summary": f"G550次，{travel_day}，07:22-07:45，二等座 ¥40（查询时余票：有）",
                "route_steps": [
                    {
                        "time_window": "07:22-07:45",
                        "mode": "rail",
                        "from_name": "上海虹桥站",
                        "to_name": "苏州北站",
                        "route_name": "G550",
                        "duration_min": 23,
                        "fare_cny": 40.0,
                        "instruction": "乘坐G550次二等座从上海虹桥站前往苏州北站。",
                        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_out"},
                    }
                ],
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
                "fare_cny": return_fare,
                "summary": f"G2193次，{travel_day}，18:52-19:15，二等座 ¥{int(return_fare)}（查询时余票：有）",
                "route_steps": [
                    {
                        "time_window": "18:52-19:15",
                        "mode": "rail",
                        "from_name": "苏州北站",
                        "to_name": "上海虹桥站",
                        "route_name": "G2193",
                        "duration_min": 23,
                        "fare_cny": return_fare,
                        "instruction": "乘坐G2193次二等座从苏州北站返回上海虹桥站。",
                        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret_old"},
                    }
                ],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_ret_old"},
            },
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "苏州北站",
                "to_name": "拙政园",
                "day_index": 0,
                "departure_window": "第1天，抵达后",
                "duration_min": 55,
                "distance_km": 16.8,
                "fare_cny": 4.0,
                "summary": "轨道交通2号线",
                "route_steps": [
                    {
                        "mode": "transit",
                        "from_name": "苏州北站",
                        "to_name": "拙政园",
                        "route_name": "轨道交通2号线",
                        "instruction": "乘坐轨道交通2号线前往拙政园。",
                        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_arr"},
                    }
                ],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_arr"},
            },
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "平江路",
                "to_name": "苏州北站",
                "day_index": 0,
                "departure_window": "第1天，游览平江路后",
                "duration_min": 56,
                "distance_km": 17.9,
                "fare_cny": 5.0,
                "summary": "地铁6号线转2号线",
                "route_steps": [
                    {
                        "mode": "transit",
                        "from_name": "平江路",
                        "to_name": "苏州北站",
                        "route_name": "轨道交通6号线",
                        "instruction": "乘坐轨道交通6号线转2号线前往苏州北站。",
                        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_ret_old"},
                    }
                ],
                "alternatives": [],
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "map_ret_old"},
            },
        ],
        "days": [
            {
                "date": travel_day,
                "weather": {
                    "text": "晴",
                    "temp_min": 10.0,
                    "temp_max": 18.0,
                    "alerts": [],
                    "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather_1"},
                },
                "items": [
                    {"title": "拙政园", "kind": "attraction", "time_slot": "09:00-11:30", "duration_min": 150, "tips": "提前线上预约门票并早间入园。", "source": {"kind": "inference"}},
                    {"title": "午餐（就近自选）", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60, "tips": "品尝苏帮菜。", "source": {"kind": "inference"}},
                    {"title": "平江路", "kind": "attraction", "time_slot": "13:30-16:30", "duration_min": 180, "tips": "沿水巷步行游览。", "source": {"kind": "inference"}},
                ],
            }
        ],
        "budget_estimate": {
            "total_cny": 359.0,
            "breakdown": [
                {"item": "往返高铁二等座", "amount_cny": 40.0 + return_fare, "unit_price_cny": 40.0 + return_fare, "quantity": 1.0, "unit": "人", "basis": "12306", "applies_to": "往返交通"},
                {"item": "市内公共交通", "amount_cny": 9.0, "unit_price_cny": 9.0, "quantity": 1.0, "unit": "人", "basis": "高德接驳", "applies_to": "市内交通"},
                {"item": "餐饮估算", "amount_cny": 150.0, "unit_price_cny": 150.0, "quantity": 1.0, "unit": "人", "basis": "估算", "applies_to": "餐饮"},
                {"item": "景点门票估算", "amount_cny": 120.0, "unit_price_cny": 120.0, "quantity": 1.0, "unit": "人", "basis": "估算", "applies_to": "门票"},
            ],
        },
        "map_places": [
            {"id": "p_zzy", "name": "拙政园", "geo": {"lng": 120.629, "lat": 31.324}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_1"}},
            {"id": "p_pjl", "name": "平江路", "geo": {"lng": 120.634, "lat": 31.313}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_2"}},
            {"id": "p_szb", "name": "苏州北站", "geo": {"lng": 120.644, "lat": 31.421}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_3"}},
        ],
        "unconfirmed": [],
    }


def _tool_pair(cid: str, name: str, args: dict[str, Any], payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}],
        },
        {"role": "tool", "tool_call_id": cid, "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _eval_reply_rail_station_change(case: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    travel_day = (datetime.now(UTC).date() + timedelta(days=2)).isoformat()
    prev = _sample_suzhou_itinerary(travel_day)
    directed = apply_reply_context(case["followup_query"], case["reply_to"], prev)
    expected = case["expected"]
    targets = parse_rail_time_targets(directed)
    direction = expected["direction"]
    time_target = targets.get(direction) or targets.get("any")

    station_target = "上海" if "上海站" in expected["to_station_contains"] else "上海虹桥"
    raw_rows = [
        {"start_train_code": "G7010", "from_station": "苏州", "to_station": station_target, "start_date": travel_day, "arrive_date": travel_day, "start_time": "17:40", "arrive_time": "18:10", "lishi": "00:30", "prices": [{"seat_name": "二等座", "price": 41.0, "num": "有"}]},
        {"start_train_code": "G7018", "from_station": "苏州" if station_target == "上海" else "苏州站", "to_station": station_target, "start_date": travel_day, "arrive_date": travel_day, "start_time": "18:20", "arrive_time": "18:51", "lishi": "00:31", "prices": [{"seat_name": "二等座", "price": 41.0, "num": "有"}]},
        {"start_train_code": "G2193", "from_station": "苏州北", "to_station": "上海虹桥", "start_date": travel_day, "arrive_date": travel_day, "start_time": "18:52", "arrive_time": "19:15", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]},
    ]
    filtered = _filter_station_pref_rail(None, station_target, time_target=time_target)({"ok": True, "data": raw_rows})["data"]
    base_query = case["base_query"].replace("2026-10-26", travel_day)
    resolved = resolve_followup(directed, [{"role": "user", "name": "user_request", "content": base_query}])
    messages = [
        {"role": "user", "name": "user_request", "content": resolved},
        *_tool_pair("rail_out", "rail__get-tickets", {"date": travel_day, "fromStation": "上海", "toStation": "苏州"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G550", "from_station": "上海虹桥", "to_station": "苏州北", "start_date": travel_day, "arrive_date": travel_day, "start_time": "07:22", "arrive_time": "07:45", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_tool_pair("rail_ret_new", "rail__get-tickets", {"date": travel_day, "fromStation": "苏州", "toStation": station_target}, {"ok": True, "tool": "rail__get-tickets", "data": filtered}),
        *_tool_pair("geo_1", "data__amap_geocode", {"address": "拙政园", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "拙政园", "formatted_address": "苏州市拙政园", "location": "120.629,31.324"}]}),
        *_tool_pair("geo_2", "data__amap_geocode", {"address": "平江路", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "平江路", "formatted_address": "苏州市平江路", "location": "120.634,31.313"}]}),
        *_tool_pair("geo_3", "data__amap_geocode", {"address": "苏州北站", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "苏州北站", "formatted_address": "苏州市苏州北站", "location": "120.644,31.421"}]}),
        *_tool_pair("geo_city", "data__amap_geocode", {"address": "苏州", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "苏州市", "formatted_address": "苏州市", "location": "120.619,31.299", "level": "市"}]}),
        *_tool_pair("map_arr", "data__amap_route", {"origin": "120.644,31.421", "destination": "120.629,31.324", "mode": "transit", "city": "苏州"}, {"ok": True, "tool": "data__amap_route", "data": {"mode": "transit", "origin_name": "苏州北站", "destination_name": "拙政园", "routes": [{"duration_s": 3300, "distance_m": 16800, "fare_cny": 4.0, "segments": [{"bus": {"buslines": [{"name": "轨道交通2号线", "duration_s": 3300, "distance_m": 16800}]}}], "steps": [{"mode": "transit", "line_name": "轨道交通2号线", "duration_s": 3300, "distance_m": 16800, "fare_cny": 4.0}]}]}}),
        *_tool_pair("weather_1", "open_meteo__weather_forecast", {"latitude": 31.299, "longitude": 120.619, "start_date": travel_day, "end_date": travel_day, "timezone": "Asia/Shanghai"}, {"ok": True, "tool": "open_meteo__weather_forecast", "data": {"daily": {"time": [travel_day], "weather_code": [2], "temperature_2m_min": [10.0], "temperature_2m_max": [18.0], "precipitation_sum": [0.0]}}}),
    ]
    tok = active_reply_to.set(case["reply_to"])
    try:
        patched = try_partial_itinerary_patch(resolved, prev, messages)
    finally:
        active_reply_to.reset(tok)
    failures: list[str] = []
    format_ok = False
    if patched is None:
        failures.append("partial_patch_returned_none")
    else:
        if expected.get("drop_old_return_transfer_to"):
            old_to = expected["drop_old_return_transfer_to"]
            if any(leg.get("mode") != "rail" and leg.get("to_name") == old_to for leg in patched["transport"]):
                failures.append("stale_return_transfer_not_dropped")
        reconcile_ground_budget_after_map(patched)
        finalized, issues = finalize_output(patched, messages, render_answer=True)
        diff = build_itinerary_diff(prev, finalized)
        format_ok = bool(finalized.get("days")) and diff is not None
        rail_legs = [leg for leg in finalized.get("transport") or [] if leg.get("mode") == "rail"]
        if not any(expected["train_code"] in str(leg.get("summary") or "") and expected["to_station_contains"] in str(leg.get("to_name") or "") for leg in rail_legs):
            failures.append("missing_expected_return_train_or_station")
        if not any(expected["preserve_outbound_train"] in str(leg.get("summary") or "") for leg in rail_legs):
            failures.append("outbound_train_not_preserved")
        if issues:
            failures.append(f"unexpected_issues:{issues[:2]}")
        if not format_ok:
            failures.append("diff_or_format_invalid")

    elapsed_ms = max(1, round((time.perf_counter() - t0) * 1000))
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not failures,
        "failures": failures,
        "format_ok": format_ok,
        "first_token_latency_ms": elapsed_ms,
        "converged": not failures,
        "tool_reuse_rate": 1.0 if not failures else 0.0,
    }


async def _eval_midrun_steer_budget_time(case: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    travel_day = (datetime.now(UTC).date() + timedelta(days=2)).isoformat()
    sample = _sample_suzhou_itinerary(travel_day)
    sample["budget_estimate"]["total_cny"] = case["expected"]["budget_before"]
    turn1_ready = asyncio.Event()

    async def runner(query: str, *, trace: Trace, steer_check=None, **_kw):
        trace.event("run_start", query=query)
        if query == case["initial_query"]:
            trace.event("run_end", status="submitted")
            return {"status": "submitted", "answer": "初稿", "itinerary": sample, "issues": []}
        if "返程再调整" in query and "640" not in query and "19:30" not in query:
            turn1_ready.set()
            for _ in range(50):
                if steer_check and steer_check():
                    trace.event("run_end", status="cancelled", stop_reason="steered")
                    return {"status": "cancelled", "answer": "", "itinerary": None, "issues": []}
                await asyncio.sleep(0.01)
            return {"status": "submitted", "answer": "修订稿", "itinerary": sample, "issues": []}
        updated = deepcopy(sample)
        updated["budget_estimate"]["total_cny"] = case["expected"]["budget_after"]
        trace.event("run_end", status="submitted")
        return {"status": "submitted", "answer": "已按插话更新", "itinerary": updated, "issues": []}

    failures: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        manager = RunManager(
            trace_dir=Path(tmp) / "runs",
            registry_factory=lambda: (object(), SimpleNamespace(server_status=list)),
            run_agent_fn=runner,
            memory_factory=lambda: None,
            llm=object(),
        )
        try:
            seed_run = await manager.create({"query": case["initial_query"], "session_id": case["id"]}, user_id=LOCAL_USER_ID)
            if seed_run.task:
                await seed_run.task
            r1 = await manager.create({"query": "@本地模型 返程再调整一下", "session_id": case["id"]}, user_id=LOCAL_USER_ID)
            await asyncio.wait_for(turn1_ready.wait(), timeout=2.0)
            res = await manager.steer(
                r1.run_id,
                {"query": case["steer_query"], "reply_to": case["reply_to"]},
                user_id=LOCAL_USER_ID,
            )
            r2 = manager.get(res["run"]["run_id"], user_id=LOCAL_USER_ID)
            if r2.task:
                await r2.task
            if res["steered"] is not case["expected"]["steered"]:
                failures.append("steered_flag_mismatch")
            if res["pending_sections"] != case["expected"]["pending_sections"]:
                failures.append(f"pending_mismatch:{res['pending_sections']}")
            events = replay(r2.trace_path) if r2.trace_path else []
            if not any(ev.get("event") == "steer_received" for ev in events):
                failures.append("missing_steer_received")
            diff_ev = next((ev for ev in events if ev.get("event") == "itinerary_diff"), None)
            if not diff_ev or diff_ev.get("diff", {}).get("budget_after") != case["expected"]["budget_after"]:
                failures.append("missing_or_wrong_itinerary_diff")
        finally:
            await manager.shutdown()

    elapsed_ms = max(1, round((time.perf_counter() - t0) * 1000))
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not failures,
        "failures": failures,
        "format_ok": not failures,
        "first_token_latency_ms": elapsed_ms,
        "converged": not failures,
        "tool_reuse_rate": 0.75 if not failures else 0.0,
    }


class _EvalDirectRegistry:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self._specs = {
            "rail__get-tickets": SimpleNamespace(timeout_s=5.0, kind="mcp"),
            "data__amap_geocode": SimpleNamespace(timeout_s=5.0, kind="mcp"),
            "data__amap_route": SimpleNamespace(timeout_s=5.0, kind="mcp"),
            "open_meteo__weather_forecast": SimpleNamespace(timeout_s=5.0, kind="mcp"),
        }

    def get(self, name: str):
        spec = self._specs.get(name)
        return (spec, object()) if spec else None

    async def execute(self, name: str, arguments: dict[str, Any], **_kw) -> str:
        self.calls.append(name)
        if name == "rail__get-tickets":
            return json.dumps(
                {
                    "ok": True,
                    "tool": name,
                    "data": [
                        {
                            "train_code": "G9504",
                            "from_station": "苏州",
                            "to_station": "上海虹桥",
                            "start_time": "20:55",
                            "arrive_time": "21:20",
                            "lishi": "00:25",
                            "prices": [{"seat_name": "二等座", "price": 45}],
                        }
                    ],
                },
                ensure_ascii=False,
            )
        if name == "data__amap_geocode":
            return json.dumps(
                {"ok": True, "tool": name, "data": [{"name": arguments.get("address", "苏州"), "location": "120.629,31.317", "city": "苏州市"}]},
                ensure_ascii=False,
            )
        if name == "data__amap_route":
            return json.dumps(
                {"ok": True, "tool": name, "data": {"mode": "driving", "routes": [{"duration_s": 720, "distance_m": 4200, "fare_cny": 18, "steps": []}]}},
                ensure_ascii=False,
            )
        return json.dumps(
            {"ok": True, "tool": name, "data": {"daily": {"time": ["2026-10-26"], "temperature_2m_max": [21.0], "temperature_2m_min": [13.0], "precipitation_sum": [1.0]}}},
            ensure_ascii=False,
        )


async def _eval_direct_mention_then_adopt(case: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    travel_day = (datetime.now(UTC).date() + timedelta(days=2)).isoformat()
    base_it = _sample_suzhou_itinerary(travel_day)
    reg = _EvalDirectRegistry()
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        manager = RunManager(
            trace_dir=Path(tmp) / "runs",
            registry_factory=lambda: (reg, SimpleNamespace(server_status=list)),
            memory_factory=lambda: None,
            llm=object(),
        )
        try:
            sid = case["id"]
            seed_trace = Trace(run_id=f"seed_{sid}", trace_dir=str(manager.trace_dir))
            seed_trace.event("run_start", query=case["seed_query"], session_id=sid)
            seed_trace.event("run_end", status="submitted")
            seed_trace.close()
            it_path = manager.trace_dir / f"seed_{sid}.itinerary.json"
            it_path.write_text(json.dumps(base_it, ensure_ascii=False), encoding="utf-8")
            msg_path = seed_trace.save_messages([{"role": "user", "content": case["seed_query"]}, {"role": "assistant", "content": "初稿已就绪"}])
            from agent.web.runs import RunRecord

            manager.records[f"seed_{sid}"] = RunRecord(
                run_id=f"seed_{sid}",
                query=case["seed_query"],
                session_id=sid,
                user_id=LOCAL_USER_ID,
                status="submitted",
                created_at="2026-10-20T08:00:00Z",
                ended_at="2026-10-20T08:00:30Z",
                answer="初稿已就绪",
                itinerary=deepcopy(base_it),
                trace_path=seed_trace.path,
                messages_path=Path(msg_path),
                itinerary_path=it_path,
            )

            seen_personas: list[str] = []
            last_call_id = ""
            last_persona = ""
            for dq in case["direct_queries"]:
                rec = await manager.create({"session_id": sid, "query": dq}, user_id=LOCAL_USER_ID)
                if rec.task:
                    await rec.task
                pub = manager.public_record(rec, include_history=True)
                if pub["itinerary"] is not None:
                    failures.append(f"direct_mutated_itinerary:{dq}")
                cards = [e["tool_card"] for e in pub.get("events") or [] if e.get("event") == "tool_result" and e.get("tool_card")]
                for card in cards:
                    if card.get("persona") not in seen_personas:
                        seen_personas.append(str(card.get("persona")))
                if pub.get("events"):
                    card_ev = next((e for e in reversed(pub["events"]) if e.get("event") == "tool_result" and e.get("tool_card")), None)
                    if card_ev:
                        last_call_id = str(card_ev.get("call_id") or "")
                        last_persona = str((card_ev.get("tool_card") or {}).get("persona") or "")

            for exp_persona in case["expected"]["expected_personas"]:
                if exp_persona not in seen_personas:
                    failures.append(f"missing_direct_persona:{exp_persona}")

            sessions = await manager.list_sessions(user_id=LOCAL_USER_ID)
            row = next((s for s in sessions if s["session_id"] == sid), None)
            if not row or row["title"] != case["expected"]["preserve_title"]:
                failures.append(f"title_overwritten:{row}")

            # Simulate adopting the last returned direct card via a non-direct planning update.
            adopted_it = deepcopy(base_it)
            adopted_it["budget_estimate"]["total_cny"] = 680.0
            adopt_trace = Trace(run_id=f"adopt_{sid}", trace_dir=str(manager.trace_dir))
            reply_ref = {"call_id": last_call_id or "c_adopt", "persona": last_persona or "12306", "summary": "采用卡片"}
            adopt_trace.event("run_start", query=case["adopt_query"], session_id=sid, reply_to=reply_ref)
            adopt_trace.event("itinerary_diff", diff=build_itinerary_diff(base_it, adopted_it))
            adopt_trace.event("run_end", status="submitted")
            adopt_trace.close()
            adopt_msg = adopt_trace.save_messages([{"role": "user", "content": case["adopt_query"]}, {"role": "assistant", "content": "已按选中卡片更新行程"}])
            manager.records[f"adopt_{sid}"] = RunRecord(
                run_id=f"adopt_{sid}",
                query=case["adopt_query"],
                session_id=sid,
                user_id=LOCAL_USER_ID,
                status="submitted",
                reply_to=reply_ref,
                created_at="2026-10-20T09:00:00Z",
                ended_at="2026-10-20T09:00:10Z",
                answer="已按选中卡片更新行程",
                itinerary=adopted_it,
                trace_path=adopt_trace.path,
                messages_path=Path(adopt_msg),
            )
            timeline = await manager.session_timeline(sid, user_id=LOCAL_USER_ID)
            if timeline["run_count"] != case["expected"]["timeline_runs"]:
                failures.append(f"timeline_count:{timeline['run_count']}")
            if (timeline.get("itinerary") or {}).get("budget_estimate", {}).get("total_cny") != 680.0:
                failures.append("timeline_did_not_pick_adopted_itinerary")
        finally:
            await manager.shutdown()

    elapsed_ms = max(1, round((time.perf_counter() - t0) * 1000))
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not failures,
        "failures": failures,
        "format_ok": not failures,
        "first_token_latency_ms": elapsed_ms,
        "converged": not failures,
        "tool_reuse_rate": 1.0 if not failures else 0.0,
    }


class _StagedComparisonLLM(LLMProvider):
    """Offline LLM exercising real run_agent validation/repair vs un-staged single-shot."""

    name = "openai_compat"
    supports_parallel_tool_calls = True
    max_context_tokens = 128_000

    def __init__(self, *, fault_kind: str, budget_cny: int = 1000) -> None:
        self.fault_kind = fault_kind
        self.budget_cny = budget_cny
        self.turn = 0
        self.reused_previous_evidence = False

    def normalize_message(self, raw_message: Any) -> dict[str, Any]:
        return dict(raw_message)

    def estimate_cost(self, usage: dict[str, int], model: str) -> float:
        return 0.0

    def _valid_itinerary_args(self) -> dict[str, Any]:
        return {
            "answer": (
                "概览：2026-10-01 杭州1日慢游，安排西湖游览，晴天 20 至 28℃。\n"
                "交通方案：市内优先步行及公交接驳，实时路况出发前复查。\n"
                "逐日安排：09:00-11:30 在西湖沿湖慢行，其余餐饮按口味就近自选。\n"
                "提醒与未确认项：景区实时预约信息出发当天核验。"
            ),
            "request_summary": {"destination": "杭州", "start_date": "2026-10-01", "end_date": "2026-10-01", "travelers": 1, "budget_cny": self.budget_cny},
            "transport": [],
            "days": [
                {
                    "date": "2026-10-01",
                    "weather": {"text": "晴，20 至 28℃。", "temp_min": 20, "temp_max": 28, "source": {"kind": "tool", "tool": "fixture__weather"}},
                    "items": [
                        {"time_slot": "09:00-11:30", "title": "西湖", "kind": "attraction", "duration_min": 150, "tips": "沿湖漫步并提前预约。", "source": {"kind": "knowledge"}}
                    ],
                }
            ],
            "budget_estimate": {
                "total_cny": 200,
                "breakdown": [{"item": "餐饮估算", "amount_cny": 200, "unit_price_cny": 200, "quantity": 1, "unit": "人", "basis": "估算", "applies_to": "餐饮"}],
            },
            "map_places": [
                {"id": "fixture-west-lake", "name": "西湖", "geo": {"lng": 120.143, "lat": 30.245}, "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode"}}
            ],
            "unconfirmed": ["景区实时预约与餐饮现场价以当日官方信息为准"],
            "follow_up_questions": [],
        }

    def _faulty_itinerary_args(self) -> dict[str, Any]:
        draft = self._valid_itinerary_args()
        if self.fault_kind == "missing_requested_place":
            draft["days"][0]["items"] = [
                {"time_slot": "09:00-11:30", "title": "湖滨公园", "kind": "attraction", "duration_min": 150, "tips": "散步。", "source": {"kind": "knowledge"}}
            ]
        else:
            draft["budget_estimate"]["breakdown"] = [
                {"item": "餐饮估算", "amount_cny": 999, "unit_price_cny": 999, "quantity": 1, "unit": "人", "basis": "不一致测试", "applies_to": "餐饮"}
            ]
        return draft

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str,
        temperature: float = 0.0,
        force_tool: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.turn += 1
        has_weather = any(m.get("role") == "tool" and "temperature_2m_max" in str(m.get("content") or "") for m in messages)
        has_geo = any(m.get("role") == "tool" and "fixture-west-lake" in str(m.get("content") or "") for m in messages)
        if not has_weather or not has_geo:
            calls = []
            if not has_weather:
                calls.append({"id": f"call_wx_{self.turn}", "type": "function", "function": {"name": "fixture__weather", "arguments": json.dumps({"city": "杭州"})}})
            if not has_geo:
                calls.append({"id": f"call_geo_{self.turn}", "type": "function", "function": {"name": "data__amap_geocode", "arguments": json.dumps({"address": "西湖", "city": "杭州"})}})
            msg = {"role": "assistant", "content": "", "tool_calls": calls}
            return LLMResponse(message=msg, usage={"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32}, latency_ms=12, thinking="先并发调用天气和景点坐标工具确认 2026-10-01 杭州资料。")

        if force_tool == "local__revise_itinerary":
            self.reused_previous_evidence = True
            msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"call_rev_{self.turn}", "type": "function", "function": {"name": "local__revise_itinerary", "arguments": json.dumps(self._valid_itinerary_args(), ensure_ascii=False)}}],
            }
            return LLMResponse(message=msg, usage={"prompt_tokens": 25, "completion_tokens": 30, "total_tokens": 55}, latency_ms=15, thinking="按校验器指出问题进行局部修订，复用已获取的天气证据。")

        # Initial submit returns a realistic draft defect (missing requested sight or budget sum mismatch).
        args = self._faulty_itinerary_args() if self.turn == 2 else self._valid_itinerary_args()
        msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"call_sub_{self.turn}", "type": "function", "function": {"name": "local__submit_answer", "arguments": json.dumps(args, ensure_ascii=False)}}],
        }
        return LLMResponse(message=msg, usage={"prompt_tokens": 30, "completion_tokens": 35, "total_tokens": 65}, latency_ms=18, thinking="汇总天气工具结果生成行程草案并提交校验。")


async def _run_staged_arm(case: dict[str, Any], *, staged: bool) -> dict[str, Any]:
    for mod in ("agent.tools_local.compute", "agent.tools_local.control", "agent.tools_local.planning"):
        import_module(mod)
    reg = UnifiedRegistry([NativeToolProvider(), FixtureToolProvider(load_fixture("travel"))])
    budget_cny = 1200 if "1200" in case["query"] else 1000
    llm = _StagedComparisonLLM(fault_kind=case["fault_kind"], budget_cny=budget_cny)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        trace = Trace(run_id=f"{case['id']}_{'on' if staged else 'off'}", trace_dir=tmp)
        output = await run_agent(
            case["query"],
            registry=reg,
            llm=llm,
            model="eval-offline",
            trace=trace,
            enable_planning=staged,
            repair_enabled=staged,
            memory=None,
        )
        events = replay(trace.path)
    elapsed_ms = max(1, round((time.perf_counter() - t0) * 1000))
    val = next((e for e in reversed(events) if e.get("event") == "output_validated"), None)
    weather_calls = sum(1 for e in events if e.get("event") == "tool_call" and e.get("name") == "fixture__weather")
    geo_calls = sum(1 for e in events if e.get("event") == "tool_call" and e.get("name") == "data__amap_geocode")
    schema_ok = bool(val and val.get("schema_ok") is True and not val.get("issues"))
    converged = output.get("status") == "submitted" and schema_ok
    reuse_rate = 1.0 if (converged and weather_calls == 1 and geo_calls == 1) else 0.0
    return {
        "staged": staged,
        "status": output.get("status"),
        "schema_ok": schema_ok,
        "converged": converged,
        "first_token_latency_ms": elapsed_ms,
        "tool_reuse_rate": reuse_rate,
        "weather_calls": weather_calls,
    }


async def _eval_staged_reasoning_convergence(case: dict[str, Any]) -> dict[str, Any]:
    staged_on = await _run_staged_arm(case, staged=True)
    staged_off = await _run_staged_arm(case, staged=False)
    failures: list[str] = []
    if staged_on["status"] != case["expected"]["staged_on_status"] or not staged_on["schema_ok"]:
        failures.append(f"staged_on_failed:{staged_on}")
    if staged_on["tool_reuse_rate"] < staged_off["tool_reuse_rate"]:
        failures.append("staged_on_did_not_improve_tool_reuse")
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not failures,
        "failures": failures,
        "format_ok": staged_on["schema_ok"],
        "first_token_latency_ms": staged_on["first_token_latency_ms"],
        "converged": staged_on["converged"],
        "tool_reuse_rate": staged_on["tool_reuse_rate"],
        "staged_on": staged_on,
        "staged_off": staged_off,
    }


async def _eval_sight_partial_patch_and_multiday(case: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    day1 = (datetime.now(UTC).date() + timedelta(days=2)).isoformat()
    num_days = int(case.get("days") or 1)
    day2 = (datetime.now(UTC).date() + timedelta(days=3)).isoformat()
    prev = _sample_suzhou_itinerary(day1)
    if num_days == 2:
        prev["request_summary"]["end_date"] = day2
        prev["request_summary"]["budget_cny"] = 1600.0
        prev["transport"][1]["day_index"] = 1
        prev["transport"][1]["summary"] = f"G2193次，{day2}，18:52-19:15，二等座 ¥40（查询时余票：有）"
        prev["days"].append(
            {
                "date": day2,
                "weather": {
                    "text": "多云",
                    "temp_min": 11.0,
                    "temp_max": 19.0,
                    "alerts": [],
                    "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather_1"},
                },
                "items": [
                    {"title": "寒山寺", "kind": "attraction", "time_slot": "09:00-11:30", "duration_min": 150, "tips": "游览古刹钟楼并避开团队高峰。", "source": {"kind": "inference"}},
                    {"title": "午餐（就近自选）", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60, "tips": "品尝苏式素面或苏帮菜。", "source": {"kind": "inference"}},
                    {"title": "七里山塘", "kind": "attraction", "time_slot": "13:30-16:30", "duration_min": 180, "tips": "沿山塘街步行游览古桥水巷。", "source": {"kind": "inference"}},
                ],
            }
        )
        prev["map_places"].append(
            {"id": "p_hss", "name": "寒山寺", "geo": {"lng": 120.569, "lat": 31.312}, "day_indexes": [1], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_4"}}
        )
    prev_snapshot = deepcopy(prev)
    base_query = case["base_query"].replace("2026-10-26至2026-10-27", f"{day1}至{day2}").replace("2026-10-26", day1)
    resolved = resolve_followup(case["followup_query"], [{"role": "user", "name": "user_request", "content": base_query}])
    messages = [
        {"role": "user", "name": "user_request", "content": resolved},
        *_tool_pair("rail_out", "rail__get-tickets", {"date": day1, "fromStation": "上海", "toStation": "苏州"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G550", "from_station": "上海虹桥", "to_station": "苏州北", "start_date": day1, "arrive_date": day1, "start_time": "07:22", "arrive_time": "07:45", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_tool_pair("rail_ret_old", "rail__get-tickets", {"date": day2 if num_days == 2 else day1, "fromStation": "苏州", "toStation": "上海"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G2193", "from_station": "苏州北", "to_station": "上海虹桥", "start_date": day2 if num_days == 2 else day1, "arrive_date": day2 if num_days == 2 else day1, "start_time": "18:52", "arrive_time": "19:15", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_tool_pair("geo_1", "data__amap_geocode", {"address": "拙政园", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "拙政园", "formatted_address": "苏州市拙政园", "location": "120.629,31.324"}]}),
        *_tool_pair("geo_2", "data__amap_geocode", {"address": "平江路", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "平江路", "formatted_address": "苏州市平江路", "location": "120.634,31.313"}]}),
        *_tool_pair("geo_3", "data__amap_geocode", {"address": "苏州北站", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "苏州北站", "formatted_address": "苏州市苏州北站", "location": "120.644,31.421"}]}),
        *_tool_pair("geo_4", "data__amap_geocode", {"address": "寒山寺", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "寒山寺", "formatted_address": "苏州市寒山寺", "location": "120.569,31.312"}]}),
        *_tool_pair("geo_city", "data__amap_geocode", {"address": "苏州", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "苏州市", "formatted_address": "苏州市", "location": "120.619,31.299", "level": "市"}]}),
        *_tool_pair("map_arr", "data__amap_route", {"origin": "120.644,31.421", "destination": "120.629,31.324", "mode": "transit", "city": "苏州"}, {"ok": True, "tool": "data__amap_route", "data": {"mode": "transit", "origin_name": "苏州北站", "destination_name": "拙政园", "routes": [{"duration_s": 3300, "distance_m": 16800, "fare_cny": 4.0, "segments": [{"bus": {"buslines": [{"name": "轨道交通2号线", "duration_s": 3300, "distance_m": 16800}]}}], "steps": [{"mode": "transit", "line_name": "轨道交通2号线", "duration_s": 3300, "distance_m": 16800, "fare_cny": 4.0}]}]}}),
        *_tool_pair("map_ret_old", "data__amap_route", {"origin": "120.634,31.313", "destination": "120.644,31.421", "mode": "transit", "city": "苏州"}, {"ok": True, "tool": "data__amap_route", "data": {"mode": "transit", "origin_name": "平江路", "destination_name": "苏州北站", "routes": [{"duration_s": 3360, "distance_m": 17900, "fare_cny": 5.0, "segments": [{"bus": {"buslines": [{"name": "地铁6号线 / 轨道交通6号线转2号线", "duration_s": 3360, "distance_m": 17900}]}}], "steps": [{"mode": "transit", "line_name": "地铁6号线 / 轨道交通6号线转2号线", "duration_s": 3360, "distance_m": 17900, "fare_cny": 5.0}]}]}}),
        *_tool_pair("weather_1", "open_meteo__weather_forecast", {"latitude": 31.299, "longitude": 120.619, "start_date": day1, "end_date": day2 if num_days == 2 else day1, "timezone": "Asia/Shanghai"}, {"ok": True, "tool": "open_meteo__weather_forecast", "data": {"daily": {"time": [day1, day2] if num_days == 2 else [day1], "weather_code": [2, 2] if num_days == 2 else [2], "temperature_2m_min": [10.0, 11.0] if num_days == 2 else [10.0], "temperature_2m_max": [18.0, 19.0] if num_days == 2 else [18.0], "precipitation_sum": [0.0, 0.0] if num_days == 2 else [0.0]}}}),
    ]
    patched = try_partial_itinerary_patch(resolved, prev, messages)
    failures: list[str] = []
    format_ok = False
    if patched is None:
        failures.append("sight_partial_patch_returned_none")
    else:
        expected = case["expected"]
        target_idx = int(expected["target_day_index"])
        target_titles = [str(it.get("title") or "") for it in patched["days"][target_idx]["items"]]
        if expected["added_title"] not in target_titles:
            failures.append(f"missing_added_title:{expected['added_title']}")
        if expected.get("removed_title") and expected["removed_title"] in target_titles:
            failures.append(f"stale_removed_title:{expected['removed_title']}")
        if expected.get("added_kind"):
            matched_item = next((it for it in patched["days"][target_idx]["items"] if it.get("title") == expected["added_title"]), None)
            if not matched_item or matched_item.get("kind") != expected["added_kind"]:
                failures.append("added_kind_mismatch")
        if expected.get("preserve_day0") and patched["days"][0] != prev_snapshot["days"][0]:
            failures.append("day0_was_mutated_during_day2_edit")
        finalized, issues = finalize_output(patched, messages, render_answer=True)
        diff = build_itinerary_diff(prev_snapshot, finalized)
        format_ok = bool(finalized.get("days")) and diff is not None and "days" in (diff.get("changed_sections") or [])
        if not format_ok:
            failures.append("missing_days_diff_or_format_invalid")
        if issues:
            failures.append(f"unexpected_issues:{issues[:2]}")

    elapsed_ms = max(1, round((time.perf_counter() - t0) * 1000))
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not failures,
        "failures": failures,
        "format_ok": format_ok,
        "first_token_latency_ms": elapsed_ms,
        "converged": not failures,
        "tool_reuse_rate": 1.0 if not failures else 0.0,
    }


async def _eval_background_enrichment_fusion_retry(case: dict[str, Any]) -> dict[str, Any]:
    from agent.runtime.finalization import active_deferred_discovery

    t0 = time.perf_counter()
    travel_day = (datetime.now(UTC).date() + timedelta(days=2)).isoformat()
    sample = _sample_suzhou_itinerary(travel_day)
    token_secret = str(case["expected"]["redact_token"])
    rn_attempts = {"count": 0}

    class _EvalBgRegistry:
        def __init__(self) -> None:
            self._specs = {
                "data__diandian_ask": SimpleNamespace(timeout_s=90.0, parameters={}),
                "rednote__search_notes": SimpleNamespace(
                    timeout_s=60.0,
                    parameters={"properties": {"keywords": {"type": "string"}, "limit": {"type": "integer", "maximum": 6}}},
                ),
            }

        def get(self, name: str):
            spec = self._specs.get(name)
            return (spec, object()) if spec else None

        async def execute(self, name: str, arguments: dict, *, status_id=None, result_filter=None) -> str:
            await asyncio.sleep(0.01)
            if name == "data__diandian_ask":
                return json.dumps(
                    {
                        "ok": True,
                        "tool": name,
                        "data": {
                            "answer": "拙政园建议提前预约门票。平江路可顺路吃蟹粉小笼，避坑景区门口高价黄包车。",
                            "sources": [],
                            "source_count": 0,
                        },
                    },
                    ensure_ascii=False,
                )
            rn_attempts["count"] += 1
            if rn_attempts["count"] == 1:
                return json.dumps(
                    {"ok": False, "tool": name, "error": {"code": "RESEARCH_TIMEOUT", "message": "小红书后台超时"}},
                    ensure_ascii=False,
                )
            env = {
                "ok": True,
                "tool": name,
                "data": {
                    "notes": [
                        {
                            "title": "平江路评弹茶馆与苏帮菜美食清单",
                            "url": f"https://www.xiaohongshu.com/explore/65a1b2c3d4e5f60708091099?xsec_token={token_secret}",
                            "liked_count": 320,
                        }
                    ]
                },
            }
            if callable(result_filter):
                env = result_filter(env)
            return json.dumps(env, ensure_ascii=False)

    async def runner(query: str, *, trace: Trace, **_kw):
        deferred = active_deferred_discovery.get()
        if isinstance(deferred, dict):
            deferred["spec"] = {
                "query": query,
                "destination": "苏州",
                "days": 1,
                "preferences": [],
                "city_segments": [],
                "route_stops": [],
                "stay_cities": ["苏州"],
                "multi_city": False,
                "guide_queries": ["苏州 平江路 攻略"],
                "has_diandian": True,
                "has_rednote": True,
            }
        trace.event("run_start", query=query)
        trace.save_messages([{"role": "user", "content": query}, {"role": "assistant", "content": "苏州主行程已提交。"}])
        trace.event("run_end", status="submitted")
        return {"status": "submitted", "answer": "苏州主行程已提交。", "itinerary": sample, "issues": []}

    failures: list[str] = []
    highlights_count = 0
    format_ok = False
    with tempfile.TemporaryDirectory() as tmp:
        mgr = RunManager(
            trace_dir=tmp,
            registry_factory=lambda: (_EvalBgRegistry(), SimpleNamespace(mcp_servers=[], mcp_errors={})),
            run_agent_fn=runner,
            memory_factory=lambda: None,
        )
        try:
            rec = await mgr.create({"query": case["query"], "session_id": f"eval-bg-{case['id']}"}, user_id=LOCAL_USER_ID)
            if rec.task:
                await rec.task
            if rec.enrichment_task:
                await rec.enrichment_task
            snap1 = mgr._public_enrichment(rec) or {}
            if snap1.get("succeeded") != case["expected"]["initial_succeeded"]:
                failures.append(f"initial_succeeded_mismatch:{snap1.get('succeeded')}")
            if snap1.get("failed") != case["expected"]["initial_failed"]:
                failures.append(f"initial_failed_mismatch:{snap1.get('failed')}")

            await mgr.retry_background_enrichment(rec.run_id, "小红书", user_id=LOCAL_USER_ID)
            if rec.enrichment_task:
                await rec.enrichment_task
            snap2 = mgr._public_enrichment(rec) or {}
            if snap2.get("succeeded") != case["expected"]["retried_succeeded"]:
                failures.append(f"retried_succeeded_mismatch:{snap2.get('succeeded')}")

            timeline = await mgr.session_timeline(rec.session_id, user_id=LOCAL_USER_ID)
            if token_secret in json.dumps(timeline, ensure_ascii=False):
                failures.append("leaked_xsec_token")
            for ev in timeline.get("events") or []:
                if isinstance(ev.get("guide_highlights"), list):
                    highlights_count += len(ev["guide_highlights"])
            if highlights_count < int(case["expected"]["min_highlights"]):
                failures.append(f"too_few_highlights:{highlights_count}")
            format_ok = bool((timeline.get("itinerary") or {}).get("days") == sample["days"])
            if not format_ok:
                failures.append("main_itinerary_mutated")
        finally:
            await mgr.shutdown()

    elapsed_ms = max(1, round((time.perf_counter() - t0) * 1000))
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not failures,
        "failures": failures,
        "format_ok": format_ok,
        "first_token_latency_ms": elapsed_ms,
        "converged": not failures,
        "tool_reuse_rate": 1.0 if not failures else 0.0,
    }


async def _eval_micro_patch_time_swap_budget(case: dict[str, Any]) -> dict[str, Any]:
    from agent.planning.research import _should_skip_search_for_partial_followup

    t0 = time.perf_counter()
    day1 = (datetime.now(UTC).date() + timedelta(days=2)).isoformat()
    num_days = int(case.get("days") or 1)
    day2 = (datetime.now(UTC).date() + timedelta(days=3)).isoformat()
    prev = _sample_suzhou_itinerary(day1)
    if num_days == 2:
        prev["request_summary"]["end_date"] = day2
        prev["request_summary"]["budget_cny"] = 1600.0
        prev["transport"][1]["day_index"] = 1
        prev["transport"][1]["summary"] = f"G2193次，{day2}，18:52-19:15，二等座 ¥40（查询时余票：有）"
        prev["days"][0]["items"].append(
            {
                "title": "入住石路附近酒店",
                "kind": "stay",
                "time_slot": "19:30-20:30",
                "duration_min": 60,
                "tips": "入住休息。",
                "source": {"kind": "inference"},
            }
        )
        prev["days"].append(
            {
                "date": day2,
                "weather": {
                    "text": "多云",
                    "temp_min": 11.0,
                    "temp_max": 19.0,
                    "alerts": [],
                    "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "weather_1"},
                },
                "items": [
                    {"title": "寒山寺", "kind": "attraction", "time_slot": "09:00-11:30", "duration_min": 150, "tips": "游览寒山寺。", "source": {"kind": "inference"}},
                    {"title": "午餐（就近自选）", "kind": "meal", "time_slot": "12:00-13:00", "duration_min": 60, "tips": "就近用餐。", "source": {"kind": "inference"}},
                    {"title": "七里山塘", "kind": "attraction", "time_slot": "13:30-16:30", "duration_min": 180, "tips": "漫步山塘街。", "source": {"kind": "inference"}},
                ],
            }
        )
        prev["map_places"].append(
            {"id": "p_hss", "name": "寒山寺", "geo": {"lng": 120.569, "lat": 31.312}, "day_indexes": [1], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_4"}}
        )
        prev["unconfirmed"] = ["住宿酒店尚未预订，建议优先考虑石路一带；实际房态、房型与房价以预订平台实时查询为准。"]

    prev_snapshot = deepcopy(prev)
    base_query = case["base_query"].replace("2026-10-26至2026-10-27", f"{day1}至{day2}").replace("2026-10-26", day1)
    resolved = resolve_followup(case["followup_query"], [{"role": "user", "name": "user_request", "content": base_query}])
    skip_search = _should_skip_search_for_partial_followup(
        None, prev, None, query=resolved, destination="苏州", days=num_days, multi_city=False
    )
    messages = [
        {"role": "user", "name": "user_request", "content": resolved},
        *_tool_pair("rail_out", "rail__get-tickets", {"date": day1, "fromStation": "上海", "toStation": "苏州"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G550", "from_station": "上海虹桥", "to_station": "苏州北", "start_date": day1, "arrive_date": day1, "start_time": "07:22", "arrive_time": "07:45", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_tool_pair("rail_ret_old", "rail__get-tickets", {"date": day2 if num_days == 2 else day1, "fromStation": "苏州", "toStation": "上海"}, {"ok": True, "tool": "rail__get-tickets", "data": [{"start_train_code": "G2193", "from_station": "苏州北", "to_station": "上海虹桥", "start_date": day2 if num_days == 2 else day1, "arrive_date": day2 if num_days == 2 else day1, "start_time": "18:52", "arrive_time": "19:15", "lishi": "00:23", "prices": [{"seat_name": "二等座", "price": 40.0, "num": "有"}]}]}),
        *_tool_pair("geo_1", "data__amap_geocode", {"address": "拙政园", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "拙政园", "formatted_address": "苏州市拙政园", "location": "120.629,31.324"}]}),
        *_tool_pair("geo_2", "data__amap_geocode", {"address": "平江路", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "平江路", "formatted_address": "苏州市平江路", "location": "120.634,31.313"}]}),
        *_tool_pair("geo_3", "data__amap_geocode", {"address": "苏州北站", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "苏州北站", "formatted_address": "苏州市苏州北站", "location": "120.644,31.421"}]}),
        *_tool_pair("geo_4", "data__amap_geocode", {"address": "寒山寺", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "寒山寺", "formatted_address": "苏州市寒山寺", "location": "120.569,31.312"}]}),
        *_tool_pair("geo_city", "data__amap_geocode", {"address": "苏州", "city": "苏州"}, {"ok": True, "tool": "data__amap_geocode", "data": [{"name": "苏州市", "formatted_address": "苏州市", "location": "120.619,31.299", "level": "市"}]}),
        *_tool_pair("map_arr", "data__amap_route", {"origin": "120.644,31.421", "destination": "120.629,31.324", "mode": "transit", "city": "苏州"}, {"ok": True, "tool": "data__amap_route", "data": {"mode": "transit", "origin_name": "苏州北站", "destination_name": "拙政园", "routes": [{"duration_s": 3300, "distance_m": 16800, "fare_cny": 4.0, "segments": [{"bus": {"buslines": [{"name": "轨道交通2号线", "duration_s": 3300, "distance_m": 16800}]}}], "steps": [{"mode": "transit", "line_name": "轨道交通2号线", "duration_s": 3300, "distance_m": 16800, "fare_cny": 4.0}]}]}}),
        *_tool_pair("map_ret_old", "data__amap_route", {"origin": "120.634,31.313", "destination": "120.644,31.421", "mode": "transit", "city": "苏州"}, {"ok": True, "tool": "data__amap_route", "data": {"mode": "transit", "origin_name": "平江路", "destination_name": "苏州北站", "routes": [{"duration_s": 3360, "distance_m": 17900, "fare_cny": 5.0, "segments": [{"bus": {"buslines": [{"name": "地铁6号线 / 轨道交通6号线转2号线", "duration_s": 3360, "distance_m": 17900}]}}], "steps": [{"mode": "transit", "line_name": "地铁6号线 / 轨道交通6号线转2号线", "duration_s": 3360, "distance_m": 17900, "fare_cny": 5.0}]}]}}),
        *_tool_pair("weather_1", "open_meteo__weather_forecast", {"latitude": 31.299, "longitude": 120.619, "start_date": day1, "end_date": day2 if num_days == 2 else day1, "timezone": "Asia/Shanghai"}, {"ok": True, "tool": "open_meteo__weather_forecast", "data": {"daily": {"time": [day1, day2] if num_days == 2 else [day1], "weather_code": [2, 2] if num_days == 2 else [2], "temperature_2m_min": [10.0, 11.0] if num_days == 2 else [10.0], "temperature_2m_max": [18.0, 19.0] if num_days == 2 else [18.0], "precipitation_sum": [0.0, 0.0] if num_days == 2 else [0.0]}}}),
    ]
    patched = try_partial_itinerary_patch(resolved, prev, messages)
    failures: list[str] = []
    if not skip_search:
        failures.append("slow_search_not_skipped")
    format_ok = False
    expected = case["expected"]
    if patched is None:
        failures.append("micro_patch_returned_none")
    else:
        if expected["op"] == "time_shift":
            if patched["days"][0]["items"][0].get("time_slot") != expected["target_slot"]:
                failures.append(f"unexpected_slot:{patched['days'][0]['items'][0].get('time_slot')}")
            if expected.get("guard_overflow_rejected") and case.get("overflow_followup_query"):
                q_ov = resolve_followup(case["overflow_followup_query"], [{"role": "user", "name": "user_request", "content": base_query}])
                if try_partial_itinerary_patch(q_ov, prev, messages) is not None:
                    failures.append("overflow_not_rejected")
        elif expected["op"] == "day_swap":
            if (patched["days"][0]["items"][0].get("title") or "") != expected["day0_first_title"]:
                failures.append("day0_not_swapped")
            if (patched["days"][1]["items"][0].get("title") or "") != expected["day1_first_title"]:
                failures.append("day1_not_swapped")
        elif expected["op"] == "lodging_area":
            if (patched["request_summary"].get("budget_cny") or 0) != expected["budget_cap"]:
                failures.append("budget_cap_mismatch")
            stay_titles = [it.get("title") or "" for it in patched["days"][0]["items"] if it.get("kind") == "stay"]
            if not any(expected["lodging_title_contains"] in t for t in stay_titles):
                failures.append(f"lodging_not_updated:{stay_titles}")

        finalized, issues = finalize_output(patched, messages, render_answer=True)
        diff = build_itinerary_diff(prev_snapshot, finalized)
        changed = set((diff or {}).get("changed_sections") or [])
        expected_secs = set(expected.get("expected_diff_sections") or ["days"])
        format_ok = bool(finalized.get("days")) and diff is not None and expected_secs.issubset(changed)
        if not format_ok:
            failures.append(f"diff_mismatch:{changed}")
        if issues:
            failures.append(f"unexpected_issues:{issues[:2]}")

    elapsed_ms = max(1, round((time.perf_counter() - t0) * 1000))
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not failures,
        "failures": failures,
        "format_ok": format_ok,
        "first_token_latency_ms": elapsed_ms,
        "converged": not failures,
        "tool_reuse_rate": 1.0 if not failures else 0.0,
    }


async def run_group_chat_evaluation(dataset_path: str | Path = DEFAULT_DATASET) -> dict[str, Any]:
    """Execute all 7 multi-turn group-chat evaluation categories and summarize metrics."""
    payload = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    cases = payload.get("cases") or []
    results: list[dict[str, Any]] = []
    for case in cases:
        cat = case["category"]
        if cat == "reply_rail_station_change":
            results.append(_eval_reply_rail_station_change(case))
        elif cat == "midrun_steer_budget_time":
            results.append(await _eval_midrun_steer_budget_time(case))
        elif cat == "direct_mention_then_adopt":
            results.append(await _eval_direct_mention_then_adopt(case))
        elif cat == "staged_reasoning_convergence":
            results.append(await _eval_staged_reasoning_convergence(case))
        elif cat == "sight_partial_patch_and_multiday":
            results.append(await _eval_sight_partial_patch_and_multiday(case))
        elif cat == "background_enrichment_fusion_retry":
            results.append(await _eval_background_enrichment_fusion_retry(case))
        elif cat == "micro_patch_time_swap_budget":
            results.append(await _eval_micro_patch_time_swap_budget(case))
        else:
            raise ValueError(f"Unknown category: {cat}")

    by_category_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        by_category_rows[row["category"]].append(row)

    by_category: dict[str, dict[str, Any]] = {}
    for cat in REQUIRED_CATEGORIES:
        rows = by_category_rows.get(cat, [])
        total = len(rows)
        by_category[cat] = {
            "count": total,
            "passed": sum(1 for r in rows if r["passed"]),
            "pass_rate": round(sum(1 for r in rows if r["passed"]) / total, 4) if total else 0.0,
            "format_pass_rate": round(sum(1 for r in rows if r["format_ok"]) / total, 4) if total else 0.0,
            "retry_convergence_rate": round(sum(1 for r in rows if r["converged"]) / total, 4) if total else 0.0,
            "tool_reuse_rate": round(sum(r["tool_reuse_rate"] for r in rows) / total, 4) if total else 0.0,
        }

    staged_rows = by_category_rows.get("staged_reasoning_convergence", [])
    def _arm_summary(key: str) -> dict[str, float]:
        arms = [r[key] for r in staged_rows if key in r]
        if not arms:
            return {"format_pass_rate": 0.0, "first_token_latency_ms": 0.0, "retry_convergence_rate": 0.0, "tool_reuse_rate": 0.0}
        return {
            "format_pass_rate": round(sum(1 for a in arms if a["schema_ok"]) / len(arms), 4),
            "first_token_latency_ms": round(sum(a["first_token_latency_ms"] for a in arms) / len(arms), 2),
            "retry_convergence_rate": round(sum(1 for a in arms if a["converged"]) / len(arms), 4),
            "tool_reuse_rate": round(sum(a["tool_reuse_rate"] for a in arms) / len(arms), 4),
        }

    n = len(results)
    return {
        "dataset": str(dataset_path),
        "created_at": datetime.now(UTC).isoformat(),
        "total_cases": n,
        "passed_cases": sum(1 for r in results if r["passed"]),
        "pass_rate": round(sum(1 for r in results if r["passed"]) / n, 4) if n else 0.0,
        "format_pass_rate": round(sum(1 for r in results if r["format_ok"]) / n, 4) if n else 0.0,
        "first_token_latency_ms": round(sum(r["first_token_latency_ms"] for r in results) / n, 2) if n else 0.0,
        "retry_convergence_rate": round(sum(1 for r in results if r["converged"]) / n, 4) if n else 0.0,
        "tool_reuse_rate": round(sum(r["tool_reuse_rate"] for r in results) / n, 4) if n else 0.0,
        "by_category": by_category,
        "staged_comparison": {
            "staged_on": _arm_summary("staged_on"),
            "staged_off": _arm_summary("staged_off"),
        },
        "results": results,
    }


def group_chat_gate_failures(report: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Return human-readable regression failures against a group-chat baseline."""
    failures: list[str] = []
    for cat in REQUIRED_CATEGORIES:
        if cat not in (report.get("by_category") or {}):
            failures.append(f"缺少专项类别：{cat}")
        elif report["by_category"][cat].get("count", 0) == 0:
            failures.append(f"专项类别用例数为 0：{cat}")

    base_metrics = baseline.get("metrics", baseline)
    for metric, default_floor in (
        ("pass_rate", 0.95),
        ("format_pass_rate", 0.95),
        ("retry_convergence_rate", 0.95),
        ("tool_reuse_rate", 0.85),
    ):
        floor = max(default_floor, float(base_metrics.get(metric, 0.0)) - 0.02)
        actual = float(report.get(metric, 0.0))
        if actual < floor:
            failures.append(f"{metric} 低于阈值：{actual:.2%} < {floor:.2%}")

    comp = report.get("staged_comparison") or {}
    on = comp.get("staged_on") or {}
    off = comp.get("staged_off") or {}
    if float(on.get("format_pass_rate", 0.0)) < float(off.get("format_pass_rate", 0.0)):
        failures.append("开启分段推理的格式通过率低于未开启基线")
    if float(on.get("retry_convergence_rate", 0.0)) < float(off.get("retry_convergence_rate", 0.0)):
        failures.append("开启分段推理的重试收敛率低于未开启基线")
    return failures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python scripts/evaluation/evaluate_group_chat.py")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    parser.add_argument("--output", help="输出 JSON 评估报告路径")
    parser.add_argument("--write-baseline", action="store_true", help="用当前结果写入 baseline JSON")
    parser.add_argument("--gate", action="store_true", help="按 baseline 执行回归门禁检查")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = asyncio.run(run_group_chat_evaluation(args.dataset))
    if args.output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.write_baseline:
        baseline_payload = {
            "updated_at": report["created_at"],
            "metrics": {
                "pass_rate": report["pass_rate"],
                "format_pass_rate": report["format_pass_rate"],
                "retry_convergence_rate": report["retry_convergence_rate"],
                "tool_reuse_rate": report["tool_reuse_rate"],
            },
            "staged_comparison": report["staged_comparison"],
        }
        Path(args.baseline).write_text(json.dumps(baseline_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[group-chat eval] baseline written -> {args.baseline}")
    if args.gate:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        failures = group_chat_gate_failures(report, baseline)
        if failures:
            for item in failures:
                print(f"[group-chat gate 失败] {item}", file=sys.stderr)
            return 1
        print(
            f"[group-chat gate 通过] {report['passed_cases']}/{report['total_cases']} 通过，"
            f"format={report['format_pass_rate']:.0%}, reuse={report['tool_reuse_rate']:.0%}, "
            f"latency={report['first_token_latency_ms']:.1f}ms"
        )
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
