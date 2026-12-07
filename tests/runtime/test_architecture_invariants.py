"""Repository-wide architectural invariant checks to stop recurring audit defect classes."""

from __future__ import annotations

import ast
import asyncio
import json
import re
import shutil
import sqlite3
import subprocess
import time
import types
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Union, get_args, get_origin
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import yaml
from pydantic import BaseModel
from starlette.routing import Route

from agent.config import settings
from agent.integrations.providers import SQLiteRateLimiter
from agent.integrations.quota import QuotaStore
from agent.memory.store import MemoryStore
from agent.runtime.trace import Trace, mask, replay
from agent.security import redact_sensitive
from agent.storage import source_status
from agent.storage.db import DEFAULT_DB_PATH, HistoryVisibilityStore, RunDatabase
from agent.web.workspace import WorkspaceStore

_ROOT = Path(__file__).resolve().parents[2]


def test_all_sqlite_stores_honor_dynamic_data_root_and_enable_wal(monkeypatch, tmp_path):
    dyn_root = (tmp_path / "dyn_data_root").resolve()
    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(dyn_root))

    memory = MemoryStore()
    try:
        assert memory.path == (dyn_root / "data" / "memory.db").resolve()
        mode = memory.conn.execute("PRAGMA journal_mode").fetchone()[0]
        timeout = memory.conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(timeout) >= 5000
    finally:
        memory.close()

    run_db = RunDatabase(DEFAULT_DB_PATH)
    assert run_db.path == (dyn_root / "data" / "run_jobs.db").resolve()
    with sqlite3.connect(run_db.path) as conn:
        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"

    vis = HistoryVisibilityStore(Path("data") / "vis_inv.db")
    assert vis.path == (dyn_root / "data" / "vis_inv.db").resolve()
    vis.clear("u1", ["s1"])
    with sqlite3.connect(vis.path) as conn:
        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"

    quota = QuotaStore()
    assert quota.path == (dyn_root / "data" / "external_quotas.sqlite3").resolve()
    with sqlite3.connect(quota.path) as conn:
        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"

    limiter = SQLiteRateLimiter(settings.external_rate_limit_db, min_interval_s=0.0)
    assert limiter.path == (dyn_root / "data" / "external_rate_limits.sqlite3").resolve()
    with sqlite3.connect(limiter.path) as conn:
        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"

    assert source_status._resolve_status_db_path() == (dyn_root / "data" / "source_status.sqlite3").resolve()
    with source_status._connection() as conn:
        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"

    ws = WorkspaceStore(Path("runs"))
    assert ws.path == (dyn_root / "runs" / "trip_workspace.db").resolve()
    with ws._connect() as conn:
        assert str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"


def test_integrations_subprocesses_do_not_call_os_environ_copy():
    integrations_dir = _ROOT / "agent" / "integrations"
    py_files = sorted(integrations_dir.glob("*.py"))
    assert py_files, "expected integration modules"
    for path in py_files:
        rel = path.relative_to(_ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "copy"
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "environ"
            ):
                raise AssertionError(
                    f"{rel}:{node.lineno} must use safe_subprocess_env instead of os.environ.copy()"
                )
    for rel in (
        "agent/integrations/flyai.py",
        "agent/integrations/diandian.py",
        "agent/integrations/shared_browser.py",
    ):
        assert "safe_subprocess_env" in (_ROOT / rel).read_text(encoding="utf-8")


def test_deeply_nested_json_does_not_exhaust_recursion_in_redaction():
    bomb = ("[" * 1000) + '"secret"' + ("]" * 1000)
    redacted = redact_sensitive(bomb)
    masked = mask(bomb)
    assert isinstance(redacted, str) and len(redacted) > 0
    assert isinstance(masked, str) and len(masked) > 0


def test_powershell_scripts_retain_utf8_bom():
    scripts_dir = _ROOT / "scripts"
    ps_files = sorted(scripts_dir.glob("*.ps1"))
    assert ps_files, "expected PowerShell scripts in scripts/"
    for ps_file in ps_files:
        raw = ps_file.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf"), f"{ps_file.name} missing UTF-8 BOM"

    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell:
        ps_check = (
            "$errs = 0; "
            "foreach ($f in Get-ChildItem -LiteralPath 'scripts' -Filter '*.ps1') { "
            "$t = $null; $e = $null; "
            "[System.Management.Automation.Language.Parser]::ParseFile($f.FullName, [ref]$t, [ref]$e) | Out-Null; "
            "if ($e.Count -gt 0) { Write-Error ($f.Name + ': ' + $e[0].Message); $errs++ } "
            "}; exit $errs"
        )
        res = subprocess.run(
            [shell, "-NoProfile", "-Command", ps_check],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert res.returncode == 0, f"PowerShell AST check failed: {res.stderr}\n{res.stdout}"

    start_sh = scripts_dir / "start.sh"
    assert start_sh.is_file()
    assert b"\r\n" not in start_sh.read_bytes(), "scripts/start.sh must retain LF line endings"


def test_round5_security_and_packaging_invariants(monkeypatch, tmp_path):
    from agent.paths import resolve_data_path
    from agent.security import (
        is_metadata_hostname,
        order_pinned_ips,
        redact_credentials,
        redact_value,
    )

    # 1) Dict keys & deep opaque/credential containers do not leak or raise RecursionError.
    cred_key = "sk-" + "1234567890abcdef"
    assert cred_key not in redact_credentials('{"' + cred_key + '": 1}')
    phone_key = "138" + "1234" + "5678"
    pii_payload = '{"alice@example.com": "ok", "' + phone_key + '": "p"}'
    assert "alice@example.com" not in redact_sensitive(pii_payload)
    assert phone_key not in redact_sensitive(pii_payload)
    schema_redacted = redact_value({"api_key": {"type": "string", "secret_val": "raw-secret-123"}})
    assert schema_redacted["api_key"]["secret_val"] == "***"
    deep = "raw-secret"
    for _ in range(1100):
        deep = [deep]
    assert redact_value({"token": deep})["token"]
    assert redact_value({"id": deep})["id"]

    # 2) Docker host-bridge opt-in never unblocks metadata.google.internal.
    monkeypatch.setenv("AGENT_ALLOW_DOCKER_HOST_INTERNAL", "1")
    assert is_metadata_hostname("host.docker.internal") is False
    assert is_metadata_hostname("metadata.google.internal") is True

    # 3) IPv4 ordered before IPv6 and absolute path resolution canonicalizes '..'.
    assert order_pinned_ips(["2001:db8::1", "93.184.216.34", "2001:db8::1"]) == [
        "93.184.216.34",
        "2001:db8::1",
    ]
    abs_target = tmp_path / "a" / ".." / "b.db"
    assert ".." not in str(resolve_data_path(str(abs_target), default_relative="x.db"))

    # 3b) SSRF guard rejects loopback URLs for open_meteo.api_url.
    from agent.user_settings import _validate_open_meteo_api_url

    for loopback_url in ("http://127.0.0.1:8080", "http://localhost:8080", "http://[::1]:8080"):
        with pytest.raises(ValueError):
            _validate_open_meteo_api_url(loopback_url)

    # 4) Docker compose binds localhost and enables host-bridge opt-in, sw.js caches startup-check.js, build_desktop verifies MCP entrypoints.
    compose_txt = (_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "AGENT_ALLOW_DOCKER_HOST_INTERNAL" in compose_txt
    assert "127.0.0.1:8000:8000" in compose_txt
    sw_txt = (_ROOT / "web" / "public" / "sw.js").read_text(encoding="utf-8")
    assert "/startup-check.js" in sw_txt
    ps_txt = (_ROOT / "scripts" / "build_desktop.ps1").read_text(encoding="utf-8")
    assert "--prefix $dstPkg ci --omit=dev" in ps_txt
    assert 'if installed["version"] != expected:' in ps_txt
    assert "$existingModules" not in ps_txt
    spec = (_ROOT / "desktop" / "travel_agent.spec").read_text(encoding="utf-8")
    assert '/ "node_modules"' not in spec
    assert "$mcpEntrypoints" in ps_txt


# ---------------------------------------------------------------------------
# Class 1: Verification & Execution Parity
# ---------------------------------------------------------------------------


def _clean_verified_itinerary() -> dict[str, Any]:
    return {
        "answer": "概览：杭州一日游已完成核验。\n交通方案：市内地铁。\n逐日安排：09:30-11:30 西湖。\n提醒与未确认项：无。",
        "request_summary": {
            "origin": "杭州东站",
            "destination": "杭州",
            "start_date": "2026-11-20",
            "end_date": "2026-11-20",
            "travelers": 1,
        },
        "days": [
            {
                "date": "2026-11-20",
                "weather": {
                    "text": "晴",
                    "temp_min": 12,
                    "temp_max": 20,
                    "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "w1"},
                },
                "items": [
                    {
                        "title": "西湖",
                        "kind": "attraction",
                        "time_slot": "09:30-11:30",
                        "duration_min": 120,
                        "tips": "游览西湖。",
                        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "p1"},
                    },
                    {
                        "title": "午餐（就近自选）",
                        "kind": "meal",
                        "time_slot": "12:00-13:00",
                        "duration_min": 60,
                        "tips": "就近用餐。",
                        "source": {"kind": "inference"},
                    },
                ],
            }
        ],
        "transport": [
            {
                "mode": "transit",
                "from_name": "杭州东站",
                "to_name": "西湖",
                "day_index": 0,
                "duration_min": 30,
                "distance_km": 10.0,
                "fare_cny": 4.0,
                "departure_window": "08:30-09:00",
                "status": "verified",
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r1"},
            }
        ],
        "transport_coverage": [
            {
                "id": "cov-1",
                "day_index": 0,
                "date": "2026-11-20",
                "from_name": "杭州东站",
                "to_name": "西湖",
                "mode": "transit",
                "kind": "arrival",
                "status": "verified",
                "evidence_id": "r1",
            }
        ],
        "budget_estimate": {
            "total_cny": 104.0,
            "breakdown": [
                {"item": "市内地铁", "amount_cny": 4.0, "category": "local_transit"},
                {"item": "餐饮", "amount_cny": 100.0, "category": "meal"},
            ],
        },
        "advisories": [],
        "unconfirmed": [],
    }


def _extract_ast_str_values(node: ast.AST, consts: dict[str, str]) -> set[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name) and node.id in consts:
        return {consts[node.id]}
    if isinstance(node, ast.IfExp):
        return _extract_ast_str_values(node.body, consts) | _extract_ast_str_values(node.orelse, consts)
    return set()


def _discover_module_advisory_codes() -> set[str]:
    """Inspect finalization, budget_provenance, manual_transfers, pipeline, and schedule for advisory codes."""
    codes: set[str] = set()
    for rel in (
        "agent/runtime/finalization.py",
        "agent/itinerary/budget_provenance.py",
        "agent/itinerary/manual_transfers.py",
        "agent/itinerary/pipeline.py",
        "agent/itinerary/schedule.py",
    ):
        tree = ast.parse((_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        consts: dict[str, str] = {}
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                consts[stmt.targets[0].id] = stmt.value.value
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if isinstance(k, ast.Constant) and k.value == "code":
                        codes.update(_extract_ast_str_values(v, consts))
    return codes


def test_class1_verification_status_parity_across_advisory_codes(tmp_path: Path) -> None:
    from agent.runtime.finalization import (
        _UNVERIFIED_ADVISORY_CODES,
        _finish,
        compute_verification_status,
    )
    from agent.web.runs import _infer_verification_status_from_itinerary

    discovered_codes = _discover_module_advisory_codes()
    assert "budget_line_provenance" in discovered_codes
    assert "budget_provenance_incomplete" in discovered_codes
    assert "local_transfer_manual_arrangement" in discovered_codes
    assert "route_duration_unverified" in _UNVERIFIED_ADVISORY_CODES

    # Every _UNVERIFIED_ADVISORY_CODES entry must originate from the discovered modules or route_query.py.
    web_route_codes = {"route_deadline_conflict"}
    assert '"route_deadline_conflict"' in (_ROOT / "agent" / "web" / "route_query.py").read_text(encoding="utf-8")
    assert _UNVERIFIED_ADVISORY_CODES <= (discovered_codes | web_route_codes)

    # All discovered advisory/conflict codes must either be in _UNVERIFIED_ADVISORY_CODES
    # or explicitly categorized as handled separately / informational-only / blocking validation conflicts.
    explicitly_handled_or_informational = {
        "budget_line_provenance",
        "budget_provenance_incomplete",
        "budget_exceeded",
        "daily_sights_exceeded",
        "schedule_conflict",
        "attraction_closed_day",
        "weather_change",
        "route_distance_inconsistent",
        "station_transfer_before_arrival",
        "station_transfer_window_insufficient",
    }
    undocumented_codes = discovered_codes - _UNVERIFIED_ADVISORY_CODES - explicitly_handled_or_informational
    assert not undocumented_codes, f"Uncategorized advisory codes discovered: {sorted(undocumented_codes)}"

    base = _clean_verified_itinerary()
    ev, vs = compute_verification_status(base, status="submitted", allow_legacy_local_self_arranged=False)
    assert (ev, vs) == ("passed", "complete_verified")

    # Every unverified advisory code + provenance unknown + pending conditions must agree across
    # compute_verification_status, _finish, and _infer_verification_status_from_itinerary.
    scenarios: list[dict[str, Any]] = [
        {**deepcopy(base), "advisories": [{"code": code, "message": f"warn {code}"}]}
        for code in sorted(_UNVERIFIED_ADVISORY_CODES)
    ]
    scenarios.extend([
        {**deepcopy(base), "advisories": [{"code": "budget_line_provenance", "status": "unknown"}]},
        {**deepcopy(base), "advisories": [{"code": "budget_provenance_incomplete", "message": "incomplete"}]},
        {**deepcopy(base), "map_pending": ["待定位地点"]},
        {**deepcopy(base), "transport": [{**base["transport"][0], "status": "pending"}]},
        {**deepcopy(base), "transport_coverage": [{**base["transport_coverage"][0], "status": "pending"}]},
        {**deepcopy(base), "budget_estimate": {"total_cny": None, "breakdown": [{"item": "门票", "amount_cny": None}]}},
        {**deepcopy(base), "attraction_rules": [{"place": "故宫", "status": "needs_review"}]},
        {**deepcopy(base), "travel_quotes": [{"category": "flight", "stale": True}]},
        {
            **deepcopy(base),
            "rail_revalidation": [{"changed": True}],
            "transport": [{**base["transport"][0], "mode": "rail", "source": {"kind": "inference"}}],
        },
        {
            **deepcopy(base),
            "rail_revalidation": [{"changed": True}],
            "transport": [{**base["transport"][0], "mode": "城际铁路", "source": {"kind": "inference"}}],
        },
    ])

    for idx, payload in enumerate(scenarios):
        c_ev, c_vs = compute_verification_status(payload, status="submitted", allow_legacy_local_self_arranged=False)
        assert c_ev == "pending" and c_vs == "evidence_unverified", (idx, c_ev, c_vs)
        trace = Trace(run_id=f"verif-{idx}", trace_dir=str(tmp_path))
        try:
            finished = _finish(
                trace,
                [{"role": "user", "name": "user_request", "content": "杭州一日游"}],
                payload["answer"],
                "submitted",
                itinerary_raw=payload,
                schedule_memory_write=False,
            )
        finally:
            trace.close()
        assert finished["verification_status"] == c_vs == "evidence_unverified", idx
        inferred = _infer_verification_status_from_itinerary(payload)
        _, expected_inferred = compute_verification_status(payload, allow_legacy_local_self_arranged=True)
        assert inferred == expected_inferred == "evidence_unverified", idx

    # Scoped legacy exception: kind="local" self_arranged only.
    legacy_local = deepcopy(base)
    legacy_local["transport_coverage"] = [{"kind": "local", "status": "self_arranged", "from_name": "A", "to_name": "B"}]
    assert compute_verification_status(legacy_local, status="submitted", allow_legacy_local_self_arranged=False) == ("pending", "evidence_unverified")
    assert _infer_verification_status_from_itinerary(legacy_local) is None

    non_local_self = deepcopy(base)
    non_local_self["transport_coverage"] = [{"kind": "intercity", "status": "self_arranged", "from_name": "A", "to_name": "B"}]
    assert _infer_verification_status_from_itinerary(non_local_self) == "evidence_unverified"


@pytest.mark.asyncio
@pytest.mark.parametrize("executor_kind", ["run_manager", "worker"])
async def test_class1_execution_parity_run_manager_and_worker(
    executor_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent.integrations.registry import UnifiedRegistry
    from agent.runtime import worker
    from agent.runtime.finalization import (
        active_deferred_discovery,
        active_previous_itinerary,
        active_reply_to,
        active_reusable_evidence,
    )
    from agent.schemas import ToolSpec
    from agent.web.runs import RunManager, RunRecord

    class RailFakeProvider:
        def specs(self) -> list[ToolSpec]:
            return [
                ToolSpec(
                    external_name="rail__get-tickets",
                    kind="mcp",
                    namespace="rail",
                    real_name="get-tickets",
                    capability="rail",
                    side_effect="read",
                    description="query rail",
                    parameters={"type": "object", "properties": {"date": {"type": "string"}, "fromStation": {"type": "string"}, "toStation": {"type": "string"}}},
                )
            ]

        async def call(self, spec: ToolSpec, _args: dict[str, Any]) -> dict[str, Any]:
            return {"ok": True, "tool": spec.external_name, "data": [{"train_code": "G550", "from_station": "上海虹桥", "to_station": "杭州东"}]}

    class FakeGW:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    fake_reg = UnifiedRegistry([RailFakeProvider()])
    fake_gw = FakeGW()
    monkeypatch.setattr("agent.integrations.setup.build_registry", AsyncMock(return_value=(fake_reg, fake_gw)))
    monkeypatch.setattr("agent.config.settings.memory_enabled", False)

    # Clear LLM credentials to prove @tool works without LLM creds on both paths.
    for key in ("LLM_API_KEY", "LLM_BASE_URL", "DEEPSEEK_API_KEY", "OPENAI_API_KEY", "GLM_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    prior_itin = {"request_summary": {"destination": "杭州"}}
    reply_meta = {"persona": "12306", "summary": "G101"}
    reusable_ev = {"rail": ["cached"]}
    captured_ctx: dict[str, Any] = {}

    if executor_kind == "run_manager":
        # 1) @tool without LLM credentials & session destination recovery
        manager = RunManager(trace_dir=tmp_path / "rm_runs", memory_factory=lambda: None, registry_factory=lambda: (fake_reg, fake_gw))
        prior_rec = RunRecord(
            run_id="prior-1",
            query="杭州两日游",
            session_id="sess-p",
            user_id="local-user",
            status="submitted",
            itinerary=prior_itin,
        )
        direct_rec = RunRecord(
            run_id="direct-1",
            query="@12306 查明天上海去的高铁",
            session_id="sess-p",
            user_id="local-user",
            trace_path=tmp_path / "rm_runs" / "direct-1.jsonl",
        )
        manager.records["prior-1"] = prior_rec
        manager.records["direct-1"] = direct_rec
        await manager._execute(direct_rec, max_steps=4)
        assert direct_rec.status == "finished"
        assert "G550" in direct_rec.answer or "杭州" in direct_rec.answer

        # 2) Context propagation during run_agent
        async def spy_run_agent(_query: str, **_kw: Any) -> dict[str, Any]:
            captured_ctx["prev"] = active_previous_itinerary.get()
            captured_ctx["reply"] = active_reply_to.get()
            captured_ctx["evidence"] = active_reusable_evidence.get()
            captured_ctx["deferred"] = active_deferred_discovery.get()
            raise RuntimeError("boom")

        manager.run_agent_fn = spy_run_agent
        fail_rec = RunRecord(
            run_id="fail-1",
            query="杭州怎么玩",
            session_id="sess-p",
            user_id="local-user",
            previous_itinerary=prior_itin,
            reply_to=reply_meta,
            trace_path=tmp_path / "rm_runs" / "fail-1.jsonl",
        )
        fail_rec._steer_graceful = asyncio.Event()
        manager.records["fail-1"] = fail_rec
        await manager._execute(fail_rec, max_steps=4)
        assert fail_rec.status == "failed"
        assert captured_ctx["prev"] == prior_itin
        assert captured_ctx["reply"] == reply_meta
        assert captured_ctx["deferred"] == {}
        assert any(e.get("event") == "run_end" and e.get("status") == "failed" for e in replay(str(fail_rec.trace_path)))
        await manager.shutdown()
    else:
        trace_dir = tmp_path / "wk_runs"
        direct_job = {
            "run_id": "wk-direct-1",
            "query": "@12306 查明天上海去的高铁",
            "session_id": "sess-p",
            "user_id": "local-user",
            "model_profile": "ollama-qwen3.5-4b",
            "max_steps": 4,
            "attempts": 1,
            "options": {
                "skip_memory": True,
                "direct_previous_records": [
                    {"run_id": "prior-1", "session_id": "sess-p", "user_id": "local-user", "query": "杭州两日游", "itinerary": prior_itin, "created_at": "2026-11-20T00:00:00Z"}
                ],
            },
        }
        res_direct = await worker.execute_agent(direct_job, lambda: False, trace_dir=trace_dir)
        assert res_direct["status"] == "finished"
        assert "G550" in res_direct["answer"] or "杭州" in res_direct["answer"]

        async def spy_worker_run_agent(_query: str, **_kw: Any) -> dict[str, Any]:
            captured_ctx["prev"] = active_previous_itinerary.get()
            captured_ctx["reply"] = active_reply_to.get()
            captured_ctx["evidence"] = active_reusable_evidence.get()
            captured_ctx["deferred"] = active_deferred_discovery.get()
            raise RuntimeError("boom")

        monkeypatch.setattr("agent.llm.router.build_run_provider", lambda *_a, **_kw: (SimpleNamespace(name="fake"), "fake", SimpleNamespace()))
        monkeypatch.setattr("agent.runtime.orchestrator.run_agent", spy_worker_run_agent)
        fail_job = {
            "run_id": "wk-fail-1",
            "query": "杭州怎么玩",
            "session_id": "sess-p",
            "user_id": "local-user",
            "model_profile": "ollama-qwen3.5-4b",
            "max_steps": 4,
            "attempts": 1,
            "options": {
                "skip_memory": True,
                "previous_itinerary": prior_itin,
                "reply_to": reply_meta,
                "reusable_evidence": reusable_ev,
            },
        }
        with pytest.raises(RuntimeError, match="boom"):
            await worker.execute_agent(fail_job, lambda: False, trace_dir=trace_dir)
        assert captured_ctx["prev"] == prior_itin
        assert captured_ctx["reply"] == reply_meta
        assert captured_ctx["evidence"] == reusable_ev
        assert captured_ctx["deferred"] == {}
        assert any(e.get("event") == "run_end" and e.get("status") == "failed" for e in replay(str(trace_dir / "wk-fail-1.jsonl")))


# ---------------------------------------------------------------------------
# Class 2: Schema-Driven Coercion & Combinatorial NLP/Date/Cache Invariants
# ---------------------------------------------------------------------------


def _build_str_skeleton(model_cls: type[BaseModel], str_val: str, seen: frozenset[type[BaseModel]] = frozenset()) -> dict[str, Any]:
    if model_cls in seen:
        return {}
    next_seen = seen | {model_cls}
    out: dict[str, Any] = {}

    def _sample(ann: Any) -> Any:
        if ann is None:
            return None
        origin = get_origin(ann)
        if origin is Union or origin is types.UnionType:
            args = [a for a in get_args(ann) if a is not type(None)]
            return _sample(args[0]) if args else None
        if origin is Literal or ann is str:
            return str_val
        if ann is int:
            return 1
        if ann is float:
            return 1.5
        if ann is bool:
            return False
        if origin is list:
            args = get_args(ann)
            elem = args[0] if args else Any
            if elem is Any or elem is dict or get_origin(elem) is dict:
                return []
            return [_sample(elem)]
        if origin is dict or ann is dict:
            return {}
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            return _build_str_skeleton(ann, str_val, next_seen)
        return None

    for name, fld in model_cls.model_fields.items():
        val = _sample(fld.annotation)
        if val is not None:
            out[name] = val
    return out


def _collect_str_field_values(model_cls: type[BaseModel], payload: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    items: list[tuple[str, Any]] = []

    def _inspect(ann: Any) -> tuple[bool, type[BaseModel] | None, Any | None]:
        if ann is None:
            return False, None, None
        origin = get_origin(ann)
        if origin is Union or origin is types.UnionType:
            is_s = False
            sub = None
            elem = None
            for part in (a for a in get_args(ann) if a is not type(None)):
                ps, psub, pelem = _inspect(part)
                is_s = is_s or ps
                sub = sub or psub
                elem = elem or pelem
            return is_s, sub, elem
        if origin is Literal or ann is str:
            return True, None, None
        if origin is list:
            args = get_args(ann)
            return False, None, (args[0] if args else Any)
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            return False, ann, None
        return False, None, None

    for name, fld in model_cls.model_fields.items():
        if name not in payload:
            continue
        path = f"{prefix}.{name}" if prefix else name
        val = payload[name]
        is_str, sub, list_elem = _inspect(fld.annotation)
        if is_str:
            items.append((path, val))
        elif sub is not None and isinstance(val, dict):
            items.extend(_collect_str_field_values(sub, val, path))
        elif list_elem is not None and isinstance(val, list):
            elem_str, elem_sub, _ = _inspect(list_elem)
            for idx, elem in enumerate(val):
                if elem_str:
                    items.append((f"{path}[{idx}]", elem))
                elif elem_sub is not None and isinstance(elem, dict):
                    items.extend(_collect_str_field_values(elem_sub, elem, f"{path}[{idx}]"))
    return items


@pytest.mark.parametrize("sample_str", ["000123", "00", "{参考}", "[1,2]", "3.14"])
def test_class2_schema_driven_coerce_types_preserves_all_itinerary_str_fields(sample_str: str) -> None:
    from agent.itinerary.rendering import coerce_types
    from agent.schemas import Itinerary

    payload = _build_str_skeleton(Itinerary, sample_str)
    coerced = coerce_types(payload)
    entries = _collect_str_field_values(Itinerary, coerced)
    assert len(entries) >= 60
    for path, val in entries:
        assert val == sample_str and isinstance(val, str), f"{path} mutated {sample_str!r} -> {val!r}"


def test_class2_combinatorial_nlp_negation_matrix() -> None:
    from agent.integrations.research_policy import (
        allowed_research_tool,
        note_research_allowed,
    )
    from agent.itinerary.rail_preparation import _parse_requested_rail_seat
    from agent.planning.intent import parse_intent, resolve_followup
    from agent.planning.mediation import mediate_group_preferences

    for neg_prefix in ("不去", "不到", "不要去", "别去"):
        for neg_city in ("苏州", "南京"):
            for sep in ("，", "；"):
                slots = parse_intent(f"想去杭州玩两天{sep}{neg_prefix}{neg_city}")
                assert slots.get("destination") == "杭州", (neg_prefix, neg_city, sep, slots)

    assert parse_intent("去杭州玩2天，不要错过西湖")["destination"] == "杭州"
    assert parse_intent("别人推荐去杭州玩2天")["destination"] == "杭州"

    assert allowed_research_tool("rednote__search_notes", "不要错过小红书攻略") is True
    assert allowed_research_tool("rednote__search_notes", "别人推荐的小红书笔记可以看看") is True
    assert allowed_research_tool("rednote__search_notes", "不要看小红书，不过查一下攻略") is False
    assert allowed_research_tool("rednote__search_notes", "不要看任何第三方旅游网站或者小红书笔记") is False
    assert note_research_allowed("不要看任何第三方旅游网站或者小红书笔记") is False
    assert allowed_research_tool("rednote__search_notes", "不要把小红书攻略错过了") is True
    assert note_research_allowed("不要把小红书攻略错过了") is True
    assert note_research_allowed("不是不用小红书") is True
    assert allowed_research_tool("data__diandian_ask", "不用问点点；后来想想还是问点点吧") is True

    prev = [{"role": "user", "name": "user_request", "content": "2026-11-10从上海去杭州玩2天，需要午休，往返高铁。"}]
    kept = resolve_followup("不需要返程，保留午休", prev).split("\n本次补充：", 1)[0]
    assert "需要午休" in kept and "往返" not in kept

    assert _parse_requested_rail_seat(["不要二等座，改选一等座"]) == "一等座"
    assert _parse_requested_rail_seat(["要一等座", "不用一等座了"]) is None

    mediated = mediate_group_preferences(text="带老人和孩子去杭州玩2天，不去夜市", destination="杭州", days=2)
    assert mediated is not None
    mediated_json = json.dumps(mediated, ensure_ascii=False)
    assert "同伴/年轻人" not in [m["role"] for m in mediated["members"]]
    assert "夜间美食/潮流打卡自由度" not in mediated_json
    assert "夜游/夜宵组" not in mediated_json
    assert "逛夜市" not in mediated_json
    assert not any(
        "夜游" in grp.get("members", "")
        for blk in mediated["split_blocks"]
        for grp in blk.get("groups", [])
    )

    for positive_text in (
        "带老人和孩子去杭州玩2天，不要错过夜市",
        "带老人和孩子去杭州玩2天，不是不去夜市",
    ):
        mediated_pos = mediate_group_preferences(text=positive_text, destination="杭州", days=2)
        assert mediated_pos is not None
        assert "同伴/年轻人" in [m["role"] for m in mediated_pos["members"]]
        assert any(
            "夜间美食/潮流打卡自由度" in (m.get("hard_constraints") or [])
            for m in mediated_pos["members"]
        )
        assert any(
            "夜游" in grp.get("members", "")
            for blk in mediated_pos["split_blocks"]
            for grp in blk.get("groups", [])
        )


def test_class2_guide_cache_key_and_date_shift_invariants() -> None:
    from agent.integrations.guide_search import _normalized_guide_cache_key
    from scripts.evaluation.shift_acceptance_dates import _shift_text

    keys = {
        json.dumps(_normalized_guide_cache_key("杭州 西湖 2天 攻略", "杭州", 6), sort_keys=True, ensure_ascii=False),
        json.dumps(_normalized_guide_cache_key("杭州 西湖 3天 攻略", "杭州", 6), sort_keys=True, ensure_ascii=False),
        json.dumps(_normalized_guide_cache_key("杭州 灵隐寺 2天 攻略", "杭州", 6), sort_keys=True, ensure_ascii=False),
        json.dumps(_normalized_guide_cache_key("杭州 西湖 2天 亲子 攻略", "杭州", 6), sort_keys=True, ensure_ascii=False),
    }
    assert len(keys) == 4

    shifted_cross = _shift_text("2026年12月28日至1月5日去哈尔滨", timedelta(days=365))
    assert "2027年12月28日" in shifted_cross and "1月5日" in shifted_cross

    shifted_leap = _shift_text("2028年2月29日去杭州", timedelta(days=1))
    assert shifted_leap == "2028年3月1日去杭州"


# ---------------------------------------------------------------------------
# Class 3: Route-Auto-Discovery Replay Guard & Non-Undo Preservation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_class3_route_autodiscovery_replay_guard_and_non_undo_preservation(
    tmp_path: Path, sample_itinerary: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent.itinerary.schedule import required_transport
    from agent.maps.provider import ProviderResult
    from agent.schemas import Itinerary
    from agent.web.app import create_app
    from agent.web.research import atomic_json, revision
    from agent.web.route_query import query_route
    from agent.web.runs import RunRecord

    day = (datetime.now(UTC) + timedelta(days=2)).date().isoformat()

    class _FakeRegistry:
        def get(self, name: str):
            return name in {"open_meteo__weather_forecast", "data__amap_route"}

        def specs(self):
            return []

        async def execute(self, name: str, args: dict, **_kwargs) -> str:
            if name == "open_meteo__weather_forecast":
                return json.dumps({
                    "ok": True,
                    "data": {"daily": {"time": [day], "weather_code": [0], "temperature_2m_min": [15], "temperature_2m_max": [24]}},
                })
            if name == "data__amap_route":
                return json.dumps({
                    "ok": True,
                    "tool": "data__amap_route",
                    "data": {
                        "mode": args.get("mode", "driving"),
                        "origin": args.get("origin", "120.155,30.248"),
                        "destination": args.get("destination", "120.101,30.241"),
                        "routes": [{"duration_s": 1200, "distance_m": 6000, "tolls_cny": 0, "steps": [{"instruction": "沿路行驶", "road": "天目山路", "duration_s": 1200, "distance_m": 6000}]}],
                    },
                    "meta": {"evidence_id": "route_ev_1"},
                })
            return json.dumps({"ok": False})

    class _FakeGW:
        async def __aexit__(self, *_a):
            return None

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (_FakeRegistry(), _FakeGW()),
        memory_factory=lambda: None,
    )
    manager = app.state.run_manager
    itin = deepcopy(sample_itinerary)
    itin["request_summary"].update(start_date=day, end_date=day)
    itin["days"] = [itin["days"][0]]
    itin["days"][0]["date"] = day
    itin["days"][0]["items"][0]["place_ids"] = ["p_westlake"]
    itin["days"][0]["items"].append(
        {
            "time_slot": "14:00-16:00",
            "title": "灵隐寺",
            "kind": "attraction",
            "duration_min": 120,
            "place_ids": ["p_lingyin"],
            "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_3"},
        }
    )
    itin["map_places"] = [
        {
            "id": "p_station",
            "name": "杭州东站",
            "geo": {"lng": 120.212, "lat": 30.291},
            "coordinate_system": "GCJ-02",
            "day_indexes": [0],
            "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_1"},
        },
        {
            "id": "p_westlake",
            "name": "西湖",
            "geo": {"lng": 120.155, "lat": 30.248},
            "coordinate_system": "GCJ-02",
            "day_indexes": [0],
            "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_2"},
        },
        {
            "id": "p_lingyin",
            "name": "灵隐寺",
            "geo": {"lng": 120.101, "lat": 30.241},
            "coordinate_system": "GCJ-02",
            "day_indexes": [0],
            "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_3"},
        },
    ]
    reqs = required_transport(Itinerary.model_validate(itin))
    assert reqs
    itin["transport_coverage"] = [req.model_dump(mode="json") for req in reqs]

    replay_rec = RunRecord(
        run_id="replay-auto-1",
        query="杭州一日游",
        session_id="",
        user_id="local-user",
        status="replayed",
        replay=True,
        itinerary=deepcopy(itin),
        answer=itin["answer"],
        itinerary_path=tmp_path / "runs" / "replay-auto-1.itinerary.json",
        messages_path=tmp_path / "runs" / "replay-auto-1.messages.json",
        trace_path=tmp_path / "runs" / "replay-auto-1.jsonl",
    )
    atomic_json(replay_rec.itinerary_path, itin)
    atomic_json(replay_rec.messages_path, [{"role": "user", "content": "杭州一日游"}])
    replay_rec.trace_path.write_text(
        json.dumps({"event": "run_start", "run_id": replay_rec.run_id}) + "\n"
        + json.dumps({"event": "run_end", "run_id": replay_rec.run_id, "status": "submitted"}) + "\n",
        encoding="utf-8",
    )
    manager.records[replay_rec.run_id] = replay_rec

    readonly_compute = {"/api/runs/{run_id}/card-proximity"}
    mutating_routes: list[tuple[str, str]] = []
    for route in app.routes:
        if isinstance(route, Route) and route.path.startswith("/api/runs/{run_id}/"):
            for method in sorted(route.methods or ()):
                if method not in {"GET", "HEAD", "OPTIONS"} and route.path not in readonly_compute:
                    mutating_routes.append((method, route.path))
    assert len(mutating_routes) >= 9

    payloads = {
        "/itinerary": {"title": "新标题"},
        "/research": {"action": "refresh", "categories": ["weather"]},
        "/workspace": {"revision": 0, "document": {"tasks": [], "notes": "", "expenses": [], "companions": [], "wishlist": []}},
        "/enrichment/retry": {"persona": "点点"},
        "/replan-from-now": {"day_index": 0, "current_time": "10:00"},
        "/steer": {"query": "改去灵隐寺"},
    }

    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for method, route_path in mutating_routes:
                body = next((v for suffix, v in payloads.items() if route_path.endswith(suffix)), {})
                resp = await client.request(method, route_path.replace("{run_id}", replay_rec.run_id), json=body)
                assert resp.status_code == 409, f"{method} {route_path} -> {resp.status_code}: {resp.text}"
                assert resp.json()["error"]["code"] == "REPLAY_READ_ONLY"

            assert (await client.get(f"/api/runs/{replay_rec.run_id}/itinerary")).status_code == 200
            assert (await client.post(f"/api/runs/{replay_rec.run_id}/card-proximity", json={"items": [{"id": "c1", "title": "西湖"}]})).status_code == 200

            # Non-undo mutations preserve previous_itinerary.
            prev_itin = {**deepcopy(itin), "answer": "上一版"}
            edit_rec = RunRecord(
                run_id="edit-prev-1",
                query="杭州一日游",
                session_id="sess-edit",
                user_id="local-user",
                status="submitted",
                itinerary=deepcopy(itin),
                previous_itinerary=deepcopy(prev_itin),
                previous_validation={"answer": "上一版", "issues": [], "verification_status": "complete_verified"},
                answer=itin["answer"],
                itinerary_path=tmp_path / "runs" / "edit-prev-1.itinerary.json",
                messages_path=tmp_path / "runs" / "edit-prev-1.messages.json",
                trace_path=tmp_path / "runs" / "edit-prev-1.jsonl",
            )
            atomic_json(edit_rec.itinerary_path, itin)
            atomic_json(edit_rec.messages_path, [])
            atomic_json(tmp_path / "runs" / "edit-prev-1.previous_itinerary.json", {"itinerary": prev_itin, "validation": edit_rec.previous_validation})
            edit_rec.trace_path.write_text(json.dumps({"event": "run_end", "run_id": edit_rec.run_id, "status": "submitted"}) + "\n", encoding="utf-8")
            manager.records[edit_rec.run_id] = edit_rec

            assert (await client.patch(f"/api/runs/{edit_rec.run_id}/itinerary", json={"title": "改标题"})).status_code == 200
            assert edit_rec.previous_itinerary == prev_itin

            req_id = "b" * 32
            prev_resp = await client.post(f"/api/runs/{edit_rec.run_id}/research", json={"action": "refresh", "categories": ["weather"], "request_id": req_id})
            assert prev_resp.status_code == 200
            apply_resp = await client.post(f"/api/runs/{edit_rec.run_id}/research", json={"action": "apply", "proposal_id": req_id, "base_revision": prev_resp.json()["base_revision"]})
            assert apply_resp.status_code == 200
            assert edit_rec.previous_itinerary == prev_itin

            monkeypatch.setattr("agent.web.maps.settings.amap_enabled", True)
            monkeypatch.setattr("agent.web.maps.settings.amap_api_key", "test-amap-key")  # public-scan: synthetic-fixture

            class _FakeAMap:
                def __init__(self, *_a, **_k):
                    pass

                async def fetch(self, **_k):
                    return ProviderResult(True, data=[])

            with (
                patch("agent.web.maps.AMapProvider", _FakeAMap),
                patch("agent.web.maps.complete_map_evidence", new=AsyncMock(return_value=deepcopy(edit_rec.itinerary))),
                patch("agent.web.maps.finalize_output", return_value=(deepcopy(edit_rec.itinerary), [])),
            ):
                assert (await client.post(f"/api/runs/{edit_rec.run_id}/map")).status_code == 200
            assert edit_rec.previous_itinerary == prev_itin

            # query_route preserves previous_itinerary as well.
            target_row = next(r for r in edit_rec.itinerary["transport_coverage"] if r.get("kind") != "intercity")
            qr = await query_route(
                manager,
                edit_rec,
                {
                    "request_id": "c" * 32,
                    "base_revision": revision(edit_rec.itinerary),
                    "mode": "driving",
                    "day_index": 0,
                    "date": day,
                    "leg_id": target_row["id"],
                },
            )
            assert qr is not None
            assert edit_rec.previous_itinerary == prev_itin
    finally:
        await manager.shutdown()


# ---------------------------------------------------------------------------
# Class 4: Cross-Boundary & Packaging Invariants
# ---------------------------------------------------------------------------


def test_class4_packaging_compose_env_and_service_worker_invariants() -> None:
    compose = yaml.safe_load((_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    default_env = services["travel-agent"].get("environment") or {}
    default_db = (
        default_env.get("AGENT_RUN_DB_PATH", "")
        if isinstance(default_env, dict)
        else next((item.split("=", 1)[1] for item in default_env if str(item).startswith("AGENT_RUN_DB_PATH=")), "")
    )
    assert default_db in ("", "${AGENT_RUN_DB_PATH:-}")

    queued = services["travel-agent-queued"]
    worker_svc = services["travel-agent-worker"]
    assert queued.get("profiles") == ["queue"]
    assert worker_svc.get("profiles") == ["queue"]
    assert "127.0.0.1:8001:8000" in queued.get("ports", [])
    queued_db = queued["environment"]["AGENT_RUN_DB_PATH"]
    worker_db = worker_svc["environment"]["AGENT_RUN_DB_PATH"]
    assert queued_db and queued_db == worker_db == "/app/data/travel_agent.sqlite3"

    # .env.example dead-key check against agent/ + config/ + scripts/ + desktop/
    env_keys: list[str] = []
    for raw_line in (_ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        s = raw_line.strip()
        if s.startswith("# "):
            s = s[2:].strip()
        m = re.match(r"^([A-Z][A-Z0-9_]+)=", s)
        if m:
            env_keys.append(m.group(1))
    assert "MCP_TOOL_TIMEOUT_S" not in env_keys
    corpus = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for d in ("agent", "config", "scripts", "desktop")
        for p in (_ROOT / d).rglob("*")
        if p.is_file() and p.suffix in {".py", ".yaml", ".yml", ".ps1", ".sh", ".cjs", ".mjs"}
    )
    dead_keys = [k for k in dict.fromkeys(env_keys) if k not in corpus]
    assert dead_keys == [], f"Dead .env.example keys: {dead_keys}"

    # web/dist vs web/public/sw.js asset retention invariant
    dist_index = _ROOT / "web" / "dist" / "index.html"
    if dist_index.is_file():
        html = dist_index.read_text(encoding="utf-8")
        meta = re.search(r'<meta name="travel-build-assets" content="([^"]*)"', html)
        assert meta is not None, "web/dist/index.html missing travel-build-assets manifest"
        listed_assets = set(meta.group(1).split())
        emitted_assets = {
            f"/assets/{p.name}"
            for p in (_ROOT / "web" / "dist" / "assets").iterdir()
            if p.is_file() and p.suffix in {".js", ".css"}
        }
        assert emitted_assets <= listed_assets, f"Unlisted chunks pruned by sw.js: {emitted_assets - listed_assets}"

    contracts_test = (_ROOT / "web" / "src" / "lib" / "frontendContracts.test.mjs").read_text(encoding="utf-8")
    for token in ("safeMarkdownImageSrc", "enrichmentDedupKey", "canonicalWorkspaceKey", "isReplayItinerary"):
        assert token in contracts_test


# ---------------------------------------------------------------------------
# Class 5: Async Gateway & Budget/Stay State Machines
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_class5_mcp_and_llm_gateway_state_machines(monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.integrations import mcp
    from agent.integrations.mcp import MCPGateway, MCPServerConfig
    from agent.llm.base import LLMProvider, LLMResponse
    from agent.llm.gateway import CircuitBreaker, Endpoint, EndpointState, LLMGateway
    from agent.llm.runtime import request_runtime

    cfg = MCPServerConfig(alias="osm", capability=["geo"], public_osm_access=True)
    gw = MCPGateway([cfg])
    gw._entered = True
    old_worker = SimpleNamespace(task=SimpleNamespace(done=lambda: True), close=lambda: asyncio.sleep(0))
    gw._workers["osm"] = old_worker
    gw._degraded.add("osm")
    gw._specs["osm__old"] = mcp.ToolSpec(
        external_name="osm__old", kind="mcp", namespace="osm", real_name="old", description="old", parameters={}
    )
    gw._discovered_counts["osm"] = 1

    class FailingWorker:
        def __init__(self, gateway: MCPGateway, config: MCPServerConfig) -> None:
            self.gateway = gateway
            self.config = config
            self.ready = asyncio.get_running_loop().create_future()
            self.task = asyncio.create_task(asyncio.sleep(0))

        async def close(self) -> None:
            if not self.task.done():
                self.task.cancel()
                await asyncio.gather(self.task, return_exceptions=True)

    monkeypatch.setattr(mcp, "_ServerWorker", FailingWorker)

    async def fail_wait(alias: str, worker_obj: Any, **_kw: Any) -> None:
        gw._specs["osm__partial"] = mcp.ToolSpec(
            external_name="osm__partial", kind="mcp", namespace="osm", real_name="partial", description="p", parameters={}
        )
        gw._discovered_counts[alias] = 2
        gw._mark_degraded(alias)
        worker_obj.ready.set_result(False)

    monkeypatch.setattr(gw, "_wait_for_worker_ready", fail_wait)
    await gw._recover_worker("osm")
    assert gw._workers["osm"] is old_worker
    assert "osm__old" in gw._specs and "osm__partial" not in gw._specs
    assert gw._discovered_counts["osm"] == 1
    await old_worker.close()

    # LLMGateway failover pricing, on_thinking, and expired deadline breaker protection
    class PrimaryFail(LLMProvider):
        name = "primary"

        async def complete(self, *_a, **_kw):
            raise RuntimeError("down")

        async def complete_streamed(self, _msgs, _tools=None, *, model, on_answer, on_thinking=None, **_kw):
            if on_thinking:
                on_thinking("p1")
            raise RuntimeError("stream down")

        def normalize_message(self, raw):
            return raw

        def estimate_cost(self, usage, model):
            return usage.get("prompt_tokens", 0) * 1e-6

    class SecondaryOk(LLMProvider):
        name = "secondary"

        async def complete(self, *_a, **_kw):
            raise AssertionError("expected stream")

        async def complete_streamed(self, _msgs, _tools=None, *, model, on_answer, on_thinking=None, **_kw):
            assert on_thinking is not None
            on_thinking("s1")
            on_answer("ok")
            return LLMResponse(
                message={"role": "assistant", "content": "ok"},
                usage={"prompt_tokens": 1_000_000, "completion_tokens": 0},
                latency_ms=5,
                thinking="s1",
            )

        def normalize_message(self, raw):
            return raw

        def estimate_cost(self, usage, model):
            return usage.get("prompt_tokens", 0) * 3e-6

    ep1 = Endpoint("ep1", PrimaryFail(), "m1", tier="primary")
    ep2 = Endpoint("ep2", SecondaryOk(), "m2", tier="secondary")
    lgw = LLMGateway([ep1, ep2], breaker=CircuitBreaker(threshold=1, cooldown_s=60.0))
    thoughts: list[str] = []
    resp = await lgw.complete_streamed([{"role": "user", "content": "hi"}], model="m1", on_answer=lambda _: None, on_thinking=thoughts.append)
    assert resp.endpoint_id == "ep2" and resp.cost_cny == pytest.approx(3.0)
    assert lgw.estimate_cost(resp.usage, "m1") == pytest.approx(3.0)
    assert thoughts == ["p1", "", "s1"]

    class TimeoutProv(LLMProvider):
        name = "to"

        async def complete(self, *_a, **_kw):
            raise TimeoutError("deadline")

        def normalize_message(self, raw):
            return raw

        def estimate_cost(self, usage, model):
            return 0.0

    ep_to = Endpoint("ep_to", TimeoutProv(), "m1", tier="primary")
    lgw2 = LLMGateway([ep_to], breaker=CircuitBreaker(threshold=1, cooldown_s=60.0))
    with request_runtime(time.monotonic() - 1.0), pytest.raises(TimeoutError):
        await lgw2.complete([{"role": "user", "content": "hi"}], model="m1")
    assert ep_to.state is EndpointState.closed


def test_class5_stay_anchor_and_partial_patch_budget_invariants() -> None:
    from agent.itinerary import disclosures, schedule, walking
    from agent.itinerary.money import classify_budget_line
    from agent.itinerary.partial_patch import (
        RailOption,
        _apply_micro_patch,
        _reconcile_patched_budget,
    )
    from agent.itinerary.validation import move_accommodation_to_unconfirmed
    from agent.schemas import Itinerary

    raw = {
        "answer": "",
        "request_summary": {"origin": "杭州", "destination": "杭州", "start_date": "2026-11-21", "end_date": "2026-11-22", "travelers": 1},
        "days": [
            {
                "date": "2026-11-21",
                "items": [
                    {"title": "西湖", "kind": "attraction", "time_slot": "09:00-11:00", "source": {"kind": "inference"}},
                    {"title": "杭州华侨饭店", "kind": "stay", "time_slot": "20:00-21:00", "place_ids": ["hotel_1"], "source": {"kind": "inference"}},
                ],
            },
            {
                "date": "2026-11-22",
                "items": [
                    {"title": "孤山", "kind": "attraction", "time_slot": "09:00-11:00", "place_ids": ["gushan_1"], "source": {"kind": "inference"}},
                ],
            },
        ],
        "map_places": [
            {
                "id": "hotel_1",
                "name": "杭州华侨饭店",
                "geo": {"lng": 120.16, "lat": 30.25},
                "day_indexes": [0],
                "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_hotel"},
            },
            {
                "id": "gushan_1",
                "name": "孤山",
                "geo": {"lng": 120.14, "lat": 30.25},
                "day_indexes": [1],
                "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo_gushan"},
            },
        ],
        "transport": [],
    }
    moved = move_accommodation_to_unconfirmed(raw)
    assert all(item["kind"] != "stay" for item in moved["days"][0]["items"])
    assert len(moved.get("stay_anchors") or []) == 1
    it_obj = Itinerary.model_validate(moved)
    assert any(edge[1].name == "杭州华侨饭店" for edge in schedule.prior_lodging_departure_edges(it_obj))
    assert walking.build_daily_walking_coverage(it_obj, [], limit_m=5000.0)

    reserve_line = {"item": "备用金（含往返机动）", "amount_cny": 300.0, "applies_to": "往返机动"}
    assert classify_budget_line(reserve_line) == "reserve"
    draft = {
        "transport": [
            {"mode": "rail", "summary": "G101", "fare_cny": 450.0, "source": {"kind": "tool"}},
            {"mode": "rail", "summary": "G102", "fare_cny": 450.0, "source": {"kind": "tool"}},
        ],
        "days": [
            {"date": "2026-11-21", "items": [{"title": "西湖", "kind": "attraction", "time_slot": "10:00-12:00", "source": {"kind": "inference"}}]},
            {"date": "2026-11-22", "items": []},
        ],
        "budget_estimate": {
            "total_cny": 1700.0,
            "breakdown": [
                {"item": "往返高铁二等座", "amount_cny": 900.0},
                dict(reserve_line),
                {"item": "餐饮估算", "amount_cny": 500.0},
            ],
        },
    }
    assert _reconcile_patched_budget(draft, travelers=1, outbound_leg=draft["transport"][0], return_leg=draft["transport"][1], outbound_opt=None, return_opt=None, budget_limit=1000.0) is True
    assert draft["budget_estimate"]["breakdown"][1]["amount_cny"] == 300.0
    assert draft["budget_estimate"]["breakdown"][2]["amount_cny"] == 500.0

    # budget_exceeded emits canonical actual/expected/excess keys compatible with disclosures.budget_overage_disclosed
    # and guards non-finite float("nan") fare_cny on legs and RailOption.
    nan_opt = RailOption(
        train_code="G101",
        from_station="上海虹桥站",
        to_station="杭州东站",
        departure_time="08:00",
        arrival_time="09:00",
        depart_min=480,
        arrive_min=540,
        duration_min=60,
        seat="二等座",
        fare_cny=float("nan"),
        travel_date="2026-11-21",
        evidence_id="r_nan",
        availability="有",
    )
    over_draft: dict[str, Any] = {
        "request_summary": {"origin": "上海", "destination": "杭州", "start_date": "2026-11-21", "end_date": "2026-11-21", "travelers": 1, "budget_cny": 1000.0},
        "transport": [
            {"mode": "rail", "summary": "G101", "fare_cny": float("nan"), "source": {"kind": "tool"}},
            {"mode": "rail", "summary": "G102", "fare_cny": 450.0, "source": {"kind": "tool"}},
        ],
        "budget_estimate": {
            "total_cny": 1200.0,
            "breakdown": [
                {"id": "b1", "item": "往返高铁二等座", "amount_cny": 900.0},
                {"id": "b2", "item": "餐饮估算", "amount_cny": 300.0},
            ],
        },
        "advisories": [
            {"code": "budget_line_provenance", "line_id": "b1", "item": "往返高铁二等座", "amount_cny": 900.0, "status": "planning_estimate", "calculation": "900x1"},
            {"code": "budget_line_provenance", "line_id": "b2", "item": "餐饮估算", "amount_cny": 300.0, "status": "planning_estimate", "calculation": "300x1"},
        ],
    }
    assert _reconcile_patched_budget(
        over_draft,
        travelers=1,
        outbound_leg=over_draft["transport"][0],
        return_leg=over_draft["transport"][1],
        outbound_opt=nan_opt,
        return_opt=None,
        budget_limit=1000.0,
    ) is True
    assert over_draft["budget_estimate"]["breakdown"][0]["amount_cny"] == 900.0
    exceeded = next(adv for adv in over_draft["advisories"] if adv.get("code") == "budget_exceeded")
    assert exceeded["actual"] == 1200.0
    assert exceeded["expected"] == 1000.0
    assert exceeded["excess"] == 200.0
    assert disclosures.budget_overage_disclosed(over_draft) is True

    assert _apply_micro_patch(draft, {"op": "booking_lock", "day_index": 0, "booking": {"kind": "rail", "train_code": "D701", "from_station": "北京站", "to_station": "上海站", "start_time": "22:30", "arrive_time": "01:15", "seat": "软卧", "travel_date": "2026-11-21"}}) is True
    assert draft["transport"][0]["source"]["kind"] == "inference" and draft["transport"][0]["fare_cny"] is None


# ---------------------------------------------------------------------------
# Class 6, 7, 8: Static AST & CI Enforcement
# ---------------------------------------------------------------------------


_UNANNOTATED_EXCEPT_EXCEPTION_BASELINE: dict[str, int] = {
    "agent/llm/gateway.py": 2,
    "agent/llm/openai_compat.py": 1,
    "agent/runtime/setup.py": 1,
    "agent/runtime/worker.py": 1,
    "agent/security.py": 1,
    "agent/web/runs.py": 1,
}


def test_class6_static_ast_except_exception_baseline_and_ci_wiring() -> None:
    observed: dict[str, int] = {}
    for py_file in sorted((_ROOT / "agent").rglob("*.py")):
        rel = py_file.relative_to(_ROOT).as_posix()
        lines = py_file.read_text(encoding="utf-8").splitlines()
        tree = ast.parse("\n".join(lines), filename=rel)
        count = 0
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ExceptHandler)
                and isinstance(node.type, ast.Name)
                and node.type.id == "Exception"
                and "noqa: BLE001" not in lines[node.lineno - 1]
            ):
                count += 1
        if count:
            observed[rel] = count

    regressions = {
        rel: (cnt, _UNANNOTATED_EXCEPT_EXCEPTION_BASELINE.get(rel, 0))
        for rel, cnt in observed.items()
        if cnt > _UNANNOTATED_EXCEPT_EXCEPTION_BASELINE.get(rel, 0)
    }
    assert not regressions, f"New unannotated 'except Exception' handlers require '# noqa: BLE001': {regressions}"

    ci_text = (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "scripts.maintenance.check_refactor_consistency" in ci_text
    assert "scripts/evaluation/live_group_chat_smoke.mjs --self-check" in ci_text
