"""Regression tests covering Round 7 full-repository audit fixes across Batches 1-5."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agent.config import configured_env
from agent.integrations.hotels import _LODGING_LINE, select_hotel
from agent.integrations.providers import (
    MemoryProviderCache,
    ProviderMeta,
    ProviderResult,
    ProviderRouter,
)
from agent.integrations.research_policy import allowed_research_tool
from agent.itinerary.budget_provenance import _matching_quote
from agent.itinerary.partial_patch import (
    _reconcile_patched_budget,
    _requested_seat_for_patch,
)
from agent.itinerary.rendering import coerce_types
from agent.itinerary.repairs import _is_user_named_place
from agent.itinerary.schedule import _is_intercity_mode
from agent.itinerary.transport_compare import _extract_flight_option
from agent.llm.gateway import CircuitBreaker, Endpoint, LLMGateway
from agent.llm.ollama import OllamaOutputError, OllamaProvider
from agent.llm.runtime import request_runtime
from agent.memory.store import MemoryStore
from agent.schemas import Itinerary, TravelQuote
from agent.security import is_allowed_local_bridge_host
from agent.storage.db import RunDatabase
from agent.web.research import save_itinerary
from agent.web.runs import (
    LOCAL_USER_ID,
    APIError,
    RunManager,
    _infer_verification_status_from_itinerary,
)
from desktop import launcher
from scripts.evaluation.shift_acceptance_dates import _collect_dates, _shift_text
from scripts.maintenance.backup_runs import backup_project, verify_project


def test_configured_env_respects_empty_override_and_bridge_guard(monkeypatch):
    monkeypatch.setenv("AGENT_RUN_DB_PATH", "")
    assert configured_env("AGENT_RUN_DB_PATH", "run_db_path") == ""

    monkeypatch.setenv("AGENT_ALLOW_DOCKER_HOST_INTERNAL", "1")
    monkeypatch.setenv("AGENT_AUTH_MODE", "public")
    assert is_allowed_local_bridge_host("host.docker.internal") is False


@pytest.mark.asyncio
async def test_gateway_deadline_expired_skips_breaker_penalty():
    class TimeoutProvider:
        async def complete(self, *_args, **_kwargs):
            raise TimeoutError("deadline elapsed")

        async def complete_streamed(self, *_args, **_kwargs):
            raise TimeoutError("deadline elapsed")

        def estimate_cost(self, *_args, **_kwargs):
            return 0.0

    ep = Endpoint(id="ep-primary", provider=TimeoutProvider(), model="m", tier="primary")
    breaker = CircuitBreaker(threshold=1)
    gateway = LLMGateway([ep], breaker=breaker)

    with request_runtime(time.monotonic() - 1.0), pytest.raises(TimeoutError):
        await gateway.complete([{"role": "user", "content": "hi"}], model="m")

    assert breaker.allow(ep) is True


@pytest.mark.asyncio
async def test_ollama_exhausted_recovery_raises_output_error():
    calls = 0

    def handle(_request):
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            content=b'{"model":"qwen3.5:4b","message":{"role":"assistant","content":"","tool_calls":[]},"done":true,"done_reason":"stop"}\n',
        )

    provider = OllamaProvider()
    provider._client = httpx.AsyncClient(
        base_url="http://localhost/",
        transport=httpx.MockTransport(handle),
    )
    try:
        tools = [
            {
                "type": "function",
                "function": {"name": "local__submit_answer", "parameters": {"type": "object"}},
            }
        ]
        with pytest.raises(OllamaOutputError):
            await provider.complete(
                [{"role": "user", "content": "plan"}],
                tools,
                model="qwen3.5:4b",
                force_tool="local__submit_answer",
            )
        assert calls <= 3
    finally:
        await provider._client.aclose()


def test_memory_add_manual_deduplicates_against_auto_capture(tmp_path: Path):
    store = MemoryStore(tmp_path / "mem.db")
    try:
        store.write_facts(
            "local",
            [
                {
                    "category": "preference",
                    "content": "偏好靠窗高铁座位",
                    "raw_text": "高铁选靠窗",
                    "confidence": 0.9,
                }
            ],
            session_id="run-auto",
        )
        saved = store.add_manual("local", "偏好靠窗高铁座位", category="preference")
        rows = store.conn.execute(
            "SELECT memory_id, source FROM memories WHERE user_id='local' AND status='active'"
        ).fetchall()
        assert len(rows) == 1
        assert rows[0]["memory_id"] == saved["memory_id"]
        assert rows[0]["source"] == "user_manual"
    finally:
        store.close()


def test_infer_verification_status_catches_stale_quotes_and_pending_transport():
    grounded = {
        "destination": "杭州",
        "transport": [{"mode": "rail", "status": "ok", "source": {"kind": "tool"}}],
        "transport_coverage": [{"status": "verified"}],
        "budget_estimate": {"breakdown": [{"item": "高铁", "amount_cny": 150}]},
        "advisories": [],
        "travel_quotes": [{"category": "hotel", "stale": False}],
        "days": [],
    }
    assert _infer_verification_status_from_itinerary(grounded) is None

    stale_quote = {**grounded, "travel_quotes": [{"category": "hotel", "stale": True}]}
    assert _infer_verification_status_from_itinerary(stale_quote) == "evidence_unverified"

    pending_leg = {
        **grounded,
        "transport": [{"mode": "rail", "status": "pending", "source": {"kind": "inference"}}],
    }
    assert _infer_verification_status_from_itinerary(pending_leg) == "evidence_unverified"

    incomplete_budget = {
        **grounded,
        "advisories": [{"code": "budget_provenance_incomplete", "severity": "warning"}],
    }
    assert _infer_verification_status_from_itinerary(incomplete_budget) == "evidence_unverified"


@pytest.mark.asyncio
async def test_undo_guards_direct_mention_and_timeline_itinerary_status(tmp_path: Path):
    async def fake_agent(*_args, **_kwargs):
        return None

    manager = RunManager(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: None,
        run_agent_fn=fake_agent,
    )
    first = await manager.create({"query": "杭州两日游", "session_id": "sess-1"})
    if first.task is not None:
        await first.task
    first.itinerary = {"destination": "杭州", "days": [{"day": 1, "items": [{"title": "西湖"}]}]}
    first.status = "submitted"
    first.verification_status = "grounded"

    direct = await manager.create({"query": "@12306 上海到杭州", "session_id": "sess-1"})
    if direct.task is not None:
        await direct.task
    assert direct.previous_itinerary is None
    direct.status = "failed"

    timeline = await manager.session_timeline("sess-1", user_id=LOCAL_USER_ID)
    assert timeline["itinerary_run_id"] == first.run_id
    assert timeline["itinerary_status"] == "submitted"
    assert timeline["itinerary_verification_status"] == "grounded"

    first.previous_itinerary = {"destination": "杭州", "days": []}
    second = await manager.create({"query": "杭州三日游", "session_id": "sess-1"})
    if second.task is not None:
        await second.task
    second.itinerary = {"destination": "杭州", "days": [{"day": 1, "items": [{"title": "灵隐寺"}]}]}
    second.status = "submitted"

    with pytest.raises(APIError) as stale_undo:
        await manager.undo_run(first.run_id)
    assert stale_undo.value.status_code == 404
    assert stale_undo.value.code == "UNDO_UNAVAILABLE"

    with pytest.raises(APIError) as failed_undo:
        await manager.undo_run(direct.run_id)
    assert failed_undo.value.status_code == 404


@pytest.mark.asyncio
async def test_save_itinerary_downgrades_unverified_and_rail_revalidation(tmp_path: Path):
    async def fake_agent(*_args, **_kwargs):
        return None

    manager = RunManager(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: None,
        run_agent_fn=fake_agent,
    )
    rec = await manager.create({"query": "南京三日游", "session_id": "sess-2"})
    if rec.task is not None:
        await rec.task
    rec.status = "submitted"
    rec.verification_status = "grounded"

    save_itinerary(
        manager,
        rec,
        {
            "destination": "南京",
            "transport": [{"mode": "rail", "status": "pending", "source": {"kind": "inference"}}],
            "days": [{"day": 1, "items": [{"title": "夫子庙"}]}],
        },
        None,
    )
    assert rec.verification_status == "evidence_unverified"
    assert rec.itinerary is not None
    assert rec.itinerary["transport"][0]["status"] == "pending"

    raw_reval = {
        "destination": "南京",
        "transport": [{"mode": "rail", "status": "ok", "source": {"kind": "knowledge"}}],
        "rail_revalidation": [{"changed": True, "checked_at": "2026-12-05T10:00:00+08:00"}],
        "days": [],
    }
    assert _infer_verification_status_from_itinerary(raw_reval) == "evidence_unverified"


def test_hotel_lodging_matching_mixed_split_and_budget_recompute():
    assert _LODGING_LINE.fullmatch("酒店住宿（2晚）") is not None
    assert _LODGING_LINE.fullmatch("成都住宿") is not None
    assert _LODGING_LINE.fullmatch("高铁交通") is None

    now_iso = datetime.now(UTC).isoformat()
    raw_itinerary = {
        "destination": "杭州",
        "request_summary": {
            "start_date": "2026-12-10",
            "end_date": "2026-12-12",
            "travelers": 2,
            "budget_cny": 1500,
        },
        "budget_estimate": {
            "total_cny": 1000,
            "breakdown": [
                {"item": "住宿/餐饮", "amount_cny": 500},
                {"item": "门票", "amount_cny": 200},
            ],
        },
        "hotel_search": {
            "fetched_at": now_iso,
            "check_in": "2026-12-10",
            "check_out": "2026-12-12",
            "rooms": 1,
            "nights": 2,
            "offers": [
                {
                    "id": "h1",
                    "name": "西湖酒店",
                    "room_name": "大床房",
                    "total_reference": 1800,
                    "source_fetched_at": now_iso,
                    "quote": {
                        "category": "hotel",
                        "provider_id": "flyai",
                        "product_id": "prod-1",
                        "amount": 1800,
                        "unit": "stay",
                        "quantity": 1,
                        "stale": False,
                        "fetched_at": now_iso,
                        "travel_date": "2026-12-10",
                        "return_date": "2026-12-12",
                    },
                }
            ],
        },
    }
    with pytest.raises(ValueError, match="混合分项"):
        select_hotel(raw_itinerary, "h1")

    clean_itinerary = {
        **raw_itinerary,
        "budget_estimate": {
            "total_cny": 800,
            "breakdown": [
                {"item": "酒店住宿", "amount_cny": 600},
                {"item": "门票", "amount_cny": 200},
            ],
        },
    }
    updated = select_hotel(clean_itinerary, "h1")
    assert updated["hotel_search"]["selected_id"] == "h1"
    assert any(
        isinstance(adv, dict) and adv.get("code") == "budget_exceeded"
        for adv in updated.get("advisories", [])
    )


def test_partial_patch_flight_protection_seat_negation_and_provenance():
    assert _is_intercity_mode("plane") is True
    assert _is_intercity_mode("航空") is True
    assert _requested_seat_for_patch("", "不要二等座，改选一等座") == "一等座"
    assert _requested_seat_for_patch("", "选二等座但不要一等座") == "二等座"

    draft = {
        "transport": [
            {"mode": "flight", "from_city": "上海", "to_city": "成都", "fare_cny": 1200},
            {"mode": "rail", "from_city": "成都", "to_city": "乐山", "fare_cny": 54},
        ],
        "travel_quotes": [{"category": "hotel", "product_id": "hotel-99", "amount": 800}],
        "budget_estimate": {
            "total_cny": 2054,
            "breakdown": [
                {"item": "往返机票", "amount_cny": 1200},
                {"item": "高铁车票", "amount_cny": 54},
                {"item": "酒店住宿", "product_id": "hotel-99", "amount_cny": 800},
            ],
        },
    }
    ok = _reconcile_patched_budget(
        draft,
        travelers=2,
        outbound_leg=draft["transport"][1],
        return_leg=None,
        outbound_opt=None,
        return_opt=None,
        budget_limit=5000,
    )
    assert ok is True
    assert draft["budget_estimate"]["breakdown"][0]["amount_cny"] == 1200
    assert draft["budget_estimate"]["breakdown"][2]["amount_cny"] == 800

    now_iso = datetime.now(UTC).isoformat()
    quote = TravelQuote(
        category="flight",
        status="exact",
        currency="CNY",
        amount=1800,
        unit="trip",
        quantity=1,
        travel_date="2026-12-10",
        fetched_at=now_iso,
        provider_id="amadeus",
        evidence_id="call-f1",
    )
    itinerary = Itinerary(
        destination="成都",
        answer="成都两日行程示例",
        request_summary={
            "origin": "上海",
            "destination": "成都",
            "start_date": "2026-12-10",
            "end_date": "2026-12-12",
            "travelers": 2,
        },
    )
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-f1",
                    "function": {
                        "name": "data__flight_quotes",
                        "arguments": json.dumps(
                            {
                                "origin": "上海",
                                "destination": "成都",
                                "travel_date": "2026-12-10",
                                "travelers": 2,
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-f1",
            "content": json.dumps(
                {
                    "ok": True,
                    "tool": "data__flight_quotes",
                    "data": {"quotes": [quote.model_dump()]},
                }
            ),
        },
    ]
    matched = _matching_quote(itinerary, quote, messages)
    assert matched is not None
    assert matched["evidence_id"] == "call-f1"


def test_rendering_repairs_research_policy_provider_cache_and_connecting_flights():
    coerced = coerce_types(
        {
            "id": "00123",
            "evidence_id": "00456",
            "product_id": "00789",
            "place_ids": ["0001", "0002"],
            "duration_min": 12.2,
        }
    )
    assert coerced["id"] == "00123"
    assert coerced["evidence_id"] == "00456"
    assert coerced["product_id"] == "00789"
    assert coerced["place_ids"] == ["0001", "0002"]
    assert coerced["duration_min"] == 13

    assert _is_user_named_place("夫子庙", ["西湖", "夫子庙"]) is True

    assert not allowed_research_tool("rednote__search_notes", "杭州攻略，小红书不需要")
    assert not allowed_research_tool("rednote__search_notes", "不要看小红书，给我查西湖")
    assert allowed_research_tool("rednote__search_notes", "别人推荐的小红书攻略可以参考")
    assert not allowed_research_tool("data__diandian_ask", "杭州两日游，不要问点点")

    class DualCapabilityProvider:
        def __init__(self, capability: str) -> None:
            self.meta = ProviderMeta(
                id="amap",
                capability=capability,
                tier="T1",
                freshness_ttl_s=60,
                cache_ttl_s=60,
                quota_per_min=60,
                enabled=True,
            )

        async def health(self) -> bool:
            return True

        async def fetch(self, **_kwargs):
            return ProviderResult(
                ok=True,
                provider_id="amap",
                data={"capability": self.meta.capability},
            )

    async def check_cache():
        cache = MemoryProviderCache()
        router = ProviderRouter(
            {
                "search": [DualCapabilityProvider("search")],
                "details": [DualCapabilityProvider("details")],
            },
            cache=cache,
        )
        got_s = await router.fetch("search", q="西湖")
        got_d = await router.fetch("details", q="西湖")
        assert got_s.ok and got_s.data["capability"] == "search"
        assert got_d.ok and got_d.data["capability"] == "details"

    asyncio.run(check_cache())

    messages = [
        {
            "role": "tool",
            "content": json.dumps(
                {
                    "ok": True,
                    "tool": "data__flyai_flights",
                    "data": {
                        "dep_city": "哈尔滨",
                        "arr_city": "三亚",
                        "dep_date": "2026-12-20",
                        "flights": [
                            {
                                "airline": "CZ",
                                "flight_no": "CZ6123",
                                "dep_airport": "HRB",
                                "dep_time": "08:00",
                                "dep_datetime": "2026-12-20 08:00",
                                "duration_min": 420,
                                "price_cny": 1100,
                                "journey_type": "中转",
                            }
                        ],
                    },
                }
            ),
        }
    ]
    opt = _extract_flight_option(
        messages,
        origin="哈尔滨",
        destination="三亚",
        departure_date="2026-12-20",
    )
    assert opt is not None
    assert opt["label"] == "国内中转航班（飞猪 FlyAI）"


def test_desktop_launcher_backup_and_date_shift(tmp_path: Path, monkeypatch):
    mutex_a = launcher._desktop_mutex_name(tmp_path / "portable-a")
    mutex_b = launcher._desktop_mutex_name(tmp_path / "portable-b")
    assert mutex_a != mutex_b

    monkeypatch.setenv("AGENT_RUN_DB_PATH", "data/custom_jobs.sqlite3")
    for env_key in ("AGENT_AUTH_MODE", "TRAVEL_AGENT_DESKTOP", "TRAVEL_AGENT_DATA_ROOT"):
        monkeypatch.setenv(env_key, "")
        monkeypatch.delenv(env_key, raising=False)
    launcher._configure_desktop_env(portable=False)
    assert configured_env("AGENT_RUN_DB_PATH", "run_db_path") == ""

    proj = tmp_path / "proj"
    (proj / "runs").mkdir(parents=True)
    (proj / "artifacts").mkdir()
    (proj / "data").mkdir()
    (proj / "artifacts" / "empty.txt").write_bytes(b"")
    RunDatabase(proj / "data" / "custom_runs.sqlite3")
    monkeypatch.setenv("AGENT_RUN_DB_PATH", "data/custom_runs.sqlite3")
    snap = tmp_path / "snap"
    backup_project(proj, snap)
    manifest = verify_project(snap)
    paths = {row["path"] for row in manifest["files"]}
    assert "artifacts/empty.txt" in paths
    assert "data/custom_runs.sqlite3" in paths

    found: list = []
    _collect_dates({"start": "2026-12-30"}, found)
    assert len(found) == 1
    delta = datetime(2027, 1, 10, tzinfo=UTC) - datetime(2026, 12, 30, tzinfo=UTC)
    shifted = _shift_text("2026年12月30日至1月2日", delta)
    assert "2027年1月10日至1月13日" in shifted or "2027年1月10日至13日" in shifted
    assert isinstance(SimpleNamespace(ok=True), SimpleNamespace)
