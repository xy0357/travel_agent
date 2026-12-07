"""Regression tests covering Round 8 full-repository audit fixes across Batches 1-5."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

import agent.integrations.guide_search as gs_mod
from agent.integrations.hotels import _classify_lodging_label, select_hotel
from agent.integrations.research_policy import allowed_research_tool
from agent.itinerary.budget_provenance import (
    _GENERIC_QUOTE_LINES,
    _flyai_hotel_line_sources,
)
from agent.itinerary.experience import _rest_minutes
from agent.itinerary.partial_patch import _reconcile_patched_budget
from agent.itinerary.rail_preparation import _parse_requested_rail_seat
from agent.itinerary.rendering import coerce_types
from agent.itinerary.schedule import _is_intercity_mode
from agent.runtime.trace import Trace
from agent.schemas import Itinerary
from agent.storage.db import RunDatabase
from agent.web.app import create_app
from agent.web.research import save_itinerary
from agent.web.runs import (
    LOCAL_USER_ID,
    APIError,
    RunManager,
    RunRecord,
    _infer_verification_status_from_itinerary,
)
from desktop import launcher
from scripts.evaluation.shift_acceptance_dates import _shift_text
from scripts.maintenance.backup_runs import backup_project, verify_project


class _DummyGateway:
    def server_status(self) -> list[dict[str, object]]:
        return []

    async def close(self) -> None:
        return None


def _sample_itinerary(
    *,
    advisories: list[dict[str, object]] | None = None,
    transport_coverage: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "destination": "苏州",
        "request_summary": {"destination": "苏州", "days": 2, "travelers": 2},
        "days": [
            {"day": 1, "title": "拙政园", "items": [{"title": "拙政园", "time_slot": "09:00-11:30"}]},
            {"day": 2, "title": "平江路", "items": [{"title": "平江路", "time_slot": "09:00-11:30"}]},
        ],
        "transport": [],
        "transport_coverage": transport_coverage if transport_coverage is not None else [],
        "budget_estimate": {
            "total_cny": 1200,
            "breakdown": [{"item": "住宿参考", "amount_cny": 800}],
        },
        "answer": "苏州2天行程",
    }
    if advisories is not None:
        payload["advisories"] = advisories
    return payload


def test_restart_summary_only_hydrates_itinerary_via_companion_path(tmp_path: Path) -> None:
    trace_dir = tmp_path / "runs"
    trace_dir.mkdir(parents=True)
    itinerary = _sample_itinerary()

    trace = Trace(run_id="run-r8-disk", trace_dir=str(trace_dir))
    trace.event("run_start", query="苏州2天游", session_id="sess-r8", user_id=LOCAL_USER_ID, ts="2026-12-01T10:00:00+08:00")
    trace.event("run_end", status="submitted", steps=2, ts="2026-12-01T10:02:00+08:00")
    trace.save_itinerary(itinerary)
    trace.save_messages([{"role": "user", "content": "苏州2天游"}, {"role": "assistant", "content": "苏州2天行程"}])
    trace.close()

    manager = RunManager(trace_dir=trace_dir)
    manager._hydrate_persisted_runs(limit=None, summary_only=True, user_id=LOCAL_USER_ID)
    assert manager.records["run-r8-disk"].summary_only is True
    assert manager.records["run-r8-disk"].itinerary is None

    loaded = manager._latest_session_itinerary_record("sess-r8", user_id=LOCAL_USER_ID)
    assert loaded is not None
    assert loaded.run_id == "run-r8-disk"
    assert loaded.itinerary is not None
    assert loaded.itinerary["destination"] == "苏州"


@pytest.mark.asyncio
async def test_replay_record_rejects_all_write_mutations(tmp_path: Path) -> None:
    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _DummyGateway()),
        memory_factory=lambda: None,
    )
    manager: RunManager = app.state.run_manager
    itinerary = _sample_itinerary()
    rec = RunRecord(
        run_id="run-replay-ro",
        session_id="sess-replay-ro",
        query="苏州2天游",
        user_id=LOCAL_USER_ID,
        status="submitted",
        replay=True,
        itinerary=itinerary,
        previous_itinerary=_sample_itinerary(),
        answer="苏州2天行程",
    )
    manager.records[rec.run_id] = rec

    with pytest.raises(APIError) as exc_info:
        save_itinerary(manager, rec, _sample_itinerary())
    assert exc_info.value.code == "REPLAY_READ_ONLY"

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            for method, path, payload in (
                ("POST", f"/api/runs/{rec.run_id}/undo", None),
                ("POST", f"/api/runs/{rec.run_id}/replan-from-now", {"day_index": 0, "current_time": "10:00"}),
                ("PATCH", f"/api/runs/{rec.run_id}/itinerary", {"title": "新标题"}),
                ("POST", f"/api/runs/{rec.run_id}/research", {"action": "versions"}),
                ("POST", f"/api/runs/{rec.run_id}/map", None),
            ):
                resp = await client.request(method, path, json=payload)
                assert resp.status_code == 409, (method, path, resp.text)
                assert resp.json()["error"]["code"] == "REPLAY_READ_ONLY"
    finally:
        await manager.shutdown()


def test_infer_verification_status_route_conflicts_and_legacy_allowlist() -> None:
    legacy_local = _sample_itinerary(
        transport_coverage=[{"kind": "local", "status": "self_arranged"}]
    )
    assert _infer_verification_status_from_itinerary(legacy_local) is None

    conflict_itin = _sample_itinerary(
        advisories=[{"code": "visit_order_mismatch", "message": "顺序冲突"}]
    )
    assert _infer_verification_status_from_itinerary(conflict_itin) == "evidence_unverified"


def test_select_hotel_uses_real_explain_budget_and_strict_lodging_classification() -> None:
    for pure in ("住宿/晚", "住宿2晚", "住宿（2晚，税费未确认）", "住宿（不含早）"):
        lodging, mixed = _classify_lodging_label(pure)
        assert lodging is True and mixed is False, pure

    for combo in ("住宿（含早）", "酒店（含早餐）", "住宿（2晚含早）", "酒店(含接送)", "住宿/餐饮"):
        _lodging, mixed = _classify_lodging_label(combo)
        assert mixed is True, combo

    now_iso = datetime.now(UTC).isoformat()
    today = datetime.now(UTC).date()
    check_in = (today + timedelta(days=5)).isoformat()
    check_out = (today + timedelta(days=7)).isoformat()
    raw = {
        "destination": "杭州",
        "budget": 1000,
        "request_summary": {"destination": "杭州", "start_date": check_in, "end_date": check_out, "days": 3, "travelers": 2, "budget_cny": 1000},
        "days": [],
        "travel_quotes": [],
        "unconfirmed": ["住宿待选"],
        "budget_estimate": {
            "total_cny": 950,
            "breakdown": [
                {"item": "住宿（不含早）", "amount_cny": 600, "unit_price_cny": 300, "quantity": 2, "unit": "间夜"},
                {"item": "高铁二等座", "amount_cny": 350},
            ],
        },
        "hotel_search": {
            "fetched_at": now_iso,
            "check_in": check_in,
            "check_out": check_out,
            "rooms": 1,
            "nights": 2,
            "offers": [
                {
                    "id": "offer-1",
                    "name": "西湖酒店",
                    "room_name": "大床房",
                    "total_reference": 800,
                    "source_fetched_at": now_iso,
                    "quote": {
                        "category": "hotel",
                        "provider_id": "flyai",
                        "product_id": "flyai:h1",
                        "amount": 400,
                        "quantity": 2,
                        "unit": "间夜",
                        "fetched_at": now_iso,
                        "travel_date": check_in,
                        "return_date": check_out,
                    },
                }
            ],
        },
    }
    updated = select_hotel(raw, "offer-1")
    assert updated["budget_estimate"]["total_cny"] == 1150
    codes = {adv.get("code") for adv in updated.get("advisories") or [] if isinstance(adv, dict)}
    assert "budget_exceeded" in codes
    assert any(
        isinstance(adv, dict)
        and adv.get("code") == "budget_line_provenance"
        and adv.get("status") == "verified"
        for adv in updated.get("advisories") or []
    )


def test_parse_requested_rail_seat_negation_and_cross_turn_cancel() -> None:
    assert _parse_requested_rail_seat(["不需要二等座"]) is None
    assert _parse_requested_rail_seat(["不想要商务座，安排二等座"]) == "二等座"
    assert _parse_requested_rail_seat(["帮我订特等座"]) == "特等座"
    assert _parse_requested_rail_seat(["先按一等座查吧", "不需要一等座了，改二等座"]) == "二等座"
    assert _parse_requested_rail_seat(["帮我选一等座", "不用一等座了"]) is None


def test_reconcile_patched_budget_skips_local_shuttle_and_protects_verified_hotel() -> None:
    draft: dict[str, object] = {
        "transport": [
            {"mode": "高铁", "summary": "G101 北京南站-南京南站"},
            {"mode": "高铁", "summary": "G102 南京南站-北京南站"},
        ],
        "advisories": [
            {"code": "budget_line_provenance", "item": "西湖酒店住宿", "status": "verified"},
        ],
        "budget_estimate": {
            "total_cny": 1880,
            "breakdown": [
                {"item": "机场大巴往返", "amount_cny": 80},
                {"item": "西湖酒店住宿", "amount_cny": 1200, "basis": "飞猪 FlyAI 参考报价"},
                {"item": "餐饮估算", "amount_cny": 600, "unit_price_cny": 300, "quantity": 2},
            ],
        },
    }
    ok = _reconcile_patched_budget(
        draft,
        travelers=2,
        outbound_leg={"fare_cny": 400},
        return_leg={"fare_cny": 400},
        outbound_opt=None,
        return_opt=None,
        budget_limit=1500,
    )
    assert ok is True
    lines = draft["budget_estimate"]["breakdown"]
    assert lines[0]["amount_cny"] == 80
    assert lines[1]["amount_cny"] == 1200
    assert lines[2]["amount_cny"] == 600
    assert any("参考开销估算超出预算上限" in note for note in draft.get("unconfirmed") or [])


def test_research_policy_opt_out_and_false_positive_phrases() -> None:
    assert allowed_research_tool("data__guide_search", "不要错过攻略里的美食") is True
    assert allowed_research_tool("data__diandian_ask", "不需要点点") is False
    assert allowed_research_tool("data__diandian_ask", "不要问点点了，不过攻略还是查一下") is False
    assert allowed_research_tool("data__guide_search", "不要问点点了，不过攻略还是查一下") is True
    assert allowed_research_tool("rednote__search_notes", "别用小红书，后来想想还是看看小红书笔记") is True


def test_experience_rest_minutes_and_schedule_intercity_and_coerce_types() -> None:
    assert _rest_minutes("每天午休一两小时") == 90
    assert _is_intercity_mode("airport_bus") is False
    assert _is_intercity_mode("air") is True

    coerced = coerce_types(
        {
            "selected_id": "12345",
            "poi_id": "00123",
            "note_id": "0009",
            "identity": "01",
            "note_identity": "002",
            "days": "2",
        }
    )
    assert coerced["selected_id"] == "12345"
    assert coerced["poi_id"] == "00123"
    assert coerced["note_id"] == "0009"
    assert coerced["identity"] == "01"
    assert coerced["note_identity"] == "002"
    assert coerced["days"] == 2


@pytest.mark.asyncio
async def test_guide_search_wikipedia_zh_short_ttl_and_wikivoyage_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gs_mod.settings, "bocha_api_key", "bocha-active-mode")
    provider = gs_mod.GuideSearchProvider(cache_dir=tmp_path)

    async def _no_bocha(*_args, **_kwargs):
        return None

    async def _no_tavily(*_args, **_kwargs):
        return None

    async def _wiki_zh(*_args, **_kwargs):
        return {
            "backend": "wikipedia_zh",
            "items": [{"title": "Suzhou", "url": "https://zh.wikipedia.org/wiki/Suzhou"}],
        }

    monkeypatch.setattr(provider, "_search_bocha", _no_bocha)
    monkeypatch.setattr(provider, "_search_tavily", _no_tavily)
    monkeypatch.setattr(provider, "_search_open_wiki", _wiki_zh)

    res = await provider.fetch(query="苏州 旅游攻略", destination="苏州", limit=4)
    assert res.ok is True

    primary_key = gs_mod._normalized_guide_cache_key("苏州 旅游攻略", "苏州", 4, days=None, backend_key="bocha")
    primary_payload = json.loads(provider._cache_file(primary_key).read_text(encoding="utf-8"))
    assert 0 < int(primary_payload["ttl_s"]) <= 300

    fallback_key = gs_mod._normalized_guide_cache_key("苏州 旅游攻略", "苏州", 4, days=None, backend_key="wikivoyage")
    assert provider._cache_file(fallback_key).is_file()


def test_budget_provenance_flyai_nights_and_amadeus_roundtrip() -> None:
    today = datetime.now(UTC).date()
    check_in = (today + timedelta(days=3)).isoformat()
    check_out = (today + timedelta(days=5)).isoformat()
    now_iso = datetime.now(UTC).isoformat()

    base_msg = {
        "role": "tool",
        "tool_call_id": "call-flyai-1",
        "name": "data__flyai_hotels",
        "content": json.dumps(
            {
                "ok": True,
                "tool": "data__flyai_hotels",
                "meta": {"fetched_at": now_iso},
                "data": {
                    "destination": "苏州",
                    "hotels": [
                        {
                            "id": "h99",
                            "name": "苏州中心酒店",
                            "price_cny": 500,
                            "check_in_date": check_in,
                            "check_out_date": check_out,
                            "source_fetched_at": now_iso,
                        }
                    ],
                },
            },
            ensure_ascii=False,
        ),
    }

    valid_itin = Itinerary.model_validate(
        {
            "destination": "苏州",
            "answer": "苏州3天行程",
            "request_summary": {
                "destination": "苏州",
                "start_date": check_in,
                "end_date": check_out,
                "days": 3,
                "room_count": 1,
            },
            "budget_estimate": {
                "total_cny": 1000,
                "breakdown": [
                    {
                        "item": "住宿参考",
                        "amount_cny": 1000,
                        "unit_price_cny": 500,
                        "quantity": 2,
                        "unit": "间夜",
                        "basis": "苏州中心酒店",
                    }
                ],
            },
        }
    )
    assert 0 in _flyai_hotel_line_sources(valid_itin, [base_msg])

    short_night_itin = Itinerary.model_validate(
        {
            "destination": "苏州",
            "answer": "苏州3天行程",
            "request_summary": {
                "destination": "苏州",
                "start_date": check_in,
                "end_date": check_out,
                "days": 3,
                "room_count": 1,
            },
            "budget_estimate": {
                "total_cny": 500,
                "breakdown": [
                    {
                        "item": "住宿参考",
                        "amount_cny": 500,
                        "unit_price_cny": 500,
                        "quantity": 1,
                        "unit": "间夜",
                        "basis": "苏州中心酒店",
                    }
                ],
            },
        }
    )
    assert _flyai_hotel_line_sources(short_night_itin, [base_msg]) == {}

    flight_re = re.compile(_GENERIC_QUOTE_LINES["flight"])
    assert flight_re.fullmatch("往返机票") is not None
    assert flight_re.fullmatch("单程机票参考") is not None


def test_backup_runs_skips_wal_sidecars_and_readonly_verify(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    runs = root / "runs"
    artifacts = root / "artifacts"
    data = root / "data"
    runs.mkdir(parents=True)
    artifacts.mkdir()
    data.mkdir()

    RunDatabase(data / "run_jobs.db")
    with sqlite3.connect(runs / "scratch.db") as conn:
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY)")
        conn.execute("INSERT INTO items VALUES (1)")
    (runs / "scratch.db-wal").write_bytes(b"stale-wal")
    (runs / "scratch.db-shm").write_bytes(b"stale-shm")

    snapshot = tmp_path / "snapshot"
    manifest = backup_project(root, snapshot)
    paths = {row["path"] for row in manifest["files"]}
    assert "runs/scratch.db" in paths
    assert "runs/scratch.db-wal" not in paths
    assert "runs/scratch.db-shm" not in paths

    verify_project(snapshot)
    assert not (snapshot / "data" / "run_jobs.db-wal").exists()
    assert not (snapshot / "data" / "run_jobs.db-shm").exists()


def test_shift_acceptance_dates_and_launcher_handoff_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    shifted = _shift_text("2026年12月28日出发，1月2日至3日游览", timedelta(days=7))
    assert shifted == "2027年1月4日出发，1月9日至10日游览"

    called = False

    def _fail_get(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("httpx.get should not be called for invalid URLs")

    monkeypatch.setattr(httpx, "get", _fail_get)
    (tmp_path / "data").mkdir(parents=True)
    for bad_url in ("http://127.0.0.1:8000@localhost", "http://127.0.0.1:99999"):
        (tmp_path / "data" / "desktop_url.txt").write_text(bad_url, encoding="utf-8")
        launcher._handoff_running_instance(tmp_path)
    assert called is False
