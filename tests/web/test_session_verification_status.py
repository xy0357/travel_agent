"""Verification status propagation across RunManager, session summaries, and timelines."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from agent.runtime.trace import Trace
from agent.web.app import RunManager, RunRecord, create_app
from agent.web.projection import LOCAL_USER_ID


class _DummyGateway:
    def server_status(self) -> list[dict[str, Any]]:
        return []

    async def close(self) -> None:
        return None


def _base_lhasa_itinerary(
    *,
    transport: list[dict[str, Any]] | None = None,
    transport_coverage: list[dict[str, Any]] | None = None,
    breakdown: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "destination": "拉萨",
        "request_summary": {"destination": "拉萨", "days": 4, "travelers": 2},
        "days": [
            {"day": 1, "title": "抵达拉萨", "items": []},
            {"day": 2, "title": "布达拉宫", "items": []},
        ],
        "transport": transport if transport is not None else [],
        "transport_coverage": transport_coverage if transport_coverage is not None else [],
        "budget_estimate": {
            "total_cny": 4200,
            "breakdown": breakdown
            if breakdown is not None
            else [{"category": "住宿", "amount_cny": 2400}],
        },
        "answer": "拉萨4天行程已生成。",
    }


def _write_persisted_run(
    trace_dir: Path,
    *,
    run_id: str,
    session_id: str,
    query: str = "拉萨4天游",
    status: str = "submitted",
    verification_status: str | None = None,
    itinerary: dict[str, Any] | None = None,
    started_at: str = "2026-11-20T10:00:00+08:00",
    ended_at: str = "2026-11-20T10:02:00+08:00",
) -> Path:
    trace = Trace(run_id=run_id, trace_dir=str(trace_dir))
    trace.event("run_start", query=query, session_id=session_id, ts=started_at)
    trace.event("memory_persisted", session_id=session_id, messages_written=2)
    end_fields: dict[str, Any] = {"status": status, "steps": 2, "ts": ended_at}
    if verification_status is not None:
        end_fields["verification_status"] = verification_status
    trace.event("run_end", **end_fields)
    if itinerary is not None:
        trace.save_itinerary(itinerary)
    trace.save_messages(
        [
            {"role": "user", "content": query},
            {"role": "assistant", "content": "行程已生成。"},
        ]
    )
    trace.close()
    return trace_dir / f"{run_id}.jsonl"


async def _wait_terminal(manager: RunManager, run_id: str) -> RunRecord:
    for _ in range(80):
        record = manager.get(run_id, user_id=LOCAL_USER_ID)
        if record.status not in {"queued", "running", "cancelling", "waiting_approval"}:
            return record
        await asyncio.sleep(0.02)
    raise AssertionError(f"run {run_id} did not reach terminal state")


@pytest.mark.asyncio
async def test_live_run_exposes_and_updates_verification_status(tmp_path: Path) -> None:
    calls: list[str] = []

    async def fake_run_agent(query: str, *, trace: Trace, **_kwargs: Any) -> dict[str, Any]:
        calls.append(query)
        verif = "evidence_unverified" if len(calls) == 1 else "complete_verified"
        itinerary = _base_lhasa_itinerary(
            transport=[
                {
                    "mode": "flight",
                    "from": "成都",
                    "to": "拉萨",
                    "status": "pending" if verif == "evidence_unverified" else "verified",
                }
            ]
        )
        trace.event("run_start", query=query)
        trace.save_itinerary(itinerary)
        trace.event("run_end", status="submitted", verification_status=verif)
        return {
            "status": "submitted",
            "verification_status": verif,
            "answer": "拉萨行程已生成。",
            "itinerary": itinerary,
            "issues": [],
        }

    manager = RunManager(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _DummyGateway()),
        run_agent_fn=fake_run_agent,
        memory_factory=lambda: None,
    )
    try:
        first = await manager.create(
            {"query": "成都去拉萨4天游", "session_id": "sess-lhasa-live"},
            user_id=LOCAL_USER_ID,
        )
        first = await _wait_terminal(manager, first.run_id)

        pub = manager.public_record(first)
        assert pub["status"] == "submitted"
        assert pub["verification_status"] == "evidence_unverified"
        assert pub["verificationStatus"] == "evidence_unverified"

        sessions = await manager.list_sessions(user_id=LOCAL_USER_ID)
        assert len(sessions) == 1
        assert sessions[0]["session_id"] == "sess-lhasa-live"
        assert sessions[0]["latest_status"] == "submitted"
        assert sessions[0]["latest_verification_status"] == "evidence_unverified"

        timeline = await manager.session_timeline("sess-lhasa-live", user_id=LOCAL_USER_ID)
        assert timeline["latest_status"] == "submitted"
        assert timeline["latest_verification_status"] == "evidence_unverified"
        assert timeline["runs"][-1]["verification_status"] == "evidence_unverified"

        # A follow-up run that resolves verification must update the session summary.
        second = await manager.create(
            {"query": "补全拉萨往返航班", "session_id": "sess-lhasa-live"},
            user_id=LOCAL_USER_ID,
        )
        second = await _wait_terminal(manager, second.run_id)
        assert manager.public_record(second)["verification_status"] == "complete_verified"

        sessions_after = await manager.list_sessions(user_id=LOCAL_USER_ID)
        assert sessions_after[0]["latest_run_id"] == second.run_id
        assert sessions_after[0]["latest_verification_status"] == "complete_verified"

        timeline_after = await manager.session_timeline("sess-lhasa-live", user_id=LOCAL_USER_ID)
        assert timeline_after["latest_verification_status"] == "complete_verified"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_persisted_trace_summary_and_replay_read_run_end_verification_status(
    tmp_path: Path,
) -> None:
    trace_dir = tmp_path / "runs"
    _write_persisted_run(
        trace_dir,
        run_id="3247cc06762a",
        session_id="sess-lhasa-qa",
        query="拉萨4天行程",
        status="submitted",
        verification_status="evidence_unverified",
        itinerary=_base_lhasa_itinerary(),
        started_at="2026-11-20T10:00:00+08:00",
        ended_at="2026-11-20T10:05:00+08:00",
    )
    _write_persisted_run(
        trace_dir,
        run_id="src-unavail-01",
        session_id="sess-source-unavail",
        query="丽江3天游",
        status="submitted",
        verification_status="source_unavailable",
        started_at="2026-11-20T11:00:00+08:00",
        ended_at="2026-11-20T11:05:00+08:00",
    )
    _write_persisted_run(
        trace_dir,
        run_id="verified-run-01",
        session_id="sess-verified",
        query="杭州2天游",
        status="submitted",
        verification_status="complete_verified",
        started_at="2026-11-20T12:00:00+08:00",
        ended_at="2026-11-20T12:05:00+08:00",
    )

    manager = RunManager(trace_dir=trace_dir, memory_factory=lambda: None)
    try:
        sessions = await manager.list_sessions(user_id=LOCAL_USER_ID)
        by_session = {row["session_id"]: row for row in sessions}
        assert by_session["sess-lhasa-qa"]["latest_verification_status"] == "evidence_unverified"
        assert by_session["sess-source-unavail"]["latest_verification_status"] == "source_unavailable"
        assert by_session["sess-verified"]["latest_verification_status"] == "complete_verified"
        # Indexing stays summary_only until opened.
        assert manager.records["3247cc06762a"].summary_only

        timeline = await manager.session_timeline("sess-lhasa-qa", user_id=LOCAL_USER_ID)
        assert timeline["latest_verification_status"] == "evidence_unverified"

        replayed = await manager.create(
            {"replay": f"{trace_dir.name}/3247cc06762a.jsonl"},
            user_id=LOCAL_USER_ID,
        )
        assert replayed.verification_status == "evidence_unverified"
        assert manager.public_record(replayed)["verification_status"] == "evidence_unverified"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_persisted_summary_infers_evidence_unverified_from_companion_itinerary(
    tmp_path: Path,
) -> None:
    trace_dir = tmp_path / "runs"

    # Case 1: pending intercity flight in transport list (no verification_status in run_end).
    _write_persisted_run(
        trace_dir,
        run_id="legacy-flight-pending",
        session_id="sess-pending-flight",
        query="拉萨4天行程",
        status="submitted",
        verification_status=None,
        itinerary=_base_lhasa_itinerary(
            transport=[{"mode": "flight", "from": "成都", "to": "拉萨", "status": "pending"}]
        ),
        started_at="2026-11-20T10:00:00+08:00",
        ended_at="2026-11-20T10:01:00+08:00",
    )
    # Case 2: unverified transport_coverage row.
    _write_persisted_run(
        trace_dir,
        run_id="legacy-cov-missing",
        session_id="sess-cov-missing",
        query="拉萨4天行程",
        status="submitted",
        verification_status=None,
        itinerary=_base_lhasa_itinerary(
            transport_coverage=[
                {"kind": "arrival", "status": "verified"},
                {"kind": "intercity", "status": "missing"},
            ]
        ),
        started_at="2026-11-20T11:00:00+08:00",
        ended_at="2026-11-20T11:01:00+08:00",
    )
    # Case 3: unpriced budget_estimate.breakdown row (amount_cny is None).
    _write_persisted_run(
        trace_dir,
        run_id="legacy-budget-unpriced",
        session_id="sess-budget-unpriced",
        query="拉萨4天行程",
        status="submitted",
        verification_status=None,
        itinerary=_base_lhasa_itinerary(
            breakdown=[
                {"category": "住宿", "amount_cny": 2000},
                {"category": "往返机票", "amount_cny": None},
            ]
        ),
        started_at="2026-11-20T12:00:00+08:00",
        ended_at="2026-11-20T12:01:00+08:00",
    )
    # Case 4: completely verified legacy itinerary should NOT be falsely marked unverified.
    _write_persisted_run(
        trace_dir,
        run_id="legacy-complete-ok",
        session_id="sess-complete-ok",
        query="拉萨4天行程",
        status="submitted",
        verification_status=None,
        itinerary=_base_lhasa_itinerary(
            transport=[{"mode": "rail", "from": "西宁", "to": "拉萨", "status": "verified"}],
            transport_coverage=[
                {"kind": "intercity", "status": "verified"},
                {"kind": "local", "status": "self_arranged"},
                {"kind": "departure", "status": "not_required"},
            ],
            breakdown=[
                {"category": "交通", "amount_cny": 980},
                {"category": "免费景点", "amount_cny": 0},
            ],
        ),
        started_at="2026-11-20T13:00:00+08:00",
        ended_at="2026-11-20T13:01:00+08:00",
    )

    manager = RunManager(trace_dir=trace_dir, memory_factory=lambda: None)
    try:
        sessions = await manager.list_sessions(user_id=LOCAL_USER_ID)
        by_session = {row["session_id"]: row for row in sessions}
        assert by_session["sess-pending-flight"]["latest_verification_status"] == "evidence_unverified"
        assert by_session["sess-cov-missing"]["latest_verification_status"] == "evidence_unverified"
        assert by_session["sess-budget-unpriced"]["latest_verification_status"] == "evidence_unverified"
        assert by_session["sess-complete-ok"]["latest_verification_status"] is None

        # Opening detail / timeline also exposes inferred status for legacy traces.
        detail_pub = manager.public_record(manager.get("legacy-flight-pending", user_id=LOCAL_USER_ID))
        assert detail_pub["verification_status"] == "evidence_unverified"

        timeline = await manager.session_timeline("sess-budget-unpriced", user_id=LOCAL_USER_ID)
        assert timeline["latest_verification_status"] == "evidence_unverified"
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_public_events_syncs_verification_status_and_http_api_exposes_fields(
    tmp_path: Path,
) -> None:
    trace_dir = tmp_path / "runs"
    trace_path = _write_persisted_run(
        trace_dir,
        run_id="http-lhasa-01",
        session_id="sess-http-lhasa",
        query="拉萨4天行程",
        status="submitted",
        verification_status="evidence_unverified",
        itinerary=_base_lhasa_itinerary(
            transport=[{"mode": "flight", "from": "北京", "to": "拉萨", "status": "pending"}]
        ),
    )

    # Verify public_events syncs verification_status onto an existing RunRecord.
    direct_manager = RunManager(trace_dir=trace_dir, memory_factory=lambda: None)
    try:
        rec = RunRecord(
            run_id="http-lhasa-01",
            query="拉萨4天行程",
            session_id="sess-http-lhasa",
            user_id=LOCAL_USER_ID,
            status="submitted",
            trace_path=trace_path,
        )
        assert rec.verification_status is None
        direct_manager.public_events(rec)
        assert rec.verification_status == "evidence_unverified"
    finally:
        await direct_manager.shutdown()

    # Verify HTTP API endpoints surface verification_status and latest_verification_status.
    app = create_app(trace_dir=trace_dir, memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            sessions_resp = await client.get("/api/sessions")
            assert sessions_resp.status_code == 200
            sessions = sessions_resp.json()["sessions"]
            assert sessions[0]["session_id"] == "sess-http-lhasa"
            assert sessions[0]["latest_status"] == "submitted"
            assert sessions[0]["latest_verification_status"] == "evidence_unverified"

            run_resp = await client.get("/api/runs/http-lhasa-01")
            assert run_resp.status_code == 200
            assert run_resp.json()["verification_status"] == "evidence_unverified"

            runs_resp = await client.get("/api/runs")
            assert runs_resp.status_code == 200
            assert runs_resp.json()["runs"][0]["verification_status"] == "evidence_unverified"

            timeline_resp = await client.get("/api/sessions/sess-http-lhasa/timeline")
            assert timeline_resp.status_code == 200
            assert timeline_resp.json()["latest_verification_status"] == "evidence_unverified"
    finally:
        await app.state.run_manager.shutdown()
