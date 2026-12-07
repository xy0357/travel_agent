"""Tests for P2.7 dynamic from-now emergency replanning and API undo support."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import httpx
import pytest

from agent.itinerary.emergency_replan import parse_clock_minutes, replan_day_from_now
from agent.itinerary.partial_patch import (
    _apply_micro_patch,
    parse_itinerary_micro_patch_ops,
)
from agent.runtime.tool_cards import infer_pending_sections
from agent.web.app import create_app


def _sample_itinerary() -> dict:
    return {
        "destination": "杭州",
        "request_summary": {
            "origin": "上海",
            "destination": "杭州",
            "start_date": "2026-10-01",
            "end_date": "2026-10-02",
            "travelers": 2,
        },
        "days": [
            {
                "date": "2026-10-01",
                "label": "第1天 · 西湖周边",
                "items": [
                    {
                        "title": "G7301上海虹桥→杭州东",
                        "kind": "rail",
                        "time_slot": "08:00-09:05",
                        "fixed_time": True,
                        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_1"},
                    },
                    {
                        "title": "断桥残雪游览",
                        "kind": "attraction",
                        "time_slot": "09:30-11:30",
                        "duration_min": 120,
                    },
                    {
                        "title": "楼外楼午餐",
                        "kind": "meal",
                        "time_slot": "11:45-12:45",
                        "duration_min": 60,
                    },
                    {
                        "title": "西湖游船与苏堤",
                        "kind": "attraction",
                        "time_slot": "13:00-15:00",
                        "duration_min": 120,
                    },
                    {
                        "title": "雷峰塔登高",
                        "kind": "attraction",
                        "time_slot": "15:20-17:20",
                        "duration_min": 120,
                    },
                    {
                        "title": "办理入住杭州西湖酒店",
                        "kind": "stay",
                        "time_slot": "19:30-20:30",
                        "fixed_time": True,
                    },
                ],
                "sights": [
                    {"name": "断桥残雪"},
                    {"name": "西湖游船"},
                    {"name": "雷峰塔"},
                ],
            },
            {
                "date": "2026-10-02",
                "label": "第2天 · 灵隐返程",
                "items": [
                    {
                        "title": "灵隐寺祈福",
                        "kind": "attraction",
                        "time_slot": "13:30-16:00",
                        "duration_min": 150,
                    },
                    {
                        "title": "龙井村午茶",
                        "kind": "attraction",
                        "time_slot": "14:30-16:00",
                        "duration_min": 90,
                    },
                    {
                        "title": "G7320杭州东→上海虹桥",
                        "kind": "rail",
                        "time_slot": "16:30-17:35",
                        "fixed_time": True,
                        "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_2"},
                    },
                ],
            },
        ],
        "transport": [
            {
                "mode": "rail",
                "day_index": 0,
                "from_name": "上海虹桥",
                "to_name": "杭州东",
                "departure_window": "08:00-09:05",
                "summary": "G7301（08:00-09:05）",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_1"},
            },
            {
                "mode": "rail",
                "day_index": 1,
                "from_name": "杭州东",
                "to_name": "上海虹桥",
                "departure_window": "16:30-17:35",
                "summary": "G7320（16:30-17:35）",
                "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "rail_2"},
            },
        ],
    }


def test_parse_clock_minutes_variants():
    assert parse_clock_minutes("14:30") == 14 * 60 + 30
    assert parse_clock_minutes("现在下午2点半") == 14 * 60 + 30
    assert parse_clock_minutes("晚上7点") == 19 * 60
    assert parse_clock_minutes("上午10点15分") == 10 * 60 + 15
    assert parse_clock_minutes("") is None


def test_replan_day_from_now_preserves_past_and_locks_and_compresses_future():
    itin = _sample_itinerary()
    result = replan_day_from_now(
        itin,
        day_index=0,
        current_time="14:30",
        reason="下雨耽误",
    )
    assert result["changed"] is True
    day0_items = result["itinerary"]["days"][0]["items"]

    # Past morning items & evening hotel remain untouched
    assert day0_items[0]["time_slot"] == "08:00-09:05"
    assert day0_items[1]["time_slot"] == "09:30-11:30"
    assert day0_items[2]["time_slot"] == "11:45-12:45"
    stay = next(it for it in day0_items if it["kind"] == "stay")
    assert stay["time_slot"] == "19:30-20:30"

    # Remaining sights start >= 14:30 and do not collide with 19:30 hotel window (<= 19:15)
    upcoming_sights = [
        it for it in day0_items if it["title"] in {"西湖游船与苏堤", "雷峰塔登高"}
    ]
    assert len(upcoming_sights) == 2
    assert upcoming_sights[0]["time_slot"].startswith("14:30-")
    end_hour, end_min = map(int, upcoming_sights[-1]["time_slot"].split("-")[1].split(":"))
    assert end_hour * 60 + end_min <= 19 * 60 + 15


def test_replan_day_from_now_respects_skip_and_rail_cutoff():
    itin = _sample_itinerary()
    result = replan_day_from_now(
        itin,
        day_index=1,
        current_time="14:00",
        skip_titles=["龙井村午茶"],
        reason="堵车晚点",
    )
    day1_items = result["itinerary"]["days"][1]["items"]
    titles = [it["title"] for it in day1_items]
    assert "龙井村午茶" not in titles
    assert "龙井村午茶" in result["dropped"]
    assert "G7320杭州东→上海虹桥" in titles

    rail_item = next(it for it in day1_items if it["kind"] == "rail")
    assert rail_item["time_slot"] == "16:30-17:35"

    lingyin = next(it for it in day1_items if it["title"] == "灵隐寺祈福")
    start_s, end_s = lingyin["time_slot"].split("-")
    eh, em = map(int, end_s.split(":"))
    # Must finish at least 45 mins before 16:30 train departure (<= 15:45)
    assert start_s == "14:00"
    assert eh * 60 + em <= 15 * 60 + 45


def test_partial_patch_chat_replan_from_now():
    itin = _sample_itinerary()
    op = parse_itinerary_micro_patch_ops("现在14:30，第1天从现在开始重排，跳过雷峰塔", itin)
    assert op is not None
    assert op["op"] == "replan_from_now"
    assert op["day_index"] == 0
    assert op["current_time"] == "14:30"
    assert any("雷峰塔" in title for title in op["skip_titles"])

    patched = dict(itin)
    applied = _apply_micro_patch(patched, op)
    assert applied is True
    titles = [it["title"] for it in patched["days"][0]["items"]]
    assert "雷峰塔登高" not in titles

    pending, _ = infer_pending_sections("现在14:30，从现在开始应急重排第1天")
    assert "days" in pending


class _DummyGateway:
    async def __aexit__(self, *_args):
        return None


@pytest.mark.asyncio
async def test_web_replan_from_now_and_undo(tmp_path: Path):
    itin = _sample_itinerary()

    async def runner(query: str, *, trace, **_kwargs):
        trace.event("run_start", query=query)
        trace.event("run_end", status="submitted")
        return {"status": "submitted", "answer": "初版行程", "itinerary": deepcopy(itin)}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: (object(), _DummyGateway()),
        run_agent_fn=runner,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            created = (await client.post("/api/runs", json={"query": "杭州两日游", "session_id": "p2-replan-s1"})).json()
            run_id = created["run_id"]
            rec = app.state.run_manager.get(run_id)
            if rec.task:
                await rec.task

            resp = await client.post(
                f"/api/runs/{run_id}/replan-from-now",
                json={
                    "day_index": 0,
                    "current_time": "15:00",
                    "skip_titles": ["雷峰塔"],
                    "reason": "临时下雨",
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["now_clock"] == "15:00"
            assert "雷峰塔登高" in body["dropped"]
            day0_titles = [it["title"] for it in body["itinerary"]["days"][0]["items"]]
            assert "雷峰塔登高" not in day0_titles

            # Existing undo endpoint restores the snapshot saved by replan_from_now
            undo_resp = await client.post(f"/api/runs/{run_id}/undo")
            assert undo_resp.status_code == 200
            restored_titles = [it["title"] for it in undo_resp.json()["itinerary"]["days"][0]["items"]]
            assert "雷峰塔登高" in restored_titles
    finally:
        await app.state.run_manager.shutdown()
