"""Tests for P1 group workbench features (proximity badges, paste parsers, group mediation)."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from agent.integrations.registry import UnifiedRegistry
from agent.itinerary.locks import parse_booking_lock_text
from agent.itinerary.partial_patch import try_partial_itinerary_patch
from agent.llm.base import LLMResponse
from agent.planning.mediation import mediate_group_preferences
from agent.runtime.tool_cards import (
    _haversine_m,
    annotate_tool_card_proximity,
    build_tool_result_card,
    compute_item_route_proximity,
)
from agent.web.app import create_app
from agent.web.paste_parser import (
    parse_booking_image_payload,
    parse_rednote_share_text,
)
from agent.web.security import APISecurityMiddleware


def _sample_suzhou_itinerary() -> dict[str, Any]:
    return {
        "title": "苏州2日游",
        "request_summary": {
            "origin": "上海",
            "destination": "苏州",
            "days": 2,
            "start_date": "2026-11-21",
            "end_date": "2026-11-22",
            "travelers": 2,
            "budget_cny": 2000.0,
        },
        "days": [
            {
                "date": "2026-11-21",
                "title": "第1天 园林",
                "summary": "拙政园与平江路",
                "items": [
                    {
                        "time_slot": "09:00-11:30",
                        "kind": "attraction",
                        "title": "拙政园",
                        "duration_min": 150,
                        "geo": {"lat": 31.3239, "lng": 120.6295},
                        "place_ids": ["P_ZZY"],
                        "tips": "游览。",
                        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g1"},
                    }
                ],
            }
        ],
        "map_places": [
            {"id": "P_ZZY", "name": "拙政园", "geo": {"lat": 31.3239, "lng": 120.6295}},
            {"id": "P_PJL", "name": "平江路", "geo": {"lat": 31.3189, "lng": 120.6311}},
            {"id": "P_JJH", "name": "金鸡湖", "geo": {"lat": 31.3125, "lng": 120.6960}},
        ],
        "transport": [],
        "budget_estimate": {"total_cny": 800.0, "total_min_cny": 700.0, "total_max_cny": 900.0, "breakdown": []},
        "lodging_strategy": "住观前街周边。",
        "unconfirmed": [],
        "answer": "",
    }


def test_p1_4_proximity_scoring_and_tool_card_annotation():
    itin = _sample_suzhou_itinerary()
    assert 400 <= _haversine_m(31.3239, 120.6295, 31.3189, 120.6311) <= 750

    on_route = compute_item_route_proximity(
        "平江路「哑巴生煎」午饭推荐",
        itin,
        known_geos={"哑巴生煎": (31.3210, 120.6302)},
    )
    assert on_route is not None
    assert on_route["tier"] == "on_route"
    assert "顺路" in on_route["label"] and "Day 1 拙政园" in on_route["label"]

    nearby = compute_item_route_proximity(
        "南园茶馆",
        itin,
        item_geo={"lat": 31.3075, "lng": 120.6285},
    )
    assert nearby is not None and nearby["tier"] == "nearby" and "较近" in nearby["label"]

    detour = compute_item_route_proximity(
        "「金鸡湖夜景」打卡",
        itin,
    )
    assert detour is not None and detour["tier"] == "detour" and "偏离主线" in detour["label"]

    card = build_tool_result_card(
        "rednote__search_notes",
        {"keywords": "苏州美食"},
        {
            "ok": True,
            "data": [
                {"title": "哑巴生煎打卡", "desc": "就在平江路附近"},
                {"title": "金鸡湖夜市推荐", "desc": "去金鸡湖散步"},
            ],
        },
    )
    assert card is not None
    annotate_tool_card_proximity(card, itin, known_geos={"哑巴生煎": (31.3210, 120.6302)})
    assert card["items"][0]["proximity"]["tier"] == "on_route"
    assert card["items"][1]["proximity"]["tier"] == "detour"


def test_p1_5_rednote_share_parser_and_flight_booking_lock():
    itin = _sample_suzhou_itinerary()
    share_text = (
        "68 一只旅行猫发布了一篇小红书笔记，快来看吧！😆 http://xhslink.com/a/xyz123 "
        "复制本条信息，打开【小红书】App查看精彩内容！\n"
        "【苏州两日逛吃清单】\n"
        "1. 「哑巴生煎」：苏式生煎老店 #苏州美食\n"
        "2. 逛「拙政园」避开高峰，旁边的「平江路」喝茶"
    )
    parsed = parse_rednote_share_text(
        share_text,
        destination="苏州",
        itinerary=itin,
        known_geos={"哑巴生煎": (31.3210, 120.6302)},
    )
    assert parsed["share_url"] == "http://xhslink.com/a/xyz123"
    assert parsed["note_title"] == "苏州两日逛吃清单"
    names = [p["name"] for p in parsed["places"]]
    assert "哑巴生煎" in names and "拙政园" in names and "平江路" in names
    yaba = next(p for p in parsed["places"] if p["name"] == "哑巴生煎")
    assert yaba["category"] == "food"
    assert yaba["proximity"]["tier"] == "on_route"

    flight_lock = parse_booking_lock_text("已购2026年11月21日 MU5101 航班 上海虹桥机场T2→成都双流机场 08:30-11:45 经济舱")
    assert flight_lock is not None
    assert flight_lock["kind"] == "flight"
    assert flight_lock["flight_no"] == "MU5101"
    assert flight_lock["start_time"] == "08:30" and flight_lock["arrive_time"] == "11:45"

    prev = _sample_suzhou_itinerary()
    prev["days"].append({"date": "2026-11-22", "title": "第2天", "summary": "返程", "items": []})
    prev["transport"] = [
        {
            "mode": "rail",
            "day_index": 0,
            "from_name": "上海虹桥站",
            "to_name": "苏州站",
            "departure_window": "08:00-08:30",
            "status": "verified",
            "summary": "G7002",
            "source": {"kind": "inference"},
        }
    ]
    q = "2026-11-21至2026-11-22，从上海去苏州玩2天，2名成人\n本次补充：锁定已订 MU5101 航班 上海虹桥机场→苏州机场 08:30-11:45 经济舱"
    patched = try_partial_itinerary_patch(q, prev, [])
    assert patched is not None
    assert patched["transport"][0]["mode"] == "flight"
    assert "MU5101" in patched["transport"][0]["summary"]


@pytest.mark.asyncio
async def test_p1_5_booking_image_vision_and_non_vision_graceful_fallback():
    tiny_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfakepngpayload").decode("ascii")
    data_url = f"data:image/png;base64,{tiny_png}"

    class FakeVisionProvider:
        name = "openai_compat"

        async def complete(self, messages, **_kwargs):
            return LLMResponse(
                message={
                    "role": "assistant",
                    "content": json.dumps({
                        "kind": "rail",
                        "train_code": "G7012",
                        "from_station": "上海虹桥站",
                        "to_station": "苏州站",
                        "start_time": "08:10",
                        "arrive_time": "08:38",
                        "travel_date": "2026-11-21",
                        "seat": "二等座",
                        "raw_text": "2026-11-21 G7012 上海虹桥站→苏州站 08:10-08:38 二等座",
                    }, ensure_ascii=False),
                }
            )

    res_ok = await parse_booking_image_payload(data_url, llm_provider=FakeVisionProvider(), model="vision-model")
    assert res_ok["needs_manual_text"] is False
    assert res_ok["booking"]["train_code"] == "G7012"
    assert "G7012次" in res_ok["lock_text"]

    # Non-vision / unconfigured router must fall back cleanly instead of erroring.
    res_fb = await parse_booking_image_payload(data_url, llm_provider=None, router=None)
    assert res_fb["needs_manual_text"] is True
    assert res_fb["booking"] is None

    with pytest.raises(ValueError):
        await parse_booking_image_payload("data:text/plain;base64,aGVsbG8=")


def test_p1_6_mediate_group_preferences_shared_and_split_schedule():
    res = mediate_group_preferences(
        text="带老人少走路，孩子想去动物园和游乐园，同伴晚上想逛夜市吃夜宵",
        destination="苏州",
        days=2,
    )
    assert res is not None
    assert len(res["members"]) >= 3
    assert any("全员同行" in blk["title"] for blk in res["shared_blocks"])
    assert len(res["split_blocks"]) >= 2
    assert res["tool_card"]["card_type"] == "mediation"
    assert res["tool_card"]["persona"] == "同行协调"
    assert "全员同行段" in res["planning_prompt"]


@pytest.mark.asyncio
async def test_p1_web_endpoints_and_body_size_middleware(tmp_path: Path):
    # Middleware preserves 65KB limit on ordinary endpoints while allowing 2MB on /api/parse-paste.
    async def echo(request):
        return JSONResponse({"len": len(await request.body())})

    sec_app = Starlette(
        routes=[
            Route("/api/runs", echo, methods=["POST"]),
            Route("/api/parse-paste", echo, methods=["POST"]),
        ],
        middleware=[Middleware(APISecurityMiddleware, path_body_limits={"/api/parse-paste": 2_097_152})],
    )
    payload_100kb = b"x" * 100_000
    async with httpx.AsyncClient(transport=httpx.ASGITransport(sec_app), base_url="http://127.0.0.1") as sec_client:
        assert (await sec_client.post("/api/runs", content=payload_100kb)).status_code == 413
        assert (await sec_client.post("/api/parse-paste", content=payload_100kb)).status_code == 200

    # Full app endpoint tests
    async def fake_agent(query: str, **_kwargs):
        return {"answer": f"ok:{query}", "itinerary": _sample_suzhou_itinerary()}

    app = create_app(
        trace_dir=tmp_path / "runs",
        registry_factory=lambda: UnifiedRegistry([]),
        run_agent_fn=fake_agent,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://127.0.0.1") as client:
        # Mediate group
        med_resp = await client.post(
            "/api/mediate-group",
            json={
                "members": [
                    {"role": "老人", "preferences": "少走路需要午休"},
                    {"role": "同伴", "preferences": "想去夜市吃夜宵"},
                ],
                "destination": "杭州",
                "days": 2,
            },
        )
        assert med_resp.status_code == 200
        med_data = med_resp.json()
        assert med_data["ok"] is True and med_data["mediation"]["tool_card"]["card_type"] == "mediation"

        # Parse paste (Rednote share & booking lock)
        paste_resp = await client.post(
            "/api/parse-paste",
            json={
                "mode": "rednote_share",
                "text": "http://xhslink.com/a/demo 【杭州必吃】\n推荐「知味观」和「河坊街」",
                "destination": "杭州",
            },
        )
        assert paste_resp.status_code == 200
        assert any(p["name"] == "知味观" for p in paste_resp.json()["places"])

        book_resp = await client.post(
            "/api/parse-paste",
            json={
                "mode": "booking_text",
                "text": "2026年11月21日 G1221次 上海虹桥08:00开-杭州东08:48到 二等座",
            },
        )
        assert book_resp.status_code == 200
        assert book_resp.json()["booking"]["train_code"] == "G1221"

        # Invalid image rejected cleanly with 400
        bad_img = await client.post(
            "/api/parse-paste",
            json={"mode": "booking_image", "image_data_url": "not-an-image"},
        )
        assert bad_img.status_code == 400

        create_resp = await client.post(
            "/api/runs",
            json={"query": "苏州2天游，老人少走路，同伴晚上想去金鸡湖夜游吃夜宵"},
        )
        assert create_resp.status_code == 202
        run_id = create_resp.json()["run_id"]
        rec = app.state.run_manager.records[run_id]
        for _ in range(50):
            if rec.status in {"submitted", "failed", "timeout"} and rec.itinerary_path is not None and rec.itinerary_path.exists():
                break
            await asyncio.sleep(0.02)
        run_payload = (await client.get(f"/api/runs/{run_id}")).json()
        assert any(
            ev.get("event") == "tool_result" and ev.get("name") == "local__mediate_group"
            for ev in (run_payload.get("events") or [])
        )

        prox_resp = await client.post(
            f"/api/runs/{run_id}/card-proximity",
            json={
                "items": [
                    {"id": "n1", "title": "平江路老店", "subtitle": "步行可达"},
                    {"id": "n2", "title": "金鸡湖夜市", "subtitle": "夜景打卡"},
                ]
            },
        )
        assert prox_resp.status_code == 200
        proximities = prox_resp.json()["proximities"]
        assert proximities["n1"]["tier"] == "on_route"
        assert proximities["n2"]["tier"] == "detour"
