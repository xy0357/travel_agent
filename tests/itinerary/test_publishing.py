"""Related domain regressions with shared imports and explicit fixtures."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import date, datetime

import pytest
import yaml

from agent.config import PROJECT_ROOT
from agent.integrations.content import note_identity_from_url
from agent.itinerary.attractions import matching_rules, rule_conflicts
from agent.itinerary.exports import format_itinerary_ics, format_itinerary_markdown
from agent.itinerary.inspiration import collect_bound_inspiration_refs


def trip(name="故宫", city="北京", day="2026-10-19", slot="09:00-11:00"):
    return {"request_summary": {"destination": city}, "days": [{"date": day, "items": [{"title": name, "time_slot": slot}]}]}


def test_registry_covers_ten_unique_places_with_dated_official_sources():
    rules = yaml.safe_load((PROJECT_ROOT / "config/attraction_rules.yaml").read_text(encoding="utf-8"))
    assert len({r["name"] for r in rules["rules"]}) >= 22
    assert len({r["id"] for r in rules["rules"]}) == len(rules["rules"])
    assert all(r["source_url"].startswith("https://") and r["reservation"] and r["evidence"] for r in rules["rules"])


def test_expanded_museum_rules_catch_monday_closures():
    for name, city in (("苏州博物馆本馆", "苏州"), ("南京博物院", "南京"), ("湖北省博物馆", "武汉")):
        rules_mon, errors_mon = rule_conflicts(trip(name, city=city, day="2026-10-19", slot="10:00-12:00"), today=date(2026, 10, 15))
        assert rules_mon and errors_mon and errors_mon[0]["code"] == "official_rule_conflict"
        _, errors_tue = rule_conflicts(trip(name, city=city, day="2026-10-20", slot="10:00-12:00"), today=date(2026, 10, 15))
        assert not errors_tue


def test_monday_closure_and_last_entry_reject_schedule_with_source():
    _, errors = rule_conflicts(trip(), today=date(2026, 10, 15))
    assert errors and errors[0]["code"] == "official_rule_conflict"
    assert errors[0]["source_url"].startswith("https://www.dpm.org.cn/")
    _, errors = rule_conflicts(trip(day="2026-10-20", slot="16:10-16:50"), today=date(2026, 10, 15))
    assert errors


def test_unknown_expired_and_wrong_city_rules_cannot_certify_opening():
    assert not matching_rules(trip(city="杭州"), today=date(2026, 10, 15))
    rows, errors = rule_conflicts(trip(day="2027-01-04"), today=date(2026, 10, 15))
    assert rows and rows[0]["status"] == "needs_review" and not errors
    rows, errors = rule_conflicts(trip(), today=date(2026, 11, 30))
    assert rows[0]["status"] == "needs_review" and not errors


def test_winter_hours_and_branch_rules_are_not_confused():
    rows, _ = rule_conflicts(trip(day="2026-11-03"), today=date(2026, 10, 15))
    assert rows[0]["closing"] == "16:30"
    rows = matching_rules(trip("陕西历史博物馆秦汉馆", "西安"), today=date(2026, 10, 15))
    assert [r["id"] for r in rows] == ["shaanxi-qinhan"]
    assert "免预约" in rows[0]["reservation"]


def test_temporary_closure_is_scoped_to_area():
    _, errors = rule_conflicts(trip("延禧宫", day="2026-10-20"), today=date(2026, 10, 15))
    assert errors
    _, errors = rule_conflicts(trip("故宫", day="2026-10-20"), today=date(2026, 10, 15))
    assert not errors


def test_outside_walk_and_nearby_meals_do_not_require_museum_entry():
    assert not matching_rules(trip("故宫周边散步"), today=date(2026, 10, 15))
    raw = trip("故宫餐厅午餐")
    raw["days"][0]["items"][0]["kind"] = "meal"
    assert not matching_rules(raw, today=date(2026, 10, 15))
    raw["days"][0]["items"][0].update(kind="activity", title="故宫参观")
    assert matching_rules(raw, today=date(2026, 10, 15))


def _run():
    return {"run_id": "run-abc", "status": "finished"}


def _itinerary(*, start_date="2026-11-01", day_date="2026-11-01", slot="09:00-10:30"):
    return {
        "answer": "已完成计划；原始说明保留。",
        "request_summary": {
            "origin": "深圳市", "destination": "西安", "start_date": start_date,
            "end_date": "2026-11-02" if start_date else None, "travelers": 2,
        },
        "days": [{"date": day_date, "items": [{
            "time_slot": slot, "title": "兵马俑, 含\n换行", "kind": "attraction",
            "duration_min": 90, "tips": "提前预约;带水",
            "source": {"kind": "tool", "tool": "official_ticket", "retrieved_at": "2026-10-14T10:00:00+08:00", "evidence_id": "ev-1", "note": "官方票务"},
        }]}],
        "transport": [{"from_name": "机场", "to_name": "酒店", "mode": "公交", "duration_min": 50, "distance_km": 31.2, "summary": "换乘一次", "source": {"kind": "tool", "tool": "amap", "retrieved_at": "2026-10-14T10:00:00+08:00"}, "route_steps": [{"mode": "bus", "from_name": "机场", "to_name": "酒店", "fare_cny": None, "instruction": "票价现场核验", "source": {"kind": "tool", "tool": "amap", "evidence_id": "route-1"}}]}],
        "budget_estimate": {"total_cny": 1800, "breakdown": [{"item": "交通", "amount_cny": 800}]},
        "travel_quotes": [
            {"category": "hotel", "status": "range", "currency": "CNY", "minimum": 250, "maximum": 420, "unit": "room_night", "quantity": 2, "fetched_at": "2026-10-14T10:00:00+08:00", "provider_id": "hotel-ref", "evidence_id": "hotel-ev", "tax_included": False, "note": "参考价"},
            {"category": "flight", "status": "unknown", "currency": "CNY", "fetched_at": "2026-10-14T10:00:00+08:00", "provider_id": "flight-provider", "note": "无可用报价"},
        ],
        "unconfirmed": ["回程车次待确认"],
    }


def test_markdown_preserves_answer_sources_quote_status_and_unknown_fares():
    output = format_itinerary_markdown(_run(), _itinerary(), exported_at="2026-10-14T12:00:00+08:00")
    assert "已完成计划；原始说明保留。" in output
    assert r"official\_ticket" in output and "ev-1" in output
    assert r"CNY 250–420/room\_night × 2（区间参考）" in output
    assert "价格待确认（未提供报价）" in output
    assert "费用待确认" in output
    assert "回程车次待确认" in output
    assert r"查询时间：2026-10-14T10:00:00\+08:00" in output


def test_ics_uses_asia_shanghai_as_utc_and_stable_uids():
    args = (_run(), _itinerary())
    now = datetime.fromisoformat("2026-10-14T12:00:00+08:00")
    first = format_itinerary_ics(*args, exported_at=now)
    second = format_itinerary_ics(*args, exported_at=now)
    assert first.content == second.content
    assert first.event_count == 1
    assert "DTSTART;TZID=Asia/Shanghai:20261101T090000" in first.content
    assert "DTEND;TZID=Asia/Shanghai:20261101T103000" in first.content
    assert first.content.count("UID:") == 1
    unfolded = first.content.replace("\r\n ", "")
    assert r"SUMMARY:兵马俑\, 含\n换行" in unfolded
    assert r"提前预约\;带水" in unfolded
    assert "\r\n" in first.content


def test_ics_without_actual_date_has_notice_and_no_dated_events():
    itinerary = _itinerary(start_date=None, day_date="第 1 天（日期待确认）")
    exported = format_itinerary_ics(_run(), itinerary)
    assert exported.event_count == 0
    assert "BEGIN:VEVENT" not in exported.content
    assert "DTSTART;TZID=Asia/Shanghai:" not in exported.content
    assert "未生成" in exported.content and "日历事件" in exported.content
    assert exported.warnings


def test_ics_does_not_create_event_without_explicit_time_slot():
    exported = format_itinerary_ics(_run(), _itinerary(slot="上午游览"))
    assert exported.event_count == 0
    assert "BEGIN:VEVENT" not in exported.content
    assert "缺少明确开始和结束时间" in exported.warnings[0]


def test_ics_folds_utf8_lines_at_75_octets():
    itinerary = _itinerary()
    itinerary["days"][0]["items"][0]["title"] = "西安" * 50
    content = format_itinerary_ics(_run(), itinerary).content
    for line in content.split("\r\n"):
        if line:
            assert len(line.encode("utf-8")) <= 75


def test_calendar_location_navigation_and_reminder_use_actual_place_not_city():
    raw = _itinerary()
    item = raw["days"][0]["items"][0]
    item["place_ids"] = ["p"]
    raw["map_places"] = [{"id": "p", "name": "兵马俑博物馆入口", "coordinate_system": "GCJ-02", "geo": {"lng": 109.28, "lat": 34.38}}]
    exported = format_itinerary_ics(_run(), raw).content.replace("\r\n ", "")
    assert "LOCATION:兵马俑博物馆入口" in exported
    assert "URL:https://uri.amap.com/marker?" in exported
    assert "TRIGGER:-PT15M" in exported
    assert "GEO:" not in exported
    raw["map_places"][0]["coordinate_system"] = "WGS84"
    exported = format_itinerary_ics(_run(), raw).content.replace("\r\n ", "")
    assert "GEO:34.38;109.28" in exported
    assert "URL:https://uri.amap.com/search?" in exported
    markdown = format_itinerary_markdown(_run(), raw)
    assert "在高德中查看地点" in markdown and "在高德中查询本段交通" in markdown


def test_export_redacts_credential_shaped_text():
    itinerary = _itinerary()
    itinerary["answer"] = "api_key=top-secret-value"  # public-scan: synthetic-fixture
    itinerary["days"][0]["items"][0]["tips"] = "Bearer abc.def.ghi"
    markdown = format_itinerary_markdown(_run(), itinerary)
    calendar = format_itinerary_ics(_run(), itinerary).content
    assert "top-secret-value" not in markdown
    assert "abc.def.ghi" not in markdown
    assert "top-secret-value" not in calendar
    assert "abc.def.ghi" not in calendar


SEARCH_URL = "https://www.xiaohongshu.com/explore/offline-note?token=must-not-leak&from=search"  # public-scan: synthetic-fixture
DETAIL_URL = "https://www.xiaohongshu.com/explore/offline-note?token=another-secret&from=detail"  # public-scan: synthetic-fixture
CANONICAL_URL = "https://www.xiaohongshu.com/explore/offline-note"


def _message_set(
    *,
    search_url: str = SEARCH_URL,
    request_url: str = SEARCH_URL,
    response_url: str | None = DETAIL_URL,
    card_note_id: str | None = None,
    response_note_id: str | None = None,
    body: str = "离线正文夹具。",
    search_ok: bool = True,
    detail_ok: bool = True,
    extra_cards: list[dict] | None = None,
) -> list[dict]:
    card = {
        "item_id": "ev-local-synthetic-id",
        "title": "离线攻略标题",
        "url": search_url,
    }
    if card_note_id is not None:
        card["note_id"] = card_note_id
    cards = [card, *(extra_cards or [])]
    detail_data = {"title": "离线正文标题", "content": body}
    if response_url is not None:
        detail_data["url"] = response_url
    if response_note_id is not None:
        detail_data["note_id"] = response_note_id
    return [
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "search-call",
                    "type": "function",
                    "function": {
                        "name": "rednote__search_notes",
                        "arguments": json.dumps({"keywords": "离线样例"}),
                    },
                },
                {
                    "id": "detail-call",
                    "type": "function",
                    "function": {
                        "name": "rednote__get_note_content",
                        "arguments": json.dumps({"url": request_url}),
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "search-call",
            "content": json.dumps(
                {
                    "ok": search_ok,
                    "tool": "rednote__search_notes",
                    "data": cards,
                },
                ensure_ascii=False,
            ),
        },
        {
            "role": "tool",
            "tool_call_id": "detail-call",
            "content": json.dumps(
                {
                    "ok": detail_ok,
                    "tool": "rednote__get_note_content",
                    "data": detail_data,
                    "meta": {"body_available": bool(body.strip())},
                },
                ensure_ascii=False,
            ),
        },
    ]


def test_reference_uses_opaque_url_identity_without_promoting_synthetic_item_id():
    references = collect_bound_inspiration_refs(_message_set())

    assert len(references) == 1
    reference = references[0]
    assert reference["note_id"] is None
    assert reference["identity"] == reference["note_identity"]
    assert reference["identity"].startswith("url-sha256:")
    assert reference["note_identity"] == note_identity_from_url(CANONICAL_URL)
    assert reference["url"] == CANONICAL_URL
    assert reference["label"] == "攻略灵感，仅供参考"
    assert "item_id" not in reference
    assert "ev-local-synthetic-id" not in json.dumps(reference, ensure_ascii=False)
    assert "must-not-leak" not in json.dumps(reference, ensure_ascii=False)
    assert "离线正文夹具" not in json.dumps(reference, ensure_ascii=False)


def test_matching_real_note_id_is_preserved_without_replacing_url_identity():
    references = collect_bound_inspiration_refs(
        _message_set(card_note_id="real-note-17", response_note_id="real-note-17")
    )

    assert len(references) == 1
    assert references[0]["note_id"] == "real-note-17"
    assert references[0]["identity"] == "note:real-note-17"
    assert references[0]["note_identity"] == note_identity_from_url(CANONICAL_URL)


@pytest.mark.parametrize(
    "changes",
    [
        {"response_url": "https://www.xiaohongshu.com/explore/other-note"},
        {"card_note_id": "note-a", "response_note_id": "note-b"},
        {"body": "   "},
        {"detail_ok": False},
        {"search_ok": False},
        {"request_url": "https://www.xiaohongshu.com/explore/unrelated"},
    ],
)
def test_unmatched_or_unsuccessful_evidence_never_becomes_a_reference(changes):
    assert collect_bound_inspiration_refs(_message_set(**changes)) == []


def test_duplicate_search_cards_are_ambiguous_and_rejected():
    duplicate = {
        "item_id": "ev-another-local-id",
        "title": "重复离线卡片",
        "url": SEARCH_URL,
    }

    assert collect_bound_inspiration_refs(_message_set(extra_cards=[duplicate])) == []


def test_same_note_from_distinct_queries_keeps_original_detail_reference():
    messages = _message_set()
    second_call = deepcopy(messages[0]["tool_calls"][0])
    second_call["id"] = "search-call-2"
    messages[0]["tool_calls"].append(second_call)
    second_result = deepcopy(messages[1])
    second_result["tool_call_id"] = "search-call-2"
    messages.append(second_result)
    assert collect_bound_inspiration_refs(messages) == collect_bound_inspiration_refs(_message_set())


def test_strategy_wrapped_card_list_still_binds_real_note_reference():
    messages = _message_set()
    envelope = json.loads(messages[1]["content"])
    envelope["data"] = {"search_results": envelope["data"], "strategy_notes": {"notes": []}}
    messages[1]["content"] = json.dumps(envelope)
    assert collect_bound_inspiration_refs(messages) == collect_bound_inspiration_refs(_message_set())


def test_duplicate_calls_or_results_are_not_treated_as_unique_evidence():
    messages = _message_set()
    duplicate_call = deepcopy(messages[0]["tool_calls"][1])
    duplicate_call["id"] = "detail-call"
    messages[0]["tool_calls"].append(duplicate_call)
    assert collect_bound_inspiration_refs(messages) == []

    messages = _message_set()
    messages.append(deepcopy(messages[2]))
    assert collect_bound_inspiration_refs(messages) == []

    messages = _message_set()
    messages[2]["role"] = "assistant"
    assert collect_bound_inspiration_refs(messages) == []

    messages = _message_set()
    messages[2]["tool_call_id"] = "unmatched-call"
    assert collect_bound_inspiration_refs(messages) == []


def test_repeated_valid_reads_are_deduplicated_by_real_note_identity():
    messages = _message_set(card_note_id="real-note-17", response_note_id="real-note-17")
    assistant = messages[0]
    detail_call = deepcopy(assistant["tool_calls"][1])
    detail_call["id"] = "detail-call-2"
    assistant["tool_calls"].append(detail_call)
    second_result = deepcopy(messages[2])
    second_result["tool_call_id"] = "detail-call-2"
    messages.append(second_result)

    references = collect_bound_inspiration_refs(messages)

    assert len(references) == 1
    assert references[0]["identity"] == "note:real-note-17"


def test_response_note_id_can_be_used_when_search_card_has_only_url_identity():
    references = collect_bound_inspiration_refs(
        _message_set(response_note_id="real-note-from-detail")
    )

    assert len(references) == 1
    assert references[0]["note_id"] == "real-note-from-detail"
    assert references[0]["identity"] == "note:real-note-from-detail"


def test_unique_successful_request_can_bind_body_when_response_omits_identity():
    references = collect_bound_inspiration_refs(_message_set(response_url=None))

    assert len(references) == 1
    assert references[0]["note_identity"] == note_identity_from_url(CANONICAL_URL)


def test_note_id_conflicting_with_semantic_url_is_rejected():
    note_id = "0123456789abcdef01234567"
    other_id = "1123456789abcdef01234567"
    url = f"https://www.xiaohongshu.com/explore/{note_id}"
    assert collect_bound_inspiration_refs(
        _message_set(search_url=url, request_url=url, response_url=url, card_note_id=other_id)
    ) == []
    assert collect_bound_inspiration_refs(
        _message_set(search_url=url, request_url=url, response_url=url, response_note_id=other_id)
    ) == []


def test_detail_note_id_matches_semantic_card_url_without_response_url():
    note_id = "0123456789abcdef01234567"
    url = f"https://www.xiaohongshu.com/explore/{note_id}"
    references = collect_bound_inspiration_refs(
        _message_set(search_url=url, request_url=url, response_url=None, response_note_id=note_id)
    )
    assert len(references) == 1
    assert references[0]["note_identity"] == f"note:{note_id}"


@pytest.mark.parametrize("path", ["explore", "discovery/item"])
def test_semantic_url_backfills_note_id_and_unique_detail_evidence(path):
    note_id = "0123456789abcdef01234567"
    url = f"https://www.xiaohongshu.com/{path}/{note_id}"
    messages = _message_set(
        search_url=f"{url}?signature=private",
        request_url=f"{url}?signature=private",
        response_url=url,
    )

    references = collect_bound_inspiration_refs(messages)

    assert len(references) == 1
    assert references[0]["note_id"] == note_id
    assert references[0]["identity"] == references[0]["note_identity"] == f"note:{note_id}"
    assert references[0]["evidence_id"] == "detail-call"
    assert "signature" not in json.dumps(references)


def test_matching_request_note_id_can_bind_body_without_response_identity():
    messages = _message_set(
        card_note_id="real-note-17", request_url="", response_url=None
    )
    messages[0]["tool_calls"][1]["function"]["arguments"] = json.dumps(
        {"note_id": "real-note-17"}
    )

    references = collect_bound_inspiration_refs(messages)

    assert len(references) == 1
    assert references[0]["note_id"] == "real-note-17"


@pytest.mark.asyncio
async def test_finalization_replaces_model_supplied_refs_and_keeps_activity_inference(
    sample_itinerary,
):
    from agent.itinerary.pipeline import finalize_output
    from agent.tools_local.control import ITINERARY_SCHEMA, submit_answer

    assert "inspiration_refs" not in ITINERARY_SCHEMA["properties"]
    sample_itinerary["inspiration_refs"] = [
        {
            "identity": "note:forged",
            "note_id": "forged",
            "note_identity": "url-sha256:forged",
            "title": "伪造引用",
            "url": "https://www.xiaohongshu.com/explore/forged",
            "label": "攻略灵感，仅供参考",
        }
    ]
    sample_itinerary["days"][0]["items"][0]["source"] = {
        "kind": "tool",
        "tool": "rednote__get_note_content",
        "evidence_id": "untrusted-call-id",
    }

    accepted = await submit_answer(**sample_itinerary)
    assert accepted["accepted"] is True
    accepted_item_source = accepted["itinerary"]["days"][0]["items"][0]["source"]
    assert accepted_item_source["kind"] == "inference"
    assert accepted_item_source["tool"] is None
    assert accepted_item_source["evidence_id"] is None
    assert accepted["itinerary"]["inspiration_refs"] == []

    finalizer_input = deepcopy(accepted["itinerary"])
    finalizer_input["inspiration_refs"] = deepcopy(sample_itinerary["inspiration_refs"])
    finalized, _issues = finalize_output(finalizer_input, _message_set())

    assert len(finalized["inspiration_refs"]) == 1
    assert finalized["inspiration_refs"][0]["identity"].startswith("url-sha256:")
    assert finalized["inspiration_refs"][0]["evidence_id"] == "detail-call"
    assert finalized["inspiration_refs"][0]["title"] == "离线攻略标题"
    assert all(reference["title"] != "伪造引用" for reference in finalized["inspiration_refs"])
    assert finalized["days"][0]["items"][0]["source"]["kind"] == "inference"


@pytest.mark.asyncio
async def test_html_export_is_self_contained_escaped_and_served_by_api(
    tmp_path, sample_itinerary
):
    import httpx

    from agent.itinerary.exports import format_itinerary_html
    from agent.runtime.service import RunService
    from agent.storage.db import RunDatabase
    from agent.web.app import RunRecord, create_app
    from agent.web.auth import Principal

    raw = deepcopy(sample_itinerary)
    raw["answer"] = '行程概览 <script>alert(1)</script> 联系 13800138000'
    raw["days"][0]["weather"] = {"text": "小雨", "temp_min": 12, "temp_max": 18, "source": {"kind": "tool"}}
    raw["days"][0]["items"][0]["title"] = '<img src=x onerror=alert(1)>西湖'
    raw["unconfirmed"] = ["<script>bad</script> 待确认"]

    rendered = format_itinerary_html({"run_id": "r1", "status": "submitted"}, raw)
    assert rendered.startswith("<!doctype html>")
    assert "<script" not in rendered.lower()
    assert "<link" not in rendered.lower()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "13800138000" not in rendered
    assert "https://uri.amap.com/" in rendered
    assert "注意降雨" in rendered

    app = create_app(trace_dir=tmp_path / "runs", memory_factory=lambda: None)
    record = RunRecord(
        "html-export-run",
        "杭州行程",
        "s-html",
        "local-user",
        status="submitted",
        itinerary=raw,
    )
    app.state.run_manager.records[record.run_id] = record
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            res = await client.get("/api/runs/html-export-run/export/html")
            assert res.status_code == 200
            assert "text/html" in res.headers["content-type"]
            assert ".html" in res.headers["content-disposition"]
            assert res.headers["x-content-type-options"] == "nosniff"
            assert "default-src 'none'" in res.headers["content-security-policy"]
            assert "<script" not in res.text.lower()
    finally:
        await app.state.run_manager.shutdown()

    class _StaticIdentity:
        def authenticate(self, request):
            user = request.headers.get("authorization", "").removeprefix("Bearer ").strip() or "user-a"
            return Principal(user)

    service = RunService(RunDatabase(tmp_path / "pub_html.db"))
    pub_app = create_app(
        trace_dir=tmp_path / "pub_html_runs",
        memory_factory=lambda: None,
        run_service=service,
        auth_mode="public",
        identity_provider=_StaticIdentity(),
    )
    try:
        ref = service.create("杭州 1天", session_id="pub-html", user_id="user-a")
        rec = pub_app.state.run_manager.get(ref.run_id, user_id="user-a")
        rec.itinerary = raw
        rec.status = "submitted"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=pub_app), base_url="http://test"
        ) as client:
            denied = await client.get(
                f"/api/runs/{ref.run_id}/export/html",
                headers={"Authorization": "Bearer test-user-b"},  # public-scan: synthetic-fixture
            )
            assert denied.status_code == 404
    finally:
        await pub_app.state.run_manager.shutdown()


def test_overseas_wgs84_export_links_and_ics_clock_handling():
    from datetime import UTC, timedelta, timezone
    from unittest.mock import patch

    from agent.itinerary.constraints import (
        DAILY_WEATHER_HORIZON_DAYS,
        _guard_distant_weather,
    )
    from agent.itinerary.exports import format_itinerary_html
    from agent.itinerary.locks import parse_booking_lock_text
    from agent.schemas import Itinerary

    overseas = {
        "answer": "东京两日参考行程。",
        "request_summary": {
            "origin": "上海",
            "destination": "东京",
            "start_date": "2026-11-01",
            "end_date": "2026-11-02",
            "travelers": 2,
        },
        "days": [
            {
                "date": "2026-11-01",
                "items": [
                    {
                        "time_slot": "09:00-11:00",
                        "title": "浅草寺",
                        "kind": "attraction",
                        "duration_min": 120,
                        "place_ids": ["sensoji"],
                        "source": {"kind": "tool", "tool": "osm__geocode", "evidence_id": "ev-osm-1"},
                    }
                ],
            }
        ],
        "transport": [
            {
                "from_name": "东京站",
                "to_name": "浅草寺",
                "from_place_id": "tokyo-station",
                "to_place_id": "sensoji",
                "mode": "driving",
                "duration_min": 20,
                "distance_km": 5.4,
                "summary": "市区乘车前往",
                "source": {"kind": "tool", "tool": "overseas"},
            }
        ],
        "map_places": [
            {"id": "tokyo-station", "name": "东京站", "coordinate_system": "WGS84", "geo": {"lng": 139.7671, "lat": 35.6812}},
            {"id": "sensoji", "name": "浅草寺", "coordinate_system": "WGS84", "geo": {"lng": 139.7966, "lat": 35.7148}},
        ],
        "budget_estimate": {"total_cny": 3000, "breakdown": []},
        "unconfirmed": [],
    }

    md = format_itinerary_markdown(_run(), overseas, exported_at="2026-10-14T12:00:00+08:00")
    assert "https://www.openstreetmap.org/?mlat=35.7148&mlon=139.7966#map=16/35.7148/139.7966" in md
    assert "https://www.openstreetmap.org/directions?" in md
    assert "uri.amap.com" not in md
    assert "在高德中" not in md

    html_doc = format_itinerary_html(_run(), overseas, exported_at="2026-10-14T12:00:00+08:00")
    assert "https://www.openstreetmap.org/?mlat=35.7148&amp;mlon=139.7966#map=16/35.7148/139.7966" in html_doc
    assert "https://www.openstreetmap.org/directions?" in html_doc
    assert "在地图中查看地点" in html_doc and "在地图中查看路线" in html_doc
    assert "在高德中" not in html_doc

    ics = format_itinerary_ics(_run(), overseas, exported_at=datetime(2026, 10, 14, 12, 0, 0))  # noqa: DTZ001
    unfolded = ics.content.replace("\r\n ", "")
    assert "DTSTAMP:20261014T040000Z" in unfolded
    assert "DTSTART:20261101T090000" in unfolded
    assert "DTEND:20261101T110000" in unfolded
    assert "TZID=Asia/Shanghai" not in unfolded
    assert "GEO:35.7148;139.7966" in unfolded
    assert "URL:https://www.openstreetmap.org/?mlat=35.7148&mlon=139.7966#map=16/35.7148/139.7966" in unfolded
    assert any("当地时间" in w for w in ics.warnings)

    # UTC+8 year rollover for Dec booking Jan in parse_booking_lock_text (flight & rail).
    dec_shanghai = datetime(2026, 12, 29, 20, 0, tzinfo=timezone(timedelta(hours=8)))
    flight = parse_booking_lock_text("已购1月5日 MU5101 航班 上海虹桥机场→北京首都机场 08:30-10:45", today=dec_shanghai.date())
    assert flight is not None and flight["travel_date"] == "2027-01-05"
    rail = parse_booking_lock_text("12306已购1月5日 G123次 上海虹桥站→杭州东站 09:00-09:48 二等座", today=dec_shanghai.date())
    assert rail is not None and rail["travel_date"] == "2027-01-05"
    same_year = parse_booking_lock_text("12306已购12月30日 G123次 上海虹桥站→杭州东站 09:00-09:48 二等座", today=dec_shanghai.date())
    assert same_year is not None and same_year["travel_date"] == "2026-12-30"

    # When UTC date is Dec 29 18:00 UTC (= Dec 30 02:00 Asia/Shanghai), cutoff uses UTC+8 date.
    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            base = datetime(2026, 12, 29, 18, 0, tzinfo=UTC)
            return base.astimezone(tz) if tz else base.replace(tzinfo=None)

    horizon_day = (date(2026, 12, 30) + timedelta(days=DAILY_WEATHER_HORIZON_DAYS)).isoformat()
    itin_obj = Itinerary.model_validate({
        "answer": "杭州行程",
        "request_summary": {"destination": "杭州", "start_date": horizon_day, "end_date": horizon_day},
        "days": [{"date": horizon_day, "weather": {"text": "晴", "temp_min": 5, "temp_max": 12, "source": {"kind": "tool"}}, "items": []}],
    })
    issues: list[str] = []
    with patch("agent.itinerary.constraints.datetime", _FixedDatetime):
        _guard_distant_weather(itin_obj, issues)
    assert itin_obj.days[0].weather is not None
    assert not issues


@pytest.mark.parametrize(
    ("city", "lat", "lng"),
    [("香港", 22.2459, 114.1794), ("澳门", 22.1987, 113.5439), ("台北", 25.0330, 121.5654), ("高雄", 22.6273, 120.3014)],
)
def test_hk_mo_tw_wgs84_navigation_preserves_osm_coordinates(city, lat, lng):
    from agent.maps.navigation import place_link, route_link

    raw = {
        "request_summary": {"destination": city},
        "map_places": [
            {"id": "a", "name": f"{city}景点A", "coordinate_system": "WGS84", "geo": {"lat": lat, "lng": lng}},
            {"id": "b", "name": f"{city}景点B", "coordinate_system": "WGS84", "geo": {"lat": lat + 0.01, "lng": lng + 0.01}},
        ],
    }
    p_url = place_link(raw, f"{city}景点A", ["a"])
    r_url = route_link(raw, {"from_name": f"{city}景点A", "from_place_id": "a", "to_name": f"{city}景点B", "to_place_id": "b", "mode": "walking"})
    assert p_url.startswith("https://www.openstreetmap.org/?")
    assert f"mlat={lat}" in p_url and f"mlon={lng}" in p_url
    assert r_url.startswith("https://www.openstreetmap.org/directions?")
    assert f"{lat}%2C{lng}" in r_url


def test_exports_honor_custom_title_and_redact_and_fallback():
    from agent.itinerary.exports import format_itinerary_html

    itinerary = _itinerary()
    itinerary["custom_title"] = "  <b>杭州&西湖</b>\n手账 api_key=secret-token-123  "  # public-scan: synthetic-fixture
    md = format_itinerary_markdown(_run(), itinerary, exported_at="2026-10-14T12:00:00+08:00")
    ics = format_itinerary_ics(_run(), itinerary, exported_at=datetime.fromisoformat("2026-10-14T12:00:00+08:00")).content.replace("\r\n ", "")
    html_doc = format_itinerary_html(_run(), itinerary, exported_at="2026-10-14T12:00:00+08:00")

    assert "secret-token-123" not in md
    assert "secret-token-123" not in ics
    assert "secret-token-123" not in html_doc
    assert md.splitlines()[0].startswith("# ")
    assert "杭州" in md.splitlines()[0] and "旅行行程" not in md.splitlines()[0]
    assert "X-WR-CALNAME:" in ics and "手账" in ics
    assert "<title>&lt;b&gt;杭州&amp;西湖&lt;/b&gt; 手账" in html_doc
    assert "<h1>&lt;b&gt;杭州&amp;西湖&lt;/b&gt; 手账" in html_doc

    itinerary["custom_title"] = "   "
    fallback_md = format_itinerary_markdown(_run(), itinerary, exported_at="2026-10-14T12:00:00+08:00")
    fallback_ics = format_itinerary_ics(_run(), itinerary, exported_at=datetime.fromisoformat("2026-10-14T12:00:00+08:00")).content.replace("\r\n ", "")
    fallback_html = format_itinerary_html(_run(), itinerary, exported_at="2026-10-14T12:00:00+08:00")
    assert fallback_md.splitlines()[0] == "# 西安旅行行程"
    assert "X-WR-CALNAME:西安旅行行程" in fallback_ics
    assert "<title>西安旅行行程 · 离线旅行行程单</title>" in fallback_html
    assert "<h1>西安旅行行程</h1>" in fallback_html

