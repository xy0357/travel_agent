"""Regressions for the 10-case live QA batch fixes on top of 3e728e5."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, date, datetime
from typing import Any

import pytest

from agent.integrations.guide_search import GuideSearchProvider
from agent.integrations.providers import (
    MemoryProviderCache,
    ProviderRouter,
    SQLiteRateLimiter,
)
from agent.itinerary.assembler import (
    SightPlanContext,
    _clean_sight_name,
    _flight_travel_only_day_item,
    _pick_flyai_hotel_reference,
    assemble_provisional_itinerary,
    build_deterministic_budget,
    drop_unlocated_optional_sights,
    extract_guide_candidate_sights,
    finalize_assembled_itinerary,
    normalize_multi_day_sight_choices,
    supports_deterministic_assembly,
)
from agent.itinerary.attractions import (
    effective_attraction_rule,
    matching_rules,
    rule_conflicts,
    unsolvable_closure_conflicts,
)
from agent.itinerary.city_catalog import _NON_POI_VERB_PREFIX
from agent.itinerary.evidence import _amap_evidence
from agent.itinerary.experience import experience_proposals
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.schedule import route_schedule_check
from agent.itinerary.validation import check_itinerary
from agent.maps.enrichment import _route_detail_steps, complete_map_evidence
from agent.maps.places import (
    activity_places,
    geocode_evidence,
    normalize_place,
    place_matches,
)
from agent.maps.provider import AMapProvider
from agent.runtime.finalization import _finish
from agent.runtime.trace import Trace
from agent.schemas import Itinerary, Source


@pytest.mark.asyncio
async def test_guide_search_uncached_returns_matching_provider_id_through_router(tmp_path, monkeypatch):
    provider = GuideSearchProvider(cache_dir=tmp_path / "gs_cache")
    router = ProviderRouter({"search": [provider]}, MemoryProviderCache())

    async def fake_tavily(search_query: str, destination: str, limit: int) -> dict[str, Any]:
        return {
            "query": search_query,
            "destination": destination,
            "backend": "tavily",
            "backend_label": "Tavily 全网攻略",
            "items": [{"title": "杭州二日游", "url": "https://example.com/hz", "snippet": "西湖、河坊街"}],
            "answer": "西湖与河坊街适合慢游。",
        }

    monkeypatch.setattr(provider, "_search_tavily", fake_tavily)
    monkeypatch.setattr(provider, "_search_bocha", lambda *_a, **_kw: __import__("asyncio").sleep(0, result=None))
    result_tavily = await router.fetch("search", query="杭州 2日游", destination="杭州", limit=4)
    assert result_tavily.ok is True
    assert result_tavily.provider_id == "guide_search"

    async def fake_wiki(search_query: str, destination: str, limit: int) -> dict[str, Any]:
        return {
            "query": search_query,
            "destination": destination,
            "backend": "wikivoyage_zh",
            "backend_label": "Wikivoyage 中文导游",
            "items": [{"title": "厦门", "url": "https://zh.wikivoyage.org/wiki/厦门", "snippet": "海滨城市"}],
            "answer": "",
        }

    monkeypatch.setattr(provider, "_search_tavily", lambda *_a, **_kw: __import__("asyncio").sleep(0, result=None))
    monkeypatch.setattr(provider, "_search_open_wiki", fake_wiki)
    result_wiki = await router.fetch("search", query="厦门 3日游", destination="厦门", limit=4)
    assert result_wiki.ok is True
    assert result_wiki.provider_id == "guide_search"


def test_refreshed_and_new_official_rules_catch_closures_on_nov_2026():
    today = date(2026, 11, 27)
    cd_trip = {
        "request_summary": {"destination": "成都"},
        "days": [{"date": "2026-12-01", "items": [{"title": "成都博物馆", "time_slot": "14:20-17:20"}]}],
    }
    cd_rules, cd_err = rule_conflicts(cd_trip, today=today)
    assert cd_rules and cd_rules[0]["status"] == "current"
    assert cd_err and cd_err[0]["code"] == "official_rule_conflict"

    sz_trip = {
        "request_summary": {"destination": "苏州"},
        "days": [{"date": "2026-11-30", "items": [{"title": "苏州博物馆", "time_slot": "08:55-11:40"}]}],
    }
    sz_rules, sz_err = rule_conflicts(sz_trip, today=today)
    assert sz_rules and sz_rules[0]["status"] == "current"
    assert sz_err and sz_err[0]["code"] == "official_rule_conflict"

    hz_trip = {
        "request_summary": {"destination": "杭州"},
        "days": [{"date": "2026-12-05", "items": [{"title": "杭州博物馆", "time_slot": "14:00-17:00"}]}],
    }
    hz_rules, hz_err = rule_conflicts(hz_trip, today=today)
    assert hz_rules and hz_rules[0]["status"] == "current"
    assert hz_err and hz_err[0]["code"] == "official_rule_conflict"

    hz_tue = {
        "request_summary": {"destination": "杭州"},
        "days": [{"date": "2026-12-01", "items": [{"title": "杭州博物馆", "time_slot": "10:00-12:00"}]}],
    }
    _, hz_tue_err = rule_conflicts(hz_tue, today=today)
    assert hz_tue_err and hz_tue_err[0]["code"] == "official_rule_conflict"

    xa_trip = {
        "request_summary": {"destination": "西安"},
        "days": [{"date": "2026-12-04", "items": [{"title": "陕西历史博物馆", "time_slot": "14:55-17:55"}]}],
    }
    xa_rules, xa_err = rule_conflicts(xa_trip, today=today)
    assert xa_rules and xa_rules[0]["id"] == "shaanxi-main-winter"
    assert xa_err and xa_err[0]["code"] == "official_rule_conflict"


def test_needs_review_rule_blocks_complete_verified_and_remains_conservative(tmp_path):
    assert effective_attraction_rule("杭州博物馆", "杭州", "2027-06-05", today=date(2027, 6, 1)) is None
    stale_rule = effective_attraction_rule(
        "杭州博物馆", "杭州", "2027-06-05", today=date(2027, 6, 1), include_needs_review=True
    )
    assert stale_rule is not None and stale_rule["closing"] == "16:30"

    raw = {
        "answer": "行程已生成：杭州",
        "request_summary": {
            "origin": "上海",
            "destination": "杭州",
            "start_date": "2027-06-05",
            "end_date": "2027-06-05",
            "travelers": 2,
        },
        "days": [
            {
                "date": "2027-06-05",
                "items": [
                    {
                        "time_slot": "09:30-11:30",
                        "title": "杭州博物馆",
                        "kind": "attraction",
                        "duration_min": 120,
                        "tips": "提前预约参观。",
                        "source": {"kind": "knowledge", "confidence": 0.7},
                    }
                ],
            }
        ],
        "transport": [],
        "budget_estimate": {"total_cny": 500, "breakdown": [{"item": "餐饮估算", "amount_cny": 500}]},
        "unconfirmed": [],
    }
    stale_rules = matching_rules(raw, today=date(2027, 6, 1))
    assert stale_rules and stale_rules[0]["status"] == "needs_review"
    raw["attraction_rules"] = stale_rules
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(
        trace,
        [{"role": "user", "content": "2027年6月5日去杭州博物馆"}],
        raw["answer"],
        "submitted",
        itinerary_raw=raw,
        issues=[],
    )
    assert result["verification_status"] == "evidence_unverified"


def test_sanya_late_night_flight_never_schedules_before_landing():
    ctx = SightPlanContext(
        query="12月5日出发，2个人去三亚玩4天",
        dates=("2026-12-05", "2026-12-06", "2026-12-07", "2026-12-08"),
        origin="深圳市",
        destination="三亚",
        travelers=2,
        budget_cny=None,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=2,
        max_sights=4,
        required_places=(),
        weathers=(None, None, None, None),
        flight_preferred=True,
    )
    items = _flight_travel_only_day_item(
        "arrival_only", ctx, outbound_flight_arr_min=23 * 60 + 35, return_flight_dep_min=None
    )
    assert len(items) == 1
    start_hhmm, end_hhmm = items[0]["time_slot"].split("-")
    assert start_hhmm >= "23:35" and end_hhmm <= "23:59"

    bad = Itinerary.model_validate({
        "answer": "行程草稿",
        "request_summary": {
            "origin": "深圳", "destination": "三亚", "start_date": "2026-12-05", "end_date": "2026-12-06", "travelers": 2,
        },
        "days": [
            {"date": "2026-12-05", "items": [{
                "time_slot": "21:30-22:30", "title": "抵达三亚机场接驳与酒店休整", "kind": "rest",
                "duration_min": 60, "tips": "休整。", "source": {"kind": "inference"},
            }]},
            {"date": "2026-12-06", "items": []},
        ],
        "transport": [{
            "status": "verified", "mode": "flight", "from_name": "深圳宝安", "to_name": "三亚凤凰",
            "day_index": 0, "departure_window": "22:00-23:35", "summary": "航班",
            "source": {"kind": "tool", "tool": "data__flyai_flights", "evidence_id": "fl-1"},
        }],
        "budget_estimate": {"total_cny": 1000, "breakdown": [{"item": "机票", "amount_cny": 1000}]},
    })
    conflicts, _ = route_schedule_check(bad, messages=[])
    assert any(c["code"] == "arrival_after_activity" for c in conflicts)


def _flyai_hotel_evidence(
    call_id: str, destination: str, dates: tuple[str, str], rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps({
            "ok": True,
            "tool": "data__flyai_hotels",
            "meta": {"fetched_at": datetime.now(UTC).isoformat()},
            "data": {
                "destination": destination,
                "hotels": [{**row, "check_in_date": dates[0], "check_out_date": dates[1]} for row in rows],
            },
        }, ensure_ascii=False),
    }


def test_flyai_hotel_reference_skips_youth_hostels_when_standard_hotels_exist():
    ctx_bj = SightPlanContext(
        query="11月30日出发，2个人去北京玩3天",
        dates=("2026-11-30", "2026-12-01", "2026-12-02"),
        origin="上海市", destination="北京", travelers=2, budget_cny=None,
        outbound=None, returning=None, all_return_options=(),
        min_sights=2, max_sights=4, required_places=(), weathers=(None, None, None),
        include_lodging=True,
    )
    msgs_bj = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "h1", "type": "function", "function": {"name": "data__flyai_hotels", "arguments": json.dumps({"destination": "北京"})}}]},
        _flyai_hotel_evidence("h1", "北京", ("2026-11-30", "2026-12-02"), [
            {"id": "1", "name": "麗枫酒店", "star": "舒适型", "price_cny": 313.0, "geo": {"lng": 116.46, "lat": 39.87}},
            {"id": "2", "name": "东禾酒店", "star": "经济型", "price_cny": 192.0, "geo": {"lng": 116.42, "lat": 39.89}},
            {"id": "3", "name": "北京恒瑞国际酒店", "star": "舒适型", "price_cny": 398.0, "geo": {"lng": 116.38, "lat": 39.97}},
            {"id": "4", "name": "雅潮青年酒店", "star": "", "price_cny": 57.0, "geo": {"lng": 116.46, "lat": 39.89}},
            {"id": "5", "name": "优嘉青年旅舍", "star": "", "price_cny": 46.0, "geo": {"lng": 116.32, "lat": 39.90}},
        ]),
    ]
    ref_bj = _pick_flyai_hotel_reference(msgs_bj, ctx_bj)
    assert ref_bj is not None and ref_bj["price_cny"] >= 192.0 and "青年" not in ref_bj["name"]


def test_xian_3day_rail_late_arrival_early_departure_is_conflict_free():
    query = "出发地：深圳市\n12月3日出发，2个人去西安玩3天，想去兵马俑和陕西历史博物馆"
    msgs = [
        {"role": "user", "content": query},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "r_out", "type": "function", "function": {"name": "rail__get-tickets", "arguments": json.dumps({"date": "2026-12-03", "fromStation": "深圳市", "toStation": "西安"})}},
            {"id": "r_ret", "type": "function", "function": {"name": "rail__get-tickets", "arguments": json.dumps({"date": "2026-12-05", "fromStation": "西安", "toStation": "深圳市"})}},
        ]},
        {"role": "tool", "tool_call_id": "r_out", "content": json.dumps({"ok": True, "tool": "rail__get-tickets", "data": [
            {"start_date": "2026-12-03", "arrive_date": "2026-12-03", "start_train_code": "G846", "from_station": "深圳北", "to_station": "西安北", "start_time": "09:20", "arrive_time": "19:27", "lishi": "10:07", "prices": [{"seat_name": "二等座", "num": "有", "price": 902.5}]},
        ]}, ensure_ascii=False)},
        {"role": "tool", "tool_call_id": "r_ret", "content": json.dumps({"ok": True, "tool": "rail__get-tickets", "data": [
            {"start_date": "2026-12-05", "arrive_date": "2026-12-05", "start_train_code": "G844", "from_station": "西安东", "to_station": "深圳北", "start_time": "11:35", "arrive_time": "21:00", "lishi": "09:25", "prices": [{"seat_name": "二等座", "num": "有", "price": 1002.5}]},
        ]}, ensure_ascii=False)},
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    raw_plan = {
        "days": [
            {"date": "2026-12-03", "sights": [{"name": "华清宫", "tips": "顺路游览"}]},
            {"date": "2026-12-04", "sights": [{"name": "秦始皇兵马俑博物馆", "tips": "早点参观"}, {"name": "陕西历史博物馆", "tips": "提前预约"}], "meal_tip": "景区周边用餐"},
            {"date": "2026-12-05", "sights": [{"name": "西安城墙", "tips": "晨游城墙"}]},
        ]
    }
    itinerary = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    assert itinerary["days"][0]["items"][0]["kind"] == "rest"
    assert itinerary["days"][0]["items"][0]["time_slot"] >= "19:27"
    assert itinerary["days"][2]["items"][0]["kind"] == "rest"
    assert itinerary["days"][2]["items"][0]["time_slot"].split("-")[1] <= "10:50"
    day1_sights = [it for it in itinerary["days"][1]["items"] if it["kind"] == "attraction"]
    assert len(day1_sights) >= 2
    checked = check_itinerary(itinerary, query=query, messages=msgs, require_answer_structure=False)
    assert not [e for e in checked.get("field_errors", []) if e["code"] in {"arrival_after_activity", "departure_before_activity_end", "late_venue_visit"}]


@pytest.mark.asyncio
async def test_xiamen_self_drive_evidence_island_ferry_and_budget():
    route_payload = {
        "mode": "driving",
        "routes": [{"duration_s": "1430", "distance_m": "4962", "tolls_cny": "0", "steps": [{"instruction": "沿思明西路行驶", "road": "思明西路", "distance_m": "536", "duration_s": "249"}]}],
    }
    src = Source(kind="tool", tool="data__amap_route", evidence_id="r-1", note="查询返回 1430 秒、4962 米")
    steps, _ = _route_detail_steps("中山路步行街", "沙坡尾艺术西区", "driving", route_payload["routes"][0], src, 1430.0)
    assert len(steps) == 1
    assert _amap_evidence(steps[0], json.dumps(route_payload, ensure_ascii=False)) is True

    budget = build_deterministic_budget(
        travelers=2, budget_cny=None, days_count=3, include_lodging=True,
        local_fares_per_person=0.0, self_drive=True, driving_distance_km=42.0,
        driving_tolls_cny=15.0, intercity_driving_km=580.0,
    )
    items_by_name = {b["item"]: b for b in budget["breakdown"]}
    assert "自驾油费、过路费与停车估算" in items_by_name
    assert "市内公共交通" not in items_by_name

    # Car-free island (鼓浪屿) under self-drive request must query transit/ferry instead of driving.
    msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "从深圳自驾去厦门玩2天，想去鼓浪屿和环岛路"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "g1", "type": "function", "function": {"name": "data__amap_geocode", "arguments": json.dumps({"address": "鼓浪屿", "city": "厦门"})}},
            {"id": "g2", "type": "function", "function": {"name": "data__amap_geocode", "arguments": json.dumps({"address": "黄厝海滩", "city": "厦门"})}},
        ]},
        {"role": "tool", "tool_call_id": "g1", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [{"id": "p1", "name": "鼓浪屿", "formatted_address": "厦门市思明区鼓浪屿", "location": "118.06702,24.444695", "level": "兴趣点", "type": "风景名胜"}]}), "name": "data__amap_geocode"},
        {"role": "tool", "tool_call_id": "g2", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [{"id": "p2", "name": "黄厝海滩", "formatted_address": "厦门市思明区黄厝海滩", "location": "118.1619,24.442614", "level": "兴趣点", "type": "风景名胜"}]}), "name": "data__amap_geocode"},
    ]
    recorded_modes: list[str] = []

    async def fake_execute(calls):
        res = []
        for c in calls:
            fn = c["function"]["name"]
            args = json.loads(c["function"]["arguments"])
            if fn == "data__amap_route":
                recorded_modes.append(args["mode"])
                res.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps({"ok": True, "tool": "data__amap_route", "data": {"mode": args["mode"], "routes": [{"duration_s": "4715", "distance_m": "13123", "fare_cny": "36.0", "segments": []}]}})})
        return res

    raw_xm = {
        "answer": "", "request_summary": {"origin": "深圳", "destination": "厦门", "start_date": "2026-12-05", "end_date": "2026-12-05", "travelers": 2},
        "days": [{"date": "2026-12-05", "items": [
            {"time_slot": "09:00-11:30", "title": "鼓浪屿", "kind": "attraction", "duration_min": 150, "tips": "游览。", "source": {"kind": "inference"}},
            {"time_slot": "13:30-16:30", "title": "黄厝海滩", "kind": "attraction", "duration_min": 180, "tips": "海边。", "source": {"kind": "inference"}},
        ]}],
        "transport": [], "budget_estimate": {"total_cny": 1000, "breakdown": [{"item": "自驾", "amount_cny": 1000}]},
    }
    enriched = await complete_map_evidence(raw_xm, msgs, fake_execute, timeout_s=10)
    assert "transit" in recorded_modes and "driving" not in recorded_modes
    assert any("禁止社会车辆登岛" in note for note in enriched.get("unconfirmed", []))


@pytest.mark.asyncio
async def test_hong_kong_abroad_quota_falls_back_to_nominatim_and_center(tmp_path, monkeypatch):
    limiter = SQLiteRateLimiter(tmp_path / "rl.db", min_interval_s=0.0)
    amap = AMapProvider("geo", "dummy-key", limiter)

    async def fake_get(path: str, params: dict[str, Any]) -> dict[str, Any]:
        return {"status": "0", "infocode": "10045", "info": "USER_ABROAD_DAILY_QUERY_OVER_LIMIT"}

    monkeypatch.setattr(amap, "_get", fake_get)

    city_res = await amap.fetch(address="香港", city="香港")
    assert city_res.ok is True and city_res.data and city_res.data[0]["coordinate_system"] == "WGS84"

    class FakeResp:
        def raise_for_status(self): pass
        def json(self):
            return [{"osm_type": "way", "osm_id": 37664321, "lat": "22.2935926", "lon": "114.1695378", "name": "尖沙咀钟楼", "display_name": "尖沙咀鐘樓 Clock Tower, Tsim Sha Tsui, 香港 Hong Kong", "class": "man_made", "type": "tower"}]

    class FakeClient:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): pass
        async def get(self, *a, **kw): return FakeResp()

    monkeypatch.setattr("agent.maps.provider.httpx.AsyncClient", FakeClient)
    poi_res = await amap.fetch(address="尖沙咀钟楼", city="香港")
    assert poi_res.ok is True and poi_res.data[0]["coordinate_system"] == "WGS84"

    hk_msgs = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "hk1", "type": "function", "function": {"name": "data__amap_geocode", "arguments": json.dumps({"address": "香港 尖沙咀钟楼", "city": "香港"})}}]},
        {"role": "tool", "tool_call_id": "hk1", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": poi_res.data, "meta": {"fetched_at": datetime.now(UTC).isoformat()}})},
    ]
    ev = geocode_evidence(hk_msgs)
    assert len(ev) == 1 and ev[0]["coordinate_system"] == "WGS84"


def test_failed_run_never_keeps_generated_itinerary_headline(tmp_path):
    bad = {
        "answer": "行程已生成：香港 · 1天 · 1人。",
        "request_summary": {"origin": "深圳", "destination": "香港", "start_date": "2026-12-05", "end_date": "2026-12-05", "travelers": 1},
        "days": [{"date": "2026-12-05", "items": [{"time_slot": "09:00-11:00", "title": "尖沙咀钟楼", "kind": "attraction", "duration_min": 120, "tips": "打卡拍照。", "source": {"kind": "inference"}}]}],
        "transport": [],
        "budget_estimate": {"total_cny": 300, "breakdown": [{"item": "餐饮估算", "amount_cny": 300}]},
    }
    dumped, issues = finalize_output(deepcopy(bad), [{"role": "user", "content": "去香港玩1天"}], render_answer=True)
    assert any(i.startswith("map_coverage:") for i in issues)
    assert dumped["answer"].startswith("行程已生成：")

    trace = Trace(trace_dir=str(tmp_path))
    msgs = [{"role": "user", "content": "去香港玩1天"}]
    finished = _finish(
        trace,
        msgs,
        dumped["answer"],
        "submitted",
        itinerary_raw=dumped,
        issues=issues,
    )
    assert finished["status"] == "failed"
    assert finished["answer"].startswith("行程草稿未通过核验：")
    assert finished["itinerary"]["answer"] == finished["answer"]
    assert msgs[-1]["content"] == finished["answer"]


@pytest.mark.asyncio
async def test_hk_trad_simp_prefix_nominatim_bounds_and_province_filter(tmp_path, monkeypatch):
    assert activity_places("登上凌霄阁", "attraction") == ["凌霄阁"]
    assert normalize_place("西九龍站") == normalize_place("西九龙站")
    assert place_matches("香港西九龙站", "西九龍站") is True
    assert place_matches("山顶广场", "山頂廣場") is True

    # Reject mainland province homonym and out-of-bounds WGS84 coordinates for HK.
    bad_msgs = [
        {"role": "assistant", "content": "", "tool_calls": [{"id": "bad1", "type": "function", "function": {"name": "data__amap_geocode", "arguments": json.dumps({"address": "香港 时代广场", "city": "香港"})}}]},
        {"role": "tool", "tool_call_id": "bad1", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [{"id": "osm-w-1", "name": "香港・时代广场", "formatted_address": "香港・时代广场, 皮草东大街, 灯塔市, 辽阳市, 辽宁省, 111000, 中国", "location": "123.0529025,41.43765", "level": "兴趣点", "coordinate_system": "WGS84"}], "meta": {"fetched_at": datetime.now(UTC).isoformat()}})},
    ]
    assert geocode_evidence(bad_msgs) == []

    # _nominatim_geocode must pass bounded/viewbox for HK, filter Liaoyang out, and accept Causeway Bay Times Square.
    limiter = SQLiteRateLimiter(tmp_path / "rl_hk.db", min_interval_s=0.0)
    amap = AMapProvider("geo", "dummy-key", limiter)

    async def fake_abroad_get(path: str, params: dict[str, Any]) -> dict[str, Any]:
        return {"status": "0", "infocode": "10045", "info": "USER_ABROAD_DAILY_QUERY_OVER_LIMIT"}

    monkeypatch.setattr(amap, "_get", fake_abroad_get)
    seen_params: list[dict[str, Any]] = []

    class FakeResp:
        def __init__(self, rows):
            self._rows = rows

        def raise_for_status(self):
            pass

        def json(self):
            return self._rows

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            pass

        async def get(self, url, *, params=None, **kw):
            seen_params.append(dict(params or {}))
            if params and params.get("q") == "时代广场":
                return FakeResp([
                    {"osm_type": "way", "osm_id": 1, "lat": "41.43765", "lon": "123.0529025", "name": "香港・时代广场", "display_name": "辽宁省辽阳市香港・时代广场", "class": "shop", "type": "mall"},
                    {"osm_type": "way", "osm_id": 2, "lat": "22.2783", "lon": "114.1823", "name": "時代廣場 Times Square", "display_name": "時代廣場 Times Square, 銅鑼灣, 香港", "class": "shop", "type": "mall"},
                ])
            return FakeResp([])

    monkeypatch.setattr("agent.maps.provider.httpx.AsyncClient", FakeClient)
    ts_res = await amap.fetch(address="香港 时代广场", city="香港")
    assert ts_res.ok is True and len(ts_res.data) == 1
    assert ts_res.data[0]["name"] == "時代廣場 Times Square"
    assert seen_params and seen_params[0].get("bounded") == 1 and "viewbox" in seen_params[0]

    empty_res = await amap.fetch(address="香港 不存在地点xyz", city="香港")
    assert empty_res.ok is False and empty_res.error_detail == "NOMINATIM_NO_RESULTS"


def test_urumqi_filters_prose_fragments_and_accepts_tianchi_changji_evidence():
    ctx = SightPlanContext(
        query="12月5日出发，2个人去乌鲁木齐玩5天，想去天山天池",
        origin="深圳市",
        destination="乌鲁木齐",
        dates=("2026-12-05", "2026-12-06", "2026-12-07", "2026-12-08", "2026-12-09"),
        travelers=2,
        budget_cny=12000.0,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=2,
        max_sights=3,
        required_places=("天山天池",),
        weathers=(None, None, None, None, None),
    )
    msgs = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "s1", "type": "function", "function": {"name": "data__guide_search", "arguments": json.dumps({"query": "乌鲁木齐"})}},
            {"id": "g1", "type": "function", "function": {"name": "data__amap_geocode", "arguments": json.dumps({"address": "天山天池", "city": "乌鲁木齐"})}},
        ]},
        {"role": "tool", "tool_call_id": "s1", "content": json.dumps({"ok": True, "tool": "data__guide_search", "data": {"items": [
            {"title": "乌鲁木齐攻略", "snippet": "推荐去红山公园、新疆国际大巴扎、水磨沟风景区；可在湖边散步，感受湖水清澈，返回天池湖后参观乌鲁木齐市区地标建筑。"}
        ]}})},
        {"role": "tool", "tool_call_id": "g1", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [
            {"id": "B02F4001", "name": "天山天池风景名胜区", "formatted_address": "新疆维吾尔自治区昌吉回族自治州阜康市天山天池风景名胜区", "location": "88.1342,43.8861", "level": "兴趣点", "type": "风景名胜;风景名胜"}
        ]}, ensure_ascii=False), "meta": {"fetched_at": datetime.now(UTC).isoformat()}},
    ]
    cands = extract_guide_candidate_sights(msgs, ctx)
    for bad in ("可在湖", "感受湖", "返回天池湖", "天池湖", "乌鲁木齐市区地标建筑"):
        assert bad not in cands
    assert "红山公园" in cands and "新疆国际大巴扎" in cands

    ev = geocode_evidence(msgs)
    assert len(ev) == 1 and ev[0]["name"] == "天山天池风景名胜区"


def test_suzhou_monday_closure_deadlock_and_no_duplicate_lunch():
    mon_query = "11月30日去苏州玩1天，想去苏州博物馆和拙政园"
    mon_draft = {
        "request_summary": {"destination": "苏州"},
        "days": [{
            "date": "2026-11-30",
            "items": [
                {"time_slot": "09:00-11:00", "title": "苏州博物馆本馆", "kind": "attraction", "source": {"kind": "inference"}},
                {"time_slot": "10:15-10:45", "title": "午餐（就近自选）", "kind": "meal", "fixed_time": False, "source": {"kind": "inference"}},
                {"time_slot": "13:30-16:00", "title": "拙政园", "kind": "attraction", "source": {"kind": "inference"}},
            ],
        }],
        "transport": [],
    }
    _, conflicts = rule_conflicts(mon_draft, today=date(2026, 11, 27))
    assert conflicts and conflicts[0]["code"] == "official_rule_conflict"
    unsolvable = unsolvable_closure_conflicts(mon_draft, mon_query, conflicts, today=date(2026, 11, 27))
    assert len(unsolvable) == 1 and "苏州博物馆" in unsolvable[0]["name"]

    # Two-day Mon+Tue trip is solvable by moving Suzhou Museum to Tuesday.
    two_day_draft = deepcopy(mon_draft)
    two_day_draft["days"].append({"date": "2026-12-01", "items": []})
    assert unsolvable_closure_conflicts(two_day_draft, "11月30日去苏州玩2天，想去苏州博物馆和拙政园", conflicts, today=date(2026, 11, 27)) == []

    # Adding a lunch proposal for missing_meal replaces the out-of-window unverified lunch cleanly.
    proposals = experience_proposals(mon_draft, mon_query, {"code": "missing_meal", "day_index": 0, "item_index": None})
    assert proposals
    new_items = proposals[0]["changes"][0]["value"]
    meals = [it for it in new_items if it.get("kind") == "meal"]
    assert len(meals) == 1


@pytest.mark.parametrize("fresh", [True, False])
def test_hotel_reference_non_luxury_selection_and_unconfirmed_reconciliation(fresh):
    query = "出发地：深圳市\n12月5日出发，2个人去三亚玩4天，预算10000元"
    ctx = SightPlanContext(
        query=query,
        origin="深圳市",
        destination="三亚",
        dates=("2026-12-05", "2026-12-06", "2026-12-07", "2026-12-08"),
        travelers=2,
        budget_cny=10000.0,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=2,
        max_sights=3,
        required_places=(),
        weathers=(None, None, None, None),
        include_lodging=True,
        flight_preferred=True,
    )
    msgs = [
        {"role": "user", "content": query},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "h1", "type": "function", "function": {"name": "data__flyai_hotels", "arguments": json.dumps({"destination": "三亚"})}},
        ]},
        _flyai_hotel_evidence("h1", "三亚", ("2026-12-05", "2026-12-08"), [
            {"id": "lux", "name": "三亚海棠湾民生威斯汀度假酒店", "star": "高档型", "price_cny": 1581.0, "geo": {"lng": 109.75, "lat": 18.35}},
            {"id": "mid", "name": "三亚大东海全季酒店", "star": "舒适型", "price_cny": 320.0, "geo": {"lng": 109.52, "lat": 18.22}},
            {"id": "eco", "name": "梦之旅 · 海景设计美宿", "star": "经济型", "price_cny": 165.0, "geo": {"lng": 109.50, "lat": 18.24}},
        ]),
    ]
    if not fresh:
        envelope = json.loads(msgs[-1]["content"])
        envelope["meta"]["stale"] = True
        msgs[-1]["content"] = json.dumps(envelope, ensure_ascii=False)
    ref = _pick_flyai_hotel_reference(msgs, ctx, sight_coords=[(109.74, 18.35)])
    if fresh:
        assert ref is not None and ref["price_cny"] <= 700.0 and "威斯汀" not in ref["name"]
    else:
        assert ref is None

    finalized = finalize_assembled_itinerary(
        {
            "answer": "",
            "request_summary": {"origin": "深圳市", "destination": "三亚", "start_date": "2026-12-05", "end_date": "2026-12-08", "travelers": 2, "budget_cny": 10000.0},
            "days": [
                {"date": "2026-12-05", "items": [{"time_slot": "14:00-16:00", "title": "三亚湾", "kind": "attraction", "place_ids": ["p1"], "geo": {"lng": 109.50, "lat": 18.25}, "source": {"kind": "inference"}}]},
                {"date": "2026-12-06", "items": [{"time_slot": "09:00-11:30", "title": "南山文化旅游区", "kind": "attraction", "place_ids": ["p2"], "geo": {"lng": 109.20, "lat": 18.30}, "source": {"kind": "inference"}}]},
                {"date": "2026-12-07", "items": [{"time_slot": "09:00-11:30", "title": "大东海", "kind": "attraction", "place_ids": ["p3"], "geo": {"lng": 109.52, "lat": 18.22}, "source": {"kind": "inference"}}]},
                {"date": "2026-12-08", "items": [{"time_slot": "09:00-11:00", "title": "三亚湾", "kind": "attraction", "place_ids": ["p1"], "geo": {"lng": 109.50, "lat": 18.25}, "source": {"kind": "inference"}}]},
            ],
            "transport": [],
            "map_places": [
                {"id": "p1", "name": "三亚湾", "geo": {"lng": 109.50, "lat": 18.25}, "day_indexes": [0, 3], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g1"}},
                {"id": "p2", "name": "南山文化旅游区", "geo": {"lng": 109.20, "lat": 18.30}, "day_indexes": [1], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g2"}},
                {"id": "p3", "name": "大东海", "geo": {"lng": 109.52, "lat": 18.22}, "day_indexes": [2], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "g3"}},
            ],
            "unconfirmed": [
                "住宿已取得飞猪 FlyAI 参考报价（如「旧候选酒店」约 ¥999/间夜，建议优先考虑大东海周边）；酒店尚未预订，预订前请核对房型、含税总价与实时房态。"
            ],
        },
        query=query,
        messages=msgs,
    )
    hotel_notes = [n for n in finalized["unconfirmed"] if "飞猪 FlyAI 参考报价" in n]
    assert len(hotel_notes) == 1
    assert "旧候选酒店" not in hotel_notes[0]
    if not fresh:
        assert "待复核" in hotel_notes[0]
        assert any(line["item"].startswith("住宿估算") for line in finalized["budget_estimate"]["breakdown"])
        return
    assert "建议优先考虑大东海周边" in hotel_notes[0]
    assert "320" in hotel_notes[0] or "165" in hotel_notes[0]


@pytest.mark.asyncio
async def test_xiamen_self_drive_day0_timing_ferry_subpoi_and_xian_complex_dedup():
    xm_query = "12月5日出发，从深圳市自驾去厦门玩3天，想去鼓浪屿和环岛路"
    xm_msgs = [
        {"role": "user", "content": xm_query},
        {"role": "user", "name": "internal_feedback", "content": "系统已执行必查资料；已完成"},
    ]
    ctx_xm = supports_deterministic_assembly(xm_query, xm_msgs)
    assert ctx_xm is not None
    xm_raw_plan = {
        "days": [
            {"date": ctx_xm.dates[0], "sights": [{"name": "鼓浪屿"}, {"name": "曾厝垵"}]},
            {"date": ctx_xm.dates[1], "sights": [{"name": "环岛路"}, {"name": "沙坡尾"}]},
            {"date": ctx_xm.dates[2], "sights": [{"name": "南普陀寺"}, {"name": "中山路步行街"}]},
        ]
    }
    xm_itin = assemble_provisional_itinerary(xm_raw_plan, ctx_xm, xm_msgs)
    day0_first_start = int(xm_itin["days"][0]["items"][0]["time_slot"].split("-")[0].split(":")[0])
    assert day0_first_start >= 15
    assert all("鼓浪屿" not in it["title"] for it in xm_itin["days"][0]["items"])
    assert any("鼓浪屿" in it["title"] for it in xm_itin["days"][1]["items"])
    assert xm_itin["transport"][0]["mode"] == "driving" and xm_itin["transport"][0]["status"] == "pending"
    assert xm_itin["transport"][0]["from_name"] == "深圳市区" and xm_itin["transport"][0]["to_name"] == "厦门市区"

    # Car-free island sub-POI 日光岩 must route as transit (ferry), not driving.
    msgs_island: list[dict[str, Any]] = [
        {"role": "user", "content": "从深圳自驾去厦门玩2天，想去环岛路和日光岩"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "i1", "type": "function", "function": {"name": "data__amap_geocode", "arguments": json.dumps({"address": "环岛路", "city": "厦门"})}},
            {"id": "i2", "type": "function", "function": {"name": "data__amap_geocode", "arguments": json.dumps({"address": "日光岩", "city": "厦门"})}},
        ]},
        {"role": "tool", "tool_call_id": "i1", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [{"id": "pi1", "name": "环岛路", "formatted_address": "厦门市思明区环岛路", "location": "118.156,24.545", "level": "兴趣点", "type": "风景名胜"}]}), "name": "data__amap_geocode"},
        {"role": "tool", "tool_call_id": "i2", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [{"id": "pi2", "name": "日光岩", "formatted_address": "厦门市思明区鼓浪屿日光岩", "location": "118.064,24.441", "level": "兴趣点", "type": "风景名胜"}]}), "name": "data__amap_geocode"},
    ]
    modes: list[str] = []

    async def fake_route_exec(calls):
        out = []
        for c in calls:
            args = json.loads(c["function"]["arguments"])
            modes.append(args["mode"])
            out.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps({"ok": True, "tool": "data__amap_route", "data": {"mode": args["mode"], "routes": [{"duration_s": "3000", "distance_m": "12000", "fare_cny": "35.0", "segments": []}]}})})
        return out

    enriched_island = await complete_map_evidence(
        {
            "answer": "",
            "request_summary": {"origin": "深圳", "destination": "厦门", "start_date": "2026-12-05", "end_date": "2026-12-05", "travelers": 2},
            "days": [{"date": "2026-12-05", "items": [
                {"time_slot": "09:00-11:00", "title": "环岛路", "kind": "attraction", "duration_min": 120, "tips": "海边。", "source": {"kind": "inference"}},
                {"time_slot": "13:00-15:00", "title": "日光岩", "kind": "attraction", "duration_min": 120, "tips": "观景。", "source": {"kind": "inference"}},
            ]}],
            "transport": [],
            "budget_estimate": {"total_cny": 1000, "breakdown": [{"item": "自驾", "amount_cny": 1000}]},
        },
        msgs_island,
        fake_route_exec,
        timeout_s=10,
    )
    assert modes == ["transit"]
    assert any("禁止社会车辆登岛" in note for note in enriched_island.get("unconfirmed", []))

    # Xi'an Terracotta Warriors complex deduplication + Lishanyuan rule match.
    xa_ctx = SightPlanContext(
        query="去西安玩2天，想去兵马俑",
        origin="深圳市",
        destination="西安",
        dates=("2026-12-03", "2026-12-04"),
        travelers=2,
        budget_cny=None,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=2,
        max_sights=3,
        required_places=("兵马俑",),
        weathers=(None, None),
    )
    xa_days, _, _, _ = normalize_multi_day_sight_choices(
        {
            "days": [
                {"sights": [{"name": "兵马俑"}, {"name": "秦始皇帝陵博物院"}, {"name": "丽山园"}, {"name": "陕西历史博物馆"}]},
                {"sights": [{"name": "大雁塔"}]},
            ]
        },
        xa_ctx,
    )
    all_xa_sights = [s["name"] for d in xa_days for s in d]
    assert sum(1 for n in all_xa_sights if any(tok in n for tok in ("兵马俑", "秦始皇帝陵博物院", "丽山园"))) == 1
    lishan_rule = effective_attraction_rule("丽山园", "西安", "2026-12-04", today=date(2026, 11, 27))
    assert lishan_rule is not None and lishan_rule["id"] == "terracotta-warriors"


def test_pending_intercity_driving_leg_passes_quality_check():
    """Honest pending driving intercity legs should not fail with detail_incomplete."""
    itinerary = Itinerary.model_validate(
        {
            "answer": "",
            "request_summary": {
                "origin": "深圳",
                "destination": "厦门",
                "start_date": "2026-12-05",
                "end_date": "2026-12-06",
                "travelers": 2,
            },
            "days": [
                {
                    "date": "2026-12-05",
                    "items": [
                        {
                            "time_slot": "09:00-14:00",
                            "title": "深圳自驾前往厦门",
                            "kind": "transport",
                            "duration_min": 300,
                            "tips": "预计高速车程约5-6小时。",
                            "source": {"kind": "knowledge"},
                        },
                        {
                            "time_slot": "15:00-17:30",
                            "title": "环岛路",
                            "kind": "attraction",
                            "duration_min": 150,
                            "tips": "海滨骑行漫步。",
                            "source": {"kind": "inference"},
                        },
                    ],
                },
                {
                    "date": "2026-12-06",
                    "items": [
                        {
                            "time_slot": "09:30-12:00",
                            "title": "曾厝垵",
                            "kind": "attraction",
                            "duration_min": 150,
                            "tips": "文创街区漫步。",
                            "source": {"kind": "inference"},
                        },
                    ],
                },
            ],
            "transport": [
                {
                    "mode": "driving",
                    "from_name": "深圳市",
                    "to_name": "厦门市",
                    "status": "pending",
                    "departure_window": "09:00",
                    "source": {"kind": "knowledge"},
                    "route_steps": [],
                    "alternatives": [],
                },
                {
                    "mode": "driving",
                    "from_name": "厦门市",
                    "to_name": "深圳市",
                    "status": "pending",
                    "departure_window": "15:00",
                    "source": {"kind": "knowledge"},
                    "route_steps": [],
                    "alternatives": [],
                },
            ],
            "budget_estimate": {
                "total_cny": 1600,
                "breakdown": [{"item": "自驾及住宿预估", "amount_cny": 1600}],
            },
            "unconfirmed": ["跨城自驾实时高速路况、油费及过路费以当日导航为准。"],
            "follow_up_questions": [],
        }
    )
    result = check_itinerary(
        itinerary.model_dump(mode="json"),
        require_answer_structure=False,
    )
    assert not any(msg.startswith("detail_incomplete:") for msg in result["issues"]), result["issues"]


def test_hong_kong_osm_landmarks_and_west_kowloon_station_geocode():
    """Multi-geometry OSM HK landmarks and city-prefixed station aliases resolve via geocode_evidence."""
    queries = [
        ("hk_central", "中环", [
            {"id": "osm-101", "name": "中環", "type": "administrative", "location": "114.1588,22.2819", "formatted_address": "香港 中西區 中環"},
            {"id": "osm-102", "name": "中環", "type": "suburb", "location": "114.1612,22.2825", "formatted_address": "香港 中西區 中環"},
        ]),
        ("hk_cwb", "铜锣湾", [
            {"id": "osm-201", "name": "銅鑼灣", "type": "locality", "location": "114.1892,22.2821", "formatted_address": "香港 灣仔區 銅鑼灣"},
            {"id": "osm-202", "name": "銅鑼灣", "type": "quarter", "location": "114.1804,22.3814", "formatted_address": "香港 沙田區 銅鑼灣"},
        ]),
        ("hk_harbour", "维多利亚港", [
            {"id": "osm-301", "name": "維多利亞港", "type": "bay", "location": "114.1722,22.2896", "formatted_address": "香港 維多利亞港"},
            {"id": "osm-302", "name": "維多利亞港", "type": "water", "location": "114.1980,22.2930", "formatted_address": "香港 維多利亞港"},
        ]),
        ("hk_avenue", "星光大道", [
            {"id": "osm-401", "name": "星光大道", "type": "highway/bus_stop", "location": "114.1755,22.2932", "formatted_address": "香港 尖沙咀"},
            {"id": "osm-402", "name": "星光大道", "type": "tourism/attraction", "location": "114.1746,22.2930", "formatted_address": "香港 油尖旺區 星光大道"},
        ]),
        ("hk_wkl", "香港西九龙站", [
            {"id": "osm-501", "name": "西九龍站", "type": "parking", "location": "114.1653,22.3020", "formatted_address": "香港 油尖旺區"},
            {"id": "osm-502", "name": "西九龍站", "type": "bus_stop", "location": "114.1663,22.3062", "formatted_address": "香港 油尖旺區"},
            {"id": "osm-504", "name": "九龍站", "type": "train_station", "location": "114.1618,22.3051", "formatted_address": "香港 油尖旺區"},
        ]),
        ("hk_wkl_rail", "香港西九龙站", [
            {"id": "osm-601", "name": "西九龍站", "type": "amenity/parking", "location": "114.1650,22.3036", "formatted_address": "香港 油尖旺區"},
            {"id": "osm-602", "name": "西九龍站", "type": "highway/bus_stop", "location": "114.1652,22.3038", "formatted_address": "香港 油尖旺區"},
            {"id": "osm-603", "name": "西九龍站", "type": "railway/station", "location": "114.1648,22.3041", "formatted_address": "香港 油尖旺區 柯士甸道西"},
        ]),
    ]
    tool_calls = [
        {
            "id": call_id,
            "type": "function",
            "function": {
                "name": "data__amap_geocode",
                "arguments": json.dumps({"address": address, "city": "香港"}),
            },
        }
        for call_id, address, _ in queries
    ]
    # Run the standalone railway/station preference check separately so it doesn't overwrite hk_wkl in by_query.
    rail_msgs: list[dict[str, Any]] = [
        {"role": "assistant", "content": "", "tool_calls": [tool_calls[-1]]},
        {
            "role": "tool",
            "tool_call_id": queries[-1][0],
            "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": queries[-1][2]}),
        },
    ]
    rail_resolved = geocode_evidence(rail_msgs)
    assert len(rail_resolved) == 1
    assert rail_resolved[0]["geo"]["lat"] == pytest.approx(22.3041)

    messages: list[dict[str, Any]] = [
        {"role": "assistant", "content": "", "tool_calls": tool_calls[:-1]},
        *[
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": candidates}),
            }
            for call_id, _, candidates in queries[:-1]
        ],
    ]
    resolved = geocode_evidence(messages)
    by_query = {place["query"]: place for place in resolved}
    assert set(by_query) == {"中环", "铜锣湾", "维多利亚港", "星光大道", "香港西九龙站"}
    assert by_query["铜锣湾"]["geo"]["lat"] == pytest.approx(22.2821)
    assert by_query["星光大道"]["geo"]["lng"] == pytest.approx(114.1746)
    assert by_query["香港西九龙站"]["name"] == "西九龍站"


def test_xian_reverse_order_terracotta_dedup_and_sanya_within_15_hotel_fallback():
    """Reverse-ordered 秦始皇帝陵博物院/兵马俑 deduplicates cleanly; Sanya falls back from >800 within-15km luxury."""
    xa_ctx = SightPlanContext(
        query="去西安玩2天，想去兵马俑",
        origin="深圳市",
        destination="西安",
        dates=("2026-12-03", "2026-12-04"),
        travelers=2,
        budget_cny=None,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=2,
        max_sights=3,
        required_places=("兵马俑",),
        weathers=(None, None),
    )
    xa_days, _, _, _ = normalize_multi_day_sight_choices(
        {
            "days": [
                {"sights": [{"name": "秦始皇帝陵博物院"}, {"name": "陕西历史博物馆"}]},
                {"sights": [{"name": "兵马俑"}, {"name": "大雁塔"}]},
            ]
        },
        xa_ctx,
    )
    all_xa_sights = [s["name"] for d in xa_days for s in d]
    assert sum(1 for n in all_xa_sights if any(tok in n for tok in ("兵马俑", "秦始皇帝陵博物院", "丽山园"))) == 1
    assert any(place_matches(n, "兵马俑") for n in all_xa_sights)

    sanya_messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "sy_hotel", "type": "function", "function": {"name": "data__flyai_hotels", "arguments": json.dumps({"destination": "三亚"})}},
            ],
        },
        _flyai_hotel_evidence("sy_hotel", "三亚", ("2026-12-03", "2026-12-06"), [
            # ~13.6 km from anchor (109.60, 18.25): only hotel within 15 km, luxury > 800
            {"id": "h_westin", "name": "三亚海棠湾民生威斯汀度假酒店", "price_cny": 1581, "geo": {"lng": 109.729, "lat": 18.250}},
            # ~17 km from anchor (<= 25 km), midrange <= 700
            {"id": "h_bay_1", "name": "三亚湾海居铂尔曼度假酒店", "price_cny": 420, "geo": {"lng": 109.439, "lat": 18.250}},
            {"id": "h_bay_2", "name": "三亚湾红树林度假世界", "price_cny": 260, "geo": {"lng": 109.430, "lat": 18.250}},
        ]),
    ]
    sy_ctx = SightPlanContext(
        query="去三亚玩4天",
        origin="深圳市",
        destination="三亚",
        dates=("2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06"),
        travelers=2,
        budget_cny=None,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=2,
        max_sights=3,
        required_places=(),
        weathers=(None, None, None, None),
    )
    picked_standard = _pick_flyai_hotel_reference(sanya_messages, sy_ctx, sight_coords=[(109.60, 18.25)])
    assert picked_standard is not None and picked_standard["price_cny"] <= 700

    sy_lux_ctx = SightPlanContext(
        query="去三亚住五星度假酒店4天",
        origin="深圳市",
        destination="三亚",
        dates=("2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06"),
        travelers=2,
        budget_cny=None,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=2,
        max_sights=3,
        required_places=(),
        weathers=(None, None, None, None),
    )
    picked_lux = _pick_flyai_hotel_reference(sanya_messages, sy_lux_ctx, sight_coords=[(109.60, 18.25)])
    assert picked_lux is not None and picked_lux["id"] == "h_westin"


def test_urumqi_traditional_arrival_tianchi_filtered_in_clean_and_drop():
    """Traditional '抵達天池湖' translates before verb stripping and deduplicates against 天山天池."""
    assert _NON_POI_VERB_PREFIX.search("抵达天池湖") is not None
    assert _NON_POI_VERB_PREFIX.search("到达天池湖") is not None
    assert _clean_sight_name("抵達天池湖", "乌鲁木齐") == ""

    ur_ctx = SightPlanContext(
        query="去乌鲁木齐玩3天，想去天山天池",
        origin="深圳市",
        destination="乌鲁木齐",
        dates=("2026-12-03", "2026-12-04", "2026-12-05"),
        travelers=2,
        budget_cny=None,
        outbound=None,
        returning=None,
        all_return_options=(),
        min_sights=2,
        max_sights=3,
        required_places=("天山天池",),
        weathers=(None, None, None),
    )
    ur_days, _, _, _ = normalize_multi_day_sight_choices(
        {
            "days": [
                {"sights": [{"name": "天山天池"}, {"name": "红山公园"}]},
                {"sights": [{"name": "抵達天池湖"}, {"name": "新疆国际大巴扎"}]},
                {"sights": [{"name": "水磨沟风景区"}, {"name": "新疆维吾尔自治区博物馆"}]},
            ]
        },
        ur_ctx,
    )
    all_ur = [s["name"] for d in ur_days for s in d]
    assert not any("天池湖" in n for n in all_ur)

    guide_messages = [
        {"role": "user", "content": "去乌鲁木齐玩2天，想去天山天池"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "guide_ur", "type": "function", "function": {"name": "guide_search", "arguments": json.dumps({"query": "乌鲁木齐攻略", "destination": "乌鲁木齐"})}},
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "guide_ur",
            "content": json.dumps({
                "ok": True,
                "tool": "guide_search",
                "data": {"items": [{"title": "乌鲁木齐二日游", "snippet": "抵達天池湖、红山公园、新疆国际大巴扎"}]},
            }),
        },
    ]
    itinerary_dict = {
        "request_summary": {"origin": "深圳", "destination": "乌鲁木齐", "start_date": "2026-12-03", "end_date": "2026-12-04", "travelers": 2},
        "days": [
            {
                "date": "2026-12-03",
                "items": [
                    {"time_slot": "09:00-13:00", "title": "天山天池", "kind": "attraction", "place_ids": ["p1"]},
                    {"time_slot": "15:00-17:00", "title": "不存在的秘境公园", "kind": "attraction", "place_ids": []},
                ],
            },
            {
                "date": "2026-12-04",
                "items": [
                    {"time_slot": "09:30-11:30", "title": "新疆维吾尔自治区博物馆", "kind": "attraction", "place_ids": ["p2"]},
                    {"time_slot": "14:00-16:00", "title": "新疆国际大巴扎", "kind": "attraction", "place_ids": ["p3"]},
                ],
            },
        ],
    }
    updated, changed = drop_unlocated_optional_sights(
        itinerary_dict,
        "去乌鲁木齐玩2天，想去天山天池",
        messages=guide_messages,
    )
    assert changed is True
    day0_titles = [it["title"] for it in updated["days"][0]["items"]]
    assert "不存在的秘境公园" not in day0_titles
    assert not any("天池湖" in t for t in day0_titles)


def test_audit_p0_p1_itinerary_maps_integrations_regressions(monkeypatch: pytest.MonkeyPatch):
    from agent.integrations.content import prepare_evidence_view
    from agent.itinerary.assembler import _is_morning_critical_sight, _sights_equivalent
    from agent.itinerary.budget_provenance import _explain_budget_sources
    from agent.itinerary.domestic_rules import _match_booking_rule
    from agent.itinerary.rendering import COMPLETION_MAX_CHARS, render_itinerary_answer
    from agent.maps.places import place_matches, queryable_place
    from agent.runtime import direct_tool
    from agent.schemas import Itinerary

    # P0-1: unsolvable_closure_conflicts must not raise TypeError on dict[int, list[str]] day_pinned
    raw_palace = {
        "request_summary": {"origin": "上海", "destination": "北京", "start_date": "2026-11-30", "end_date": "2026-12-01", "travelers": 1},
        "days": [
            {"date": "2026-11-30", "items": [{"time_slot": "09:00-11:30", "title": "故宫博物院", "kind": "attraction"}]},
            {"date": "2026-12-01", "items": [{"time_slot": "09:00-11:30", "title": "天坛公园", "kind": "attraction"}]},
        ],
    }
    conflicts = unsolvable_closure_conflicts(
        raw_palace,
        "第1天游览故宫博物院",
        [{"code": "official_rule_conflict", "path": "/days/0/items/0/time_slot"}],
        today=date(2026, 11, 29),
    )
    assert isinstance(conflicts, list) and len(conflicts) == 1

    # P1: sight equivalence, plaza exclusion, bare city exclusion, HK/TW variant matching
    assert _sights_equivalent("锦里古街", "锦里") is True
    assert _is_morning_critical_sight("布达拉宫广场") is False
    assert _match_booking_rule("布达拉宫广场", "拉萨") is None
    assert queryable_place("拉萨") is False
    assert place_matches("太平山獅子亭", "太平山顶") is True

    # P1: budget_provenance keeps amount_cny=None with non-empty basis out of unknown warnings
    it = Itinerary.model_validate(
        {
            "title": "杭州2日游",
            "answer": "杭州行程安排如下。",
            "request_summary": {
                "origin": "上海",
                "destination": "杭州",
                "start_date": "2026-12-05",
                "end_date": "2026-12-06",
                "travelers": 2,
            },
            "days": [
                {
                    "date": "2026-12-05",
                    "items": [{
                        "time_slot": "09:00-11:30",
                        "title": "西湖",
                        "kind": "attraction",
                        "duration_min": 150,
                        "tips": "步行游览",
                        "source": {"kind": "tool", "tool": "data__amap_poi_search"},
                    }],
                }
            ],
            "budget_estimate": {
                "breakdown": [
                    {"item": "景点门票参考", "amount_cny": None, "basis": "tool:amap（门票价格现场为准）"},
                ],
                "total_cny": 0.0,
            },
        }
    )
    _explain_budget_sources(it, [])
    assert not any(note.startswith("费用来源未完整说明：") for note in it.unconfirmed)

    # P1: content.py preserves guide_search answer/backend fields and skips amap_poi_search truncation
    guide_view = prepare_evidence_view(
        {
            "answer": "攻略摘要",
            "destination": "厦门",
            "backend": "bocha",
            "backend_label": "博查",
            "items": [{"title": "鼓浪屿攻略", "snippet": "需提前购票", "url": "https://example.com/g"}],
        },
        "data__guide_search",
    )
    assert guide_view.data["answer"] == "攻略摘要"
    assert guide_view.data["backend"] == "bocha"
    assert guide_view.data["backend_label"] == "博查"

    poi_payload = {"pois": [{"name": "鼓浪屿", "location": "118.06,24.44", "address": "思明区", "type": "风景名胜"}]}
    poi_view = prepare_evidence_view(poi_payload, "data__amap_poi_search")
    assert poi_view.extraction["status"] == "unchanged"
    assert poi_view.data == poi_payload

    # P1: render_itinerary_answer caps length <= COMPLETION_MAX_CHARS even with oversized budget_text
    huge_payload = {
        "title": "北京3日游" + "行程亮点介绍" * 40,
        "request_summary": {"origin": "上海", "destination": "北京", "start_date": "2026-12-01", "end_date": "2026-12-03", "travelers": 2},
        "days": [{"date": "2026-12-01", "items": [{"time_slot": "09:00-11:00", "title": "天坛公园", "kind": "attraction"}]}],
        "budget_estimate": {
            "total_cny": 9999.0,
            "breakdown": [
                {"item": f"未确认支出项目编号{i}" * 4, "amount_cny": None, "basis": "待定"}
                for i in range(15)
            ],
            "advisories": [{"message": "预算超出提醒：" + "超支说明" * 150}],
        },
        "unconfirmed": [],
    }
    rendered = render_itinerary_answer(huge_payload)
    assert len(rendered) <= COMPLETION_MAX_CHARS

    # P1: direct_tool "下周X" resolves to next week's weekday even when today is the same weekday
    monkeypatch.setattr(direct_tool, "_today_local", lambda: date(2026, 11, 25))  # Wednesday
    assert direct_tool._resolve_direct_date("下周三去苏州", None) == "2026-12-02"
    monkeypatch.setattr(direct_tool, "_today_local", lambda: date(2026, 11, 23))  # Monday
    assert direct_tool._resolve_direct_date("下周三去苏州", None) == "2026-12-02"


def test_audit_p2_edge_defects_regressions():
    from agent.integrations.schema import downgrade_schema
    from agent.itinerary.constraints import _number, _safe_cn_number
    from agent.itinerary.emergency_replan import replan_day_from_now
    from agent.itinerary.exports import format_itinerary_html, format_itinerary_markdown
    from agent.itinerary.transport_compare import _extract_rail_option
    from agent.planning.mediation import mediate_group_preferences

    # 1. constraints malformed CN numerals never raise KeyError
    assert _safe_cn_number("二十十") is None
    assert _safe_cn_number("一一") is None
    with pytest.raises(ValueError):
        _number("二十十")

    # 2. transport_compare reads canonical from_name/to_name
    rail_opt = _extract_rail_option(
        {
            "days": [{"date": "2026-12-05"}],
            "transport": [
                {
                    "mode": "高铁",
                    "day_index": 0,
                    "from_name": "上海虹桥",
                    "to_name": "杭州东",
                    "duration_min": 55,
                    "fare_cny": 73,
                    "source": {"kind": "tool", "tool": "rail__get-tickets"},
                }
            ]
        },
        [],
        origin="上海",
        destination="杭州",
        departure_date="2026-12-05",
    )
    assert rail_opt is not None and rail_opt["sample"] == "上海虹桥→杭州东"

    # 3. emergency_replan drops orphaned local transfer leg on dropped sight while keeping rail
    replan_res = replan_day_from_now(
        {
            "request_summary": {"origin": "上海", "destination": "杭州", "start_date": "2026-12-05", "end_date": "2026-12-05", "travelers": 2},
            "days": [
                {
                    "date": "2026-12-05",
                    "items": [
                        {"title": "G7301上海虹桥→杭州东", "kind": "rail", "time_slot": "08:00-09:05", "fixed_time": True},
                        {"title": "西湖", "kind": "attraction", "time_slot": "13:00-15:00", "duration_min": 120},
                        {"title": "雷峰塔", "kind": "attraction", "time_slot": "15:30-17:30", "duration_min": 120},
                    ],
                }
            ],
            "transport": [
                {"mode": "rail", "day_index": 0, "from_name": "上海虹桥", "to_name": "杭州东"},
                {"mode": "driving", "day_index": 0, "from_name": "西湖", "to_name": "雷峰塔"},
            ],
        },
        day_index=0,
        current_time="15:00",
        skip_titles=["雷峰塔"],
    )
    remaining_modes = [leg["mode"] for leg in replan_res["itinerary"]["transport"]]
    assert remaining_modes == ["rail"]

    # 4. mediation shared_blocks do not overlap
    med = mediate_group_preferences(
        members=[
            {"role": "长辈", "preferences": ["平缓少走", "午休"]},
            {"role": "孩子", "preferences": ["动物园"]},
        ],
        destination="杭州",
        days=2,
    )
    assert med is not None
    assert med["shared_blocks"][0]["slot"] == "09:00-11:50"
    assert med["shared_blocks"][1]["slot"] == "12:00-13:30"

    # 5. schema combinator depth terminates safely
    deep: dict[str, Any] = {"type": "object", "properties": {"leaf": {"type": "string"}}}
    for _ in range(10):
        deep = {"anyOf": [deep]}
    downgraded = downgrade_schema(deep)
    assert downgraded["type"] == "object"

    # 6. exports avoid "待确认 元" / "¥待确认"
    it_export = {
        "title": "杭州测试行程",
        "request_summary": {"origin": "上海", "destination": "杭州", "start_date": "2026-12-05", "end_date": "2026-12-06", "travelers": 2},
        "days": [],
        "transport": [],
        "budget_estimate": {
            "total_cny": None,
            "breakdown": [{"id": "b1", "item": "门票参考", "amount_cny": None}],
        },
    }
    md = format_itinerary_markdown({}, it_export)
    html_doc = format_itinerary_html({}, it_export)
    assert "待确认 元" not in md
    assert "¥待确认" not in html_doc


def test_overnight_flight_day0_no_empty_day_and_equivalent_origin_lock():
    from agent.itinerary.assembler import _flight_leg_clock_bounds
    from agent.itinerary.experience import _day_window, experience_findings
    from agent.itinerary.locks import preservation_errors

    itin = {
        "request_summary": {
            "origin": "深圳市",
            "destination": "拉萨",
            "start_date": "2026-11-29",
            "end_date": "2026-12-02",
            "travelers": 2,
        },
        "transport": [
            {
                "mode": "flight",
                "status": "verified",
                "day_index": 0,
                "from_name": "深圳·宝安国际机场T3",
                "to_name": "拉萨·贡嘎国际机场T3",
                "departure_window": "20:40-16:10(+1日)",
                "source": {"kind": "tool", "tool": "data__flyai_flights", "evidence_id": "fl_out"},
            }
        ],
        "days": [
            {
                "date": "2026-11-29",
                "items": [
                    {
                        "title": "抵达拉萨机场接驳与酒店休整",
                        "kind": "rest",
                        "time_slot": "21:40-22:40",
                    }
                ],
            },
            {
                "date": "2026-11-30",
                "items": [{"title": "罗布林卡", "kind": "attraction", "time_slot": "09:30-11:30"}],
            },
        ],
    }
    begin, finish = _day_window(itin, 0)
    assert finish <= begin
    findings = experience_findings(itin, "深圳去拉萨4天，想去罗布林卡")
    assert not any(f.get("code") == "empty_day" and f.get("day_index") == 0 for f in findings)

    out_arr, _ = _flight_leg_clock_bounds(
        [
            {
                "mode": "flight",
                "status": "verified",
                "day_index": 0,
                "departure_window": "18:30-09:15(+1日)",
            }
        ],
        4,
    )
    assert out_arr is not None and out_arr >= 16 * 60 + 30

    before = {
        "request_summary": {"origin": "深圳市", "destination": "拉萨", "start_date": "2026-11-29", "end_date": "2026-12-02", "travelers": 2},
        "days": [{"date": "2026-11-29", "items": []}],
        "transport": [],
    }
    after_equiv = {
        "request_summary": {"origin": "广东省 / 深圳市", "destination": "拉萨市", "start_date": "2026-11-29", "end_date": "2026-12-02", "travelers": 2},
        "days": [{"date": "2026-11-29", "items": []}],
        "transport": [],
    }
    assert preservation_errors(before, after_equiv, allow_route_rebuild=True, allow_budget_rebuild=True) == []
    assert after_equiv["request_summary"]["origin"] == "深圳市"

    after_conflict = {
        "request_summary": {"origin": "北京市", "destination": "拉萨", "start_date": "2026-11-29", "end_date": "2026-12-02", "travelers": 2},
        "days": [{"date": "2026-11-29", "items": []}],
        "transport": [],
    }
    conflicts = preservation_errors(before, after_conflict, allow_route_rebuild=True, allow_budget_rebuild=True)
    assert any(err.get("path") == "/request_summary/origin" and err.get("code") == "revision_invalid" for err in conflicts)
