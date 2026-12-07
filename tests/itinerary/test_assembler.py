"""Offline tests and archived-evidence replay for deterministic single-day rail assembly."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import httpx
import pytest

from agent.integrations.registry import validate_and_coerce
from agent.itinerary.assembler import (
    _clean_sight_name,
    _compact_inspiration_text,
    assemble_provisional_itinerary,
    assemble_provisional_single_day_rail,
    build_sight_plan_messages,
    drop_unlocated_optional_sights,
    extract_guide_candidate_sights,
    finalize_assembled_itinerary,
    finalize_assembled_single_day_rail,
    normalize_meal_tip,
    normalize_sight_choices,
    prune_excess_walking_optional_sights,
    select_roundtrip_rail_pair,
    select_single_day_rail_pair,
    supports_deterministic_assembly,
    supports_single_day_rail_assembly,
)
from agent.itinerary.disclosures import is_disclosed_issue
from agent.itinerary.pipeline import finalize_output
from agent.itinerary.rendering import submission_defaults
from agent.itinerary.review import experience_assessment
from agent.itinerary.validation import check_itinerary
from agent.llm.ollama import OllamaProvider
from agent.schemas import Itinerary
from agent.tools_local.control import ITINERARY_SCHEMA, submit_answer

SUZHOU_QUERY = (
    "2026年11月23日，从上海去苏州当天往返玩1天，1名成人，预算800元含二等座、公交、餐饮和门票，"
    "不住酒店。想去拙政园和平江路。请先核验坐标、逐日天气、往返铁路班次票价及小红书攻略，"
    "能读正文则读取。列明来源、失败项和预算分项，不编造票价；每天只安排2至3个景点。"
)

_ARCHIVED_COMPLETE_MESSAGES = (
    Path(__file__).resolve().parents[2]
    / "output"
    / "plan012-verification"
    / "local-followup"
    / "runs"
    / "11960e50c258.messages.json"
)
_ARCHIVED_FAILED_MESSAGES = (
    Path(__file__).resolve().parents[2]
    / "output"
    / "plan012-verification"
    / "local-no-repair-20261119-1202"
    / "runs"
    / "fadde6a0030b.messages.json"
)


def _tool_turn(call_id: str, name: str, args: dict, payload: dict) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(payload, ensure_ascii=False),
        },
    ]


def _synthetic_suzhou_research_messages() -> list[dict]:
    outbound_rows = [
        {
            "start_date": "2026-11-23",
            "arrive_date": "2026-11-23",
            "start_train_code": "G3091",
            "from_station": "上海松江",
            "to_station": "苏州南",
            "start_time": "06:38",
            "arrive_time": "06:53",
            "lishi": "00:15",
            "prices": [{"seat_name": "二等座", "price": 15, "num": "有"}],
        },
        {
            "start_date": "2026-11-23",
            "arrive_date": "2026-11-23",
            "start_train_code": "G1974",
            "from_station": "上海虹桥",
            "to_station": "苏州北",
            "start_time": "07:16",
            "arrive_time": "07:39",
            "lishi": "00:23",
            "prices": [{"seat_name": "二等座", "price": 40, "num": "有"}],
        },
        {
            "start_date": "2026-11-23",
            "arrive_date": "2026-11-23",
            "start_train_code": "G3073",
            "from_station": "练塘",
            "to_station": "盛泽",
            "start_time": "07:51",
            "arrive_time": "08:07",
            "lishi": "00:16",
            "prices": [{"seat_name": "二等座", "price": 23, "num": "有"}],
        },
    ]
    return_rows = [
        {
            "start_date": "2026-11-23",
            "arrive_date": "2026-11-23",
            "start_train_code": "G8364",
            "from_station": "苏州南",
            "to_station": "上海松江",
            "start_time": "18:19",
            "arrive_time": "18:33",
            "lishi": "00:14",
            "prices": [{"seat_name": "二等座", "price": 21, "num": "有"}],
        },
        {
            "start_date": "2026-11-23",
            "arrive_date": "2026-11-23",
            "start_train_code": "G19",
            "from_station": "苏州北",
            "to_station": "上海虹桥",
            "start_time": "18:10",
            "arrive_time": "18:32",
            "lishi": "00:22",
            "prices": [{"seat_name": "二等座", "price": 46, "num": "有"}],
        },
        {
            "start_date": "2026-11-23",
            "arrive_date": "2026-11-23",
            "start_train_code": "G739",
            "from_station": "苏州北",
            "to_station": "上海虹桥",
            "start_time": "19:28",
            "arrive_time": "19:50",
            "lishi": "00:22",
            "prices": [{"seat_name": "二等座", "price": 44, "num": "有"}],
        },
    ]
    return [
        {"role": "system", "content": "你是旅行助手。"},
        {"role": "user", "content": SUZHOU_QUERY},
        *_tool_turn(
            "geo_city",
            "data__amap_geocode",
            {"address": "苏州", "city": "苏州"},
            {
                "ok": True,
                "tool": "data__amap_geocode",
                "data": [
                    {
                        "id": "B0200172JB",
                        "name": "苏州站",
                        "formatted_address": "苏州市姑苏区苏站路27号",
                        "location": "120.610899,31.329980",
                    }
                ],
            },
        ),
        *_tool_turn(
            "weather_1",
            "open_meteo__weather_forecast",
            {
                "latitude": 31.32998,
                "longitude": 120.610899,
                "start_date": "2026-11-23",
                "end_date": "2026-11-23",
                "timezone": "Asia/Shanghai",
            },
            {
                "ok": True,
                "tool": "open_meteo__weather_forecast",
                "data": {
                    "daily": {
                        "time": ["2026-11-23"],
                        "weather_code": [61],
                        "temperature_2m_min": [10.8],
                        "temperature_2m_max": [18.5],
                        "precipitation_sum": [1.8],
                    }
                },
            },
        ),
        *_tool_turn(
            "rail_out",
            "rail__get-tickets",
            {"date": "2026-11-23", "fromStation": "上海", "toStation": "苏州"},
            {"ok": True, "tool": "rail__get-tickets", "data": outbound_rows},
        ),
        *_tool_turn(
            "rail_ret",
            "rail__get-tickets",
            {"date": "2026-11-23", "fromStation": "苏州", "toStation": "上海"},
            {"ok": True, "tool": "rail__get-tickets", "data": return_rows},
        ),
        *_tool_turn(
            "diandian_1",
            "data__diandian_ask",
            {"question": "苏州1日游"},
            {
                "ok": True,
                "tool": "data__diandian_ask",
                "data": {"answer": "推荐上午拙政园，中午平江路用餐漫步，下午去双塔市集或苏州博物馆。"},
            },
        ),
    ]


def _synthetic_map_results() -> dict[tuple[str, tuple[tuple[str, str], ...]], dict]:
    places = {
        "拙政园": ("B020001R2Q", "拙政园", "120.629211,31.324194"),
        "平江路": ("B0FFG6OTD5", "平江路", "120.634556,31.313969"),
        "双塔市集": ("B0FFFCVMQA", "双塔市集", "120.635401,31.306840"),
        "苏州北站": ("B020015V08", "苏州北站", "120.644306,31.421546"),
        "苏州北": ("B020015V08", "苏州北站", "120.644306,31.421546"),
    }
    table: dict[tuple[str, tuple[tuple[str, str], ...]], dict] = {}
    for address, (poi_id, name, location) in places.items():
        key = ("data__amap_geocode", tuple(sorted({"address": address, "city": "苏州"}.items())))
        table[key] = {
            "ok": True,
            "tool": "data__amap_geocode",
            "data": [
                {
                    "id": poi_id,
                    "name": name,
                    "formatted_address": f"苏州市姑苏区{name}",
                    "location": location,
                    "level": "兴趣点",
                    "type": "风景名胜;风景名胜;国家级景点" if name != "苏州北站" else "交通设施服务;火车站;火车站",
                }
            ],
            "meta": {"provider_id": "amap_web"},
        }
    routes = [
        (
            "120.644306,31.421546",
            "120.629211,31.324194",
            "transit",
            3540,
            16764,
            4.0,
            "轨道交通2号线转6号线",
            "苏州北站",
            "拙政园南",
        ),
        (
            "120.629211,31.324194",
            "120.634556,31.313969",
            "walking",
            1260,
            1250,
            None,
            "沿东北街步行前往平江路",
            "拙政园",
            "平江路",
        ),
        (
            "120.634556,31.313969",
            "120.635401,31.30684",
            "walking",
            840,
            850,
            None,
            "沿平江路向南步行至双塔市集",
            "平江路",
            "双塔市集",
        ),
        (
            "120.635401,31.30684",
            "120.644306,31.421546",
            "transit",
            3420,
            15900,
            5.0,
            "轨道交通1号线转2号线",
            "临顿路",
            "高铁苏州北站",
        ),
    ]
    for origin, dest, mode, dur_s, dist_m, fare, line_name, dep_stop, arr_stop in routes:
        args = {"origin": origin, "destination": dest, "mode": mode, "city": "苏州"}
        key = ("data__amap_route", tuple(sorted((k, str(v)) for k, v in args.items())))
        if mode == "walking":
            route_entry = {
                "duration_s": str(dur_s),
                "distance_m": str(dist_m),
                "steps": [{"instruction": line_name, "distance_m": str(dist_m), "duration_s": str(dur_s)}],
                "geometry": f"{origin};{dest}",
            }
        else:
            route_entry = {
                "duration_s": str(dur_s),
                "distance_m": str(dist_m),
                "walking_distance_m": "850",
                "fare_cny": str(fare),
                "segments": [
                    {
                        "buslines": [
                            {
                                "name": line_name,
                                "departure_stop": dep_stop,
                                "arrival_stop": arr_stop,
                            }
                        ]
                    }
                ],
                "geometry": f"{origin};{dest}",
            }
        table[key] = {
            "ok": True,
            "tool": "data__amap_route",
            "data": {"mode": mode, "routes": [route_entry]},
            "meta": {"provider_id": "amap_web"},
        }
    return table


def _replay_map_execute(lookup: dict[tuple[str, tuple[tuple[str, str], ...]], dict]):
    async def execute(calls: list[dict]) -> list[dict]:
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            key = (name, tuple(sorted((k, str(v)) for k, v in args.items())))
            payload = lookup.get(key)
            if payload is None and name == "data__amap_route":
                # Allow minor float string differences in origin/destination coordinates.
                for (cand_name, cand_args), cand_payload in lookup.items():
                    if cand_name == name and dict(cand_args).get("mode") == str(args.get("mode")):
                        c_dict = dict(cand_args)
                        if (
                            c_dict["origin"][:8] == str(args["origin"])[:8]
                            and c_dict["destination"][:8] == str(args["destination"])[:8]
                        ):
                            payload = cand_payload
                            break
            if payload is None:
                payload = {"ok": False, "tool": name, "error": {"code": "NO_MOCK_MATCH"}}
            results.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(payload, ensure_ascii=False),
                }
            )
        return results

    return execute


def test_eligibility_predicate():
    msgs = _synthetic_suzhou_research_messages()
    ctx = supports_single_day_rail_assembly(SUZHOU_QUERY, msgs)
    assert ctx is not None
    assert ctx.origin == "上海"
    assert ctx.destination == "苏州"
    assert ctx.travel_date == "2026-11-23"
    assert ctx.min_sights == 2 and ctx.max_sights == 3
    assert ctx.required_places == ("拙政园", "平江路")
    assert ctx.weather is not None and ctx.weather["text"]

    # Multi-day trips fall back to the normal pipeline.
    hangzhou_query = "2026年11月21日至2026年11月22日，从上海去杭州玩2天，2名成人，预算3000元。"
    assert supports_single_day_rail_assembly(hangzhou_query, msgs) is None

    # Local no-rail trip falls back.
    local_query = "2026年11月24日，杭州玩1天，从杭州出发在杭州玩，预算1000元，想去西湖和孤山。"
    assert supports_single_day_rail_assembly(local_query, msgs) is None

    # Explicit train or clock lock falls back.
    assert supports_single_day_rail_assembly(SUZHOU_QUERY + " 必须坐G1974。", msgs) is None
    assert supports_single_day_rail_assembly(SUZHOU_QUERY + " 上午09:00进园。", msgs) is None

    # Missing return rail evidence falls back.
    no_return_msgs = [m for m in msgs if m.get("tool_call_id") != "rail_ret"]
    assert supports_single_day_rail_assembly(SUZHOU_QUERY, no_return_msgs) is None

    # Regeneration turns fall back.
    regen_msgs = [*msgs, {"role": "user", "content": "【重新生成任务】请重新生成"}]
    assert supports_single_day_rail_assembly(SUZHOU_QUERY, regen_msgs) is None


def test_select_single_day_rail_pair_prefers_city_hubs():
    msgs = _synthetic_suzhou_research_messages()
    pair = select_single_day_rail_pair(
        SUZHOU_QUERY,
        msgs,
        travel_date="2026-11-23",
        origin="上海",
        destination="苏州",
        travelers=1,
    )
    assert pair is not None
    outbound, returning, all_returns = pair
    assert outbound.from_station == "上海虹桥站"
    assert outbound.to_station == "苏州北站"
    assert outbound.train_code == "G1974"
    assert returning.from_station == "苏州北站"
    assert returning.to_station == "上海虹桥站"
    assert returning.train_code == "G739"
    assert len(all_returns) == 3

    if _ARCHIVED_FAILED_MESSAGES.is_file():
        archived = json.loads(_ARCHIVED_FAILED_MESSAGES.read_text(encoding="utf-8"))
        archived_pair = select_single_day_rail_pair(
            SUZHOU_QUERY,
            archived,
            travel_date="2026-11-23",
            origin="上海",
            destination="苏州",
            travelers=1,
        )
        assert archived_pair is not None
        arch_out, arch_ret, _ = archived_pair
        assert arch_out.from_station == "上海虹桥站"
        assert arch_out.to_station == "苏州北站"
        assert arch_ret.from_station == "苏州北站"
        assert arch_ret.to_station == "上海虹桥站"


def test_normalize_sight_choices_cleans_and_recovers_required_places():
    msgs = _synthetic_suzhou_research_messages()
    ctx = supports_single_day_rail_assembly(SUZHOU_QUERY, msgs)
    assert ctx is not None

    sights, notes = normalize_sight_choices(
        {
            "sights": [
                {"name": "拙政园游览 / 狮子林", "tips": "需提前在公众号预约门票"},
                {"name": "苏州北站", "tips": "高铁站"},
                {"name": "午餐", "tips": "吃面"},
                {"name": "拙政园打卡", "tips": "重复项"},
                {"name": "苏州博物馆", "tips": "周一闭馆，提前预约"},
                {"name": "双塔市集闲逛与晚餐", "tips": "市集小吃"},
                {"name": "山塘街夜景", "tips": "夜游"},
            ],
            "notes": ["拙政园与苏博本馆均需实名预约", ""],
        },
        ctx,
    )
    names = [s["name"] for s in sights]
    assert len(sights) == 3
    assert "拙政园" in names
    assert "平江路" in names
    assert "苏州北站" not in names and "午餐" not in names
    assert notes == ["拙政园与苏博本馆均需实名预约"]


@pytest.mark.asyncio
async def test_full_pipeline_replay_passes_first_draft_without_repairs():
    from agent.maps.enrichment import complete_map_evidence
    from agent.planning.requests import active_request_query

    msgs = _synthetic_suzhou_research_messages()
    ctx = supports_single_day_rail_assembly(SUZHOU_QUERY, msgs)
    assert ctx is not None

    provisional = assemble_provisional_single_day_rail(
        {
            "sights": [
                {"name": "拙政园游览", "tips": "提前预约入园，游览江南园林核心景区"},
                {"name": "平江路历史街区", "tips": "漫步青石板街巷，感受姑苏水乡风貌"},
                {"name": "双塔市集", "tips": "体验苏式市井小吃与文创摊位"},
            ],
            "notes": ["拙政园须提前网上实名预约；雨天注意携带雨具"],
        },
        ctx,
        msgs,
    )
    # Must validate against ITINERARY_SCHEMA and pass submit_answer on first attempt.
    from agent.itinerary.validation import (
        active_itinerary_repair,
        active_validation_messages,
    )

    q_tok = active_request_query.set(SUZHOU_QUERY)
    m_tok = active_validation_messages.set(msgs)
    r_tok = active_itinerary_repair.set(False)
    try:
        submitted = await submit_answer(**provisional)
    finally:
        active_itinerary_repair.reset(r_tok)
        active_validation_messages.reset(m_tok)
        active_request_query.reset(q_tok)

    assert submitted["accepted"] is True, submitted
    candidate = submitted["itinerary"]

    lookup = _synthetic_map_results()
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(candidate, work_msgs, _replay_map_execute(lookup))
    mapped, dropped = drop_unlocated_optional_sights(mapped, SUZHOU_QUERY)
    assert dropped is False

    assembled = finalize_assembled_single_day_rail(mapped, query=SUZHOU_QUERY, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert issues == [], issues
    checked = check_itinerary(finalized, query=SUZHOU_QUERY, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked
    exp = experience_assessment(finalized, SUZHOU_QUERY)
    assert exp["status"] == "complete", exp
    assert exp["issues"] == [] and exp["advisories"] == []
    assert finalized["map_pending"] == []
    assert len(finalized["transport_coverage"]) == 6
    assert all(leg["status"] == "verified" for leg in finalized["transport_coverage"])
    assert finalized["budget_estimate"]["total_cny"] <= 800
    assert finalized["budget_estimate"].get("unpriced_count", 0) == 0


@pytest.mark.asyncio
async def test_archived_suzhou_messages_replay():
    if not _ARCHIVED_COMPLETE_MESSAGES.is_file():
        pytest.skip("archived complete Suzhou run not present")

    from agent.maps.enrichment import complete_map_evidence

    archived = json.loads(_ARCHIVED_COMPLETE_MESSAGES.read_text(encoding="utf-8"))
    # Reconstruct research-only prefix (before first submit_answer) + lookup table of real Amap calls.
    research_msgs = archived[:19]
    call_args_by_id = {
        call["id"]: (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for msg in archived[23:]
        for call in msg.get("tool_calls") or []
    }
    lookup: dict[tuple[str, tuple[tuple[str, str], ...]], dict] = {}
    for msg in archived[23:]:
        if msg.get("role") != "tool":
            continue
        name, args = call_args_by_id[msg["tool_call_id"]]
        key = (name, tuple(sorted((k, str(v)) for k, v in args.items())))
        lookup[key] = json.loads(msg["content"])

    ctx = supports_single_day_rail_assembly(SUZHOU_QUERY, research_msgs)
    assert ctx is not None
    provisional = assemble_provisional_single_day_rail(
        {
            "sights": [
                {"name": "拙政园", "tips": "提前实名预约入园"},
                {"name": "平江路", "tips": "青石板水乡老街漫步"},
                {"name": "双塔市集", "tips": "本地美食与文创市集"},
            ],
            "notes": ["周一注意博物馆闭馆安排"],
        },
        ctx,
        research_msgs,
    )
    work_msgs = deepcopy(research_msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map_execute(lookup))
    mapped, dropped = drop_unlocated_optional_sights(mapped, SUZHOU_QUERY)
    assert dropped is False

    assembled = finalize_assembled_single_day_rail(mapped, query=SUZHOU_QUERY, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert issues == [], issues
    checked = check_itinerary(finalized, query=SUZHOU_QUERY, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked
    exp = experience_assessment(finalized, SUZHOU_QUERY)
    assert exp["status"] == "complete", exp
    assert finalized["map_pending"] == []
    assert all(leg["status"] == "verified" for leg in finalized["transport_coverage"])
    assert finalized["budget_estimate"]["total_cny"] <= 800


def test_drop_unlocated_optional_sights():
    draft = {
        "days": [
            {
                "date": "2026-11-23",
                "items": [
                    {"title": "拙政园", "kind": "attraction", "place_ids": ["p1"], "time_slot": "09:00-11:00"},
                    {"title": "午餐（就近自选）", "kind": "meal", "place_ids": [], "time_slot": "11:30-12:30"},
                    {"title": "平江路", "kind": "attraction", "place_ids": ["p2"], "time_slot": "12:45-14:30"},
                    {"title": "不存在的街角秘境", "kind": "attraction", "place_ids": [], "time_slot": "15:00-16:30"},
                ],
            }
        ],
        "map_pending": ["不存在的街角秘境"],
        "transport": [
            {"from_name": "平江路", "to_name": "不存在的街角秘境", "status": "pending"},
            {"from_name": "不存在的街角秘境", "to_name": "苏州北站", "status": "pending"},
        ],
        "transport_coverage": [
            {"from_name": "平江路", "to_name": "不存在的街角秘境", "status": "deferred"},
        ],
    }
    updated, dropped = drop_unlocated_optional_sights(draft, SUZHOU_QUERY)
    assert dropped is True
    assert [i["title"] for i in updated["days"][0]["items"]] == ["拙政园", "午餐（就近自选）", "平江路"]
    assert updated["map_pending"] == []
    assert updated["transport"] == []
    assert updated["transport_coverage"] == []


def test_tight_window_upgrades_to_later_same_station_return_train():
    msgs = _synthetic_suzhou_research_messages()
    # Keep only G19 (18:10) and G739 (19:28) from 苏州北 -> 上海虹桥.
    ret_msg = next(m for m in msgs if m.get("tool_call_id") == "rail_ret")
    ret_msg["content"] = json.dumps(
        {
            "ok": True,
            "tool": "rail__get-tickets",
            "data": [
                {
                    "start_date": "2026-11-23",
                    "arrive_date": "2026-11-23",
                    "start_train_code": "G19",
                    "from_station": "苏州北",
                    "to_station": "上海虹桥",
                    "start_time": "18:10",
                    "arrive_time": "18:32",
                    "lishi": "00:22",
                    "prices": [{"seat_name": "二等座", "price": 46, "num": "有"}],
                },
                {
                    "start_date": "2026-11-23",
                    "arrive_date": "2026-11-23",
                    "start_train_code": "G739",
                    "from_station": "苏州北",
                    "to_station": "上海虹桥",
                    "start_time": "19:28",
                    "arrive_time": "19:50",
                    "lishi": "00:22",
                    "prices": [{"seat_name": "二等座", "price": 44, "num": "有"}],
                },
            ],
        },
        ensure_ascii=False,
    )
    ctx = supports_single_day_rail_assembly(SUZHOU_QUERY, msgs)
    assert ctx is not None
    # Force an itinerary currently holding G19 (18:10) with very long local & departure routes.
    from agent.itinerary.assembler import build_rail_transport_leg

    draft = assemble_provisional_single_day_rail(
        {
            "sights": [
                {"name": "拙政园", "tips": "游览园林"},
                {"name": "平江路", "tips": "古街漫步"},
                {"name": "双塔市集", "tips": "市集美食"},
            ],
            "notes": [],
        },
        ctx,
        msgs,
    )
    draft["transport"][1] = build_rail_transport_leg(
        next(opt for opt in ctx.all_return_options if opt.train_code == "G19"), day_index=0
    )
    draft["days"][0]["items"][0]["place_ids"] = ["p1"]
    draft["days"][0]["items"][2]["place_ids"] = ["p2"]
    draft["days"][0]["items"][3]["place_ids"] = ["p3"]
    # Simulate long station arrival (180 min) + long station departure (240 min) so 18:10 cannot fit.
    draft["transport"].extend(
        [
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "苏州北站",
                "to_name": "拙政园",
                "to_place_id": "p1",
                "duration_min": 180,
                "fare_cny": 5.0,
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r1"},
            },
            {
                "status": "verified",
                "mode": "transit",
                "from_name": "双塔市集",
                "to_name": "苏州北站",
                "from_place_id": "p3",
                "duration_min": 240,
                "fare_cny": 6.0,
                "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "r2"},
            },
        ]
    )
    upgraded = finalize_assembled_single_day_rail(draft, query=SUZHOU_QUERY, messages=msgs)
    assert "G739" in upgraded["transport"][1]["summary"]
    assert upgraded["transport"][1]["departure_window"] == "19:28-19:50"


@pytest.mark.asyncio
async def test_ollama_provider_uses_lightweight_sight_plan_mode():
    captured: list[dict] = []
    sight_reply = {
        "sights": [
            {"name": "拙政园", "tips": "提前在官方公众号实名预约，避开高峰入园"},
            {"name": "平江路", "tips": "沿河青石板漫步，可拐进大儒巷体验手摇船或评弹"},
            {"name": "双塔市集", "tips": "周一正常开放，品尝苏式市井小吃与文创摊位"},
        ],
        "meal_tip": "可顺路品尝苏式焖肉面与生煎；不指定具体餐厅或报价，现场按口味自选。",
        "notes": ["拙政园与苏博均需实名预约"],
    }

    def handle(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        body = (
            json.dumps({"message": {"content": json.dumps(sight_reply, ensure_ascii=False)}}, ensure_ascii=False)
            + "\n"
            + json.dumps({"done": True, "done_reason": "stop", "prompt_eval_count": 300, "eval_count": 80})
            + "\n"
        )
        return httpx.Response(200, text=body)

    provider = OllamaProvider("http://127.0.0.1:11434")
    await provider._client.aclose()
    msgs = _synthetic_suzhou_research_messages()
    tools = [{"type": "function", "function": {"name": "local__submit_answer", "parameters": ITINERARY_SCHEMA}}]
    async with httpx.AsyncClient(base_url="http://127.0.0.1:11434/", transport=httpx.MockTransport(handle)) as client:
        provider._client = client
        response = await provider.complete_streamed(
            msgs,
            tools,
            model="qwen3.5:4b-64k",
            force_tool="local__submit_answer",
            on_answer=lambda _: None,
        )

    assert len(captured) == 1
    req = captured[0]
    assert req["think"] is False
    assert set(req["format"]["properties"].keys()) == {"sights", "meal_tip", "notes"}
    assert req["format"]["properties"]["sights"]["minItems"] == 3
    assert "G3091" not in json.dumps(req["messages"], ensure_ascii=False)
    assert response.assembled_sight_plan is True
    call = response.message["tool_calls"][0]
    assert call["function"]["name"] == "local__submit_answer"
    args = json.loads(call["function"]["arguments"])
    coerced, err = validate_and_coerce(args, ITINERARY_SCHEMA)
    assert err is None, err
    Itinerary.model_validate(submission_defaults(coerced, request_text=SUZHOU_QUERY))


def _messages_with_diandian_and_rednote() -> list[dict]:
    msgs = _synthetic_suzhou_research_messages()
    for msg in msgs:
        if msg.get("tool_call_id") == "diandian_1":
            msg["content"] = json.dumps(
                {
                    "ok": True,
                    "tool": "data__diandian_ask",
                    "data": {
                        "answer": (
                            "- **08:30 - 10:30 拙政园**：建议一开园入园，重点打卡小飞虹与远香堂。\n"
                            "- **10:30 - 12:00 苏州博物馆（本馆）**：周一闭馆，请确认日期。\n"
                            "- **12:00 - 14:00 平江路历史街区**：主街人多，可拐入大儒巷、体验手摇船或评弹。\n"
                            "- **14:30 - 16:30 文艺小巷或双塔市集**：推荐去双塔市集或十全街，尝试苏式焖肉面、生煎。\n"
                            "- **17:30 - 20:00 七里山塘**：傍晚看红灯笼夜景。\n"
                            "避坑提醒：勿信街边拉客三轮车和黑车，苏州博物馆必须提前7天预约。"
                        ),
                        "sources": [
                            {
                                "note_id": "0123456789abcdef01234563",
                                "note_identity": "note:0123456789abcdef01234563",
                                "title": "苏州平江路与双塔市集攻略",
                                "url": "https://www.xiaohongshu.com/explore/0123456789abcdef01234563",
                            }
                        ],
                    },
                },
                ensure_ascii=False,
            )
    msgs.extend(
        _tool_turn(
            "xhs_search_1",
            "rednote__search_notes",
            {"keywords": "苏州 一日游 拙政园 平江路"},
            {
                "ok": True,
                "tool": "rednote__search_notes",
                # Runtime _project_search_items list shape
                "data": [
                    {
                        "title": "苏州一日游不走回头路：拙政园+平江路+双塔市集",
                        "snippet": "推荐双塔市集吃海棠糕与哑巴生煎，平江路支巷听评弹超舒服",
                        "url": "https://www.xiaohongshu.com/explore/0123456789abcdef01234563",
                        "note_id": "0123456789abcdef01234563",
                    }
                ],
            },
        )
    )
    note_body = (
        "拙政园建议早上八点半开园就进去逛小飞虹，平江路一定要走大儒巷支巷，"
        "还可以去双塔市集尝尝苏式焖肉面和生煎。记住苏州博物馆周一闭馆需要提前七天在公众号实名预约，"
        "车站门口别坐拉客三轮车以免被绕路宰客。"
    )
    msgs.extend(
        _tool_turn(
            "xhs_detail_1",
            "rednote__get_note_content",
            {"url": "https://www.xiaohongshu.com/explore/0123456789abcdef01234563"},
            {
                "ok": True,
                "tool": "rednote__get_note_content",
                # Runtime public_detail_result stringified JSON shape
                "data": json.dumps(
                    {
                        "note_id": "0123456789abcdef01234563",
                        "url": "https://www.xiaohongshu.com/explore/0123456789abcdef01234563",
                        "title": "苏州一日游不走回头路",
                        "content": note_body,
                    },
                    ensure_ascii=False,
                ),
            },
        )
    )
    return msgs


def test_compact_inspiration_text_extracts_diandian_and_rednote_list_and_string_shapes():
    msgs = _messages_with_diandian_and_rednote()
    text = _compact_inspiration_text(msgs)
    assert "【参考游览建议（点点）】" in text
    assert "【参考攻略摘录（小红书搜索与正文）】" in text
    assert "拙政园" in text and "双塔市集" in text
    assert "海棠糕" in text
    assert "苏州博物馆周一闭馆" in text

    ctx = supports_single_day_rail_assembly(SUZHOU_QUERY, msgs)
    assert ctx is not None
    prompt_msgs = build_sight_plan_messages(msgs, ctx)
    user_prompt = prompt_msgs[-1]["content"]
    assert "点点与小红书推荐的顺路候选景点" in user_prompt
    assert "苏式焖肉面" in user_prompt


def test_extract_guide_candidate_sights_ranks_monday_open_pois_and_rejects_generic_terms():
    msgs = _messages_with_diandian_and_rednote()
    ctx = supports_single_day_rail_assembly(SUZHOU_QUERY, msgs)
    assert ctx is not None  # 2026-11-23 is Monday

    candidates = extract_guide_candidate_sights(msgs, ctx)
    assert "双塔市集" in candidates
    assert "七里山塘" in candidates
    for non_poi in ("评弹", "手摇船", "文艺小巷", "拙政园", "平江路"):
        assert non_poi not in candidates
    if "苏州博物馆（本馆）" in candidates or "苏州博物馆" in candidates:
        mus_idx = next(i for i, c in enumerate(candidates) if "博物馆" in c)
        assert candidates.index("双塔市集") < mus_idx


def test_normalize_sight_choices_and_meal_tip_auto_fill_and_avoid_body_overlap():
    from scripts.evaluation.rednote_privacy import _database_body_overlap

    msgs = _messages_with_diandian_and_rednote()
    ctx = supports_single_day_rail_assembly(SUZHOU_QUERY, msgs)
    assert ctx is not None

    verbatim_body = (
        "拙政园建议早上八点半开园就进去逛小飞虹，平江路一定要走大儒巷支巷，"
        "还可以去双塔市集尝尝苏式焖肉面和生煎。记住苏州博物馆周一闭馆需要提前七天在公众号实名预约，"
        "车站门口别坐拉客三轮车以免被绕路宰客。"
    )
    provisional = assemble_provisional_single_day_rail(
        {
            "sights": [
                {"name": "拙政园", "tips": verbatim_body},
                {"name": "平江路", "tips": "从拙政园步行约15分钟可达，深入大儒巷体验评弹"},
            ],
            "meal_tip": verbatim_body,
            "notes": [
                "拙政园周一通常闭馆，需提前确认开园状态",
                verbatim_body,
            ],
        },
        ctx,
        msgs,
    )
    items = provisional["days"][0]["items"]
    sight_titles = [item["title"] for item in items if item["kind"] == "attraction"]
    assert len(sight_titles) == 3
    assert sight_titles[:2] == ["拙政园", "平江路"]
    assert sight_titles[2] in {"双塔市集", "七里山塘", "十全街"}

    pingjiang_tip = next(item["tips"] for item in items if item["title"] == "平江路")
    assert "步行" not in pingjiang_tip and "耗时" not in pingjiang_tip

    lunch = next(item for item in items if item["kind"] == "meal")
    assert any(food in lunch["tips"] for food in ("焖肉面", "生煎", "苏式"))
    assert "现场按口味自选" in lunch["tips"]

    assert not any("拙政园周一通常闭馆" in note for note in provisional["unconfirmed"])
    all_texts = [
        *(str(item.get("tips") or "") for item in items),
        *(str(note) for note in provisional["unconfirmed"]),
    ]
    assert all(not _database_body_overlap(text, [verbatim_body]) for text in all_texts)


@pytest.mark.asyncio
async def test_finalize_assembled_single_day_rail_preserves_guide_meal_tip():
    from agent.maps.enrichment import complete_map_evidence

    msgs = _messages_with_diandian_and_rednote()
    ctx = supports_single_day_rail_assembly(SUZHOU_QUERY, msgs)
    assert ctx is not None

    custom_meal_tip = normalize_meal_tip(
        {"meal_tip": "可顺路品尝苏式焖肉面与哑巴生煎；不指定具体餐厅或报价，现场按口味自选。"},
        ctx,
        msgs,
    )
    provisional = assemble_provisional_single_day_rail(
        {
            "sights": [
                {"name": "拙政园", "tips": "建议早入园逛小飞虹，提前在公众号预约"},
                {"name": "平江路", "tips": "走大儒巷支巷避开主街人流，可听评弹"},
                {"name": "双塔市集", "tips": "体验苏式市井小吃与文创摊位"},
            ],
            "meal_tip": custom_meal_tip,
            "notes": ["拙政园须提前线上预约"],
        },
        ctx,
        msgs,
    )
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map_execute(_synthetic_map_results()))
    mapped, _ = drop_unlocated_optional_sights(mapped, SUZHOU_QUERY)
    assembled = finalize_assembled_single_day_rail(mapped, query=SUZHOU_QUERY, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)
    assert issues == [], issues
    lunch = next(item for item in finalized["days"][0]["items"] if item["kind"] == "meal")
    assert "焖肉面" in lunch["tips"] or "哑巴生煎" in lunch["tips"]
    assert "现场按口味自选" in lunch["tips"]


def test_polish_booking_target_early_ordering_and_meal_place_consistency():
    msgs = _messages_with_diandian_and_rednote()
    ctx = supports_single_day_rail_assembly(SUZHOU_QUERY, msgs)
    assert ctx is not None

    # Simulate Run 1 drift: 4B dropped 平江路, put 西园寺 ("无需预约") first, 拙政园 ("赶早") later,
    # and referenced replaced 留园 in meal_tip.
    provisional = assemble_provisional_single_day_rail(
        {
            "sights": [
                {"name": "西园寺", "tips": "无需预约，现场购票即可入园，适合喂猫和吃素面"},
                {"name": "留园", "tips": "逛冠云峰等江南园林造景"},
                {"name": "拙政园", "tips": "建议赶早入园避开人流，重点看小飞虹"},
            ],
            "meal_tip": "可在留园附近尝苏式焖肉面与生煎，现场按口味自选。",
            "notes": [],
        },
        ctx,
        msgs,
    )
    items = provisional["days"][0]["items"]
    attractions = [item for item in items if item["kind"] == "attraction"]
    # Early-entry 拙政园 moves to slot 0, and replaced 平江路 gets a guide-backed tip.
    assert attractions[0]["title"] == "拙政园"
    pingjiang = next(item for item in attractions if item["title"] == "平江路")
    assert any(k in pingjiang["tips"] for k in ("大儒巷", "支巷", "手摇船", "评弹"))
    # Booking reminder targets 拙政园 rather than no-booking 西园寺.
    booking_notes = [n for n in provisional["unconfirmed"] if "提前线上实名预约" in n]
    assert booking_notes and "拙政园" in booking_notes[0] and "西园寺" not in booking_notes[0]
    # Unscheduled 留园 is stripped out of meal_tip.
    lunch = next(item for item in items if item["kind"] == "meal")
    assert "留园" not in lunch["tips"]
    assert "现场按口味自选" in lunch["tips"]


def _build_city_map_results(
    city: str,
    places: dict[str, tuple[str, str, str]],
    routes: list[tuple[str, str, str, int, int, float | None, str, str, str, int]],
) -> dict[tuple[str, tuple[tuple[str, str], ...]], dict]:
    table: dict[tuple[str, tuple[tuple[str, str], ...]], dict] = {}
    for address, (poi_id, name, location) in places.items():
        key = ("data__amap_geocode", tuple(sorted({"address": address, "city": city}.items())))
        table[key] = {
            "ok": True,
            "tool": "data__amap_geocode",
            "data": [
                {
                    "id": poi_id,
                    "name": name,
                    "formatted_address": f"{city}市{name}",
                    "location": location,
                    "level": "兴趣点",
                    "type": "交通设施服务;火车站;火车站" if "站" in name else "风景名胜;风景名胜;国家级景点",
                }
            ],
            "meta": {"provider_id": "amap_web"},
        }
    for origin, dest, mode, dur_s, dist_m, fare, line_name, dep_stop, arr_stop, walk_m in routes:
        args = {"origin": origin, "destination": dest, "mode": mode, "city": city}
        key = ("data__amap_route", tuple(sorted((k, str(v)) for k, v in args.items())))
        if mode == "walking":
            route_entry = {
                "duration_s": str(dur_s),
                "distance_m": str(dist_m),
                "steps": [{"instruction": line_name, "distance_m": str(dist_m), "duration_s": str(dur_s)}],
                "geometry": f"{origin};{dest}",
            }
        else:
            route_entry = {
                "duration_s": str(dur_s),
                "distance_m": str(dist_m),
                "walking_distance_m": str(walk_m),
                "fare_cny": str(fare),
                "segments": [
                    {
                        "buslines": [
                            {
                                "name": line_name,
                                "departure_stop": dep_stop,
                                "arrival_stop": arr_stop,
                            }
                        ]
                    }
                ],
                "geometry": f"{origin};{dest}",
            }
        table[key] = {
            "ok": True,
            "tool": "data__amap_route",
            "data": {"mode": mode, "routes": [route_entry]},
            "meta": {"provider_id": "amap_web"},
        }
    return table


def _synthetic_hangzhou_2d_messages() -> tuple[str, list[dict]]:
    query = (
        "2026年11月21日至2026年11月22日，从上海去杭州玩2天，3名成人含两位65岁长辈，总预算5000元，"
        "含往返铁路和1晚住宿。想去西湖和孤山，不爬山，每天步行不超过4公里、午间休息。"
        "每天只安排2至3个景点。"
    )
    out_rows = [
        {
            "start_date": "2026-11-21",
            "arrive_date": "2026-11-21",
            "start_train_code": "G7505",
            "from_station": "上海虹桥",
            "to_station": "杭州东",
            "start_time": "08:30",
            "arrive_time": "09:20",
            "lishi": "00:50",
            "prices": [{"seat_name": "二等座", "num": "有", "price": 73.0}],
        }
    ]
    ret_rows = [
        {
            "start_date": "2026-11-22",
            "arrive_date": "2026-11-22",
            "start_train_code": "G7528",
            "from_station": "杭州东",
            "to_station": "上海虹桥",
            "start_time": "17:30",
            "arrive_time": "18:20",
            "lishi": "00:50",
            "prices": [{"seat_name": "二等座", "num": "有", "price": 73.0}],
        }
    ]
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_tool_turn(
            "w_hz_2d",
            "open_meteo__weather_forecast",
            {"latitude": 30.27, "longitude": 120.15, "start_date": "2026-11-21", "end_date": "2026-11-22", "timezone": "Asia/Shanghai"},
            {
                "ok": True,
                "tool": "open_meteo__weather_forecast",
                "data": {
                    "daily": {
                        "time": ["2026-11-21", "2026-11-22"],
                        "weather_code": [2, 3],
                        "temperature_2m_min": [11.0, 10.5],
                        "temperature_2m_max": [18.0, 17.5],
                        "precipitation_sum": [0.0, 0.0],
                    }
                },
            },
        ),
        *_tool_turn(
            "rail_hz_out",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "杭州"},
            {"ok": True, "tool": "rail__get-tickets", "data": out_rows},
        ),
        *_tool_turn(
            "rail_hz_ret",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "杭州", "toStation": "上海"},
            {"ok": True, "tool": "rail__get-tickets", "data": ret_rows},
        ),
        *_tool_turn(
            "dd_hz",
            "data__diandian_ask",
            {"question": "杭州2天老人不爬山攻略"},
            {
                "ok": True,
                "tool": "data__diandian_ask",
                "data": {"answer": "可平缓漫步西湖、孤山、河坊街、南宋御街、小河直街，避免宝石山和雷峰塔登高，午后留茶馆休息并品尝片儿川、定胜糕。"},
            },
        ),
        *_tool_turn(
            "rn_hz",
            "rednote__search_notes",
            {"keywords": "杭州 老人 平缓 2天"},
            {
                "ok": True,
                "tool": "rednote__search_notes",
                "data": {
                    "results": [
                        {
                            "noteId": "hz1",
                            "title": "杭州长辈不爬山路线",
                            "snippet": "推荐西湖、孤山、河坊街、南宋御街、小河直街；三潭印月与宝石山步行和台阶较多。",
                        }
                    ]
                },
            },
        ),
    ]
    return query, msgs


def _synthetic_chengdu_2d_messages() -> tuple[str, list[dict]]:
    query = (
        "2026年11月24日至2026年11月25日，从重庆去成都玩2天，2名成人和1名8岁儿童共3人，总预算4000元，"
        "含往返铁路、1晚住宿和门票，想去熊猫基地、人民公园，避免早晚长距离接驳，儿童优惠不确定须标待确认。"
        "每天只安排2至3个景点。"
    )
    out_rows = [
        {
            "start_date": "2026-11-24",
            "arrive_date": "2026-11-24",
            "start_train_code": "G8510",
            "from_station": "重庆北",
            "to_station": "成都东",
            "start_time": "09:20",
            "arrive_time": "10:45",
            "lishi": "01:25",
            "prices": [{"seat_name": "二等座", "num": "有", "price": 154.0}],
        }
    ]
    ret_rows = [
        {
            "start_date": "2026-11-25",
            "arrive_date": "2026-11-25",
            "start_train_code": "G8525",
            "from_station": "成都东",
            "to_station": "重庆北",
            "start_time": "17:30",
            "arrive_time": "18:55",
            "lishi": "01:25",
            "prices": [{"seat_name": "二等座", "num": "有", "price": 154.0}],
        }
    ]
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_tool_turn(
            "w_cd_2d",
            "open_meteo__weather_forecast",
            {"latitude": 30.65, "longitude": 104.06, "start_date": "2026-11-24", "end_date": "2026-11-25", "timezone": "Asia/Shanghai"},
            {
                "ok": True,
                "tool": "open_meteo__weather_forecast",
                "data": {
                    "daily": {
                        "time": ["2026-11-24", "2026-11-25"],
                        "weather_code": [3, 2],
                        "temperature_2m_min": [9.0, 9.5],
                        "temperature_2m_max": [16.0, 17.0],
                        "precipitation_sum": [0.0, 0.0],
                    }
                },
            },
        ),
        *_tool_turn(
            "rail_cd_out",
            "rail__get-tickets",
            {"date": "2026-11-24", "fromStation": "重庆", "toStation": "成都"},
            {"ok": True, "tool": "rail__get-tickets", "data": out_rows},
        ),
        *_tool_turn(
            "rail_cd_ret",
            "rail__get-tickets",
            {"date": "2026-11-25", "fromStation": "成都", "toStation": "重庆"},
            {"ok": True, "tool": "rail__get-tickets", "data": ret_rows},
        ),
        *_tool_turn(
            "dd_cd",
            "data__diandian_ask",
            {"question": "成都亲子2日游"},
            {
                "ok": True,
                "tool": "data__diandian_ask",
                "data": {"answer": "第一天可逛人民公园鹤鸣茶社、宽窄巷子、锦里，第二天赶早去熊猫基地看大熊猫，可顺路吃钟水饺和蛋烘糕。"},
            },
        ),
    ]
    return query, msgs


def test_supports_deterministic_assembly_local_no_rail_and_multi_day_rail():
    local_query = (
        "出发地是杭州。想在杭州玩。补充：2026年11月24日，从杭州在杭州玩1天，1名成人，总预算1000元，"
        "想去西湖和孤山，公共交通为主，每天推荐2至3个景点。"
    )
    local_msgs = [
        {"role": "user", "name": "user_request", "content": local_query},
        *_tool_turn(
            "w_hz_local",
            "open_meteo__weather_forecast",
            {"latitude": 30.27, "longitude": 120.15, "start_date": "2026-11-24", "end_date": "2026-11-24", "timezone": "Asia/Shanghai"},
            {
                "ok": True,
                "tool": "open_meteo__weather_forecast",
                "data": {"daily": {"time": ["2026-11-24"], "weather_code": [2], "temperature_2m_min": [9.0], "temperature_2m_max": [17.0], "precipitation_sum": [0.0]}},
            },
        ),
    ]
    local_ctx = supports_deterministic_assembly(local_query, local_msgs)
    assert local_ctx is not None
    assert local_ctx.outbound is None and local_ctx.returning is None
    assert local_ctx.dates == ("2026-11-24",)
    assert local_ctx.include_lodging is False
    assert local_ctx.required_places == ("西湖", "孤山")

    hz_query, hz_msgs = _synthetic_hangzhou_2d_messages()
    hz_ctx = supports_deterministic_assembly(hz_query, hz_msgs)
    assert hz_ctx is not None
    assert hz_ctx.dates == ("2026-11-21", "2026-11-22")
    assert hz_ctx.outbound is not None and hz_ctx.returning is not None
    assert hz_ctx.include_lodging is True
    assert hz_ctx.walking_limit_m == 4000.0
    assert hz_ctx.no_climbing is True
    assert hz_ctx.avoid_early_late is True
    assert hz_ctx.has_children is False
    assert hz_ctx.rest_minutes == 60

    cd_query, cd_msgs = _synthetic_chengdu_2d_messages()
    cd_ctx = supports_deterministic_assembly(cd_query, cd_msgs)
    assert cd_ctx is not None
    assert cd_ctx.include_lodging is True
    assert cd_ctx.has_children is True
    assert cd_ctx.avoid_early_late is True

    # Reject explicit train code, explicit clock time, missing dates, and prompt-only same-city; allow explicit one-way rail.
    assert supports_deterministic_assembly(hz_query + " 指定乘坐G7505。", hz_msgs) is None
    assert supports_deterministic_assembly(local_query + " 上午09:00进园。", local_msgs) is None
    assert supports_deterministic_assembly("在杭州玩两天", local_msgs) is None
    assert supports_deterministic_assembly(local_query, [{"role": "user", "content": local_query}]) is None
    one_way_query = "2026年11月21日至2026年11月22日，从上海去杭州玩2天，1名成人，不返回上海。"
    one_way_msgs = [{"role": "user", "name": "user_request", "content": one_way_query}, *hz_msgs[1:]]
    one_way_ctx = supports_deterministic_assembly(one_way_query, one_way_msgs)
    assert one_way_ctx is not None
    assert one_way_ctx.is_one_way is True
    assert one_way_ctx.outbound is not None
    assert one_way_ctx.returning is None and one_way_ctx.return_leg is None


@pytest.mark.asyncio
async def test_local_no_rail_full_pipeline_replay():
    from agent.maps.enrichment import complete_map_evidence

    query = (
        "2026年11月24日，从杭州在杭州玩1天，1名成人，总预算1000元，想去西湖和孤山，"
        "公共交通为主。每天推荐2至3个景点。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_tool_turn(
            "w_hz_local",
            "open_meteo__weather_forecast",
            {"latitude": 30.27, "longitude": 120.15, "start_date": "2026-11-24", "end_date": "2026-11-24", "timezone": "Asia/Shanghai"},
            {
                "ok": True,
                "tool": "open_meteo__weather_forecast",
                "data": {"daily": {"time": ["2026-11-24"], "weather_code": [2], "temperature_2m_min": [9.0], "temperature_2m_max": [17.0], "precipitation_sum": [0.0]}},
            },
        ),
        *_tool_turn(
            "dd_local",
            "data__diandian_ask",
            {"question": "杭州西湖孤山1日游"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "上午可逛西湖和孤山，顺路走断桥残雪，中午在附近尝片儿川或葱包烩。"}},
        ),
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    provisional = assemble_provisional_itinerary(
        {
            "sights": [
                {"name": "西湖", "tips": "沿湖平缓漫步，提前查看景区分时段预约提示"},
                {"name": "孤山", "tips": "逛西泠印社及中山公园周边湖岸"},
                {"name": "断桥", "tips": "沿白堤东端平缓观湖景"},
            ],
            "meal_tip": "中午可在周边品尝片儿川与葱包烩；不指定具体餐厅，现场按口味自选。",
            "notes": ["西湖周边部分室内展馆开放及预约以官方公告为准"],
        },
        ctx,
        msgs,
    )
    assert len(provisional["transport"]) == 1
    assert provisional["transport"][0]["mode"] == "self_arranged"
    assert provisional["transport"][0]["status"] == "pending"
    assert provisional["transport"][0]["from_name"] == "杭州市区"
    assert provisional["transport"][0]["to_name"] == "西湖"

    lookup = _build_city_map_results(
        "杭州",
        {
            "西湖": ("B023B06W7R", "西湖", "120.148935,30.242764"),
            "孤山": ("B0FFG7H1K1", "孤山", "120.145630,30.251200"),
            "断桥": ("B023B04N82", "断桥残雪", "120.151412,30.258490"),
        },
        [
            ("120.148935,30.242764", "120.145630,30.251200", "transit", 900, 2200, 2.0, "西湖环线公交", "净寺", "西泠桥", 450),
            ("120.148935,30.242764", "120.145630,30.251200", "walking", 1200, 950, None, "沿苏堤北段步行至孤山", "西湖", "孤山", 950),
            ("120.145630,30.251200", "120.151412,30.258490", "transit", 600, 1200, 2.0, "7路公交", "西泠桥", "断桥", 350),
            ("120.145630,30.251200", "120.151412,30.258490", "walking", 900, 750, None, "沿白堤步行前往断桥", "孤山", "断桥残雪", 750),
        ],
    )
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map_execute(lookup))
    mapped, _ = drop_unlocated_optional_sights(mapped, query)
    mapped, _ = prune_excess_walking_optional_sights(mapped, query=query, messages=work_msgs)
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert issues == [], issues
    assert all(leg.get("mode") != "rail" for leg in finalized.get("transport") or [])
    assert finalized["budget_estimate"]["total_cny"] <= 1000
    assert finalized["days"][0]["weather"] is not None
    checked = check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked
    assert experience_assessment(finalized, query)["status"] == "complete"


@pytest.mark.asyncio
async def test_multi_day_hangzhou_senior_midday_rest_and_no_climb_replay():
    from agent.maps.enrichment import complete_map_evidence

    query, msgs = _synthetic_hangzhou_2d_messages()
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None

    # Distractors 三潭印月 (island long walk), 宝石山 & 雷峰塔 (climbing) must be filtered out;
    # duplicate sights across days must also be prevented.
    provisional = assemble_provisional_itinerary(
        {
            "days": [
                {
                    "day": 1,
                    "sights": [
                        {"name": "宝石山", "tips": "登高俯瞰西湖全景"},
                        {"name": "西湖", "tips": "平缓环湖漫步"},
                        {"name": "三潭印月", "tips": "乘船登岛游览"},
                    ],
                    "meal_tip": "可品尝片儿川，按长辈口味现场自选。",
                },
                {
                    "day": 2,
                    "sights": [
                        {"name": "雷峰塔", "tips": "登塔俯瞰南线"},
                        {"name": "孤山", "tips": "漫步孤山历史街区"},
                        {"name": "河坊街", "tips": "逛老街买定胜糕"},
                    ],
                    "meal_tip": "可在清河坊周边尝杭帮家常菜，现场按口味自选。",
                },
            ],
            "lodging_area": "武林广场地铁站附近全季",
            "notes": ["长辈同行建议穿防滑平底鞋"],
        },
        ctx,
        msgs,
    )
    assert len(provisional["days"]) == 2
    all_titles = [
        item["title"]
        for day in provisional["days"]
        for item in day["items"]
        if item["kind"] == "attraction"
    ]
    assert len(all_titles) == len(set(all_titles))
    assert not any(term in title for title in all_titles for term in ("宝石山", "雷峰塔", "三潭印月"))
    assert "西湖" in all_titles and "孤山" in all_titles

    # Verify both days schedule lunch in 11:00-15:00 and午间休息 >= 60 min inside 12:00-15:00.
    for day in provisional["days"]:
        rest = next(item for item in day["items"] if item["kind"] == "rest")
        assert rest["title"] == "午间休息"
        sh, sm = map(int, rest["time_slot"].split("-")[0].split(":"))
        eh, em = map(int, rest["time_slot"].split("-")[1].split(":"))
        assert sh * 60 + sm >= 12 * 60 and eh * 60 + em <= 15 * 60
        assert (eh * 60 + em) - (sh * 60 + sm) >= 60

    budget_lines = provisional["budget_estimate"]["breakdown"]
    lodging_line = next(line for line in budget_lines if line["applies_to"] == "住宿")
    assert lodging_line["unit"] == "间夜" and lodging_line["quantity"] == 2.0
    assert provisional["budget_estimate"]["total_cny"] <= 5000
    assert any("住宿酒店尚未预订" in note and "全季" not in note for note in provisional["unconfirmed"])

    # Verify prune_excess_walking_optional_sights drops excess-walking optional sight on an exceeded day
    # using real Amap tool evidence mapped via complete_map_evidence.
    exceeded_probe = deepcopy(provisional)
    exceeded_probe["days"][1]["items"][-1]["time_slot"] = "13:30-15:00"
    exceeded_probe["days"][1]["items"][-1]["duration_min"] = 90
    exceeded_probe["days"][1]["items"].append(
        {
            "time_slot": "16:00-17:00",
            "title": "小河直街",
            "kind": "attraction",
            "duration_min": 60,
            "geo": None,
            "place_ids": [],
            "fixed_time": False,
            "tips": "运河老街",
            "source": {"kind": "inference", "tool": None, "retrieved_at": None, "confidence": 0.7, "note": None},
        }
    )
    excess_places = {
        "杭州东站": ("B023B06422", "杭州东站", "120.213100,30.291000"),
        "杭州东": ("B023B06422", "杭州东站", "120.213100,30.291000"),
        "西湖": ("B023B06W7R", "西湖", "120.148935,30.242764"),
        "孤山": ("B0FFG7H1K1", "孤山", "120.145630,30.251200"),
        "河坊街": ("B023B05827", "河坊街", "120.168670,30.239890"),
        "南宋御街": ("B0FFG8Q111", "南宋御街", "120.171200,30.242500"),
        "小河直街": ("B0FFG99999", "小河直街", "120.138123,30.312456"),
    }
    excess_routes = [
        ("120.213100,30.291000", "120.148935,30.242764", "transit", 1800, 9800, 4.0, "地铁1号线", "火车东站", "龙翔桥", 500),
        ("120.148935,30.242764", "120.168670,30.239890", "transit", 900, 2400, 2.0, "4路公交", "净寺", "清河坊", 400),
        ("120.145630,30.251200", "120.168670,30.239890", "transit", 1100, 3400, 2.0, "7路公交", "西泠桥", "河坊街", 450),
        ("120.145630,30.251200", "120.171200,30.242500", "transit", 1200, 3800, 2.0, "地铁1号线", "凤起路", "定安路", 500),
        ("120.148935,30.242764", "120.171200,30.242500", "transit", 900, 2600, 2.0, "地铁1号线", "龙翔桥", "定安路", 400),
        ("120.168670,30.239890", "120.145630,30.251200", "transit", 1100, 3400, 2.0, "7路公交", "河坊街", "西泠桥", 450),
        ("120.168670,30.239890", "120.138123,30.312456", "transit", 2100, 9500, 3.0, "地铁5号线", "江城路", "大运河", 4600),
        ("120.171200,30.242500", "120.138123,30.312456", "transit", 2100, 9500, 3.0, "地铁5号线", "江城路", "大运河", 4600),
        ("120.145630,30.251200", "120.138123,30.312456", "transit", 2100, 9500, 3.0, "地铁5号线", "凤起路", "大运河", 4600),
        ("120.138123,30.312456", "120.213100,30.291000", "transit", 2200, 10200, 4.0, "地铁5号线转1号线", "大运河", "火车东站", 500),
    ]
    excess_msgs = deepcopy(msgs)
    excess_mapped = await complete_map_evidence(
        exceeded_probe, excess_msgs, _replay_map_execute(_build_city_map_results("杭州", excess_places, excess_routes))
    )
    pruned_probe, did_prune = prune_excess_walking_optional_sights(
        excess_mapped, query=query, messages=excess_msgs
    )
    assert did_prune is True
    day1_sights = [it["title"] for it in pruned_probe["days"][1]["items"] if it["kind"] == "attraction"]
    assert "小河直街" not in day1_sights and "孤山" in day1_sights

    # Full pipeline completion + finalization on 2-day Hangzhou.
    hz_places = {
        "杭州东站": ("B023B06422", "杭州东站", "120.213100,30.291000"),
        "杭州东": ("B023B06422", "杭州东站", "120.213100,30.291000"),
        "西湖": ("B023B06W7R", "西湖", "120.148935,30.242764"),
        "孤山": ("B0FFG7H1K1", "孤山", "120.145630,30.251200"),
        "河坊街": ("B023B05827", "河坊街", "120.168670,30.239890"),
        "南宋御街": ("B0FFG8Q111", "南宋御街", "120.171200,30.242500"),
    }
    hz_routes = [
        ("120.213100,30.291000", "120.148935,30.242764", "transit", 1800, 9800, 4.0, "地铁1号线", "火车东站", "龙翔桥", 500),
        ("120.148935,30.242764", "120.168670,30.239890", "transit", 900, 2400, 2.0, "4路公交", "净寺", "清河坊", 400),
        ("120.145630,30.251200", "120.171200,30.242500", "transit", 1200, 3800, 2.0, "地铁1号线", "凤起路", "定安路", 500),
        ("120.171200,30.242500", "120.213100,30.291000", "transit", 1800, 8200, 4.0, "地铁1号线", "定安路", "火车东站", 450),
        ("120.148935,30.242764", "120.171200,30.242500", "transit", 900, 2600, 2.0, "地铁1号线", "龙翔桥", "定安路", 400),
        ("120.168670,30.239890", "120.213100,30.291000", "transit", 1800, 8200, 4.0, "地铁1号线", "江城路", "火车东站", 450),
        ("120.168670,30.239890", "120.145630,30.251200", "transit", 1100, 3400, 2.0, "7路公交", "河坊街", "西泠桥", 450),
        ("120.145630,30.251200", "120.213100,30.291000", "transit", 1900, 9600, 4.0, "地铁1号线", "凤起路", "火车东站", 500),
    ]
    lookup = _build_city_map_results("杭州", hz_places, hz_routes)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map_execute(lookup))
    mapped, _ = drop_unlocated_optional_sights(mapped, query)
    mapped, _ = prune_excess_walking_optional_sights(mapped, query=query, messages=work_msgs)
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    non_disclosed = [issue for issue in issues if not is_disclosed_issue(issue, finalized)]
    assert non_disclosed == [], non_disclosed
    assert not any(issue.startswith("constraint_exceeded:") for issue in issues)
    checked = check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked
    assert finalized["budget_estimate"]["total_cny"] <= 5000


@pytest.mark.asyncio
async def test_multi_day_chengdu_family_late_arrival_and_child_disclosure():
    from agent.maps.enrichment import complete_map_evidence

    query, msgs = _synthetic_chengdu_2d_messages()
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None

    # Model puts 熊猫基地 on Day 0 despite 10:45 arrival and leaks cross-city 西湖/孤山.
    provisional = assemble_provisional_itinerary(
        {
            "days": [
                {
                    "day": 1,
                    "sights": [
                        {"name": "熊猫基地", "tips": "建议早入园看幼年大熊猫"},
                        {"name": "西湖", "tips": "跨城错误景点"},
                        {"name": "孤山", "tips": "跨城错误景点"},
                    ],
                    "meal_tip": "可尝钟水饺与蛋烘糕，现场按口味自选。",
                },
                {
                    "day": 2,
                    "sights": [
                        {"name": "人民公园", "tips": "喝盖碗茶感受慢生活"},
                        {"name": "宽窄巷子", "tips": "逛老成都巷子与文创"},
                    ],
                    "meal_tip": "可吃川味面点，现场按口味自选。",
                },
            ],
            "lodging_area": "春熙路地铁站周边",
            "notes": [],
        },
        ctx,
        msgs,
    )
    all_titles = [
        item["title"]
        for day in provisional["days"]
        for item in day["items"]
        if item["kind"] == "attraction"
    ]
    assert "西湖" not in all_titles and "孤山" not in all_titles
    day1_sights = [item["title"] for item in provisional["days"][1]["items"] if item["kind"] == "attraction"]
    assert day1_sights[0] == "熊猫基地"
    assert any("儿童" in note for note in provisional["unconfirmed"])

    cd_places = {
        "成都东站": ("B001C809E1", "成都东站", "104.141100,30.629000"),
        "成都东": ("B001C809E1", "成都东站", "104.141100,30.629000"),
        "人民公园": ("B001C7W7P1", "人民公园", "104.056600,30.659400"),
        "宽窄巷子": ("B001C7K2Z1", "宽窄巷子", "104.051800,30.663400"),
        "熊猫基地": ("B001C7P9D1", "成都大熊猫繁育研究基地", "104.146000,30.737600"),
        "锦里": ("B001C7J1L1", "锦里", "104.049300,30.646200"),
    }
    cd_routes = [
        ("104.141100,30.629000", "104.056600,30.659400", "transit", 1800, 10200, 4.0, "地铁2号线", "成都东客站", "人民公园", 400),
        ("104.056600,30.659400", "104.051800,30.663400", "walking", 720, 750, None, "步行前往宽窄巷子", "人民公园", "宽窄巷子", 750),
        ("104.146000,30.737600", "104.051800,30.663400", "transit", 2400, 16500, 5.0, "地铁3号线转4号线", "熊猫大道", "宽窄巷子", 600),
        ("104.146000,30.737600", "104.056600,30.659400", "transit", 2300, 15500, 5.0, "地铁3号线转2号线", "熊猫大道", "人民公园", 550),
        ("104.146000,30.737600", "104.049300,30.646200", "transit", 2700, 18500, 5.0, "地铁3号线", "熊猫大道", "高升桥", 600),
        ("104.049300,30.646200", "104.141100,30.629000", "transit", 2100, 12800, 4.0, "地铁3号线转2号线", "高升桥", "成都东客站", 500),
        ("104.056600,30.659400", "104.141100,30.629000", "transit", 1800, 10200, 4.0, "地铁2号线", "人民公园", "成都东客站", 400),
        ("104.051800,30.663400", "104.141100,30.629000", "transit", 1900, 11200, 4.0, "地铁4号线转2号线", "宽窄巷子", "成都东客站", 450),
    ]
    lookup = _build_city_map_results("成都", cd_places, cd_routes)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map_execute(lookup))
    mapped, _ = drop_unlocated_optional_sights(mapped, query)
    mapped, _ = prune_excess_walking_optional_sights(mapped, query=query, messages=work_msgs)
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)

    assert issues == [], issues
    checked = check_itinerary(finalized, query=query, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked
    assert finalized["budget_estimate"]["total_cny"] <= 4000
    lodging_line = next(line for line in finalized["budget_estimate"]["breakdown"] if line["applies_to"] == "住宿")
    assert lodging_line["unit"] == "间夜" and lodging_line["quantity"] == 2.0
    rail_line = next(line for line in finalized["budget_estimate"]["breakdown"] if line["applies_to"] == "往返交通")
    assert "儿童" in rail_line["basis"]


@pytest.mark.asyncio
async def test_finalize_strips_geometry_mismatched_amap_route_and_deduplicates_remap():
    from agent.maps.enrichment import complete_map_evidence

    assert _clean_sight_name("茶叶博物馆", "杭州") == "中国茶叶博物馆"
    assert _clean_sight_name("丝绸博物馆", "杭州") == "中国丝绸博物馆"

    local_query = (
        "2026年11月24日，从杭州在杭州玩1天，1名成人，总预算1000元，想去西湖和孤山，"
        "公共交通为主。每天推荐2至3个景点。"
    )
    local_msgs = [
        {"role": "user", "name": "user_request", "content": local_query},
        *_tool_turn(
            "w_hz_snap",
            "open_meteo__weather_forecast",
            {"latitude": 30.25, "longitude": 120.14, "start_date": "2026-11-24", "end_date": "2026-11-24", "timezone": "Asia/Shanghai"},
            {
                "ok": True,
                "tool": "open_meteo__weather_forecast",
                "data": {"daily": {"time": ["2026-11-24"], "weather_code": [2], "temperature_2m_min": [6.0], "temperature_2m_max": [15.0], "precipitation_sum": [0.3]}},
            },
        ),
        *_tool_turn(
            "dd_snap",
            "data__diandian_ask",
            {"question": "杭州西湖孤山1日游"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "可游览孤山与西湖，品尝片儿川。"}},
        ),
    ]
    local_ctx = supports_deterministic_assembly(local_query, local_msgs)
    assert local_ctx is not None

    # With 3 locatable sights where 西湖 and 孤山 are adjacent, 河坊街 separates them.
    sep_plan = assemble_provisional_itinerary(
        {
            "sights": [
                {"name": "孤山", "tips": "逛西泠印社与湖岸线"},
                {"name": "西湖", "tips": "环湖漫步欣赏秋景"},
                {"name": "河坊街", "tips": "逛老街历史街区"},
            ],
            "meal_tip": "就近品尝片儿川，现场自选。",
            "notes": [],
        },
        local_ctx,
        local_msgs,
    )
    sep_titles = [it["title"] for it in sep_plan["days"][0]["items"] if it["kind"] == "attraction"]
    assert sep_titles == ["孤山", "河坊街", "西湖"]

    # With unlocated 茶叶博物馆 -> dropped on first pass, re-map must not duplicate 孤山->西湖,
    # and shoreline-snapped geometry drift (454m from lake centroid) must be stripped before finalize_output.
    snap_provisional = assemble_provisional_itinerary(
        {
            "sights": [
                {"name": "孤山", "tips": "游览西泠印社与北山街"},
                {"name": "西湖", "tips": "欣赏西湖秋日风光"},
                {"name": "未定位秘境茶园", "tips": "可选小众点"},
            ],
            "meal_tip": "可在西湖附近尝杭帮菜，现场按口味自选。",
            "notes": [],
        },
        local_ctx,
        local_msgs,
    )
    hz_places = {
        "孤山": ("B0FFG7H1K1", "孤山", "120.142752,30.251897"),
        "西湖": ("B0FFFEDKS3", "西湖", "120.144302,30.246255"),
    }
    lookup = _build_city_map_results(
        "杭州",
        hz_places,
        [("120.142752,30.251897", "120.144302,30.246255", "walking", 249, 311, None, "沿湖岸步行", "孤山", "西湖", 311)],
    )
    snapped_key = (
        "data__amap_route",
        tuple(sorted({"origin": "120.142752,30.251897", "destination": "120.144302,30.246255", "mode": "walking", "city": "杭州"}.items())),
    )
    lookup[snapped_key]["data"]["routes"][0]["geometry"] = "120.142674,30.251827;120.142535,30.250048"

    work_msgs = deepcopy(local_msgs)
    mapped1 = await complete_map_evidence(snap_provisional, work_msgs, _replay_map_execute(lookup))
    cleaned1, dropped = drop_unlocated_optional_sights(mapped1, local_query)
    assert dropped is True
    assert not any((leg.get("source") or {}).get("tool") == "data__amap_route" for leg in cleaned1["transport"])

    mapped2 = await complete_map_evidence(cleaned1, work_msgs, _replay_map_execute(lookup))
    amap_legs = [leg for leg in mapped2["transport"] if (leg.get("source") or {}).get("tool") == "data__amap_route"]
    assert len(amap_legs) == 1

    assembled = finalize_assembled_itinerary(mapped2, query=local_query, messages=work_msgs)
    assert not any((leg.get("source") or {}).get("tool") == "data__amap_route" for leg in assembled["transport"])
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)
    assert issues == [], issues
    gushan_westlake = [
        leg for leg in finalized["transport"]
        if leg["from_name"] == "孤山" and leg["to_name"] == "西湖"
    ]
    assert len(gushan_westlake) == 1 and gushan_westlake[0]["status"] == "self_arranged"
    checked = check_itinerary(finalized, query=local_query, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked

    # Verify 2-day Hangzhou keeps 西湖 and 孤山 on separate days when an optional sight can swap.
    hz_query, hz_msgs = _synthetic_hangzhou_2d_messages()
    hz_ctx = supports_deterministic_assembly(hz_query, hz_msgs)
    assert hz_ctx is not None
    split_plan = assemble_provisional_itinerary(
        {
            "days": [
                {"day": 1, "sights": [{"name": "西湖", "tips": "平缓环湖"}, {"name": "孤山", "tips": "逛西泠印社"}]},
                {"day": 2, "sights": [{"name": "河坊街", "tips": "逛老街"}, {"name": "南宋御街", "tips": "休闲漫步"}]},
            ],
            "lodging_area": "武林广场地铁站附近",
            "notes": [],
        },
        hz_ctx,
        hz_msgs,
    )
    d0_titles = [it["title"] for it in split_plan["days"][0]["items"] if it["kind"] == "attraction"]
    d1_titles = [it["title"] for it in split_plan["days"][1]["items"] if it["kind"] == "attraction"]
    assert not ("西湖" in d0_titles and "孤山" in d0_titles)
    assert not ("西湖" in d1_titles and "孤山" in d1_titles)


@pytest.mark.asyncio
async def test_bucket1_rail_scoring_mixed_seat_and_child_avoid_early_late():
    from agent.maps.enrichment import complete_map_evidence

    shanghai_query = (
        "2026年11月26日至2026年11月27日，从南京去上海玩2天，2名成人带1名8岁儿童共3人，"
        "总预算4500元含往返高铁、1晚住宿和门票。想去外滩和豫园，每日2至3个景点。"
    )
    out_rows = [
        {
            "start_date": "2026-11-26",
            "arrive_date": "2026-11-26",
            "start_train_code": "G7259",
            "from_station": "南京南",
            "to_station": "上海",
            "start_time": "08:55",
            "arrive_time": "09:59",
            "lishi": "01:04",
            "prices": [{"seat_name": "二等座", "num": "有", "price": 167.0}],
        }
    ]
    ret_rows = [
        {
            "start_date": "2026-11-27",
            "arrive_date": "2026-11-27",
            "start_train_code": "G7216",
            "from_station": "上海",
            "to_station": "南京南",
            "start_time": "21:25",
            "arrive_time": "22:59",
            "lishi": "01:34",
            "prices": [{"seat_name": "二等座", "num": "有", "price": 146.0}],
        },
        {
            "start_date": "2026-11-27",
            "arrive_date": "2026-11-27",
            "start_train_code": "G30",
            "from_station": "上海虹桥",
            "to_station": "南京南",
            "start_time": "18:52",
            "arrive_time": "20:00",
            "lishi": "01:08",
            "prices": [
                {"seat_name": "二等座", "num": "有", "price": 162.0},
                {"seat_name": "一等座", "num": "有", "price": 260.0},
            ],
        },
    ]
    msgs = [
        {"role": "user", "name": "user_request", "content": shanghai_query},
        *_tool_turn(
            "w_sh_2d",
            "open_meteo__weather_forecast",
            {"latitude": 31.23, "longitude": 121.47, "start_date": "2026-11-26", "end_date": "2026-11-27", "timezone": "Asia/Shanghai"},
            {"ok": True, "tool": "open_meteo__weather_forecast", "data": {"daily": {"time": ["2026-11-26", "2026-11-27"], "weather_code": [2, 3], "temperature_2m_min": [8.0, 9.0], "temperature_2m_max": [16.0, 17.0], "precipitation_sum": [0.0, 0.0]}}},
        ),
        *_tool_turn(
            "rail_sh_out",
            "rail__get-tickets",
            {"date": "2026-11-26", "fromStation": "南京", "toStation": "上海"},
            {"ok": True, "tool": "rail__get-tickets", "data": out_rows},
        ),
        *_tool_turn(
            "rail_sh_ret",
            "rail__get-tickets",
            {"date": "2026-11-27", "fromStation": "上海", "toStation": "南京"},
            {"ok": True, "tool": "rail__get-tickets", "data": ret_rows},
        ),
        *_tool_turn(
            "dd_sh",
            "data__diandian_ask",
            {"question": "上海亲子2日游"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "可游览豫园、外滩、南京路步行街、陆家嘴，品尝小笼包。"}},
        ),
    ]
    ctx = supports_deterministic_assembly(shanghai_query, msgs)
    assert ctx is not None
    assert ctx.has_children is True and ctx.avoid_early_late is True
    assert ctx.returning is not None and ctx.returning.train_code == "G30"

    # Mixed seat class case (outbound 二等座, return only 一等座) must produce mixed label and validate cleanly.
    ret_first_only_msgs = deepcopy(msgs)
    ret_first_only_msgs[-3]["content"] = json.dumps(
        {
            "ok": True,
            "tool": "rail__get-tickets",
            "data": [
                {
                    "start_date": "2026-11-27",
                    "arrive_date": "2026-11-27",
                    "start_train_code": "G30",
                    "from_station": "上海虹桥",
                    "to_station": "南京南",
                    "start_time": "18:52",
                    "arrive_time": "20:00",
                    "lishi": "01:08",
                    "prices": [{"seat_name": "一等座", "num": "有", "price": 260.0}],
                }
            ],
        },
        ensure_ascii=False,
    )
    pair = select_roundtrip_rail_pair(
        shanghai_query,
        ret_first_only_msgs,
        outbound_date="2026-11-26",
        return_date="2026-11-27",
        origin="南京",
        destination="上海",
        travelers=3,
        avoid_early_late=True,
    )
    assert pair is not None and pair[1].seat == "一等座"
    mixed_ctx = supports_deterministic_assembly(shanghai_query, ret_first_only_msgs)
    assert mixed_ctx is not None
    provisional = assemble_provisional_itinerary(
        {
            "days": [
                {"day": 1, "sights": [{"name": "豫园", "tips": "游览江南园林"}, {"name": "外滩", "tips": "沿江漫步看万国建筑"}]},
                {"day": 2, "sights": [{"name": "南京路步行街", "tips": "逛百年商业街"}, {"name": "陆家嘴", "tips": "欣赏滨江天际线"}]},
            ],
            "lodging_area": "人民广场地铁站附近",
            "notes": [],
        },
        mixed_ctx,
        ret_first_only_msgs,
    )
    rail_line = next(line for line in provisional["budget_estimate"]["breakdown"] if line["applies_to"] == "往返交通")
    assert rail_line["item"] == "往返高铁（二等座/一等座）"

    sh_places = {
        "上海站": ("B00155E111", "上海站", "121.455700,31.249500"),
        "上海": ("B00155E111", "上海站", "121.455700,31.249500"),
        "上海虹桥站": ("B00155E222", "上海虹桥站", "121.320400,31.194100"),
        "上海虹桥": ("B00155E222", "上海虹桥站", "121.320400,31.194100"),
        "豫园": ("B00155E333", "豫园", "121.492200,31.227200"),
        "外滩": ("B00155E444", "外滩", "121.490300,31.239700"),
        "南京路步行街": ("B00155E555", "南京路步行街", "121.479600,31.235500"),
        "陆家嘴": ("B00155E666", "陆家嘴", "121.500800,31.238100"),
    }
    sh_routes = [
        ("121.455700,31.249500", "121.492200,31.227200", "transit", 1500, 5200, 3.0, "地铁1号线转10号线", "上海火车站", "豫园", 450),
        ("121.492200,31.227200", "121.490300,31.239700", "transit", 900, 2100, 2.0, "地铁10号线", "豫园", "南京东路", 500),
        ("121.479600,31.235500", "121.500800,31.238100", "transit", 1200, 3100, 3.0, "地铁2号线", "南京东路", "陆家嘴", 400),
        ("121.500800,31.238100", "121.320400,31.194100", "transit", 2700, 21000, 5.0, "地铁2号线", "陆家嘴", "虹桥火车站", 450),
    ]
    work_msgs = deepcopy(ret_first_only_msgs)
    mapped = await complete_map_evidence(
        provisional, work_msgs, _replay_map_execute(_build_city_map_results("上海", sh_places, sh_routes))
    )
    assembled = finalize_assembled_itinerary(mapped, query=shanghai_query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)
    assert issues == [], issues
    checked = check_itinerary(finalized, query=shanghai_query, messages=work_msgs, require_experience=True)
    assert checked["valid"] is True, checked


@pytest.mark.asyncio
async def test_bucket1_panda_full_name_swap_and_unlocated_optional_replacement():
    from agent.maps.enrichment import complete_map_evidence

    query, msgs = _synthetic_chengdu_2d_messages()
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None

    # Model uses full official name 成都大熊猫繁育研究基地 on Day 0 despite 10:45 arrival,
    # and only puts 1 sight on Day 1 (later filled from guide fallback pool).
    provisional = assemble_provisional_itinerary(
        {
            "days": [
                {
                    "day": 1,
                    "sights": [
                        {"name": "成都大熊猫繁育研究基地", "tips": "建议7:30前抵达看大熊猫幼崽，园内乘观光车"},
                        {"name": "人民公园", "tips": "鹤鸣茶社喝盖碗茶感受慢生活"},
                    ],
                },
                {
                    "day": 2,
                    "sights": [
                        {"name": "武侯祠", "tips": "游览红墙竹影与三国文化馆"},
                    ],
                },
            ],
            "lodging_area": "春熙路地铁站",
            "notes": [],
        },
        ctx,
        msgs,
    )
    day1_sights = [it["title"] for it in provisional["days"][1]["items"] if it["kind"] == "attraction"]
    assert day1_sights[0] == "成都大熊猫繁育研究基地"

    # When a day is already at min_sights=2 and one optional sight fails geocoding (陆家嘴滨江步道),
    # drop_unlocated_optional_sights replaces it with 陆家嘴 so complete_map_evidence succeeds cleanly.
    sh_query = (
        "2026年11月26日，从上海在上海玩1天，1名成人，预算1000元，想去外滩，每日2至3个景点。"
    )
    sh_msgs = [
        {"role": "user", "name": "user_request", "content": sh_query},
        *_tool_turn(
            "w_sh_local",
            "open_meteo__weather_forecast",
            {"latitude": 31.23, "longitude": 121.47, "start_date": "2026-11-26", "end_date": "2026-11-26", "timezone": "Asia/Shanghai"},
            {"ok": True, "tool": "open_meteo__weather_forecast", "data": {"daily": {"time": ["2026-11-26"], "weather_code": [2], "temperature_2m_min": [8.0], "temperature_2m_max": [16.0], "precipitation_sum": [0.0]}}},
        ),
        *_tool_turn(
            "dd_sh_local",
            "data__diandian_ask",
            {"question": "上海1日游"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "推荐外滩和陆家嘴漫步赏江景，尝小笼包。"}},
        ),
    ]
    sh_ctx = supports_deterministic_assembly(sh_query, sh_msgs)
    assert sh_ctx is not None
    sh_prov = assemble_provisional_itinerary(
        {
            "sights": [
                {"name": "外滩", "tips": "漫步万国建筑博览群欣赏江景"},
                {"name": "陆家嘴滨江步道", "tips": "近距离观赏东方明珠等摩天大楼，适合亲子散步"},
            ],
            "notes": [],
        },
        sh_ctx,
        sh_msgs,
    )
    sh_places = {
        "外滩": ("B00155E444", "外滩", "121.490300,31.239700"),
        "陆家嘴": ("B00155E666", "陆家嘴", "121.500800,31.238100"),
    }
    sh_routes = [
        ("121.490300,31.239700", "121.500800,31.238100", "transit", 1000, 2200, 3.0, "地铁2号线", "南京东路", "陆家嘴", 350),
    ]
    work_msgs = deepcopy(sh_msgs)
    lookup = _build_city_map_results("上海", sh_places, sh_routes)
    mapped1 = await complete_map_evidence(sh_prov, work_msgs, _replay_map_execute(lookup))
    replaced, changed = drop_unlocated_optional_sights(mapped1, sh_query, messages=work_msgs)
    assert changed is True
    day0_titles = [it["title"] for it in replaced["days"][0]["items"] if it["kind"] == "attraction"]
    assert day0_titles == ["外滩", "陆家嘴"]
    assert "陆家嘴滨江步道" not in replaced["map_pending"]
    mapped2 = await complete_map_evidence(replaced, work_msgs, _replay_map_execute(lookup))
    assert mapped2["map_pending"] == []

    assert _clean_sight_name("西门入园", "成都") == ""
    gate_msgs = deepcopy(msgs)
    gate_msgs.extend(
        _tool_turn(
            "dd_cd_gate",
            "data__diandian_ask",
            {"question": "熊猫基地攻略"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "熊猫基地从西门入园比南门更好。"}},
        )
    )
    assert "西门入园" not in extract_guide_candidate_sights(gate_msgs, ctx)


def test_bucket1_tip_time_day_sanitization_lodging_and_free_booking():
    hz_query, hz_msgs = _synthetic_hangzhou_2d_messages()
    hz_msgs = deepcopy(hz_msgs)
    hz_msgs.append(
        _tool_turn(
            "dd_hz_book",
            "data__diandian_ask",
            {"question": "杭州预约提醒"},
            {"ok": True, "tool": "data__diandian_ask", "data": {"answer": "部分热门景点需提前在公众号实名预约购票，警惕站点黑车拉客。"}},
        )[1]
    )
    hz_ctx = supports_deterministic_assembly(hz_query, hz_msgs)
    assert hz_ctx is not None

    # lodging_area with trailing period / second clause must trim cleanly without "。一带".
    # Booking reminder must not blame free-open 西湖/孤山.
    provisional = assemble_provisional_itinerary(
        {
            "days": [
                {
                    "day": 1,
                    "sights": [
                        {"name": "虎跑公园", "tips": "适合休闲漫步，注意防滑平路游览"},
                        {"name": "西湖", "tips": "建议7:30前抵达，清晨人少景美；乘观光车环湖，随后游览苏堤"},
                    ],
                },
                {
                    "day": 2,
                    "sights": [
                        {"name": "孤山", "tips": "漫步西泠印社与中山公园感受文化底蕴"},
                        {"name": "南宋御街", "tips": "从虎跑公园附近出发，沿街感受南宋古风商业街"},
                    ],
                },
            ],
            "lodging_area": "凤起路地铁站附近，便于往返各处。",
            "notes": [],
        },
        hz_ctx,
        hz_msgs,
    )
    lodging_notes = [n for n in provisional["unconfirmed"] if "住宿酒店尚未预订" in n]
    assert lodging_notes and "。一带" not in lodging_notes[0]
    assert "凤起路地铁站附近（交通便利" in lodging_notes[0]
    paren_prov = assemble_provisional_itinerary(
        {
            "days": [
                {
                    "day": 1,
                    "sights": [
                        {"name": "虎跑公园", "tips": "适合休闲漫步"},
                        {"name": "西湖", "tips": "漫步湖滨欣赏秋景"},
                    ],
                },
                {
                    "day": 2,
                    "sights": [
                        {"name": "孤山", "tips": "漫步西泠印社"},
                        {"name": "南宋御街", "tips": "沿街游览南宋御街"},
                    ],
                },
            ],
            "lodging_area": "西湖凤起路地铁周边（靠近龙翔桥站）",
            "notes": [],
        },
        hz_ctx,
        hz_msgs,
    )
    paren_lodging = next(n for n in paren_prov["unconfirmed"] if "住宿酒店尚未预订" in n)
    assert "西湖凤起路地铁周边（交通便利" in paren_lodging
    assert "靠近龙翔桥站" not in paren_lodging
    assert paren_lodging.count("（") == paren_lodging.count("）")
    booking_notes = [n for n in provisional["unconfirmed"] if "实名预约" in n]
    assert booking_notes and "西湖" not in booking_notes[0] and "孤山" not in booking_notes[0]

    # Put 虎跑公园 on Day 0, and inject an afternoon 西湖 tip + evening 外滩 tip to test finalization sanitization.
    provisional["days"][0]["items"][-1]["tips"] = "建议7:30前抵达，清晨人少景美；漫步西湖沿岸欣赏秋景。"
    provisional["days"][1]["items"][-1]["tips"] = "从虎跑公园附近出发，漫步南宋御街感受历史街区氛围。"
    provisional["days"][1]["items"][0]["tips"] = "建议傍晚 18:00 后前往，此时灯光亮起，沿湖步行观夜景更佳。"
    finalized = finalize_assembled_itinerary(provisional, query=hz_query, messages=hz_msgs)
    d0_wh = next(it for it in finalized["days"][0]["items"] if it["title"] == "西湖")
    assert "7:30前" not in d0_wh["tips"] and "清晨" not in d0_wh["tips"] and "西湖沿岸" in d0_wh["tips"]
    d1_ns = next(it for it in finalized["days"][1]["items"] if it["title"] == "南宋御街")
    assert "虎跑公园" not in d1_ns["tips"] and "南宋御街" in d1_ns["tips"]
    d1_gs = next(it for it in finalized["days"][1]["items"] if it["title"] == "孤山")
    assert "18:00" not in d1_gs["tips"] and "沿湖步行观夜景更佳" in d1_gs["tips"]
