"""Exercise real planning providers in a separate evaluation run store."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.config import Settings
    from agent.llm.router import ModelRouter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.itinerary.constraints import requested_walking_limit_m
from agent.itinerary.disclosures import (
    budget_overage_disclosed,
    is_disclosed_issue,
    walking_limit_disclosed,
)
from agent.maps.places import (
    _GEOCODE_REJECTION_REASONS,
    activity_place_identities,
    intercity_city_key,
    place_alias_matches,
    place_identity_matches,
    place_name_matches,
)
from agent.planning.messages import user_request_texts
from agent.planning.requests import daily_sight_count_bounds
from scripts.evaluation.rednote_privacy import (  # noqa: F401 - retained evaluation imports
    _REDNOTE_BODY_FIELDS,
    _REDNOTE_SNIPPET_FIELDS,
    _REDNOTE_TOOLS,
    _REDNOTE_URL_PATTERN,
    _body_overlap,
    _call_id,
    _database_body_overlap,
    _detail_argument_identity,
    _event_arguments,
    _message_envelope,
    _optional_note_id,
    _project_artifact_target,
    _public_rednote_url,
    _redact_body_overlaps,
    _redact_external_rednote_artifacts,
    _redact_url,
    _redacted_identity_set,
    _redacted_note_data,
    _rednote_body_texts,
    _rednote_identity_hash,
    _rednote_payload_stats,
    _rednote_scoring_cards,
    _reference_url_matches_identity,
    _restore_artifact_evidence_in_memory,
    _safe_implicit_body_identities,
    _sanitize_persisted_memory_session,
    _sanitize_rednote_events,
    _sanitize_rednote_messages,
    _scrub_nested_persisted,
    _scrub_persisted_string,
)

CASES = [
    ("shanghai", "2026年10月24日至25日，从南京出发去上海，2名成人，总预算3000元。请查天气、往返铁路班次和票价、小红书攻略，安排外滩和城市漫步，所有无法查证的资料明确标为待确认。"),
    ("hangzhou", "2026年10月26日至28日，从上海到杭州，带两位65岁长辈共3人，预算6000元，不爬山，每天步行不超过5公里。请查天气、铁路费用和景区预约来源，安排西湖慢游并标注交通时间。"),
    ("xian", "2026年11月2日至5日，从北京去西安，2人预算8000元。请查铁路班次与票价、天气、小红书正文和兵马俑票务来源；航班未配置时明确说明，远期天气不要冒充实时预报。"),
]

DETAILED_CASES = [
    ("shanghai", "请规划2026年10月24日至25日南京到上海的2天1晚旅行。2名成人，总预算3000元，预算包含往返铁路、住宿、餐饮、市内交通和门票。第一天上午到达、第二天晚间返回，优先二等座和公共交通。想去外滩、豫园、陆家嘴，每个地点单独安排，避免把多个景点写成一个地图点。先查两天逐日天气、往返铁路车次/时刻/席别票价，搜索小红书攻略并尽可能读取正文；保留来源，查询失败注明原因，不编造费用。列出每日活动、接驳时间和备选方案。"),
    ("hangzhou", "请规划2026年10月26日至28日上海往返杭州的3天2晚旅行，共3名成人，其中两位65岁长辈，总预算6000元，包含铁路、两晚住宿、吃饭、市内交通与门票。不要爬山，每天步行不超过5公里，每天午间休息，想去西湖、断桥、孤山，每个地点单独列出。必须先核验目的地坐标、逐日天气、往返二等座车次和票价，查景区预约与小红书慢游经验，能读正文则读正文。费用只把真实票价写成已核验，住宿未报价则标估算；无法量化的步行距离明确待确认。"),
    ("xian", "请规划2026年11月2日至5日北京往返西安的4天3晚行程。2名成人，总预算8000元，希望游览兵马俑、陕西历史博物馆、大雁塔和城墙，每个地点单独安排，给出接驳时间与预约来源。优先比较铁路卧铺与高铁的真实车次、时间和席别票价；航班未配置时明确说明。先核验西安市坐标，天气只查服务覆盖日期，超出日期逐天写待确认。搜索小红书博物馆/兵马俑经验并尝试正文。列出预算分项、来源和失败项；禁止猜测坐标，禁止重复查询同一日期或把参考气候当成天气预报。"),
]


def evaluation_profile(args: argparse.Namespace, router: ModelRouter, settings: Settings) -> str:
    profile = args.model_profile or ("ollama-qwen3.5-4b" if args.local_only else "openai-gpt")
    if args.local_only:
        selected = router.profiles.get(profile)
        if selected is None or selected.provider != "ollama":
            raise ValueError("--local-only requires an Ollama model profile")
        settings.model_fallback_enabled = False
    else:
        selected = router.profiles.get(profile)
        if selected is not None and selected.provider != "ollama":
            settings.model_fallback_enabled = False
            os.environ["AGENT_LLM_GATEWAY_ENABLED"] = "0"
    return profile


async def preflight_local_model(router: ModelRouter, profile_id: str) -> None:
    """Fail before any run is submitted when the selected local model is unavailable."""
    import httpx

    profile = router.profiles.get(profile_id)
    if profile is None or profile.provider != "ollama":
        raise ValueError(f"评测档案 {profile_id} 不是可用的 Ollama 本地模型档案")
    base_url = router._credentials(profile)[0].rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=2.0, trust_env=False) as client:
            response = await client.get(f"{base_url}/api/tags")
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError) as error:
        raise RuntimeError(
            f"Ollama 预检失败：无法连接 {base_url}；请先启动本地 Ollama 服务。"
        ) from error
    models = payload.get("models") if isinstance(payload, dict) else None
    installed = {
        str(row.get("name") or row.get("model") or "")
        for row in models or [] if isinstance(row, dict)
    }
    target = profile.model
    if target not in installed and f"{target}:latest" not in installed:
        raise RuntimeError(
            f"Ollama 预检失败：目标模型 {target} 未安装；请安装该模型后重新运行评测。"
        )


def actual_num_ctx(events: list[dict]) -> int | None:
    values = [
        event.get("num_ctx") for event in events
        if event.get("event") == "llm_attempt"
        and event.get("stage") == "ollama_request_start"
        and isinstance(event.get("num_ctx"), int)
        and not isinstance(event.get("num_ctx"), bool)
    ]
    return values[-1] if values else None


def actual_num_predict_counts(events: list[dict]) -> dict[str, int]:
    values = [
        event.get("num_predict") for event in events
        if event.get("event") == "llm_attempt"
        and event.get("stage") == "ollama_request_start"
        and isinstance(event.get("num_predict"), int)
        and not isinstance(event.get("num_predict"), bool)
    ]
    return {
        str(value): count
        for value, count in sorted(Counter(values).items())
    }


def persist_termination(
    output: Path, report: dict, error: BaseException, *, active_case: str | None,
    active_turn: int | None, source_snapshot_valid: bool,
) -> None:
    report["termination"] = {
        "reason": "interrupted" if isinstance(error, (KeyboardInterrupt, asyncio.CancelledError)) else "exception",
        "exception_type": type(error).__name__,
        "active_case": active_case,
        "active_turn": active_turn,
        "active_turn_state": "in_progress" if active_case is not None else "not_started",
        "completed_turns": sum(len(case["turns"]) for case in report["cases"]),
        "source_snapshot_valid": source_snapshot_valid,
    }
    (output / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_suite(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Suite must contain a non-empty list")
    identifiers = set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str):
            raise TypeError("Each case needs a string id")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", case["id"]):
            raise ValueError("Case id must be a safe filename and session suffix")
        if case["id"] in identifiers:
            raise ValueError("Duplicate case id")
        identifiers.add(case["id"])
        if not isinstance(case.get("turns"), list) or not case["turns"]:
            raise ValueError("Each case needs turns")
        for turn in case["turns"]:
            if not isinstance(turn, dict):
                raise TypeError("Each turn must be an object")
            if not isinstance(turn.get("query"), str) or not turn["query"].strip():
                raise ValueError("Each turn needs a non-empty query")
    return cases


GUARD_CUT_STATUSES = frozenset({"max_steps", "loop_detected", "replan_limit"})
_UNPLANNED_KINDS = frozenset({"meal", "rest", "stay", "hotel", "transport"})


def _recoverable_itinerary(result: dict) -> bool:
    """Describe a trip delivered after a guard cut, never promote it to a pass.

    A missing issue list is not evidence of a clean run, and one populated day
    does not make a complete trip: every day needs a real activity and the dates
    must be contiguous and match the requested span.
    """
    issues = result.get("issues")
    if not isinstance(issues, list) or issues:
        return False
    itinerary = result.get("itinerary") or {}
    days = itinerary.get("days")
    if not isinstance(days, list) or not days:
        return False
    from agent.maps.places import activity_places

    dates = []
    for day in days:
        if not isinstance(day, dict):
            return False
        if not any(
            isinstance(item, dict)
            and isinstance(item.get("title"), str)
            and str(item.get("kind") or "activity") not in _UNPLANNED_KINDS
            and bool(activity_places(item["title"], str(item.get("kind") or "activity")))
            for item in day.get("items") or []
        ):
            return False
        try:
            dates.append(date.fromisoformat(str(day.get("date"))))
        except ValueError:
            return False
    if any(current - previous != timedelta(days=1) for previous, current in pairwise(dates)):
        return False
    summary = itinerary.get("request_summary") or {}
    try:
        start = date.fromisoformat(str(summary["start_date"]))
        end = date.fromisoformat(str(summary["end_date"]))
    except (KeyError, ValueError):
        return False
    return dates[0] == start and dates[-1] == end and (end - start).days + 1 == len(days)


def _expected_city_segment_ranges(expected: dict) -> list[tuple[str, str, str]]:
    """Expand ``expected.city_segments`` into ``[(city, start_date, end_date), ...]``."""
    raw_segments = expected.get("city_segments")
    raw_start = expected.get("start_date")
    if not isinstance(raw_segments, list) or not raw_segments or not isinstance(raw_start, str):
        return []
    try:
        cursor = date.fromisoformat(raw_start)
    except ValueError:
        return []
    ranges: list[tuple[str, str, str]] = []
    for seg in raw_segments:
        if not isinstance(seg, dict):
            return []
        city = str(seg.get("city") or "").strip()
        days = seg.get("days")
        if not city or isinstance(days, bool) or not isinstance(days, int) or days < 1:
            return []
        seg_start = cursor
        seg_end = cursor + timedelta(days=days - 1)
        ranges.append((city, seg_start.isoformat(), seg_end.isoformat()))
        cursor = seg_end + timedelta(days=1)
    return ranges


def _expected_rail_routes(expected: dict) -> list[tuple[str, str, str]]:
    """Build expected intercity rail legs from city_segments, one_way, or legacy origin/dest."""
    explicit_routes = expected.get("rail_routes")
    if isinstance(explicit_routes, list) and explicit_routes:
        routes: list[tuple[str, str, str]] = []
        for row in explicit_routes:
            if isinstance(row, dict):
                f_city = str(row.get("from") or row.get("from_city") or "").strip()
                t_city = str(row.get("to") or row.get("to_city") or "").strip()
                t_date = str(row.get("date") or "").strip()
            elif isinstance(row, (list, tuple)) and len(row) == 3:
                f_city, t_city, t_date = (str(x or "").strip() for x in row)
            else:
                continue
            if f_city and t_city and t_date and (f_city, t_city, t_date) not in routes:
                routes.append((f_city, t_city, t_date))
        if routes:
            return routes

    one_way = bool(expected.get("one_way"))
    origin = str(expected.get("origin") or "").strip()
    seg_ranges = _expected_city_segment_ranges(expected)
    if len(seg_ranges) >= 2:
        routes = []
        first_city, first_start, _ = seg_ranges[0]
        if origin and intercity_city_key(origin) != intercity_city_key(first_city):
            routes.append((origin, first_city, first_start))
        for (city_a, _, _), (city_b, start_b, _) in pairwise(seg_ranges):
            if intercity_city_key(city_a) != intercity_city_key(city_b):
                leg = (city_a, city_b, start_b)
                if leg not in routes:
                    routes.append(leg)
        last_city, _, last_end = seg_ranges[-1]
        end_date = str(expected.get("end_date") or last_end).strip()
        if (
            not one_way
            and origin
            and end_date
            and intercity_city_key(last_city) != intercity_city_key(origin)
        ):
            ret_leg = (last_city, origin, end_date)
            if ret_leg not in routes:
                routes.append(ret_leg)
        return routes

    destination = str(expected.get("destination") or "").strip()
    start_date = str(expected.get("start_date") or "").strip()
    end_date = str(expected.get("end_date") or "").strip()
    routes = []
    if origin and destination and start_date:
        routes.append((origin, destination, start_date))
    if not one_way and origin and destination and end_date:
        routes.append((destination, origin, end_date))
    return routes


def _rail_arg_matches_city(station_arg: Any, expected_city: str) -> bool:
    text = str(station_arg or "").strip()
    if not text or not expected_city:
        return False
    if expected_city in text:
        return True
    arg_key = intercity_city_key(text)
    exp_key = intercity_city_key(expected_city)
    return bool(arg_key and exp_key and arg_key == exp_key)


_RAIL_GAP_NOTE_RE = re.compile(r"铁路待确认|车次与票价待核验|班次与票价暂未核验|铁路班次与票价")
_TRAIN_CODE_RE = re.compile(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", re.IGNORECASE)


def _disclosed_intercity_rail_gap_keys(itinerary: dict) -> set[tuple[int | None, str, str]]:
    """Return ``(day_index, from_city_key, to_city_key)`` keys for honestly disclosed rail gaps."""
    notes = [str(n) for n in (itinerary.get("unconfirmed") or []) if isinstance(n, str)]
    gap_notes = [n for n in notes if _RAIL_GAP_NOTE_RE.search(n)]
    if not gap_notes:
        return set()
    transport = [t for t in (itinerary.get("transport") or []) if isinstance(t, dict)]
    coverage = [c for c in (itinerary.get("transport_coverage") or []) if isinstance(c, dict)]
    disclosed: set[tuple[int | None, str, str]] = set()
    for row in coverage:
        if row.get("kind") != "intercity" or row.get("status") not in {"pending", "failed", "deferred"}:
            continue
        f_name = str(row.get("from_name") or "").strip()
        t_name = str(row.get("to_name") or "").strip()
        f_key = intercity_city_key(f_name)
        t_key = intercity_city_key(t_name)
        if not f_key or not t_key:
            continue
        matching_legs = [
            leg for leg in transport
            if str(leg.get("mode") or "").casefold() in {"rail", "train", "high_speed_rail", "hsr"}
            and intercity_city_key(str(leg.get("from_name") or "")) == f_key
            and intercity_city_key(str(leg.get("to_name") or "")) == t_key
        ]
        # Reject if any pending/unverified rail item fabricates a train code or non-null fare.
        if any(
            leg.get("status") != "verified"
            and (
                _TRAIN_CODE_RE.search(str(leg.get("summary") or ""))
                or leg.get("fare_cny") is not None
                or (leg.get("source") or {}).get("kind") == "tool"
            )
            for leg in matching_legs
        ):
            continue
        reason = str(row.get("reason") or "").strip().rstrip("。.")
        matches_note = any(
            (f_key in note and t_key in note)
            or (reason and reason in note)
            or (
                len([c for c in coverage if c.get("kind") == "intercity" and c.get("status") in {"pending", "failed", "deferred"}]) == 1
                and _RAIL_GAP_NOTE_RE.search(note)
            )
            for note in gap_notes
        )
        if matches_note:
            disclosed.add((row.get("day_index"), f_key, t_key))
    return disclosed


def _unexcused_intercity_pending(content: dict, expected: dict) -> int:
    pending = int(content.get("intercity_pending") or 0)
    if (
        pending > 0
        and expected.get("allow_rail_gap") is True
        and content.get("disclosed_intercity_rail_gaps") == pending
    ):
        return 0
    return pending


def check_turn(result: dict, expected: dict, events: list[dict]) -> list[str]:
    failures = []
    itinerary = result.get("itinerary") or {}
    request = itinerary.get("request_summary") or {}
    if expected.get("clarify"):
        if itinerary:
            failures.append("incomplete_request_produced_itinerary")
        if not result.get("answer"):
            failures.append("missing_clarification")
    else:
        if not itinerary:
            failures.append("missing_itinerary")
        for key in ("origin", "destination", "start_date", "end_date", "travelers", "budget_cny"):
            if key in expected and request.get(key) != expected[key]:
                failures.append(f"request_mismatch:{key}:{request.get(key)!r}!={expected[key]!r}")
    names = [event.get("name", "") for event in events if event.get("event") == "tool_call"]
    for fragment in expected.get("tools", []):
        if not any(fragment in name for name in names):
            failures.append(f"tool_not_attempted:{fragment}")
    for fragment in expected.get("forbid_tools", []):
        if any(fragment in name for name in names):
            failures.append(f"unexpected_tool:{fragment}")
    title_items = [
        str(item.get("title") or "")
        for day in itinerary.get("days", [])
        for item in day.get("items", [])
    ]
    titles = " ".join(title_items)
    # Same rule as the runtime validator, so a gate pass and an accepted
    # itinerary never disagree about whether a wish was scheduled.
    for place in expected.get("required_places", []):
        if not any(place_name_matches(place, title) for title in title_items):
            failures.append(f"requested_place_missing:{place}")
    for place in expected.get("forbid_places", []):
        if place in titles:
            failures.append(f"unrelated_place:{place}")
    for place in itinerary.get("map_places", []):
        if any(term in str(place.get("name", "")) for term in expected.get("forbid_map_terms", [])):
            failures.append(f"unrelated_map_service:{place.get('name')}")
    calls = []
    for event in events:
        if event.get("event") != "tool_call":
            continue
        args = event.get("raw_arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                continue
        if isinstance(args, dict):
            calls.append((event.get("name", ""), args))
    if "weather_forecast" in expected.get("tools", []):
        seg_ranges = _expected_city_segment_ranges(expected)
        allowed_weather_ranges = {
            (expected.get("start_date"), expected.get("end_date")),
            *((s, e) for _, s, e in seg_ranges),
        }
        for name, args in calls:
            if (
                "weather_forecast" in name
                and (args.get("start_date"), args.get("end_date")) not in allowed_weather_ranges
            ):
                failures.append("weather_date_range_mismatch")
    if isinstance(expected.get("city_segments"), list) and itinerary:
        expected_seg_days = sum(
            int(seg.get("days") or 0)
            for seg in expected["city_segments"]
            if isinstance(seg, dict)
        )
        actual_days = len(itinerary.get("days") or [])
        if expected_seg_days > 0 and actual_days != expected_seg_days:
            failures.append(f"city_segments_days_mismatch:{actual_days}!={expected_seg_days}")
    if "rail__" in expected.get("tools", []):
        rail_routes = _expected_rail_routes(expected)
        has_explicit_structure = bool(
            expected.get("city_segments") or expected.get("one_way") or expected.get("rail_routes")
        )
        legacy_ready = all(
            expected.get(key) for key in ("origin", "destination", "start_date", "end_date")
        )
        if rail_routes and (has_explicit_structure or legacy_ready):
            for origin, destination, day in rail_routes:
                if not any(
                    name == "rail__get-tickets"
                    and _rail_arg_matches_city(args.get("fromStation"), origin)
                    and _rail_arg_matches_city(args.get("toStation"), destination)
                    and args.get("date") == day
                    for name, args in calls
                ):
                    failures.append(f"rail_direction_not_queried:{origin}->{destination}:{day}")
    if result.get("status") in {"failed", "timeout", "cancelled", "budget"} or (
        result.get("status") in GUARD_CUT_STATUSES
    ):
        failures.append(f"run_status:{result['status']}")
    if any(event.get("event") == "model_fallback" for event in events):
        failures.append("cloud_fallback")
    return failures


def _transport_coverage_quality(
    itinerary: dict, expected: dict, messages: list[dict] | None, *, allow_manual: bool = False,
) -> tuple[int, int, bool]:
    """Rebuild required edges, then run the finalizer's route-source validator."""
    from agent.itinerary.evidence import _amap_evidence, _amap_route_data
    from agent.itinerary.rail_preparation import explicit_one_way_requested
    from agent.itinerary.routes import (
        _amap_route_call_matches_endpoints,
        _verify_route_coverage,
    )
    from agent.itinerary.schedule import required_transport
    from agent.schemas import Itinerary

    try:
        plan = Itinerary.model_validate(itinerary)
        one_way = bool(expected.get("one_way")) or explicit_one_way_requested(
            messages or [], plan
        )
        plan.transport_coverage = required_transport(
            plan.model_copy(deep=True), one_way=one_way
        )
        _verify_route_coverage(plan, [], [], messages=messages or [])
    except (TypeError, ValueError):
        return 0, 0, False

    required = plan.transport_coverage
    source_facts = [
        fact
        for parent in plan.transport
        for fact in (parent, *parent.route_steps, *parent.alternatives)
        if fact.source.kind == "tool"
    ]

    def fact_has_unique_result(fact: object) -> bool:
        evidence_id = getattr(getattr(fact, "source", None), "evidence_id", None)
        tool_name = getattr(getattr(fact, "source", None), "tool", None)
        if not evidence_id or not tool_name or not isinstance(messages, list):
            return False
        matching_calls = [
            call
            for message in messages
            if message.get("role") == "assistant"
            for call in message.get("tool_calls") or []
            if call.get("id") == evidence_id
            and (call.get("function") or {}).get("name") == tool_name
        ]
        matching_results = [
            message for message in messages
            if message.get("role") == "tool" and message.get("tool_call_id") == evidence_id
        ]
        if len(matching_calls) != 1 or len(matching_results) != 1:
            return False
        envelope = _message_envelope(matching_results[0])
        if (
            not envelope
            or envelope.get("ok") is not True
            or envelope.get("tool") != tool_name
        ):
            return False
        if tool_name != "data__amap_route":
            return True
        if not _amap_route_call_matches_endpoints(fact, plan, messages):
            return False
        raw_data = envelope.get("data")
        encoded_data = raw_data if isinstance(raw_data, str) else json.dumps(raw_data, ensure_ascii=False)
        data = _amap_route_data(encoded_data)
        if data is None:
            return False
        matching_routes = [
            route for route in data["routes"]
            if isinstance(route, dict)
            and _amap_evidence(
                fact,
                json.dumps({"mode": data.get("mode"), "routes": [route]}, ensure_ascii=False),
            )
        ]
        return len(matching_routes) == 1

    def row_has_current_evidence(row: object) -> bool:
        evidence_id = getattr(row, "evidence_id", None)
        return bool(evidence_id) and any(
            getattr(fact.source, "evidence_id", None) == evidence_id
            and fact_has_unique_result(fact)
            for fact in source_facts
        )

    verified = sum(
        row.status == "verified" and row_has_current_evidence(row)
        for row in required
    )
    expects_route_queries = any(
        fragment in tool
        for fragment in ("amap_route", "routeDistance", "route_details", "distance_matrix", "optimize_trip")
        for tool in expected.get("tools", [])
    )
    from agent.itinerary.manual_transfers import disclosed_manual_transfers

    manual_ids = {row["leg_id"] for row in disclosed_manual_transfers(plan.model_dump(mode="json"))} if allow_manual else set()
    disclosed_gap_keys = (
        _disclosed_intercity_rail_gap_keys(plan.model_dump(mode="json"))
        if allow_manual and expected.get("allow_rail_gap") is True
        else set()
    )
    closed = (
        all(
            row.status == "verified" and row_has_current_evidence(row)
            or allow_manual and row.kind != "intercity" and (row.status == "self_arranged" or row.id in manual_ids)
            or allow_manual and row.kind == "intercity" and (
                row.day_index,
                intercity_city_key(row.from_name),
                intercity_city_key(row.to_name),
            ) in disclosed_gap_keys
            for row in required
        )
        and (bool(required) or not expects_route_queries)
    )
    return len(required), verified, closed


def _tool_call_name(call: object) -> str:
    function = call.get("function") if isinstance(call, dict) else None
    return function.get("name", "") if isinstance(function, dict) else ""


def _valid_rednote_search_ids(messages: list[dict], events: list[dict]) -> list[str]:
    """Select individually successful searches with unique message and trace IDs."""
    calls: Counter[str] = Counter()
    searches: list[str] = []
    results: dict[str, list[dict]] = {}
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"]:
                    continue
                calls[call["id"]] += 1
                if _tool_call_name(call) == "rednote__search_notes":
                    searches.append(call["id"])
        elif message.get("role") == "tool" and isinstance(message.get("tool_call_id"), str):
            results.setdefault(message["tool_call_id"], []).append(message)
    trace_calls: dict[str, list[dict]] = {}
    trace_results: dict[str, list[dict]] = {}
    for event in events:
        if not isinstance(event, dict) or not _call_id(event):
            continue
        target = trace_calls if event.get("event") == "tool_call" else trace_results if event.get("event") == "tool_result" else None
        if target is not None:
            target.setdefault(_call_id(event), []).append(event)
    valid = []
    for call_id in searches:
        call_events = trace_calls.get(call_id, [])
        result_events = trace_results.get(call_id, [])
        messages_for_id = results.get(call_id, [])
        envelope = _message_envelope(messages_for_id[0]) if len(messages_for_id) == 1 else None
        if (
            calls[call_id] == 1 and len(call_events) == 1 and len(result_events) == 1
            and call_events[0].get("name") == "rednote__search_notes"
            and result_events[0].get("name") == "rednote__search_notes"
            and result_events[0].get("ok") is True
            and isinstance(envelope, dict) and envelope.get("ok") is True
            and envelope.get("tool") == "rednote__search_notes"
        ):
            valid.append(call_id)
    return valid


def _conflicting_rednote_identities(messages: list[dict], events: list[dict]) -> set[str]:
    """Reject an identity when valid searches disagree about its explicit note ID."""
    from agent.integrations.content import note_identity_from_url, search_card_items

    note_ids: dict[str, set[str]] = {}
    conflicts: set[str] = set()
    for call_id in _valid_rednote_search_ids(messages, events):
        message = next(
            item for item in messages if item.get("role") == "tool" and item.get("tool_call_id") == call_id
        )
        envelope = _message_envelope(message) or {}
        seen: Counter[str] = Counter()
        for card in search_card_items(envelope.get("data")):
            if not isinstance(card, dict):
                continue
            url = next((card.get(key) for key in ("url", "link", "note_url", "noteUrl") if card.get(key)), None)
            identity = note_identity_from_url(url)
            if not identity:
                continue
            seen[identity] += 1
            note_id = _optional_note_id(card.get("note_id") or card.get("id"))
            if note_id:
                if re.fullmatch(r"[0-9a-f]{24}", note_id, re.IGNORECASE):
                    note_id = note_id.lower()
                note_ids.setdefault(identity, set()).add(note_id)
                if identity.startswith("note:") and identity != f"note:{note_id}":
                    conflicts.add(identity)
        conflicts.update(identity for identity, count in seen.items() if count > 1)
    conflicts.update(identity for identity, values in note_ids.items() if len(values) > 1)
    return conflicts


def _rednote_body_bindings(
    result: dict, events: list[dict], messages: list[dict] | None,
) -> dict[str, str | None]:
    """Merge verified bodies from each individually valid search."""
    if not isinstance(messages, list) or not messages:
        return {}
    from agent.integrations.content import note_identity_from_url

    search_ids = _valid_rednote_search_ids(messages, events)
    groups = [
        *(_single_rednote_body_bindings(result, events, messages, call_id) for call_id in search_ids),
        *(_single_redacted_body_bindings(_scope_rednote_search(messages, call_id), events) for call_id in search_ids),
    ]
    urls = [
        card.get("url")
        for call_id in search_ids
        for message in messages if message.get("role") == "tool" and message.get("tool_call_id") == call_id
        for card in _rednote_scoring_cards((_message_envelope(message) or {}).get("data"))
    ]
    references = (result.get("itinerary") or {}).get("inspiration_refs") or []
    urls.extend(reference.get("url") for reference in references if isinstance(reference, dict))
    aliases = {}
    for group in groups:
        for identity in group:
            if not identity.startswith("url-sha256:"):
                continue
            matches = {
                current for url in urls
                if _reference_url_matches_identity(url, identity)
                and (current := note_identity_from_url(url)) and current.startswith("note:")
            }
            if len(matches) == 1:
                aliases[identity] = next(iter(matches))
    merged = _merge_rednote_bindings(*(
        {aliases.get(identity, identity): note_id}
        for group in groups for identity, note_id in group.items()
    ))
    for identity in _conflicting_rednote_identities(messages, events):
        merged.pop(aliases.get(identity, identity), None)
    return merged


def _single_rednote_body_bindings(
    result: dict, events: list[dict], messages: list[dict], search_call_id: str,
) -> dict[str, str | None]:
    """Verify one search's cards against its recorded detail reads."""

    from agent.integrations.content import decode_search_data, note_identity_from_url
    search_results = [
        message for message in messages
        if message.get("role") == "tool" and message.get("tool_call_id") == search_call_id
    ]
    traced_search_calls = [
        event for event in events
        if event.get("event") == "tool_call"
        and event.get("name") == "rednote__search_notes"
        and _call_id(event) == search_call_id
    ]
    traced_search_results = [
        event for event in events
        if event.get("event") == "tool_result"
        and event.get("name") == "rednote__search_notes"
        and _call_id(event) == search_call_id
    ]
    if len(search_results) != 1 or len(traced_search_calls) != 1 or len(traced_search_results) != 1:
        return {}
    envelope = _message_envelope(search_results[0])
    if (
        not isinstance(envelope, dict)
        or envelope.get("ok") is not True
        or envelope.get("tool") != "rednote__search_notes"
    ):
        return {}
    data = decode_search_data(envelope.get("data"))
    if traced_search_results[0].get("ok") is not True:
        return {}
    destination = str(((result.get("itinerary") or {}).get("request_summary") or {}).get("destination") or "")
    if not isinstance(data, dict) or not isinstance(data.get("strategy_notes"), dict):
        return _direct_rednote_body_bindings(
            data, search_call_id, destination, events, messages,
        )
    note_evidence = data["strategy_notes"]
    search_data = {key: value for key, value in data.items() if key != "strategy_notes"}
    direct_bindings = _direct_rednote_body_bindings(
        search_data, search_call_id, destination, events, messages,
    )
    records = note_evidence.get("notes")
    if (
        not isinstance(records, list)
        or not records
        or note_evidence.get("card_source") not in {"inline", "artifact"}
        or note_evidence.get("selected_count") != len(records)
        or note_evidence.get("attempted_count") != len(records)
        or note_evidence.get("body_success_count") != sum(
            isinstance(record, dict) and record.get("source_status") == "body_available"
            for record in records
        )
        or note_evidence.get("evidence_bound_count") != sum(
            isinstance(record, dict) and record.get("evidence_bound") is True
            for record in records
        )
    ):
        return direct_bindings

    cards = _rednote_scoring_cards(search_data)
    if not cards:
        return direct_bindings
    card_index: dict[str, str | None] = {}
    for card in cards:
        identity = note_identity_from_url(card.get("url"))
        if identity:
            card_index[identity] = _optional_note_id(card.get("note_id"))

    detail_calls = [
        event for event in events
        if event.get("event") == "tool_call"
        and event.get("name") == "rednote__get_note_content"
        and event.get("implicit") is True
        and (_call_id(event) or "").startswith(f"{search_call_id}:detail:")
    ]
    detail_results = [
        event for event in events
        if event.get("event") == "tool_result"
        and event.get("name") == "rednote__get_note_content"
        and event.get("implicit") is True
        and (_call_id(event) or "").startswith(f"{search_call_id}:detail:")
    ]

    if len({note_identity_from_url(record.get("url")) for record in records}) != len(records):
        return {}

    bound: dict[str, str | None] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        card_identity = note_identity_from_url(record.get("url"))
        if (
            not card_identity
            or record.get("note_identity") != card_identity
            or record.get("body_available") is not True
            or record.get("source_status") != "body_available"
            or record.get("identity_status") != "matched"
            or record.get("evidence_bound") is not True
        ):
            continue

        card_note_id = _optional_note_id(record.get("note_id"))
        if cards and card_index.get(card_identity) != card_note_id:
            continue
        detail_matches = []
        for call in detail_calls:
            if not isinstance(_call_id(call), str):
                continue
            args = _event_arguments(call)
            if args and note_identity_from_url(args.get("url")) == card_identity:
                detail_matches.append(call)
        if len(detail_matches) != 1:
            continue
        detail_call_id = _call_id(detail_matches[0])
        matching_results = [event for event in detail_results if _call_id(event) == detail_call_id]
        matching_calls = [call for call in detail_calls if _call_id(call) == detail_call_id]
        if (
            len(matching_calls) != 1
            or len(matching_results) != 1
            or matching_results[0].get("ok") is not True
            or matching_results[0].get("body_available") is not True
            or matching_results[0].get("identity_status") != "matched"
            or matching_results[0].get("evidence_bound") is not True
        ):
            continue

        response_note_id = _optional_note_id(record.get("response_note_id"))
        response_identity = record.get("response_note_identity")
        id_match = bool(card_note_id and response_note_id == card_note_id)
        url_match = bool(card_identity and response_identity == card_identity)
        if card_note_id and response_note_id and card_note_id != response_note_id:
            continue
        if response_identity and response_identity != card_identity:
            continue
        if not (id_match or url_match):
            continue
        bound[card_identity] = card_note_id
    return _merge_rednote_bindings(bound, direct_bindings)


def _merge_rednote_bindings(
    *binding_sets: dict[str, str | None],
) -> dict[str, str | None]:
    merged: dict[str, str | None] = {}
    conflicts: set[str] = set()
    for bindings in binding_sets:
        for identity, note_id in bindings.items():
            if identity in conflicts:
                continue
            if identity not in merged:
                merged[identity] = note_id
                continue
            previous_note_id = merged[identity]
            if previous_note_id is not None and note_id is not None and previous_note_id != note_id:
                merged.pop(identity, None)
                conflicts.add(identity)
            elif previous_note_id is None and note_id is not None:
                merged[identity] = note_id
    return merged


def _direct_rednote_body_bindings(
    search_data: object,
    search_call_id: str,
    destination: str,
    events: list[dict],
    messages: list[dict],
) -> dict[str, str | None]:
    """Restore legacy direct search/detail messages only from a unique chain."""
    from agent.integrations.content import decode_search_data, note_identity_from_url
    from agent.integrations.notes import extract_source_fields

    cards = _rednote_scoring_cards(decode_search_data(search_data))
    identities = [note_identity_from_url(card.get("url")) for card in cards]
    if not cards or any(identity is None for identity in identities):
        return {}
    if len(set(identities)) != len(identities):
        return {}

    detail_calls = []
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                continue
            function = call["function"]
            call_id = call.get("id")
            if function.get("name") != "rednote__get_note_content" or not isinstance(call_id, str) or not call_id:
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = None
            if isinstance(arguments, dict):
                detail_calls.append((call_id, arguments))

    bindings: dict[str, str | None] = {}
    for card, card_identity in zip(cards, identities, strict=True):
        card_note_id = _optional_note_id(card.get("note_id"))
        matching_calls = [
            (call_id, arguments)
            for call_id, arguments in detail_calls
            if note_identity_from_url(arguments.get("url")) == card_identity
        ]
        if len(matching_calls) != 1:
            continue
        call_id, arguments = matching_calls[0]
        request_identity = note_identity_from_url(arguments.get("url"))
        if request_identity != card_identity:
            continue
        message_results = [
            message for message in messages
            if message.get("role") == "tool" and message.get("tool_call_id") == call_id
        ]
        trace_calls = [
            event for event in events
            if event.get("event") == "tool_call"
            and event.get("name") == "rednote__get_note_content"
            and _call_id(event) == call_id
        ]
        trace_results = [
            event for event in events
            if event.get("event") == "tool_result"
            and event.get("name") == "rednote__get_note_content"
            and _call_id(event) == call_id
        ]
        if len(message_results) != 1 or len(trace_calls) != 1 or len(trace_results) != 1:
            continue
        if (
            trace_results[0].get("ok") is not True
            or trace_results[0].get("body_available") is False
            or trace_results[0].get("identity_status") not in (None, "matched")
            or trace_results[0].get("evidence_bound") is False
        ):
            continue
        detail_envelope = _message_envelope(message_results[0])
        if (
            not detail_envelope
            or detail_envelope.get("ok") is not True
            or detail_envelope.get("tool") != "rednote__get_note_content"
        ):
            continue
        detail_data = decode_search_data(detail_envelope.get("data"))
        note_record = extract_source_fields(detail_data, card=card)
        if not note_record.get("body_available") or note_record.get("identity_status") == "mismatch":
            continue
        response_note_id = _optional_note_id(note_record.get("response_note_id"))
        response_identity = note_record.get("response_note_identity")
        if card_note_id and response_note_id and card_note_id != response_note_id:
            continue
        if response_identity and response_identity != card_identity:
            continue
        if (response_note_id and not card_note_id and not response_identity
                and card_identity != f"note:{response_note_id.lower()}"):
            continue
        bindings[card_identity] = card_note_id
    return bindings


async def _sanitize_completed_memory_case(
    manager: object,
    connection: sqlite3.Connection,
    session_id: str,
    bodies: list[str],
) -> dict[str, int]:
    """Wait for memory consolidation before removing a completed case's source bodies."""
    tasks = list(getattr(manager, "_background_tasks", ()))
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    return _sanitize_persisted_memory_session(connection, session_id, bodies)


async def _sanitize_completed_memory_case_and_forget(
    manager: object,
    connection: sqlite3.Connection,
    session_id: str,
    bodies_by_session: dict[str, list[str]],
) -> dict[str, int]:
    bodies = bodies_by_session.get(session_id, [])
    counts = await _sanitize_completed_memory_case(manager, connection, session_id, bodies)
    bodies_by_session.pop(session_id, None)
    return counts


def _sanitize_pending_memory_sessions(
    connection: sqlite3.Connection,
    session_ids: set[str],
    bodies_by_session: dict[str, list[str]],
    records: object,
    project_root: Path,
) -> dict[str, dict[str, int]]:
    """Recover body evidence from finished trace files and scrub sessions on shutdown."""
    record_values = records.values() if isinstance(records, dict) else records
    for record in record_values:
        session_id = getattr(record, "session_id", None)
        messages_path = getattr(record, "messages_path", None)
        if session_id not in session_ids or not isinstance(messages_path, Path):
            continue
        try:
            messages = json.loads(messages_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(messages, list):
            scoring_messages, _ = _restore_artifact_evidence_in_memory(messages, project_root)
            bodies_by_session.setdefault(session_id, []).extend(_rednote_body_texts(scoring_messages))

    return {
        session_id: _sanitize_persisted_memory_session(
            connection, session_id, bodies_by_session.get(session_id, []), checkpoint=False,
        )
        for session_id in session_ids
    }


def _reference_note_id_matches_url(reference: dict) -> bool:
    from agent.integrations.content import note_identity_from_url

    raw_note_id = reference.get("note_id")
    if raw_note_id is None:
        return True
    note_id = _optional_note_id(raw_note_id)
    if note_id is None:
        return False
    url_identity = note_identity_from_url(reference.get("url"))
    return not (
        url_identity and url_identity.startswith("note:")
        and url_identity != f"note:{note_id.lower()}"
    )


def _scope_rednote_search(messages: list[dict], selected_id: str) -> list[dict]:
    """Keep all detail evidence while limiting cards to one search call."""
    search_ids = {
        call.get("id")
        for message in messages if isinstance(message, dict) and message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
        if _tool_call_name(call) == "rednote__search_notes"
    }
    scoped = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool" and message.get("tool_call_id") in search_ids - {selected_id}:
            continue
        if message.get("role") == "assistant" and isinstance(message.get("tool_calls"), list):
            message = {**message, "tool_calls": [
                call for call in message["tool_calls"]
                if not isinstance(call, dict)
                or _tool_call_name(call) != "rednote__search_notes"
                or call.get("id") == selected_id
            ]}
        scoped.append(message)
    return scoped


def _verified_pipeline_inspiration_refs(
    messages: list[dict] | None, events: list[dict],
) -> list[dict]:
    """Verify references against each valid search independently."""
    if not isinstance(messages, list) or not messages:
        return []
    verified = _merge_verified_inspiration_refs(*(
        _verified_single_pipeline_inspiration_refs(_scope_rednote_search(messages, call_id), events)
        for call_id in _valid_rednote_search_ids(messages, events)
    ))
    conflicts = _conflicting_rednote_identities(messages, events)
    return [reference for reference in verified if reference.get("note_identity") not in conflicts]


def _verified_single_pipeline_inspiration_refs(messages: list[dict], events: list[dict]) -> list[dict]:
    """Use the finalizer's source-chain verifier with a matching search trace."""

    from agent.integrations.content import note_identity_from_url
    from agent.integrations.notes import extract_source_fields
    from agent.itinerary.inspiration import collect_bound_inspiration_refs

    search_calls = []
    detail_calls: list[tuple[str, dict]] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                continue
            function = call.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (TypeError, json.JSONDecodeError):
                    continue
            if not isinstance(arguments, dict):
                continue
            if name == "rednote__search_notes":
                search_calls.append((call["id"], arguments))
            elif name == "rednote__get_note_content":
                detail_calls.append((call["id"], arguments))

    if len(search_calls) != 1:
        return []
    search_call_id = search_calls[0][0]
    search_results = [
        message for message in messages
        if isinstance(message, dict)
        and message.get("role") == "tool"
        and message.get("tool_call_id") == search_call_id
    ]
    search_event_calls = [
        event for event in events
        if event.get("event") == "tool_call"
        and event.get("name") == "rednote__search_notes"
        and _call_id(event) == search_call_id
    ]
    search_event_results = [
        event for event in events
        if event.get("event") == "tool_result"
        and event.get("name") == "rednote__search_notes"
        and _call_id(event) == search_call_id
    ]
    if (
        len(search_results) != 1
        or len(search_event_calls) != 1
        or len(search_event_results) != 1
        or search_event_results[0].get("ok") is not True
    ):
        return []
    search_envelope = _message_envelope(search_results[0])
    search_identities = {
        note_identity_from_url(card.get("url"))
        for card in _rednote_scoring_cards((search_envelope or {}).get("data"))
    }

    verified: list[dict] = []
    for reference in collect_bound_inspiration_refs(messages):
        identity = reference.get("note_identity")
        note_id = _optional_note_id(reference.get("note_id"))
        if not isinstance(identity, str) or identity not in search_identities:
            continue
        matching_calls = [
            call_id for call_id, arguments in detail_calls
            if (
                note_identity_from_url(arguments.get("url")) == identity
                or note_id is not None
                and _optional_note_id(arguments.get("note_id")) == note_id
            )
        ]
        if len(matching_calls) != 1:
            continue
        call_id = matching_calls[0]
        message_results = [
            message for message in messages
            if isinstance(message, dict)
            and message.get("role") == "tool"
            and message.get("tool_call_id") == call_id
        ]
        detail_event_calls = [
            event for event in events
            if event.get("event") == "tool_call"
            and event.get("name") == "rednote__get_note_content"
            and _call_id(event) == call_id
        ]
        detail_event_results = [
            event for event in events
            if event.get("event") == "tool_result"
            and event.get("name") == "rednote__get_note_content"
            and _call_id(event) == call_id
        ]
        if (
            len(message_results) != 1
            or len(detail_event_calls) != 1
            or len(detail_event_results) != 1
            or detail_event_results[0].get("ok") is not True
        ):
            continue
        detail = _message_envelope(message_results[0]) or {}
        detail_record = extract_source_fields(detail.get("data"), card={"url": reference.get("url"), "note_id": note_id})
        if detail_record.get("body_available") is not True or detail_record.get("identity_status") == "mismatch":
            continue
        result = detail_event_results[0]
        if (
            result.get("body_available") is False
            or result.get("identity_status") not in (None, "matched")
            or result.get("evidence_bound") is False
        ):
            continue
        verified.append(reference)
    return verified


def _single_redacted_body_bindings(messages: list[dict], events: list[dict]) -> dict[str, str | None]:
    """Verify persisted search/detail markers without recovering source text."""
    search_ids = _valid_rednote_search_ids(messages, events)
    if len(search_ids) != 1:
        return {}
    search_id = search_ids[0]
    search_call = next(
        call for message in messages if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
        if isinstance(call, dict) and call.get("id") == search_id
    )
    arguments = (search_call.get("function") or {}).get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return {}
    if not isinstance(arguments, dict) or arguments.get("redacted") is not True:
        return {}
    search_message = next(message for message in messages if message.get("role") == "tool" and message.get("tool_call_id") == search_id)
    envelope = _message_envelope(search_message) or {}
    meta = envelope.get("meta")
    data = envelope.get("data")
    if not isinstance(meta, dict) or meta.get("redacted") is not True or not isinstance(data, dict) or data.get("redacted") is not True:
        return {}
    identities = _redacted_identity_set(meta.get("note_identity_hashes"))
    if not identities:
        return {}
    card_ids: dict[str, str | None] = {identity: None for identity in identities}
    if "cards" in data:
        card_ids = {
            identity: _optional_note_id(card.get("note_id"))
            for card in _rednote_scoring_cards(data)
            for identity in identities
            if _reference_url_matches_identity(card.get("url"), identity)
        }
    search_events = [event for event in events if _call_id(event) == search_id and event.get("event") in {"tool_call", "tool_result"}]
    if len(search_events) != 2 or any(event.get("redacted") is not True for event in search_events):
        return {}

    calls: dict[str, list[tuple[str, dict | None]]] = {}
    results: dict[str, list[dict]] = {}
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                    continue
                function = call.get("function")
                if not isinstance(function, dict):
                    calls.setdefault(call["id"], []).append(("", None))
                    continue
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = None
                calls.setdefault(call["id"], []).append((function.get("name"), arguments if isinstance(arguments, dict) else None))
        elif message.get("role") == "tool" and isinstance(message.get("tool_call_id"), str):
            results.setdefault(message["tool_call_id"], []).append(message)

    bound: dict[str, str | None] = {}
    for identity, note_id in card_ids.items():
        matching = [
            call_id for call_id, records in calls.items() for name, args in records
            if name == "rednote__get_note_content" and isinstance(args, dict)
            and args.get("redacted") is True and args.get("note_identity") == identity
        ]
        if len(matching) != 1:
            continue
        call_id = matching[0]
        result_messages = results.get(call_id, [])
        call_events = [event for event in events if event.get("event") == "tool_call" and _call_id(event) == call_id]
        result_events = [event for event in events if event.get("event") == "tool_result" and _call_id(event) == call_id]
        if len(calls[call_id]) != 1 or len(result_messages) != 1 or len(call_events) != 1 or len(result_events) != 1:
            continue
        detail = _message_envelope(result_messages[0]) or {}
        detail_meta = detail.get("meta")
        detail_data = detail.get("data")
        call_event, result_event = call_events[0], result_events[0]
        if (
            detail.get("ok") is not True or detail.get("tool") != "rednote__get_note_content"
            or not isinstance(detail_meta, dict) or detail_meta.get("redacted") is not True
            or detail_meta.get("body_available") is not True
            or _redacted_identity_set(detail_meta.get("note_identity_hashes")) != {identity}
            or not isinstance(detail_data, dict) or detail_data.get("redacted") is not True
            or detail_data.get("identity_rejected") is True
            or detail_data.get("url") and not _reference_url_matches_identity(detail_data["url"], identity)
            or identity.startswith("note:") and detail_data.get("note_id") and identity != f"note:{detail_data['note_id']}"
            or call_event.get("name") != "rednote__get_note_content" or call_event.get("redacted") is not True
            or call_event.get("note_identity") != identity
            or result_event.get("name") != "rednote__get_note_content" or result_event.get("redacted") is not True
            or result_event.get("ok") is not True or result_event.get("body_available") is not True
            or result_event.get("identity_status") not in (None, "matched")
            or result_event.get("evidence_bound") is False
            or _redacted_identity_set(result_event.get("note_identity_hashes")) != {identity}
        ):
            continue
        bound[identity] = note_id

    implicit_ids = _redacted_identity_set(meta.get("implicit_body_identities")) or set()
    for identity in implicit_ids.intersection(card_ids):
        matching = [
            event for event in events
            if event.get("event") == "tool_call" and event.get("name") == "rednote__get_note_content"
            and event.get("implicit") is True and event.get("redacted") is True
            and isinstance(_call_id(event), str) and _call_id(event).startswith(f"{search_id}:detail:")
            and event.get("note_identity") == identity
        ]
        if len(matching) != 1:
            continue
        call_id = _call_id(matching[0])
        call_events = [event for event in events if event.get("event") == "tool_call" and _call_id(event) == call_id]
        result_events = [event for event in events if event.get("event") == "tool_result" and _call_id(event) == call_id]
        if len(call_events) != 1 or len(result_events) != 1 or call_id in calls and identity not in bound:
            continue
        result_event = result_events[0]
        if (
            result_event.get("name") == "rednote__get_note_content"
            and result_event.get("implicit") is True and result_event.get("redacted") is True
            and result_event.get("ok") is True and result_event.get("body_available") is True
            and result_event.get("identity_status") == "matched" and result_event.get("evidence_bound") is True
            and _redacted_identity_set(result_event.get("note_identity_hashes")) == {identity}
        ):
            bound[identity] = card_ids[identity]
    return bound


def _verified_redacted_pipeline_inspiration_refs(
    itinerary: dict, messages: list[dict] | None, events: list[dict],
) -> list[dict]:
    if not isinstance(messages, list) or not messages:
        return []
    groups = []
    bindings = []
    for call_id in _valid_rednote_search_ids(messages, events):
        scoped = _scope_rednote_search(messages, call_id)
        groups.append(_verified_single_redacted_pipeline_inspiration_refs(itinerary, scoped, events))
        bindings.append(_single_redacted_body_bindings(scoped, events))
    verified_bindings = _merge_rednote_bindings(*bindings)
    for identity in _conflicting_rednote_identities(messages, events):
        verified_bindings.pop(identity, None)
    return [
        reference for reference in _merge_verified_inspiration_refs(*groups)
        if reference.get("note_identity") in verified_bindings
        and (verified_bindings[reference["note_identity"]] is None
             or verified_bindings[reference["note_identity"]] == _optional_note_id(reference.get("note_id")))
    ]


def _verified_single_redacted_pipeline_inspiration_refs(
    itinerary: dict, messages: list[dict] | None, events: list[dict],
) -> list[dict]:
    """Verify persisted RedNote references using identity hashes only."""
    if not isinstance(messages, list) or not messages or not isinstance(events, list):
        return []

    def decode_arguments(value: object) -> dict | None:
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                return None
        return value if isinstance(value, dict) else None

    calls_by_id: dict[str, list[tuple[str, dict | None]]] = {}
    search_calls: list[tuple[str, dict | None]] = []
    detail_calls: list[tuple[str, dict | None]] = []
    result_counts: Counter[str] = Counter()
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                    continue
                function = call.get("function")
                if not isinstance(function, dict):
                    calls_by_id.setdefault(call["id"], []).append(("", None))
                    continue
                name = function.get("name") if isinstance(function.get("name"), str) else ""
                arguments = decode_arguments(function.get("arguments"))
                calls_by_id.setdefault(call["id"], []).append((name, arguments))
                if name == "rednote__search_notes":
                    search_calls.append((call["id"], arguments))
                elif name == "rednote__get_note_content":
                    detail_calls.append((call["id"], arguments))
        elif message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str) and call_id:
                result_counts[call_id] += 1

    if len(search_calls) != 1:
        return []
    search_call_id, search_arguments = search_calls[0]
    if (
        len(calls_by_id.get(search_call_id, [])) != 1
        or not isinstance(search_arguments, dict)
        or search_arguments.get("redacted") is not True
    ):
        return []
    search_results = [
        message for message in messages
        if isinstance(message, dict)
        and message.get("role") == "tool"
        and message.get("tool_call_id") == search_call_id
    ]
    search_envelope = _message_envelope(search_results[0]) if len(search_results) == 1 else None
    search_meta = search_envelope.get("meta") if isinstance(search_envelope, dict) else None
    search_data = search_envelope.get("data") if isinstance(search_envelope, dict) else None
    if (
        len(search_results) != 1
        or result_counts[search_call_id] != 1
        or not isinstance(search_envelope, dict)
        or search_envelope.get("ok") is not True
        or search_envelope.get("tool") != "rednote__search_notes"
        or not isinstance(search_meta, dict)
        or search_meta.get("redacted") is not True
        or not isinstance(search_data, dict)
        or search_data.get("redacted") is not True
    ):
        return []
    searched_identities = _redacted_identity_set(search_meta.get("note_identity_hashes"))
    if not searched_identities:
        return []
    search_event_calls = [
        event for event in events
        if isinstance(event, dict)
        and event.get("event") == "tool_call"
        and _call_id(event) == search_call_id
    ]
    search_event_results = [
        event for event in events
        if isinstance(event, dict)
        and event.get("event") == "tool_result"
        and _call_id(event) == search_call_id
    ]
    event_call_counts = Counter(
        _call_id(event) for event in events
        if isinstance(event, dict) and event.get("event") == "tool_call"
        and _call_id(event)
    )
    event_result_counts = Counter(
        _call_id(event) for event in events
        if isinstance(event, dict) and event.get("event") == "tool_result"
        and _call_id(event)
    )
    if (
        len(search_event_calls) != 1
        or event_call_counts[search_call_id] != 1
        or search_event_calls[0].get("name") != "rednote__search_notes"
        or search_event_calls[0].get("redacted") is not True
        or len(search_event_results) != 1
        or event_result_counts[search_call_id] != 1
        or search_event_results[0].get("name") != "rednote__search_notes"
        or search_event_results[0].get("redacted") is not True
        or search_event_results[0].get("ok") is not True
    ):
        return []

    references = (itinerary or {}).get("inspiration_refs")
    if not isinstance(references, list):
        return []
    reference_counts = Counter(
        reference.get("note_identity") for reference in references
        if isinstance(reference, dict) and isinstance(reference.get("note_identity"), str)
    )

    verified = []
    for reference in references:
        if not isinstance(reference, dict):
            continue
        identity = reference.get("note_identity")
        note_id = _optional_note_id(reference.get("note_id"))
        expected_identity = f"note:{note_id}" if note_id else identity
        if (
            not isinstance(identity, str)
            or re.fullmatch(r"(?:note:[0-9a-f]{24}|url-sha256:[0-9a-f]{64})", identity) is None
            or identity not in searched_identities
            or reference_counts[identity] != 1
            or not _reference_url_matches_identity(reference.get("url"), identity)
            or not _reference_note_id_matches_url(reference)
            or reference.get("identity") != expected_identity
            or reference.get("label") != "攻略灵感，仅供参考"
        ):
            continue

        matching_calls = [
            (call_id, arguments) for call_id, arguments in detail_calls
            if isinstance(arguments, dict) and arguments.get("note_identity") == identity
        ]
        if len(matching_calls) != 1:
            continue
        call_id, arguments = matching_calls[0]
        if (
            reference.get("evidence_id") not in (None, call_id)
            or len(calls_by_id.get(call_id, [])) != 1
            or calls_by_id[call_id][0][0] != "rednote__get_note_content"
            or arguments.get("redacted") is not True
            or result_counts[call_id] != 1
        ):
            continue

        detail_messages = [
            message for message in messages
            if isinstance(message, dict)
            and message.get("role") == "tool"
            and message.get("tool_call_id") == call_id
        ]
        detail_envelope = _message_envelope(detail_messages[0]) if len(detail_messages) == 1 else None
        detail_meta = detail_envelope.get("meta") if isinstance(detail_envelope, dict) else None
        detail_data = detail_envelope.get("data") if isinstance(detail_envelope, dict) else None
        detail_event_calls = [
            event for event in events
            if isinstance(event, dict)
            and event.get("event") == "tool_call"
            and _call_id(event) == call_id
        ]
        detail_event_results = [
            event for event in events
            if isinstance(event, dict)
            and event.get("event") == "tool_result"
            and _call_id(event) == call_id
        ]
        if (
            len(detail_messages) != 1
            or not isinstance(detail_envelope, dict)
            or detail_envelope.get("ok") is not True
            or detail_envelope.get("tool") != "rednote__get_note_content"
            or not isinstance(detail_meta, dict)
            or detail_meta.get("redacted") is not True
            or detail_meta.get("body_available") is not True
            or _redacted_identity_set(detail_meta.get("note_identity_hashes")) != {identity}
            or not isinstance(detail_data, dict)
            or detail_data.get("redacted") is not True
            or len(detail_event_calls) != 1
            or event_call_counts[call_id] != 1
            or detail_event_calls[0].get("name") != "rednote__get_note_content"
            or detail_event_calls[0].get("redacted") is not True
            or detail_event_calls[0].get("note_identity") != identity
            or len(detail_event_results) != 1
            or event_result_counts[call_id] != 1
            or detail_event_results[0].get("name") != "rednote__get_note_content"
            or detail_event_results[0].get("redacted") is not True
            or detail_event_results[0].get("ok") is not True
            or detail_event_results[0].get("body_available") is not True
            or _redacted_identity_set(detail_event_results[0].get("note_identity_hashes")) != {identity}
        ):
            continue
        verified.append(reference)
    return verified


def _bound_inspiration_ref_count(
    itinerary: dict,
    bindings: dict[str, str | None],
    pipeline_refs: list[dict] | None = None,
) -> int:
    from agent.integrations.content import note_identity_from_url

    refs = itinerary.get("inspiration_refs")
    if not isinstance(refs, list):
        return 0
    count = 0
    counted_identities: set[str] = set()
    pipeline_refs = pipeline_refs or []
    for reference in refs:
        if not isinstance(reference, dict):
            continue
        identity = reference.get("note_identity")
        note_id = _optional_note_id(reference.get("note_id"))
        evidence_id = reference.get("evidence_id")
        url_identity = note_identity_from_url(reference.get("url"))
        binding_identity = url_identity if _reference_url_matches_identity(reference.get("url"), identity) else identity
        expected_identity = f"note:{note_id}" if note_id else identity
        legacy_source_matches = (
            note_id is None
            or isinstance(binding_identity, str) and bindings.get(binding_identity) == note_id
        )
        pipeline_source_matches = any(
            source.get("identity") == reference.get("identity")
            and source.get("note_identity") == identity
            and _optional_note_id(source.get("note_id")) == note_id
            and note_identity_from_url(source.get("url")) == url_identity
            and source.get("label") == "攻略灵感，仅供参考"
            and (evidence_id is None or source.get("evidence_id") == evidence_id)
            for source in pipeline_refs
        )
        if (
            isinstance(identity, str)
            and _reference_url_matches_identity(reference.get("url"), identity)
            and _reference_note_id_matches_url(reference)
            and reference.get("identity") == expected_identity
            and reference.get("label") == "攻略灵感，仅供参考"
            and (
                evidence_id is None and binding_identity in bindings and legacy_source_matches
                or pipeline_source_matches
            )
            and binding_identity not in counted_identities
        ):
            count += 1
            counted_identities.add(binding_identity)
    return count


def _merge_verified_inspiration_refs(*reference_groups: list[dict]) -> list[dict]:
    from agent.integrations.content import note_identity_from_url

    merged: list[dict] = []
    seen: set[tuple[str | None, str | None, str | None, str | None, str | None]] = set()
    for references in reference_groups:
        for reference in references:
            if not isinstance(reference, dict):
                continue
            identity = reference.get("identity")
            note_identity = reference.get("note_identity")
            label = reference.get("label")
            key = (
                identity if isinstance(identity, str) else None,
                note_identity if isinstance(note_identity, str) else None,
                _optional_note_id(reference.get("note_id")),
                note_identity_from_url(reference.get("url")),
                label if isinstance(label, str) else None,
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(reference)
    return merged


def final_validation_issues(events: list[dict]) -> list[str]:
    event = next((event for event in reversed(events) if event.get("event") == "output_validated"), None)
    if event is None:
        event = next((event for event in reversed(events) if event.get("event") == "run_end"), {})
    return [issue for issue in event.get("issues") or [] if isinstance(issue, str)]


def _run_diagnostics(result: dict, events: list[dict], messages: list[dict] | None) -> dict:
    run_end = next((event for event in reversed(events) if event.get("event") == "run_end"), {})
    repair_stop = next((
        event for event in reversed(events)
        if event.get("event") == "guard_trigger"
        and event.get("code") in {"REPAIR_TIMEOUT", "REPAIR_NO_PROGRESS", "REPAIR_LIMIT", "RECOVERY_LIMIT"}
    ), {})
    repair_code = repair_stop.get("code")
    repair_reason = repair_code
    # Older runs logged REPAIR_LIMIT after an actual timeout; retain both observations.
    if repair_code == "REPAIR_LIMIT" and result.get("status") == "timeout" and any(
        event.get("event") == "guard_trigger" and event.get("kind") == "timeout"
        for event in events
    ):
        repair_reason = "timeout"
    last_error = next((
        event.get("error_code") for event in reversed(events)
        if event.get("event") == "tool_result" and event.get("ok") is False and event.get("error_code")
    ), None)
    residual_codes = [str(issue).split(":", 1)[0] for issue in result.get("issues") or []]
    for message in reversed(messages or []):
        if message.get("role") != "tool":
            continue
        envelope = _message_envelope(message) or {}
        data = envelope.get("data")
        if envelope.get("tool") not in {"local__submit_answer", "local__revise_answer", "local__validate_itinerary"}:
            continue
        if isinstance(data, dict) and (data.get("accepted") is True or data.get("valid") is True):
            residual_codes = []
            break
        if isinstance(data, dict) and isinstance(data.get("field_errors"), list):
            residual_codes = [error.get("code") for error in data["field_errors"] if isinstance(error, dict)]
            break
    has_final_validation = any(event.get("event") == "output_validated" for event in events)
    if has_final_validation:
        residual_codes = [issue.split(":", 1)[0] for issue in final_validation_issues(events)]
    first_failure = run_end.get("field_errors")
    if isinstance(first_failure, list):
        residual_codes = [error.get("code") for error in first_failure if isinstance(error, dict)]
    result = {
        "stop_reason": run_end.get("stop_reason"),
        "repair_stop_reason": repair_reason,
        "last_repair_code": repair_code,
        "last_error_code": last_error,
        "repair_attempts": run_end.get("repair_attempts"),
        "residual_error_codes": list(dict.fromkeys(
            code for code in residual_codes
            if isinstance(code, str) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", code)
        )),
        **({"final_validation_issues": final_validation_issues(events)} if has_final_validation else {}),
    }
    if isinstance(first_failure, list):
        result["failure_stage"] = run_end.get("failure_stage")
        result["first_field_errors"] = first_failure
    if run_end.get("error_stage") == "llm_service":
        result["provider_failure"] = {
            "error_code": run_end.get("error_code"),
            "http_status": run_end.get("error_status"),
        }
    return result


def quality_report(
    result: dict, expected: dict, events: list[dict], messages: list[dict] | None = None,
) -> dict:
    """Report tool flow and itinerary evidence quality as independent outcomes."""
    itinerary = result.get("itinerary") or {}
    calls = [event for event in events if event.get("event") == "tool_call"]
    results = [event for event in events if event.get("event") == "tool_result"]
    attempted = {str(event.get("name") or "") for event in calls}
    succeeded = {str(event.get("name") or "") for event in results if event.get("ok") is True}
    failed_tools = {str(event.get("name") or "") for event in results if event.get("ok") is False}
    condition_codes = {
        "AUTH_REQUIRED": "auth_required",
        "AUTH_EXPIRED": "auth_required",
        "REDNOTE_AUTH_REQUIRED": "auth_required",
        "REDNOTE_ACCESS_RESTRICTED": "access_restricted",
        "REDNOTE_IP_RISK": "ip_risk",
        "REDNOTE_AUTH_UNCONFIRMED": "auth_unconfirmed",
        "TOOL_TIMEOUT": "timeout",
        "MCP_TIMEOUT": "timeout",
        "RESEARCH_TIMEOUT": "timeout",
    }
    source_condition_counts = Counter(
        condition_codes.get(event.get("error_code"), "needs_review")
        for event in results
        if event.get("ok") is False and not str(event.get("name") or "").startswith("local__")
    )

    weather_days = [day for day in itinerary.get("days", []) if day.get("weather")]
    verified_weather_days = [day for day in weather_days if (day.get("weather") or {}).get("source", {}).get("kind") == "tool"]
    places = itinerary.get("map_places") or []
    map_pending = itinerary.get("map_pending") or []
    coverage = itinerary.get("transport_coverage") or []
    transport_verified = sum(item.get("status") == "verified" for item in coverage)
    transport_required = sum(item.get("status") != "not_required" for item in coverage)
    note_bindings = _rednote_body_bindings(result, events, messages)
    nonempty_note_bodies = len(note_bindings)
    pipeline_note_refs = _verified_pipeline_inspiration_refs(messages, events)
    itinerary_refs = itinerary.get("inspiration_refs")
    expected_note_ref_count = len({
        reference.get("note_identity")
        for reference in itinerary_refs or []
        if isinstance(reference, dict) and isinstance(reference.get("note_identity"), str)
    }) if isinstance(itinerary_refs, list) else 0
    if (
        _bound_inspiration_ref_count(itinerary, note_bindings, pipeline_note_refs)
        < expected_note_ref_count
    ):
        redacted_pipeline_refs = _verified_redacted_pipeline_inspiration_refs(
            itinerary, messages, events,
        )
        pipeline_note_refs = _merge_verified_inspiration_refs(
            pipeline_note_refs, redacted_pipeline_refs,
        )
    inspiration_refs_bound = _bound_inspiration_ref_count(
        itinerary, note_bindings, pipeline_note_refs,
    )
    transport_required_edges, transport_rebuilt_verified, transport_coverage_closed = (
        _transport_coverage_quality(itinerary, expected, messages)
    )
    from agent.itinerary.manual_transfers import disclosed_manual_transfers

    manual_transfers = disclosed_manual_transfers(itinerary)
    transport_delivery_ready = _transport_coverage_quality(itinerary, expected, messages, allow_manual=True)[2]
    issues = result.get("issues") or []
    # 同一段落会被拆成"父项 + route_steps/alternatives 子项"分别报一次，
    # 直接累加会把一处缺陷算成三条。按顶层路径去重（transport[1] 与其子项算一条）。
    unsupported_paths = {
        re.sub(r"\.(?:route_steps|alternatives)\[\d+\]", "", match.group(1))
        for issue in issues
        if (match := re.search(r"^hallucination_suspect:\s*([^\s]+)", str(issue)))
    }
    unsupported = len(unsupported_paths)
    request_text = "\n".join(user_request_texts(messages))
    explicit_walk_limit = requested_walking_limit_m(request_text)
    walking_expected = expected if explicit_walk_limit is None else {
        **expected, "walking_limit_km": explicit_walk_limit / 1000,
    }
    walking_limit_status = _walking_limit_quality_status(itinerary, walking_expected, messages)
    raw_estimate = itinerary.get("budget_estimate")
    estimate = raw_estimate if isinstance(raw_estimate, dict) else {}
    requested_budget = (itinerary.get("request_summary") or {}).get("budget_cny")
    estimated_total = estimate.get("total_cny")
    requested_budget_number = _finite_budget_number(requested_budget)
    estimated_total_number = _finite_budget_number(estimated_total)
    budget_overage = (
        round(max(estimated_total_number - requested_budget_number, 0), 2)
        if estimated_total_number is not None and requested_budget_number is not None
        else None
    )
    budget_limit_requested = (
        requested_budget is not None or expected.get("budget_cny") is not None
    )
    budget_breakdown_valid = _valid_budget_breakdown(estimate, estimated_total)
    budget_check_passed = not budget_limit_requested or (
        estimated_total_number is not None
        and requested_budget_number is not None
        and budget_overage == 0
        and budget_breakdown_valid
    )
    required_places = expected.get("required_places", [])
    recognized_place_suffixes = ("历史街区", "风景名胜区")

    def place_key(value: str) -> str:
        key = re.sub(r"[\W_]+", "", value).casefold()
        for suffix in recognized_place_suffixes:
            normalized_suffix = re.sub(r"[\W_]+", "", suffix).casefold()
            if key.endswith(normalized_suffix):
                return key[: -len(normalized_suffix)]
        return key

    def matches_required_place(place: dict, requested: str) -> bool:
        if any(parent for _, parent in activity_place_identities(
            str(place.get("name") or ""), requested_names=[requested]
        )) and not place_identity_matches(requested, str(place.get("name") or "")):
            return False
        requested_key = place_key(requested)
        if any(
            place_key(str(place.get(key) or "")) == requested_key
            for key in ("name", "query_name")
        ):
            return True
        if any(
            place_alias_matches(requested, str(place.get(key) or ""))
            for key in ("name", "query_name")
        ):
            return True
        normalized_name = re.sub(r"[\W_]+", "", str(place.get("name") or "")).casefold()
        for suffix in recognized_place_suffixes:
            marker = re.sub(r"[\W_]+", "", suffix).casefold()
            parent, separator, _child = normalized_name.partition(marker)
            if separator and requested_key and parent.endswith(requested_key):
                return True
        return False

    resolved_required_places = sum(
        any(matches_required_place(place, requested) for place in places)
        for requested in required_places
    )
    required_places_pending = sum(
        any(
            place_identity_matches(requested, str(pending))
            for pending in map_pending
        )
        for requested in required_places
    )
    required_places_attached_to_activities = 0
    for requested in required_places:
        matching_place_ids = {
            str(place.get("id"))
            for place in places
            if matches_required_place(place, requested) and place.get("id")
        }
        if not matching_place_ids:
            continue
        if any(
            any(place_identity_matches(requested, name) for name, _ in activity_place_identities(
                str(item.get("title") or ""), str(item.get("kind") or "activity"), [requested]
            ))
            and matching_place_ids.intersection(item.get("place_ids") or [])
            for day in itinerary.get("days", [])
            for item in day.get("items", [])
        ):
            required_places_attached_to_activities += 1
    expected_weather = any("weather_forecast" in fragment for fragment in expected.get("tools", []))
    required_weather_days = 0 if not expected_weather else None
    if expected_weather:
        if expected.get("start_date") and expected.get("end_date"):
            try:
                required_weather_days = (date.fromisoformat(expected["end_date"]) - date.fromisoformat(expected["start_date"])).days + 1
                if required_weather_days <= 0:
                    required_weather_days = None
            except ValueError:
                required_weather_days = None
        elif seg_ranges := _expected_city_segment_ranges(expected):
            required_weather_days = sum(
                (date.fromisoformat(e) - date.fromisoformat(s)).days + 1
                for _, s, e in seg_ranges
            )
    expected_rail = any("rail__" in fragment for fragment in expected.get("tools", []))
    call_args = {}
    for event in calls:
        args = event.get("raw_arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        call_id = event.get("call_id") or event.get("id") or event.get("tool_call_id")
        if isinstance(args, dict) and call_id:
            call_args[call_id] = (event.get("name"), args)
    successful_rail = []
    successful_rail_call_ids = set()
    for event in results:
        call = call_args.get(event.get("call_id") or event.get("tool_call_id"))
        if event.get("ok") is True and call and call[0] == "rail__get-tickets":
            successful_rail.append(call[1])
            successful_rail_call_ids.add(event.get("call_id") or event.get("tool_call_id"))
    expected_rail_routes = _expected_rail_routes(expected) if expected_rail else []
    rail_directions = sum(
        any(
            _rail_arg_matches_city(args.get("fromStation"), origin)
            and _rail_arg_matches_city(args.get("toStation"), destination)
            and args.get("date") == day
            for args in successful_rail
        )
        for origin, destination, day in expected_rail_routes
    )
    has_rail_scope = expected_rail and all(expected.get(key) for key in ("origin", "destination", "start_date"))
    if expected.get("city_segments") or expected.get("rail_routes") or expected.get("one_way"):
        required_rail_directions = (
            len(expected_rail_routes)
            if (expected_rail and expected_rail_routes)
            else (None if expected_rail else 0)
        )
    else:
        required_rail_directions = (
            2 if has_rail_scope and expected.get("end_date") else
            1 if has_rail_scope else None if expected_rail else 0
        )
    selected_rail_directions = set()
    for item in coverage:
        if item.get("kind") != "intercity" or item.get("status") != "verified":
            continue
        evidence_id = item.get("evidence_id")
        call = call_args.get(evidence_id)
        if not evidence_id or evidence_id not in successful_rail_call_ids or not call:
            continue
        name, args = call
        if name != "rail__get-tickets":
            continue
        for origin, destination, day in expected_rail_routes:
            if (
                _rail_arg_matches_city(args.get("fromStation"), origin)
                and _rail_arg_matches_city(args.get("toStation"), destination)
                and args.get("date") == day
            ):
                selected_rail_directions.add((origin, destination, day))
    selected_rail_legs = len(selected_rail_directions)
    from agent.itinerary.experience import sight_count
    from agent.itinerary.schedule import route_schedule_check
    from agent.schemas import Itinerary

    attraction_counts = [sight_count(day.get("items", [])) for day in itinerary.get("days", [])]
    try:
        schedule_conflicts, schedule_warnings = route_schedule_check(Itinerary.model_validate(itinerary), messages=messages)
    except (TypeError, ValueError):
        schedule_conflicts, schedule_warnings = [], []
    minimum = expected.get("daily_attractions_min")
    maximum = expected.get("daily_attractions_max")
    explicit_sight_cap = daily_sight_count_bounds(request_text, explicit_maximum=True)
    if explicit_sight_cap:
        if explicit_sight_cap[0] is not None:
            minimum = explicit_sight_cap[0]
        maximum = explicit_sight_cap[1]
    attraction_count_issues = [
        f"day_{index + 1}:{count}"
        for index, count in enumerate(attraction_counts)
        if minimum is not None and count < minimum
    ]
    if (minimum is not None or maximum is not None) and not attraction_counts:
        attraction_count_issues.append("missing_days")
    if maximum is not None:
        advisories = itinerary.get("advisories") or []
        answer = itinerary.get("answer") or ""
        for index, count in enumerate(attraction_counts):
            if count <= maximum:
                continue
            if explicit_sight_cap:
                attraction_count_issues.append(f"day_{index + 1}:{count}")
                continue
            day = itinerary["days"][index]
            matching = [item for item in advisories if isinstance(item, dict)
                        and item.get("code") == "daily_sights_exceeded"
                        and item.get("date") == day.get("date")
                        and item.get("actual") == count
                        and item.get("recommended_max") == maximum
                        and item.get("excess") == count - maximum]
            if len(matching) != 1 or not matching[0].get("message") or matching[0]["message"] not in answer:
                attraction_count_issues.append(f"day_{index + 1}:missing_excess_notice")
    request_origin = str(expected.get("origin") or (itinerary.get("request_summary") or {}).get("origin") or "")
    request_destination = str(expected.get("destination") or (itinerary.get("request_summary") or {}).get("destination") or "")
    pending_intercity = [
        item for item in coverage
        if item.get("kind") == "intercity" and item.get("status") not in {"verified", "not_required"}
    ]
    disclosed_rail_gap_keys = _disclosed_intercity_rail_gap_keys(itinerary)
    disclosed_intercity_rail_gaps = sum(
        (
            item.get("day_index"),
            intercity_city_key(str(item.get("from_name") or "")),
            intercity_city_key(str(item.get("to_name") or "")),
        )
        in disclosed_rail_gap_keys
        for item in pending_intercity
    )
    city_pair_return_candidates = sum(
        not item.get("evidence_id")
        and intercity_city_key(str(item.get("from_name") or "")) == intercity_city_key(request_destination)
        and intercity_city_key(str(item.get("to_name") or "")) == intercity_city_key(request_origin)
        for item in pending_intercity
    )
    expected_note_body = any("search_notes" in fragment for fragment in expected.get("tools", []))
    flow = {
        "attempted_tool_count": len(attempted),
        "successful_tool_count": len(succeeded),
        "failed_tool_count": len(failed_tools),
        "source_condition_counts": dict(source_condition_counts),
        "run_status": result.get("status"),
        "ended_by_guard": result.get("status") in GUARD_CUT_STATUSES,
        "recovered_after_guard": (
            result.get("status") in GUARD_CUT_STATUSES and _recoverable_itinerary(result)
        ),
        "flow_passed": not bool(check_turn(result, expected, events)),
    }
    final_validation = next((
        event for event in reversed(events)
        if event.get("event") == "output_validated"
        and (not result.get("run_id") or event.get("run_id") == result["run_id"])
    ), None)
    content = {
        "final_output_validated": bool(itinerary) and final_validation is not None and (
            final_validation.get("schema_ok") is True and final_validation.get("issues") == []
        ),
        "weather_days_verified": len(verified_weather_days),
        "weather_days_required": required_weather_days,
        "map_places_resolved": len(places),
        "map_places_pending": len(map_pending),
        "requested_places_resolved": resolved_required_places,
        "requested_places_required": len(required_places),
        "requested_places_pending": required_places_pending,
        "requested_places_attached_to_activities": required_places_attached_to_activities,
        "transport_legs_verified": transport_verified,
        "transport_legs_required": transport_required,
        "transport_legs_not_required": sum(item.get("status") == "not_required" for item in coverage),
        "transport_legs_self_arranged": sum(item.get("status") == "self_arranged" for item in coverage),
        "transport_legs_manual_arrangement": len(manual_transfers),
        "transport_delivery_ready": transport_delivery_ready,
        "transport_required_edges": transport_required_edges,
        "transport_rebuilt_edges_verified": transport_rebuilt_verified,
        "transport_coverage_closed": transport_coverage_closed,
        "intercity_pending": len(pending_intercity),
        "disclosed_intercity_rail_gaps": disclosed_intercity_rail_gaps,
        "intercity_pending_without_evidence_id": sum(not item.get("evidence_id") for item in pending_intercity),
        "intercity_city_pair_return_without_evidence_id": city_pair_return_candidates,
        "rail_directions_with_successful_result": rail_directions,
        "rail_directions_required": required_rail_directions,
        "selected_rail_legs_with_evidence": selected_rail_legs,
        "selected_rail_legs_required": required_rail_directions,
        "nonempty_note_bodies": nonempty_note_bodies,
        "note_bodies_required": 1 if expected_note_body else 0,
        "inspiration_refs_bound": inspiration_refs_bound,
        "unsupported_tool_claims": unsupported,
        "constraint_issue_count": sum(str(issue).startswith(("constraint_unverified:", "constraint_exceeded:")) for issue in issues),
        # 硬约束"真的被违反"与"没法核验"是两件事：前者是交付缺陷，后者属于
        # 证据不全（已在 unconfirmed 里如实标注），不该按违反处理。
        "constraint_exceeded_count": sum(
            str(issue).startswith("constraint_exceeded:") for issue in issues
        ),
        "disclosed_constraint_exceeded_count": sum(
            str(issue).startswith("constraint_exceeded:") and is_disclosed_issue(str(issue), itinerary)
            for issue in issues
        ),
        "budget_overage_disclosed": budget_overage_disclosed(itinerary),
        "walking_limit_disclosed": walking_limit_disclosed(itinerary),
        "request_issue_count": sum(str(issue).startswith("request_mismatch:") for issue in issues),
        "route_fact_issue_count": sum(str(issue).startswith("route_fact_unverified:") for issue in issues),
        "rail_fact_issue_count": sum(str(issue).startswith(("rail_fact_unverified:", "rail_evidence_mismatch:")) for issue in issues),
        "walking_limit_status": walking_limit_status,
        "daily_attraction_counts": attraction_counts,
        "daily_attraction_count_issues": len(attraction_count_issues),
        "budget_overage_cny": budget_overage,
        "budget_breakdown_valid": budget_breakdown_valid if budget_limit_requested else None,
        "budget_unpriced_count": estimate.get("unpriced_count", 0),
        "schema_and_schedule_issue_count": sum(str(issue).startswith(("schema_invalid:", "schedule_conflict:")) for issue in issues),
        "route_schedule_warning_count": len(schedule_warnings),
        "route_schedule_conflict_count": len(schedule_conflicts),
    }
    map_summary = next(
        (
            event for event in reversed(events)
            if event.get("event") == "run_progress"
            and event.get("diagnostic_kind") == "map_completion"
        ),
        None,
    )
    if isinstance(map_summary, dict):
        diagnostic_keys = {
            "geocode_calls", "geocode_deferred_calls", "geocode_success_results", "geocode_accepted_evidence",
            "map_places_attached", "map_points_referenced_by_activities", "map_pending",
            "pending_with_accepted_geocode_evidence", "route_calls", "route_deferred_calls", "route_success_results",
            "map_deferred_calls",
            "map_calls_used", "map_call_limit", "map_call_limit_reached", "map_time_limit_reached",
            "geocode_pending_exact_query_calls", "geocode_accepted_candidates",
            "geocode_candidates_deduplicated", "geocode_accepted_but_not_attached",
            "geocode_all_calls", "geocode_all_pending_exact_query_calls",
            "geocode_all_accepted_candidates", "geocode_all_candidates_deduplicated",
            "geocode_all_accepted_but_not_attached",
            "map_points_removed_as_outliers",
            *(f"geocode_rejected_by_{reason}" for reason in _GEOCODE_REJECTION_REASONS),
            *(f"geocode_pending_rejected_by_{reason}" for reason in _GEOCODE_REJECTION_REASONS),
            *(f"geocode_all_rejected_by_{reason}" for reason in _GEOCODE_REJECTION_REASONS),
            *(f"geocode_all_pending_rejected_by_{reason}" for reason in _GEOCODE_REJECTION_REASONS),
            *(f"transport_{kind}_{status}" for kind in ("local", "arrival", "departure", "intercity")
              for status in ("verified", "pending", "failed", "deferred", "not_required", "self_arranged")),
        }
        content["map_completion_diagnostics"] = {
            key: map_summary[key]
            for key in diagnostic_keys
            if isinstance(map_summary.get(key), (int, bool))
        }
    if expected.get("clarify"):
        classification = "needs_information"
    elif result.get("status") in GUARD_CUT_STATUSES:
        # Never a normal pass: an abnormal termination stays visible even when
        # it still left a usable itinerary behind.
        classification = (
            "recovered_after_guard" if _recoverable_itinerary(result) else "failed"
        )
    elif result.get("status") in {"failed", "timeout", "cancelled", "budget"} or not itinerary:
        run_end = next((event for event in reversed(events) if event.get("event") == "run_end"), {})
        status_code = run_end.get("error_status")
        classification = (
            "provider_unavailable"
            if run_end.get("error_stage") == "llm_service" and type(status_code) is int and status_code >= 500
            else "failed"
        )
    else:
        expected_tool_results = all(
            any(fragment in tool_name for tool_name in succeeded)
            for fragment in expected.get("tools", [])
        )
        # Every gate condition is named so a partial verdict always explains
        # itself; an unexplained "all green but partial" is not debuggable.
        gate_conditions = {
            "final_output_validated": content["final_output_validated"],
            "flow_passed": flow["flow_passed"],
            "expected_tool_results": expected_tool_results,
            "weather_days_verified": (
                not expected_weather
                or required_weather_days is not None
                and len(verified_weather_days) == required_weather_days
            ),
            "requested_places_resolved": resolved_required_places == len(required_places),
            "transport_coverage_closed": transport_coverage_closed,
            "requested_places_attached": (
                not required_places or required_places_attached_to_activities == len(required_places)
            ),
            "rail_directions_queried": (
                not expected_rail
                or required_rail_directions is not None
                and rail_directions == required_rail_directions
            ),
            "rail_legs_selected": (
                not expected_rail
                or required_rail_directions is not None
                and selected_rail_legs >= required_rail_directions
            ),
            "note_body_and_refs": (
                not expected_note_body or nonempty_note_bodies > 0 and inspiration_refs_bound > 0
            ),
            "no_unsupported_tool_claims": unsupported == 0,
            "budget_within_request": budget_check_passed,
            "no_schema_or_schedule_issues": content["schema_and_schedule_issue_count"] == 0,
            "route_schedule_evidence": not schedule_conflicts and not schedule_warnings,
            "no_constraint_issues": content["constraint_issue_count"] == 0,
            "no_request_issues": content["request_issue_count"] == 0,
            "no_route_fact_issues": content["route_fact_issue_count"] == 0,
            "walking_within_limit": (
                walking_expected.get("walking_limit_km") is None
                or content["walking_limit_status"] == "within_limit"
                or explicit_walk_limit is None and content["walking_limit_status"] == "exceeded"
                and _walking_excess_disclosed(itinerary)
            ),
            "no_attraction_count_issues": not attraction_count_issues,
            "no_map_pending": not map_pending,
        }
        gate_failures = [name for name, passed in gate_conditions.items() if not passed]
        requirements_met = not gate_failures
        content["gate_failures"] = gate_failures
        if budget_overage:
            content["gate_failure_detail"] = {
                "budget_overage_cny": budget_overage,
                "budget_estimated_cny": estimated_total_number,
                "budget_requested_cny": requested_budget_number,
            }
        classification = "complete_verified" if requirements_met else "partial_verified"
    if classification == "failed":
        content["gate_failures"] = ["flow_passed"]
        content["gate_failure_detail"] = {"termination_status": result.get("status")}
    from agent.itinerary.review import experience_assessment

    query = next((m.get("content") or "" for m in messages or [] if m.get("role") == "user"), "")
    experience = experience_assessment(itinerary, query) if itinerary else {"status": "not_assessed", "issues": [], "advisories": []}
    return {
        "flow": flow, "content": content, "classification": classification, "experience": experience,
        "diagnostics": _run_diagnostics(result, events, messages),
    }


def _valid_budget_breakdown(estimate: dict, total: Any) -> bool:
    if not isinstance(estimate, dict) or _finite_budget_number(total) is None:
        return False
    if Decimal(str(total)) < 0:
        return False
    breakdown = estimate.get("breakdown")
    if not isinstance(breakdown, list) or not breakdown:
        return False
    amounts: list[Decimal] = []
    unpriced_count = 0
    for line in breakdown:
        if not isinstance(line, dict) or not str(line.get("item") or "").strip():
            return False
        amount = line.get("amount_cny")
        if amount is None:
            unpriced_count += 1
            continue
        if _finite_budget_number(amount) is None or Decimal(str(amount)) < 0:
            return False
        amounts.append(Decimal(str(amount)))
    if unpriced_count != estimate.get("unpriced_count", 0) or not amounts:
        return False
    total_amount = Decimal(str(total))
    precision = max(
        28,
        *(len(value.as_tuple().digits) + max(value.adjusted() + 1, 0) + 4 for value in [total_amount, *amounts]),
    ) + len(amounts).bit_length() + 4
    try:
        with localcontext() as context:
            context.prec = precision
            total_cents = total_amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            breakdown_cents = sum(amounts, Decimal(0)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP,
            )
    except InvalidOperation:
        return False
    return breakdown_cents == total_cents


def _finite_budget_number(value: Any) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _walking_excess_disclosed(itinerary: dict) -> bool:
    ledger = itinerary.get("walking_coverage") or []
    exceeded = [row for row in ledger if isinstance(row, dict) and row.get("status") == "exceeded"]
    if not exceeded or any(row.get("missing_segment_ids") for row in ledger if isinstance(row, dict)):
        return False
    notes = itinerary.get("unconfirmed") or []
    answer = itinerary.get("answer") or ""
    for row in exceeded:
        try:
            distance = float(row["known_distance_m"])
            limit = float(row["limit_m"])
            expected = (f"步行上限已超出：{row['date']}已核验至少{distance / 1000:g}公里，"
                        f"超过每日建议{limit / 1000:g}公里至少{(distance - limit) / 1000:g}公里。")
        except (KeyError, TypeError, ValueError):
            return False
        if expected not in notes or expected not in answer:
            return False
    return True


def _walking_limit_quality_status(
    itinerary: dict, expected: dict, messages: list[dict] | None,
) -> str:
    requested_limit = expected.get("walking_limit_km")
    if requested_limit is None:
        return "not_requested"
    if (
        isinstance(requested_limit, bool)
        or not isinstance(requested_limit, (int, float))
        or not math.isfinite(float(requested_limit))
        or requested_limit < 0
    ):
        return "pending"
    ledger = itinerary.get("walking_coverage")
    if not isinstance(messages, list) or not messages or not isinstance(ledger, list):
        return "pending"
    if not ledger:
        return "pending"
    try:
        from agent.itinerary.walking import build_daily_walking_coverage
        from agent.schemas import DailyWalkingCoverage, Itinerary

        plan = Itinerary.model_validate(itinerary)
        rebuilt = build_daily_walking_coverage(
            plan, messages, limit_m=float(requested_limit) * 1000,
        )
        claimed = [
            DailyWalkingCoverage.model_validate(row).model_dump(mode="json")
            for row in ledger
        ]
        rebuilt_data = [row.model_dump(mode="json") for row in rebuilt]
    except (TypeError, ValueError):
        return "pending"
    if claimed != rebuilt_data:
        try:
            from agent.itinerary.assembler import build_city_aware_walking_coverage

            city_aware = build_city_aware_walking_coverage(
                plan, messages, limit_m=float(requested_limit) * 1000,
            )
            city_aware_data = [row.model_dump(mode="json") for row in city_aware]
            if city_aware_data and claimed == city_aware_data:
                rebuilt = city_aware
                rebuilt_data = city_aware_data
        except (TypeError, ValueError):
            pass
    if not rebuilt_data or claimed != rebuilt_data:
        return "pending"
    statuses = [row.status for row in rebuilt]
    if "exceeded" in statuses:
        return "exceeded"
    if "pending" in statuses:
        return "pending"
    return "within_limit"


def source_hashes(root: Path, suite_file: Path) -> dict[str, str]:
    paths = [
        *root.joinpath("agent").rglob("*.py"),
        *root.joinpath("config").glob("*.yaml"),
        *root.joinpath(".mcp").glob("*/package*.json"),
        *root.joinpath("scripts/rednote").glob("*.cjs"),
        *root.joinpath("web/src").rglob("*.ts"),
        *root.joinpath("web/src").rglob("*.tsx"),
        *root.joinpath("web/src").rglob("*.css"),
        *root.joinpath("web/src").rglob("*.test.*"),
        *root.joinpath("web/src").rglob("*.spec.*"),
        *root.joinpath("web/public").rglob("*"),
        *root.joinpath("web/tests/fixtures").rglob("*"),
        *root.joinpath("web/tests").rglob("*.js"),
        *root.joinpath("web/tests").rglob("*.mjs"),
        *root.joinpath("web/tests").rglob("*.cjs"),
        *root.joinpath("tests").rglob("*.py"),
        *root.joinpath("tests/fixtures").rglob("*.json"),
        *root.joinpath("tests").rglob("*.js"),
        *root.joinpath("tests").rglob("*.mjs"),
        *root.joinpath("tests").rglob("*.cjs"),
        root / "scripts/evaluation/evaluate_travel_prompts.py",
        root / "requirements.lock",
        root / "web/index.html",
        root / "web/vite.config.ts",
        root / "web/package.json",
        root / "web/package-lock.json",
        suite_file,
    ]
    result = {}
    for path in sorted({path.resolve() for path in paths if path.is_file()}):
        try:
            label = path.relative_to(root.resolve()).as_posix()
        except ValueError:
            label = f"external-suite/{path.name}"
        result[label] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def prepare_output_directory(path: Path) -> None:
    """Refuse to mix a new acceptance run with existing artifacts."""
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"评测输出目录非空，请为本批使用新的目录：{path}")
    path.mkdir(parents=True, exist_ok=True)


def materialize_live_suite(source: Path, target: Path, today: date) -> Path:
    """Shift a copy by whole weeks, preserving multi-turn and weekday relations."""
    cases = load_suite(source)
    dates = [date.fromisoformat(turn["expected"][key])
             for case in cases for turn in case["turns"]
             for key in ("start_date", "end_date") if (turn.get("expected") or {}).get(key)]
    if not dates:
        raise ValueError("用例没有可用于整体平移的明确日期")
    first = min(dates)
    shift = timedelta(days=max(0, ((today + timedelta(days=3) - first).days + 6) // 7) * 7)
    if max(dates) + shift > today + timedelta(days=14):
        raise ValueError("平移后超出实时预报/车票窗口，请调整用例跨度")
    pattern = re.compile(
        r"(?:(?P<year>\d{4})年)?(?P<month>\d{1,2})月(?P<day>\d{1,2})日"
        r"(?:(?P<separator>\s*(?:至|到|[-—~～])\s*)"
        r"(?:(?P<end_year>\d{4})年)?(?:(?P<end_month>\d{1,2})月)?"
        r"(?P<end_day>\d{1,2})日)?"
    )
    mapping = {}
    for case in cases:
        case_date = next(
            (date.fromisoformat(turn["expected"][key])
             for turn in case["turns"]
             for key in ("start_date", "end_date") if (turn.get("expected") or {}).get(key)),
            first,
        )
        year = case_date.year
        for turn in case["turns"]:
            def replace(match):
                nonlocal year
                explicit_year = match["year"]
                if explicit_year:
                    year = int(explicit_year)
                original = date(year, int(match["month"]), int(match["day"]))

                def shift_date(value):
                    updated = value + shift
                    mapping[value.isoformat()] = updated.isoformat()
                    return f"{updated.year}年{updated.month}月{updated.day}日"

                shifted = shift_date(original)
                if not match["separator"]:
                    return shifted
                end_year = int(match["end_year"]) if match["end_year"] else year
                end_month = int(match["end_month"]) if match["end_month"] else original.month
                end_day = int(match["end_day"])
                if not match["end_year"] and match["end_month"] and end_month < original.month:
                    end_year += 1
                elif not match["end_year"] and not match["end_month"] and end_day < original.day:
                    next_month = (original.replace(day=1) + timedelta(days=32)).replace(day=1)
                    end_year, end_month = next_month.year, next_month.month
                end = date(end_year, end_month, end_day)
                if end < original:
                    raise ValueError(f"日期区间结束早于开始：{match[0]}")
                year = end.year
                return shifted + match["separator"] + shift_date(end)

            turn["query"] = pattern.sub(replace, turn["query"])
            expected = turn.get("expected") or {}
            for key in ("start_date", "end_date"):
                if expected.get(key):
                    original = expected[key]
                    updated = (date.fromisoformat(original) + shift).isoformat()
                    mapping[original] = updated
                    expected[key] = updated
            if isinstance(expected.get("rail_routes"), list):
                for route in expected["rail_routes"]:
                    if isinstance(route, dict) and isinstance(route.get("date"), str):
                        try:
                            orig_d = route["date"]
                            upd_d = (date.fromisoformat(orig_d) + shift).isoformat()
                            mapping[orig_d] = upd_d
                            route["date"] = upd_d
                        except ValueError:
                            pass
            turn["query"] = re.sub(
                r"\b\d{4}-\d{2}-\d{2}\b",
                lambda match: (date.fromisoformat(match[0]) + shift).isoformat(),
                turn["query"],
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"实时用例副本已存在：{target}")
    target.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
    target.with_suffix(".dates.json").write_text(json.dumps({"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "shift_days": shift.days, "mapping": mapping}, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


@contextmanager
def evaluation_lock(path: Path):
    """Hold a process-scoped lock; the OS releases it even after a crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("已有评测正在运行，请等待其结束。") from error
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("已有评测正在运行，请等待其结束。") from error
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


async def preflight_travel_services(registry: Any) -> dict[str, Any]:
    """Probe required live evidence without recording query responses or credentials."""
    from datetime import UTC, datetime

    from agent.integrations.diandian import (
        protect_rednote_search_result,
        public_detail_result,
    )
    from agent.integrations.evidence import restore_envelope
    from agent.integrations.notes import extract_source_fields, select_detail_cards

    report: dict[str, Any] = {}

    async def call(name: str, args: dict[str, Any], timeout: int = 40, **options: Any) -> dict[str, Any]:
        if registry.get(name) is None:
            return {"ok": False, "error": {"code": "NOT_REGISTERED"}}
        try:
            raw = await asyncio.wait_for(registry.execute(name, args, **options), timeout=timeout)
            return await restore_envelope(json.loads(raw))
        except (TimeoutError, ValueError, TypeError, OSError) as error:
            return {"ok": False, "error": {"code": type(error).__name__}}

    async def check(label: str, name: str, args: dict[str, Any], timeout: int = 40, **options: Any) -> dict[str, Any]:
        result = await call(name, args, timeout, **options)
        report[label] = {"ok": result.get("ok") is True,
                         "error_code": (result.get("error") or {}).get("code")}
        return result

    day = (datetime.now(UTC) + timedelta(hours=8, days=2)).date().isoformat()
    rail = await check("rail", "rail__get-tickets", {"date": day, "fromStation": "上海", "toStation": "杭州",
        "trainFilterFlags": "G", "earliestStartTime": 0, "latestStartTime": 24,
        "sortFlag": "duration", "sortReverse": False, "limitedNum": 3, "format": "json"})
    try:
        rail_data = rail.get("data")
        if isinstance(rail_data, str):
            rail_data = json.loads(rail_data)
        report["rail"]["ok"] &= isinstance(rail_data, (dict, list))
    except (TypeError, ValueError):
        report["rail"]["ok"] = False
    weather = await check("weather", "open_meteo__weather_forecast", {"latitude": 30.25, "longitude": 120.16,
        "daily": ["temperature_2m_max"], "forecast_days": 1, "timezone": "Asia/Shanghai"}, 50)
    try:
        weather_data = weather.get("data")
        if isinstance(weather_data, str):
            weather_data = json.loads(weather_data)
        report["weather"]["ok"] &= isinstance(weather_data, dict) and bool((weather_data.get("daily") or {}).get("time"))
    except (TypeError, ValueError, AttributeError):
        report["weather"]["ok"] = False
    geo = await check("geocode", "data__amap_geocode", {"address": "西湖", "city": "杭州"})
    report["geocode"]["ok"] &= bool(geo.get("data"))
    route = await check("route", "data__amap_route", {"origin": "120.148,30.258", "destination": "120.154,30.260", "mode": "walking", "city": "杭州"})
    report["route"]["ok"] &= bool(route.get("data"))
    private_urls: dict[str, str] = {}
    search = await check("rednote_search", "rednote__search_notes", {"keywords": "杭州西湖旅行", "limit": 3}, 180,
                         result_filter=lambda result: protect_rednote_search_result(result, private_urls))
    cards = select_detail_cards(search.get("data"), destination="杭州", limit=3)
    report["rednote_search"]["ok"] &= bool(cards)
    report["rednote_body"] = {"ok": False, "error_code": "NO_SEARCH_RESULT"}
    for card in cards:
        url = private_urls.get(card.get("note_identity"), card["url"])
        body = await check("rednote_body", "rednote__get_note_content", {"url": url}, 45,
                           result_filter=public_detail_result)
        if body.get("ok") and extract_source_fields(body.get("data"), card=card)["evidence_bound"]:
            break
        report["rednote_body"]["ok"] = False
        if (body.get("error") or {}).get("code") not in {None, "REDNOTE_DETAIL_UNAVAILABLE"}:
            break
    for item in report.values():
        if not item["ok"] and not item.get("error_code"):
            item["error_code"] = "INVALID_RESPONSE"
    return report


async def run_formal_preflight(output: Path) -> None:
    from agent.integrations.setup import build_registry

    report: dict[str, Any] = {}
    try:
        registry, gateway = await build_registry()
        try:
            report = await preflight_travel_services(registry)
            if report.get("rail", {}).get("error_code") == "NOT_REGISTERED":
                for server in gateway.server_status():
                    if server["alias"] == "rail" and server.get("error_code"):
                        report["rail"]["startup_error_code"] = server["error_code"]
                        break
        finally:
            await gateway.__aexit__(None, None, None)
    except Exception as error:  # noqa: BLE001 - persist sanitized preflight failure
        report["startup"] = {"ok": False, "error_code": type(error).__name__}
    path = output.parent / f"{output.name}.preflight.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not report or any(item.get("ok") is not True for item in report.values()):
        raise RuntimeError(f"正式评测预检失败，详见 {path}")


# 验收分级：complete 是目标，deliverable 是交付线，rejected 是缺陷。
GRADE_COMPLETE = "complete"
GRADE_DELIVERABLE = "deliverable"
GRADE_REJECTED = "rejected"
GRADE_PROVIDER_UNAVAILABLE = "provider_unavailable"


def quality_grade(entry: dict) -> str:
    """区分业务结果与上游服务不可用：complete / deliverable / rejected / provider_unavailable。

    * ``complete``：全项核验通过（``complete_verified``），是目标但不是交付门槛；
    * ``deliverable``：``partial_verified`` / ``recovered_after_guard``，证据没查全
      或工具抖动过，但如实标注、无造假、点名地点全落位、预算自洽、硬约束没被违反；
    * ``rejected``：行程存在业务缺陷或流程异常；
    * ``provider_unavailable``：模型上游返回HTTP 5xx，本轮没有业务结果可评。

    这样一批结果不会因为"差一项证据"整体判死，缺口能被单独看见。
    """
    expected = entry.get("expected") or {}
    quality = entry.get("quality") or {}
    classification = quality.get("classification")
    provider_failure = (quality.get("diagnostics") or {}).get("provider_failure") or {}
    if (classification == GRADE_PROVIDER_UNAVAILABLE
            and type(provider_failure.get("http_status")) is int
            and provider_failure["http_status"] >= 500):
        return GRADE_PROVIDER_UNAVAILABLE
    if (entry.get("failures") or entry.get("failure_count")
            or entry.get("source_snapshot_valid") is False
            or entry.get("status") in {"failed", "timeout", "cancelled", "budget", "loop_detected"}):
        return GRADE_REJECTED
    if expected.get("clarify"):
        return GRADE_DELIVERABLE if classification == "needs_information" else GRADE_REJECTED
    # 不再用 flow_passed 一票否决：它把"工具抖动一次"和"内容造假"混在一起。
    # 真正的结果由 classification 判定（failed/loop_detected 在这里就出局），
    # 内容层面再由下面的检查兜底。
    if classification not in {
        "complete_verified",
        "partial_verified",
        "recovered_after_guard",
    }:
        return GRADE_REJECTED
    content = quality.get("content") or {}
    if content.get("final_output_validated") is not True:
        return GRADE_REJECTED
    if content.get("unsupported_tool_claims"):
        return GRADE_REJECTED
    if (content.get("route_schedule_conflict_count") or content.get("route_fact_issue_count") or content.get("rail_fact_issue_count")
            or content.get("schema_and_schedule_issue_count") or _unexcused_intercity_pending(content, expected)
            or content.get("transport_delivery_ready") is False):
        return GRADE_REJECTED
    required = content.get("requested_places_required") or 0
    if required and (content.get("requested_places_resolved") or 0) < required:
        return GRADE_REJECTED
    if content.get("requested_places_pending"):
        return GRADE_REJECTED
    if content.get("budget_breakdown_valid") is False:
        return GRADE_REJECTED
    if (content.get("budget_overage_cny") or 0) > 0 and content.get("budget_overage_disclosed") is not True:
        return GRADE_REJECTED
    if content.get("constraint_exceeded_count") is None:
        if content.get("constraint_issue_count"):
            return GRADE_REJECTED
    elif content.get("constraint_exceeded_count", 0) > content.get("disclosed_constraint_exceeded_count", 0):
        return GRADE_REJECTED
    experience = quality.get("experience") or {}
    if experience.get("status") in {"needs_revision", "not_assessed"}:
        return GRADE_REJECTED
    if experience.get("status") == "attention":
        return GRADE_DELIVERABLE
    if content.get("budget_unpriced_count", 0) > 0:
        return GRADE_DELIVERABLE
    return GRADE_COMPLETE if classification == "complete_verified" else GRADE_DELIVERABLE


def quality_grade_reason(entry: dict) -> str:
    """这一轮为什么被判 rejected；达交付线时返回空串。

    只报"不合格"没法排期：可能是造假、漏地点、待定位、预算、硬约束，也可能是
    loop/超时。把原因写出来，缺口才可分类处理。
    """
    expected = entry.get("expected") or {}
    quality = entry.get("quality") or {}
    classification = quality.get("classification")
    provider_failure = (quality.get("diagnostics") or {}).get("provider_failure") or {}
    if classification == "provider_unavailable" and provider_failure.get("http_status"):
        return f"上游模型服务不可用（HTTP {provider_failure['http_status']}）；本轮未生成行程，不计入业务质量评测"
    if entry.get("status") in {"failed", "timeout", "cancelled", "budget", "loop_detected"}:
        return f"运行终态不合格：{entry['status']}"
    if entry.get("failure_count") and not entry.get("failures"):
        return f"断言失败 {entry['failure_count']} 项"
    if entry.get("failures"):
        return "断言失败：" + "；".join(str(item) for item in (entry.get("failures") or [])[:2])
    if entry.get("source_snapshot_valid") is False:
        return "来源快照与运行不一致"
    if expected.get("clarify"):
        return "" if classification == "needs_information" else f"澄清轮返回 {classification}"
    if entry.get("source_snapshot_valid") is False:
        return "来源快照与运行不一致"
    if classification not in {"complete_verified", "partial_verified", "recovered_after_guard"}:
        return f"分类不合格：{classification}"
    content = quality.get("content") or {}
    if content.get("final_output_validated") is not True:
        return "最终输出校验未通过"
    if content.get("unsupported_tool_claims"):
        return f"无依据声明 {content.get('unsupported_tool_claims')} 条"
    if content.get("route_schedule_conflict_count") or content.get("schema_and_schedule_issue_count"):
        return "行程仍有明确排期或结构冲突"
    if (
        content.get("route_fact_issue_count")
        or content.get("rail_fact_issue_count")
        or _unexcused_intercity_pending(content, expected)
    ):
        return "交通事实或城际班次尚未通过核验"
    if content.get("transport_delivery_ready") is False:
        return "接驳仍缺少已核验路线或明确的本地自行安排说明"
    required = content.get("requested_places_required") or 0
    resolved = content.get("requested_places_resolved") or 0
    if required and resolved < required:
        return f"点名地点 {resolved}/{required} 未全部落位"
    if content.get("requested_places_pending"):
        return f"点名地点仍有 {content.get('requested_places_pending')} 个待定位"
    if content.get("budget_breakdown_valid") is False:
        return "预算拆分不自洽"
    if (content.get("budget_overage_cny") or 0) > 0 and content.get("budget_overage_disclosed") is not True:
        return "预算超额尚未完整说明"
    undisclosed_excess = ((content.get("constraint_exceeded_count") or 0)
                         - content.get("disclosed_constraint_exceeded_count", 0))
    if undisclosed_excess > 0:
        return f"硬约束被违反 {undisclosed_excess} 处"
    if content.get("constraint_exceeded_count") is None and content.get("constraint_issue_count"):
        return f"硬约束问题 {content.get('constraint_issue_count')} 处"
    experience = quality.get("experience") or {}
    if experience.get("status") == "needs_revision":
        return "行程体验需修正：" + "；".join(f["message"] for f in experience.get("issues", [])[:3])
    if experience.get("status") == "not_assessed":
        return "行程体验尚未评估"
    return ""


def quality_gate_pass(entry: dict) -> bool:
    """交付线：达到 ``deliverable`` 或 ``complete`` 都算通过。

    ``complete`` 是目标而非门槛——证据没查全但如实标注的行程照样可交付。
    具体分级见 :func:`quality_grade`。
    """
    return quality_grade(entry) in {GRADE_DELIVERABLE, GRADE_COMPLETE}


async def evaluate_suite(args: argparse.Namespace) -> bool:
    import httpx

    from agent.config import settings
    from agent.llm.router import get_router
    from agent.memory.store import MemoryStore
    from agent.web.app import create_app

    cases = load_suite(args.suite_file)
    prepare_output_directory(args.output)
    settings.wall_timeout_s = args.timeout
    settings.memory_enabled = True
    settings.external_rate_limit_db = str((args.output / "rate_limits.sqlite3").resolve())
    router = get_router()
    profile = evaluation_profile(args, router, settings)
    if router.profiles[profile].provider == "ollama":
        await preflight_local_model(router, profile)
    if getattr(args, "preflight", False) or (getattr(args, "quality_gate", False) and any(
        "get_note_content" in tool
        for case in cases if not args.cases or case["id"] in args.cases
        for turn in case["turns"] for tool in turn.get("expected", {}).get("tools", [])
    )):
        await run_formal_preflight(args.output)
    store = MemoryStore(str(args.output / "memory.sqlite3"))
    app = create_app(trace_dir=args.output / "runs", memory_factory=lambda: store, repair_enabled=False)
    manager = app.state.run_manager
    root = Path(__file__).resolve().parents[2]
    initial_hashes = source_hashes(root, args.suite_file)
    report = {"model_profile": profile, "local_only": args.local_only,
              "requested_num_ctx": settings.ollama_context_tokens if router.profiles[profile].provider == "ollama" else None,
              "cloud_fallback_enabled": settings.model_fallback_enabled,
              "quality_gate_enabled": getattr(args, "quality_gate", False),
              "timeout_seconds": args.timeout, "cases": [], "source_sha256": initial_hashes}
    active_case = None
    active_turn = None
    sensitive_bodies_by_session: dict[str, list[str]] = {}
    pending_memory_sessions: set[str] = set()
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            for case in cases:
                if args.cases and case["id"] not in args.cases:
                    continue
                row = {"case": case["id"], "turns": []}
                report["cases"].append(row)
                session_id = "acceptance-" + case["id"]
                pending_memory_sessions.add(session_id)
                sensitive_bodies_by_session.setdefault(session_id, [])
                for index, turn in enumerate(case["turns"], 1):
                    active_case, active_turn = case["id"], index
                    started = time.monotonic()
                    print(json.dumps({"case": case["id"], "turn": index, "phase": "starting"}), flush=True)
                    response = await client.post("/api/runs", json={
                        "query": turn["query"], "model_profile": profile,
                        "session_id": session_id,
                    })
                    entry = {"turn": index, "expected": turn.get("expected", {}),
                             "http_status": response.status_code}
                    if response.status_code == 202:
                        run_id = response.json()["run_id"]
                        record = manager.get(run_id)
                        await record.task
                        # Real UI responses may arrive while consolidation is still running.
                        # Do not manufacture a merged prompt or wait for background memory.
                        result = (await client.get(f"/api/runs/{run_id}")).json()
                        events_path = args.output / "runs" / f"{run_id}.jsonl"
                        try:
                            events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                        except (OSError, json.JSONDecodeError):
                            events = []
                        messages = None
                        messages_path = getattr(record, "messages_path", None)
                        if messages_path is not None and messages_path.is_file():
                            try:
                                loaded_messages = json.loads(messages_path.read_text(encoding="utf-8"))
                                messages = loaded_messages if isinstance(loaded_messages, list) else None
                            except (OSError, json.JSONDecodeError):
                                messages = None
                        source_snapshot_valid = source_hashes(root, args.suite_file) == initial_hashes
                        failures = []
                        redaction_counts = {}
                        quality = None
                        scoring_messages = deepcopy(messages) if isinstance(messages, list) else []
                        artifact_restore_completed = False
                        artifact_restore_counts = {
                            "restored_artifact_count": 0,
                            "missing_artifact_count": 0,
                            "rejected_reference_count": 0,
                            "unparseable_artifact_count": 0,
                            "redacted_artifact_skipped_count": 0,
                        }
                        try:
                            failures = check_turn(result, turn.get("expected", {}), events)
                            scoring_messages, artifact_restore_counts = (
                                _restore_artifact_evidence_in_memory(messages, root)
                            )
                            artifact_restore_completed = True
                            quality = quality_report(
                                result, turn.get("expected", {}), events, messages=scoring_messages,
                            )
                            quality["artifact_evidence_restoration"] = artifact_restore_counts
                        finally:
                            raw_messages = messages
                            if raw_messages is None and messages_path is not None and messages_path.is_file():
                                try:
                                    candidate = json.loads(messages_path.read_text(encoding="utf-8"))
                                    raw_messages = candidate if isinstance(candidate, list) else []
                                except (OSError, json.JSONDecodeError):
                                    raw_messages = []
                            if raw_messages and not artifact_restore_completed:
                                scoring_messages = deepcopy(raw_messages)
                                try:
                                    scoring_messages, _fallback_restore_counts = (
                                        _restore_artifact_evidence_in_memory(raw_messages, root)
                                    )
                                    artifact_restore_completed = True
                                except (OSError, UnicodeError, ValueError, RuntimeError):
                                    scoring_messages = deepcopy(raw_messages)
                            sensitive_bodies_by_session[session_id].extend(
                                _rednote_body_texts(scoring_messages)
                            )
                            safe_messages, message_redactions = _sanitize_rednote_messages(scoring_messages)
                            safe_events, event_redactions = _sanitize_rednote_events(events, scoring_messages)
                            artifact_redactions = _redact_external_rednote_artifacts(raw_messages, root)
                            if messages_path is not None:
                                messages_path.write_text(
                                    json.dumps(safe_messages, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8",
                                )
                            events_path.write_text(
                                "".join(
                                    json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
                                    for event in safe_events
                                ),
                                encoding="utf-8",
                            )
                            redaction_counts = {
                                "messages": message_redactions,
                                "events": event_redactions,
                                "external_artifacts": artifact_redactions,
                            }
                        entry.update(run_id=run_id, status=result.get("status"),
                                     itinerary_present=bool(result.get("itinerary")),
                                     event_counts=dict(Counter(e.get("event") for e in events)),
                                     failure_count=len(failures),
                                     source_snapshot_valid=source_snapshot_valid,
                                     quality=quality,
                                     persisted_redaction_counts=redaction_counts)
                        entry["actual_num_ctx"] = actual_num_ctx(events)
                        entry["actual_num_predict_counts"] = actual_num_predict_counts(events)
                        if not source_snapshot_valid:
                            entry["failure_count"] += 1
                        per_turn = {
                            "status": entry["status"],
                            "itinerary_present": entry["itinerary_present"],
                            "event_counts": entry["event_counts"],
                            "failure_count": entry["failure_count"],
                            "source_snapshot_valid": source_snapshot_valid,
                            "quality": entry["quality"],
                        }
                        (args.output / f"{case['id']}-turn{index}.json").write_text(
                            json.dumps(per_turn, ensure_ascii=False, indent=2), encoding="utf-8"
                        )
                    else:
                        entry.update(failure_count=1, source_snapshot_valid=None)
                    entry["seconds"] = round(time.monotonic() - started, 2)
                    row["turns"].append(entry)
                    (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(json.dumps({"case": case["id"], "turn": index, "status": entry.get("status"),
                                      "seconds": entry["seconds"], "failure_count": entry.get("failure_count", 0),
                                      "classification": (entry.get("quality") or {}).get("classification")}, ensure_ascii=False), flush=True)
                row["persisted_memory_redaction_counts"] = await _sanitize_completed_memory_case_and_forget(
                    manager,
                    store.conn,
                    session_id,
                    sensitive_bodies_by_session,
                )
                pending_memory_sessions.discard(session_id)
        turns = [turn for case in report["cases"] for turn in case["turns"]]
        grades = [quality_grade(turn) for turn in turns]
        gate_passed = bool(turns) and all(grade in {GRADE_DELIVERABLE, GRADE_COMPLETE} for grade in grades)
        report["quality_gate_passed"] = gate_passed
        # 上游服务不可用单独计数，不混入业务缺陷或可交付结果。
        # 只报一个布尔会把"差一项证据"和"造假/漏地点"混成同一件事。
        report["quality_grades"] = {
            GRADE_COMPLETE: grades.count(GRADE_COMPLETE),
            GRADE_DELIVERABLE: grades.count(GRADE_DELIVERABLE),
            GRADE_REJECTED: grades.count(GRADE_REJECTED),
            GRADE_PROVIDER_UNAVAILABLE: grades.count(GRADE_PROVIDER_UNAVAILABLE),
            "total": len(grades),
        }
        report["quality_complete_passed"] = bool(turns) and all(
            grade == (GRADE_DELIVERABLE if (turn.get("expected") or {}).get("clarify") else GRADE_COMPLETE)
            for turn, grade in zip(turns, grades, strict=True)
        )
        # 逐轮明细：哪一轮被判 rejected、为什么。缺一项证据和被判造假必须能分开看。
        report["quality_turns"] = [
            {
                "case": case["case"],
                "turn": turn.get("turn"),
                "status": turn.get("status"),
                "classification": (turn.get("quality") or {}).get("classification"),
                "grade": grade,
                "reject_reason": quality_grade_reason(turn),
            }
            for case in report["cases"]
            for turn in case["turns"]
            if not (
                turn.get("status") == "finished"
                and (turn.get("quality") or {}).get("classification") == "needs_information"
            )
            for grade in [quality_grade(turn)]
        ]
        (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    except BaseException as error:
        persist_termination(
            args.output, report, error, active_case=active_case, active_turn=active_turn,
            source_snapshot_valid=source_hashes(root, args.suite_file) == initial_hashes,
        )
        raise
    finally:
        try:
            await manager.shutdown()
        finally:
            cleanup_connection = None
            try:
                cleanup_connection = sqlite3.connect(store.path)
                cleanup_connection.row_factory = sqlite3.Row
                if pending_memory_sessions:
                    _sanitize_pending_memory_sessions(
                        cleanup_connection,
                        pending_memory_sessions,
                        sensitive_bodies_by_session,
                        manager.records,
                        root,
                    )
                cleanup_connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                cleanup_connection.execute("VACUUM")
                cleanup_connection.commit()
            finally:
                if cleanup_connection is not None:
                    cleanup_connection.close()
                store.close()
    return gate_passed


async def evaluate(args: argparse.Namespace) -> None:
    import httpx

    from agent.config import settings
    from agent.llm.router import get_router
    from agent.web.app import create_app

    prepare_output_directory(args.output)
    settings.wall_timeout_s = args.timeout
    settings.memory_enabled = False
    router = get_router()
    profile = evaluation_profile(args, router, settings)
    if router.profiles[profile].provider == "ollama":
        await preflight_local_model(router, profile)
    app = create_app(trace_dir=args.output / "runs", memory_factory=lambda: None, repair_enabled=False)
    manager = app.state.run_manager
    report = {"model_profile": profile, "suite": "detailed" if args.detailed else "original", "local_only": args.local_only, "cloud_fallback_enabled": settings.model_fallback_enabled, "timeout_seconds": args.timeout, "requested_num_ctx": settings.ollama_context_tokens if router.profiles[profile].provider == "ollama" else None, "cases": []}
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client:
            for case_id, query in DETAILED_CASES if args.detailed else CASES:
                if args.cases and case_id not in args.cases:
                    continue
                start = time.monotonic()
                response = await client.post("/api/runs", json={"query": query, "model_profile": profile})
                row = {"case": case_id, "query": query, "http_status": response.status_code}
                if response.status_code == 202:
                    run_id = response.json()["run_id"]
                    record = manager.get(run_id)
                    await record.task
                    result = (await client.get(f"/api/runs/{run_id}")).json()
                    row.update(run_id=run_id, status=result.get("status"), itinerary_present=bool(result.get("itinerary")), answer_chars=len(result.get("answer") or ""), issues=result.get("issues", []))
                    path = args.output / "runs" / f"{run_id}.jsonl"
                    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.is_file() else []
                    row["actual_num_ctx"] = actual_num_ctx(events)
                    row["actual_num_predict_counts"] = actual_num_predict_counts(events)
                    row["event_counts"] = dict(Counter(event.get("event", "unknown") for event in events))
                    row["tool_calls"] = [event.get("tool_name") or event.get("name") or event.get("tool") for event in events if event.get("event") in {"tool_call", "tool_start"}]
                    row["tool_results"] = [{key: event.get(key) for key in ("name", "ok", "error_code")} for event in events if event.get("event") == "tool_result"]
                    row["end_reason"] = next((event.get("error_code") for event in reversed(events) if event.get("event") == "run_end"), None)
                    row["model_fallback_events"] = sum(event.get("event") == "model_fallback" for event in events)
                    if args.local_only and row["model_fallback_events"]:
                        raise RuntimeError("Local-only evaluation unexpectedly switched model providers")
                else:
                    row["error_code"] = response.json().get("error", {}).get("code")
                row["seconds"] = round(time.monotonic() - start, 2)
                report["cases"].append(row)
                (args.output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                print(json.dumps({key: row[key] for key in ("case", "http_status", "status", "itinerary_present", "seconds") if key in row}, ensure_ascii=False), flush=True)
    finally:
        await manager.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/prompt-evaluation-20261020"))
    parser.add_argument("--model-profile")
    parser.add_argument("--local-only", action="store_true", help="Require Ollama and disable cloud failover for this evaluation process")
    parser.add_argument("--detailed", action="store_true", help="Use explicit transport, budget, accessibility and source requirements")
    parser.add_argument("--cases", nargs="+", help="Case ids to run from the selected suite")
    parser.add_argument("--suite-file", type=Path, help="JSON cases with separate turns and expected outcomes")
    parser.add_argument("--quality-gate", action="store_true", help="Exit nonzero unless every turn passes the defined evidence-quality gate")
    parser.add_argument("--preflight", action="store_true", help="Check live travel sources before starting model runs")
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--live-dates", action="store_true", help="Generate a separate future-dated suite copy, preserving weekdays")
    arguments = parser.parse_args()
    with evaluation_lock(Path(__file__).resolve().parents[2] / ".cache" / "travel-prompt-evaluation.lock"):
        if arguments.suite_file:
            if arguments.quality_gate and arguments.suite_file.resolve() == (Path(__file__).resolve().parents[2] / "eval" / "local_acceptance_cases.json").resolve():
                arguments.preflight = True
            if arguments.live_dates:
                from datetime import UTC, datetime

                arguments.suite_file = materialize_live_suite(arguments.suite_file, arguments.output.with_suffix(".suite.json"), (datetime.now(UTC) + timedelta(hours=8)).date())
            passed = asyncio.run(evaluate_suite(arguments))
            if arguments.quality_gate and not passed:
                raise SystemExit(1)
        else:
            asyncio.run(evaluate(arguments))
