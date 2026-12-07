"""行程最终校验流水线的组合入口。"""

import json
import math  # noqa: F401 - retained internal import path
import re
from datetime import date, timedelta
from typing import Any

from pydantic import ValidationError

from agent.itinerary.budget_provenance import (
    _demote_conflicting_planning_formulas,
    _explain_budget_sources,
    invalidate_inactive_route_costs,
)
from agent.itinerary.constraints import (
    _check_budget_total,
    _check_request_constraints,
    _check_walking_limit,
    _explain_budget_reserve,
    _guard_distant_weather,
)
from agent.itinerary.evidence import (
    _bind_rail_candidate,
    _has_tool_evidence,
    _project_verified_rail_candidate_to_step,
    _rail_fact_evidence_id,
    _rail_station_key,  # noqa: F401 - retained internal import path
    _rail_summary_agrees,
    _split_rail_summary_alternatives,
    _tool_context,
    _weather_location_matches,
    _weather_text,
    _weather_values_for_date,
    iter_facts,
)
from agent.itinerary.inspiration import collect_bound_inspiration_refs
from agent.itinerary.quality import (
    RAIL_BUDGET_EXCLUDED_NOTES,
    _verified_city_departure_id,
    detail_issues,
)
from agent.itinerary.rail_preparation import (  # noqa: F401 - retained internal import paths
    _MISSING_RAIL_DIRECTION_NOTE,
    _day_item_rail_evidence_id,
    _ensure_missing_rail_directions,
    _ensure_roundtrip_return,
    _generic_pending_return,
    _has_rail_budget_line,
    _is_rail_budget_line,
    _normalize_verified_roundtrip_summaries,
    _prepare_rail_facts,
    _rail_claimed_seat,
    _rail_scope_for_fact,
    _reconcile_roundtrip_rail_budget,
    _requested_rail_seat,
    _roundtrip_requested,
    _sync_verified_rail_day_items,
    _transport_fact_date,
    _user_locked_return_selection,
    _wrapped_rail_result_id,
    explicit_one_way_requested,
)
from agent.itinerary.rendering import coerce_types, render_itinerary_answer
from agent.itinerary.routes import (
    _amap_route_call_matches_endpoints,
    _attach_verified_geocodes,
    _bind_missing_amap_route_ids,
    _bind_route_geometry,
    _normalize_local_transport_day_items,
    _verify_route_coverage,
    discard_inactive_map_routes,
    discard_placeholder_transfers,
    normalize_self_arranged_transfers,
    normalize_station_transfer_endpoints,
)
from agent.itinerary.schedule import required_transport
from agent.itinerary.validation import (
    active_itinerary_repair,
    apply_safe_time_slot_repairs,
    fit_flexible_arrival,
    move_accommodation_to_unconfirmed,
    normalize_fixed_time_claims,
    normalize_planned_times,
)
from agent.maps.places import (
    activity_lodging_endpoint,
    geocode_evidence,
    normalize_place,
    place_matches,
)
from agent.planning.intent import CITY_RE, itinerary_cities, parse_intent
from agent.planning.messages import is_user_request
from agent.schemas import (
    DayItem,
    Geo,
    InspirationRef,
    Itinerary,
    MapPlace,
    Source,
    TransportItem,
    TransportStep,
    Weather,
)


def _attach_stay_anchor_geocodes(
    itinerary: Itinerary, messages: list[dict[str, Any]],
) -> None:
    """Keep stay_anchors bound to verified MapPlaces after stay items leave day.items."""
    anchors = [anchor for anchor in (itinerary.stay_anchors or []) if isinstance(anchor, dict)]
    if not anchors:
        return
    context_names: list[str] = []
    for anchor in anchors:
        title = str(anchor.get("title") or "").strip()
        if not title:
            continue
        context_names.append(title)
        endpoint = activity_lodging_endpoint(title)
        if endpoint:
            context_names.append(endpoint)
        stripped = re.sub(
            r"^(?:住宿|入住|酒店|民宿|旅馆|宾馆|晚餐与返回|返回)[：:\s、-]*",
            "",
            title,
        ).strip()
        if stripped and stripped != title:
            context_names.append(stripped)
    evidence = geocode_evidence(messages, context_names=context_names)
    if not evidence:
        return
    day_cities, allowed_cities = itinerary_cities(itinerary, messages)

    def _city_key(value: str) -> str:
        city = CITY_RE.search(value)
        return normalize_place(city.group() if city else value).removesuffix("市")

    dest_key = _city_key(itinerary.request_summary.destination)
    allowed_keys = {_city_key(c) for c in allowed_cities if c} or ({dest_key} if dest_key else set())
    by_id: dict[str, MapPlace] = {place.id: place for place in itinerary.map_places}
    for anchor in anchors:
        title = str(anchor.get("title") or "").strip()
        if not title:
            continue
        day_idx = anchor.get("day_index")
        expected_city = (
            _city_key(day_cities[day_idx])
            if isinstance(day_idx, int) and 0 <= day_idx < len(day_cities) and day_cities[day_idx]
            else dest_key
        )
        lodging_name = (
            activity_lodging_endpoint(title)
            or re.sub(
                r"^(?:住宿|入住|酒店|民宿|旅馆|宾馆|晚餐与返回|返回)[：:\s、-]*",
                "",
                title,
            ).strip()
            or title
        )
        lodging_key = normalize_place(lodging_name)
        matched_record: dict[str, Any] | None = None
        existing_ids = {str(pid) for pid in (anchor.get("place_ids") or []) if isinstance(pid, str) and pid}
        for record in evidence:
            rec_city = _city_key(str(record.get("city") or ""))
            if rec_city and expected_city and rec_city != expected_city and rec_city not in allowed_keys:
                continue
            if existing_ids and record.get("id") in existing_ids:
                matched_record = record
                break
            rec_keys = {
                normalize_place(str(record.get("name") or "")),
                normalize_place(str(record.get("target") or "")),
                normalize_place(str(record.get("query") or "")),
            }
            if lodging_key in rec_keys or place_matches(lodging_name, str(record.get("name") or "")):
                matched_record = record
                break
        if matched_record is None:
            continue
        place_id = str(matched_record["id"])
        mp = by_id.get(place_id)
        if mp is None:
            mp = MapPlace(
                id=place_id,
                name=matched_record["name"],
                query_name=matched_record.get("target"),
                geo=Geo(**matched_record["geo"]),
                coordinate_system=matched_record.get("coordinate_system", "GCJ-02"),
                poi_id=matched_record.get("poi_id"),
                source=Source(
                    kind="tool",
                    tool="data__amap_geocode",
                    retrieved_at=matched_record.get("retrieved_at"),
                    evidence_id=matched_record.get("evidence_id"),
                ),
            )
            itinerary.map_places.append(mp)
            by_id[place_id] = mp
        if isinstance(day_idx, int) and 0 <= day_idx < len(itinerary.days):
            if day_idx not in mp.day_indexes:
                mp.day_indexes.append(day_idx)
            if day_idx + 1 < len(itinerary.days) and (day_idx + 1) not in mp.day_indexes:
                mp.day_indexes.append(day_idx + 1)
        anchor["place_ids"] = [mp.id]
        anchor["geo"] = mp.geo.model_dump(mode="json")
        anchor["source"] = mp.source.model_dump(mode="json")


def finalize_output(
    raw_itinerary: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    render_answer: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """执行类型、业务、溯源和完整性四层校验。"""

    issues: list[str] = []
    normalized = coerce_types(raw_itinerary)
    # Accommodation belongs in the lodging disclosure, not the daytime
    # activity sequence. Cloud submissions can bypass the local control hook,
    # so apply the same normalization at the finalization boundary.
    normalized = move_accommodation_to_unconfirmed(normalized)
    repair_enabled = active_itinerary_repair.get()
    # 模型有时把天气放在顶层而非逐日；单日行程直接落到当天，避免已查到的
    # 天气事实在 schema 校验时被丢弃、答案误报"天气尚未核验"。
    top_weather = normalized.get("weather")
    if isinstance(top_weather, dict):
        days = normalized.get("days") or []
        if len(days) == 1 and isinstance(days[0], dict) and not days[0].get("weather"):
            days[0]["weather"] = top_weather
        normalized.pop("weather", None)
    if repair_enabled:
        normalized = apply_safe_time_slot_repairs(normalized)
    normalized.pop("inspiration_refs", None)
    normalized.pop("place_coverage", None)
    try:
        itinerary = Itinerary.model_validate(normalized)
    except ValidationError as error:
        return normalized, [f"schema_invalid: {str(error)[:200]}"]

    legacy_rail_budget_note, current_rail_budget_note = RAIL_BUDGET_EXCLUDED_NOTES
    itinerary.unconfirmed = [
        current_rail_budget_note if note == legacy_rail_budget_note else note
        for note in itinerary.unconfirmed
        if not note.startswith("铁路预算待确认：")
    ]
    if city := CITY_RE.search(itinerary.request_summary.destination):
        itinerary.request_summary.destination = city.group()

    discard_placeholder_transfers(itinerary, messages)
    _prepare_rail_facts(itinerary, messages)
    one_way = explicit_one_way_requested(messages, itinerary)
    original_unverified_walks = {
        index: (leg.from_name, leg.to_name, leg.day_index)
        for index, leg in enumerate(itinerary.transport)
        if leg.source.kind == "tool"
        and leg.source.tool == "data__amap_geocode"
        and not leg.source.evidence_id
        and not leg.leg_id
        and leg.mode.casefold() in {"walk", "walking", "步行"}
    }
    if itinerary.transport_coverage:
        itinerary.transport_coverage = required_transport(itinerary, one_way=one_way)
    _check_item_sanity(itinerary, issues)
    _guard_distant_weather(itinerary, issues)
    _check_request_constraints(itinerary, messages, issues)
    _check_budget_total(itinerary, issues, messages)

    tool_results, failed_tools = _verify_fact_sources(
        itinerary, messages, issues, defer_local_day_transport=True
    )
    budget_rail_reconciled = _reconcile_roundtrip_rail_budget(itinerary, messages)
    if budget_rail_reconciled:
        _check_budget_total(
            itinerary, issues, messages, check_accommodation=False
        )
    elif _has_rail_budget_line(itinerary):
        estimate = itinerary.budget_estimate
        rail_lines = "、".join(
            f"{line.item} " + (f"¥{line.amount_cny:g}" if line.amount_cny is not None else "金额待确认")
            for line in estimate.breakdown
            if _is_rail_budget_line(line.item)
        )
        itinerary.unconfirmed.append(
            f"铁路预算待确认：{rail_lines}；未能按对应日期、方向、席别和人数的"
            "完整车票证据核算。上述金额仅为待确认估算，仍保留在参考合计中，"
            "不代表已核验票价；其他分项保持原样，订票后需重新核算。"
        )
        _check_budget_total(
            itinerary, issues, messages, check_accommodation=False
        )
    _demote_conflicting_planning_formulas(itinerary, messages)
    if itinerary.transport_coverage:
        # Strict fact checks may remove unsupported nested railway segments.
        itinerary.transport_coverage = required_transport(itinerary, one_way=one_way)
    _remove_superseded_weather_sample_notes(itinerary, messages)
    itinerary = Itinerary.model_validate(
        normalize_fixed_time_claims(itinerary.model_dump(mode="json"), messages)
    )
    itinerary = _bind_route_geometry(itinerary, tool_results, messages, False)
    if render_answer and repair_enabled:
        itinerary = Itinerary.model_validate(
            fit_flexible_arrival(
                itinerary.model_dump(mode="json"), messages=messages
            )
        )
    _verify_local_day_transport_sources(itinerary, messages, issues)
    # 接驳段重排与到达时间拟合都可能把推断活动压到前一项身上，也可能让交通项的
    # 窗口装不下已核验耗时。先按耗时补窗口，再顺延后续推断项，避免把"系统自己
    # 排出来的冲突"当成模型错误去反复修订。
    from agent.itinerary.repairs import normalize_self_arranged_payload

    itinerary = Itinerary.model_validate(
        normalize_self_arranged_payload(itinerary.model_dump(mode="json"))
    )
    normalize_station_transfer_endpoints(itinerary)
    normalize_self_arranged_transfers(itinerary, messages, fit_items=repair_enabled)
    # Transfer normalization can rebuild a leg from the activity title. Apply
    # the station correction once more so the rebuilt leg keeps the verified
    # train's actual departure station.
    normalize_station_transfer_endpoints(itinerary)
    if repair_enabled:
        _widen_transport_windows(itinerary)
        _resolve_day_item_overlaps(itinerary)
        _fill_missing_sights(itinerary, messages)
    _attach_verified_geocodes(itinerary, messages)
    _attach_stay_anchor_geocodes(itinerary, messages)
    discarded = discard_inactive_map_routes(itinerary)
    if repair_enabled:
        itinerary = _fit_final_schedule(itinerary, render_answer, messages)
        discarded.extend(discard_inactive_map_routes(itinerary))
    if discarded:
        invalidate_inactive_route_costs(itinerary, discarded, messages)
        _check_budget_total(itinerary, issues, messages, check_accommodation=False)
        _attach_verified_geocodes(itinerary, messages)
        _attach_stay_anchor_geocodes(itinerary, messages)
    itinerary.transport_coverage = required_transport(itinerary, one_way=one_way)
    _verify_route_coverage(itinerary, failed_tools, issues, messages)
    if _remove_unverified_conflicting_walks(
        itinerary, issues, messages, original_unverified_walks
    ):
        itinerary.answer = render_itinerary_answer(itinerary.model_dump(mode="json"))
    itinerary = _finalize_answer(itinerary, issues, render_answer, messages, schedule_prepared=True)
    if not render_answer and any(
        issue.startswith(("weather_fact_unverified:", "rail_fact_unverified:"))
        for issue in issues
    ):
        itinerary.answer = render_itinerary_answer(itinerary.model_dump(mode="json"))
    _check_walking_limit(itinerary, messages, issues)
    _explain_budget_reserve(itinerary)
    _explain_budget_sources(itinerary, messages)
    _rebuild_sight_advisories(itinerary, messages)
    from agent.itinerary.notices import refresh_final_notices

    refresh_final_notices(itinerary, messages, _current_source_issues(itinerary, issues, messages))
    itinerary.answer = render_itinerary_answer(itinerary.model_dump(mode="json"))
    itinerary.inspiration_refs = [
        InspirationRef.model_validate(reference)
        for reference in collect_bound_inspiration_refs(messages)
    ]
    return itinerary.model_dump(mode="json"), _current_source_issues(itinerary, issues, messages)


def _rebuild_sight_advisories(itinerary: Itinerary, messages: list[dict[str, Any]]) -> None:
    from agent.itinerary.experience import sight_count
    from agent.planning.requests import daily_sight_count_bounds

    itinerary.advisories = [a for a in itinerary.advisories if a.get("code") != "daily_sights_exceeded"]
    user_text = "\n".join(str(m.get("content") or "") for m in messages if is_user_request(m))
    bounds = daily_sight_count_bounds(user_text)
    if not bounds or bounds[1] is None:
        return
    minimum, maximum = bounds
    for day in itinerary.days:
        count = sight_count([item.model_dump(mode="json") for item in day.items])
        if count > maximum:
            recommended = f"{minimum}至{maximum}" if minimum is not None else f"最多{maximum}"
            itinerary.advisories.append({"code": "daily_sights_exceeded", "date": day.date,
                "actual": count, "recommended_max": maximum, "excess": count - maximum,
                "unit": "个", "measurement": "exact", "message":
                f"{day.date}推荐每天{recommended}个景点，当前{count}个，超出推荐上限{count - maximum}个。"})


def _current_source_issues(
    itinerary: Itinerary, issues: list[str], messages: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Refresh source findings only when the final fact has exact current evidence."""
    facts = dict(iter_facts(itinerary))
    from agent.itinerary.locks import rail_note_conflicts

    note_conflicts = set()
    for path, fact in facts.items():
        if fact.source.kind != "tool" or fact.source.tool != "rail__get-tickets":
            continue
        match = re.fullmatch(r"days\[(\d+)\]\.items\[\d+\]", path)
        travel_date = (itinerary.days[int(match[1])].date if match else
                       _transport_fact_date(path, fact, itinerary, messages or []))
        if rail_note_conflicts(fact.model_dump(mode="json"), travel_date=travel_date,
                              travelers=itinerary.request_summary.travelers):
            note_conflicts.add(path)
    issues = list(dict.fromkeys([*issues, *(f"rail_fact_unverified: {path}" for path in sorted(note_conflicts))]))

    def verified_rail(path: str) -> bool:
        fact = facts.get(path)
        if (path in note_conflicts or not messages or fact is None or fact.source.kind != "tool"
                or fact.source.tool != "rail__get-tickets"):
            return False
        if isinstance(fact, DayItem):
            match = re.fullmatch(r"days\[(\d+)\]\.items\[\d+\]", path)
            return bool(match and _day_item_rail_evidence_id(
                fact, itinerary.days[int(match[1])].date, itinerary, messages,
            ))
        return bool(_rail_fact_evidence_id(
            fact, messages, fact.source.evidence_id,
            _transport_fact_date(path, fact, itinerary, messages),
            *(_rail_scope_for_fact(itinerary, fact, messages) or (None, None)),
        ))

    def verified_map(path: str) -> bool:
        fact = facts.get(path)
        if (not messages or not isinstance(fact, (TransportItem, TransportStep))
                or fact.source.kind != "tool" or fact.source.tool != "data__amap_route"
                or not fact.source.evidence_id
                or not _amap_route_call_matches_endpoints(fact, itinerary, messages)):
            return False
        results, _ = _tool_context([
            message for message in messages
            if message.get("tool_call_id") == fact.source.evidence_id
        ])
        return _has_tool_evidence(fact, results)

    fact_gaps = {
        issue.split(": ", 1)[1]
        for issue in issues
        if issue.startswith(("rail_fact_unverified: ", "route_fact_unverified: "))
    }
    current = []
    for issue in issues:
        if issue.startswith("rail_fact_unverified: ") and verified_rail(issue.split(": ", 1)[1]):
            continue
        if issue.startswith("route_fact_unverified: ") and verified_map(issue.split(": ", 1)[1]):
            continue
        if issue.startswith("rail_alternative_unverified: "):
            path = issue.split(": ", 1)[1]
            if re.fullmatch(r"transport\[\d+\]\.alternatives\[\d+\]", path) and (
                path not in facts or verified_rail(path)
            ):
                continue
        match = re.fullmatch(
            r"hallucination_suspect: (.+) 标注为 tool 但结果中找不到依据", issue
        )
        if match and (match[1] in fact_gaps or match[1].startswith("transport[")):
            fact = facts.get(match[1])
            parent = re.match(r"transport\[\d+\]", match[1])
            demoted_gap = match[1] in fact_gaps or bool(parent and parent[0] in fact_gaps)
            if fact is None or fact.source.kind != "tool" and demoted_gap:
                continue
            if verified_rail(match[1]) or verified_map(match[1]):
                continue
        current.append(issue)
    return current


def _remove_unverified_conflicting_walks(
    itinerary: Itinerary,
    issues: list[str] | None = None,
    messages: list[dict[str, Any]] | None = None,
    candidates: dict[int, tuple[str, str, int | None]] | None = None,
) -> bool:
    """Drop unsupported walking duplicates only after route evidence is verified."""
    walking_modes = {"walk", "walking", "步行"}
    kept = []
    removed_indexes = []
    removed = False
    candidates = candidates or {}
    successful_route_ids = set()
    rail_call_dates = {}
    successful_rail_ids = set()
    for message in messages or []:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                if function.get("name") != "rail__get-tickets" or not isinstance(call.get("id"), str):
                    continue
                arguments = function.get("arguments") or {}
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        continue
                if isinstance(arguments, dict) and isinstance(arguments.get("date"), str):
                    rail_call_dates[call["id"]] = arguments["date"]
        call_id = message.get("tool_call_id")
        if message.get("role") != "tool" or not isinstance(call_id, str):
            continue
        try:
            envelope = json.loads(message.get("content") or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(envelope, dict) or not envelope.get("ok"):
            continue
        if envelope.get("tool") == "rail__get-tickets":
            successful_rail_ids.add(call_id)
            continue
        if envelope.get("tool") != "data__amap_route":
            continue
        data = envelope.get("data")
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                continue
        if isinstance(data, dict) and isinstance(data.get("routes"), list) and data["routes"]:
            successful_route_ids.add(call_id)
    for index, transport in enumerate(itinerary.transport):
        original = candidates.get(index)
        if not original or transport.mode.casefold() not in walking_modes:
            kept.append(transport)
            continue
        conflicts_with_verified_route = any(
            coverage.status == "verified"
            and bool(coverage.evidence_id)
            and coverage.evidence_id in (
                successful_route_ids
                if coverage.kind != "intercity"
                else {leg.source.evidence_id for leg in itinerary.transport if leg.source.kind == "tool" and leg.source.tool == "rail__get-tickets"}
            )
            and place_matches(original[0], coverage.from_name)
            and place_matches(original[1], coverage.to_name)
            and (original[2] is None or original[2] == coverage.day_index)
            and transport.mode.casefold() != coverage.mode.casefold()
            and any(
                leg.source.kind == "tool"
                and leg.source.tool == (
                    "rail__get-tickets" if coverage.kind == "intercity" else "data__amap_route"
                )
                and bool(leg.source.evidence_id)
                and leg.source.evidence_id == coverage.evidence_id
                and (
                    coverage.kind != "intercity"
                    or leg.source.evidence_id in successful_rail_ids
                    and rail_call_dates.get(leg.source.evidence_id) == coverage.date
                )
                and place_matches(leg.from_name, coverage.from_name)
                and place_matches(leg.to_name, coverage.to_name)
                for parent in itinerary.transport
                for leg in [parent, *parent.route_steps, *parent.alternatives]
            )
            for coverage in itinerary.transport_coverage
        )
        if conflicts_with_verified_route:
            removed = True
            removed_indexes.append(index)
        else:
            kept.append(transport)
    if removed:
        itinerary.transport = kept
        itinerary.answer = render_itinerary_answer(itinerary.model_dump(mode="json"))
        if issues is not None:
            def remap_issue(issue: str) -> str | None:
                issue_indexes = {
                    int(match.group(1))
                    for match in re.finditer(r"transport\[(\d+)\]", issue)
                }
                if issue_indexes.intersection(removed_indexes):
                    return None

                def replace(match: re.Match[str]) -> str:
                    index = int(match.group(1))
                    if index in removed_indexes:
                        return match.group(0)
                    shift = sum(removed_index < index for removed_index in removed_indexes)
                    return f"transport[{index - shift}]"

                return re.sub(r"transport\[(\d+)\]", replace, issue)

            issues[:] = [mapped for issue in issues if (mapped := remap_issue(issue)) is not None]
    return removed


def _remove_superseded_weather_sample_notes(
    itinerary: Itinerary, messages: list[dict[str, Any]]
) -> None:
    request = itinerary.request_summary
    if not request.start_date or not request.end_date:
        return
    query = next(
        (
            message["content"]
            for message in messages
            if is_user_request(message) and isinstance(message.get("content"), str)
        ),
        "",
    )
    if parse_intent(query).get("start_date") != request.start_date:
        return
    try:
        start = date.fromisoformat(request.start_date)
        end = date.fromisoformat(request.end_date)
    except ValueError:
        return
    day_count = (end - start).days + 1
    if not 1 <= day_count <= 60:
        return
    expected_dates = {
        (start + timedelta(days=offset)).isoformat() for offset in range(day_count)
    }
    verified_weather_dates = {
        day.date
        for day in itinerary.days
        if day.weather
        and day.weather.source.kind == "tool"
        and day.weather.source.tool == "open_meteo__weather_forecast"
        and day.weather.source.evidence_id
    }
    if verified_weather_dates != expected_dates:
        return
    stale_markers = (
        "非确定行期",
        "不代表已确认的行程日期",
        "不代表用户确定的行程日期",
        "不代表确定的行程日期",
        "系统随机示例",
        "确定行期后应重新查询",
    )
    itinerary.unconfirmed = [
        note
        for note in itinerary.unconfirmed
        if not ("天气" in note and any(marker in note for marker in stale_markers))
    ]


def _check_item_sanity(itinerary: Itinerary, issues: list[str]) -> None:
    """Fix trivially wrong values (swapped temperatures, non-positive durations)."""

    for day_index, day in enumerate(itinerary.days):
        weather = day.weather
        if (
            weather
            and weather.temp_min is not None
            and weather.temp_max is not None
            and weather.temp_min > weather.temp_max
        ):
            weather.temp_min, weather.temp_max = weather.temp_max, weather.temp_min
            issues.append(f"{day.date} 温度上下限颠倒，已自动交换")
        for item_index, item in enumerate(day.items):
            if not item.title.strip():
                issues.append(f"empty_title: days[{day_index}].items[{item_index}]")
    for transport in itinerary.transport:
        transport.route_geometry = None
        if transport.duration_min is not None and transport.duration_min <= 0:
            transport.duration_min = None
            issues.append(f"{transport.from_name}→{transport.to_name} 耗时非正，已置空")


def _verify_fact_sources(
    itinerary: Itinerary, messages: list[dict[str, Any]], issues: list[str],
    *, defer_local_day_transport: bool = False,
) -> tuple[dict[str, list[str]], list[str]]:
    """Re-attach verified coordinates and demote unsupported ``tool`` claims."""

    tool_results, failed_tools = _tool_context(messages)
    for day in itinerary.days:
        for item in day.items:
            item.geo = None
    _attach_verified_geocodes(itinerary, messages)
    _attach_stay_anchor_geocodes(itinerary, messages)
    from agent.itinerary.schedule import bind_transport_place_ids

    bind_transport_place_ids(itinerary)
    _bind_missing_amap_route_ids(itinerary, messages)
    _normalize_local_transport_day_items(itinerary, messages)
    from agent.itinerary.weather import existing_weather

    weather_raw = itinerary.model_dump(mode="json")
    day_cities, _ = itinerary_cities(itinerary, messages)
    bound_weather_ids = set()
    for day_index, day in enumerate(itinerary.days):
        if bound := existing_weather(weather_raw, messages, day_index):
            day.weather = Weather.model_validate(bound)
            bound_weather_ids.add(id(day.weather))
    inherited_rail_steps: set[int] = set()
    verified_primary_rail_transports: set[int] = set()
    rail_summaries_with_alternatives: list[tuple[TransportItem, str]] = []
    for path, fact in iter_facts(itinerary):
        if fact.source.kind != "tool":
            if fact.source.kind in {"knowledge", "inference"}:
                fact.source.tool = None
                fact.source.evidence_id = None
            continue
        if (
            defer_local_day_transport and isinstance(fact, DayItem)
            and fact.kind == "transport" and fact.source.tool == "data__amap_route"
        ):
            continue
        weather_day_index = next(
            (idx for idx, day in enumerate(itinerary.days) if day.weather is fact), None
        )
        day_date = itinerary.days[weather_day_index].date if weather_day_index is not None else None
        weather_city = (
            day_cities[weather_day_index]
            if weather_day_index is not None and weather_day_index < len(day_cities) and day_cities[weather_day_index]
            else itinerary.request_summary.destination
        )
        if day_date is None and isinstance(fact, DayItem):
            day_date = next(
                (day.date for day in itinerary.days if any(item is fact for item in day.items)),
                None,
            )
        if (
            isinstance(fact, DayItem)
            and fact.source.tool == "rail__get-tickets"
            and _is_generic_rail_station_transfer(fact)
            and any(
                id(leg) in verified_primary_rail_transports
                and _transport_fact_date(f"transport[{index}]", leg, itinerary, messages) == day_date
                for index, leg in enumerate(itinerary.transport)
            )
        ):
            # Models sometimes label a planned ride to the station as a rail
            # tool fact (for example, “前往重庆西站（高铁）”). The selected train
            # is already represented by the verified top-level rail leg; this
            # item is only a local schedule placeholder and must not create a
            # second, unmatchable rail fact.
            fact.source.kind = "inference"
            fact.source.tool = None
            fact.source.evidence_id = None
            fact.source.note = "前往车站的时段属于行程安排；已核验车次以交通方案为准。"
            continue
        if isinstance(fact, Weather) and day_date:
            _bind_weather_result(fact, messages, weather_city, day_date)
        evidence_results = tool_results
        if fact.source.evidence_id:
            evidence_results, _ = _tool_context(
                [
                    message
                    for message in messages
                    if message.get("tool_call_id") == fact.source.evidence_id
                ]
            )
        matched = _has_tool_evidence(fact, evidence_results, day_date=day_date)
        if fact.source.tool == "rail__get-tickets" and isinstance(fact, DayItem):
            rail_evidence_id = _day_item_rail_evidence_id(
                fact, day_date, itinerary, messages
            )
            matched = rail_evidence_id is not None
            if matched:
                fact.source.evidence_id = rail_evidence_id
        if fact.source.tool == "rail__get-tickets" and isinstance(fact, (TransportItem, TransportStep)):
            scope = _rail_scope_for_fact(itinerary, fact, messages)
            travel_date = _transport_fact_date(path, fact, itinerary, messages)
            if isinstance(fact, TransportStep) and id(fact) in inherited_rail_steps:
                rail_evidence_id = fact.source.evidence_id
                matched = bool(rail_evidence_id)
            else:
                rail_evidence_id = _rail_fact_evidence_id(
                    fact,
                    messages,
                    fact.source.evidence_id,
                    travel_date,
                    *(scope or (None, None)),
                )
                if rail_evidence_id is None and scope and isinstance(fact, TransportItem):
                    seat_name = _requested_rail_seat(messages) or _rail_claimed_seat(fact)
                    if seat_name and _bind_rail_candidate(
                        fact, messages, travel_date, seat_name, *scope,
                        travelers=itinerary.request_summary.travelers,
                    ):
                        rail_evidence_id = fact.source.evidence_id
                matched = rail_evidence_id is not None
            if isinstance(fact, TransportItem) and fact.fare_cny is None:
                verified_steps = []
                for step in [*fact.route_steps, *fact.alternatives]:
                    step_scope = _rail_scope_for_fact(itinerary, step, messages)
                    step_evidence_id = _rail_fact_evidence_id(
                        step,
                        messages,
                        step.source.evidence_id or fact.source.evidence_id,
                        _transport_fact_date(path, step, itinerary, messages),
                        *(step_scope or (None, None)),
                    )
                    if step_evidence_id:
                        step.source.evidence_id = step_evidence_id
                        verified_steps.append(step)
                verified_step_ids = {id(step) for step in verified_steps}
                primary_verified_steps = [
                    step for step in fact.route_steps if id(step) in verified_step_ids
                ]
                matched = bool(primary_verified_steps) and _rail_summary_agrees(
                    fact,
                    primary_verified_steps,
                    itinerary.request_summary.travelers,
                )
                if matched and not fact.source.evidence_id:
                    fact.source.evidence_id = next(
                        (
                            step.source.evidence_id
                            for step in primary_verified_steps
                            if step.source.evidence_id
                        ),
                        None,
                    )
                if matched and len(primary_verified_steps) == 1:
                    fact.fare_cny = primary_verified_steps[0].fare_cny
            elif matched and not fact.source.evidence_id:
                fact.source.evidence_id = rail_evidence_id
            if isinstance(fact, TransportStep) and matched and not fact.source.evidence_id:
                fact.source.evidence_id = rail_evidence_id
            if (
                isinstance(fact, TransportItem)
                and matched
                and fact.fare_cny is not None
                and fact.source.evidence_id
            ):
                for step_index, step in enumerate(fact.route_steps):
                    step_path = f"{path}.route_steps[{step_index}]"
                    step_date = _transport_fact_date(step_path, step, itinerary, messages)
                    if step_date == travel_date and _project_verified_rail_candidate_to_step(
                        fact, step, messages, travel_date
                    ):
                        inherited_rail_steps.add(id(step))
        if matched and fact.source.tool == "rail__get-tickets" and isinstance(fact, TransportItem):
            if fact.source.evidence_id:
                verified_primary_rail_transports.add(id(fact))
            primary_summary, alternative_clause = _split_rail_summary_alternatives(
                fact.summary or ""
            )
            if alternative_clause is not None:
                rail_summaries_with_alternatives.append((fact, alternative_clause))
                fact.summary = primary_summary
        if matched and isinstance(fact, Weather):
            location_match = True if id(fact) in bound_weather_ids else _weather_location_matches(
                messages,
                fact.source.evidence_id,
                weather_city,
                day_date,
            )
            if location_match is False:
                matched = False
                issues.append(f"weather_location_mismatch: {path} 查询坐标与目的地地理编码不一致")
        if matched:
            if fact.source.tool == "rail__get-tickets" and isinstance(fact, TransportItem):
                fact.distance_km = None
            continue
        original_kind = fact.source.kind
        original_tool = fact.source.tool
        fact.source.kind = "knowledge"
        fact.source.confidence = min(fact.source.confidence, 0.6)
        fact.source.note = "未找到可核验的来源；此项仅作规划建议，出行前请进一步确认。"
        fact.source.tool = None
        fact.source.evidence_id = None
        # A knowledge/inference item that merely carries a stale tool name is
        # an honest pending fact. A fact explicitly marked as ``tool`` still
        # needs a hallucination finding when its result cannot be matched; the
        # caller can then downgrade it or use the manual-transfer fallback.
        demoted_here = original_kind != "tool"
        optional_rail_alternative = False
        alternative_match = (
            re.fullmatch(r"transport\[(\d+)\]\.alternatives\[\d+\]", path)
            if isinstance(fact, TransportStep)
            else None
        )
        if alternative_match:
            parent_index = int(alternative_match.group(1))
            if parent_index < len(itinerary.transport):
                parent = itinerary.transport[parent_index]
                alternative_text = " ".join((
                    fact.route_name or "",
                    fact.mode,
                    fact.from_name,
                    fact.to_name,
                    fact.instruction,
                ))
                has_rail_identity = (
                    original_tool == "rail__get-tickets"
                    or fact.mode.casefold() in {"rail", "train", "train_ride", "火车", "高铁"}
                    or bool(re.search(
                        r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)",
                        alternative_text,
                        re.IGNORECASE,
                    ))
                )
                optional_rail_alternative = (
                    id(parent) in verified_primary_rail_transports
                    and parent.source.kind == "tool"
                    and parent.source.tool == "rail__get-tickets"
                    and parent.source.evidence_id is not None
                    and has_rail_identity
                )
        if isinstance(fact, Weather):
            fact.text = "天气描述与目标地点、日期或查询结果不一致，待核验。"
            fact.temp_min = fact.temp_max = None
            if "天气资料待核验。" not in fact.alerts:
                fact.alerts.append("天气资料待核验。")
            note = "逐日天气与目标地点/日期未能绑定到同一份资料，天气待确认。"
            if note not in itinerary.unconfirmed:
                itinerary.unconfirmed.append(note)
            issues.append(f"weather_fact_unverified: {path}")
        if original_tool == "data__amap_geocode" and isinstance(fact, TransportStep):
            fact.route_name = None
            fact.time_window = None
            fact.duration_min = None
            fact.fare_cny = None
            fact.source.evidence_id = None
            fact.source.note = "地理编码只能确认地点，不能证明路线或耗时。"
            fact.instruction = "地点查询结果不包含路线；此段接驳方式和耗时待核验。"
            note = "有接驳步骤只绑定到地点查询，路线、方式与耗时待核验。"
            if note not in itinerary.unconfirmed:
                itinerary.unconfirmed.append(note)
        # Keep the initial demotion marker. A missing tool result is an honest
        # downgrade to knowledge/inference, not a second hallucination claim.
        if original_tool == "rail__get-tickets" or optional_rail_alternative:
            pending_failed_query = (
                isinstance(fact, TransportItem)
                and fact.mode == "待确认"
                and original_tool in failed_tools
                and original_tool not in tool_results
            )
            # 证据对不上就要连来源一起降级：只清 evidence_id 会让它继续以
            # tool 身份出现，最终被计成"无依据的工具声明"。本来就标着
            # knowledge/inference 的保持不变。
            if pending_failed_query and original_kind == "tool":
                fact.source.kind = "inference"
                demoted_here = True
            if isinstance(fact, TransportStep):
                fact.route_name = None
                fact.time_window = None
                fact.duration_min = None
                fact.fare_cny = None
                fact.source.evidence_id = None
                fact.instruction = (
                    "备选车次、席别、时刻和票价未能绑定到铁路结果，待重新查询。"
                    if optional_rail_alternative
                    else "车次、席别、时刻和票价未能绑定到对应日期与方向，待核验。"
                )
            elif isinstance(fact, TransportItem):
                if fact.mode == "待确认":
                    fact.mode = "rail"
                fact.duration_min = None
                fact.distance_km = None
                fact.fare_cny = None
                fact.departure_window = None
                fact.summary = "真实车次、方向、时刻和票价未能绑定到同一条铁路结果，待核验。"
                fact.route_steps.clear()
                fact.alternatives.clear()
            elif isinstance(fact, DayItem):
                from agent.itinerary.validation import time_range

                planned_range = time_range(fact.time_slot)
                has_valid_schedule = (
                    planned_range is not None
                    and fact.duration_min is not None
                    and fact.duration_min > 0
                    and fact.duration_min == planned_range[1] - planned_range[0]
                )
                fact.title = "铁路交通待核验"
                fact.fixed_time = False
                fact.tips = (
                    "此时间段仅作暂定排程窗口，不代表已核验车次或发到时刻；"
                    "具体铁路信息仍待确认。"
                )
                if not has_valid_schedule:
                    fact.time_slot = ""
                    fact.duration_min = None
            note = (
                "未能核验返程备选班次，已清除具体车次、时刻和票价；主行程不引用该备选。"
                if optional_rail_alternative
                else RAIL_BUDGET_EXCLUDED_NOTES[1]
            )
            if note not in itinerary.unconfirmed:
                itinerary.unconfirmed.append(note)
            if isinstance(fact, DayItem):
                schedule_note = (
                    "铁路日程项未能绑定到对应车票；保留的有效时间仅为暂定排程窗口，"
                    "不代表已核验发到时刻。"
                )
                if schedule_note not in itinerary.unconfirmed:
                    itinerary.unconfirmed.append(schedule_note)
            if optional_rail_alternative:
                issues.append(f"rail_alternative_unverified: {path}")
            elif pending_failed_query:
                issues.append(f"rail_query_pending: {path}")
            else:
                issues.append(f"rail_fact_unverified: {path}")
        # 已在本轮降级为 inference 的不再算"无依据的工具声明"：rail_fact_unverified
        # 已经如实记录了未核验，重复计成假话会把诚实降级判成造假。
        if not optional_rail_alternative and not demoted_here:
            issues.append(f"hallucination_suspect: {path} 标注为 tool 但结果中找不到依据")
    for fact, alternative_clause in rail_summaries_with_alternatives:
        primary_summary = fact.summary or ""
        verified_alternatives = [
            step
            for step in fact.alternatives
            if step.source.kind == "tool"
            and step.source.tool == "rail__get-tickets"
            and step.source.evidence_id
            and step.route_name
        ]
        verified_codes = {step.route_name.upper() for step in verified_alternatives}
        claimed_codes = {
            code.upper()
            for code in re.findall(
                r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", alternative_clause,
                re.IGNORECASE,
            )
        }
        if verified_alternatives:
            rendered_alternatives = []
            for step in verified_alternatives:
                details = [f"{step.route_name}次"]
                if step.time_window:
                    details.append(step.time_window)
                if step.fare_cny is not None:
                    details.append(f"¥{step.fare_cny:g}/人")
                rendered_alternatives.append(" ".join(details))
            fact.summary = (
                f"{primary_summary}；已核验备选："
                f"{'；'.join(rendered_alternatives)}。"
            )
        else:
            fact.summary = f"{primary_summary}；备选车次待重新查询。"
        if claimed_codes - verified_codes:
            note = "未核验的备选车次已从摘要移除，具体备选待重新查询。"
            if note not in itinerary.unconfirmed:
                itinerary.unconfirmed.append(note)
    return tool_results, failed_tools


def _is_generic_rail_station_transfer(item: DayItem) -> bool:
    title = item.title.strip()
    claim = f"{title} {item.tips or ''}"
    if re.search(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE):
        return False
    if re.search(r"→|->|至|出发|发车|到达|抵达|[¥￥]|\d+(?:\.\d+)?\s*元|\d{1,2}[:：]\d{2}", claim):
        return False
    return bool(
        re.search(r"(?:前往|去往|前去).*(?:站|车站)", title)
        and re.search(r"高铁|动车|火车|列车", claim)
    )


def _fill_missing_sights(itinerary: Itinerary, messages: list[dict[str, Any]]) -> None:
    """每日景点数低于用户下限时，用本轮已定位、尚未使用的地点补 rest 槽位。

    校验收到的行程常常每天只排 1 个景点（用户要求 2–3 个），而当天还留着
    「自由活动/休息」槽位。校验器给出的建议是"替换成一个新的具体景点"，但模型
    往往改不动。这里用 map_places 里已经核验过、当天还没用过的地点补上，
    地点本身不是编造的；找不到可用地点就原样返回，交给校验器如实报错。
    """
    from agent.itinerary.validation import is_sight_kind, time_range
    from agent.maps.places import (
        activity_places,
        geocode_evidence,
        normalize_place,
        place_name_matches,
    )
    from agent.planning.requests import (
        _place_wishes,
        daily_sight_count_bounds,
        excluded_requested_places,
        requested_places,
    )

    query = "\n".join(
        str(message.get("content") or "")
        for message in messages
        if is_user_request(message)
    )
    if "\n本次补充：" in query:
        tail = query.rsplit("\n本次补充：", 1)[-1]
        if (
            excluded_requested_places(tail)
            and not requested_places(tail)
            and daily_sight_count_bounds(tail, explicit_maximum=True) is None
            and daily_sight_count_bounds(tail) is None
        ):
            return
    bounds = daily_sight_count_bounds(query)
    if bounds is None or bounds[0] is None:
        return
    minimum = bounds[0]
    requested_rest = bool(re.search(
        r"午休|午间休|午后休|中午休|饭后休|(?:需要|要求|安排|保留|必须|要).{0,6}(?:休息|休憩)",
        query,
    ))
    excluded = _place_wishes(query, negated=True)
    evidence_types = {
        evidence["evidence_id"]: evidence.get("candidate_type", "")
        for evidence in geocode_evidence(messages)
    }

    def usable_sight(place: Any) -> bool:
        names = [name for name in (place.name, place.query_name) if name]
        if any(re.search(r"(?:站|机场|酒店|宾馆|旅馆|民宿|停车场|售票处|游客服务中心)$", name) for name in names):
            return False
        kind = evidence_types.get(place.source.evidence_id, "")
        if any(value in kind for value in ("交通设施", "住宿服务", "餐饮服务", "道路附属设施")):
            return False
        if any(place_name_matches(blocked, name) for blocked in excluded for name in names):
            return False
        return not any(
            re.search(r"(?:不去|别去|不(?:要|想)?(?:去|安排|参观|游览|前往)|避免|取消|跳过|放弃)\s*" + re.escape(name), query)
            for name in names
        )

    used = {
        normalize_place(name)
        for day in itinerary.days
        for item in day.items
        if is_sight_kind(item.kind)
        for name in activity_places(item.title, item.kind)
        if normalize_place(name)
    }
    available = [
        place
        for place in itinerary.map_places
        if place.name and normalize_place(place.name) not in used and usable_sight(place)
    ]
    if not available:
        return

    for day in itinerary.days:
        for item in day.items:
            if not available:
                return
            current = {
                normalize_place(name)
                for entry in day.items
                if is_sight_kind(entry.kind)
                for name in activity_places(entry.title, entry.kind)
                if normalize_place(name)
            }
            if len(current) >= minimum:
                break
            interval = time_range(item.time_slot)
            if item.kind != "rest" or item.fixed_time or interval is None:
                continue
            if re.search(r"午休|午间|午餐|午饭|中午|饭后", item.title) or (
                requested_rest and ("休" in item.title or interval[0] < 14 * 60 and interval[1] > 11 * 60)
            ):
                continue
            place = available.pop(0)
            item.title = place.name
            item.kind = "sightseeing"
            item.geo = place.geo
            item.place_ids = [place.id]
            item.tips = "由系统按本轮已核验地点补足每日景点数；具体游览顺序与入口待确认。"
            item.source = Source(
                kind="inference",
                tool=None,
                evidence_id=None,
                note="地点来自本轮已核验的地图结果，时段沿用原休息窗口。",
            )
            used.add(normalize_place(place.name))


def _widen_transport_windows(itinerary: Itinerary) -> None:
    """交通项声明的耗时超过时段长度时，按时长把窗口补齐。

    耗时来自已核验证据，不能改；错的是窗口写法。这里只把结束时间顺延到
    start + duration_min，随后由 _resolve_day_item_overlaps 把后面的推断项移动。
    跨过 24:00 就保持原样，交给校验器如实报错。
    """
    from agent.itinerary.validation import time_range

    for day in itinerary.days:
        for item in day.items:
            if item.source.kind != "tool" or item.duration_min is None:
                continue
            interval = time_range(item.time_slot)
            if interval is None:
                continue
            start, end = interval
            if item.duration_min <= end - start:
                continue
            new_end = start + item.duration_min
            if new_end >= 24 * 60:
                continue
            item.time_slot = (
                f"{start // 60:02d}:{start % 60:02d}-"
                f"{new_end // 60:02d}:{new_end % 60:02d}"
            )


def _resolve_day_item_overlaps(itinerary: Itinerary) -> None:
    """把推断活动的时段顺延，消掉地图补全后产生的时间重叠。

    只在"前一项结束得比后一项开始晚"时动作：把后一项整体后移，保持自身时长。
    已核验交通（source.kind == "tool"）与固定时段项一律不动——它们的时刻来自
    证据或用户要求，挪动等于造假。挪不进当天（超过 24:00）就保持原样，
    交给校验器如实报错。
    """
    from agent.itinerary.validation import time_range

    for day in itinerary.days:
        scheduled = [
            (start, end, position, item)
            for position, item in enumerate(day.items)
            if (interval := time_range(item.time_slot)) is not None
            for start, end in [interval]
        ]
        if len(scheduled) < 2:
            continue
        scheduled.sort()
        previous_end = scheduled[0][1]
        for idx_s, (start, end, position, item) in enumerate(scheduled[1:], start=1):
            if start >= previous_end:
                previous_end = max(previous_end, end)
                continue
            if item.fixed_time or item.source.kind == "tool":
                previous_end = max(previous_end, end)
                continue
            length = end - start
            new_start = previous_end
            new_end = new_start + length
            next_locked_start = min(
                (s for s, _e, _p, it in scheduled[idx_s + 1 :] if it.fixed_time or it.source.kind == "tool"),
                default=24 * 60,
            )
            if new_end >= 24 * 60 or new_end > next_locked_start:
                previous_end = max(previous_end, end)
                continue
            item.time_slot = (
                f"{new_start // 60:02d}:{new_start % 60:02d}-"
                f"{new_end // 60:02d}:{new_end % 60:02d}"
            )
            item.duration_min = length
            previous_end = new_end


def _verify_local_day_transport_sources(
    itinerary: Itinerary, messages: list[dict[str, Any]], issues: list[str]
) -> None:
    """Check local transfer items after existing arrival fitting supplies the gap."""
    _normalize_local_transport_day_items(itinerary, messages)
    for day_index, day in enumerate(itinerary.days):
        for item_index, item in enumerate(day.items):
            if item.kind == "transport" and item.source.kind == "tool" and item.source.tool == "data__amap_route":
                evidence, _ = _tool_context([
                    message for message in messages
                    if message.get("tool_call_id") == item.source.evidence_id
                ])
                if not (_has_tool_evidence(item, evidence) and _local_traffic_text_verified(item, item.tips or "", itinerary, day_index, messages)):
                    item.source.kind = "knowledge"
                    item.source.tool = None
                    item.source.evidence_id = None
                    item.source.confidence = min(item.source.confidence, 0.6)
                    item.source.note = "未找到可核验的来源；此项仅作规划建议，出行前请进一步确认。"
            _qualify_local_traffic_tips(item, itinerary, day_index, messages)


_LOCAL_TRAFFIC_MODES = {"步行": "walking", "走路": "walking", "徒步": "walking",
                        "地铁": "transit", "公交": "transit", "公共交通": "transit",
                        "驾车": "driving", "自驾": "driving", "打车": "driving", "出租车": "driving"}
_LOCAL_TRAFFIC_NUMBER = re.compile(
    r"(?:(?:预计|大约|大概|约|耗时|用时|距离|全程|票价|车费)\s*)?"
    r"\d+(?:\.\d+)?\s*(公里|千米|km|米|分钟|小时|秒|元)", re.IGNORECASE,
)
_LOCAL_TRAFFIC_LINE = re.compile(r"(?:地铁)?\d+(?:号线|路)")


def _local_traffic_text_verified(
    item: DayItem, text: str, itinerary: Itinerary, day_index: int, messages: list[dict[str, Any]],
) -> bool:
    from agent.itinerary.routes import (
        _amap_route_call_matches_endpoints,
        _local_transport_title_route,
    )

    mode = next((value for term, value in _LOCAL_TRAFFIC_MODES.items() if term in text), None)
    endpoints, title_mode = _local_transport_title_route(item.title)
    mode = mode or title_mode
    clause = re.split(r"[，,；;。\n]", text)[0]
    prose_endpoints = re.split(r"→|至|到|前往", clause, maxsplit=1)
    if len(prose_endpoints) == 2:
        origin = re.sub(r"^(?:从|由)", "", prose_endpoints[0])
        origin = re.split("|".join(_LOCAL_TRAFFIC_MODES), origin)[0].strip()
        destination = re.split(r"约|预计|大约|耗时|全程|距离|\d", prose_endpoints[1])[0].strip()
        if origin and destination:
            endpoints = [origin, destination]
    if len(endpoints) != 2 or mode is None:
        return False
    candidates = [leg for leg in itinerary.transport if leg.day_index == day_index]
    if item.source.kind == "tool" and item.source.tool == "data__amap_route":
        candidates.append(TransportItem(mode=mode, from_name=endpoints[0], to_name=endpoints[1], source=item.source))
    for leg in candidates:
        if (
            leg.source.kind != "tool" or leg.source.tool != "data__amap_route"
            or leg.mode != mode or not leg.source.evidence_id
            or not place_matches(endpoints[0], leg.from_name)
            or not place_matches(endpoints[1], leg.to_name)
            or not _amap_route_call_matches_endpoints(leg, itinerary, messages)
        ):
            continue
        evidence, _ = _tool_context([message for message in messages if message.get("tool_call_id") == leg.source.evidence_id])
        probe = leg.model_copy(update={"summary": text, "distance_km": None, "duration_min": None, "fare_cny": None})
        if _has_tool_evidence(probe, evidence):
            return True
    return False


def _qualify_local_traffic_tips(
    item: DayItem, itinerary: Itinerary, day_index: int, messages: list[dict[str, Any]],
) -> None:
    if not item.tips or (item.source.tool or "").startswith("rail__"):
        return
    parts = re.split(r"([；;。\n])", item.tips)
    for index in range(0, len(parts), 2):
        text = parts[index]
        if not any(term in text + item.title for term in _LOCAL_TRAFFIC_MODES):
            continue
        if (not any(term in text for term in _LOCAL_TRAFFIC_MODES)
            and re.search(r"早餐|午餐|晚餐|用餐|休息|午休|游览|参观|停留", text)):
            continue
        if not (_LOCAL_TRAFFIC_NUMBER.search(text) or _LOCAL_TRAFFIC_LINE.search(text)):
            continue
        if _local_traffic_text_verified(item, text, itinerary, day_index, messages):
            continue

        def pending(match: re.Match[str], *, clause: str = text) -> str:
            unit = match[1].lower()
            if unit in {"分钟", "小时", "秒"} and re.search(
                r"(?:早餐|午餐|晚餐|用餐|休息|午休|游览|参观|停留)(?:约|预留|安排|\s)*$",
                clause[:match.start()],
            ):
                return match.group()
            return "距离待核验" if unit in {"公里", "千米", "km", "米"} else "费用待核验" if unit == "元" else "耗时待核验"

        parts[index] = _LOCAL_TRAFFIC_LINE.sub("交通线路待核验", _LOCAL_TRAFFIC_NUMBER.sub(pending, text))
    item.tips = "".join(parts)


def _bind_weather_result(
    fact: Weather,
    messages: list[dict[str, Any]],
    destination: str,
    day_date: str,
) -> None:
    candidates = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        if fact.source.evidence_id and call_id != fact.source.evidence_id:
            continue
        try:
            envelope = json.loads(message.get("content") or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        if (
            not isinstance(envelope, dict)
            or not envelope.get("ok")
            or envelope.get("tool") != "open_meteo__weather_forecast"
            or not isinstance(call_id, str)
        ):
            continue
        if _weather_location_matches(messages, call_id, destination, day_date) is not True:
            continue
        evidence_results, _ = _tool_context([message])
        for result in evidence_results.get("open_meteo__weather_forecast", []):
            values = _weather_values_for_date(result, day_date)
            description = _weather_text(values) if values else None
            if values and description:
                candidates.append((call_id, values, description))
    if len(candidates) != 1:
        return
    call_id, values, description = candidates[0]
    fact.source.evidence_id = call_id
    fact.text = description
    fact.temp_min = values.get("temperature_2m_min")
    fact.temp_max = values.get("temperature_2m_max")


def _fit_final_schedule(
    itinerary: Itinerary, render_answer: bool, messages: list[dict[str, Any]],
) -> Itinerary:
    from agent.itinerary.schedule import fit_anchored_station_transfers

    itinerary = Itinerary.model_validate(
        fit_flexible_arrival(itinerary.model_dump(mode="json"), messages=messages)
    )
    if fit_anchored_station_transfers(itinerary, messages):
        normalize_self_arranged_transfers(itinerary, messages)
    if render_answer:
        itinerary = Itinerary.model_validate(normalize_planned_times(itinerary.model_dump(mode="json")))
    return itinerary


def _finalize_answer(
    itinerary: Itinerary,
    issues: list[str],
    render_answer: bool,
    messages: list[dict[str, Any]],
    *,
    schedule_prepared: bool = False,
) -> Itinerary:
    """Check schedule feasibility, apply attraction rules and render the answer."""
    from agent.itinerary.schedule import route_schedule_check

    if not schedule_prepared:
        itinerary = _fit_final_schedule(itinerary, render_answer, messages)
    schedule_conflicts, schedule_warnings = route_schedule_check(itinerary, messages=messages)
    _refresh_current_findings(itinerary, schedule_warnings, messages, schedule_conflicts=schedule_conflicts)
    for conflict in schedule_conflicts:
        note = "行程排期冲突：" + conflict["message"]
        if note not in itinerary.unconfirmed:
            itinerary.unconfirmed.append(note)
        issues.append(f"schedule_conflict: {conflict['message']}")
    for warning in schedule_warnings:
        note = warning["message"]
        if note not in itinerary.unconfirmed:
            itinerary.unconfirmed.append(note)

    from agent.itinerary.attractions import matching_rules

    itinerary.attraction_rules = matching_rules(itinerary.model_dump(mode="json"))
    stale_rule_names = list(
        dict.fromkeys(
            str(rule.get("name") or "").strip()
            for rule in itinerary.attraction_rules
            if isinstance(rule, dict) and rule.get("status") == "needs_review" and rule.get("name")
        )
    )
    if stale_rule_names:
        stale_note = (
            "以下场馆开放规则超过复核期，请出行前通过官方渠道复核闭馆日与停止入馆时间："
            + "、".join(stale_rule_names)
            + "。"
        )
        if stale_note not in itinerary.unconfirmed:
            itinerary.unconfirmed.append(stale_note)
    itinerary.answer = render_itinerary_answer(itinerary.model_dump(mode="json"))
    final_detail_issues = detail_issues(itinerary, messages=messages)
    if _has_verified_city_level_departure(itinerary, messages):
        origin_issue = "detail_incomplete: transport 缺少从用户出发地开始的首段交通"
        final_detail_issues = [issue for issue in final_detail_issues if issue != origin_issue]
    issues.extend(final_detail_issues)
    return itinerary


def _refresh_current_findings(
    itinerary: Itinerary, schedule_warnings: list[dict[str, Any]], messages: list[dict[str, Any]],
    *, schedule_conflicts: list[dict[str, Any]] | None = None,
) -> None:
    """Recompute owned warnings; free-form notes and source history remain intact."""
    from agent.itinerary.quality import is_system_experience_note
    from agent.itinerary.review import quality_findings

    managed_messages = {
        str(item.get("message")) for item in itinerary.advisories
        if item.get("managed_by") == "current_findings" and item.get("message")
    }
    itinerary.advisories = [item for item in itinerary.advisories if item.get("managed_by") != "current_findings"]
    duration_note = re.compile(r"(?:第\d+天[：: ]+)?[^\n]+→[^\n]+ 没有可用于排期校验的已核验路线耗时。")
    old_conflict = re.compile(
        r"行程排期冲突：(?:组合活动内已核验交通与缓冲至少需要\d+分钟，超过共享活动窗口\d+分钟。"
        r"|已核验路线需 \d+ 分钟，另留 \d+ 分钟接驳缓冲；当前仅有 \d+ 分钟，至少缺 \d+ 分钟。)"
    )
    itinerary.unconfirmed = [
        note for note in itinerary.unconfirmed
        if note not in managed_messages and not duration_note.fullmatch(note) and not old_conflict.fullmatch(note)
        and not is_system_experience_note(note)
    ]
    phase_notice = "本地必查资料阶段已结束，该项保留待确认；具体点位和路线由行程草稿后的地图补查核验，不继续重复查询。"
    if (itinerary.transport_coverage and not schedule_warnings and all(
        leg.status in {"verified", "not_required"} for leg in itinerary.transport_coverage
    )):
        itinerary.unconfirmed = [note for note in itinerary.unconfirmed if not re.fullmatch(
            r"s\d+：[^\n]*(?:路线|接驳)[^\n]*未能核验[；;]" + re.escape(phase_notice), note,
        )]
    adjustments: dict[str, list[str]] = {}
    for note in itinerary.unconfirmed:
        match = re.fullmatch(r"第(\d+)天返程衔接需要压缩未锁定游览共\d+分钟（[^\n]+），后续餐休及游览时段已前移；请确认是否接受此节奏。", note)
        if match:
            adjustments.setdefault(match[1], []).append(note)
    for day, notes in adjustments.items():
        if len(notes) > 1:
            itinerary.unconfirmed = [note for note in itinerary.unconfirmed if note not in notes]
            itinerary.unconfirmed.append(f"第{day}天返程衔接已多次调整未锁定游览；请确认当前日程的游览和餐休节奏，逐次调整记录保留在执行历史。")
    query = "\n".join(str(m.get("content") or "") for m in messages if is_user_request(m))
    for warning in [*schedule_warnings, *(schedule_conflicts or [])]:
        item_index = warning.get("item_index")
        if item_index is None:
            paths = warning.get("related_paths") or []
            match = re.match(r"/days/(\d+)/items/(\d+)", paths[0]) if paths else None
            day_index, item_index = (int(match[1]), int(match[2])) if match else (warning.get("day_index"), None)
        else:
            day_index = warning.get("day_index")
        itinerary.advisories.append({
            "managed_by": "current_findings", "code": warning["code"],
            "day_index": day_index, "item_index": item_index,
            "from_place_id": warning.get("from_place_id"), "to_place_id": warning.get("to_place_id"),
            "message": ("行程排期冲突：" if warning in (schedule_conflicts or []) else "") + warning["message"],
        })
    for finding in quality_findings(itinerary.model_dump(mode="json"), query):
        message = "行程体验待优化：" + finding["message"]
        if message not in itinerary.unconfirmed:
            itinerary.unconfirmed.append(message)


def _has_verified_city_level_departure(
    itinerary: Itinerary, messages: list[dict[str, Any]]
) -> bool:
    request = itinerary.request_summary
    if not request.origin or not request.destination or not request.start_date:
        return False
    for leg in itinerary.transport:
        if not _verified_city_departure_id(itinerary, leg, messages):
            continue
        scope_note = f"城市范围查询 {request.origin}→{request.destination}"
        if scope_note not in (leg.source.note or ""):
            leg.source.note = f"{leg.source.note or ''}；{scope_note}".strip("；")
        for day in itinerary.days:
            for item in day.items:
                if (item.source.kind == "tool" and item.source.tool == "rail__get-tickets"
                        and item.source.evidence_id == leg.source.evidence_id
                        and scope_note not in (item.source.note or "")):
                    item.source.note = f"{item.source.note or ''}；{scope_note}".strip("；")
        return True
    return False


