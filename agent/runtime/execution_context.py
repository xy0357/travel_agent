"""Shared execution-context helpers for RunManager and background Worker."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from agent.planning.intent import apply_reply_context, parse_intent, resolve_followup
from agent.planning.mediation import mediate_group_preferences
from agent.planning.requests import requested_places
from agent.runtime.finalization import (
    active_deep_research,
    active_deferred_discovery,
    active_previous_itinerary,
    active_reply_to,
    active_reusable_evidence,
)


def prepare_effective_query(
    query: str,
    *,
    reply_to: dict[str, Any] | None = None,
    previous_itinerary: dict[str, Any] | None = None,
    base_query_override: str = "",
) -> str:
    """Apply reply context and optional followup resolution consistently."""
    query_with_reply = apply_reply_context(query, reply_to, previous_itinerary)
    if base_query_override:
        return resolve_followup(
            query_with_reply,
            [
                {
                    "role": "user",
                    "name": "user_request",
                    "content": base_query_override,
                }
            ],
            preserve_base_slots=True,
        )
    return query_with_reply


def _record_field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _created_sort_key(value: Any) -> tuple[float, str]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (float(value), "")
    if isinstance(value, str) and value.strip():
        try:
            return (datetime.fromisoformat(value.strip()).timestamp(), value)
        except ValueError:
            return (0.0, value)
    return (0.0, "")


def _extract_prior_itinerary(item: Any) -> dict[str, Any]:
    itinerary = _record_field(item, "itinerary")
    if isinstance(itinerary, dict):
        return itinerary
    result_raw = _record_field(item, "result_json")
    if isinstance(result_raw, str) and result_raw.strip():
        try:
            result_raw = json.loads(result_raw)
        except ValueError:
            result_raw = None
    if isinstance(result_raw, Mapping) and isinstance(result_raw.get("itinerary"), dict):
        return dict(result_raw["itinerary"])
    return {}


def resolve_direct_previous(
    previous_itinerary: dict[str, Any] | None,
    *,
    session_id: str,
    user_id: str,
    exclude_run_id: str,
    records: Iterable[Any] = (),
) -> dict[str, Any] | None:
    """Recover session destination summary for @tool turns when previous_itinerary is None."""
    if previous_itinerary is not None:
        return previous_itinerary
    if not session_id:
        return None
    matching = [
        record
        for record in records
        if _record_field(record, "session_id") == session_id
        and _record_field(record, "user_id") == user_id
        and _record_field(record, "run_id") != exclude_run_id
    ]
    for prior in sorted(
        matching,
        key=lambda item: _created_sort_key(_record_field(item, "created_at")),
        reverse=True,
    ):
        slots = parse_intent(str(_record_field(prior, "query") or ""))
        prior_it = _extract_prior_itinerary(prior)
        prior_summary = (
            prior_it.get("request_summary")
            if isinstance(prior_it.get("request_summary"), dict)
            else {}
        )
        dest_val = str(
            slots.get("destination")
            or prior_summary.get("destination")
            or prior_it.get("destination")
            or _record_field(prior, "destination_hint")
            or ""
        ).strip()
        if dest_val:
            return {
                "request_summary": {
                    "destination": dest_val,
                    **({"origin": str(slots["origin"])} if slots.get("origin") else {}),
                    **({"days": int(slots["days"])} if isinstance(slots.get("days"), int) else {}),
                }
            }
    return None


@contextmanager
def bind_run_execution_context(
    *,
    previous_itinerary: dict[str, Any] | None = None,
    reply_to: dict[str, Any] | None = None,
    deep_research: bool = False,
    reusable_evidence: dict[str, Any] | None = None,
    deferred_discovery: dict[str, Any] | None = None,
) -> Iterator[None]:
    """Bind run-scoped ContextVars and reset them cleanly on exit."""
    prev_token = active_previous_itinerary.set(previous_itinerary)
    reply_token = active_reply_to.set(reply_to)
    evidence_token = active_reusable_evidence.set(reusable_evidence)
    deferred_token = active_deferred_discovery.set(deferred_discovery)
    deep_token = active_deep_research.set(bool(deep_research))
    try:
        yield
    finally:
        active_deep_research.reset(deep_token)
        active_deferred_discovery.reset(deferred_token)
        active_reusable_evidence.reset(evidence_token)
        active_reply_to.reset(reply_token)
        active_previous_itinerary.reset(prev_token)


def emit_group_mediation_trace(
    trace: Any,
    *,
    query: str,
    destination_hint: str = "",
) -> dict[str, Any] | None:
    """Run group preference mediation and emit existing tool_result trace event."""
    dest_hint = str(destination_hint or (parse_intent(query).get("destination") or ""))
    mediation = mediate_group_preferences(
        text=query,
        destination=dest_hint,
    )
    if mediation is not None and trace is not None:
        trace.event(
            "tool_result",
            name="local__mediate_group",
            call_id=f"med_{uuid.uuid4().hex[:10]}",
            ok=True,
            duration_ms=1,
            tool_card=mediation["tool_card"],
        )
    return mediation


_REUSABLE_EVIDENCE_STATUSES = frozenset(
    {"submitted", "finished", "cancelled", "cancelling", "running"}
)
_DISCOVERY_REUSE_TOOLS = frozenset(
    {
        "data__diandian_ask",
        "data__guide_search",
        "data__amap_poi_search",
        "data__flyai_flights",
        "data__flyai_hotels",
        "data__flyai_poi",
        "rednote__search_notes",
        "rednote__get_note_content",
    }
)
_ALL_REUSE_TOOLS = _DISCOVERY_REUSE_TOOLS | frozenset(
    {
        "rail__get-tickets",
        "open_meteo__weather_forecast",
        "open_meteo__geocoding",
        "data__amap_geocode",
        "data__amap_route",
    }
)
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def is_reusable_tool_enabled(
    tool_name: str, cfg_settings: Any, disabled_mcp: set[str]
) -> bool:
    """Return True when the given tool belongs to an enabled integration."""
    if tool_name.startswith("rednote__"):
        return "rednote" not in disabled_mcp
    if tool_name.startswith("rail__"):
        return "rail" not in disabled_mcp
    if tool_name.startswith("open_meteo__"):
        return "open_meteo" not in disabled_mcp
    if tool_name.startswith("osm__"):
        return "osm" not in disabled_mcp
    if tool_name.startswith("rollinggo__"):
        return "rollinggo" not in disabled_mcp
    if tool_name == "data__diandian_ask":
        return bool(getattr(cfg_settings, "diandian_enabled", True))
    if tool_name == "data__guide_search":
        return bool(getattr(cfg_settings, "guide_search_enabled", True))
    if tool_name.startswith("data__amap_"):
        return bool(getattr(cfg_settings, "amap_enabled", True))
    if tool_name.startswith("data__flyai_"):
        return bool(getattr(cfg_settings, "flyai_enabled", True))
    if tool_name.startswith("data__amadeus_"):
        return bool(getattr(cfg_settings, "amadeus_enabled", True))
    return True


def _safe_under_trace_dir(candidate: Path, resolved_trace_dir: Path) -> Path | None:
    try:
        resolved = candidate.resolve()
        resolved.relative_to(resolved_trace_dir)
    except (OSError, ValueError):
        return None
    return resolved


def _resolve_companion_file(
    item: Any,
    resolved_trace_dir: Path,
    suffix: str,
    direct_attr: str,
) -> Path | None:
    direct = _record_field(item, direct_attr)
    if isinstance(direct, (str, Path)) and str(direct).strip():
        safe = _safe_under_trace_dir(Path(direct), resolved_trace_dir)
        if safe is not None and safe.is_file():
            return safe
    trace_raw = _record_field(item, "trace_path")
    if isinstance(trace_raw, (str, Path)) and str(trace_raw).strip():
        safe = _safe_under_trace_dir(Path(trace_raw).with_suffix(suffix), resolved_trace_dir)
        if safe is not None and safe.is_file():
            return safe
    run_id = str(_record_field(item, "run_id") or "")
    if _SAFE_RUN_ID_RE.fullmatch(run_id) and ".." not in run_id:
        safe = _safe_under_trace_dir(resolved_trace_dir / f"{run_id}{suffix}", resolved_trace_dir)
        if safe is not None and safe.is_file():
            return safe
    return None


def _extract_item_options(item: Any) -> dict[str, Any]:
    opts = _record_field(item, "options")
    if isinstance(opts, Mapping):
        return dict(opts)
    raw = _record_field(item, "options_json")
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            return {}
    return {}


def _extract_reusable_tool_maps(
    raw_msgs: list[Any],
    cfg_settings: Any,
    disabled_mcp: set[str],
) -> tuple[
    dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]],
    dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]],
    dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]],
    dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]],
    dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]],
]:
    calls_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    for msg in raw_msgs:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            cid = call.get("id")
            fn = call.get("function") or {}
            name = fn.get("name")
            if isinstance(cid, str) and isinstance(name, str):
                calls_by_id[cid] = (name, call)

    discovery_map: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    rail_map: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    weather_map: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    geo_map: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    route_map: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}

    for msg in raw_msgs:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        cid = msg.get("tool_call_id")
        if not isinstance(cid, str) or cid not in calls_by_id:
            continue
        tool_name, orig_call = calls_by_id[cid]
        if (
            tool_name not in _ALL_REUSE_TOOLS
            or not is_reusable_tool_enabled(tool_name, cfg_settings, disabled_mcp)
        ):
            continue
        raw_content = msg.get("content")
        if not isinstance(raw_content, str):
            continue
        try:
            env = json.loads(raw_content)
        except ValueError:
            continue
        if not isinstance(env, dict) or env.get("ok") is not True:
            continue
        if tool_name == "rail__get-tickets":
            data = env.get("data")
            rows = data.get("trains") if isinstance(data, dict) else data
            if not isinstance(rows, list) or not rows:
                continue
        fn = orig_call.get("function") or {}
        arg_key = str(fn.get("arguments") or "")
        single_assistant = {
            "role": "assistant",
            "content": "",
            "tool_calls": [orig_call],
        }
        clean_tool = {
            "role": "tool",
            "tool_call_id": cid,
            "content": raw_content,
        }
        pair = (single_assistant, clean_tool)
        if tool_name == "rail__get-tickets":
            rail_map[(tool_name, arg_key)] = pair
        elif tool_name.startswith("open_meteo__"):
            weather_map[(tool_name, arg_key)] = pair
        elif tool_name == "data__amap_geocode":
            geo_map[(tool_name, arg_key)] = pair
        elif tool_name == "data__amap_route":
            route_map[(tool_name, arg_key)] = pair
        else:
            discovery_map[(tool_name, arg_key)] = pair

    return discovery_map, rail_map, weather_map, geo_map, route_map


def collect_reusable_session_evidence(
    records: Iterable[Any],
    *,
    trace_dir: Path,
    session_id: str,
    user_id: str,
    exclude_run_id: str | None = None,
    target_destination: str | None = None,
    load_itinerary_fallback: bool = True,
    request_query_resolver: Callable[[Any], str] | None = None,
) -> dict[str, Any] | None:
    """Recover verified tool evidence across recent or interrupted runs in the same session."""
    if not session_id:
        return None
    from agent.config import settings as cfg_settings

    resolved_trace_dir = trace_dir.resolve()
    disabled_mcp = {
        part.strip().lower()
        for part in str(getattr(cfg_settings, "disabled_mcp_servers", "") or "").split(",")
        if part.strip()
    }
    candidates = [
        item
        for item in records
        if _record_field(item, "session_id") == session_id
        and _record_field(item, "user_id") == user_id
        and not bool(_record_field(item, "replay", False))
        and str(_record_field(item, "run_id") or "") != (exclude_run_id or "")
        and str(_record_field(item, "status") or "") in _REUSABLE_EVIDENCE_STATUSES
    ]
    candidates.sort(
        key=lambda item: _created_sort_key(_record_field(item, "created_at")),
        reverse=True,
    )

    want_dest_key = str(target_destination or "").removesuffix("市").strip()
    anchor: dict[str, Any] | None = None
    discovery_map: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    rail_map: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    weather_map: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    geo_map: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    route_map: dict[tuple[str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    places_acc: list[str] = []
    same_dest_scanned = 0

    for item in candidates:
        msg_path = _resolve_companion_file(
            item, resolved_trace_dir, ".messages.json", "messages_path"
        )
        if msg_path is None:
            continue
        try:
            raw_msgs = json.loads(msg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(raw_msgs, list) or not raw_msgs:
            continue

        c_disc, c_rail, c_weather, c_geo, c_route = _extract_reusable_tool_maps(
            raw_msgs, cfg_settings, disabled_mcp
        )
        if not (c_disc or c_rail or c_weather or c_geo or c_route):
            continue

        itinerary = _extract_prior_itinerary(item) or None
        if itinerary is None and load_itinerary_fallback:
            it_path = _resolve_companion_file(
                item, resolved_trace_dir, ".itinerary.json", "itinerary_path"
            )
            if it_path is not None:
                try:
                    loaded = json.loads(it_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        itinerary = loaded
                except (OSError, ValueError, TypeError):
                    itinerary = None

        summary_req = (
            itinerary.get("request_summary")
            if isinstance(itinerary, dict) and isinstance(itinerary.get("request_summary"), dict)
            else {}
        )
        raw_user_query = next(
            (
                str(m.get("content") or "")
                for m in raw_msgs
                if isinstance(m, dict)
                and m.get("role") == "user"
                and m.get("name") == "user_request"
                and str(m.get("content") or "").strip()
            ),
            "",
        )
        if raw_user_query:
            req_query = raw_user_query
        else:
            raw_query = (
                request_query_resolver(item)
                if request_query_resolver is not None
                else str(_record_field(item, "query") or "")
            )
            opts = _extract_item_options(item)
            base_override = str(
                _record_field(item, "base_query_override")
                or opts.get("base_query_override")
                or ""
            )
            item_reply = _record_field(item, "reply_to") or opts.get("reply_to")
            req_query = (
                prepare_effective_query(
                    raw_query,
                    reply_to=item_reply if isinstance(item_reply, dict) else None,
                    previous_itinerary=itinerary,
                    base_query_override=base_override,
                )
                if base_override
                else raw_query
            )

        slots = parse_intent(req_query)
        cand_dest = str(
            summary_req.get("destination")
            or (itinerary.get("destination") if isinstance(itinerary, dict) else "")
            or slots.get("destination")
            or _record_field(item, "destination_hint")
            or ""
        ).strip()
        cand_dest_key = cand_dest.removesuffix("市").strip()

        if want_dest_key and cand_dest_key != want_dest_key:
            continue

        cand_start = summary_req.get("start_date") or slots.get("start_date")
        cand_end = summary_req.get("end_date") or slots.get("end_date")

        if anchor is None:
            days_val = (
                len(itinerary.get("days") or [])
                if isinstance(itinerary, dict) and itinerary.get("days")
                else slots.get("days")
            )
            anchor = {
                "source_run_id": str(_record_field(item, "run_id") or ""),
                "destination": cand_dest,
                "dest_key": cand_dest_key,
                "origin": str(slots.get("origin") or ""),
                "days": days_val,
                "start_date": cand_start,
                "end_date": cand_end,
            }
            discovery_map.update(c_disc)
            rail_map.update(c_rail)
            weather_map.update(c_weather)
            geo_map.update(c_geo)
            route_map.update(c_route)
            places_acc.extend(requested_places(req_query))
            same_dest_scanned = 1
        else:
            if anchor["dest_key"] and cand_dest_key != anchor["dest_key"]:
                continue
            same_dest_scanned += 1
            for k, v in c_disc.items():
                discovery_map.setdefault(k, v)
            for k, v in c_rail.items():
                rail_map.setdefault(k, v)
            for k, v in c_geo.items():
                geo_map.setdefault(k, v)
            for k, v in c_route.items():
                route_map.setdefault(k, v)
            if (
                anchor["start_date"]
                and anchor["end_date"]
                and cand_start == anchor["start_date"]
                and cand_end == anchor["end_date"]
            ):
                for k, v in c_weather.items():
                    weather_map.setdefault(k, v)
            places_acc.extend(requested_places(req_query))

        if (
            discovery_map
            and rail_map
            and weather_map
            and geo_map
            and route_map
        ) or same_dest_scanned >= 12:
            break

    if anchor is None:
        return None
    return {
        "source_run_id": anchor["source_run_id"],
        "destination": anchor["destination"],
        "origin": anchor["origin"],
        "days": anchor["days"],
        "start_date": anchor["start_date"],
        "end_date": anchor["end_date"],
        "places": list(dict.fromkeys(places_acc)),
        "discovery_pairs": list(discovery_map.values()),
        "rail_pairs": list(rail_map.values()),
        "weather_pairs": list(weather_map.values()),
        "geo_pairs": list(geo_map.values()),
        "route_pairs": list(route_map.values()),
    }
