"""Disclose unresolved local handoffs without creating route or timing facts."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import ValidationError

from agent.itinerary.rail_preparation import explicit_one_way_requested
from agent.itinerary.schedule import (
    _is_intercity_mode,
    _is_rail_mode,
    _station_key,
    _verified_rail_schedule_fact,
    ordered_route_edges,
    prior_lodging_departure_edges,
    required_transport,
)
from agent.itinerary.time_slots import parse_time_range
from agent.schemas import Itinerary, TransportCoverage, TransportItem

MANUAL_TRANSFER_CODE = "local_transfer_manual_arrangement"
MANUAL_TRANSFER_OWNER = "manual_transfer_fallback"
_PLACEHOLDER_NOTE = "系统识别的待查询路段，不是路线查询结果"
_MODE_LABELS = {"walking": "步行", "walk": "步行", "transit": "公共交通", "bus": "公交",
                "driving": "出租车或驾车", "drive": "出租车或驾车", "taxi": "出租车"}


def _calendar_date(value: str) -> bool:
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _matches(leg: object, row: TransportCoverage) -> bool:
    return (getattr(leg, "day_index", None) in {None, row.day_index}
            and getattr(leg, "from_name", None) == row.from_name
            and getattr(leg, "to_name", None) == row.to_name)


def _station_deadline(
    itinerary: Itinerary, row: TransportCoverage, messages: list[dict] | None,
) -> tuple[str | None, str | None]:
    if row.kind != "departure":
        return None, None
    trains = [leg for leg in itinerary.transport if _is_rail_mode(leg.mode)
              and leg.day_index in {None, row.day_index}
              and _station_key(leg.from_name) == _station_key(row.to_name)
              and _verified_rail_schedule_fact(leg, row.date, messages, itinerary.request_summary.travelers, itinerary=itinerary)]
    if len(trains) != 1:
        return None, None
    window = parse_time_range(trains[0].departure_window or "")
    if not window or window[0] < 10:
        return None, None
    deadline = window[0] - 10
    return f"{deadline // 60:02d}:{deadline % 60:02d}", trains[0].source.evidence_id


def apply_manual_transfer_fallback(
    raw: dict, messages: list[dict] | None = None, *, conflict_paths: set[str] | None = None,
) -> dict:
    """Called after recovery is exhausted; preserve schedules and all source facts."""
    from agent.itinerary.rendering import submission_defaults

    candidate = submission_defaults(raw)
    for index, leg in enumerate(candidate.get("transport") or []):
        if not isinstance(leg, dict) or leg.get("status") != "self_arranged":
            continue
        try:
            TransportItem.model_validate(leg)
        except ValidationError:
            pass
        else:
            if f"/transport/{index}/departure_window" in (conflict_paths or set()):
                if _is_intercity_mode(str(leg.get("mode") or "")) or not leg.get("from_name") or not leg.get("to_name"):
                    continue
                leg.update(
                    status="pending", departure_window=None, summary="", duration_min=None,
                    distance_km=None, fare_cny=None, route_geometry=None, route_steps=[], alternatives=[],
                )
                leg["source"] = {"kind": "inference", "note": "接驳方式与耗时未核验，由用户自行安排。"}
            continue
        if _is_intercity_mode(str(leg.get("mode") or "")) or not leg.get("from_name") or not leg.get("to_name"):
            continue
        # Keep every fact for final validation; only correct the inconsistent status.
        leg["status"] = "pending"
    itinerary = Itinerary.model_validate(candidate)
    _refresh_manual_transfers(itinerary, messages)
    return itinerary.model_dump(mode="json")


def refresh_manual_transfers(itinerary: Itinerary, messages: list[dict] | None = None) -> None:
    """Refresh only previously disclosed segments when facts or the schedule change."""
    notes = [note for note in itinerary.advisories
             if note.get("code") == MANUAL_TRANSFER_CODE and note.get("managed_by") == MANUAL_TRANSFER_OWNER]
    identifiers = {note["leg_id"] for note in notes if isinstance(note.get("leg_id"), str)}
    if notes:
        _refresh_manual_transfers(itinerary, messages, identifiers)


def _refresh_manual_transfers(
    itinerary: Itinerary, messages: list[dict] | None, identifiers: set[str] | None = None,
) -> None:
    one_way = explicit_one_way_requested(messages or [], itinerary)
    itinerary.transport_coverage = required_transport(itinerary, one_way=one_way)
    old_messages = {str(note.get("message")) for note in itinerary.advisories
                    if note.get("code") == MANUAL_TRANSFER_CODE and note.get("managed_by") == MANUAL_TRANSFER_OWNER}
    itinerary.advisories = [note for note in itinerary.advisories
                           if not (note.get("code") == MANUAL_TRANSFER_CODE
                                   and note.get("managed_by") == MANUAL_TRANSFER_OWNER)]
    itinerary.unconfirmed = [note for note in itinerary.unconfirmed if note not in old_messages]
    edges, _ = ordered_route_edges(itinerary)
    prior_lodging_keys = {
        (d_idx, prior_place.name, first_sight.name)
        for d_idx, prior_place, first_sight in prior_lodging_departure_edges(itinerary)
    }
    for row in itinerary.transport_coverage:
        if (identifiers is not None and row.id not in identifiers
                or row.kind == "intercity" or row.status in {"verified", "not_required", "self_arranged"}
                or not row.from_name.strip() or not row.to_name.strip() or not _calendar_date(row.date)
                or _is_intercity_mode(row.mode)):
            continue
        matching_edges = [edge for edge in edges if edge.day_index == row.day_index
                          and edge.origin.name == row.from_name and edge.destination.name == row.to_name]
        is_prior_lodging_edge = (row.day_index, row.from_name, row.to_name) in prior_lodging_keys
        if row.kind == "local" and not is_prior_lodging_edge and (
            len(matching_edges) != 1 or matching_edges[0].pending_reason
        ):
            continue
        existing = [leg for leg in itinerary.transport if _matches(leg, row)]
        if any(_is_intercity_mode(leg.mode) or leg.source.kind == "tool" or leg.source.evidence_id
               or any(step.source.kind == "tool" or step.source.evidence_id
                      for step in [*leg.route_steps, *leg.alternatives]) for leg in existing):
            continue
        recommendation = next((leg.recommended_mode or _MODE_LABELS.get(leg.mode.casefold())
                               for leg in existing if leg.recommended_mode or leg.mode.casefold() in _MODE_LABELS),
                              _MODE_LABELS.get(row.mode.casefold(), "公共交通或出租车"))
        deadline, evidence_id = _station_deadline(itinerary, row, messages)
        message = (f"本地接驳待自行安排：{row.date} {row.from_name}→{row.to_name}｜自行安排；"
                   f"推荐方式：{recommendation}（建议，出发前核对）；可用时间窗口与可行性待确认。")
        if deadline:
            message += f"按已核验列车须在{deadline}前到站，保留发车前10分钟；仍需确认能否赶上。"
        elif row.kind == "departure":
            message += "到站截止待真实班次确认，不提供推测时刻。"
        message += "具体路线、耗时、费用及步行距离待确认；可按该段单独补查。"
        row.status, row.evidence_id = "pending", None
        row.departure_window, row.arrival_deadline = None, deadline
        row.recommended_mode, row.reason = recommendation, message
        itinerary.advisories.append({
            "code": MANUAL_TRANSFER_CODE, "managed_by": MANUAL_TRANSFER_OWNER,
            "leg_id": row.id, "day_index": row.day_index, "date": row.date, "kind": row.kind,
            "from_name": row.from_name, "to_name": row.to_name, "status": "pending",
            "recommended_mode": recommendation, "departure_window": None,
            "arrival_deadline": deadline, "deadline_evidence_id": evidence_id, "message": message,
        })
        itinerary.unconfirmed.append(message)
        itinerary.transport = [leg for leg in itinerary.transport if not (
            _matches(leg, row) and leg.source.kind == "inference" and not leg.source.evidence_id
            and leg.source.note == _PLACEHOLDER_NOTE
        )]


def disclosed_manual_transfers(raw: dict[str, Any]) -> list[dict]:
    """Match system disclosures to current local requirements, never just a label."""
    notes = [note for note in raw.get("advisories") or [] if isinstance(note, dict)
             and note.get("code") == MANUAL_TRANSFER_CODE and note.get("managed_by") == MANUAL_TRANSFER_OWNER
             and isinstance(note.get("leg_id"), str)]
    if not notes:
        return []
    try:
        itinerary = Itinerary.model_validate(raw)
    except (TypeError, ValueError):
        return []
    rows = {row.id: row for row in required_transport(itinerary)}
    edges, _ = ordered_route_edges(itinerary)
    prior_lodging_keys = {
        (d_idx, prior_place.name, first_sight.name)
        for d_idx, prior_place, first_sight in prior_lodging_departure_edges(itinerary)
    }
    disclosed = []
    for note in notes:
        row = rows.get(note.get("leg_id"))
        if (not row or row.kind == "intercity" or not _calendar_date(row.date)
                or row.status not in {"pending", "failed", "deferred"}
                or note.get("kind") != row.kind or note.get("status") != "pending"
                or note.get("day_index") != row.day_index or note.get("date") != row.date
                or note.get("from_name") != row.from_name or note.get("to_name") != row.to_name
                or not note.get("recommended_mode") or not note.get("message")
                or note.get("message") not in itinerary.unconfirmed or note.get("message") != row.reason
                or note.get("departure_window") is not None or row.departure_window is not None
                or note.get("arrival_deadline") != row.arrival_deadline):
            continue
        matching_edges = [edge for edge in edges if edge.day_index == row.day_index
                          and edge.origin.name == row.from_name and edge.destination.name == row.to_name]
        is_prior_lodging_edge = (row.day_index, row.from_name, row.to_name) in prior_lodging_keys
        if row.kind == "local" and not is_prior_lodging_edge and (
            len(matching_edges) != 1 or matching_edges[0].pending_reason
        ):
            continue
        if any(_is_intercity_mode(leg.mode) or leg.source.kind == "tool" or leg.source.evidence_id
               or any(step.source.kind == "tool" or step.source.evidence_id
                      for step in [*leg.route_steps, *leg.alternatives])
               for leg in itinerary.transport if _matches(leg, row)):
            continue
        disclosed.append(note)
    return disclosed
