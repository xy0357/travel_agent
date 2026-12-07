"""Bounded selection among actual route candidates for a daily walking limit."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RouteChoices:
    evidence_id: str
    day_index: int
    mode: str
    routes: list[dict[str, Any]]
    max_duration_s: float | None = None


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _options(group: RouteChoices, *, require_fare: bool) -> list[tuple[int, float, float, float | None]]:
    candidates = []
    for index, route in enumerate(group.routes):
        if not isinstance(route, dict):
            continue
        walk = _number(route.get("walking_distance_m") if group.mode == "transit" else route.get("distance_m"))
        duration = _number(route.get("duration_s"))
        fare = 0.0 if group.mode == "walking" else _number(route.get("fare_cny"))
        if walk is None or duration is None or require_fare and fare is None:
            continue
        if group.max_duration_s is not None and duration > group.max_duration_s:
            continue
        candidates.append((index, walk, duration, fare))
    # Unknown fares remain unknown; they cannot dominate a known-price option.
    frontier = []
    for candidate in candidates:
        _, walk, duration, fare = candidate
        if any(
            other is not candidate
            and other[1] <= walk and other[2] <= duration
            and other[3] is not None and (fare is None or other[3] <= fare)
            and (other[1] < walk or other[2] < duration or fare is None or other[3] < fare)
            for other in candidates
        ):
            continue
        frontier.append(candidate)
    if len(frontier) <= 3:
        return frontier
    # Retain the best walking, duration and known price extremes deterministically.
    chosen = []
    for key in (
        lambda row: (row[1], row[2], row[0]),
        lambda row: (row[2], row[1], row[0]),
        lambda row: (row[3] is None, row[3] if row[3] is not None else math.inf, row[0]),
    ):
        candidate = min(frontier, key=key)
        if candidate not in chosen:
            chosen.append(candidate)
    return chosen


def select_daily_routes(
    groups: list[RouteChoices],
    *,
    limit_m: float,
    known_by_day: dict[int, float],
    max_fare_per_person: float | None = None,
) -> dict[str, int] | None:
    """Select route indexes, preserving unknown daily segments as unknown.

    The result only optimizes measured transfers; it never marks the whole day
    verified. The caller must rebuild the walking ledger and validate the plan.
    """
    if (
        not groups or _number(limit_m) is None
        or len({g.evidence_id for g in groups}) != len(groups)
        or any(_number(value) is None for value in known_by_day.values())
    ):
        return None
    if max_fare_per_person is not None and _number(max_fare_per_person) is None:
        return None
    # (known metres by day, summed known fare, has unknown fare, selections)
    states: list[tuple[dict[int, float], float, bool, dict[str, int]]] = [(dict(known_by_day), 0.0, False, {})]
    for group in groups:
        if group.mode not in {"transit", "walking"}:
            return None
        options = _options(group, require_fare=max_fare_per_person is not None)
        expanded = []
        for day_totals, total_fare, unknown_fare, selections in states:
            for index, walk, _duration, fare in options:
                total = day_totals.get(group.day_index, 0) + walk
                if total > limit_m:
                    continue
                next_fare = total_fare + (fare if fare is not None else 0)
                if max_fare_per_person is not None and next_fare > max_fare_per_person:
                    continue
                expanded.append((
                    {**day_totals, group.day_index: total}, next_fare,
                    unknown_fare or fare is None, {**selections, group.evidence_id: index},
                ))
        if not expanded:
            return None
        expanded.sort(key=lambda state: (
            sum(state[0].values()), state[2], state[1], tuple(state[3].values()),
        ))
        states = expanded[:20]
    return states[0][3]
