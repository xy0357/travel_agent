"""Planning limits can be delivered when their actual values and gaps are visible."""

import math
from typing import Any


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def budget_overage_disclosed(itinerary: dict) -> bool:
    estimate = itinerary.get("budget_estimate") or {}
    if not isinstance(estimate, dict):
        return False
    total = _number(estimate.get("total_cny"))
    limit = _number((itinerary.get("request_summary") or {}).get("budget_cny"))
    if total is None or limit is None or total <= limit:
        return False
    lines = estimate.get("breakdown") or []
    amounts = [_number(line.get("amount_cny")) for line in lines if isinstance(line, dict)
               and line.get("amount_cny") is not None]
    if (not lines or any(not isinstance(line, dict) for line in lines) or any(n is None or n < 0 for n in amounts)
            or not math.isclose(sum(amounts), total, abs_tol=0.01, rel_tol=0)):
        return False
    advisories = [row for row in itinerary.get("advisories") or [] if isinstance(row, dict)]
    if not any(row.get("code") == "budget_exceeded" and row.get("actual") == total
               and row.get("expected") == limit and row.get("excess") == round(total - limit, 2)
               and row.get("message") for row in advisories):
        return False
    return all(any(row.get("code") == "budget_line_provenance"
                   and (row.get("line_id") == line["id"] if line.get("id") else not row.get("line_id"))
                   and row.get("item") == line.get("item") and row.get("amount_cny") == line.get("amount_cny")
                   and row.get("status") in {"verified", "planning_estimate", "user_provided", "unknown"}
                   and (row.get("calculation") or row.get("message")) for row in advisories) for line in lines)


def walking_limit_disclosed(itinerary: dict) -> bool:
    ledger = itinerary.get("walking_coverage") or []
    notes = [str(note) for note in itinerary.get("unconfirmed") or []]
    if not ledger:
        return False
    for row in ledger:
        if not isinstance(row, dict) or not row.get("date"):
            return False
        known, limit = _number(row.get("known_distance_m")), _number(row.get("limit_m"))
        if known is None or limit is None or known < 0 or limit < 0:
            return False
        if known > limit and not any(
            note.startswith(f"步行上限已超出：{row['date']}")
            and f"{known / 1000:g}公里" in note and f"{limit / 1000:g}公里" in note for note in notes
        ):
            return False
        if row.get("missing_segment_ids") and not any(
            note.startswith(f"步行上限待核验：{row['date']}")
            and f"{known / 1000:g}公里" in note and f"{limit / 1000:g}公里" in note and "缺少：" in note
            for note in notes
        ):
            return False
    return True


def is_disclosed_issue(issue: str, itinerary: dict) -> bool:
    if issue.startswith("route_coverage:"):
        from agent.itinerary.manual_transfers import disclosed_manual_transfers

        return any(issue == f"route_coverage: 第{note['day_index'] + 1}天缺少已核验路线 {note['from_name']}→{note['to_name']}"
                   for note in disclosed_manual_transfers(itinerary))
    if issue.startswith("budget_exceeded:"):
        return budget_overage_disclosed(itinerary)
    code, _, detail = issue.partition(":")
    return (code in {"constraint_exceeded", "constraint_unverified"}
            and detail.strip().split(":", 1)[0] == "walking_limit" and walking_limit_disclosed(itinerary))
