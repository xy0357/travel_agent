"""Conservative ordering of verified railway candidates for a repair."""

from __future__ import annotations

import re
from typing import Any

from agent.planning.messages import (
    LEGACY_INTERNAL_PREFIXES as _REPAIR_PREFIXES,  # noqa: F401
)
from agent.planning.messages import is_user_request

_SEATS = ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
_SEAT_ORDER = ("二等座", "硬座", "一等座", "硬卧", "软卧", "商务座")


def rail_seats_available(availability: Any, travelers: Any = None) -> bool:
    """Reject unreported availability and numeric counts below the party size."""
    if isinstance(availability, str):
        value = availability.strip()
        if value == "有":
            return True
        if not re.fullmatch(r"[1-9][0-9]*", value):
            return False
        count = int(value)
    elif type(availability) is int and availability > 0:
        count = availability
    else:
        return False
    return not (type(travelers) is int and travelers > 0 and count < travelers)


def ordered_rail_candidates(
    candidates: list[dict[str, Any]], messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Order available options without inventing or overriding user requirements.

    Candidate evidence and availability must already have been checked by the
    caller. Requests with explicit train/time constraints remain for the normal
    repair flow until those constraints can be parsed unambiguously.
    """
    text = "\n".join(
        message["content"]
        for message in messages
        if is_user_request(message)
        and isinstance(message.get("content"), str)
    )
    if not text or re.search(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", text, re.IGNORECASE):
        return []
    if re.search(r"\d{1,2}\s*[:：]\s*\d{2}|\d{1,2}\s*[点时]|早上|上午|下午|傍晚|晚上|夜间|早于|晚于", text):
        return []
    if re.search(r"(?:不|不要|不坐|不乘|不接受|拒绝|避免)\s*(?:乘坐|使用)?\s*(?:商务座|一等座|二等座|软卧|硬卧|硬座|无座)", text):
        return []
    requested = {seat for seat in _SEATS if seat in text}
    if len(requested) > 1:
        return []
    seat_order = tuple(requested) if requested else _SEAT_ORDER
    options = [
        option for option in candidates
        if option.get("seat") in seat_order
        and isinstance(option.get("departure_time"), str)
        and isinstance(option.get("train_code"), str)
    ]
    return sorted(options, key=lambda option: (
        seat_order.index(option["seat"]),
        option["departure_time"],
        option["train_code"],
        str(option.get("evidence_id") or ""),
    ))
