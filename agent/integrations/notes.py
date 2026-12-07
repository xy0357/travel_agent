"""Rank RedNote search cards and extract source-backed planning hints."""

from __future__ import annotations

import asyncio
import re
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import urlsplit

from agent.integrations.content import (
    _stable_item_id,
    decode_search_data,
    note_identity_from_url,
    search_card_items,
)

_DATE_KEYS = ("published_at", "publish_date", "publishTime", "create_time", "date")
_URL_KEYS = ("url", "link", "note_url", "noteUrl")
_TITLE_KEYS = ("title", "name")
_TEXT_KEYS = ("content", "text", "body", "desc", "description", "markdown")
DetailUnavailableReason = Literal["tags_only", "media_only", "empty_body", "identity_mismatch", "identity_missing", "source_error"]


def _matches_search_intent(requested: str, combined: str) -> bool:
    alternatives = {
        "风景": ("风景", "风光", "景色"), "风光": ("风景", "风光", "景色"),
        "景色": ("风景", "风光", "景色"), "美食": ("美食", "小吃"),
        "特色": ("特色", "当地特色", "玩法"),
    }
    if any(term and term in combined for term in alternatives.get(requested, (requested,))):
        return True
    duration = re.search(r"([一二两三四五六七八九十\d]{1,3})(?:天|日)", requested)
    if not duration:
        return False
    number = duration.group(1)
    variants = {"一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5",
                "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}
    equivalent = variants.get(number, number)
    values = {number, equivalent, *(word for word, digit in variants.items() if digit == equivalent)}
    return any(re.search(rf"(?<![一二两三四五六七八九十\d]){re.escape(value)}(?:天|日)", combined) for value in values)
_FIELDS: dict[str, tuple[str, ...]] = {
    "reservation": (r"预约", r"预订", r"提前.{0,6}(?:买|约|订)", r"限流", r"实名"),
    "closure_day": (r"周[一二三四五六日天].{0,5}(?:闭馆|闭园|休馆|休息)", r"(?:闭馆|闭园|休馆|休息).{0,5}周[一二三四五六日天]", r"每周.{0,4}(?:闭馆|闭园|休馆)"),
    "visit_duration": (r"(?:建议|大概|至少|需要|逛|游玩|游览).{0,8}\d+(?:\.\d+)?\s*(?:小时|h|天)", r"\d+(?:\.\d+)?\s*(?:小时|h|天).{0,5}(?:逛|游玩|游览|够)"),
    "pitfalls": (r"避坑", r"注意", r"不要", r"别在", r"排队", r"末班", r"绕路", r"坑"),
}


def _items(data: Any) -> list[dict[str, Any]]:
    return search_card_items(data)


async def resolve_search_cards(envelope: dict[str, Any], *, destination: str) -> tuple[Any, str]:
    """Read a bounded card view from this result's controlled artifact if needed."""
    data = envelope.get("data")
    if _items(data):
        return data, "inline"
    metadata = envelope.get("meta") or {}
    reference = metadata.get("ref")
    if metadata.get("truncated") != "externalized" or not isinstance(reference, str):
        return data, "no_cards"
    from agent.tools_local.planning import read_artifact

    try:
        query = {"query": destination} if destination else {"offset": 0}
        result = await asyncio.wait_for(read_artifact(reference, max_chars=50_000, **query), timeout=1)
        if not result.get("items") and destination:
            result = await asyncio.wait_for(read_artifact(reference, max_chars=50_000, offset=0), timeout=1)
        return result.get("items") or data, "artifact" if result.get("items") else "no_cards"
    except (OSError, ValueError, TypeError, TimeoutError):
        return data, "artifact_unavailable"


def _first(item: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = item.get(key)
        if isinstance(value, (str, int)) and str(value).strip():
            return str(value).strip()
    return None


def _published_at(item: dict[str, Any]) -> str | None:
    raw = _first(item, _DATE_KEYS)
    if not raw:
        return None
    if raw.isdigit():
        try:
            seconds = float(raw)
            if seconds > 10_000_000_000:
                seconds /= 1000
            return datetime.fromtimestamp(seconds, UTC).isoformat()
        except (OverflowError, OSError, ValueError):
            return None
    try:
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).isoformat()
    except ValueError:
        return None


def _age_days(published: str | None, now: datetime) -> int | None:
    if not published:
        return None
    try:
        stamp = datetime.fromisoformat(published)
    except ValueError:
        return None
    return max(0, (now.astimezone(UTC) - stamp.astimezone(UTC)).days)


def select_detail_cards(
    data: Any, *, destination: str = "", limit: int = 2,
    now: datetime | None = None,
    intent: str = "", preferred_note_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Return a small, deduplicated and relevance-ranked list of URL cards."""
    now = now or datetime.now(UTC)
    destination_terms = {term.casefold() for term in re.findall(r"[\w\u4e00-\u9fff]{2,}", destination)}
    chosen: list[tuple[float, dict[str, Any]]] = []
    requested = intent.removeprefix(destination).strip().casefold() if destination else intent.strip().casefold()
    seen: set[str] = set()
    for ordinal, item in enumerate(_items(data)):
        url = _first(item, _URL_KEYS)
        try:
            parsed_url = urlsplit(url) if url else None
            host = parsed_url.hostname.casefold() if parsed_url and parsed_url.hostname else ""
        except ValueError:
            continue
        identity = note_identity_from_url(url)
        if (
            not url
            or not any(host == domain or host.endswith("." + domain) for domain in ("xiaohongshu.com", "xhslink.com"))
            or parsed_url.scheme != "https"
            or parsed_url.username or parsed_url.password
            or not identity or identity in seen
        ):
            continue
        seen.add(identity)
        title = _first(item, _TITLE_KEYS) or ""
        snippet = _first(item, ("snippet", "summary", "description")) or ""
        combined = f"{title} {snippet}".casefold()
        score = 0.0
        if destination_terms:
            score += 2.0 * sum(term in combined for term in destination_terms)
        if requested and _matches_search_intent(requested, combined):
            score += 2.0
        path_id = parsed_url.path.rstrip("/").rsplit("/", 1)[-1].casefold()
        declared_id = (_first(item, ("note_id", "id")) or "").casefold()
        reference_match = bool(preferred_note_ids and re.fullmatch(r"[0-9a-f]{24}", path_id)
                               and path_id in preferred_note_ids and (not declared_id or declared_id == path_id))
        if reference_match:
            score += 4.0
        score += min(len(snippet), 240) / 240
        published = _published_at(item)
        age = _age_days(published, now)
        # Freshness is a tie-breaker; scenic and experiential notes remain usable.
        if age is not None and age > 365:
            score -= 1.5
        score += float(item.get("likes") or item.get("liked_count") or 0) ** 0.5 / 100 if str(item.get("likes") or item.get("liked_count") or "").isdigit() else 0
        local_item_id = item.get("item_id")
        if not isinstance(local_item_id, str) or not local_item_id.strip():
            local_item_id = _stable_item_id(item, ordinal)
        chosen.append((score, {
            "item_id": local_item_id,
            "note_id": _first(item, ("note_id", "id")),
            "note_identity": note_identity_from_url(url),
            "url": url,
            "title": title,
            "snippet": snippet,
            "published_at": published,
            "age_days": age,
            "reference_match": reference_match,
        }))
    chosen.sort(key=lambda pair: pair[0], reverse=True)
    return [record for _, record in chosen[: max(0, min(limit, 6))]]


def _body(value: Any) -> str:
    if isinstance(value, str):
        decoded = decode_search_data(value)
        if not isinstance(decoded, str):
            return _body(decoded)
        return value
    if isinstance(value, dict):
        for key in _TEXT_KEYS:
            if isinstance(value.get(key), str):
                return value[key]
        content = value.get("content")
        if isinstance(content, list):
            return "\n".join(_body(child) for child in content)
    if isinstance(value, list):
        return "\n".join(_body(child) for child in value)
    return ""


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[。！？!?\n])", text) if part.strip()]


def _unknown_fields(age: int | None) -> dict[str, Any]:
    freshness = "unknown"
    if age is not None:
        freshness = "older_than_365_days" if age > 365 else "within_365_days"
    return {
        field: {
            "value": None,
            "evidence_snippet": None,
            "confidence": "none",
            "freshness": (
                "stale_for_operational_rule"
                if field in {"reservation", "closure_day"} and age is not None and age > 180
                else freshness
            ),
            "requires_official_verification": field in {"reservation", "closure_day"},
        }
        for field in _FIELDS
    }


def _detail_identity_values(value: Any) -> tuple[set[str], set[str]]:
    """Read identity metadata only; never infer identity from body prose."""
    decoded = decode_search_data(value)
    pending = [decoded]
    seen: set[int] = set()
    note_ids: set[str] = set()
    note_identities: set[str] = set()
    while pending:
        current = pending.pop()
        if not isinstance(current, dict) or id(current) in seen:
            continue
        seen.add(id(current))
        for key in ("note_id", "noteId", "id"):
            candidate = current.get(key)
            if isinstance(candidate, (str, int)) and not isinstance(candidate, bool):
                normalized = str(candidate).strip()
                if normalized:
                    note_ids.add(normalized)
        for key in _URL_KEYS:
            identity = note_identity_from_url(current.get(key))
            if identity:
                note_identities.add(identity)
        for key in ("data", "result", "note", "item", "note_detail", "noteDetail"):
            child = current.get(key)
            if isinstance(child, dict):
                pending.append(child)
    return note_ids, note_identities


def _detail_identity_status(body: Any, card: dict[str, Any]) -> tuple[str, str | None, str | None]:
    detail_ids, detail_urls = _detail_identity_values(body)
    card_id = _first(card, ("note_id", "id"))
    card_url_identity = note_identity_from_url(card.get("url"))
    detail_id = next(iter(detail_ids)) if len(detail_ids) == 1 else None
    detail_url_identity = next(iter(detail_urls)) if len(detail_urls) == 1 else None

    if len(detail_ids) > 1 or len(detail_urls) > 1:
        return "mismatch", detail_id, detail_url_identity
    if card_id and detail_id and card_id != detail_id:
        return "mismatch", detail_id, detail_url_identity
    if card_url_identity and detail_url_identity and card_url_identity != detail_url_identity:
        return "mismatch", detail_id, detail_url_identity
    if card_id and detail_id:
        return "matched", detail_id, detail_url_identity
    if card_url_identity and detail_url_identity:
        return "matched", detail_id, detail_url_identity
    return "missing", detail_id, detail_url_identity


def extract_source_fields(
    body: Any, *, card: dict[str, Any], fetched_at: datetime | None = None,
) -> dict[str, Any]:
    """Extract only literal source sentences; unknown facts remain null."""
    text = _body(body)
    tags_only = bool(re.fullmatch(r"(?:\s*#[^\s#]+)+\s*", text.strip()))
    if tags_only:
        text = ""
    sentences = _sentences(text)
    identity_status, response_note_id, response_note_identity = _detail_identity_status(body, card)
    body_available = bool(text.strip())
    evidence_bound = body_available and identity_status == "matched"
    unavailable_reason: DetailUnavailableReason | None = None
    if not body_available:
        decoded = decode_search_data(body)
        metadata = decoded if isinstance(decoded, dict) else {}
        if tags_only or metadata.get("tags"):
            unavailable_reason = "tags_only"
        elif metadata.get("imgs") or metadata.get("images") or metadata.get("videos"):
            unavailable_reason = "media_only"
        else:
            unavailable_reason = "empty_body"
    elif not evidence_bound:
        unavailable_reason = "identity_mismatch" if identity_status == "mismatch" else "identity_missing"
    published = card.get("published_at")
    age = card.get("age_days")
    result: dict[str, Any] = {
        "note_id": _first(card, ("note_id", "id")),
        "item_id": card.get("item_id"),
        "note_identity": note_identity_from_url(card.get("url")),
        "response_note_id": response_note_id,
        "response_note_identity": response_note_identity,
        "identity_status": identity_status,
        "evidence_bound": evidence_bound,
        "unavailable_reason": unavailable_reason,
        "body_available": body_available,
        "url": card.get("url"),
        "title": card.get("title"), "published_at": published,
        "publish_date_status": "known" if published else "unknown",
        "fetched_at": (fetched_at or datetime.now(UTC)).astimezone(UTC).isoformat(),
        "source_status": "body_available" if body_available else "body_unavailable",
        "fields": _unknown_fields(age),
    }
    if not evidence_bound:
        return result
    for field, patterns in _FIELDS.items():
        match = next((
            sentence for sentence in sentences
            if any(re.search(pattern, sentence, re.IGNORECASE) for pattern in patterns)
            and not (field == "visit_duration" and re.search(r"提前|预约|预订|购票", sentence))
        ), None)
        freshness = "unknown"
        if age is not None:
            freshness = "older_than_365_days" if age > 365 else "within_365_days"
            if field in {"reservation", "closure_day"} and age > 180:
                freshness = "stale_for_operational_rule"
        result["fields"][field] = {
            "value": match if match else None,
            "evidence_snippet": match if match else None,
            "confidence": "literal_match" if match else "none",
            "freshness": freshness,
            "requires_official_verification": field in {"reservation", "closure_day"},
        }
    return result


def build_note_evidence(data: Any, *, destination: str, now: datetime | None = None) -> dict[str, Any]:
    """Expose cleaned search-card metadata while stating whether deep read exists."""
    fetched_at = (now or datetime.now(UTC)).astimezone(UTC).isoformat()
    cards = select_detail_cards(data, destination=destination, limit=3, now=now)
    records = []
    for card in cards:
        records.append({
            **card,
            "fetched_at": fetched_at,
            "published_at_status": "known" if card["published_at"] else "unknown",
            "freshness": "older_than_365_days" if card["age_days"] is not None and card["age_days"] > 365 else "current_or_unknown",
            "source_status": "search_card_only",
            "fields": _unknown_fields(card["age_days"]),
            "detail_status": "not_read",
        })
    return {"detail_capability": "unavailable" if records else "search_cards_only", "notes": records}

