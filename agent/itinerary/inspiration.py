"""Build user-facing inspiration links from identity-bound RedNote evidence."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any
from urllib.parse import urlsplit

from agent.integrations.content import note_identity_from_url, search_card_items

_SEARCH_TOOL = "rednote__search_notes"
_DETAIL_TOOL = "rednote__get_note_content"
_LABEL = "攻略灵感，仅供参考"


def _canonical_note_url(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    if note_identity_from_url(value) is None:
        return None
    try:
        parsed = urlsplit(value.strip())
        host = (parsed.hostname or "").casefold()
    except ValueError:
        return None
    path = parsed.path.rstrip("/") or "/"
    if path == "/":
        return None
    return f"https://{host}{path}"


def _note_id(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    result = value.strip()
    if not result or len(result) > 256 or any(ord(char) < 32 for char in result):
        return None
    if re.fullmatch(r"[0-9a-f]{24}", result, re.IGNORECASE):
        return result.lower()
    return result


def _identity_conflicts(identity: str | None, note_id: str | None) -> bool:
    return bool(identity and identity.startswith("note:") and note_id and identity != f"note:{note_id}")


def _decode_arguments(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError, RecursionError):
            return None
        return decoded if isinstance(decoded, dict) else None
    return None


def _decode_envelope(message: dict[str, Any]) -> dict[str, Any] | None:
    value = message.get("content")
    if isinstance(value, dict):
        envelope = value
    elif isinstance(value, str):
        try:
            envelope = json.loads(value)
        except (TypeError, ValueError, RecursionError):
            return None
    else:
        return None
    return envelope if isinstance(envelope, dict) else None


def _unique_successful_result(
    call_id: str,
    expected_tool: str,
    calls_by_id: dict[str, list[tuple[str, dict[str, Any] | None]]],
    results_by_id: dict[str, list[dict[str, Any]]],
) -> dict[str, Any] | None:
    calls = calls_by_id.get(call_id, [])
    results = results_by_id.get(call_id, [])
    if len(calls) != 1 or calls[0][0] != expected_tool or len(results) != 1:
        return None
    envelope = _decode_envelope(results[0])
    if (
        not envelope
        or envelope.get("ok") is not True
        or envelope.get("tool") != expected_tool
    ):
        return None
    return envelope


def _card_records(
    calls_by_id: dict[str, list[tuple[str, dict[str, Any] | None]]],
    results_by_id: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: dict[tuple[str, str | None], str] = {}
    for call_id, calls in calls_by_id.items():
        if len(calls) != 1 or calls[0][0] not in {_SEARCH_TOOL, "data__diandian_ask"}:
            continue
        source_tool = calls[0][0]
        envelope = _unique_successful_result(
            call_id, source_tool, calls_by_id, results_by_id
        )
        if envelope is None:
            continue
        data = envelope.get("data")
        cards = data.get("sources", []) if source_tool == "data__diandian_ask" and isinstance(data, dict) else search_card_items(data)
        for card in cards:
            if not isinstance(card, dict):
                continue
            if card.get("identity_rejected") is True:
                continue
            if source_tool == "data__diandian_ask" and card.get("source_access") != "signed":
                continue
            url = _canonical_note_url(card.get("url") or card.get("link"))
            identity = note_identity_from_url(url)
            if not url or not identity:
                continue
            note_id = _note_id(card.get("note_id"))
            if _identity_conflicts(identity, note_id):
                continue
            key = (identity, note_id)
            if key in seen and seen[key] != call_id:
                continue
            seen.setdefault(key, call_id)
            records.append(
                {
                    "note_id": note_id,
                    "note_identity": identity,
                    "url": url,
                    "title": card.get("title") or card.get("name"),
                }
            )
    return records


def collect_bound_inspiration_refs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return references only for unique successful search/detail identity chains.

    The body is inspected only to establish that a real response exists. It is
    never copied into the reference or returned to the UI.
    """
    calls_by_id: dict[str, list[tuple[str, dict[str, Any] | None]]] = defaultdict(list)
    results_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    detail_calls: list[tuple[str, dict[str, Any] | None]] = []

    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "assistant":
            tool_calls = message.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                call_id = tool_call.get("id")
                function = tool_call.get("function")
                if not isinstance(call_id, str) or not call_id:
                    continue
                if not isinstance(function, dict):
                    calls_by_id[call_id].append(("", None))
                    continue
                name = function.get("name") if isinstance(function.get("name"), str) else ""
                arguments = _decode_arguments(function.get("arguments"))
                calls_by_id[call_id].append((name, arguments))
                if name == _DETAIL_TOOL:
                    detail_calls.append((call_id, arguments))
        elif message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str) and call_id:
                results_by_id[call_id].append(message)

    cards = _card_records(calls_by_id, results_by_id)
    references: list[dict[str, Any]] = []
    seen: set[str] = set()

    for call_id, arguments in detail_calls:
        if arguments is None:
            continue
        envelope = _unique_successful_result(
            call_id, _DETAIL_TOOL, calls_by_id, results_by_id
        )
        if envelope is None:
            continue
        data = envelope.get("data")
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except (TypeError, ValueError, RecursionError):
                continue
        if not isinstance(data, dict):
            continue
        if data.get("identity_rejected") is True:
            continue
        meta = envelope.get("meta")
        body_available = isinstance(meta, dict) and meta.get("body_available") is True
        body = data.get("content")
        # 脱敏后的详情不再保留正文，以已验证的 body_available 标记判断。
        if not body_available and not (isinstance(body, str) and body.strip()):
            continue
        if isinstance(meta, dict) and meta.get("body_available") is False:
            continue

        request_url = _canonical_note_url(arguments.get("url"))
        request_identity = note_identity_from_url(request_url)
        if arguments.get("redacted") is True:
            candidate_identity = arguments.get("note_identity")
            if isinstance(candidate_identity, str) and re.fullmatch(
                r"(?:note:[0-9a-f]{24}|url-sha256:[0-9a-f]{64})", candidate_identity
            ):
                if request_identity and request_identity != candidate_identity:
                    continue
                request_identity = candidate_identity
            elif candidate_identity is not None:
                continue
        request_note_id = _note_id(arguments.get("note_id"))
        if _identity_conflicts(request_identity, request_note_id):
            continue
        matches = []
        for card in cards:
            if request_identity and card["note_identity"] != request_identity:
                continue
            if request_note_id and card["note_id"] and request_note_id != card["note_id"]:
                continue
            if not (
                request_identity and card["note_identity"] == request_identity
                or request_note_id and request_note_id == card["note_id"]
            ):
                continue
            matches.append(card)
        if len(matches) != 1:
            continue
        card = matches[0]

        response_url = _canonical_note_url(data.get("url"))
        response_identity = note_identity_from_url(response_url)
        response_note_id = _note_id(data.get("note_id"))
        if _identity_conflicts(response_identity or card["note_identity"], response_note_id):
            continue
        if request_note_id and response_note_id and request_note_id != response_note_id:
            continue
        if card["note_id"] and response_note_id and card["note_id"] != response_note_id:
            continue
        if response_identity and response_identity != card["note_identity"]:
            continue
        if request_identity and response_identity and request_identity != response_identity:
            continue

        id_matches = bool(
            response_note_id
            and (
                response_note_id in {card["note_id"], request_note_id}
                or card["note_identity"] == f"note:{response_note_id}"
            )
        )
        url_matches = bool(
            response_identity
            and response_identity == card["note_identity"]
            and (not request_identity or request_identity == response_identity)
        )
        response_has_identity = bool(response_identity or response_note_id)
        if response_has_identity and not (id_matches or url_matches):
            continue

        semantic_id = (
            card["note_identity"].removeprefix("note:")
            if card["note_identity"].startswith("note:") else None
        )
        note_id = card["note_id"] or response_note_id or semantic_id
        identity = f"note:{note_id}" if note_id else card["note_identity"]
        if identity in seen:
            continue
        seen.add(identity)
        title = card["title"]
        if not isinstance(title, str) or not title.strip():
            title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            title = "攻略笔记"
        references.append(
            {
                "identity": identity,
                "note_id": note_id,
                "note_identity": card["note_identity"],
                "evidence_id": call_id,
                "title": title.strip()[:200],
                "url": card["url"],
                "label": _LABEL,
            }
        )
    return references
