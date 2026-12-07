"""Source-preserving RedNote evidence restoration and persisted-data redaction."""

import hashlib
import json
import re
import sqlite3
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit


def _message_envelope(message: dict) -> dict | None:
    try:
        envelope = json.loads(message.get("content") or "")
    except (TypeError, json.JSONDecodeError):
        return None
    return envelope if isinstance(envelope, dict) else None


def _call_id(event: dict) -> str | None:
    value = event.get("call_id") or event.get("id") or event.get("tool_call_id")
    return value if isinstance(value, str) and value else None


def _event_arguments(event: dict) -> dict | None:
    value = event.get("raw_arguments")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _rednote_scoring_cards(value: object) -> list[dict]:
    """Use the actual returned cards, not a newly ranked and truncated subset."""
    from agent.integrations.content import note_identity_from_url, search_card_items

    cards = []
    for item in search_card_items(value):
        if not isinstance(item, dict) or item.get("identity_rejected") is True:
            continue
        url = next((item.get(key) for key in ("url", "link", "note_url", "noteUrl") if item.get(key)), None)
        identity = note_identity_from_url(url)
        note_id = _optional_note_id(item.get("note_id") or item.get("id"))
        if not identity or identity.startswith("note:") and note_id and identity != f"note:{note_id.lower()}":
            continue
        cards.append({**item, "url": url, "note_id": note_id})
    counts = Counter(note_identity_from_url(card["url"]) for card in cards)
    return [card for card in cards if counts[note_identity_from_url(card["url"])] == 1]


_REDNOTE_TOOLS = frozenset({
    "rednote__search_notes",
    "rednote__get_note_content",
})


_REDNOTE_URL_PATTERN = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)


_REDNOTE_BODY_FIELDS = frozenset({"content", "text", "body", "desc", "description", "markdown"})


_REDNOTE_SNIPPET_FIELDS = frozenset({"snippet", "summary", "description"})


def _rednote_identity_hash(value: object) -> str | None:
    from agent.integrations.content import note_identity_from_url

    return note_identity_from_url(value)


def _reference_url_matches_identity(value: object, identity: object) -> bool:
    """Accept a legacy URL hash only when the retained URL proves it exactly."""
    from agent.integrations.content import note_identity_from_url

    current = note_identity_from_url(value)
    if not current or not isinstance(value, str) or not isinstance(identity, str):
        return False
    if current == identity:
        return True
    if re.fullmatch(r"url-sha256:[0-9a-f]{64}", identity) is None:
        return False
    parsed = urlsplit(value.strip())
    canonical = f"https://{(parsed.hostname or '').casefold()}{parsed.path.rstrip('/') or '/'}"
    return identity == "url-sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _detail_argument_identity(arguments: object) -> str | None:
    if not isinstance(arguments, dict):
        return None
    raw_url = arguments.get("url")
    identity = _rednote_identity_hash(raw_url)
    candidate = arguments.get("note_identity")
    if raw_url:
        if arguments.get("redacted") is True and candidate is not None and candidate != identity:
            return None
        return identity
    if arguments.get("redacted") is True and isinstance(candidate, str) and re.fullmatch(
        r"(?:note:[0-9a-f]{24}|url-sha256:[0-9a-f]{64})", candidate
    ):
        return candidate
    return None


def _public_rednote_url(value: object) -> str | None:
    """Keep only a trusted note link without credentials, query, or fragment."""
    from agent.integrations.content import note_identity_from_url

    if not isinstance(value, str) or not note_identity_from_url(value):
        return None
    parsed = urlsplit(value.strip())
    host = (parsed.hostname or "").casefold()
    path = parsed.path.rstrip("/")
    allowed_note = re.fullmatch(r"/(?:explore|discovery/item)/[A-Za-z0-9_-]{1,128}", path)
    allowed_short = (host == "xhslink.com" or host.endswith(".xhslink.com")) and re.fullmatch(
        r"/[A-Za-z0-9_-]{1,128}", path
    )
    if not (allowed_note or allowed_short):
        return None
    return f"https://{host}{path}"


def _redacted_note_data(value: object, *, search: bool) -> dict[str, Any]:
    """Project only public identities; do not retain source text or metadata."""
    from agent.integrations.content import decode_search_data, search_card_items

    def project(item: dict) -> dict[str, Any]:
        result: dict[str, Any] = {}
        raw_url = item.get("url") or item.get("link")
        url = _public_rednote_url(raw_url)
        if url:
            result["url"] = url
        elif raw_url:
            result["identity_rejected"] = True
        note_id = item.get("note_id")
        if isinstance(note_id, str) and re.fullmatch(r"[0-9a-f]{24}", note_id, re.IGNORECASE):
            result["note_id"] = note_id.lower()
            if url:
                from agent.integrations.content import note_identity_from_url

                identity = note_identity_from_url(url)
                if identity and identity.startswith("note:") and identity != f"note:{result['note_id']}":
                    result["identity_rejected"] = True
        elif note_id:
            result["identity_rejected"] = True
        if item.get("identity_rejected") is True:
            result["identity_rejected"] = True
        return result

    if search:
        cards = []
        for item in search_card_items(value):
            card = project(item)
            if "url" in card:
                cards.append({**card, "snippet": "", "body": ""})
        return {"redacted": True, "cards": cards}
    decoded = decode_search_data(value)
    return {"redacted": True, **project(decoded)} if isinstance(decoded, dict) else {"redacted": True}


def _redact_url(value: str) -> str:
    from agent.integrations.content import note_identity_from_url

    identity = note_identity_from_url(value)
    try:
        parsed = urlsplit(value)
    except ValueError:
        parsed = None
    if identity:
        return identity
    if parsed and parsed.query:
        return f"url-sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()}"
    return value


def _scrub_persisted_string(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        suffix = ""
        while raw and raw[-1] in ".,;:!?)]}":
            suffix = raw[-1] + suffix
            raw = raw[:-1]
        return _redact_url(raw) + suffix

    return _REDNOTE_URL_PATTERN.sub(replace, value)


def _rednote_payload_stats(value: object) -> dict[str, object]:
    from agent.integrations.content import decode_search_data, note_identity_from_url

    decoded = decode_search_data(value)
    body_fields = 0
    body_chars = 0
    snippet_fields = 0
    snippet_chars = 0
    identities: set[str] = set()
    cards = 0

    def visit(node: object) -> None:
        nonlocal body_fields, body_chars, snippet_fields, snippet_chars, cards
        if isinstance(node, dict):
            if any(note_identity_from_url(node.get(key)) for key in ("url", "link", "note_url", "noteUrl")):
                cards += 1
            for key, child in node.items():
                if key in {"url", "link", "note_url", "noteUrl"}:
                    identity = note_identity_from_url(child)
                    if identity:
                        identities.add(identity)
                if isinstance(child, str) and child.strip():
                    if key in _REDNOTE_BODY_FIELDS:
                        body_fields += 1
                        body_chars += len(child)
                    if key in _REDNOTE_SNIPPET_FIELDS:
                        snippet_fields += 1
                        snippet_chars += len(child)
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(decoded)
    return {
        "body_fields_redacted": body_fields,
        "body_chars_redacted": body_chars,
        "snippet_fields_redacted": snippet_fields,
        "snippet_chars_redacted": snippet_chars,
        "card_count": cards,
        "note_identity_hashes": sorted(identities),
    }


def _rednote_body_texts(messages: list[dict] | None) -> list[str]:
    if not isinstance(messages, list):
        return []
    from agent.integrations.content import decode_search_data
    from agent.integrations.notes import _body

    bodies = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        envelope = _message_envelope(message)
        if not envelope or envelope.get("tool") != "rednote__get_note_content":
            continue
        data = decode_search_data(envelope.get("data"))
        body = _body(data)
        if body.strip():
            bodies.append(re.sub(r"\s+", " ", body).strip())
    return bodies


def _body_overlap(value: str, bodies: list[str]) -> bool:
    normalized = re.sub(r"\s+", " ", value).strip()
    if not normalized:
        return False
    for body in bodies:
        if len(body) < 80:
            if body and body in normalized:
                return True
            continue
        for start in range(0, len(body) - 79, 32):
            if body[start : start + 80] in normalized:
                return True
    return False


def _database_body_overlap(value: str, bodies: list[str]) -> bool:
    """Find a 32-character source excerpt in persisted database text."""
    normalized = re.sub(r"\s+", " ", value).strip()
    if not normalized:
        return False
    minimum_overlap = 32
    for body in bodies:
        normalized_body = re.sub(r"\s+", " ", body).strip()
        if not normalized_body:
            continue
        if len(normalized_body) < minimum_overlap:
            if normalized_body in normalized:
                return True
            continue
        if len(normalized) < minimum_overlap:
            continue
        shorter, longer = sorted((normalized_body, normalized), key=len)
        grams = {
            shorter[index : index + minimum_overlap]
            for index in range(len(shorter) - minimum_overlap + 1)
        }
        if any(
            longer[index : index + minimum_overlap] in grams
            for index in range(len(longer) - minimum_overlap + 1)
        ):
            return True
    return False


def _safe_implicit_body_identities(value: object) -> list[str]:
    """Retain only identities whose existing strategy record is internally bound."""
    from agent.integrations.content import decode_search_data, note_identity_from_url

    data = decode_search_data(value)
    if not isinstance(data, dict) or not isinstance(data.get("strategy_notes"), dict):
        return []
    evidence = data["strategy_notes"]
    records = evidence.get("notes")
    if (
        not isinstance(records, list) or not records
        or evidence.get("card_source") not in {"inline", "artifact"}
        or evidence.get("selected_count") != len(records)
        or evidence.get("attempted_count") != len(records)
        or evidence.get("body_success_count") != sum(
            isinstance(record, dict) and record.get("source_status") == "body_available" for record in records
        )
        or evidence.get("evidence_bound_count") != sum(
            isinstance(record, dict) and record.get("evidence_bound") is True for record in records
        )
    ):
        return []
    card_ids = {
        identity: _optional_note_id(card.get("note_id"))
        for card in _rednote_scoring_cards(data)
        if (identity := note_identity_from_url(card.get("url")))
    }
    record_ids = [note_identity_from_url(record.get("url")) if isinstance(record, dict) else None for record in records]
    if len(set(record_ids)) != len(record_ids):
        return []
    valid = []
    for record, identity in zip(records, record_ids, strict=True):
        if not isinstance(record, dict) or not identity or identity not in card_ids:
            continue
        note_id = _optional_note_id(record.get("note_id"))
        response_id = _optional_note_id(record.get("response_note_id"))
        response_identity = record.get("response_note_identity")
        if (
            record.get("note_identity") != identity or card_ids[identity] != note_id
            or record.get("body_available") is not True or record.get("source_status") != "body_available"
            or record.get("identity_status") != "matched" or record.get("evidence_bound") is not True
            or note_id and response_id and note_id != response_id
            or response_identity and response_identity != identity
            or not (note_id and response_id == note_id or response_identity == identity)
        ):
            continue
        valid.append(identity)
    return valid


def _sanitize_rednote_messages(messages: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """Keep public note identities and aggregate counts without source text."""
    safe = deepcopy(messages)
    bodies = _rednote_body_texts(messages)
    detail_identities: dict[str, str] = {}
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") != "rednote__get_note_content":
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = None
            identity = _detail_argument_identity(arguments)
            if identity and isinstance(call.get("id"), str):
                detail_identities[call["id"]] = identity

    counts = Counter()
    safe_data: dict[int, dict[str, Any]] = {}
    for index, message in enumerate(safe):
        role = message.get("role")
        if role == "assistant" and isinstance(message.get("content"), str) and _body_overlap(message["content"], bodies):
            message["content"] = "[assistant text redacted: source-body overlap]"
            counts["assistant_body_overlap_count"] += 1
        elif isinstance(message.get("content"), str):
            message["content"] = _scrub_persisted_string(message["content"])

        if role == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                name = function.get("name")
                if name not in _REDNOTE_TOOLS:
                    continue
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                if name == "rednote__get_note_content":
                    identity = _detail_argument_identity(arguments)
                    counts["url_arguments_hashed"] += int(bool(identity))
                    replacement = {"redacted": True, "note_identity": identity}
                else:
                    replacement = {"redacted": True, "query_fields_redacted": len(arguments) if isinstance(arguments, dict) else 0}
                function["arguments"] = json.dumps(replacement, ensure_ascii=False, separators=(",", ":"))
                counts["rednote_calls_redacted"] += 1

        if role != "tool":
            continue
        envelope = _message_envelope(messages[index])
        if not envelope or envelope.get("tool") not in _REDNOTE_TOOLS:
            continue
        name = envelope["tool"]
        original_data = envelope.get("data")
        safe_data[index] = _redacted_note_data(original_data, search=name == "rednote__search_notes")
        stats = _rednote_payload_stats(original_data)
        meta = envelope.get("meta") if isinstance(envelope.get("meta"), dict) else {}
        already_redacted = isinstance(original_data, dict) and original_data.get("redacted") is True and meta.get("redacted") is True
        if name == "rednote__search_notes":
            counts["raw_refs_removed"] += int(bool(meta.get("raw_ref")))
            counts["snippet_fields_redacted"] += int(stats["snippet_fields_redacted"])
            counts["snippet_chars_redacted"] += int(stats["snippet_chars_redacted"])
            counts["cards_redacted"] += int(stats["card_count"])
            counts["url_fields_hashed"] += len(stats["note_identity_hashes"])
            identities = stats["note_identity_hashes"]
            if already_redacted and not identities and isinstance(meta.get("note_identity_hashes"), list):
                identities = [identity for identity in meta["note_identity_hashes"] if isinstance(identity, str)
                              and re.fullmatch(r"(?:note:[0-9a-f]{24}|url-sha256:[0-9a-f]{64})", identity)]
            safe_meta = {
                "redacted": True,
                "card_count": int(stats["card_count"]),
                "snippet_fields_redacted": int(stats["snippet_fields_redacted"]),
                "snippet_chars_redacted": int(stats["snippet_chars_redacted"]),
                "external_reference_removed": bool(meta.get("raw_ref")),
                "note_identity_hashes": identities,
            }
            implicit_ids = _safe_implicit_body_identities(original_data)
            if already_redacted and not implicit_ids:
                implicit_ids = sorted(_redacted_identity_set(meta.get("implicit_body_identities")) or set())
            if implicit_ids:
                safe_meta["implicit_body_identities"] = implicit_ids
        else:
            from agent.integrations.notes import extract_source_fields

            counts["body_fields_redacted"] += int(stats["body_fields_redacted"])
            counts["body_chars_redacted"] += int(stats["body_chars_redacted"])
            call_id = message.get("tool_call_id")
            identities = [detail_identities[call_id]] if call_id in detail_identities else []
            counts["url_fields_hashed"] += len(identities)
            safe_meta = {
                "redacted": True,
                "body_available": meta.get("body_available") is not False and (
                    meta.get("body_available") is True if already_redacted
                    else extract_source_fields(original_data, card={})["body_available"]
                ),
                "body_fields_redacted": int(stats["body_fields_redacted"]),
                "body_chars_redacted": int(stats["body_chars_redacted"]),
                "note_identity_hashes": identities,
            }
        message["content"] = json.dumps(
            {
                "ok": envelope.get("ok") is True,
                "tool": name,
                "meta": safe_meta,
                "data": {"redacted": True},
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        counts["payload_messages_redacted"] += 1

    safe = _scrub_nested_persisted(safe, bodies, counts)
    # Public URLs are added only after the general string scrubber has removed
    # arbitrary URLs from the rest of the message.
    for index, data in safe_data.items():
        envelope = json.loads(safe[index]["content"])
        envelope["data"] = data
        safe[index]["content"] = json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))
    return safe, dict(counts)


def _redact_body_overlaps(value: object, bodies: list[str], counts: Counter) -> object:
    if isinstance(value, str):
        if _database_body_overlap(value, bodies):
            counts["database_fields_redacted"] += 1
            return "[text redacted: source-body overlap]"
        return value
    if isinstance(value, list):
        return [_redact_body_overlaps(item, bodies, counts) for item in value]
    if isinstance(value, dict):
        return {
            key: _redact_body_overlaps(item, bodies, counts)
            for key, item in value.items()
        }
    return value


def _sanitize_persisted_memory_session(
    connection: sqlite3.Connection,
    session_id: str,
    bodies: list[str],
    *,
    checkpoint: bool = True,
) -> dict[str, int]:
    """Redact exact source-body copies after a case no longer needs its session."""
    counts = Counter()
    rows = connection.execute(
        "SELECT msg_id,payload FROM messages WHERE session_id=? ORDER BY seq",
        (session_id,),
    ).fetchall()
    stored_messages = []
    for row in rows:
        try:
            stored_messages.append(json.loads(row["payload"]))
        except (KeyError, TypeError, json.JSONDecodeError):
            stored_messages.append(row[1])
    body_texts = list(dict.fromkeys([
        *_rednote_body_texts([message for message in stored_messages if isinstance(message, dict)]),
        *(re.sub(r"\s+", " ", body).strip() for body in bodies if isinstance(body, str) and body.strip()),
    ]))
    if not body_texts:
        return {"database_fields_redacted": 0, "database_messages_redacted": 0}

    connection.execute("PRAGMA secure_delete=ON")
    sanitized_messages, message_counts = _sanitize_rednote_messages(
        [message for message in stored_messages if isinstance(message, dict)]
    )
    by_id = iter(sanitized_messages)
    for row, original in zip(rows, stored_messages):
        if isinstance(original, dict):
            safe = next(by_id)
        else:
            safe = _redact_body_overlaps(original, body_texts, counts)
        safe = _redact_body_overlaps(safe, body_texts, counts)
        payload = json.dumps(safe, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if payload != row["payload"]:
            connection.execute(
                "UPDATE messages SET payload=? WHERE msg_id=?", (payload, row["msg_id"]),
            )
            counts["database_messages_redacted"] += 1
    counts["rednote_messages_redacted"] = message_counts.get("payload_messages_redacted", 0)
    counts["assistant_body_copies_redacted"] = message_counts.get("assistant_body_overlap_count", 0)

    summary_row = connection.execute(
        "SELECT summary FROM sessions WHERE session_id=?", (session_id,),
    ).fetchone()
    if summary_row and summary_row[0]:
        summary = summary_row[0]
        try:
            parsed_summary = json.loads(summary)
            safe_summary = _redact_body_overlaps(parsed_summary, body_texts, counts)
            serialized_summary = json.dumps(
                safe_summary, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            )
        except json.JSONDecodeError:
            serialized_summary = _redact_body_overlaps(summary, body_texts, counts)
        if serialized_summary != summary:
            connection.execute(
                "UPDATE sessions SET summary=? WHERE session_id=?",
                (serialized_summary, session_id),
            )

    episode_rows = connection.execute(
        "SELECT episode_id,summary FROM episodes WHERE session_id=?", (session_id,),
    ).fetchall()
    for row in episode_rows:
        safe_summary = _redact_body_overlaps(row["summary"], body_texts, counts)
        if safe_summary != row["summary"]:
            connection.execute(
                "UPDATE episodes SET summary=? WHERE episode_id=?",
                (safe_summary, row["episode_id"]),
            )

    # Memories have no session_id column, so scrub only fields containing this case's body.
    memory_rows = connection.execute(
        "SELECT memory_id,subject,content,raw_text,evidence FROM memories"
    ).fetchall()
    for row in memory_rows:
        updates = {}
        for field in ("subject", "content", "raw_text", "evidence"):
            value = row[field]
            if isinstance(value, str):
                safe_value = _redact_body_overlaps(value, body_texts, counts)
                if safe_value != value:
                    updates[field] = safe_value
        if updates:
            assignments = ",".join(f"{field}=?" for field in updates)
            connection.execute(
                f"UPDATE memories SET {assignments} WHERE memory_id=?",
                (*updates.values(), row["memory_id"]),
            )

    connection.commit()
    counts.setdefault("database_messages_redacted", 0)
    if checkpoint:
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return dict(counts)


def _scrub_nested_persisted(value: object, bodies: list[str], counts: Counter) -> object:
    if isinstance(value, str):
        if _body_overlap(value, bodies):
            counts["assistant_body_overlap_count"] += 1
            return "[text redacted: source-body overlap]"
        return _scrub_persisted_string(value)
    if isinstance(value, list):
        return [_scrub_nested_persisted(item, bodies, counts) for item in value]
    if isinstance(value, dict):
        return {
            key: _scrub_nested_persisted(item, bodies, counts)
            for key, item in value.items()
        }
    return value


def _sanitize_rednote_events(
    events: list[dict], messages: list[dict] | None = None,
) -> tuple[list[dict], dict[str, int]]:
    """Redact RedNote trace arguments/results without changing quality scoring."""
    safe = []
    bodies = _rednote_body_texts(messages)
    call_identities = {}

    def detail_identity(event: dict) -> str | None:
        arguments = _event_arguments(event)
        identity = _detail_argument_identity(arguments)
        if identity or "raw_arguments" in event:
            return identity
        candidate = event.get("note_identity")
        if event.get("redacted") is True and _redacted_identity_set([candidate]):
            return candidate
        return None

    for event in events:
        if event.get("event") == "tool_call" and event.get("name") == "rednote__get_note_content":
            identity = detail_identity(event)
            if identity and _call_id(event):
                call_identities[_call_id(event)] = identity

    counts = Counter()
    for event in events:
        name = event.get("name")
        if name not in _REDNOTE_TOOLS:
            copied = _scrub_nested_persisted(deepcopy(event), bodies, counts)
            safe.append(copied)
            continue

        common = {
            key: event[key]
            for key in ("event", "name", "call_id", "tool_call_id", "id", "implicit")
            if key in event
        }
        common["redacted"] = True
        call_id = _call_id(event)
        if event.get("event") == "tool_call":
            if name == "rednote__get_note_content":
                identity = detail_identity(event)
                common["note_identity"] = identity
                counts["url_arguments_hashed"] += int(bool(identity))
            else:
                arguments = _event_arguments(event)
                common["query_fields_redacted"] = len(arguments) if isinstance(arguments, dict) else 0
            counts["rednote_calls_redacted"] += 1
        elif event.get("event") == "tool_result":
            common["ok"] = event.get("ok") is True
            identity = call_identities.get(call_id) if call_id else None
            common["note_identity_hashes"] = [identity] if identity else []
            if "body_available" in event:
                common["body_available"] = event.get("body_available") is True
            if isinstance(event.get("identity_status"), str) and event["identity_status"] in {"matched", "mismatch", "missing"}:
                common["identity_status"] = event["identity_status"]
            if isinstance(event.get("evidence_bound"), bool):
                common["evidence_bound"] = event["evidence_bound"]
            if isinstance(event.get("error_code"), str) and event["error_code"] in {
                "AUTH_REQUIRED", "AUTH_EXPIRED", "MCP_TIMEOUT", "RESEARCH_TIMEOUT", "TOOL_TIMEOUT",
                "REDNOTE_ACCESS_RESTRICTED", "REDNOTE_AUTH_REQUIRED", "REDNOTE_AUTH_UNCONFIRMED",
                "REDNOTE_IP_RISK", "REDNOTE_NAVIGATION_TIMEOUT", "REDNOTE_NETWORK_ERROR",
                "REDNOTE_PROXY_INVALID", "REDNOTE_REGION_REDIRECT", "REDNOTE_RESULTS_UNAVAILABLE",
                "REDNOTE_SESSION_BUSY",
            }:
                common["error_code"] = event["error_code"]
            counts["rednote_results_redacted"] += 1
        safe.append(common)
        counts["rednote_events_redacted"] += 1
    return safe, dict(counts)


def _project_artifact_target(
    reference: object, tool_name: object, project_root: Path,
) -> Path | None:
    if not isinstance(reference, str) or not isinstance(tool_name, str):
        return None
    if tool_name != "rail__get-tickets" and not re.fullmatch(r"[a-zA-Z0-9_]+", tool_name):
        return None
    try:
        uri = urlsplit(reference)
    except ValueError:
        return None
    decoded_path = unquote(uri.path)
    if (
        uri.scheme != "artifact" or uri.netloc != "artifacts"
        or uri.query or uri.fragment or not decoded_path.startswith("/")
    ):
        return None
    basename = decoded_path[1:]
    if not basename or "/" in basename or "\\" in basename or basename in {".", ".."}:
        return None
    expected_prefix = tool_name.replace("__", "_")
    if not re.fullmatch(rf"{re.escape(expected_prefix)}_[0-9a-f]{{8}}\.txt", basename):
        return None
    resolved_project_root = project_root.resolve()
    artifact_directory = resolved_project_root / "artifacts"
    if artifact_directory.is_symlink():
        return None
    artifact_root = artifact_directory.resolve()
    candidate = artifact_root / basename
    if candidate.is_symlink():
        return None
    target = candidate.resolve()
    if (
        artifact_root.parent != resolved_project_root
        or target.parent != artifact_root
        or artifact_root not in target.parents
    ):
        return None
    return target


def _restore_artifact_evidence_in_memory(
    messages: list[dict] | None, project_root: Path,
) -> tuple[list[dict], dict[str, int]]:
    """Restore tool JSON sidecars on a scoring-only copy after strict path validation."""
    restored = deepcopy(messages) if isinstance(messages, list) else []
    counts = Counter()
    for message in restored:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        envelope = _message_envelope(message)
        if not isinstance(envelope, dict) or envelope.get("ok") is not True:
            continue
        tool_name = envelope.get("tool")
        meta = envelope.get("meta") if isinstance(envelope.get("meta"), dict) else {}
        if "raw_ref" in meta:
            reference_key = "raw_ref"
        elif (
            tool_name in {"data__amap_route", "rail__get-tickets"}
            and meta.get("truncated") == "externalized"
            and isinstance(meta.get("ref"), str)
            and isinstance(envelope.get("data"), dict)
            and {"preview", "summary"}.issubset(envelope["data"])
        ):
            reference_key = "ref"
        else:
            continue
        reference = meta.get(reference_key)
        target = _project_artifact_target(reference, tool_name, project_root)
        if target is None:
            counts["rejected_reference_count"] += 1
            continue
        if not target.is_file():
            counts["missing_artifact_count"] += 1
            continue
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            counts["unparseable_artifact_count"] += 1
            continue
        if isinstance(payload, dict) and payload.get("redacted") is True:
            counts["redacted_artifact_skipped_count"] += 1
            continue
        if not isinstance(payload, (dict, list)):
            counts["unparseable_artifact_count"] += 1
            continue
        if reference_key == "ref" and tool_name == "data__amap_route" and not (
            isinstance(payload, dict)
            and isinstance(payload.get("mode"), str)
            and isinstance(payload.get("routes"), list)
        ):
            counts["unparseable_artifact_count"] += 1
            continue
        if tool_name == "rail__get-tickets" and not (
            isinstance(payload, list) and all(isinstance(row, dict) for row in payload)
        ):
            counts["unparseable_artifact_count"] += 1
            continue
        envelope["data"] = payload
        meta.pop(reference_key, None)
        if reference_key == "ref":
            meta.pop("truncated", None)
        envelope["meta"] = meta
        message["content"] = json.dumps(envelope, ensure_ascii=False)
        counts["restored_artifact_count"] += 1
    for key in (
        "restored_artifact_count", "missing_artifact_count", "rejected_reference_count",
        "unparseable_artifact_count", "redacted_artifact_skipped_count",
    ):
        counts.setdefault(key, 0)
    return restored, dict(counts)


def _redact_external_rednote_artifacts(messages: list[dict] | None, project_root: Path) -> dict[str, int]:
    """Replace exact RedNote search and detail artifacts after their run has been scored."""
    counts = Counter()
    if not isinstance(messages, list):
        return dict(counts)
    rednote_prefixes = {
        "rednote__search_notes": "rednote_search_notes",
        "rednote__get_note_content": "rednote_get_note_content",
    }
    artifact_root = (project_root / "artifacts").resolve()
    targets: dict[Path, tuple[int, str]] = {}
    for message in messages:
        if message.get("role") != "tool":
            continue
        envelope = _message_envelope(message)
        if not envelope or envelope.get("tool") not in rednote_prefixes:
            continue
        tool_name = envelope["tool"]
        meta = envelope.get("meta") if isinstance(envelope.get("meta"), dict) else {}
        reference = meta.get("raw_ref")
        if not isinstance(reference, str):
            continue
        target = _project_artifact_target(reference, tool_name, project_root)
        expected_prefix = rednote_prefixes[tool_name]
        if target is None or not re.fullmatch(rf"{expected_prefix}_[0-9a-f]{{8}}\.txt", target.name):
            counts["external_references_rejected"] += 1
            continue
        if target.parent != artifact_root or artifact_root not in target.parents:
            counts["external_references_rejected"] += 1
            continue
        previous_count, previous_tool = targets.get(target, (0, tool_name))
        if previous_tool != tool_name:
            counts["external_references_rejected"] += 1
            continue
        targets[target] = (previous_count + 1, tool_name)

    for target, (reference_count, tool_name) in targets.items():
        if not target.is_file():
            counts["external_artifacts_missing"] += 1
            counts["external_reference_count"] += reference_count
            continue
        marker = json.dumps({"redacted": True, "tool": tool_name}, separators=(",", ":")) + "\n"
        target.write_text(marker, encoding="utf-8")
        counts["external_artifacts_redacted"] += 1
        if tool_name == "rednote__get_note_content":
            counts["detail_artifacts_redacted"] += 1
        counts["external_reference_count"] += reference_count
    for key in (
        "external_artifacts_redacted", "detail_artifacts_redacted", "external_artifacts_missing",
        "external_references_rejected", "external_reference_count",
    ):
        counts.setdefault(key, 0)
    return dict(counts)


def _optional_note_id(value: object) -> str | None:
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        normalized = str(value).strip()
        return normalized or None
    return None


def _redacted_identity_set(value: object) -> set[str] | None:
    if not isinstance(value, list) or not value:
        return None
    if any(
        not isinstance(identity, str)
        or re.fullmatch(r"(?:note:[0-9a-f]{24}|url-sha256:[0-9a-f]{64})", identity) is None
        for identity in value
    ) or len(set(value)) != len(value):
        return None
    return set(value)
