"""Deterministic, source-preserving extraction for large tool evidence."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, ClassVar
from urllib.parse import urlsplit

PARSER_VERSION = "1"
_SEARCH_TOOL = re.compile(r"(?:search|notes|web|fetch|scrape)", re.IGNORECASE)
_HTML_MARKER = re.compile(r"<!doctype\s+html|<html\b|<article\b|<main\b", re.IGNORECASE)
_NOISE_CLASS = re.compile(
    r"(?:^|[-_ ])(?:nav(?:igation)?|footer|sidebar|advert(?:isement)?|ad-slot|cookie|banner|breadcrumb|recommend(?:ation)?)(?:$|[-_ ])",
    re.IGNORECASE,
)
_ITEM_LIST_KEYS = ("items", "results", "notes", "cards", "records", "data")
_MAX_SEARCH_JSON_CHARS = 1_000_000


def note_identity_from_url(value: Any) -> str | None:
    """Normalize recognized RedNote note paths, otherwise hash the query-free URL."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = urlsplit(value.strip())
        host = (parsed.hostname or "").casefold()
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme.casefold() != "https"
        or not host
        or parsed.username
        or parsed.password
        or port not in (None, 443)
        or not any(host == domain or host.endswith("." + domain) for domain in ("xiaohongshu.com", "xhslink.com"))
    ):
        return None
    path = parsed.path.rstrip("/") or "/"
    if host == "xiaohongshu.com" or host.endswith(".xiaohongshu.com"):
        match = re.fullmatch(r"/(?:explore|discovery/item)/([0-9a-f]{24})", path, re.IGNORECASE)
        if match:
            return f"note:{match.group(1).lower()}"
    canonical = f"https://{host}{path}"
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"url-sha256:{digest}"


def decode_search_data(value: Any) -> Any:
    """Decode bounded JSON TextContent without treating prose as JSON."""
    if isinstance(value, str) and len(value) <= _MAX_SEARCH_JSON_CHARS:
        text = value.strip()
        if text.startswith(("{", "[")):
            try:
                parsed = json.loads(text)
            except (ValueError, RecursionError):
                return value
            if isinstance(parsed, (dict, list)):
                return parsed
    return value


@dataclass(frozen=True)
class EvidenceView:
    data: Any
    changed: bool
    extraction: dict[str, Any]


class _ArticleText(HTMLParser):
    """Collect article-like blocks while discarding common page chrome."""

    _BLOCKS: ClassVar[set[str]] = {"p", "li", "h1", "h2", "h3", "h4", "blockquote", "td", "figcaption"}
    _SKIP: ClassVar[set[str]] = {"script", "style", "noscript", "svg", "canvas", "nav", "footer", "aside", "form", "button"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.main_depth = 0
        self._scope_stack: list[tuple[str, bool, bool]] = []
        self._block_stack: list[tuple[str, bool, list[str]]] = []
        self._text: list[str] = []
        self.blocks: list[tuple[str, bool]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key.lower(): (value or "") for key, value in attrs}
        marker = f"{values.get('id', '')} {values.get('class', '')}"
        skip = tag in self._SKIP or values.get("aria-hidden", "").lower() == "true" or bool(_NOISE_CLASS.search(marker))
        if tag in self._SKIP or skip or tag in {"main", "article"}:
            self._scope_stack.append((tag, skip, tag in {"main", "article"}))
            if skip:
                self.skip_depth += 1
            if tag in {"main", "article"}:
                self.main_depth += 1
        if tag in self._BLOCKS:
            self._block_stack.append((tag, self.main_depth > 0, []))

    def handle_endtag(self, tag: str) -> None:
        block_index = next((i for i in range(len(self._block_stack) - 1, -1, -1) if self._block_stack[i][0] == tag), None)
        if block_index is not None:
            _block_tag, in_main, parts = self._block_stack.pop(block_index)
            text = _normalize_text("".join(parts))
            if text:
                self.blocks.append((text, in_main))
        scope_index = next((i for i in range(len(self._scope_stack) - 1, -1, -1) if self._scope_stack[i][0] == tag), None)
        if scope_index is not None:
            removed = self._scope_stack[scope_index:]
            del self._scope_stack[scope_index:]
            self.skip_depth = max(0, self.skip_depth - sum(1 for _, skip, _ in removed if skip))
            self.main_depth = max(0, self.main_depth - sum(1 for _, _, is_main in removed if is_main))

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            for _tag, _in_main, parts in self._block_stack:
                parts.append(data)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _stable_item_id(item: dict[str, Any], ordinal: int) -> str:
    canonical = {
        key: _normalize_text(str(item.get(key) or ""))
        for key in ("url", "link", "title", "name", "published_at", "publish_date", "date", "note_id", "id")
    }
    seed = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if not any(canonical.values()):
        seed = f"unidentified:{ordinal}:{json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)}"
    return "ev_" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]


def _find_search_items(value: Any, depth: int = 0) -> tuple[list[Any] | None, str | None]:
    value = decode_search_data(value)
    if isinstance(value, str) and len(value) <= _MAX_SEARCH_JSON_CHARS and value.startswith("标题:"):
        cards = []
        for block in re.split(r"(?m)^---\s*$", value):
            match = re.fullmatch(
                r"标题: (.*?)\n作者: (.*?)\n内容: (.*?)\n点赞: ([^\n]*)\n评论: ([^\n]*)\n链接: (https://[^\s]+)\s*",
                block.strip(), re.DOTALL,
            )
            if match:
                title, author, snippet, likes, comments, url = match.groups()
                cards.append({"title": title, "author": author, "snippet": snippet, "likes": likes, "comments": comments, "url": url})
        if cards:
            return cards, None
    if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
        return value, None
    if isinstance(value, dict):
        for key in _ITEM_LIST_KEYS:
            items = value.get(key)
            if isinstance(items, list) and items and all(isinstance(item, dict) for item in items):
                return items, key
        if depth < 3:
            for key in (*_ITEM_LIST_KEYS, "search_results"):
                child = value.get(key)
                if isinstance(child, (dict, list, str)):
                    items, _ = _find_search_items(child, depth + 1)
                    if items is not None:
                        return items, None
    return None, None


def search_card_items(value: Any) -> list[dict[str, Any]]:
    """Share the same card shape at extraction and deep-read boundaries."""
    items, _ = _find_search_items(value)
    return items or []


def _project_search_items(value: Any) -> tuple[Any, int] | None:
    value = decode_search_data(value)
    items, key = _find_search_items(value)
    if items is None:
        return None
    projected = []
    for ordinal, item in enumerate(items):
        clean = {
            "title": item.get("title") or item.get("name"),
            "url": item.get("url") or item.get("link"),
            "published_at": item.get("published_at") or item.get("publish_date") or item.get("date"),
            "snippet": item.get("snippet") or item.get("summary") or item.get("description"),
            "note_id": item.get("note_id") or item.get("id"),
        }
        clean["note_identity"] = note_identity_from_url(clean["url"])
        if "source" in item:
            clean["source"] = item["source"]
        clean["item_id"] = _stable_item_id(item, ordinal)
        projected.append(clean)
    if key is None:
        return projected, len(items)
    result = {field: child for field, child in value.items() if field != key and field in {"query", "total", "count", "has_more", "next_page", "page", "answer", "destination", "backend", "backend_label"}}
    result[key] = projected
    result["total_items"] = len(items)
    return result, len(items)


def extract_html(value: str) -> tuple[str, str, dict[str, int]]:
    """Return useful HTML text, status, and exact before/after counts."""
    if not _HTML_MARKER.search(value):
        return value, "not_html", {"input_chars": len(value), "output_chars": len(value)}
    parser = _ArticleText()
    try:
        parser.feed(value)
        parser.close()
        preferred = [text for text, in_main in parser.blocks if in_main]
        blocks = preferred or [text for text, _ in parser.blocks]
        deduplicated = list(dict.fromkeys(blocks))
        body = "\n".join(deduplicated)
        # Keep even short article blocks; only fall back when no useful block exists.
        if not body:
            return value, "fallback_raw", {"input_chars": len(value), "output_chars": len(value)}
        return body, "extracted", {"input_chars": len(value), "output_chars": len(body)}
    except Exception:  # noqa: BLE001 - malformed HTML must never lose the raw evidence
        return value, "fallback_raw", {"input_chars": len(value), "output_chars": len(value)}


def prepare_evidence_view(data: Any, tool_name: str) -> EvidenceView:
    """Create an untrusted, compact model view without mutating source data."""
    if tool_name == "rail__get-tickets":
        rows = decode_search_data(data)
        if isinstance(rows, list) and rows and all(isinstance(row, dict) for row in rows):
            compact = []
            for row in rows:
                projected = dict(row)
                prices = row.get("prices")
                if isinstance(prices, list):
                    projected["prices"] = [
                        {key: value for key, value in price.items() if key not in {"short", "seat_type_code"}}
                        if isinstance(price, dict) else price
                        for price in prices
                    ]
                compact.append(projected)
            return EvidenceView(
                compact, compact != data,
                {"status": "structured_rail_candidates", "parser_version": PARSER_VERSION, "total_items": len(rows)},
            )
    if tool_name != "data__amap_poi_search" and _SEARCH_TOOL.search(tool_name):
        projected = _project_search_items(data)
        if projected is not None:
            view, total = projected
            return EvidenceView(view, view != data, {"status": "structured_items", "parser_version": PARSER_VERSION, "total_items": total})
    if isinstance(data, str) and _HTML_MARKER.search(data):
        body, status, counts = extract_html(data)
        return EvidenceView(body, body != data, {"status": status, "parser_version": PARSER_VERSION, **counts})
    return EvidenceView(data, False, {"status": "unchanged", "parser_version": PARSER_VERSION})


def parse_artifact_items(content: str) -> list[dict[str, Any]] | None:
    """Recognize JSON search-card artifacts and return their stable records."""
    try:
        value = json.loads(content)
    except (TypeError, ValueError):
        return None
    items, _ = _find_search_items(value)
    if items is None or not all(isinstance(item.get("item_id"), str) for item in items):
        return None
    return items


def find_text_matches(content: str, query: str, *, context_chars: int = 240) -> list[tuple[int, int, str]]:
    """Find case-insensitive literal matches with merged surrounding context."""
    needle = query.casefold().strip()
    if not needle:
        return []
    folded = content.casefold()
    ranges: list[tuple[int, int]] = []
    cursor = 0
    while (index := folded.find(needle, cursor)) >= 0:
        ranges.append((max(0, index - context_chars), min(len(content), index + len(query) + context_chars)))
        cursor = index + max(1, len(query))
    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return [(start, end, content[start:end]) for start, end in merged]
