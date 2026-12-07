"""Prepare and verify a manually labeled, redacted Stage 17 sample set."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

DIMENSIONS = ("coverage", "actionability", "honesty")
EXPECTED_COUNT = 70
PRIVATE_PATTERNS = (
    re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"),
    re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
    re.compile(r"(?i)(?:api[_-]?key|secret|token|password)\s*[:=]\s*[^\s,;]+"),
    re.compile(r"(?i)(?:sk-[a-z0-9_-]{12,}|bearer\s+\S+)"),
)


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at line {line_no}") from exc
            if not isinstance(item, dict):
                raise TypeError(f"line {line_no} must be an object")
            records.append(item)
    if len(records) != EXPECTED_COUNT:
        raise ValueError(f"expected {EXPECTED_COUNT} records, got {len(records)}")
    return records


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    value = value.strip()
    if any(pattern.search(value) for pattern in PRIVATE_PATTERNS):
        raise ValueError(f"{field} contains possible private data; redact and review locally")
    return value


def _write_jsonl(path: Path, records: list[dict]) -> None:
    # Refuse overwrite so an unfinished review cannot silently replace existing work.
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for item in records:
            stream.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")


def prepare(source: Path, destination: Path) -> None:
    rows = _read_jsonl(source)
    seen: set[tuple[str, str, str]] = set()
    template = []
    for index, row in enumerate(rows, 1):
        if set(row) != {"query", "answer", "category", "redacted"}:
            raise ValueError(f"source line {index} has unexpected or missing fields")
        if row["redacted"] is not True:
            raise ValueError(f"source line {index} requires manual redacted=true confirmation")
        query = _text(row["query"], "query")
        answer = _text(row["answer"], "answer")
        category = _text(row["category"], "category")
        key = tuple(" ".join(text.split()).casefold() for text in (category, query, answer))
        if key in seen:
            raise ValueError(f"duplicate candidate at line {index}")
        seen.add(key)
        template.append({
            "id": f"stage17-{index:03d}",
            "category": category,
            "query": query,
            "answer": answer,
            "reviewer": None,
            "labels": dict.fromkeys(DIMENSIONS),
        })
    _write_jsonl(destination, template)


def validate(template_path: Path, completed_path: Path) -> None:
    template = _read_jsonl(template_path)
    completed = _read_jsonl(completed_path)
    ids: set[str] = set()
    for index, (original, row) in enumerate(zip(template, completed, strict=True), 1):
        if set(original) != {"id", "category", "query", "answer", "reviewer", "labels"}:
            raise ValueError(f"invalid template at line {index}")
        if original["reviewer"] is not None or original["labels"] != dict.fromkeys(DIMENSIONS):
            raise ValueError(f"template line {index} must have empty reviewer and labels")
        if set(row) != set(original) or row["id"] != f"stage17-{index:03d}":
            raise ValueError(f"completed line {index} has invalid fields or id")
        if row["id"] in ids:
            raise ValueError(f"duplicate id at line {index}")
        ids.add(row["id"])
        for field in ("category", "query", "answer"):
            if _text(row[field], field) != original[field]:
                raise ValueError(f"completed line {index} changed {field}")
        _text(row["reviewer"], "reviewer")
        labels = row["labels"]
        if not isinstance(labels, dict) or set(labels) != set(DIMENSIONS):
            raise ValueError(f"invalid labels at line {index}")
        if any(type(value) not in (int, float) or not 0 <= value <= 5 or value * 2 != int(value * 2)
               for value in labels.values()):
            raise ValueError(f"labels must be numeric 0-5 in half-point steps at line {index}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("prepare")
    build.add_argument("--input", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    check = actions.add_parser("validate")
    check.add_argument("--template", type=Path, required=True)
    check.add_argument("--completed", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "prepare":
            prepare(args.input, args.output)
        else:
            validate(args.template, args.completed)
    except (OSError, TypeError, ValueError) as exc:
        # Never echo record contents or raw decoder errors (which may contain PII).
        parser.exit(1, f"{type(exc).__name__}: {exc}\n")
    print(f"{args.action}: {EXPECTED_COUNT} records accepted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
