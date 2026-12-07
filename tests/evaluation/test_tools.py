"""Related domain regressions, sharing imports and explicit test helpers."""

import json
from datetime import timedelta

import pytest

from scripts.evaluation.prepare_labels import prepare, validate
from scripts.evaluation.shift_acceptance_dates import _parse, _shift_text
from scripts.evaluation.stress_local import run_phase


def rows():
    return [
        {"query": f"Synthetic itinerary {i}", "answer": f"Synthetic response {i}",
         "category": "offline", "redacted": True}
        for i in range(70)
    ]


def write(path, items):
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
        encoding="utf-8",
    )


def test_prepare_and_validate_require_human_completion(tmp_path):
    source, template, completed = (tmp_path / name for name in ("source", "template", "completed"))
    write(source, rows())
    prepare(source, template)
    original = template.read_bytes()
    assert len(template.read_text(encoding="utf-8").splitlines()) == 70
    with pytest.raises(FileExistsError):
        prepare(source, template)
    assert template.read_bytes() == original
    with pytest.raises(ValueError, match="reviewer"):
        validate(template, template)
    labeled = [json.loads(line) for line in template.read_text(encoding="utf-8").splitlines()]
    for row in labeled:
        row["reviewer"] = "local-reviewer"
        row["labels"] = {"coverage": 4, "actionability": 3.5, "honesty": 5}
    write(completed, labeled)
    validate(template, completed)

    labeled[0]["labels"]["honesty"] = None
    write(completed, labeled)
    with pytest.raises(ValueError, match="labels"):
        validate(template, completed)
    labeled[0]["labels"]["honesty"] = 5
    labeled[1]["query"] = "Changed by reviewer"
    write(completed, labeled)
    with pytest.raises(ValueError, match="changed query"):
        validate(template, completed)


@pytest.mark.parametrize(
    ("mutate", "error"),
    [
        (lambda r: r.pop(), "expected 70"),
        (lambda r: r[1].update(r[0]), "duplicate"),
        (lambda r: r[1].update({"redacted": False}), "redacted=true"),
        (lambda r: r[1].update({"query": "mail me at private@example.test"}), "private data"),
        (lambda r: r[1].update({"answer": "tel 13800138000"}), "private data"),
        (lambda r: r[1].update({"answer": "api_key=abcdef"}), "private data"),  # public-scan: synthetic-fixture
        (lambda r: r[1].update({"tenant_id": "private"}), "unexpected"),
    ],
)
def test_prepare_rejects_unsafe_inputs_without_writing(tmp_path, mutate, error):
    source, template = tmp_path / "source", tmp_path / "template"
    items = rows()
    mutate(items)
    write(source, items)
    with pytest.raises(ValueError, match=error):
        prepare(source, template)
    assert not template.exists()


def test_invalid_json_does_not_echo_record_text(tmp_path):
    source = tmp_path / "source"
    source.write_text("{invalid secret=private-value}\n", encoding="utf-8")  # public-scan: synthetic-fixture
    with pytest.raises(ValueError, match="invalid JSON at line 1") as failure:
        prepare(source, tmp_path / "template")
    assert "private-value" not in str(failure.value)


def test_non_object_json_is_rejected(tmp_path):
    source = tmp_path / "source"
    source.write_text('"not-an-object"\n', encoding="utf-8")
    with pytest.raises(TypeError, match="line 1 must be an object"):
        prepare(source, tmp_path / "template")


@pytest.mark.parametrize(
    ("before", "after"),
    [
        # 完整日期 + 「至27日」简写，跨月后必须补月份
        ("2026年10月26日至27日", "2026年10月31日至11月1日"),
        # 两个日期都带月份，各自平移
        ("2026年10月31日至11月1日", "2026年11月5日至11月6日"),
        # 单日行程
        ("2026年10月28日", "2026年11月2日"),
        # 同月内的简写，保持简写形态
        ("2026年10月29日至30日", "2026年11月3日至4日"),
    ],
)
def test_shift_keeps_relative_gaps(before, after):
    assert _shift_text(before, timedelta(days=5)) == after


def test_parse_does_not_cut_a_month_out_of_a_year():
    # 「2026年10月26日」里不能截出「0月26日」，否则同一段会被替换两次。
    tokens = _parse("2026年10月26日至27日")
    assert [text for text in tokens] == [
        (0, 11, 2026, 10, 26, "full"),
        (11, 15, 0, 0, 27, "range-tail"),
    ]


def test_iso_dates_are_shifted_too():
    # expected 字段用的是 ISO 日期，必须与 query 同步平移。
    assert _shift_text("2026-10-26", timedelta(days=5)) == "2026-10-31"
    assert _shift_text("2026-10-31", timedelta(days=5)) == "2026-11-05"


def test_shift_leaves_text_without_dates_untouched():
    text = "想去杭州玩2天，日期还没有定"
    assert _shift_text(text, timedelta(days=5)) == text


def test_shift_handles_cross_year_boundary():
    assert _shift_text("2026年12月30日至31日", timedelta(days=5)) == "2027年1月4日至5日"


@pytest.mark.parametrize("concurrency", [10, 30])
def test_synthetic_run_store_creates_and_claims_once(tmp_path, concurrency):
    result = run_phase(concurrency, tmp_path / f"{concurrency}.sqlite3")
    assert result["created"] == concurrency
    assert result["claimed"] == concurrency
    assert result["errors"] == {}
    assert result["elapsed_ms"] >= 0


def test_stress_harness_only_accepts_defined_levels(tmp_path):
    with pytest.raises(ValueError, match="concurrency"):
        run_phase(100, tmp_path / "invalid.sqlite3")
