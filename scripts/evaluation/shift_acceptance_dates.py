"""把验收用例里的日期整体平移到未来，避免"日期已过导致铁路/天气查不到"。

用例日期写在 query 文本里（如「2026年10月26日至27日」），评测脚本直接从
期望里读，所以没有相对日期能力。这个工具把文件里所有日期 token 一起平移，
保持相对间隔不变。

用法：
    python scripts/evaluation/shift_acceptance_dates.py --check
    python scripts/evaluation/shift_acceptance_dates.py --to-ring 3 --in-place
    python scripts/evaluation/shift_acceptance_dates.py --to-ring 3 --output eval/cases-future.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = ROOT / "eval" / "local_acceptance_cases.json"

FULL_DATE = re.compile(r"(?<!\d)(20\d{2})年(\d{1,2})月(\d{1,2})日")
# 「10月26日至27日」里的第二个日期会以「至27日」形式出现。
SHORT_RANGE = re.compile(r"至(\d{1,2})日")
# (?<!\d) 防止从「10月26日」里截出「0月26日」；(?<!年) 防止重复匹配完整日期。
SHORT_DATE = re.compile(r"(?<!\d)(?<!年)(\d{1,2})月(\d{1,2})日")
# 期望字段里用的是 ISO 日期（2026-10-26），必须一起平移，否则与 query 不一致。
ISO_DATE = re.compile(r"(?<!\d)(20\d{2})-(\d{1,2})-(\d{1,2})(?!\d)")


def _parse(text: str) -> list[tuple[int, int, int, int, int, str]]:
    """Return (start, end, year, month, day, kind) for every date token.

    重叠的短日期（落在「至27日」里的「27日」）会被丢弃，避免同一段被替换两次。
    """
    tokens: list[tuple[int, int, int, int, int, str]] = []
    for match in FULL_DATE.finditer(text):
        tokens.append((match.start(), match.end(), int(match[1]), int(match[2]), int(match[3]), "full"))
    ranges: list[tuple[int, int]] = []
    for match in SHORT_RANGE.finditer(text):
        tokens.append((match.start(), match.end(), 0, 0, int(match[1]), "range-tail"))
        ranges.append((match.start(), match.end()))
    for match in SHORT_DATE.finditer(text):
        if text[max(0, match.start() - 1):match.start()] == "年":
            continue
        if any(start <= match.start() and match.end() <= end for start, end in ranges):
            continue
        tokens.append((match.start(), match.end(), 0, int(match[1]), int(match[2]), "short"))
    tokens.sort()
    return tokens


def _collect_dates(value: object, found: list[date]) -> None:
    if isinstance(value, str):
        for match in ISO_DATE.finditer(value):
            try:
                found.append(date(int(match[1]), int(match[2]), int(match[3])))
            except ValueError:
                continue
        for _, _, year, month, day, kind in _parse(value):
            if kind != "full" or not year:
                continue
            try:
                found.append(date(year, month, day))
            except ValueError:
                continue
    elif isinstance(value, dict):
        for child in value.values():
            _collect_dates(child, found)
    elif isinstance(value, list):
        for child in value:
            _collect_dates(child, found)


def _shift_iso(text: str, delta: timedelta) -> str:
    """平移 ISO 日期（2026-10-26），保持补零格式。"""
    def replace(match: re.Match[str]) -> str:
        try:
            shifted = date(int(match[1]), int(match[2]), int(match[3])) + delta
        except ValueError:
            return match[0]
        return f"{shifted.year:04d}-{shifted.month:02d}-{shifted.day:02d}"
    return ISO_DATE.sub(replace, text)


def _shift_text(text: str, delta: timedelta) -> str:
    shifted_text = _shift_iso(text, delta)
    tokens = _parse(shifted_text)
    if not tokens:
        return shifted_text
    replacements: list[tuple[int, int, str]] = []
    anchor: date | None = None  # 原文里的锚点日期，仅日期的简写沿用它
    for start, end, year, month, day, kind in tokens:
        if kind == "full":
            try:
                origin = date(year, month, day)
            except ValueError:
                continue
            anchor = origin
            shifted = origin + delta
            replacements.append((start, end, f"{shifted.year}年{shifted.month}月{shifted.day}日"))
            continue
        if anchor is None:
            continue
        try:
            # 显式带月份的简写（「11月1日」）在跨年场景下需进位到下一年；
            # 只写日的（「27日」「至27日」）沿用锚点年月，日号回绕时顺延到下个月。
            if month:
                origin_year = anchor.year + (1 if month < anchor.month else 0)
                origin = date(origin_year, month, day)
            elif day < anchor.day:
                next_month = 1 if anchor.month == 12 else anchor.month + 1
                next_year = anchor.year + (1 if anchor.month == 12 else 0)
                origin = date(next_year, next_month, day)
            else:
                origin = date(anchor.year, anchor.month, day)
        except ValueError:
            continue
        prev_anchor = anchor
        anchor = origin
        shifted = origin + delta
        anchor_shifted = prev_anchor + delta
        if kind == "range-tail":
            if shifted.month == anchor_shifted.month:
                replacements.append((start, end, f"至{shifted.day}日"))
            else:
                replacements.append((start, end, f"至{shifted.month}月{shifted.day}日"))
        else:
            replacements.append((start, end, f"{shifted.month}月{shifted.day}日"))
    if not replacements:
        return shifted_text
    pieces: list[str] = []
    cursor = 0
    for start, end, replacement in sorted(replacements):
        pieces.append(shifted_text[cursor:start])
        pieces.append(replacement)
        cursor = end
    pieces.append(shifted_text[cursor:])
    return "".join(pieces)


def _shift_value(value: object, delta: timedelta) -> object:
    if isinstance(value, str):
        return _shift_text(value, delta)
    if isinstance(value, dict):
        return {key: _shift_value(child, delta) for key, child in value.items()}
    if isinstance(value, list):
        return [_shift_value(child, delta) for child in value]
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--to-ring", type=int, default=3, help="最早日期距今天的天数")
    parser.add_argument("--in-place", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--check", action="store_true", help="只报告日期是否已过")
    args = parser.parse_args()

    path = Path(args.cases)
    payload = json.loads(path.read_text(encoding="utf-8"))
    dates: list[date] = []
    _collect_dates(payload, dates)
    if not dates:
        print("没有找到日期")
        return 1

    earliest, latest = min(dates), max(dates)
    today = datetime.now(UTC).astimezone().date()
    past = sorted({item for item in dates if item < today})
    print(f"今天 {today} | 最早 {earliest} | 最晚 {latest} | 已过期 {len(past)} 个")
    for item in past:
        print(f"  已过: {item}")
    if args.check:
        return 0

    target = today + timedelta(days=args.to_ring)
    delta = target - earliest
    shifted = _shift_value(payload, delta)
    new_dates: list[date] = []
    _collect_dates(shifted, new_dates)
    print(f"平移 {delta.days} 天 -> 新范围 {min(new_dates)} .. {max(new_dates)}")

    text = json.dumps(shifted, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"写入 {args.output}")
    elif args.in_place:
        backup = path.with_suffix(path.suffix + ".bak")
        shutil.copy2(path, backup)
        path.write_text(text, encoding="utf-8")
        print(f"已原地更新（备份 {backup.name}）")
    else:
        print("未写入：加 --in-place 或 --output")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
