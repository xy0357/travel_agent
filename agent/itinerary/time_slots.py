"""Pure parsing for explicit same-day itinerary time slots."""

import re
from datetime import timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_SHANGHAI_FALLBACK = timezone(timedelta(hours=8), "Asia/Shanghai")


def shanghai_tz() -> tzinfo:
    """Return Asia/Shanghai ZoneInfo, falling back to UTC+8 when tzdata is absent."""
    try:
        return ZoneInfo("Asia/Shanghai")
    except (ZoneInfoNotFoundError, KeyError):
        return _SHANGHAI_FALLBACK


def activity_time_label(item: dict) -> str:
    from agent.itinerary.locks import is_time_locked

    slot = str(item.get("time_slot") or "")
    if is_time_locked(item):
        return slot or "固定时刻待确认"
    interval = parse_time_range(slot)
    start = interval[0] if interval else None
    period = ("上午" if start < 12 * 60 else "下午" if start < 18 * 60 else "晚上") if start is not None else "时间自选"
    duration = item.get("duration_min")
    if duration is None and interval:
        duration = interval[1] - interval[0]
    return f"建议{period}" + (f" · 约{duration}分钟" if duration else " · 时长自定")

TIME_RANGE = re.compile(r"(?<!\d)([0-9]{1,2})\s*[:：]\s*([0-9]{2})\s*[-–—至到]\s*([0-9]{1,2})\s*[:：]\s*([0-9]{2})(?!\d)")


def parse_time_range(value: object) -> tuple[int, int] | None:
    """Return minutes after midnight only for a complete, increasing interval."""
    if not isinstance(value, str):
        return None
    match = TIME_RANGE.fullmatch(value.strip())
    if match is None:
        return None
    start_hour, start_minute, end_hour, end_minute = map(int, match.groups())
    if max(start_hour, end_hour) > 23 or max(start_minute, end_minute) > 59:
        return None
    start, end = start_hour * 60 + start_minute, end_hour * 60 + end_minute
    return (start, end) if end > start else None


_NIGHT_OPEN_VENUE_RE = re.compile(
    r"春熙路|太古里|宽窄巷子|夫子庙|城隍庙|回民街|建设巷|八廓街|锦里|南锣鼓巷|"
    r"外滩|夜市|步行街|商业街|老街|古镇|古街|广场|江畔|河畔|大道|街区|"
    r"夜景|灯光|外观|门外|远眺|途经|周边|附近"
)
_DAYTIME_ONLY_VENUE_RE = re.compile(
    r"寺|庙|观|祠|宫|陵|墓|塔|馆|故居|遗址|园林|公园|湿地|景区|风景区|"
    r"动物园|植物园|熊猫基地|石窟|书院|草堂|林卡|文殊院|古刹|教堂"
)


def is_daytime_only_venue(title: object) -> bool:
    """True when an attraction is normally daytime-only and closes by early evening."""
    text = str(title or "").strip()
    if not text or _NIGHT_OPEN_VENUE_RE.search(text):
        return False
    return bool(_DAYTIME_ONLY_VENUE_RE.search(text))
