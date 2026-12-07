"""请求约束、预算合计及远期天气的最终检查。"""

import math
import re
from datetime import UTC, date, datetime, timedelta  # noqa: F401
from typing import Any

from agent.itinerary.budget_provenance import _explain_budget_sources
from agent.itinerary.time_slots import shanghai_tz
from agent.planning.intent import parse_intent
from agent.planning.messages import is_user_request
from agent.planning.requests import destination_mismatch, missing_requested_places
from agent.schemas import Itinerary

DAILY_WEATHER_HORIZON_DAYS = 14


_SPECIFIC_WEATHER = re.compile(
    r"晴|阴天?|多云|雷阵雨|阵雨|小雨|中雨|大雨|暴雨|雨夹雪|降雪|下雪|"
    r"气温|降水概率|\d+(?:\.\d+)?\s*(?:℃|°C|摄氏度|度)"
)


_WEATHER_UNCONFIRMED = "远期具体天气未确认；请临近出发时查询。"

_WALKING_LIMIT = re.compile(
    r"(?:(?:每(?:天|日)|日均)\s*)?步行(?:距离)?\s*"
    r"(?:不超过|不超|最多|上限(?:为)?|≤|<=)\s*"
    r"(\d+(?:\.\d+)?)\s*(公里|千米|km|米|m)(?![A-Za-z])",
    re.IGNORECASE,
)

_LODGING_BUDGET_TERM = re.compile(r"住宿|酒店|宾馆|旅馆|民宿|房费|钟点房")
_CONFIRMED_LODGING_TERM = re.compile(r"已确认|已预订|已订|已支付|不可退")
_GLOBAL_NO_STAY = re.compile(
    r"不住宿|不需住宿|不需要住宿|无需住宿|不必住宿|不用住宿|不安排住宿|不要住宿|不留宿|不留夜|"
    r"不住店|不住任何(?:住宿|酒店|旅馆|宾馆|民宿)"
)
_SAME_DAY_RETURN = re.compile(r"(?:当天|当日|同日)\s*(?:往返|返回|回程)|(?:当日游|一日游).{0,8}(?:往返|返回)")
_CATEGORY_NO_STAY = re.compile(r"不(?:住|要|用|需要|安排)(?:住)?(?:酒店|旅馆|宾馆|民宿)")
_POSITIVE_LODGING = re.compile(
    r"(?:(?<!不)(?:需要|要|安排|预订|预定|订|改住|入住)\s*"
    r"(?:住宿|(?:住\s*)?(?:一晚|一夜|酒店|旅馆|宾馆|民宿|钟点房|钟点酒店|小时房|日间房|午休房|房间)|"
    r"午间钟点房)"
    r"|(?<!不)住(?:一晚|一夜|酒店|旅馆|宾馆|民宿|住宿|店|钟点房|小时房|日间房|午休房)"
    r"|(?<!不)(?:留宿|过夜)|"
    r"(?:\d+|[一二两三四五六七八九十]+)\s*天\s*"
    r"(?:\d+|[一二两三四五六七八九十]+)\s*晚)"
)
_LODGING_CORRECTION = re.compile(r"现在|目前|改为|改成|改住|调整为|后来|其实|但是|不过|而是|但")
_INDEPENDENT_LODGING_ITEM = re.compile(
    r"^(?:住宿(?:费|预算|参考估算)?|"
    r"(?:酒店|旅馆|宾馆|民宿)(?:住宿|住宿费|房费|费用)?|"
    r"房费|钟点房(?:费|费用)?)$"
)
_REQUESTED_DAY_NIGHTS = re.compile(
    r"(?P<days>\d+|[一二两三四五六七八九十]+)\s*天\s*"
    r"(?P<nights>\d+|[一二两三四五六七八九十]+)\s*晚"
)
_BUDGET_LINE_NIGHTS = re.compile(r"(?<!房)(\d+|[一二两三四五六七八九十]+)\s*晚")
_CN_NUMBERS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
               "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _safe_cn_number(value: str) -> int | None:
    if value.isdigit():
        return int(value)
    if value == "十":
        return 10
    if value.startswith("十"):
        unit = _CN_NUMBERS.get(value[1:])
        return 10 + unit if unit is not None and 1 <= unit <= 9 else None
    if "十" in value:
        tens_raw, units_raw = value.split("十", 1)
        tens = _CN_NUMBERS.get(tens_raw)
        if tens is None or not (1 <= tens <= 9):
            return None
        if not units_raw:
            return tens * 10
        units = _CN_NUMBERS.get(units_raw)
        return tens * 10 + units if units is not None and 1 <= units <= 9 else None
    return _CN_NUMBERS.get(value)


def _number(value: str) -> int:
    parsed = _safe_cn_number(value)
    if parsed is None:
        raise ValueError(f"unsupported Chinese number: {value!r}")
    return parsed


def _is_negated_phrase(text: str, start: int) -> bool:
    prefix = text[max(0, start - 8) : start]
    return prefix.endswith((
        "不是", "并非", "不是说", "并不是", "不需", "不需要", "不必", "不用",
        "不要", "不安排", "不预订", "不订", "不住", "不想",
    ))


def _latest_lodging_intent(user_texts: list[str]) -> str | None:
    intent: str | None = None
    for text in user_texts:
        slots = parse_intent(text)
        if intent == "same_day_return" and (slots.get("days", 1) > 1 or slots.get("return_to_origin") is False):
            intent = None
        if (slots.get("return_to_origin") and slots.get("start_date")
                and slots.get("start_date") == slots.get("end_date")):
            intent = "same_day_return"
        events: list[tuple[int, int, str]] = []
        for pattern, event in (
            (_SAME_DAY_RETURN, "same_day_return"),
            (_GLOBAL_NO_STAY, "no_stay"),
            (_CATEGORY_NO_STAY, "category_no_stay"),
            (_POSITIVE_LODGING, "lodging_requested"),
        ):
            events.extend(
                (match.start(), match.end(), event)
                for match in pattern.finditer(text)
                if not _is_negated_phrase(text, match.start())
            )
        events.sort()
        if not events:
            continue

        global_denials = [event for event in events if event[2] == "no_stay"]
        positive_requests = [event for event in events if event[2] == "lodging_requested"]
        if global_denials and positive_requests:
            denial = global_denials[-1]
            positive = positive_requests[-1]
            if not any(
                denial[0] < marker.start() <= positive[0]
                for marker in _LODGING_CORRECTION.finditer(text)
            ):
                intent = "conflict"
                continue
        intent = events[-1][2]
    return intent


def _independent_lodging_line(item: str) -> bool:
    normalized = item.strip()
    normalized = re.sub(
        r"[（(](?:\d+|[一二两三四五六七八九十]+)\s*(?:晚|夜)[）)]", "", normalized
    )
    normalized = re.sub(
        r"(?:\d+|[一二两三四五六七八九十]+)\s*(?:晚|夜)$", "", normalized
    )
    return bool(_INDEPENDENT_LODGING_ITEM.fullmatch(normalized))


def _lodging_budget_state(
    itinerary: Itinerary, user_texts: list[str]
) -> tuple[list[int], bool, list[tuple[str, str]]]:
    estimate = itinerary.budget_estimate
    if estimate is None:
        return [], False, []

    lodging_indices = [
        index for index, line in enumerate(estimate.breakdown)
        if _LODGING_BUDGET_TERM.search(line.item)
    ]
    if not lodging_indices:
        return [], False, []

    lodging_intent = _latest_lodging_intent(user_texts)
    priced_hotel_quote = any(
        quote.category == "hotel" and quote.status != "unknown"
        for quote in itinerary.travel_quotes
    )
    conflicts: list[tuple[str, str]] = []

    if lodging_intent in {"no_stay", "same_day_return"}:
        unsafe_lines = []
        for index in lodging_indices:
            item = estimate.breakdown[index].item
            if not _independent_lodging_line(item) or _CONFIRMED_LODGING_TERM.search(item):
                unsafe_lines.append(item)
        if unsafe_lines or priced_hotel_quote:
            detail = "、".join(unsafe_lines) if unsafe_lines else "已有带来源的酒店报价"
            conflicts.append((
                "budget_lodging_conflict",
                f"本次不住宿或当天往返，但住宿分项无法确认为独立且未确认的住宿费，或已有报价依据（{detail}）；已保留原金额，预算不能视为通过核验。",
            ))
        else:
            return lodging_indices, True, conflicts
    elif lodging_intent in {"category_no_stay", "conflict"}:
        conflicts.append((
            "budget_lodging_conflict",
            "住宿需求被否定、改口或表达矛盾，无法确认预算中的住宿费用是否应保留；已保留原金额，请确认后再核验预算。",
        ))

    requested_nights = _requested_nights(itinerary, user_texts)
    if requested_nights is not None:
        for index in lodging_indices:
            item = estimate.breakdown[index].item
            match = _BUDGET_LINE_NIGHTS.search(item)
            if not match:
                continue
            actual_nights = _safe_cn_number(match.group(1))
            if actual_nights is not None and actual_nights != requested_nights:
                conflicts.append((
                    "budget_lodging_nights_mismatch",
                    f"住宿预算晚数与行期不一致：需求为{requested_nights}晚，预算分项写成{actual_nights}晚；保留原金额，预算不能视为通过核验。",
                ))
    return [], False, conflicts


def _requested_nights(itinerary: Itinerary, user_texts: list[str]) -> int | None:
    for user_text in reversed(user_texts):
        matches = list(_REQUESTED_DAY_NIGHTS.finditer(user_text))
        if matches:
            parsed_nights = _safe_cn_number(matches[-1].group("nights"))
            if parsed_nights is not None:
                return parsed_nights
    start_text = itinerary.request_summary.start_date
    end_text = itinerary.request_summary.end_date
    if not start_text or not end_text:
        return None
    try:
        start = date.fromisoformat(start_text)
        end = date.fromisoformat(end_text)
    except ValueError:
        return None
    return (end - start).days if end >= start and end > start else None


def accommodation_budget_conflicts(
    itinerary: Itinerary, user_text: str
) -> list[tuple[str, str]]:
    """Describe lodging budget conflicts without modifying the itinerary."""
    return _lodging_budget_state(itinerary, [user_text])[2]


def _check_accommodation_budget(
    itinerary: Itinerary, user_texts: list[str], issues: list[str]
) -> None:
    estimate = itinerary.budget_estimate
    if estimate is None:
        return
    lodging_indices, can_remove, conflicts = _lodging_budget_state(itinerary, user_texts)
    itinerary.unconfirmed = [
        note for note in itinerary.unconfirmed
        if not note.startswith("住宿预算与需求冲突：")
        and not (can_remove and re.fullmatch(r"住宿价格按\d+(?:\.\d+)?元/晚估算[，,](?:可能波动|价格待确认)[。.]?", note))
    ]
    for code, message in conflicts:
        note = f"住宿预算与需求冲突：{message}"
        itinerary.unconfirmed.append(note)
        issues.append(f"{code}: {message}")
    if not can_remove:
        return

    removed_amount = round(sum(estimate.breakdown[index].amount_cny or 0 for index in lodging_indices), 2)
    estimate.breakdown = [
        line for index, line in enumerate(estimate.breakdown)
        if index not in set(lodging_indices)
    ]
    estimate.total_cny = round(sum(line.amount_cny or 0 for line in estimate.breakdown), 2)
    itinerary.unconfirmed.append(
        f"根据本次不住宿或当天往返的要求，已移除独立住宿分项 ¥{removed_amount:g}，"
        "并按剩余分项重算合计；铁路、餐饮及其他费用保持不变。"
    )
    issues.append("budget_lodging_removed: explicit no-stay request")


def requested_walking_limit_m(query: str) -> float | None:
    matches = list(_WALKING_LIMIT.finditer(query))
    if not matches:
        return None
    match = matches[-1]
    limit = float(match[1]) * (1 if match[2].casefold() in {"米", "m"} else 1000)
    return limit if math.isfinite(limit) and limit >= 0 else None


def _check_walking_limit(
    itinerary: Itinerary, messages: list[dict[str, Any]], issues: list[str]
) -> None:
    itinerary.unconfirmed = [
        item for item in itinerary.unconfirmed
        if not item.startswith(("步行上限待核验：", "步行上限已超出："))
    ]
    issues[:] = [
        issue for issue in issues
        if not issue.startswith((
            "constraint_unverified: walking_limit",
            "constraint_exceeded: walking_limit",
        ))
    ]
    user_texts = [
        message["content"]
        for message in messages
        if is_user_request(message)
        and isinstance(message.get("content"), str)
    ]
    limit = requested_walking_limit_m("\n".join(user_texts))
    if limit is None:
        itinerary.walking_coverage = []
        return

    from agent.itinerary.walking import build_daily_walking_coverage

    itinerary.walking_coverage = build_daily_walking_coverage(
        itinerary, messages, limit_m=limit
    )
    has_pending = False
    has_exceeded = False
    for coverage in itinerary.walking_coverage:
        if coverage.status == "exceeded":
            has_exceeded = True
            itinerary.unconfirmed.append(
                f"步行上限已超出：{coverage.date}已核验至少"
                f"{coverage.known_distance_m / 1000:g}公里，超过每日建议{limit / 1000:g}公里"
                f"至少{(coverage.known_distance_m - limit) / 1000:g}公里。"
            )
        if coverage.missing_segment_ids:
            has_pending = True
            details = [
                segment.reason or f"{segment.from_name}相关步行距离待核验"
                for segment in coverage.segments
                if segment.id in set(coverage.missing_segment_ids)
            ]
            prefix = "步行上限待核验："
            itinerary.unconfirmed.append(
                f"{prefix}{coverage.date}每日上限{limit / 1000:g}公里，已知至少"
                f"{coverage.known_distance_m / 1000:g}公里；缺少："
                + "；".join(details)
                + "。"
            )
    if has_exceeded:
        issues.append("constraint_exceeded: walking_limit")
    if has_pending:
        issues.append("constraint_unverified: walking_limit")


def _check_request_constraints(
    itinerary: Itinerary, messages: list[dict[str, Any]], issues: list[str]
) -> None:
    query = next(
        (
            item.get("content")
            for item in messages
            if is_user_request(item) and isinstance(item.get("content"), str)
        ),
        None,
    )
    if not query:
        return
    slots = parse_intent(query)
    summary = itinerary.request_summary
    mismatch = destination_mismatch(query, summary.destination)
    if mismatch:
        itinerary.unconfirmed.append(mismatch)
        issues.append("request_mismatch: destination")
    else:
        from agent.planning.intent import CITY_RE

        requested_city = CITY_RE.search(str(slots.get("destination") or ""))
        if requested_city and summary.destination != requested_city.group():
            summary.destination = requested_city.group()
    for field, label in (
        ("travelers", "同行人数"),
        ("start_date", "出发日期"),
        ("budget_cny", "预算上限"),
    ):
        expected = slots.get(field)
        actual = getattr(summary, field)
        if expected is not None and actual != expected:
            note = f"需求待核对：{label}应为 {expected}，方案记录为 {actual}；请调整后再预订。"
            itinerary.unconfirmed.append(note)
            issues.append(f"request_mismatch: {field}")
    if slots.get("days") and itinerary.days and len(itinerary.days) != slots["days"]:
        itinerary.unconfirmed.append(
            f"需求待核对：你要求 {slots['days']} 天，方案包含 {len(itinerary.days)} 天。"
        )
        issues.append("request_mismatch: days")
    itinerary.unconfirmed = [
        note for note in itinerary.unconfirmed if not note.startswith("请求景点缺失：")
    ]
    for name in missing_requested_places(query, itinerary.model_dump()):
        itinerary.unconfirmed.append(f"请求景点缺失：{name}尚未安排，不能以附近道路或入口代替。")
        issues.append(f"request_mismatch: place: {name}")


def _check_budget_total(
    itinerary: Itinerary,
    issues: list[str],
    messages: list[dict[str, Any]] | None = None,
    *,
    check_accommodation: bool = True,
) -> None:
    itinerary.unconfirmed = [
        note for note in itinerary.unconfirmed
        if not note.startswith(("参考开销估算超出预算上限 ", "为符合预算上限，参考估算中的备用金减少 "))
    ]
    issues[:] = [issue for issue in issues if not issue.startswith("budget_exceeded:")]
    user_texts = [
        message["content"]
        for message in (messages or [])
        if is_user_request(message) and isinstance(message.get("content"), str)
    ]
    if check_accommodation:
        _check_accommodation_budget(itinerary, user_texts, issues)
    estimate = itinerary.budget_estimate
    if estimate is None:
        _explain_budget_sources(itinerary, messages or [])
        return
    travelers = itinerary.request_summary.travelers or 1
    for line in estimate.breakdown:
        unit = re.fullmatch(r"[^（）()\d]+[（(][^（）()\d]*(\d+(?:\.\d+)?)元/人[）)]", line.item)
        if (travelers > 1 and unit and not _LODGING_BUDGET_TERM.search(line.item)
                and line.amount_cny is not None and math.isclose(line.amount_cny, float(unit[1]), abs_tol=0.01)):
            unit_price = float(unit[1])
            line.amount_cny = round(unit_price * travelers, 2)
            line.quantity = travelers
            line.unit_price_cny = unit_price
            line.unit = line.unit or "人"
            issues.append("budget_party_total_corrected: explicit per-person unit multiplied by party size")
    amounts = [line.amount_cny for line in estimate.breakdown if line.amount_cny is not None]
    if any(
        not math.isfinite(value) or value < 0
        for value in [estimate.total_cny, *amounts]
    ):
        itinerary.budget_estimate = None
        itinerary.unconfirmed.append("参考开销含无效金额，需重新估算。")
        issues.append("budget_invalid: negative or nonfinite amount")
        _explain_budget_sources(itinerary, messages or [])
        return
    elif amounts and not math.isclose(
        sum(amounts), estimate.total_cny, abs_tol=0.01, rel_tol=0
    ):
        estimate.total_cny = round(sum(amounts), 2)
        itinerary.unconfirmed.append(
            "参考开销合计已按分项金额修正；报价仍需预订前确认。"
        )
        issues.append("budget_total_corrected: total did not match breakdown")
    _explain_budget_sources(itinerary, messages or [])
    limit = itinerary.request_summary.budget_cny
    if limit is None:
        return
    excess = round(estimate.total_cny - limit, 2)
    if excess <= 0:
        return
    note = (
        f"参考开销估算超出预算上限 {excess:g} 元：合计 {estimate.total_cny:g} 元，"
        f"预算上限 {limit:g} 元；保留原有分项和备用金，逐项依据见费用来源说明，"
        "估算与未说明费用不代表已核验报价。"
    )
    itinerary.unconfirmed.append(note)
    issues.append(f"budget_exceeded: {note}")


def _explain_budget_reserve(itinerary: Itinerary) -> None:
    itinerary.unconfirmed = [note for note in itinerary.unconfirmed if not note.startswith("预算口径：")]
    estimate = itinerary.budget_estimate
    if estimate is None:
        return
    reserve = round(sum(line.amount_cny or 0 for line in estimate.breakdown if re.search(r"备用金|机动金|预留", line.item)), 2)
    if reserve:
        spending = round(estimate.total_cny - reserve, 2)
        itinerary.unconfirmed.append(
            f"预算口径：已列支出估算 ¥{spending:g}，备用金 ¥{reserve:g} 单独预留，"
            "不代表预计实际消费；用户预算为上限，不必全部花完。"
        )


def _guard_distant_weather(itinerary: Itinerary, issues: list[str]) -> None:
    cutoff = datetime.now(shanghai_tz()).date() + timedelta(days=DAILY_WEATHER_HORIZON_DAYS)
    distant_days = []
    for day in itinerary.days:
        try:
            distant = date.fromisoformat(day.date) > cutoff
        except ValueError:
            continue
        if distant:
            distant_days.append(day)
            for item in day.items:
                if _SPECIFIC_WEATHER.search(item.title):
                    item.title = "活动安排（天气待核验）"
                    issues.append(
                        f"distant_weather: {day.date} 活动标题含未经确认的天气"
                    )
                if item.tips and _SPECIFIC_WEATHER.search(item.tips):
                    item.tips = "出发前查询目标日期天气，并按实际情况调整活动。"
                    issues.append(
                        f"distant_weather: {day.date} 活动提示含未经确认的天气"
                    )
            if day.weather and not (
                day.weather.source.tool == "open_meteo__weather_archive"
                and day.weather.temp_min is None
                and day.weather.temp_max is None
                and "历史" in day.weather.text
            ):
                day.weather = None
                issues.append(
                    f"distant_weather: {day.date} 逐日天气超出保守窗口，已移除"
                )
    if distant_days:
        lines = itinerary.answer.splitlines(keepends=True)
        if any(_SPECIFIC_WEATHER.search(line) for line in lines):
            itinerary.answer = "".join(_redact_weather_line(line) for line in lines)
            issues.append("distant_weather: 自然语言中的具体天气无法核验，已替换")
        for field in (itinerary.unconfirmed, itinerary.follow_up_questions):
            for index, value in enumerate(field):
                if _SPECIFIC_WEATHER.search(value):
                    field[index] = _WEATHER_UNCONFIRMED
                    issues.append(
                        "distant_weather: 补充说明中的具体天气无法核验，已替换"
                    )
    if any(issue.startswith("distant_weather:") for issue in issues):
        note = "远期逐日天气未确认；请临近出发时复查。"
        if note not in itinerary.unconfirmed:
            itinerary.unconfirmed.append(note)


def _redact_weather_line(line: str) -> str:
    if not _SPECIFIC_WEATHER.search(line):
        return line
    heading = re.match(r"^\s*(概览|交通方案|逐日安排|提醒与未确认项)[：:]", line)
    prefix = f"{heading.group(1)}：" if heading else ""
    return prefix + _WEATHER_UNCONFIRMED + ("\n" if line.endswith("\n") else "")
