"""Deterministic Markdown and iCalendar exports for saved itineraries."""

from __future__ import annotations

import hashlib
import html
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, timezone  # noqa: F401
from typing import Any

from agent.itinerary.time_slots import (
    activity_time_label,
    parse_time_range,
    shanghai_tz,
)
from agent.maps.navigation import (
    is_overseas_itinerary,
    place_link,
    resolved_place,
    route_link,
    valid_geo,
)

TZ = shanghai_tz()


@dataclass(frozen=True, slots=True)
class CalendarExport:
    content: str
    event_count: int
    warnings: tuple[str, ...] = ()


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        result = dump(mode="json")
        return result if isinstance(result, dict) else {}
    return {}


def _list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [_mapping(item) for item in value if _mapping(item)]


def _text(value: Any, fallback: str = "待确认") -> str:
    return value.strip() if isinstance(value, str) and value.strip() else fallback


def _itinerary_title(itinerary: dict[str, Any], request: dict[str, Any]) -> str:
    custom = itinerary.get("custom_title")
    if isinstance(custom, str) and custom.strip():
        return " ".join(custom.strip().splitlines())
    destination = _text(request.get("destination"), _text(itinerary.get("destination"), "旅行"))
    return f"{destination}旅行行程"


def _redact(value: str) -> str:
    from agent.security import redact_sensitive

    return redact_sensitive(value)


def _safe_number(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:g}"
    return "待确认"


def _format_cny_text(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:g} 元"
    return "待确认"


def _format_cny_symbol(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"¥{value:g}"
    return "待确认"


def _md(value: Any) -> str:
    text = _redact(str(value))
    return re.sub(r"([\\`*_{}\[\]()#+|<>!])", r"\\\1", text).replace("\r", "").replace("\n", "<br>")


def _source(source_value: Any) -> str:
    source = _mapping(source_value)
    if not source:
        return "来源：未提供"
    parts = [f"类型：{_text(source.get('kind'), '未知')}"]
    for field, label in (("tool", "工具"), ("note", "说明"), ("retrieved_at", "获取时间"), ("evidence_id", "证据"), ("source_url", "原始来源")):
        value = source.get(field)
        if value:
            parts.append(f"{label}：{value}")
    confidence = source.get("confidence")
    if isinstance(confidence, (float, int)) and not isinstance(confidence, bool):
        parts.append(f"置信度：{confidence:g}")
    return "来源：" + "；".join(_md(part) for part in parts)


def _quote_line(raw: dict[str, Any]) -> str:
    category = _text(raw.get("category"), "其他")
    status = raw.get("status")
    currency = _text(raw.get("currency"), "CNY")
    unit = _text(raw.get("unit"), "单位未提供")
    quantity = raw.get("quantity")
    unit_label = f"/{unit} × {_safe_number(quantity)}" if quantity is not None else f"/{unit}"
    if status == "exact" and raw.get("amount") is not None:
        price = f"{currency} {_safe_number(raw['amount'])}{unit_label}"
    elif status == "range" and raw.get("minimum") is not None and raw.get("maximum") is not None:
        price = f"{currency} {_safe_number(raw['minimum'])}–{_safe_number(raw['maximum'])}{unit_label}（区间参考）"
    else:
        price = "价格待确认（未提供报价）"
    qualifiers = []
    if raw.get("fetched_at"):
        qualifiers.append(f"查询时间：{raw['fetched_at']}")
    if raw.get("valid_until"):
        qualifiers.append(f"有效至：{raw['valid_until']}")
    if raw.get("travel_date"):
        qualifiers.append(f"适用日期：{raw['travel_date']}")
    if raw.get("tax_included") is not None:
        qualifiers.append("含税" if raw["tax_included"] else "税费未包含")
    if raw.get("stale"):
        qualifiers.append("报价已过有效期或标记为过期")
    if raw.get("provider_id"):
        qualifiers.append(f"来源：{raw['provider_id']}")
    if raw.get("source_url"):
        qualifiers.append(f"链接：{raw['source_url']}")
    if raw.get("evidence_id"):
        qualifiers.append(f"证据：{raw['evidence_id']}")
    if raw.get("note"):
        qualifiers.append(str(raw["note"]))
    return f"- {_md(category)}：{_md(price)}" + (f"；{'；'.join(_md(part) for part in qualifiers)}" if qualifiers else "")


def format_itinerary_markdown(run_value: Any, itinerary_value: Any, *, exported_at: str | None = None) -> str:
    """Serialize an already-saved run without querying tools or altering its answer."""
    run, itinerary = _mapping(run_value), _mapping(itinerary_value)
    request = _mapping(itinerary.get("request_summary"))
    exported_at = exported_at or datetime.now(TZ).isoformat(timespec="seconds")
    status = _text(run.get("status"), "未知")
    complete = status in {"finished", "submitted", "replayed"}
    title = _itinerary_title(itinerary, request)
    lines = [
        f"# {_md(title)}", "",
        f"- 结果状态：{'已完成' if complete else '部分结果'}（{_md(status)}）",
        f"- 运行编号：{_md(_text(run.get('run_id'), '未提供'))}",
        f"- 日期：{_md(_text(request.get('start_date')))} — {_md(_text(request.get('end_date')))}",
        f"- 出发地：{_md(_text(request.get('origin')))}",
        f"- 同行人数：{_safe_number(request.get('travelers'))}",
        f"- 导出时间：{_md(exported_at)}", "", "## 行程说明", "",
        _redact(str(itinerary.get("answer") or "暂无行程说明。")), "", "## 逐日安排",
    ]
    days = _list(itinerary.get("days"))
    for index, day in enumerate(days, 1):
        lines.extend(["", f"### {_md(_text(day.get('date'), f'第 {index} 天（日期待确认）'))}"])
        weather = _mapping(day.get("weather"))
        if weather:
            lines.extend([f"天气：{_md(_text(weather.get('text')))}；气温 {_safe_number(weather.get('temp_min'))}–{_safe_number(weather.get('temp_max'))} °C。", _source(weather.get("source"))])
        items = _list(day.get("items"))
        for item in items:
            duration = item.get("duration_min")
            duration_text = f"{_safe_number(duration)} 分钟" if duration is not None else "时长待确认"
            lines.extend([f"- {_md(activity_time_label(item))}：{_md(_text(item.get('title'), '未命名活动'))}（{_md(_text(item.get('kind'), '活动'))}；{duration_text}）", f"  {_source(item.get('source'))}"])
            if item.get("tips"):
                lines.append(f"  提示：{_md(item['tips'])}")
            item_url = place_link(itinerary, _text(item.get("title")), item.get("place_ids"))
            item_label = "在高德中查看地点" if item_url.startswith("https://uri.amap.com/") else "在地图中查看地点"
            lines.append(f"  [{item_label}]({item_url})")
    lines.extend(["", "## 交通"])
    transports = _list(itinerary.get("transport"))
    if not transports:
        lines.append("交通信息待确认。")
    for index, transport in enumerate(transports, 1):
        trans_url = route_link(itinerary, transport)
        trans_label = "在高德中查询本段交通" if trans_url.startswith("https://uri.amap.com/") else "在地图中查看本段路线"
        lines.append(f"[{trans_label}]({trans_url})")
        lines.extend(["", f"### 路段 {index}：{_md(_text(transport.get('from_name')))} → {_md(_text(transport.get('to_name')))}", f"方式：{_md(_text(transport.get('mode')))}；耗时：{_safe_number(transport.get('duration_min'))} 分钟；距离：{_safe_number(transport.get('distance_km'))} 公里。", _md(_text(transport.get("summary"), "路线说明待确认。")), _source(transport.get("source"))])
        if transport.get("status") == "self_arranged":
            lines.append(f"自行衔接；可用窗口：{_md(_text(transport.get('departure_window')))}（预留安排，非已核验耗时）。")
            if transport.get("arrival_deadline"):
                lines.append(f"到站截止：{_md(transport['arrival_deadline'])}。")
        for step in _list(transport.get("route_steps")):
            fare = f"{_safe_number(step.get('fare_cny'))} 元" if step.get("fare_cny") is not None else "费用待确认"
            lines.extend([f"- {_md(_text(step.get('time_window'), '时间待确认'))} {_md(_text(step.get('mode')))}：{_md(_text(step.get('from_name')))} → {_md(_text(step.get('to_name')))}；线路 {_md(_text(step.get('route_name')))}；耗时 {_safe_number(step.get('duration_min'))} 分钟；步行 {_safe_number(step.get('walk_min'))} 分钟；{fare}。", f"  {_md(_text(step.get('instruction'), '执行说明待确认'))}", f"  {_source(step.get('source'))}"])
        for step in _list(transport.get("alternatives")):
            fare = f"{_safe_number(step.get('fare_cny'))} 元" if step.get("fare_cny") is not None else "费用待确认"
            lines.extend([f"- 备选：{_md(_text(step.get('mode')))} {_md(_text(step.get('from_name')))} → {_md(_text(step.get('to_name')))}；{fare}。", f"  {_md(_text(step.get('instruction'), '执行说明待确认'))}", f"  {_source(step.get('source'))}"])
    manual = [a for a in _list(itinerary.get("advisories")) if a.get("code") == "local_transfer_manual_arrangement"
              and a.get("managed_by") == "manual_transfer_fallback"]
    for leg in manual:
        lines.extend(["", f"### {_md(_text(leg.get('date')))}：{_md(_text(leg.get('from_name')))} → {_md(_text(leg.get('to_name')))}｜自行安排",
                      _md(_text(leg.get("message"))), "路线、耗时与费用待确认；本段未核验。"])
    budget = _mapping(itinerary.get("budget_estimate"))
    partial = any(line.get("amount_cny") is None for line in _list(budget.get("breakdown")))
    lines.extend(["", "## 预算", f"{'已知部分合计' if partial else '参考总额'}：{_format_cny_text(budget.get('total_cny'))}。"])
    proofs = {a.get("line_id"): a for a in _list(itinerary.get("advisories"))
              if a.get("code") == "budget_line_provenance" and a.get("line_id")}
    for line in _list(budget.get("breakdown")):
        proof = proofs.get(line.get("id"), {})
        status = {"verified": "已核验报价", "planning_estimate": "规划估算", "user_provided": "用户提供，非核验报价", "unknown": "来源待确认"}.get(proof.get("status"), "来源待确认")
        lines.append(f"- {_md(_text(line.get('item'), '未命名项目'))}：{_format_cny_text(line.get('amount_cny'))}（{status}）")
        for field, label in (("calculation", "计算"), ("basis", "依据"), ("applies_to", "适用范围")):
            if proof.get(field):
                lines.append(f"  {label}：{_md(proof[field])}")
        lines.extend("  " + _source(source) for source in _list(proof.get("sources")))
    budget_disclosures = [a for a in _list(itinerary.get("advisories"))
                          if a.get("code") in {"budget_line_provenance", "budget_provenance_incomplete", "budget_exceeded"}]
    if budget_disclosures:
        lines.extend(["", "### 费用来源与计算依据"])
        lines.extend(f"- {_md(a['message'])}" for a in budget_disclosures if a.get("message"))
    quotes = _list(itinerary.get("travel_quotes"))
    lines.extend(["", "### 实时或区间报价"])
    lines.extend(_quote_line(quote) for quote in quotes) if quotes else lines.append("报价数据尚未提供；相关预算需待确认。")
    unconfirmed = itinerary.get("unconfirmed")
    lines.extend(["", "## 待确认事项"])
    if isinstance(unconfirmed, list) and unconfirmed:
        lines.extend(f"- {_md(item)}" for item in unconfirmed if isinstance(item, str))
    else:
        lines.append("暂无结构化待确认事项。")
    lines.extend(["", "## 来源与使用说明", "本文件依据当前已保存行程生成，未重新查询或补充外部资料。引用的工具、时间戳、证据编号及未确认状态按原记录保留。", ""])
    return "\n".join(lines)


def _ics_escape(value: str) -> str:
    return _redact(value).replace("\\", "\\\\").replace(";", r"\;").replace(",", r"\,").replace("\r\n", "\n").replace("\r", "\n").replace("\n", r"\n")


def _fold_ics_line(line: str) -> str:
    """Fold content lines at 75 UTF-8 octets (RFC 5545), continuation space included."""
    chunks: list[str] = []
    current = ""
    width = 0
    limit = 75
    for char in line:
        size = len(char.encode("utf-8"))
        if current and width + size > limit:
            chunks.append(current)
            current = " "
            width = 1
            limit = 75
        current += char
        width += size
    chunks.append(current)
    return "\r\n".join(chunks)


def _parse_day_date(day: dict[str, Any], index: int, request: dict[str, Any]) -> date | None:
    raw = day.get("date")
    try:
        if isinstance(raw, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            return date.fromisoformat(raw)
    except ValueError:
        return None
    raw_start = request.get("start_date")
    if isinstance(raw_start, str):
        try:
            start = date.fromisoformat(raw_start)
            raw_end = request.get("end_date")
            if raw_end:
                end = date.fromisoformat(raw_end)
                if start + timedelta(days=index) > end:
                    return None
            return start + timedelta(days=index)
        except ValueError:
            return None
    return None


def _parse_time_slot(raw: Any) -> tuple[time, time] | None:
    interval = parse_time_range(raw)
    if interval is None:
        return None
    return time(*divmod(interval[0], 60)), time(*divmod(interval[1], 60))


def format_itinerary_ics(run_value: Any, itinerary_value: Any, *, exported_at: datetime | None = None) -> CalendarExport:
    """Create dated events only where a real date and explicit valid time slot exist."""
    run, itinerary = _mapping(run_value), _mapping(itinerary_value)
    request = _mapping(itinerary.get("request_summary"))
    run_id = _text(run.get("run_id"), "local-run")
    exported_at = exported_at or datetime.now(TZ)
    if exported_at.tzinfo is None or exported_at.utcoffset() is None:
        exported_at = exported_at.replace(tzinfo=TZ)
    overseas = is_overseas_itinerary(itinerary)
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Travel Agent//Itinerary//ZH",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "X-WR-CALNAME:" + _ics_escape(_itinerary_title(itinerary, request)),
    ]
    if not overseas:
        lines.extend([
            "X-WR-TIMEZONE:Asia/Shanghai",
            "BEGIN:VTIMEZONE",
            "TZID:Asia/Shanghai",
            "BEGIN:STANDARD",
            "DTSTART:19700101T000000",
            "TZOFFSETFROM:+0800",
            "TZOFFSETTO:+0800",
            "TZNAME:CST",
            "END:STANDARD",
            "END:VTIMEZONE",
        ])
    count = 0
    warnings: list[str] = []
    if overseas:
        warnings.append("海外行程日历事件按目的地当地时间导出（未绑定固定时区），请在日历应用中确认当地时区。")
    days = _list(itinerary.get("days"))
    for day_index, day in enumerate(days):
        event_date = _parse_day_date(day, day_index, request)
        if event_date is None:
            if _list(day.get("items")):
                warnings.append(f"第 {day_index + 1} 天缺少可确认的实际日期，未创建日历事件。")
            continue
        for item_index, item in enumerate(_list(day.get("items"))):
            slot = _parse_time_slot(item.get("time_slot"))
            if slot is None:
                warnings.append(f"{_text(item.get('title'), '活动')}缺少明确开始和结束时间，未创建日历事件。")
                continue
            start_clock, end_clock = slot
            end_day = event_date + timedelta(days=1) if end_clock <= start_clock else event_date
            if overseas:
                # Overseas schedules use RFC 5545 floating local time rather than mislabeling Asia/Shanghai.
                start_dt = datetime.combine(event_date, start_clock)
                end_dt = datetime.combine(end_day, end_clock)
                dtstart_prop = f"DTSTART:{start_dt.strftime('%Y%m%dT%H%M%S')}"
                dtend_prop = f"DTEND:{end_dt.strftime('%Y%m%dT%H%M%S')}"
            else:
                start_dt = datetime.combine(event_date, start_clock, TZ)
                end_dt = datetime.combine(end_day, end_clock, TZ)
                dtstart_prop = f"DTSTART;TZID=Asia/Shanghai:{start_dt.strftime('%Y%m%dT%H%M%S')}"
                dtend_prop = f"DTEND;TZID=Asia/Shanghai:{end_dt.strftime('%Y%m%dT%H%M%S')}"
            stable_key = f"{run_id}:{day_index}:{item_index}"
            uid = hashlib.sha256(stable_key.encode("utf-8")).hexdigest() + "@travel-agent.local"
            description = str(item.get("tips") or "")
            from agent.itinerary.locks import is_time_locked

            fixed = is_time_locked(item)
            if not fixed:
                description = "建议安排，具体时刻可根据路况、排队及体力顺延；请保留真实班次和预约。\n" + description
            source = _mapping(item.get("source"))
            if source:
                description = (description + "\n" if description else "") + "来源：" + "；".join(str(source.get(key)) for key in ("tool", "retrieved_at", "evidence_id", "note") if source.get(key))
            title = _text(item.get("title"), "旅行活动")
            place = resolved_place(itinerary, title, item.get("place_ids"))
            location = place["name"] if place else title
            link = place_link(itinerary, title, item.get("place_ids"))
            lines.extend(["BEGIN:VEVENT", f"UID:{uid}", f"DTSTAMP:{exported_at.astimezone(UTC).strftime('%Y%m%dT%H%M%SZ')}", dtstart_prop, dtend_prop, "SUMMARY:" + _ics_escape(title), "DESCRIPTION:" + _ics_escape(description), "LOCATION:" + _ics_escape(location), "URL:" + link])
            lines.extend(["STATUS:CONFIRMED" if fixed else "STATUS:TENTATIVE", "TRANSP:OPAQUE" if fixed else "TRANSP:TRANSPARENT"])
            if valid_geo(place) and place.get("coordinate_system") == "WGS84":
                lines.append(f"GEO:{place['geo']['lat']};{place['geo']['lng']}")
            lines.extend(["BEGIN:VALARM", "TRIGGER:-PT15M", "ACTION:DISPLAY", "DESCRIPTION:" + _ics_escape(title), "END:VALARM", "END:VEVENT"])
            count += 1
    if count == 0:
        lines.append("X-TRAVEL-EXPORT-NOTICE:" + _ics_escape("缺少实际行程日期和明确时段，未生成日历事件。请补充日期及活动时间后再导出。"))
    lines.append("END:VCALENDAR")
    return CalendarExport("\r\n".join(_fold_ics_line(line) for line in lines) + "\r\n", count, tuple(warnings))


def format_booking_reminders_ics(
    run_value: Any,
    itinerary_value: Any,
    *,
    exported_at: datetime | None = None,
    include_itinerary: bool = False,
) -> CalendarExport:
    """Export advance ticket-release alarms (.ics) standalone or merged with itinerary events."""
    from agent.itinerary.domestic_rules import collect_booking_alerts

    run, itinerary = _mapping(run_value), _mapping(itinerary_value)
    request = _mapping(itinerary.get("request_summary"))
    run_id = _text(run.get("run_id"), "local-run")
    exported_at = exported_at or datetime.now(TZ)
    if exported_at.tzinfo is None or exported_at.utcoffset() is None:
        exported_at = exported_at.replace(tzinfo=TZ)

    base_lines: list[str] = []
    base_count = 0
    warnings: list[str] = []
    _shanghai_vtimezone = (
        "BEGIN:VTIMEZONE",
        "TZID:Asia/Shanghai",
        "BEGIN:STANDARD",
        "DTSTART:19700101T000000",
        "TZOFFSETFROM:+0800",
        "TZOFFSETTO:+0800",
        "TZNAME:CST",
        "END:STANDARD",
        "END:VTIMEZONE",
    )
    if include_itinerary:
        base = format_itinerary_ics(run, itinerary, exported_at=exported_at)
        raw_lines = base.content.replace("\r\n ", "").splitlines()
        base_lines = [line for line in raw_lines if line and line != "END:VCALENDAR"]
        base_count = base.event_count
        warnings.extend(base.warnings)
    else:
        base_lines = [
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "PRODID:-//Travel Agent//BookingReminders//ZH",
            "CALSCALE:GREGORIAN",
            "METHOD:PUBLISH",
            "X-WR-CALNAME:" + _ics_escape(f"{_itinerary_title(itinerary, request)} · 放票抢票提醒"),
            "X-WR-TIMEZONE:Asia/Shanghai",
            *_shanghai_vtimezone,
        ]

    alerts = collect_booking_alerts(itinerary, today=exported_at.date())
    added = 0
    for alert in alerts:
        raw_book_date = alert.get("book_on_date")
        if not isinstance(raw_book_date, str):
            continue
        try:
            book_date = date.fromisoformat(raw_book_date)
        except ValueError:
            continue
        hhmm = str(alert.get("release_time") or "09:00")
        try:
            hh, mm = map(int, hhmm.split(":", 1))
            clock = time(hh, mm)
        except ValueError:
            clock = time(9, 0)
        start_dt = datetime.combine(book_date, clock, TZ)
        end_dt = start_dt + timedelta(minutes=15)
        uid = hashlib.sha256(f"{run_id}:booking:{alert['id']}:{raw_book_date}".encode()).hexdigest() + "@travel-agent.local"
        summary = f"抢票预约：{alert['name']}（游览日 {alert['visit_date']}）"
        desc = f"官方渠道：{alert['channel']}。请提前准备好同行人身份证件并卡点提交预约。"
        if alert.get("closed_conflict"):
            desc = "⚠️ 该游览日存在常规闭馆冲突，请先调整游览日期后再预约。\n" + desc
        base_lines.extend([
            "BEGIN:VEVENT",
            f"UID:{uid}",
            f"DTSTAMP:{exported_at.astimezone(UTC).strftime('%Y%m%dT%H%M%SZ')}",
            f"DTSTART;TZID=Asia/Shanghai:{start_dt.strftime('%Y%m%dT%H%M%S')}",
            f"DTEND;TZID=Asia/Shanghai:{end_dt.strftime('%Y%m%dT%H%M%S')}",
            "SUMMARY:" + _ics_escape(summary),
            "DESCRIPTION:" + _ics_escape(desc),
            "LOCATION:" + _ics_escape(str(alert["channel"])),
            "STATUS:CONFIRMED",
            "TRANSP:OPAQUE",
            "BEGIN:VALARM",
            "TRIGGER:-PT60M",
            "ACTION:DISPLAY",
            "DESCRIPTION:" + _ics_escape(f"1小时后开放预约：{alert['name']}"),
            "END:VALARM",
            "BEGIN:VALARM",
            "TRIGGER:-PT15M",
            "ACTION:DISPLAY",
            "DESCRIPTION:" + _ics_escape(f"15分钟后开抢：{alert['name']}"),
            "END:VALARM",
            "END:VEVENT",
        ])
        added += 1

    if added > 0 and "TZID:Asia/Shanghai" not in base_lines:
        insert_idx = next(
            (idx for idx, line in enumerate(base_lines) if line == "BEGIN:VEVENT"),
            len(base_lines),
        )
        base_lines[insert_idx:insert_idx] = list(_shanghai_vtimezone)

    if base_count + added == 0:
        base_lines.append("X-TRAVEL-EXPORT-NOTICE:" + _ics_escape("当前行程暂无明确放票日期的预约提醒。"))
    base_lines.append("END:VCALENDAR")
    return CalendarExport(
        "\r\n".join(_fold_ics_line(line) for line in base_lines) + "\r\n",
        base_count + added,
        tuple(warnings),
    )


def _esc(value: Any) -> str:
    return html.escape(_redact(str(value)), quote=True)


def _safe_map_href(url: Any) -> str:
    text = str(url or "").strip()
    if text.startswith(("https://uri.amap.com/", "https://www.openstreetmap.org/")):
        return _esc(text)
    return ""


def _safe_amap_href(url: Any) -> str:
    text = str(url or "").strip()
    return _esc(text) if text.startswith("https://uri.amap.com/") else ""


def _source_text(source_value: Any) -> str:
    source = _mapping(source_value)
    if not source:
        return "来源：未提供"
    parts = [f"类型：{_text(source.get('kind'), '未知')}"]
    for field, label in (
        ("tool", "工具"),
        ("note", "说明"),
        ("retrieved_at", "获取时间"),
        ("evidence_id", "证据"),
    ):
        val = source.get(field)
        if val:
            parts.append(f"{label}：{val}")
    return "来源：" + "；".join(parts)


_OFFLINE_HTML_STYLE = """
:root{--ink:#19243b;--muted:#626474;--line:#dfe3ec;--bg:#fcfbf9;--card:#ffffff;--accent:#2458d3;--accent-soft:#eaf0ff;--blue:#315c73;--blue-soft:#e7eef0;--orange:#8a4b2d;--orange-soft:#f6e9df;--red:#a33e38;--red-soft:#f8e9e5;}
*{box-sizing:border-box}
body{margin:0;padding:24px 16px 48px;background:var(--bg);color:var(--ink);font:15px/1.7 "Segoe UI","Microsoft YaHei UI","PingFang SC",sans-serif}
.sheet{max-width:920px;margin:0 auto}
.hero{padding:22px 24px;border:1px solid var(--line);border-radius:16px;background:var(--card)}
.eyebrow{display:inline-block;padding:2px 10px;border-radius:999px;background:var(--accent-soft);color:var(--accent);font-size:12px;font-weight:600}
h1{margin:10px 0 8px;font-size:24px;line-height:1.35}
.meta{display:flex;flex-wrap:wrap;gap:8px 18px;color:var(--muted);font-size:13px;margin:0}
.print-tip{margin:12px 0 0;padding:8px 12px;border-radius:8px;background:var(--blue-soft);color:var(--blue);font-size:13px}
.days-nav{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0 0}
.days-nav a{display:inline-block;padding:5px 12px;border:1px solid var(--line);border-radius:999px;background:var(--bg);color:var(--accent);text-decoration:none;font-size:13px;font-weight:600}
section{margin-top:20px;padding:18px 22px;border:1px solid var(--line);border-radius:14px;background:var(--card)}
h2{margin:0 0 12px;padding-bottom:8px;border-bottom:1px solid var(--line);color:var(--accent);font-size:18px}
.day-head{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px}
.day-head h3{margin:0;font-size:17px}
.weather-pill{padding:3px 10px;border-radius:999px;background:var(--blue-soft);color:var(--blue);font-size:12px;font-weight:600}
.weather-pill.is-rainy{background:var(--orange-soft);color:var(--orange)}
.item-list{list-style:none;margin:0;padding:0;display:grid;gap:10px}
.item-card{padding:12px 14px;border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:10px;background:var(--bg)}
.item-top{display:flex;flex-wrap:wrap;gap:8px;align-items:baseline}
.time-tag{color:var(--accent);font-weight:600;font-size:13px;font-variant-numeric:tabular-nums}
.lock-pill{padding:1px 7px;border-radius:999px;background:var(--orange-soft);color:var(--orange);font-size:11px;font-weight:600}
.item-meta{margin:4px 0 0;color:var(--muted);font-size:13px}
.nav-link{display:inline-block;margin-top:5px;color:var(--accent);font-size:13px;text-decoration:underline}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{padding:9px 10px;border:1px solid var(--line);text-align:left;vertical-align:top}
th{background:var(--accent-soft);color:var(--ink);font-weight:600}
.unconfirmed-box{border-color:#ebdab7;background:#fffbf2}
.unconfirmed-box h2{color:var(--orange)}
.note{color:var(--muted);font-size:13px;margin:6px 0 0}
@media (max-width:640px){body{padding:12px 10px 32px}.hero,section{padding:14px}table,thead,tbody,th,td,tr{display:block}thead{display:none}tr{margin-bottom:10px;border:1px solid var(--line);border-radius:8px;padding:6px}td{border:0;padding:4px 6px}}
@media print{body{padding:0;background:#fff}.print-tip,.days-nav{display:none}section{break-inside:avoid;box-shadow:none}}
""".strip()


def format_itinerary_html(run_value: Any, itinerary_value: Any, *, exported_at: str | None = None) -> str:
    """Render an already-saved run into a standalone offline HTML travel handbook."""
    from agent.itinerary.locks import is_time_locked

    _ = run_value
    itinerary = _mapping(itinerary_value)
    request = _mapping(itinerary.get("request_summary"))
    exported_at = exported_at or datetime.now(TZ).isoformat(timespec="seconds")
    page_title = _itinerary_title(itinerary, request)
    days = _list(itinerary.get("days"))
    nav_links = "".join(
        f'<a href="#day-{idx}">第 {idx} 天 · {_esc(_text(day.get("date"), f"Day {idx}"))}</a>'
        for idx, day in enumerate(days, 1)
    )

    transport_rows: list[str] = []
    for transport in _list(itinerary.get("transport")):
        route_url = route_link(itinerary, transport)
        route_href = _safe_map_href(route_url)
        route_label = "在高德中查看路线" if route_url.startswith("https://uri.amap.com/") else "在地图中查看路线"
        link_html = f'<br><a class="nav-link" href="{route_href}">{route_label}</a>' if route_href else ""
        dur = transport.get("duration_min")
        dur_text = f"{_safe_number(dur)} 分钟" if dur is not None else "耗时待确认"
        fare = transport.get("fare_cny")
        fare_text = f" · ¥{_safe_number(fare)}" if fare is not None else ""
        transport_rows.append(
            "<tr>"
            f"<td>{_esc(_text(transport.get('from_name')))} → {_esc(_text(transport.get('to_name')))}</td>"
            f"<td>{_esc(_text(transport.get('mode')))}</td>"
            f"<td>{_esc(dur_text + fare_text)}</td>"
            f"<td>{_esc(_text(transport.get('summary'), '待确认'))}"
            f"<div class=\"note\">{_esc(_source_text(transport.get('source')))}</div>{link_html}</td>"
            "</tr>"
        )
    for leg in [
        a
        for a in _list(itinerary.get("advisories"))
        if a.get("code") == "local_transfer_manual_arrangement" and a.get("managed_by") == "manual_transfer_fallback"
    ]:
        transport_rows.append(
            "<tr>"
            f"<td>{_esc(_text(leg.get('from_name')))} → {_esc(_text(leg.get('to_name')))}</td>"
            "<td>自行安排</td>"
            "<td>耗时待确认</td>"
            f"<td>{_esc(_text(leg.get('message')))}</td>"
            "</tr>"
        )
    transport_body = "".join(transport_rows) or '<tr><td colspan="4">交通信息待确认。</td></tr>'

    day_sections: list[str] = []
    for idx, day in enumerate(days, 1):
        weather = _mapping(day.get("weather"))
        w_text = _text(weather.get("text"), "天气待查")
        t_min, t_max = _safe_number(weather.get("temp_min")), _safe_number(weather.get("temp_max"))
        is_rain = bool(re.search(r"雨|雪|雷|暴雨|阵雨|台风|冰雹", w_text))
        weather_cls = "weather-pill is-rainy" if is_rain else "weather-pill"
        rain_note = " · 注意降雨与室内备选" if is_rain else ""
        item_cards: list[str] = []
        for item in _list(day.get("items")):
            title = _text(item.get("title"), "未命名活动")
            lock_html = '<span class="lock-pill">已锁定</span>' if is_time_locked(item) else ""
            duration = item.get("duration_min")
            dur_str = f" · 约 {_safe_number(duration)} 分钟" if duration is not None else ""
            tips_html = f"<p class=\"item-meta\">{_esc(item['tips'])}</p>" if item.get("tips") else ""
            place_url = place_link(itinerary, title, item.get("place_ids"))
            href = _safe_map_href(place_url)
            nav_label = "在高德中查看地点" if place_url.startswith("https://uri.amap.com/") else "在地图中查看地点"
            nav_html = f'<a class="nav-link" href="{href}">{nav_label}</a>' if href else ""
            item_cards.append(
                "<li class=\"item-card\">"
                "<div class=\"item-top\">"
                f"<span class=\"time-tag\">{_esc(activity_time_label(item))}</span>"
                f"<strong>{_esc(title)}</strong>{lock_html}"
                f"<span class=\"note\">{_esc(_text(item.get('kind'), '活动') + dur_str)}</span>"
                "</div>"
                f"{tips_html}"
                f"<div class=\"item-meta\">{_esc(_source_text(item.get('source')))}</div>"
                f"{nav_html}</li>"
            )
        day_sections.append(
            f"<section id=\"day-{idx}\">"
            "<div class=\"day-head\">"
            f"<h3>第 {idx} 天 · {_esc(_text(day.get('date'), '日期待确认'))}</h3>"
            f"<span class=\"{weather_cls}\">{_esc(w_text)}（{_esc(t_min)}–{_esc(t_max)} °C）{_esc(rain_note)}</span>"
            "</div>"
            f"<ul class=\"item-list\">{''.join(item_cards) or '<li>当日暂无活动。</li>'}</ul>"
            "</section>"
        )

    budget = _mapping(itinerary.get("budget_estimate"))
    proofs = {
        a.get("line_id"): a
        for a in _list(itinerary.get("advisories"))
        if a.get("code") == "budget_line_provenance" and a.get("line_id")
    }
    budget_rows: list[str] = []
    for line in _list(budget.get("breakdown")):
        proof = proofs.get(line.get("id"), {})
        p_label = {
            "verified": "已核验报价",
            "planning_estimate": "规划估算",
            "user_provided": "用户提供",
            "unknown": "来源待确认",
        }.get(proof.get("status"), "来源待确认")
        basis_bits = [str(proof.get(k)) for k in ("calculation", "basis", "applies_to") if proof.get(k)]
        budget_rows.append(
            "<tr>"
            f"<td>{_esc(_text(line.get('item'), '未命名项目'))}</td>"
            f"<td>{_esc(_format_cny_symbol(line.get('amount_cny')))}</td>"
            f"<td>{_esc(p_label)}</td>"
            f"<td>{_esc('；'.join(basis_bits) or _text(line.get('basis'), '待补充'))}</td>"
            "</tr>"
        )
    budget_body = "".join(budget_rows) or '<tr><td colspan="4">预算明细待确认。</td></tr>'

    unconfirmed = [item for item in (itinerary.get("unconfirmed") or []) if isinstance(item, str) and item.strip()]
    unconfirmed_html = "".join(f"<li>{_esc(item)}</li>" for item in unconfirmed) or "<li>暂无结构化待确认事项。</li>"
    nav_block = f'<nav class="days-nav" aria-label="日期跳转">{nav_links}</nav>' if nav_links else ""

    return (
        "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        f"<title>{_esc(page_title)} · 离线旅行行程单</title>"
        f"<style>{_OFFLINE_HTML_STYLE}</style></head><body><main class=\"sheet\">"
        "<header class=\"hero\">"
        "<span class=\"eyebrow\">离线便携行程单</span>"
        f"<h1>{_esc(page_title)}</h1>"
        "<p class=\"meta\">"
        f"<span>日期：{_esc(_text(request.get('start_date')))} — {_esc(_text(request.get('end_date')))}</span>"
        f"<span>出发地：{_esc(_text(request.get('origin')))}</span>"
        f"<span>同行人数：{_esc(_safe_number(request.get('travelers')))}</span>"
        f"<span>参考预算：{_esc(_format_cny_symbol(budget.get('total_cny')))}</span>"
        f"<span>导出：{_esc(exported_at)}</span>"
        "</p>"
        "<p class=\"print-tip\">提示：本 HTML 文件完全离线可用，无外链依赖；可通过浏览器菜单「打印 / 共享 → 另存为 PDF」。</p>"
        f"{nav_block}"
        "</header>"
        "<section><h2>行程说明</h2>"
        f"<p>{_esc(_text(itinerary.get('answer'), '暂无行程说明。'))}</p></section>"
        "<section><h2>交通与接驳</h2>"
        f"<table><thead><tr><th>起终点</th><th>方式</th><th>耗时/费用</th><th>详情与来源</th></tr></thead>"
        f"<tbody>{transport_body}</tbody></table></section>"
        f"{''.join(day_sections)}"
        f"<section><h2>预算参考（合计 {_esc(_format_cny_symbol(budget.get('total_cny')))}）</h2>"
        "<table><thead><tr><th>项目</th><th>金额</th><th>口径</th><th>计算依据</th></tr></thead>"
        f"<tbody>{budget_body}</tbody></table></section>"
        f"<section class=\"unconfirmed-box\"><h2>待确认事项</h2><ul>{unconfirmed_html}</ul></section>"
        "<section><h2>来源与免责声明</h2>"
        "<p class=\"note\">本离线文档依据当前已保存行程生成，引用的工具、证据编号及未确认状态按原记录保留，出行前请复核实时票务、天气与景区开放公告。</p>"
        "</section></main></body></html>"
    )
