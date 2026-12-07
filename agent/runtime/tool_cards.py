"""Sanitized group-chat persona metadata, tool cards, provenance linking, and diffs."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from agent.integrations.content import decode_search_data, search_card_items
from agent.itinerary.evidence import _amap_artifact, _rail_result_rows
from agent.planning.intent import parse_intent, parse_rail_station_preferences

_TRAIN_CODE_RE = re.compile(r"(?<![A-Z0-9])([GDKTZCS]\d{1,5})(?!\d)", re.IGNORECASE)
_COORD_PAIR_RE = re.compile(r"^-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?$")


def _safe_http_url(raw: Any) -> str:
    url = str(raw or "").strip()
    if url[:7].lower() == "http://" or url[:8].lower() == "https://":
        return url
    return ""

_TOOL_PERSONAS: tuple[tuple[str, str], ...] = (
    ("rail__", "12306"),
    ("data__amap_", "高德地图"),
    ("osm__", "高德地图"),
    ("rednote__", "小红书"),
    ("data__diandian_", "点点"),
    ("data__guide_search", "攻略搜索"),
    ("data__flyai_", "飞猪旅行"),
    ("open_meteo__", "气象"),
    ("data__flight_", "航班查询"),
    ("rollinggo__", "住宿查询"),
    ("data__hotel_", "住宿查询"),
    ("data__attraction_", "门票查询"),
    ("local__validate_itinerary", "校验器"),
    ("local__submit_answer", "校验器"),
    ("local__revise_answer", "校验器"),
)


def tool_persona(name: str | None) -> str:
    """Return the group-chat speaker name for a runtime tool."""
    if not name:
        return "资料服务"
    for prefix, persona in _TOOL_PERSONAS:
        if name == prefix or name.startswith(prefix):
            return persona
    return "资料服务"


def _parse_args_dict(args: Any) -> dict[str, Any]:
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            return {}
    return {}


def _safe_place_label(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text or _COORD_PAIR_RE.fullmatch(text):
        return ""
    return text[:60]


def build_tool_call_summary(name: str | None, args: Any = None) -> str:
    """Build a concise, non-sensitive handoff description for a tool call."""
    params = _parse_args_dict(args)
    if name == "rail__get-tickets":
        day = str(params.get("date") or "").strip()
        from_st = _safe_place_label(params.get("fromStation") or params.get("from_station"))
        to_st = _safe_place_label(params.get("toStation") or params.get("to_station"))
        route = f"{from_st}→{to_st}" if from_st and to_st else "目标站对"
        prefix = f"{day} " if day else ""
        return f"查 {prefix}{route} 车次、时刻与票价"
    if name in {"data__amap_route", "osm__route_details"}:
        from_name = _safe_place_label(params.get("origin_name") or params.get("from_name") or params.get("origin"))
        to_name = _safe_place_label(params.get("destination_name") or params.get("to_name") or params.get("destination"))
        mode_map = {"walking": "步行", "transit": "公共交通", "driving": "驾车"}
        mode = mode_map.get(str(params.get("mode") or "").lower(), "")
        route = f"{from_name}→{to_name}" if from_name and to_name else "接驳路线"
        return f"查 {route}{f'（{mode}）' if mode else ''}路线与耗时"
    if name in {"data__amap_geocode", "osm__geocode"}:
        place = _safe_place_label(params.get("address") or params.get("query") or params.get("name"))
        city = _safe_place_label(params.get("city"))
        target = f"{city} {place}".strip() if city and place and city not in place else (place or city or "目标地点")
        return f"定位 {target}"
    if name == "rednote__search_notes":
        kw = _safe_place_label(params.get("keywords") or params.get("keyword") or params.get("query"))
        return f"搜「{kw}」攻略笔记" if kw else "搜索小红书旅行攻略"
    if name == "rednote__get_note_content":
        return "读取小红书笔记正文与实用细节"
    if name and name.startswith("open_meteo__"):
        place = _safe_place_label(params.get("name") or params.get("city"))
        day = str(params.get("date") or params.get("start_date") or "").strip()
        hint = " ".join(part for part in (place, day) if part)
        return f"查 {hint} 天气预报" if hint else "查询出行日期天气预报"
    if name == "data__diandian_ask":
        return "向点点了解当地玩法与避坑提示"
    if name == "data__guide_search":
        kw = _safe_place_label(params.get("query") or params.get("destination"))
        return f"搜索「{kw}」公开攻略与百科参考" if kw else "搜索目的地公开攻略与游玩推荐"
    if name == "data__flyai_flights":
        orig = _safe_place_label(params.get("origin")) or "出发地"
        dest = _safe_place_label(params.get("destination")) or "目的地"
        day = str(params.get("dep_date") or "").strip()
        return f"查 {day + ' ' if day else ''}{orig}→{dest} 实时机票"
    if name == "data__flyai_hotels":
        dest = _safe_place_label(params.get("destination")) or "目的地"
        poi = _safe_place_label(params.get("poi_name"))
        return f"查 {dest}{poi + '附近' if poi else ''}酒店与参考房价"
    if name == "data__flyai_poi":
        city = _safe_place_label(params.get("city")) or "目的地"
        kw = _safe_place_label(params.get("keyword"))
        return f"查 {city}{kw or '景区与门票'}信息"
    if name == "data__amap_poi_search":
        city = _safe_place_label(params.get("city"))
        kw = _safe_place_label(params.get("keywords"))
        target = " ".join(part for part in (city, kw) if part)
        return f"检索 {target} 真实景点/地标候选" if target else "检索目的地真实景点候选"
    if name in {"local__submit_answer", "local__revise_answer", "local__validate_itinerary"}:
        return "提交当前行程进行结构、证据与预算核验"
    return f"调用 {tool_persona(name)} 核验资料"


def synthesize_call_reasoning(calls: list[dict[str, Any]]) -> str:
    """Generate a factual planning rationale for fast tool-calling steps without model thinking."""
    parts: list[str] = []
    seen_personas: set[str] = set()
    has_rail = False
    has_route = False
    for call in calls:
        fn = (call or {}).get("function") or {}
        name = str(fn.get("name") or "")
        if not name or name in {"local__submit_answer", "local__revise_answer", "local__validate_itinerary"}:
            continue
        persona = tool_persona(name)
        summary = build_tool_call_summary(name, fn.get("arguments"))
        if name.startswith("rail__"):
            has_rail = True
        if "route" in name:
            has_route = True
        if persona not in seen_personas:
            seen_personas.add(persona)
            parts.append(f"@{persona} {summary}")
    if not parts:
        return ""
    if has_rail and not has_route:
        return f"先向 12306 核查车次与到达站，拿到具体车次后再确认市内接驳。本步：{parts[0]}。"
    if len(parts) == 1:
        return f"本步先执行 {parts[0]}，核验基础事实后再整理行程。"
    return "本步并行核验多项信息：" + "；".join(parts[:3]) + "。"


def _call_dict_payload(call: dict[str, Any]) -> dict[str, Any]:
    fn = (call or {}).get("function") or {}
    parsed = _parse_args_dict(fn.get("arguments"))
    return parsed


def synthesize_itinerary_reasoning(query: str, calls: list[dict[str, Any]]) -> str:
    """Summarize factual constraints & draft shape for deterministic itinerary steps."""
    submit_args: dict[str, Any] = {}
    for call in calls:
        fn = (call or {}).get("function") or {}
        name = str(fn.get("name") or "")
        if name in {"local__submit_answer", "local__revise_answer"}:
            submit_args = _call_dict_payload(call)
            break
    if not submit_args:
        return ""

    slots = parse_intent(query or "")
    station_prefs = parse_rail_station_preferences(query or "")
    summary_req = submit_args.get("request_summary") if isinstance(submit_args.get("request_summary"), dict) else {}
    destination = str(summary_req.get("destination") or slots.get("destination") or "").strip()

    days_list = submit_args.get("days") if isinstance(submit_args.get("days"), list) else []
    days_count = len(days_list) or slots.get("days")
    sight_names: list[str] = []
    for day in days_list:
        if not isinstance(day, dict):
            continue
        for entry in day.get("sights") or []:
            if isinstance(entry, dict) and str(entry.get("name") or "").strip():
                sight_names.append(str(entry["name"]).strip())
        for item in day.get("items") or []:
            if isinstance(item, dict) and item.get("kind") in {"attraction", "activity"}:
                title = str(item.get("title") or "").strip()
                if title:
                    sight_names.append(title)
    sight_names = list(dict.fromkeys(sight_names))

    constraints: list[str] = []
    if station_prefs.get("outbound_from"):
        constraints.append(f"去程{station_prefs['outbound_from']}站出发")
    if station_prefs.get("outbound_to"):
        constraints.append(f"去程到达{station_prefs['outbound_to']}站")
    if station_prefs.get("return_from"):
        constraints.append(f"返程{station_prefs['return_from']}站出发")
    if station_prefs.get("return_to"):
        constraints.append(f"返程到达{station_prefs['return_to']}站")
    budget_val = slots.get("budget_cny") or summary_req.get("budget_cny")
    if isinstance(budget_val, (int, float)) and not isinstance(budget_val, bool):
        constraints.append(f"预算上限 ¥{int(budget_val) if float(budget_val).is_integer() else budget_val:g}")

    head = "已结合已核验的车次、天气与坐标资料"
    trip_desc = f"整理{f'「{destination}」' if destination else ''}{f'{days_count}日' if days_count else ''}行程草案"
    sights_part = f"（涵盖{'、'.join(sight_names[:4])}）" if sight_names else ""
    constraint_part = f"，重点落实{'、'.join(constraints)}" if constraints else ""
    return f"{head}{trip_desc}{sights_part}{constraint_part}，并提交本地一致性与证据校验。"


def _pick_rail_price(row: dict[str, Any], price_columns: list[str] | None = None) -> tuple[str, float | None]:
    prices = row.get("prices")
    preferred_order = ("二等座", "硬座", "一等座", "无座", "商务座", "硬卧", "软卧")
    if isinstance(prices, list):
        by_seat: dict[str, float] = {}
        for item in prices:
            if isinstance(item, dict):
                seat = str(item.get("seat_name") or item.get("seat") or "").strip()
                raw_price = item.get("price")
                if seat and isinstance(raw_price, (int, float)) and not isinstance(raw_price, bool) and raw_price > 0:
                    by_seat.setdefault(seat, float(raw_price))
            elif isinstance(item, (list, tuple)) and price_columns:
                # Compact row format stores seat price list aligned with price_columns.
                break
        for seat in preferred_order:
            if seat in by_seat:
                return seat, by_seat[seat]
        if by_seat:
            seat, fare = next(iter(by_seat.items()))
            return seat, fare
    return "二等座", None


def _expand_compact_rail_rows(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict) and isinstance(data.get("columns"), list) and isinstance(data.get("rows"), list):
        cols = [str(c) for c in data["columns"]]
        p_cols = [str(c) for c in data.get("price_columns") or []]
        expanded: list[dict[str, Any]] = []
        for raw_row in data["rows"]:
            if not isinstance(raw_row, (list, tuple)):
                continue
            item = {cols[idx]: raw_row[idx] for idx in range(min(len(cols), len(raw_row)))}
            prices_val = item.get("prices")
            if isinstance(prices_val, list) and p_cols and prices_val and isinstance(prices_val[0], (list, tuple)):
                item["prices"] = [
                    {p_cols[i]: entry[i] for i in range(min(len(p_cols), len(entry)))}
                    for entry in prices_val
                    if isinstance(entry, (list, tuple))
                ]
            expanded.append(item)
        return expanded
    return []


def _format_fare(fare: float | None) -> str:
    if fare is None:
        return ""
    if float(fare).is_integer():
        return f"¥{int(fare)}/人"
    return f"¥{fare:g}/人"


def _build_rail_card(args: dict[str, Any], envelope_obj: dict[str, Any]) -> dict[str, Any] | None:
    rows = _rail_result_rows(envelope_obj) or _expand_compact_rail_rows(envelope_obj.get("data"))
    if not rows:
        return None
    items: list[dict[str, Any]] = []
    for index, row in enumerate(rows[:15]):
        if not isinstance(row, dict):
            continue
        code = str(row.get("start_train_code") or row.get("train_code") or "").strip().upper()
        from_st = str(row.get("from_station") or "").strip()
        to_st = str(row.get("to_station") or "").strip()
        dep = str(row.get("start_time") or "").strip()
        arr = str(row.get("arrive_time") or "").strip()
        duration = str(row.get("lishi") or "").strip()
        day = str(row.get("start_date") or args.get("date") or "").strip()
        if not code or not from_st or not to_st:
            continue
        seat, fare = _pick_rail_price(row)
        price_str = _format_fare(fare)
        meta_parts = [part for part in (duration, seat) if part]
        items.append({
            "id": f"train-{index}-{code}",
            "title": code,
            "subtitle": f"{from_st} {dep} 至 {to_st} {arr}".strip(),
            "meta": " · ".join(meta_parts),
            "price": price_str,
            "train_code": code,
            "from_station": from_st,
            "to_station": to_st,
            "depart_time": dep,
            "arrive_time": arr,
            "date": day,
            "seat": seat,
            **({"fare_cny": fare} if fare is not None else {}),
        })
    if not items:
        return None
    first = items[0]
    lead = f"{first['title']}，{first['subtitle']}"
    if first.get("price"):
        lead += f"，{first.get('seat', '二等座')} {first['price']}"
    headline = f"共 {len(rows)} 趟可选车次（首推参考：{lead}）"
    return {
        "card_type": "rail",
        "persona": "12306",
        "headline": headline,
        "total_count": len(rows),
        "replyable": True,
        "items": items,
    }


def _to_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            return None
        try:
            num = float(cleaned)
        except ValueError:
            return None
        return num if math.isfinite(num) else None
    return None


def _transit_line_summary(route: dict[str, Any], idx: int) -> str:
    explicit = str(route.get("summary") or route.get("route_name") or "").strip()
    if explicit:
        return explicit[:80]
    line_names: list[str] = []
    for seg in route.get("segments") or []:
        if not isinstance(seg, dict):
            continue
        for bus in seg.get("buslines") or []:
            if not isinstance(bus, dict):
                continue
            raw_name = str(bus.get("name") or "").strip()
            if raw_name:
                short = re.sub(r"\([^)]*\)\s*$", "", raw_name).strip() or raw_name
                if short not in line_names:
                    line_names.append(short)
    if line_names:
        return " → ".join(line_names[:3])[:80]
    return f"方案 {idx + 1}"


def _build_amap_route_card(
    args: dict[str, Any], data: Any, envelope_obj: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            data = None
    routes = data.get("routes") if isinstance(data, dict) else None
    if not (isinstance(routes, list) and routes) and isinstance(envelope_obj, dict):
        ref = (envelope_obj.get("meta") or {}).get("ref")
        if isinstance(ref, str) and ref.startswith("artifact://"):
            raw_art = _amap_artifact(ref)
            if raw_art:
                try:
                    loaded = json.loads(raw_art)
                except ValueError:
                    loaded = None
                if isinstance(loaded, dict):
                    unwrapped = loaded.get("data") if isinstance(loaded.get("data"), dict) else loaded
                    if isinstance(unwrapped, dict) and isinstance(unwrapped.get("routes"), list):
                        data = unwrapped
                        routes = unwrapped.get("routes")
    if not isinstance(data, dict):
        return None
    if not isinstance(routes, list) or not routes:
        return None
    origin = _safe_place_label(args.get("origin_name") or args.get("from_name") or data.get("origin_name")) or "出发点"
    dest = _safe_place_label(args.get("destination_name") or args.get("to_name") or data.get("destination_name")) or "目的地"
    mode_labels = {"walking": "步行", "transit": "公共交通", "driving": "驾车"}
    mode = mode_labels.get(str(data.get("mode") or args.get("mode") or "").lower(), "推荐路线")
    items: list[dict[str, Any]] = []
    for idx, route in enumerate(routes[:4]):
        if not isinstance(route, dict):
            continue
        duration_s = _to_finite_float(route.get("duration_s"))
        distance_m = _to_finite_float(route.get("distance_m"))
        fare_num = _to_finite_float(route.get("fare_cny"))
        dur_text = f"约 {max(1, round(duration_s / 60))} 分钟" if duration_s is not None else ""
        dist_text = (
            f"{distance_m / 1000:.1f} 公里"
            if distance_m is not None and distance_m >= 1000
            else f"{round(distance_m)} 米"
            if distance_m is not None
            else ""
        )
        price_str = _format_fare(fare_num) if fare_num is not None and fare_num > 0 else ("免费" if fare_num == 0 else "")
        line_name = _transit_line_summary(route, idx)
        meta = " · ".join(part for part in (dur_text, dist_text) if part)
        items.append({
            "id": f"route-{idx}",
            "title": line_name,
            "subtitle": f"{origin} → {dest}",
            "meta": f"{mode} · {meta}".strip(" ·"),
            "price": price_str,
        })
    if not items:
        return None
    top = items[0]
    price_part = f" · {top['price']}" if top.get("price") else ""
    headline = f"{origin} → {dest}：{top['meta']}{price_part}"
    return {
        "card_type": "route",
        "persona": "高德地图",
        "headline": headline,
        "total_count": len(routes),
        "replyable": True,
        "items": items,
    }


def _build_amap_geocode_card(args: dict[str, Any], data: Any) -> dict[str, Any] | None:
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return None
    item = data[0] if isinstance(data, list) and data else data
    if not isinstance(item, dict):
        return None
    name = _safe_place_label(item.get("name") or args.get("address") or args.get("name"))
    addr = _safe_place_label(item.get("formatted_address") or item.get("address"))
    city = _safe_place_label(item.get("city") or item.get("adname") or args.get("city"))
    if not name and not addr:
        return None
    title = name or addr
    subtitle = " · ".join(part for part in (city, addr if addr != title else "") if part)
    item_entry: dict[str, Any] = {
        "id": "place-0",
        "title": title,
        "subtitle": subtitle or "已确认位置坐标",
        "meta": "高德地点核验",
    }
    parsed_geo = _geo_to_lat_lng(item.get("location") or item.get("geo"))
    if parsed_geo is not None:
        item_entry["geo"] = {"lat": parsed_geo[0], "lng": parsed_geo[1]}
    return {
        "card_type": "place",
        "persona": "高德地图",
        "headline": f"已定位：{title}{f'（{subtitle}）' if subtitle else ''}",
        "total_count": 1,
        "replyable": True,
        "items": [item_entry],
    }


def _extract_rednote_tags(card: dict[str, Any], raw_desc: str) -> list[str]:
    tags: list[str] = []
    raw_tags = card.get("tags") or card.get("tag_list")
    if isinstance(raw_tags, list):
        for tag in raw_tags:
            label = str(tag.get("name") or tag.get("title") or "" if isinstance(tag, dict) else tag or "").strip().lstrip("#")
            if label and label not in tags:
                tags.append(label)
    for match in re.finditer(r"#([^\s#\[\],，。；;!！?？]{2,20})", raw_desc or ""):
        label = match.group(1).strip()
        if label and label not in tags:
            tags.append(label)
    return tags[:4]


def _format_rednote_desc(raw_desc: str) -> tuple[str, str]:
    """Return (single_line_preview, formatted_multiline_detail) without noisy control chars."""
    text = str(raw_desc or "").replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ").strip()
    if not text:
        return "", ""
    lines = [re.sub(r" +", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    formatted = "\n".join(lines)
    # Strip pure leading hashtag header line for concise single-line preview when body exists.
    body_lines = [line for line in lines if re.sub(r"#[^\s#]+\s*", "", line).strip()]
    single_line = " ".join(body_lines or lines)
    single_line = re.sub(r"\s+", " ", single_line).strip()
    return single_line, formatted


def _build_rednote_card(args: dict[str, Any], data: Any) -> dict[str, Any] | None:
    decoded = decode_search_data(data)
    raw_items = search_card_items(decoded)
    items: list[dict[str, Any]] = []
    for idx, card in enumerate(raw_items[:6]):
        if not isinstance(card, dict):
            continue
        nested_card = card.get("note_card") if isinstance(card.get("note_card"), dict) else {}
        nested_user = card.get("user") if isinstance(card.get("user"), dict) else {}
        raw_desc = ""
        for field in (
            card.get("desc"),
            card.get("description"),
            card.get("snippet"),
            card.get("summary"),
            card.get("content"),
            card.get("excerpt"),
            card.get("text"),
            nested_card.get("desc"),
        ):
            if isinstance(field, str) and field.strip():
                raw_desc = field.strip()
                break
        preview_line, detail_text = _format_rednote_desc(raw_desc)
        raw_title = str(card.get("title") or card.get("name") or nested_card.get("display_title") or "").strip()
        title = raw_title or (re.split(r"[\n。！？!?]", preview_line, maxsplit=1)[0].strip()[:48] if preview_line else "")
        if not title:
            continue
        url = _safe_http_url(card.get("url") or card.get("link") or card.get("note_url"))
        author = str(
            card.get("author")
            or card.get("nickname")
            or card.get("user_name")
            or nested_user.get("nickname")
            or ""
        ).strip()
        likes = card.get("liked_count") or card.get("likes")
        collects = card.get("collected_count") or card.get("collects")
        comments = card.get("comment_count") or card.get("comments")
        tags = _extract_rednote_tags(card, raw_desc)

        meta_parts: list[str] = []
        if author:
            meta_parts.append(f"@{author[:24]}")
        if isinstance(likes, (int, str)) and str(likes).strip():
            meta_parts.append(f"赞 {str(likes).strip()}")
        if isinstance(collects, (int, str)) and str(collects).strip():
            meta_parts.append(f"藏 {str(collects).strip()}")
        if isinstance(comments, (int, str)) and str(comments).strip():
            meta_parts.append(f"评 {str(comments).strip()}")

        if preview_line:
            subtitle = preview_line[:130] + ("…" if len(preview_line) > 130 else "")
        elif tags:
            subtitle = " ".join(f"#{tag}" for tag in tags)
        elif author:
            subtitle = f"@{author[:24]}（搜索接口未返回正文摘要，点击链接可查看原笔记）"
        else:
            subtitle = "搜索接口未返回正文摘要（点击右上链接可查看原笔记）"

        entry: dict[str, Any] = {
            "id": f"note-{idx}",
            "title": title[:120],
            "subtitle": subtitle,
            **({"detail": detail_text[:650] + ("…" if len(detail_text) > 650 else "")} if detail_text else {}),
            **({"meta": " · ".join(meta_parts)} if meta_parts else {}),
            **({"url": url} if url else {}),
        }
        items.append(entry)
    if not items:
        return None
    kw = _safe_place_label(args.get("keywords") or args.get("keyword") or args.get("query"))
    headline = (
        f"找到 {len(raw_items)} 篇{f'「{kw}」' if kw else ''}笔记，推荐“{items[0]['title']}”等"
    )
    return {
        "card_type": "rednote",
        "persona": "小红书",
        "headline": headline,
        "total_count": len(raw_items),
        "replyable": True,
        "items": items,
    }


def _build_weather_card(args: dict[str, Any], data: Any) -> dict[str, Any] | None:
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return None
    if not isinstance(data, dict):
        return None
    daily = data.get("daily")
    items: list[dict[str, Any]] = []
    if isinstance(daily, dict) and isinstance(daily.get("time"), list):
        times = daily.get("time") or []
        tmax = daily.get("temperature_2m_max") or []
        tmin = daily.get("temperature_2m_min") or []
        for idx, day in enumerate(times[:5]):
            hi = tmax[idx] if idx < len(tmax) else None
            lo = tmin[idx] if idx < len(tmin) else None
            temp = f"{lo}~{hi}°C" if lo is not None and hi is not None else ""
            items.append({
                "id": f"weather-{idx}",
                "title": str(day),
                "subtitle": temp or "预报已获取",
                "meta": "Open-Meteo",
            })
    if not items:
        return None
    city = _safe_place_label(args.get("name") or args.get("city")) or "目的地"
    return {
        "card_type": "weather",
        "persona": "气象",
        "headline": f"{city}天气（{items[0]['title']}）：{items[0]['subtitle']}",
        "total_count": len(items),
        "replyable": True,
        "items": items,
    }


def _split_diandian_sections(text: str) -> list[str]:
    """Extract readable bullet/paragraph sections from a Diandian answer for preview & multi-select."""
    raw_lines = [line.strip() for line in re.split(r"\r?\n+", text or "") if line.strip()]
    sections: list[str] = []
    current = ""
    bullet_start = re.compile(r"^(?:(?:\d+[.、)）])|[-*•]|\*{2}|#{1,4}\s)")
    for line in raw_lines:
        clean_line = re.sub(r"[*_`#>]+", "", line).strip()
        if not clean_line:
            continue
        is_new_item = bool(bullet_start.match(line))
        if not current:
            current = clean_line
        elif is_new_item or len(current) > 220:
            if len(current) >= 10:
                sections.append(current)
            current = clean_line
        else:
            current = f"{current} {clean_line}".strip()
    if current and len(current) >= 10:
        sections.append(current)
    if len(sections) <= 1 and len(text) > 180:
        clauses = [re.sub(r"\s+", " ", part).strip() for part in re.split(r"(?<=[。！？；])\s*", text) if len(part.strip()) >= 12]
        if len(clauses) >= 2:
            return clauses[:5]
    return sections[:5]


def _build_diandian_card(data: Any) -> dict[str, Any] | None:
    if isinstance(data, str):
        text = data.strip()
        sources: list[Any] = []
    elif isinstance(data, dict):
        text = str(data.get("answer") or data.get("summary") or data.get("content") or "").strip()
        sources = data.get("sources") if isinstance(data.get("sources"), list) else []
    else:
        text = ""
        sources = []
    if not text:
        return None
    clean_full = re.sub(r"\r\n?", "\n", re.sub(r"[*_`#>]+", "", text)).strip()
    excerpt = re.sub(r"\s+", " ", clean_full)[:180]
    sections = _split_diandian_sections(text)
    items: list[dict[str, Any]] = []
    if len(sections) >= 2:
        for idx, section in enumerate(sections):
            clean_sec = re.sub(r"^(?:\d+[.、)）]\s*|[-•]\s*)", "", section).strip()
            head = re.split(r"[：:，,—-]", clean_sec, maxsplit=1)[0].strip() or clean_sec
            title = head[:44] + ("…" if len(head) > 44 else "")
            sub = re.sub(r"\s+", " ", clean_sec)[:130] + ("…" if len(clean_sec) > 130 else "")
            items.append({
                "id": f"diandian-{idx}",
                "title": title,
                "subtitle": sub,
                "detail": clean_sec[:480],
                "meta": f"点点建议 {idx + 1}",
            })
    else:
        items.append({
            "id": "diandian-0",
            "title": "当地建议摘要",
            "subtitle": excerpt,
            "detail": clean_full[:900],
            "meta": "点点当地攻略",
        })
    for src_idx, src in enumerate(sources[:3]):
        if not isinstance(src, dict):
            continue
        src_title = str(src.get("title") or "").strip()
        src_url = _safe_http_url(src.get("url"))
        if not src_title:
            continue
        items.append({
            "id": f"diandian-src-{src_idx}",
            "title": src_title[:80],
            "subtitle": "点点参考的小红书原笔记（点击链接可查看详细图文）",
            "meta": "参考来源",
            **({"url": src_url} if src_url else {}),
        })
    return {
        "card_type": "diandian",
        "persona": "点点",
        "headline": excerpt,
        "total_count": len(items),
        "replyable": True,
        "items": items,
    }


def _build_amap_poi_card(args: dict[str, Any], data: Any) -> dict[str, Any] | None:
    if not isinstance(data, list) or not data:
        return None
    city = _safe_place_label(args.get("city")) or "目的地"
    kw = _safe_place_label(args.get("keywords")) or "热门景点"
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(data[:6]):
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        district = str(row.get("district") or "").strip()
        address = str(row.get("address") or "").strip()
        rating = str(row.get("rating") or "").strip()
        sub_parts = [p for p in (district, address) if p]
        meta_parts = [f"评分 {rating}" if rating else "", "高德 POI"]
        loc_parts = str(row.get("location") or "").split(",", 1)
        geo = None
        if len(loc_parts) == 2:
            try:
                geo = {"lng": float(loc_parts[0]), "lat": float(loc_parts[1])}
            except ValueError:
                geo = None
        items.append({
            "id": f"amap-poi-{idx}",
            "title": name[:48],
            "subtitle": " · ".join(sub_parts)[:110] or f"{city}真实地标",
            "meta": " · ".join(p for p in meta_parts if p),
            **({"geo": geo} if geo is not None else {}),
        })
    if not items:
        return None
    return {
        "card_type": "place",
        "persona": "高德地图",
        "headline": f"{city} · {kw}：{items[0]['title']} 等 {len(items)} 处",
        "total_count": len(items),
        "replyable": True,
        "items": items,
    }


def _build_guide_search_card(args: dict[str, Any], data: Any) -> dict[str, Any] | None:
    parsed = decode_search_data(data)
    if not isinstance(parsed, dict):
        return None
    raw_items = parsed.get("items") if isinstance(parsed.get("items"), list) else []
    backend_label = str(parsed.get("backend_label") or "公开攻略").strip()
    answer = str(parsed.get("answer") or "").strip()
    dest = _safe_place_label(parsed.get("destination") or args.get("destination") or args.get("query")) or "目的地"
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_items[:6]):
        if not isinstance(row, dict):
            continue
        title = str(row.get("title") or "").strip()
        if not title:
            continue
        snippet = str(row.get("snippet") or "").strip()
        url = str(row.get("url") or "").strip()
        source_name = str(row.get("source_name") or backend_label).strip()
        items.append({
            "id": f"guide-{idx}",
            "title": title[:60],
            "subtitle": snippet[:130] or f"来自 {source_name}",
            "detail": snippet[:480] or title,
            "meta": source_name[:28],
            **({"url": url} if url.startswith(("https://", "http://")) else {}),
        })
    if not items and not answer:
        return None
    if not items and answer:
        items.append({
            "id": "guide-0",
            "title": f"{dest} 公开攻略摘要",
            "subtitle": re.sub(r"\s+", " ", answer)[:130],
            "detail": answer[:480],
            "meta": backend_label[:28],
        })
    return {
        "card_type": "guide",
        "persona": "攻略搜索",
        "headline": f"{dest}公开攻略：{items[0]['title']}（{backend_label}）",
        "total_count": len(items),
        "replyable": True,
        "items": items,
    }


def _build_flyai_flight_card(args: dict[str, Any], data: Any) -> dict[str, Any] | None:
    parsed = decode_search_data(data)
    if not isinstance(parsed, dict):
        return None
    rows = parsed.get("flights") if isinstance(parsed.get("flights"), list) else []
    if not rows:
        return None
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(rows[:6]):
        if not isinstance(row, dict):
            continue
        fno = str(row.get("flight_no") or "航班").strip()
        airline = str(row.get("airline") or "").strip()
        dep_t = str(row.get("dep_time") or "").strip()
        arr_t = str(row.get("arr_time") or "").strip()
        dep_ap = str(row.get("dep_airport") or "").strip()
        arr_ap = str(row.get("arr_airport") or "").strip()
        dur = row.get("duration_min")
        dur_str = f"{int(dur) // 60}小时{int(dur) % 60:02d}分" if isinstance(dur, (int, float)) and dur > 0 else ""
        price = row.get("price_cny")
        tags = [str(t) for t in (row.get("tags") or []) if t]
        items.append({
            "id": f"flyai-flight-{idx}",
            "title": f"{airline} {fno}".strip(),
            "subtitle": f"{dep_ap} {dep_t} → {arr_ap} {arr_t}".strip(),
            "meta": " · ".join(p for p in (dur_str, str(row.get("cabin") or ""), *tags[:1]) if p),
            **({"price": f"¥{int(price) if float(price).is_integer() else price}"} if isinstance(price, (int, float)) else {}),
            **({"url": safe_url} if (safe_url := _safe_http_url(row.get("url"))) else {}),
        })
    if not items:
        return None
    orig = _safe_place_label(parsed.get("origin") or args.get("origin")) or "出发地"
    dest = _safe_place_label(parsed.get("destination") or args.get("destination")) or "目的地"
    return {
        "card_type": "flight",
        "persona": "飞猪旅行",
        "headline": f"{orig} → {dest} 实时机票：共 {len(items)} 班（最低 {items[0].get('price') or '待查'}）",
        "total_count": len(items),
        "replyable": True,
        "items": items,
    }


def _build_flyai_hotel_card(args: dict[str, Any], data: Any) -> dict[str, Any] | None:
    parsed = decode_search_data(data)
    if not isinstance(parsed, dict):
        return None
    rows = parsed.get("hotels") if isinstance(parsed.get("hotels"), list) else []
    if not rows:
        return None
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(rows[:6]):
        if not isinstance(row, dict) or not row.get("name"):
            continue
        price = row.get("price_cny")
        star = str(row.get("star") or "").strip()
        nearby = str(row.get("nearby_poi") or "").strip()
        address = str(row.get("address") or "").strip()
        sub = " · ".join(p for p in (nearby, address) if p)
        items.append({
            "id": f"flyai-hotel-{idx}",
            "title": str(row["name"])[:56],
            "subtitle": sub[:110] or "飞猪实时可查酒店",
            "meta": " · ".join(p for p in (star, "飞猪 FlyAI") if p),
            **({"price": f"¥{int(price) if float(price).is_integer() else price}/晚"} if isinstance(price, (int, float)) else {}),
            **({"geo": row["geo"]} if isinstance(row.get("geo"), dict) else {}),
            **({"url": safe_url} if (safe_url := _safe_http_url(row.get("url"))) else {}),
        })
    if not items:
        return None
    dest = _safe_place_label(parsed.get("destination") or args.get("destination")) or "目的地"
    poi = _safe_place_label(parsed.get("poi_name") or args.get("poi_name"))
    return {
        "card_type": "hotel",
        "persona": "飞猪旅行",
        "headline": f"{dest}{poi + '周边' if poi else ''}酒店：{items[0]['title']} 等 {len(items)} 家",
        "total_count": len(items),
        "replyable": True,
        "items": items,
    }


def _build_flyai_poi_card(args: dict[str, Any], data: Any) -> dict[str, Any] | None:
    parsed = decode_search_data(data)
    if not isinstance(parsed, dict):
        return None
    rows = parsed.get("pois") if isinstance(parsed.get("pois"), list) else []
    if not rows:
        return None
    items: list[dict[str, Any]] = []
    for idx, row in enumerate(rows[:6]):
        if not isinstance(row, dict) or not row.get("name"):
            continue
        price = row.get("price_cny")
        items.append({
            "id": f"flyai-poi-{idx}",
            "title": str(row["name"])[:48],
            "subtitle": str(row.get("address") or row.get("summary") or "")[:110],
            "detail": str(row.get("summary") or "")[:240],
            "meta": " · ".join(p for p in (str(row.get("category") or ""), str(row.get("level") or ""), "飞猪景点") if p),
            **({"price": f"¥{int(price) if float(price).is_integer() else price}"} if isinstance(price, (int, float)) else {}),
            **({"url": safe_url} if (safe_url := _safe_http_url(row.get("url"))) else {}),
        })
    if not items:
        return None
    city = _safe_place_label(parsed.get("city") or args.get("city")) or "目的地"
    return {
        "card_type": "place",
        "persona": "飞猪旅行",
        "headline": f"{city}景点与门票：{items[0]['title']} 等 {len(items)} 处",
        "total_count": len(items),
        "replyable": True,
        "items": items,
    }


_CARD_QUOTED_PLACE_RE = re.compile(r"[「“\"《【]([^」”\"》】]{2,20})[」”\"》】]")
_CARD_PLACE_SUFFIX_RE = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9·]{2,14}?"
    r"(?:博物馆|纪念馆|美术馆|风景区|旅游区|动物园|植物园|水族馆|游乐园|公园|广场|"
    r"老街|古镇|古街|步行街|夜市|早市|菜市场|市场|书店|咖啡馆|咖啡|茶馆|茶室|面馆|"
    r"饭店|餐馆|餐厅|酒楼|菜馆|火锅|烧烤|小吃店|寺|庙|塔|桥|湖|山|园|巷|街|路|馆|阁|祠|堂|坊|里))"
)
_CARD_PLACE_STOPWORDS = frozenset({
    "攻略", "游玩攻略", "旅游攻略", "避坑攻略", "美食推荐", "本地推荐", "小红书",
    "当地建议摘要", "参考来源", "酒店", "高铁", "火车", "地铁", "路线", "打卡", "笔记",
})


def _haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> int:
    """Return great-circle distance in whole meters between two WGS/GCJ coordinates."""
    r = 6_371_000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return max(0, round(2.0 * r * math.asin(min(1.0, math.sqrt(a)))))


def _geo_to_lat_lng(geo: Any) -> tuple[float, float] | None:
    if isinstance(geo, dict):
        raw_lat = geo.get("lat") if geo.get("lat") is not None else geo.get("latitude")
        raw_lng = geo.get("lng") if geo.get("lng") is not None else geo.get("longitude")
        try:
            lat = float(raw_lat)
            lng = float(raw_lng)
        except (TypeError, ValueError):
            return None
        if -90 <= lat <= 90 and -180 <= lng <= 180 and (lat != 0 or lng != 0):
            return (lat, lng)
        return None
    if isinstance(geo, str) and _COORD_PAIR_RE.match(geo.strip()):
        lng_s, lat_s = (part.strip() for part in geo.strip().split(",", 1))
        try:
            lng, lat = float(lng_s), float(lat_s)
        except ValueError:
            return None
        if -90 <= lat <= 90 and -180 <= lng <= 180 and (lat != 0 or lng != 0):
            return (lat, lng)
    return None


def _clean_anchor_title(title: str) -> str:
    text = re.sub(r"^(?:前往|到达|游览|打卡|晚餐与返回|返回|入住)\s*", "", str(title or "")).strip()
    text = re.sub(r"[（(][^（）()]*[）)]$", "", text).strip()
    return text


def extract_itinerary_anchors(itinerary: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Extract day-indexed geocoded itinerary stops for route proximity scoring."""
    if not isinstance(itinerary, dict):
        return []
    places_by_id: dict[str, tuple[float, float]] = {}
    places_by_name: dict[str, tuple[float, float]] = {}
    for row in itinerary.get("map_places") or []:
        if not isinstance(row, dict):
            continue
        coords = _geo_to_lat_lng(row.get("geo") or row.get("location"))
        if coords is None:
            continue
        pid = str(row.get("id") or "").strip()
        if pid:
            places_by_id[pid] = coords
        for label_key in ("name", "query_name"):
            label = _safe_place_label(row.get(label_key))
            if label:
                places_by_name[label.casefold()] = coords

    anchors: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()
    for day_idx, day in enumerate(itinerary.get("days") or []):
        if not isinstance(day, dict):
            continue
        for item in day.get("items") or []:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "").lower()
            if kind in {"transport", "transit", "commute", "rail", "flight"}:
                continue
            title = _clean_anchor_title(str(item.get("title") or ""))
            if not title or "自选" in title:
                continue
            coords = _geo_to_lat_lng(item.get("geo"))
            if coords is None:
                for pid in item.get("place_ids") or []:
                    if isinstance(pid, str) and pid in places_by_id:
                        coords = places_by_id[pid]
                        break
            if coords is None:
                coords = places_by_name.get(title.casefold())
            if coords is None:
                continue
            key = (day_idx, title)
            if key in seen:
                continue
            seen.add(key)
            anchors.append({
                "day_index": day_idx,
                "name": title,
                "lat": coords[0],
                "lng": coords[1],
            })
    return anchors


def extract_card_place_candidate(
    title: str,
    subtitle: str = "",
    detail: str = "",
) -> str:
    """Extract the most likely concrete POI/restaurant name from a card entry."""
    raw_title = str(title or "").strip()
    blob = f"{raw_title} {subtitle} {detail}".strip()
    if raw_title and raw_title not in _CARD_PLACE_STOPWORDS:
        for match in _CARD_QUOTED_PLACE_RE.finditer(raw_title):
            cand = match.group(1).strip()
            if 2 <= len(cand) <= 18 and cand not in _CARD_PLACE_STOPWORDS:
                return cand
        if len(raw_title) <= 14 and not re.search(r"[，,。！？!\s]|攻略|指南|合集|总结|清单|分享", raw_title):
            return raw_title
    for text in (raw_title, blob):
        for match in _CARD_QUOTED_PLACE_RE.finditer(text):
            cand = match.group(1).strip()
            if 2 <= len(cand) <= 18 and cand not in _CARD_PLACE_STOPWORDS:
                return cand
        for match in _CARD_PLACE_SUFFIX_RE.finditer(text):
            cand = match.group(1).strip()
            if 2 <= len(cand) <= 16 and cand not in _CARD_PLACE_STOPWORDS:
                return cand
    return ""


def _proximity_payload(day_index: int, anchor_name: str, distance_m: int) -> dict[str, Any]:
    dist_str = f"{distance_m}m" if distance_m < 1000 else f"{distance_m / 1000:.1f}km"
    if distance_m <= 1200:
        tier = "on_route"
        label = (
            f"就在 Day {day_index + 1} {anchor_name} 附近 · 顺路"
            if distance_m < 80
            else f"距 Day {day_index + 1} {anchor_name} {dist_str} · 顺路"
        )
    elif distance_m <= 3000:
        tier = "nearby"
        label = f"距 Day {day_index + 1} {anchor_name} {dist_str} · 较近"
    else:
        tier = "detour"
        label = f"距 Day {day_index + 1} {anchor_name} {dist_str} · 偏离主线"
    return {
        "day_index": day_index,
        "anchor_name": anchor_name,
        "distance_m": distance_m,
        "tier": tier,
        "label": label,
    }


def compute_item_route_proximity(
    item_text: str,
    itinerary: dict[str, Any] | None,
    *,
    item_geo: Any = None,
    known_geos: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any] | None:
    """Score one candidate spot against itinerary stops to flag on-route vs detour items."""
    anchors = extract_itinerary_anchors(itinerary)
    if not anchors:
        return None
    coords = _geo_to_lat_lng(item_geo)
    if coords is None and known_geos:
        cand = extract_card_place_candidate(item_text)
        for key in (cand, item_text.strip()):
            if key and key in known_geos:
                coords = known_geos[key]
                break
        if coords is None:
            low_blob = item_text.casefold()
            for name, pos in known_geos.items():
                if name and len(name) >= 2 and name.casefold() in low_blob:
                    coords = pos
                    break
    if coords is None and isinstance(itinerary, dict):
        low_blob = item_text.casefold()
        for row in itinerary.get("map_places") or []:
            if not isinstance(row, dict):
                continue
            r_name = _safe_place_label(row.get("name") or row.get("query_name"))
            if r_name and len(r_name) >= 2 and r_name.casefold() in low_blob:
                coords = _geo_to_lat_lng(row.get("geo") or row.get("location"))
                if coords is not None:
                    break
    if coords is not None:
        best: tuple[int, dict[str, Any]] | None = None
        for anchor in anchors:
            dist = _haversine_m(coords[0], coords[1], anchor["lat"], anchor["lng"])
            if best is None or dist < best[0]:
                best = (dist, anchor)
        if best is not None:
            return _proximity_payload(best[1]["day_index"], best[1]["name"], best[0])
    # Fallback: item explicitly mentions an anchored stop by name (e.g. "西湖边早茶").
    for anchor in anchors:
        a_name = str(anchor["name"])
        if len(a_name) >= 2 and a_name in item_text:
            return _proximity_payload(anchor["day_index"], a_name, 50)
    return None


def annotate_tool_card_proximity(
    card: dict[str, Any] | None,
    itinerary: dict[str, Any] | None,
    *,
    known_geos: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any] | None:
    """Attach `proximity` badges onto eligible items of a rednote/diandian/place card."""
    if not isinstance(card, dict) or not isinstance(itinerary, dict):
        return card
    if card.get("card_type") not in {"rednote", "diandian", "place"}:
        return card
    items = card.get("items")
    if not isinstance(items, list):
        return card
    for item in items:
        if not isinstance(item, dict) or isinstance(item.get("proximity"), dict):
            continue
        title = str(item.get("title") or "")
        subtitle = str(item.get("subtitle") or "")
        detail = str(item.get("detail") or "")
        prox = compute_item_route_proximity(
            f"{title} {subtitle} {detail}".strip(),
            itinerary,
            item_geo=item.get("geo"),
            known_geos=known_geos,
        )
        if prox is not None:
            item["proximity"] = prox
    return card


def build_tool_result_card(
    name: str | None, args: Any, envelope_obj: dict[str, Any]
) -> dict[str, Any] | None:
    """Build a sanitized tool result card for browser group-chat rendering."""
    if not isinstance(envelope_obj, dict) or envelope_obj.get("ok") is not True:
        return None
    parsed_args = _parse_args_dict(args)
    data = envelope_obj.get("data")
    card: dict[str, Any] | None = None
    if name == "rail__get-tickets":
        card = _build_rail_card(parsed_args, envelope_obj)
    elif name in {"data__amap_route", "osm__route_details"}:
        card = _build_amap_route_card(parsed_args, data, envelope_obj)
    elif name in {"data__amap_geocode", "osm__geocode"}:
        card = _build_amap_geocode_card(parsed_args, data)
    elif name == "data__amap_poi_search":
        card = _build_amap_poi_card(parsed_args, data)
    elif name == "data__guide_search":
        card = _build_guide_search_card(parsed_args, data)
    elif name == "data__flyai_flights":
        card = _build_flyai_flight_card(parsed_args, data)
    elif name == "data__flyai_hotels":
        card = _build_flyai_hotel_card(parsed_args, data)
    elif name == "data__flyai_poi":
        card = _build_flyai_poi_card(parsed_args, data)
    elif name == "rednote__search_notes":
        card = _build_rednote_card(parsed_args, data)
    elif name and name.startswith("open_meteo__"):
        card = _build_weather_card(parsed_args, data)
    elif name == "data__diandian_ask":
        card = _build_diandian_card(data)
    if card is not None and card.get("card_type") in {"rednote", "diandian", "place", "guide", "hotel"}:
        from agent.runtime.finalization import active_previous_itinerary

        prev_itin = active_previous_itinerary.get()
        if isinstance(prev_itin, dict):
            annotate_tool_card_proximity(card, prev_itin)
    return card


_HIGHLIGHT_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_HIGHLIGHT_MD_RE = re.compile(r"[*`#>_~]+")
_HIGHLIGHT_QUOTED_RE = re.compile(r"[「“\"《]([^」”\"》]{2,20})[」”\"》]")
_HIGHLIGHT_FOOD_RE = re.compile(
    r"餐馆|餐厅|茶馆|评弹|美食|小吃|面馆|小笼|鳜鱼|松鹤楼|得月楼|咖啡|甜品|酒楼|老字号|早茶|午饭|晚饭"
)
_HIGHLIGHT_BOOKING_RE = re.compile(r"预约|门票|免票|售罄|闭馆|周一|提前订|抢票|实名")
_HIGHLIGHT_TIP_RE = re.compile(r"避坑|注意|别去|不要|谨慎|排队|踩雷|骗|黑车|收费|错峰")


def _clean_highlight_text(raw: Any) -> str:
    text = _HIGHLIGHT_URL_RE.sub("", str(raw or ""))
    text = _HIGHLIGHT_MD_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip(" \t•·-—、，,。")
    return text


def _classify_highlight_category(text: str) -> str:
    if _HIGHLIGHT_BOOKING_RE.search(text):
        return "booking"
    if _HIGHLIGHT_TIP_RE.search(text):
        return "tip"
    if _HIGHLIGHT_FOOD_RE.search(text):
        return "food"
    return "spot"


def extract_guide_highlights(
    persona: str,
    tool_name: str,
    call_id: str,
    tool_card: dict[str, Any] | None,
    env: dict[str, Any],
) -> list[dict[str, Any]]:
    """Deterministically extract up to 4 sanitized guide highlights without LLM calls."""
    if not isinstance(env, dict) or env.get("ok") is not True:
        return []
    highlights: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    if persona in {"小红书", "攻略搜索"} or tool_name in {"rednote__search_notes", "data__guide_search"}:
        items = (tool_card or {}).get("items") or []
        for idx, item in enumerate(items[:4]):
            if not isinstance(item, dict):
                continue
            title = _clean_highlight_text(item.get("title"))
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)
            meta = _clean_highlight_text(item.get("subtitle") or item.get("meta") or "")
            combined = f"{title} {meta}".strip()
            category = _classify_highlight_category(combined)
            quoted = _HIGHLIGHT_QUOTED_RE.search(combined)
            adopt_label = ""
            if quoted:
                adopt_label = quoted.group(1).strip()
            elif category in {"food", "spot"}:
                stripped_label = re.sub(
                    r"(?:苏州|杭州|当地)?(?:必去|打卡|避坑|详细|超全)?(?:攻略|笔记|指南|合集|推荐)$",
                    "",
                    title,
                ).strip(" ：:·—-")
                adopt_label = (stripped_label or title)[:20]
            highlights.append({
                "id": f"hl_{call_id}_{idx}",
                "call_id": call_id,
                "persona": persona or "攻略搜索",
                "category": category,
                "title": title[:36],
                "summary": (meta or title)[:110],
                "adoptable": category in {"food", "spot"} and bool(adopt_label),
                "adopt_label": adopt_label,
            })
        return highlights

    data = env.get("data")
    if isinstance(data, str):
        raw_text = data
    elif isinstance(data, dict):
        raw_text = str(data.get("answer") or data.get("summary") or data.get("content") or "")
    else:
        raw_text = ""
    if not raw_text and isinstance(tool_card, dict):
        raw_text = str(tool_card.get("headline") or "")
    raw_lines = [
        _clean_highlight_text(re.sub(r"^[\d.、\-*•]+", "", part))
        for part in re.split(r"[\r\n]+|(?<=[。；！？])", raw_text)
    ]
    candidates = [line for line in raw_lines if len(line) >= 6]
    for idx, line in enumerate(candidates[:4]):
        short_title = re.split(r"[，,：:]", line, maxsplit=1)[0].strip() or line
        title = short_title[:36]
        if title in seen_titles:
            continue
        seen_titles.add(title)
        category = _classify_highlight_category(line)
        quoted = _HIGHLIGHT_QUOTED_RE.search(line)
        adopt_label = quoted.group(1).strip() if quoted else ""
        highlights.append({
            "id": f"hl_{call_id}_{idx}",
            "call_id": call_id,
            "persona": persona or "点点",
            "category": category,
            "title": title,
            "summary": line[:110],
            "adoptable": category in {"food", "spot"} and bool(adopt_label),
            "adopt_label": adopt_label,
        })
    return highlights


def _collect_source_ids(source: Any, adopted: list[str], verified: list[str]) -> None:
    if not isinstance(source, dict):
        return
    ev = source.get("evidence_id")
    if isinstance(ev, str) and ev.strip():
        eid = ev.strip()
        if eid not in adopted:
            adopted.append(eid)
        if source.get("kind") == "tool" and eid not in verified:
            verified.append(eid)


def extract_adopted_provenance(itinerary_raw: dict[str, Any] | None) -> dict[str, Any]:
    """Collect evidence IDs and train selections adopted inside the validated itinerary."""
    adopted: list[str] = []
    verified: list[str] = []
    trains: list[dict[str, Any]] = []
    if not isinstance(itinerary_raw, dict):
        return {"adopted_call_ids": adopted, "verified_call_ids": verified, "adopted_trains": trains}

    for leg in itinerary_raw.get("transport") or []:
        if not isinstance(leg, dict):
            continue
        _collect_source_ids(leg.get("source"), adopted, verified)
        for step in leg.get("route_steps") or []:
            if isinstance(step, dict):
                _collect_source_ids(step.get("source"), adopted, verified)
        for alt in leg.get("alternatives") or []:
            if isinstance(alt, dict):
                _collect_source_ids(alt.get("source"), adopted, verified)
        summary_text = " ".join(
            str(v or "")
            for v in (
                leg.get("mode"),
                leg.get("summary"),
                *((step.get("route_name"), step.get("instruction")) for step in (leg.get("route_steps") or []) if isinstance(step, dict)),
            )
        )
        codes = _TRAIN_CODE_RE.findall(summary_text)
        source = leg.get("source") if isinstance(leg.get("source"), dict) else {}
        if codes or any(word in str(leg.get("mode") or "") for word in ("高铁", "动车", "铁路", "火车", "rail")):
            trains.append({
                "train_code": codes[0].upper() if codes else "",
                "from_name": str(leg.get("from_name") or ""),
                "to_name": str(leg.get("to_name") or ""),
                "departure_window": str(leg.get("departure_window") or ""),
                "fare_cny": leg.get("fare_cny"),
                "evidence_id": source.get("evidence_id") if isinstance(source.get("evidence_id"), str) else "",
            })

    for row in itinerary_raw.get("transport_coverage") or []:
        if isinstance(row, dict) and isinstance(row.get("evidence_id"), str) and row["evidence_id"].strip():
            eid = row["evidence_id"].strip()
            if eid not in adopted:
                adopted.append(eid)
            if row.get("status") == "verified" and eid not in verified:
                verified.append(eid)

    for day in itinerary_raw.get("days") or []:
        if not isinstance(day, dict):
            continue
        if isinstance(day.get("weather"), dict):
            _collect_source_ids(day["weather"].get("source"), adopted, verified)
        for item in day.get("items") or []:
            if isinstance(item, dict):
                _collect_source_ids(item.get("source"), adopted, verified)

    for place in itinerary_raw.get("map_places") or []:
        if isinstance(place, dict):
            _collect_source_ids(place.get("source"), adopted, verified)
            if isinstance(place.get("evidence_id"), str) and place["evidence_id"].strip():
                eid = place["evidence_id"].strip()
                if eid not in adopted:
                    adopted.append(eid)
                if eid not in verified:
                    verified.append(eid)

    for quote in itinerary_raw.get("travel_quotes") or []:
        if isinstance(quote, dict) and isinstance(quote.get("evidence_id"), str) and quote["evidence_id"].strip():
            eid = quote["evidence_id"].strip()
            if eid not in adopted:
                adopted.append(eid)
            if quote.get("status") != "unknown" and eid not in verified:
                verified.append(eid)

    for ref in itinerary_raw.get("inspiration_refs") or []:
        if isinstance(ref, dict):
            for key in ("call_id", "evidence_id"):
                val = ref.get(key)
                if isinstance(val, str) and val.strip() and val.strip() not in adopted:
                    adopted.append(val.strip())

    for line in (itinerary_raw.get("budget_estimate") or {}).get("breakdown") or []:
        if isinstance(line, dict):
            for src in line.get("sources") or []:
                _collect_source_ids(src, adopted, verified)

    return {
        "adopted_call_ids": adopted,
        "verified_call_ids": verified,
        "adopted_trains": trains,
    }


def _describe_rail_leg(leg: dict[str, Any]) -> str:
    text = f"{leg.get('summary') or ''} {leg.get('mode') or ''}"
    codes = _TRAIN_CODE_RE.findall(text)
    code = f"{codes[0].upper()} " if codes else ""
    from_name = str(leg.get("from_name") or "")
    to_name = str(leg.get("to_name") or "")
    win = str(leg.get("departure_window") or "")
    fare = leg.get("fare_cny")
    fare_str = f"，¥{fare:g}" if isinstance(fare, (int, float)) else ""
    return f"{code}{from_name}→{to_name}{f'（{win}）' if win else ''}{fare_str}".strip()


def _is_intercity_rail(leg: dict[str, Any]) -> bool:
    mode = str(leg.get("mode") or "")
    return bool(
        any(token in mode for token in ("高铁", "动车", "铁路", "火车", "rail"))
        or _TRAIN_CODE_RE.search(f"{mode} {leg.get('summary') or ''}")
    )


def build_itinerary_diff(
    previous: dict[str, Any] | None, current: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Compute a concise user-facing change summary between two itineraries."""
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return None
    items: list[dict[str, str]] = []
    changed_sections: list[str] = []

    prev_rails = [leg for leg in previous.get("transport") or [] if isinstance(leg, dict) and _is_intercity_rail(leg)]
    curr_rails = [leg for leg in current.get("transport") or [] if isinstance(leg, dict) and _is_intercity_rail(leg)]
    for idx in range(max(len(prev_rails), len(curr_rails))):
        before = _describe_rail_leg(prev_rails[idx]) if idx < len(prev_rails) else "未安排"
        after = _describe_rail_leg(curr_rails[idx]) if idx < len(curr_rails) else "已取消"
        if before != after:
            label = "去程车次" if idx == 0 else "返程车次" if idx == len(curr_rails) - 1 else f"铁路段 {idx + 1}"
            sec = "outbound_rail" if idx == 0 else "return_rail"
            changed_sections.append(sec)
            items.append({
                "section": sec,
                "label": label,
                "before": before,
                "after": after,
                "detail": f"{label}：{before} → {after}",
            })

    prev_local = [
        f"{leg.get('from_name', '')}→{leg.get('to_name', '')}（{leg.get('duration_min') or '?'}分钟）"
        for leg in previous.get("transport") or []
        if isinstance(leg, dict) and not _is_intercity_rail(leg)
    ]
    curr_local = [
        f"{leg.get('from_name', '')}→{leg.get('to_name', '')}（{leg.get('duration_min') or '?'}分钟）"
        for leg in current.get("transport") or []
        if isinstance(leg, dict) and not _is_intercity_rail(leg)
    ]
    if prev_local != curr_local:
        changed_local = [entry for entry in curr_local if entry not in prev_local]
        detail_after = "、".join(changed_local[:2]) if changed_local else "市内接驳已重算"
        changed_sections.append("transfer")
        items.append({
            "section": "transfer",
            "label": "回站与接驳路线",
            "before": prev_local[-1] if prev_local else "待核验",
            "after": detail_after,
            "detail": f"接驳更新：{detail_after}",
        })

    def _diff_stop_titles(itinerary_obj: dict[str, Any]) -> list[str]:
        titles: list[str] = []
        for day in itinerary_obj.get("days") or []:
            if not isinstance(day, dict):
                continue
            for item in day.get("items") or []:
                if not isinstance(item, dict):
                    continue
                kind = str(item.get("kind") or "")
                title = str(item.get("title") or "").strip()
                if not title:
                    continue
                if kind in {"attraction", "activity", "sightseeing"} or (
                    kind == "meal" and not any(tok in title for tok in ("自选", "就近"))
                ):
                    titles.append(title)
        return titles

    def _slot_map(itinerary_obj: dict[str, Any]) -> list[tuple[int, str, str]]:
        rows: list[tuple[int, str, str]] = []
        for d_idx, day in enumerate(itinerary_obj.get("days") or []):
            if not isinstance(day, dict):
                continue
            for item in day.get("items") or []:
                if not isinstance(item, dict):
                    continue
                kind = str(item.get("kind") or "").strip().casefold()
                title = str(item.get("title") or "").strip()
                slot = str(item.get("time_slot") or "").strip()
                if title and slot and kind in {"attraction", "activity", "sightseeing", "meal"}:
                    rows.append((d_idx, title, slot))
        return rows

    def _lodging_titles(itinerary_obj: dict[str, Any]) -> list[str]:
        titles: list[str] = []
        for day in itinerary_obj.get("days") or []:
            if not isinstance(day, dict):
                continue
            for item in day.get("items") or []:
                if not isinstance(item, dict):
                    continue
                kind = str(item.get("kind") or "").strip().casefold()
                title = str(item.get("title") or "").strip()
                if not title:
                    continue
                if kind in {"stay", "lodging", "hotel", "accommodation"} or re.search(
                    r"^(?:办理)?入住|晚餐与返回|住宿|酒店|民宿|客栈",
                    title,
                ):
                    titles.append(title)
        return titles

    prev_sights = _diff_stop_titles(previous)
    curr_sights = _diff_stop_titles(current)
    if prev_sights != curr_sights:
        added = [s for s in curr_sights if s and s not in prev_sights]
        removed = [s for s in prev_sights if s and s not in curr_sights]
        changed_sections.append("days")
        summary_parts = []
        if added:
            summary_parts.append("新增 " + "、".join(added[:3]))
        if removed:
            summary_parts.append("移除 " + "、".join(removed[:3]))
        if not summary_parts:
            summary_parts.append("多日日程已对调或重排" if len(previous.get("days") or []) >= 2 else "游览时段已重排")
        items.append({
            "section": "days",
            "label": "日程景点",
            "detail": "；".join(summary_parts),
        })
    else:
        prev_slots = _slot_map(previous)
        curr_slots = _slot_map(current)
        if prev_slots != curr_slots:
            slot_changes = []
            for (d_p, t_p, s_p), (d_c, t_c, s_c) in zip(prev_slots, curr_slots):
                if d_p == d_c and t_p == t_c and s_p != s_c:
                    slot_changes.append(f"{t_c} {s_p} → {s_c}")
            if slot_changes:
                changed_sections.append("days")
                items.append({
                    "section": "days",
                    "label": "日程时段",
                    "detail": "时段调整：" + "；".join(slot_changes[:2]),
                })

    prev_lodging = _lodging_titles(previous)
    curr_lodging = _lodging_titles(current)
    if prev_lodging != curr_lodging and (prev_lodging or curr_lodging):
        changed_sections.append("lodging")
        before_l = prev_lodging[0] if prev_lodging else "待定"
        after_l = curr_lodging[0] if curr_lodging else "已调整"
        items.append({
            "section": "lodging",
            "label": "住宿安排",
            "before": before_l,
            "after": after_l,
            "detail": f"住宿安排：{before_l} → {after_l}",
        })

    b_before = (previous.get("budget_estimate") or {}).get("total_cny")
    b_after = (current.get("budget_estimate") or {}).get("total_cny")
    if b_before != b_after and (b_before is not None or b_after is not None):
        changed_sections.append("budget")
        b_str = f"¥{b_before:g}" if isinstance(b_before, (int, float)) else "待定"
        a_str = f"¥{b_after:g}" if isinstance(b_after, (int, float)) else "待定"
        items.append({
            "section": "budget",
            "label": "费用小计",
            "before": b_str,
            "after": a_str,
            "detail": f"预计总花费：{b_str} → {a_str}",
        })

    cap_before = (previous.get("request_summary") or {}).get("budget_cny")
    cap_after = (current.get("request_summary") or {}).get("budget_cny")
    if cap_before != cap_after and (
        isinstance(cap_before, (int, float)) or isinstance(cap_after, (int, float))
    ):
        changed_sections.append("budget")
        cb_str = f"¥{cap_before:g}" if isinstance(cap_before, (int, float)) else "不限"
        ca_str = f"¥{cap_after:g}" if isinstance(cap_after, (int, float)) else "不限"
        items.append({
            "section": "budget",
            "label": "预算上限",
            "before": cb_str,
            "after": ca_str,
            "detail": f"预算上限：{cb_str} → {ca_str}",
        })

    if not items:
        return None
    headline = "已核验并更新当前行程（" + "、".join(item["label"] for item in items[:3]) + "）"
    return {
        "headline": headline,
        "items": items,
        "budget_before": b_before if isinstance(b_before, (int, float)) else None,
        "budget_after": b_after if isinstance(b_after, (int, float)) else None,
        "changed_sections": list(dict.fromkeys(changed_sections)),
    }


def infer_pending_sections(
    query: str, reply_to: dict[str, Any] | None = None
) -> tuple[list[str], str]:
    """Infer affected itinerary sections and user-facing ack when steering or revising."""
    text = f"{query or ''} {(reply_to or {}).get('summary') or ''} {(reply_to or {}).get('item_label') or ''}"
    sections: list[str] = []
    if re.search(r"返程|回程|回来", text) or (
        isinstance(reply_to, dict)
        and reply_to.get("card_type") == "rail"
        and "去程" not in text
    ):
        sections.extend(("return_rail", "transfer", "budget"))
    elif re.search(r"去程|出发", text):
        sections.extend(("outbound_rail", "transfer", "budget"))
    elif isinstance(reply_to, dict) and reply_to.get("card_type") == "route":
        sections.extend(("transfer", "days", "budget"))
    if re.search(r"住|酒店|宾馆|民宿|客栈|青旅|公寓", query or ""):
        sections.extend(("lodging", "budget"))
    if re.search(r"预算|花费|费用", query or "") and "budget" not in sections:
        sections.append("budget")
    rail_or_route_only = bool(
        (isinstance(reply_to, dict) and reply_to.get("card_type") == "rail")
        or (
            ("return_rail" in sections or "outbound_rail" in sections)
            and not re.search(
                r"景点|公园|博物馆|游览|餐馆|餐厅|茶馆|美食|小吃|加去|多加|加上",
                query or "",
            )
        )
    )
    lodging_only = bool(
        re.search(r"住(?:酒店|宾馆|民宿|宿|在)|住宿|酒店|宾馆|民宿|客栈|青旅|公寓", query or "")
        and not re.search(r"景点|公园|博物馆|游览|餐馆|餐厅|茶馆|加上|多加", query or "")
    )
    if not rail_or_route_only and not lodging_only:
        is_day_swap = bool(
            re.search(r"互换|对调|调换", query or "")
            and re.search(r"第[一二两三四五六七八九十\d]+天|Day\s*\d+|日程|行程", query or "", re.IGNORECASE)
        )
        is_route_optimize = bool(
            re.search(r"顺路重排|顺路优化|按距离重排|按路线重排|减少绕路|优化.{0,6}顺序", query or "")
        )
        is_time_shift = bool(
            re.search(
                r"多玩|少玩|延长|缩短|推迟|延后|提前|从现在开始|应急重排|剩余行程重排|顺延重排",
                query or "",
            )
            and not re.search(r"(?:多玩|少玩)\s*[一二两三四五六七八九十几\d]+\s*天", query or "")
        )
        if is_day_swap or is_route_optimize or (
            re.search(
                r"景点|公园|博物馆|游览|第[一二两三四五六七八九十\d]+天|Day\s*\d+|"
                r"调整顺序|移到|挪到|"
                r"换成|换为|替换为|替换成|改去|去掉|删掉|删除|不去|不用去|不要去|不安排|不要安排|别安排|取消安排|少去|移除|"
                r"加上|多加|再加|加一家|加一个|加一处|增加|新增|"
                r"加入行程|加到行程|放进行程|并入行程|餐馆|餐厅|茶馆|小吃|美食|雨天|室内|Plan\s*B|备选方案",
                query or "",
                re.IGNORECASE,
            )
            or (isinstance(reply_to, dict) and reply_to.get("card_type") in {"rednote", "diandian", "place"})
        ):
            if "days" not in sections:
                sections.append("days")
            if "transfer" not in sections:
                sections.append("transfer")
        elif is_time_shift:
            if "days" not in sections:
                sections.append("days")
    if re.search(r"锁定(?:已订)?|已预订|已购", query or "") and re.search(
        r"(?:[GDKTZCS]\d{1,5}|(?:MU|CA|CZ|HO|FM|HU|SC|ZH|3U|9C|GS|KN|JD|GJ|TV|OQ|JR|G5|PN|8L|NS|DZ|QW|LT|Y8|EU|GY|DR|GT|AQ|FU|UQ|RY)\d{3,4}|航班|机票)",
        query or "",
        re.IGNORECASE,
    ):
        target_rail = "outbound_rail" if (re.search(r"去程|出发", query or "") or "return_rail" not in sections) else "return_rail"
        if "return_rail" not in sections and "outbound_rail" not in sections:
            sections.append(target_rail)
        if "transfer" not in sections:
            sections.append("transfer")
    deduped = list(dict.fromkeys(sections)) or ["itinerary"]
    label_map = {
        "return_rail": "返程车次",
        "outbound_rail": "去程车次",
        "transfer": "回站与接驳路线",
        "budget": "交通及总预算",
        "lodging": "住宿安排",
        "days": "逐日日程",
        "itinerary": "当前行程",
    }
    labels = "、".join(label_map[key] for key in deduped if key in label_map)
    ack = f"已收到新要求。当前行程的{labels}已标为「重新查询中」，原有结果保留在历史消息里。"
    return deduped, ack
