"""Bounded, read-only hotel research; supplier filters never establish location."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from copy import deepcopy
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from agent.integrations.quotes import HOTEL_PRICE_TTL_SECONDS, normalize_quote
from agent.itinerary.money import classify_budget_line, round_cny, sum_cny

_PENDING_SELECTION = "住宿重新查询后仍保留原预算；请核对候选并重新选择，旧价不作当前有效报价。"
_LODGING_LINE = re.compile(
    r"(?!.*(?:含早|含晚|含餐|含接送|含门票|早餐|午餐|晚餐|早饭|午饭|晚饭|餐|食|交通|接送|打车|车费|门票|高铁|火车|机票|航班|保险|签证|其他|杂费))"
    r"(?:[^\s/（）()、+＋]+)?(?:酒店|民宿|宾馆|旅馆|客栈|房费|住宿)"
    r"(?:住宿|费用|费|预算|估算|参考|房费|开支|支出)*"
    r"(?:\s*(?:/|每)?\s*[\d一二两三四五六七八九十]+晚|\s*/\s*晚)?"
    r"(?:[（(](?:不含早|无早|税费未确认|未核验酒店|税费待确认|[\d一二两三四五六七八九十间晚夜天人×x，,\s]|不含早|无早)+[）)])?"
)
_LODGING_TERM = re.compile(r"酒店|民宿|宾馆|旅馆|客栈|房费|住宿")
_BENIGN_LODGING_MODIFIERS = re.compile(
    r"不含[早午晚餐]|无[早午晚餐]|含税|税费未确认|未核验酒店|税费待确认|"
    r"(?:/|每)?(?:[\d一二两三四五六七八九十]+)\s*(?:间夜|[间晚夜天人×x])|(?:/|每)\s*晚"
)
_MIXED_NON_LODGING_CUES = re.compile(
    r"含早|含晚|含餐|含接送|含门票|早餐|午餐|晚餐|早饭|午饭|晚饭|[早午晚]|餐|食|"
    r"交通|接送|打车|车费|门票|高铁|火车|机票|航班|保险|签证|其他|杂费"
)


_PURE_HOTEL_ROUTE_TRANSFER = re.compile(
    r"(?:到|至|往|去|回|从)\s*(?:酒店|民宿|宾馆|旅馆|客栈)|"
    r"(?:酒店|民宿|宾馆|旅馆|客栈)\s*(?:到|至|往|去|回)"
)
_TRANSFER_VEHICLE_CUE = re.compile(r"打车|出租车|网约车|公交|地铁|大巴|专车|快车")


def _classify_lodging_label(label: str) -> tuple[bool, bool]:
    """Return (is_pure_lodging, is_mixed_with_other_expenses)."""
    if (
        _PURE_HOTEL_ROUTE_TRANSFER.search(label)
        and _TRANSFER_VEHICLE_CUE.search(label)
        and not re.search(r"住宿|房费|含|与|和|及|＋|\+|/", label)
    ):
        return False, False
    scrubbed = _BENIGN_LODGING_MODIFIERS.sub("", label)
    has_lodging = bool(_LODGING_TERM.search(label))
    if has_lodging and _MIXED_NON_LODGING_CUES.search(scrubbed):
        return False, True
    if _LODGING_LINE.fullmatch(label):
        return True, False
    # Handle benign forms like "住宿（2晚，含税）" or "住宿 2晚" even if parenthetical order varied.
    core = re.sub(r"[（()）\s，,、/]+", "", scrubbed)
    return bool(has_lodging and core and _LODGING_LINE.fullmatch(core)), False


def _fresh_hotel_price(timestamp: Any) -> bool:
    try:
        age = datetime.now(UTC) - datetime.fromisoformat(timestamp)
    except (TypeError, ValueError):
        return False
    return timedelta(0) <= age <= timedelta(seconds=HOTEL_PRICE_TTL_SECONDS)


def flyai_hotel_price_fetched_at(
    row: dict[str, Any], meta: dict[str, Any], *, check_in: str | None, check_out: str | None,
) -> str | None:
    if (
        not check_in or not check_out or check_out <= check_in
        or row.get("check_in_date") != check_in or row.get("check_out_date") != check_out
        or meta.get("stale") or meta.get("stale_fallback")
    ):
        return None
    timestamp = meta.get("fetched_at")
    return timestamp if isinstance(timestamp, str) and _fresh_hotel_price(timestamp) else None


def decoded(value: Any) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def distance_km(first: tuple[float, float], second: tuple[float, float]) -> float:
    lon1, lat1, lon2, lat2 = map(math.radians, (*first, *second))
    term = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return 6371 * 2 * math.asin(min(1, math.sqrt(term)))


def number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) and result >= 0 else None
    except (ValueError, TypeError):
        return None


def _coord_pair(lng_val: Any, lat_val: Any) -> tuple[float, float] | None:
    if isinstance(lng_val, bool) or isinstance(lat_val, bool):
        return None
    try:
        lng = float(lng_val)
        lat = float(lat_val)
    except (ValueError, TypeError):
        return None
    if not (math.isfinite(lng) and math.isfinite(lat)):
        return None
    if not (-180 <= lng <= 180 and -90 <= lat <= 90) or (lng == 0 and lat == 0):
        return None
    return lng, lat


def destination_anchor(raw: dict) -> dict | None:
    places = [p for p in raw.get("map_places", []) if isinstance(p.get("geo"), dict) and (p.get("source") or {}).get("kind") == "tool"]
    for day in raw.get("days", []):
        for item in day.get("items", []):
            if str(item.get("kind") or "").casefold() not in {"stay", "hotel", "lodging"}:
                continue
            matches = [p for p in places if p.get("id") in item.get("place_ids", [])]
            if not matches:
                matches = [p for p in places if p.get("name") and p["name"] in item.get("title", "")]
            if len(matches) == 1 and not re.search(r"车站|火车站|高铁站|机场|北站|东站|南站|西站", matches[0]["name"]):
                return matches[0]
    for day in raw.get("days", []):
        for item in day.get("items", []):
            if item.get("kind", "attraction") not in {"attraction", "activity", "visit", "sightseeing", "景点", "游览", "参观"}:
                continue
            matches = [p for p in places if p.get("id") in item.get("place_ids", [])]
            if not matches:
                matches = [p for p in places if p.get("name") and p["name"] in item.get("title", "")]
            if len(matches) == 1 and not re.search(r"车站|火车站|高铁站|机场|北站|东站|南站|西站", matches[0]["name"]):
                return matches[0]
    city = raw.get("request_summary", {}).get("destination", "").removesuffix("市")
    matches = [p for p in places if p.get("name", "").removesuffix("市") == city]
    return matches[0] if city and len(matches) == 1 else None


async def search_hotels(raw: dict, execute, *, query: str = "", rooms: int | None = None) -> dict:
    result = deepcopy(raw)
    if any(q.get("category") == "hotel" for q in result.get("travel_quotes", [])):
        for quote in result["travel_quotes"]:
            if quote.get("category") == "hotel":
                quote["stale"] = True
        result["unconfirmed"] = list(dict.fromkeys([*result.get("unconfirmed", []), _PENDING_SELECTION]))
    request = result["request_summary"]
    match = re.search(r"([1-9]|一|两|二|三|四)\s*间(?:房)?", query)
    if rooms is None and match:
        text = match[1]
        rooms = int(text) if text.isdigit() else {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4}[text]
    rooms = rooms or request.get("room_count")
    state: dict[str, Any] = {"status": "needs_input", "offers": [], "fetched_at": datetime.now(UTC).isoformat(), "rooms": rooms, "notes": []}
    result["hotel_search"] = state
    try:
        check_in, check_out = (date.fromisoformat(request.get(key) or "") for key in ("start_date", "end_date"))
    except ValueError:
        state["notes"] = ["请补充实际入住、离店日期。"]
        return result
    nights = (check_out-check_in).days
    travelers = request.get("travelers")
    if nights < 1 or nights > 28:
        state["notes"] = ["住宿查询需1–28晚；一日游不自动安排住宿。"]
        return result
    if type(rooms) is not int or not 1 <= rooms <= 10 or type(travelers) is not int or travelers < rooms or travelers % rooms or re.search(r"儿童|小孩|宝宝|婴儿", query):
        state["notes"] = ["请补充房间数及每间成人数；有儿童时还需确认年龄，暂不假设入住分配。"]
        return result
    request["room_count"] = rooms
    state.update(check_in=check_in.isoformat(), check_out=check_out.isoformat(), nights=nights, adults_per_room=travelers//rooms)
    anchor = destination_anchor(result)
    if not anchor:
        state["notes"] = ["住宿参考区域尚无核验坐标；先补全地图，再查询酒店。"]
        return result
    center = _coord_pair(anchor["geo"].get("lng"), anchor["geo"].get("lat"))
    if center is None:
        state["notes"].append("住宿参考区域坐标无效；请先核验地图坐标，再查询酒店。")
        return result
    state["area"] = anchor["name"]
    state["notes"] = [f"以{anchor['name']}为参考区域；距离为直线近似值，供应商未明确坐标系，边界1公里内不作范围核验。", "参考价不保证含税，不代表可锁定或已预订。"]
    args = {"originQuery": f"仅查询{check_in}入住、{nights}晚、{rooms}间房、每间{travelers//rooms}成人，{anchor['name']}附近酒店，不预订。", "place": f"{anchor['name']} {request['destination']}", "placeType": "景点", "checkInParam": {"adultCount": travelers//rooms, "checkInDate": check_in.isoformat(), "stayNights": nights}, "filterOptions": {"distanceInMeter": 5000}, "hotelTags": None, "size": 10}
    try:
        async with asyncio.timeout(35):
            envelope = await execute("rollinggo__searchHotels", args)
            data = decoded(envelope.get("data"))
            if not envelope.get("ok") or data.get("success") is not True:
                state.update(status="unavailable", notes=["酒店源暂未返回成功结果，可稍后重试。"])
                return result
            accepted = []
            rows = data.get("hotelInformationList")
            for row in rows if isinstance(rows, list) else []:
                if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not row["name"].strip():
                    continue
                coords = _coord_pair(row.get("longitude"), row.get("latitude"))
                if coords is None:
                    continue
                lng, lat = coords
                distance = distance_km(center, (lng, lat))
                # Unknown datum: reserve a full kilometre rather than certify the boundary.
                if distance > 4:
                    continue
                price = decoded(row.get("price"))
                amount = number(price.get("lowestPrice"))
                if price.get("hasPrice") is not True or price.get("currency") != "CNY" or amount is None:
                    continue
                accepted.append((distance, row, amount))
            accepted.sort(key=lambda entry: entry[0])
            for distance, row, amount in accepted[:3]:
                identifier = row.get("hotelId")
                if type(identifier) is not int:
                    continue
                detail_envelope = await execute("rollinggo__getHotelDetail", {"hotelId": identifier, "name": None, "filter": None, "dateParam": {"checkInDate": check_in.isoformat(), "checkOutDate": check_out.isoformat()}, "occupancyParam": {"adultCount": travelers//rooms, "childCount": 0, "childAgeDetails": [], "roomCount": rooms}})
                detail = decoded(detail_envelope.get("data"))
                if not detail_envelope.get("ok") or detail.get("success") is not True or detail.get("hotelId") != identifier or detail.get("checkIn") != check_in.isoformat() or detail.get("checkOut") != check_out.isoformat():
                    continue
                raw_plans = detail.get("roomRatePlans")
                plans = []
                for p in raw_plans if isinstance(raw_plans, list) else []:
                    if (
                        not isinstance(p, dict)
                        or p.get("currency") != "CNY"
                        or number(p.get("averagePrice")) is None
                        or p.get("isOnRequest")
                    ):
                        continue
                    room_info = decoded(p.get("roomInfo"))
                    if number(room_info.get("maxOccupancy")) is not None and float(room_info["maxOccupancy"]) >= travelers // rooms:
                        plans.append(p)
                if not plans:
                    continue
                plan = min(plans, key=lambda p: float(p["averagePrice"]))
                quote = normalize_quote({"category": "hotel", "status": "exact", "currency": "CNY", "product_id": f"{identifier}:{plan.get('roomName', '')}:{plan.get('mealTypeStr', '')}:{plan.get('cancelPolicy', '')}", "product_name": f"{row['name']} {plan.get('roomName', '')}", "amount": float(plan["averagePrice"]), "unit": "room_night", "quantity": rooms*nights, "travel_date": check_in.isoformat(), "return_date": check_out.isoformat(), "source_url": "https://rollinggo.cn/", "tax_included": None, "note": f"{row['name']}，{plan.get('roomName', '')}；税费未知；候选房型，不代表已预订。"}, provider_id="rollinggo", fetched_at=state["fetched_at"], evidence_id=detail_envelope.get("evidence_id"))
                state["offers"].append({"id": str(identifier), "name": row["name"], "address": row.get("address", ""), "distance_km": round(distance, 2), "room_name": plan.get("roomName", ""), "breakfast": plan.get("mealTypeStr", "未确认"), "cancellation": plan.get("cancelPolicy", "未确认"), "quote": quote.model_dump(mode="json"), "total_reference": round_cny(Decimal(str(quote.amount)) * Decimal(rooms) * Decimal(nights))})
    except TimeoutError:
        state["notes"].append("本次酒店查询达到时限；已取得的候选保留。")
    state["status"] = "ready" if state["offers"] else "unavailable"
    if not state["offers"]:
        state["notes"].append("没有同时通过范围与房价核验的候选；不以远处酒店或无价房型填充。")
    return result


def populate_flyai_hotel_search(
    raw: dict, messages: list[dict[str, Any]], *, query: str = ""
) -> dict:
    """Populate hotel_search offers from existing FlyAI hotel tool results when RollingGo is not ready."""
    request = raw.get("request_summary") if isinstance(raw.get("request_summary"), dict) else {}
    try:
        check_in, check_out = (date.fromisoformat(str(request.get(key) or "")) for key in ("start_date", "end_date"))
    except ValueError:
        return raw
    nights = (check_out - check_in).days
    if nights < 1 or nights > 28:
        return raw
    check_in_iso, check_out_iso = check_in.isoformat(), check_out.isoformat()

    req_dest = str(request.get("destination") or "").split("/")[-1].strip().removesuffix("市")
    candidates_by_key: dict[str, dict[str, Any]] = {}
    pending: set[str] = set()
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        envelope = decoded(message.get("content"))
        if envelope.get("ok") is not True or envelope.get("tool") != "data__flyai_hotels":
            continue
        data = decoded(envelope.get("data"))
        data_dest = str(data.get("destination") or "").split("/")[-1].strip().removesuffix("市")
        if req_dest and data_dest and req_dest != data_dest and req_dest not in data_dest and data_dest not in req_dest:
            continue
        meta = decoded(envelope.get("meta"))
        call_id = message.get("tool_call_id")
        evidence_id = call_id if isinstance(call_id, str) and call_id.strip() else None
        rows = data.get("hotels")
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name") or "").strip()
            price_cny = number(row.get("price_cny"))
            if not name or price_cny is None or price_cny <= 0:
                continue
            source_time = flyai_hotel_price_fetched_at(row, meta, check_in=check_in_iso, check_out=check_out_iso)
            if source_time is None:
                pending.add(name)
                continue
            hotel_id = str(row.get("id") or "").strip()
            dedup_key = f"id:{hotel_id}" if hotel_id else f"name:{name}"
            raw_geo = row.get("geo") if isinstance(row.get("geo"), dict) else {}
            coords = _coord_pair(raw_geo.get("lng"), raw_geo.get("lat"))
            raw_url = str(row.get("url") or "").strip()
            safe_url = raw_url if raw_url.startswith(("https://", "http://")) else None
            candidates_by_key[dedup_key] = {
                "hotel_id": hotel_id,
                "name": name,
                "address": str(row.get("address") or "").strip(),
                "star": str(row.get("star") or "").strip(),
                "nearby_poi": str(row.get("nearby_poi") or "").strip(),
                "price_cny": round(price_cny, 2),
                "coords": coords,
                "source_url": safe_url,
                "evidence_id": evidence_id,
                "fetched_at": source_time,
                "check_in": row["check_in_date"],
                "check_out": row["check_out_date"],
            }
    if not candidates_by_key and not pending:
        return raw

    result = deepcopy(raw)
    match = re.search(r"([1-9]|一|两|二|三|四)\s*间(?:房)?", query or "")
    parsed_rooms = None
    if match:
        token = match[1]
        parsed_rooms = int(token) if token.isdigit() else {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4}[token]
    req_rooms = request.get("room_count")
    explicit_rooms = req_rooms if type(req_rooms) is int and 1 <= req_rooms <= 10 else parsed_rooms
    travelers = request.get("travelers")
    if explicit_rooms is not None:
        rooms = explicit_rooms
        rooms_assumed = False
    else:
        rooms = max(1, (travelers + 1) // 2) if type(travelers) is int and travelers >= 1 else 1
        rooms_assumed = True
    adults_per_room = max(1, (travelers + rooms - 1) // rooms) if type(travelers) is int and travelers >= 1 else 1

    anchor = destination_anchor(result)
    anchor_name = anchor.get("name") if isinstance(anchor, dict) else None
    center = (
        _coord_pair((anchor.get("geo") or {}).get("lng"), (anchor.get("geo") or {}).get("lat"))
        if isinstance(anchor, dict) and isinstance(anchor.get("geo"), dict)
        else None
    )

    ranked: list[dict[str, Any]] = []
    for item in candidates_by_key.values():
        dist = round(distance_km(center, item["coords"]), 2) if (center and item["coords"]) else None
        ranked.append({**item, "distance_km": dist})

    if center is not None and any(item["distance_km"] is not None and item["distance_km"] <= 15.0 for item in ranked):
        ranked = [item for item in ranked if item["distance_km"] is None or item["distance_km"] <= 15.0]

    ranked.sort(
        key=lambda item: (
            item["distance_km"] if item["distance_km"] is not None else 999.0,
            item["price_cny"],
        )
    )

    offers: list[dict[str, Any]] = []
    for idx, item in enumerate(ranked[:5], start=1):
        offer_id = item["hotel_id"] or f"flyai-{idx}"
        product_id = f"flyai:{item['hotel_id']}" if item["hotel_id"] else None
        room_name = f"{item['star']}参考房型" if item["star"] else "参考房型"
        context_bits = "，".join(part for part in (item["nearby_poi"], item["star"]) if part)
        quote_source_url = item["source_url"] or (None if item["evidence_id"] else "https://www.fliggy.com/")
        quote_payload = {
            "category": "hotel",
            "status": "exact",
            "currency": "CNY",
            "product_id": product_id,
            "product_name": item["name"],
            "amount": item["price_cny"],
            "unit": "room_night",
            "quantity": rooms * nights,
            "travel_date": item["check_in"],
            "return_date": item["check_out"],
            "source_url": quote_source_url,
            "tax_included": None,
            "note": (
                f"{item['name']}"
                + (f"（{context_bits}）" if context_bits else "")
                + "；飞猪 FlyAI 参考价，税费与实时房态以预订页为准。"
            ),
        }
        try:
            quote = normalize_quote(
                quote_payload,
                provider_id="flyai",
                fetched_at=item["fetched_at"],
                evidence_id=item["evidence_id"],
            )
        except ValueError:
            quote = normalize_quote(
                {**quote_payload, "source_url": None if item["evidence_id"] else "https://www.fliggy.com/"},
                provider_id="flyai",
                fetched_at=item["fetched_at"],
                evidence_id=item["evidence_id"],
            )
        offers.append(
            {
                "id": offer_id,
                "name": item["name"],
                "address": item["address"],
                "distance_km": item["distance_km"],
                "room_name": room_name,
                "breakfast": "以预订页为准",
                "cancellation": "以预订页为准",
                "quote": quote.model_dump(mode="json"),
                "source_fetched_at": item["fetched_at"],
                "total_reference": round_cny(Decimal(str(item["price_cny"])) * Decimal(rooms) * Decimal(nights)),
            }
        )

    notes: list[str] = []
    pending.difference_update(item["name"] for item in candidates_by_key.values())
    if pending:
        notes.append("报价待复核，源日期或采集时间无效，请重新查询：" + "、".join(sorted(pending)))
    if offers and anchor_name:
        notes.append(f"以{anchor_name}为参考区域筛选飞猪 FlyAI 实时参考酒店；距离为直线近似值。")
    elif offers:
        notes.append("已整理飞猪 FlyAI 实时参考酒店候选。")
    if rooms_assumed:
        notes.append(f"按{rooms}间房参考估算（如需分房可补充间数）")
    notes.append("参考价不保证含税，不代表可锁定或已预订，实际房态与税费以预订页为准。")

    state: dict[str, Any] = {
        "status": "ready" if offers else "unavailable",
        "provider": "flyai",
        "offers": offers,
        "fetched_at": max(
            (offer["quote"]["fetched_at"] for offer in offers), key=datetime.fromisoformat, default=None,
        ),
        "rooms": rooms,
        "check_in": check_in_iso,
        "check_out": check_out_iso,
        "nights": nights,
        "adults_per_room": adults_per_room,
        "notes": notes,
    }
    if anchor_name:
        state["area"] = anchor_name
    result["hotel_search"] = state
    return result


def select_hotel(raw: dict, offer_id: str, *, messages: list[dict] | None = None) -> dict:
    result = deepcopy(raw)
    state = result.get("hotel_search") or {}
    if not state.get("fetched_at"):
        raise ValueError("请先查询酒店。")
    if not _fresh_hotel_price(state["fetched_at"]):
        raise ValueError("酒店参考报价已超过30分钟，请重新查询。")
    offer = next((p for p in state.get("offers", []) if p["id"] == offer_id), None)
    if not offer:
        raise ValueError("请选择当前查询结果中的酒店。")
    quote = offer["quote"]
    if quote.get("stale") or not _fresh_hotel_price(quote.get("fetched_at")):
        raise ValueError("酒店参考报价已超过30分钟或采集时间无效，请重新查询。")
    if quote.get("provider_id") == "flyai":
        request = result.get("request_summary") or {}
        if (
            not _fresh_hotel_price(offer.get("source_fetched_at"))
            or request.get("room_count") not in (None, state.get("rooms"))
            or not quote.get("travel_date")
            or not quote.get("return_date")
            or quote["travel_date"] != state.get("check_in")
            or quote["travel_date"] != request.get("start_date")
            or quote["return_date"] != state.get("check_out")
            or quote["return_date"] != request.get("end_date")
        ):
            raise ValueError("酒店参考报价缺少匹配的日期、房间数或采集时间，请重新查询。")
    state["selected_id"] = offer_id
    result["unconfirmed"] = [note for note in result.get("unconfirmed", []) if note != _PENDING_SELECTION]
    quotes = result.get("travel_quotes", [])
    old_products = {q["product_id"] for q in quotes if q.get("category") == "hotel" and q.get("product_id")}
    result["travel_quotes"] = [q for q in quotes if q.get("category") != "hotel"] + [quote]
    lines = []
    removed_lodging_names: set[str] = set()
    def _finite_amount(raw_val: Any, *, allow_none: bool = True) -> Decimal:
        if raw_val is None:
            if allow_none:
                return Decimal(0)
            raise ValueError("原预算金额缺失或无效。")
        if isinstance(raw_val, bool):
            raise TypeError("原预算金额不能为布尔值。")
        try:
            dec = Decimal(str(raw_val))
        except (InvalidOperation, ValueError, TypeError) as error:
            raise ValueError("原预算金额必须为有限数值。") from error
        if not dec.is_finite():
            raise ValueError("原预算金额必须为有限数值。")
        return dec

    old_budget = result.get("budget_estimate") or {}
    known_total = sum((_finite_amount(line.get("amount_cny")) for line in old_budget.get("breakdown", [])), Decimal(0))
    total_val = _finite_amount(old_budget.get("total_cny"), allow_none=True)
    for line in old_budget.get("breakdown", []):
        label = line["item"].strip()
        label_lodging, is_mixed = _classify_lodging_label(label)
        if is_mixed:
            raise ValueError("原预算含住宿与其他费用的混合分项，请先拆分后选择酒店。")
        lodging = (
            line.get("product_id") in old_products
            or classify_budget_line(line) == "lodging"
            or label_lodging
        )
        if not lodging:
            lines.append(line)
        else:
            removed_lodging_names.add(label)
    if total_val - known_total > Decimal("1e-6"):
        raise ValueError("原预算存在未分项金额，请先补全分项，避免住宿重复计费。")
    provider_label = (
        "飞猪 FlyAI 参考报价"
        if (offer.get("quote") or {}).get("provider_id") == "flyai"
        else "RollingGo房型报价"
    )
    new_hotel_line = {
        "item": "住宿参考（税费未确认）",
        "amount_cny": float(_finite_amount(offer.get("total_reference"), allow_none=False)),
        "product_id": offer["quote"].get("product_id"),
        "unit_price_cny": offer["quote"].get("amount"),
        "quantity": offer["quote"].get("quantity"),
        "unit": "间夜",
        "basis": f"{provider_label}：{offer['name']} {offer.get('room_name', '')}；税费待确认",
        "applies_to": f"{state.get('check_in')}至{state.get('check_out')}，{state.get('rooms')}间×{state.get('nights')}晚",
        "category": "lodging",
    }
    used_ids = {str(item.get("id")) for item in lines if item.get("id")}
    seed = json.dumps([new_hotel_line["item"], new_hotel_line["product_id"], new_hotel_line["applies_to"]], ensure_ascii=False)
    suffix = 0
    while True:
        candidate_id = "budget-" + hashlib.sha256(f"{seed}:{suffix}".encode()).hexdigest()[:16]
        if candidate_id not in used_ids:
            new_hotel_line["id"] = candidate_id
            break
        suffix += 1
    lines.append(new_hotel_line)
    result["budget_estimate"] = {
        "breakdown": lines,
        "total_cny": sum_cny(line.get("amount_cny") for line in lines),
        "unpriced_count": sum(1 for line in lines if line.get("amount_cny") is None),
    }
    recomputed = False
    if messages is not None:
        try:
            from agent.itinerary.budget_provenance import _explain_budget_sources
            from agent.schemas import Itinerary

            parsed = Itinerary.model_validate(result)
            _explain_budget_sources(parsed, messages)
            dumped = parsed.model_dump(mode="json")
            result["advisories"] = dumped["advisories"]
            result["unconfirmed"] = dumped["unconfirmed"]
            if dumped.get("budget_estimate") is not None:
                result["budget_estimate"] = dumped["budget_estimate"]
            recomputed = True
        except (ValueError, TypeError, KeyError, ImportError):
            recomputed = False
    if not recomputed:
        advisories = []
        for adv in result.get("advisories") or []:
            if not isinstance(adv, dict):
                continue
            code = adv.get("code")
            if code in {"budget_exceeded", "budget_provenance_incomplete"}:
                continue
            if code == "budget_line_provenance" and (
                str(adv.get("item") or "").strip() in removed_lodging_names
                or str(adv.get("product_id") or "") in old_products
            ):
                continue
            advisories.append(adv)
        source_note = (
            f"{quote.get('provider_id') or 'hotel'} {state.get('check_in')}—{state.get('check_out')}；{new_hotel_line['basis']}"
        )
        advisories.append({
            "code": "budget_line_provenance",
            "line_index": len(lines) - 1,
            "line_id": new_hotel_line["id"],
            "item": new_hotel_line["item"],
            "amount_cny": new_hotel_line["amount_cny"],
            "status": "verified",
            "sources": [
                {
                    "kind": "tool",
                    "tool": "data__flyai_hotels" if quote.get("provider_id") == "flyai" else "data__hotel_quotes",
                    "evidence_id": quote.get("evidence_id") or "",
                    "retrieved_at": quote.get("fetched_at") or "",
                    "note": source_note,
                    "source_url": quote.get("source_url"),
                }
            ],
            "calculation": f"{quote.get('amount')}元/{new_hotel_line['unit']}×{quote.get('quantity')}={new_hotel_line['amount_cny']}元",
            "unit_price_cny": new_hotel_line["unit_price_cny"],
            "quantity": new_hotel_line["quantity"],
            "unit": new_hotel_line["unit"],
            "basis": new_hotel_line["basis"],
            "applies_to": new_hotel_line["applies_to"],
            "product_id": new_hotel_line["product_id"],
            "message": f"费用来源：{new_hotel_line['item']} {new_hotel_line['amount_cny']:g}元；已核验：{source_note}。",
        })
        result["unconfirmed"] = [
            note
            for note in (result.get("unconfirmed") or [])
            if not (
                isinstance(note, str)
                and note.startswith("费用来源未完整说明：")
                and any(name in note for name in removed_lodging_names)
            )
        ]
        limit = (result.get("request_summary") or {}).get("budget_cny")
        total = result["budget_estimate"]["total_cny"]
        if isinstance(limit, (int, float)) and not isinstance(limit, bool) and math.isfinite(limit) and total > limit:
            excess = round(total - limit, 2)
            advisories.append({
                "code": "budget_exceeded",
                "actual": total,
                "expected": limit,
                "recommended_max": limit,
                "excess": excess,
                "unit": "元",
                "measurement": "estimate",
                "message": f"预算估算{total:g}元，预算上限{limit:g}元，超出{excess:g}元；保留全部分项，费用来源与估算状态见逐项说明。",
            })
        result["advisories"] = advisories
    from agent.itinerary.rendering import render_itinerary_answer

    result["answer"] = render_itinerary_answer(result)
    return result
