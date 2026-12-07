"""Door-to-door intercity comparison across HSR rail, domestic flights, and driving."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from agent.itinerary.rail_selection import rail_seats_available

# Practical domestic mainland buffer minutes (urban access + security/check-in + egress):
_RAIL_BUFFER_MIN = 105  # 35m city->station + 35m wait/ticket + 35m egress
_FLIGHT_BUFFER_MIN = 205  # 50m city->airport + 100m check-in/security + 55m baggage/egress

_CITY_COORDS: dict[str, tuple[float, float]] = {
    "北京": (116.407, 39.904),
    "上海": (121.474, 31.230),
    "广州": (113.264, 23.129),
    "深圳": (114.058, 22.543),
    "杭州": (120.155, 30.274),
    "苏州": (120.585, 31.299),
    "南京": (118.797, 32.060),
    "成都": (104.066, 30.572),
    "重庆": (106.551, 29.563),
    "西安": (108.940, 34.341),
    "武汉": (114.305, 30.593),
    "长沙": (112.939, 28.228),
    "厦门": (118.089, 24.480),
    "青岛": (120.383, 36.067),
    "昆明": (102.833, 24.880),
    "大理": (100.226, 25.591),
    "丽江": (100.233, 26.872),
    "三亚": (109.512, 18.253),
    "桂林": (110.290, 25.274),
    "哈尔滨": (126.642, 45.757),
    "沈阳": (123.431, 41.806),
    "郑州": (113.625, 34.747),
    "洛阳": (112.454, 34.619),
    "天津": (117.201, 39.085),
    "贵阳": (106.630, 26.647),
    "兰州": (103.834, 36.061),
    "乌鲁木齐": (87.617, 43.825),
    "拉萨": (91.117, 29.647),
}


def _haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    r = 6371.0
    l1, p1, l2, p2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    dp, dl = p2 - p1, l2 - l1
    x = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(x)))


def _fmt_dur(minutes: int) -> str:
    h, m = divmod(max(0, int(minutes)), 60)
    return f"{h}小时{m:02d}分" if h else f"{m}分钟"


def _decoded_any(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return {}
    return {}


def _decoded(raw: Any) -> dict[str, Any]:
    val = _decoded_any(raw)
    return val if isinstance(val, dict) else {}


_AIRPORT_TO_CITY: tuple[tuple[str, str], ...] = (
    ("首都", "北京"),
    ("大兴", "北京"),
    ("虹桥", "上海"),
    ("浦东", "上海"),
    ("白云", "广州"),
    ("宝安", "深圳"),
    ("萧山", "杭州"),
    ("双流", "成都"),
    ("天府", "成都"),
    ("江北", "重庆"),
    ("咸阳", "西安"),
    ("禄口", "南京"),
    ("高崎", "厦门"),
    ("流亭", "青岛"),
    ("胶东", "青岛"),
    ("长水", "昆明"),
    ("天河", "武汉"),
    ("黄花", "长沙"),
    ("凤凰", "三亚"),
    ("两江", "桂林"),
    ("太平", "哈尔滨"),
    ("桃仙", "沈阳"),
    ("新郑", "郑州"),
    ("滨海", "天津"),
    ("龙洞堡", "贵阳"),
    ("中川", "兰州"),
    ("地窝堡", "乌鲁木齐"),
    ("天山", "乌鲁木齐"),
    ("贡嘎", "拉萨"),
    ("美兰", "海口"),
    ("遥墙", "济南"),
    ("武宿", "太原"),
    ("周水子", "大连"),
    ("白塔", "呼和浩特"),
    ("新桥", "合肥"),
    ("昌北", "南昌"),
    ("长乐", "福州"),
    ("吴圩", "南宁"),
    ("嘎洒", "西双版纳"),
    ("三义", "丽江"),
    ("北郊", "洛阳"),
)


def _city_core(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    if "机场" in raw or "航站楼" in raw or re.search(r"T\d$", raw):
        for hub_token, city_name in _AIRPORT_TO_CITY:
            if hub_token in raw:
                return city_name
    cleaned = re.sub(r"(?:国际机场|机场|火车站|高铁站|站|市|区)(?:T\d|航站楼)?$", "", raw)
    cleaned = re.sub(r"(?:T\d|航站楼)$", "", cleaned)
    cleaned = re.sub(r"(?:国际|机场)$", "", cleaned)
    for suffix in ("国际", "虹桥", "首都", "大兴", "浦东", "天府", "双流", "萧山", "白云", "宝安", "东", "南", "西", "北"):
        if cleaned.endswith(suffix) and len(cleaned) - len(suffix) >= 2:
            cleaned = cleaned[: -len(suffix)]
            break
    return cleaned


def _pair_matches(src: str, dst: str, origin: str, destination: str) -> bool:
    if not (src and dst and origin and destination):
        return False
    o, d = _city_core(origin), _city_core(destination)
    s, t = _city_core(src), _city_core(dst)
    if not (o and d and s and t):
        return False
    return o == s and d == t


def _pick_rail_fare(row: dict[str, Any]) -> tuple[float | None, bool]:
    prices = [p for p in (row.get("prices") or []) if isinstance(p, dict)]
    if not prices:
        return None, True
    has_num = any("num" in p for p in prices)
    available: list[tuple[int, float]] = []
    fallback_prices: list[float] = []
    for p in prices:
        val = p.get("price")
        if not isinstance(val, (int, float)) or val <= 0:
            continue
        fallback_prices.append(float(val))
        if "num" in p and not rail_seats_available(p.get("num")):
            continue
        seat_name = str(p.get("seat_name") or p.get("seat_type_name") or "")
        prio = 0 if "二等" in seat_name else 1
        available.append((prio, float(val)))
    if has_num and not available:
        return None, False
    if available:
        available.sort(key=lambda pair: (pair[0], pair[1]))
        return available[0][1], True
    return (min(fallback_prices) if fallback_prices else None), True


def _parse_clock_minutes(raw: Any) -> int | None:
    text = str(raw or "").strip()
    m = re.search(r"(\d{1,2})\s*(?:小时|h)\s*(\d{1,2})?", text, re.IGNORECASE)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2) or 0)
    m2 = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
    if m2:
        return int(m2.group(1)) * 60 + int(m2.group(2))
    return None


def _extract_rail_option(
    itinerary: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    origin: str = "",
    destination: str = "",
    departure_date: str = "",
) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for leg in itinerary.get("transport") or []:
        if not isinstance(leg, dict):
            continue
        mode = str(leg.get("mode") or "")
        if not re.search(r"高铁|动车|铁路|火车|rail", mode, re.IGNORECASE):
            continue
        dur = leg.get("duration_min")
        if not isinstance(dur, (int, float)) or dur <= 0:
            continue
        cost = leg.get("fare_cny")
        from_label = str(leg.get("from_name") or leg.get("from_place") or "").strip()
        to_label = str(leg.get("to_name") or leg.get("to_place") or "").strip()
        if not _pair_matches(from_label, to_label, origin, destination):
            continue
        day_index = leg.get("day_index")
        days = itinerary.get("days") or []
        leg_day = days[day_index].get("date") if type(day_index) is int and 0 <= day_index < len(days) else None
        if not departure_date or leg_day != departure_date:
            continue
        source = leg.get("source") or {}
        verified = (leg.get("status") == "verified" and source.get("kind") == "tool"
                    and source.get("tool") == "rail__get-tickets" and bool(source.get("evidence_id")))
        cand = {
            "mode": "rail",
            "label": "高铁 / 动车（12306 核验）" if verified else "高铁 / 动车（规划估算）",
            "sample": str(leg.get("summary") or f"{from_label}→{to_label}")[:48],
            "line_haul_min": int(dur),
            "buffer_min": _RAIL_BUFFER_MIN,
            "door_to_door_min": int(dur) + _RAIL_BUFFER_MIN,
            "cost_cny": float(cost) if isinstance(cost, (int, float)) else None,
            "verified": verified,
            "note": f"含市内往返车站与进站候车约 {_RAIL_BUFFER_MIN} 分钟",
        }
        if best is None or cand["door_to_door_min"] < best["door_to_door_min"]:
            best = cand

    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        env = _decoded(msg.get("content"))
        if env.get("ok") is not True or env.get("tool") != "rail__get-tickets":
            continue
        data = _decoded_any(env.get("data"))
        rows = data.get("trains") if isinstance(data, dict) else data
        for row in (rows if isinstance(rows, list) else []):
            if not isinstance(row, dict):
                continue
            dur_m = _parse_clock_minutes(row.get("lishi"))
            if dur_m is None or dur_m <= 0:
                continue
            from_st = str(row.get("from_station") or row.get("from_station_name") or "").strip()
            to_st = str(row.get("to_station") or row.get("to_station_name") or "").strip()
            if not _pair_matches(from_st, to_st, origin, destination):
                continue
            if not departure_date or row.get("start_date") != departure_date:
                continue
            fare, has_tickets = _pick_rail_fare(row)
            if not has_tickets:
                continue
            d2d = dur_m + _RAIL_BUFFER_MIN
            code = row.get("start_train_code") or row.get("train_code") or "高铁"
            cand = {
                "mode": "rail",
                "label": "高铁 / 动车（12306 核验）",
                "sample": f"{code} {from_st}→{to_st}".strip(),
                "line_haul_min": dur_m,
                "buffer_min": _RAIL_BUFFER_MIN,
                "door_to_door_min": d2d,
                "cost_cny": fare,
                "verified": True,
                "note": f"含市内往返车站与进站候车约 {_RAIL_BUFFER_MIN} 分钟",
            }
            if fare is None and best is not None and best.get("verified") and best.get("cost_cny") is not None:
                continue
            if best is None or not best["verified"] or cand["door_to_door_min"] < best["door_to_door_min"]:
                best = cand
    return best


def _extract_flight_option(
    messages: list[dict[str, Any]],
    *,
    origin: str = "",
    destination: str = "",
    departure_date: str = "",
) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        env = _decoded(msg.get("content"))
        if env.get("ok") is not True or env.get("tool") != "data__flyai_flights":
            continue
        data = _decoded(env.get("data"))
        data_from = str(data.get("dep_city") or data.get("from_city") or data.get("origin") or "").strip()
        data_to = str(data.get("arr_city") or data.get("to_city") or data.get("destination") or "").strip()
        for row in data.get("flights") or []:
            if not isinstance(row, dict):
                continue
            row_from = str(row.get("dep_city") or row.get("from_city") or "").strip()
            row_to = str(row.get("arr_city") or row.get("to_city") or "").strip()
            if not data.get("back_date"):
                row_from, row_to = row_from or data_from, row_to or data_to
            if not _pair_matches(row_from, row_to, origin, destination):
                continue
            dates = [str(stamp)[:10] for stamp in (
                row.get("dep_datetime"), row.get("dep_date")
            ) if stamp]
            if not departure_date or not dates or any(stamp != departure_date for stamp in dates):
                continue
            if not data.get("back_date") and data.get("dep_date") and data["dep_date"] != departure_date:
                continue
            dur = row.get("duration_min")
            if not isinstance(dur, (int, float)) or dur <= 0:
                continue
            d2d = int(dur) + _FLIGHT_BUFFER_MIN
            is_connecting = "中转" in str(row.get("journey_type") or "") or row.get("is_direct") is False
            cand = {
                "mode": "flight",
                "label": "国内中转航班（飞猪 FlyAI）" if is_connecting else "国内直飞航班（飞猪 FlyAI）",
                "sample": f"{row.get('airline', '')} {row.get('flight_no', '')} ({row.get('dep_airport', '')} {row.get('dep_time', '')})".strip(),
                "line_haul_min": int(dur),
                "buffer_min": _FLIGHT_BUFFER_MIN,
                "door_to_door_min": d2d,
                "cost_cny": float(row["price_cny"]) if isinstance(row.get("price_cny"), (int, float)) else None,
                "verified": True,
                "note": f"含机场往返、提前值机安检与提取行李约 {_FLIGHT_BUFFER_MIN} 分钟",
            }
            if best is None or (
                (cand["cost_cny"] if cand["cost_cny"] is not None else 99999.0, cand["door_to_door_min"])
                < (best["cost_cny"] if best["cost_cny"] is not None else 99999.0, best["door_to_door_min"])
            ):
                best = cand
    return best


def build_door_to_door_comparison(
    itinerary: dict[str, Any],
    messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Compare verified HSR vs FlyAI flight vs driving estimate on total door-to-door time & cost."""
    if not isinstance(itinerary, dict):
        return None
    req = itinerary.get("request_summary") if isinstance(itinerary.get("request_summary"), dict) else {}
    origin = str(req.get("origin") or "").strip().removesuffix("市")
    destination = str(req.get("destination") or itinerary.get("destination") or "").strip().removesuffix("市")
    if not origin or not destination or origin == destination:
        return None

    msgs = messages or []
    days = itinerary.get("days") or []
    departure_date = str(req.get("start_date") or (days[0].get("date") if days else "") or "")
    options: list[dict[str, Any]] = []
    rail_opt = _extract_rail_option(itinerary, msgs, origin=origin, destination=destination, departure_date=departure_date)
    if rail_opt:
        options.append(rail_opt)
    flight_opt = _extract_flight_option(msgs, origin=origin, destination=destination, departure_date=departure_date)
    if flight_opt:
        options.append(flight_opt)

    c_orig = _CITY_COORDS.get(origin)
    c_dest = _CITY_COORDS.get(destination)
    if c_orig and c_dest:
        road_km = round(_haversine_km(c_orig, c_dest) * 1.25)
        if road_km <= 1400:
            drive_min = round(road_km / 85.0 * 60.0) + (30 if road_km >= 350 else 10)
            options.append({
                "mode": "driving",
                "label": "自驾估算（油费+过路费参考）",
                "sample": f"公路里程约 {road_km} km",
                "line_haul_min": drive_min,
                "buffer_min": 0,
                "door_to_door_min": drive_min,
                "cost_cny": round(road_km * 1.15),
                "verified": False,
                "note": "估算含高速油费与通行费（不含过夜停车及节假日拥堵）",
            })

    if not options:
        return None

    for opt in options:
        opt["line_haul_label"] = _fmt_dur(opt["line_haul_min"])
        opt["door_to_door_label"] = _fmt_dur(opt["door_to_door_min"])

    options.sort(key=lambda item: item["door_to_door_min"])
    fastest = options[0]
    if rail_opt and flight_opt:
        diff = flight_opt["door_to_door_min"] - rail_opt["door_to_door_min"]
        if diff <= 20 and diff >= -20:
            verdict = "高铁与飞机门到门总耗时接近，建议按余票与票价差二选一。"
        elif diff > 20:
            verdict = f"计入机场往返与安检缓冲后，高铁门到门反而更快约 {diff} 分钟，且准点率更稳。"
        else:
            verdict = f"跨省距离较远，飞机门到门总耗时仍比高铁快约 {-diff} 分钟。"
    else:
        verdict = f"当前门到门最快为「{fastest['label']}」（总耗时约 {fastest['door_to_door_label']}）。"

    return {
        "origin": origin,
        "destination": destination,
        "departure_date": departure_date or None,
        "has_flight_quote": flight_opt is not None,
        "recommended_mode": fastest["mode"],
        "verdict": verdict,
        "options": options,
    }
