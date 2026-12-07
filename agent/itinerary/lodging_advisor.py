"""Spatial lodging centroid analyzer pairing sight coordinates with FlyAI hotels."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from agent.integrations.hotels import flyai_hotel_price_fetched_at
from agent.planning.requests import requested_places

_STATION_OR_AIRPORT_RE = re.compile(r"站|机场|航站楼|枢纽|高速口|服务区|码头")


def _haversine_km(lng1: float, lat1: float, lng2: float, lat2: float) -> float:
    r = 6371.0
    p1, l1, p2, l2 = map(math.radians, (lat1, lng1, lat2, lng2))
    dp, dl = p2 - p1, l2 - l1
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _extract_geo(raw: Any) -> tuple[float, float] | None:
    if not isinstance(raw, dict):
        return None
    lng_raw = raw.get("lng") if raw.get("lng") is not None else raw.get("longitude")
    lat_raw = raw.get("lat") if raw.get("lat") is not None else raw.get("latitude")
    try:
        lng, lat = float(lng_raw), float(lat_raw)
    except (TypeError, ValueError):
        return None
    if not (-180.0 <= lng <= 180.0 and -90.0 <= lat <= 90.0) or (lng == 0.0 and lat == 0.0):
        return None
    return lng, lat


def _decoded(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            val = json.loads(raw)
            return val if isinstance(val, dict) else {}
        except ValueError:
            return {}
    return {}


def pick_hotel_anchor_for_query(
    query: str,
    destination: str,
    slots: dict[str, Any] | None = None,
) -> str:
    """Pick the most relevant sight/district anchor to focus hotel search."""
    places = [p for p in requested_places(query) if not _STATION_OR_AIRPORT_RE.search(p)]
    if places:
        return places[0][:24]
    prefs = [str(p).strip() for p in ((slots or {}).get("preferences") or []) if p]
    if any("亲子" in p or "熊猫" in p for p in prefs) and "成都" in destination:
        return "春熙路"
    return ""


def analyze_lodging_centroid(
    itinerary: dict[str, Any],
    messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Compute optimal lodging centroid across sightseeing coordinates and rank FlyAI hotels."""
    if not isinstance(itinerary, dict):
        return None
    req = itinerary.get("request_summary") if isinstance(itinerary.get("request_summary"), dict) else {}
    destination = str(req.get("destination") or itinerary.get("destination") or "").strip()

    places_by_id: dict[str, dict[str, Any]] = {
        str(p["id"]): p
        for p in (itinerary.get("map_places") or [])
        if isinstance(p, dict) and p.get("id")
    }
    sight_points: list[tuple[str, float, float]] = []
    station_points: list[tuple[str, float, float]] = []
    seen_names: set[str] = set()

    for day in itinerary.get("days") or []:
        if not isinstance(day, dict):
            continue
        for item in day.get("items") or []:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "attraction").lower()
            title = str(item.get("title") or "").strip()
            coords = _extract_geo(item.get("geo"))
            if coords is None:
                for pid in item.get("place_ids") or []:
                    mp = places_by_id.get(str(pid))
                    if mp:
                        coords = _extract_geo(mp.get("geo"))
                        if coords is not None:
                            break
            if coords is None or not title or title in seen_names:
                continue
            seen_names.add(title)
            if kind == "transport" or _STATION_OR_AIRPORT_RE.search(title):
                station_points.append((title, coords[0], coords[1]))
            elif kind not in {"stay", "hotel", "lodging", "rest"}:
                sight_points.append((title, coords[0], coords[1]))

    if not sight_points:
        for p in itinerary.get("map_places") or []:
            if not isinstance(p, dict):
                continue
            name = str(p.get("name") or "").strip()
            coords = _extract_geo(p.get("geo"))
            if not name or coords is None or name in seen_names:
                continue
            if destination and name.removesuffix("市") == destination.removesuffix("市"):
                continue
            if _STATION_OR_AIRPORT_RE.search(name):
                station_points.append((name, coords[0], coords[1]))
            else:
                sight_points.append((name, coords[0], coords[1]))

    if not sight_points:
        return None

    c_lng = round(sum(p[1] for p in sight_points) / len(sight_points), 6)
    c_lat = round(sum(p[2] for p in sight_points) / len(sight_points), 6)
    dists = [_haversine_km(c_lng, c_lat, p[1], p[2]) for p in sight_points]
    avg_dist = round(sum(dists) / len(dists), 2)
    max_dist = round(max(dists), 2)
    closest = min(sight_points, key=lambda p: _haversine_km(c_lng, c_lat, p[1], p[2]))
    anchor_name = closest[0]

    commute_saved_min = 0
    if station_points:
        station = station_points[0]
        station_avg_km = sum(_haversine_km(station[1], station[2], p[1], p[2]) for p in sight_points) / len(sight_points)
        extra_km_per_day = max(0.0, (station_avg_km - avg_dist) * 2.0)
        # Urban transit/taxi door-to-door (~18 km/h effective average) -> minutes saved daily
        commute_saved_min = round(extra_km_per_day / 18.0 * 60.0)

    dest_short = str(req.get("destination") or itinerary.get("destination") or "").strip().removesuffix("市")
    candidates_by_name: dict[str, dict[str, Any]] = {}
    for msg in reversed(messages or []):
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            continue
        env = _decoded(msg.get("content"))
        if env.get("ok") is not True or env.get("tool") != "data__flyai_hotels":
            continue
        data = _decoded(env.get("data"))
        meta = _decoded(env.get("meta"))
        row_dest = str(data.get("destination") or "").strip().removesuffix("市")
        if dest_short and row_dest and row_dest != dest_short and dest_short not in row_dest and row_dest not in dest_short:
            continue
        for row in data.get("hotels") or []:
            if not isinstance(row, dict) or not row.get("name"):
                continue
            h_name = str(row["name"]).strip()
            h_geo = _extract_geo(row.get("geo"))
            dist_km = round(_haversine_km(c_lng, c_lat, h_geo[0], h_geo[1]), 2) if h_geo else None
            source_time = flyai_hotel_price_fetched_at(
                row, meta, check_in=req.get("start_date"), check_out=req.get("end_date"),
            )
            entry = {
                "name": h_name,
                "star": str(row.get("star") or ""),
                "nearby_poi": str(row.get("nearby_poi") or ""),
                "address": str(row.get("address") or ""),
                "price_cny": row.get("price_cny") if source_time else None,
                "distance_to_centroid_km": dist_km,
                "url": str(row.get("url") or ""),
            }
            existing = candidates_by_name.get(h_name)
            if existing is None or (existing.get("price_cny") is None and entry["price_cny"] is not None):
                candidates_by_name[h_name] = entry
    ranked_hotels: list[dict[str, Any]] = list(candidates_by_name.values())

    ranked_hotels.sort(
        key=lambda h: (
            h["distance_to_centroid_km"] if h["distance_to_centroid_km"] is not None else 999.0,
            float(h["price_cny"]) if isinstance(h.get("price_cny"), (int, float)) else 99999.0,
        )
    )

    if commute_saved_min >= 10 and station_points:
        recommendation = (
            f"本次 {len(sight_points)} 处主要景点的几何重心靠近「{anchor_name}」（平均辐射仅 {avg_dist} km），"
            f"住该片区比住「{station_points[0][0]}」附近每天少折腾约 {commute_saved_min} 分钟。"
        )
    else:
        recommendation = (
            f"本次 {len(sight_points)} 处景点重心位于「{anchor_name}」周边（平均距各景点 {avg_dist} km），"
            "建议优先沿该区域地铁站选址住宿。"
        )

    return {
        "destination": destination,
        "centroid": {"lng": c_lng, "lat": c_lat},
        "anchor_name": anchor_name,
        "sight_count": len(sight_points),
        "avg_distance_km": avg_dist,
        "max_distance_km": max_dist,
        "commute_saved_min_per_day": commute_saved_min,
        "recommendation": recommendation,
        "hotels": ranked_hotels[:5],
    }
