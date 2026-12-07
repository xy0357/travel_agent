"""Public navigation links; unresolved or unknown-datum places use name search."""

import math
from urllib.parse import urlencode


def resolved_place(raw: dict, name: str, ids=()) -> dict | None:
    places = raw.get("map_places") or []
    matches = [p for p in places if p.get("id") in (ids or [])]
    if not matches:
        matches = [p for p in places if p.get("name") == name]
    return matches[0] if len(matches) == 1 else None


def valid_geo(place: dict | None) -> bool:
    geo = (place or {}).get("geo") or {}
    lng, lat = geo.get("lng"), geo.get("lat")
    return all(isinstance(n, (float, int)) and not isinstance(n, bool) and math.isfinite(n) for n in (lng, lat)) and abs(lng) <= 180 and abs(lat) <= 90 and (lng != 0 or lat != 0)


def gcj02_to_wgs84(lng: float, lat: float) -> tuple[float, float]:
    """Approximate GCJ-02 to WGS84 conversion inside mainland China."""
    if not (72.004 <= lng <= 137.8347 and .8293 <= lat <= 55.8271):
        return lng, lat
    x, y, pi = lng - 105, lat - 35, math.pi
    common = (20 * math.sin(6 * x * pi) + 20 * math.sin(2 * x * pi)) * 2 / 3
    dlat = -100 + 2 * x + 3 * y + .2 * y * y + .1 * x * y + .2 * math.sqrt(abs(x)) + common
    dlat += (20 * math.sin(y * pi) + 40 * math.sin(y / 3 * pi)) * 2 / 3
    dlat += (160 * math.sin(y / 12 * pi) + 320 * math.sin(y * pi / 30)) * 2 / 3
    dlng = 300 + x + 2 * y + .1 * x * x + .1 * x * y + .1 * math.sqrt(abs(x)) + common
    dlng += (20 * math.sin(x * pi) + 40 * math.sin(x / 3 * pi)) * 2 / 3
    dlng += (150 * math.sin(x / 12 * pi) + 300 * math.sin(x / 30 * pi)) * 2 / 3
    rad = lat / 180 * pi
    magic = 1 - .006693421622965943 * math.sin(rad) ** 2
    dlat = dlat * 180 / ((6378245 * (1 - .006693421622965943) / (magic * math.sqrt(magic))) * pi)
    dlng = dlng * 180 / (6378245 / math.sqrt(magic) * math.cos(rad) * pi)
    return lng - dlng, lat - dlat


def weather_coordinates(place: dict) -> tuple[float, float]:
    """Same approximate GCJ correction as the existing OSM map renderer."""
    if not valid_geo(place) or place.get("coordinate_system") not in {"GCJ-02", "WGS84"}:
        raise ValueError("Unverified coordinate system")
    lng, lat = place["geo"]["lng"], place["geo"]["lat"]
    if place["coordinate_system"] == "WGS84":
        return lng, lat
    return gcj02_to_wgs84(lng, lat)


_HK_MO_TW_NAMES = ("香港", "澳门", "台北", "高雄", "台湾")


def is_overseas_place(raw: dict, place: dict | None = None) -> bool:
    """Return True when the destination or WGS84 coordinate uses OSM outside mainland China."""
    from agent.maps.overseas import resolve_overseas_center

    destination = str((raw.get("request_summary") or {}).get("destination") or raw.get("destination") or "").strip()
    is_wgs84 = valid_geo(place) and place.get("coordinate_system") == "WGS84"
    if destination and (resolve_overseas_center(destination) is not None or any(name in destination for name in _HK_MO_TW_NAMES)):
        if all(sar not in destination for sar in _HK_MO_TW_NAMES):
            return True
        if is_wgs84:
            return True
    if is_wgs84:
        lat, lng = place["geo"]["lat"], place["geo"]["lng"]
        if not (18.0 <= lat <= 54.0 and 72.004 <= lng <= 137.8347):
            return True
        if 21.8 <= lat <= 25.35 and 119.3 <= lng <= 122.1:
            return True
        if (22.180 <= lat <= 22.215 and 113.530 <= lng <= 113.560) or (
            22.108 <= lat <= 22.180 and 113.548 <= lng <= 113.595
        ):
            return True
        if (22.15 <= lat <= 22.44 and 113.83 <= lng <= 114.45) or (
            22.44 < lat <= 22.505 and 113.95 <= lng <= 114.36
        ):
            return True
    return False


def is_overseas_itinerary(raw: dict) -> bool:
    """Return True when an itinerary targets an overseas destination or overseas WGS84 places."""
    if is_overseas_place(raw):
        return True
    return any(
        is_overseas_place(raw, place)
        for place in (raw.get("map_places") or [])
        if isinstance(place, dict)
    )


def place_link(raw: dict, name: str, ids=()) -> str:
    place = resolved_place(raw, name, ids)
    if valid_geo(place) and place.get("coordinate_system") == "GCJ-02":
        params = {
            "src": "travel-agent",
            "callnative": "1",
            "position": f"{place['geo']['lng']},{place['geo']['lat']}",
            "name": place["name"],
            "coordinate": "gaode",
        }
        return "https://uri.amap.com/marker?" + urlencode(params)
    destination = str((raw.get("request_summary") or {}).get("destination") or raw.get("destination") or "").strip()
    if is_overseas_place(raw, place) or (place is None and is_overseas_itinerary(raw)):
        if valid_geo(place) and place.get("coordinate_system") == "WGS84":
            lat, lng = place["geo"]["lat"], place["geo"]["lng"]
            return f"https://www.openstreetmap.org/?{urlencode({'mlat': lat, 'mlon': lng})}#map=16/{lat}/{lng}"
        query = " ".join(part for part in (destination, name) if part).strip() or name
        return "https://www.openstreetmap.org/search?" + urlencode({"query": query})
    params = {"src": "travel-agent", "callnative": "1", "keyword": f"{destination} {name}".strip(), "city": destination}
    return "https://uri.amap.com/search?" + urlencode(params)


def route_link(raw: dict, leg: dict) -> str:
    origin = resolved_place(raw, leg.get("from_name", ""), [leg.get("from_place_id")])
    target = resolved_place(raw, leg.get("to_name", ""), [leg.get("to_place_id")])
    if all(valid_geo(p) and p.get("coordinate_system") == "GCJ-02" for p in (origin, target)):
        mode = leg.get("mode", "")
        params = {"from": f"{origin['geo']['lng']},{origin['geo']['lat']},{origin['name']}", "to": f"{target['geo']['lng']},{target['geo']['lat']},{target['name']}", "mode": "walk" if mode in {"walking", "步行"} else "car" if mode in {"driving", "驾车", "出租车"} else "bus", "src": "travel-agent", "callnative": "1"}
        return "https://uri.amap.com/navigation?" + urlencode(params)
    if (
        all(valid_geo(p) and p.get("coordinate_system") == "WGS84" for p in (origin, target))
        and (is_overseas_place(raw, origin) or is_overseas_place(raw, target))
    ):
        mode = leg.get("mode", "")
        engine = "fossgis_osrm_foot" if mode in {"walking", "步行"} else "fossgis_osrm_car"
        route = f"{origin['geo']['lat']},{origin['geo']['lng']};{target['geo']['lat']},{target['geo']['lng']}"
        return "https://www.openstreetmap.org/directions?" + urlencode({"engine": engine, "route": route})
    return place_link(raw, leg.get("to_name", ""), [leg.get("to_place_id")])
