"""Keyless overseas city center coordinates and deterministic route estimates."""

from __future__ import annotations

import math
from typing import Any

# Curated WGS84 coordinates for major overseas and SAR/Taiwan destinations.
OVERSEAS_CITY_CENTERS: dict[str, dict[str, float]] = {
    "东京": {"longitude": 139.6917, "latitude": 35.6895},
    "大阪": {"longitude": 135.5023, "latitude": 34.6937},
    "京都": {"longitude": 135.7681, "latitude": 35.0116},
    "北海道": {"longitude": 141.3545, "latitude": 43.0618},
    "札幌": {"longitude": 141.3545, "latitude": 43.0618},
    "冲绳": {"longitude": 127.6809, "latitude": 26.2124},
    "福冈": {"longitude": 130.4017, "latitude": 33.5902},
    "名古屋": {"longitude": 136.9066, "latitude": 35.1815},
    "奈良": {"longitude": 135.8048, "latitude": 34.6851},
    "神户": {"longitude": 135.1955, "latitude": 34.6901},
    "首尔": {"longitude": 126.9780, "latitude": 37.5665},
    "济州岛": {"longitude": 126.5312, "latitude": 33.4996},
    "釜山": {"longitude": 129.0756, "latitude": 35.1796},
    "曼谷": {"longitude": 100.5018, "latitude": 13.7563},
    "普吉岛": {"longitude": 98.3923, "latitude": 7.8804},
    "清迈": {"longitude": 98.9853, "latitude": 18.7883},
    "芭提雅": {"longitude": 100.8825, "latitude": 12.9236},
    "新加坡": {"longitude": 103.8198, "latitude": 1.3521},
    "吉隆坡": {"longitude": 101.6869, "latitude": 3.1390},
    "槟城": {"longitude": 100.3327, "latitude": 5.4141},
    "巴厘岛": {"longitude": 115.1889, "latitude": -8.4095},
    "胡志明市": {"longitude": 106.6297, "latitude": 10.8231},
    "河内": {"longitude": 105.8342, "latitude": 21.0278},
    "岘港": {"longitude": 108.2022, "latitude": 16.0544},
    "悉尼": {"longitude": 151.2093, "latitude": -33.8688},
    "墨尔本": {"longitude": 144.9631, "latitude": -37.8136},
    "奥克兰": {"longitude": 174.7633, "latitude": -36.8485},
    "巴黎": {"longitude": 2.3522, "latitude": 48.8566},
    "伦敦": {"longitude": -0.1276, "latitude": 51.5072},
    "罗马": {"longitude": 12.4964, "latitude": 41.9028},
    "米兰": {"longitude": 9.1900, "latitude": 45.4642},
    "威尼斯": {"longitude": 12.3155, "latitude": 45.4408},
    "佛罗伦萨": {"longitude": 11.2558, "latitude": 43.7696},
    "瑞士": {"longitude": 8.5417, "latitude": 47.3769},
    "苏黎世": {"longitude": 8.5417, "latitude": 47.3769},
    "巴塞罗那": {"longitude": 2.1734, "latitude": 41.3851},
    "马德里": {"longitude": -3.7038, "latitude": 40.4168},
    "柏林": {"longitude": 13.4050, "latitude": 52.5200},
    "慕尼黑": {"longitude": 11.5820, "latitude": 48.1351},
    "维也纳": {"longitude": 16.3738, "latitude": 48.2082},
    "阿姆斯特丹": {"longitude": 4.9041, "latitude": 52.3676},
    "布拉格": {"longitude": 14.4378, "latitude": 50.0755},
    "纽约": {"longitude": -74.0060, "latitude": 40.7128},
    "洛杉矶": {"longitude": -118.2437, "latitude": 34.0522},
    "旧金山": {"longitude": -122.4194, "latitude": 37.7749},
    "西雅图": {"longitude": -122.3321, "latitude": 47.6062},
    "温哥华": {"longitude": -123.1207, "latitude": 49.2827},
    "多伦多": {"longitude": -79.3832, "latitude": 43.6532},
    "迪拜": {"longitude": 55.2708, "latitude": 25.2048},
    "马尔代夫": {"longitude": 73.5093, "latitude": 4.1755},
    "香港": {"longitude": 114.1694, "latitude": 22.3193},
    "澳门": {"longitude": 113.5439, "latitude": 22.1987},
    "台北": {"longitude": 121.5654, "latitude": 25.0330},
    "高雄": {"longitude": 120.3014, "latitude": 22.6273},
}


def resolve_overseas_center(destination: str | None) -> dict[str, float] | None:
    """Return WGS84 center coordinates for known overseas/SAR/TW destinations."""
    text = str(destination or "").strip().removesuffix("市")
    if not text:
        return None
    if text in OVERSEAS_CITY_CENTERS:
        return dict(OVERSEAS_CITY_CENTERS[text])
    for name, coords in OVERSEAS_CITY_CENTERS.items():
        if name in text:
            return dict(coords)
    return None


def overseas_distance_km(lng1: float, lat1: float, lng2: float, lat2: float) -> float:
    """Great-circle Haversine distance in kilometers between two WGS84 points."""
    rad = math.pi / 180.0
    dlat = (float(lat2) - float(lat1)) * rad
    dlng = (float(lng2) - float(lng1)) * rad
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(float(lat1) * rad) * math.cos(float(lat2) * rad) * math.sin(dlng / 2) ** 2
    )
    return 2 * 6_371.0 * math.asin(min(1.0, math.sqrt(a)))


def estimate_overseas_route(
    origin: tuple[float, float],
    destination: tuple[float, float],
    mode: str = "transit",
) -> dict[str, Any]:
    """Compute a keyless WGS84 distance and travel time estimate via Haversine."""
    lng1, lat1 = float(origin[0]), float(origin[1])
    lng2, lat2 = float(destination[0]), float(destination[1])
    straight_m = overseas_distance_km(lng1, lat1, lng2, lat2) * 1000.0
    road_m = max(100, round(straight_m * 1.28))
    speed_mps = 1.25 if mode == "walking" else 8.5 if mode == "driving" else 6.0
    duration_s = max(60, round(road_m / speed_mps))
    return {
        "mode": mode,
        "distance_m": road_m,
        "duration_s": duration_s,
        "duration_min": max(1, math.ceil(duration_s / 60)),
        "coordinate_system": "WGS84",
        "geometry": f"{lng1:.6f},{lat1:.6f};{lng2:.6f},{lat2:.6f}",
    }
