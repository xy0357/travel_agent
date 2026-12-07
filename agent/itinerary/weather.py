"""Match daily weather to a dated, local place without fetching new facts."""

import json
import math
from datetime import date, datetime, timedelta

from agent.itinerary.evidence import (
    _destination_kind,
    _is_valid_weather_timezone,
    _tool_context,
    _weather_location_matches,
    _weather_text,
    _weather_values_for_date,
)
from agent.itinerary.time_slots import shanghai_tz
from agent.maps.navigation import (
    is_overseas_itinerary,
    is_overseas_place,
    weather_coordinates,
)


def day_weather_places(raw: dict, day_index: int) -> list[dict]:
    days = raw.get("days") or []
    if not 0 <= day_index < len(days):
        return []
    ids = {identifier for item in days[day_index].get("items", []) for identifier in item.get("place_ids", [])}
    places = []
    for place in raw.get("map_places") or []:
        if day_index not in (place.get("day_indexes") or []) and place.get("id") not in ids:
            continue
        if (place.get("source") or {}).get("kind") != "tool":
            continue
        try:
            weather_coordinates(place)
        except (ValueError, TypeError, KeyError):
            continue
        places.append(place)
    return places


def _distance_km(first: tuple[float, float], second: tuple[float, float]) -> float:
    lng1, lat1, lng2, lat2 = map(math.radians, (*first, *second))
    value = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lng2 - lng1) / 2) ** 2
    return 12_742 * math.asin(min(1, math.sqrt(value)))


def weather_target(raw: dict, day_index: int, place_id: str | None = None) -> dict:
    places = day_weather_places(raw, day_index)
    if place_id:
        matches = [place for place in places if place.get("id") == place_id]
        if len(matches) != 1:
            raise ValueError("所选地点没有本日可靠坐标，请先补充该日地点后重试。")
        return matches[0]
    if not places:
        raise ValueError("该日缺少可靠地点坐标，请先在地图中补充定位后重试；也可自行查询天气。")
    anchor = places[0]
    if any(_distance_km(weather_coordinates(anchor), weather_coordinates(place)) > 5 for place in places[1:]):
        raise ValueError("本日包含多个城市或相距较远的地点，请选择要查询的地点。")
    return anchor


def validate_weather_date(raw: dict, day_index: int, selected_date: str) -> None:
    days = raw.get("days") or []
    if type(day_index) is not int or not 0 <= day_index < len(days):
        raise ValueError("请选择有效的行程日期。")
    if not isinstance(selected_date, str) or days[day_index].get("date") != selected_date:
        raise ValueError("所选日期与当前行程不一致，请刷新后重试。")
    request = raw.get("request_summary") or {}
    try:
        start = date.fromisoformat(request.get("start_date") or "")
        end = date.fromisoformat(request.get("end_date") or "")
        target = date.fromisoformat(selected_date)
    except (ValueError, TypeError):
        raise ValueError("出行日期尚未确定，请先补充实际日期；也可自行查询天气。") from None
    if not start <= target <= end:
        raise ValueError("所选日期不在当前行期内，请先确认行程日期。")
    today = datetime.now(shanghai_tz()).date()
    if not today <= target <= today + timedelta(days=14):
        raise ValueError("所选日期超出可查询的预报窗口（今天起14天），请临近出发时重试；也可自行查询天气。")


def weather_for_date(data, selected_date: str) -> tuple[dict, str] | None:
    values = _weather_values_for_date(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False), selected_date)
    if not values:
        return None
    code = values.get("weather_code")
    temperatures = [values.get(key) for key in ("temperature_2m_min", "temperature_2m_max")]
    if (type(code) not in {int, float} or not math.isfinite(code) or int(code) != code
            or all(value is None for value in temperatures)
            or any(value is not None and (type(value) not in {int, float} or not math.isfinite(value)) for value in temperatures)):
        return None
    if all(value is not None for value in temperatures) and temperatures[0] > temperatures[1]:
        return None
    text = _weather_text(values)
    return (values, text) if text else None


def existing_weather(raw: dict, messages: list[dict], day_index: int, place: dict | None = None) -> dict | None:
    """Bind only evidence whose request and returned row cover this place/day."""
    day = raw["days"][day_index]
    target_date = day.get("date")
    request = raw.get("request_summary") or {}
    try:
        target = date.fromisoformat(target_date)
        start = date.fromisoformat(request.get("start_date") or "")
        end = date.fromisoformat(request.get("end_date") or "")
    except (ValueError, TypeError):
        return None
    if not start <= target <= end or target > datetime.now(shanghai_tz()).date() + timedelta(days=14):
        return None
    if place is None:
        try:
            place = weather_target(raw, day_index)
        except ValueError:
            # With unresolved or multiple daily places, only the existing strict
            # destination geocode matcher may establish a single-city target.
            if day_weather_places(raw, day_index):
                return None
    destination = str(request.get("destination") or raw.get("destination") or "").strip()
    dest_kind = _destination_kind(destination)
    overseas = (
        is_overseas_itinerary(raw)
        or (place is not None and is_overseas_place(raw, place))
        or dest_kind == "overseas"
        or (dest_kind == "unknown" and bool(destination))
    )
    calls = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            args = function.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            if function.get("name") == "open_meteo__weather_forecast" and isinstance(args, dict):
                calls[call.get("id")] = args
    for message in reversed(messages):
        identifier = message.get("tool_call_id")
        args = calls.get(identifier)
        if not args or not _is_valid_weather_timezone(args.get("timezone"), domestic_cn=not overseas):
            continue
        start, end = args.get("start_date"), args.get("end_date")
        if not isinstance(start, str) or not isinstance(end, str) or not start <= target_date <= end:
            continue
        if place:
            try:
                point = float(args["longitude"]), float(args["latitude"])
                if not all(math.isfinite(value) for value in point) or not -180 <= point[0] <= 180 or not -90 <= point[1] <= 90:
                    continue
                if _distance_km(weather_coordinates(place), point) > 5:
                    continue
            except (TypeError, ValueError, KeyError):
                continue
        elif _weather_location_matches(messages, identifier, (raw.get("request_summary") or {}).get("destination", ""), target_date) is not True:
            continue
        results, _ = _tool_context([message])
        for result in results.get("open_meteo__weather_forecast", []):
            matched = weather_for_date(result, target_date)
            if matched is None:
                continue
            values, text = matched
            try:
                envelope = json.loads(message.get("content") or "{}")
            except (ValueError, TypeError):
                continue
            previous = (day.get("weather") or {}).get("source") or {}
            retrieved_at = envelope.get("fetched_at") or (envelope.get("meta") or {}).get("fetched_at")
            if not retrieved_at and previous.get("evidence_id") == identifier:
                retrieved_at = previous.get("retrieved_at")
            return {
                "text": text, "temp_min": values.get("temperature_2m_min"), "temp_max": values.get("temperature_2m_max"),
                **({"place_id": place["id"]} if place and place.get("id") else {}),
                "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": identifier,
                           "retrieved_at": retrieved_at,
                           "note": f"{place.get('name', '') if place else (raw.get('request_summary') or {}).get('destination', '')} · {target_date}"},
            }
    return None
