"""匹配真实工具证据与行程事实。"""

import json
import math
import re
import zoneinfo
from collections.abc import Iterable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agent.itinerary.rail_selection import rail_seats_available
from agent.planning.messages import is_user_request
from agent.schemas import (
    DayItem,
    Itinerary,
    Source,
    TransportItem,
    TransportStep,
    Weather,
)


def _rail_result_rows(envelope: dict[str, Any]) -> list[Any] | None:
    data = envelope.get("data")
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, list) else None


def iter_facts(itinerary: Itinerary) -> Iterable[tuple[str, Any]]:
    for index, transport in enumerate(itinerary.transport):
        yield f"transport[{index}]", transport
        for step_index, step in enumerate(transport.route_steps):
            yield f"transport[{index}].route_steps[{step_index}]", step
        for step_index, step in enumerate(transport.alternatives):
            yield f"transport[{index}].alternatives[{step_index}]", step
    for day_index, day in enumerate(itinerary.days):
        if day.weather:
            yield f"days[{day_index}].weather", day.weather
        for item_index, item in enumerate(day.items):
            yield f"days[{day_index}].items[{item_index}]", item


def _tool_context(
    messages: list[dict[str, Any]],
) -> tuple[dict[str, list[str]], list[str]]:
    successful: dict[str, list[str]] = {}
    failed: list[str] = []
    artifact_owners: dict[str, str] = {}
    for message in messages:
        if message.get("role") != "tool":
            continue
        try:
            envelope = json.loads(message.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        tool = str(envelope.get("tool") or "未知工具")
        if tool in {"local__submit_answer", "local__revise_answer", "local__validate_itinerary"}:
            continue
        if not envelope.get("ok"):
            failed.append(tool)
        elif tool not in {
            "local__submit_answer",
            "local__revise_answer",
            "local__validate_itinerary",
            "data__diandian_ask",
            "data__guide_search",
        }:
            data = envelope.get("data")
            successful.setdefault(tool, []).append(_stringify_tool_data(data))
            reference = (envelope.get("meta") or {}).get("ref")
            if isinstance(reference, str) and reference.startswith("artifact://"):
                artifact_owners[reference] = tool
                if tool == "data__amap_route":
                    original = _amap_artifact(reference)
                    if original is not None:
                        successful[tool].append(original)
            if tool == "local__read_artifact" and isinstance(data, dict):
                origin = artifact_owners.get(str(data.get("ref") or ""))
                content = data.get("content")
                if origin and isinstance(content, str):
                    successful.setdefault(origin, []).append(content)
    return successful, list(dict.fromkeys(failed))


def defer_failed_overnight_rail(
    payload: dict[str, Any], messages: list[dict[str, Any]]
) -> dict[str, Any]:
    """Move unsupported overnight railway claims out of same-day activities."""
    rail_tool = "rail__get-tickets"

    def unsupported(fact: DayItem | TransportItem) -> bool:
        return (
            fact.source.kind == "tool"
            and fact.source.tool == rail_tool
            and (fact.duration_min or 0) >= 24 * 60
        )

    try:
        itinerary = Itinerary.model_validate({"answer": "", **payload})
    except ValidationError:
        return payload
    pending = [
        (day, item)
        for day in itinerary.days
        for item in day.items
        if item.kind == "transport" and not item.fixed_time and unsupported(item)
    ]
    if not pending:
        return payload
    successful, failed = _tool_context(messages)
    if rail_tool not in failed or rail_tool in successful:
        return payload

    for day, item in pending:
        day.items.remove(item)
        note = f"{day.date}「{item.title}」的铁路班次、历时和抵达日期待确认，当日游览安排需按实际抵达时间复核。"
        if note not in itinerary.unconfirmed:
            itinerary.unconfirmed = [*itinerary.unconfirmed, note]
    for leg in itinerary.transport:
        if unsupported(leg):
            leg.source = Source(kind="inference", note="铁路查询未取得可核验车次。")
            leg.duration_min = leg.distance_km = leg.fare_cny = None
            leg.departure_window = None
            leg.summary = "跨日铁路车次、发到日期、历时和票价待确认。"
            leg.route_steps.clear()
            leg.alternatives.clear()
    result = itinerary.model_dump(mode="json", exclude_unset=True)
    if "answer" not in payload:
        result.pop("answer", None)
    return result


def _amap_artifact(reference: str) -> str | None:
    match = re.fullmatch(
        r"artifact://artifacts/(data_amap_route_[0-9a-f]{8}\.txt)", reference
    )
    if not match:
        return None
    from agent.paths import artifacts_dir

    try:
        root = Path(artifacts_dir()).resolve()
        target = (root / match.group(1)).resolve()
        if (
            target.parent != root
            or not target.is_file()
            or target.stat().st_size > 200_000
        ):
            return None
        return target.read_text(encoding="utf-8")
    except OSError:
        return None


def _stringify_tool_data(data: Any) -> str:
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except json.JSONDecodeError:
            return data
    return json.dumps(data, ensure_ascii=False)


def _has_tool_evidence(
    fact: Any, tool_results: dict[str, list[str]], *, day_date: str | None = None
) -> bool:
    """只在声明的成功工具结果中查找文本或精确数值证据。"""

    tool = fact.source.tool
    if not tool or tool in {"data__diandian_ask", "data__guide_search"} or tool not in tool_results:
        return False

    claim = _fact_text(fact)
    note = fact.source.note or ""
    for result in tool_results[tool]:
        if tool == "data__amap_route":
            if _amap_evidence(fact, result):
                return True
            continue
        if isinstance(fact, TransportItem):
            matched = _route_evidence(fact, result)
            if matched is not None:
                if matched:
                    return True
                continue
        if isinstance(fact, Weather):
            matched = _daily_weather_evidence(fact, result, day_date)
            if matched is not None:
                if matched:
                    return True
                continue
        if _fuzzy_find(claim, result) or _fuzzy_find(note, result):
            return True
        anchors = _evidence_anchors(claim, note)
        if anchors and all(_anchor_in_text(anchor, result) for anchor in anchors):
            return True
    return False


_IANA_TZ_RE = re.compile(
    r"^(?:Africa|America|Antarctica|Arctic|Asia|Atlantic|Australia|Europe|Indian|Pacific)"
    r"/[A-Za-z0-9_+-]+(?:/[A-Za-z0-9_+-]+)*$"
)
_NON_MAINLAND_SAR_TW = frozenset({"香港", "澳门", "台北", "高雄", "台湾"})


def _destination_kind(destination: str) -> str:
    """Classify destination as 'overseas', 'domestic_cn', or 'unknown'."""
    text = str(destination or "").strip()
    if not text:
        return "unknown"
    from agent.maps.overseas import resolve_overseas_center
    from agent.planning.intent import (
        _BROAD_DESTINATIONS,
        _DOMESTIC_CITIES,
        _EXTRA_DOMESTIC_CITIES,
        is_overseas_destination,
    )

    if (
        is_overseas_destination(text)
        or resolve_overseas_center(text) is not None
        or any(sar in text for sar in _NON_MAINLAND_SAR_TW)
    ):
        return "overseas"
    domestic_names = (_DOMESTIC_CITIES | _EXTRA_DOMESTIC_CITIES | set(_BROAD_DESTINATIONS)) - _NON_MAINLAND_SAR_TW
    if (
        text in domestic_names
        or text.removesuffix("市") in domestic_names
        or any(name in text for name in domestic_names if len(name) >= 2)
    ):
        return "domestic_cn"
    return "unknown"


def _is_valid_weather_timezone(tz: Any, *, domestic_cn: bool) -> bool:
    if domestic_cn:
        return tz == "Asia/Shanghai"
    if tz == "auto":
        return True
    if not isinstance(tz, str) or not _IANA_TZ_RE.fullmatch(tz):
        return False
    zones = zoneinfo.available_timezones()
    return not zones or tz in zones


def _weather_location_matches(
    messages: list[dict[str, Any]],
    evidence_id: str | None,
    destination: str,
    day_date: str | None = None,
) -> bool | None:
    """Match forecast coordinates to a successful destination geocode."""
    if not evidence_id or not destination:
        return None
    calls: dict[str, tuple[str, dict[str, Any]]] = {}
    for message in messages:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            name = function.get("name")
            args = function.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            if isinstance(name, str) and isinstance(args, dict) and isinstance(call.get("id"), str):
                calls[call["id"]] = (name, args)
    weather_call = calls.get(evidence_id)
    if not weather_call or weather_call[0] != "open_meteo__weather_forecast":
        return False
    weather_args = weather_call[1]
    dest_kind = _destination_kind(destination)
    if day_date:
        start_date, end_date = weather_args.get("start_date"), weather_args.get("end_date")
        if not isinstance(start_date, str) or not isinstance(end_date, str):
            return False
        if not start_date <= day_date <= end_date:
            return False
        if not _is_valid_weather_timezone(weather_args.get("timezone"), domestic_cn=(dest_kind == "domestic_cn")):
            return False

    target = _weather_city_key(destination)
    expected: tuple[float, float, str, bool] | None = None
    for message in messages:
        if message.get("role") != "tool":
            continue
        call = calls.get(message.get("tool_call_id"))
        if not call or call[0] != "data__amap_geocode":
            continue
        query = call[1]
        if _weather_city_key(query.get("address")) != target or _weather_city_key(query.get("city")) != target:
            continue
        try:
            envelope = json.loads(message.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(envelope, dict) or not envelope.get("ok") or envelope.get("tool") != "data__amap_geocode":
            continue
        data = envelope.get("data")
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                continue
        candidates = data.get("geocodes", []) if isinstance(data, dict) else data
        if not isinstance(candidates, list):
            candidates = [data] if isinstance(data, dict) else []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            raw_label = str(candidate.get("formatted_address") or candidate.get("name") or "")
            label = _weather_city_key(raw_label)
            if target not in label:
                continue
            try:
                lng, lat = map(float, str(candidate["location"]).split(","))
            except (KeyError, TypeError, ValueError):
                continue
            is_cn = dest_kind == "domestic_cn" or (
                dest_kind == "unknown" and not any(sar in raw_label for sar in _NON_MAINLAND_SAR_TW)
            )
            expected = (lng, lat, "GCJ-02", is_cn)
            break
        if expected:
            break
    if expected is None:
        anchor = _open_meteo_weather_anchor_with_country(
            messages, calls, target, allow_overseas=(dest_kind != "domestic_cn")
        )
        if anchor is not None:
            expected = anchor
    if expected is None:
        return False
    if day_date and expected[3] and not _is_valid_weather_timezone(weather_args.get("timezone"), domestic_cn=True):
        return False
    from agent.maps.navigation import weather_coordinates

    try:
        if expected[2] == "GCJ-02":
            lng, lat = weather_coordinates({
                "geo": {"lng": expected[0], "lat": expected[1]},
                "coordinate_system": expected[2],
            })
        else:
            lng, lat = expected[0], expected[1]
        queried_lat = float(weather_args["latitude"])
        queried_lng = float(weather_args["longitude"])
    except (KeyError, TypeError, ValueError):
        return False
    if (
        not math.isfinite(queried_lat)
        or not math.isfinite(queried_lng)
        or not -90 <= queried_lat <= 90
        or not -180 <= queried_lng <= 180
    ):
        return False
    lat1, lat2 = math.radians(lat), math.radians(queried_lat)
    delta_lat = lat2 - lat1
    delta_lng = math.radians(queried_lng - lng)
    haversine = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lng / 2) ** 2
    )
    distance_m = 6_371_000 * 2 * math.asin(math.sqrt(haversine))
    return distance_m <= 5_000


def _open_meteo_weather_anchor(
    messages: list[dict[str, Any]],
    calls: dict[str, tuple[str, dict[str, Any]]],
    target: str,
) -> tuple[float, float, str] | None:
    """Use one successful, destination-matching Open-Meteo geocode as fallback."""
    match = _open_meteo_weather_anchor_with_country(messages, calls, target, allow_overseas=False)
    return match[:3] if match is not None else None


def _open_meteo_weather_anchor_with_country(
    messages: list[dict[str, Any]],
    calls: dict[str, tuple[str, dict[str, Any]]],
    target: str,
    *,
    allow_overseas: bool = False,
) -> tuple[float, float, str, bool] | None:
    """Use one successful, destination-matching Open-Meteo geocode with CN indicator."""
    matches: list[tuple[float, float, str, bool]] = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        call = calls.get(message.get("tool_call_id"))
        if not call or call[0] != "open_meteo__geocoding":
            continue
        if _weather_city_key(call[1].get("name")) != target:
            continue
        try:
            envelope = json.loads(message.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if (
            not isinstance(envelope, dict)
            or not envelope.get("ok")
            or envelope.get("tool") != "open_meteo__geocoding"
        ):
            continue
        data = envelope.get("data")
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError:
                continue
        candidates = (
            data.get("results", [])
            if isinstance(data, dict)
            else data
        )
        if not isinstance(candidates, list):
            continue
        destination_matches = [
            candidate for candidate in candidates
            if isinstance(candidate, dict)
            and _weather_city_key(candidate.get("name")) == target
        ]
        administrative_matches = [
            candidate
            for candidate in destination_matches
            if target
            in {
                _weather_city_key(candidate.get("admin1")),
                _weather_city_key(candidate.get("admin2")),
            }
        ]
        if len(administrative_matches) == 1:
            destination_matches = administrative_matches
        if len(destination_matches) != 1:
            continue
        candidate = destination_matches[0]
        country_code = candidate.get("country_code")
        code_upper = str(country_code).upper() if country_code is not None else ""
        if not allow_overseas and country_code is not None and code_upper != "CN":
            continue
        try:
            lat = float(candidate["latitude"])
            lng = float(candidate["longitude"])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            not math.isfinite(lat)
            or not math.isfinite(lng)
            or not -90 <= lat <= 90
            or not -180 <= lng <= 180
        ):
            continue
        matches.append((lng, lat, "WGS84", code_upper == "CN" or not allow_overseas))
    return matches[0] if len(matches) == 1 else None


def _weather_city_key(value: Any) -> str:
    return re.sub(r"[\W_]+", "", str(value or "")).removesuffix("市").casefold()


def _rail_fact_evidence(
    fact: TransportItem | TransportStep,
    messages: list[dict[str, Any]],
    evidence_id: str | None,
    travel_date: str | None,
    requested_from: str | None = None,
    requested_to: str | None = None,
) -> bool:
    """Require one exact date, direction, station, train and seat candidate."""
    return _rail_fact_evidence_id(
        fact,
        messages,
        evidence_id,
        travel_date,
        requested_from,
        requested_to,
    ) is not None


def _unselected_roundtrip_summary(summary: str) -> bool:
    """Mixed directions without a primary train need itinerary-scoped binding."""
    clauses = re.split(r"[；;。]\s*(?:返程|回程)\s*[:：]?\s*", summary, maxsplit=1)
    return len(clauses) == 2 and not re.search(
        r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", clauses[0], re.IGNORECASE,
    )


def _main_rail_claim(claim: str) -> str:
    """Drop an explicitly marked alternative train from a rail claim.

    "推荐G1333次（11:57发/12:31到），二等座61元/人×3=183元。备选G2189（07:48发）。"
    must not read as two conflicting trains: the main plan is G1333.
    """
    return re.split(
        r"备选|或者|或乘|亦可选|备选方案|替代方案|备选车次|alternative",
        claim,
        maxsplit=1,
    )[0]


def _rail_fact_evidence_id(
    fact: TransportItem | TransportStep,
    messages: list[dict[str, Any]],
    evidence_id: str | None,
    travel_date: str | None,
    requested_from: str | None = None,
    requested_to: str | None = None,
) -> str | None:
    """Return the unique call ID backing an exact selected rail candidate."""
    if not travel_date:
        return None
    if isinstance(fact, TransportItem) and _unselected_roundtrip_summary(fact.summary or ""):
        return None
    calls: dict[str, dict[str, Any]] = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if function.get("name") != "rail__get-tickets":
                continue
            args = function.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            if isinstance(args, dict) and isinstance(call.get("id"), str):
                calls[call["id"]] = args

    def station_key(value: Any) -> str:
        return _rail_station_key(value)

    from_name, to_name = fact.from_name, fact.to_name
    claim = " ".join((
        getattr(fact, "route_name", None) or "", fact.mode,
        fact.instruction if isinstance(fact, TransportStep) else fact.summary,
    ))
    train_codes = set(re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE))
    if len(train_codes) != 1:
        return None
    seat_terms = {
        "商务座": ("商务座",),
        "一等座": ("一等座",),
        "二等座": ("二等座",),
        "硬卧": ("硬卧",),
        "软卧": ("软卧",),
        "硬座": ("硬座",),
        "无座": ("无座",),
    }
    seat = next((name for name in seat_terms if name in claim), None)
    if seat is None:
        return None
    matched_candidates: list[tuple[str, dict[str, Any]]] = []
    for message in messages:
        if message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        args = calls.get(call_id)
        if not args or (evidence_id and call_id != evidence_id):
            continue
        if args.get("date") != travel_date:
            continue
        if requested_from and requested_to:
            if not _rail_query_matches_scope(requested_from, args.get("fromStation")):
                continue
            if not _rail_query_matches_scope(requested_to, args.get("toStation")):
                continue
        elif not evidence_id:
            if not _rail_query_matches_scope(from_name, args.get("fromStation")):
                continue
            if not _rail_query_matches_scope(to_name, args.get("toStation")):
                continue
        try:
            envelope = json.loads(message.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(envelope, dict) or not envelope.get("ok") or envelope.get("tool") != "rail__get-tickets":
            continue
        data = _rail_result_rows(envelope)
        if not isinstance(data, list):
            continue
        for candidate in data:
            if not isinstance(candidate, dict):
                continue
            code = str(candidate.get("start_train_code") or "").upper()
            if code not in {value.upper() for value in train_codes}:
                continue
            if candidate.get("start_date") != travel_date:
                continue
            if station_key(candidate.get("from_station")) != station_key(from_name):
                continue
            if station_key(candidate.get("to_station")) != station_key(to_name):
                continue
            matched_candidates.append((call_id, candidate))

    if len(matched_candidates) != 1:
        return None
    call_id, candidate = matched_candidates[0]
    prices = candidate.get("prices")
    if not isinstance(prices, list):
        return None
    matching_prices = [
        row for row in prices
        if isinstance(row, dict) and row.get("seat_name") == seat
    ]
    if len(matching_prices) != 1:
        return None
    price = matching_prices[0]
    price_value = price.get("price")
    if (
        isinstance(price_value, bool)
        or not isinstance(price_value, (int, float))
        or not math.isfinite(float(price_value))
    ):
        return None
    fare = fact.fare_cny
    if fare is None or abs(float(price_value) - fare) > 0.01:
        return None
    stated_prices = [float(value) for value in re.findall(r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:元|人民币)", claim)]
    if any(abs(value - float(price_value)) > 0.01 for value in stated_prices):
        return None
    duration = fact.duration_min
    if duration is not None:
        duration_text = str(candidate.get("lishi") or "")
        duration_match = re.fullmatch(r"(\d+):(\d{2})", duration_text)
        if not duration_match or int(duration_match.group(1)) * 60 + int(duration_match.group(2)) != duration:
            return None
    if isinstance(fact, TransportStep) and fact.time_window:
        expected_time = f"{candidate.get('start_time', '')}-{candidate.get('arrive_time', '')}"
        if fact.time_window != expected_time:
            return None
    if isinstance(fact, TransportItem) and fact.departure_window:
        window = re.fullmatch(
            r"(?:(\d{4}-\d{2}-\d{2})\s+)?(\d{1,2}:\d{2})-"
            r"(?:(\d{4}-\d{2}-\d{2})\s+)?(\d{1,2}:\d{2})",
            fact.departure_window.strip(),
        )
        if (window is None or window[1] not in (None, travel_date)
                or (window[2], window[4]) != (candidate.get("start_time"), candidate.get("arrive_time"))):
            return None
    return call_id


def _verified_rail_candidate_for_transport(
    fact: TransportItem,
    messages: list[dict[str, Any]],
    travel_date: str | None,
) -> tuple[str, dict[str, Any], str, float] | None:
    """Return the unique candidate already proven by a flat rail transport fact."""
    if not travel_date or fact.fare_cny is None:
        return None
    evidence_id = _rail_fact_evidence_id(
        fact,
        messages,
        fact.source.evidence_id,
        travel_date,
        fact.from_name,
        fact.to_name,
    )
    if not evidence_id:
        return None

    claim = f"{fact.mode} {fact.summary}"
    train_codes = {
        value.upper()
        for value in re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE)
    }
    seats = {
        seat
        for seat in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
        if seat in claim
    }
    if len(train_codes) != 1 or len(seats) != 1:
        return None
    code = next(iter(train_codes))
    seat = next(iter(seats))
    candidates: list[tuple[dict[str, Any], float]] = []
    for message in messages:
        if message.get("role") != "tool" or message.get("tool_call_id") != evidence_id:
            continue
        try:
            envelope = json.loads(message.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(envelope, dict) or not envelope.get("ok") or envelope.get("tool") != "rail__get-tickets":
            continue
        data = _rail_result_rows(envelope)
        if not isinstance(data, list):
            continue
        for candidate in data:
            if not isinstance(candidate, dict):
                continue
            if (
                str(candidate.get("start_train_code") or "").upper() != code
                or candidate.get("start_date") != travel_date
                or _rail_station_key(candidate.get("from_station")) != _rail_station_key(fact.from_name)
                or _rail_station_key(candidate.get("to_station")) != _rail_station_key(fact.to_name)
            ):
                continue
            prices = candidate.get("prices")
            if not isinstance(prices, list):
                continue
            matching_prices = [
                row for row in prices
                if isinstance(row, dict) and row.get("seat_name") == seat
            ]
            if len(matching_prices) != 1:
                continue
            raw_price = matching_prices[0].get("price")
            if (
                isinstance(raw_price, bool)
                or not isinstance(raw_price, (int, float))
                or not math.isfinite(float(raw_price))
                or abs(float(raw_price) - fact.fare_cny) > 0.01
            ):
                continue
            candidates.append((candidate, float(raw_price)))
    if len(candidates) != 1:
        return None
    candidate, price = candidates[0]
    return evidence_id, candidate, seat, price


def _project_verified_rail_candidate_to_step(
    parent: TransportItem,
    step: TransportStep,
    messages: list[dict[str, Any]],
    travel_date: str | None,
) -> bool:
    """Fill a nested step's missing train code only from its verified flat candidate."""
    selected = _verified_rail_candidate_for_transport(parent, messages, travel_date)
    if selected is None:
        return False
    evidence_id, candidate, seat, fare = selected
    code = str(candidate.get("start_train_code") or "").upper()
    expected_time = f"{candidate.get('start_time', '')}-{candidate.get('arrive_time', '')}"
    duration_text = str(candidate.get("lishi") or "")
    duration_match = re.fullmatch(r"(\d+):(\d{2})", duration_text)
    if not code or not duration_match:
        return False
    duration = int(duration_match.group(1)) * 60 + int(duration_match.group(2))
    if (
        step.source.kind != "tool"
        or step.source.tool != "rail__get-tickets"
        or (step.source.evidence_id and step.source.evidence_id != evidence_id)
        or _rail_station_key(step.from_name) != _rail_station_key(candidate.get("from_station"))
        or _rail_station_key(step.to_name) != _rail_station_key(candidate.get("to_station"))
    ):
        return False
    if step.route_name and step.route_name.upper() != code:
        return False
    step_claim = f"{step.mode} {step.instruction}"
    claimed_codes = {
        value.upper()
        for value in re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", step_claim, re.IGNORECASE)
    }
    claimed_seats = {
        value
        for value in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
        if value in step_claim
    }
    if claimed_codes and claimed_codes != {code}:
        return False
    if claimed_seats and claimed_seats != {seat}:
        return False
    if step.time_window and step.time_window != expected_time:
        return False
    if step.duration_min is not None and step.duration_min != duration:
        return False
    if step.fare_cny is not None and abs(step.fare_cny - fare) > 0.01:
        return False

    step.route_name = code
    step.source.evidence_id = evidence_id
    return True


def _verified_nested_rail_selection(
    fact: TransportItem,
    messages: list[dict[str, Any]],
    travel_date: str,
    seat_name: str,
    requested_from: str | None,
    requested_to: str | None,
) -> tuple[bool, set[tuple[str, str]]]:
    """Recover a parent selection only from strictly verified forward steps."""
    selections: set[tuple[str, str]] = set()
    has_rail_steps = False
    all_verified = True
    for step in fact.route_steps:
        if not any(
            word in step.mode.casefold()
            for word in ("rail", "train", "高铁", "铁路", "火车", "动车组", "复兴号")
        ):
            continue
        has_rail_steps = True
        if (
            step.source.kind != "tool"
            or step.source.tool != "rail__get-tickets"
            or _rail_station_key(step.from_name) != _rail_station_key(fact.from_name)
            or _rail_station_key(step.to_name) != _rail_station_key(fact.to_name)
            or (
                fact.source.evidence_id
                and step.source.evidence_id
                and fact.source.evidence_id != step.source.evidence_id
            )
        ):
            all_verified = False
            continue
        claim = " ".join((step.route_name or "", step.instruction, step.mode))
        codes = {
            code.upper()
            for code in re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", claim, re.IGNORECASE)
        }
        seats = {
            seat for seat in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
            if seat in claim
        }
        evidence_id = _rail_fact_evidence_id(
            step, messages, step.source.evidence_id or fact.source.evidence_id,
            travel_date, requested_from, requested_to,
        )
        if not evidence_id or len(codes) != 1 or seats != {seat_name}:
            all_verified = False
            continue
        selections.add((evidence_id, next(iter(codes))))
    return has_rail_steps and all_verified, selections


def _user_locks_rail_selection(
    messages: list[dict[str, Any]], origin: str, destination: str
) -> bool:
    # Only the user's own requests can lock a station. Repair prompts quote the
    # model's draft ("10-26上午出发"), which must not read as a user's lock.
    user_messages = [
        str(message.get("content") or "").strip()
        for message in messages
        if is_user_request(message)
    ]
    if not user_messages:
        return True
    user_text = "\n".join(user_messages)
    # 无法证明方向与城市时保持保守。
    if not (
        _rail_query_matches_scope(origin, user_text)
        and _rail_query_matches_scope(destination, user_text)
    ):
        return True
    # 只有"用户自己点名了车站"才算锁站。压缩过的请求、只说"上午/二等座/某车次"
    # 都不构成对车站的要求：车次与时刻是事实，车站由查询结果决定。
    return bool(
        re.search(
            r"站|虹桥|浦东|松江|南站|东站|西站|北站|机场",
            user_text,
            re.IGNORECASE,
        )
    )


def _city_level_station_change_allowed(
    messages: list[dict[str, Any]], origin: str | None, destination: str | None
) -> bool:
    return bool(
        origin
        and destination
        and not _rail_station_specific(origin)
        and not _rail_station_specific(destination)
        and not _user_locks_rail_selection(messages, origin, destination)
    )


def _city_level_nested_rail_choice(
    fact: TransportItem,
    messages: list[dict[str, Any]],
    travel_date: str,
    seat_name: str,
    requested_from: str | None,
    requested_to: str | None,
    travelers: int | None = None,
) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """Match one explicit nested train selection to one city-query result."""
    if (
        not requested_from
        or not requested_to
        or not _city_level_station_change_allowed(messages, requested_from, requested_to)
    ):
        return None

    rail_steps = [
        step
        for step in fact.route_steps
        if any(
            word in step.mode.casefold()
            for word in ("rail", "train", "高铁", "铁路", "火车", "动车组", "复兴号")
        )
    ]
    if len(rail_steps) != 1:
        return None
    step = rail_steps[0]
    if (
        step.source.kind != "tool"
        or step.source.tool != "rail__get-tickets"
        or _rail_station_key(step.from_name) != _rail_station_key(fact.from_name)
        or _rail_station_key(step.to_name) != _rail_station_key(fact.to_name)
    ):
        return None

    step_claim = " ".join((step.route_name or "", step.mode, step.instruction))
    step_codes = {
        value.upper()
        for value in re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", step_claim, re.IGNORECASE)
    }
    parent_codes = {
        value.upper()
        for value in re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", fact.summary or "", re.IGNORECASE)
    }
    if not step_codes and not step.route_name and len(parent_codes) == 1:
        step_codes = parent_codes
    seats = {
        value
        for value in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
        if value in step_claim
    }
    parent_seats = {
        value
        for value in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
        if value in (fact.summary or "")
    }
    if (
        len(step_codes) != 1
        or parent_codes and parent_codes != step_codes
        or seats and seats != {seat_name}
        or parent_seats and parent_seats != {seat_name}
        or not step.time_window
        or not re.fullmatch(r"\d{1,2}:[0-5]\d-\d{1,2}:[0-5]\d", step.time_window)
        or step.duration_min is None
        or step.duration_min <= 0
    ):
        return None
    selected_code = next(iter(step_codes))
    calls: dict[str, list[tuple[str, dict[str, Any] | None]]] = {}
    results: dict[str, list[dict[str, Any]]] = {}
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                call_id = call.get("id")
                if not isinstance(call_id, str) or not call_id or call_id != call_id.strip():
                    continue
                function = call.get("function") or {}
                name = function.get("name") if isinstance(function.get("name"), str) else ""
                arguments = function.get("arguments") or {}
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except (TypeError, json.JSONDecodeError):
                        arguments = None
                calls.setdefault(call_id, []).append(
                    (name, arguments if isinstance(arguments, dict) else None)
                )
        elif message.get("role") == "tool":
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str) and call_id:
                results.setdefault(call_id, []).append(message)

    choices: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for call_id, call_rows in calls.items():
        if len(call_rows) != 1 or call_rows[0][0] != "rail__get-tickets":
            continue
        arguments = call_rows[0][1]
        if (
            not arguments
            or arguments.get("date") != travel_date
            or _rail_station_specific(arguments.get("fromStation"))
            or _rail_station_specific(arguments.get("toStation"))
            or not _rail_query_matches_scope(requested_from, arguments.get("fromStation"))
            or not _rail_query_matches_scope(requested_to, arguments.get("toStation"))
            or (fact.source.evidence_id and fact.source.evidence_id != call_id)
            or (step.source.evidence_id and step.source.evidence_id != call_id)
            or len(results.get(call_id, [])) != 1
        ):
            continue
        message = results[call_id][0]
        try:
            envelope = json.loads(message.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if (
            not isinstance(envelope, dict)
            or envelope.get("ok") is not True
            or envelope.get("tool") != "rail__get-tickets"
        ):
            continue
        data = _rail_result_rows(envelope)
        if not isinstance(data, list):
            continue
        for candidate in data:
            if not isinstance(candidate, dict):
                continue
            if (
                str(candidate.get("start_train_code") or "").upper() != selected_code
                or candidate.get("start_date") != travel_date
                or candidate.get("arrive_date") not in (None, travel_date)
            ):
                continue
            actual_from = candidate.get("from_station")
            actual_to = candidate.get("to_station")
            if (
                not isinstance(actual_from, str)
                or not actual_from.strip()
                or not isinstance(actual_to, str)
                or not actual_to.strip()
                or _rail_station_key(actual_from) == _rail_station_key(actual_to)
            ):
                continue
            forward = (
                _rail_query_matches_scope(arguments.get("fromStation"), actual_from)
                and _rail_query_matches_scope(arguments.get("toStation"), actual_to)
            )
            reverse = (
                _rail_query_matches_scope(arguments.get("fromStation"), actual_to)
                and _rail_query_matches_scope(arguments.get("toStation"), actual_from)
            )
            if reverse and not forward:
                continue
            start = str(candidate.get("start_time") or "")
            arrive = str(candidate.get("arrive_time") or "")
            expected_window = f"{start}-{arrive}"
            duration_match = re.fullmatch(r"(\d+):([0-5]\d)", str(candidate.get("lishi") or ""))
            if (
                not re.fullmatch(r"\d{1,2}:[0-5]\d", start)
                or not re.fullmatch(r"\d{1,2}:[0-5]\d", arrive)
                or step.time_window != expected_window
                or duration_match is None
            ):
                continue
            duration = int(duration_match.group(1)) * 60 + int(duration_match.group(2))
            if (
                duration != step.duration_min
                or fact.duration_min is not None and fact.duration_min != duration
                or fact.departure_window and not fact.departure_window.startswith(f"{start}-")
            ):
                continue
            prices = candidate.get("prices")
            if not isinstance(prices, list):
                continue
            matching_prices = [
                row for row in prices
                if isinstance(row, dict)
                and row.get("seat_name") == seat_name
                and rail_seats_available(row.get("num"), travelers)
                and type(row.get("price")) in (int, float)
                and math.isfinite(float(row["price"]))
                and row["price"] >= 0
            ]
            if len(matching_prices) != 1:
                continue
            price = matching_prices[0]
            fare = float(price["price"])
            if (
                step.fare_cny is not None and abs(step.fare_cny - fare) > 0.01
                or fact.fare_cny is not None and abs(fact.fare_cny - fare) > 0.01
            ):
                continue
            choices.append((call_id, candidate, price))
    return choices[0] if len(choices) == 1 else None


def _bind_rail_candidate(
    fact: TransportItem,
    messages: list[dict[str, Any]],
    travel_date: str | None,
    seat_name: str | None,
    requested_from: str | None = None,
    requested_to: str | None = None,
    *,
    travelers: int | None = None,
) -> bool:
    """Replace a vague sourced train claim with one real, available query candidate."""
    if not travel_date or not seat_name:
        return False
    if _unselected_roundtrip_summary(fact.summary or ""):
        return False
    calls: dict[str, dict[str, Any]] = {}
    call_counts: dict[str, int] = {}
    result_counts: dict[str, int] = {}
    for message in messages:
        if message.get("role") == "assistant":
            call_rows = message.get("tool_calls") or []
        else:
            call_rows = []
        for call in call_rows:
            call_id = call.get("id")
            if isinstance(call_id, str) and call_id:
                call_counts[call_id] = call_counts.get(call_id, 0) + 1
            function = call.get("function") or {}
            if function.get("name") != "rail__get-tickets":
                continue
            args = function.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    continue
            if isinstance(args, dict) and isinstance(call_id, str):
                calls[call_id] = args
        if message.get("role") == "tool":
            result_id = message.get("tool_call_id")
            if isinstance(result_id, str) and result_id:
                result_counts[result_id] = result_counts.get(result_id, 0) + 1

    eligible_choices: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    claimed_codes = {
        code.upper()
        for code in re.findall(
            r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", fact.summary or "", re.IGNORECASE
        )
    }
    if len(claimed_codes) > 1:
        return False
    nested_verified, nested_selections = _verified_nested_rail_selection(
        fact, messages, travel_date, seat_name, requested_from, requested_to,
    )
    if len(nested_selections) > 1 or (
        claimed_codes
        and any(code not in claimed_codes for _evidence_id, code in nested_selections)
    ):
        return False
    stated_prices = [
        float(match[0] or match[1])
        for match in re.findall(
            r"(?<!\d)(\d+(?:\.\d+)?)\s*(?:元|人民币)|[¥￥]\s*(\d+(?:\.\d+)?)",
            fact.summary or "",
        )
    ]
    city_level_nested_choice = _city_level_nested_rail_choice(
        fact, messages, travel_date, seat_name, requested_from, requested_to, travelers
    )
    rail_steps = [
        step for step in fact.route_steps
        if any(
            word in step.mode.casefold()
            for word in ("rail", "train", "高铁", "铁路", "火车", "动车组", "复兴号")
        )
    ]
    nested_claimed_codes = {
        value.upper()
        for step in rail_steps
        for value in re.findall(
            r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)",
            " ".join((step.route_name or "", step.mode, step.instruction)),
            re.IGNORECASE,
        )
    }
    placeholder = rail_steps[0] if len(rail_steps) == 1 else None
    unselected_rail_step = bool(
        placeholder is not None
        and not claimed_codes
        and not nested_claimed_codes
        and not placeholder.route_name
        and placeholder.time_window is None
        and placeholder.duration_min is None
        and placeholder.walk_min is None
        and not fact.departure_window
        and fact.duration_min is None
        and _rail_station_key(placeholder.from_name) == _rail_station_key(fact.from_name)
        and _rail_station_key(placeholder.to_name) == _rail_station_key(fact.to_name)
        and placeholder.source.tool in (None, "rail__get-tickets")
        and not re.search(
            r"\d|[零一二三四五六七八九十两]+(?:点|分|元)|[¥￥站]"
            r"|上午|下午|早上|晚上|中午|凌晨|傍晚|夜间",
            placeholder.instruction,
        )
        and not any(
            seat in f"{fact.summary} {placeholder.instruction}" and seat != seat_name
            for seat in ("商务座", "一等座", "二等座", "软卧", "硬卧", "硬座", "无座")
        )
    )
    for message in messages:
        call_id = message.get("tool_call_id")
        args = calls.get(call_id)
        if message.get("role") != "tool" or not args or args.get("date") != travel_date:
            continue
        if requested_from and requested_to:
            if not _rail_query_matches_scope(requested_from, args.get("fromStation")):
                continue
            if not _rail_query_matches_scope(requested_to, args.get("toStation")):
                continue
        elif not (
            _rail_station_compatible(fact.from_name, args.get("fromStation"))
            and _rail_station_compatible(fact.to_name, args.get("toStation"))
        ):
            continue
        try:
            envelope = json.loads(message.get("content", ""))
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(envelope, dict) or not envelope.get("ok") or envelope.get("tool") != "rail__get-tickets":
            continue
        data = _rail_result_rows(envelope)
        if not isinstance(data, list):
            continue
        for candidate in data:
            if not isinstance(candidate, dict) or candidate.get("start_date") != travel_date:
                continue
            station_pair_matches_fact = (
                _rail_station_key(candidate.get("from_station"))
                == _rail_station_key(fact.from_name)
                and _rail_station_key(candidate.get("to_station"))
                == _rail_station_key(fact.to_name)
            )
            if not station_pair_matches_fact:
                query_from, query_to = args.get("fromStation"), args.get("toStation")
                if not (
                    _city_level_station_change_allowed(
                        messages, requested_from, requested_to
                    )
                    and call_counts.get(call_id) == 1
                    and result_counts.get(call_id) == 1
                    and not _rail_station_specific(query_from)
                    and not _rail_station_specific(query_to)
                    and _rail_query_matches_scope(requested_from, query_from)
                    and _rail_query_matches_scope(requested_to, query_to)
                ):
                    continue
                # Unselected placeholders may be completed from a unique result;
                # concrete nested selections must pass the strict matcher.
                if rail_steps and (
                    city_level_nested_choice is None
                    or city_level_nested_choice[0] != call_id
                    or city_level_nested_choice[1] != candidate
                ) and (
                    not unselected_rail_step or any(
                        source.evidence_id not in (None, call_id)
                        for source in (fact.source, placeholder.source)
                    )
                ):
                    continue
                candidate_code = str(candidate.get("start_train_code") or "").upper()
                if (
                    len(nested_claimed_codes) > 1
                    or nested_claimed_codes and candidate_code not in nested_claimed_codes
                ):
                    continue
            if requested_from and _rail_station_specific(requested_from) and not _rail_station_compatible(requested_from, candidate.get("from_station")):
                continue
            if requested_to and _rail_station_specific(requested_to) and not _rail_station_compatible(requested_to, candidate.get("to_station")):
                continue
            if not requested_from and not _rail_station_compatible(fact.from_name, candidate.get("from_station")):
                continue
            if not requested_to and not _rail_station_compatible(fact.to_name, candidate.get("to_station")):
                continue
            query_from = args.get("fromStation")
            query_to = args.get("toStation")
            forward_matches = (
                _rail_query_matches_scope(query_from, candidate.get("from_station"))
                and _rail_query_matches_scope(query_to, candidate.get("to_station"))
            )
            reverse_matches = (
                _rail_query_matches_scope(query_from, candidate.get("to_station"))
                and _rail_query_matches_scope(query_to, candidate.get("from_station"))
            )
            if reverse_matches and not forward_matches:
                continue
            matching_prices = [
                row for row in candidate.get("prices", [])
                if isinstance(row, dict) and row.get("seat_name") == seat_name
                and rail_seats_available(row.get("num"), travelers)
                and isinstance(row.get("price"), (int, float))
                and not isinstance(row.get("price"), bool)
                and math.isfinite(float(row.get("price")))
            ] if isinstance(candidate.get("prices"), list) else []
            if len(matching_prices) == 1:
                if not station_pair_matches_fact and unselected_rail_step:
                    fares = [fact.fare_cny, placeholder.fare_cny, *stated_prices]
                    if any(
                        fare is not None and (
                            not math.isfinite(fare)
                            or abs(fare - float(matching_prices[0]["price"])) > 0.01
                        )
                        for fare in fares
                    ):
                        continue
                eligible_choices.append((call_id, candidate, matching_prices[0]))

    code_matches = [
        choice for choice in eligible_choices
        if str(choice[1].get("start_train_code") or "").upper() in claimed_codes
    ]
    price_matches = [
        choice for choice in eligible_choices
        if not stated_prices
        or all(abs(float(choice[2]["price"]) - stated) <= 0.01 for stated in stated_prices)
    ]
    if city_level_nested_choice is not None:
        choices = [city_level_nested_choice]
    elif len(claimed_codes) == 1 and len(code_matches) == 1:
        # A unique date/direction/seat candidate with the claimed train code is
        # sufficient to correct a model-supplied fare from the same result.
        choices = code_matches
    elif len(eligible_choices) == 1:
        # If the query returned only one usable candidate for this exact
        # direction/date/seat, its source is stronger than conflicting model
        # details. Multiple candidates remain unresolved.
        choices = eligible_choices
    elif not claimed_codes and len(price_matches) == 1:
        choices = price_matches
    elif not claimed_codes and nested_verified and len(nested_selections) == 1:
        nested_evidence_id, nested_code = next(iter(nested_selections))
        choices = [
            choice for choice in eligible_choices
            if choice[0] == nested_evidence_id
            and str(choice[1].get("start_train_code") or "").upper() == nested_code
            and _rail_station_key(choice[1].get("from_station")) == _rail_station_key(fact.from_name)
            and _rail_station_key(choice[1].get("to_station")) == _rail_station_key(fact.to_name)
        ]
    else:
        return False
    if len(choices) != 1:
        return False
    call_id, candidate, price = choices[0]
    train = str(candidate.get("start_train_code") or "").upper()
    if nested_selections and nested_selections != {(call_id, train)}:
        return False
    start = str(candidate.get("start_time") or "")
    arrive = str(candidate.get("arrive_time") or "")
    duration_match = re.fullmatch(r"(\d+):(\d{2})", str(candidate.get("lishi") or ""))
    if not train or not start or not arrive or not duration_match:
        return False
    duration = int(duration_match.group(1)) * 60 + int(duration_match.group(2))
    fare = float(price["price"])
    evidence = Source(
        kind="tool", tool="rail__get-tickets", evidence_id=call_id,
        confidence=0.95,
        note=f"同一条 {travel_date} 候选：{train} {start}-{arrive}，{seat_name} ¥{fare:g}",
    )
    availability = str(price.get("num") or "未返回")
    if re.fullmatch(r"[GDKTZCS]\d{1,5}", fact.mode, re.IGNORECASE):
        fact.mode = "rail"
    fact.from_name = f"{candidate['from_station']}站"
    fact.to_name = f"{candidate['to_station']}站"
    fact.duration_min = duration
    fact.fare_cny = fare
    fact.departure_window = f"{start}-{arrive}"
    fact.summary = f"{train}次，{start}-{arrive}，{seat_name} ¥{fare:g}（查询时余票：{availability}）"
    fact.source = evidence.model_copy(deep=True)
    fact.route_steps = [TransportStep(
        time_window=f"{start}-{arrive}", mode=fact.mode,
        from_name=fact.from_name, to_name=fact.to_name,
        route_name=train, duration_min=duration, fare_cny=fare,
        instruction=f"乘坐{train}次列车{seat_name}，查询时余票：{availability}。",
        source=evidence.model_copy(deep=True),
    )]
    fact.alternatives = []
    return True


def _rail_station_compatible(first: Any, second: Any) -> bool:
    left = _rail_station_key(first)
    right = _rail_station_key(second)
    return bool(left and right and (left == right or left in right or right in left))


def _rail_station_key(value: Any) -> str:
    return (
        re.sub(r"[\W_]+", "", str(value or ""))
        .removesuffix("站")
        .removesuffix("市")
        .casefold()
    )


_RAIL_STATION_CITY_ALIASES: dict[str, str] = {
    "福田": "深圳",
    "光明城": "深圳",
    "平湖": "深圳",
    "坂田": "深圳",
    "西九龙": "香港",
    "红磡": "香港",
    "汉口": "武汉",
    "武昌": "武汉",
    "金山北": "上海",
    "南翔北": "上海",
    "安亭北": "上海",
    "安亭西": "上海",
    "练塘": "上海",
    "清河": "北京",
    "庆盛": "广州",
    "新塘": "广州",
    "虎门": "东莞",
    "常平": "东莞",
    "樟木头": "东莞",
    "沙坪坝": "重庆",
    "双流机场": "成都",
    "双流西": "成都",
    "犀浦": "成都",
    "天府机场": "成都",
    "余杭": "杭州",
    "临平南": "杭州",
    "钱塘": "杭州",
    "滨海": "天津",
    "滨海西": "天津",
    "滨海北": "天津",
    "塘沽": "天津",
    "武清": "天津",
    "顺德": "佛山",
    "顺德学院": "佛山",
    "容桂": "佛山",
    "三水南": "佛山",
    "前山": "珠海",
    "明珠": "珠海",
    "唐家湾": "珠海",
    "仙林": "南京",
    "江宁": "南京",
    "江宁西": "南京",
    "阳澄湖": "苏州",
    "盛泽": "苏州",
    "惠山": "无锡",
    "新郑机场": "郑州",
    "肥东": "合肥",
    "肥西": "合肥",
}


def _rail_station_city(value: Any) -> str | None:
    return _RAIL_STATION_CITY_ALIASES.get(_rail_station_key(value))


def _rail_station_specific(value: Any) -> bool:
    key = _rail_station_key(value)
    return bool(
        "站" in str(value or "")
        or re.search(r"(?:东|西|南|北|虹桥)$", key)
        or key in _RAIL_STATION_CITY_ALIASES
    )


def _rail_query_matches_scope(expected: Any, queried: Any) -> bool:
    expected_key = _rail_station_key(expected)
    queried_key = _rail_station_key(queried)
    if not expected_key or not queried_key:
        return False
    expected_city = _rail_station_city(expected_key)
    queried_city = _rail_station_city(queried_key)
    if _rail_station_specific(expected):
        # A city-level ticket search can still return an exact station pair.
        # The returned candidate is checked against the itinerary below.
        if expected_key == queried_key or expected_key.startswith(queried_key):
            return True
        return bool(
            expected_city
            and not _rail_station_specific(queried)
            and expected_city == queried_key
        )
    return bool(
        expected_key == queried_key
        or expected_key in queried_key
        or queried_key in expected_key
        or (queried_city and queried_city == expected_key)
        or (expected_city and expected_city == queried_key)
    )


def _rail_summary_agrees(
    item: TransportItem,
    verified_steps: list[TransportStep],
    travelers: int | None = None,
) -> bool:
    """Check the primary rail summary against sourced fares and traveler count."""
    if _unselected_roundtrip_summary(item.summary or ""):
        return False
    summary, _ = _split_rail_summary_alternatives(item.summary or "")
    fares = [step.fare_cny for step in verified_steps if step.fare_cny is not None]
    amount_pattern = re.compile(
        r"(?:[¥￥]\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:元|人民币))"
    )
    for match in amount_pattern.finditer(summary):
        amount = float(match.group(1) or match.group(2))
        prefix = summary[max(0, match.start() - 16):match.start()]
        group_total = bool(re.search(r"(?:共|合计|总计)\s*[:：]?\s*$", prefix))
        if group_total:
            if type(travelers) is not int or travelers < 1:
                return False
            expected = sum(fares) * travelers
            if not fares or abs(amount - expected) > 0.01:
                return False
        elif not any(abs(amount - fare) <= 0.01 for fare in fares):
            return False
    durations = {step.duration_min for step in verified_steps if step.duration_min is not None}
    if item.duration_min is not None and item.duration_min not in durations:
        return False
    codes = {code.upper() for code in re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", summary, re.IGNORECASE)}
    verified_codes = {
        code.upper()
        for step in verified_steps
        for code in re.findall(r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)", " ".join((step.route_name or "", step.mode, step.instruction)), re.IGNORECASE)
    }
    if codes and not codes.issubset(verified_codes):
        return False
    stated_times = set(re.findall(r"(?<!\d)\d{1,2}:\d{2}\s*[-—至到]\s*\d{1,2}:\d{2}(?!\d)", summary))
    verified_times = {step.time_window for step in verified_steps if step.time_window}
    return not any(
        re.sub(r"\s+", "", window)
        not in {re.sub(r"\s+", "", value) for value in verified_times}
        for window in stated_times
    )


def _split_rail_summary_alternatives(summary: str) -> tuple[str, str | None]:
    marker = re.search(
        r"(?:[，,;；。|]\s*|\s+)(?:已核验\s*)?(?:备选|候选|备用|替代|可选)"
        r"(?:车次|列车)?\s*[:：]?\s*"
        r"(?=[GDKTZCS]\d{1,5}(?:\b|[/、,，;；。\s]))",
        summary,
    )
    if marker is None:
        return summary, None
    primary = summary[:marker.start()].rstrip(" \t,，;；。|/")
    if not primary:
        return summary, None
    return primary, summary[marker.end():]


_AMAP_QUANTITY = re.compile(
    r"(?<![\d.])(\d+(?:\.\d+)?)\s*(公里|分钟|km|米|秒)", re.IGNORECASE
)


_AMAP_TIME = re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)")


_AMAP_LINE = re.compile(r"(?:地铁)?\d+(?:号线|路)")


def _amap_route_data(result: str) -> dict[str, Any] | None:
    try:
        data = json.loads(result)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    if not isinstance(data.get("routes"), list):
        compact = data.get("summary")
        if isinstance(compact, str):
            try:
                compact = json.loads(compact)
            except json.JSONDecodeError:
                return None
        if not isinstance(compact, dict):
            return None
        data = compact
    if not isinstance(data.get("routes"), list):
        return None
    return data


def _walking_route_instruction(route: dict[str, Any]) -> str:
    instructions = [
        step["instruction"].strip()
        for step in route.get("steps") or []
        if isinstance(step, dict)
        and isinstance(step.get("instruction"), str)
        and step["instruction"].strip()
    ]
    return "按查询路线依次步行：" + (
        "；".join(instructions) if instructions else "按导航步行至目的地。"
    )


_TRANSIT_ROUTE_INSTRUCTION = "按已查询的公共交通方案出行；运营状态请出行前复查。"
_DRIVING_ROUTE_INSTRUCTION = "按已查询的驾车路线行驶，注意景区停车位与出发前实时路况。"


def _amap_evidence(fact: Any, result: str) -> bool:
    data = _amap_route_data(result)
    if data is None:
        return False
    mode = data.get("mode")
    if isinstance(fact, TransportItem) and (
        mode != fact.mode
        and not (mode == "driving" and fact.mode in {"drive", "taxi"})
        and not (mode == "walking" and fact.mode == "walk")
    ):
        return False

    if isinstance(fact, TransportStep) and (
        fact.instruction.startswith("按查询路线依次步行：")
        or fact.instruction == _TRANSIT_ROUTE_INSTRUCTION
        or fact.instruction == _DRIVING_ROUTE_INSTRUCTION
    ):
        walking = fact.instruction.startswith("按查询路线依次步行：")
        driving = fact.instruction == _DRIVING_ROUTE_INSTRUCTION
        expected_mode = "walking" if walking else ("driving" if driving else "transit")
        if (
            mode != expected_mode
            or fact.mode != expected_mode
            or fact.route_name is not None
            or fact.fare_cny is not None
            or not walking and fact.time_window is not None
        ):
            return False
        matching = []
        for route in data["routes"]:
            if not isinstance(route, dict):
                continue
            duration = route.get("duration_s")
            distance = route.get("distance_m")
            if not all(
                _amap_number(value)
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and float(value) > 0
                for value in (duration, distance)
            ):
                continue
            minutes = math.ceil(float(duration) / 60)
            expected_instruction = (
                _walking_route_instruction(route)
                if walking
                else (_DRIVING_ROUTE_INSTRUCTION if driving else _TRANSIT_ROUTE_INSTRUCTION)
            )
            if (
                fact.instruction == expected_instruction
                and fact.duration_min == minutes
                and (fact.walk_min == minutes if walking else fact.walk_min is None)
                and fact.source.note
                == f"查询返回 {float(duration):g} 秒、{float(distance):g} 米"
            ):
                matching.append(route)
        return len(matching) == 1

    note = fact.source.note or ""
    claim = " ".join((note, _fact_text(fact)))
    quantities = _AMAP_QUANTITY.findall(claim)
    times = _AMAP_TIME.findall(claim)
    lines = _AMAP_LINE.findall(claim)
    exact_step_route = fact.route_name if isinstance(fact, TransportStep) else None
    if not (quantities or times or lines or exact_step_route):
        return False
    for route in data["routes"]:
        if not isinstance(route, dict):
            continue
        candidates = (
            [route] if not isinstance(fact, TransportStep) else _amap_segments(route)
        )
        for candidate in candidates:
            text = json.dumps(candidate, ensure_ascii=False, default=str)
            if not all(
                _amap_quantity_matches(value, unit, text) for value, unit in quantities
            ):
                continue
            if not all(time in text for time in times):
                continue
            if not all(line in text for line in lines):
                continue
            if isinstance(fact, TransportItem):
                if fact.fare_cny is not None and (
                    not _amap_number(route.get("fare_cny"))
                    or abs(float(route["fare_cny"]) - fact.fare_cny) > 0.01
                ):
                    continue
                distance = route.get("distance_m")
                if fact.distance_km is not None and (
                    not _amap_number(distance)
                    or abs(float(distance) / 1000 - fact.distance_km) > 0.00501
                ):
                    continue
                duration = route.get("duration_s")
                if fact.duration_min is not None and (
                    not _amap_number(duration)
                    or math.ceil(float(duration) / 60) != fact.duration_min
                ):
                    continue
            if isinstance(fact, TransportStep):
                if fact.fare_cny is not None:
                    continue
                if exact_step_route and exact_step_route not in text:
                    continue
            if isinstance(fact, DayItem) and not note.strip():
                continue
            if isinstance(fact, DayItem) and fact.kind == "transport":
                duration = route.get("duration_s")
                if (
                    not _amap_number(duration)
                    or not math.isfinite(float(duration))
                    or float(duration) <= 0
                    or fact.duration_min != math.ceil(float(duration) / 60)
                ):
                    continue
            return True
    return False


def _amap_segments(route: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = [
        step for step in route.get("steps", []) if isinstance(step, dict)
    ]
    for segment in route.get("segments") or []:
        if not isinstance(segment, dict):
            continue
        walking = segment.get("walking")
        if isinstance(walking, dict):
            candidates.append(walking)
        buslines = (
            segment.get("buslines") or (segment.get("bus") or {}).get("buslines") or []
        )
        for line in buslines:
            if isinstance(line, dict):
                candidate = dict(line)
                for old, new in (
                    ("station_start_time", "start_time"),
                    ("station_end_time", "end_time"),
                ):
                    value = line.get(old)
                    if isinstance(value, str) and len(value) == 4 and value.isdigit():
                        candidate[new] = f"{value[:2]}:{value[2:]}"
                candidates.append(candidate)
    for step in route.get("steps") or []:
        if isinstance(step, dict):
            candidates.append(step)
    return candidates


def _amap_number(value: Any) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return value is not None


def _amap_quantity_matches(value: str, unit: str, text: str) -> bool:
    number = float(value)
    tolerance = 0.001
    if unit.lower() in {"公里", "km"}:
        number *= 1000
        tolerance = 500 / (10 ** len(value.partition(".")[2])) if "." in value else 500
    elif unit == "分钟":
        durations = re.finditer(
            r"\"duration_s\"\s*:\s*\"?(\d+(?:\.\d+)?)",
            text,
        )
        return any(math.ceil(float(match.group(1)) / 60) == number for match in durations)
    for match in re.finditer(r"(?<![\d.])-?\d+(?:\.\d+)?(?![\d.])", text):
        if abs(float(match.group()) - number) <= tolerance + 0.001:
            return True
    return False


def _route_evidence(fact: TransportItem, result: str) -> bool | None:
    details = re.search(
        r"Route \(driving\):\s*(\d+(?:\.\d+)?)\s*km,\s*~?\s*(\d+)\s*min",
        result,
        re.IGNORECASE,
    )
    if details:
        return (
            fact.distance_km is not None
            and fact.duration_min is not None
            and fact.mode in {"drive", "taxi"}
            and float(details.group(1)) == fact.distance_km
            and int(details.group(2)) == fact.duration_min
        )

    distance = re.search(
        r"The route distance is\s*(\d+(?:\.\d+)?)\s*kilometers\.?",
        result,
        re.IGNORECASE,
    )
    if distance:
        return (
            fact.distance_km is not None
            and fact.duration_min is None
            and fact.mode in {"drive", "taxi", "walk"}
            and float(distance.group(1)) == fact.distance_km
        )
    return None


def _daily_weather_evidence(
    fact: Weather, result: str, day_date: str | None
) -> bool | None:
    try:
        data = json.loads(result)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("daily"), dict):
        return None
    daily = data["daily"]
    dates = daily.get("time")
    if not isinstance(dates, list):
        return False
    stated_date = re.search(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", fact.source.note or "")
    date = stated_date.group() if stated_date else day_date
    if date not in dates:
        return False
    index = dates.index(date)

    def matches(field: str, expected: float) -> bool:
        values = daily.get(field)
        return (
            isinstance(values, list)
            and index < len(values)
            and isinstance(values[index], (int, float))
            and values[index] == expected
        )

    if fact.temp_min is not None and not matches("temperature_2m_min", fact.temp_min):
        return False
    if fact.temp_max is not None and not matches("temperature_2m_max", fact.temp_max):
        return False
    claims = (
        (r"WMO\s*(\d+)", "weather_code"),
        (r"降水(?:量)?(?:约)?\s*(\d+(?:\.\d+)?)\s*(?:毫米|mm)", "precipitation_sum"),
        (r"降水概率\s*(\d+(?:\.\d+)?)\s*%", "precipitation_probability_max"),
    )
    for pattern, field in claims:
        claim = re.search(pattern, fact.text, re.IGNORECASE)
        if claim and not matches(field, float(claim.group(1))):
            return False
    code_values = daily.get("weather_code")
    if isinstance(code_values, list) and index < len(code_values):
        expected_terms = _weather_terms(code_values[index])
        stated = fact.text
        if expected_terms and not any(term in stated for term in expected_terms):
            return False
        if expected_terms and _weather_claim_conflicts(stated, code_values[index]):
            return False
    stated_temperatures = re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:至|到|~|～|—|-)\s*(-?\d+(?:\.\d+)?)\s*(?:℃|°C|摄氏度)", fact.text, re.IGNORECASE)
    if stated_temperatures and fact.temp_min is not None and fact.temp_max is not None:
        low, high = map(float, stated_temperatures[0])
        if abs(low - fact.temp_min) > 0.6 or abs(high - fact.temp_max) > 0.6:
            return False
    if (
        fact.temp_min is not None
        or fact.temp_max is not None
        or any(re.search(pattern, fact.text, re.IGNORECASE) for pattern, _ in claims)
    ):
        return True
    return None


def _weather_values_for_date(result: str, day_date: str) -> dict[str, Any] | None:
    try:
        data = json.loads(result)
    except json.JSONDecodeError:
        return None
    pending = [data]
    for _ in range(8):
        if not pending:
            break
        value = pending.pop(0)
        if isinstance(value, str):
            try:
                pending.append(json.loads(value))
            except json.JSONDecodeError:
                continue
        elif isinstance(value, dict):
            daily = value.get("daily")
            dates = daily.get("time") if isinstance(daily, dict) else None
            if isinstance(dates, list) and day_date in dates:
                index = dates.index(day_date)
                values = {}
                for key in (
                    "weather_code",
                    "temperature_2m_min",
                    "temperature_2m_max",
                    "precipitation_sum",
                ):
                    column = daily.get(key)
                    if isinstance(column, list) and index < len(column):
                        values[key] = column[index]
                if "weather_code" in values and (
                    "temperature_2m_min" in values
                    or "temperature_2m_max" in values
                ):
                    return values
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return None


def _weather_text(values: dict[str, Any]) -> str | None:
    try:
        code = int(values["weather_code"])
    except (KeyError, TypeError, ValueError):
        return None
    descriptions = {
        0: "晴",
        1: "晴间多云",
        2: "多云",
        3: "阴",
        45: "雾",
        48: "雾",
        51: "毛毛雨",
        53: "小雨",
        55: "小雨",
        56: "冻雨",
        57: "冻雨",
        61: "小雨",
        63: "中雨",
        65: "大雨",
        66: "冻雨",
        67: "冻雨",
        71: "小雪",
        73: "中雪",
        75: "大雪",
        77: "雪粒",
        80: "阵雨",
        81: "阵雨",
        82: "强阵雨",
        85: "阵雪",
        86: "强阵雪",
        95: "雷雨",
        96: "雷雨伴冰雹",
        99: "强雷雨伴冰雹",
    }
    description = descriptions.get(code)
    if not description:
        return None
    parts = [description]
    for key, label in (("temperature_2m_min", "最低"), ("temperature_2m_max", "最高")):
        value = values.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            parts.append(f"{label}{value:g}°C")
    precipitation = values.get("precipitation_sum")
    if isinstance(precipitation, (int, float)) and not isinstance(precipitation, bool):
        parts.append(f"降水{precipitation:g}毫米")
    return "，".join(parts)


def _weather_terms(code: Any) -> tuple[str, ...]:
    """Chinese labels compatible with Open-Meteo's WMO daily weather code."""
    try:
        value = int(code)
    except (TypeError, ValueError):
        return ()
    if value == 0:
        return ("晴",)
    if value == 1:
        return ("晴", "少云")
    if value == 2:
        return ("多云", "晴间多云", "局部多云")
    if value == 3:
        return ("阴",)
    if value in {45, 48}:
        return ("雾",)
    if value in {51, 53, 55, 56, 57}:
        return ("雨", "毛毛雨", "冻雨")
    if value in {61, 63, 65, 66, 67, 80, 81, 82}:
        return ("雨", "阵雨", "降水")
    if value in {71, 73, 75, 77, 85, 86}:
        return ("雪", "降雪")
    if value in {95, 96, 99}:
        return ("雷", "雷暴")
    return ()


def _weather_claim_conflicts(text: str, code: Any) -> bool:
    code_to_category = {
        0: "clear", 1: "mixed", 2: "cloud", 3: "overcast",
        45: "fog", 48: "fog",
        51: "rain", 53: "rain", 55: "rain", 56: "rain", 57: "rain",
        61: "rain", 63: "rain", 65: "rain", 66: "rain", 67: "rain",
        71: "snow", 73: "snow", 75: "snow", 77: "snow", 80: "rain",
        81: "rain", 82: "rain", 85: "snow", 86: "snow",
        95: "thunder", 96: "thunder", 99: "thunder",
    }
    try:
        category = code_to_category.get(int(code))
    except (TypeError, ValueError):
        category = None
    if category is None:
        return False
    if category == "mixed":
        return any(term in text for term in ("大雨", "暴雨", "降雪", "雷暴", "浓雾"))
    forbidden = {
        "clear": ("雨", "雪", "雷", "雾"),
        "cloud": ("雨", "雪", "雷", "雾"),
        "overcast": ("雨", "雪", "雷", "雾"),
        "fog": ("雨", "雪", "雷"),
        "rain": ("晴", "多云", "阴", "降雪", "雷暴"),
        "snow": ("晴", "多云", "阴", "降雨", "雷暴"),
        "thunder": ("晴", "多云", "阴", "降雪"),
    }.get(category, ())
    if category in {"clear", "cloud", "overcast"} and "晴间多云" in text:
        return False
    return any(term in text for term in forbidden)


def _evidence_anchors(*texts: str) -> list[str]:
    """提取时间、日期及带小数/单位的数值，支持结构化结果的自然语言概括。"""

    combined = " ".join(texts)
    primary_patterns = (
        r"(?<!\d)\d{1,2}:\d{2}(?!\d)",
        r"(?<![\d.])-?\d+\.\d+(?![\d.])",
        r"(?<![\d.])-?\d+(?=\s*(?:km|公里|分钟|小时|℃|°C|mm|毫米))(?![\d.])",
    )
    anchors: list[str] = []
    for pattern in primary_patterns:
        anchors.extend(re.findall(pattern, combined, flags=re.IGNORECASE))
    if anchors:
        return list(dict.fromkeys(anchors))
    return list(
        dict.fromkeys(re.findall(r"(?<!\d)\d{4}-\d{1,2}-\d{1,2}(?!\d)", combined))
    )


def _anchor_in_text(anchor: str, text: str) -> bool:
    return re.search(rf"(?<![\d.]){re.escape(anchor)}(?![\d.])", text) is not None


def _fact_text(fact: Any) -> str:
    parts = [
        getattr(fact, "summary", ""),
        getattr(fact, "instruction", ""),
        getattr(fact, "route_name", "") or "",
        getattr(fact, "from_name", ""),
        getattr(fact, "to_name", ""),
        getattr(fact, "title", ""),
        getattr(fact, "text", ""),
        getattr(fact, "tips", "") or "",
    ]
    return " ".join(part for part in parts if part)


def _fuzzy_find(needle: str, haystack: str, threshold: float = 0.75) -> bool:
    if not needle or not haystack:
        return False
    if needle in haystack:
        return True
    length = len(needle)
    for size in (length, max(8, length // 2)):
        for start in range(0, max(1, len(haystack) - size + 1), max(1, size // 2)):
            chunk = haystack[start : start + size]
            if SequenceMatcher(None, needle, chunk).ratio() >= threshold:
                return True
    return False
