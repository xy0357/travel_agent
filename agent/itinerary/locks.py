"""Recognize positive booking and time locks without treating denials as facts."""

import re
from copy import deepcopy
from datetime import UTC, datetime, timedelta  # noqa: F401
from datetime import date as date_type
from decimal import Decimal
from typing import Any

from agent.itinerary.time_slots import shanghai_tz


def has_explicit_lock(text: str) -> bool:
    for match in re.finditer(r"已预订|已订|已预约|预约成功|预订成功|已支付|不可退|固定|锁定", text):
        if match.group() == "固定" and not re.search(
            r"^(?:时间|时段|时刻|场次|预约|安排|活动|行程|班次)|^[。；;，,\s]*$",
            text[match.end():],
        ) and not re.search(r"(?:时间|时段|时刻|场次|预约|安排|活动|行程|班次)(?:已)?$", text[:match.start()]):
            continue
        prefix = text[max(0, match.start() - 80):match.start()]
        if re.search(r"(?:禁止|不能|不允许|不得|不要|不许)(?:取消|解除)\s*$", prefix):
            return True
        if re.search(r"(?:不|未|尚未|没有|并非|非|不是|无需|取消|解除|不代表)\s*$", prefix):
            continue
        if re.search(r"(?:不|未|并未)(?:把|将)[^。；;\n]{0,60}(?:视为|当作)\s*$", prefix):
            continue
        return True
    return False


_RAIL_TOOL = "rail__get-tickets"


def _source(item: dict) -> dict:
    source = item.get("source")
    return source if isinstance(source, dict) else {}


def _rows(value) -> list[dict]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def invalid_fact_paths_from_errors(errors: list[dict]) -> dict[str, str | None]:
    """Retain the validator's concrete proof before releasing an existing evidence ID."""
    return {error["path"]: error.get("invalid_evidence_id") for error in errors
            if error.get("code") in {"rail_evidence_mismatch", "rail_fact_unverified", "route_fact_unverified"}
            and re.fullmatch(r"/(?:transport/\d+(?:/(?:route_steps|alternatives)/\d+)?|days/\d+/items/\d+)",
                             str(error.get("path") or ""))}


def _booked(item: dict) -> bool:
    source = _source(item)
    return bool(item.get("fixed_time") or source.get("kind") == "tool" and source.get("evidence_id")
                and re.search(r"booking|appointment|reservation", str(source.get("tool") or ""), re.IGNORECASE)
                or has_explicit_lock(" ".join(
        [str(item.get(key) or "") for key in ("summary", "instruction", "tips")]
        + [str(source.get("note") or "")])))


def _rail(item: dict) -> bool:
    return _source(item).get("tool") == _RAIL_TOOL and bool(_source(item).get("evidence_id"))


def is_time_locked(item: dict) -> bool:
    return _booked(item) or _rail(item)


def _invalid_fact(record: dict, paths: dict[str, str | None] | None) -> bool:
    item = record["item"]
    evidence_id = _source(item).get("evidence_id")
    return (record["path"] in (paths or {})
            and (not evidence_id or isinstance(paths, dict) and paths.get(record["path"]) == evidence_id)
            and _source(item).get("kind") != "user"
            and not _booked({**item, "fixed_time": False}))


def _orphan_local_fact(record: dict, after: dict) -> bool:
    from pydantic import ValidationError

    from agent.itinerary.routes import _is_local_route_source
    from agent.itinerary.schedule import ordered_route_edges, required_transport
    from agent.maps.places import place_matches
    from agent.schemas import Itinerary

    item = record["item"]
    if (not re.fullmatch(r"/transport/\d+", record["path"]) or record["railway"] or _booked(item)
            or not _is_local_route_source(_source(item).get("tool"))
            or any(_source(new).get("evidence_id") == _source(item).get("evidence_id")
                   for leg in _rows(after.get("transport")) for new in [leg, *_rows(leg.get("route_steps"))])):
        return False
    try:
        itinerary = Itinerary.model_validate({"answer": "", **after})
    except (ValidationError, TypeError):
        return False
    _, warnings = ordered_route_edges(itinerary)
    relevant_days = {index for index, day in enumerate(itinerary.days)
                     if record["date"] is None or day.date == record["date"]}
    if not relevant_days or any(warning["day_index"] in relevant_days for warning in warnings):
        return False
    requirements = [row for row in required_transport(itinerary)
                    if row.day_index in relevant_days and row.kind != "intercity"]
    return bool(requirements) and not any(
        place_matches(str(item.get("from_name") or ""), row.from_name)
        and place_matches(str(item.get("to_name") or ""), row.to_name)
        for row in requirements
    )


def _rail_title_identity(title: str) -> tuple[str, ...] | None:
    title = re.split(r"[（(]", title, maxsplit=1)[0].strip()
    route = re.fullmatch(r"(.+?)\s*(?:→|->|至|到)\s*(.+)", title)
    if route:
        return "route", route[1].strip(), route[2].strip()
    endpoint = re.fullmatch(r"(.+?)(出发|到达|抵达)", title)
    if endpoint:
        return ("from" if endpoint[2] == "出发" else "to"), endpoint[1].strip()
    return None


def _rail_titles_agree(old: dict, new: dict) -> bool:
    if old.get("title") == new.get("title"):
        return True
    left = _rail_title_identity(str(old.get("title") or ""))
    right = _rail_title_identity(str(new.get("title") or ""))
    if not left or not right:
        return False
    if left == right:
        return True
    if left[0] == "route" and right[0] in {"from", "to"}:
        return left[1 if right[0] == "from" else 2] == right[1]
    if right[0] == "route" and left[0] in {"from", "to"}:
        return right[1 if left[0] == "from" else 2] == left[1]
    return False


def _claims(text: str) -> dict:
    patterns = {
        "train": r"(?<![A-Z0-9])[GDKTZCS]\d{1,5}(?!\d)",
        "seat": r"商务座|一等座|二等座|软卧|硬卧|硬座|无座",
        "date": r"\d{4}-\d{2}-\d{2}",
        "time": r"\d{1,2}:\d{2}",
        "fare": r"(?:[¥￥]\s*)(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*元",
    }
    claims = {}
    for key, pattern in patterns.items():
        values = re.findall(pattern, text.upper())
        if key == "fare":
            values = [format(Decimal(left or right).normalize(), "f") for left, right in values]
        elif key == "time":
            values = [value.zfill(5) for value in values]
        if values:
            claims[key] = sorted(set(values))
    durations = re.findall(r"(?:(\d+)\s*小时)?\s*(\d+)\s*分钟|(\d+)\s*小时(?!\s*\d+\s*分钟)", text)
    if durations:
        claims["duration"] = sorted({str(int(hours or whole_hours or 0) * 60 + int(minutes or 0))
                                     for hours, minutes, whole_hours in durations})
    return claims


def _rail_note_claims(note: str) -> dict:
    # Retrieval timestamps describe provenance, not the train's travel window.
    text = re.sub(
        r"(?:查询|检索|获取|采集|抓取|更新)(?:于|时间(?:为)?|日期(?:为)?)?[:：\s]*"
        r"\d{4}-\d{2}-\d{2}(?:[T\s]+\d{1,2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?)?",
        "", note,
    )
    durations = re.findall(r"(?:历时|车程|运行|行驶|用时)[:：\s]*(\d+):([0-5]\d)", text)
    text = re.sub(r"(?:历时|车程|运行|行驶|用时)[:：\s]*\d+:[0-5]\d", "", text)
    station_times = []
    clauses = []
    for clause in re.split(r"[，,。；;\n]", text):
        station_advice = (re.search(r"候车|检票|安检|进站|报到|到站", clause)
                          and re.search(r"请|建议|提前|候车|检票|安检|进站|报到|旅客|乘客", clause)
                          and not re.search(r"列车|火车|高铁|动车|车次|发车|开车|出发", clause))
        if station_advice:
            station_times.extend(re.findall(r"\d{1,2}:\d{2}", clause))
            clause = re.sub(r"\d{1,2}:\d{2}", "", clause)
        clauses.append(clause)
    text = "，".join(clauses)
    group_pattern = (r"(\d+)\s*人\s*(?:合计|总计|共计|共|总价为?)\s*(\d+(?:\.\d+)?)\s*元"
                     r"(?!\s*[/／]\s*(?:人|位))")
    group_fares = re.findall(group_pattern, text)
    text = re.sub(group_pattern, "", text)
    claims = _claims(text)
    if station_times:
        claims["station_arrival"] = sorted({value.zfill(5) for value in station_times})
    if group_fares:
        claims["group_fare"] = group_fares
    if not re.search(r"历时|车程|运行|行驶|用时", text):
        claims.pop("duration", None)
    if durations:
        claims["duration"] = sorted(set(claims.get("duration", [])) | {
            str(int(hours) * 60 + int(minutes)) for hours, minutes in durations
        })
    for category, label in (("departure", "发车|开车|出发"), ("arrival", "到达|抵达|到站")):
        values = re.findall(rf"(?:{label})(?:时间|时刻)?(?:为|是|已变更为|改为)?[:：\s]*(\d{{1,2}}:\d{{2}})", text)
        values += re.findall(rf"(\d{{1,2}}:\d{{2}})\s*(?:{label})", text)
        if values:
            claims[category] = sorted({value.zfill(5) for value in values})
    return claims


def rail_note_conflicts(item: dict, *, travel_date: str | None = None, baseline: dict | None = None,
                        travelers: int | None = None) -> dict:
    """Compare journey assertions in a note with its selected structured rail fact."""
    expected = baseline if baseline is not None else item
    known = {}
    for field in ("summary", "instruction", "tips", "title", "route_name"):
        for category, values in _claims(str(expected.get(field) or "")).items():
            known.setdefault(category, set()).update(values)
    if travel_date:
        known["date"] = {travel_date}
    for field in ("departure_window", "time_slot", "time_window"):
        times = re.findall(r"\d{1,2}:\d{2}", str(expected.get(field) or ""))
        if len(times) == 2:
            known["time"] = {value.zfill(5) for value in times}
            known["departure"], known["arrival"] = {times[0].zfill(5)}, {times[1].zfill(5)}
            break
    for field, category in (("fare_cny", "fare"), ("duration_min", "duration")):
        if expected.get(field) is not None:
            known[category] = {format(Decimal(str(expected[field])).normalize(), "f")}
    claims = _rail_note_claims(str(_source(item).get("note") or ""))
    station_times = claims.pop("station_arrival", [])
    group_fares = claims.pop("group_fare", [])
    conflicts = {category: {"expected": sorted(known.get(category, set())), "actual": values}
                 for category, values in claims.items() if not set(values) <= known.get(category, set())}
    departure = next(iter(known.get("departure", [])), None)
    if station_times and (departure is None or any(value >= departure for value in station_times)):
        conflicts["station_arrival"] = {"expected": [f"before {departure}"], "actual": station_times}
    fares = known.get("fare", set())
    if group_fares and (type(travelers) is not int or travelers <= 0 or len(fares) != 1 or any(
        int(count) != travelers or Decimal(total) != Decimal(next(iter(fares))) * travelers
        for count, total in group_fares
    )):
        conflicts["group_fare"] = {"expected": {"travelers": travelers, "per_person": sorted(fares)}, "actual": group_fares}
    return conflicts


def _projection(item: dict, *, day_item: bool = False, railway: bool = False) -> dict:
    booked = _booked(item)
    fields = ("place_ids", "geo") if day_item else ("leg_id", "from_place_id", "to_place_id", "mode", "from_name", "to_name")
    if day_item and (railway or booked or not item.get("place_ids")):
        fields += ("title",)
    if not day_item or railway or booked or item.get("kind") in {"transport", "transfer"}:
        fields += ("duration_min", "fare_cny")
    if railway or booked:
        fields += ("time_slot", "departure_window", "time_window", "route_name", "fixed_time")
    result = {key: deepcopy(item[key]) for key in fields
              if key in item and (booked or item[key] is not None and item[key] != "" and item[key] != [])}
    source = _source(item)
    if source.get("evidence_id") or booked:
        result["source"] = {key: source.get(key) for key in ("kind", "tool", "evidence_id")}
    if railway:
        result["rail_claims"] = {key: _claims(str(item.get(key) or ""))
                                 for key in ("summary", "instruction", "tips", "title", "route_name")
                                 if _claims(str(item.get(key) or ""))}
    return result


def _transport_fact_date(
    draft: dict, path: str, item: dict, fallback_date: str | None, messages: list[dict] | None,
) -> str | None:
    if fallback_date:
        return fallback_date
    match = re.fullmatch(r"/transport/(\d+)(?:/(route_steps|alternatives)/(\d+))?", path)
    if not match:
        return None
    try:
        from agent.schemas import Itinerary

        itinerary = Itinerary.model_validate({"answer": "", **draft})
        leg = itinerary.transport[int(match[1])]
        fact = leg
        if match[2]:
            fact = getattr(leg, match[2])[int(match[3])]
        from agent.itinerary.rail_preparation import (
            _transport_fact_date as resolve_rail_date,
        )

        return resolve_rail_date(f"transport[{match[1]}]", fact, itinerary, messages or [])
    except (IndexError, TypeError, ValueError):
        return None


def _invalid_correction_allowed(
    record: dict, match: dict | None, *, travelers: int | None = None
) -> bool:
    if not record["railway"] and _source(record["item"]).get("tool") != _RAIL_TOOL:
        return True
    if match is None:
        return False
    old, new = record["item"], match["item"]
    if _rail(new):
        return True  # A new evidence claim still has to pass the submission validator.
    fields = _projection(old, day_item=record["path"].startswith("/days/"), railway=True)
    actual = _projection(new, day_item=record["path"].startswith("/days/"), railway=True)
    if any(value != actual.get(key) for key, value in fields.items()
           if key not in {"source", "rail_claims"} and not (key == "title" and _rail_titles_agree(old, new))):
        return False
    return not any(
        old.get(field) != new.get(field) and rail_note_conflicts(
            {"source": {"note": new.get(field)}}, travel_date=record["date"], baseline=old,
            travelers=travelers,
        ) for field in ("title", "tips", "summary", "route_name", "instruction")
    )


def _records(draft: dict, messages: list[dict] | None = None) -> list[dict]:
    records = []
    days = _rows(draft.get("days"))
    for index, leg in enumerate(_rows(draft.get("transport"))):
        railway = (_rail(leg) or any(_rail(step) for step in _rows(leg.get("route_steps")))
                   or _booked(leg) and _source(leg).get("tool") == _RAIL_TOOL)
        if railway or _booked(leg) or _source(leg).get("kind") == "tool" and _source(leg).get("evidence_id"):
            day_index = leg.get("day_index")
            date = days[day_index].get("date") if type(day_index) is int and 0 <= day_index < len(days) else None
            path = f"/transport/{index}"
            date = _transport_fact_date(draft, path, leg, date, messages)
            records.append({"path": path, "item": leg, "date": date,
                            "facts": _projection(leg, railway=railway), "railway": railway})
        for step_index, step in enumerate(_rows(leg.get("route_steps"))):
            if _rail(step) or _booked(step):
                path = f"/transport/{index}/route_steps/{step_index}"
                records.append({"path": f"/transport/{index}/route_steps/{step_index}", "item": step,
                                "date": _transport_fact_date(draft, path, step, None, messages),
                                "facts": _projection(step, railway=_rail(step)), "railway": _rail(step)})
        # Optional alternatives can change or disappear; only an explicit booking makes one mandatory.
        for step_index, step in enumerate(_rows(leg.get("alternatives"))):
            if _booked(step):
                path = f"/transport/{index}/alternatives/{step_index}"
                records.append({"path": f"/transport/{index}/alternatives/{step_index}", "item": step,
                                "date": _transport_fact_date(draft, path, step, None, messages),
                                "facts": _projection(step, railway=_rail(step)), "railway": _rail(step)})
    for day_index, day in enumerate(days):
        for item_index, item in enumerate(_rows(day.get("items"))):
            if _rail(item) or _booked(item) or _source(item).get("kind") == "tool" and _source(item).get("evidence_id"):
                records.append({"path": f"/days/{day_index}/items/{item_index}", "item": item,
                                "date": day.get("date"), "facts": _projection(item, day_item=True, railway=_rail(item)),
                                "railway": _rail(item)})
    return records


def _candidates(draft: dict, path: str, messages: list[dict] | None = None) -> list[dict]:
    if path.startswith("/days/"):
        return [{"item": item, "date": day.get("date"), "path": f"/days/{di}/items/{ii}"}
                for di, day in enumerate(_rows(draft.get("days")))
                for ii, item in enumerate(_rows(day.get("items")))]
    parts = path.split("/")
    legs = _rows(draft.get("transport"))
    days = _rows(draft.get("days"))
    rows = []
    for index, leg in enumerate(legs):
        day_index = leg.get("day_index")
        date = days[day_index].get("date") if type(day_index) is int and 0 <= day_index < len(days) else None
        if len(parts) == 3:
            candidate_path = f"/transport/{index}"
            rows.append({"item": leg, "date": _transport_fact_date(draft, candidate_path, leg, date, messages),
                         "path": candidate_path})
        else:
            for si, step in enumerate(_rows(leg.get(parts[3]))):
                candidate_path = f"/transport/{index}/{parts[3]}/{si}"
                rows.append({"item": step, "date": _transport_fact_date(draft, candidate_path, step, None, messages),
                             "path": candidate_path})
    return rows


def _match(record: dict, candidates: list[dict], used: set[str]) -> dict | None:
    old = record["item"]
    scored = []
    for candidate in candidates:
        if candidate["path"] in used:
            continue
        item = candidate["item"]
        score = sum(weight for key, weight in (("leg_id", 100), ("place_ids", 60), ("title", 40),
                                              ("from_name", 20), ("to_name", 20))
                    if old.get(key) and old.get(key) == item.get(key))
        if _source(old).get("evidence_id") and _source(old).get("evidence_id") == _source(item).get("evidence_id"):
            score += 80
        if record["railway"]:
            old_trains = _claims(" ".join(str(old.get(key) or "") for key in ("title", "tips", "summary", "route_name"))).get("train")
            new_trains = _claims(" ".join(str(item.get(key) or "") for key in ("title", "tips", "summary", "route_name"))).get("train")
            if old_trains and old_trains == new_trains:
                score += 30
            if old.get("time_slot") and old["time_slot"] == item.get("time_slot"):
                score += 25
            if old.get("title") and _rail_titles_agree(old, item):
                score += 40
        if score and record["date"] == candidate["date"]:
            score += 10
        scored.append((score, candidate))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    if scored and (len(scored) == 1 or scored[0][0] > scored[1][0]):
        return scored[0][1]
    return None


def _error(path: str, expected, actual, reason: str) -> dict:
    return {"code": "revision_invalid", "path": path, "expected": deepcopy(expected), "actual": deepcopy(actual),
            "reason": reason, "allowed_changes": "说明文字、source.note/confidence、非固定活动时段和可选备选方案",
            "message": f"{path}属于锁定事实（{reason}）；请保留原值，可调整说明文字和非固定安排。"}


def _city_label_key(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if not text:
        return ""
    for sep in ("/", "·", " "):
        if sep in text:
            parts = [part.strip() for part in text.split(sep) if part.strip()]
            if parts:
                text = parts[-1]
    stripped = re.sub(r"^.+?(?:省|自治区|特别行政区)", "", text).strip()
    if len(stripped) >= 2:
        text = stripped
    return text.removesuffix("市")


def _same_city_label(expected: Any, actual: Any) -> bool:
    left = _city_label_key(expected)
    right = _city_label_key(actual)
    return bool(left and right and left == right)


def _differences(expected, actual, path: str, reason: str) -> list[dict]:
    if expected == actual:
        return []
    if path in {"/request_summary/origin", "/request_summary/destination"} and _same_city_label(expected, actual):
        return []
    if isinstance(expected, dict) and isinstance(actual, dict):
        return [error for key in sorted(expected.keys() | actual.keys())
                for error in _differences(expected.get(key), actual.get(key), f"{path}/{key}", reason)]
    return [_error(path, expected, actual, reason)]


def restore_preserved_metadata(before: dict, after: dict, *, invalid_fact_paths: dict[str, str | None] | None = None) -> None:
    """Fill omissions only on a unique, unchanged fact; never overwrite an explicit conflict."""
    before_req = before.get("request_summary")
    after_req = after.get("request_summary")
    if isinstance(before_req, dict) and isinstance(after_req, dict):
        for field in ("origin", "destination"):
            if _same_city_label(before_req.get(field), after_req.get(field)):
                after_req[field] = before_req[field]
    new_budget = _rows((after.get("budget_estimate") or {}).get("breakdown"))
    for _index, old in _protected_budget_lines(before):
        line_id = old.get("id")
        if not isinstance(line_id, str) or old.get("product_id") == line_id:
            continue
        matches = [line for line in new_budget if line.get("item") == old.get("item")
                   and line.get("product_id") == line_id]
        if len(matches) == 1 and not any(quote.get("product_id") == line_id
                                         for quote in _rows(before.get("travel_quotes"))):
            matches[0]["product_id"] = deepcopy(old.get("product_id"))
            if matches[0].get("id") is None:
                matches[0]["id"] = line_id
    old_days, new_days = _rows(before.get("days")), _rows(after.get("days"))
    for day in old_days:
        weather = day.get("weather")
        if (not isinstance(weather, dict) or _source(weather).get("kind") != "tool"
                or not _source(weather).get("evidence_id") or not day.get("date")
                or sum(old.get("date") == day["date"] for old in old_days) != 1):
            continue
        matches = [new.get("weather") for new in new_days if new.get("date") == day["date"]]
        if len(matches) != 1 or not isinstance(matches[0], dict):
            continue
        current = matches[0]
        text = current.get("text")
        if isinstance(text, str):
            text = re.sub(rf"[（(]天气参考[，,]\s*{re.escape(day['date'])}[）)]$", "", text).rstrip()
        if (text != weather.get("text")
                or any(current.get(key) != weather.get(key) for key in ("temp_min", "temp_max", "alerts"))
                or current.get("place_id") not in (None, weather.get("place_id"))
                or not isinstance(current.get("source"), dict)
                or any(current["source"].get(key) not in (None, _source(weather).get(key))
                       for key in ("kind", "tool", "evidence_id"))):
            continue
        current["text"] = deepcopy(weather.get("text"))
        for key, value in _source(weather).items():
            if current["source"].get(key) is None:
                current["source"][key] = deepcopy(value)
        if current.get("place_id") is None and weather.get("place_id") is not None:
            current["place_id"] = weather["place_id"]
    used = set()
    for record in _records(before):
        if _invalid_fact(record, invalid_fact_paths):
            continue
        match = _match(record, _candidates(after, record["path"]), used)
        if match is None:
            continue
        used.add(match["path"])
        item = match["item"]
        old = record["item"]
        facts = record["facts"]
        explicit = {key: item[key] for key in facts if key != "rail_claims" and item.get(key) not in (None, "", [])}
        if any(_differences(value, facts[key], "", "") for key, value in explicit.items()
               if key != "source" and not (key == "title" and record["railway"] and _rail_titles_agree(old, item))):
            continue
        if any(value is not None and value != _source(old).get(key)
               for key, value in _source(item).items() if key in {"kind", "tool", "evidence_id"} and _source(old).get(key)):
            continue
        for key, value in facts.items():
            if key == "rail_claims":
                continue
            if key == "source":
                source = item.setdefault("source", {})
                if not isinstance(source, dict):
                    continue
                for field, old_value in _source(old).items():
                    if source.get(field) is None:
                        source[field] = deepcopy(old_value)
            elif item.get(key) in (None, "", []):
                item[key] = deepcopy(value)
        if item.get("day_index") is None and old.get("day_index") is not None:
            item["day_index"] = old["day_index"]


def _budget_line_facts(line: dict) -> dict:
    fields = ("amount_cny", "unit_price_cny", "quantity", "unit", "product_id", "applies_to")
    facts = {key: line.get(key) for key in fields}
    trains = _claims(str(line.get("basis") or "")).get("train")
    if trains:
        facts["train"] = trains
        if facts["unit"] == "人次":
            facts["unit"] = "人"
    if isinstance(facts["applies_to"], str):
        facts["applies_to"] = re.sub(r"(?<=[人成童])(?:以及|和|及|与|、)(?=\d)", "和", facts["applies_to"])
    return facts


def _protected_budget_lines(draft: dict) -> list[tuple[int, dict]]:
    estimate = draft.get("budget_estimate")
    proofs = _rows(draft.get("advisories"))
    quotes = [quote for quote in _rows(draft.get("travel_quotes"))
              if quote.get("status") != "unknown" and (quote.get("evidence_id") or quote.get("source_url"))]
    protected = []
    for index, line in enumerate(_rows(estimate.get("breakdown") if isinstance(estimate, dict) else None)):
        sourced = any(proof.get("code") == "budget_line_provenance"
                      and (line.get("id") and proof.get("line_id") == line["id"] or proof.get("line_index") == index)
                      and (proof.get("status") in {"verified", "user_provided"}
                           or any(source.get("kind") in {"tool", "user"} for source in _rows(proof.get("sources"))))
                      for proof in proofs)
        sourced = sourced or any(line.get("product_id") and line["product_id"] == quote.get("product_id") for quote in quotes)
        label = str(line.get("item") or "") + " " + str(line.get("basis") or "")
        positive_label = re.sub(r"已订|已核验|实付|用户(?:确认|提供)", "已预订", label)
        if sourced or has_explicit_lock(positive_label):
            protected.append((index, line))
    return protected


def _budget_fact_errors(before: dict, after: dict) -> list[dict]:
    new_lines = _rows((after.get("budget_estimate") or {}).get("breakdown"))
    quotes = [quote for quote in _rows(before.get("travel_quotes"))
              if quote.get("status") != "unknown" and (quote.get("evidence_id") or quote.get("source_url"))]
    errors = []
    used = set()
    for index, line in _protected_budget_lines(before):
        matches = []
        for key in ("id", "product_id", "item"):
            matches = [(i, new) for i, new in enumerate(new_lines)
                       if i not in used and line.get(key) and line[key] == new.get(key)]
            if matches:
                break
        if not matches and _budget_line_facts(line).get("train"):
            matches = [(i, new) for i, new in enumerate(new_lines)
                       if i not in used and _budget_line_facts(line) == _budget_line_facts(new)]
        if len(matches) != 1:
            errors.append(_error(f"/budget_estimate/breakdown/{index}", line, None, "已预订或有来源的预算事实"))
            continue
        new_index, new = matches[0]
        used.add(new_index)
        errors.extend(_differences(_budget_line_facts(line), _budget_line_facts(new),
                                   f"/budget_estimate/breakdown/{new_index}", "已预订或有来源的预算事实"))
    for index, quote in enumerate(quotes):
        fields = ("amount", "minimum", "maximum", "quantity", "unit", "currency", "category", "provider_id",
                  "product_id", "evidence_id", "source_url", "travel_date", "return_date", "status")
        matches = [new for new in _rows(after.get("travel_quotes"))
                   if all(quote.get(key) == new.get(key) for key in fields)]
        if not matches:
            for key in ("product_id", "evidence_id", "source_url"):
                matches = [new for new in _rows(after.get("travel_quotes")) if quote.get(key) and quote[key] == new.get(key)]
                if matches:
                    break
        errors.extend(_differences({key: quote.get(key) for key in fields},
                                   {key: matches[0].get(key) for key in fields} if len(matches) == 1 else None,
                                   f"/travel_quotes/{index}", "已有来源的实际报价"))
    return errors


def preservation_errors(before: dict, after: dict, *, allow_route_rebuild: bool = False,
                        allow_budget_rebuild: bool = False, invalid_fact_paths: dict[str, str | None] | None = None,
                        messages: list[dict] | None = None) -> list[dict]:
    """Shared local revision / regeneration contract; after is a transaction-local candidate."""
    restore_preserved_metadata(before, after, invalid_fact_paths=invalid_fact_paths)
    keys = ("request_summary",) if allow_budget_rebuild else ("request_summary", "budget_estimate")
    errors = [error for key in keys
              for error in _differences(before.get(key), after.get(key), f"/{key}", "原有需求与预算")]
    if allow_budget_rebuild:
        errors.extend(_budget_fact_errors(before, after))
    old_days, new_days = _rows(before.get("days")), _rows(after.get("days"))
    request = before.get("request_summary") or {}
    expected_dates: list[str] = []
    try:
        start = date_type.fromisoformat(str(request.get("start_date") or ""))
        end = date_type.fromisoformat(str(request.get("end_date") or ""))
        if 0 <= (end - start).days < 60:
            expected_dates = [
                (start + timedelta(days=offset)).isoformat()
                for offset in range((end - start).days + 1)
            ]
    except ValueError:
        pass
    if len(old_days) != len(new_days):
        correcting_invalid_calendar = (
            bool(expected_dates)
            and len(old_days) != len(expected_dates)
            and len(new_days) == len(expected_dates)
        )
        if not correcting_invalid_calendar:
            errors.append(_error("/days", len(old_days), len(new_days), "行期"))
    for index, (old, new) in enumerate(zip(old_days, new_days)):
        expected_date = expected_dates[index] if index < len(expected_dates) else old.get("date")
        errors.extend(_differences(
            expected_date, new.get("date"), f"/days/{index}/date",
            "用户请求行期" if expected_dates else "行期",
        ))
        weather = old.get("weather")
        if (old.get("date") == new.get("date") and isinstance(weather, dict)
                and _source(weather).get("kind") == "tool" and _source(weather).get("evidence_id")):
            def weather_facts(value: object) -> object:
                if not isinstance(value, dict):
                    return value
                return {**{key: value.get(key) for key in ("text", "temp_min", "temp_max", "alerts")},
                        "source": {key: _source(value).get(key) for key in ("kind", "tool", "evidence_id")}}

            errors.extend(_differences(weather_facts(weather), weather_facts(new.get("weather")),
                                       f"/days/{index}/weather", "已核验天气事实"))
    if not allow_route_rebuild:
        for index, (old, new) in enumerate(zip(_rows(before.get("transport")), _rows(after.get("transport")))):
            expected = _projection(old)
            actual = _projection(new)
            errors.extend(_differences(expected, {key: actual.get(key) for key in expected},
                                       f"/transport/{index}", "已有主路线与耗时"))
    used = set()
    matched = set()
    for record in _records(before, messages):
        if allow_route_rebuild and _orphan_local_fact(record, after):
            continue
        match = _match(record, _candidates(after, record["path"], messages), used)
        if _invalid_fact(record, invalid_fact_paths) and _invalid_correction_allowed(
            record, match, travelers=(before.get("request_summary") or {}).get("travelers")
        ):
            if match is not None:
                used.add(match["path"])
                matched.add(match["path"])
            continue
        reason = "已核验铁路日期、方向、车站、车次、席别、票价、时刻和证据" if record["railway"] else "显式预订或地点证据"
        if match is None:
            errors.append(_error(record["path"], record["facts"], None, reason))
            continue
        used.add(match["path"])
        matched.add(match["path"])
        facts = _projection(match["item"], day_item=record["path"].startswith("/days/"), railway=record["railway"])
        actual_claims = dict(facts.get("rail_claims", {}))
        if record["railway"] and _source(record["item"]).get("note") != _source(match["item"]).get("note"):
            date = record["date"]
            if date is None and len(old_days) == 1:
                date = old_days[0].get("date")
            if rail_note_conflicts(match["item"], travel_date=date, baseline=record["item"],
                                   travelers=(before.get("request_summary") or {}).get("travelers")):
                errors.append(_error(f"{match['path']}/source/note", _source(record["item"]).get("note"),
                                     _source(match["item"]).get("note"), reason))
        for field in actual_claims:
            old_value, new_value = record["item"].get(field), match["item"].get(field)
            if old_value != new_value and rail_note_conflicts(
                {"source": {"note": new_value}}, travel_date=record["date"], baseline=record["item"],
                travelers=(before.get("request_summary") or {}).get("travelers"),
            ):
                errors.append(_error(f"{match['path']}/{field}", old_value, new_value, reason))
        expected = {key: value for key, value in record["facts"].items() if key != "rail_claims"}
        if record["railway"] and "title" in expected and _rail_titles_agree(record["item"], match["item"]):
            expected.pop("title")
        errors.extend(_differences(expected, {key: facts.get(key) for key in expected}, match["path"], reason))
        if record["date"] != match["date"] and (record["railway"] or _booked(record["item"])):
            errors.append(_error(f"{match['path']}/day_index", record["date"], match["date"], "真实班次或预订日期"))
    for record in _records(after):
        if record["railway"] and re.fullmatch(r"/transport/\d+", record["path"]) and record["path"] not in matched:
            errors.append(_error(record["path"], None, record["facts"], "不得新增未获准的铁路证据安排"))
    return errors[:20]


def preservation_snapshot(draft: dict, *, invalid_fact_paths: dict[str, str | None] | None = None) -> dict:
    """Expose exactly the protected fact projection, without presentation metadata."""
    transport, days = [], []
    for record in _records(draft):
        if _invalid_fact(record, invalid_fact_paths):
            continue
        if record["path"].startswith("/transport/"):
            transport.append({"path": record["path"], "date": record["date"], **record["facts"]})
        else:
            day = next((day for day in days if day["date"] == record["date"]), None)
            if day is None:
                day = {"date": record["date"], "items": []}
                days.append(day)
            day["items"].append({"path": record["path"], **record["facts"]})
    result = {"preserved_transport": transport, "preserved_days": days}
    weather = [{"path": f"/days/{index}/weather", "date": day.get("date"), "value": day["weather"]}
               for index, day in enumerate(_rows(draft.get("days")))
               if isinstance(day.get("weather"), dict) and _source(day["weather"]).get("kind") == "tool"
               and _source(day["weather"]).get("evidence_id")]
    prices = [{"path": f"/budget_estimate/breakdown/{index}", "value": line}
              for index, line in _protected_budget_lines(draft)]
    if weather:
        result["preserved_weather"] = weather
    if prices:
        result["preserved_budget_lines"] = prices
    return deepcopy(result)


_BOOKED_RAIL_CUE_RE = re.compile(r"12306|已购|已订|车票|订单|检票|车厢|座|高铁|动车|开")
_BOOKED_STAY_CUE_RE = re.compile(r"已预订|已订|预订成功|入住确认|酒店订单|订单确认|锁定")


def _resolve_month_day(month: int, day: int, *, today: date_type) -> str:
    year = today.year
    try:
        candidate = date_type(year, month, day)
    except ValueError:
        for offset in range(1, 5):
            try:
                return date_type(year + offset, month, day).isoformat()
            except ValueError:
                continue
        return ""
    if candidate < today:
        for offset in range(1, 5):
            try:
                return date_type(year + offset, month, day).isoformat()
            except ValueError:
                continue
        return ""
    return candidate.isoformat()


def _parse_booking_travel_date(raw: str, *, today: date_type) -> str:
    if m_iso := re.search(r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?", raw):
        try:
            return date_type(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))).isoformat()
        except ValueError:
            return ""
    if m_md := re.search(r"(\d{1,2})月(\d{1,2})日", raw):
        return _resolve_month_day(int(m_md.group(1)), int(m_md.group(2)), today=today)
    return ""


def parse_booking_lock_text(text: str, *, today: date_type | None = None) -> dict[str, Any] | None:
    """Parse pasted 12306 rail SMS, flight confirmation, or hotel text into a lock descriptor."""
    raw = str(text or "").strip()
    if not raw:
        return None
    reference_today = today or datetime.now(shanghai_tz()).date()

    m_flight = re.search(
        r"(?<![A-Z0-9])((?:MU|CA|CZ|HO|FM|HU|SC|ZH|3U|9C|GS|KN|JD|GJ|TV|OQ|JR|G5|PN|8L|NS|DZ|QW|LT|Y8|EU|GY|DR|GT|AQ|FU|UQ|RY)\d{3,4})(?!\d)",
        raw,
        re.IGNORECASE,
    )
    if m_flight and (
        re.search(r"航班|起飞|降落|航站楼|登机|机票|机场|直飞|执飞|经济舱|商务舱|头等舱", raw)
        or len(re.findall(r"(?<!\d)\d{1,2}[:：]\d{2}(?!\d)", raw)) >= 2
    ):
        flight_no = m_flight.group(1).upper()
        times = [
            f"{int(h):02d}:{m}"
            for h, m in re.findall(r"(?<!\d)(\d{1,2})[:：](\d{2})(?!\d)", raw)
            if 0 <= int(h) <= 23 and 0 <= int(m) <= 59
        ]
        m_pair = re.search(
            r"([\u4e00-\u9fff]{2,12}(?:机场|航站楼|T\d)?)\s*(?:→|->|至|到|—|-|飞往)\s*([\u4e00-\u9fff]{2,12}(?:机场|航站楼|T\d)?)",
            raw,
        )
        from_airport = ""
        to_airport = ""
        if m_pair:
            from_airport = re.sub(r"^(?:从|由|乘|乘坐)", "", m_pair.group(1)).strip()
            to_airport = m_pair.group(2).strip()
        travel_date = _parse_booking_travel_date(raw, today=reference_today)
        cabin = "经济舱"
        if m_cabin := re.search(r"(头等舱|商务舱|公务舱|超级经济舱|经济舱)", raw):
            cabin = m_cabin.group(1)
        if times or (from_airport and to_airport):
            return {
                "kind": "flight",
                "flight_no": flight_no,
                "from_airport": from_airport,
                "to_airport": to_airport,
                "start_time": times[0] if times else "",
                "arrive_time": times[1] if len(times) >= 2 else "",
                "travel_date": travel_date,
                "cabin": cabin,
            }

    m_code = re.search(r"(?<!机场)(?<![A-Z0-9])([GDKTZCS]\d{1,5})(?!\d)", raw, re.IGNORECASE)
    if m_code and (_BOOKED_RAIL_CUE_RE.search(raw) or re.search(r"\d{1,2}[:：]\d{2}", raw)):
        train_code = m_code.group(1).upper()
        times = [
            f"{int(h):02d}:{m}"
            for h, m in re.findall(r"(?<!\d)(\d{1,2})[:：](\d{2})(?!\d)", raw)
            if 0 <= int(h) <= 23 and 0 <= int(m) <= 59
        ]
        m_pair = re.search(
            r"([\u4e00-\u9fff]{2,10}站?)\s*(?:→|->|至|到|—|-)\s*([\u4e00-\u9fff]{2,10}站?)",
            raw,
        )
        from_station = ""
        to_station = ""
        if m_pair:
            cand_from = re.sub(r"^(?:从|由|乘)", "", m_pair.group(1)).strip()
            cand_to = m_pair.group(2).strip()
            if len(cand_from) >= 2 and len(cand_to) >= 2:
                from_station = cand_from if cand_from.endswith("站") else f"{cand_from}站"
                to_station = cand_to if cand_to.endswith("站") else f"{cand_to}站"

        travel_date = _parse_booking_travel_date(raw, today=reference_today)

        seat = "二等座"
        if m_seat := re.search(r"(商务座|特等座|一等座|二等座|软卧|硬卧|硬座|无座)", raw):
            seat = m_seat.group(1)

        if times or (from_station and to_station):
            return {
                "kind": "rail",
                "train_code": train_code,
                "from_station": from_station,
                "to_station": to_station,
                "start_time": times[0] if times else "",
                "arrive_time": times[1] if len(times) >= 2 else "",
                "travel_date": travel_date,
                "seat": seat,
            }

    if _BOOKED_STAY_CUE_RE.search(raw):
        m_hotel = re.search(
            r"[「“\"']?([\u4e00-\u9fffA-Za-z0-9·\-（）()]{2,26}(?:酒店|宾馆|民宿|客栈|饭店|公寓|青旅))[」”\"']?",
            raw,
        )
        if m_hotel:
            hotel_name = re.sub(
                r"^(?:锁定(?:已订)?[：:]?|已预订|已订|预订成功|确认入住|办理入住|入住)\s*",
                "",
                m_hotel.group(1).strip(),
            ).strip()
            if len(hotel_name) >= 4 and hotel_name not in {"预订酒店", "已订酒店", "入住酒店"}:
                checkin_date = ""
                if m_iso := re.search(r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?", raw):
                    checkin_date = f"{int(m_iso.group(1)):04d}-{int(m_iso.group(2)):02d}-{int(m_iso.group(3)):02d}"
                return {
                    "kind": "stay",
                    "hotel_name": hotel_name,
                    "checkin_date": checkin_date,
                }
    return None
