"""Small official-source registry. Unknown/expired rules never prove opening."""

import re
from copy import deepcopy
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml

from agent.config import PROJECT_ROOT
from agent.itinerary.time_slots import shanghai_tz
from agent.itinerary.validation import is_sight_kind, time_range


def _alias_matches_title(alias: str, title: str) -> bool:
    if alias not in title:
        return False
    if alias.endswith(("广场", "观景台")):
        return True
    return not re.search(rf"{re.escape(alias)}(?:[（(][^）)]*[）)])?(?:广场|外景|观景台)", title)


def matching_rules(raw: dict, *, today: date | None = None, path: Path | None = None) -> list[dict]:
    from agent.planning.intent import itinerary_cities

    today = today or datetime.now(shanghai_tz()).date()
    config = yaml.safe_load((path or PROJECT_ROOT / "config/attraction_rules.yaml").read_text(encoding="utf-8"))
    default_checked = date.fromisoformat(config["checked_at"])
    default_review_days = int(config["review_days"])
    days = raw.get("days") or []
    day_cities, _ = itinerary_cities(raw) if len(days) > 1 else ([], [])
    city = str((raw.get("request_summary") or {}).get("destination") or "").removesuffix("市")
    output = []
    for di, day in enumerate(days):
        if not isinstance(day, dict):
            continue
        day_city = (
            str(day_cities[di]).removesuffix("市")
            if di < len(day_cities) and day_cities[di]
            else city
        )
        try:
            visit = date.fromisoformat(str(day.get("date") or ""))
        except ValueError:
            visit = None
        for ii, item in enumerate(day.get("items", [])):
            title = str(item.get("title") or "")
            if not is_sight_kind(item.get("kind", "attraction")) or re.search(r"附近|周边|外观|路过|外部", title):
                continue
            candidates = [
                r for r in config["rules"]
                if (not day_city or any(c in day_city or day_city in c for c in r["cities"]))
                and any(_alias_matches_title(alias, title) for alias in r["aliases"])
            ]
            if any(r["id"] == "shaanxi-qinhan" for r in candidates):
                candidates = [r for r in candidates if r["id"] not in {"shaanxi-main", "shaanxi-main-winter"}]
            seen_seasonal_names: set[str] = set()
            for source in candidates:
                rule = deepcopy(source)
                checked = date.fromisoformat(str(rule.get("checked_at") or default_checked.isoformat()))
                review_days = int(rule.get("review_days") if rule.get("review_days") is not None else default_review_days)
                seasonal = rule.get("seasonal")
                if seasonal:
                    if visit:
                        md = visit.strftime("%m%d")
                        inside = seasonal["start"] <= md <= seasonal["end"] if seasonal["start"] <= seasonal["end"] else md >= seasonal["start"] or md <= seasonal["end"]
                        if not inside:
                            continue
                    else:
                        canonical_rule_name = str(rule.get("name") or rule.get("id") or "")
                        if canonical_rule_name in seen_seasonal_names:
                            continue
                        seen_seasonal_names.add(canonical_rule_name)
                primary_fresh = bool(visit and checked <= today <= checked + timedelta(days=review_days) and checked <= visit <= checked + timedelta(days=review_days))
                effective_checked = checked
                recheck_fresh = False
                if rule.get("rechecked_at"):
                    rechecked = date.fromisoformat(str(rule["rechecked_at"]))
                    recheck_days = int(rule.get("recheck_review_days") if rule.get("recheck_review_days") is not None else review_days)
                    recheck_fresh = bool(visit and rechecked <= today <= rechecked + timedelta(days=recheck_days) and rechecked <= visit <= rechecked + timedelta(days=recheck_days))
                    if recheck_fresh:
                        effective_checked = rechecked
                status = "current" if (primary_fresh or recheck_fresh) else "needs_review"
                if visit and (visit < date.fromisoformat(rule.get("valid_from", "0001-01-01")) or visit > date.fromisoformat(rule.get("valid_to", "9999-12-31"))):
                    status = "needs_review"
                summer = rule.get("summer")
                if visit and summer:
                    s_md = visit.strftime("%m%d")
                    in_summer = summer["start"] <= s_md <= summer["end"] if summer["start"] <= summer["end"] else s_md >= summer["start"] or s_md <= summer["end"]
                    if in_summer:
                        rule.update({key: summer[key] for key in ("opening", "closing", "last_entry") if key in summer})
                rule.update(day_index=di, item_index=ii, source_url=rule["source_url"], checked_at=effective_checked.isoformat(), status=status, note=rule["evidence"] + " " + rule["reservation"] + (" 规则需重新核验，不作当前开放依据。" if status != "current" else " 临时公告优先；不代表已预约或有余票。"))
                output.append(rule)
    return output


def effective_attraction_rule(
    title: str,
    city: str,
    visit_date: str | None = None,
    *,
    today: date | None = None,
    include_needs_review: bool = False,
) -> dict | None:
    """Return the active current official rule (or conservative fallback) for ``title`` in ``city``."""
    if not title or not visit_date:
        return None
    rules = matching_rules(
        {
            "request_summary": {"destination": city},
            "days": [{"date": visit_date, "items": [{"title": title, "kind": "attraction"}]}],
        },
        today=today,
    )
    current = next((rule for rule in rules if rule.get("status") == "current"), None)
    if current is not None or not include_needs_review:
        return current
    return rules[0] if rules else None


def _is_closed_on_visit(rule: dict, visit: date) -> bool:
    from agent.itinerary.domestic_rules import _holiday_name_for_date

    holiday_unknown = bool(rule.get("holidays_excepted")) and (
        _holiday_name_for_date(visit) is not None
        or (
            visit.year not in {2026, 2027}
            and (
                visit.month == 1 and visit.day <= 3
                or visit.month == 5 and visit.day <= 5
                or visit.month == 10 and visit.day <= 7
            )
        )
    )
    temp_closed = False
    if rule.get("closed"):
        try:
            vf = date.fromisoformat(str(rule.get("valid_from") or "0001-01-01"))
            vt = date.fromisoformat(str(rule.get("valid_to") or "9999-12-31"))
            temp_closed = vf <= visit <= vt
        except ValueError:
            temp_closed = True
    return bool(temp_closed or (visit.weekday() in rule.get("closed_weekdays", []) and not holiday_unknown))


def rule_conflicts(raw: dict, *, today: date | None = None) -> tuple[list[dict], list[dict]]:
    rules = matching_rules(raw, today=today)
    conflicts = []
    for rule in rules:
        if rule["status"] != "current":
            continue
        day = raw["days"][rule["day_index"]]
        try:
            visit = date.fromisoformat(str(day.get("date") or ""))
        except ValueError:
            continue
        item = day["items"][rule["item_index"]]
        interval = time_range(item.get("time_slot", ""))
        closed = _is_closed_on_visit(rule, visit)
        outside = interval and (rule.get("opening") and interval[0] < _clock(rule["opening"]) or rule.get("closing") and interval[1] > _clock(rule["closing"]) or rule.get("last_entry") and interval[0] >= _clock(rule["last_entry"]))
        if closed or outside:
            conflicts.append({"code": "official_rule_conflict", "path": f"/days/{rule['day_index']}/items/{rule['item_index']}/time_slot", "message": f"{rule['name']}与官方常规开放规则冲突；{rule['note']}", "source_url": rule["source_url"]})
    return rules, conflicts


def unsolvable_closure_conflicts(
    raw: dict,
    query: str,
    field_errors: list[dict],
    *,
    today: date | None = None,
) -> list[dict]:
    """Return official closed-day conflicts that cannot be fixed by rescheduling within the trip."""
    from agent.maps.places import place_matches
    from agent.planning.intent import itinerary_cities
    from agent.planning.requests import day_targeted_place_requests, requested_places

    closure_errors = [
        error for error in field_errors if error.get("code") == "official_rule_conflict"
    ]
    days = raw.get("days") or []
    if not closure_errors or not days:
        return []
    req_places = requested_places(query)
    if not req_places:
        return []
    day_pinned = day_targeted_place_requests(query)
    rules = matching_rules(raw, today=today)
    day_cities, _ = itinerary_cities(raw) if len(days) > 1 else ([], [])
    dest_city = str((raw.get("request_summary") or {}).get("destination") or "").removesuffix("市")

    unsolvable: list[dict] = []
    seen_keys: set[tuple[int, int, str]] = set()
    for error in closure_errors:
        match = re.fullmatch(r"/days/(\d+)/items/(\d+)/time_slot", str(error.get("path") or ""))
        if not match:
            continue
        di, ii = map(int, match.groups())
        if not (0 <= di < len(days)):
            continue
        items = days[di].get("items") or []
        if not (0 <= ii < len(items)):
            continue
        try:
            visit = date.fromisoformat(str(days[di].get("date") or ""))
        except ValueError:
            continue
        item_title = str(items[ii].get("title") or "")
        for rule in rules:
            if rule.get("status") != "current" or rule.get("day_index") != di or rule.get("item_index") != ii:
                continue
            rule_names = [item_title, str(rule.get("name") or ""), *(rule.get("aliases") or ())]
            if not any(
                place_matches(name, req) or place_matches(req, name)
                for name in rule_names if name
                for req in req_places
            ):
                continue
            if not _is_closed_on_visit(rule, visit):
                continue
            pinned_same_day = any(
                target_d == di and (place_matches(item_title, target_name) or place_matches(target_name, item_title))
                for target_d, target_names in day_pinned.items()
                for target_name in target_names
            )
            city_days: list[date] = []
            rule_cities = rule.get("cities") or ()
            for d_idx, d_obj in enumerate(days):
                try:
                    d_visit = date.fromisoformat(str(d_obj.get("date") or ""))
                except ValueError:
                    continue
                d_city = (
                    str(day_cities[d_idx]).removesuffix("市")
                    if d_idx < len(day_cities) and day_cities[d_idx]
                    else dest_city
                )
                if not rule_cities or not d_city or any(c in d_city for c in rule_cities):
                    city_days.append(d_visit)
            all_days_closed = bool(city_days) and all(_is_closed_on_visit(rule, d_visit) for d_visit in city_days)
            if not (all_days_closed or pinned_same_day):
                continue
            dedup_key = (di, ii, str(rule.get("id") or rule.get("name") or ""))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            unsolvable.append(
                {
                    **error,
                    "name": str(rule.get("name") or item_title),
                    "date": visit.isoformat(),
                    "day_index": di,
                    "note": str(rule.get("note") or ""),
                }
            )
    return unsolvable


def _clock(value: str) -> int:
    hours, minutes = map(int, value.split(":"))
    return hours*60+minutes
