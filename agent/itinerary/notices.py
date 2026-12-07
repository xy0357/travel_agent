"""Refresh known stale caveats from final evidence, preserving actual gaps."""

import json
import re

from agent.itinerary.constraints import _WALKING_LIMIT
from agent.itinerary.evidence import (
    _verified_rail_candidate_for_transport,
    _weather_location_matches,
    _weather_values_for_date,
)
from agent.itinerary.experience import requested_midday_rest
from agent.itinerary.rail_preparation import _transport_fact_date
from agent.itinerary.schedule import _is_rail_mode
from agent.itinerary.weather import existing_weather
from agent.planning.intent import itinerary_cities
from agent.planning.messages import is_user_request
from agent.schemas import Day, Itinerary

_RAIL_GAP = "铁路车次、票价或时刻缺少日期、方向及席别的精确证据；铁路费用仅为待确认估算，不代表已核验票价。"
_WEATHER_GAP = re.compile(r"天气.{0,10}(?:未核验|未确认|待确认|待查询|仅参考历史|仅供历史|历史数据|未取得)")
_WEATHER_DATE_GAP = re.compile(r"天气数据为20\d{2}-\d{2}-\d{2}参考值，不代表实际行程日期。?")
_LOCAL_GAP = "本地接驳路线未核验，建议自行安排。"
_PARTY_ASSUMPTION = re.compile(r"[（(]因(?:老人|长辈)同行(?:需调整|调整)?[）)]")


def _bound_city_weather(
    day: Day,
    itinerary: Itinerary,
    messages: list[dict],
    *,
    city: str | None = None,
) -> bool:
    if day.weather is None:
        return False
    identifier = day.weather.source.evidence_id
    target_city = city or itinerary.request_summary.destination
    if _weather_location_matches(messages, identifier, target_city, day.date) is not True:
        return False
    for message in messages:
        if message.get("role") != "tool" or message.get("tool_call_id") != identifier:
            continue
        try:
            result = json.loads(message.get("content") or "{}")
        except (ValueError, TypeError):
            continue
        if isinstance(result, dict) and result.get("ok") and result.get("tool") == "open_meteo__weather_forecast":
            data = result.get("data")
            if _weather_values_for_date(data if isinstance(data, str) else json.dumps(data), day.date):
                return True
    return False


def refresh_final_notices(itinerary: Itinerary, messages: list[dict], issues: list[str]) -> None:
    raw = itinerary.model_dump(mode="json")
    day_cities, _ = itinerary_cities(itinerary, messages)
    verified_dates = {day.date for index, day in enumerate(itinerary.days)
                      if day.weather and day.weather.source.kind == "tool"
                      and (((saved := existing_weather(raw, messages, index))
                            and saved["source"].get("evidence_id") == day.weather.source.evidence_id)
                           or _bound_city_weather(
                               day,
                               itinerary,
                               messages,
                               city=day_cities[index] if index < len(day_cities) and day_cities[index] else None,
                           ))}
    all_weather = bool(itinerary.days) and len(verified_dates) == len(itinerary.days)
    local = [row for row in itinerary.transport_coverage if row.kind in {"local", "arrival", "departure"}]
    local_ready = bool(local) and all(row.status == "not_required" or row.status == "verified" and row.evidence_id
                                      for row in local) and not any(
        issue.startswith(("route_fact_unverified:", "route_coverage:")) for issue in issues)
    rail = [(index, leg) for index, leg in enumerate(itinerary.transport) if _is_rail_mode(leg.mode)]
    rail_ready = bool(rail) and not any(issue.startswith(("rail_fact_unverified:", "rail_evidence_mismatch:",
                                                        "rail_alternative_unverified:", "rail_return_missing:"))
                                     for issue in issues) and all(
        _verified_rail_candidate_for_transport(leg, messages, _transport_fact_date(f"transport[{index}]", leg, itinerary, messages))
        for index, leg in rail)
    user_text = "\n".join(str(m.get("content") or "") for m in messages if is_user_request(m))
    if user_text:
        walk_mentions = list(re.finditer(r"少走(?:点|一些)?路|减少步行|少步行", user_text))
        walking_requested = bool(_WALKING_LIMIT.search(user_text)) or bool(walk_mentions and not re.search(
            r"(?:不需要|不要求|不要|不用|无需|不必|取消)(?:再|安排|考虑|特别|尽量|\s)*$",
            user_text[max(0, walk_mentions[-1].start() - 16):walk_mentions[-1].start()]))
        itinerary.request_summary.preferences = [preference for preference in itinerary.request_summary.preferences
            if not (preference == "午休" and not requested_midday_rest(user_text)
                    or preference == "少走路" and not walking_requested)]
    party_text = re.sub(r"(?:不带|没有|不含|不要假设|并非).{0,6}(?:老人|长辈|老年)(?:同行)?", "", user_text)
    elderly_requested = bool(re.search(r"老人|长辈|老年|爸妈|父母|(?:6[0-9]|[7-9]\d)\s*岁", party_text))
    if user_text and not elderly_requested:
        preferences = []
        for preference in itinerary.request_summary.preferences:
            if re.search(r"(?:老人|长辈)同行", preference):
                remaining = re.sub(r"(?:老人|长辈)同行", "", preference).strip(" （）()，,。")
                if remaining and remaining in user_text:
                    preferences.append(remaining)
            else:
                preferences.append(preference)
        itinerary.request_summary.preferences = preferences
        for day in itinerary.days:
            for item in day.items:
                if item.tips is not None:
                    cleaned_tips = _PARTY_ASSUMPTION.sub("", item.tips)
                    cleaned_tips = re.sub(r"[（(][^）)]*(?:老人|长辈)同行[^）)]*[）)]", "", cleaned_tips)
                    cleaned_tips = re.sub(r"(?:[，,、；;]\s*)?(?:因)?(?:老人|长辈)同行(?:需调整|建议|安排)?(?=[，,、；;。！？\s]|$)", "", cleaned_tips)
                    cleaned_tips = re.sub(r"(?:因)?(?:老人|长辈)同行", "", cleaned_tips)
                    cleaned_tips = re.sub(r"[（(]\s*[）)]", "", cleaned_tips)
                    cleaned_tips = re.sub(r"([，,、；;])\s*([。！？])", r"\2", cleaned_tips)
                    cleaned_tips = re.sub(r"([，,、；;])\1+", r"\1", cleaned_tips).strip(" ，,、；;")
                    item.tips = cleaned_tips
        itinerary.follow_up_questions = [question for question in itinerary.follow_up_questions
                                        if not re.search(r"(?:老人|长辈)同行", question)]
    notes = []
    for note in itinerary.unconfirmed:
        if rail_ready and note == _RAIL_GAP:
            continue
        if local_ready and note == _LOCAL_GAP:
            continue
        dates = set(re.findall(r"20\d{2}-\d{2}-\d{2}", note))
        weather_ready = dates <= verified_dates if dates else all_weather
        if (weather_ready and "天气" in note and (_WEATHER_GAP.search(note) or _WEATHER_DATE_GAP.fullmatch(note))
                and not re.search(r"门票|预约|开放|铁路|班次|价格|接驳|实时实况|预报.*变化|天气.*变化", note)):
            continue
        if user_text and not elderly_requested:
            note = _PARTY_ASSUMPTION.sub("", note).strip()
        if note and note not in notes:
            notes.append(note)
    itinerary.unconfirmed = notes
