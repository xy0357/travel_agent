"""Lightweight single-tool execution for direct @tool group-chat queries."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
import uuid
from contextlib import nullcontext
from datetime import datetime, timedelta
from typing import Any

from agent.integrations.evidence import restore_envelope
from agent.itinerary.time_slots import shanghai_tz
from agent.memory.store import MemoryStore
from agent.planning.direct_tool import DirectToolIntent
from agent.planning.intent import (
    CITY_RE,
    ORIGIN_CONTEXT_RE,
    parse_intent,
    parse_rail_station_preferences,
    parse_rail_time_targets,
)
from agent.planning.messages import DIRECT_TOOL_MESSAGE_NAME, is_user_request
from agent.planning.requests import compact_search_keywords
from agent.planning.research import (
    _filter_station_pref_rail,
    decoded,
    destination_anchor,
)
from agent.runtime.tool_cards import (
    build_tool_call_summary,
    build_tool_result_card,
    tool_persona,
)
from agent.runtime.trace import Trace
from agent.security import redact_sensitive

_WEEKDAY_MAP = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
_ROUTE_SPLIT_RE = re.compile(
    r"^\s*(?P<from>.+?)\s*(?:打车|开车|坐公交|乘地铁|乘坐地铁|公交|地铁|步行|骑行)?\s*(?:到|去|前往|->|→)\s*(?P<to>.+?)\s*$"
)
_ROUTE_TAIL_NOISE_RE = re.compile(
    r"(?:要多久|要多长时间|多长时间|多久|怎么走|怎么去|路线|多少公里|多少钱|费用|怎么坐车)[？?!！。.\s]*$"
)


def _today_local():
    return datetime.now(shanghai_tz()).date()


def _resolve_direct_date(text: str, previous_itinerary: dict[str, Any] | None) -> str:
    today = _today_local()
    parsed = parse_intent(text, today=today)
    if parsed.get("start_date"):
        return str(parsed["start_date"])
    if "大后天" in text:
        return (today + timedelta(days=3)).isoformat()
    if "后天" in text:
        return (today + timedelta(days=2)).isoformat()
    if any(tok in text for tok in ("明天", "明晚", "明早")):
        return (today + timedelta(days=1)).isoformat()
    if any(tok in text for tok in ("今天", "今晚")):
        return today.isoformat()
    wk = re.search(r"(?:本|这|下)?(?:周|星期)([一二三四五六日天])", text)
    if wk:
        target_wd = _WEEKDAY_MAP[wk.group(1)]
        if "下" in wk.group(0):
            offset = (7 - today.weekday()) + target_wd
        else:
            offset = (target_wd - today.weekday()) % 7
        return (today + timedelta(days=offset)).isoformat()
    if isinstance(previous_itinerary, dict):
        summary = previous_itinerary.get("request_summary") or {}
        if summary.get("start_date"):
            return str(summary["start_date"])
    return (today + timedelta(days=1)).isoformat()


def _default_city_from_context(
    raw_query: str,
    clean_query: str,
    previous_itinerary: dict[str, Any] | None,
) -> tuple[str, str]:
    slots = parse_intent(clean_query)
    origin = str(slots.get("origin") or "")
    dest = str(slots.get("destination") or "")
    if not origin:
        m = ORIGIN_CONTEXT_RE.match(raw_query or "")
        if m:
            origin = m.group("origin").strip()
    if isinstance(previous_itinerary, dict):
        req = previous_itinerary.get("request_summary") or {}
        origin = origin or str(req.get("origin") or "")
        dest = dest or str(req.get("destination") or "")
    return origin, dest


def _extract_geo_point(data: Any) -> str | None:
    parsed = decoded(data)
    items = (
        parsed
        if isinstance(parsed, list)
        else (parsed.get("geocodes") or parsed.get("results") or [])
        if isinstance(parsed, dict)
        else []
    )
    for item in items:
        if not isinstance(item, dict):
            continue
        loc = item.get("location")
        if isinstance(loc, str) and "," in loc:
            return loc.strip()
        if "longitude" in item and "latitude" in item:
            return f"{item['longitude']},{item['latitude']}"
    return None


def _clean_route_endpoint(text: str) -> str:
    cleaned = _ROUTE_TAIL_NOISE_RE.sub("", text or "").strip()
    cleaned = re.sub(r"^(?:从|在)\s*", "", cleaned).strip()
    return cleaned


_CHINESE_DAY_MAP = {
    "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}
_GUIDE_FILLER_RE = re.compile(
    r"帮忙|帮我|请帮我|麻烦|能不能|可以|顺便|想(?:要)?|给我|提供|"
    r"搜(?:一下|索|一些|一搜|点|搜)?|找(?:一下|一些|一找|点|找)?|"
    r"查(?:一下|询|一些|一查|点|查)?|看(?:一下|一看|一些|点|看)?|"
    r"了解(?:一下)?|参考(?:一下)?|推荐(?:一下|一些|点)?|整理(?:一下)?|汇总(?:一下)?|"
    r"相关资料|参考资料|旅游资料|旅行资料|攻略资料|游记资料|图文资料|资料|信息|内容|情况|"
    r"怎么玩|有什么好玩的|有什么推荐|好玩的|哪些|一些|一点|一下|几个|几篇|随便|随意"
)
_GUIDE_GENERIC_WORDS_RE = re.compile(
    r"(?:旅游|旅行|游玩|出行)?(?:攻略|笔记|游记|指南|合集|建议|方案|推荐|路线)"
)


def _extract_trip_days(raw_query: str, previous_itinerary: dict[str, Any] | None) -> int | None:
    if isinstance(previous_itinerary, dict):
        days_list = previous_itinerary.get("days")
        if isinstance(days_list, list) and days_list:
            return len(days_list)
        req = previous_itinerary.get("request_summary") or {}
        if isinstance(req.get("days"), int) and 1 <= req["days"] <= 30:
            return int(req["days"])
    body = ORIGIN_CONTEXT_RE.sub("", raw_query or "")
    m = re.search(r"([1-9]\d?|[一二两三四五六七八九十])\s*(?:天|日)", body)
    if not m:
        return None
    tok = m.group(1)
    days = int(tok) if tok.isdigit() else _CHINESE_DAY_NUMS_VALUE(tok)
    return days if days and 1 <= days <= 30 else None


def _CHINESE_DAY_NUMS_VALUE(token: str) -> int | None:
    return _CHINESE_DAY_MAP.get(token)


def _extract_concrete_guide_topic(clean: str, default_dest: str) -> str:
    """Return concrete travel search terms after removing generic request filler."""
    stripped = _GUIDE_FILLER_RE.sub(" ", clean or "")
    stripped = re.sub(r"[，,。；;！？?!、]+", " ", stripped)
    tokens: list[str] = []
    for raw_tok in stripped.split():
        tok = re.sub(r"^(?:的|了|关于|去|到|在)+|(?:的|了|吧|呢|啊|嘛)+$", "", raw_tok).strip()
        if not tok or tok in {"的", "了", "和", "与", "跟", "及", "啊", "吧", "呢", "嘛", "请", "要"}:
            continue
        tokens.append(tok)
    topic = " ".join(tokens).strip()
    if not topic:
        return ""
    substance = topic
    if default_dest:
        for variant in (default_dest, default_dest.removesuffix("市")):
            if variant:
                substance = substance.replace(variant, " ")
    substance = CITY_RE.sub(" ", substance)
    substance = _GUIDE_GENERIC_WORDS_RE.sub(" ", substance)
    substance = re.sub(
        r"(?:[1-9]\d?|[一二两三四五六七八九十几])\s*(?:天|日)|自由行|旅游|旅行|想去|游玩|逛逛|玩一玩",
        " ",
        substance,
    )
    substance = re.sub(r"[\s的了和与跟在去到吧呢啊嘛想玩逛游、，,。！？?!]+", "", substance)
    return topic if substance else ""


def _build_direct_rednote_keywords(
    clean: str,
    *,
    raw_query: str,
    previous_itinerary: dict[str, Any] | None,
) -> str:
    _, default_dest = _default_city_from_context(raw_query, clean, previous_itinerary)
    days = _extract_trip_days(raw_query, previous_itinerary)
    topic = _extract_concrete_guide_topic(clean, default_dest)
    dest = default_dest or (CITY_RE.search(clean or "").group(0) if CITY_RE.search(clean or "") else "")
    if not topic:
        days_tag = f"{days}日游 " if days else ""
        if dest:
            return f"{dest} {days_tag}旅游攻略 必去景点 美食"
        fallback = compact_search_keywords(clean, query=raw_query, destination=default_dest)
        return fallback or "旅游攻略 必去景点 美食推荐"
    if default_dest and default_dest.removesuffix("市") not in topic and not CITY_RE.search(topic):
        return f"{default_dest} {topic}"[:60]
    if dest and dest.removesuffix("市") in topic:
        return topic[:60]
    compacted = compact_search_keywords(topic, query=clean, destination=default_dest)
    return (compacted or topic)[:60]


def _build_direct_diandian_question(
    clean: str,
    *,
    raw_query: str,
    previous_itinerary: dict[str, Any] | None,
) -> str:
    from agent.integrations.diandian import clean_text

    _, default_dest = _default_city_from_context(raw_query, clean, previous_itinerary)
    days = _extract_trip_days(raw_query, previous_itinerary)
    topic = _extract_concrete_guide_topic(clean, default_dest)
    dest = default_dest or (CITY_RE.search(clean or "").group(0) if CITY_RE.search(clean or "") else "")
    days_label = f"{days}日游" if days else "自由行"
    if not topic:
        if dest:
            return f"请为{dest}{days_label}整理实用旅游攻略：推荐必去景点、地道美食、顺路玩法动线和常见避坑提醒。"
        return "请整理热门目的地旅游攻略：必去景点、地道美食、顺路安排与常见避坑建议。"
    if default_dest and default_dest.removesuffix("市") not in clean and not CITY_RE.search(clean):
        return clean_text(f"{default_dest}{days_label}：{clean}", 500)
    return clean_text(clean, 500)


def _registry_supports_result_filter(registry: Any) -> bool:
    explicit = getattr(registry, "has_result_filter", None)
    if isinstance(explicit, bool):
        return explicit
    reg_execute = getattr(registry, "execute", None)
    if not callable(reg_execute):
        return False
    try:
        sig = inspect.signature(reg_execute)
    except (TypeError, ValueError):
        return False
    return "result_filter" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _memory_context_itinerary(
    memory: MemoryStore | None,
    session_id: str,
    user_id: str,
) -> dict[str, Any] | None:
    if memory is None or not session_id:
        return None
    memory.ensure_session(session_id, user_id)
    summary = memory.get_summary(session_id)
    history = memory.load_messages(session_id)
    req: dict[str, Any] = {}
    if isinstance(summary, dict):
        constraints = summary.get("constraints")
        if isinstance(constraints, dict):
            origin = str(constraints.get("出发地") or constraints.get("origin") or "").strip()
            dest = str(constraints.get("目的地") or constraints.get("destination") or "").strip()
            start_date = str(constraints.get("出发日期") or constraints.get("start_date") or "").strip()
            if origin:
                req["origin"] = origin
            if dest:
                req["destination"] = dest
            if start_date:
                req["start_date"] = start_date
        if not req.get("destination") and isinstance(summary.get("goal"), str):
            goal_slots = parse_intent(summary["goal"])
            if goal_slots.get("destination"):
                req["destination"] = str(goal_slots["destination"])
            if not req.get("origin") and goal_slots.get("origin"):
                req["origin"] = str(goal_slots["origin"])
    for message in reversed(history):
        if not is_user_request(message):
            continue
        slots = parse_intent(str(message.get("content") or ""))
        for key in ("origin", "destination", "start_date", "days"):
            if key not in req and slots.get(key) is not None:
                req[key] = slots[key]
        if all(req.get(key) for key in ("origin", "destination", "start_date", "days")):
            break
    if not req:
        return None
    days_count = req.get("days")
    return {
        "request_summary": req,
        **({"days": [{} for _ in range(days_count)]} if isinstance(days_count, int) and days_count > 0 else {}),
    }


async def run_direct_tool(
    intent: DirectToolIntent,
    raw_query: str,
    *,
    registry: Any,
    trace: Trace,
    previous_itinerary: dict[str, Any] | None = None,
    session_id: str = "",
    user_id: str = "local-user",
    model_profile: str | None = None,
    reply_to: dict[str, Any] | None = None,
    memory: MemoryStore | None = None,
) -> dict[str, Any]:
    """Execute one lightweight direct @tool turn without mutating the current itinerary."""
    try:
        effective_previous = previous_itinerary
        if effective_previous is None:
            effective_previous = _memory_context_itinerary(memory, session_id, user_id)
        elif memory is not None and session_id:
            memory.ensure_session(session_id, user_id)
        trace.event(
            "run_start",
            query=raw_query,
            user_id=user_id,
            session_id=session_id,
            model_profile=model_profile,
            mode="direct_tool",
            target_persona=intent.persona,
            **({"reply_to": reply_to} if reply_to is not None else {}),
        )
        messages: list[dict[str, Any]] = [
            {"role": "user", "name": DIRECT_TOOL_MESSAGE_NAME, "content": raw_query},
        ]

        async def invoke(
            name: str,
            args: dict[str, Any],
            *,
            display_args: dict[str, Any] | None = None,
            private_args: dict[str, Any] | None = None,
            result_filter: Any = None,
        ) -> dict[str, Any]:
            cid = f"direct_{uuid.uuid4().hex[:12]}"
            shown = display_args if display_args is not None else args
            trace.event(
                "tool_call",
                name=name,
                call_id=cid,
                target_persona=tool_persona(name),
                call_summary=build_tool_call_summary(name, shown),
                raw_arguments=shown,
            )
            started = time.monotonic()
            entry = registry.get(name) if registry is not None else None
            if not entry:
                env: dict[str, Any] = {
                    "ok": False,
                    "tool": name,
                    "error": {"code": "TOOL_UNAVAILABLE", "message": f"{intent.persona} 工具当前未配置或未就绪。"},
                }
            else:
                max_cap = (
                    95.0
                    if name in {"data__diandian_ask", "rednote__search_notes", "rednote__get_note_content"}
                    else 30.0
                )
                timeout_s = min(float(getattr(entry[0], "timeout_s", max_cap) or max_cap), max_cap)
                options: dict[str, Any] = {}
                if result_filter is not None and _registry_supports_result_filter(registry):
                    options["result_filter"] = result_filter
                try:
                    raw_env = await asyncio.wait_for(
                        registry.execute(name, private_args or args, status_id=cid, **options),
                        timeout_s,
                    )
                    env = json.loads(raw_env)
                    if not isinstance(env, dict):
                        raise TypeError("Invalid tool envelope")
                    if result_filter is not None and not _registry_supports_result_filter(registry):
                        env = result_filter(env)
                except TimeoutError:
                    env = {
                        "ok": False,
                        "tool": name,
                        "error": {"code": "RESEARCH_TIMEOUT", "message": f"{intent.persona} 查询超时，请稍后再试。"},
                    }
                except Exception as error:  # noqa: BLE001 - surface concise diagnostic cleanly
                    env = {
                        "ok": False,
                        "tool": name,
                        "error": {"code": "TOOL_EXCEPTION", "message": redact_sensitive(str(error) or type(error).__name__)[:160]},
                    }
            env = await restore_envelope(env)
            if name.startswith("rednote__") or name == "data__diandian_ask":
                from agent.integrations.diandian import public_detail_result

                env = public_detail_result(env)
            tool_card = build_tool_result_card(name, shown, env)
            trace.event(
                "tool_result",
                name=name,
                call_id=cid,
                ok=env.get("ok", False),
                error_code=(env.get("error") or {}).get("code"),
                result_chars=(env.get("meta") or {}).get("result_chars"),
                duration_ms=round((time.monotonic() - started) * 1000),
                **({"tool_card": tool_card} if tool_card is not None else {}),
            )
            messages.extend(
                (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": cid,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(args, ensure_ascii=False),
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": json.dumps(env, ensure_ascii=False),
                    },
                )
            )
            env["_tool_card"] = tool_card
            return env

        answer = ""
        if intent.target == "rail":
            answer = await _handle_direct_rail(intent, raw_query, effective_previous, invoke)
        elif intent.target == "amap":
            answer = await _handle_direct_amap(intent, raw_query, effective_previous, invoke)
        elif intent.target == "rednote":
            answer = await _handle_direct_rednote(intent, raw_query, effective_previous, invoke)
        elif intent.target == "weather":
            answer = await _handle_direct_weather(intent, raw_query, effective_previous, invoke)
        elif intent.target == "diandian":
            answer = await _handle_direct_diandian(
                intent,
                registry,
                invoke,
                raw_query=raw_query,
                previous_itinerary=effective_previous,
            )
        elif intent.target == "guide_search":
            answer = await _handle_direct_guide_search(
                intent,
                raw_query,
                effective_previous,
                invoke,
            )
        elif intent.target == "flyai":
            answer = await _handle_direct_flyai(
                intent,
                raw_query,
                effective_previous,
                invoke,
            )

        messages.append({"role": "assistant", "content": answer})
        if memory is not None and session_id:
            memory.save_messages(session_id, messages, batch_id=trace.run_id)
        messages_path = trace.save_messages(messages)
        trace.event("run_end", status="finished", mode="direct_tool", steps=1)
        return {
            "run_id": trace.run_id,
            "status": "finished",
            "answer": answer,
            "messages": messages,
            "messages_path": messages_path,
            "trace_path": str(trace.path),
            "itinerary": None,
            "issues": [],
            "preserve_itinerary": True,
            "session_id": session_id,
        }
    finally:
        trace.close()


async def _handle_direct_rail(
    intent: DirectToolIntent,
    raw_query: str,
    previous_itinerary: dict[str, Any] | None,
    invoke: Any,
) -> str:
    clean = intent.clean_query
    travel_date = _resolve_direct_date(clean, previous_itinerary)
    origin, dest = _default_city_from_context(raw_query, clean, previous_itinerary)

    # Try explicit A到B pattern on clean query (may include station names like 上海虹桥).
    from_station = ""
    to_station = ""
    pair_match = re.search(
        r"([\u4e00-\u9fff]{2,8}(?:虹桥|松江|浦东|[东西南北]站|站)?)\s*(?:到|去|至|→|->)\s*"
        r"([\u4e00-\u9fff]{2,8}(?:虹桥|松江|浦东|[东西南北]站|站)?)",
        clean,
    )
    if pair_match:
        from_station = re.sub(
            r"^(?:帮我|请|查一下|查询|查|看看|看下|找一下|找|搜|明晚|明天|明早|早上|上午|中午|下午|傍晚|晚上|凌晨|夜间|"
            r"后天|大后天|今晚|今天|(?:本|这|下)?(?:周|星期)[一二三四五六日天]|[\d:：点半]+|之?后|以?后|之?前|以前|前后|左右|从|自|\s)+",
            "",
            pair_match.group(1),
        ).strip()
        to_station = re.sub(
            r"(?:的高铁|的车次|的二等座|的一等座|的动车|的车票|的票|二等座|一等座|高铁|动车|火车|车次|车票|的).*$",
            "",
            pair_match.group(2),
        ).strip()
    station_prefs = parse_rail_station_preferences(clean)
    if not from_station or not to_station:
        from_station = from_station or origin
        to_station = to_station or dest
    if not from_station or not to_station:
        return "请补充出发城市和目的城市（例如「北京到上海高铁」），我再帮你查询 12306 车次。右侧当前行程保持不变。"
    from_pref = station_prefs.get("outbound_from") or station_prefs.get("return_from") or (
        from_station if any(tok in from_station for tok in ("虹桥", "松江", "浦东", "东", "西", "南", "北", "站")) else None
    )
    to_pref = station_prefs.get("outbound_to") or station_prefs.get("return_to") or (
        to_station if any(tok in to_station for tok in ("虹桥", "松江", "浦东", "东", "西", "南", "北", "站")) else None
    )
    time_targets = parse_rail_time_targets(clean)
    time_target = time_targets.get("outbound") or time_targets.get("return") or time_targets.get("any")
    if time_target is None and any(tok in clean for tok in ("明晚", "今晚", "晚上", "夜间")):
        time_target = {"target_min": None, "earlier_than": None, "later_than": 18 * 60}
    earliest = max(0, (time_target["later_than"] // 60) if (time_target and time_target.get("later_than") is not None) else (18 if "晚" in clean else 0))
    latest = min(24, (time_target["earlier_than"] // 60) + 1 if (time_target and time_target.get("earlier_than") is not None) else 24)
    filters = "" if any(w in clean for w in ("卧铺", "普速", "K", "T", "Z")) else "GD"
    args = {
        "date": travel_date,
        "fromStation": from_station.removesuffix("站"),
        "toStation": to_station.removesuffix("站"),
        "limitedNum": 0 if (from_pref or to_pref or time_target) else 20,
        "format": "json",
        "trainFilterFlags": filters,
        "sortFlag": "startTime",
        "earliestStartTime": earliest,
        "latestStartTime": latest,
    }
    res_filter = _filter_station_pref_rail(from_pref, to_pref, time_target=time_target)
    env = await invoke("rail__get-tickets", args, result_filter=res_filter)
    if not env.get("ok"):
        msg = str((env.get("error") or {}).get("message") or "12306 查询失败")
        return f"已向 12306 查询，但未能拿到车次结果：{msg}。右侧当前行程保持不变。"
    card = env.get("_tool_card") or {}
    items = card.get("items") or []
    if not items:
        return f"12306 在 {travel_date}（{from_station} → {to_station}）未查到符合条件的可售车次，右侧当前行程保持不变。"
    top = "；".join(f"{it['title']}（{it.get('subtitle', '')} {it.get('price', '')}）".strip() for it in items[:3])
    return (
        f"12306 已返回 {travel_date} 的车次候选（仅作单独查询展示，尚未改动右侧当前行程）：{top}。"
        "可直接点击卡片中的「改用此项 / 采用到行程」更新行程。"
    )


async def _handle_direct_amap(
    intent: DirectToolIntent,
    raw_query: str,
    previous_itinerary: dict[str, Any] | None,
    invoke: Any,
) -> str:
    clean = intent.clean_query
    _, default_dest = _default_city_from_context(raw_query, clean, previous_itinerary)
    city_match = CITY_RE.search(clean)
    city = city_match.group(0) if city_match else (default_dest or "")
    mode = (
        "driving"
        if any(w in clean for w in ("打车", "打的", "滴滴", "网约车", "驾车", "开车"))
        else "walking"
        if any(w in clean for w in ("步行", "走路"))
        else "transit"
    )
    cleaned_route = _clean_route_endpoint(clean)
    m = _ROUTE_SPLIT_RE.match(cleaned_route)
    if not m:
        geo = await invoke("data__amap_geocode", {"address": cleaned_route, "city": city or cleaned_route})
        if not geo.get("ok"):
            return f"高德地图未能定位「{cleaned_route}」：{(geo.get('error') or {}).get('message', '请补充城市或地名')}。"
        card = geo.get("_tool_card") or {}
        return f"高德地图已定位：{card.get('headline', cleaned_route)}。右侧当前行程保持不变。"

    from_place = _clean_route_endpoint(m.group("from"))
    to_place = _clean_route_endpoint(m.group("to"))
    geo_a = await invoke("data__amap_geocode", {"address": from_place, "city": city or from_place})
    geo_b = await invoke("data__amap_geocode", {"address": to_place, "city": city or to_place})
    coord_a = _extract_geo_point(geo_a.get("data")) if geo_a.get("ok") else None
    coord_b = _extract_geo_point(geo_b.get("data")) if geo_b.get("ok") else None
    if not coord_a or not coord_b:
        return f"高德地图未能解析「{from_place}」或「{to_place}」的准确坐标，请补充完整地名或城市名后重试。"

    route_args: dict[str, Any] = {
        "origin": coord_a,
        "destination": coord_b,
        "mode": mode,
        **({"city": city} if city else {}),
    }
    display_args = {**route_args, "origin_name": from_place, "destination_name": to_place}
    route_env = await invoke("data__amap_route", route_args, display_args=display_args)
    if not route_env.get("ok"):
        return f"高德地图路线查询失败：{(route_env.get('error') or {}).get('message', '服务暂不可用')}。"
    card = route_env.get("_tool_card") or {}
    return f"高德地图已单独查询（未改动右侧当前行程）：{card.get('headline', f'{from_place} → {to_place}')}。"


async def _handle_direct_rednote(
    intent: DirectToolIntent,
    raw_query: str,
    previous_itinerary: dict[str, Any] | None,
    invoke: Any,
) -> str:
    clean = intent.clean_query
    kw = _build_direct_rednote_keywords(
        clean,
        raw_query=raw_query,
        previous_itinerary=previous_itinerary,
    )
    private_urls: dict[str, str] = {}

    def _protect(env: dict[str, Any]) -> dict[str, Any]:
        from agent.integrations.diandian import protect_rednote_search_result

        return protect_rednote_search_result(env, private_urls)

    res = await invoke("rednote__search_notes", {"keywords": kw[:60], "limit": 6}, result_filter=_protect)
    private_urls.clear()
    if not res.get("ok"):
        return f"小红书搜索未完成：{(res.get('error') or {}).get('message', '请稍后重试')}。右侧当前行程保持不变。"
    card = res.get("_tool_card") or {}
    return (
        f"小红书已按「{kw[:60]}」返回：{card.get('headline', '相关攻略笔记')}（仅群内展示，未改动右侧当前行程）。"
        "可展开每条笔记预览内容，并勾选多项后点击「批量采纳」或单条「改用此项」。"
    )


async def _handle_direct_weather(
    intent: DirectToolIntent,
    raw_query: str,
    previous_itinerary: dict[str, Any] | None,
    invoke: Any,
) -> str:
    clean = intent.clean_query
    travel_date = _resolve_direct_date(clean, previous_itinerary)
    _, default_dest = _default_city_from_context(raw_query, clean, previous_itinerary)
    city_match = CITY_RE.search(clean)
    city = city_match.group(0) if city_match else default_dest
    if not city:
        return "请补充要查询天气的城市名称，我再为你查询实时预报。右侧当前行程保持不变。"
    geo = await invoke("data__amap_geocode", {"address": city, "city": city})
    anchor = destination_anchor(geo.get("data"), city) if geo.get("ok") else None
    if anchor is None:
        om_geo = await invoke("open_meteo__geocoding", {"name": city, "count": 5, "language": "zh", "countryCode": "CN"})
        anchor = destination_anchor(om_geo.get("data"), city) if om_geo.get("ok") else None
    if anchor is None:
        return f"气象 Bot 未能定位「{city}」坐标，暂无法查询天气。"
    from agent.maps.navigation import weather_coordinates

    lng, lat = weather_coordinates(anchor)
    forecast = await invoke(
        "open_meteo__weather_forecast",
        {
            "latitude": lat,
            "longitude": lng,
            "start_date": travel_date,
            "end_date": travel_date,
            "timezone": "Asia/Shanghai",
            "daily": ["weather_code", "temperature_2m_max", "temperature_2m_min", "precipitation_sum"],
        },
    )
    if not forecast.get("ok"):
        return f"气象查询失败：{(forecast.get('error') or {}).get('message', '请稍后重试')}。"
    card = forecast.get("_tool_card") or {}
    return f"气象已查询 {city} {travel_date} 天气（未改动右侧当前行程）：{card.get('headline', '')}。"


async def _handle_direct_diandian(
    intent: DirectToolIntent,
    registry: Any,
    invoke: Any,
    *,
    raw_query: str = "",
    previous_itinerary: dict[str, Any] | None = None,
) -> str:
    from agent.integrations.diandian import TOOL_NAME, DiandianProvider

    question = _build_direct_diandian_question(
        intent.clean_query,
        raw_query=raw_query or intent.clean_query,
        previous_itinerary=previous_itinerary,
    )
    entry = registry.get(TOOL_NAME) if registry is not None else None
    provider = entry[1] if entry else None
    scope = provider.request_scope() if isinstance(provider, DiandianProvider) else nullcontext()
    with scope:
        res = await invoke(TOOL_NAME, {"question": question})
    if not res.get("ok"):
        return f"点点未完成提问：{(res.get('error') or {}).get('message', '请稍后重试')}。"
    data = decoded(res.get("data"))
    ans = str(data.get("answer") or "") if isinstance(data, dict) else ""
    snippet = redact_sensitive(ans)[:260]
    return f"点点参考建议（未独立核验，未改动右侧当前行程）：{snippet or '已返回参考卡片'}"


async def _handle_direct_guide_search(
    intent: DirectToolIntent,
    raw_query: str,
    previous_itinerary: dict[str, Any] | None,
    invoke: Any,
) -> str:
    clean = intent.clean_query
    _, default_dest = _default_city_from_context(raw_query, clean, previous_itinerary)
    slots = parse_intent(clean)
    city_match = CITY_RE.search(clean)
    dest = str(slots.get("destination") or (city_match.group(0) if city_match else "") or default_dest or "").strip()
    days = slots.get("days")
    search_query = clean if len(clean) >= 4 else (f"{dest} 旅游攻略 必去景点 美食" if dest else clean)
    if dest and dest.removesuffix("市") not in search_query:
        search_query = f"{dest} {search_query}"
    args: dict[str, Any] = {
        "query": search_query[:120],
        **({"destination": dest} if dest else {}),
        **({"days": days} if isinstance(days, int) and 1 <= days <= 30 else {}),
        "limit": 6,
    }
    res = await invoke("data__guide_search", args)
    if not res.get("ok"):
        return f"公开攻略搜索暂未返回结果：{(res.get('error') or {}).get('message', '请稍后重试')}。右侧当前行程保持不变。"
    card = res.get("_tool_card") or {}
    headline = redact_sensitive(str(card.get("headline") or "已返回公开攻略参考"))[:120]
    return (
        f"攻略搜索已为你找到「{headline}」（仅群内补充参考，未改动右侧当前行程）。"
        "可展开每条来源查看摘要，并点击「改用此项」或加入心愿单。"
    )


async def _handle_direct_flyai(
    intent: DirectToolIntent,
    raw_query: str,
    previous_itinerary: dict[str, Any] | None,
    invoke: Any,
) -> str:
    clean = intent.clean_query
    origin, default_dest = _default_city_from_context(raw_query, clean, previous_itinerary)
    slots = parse_intent(clean)
    city_match = CITY_RE.search(clean)
    dest = str(slots.get("destination") or (city_match.group(0) if city_match else "") or default_dest or "").strip()
    orig = str(slots.get("origin") or origin or "").strip()
    budget = slots.get("budget_cny") or slots.get("budget")

    if any(tok in clean for tok in ("机票", "航班", "飞往", "飞去", "飞回", "直飞")):
        if not orig or not dest or orig.removesuffix("市") == dest.removesuffix("市"):
            return "请补充出发城市和到达城市（例如「@飞猪 上海到成都机票」），我再为你实时查询。"
        dep_date = _resolve_direct_date(clean, previous_itinerary)
        args: dict[str, Any] = {
            "origin": orig.removesuffix("市"),
            "destination": dest.removesuffix("市"),
            "dep_date": dep_date,
            "direct_only": True,
            **({"max_price": int(budget)} if isinstance(budget, (int, float)) and budget > 0 else {}),
            "limit": 6,
        }
        res = await invoke("data__flyai_flights", args)
        if not res.get("ok"):
            return f"飞猪机票查询未返回可用航班：{(res.get('error') or {}).get('message', '请稍后重试')}。右侧当前行程保持不变。"
        card = res.get("_tool_card") or {}
        return f"飞猪旅行已实时查询机票（未改动右侧当前行程）：{card.get('headline', f'{orig} → {dest}')}。"

    if any(tok in clean for tok in ("景区", "景点", "门票")) and not any(tok in clean for tok in ("酒店", "住宿", "民宿", "客栈")):
        target_city = (dest or orig).removesuffix("市")
        if not target_city:
            return "请补充想查询景点的城市名（例如「@飞猪 成都 5A 景区」）。右侧当前行程保持不变。"
        res = await invoke("data__flyai_poi", {"city": target_city, "keyword": clean[:40], "limit": 6})
        if not res.get("ok"):
            return f"飞猪景点查询暂未返回结果：{(res.get('error') or {}).get('message', '请稍后重试')}。"
        card = res.get("_tool_card") or {}
        return f"飞猪旅行已检索景点（未改动右侧当前行程）：{card.get('headline', target_city)}。"

    hotel_dest = (dest or orig).removesuffix("市")
    if not hotel_dest:
        return "请补充想住的城市或景区附近位置（例如「@飞猪 成都宽窄巷子附近 400 元以内酒店」）。右侧当前行程保持不变。"
    ci = _resolve_direct_date(clean, previous_itinerary)
    try:
        co = (datetime.fromisoformat(ci).date() + timedelta(days=1)).isoformat()
    except ValueError:
        co = ""
    from agent.planning.requests import requested_places

    places = requested_places(clean)
    poi_name = places[0] if places else ""
    args = {
        "destination": hotel_dest,
        **({"poi_name": poi_name} if poi_name else {}),
        "check_in_date": ci,
        **({"check_out_date": co} if co else {}),
        **({"max_price": int(budget)} if isinstance(budget, (int, float)) and budget > 0 else {}),
        "sort": "rate_desc",
        "limit": 6,
    }
    res = await invoke("data__flyai_hotels", args)
    if not res.get("ok"):
        return f"飞猪酒店查询未返回结果：{(res.get('error') or {}).get('message', '请稍后重试')}。右侧当前行程保持不变。"
    card = res.get("_tool_card") or {}
    return f"飞猪旅行已实时查询酒店参考价（未改动右侧当前行程）：{card.get('headline', hotel_dest)}。"
