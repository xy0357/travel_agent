"""Deterministic request constraints, search keywords and retry recognition."""

import re
from contextvars import ContextVar
from typing import Any

from agent.planning.intent import (
    CITY_RE,
    ORIGIN_CONTEXT_RE,
    _normalize_domestic_city,
    _num,
    parse_intent,
    strip_chat_mentions,
)

active_request_query: ContextVar[str] = ContextVar("active_request_query", default="")

_SEARCH_NOISE = re.compile(
    r"(?<!\d)\d{4}[-/.年]\s*\d{1,2}[-/.月]\s*\d{1,2}[日号]?"
    r"|\d{1,2}\s*月\s*\d{1,2}\s*[日号]?"
    r"|(?<!\d)\d{1,2}[/.-]\d{1,2}(?!\d)"
    r"|(?<!\d)(?:19|20)\d{2}[01]\d[0-3]\d(?!\d)"
    r"|(?:19|20)\d{2}\s*年?|\d{1,2}\s*月|\d{1,2}\s*[日号]"
    r"|(?:本|这|下|上)(?:个)?(?:周末|周|星期|月|年)"
    r"|(?:周|星期)[一二三四五六日天]|今天|明天|后天|昨天|今年|明年|后年"
    r"|(?:预算|花费|不超过|控制在)\s*[\d,]+\s*(?:元|块|人民币|rmb)?"
    r"|[\d,]+\s*(?:元|块|人民币|rmb)"
    r"|[一二两三四五六七八九十\d]+\s*(?:名|位)?(?:成人|儿童|长辈|老人|大人|小孩)"
    r"|[一二两三四五六七八九十\d]+\s*(?:天|日游|日行程|晚|个人|人)",
    re.IGNORECASE,
)
_SEARCH_META = re.compile(
    r"日期|人数|预算|出发地|出发|开放时间|票价|费用|天气|真实来源|核验|待确认"
    r"|请|帮我|规划|安排|估算|说明|补充信息|需要补充|推荐一下|交通"
    # Trip-slot labels are structure, not search content: a query built from
    # ``目的地：苏州 / 行期：2026-10-28`` must never search "苏州 目的地 行期".
    r"|目的地|行期|出行|返程|单程|往返|天数|游玩|游览偏好|偏好|需求|行程|日程|路线|约束|补充"
)
# Retained for callers of the historical module export; search intents are open-ended.
_SEARCH_THEMES = (
    "景点", "风景", "风光", "美食", "地标", "打卡", "小吃", "公园",
    "山峰", "森林", "徒步", "云海", "海边", "沙滩", "日落", "夜景", "街巷",
    "博物馆", "古镇", "人文", "自然", "小众", "咖啡", "亲子", "攻略",
)
_SEARCH_TOUR = re.compile(
    r"(?<![\d年月/.-])[一二两三四五六七八九十\d]{1,3}(?:天|日)"
    r"(?:[一二两三四五六七八九十\d]{1,3}晚)?"
    r"(?:游(?:规划|攻略|路线|行程)?|(?:行程)?规划|攻略|行程|路线)"
)
# Companion, accessibility and pace constraints describe how to travel, not
# what to look for: "老人同行 / 不爬山 / 要午休" must not become note keywords.
_SEARCH_CONSTRAINT = re.compile(
    r"不爬山|不爬楼|少走路|要午休|午休|休息|同行|随行|老人|长辈|成人|儿童|小孩|婴儿"
    r"|无障碍|轮椅|慢节奏|轻松|不编造|编造"
    r"|^(?:不|别|不要|无需|避免|尽量|务必)"
)
# Merged requests carry prose ("我们从上海出发") whose fragments are not topics.
_SEARCH_STOP = frozenset({
    "我们", "咱们", "大家", "本人", "你们", "经验", "慢游", "数据", "次", "安排",
    "出发", "往返", "单程", "住", "玩", "吃", "看", "查", "请", "要", "需",
})


def compact_search_keywords(keywords: str, *, query: str = "", destination: str = "") -> str:
    """Return one focused intent; selection and randomness belong to the session."""
    return search_keyword_candidates(keywords, query=query, destination=destination)[0]


def travel_research_keywords(query: str, destination: str, *, days: int | None = None) -> list[str]:
    """Use trip topics and explicitly requested sights in automatic research."""
    days = days or parse_intent(query).get("days")
    topics = [f"{place} 景点攻略" for place in requested_places(query)[:4]]
    for theme in _SEARCH_THEMES:
        if theme not in {"攻略", "景点"} and theme in query:
            topics.append(f"{theme} 推荐")
    if isinstance(days, int) and 1 <= days <= 30:
        topics.append(f"{days}日游 攻略")
    topics.extend(("必去景点 打卡推荐", "风景 美食推荐"))
    return list(dict.fromkeys(f"{destination} {topic}" for topic in topics))


def search_keyword_candidates(keywords: str, *, query: str = "", destination: str = "") -> list[str]:
    """Split searchable interests without letting request-wide sights replace them."""
    slots = parse_intent(query) if query else {}
    destination = destination or str(slots.get("destination") or "")
    text = ORIGIN_CONTEXT_RE.sub("", keywords.strip())
    origin = str(slots.get("origin") or "").removesuffix("市")
    if origin and origin != destination.removesuffix("市"):
        text = re.sub(rf"(?:从)?{re.escape(origin)}市?(?:出发)?(?:到|去|前往)?", " ", text)
    # Duration-based guides are search intents; calendar dates and party slots
    # are noise. Protect the former before stripping the latter.
    tours: dict[str, str] = {}

    def protect(match: re.Match[str]) -> str:
        token = f"TOURINTENT{chr(65 + len(tours))}"
        tours[token] = match.group()
        return f" {token} "

    text = _SEARCH_TOUR.sub(protect, text)
    text = _SEARCH_NOISE.sub(" ", text)
    place = CITY_RE.search(text)
    target = place.group() if place else destination
    separate_city = bool(target and re.search(rf"(?:^|[\s，。:：]){re.escape(target)}(?:$|[\s，。:：])", text))
    terms: list[str] = []
    excluded = _place_wishes(keywords, negated=True)
    parts = [*requested_places(keywords), *re.split(r"[\s,，。;；、：:＋+与和]+", text)]
    for part in parts:
        part = part.strip("\"'‘’“”")
        part = re.sub(r"^(?:想看看|想去|想看|希望游览|喜欢|看看|搜索|去|看|对)|(?:感兴趣|玩)$", "", part).strip()
        if target and part.startswith(target) and not (separate_city and part != target):
            part = part[len(target):]
        part = part.strip()
        if part in tours:
            terms.append(tours[part])
            continue
        if not part or part == target or part in {"至", "到", "去", "含", "包含", "共", "总"}:
            continue
        meta_part = re.sub(r"规划|行程|路线|游玩", "", part)
        if _SEARCH_CONSTRAINT.search(part) or _SEARCH_META.search(meta_part):
            continue
        if not 2 <= len(part) <= 16 or part in _SEARCH_STOP or part in excluded or any(
            stop in part for stop in _SEARCH_STOP if len(stop) > 1
        ):
            continue
        terms.append(part)
    terms = list(dict.fromkeys(terms))
    if not target:
        return [" ".join(terms)] if terms else [""]
    return [f"{target} {term}" for term in terms] or [target]


def is_retry_request(query: str) -> bool:
    text = ORIGIN_CONTEXT_RE.sub("", query.strip()).strip()
    return bool(re.fullmatch(
        r"(?:请)?(?:重试|再试|重新生成|重新规划|重新执行)(?:一次)?[。.!！]?", text
    ))


def destination_mismatch(query: str, actual: str) -> str | None:
    requested = CITY_RE.search(str(parse_intent(query).get("destination") or ""))
    if requested is None or not actual.strip():
        return None
    expected = requested.group()
    if expected.casefold() in re.sub(r"\s+", "", actual).casefold():
        return None
    return f"目的地不匹配：本次需求是{expected}，返回方案却是{actual}。请按原需求重新规划。"


_WISH_VERB_RE = re.compile(
    r"(?:想去|想看|希望游览|想要游览|改成去|改为去|改去|改逛|改为游览|改成游览|加去|加上|增加|新增|安排|游览|参观|打卡|到访)[：: ]?"
)
# Clause ends at sentence punctuation or at a coordinator that starts new work.
_WISH_CLAUSE_END = re.compile(r"[，。；！？\n]|并(?![列非])|然后|顺便|请|查|列|说明")
_WISH_SCOPE_END = re.compile(r"[，。；！？\n]|但是|不过|改为|改成|但")
_NEGATED_WISH = re.compile(
    r"(?:不要|不必|不想|不希望|不再|避免|取消|放弃|跳过|无需|不用|别|不)"
    r"(?:再|继续|去|给我|帮我|计划|\s)*(?:想去|想看|希望游览|想要游览|安排|游览|参观|打卡|到访)"
)
_REPLACE_WISH_RE = re.compile(
    r"(?:(?:第[一二两三四五六七八九十\d]+天(?:的)?)\s*)?(?:把|将)"
    r"(?:\s*第[一二两三四五六七八九十\d]+天(?:的)?)?\s*(?:[\u4e00-\u9fff]{2,8}的)?"
    r"(?P<old>[\u4e00-\u9fffA-Za-z0-9、与和及]{2,24}?)\s*"
    r"(?:换成|换为|替换为|替换成|改成|改为|调整为)\s*(?P<new>[^，。；！？\n]+)"
    r"|(?<!把)(?<!将)(?:第[一二两三四五六七八九十\d]+天(?:的)?)?(?:[\u4e00-\u9fff]{2,8}的)?"
    r"(?![把将])(?P<old2>[\u4e00-\u9fffA-Za-z0-9]{2,16}?)\s*"
    r"(?:换成|换为|替换为|替换成)\s*(?P<new2>[^，。；！？\n]+)"
)
_CANCEL_PLACE_RE = re.compile(
    r"(?:不去|不要去|不用去|别去|取消|去掉|删掉|删除|移除)(?:游览|参观|安排)?\s*"
    r"(?P<old>[^，。；！？\n]+)"
    r"|(?:(?:第[一二两三四五六七八九十\d]+天(?:的)?)\s*)?(?:把|将)\s*"
    r"(?P<old2>[\u4e00-\u9fffA-Za-z0-9、与和及]{2,24}?)\s*"
    r"(?:去掉|删掉|删除|取消|移除|拿掉)(?:了|吧|呢|啊)?"
)
_NON_PLACE_WORDS = {
    "接驳", "住宿", "餐饮", "门票", "行程", "日程", "交通", "时间", "路线", "景点",
    "地点", "酒店", "宾馆", "民宿", "客栈", "旅馆", "饭店",
    "用餐", "休息", "活动", "攻略", "天气", "来源", "预算", "人数",
    "日期", "城市", "车站", "机场", "安排", "规划", "方案", "细节", "节奏", "住宿建议",
}
# Themes and generic pastimes are wishes about a kind of trip, not one POI.
_THEME_NAME = re.compile(r"(?:文化|历史|风情|氛围|体验|生活|园林|风光|景色)$|逛|游玩")
_DAILY_SIGHT_NUMBER = r"(?:\d{1,2}|[零〇一二两三四五六七八九十]{1,3})"
_DAILY_SIGHT_COUNT = re.compile(
    r"(?:每天|每日)\s*"
    r"(?:(?P<before>至少|最少|不少于|最多|至多|不超过|不多于)\s*)?"
    r"(?P<only>只|仅)?\s*"
    r"(?P<verb>安排|游览|参观)?\s*"
    r"(?:(?P<after>至少|最少|不少于|最多|至多|不超过|不多于)\s*)?"
    rf"(?P<first>{_DAILY_SIGHT_NUMBER})"
    rf"(?:\s*(?:至|到|[-—~～])\s*(?P<second>{_DAILY_SIGHT_NUMBER}))?"
    r"\s*(?:个|处)?\s*景点"
)
_DAILY_SIGHT_COUNT_NEGATION = re.compile(
    r"(?:不要|不必|不想|不要求|不应(?:该)?|不需要|无须|无需|不用|没必要|别|避免|取消|不再|不是)\s*$"
)
_DAILY_SIGHT_CAP_QUALIFIERS = {"最多", "至多", "不超过", "不多于"}
_CHINESE_COUNT_DIGITS = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3,
    "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}


def _parse_sight_count(value: str) -> int | None:
    if value.isdigit():
        return int(value)
    if value in _CHINESE_COUNT_DIGITS:
        return _CHINESE_COUNT_DIGITS[value]
    if value.count("十") != 1:
        return None
    tens_text, _, ones_text = value.partition("十")
    tens = _CHINESE_COUNT_DIGITS.get(tens_text, 1) if tens_text else 1
    ones = _CHINESE_COUNT_DIGITS.get(ones_text, 0) if ones_text else 0
    if tens_text and tens == 0:
        return None
    return tens * 10 + ones


_SKIP_WISH_NAMES = frozenset({
    "美食", "人文", "自然", "博物馆", "古镇", "夜景", "日落", "海边", "沙滩",
    "午休", "午间休息", "返程", "回程", "往返", "单程", "爬山",
})


def _valid_wish_place_name(name: str) -> bool:
    if not 2 <= len(name) <= 16:
        return False
    if name in _NON_PLACE_WORDS or _SEARCH_META.search(name) or _THEME_NAME.search(name):
        return False
    # 「安排必要接驳」里的「必要接驳」含非地点词，必须按子串排除；
    # 只做全等比较会漏掉这类带修饰语的组合，进而误报"用户明确想去必要接驳"，
    # 把那句话变成一条必须安排的景点要求，最终把整轮逼进 loop。
    if any(word in name for word in _NON_PLACE_WORDS):
        return False
    return name not in _SKIP_WISH_NAMES


def _clean_replaced_old_text(raw: str) -> str:
    text = re.sub(r"^(?:第[一二两三四五六七八九十\d]+天(?:的)?)", "", raw.strip()).strip()
    text = re.sub(r"^[把将]\s*", "", text).strip()
    city_prefix = re.match(rf"^(?:{CITY_RE.pattern})的", text)
    if city_prefix:
        text = text[city_prefix.end():].strip()
    return text.rstrip("了").strip()


def _place_wishes(query: str, *, negated: bool) -> list[str]:
    """Explicit sights the user named, ignoring themes and either/or wishes.

    Covers "想去 X", imperative lists ("安排拙政园和平江路"), and multi-turn
    replacement/cancellation directives ("把平江路换成留园", "不去河坊街了").
    """
    from agent.maps.places import activity_places

    # ``reconcile_multiturn_request`` writes named sights under this label;
    # treat its value as an explicit wish instead of parsing "游览" as a verb
    # followed by the non-place label "偏好".
    query = re.sub(r"游览偏好[：:]\s*", "想去", strip_chat_mentions(query))
    requested: list[str] = []

    def add_names(raw_clause: str, *, allow_digits: bool = False) -> None:
        if not raw_clause or (not allow_digits and re.search(r"或者|还是|或|不|先|再|每天|[\d]|看看|为主|感兴趣", raw_clause)):
            return
        if allow_digits and re.search(r"或者|还是|或|[\d]", raw_clause):
            return
        for name in activity_places(raw_clause):
            name = name.strip()
            if _valid_wish_place_name(name) and name not in requested:
                requested.append(name)

    for match in _WISH_VERB_RE.finditer(query):
        scope = _WISH_SCOPE_END.split(query[:match.end()])[-1]
        if bool(_NEGATED_WISH.search(scope)) != negated:
            continue
        clause = _WISH_CLAUSE_END.split(query[match.end():], maxsplit=1)[0].strip()
        add_names(clause)

    for match in _REPLACE_WISH_RE.finditer(query):
        old_raw = _clean_replaced_old_text(match.group("old") or match.group("old2") or "")
        new_raw = (match.group("new") or match.group("new2") or "").strip()
        if not old_raw or not new_raw:
            continue
        # Only treat replacements as place edits when either side names valid place(s) and neither is numeric slot edit.
        old_candidates = [n.strip() for n in activity_places(old_raw) if _valid_wish_place_name(n.strip())]
        new_candidates = (
            [n.strip() for n in activity_places(new_raw) if _valid_wish_place_name(n.strip())]
            if not re.search(r"或者|还是|或|[\d]", new_raw)
            else []
        )
        if not old_candidates or not new_candidates:
            continue
        for name in old_candidates if negated else new_candidates:
            if name not in requested:
                requested.append(name)

    if negated:
        for match in _CANCEL_PLACE_RE.finditer(query):
            old_clause = _clean_replaced_old_text(match.group("old") or match.group("old2") or "")
            if not old_clause or re.search(r"或者|还是|或|[\d]", old_clause):
                continue
            for name in activity_places(old_clause):
                name = name.strip()
                if _valid_wish_place_name(name) and name not in requested:
                    requested.append(name)
    return requested


def excluded_requested_places(query: str) -> list[str]:
    """Places explicitly cancelled or replaced out, unless re-added in the latest turn."""
    from agent.maps.places import place_name_matches

    negated = _place_wishes(query, negated=True)
    if not negated:
        return []
    tail = query.rsplit("\n本次补充：", 1)[-1] if "\n本次补充：" in query else query
    tail_positive = _place_wishes(tail, negated=False)
    tail_negated = _place_wishes(tail, negated=True)
    result: list[str] = []
    for name in negated:
        still_negated_in_tail = any(place_name_matches(name, item) or place_name_matches(item, name) for item in tail_negated)
        readded_in_tail = any(place_name_matches(name, item) or place_name_matches(item, name) for item in tail_positive)
        if readded_in_tail and not still_negated_in_tail:
            continue
        if name not in result:
            result.append(name)
    return result


_DAY_TARGET_RE = re.compile(r"第([一二两三四五六七\d]+)天")
_DAY_SCOPE_RESET_RE = re.compile(r"预算|人数|去程|返程|回程|整体|每天")


def day_targeted_place_requests(query: str) -> dict[int, list[str]]:
    """Extract 0-based ``{day_index: [place, ...]}`` explicit day-targeted place requests."""
    from agent.maps.places import normalize_place, place_name_matches

    text = str(query or "")
    if not text.strip():
        return {}
    excluded = excluded_requested_places(text)
    route_stop_keys = {
        normalize_place(str(stop["name"])).removesuffix("市")
        for stop in (parse_intent(text).get("route_stops") or [])
        if isinstance(stop, dict) and stop.get("name")
    }
    by_day: dict[int, list[str]] = {}
    for sentence in re.split(r"[。；;！？\n]+", text):
        if not sentence.strip():
            continue
        active_day_idx: int | None = None
        for clause in re.split(r"[，,]+", sentence):
            part = clause.strip()
            if not part:
                continue
            day_matches = list(_DAY_TARGET_RE.finditer(part))
            if day_matches:
                day_num = _num(day_matches[-1].group(1))
                active_day_idx = (day_num - 1) if (day_num and day_num >= 1) else None
            elif _DAY_SCOPE_RESET_RE.search(part):
                active_day_idx = None
                continue
            if active_day_idx is None:
                continue
            for name in _place_wishes(part, negated=False):
                if _normalize_domestic_city(name) is not None:
                    continue
                if normalize_place(name).removesuffix("市") in route_stop_keys:
                    continue
                if any(
                    place_name_matches(name, cancelled) or place_name_matches(cancelled, name)
                    for cancelled in excluded
                ):
                    continue
                # Latest day directive wins if the same sight was moved between turns/clauses.
                for prev_day, prev_names in list(by_day.items()):
                    if prev_day == active_day_idx:
                        continue
                    by_day[prev_day] = [
                        existing for existing in prev_names
                        if not (place_name_matches(existing, name) or place_name_matches(name, existing))
                    ]
                    if not by_day[prev_day]:
                        del by_day[prev_day]
                day_list = by_day.setdefault(active_day_idx, [])
                if not any(
                    place_name_matches(existing, name) or place_name_matches(name, existing)
                    for existing in day_list
                ):
                    day_list.append(name)
    return by_day


def requested_places(query: str) -> list[str]:
    from agent.maps.places import normalize_place, place_name_matches

    excluded = excluded_requested_places(query)
    route_stop_keys = {
        normalize_place(str(stop["name"])).removesuffix("市")
        for stop in (parse_intent(query).get("route_stops") or [])
        if isinstance(stop, dict) and stop.get("name")
    }
    return [
        name for name in _place_wishes(query, negated=False)
        if normalize_place(name).removesuffix("市") not in route_stop_keys
        and not any(place_name_matches(name, cancelled) or place_name_matches(cancelled, name) for cancelled in excluded)
    ]


def requested_place_checklist(query: str, previous_query: str = "") -> str:
    """Pre-submit checklist so a named sight is never silently dropped.

    ``previous_query`` is only supplied when the new turn refers back to an
    earlier one ("按前面说的安排"), where the sights live in the old message.
    """
    from agent.maps.places import place_name_matches

    places = requested_places(query)
    excluded = _place_wishes(query, negated=True)
    for name in requested_places(previous_query) if previous_query else []:
        if name not in places and not any(place_name_matches(name, cancelled) for cancelled in excluded):
            places.append(name)
    bounds = daily_sight_count_bounds(query, explicit_maximum=True)
    count_requirement = ""
    if bounds and bounds[1] is not None:
        minimum, maximum = bounds
        if minimum is None:
            count = f"最多安排{maximum}"
        elif minimum == maximum:
            count = f"只安排{maximum}"
        else:
            count = f"只安排{minimum}至{maximum}"
        count_requirement = f"每天{count}个实际景点，餐休、接驳及待定活动不计入。"
    if not places:
        return f"【提交前需求清单】{count_requirement}" if count_requirement else ""
    listed = "、".join(places)
    return (
        f"【提交前需求清单】用户明确点名的景点：{listed}。\n"
        "每个景点都必须作为独立活动出现在日程里，活动标题必须包含景点名本身。\n"
        f"若安排的是该景点内部的小景点，标题要用“{places[0]}·小景点名”这种写法带上大景点名；"
        "只写小景点名不算安排了该景点。\n"
        "道路、入口、山门、酒店、广场、商场，以及“远眺”“外观”“路过”“换乘”的描述都不算安排。\n"
        "如果确实无法安排其中某一项，必须在 unconfirmed 明确写出“未安排：景点名（原因）”，"
        "并在 answer 里告知用户，禁止静默省略或改用附近地点代替。"
        + (f"\n{count_requirement}" if count_requirement else "")
    )


def missing_requested_places(query: str, itinerary: dict[str, Any]) -> list[str]:
    """Check concise explicit wish lists without turning themes into mandatory POIs.

    只认「解析出的地点」：标题字面提到但没解析成地点的（如「西湖晨景（苏堤段）」），
    仍然算这一项没有独立安排。这是既有不变量——点名地点要有自己的活动与地图点，
    否则「路过/远眺/某一段」都能冒充游览。
    """
    from agent.maps.places import activity_places, normalize_place, place_name_matches

    requested = requested_places(query)

    names: list[tuple[str, str]] = []
    for day in itinerary.get("days") or []:
        for item in day.get("items") or []:
            title = str(item.get("title") or "")
            kind = str(item.get("kind") or "activity")
            parsed = activity_places(title, kind)
            names.extend((name, title) for name in parsed)
            if (
                kind.strip().casefold() == "meal"
                and title.strip()
                and not re.search(
                    r"自选|就近|附近|周边|早餐|午餐|晚餐|早饭|午饭|晚饭|用餐|吃饭",
                    title,
                )
            ):
                names.append((title.strip(), title.strip()))
    destination = normalize_place(
        str((itinerary.get("request_summary") or {}).get("destination") or "")
    ).removesuffix("市")
    stay_city_keys = {destination} if destination else set()
    slots = parse_intent(query)
    for seg in slots.get("city_segments") or []:
        if seg.get("city"):
            stay_city_keys.add(normalize_place(str(seg["city"])).removesuffix("市"))
    for stop in slots.get("route_stops") or []:
        if isinstance(stop, dict) and stop.get("name"):
            stay_city_keys.add(normalize_place(str(stop["name"])).removesuffix("市"))
    return [
        name for name in requested
        if normalize_place(name).removesuffix("市") not in stay_city_keys
        and not any(
            place_name_matches(name, actual) and place_name_matches(name, title)
            for actual, title in names
        )
    ]


def daily_sight_count_bounds(
    query: str, *, explicit_maximum: bool = False,
) -> tuple[int | None, int | None] | None:
    """Return explicit per-day sight-count bounds from the latest clause in user's query."""
    query = str(query or "")
    last_bounds: tuple[int | None, int | None] | None = None
    for match in _DAILY_SIGHT_COUNT.finditer(query):
        if _DAILY_SIGHT_COUNT_NEGATION.search(query[:match.start()].rstrip()):
            continue
        qualifier = match.group("after") or match.group("before")
        if explicit_maximum and not (match.group("only") or qualifier in _DAILY_SIGHT_CAP_QUALIFIERS):
            continue
        lower = _parse_sight_count(match.group("first"))
        upper_text = match.group("second")
        upper = _parse_sight_count(upper_text) if upper_text is not None else None
        if lower is None or upper_text is not None and upper is None:
            continue
        if upper is not None:
            if lower <= upper:
                last_bounds = (lower, upper)
            continue

        if qualifier in {"至少", "最少", "不少于"}:
            if explicit_maximum:
                continue
            last_bounds = (lower, None)
        elif qualifier in _DAILY_SIGHT_CAP_QUALIFIERS:
            last_bounds = (None, lower)
        else:
            last_bounds = (lower, lower)
    return last_bounds
