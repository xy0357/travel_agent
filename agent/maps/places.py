"""Resolve named places from evidence without relying on display-title equality."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from typing import Any

from agent.maps.overseas import overseas_distance_km, resolve_overseas_center
from agent.planning.intent import (
    _DOMESTIC_CITIES,
    _EXTRA_DOMESTIC_CITIES,
    _NON_MAINLAND_CITIES,
    CITY_RE,
    itinerary_cities,
)
from agent.planning.messages import is_user_request
from agent.schemas import Geo, Itinerary, MapPlace, PlaceCoverage, Source

_PREFIX = re.compile(r"^(?:前往|抵达|登上|登临|登高|登|游览|参观|探访|漫步|打卡|体验|欣赏|逛逛|逛|游玩)+")
_NON_PLACE = re.compile(
    r"早餐|午餐|晚餐|早饭|午饭|晚饭|用餐|午休|午憩|休息|自由活动|返程准备|返程列车|返程途中"
    r"|候车|乘车|前往车站|结束行程|办理入住|退房|寄存行李|交通在途"
)
_DAYPART = r"(?:清晨|早晨|早上|上午|中午|午后|下午|傍晚|晚上|夜间)"
_VISIT_ACTION = r"(?:游览|参观|游玩|打卡|探访)"
_DAYPART_LABEL = re.compile(rf"^{_DAYPART}(?:\s*(?:时段|{_VISIT_ACTION}))?$")
_DAYPART_VISIT = re.compile(rf"^{_DAYPART}\s*{_VISIT_ACTION}\s*(.+)$")
_STATION_TRANSFER = re.compile(
    r"^(?:(?:前往|赶往|抵达|到达|前去|返回)\s*[\u4e00-\u9fff]{2,16}站\s*(?:接驳|候车|乘车)?"
    r"|[\u4e00-\u9fff]{2,16}站\s*接驳)$"
)
_RETURN_TO_LODGING = re.compile(
    r"^(?:随后|然后)?(?:返回|回到|回|前往)(?P<name>[^()（）]{0,24}?(?:酒店|宾馆|民宿|客栈|旅馆|饭店|住处|住宿地))$"
)
_GENERIC_LODGING_NAME = re.compile(
    r"^(?:原来的?|已订的?|附近的?|周边的?|下榻的?|预订的?|入住的?|所住的?|市区)?"
    r"(?:酒店|宾馆|民宿|客栈|旅馆|饭店|住处|住宿地)$"
)
_NON_PLACE_ACTIVITY_ONLY = re.compile(
    r"^(?:不爬山|不登山|仅登顶观景台)(?:[（(].*[）)])?$"
)
_TIME_PLACEHOLDER = re.compile(r"^(?:返程前)?自由时间$")
_GENERIC_ACTIVITY_ONLY = re.compile(
    r"^(?:表演|演出|观演|购物|逛街|购买纪念品|出发准备|进站|入住|(?:体验)?采耳|喝盖碗茶|看熊猫)(?:[（(].*[）)])?$"
)
_GENERIC_TRANSFER_ACTIVITY = re.compile(
    r"^[^()（）]+(?:至|到|→)[^()（）]+接驳(?:[（(].*[）)])?$"
)
_GENERIC_REST_ACTIVITY = re.compile(
    r"(?:边|附近|周边)(?:的)?(?:茶歇|歇脚|休憩)(?:[（(].*[）)])?$"
)
_GENERIC_AREA_ACTIVITY = re.compile(r"(?:周边|附近)景点(?:游览)?$")
_UNSPECIFIED_AREA_VISIT = re.compile(r"(?:周边|附近)(?:的)?补充(?:游览|参观|活动)?(?:[（(](?:待定|待确认)[）)])?$")
_ACTIVITY_ANNOTATION = re.compile(
    r"^(?:不爬山|不登山|仅登顶观景台|登高|登塔|登楼|登顶|外观|观景|喷泉|观喷泉|看喷泉|赏喷泉|拍照|夜景|骑行|步行|漫步|表演|演出|观演|购物|逛街|购买纪念品)$",
    re.IGNORECASE,
)
_DIRECTIONAL_SUBPLACE = re.compile(
    r"^[东南西北中]?(?:广场|门|入口|出口|山门|停车场|牌坊)$"
)
_COMBINED_ACTIVITY_SUFFIX = re.compile(
    r"(?:骑行|步行|慢跑|散步)(?:/|与|及|和|、|，|,|\+)(?:骑行|步行|慢跑|散步)+$",
    re.IGNORECASE,
)
_AMBIGUOUS_ACTIVITY_GROUP = re.compile(r"三件套")
_ACTIVITY_TITLE_SUFFIX = re.compile(
    r"(?:及)?(?:美食体验|核心景点|环湖骑行|环湖|晨间游览|晨游|晨景|夜景漫步|湖畔漫步|轻松漫步|夜景|闲逛|休闲|轻游|茶歇|骑行|步行|参观|漫步|登高|祈福|游览|观光|游玩|初探|慢游|深度游|半日游|一日游|夜游|日落|一带|附近|周边|周围|深度|之旅|远眺|吸氧|打卡|citywalk)+$",
    re.IGNORECASE,
)
_TRANSPORT_EXPERIENCE_SUFFIX = re.compile(r"(?:环湖观光车|观光车|游船)$")
_GENERIC_PLACE_DESCRIPTION = re.compile(r"核心景点$")
_VENUE_BRANCH = re.compile(r"^[^()（）\s]{1,16}馆(?:区)?$")
_CHENGDU_PANDA_BASE = "成都大熊猫繁育研究基地"
_ALIASES = {
    "大雁塔文化休闲景区-玄奘雕像": ("玄奘像", "玄奘雕像"),
    "西安城墙永宁门城楼": ("永宁门", "西安城墙永宁门"),
    "秦始皇兵马俑博物馆": ("兵马俑", "秦始皇帝陵博物院", "秦始皇兵马俑", "秦始皇帝陵", "兵马俑博物馆"),
    "天山天池风景名胜区": ("天山天池", "天池", "天池湖"),
    "乌鲁木齐人民公园": ("市区人民公园",),
    "西安城墙永宁门": ("西安城墙", "永宁门"),
    _CHENGDU_PANDA_BASE: ("熊猫基地", "大熊猫基地", "熊猫繁育研究基地", "成都熊猫基地", "成都大熊猫基地"),
    "成都人民公园": ("人民公园",),
    "上天竺法喜讲寺": ("法喜寺",),
    "西园戒幢律寺": ("西园寺",),
    "成都杜甫草堂博物馆": ("杜甫草堂",),
    "苏州博物馆(本馆)": ("苏州博物馆", "苏州博物馆本馆", "苏州博物馆（本馆）", "苏博", "苏博本馆"),
    "宽窄巷子": ("宽窄巷子·宽厂", "宽窄巷子景区", "宽窄巷子历史文化区"),
    "锦里古街": ("锦里",),
    "太平山顶": ("太平山", "太平山狮子亭", "山顶", "山顶广场", "山顶凌霄阁", "维多利亚峰", "victoria peak", "the peak"),
    "维多利亚港": ("维港", "victoria harbour"),
    "大三巴牌坊": ("大三巴", "圣保禄大教堂遗址"),
    "杭州西湖风景名胜区-郭庄": ("郭庄", "郭庄园林"),
    "杭州西湖风景名胜区-敕建净慈禅寺": ("净慈寺",),
    "杭州西湖风景名胜区-断桥残雪": ("西湖断桥残雪", "断桥", "断桥残雪"),
    "杭州西湖风景名胜区-三潭印月": ("西湖三潭印月",),
    "雷峰塔景区雷峰塔": ("雷峰塔",),
    "东方明珠广播电视塔": ("东方明珠", "东方明珠塔"),
    "沈氏园": ("沈园",),
}
_PLACE_QUERY_ALIASES = {
    "三潭印月岛": "三潭印月",
    "平江路历史文化街区": "平江路",
    "雷峰塔登临": "雷峰塔景区雷峰塔",
}
_NON_PLACE_TYPES = ("物流速递", "快递", "消防机关", "公安机关", "派出所")
_STRICT_LANDMARK_NAMES = {
    ("上海", "东方明珠"): "东方明珠广播电视塔",
    ("成都", "熊猫基地"): _CHENGDU_PANDA_BASE,
    ("成都", "武侯祠"): "成都武侯祠博物馆",
}
_LANDMARK_DISTRICTS = {("成都", "成都人民公园"): "青羊区"}
_GEOCODE_REJECTION_REASONS = (
    "invalid_call", "tool_error", "invalid_query", "city_only", "malformed_data",
    "no_candidate", "ambiguous", "name_rule", "type", "city", "level", "station", "coordinate",
    "missing_result",
)


def _strict_landmark_names(city: str, name: str) -> tuple[str, str] | None:
    city_key = city.strip().removesuffix("市")
    for (known_city, short_name), official_name in _STRICT_LANDMARK_NAMES.items():
        aliases = (short_name, official_name, *_ALIASES.get(official_name, ()))
        if city_key == known_city and name in aliases:
            return short_name, official_name
    return None


def _normalize_place_query(value: str) -> str:
    cleaned = re.sub(r"(?:喝盖碗茶|看熊猫)$", "", value.strip()).strip()
    cleaned = _ACTIVITY_TITLE_SUFFIX.sub("", cleaned).strip()
    return _PLACE_QUERY_ALIASES.get(cleaned, cleaned)


_TRAD_TO_SIMP = str.maketrans({
    "龍": "龙", "灣": "湾", "頂": "顶", "廣": "广", "場": "场", "銅": "铜",
    "鑼": "锣", "閣": "阁", "時": "时", "門": "门", "島": "岛", "區": "区",
    "館": "馆", "廟": "庙", "園": "园", "臺": "台", "車": "车", "鐵": "铁",
    "維": "维", "碼": "码", "頭": "头", "橋": "桥", "樓": "楼", "觀": "观",
    "濱": "滨", "覽": "览", "華": "华", "東": "东", "國": "国", "會": "会",
    "藝": "艺", "術": "术", "歷": "历", "開": "开", "學": "学", "書": "书",
    "媽": "妈", "漁": "渔", "聖": "圣", "蘭": "兰", "彌": "弥", "鐘": "钟",
    "環": "环", "嶼": "屿", "寶": "宝", "蓮": "莲", "禪": "禅", "線": "线",
    "纜": "缆", "總": "总", "號": "号", "萬": "万", "達": "达", "麗": "丽",
    "樂": "乐", "陽": "阳", "陰": "阴", "風": "风", "雲": "云", "飛": "飞",
    "馬": "马", "鳥": "鸟", "魚": "鱼", "長": "长", "雙": "双", "邊": "边",
    "進": "进", "過": "过", "遠": "远", "還": "还", "這": "这", "處": "处",
    "實": "实", "際": "际", "體": "体", "設": "设", "計": "计", "記": "记",
    "紀": "纪", "經": "经", "緯": "纬", "網": "网", "綠": "绿", "紅": "红",
    "藍": "蓝", "黃": "黄", "點": "点", "齊": "齐", "齒": "齿", "龜": "龟",
    "亞": "亚", "廳": "厅", "匯": "汇", "豐": "丰", "聯": "联", "機": "机",
    "醫": "医", "廈": "厦", "壇": "坛", "祿": "禄", "韻": "韵", "駁": "驳",
    "淨": "净", "啟": "启", "啓": "启", "爐": "炉", "峯": "峰", "徑": "径",
    "棧": "栈", "羅": "罗", "宮": "宫", "寬": "宽", "貓": "猫", "與": "与",
    "為": "为", "無": "无", "對": "对", "專": "专", "業": "业",
    "獅": "狮", "嶺": "岭", "邨": "村", "圍": "围", "廠": "厂", "戲": "戏",
    "麵": "面", "鴨": "鸭", "雞": "鸡",
})

CROSS_PREFECTURE_SCENIC_CITIES: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {
    ("乌鲁木齐", "天山天池"): ("昌吉回族自治州", ("昌吉", "阜康")),
    ("成都", "三星堆"): ("德阳", ("德阳", "广汉")),
    ("成都", "三星堆博物馆"): ("德阳", ("德阳", "广汉")),
    ("成都", "乐山大佛"): ("乐山", ("乐山",)),
    ("成都", "峨眉山"): ("乐山", ("乐山", "峨眉山")),
    ("杭州", "乌镇"): ("嘉兴", ("嘉兴", "桐乡")),
    ("杭州", "西塘"): ("嘉兴", ("嘉兴", "嘉善")),
}


def cross_prefecture_search_city(city: str, query: str) -> str:
    """Resolve nearby prefecture city for iconic regional sights outside municipal bounds."""
    city_key = str(city or "").strip().removesuffix("市")
    norm_q = normalize_place(str(query or ""))
    if not city_key or not norm_q:
        return city
    for (base_city, sight_name), (target_city, _tokens) in CROSS_PREFECTURE_SCENIC_CITIES.items():
        if city_key == base_city and normalize_place(sight_name) in norm_q:
            return target_city
    return city


def _allows_cross_prefecture_address(city_key: str, query: str, address: str) -> bool:
    norm_q = normalize_place(query)
    for (base_city, sight_name), (target_city, tokens) in CROSS_PREFECTURE_SCENIC_CITIES.items():
        if (
            city_key == base_city
            and normalize_place(sight_name) in norm_q
            and (target_city.removesuffix("市") in address or any(tok in address for tok in tokens))
        ):
            return True
    return False


def normalize_place(value: str) -> str:
    return re.sub(r"[\W_]+", "", value).translate(_TRAD_TO_SIMP).casefold()


def _unrequested_road_entrance(name: str, kind: str, query: str, city: str = "") -> bool:
    road = r"(?:高速|高架|快速路|公路|隧道).{0,12}(?:出入口|入口|出口)"
    is_entrance = bool(
        re.search(road, name)
        or "交通地名" in kind and re.search(road, kind)
    )
    if not is_entrance:
        return False
    name_key = normalize_place(name)
    query_key = normalize_place(query)
    city_key = normalize_place(city).removesuffix("市")
    return bool(name_key and query_key not in {
        name_key, city_key + name_key, city_key + "市" + name_key,
    })


_SAR_CITY_KEYS = frozenset({"香港", "澳门"})
_SAR_ADDRESS_TOKENS = {
    "香港": ("香港", "hong kong"),
    "澳门": ("澳门", "澳門", "macau", "macao"),
}
_SAR_TRANSIT_STOP_SUFFIX = re.compile(r"(?:[（(](?:地铁站|公交站|轻铁站|巴士站|码头)[）)])$")


def _sar_colocated_station_match(
    city_key: str, target_name: str, candidate: dict[str, Any]
) -> bool:
    """Allow co-located SAR MTR/bus stops when AMap omits a separate landmark POI."""
    if city_key not in _SAR_CITY_KEYS:
        return False
    address = str(candidate.get("formatted_address") or "").strip()
    if not address.startswith(f"{city_key}特别行政区"):
        return False
    raw_name = str(candidate.get("name") or "").strip()
    norm_target = normalize_place(target_name)
    if not norm_target:
        return False
    accepted_targets = {
        norm_target,
        normalize_place(f"{city_key}{target_name}"),
        norm_target.removeprefix(city_key),
    } - {""}
    if raw_name:
        base = _SAR_TRANSIT_STOP_SUFFIX.sub("", raw_name).strip()
        return normalize_place(base) in accepted_targets
    stripped_addr = _SAR_TRANSIT_STOP_SUFFIX.sub("", address).strip()
    if stripped_addr == address:
        return False
    local_part = re.sub(
        rf"^{re.escape(city_key)}特别行政区(?:[^区县]{{1,6}}[区县])?",
        "",
        stripped_addr,
    )
    return normalize_place(local_part) in accepted_targets


def intercity_city_key(value: str) -> str:
    from agent.itinerary.evidence import _rail_station_city, _rail_station_key

    station_key = _rail_station_key(value)
    city = CITY_RE.search(station_key)
    if city:
        return normalize_place(city.group())
    mapped = _rail_station_city(station_key)
    return normalize_place(mapped if mapped else station_key)


_ADMIN_PREFIX = re.compile(r"^.+?(?:省|自治区|特别行政区)|^.+?市")
_ADMIN_SUFFIX = (
    "风景名胜区",
    "历史文化街区",
    "历史街区",
    "风景区",
    "步行街",
    "景区",
    "公园",
    "古街",
    "老街",
    "古镇",
)
# A text right after the requested name that identifies a road, gate, stop or
# district instead of the place itself: "孤山路入口" is not "孤山".
_SUBPLACE_AFTER = re.compile(
    r"^(?:馆区|分馆|路|街|大道|大街|巷|弄|桥|口|站|场|停车场|入口|出口|山门|大门|正门|侧门|"
    r"售票|地铁|公交|码头|御碑亭|隧道|路口|附近|周边|沿线|服务区|高速|区|县|镇)"
)
# A different facility that merely carries the name: "孤山酒店" and
# "西湖文化广场" are not the sight itself.
_FACILITY = re.compile(
    r"酒店|宾馆|民宿|客栈|饭店|餐厅|酒家|商场|商城|购物中心|广场|大厦|写字楼|公寓|"
    r"小区|花园|停车场|加油站|售票|入口|出口|山门|大门|正门|侧门|地铁|公交|车站|"
    r"码头|机场|服务区|路口|街道|社区|医院|学校|大学|银行|派出所|消防|收费站"
)
# A wish that the plan explicitly refuses must never count as scheduled.
_NEGATED_HEAD = re.compile(r"不|别|无需|不用|避免|放弃|取消|跳过|绕过|非|除外|远眺|外观|路过|途经")
_NEGATED_TAIL = re.compile(
    r"^(?:本次|此次|这次|今天|暂时|暂)?(?:不去|不游览|不参观|不安排|不进入|取消|跳过|仅外观|仅远眺|仅路过|只外观|只远眺|只路过)"
)
_ALIAS_TO_CANONICAL = {
    alias: canonical for canonical, aliases in _ALIASES.items() for alias in aliases
}


def _name_variants(value: str) -> list[str]:
    canonical = _ALIAS_TO_CANONICAL.get(value.strip())
    variants = [value]
    if canonical:
        variants += [canonical, *_ALIASES.get(canonical, ())]
    variants += list(_ALIASES.get(value.strip(), ()))
    return list(dict.fromkeys(variants))


_ALL_BARE_CITIES = _DOMESTIC_CITIES | _EXTRA_DOMESTIC_CITIES | _NON_MAINLAND_CITIES


def _is_bare_city_name(name: str) -> bool:
    cleaned = name.strip()
    if not cleaned:
        return False
    if CITY_RE.fullmatch(cleaned):
        return True
    base = cleaned.removesuffix("市")
    return len(base) >= 2 and base in _ALL_BARE_CITIES


def _bare_place(value: str) -> str:
    for suffix in _ADMIN_SUFFIX:
        if value.endswith(suffix):
            return value[: -len(suffix)]
    return value


def _name_covers(actual: str, requested: str) -> bool:
    """True when an official place name may legitimately stand for the wish.

    Containment alone is not enough: a road, an entrance, a hotel or a plaza
    that merely carries the name does not schedule the sight, and a negated
    mention ("不去孤山") is the opposite of scheduling it.
    """
    normalized = normalize_place(actual)
    name = _ADMIN_PREFIX.sub("", normalized) or normalized
    wish = normalize_place(requested)
    if not name or not wish:
        return False
    start = name.find(wish)
    while start >= 0:
        tail = name[start + len(wish):]
        if (
            not _SUBPLACE_AFTER.match(tail)
            and not _FACILITY.search(tail)
            and not _NEGATED_TAIL.match(tail)
        ):
            head = name[:start]
            directional_facility = re.match(r"(?:方向|行驶方向|驶向)", tail) and _FACILITY.search(head)
            if not _NEGATED_HEAD.search(head) and not directional_facility:
                return True
        start = name.find(wish, start + 1)
    return False


def place_alias_matches(requested: str, actual: str) -> bool:
    """Narrow alias match: official name equals or ends with the wish.

    Used where a looser containment rule would accept a different place
    ("西湖文化广场" is not "西湖"), so roads, plazas and sub-areas stay out.
    """
    for want in _name_variants(requested):
        wish = normalize_place(want)
        if not wish:
            continue
        for have in _name_variants(actual):
            normalized = normalize_place(have)
            name = _ADMIN_PREFIX.sub("", normalized) or normalized
            if name == wish or name.endswith(wish):
                return True
    return False


def _official_parent_matches(requested: str, actual: str, city: str) -> bool:
    """Match a requested parent attraction to its uniquely named official POI."""
    candidate = normalize_place(actual)
    city_key = normalize_place(city)
    if city_key and candidate.startswith(city_key):
        candidate = candidate[len(city_key) :]
    candidate = _ADMIN_PREFIX.sub("", candidate) or candidate
    for suffix in _ADMIN_SUFFIX:
        normalized_suffix = normalize_place(suffix)
        if candidate.endswith(normalized_suffix):
            candidate = candidate[: -len(normalized_suffix)]
            break
    return bool(candidate and candidate == normalize_place(requested))


def place_name_matches(requested: str, actual: str) -> bool:
    """Match a user's short wish to an official name, both through aliases.

    Official full names satisfy an abbreviation ("成都大熊猫繁育研究基地"
    answers "熊猫基地"), while roads and entrances never do ("孤山路入口"
    does not answer "孤山").
    """
    for want in _name_variants(requested):
        for have in _name_variants(actual):
            if _name_covers(have, want) or _name_covers(_bare_place(have), want):
                return True
            if _name_covers(have, _bare_place(want)):
                return True
    return False


def _is_named_subplace(requested: str, actual: str) -> bool:
    normalized_actual = normalize_place(actual)
    for name in _name_variants(requested):
        normalized_name = normalize_place(name)
        if not normalized_name:
            continue
        start = normalized_actual.find(normalized_name)
        if start < 0:
            continue
        suffix = normalized_actual[start + len(normalized_name) :]
        if _SUBPLACE_AFTER.match(suffix) or _FACILITY.search(suffix):
            return True
    return False


def included_activity_title_parts(title: str) -> tuple[str, str] | None:
    """Preserve explicitly included places without treating travel notes as POIs."""
    match = re.fullmatch(
        r"\s*(.+?)[（(]\s*(?:包括|包含|含)\s*([^()（）]+)[）)]\s*", title
    )
    if match is None:
        return None
    included = match[2].strip()
    if re.search(
        r"\d|分钟|小时|门票|费用|预算|预约|雨具|防晒|带伞|注意|建议|准备|"
        r"休息|早餐|午餐|晚餐|同行|不爬山|不登山|附近|周边|路过|途经|远眺|外观|不去|不进入",
        included,
    ) or _ACTIVITY_ANNOTATION.fullmatch(included):
        return None
    return match[1].strip(), included


_ACTIVITY_TAIL = re.compile(
    r"(?:慢行|漫步|步行|骑行|游览|参观|游玩|体验|打卡|观景|登塔|外观)$"
)
_DIRECTIONAL_STRIP = re.compile(r"(?:东南|西南|东北|西北|东|南|西|北)(?:线|侧|岸|段|门)?$")
_ROAD_LIKE = re.compile(r"(?:路|街|巷|弄|大道|大街|步行街)$")
_VIEWPOINT_VERB = re.compile(r"^(.*?)(?:俯瞰|远眺|眺望|遥望|拍摄|欣赏|观看)(.+)$")


def _strip_viewpoint_verb(name: str) -> str:
    """把「雷峰塔俯瞰西湖」还原成主体地点「雷峰塔」。

    整串既不是 POI 也不是地名，直接拿去地理编码必然落空，还会连带挂住
    经过它的接驳路段。有主语时取主语，只有宾语时取宾语。
    """
    match = _VIEWPOINT_VERB.match(name)
    if match is None:
        return name
    subject = match.group(1).strip()
    target = match.group(2).strip()
    if len(subject) >= 2:
        return subject
    if len(target) >= 2:
        return target
    return name


def _strip_direction_name(name: str) -> str:
    """把「西湖西线」「西湖北岸」这类方位后缀还原成主体地点。"""
    base = _DIRECTIONAL_STRIP.sub("", name).strip()
    return base if len(base) >= 2 else name


def _prefix_places(title: str, kind: str) -> list[str]:
    """解析标题前缀里的地点：排除活动词与道路名，方位后缀归一。"""
    return list(
        dict.fromkeys(
            _strip_direction_name(name)
            for name in activity_places(title, kind)
            if name
            and not _ACTIVITY_TAIL.search(name)
            and not _ROAD_LIKE.search(name)
        )
    )


_DASH_PARENT_CHILD = re.compile(r"^\s*(.+?)\s*(?:-|–|—|－|·)\s*(.+?)\s*$")
_CHILD_SUFFIX = re.compile(
    r"(?:公园|塔|寺|桥|堤|湖|山|岛|馆|园|街区|广场|古镇|古村|村|峰|亭)$"
)


def dash_child_places(title: str, kind: str = "activity") -> list[str] | None:
    """Resolve "西湖 - 孤山公园" to its child spot, not one opaque name.

    The dash forms a parent·child label; only landmark-shaped children split,
    so "南京 - 上海" or "09:00 - 11:00" keep their current handling.
    """
    match = _DASH_PARENT_CHILD.fullmatch(title or "")
    if match is None:
        return None
    parent, child = match.group(1).strip(), match.group(2).strip()
    if not parent or not child or not _CHILD_SUFFIX.search(child):
        return None
    if not activity_places(parent, kind):
        return None
    return activity_places(child, kind) or None


def is_unspecified_area_visit(title: str) -> bool:
    return bool(_UNSPECIFIED_AREA_VISIT.search(title.strip()))


def activity_meal_kind(title: str, kind: str = "activity") -> str | None:
    """A meal can coexist with a visit or a hotel return in the same item."""
    for meal, labels in (("breakfast", ("早餐", "早饭")), ("dinner", ("晚餐", "晚饭")),
                         ("lunch", ("午餐", "午饭")), ("meal", ("用餐",))):
        if any(label in title for label in labels):
            return meal
    return "meal" if kind.strip().casefold() == "meal" else None


def activity_lodging_returns(title: str) -> set[str]:
    return {
        matched["name"]
        for part in re.split(r"[、，,与及和&＆]", title)
        if (matched := _RETURN_TO_LODGING.fullmatch(part.strip()))
    }


def activity_lodging_endpoint(title: str) -> str | None:
    """Only an explicitly named hotel can be bound as a return endpoint."""
    names = {name for name in activity_lodging_returns(title) if not _GENERIC_LODGING_NAME.fullmatch(name)}
    return next(iter(names)) if len(names) == 1 else None


def is_non_visit_action(title: str) -> bool:
    return bool(
        _DAYPART_LABEL.fullmatch(title)
        or _STATION_TRANSFER.fullmatch(title)
        or _RETURN_TO_LODGING.fullmatch(title)
        or is_unspecified_area_visit(title)
    )


def is_placeholder_route_endpoint(name: str) -> bool:
    """A schedule label or unnamed lodging does not identify a route endpoint."""
    name = name.strip()
    return bool(_GENERIC_LODGING_NAME.fullmatch(name)) or (
        is_non_visit_action(name) and activity_lodging_endpoint(name) is None
    )


def activity_places(title: str, kind: str = "activity") -> list[str]:
    from agent.schemas import WALKING_ACTIVITY_KINDS

    if kind.strip().casefold() in {"meal", "rest", "stay", "hotel", "transport", "arrival", "departure"} | WALKING_ACTIVITY_KINDS:
        return []
    if re.fullmatch(r"\s*(?:铁路|高铁|火车|航班|交通|接驳)(?:交通|方案|资料)?(?:待核验|待确认|尚未确认)\s*", title):
        return []
    if visit := _DAYPART_VISIT.fullmatch(title.strip()):
        target = visit[1]
        if (target[0], target[-1]) in {("（", "）"), ("(", ")")}:
            target = target[1:-1]
        return activity_places(target, kind)
    title = re.sub(r"(?:沿湖|沿河|沿江)(?:轻松(?:游览|漫步)?|慢游|休闲漫步)$", "", title)
    station_trip = r"(?:返程|回程|出发|到站|到达|候车|乘车|乘高铁|乘动车|乘火车|接站|出站)(?:准备|途中|候车|出发|休息)?"
    if is_non_visit_action(title.strip()):
        return []
    if re.fullmatch(rf"\s*[\u4e00-\u9fff]{{2,16}}站\s*{station_trip}\s*", title):
        return []
    station_prefix = re.fullmatch(r"\s*[\u4e00-\u9fff]{2,16}站\s*[-–—－]\s*(.+?)\s*", title)
    if station_prefix:
        following = station_prefix[1]
        if re.fullmatch(station_trip, following):
            return []
        if re.search(r"(?:游览|参观|游玩|打卡|探访)\s*$", following):
            return activity_places(following, kind)
    if re.search(r"[\u4e00-\u9fff]\s*[&＆]\s*[\u4e00-\u9fff]", title):
        return list(dict.fromkeys(
            place for part in re.split(r"[&＆]", title)
            for place in activity_places(part.strip(), kind)
        ))
    spaced = [part.strip() for part in re.split(r"\s+[-–—－]\s+", title)]
    if all(re.fullmatch(r"[\u4e00-\u9fff]{2,16}", part) for part in spaced) and (
        len(spaced) >= 3
        or len(spaced) == 2 and spaced[0] != "西湖"
        and not re.search(r"景区|风景区|风景名胜区|公园$", spaced[0])
        and all(_CHILD_SUFFIX.search(part) for part in spaced)
    ):
        return list(dict.fromkeys(
            place for part in spaced for place in activity_places(part, kind)
        ))
    if (
        _TIME_PLACEHOLDER.fullmatch(title.strip())
        or _NON_PLACE_ACTIVITY_ONLY.fullmatch(title.strip())
        or _GENERIC_ACTIVITY_ONLY.fullmatch(title.strip())
        or _GENERIC_TRANSFER_ACTIVITY.fullmatch(title.strip())
        or _GENERIC_REST_ACTIVITY.search(title.strip())
        or _GENERIC_AREA_ACTIVITY.search(title.strip())
    ):
        return []
    dash_child = dash_child_places(title, kind)
    if dash_child:
        return dash_child
    included_parts = included_activity_title_parts(title)
    if included_parts:
        return list(dict.fromkeys(
            place
            for part in included_parts
            for place in activity_places(part, kind)
        ))
    title = re.sub(r"(?<=[口站门])至(?=[^()（）]{2,})", "→", title)
    segment = re.search(r"[（(]([^()（）\d]{2,16})段[）)]$", title)
    if segment and not re.search(r"(?:时段|时间|时刻|时)$", segment[1]):
        name = segment[1].strip()
        # 段位只约束绑定范围：活动绑定的是具体那一段，父级由点名核对按标题字面覆盖。
        return [name] if len(name) >= 2 else []
    stops = re.fullmatch(
        r".*[（(]([^()（）]*(?:[、，,→+]|以及|与|及|和)[^()（）]*)[）)]", title
    )
    if stops and not re.search(
        r"雨具|防晒|带伞|注意|建议|准备|预约|休息|早餐|午餐|晚餐", stops[1]
    ):
        parenthesis_start = min(
            (index for index in (title.find("（"), title.find("(")) if index >= 0),
            default=-1,
        )
        prefix = title[:parenthesis_start].strip() if parenthesis_start >= 0 else ""
        stop_names = [
            part.strip()
            for part in re.split(r"[、，,→+]|与|以及|及|和", stops[1])
            if part.strip()
        ]
        # 前缀是可定位地点就保留（「游览西湖（断桥、白堤）」的主体是西湖）；
        # 但「→」是两点路线，前缀只是描述，活动绑定端点即可。
        route_style = bool(re.search(r"→", stops[1]))
        primary_places = [] if route_style else _prefix_places(prefix, kind)
        if primary_places:
            result = list(primary_places)
            for name in stop_names:
                if _ACTIVITY_ANNOTATION.fullmatch(name):
                    continue
                if _DIRECTIONAL_SUBPLACE.fullmatch(name):
                    name = f"{primary_places[0]}{name}"
                for place in activity_places(name, kind):
                    if place not in result:
                        result.append(place)
            return result
        title = stops[1]
    parts = re.split(r"[、，,→+]|与|以及|及|和", title)
    if len(parts) > 1 and all(len(part.strip()) < 2 for part in parts) and _CHILD_SUFFIX.search(title):
        parts = [title]
    result = []
    for part in parts:
        stripped_part = part.strip()
        trailing_note = re.search(r"[（(]([^()（）]*)[）)]$", stripped_part)
        base_part = (
            stripped_part[: trailing_note.start()].strip()
            if trailing_note
            else stripped_part
        )
        # A travel note inside parentheses ("含午餐", "含60分钟休息") must not
        # swallow the real place that precedes it.
        if (
            _NON_PLACE.search(base_part)
            or is_non_visit_action(base_part)
            or _GENERIC_ACTIVITY_ONLY.fullmatch(base_part)
            or base_part in {"夕照", "日落", "日出", "晚霞"}
        ):
            continue
        name = _PREFIX.sub("", stripped_part)
        annotation = re.search(r"[（(]([^()（）]*)[）)]$", name)
        annotation_place = None
        if annotation:
            annotation_name = annotation[1].strip()
            if (
                annotation_name in _ALIASES
                or annotation_name in _ALIAS_TO_CANONICAL
                or re.fullmatch(
                    r"[\u4e00-\u9fff]{1,20}(?:山|湖|塔|寺|印社|书院|博物馆|公园|古镇|古村|桥|街区)",
                    annotation_name,
                )
                and not re.search(
                    r"不去|不进入|不爬山|不登山|不爬|取消|路过|途经|远眺|外观|入口|出口|附近|周边"
                    r"|少走路|不适|轮椅|老人",
                    annotation_name,
                )
            ):
                annotation_place = annotation_name
                name = name[:annotation.start()].strip()
            elif not (
                _VENUE_BRANCH.fullmatch(annotation_name)
                or re.search(
                    r"[东西南北]门|出入口|入口|出口|分馆|分园|站|校区",
                    annotation_name,
                )
            ):
                name = name[:annotation.start()].strip()
        if normalize_place(name) == normalize_place("雷峰塔日落"):
            name = "雷峰塔景区雷峰塔"
        else:
            name = _COMBINED_ACTIVITY_SUFFIX.sub("", name).strip()
            name = _TRANSPORT_EXPERIENCE_SUFFIX.sub("", name).strip()
            name = _normalize_place_query(name)
            name = _strip_viewpoint_verb(name)
        if compound := split_district_landmark(name):
            # Resolve to the landmark itself: the district is the parent context,
            # so the activity stays a single, geocodable sight.
            name = compound[1]
        if normalize_place(name) == normalize_place("白堤平湖秋月"):
            for place in ("白堤", "平湖秋月"):
                if place not in result:
                    result.append(place)
            continue
        if name in {"周边", "附近", "周围", "西湖边", "湖边", "一带", "休闲", "晨游", "骑行", "轻游"}:
            continue
        if 2 <= len(name) <= 40 and not _is_bare_city_name(name) and name not in result:
            result.append(name)
        if annotation_place:
            annotation_place = _normalize_place_query(annotation_place)
            if (
                2 <= len(annotation_place) <= 40
                and not _is_bare_city_name(annotation_place)
                and annotation_place not in result
            ):
                result.append(annotation_place)
    return result


def explicit_requested_activity_places(
    title: str, kind: str, requested_names: list[str]
) -> list[str]:
    """Split a compact title only when it exactly joins explicit user wishes."""
    names = activity_places(title, kind)
    if len(names) != 1 or len(requested_names) < 2:
        return names

    target = normalize_place(names[0])
    normalized = [normalize_place(name) for name in requested_names]
    for start in range(len(requested_names)):
        for end in range(start + 2, len(requested_names) + 1):
            parts = normalized[start:end]
            if all(parts) and "".join(parts) == target:
                return requested_names[start:end]
    return names


_PARENT_LABEL = re.compile(r"(?:风景名胜区|风景区|景区|公园|古镇|街区|湖)$")
_NAMED_VENUE = re.compile(
    r"^.{2,24}(?:茶社|茶馆|茶室|采耳馆|书院|博物馆|美术馆|纪念馆|剧院|戏院|公园|寺|庙|塔|亭|阁)"
    r"(?:[（(][^()（）]+[）)])?$"
)


def activity_place_identities(
    title: str, kind: str = "activity", requested_names: Iterable[str] = (),
    verified_names: Iterable[str] = (),
) -> list[tuple[str, str | None]]:
    """Separate an explicit venue label from its parent context, without ordering it."""
    requested = list(requested_names)
    names = explicit_requested_activity_places(title, kind, requested)
    if not names:
        lodging = activity_lodging_endpoint(title)
        if lodging and any(
            normalize_place(lodging) == normalize_place(name) or place_matches(lodging, name)
            for name in verified_names
        ):
            return [(lodging, None)]
        return []
    parents: list[str] = []
    for name in [name for name in [*requested, *verified_names] if _PARENT_LABEL.search(name)]:
        if not any(place_matches(name, parent) or place_matches(parent, name) for parent in parents):
            parents.append(name)
    relationships: dict[str, str] = {}
    label = re.fullmatch(r"(.+?)[（(]([^()（）]+)[）)](?:喝盖碗茶|看熊猫)?", title)
    dash = _DASH_PARENT_CHILD.fullmatch(title)
    if label or dash:
        match = label or dash
        prefix = activity_places(match[1].strip(), kind)
        members = activity_places(match[2].strip(), kind)
        if len(prefix) == 1 and _PARENT_LABEL.search(prefix[0]) and members:
            parent = next((name for name in requested if place_matches(prefix[0], name)), prefix[0])
            children = [name for name in members if _NAMED_VENUE.fullmatch(name) or _CHILD_SUFFIX.search(name)]
            if children:
                parents.append(parent)
                names = list(dict.fromkeys([parent, *names, *children]))
                relationships.update((name, parent) for name in children if not place_matches(name, parent))

    result: list[tuple[str, str | None]] = []
    for name in names:
        splits = []
        for parent in parents:
            for variant in _name_variants(parent):
                if not variant or not name.startswith(variant) or name == variant:
                    continue
                child = re.sub(r"^(?:\s*[-–—－·]\s*|内的?|的)", "", name[len(variant):]).strip()
                if _NAMED_VENUE.fullmatch(child):
                    splits.append((len(variant), parent, child))
        if splits:
            longest = max(length for length, _, _ in splits)
            best = list(dict.fromkeys((parent, child) for length, parent, child in splits if length == longest))
            if len(best) == 1:
                parent, child = best[0]
                result.extend(((parent, None), (child, parent)))
                continue
        result.append((name, relationships.get(name)))
    return list(dict.fromkeys(result))


def place_identity_matches(requested: str, actual: str) -> bool:
    """Match one POI identity, never a named venue that only carries its parent label."""
    if any(parent and place_matches(parent, requested) for _, parent in activity_place_identities(
        actual, requested_names=[requested]
    )):
        return False
    return place_matches(requested, actual) or place_matches(actual, requested)


def unresolved_group_activity_places(
    title: str,
    kind: str = "activity",
) -> list[str]:
    """Return opaque group labels that still denote multiple possible POIs."""
    return [
        name for name in activity_places(title, kind)
        if _AMBIGUOUS_ACTIVITY_GROUP.search(name)
    ]


# A district glued to a landmark ("陆家嘴东方明珠") is two map points, not one
# geocodable name. Only curated pairs split, so ordinary names such as
# "上海博物馆" or "西湖断桥" keep their current single-point handling.
_COMPOUND_DISTRICTS = (
    "陆家嘴", "外滩", "人民广场", "南京路", "淮海路", "徐家汇", "新天地",
    "湖滨", "武林", "钱江新城", "滨江",
)
_COMPOUND_LANDMARKS = (
    "东方明珠", "上海中心", "环球金融中心", "金茂大厦", "城隍庙", "豫园",
    "田子坊", "雷峰塔", "断桥", "苏堤", "白堤", "孤山", "三潭印月",
    "西泠印社", "平湖秋月", "灵隐寺", "净慈寺",
)


def split_district_landmark(name: str) -> list[str] | None:
    """Split a curated district+landmark compound into its two map points."""
    for district in _COMPOUND_DISTRICTS:
        if not name.startswith(district):
            continue
        rest = name[len(district):].strip()
        if rest in _COMPOUND_LANDMARKS:
            return [district, rest]
    return None


_REST_MEAL_MARKERS = frozenset({
    "午休", "休息", "小憩", "短暂休息", "用餐", "午餐", "早餐", "晚餐", "茶歇",
    "自由活动", "自由时间", "休息整顿",
})
_REST_MEAL_TITLE = re.compile(
    r"^(?:早餐|午餐|晚餐|午休|休息|茶歇|用餐|小憩|短暂休息|自由活动|自由时间|休息整顿)"
    r"(?:[与和及、＋+,，]*(?:早餐|午餐|晚餐|午休|休息|茶歇|用餐|小憩|短暂休息|"
    r"自由活动|自由时间|休息整顿))*$"
)


def subplace_candidates(name: str, limit: int = 5) -> list[str]:
    """Geocodable sub-spots of a broad requested area, from the alias table.

    "西湖" alone is not a POI a model can schedule; 断桥/三潭印月/净慈寺 are.
    These candidates give a repair concrete replacements instead of repeating
    "please name a specific sight".
    """
    if not name or not name.strip():
        return []
    target = name.strip()
    found: list[str] = []
    for official, variants in _ALIASES.items():
        if target not in official and not any(target in variant for variant in variants):
            continue
        candidate = min(variants, key=len) if variants else official.split("-")[-1]
        if candidate and candidate != target and candidate not in found:
            found.append(candidate)
    return found[:limit]


def is_rest_or_meal_only_activity(title: str, kind: str = "activity") -> bool:
    """Meals and rests recur every day; they are never duplicate sights.

    "午餐与午休" parses to the marker "午休", which previously made two
    ordinary meal/rest blocks look like the same sight on both days.
    """
    if kind.strip().casefold() in {"meal", "rest", "stay", "hotel"}:
        return True
    if not title or not title.strip():
        return False
    places = activity_places(title, kind)
    if not places and activity_meal_kind(title, kind):
        return True
    if places and all(place in _REST_MEAL_MARKERS for place in places):
        return True
    stripped = re.sub(r"[（(][^()（）]*[）)]", "", title).strip()
    return bool(stripped) and bool(_REST_MEAL_TITLE.fullmatch(stripped))


def _venue_branch_matches(requested: str, actual: str) -> bool:
    annotation = re.search(r"[（(]([^()（）]*)[）)]$", requested)
    return (
        not annotation
        or not _VENUE_BRANCH.fullmatch(annotation[1])
        or normalize_place(requested) == normalize_place(actual)
    )


def queryable_place(name: str) -> bool:
    """Unchosen alternatives and generic activities do not identify one POI."""
    candidate = _GENERIC_PLACE_DESCRIPTION.sub("", name).strip()
    if not candidate or candidate in {"园林", "景点", "景区"} or is_non_visit_action(candidate):
        return False
    if _GENERIC_ACTIVITY_ONLY.fullmatch(candidate) or _GENERIC_TRANSFER_ACTIVITY.fullmatch(candidate):
        return False
    if re.search(r"或|/|三件套|备选|并游览|核心景点|市区$", candidate) or _is_bare_city_name(candidate):
        return False
    return candidate not in {
        "人文建筑", "徒步", "拍照", "古城", "古城初探", "火车站", "酒店",
        "上午", "早上", "下午", "傍晚", "晚上", "表演", "演出", "观演",
        "购物", "逛街", "购买纪念品", "返程前", "返程前最后", "进站",
        "出发前", "途中", "最后", "休闲", "晨游", "骑行", "轻游",
    }


def place_matches(title: str, name: str) -> bool:
    titles = [title, title.split("（", 1)[0].split("(", 1)[0], *activity_places(title)]
    aliases = (name, *_ALIASES.get(name.strip(), ()))
    for alias in aliases:
        normalized_alias = normalize_place(alias)
        if len(normalized_alias) < 2:
            continue
        for candidate in titles:
            candidate = re.sub(r"^(?:想去|想游览|想参观|想看|希望去|计划去|请安排)", "", candidate.strip())
            normalized_title = normalize_place(candidate)
            without_admin = _ADMIN_PREFIX.sub("", normalized_title) or normalized_title
            city = CITY_RE.match(without_admin)
            variants = [normalized_title, without_admin]
            if city and city.end() < len(without_admin):
                variants.append(without_admin[city.end():].removeprefix("的"))
            if any(value == normalized_alias or _bare_place(value) == normalized_alias for value in variants):
                return True
            if normalized_title.endswith(normalized_alias) and any(
                normalize_place(known).startswith(normalized_title)
                for known in _name_variants(alias)
            ):
                return True
            if normalized_title.endswith("站") and not normalized_alias.endswith("站"):
                if not CITY_RE.fullmatch(alias) and normalized_alias + "站" == normalized_title:
                    return True
            elif normalized_alias.endswith("站"):
                stationless_alias = normalized_alias.removesuffix("站")
                if not CITY_RE.fullmatch(stationless_alias) and stationless_alias == normalized_title:
                    return True
    return False


def resolve_unique_place_endpoint(
    name: str, places: Iterable[MapPlace]
) -> MapPlace | None:
    """Resolve a route endpoint only when one exact or most-specific POI fits."""
    candidates = list(places)
    exact = [
        place for place in candidates
        if name == place.name or name == place.query_name
    ]
    if exact:
        return exact[0] if len(exact) == 1 else None

    normalized_name = normalize_place(name)
    stationless_name = normalized_name.removesuffix("站")
    if stationless_name != normalized_name and CITY_RE.fullmatch(stationless_name):
        stationless_name = normalized_name
    station_matches = [
        place
        for place in candidates
        if any(
            (normalized_value := normalize_place(value))
            and normalized_value.endswith("站")
            and normalized_value.removesuffix("站") == stationless_name
            and not CITY_RE.fullmatch(normalized_value.removesuffix("站"))
            for value in (place.name, place.query_name or "")
            if value
        )
    ]
    if station_matches:
        return station_matches[0] if len(station_matches) == 1 else None

    suffix_matches = [
        place
        for place in candidates
        if place.query_name
        and (query_name := normalize_place(place.query_name))
        and len(query_name) < len(normalized_name)
        and normalized_name.endswith(query_name)
    ]
    if suffix_matches:
        longest = max(
            len(normalize_place(place.query_name or ""))
            for place in suffix_matches
        )
        most_specific = [
            place for place in suffix_matches
            if len(normalize_place(place.query_name or "")) == longest
        ]
        return most_specific[0] if len(most_specific) == 1 else None

    bare_name = _bare_place(normalized_name)
    if bare_name == normalized_name:
        return None
    administrative_matches = []
    for place in candidates:
        values = [value for value in (place.query_name, place.name) if value]
        keys = set()
        for value in values:
            normalized = _ADMIN_PREFIX.sub("", normalize_place(value))
            if normalized:
                keys.add(normalized)
                keys.add(_bare_place(normalized))
        if bare_name in keys:
            administrative_matches.append(place)
    return (
        administrative_matches[0]
        if len(administrative_matches) == 1
        else None
    )


def _contextual_road_candidate(
    candidates: list[dict[str, Any]],
    target: str,
    context_names: Iterable[str],
) -> dict[str, Any] | None:
    """Choose one road intersection only when the itinerary names its context.

    A bare road query can legitimately return several same-name road segments.
    Keep that case pending.  An intersection whose other road is explicitly
    present in the same itinerary is a narrower, auditable disambiguation.
    """
    def context_anchor(value: str) -> str:
        normalized = normalize_place(value)
        # A nearby landmark and its road often share the same stem, e.g.
        # “武康大楼” and “武康路”.  Strip only common facility suffixes and
        # require at least two characters so a generic “路” cannot match.
        for suffix in (
            "大楼", "大道", "大街", "公园", "广场", "景区", "风景区",
            "路", "街", "巷", "弄", "桥", "寺", "村", "门", "站",
        ):
            suffix_key = normalize_place(suffix)
            if normalized.endswith(suffix_key) and len(normalized) - len(suffix_key) >= 2:
                return normalized[: -len(suffix_key)]
        return normalized

    context = [
        context_anchor(str(name))
        for name in context_names
        if str(name).strip()
    ]
    if not context:
        return None
    target_key = normalize_place(target)
    scored: list[tuple[int, dict[str, Any]]] = []
    for candidate in candidates:
        name = str(candidate.get("name") or "")
        kind = str(candidate.get("type") or "")
        if not ("道路" in kind or "路口" in kind or "交叉口" in name):
            continue
        parts = [
            part.strip()
            for part in re.split(r"与|和|及|、|,|，|路口|交叉口", name)
            if part.strip()
        ]
        context_hits = [
            part for part in parts
            if normalize_place(part) != target_key
            and len(normalize_place(part)) >= 2
            and any(
                context_anchor(part) == value
                or context_anchor(part) in value
                or value in context_anchor(part)
                for value in context
            )
        ]
        if context_hits:
            scored.append((len(context_hits), candidate))
    if not scored:
        return None
    best_score = max(score for score, _ in scored)
    best = [candidate for score, candidate in scored if score == best_score]
    return best[0] if len(best) == 1 else None


def _geocode_coordinate(candidate: dict[str, Any]) -> tuple[float, float] | None:
    location = candidate.get("location")
    if not isinstance(location, str):
        return None
    try:
        lng, lat = map(float, location.split(","))
    except ValueError:
        return None
    if not (-180 <= lng <= 180 and -90 <= lat <= 90) or (lng == 0 and lat == 0):
        return None
    return lng, lat


def _geocode_address_scope(query_parts: list[str], city: str) -> str | None:
    if not city or len(query_parts) != 3:
        return None
    prefix, scope, _ = query_parts
    if normalize_place(prefix).removesuffix("市") != normalize_place(city).removesuffix("市"):
        return None
    if re.fullmatch(r"[\u4e00-\u9fff]{2,10}(?:区|县|市)", scope) or re.fullmatch(
        r"[\u4e00-\u9fff]{1,16}(?:路|街|巷|弄)\d+(?:-\d+)?号", scope
    ):
        return scope
    return None


def _landmark_district(city: str, name: str) -> str | None:
    canonical = _ALIAS_TO_CANONICAL.get(name, name)
    return _LANDMARK_DISTRICTS.get((city.strip().removesuffix("市"), canonical))


def _address_in_geocode_scope(address: str, city: str, scope: str) -> bool:
    address = normalize_place(address)
    if scope.endswith("号"):
        return normalize_place(scope) in address
    city_key = normalize_place(city).removesuffix("市")
    _, matched_city, local_address = address.partition(f"{city_key}市")
    return bool(matched_city) and local_address.lstrip("市").startswith(scope)


def geocode_evidence(
    messages: list[dict[str, Any]],
    *,
    context_names: Iterable[str] = (),
    _diagnostic_outcomes: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    calls: dict[str, list[tuple[str | None, dict[str, Any] | None]]] = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            args = function.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = None
            call_id = call.get("id")
            if isinstance(call_id, str) and call_id.strip():
                name = function.get("name")
                calls.setdefault(call_id, []).append(
                    (name if isinstance(name, str) else None,
                     args if isinstance(args, dict) else None)
                )

    results_by_call_id: dict[str, list[dict[str, Any]]] = {}
    for message in messages:
        if message.get("role") != "tool":
            continue
        call_id = message.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            continue
        try:
            envelope = json.loads(message.get("content") or "{}")
        except (ValueError, TypeError):
            continue
        if (
            isinstance(envelope, dict)
            and envelope.get("tool") == "data__amap_geocode"
        ):
            results_by_call_id.setdefault(call_id, []).append(envelope)

    places = []
    ambiguous_targets: set[tuple[str, str]] = set()
    scoped_calls: set[str] = set()
    for call_id, matching_results in results_by_call_id.items():
        def mark(reason: str, evidence_id: str = call_id) -> None:
            if _diagnostic_outcomes is not None:
                _diagnostic_outcomes[evidence_id] = reason

        matching_calls = calls.get(call_id, [])
        if (
            len(matching_calls) != 1
            or matching_calls[0][0] != "data__amap_geocode"
            or matching_calls[0][1] is None
            or len(matching_results) != 1
        ):
            mark("invalid_call")
            continue
        envelope = matching_results[0]
        if not envelope.get("ok"):
            mark("tool_error")
            continue
        args = matching_calls[0][1]
        raw_query = args.get("address", "")
        if not isinstance(raw_query, str) or not raw_query.strip():
            mark("invalid_query")
            continue
        query = _normalize_place_query(raw_query)
        city = str(args.get("city") or "")
        city_key = normalize_place(city).removesuffix("市")
        if city_key and normalize_place(query).removesuffix("市") == city_key:
            mark("city_only")
            continue
        data = envelope.get("data")
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except ValueError:
                mark("malformed_data")
                continue
        candidates = data if isinstance(data, list) else [data]
        candidates = [
            p for p in candidates if isinstance(p, dict) and p.get("location")
        ]
        had_candidates = bool(candidates)
        query_parts = query.split()
        contextual_target = _normalize_place_query(query_parts[-1]) if len(query_parts) >= 3 else ""
        if (
            len(query_parts) == 2
            and city_key
            and normalize_place(query_parts[0]).removesuffix("市") == city_key
        ):
            contextual_target = _normalize_place_query(query_parts[-1])
        strict_names = _strict_landmark_names(city, contextual_target or query)
        if strict_names:
            city_prefix = city.strip().removesuffix("市")
            variants = (*strict_names, *_ALIASES.get(strict_names[1], ()))
            allowed = {
                normalize_place(name)
                for name in (*variants, *(city_prefix + name for name in variants))
            }
            if strict_names[1] == _CHENGDU_PANDA_BASE:
                # 高德的简称还会命中另一个 POI，主园区必须用全称证明身份。
                allowed = {normalize_place(_CHENGDU_PANDA_BASE)}
            candidates = [
                candidate for candidate in candidates
                if (
                    normalize_place(str(candidate["name"])) in allowed
                    if candidate.get("name")
                    else normalize_place(str(candidate.get("formatted_address") or "")).endswith(
                        normalize_place(strict_names[1])
                    )
                )
            ]
        exact_tower_name = normalize_place("雷峰塔景区雷峰塔")
        explicit_sunset_tower = normalize_place(raw_query).endswith(
            normalize_place("雷峰塔日落")
        )
        if (
            normalize_place(query) == exact_tower_name
            or normalize_place(contextual_target) == exact_tower_name
            or explicit_sunset_tower
        ):
            candidates = [
                p for p in candidates
                if normalize_place(str(p.get("name") or "")) == exact_tower_name
            ]
        exact_target = normalize_place(contextual_target or query)
        exact_matches = [
            p for p in candidates
            if normalize_place(str(p.get("name") or "")) == exact_target
            and not (
                "道路" in str(p.get("type") or "")
                or "路口" in str(p.get("name") or "")
                or "交叉口" in str(p.get("name") or "")
            )
        ]
        exact_coords = [
            coords for p in exact_matches if (coords := _geocode_coordinate(p)) is not None
        ]
        distinct_coords = list(dict.fromkeys(exact_coords))
        if len(distinct_coords) > 1:
            all_osm = bool(exact_matches) and all(
                str(p.get("id") or "").startswith("osm-") for p in exact_matches
            )
            max_spread_km = max(
                (
                    overseas_distance_km(a[0], a[1], b[0], b[1])
                    for idx, a in enumerate(distinct_coords)
                    for b in distinct_coords[idx + 1:]
                ),
                default=0.0,
            )
            if not (all_osm and max_spread_km <= 15.0):
                ambiguous_targets.add((city_key, exact_target))
        scope = _geocode_address_scope(query_parts, city) or _landmark_district(
            city, contextual_target or query
        )
        if scope:
            candidates = [
                p for p in candidates
                if _address_in_geocode_scope(str(p.get("formatted_address") or ""), city, scope)
            ]
            exact_matches = [p for p in exact_matches if p in candidates]
        # 精确同名 POI 优先于上下文道路消歧，避免选中同名景区的路口。
        if len(candidates) > 1 and len(exact_matches) == 1:
            candidates = exact_matches
        if len(candidates) > 1:
            contextual = _contextual_road_candidate(
                candidates,
                contextual_target or query,
                context_names,
            )
            if contextual is not None:
                candidates = [contextual]
            full_name_matches = [
                p for p in candidates
                if normalize_place(str(p.get("name") or "")) == exact_target
            ]
            if len(candidates) != 1 and len(full_name_matches) == 1:
                candidates = full_name_matches
            if len(candidates) != 1:
                narrowed = [
                    p
                    for p in candidates
                    if place_alias_matches(query, str(p.get("name") or ""))
                    or _official_parent_matches(
                        query, str(p.get("name") or ""), str(args.get("city") or "")
                    )
                    or contextual_target
                    and (
                        place_alias_matches(contextual_target, str(p.get("name") or ""))
                        or _official_parent_matches(
                            contextual_target,
                            str(p.get("name") or ""),
                            str(args.get("city") or ""),
                        )
                    )
                ]
                if narrowed or not all(str(p.get("id") or "").startswith("osm-") for p in candidates):
                    candidates = narrowed
        if len(candidates) != 1:
            contextual = _contextual_road_candidate(
                candidates,
                contextual_target or query,
                context_names,
            )
            if contextual is not None:
                candidates = [contextual]
            elif candidates and all(str(p.get("id") or "").startswith("osm-") for p in candidates):
                name_matched = [
                    p for p in candidates
                    if place_matches(str(p.get("name") or ""), exact_target)
                    or place_matches(exact_target, str(p.get("name") or ""))
                ]
                pool = name_matched or candidates
                if not any(tok in query for tok in ("停车", "隧道")):
                    non_infra = [
                        p for p in pool
                        if not any(tok in str(p.get("type") or "") for tok in ("parking", "tunnel"))
                    ]
                    if non_infra:
                        pool = non_infra
                if exact_target.endswith("站"):
                    rail_stops = [
                        p for p in pool
                        if "station" in str(p.get("type") or "")
                        and not any(tok in str(p.get("type") or "") for tok in ("bus_stop", "platform"))
                    ]
                    candidates = [rail_stops[0] if rail_stops else pool[0]]
                else:
                    non_stop = [
                        p for p in pool
                        if not any(tok in str(p.get("type") or "") for tok in ("bus_stop", "platform", "station"))
                    ]
                    candidates = [non_stop[0] if non_stop else pool[0]]
            else:
                mark("no_candidate" if not had_candidates else "name_rule" if not candidates else "ambiguous")
                continue
        candidate = candidates[0]
        candidate_name = str(candidate.get("name") or "").strip()
        address_and_name = normalize_place(
            f"{candidate_name} {candidate.get('formatted_address') or ''}"
        )
        target_name = (
            contextual_target
            if len(contextual_target) >= 2
            and (
                normalize_place(contextual_target) in address_and_name
                or place_matches(contextual_target, candidate_name)
            )
            else query
        )
        if not candidate_name:
            # Contextual retries are shaped as "city context target". Some
            # geocoders return only an address for these queries; retain the
            # target only when the returned candidate itself contains it.
            candidate_name = (
                target_name
                if target_name != query or normalize_place(query) in address_and_name
                else ""
            )
        else:
            candidate_child = re.split(r"[-·]", candidate_name)[-1]
            candidate_child = _ADMIN_PREFIX.sub("", normalize_place(candidate_child))
            candidate_city = CITY_RE.match(candidate_child)
            if candidate_city and candidate_city.end() < len(candidate_child):
                candidate_child = candidate_child[candidate_city.end():]
            city_key_prefix = normalize_place(city).removesuffix("市")
            norm_target = normalize_place(target_name)
            candidate_type_raw = str(candidate.get("type") or "")
            city_stripped_exact = bool(
                "住宿服务" in candidate_type_raw
                and city_key_prefix
                and norm_target.startswith(city_key_prefix)
                and len(norm_target) >= len(city_key_prefix) + 2
                and normalize_place(candidate_name) == norm_target[len(city_key_prefix):]
            )
            station_alias = candidate_name.endswith("站") and place_matches(
                target_name, candidate_name
            )
            identity_matches = (
                place_matches(candidate_name, target_name)
                or city_stripped_exact
                or (station_alias and target_name.endswith("站"))
                or candidate_child.startswith(normalize_place(target_name))
                and place_name_matches(target_name, candidate_child)
                or place_alias_matches(target_name, candidate_name)
                or contextual_target
                and (
                    place_matches(contextual_target, candidate_name)
                    or place_alias_matches(contextual_target, candidate_name)
                )
            )
            if not identity_matches or (
                not station_alias and (
                    _is_named_subplace(target_name, candidate_name)
                    or not place_identity_matches(target_name, candidate_name)
                    and any(parent for _, parent in activity_place_identities(
                        candidate_name, requested_names=[target_name]
                    ))
                )
            ):
                mark("name_rule")
                continue
        candidate_type = str(candidate.get("type") or "")
        if _unrequested_road_entrance(candidate_name, candidate_type, target_name, city):
            mark("type")
            continue
        if any(kind in candidate_type for kind in _NON_PLACE_TYPES) and not any(
            kind in query for kind in ("快递", "消防", "公安", "派出所")
        ):
            mark("type")
            continue
        requested_city = CITY_RE.search(city)
        address = str(candidate.get("formatted_address") or "")
        if requested_city:
            req_city_name = requested_city.group()
            if req_city_name in _SAR_CITY_KEYS:
                if address:
                    addr_lower = address.casefold()
                    tokens = _SAR_ADDRESS_TOKENS.get(req_city_name, (req_city_name,))
                    if re.search(r"[\u4e00-\u9fff]{2,4}省", address) or not any(tok in addr_lower for tok in tokens):
                        mark("city")
                        continue
            elif (
                "市" in address
                and f"{req_city_name}市" not in address
                and not _allows_cross_prefecture_address(req_city_name, target_name or query, address)
            ):
                mark("city")
                continue
        if any(word in str(candidate.get("name") or "") and word not in query for word in ("消防", "派出所", "警务", "公安局", "居委会", "街道办")):
            mark("type")
            continue
        level = str(candidate.get("level") or candidate.get("type") or "")
        if "住宿服务" in str(candidate.get("type") or "") and not re.search(
            r"酒店|民宿|住宿|宾馆|客栈|旅馆|饭店", query
        ):
            mark("type")
            continue
        if (
            any(
                kind in str(candidate.get("type") or "")
                for kind in ("商务住宅", "公司企业")
            )
            and candidate.get("name") != query
        ):
            mark("type")
            continue
        if level in {"国家", "省", "市", "区县", "乡镇", "村庄"}:
            mark("level")
            continue
        if (
            (
                "公交" in level
                or "地铁" in level
                or "公交" in candidate_type
                or "地铁" in candidate_type
                or "(公交站)" in str(candidate.get("formatted_address"))
            )
            and not re.search(r"站|公交|地铁", query)
            and not _sar_colocated_station_match(city_key, target_name, candidate)
        ):
            mark("station")
            continue
        coordinate = _geocode_coordinate(candidate)
        if coordinate is None:
            mark("coordinate")
            continue
        lng, lat = coordinate
        if (
            (city_center := resolve_overseas_center(city_key))
            and overseas_distance_km(lng, lat, city_center["longitude"], city_center["latitude"]) > 80.0
        ):
            mark("city")
            continue
        key = f"{args.get('city', '')}:{candidate.get('id') or query}:{lng},{lat}"
        coord_sys = str(candidate.get("coordinate_system") or "GCJ-02").strip()
        if coord_sys.upper() == "GCJ02":
            coord_sys = "GCJ-02"
        places.append(
            {
                "id": "place-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12],
                "name": candidate_name or query,
                "query": query,
                "target": target_name,
                "city": city,
                "poi_id": candidate.get("id"),
                "candidate_type": candidate_type,
                "geo": {"lng": lng, "lat": lat},
                "coordinate_system": coord_sys if coord_sys in {"GCJ-02", "WGS84"} else "GCJ-02",
                "retrieved_at": (envelope.get("meta") or {}).get("fetched_at"),
                "evidence_id": call_id,
            }
        )
        if scope:
            scoped_calls.add(call_id)
        mark("accepted")

    # A smaller follow-up response does not settle a known POI name collision.
    scoped_coordinates: dict[tuple[str, str], set[tuple[float, float]]] = {}
    for place in places:
        if place["evidence_id"] in scoped_calls:
            key = normalize_place(place["city"]).removesuffix("市"), normalize_place(place["target"])
            scoped_coordinates.setdefault(key, set()).add((place["geo"]["lng"], place["geo"]["lat"]))
    preferred: dict[tuple[str, str], dict[str, Any]] = {}
    for place in places:
        target = normalize_place(place["city"]).removesuffix("市"), normalize_place(place["target"])
        if target in ambiguous_targets and (
            place["evidence_id"] not in scoped_calls or len(scoped_coordinates.get(target, ())) != 1
        ):
            if _diagnostic_outcomes is not None:
                _diagnostic_outcomes[place["evidence_id"]] = "ambiguous"
            continue
        current = preferred.get(target)
        if current is None or len(normalize_place(place["query"])) > len(
            normalize_place(current["query"])
        ):
            preferred[target] = place
    return list(preferred.values())


def attach_map_places(
    itinerary: Itinerary, messages: list[dict[str, Any]]
) -> None:
    _attach_map_places_with_evidence(itinerary, messages)


def _attach_map_places_with_evidence(
    itinerary: Itinerary, messages: list[dict[str, Any]], *,
    _diagnostic_outcomes: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    itinerary.map_places = []
    resolved: dict[str, MapPlace] = {}
    request_text = "\n".join(
        str(message.get("content") or "")
        for message in messages
        if is_user_request(message)
    )
    from agent.planning.requests import requested_places

    requested_names = requested_places(request_text)
    # 用户点名的地点必须先进入地理编码队列：它们在活动标题里往往排在后面，
    # 一旦队列被截断就整条落空，行程里就会出现"用户要的西湖没有坐标"。
    context_names = [
        *requested_names,
        *(item.title for day in itinerary.days for item in day.items),
        *(name for leg in itinerary.transport for name in (leg.from_name, leg.to_name)),
        *(name for requirement in itinerary.transport_coverage for name in (
            requirement.from_name, requirement.to_name
        )),
    ]
    evidence = geocode_evidence(
        messages, context_names=context_names, _diagnostic_outcomes=_diagnostic_outcomes
    )
    verified_names = list(
        dict.fromkeys(
            name
            for place in evidence
            for name in (place.get("name"), place.get("target"), place.get("query"))
            if isinstance(name, str) and name.strip()
        )
    )

    def identities(item):
        return activity_place_identities(item.title, item.kind, requested_names, verified_names)

    destination = itinerary.request_summary.destination
    destination_city = CITY_RE.search(destination)
    destination_key = normalize_place(destination_city.group() if destination_city else destination).removesuffix("市")
    day_cities, allowed_cities = itinerary_cities(itinerary, messages)

    def _city_key(value: str) -> str:
        city = CITY_RE.search(value)
        return normalize_place(city.group() if city else value).removesuffix("市")

    allowed_city_keys = {_city_key(c) for c in allowed_cities if c} or {destination_key}

    unresolved_group_names = {
        name
        for day in itinerary.days
        for item in day.items
        for name in unresolved_group_activity_places(item.title, item.kind)
    }
    for day_index, day in enumerate(itinerary.days):
        expected_city_key = (
            _city_key(day_cities[day_index])
            if day_index < len(day_cities) and day_cities[day_index]
            else destination_key
        )
        for item in day.items:
            item.geo = None
            item.place_ids = []
            item_identities = identities(item)
            item_names = [name for name, _ in item_identities]
            if not item_names:
                continue
            unresolved_groups = set(
                unresolved_group_activity_places(item.title, item.kind)
            )
            if unresolved_groups:
                continue
            title_names = item_names if any(parent for _, parent in item_identities) else activity_places(item.title, item.kind)
            ordered_evidence = sorted(
                evidence, key=lambda place: _mention_index(item.title, place)
            )
            if len(item_names) == 1 and not title_names:
                # A named lodging return uses only its own verified point.
                target_key = normalize_place(item_names[0])
                ordered_evidence = [
                    place
                    for place in ordered_evidence
                    if target_key in {
                        normalize_place(place["name"]),
                        normalize_place(place.get("target") or ""),
                        normalize_place(place.get("query") or ""),
                    }
                    or place_matches(item_names[0], place["name"])
                ]
            elif len(item_names) == len(title_names) == 1 and not re.search(r"[（(][^()（）]{1,16}段[）)]$", item.title):
                exact = [place for place in ordered_evidence if normalize_place(item_names[0]) in {
                    normalize_place(place["target"]), normalize_place(place["query"]), normalize_place(place["name"]),
                }]
                if exact:
                    ordered_evidence = exact
            for place in ordered_evidence:
                if place["city"] and _city_key(place["city"]) != expected_city_key:
                    continue
                if not (
                    any(
                        _venue_branch_matches(name, place["name"])
                        and (
                            place_matches(name, place["target"])
                            or place_matches(name, place["name"])
                        )
                        for name in item_names
                    )
                    or len(item_names) == 1
                    and len(title_names) == 1
                    and _venue_branch_matches(item_names[0], place["name"])
                    and place_matches(item.title, place["query"])
                ):
                    continue
                record = resolved.setdefault(
                    place["id"],
                    MapPlace(
                        id=place["id"],
                        name=place["name"],
                        query_name=place["target"],
                        geo=Geo(**place["geo"]),
                        coordinate_system=place.get("coordinate_system", "GCJ-02"),
                        poi_id=place["poi_id"],
                        source=Source(
                            kind="tool",
                            tool="data__amap_geocode",
                            retrieved_at=place["retrieved_at"],
                            evidence_id=place["evidence_id"],
                        ),
                    ),
                )
                if day_index not in record.day_indexes:
                    record.day_indexes.append(day_index)
                if (
                    item.kind.casefold() in {"stay", "hotel", "lodging"}
                    and day_index + 1 < len(itinerary.days)
                    and (day_index + 1) not in record.day_indexes
                ):
                    record.day_indexes.append(day_index + 1)
                if record.id not in item.place_ids:
                    item.place_ids.append(record.id)
            if (
                len(item.place_ids) == 1
                and len(item_names) == 1
            ):
                item.geo = resolved[item.place_ids[0]].geo
    for day in itinerary.days:
        for item in day.items:
            names = {name for name, _ in identities(item) if name}
            if len(names) <= 1 or len(item.place_ids) >= len(names):
                continue
            note = (
                f"活动「{item.title}」包含多个地点；本次只定位并核验了其中 "
                f"{len(item.place_ids)} 个，其余地点坐标待核验，地图只显示已核验点位。"
            )
            if note not in itinerary.unconfirmed:
                itinerary.unconfirmed.append(note)
    for place in evidence:
        matching_coverage = [
            requirement
            for requirement in itinerary.transport_coverage
            if any(
                place_matches(name, place["target"])
                or place_matches(name, place["query"])
                or place_matches(name, place["name"])
                for name in (requirement.from_name, requirement.to_name)
                if name not in unresolved_group_names
            )
        ]
        matching_transport = any(
            (
                leg.from_name not in unresolved_group_names
                and (
                    place_matches(leg.from_name, place["target"])
                    or place_matches(leg.from_name, place["query"])
                )
            )
            or (
                leg.to_name not in unresolved_group_names
                and (
                    place_matches(leg.to_name, place["target"])
                    or place_matches(leg.to_name, place["query"])
                )
            )
            for leg in itinerary.transport
        )
        if _city_key(place["city"]) in allowed_city_keys and (matching_transport or matching_coverage):
            resolved.setdefault(
                place["id"],
                MapPlace(
                    id=place["id"],
                    name=place["name"],
                    query_name=place["target"],
                    geo=Geo(**place["geo"]),
                    coordinate_system=place.get("coordinate_system", "GCJ-02"),
                    poi_id=place["poi_id"],
                    day_indexes=list(dict.fromkeys(
                        [requirement.day_index for requirement in matching_coverage]
                        or [0, max(0, len(itinerary.days) - 1)]
                    )),
                    source=Source(
                        kind="tool",
                        tool="data__amap_geocode",
                        retrieved_at=place["retrieved_at"],
                        evidence_id=place["evidence_id"],
                    ),
                ),
            )
    itinerary.map_places = list(resolved.values())
    pending_names = []
    for day in itinerary.days:
        for item in day.items:
            item_names = [name for name, _ in identities(item)]
            unresolved_groups = unresolved_group_activity_places(
                item.title, item.kind
            )
            if unresolved_groups:
                pending_names.extend(unresolved_groups)
                continue
            for name in item_names:
                if not queryable_place(name) or any(
                    place["id"] in resolved
                    and _venue_branch_matches(name, place["name"])
                    and (
                        place_matches(name, place["query"])
                        or place_matches(name, place["target"])
                        or place_matches(name, place["name"])
                    )
                    for place in evidence
                ):
                    continue
                pending_names.append(name)
    def resolved_coordinate_note(note: str) -> bool:
        match = (re.fullmatch(r"(?:具体)?景点坐标[（(]([^（）()]+)[）)](?:尚)?未核验[，,；;]\s*geo\s*填\s*null[。.]?", note)
                 or re.fullmatch(r"([^。；;]+?)(?:精确)?坐标地图工具未返回唯一结果[，,]\s*geo\s*填\s*null[。.]?", note))
        if not match:
            return False
        names = [name.strip() for name in re.split(r"[、，,]", match[1]) if name.strip()]
        return bool(names) and all(
            any(place_name_matches(name, place.name) or place_name_matches(name, place.query_name or "")
                for place in resolved.values())
            for name in names
        )

    itinerary.unconfirmed = [note for note in itinerary.unconfirmed if not resolved_coordinate_note(note)]
    _drop_dangling_place_ids(itinerary)
    itinerary.map_pending = list(dict.fromkeys(pending_names))
    _rebuild_place_coverage(itinerary, requested_names, evidence)
    return evidence


def _rebuild_place_coverage(
    itinerary: Itinerary, requested_names: list[str], evidence: list[dict[str, Any]],
) -> None:
    verified_names = list(
        dict.fromkeys(
            name
            for place in evidence
            for name in (place.get("name"), place.get("target"), place.get("query"))
            if isinstance(name, str) and name.strip()
        )
    )
    valid_ids = {place["id"]: place["evidence_id"] for place in evidence}
    places = [place for place in itinerary.map_places if valid_ids.get(place.id) == place.source.evidence_id]
    ledger: dict[tuple[str, str | None], PlaceCoverage] = {}

    def include(name: str, parent: str | None, day_index: int | None) -> None:
        key = name, parent
        row = ledger.setdefault(key, PlaceCoverage(
            name=name, parent_name=parent,
            required=any(place_identity_matches(wanted, name) for wanted in requested_names),
        ))
        if day_index is not None and day_index not in row.day_indexes:
            row.day_indexes.append(day_index)
        matches = [place for place in places if any(
            place_identity_matches(name, value) for value in (place.name, place.query_name or "") if value
        )]
        if len(matches) == 1:
            row.status, row.place_id = "verified", matches[0].id

    for day_index, day in enumerate(itinerary.days):
        for item in day.items:
            for name, parent in activity_place_identities(item.title, item.kind, requested_names, verified_names):
                include(name, parent, day_index)
    for wanted in requested_names:
        if not any(place_identity_matches(wanted, row.name) for row in ledger.values()):
            include(wanted, None, None)
    itinerary.place_coverage = list(ledger.values())


def _drop_dangling_place_ids(itinerary: Itinerary) -> None:
    """丢掉活动里指向不存在地图点的 place_id，并把该活动退回待定位。

    这些 id 来自历史保存或跨版本写入，前端会指向空点位。
    """
    known_ids = {place.id for place in itinerary.map_places}
    for day in itinerary.days:
        for item in day.items:
            if not item.place_ids:
                continue
            kept = [place_id for place_id in item.place_ids if place_id in known_ids]
            if len(kept) == len(item.place_ids):
                continue
            item.place_ids = kept
            if not kept:
                item.geo = None


def _mention_index(title: str, place: dict[str, Any]) -> int:
    normalized = normalize_place(title)
    names = [
        place["target"],
        place["name"],
        *_ALIASES.get(place["target"], ()),
        place["query"],
    ]
    indexes = [normalized.find(normalize_place(name)) for name in names]
    return min((index for index in indexes if index >= 0), default=len(normalized))
