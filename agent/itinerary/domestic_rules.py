"""Domestic holiday calendar, peak-season sensing, and top must-book venue rules."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any

from agent.itinerary.time_slots import shanghai_tz

# Exact statutory holiday ranges (mainland China, 2026-2027) for peak-flow and museum holiday-exception checks.
CN_HOLIDAYS_2026_2027: tuple[tuple[str, str, str], ...] = (
    # 2026
    ("元旦", "2026-01-01", "2026-01-03"),
    ("春节", "2026-02-15", "2026-02-23"),
    ("清明节", "2026-04-04", "2026-04-06"),
    ("劳动节", "2026-05-01", "2026-05-05"),
    ("端午节", "2026-06-19", "2026-06-21"),
    ("中秋节", "2026-09-25", "2026-09-27"),
    ("国庆节", "2026-10-01", "2026-10-07"),
    # 2027
    ("元旦", "2027-01-01", "2027-01-03"),
    ("春节", "2027-02-05", "2027-02-11"),
    ("清明节", "2027-04-03", "2027-04-05"),
    ("劳动节", "2027-05-01", "2027-05-05"),
    ("端午节", "2027-06-09", "2027-06-11"),
    ("中秋节", "2027-09-15", "2027-09-17"),
    ("国庆节", "2027-10-01", "2027-10-07"),
)

# Statutory compensatory workdays (weekend dates adjusted to workdays).
CN_WORKDAY_ADJUSTMENTS_2026_2027: dict[str, str] = {
    "2026-01-04": "元旦调休上班",
    "2026-02-14": "春节调休上班",
    "2026-02-28": "春节调休上班",
    "2026-05-09": "劳动节调休上班",
    "2026-09-20": "国庆调休上班",
    "2026-10-10": "国庆调休上班",
    "2027-02-13": "春节调休上班",
    "2027-05-08": "劳动节调休上班",
    "2027-09-26": "国庆调休上班",
    "2027-10-09": "国庆调休上班",
}

_HOLIDAY_RANGES = [
    (name, date.fromisoformat(s), date.fromisoformat(e))
    for name, s, e in CN_HOLIDAYS_2026_2027
]


def _holiday_name_for_date(d: date) -> str | None:
    for name, start_d, end_d in _HOLIDAY_RANGES:
        if start_d <= d <= end_d:
            return name
    if d.year < 2026 or d.year > 2027:
        for name, start_md, end_md in (
            ("元旦", (1, 1), (1, 3)),
            ("清明节", (4, 4), (4, 6)),
            ("劳动节", (5, 1), (5, 5)),
            ("国庆节", (10, 1), (10, 7)),
        ):
            if start_md <= (d.month, d.day) <= end_md:
                return name
    return None


def inspect_travel_dates(
    start_date: str | None,
    days: int | None = None,
    *,
    day_dates: list[str] | None = None,
) -> dict[str, Any]:
    """Detect domestic statutory holidays, workday adjustments, and crowd intensity."""
    dates: list[date] = []
    for raw in day_dates or []:
        try:
            dates.append(date.fromisoformat(str(raw).strip()))
        except ValueError:
            continue
    if not dates and start_date:
        try:
            sd = date.fromisoformat(str(start_date).strip())
            span = max(1, min(14, int(days or 1)))
            dates = [sd + timedelta(days=idx) for idx in range(span)]
        except ValueError:
            dates = []
    if not dates:
        return {
            "peak_level": "normal",
            "holidays": [],
            "workday_adjustments": [],
            "crowd_tips": [],
            "summary": "",
        }

    holidays_hit: list[dict[str, str]] = []
    seen_holidays: set[str] = set()
    adjustments: list[dict[str, str]] = []
    has_weekend = False
    for d in dates:
        h_name = _holiday_name_for_date(d)
        if h_name and h_name not in seen_holidays:
            seen_holidays.add(h_name)
            holidays_hit.append({"name": h_name, "date": d.isoformat()})
        iso = d.isoformat()
        if iso in CN_WORKDAY_ADJUSTMENTS_2026_2027:
            adjustments.append({"date": iso, "note": CN_WORKDAY_ADJUSTMENTS_2026_2027[iso]})
        elif d.weekday() >= 5 and h_name is None:
            has_weekend = True

    in_summer_winter = any(d.month in (7, 8) or (d.month == 2 and d.day <= 25) for d in dates)
    if holidays_hit:
        peak_level = "holiday"
        names = "、".join(h["name"] for h in holidays_hit)
        tips = [
            f"行程涵盖中国法定节假日（{names}）：热门景区、博物馆及高铁极易约满/售罄。",
            "建议热门场馆（故宫/国博/苏博/三星堆等）卡放票日历首秒抢票，并将核心景区排在 08:30 前入园以避开大客流。",
            "节假日酒店及机票波动明显，建议优先锁定可退改房源。",
        ]
        summary = f"节假日高峰（{names}）：务必提前锁定门票与车次，建议早入园错峰。"
    elif in_summer_winter:
        peak_level = "peak_season"
        tips = [
            "处于寒暑假亲子旺季：顶流博物馆与动物园/乐园预约名额紧张，建议至少按提前窗口守时预约。",
        ]
        summary = "寒暑假旅游旺季：热门场馆与亲子景点建议卡点预约并尽量上午入园。"
    elif has_weekend:
        peak_level = "weekend"
        tips = [
            "行程含常规周末：午后热门街区与餐厅易排队，建议正餐错峰半小时并提前线上取号。",
        ]
        summary = "含周末出行：热门商圈与餐饮午晚高峰建议错峰或提前线上取号。"
    else:
        peak_level = "normal"
        tips = []
        summary = "常规工作日出行，景区客流与交通压力相对平稳；注意部分文博场馆周一常规闭馆。"

    if adjustments:
        tips.append(
            "注意调休工作日：" + "、".join(f"{a['date']}({a['note']})" for a in adjustments) + "，通勤高峰路面较拥堵。"
        )
    return {
        "peak_level": peak_level,
        "holidays": holidays_hit,
        "workday_adjustments": adjustments,
        "crowd_tips": tips,
        "summary": summary,
    }


DOMESTIC_BOOKING_RULES: tuple[dict[str, Any], ...] = (
    # 北京
    {"id": "gugong", "name": "故宫博物院", "aliases": ("故宫博物院", "故宫"), "cities": ("北京",), "advance_days": 7, "release_time": "20:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "故宫博物院小程序/官网"},
    {"id": "national_museum", "name": "中国国家博物馆", "aliases": ("中国国家博物馆", "国家博物馆", "国博"), "cities": ("北京",), "advance_days": 7, "release_time": "17:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "国家博物馆公众号/小程序"},
    {"id": "tiananmen", "name": "天安门广场", "aliases": ("天安门广场", "天安门升旗", "毛主席纪念堂"), "cities": ("北京",), "advance_days": 9, "release_time": "12:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "天安门广场预约服务小程序"},
    {"id": "gongwangfu", "name": "恭王府", "aliases": ("恭王府", "恭王府博物馆"), "cities": ("北京",), "advance_days": 10, "release_time": "20:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "恭王府小程序/公众号"},
    {"id": "yiheyuan", "name": "颐和园", "aliases": ("颐和园",), "cities": ("北京",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "颐和园公众号"},
    {"id": "tiantan", "name": "天坛公园", "aliases": ("天坛公园", "天坛"), "cities": ("北京",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "天坛公园官方小程序"},
    {"id": "universal_bj", "name": "北京环球度假区", "aliases": ("环球影城", "北京环球"), "cities": ("北京",), "advance_days": 14, "release_time": "10:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "北京环球度假区 App"},
    # 西安
    {"id": "shanlibo", "name": "陕西历史博物馆", "aliases": ("陕西历史博物馆", "陕历博"), "cities": ("西安",), "advance_days": 5, "release_time": "17:00", "closed_weekdays": (0,), "closed_winter_only": True, "holidays_excepted": True, "channel": "陕西历史博物馆公众号"},
    {"id": "bingmayong", "name": "秦始皇帝陵博物院（兵马俑）", "aliases": ("兵马俑", "秦始皇帝陵", "秦始皇兵马俑"), "cities": ("西安",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "秦始皇帝陵博物院公众号"},
    {"id": "changhenge", "name": "长恨歌演出/华清宫", "aliases": ("长恨歌", "华清宫"), "cities": ("西安",), "advance_days": 10, "release_time": "09:30", "closed_weekdays": (), "holidays_excepted": False, "channel": "华清宫官方小程序"},
    # 苏州 / 南京 / 杭州 / 上海
    {"id": "suzhou_museum", "name": "苏州博物馆（本馆）", "aliases": ("苏州博物馆", "苏博"), "cities": ("苏州",), "advance_days": 7, "release_time": "08:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "苏州博物馆全预约小程序"},
    {"id": "zhuozhengyuan", "name": "拙政园", "aliases": ("拙政园",), "cities": ("苏州",), "advance_days": 7, "release_time": "00:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "君到苏州/苏园旅游"},
    {"id": "shizilin", "name": "狮子林", "aliases": ("狮子林",), "cities": ("苏州",), "advance_days": 7, "release_time": "00:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "君到苏州/苏园旅游"},
    {"id": "nanjing_museum", "name": "南京博物院", "aliases": ("南京博物院", "南博"), "cities": ("南京",), "advance_days": 7, "release_time": "18:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "南京博物院小程序"},
    {"id": "nanjing_memorial", "name": "侵华日军南京大屠杀遇难同胞纪念馆", "aliases": ("大屠杀遇难同胞纪念馆", "南京大屠杀纪念馆", "侵华日军南京大屠杀"), "cities": ("南京",), "advance_days": 7, "release_time": "08:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "纪念馆官方小程序"},
    {"id": "zongtongfu", "name": "南京总统府", "aliases": ("南京总统府", "总统府"), "cities": ("南京",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "莫愁旅游/总统府官网"},
    {"id": "lingyinsi", "name": "灵隐寺（飞来峰）", "aliases": ("灵隐寺", "飞来峰"), "cities": ("杭州",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "西湖旅游/掌上西湖"},
    {"id": "zhejiang_museum", "name": "浙江省博物馆（之江馆）", "aliases": ("浙江省博物馆", "浙博"), "cities": ("杭州",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "浙江省博物馆公众号"},
    {"id": "shanghai_museum_east", "name": "上海博物馆东馆", "aliases": ("上海博物馆东馆", "上海博物馆（东馆）", "上海博物馆(东馆)", "上博东馆"), "cities": ("上海",), "advance_days": 7, "release_time": "12:00", "closed_weekdays": (1,), "holidays_excepted": True, "channel": "上海博物馆小程序"},
    {"id": "shanghai_museum_west", "name": "上海博物馆（人民广场馆）", "aliases": ("上海博物馆", "上博"), "cities": ("上海",), "advance_days": 7, "release_time": "12:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "上海博物馆小程序"},
    {"id": "shanghai_astronomy", "name": "上海天文馆", "aliases": ("上海天文馆",), "cities": ("上海",), "advance_days": 3, "release_time": "09:30", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "上海天文馆公众号/随申办"},
    {"id": "shanghai_disney", "name": "上海迪士尼度假区", "aliases": ("迪士尼", "上海迪士尼"), "cities": ("上海",), "advance_days": 14, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "上海迪士尼 App/小程序"},
    # 成都 / 重庆 / 西南
    {"id": "sanxingdui", "name": "三星堆博物馆", "aliases": ("三星堆", "三星堆博物馆"), "cities": ("成都", "德阳", "广汉"), "advance_days": 5, "release_time": "20:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "三星堆博物馆公众号/小程序"},
    {"id": "panda_base", "name": "成都大熊猫繁育研究基地", "aliases": ("大熊猫基地", "大熊猫繁育研究基地", "熊猫基地", "熊猫谷"), "cities": ("成都", "都江堰"), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "成都大熊猫繁育研究基地公众号"},
    {"id": "dufu_caotang", "name": "杜甫草堂", "aliases": ("杜甫草堂",), "cities": ("成都",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "成都杜甫草堂公众号"},
    {"id": "wuhou_shrine", "name": "成都武侯祠博物馆", "aliases": ("武侯祠", "成都武侯祠", "武侯祠博物馆"), "cities": ("成都",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "成都武侯祠博物馆公众号"},
    {"id": "jiuzhaigou", "name": "九寨沟景区", "aliases": ("九寨沟",), "cities": ("九寨沟", "阿坝", "成都"), "advance_days": 14, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "阿坝旅游网/九寨沟小程序"},
    {"id": "sanxia_museum", "name": "重庆中国三峡博物馆", "aliases": ("三峡博物馆", "重庆中国三峡博物馆"), "cities": ("重庆",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "重庆中国三峡博物馆公众号"},
    # 西北 / 西藏 / 华中 / 华南 / 东南
    {"id": "mogao", "name": "敦煌莫高窟", "aliases": ("莫高窟", "敦煌莫高窟"), "cities": ("敦煌", "酒泉"), "advance_days": 30, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "莫高窟参观预约网/小程序（提前30天抢A类票）"},
    {"id": "potala", "name": "布达拉宫", "aliases": ("布达拉宫",), "cities": ("拉萨",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "布达拉宫官方预约小程序"},
    {"id": "hunan_museum", "name": "湖南博物院", "aliases": ("湖南博物院", "湖南省博物馆", "马王堆"), "cities": ("长沙",), "advance_days": 7, "release_time": "20:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "湖南博物院公众号"},
    {"id": "yuelu_academy", "name": "岳麓书院", "aliases": ("岳麓书院",), "cities": ("长沙",), "advance_days": 3, "release_time": "08:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "岳麓书院公众号"},
    {"id": "longmen", "name": "龙门石窟", "aliases": ("龙门石窟",), "cities": ("洛阳",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "龙门石窟公众号"},
    {"id": "luoyang_museum", "name": "洛阳博物馆", "aliases": ("洛阳博物馆",), "cities": ("洛阳",), "advance_days": 3, "release_time": "09:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "洛阳博物馆公众号"},
    {"id": "guangdong_museum", "name": "广东省博物馆", "aliases": ("广东省博物馆", "粤博"), "cities": ("广州",), "advance_days": 7, "release_time": "22:00", "closed_weekdays": (0,), "holidays_excepted": True, "channel": "广东省博物馆公众号"},
    {"id": "gulangyu", "name": "鼓浪屿轮渡船票", "aliases": ("鼓浪屿", "三丘田码头", "东渡邮轮码头"), "cities": ("厦门", "鼓浪屿"), "advance_days": 10, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "屿见厦门小程序"},
    {"id": "huangshan", "name": "黄山风景区", "aliases": ("黄山风景区", "黄山"), "cities": ("黄山",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "黄山旅游官方平台"},
    {"id": "zhangjiajie", "name": "张家界国家森林公园", "aliases": ("张家界国家森林公园", "天门山", "武陵源"), "cities": ("张家界",), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "张家界一机游小程序"},
    {"id": "taishan", "name": "泰山风景区", "aliases": ("泰山", "泰山风景区"), "cities": ("泰安", "泰山"), "advance_days": 7, "release_time": "09:00", "closed_weekdays": (), "holidays_excepted": False, "channel": "泰山景区公众号"},
)


_KNOWN_RULE_CITIES: tuple[str, ...] = tuple(
    sorted(
        {city for rule in DOMESTIC_BOOKING_RULES for city in rule["cities"]},
        key=len,
        reverse=True,
    )
)


_NON_CITY_SUFFIX_RE = re.compile(
    r"^(?:路|街|大道|大街|巷|弄|胡同|桥|广场|地铁站|茶餐厅|餐厅|饭店|菜馆|餐馆|酒店|宾馆|民宿|烤鸭|拉面|火锅)"
)
_FOREIGN_DISNEY_RE = re.compile(r"(?:香港|东京|巴黎|加州|奥兰多)迪士尼")


def _mentions_city_name(text: str, city: str) -> bool:
    if not text or not city:
        return False
    idx = 0
    while True:
        pos = text.find(city, idx)
        if pos < 0:
            return False
        after = text[pos + len(city):]
        if not _NON_CITY_SUFFIX_RE.match(after):
            return True
        idx = pos + len(city)


def _extract_leg_city(leg: dict[str, Any], city_key: str, endpoint_key: str) -> str:
    raw = str(leg.get(city_key) or "").strip()
    if raw:
        return raw.removesuffix("市")
    endpoint = str(leg.get(endpoint_key) or "").strip()
    if not endpoint:
        return ""
    for city in _KNOWN_RULE_CITIES:
        if _mentions_city_name(endpoint, city):
            return city
    from agent.planning.intent import CITY_RE

    m = CITY_RE.search(endpoint)
    return m.group(0).removesuffix("市") if m else ""


def _infer_day_city(
    itinerary: dict[str, Any],
    day_idx: int,
    day: dict[str, Any],
    default_city: str,
) -> str:
    explicit = str(day.get("city") or "").strip()
    if explicit:
        return explicit
    day_text = " ".join(
        str(day.get(k) or "") for k in ("city_hint", "area", "location", "title", "theme")
    )
    for city in _KNOWN_RULE_CITIES:
        if _mentions_city_name(day_text, city):
            return city
    req = itinerary.get("request_summary") if isinstance(itinerary.get("request_summary"), dict) else {}
    origin_short = str(req.get("origin") or "").strip().removesuffix("市")
    for leg in reversed(itinerary.get("transport") or []):
        if not isinstance(leg, dict):
            continue
        leg_day = leg.get("day_index")
        if isinstance(leg_day, int) and leg_day <= day_idx:
            to_city = _extract_leg_city(leg, "to_city", "to_name")
            if to_city and to_city.removesuffix("市") != origin_short:
                return to_city
    return default_city


def _alias_matches_booking_title(alias: str, title: str) -> bool:
    if alias == "迪士尼" and _FOREIGN_DISNEY_RE.search(title):
        return False
    pos = title.find(alias)
    if pos < 0:
        return False
    after = title[pos + len(alias):]
    if _NON_CITY_SUFFIX_RE.match(after):
        return False
    if alias.endswith(("广场", "观景台")):
        return True
    return not re.search(rf"{re.escape(alias)}(?:[（(][^）)]*[）)])?(?:广场|外景|观景台)", title)


def _title_mentions_other_city(title: str, rule_cities: tuple[str, ...]) -> bool:
    for region in ("香港", "澳门", "台北", "高雄", "台湾", "东京", "大阪", "巴黎"):
        if region in title and region not in rule_cities:
            return True
    for known in _KNOWN_RULE_CITIES:
        if known not in rule_cities and _mentions_city_name(title, known):
            return True
    return False


def _match_booking_rule(title: str, city_hint: str) -> dict[str, Any] | None:
    if not title or re.search(r"附近|周边|外观|路过|外部", title):
        return None
    city_short = (city_hint or "").removesuffix("市")
    city_matches = [
        rule
        for rule in DOMESTIC_BOOKING_RULES
        if any(_alias_matches_booking_title(alias, title) for alias in rule["aliases"])
        and (not city_short or any(c in city_short or city_short in c for c in rule["cities"]))
        and not _title_mentions_other_city(title, rule["cities"])
    ]
    if city_matches:
        # Prefer longest alias (e.g. "上海博物馆东馆" over "上海博物馆")
        return max(city_matches, key=lambda r: max(len(a) for a in r["aliases"]))
    if not city_short:
        any_city = [
            rule
            for rule in DOMESTIC_BOOKING_RULES
            if any(_alias_matches_booking_title(alias, title) for alias in rule["aliases"])
            and not _title_mentions_other_city(title, rule["cities"])
        ]
        if any_city:
            return max(any_city, key=lambda r: max(len(a) for a in r["aliases"]))
        return None
    explicit_city_matches = [
        rule
        for rule in DOMESTIC_BOOKING_RULES
        if any(_alias_matches_booking_title(alias, title) for alias in rule["aliases"])
        and any(_mentions_city_name(title, c) for c in rule["cities"])
        and not _title_mentions_other_city(title, rule["cities"])
    ]
    if explicit_city_matches:
        return max(explicit_city_matches, key=lambda r: max(len(a) for a in r["aliases"]))
    return None


def _collect_trip_cities(itinerary: dict[str, Any], default_city: str) -> list[str]:
    found: list[str] = []
    texts: list[str] = [
        default_city,
        str(itinerary.get("destination") or ""),
    ]
    for day in itinerary.get("days") or []:
        if isinstance(day, dict):
            texts.extend(
                str(day.get(k) or "") for k in ("city", "city_hint", "area", "location", "title", "theme")
            )
            for item in day.get("items") or []:
                if isinstance(item, dict) and item.get("city"):
                    texts.append(str(item["city"]))
    req = itinerary.get("request_summary") if isinstance(itinerary.get("request_summary"), dict) else {}
    origin_short = str(req.get("origin") or "").strip().removesuffix("市")
    for leg in itinerary.get("transport") or []:
        if isinstance(leg, dict):
            for city_key, endpoint_key in (("to_city", "to_name"), ("from_city", "from_name")):
                val = _extract_leg_city(leg, city_key, endpoint_key)
                if val and val.removesuffix("市") != origin_short:
                    texts.append(val)
    combined = " ".join(texts)
    for city in _KNOWN_RULE_CITIES:
        if _mentions_city_name(combined, city) and city not in found:
            found.append(city)
    return found


def collect_booking_alerts(
    itinerary: dict[str, Any],
    *,
    today: date | None = None,
) -> list[dict[str, Any]]:
    """Scan itinerary items for advance ticket release schedules and closure risks."""
    ref_today = today or datetime.now(shanghai_tz()).date()
    req = itinerary.get("request_summary") if isinstance(itinerary.get("request_summary"), dict) else {}
    default_city = str(req.get("destination") or itinerary.get("destination") or "").strip()
    trip_cities = _collect_trip_cities(itinerary, default_city)
    seen_ids: set[str] = set()
    alerts: list[dict[str, Any]] = []

    for day_idx, day in enumerate(itinerary.get("days") or []):
        if not isinstance(day, dict):
            continue
        raw_date = str(day.get("date") or "").strip()
        try:
            visit_date = date.fromisoformat(raw_date)
        except ValueError:
            visit_date = None
        day_city = _infer_day_city(itinerary, day_idx, day, default_city)
        for item in day.get("items") or []:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind") or "attraction").lower()
            if kind in {"transport", "stay", "hotel", "lodging", "rest"}:
                continue
            title = str(item.get("title") or "").strip()
            item_city = str(item.get("city") or "").strip() or day_city
            for known_city in _KNOWN_RULE_CITIES:
                if _mentions_city_name(title, known_city):
                    item_city = known_city
                    break
            candidate_cities = list(dict.fromkeys([c for c in (item_city, day_city, *trip_cities) if c]))
            rule = None
            for cand_city in candidate_cities:
                rule = _match_booking_rule(title, cand_city)
                if rule is not None:
                    break
            if rule is None and not candidate_cities:
                rule = _match_booking_rule(title, "")
            if rule is None:
                continue
            dedup_key = f"{rule['id']}:{visit_date.isoformat() if visit_date else day_idx}"
            if dedup_key in seen_ids:
                continue
            seen_ids.add(dedup_key)

            advance_days = int(rule["advance_days"])
            release_time = str(rule["release_time"])
            book_on_date = (visit_date - timedelta(days=advance_days)) if visit_date else None
            days_until_release = (book_on_date - ref_today).days if book_on_date else None
            is_holiday = bool(visit_date and _holiday_name_for_date(visit_date))
            closed_weekdays = tuple(rule.get("closed_weekdays") or ())
            winter_applies = (
                not rule.get("closed_winter_only")
                or (
                    visit_date is not None
                    and ((visit_date.month, visit_date.day) >= (11, 15) or (visit_date.month, visit_date.day) <= (3, 14))
                )
            )
            closed_conflict = bool(
                visit_date
                and winter_applies
                and visit_date.weekday() in closed_weekdays
                and not (is_holiday and rule.get("holidays_excepted"))
            )
            urgent = bool(
                closed_conflict
                or (days_until_release is not None and days_until_release <= 2)
            )
            if closed_conflict:
                status_label = "闭馆冲突"
            elif days_until_release is not None and days_until_release < 0:
                status_label = "已开抢（立即查看余票）"
            elif days_until_release is not None and days_until_release == 0:
                status_label = f"今日 {release_time} 开抢"
            elif days_until_release is not None and days_until_release <= 2:
                status_label = f"{days_until_release} 天后开抢"
            elif book_on_date:
                status_label = f"{book_on_date.isoformat()} {release_time} 放票"
            else:
                status_label = f"提前 {advance_days} 天放票"

            alerts.append({
                "id": rule["id"],
                "name": rule["name"],
                "day_index": day_idx,
                "visit_date": visit_date.isoformat() if visit_date else raw_date,
                "advance_days": advance_days,
                "release_time": release_time,
                "book_on_date": book_on_date.isoformat() if book_on_date else None,
                "days_until_release": days_until_release,
                "urgent": urgent,
                "closed_conflict": closed_conflict,
                "status_label": status_label,
                "channel": rule["channel"],
            })
    alerts.sort(
        key=lambda row: (
            0 if row["closed_conflict"] else 1,
            row["days_until_release"] if row["days_until_release"] is not None else 999,
            row["day_index"],
        )
    )
    return alerts
