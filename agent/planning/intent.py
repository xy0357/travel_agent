"""从用户输入解析目的地、日期、人数、预算与偏好。"""

import json
import random
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from agent.itinerary.time_slots import shanghai_tz
from agent.planning.messages import is_user_request

CITY_RE = re.compile(
    r"(北京|上海|广州|深圳|香港|澳门|杭州|苏州|南京|成都|重庆|西安|厦门|青岛|武汉|长沙|"
    r"昆明|南宁|香格里拉|三亚|大理|丽江|桂林|张家界|黄山|九寨沟|恩施|洛阳|开封|"
    r"大同|景德镇|泉州|北海|珠海|威海|烟台|汕头|乌鲁木齐|喀什|伊宁|阿勒泰|吐鲁番|克拉玛依|"
    r"库尔勒|哈密|昌吉|伊犁|塔城|博乐|阿克苏|石河子|和田|"
    r"拉萨|林芝|日喀则|西双版纳|景洪|腾冲|稻城|呼伦贝尔|海拉尔|满洲里|漠河|"
    r"东京|大阪|京都|北海道|冲绳|福冈|名古屋|奈良|神户|札幌|"
    r"首尔|济州岛|釜山|曼谷|普吉岛|清迈|芭提雅|新加坡|吉隆坡|槟城|"
    r"巴厘岛|胡志明市|河内|岘港|悉尼|墨尔本|奥克兰|"
    r"巴黎|伦敦|罗马|米兰|威尼斯|佛罗伦萨|瑞士|苏黎世|巴塞罗那|马德里|柏林|慕尼黑|维也纳|阿姆斯特丹|布拉格|"
    r"纽约|洛杉矶|旧金山|西雅图|温哥华|多伦多|迪拜|马尔代夫)"
)

_OVERSEAS_DESTINATIONS: frozenset[str] = frozenset({
    "东京", "大阪", "京都", "北海道", "冲绳", "福冈", "名古屋", "奈良", "神户", "札幌",
    "首尔", "济州岛", "釜山", "曼谷", "普吉岛", "清迈", "芭提雅", "新加坡", "吉隆坡", "槟城",
    "巴厘岛", "胡志明市", "河内", "岘港", "悉尼", "墨尔本", "奥克兰",
    "巴黎", "伦敦", "罗马", "米兰", "威尼斯", "佛罗伦萨", "瑞士", "苏黎世", "巴塞罗那",
    "马德里", "柏林", "慕尼黑", "维也纳", "阿姆斯特丹", "布拉格",
    "纽约", "洛杉矶", "旧金山", "西雅图", "温哥华", "多伦多", "迪拜", "马尔代夫",
    "日本", "韩国", "泰国", "马来西亚", "印尼", "印度尼西亚", "越南",
    "澳大利亚", "澳洲", "新西兰", "法国", "英国", "意大利", "西班牙",
    "德国", "奥地利", "荷兰", "捷克", "美国", "加拿大", "阿联酋",
    "欧洲", "东南亚", "北美",
})


def is_overseas_destination(destination: str | None) -> bool:
    """Return True for international destinations where mainland 12306 rail does not apply."""
    text = str(destination or "").strip()
    if not text:
        return False
    return text in _OVERSEAS_DESTINATIONS or any(place in text for place in _OVERSEAS_DESTINATIONS)


_DOMESTIC_FLIGHT_DESTINATIONS: frozenset[str] = frozenset({
    "拉萨", "林芝", "日喀则", "阿里", "昌都",
    "三亚", "海口", "琼海", "万宁", "陵水",
    "乌鲁木齐", "喀什", "伊宁", "阿勒泰", "吐鲁番", "库尔勒", "克拉玛依",
    "西双版纳", "景洪", "香格里拉", "腾冲", "稻城",
    "呼伦贝尔", "海拉尔", "满洲里", "漠河",
})

_SAME_REGION_RAIL_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"海口", "三亚", "琼海", "万宁", "陵水"}),
    frozenset({"拉萨", "林芝", "日喀则"}),
    frozenset({"乌鲁木齐", "吐鲁番", "库尔勒", "克拉玛依", "伊宁", "喀什", "阿勒泰"}),
    frozenset({"昆明", "大理", "丽江", "西双版纳", "景洪", "香格里拉", "腾冲"}),
)


def is_domestic_flight_preferred(
    origin: str | None,
    destination: str | None,
    query: str = "",
) -> bool:
    """Return True for mainland plateau, island, or >=1600km routes best served by flights."""
    orig = str(origin or "").strip().removesuffix("市")
    dest = str(destination or "").strip().removesuffix("市")
    if not orig or not dest or orig == dest:
        return False
    if re.search(r"高铁|动车|火车|卧铺|车票|12306|铁路", query or "") or is_self_drive_request(query):
        return False
    if orig in _DOMESTIC_FLIGHT_DESTINATIONS or dest in _DOMESTIC_FLIGHT_DESTINATIONS:
        return not any(orig in group and dest in group for group in _SAME_REGION_RAIL_GROUPS)
    from agent.itinerary.transport_compare import _CITY_COORDS, _haversine_km

    c_orig = _CITY_COORDS.get(orig)
    c_dest = _CITY_COORDS.get(dest)
    return bool(c_orig and c_dest and _haversine_km(c_orig, c_dest) >= 1600.0)

def _domestic_place_names() -> tuple[dict[str, tuple[str, ...]], set[str]]:
    from agent.paths import resource_root

    catalog = Path(resource_root()) / "web" / "src" / "data" / "china-regions.json"
    regions = json.loads(catalog.read_text(encoding="utf-8"))
    broad = {}
    cities = set()
    for region in regions:
        name = region["name"]
        if name.endswith(("省", "自治区")):
            options = tuple(city["name"].removesuffix("市") for city in region["cities"])
            broad[name] = broad[re.sub(r"(?:壮族|回族|维吾尔)?自治区$|省$", "", name)] = options
        for city in region["cities"]:
            name = city["name"]
            cities.update((name, re.sub(r"市$|地区$", "", name)))
    return broad, cities


_BROAD_DESTINATIONS, _DOMESTIC_CITIES = _domestic_place_names()
_EXTRA_DOMESTIC_CITIES = frozenset({
    "香格里拉", "大理", "九寨沟", "恩施", "伊宁", "库尔勒", "昌吉", "伊犁", "博乐",
})
_NON_MAINLAND_CITIES = frozenset({
    "香港", "澳门", "台北", "高雄", "台中", "台南", "新北", "桃园", "新竹", "嘉义", "基隆",
})
_MAINLAND_CITY_NAMES = sorted(
    (_DOMESTIC_CITIES | _EXTRA_DOMESTIC_CITIES) - _NON_MAINLAND_CITIES - set(_BROAD_DESTINATIONS),
    key=lambda name: (-len(name), name),
)
_CITY_POI_SUFFIX_GUARD = (
    r"(?!市?(?:博物馆|博物院|美术馆|纪念馆|图书馆|展览馆|大剧院|体育馆|音乐厅|植物园|动物园|"
    r"游乐园|乐园|公园|广场|景区|风景区|度假区|步行街|商业街|老街|古街|街区|大牌档|"
    r"餐厅|酒店|民宿|客栈|大厦|中心|机场|火车站|高铁站|地铁站|汽车站|码头|港口|"
    r"东站|西站|南站|北站|虹桥|园区|新区|开发区|大学|学院|中学|医院|大桥|公路|大道|高架|高速|"
    r"明珠|烤鸭|火锅|盐水鸭|陵|路|街|巷|桥|山|湖|江|河|海|湾|岛|园|林|寺|庙|观|宫|殿|楼|阁|塔|亭|门|村|镇|城))"
)
_MAINLAND_CITY_PATTERN = "(?:" + "|".join(map(re.escape, _MAINLAND_CITY_NAMES)) + ")" + _CITY_POI_SUFFIX_GUARD
_NEGATED_CITY_RE = re.compile(
    rf"(?:不(?:去|到|走|玩)|不是|改(?:去|到)|取消|别去|不要去)\s*(?P<city>{_MAINLAND_CITY_PATTERN})"
)
_NEGATED_DEPARTURE_SCAN_RE = re.compile(
    r"(?:不|别|不要|不用|无需|并非)\s*从\s*[\u4e00-\u9fffA-Za-z]{2,12}?\s*出发"
)
_NEGATED_LOCATION_SCAN_RE = re.compile(
    rf"(?:不(?:是\s*(?:去|到|前往)?|想(?:去|到|前往)|打算(?:去|到|前往)|会(?:去|到|前往)|(?:去|到|走|玩|前往|经过|经停|返回?|回))"
    rf"|别\s*(?:去|到|走|玩|前往)|不要\s*(?:去|到|走|玩|前往)|不用\s*(?:去|到|前往)|无需\s*(?:去|到|前往)"
    rf"|取消\s*(?:去|到|前往)?|避免\s*(?:去|到|经停|前往)|排除)\s*{CITY_RE.pattern}市?(?:\s*(?:、|和|与|及|或)\s*{CITY_RE.pattern}市?)*"
    rf"|{CITY_RE.pattern}市?\s*(?:不去|不去了|先不去|暂不去|暂时不去)"
)


_DOUBLE_NEG_LOCATION_RE = re.compile(
    r"(?:不是|并非)\s*(?:不去|不到|不要去|不想去|不再去|别去|不从|不去往)"
)


def _strip_double_neg_locations(text: str) -> str:
    return _DOUBLE_NEG_LOCATION_RE.sub(
        lambda m: " 从" if m.group(0).endswith("从") else " ",
        text,
    )


def _mask_negated_locations(text: str) -> str:
    masked = _strip_double_neg_locations(text)
    masked = _NEGATED_DEPARTURE_SCAN_RE.sub(" ", masked)
    return _NEGATED_LOCATION_SCAN_RE.sub(" ", masked)


def _extract_trip_days(query: str, raw_query: str) -> int | None:
    is_followup = "\n本次补充：" in raw_query
    non_trip_prefix = re.compile(r"(?:提前|提早|推迟|延后|顺延|隔|过|前|近|最近|过去)\s*$")
    non_trip_suffix = re.compile(r"^\s*(?:前|后|内|之内|以内|以上|预约|预订|订票)")
    total_matches = [
        m
        for m in _EXPLICIT_TOTAL_DAYS_RE.finditer(query)
        if not non_trip_prefix.search(query[: m.start()]) and not non_trip_suffix.match(query[m.end() :])
    ]
    if total_matches:
        chosen = total_matches[-1] if is_followup else total_matches[0]
        return _num(chosen.group(1) or chosen.group(2))
    day_matches = [
        m
        for m in DAYS_RE.finditer(query)
        if not non_trip_prefix.search(query[: m.start()]) and not non_trip_suffix.match(query[m.end() :])
    ]
    if not day_matches:
        return None
    chosen = day_matches[-1] if is_followup else day_matches[0]
    return _num(chosen.group(1))
_RETURN_SUFFIX_RE = re.compile(
    r"(?:最后|最终|然后|并|再)?\s*(?:不需要?|无需|不用|不必|不要|不安排|不)\s*"
    r"(?:返(?:回|到)?|回(?:到)?)(?:\s*家)?"
    r"|(?:最后|最终|然后|并|再)\s*(?:返(?:回|到)?|回(?:到)?)\s*家"
)
_ORIGIN_DEPART_CLAUSE_RE = re.compile(
    rf"(?:^|(?<=[\s，,。；;！？\n]))从\s*{_MAINLAND_CITY_PATTERN}市?\s*(?:出发)?"
)
_SEQ_CITY_RE = re.compile(
    rf"(?:^|(?<=[\s，,。；;！？、\n天日\d一二两三四五六七]))"
    rf"(?:先|再|然后|接着|顺路|随后|最后|后)\s*"
    rf"(?:去|到|前往|游览|游玩|游|玩|停留|住)?\s*(?P<city>{_MAINLAND_CITY_PATTERN})"
)
_INIT_CITY_RE = re.compile(
    rf"(?:去|到|前往|游览|游玩)\s*(?P<city>{_MAINLAND_CITY_PATTERN})"
)
_COORD_CITY_RE = re.compile(
    rf"(?:^|(?<=[\s，,。；;！？、\n去到在玩游住停留从]))"
    rf"(?P<c1>{_MAINLAND_CITY_PATTERN})\s*(?:[、,，+＋]|和|与|及)\s*(?P<c2>{_MAINLAND_CITY_PATTERN})"
    rf"(?:\s*(?:[、,，+＋]|和|与|及)\s*(?P<c3>{_MAINLAND_CITY_PATTERN}))?"
    rf"(?=\s*(?:玩|游|旅行|旅游|连游|串联|双城|三城|多城|[一二两三四五六七八九十\d]+\s*(?:天|日)|，|,|。|！|$))"
)
_DAY_CITY_RE = re.compile(
    rf"第(?P<d1>[一二两三四五六七\d])(?:天)?(?:\s*(?:[-—至到~～]|和|与|及)\s*第?(?P<d2>[一二两三四五六七\d]))?天\s*"
    rf"(?:先|再)?(?:去|到|在|前往|游览|游玩|游|玩|停留|住|回)?\s*(?P<city>{_MAINLAND_CITY_PATTERN})"
)
_CITY_STAY_DAYS_RE = re.compile(
    rf"(?:^|(?<=[\s，,。；;！？、\n去到在先再然后接着]))"
    rf"(?P<city>{_MAINLAND_CITY_PATTERN})市?\s*(?:玩|游览|游玩|游|停留|住|待|安排)\s*(?:约)?\s*"
    rf"(?P<days>[一二两三四五六七\d]+)\s*(?:天|日)"
)
_NL_TRANSFER_STOP_RE = re.compile(
    rf"(?:经(?:由|过)?|通过|在)\s*(?P<city1>{_MAINLAND_CITY_PATTERN})市?\s*(?:中转|换乘|转车)"
    rf"|(?:中转|换乘)\s*(?P<city2>{_MAINLAND_CITY_PATTERN})市?(?![\u4e00-\u9fff]*?(?:号线|地铁|公交))"
)
_POST_TRANSFER_DEST_RE = re.compile(
    rf"(?:中转|换乘|转车)[^，。；！？\n]{{0,12}}?(?:去|到|前往|飞|抵|达)\s*(?P<dest>{_MAINLAND_CITY_PATTERN})"
)
_EXPLICIT_TOTAL_DAYS_RE = re.compile(
    r"(?:总共|合计|总计|共|全程)\s*([一二两三四五六七八九十\d]+)\s*(?:天|日)"
    r"|(?<!第)([一二两三四五六七八九十\d]+)\s*(?:日游|天行程|日行程)"
)
_PLACE_END = r"(?=\s|[，,。！？!?]|玩|游|旅行|旅游|[一二两三四五六七八九十\d]|$)"
_CITY_NAMES = "|".join(map(re.escape, sorted(_DOMESTIC_CITIES, key=lambda name: (-len(name), name))))
_REGION_NAMES = "|".join(map(re.escape, sorted(_BROAD_DESTINATIONS, key=lambda name: (-len(name), name))))
_DOMESTIC_DESTINATION = re.compile(
    rf"(?:去|前往|到|目的地[：:])\s*(?:(?:{_REGION_NAMES})\s*)?"
    rf"(?P<place>{_CITY_NAMES}|{_REGION_NAMES}){_PLACE_END}"
)
_LABELED_DESTINATION = re.compile(r"^目的地[：:]\s*(?P<place>[^\s，。！？!?\n]{2,40})(?=[。\n]|$)", re.MULTILINE)
_SIMPLE_TRIP = re.compile(
    r"(?:我(?:们)?)?(?:想|要|打算|计划|准备)?(?<!不)(?<!别)(?:去(?!程|掉|除|的时候|哪里|哪儿|看看|吃饭|睡觉)|前往)\s*"
    r"(?!.*(?:出发|返程|回程|预算|人数|酒店|住宿|改为|改成|换成|换为|取消|删掉|去掉))"
    r"(?P<place>[\u4e00-\u9fff]{2,24}?)\s*(?:玩|旅游|旅行|游玩|逛逛|走走)?"
    r"(?:\s*[一二两三四五六七八九十\d]+\s*(?:天|日游))?[。！!？?]*"
)
_TRIP_WITHOUT_PLACE = re.compile(
    r"(?:规划|安排|制定).{0,12}(?:旅行|旅游|行程)|(?:想|要|准备|打算)(?:去)?(?:旅行|旅游|出去玩|去玩)"
)
_UNSPECIFIED_PLACES = {"旅行", "旅游", "游玩", "哪里", "哪儿", "某个地方", "一个地方", "其他地方"}

ROUTE_RE = re.compile(
    r"从(?P<origin>(?:(?!出发)[\u4e00-\u9fffA-Za-z0-9]){2,20}?)(?:出发)?\s*先?(?:到|去|前往)"
    r"(?P<destination>[\u4e00-\u9fffA-Za-z0-9]{2,20}?)(?=怎么|如何|路上|游玩|旅游|旅行|玩|当天|单程|往返|，|,|。|$)"
)


ORIGIN_CONTEXT_RE = re.compile(
    r"^出发地[：:]\s*(?:[^\n/]+\s*/\s*)?(?P<origin>[^\n/]{2,40})\n"
)


DATE_RE = re.compile(r"(?:(\d{4})\s*年\s*)?(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]")


ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")


WEEKDAY_RE = re.compile(r"(?:周|星期)([一二三四五六日天])")


QUALIFIED_WEEKDAY_RE = re.compile(
    r"(?P<week>本|这|下)(?:个)?(?:周|星期)(?P<weekday>[一二三四五六日天])"
)


DAYS_RE = re.compile(r"(?<!第)([一二两三四五六七八九十\d]+)\s*(?:天|日游|日行程)")


PEOPLE_RE = re.compile(r"([一二两三四五六七八九十\d]+)\s*(?:人|个人)")


BUDGET_RE = re.compile(
    r"(?:(?:预算|花费)\s*(?:(?:不超过|控制在|降到|降为|降至|压到|压至|压低到|压缩到|压缩至|改成|改为|改到|调整为|调整成|提高到|提高至|升到|升至|增加到|增至|涨到|缩减到|调到|调成|调至|设为|加到|减到|还是|仍是|保持|维持|不变|为|是|[：:])\s*)?"
    r"|(?:不超过|控制在)\s*(?=[¥￥]?\s*[\d,]+\s*(?:元|块|rmb\b|人民币)))"
    r"[¥￥]?\s*([\d,]+)(?![\d,.])\s*(?:元|块|rmb\b|人民币)?"
    r"(?!\s*(?:公里|千米|米|km\b|小时|分钟|天|人|个|处))",
    re.IGNORECASE,
)

_CHAT_MENTION_RE = re.compile(
    r"@(?:本地模型|12306|高德地图|高德|小红书|点点|气象|攻略搜索|攻略|飞猪旅行|飞猪|校验器|旅行助手|旅程助手)(?=$|[\s，,。；;！？!?\u4e00-\u9fffA-Za-z0-9])"
)
_STATION_SUFFIX_AFTER_CITY_RE = re.compile(
    r"^\s*(?:虹桥|松江|浦东|火车站|高铁站|[东西南北中]?站|机场|枢纽)"
)
_RAIL_EDIT_BEFORE_CITY_RE = re.compile(
    r"(?:返程|回程|去程|出发站|到达站|车次|高铁|火车|列车)[^，。；！？\n]{0,10}$"
)
_RAIL_STATION_CAPTURE_PAT = (
    r"[\u4e00-\u9fff]{2,6}?(?:虹桥|松江|浦东|火车站|高铁站|[东西南北中]站|园区|新区|站)"
)
_STATION_PREF_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("return_to", re.compile(
        rf"(?:返程|回程|回来|回程车次)[^，。；！？\n]{{0,12}}?(?:到达|抵达|改到|改为|换成|换为|到|至)\s*(?P<st>{_RAIL_STATION_CAPTURE_PAT})"
        rf"|(?:返程|回程)到达\s*(?P<st2>{_RAIL_STATION_CAPTURE_PAT})"
        rf"|(?<![退往来])回\s*(?P<st3>{_RAIL_STATION_CAPTURE_PAT})"
    )),
    ("return_from", re.compile(
        rf"(?:返程|回程)[^，。；！？\n]{{0,12}}?(?:改从|改为从|从|自)\s*(?P<st>{_RAIL_STATION_CAPTURE_PAT})"
    )),
    ("outbound_from", re.compile(
        rf"(?:去程|出发)[^，。；！？\n]{{0,12}}?(?:改从|改为从|换到|改到|从|自)\s*(?P<st>{_RAIL_STATION_CAPTURE_PAT})"
    )),
    ("outbound_to", re.compile(
        rf"(?:去程)[^，。；！？\n]{{0,12}}?(?:到达|抵达|改到|改为|换成|换为|到|至)\s*(?P<st>{_RAIL_STATION_CAPTURE_PAT})"
    )),
)


def strip_chat_mentions(query: str) -> str:
    """Remove workbench group-chat @mention prefixes without altering constraints."""
    if not query:
        return ""
    cleaned = _CHAT_MENTION_RE.sub(" ", str(query))
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def _normalize_rail_pref_station(raw: str) -> str:
    cleaned = re.sub(r"\s+", "", raw).rstrip("站")
    for suffix in ("火车", "高铁"):
        if cleaned.endswith(suffix) and len(cleaned) > len(suffix) + 1:
            cleaned = cleaned[: -len(suffix)]
    return cleaned


def parse_rail_station_preferences(query: str) -> dict[str, str]:
    """Extract directional preferred departure/arrival station names from user text."""
    text = strip_chat_mentions(query or "")
    if not text:
        return {}
    prefs: dict[str, str] = {}
    for key, pattern in _STATION_PREF_PATTERNS:
        for match in pattern.finditer(text):
            raw = next((v for v in match.groupdict().values() if v), "")
            normalized = _normalize_rail_pref_station(raw)
            if normalized:
                prefs[key] = normalized
    return prefs


_LABELED_PEOPLE_RE = re.compile(
    r"人数\s*(?:改成|改为|改到|调到|调成|调整为|调整成|变成|变为|是|为|[：:])?\s*"
    r"([一二两三四五六七八九十\d]+)\s*(?:个)?人?(?=$|[，,。；;！？\s])"
)
_TOTAL_PEOPLE_RE = re.compile(
    r"(?:总共|合计|总计|一共|共)\s*([一二两三四五六七八九十\d]+)\s*(?:个)?人"
)
_EDIT_PEOPLE_RE = re.compile(
    r"(?:改成|改为|改到|调到|调成|调整为|调整成|变成|变为)\s*([一二两三四五六七八九十\d]+)\s*(?:个)?人"
)
_DA_XIAO_PEOPLE_RE = re.compile(
    r"([一二两三四五六七八九十\d]+)\s*大\s*([一二两三四五六七八九十\d]+)\s*小"
)
_FAMILY_PEOPLE_RE = re.compile(r"一家\s*([一二两三四五六七八九十\d]+)\s*口")
_ROLE_PEOPLE_RE = re.compile(
    r"([一二两三四五六七八九十\d]+)\s*(?:位|名|个)\s*(?:\d{1,2}岁)?(成年人|大人|成人|孩子|儿童|小孩|老人|长辈)"
    r"|([一二两三四五六七八九十\d]+)\s*(成年人|大人|成人|孩子|儿童|小孩)"
)
_SUBSET_ROLE_PREFIX = re.compile(r"(?:含|其中|包括)\s*$")


def _extract_travelers(text: str) -> int | None:
    """Parse traveler headcount using the latest non-ambiguous mention in ``text``."""
    raw = str(text or "")
    if not raw.strip():
        return None

    edit_candidates: list[tuple[int, int]] = []
    for m in _LABELED_PEOPLE_RE.finditer(raw):
        if (cnt := _num(m.group(1))) and cnt > 0:
            edit_candidates.append((m.end(), cnt))
    for m in _EDIT_PEOPLE_RE.finditer(raw):
        if (cnt := _num(m.group(1))) and cnt > 0:
            edit_candidates.append((m.end(), cnt))
    for m in _DA_XIAO_PEOPLE_RE.finditer(raw):
        adults, kids = _num(m.group(1)), _num(m.group(2))
        if adults is not None and kids is not None and adults + kids > 0:
            edit_candidates.append((m.end(), adults + kids))
    for m in _FAMILY_PEOPLE_RE.finditer(raw):
        if (cnt := _num(m.group(1))) and cnt > 0:
            edit_candidates.append((m.end(), cnt))

    role_counts: dict[str, int] = {}
    last_role_end = -1
    for m in _ROLE_PEOPLE_RE.finditer(raw):
        if _SUBSET_ROLE_PREFIX.search(raw[:m.start()]):
            continue
        num_str = m.group(1) or m.group(3)
        role_word = m.group(2) or m.group(4) or ""
        cnt = _num(num_str) if num_str else None
        if not cnt or cnt <= 0:
            continue
        if role_word in {"成年人", "大人", "成人"}:
            cat = "adult"
        elif role_word in {"孩子", "儿童", "小孩"}:
            cat = "child"
        else:
            cat = "elder"
        role_counts[cat] = cnt
        last_role_end = m.end()
    if role_counts:
        edit_candidates.append((last_role_end, sum(role_counts.values())))

    total_candidates: list[tuple[int, int]] = []
    for m in _TOTAL_PEOPLE_RE.finditer(raw):
        if (cnt := _num(m.group(1))) and cnt > 0:
            total_candidates.append((m.end(), cnt))

    people_matches = list(PEOPLE_RE.finditer(raw))
    people_cand = None
    if people_matches and (cnt := _num(people_matches[-1].group(1))) and cnt > 0:
        people_cand = (people_matches[-1].end(), cnt)

    # An explicit total ("共3人" / "2名成人和1名8岁儿童共3人") wins over unedited role fragments
    # unless a later explicit edit ("改成..." / "人数...") follows after the total.
    if total_candidates:
        t_end, t_val = total_candidates[-1]
        later_edits = [
            (pos, val)
            for pos, val in (*edit_candidates, *([people_cand] if people_cand else []))
            if pos > t_end and re.search(r"改成|改为|改到|调|变|人数|大\s*[一二两三四五六七八九十\d]+\s*小|一家", raw[t_end:pos + 1])
        ]
        if later_edits:
            return max(later_edits, key=lambda item: item[0])[1]
        return t_val

    all_candidates = list(edit_candidates)
    if people_cand is not None:
        all_candidates.append(people_cand)
    if all_candidates:
        return max(all_candidates, key=lambda item: (item[0], item[1]))[1]
    if any(word in raw for word in ("一个人", "独自", "单人")):
        return 1
    return None


_OUTBOUND_RAIL_CUE = re.compile(
    r"去程|去的时候|出发(?:时间)?|动身|启程|(?:坐|乘)?(?:高铁|动车|火车|列车)去"
    r"|不赶早|不用太早|别太早|(?<!不)赶早"
    rf"|(?:早点|早一点|早些|上午|中午|下午|午后|傍晚|晚上)(?:再)?去(?=(?:{_MAINLAND_CITY_PATTERN})市?|玩|游玩|吧|[，,。；;！？\s]|$)"
)
_RETURN_RAIL_CUE = re.compile(
    r"返程|回程"
    r"|返(?:沪|京|杭|苏|宁|穗|深|渝|蓉|汉|厦)"
    r"|(?:早点|早一点|早些|上午|中午|下午|午后|傍晚|晚上|晚间|晚点|晚一点|晚些|提前|推迟|延后).{0,4}(?:回|返)(?!.{0,4}(?:酒店|宾馆|民宿|客栈|旅馆|饭店|房间|住处|休息|歇息|客栈))"
    r"|(?:回去|回来|返回)(?!.{0,4}(?:酒店|宾馆|民宿|客栈|旅馆|饭店|房间|住处|休息|歇息|景区))"
)
_OUTBOUND_UNSPECIFIED_EARLY = re.compile(r"不赶早|不用太早|别太早|上午晚点|上午晚一点|(?:晚点|晚一点|晚些)(?:出发|去|动身|启程)")


def _time_pref_for_direction(clause: str, *, direction: str) -> tuple[int, int] | None:
    if direction == "outbound":
        if (
            _OUTBOUND_UNSPECIFIED_EARLY.search(clause)
            and not re.search(r"下午|午后|晚上|晚间|夜间|中午", clause)
        ):
            return (9, 13)
        if re.search(r"(?<!不)(?<!别)(?:早点|早一点|早些|清晨|一早|大早|尽早|最早|赶早)", clause):
            return (6, 10)
        if re.search(r"中午|午间", clause):
            return (11, 14)
        if re.search(r"下午|午后", clause):
            return (12, 18)
        if re.search(r"傍晚|黄昏", clause):
            return (16, 20)
        if re.search(r"晚上|晚间|夜间|夜里", clause):
            return (18, 23)
        if re.search(r"上午|早上|早晨", clause):
            return (8, 12)
        return None
    if re.search(r"中午|午间", clause):
        return (11, 14)
    if re.search(r"上午|早上|早晨", clause):
        return (8, 12)
    if (
        re.search(r"(?:早点|早一点|早些|提前|早回|改早)", clause)
        and not re.search(r"晚上|晚间|夜间|推迟|延后|改晚", clause)
    ):
        if re.search(
            r"(?:改早|提前)\s*(?:半\s*个?\s*小时|(?:\d+|一|二|两|三|四)\s*个?\s*小时(?:\s*半)?|\d{1,3}\s*(?:分钟|分))",
            clause,
        ):
            return (14, 19)
        return (14, 17)
    if re.search(r"下午|午后", clause):
        return (13, 18)
    if re.search(r"傍晚|黄昏", clause):
        return (16, 19)
    if re.search(r"晚点|晚一点|晚些|推迟|延后|改晚|晚上|晚间|夜间|最晚|晚回", clause):
        return (18, 24)
    return None


_EXPLICIT_CLOCK_RE = re.compile(
    r"(?:(\d{1,2})\s*[:：]\s*(\d{2})|(\d{1,2})\s*[点时](?:半|(\d{1,2})分?)?)"
)


def _clock_minutes_from_match(match: re.Match[str]) -> int | None:
    if match.group(1) is not None and match.group(2) is not None:
        hh, mm = int(match.group(1)), int(match.group(2))
    else:
        hh = int(match.group(3))
        if "半" in match.group(0):
            mm = 30
        elif match.group(4) is not None:
            mm = int(match.group(4))
        else:
            mm = 0
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        return None
    return hh * 60 + mm


def _extract_clock_target_from_clause(clause: str) -> dict[str, int | None] | None:
    target_min: int | None = None
    earlier_than: int | None = None
    later_than: int | None = None
    for match in _EXPLICIT_CLOCK_RE.finditer(clause):
        mins = _clock_minutes_from_match(match)
        if mins is None:
            continue
        before = clause[max(0, match.start() - 6) : match.start()]
        after = clause[match.end() : match.end() + 6]
        if re.search(r"早于(?:原)?|(?<![之以])前", before) or re.match(r"\s*(?:之?前|以前)", after):
            earlier_than = mins
        elif re.search(r"晚于(?:原)?|(?<![之以])后", before) or re.match(r"\s*(?:之?后|以后)", after):
            later_than = mins
        else:
            target_min = mins
    if target_min is None and earlier_than is None and later_than is None:
        return None
    return {
        "target_min": target_min,
        "earlier_than": earlier_than,
        "later_than": later_than,
    }


def parse_rail_time_targets(query: str) -> dict[str, dict[str, int | None]]:
    """Parse directional clock-minute targets and bounds (outbound / return / any)."""
    targets: dict[str, dict[str, int | None]] = {}
    for clause in re.split(r"[，,。；;！？\n]+", strip_chat_mentions(query or "")):
        part = clause.strip()
        if not part:
            continue
        parsed = _extract_clock_target_from_clause(part)
        if parsed is None:
            continue
        has_ret = bool(_RETURN_RAIL_CUE.search(part))
        out_probe = re.sub(r"(?:返程|回程)[^，,。；;！？\n]*", "", part) if has_ret else part
        has_out = bool(_OUTBOUND_RAIL_CUE.search(out_probe))
        if has_out:
            targets["outbound"] = parsed
        if has_ret:
            targets["return"] = parsed
        if not has_out and not has_ret:
            targets["any"] = parsed
    return targets


def parse_rail_time_preferences(
    query: str,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    """Parse directional rail departure hour windows ``(outbound_window, return_window)``."""
    out_win: tuple[int, int] | None = None
    ret_win: tuple[int, int] | None = None
    for clause in re.split(r"[，,。；;！？\n]+", str(query or "")):
        part = clause.strip()
        if not part:
            continue
        has_ret = bool(_RETURN_RAIL_CUE.search(part))
        # Avoid interpreting "返程晚一点出发" as an outbound cue.
        out_probe = re.sub(r"(?:返程|回程)[^，,。；;！？\n]*", "", part) if has_ret else part
        has_out = bool(_OUTBOUND_RAIL_CUE.search(out_probe))
        if has_out:
            parsed_out = _time_pref_for_direction(out_probe, direction="outbound")
            if parsed_out is not None:
                out_win = parsed_out
        if has_ret:
            parsed_ret = _time_pref_for_direction(part, direction="returning")
            if parsed_ret is not None:
                ret_win = parsed_ret
    return out_win, ret_win


PREFER_KW = {
    "不爬山": "不爬山",
    "安静": "安静",
    "亲子": "亲子",
    "带孩子": "亲子",
    "美食": "美食",
    "人文": "人文",
    "自然": "自然",
    "小众": "小众",
    "公共交通": "公共交通优先",
}


CN_NUM = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


REQUIRED_SLOTS = ["destination"]


def _num(value: str) -> int | None:
    if value.isdigit():
        return int(value)
    return CN_NUM.get(value)


def _normalize_domestic_city(name: str) -> str | None:
    cleaned = str(name or "").strip()
    if not cleaned or cleaned in _BROAD_DESTINATIONS:
        return None
    base = re.sub(r"(?:市|地区)$", "", cleaned)
    if not base or base in _BROAD_DESTINATIONS or base in _NON_MAINLAND_CITIES:
        return None
    if base in _DOMESTIC_CITIES or f"{base}市" in _DOMESTIC_CITIES or base in _EXTRA_DOMESTIC_CITIES:
        return base
    return None


def parse_city_segments(
    query: str,
    slots: dict[str, Any],
    *,
    has_explicit_end_date: bool = False,
) -> list[dict[str, Any]]:
    """Extract 2-3 domestic mainland stay-city segments across 2-7 days when unambiguous."""
    if "\n本次补充：" in (query or ""):
        header_part, _, followup_part = query.partition("\n本次补充：")
        followup_segments = _parse_city_segments_text(
            followup_part, slots, has_explicit_end_date=has_explicit_end_date
        )
        if followup_segments:
            return followup_segments
        return _parse_city_segments_text(
            header_part, slots, has_explicit_end_date=has_explicit_end_date
        )
    return _parse_city_segments_text(
        query, slots, has_explicit_end_date=has_explicit_end_date
    )


def _parse_city_segments_text(
    query: str,
    slots: dict[str, Any],
    *,
    has_explicit_end_date: bool = False,
) -> list[dict[str, Any]]:
    body = ORIGIN_CONTEXT_RE.sub("", query or "", count=1)
    if structured_trip_header(body):
        body = body.split("\n旅行偏好：", 1)[-1]
    route_stops = slots.get("route_stops") or []
    if any(isinstance(stop, dict) and stop.get("kind") == "中转" for stop in route_stops):
        return []
    if re.search(CITY_RE.pattern + r"(?:还是|或者|或)" + CITY_RE.pattern, body):
        return []
    if re.search(r"对比|比较|二选一", body) and len(set(CITY_RE.findall(body))) >= 2:
        return []

    origin_raw = str(slots.get("origin") or "").strip()
    origin_norm = _normalize_domestic_city(origin_raw) if origin_raw else None
    if origin_raw and origin_norm is None:
        return []

    scan_text = _strip_double_neg_locations(body)
    negated_cities: set[str] = set()
    for match in _NEGATED_CITY_RE.finditer(scan_text):
        if city := _normalize_domestic_city(match.group("city")):
            negated_cities.add(city)
    scan_text = _NEGATED_CITY_RE.sub(" ", scan_text)
    if origin_norm:
        scan_text = re.sub(
            rf"(?:最后|最终|然后|并|再)?\s*(?:不需要?|无需|不用|不必|不要|不安排|不)?\s*"
            rf"(?:返(?:回|到)?|回(?:到)?)\s*(?:家|{re.escape(origin_norm)}市?)",
            " ",
            scan_text,
        )
    scan_text = _RETURN_SUFFIX_RE.sub(" ", scan_text)
    for city in CITY_RE.findall(scan_text):
        if _normalize_domestic_city(city) is None:
            return []

    ordered_cities: list[str] = []
    explicit_days: dict[str, int] = {}

    if route_stops:
        raw_stops = [
            str(stop.get("name") or "")
            for stop in route_stops
            if isinstance(stop, dict) and stop.get("name")
        ]
        if slots.get("destination"):
            raw_stops.append(str(slots["destination"]))
        for raw in raw_stops:
            norm = _normalize_domestic_city(raw)
            if norm is None:
                return []
            if not ordered_cities:
                ordered_cities.append(norm)
            elif norm == ordered_cities[-1]:
                continue
            elif norm in ordered_cities:
                return []
            else:
                ordered_cities.append(norm)
    else:
        nl_scan = _ORIGIN_DEPART_CLAUSE_RE.sub(" ", scan_text)
        events: list[tuple[int, str]] = []
        seq_matches = list(_SEQ_CITY_RE.finditer(nl_scan))
        coord_matches = list(_COORD_CITY_RE.finditer(nl_scan))
        day_matches = list(_DAY_CITY_RE.finditer(nl_scan))
        stay_day_matches = list(_CITY_STAY_DAYS_RE.finditer(nl_scan))

        for m in seq_matches:
            if city := _normalize_domestic_city(m.group("city")):
                events.append((m.start("city"), city))
        if seq_matches or coord_matches or day_matches:
            for m in _INIT_CITY_RE.finditer(nl_scan):
                if city := _normalize_domestic_city(m.group("city")):
                    events.append((m.start("city"), city))
        for m in coord_matches:
            for grp in ("c1", "c2", "c3"):
                val = m.group(grp)
                if val and (city := _normalize_domestic_city(val)):
                    events.append((m.start(grp), city))

        day_spans: list[tuple[int, int, str]] = []
        for m in day_matches:
            d1 = _num(m.group("d1"))
            d2 = _num(m.group("d2")) if m.group("d2") else d1
            city = _normalize_domestic_city(m.group("city"))
            if d1 is not None and d2 is not None and 1 <= d1 <= d2 <= 7 and city:
                day_spans.append((d1, d2, city))
                events.append((m.start("city"), city))

        for m in stay_day_matches:
            if city := _normalize_domestic_city(m.group("city")):
                events.append((m.start("city"), city))
                if (cnt := _num(m.group("days"))) is not None and 1 <= cnt <= 7:
                    explicit_days[city] = cnt

        if day_spans:
            day_totals: dict[str, int] = {}
            for d1, d2, city in sorted(day_spans):
                day_totals[city] = day_totals.get(city, 0) + (d2 - d1 + 1)
            for city, cnt in day_totals.items():
                explicit_days.setdefault(city, cnt)

        events.sort(key=lambda item: item[0])
        for _pos, city in events:
            if city in negated_cities:
                continue
            if not ordered_cities:
                ordered_cities.append(city)
            elif city == ordered_cities[-1]:
                continue
            elif city in ordered_cities:
                return []
            else:
                ordered_cities.append(city)

    if route_stops:
        for m in _DAY_CITY_RE.finditer(scan_text):
            d1 = _num(m.group("d1"))
            d2 = _num(m.group("d2")) if m.group("d2") else d1
            city = _normalize_domestic_city(m.group("city"))
            if d1 is not None and d2 is not None and 1 <= d1 <= d2 <= 7 and city:
                explicit_days[city] = explicit_days.get(city, 0) + (d2 - d1 + 1)
        for m in _CITY_STAY_DAYS_RE.finditer(scan_text):
            if (city := _normalize_domestic_city(m.group("city"))) and (cnt := _num(m.group("days"))) is not None and 1 <= cnt <= 7:
                explicit_days[city] = cnt

    if not 2 <= len(ordered_cities) <= 3:
        return []

    explicit_total_match = _EXPLICIT_TOTAL_DAYS_RE.search(body)
    total_days = slots.get("days")
    if (
        not has_explicit_end_date
        and len(explicit_days) == len(ordered_cities)
        and all(city in explicit_days for city in ordered_cities)
        and explicit_total_match is None
    ):
        total_days = sum(explicit_days[city] for city in ordered_cities)
        slots["days"] = total_days
        if slots.get("start_date"):
            start = date.fromisoformat(str(slots["start_date"]))
            slots["end_date"] = (start + timedelta(days=total_days - 1)).isoformat()

    if not isinstance(total_days, int) or isinstance(total_days, bool):
        return []
    if not len(ordered_cities) <= total_days <= 7:
        return []

    allocation: list[int | None] = [explicit_days.get(city) for city in ordered_cities]
    known_sum = sum(d for d in allocation if d is not None)
    unknown_indexes = [i for i, d in enumerate(allocation) if d is None]
    if not unknown_indexes:
        if known_sum != total_days:
            return []
        per_city_days = [int(d) for d in allocation if d is not None]
    else:
        remaining = total_days - known_sum
        if remaining < len(unknown_indexes):
            return []
        base, extra = divmod(remaining, len(unknown_indexes))
        start_extra = len(unknown_indexes) - extra
        for idx_pos, seg_idx in enumerate(unknown_indexes):
            allocation[seg_idx] = base + (1 if idx_pos >= start_extra else 0)
        per_city_days = [int(d) for d in allocation if d is not None]

    calendar = requested_day_dates(slots)
    has_calendar = len(calendar) == total_days
    segments: list[dict[str, Any]] = []
    offset = 0
    for city, seg_days in zip(ordered_cities, per_city_days, strict=True):
        seg: dict[str, Any] = {"city": city, "days": seg_days}
        if has_calendar:
            seg_dates = calendar[offset : offset + seg_days]
            seg["start_date"] = seg_dates[0]
            seg["end_date"] = seg_dates[-1]
            seg["dates"] = seg_dates
        offset += seg_days
        segments.append(seg)
    return segments


def itinerary_cities(
    itinerary: Any,
    messages: list[dict[str, Any]] | None = None,
) -> tuple[list[str], list[str]]:
    """Return (day_cities, allowed_cities) for an Itinerary instance or dict."""
    if isinstance(itinerary, dict):
        request_summary = itinerary.get("request_summary") or {}
        destination = str(request_summary.get("destination") or "")
        days = itinerary.get("days") or []
        day_dates = [str(d.get("date") or "") if isinstance(d, dict) else "" for d in days]
    else:
        destination = str(getattr(getattr(itinerary, "request_summary", None), "destination", "") or "")
        days = list(getattr(itinerary, "days", None) or [])
        day_dates = [str(getattr(d, "date", "") or "") for d in days]
    dest_city = destination.strip().removesuffix("市")
    default_day_cities = [dest_city] * len(days)
    default_allowed = [dest_city] if dest_city else []
    if not messages:
        return default_day_cities, default_allowed

    user_texts = [
        str(message.get("content") or "")
        for message in reversed(messages)
        if is_user_request(message) and str(message.get("content") or "").strip()
    ]
    for text in user_texts:
        slots = parse_intent(text)
        segments = slots.get("city_segments") or []
        if len(segments) >= 2:
            allowed = [str(seg["city"]).removesuffix("市") for seg in segments if seg.get("city")]
            date_map = {
                d: str(seg["city"]).removesuffix("市")
                for seg in segments
                for d in (seg.get("dates") or [])
                if seg.get("city")
            }
            if date_map and day_dates and all(d in date_map for d in day_dates):
                return [date_map[d] for d in day_dates], allowed
            if sum(int(seg.get("days") or 0) for seg in segments) == len(days):
                expanded = [
                    str(seg["city"]).removesuffix("市")
                    for seg in segments
                    for _ in range(int(seg["days"]))
                ]
                return expanded, allowed
            return default_day_cities, allowed or default_allowed
        stops = slots.get("route_stops") or []
        stay_stops = [
            str(s.get("name") or "").removesuffix("市")
            for s in stops
            if isinstance(s, dict) and s.get("kind") == "停留" and s.get("name")
        ]
        if stay_stops:
            allowed = list(dict.fromkeys([*stay_stops, *(default_allowed)]))
            return default_day_cities, allowed
    return default_day_cities, default_allowed


def structured_trip_header(query: str) -> str:
    if query.startswith("请按以下路线规划行程。\n"):
        return query.split("\n旅行偏好：", 1)[0]
    return ""


def structured_trip_stops(header: str) -> list[dict[str, str]]:
    return [
        {"name": name, "kind": kind}
        for kind, name in re.findall(r"^\d+\. (停留|中转)：([^\n]+)$", header, re.MULTILINE)
    ]


def parse_intent(query: str, *, today: date | None = None) -> dict[str, Any]:
    """Use deterministic rules first; leave unmatched semantics to the planner model."""

    today = today or datetime.now(shanghai_tz()).date()
    raw_query = query
    query = strip_chat_mentions(query)
    slots: dict[str, Any] = {}
    slots["current_date"] = today.isoformat()
    origin_context = ORIGIN_CONTEXT_RE.match(query)
    if origin_context:
        slots["origin"] = origin_context.group("origin").strip()
        query = query[origin_context.end() :]
    city_scan = _mask_negated_locations(query)
    route = ROUTE_RE.search(city_scan)
    temporal_origin = route and re.match(
        r"^(?:周[一二三四五六日天末]|星期|(?:本|这|下|上)(?:个)?(?:周|月|年)|"
        r"今[天早晚年]|明[天早晚年]|后[天年]|昨[天晚]|去年|春节|国庆|元旦|清明|五一|中秋|端午|\d)",
        route.group("origin"),
    )
    if route and not (origin_context and temporal_origin):
        slots["origin"] = route.group("origin")
        slots["destination"] = route.group("destination")

    departure = re.search(r"从([\u4e00-\u9fffA-Za-z]{2,12}?)出发", city_scan)
    if departure and not route:
        slots["origin"] = departure.group(1)

    cities = [
        match.group(1)
        for match in CITY_RE.finditer(city_scan)
        if not (
            _STATION_SUFFIX_AFTER_CITY_RE.match(city_scan[match.end() :])
            and _RAIL_EDIT_BEFORE_CITY_RE.search(city_scan[: match.start()])
        )
    ]
    unique_cities = list(dict.fromkeys(cities))
    if len(unique_cities) >= 3:
        slots["destination"] = unique_cities[-1]
    candidates = [city for city in cities if city != str(slots.get("origin", "")).removesuffix("市")]
    if not candidates and cities and not departure:
        candidates = cities
    if candidates and (not slots.get("destination") or slots["destination"] in _BROAD_DESTINATIONS):
        slots["destination"] = candidates[-1]
    if len(cities) > 1 and "origin" not in slots:
        slots["origin"] = cities[0]

    labeled = _LABELED_DESTINATION.search(city_scan)
    raw_correction = re.search(r"(?:改去|改到|目的地(?:确定|定为|是|为))\s*" + CITY_RE.pattern, city_scan)
    correction = (
        raw_correction
        if raw_correction
        and not _RAIL_EDIT_BEFORE_CITY_RE.search(city_scan[: raw_correction.start()])
        and not _STATION_SUFFIX_AFTER_CITY_RE.match(city_scan[raw_correction.end() :])
        else None
    )
    if (
        labeled
        and labeled.group("place") not in _UNSPECIFIED_PLACES
        and not (correction and correction.start() > labeled.end())
    ):
        slots["destination"] = labeled.group("place").removesuffix("市")

    if correction:
        slots["destination"] = correction.group(1)
        if not route and not departure and not origin_context and not labeled:
            slots.pop("origin", None)
    elif re.search(CITY_RE.pattern + r"(?:还是|或者|或)" + CITY_RE.pattern, city_scan):
        slots.pop("destination", None)

    domestic = _DOMESTIC_DESTINATION.search(city_scan)
    if domestic and domestic.group("place") in _BROAD_DESTINATIONS and not route:
        slots["destination"] = domestic.group("place")
    elif "destination" not in slots and not candidates:
        place = city_scan.strip().rstrip("。！？!?")
        named = (
            domestic
            or _LABELED_DESTINATION.search(city_scan)
            or _SIMPLE_TRIP.fullmatch(city_scan.strip())
        )
        if named and named.group("place") not in _UNSPECIFIED_PLACES:
            slots["destination"] = named.group("place").removesuffix("市")
        elif place in _DOMESTIC_CITIES or place in _BROAD_DESTINATIONS:
            slots["destination"] = place.removesuffix("市")

    match = ISO_DATE_RE.search(query)
    if match is None:
        match = DATE_RE.search(query)
    if match:
        groups = match.groups()
        year_offset = (
            2
            if "后年" in query
            else 1
            if "明年" in query
            else -1
            if "去年" in query
            else 0
        )
        year = int(groups[0]) if groups[0] else today.year + year_offset
        month = int(groups[1])
        day = int(groups[2])
        try:
            slots["start_date"] = date(year, month, day).isoformat()
        except ValueError:
            pass

    if "start_date" not in slots:
        month_day = re.search(r"(?:本月|这个月)\s*(\d{1,2})\s*[日号]", query)
        if month_day:
            try:
                slots["start_date"] = date(
                    today.year, today.month, int(month_day.group(1))
                ).isoformat()
            except ValueError:
                pass

    if "start_date" not in slots:
        relative_matches = [
            offset
            for word, offset in (("后天", 2), ("明天", 1), ("今天", 0))
            if word in query
        ]
        relative = relative_matches[0] if len(relative_matches) == 1 else None
        if relative is not None:
            slots["start_date"] = (today + timedelta(days=relative)).isoformat()
        else:
            weekend = re.search(r"(下|本|这)周末", query)
            if weekend:
                monday = today - timedelta(days=today.weekday())
                offset = 12 if weekend.group(1) == "下" else max(5, today.weekday())
                slots["start_date"] = (monday + timedelta(days=offset)).isoformat()

    if "start_date" not in slots:
        qualified_weekday = QUALIFIED_WEEKDAY_RE.search(query)
        if qualified_weekday:
            weekdays = {
                "一": 0,
                "二": 1,
                "三": 2,
                "四": 3,
                "五": 4,
                "六": 5,
                "日": 6,
                "天": 6,
            }
            target_weekday = weekdays[qualified_weekday.group("weekday")]
            if qualified_weekday.group("week") == "下":
                days_ahead = 7 - today.weekday() + target_weekday
            else:
                days_ahead = (target_weekday - today.weekday()) % 7
            slots["start_date"] = (today + timedelta(days=days_ahead)).isoformat()
        else:
            weekday = WEEKDAY_RE.search(query)
            if weekday:
                slots["relative_date"] = f"周{weekday.group(1)}"

    if (days := _extract_trip_days(query, raw_query)) is not None:
        slots["days"] = days
    has_explicit_end_date = False
    if slots.get("start_date"):
        start = date.fromisoformat(slots["start_date"])
        dated = list(ISO_DATE_RE.finditer(query)) or list(DATE_RE.finditer(query))
        end = None
        if len(dated) >= 2:
            year, month, day = dated[1].groups()
            try:
                end_year = int(year or start.year)
                end_month = int(month)
                end_day = int(day)
                try:
                    end = date(end_year, end_month, end_day)
                except ValueError:
                    if not year and (end_month, end_day) < (start.month, start.day):
                        end = date(start.year + 1, end_month, end_day)
                    else:
                        raise
                if not year and end < start:
                    end = date(start.year + 1, end_month, end_day)
            except ValueError:
                pass
        elif dated:
            tail = query[dated[0].end() :]
            short_end = re.match(
                r"\s*(?:至|到|—|~|～|-)\s*(?:(\d{1,2})月)?(\d{1,2})[日号]", tail
            )
            if short_end:
                try:
                    end_month = int(short_end[1] or start.month)
                    end_day = int(short_end[2])
                    try:
                        end = date(start.year, end_month, end_day)
                    except ValueError:
                        if short_end[1] and (end_month, end_day) < (start.month, start.day):
                            end = date(start.year + 1, end_month, end_day)
                        else:
                            raise
                    if end < start:
                        if short_end[1]:
                            end = date(start.year + 1, end_month, end_day)
                        elif start.month == 12:
                            end = date(start.year + 1, 1, end_day)
                        else:
                            end = date(start.year, start.month + 1, end_day)
                except ValueError:
                    pass
        if end is not None and 0 <= (end - start).days < 90:
            has_explicit_end_date = True
            slots["end_date"] = end.isoformat()
            slots["days"] = (end - start).days + 1
        elif slots.get("days") and not slots.get("end_date"):
            slots["end_date"] = (start + timedelta(days=slots["days"] - 1)).isoformat()
    latest_query = query.rsplit("\n本次补充：", 1)[-1] if "\n本次补充：" in raw_query else query
    travelers = _extract_travelers(latest_query)
    if travelers is None and latest_query != query:
        travelers = _extract_travelers(query)
    if travelers is not None:
        slots["travelers"] = travelers
    budget_matches = list(BUDGET_RE.finditer(query))
    if budget_matches:
        slots["budget_cny"] = float(budget_matches[-1].group(1).replace(",", ""))
    preferences = sorted({value for key, value in PREFER_KW.items() if key in query})
    if preferences:
        slots["preferences"] = preferences
    if route_header := structured_trip_header(query):
        for field, label in (("origin", "出发地"), ("destination", "最终目的地")):
            match = re.search(rf"^{label}：([^\n]+)$", route_header, re.MULTILINE)
            if match:
                slots[field] = match.group(1)
        slots["route_stops"] = structured_trip_stops(route_header)
        slots["return_to_origin"] = "往返安排：安排往返" in route_header.splitlines()
        has_explicit_end_date = has_explicit_end_date or bool(
            re.search(r"^结束日期：", route_header, re.MULTILINE)
        )
    elif "route_stops" not in slots:
        transfer_matches = list(_NL_TRANSFER_STOP_RE.finditer(query))
        if transfer_matches:
            negated_set = {
                norm
                for m in _NEGATED_CITY_RE.finditer(_strip_double_neg_locations(query))
                if (norm := _normalize_domestic_city(m.group("city")))
            }
            stay_set = {
                norm
                for pattern in (_CITY_STAY_DAYS_RE, _DAY_CITY_RE)
                for m in pattern.finditer(query)
                if (norm := _normalize_domestic_city(m.group("city")))
            }
            orig_norm = _normalize_domestic_city(str(slots.get("origin") or ""))
            candidate_transfers: list[str] = []
            for m in transfer_matches:
                if re.search(r"(?:不|别|无需|不用|避免|取消)\s*$", query[:m.start()]):
                    continue
                raw_city = m.group("city1") or m.group("city2") or ""
                city = _normalize_domestic_city(raw_city)
                if (
                    not city
                    or city in negated_set
                    or city in stay_set
                    or city == orig_norm
                    or city in candidate_transfers
                ):
                    continue
                candidate_transfers.append(city)
            if post_dest := _POST_TRANSFER_DEST_RE.search(query):
                if norm_dest := _normalize_domestic_city(post_dest.group("dest")):
                    slots["destination"] = norm_dest
            else:
                cur_dest = _normalize_domestic_city(str(slots.get("destination") or ""))
                if cur_dest in candidate_transfers:
                    fallback_dest = next(
                        (
                            norm
                            for c in reversed(cities)
                            if (norm := _normalize_domestic_city(c))
                            and norm != orig_norm
                            and norm not in candidate_transfers
                            and norm not in negated_set
                        ),
                        None,
                    )
                    if fallback_dest:
                        slots["destination"] = fallback_dest
            dest_norm = _normalize_domestic_city(str(slots.get("destination") or ""))
            transfer_cities = [c for c in candidate_transfers if c != dest_norm]
            if 1 <= len(transfer_cities) <= 2:
                slots["route_stops"] = [{"name": c, "kind": "中转"} for c in transfer_cities]
    if segments := parse_city_segments(raw_query, slots, has_explicit_end_date=has_explicit_end_date):
        slots["city_segments"] = segments
        slots["destination"] = segments[-1]["city"]
    if is_self_drive_request(raw_query):
        slots["transport_mode"] = "driving"
    if is_overseas_destination(slots.get("destination")):
        slots["overseas"] = True
    return slots


_SELF_DRIVE_RE = re.compile(r"自驾|开车去|开车玩|自己开车|租车自驾|自驾游|出行方式[：:]\s*自驾")
_NON_SELF_DRIVE_RE = re.compile(
    r"(?:不|不要|别|并非|不用|无需)自驾|不开车"
    r"|(?<![不别])(?<!不要)(?<!不用)(?<!无需)(?:坐|乘|搭)\s*(?:高铁|动车|火车|飞机|航班)"
    r"|(?<![不别])(?<!不要)(?<!不用)(?<!无需)(?:高铁往返|直飞)"
    r"|(?:改(?:成|为|乘|坐)|换(?:成|为|乘|坐))\s*(?:高铁|动车|火车|飞机|航班)"
    r"|(?<![不别])(?<!不要)(?<!不用)(?<!无需)(?:飞机|航班)(?:去|往返|出行|直飞)"
    r"|出行方式[：:]\s*(?:高铁|火车|动车|飞机|航班)"
)


def is_self_drive_request(query: str) -> bool:
    """Return True when the user explicitly requests self-drive travel without rail override."""
    text = str(query or "").strip()
    if not text or _NON_SELF_DRIVE_RE.search(text):
        return False
    return bool(_SELF_DRIVE_RE.search(text))


def requested_day_dates(slots: dict[str, Any]) -> list[str]:
    """Return the calendar only when the request defines the entire trip."""
    try:
        start = date.fromisoformat(slots.get("start_date", ""))
        end = date.fromisoformat(slots.get("end_date", ""))
    except (TypeError, ValueError):
        return []
    span = (end - start).days
    if not 0 <= span < 60:
        return []
    return [(start + timedelta(days=index)).isoformat() for index in range(span + 1)]


def missing_slots(slots: dict[str, Any]) -> list[str]:
    return [name for name in REQUIRED_SLOTS if not slots.get(name)]


_UNDECIDED_TRIP_DATE = re.compile(r"日期(?:还没确定|还没定|未定|待定|暂未确定|没定)|时间(?:未定|待定|没定)|先按不定日期")
_UNDECIDED_DESTINATION = re.compile(
    r"(?:不确定|不知道|没想好|没定).{0,8}(?:哪个城市|哪座城市|去哪|目的地)"
    r"|(?:城市|目的地)(?:还没定|未定|待定|没想好|还不确定)"
    r"|(?:不确定|不知道|没想好|还没定|推荐一下)[，,。！？!?\s]*$"
    r"|(?:帮我|给我|请)(?:推荐|选)|(?:有什么|有啥)推荐"
)


def destination_options(query: str, destination: str) -> tuple[str, ...]:
    reply = query.rsplit("\n本次补充：", 1)[-1]
    if _UNDECIDED_DESTINATION.search(reply.strip()):
        return _BROAD_DESTINATIONS.get(destination, ())[:3]
    return ()


def awaiting_trip_details(history: list[dict]) -> bool:
    return bool(history and history[-1].get("role") == "assistant" and history[-1].get("trip_clarification") is True)


def automatic_trip_questions(query: str, slots: dict[str, Any], *, continuing: bool = False) -> list[str]:
    destination = slots.get("destination")
    request = ORIGIN_CONTEXT_RE.sub("", query, count=1).strip()
    simple_trip = _SIMPLE_TRIP.fullmatch(request)
    if not destination and not (continuing or _TRIP_WITHOUT_PLACE.search(request) or simple_trip):
        return []
    broad_destination = destination in _BROAD_DESTINATIONS
    if destination and not continuing and not simple_trip and not broad_destination:
        return []
    questions = []
    if not destination or broad_destination:
        questions.append("具体目的地")
    if not slots.get("days"):
        questions.append("旅行天数")
    if not slots.get("start_date") and not _UNDECIDED_TRIP_DATE.search(request):
        questions.append("出发日期")
    return questions


_BACKREF_RE = re.compile(
    r"补充|前面|刚才|之前|沿用|原本|原有|上次|上一版|按原计划|改去|改到|下一条"
)
_EXPLICIT_FOLLOWUP_RE = re.compile(
    r"补充|前面|刚才|之前|沿用|原本|原有|上次|上一版|按原计划|确定|改去|改到|总预算|下一条"
)
_DELTA_EDIT_RE = re.compile(
    r"改为|改成|换成|换为|替换为|替换成|删掉|去掉|取消|不要去|不去|不用去"
    r"|加上|增加|新增|多加|多玩|少玩|减少|降到|降为|提高到|升到"
    r"|延长|缩短|推迟|延后|提前|对调|互换|调换|调整顺序|移到|挪到"
    r"|顺路重排|顺路优化|按距离重排|路线重排|锁定已订|已订车次|已订酒店"
    r"|加入行程|加到行程|放进行程|并入行程|更新行程|优化行程"
    r"|改住|换住|换酒店|住到|不住酒店|住宿(?:区域|片区)?(?:改|换|调)|酒店(?:改|换|调)"
    r"|预算\s*(?:改|调|降|升|提|加|减|增|压|缩|设为|控制在)|人数\s*(?:改|调|增|减|变)"
    r"|[一二两三四五六七八九十\d]+\s*(?:位|名|个)?(?:成人|大人|人去|个人去)"
    r"|[一二两三四五六七八九十\d]+大[一二两三四五六七八九十\d]+小"
    r"|去程|返程|回程|早点出发|晚点出发|早一点出发|晚一点出发|早点回|晚点回|提前回|推迟回"
    r"|把.{1,20}(?:换成|换为|改成|改为|替换为|去掉|取消)|第[一二两三四五六七八九十\d]+天"
)
_EXPLICIT_DEST_CHANGE_RE = re.compile(
    r"目的地\s*(?:改|定|是|为|换)"
    rf"|(?:(?<!酒店)(?<!住宿)(?<!区域)(?<!片区)(?:改去|改到)|只去|只玩)\s*(?:{_MAINLAND_CITY_PATTERN})市?{_PLACE_END}"
)
_OUTBOUND_WINDOW_PHRASE = {
    (6, 10): "去程早点出发",
    (9, 13): "去程不赶早",
    (8, 12): "去程上午出发",
    (11, 14): "去程中午出发",
    (12, 18): "去程下午出发",
    (16, 20): "去程傍晚出发",
    (18, 23): "去程晚上出发",
}
_RETURN_WINDOW_PHRASE = {
    (8, 12): "返程上午返回",
    (11, 14): "返程中午返回",
    (14, 17): "返程早点返回",
    (13, 18): "返程下午返回",
    (16, 19): "返程傍晚返回",
    (18, 24): "返程晚点返回",
}


def _has_explicit_dest_change(query: str) -> bool:
    for match in _EXPLICIT_DEST_CHANGE_RE.finditer(query):
        if _RAIL_EDIT_BEFORE_CITY_RE.search(query[: match.start()]):
            continue
        if _STATION_SUFFIX_AFTER_CITY_RE.match(query[match.end() :]):
            continue
        return True
    return False


def _followup_clause_flags(clean_query: str) -> dict[str, bool]:
    clauses = [
        c.strip()
        for c in re.split(r"[，,。；;！？!?\n]+|(?=(?:但|但是|不过|而是|改为|改成))", clean_query)
        if c.strip()
    ]
    drop_rest = False
    drop_walk = False
    drop_sight_count = False
    drop_children = False
    flip_one_way = False
    flip_roundtrip = False
    neg_re = re.compile(r"(?:不需要|不用|无需|不要|取消|去掉|不安排|不留|免去|没有)")
    for clause in clauses:
        if re.search(r"午休|午间休息", clause):
            if re.search(
                r"(?:不需要|不用|无需|不要|取消|去掉|不安排|不留|免去)\s*(?:安排)?(?:午休|午间休息)"
                r"|(?:午休|午间休息)\s*(?:不需要|不用|无需|不要|取消|去掉)",
                clause,
            ):
                drop_rest = True
            elif re.search(r"(?:保留|需要|加上|安排|恢复|要)", clause):
                drop_rest = False
        if re.search(
            r"(?:取消|去掉|不要|不用|无需|不|放宽|解除|没有)\s*(?:每天|每日)?\s*(?:步行|走路)\s*(?:限制|上限|要求|约束)"
            r"|(?:步行|走路)\s*(?:不限|不限制|无限制)"
            r"|(?:步行|走路)[^，。；！？\n]{0,10}?\d+(?:\.\d+)?\s*(?:公里|千米|km|米|m\b)"
            r"|\d+(?:\.\d+)?\s*(?:公里|千米|km|米|m\b)[^，。；！？\n]{0,6}?(?:步行|走路)",
            clause,
            re.IGNORECASE,
        ):
            drop_walk = True
        if re.search(
            r"每天[^，,。；;！？\n]*景点|(?:取消|去掉|不限制)\s*(?:每天)?\s*景点\s*(?:数量|个数)?",
            clause,
        ):
            drop_sight_count = True
        if re.search(r"(?:不带|取消|去掉|不用带|没有)\s*(?:儿童|孩子|小孩)", clause):
            drop_children = True
        elif re.search(r"(?:带|带上|加上|含|有)\s*(?:儿童|孩子|小孩)", clause) and not neg_re.search(clause):
            drop_children = False
        if (
            re.search(
                r"(?:不需要|不用|无需|不要|取消|去掉|不安排)\s*(?:安排)?(?:返程|回程|往返)"
                r"|(?:返程|回程|往返)\s*(?:不需要|不用|无需|取消|去掉)",
                clause,
            )
            or ("单程" in clause and not re.search(r"(?:不要|不用|不买|取消|不是)\s*单程", clause))
        ):
            flip_one_way = True
            flip_roundtrip = False
        elif "往返" in clause and not neg_re.search(clause):
            flip_roundtrip = True
            flip_one_way = False
    return {
        "drop_rest": drop_rest,
        "drop_walk": drop_walk,
        "drop_sight_count": drop_sight_count,
        "drop_children": drop_children,
        "flip_one_way": flip_one_way,
        "flip_roundtrip": flip_roundtrip,
    }


def _extract_prior_steer_notes(
    previous: str,
    *,
    clean_query: str,
    structured_text: str,
    current: dict[str, Any],
    old_destination: str | None,
    dest_changed: bool,
    lodging_edited: bool,
    cur_station_prefs: dict[str, str],
    cur_out_win: Any,
    cur_ret_win: Any,
    flip_one_way: bool,
    flip_roundtrip: bool,
) -> list[str]:
    """Carry forward prior casual steer supplements not superseded by later edits."""
    raw_chunks: list[str] = []
    if "\n本次补充：" in previous:
        header, latest = previous.rsplit("\n本次补充：", 1)
        for line in header.splitlines():
            if line.startswith("已补充要求："):
                raw_chunks.append(line.removeprefix("已补充要求：").strip())
        raw_chunks.append(latest.strip())
    elif previous.startswith("本次补充："):
        raw_chunks.append(previous.removeprefix("本次补充：").strip())
    if not raw_chunks:
        return []

    budget_edited = current.get("budget_cny") is not None
    days_edited = current.get("days") is not None
    travelers_edited = current.get("travelers") is not None
    date_edited = bool(current.get("start_date") or current.get("relative_date"))
    rail_edited = bool(
        cur_station_prefs
        or cur_out_win is not None
        or cur_ret_win is not None
        or flip_one_way
        or flip_roundtrip
    )
    old_dest_key = str(old_destination or "").removesuffix("市").strip()

    notes: list[str] = []
    seen: set[str] = set()
    for chunk in raw_chunks:
        cleaned = strip_chat_mentions(chunk).strip()
        if not cleaned:
            continue
        for raw_part in re.split(r"[，。；！？\n]", cleaned):
            part = re.sub(r"^(?:已补充要求|本次补充)[：:]\s*", "", raw_part.strip()).strip()
            if not part or part in seen:
                continue
            if budget_edited and re.search(r"预算|元|块|¥", part):
                continue
            if days_edited and re.search(r"(?:\d+|[一二两三四五六七八九十]+)\s*天|多玩|少玩|改天数", part):
                continue
            if travelers_edited and re.search(r"(?:\d+|[一二两三四五六七八九十]+)\s*(?:位|名|个)?\s*(?:人|成人|大人)|\d+大\d+小|人数", part):
                continue
            if date_edited and re.search(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}|\d{1,2}月\d{1,2}[日号]|行期|出发日期|周[一二三四五六日天]|下周|明天|后天", part):
                continue
            if dest_changed and (
                re.search(r"目的地|改去|改到|只去|只玩", part)
                or (old_dest_key and old_dest_key in part)
            ):
                continue
            if lodging_edited and re.search(r"酒店|民宿|客栈|改住|换住|住宿", part):
                continue
            if rail_edited and re.search(
                r"去程|返程|回程|单程|往返|火车|高铁|动车|车次|站|[GDKTZCS]\d{1,5}",
                part,
                re.IGNORECASE,
            ):
                continue
            if part in structured_text or part in clean_query:
                continue
            seen.add(part)
            notes.append(part)
    return notes


def resolve_followup(
    query: str,
    history: list[dict],
    *,
    preserve_base_slots: bool = False,
) -> str:
    """Carry explicit trip slots from the last saved run, without waiting for L2 memory."""
    clean_query = strip_chat_mentions(query) or query
    awaiting = awaiting_trip_details(history)
    current = parse_intent(clean_query)
    referring_back = bool(_BACKREF_RE.search(clean_query))
    if (not awaiting and not referring_back
            and all(current.get(key) for key in ("destination", "start_date", "days", "travelers", "budget_cny"))):
        return query
    explicit = bool(_EXPLICIT_FOLLOWUP_RE.search(clean_query))
    delta_edit = bool(_DELTA_EDIT_RE.search(clean_query)) or bool(parse_rail_station_preferences(clean_query))
    if not preserve_base_slots and not explicit and not delta_edit and not awaiting:
        return query
    previous = ""
    for index in range(len(history) - 1, -1, -1):
        if history[index].get("role") == "system":
            previous = next((str(item.get("content") or "") for item in history[index + 1:]
                             if is_user_request(item)), "")
            break
    if not previous:
        previous = next(
            (str(item.get("content") or "") for item in reversed(history) if is_user_request(item)),
            "",
        )
    if not previous:
        return query
    old = parse_intent(previous)
    if not preserve_base_slots and not explicit and not awaiting and not old.get("start_date"):
        return query
    if awaiting and not explicit:
        destination_changed = current.get("destination") not in (None, old.get("destination"))
        refining_destination = destination_changed and (
            not old.get("destination") or old["destination"] in _BROAD_DESTINATIONS
        )
        if destination_changed and not refining_destination:
            return query
        if (
            not refining_destination
            and not any(current.get(key) for key in ("start_date", "days", "travelers", "budget_cny", "relative_date"))
            and not _UNDECIDED_TRIP_DATE.search(query)
            and not destination_options(query, old.get("destination", ""))
        ):
            return query

    old_segments = [dict(seg) for seg in (old.get("city_segments") or [])]
    explicit_dest_change = _has_explicit_dest_change(clean_query)
    if (
        not explicit_dest_change
        and old.get("destination")
        and current.get("destination")
        and old.get("origin")
        and str(current["destination"]).removesuffix("市") == str(old["origin"]).removesuffix("市")
        and str(old["destination"]).removesuffix("市") != str(old["origin"]).removesuffix("市")
    ):
        current.pop("destination", None)
    preserved_segments: list[dict[str, Any]] = []
    if old_segments and not current.get("city_segments"):
        old_stay_cities = {str(seg.get("city") or "").removesuffix("市") for seg in old_segments}
        cur_dest = str(current.get("destination") or "").removesuffix("市")
        if not cur_dest or (cur_dest in old_stay_cities and not explicit_dest_change):
            preserved_segments = old_segments
            if old.get("destination"):
                current["destination"] = old["destination"]

    slots = {**old, **current}
    if not current.get("city_segments"):
        if preserved_segments:
            slots["city_segments"] = preserved_segments
        else:
            slots.pop("city_segments", None)

    if slots.get("start_date") and (current.get("start_date") or current.get("days")) and not current.get("end_date"):
        slots["end_date"] = (date.fromisoformat(slots["start_date"]) + timedelta(days=int(slots.get("days", 1)) - 1)).isoformat()

    allow_climbing = bool(re.search(r"(?:可以|能)\s*爬山|(?:不用|不需要|无需|取消)\s*(?:避开\s*)?爬山", query))
    preferences = list(dict.fromkeys(old.get("preferences", []) + current.get("preferences", [])))
    if allow_climbing:
        preferences = [pref for pref in preferences if pref != "不爬山"]

    lines = []
    if slots.get("origin"):
        lines.append(f"出发地：{slots['origin']}\n")
    if slots.get("destination"):
        lines.append(f"目的地：{slots['destination']}。")

    route_segments = slots.get("city_segments") or []
    if route_segments:
        target_days = slots.get("days")
        seg_sum = sum(int(seg.get("days") or 0) for seg in route_segments)
        emit_segments = [dict(seg) for seg in route_segments]
        if isinstance(target_days, int) and seg_sum != target_days and current.get("days") and emit_segments:
            adjusted_last = int(emit_segments[-1].get("days") or 0) + (target_days - seg_sum)
            if adjusted_last >= 1:
                emit_segments[-1]["days"] = adjusted_last
                seg_sum = target_days
            else:
                emit_segments = []
        if emit_segments and (not isinstance(target_days, int) or seg_sum == target_days):
            lines.append(
                "路线："
                + "，".join(
                    f"{'先' if idx == 0 else '再'}去{seg['city']}玩{seg['days']}天"
                    for idx, seg in enumerate(emit_segments)
                )
                + "。"
            )

    if slots.get("start_date"):
        dates = f"{slots['start_date']}至{slots['end_date']}" if slots.get("days") and slots.get("end_date") else slots["start_date"]
        lines.append(f"行期：{dates}。")
    elif awaiting and _UNDECIDED_TRIP_DATE.search(previous):
        lines.append("日期暂未确定。")
    for key, unit in (("days", "天"), ("travelers", "人"), ("budget_cny", "元")):
        if slots.get(key):
            prefix = "总预算" if key == "budget_cny" else ""
            value = slots[key]
            lines.append(f"{prefix}{value:g}{unit}。")
    if preferences:
        lines.append("已确认偏好：" + "、".join(preferences) + "。")
    if current.get("transport_mode") == "driving" or (
        not _NON_SELF_DRIVE_RE.search(clean_query)
        and (slots.get("transport_mode") == "driving" or is_self_drive_request(previous))
    ):
        lines.append("出行方式：自驾。")

    from agent.itinerary.assembler import (
        extract_requested_lodging,
        extract_requested_lodging_area,
    )

    clause_flags = _followup_clause_flags(clean_query)
    drop_rest = clause_flags["drop_rest"]
    drop_walk = clause_flags["drop_walk"]
    drop_sight_count = clause_flags["drop_sight_count"]
    drop_children = clause_flags["drop_children"]
    flip_one_way = clause_flags["flip_one_way"]
    flip_roundtrip = clause_flags["flip_roundtrip"]
    cur_lodging_hotel = extract_requested_lodging(query)
    cur_lodging_area = extract_requested_lodging_area(query)
    cancel_stay = bool(re.search(r"不住酒店|不要住宿|取消住宿|不需要住宿", query))
    lodging_edited = bool(
        cancel_stay
        or cur_lodging_hotel is not None
        or cur_lodging_area is not None
        or re.search(
            r"改住|换住|换酒店|住到|(?:酒店|住宿(?:区域|片区)?)\s*(?:换成|换为|换到|替换为|替换成|改为|改成|改到|调整为|定在|选在?|安排在)",
            query,
        )
    )
    drop_no_stay = bool(
        not cancel_stay
        and (
            cur_lodging_hotel is not None
            or cur_lodging_area is not None
            or re.search(r"住酒店|安排住宿|含\d*晚住宿|要住酒店|改为住|还是住", query)
        )
    )
    details: list[str] = []
    for raw_part in re.split(r"[，。；！？\n]", previous):
        part = re.sub(
            r"^(?:(?:同行与活动约束|已补充要求|本次补充)[：:]\s*)+",
            "",
            raw_part.strip(),
        )
        if not part or not re.search(
            r"\d{1,2}岁|长辈|老人|儿童|孩子|午休|午间休息|步行|不爬山|轮椅|过敏|无障碍|不住酒店"
            r"|每天.{0,8}景点|二等座|一等座|单程|往返|不需要返程|不用返程",
            part,
        ):
            continue
        if drop_walk and "步行" in part:
            continue
        if drop_sight_count and re.search(r"每天.{0,8}景点", part):
            continue
        if drop_rest and re.search(r"午休|午间休息", part):
            continue
        if allow_climbing and "不爬山" in part:
            continue
        if drop_children and re.search(r"儿童|孩子|小孩", part):
            continue
        if drop_no_stay and "不住酒店" in part:
            continue
        if flip_one_way and "往返" in part:
            continue
        if flip_roundtrip and re.search(r"单程|不需要返程|不用返程", part):
            continue
        details.append(part)
    if details:
        lines.append("同行与活动约束：" + "；".join(dict.fromkeys(details))[:500] + "。")

    dest_changed = bool(
        old.get("destination")
        and slots.get("destination")
        and str(old["destination"]).removesuffix("市")
        != str(slots["destination"]).removesuffix("市")
    )

    # Preserve unchanged explicit hotel/lodging-area preferences without route narration verbs.
    if not cancel_stay:
        stay_city_list = tuple(str(seg["city"]).removesuffix("市") for seg in route_segments if seg.get("city"))
        if len(stay_city_list) >= 2:
            lodging_prefs: list[str] = []
            named_cur_cities = [c for c in stay_city_list if c in query]
            for seg_city in stay_city_list:
                city_edited = lodging_edited and (not named_cur_cities or seg_city in named_cur_cities)
                if city_edited:
                    continue
                if prev_hotel := extract_requested_lodging(
                    previous, target_city=seg_city, stay_cities=stay_city_list
                ):
                    lodging_prefs.append(f"{seg_city}入住{prev_hotel}")
                elif prev_area := extract_requested_lodging_area(
                    previous, target_city=seg_city, stay_cities=stay_city_list
                ):
                    lodging_prefs.append(f"{seg_city}住{prev_area}")
            if lodging_prefs:
                lines.append("住宿偏好：" + "；".join(dict.fromkeys(lodging_prefs)) + "。")
        elif not lodging_edited and not dest_changed:
            dest_city = str(slots.get("destination") or "").removesuffix("市")
            if prev_hotel := extract_requested_lodging(previous, target_city=dest_city):
                lines.append(f"住宿偏好：入住{prev_hotel}。")
            elif prev_area := extract_requested_lodging_area(previous, target_city=dest_city):
                lines.append(f"住宿偏好：住{prev_area}。")

    # Preserve directional rail time preferences when only the other leg or another slot changed.
    prev_out_win, prev_ret_win = parse_rail_time_preferences(previous)
    cur_out_win, cur_ret_win = parse_rail_time_preferences(query)
    rail_pref_parts: list[str] = []
    if prev_out_win is not None and cur_out_win is None and (phrase := _OUTBOUND_WINDOW_PHRASE.get(prev_out_win)):
        rail_pref_parts.append(phrase)
    if prev_ret_win is not None and cur_ret_win is None and not flip_one_way and (phrase := _RETURN_WINDOW_PHRASE.get(prev_ret_win)):
        rail_pref_parts.append(phrase)
    if rail_pref_parts:
        lines.append("交通时段偏好：" + "；".join(rail_pref_parts) + "。")

    # Preserve directional station preferences across follow-up edits unless overwritten or one-way.
    prev_station_prefs = parse_rail_station_preferences(previous)
    cur_station_prefs = parse_rail_station_preferences(clean_query)
    station_pref_labels = {
        "outbound_from": ("去程出发", "站"),
        "outbound_to": ("去程到达", "站"),
        "return_from": ("返程从", "出发"),
        "return_to": ("返程到达", "站"),
    }
    station_pref_parts: list[str] = []
    for key, (prefix, suffix) in station_pref_labels.items():
        if flip_one_way and key.startswith("return_"):
            continue
        fallback_val = None if (dest_changed and key in {"outbound_to", "return_from"}) else prev_station_prefs.get(key)
        station_val = cur_station_prefs.get(key) or fallback_val
        if station_val:
            station_pref_parts.append(f"{prefix}{station_val}{suffix}")
    if station_pref_parts:
        lines.append("交通站点偏好：" + "；".join(station_pref_parts) + "。")

    if old.get("destination") == slots.get("destination") or bool(route_segments):
        from agent.maps.places import place_name_matches
        from agent.planning.requests import excluded_requested_places, requested_places

        old_wishes = requested_places(previous)
        cancelled = excluded_requested_places(query)
        kept_wishes = [
            w for w in old_wishes
            if not any(place_name_matches(w, c) or place_name_matches(c, w) for c in cancelled)
        ]
        if kept_wishes:
            lines.append("游览偏好：" + "、".join(dict.fromkeys(kept_wishes)) + "。")
    if preserve_base_slots:
        prior_notes = _extract_prior_steer_notes(
            previous,
            clean_query=clean_query,
            structured_text="\n".join(lines),
            current=current,
            old_destination=old.get("destination"),
            dest_changed=dest_changed,
            lodging_edited=lodging_edited,
            cur_station_prefs=cur_station_prefs,
            cur_out_win=cur_out_win,
            cur_ret_win=cur_ret_win,
            flip_one_way=flip_one_way,
            flip_roundtrip=flip_roundtrip,
        )
        if prior_notes:
            lines.append("已补充要求：" + "；".join(dict.fromkeys(prior_notes))[:400] + "。")
    if not lines:
        return query
    return "\n".join(lines) + "\n本次补充：" + query


_REL_EARLIER_RE = re.compile(
    r"(?:早|提前)\s*(?:(\d+(?:\.\d+)?)\s*(?:个)?小时|半\s*(?:个)?小时|(\d+)\s*分钟|一点|一班|些)"
)
_REL_LATER_RE = re.compile(
    r"(?:晚|推迟|延后)\s*(?:(\d+(?:\.\d+)?)\s*(?:个)?小时|半\s*(?:个)?小时|(\d+)\s*分钟|一点|一班|些)"
)


def _extract_reply_departure_hhmm(
    reply_text: str,
    previous_itinerary: dict[str, Any] | None,
) -> str | None:
    clock_match = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", reply_text)
    if clock_match:
        return f"{int(clock_match.group(1)):02d}:{int(clock_match.group(2)):02d}"
    code_match = re.search(r"(?<![A-Z0-9])([GDKTZCS]\d{1,5})(?!\d)", reply_text, re.IGNORECASE)
    if code_match and isinstance(previous_itinerary, dict):
        code = code_match.group(1).upper()
        for leg in previous_itinerary.get("transport") or []:
            if not isinstance(leg, dict):
                continue
            blob = " ".join(str(leg.get(k) or "") for k in ("summary", "mode")) + " " + " ".join(
                str((step or {}).get("route_name") or "")
                for step in (leg.get("route_steps") or [])
                if isinstance(step, dict)
            )
            if code in blob.upper():
                win = str(leg.get("departure_window") or "")
                win_match = re.search(r"([01]?\d|2[0-3]):([0-5]\d)", win)
                if win_match:
                    return f"{int(win_match.group(1)):02d}:{int(win_match.group(2)):02d}"
    return None


def _relative_time_delta_minutes(text: str) -> int | None:
    earlier = _REL_EARLIER_RE.search(text)
    later = _REL_LATER_RE.search(text)
    match = earlier or later
    if not match:
        return None
    sign = -1 if earlier else 1
    if match.group(1):
        return sign * max(15, round(float(match.group(1)) * 60))
    if match.group(2):
        return sign * max(10, int(match.group(2)))
    return sign * 30


def apply_reply_context(
    query: str,
    reply_to: dict[str, Any] | None,
    previous_itinerary: dict[str, Any] | None = None,
) -> str:
    """Inject inferred rail direction and relative time targets from replied cards."""
    if not query or not isinstance(reply_to, dict):
        return query
    origin_match = ORIGIN_CONTEXT_RE.match(query)
    origin_prefix = query[: origin_match.end()] if origin_match else ""
    body = query[origin_match.end() :] if origin_match else query
    stripped = strip_chat_mentions(body)
    if not stripped:
        return query

    card_type = str(reply_to.get("card_type") or "").strip().lower()
    persona = str(reply_to.get("persona") or "").strip()
    if card_type != "rail" and persona != "12306":
        return query

    rel_delta = _relative_time_delta_minutes(stripped)
    explicit_dir_match = re.search(r"去程|返程|回程", stripped)
    has_rail_cue = bool(
        rel_delta is not None
        or explicit_dir_match
        or re.search(
            r"站|出发|到达|抵达|改到|改为|改成|换成|换到|改用|早班|晚班|上午|中午|下午|晚上|傍晚"
            r"|\d{1,2}\s*[:：点时]|[GDKTZCS]\d{1,5}",
            stripped,
            re.IGNORECASE,
        )
    )
    if not has_rail_cue or re.search(r"往返|单程", stripped):
        return query

    reply_text = " ".join(
        str(reply_to.get(key) or "")
        for key in ("summary", "headline", "item_label", "excerpt")
    )
    direction = ""
    if explicit_dir_match:
        direction = "返程" if explicit_dir_match.group(0) in {"返程", "回程"} else "去程"
    elif "返程" in reply_text or "回程" in reply_text:
        direction = "返程"
    elif "去程" in reply_text:
        direction = "去程"
    else:
        dest = ""
        rail_legs: list[dict[str, Any]] = []
        if isinstance(previous_itinerary, dict):
            summary_req = previous_itinerary.get("request_summary") or {}
            dest = str(summary_req.get("destination") or "").removesuffix("市").strip()
            for leg in previous_itinerary.get("transport") or []:
                if not isinstance(leg, dict):
                    continue
                mode_text = f"{leg.get('mode') or ''} {leg.get('summary') or ''}"
                if re.search(r"高铁|动车|铁路|火车|rail|[GDKTZCS]\d{1,5}", mode_text, re.IGNORECASE):
                    rail_legs.append(leg)
        code_match = re.search(r"(?<![A-Z0-9])([GDKTZCS]\d{1,5})(?!\d)", reply_text, re.IGNORECASE)
        if code_match and len(rail_legs) >= 2:
            code = code_match.group(1).upper()
            for idx, leg in enumerate(rail_legs):
                leg_blob = " ".join(
                    str(leg.get(k) or "") for k in ("summary", "mode")
                ) + " " + " ".join(
                    str((step or {}).get("route_name") or "")
                    for step in (leg.get("route_steps") or [])
                    if isinstance(step, dict)
                )
                if code in leg_blob.upper():
                    if idx == len(rail_legs) - 1:
                        direction = "返程"
                    elif idx == 0:
                        direction = "去程"
                    break
        if not direction:
            route_match = re.search(
                r"([\u4e00-\u9fff]{2,10}?)\s*(?:\d{1,2}:\d{2})?\s*(?:至|到|->|→)\s*([\u4e00-\u9fff]{2,10})",
                reply_text,
            )
            if route_match and dest:
                from_part = route_match.group(1).strip().removesuffix("站")
                to_part = route_match.group(2).strip().removesuffix("站")
                if dest in from_part and dest not in to_part:
                    direction = "返程"
                elif dest in to_part and dest not in from_part:
                    direction = "去程"
    if not direction:
        return query

    time_clause = ""
    if rel_delta is not None:
        orig_hhmm = _extract_reply_departure_hhmm(reply_text, previous_itinerary)
        if orig_hhmm:
            hh, mm = map(int, orig_hhmm.split(":"))
            target_min = max(5 * 60, min(23 * 60 + 45, hh * 60 + mm + rel_delta))
            target_hhmm = f"{target_min // 60:02d}:{target_min % 60:02d}"
            cmp_word = "早于原" if rel_delta < 0 else "晚于原"
            time_clause = f"{direction}{target_hhmm}左右出发（{cmp_word}{orig_hhmm}）"

    mentions = _CHAT_MENTION_RE.findall(body)
    mention_prefix = (" ".join(mentions) + " ") if mentions else ""

    if explicit_dir_match:
        if time_clause:
            return f"{origin_prefix}{mention_prefix}{stripped}，{time_clause}"
        return query

    parts = [p.strip() for p in re.split(r"[，,]", stripped) if p.strip()]
    prefixed_parts: list[str] = []
    for idx, part in enumerate(parts):
        if re.search(r"去程|返程|回程", part):
            prefixed_parts.append(part)
        elif not re.match(
            r"^(?:改从|改为从|换到|改到|改为|换成|换为|到达|抵达|到|至|从|自)", part
        ) and re.fullmatch(rf"{_RAIL_STATION_CAPTURE_PAT}", part):
            prefixed_parts.append(f"{direction}改到{part}")
        elif idx == 0 or re.search(r"站|改到|改为|改成|换成|换到|到达|抵达|从", part):
            prefixed_parts.append(f"{direction}{part}")
        else:
            prefixed_parts.append(part)
    directed_body = "，".join(prefixed_parts) if prefixed_parts else f"{direction}{stripped}"
    if time_clause:
        directed_body = f"{directed_body}，{time_clause}"
    return f"{origin_prefix}{mention_prefix}{directed_body}"


def clarification_slots(query: str, slots: dict[str, Any]) -> list[str]:
    """Respect a user's explicit request to supply missing information first."""
    if not re.search(r"先问|先告诉|先不要|下一条|稍后补充|还没确定|还没有定", query):
        return []
    labels = {"destination": "目的地", "origin": "出发地", "start_date": "出发日期",
              "days": "旅行天数", "travelers": "出行人数", "budget_cny": "总预算"}
    return [label for key, label in labels.items() if not slots.get(key)]


_BARE_TEST_FILLER_RE = re.compile(
    r"^(?:测试|试一下|试试|随便看看|ping|test|testing)$",
    re.IGNORECASE,
)


def is_ambiguous_or_greeting_query(query: str, slots: dict[str, Any] | None = None) -> bool:
    """Return True for bare digits, punctuation, test fillers, or single-char fragments without a destination or task."""
    slots = slots if slots is not None else parse_intent(query)
    if any(slots.get(key) for key in ("destination", "days", "start_date", "budget_cny", "travelers")):
        return False
    body = ORIGIN_CONTEXT_RE.sub("", str(query or ""), count=1)
    body = strip_chat_mentions(body).strip()
    if not body:
        return True
    if is_travel_request(body, slots):
        return False
    if re.search(r"\d\s*[+\-*/×÷=]\s*\d", body):
        return False
    if re.fullmatch(r"[\d\s.,!?;:，。！？；：~～\-_@#￥$%^&()（）\[\]【】'\"]+", body):
        return True
    stripped_punct = re.sub(r"[\s.,!?;:，。！？；：~～\-_]+$", "", body)
    if _BARE_TEST_FILLER_RE.fullmatch(stripped_punct):
        return True
    compact = re.sub(r"[\s\W_]+", "", body, flags=re.UNICODE)
    return len(compact) <= 1


def is_travel_request(query: str, slots: dict[str, Any] | None = None) -> bool:
    slots = slots or parse_intent(query)
    return any(
        word in query
        for word in (
            "规划",
            "行程",
            "旅游",
            "旅行",
            "游",
            "玩",
            "铁路",
            "高铁",
            "火车",
            "车票",
            "机票",
            "飞机",
            "航班",
        )
    ) or bool(
        slots.get("destination")
        and (slots.get("start_date") or slots.get("days"))
        and any(word in query for word in ("安排", "出发", "天气", "小红书", "景点"))
    )


def with_weather_sample_date(
    query: str,
    slots: dict[str, Any],
    available_capabilities: set[str] | None,
) -> dict[str, Any]:
    """Give undated trip-planning requests a clearly separate forecast reference date."""

    result = dict(slots)
    if result.get("start_date"):
        result.pop("weather_sample_date", None)
        return result
    is_trip_request = any(
        word in query
        for word in ("规划", "行程", "旅游", "旅行", "游玩", "日游", "游", "玩")
    )
    if (
        not is_trip_request
        or not result.get("destination")
        or available_capabilities is None
        or "weather" not in available_capabilities
        or result.get("weather_sample_date")
    ):
        return result

    current_date = date.fromisoformat(
        str(result.get("current_date") or datetime.now(shanghai_tz()).date())
    )
    try:
        trip_days = max(1, int(result.get("days", 1)))
    except (TypeError, ValueError):
        trip_days = 1
    latest_offset = max(1, min(7, 14 - trip_days + 1))
    result["weather_sample_date"] = (
        current_date + timedelta(days=random.randint(1, latest_offset))
    ).isoformat()
    return result
