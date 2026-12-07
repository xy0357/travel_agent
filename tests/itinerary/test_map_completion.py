"""Regressions for title-independent places, route completion and domestic maps."""

import json

import httpx
import pytest

from agent.itinerary.pipeline import finalize_output
from agent.maps.enrichment import _resolve_transport_endpoint, complete_map_evidence
from agent.maps.places import (
    activity_places,
    explicit_requested_activity_places,
    queryable_place,
)
from agent.schemas import Itinerary, MapPlace
from agent.web.app import create_app
from tests.conftest import tool_call


def test_walking_cap_selects_measured_transit_alternative_without_changing_evidence():
    from agent.maps.enrichment import _select_route_for_walking_limit

    routes = [{"walking_distance_m": "4399", "duration_s": "1200"},
              {"walking_distance_m": "600", "duration_s": "1800"},
              {"duration_s": "900"}]
    assert _select_route_for_walking_limit(routes, True, "transit") is routes[1]
    assert _select_route_for_walking_limit(routes, False, "transit") is routes[0]
    assert _select_route_for_walking_limit(routes, True, "walking") is routes[0]


def test_departure_preparation_is_not_a_map_place():
    assert activity_places("出发准备") == []
    assert activity_places("出发准备（整理行李）") == []
    assert activity_places("杭州东站") == ["杭州东站"]


def test_lower_walking_route_must_also_fit_the_activity_gap():
    from agent.maps.enrichment import _select_route_for_walking_limit

    routes = [
        {"walking_distance_m": 100, "duration_s": 3600},
        {"walking_distance_m": 500, "duration_s": 1200},
        {"walking_distance_m": 50},
    ]
    assert _select_route_for_walking_limit(routes, True, "transit", 1800) is routes[1]
    assert _select_route_for_walking_limit(routes, True, "transit", 600) is None
    assert _select_route_for_walking_limit(routes, True, "transit") is routes[2]


def test_local_route_gap_uses_unique_actual_activity_occurrences(sample_itinerary):
    from agent.maps.enrichment import _local_route_time_budget

    sample_itinerary["days"][0]["items"] = [
        {"title": "西湖", "time_slot": "09:00-10:00", "place_ids": ["lake"], "source": {"kind": "inference"}},
        {"title": "孤山", "time_slot": "10:45-11:30", "place_ids": ["hill"], "source": {"kind": "inference"}},
    ]
    itinerary = Itinerary.model_validate(sample_itinerary)
    assert _local_route_time_budget(itinerary, 0, "lake", "hill", "local", "transit") == 35 * 60
    itinerary.days[0].items.append(itinerary.days[0].items[0].model_copy(deep=True))
    assert _local_route_time_budget(itinerary, 0, "lake", "hill", "local", "transit") is None
    assert _local_route_time_budget(itinerary, 0, "lake", "hill", "arrival", "transit") is None


def test_ampersand_separates_chinese_activity_places():
    assert activity_places("法喜寺 & 龙井村") == ["法喜寺", "龙井村"]
    assert activity_places("法喜寺＆龙井村") == ["法喜寺", "龙井村"]
    assert activity_places("法喜寺 & 龙井村", "meal") == []


@pytest.mark.parametrize("title,place", [
    ("参观上海博物馆（东馆）", "上海博物馆（东馆）"),
    ("上海博物馆(人民广场馆)", "上海博物馆(人民广场馆)"),
    ("苏州博物馆(本馆)", "苏州博物馆(本馆)"),
])
def test_explicit_museum_branch_survives_place_extraction(title, place):
    assert activity_places(title) == [place]


@pytest.mark.parametrize("title,place", [
    ("上海博物馆（需提前预约）", "上海博物馆"),
    ("游览孤山（不爬山）", "孤山"),
    ("西湖（雨天改期）", "西湖"),
])
def test_visit_preparation_annotation_is_not_venue_identity(title, place):
    assert activity_places(title) == [place]


def test_explicit_place_alias_in_parentheses_is_not_discarded():
    assert activity_places("西湖景区游览（断桥残雪）") == ["西湖景区", "断桥残雪"]


def test_compact_white_causeway_activity_keeps_both_place_anchors():
    assert activity_places("白堤平湖秋月") == ["白堤", "平湖秋月"]


def test_sunset_annotation_is_removed_without_changing_real_place_names():
    assert activity_places("雷峰塔日落") == ["雷峰塔景区雷峰塔"]
    assert activity_places("日落公园") == ["日落公园"]


@pytest.mark.parametrize("kind", ["arrival", "departure"])
def test_station_arrival_and_departure_events_are_not_place_queries(kind):
    assert activity_places("抵达南京南", kind) == []


def test_transport_endpoint_prefers_unique_specific_child_place():
    west_lake = MapPlace.model_validate({
        "id": "west-lake",
        "name": "杭州西湖风景名胜区",
        "query_name": "西湖",
        "geo": {"lng": 120.121358, "lat": 30.222692},
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "west"},
    })
    broken_bridge = MapPlace.model_validate({
        "id": "broken-bridge",
        "name": "杭州西湖风景名胜区-断桥残雪",
        "query_name": "断桥",
        "geo": {"lng": 120.151347, "lat": 30.258151},
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "bridge"},
    })

    assert _resolve_transport_endpoint("西湖断桥", [west_lake, broken_bridge]) is broken_bridge


def test_transport_endpoint_keeps_equal_specificity_ambiguous():
    first = MapPlace.model_validate({
        "id": "bridge-a", "name": "杭州西湖风景名胜区-断桥残雪", "query_name": "断桥",
        "geo": {"lng": 120.151347, "lat": 30.258151},
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "bridge-a"},
    })
    second = first.model_copy(update={"id": "bridge-b", "source": first.source.model_copy(update={"evidence_id": "bridge-b"})})

    assert _resolve_transport_endpoint("西湖断桥", [first, second]) is None


def test_transport_endpoint_preserves_stationless_station_alias_only_for_unique_station():
    station = MapPlace.model_validate({
        "id": "suzhou-south",
        "name": "苏州南站",
        "query_name": "苏州南站",
        "geo": {"lng": 120.799458, "lat": 31.062892},
        "source": {"kind": "tool", "tool": "data__amap_geocode"},
    })

    assert _resolve_transport_endpoint("苏州南", [station]) is station
    assert _resolve_transport_endpoint("苏州", [station]) is None
    ordinary_place = station.model_copy(update={
        "id": "pingjiang-road",
        "name": "平江路",
        "query_name": "平江路",
    })
    assert _resolve_transport_endpoint("平江路站", [ordinary_place]) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("route_available", [True, False])
async def test_explicit_museum_branch_queries_and_binds_only_selected_branch(
    sample_itinerary, route_available,
):
    sample_itinerary["request_summary"].update(destination="上海", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {"time_slot": "09:00-10:00", "title": "南京路步行街", "kind": "attraction", "source": {"kind": "knowledge"}},
        {"time_slot": "12:00-14:00", "title": "参观上海博物馆（东馆）", "kind": "attraction", "source": {"kind": "knowledge"}},
    ]
    queries, routes = [], []
    branch_call_id = None

    async def execute(calls):
        nonlocal branch_call_id
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_route":
                routes.append(args)
                data = {"mode": args["mode"], "routes": [{"duration_s": 2400, "distance_m": 11000}] if route_available else []}
            else:
                queries.append(args["address"])
                if args["address"] == "南京路步行街":
                    data = [{"id": "nanjing-road", "name": "南京路步行街", "location": "121.4799,31.2352", "level": "兴趣点"}]
                else:
                    branch_call_id = call["id"]
                    data = [
                        {"id": "B001535BBC", "name": "上海博物馆(人民广场馆)", "location": "121.475480,31.228231", "level": "兴趣点"},
                        {"id": "B0FFIFP90V", "name": "上海博物馆(东馆)", "location": "121.538745,31.219913", "level": "兴趣点"},
                    ]
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"ok": True, "tool": name, "data": data}, ensure_ascii=False)})
        return results

    previews = []
    result = await complete_map_evidence(sample_itinerary, [], execute, on_places=previews.append)

    assert "上海博物馆（东馆）" in queries
    assert "上海博物馆" not in queries
    assert result["map_pending"] == []
    museum = next(place for place in result["map_places"] if "博物馆" in place["name"])
    assert museum["poi_id"] == "B0FFIFP90V"
    assert previews[0]["map_places"] == []
    preview_museum = next(place for place in previews[-1]["map_places"] if "博物馆" in place["name"])
    assert preview_museum == {key: museum[key] for key in ("id", "name", "geo", "coordinate_system", "day_indexes")}
    assert museum["source"]["evidence_id"] == branch_call_id
    assert result["days"][0]["items"][1]["place_ids"] == [museum["id"]]
    assert len(routes) == 1
    assert routes[0]["destination"] == "121.538745,31.219913"
    coverage = result["transport_coverage"][0]
    assert coverage["status"] == ("verified" if route_available else "failed")
    assert bool(coverage["evidence_id"]) is route_available


@pytest.mark.parametrize("requested,actual", [
    ("上海博物馆（东馆）", "上海博物馆(人民广场馆)"),
    ("上海博物馆（人民广场馆）", "上海博物馆(东馆)"),
])
def test_explicit_museum_branch_does_not_bind_a_generic_query_for_another_branch(
    sample_itinerary, requested, actual,
):
    from agent.maps.places import attach_map_places

    sample_itinerary["request_summary"].update(destination="上海", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": f"参观{requested}", "kind": "attraction", "source": {"kind": "knowledge"},
    }]
    messages = geo_messages("上海博物馆", candidates=[{
        "id": "other-branch", "name": actual,
        "location": "121.475480,31.228231", "level": "兴趣点",
    }])
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"address": "上海博物馆", "city": "上海"}, ensure_ascii=False,
    )
    itinerary = Itinerary.model_validate(sample_itinerary)

    attach_map_places(itinerary, messages)

    assert itinerary.days[0].items[0].place_ids == []
    assert itinerary.map_pending == [requested]


def test_city_query_cannot_resolve_a_different_train_station():
    from agent.maps.places import intercity_city_key, place_matches

    assert not place_matches("苏州南站", "苏州")
    assert not place_matches("苏州南站", "苏州站")
    assert place_matches("苏州南站", "苏州南")
    assert place_matches("苏州南", "苏州南站")
    assert place_matches("上海松江站", "上海松江")
    assert not place_matches("上海站", "上海")
    assert place_matches("苏州南站", "苏州南站")
    assert place_matches("游览雷峰塔景区", "雷峰塔")
    assert intercity_city_key("上海虹桥站") == intercity_city_key("上海")
    assert intercity_city_key("苏州站") == intercity_city_key("苏州")
    assert intercity_city_key("虹桥站") != intercity_city_key("上海")


def test_map_queries_remove_preparation_annotations_but_preserve_entrances():
    assert activity_places("外滩（雨具准备）") == ["外滩"]
    assert activity_places("豫园游览（雨具准备）") == ["豫园"]
    assert activity_places("灵隐寺及周边") == ["灵隐寺"]
    assert activity_places("周边") == []
    assert activity_places("西湖漫步（孤山段）") == ["孤山"]
    assert activity_places("灵隐寺周边游览") == ["灵隐寺"]
    assert activity_places("杭州") == []
    assert activity_places("西湖初探") == ["西湖"]
    assert activity_places("西湖晨游") == ["西湖"]
    assert activity_places("休闲") == []
    assert not queryable_place("杭州")
    assert activity_places("拙政园（南门）") == ["拙政园（南门）"]
    assert activity_places("外滩（万国建筑博览群）") == ["外滩"]
    assert activity_places("豫园（上海城隍庙）") == ["豫园"]
    assert activity_places("抵达上海，结束行程") == []
    assert activity_places("返程列车") == []
    assert activity_places("返程前自由时间") == []
    assert activity_places("自由时间") == []
    assert activity_places("自由时间公园") == ["自由时间公园"]
    assert activity_places("午餐与返程途中休息") == []
    assert activity_places("西湖东线漫步（断桥、白堤）") == ["西湖", "断桥", "白堤"]
    assert activity_places("西湖南线（长桥公园、雷峰塔外围）") == ["西湖", "长桥公园", "雷峰塔外围"]
    assert activity_places("西湖西线游览（郭庄→净慈寺）") == ["郭庄", "净慈寺"]
    assert activity_places("孤山路Citywalk（西泠印社→北山街）") == ["西泠印社", "北山街"]
    assert activity_places("游览西湖（断桥+白堤）") == ["西湖", "断桥", "白堤"]
    assert activity_places("大雁塔（登塔+北广场）") == ["大雁塔", "大雁塔北广场"]
    assert activity_places("大雁塔（登塔+观景）") == ["大雁塔"]
    assert activity_places("城墙骑行/步行") == ["城墙"]
    assert activity_places("登大雁塔") == ["大雁塔"]
    assert activity_places("登城墙骑行/步行") == ["城墙"]
    assert activity_places("西湖景区入口至孤山") == ["西湖景区入口", "孤山"]
    assert activity_places("至善寺") == ["至善寺"]
    assert activity_places("夏至公园") == ["夏至公园"]
    assert activity_places("西湖周边景点游览") == []


def test_city_geocode_does_not_become_a_station_or_attraction_identity():
    from agent.maps.places import geocode_evidence

    messages = geo_messages("上海", candidates=[{"name": "上海站", "location": "121.45,31.25", "level": "兴趣点"}])
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps({"address": "上海", "city": "上海"})
    assert geocode_evidence(messages) == []


@pytest.mark.parametrize(
    "candidate",
    [
        {
            "name": "拙政园快递驿站",
            "formatted_address": "汉中市汉台区拙政园快递驿站",
            "type": "生活服务;物流速递;物流速递",
            "location": "107.036225,33.061925",
        },
        {
            "name": "拙政园",
            "formatted_address": "汉中市汉台区拙政园",
            "type": "风景名胜;风景名胜;景区",
            "location": "107.036225,33.061925",
        },
        {
            "name": "绍兴市上虞振能天然气有限公司",
            "formatted_address": "杭州市萧山区启迪路188号宜合大厦",
            "type": "生活服务;生活服务场所;生活服务场所",
            "location": "120.250057,30.202744",
        },
    ],
)
def test_geocode_rejects_non_place_or_wrong_city_candidate(candidate):
    from agent.maps.places import geocode_evidence

    target = "上午" if "天然气" in candidate["name"] else "拙政园"
    city = "杭州" if target == "上午" else "苏州逛园林"
    messages = geo_messages(target, candidates=[candidate])
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"address": target, "city": city}, ensure_ascii=False
    )

    assert geocode_evidence(messages) == []


def test_place_queries_strip_activity_descriptions_but_keep_ambiguous_choices():
    assert activity_places("外滩夜景漫步") == ["外滩"]
    assert activity_places("外滩夜景（蓝调时段）") == ["外滩"]
    assert activity_places("外滩（蓝调时段）") == ["外滩"]
    assert activity_places("西湖晨景") == ["西湖"]
    assert activity_places("拙政园核心景点游览") == ["拙政园"]
    assert queryable_place("拙政园核心景点")
    assert not queryable_place("苏州核心景点")
    assert activity_places("苏州核心景点游览") == []
    assert activity_places("游览西湖（苏堤及断桥）") == ["西湖", "苏堤", "断桥"]
    assert activity_places("豫园或城隍庙") == ["豫园或城隍庙"]
    assert activity_places("陆家嘴三件套") == ["陆家嘴三件套"]
    assert not queryable_place("豫园或城隍庙")
    assert not queryable_place("人文建筑")
    assert not queryable_place("上午")
    assert not queryable_place("返程前最后")
    assert queryable_place("诺日朗瀑布")
    assert activity_places("宋城（表演、购物）") == ["宋城"]
    assert activity_places("自由活动与购物") == []
    assert activity_places("表演") == []
    assert not queryable_place("购物")


def test_unresolved_group_activity_is_a_structured_title_error(sample_itinerary):
    from agent.itinerary.validation import check_itinerary

    sample_itinerary["days"] = [sample_itinerary["days"][0]]
    sample_itinerary["days"][0]["items"] = [{
        "time_slot": "09:00-10:00",
        "title": "陆家嘴三件套",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]

    checked = check_itinerary(sample_itinerary)

    issue = next(
        error for error in checked["field_errors"]
        if error.get("code") == "ambiguous_activity_place"
    )
    assert issue["path"] == "/days/0/items/0/title"
    assert issue["expected"] == ["陆家嘴三件套"]
    assert "成员未明确时应先澄清" in issue["message"]
    assert "模型新增的可选活动" in issue["message"]


def test_ordinary_single_place_is_still_mappable_and_not_ambiguous(sample_itinerary):
    from agent.itinerary.validation import check_itinerary
    from agent.maps.places import attach_map_places

    sample_itinerary["request_summary"].update(destination="上海", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["days"] = [sample_itinerary["days"][0]]
    sample_itinerary["days"][0]["items"] = [{
        "time_slot": "09:00-10:00",
        "title": "外滩",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    messages = geo_messages("外滩", candidates=[{
        "id": "bund", "name": "外滩", "location": "121.490,31.240",
        "level": "兴趣点",
    }])
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"address": "外滩", "city": "上海"}, ensure_ascii=False
    )
    itinerary = Itinerary.model_validate(sample_itinerary)

    attach_map_places(itinerary, messages)
    checked = check_itinerary(itinerary.model_dump(mode="json"))

    assert itinerary.days[0].items[0].place_ids
    assert itinerary.map_pending == []
    assert not any(
        error.get("code") == "ambiguous_activity_place"
        and error.get("path") == "/days/0/items/0/title"
        for error in checked["field_errors"]
    )


@pytest.mark.asyncio
async def test_unresolved_group_stays_pending_without_geocode_or_route_guess(
    sample_itinerary,
):
    sample_itinerary["request_summary"].update(destination="上海", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["days"] = [sample_itinerary["days"][0]]
    sample_itinerary["days"][0]["items"] = [
        {
            "time_slot": "09:00-10:00", "title": "外滩", "kind": "attraction",
            "source": {"kind": "knowledge"},
        },
        {
            "time_slot": "10:15-11:15", "title": "陆家嘴三件套", "kind": "attraction",
            "source": {"kind": "knowledge"},
        },
    ]
    messages = geo_messages("外滩", candidates=[{
        "id": "bund", "name": "外滩", "location": "121.490,31.240",
        "level": "兴趣点",
    }])
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"address": "外滩", "city": "上海"}, ensure_ascii=False
    )
    nearby = geo_messages("陆家嘴", candidates=[{
        "id": "area", "name": "陆家嘴", "location": "121.502,31.240",
        "level": "兴趣点",
    }])
    nearby[0]["tool_calls"][0]["id"] = "geo-area"
    nearby[1]["tool_call_id"] = "geo-area"
    nearby[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"address": "陆家嘴", "city": "上海"}, ensure_ascii=False
    )
    messages.extend(nearby)
    attempted_calls = []

    async def execute(calls):
        attempted_calls.extend(calls)
        return []

    result = await complete_map_evidence(sample_itinerary, messages, execute)

    group_item = result["days"][0]["items"][1]
    assert group_item["place_ids"] == []
    assert result["map_pending"] == ["陆家嘴三件套"]
    assert [place["name"] for place in result["map_places"]] == ["外滩"]
    assert result["transport_coverage"][0]["status"] == "deferred"
    assert not any(
        call["function"]["name"] == "data__amap_route"
        for call in attempted_calls
    )
    assert not any(
        "三件套" in json.loads(call["function"]["arguments"]).get("address", "")
        for call in attempted_calls
        if call["function"]["name"] == "data__amap_geocode"
    )


def test_map_queries_keep_venues_and_ignore_standalone_preferences():
    assert activity_places("西湖环湖漫步（含孤山）") == ["西湖", "孤山"]
    assert activity_places("雷峰塔登高（不爬山，仅登顶观景台）") == ["雷峰塔"]
    assert activity_places("灵隐寺祈福与周边漫步") == ["灵隐寺"]
    assert activity_places("不爬山") == []
    assert activity_places("仅登顶观景台") == []
    assert activity_places("西湖边茶歇（孤山附近）") == []


@pytest.mark.asyncio
async def test_explicit_parent_place_in_grouped_title_is_geocoded(sample_itinerary):
    sample_itinerary["request_summary"]["destination"] = "杭州"
    sample_itinerary["request_summary"]["origin"] = None
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "孤山公园（苏堤段）",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    queried_addresses = []

    async def execute(calls):
        results = []
        for call in calls:
            arguments = json.loads(call["function"]["arguments"])
            address = arguments["address"]
            queried_addresses.append(address)
            candidates = [{
                "formatted_address": "浙江省杭州市西湖区孤山",
                "location": "120.142752,30.251897",
                "level": "地名地址信息;自然地名;山",
            }] if address == "孤山" else []
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": candidates}, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(
        sample_itinerary,
        [{"role": "user", "content": "想去杭州的孤山和苏堤"}],
        execute,
        max_calls=3,
    )

    assert "孤山" in queried_addresses
    assert "孤山公园" not in queried_addresses
    assert any(place["query_name"] == "孤山" for place in result["map_places"])


@pytest.mark.asyncio
async def test_named_attraction_with_core_sight_description_is_geocoded(sample_itinerary):
    sample_itinerary["request_summary"].update(destination="苏州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "拙政园核心景点游览",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    queried_addresses = []

    async def execute(calls):
        results = []
        for call in calls:
            arguments = json.loads(call["function"]["arguments"])
            queried_addresses.append(arguments["address"])
            candidates = [{
                "id": "zhuozhengyuan",
                "name": "拙政园",
                "formatted_address": "江苏省苏州市姑苏区东北街178号",
                "location": "120.6319,31.3260",
                "level": "风景名胜;风景名胜;景区",
            }] if arguments["address"] == "拙政园" else []
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": candidates}, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(
        sample_itinerary,
        [{"role": "user", "content": "想去苏州拙政园核心景点"}],
        execute,
        max_calls=3,
    )

    assert queried_addresses == ["拙政园"]
    assert result["map_pending"] == []
    assert result["days"][0]["items"][0]["place_ids"]
    assert result["map_places"][0]["query_name"] == "拙政园"


@pytest.mark.asyncio
async def test_round_trip_rail_and_local_routes_bind_after_places_and_stations_resolve(
    sample_itinerary,
):
    sample_itinerary["request_summary"].update(
        origin="上海", destination="苏州", start_date="2026-10-28",
        end_date="2026-10-28", travelers=1, budget_cny=800,
    )
    sample_itinerary["transport"] = []
    sample_itinerary["transport_coverage"] = []
    sample_itinerary["map_places"] = []
    sample_itinerary["days"][0].update(date="2026-10-28", items=[
        {"title": "平江路历史街区游览", "kind": "attraction", "source": {"kind": "knowledge"}},
        {"title": "拙政园核心景点游览", "kind": "attraction", "source": {"kind": "knowledge"}},
    ])

    candidates = {
        "G100": {
            "train_no": "G100", "start_date": "2026-10-28", "start_train_code": "G100",
            "start_time": "08:00", "arrive_time": "08:30", "lishi": "00:30",
            "from_station": "上海松江", "to_station": "苏州南",
            "prices": [{"seat_name": "二等座", "price": 30, "num": "有"}],
        },
        "G101": {
            "train_no": "G101", "start_date": "2026-10-28", "start_train_code": "G101",
            "start_time": "18:00", "arrive_time": "18:30", "lishi": "00:30",
            "from_station": "苏州南", "to_station": "上海松江",
            "prices": [{"seat_name": "二等座", "price": 30, "num": "有"}],
        },
    }
    messages = [{"role": "user", "content": "上海苏州当天往返，查二等座车次"}]
    for call_id, origin, destination, train_code in (
        ("rail-out", "上海", "苏州", "G100"),
        ("rail-return", "苏州", "上海", "G101"),
    ):
        candidate = candidates[train_code]
        messages.extend([
            tool_call(call_id, "rail__get-tickets", {
                "date": "2026-10-28", "fromStation": origin,
                "toStation": destination,
            }),
            {
                "role": "tool", "tool_call_id": call_id,
                "content": json.dumps({
                    "ok": True, "tool": "rail__get-tickets", "data": [candidate],
                }, ensure_ascii=False),
            },
        ])
        source = {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": call_id}
        sample_itinerary["transport"].append({
            "mode": "高铁", "from_name": f"{candidate['from_station']}站",
            "to_name": f"{candidate['to_station']}站",
            "duration_min": 30, "fare_cny": 30,
            "departure_window": f"{candidate['start_time']}-{candidate['arrive_time']}",
            "summary": f"{train_code}次，{candidate['start_time']}-{candidate['arrive_time']}，二等座 ¥30",
            "route_steps": [{
                "time_window": f"{candidate['start_time']}-{candidate['arrive_time']}",
                "mode": "高铁", "from_name": f"{candidate['from_station']}站",
                "to_name": f"{candidate['to_station']}站", "route_name": train_code,
                "duration_min": 30, "fare_cny": 30,
                "instruction": f"乘坐{train_code}次列车二等座。", "source": source,
            }],
            "source": source,
        })

    coordinates = {
        "平江路历史街区": (120.6345, 31.3140),
        "拙政园": (120.6292, 31.3242),
        "苏州南站": (120.7995, 31.0629),
    }
    route_queries = []

    async def execute(calls):
        results = []
        for call in calls:
            function = call["function"]["name"]
            arguments = json.loads(call["function"]["arguments"])
            if function == "data__amap_geocode":
                name = arguments["address"]
                lng, lat = coordinates[name]
                data = [{
                    "id": f"poi-{name}", "name": name,
                    "formatted_address": f"江苏省苏州市{name}",
                    "location": f"{lng},{lat}", "level": "兴趣点",
                    "type": "交通设施服务;火车站;火车站" if "站" in name else "风景名胜;风景名胜;景区",
                }]
            else:
                route_queries.append(arguments)
                data = {"mode": arguments["mode"], "routes": [{
                    "duration_s": 600, "distance_m": 1200, "fare_cny": 2,
                }]}
            results.append({
                "role": "tool", "tool_call_id": call["id"],
                "content": json.dumps({"ok": True, "tool": function, "data": data}, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(
        sample_itinerary, messages, execute, max_calls=20,
    )

    assert {place["query_name"] for place in result["map_places"]} == {
        "平江路历史街区", "拙政园", "苏州南站",
    }
    assert len(route_queries) == 3
    assert len(result["transport_coverage"]) == 5
    assert all(leg["status"] == "verified" for leg in result["transport_coverage"])
    rail_coverage = [leg for leg in result["transport_coverage"] if leg["kind"] == "intercity"]
    assert len(rail_coverage) == 2
    assert {leg["evidence_id"] for leg in rail_coverage} == {"rail-out", "rail-return"}


def test_combined_place_titles_split_plus_separated_pois_and_strip_descriptive_suffixes():
    assert activity_places("西湖游船 + 三潭印月岛") == ["西湖", "三潭印月"]
    assert activity_places("西湖茶歇") == ["西湖"]
    assert activity_places("雷峰塔 + 孤山路") == ["雷峰塔", "孤山路"]
    assert activity_places("西湖断桥 + 白堤") == ["西湖断桥", "白堤"]
    assert activity_places("平湖秋月 + 西泠印社外围") == ["平湖秋月", "西泠印社外围"]
    assert activity_places("孤山深度") == ["孤山"]
    assert activity_places("雷峰塔远眺") == ["雷峰塔"]
    assert activity_places("植物园吸氧（玉泉鱼跃）") == ["植物园"]
    # A real POI named inside parentheses stays a separate place anchor.
    assert activity_places("孤山路Citywalk（西泠印社）") == ["孤山路", "西泠印社"]


@pytest.mark.parametrize(("title", "expected"), [
    ("西湖环湖观光车", ["西湖"]),
    ("西湖观光车", ["西湖"]),
    ("三潭印月游船", ["三潭印月"]),
])
def test_transport_experience_suffix_keeps_only_the_explicit_base_place(title, expected):
    assert activity_places(title) == expected


def test_compact_title_splits_only_when_it_exactly_joins_explicit_requested_places():
    title = "游览西湖断桥"
    assert explicit_requested_activity_places(title, "activity", ["西湖", "断桥"]) == [
        "西湖", "断桥"
    ]
    assert explicit_requested_activity_places(title, "activity", ["西湖"]) == [
        "西湖断桥"
    ]
    assert explicit_requested_activity_places(
        "游览西湖断桥残雪", "activity", ["西湖", "断桥"]
    ) == ["西湖断桥残雪"]


@pytest.mark.asyncio
async def test_compact_explicit_hangzhou_wishes_resolve_as_separate_map_points(sample_itinerary):
    sample_itinerary["request_summary"]["destination"] = "杭州"
    sample_itinerary["request_summary"]["origin"] = None
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "游览西湖断桥",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }, {
        "title": "苏堤春晓",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    messages = [{
        "role": "user",
        "content": "想去西湖和断桥，安排游览西湖断桥。",
    }]
    queried_addresses = []

    async def execute(calls):
        results = []
        for call in calls:
            args = json.loads(call["function"]["arguments"])
            if call["function"]["name"] == "data__amap_route":
                results.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps({
                        "ok": True,
                        "tool": "data__amap_route",
                        "data": [],
                    }, ensure_ascii=False),
                })
                continue
            address = args["address"]
            queried_addresses.append(address)
            candidates = {
                "西湖": [{
                    "id": "west-lake",
                    "name": "杭州西湖风景名胜区",
                    "formatted_address": "杭州市西湖区龙井路1号杭州西湖风景名胜区",
                    "location": "120.121358,30.222692",
                    "level": "兴趣点",
                    "type": "风景名胜;风景名胜;国家级景点",
                }],
                "断桥": [{
                    "id": "broken-bridge",
                    "name": "杭州西湖风景名胜区-断桥残雪",
                    "formatted_address": "杭州市西湖区龙井路1号杭州西湖风景名胜区内断桥残雪",
                    "location": "120.151347,30.258151",
                    "level": "兴趣点",
                    "type": "风景名胜;风景名胜;国家级景点",
                }],
                "苏堤春晓": [{
                    "id": "su-causeway",
                    "name": "杭州西湖风景名胜区-苏堤春晓",
                    "formatted_address": "杭州市西湖区杭州西湖风景名胜区内苏堤春晓",
                    "location": "120.137960,30.243880",
                    "level": "兴趣点",
                    "type": "风景名胜;风景名胜相关;旅游景点",
                }],
            }.get(address, [])
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({
                    "ok": True,
                    "tool": "data__amap_geocode",
                    "data": candidates,
                }, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, messages, execute)

    assert {"西湖", "断桥", "苏堤春晓"}.issubset(set(queried_addresses))
    assert {(place["query_name"], place["poi_id"]) for place in result["map_places"]} == {
        ("西湖", "west-lake"),
        ("断桥", "broken-bridge"),
        ("苏堤春晓", "su-causeway"),
    }
    assert result["days"][0]["items"][0]["place_ids"] == [
        place["id"] for place in result["map_places"]
        if place["query_name"] in {"西湖", "断桥"}
    ]
    assert result["map_pending"] == []
    inter_attraction = next(
        leg for leg in result["transport_coverage"]
        if leg["from_name"] == "西湖断桥" and leg["to_name"] == "苏堤春晓"
    )
    assert inter_attraction["status"] == "failed"
    assert inter_attraction.get("evidence_id") is None


@pytest.mark.asyncio
async def test_compact_white_causeway_title_queries_each_point_and_keeps_ambiguous_one_pending(
    sample_itinerary,
):
    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "白堤平湖秋月", "kind": "attraction",
        "source": {"kind": "knowledge"},
    }, {
        "title": "苏堤春晓", "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    messages = [{"role": "user", "content": "想去白堤和平湖秋月。"}]
    geocode_queries = []

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            arguments = json.loads(call["function"]["arguments"])
            if name == "data__amap_route":
                data = {"mode": arguments["mode"], "routes": []}
            else:
                address = arguments["address"]
                geocode_queries.append(address)
                if "白堤" in address:
                    data = [{
                        "id": "B0FFFTYEG4", "name": "白堤",
                        "formatted_address": "杭州市西湖区西湖风景区白堤",
                        "location": "120.149189,30.255701", "level": "兴趣点",
                        "type": "风景名胜;风景名胜;国家级景点",
                    }]
                elif "平湖秋月" in address:
                    data = [
                        {
                            "id": "B0HU44IKRD", "name": "平湖秋月碑亭",
                            "formatted_address": "杭州市西湖区孤山路平湖秋月碑亭",
                            "location": "120.146142,30.252244", "level": "兴趣点",
                            "type": "风景名胜;风景名胜相关;旅游景点",
                        },
                        {
                            "id": "B0HRAZLQAZ", "name": "平湖秋月店",
                            "formatted_address": "杭州市西湖区孤山路平湖秋月店",
                            "location": "120.146136,30.252178", "level": "兴趣点",
                            "type": "餐饮服务;餐饮相关;餐饮相关",
                        },
                    ]
                else:
                    data = []
            results.append({
                "role": "tool", "tool_call_id": call["id"],
                "content": json.dumps(
                    {"ok": True, "tool": name, "data": data}, ensure_ascii=False
                ),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, messages, execute)

    assert "白堤" in geocode_queries
    assert "平湖秋月" in geocode_queries
    white_causeway = next(
        place for place in result["map_places"] if place["poi_id"] == "B0FFFTYEG4"
    )
    assert white_causeway["query_name"] == "白堤"
    assert result["days"][0]["items"][0]["place_ids"] == [white_causeway["id"]]
    assert "平湖秋月" in result["map_pending"]
    assert all(
        place["poi_id"] not in {"B0HU44IKRD", "B0HRAZLQAZ"}
        for place in result["map_places"]
    )
    finalized, _issues = finalize_output(result, messages)
    final_white_causeway = next(
        place for place in finalized["map_places"]
        if place["poi_id"] == "B0FFFTYEG4"
    )
    assert finalized["days"][0]["items"][0]["place_ids"] == [
        final_white_causeway["id"]
    ]
    assert "平湖秋月" in finalized["map_pending"]


@pytest.mark.asyncio
async def test_grouped_route_title_binds_only_exact_child_places(sample_itinerary):
    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "西湖东线（孤山→白堤）",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }, {
        "title": "西湖",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    messages = [{
        "role": "user",
        "content": "想去杭州西湖、孤山和白堤，安排西湖东线（孤山→白堤）。",
    }]
    queried_addresses = []

    async def execute(calls):
        results = []
        for call in calls:
            args = json.loads(call["function"]["arguments"])
            name = call["function"]["name"]
            if name == "data__amap_route":
                data = {"mode": args["mode"], "routes": []}
            else:
                queried_addresses.append(args["address"])
                candidates = {
                    "西湖": [{
                        "id": "west-lake",
                        "name": "杭州市西湖风景名胜区",
                        "formatted_address": "杭州市西湖区龙井路1号",
                        "location": "120.121358,30.222692",
                        "level": "兴趣点",
                        "type": "风景名胜;风景名胜;国家级景点",
                    }],
                    "孤山": [{
                        "id": "gushan-road",
                        "name": "孤山路",
                        "formatted_address": "杭州市西湖区孤山路",
                        "location": "120.140000,30.251000",
                        "level": "道路",
                    }],
                    "白堤": [{
                        "id": "white-embankment",
                        "name": "杭州市西湖风景名胜区-白堤",
                        "formatted_address": "杭州市西湖区白堤",
                        "location": "120.145000,30.255000",
                        "level": "兴趣点",
                        "type": "风景名胜;风景名胜;景点",
                    }],
                }.get(args["address"].removeprefix("杭州 "), [])
                data = candidates
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({
                    "ok": True,
                    "tool": name,
                    "data": data,
                }, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, messages, execute)

    assert {"西湖", "孤山", "白堤"}.issubset(set(queried_addresses))
    grouped_item = result["days"][0]["items"][0]
    assert grouped_item["place_ids"] == [
        place["id"] for place in result["map_places"]
        if place["query_name"] == "白堤"
    ]
    assert len(grouped_item["place_ids"]) == 1
    west_lake_id = next(
        place["id"] for place in result["map_places"]
        if place["query_name"] == "西湖"
    )
    assert result["days"][0]["items"][1]["place_ids"] == [west_lake_id]
    assert west_lake_id not in grouped_item["place_ids"]
    assert "孤山" in result["map_pending"]
    assert not any(place["query_name"] == "孤山" for place in result["map_places"])
    assert not any(place["query_name"] == "孤山路" for place in result["map_places"])


@pytest.mark.parametrize(
    ("exact_candidate", "expected_pending"),
    [
        ({"name": "灵隐寺", "location": "120.101406,30.240826"}, []),
        (
            {"name": "杭州西湖风景名胜区-北高峰索道", "location": "120.106486,30.243212"},
            ["灵隐寺"],
        ),
    ],
)
@pytest.mark.asyncio
async def test_explicit_unresolved_place_gets_bounded_city_exact_retry(
    sample_itinerary, exact_candidate, expected_pending
):
    sample_itinerary["request_summary"]["destination"] = "杭州"
    sample_itinerary["request_summary"]["origin"] = None
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {"title": "西湖", "kind": "attraction", "source": {"kind": "knowledge"}},
        {"title": "灵隐寺", "kind": "attraction", "source": {"kind": "knowledge"}},
    ]
    messages = [{"role": "user", "content": "想去西湖和灵隐寺。"}]
    queries = []

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_route":
                data = {"mode": "transit", "routes": []}
            else:
                address = args["address"]
                queries.append(address)
                if address == "西湖":
                    data = [{
                        "id": "west-lake",
                        "name": "西湖",
                        "location": "120.144302,30.246255",
                        "level": "兴趣点",
                        "type": "地名地址信息;自然地名;湖泊",
                    }]
                elif address == "灵隐寺":
                    data = None
                elif address == "杭州 西湖 灵隐寺":
                    data = [{
                        "name": "杭州西湖风景名胜区-北高峰索道",
                        "location": "120.106486,30.243212",
                        "level": "兴趣点",
                    }]
                elif address == "杭州 灵隐寺":
                    data = [
                        {
                            **exact_candidate,
                            "id": "lingyin-candidate",
                            "formatted_address": "杭州市西湖区法云弄1号" + exact_candidate["name"],
                            "level": "兴趣点",
                            "type": "风景名胜;风景名胜;国家级景点",
                        }
                    ]
                else:
                    data = None
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"ok": True, "tool": name, "data": data}, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, messages, execute)

    assert "杭州 西湖 灵隐寺" in queries
    assert "杭州 灵隐寺" in queries
    assert result["map_pending"] == expected_pending
    coverage = next(
        leg for leg in result["transport_coverage"]
        if leg["from_name"] == "西湖" and leg["to_name"] == "灵隐寺"
    )
    assert coverage["status"] != "verified"


@pytest.mark.asyncio
async def test_scheduled_unrequested_pending_place_gets_city_exact_retry(sample_itinerary):
    sample_itinerary["request_summary"]["destination"] = "杭州"
    sample_itinerary["request_summary"]["origin"] = None
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {"title": "灵隐寺", "kind": "attraction", "source": {"kind": "knowledge"}},
    ]
    messages = [{"role": "user", "content": "安排杭州一日游。"}]
    queries = []

    async def execute(calls):
        results = []
        for call in calls:
            args = json.loads(call["function"]["arguments"])
            address = args["address"]
            queries.append(address)
            data = None
            if address == "杭州 灵隐寺":
                data = [{
                    "id": "lingyin-exact",
                    "name": "灵隐寺",
                    "location": "120.101406,30.240826",
                    "formatted_address": "杭州市西湖区法云弄1号",
                    "level": "兴趣点",
                    "type": "风景名胜;风景名胜;国家级景点",
                }]
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"ok": True, "tool": call["function"]["name"], "data": data}, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, messages, execute)

    assert "杭州 灵隐寺" in queries
    assert result["map_pending"] == []


def test_official_museum_alias_rejects_nearby_subsites_and_transit_stops():
    from agent.maps.places import geocode_evidence

    messages = geo_messages("杜甫草堂", candidates=[
        {"name": "成都杜甫草堂博物馆", "location": "104.028514,30.660153", "level": "兴趣点"},
        {"name": "杜甫草堂-梅园", "location": "104.026830,30.661185", "level": "兴趣点"},
        {"name": "杜甫草堂(地铁站)", "location": "104.030327,30.662522", "level": "兴趣点"},
    ])
    places = geocode_evidence(messages)
    assert len(places) == 1
    assert places[0]["name"] == "成都杜甫草堂博物馆"
    assert places[0]["target"] == "杜甫草堂"

    messages = geo_messages("杜甫草堂", candidates=[
        {"name": "杜甫草堂-梅园", "location": "104.026830,30.661185", "level": "兴趣点"},
        {"name": "杜甫草堂(地铁站)", "location": "104.030327,30.662522", "level": "兴趣点"},
    ])
    assert geocode_evidence(messages) == []


def test_hangzhou_parent_and_broken_bridge_resolve_only_unique_official_candidates():
    from agent.maps.places import geocode_evidence

    messages = geo_messages("西湖", candidates=[
        {"name": "杭州西湖风景名胜区", "location": "120.121358,30.222692", "level": "兴趣点"},
        {"name": "杭州西湖风景名胜区-断桥残雪", "location": "120.151347,30.258151", "level": "兴趣点"},
        {"name": "西湖手划船断桥码头", "location": "120.150606,30.257142", "level": "兴趣点"},
    ])
    places = geocode_evidence(messages)
    assert [(place["name"], place["target"]) for place in places] == [
        ("杭州西湖风景名胜区", "西湖")
    ]

    messages = geo_messages("断桥", candidates=[
        {"name": "杭州西湖风景名胜区-断桥残雪", "location": "120.151347,30.258151", "level": "兴趣点"},
        {"name": "西湖手划船断桥码头", "location": "120.150606,30.257142", "level": "兴趣点"},
        {"name": "断桥幼儿园", "location": "120.151054,30.261118", "level": "兴趣点"},
    ])
    places = geocode_evidence(messages)
    assert [(place["name"], place["target"]) for place in places] == [
        ("杭州西湖风景名胜区-断桥残雪", "断桥")
    ]


def _hangzhou_three_pools_candidates():
    return [
        {
            "id": "three-pools-official",
            "name": "杭州西湖风景名胜区-三潭印月",
            "formatted_address": "杭州市西湖区西湖风景名胜区内三潭印月",
            "location": "120.146000,30.238000",
            "level": "兴趣点",
            "type": "风景名胜;风景名胜;旅游景点",
        },
        {
            "id": "three-pools-dock",
            "name": "三潭印月码头",
            "location": "120.146100,30.238100",
            "level": "兴趣点",
            "type": "交通设施;港口码头;码头",
        },
        {
            "id": "flower-harbor-dock",
            "name": "花港观鱼码头",
            "location": "120.140000,30.235000",
            "level": "兴趣点",
            "type": "交通设施;港口码头;码头",
        },
        {
            "id": "three-pools-pavilion",
            "name": "三潭印月御碑亭",
            "location": "120.146200,30.238200",
            "level": "兴趣点",
            "type": "风景名胜;风景名胜相关;旅游景点",
        },
        {
            "id": "lakeside-direction-dock",
            "name": "西湖湖滨方向码头",
            "location": "120.150000,30.250000",
            "level": "兴趣点",
            "type": "交通设施;港口码头;码头",
        },
    ]


def test_hangzhou_three_pools_alias_resolves_only_the_official_candidate():
    from agent.maps.places import geocode_evidence, place_alias_matches, place_matches

    official_name = "杭州西湖风景名胜区-三潭印月"
    alias = "西湖三潭印月"
    messages = geo_messages(alias, candidates=_hangzhou_three_pools_candidates())

    places = geocode_evidence(messages)

    assert place_alias_matches(alias, official_name)
    assert place_alias_matches(official_name, alias)
    assert not place_matches(official_name, alias)
    assert place_matches(alias, official_name)
    assert [(place["name"], place["target"], place["poi_id"], place["evidence_id"])
            for place in places] == [
        (official_name, alias, "three-pools-official", "geo")
    ]


def test_hangzhou_three_pools_monument_candidate_stays_pending(sample_itinerary):
    from agent.maps.places import attach_map_places

    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["transport_coverage"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "三潭印月",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    monument = {
        "id": "three-pools-monument",
        "name": "杭州西湖风景名胜区-三潭印月御碑亭",
        "formatted_address": "杭州市西湖区西湖风景名胜区内三潭印月御碑亭",
        "location": "120.146200,30.238200",
        "level": "兴趣点",
        "type": "风景名胜;风景名胜相关;旅游景点",
    }
    messages = [
        {"role": "user", "content": "想去三潭印月。"},
        *geo_messages("三潭印月", candidates=[monument]),
    ]
    itinerary = Itinerary.model_validate(sample_itinerary)

    attach_map_places(itinerary, messages)

    assert itinerary.map_places == []
    assert itinerary.map_pending == ["三潭印月"]


def test_hangzhou_three_pools_duplicate_official_candidates_stay_pending(sample_itinerary):
    from agent.maps.places import attach_map_places

    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["transport_coverage"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "西湖三潭印月",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    official, *_ = _hangzhou_three_pools_candidates()
    duplicate = {**official, "id": "three-pools-duplicate", "location": "120.147000,30.239000"}
    messages = [
        {"role": "user", "content": "安排西湖三潭印月。"},
        *geo_messages("西湖三潭印月", candidates=[official, duplicate]),
    ]
    itinerary = Itinerary.model_validate(sample_itinerary)

    attach_map_places(itinerary, messages)

    assert itinerary.map_places == []
    assert itinerary.map_pending == ["西湖三潭印月"]


@pytest.mark.asyncio
async def test_hangzhou_three_pools_unique_endpoint_queries_route_and_binds_evidence(
    sample_itinerary,
):
    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["transport_coverage"] = []
    sample_itinerary["days"][0]["items"] = [
        {
            "time_slot": "09:00-10:00",
            "title": "白堤",
            "kind": "attraction",
            "source": {"kind": "knowledge"},
        },
        {
            "time_slot": "10:00-11:00",
            "title": "西湖三潭印月",
            "kind": "attraction",
            "source": {"kind": "knowledge"},
        },
    ]
    geocode_ids = {}
    route_queries = []

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_route":
                route_queries.append(args)
                data = {
                    "mode": "transit",
                    "routes": [{
                        "duration_s": 720,
                        "distance_m": 1800,
                        "geometry": "120.139000,30.249000;120.146000,30.238000",
                    }],
                }
            else:
                geocode_ids[args["address"]] = call["id"]
                if "西湖三潭印月" in args["address"]:
                    candidates = _hangzhou_three_pools_candidates()
                else:
                    candidates = [{
                        "id": "white-causeway-official",
                        "name": "杭州西湖风景名胜区-白堤",
                        "location": "120.139000,30.249000",
                        "level": "兴趣点",
                        "type": "风景名胜;风景名胜;国家级景点",
                    }]
                data = candidates
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"ok": True, "tool": name, "data": data}, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, [], execute)

    three_pools = next(
        place for place in result["map_places"]
        if place["query_name"] == "西湖三潭印月"
    )
    white_causeway = next(
        place for place in result["map_places"]
        if place["query_name"] == "白堤"
    )
    assert three_pools["poi_id"] == "three-pools-official"
    assert three_pools["source"]["evidence_id"] == geocode_ids["西湖三潭印月"]
    assert white_causeway["poi_id"] == "white-causeway-official"
    assert result["map_pending"] == []
    assert len(route_queries) == 1
    assert route_queries[0]["origin"] == "120.139,30.249"
    assert route_queries[0]["destination"] == "120.146,30.238"
    coverage = next(
        leg for leg in result["transport_coverage"]
        if leg["from_name"] == "白堤" and leg["to_name"] == "西湖三潭印月"
    )
    assert coverage["status"] == "verified"
    assert coverage["evidence_id"] == result["transport"][0]["source"]["evidence_id"]


def test_hangzhou_map_points_bind_unique_geocode_evidence_and_activity_ids(
    sample_itinerary,
):
    from agent.maps.places import attach_map_places

    sample_itinerary["request_summary"].update(destination="杭州", origin="南京")
    sample_itinerary["transport"] = []
    sample_itinerary["transport_coverage"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "西湖景区游览（断桥残雪）",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    messages = [{"role": "user", "content": "想去西湖和断桥残雪"}]
    geocodes = [
        (
            "hangzhou-west-lake",
            "西湖",
            {
                "id": "west-lake",
                "name": "西湖",
                "location": "120.144302,30.246255",
                "level": "兴趣点",
            },
        ),
        (
            "hangzhou-broken-bridge",
            "断桥残雪",
            {
                "id": "broken-bridge",
                "name": "杭州西湖风景名胜区-断桥残雪",
                "location": "120.151347,30.258151",
                "level": "兴趣点",
            },
        ),
    ]
    for call_id, address, candidate in geocodes:
        messages.extend([
            tool_call(
                call_id,
                "data__amap_geocode",
                {"address": address, "city": "杭州"},
            ),
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(
                    {
                        "ok": True,
                        "tool": "data__amap_geocode",
                        "data": [candidate],
                    },
                    ensure_ascii=False,
                ),
            },
        ])

    itinerary = Itinerary.model_validate(sample_itinerary)
    attach_map_places(itinerary, messages)

    places_by_query = {place.query_name: place for place in itinerary.map_places}
    assert set(places_by_query) == {"西湖", "断桥残雪"}
    item = itinerary.days[0].items[0]
    for query_name, expected_geo in (
        ("西湖", {"lng": 120.144302, "lat": 30.246255}),
        ("断桥残雪", {"lng": 120.151347, "lat": 30.258151}),
    ):
        place = places_by_query[query_name]
        evidence_id = place.source.evidence_id
        matching_calls = [
            call
            for message in messages
            for call in message.get("tool_calls", [])
            if call.get("id") == evidence_id
            and call.get("function", {}).get("name") == "data__amap_geocode"
        ]
        matching_results = [
            message
            for message in messages
            if message.get("role") == "tool"
            and message.get("tool_call_id") == evidence_id
            and json.loads(message["content"]).get("ok") is True
            and json.loads(message["content"]).get("tool") == "data__amap_geocode"
        ]

        assert place.geo.model_dump() == expected_geo
        assert place.coordinate_system == "GCJ-02"
        assert place.source.tool == "data__amap_geocode"
        assert len(matching_calls) == 1
        assert len(matching_results) == 1
        assert place.id in item.place_ids
    assert item.geo is None
    assert set(item.place_ids) == {place.id for place in places_by_query.values()}
    assert itinerary.map_pending == []


def test_hangzhou_broken_bridge_full_name_binds_only_the_exact_poi(sample_itinerary):
    from agent.maps.places import attach_map_places

    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["transport_coverage"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "西湖断桥残雪", "kind": "attraction", "source": {"kind": "knowledge"},
    }]
    call_id = "hangzhou-broken-bridge-full-name"
    messages = [
        {"role": "user", "content": "想去西湖和孤山"},
        tool_call(
            call_id,
            "data__amap_geocode",
            {"address": "西湖断桥残雪", "city": "杭州"},
        ),
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps({
                "ok": True,
                "tool": "data__amap_geocode",
                "data": [
                    {
                        "id": "B023B01EE6",
                        "name": "杭州西湖风景名胜区-断桥残雪",
                        "location": "120.151347,30.258151",
                        "level": "兴趣点",
                    },
                    {
                        "id": "B0MRMLW5RC",
                        "name": "断桥残雪碑亭",
                        "location": "120.152144,30.259153",
                        "level": "兴趣点",
                    },
                ],
            }, ensure_ascii=False),
        },
    ]

    itinerary = Itinerary.model_validate(sample_itinerary)
    attach_map_places(itinerary, messages)

    item = itinerary.days[0].items[0]
    assert len(itinerary.map_places) == 1
    assert itinerary.map_places[0].poi_id == "B023B01EE6"
    assert itinerary.map_places[0].source.evidence_id == call_id
    assert item.place_ids == [itinerary.map_places[0].id]
    assert item.geo == itinerary.map_places[0].geo
    assert itinerary.map_pending == []


def test_hangzhou_gushan_address_only_candidates_remain_pending(sample_itinerary):
    from agent.maps.places import attach_map_places

    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["transport_coverage"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "孤山", "kind": "attraction", "source": {"kind": "knowledge"},
    }]
    messages = geo_messages("孤山", candidates=[
        {
            "formatted_address": "浙江省杭州市临安区孤山",
            "location": "118.982639,30.172444",
            "level": "村庄",
        },
        {
            "formatted_address": "浙江省杭州市西湖区孤山",
            "location": "120.142752,30.251897",
            "level": "住宅区",
        },
    ])

    itinerary = Itinerary.model_validate(sample_itinerary)
    attach_map_places(itinerary, messages)

    assert itinerary.map_places == []
    assert itinerary.days[0].items[0].place_ids == []
    assert itinerary.map_pending == ["孤山"]


@pytest.mark.asyncio
async def test_parenthesized_requested_child_is_geocoded_and_bound(sample_itinerary):
    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "西湖景区游览（断桥残雪）",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    messages = [{"role": "user", "content": "想去西湖和断桥残雪"}]
    geocodes = {
        "西湖": {
            "id": "west-lake",
            "name": "西湖",
            "location": "120.144302,30.246255",
            "level": "兴趣点",
        },
        "断桥残雪": {
            "id": "broken-bridge",
            "name": "杭州西湖风景名胜区-断桥残雪",
            "location": "120.151347,30.258151",
            "level": "兴趣点",
        },
    }
    queries = []

    async def execute(calls):
        results = []
        for call in calls:
            function = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if function == "data__amap_geocode":
                query = args["address"]
                queries.append(query)
                data = [geocodes[query]] if query in geocodes else []
            else:
                data = {
                    "mode": args["mode"],
                    "routes": [{"duration_s": 900, "distance_m": 1100}],
                }
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(
                    {"ok": True, "tool": function, "data": data},
                    ensure_ascii=False,
                ),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, messages, execute)

    assert set(queries) >= {"西湖", "断桥残雪"}
    places_by_query = {place["query_name"]: place for place in result["map_places"]}
    assert set(places_by_query) == {"西湖", "断桥残雪"}
    item = result["days"][0]["items"][0]
    assert set(item["place_ids"]) == {place["id"] for place in places_by_query.values()}
    assert all(place["source"]["evidence_id"] for place in places_by_query.values())
    assert result["map_pending"] == []


def test_non_unique_geocode_call_id_leaves_requested_place_pending(sample_itinerary):
    from agent.maps.places import attach_map_places

    sample_itinerary["request_summary"]["destination"] = "杭州"
    sample_itinerary["days"][0]["items"] = [{
        "title": "游览西湖",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    messages = [
        {"role": "user", "content": "想去西湖"},
        *geo_messages("西湖"),
    ]
    messages.insert(
        2,
        tool_call("geo", "data__amap_route", {"origin": "120.15,30.24"}),
    )

    itinerary = Itinerary.model_validate(sample_itinerary)
    attach_map_places(itinerary, messages)

    assert itinerary.map_places == []
    assert itinerary.map_pending == ["西湖"]


def test_geocoded_transport_coverage_endpoint_is_attached_to_map(sample_itinerary):
    from agent.maps.places import attach_map_places

    sample_itinerary["request_summary"]["destination"] = "苏州"
    sample_itinerary["days"][0]["items"] = [{
        "title": "拙政园",
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    sample_itinerary["transport_coverage"] = [{
        "id": "departure", "day_index": 0, "date": sample_itinerary["days"][0]["date"],
        "from_name": "平江路", "to_name": "苏州园区", "mode": "transit",
        "kind": "departure", "status": "pending",
    }]
    messages = [
        tool_call("rail-station", "data__amap_geocode", {"address": "苏州园区", "city": "苏州"}),
        {"role": "tool", "tool_call_id": "rail-station", "content": json.dumps({
            "ok": True, "tool": "data__amap_geocode", "data": [{
                "id": "suzhou-park-station", "name": "苏州园区站",
                "formatted_address": "江苏省苏州市苏州园区站", "type": "交通设施服务;火车站;火车站",
                "location": "120.711549,31.341215", "level": "兴趣点",
            }],
        }, ensure_ascii=False)},
    ]

    itinerary = Itinerary.model_validate(sample_itinerary)
    attach_map_places(itinerary, messages)

    assert [(place.name, place.query_name, place.day_indexes) for place in itinerary.map_places] == [
        ("苏州园区站", "苏州园区", [0])
    ]


def test_station_suffix_route_match_requires_same_unique_place_identity():
    from agent.itinerary.routes import _same_route_endpoint
    from agent.schemas import Geo, MapPlace, Source

    place = MapPlace(
        id="suzhou-south", name="苏州南站", query_name="苏州南",
        geo=Geo(lng=120.799458, lat=31.062892),
        source=Source(kind="tool", tool="data__amap_geocode"),
    )
    by_id = {place.id: place}
    by_name = {"苏州南站": [place], "苏州南": [place]}

    assert _same_route_endpoint("苏州南站", place.id, "苏州南", by_name, by_id)
    other = MapPlace(
        id="suzhou-main", name="苏州站", query_name="苏州",
        geo=Geo(lng=120.610870, lat=31.329683),
        source=Source(kind="tool", tool="data__amap_geocode"),
    )
    assert not _same_route_endpoint("苏州站", other.id, "苏州南", {
        "苏州南": [place], "苏州南站": [place], "苏州站": [other], "苏州": [other],
    }, {place.id: place, other.id: other})


def test_plus_separated_places_create_an_ordered_route_requirement(sample_itinerary):
    from agent.itinerary.schedule import required_transport

    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {
            "time_slot": "09:00-10:00",
            "title": "西湖游船 + 三潭印月岛",
            "kind": "attraction",
            "source": {"kind": "knowledge"},
        }
    ]

    requirements = required_transport(Itinerary.model_validate(sample_itinerary))

    local = [row for row in requirements if row.kind == "local"]
    assert [(row.from_name, row.to_name) for row in local] == [
        ("西湖", "三潭印月")
    ]


def test_resolved_poi_keeps_original_query_for_route_endpoint_binding(sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["title"] = "雷峰塔参观"
    result, _ = finalize_output(sample_itinerary, geo_messages("雷峰塔", candidates=[{
        "id": "tower", "name": "雷峰塔景区", "level": "兴趣点", "location": "120.1488,30.2309",
    }]))
    assert result["map_places"][0]["query_name"] == "雷峰塔"
    assert result["map_places"][0]["name"] == "雷峰塔景区"
    assert result["map_pending"] == []


@pytest.mark.asyncio
async def test_map_repair_reuses_verified_route_when_query_and_poi_name_differ(sample_itinerary):
    first = sample_itinerary["days"][0]["items"][0]
    first.update(title="西湖", kind="attraction")
    sample_itinerary["days"][0]["items"].append({**first, "title": "雷峰塔参观"})
    messages = geo_messages("西湖")
    second = geo_messages("雷峰塔", candidates=[{"id": "tower", "name": "雷峰塔景区", "location": "120.148,30.230", "level": "兴趣点"}])
    second[0]["tool_calls"][0]["id"] = second[1]["tool_call_id"] = "geo-tower"
    messages.extend(second)
    sample_itinerary["transport"] = [{"from_name": "西湖", "to_name": "雷峰塔景区", "mode": "walking", "day_index": 0,
        "duration_min": 30, "distance_km": 2, "route_geometry": "120.15,30.24;120.148,30.230",
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route-existing", "note": "查询返回 1800 秒"}}]
    messages.extend([
        tool_call("route-existing", "data__amap_route", {"origin": "120.15,30.24", "destination": "120.148,30.23",
                                                        "mode": "walking", "city": "杭州"}),
        {"role": "tool", "tool_call_id": "route-existing", "content": json.dumps({
            "ok": True, "tool": "data__amap_route", "data": {"mode": "walking", "routes": [{
                "duration_s": 1800, "distance_m": 2000, "geometry": "120.15,30.24;120.148,30.230",
            }]},
        })},
    ])

    async def unnecessary(_):
        pytest.fail("Saved, uniquely resolved evidence must be reused")

    result = await complete_map_evidence(sample_itinerary, messages, unnecessary)
    result = await complete_map_evidence(result, messages, unnecessary)
    assert len(result["transport"]) == 1
    assert result["transport"][0]["route_geometry"]
    assert result["transport_coverage"][0]["status"] == "verified"


def geo_messages(name, *, level="兴趣点", candidates=None):
    return [
        tool_call("geo", "data__amap_geocode", {"address": name, "city": "杭州"}),
        {
            "role": "tool",
            "tool_call_id": "geo",
            "content": json.dumps(
                {
                    "ok": True,
                    "tool": "data__amap_geocode",
                    "data": candidates
                    or [
                        {
                            "id": "poi-" + name,
                            "name": name,
                            "level": level,
                            "location": "120.15,30.24",
                        }
                    ],
                },
                ensure_ascii=False,
            ),
        },
    ]


@pytest.mark.parametrize("verified", [True, False])
def test_coordinate_warning_is_removed_only_after_every_named_place_is_verified(sample_itinerary, verified):
    from agent.maps.places import attach_map_places

    sample_itinerary["request_summary"]["destination"] = "杭州"
    sample_itinerary["days"][0]["items"] = [{"title": "西湖", "kind": "attraction", "source": {"kind": "inference"}}]
    resolved = "具体景点坐标（西湖）未核验，geo填null。"
    partial = "具体景点坐标（西湖、雷峰塔）未核验，geo填null。"
    mixed = "具体景点坐标（西湖）未核验，geo填null；门票待确认。"
    alternate = "西湖精确坐标地图工具未返回唯一结果，geo填null"
    sample_itinerary["unconfirmed"] = [resolved, partial, mixed, alternate, "景区预约规则待确认。"]
    itinerary = Itinerary.model_validate(sample_itinerary)
    attach_map_places(itinerary, geo_messages("西湖") if verified else [])
    assert (resolved not in itinerary.unconfirmed) is verified
    assert (alternate not in itinerary.unconfirmed) is verified
    assert partial in itinerary.unconfirmed and mixed in itinerary.unconfirmed
    assert "景区预约规则待确认。" in itinerary.unconfirmed


def test_exact_child_landmark_does_not_attach_a_broad_parent_location(sample_itinerary):
    from agent.maps.places import attach_map_places

    sample_itinerary["request_summary"]["destination"] = "杭州"
    sample_itinerary["days"][0]["items"] = [
        {"title": name, "kind": "activity", "source": {"kind": "inference"}}
        for name in ("西湖断桥残雪", "西湖")
    ]
    messages = []
    for index, name in enumerate(("西湖", "西湖断桥残雪")):
        call, result = geo_messages(name)
        call["tool_calls"][0]["id"] = result["tool_call_id"] = f"geo-{index}"
        messages.extend([call, result])
    itinerary = Itinerary.model_validate(sample_itinerary)
    attach_map_places(itinerary, messages)
    places = {p.id: p.query_name for p in itinerary.map_places}
    assert [places[p] for p in itinerary.days[0].items[0].place_ids] == ["西湖断桥残雪"]
    assert [places[p] for p in itinerary.days[0].items[1].place_ids] == ["西湖"]


def test_route_warnings_and_system_placeholders_are_rebuilt_after_evidence_arrives(sample_itinerary):
    from agent.itinerary.routes import _verify_route_coverage
    from agent.schemas import TransportItem

    sample_itinerary["transport"] = []
    sample_itinerary["days"] = sample_itinerary["days"][:1]
    sample_itinerary["days"][0]["items"] = [
        {"title": name, "kind": "activity", "place_ids": [str(i)], "source": {"kind": "inference"}}
        for i, name in enumerate(("西湖", "雷峰塔"))
    ]
    sample_itinerary["map_places"] = [
        {"id": str(i), "name": name, "geo": {"lng": 120.15, "lat": 30.24},
         "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": str(i)}}
        for i, name in enumerate(("西湖", "雷峰塔"))
    ]
    itinerary = Itinerary.model_validate(sample_itinerary)
    issues = []
    obsolete = "已取消地点→雷峰塔 没有可用于排期校验的已核验路线耗时。"
    current = "西湖→雷峰塔 没有可用于排期校验的已核验路线耗时。"
    itinerary.unconfirmed.extend([obsolete, current])
    _verify_route_coverage(itinerary, [], issues)
    assert any(i.startswith("route_coverage:") for i in issues)
    assert obsolete not in itinerary.unconfirmed and current in itinerary.unconfirmed
    itinerary.transport.append(TransportItem(mode="walking", from_name="西湖", to_name="雷峰塔", day_index=0,
        summary="已核验步行接驳", source={"kind": "tool", "tool": "data__amap_route", "evidence_id": "route"}))
    _verify_route_coverage(itinerary, [], issues)
    assert not any(i.startswith("route_coverage:") for i in issues)
    assert len(itinerary.transport) == 1
    assert not any("路线未核验；" in note for note in itinerary.unconfirmed)


@pytest.mark.parametrize("candidate", [
    {"name": "东方明珠公园", "type": "风景名胜;公园广场;公园", "level": "兴趣点"},
    {"name": "东方明珠(公交站)", "type": "交通设施服务;公交车站", "level": "公交站"},
    {"name": "东方明珠", "type": "交通设施服务;公交车站", "level": "兴趣点"},
    {"name": "东方明珠", "type": "交通设施服务;地铁站", "level": "兴趣点"},
    {"formatted_address": "上海市浦东新区东方明珠公园", "level": "兴趣点"},
])
def test_shanghai_tower_never_binds_a_nearby_park_or_bus_stop(candidate):
    from agent.maps.places import geocode_evidence

    candidate.setdefault("formatted_address", "上海市浦东新区")
    candidate["location"] = "121.5,31.2"
    messages = geo_messages("东方明珠", candidates=[candidate])
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"address": "东方明珠", "city": "上海"}, ensure_ascii=False
    )
    assert geocode_evidence(messages) == []


def test_explicit_shanghai_park_still_binds_the_park():
    from agent.maps.places import geocode_evidence

    messages = geo_messages("东方明珠公园", candidates=[{
        "name": "东方明珠公园", "formatted_address": "上海市浦东新区东方明珠公园",
        "type": "风景名胜;公园广场;公园", "level": "兴趣点", "location": "121.5,31.2",
    }])
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"address": "东方明珠公园", "city": "上海"}, ensure_ascii=False
    )
    assert geocode_evidence(messages)[0]["name"] == "东方明珠公园"


def test_explicit_bus_stop_still_binds_as_a_transport_point():
    from agent.maps.places import geocode_evidence

    messages = geo_messages("东方明珠站", candidates=[{
        "name": "东方明珠站", "formatted_address": "上海市浦东新区东方明珠站",
        "type": "交通设施服务;公交车站", "level": "兴趣点", "location": "121.5,31.2",
    }])
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"address": "东方明珠站", "city": "上海"}, ensure_ascii=False
    )
    assert geocode_evidence(messages)[0]["name"] == "东方明珠站"


@pytest.mark.asyncio
async def test_tower_retries_official_name_and_binds_only_the_tower(sample_itinerary):
    sample_itinerary["request_summary"].update(destination="上海", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "东方明珠", "kind": "attraction", "source": {"kind": "knowledge"},
    }]
    queries = []

    async def execute(calls):
        results = []
        for call in calls:
            address = json.loads(call["function"]["arguments"])["address"]
            queries.append(address)
            name = "东方明珠广播电视塔" if address == "东方明珠广播电视塔" else "东方明珠公园"
            data = [{"name": name, "formatted_address": f"上海市浦东新区{name}",
                     "location": "121.5,31.2", "type": "风景名胜;风景名胜;景区", "level": "兴趣点"}]
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({
                "ok": True, "tool": "data__amap_geocode", "data": data,
            }, ensure_ascii=False)})
        return results

    result = await complete_map_evidence(
        sample_itinerary, [{"role": "user", "content": "上海想去东方明珠"}], execute, max_calls=5,
    )

    assert queries[:2] == ["东方明珠", "东方明珠广播电视塔"]
    assert any(place["name"] == "东方明珠广播电视塔" for place in result["map_places"])
    assert all(place["name"] != "东方明珠公园" for place in result["map_places"])


@pytest.mark.asyncio
async def test_map_completion_emits_privacy_safe_diagnostic_counts(sample_itinerary):
    messages = geo_messages("西湖")
    messages.append({"role": "user", "content": "杭州两日游，安排西湖和灵隐寺"})
    sample_itinerary["days"][0]["items"].append({
        "time_slot": "13:00-15:00",
        "title": "灵隐寺",
        "kind": "attraction",
        "duration_min": 120,
        "tips": "按预约情况游览。",
        "source": {"kind": "knowledge"},
    })
    summaries = []
    attempted_calls = []

    async def unavailable(calls):
        attempted_calls.extend(calls)
        return [
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({
                    "ok": False,
                    "tool": call["function"]["name"],
                    "error": {"code": "OFFLINE_FIXTURE"},
                }),
            }
            for call in calls
        ]

    result = await complete_map_evidence(
        sample_itinerary,
        messages,
        unavailable,
        diagnostics_callback=summaries.append,
    )

    assert result["map_places"]
    assert len(summaries) == 1
    assert summaries[0]["geocode_accepted_evidence"] == 1
    local_geocodes = sum(
        call["function"]["name"] == "data__amap_geocode"
        for call in attempted_calls
    )
    assert local_geocodes > 0
    assert summaries[0]["geocode_calls"] == local_geocodes
    assert summaries[0]["geocode_success_results"] == 0
    assert summaries[0]["geocode_rejected_by_tool_error"] == local_geocodes
    assert summaries[0]["map_places_attached"] == len(result["map_places"])
    assert summaries[0]["map_pending"] == len(result["map_pending"])
    assert all(type(value) in {int, bool} for value in summaries[0].values())
    assert not any("西湖" in key for key in summaries[0])


@pytest.mark.parametrize(
    ("query", "changes", "expected"),
    [
        ("西湖", {}, "accepted"),
        ("杭州西湖", {}, "name_rule"),
        ("西湖", {"type": "物流速递"}, "type"),
        ("西湖", {"formatted_address": "上海市黄浦区西湖"}, "city"),
        ("西湖", {"level": "区县"}, "level"),
        ("西湖", {"type": "交通设施服务;公交车站"}, "station"),
        ("西湖", {"location": "300,120"}, "coordinate"),
    ],
)
def test_geocode_outcomes_explain_acceptance_without_changing_evidence(query, changes, expected):
    from agent.maps.places import geocode_evidence

    candidate = {
        "name": "西湖", "level": "兴趣点", "type": "地名地址信息;自然地名;湖泊",
        "location": "120.144302,30.246255", "formatted_address": "杭州市西湖区西湖区西湖",
        **changes,
    }
    messages = [
        tool_call("geo-fixture", "data__amap_geocode", {"address": query, "city": "杭州"}),
        {"role": "tool", "tool_call_id": "geo-fixture", "content": json.dumps({
            "ok": True, "tool": "data__amap_geocode", "data": [candidate],
        }, ensure_ascii=False)},
    ]
    outcomes = {}

    evidence = geocode_evidence(messages, _diagnostic_outcomes=outcomes)

    assert outcomes == {"geo-fixture": expected}
    assert evidence == geocode_evidence(messages)


@pytest.mark.parametrize(
    ("case", "expected"),
    [("invalid_call", "invalid_call"), ("tool_error", "tool_error"),
     ("invalid_query", "invalid_query"), ("city_only", "city_only"),
     ("malformed_data", "malformed_data"), ("no_candidate", "no_candidate"),
     ("ambiguous", "ambiguous")],
)
def test_geocode_outcomes_explain_envelope_and_candidate_failures(case, expected):
    from agent.maps.places import geocode_evidence

    candidate = {"name": "西湖", "location": "120.144302,30.246255", "level": "兴趣点"}
    args = {"address": "西湖", "city": "杭州"}
    if case == "invalid_query":
        args["address"] = ""
    elif case == "city_only":
        args["address"] = "杭州"
    call = tool_call("geo-fixture", "data__amap_geocode", args)
    if case == "invalid_call":
        call["tool_calls"].append(dict(call["tool_calls"][0]))
    data = "{" if case == "malformed_data" else [] if case == "no_candidate" else [candidate]
    if case == "ambiguous":
        data = [candidate, dict(candidate)]
    result = {"ok": case != "tool_error", "tool": "data__amap_geocode", "data": data}
    messages = [call, {"role": "tool", "tool_call_id": "geo-fixture", "content": json.dumps(result, ensure_ascii=False)}]
    outcomes = {}

    assert geocode_evidence(messages, _diagnostic_outcomes=outcomes) == []
    assert outcomes == {"geo-fixture": expected}


def test_map_diagnostics_count_rejected_pending_city_prefixed_query_without_names(sample_itinerary):
    from agent.maps.enrichment import _map_completion_diagnostics

    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.map_pending = ["西湖"]
    messages = [tool_call("geo-fixture", "data__amap_geocode", {"address": "杭州西湖", "city": "杭州"})]

    summary = _map_completion_diagnostics(
        itinerary, messages, [], geocode_call_ids={"geo-fixture"}, route_call_ids=set(),
        geocode_outcomes={"geo-fixture": "name_rule"}, calls_used=1, max_calls=10,
        deadline=float("inf"),
    )

    assert summary["geocode_rejected_by_name_rule"] == 1
    assert summary["geocode_pending_rejected_by_name_rule"] == 1
    assert summary["geocode_all_pending_rejected_by_name_rule"] == 1
    assert all(type(value) in {int, bool} for value in summary.values())
    assert "西湖" not in json.dumps(summary, ensure_ascii=False)


def test_map_diagnostics_include_prefetch_outcomes_separately(sample_itinerary):
    from agent.maps.enrichment import _map_completion_diagnostics

    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.map_pending = ["西湖"]
    messages = [
        tool_call("prefetch", "data__amap_geocode", {"address": "杭州西湖", "city": "杭州"}),
        tool_call("map-call", "data__amap_geocode", {"address": "其他景点", "city": "杭州"}),
    ]
    summary = _map_completion_diagnostics(
        itinerary, messages, [], geocode_call_ids={"map-call"}, route_call_ids=set(),
        geocode_outcomes={"prefetch": "name_rule", "map-call": "tool_error"},
        calls_used=1, max_calls=10, deadline=float("inf"),
    )

    assert summary["geocode_rejected_by_tool_error"] == 1
    assert summary["geocode_pending_rejected_by_name_rule"] == 0
    assert summary["geocode_all_calls"] == 2
    assert summary["geocode_all_pending_rejected_by_name_rule"] == 1
    assert "西湖" not in json.dumps(summary, ensure_ascii=False)


def test_geocode_diagnostics_distinguish_deduplication_from_rejection(sample_itinerary):
    from agent.maps.enrichment import _map_completion_diagnostics
    from agent.maps.places import geocode_evidence

    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.map_pending = []
    itinerary.map_places = []
    candidate = {"name": "西湖", "location": "120.144302,30.246255", "level": "兴趣点"}
    messages = []
    for call_id in ("first", "second"):
        messages.append(tool_call(call_id, "data__amap_geocode", {"address": "西湖", "city": "杭州"}))
        messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps({
            "ok": True, "tool": "data__amap_geocode", "data": [candidate],
        }, ensure_ascii=False)})
    outcomes = {}
    evidence = geocode_evidence(messages, _diagnostic_outcomes=outcomes)

    summary = _map_completion_diagnostics(
        itinerary, messages, evidence, geocode_call_ids={"first", "second"}, route_call_ids=set(),
        geocode_outcomes=outcomes, calls_used=2, max_calls=10, deadline=float("inf"),
    )

    assert summary["geocode_calls"] == summary["geocode_accepted_candidates"] == 2
    assert summary["geocode_accepted_evidence"] == summary["geocode_candidates_deduplicated"] == 1
    assert summary["geocode_accepted_but_not_attached"] == 1
    assert "西湖" not in json.dumps(summary, ensure_ascii=False)


@pytest.mark.asyncio
async def test_map_budget_does_not_count_deferred_calls_as_executed_queries(
    sample_itinerary,
):
    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {"title": name, "kind": "attraction", "source": {"kind": "knowledge"}}
        for name in ("西湖", "灵隐寺", "断桥")
    ]
    messages = [{"role": "user", "content": "安排杭州西湖、灵隐寺和断桥"}]
    executed_calls = []
    summaries = []

    async def unavailable(calls):
        executed_calls.extend(calls)
        return [
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({
                    "ok": False,
                    "tool": call["function"]["name"],
                    "error": {"code": "OFFLINE_FIXTURE"},
                }),
            }
            for call in calls
        ]

    await complete_map_evidence(
        sample_itinerary,
        messages,
        unavailable,
        max_calls=1,
        diagnostics_callback=summaries.append,
    )

    executed_geocodes = sum(
        call["function"]["name"] == "data__amap_geocode"
        for call in executed_calls
    )
    assert executed_geocodes == 1
    assert len(summaries) == 1
    assert summaries[0]["geocode_calls"] == executed_geocodes
    assert summaries[0]["geocode_all_calls"] == executed_geocodes
    assert summaries[0]["geocode_deferred_calls"] >= 1
    assert summaries[0]["map_deferred_calls"] >= summaries[0]["geocode_deferred_calls"]
    assert summaries[0]["map_calls_used"] == 1


def test_map_completion_return_diagnostic_maps_city_prefixed_station_names(
    sample_itinerary,
):
    from agent.maps.enrichment import _map_completion_diagnostics

    itinerary = Itinerary.model_validate({
        **sample_itinerary,
        "request_summary": {
            **sample_itinerary["request_summary"],
            "origin": "苏州",
            "destination": "上海",
        },
        "transport_coverage": [{
            "id": "return",
            "day_index": 0,
            "date": "2026-10-01",
            "from_name": "上海虹桥站",
            "to_name": "苏州站",
            "kind": "intercity",
            "status": "pending",
        }],
    })

    diagnostics = _map_completion_diagnostics(
        itinerary,
        [],
        [],
        geocode_call_ids=set(),
        route_call_ids=set(),
        calls_used=0,
        max_calls=40,
        deadline=float("inf"),
    )

    assert diagnostics["intercity_pending_without_evidence_id"] == 1
    assert diagnostics["intercity_city_pair_return_without_evidence_id"] == 1


def test_contextual_geocode_supersedes_same_name_candidate_outside_local_area():
    from agent.maps.places import geocode_evidence

    wrong = geo_messages(
        "湖心亭",
        candidates=[{
            "name": "湖心亭",
            "formatted_address": "杭州市建德市寿昌古镇湖心亭",
            "location": "119.217508,29.357203",
            "level": "兴趣点",
        }],
    )
    contextual = geo_messages(
        "杭州 西湖 湖心亭",
        candidates=[{
            "formatted_address": "浙江省杭州市西湖区西湖湖心亭",
            "location": "120.15,30.24",
            "level": "住宅区",
        }],
    )
    contextual[0]["tool_calls"][0]["id"] = "geo-context"
    contextual[1]["tool_call_id"] = "geo-context"

    evidence = geocode_evidence(wrong + contextual)

    assert len(evidence) == 1
    assert evidence[0]["target"] == "湖心亭"
    assert evidence[0]["query"] == "杭州 西湖 湖心亭"
    assert evidence[0]["geo"] == {"lng": 120.15, "lat": 30.24}


def test_contextual_geocode_selects_only_the_exact_requested_target_from_candidates():
    from agent.maps.places import geocode_evidence

    messages = geo_messages(
        "杭州 西湖 孤山",
        candidates=[
            {"name": "西湖", "location": "120.15,30.24", "level": "景区"},
            {"name": "孤山", "location": "120.14,30.25", "level": "兴趣点"},
            {"name": "孤山路", "location": "120.13,30.26", "level": "道路"},
        ],
    )

    evidence = geocode_evidence(messages)

    assert len(evidence) == 1
    assert evidence[0]["target"] == "孤山"
    assert evidence[0]["name"] == "孤山"
    assert evidence[0]["geo"] == {"lng": 120.14, "lat": 30.25}


def test_contextual_geocode_stays_unresolved_without_an_exact_target_match():
    from agent.maps.places import geocode_evidence

    messages = geo_messages(
        "杭州 西湖 孤山",
        candidates=[
            {"name": "西湖", "location": "120.15,30.24", "level": "景区"},
            {"name": "孤山路", "location": "120.13,30.26", "level": "道路"},
        ],
    )

    assert geocode_evidence(messages) == []


def test_contextual_road_geocode_uses_named_landmark_to_choose_intersection():
    from agent.maps.places import geocode_evidence

    messages = geo_messages(
        "上海 安福路",
        candidates=[
            {
                "id": "road",
                "name": "安福路",
                "formatted_address": "上海市徐汇区安福路",
                "location": "121.440000,31.210000",
                "level": "道路",
                "type": "道路",
            },
            {
                "id": "wukang-intersection",
                "name": "安福路与武康路交叉口",
                "formatted_address": "上海市徐汇区安福路与武康路交叉口",
                "location": "121.445000,31.215000",
                "level": "道路",
                "type": "道路;路口",
            },
            {
                "id": "urumqi-intersection",
                "name": "安福路与乌鲁木齐中路交叉口",
                "formatted_address": "上海市徐汇区安福路与乌鲁木齐中路交叉口",
                "location": "121.450000,31.220000",
                "level": "道路",
                "type": "道路;路口",
            },
        ],
    )
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"address": "上海 安福路", "city": "上海"}, ensure_ascii=False
    )

    evidence = geocode_evidence(messages, context_names=["武康大楼", "安福路"])

    assert len(evidence) == 1
    assert evidence[0]["name"] == "安福路与武康路交叉口"
    assert evidence[0]["poi_id"] == "wukang-intersection"


def test_similar_fayun_candidates_do_not_masquerade_as_fayun_temple():
    from agent.maps.places import geocode_evidence

    messages = geo_messages(
        "杭州 法云古寺",
        candidates=[
            {
                "id": "village",
                "name": "法云古村",
                "formatted_address": "杭州市西湖区法云弄法云古村",
                "location": "120.100000,30.200000",
                "level": "兴趣点",
                "type": "风景名胜;风景名胜;景区",
            },
            {
                "id": "lingyin",
                "name": "灵隐寺",
                "formatted_address": "杭州市西湖区灵隐路法云弄",
                "location": "120.101000,30.240000",
                "level": "兴趣点",
                "type": "风景名胜;风景名胜;景区",
            },
        ],
    )
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"address": "杭州 法云古寺", "city": "杭州"}, ensure_ascii=False
    )

    assert geocode_evidence(messages, context_names=["灵隐寺", "法云古寺"]) == []


def _gushan_retry_candidates():
    return [
        {"id": "B023B197QF", "name": "孤山", "formatted_address": "杭州市西湖区西湖区孤山", "location": "120.142752,30.251897", "level": "兴趣点", "type": "地名地址信息;自然地名;山"},
        {"id": "B0FFKQNUS4", "name": "中山公园", "formatted_address": "杭州市西湖区西湖街道孤山北路3号中山公园", "location": "120.142481,30.251654", "level": "兴趣点"},
        {"id": "BZA4QQ02EY", "name": "孤山路", "formatted_address": "杭州市西湖区西湖区孤山路", "location": "120.145858,30.252207", "level": "兴趣点"},
        {"id": "B023B08H00", "name": "里孤山", "formatted_address": "杭州市富阳区富阳区里孤山", "location": "119.955913,30.004487", "level": "兴趣点", "type": "地名地址信息;自然地名;山"},
        {"id": "B023B06XVX", "name": "浙江省博物馆(孤山馆区)", "formatted_address": "杭州市西湖区孤山路25号浙江省博物馆(孤山馆区)", "location": "120.143778,30.251243", "level": "兴趣点"},
    ]


def test_city_exact_geocode_prefers_full_name_over_other_suffix_names():
    from agent.maps.places import geocode_evidence

    evidence = geocode_evidence(geo_messages("杭州 孤山", candidates=_gushan_retry_candidates()))

    assert len(evidence) == 1
    assert evidence[0]["name"] == evidence[0]["target"] == "孤山"
    assert evidence[0]["poi_id"] == "B023B197QF"
    assert evidence[0]["evidence_id"] == "geo"
    assert evidence[0]["geo"] == {"lng": 120.142752, "lat": 30.251897}


@pytest.mark.parametrize("rejection", ["duplicate", "wrong_city", "bad_coordinate", "wrong_type", "village", "no_exact"])
def test_city_exact_geocode_keeps_ambiguous_or_invalid_full_name_pending(rejection):
    from agent.maps.places import geocode_evidence

    candidates = _gushan_retry_candidates()
    if rejection == "duplicate":
        candidates.append({**candidates[0], "id": "different-gushan", "location": "120.143,30.252"})
    elif rejection == "wrong_city":
        candidates[0]["formatted_address"] = "绍兴市越城区孤山"
    elif rejection == "bad_coordinate":
        candidates[0]["location"] = "nan,30.251897"
    elif rejection == "wrong_type":
        candidates[0]["type"] = "政府机构及社会团体;公检法机构;消防机关"
    elif rejection == "village":
        candidates[0]["level"] = "村庄"
    else:
        candidates = [candidate for candidate in candidates if candidate["name"] != "孤山"]
        candidates.append({**candidates[-2], "id": "another-suffix", "name": "外孤山"})

    assert geocode_evidence(geo_messages("杭州 孤山", candidates=candidates)) == []


def _leifengta_denglin_candidates():
    return [
        {
            "id": "B023B09LKR",
            "name": "雷峰塔景区",
            "formatted_address": "杭州市西湖区南山路15号雷峰塔景区",
            "location": "120.148849,30.230934",
            "level": "兴趣点",
            "type": "风景名胜;风景名胜;景区",
        },
        {
            "id": "B0FFGOWPEV",
            "name": "雷峰塔景区雷峰塔",
            "formatted_address": "杭州市西湖区南山路15号雷峰塔景区雷峰塔",
            "location": "120.149715,30.231612",
            "level": "兴趣点",
            "type": "风景名胜;风景名胜;国家级景点",
        },
        {
            "id": "B0I1BHY6TX",
            "name": "雷峰塔景区游客中心",
            "formatted_address": "杭州市西湖区南山路15号雷峰塔景区游客中心",
            "location": "120.149799,30.230261",
            "level": "兴趣点",
            "type": "风景名胜;风景名胜;景区",
        },
        {
            "id": "B0FFK2MQO5",
            "name": "雷峰塔景区-观景台",
            "formatted_address": "杭州市西湖区南山路15号雷峰塔景区观景台",
            "location": "120.148622,30.232091",
            "level": "兴趣点",
            "type": "风景名胜;风景名胜;景区",
        },
        {
            "id": "B0J0AL6341",
            "name": "杭州雷峰塔旅行社",
            "formatted_address": "杭州市西湖区南山路15号杭州雷峰塔旅行社",
            "location": "120.150751,30.230559",
            "level": "兴趣点",
            "type": "商务住宅;公司企业;公司企业",
        },
    ]


def test_leifengta_denglin_query_selects_the_saved_exact_tower_candidate():
    from agent.maps.places import activity_places, geocode_evidence

    candidates = _leifengta_denglin_candidates()
    assert activity_places("雷峰塔登临") == ["雷峰塔景区雷峰塔"]
    assert activity_places("雷峰塔") == ["雷峰塔"]
    assert activity_places("雷峰塔登高（不爬山，仅登顶观景台）") == ["雷峰塔"]

    evidence = geocode_evidence(geo_messages("雷峰塔登临", candidates=candidates))

    assert len(evidence) == 1
    assert evidence[0]["poi_id"] == "B0FFGOWPEV"
    assert evidence[0]["name"] == "雷峰塔景区雷峰塔"
    assert evidence[0]["geo"] == {"lng": 120.149715, "lat": 30.231612}
    assert evidence[0]["evidence_id"] == "geo"


def test_leifengta_sunset_title_uses_only_the_exact_tower_alias_candidate():
    from agent.maps.places import geocode_evidence

    evidence = geocode_evidence(
        geo_messages("雷峰塔日落", candidates=_leifengta_denglin_candidates())
    )

    assert [item["poi_id"] for item in evidence] == ["B0FFGOWPEV"]


def test_leifengta_sunset_without_exact_tower_candidate_stays_pending():
    from agent.maps.places import geocode_evidence

    area_only = [_leifengta_denglin_candidates()[0]]

    assert geocode_evidence(geo_messages("雷峰塔日落", candidates=area_only)) == []


def test_leifengta_sunset_rejects_duplicate_exact_tower_candidates():
    from agent.maps.places import geocode_evidence

    exact = _leifengta_denglin_candidates()[1]
    duplicate = {**exact, "id": "duplicate-exact-tower", "location": "120.149800,30.231700"}

    assert geocode_evidence(
        geo_messages("雷峰塔日落", candidates=[exact, duplicate])
    ) == []


@pytest.mark.parametrize(
    "excluded_id",
    ["B023B09LKR", "B0I1BHY6TX", "B0FFK2MQO5", "B0J0AL6341"],
)
def test_leifengta_denglin_does_not_bind_area_facilities_or_agency(excluded_id):
    from agent.maps.places import geocode_evidence

    candidate = next(
        item for item in _leifengta_denglin_candidates()
        if item["id"] == excluded_id
    )

    assert geocode_evidence(geo_messages("雷峰塔登临", candidates=[candidate])) == []


@pytest.mark.parametrize("duplicate", [False, True])
def test_leifengta_denglin_requires_one_exact_tower_candidate(duplicate):
    from agent.maps.places import geocode_evidence

    candidates = _leifengta_denglin_candidates()
    if duplicate:
        candidates.extend([
            {
                **_leifengta_denglin_candidates()[1],
                "id": "duplicate-tower",
                "location": "120.149700,30.231600",
            }
        ])
    else:
        candidates = [
            item for item in candidates if item["id"] != "B0FFGOWPEV"
        ]

    assert geocode_evidence(geo_messages("雷峰塔登临", candidates=candidates)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("route_available", [True, False])
async def test_city_exact_gushan_retry_binds_activity_and_queries_actual_transfer(sample_itinerary, route_available):
    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["transport_coverage"] = []
    sample_itinerary["days"][0]["items"] = [
        {"time_slot": "09:00-10:00", "title": "游览断桥残雪", "kind": "attraction", "source": {"kind": "knowledge"}},
        {"time_slot": "11:00-12:00", "title": "游览孤山", "kind": "attraction", "source": {"kind": "knowledge"}},
    ]
    messages = [{"role": "user", "content": "杭州安排断桥残雪和孤山。"}]
    routes = []
    exact_query_id = None

    async def execute(calls):
        nonlocal exact_query_id
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_route":
                routes.append(args)
                data = {"mode": args["mode"], "routes": [{"duration_s": 600, "distance_m": 1200}] if route_available else []}
            elif args["address"] == "断桥残雪":
                data = [{"id": "bridge", "name": "断桥残雪", "location": "120.151347,30.258151", "level": "兴趣点"}]
            elif args["address"] == "杭州 孤山":
                exact_query_id = call["id"]
                data = _gushan_retry_candidates()
            else:
                data = None
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"ok": True, "tool": name, "data": data}, ensure_ascii=False)})
        return results

    result = await complete_map_evidence(sample_itinerary, messages, execute)

    assert result["map_pending"] == []
    place = next(place for place in result["map_places"] if place["name"] == "孤山")
    assert place["poi_id"] == "B023B197QF"
    assert exact_query_id
    assert place["source"]["evidence_id"] == exact_query_id
    assert place["id"] in result["days"][0]["items"][1]["place_ids"]
    assert len(routes) == 1
    assert routes[0]["origin"] == "120.151347,30.258151"
    assert routes[0]["destination"] == "120.142752,30.251897"
    leg = next(leg for leg in result["transport_coverage"] if leg["to_name"] == "孤山")
    if route_available:
        assert leg["status"] == "verified"
        assert leg["evidence_id"]
    else:
        assert leg["status"] != "verified"
        assert not leg["evidence_id"]


def test_suzhou_museum_main_venue_resolves_generic_name_from_unique_amap_candidate():
    from agent.maps.places import geocode_evidence

    messages = geo_messages(
        "苏州博物馆",
        candidates=[
            {
                "id": "main",
                "name": "苏州博物馆(本馆)",
                "formatted_address": "苏州市姑苏区东北街204号",
                "location": "120.627856,31.322948",
                "level": "兴趣点",
                "type": "科教文化服务;博物馆;博物馆",
            },
            {
                "id": "west",
                "name": "苏州博物馆西馆",
                "formatted_address": "苏州市高新区长江路399号",
                "location": "120.548055,31.289366",
                "level": "兴趣点",
                "type": "科教文化服务;博物馆;博物馆",
            },
            {
                "id": "garden",
                "name": "苏州园林博物馆",
                "formatted_address": "苏州市姑苏区东北街202号",
                "location": "120.629330,31.323109",
                "level": "兴趣点",
                "type": "科教文化服务;博物馆;博物馆",
            },
        ],
    )
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"address": "苏州博物馆", "city": "苏州"}, ensure_ascii=False
    )

    places = geocode_evidence(messages)

    assert len(places) == 1
    assert places[0]["name"] == "苏州博物馆(本馆)"
    assert places[0]["target"] == "苏州博物馆"
    assert places[0]["geo"] == {"lng": 120.627856, "lat": 31.322948}


def test_generic_suzhou_museum_stays_unresolved_without_main_venue_candidate():
    from agent.maps.places import geocode_evidence

    messages = geo_messages(
        "苏州博物馆",
        candidates=[
            {
                "name": "苏州博物馆西馆",
                "formatted_address": "苏州市高新区长江路399号",
                "location": "120.548055,31.289366",
                "level": "兴趣点",
                "type": "科教文化服务;博物馆;博物馆",
            },
            {
                "name": "苏州园林博物馆",
                "formatted_address": "苏州市姑苏区东北街202号",
                "location": "120.629330,31.323109",
                "level": "兴趣点",
                "type": "科教文化服务;博物馆;博物馆",
            },
        ],
    )
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(
        {"address": "苏州博物馆", "city": "苏州"}, ensure_ascii=False
    )

    assert geocode_evidence(messages) == []


def test_contextual_geocode_accepts_verified_faxi_temple_official_name():
    from agent.maps.places import geocode_evidence

    messages = geo_messages(
        "杭州 灵隐寺 法喜寺",
        candidates=[
            {
                "name": "上天竺法喜讲寺",
                "location": "120.095362,30.227208",
                "formatted_address": "杭州市西湖区天竺路338号",
                "level": "风景名胜",
            },
            {"name": "灵隐寺", "location": "120.10,30.24", "level": "风景名胜"},
        ],
    )

    evidence = geocode_evidence(messages)

    assert len(evidence) == 1
    assert evidence[0]["target"] == "法喜寺"
    assert evidence[0]["name"] == "上天竺法喜讲寺"


@pytest.mark.parametrize("shape,expected", [("parent_and_children", 1), ("dock", 0), ("children", 0), ("two_parents", 0)])
def test_xiyuan_alias_resolves_only_unique_parent_not_dock_or_child(shape, expected):
    from agent.maps.places import geocode_evidence

    parent = {"id": "parent", "name": "西园戒幢律寺", "location": "120.587334,31.314823", "level": "兴趣点",
              "type": "风景名胜;寺庙道观", "formatted_address": "苏州市姑苏区西园弄18号"}
    children = [{**parent, "id": str(n), "name": "西园寺-" + name} for n, name in enumerate(["观音殿", "山门殿", "湖心亭"])]
    candidates = ([parent, *children] if shape == "parent_and_children" else children if shape == "children"
                  else [{**parent, "name": "西园寺游船码头", "type": "风景名胜"}] if shape == "dock"
                  else [parent, {**parent, "id": "other-parent", "location": "120.597334,31.324823"}])
    messages = [tool_call("geo", "data__amap_geocode", {"address": "苏州 西园寺", "city": "苏州"}),
                {"role": "tool", "tool_call_id": "geo", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": candidates}, ensure_ascii=False)}]
    evidence = geocode_evidence(messages)
    assert len(evidence) == expected
    if evidence:
        assert evidence[0]["name"] == "西园戒幢律寺"


def test_context_retry_uses_same_day_nearby_activity(sample_itinerary):
    from agent.maps.enrichment import _context_retry_query
    from agent.schemas import DayItem, Itinerary, MapPlace

    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.days[0].items = [DayItem.model_validate({"title": "断桥残雪", "kind": "attraction", "time_slot": "09:00-10:00", "source": {"kind": "inference"}})]
    itinerary.days.append(itinerary.days[0].model_copy(deep=True))
    itinerary.days[1].items = [
        DayItem.model_validate({"title": "灵隐寺与飞来峰", "kind": "attraction", "time_slot": "09:00-12:00", "source": {"kind": "inference"}}),
        DayItem.model_validate({"title": "法喜寺", "kind": "attraction", "time_slot": "13:00-15:00", "source": {"kind": "inference"}}),
    ]
    itinerary.map_places = [
        MapPlace(id="broken", name="断桥残雪", query_name="断桥残雪", geo={"lng": 120.15, "lat": 30.25}, day_indexes=[0], source={"kind": "tool", "tool": "data__amap_geocode"}),
        MapPlace(id="nearby", name="灵隐寺", query_name="灵隐寺", geo={"lng": 120.10, "lat": 30.24}, day_indexes=[1], source={"kind": "tool", "tool": "data__amap_geocode"}),
    ]

    assert _context_retry_query(itinerary, "杭州", "法喜寺") == "杭州 灵隐寺 法喜寺"


def test_context_retry_uses_user_requested_west_lake_for_gushan(sample_itinerary):
    from agent.maps.enrichment import _context_retry_query
    from agent.schemas import Itinerary, MapPlace

    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["days"][0]["items"] = [
        {"title": "西湖断桥残雪", "kind": "attraction", "source": {"kind": "inference"}},
        {"title": "孤山公园", "kind": "attraction", "source": {"kind": "inference"}},
    ]
    itinerary = Itinerary.model_validate(sample_itinerary)
    itinerary.map_places = [MapPlace(
        id="broken-bridge",
        name="杭州西湖风景名胜区-断桥残雪",
        query_name="西湖断桥残雪",
        geo={"lng": 120.151347, "lat": 30.258151},
        day_indexes=[0],
        source={"kind": "tool", "tool": "data__amap_geocode"},
    )]
    messages = [{"role": "user", "content": "想去西湖和孤山"}]

    assert _context_retry_query(itinerary, "杭州", "孤山", messages) == "杭州 西湖 孤山"
    assert _context_retry_query(itinerary, "杭州", "孤山公园", messages) == "杭州 西湖 孤山"
    itinerary.days[0].items[0].title = "断桥 - 白堤 - 孤山公园"
    assert _context_retry_query(itinerary, "杭州", "孤山公园", messages) == "杭州 西湖 孤山"


@pytest.mark.asyncio
async def test_requested_parent_is_requeried_and_attached_for_park_title(sample_itinerary):
    from agent.maps.enrichment import complete_map_evidence

    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {"title": "西湖", "kind": "attraction", "time_slot": "09:00-10:00", "source": {"kind": "inference"}},
        {"title": "孤山公园", "kind": "attraction", "time_slot": "10:30-11:30", "source": {"kind": "inference"}},
    ]
    messages = [{"role": "user", "content": "杭州想去西湖和孤山"}]
    queries = []

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_route":
                data = {"mode": args["mode"], "routes": [{"distance_m": 500, "duration_s": 300}]}
            else:
                queries.append(args["address"])
                if args["address"] == "西湖":
                    data = [{"name": "西湖", "formatted_address": "杭州市西湖区西湖", "location": "120.15,30.25", "level": "兴趣点"}]
                elif args["address"] == "杭州 西湖 孤山":
                    data = _gushan_retry_candidates()
                else:
                    data = []
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({
                "ok": True, "tool": name, "data": data,
            }, ensure_ascii=False)})
        return results

    result = await complete_map_evidence(sample_itinerary, messages, execute)

    assert "杭州 西湖 孤山" in queries
    place = next(place for place in result["map_places"] if place["name"] == "孤山")
    assert place["id"] in result["days"][0]["items"][1]["place_ids"]
    assert "孤山公园" not in result["map_pending"]


@pytest.mark.asyncio
@pytest.mark.parametrize("same_route_on_second_day", [False, True])
async def test_generated_route_is_retained_only_on_its_required_day(sample_itinerary, same_route_on_second_day):
    from copy import deepcopy

    from agent.maps.enrichment import complete_map_evidence

    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["days"][0]["items"] = [
        {"title": "西湖", "kind": "attraction", "time_slot": "09:00-10:00", "source": {"kind": "inference"}},
        {"title": "孤山", "kind": "attraction", "time_slot": "10:30-11:30", "source": {"kind": "inference"}},
    ]
    second = deepcopy(sample_itinerary["days"][0])
    second["date"] = "2026-10-02"
    if not same_route_on_second_day:
        second["items"] = [{"title": "雷峰塔", "kind": "attraction", "source": {"kind": "inference"}}]
    sample_itinerary["days"].append(second)
    sample_itinerary["transport"] = [{
        "leg_id": "old-second-day", "day_index": 1, "mode": "transit",
        "from_name": "西湖", "to_name": "孤山",
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "old-route", "note": "查询返回 300 秒"},
    }]

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_route":
                data = {"mode": args["mode"], "routes": [{"distance_m": 500, "duration_s": 300}]}
            else:
                place = args["address"]
                coords = {"西湖": "120.15,30.25", "孤山": "120.14,30.25", "雷峰塔": "120.14,30.23"}
                data = [{"name": place, "formatted_address": "杭州市西湖区" + place,
                         "location": coords[place], "level": "兴趣点"}] if place in coords else []
            results.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({
                "ok": True, "tool": name, "data": data,
            }, ensure_ascii=False)})
        return results

    result = await complete_map_evidence(sample_itinerary, [], execute)
    assert any(leg.get("leg_id") == "old-second-day" for leg in result["transport"]) is same_route_on_second_day


def test_contextual_geocoding_preserves_place_order_in_combined_activity(sample_itinerary):
    from agent.itinerary.routes import _required_local_route_legs
    from agent.maps.places import attach_map_places
    from agent.schemas import Itinerary

    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [{
        "title": "游览龙井村及茶园",
        "kind": "attraction",
        "time_slot": "09:00-12:00",
        "source": {"kind": "inference"},
    }]
    tea = geo_messages(
        "杭州 西湖 茶园",
        candidates=[{
            "name": "杭州西湖风景名胜区-茶园绿云",
            "location": "120.10,30.20",
            "level": "风景名胜",
        }],
    )
    longjing = geo_messages(
        "杭州 茶园 龙井村",
        candidates=[{
            "name": "龙井村牌坊",
            "location": "120.11,30.21",
            "level": "风景名胜",
        }],
    )
    for index, batch in enumerate((tea, longjing)):
        call_id = f"geo-{index}"
        batch[0]["tool_calls"][0]["id"] = call_id
        batch[1]["tool_call_id"] = call_id
    itinerary = Itinerary.model_validate(sample_itinerary)

    attach_map_places(itinerary, [*tea, *longjing])

    places_by_id = {place.id: place for place in itinerary.map_places}
    ordered_names = [
        places_by_id[place_id].query_name
        for place_id in itinerary.days[0].items[0].place_ids
    ]
    assert ordered_names == ["龙井村", "茶园"]
    assert _required_local_route_legs(itinerary) == [
        ("龙井村牌坊", "杭州西湖风景名胜区-茶园绿云", 1)
    ]


def test_same_day_spatial_outlier_is_requeried_and_left_pending_without_match(
    sample_itinerary,
):
    from agent.maps.enrichment import (
        _discard_spatial_outliers,
        _spatial_outlier_queries,
    )
    from agent.schemas import Itinerary, MapPlace

    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {
            "title": name,
            "kind": "attraction",
            "time_slot": "09:00-10:00",
            "source": {"kind": "inference"},
        }
        for name in ("西湖", "白堤", "苏堤", "湖心亭")
    ]
    itinerary = Itinerary.model_validate(sample_itinerary)
    points = [
        ("西湖", "west-lake", 120.1443, 30.2462),
        ("白堤", "white-dike", 120.1492, 30.2557),
        ("苏堤", "su-dike", 120.1358, 30.2514),
        ("湖心亭", "wrong-pavilion", 119.2175, 29.3572),
    ]
    itinerary.map_places = [
        MapPlace(
            id=place_id,
            name=name,
            query_name=name,
            geo={"lng": lng, "lat": lat},
            day_indexes=[0],
            source={"kind": "tool", "tool": "data__amap_geocode"},
        )
        for name, place_id, lng, lat in points
    ]
    itinerary.days[0].items[-1].place_ids = ["wrong-pavilion"]
    itinerary.days[0].items[-1].geo = {"lng": 119.2175, "lat": 29.3572}

    queries = _spatial_outlier_queries(itinerary, "杭州")
    _discard_spatial_outliers(itinerary, queries)

    assert queries == {"湖心亭": "杭州 苏堤 湖心亭"}
    assert "wrong-pavilion" not in {place.id for place in itinerary.map_places}
    assert itinerary.days[0].items[-1].place_ids == []
    assert itinerary.days[0].items[-1].geo is None
    assert "湖心亭" in itinerary.map_pending


def test_context_retry_budget_prioritizes_explicitly_requested_places():
    from agent.maps.enrichment import _prioritize_context_retry_names

    messages = [{"role": "user", "content": "要去西湖、孤山和断桥，安排慢游。"}]
    names = ["花港观鱼", "孤山", "断桥", "平湖秋月"]

    assert _prioritize_context_retry_names(names, messages) == [
        "孤山", "断桥", "花港观鱼"
    ]
    assert _prioritize_context_retry_names(names, []) == names[:3]


@pytest.mark.asyncio
async def test_same_resolved_endpoint_does_not_call_route_provider(sample_itinerary):
    from agent.maps.places import geocode_evidence

    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {
            "title": title,
            "kind": "attraction",
            "time_slot": slot,
            "source": {"kind": "knowledge"},
        }
        for title, slot in (("西湖", "09:00-10:00"), ("西湖茶歇", "10:00-10:30"))
    ]
    messages = geo_messages("西湖")

    async def unexpected_route(calls):
        assert all(call["function"]["name"] != "data__amap_route" for call in calls)
        return []

    result = await complete_map_evidence(sample_itinerary, messages, unexpected_route)
    local_legs = [leg for leg in result["transport_coverage"] if leg["kind"] == "local"]

    assert geocode_evidence(messages)[0]["id"] == result["map_places"][0]["id"]
    assert local_legs == []


def test_action_title_keeps_place_identity_and_combined_activity_has_separate_points(
    sample_itinerary,
):
    sample_itinerary["days"][0]["items"][0]["title"] = "游览西湖与灵隐寺"
    first = geo_messages("西湖")
    second = geo_messages("灵隐寺")
    second[0]["tool_calls"][0]["id"] = "geo2"
    second[1]["tool_call_id"] = "geo2"
    result, _ = finalize_output(sample_itinerary, first + second)
    assert [p["name"] for p in result["map_places"]] == ["西湖", "灵隐寺"]
    assert len(result["days"][0]["items"][0]["place_ids"]) == 2
    assert result["days"][0]["items"][0]["geo"] is None


def test_attraction_never_uses_same_named_bus_stop(sample_itinerary):
    sample_itinerary["days"][0]["items"][0]["title"] = "游览西湖"
    result, _ = finalize_output(
        sample_itinerary, geo_messages("西湖", level="公交地铁站点")
    )
    assert result["map_places"] == []
    assert "西湖" in result["map_pending"]


@pytest.mark.asyncio
async def test_map_completion_queries_missing_places_and_daily_route_without_a_model(
    sample_itinerary,
):
    sample_itinerary["days"][0]["items"] = [
        {"time_slot": "09:00-10:00", "title": "西湖", "kind": "attraction", "source": {"kind": "knowledge"}},
        {"time_slot": "10:10-11:00", "title": "灵隐寺", "kind": "attraction", "source": {"kind": "knowledge"}},
    ]
    messages = []
    names = []

    async def execute(calls):
        results = []
        for call in calls:
            function = call["function"]
            args = json.loads(function["arguments"])
            name = function["name"]
            names.append(name)
            if name.endswith("geocode"):
                data = [
                    {
                        "id": args["address"],
                        "name": args["address"],
                        "level": "兴趣点",
                        "location": "120.15,30.24"
                        if args["address"] == "西湖"
                        else "120.12,30.25",
                    }
                ]
            else:
                data = {
                    "mode": "transit",
                    "routes": [
                        {
                            "duration_s": "1200",
                            "distance_m": "5000",
                            "fare_cny": "3",
                            "geometry": "120.15,30.24;120.12,30.25",
                            "segments": [
                                {
                                    "buslines": [
                                        {
                                            "name": "7路",
                                            "departure_stop": "西湖",
                                            "arrival_stop": "灵隐寺",
                                        }
                                    ]
                                }
                            ],
                        }
                    ],
                }
            results.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps({"ok": True, "tool": name, "data": data}),
                }
            )
        return results

    raw = await complete_map_evidence(sample_itinerary, messages, execute)
    result, issues = finalize_output(raw, messages)
    assert names[:2] == ["data__amap_geocode", "data__amap_geocode"]
    assert names[-1] == "data__amap_route"
    assert len(result["map_places"]) == 2
    route = result["transport"][-1]
    assert route["route_geometry"] == "120.15,30.24;120.12,30.25"
    assert route["fare_cny"] == 3
    assert route["day_index"] == 0
    assert route["from_place_id"] != route["to_place_id"]
    assert route["leg_id"].startswith("leg_")
    assert route["source"]["kind"] == "tool"
    assert not any(issue.startswith("schedule_conflict:") for issue in issues)
    assert result["days"][0]["items"][1]["time_slot"] == "10:30-11:20"
    assert any("按核验交通耗时与接驳缓冲顺延" in note for note in result["unconfirmed"])


@pytest.mark.asyncio
async def test_map_completion_keeps_same_segment_buslines_as_alternatives(
    sample_itinerary,
):
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {"time_slot": "09:00-10:00", "title": "少年宫", "kind": "attraction", "source": {"kind": "knowledge"}},
        {"time_slot": "10:10-11:00", "title": "烟霞洞", "kind": "attraction", "source": {"kind": "knowledge"}},
    ]
    messages = []

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name.endswith("geocode"):
                data = [
                    {
                        "id": args["address"],
                        "name": args["address"],
                        "level": "兴趣点",
                        "location": "120.15,30.24" if args["address"] == "少年宫" else "120.12,30.25",
                    }
                ]
            else:
                data = {
                    "mode": "transit",
                    "routes": [
                        {
                            "duration_s": "1800",
                            "distance_m": "6000",
                            "fare_cny": "3",
                            "segments": [
                                {
                                    "buslines": [
                                        {
                                            "name": "7路",
                                            "departure_stop": "少年宫",
                                            "arrival_stop": "洪春桥",
                                        },
                                        {
                                            "name": "27B路",
                                            "departure_stop": "少年宫",
                                            "arrival_stop": "洪春桥",
                                        },
                                    ]
                                },
                                {
                                    "buslines": [
                                        {
                                            "name": "87路",
                                            "departure_stop": "洪春桥",
                                            "arrival_stop": "烟霞洞",
                                        }
                                    ]
                                },
                            ],
                        }
                    ],
                }
            results.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps({"ok": True, "tool": name, "data": data}),
                }
            )
        return results

    result = await complete_map_evidence(sample_itinerary, messages, execute)
    result, issues = finalize_output(result, messages)
    route = result["transport"][-1]

    assert [step["route_name"] for step in route["route_steps"]] == ["7路", "87路"]
    assert [
        (step["from_name"], step["to_name"], step["route_name"])
        for step in route["route_steps"]
    ] == [("少年宫", "洪春桥", "7路"), ("洪春桥", "烟霞洞", "87路")]
    alternate = next(step for step in route["alternatives"] if step["route_name"] == "27B路")
    assert (alternate["from_name"], alternate["to_name"]) == ("少年宫", "洪春桥")
    assert "互为备选，二选一乘坐" in alternate["instruction"]
    assert "不要与主方案连续乘坐" in alternate["instruction"]
    assert alternate["source"]["evidence_id"] == route["source"]["evidence_id"]
    assert any(step["mode"] == "taxi" for step in route["alternatives"])
    assert not any(issue.startswith("route_fact_unverified:") for issue in issues)


@pytest.mark.asyncio
async def test_map_completion_keeps_nearby_dock_pending_and_refines_other_place(
    sample_itinerary,
):
    sample_itinerary["request_summary"]["destination"] = "杭州"
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {
            "time_slot": "09:00-10:00", "title": "西湖游船", "kind": "attraction",
            "source": {"kind": "knowledge"},
        },
        {
            "time_slot": "10:00-11:00", "title": "孤山", "kind": "attraction",
            "source": {"kind": "knowledge"},
        },
    ]
    queried_addresses = []

    async def execute(calls):
        results = []
        for call in calls:
            args = json.loads(call["function"]["arguments"])
            name = call["function"]["name"]
            if name == "data__amap_route":
                data = {
                    "mode": "walking",
                    "routes": [{
                        "duration_s": 300,
                        "distance_m": 500,
                        "geometry": "120.149189,30.255701;120.142752,30.251897",
                    }],
                }
            elif args["address"] == "孤山":
                queried_addresses.append(args["address"])
                candidates = [
                    {
                        "formatted_address": "浙江省杭州市临安区孤山",
                        "location": "118.982639,30.172444",
                        "level": "地名地址信息;自然地名;山",
                    },
                    {
                        "formatted_address": "浙江省杭州市西湖区孤山",
                        "location": "120.142752,30.251897",
                        "level": "地名地址信息;自然地名;山",
                    },
                ]
            elif args["address"] == "西湖":
                queried_addresses.append(args["address"])
                candidates = [{
                    "name": "杭州市西湖游船有限公司游船售票亭",
                    "formatted_address": "杭州市西湖区白堤附近",
                    "location": "120.149189,30.255701",
                    "level": "兴趣点",
                    "type": "交通设施;港口码头;码头",
                }]
            elif "孤山" in args["address"]:
                queried_addresses.append(args["address"])
                candidates = [{
                    "formatted_address": "浙江省杭州市西湖区西湖孤山",
                    "location": "120.142752,30.251897",
                    "level": "住宅区",
                }]
            else:
                queried_addresses.append(args["address"])
                candidates = []
            if name != "data__amap_route":
                data = candidates
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({
                    "ok": True,
                    "tool": name,
                    "data": data,
                }, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, [], execute)

    assert queried_addresses[:2] == ["西湖", "孤山"]
    assert all(
        address.startswith("杭州 ")
        for address in queried_addresses[2:]
    )
    assert result["map_pending"] == ["西湖"]
    assert all("售票亭" not in place["name"] for place in result["map_places"])
    gushan = next(place for place in result["map_places"] if place["name"] == "孤山")
    assert gushan["geo"] == {"lng": 120.142752, "lat": 30.251897}


@pytest.mark.parametrize(("title", "base_name", "nearby_name", "nearby_type"), [
    (
        "西湖环湖观光车",
        "西湖",
        "杭州市西湖游船售票亭",
        "交通设施;港口码头;码头",
    ),
    (
        "三潭印月游船",
        "三潭印月",
        "三潭印月公交站",
        "交通设施;公交站",
    ),
])
@pytest.mark.asyncio
async def test_transport_experience_binds_only_unique_exact_base_geocode(
    sample_itinerary, title, base_name, nearby_name, nearby_type
):
    sample_itinerary["request_summary"].update(
        origin=None, destination="杭州"
    )
    sample_itinerary["transport"] = []
    sample_itinerary["transport_coverage"] = []
    sample_itinerary["days"][0]["items"] = [{
        "time_slot": "09:00-10:00",
        "title": title,
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    queried = []
    call_ids = []

    async def execute(calls):
        results = []
        for call in calls:
            args = json.loads(call["function"]["arguments"])
            queried.append(args["address"])
            call_ids.append(call["id"])
            exact = {
                "id": "poi-" + base_name,
                "name": base_name,
                "level": "兴趣点",
                "location": "120.144302,30.246255",
            }
            nearby = {
                "name": nearby_name,
                "level": "兴趣点",
                "type": nearby_type,
                "location": "120.149189,30.255701",
            }
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({
                    "ok": True,
                    "tool": "data__amap_geocode",
                    "data": [exact, nearby],
                }, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, [], execute)

    assert queried == [base_name]
    assert len(call_ids) == 1
    assert result["map_pending"] == []
    assert len(result["map_places"]) == 1
    place = result["map_places"][0]
    assert place["query_name"] == base_name
    assert place["name"] == base_name
    assert place["poi_id"] == "poi-" + base_name
    assert place["geo"] == {"lng": 120.144302, "lat": 30.246255}
    assert place["source"]["evidence_id"] == call_ids[0]
    assert result["days"][0]["items"][0]["place_ids"] == [place["id"]]


@pytest.mark.parametrize(("title", "base_name", "nearby_name", "nearby_type"), [
    (
        "西湖环湖观光车",
        "西湖",
        "杭州市西湖游船售票亭",
        "交通设施;港口码头;码头",
    ),
    (
        "三潭印月游船",
        "三潭印月",
        "三潭印月公交站",
        "交通设施;公交站",
    ),
])
@pytest.mark.asyncio
async def test_transport_experience_without_exact_geocode_stays_pending(
    sample_itinerary, title, base_name, nearby_name, nearby_type
):
    sample_itinerary["request_summary"].update(
        origin=None, destination="杭州"
    )
    sample_itinerary["transport"] = []
    sample_itinerary["transport_coverage"] = []
    sample_itinerary["days"][0]["items"] = [{
        "time_slot": "09:00-10:00",
        "title": title,
        "kind": "attraction",
        "source": {"kind": "knowledge"},
    }]
    queried = []

    async def execute(calls):
        results = []
        for call in calls:
            args = json.loads(call["function"]["arguments"])
            queried.append(args["address"])
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({
                    "ok": True,
                    "tool": "data__amap_geocode",
                    "data": [{
                        "name": nearby_name,
                        "level": "兴趣点",
                        "type": nearby_type,
                        "location": "120.149189,30.255701",
                    }],
                }, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, [], execute)

    assert queried[0] == base_name
    assert result["map_places"] == []
    assert result["map_pending"] == [base_name]


@pytest.mark.asyncio
async def test_map_completion_retries_a_timed_out_geocode_once(sample_itinerary):
    sample_itinerary["days"][0]["items"] = [
        {
            "time_slot": "09:00-10:00",
            "title": "拙政园",
            "kind": "attraction",
            "source": {"kind": "knowledge"},
        }
    ]
    attempts = 0

    async def execute(calls):
        nonlocal attempts
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            attempts += 1
            if attempts == 1:
                envelope = {
                    "ok": False,
                    "tool": name,
                    "error": {"code": "TOOL_TIMEOUT"},
                }
            else:
                envelope = {
                    "ok": True,
                    "tool": name,
                    "data": [
                        {
                            "id": "garden",
                            "name": args["address"],
                            "level": "兴趣点",
                            "location": "120.63,31.32",
                        }
                    ],
                }
            results.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(envelope, ensure_ascii=False),
                }
            )
        return results

    result = await complete_map_evidence(sample_itinerary, [], execute)

    assert attempts == 2
    assert result["map_pending"] == []
    assert result["map_places"][0]["name"] == "拙政园"


@pytest.mark.asyncio
async def test_map_completion_retries_a_timed_out_route_once(sample_itinerary):
    sample_itinerary["days"][0]["items"] = [
        {
            "time_slot": "09:00-10:00",
            "title": "西湖",
            "kind": "attraction",
            "source": {"kind": "knowledge"},
        },
        {
            "time_slot": "10:10-11:00",
            "title": "灵隐寺",
            "kind": "attraction",
            "source": {"kind": "knowledge"},
        },
    ]
    route_attempts = 0

    async def execute(calls):
        nonlocal route_attempts
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_geocode":
                data = [{
                    "id": args["address"],
                    "name": args["address"],
                    "level": "兴趣点",
                    "location": "120.15,30.24" if args["address"] == "西湖" else "120.12,30.25",
                }]
                envelope = {"ok": True, "tool": name, "data": data}
            else:
                route_attempts += 1
                if route_attempts == 1:
                    envelope = {
                        "ok": False,
                        "tool": name,
                        "error": {"code": "TOOL_TIMEOUT"},
                    }
                else:
                    envelope = {
                        "ok": True,
                        "tool": name,
                        "data": {"routes": [{
                            "duration_s": "1200",
                            "distance_m": "5000",
                            "fare_cny": "3",
                            "geometry": "120.15,30.24;120.12,30.25",
                            "segments": [],
                        }]},
                    }
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(envelope, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, [], execute)

    assert route_attempts == 2
    assert result["transport_coverage"][0]["status"] == "verified"
    assert result["transport"][-1]["source"]["evidence_id"]


@pytest.mark.asyncio
async def test_map_completion_uses_canonical_city_from_destination_label(sample_itinerary):
    sample_itinerary["request_summary"]["destination"] = "苏州逛园林"
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {"time_slot": "09:00-11:00", "title": name, "kind": "attraction", "source": {"kind": "knowledge"}}
        for name in ("拙政园", "平江路")
    ]
    geocode_cities = []

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_geocode":
                geocode_cities.append(args["city"])
                data = [{
                    "name": args["address"],
                    "formatted_address": f"苏州市姑苏区{args['address']}",
                    "level": "兴趣点",
                    "type": "风景名胜;风景名胜;景区",
                    "location": "120.63,31.31" if args["address"] == "拙政园" else "120.64,31.32",
                }]
            else:
                data = {"mode": "walking", "routes": [{"duration_s": "900", "distance_m": "800", "steps": []}]}
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({"ok": True, "tool": name, "data": data}, ensure_ascii=False),
            })
        return results

    messages = []
    result = await complete_map_evidence(sample_itinerary, messages, execute)

    assert geocode_cities and set(geocode_cities) == {"苏州"}
    assert result["request_summary"]["destination"] == "苏州"
    walking_route = next(leg for leg in result["transport"] if leg["mode"] == "walking")
    assert walking_route["route_steps"]
    assert all(step["mode"] == "walking" for step in walking_route["route_steps"])
    assert walking_route["source"]["kind"] == "tool"
    assert walking_route["source"]["evidence_id"]
    assert all(step["source"]["kind"] == "tool" for step in walking_route["route_steps"])
    assert not any(step["mode"] == "transit" for step in walking_route["alternatives"])


@pytest.mark.asyncio
async def test_map_config_does_not_expose_web_service_key(monkeypatch, tmp_path):
    from agent.web.maps import settings

    monkeypatch.setattr(settings, "amap_api_key", "private-web-service-key")
    app = create_app(trace_dir=tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/api/maps/config")
    assert response.json()["preview_available"] is True
    assert "private-web-service-key" not in response.text


@pytest.mark.asyncio
async def test_map_config_exposes_only_the_browser_scoped_js_credentials(
    monkeypatch, tmp_path
):
    from agent.web.maps import settings

    monkeypatch.setattr(settings, "amap_api_key", "private-web-service-key")
    monkeypatch.setattr(settings, "amap_js_api_key", "browser-js-key")
    monkeypatch.setattr(settings, "amap_js_security_code", "browser-security-code")
    app = create_app(trace_dir=tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/api/maps/config")
    assert response.json()["js_available"] is True
    assert response.json()["js_api_key"] == "browser-js-key"
    assert response.json()["js_security_code"] == "browser-security-code"
    assert "private-web-service-key" not in response.text
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.asyncio
async def test_map_preview_rejects_nonfinite_or_out_of_bounds_view(
    monkeypatch, tmp_path
):
    from agent.web.maps import settings

    monkeypatch.setattr(settings, "amap_api_key", "test-key")
    app = create_app(trace_dir=tmp_path)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        for query in (
            "lng=nan&lat=30",
            "lng=120&lat=91",
            "lng=120&lat=30&width=2048",
            "lng=120&lat=30&zoom=22",
        ):
            assert (await client.get("/api/maps/preview?" + query)).status_code == 400


@pytest.mark.asyncio
async def test_partial_timeout_retains_completed_coordinates_and_valid_tool_protocol(
    sample_itinerary,
):
    import asyncio

    from agent.errors import validate_messages

    sample_itinerary["days"][0]["items"][0]["title"] = "游览西湖与灵隐寺"
    messages = [
        {"role": "system", "content": "test"},
        {"role": "user", "content": "杭州旅行"},
    ]

    async def execute(calls):
        call = calls[0]
        args = json.loads(call["function"]["arguments"])
        if args.get("address") == "灵隐寺":
            await asyncio.sleep(0.1)
        return [
            {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps(
                    {
                        "ok": True,
                        "tool": "data__amap_geocode",
                        "data": [
                            {
                                "name": "西湖",
                                "location": "120.15,30.24",
                                "level": "兴趣点",
                            }
                        ],
                    }
                ),
            }
        ]

    result = await complete_map_evidence(
        sample_itinerary, messages, execute, timeout_s=0.02
    )
    assert len(result["map_places"]) == 1
    assert "灵隐寺" in result["map_pending"]
    validate_messages(messages)


@pytest.mark.parametrize(("title", "expected"), [
    ("平江路漫步与午餐", ["平江路"]),
    ("午餐与平江路漫步", ["平江路"]),
    ("外滩夜景、晚餐", ["外滩"]),
    ("午餐与休息", []),
    ("前往车站与返程准备", []),
])
def test_named_sight_is_not_discarded_with_a_separate_meal_clause(title, expected):
    assert activity_places(title) == expected


@pytest.mark.parametrize("light", ["夕照", "日落", "日出", "晚霞"])
def test_light_descriptions_are_not_separate_places(light):
    assert activity_places(f"雷峰塔与{light}") == ["雷峰塔"]


@pytest.mark.parametrize("title, places", [
    ("雷峰塔与夕照亭", ["雷峰塔", "夕照亭"]),
    ("断桥与平湖秋月", ["断桥", "平湖秋月"]),
    ("日落公园与雷峰塔", ["日落公园", "雷峰塔"]),
])
def test_light_words_inside_place_names_are_preserved(title, places):
    assert activity_places(title) == places


async def _run_hangzhou_endpoint_case(
    sample_itinerary, geocodes, *, first_title="西湖景区", second_title="断桥残雪",
    user_text="想去西湖景区和断桥残雪", return_messages=False,
):
    sample_itinerary["request_summary"].update(destination="杭州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["transport_coverage"] = []
    sample_itinerary["days"][0]["items"] = [
        {
            "time_slot": "09:00-10:00",
            "title": first_title,
            "kind": "attraction",
            "source": {"kind": "knowledge"},
        },
        {
            "time_slot": "10:00-11:00",
            "title": second_title,
            "kind": "attraction",
            "source": {"kind": "knowledge"},
        },
    ]
    messages = [{"role": "user", "content": user_text}]
    for index, (query, candidate) in enumerate(geocodes):
        candidates = candidate if isinstance(candidate, list) else [candidate]
        evidence = geo_messages(query, candidates=candidates)
        call_id = f"endpoint-geo-{index}"
        evidence[0]["tool_calls"][0]["id"] = call_id
        evidence[1]["tool_call_id"] = call_id
        messages.extend(evidence)

    route_queries = []

    async def execute(calls):
        results = []
        for call in calls:
            function = call["function"]["name"]
            arguments = json.loads(call["function"]["arguments"])
            assert function == "data__amap_route"
            route_queries.append(arguments)
            results.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": json.dumps({
                    "ok": True,
                    "tool": function,
                    "data": {
                        "mode": arguments["mode"],
                        "routes": [{"duration_s": 600, "distance_m": 1200}],
                    },
                }, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, messages, execute)
    if return_messages:
        return result, route_queries, messages
    return result, route_queries


@pytest.mark.asyncio
async def test_unique_exact_endpoint_beats_a_broader_west_lake_alias(
    sample_itinerary,
):
    result, route_queries = await _run_hangzhou_endpoint_case(
        sample_itinerary,
        [
            ("西湖景区", {
                "id": "west-lake-exact",
                "name": "西湖景区",
                "location": "120.1400,30.2400",
                "level": "兴趣点",
            }),
            ("西湖", {
                "id": "west-lake-broad",
                "name": "西湖",
                "location": "120.1410,30.2410",
                "level": "兴趣点",
            }),
            ("断桥残雪", {
                "id": "broken-bridge",
                "name": "断桥残雪",
                "location": "120.1500,30.2500",
                "level": "兴趣点",
            }),
        ],
    )

    exact_place = next(
        place for place in result["map_places"]
        if place["poi_id"] == "west-lake-exact"
    )
    coverage = next(
        leg for leg in result["transport_coverage"]
        if leg["from_name"] == "西湖景区" and leg["to_name"] == "断桥残雪"
    )
    assert exact_place["source"]["evidence_id"] == "endpoint-geo-0"
    assert exact_place["id"] in result["days"][0]["items"][0]["place_ids"]
    assert len(route_queries) == 1
    assert route_queries[0]["origin"] == "120.14,30.24"
    assert coverage["status"] == "verified"


@pytest.mark.asyncio
async def test_hangzhou_checkin_suffix_still_binds_saved_exact_poi_and_route(
    sample_itinerary,
):
    result, route_queries = await _run_hangzhou_endpoint_case(
        sample_itinerary,
        [
            ("西湖", {
                "id": "saved-west-lake",
                "name": "西湖",
                "location": "120.144302,30.246255",
                "level": "兴趣点",
            }),
            ("断桥残雪打卡", [
                {
                    "id": "saved-broken-bridge",
                    "name": "杭州西湖风景名胜区-断桥残雪",
                    "location": "120.151347,30.258151",
                    "level": "兴趣点",
                },
                {
                    "id": "nearby-broken-bridge-pavilion",
                    "name": "断桥残雪碑亭",
                    "location": "120.152144,30.259153",
                    "level": "兴趣点",
                    "type": "风景名胜;风景名胜;风景名胜",
                },
            ]),
        ],
        first_title="西湖",
        second_title="断桥残雪打卡",
    )

    assert activity_places("断桥残雪打卡") == ["断桥残雪"]
    assert result["map_pending"] == []
    broken_bridge = next(
        place for place in result["map_places"]
        if place["poi_id"] == "saved-broken-bridge"
    )
    assert broken_bridge["source"]["evidence_id"] == "endpoint-geo-1"
    assert result["days"][0]["items"][1]["place_ids"] == [broken_bridge["id"]]
    assert len(route_queries) == 1
    assert route_queries[0]["origin"] == "120.144302,30.246255"
    assert route_queries[0]["destination"] == "120.151347,30.258151"
    coverage = next(
        leg for leg in result["transport_coverage"]
        if leg["from_name"] == "西湖" and leg["to_name"] == "断桥残雪"
    )
    assert coverage["status"] == "verified"


@pytest.mark.asyncio
async def test_multiple_exact_endpoint_places_remain_deferred(sample_itinerary):
    result, route_queries = await _run_hangzhou_endpoint_case(
        sample_itinerary,
        [
            ("西湖景区", {
                "id": "west-lake-exact-query",
                "name": "西湖景区",
                "location": "120.1400,30.2400",
                "level": "兴趣点",
            }),
            ("湖景区", {
                "id": "west-lake-exact-name",
                "name": "西湖景区",
                "location": "120.1410,30.2410",
                "level": "兴趣点",
            }),
            ("断桥残雪", {
                "id": "broken-bridge",
                "name": "断桥残雪",
                "location": "120.1500,30.2500",
                "level": "兴趣点",
            }),
        ],
    )

    coverage = next(
        leg for leg in result["transport_coverage"]
        if leg["from_name"] == "西湖景区" and leg["to_name"] == "断桥残雪"
    )
    assert len([
        place for place in result["map_places"]
        if place["name"] == "西湖景区" or place["query_name"] == "西湖景区"
    ]) == 2
    assert coverage["status"] == "deferred"
    assert not route_queries


@pytest.mark.asyncio
async def test_specific_composite_endpoint_survives_final_route_validation(sample_itinerary):
    result, route_queries, messages = await _run_hangzhou_endpoint_case(
        sample_itinerary,
        [
            ("西湖", {
                "id": "finalizer-west-lake",
                "name": "杭州西湖风景名胜区",
                "location": "120.121358,30.222692",
                "level": "兴趣点",
                "type": "风景名胜;风景名胜;国家级景点",
            }),
            ("断桥", {
                "id": "finalizer-broken-bridge",
                "name": "杭州西湖风景名胜区-断桥残雪",
                "location": "120.151347,30.258151",
                "level": "兴趣点",
                "type": "风景名胜;风景名胜;国家级景点",
            }),
            ("苏堤春晓", {
                "id": "finalizer-su-causeway",
                "name": "杭州西湖风景名胜区-苏堤春晓",
                "location": "120.137960,30.243880",
                "level": "兴趣点",
                "type": "风景名胜;风景名胜相关;旅游景点",
            }),
        ],
        first_title="游览西湖断桥",
        second_title="苏堤春晓",
        user_text="想去西湖和断桥。",
        return_messages=True,
    )

    assert len(route_queries) == 1
    bridge_id = next(
        place["id"] for place in result["map_places"]
        if place["poi_id"] == "finalizer-broken-bridge"
    )
    local_leg = next(
        leg for leg in result["transport"] if leg.get("from_place_id") == bridge_id
    )

    finalized, issues = finalize_output(result, messages)

    coverage = next(
        leg for leg in finalized["transport_coverage"]
        if leg["from_name"] == "西湖断桥"
    )
    assert local_leg["to_place_id"] == next(
        place["id"] for place in result["map_places"]
        if place["poi_id"] == "finalizer-su-causeway"
    )
    assert coverage["status"] == "verified"
    assert coverage["evidence_id"] == local_leg["source"]["evidence_id"]
    assert not any("路线证据未通过最终核验" in issue for issue in issues)


@pytest.mark.asyncio
async def test_suzhou_expanded_pingjiang_label_binds_exact_street_poi_and_route(
    sample_itinerary,
):
    sample_itinerary["request_summary"].update(destination="苏州", origin=None)
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {
            "time_slot": "10:00-12:00", "title": "游览拙政园",
            "kind": "attraction", "source": {"kind": "knowledge"},
        },
        {
            "time_slot": "14:00-16:00", "title": "平江路历史文化街区游览",
            "kind": "attraction", "source": {"kind": "knowledge"},
        },
    ]
    messages = [{"role": "user", "content": "苏州游览拙政园和平江路。"}]
    geocodes = {
        "拙政园": {
            "id": "B020001R2Q", "name": "拙政园",
            "location": "120.629211,31.324194", "level": "兴趣点",
        },
        "平江路": {
            "id": "B0FFG6OTD5", "name": "平江路",
            "formatted_address": "苏州市姑苏区白塔东路65号平江路",
            "location": "120.634556,31.313969", "level": "兴趣点",
            "type": "风景名胜;风景名胜;国家级景点",
        },
    }
    queries, route_queries = [], []

    async def execute(calls):
        results = []
        for call in calls:
            name = call["function"]["name"]
            args = json.loads(call["function"]["arguments"])
            if name == "data__amap_geocode":
                queries.append(args["address"])
                data = [geocodes[args["address"]]] if args["address"] in geocodes else []
            else:
                route_queries.append(args)
                data = {
                    "mode": args.get("mode", "walking"),
                    "routes": [{"duration_s": 1201, "distance_m": 1501}],
                }
            results.append({
                "role": "tool", "tool_call_id": call["id"],
                "content": json.dumps({"ok": True, "tool": name, "data": data}, ensure_ascii=False),
            })
        return results

    result = await complete_map_evidence(sample_itinerary, messages, execute)

    assert activity_places("平江路历史文化街区游览") == ["平江路"]
    assert "平江路" in queries
    assert "平江路历史文化街区" not in queries
    pingjiang = next(place for place in result["map_places"] if place["poi_id"] == "B0FFG6OTD5")
    assert pingjiang["query_name"] == "平江路"
    assert pingjiang["source"]["evidence_id"].startswith("map_")
    assert result["map_pending"] == []
    assert route_queries[0]["origin"] == "120.629211,31.324194"
    assert route_queries[0]["destination"] == "120.634556,31.313969"
def _scoped_geo_messages(call_id, city, address, candidates):
    messages = geo_messages(address, candidates=candidates)
    messages[0] = tool_call(call_id, "data__amap_geocode", {"address": address, "city": city})
    messages[1]["tool_call_id"] = call_id
    return messages


@pytest.mark.parametrize("scope, expected", [
    ("城西站", None),
    ("青羊区", "park-main"),
    ("锦江区", None),
])
def test_same_name_geocode_requires_matching_address_scope(scope, expected):
    from agent.maps.places import geocode_evidence

    main = {"id": "park-main", "name": "市民公园", "location": "104.057641,30.656990",
            "formatted_address": "成都市青羊区小南街8号市民公园", "type": "风景名胜;公园广场"}
    other = {"id": "park-other", "name": "市民公园", "location": "104.546673,30.397162",
             "formatted_address": "成都市简阳市公园后街市民公园", "type": "风景名胜;公园广场"}
    retry_row = main if expected else other
    messages = _scoped_geo_messages("bare", "成都", "市民公园", [main, other])
    messages += _scoped_geo_messages("retry", "成都", f"成都 {scope} 市民公园", [retry_row])
    places = geocode_evidence(messages)
    if expected:
        assert [(place["poi_id"], place["evidence_id"]) for place in places] == [(expected, "retry")]
    else:
        assert places == []


def test_chengdu_landmark_preserves_verified_district_across_retries():
    from agent.maps.places import geocode_evidence

    main = {"id": "park-main", "name": "人民公园", "location": "104.057641,30.656990",
            "formatted_address": "成都市青羊区小南街8号人民公园", "type": "风景名胜;公园广场"}
    other = {"id": "park-other", "name": "人民公园", "location": "104.546673,30.397162",
             "formatted_address": "成都市简阳市公园后街人民公园", "type": "风景名胜;公园广场"}
    messages = _scoped_geo_messages("bare", "成都", "人民公园", [other, main])
    messages += _scoped_geo_messages("retry", "成都", "成都 成都东 人民公园", [other])

    places = geocode_evidence(messages)
    assert [(place["poi_id"], place["evidence_id"]) for place in places] == [("park-main", "bare")]


def test_legacy_geocode_with_null_city_keeps_exact_candidate():
    from agent.maps.places import geocode_evidence

    messages = geo_messages("拙政园")
    messages[0] = tool_call("geo", "data__amap_geocode", {"address": "拙政园", "city": None})
    assert [place["name"] for place in geocode_evidence(messages)] == ["拙政园"]


@pytest.mark.parametrize("include_official", [True, False])
def test_wuhou_shrine_resolves_only_the_official_place(include_official):
    from agent.maps.places import geocode_evidence

    rows = [
        {"id": "street", "name": "武侯祠大街", "location": "104.049752,30.644425",
         "formatted_address": "成都市武侯区武侯祠大街", "type": "地名地址信息;道路名"},
        {"id": "visitor-center", "name": "成都武侯祠博物馆游客中心", "location": "104.048721,30.644663",
         "formatted_address": "成都市武侯区武侯祠大街231号", "type": "风景名胜;风景名胜相关"},
        {"id": "west-area", "name": "成都武侯祠博物馆西区", "location": "104.047778,30.644475",
         "formatted_address": "成都市武侯区武侯祠大街231号", "type": "风景名胜;风景名胜相关"},
    ]
    if include_official:
        rows.append({
            "id": "shrine", "name": "成都武侯祠博物馆", "location": "104.047992,30.646168",
            "formatted_address": "成都市武侯区武侯祠大街231号", "type": "风景名胜;风景名胜相关",
        })
    messages = _scoped_geo_messages("wuhou", "成都", "武侯祠", rows)
    places = geocode_evidence(messages)
    assert [place["poi_id"] for place in places] == (["shrine"] if include_official else [])


@pytest.mark.asyncio
async def test_map_completion_queries_rebuilt_canonical_route(sample_itinerary):
    sample_itinerary["request_summary"].update(origin=None, destination="成都")
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {"title": "熊猫基地游览", "time_slot": "09:00-10:00", "kind": "attraction", "source": {"kind": "knowledge"}},
        {"title": "人民公园", "time_slot": "11:30-12:30", "kind": "attraction", "source": {"kind": "knowledge"}},
    ]
    messages = [
        *_scoped_geo_messages("panda", "成都", "成都大熊猫繁育研究基地", [{
            "id": "panda", "name": "成都大熊猫繁育研究基地", "location": "104.138176,30.740573",
            "formatted_address": "成都市成华区熊猫大道1375号", "level": "兴趣点",
        }]),
        *_scoped_geo_messages("park", "成都", "成都 青羊区 人民公园", [{
            "id": "park", "name": "人民公园", "location": "104.057641,30.656990",
            "formatted_address": "成都市青羊区小南街8号", "level": "兴趣点",
        }]),
    ]

    async def execute(calls):
        results = []
        for call in calls:
            function = call["function"]
            args = json.loads(function["arguments"])
            response = {"ok": False, "tool": function["name"], "error": {"code": "NO_RESULT"}}
            if function["name"] == "data__amap_route":
                assert (args["origin"], args["destination"]) == ("104.138176,30.740573", "104.057641,30.65699")
                response.update(ok=True, data={"mode": args["mode"], "routes": [
                    {"duration_s": 2400, "distance_m": 16000, "fare_cny": 4},
                ]})
                del response["error"]
            results.append({
                "role": "tool", "tool_call_id": call["id"],
                "content": json.dumps(response, ensure_ascii=False),
            })
        return results

    completed = await complete_map_evidence(sample_itinerary, messages, execute)
    [route] = completed["transport_coverage"]
    assert (route["from_name"], route["to_name"]) == ("成都大熊猫繁育研究基地", "人民公园")
    assert route["status"] == "verified"
    assert route["evidence_id"] == completed["transport"][0]["source"]["evidence_id"]
    finalized, issues = finalize_output(completed, messages)
    assert not any(issue.startswith("route_coverage:") for issue in issues)
    assert finalized["transport_coverage"][0]["status"] == "verified"


def test_hong_kong_colocated_mtr_and_bus_stop_geocodes_are_accepted_while_non_matching_or_mainland_stay_rejected(
    sample_itinerary,
):
    from agent.maps.places import geocode_evidence

    sample_itinerary["request_summary"].update(origin="深圳市", destination="香港")
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {"title": "香港海洋公园", "time_slot": "09:00-12:00", "kind": "attraction", "source": {"kind": "knowledge"}},
        {"title": "铜锣湾时代广场", "time_slot": "13:30-16:00", "kind": "attraction", "source": {"kind": "knowledge"}},
    ]
    messages = [
        *_scoped_geo_messages("hk_ocean", "香港", "香港海洋公园", [{
            "formatted_address": "香港特别行政区南区香港海洋公园(地铁站)",
            "location": "114.179442,22.245990",
            "level": "公交地铁站点",
        }]),
        *_scoped_geo_messages("hk_times", "香港", "香港 铜锣湾时代广场", [{
            "formatted_address": "香港特别行政区湾仔区铜锣湾时代广场(公交站)",
            "location": "114.187049,22.275590",
            "level": "公交地铁站点",
        }]),
        *_scoped_geo_messages("hk_mismatch_stop", "香港", "尖沙咀", [{
            "formatted_address": "香港特别行政区油尖旺区尖沙咀码头(公交站)",
            "location": "114.168800,22.293900",
            "level": "公交地铁站点",
        }]),
        *_scoped_geo_messages("hk_mainland_leak", "香港", "凌霄阁", [{
            "formatted_address": "广东省东莞市凌霄阁",
            "location": "113.789448,22.791829",
            "level": "兴趣点",
        }]),
        *_scoped_geo_messages("hz_bus_stop", "杭州", "西湖", [{
            "formatted_address": "浙江省杭州市西湖区西湖(公交站)",
            "location": "120.150000,30.250000",
            "level": "公交地铁站点",
        }]),
    ]
    accepted = geocode_evidence(messages)
    assert {place["target"] for place in accepted} == {"香港海洋公园", "铜锣湾时代广场"}

    result, issues = finalize_output(sample_itinerary, messages)
    assert {place["name"] for place in result["map_places"]} == {"香港海洋公园", "铜锣湾时代广场"}
    assert result["map_pending"] == []
    assert not any(issue.startswith("map_coverage:") for issue in issues)


@pytest.mark.asyncio
async def test_map_completion_prefixes_hong_kong_geocode_queries_without_double_prefixing(sample_itinerary):
    sample_itinerary["request_summary"].update(origin=None, destination="香港")
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {"title": "香港海洋公园", "time_slot": "09:00-12:00", "kind": "attraction", "source": {"kind": "knowledge"}},
        {"title": "铜锣湾时代广场", "time_slot": "13:30-16:00", "kind": "attraction", "source": {"kind": "knowledge"}},
    ]
    seen_addresses: list[str] = []

    async def execute(calls):
        results = []
        for call in calls:
            function = call["function"]
            args = json.loads(function["arguments"])
            if function["name"] == "data__amap_geocode":
                seen_addresses.append(args["address"])
                if "海洋公园" in args["address"]:
                    payload = [{"formatted_address": "香港特别行政区南区香港海洋公园(地铁站)", "location": "114.179442,22.245990", "level": "公交地铁站点"}]
                else:
                    payload = [{"formatted_address": "香港特别行政区湾仔区铜锣湾时代广场(公交站)", "location": "114.187049,22.275590", "level": "公交地铁站点"}]
                results.append({
                    "role": "tool", "tool_call_id": call["id"],
                    "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": payload}, ensure_ascii=False),
                })
            else:
                results.append({
                    "role": "tool", "tool_call_id": call["id"],
                    "content": json.dumps({
                        "ok": True, "tool": "data__amap_route",
                        "data": {"mode": args["mode"], "routes": [{"duration_s": 1200, "distance_m": 6200, "fare_cny": 10}]},
                    }, ensure_ascii=False),
                })
        return results

    completed = await complete_map_evidence(sample_itinerary, [], execute)
    assert seen_addresses == ["香港海洋公园", "香港 铜锣湾时代广场"]
    assert {place["name"] for place in completed["map_places"]} == {"香港海洋公园", "铜锣湾时代广场"}
    assert completed["map_pending"] == []


def test_chengdu_kuanzhai_xiangzi_official_scenic_poi_is_accepted(sample_itinerary):
    from agent.maps.places import geocode_evidence

    sample_itinerary["request_summary"].update(origin="上海", destination="成都")
    sample_itinerary["transport"] = []
    sample_itinerary["days"][0]["items"] = [
        {"title": "宽窄巷子", "time_slot": "09:30-11:30", "kind": "attraction", "source": {"kind": "knowledge"}},
    ]
    messages = _scoped_geo_messages(
        "kz_poi",
        "成都",
        "宽窄巷子",
        [
            {
                "id": "B0L2J56OCO",
                "name": "宽窄巷子·宽厂",
                "formatted_address": "成都市青羊区宽巷子1(宽窄巷子地铁站B口步行440米)宽窄巷子·宽厂",
                "location": "104.055147,30.663250",
                "level": "兴趣点",
                "type": "风景名胜;风景名胜;风景名胜",
            },
            {
                "id": "B001C8UBZO",
                "name": "宽窄巷子东广场",
                "formatted_address": "成都市青羊区长顺上街116号",
                "location": "104.055681,30.663117",
                "level": "兴趣点",
                "type": "风景名胜;公园广场;城市广场",
            },
        ],
    )
    accepted = geocode_evidence(messages)
    assert len(accepted) == 1
    assert accepted[0]["target"] == "宽窄巷子"
    result, issues = finalize_output(sample_itinerary, messages)
    assert len(result["map_places"]) == 1
    assert result["map_pending"] == []
    assert not any(issue.startswith("map_coverage:") for issue in issues)
