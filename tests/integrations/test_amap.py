from typing import ClassVar

import httpx
import pytest


def test_fire_station_is_not_a_historic_district_even_from_saved_evidence():
    import json

    from agent.maps.places import geocode_evidence
    from agent.maps.provider import _place_candidates

    query = "平江路历史街区"
    facility = {"name": "平江路历史街区仓街消防中队", "type": "政府机构及社会团体;消防机关", "location": "120.63,31.32"}
    assert _place_candidates([facility], query) == []
    assert _place_candidates([facility], facility["name"])[0]["name"] == facility["name"]
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "geo", "function": {"name": "data__amap_geocode", "arguments": {"address": query, "city": "苏州"}}}]},
        {"role": "tool", "tool_call_id": "geo", "content": json.dumps({"ok": True, "tool": "data__amap_geocode", "data": [facility]})},
    ]
    assert geocode_evidence(messages) == []


@pytest.mark.parametrize("query", ["外滩", "上海虹桥站 - 外滩", "上海 外滩"])
def test_road_entrance_direction_cannot_satisfy_a_landmark(query):
    import json

    from agent.maps.places import geocode_evidence, place_name_matches
    from agent.maps.provider import _place_candidates

    candidate = {
        "id": "test-road-entry", "name": "延安高架路入口(外滩方向)",
        "type": "地名地址信息;交通地名;城市快速路入口", "cityname": "上海市",
        "formatted_address": "上海市闵行区延安高架路入口(外滩方向)",
        "location": "121.32,31.20", "level": "兴趣点",
    }

    def evidence(address):
        return [
            {"role": "assistant", "tool_calls": [{"id": "geo", "function": {
                "name": "data__amap_geocode", "arguments": {"address": address, "city": "上海"},
            }}]},
            {"role": "tool", "tool_call_id": "geo", "content": json.dumps({
                "ok": True, "tool": "data__amap_geocode", "data": [candidate],
            }, ensure_ascii=False)},
        ]

    assert _place_candidates([candidate], query) == []
    assert geocode_evidence(evidence(query)) == []
    assert not place_name_matches("外滩", candidate["name"])
    explicit = candidate["name"]
    assert _place_candidates([candidate], explicit)[0]["name"] == explicit
    assert geocode_evidence(evidence(explicit))[0]["name"] == explicit


def test_scenic_identity_is_unique_without_choosing_a_nearby_facility():
    from agent.maps.provider import _place_candidates

    def poi(name, kind="风景名胜;风景名胜;风景名胜"):
        return {"id": name + kind, "name": name, "type": kind, "location": "120.1,30.1"}

    assert [p["name"] for p in _place_candidates([poi("外滩"), poi("外滩", "地名地址信息;热点地名;热点地名")], "外滩")] == ["外滩"]
    assert [p["name"] for p in _place_candidates([poi("雷峰塔景区"), poi("雷峰塔景区雷峰塔"), poi("雷峰塔景区游客中心", "生活服务")], "雷峰塔")] == ["雷峰塔景区"]
    assert [p["name"] for p in _place_candidates([poi("九寨沟-诺日朗瀑布"), poi("九寨沟诺日朗瀑布厕所", "公共设施")], "诺日朗瀑布")] == ["九寨沟-诺日朗瀑布"]
    assert len(_place_candidates([poi("西湖景区"), poi("西湖风景区")], "西湖")) == 2

from agent.maps.provider import AMapProvider


class NoopLimiter:
    async def acquire(self, provider: str) -> None:
        assert provider == "amap"


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeClient:
    response = None
    requests: ClassVar[list[tuple[str, dict]]] = []
    client_options: ClassVar[list[dict]] = []

    def __init__(self, **kwargs):
        self.client_options.append(kwargs)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def get(self, url, *, params):
        self.requests.append((url, params))
        return FakeResponse(self.response)


@pytest.fixture(autouse=True)
def reset_fake_client(monkeypatch):
    FakeClient.requests = []
    FakeClient.client_options = []
    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)


@pytest.mark.asyncio
async def test_amap_geocode_returns_only_allowlisted_fields():
    FakeClient.response = {
        "status": "1",
        "geocodes": [
            {"formatted_address": "杭州西湖", "location": "120,30", "level": "景点", "secret": "drop"}  # public-scan: synthetic-fixture
        ],
    }
    provider = AMapProvider("geo", "test-key", NoopLimiter())

    result = await provider.fetch(address="西湖", city="杭州")

    assert result.ok
    assert all(options.get("trust_env") is False for options in FakeClient.client_options)
    assert result.data == [
        {
            "formatted_address": "杭州西湖",
            "location": "120,30",
            "level": "景点",
        }
    ]
    assert FakeClient.requests[0][0].endswith("/v3/place/text")
    url, params = FakeClient.requests[-1]
    assert url.endswith("/v3/geocode/geo")
    assert params["key"] == "test-key"


@pytest.mark.asyncio
async def test_geocode_30001_retries_city_and_landmark_once(monkeypatch):
    provider = AMapProvider("geo", "test-key", NoopLimiter())
    calls = []

    async def get(path, params):
        calls.append((path, params.copy()))
        if path.endswith("/place/text"):
            return {"status": "1", "pois": []}
        if params["address"] == "东方明珠":
            return {"status": "0", "infocode": "30001"}
        return {"status": "1", "geocodes": [{
            "formatted_address": "上海市浦东新区东方明珠", "location": "121.5,31.2", "level": "兴趣点",
        }]}

    monkeypatch.setattr(provider, "_get", get)
    result = await provider.fetch(address="东方明珠", city="上海")

    assert result.ok
    assert result.data[0]["formatted_address"] == "上海市浦东新区东方明珠"
    assert [params.get("address") for path, params in calls if path.endswith("/geocode/geo")] == [
        "东方明珠", "上海 东方明珠",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("address,city,infocode", [
    ("东方明珠", "上海", "10001"),
    ("东方明珠", "", "30001"),
    ("上海 东方明珠", "上海", "30001"),
])
async def test_geocode_does_not_retry_other_errors_or_repeated_city(monkeypatch, address, city, infocode):
    provider = AMapProvider("geo", "test-key", NoopLimiter())
    calls = []

    async def get(path, params):
        calls.append((path, params.copy()))
        if path.endswith("/place/text"):
            return {"status": "1", "pois": []}
        return {"status": "0", "infocode": infocode}

    monkeypatch.setattr(provider, "_get", get)
    result = await provider.fetch(address=address, city=city)

    assert not result.ok
    assert sum(path.endswith("/geocode/geo") for path, _ in calls) == 1


@pytest.mark.asyncio
async def test_geocode_city_fallback_does_not_promote_district_to_landmark(monkeypatch):
    import json

    from agent.maps.places import geocode_evidence

    provider = AMapProvider("geo", "test-key", NoopLimiter())

    async def get(path, params):
        if path.endswith("/place/text"):
            return {"status": "1", "pois": []}
        if params["address"] == "东方明珠":
            return {"status": "0", "infocode": "30001"}
        return {"status": "1", "geocodes": [{
            "formatted_address": "上海市浦东新区", "location": "121.5,31.2", "level": "区县",
        }]}

    monkeypatch.setattr(provider, "_get", get)
    result = await provider.fetch(address="东方明珠", city="上海")
    assert result.ok
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "geo", "function": {
            "name": "data__amap_geocode", "arguments": {"address": "东方明珠", "city": "上海"},
        }}]},
        {"role": "tool", "tool_call_id": "geo", "content": json.dumps({
            "ok": result.ok, "tool": "data__amap_geocode", "data": result.data,
        }, ensure_ascii=False)},
    ]
    assert geocode_evidence(messages) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("canonical", ["平江历史街区", "平江路"])
async def test_historic_district_retries_only_unique_scenic_canonical_name(monkeypatch, canonical):
    provider = AMapProvider("geo", "test-key", NoopLimiter())
    queries = []

    async def get(path, params):
        queries.append(params["keywords"])
        name = "平江历史街区-尚堂弄" if len(queries) == 1 else canonical
        return {"status": "1", "pois": [{"name": name, "type": "风景名胜;风景名胜;景区", "location": "120.63,31.31"}]}

    monkeypatch.setattr(provider, "_get", get)
    result = await provider.fetch(address="平江路历史街区", city="苏州")
    assert queries == ["平江路历史街区", "平江历史街区"]
    assert result.data[0]["name"] == canonical


def test_city_prefixed_scenic_poi_beats_its_distinct_annexes():
    from agent.maps.provider import _place_candidates

    main = {"name": "上海豫园", "cityname": "上海市", "type": "风景名胜;风景名胜;国家级景点", "location": "121.49,31.22"}
    annex = {**main, "name": "豫园-内园"}
    assert _place_candidates([main, annex], "豫园")[0]["name"] == "上海豫园"
    assert len(_place_candidates([main, {**main, "id": "another"}], "豫园")) == 2


@pytest.mark.asyncio
async def test_district_retry_never_substitutes_a_facility_or_ambiguous_point(monkeypatch):
    provider = AMapProvider("geo", "test-key", NoopLimiter())

    async def get(path, params):
        query = params["keywords"]
        if query == "平江路历史街区":
            return {"status": "1", "pois": [{"name": "平江历史街区-尚堂弄", "type": "风景名胜;旅游景点", "location": "120.63,31.31"}]}
        return {"status": "1", "pois": [{"name": "平江历史街区", "type": "政府机构;消防机关", "location": "120.64,31.32"}]}

    monkeypatch.setattr(provider, "_get", get)
    result = await provider.fetch(address="平江路历史街区", city="苏州")
    assert result.data[0]["name"] == "平江历史街区-尚堂弄"


@pytest.mark.asyncio
async def test_amap_cycling_v4_response_is_normalized():
    FakeClient.response = {
        "errcode": 0,
        "data": {"paths": [{"duration": "600", "distance": "1200", "steps": []}]},
    }
    provider = AMapProvider("route", "test-key", NoopLimiter())

    result = await provider.fetch(
        origin="120,30", destination="120.1,30.1", mode="cycling"
    )

    assert result.ok
    assert result.data["routes"][0]["duration_s"] == "600"
    assert FakeClient.requests[0][0].endswith("/v4/direction/bicycling")


@pytest.mark.asyncio
async def test_amap_transit_uses_city_and_v3_route_shape():
    FakeClient.response = {
        "status": "1",
        "route": {
            "transits": [
                {"duration": "1800", "distance": "5000", "walking_distance": "300", "segments": []}
            ]
        },
    }
    provider = AMapProvider("route", "test-key", NoopLimiter())

    result = await provider.fetch(
        origin="120,30", destination="120.1,30.1", mode="transit", city="杭州"
    )

    assert result.ok
    assert result.data["routes"][0]["walking_distance_m"] == "300"
    assert FakeClient.requests[0][1]["city"] == "杭州"


@pytest.mark.asyncio
async def test_amap_transit_keeps_executable_steps_without_bulk_geometry():
    FakeClient.response = {
        "status": "1",
        "route": {"transits": [{
            "duration": "1615", "distance": "8665", "walking_distance": "585",
            "segments": [{
                "walking": {
                    "distance": "255", "duration": "247", "polyline": "discard",
                    "steps": [{"instruction": "步行至火车东站", "distance": "255",
                               "duration": "247", "polyline": "discard"}],
                },
                "bus": {"buslines": [{
                    "name": "地铁1号线", "distance": "8080", "duration": "990",
                    "departure_stop": {"name": "火车东站", "location": "discard"},
                    "arrival_stop": {"name": "龙翔桥"},
                    "via_stops": [{"name": "武林广场", "location": "discard"}],
                    "station_start_time": "0602", "station_end_time": "2319",
                    "polyline": "discard",
                }]},
            }],
        }]},
    }
    provider = AMapProvider("route", "test-key", NoopLimiter())

    result = await provider.fetch(
        origin="120,30", destination="120.1,30.1", mode="transit", city="杭州"
    )

    assert result.ok
    route = result.data["routes"][0]
    assert route["segments"][0]["walking"]["steps"][0]["instruction"] == "步行至火车东站"
    line = route["segments"][0]["buslines"][0]
    assert line["start_time"] == "06:02"
    assert line["end_time"] == "23:19"
    assert line["via_stops"] == ["武林广场"]
    assert "discard" not in str(result.data)
    assert len(str(result.data)) < 1500


@pytest.mark.asyncio
async def test_amap_route_extracts_compact_valid_geometry_from_steps():
    FakeClient.response = {
        "status": "1",
        "route": {"paths": [{
            "duration": "600", "distance": "1200",
            "steps": [{"instruction": "沿路步行", "polyline": "120,30;120.01,30.01;bad;181,30;120.02,30.02"}],
        }]},
    }
    provider = AMapProvider("route", "test-key", NoopLimiter())

    result = await provider.fetch(origin="120,30", destination="120.02,30.02", mode="walking")

    assert result.ok
    assert result.data["routes"][0]["geometry"] == "120.000000,30.000000;120.010000,30.010000;120.020000,30.020000"


@pytest.mark.asyncio
async def test_amap_rejects_route_with_identical_endpoints_without_querying_provider():
    provider = AMapProvider("route", "test-key", NoopLimiter())

    result = await provider.fetch(origin="104.242600,33.252008", destination="104.242600,33.252008", mode="walking")

    assert not result.ok
    assert result.error_detail == "AMAP_ROUTE_IDENTICAL_ENDPOINTS"
    assert FakeClient.requests == []


def test_amap_geometry_is_sampled_and_omitted_for_invalid_lines():
    from agent.maps.provider import _route_geometry

    route = {"polyline": ";".join(f"{120 + index / 1000},30" for index in range(100))}
    geometry = _route_geometry(route)["geometry"].split(";")
    assert len(geometry) == 100
    assert geometry[0] == "120.000000,30.000000"
    assert geometry[-1] == "120.099000,30.000000"
    assert _route_geometry({"polyline": "invalid"}) == {}


@pytest.mark.asyncio
async def test_amap_provider_does_not_leak_key_in_upstream_error(monkeypatch):
    class FailedClient(FakeClient):
        async def get(self, _url, *, params):
            raise httpx.ConnectError(f"request failed with key={params['key']}")

    monkeypatch.setattr(httpx, "AsyncClient", FailedClient)
    provider = AMapProvider("geo", "do-not-leak", NoopLimiter())

    result = await provider.fetch(address="西湖")

    assert not result.ok
    assert result.error_detail == "AMAP_CONNECTION_ERROR"
    assert "do-not-leak" not in result.error_detail


def test_lodging_place_candidates_retains_inn_and_multitype_hotel_but_drops_pure_dining():
    from agent.maps.provider import _place_candidates

    hotel_main = {
        "id": "H1",
        "name": "金陵饭店",
        "cityname": "南京市",
        "type": "住宿服务;宾馆酒店;五星级宾馆|餐饮服务;餐饮相关场所;餐饮相关",
        "location": "118.782869,32.042406",
    }
    hotel_dining_annex = {
        "id": "H2",
        "name": "金陵饭店·梅苑",
        "cityname": "南京市",
        "type": "餐饮服务;中餐厅;中餐厅",
        "location": "118.782819,32.042534",
    }
    filtered = _place_candidates([hotel_main, hotel_dining_annex], "金陵饭店")
    assert [row["name"] for row in filtered] == ["金陵饭店"]

    inn_poi = {
        "id": "K1",
        "name": "悦榕客栈",
        "cityname": "丽江市",
        "type": "住宿服务;旅馆招待所;旅馆招待所",
        "location": "100.23,26.87",
    }
    lodge_poi = {
        "id": "L1",
        "name": "西湖青年旅馆",
        "cityname": "杭州市",
        "type": "住宿服务;旅馆招待所;青年旅舍",
        "location": "120.14,30.24",
    }
    assert _place_candidates([inn_poi], "悦榕客栈")[0]["id"] == "K1"
    assert _place_candidates([lodge_poi], "西湖青年旅馆")[0]["id"] == "L1"
    assert _place_candidates([inn_poi], "丽江古城") == []


def test_city_prefixed_hotel_disambiguates_from_lobby_and_paused_entries():
    from agent.maps.provider import _place_candidates

    main = {
        "id": "HP1",
        "name": "和平饭店",
        "cityname": "上海市",
        "type": "住宿服务;宾馆酒店;五星级宾馆|餐饮服务;餐饮相关场所;餐饮相关",
        "location": "121.489233,31.239098",
    }
    lobby = {
        "id": "HP2",
        "name": "和平饭店大堂",
        "cityname": "上海市",
        "type": "住宿服务;宾馆酒店;五星级宾馆",
        "location": "121.489261,31.238939",
    }
    assert [row["name"] for row in _place_candidates([main, lobby], "上海和平饭店")] == ["和平饭店"]

    paused = {
        "id": "M1",
        "name": "马迭尔宾馆(暂停营业)",
        "cityname": "哈尔滨市",
        "type": "住宿服务;宾馆酒店;四星级宾馆",
        "location": "126.619657,45.773159",
    }
    active = {
        "id": "M2",
        "name": "哈尔滨马迭尔宾馆别院",
        "cityname": "哈尔滨市",
        "type": "住宿服务;宾馆酒店;四星级宾馆",
        "location": "126.620000,45.773200",
    }
    assert [row["id"] for row in _place_candidates([paused, active], "哈尔滨马迭尔宾馆")] == ["M2"]


def test_geocode_evidence_accepts_city_prefixed_hotel_and_rejects_mismatch():
    import json

    from agent.maps.places import geocode_evidence

    def _run(address: str, city: str, poi_name: str):
        msgs = [
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "g1",
                    "type": "function",
                    "function": {
                        "name": "data__amap_geocode",
                        "arguments": json.dumps({"address": address, "city": city}, ensure_ascii=False),
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "g1",
                "content": json.dumps({
                    "ok": True,
                    "tool": "data__amap_geocode",
                    "data": [{
                        "id": "B00154DRA8",
                        "name": poi_name,
                        "formatted_address": f"{city}市黄浦区南京东路20号{poi_name}",
                        "location": "121.489233,31.239098",
                        "level": "兴趣点",
                        "type": "住宿服务;宾馆酒店;五星级宾馆",
                    }],
                    "meta": {"provider_id": "amap_web"},
                }, ensure_ascii=False),
            },
        ]
        return geocode_evidence(msgs)

    accepted = _run("上海和平饭店", "上海", "和平饭店")
    assert len(accepted) == 1 and accepted[0]["name"] == "和平饭店"
    assert _run("上海和平饭店", "北京", "和平饭店") == []
    assert _run("上海和平饭店", "上海", "和平饭店大堂") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("city_kw", [{}, {"city": ""}, {"city": "   "}])
async def test_amap_transit_requires_non_empty_city_and_schema_documents_it(city_kw):
    from agent.integrations.setup import _amap_specs

    route_spec = next(spec for spec in _amap_specs() if spec.external_name == "data__amap_route")
    assert "transit" in route_spec.parameters["properties"]["city"]["description"]

    provider = AMapProvider("route", "test-key", NoopLimiter())
    result = await provider.fetch(
        origin="120.1,30.2",
        destination="120.2,30.3",
        mode="transit",
        **city_kw,
    )
    assert not result.ok
    assert result.error_code == "BAD_ARGUMENTS"
    assert result.error_detail == "AMAP_TRANSIT_CITY_REQUIRED"
    assert FakeClient.requests == []


@pytest.mark.asyncio
async def test_nearby_pois_skips_amap_for_hk_mo_tw_wgs84_and_validates_outbound_urls(monkeypatch):
    from unittest.mock import AsyncMock

    from agent.maps import provider as map_provider

    osm_payload = {
        "elements": [{
            "id": 101,
            "lat": 22.3195,
            "lon": 114.1698,
            "tags": {"name": "港式茶餐厅", "amenity": "restaurant"},
        }]
    }
    posted_urls = []

    class NearbyClient(FakeClient):
        async def post(self, url, *, data, headers):
            posted_urls.append(url)
            return FakeResponse(osm_payload)

    monkeypatch.setattr(httpx, "AsyncClient", NearbyClient)
    for dest, lat, lng in (
        ("香港", 22.3193, 114.1694),
        ("澳门", 22.1987, 113.5439),
        ("台北", 25.0330, 121.5654),
        ("高雄", 22.6273, 120.3014),
    ):
        res = await map_provider.search_nearby_pois(
            lat, lng, destination=dest, api_key="test-amap-key", coordinate_system="WGS84",
        )
        assert res["ok"] is True
        assert res["source"] == "osm"
    assert FakeClient.requests == []
    assert len(posted_urls) == 4

    monkeypatch.setattr(map_provider, "_BASE_URL", "http://127.0.0.1:8080")
    amap = AMapProvider("geo", "test-key", NoopLimiter())
    blocked = await amap.fetch(address="西湖", city="杭州")
    assert not blocked.ok
    assert blocked.error_detail == "AMAP_REQUEST_FAILED"

    monkeypatch.setattr(map_provider, "_BASE_URL", "https://restapi.amap.com")
    monkeypatch.setattr(map_provider, "_resolve_host", lambda _host: ["10.0.0.1"])
    dns_blocked = await amap.fetch(address="西湖", city="杭州")
    assert not dns_blocked.ok
    assert dns_blocked.error_detail == "AMAP_REQUEST_FAILED"
    _ = AsyncMock


@pytest.mark.asyncio
async def test_amap_poi_search_filters_noise_and_maps_categories():
    FakeClient.response = {
        "status": "1",
        "pois": [
            {"id": "1", "name": "成都大熊猫繁育研究基地", "address": "熊猫大道1375号", "location": "104.14,30.73", "type": "风景名胜;动物园", "adname": "成华区", "biz_ext": {"rating": "4.9"}},
            {"id": "2", "name": "熊猫基地南门(公交站)", "address": "门口", "location": "104.14,30.72", "type": "交通设施服务;公交车站", "adname": "成华区"},
            {"id": "3", "name": "熊猫基地停车场", "address": "东侧", "location": "104.15,30.73", "type": "交通设施服务;停车场", "adname": "成华区"},
        ],
    }
    poi = AMapProvider("poi", "test-key", NoopLimiter())
    ok = await poi.fetch(keywords="热门景点", city="成都", category="景点", limit=5)
    assert ok.ok
    assert len(ok.data) == 1
    assert ok.data[0]["name"] == "成都大熊猫繁育研究基地"
    assert ok.data[0]["rating"] == "4.9"
    url, params = FakeClient.requests[-1]
    assert url.endswith("/v3/place/text")
    assert params["types"] == "110000|140000"

    bad = await poi.fetch(keywords="", city="成都")
    assert not bad.ok
    assert bad.error_code == "BAD_ARGUMENTS"

    from agent.integrations.setup import _amap_specs

    assert any(spec.external_name == "data__amap_poi_search" and spec.capability == "poi" for spec in _amap_specs())
