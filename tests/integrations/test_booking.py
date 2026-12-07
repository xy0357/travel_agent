"""Related domain regressions with shared imports and explicit fixtures."""

import json
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import httpx
import pytest
import respx
from pydantic import ValidationError

from agent.config import settings
from agent.integrations.flights import FlightSearch, search_flights
from agent.integrations.hotels import destination_anchor, search_hotels, select_hotel
from agent.integrations.providers import (
    MemoryProviderCache,
    ProviderMeta,
    ProviderResult,
    ProviderRouter,
    RoutedToolProvider,
)
from agent.integrations.quotes import (
    TravelQuoteProvider,
    normalize_quote,
    quote_tool_specs,
    quote_total_cny,
)
from agent.integrations.registry import UnifiedRegistry
from agent.operations.flags import FeatureFlags, Flag, MemoryFlagStore
from agent.schemas import Itinerary
from agent.tools_local.control import ITINERARY_SCHEMA


def query():
    return FlightSearch(origin="SZX", destination="SHA", travel_date=(datetime.now(UTC)+timedelta(days=4)).date(), travelers=2)


@pytest.mark.asyncio
async def test_unconfigured_flights_never_send_requests_or_invent_prices(monkeypatch):
    monkeypatch.setattr(settings, "amadeus_api_key", "")
    with respx.mock(assert_all_called=False) as network:
        state = await search_flights(query())
    assert not network.calls
    assert state["status"] == "not_configured" and state["quotes"] == state["offers"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("environment", ["test", "production"])
async def test_flights_preserve_group_total_and_keep_test_prices_out_of_quotes(monkeypatch, environment):
    client_options = []
    client_type = httpx.AsyncClient

    def direct_client(**kwargs):
        client_options.append(kwargs)
        return client_type(**kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", direct_client)
    monkeypatch.setattr(settings, "amadeus_api_key", "fixture-key")
    monkeypatch.setattr(settings, "amadeus_api_secret", "fixture-secret")
    monkeypatch.setattr(settings, "amadeus_environment", environment)
    request = query()
    base = "https://api.amadeus.com" if environment == "production" else "https://test.api.amadeus.com"
    row = {"id": "offer", "price": {"total": "1260.00", "currency": "CNY"},
           "travelerPricings": [{"travelerType": "ADULT"}] * 2,
           "itineraries": [{"segments": [{"departure": {"iataCode": "SZX", "at": f"{request.travel_date}T09:00:00"}, "arrival": {"iataCode": "SHA"}}]}]}
    with respx.mock() as network:
        auth = network.post(base + "/v1/security/oauth2/token").mock(return_value=httpx.Response(200, json={"access_token": "fixture-token"}))
        offers = network.get(base + "/v2/shopping/flight-offers").mock(return_value=httpx.Response(200, json={"data": [row]}))
        state = await search_flights(request)
    assert b"grant_type=client_credentials" in auth.calls[0].request.content
    assert client_options[0].get("trust_env") is False
    assert offers.calls[0].request.headers["Authorization"] == "Bearer fixture-token"
    assert offers.calls[0].request.url.params["adults"] == "2"
    assert state["offers"][0]["quote"]["amount"] == 1260
    assert state["offers"][0]["quote"]["quantity"] == 1
    assert "fixture-secret" not in str(state) and "fixture-token" not in str(state)
    assert bool(state["quotes"]) is (environment == "production")


def test_flight_request_requires_real_codes_dates_and_known_adults():
    with pytest.raises(ValueError):
        FlightSearch(origin="深圳", destination="上海", travel_date="2000-01-01", travelers=2)


NOW = datetime(2026, 10, 14, 3, 0, tzinfo=UTC)


class FixtureProvider:
    def __init__(self, payload, *, capability="hotel_quote", attribution="Fixture source"):
        self.meta = ProviderMeta("fixture", capability, "T2", 60, 10, 10)
        self.payload = payload
        self.attribution = attribution

    async def health(self):
        return True

    async def fetch(self, **_kwargs):
        return ProviderResult(
            True,
            data=self.payload,
            provider_id=self.meta.id,
            fetched_at=NOW,
            attribution=self.attribution,
        )


def record(**changes):
    return {
        "category": "hotel",
        "status": "range",
        "currency": "CNY",
        "minimum": 300,
        "maximum": 500,
        "unit": "room_night",
        "quantity": 3,
        "travel_date": "2026-11-01",
        "tax_included": None,
        "source_url": "https://example.test/hotel?token=hidden#price",  # public-scan: synthetic-fixture
        **changes,
    }


def test_normalize_keeps_range_dates_and_strips_signed_url_query():
    quote = normalize_quote(record(), provider_id="vendor", fetched_at=NOW)

    assert quote.status == "range"
    assert quote.minimum == 300 and quote.maximum == 500 and quote.amount is None
    assert quote.quantity == 3 and quote.unit == "room_night"
    assert quote.travel_date == "2026-11-01"
    assert quote.source_url == "https://example.test/hotel"
    assert quote.tax_included is None
    assert quote_total_cny(quote) == (900.0, 1500.0)


def test_exact_quote_total_is_per_explicit_quantity_and_never_treats_unknown_as_zero():
    exact = normalize_quote(
        record(status="exact", amount=770, minimum=None, maximum=None, quantity=2,
               source_url="https://example.test/flight"),
        provider_id="vendor", fetched_at=NOW,
    )
    unknown = normalize_quote(
        {"category": "flight", "status": "unknown", "currency": "CNY"},
        provider_id="unavailable", fetched_at=NOW,
    )

    assert quote_total_cny(exact) == 1540
    assert quote_total_cny(unknown) is None
    assert unknown.amount is None and unknown.minimum is None and unknown.maximum is None


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "range", "minimum": 700, "maximum": 300, "amount": None},
        {"status": "exact", "amount": 300, "minimum": None, "maximum": None,
         "source_url": None, "evidence_id": None},
        {"status": "unknown", "amount": 0, "minimum": None, "maximum": None},
        {"status": "exact", "amount": -1, "minimum": None, "maximum": None},
    ],
)
def test_invalid_quote_shapes_are_rejected(changes):
    with pytest.raises(ValidationError):
        normalize_quote(record(**changes), provider_id="vendor", fetched_at=NOW)


@pytest.mark.parametrize(
    ("category", "unit"),
    [("hotel", "person"), ("flight", "room_night"), ("attraction", "trip")],
)
def test_priced_quote_rejects_unit_incompatible_with_category(category, unit):
    with pytest.raises(ValidationError, match="compatible"):
        normalize_quote(
            record(category=category, unit=unit),
            provider_id="vendor",
            fetched_at=NOW,
        )


def test_naive_timestamp_and_non_http_source_are_rejected():
    with pytest.raises(ValueError, match="timezone"):
        normalize_quote(record(), provider_id="vendor", fetched_at="2026-10-14T03:00:00")
    with pytest.raises(ValueError, match="HTTP"):
        normalize_quote(record(source_url="javascript:alert(1)"), provider_id="vendor", fetched_at=NOW)


def test_currency_without_conversion_never_enters_cny_subtotal():
    quote = normalize_quote(
        record(currency="USD", minimum=100, maximum=200, source_url="https://example.test/hotel"),
        provider_id="vendor", fetched_at=NOW,
    )

    assert quote_total_cny(quote) is None


def test_stale_quote_is_not_counted_as_current_cny_total():
    quote = normalize_quote(
        record(status="exact", amount=400, minimum=None, maximum=None,
               source_url="https://example.test/hotel"),
        provider_id="vendor", fetched_at=NOW, stale=True,
    )

    assert quote_total_cny(quote) is None


@pytest.mark.asyncio
async def test_provider_adapter_returns_canonical_quote_envelope():
    provider = TravelQuoteProvider(FixtureProvider({"quotes": [record()]}))

    result = await provider.fetch(travel_date="2026-11-01")

    assert result.ok and result.provider_id == "fixture"
    assert result.data["quotes"][0]["status"] == "range"
    assert result.data["quotes"][0]["source_url"] == "https://example.test/hotel"


@pytest.mark.asyncio
async def test_provider_adapter_rejects_quote_from_a_different_requested_date():
    provider = TravelQuoteProvider(FixtureProvider({"quotes": [record()]}))

    result = await provider.fetch(travel_date="2026-11-02")

    assert not result.ok
    assert result.error_code == "QUOTE_SCOPE_MISMATCH"
    assert result.data is None


@pytest.mark.asyncio
async def test_provider_adapter_checks_both_dates_for_a_stay_quote():
    provider = TravelQuoteProvider(
        FixtureProvider({"quotes": [record(return_date="2026-11-03")]})
    )

    result = await provider.fetch(
        travel_date="2026-11-01", return_date="2026-11-04"
    )

    assert not result.ok
    assert result.error_code == "QUOTE_SCOPE_MISMATCH"


@pytest.mark.asyncio
async def test_explicit_quote_provider_is_registered_as_read_only_data_tool():
    adapter = TravelQuoteProvider(
        FixtureProvider({"quotes": [record(return_date="2026-11-04")]})
    )
    router = ProviderRouter({"hotel_quote": [adapter]}, MemoryProviderCache())
    flags = FeatureFlags(MemoryFlagStore())
    await flags.set(Flag("provider_routing", enabled=True, rollout_pct=100))
    tools = RoutedToolProvider(router, quote_tool_specs(), flags, "test-tenant")
    registry = UnifiedRegistry([tools])

    raw = await registry.execute(
        "data__hotel_quotes",
        {
            "travel_date": "2026-11-01",
            "return_date": "2026-11-04",
            "destination": "杭州",
            "travelers": 2,
        },
    )

    assert '"ok": true' in raw
    assert '"status": "range"' in raw
    assert "data__hotel_quotes" in registry.names


@pytest.mark.asyncio
async def test_provider_adapter_fails_closed_on_untyped_payload():
    provider = TravelQuoteProvider(FixtureProvider({"amount": 400}))

    result = await provider.fetch()

    assert not result.ok and result.error_code == "INVALID_QUOTE_PAYLOAD"
    assert result.data is None


def test_quote_specs_are_read_only_and_not_added_to_model_authored_itinerary_schema():
    specs = quote_tool_specs()

    assert {spec.external_name for spec in specs} == {
        "data__flight_quotes", "data__hotel_quotes", "data__attraction_quotes",
    }
    assert all(spec.side_effect == "read" for spec in specs)
    assert "travel_quotes" not in ITINERARY_SCHEMA["properties"]


def test_itinerary_serializes_system_quote_records_and_old_records_default_empty():
    quote = normalize_quote(record(), provider_id="vendor", fetched_at=NOW)
    itinerary = Itinerary.model_validate(
        {
            "answer": "ok",
            "request_summary": {"destination": "杭州"},
            "travel_quotes": [quote.model_dump(mode="json")],
        }
    )

    assert itinerary.model_dump(mode="json")["travel_quotes"][0]["maximum"] == 500
    legacy = Itinerary.model_validate({"answer": "old", "request_summary": {"destination": "杭州"}})
    assert legacy.travel_quotes == []


@pytest.fixture
def hotel_trip(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(start_date="2026-10-22", end_date="2026-10-24", travelers=2)
    raw["map_places"] = [{"id": "west", "name": "西湖", "geo": {"lng": 120.15, "lat": 30.25}, "coordinate_system": "GCJ-02", "source": {"kind": "tool"}}]
    raw["budget_estimate"] = {"total_cny": 1100, "breakdown": [{"item": "铁路", "amount_cny": 800}, {"item": "住宿", "amount_cny": 300}]}
    return raw


def hotel_executor(
    *, wrong_id=False, occupancy=2, currency="CNY", far=False,
    check_in="2026-10-22", check_out="2026-10-24",
):
    calls = []

    async def execute(name, args):
        calls.append((name, args))
        if name.endswith("searchHotels"):
            return {"ok": True, "data": {"success": True, "hotelInformationList": [{"hotelId": 123, "name": "湖畔测试酒店", "address": "杭州", "longitude": 121 if far else 120.15, "latitude": 30.25, "price": {"hasPrice": True, "currency": currency, "lowestPrice": 100}}]}}
        return {"ok": True, "evidence_id": "hotel-evidence", "data": {"success": True, "hotelId": 999 if wrong_id else 123, "checkIn": check_in, "checkOut": check_out, "roomRatePlans": [{"roomName": "双床房", "averagePrice": 100, "currency": "CNY", "mealTypeStr": "无早", "cancelPolicy": "不可取消", "roomInfo": {"maxOccupancy": occupancy}}]}}

    return execute, calls


@pytest.mark.asyncio
async def test_hotel_requires_room_allocation_and_never_guesses(hotel_trip):
    execute, calls = hotel_executor()
    result = await search_hotels(hotel_trip, execute)
    assert result["hotel_search"]["status"] == "needs_input"
    assert not calls and "hotel_search" not in hotel_trip


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{"wrong_id": True}, {"occupancy": 1}, {"currency": "USD"}, {"far": True}])
async def test_rejects_wrong_location_currency_identity_and_capacity(hotel_trip, options):
    execute, _ = hotel_executor(**options)
    result = await search_hotels(hotel_trip, execute, rooms=1)
    assert not result["hotel_search"]["offers"]


@pytest.mark.asyncio
async def test_hotel_total_is_rooms_times_nights_not_travelers_and_selection_is_idempotent(hotel_trip):
    execute, calls = hotel_executor()
    researched = await search_hotels(hotel_trip, execute, query="2人一间房")
    assert researched["hotel_search"]["offers"][0]["total_reference"] == 200
    assert calls[1][1]["occupancyParam"] == {"adultCount": 2, "childCount": 0, "childAgeDetails": [], "roomCount": 1}
    selected = select_hotel(researched, "123")
    assert selected["budget_estimate"]["total_cny"] == 1000
    assert select_hotel(selected, "123")["budget_estimate"] == selected["budget_estimate"]
    assert selected["travel_quotes"][0]["evidence_id"] == "hotel-evidence"
    assert "selected_id" not in researched["hotel_search"]


@pytest.mark.asyncio
@pytest.mark.parametrize("lodging_item", ["住宿（未核验酒店）", "精选双床房"])
async def test_hotel_selection_replaces_lodging_but_preserves_transfer(hotel_trip, lodging_item):
    execute, _ = hotel_executor()
    budget = hotel_trip["budget_estimate"]
    budget["breakdown"][1]["item"] = lodging_item
    if lodging_item == "精选双床房":
        budget["breakdown"][1]["applies_to"] = "住宿"
    budget["breakdown"].append({"item": "机场到酒店打车", "amount_cny": 60})
    budget["total_cny"] += 60
    researched = await search_hotels(hotel_trip, execute, rooms=1)

    selected = select_hotel(researched, "123")
    selected_lines = selected["budget_estimate"]["breakdown"]
    assert next(line["amount_cny"] for line in selected_lines if line["item"] == "机场到酒店打车") == 60
    assert selected["budget_estimate"]["total_cny"] == 1060
    assert all(line["item"] != lodging_item for line in selected_lines)


@pytest.mark.asyncio
@pytest.mark.parametrize("item", ["住宿与早餐", "酒店＋交通", "机票和酒店"])
async def test_hotel_selection_requires_splitting_combined_lodging_amount(hotel_trip, item):
    execute, _ = hotel_executor()
    hotel_trip["budget_estimate"]["breakdown"][1]["item"] = item
    researched = await search_hotels(hotel_trip, execute, rooms=1)
    with pytest.raises(ValueError, match="混合分项"):
        select_hotel(researched, "123")


@pytest.mark.asyncio
async def test_two_days_one_night_hotel_cost_uses_one_room_night(hotel_trip):
    hotel_trip["request_summary"].update(end_date="2026-10-23", room_count=1)
    execute, calls = hotel_executor(check_out="2026-10-23")

    researched = await search_hotels(hotel_trip, execute, query="2人1间房")
    offer = researched["hotel_search"]["offers"][0]
    selected = select_hotel(researched, "123")
    quote = selected["travel_quotes"][0]

    assert researched["hotel_search"]["nights"] == 1
    assert offer["total_reference"] == 100
    assert calls[0][1]["checkInParam"]["stayNights"] == 1
    assert quote["unit"] == "room_night" and quote["quantity"] == 1
    assert quote["amount"] * quote["quantity"] == 100
    assert selected["budget_estimate"]["total_cny"] == 900
    assert next(line["amount_cny"] for line in selected["budget_estimate"]["breakdown"] if "住宿" in line["item"]) == 100


@pytest.mark.asyncio
async def test_same_day_round_trip_does_not_add_hotel_cost(hotel_trip):
    hotel_trip["request_summary"].update(end_date="2026-10-22", room_count=1)
    hotel_trip["budget_estimate"] = {
        "total_cny": 800,
        "breakdown": [{"item": "铁路", "amount_cny": 800}],
    }
    original_budget = deepcopy(hotel_trip["budget_estimate"])
    execute, calls = hotel_executor(check_out="2026-10-22")

    result = await search_hotels(hotel_trip, execute, rooms=1)

    assert not calls
    assert result["hotel_search"]["status"] == "needs_input"
    assert any("一日游不自动安排住宿" in note for note in result["hotel_search"]["notes"])
    assert result["budget_estimate"] == original_budget
    assert not any("住宿" in line["item"] for line in result["budget_estimate"]["breakdown"])


@pytest.mark.asyncio
async def test_multi_room_hotel_cost_uses_rooms_times_nights(hotel_trip):
    hotel_trip["request_summary"].update(
        end_date="2026-10-24", travelers=4, room_count=2,
    )
    execute, calls = hotel_executor()

    researched = await search_hotels(hotel_trip, execute, rooms=2)
    offer = researched["hotel_search"]["offers"][0]
    selected = select_hotel(researched, "123")
    quote = selected["travel_quotes"][0]

    assert researched["hotel_search"]["nights"] == 2
    assert researched["hotel_search"]["adults_per_room"] == 2
    assert researched["request_summary"]["room_count"] == 2
    assert calls[1][1]["occupancyParam"]["adultCount"] == 2
    assert calls[1][1]["occupancyParam"]["roomCount"] == 2
    assert offer["total_reference"] == 400
    assert quote["unit"] == "room_night" and quote["quantity"] == 4
    assert quote["amount"] * quote["quantity"] == 400
    assert selected["budget_estimate"]["total_cny"] == 1200


@pytest.mark.asyncio
async def test_expired_quote_and_unallocated_old_budget_cannot_be_selected(hotel_trip):
    execute, _ = hotel_executor()
    result = await search_hotels(hotel_trip, execute, rooms=1)
    result["hotel_search"]["fetched_at"] = (datetime.now(UTC)-timedelta(hours=1)).isoformat()
    with pytest.raises(ValueError):
        select_hotel(result, "123")
    result["hotel_search"]["fetched_at"] = datetime.now(UTC).isoformat()
    result["budget_estimate"]["total_cny"] = 9999
    with pytest.raises(ValueError):
        select_hotel(result, "123")


@pytest.mark.asyncio
async def test_hotel_failures_and_children_do_not_create_quotes(hotel_trip):
    execute, calls = hotel_executor()
    result = await search_hotels(hotel_trip, execute, rooms=1, query="携带儿童")
    assert not calls and result["hotel_search"]["status"] == "needs_input"

    async def unavailable(*_):
        return {"ok": False}

    result = await search_hotels(hotel_trip, unavailable, rooms=1)
    assert result["hotel_search"]["status"] == "unavailable"
    assert result["budget_estimate"] == hotel_trip["budget_estimate"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scenario", "exit_code", "status"),
    [("missing", 2, "not_configured"), ("no_offers", 1, "query_failed"), ("valid_offer", 0, "success")],
)
async def test_hotel_diagnostic_status_matches_result(tmp_path, capsys, monkeypatch, scenario, exit_code, status):
    from types import SimpleNamespace

    from agent.integrations.mcp import MCPGateway, MCPServerConfig
    from scripts.diagnostics import check_hotel_flow

    monkeypatch.chdir(tmp_path)
    configs = [] if scenario == "missing" else [MCPServerConfig(alias="rollinggo")]
    monkeypatch.setattr(check_hotel_flow, "load_server_configs", lambda: configs)
    monkeypatch.setattr(settings, "amap_api_key", "test-only")
    monkeypatch.setattr(check_hotel_flow, "MCPGateway", lambda _: MCPGateway([]))

    async def geocode(*_, **_kwargs):
        return SimpleNamespace(ok=True, data=[{"name": "天府广场", "location": "120.15,30.25"}])

    async def fixture_search(raw, _executor, *, rooms):
        lodging, _ = hotel_executor(
            far=scenario == "no_offers",
            check_in=raw["request_summary"]["start_date"],
            check_out=raw["request_summary"]["end_date"],
        )
        return await search_hotels(raw, lodging, rooms=rooms)

    monkeypatch.setattr(check_hotel_flow.AMapProvider, "fetch", geocode)
    monkeypatch.setattr(check_hotel_flow, "search_hotels", fixture_search)
    assert await check_hotel_flow.main() == exit_code
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == status
    assert report["ready"] is (scenario == "valid_offer")
    if scenario == "valid_offer":
        assert report["budget_total"] == 400


@pytest.mark.asyncio
async def test_malformed_supplier_rows_cannot_break_completed_itinerary(hotel_trip):
    async def malformed(*_):
        return {"ok": True, "data": {"success": True, "hotelInformationList": [None, "bad", {"price": []}, {"name": "缺价酒店"}]}}

    result = await search_hotels(hotel_trip, malformed, rooms=1)
    assert result["hotel_search"]["status"] == "unavailable"
    assert result["days"] == hotel_trip["days"]


def test_anchor_is_an_actual_destination_activity_instead_of_origin(hotel_trip):
    hotel_trip["days"][0]["items"][0]["kind"] = "activity"
    hotel_trip["map_places"].insert(0, {"id": "origin", "name": "深圳北站", "geo": {"lng": 114, "lat": 22}, "source": {"kind": "tool"}})
    assert destination_anchor(hotel_trip)["name"] == "西湖"
    hotel_trip["map_places"] = hotel_trip["map_places"][:1]
    assert destination_anchor(hotel_trip) is None


@pytest.mark.asyncio
async def test_research_marks_previous_hotel_quote_stale_until_selected(hotel_trip):
    execute, _ = hotel_executor()
    first = select_hotel(await search_hotels(hotel_trip, execute, rooms=1), "123")
    second = await search_hotels(first, execute, rooms=1)
    assert second["travel_quotes"][0]["stale"]
    assert not select_hotel(second, "123")["travel_quotes"][0]["stale"]


@pytest.mark.asyncio
async def test_hotel_supports_string_room_info_global_hemispheres_and_float_budget_epsilon(hotel_trip):
    # Western & Southern hemisphere coordinates (e.g. Sydney / NYC) work and string roomInfo is parsed.
    sydney_trip = deepcopy(hotel_trip)
    sydney_trip["request_summary"]["destination"] = "悉尼"
    sydney_trip["map_places"] = [{
        "id": "west",
        "name": "悉尼歌剧院",
        "geo": {"lng": 151.2153, "lat": -33.8568},
        "coordinate_system": "WGS84",
        "source": {"kind": "tool"},
    }]
    sydney_trip["days"][0]["items"][0].update(title="悉尼歌剧院", place_ids=["west"])
    sydney_trip["budget_estimate"] = {
        "total_cny": 40.1,
        "breakdown": [{"item": "门票", "amount_cny": 19.9}, {"item": "交通", "amount_cny": 20.2}],
    }

    async def execute(tool, args):
        if tool == "rollinggo__searchHotels":
            return {
                "ok": True,
                "data": json.dumps({
                    "success": True,
                    "hotelInformationList": [{
                        "hotelId": 456,
                        "name": "海港酒店",
                        "longitude": 151.2100,
                        "latitude": -33.8600,
                        "price": json.dumps({"hasPrice": True, "currency": "CNY", "lowestPrice": 500}),
                    }],
                }),
            }
        return {
            "ok": True,
            "evidence_id": "syd-hotel",
            "data": {
                "success": True,
                "hotelId": 456,
                "checkIn": args["dateParam"]["checkInDate"],
                "checkOut": args["dateParam"]["checkOutDate"],
                "roomRatePlans": [{
                    "roomName": "海景双床",
                    "averagePrice": 500,
                    "currency": "CNY",
                    "mealTypeStr": "含早",
                    "cancelPolicy": "可取消",
                    "roomInfo": json.dumps({"maxOccupancy": 2}),
                }],
            },
        }

    western_trip = deepcopy(sydney_trip)
    western_trip["request_summary"]["destination"] = "纽约"
    western_trip["map_places"][0].update(name="中央公园", geo={"lng": -73.9654, "lat": 40.7829})
    western_trip["days"][0]["items"][0]["title"] = "中央公园"

    async def nyc_execute(tool, args):
        if tool == "rollinggo__searchHotels":
            return {
                "ok": True,
                "data": {
                    "success": True,
                    "hotelInformationList": [{
                        "hotelId": 456,
                        "name": "中央公园酒店",
                        "longitude": -73.9680,
                        "latitude": 40.7810,
                        "price": {"hasPrice": True, "currency": "CNY", "lowestPrice": 500},
                    }],
                },
            }
        return await execute(tool, args)

    syd_res = await search_hotels(sydney_trip, execute, rooms=1)
    assert syd_res["hotel_search"]["status"] == "ready"
    assert syd_res["hotel_search"]["offers"][0]["id"] == "456"
    selected = select_hotel(syd_res, "456")
    assert selected["budget_estimate"]["total_cny"] == 1040.1

    nyc_res = await search_hotels(western_trip, nyc_execute, rooms=1)
    assert nyc_res["hotel_search"]["status"] == "ready"
    assert nyc_res["hotel_search"]["offers"][0]["id"] == "456"

    # Invalid (0, 0) anchor appends a clear diagnostic note.
    zero_trip = deepcopy(hotel_trip)
    zero_trip["map_places"][0]["geo"] = {"lng": 0, "lat": 0}
    zero_res = await search_hotels(zero_trip, execute, rooms=1)
    assert zero_res["hotel_search"]["status"] == "needs_input"
    assert any("坐标无效" in note for note in zero_res["hotel_search"]["notes"])
