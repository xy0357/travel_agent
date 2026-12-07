"""Read-only Amadeus offers; sandbox prices never become production quotes."""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent.config import settings
from agent.integrations.providers import ProviderMeta, ProviderResult
from agent.integrations.quotes import normalize_quote
from agent.itinerary.time_slots import shanghai_tz

SOURCE = "https://developers.amadeus.com/self-service/category/flights/api-doc/flight-offers-search"


class FlightSearch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    origin: str = Field(pattern=r"^[A-Z]{3}$")
    destination: str = Field(pattern=r"^[A-Z]{3}$")
    travel_date: date
    return_date: date | None = None
    travelers: int = Field(ge=1, le=9, strict=True)

    @model_validator(mode="after")
    def dates_and_route(self):
        today = datetime.now(shanghai_tz()).date()
        if self.origin == self.destination or not today <= self.travel_date <= today + timedelta(days=365):
            raise ValueError("invalid route or departure date")
        if self.return_date and not self.travel_date <= self.return_date <= today + timedelta(days=365):
            raise ValueError("invalid return date")
        return self


def flight_configuration() -> dict[str, Any]:
    if not getattr(settings, "amadeus_enabled", True):
        return {
            "configured": False, "environment": settings.amadeus_environment,
            "status": "disabled",
            "message": "航班报价服务已由用户关闭。",
        }
    configured = bool(settings.amadeus_api_key and settings.amadeus_api_secret)
    return {
        "configured": configured, "environment": settings.amadeus_environment,
        "status": "configured" if configured else "not_configured",
        "message": "航班报价服务已配置；航线覆盖和实时可售价格以供应商返回为准。" if configured else "当前未配置航班报价服务，机票费用保留待确认。",
    }


def _matches_offer(row: dict, request: FlightSearch) -> bool:
    try:
        trips = row["itineraries"]
        if len(trips) != (2 if request.return_date else 1):
            return False
        expected = [(request.origin, request.destination, request.travel_date)]
        if request.return_date:
            expected.append((request.destination, request.origin, request.return_date))
        for trip, (origin, destination, day) in zip(trips, expected, strict=True):
            segments = trip["segments"]
            if not segments or segments[0]["departure"]["iataCode"] != origin or segments[-1]["arrival"]["iataCode"] != destination:
                return False
            if segments[0]["departure"]["at"][:10] != day.isoformat():
                return False
        travelers = row["travelerPricings"]
        return len(travelers) == request.travelers and all(p["travelerType"] == "ADULT" for p in travelers)
    except (KeyError, TypeError, IndexError):
        return False


async def search_flights(request: FlightSearch) -> dict[str, Any]:
    state = flight_configuration()
    state.update(offers=[], quotes=[], model_calls=0, fetched_at=datetime.now(UTC).isoformat())
    if not state["configured"]:
        return state
    base = "https://api.amadeus.com" if state["environment"] == "production" else "https://test.api.amadeus.com"
    try:
        async with httpx.AsyncClient(base_url=base, timeout=12, follow_redirects=False, trust_env=False) as client:
            token = await client.post("/v1/security/oauth2/token", data={
                "grant_type": "client_credentials", "client_id": settings.amadeus_api_key,
                "client_secret": settings.amadeus_api_secret,
            })
            token.raise_for_status()
            access_token = token.json()["access_token"]
            if not isinstance(access_token, str) or not access_token:
                raise ValueError("invalid authorization result")
            params = {"originLocationCode": request.origin, "destinationLocationCode": request.destination,
                      "departureDate": request.travel_date.isoformat(), "adults": request.travelers,
                      "currencyCode": "CNY", "max": 5}
            if request.return_date:
                params["returnDate"] = request.return_date.isoformat()
            response = await client.get("/v2/shopping/flight-offers", params=params, headers={"Authorization": f"Bearer {access_token}"})
            response.raise_for_status()
            rows = response.json()["data"]
            if not isinstance(rows, list):
                raise TypeError("invalid offers")
        for row in rows[:5]:
            if not isinstance(row, dict) or not _matches_offer(row, request):
                continue
            price = row.get("price") or {}
            if not isinstance(price, dict):
                continue
            raw_amount = price.get("grandTotal")
            if raw_amount is None:
                raw_amount = price.get("total")
            if raw_amount is None or isinstance(raw_amount, bool):
                continue
            try:
                amount = Decimal(str(raw_amount))
                if not amount.is_finite() or amount <= 0 or price.get("currency") != "CNY":
                    continue
                quote = normalize_quote({"category": "flight", "status": "exact", "currency": "CNY", "amount": float(amount),
                    "unit": "trip", "quantity": 1, "travel_date": request.travel_date.isoformat(),
                    "return_date": request.return_date.isoformat() if request.return_date else None,
                    "source_url": SOURCE, "tax_included": None,
                    "note": f"{request.travelers}位成人的本次查询总额；行李、改退、税费明细和最终出票价须重新确认。"},
                    provider_id="amadeus", fetched_at=state["fetched_at"])
            except (InvalidOperation, ValueError, TypeError):
                continue
            state["offers"].append({"id": str(row.get("id", "")), "quote": quote.model_dump(mode="json"),
                "travelers": request.travelers, "itineraries": row["itineraries"]})
        if state["environment"] == "test":
            state.update(status="test_data", message="当前连接测试环境；返回金额仅用于接口验证，不可作为真实机票报价或预算依据。")
        elif state["offers"]:
            state.update(status="ready", message="以下为本次查询的全体成人参考总价，出票前须重新定价；未自动计入预算。")
            state["quotes"] = [offer["quote"] for offer in state["offers"]]
        else:
            state.update(status="unavailable", message="供应商未返回符合机场、日期、人数和币种的报价；机票费用待确认。")
    except (httpx.HTTPError, ValueError, KeyError, TypeError, InvalidOperation):
        state.update(status="unavailable", message="航班报价查询暂不可用，请核对服务配置后重试。", offers=[], quotes=[])
    return state


class AmadeusFlightProvider:
    meta = ProviderMeta(id="amadeus", capability="flight_quote", tier="T2", freshness_ttl_s=600,
                        cache_ttl_s=0, quota_per_min=5, license_note="Authorized Amadeus account; source coverage applies.")

    def is_enabled(self) -> bool:
        return (
            bool(getattr(settings, "amadeus_enabled", True))
            and flight_configuration()["configured"]
            and settings.amadeus_environment == "production"
        )

    async def health(self) -> bool:
        return self.is_enabled()

    async def fetch(self, **kwargs) -> ProviderResult:
        if not self.is_enabled():
            return ProviderResult(
                False,
                provider_id="amadeus",
                attribution=SOURCE,
                error_code="AMADEUS_DISABLED",
                error_detail="AMADEUS_UNAVAILABLE_OR_TEST_ENV",
            )
        try:
            request = FlightSearch.model_validate({key: value for key, value in kwargs.items() if value is not None})
        except ValueError:
            return ProviderResult(False, error_code="FLIGHT_INPUT_REQUIRED", error_detail="需要实际IATA代码、日期和成人数。")
        state = await search_flights(request)
        return ProviderResult(state["status"] == "ready", data={"quotes": state["quotes"]}, provider_id="amadeus",
                              fetched_at=datetime.now(UTC), attribution=SOURCE,
                              error_code="" if state["status"] == "ready" else "FLIGHT_UNAVAILABLE")


async def flight_quotes(request):
    from starlette.responses import JSONResponse

    from agent.web.app import APIError, _json_body, _route_error

    if request.method == "GET":
        return JSONResponse(flight_configuration())
    try:
        query = FlightSearch.model_validate(await _json_body(request))
        return JSONResponse(await search_flights(query))
    except ValueError:
        return JSONResponse({"error": {"code": "BAD_FLIGHT_INPUT", "message": "请填写不同的3位大写IATA代码、有效日期和1–9位成人。"}}, status_code=400)
    except APIError as error:
        return _route_error(error)
