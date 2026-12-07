"""Typed boundary for sourced flight, lodging and attraction quotations.

No vendor is selected here. Adapters for authorized production sources should
convert their responses to this canonical record before the agent can use them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, date, datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from agent.integrations.providers import DataProvider, ProviderResult
from agent.schemas import TravelQuote

HOTEL_PRICE_TTL_SECONDS = 30 * 60


def _timestamp(value: Any, *, field: str) -> str:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as error:
            raise ValueError(f"{field} must be an ISO-8601 timestamp") from error
    else:
        raise TypeError(f"{field} must be an ISO-8601 timestamp")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include a timezone")
    return parsed.astimezone(UTC).isoformat()


def _date(value: Any, *, field: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        value = value.date()
    if isinstance(value, date):
        return value.isoformat()
    if not isinstance(value, str):
        raise TypeError(f"{field} must be an ISO date")
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as error:
        raise ValueError(f"{field} must be an ISO date") from error


def _source_url(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise TypeError("source_url must be an HTTP(S) URL")
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
        raise ValueError("source_url must be a public HTTP(S) URL")
    host = parts.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    if parts.port:
        host = f"{host}:{parts.port}"
    # Signed query strings and fragments can contain credentials; never retain them.
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _attribution_url(value: Any) -> str | None:
    if not isinstance(value, str) or not value.startswith(("https://", "http://")):
        return None
    return _source_url(value)


def normalize_quote(
    raw: Mapping[str, Any],
    *,
    provider_id: str,
    fetched_at: datetime | str,
    attribution_url: str | None = None,
    evidence_id: str | None = None,
    stale: bool = False,
) -> TravelQuote:
    """Validate one canonical quote without inventing a midpoint or a price."""

    if not isinstance(raw, Mapping):
        raise TypeError("quote record must be an object")
    data = dict(raw)
    source_url = _source_url(data.get("source_url")) if data.get("source_url") else _attribution_url(attribution_url)
    record_evidence_id = data.get("evidence_id") or evidence_id
    if data.get("stale") is not None and type(data["stale"]) is not bool:
        raise TypeError("stale must be a boolean")
    tax_included = data.get("tax_included")
    if tax_included is not None and type(tax_included) is not bool:
        raise TypeError("tax_included must be a boolean or unknown")
    return TravelQuote.model_validate(
        {
            "category": data.get("category"),
            "status": data.get("status"),
            "currency": data.get("currency", "CNY"),
            "amount": data.get("amount"),
            "minimum": data.get("minimum"),
            "maximum": data.get("maximum"),
            "unit": data.get("unit"),
            "quantity": data.get("quantity"),
            "travel_date": _date(data.get("travel_date"), field="travel_date"),
            "return_date": _date(data.get("return_date"), field="return_date"),
            "fetched_at": _timestamp(fetched_at, field="fetched_at"),
            "valid_until": (
                _timestamp(data["valid_until"], field="valid_until")
                if data.get("valid_until") is not None
                else None
            ),
            "tax_included": tax_included,
            "provider_id": provider_id,
            "product_id": data.get("product_id"),
            "product_name": data.get("product_name"),
            "source_url": source_url,
            "evidence_id": record_evidence_id,
            "stale": stale or data.get("stale", False),
            "note": data.get("note"),
        }
    )


def quote_total_cny(quote: TravelQuote) -> float | tuple[float, float] | None:
    """Return a total only when currency and quantity make it unambiguous.

    Ranges remain ranges; no midpoint is substituted. Non-CNY values require a
    separately sourced conversion and therefore do not enter the CNY subtotal.
    """

    if quote.stale or quote.currency != "CNY" or quote.quantity is None:
        return None
    if quote.status == "exact" and quote.amount is not None:
        return round(quote.amount * quote.quantity, 2)
    if quote.status == "range" and quote.minimum is not None and quote.maximum is not None:
        return round(quote.minimum * quote.quantity, 2), round(quote.maximum * quote.quantity, 2)
    return None


class QuoteScopeError(ValueError):
    """A validly shaped quote belongs to a different requested travel scope."""


class TravelQuoteProvider:
    """Adapt an explicitly supplied provider to the canonical quote envelope.

    Upstream records must use the field names accepted by :func:`normalize_quote`.
    This class deliberately contains no endpoint, key, or vendor assumptions.
    """

    def __init__(self, provider: DataProvider):
        if provider.meta.capability not in {"flight_quote", "hotel_quote", "attraction_quote"}:
            raise ValueError("provider must declare a travel quote capability")
        self._provider = provider
        self.meta = provider.meta

    async def health(self) -> bool:
        return await self._provider.health()

    async def fetch(self, **kwargs: Any) -> ProviderResult:
        result = await self._provider.fetch(**kwargs)
        if not result.ok:
            return result
        raw_records: Any = result.data
        if isinstance(raw_records, Mapping):
            raw_records = raw_records.get("quotes")
        if not isinstance(raw_records, list):
            return ProviderResult(
                False,
                provider_id=self.meta.id,
                fetched_at=result.fetched_at,
                error_code="INVALID_QUOTE_PAYLOAD",
            )
        normalized: list[dict[str, Any]] = []
        fetched_at = result.fetched_at or datetime.now(UTC)
        stale = result.stale
        try:
            age_s = max(0.0, (datetime.now(UTC) - fetched_at).total_seconds())
            stale = stale or age_s > self.meta.freshness_ttl_s
            for record in raw_records:
                quote = normalize_quote(
                    record,
                    provider_id=self.meta.id,
                    fetched_at=fetched_at,
                    attribution_url=result.attribution,
                    evidence_id=result.extra.get("evidence_id"),
                    stale=stale,
                )
                expected_category = {
                    "flight_quote": "flight",
                    "hotel_quote": "hotel",
                    "attraction_quote": "attraction",
                }[self.meta.capability]
                if quote.category != expected_category:
                    raise ValueError("quote category does not match provider capability")
                if quote.status != "unknown":
                    requested_date = (
                        _date(kwargs["travel_date"], field="travel_date")
                        if kwargs.get("travel_date") is not None
                        else None
                    )
                    requested_return = (
                        _date(kwargs["return_date"], field="return_date")
                        if kwargs.get("return_date") is not None
                        else None
                    )
                    if requested_date and quote.travel_date != requested_date:
                        raise QuoteScopeError("quote travel date differs from request")
                    if requested_return and quote.return_date != requested_return:
                        raise QuoteScopeError("quote return date differs from request")
                    if (
                        self.meta.capability == "flight_quote"
                        and "return_date" in kwargs
                        and requested_return is None
                        and quote.return_date is not None
                    ):
                        raise QuoteScopeError("round-trip quote returned for one-way request")
                for price in (quote.amount, quote.minimum, quote.maximum, quote.quantity):
                    if price is not None and not math.isfinite(price):
                        raise ValueError("quote numbers must be finite")
                if quote.status != "unknown" and quote.unit is None:
                    raise ValueError("priced quotes require a pricing unit")
                if quote.valid_until and datetime.fromisoformat(quote.valid_until) <= datetime.now(UTC):
                    quote.stale = True
                normalized.append(quote.model_dump(mode="json"))
        except QuoteScopeError:
            return ProviderResult(
                False,
                provider_id=self.meta.id,
                fetched_at=result.fetched_at,
                error_code="QUOTE_SCOPE_MISMATCH",
            )
        except (TypeError, ValueError):
            return ProviderResult(
                False,
                provider_id=self.meta.id,
                fetched_at=result.fetched_at,
                error_code="INVALID_QUOTE_PAYLOAD",
            )
        return ProviderResult(
            True,
            data={"quotes": normalized},
            provider_id=self.meta.id,
            fetched_at=fetched_at,
            stale=stale,
            degraded=result.degraded,
            attribution=(
                _attribution_url(result.attribution)
                or (result.attribution[:120] if result.attribution else "")
            ),
            extra=result.extra,
        )


def quote_tool_specs():
    """Create read-only specifications for explicitly injected quote providers.

    These specs are intentionally not registered by default because the project
    has no configured authorized production quote source yet.
    """

    from agent.schemas import ToolSpec

    result = []
    for external_name, real_name, capability, category, required in (
        ("data__flight_quotes", "flight_quotes", "flight_quote", "flight", ["travel_date", "origin", "destination", "travelers"]),
        ("data__hotel_quotes", "hotel_quotes", "hotel_quote", "hotel", ["travel_date", "return_date", "destination", "travelers"]),
        ("data__attraction_quotes", "attraction_quotes", "attraction_quote", "attraction", ["travel_date", "destination", "travelers"]),
    ):
        result.append(
            ToolSpec(
                external_name=external_name,
                kind="native",
                namespace="data",
                real_name=real_name,
                capability=capability,
                side_effect="read",
                description=f"查询带来源和时间戳的{category}报价；没有生产数据时必须返回未知，不能估造报价。",
                parameters={
                    "type": "object",
                    "properties": {
                        "travel_date": {"type": "string"},
                        "return_date": {"type": "string"},
                        "origin": {"type": "string"},
                        "destination": {"type": "string"},
                        "travelers": {"type": "integer"},
                    },
                    "required": required,
                    "additionalProperties": False,
                },
                timeout_s=10,
                max_result_chars=4_000,
            )
        )
    return result
