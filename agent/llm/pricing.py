"""Model token pricing loader and CNY cost estimation helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from agent.paths import resource_root

DEFAULT_PRICE_FILE = resource_root() / "config" / "models.yaml"


def load_model_prices(price_file: str | Path | None = None) -> dict[str, dict[str, float]]:
    """Load per-1M-token CNY rates from ``config/models.yaml`` safely."""
    path = Path(price_file) if price_file is not None else DEFAULT_PRICE_FILE
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeError, yaml.YAMLError):
        return {}
    raw_models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(raw_models, dict):
        return {}
    prices: dict[str, dict[str, float]] = {}
    for key, value in raw_models.items():
        if isinstance(key, str) and isinstance(value, dict):
            parsed: dict[str, float] = {}
            for rate_key in ("input", "output", "cached_input"):
                raw_rate = value.get(rate_key)
                if (
                    isinstance(raw_rate, (int, float))
                    and not isinstance(raw_rate, bool)
                    and math.isfinite(raw_rate)
                    and raw_rate >= 0
                ):
                    parsed[rate_key] = float(raw_rate)
            if "input" in parsed and "output" in parsed:
                prices[key] = parsed
    return prices


def resolve_model_price(
    model: str, prices: dict[str, dict[str, float]]
) -> dict[str, float]:
    """Find pricing by model name, keeping unlisted models unpriced."""
    cleaned = str(model or "").strip()
    if cleaned and cleaned in prices:
        return prices[cleaned]
    lowered = cleaned.casefold()
    if lowered:
        for key, value in prices.items():
            if key.casefold() == lowered:
                return value
    return {}


def is_free_or_local_model(
    model: str, prices: dict[str, dict[str, float]]
) -> bool:
    """Return True when resolved input and output prices are both zero."""
    price = resolve_model_price(model, prices)
    return price.get("input") == price.get("output") == price.get("cached_input", 0.0) == 0.0


def estimate_usage_cost_cny(
    usage: dict[str, Any],
    model: str,
    prices: dict[str, dict[str, float]] | None = None,
) -> float | None:
    """Estimate CNY cost using the same cached/input/output formula as OpenAICompatProvider."""
    table = prices if prices is not None else load_model_prices()
    price = resolve_model_price(model, table)
    if "input" not in price or "output" not in price:
        return None
    try:
        prompt_tokens = max(0, int(usage.get("prompt_tokens") or 0))
    except (TypeError, ValueError):
        prompt_tokens = 0
    try:
        completion_tokens = max(0, int(usage.get("completion_tokens") or 0))
    except (TypeError, ValueError):
        completion_tokens = 0
    try:
        raw_cached = max(0, int(usage.get("cached_tokens") or 0))
    except (TypeError, ValueError):
        raw_cached = 0
    cached_tokens = min(prompt_tokens, raw_cached)
    fresh_input = max(0, prompt_tokens - cached_tokens)
    input_rate = price["input"]
    cached_rate = float(price.get("cached_input", input_rate))
    output_rate = price["output"]
    return round(
        fresh_input / 1_000_000 * input_rate
        + cached_tokens / 1_000_000 * cached_rate
        + completion_tokens / 1_000_000 * output_rate,
        6,
    )
