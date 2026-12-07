"""Compare displayed currency formulas and classify/round budget lines safely."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from agent.schemas import BudgetLine

BUDGET_LINE_CATEGORIES = frozenset({
    "lodging",
    "rail",
    "flight",
    "local_transit",
    "ticket",
    "meal",
    "reserve",
    "other",
})

_RESERVE_RE = re.compile(r"备用|机动|预留")
_FLIGHT_RE = re.compile(r"机票|航班|飞机|航空")
_LOCAL_TRANSIT_RE = re.compile(
    r"接驳|大巴|打车|出租车|网约车|公交|地铁|轮渡|摆渡|接送|包车|租车|自驾|"
    r"市内交通|机场巴士|机场快线|磁悬浮"
)
_LODGING_RE = re.compile(r"住宿|酒店|客栈|民宿|宾馆|房型|青旅|旅馆")
_TICKET_RE = re.compile(r"门票|景区|景点|游船票|演出票|入园|索道|缆车")
_MEAL_RE = re.compile(r"餐饮|早餐|午餐|晚餐|美食|小吃|正餐|餐费|用餐")
_RAIL_RE = re.compile(
    r"高铁|铁路|火车|动车|城际|车票|一等座|二等座|商务座|特等座|硬座|硬卧|软卧|无座"
)
_DIRECTION_RE = re.compile(r"往返|去程|返程|单程|双程")
_RAIL_BASIS_RE = re.compile(r"列车|车次|12306")


def formula_matches(unit_price: float, quantity: float, amount: float) -> bool:
    try:
        price, count, total = (Decimal(str(value)) for value in (unit_price, quantity, amount))
        return all(value.is_finite() for value in (price, count, total)) and abs(price * count - total) <= Decimal("0.01")
    except (InvalidOperation, ValueError):
        return False


def _to_decimal(value: float | Decimal) -> Decimal:
    if isinstance(value, bool):
        raise TypeError("boolean cannot be converted to currency Decimal")
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    if not dec.is_finite():
        raise ValueError("currency value must be finite")
    return dec


def quantize_cny(value: float | Decimal) -> Decimal:
    """Quantize a finite currency amount to 2 decimal places using ROUND_HALF_UP."""
    return _to_decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def round_cny(value: float | Decimal) -> float:
    """Round a finite currency amount to 2 decimal places using ROUND_HALF_UP."""
    return float(quantize_cny(value))


def split_cny(total: float | Decimal, divisor: float | Decimal) -> float:
    """Divide a currency total by a positive divisor using Decimal ROUND_HALF_UP."""
    total_dec = _to_decimal(total)
    divisor_dec = _to_decimal(divisor)
    if divisor_dec <= 0:
        raise ValueError("divisor must be positive")
    return float((total_dec / divisor_dec).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def sum_cny(values: Iterable[float | Decimal | None]) -> float:
    """Sum non-None finite currency values using Decimal ROUND_HALF_UP."""
    acc = Decimal("0.00")
    for value in values:
        if value is None:
            continue
        acc += _to_decimal(value)
    return float(acc.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def classify_budget_line(line: dict[str, Any] | BudgetLine) -> str:
    """Deterministically classify a budget line, prioritizing explicit category and reserve."""
    if isinstance(line, Mapping):
        category = line.get("category")
        item = str(line.get("item") or "")
        applies_to = str(line.get("applies_to") or "")
        basis = str(line.get("basis") or "")
        unit = str(line.get("unit") or "")
        product_id = str(line.get("product_id") or "")
    else:
        category = getattr(line, "category", None)
        item = str(getattr(line, "item", "") or "")
        applies_to = str(getattr(line, "applies_to", "") or "")
        basis = str(getattr(line, "basis", "") or "")
        unit = str(getattr(line, "unit", "") or "")
        product_id = str(getattr(line, "product_id", "") or "")

    if isinstance(category, str) and category in BUDGET_LINE_CATEGORIES:
        return category

    text = f"{item} {applies_to}".strip()
    if _RESERVE_RE.search(text):
        return "reserve"
    if _FLIGHT_RE.search(text):
        return "flight"
    if _LOCAL_TRANSIT_RE.search(text):
        return "local_transit"
    if (
        unit.strip() in {"间夜", "room_night", "night"}
        or applies_to.strip() == "住宿"
        or "flyai:" in product_id
        or _LODGING_RE.search(text)
    ):
        return "lodging"
    if _TICKET_RE.search(text):
        return "ticket"
    if _MEAL_RE.search(text):
        return "meal"
    if _RAIL_RE.search(text) or (_DIRECTION_RE.search(text) and _RAIL_BASIS_RE.search(basis)):
        return "rail"
    return "other"
