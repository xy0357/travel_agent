"""Money formula checks use the same cent boundary at every validation stage."""

import pytest

from agent.itinerary.budget_provenance import (
    _demote_conflicting_planning_formulas,
    _explain_budget_sources,
)
from agent.itinerary.money import formula_matches
from agent.itinerary.validation import check_itinerary
from tests.itinerary.test_budget_line_details import budget


@pytest.mark.parametrize("price,quantity,total,expected", [
    (33.33, 3, 100, True), (33.32, 3, 100, False), (149, 3, 448, False),
    (0, 3, 0, True), (19.99, 0.5, 10, True), (19.9, 0.5, 10, False),
    (float("nan"), 1, 0, False), (1, float("inf"), 0, False),
])
def test_formula_uses_exact_cent_tolerance(price, quantity, total, expected):
    assert formula_matches(price, quantity, total) is expected


def test_one_cent_boundary_preserves_formula_and_provenance():
    item = budget([{"item": "餐饮", "amount_cny": 100, "unit_price_cny": 33.33,
                    "quantity": 3, "unit": "人餐", "basis": "按每人餐33.33元估算"}])
    checked = check_itinerary(item.model_dump(mode="json"), require_answer_structure=False)
    assert not any(error["code"] == "budget_formula_mismatch" for error in checked["field_errors"])
    assert _demote_conflicting_planning_formulas(item, []) == []
    _explain_budget_sources(item, [])
    proof = next(a for a in item.advisories if a.get("code") == "budget_line_provenance")
    assert proof["status"] == "planning_estimate"
    assert item.budget_estimate.breakdown[0].unit_price_cny == 33.33


def test_real_formula_difference_remains_an_error():
    item = budget([{"item": "餐饮", "amount_cny": 448, "unit_price_cny": 149, "quantity": 3}])
    checked = check_itinerary(item.model_dump(mode="json"), require_answer_structure=False)
    assert any(error["code"] == "budget_formula_mismatch" for error in checked["field_errors"])
