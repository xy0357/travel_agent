"""Offline tests for bounded local arithmetic evaluation."""

import json

import pytest

from agent.integrations.registry import build_test_registry
from agent.tools_local.compute import UnsafeExpression, calculate


@pytest.mark.asyncio
async def test_calculate_valid_arithmetic_and_small_power():
    assert (await calculate("(120 + 35) * 2"))["result"] == 310
    assert (await calculate("2 ** 10"))["result"] == 1024


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expression",
    [
        "9**9**9",
        "2**101",
        "2**-101",
        "1000001**2",
        "(-1000001)**2",
        "1000000.0**100.0",
        "(-2)**0.5",
    ],
)
async def test_calculate_rejects_unbounded_power_and_overflow(expression: str):
    with pytest.raises(UnsafeExpression):
        await calculate(expression)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("expression", "expected_error"),
    [
        ("1/0", "ZeroDivisionError"),
        ("1 +", "SyntaxError"),
    ],
)
async def test_calculate_zero_division_and_syntax_error_via_registry(expression: str, expected_error: str):
    registry = build_test_registry()
    envelope = json.loads(await registry.execute("local__calculate", {"expression": expression}))
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "TOOL_EXCEPTION"
    assert envelope["error"]["message"] == expected_error
