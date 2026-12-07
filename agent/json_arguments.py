"""Strict decoding for model-supplied JSON containers."""

import json
from typing import Any


def strict_json_loads(value: str) -> Any:
    def object_from_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError("JSON 对象不能包含重复键")
            result[key] = item
        return result

    def reject_constant(_constant: str) -> None:
        raise ValueError("JSON 不能包含 NaN 或 Infinity")

    return json.loads(value, object_pairs_hook=object_from_pairs, parse_constant=reject_constant)
