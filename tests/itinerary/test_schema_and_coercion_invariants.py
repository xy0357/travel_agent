"""Foundational schema, coercion, verification-truth, and execution-context invariants (M1)."""

from __future__ import annotations

import math
import types
from types import SimpleNamespace
from typing import Any, Literal, Union, get_args, get_origin

import pytest
from pydantic import BaseModel, ValidationError

from agent.itinerary.money import (
    classify_budget_line,
    quantize_cny,
    round_cny,
    split_cny,
    sum_cny,
)
from agent.itinerary.quality import RAIL_BUDGET_EXCLUDED_NOTES, detail_issues
from agent.itinerary.rendering import coerce_types
from agent.itinerary.validation import is_sight_kind, move_accommodation_to_unconfirmed
from agent.planning.messages import DIRECT_TOOL_MESSAGE_NAME, is_user_request
from agent.runtime.execution_context import (
    bind_run_execution_context,
    emit_group_mediation_trace,
    prepare_effective_query,
    resolve_direct_previous,
)
from agent.runtime.finalization import (
    _finish,
    active_deep_research,
    active_deferred_discovery,
    active_previous_itinerary,
    active_reply_to,
    active_reusable_evidence,
    compute_verification_status,
)
from agent.runtime.trace import Trace, replay
from agent.schemas import BudgetEstimate, BudgetLine, Itinerary


def _build_skeleton_for_model(model_cls: type[BaseModel], str_val: str, seen: frozenset[type[BaseModel]] = frozenset()) -> dict[str, Any]:
    """Recursively build a payload populating every str / list[str] field with str_val."""
    if model_cls in seen:
        return {}
    next_seen = seen | {model_cls}
    out: dict[str, Any] = {}

    def _sample_for_ann(ann: Any) -> Any:
        if ann is None:
            return None
        origin = get_origin(ann)
        if origin is Union or origin is types.UnionType:
            non_none = [arg for arg in get_args(ann) if arg is not type(None)]
            return _sample_for_ann(non_none[0]) if non_none else None
        if origin is Literal or ann is str:
            return str_val
        if ann is int:
            return 1
        if ann is float:
            return 1.5
        if ann is bool:
            return False
        if origin is list:
            args = get_args(ann)
            elem = args[0] if args else Any
            if elem is Any or elem is dict or get_origin(elem) is dict:
                return []
            return [_sample_for_ann(elem)]
        if origin is dict or ann is dict:
            return {}
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            return _build_skeleton_for_model(ann, str_val, next_seen)
        return None

    for name, field in model_cls.model_fields.items():
        sample = _sample_for_ann(field.annotation)
        if sample is not None:
            out[name] = sample
    return out


def _collect_str_paths(
    model_cls: type[BaseModel],
    payload: dict[str, Any],
    prefix: str = "",
) -> list[tuple[str, Any]]:
    """Collect (dotted_path, actual_value) for every str and list[str] field in payload."""
    collected: list[tuple[str, Any]] = []

    def _inspect(ann: Any) -> tuple[bool, type[BaseModel] | None, Any | None]:
        if ann is None:
            return False, None, None
        origin = get_origin(ann)
        if origin is Union or origin is types.UnionType:
            parts = [arg for arg in get_args(ann) if arg is not type(None)]
            is_s = False
            sub: type[BaseModel] | None = None
            elem: Any | None = None
            for part in parts:
                ps, psub, pelem = _inspect(part)
                is_s = is_s or ps
                sub = sub or psub
                elem = elem or pelem
            return is_s, sub, elem
        if origin is Literal or ann is str:
            return True, None, None
        if origin is list:
            args = get_args(ann)
            return False, None, (args[0] if args else Any)
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            return False, ann, None
        return False, None, None

    for name, field in model_cls.model_fields.items():
        if name not in payload:
            continue
        path = f"{prefix}.{name}" if prefix else name
        val = payload[name]
        is_str, submodel, list_elem = _inspect(field.annotation)
        if is_str:
            collected.append((path, val))
        elif submodel is not None and isinstance(val, dict):
            collected.extend(_collect_str_paths(submodel, val, path))
        elif list_elem is not None and isinstance(val, list):
            elem_is_str, elem_sub, _ = _inspect(list_elem)
            for idx, item in enumerate(val):
                item_path = f"{path}[{idx}]"
                if elem_is_str:
                    collected.append((item_path, item))
                elif elem_sub is not None and isinstance(item, dict):
                    collected.extend(_collect_str_paths(elem_sub, item, item_path))
    return collected


@pytest.mark.parametrize("sample_str", ["000123", "00", "{参考}", "[1,2]", "3.14"])
def test_coerce_types_preserves_every_itinerary_str_field_identically(sample_str: str) -> None:
    payload = _build_skeleton_for_model(Itinerary, sample_str)
    coerced = coerce_types(payload)
    str_entries = _collect_str_paths(Itinerary, coerced)
    assert len(str_entries) >= 60
    for path, value in str_entries:
        assert value == sample_str, f"Field {path} mutated {sample_str!r} -> {value!r}"
        assert isinstance(value, str), f"Field {path} lost str type: {type(value)}"


def test_coerce_types_json_containers_slash_dates_and_partial_dicts() -> None:
    raw = {
        "request_summary": {
            "destination": "000123",
            "start_date": "2026/5/3",
            "travelers": "2",
            "budget_cny": "3500.5",
        },
        "days": '[{"date": "2026/5/3", "items": [{"title": "000123", "duration_min": "45.2", "tips": "{参考}", "source": {"kind": "inference"}}]}]',
        "transport": '[{"mode": "train", "from_name": "001", "to_name": "002", "duration_min": "30.1", "distance_km": "12.5", "source": {"kind": "tool"}}]',
        "unknown_opaque": "000123",
        "unknown_json": "[1,2]",
    }
    fixed = coerce_types(raw)
    assert fixed["request_summary"]["destination"] == "000123"
    assert fixed["request_summary"]["start_date"] == "2026-05-03"
    assert fixed["request_summary"]["travelers"] == 2
    assert fixed["request_summary"]["budget_cny"] == 3500.5
    assert fixed["days"][0]["date"] == "2026-05-03"
    assert fixed["days"][0]["items"][0]["title"] == "000123"
    assert fixed["days"][0]["items"][0]["duration_min"] == 46
    assert fixed["days"][0]["items"][0]["tips"] == "{参考}"
    assert fixed["transport"][0]["duration_min"] == 31
    assert fixed["transport"][0]["distance_km"] == 12.5
    assert fixed["unknown_opaque"] == "000123"
    assert fixed["unknown_json"] == "[1,2]"

    partial = coerce_types({
        "days": "2",
        "date": "2026/10/9",
        "duration_min": "15.2",
        "walk_min": 4.1,
        "distance_km": "3.5",
        "title": "000123",
        "code": "{参考}",
    })
    assert partial["days"] == 2
    assert partial["date"] == "2026-10-09"
    assert partial["duration_min"] == 16
    assert partial["walk_min"] == 5
    assert partial["distance_km"] == 3.5
    assert partial["title"] == "000123"
    assert partial["code"] == "{参考}"


def test_stay_anchors_serialization_and_move_accommodation_to_unconfirmed(sample_itinerary) -> None:
    empty_it = Itinerary.model_validate(sample_itinerary)
    dumped_empty = empty_it.model_dump(mode="json")
    assert "stay_anchors" not in dumped_empty

    no_stay_result = move_accommodation_to_unconfirmed(sample_itinerary)
    assert "stay_anchors" not in no_stay_result

    payload = {
        **sample_itinerary,
        "days": [
            {
                "date": "2026-10-01",
                "items": [
                    {
                        "title": "西湖国宾馆",
                        "kind": "stay",
                        "place_ids": ["hotel-1"],
                        "geo": {"lng": 120.12, "lat": 30.24},
                        "tips": "办理入住",
                        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "e1"},
                    },
                    {
                        "title": "西湖",
                        "kind": "attraction",
                        "time_slot": "09:00-11:00",
                        "duration_min": 120,
                        "tips": "游览",
                        "source": {"kind": "inference"},
                    },
                ],
            }
        ],
    }
    moved = move_accommodation_to_unconfirmed(payload)
    assert len(payload["days"][0]["items"]) == 2  # input not mutated
    assert [item["title"] for item in moved["days"][0]["items"]] == ["西湖"]
    assert any("西湖国宾馆" in note for note in moved["unconfirmed"])
    assert moved["stay_anchors"] == [
        {
            "day_index": 0,
            "title": "西湖国宾馆",
            "kind": "stay",
            "place_ids": ["hotel-1"],
            "geo": {"lng": 120.12, "lat": 30.24},
            "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "e1"},
        }
    ]
    dumped_with_anchors = Itinerary.model_validate(moved).model_dump(mode="json")
    assert dumped_with_anchors["stay_anchors"] == moved["stay_anchors"]
    assert is_sight_kind("stay") is False
    assert is_sight_kind("attraction") is True


def test_budget_line_category_finiteness_and_money_helpers() -> None:
    line_none = BudgetLine(item="餐饮", amount_cny=100)
    assert "category" not in line_none.model_dump()

    line_cat = BudgetLine(item="机动费", amount_cny=200, category="reserve")
    assert line_cat.model_dump()["category"] == "reserve"

    with pytest.raises(ValidationError):
        BudgetLine(item="bad", amount_cny=float("nan"))
    with pytest.raises(ValidationError):
        BudgetLine(item="bad", amount_cny=float("inf"))
    with pytest.raises(ValidationError):
        BudgetEstimate(total_cny=float("nan"), breakdown=[])
    with pytest.raises(ValidationError):
        BudgetEstimate(total_cny=float("-inf"), breakdown=[])

    assert classify_budget_line({"item": "备用金（含往返机动）", "amount_cny": 300}) == "reserve"
    assert classify_budget_line(BudgetLine(item="任意项", amount_cny=100, category="rail")) == "rail"
    assert classify_budget_line({"item": "未知名称", "category": "invalid", "applies_to": "住宿"}) == "lodging"
    assert classify_budget_line({"item": "去程高铁二等座"}) == "rail"
    assert classify_budget_line({"item": "往返机票"}) == "flight"
    assert classify_budget_line({"item": "高铁站接驳大巴"}) == "local_transit"
    assert classify_budget_line({"item": "西湖门票"}) == "ticket"
    assert classify_budget_line({"item": "餐饮估算"}) == "meal"
    assert classify_budget_line({"item": "其他杂项"}) == "other"

    assert round_cny(2.005) == 2.01
    assert quantize_cny("1.235") == quantize_cny(1.235)
    assert split_cny(100.01, 2) == 50.01
    assert sum_cny([10.005, 10.005, None]) == 20.01


def test_rail_budget_excluded_notes_and_direct_tool_message_name(sample_itinerary) -> None:
    assert len(RAIL_BUDGET_EXCLUDED_NOTES) == 2
    for note in RAIL_BUDGET_EXCLUDED_NOTES:
        it = Itinerary.model_validate({
            **sample_itinerary,
            "days": [*sample_itinerary["days"], *sample_itinerary["days"]],
            "budget_estimate": None,
            "unconfirmed": [note],
        })
        issues = detail_issues(it, require_answer_structure=False)
        assert not any("budget_estimate" in issue for issue in issues)

    assert DIRECT_TOOL_MESSAGE_NAME == "direct_tool_request"
    assert is_user_request({"role": "user", "content": "杭州两日游"}) is True
    assert is_user_request({"role": "user", "name": DIRECT_TOOL_MESSAGE_NAME, "content": "@12306 上海到杭州"}) is False


def test_compute_verification_status_and_validated_call_ids(tmp_path) -> None:
    clean = {
        "answer": "杭州一日游",
        "request_summary": {"destination": "杭州", "travelers": 1},
        "transport": [{
            "mode": "drive", "from_name": "东站", "to_name": "西湖",
            "status": "verified", "summary": "已核验",
            "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "call-verified"},
        }],
        "transport_coverage": [{
            "id": "c1", "day_index": 0, "date": "2026-10-01",
            "from_name": "东站", "to_name": "西湖", "kind": "local",
            "status": "verified", "evidence_id": "call-verified",
        }],
        "days": [{
            "date": "2026-10-01",
            "items": [{
                "title": "西湖", "kind": "attraction", "time_slot": "09:00-11:00",
                "duration_min": 120, "tips": "游览",
                "source": {"kind": "knowledge", "evidence_id": "call-adopted-unverified"},
            }],
        }],
        "budget_estimate": {"total_cny": 100, "breakdown": [{"item": "餐饮", "amount_cny": 100}]},
    }
    assert compute_verification_status(None) == (None, None)
    assert compute_verification_status(None, status="failed") == (None, "not_applicable")
    assert compute_verification_status(clean, issues=[], status="submitted") == ("passed", "complete_verified")
    assert compute_verification_status(clean) == ("passed", None)

    legacy_local = {
        **clean,
        "transport_coverage": [{
            "id": "c1", "day_index": 0, "date": "2026-10-01",
            "from_name": "酒店", "to_name": "西湖", "kind": "local", "status": "self_arranged",
        }],
    }
    assert compute_verification_status(legacy_local, allow_legacy_local_self_arranged=True) == ("passed", None)
    assert compute_verification_status(legacy_local, status="submitted", allow_legacy_local_self_arranged=False) == (
        "pending",
        "evidence_unverified",
    )

    with_stale_quote = {**clean, "travel_quotes": [{"category": "hotel", "stale": True}]}
    assert compute_verification_status(with_stale_quote, status="submitted") == ("pending", "evidence_unverified")

    with_conflict_adv = {**clean, "advisories": [{"code": "route_deadline_conflict", "message": "conflict"}]}
    assert compute_verification_status(with_conflict_adv, status="submitted") == ("pending", "evidence_unverified")

    with_nonfinite_line = {
        **clean,
        "budget_estimate": {"total_cny": 100, "breakdown": [{"item": "餐饮", "amount_cny": math.nan}]},
    }
    assert compute_verification_status(with_nonfinite_line, status="submitted") == ("pending", "evidence_unverified")

    assert compute_verification_status(clean, issues=["rail_query_pending: pending"], status="failed") == (
        "pending",
        "source_unavailable",
    )

    trace = Trace(trace_dir=str(tmp_path))
    _finish(trace, [{"role": "user", "content": "杭州一日游"}], "行程", "submitted", itinerary_raw=clean, issues=[])
    val_event = next(row for row in replay(trace.path) if row["event"] == "output_validated")
    assert val_event["validated_call_ids"] == ["call-verified"]
    assert "call-adopted-unverified" not in val_event["validated_call_ids"]


def test_execution_context_helpers() -> None:
    eff = prepare_effective_query(
        "改去苏州",
        reply_to={"item_title": "西湖", "day_index": 0},
        previous_itinerary={"request_summary": {"destination": "杭州"}},
        base_query_override="杭州两日游",
    )
    assert "苏州" in eff

    records = [
        SimpleNamespace(
            run_id="r1",
            session_id="s1",
            user_id="u1",
            created_at="2026-12-01T10:00:00+08:00",
            query="上海到杭州三日游",
            itinerary=None,
            destination_hint="",
        ),
        {"run_id": "r2", "session_id": "s1", "user_id": "u1", "created_at": 100.0, "query": "重庆四日游"},
    ]
    resolved = resolve_direct_previous(
        None,
        session_id="s1",
        user_id="u1",
        exclude_run_id="r3",
        records=records,
    )
    assert resolved is not None
    assert resolved["request_summary"]["destination"] == "杭州"
    assert resolve_direct_previous({"request_summary": {"destination": "成都"}}, session_id="s1", user_id="u1", exclude_run_id="r3", records=records) == {
        "request_summary": {"destination": "成都"}
    }

    with (
        pytest.raises(RuntimeError),
        bind_run_execution_context(
            previous_itinerary={"request_summary": {"destination": "南京"}},
            reply_to={"day_index": 1},
            deep_research=True,
            reusable_evidence={"k": 1},
            deferred_discovery={"d": 2},
        ),
    ):
            assert active_previous_itinerary.get() == {"request_summary": {"destination": "南京"}}
            assert active_reply_to.get() == {"day_index": 1}
            assert active_deep_research.get() is True
            assert active_reusable_evidence.get() == {"k": 1}
            assert active_deferred_discovery.get() == {"d": 2}
            raise RuntimeError("boom")

    assert active_previous_itinerary.get() is None
    assert active_reply_to.get() is None
    assert active_deep_research.get() is False
    assert active_reusable_evidence.get() is None
    assert active_deferred_discovery.get() is None

    events: list[tuple[str, dict[str, Any]]] = []

    class _FakeTrace:
        def event(self, event: str, **fields: Any) -> None:
            events.append((event, fields))

    med = emit_group_mediation_trace(
        _FakeTrace(),
        query="带老人少走路，同伴想去夜市逛吃，杭州怎么安排",
        destination_hint="杭州",
    )
    assert med is not None
    assert events and events[0][0] == "tool_result"
    assert events[0][1]["name"] == "local__mediate_group"
