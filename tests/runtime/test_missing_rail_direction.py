"""Missing requested railway directions retain exact saved candidate evidence."""

import json
from copy import deepcopy

import pytest

from agent.itinerary.rail_candidates import _rail_candidate_transfer_fits
from agent.itinerary.rail_preparation import _MISSING_RAIL_DIRECTION_NOTE
from agent.runtime.finalization import _finish, stop_reason_for
from agent.runtime.orchestrator import _include_synthesized_return_repair_base
from agent.runtime.rail_feedback import _rail_evidence_repair_errors
from agent.runtime.trace import Trace, replay
from agent.schemas import Itinerary, TransportItem


def _call(identifier, day, start, end):
    return {"role": "assistant", "tool_calls": [{"id": identifier, "function": {
        "name": "rail__get-tickets", "arguments": json.dumps({"date": day, "fromStation": start, "toStation": end})}}]}


def _result(identifier, rows):
    return {"role": "tool", "tool_call_id": identifier,
            "content": json.dumps({"ok": True, "tool": "rail__get-tickets", "data": rows}, ensure_ascii=False)}


def _train(code, day, start, end, departure, arrival, duration, price, availability):
    return {"start_train_code": code, "start_date": day, "arrive_date": day,
            "from_station": start, "to_station": end, "start_time": departure, "arrive_time": arrival,
            "lishi": duration, "prices": [{"seat_name": "二等座", "price": price, "num": availability}]}


@pytest.fixture
def missing_case(sample_itinerary):
    raw = deepcopy(sample_itinerary)
    raw["request_summary"].update(origin="上海", destination="杭州", start_date="2026-11-21", end_date="2026-11-22", travelers=3)
    raw["days"][0]["date"] = "2026-11-21"
    raw["days"].append({**deepcopy(raw["days"][0]), "date": "2026-11-22"})
    raw["transport"] = [
        {"mode": "rail", "from_name": "金山北站", "to_name": "杭州东站", "day_index": 0,
         "summary": "G2189次，2026-11-21，07:48-08:27，二等座，票价52元/人。", "departure_window": "07:48-08:27",
         "duration_min": 39, "fare_cny": 52, "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "outbound"}},
        TransportItem(mode="rail", from_name="杭州", to_name="上海", day_index=1,
                      summary="返程铁路车次、时刻和车站待核验。",
                      source={"kind": "knowledge", "note": _MISSING_RAIL_DIRECTION_NOTE}).model_dump(mode="json"),
    ]
    raw["transport_coverage"] = [
        {"id": "outbound-required", "day_index": 0, "date": "2026-11-21", "kind": "intercity", "mode": "rail",
         "from_name": "金山北站", "to_name": "杭州东站", "status": "verified", "evidence_id": "outbound"},
        {"id": "return-required", "day_index": 1, "date": "2026-11-22", "kind": "intercity", "mode": "rail",
         "from_name": "杭州", "to_name": "上海", "status": "pending", "evidence_id": None},
    ]
    # These rows are the relevant safe subset of saved Hangzhou run efd17037a7c1.
    messages = [
        {"role": "user", "name": "user_request", "content": "上海到杭州，2026-11-21至2026-11-22，3人高铁往返。"},
        _call("outbound", "2026-11-21", "上海", "杭州"),
        _result("outbound", [_train("G2189", "2026-11-21", "金山北", "杭州东", "07:48", "08:27", "00:39", 52, "有")]),
        _call("return", "2026-11-22", "杭州", "上海"),
        _result("return", [
            _train("G7550", "2026-11-22", "杭州东", "金山北", "18:52", "19:24", "00:32", 61, "无"),
            _train("G248", "2026-11-22", "杭州东", "上海虹桥", "18:40", "19:25", "00:45", 87, "有"),
            _train("G7562", "2026-11-22", "杭州东", "上海虹桥", "19:38", "20:23", "00:45", 87, "有"),
        ]),
    ]
    return raw, messages


def _feedback(raw, messages):
    return _rail_evidence_repair_errors([], itinerary=raw, messages=messages, request_messages=[messages[0]])


def test_new_missing_return_gets_exact_candidates_and_preserves_existing_outbound(missing_case):
    raw, messages = missing_case
    before = deepcopy(raw)
    errors = _feedback(raw, messages)
    assert [(error["code"], error["path"]) for error in errors] == [("rail_evidence_mismatch", "/transport/1")]
    options = errors[0]["available_candidates"]
    assert {option["train_code"] for option in options} == {"G248", "G7562"}
    for option in options:
        assert (option["date"], option["seat"], option["evidence_id"]) == ("2026-11-22", "二等座", "return")
        assert (option["from_station"], option["to_station"], option["fare_cny_per_person"]) == ("杭州东", "上海虹桥", 87)
        value = option["suggested_change"]["value"]
        assert (value["from_name"], value["to_name"], value["day_index"]) == ("杭州东站", "上海虹桥站", 1)
        assert value["source"]["evidence_id"] == "return" and value["status"] == "pending"
        assert not _rail_candidate_transfer_fits(Itinerary.model_validate(raw), TransportItem.model_validate(value), messages)
    assert raw == before


@pytest.mark.asyncio
async def test_demoted_return_enters_repair_before_terminal_failure(missing_case, tmp_path):
    from types import SimpleNamespace

    from agent.integrations.registry import build_test_registry
    from agent.itinerary.repairs import AnswerCandidates, RepairState
    from agent.runtime.guard import RunGuard
    from agent.runtime.orchestrator import _finish_terminal_step

    raw, messages = missing_case
    raw["transport"][1].update(
        status="verified", day_index=None, from_name="杭州东", to_name="上海虹桥",
        summary="真实车次、方向、时刻和票价未能绑定到同一条铁路结果，待核验。",
        source={"kind": "knowledge", "note": "未找到可核验的来源；此项仅作规划建议，出行前请进一步确认。"},
    )
    raw["transport_coverage"][1].update(from_name="杭州东", to_name="上海虹桥")
    raw["budget_estimate"] = {"total_cny": 412, "breakdown": [
        {"item": "往返火车票", "amount_cny": 312}, {"item": "餐饮", "amount_cny": 100},
    ]}
    envelope = {"ok": True, "tool": "local__submit_answer", "data": {"accepted": True, "itinerary": raw}}
    repair = RepairState()
    candidates = AnswerCandidates()
    trace = Trace(trace_dir=str(tmp_path))
    try:
        result, should_break = await _finish_terminal_step(
            tool_messages=[{"role": "tool", "content": json.dumps(envelope, ensure_ascii=False)}],
            envelopes=[envelope], query=messages[0]["content"], messages=messages,
            registry=build_test_registry(), trace=trace, guard=RunGuard(), step=1, plan=None,
            provider=SimpleNamespace(name="fake"), model="fake", memory_run=None,
            candidates=candidates, repair=repair, repairing=False,
        )
    finally:
        trace.close()

    assert result is None and not should_break
    railway_errors = [error for error in repair.errors if error["code"] == "rail_evidence_mismatch"]
    assert railway_errors
    assert railway_errors[0]["path"] == "/transport/1"
    assert railway_errors[0]["available_candidates"]
    option = next(row for row in railway_errors[0]["available_candidates"] if row["train_code"] == "G248")
    selected = candidates.resolve({"candidate_id": repair.candidate_id,
                                   "changes": [option["suggested_change"]]})
    from agent.itinerary.pipeline import finalize_output
    from agent.runtime.finalization import _pending_required_rail_issues

    finalized, _ = finalize_output(selected, messages)
    assert _pending_required_rail_issues(finalized, messages) == []
    assert finalized["transport"][0]["fare_cny"] == 52
    assert finalized["transport"][1]["fare_cny"] == 87
    assert finalized["transport"][1]["departure_window"] == "18:40-19:25"
    assert finalized["transport"][1]["source"]["evidence_id"] == "return"
    assert finalized["budget_estimate"]["breakdown"][0]["amount_cny"] == 417
    assert finalized["budget_estimate"]["breakdown"][1]["amount_cny"] == 100
    assert finalized["budget_estimate"]["total_cny"] == 517


@pytest.mark.parametrize("case", ["no_result", "failed", "empty", "truthy_ok", "wrong_call_date", "wrong_result_date", "reverse",
                                      "sold_out", "insufficient_seats", "wrong_seat", "duplicate_call", "duplicate_result", "locked_station"])
def test_missing_direction_feedback_does_not_bypass_source_or_user_gates(missing_case, case):
    raw, messages = missing_case
    if case == "no_result":
        messages.pop()
    elif case in {"duplicate_call", "duplicate_result"}:
        messages.append(deepcopy(messages[3 if case == "duplicate_call" else 4]))
    elif case == "locked_station":
        messages[0]["content"] += "返程必须杭州东站到金山北站，不换车站。"
    else:
        envelope = json.loads(messages[4]["content"])
        args = json.loads(messages[3]["tool_calls"][0]["function"]["arguments"])
        if case == "failed":
            envelope.update(ok=False, data=None)
        elif case == "empty":
            envelope["data"] = []
        elif case == "truthy_ok":
            envelope["ok"] = 1
        elif case == "wrong_call_date":
            args["date"] = "2026-11-21"
        elif case == "wrong_result_date":
            for row in envelope["data"]:
                row.update(start_date="2026-11-21", arrive_date="2026-11-21")
        elif case == "reverse":
            args.update(fromStation="上海", toStation="杭州")
        elif case in {"sold_out", "insufficient_seats"}:
            for row in envelope["data"]:
                row["prices"][0]["num"] = "无" if case == "sold_out" else "2"
        elif case == "wrong_seat":
            messages[0]["content"] += "必须二等座。"
            for row in envelope["data"]:
                row["prices"][0]["seat_name"] = "一等座"
        messages[3]["tool_calls"][0]["function"]["arguments"] = json.dumps(args, ensure_ascii=False)
        messages[4]["content"] = json.dumps(envelope, ensure_ascii=False)
    before = deepcopy(raw)
    assert _feedback(raw, messages) == []
    assert raw == before


@pytest.mark.parametrize("case", ["wrong_marker", "has_duration", "has_tool", "wrong_day", "wrong_direction", "not_requested"])
def test_only_current_system_required_empty_fact_placeholder_is_resumable(missing_case, case):
    raw, messages = missing_case
    leg = raw["transport"][1]
    if case == "wrong_marker":
        leg["source"]["note"] += "模型补充"
    elif case == "has_duration":
        leg["duration_min"] = 45
    elif case == "has_tool":
        leg["source"]["tool"] = "rail__get-tickets"
    elif case == "wrong_day":
        leg["day_index"] = 0
    elif case == "wrong_direction":
        leg.update(from_name="上海", to_name="杭州")
    elif case == "not_requested":
        messages[0]["content"] = "杭州本地游，只查天气。"
    assert _feedback(raw, messages) == []


@pytest.mark.parametrize("older_placeholder", [False, True])
def test_feedback_target_alignment_never_overwrites_an_original_local_leg(missing_case, older_placeholder):
    raw, messages = missing_case
    original = deepcopy(raw)
    original["transport"][1] = {"mode": "walking", "from_name": "断桥", "to_name": "孤山", "day_index": 1,
                                "summary": "保持原本地段", "source": {"kind": "knowledge"}}
    if older_placeholder:
        original["transport"].append({**deepcopy(raw["transport"][1]), "day_index": 0})
    before = deepcopy(original)
    errors = _feedback(raw, messages)
    assert errors
    candidate, aligned = _include_synthesized_return_repair_base(original, raw, errors)
    assert candidate["transport"][:len(before["transport"])] == before["transport"]
    assert aligned[0]["path"] == f"/transport/{len(before['transport'])}"
    index = int(aligned[0]["path"].rsplit("/", 1)[1])
    assert candidate["transport"][index] == raw["transport"][1]
    assert all(option["suggested_change"]["path"] == aligned[0]["path"] for option in aligned[0]["available_candidates"])
    assert original == before


@pytest.mark.parametrize("end_fields", [None, {"status": "submitted", "stop_reason": "done", "steps": 6}])
def test_required_pending_intercity_cannot_report_submitted_done(missing_case, tmp_path, end_fields):
    raw, messages = missing_case
    before = deepcopy(raw)
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, messages, raw["answer"], "submitted", itinerary_raw=raw, issues=[], run_end_fields=end_fields)
    events = replay(trace.path)
    end = next(event for event in events if event["event"] == "run_end")
    validation = next(event for event in events if event["event"] == "output_validated")
    assert result["status"] == end["status"] == "failed"
    assert end["stop_reason"] == "evidence_unverified" and end.get("next_step")
    assert validation["evidence_status"] == "pending" and validation["schema_ok"] is False
    assert any(issue.startswith("rail_fact_unverified:") for issue in result["issues"])
    assert result["itinerary"] == before


@pytest.mark.parametrize("case", ["no_result", "failed", "empty"])
def test_unknown_or_unavailable_rail_source_remains_distinct_at_terminal(missing_case, tmp_path, case):
    raw, messages = missing_case
    if case == "no_result":
        messages.pop()
    else:
        messages[4] = _result("return", [])
        if case == "failed":
            envelope = json.loads(messages[4]["content"])
            envelope["ok"] = False
            messages[4]["content"] = json.dumps(envelope)
    before = deepcopy(raw)
    assert _feedback(raw, messages) == []
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, messages, raw["answer"], "submitted", itinerary_raw=raw, issues=[])
    end = next(event for event in replay(trace.path) if event["event"] == "run_end")
    assert result["status"] == "failed" and end["stop_reason"] == "source_unavailable"
    assert result["verification_status"] == end["verification_status"] == "source_unavailable"
    assert end.get("next_step") and any(issue.startswith("rail_query_pending:") for issue in result["issues"])
    assert result["itinerary"] == before


@pytest.mark.parametrize("case", ["wrong_result_date", "reverse_result", "wrong_result_station"])
def test_incompatible_rail_response_is_not_missing_source(missing_case, tmp_path, case):
    raw, messages = missing_case
    envelope = json.loads(messages[4]["content"])
    for row in envelope["data"]:
        if case == "wrong_result_date":
            row["start_date"] = "2026-11-20"
        elif case == "reverse_result":
            row["from_station"], row["to_station"] = row["to_station"], row["from_station"]
        else:
            row["from_station"] = "南京"
    messages[4]["content"] = json.dumps(envelope, ensure_ascii=False)
    trace = Trace(trace_dir=str(tmp_path))

    result = _finish(trace, messages, raw["answer"], "submitted", itinerary_raw=raw, issues=[])

    end = next(event for event in replay(trace.path) if event["event"] == "run_end")
    assert result["status"] == "failed" and end["stop_reason"] == "evidence_unverified"
    assert result["verification_status"] == end["verification_status"] == "evidence_unverified"
    assert any(issue.startswith("rail_fact_unverified:") for issue in result["issues"])
    assert not any(issue.startswith("rail_query_pending:") for issue in result["issues"])


def test_complete_itinerary_has_a_separate_verification_outcome(tmp_path):
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(
        trace, [], "完成", "submitted",
        itinerary_raw={"answer": "完成", "days": [], "transport": []}, issues=[],
    )
    end = next(event for event in replay(trace.path) if event["event"] == "run_end")
    assert result["status"] == end["status"] == "submitted"
    assert result["verification_status"] == end["verification_status"] == "complete_verified"


def test_pending_query_stop_reason_is_explicit():
    reason, next_step = stop_reason_for("failed", ["rail_query_pending: 2026-11-22 杭州→上海"])
    assert reason == "source_unavailable" and next_step


def test_postprocessing_retains_demoted_return_as_a_railway_repair(missing_case, tmp_path):
    from agent.itinerary.repairs import AnswerCandidates, RepairState
    from agent.runtime.orchestrator import _postprocess_rejected

    raw, messages = missing_case
    raw["transport"][1].update(
        day_index=None, from_name="杭州东", to_name="上海虹桥",
        summary="真实车次、方向、时刻和票价未能绑定到同一条铁路结果，待核验。",
        source={"kind": "knowledge", "note": "未找到可核验的来源"},
    )
    raw["transport_coverage"][1].update(from_name="杭州东", to_name="上海虹桥")
    repair = RepairState()
    trace = Trace(trace_dir=str(tmp_path))
    try:
        rejected = _postprocess_rejected(
            raw, [], baseline=deepcopy(raw), query=messages[0]["content"], messages=messages,
            request_messages=[messages[0]], candidates=AnswerCandidates(), repair=repair, trace=trace,
        )
    finally:
        trace.close()
    assert rejected
    assert any(error["code"] == "rail_evidence_mismatch" and error.get("available_candidates")
               for error in repair.errors)


@pytest.mark.parametrize("case", ["sold_out", "malformed_price"])
def test_nonempty_source_is_not_mistaken_for_an_eligible_terminal_selection(missing_case, tmp_path, case):
    raw, messages = missing_case
    envelope = json.loads(messages[4]["content"])
    for row in envelope["data"]:
        if case == "sold_out":
            row["prices"][0]["num"] = "无"
        else:
            row["prices"][0]["price"] = "unknown"
    messages[4]["content"] = json.dumps(envelope)
    assert _feedback(raw, messages) == []
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, messages, raw["answer"], "submitted", itinerary_raw=raw, issues=[])
    end = next(event for event in replay(trace.path) if event["event"] == "run_end")
    assert result["status"] == "failed" and end["stop_reason"] == "evidence_unverified"
    assert result["verification_status"] == end["verification_status"] == "evidence_unverified"
    assert raw["transport_coverage"][1]["status"] == "pending"


@pytest.mark.parametrize("status", ["pending", "deferred", "self_arranged", "verified"])
def test_local_pending_policy_is_unchanged(missing_case, tmp_path, status):
    raw, messages = missing_case
    raw["transport_coverage"] = [{"id": "local", "kind": "departure", "day_index": 1, "date": "2026-11-22",
                                  "from_name": "西湖", "to_name": "杭州东站", "status": status}]
    trace = Trace(trace_dir=str(tmp_path))
    result = _finish(trace, messages, raw["answer"], "submitted", itinerary_raw=raw, issues=[])
    end = next(event for event in replay(trace.path) if event["event"] == "run_end")
    assert result["status"] == "submitted" and end["stop_reason"] == "done"
