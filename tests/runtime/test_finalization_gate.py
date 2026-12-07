"""终态核验门不得在交通段未落实或预算未定价时给出"事实全部核验"。"""

from copy import deepcopy

from agent.runtime.finalization import _finish
from agent.runtime.trace import Trace, replay


def _clean_raw() -> dict:
    return {
        "answer": "行程已完成：杭州 1天。交通已核验。",
        "request_summary": {"origin": "杭州东站", "destination": "杭州", "travelers": 1},
        "transport": [{
            "mode": "drive", "from_name": "杭州东站", "to_name": "西湖",
            "status": "verified", "summary": "已核验驾车路线",
            "source": {"kind": "tool", "tool": "osm__routeDistance", "evidence_id": "e1"},
        }],
        "transport_coverage": [{
            "id": "c1", "kind": "arrival", "day_index": 0,
            "from_name": "杭州东站", "to_name": "西湖", "mode": "drive",
            "status": "verified", "evidence_id": "e1",
        }],
        "days": [{"date": "2026-10-01", "items": [{
            "title": "西湖", "kind": "activity", "time_slot": "09:30-11:30",
            "duration_min": 120, "tips": "游览西湖", "source": {"kind": "inference"},
        }]}],
        "budget_estimate": {"total_cny": 100, "breakdown": [
            {"item": "餐饮", "amount_cny": 100, "basis": "估算"},
        ]},
    }


def _evidence_state(tmp_path, raw) -> str:
    trace = Trace(trace_dir=str(tmp_path))
    _finish(trace, [{"role": "user", "content": "杭州一日游"}], "行程", "submitted",
            itinerary_raw=raw, issues=[])
    event = next(row for row in replay(trace.path) if row["event"] == "output_validated")
    return event["evidence_status"]


def test_clean_itinerary_passes_evidence(tmp_path):
    assert _evidence_state(tmp_path, _clean_raw()) == "passed"


def test_pending_transport_row_blocks_full_verification(tmp_path):
    raw = _clean_raw()
    raw["transport"].append({
        "mode": "transit", "from_name": "西湖", "to_name": "灵隐寺",
        "status": "pending", "summary": "第1天景点接驳；费用待确认。",
        "source": {"kind": "inference"},
    })
    assert _evidence_state(tmp_path, raw) == "pending"


def test_unpriced_budget_line_blocks_full_verification(tmp_path):
    raw = _clean_raw()
    raw["budget_estimate"]["breakdown"].append(
        {"item": "拙政园门票", "amount_cny": None, "basis": "待确认"}
    )
    assert _evidence_state(tmp_path, raw) == "pending"


def test_unknown_budget_provenance_blocks_full_verification(tmp_path):
    raw = _clean_raw()
    raw["budget_estimate"]["breakdown"] = [{"item": "杂费", "amount_cny": 60}]
    raw["advisories"] = [{"code": "budget_line_provenance", "status": "unknown"}]
    assert _evidence_state(tmp_path, raw) == "pending"

    raw["advisories"][0]["status"] = "planning_estimate"
    assert _evidence_state(tmp_path, raw) == "passed"


def test_top_level_weather_lifted_to_single_day():
    from agent.itinerary.pipeline import finalize_output

    raw = _clean_raw()
    raw["days"][0].pop("weather", None)
    raw["weather"] = {"text": "晴", "temp_min": 18, "temp_max": 26,
                      "source": {"kind": "tool", "tool": "open_meteo__weather_forecast", "evidence_id": "w1"}}
    normalized, _ = finalize_output(deepcopy(raw), [{"role": "user", "content": "杭州一日游"}])
    assert normalized["days"][0]["weather"]["text"] == "晴"
    assert "weather" not in normalized
