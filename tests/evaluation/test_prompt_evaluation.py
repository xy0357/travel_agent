import json
import os
import subprocess
import sys
from copy import deepcopy
from datetime import date
from types import SimpleNamespace

import pytest

from scripts.evaluation.evaluate_travel_prompts import (
    actual_num_ctx,
    actual_num_predict_counts,
    check_turn,
    evaluation_lock,
    evaluation_profile,
    load_suite,
    materialize_live_suite,
    persist_termination,
    preflight_local_model,
    preflight_travel_services,
    prepare_output_directory,
    quality_gate_pass,
    quality_grade,
    quality_grade_reason,
    quality_report,
    run_formal_preflight,
    source_hashes,
)

_OUTPUT_VALIDATED = {"event": "output_validated", "schema_ok": True, "issues": []}


def test_diagnostics_prefer_final_validation_over_a_stale_rejected_patch():
    from scripts.evaluation.evaluate_travel_prompts import _run_diagnostics

    issues = ["daily_sight_count: 第2天只有1个景点，需要2至3个"]
    events = [
        {"event": "guard_trigger", "code": "RECOVERY_LIMIT"},
        {"event": "output_validated", "schema_ok": False, "issues": issues},
        {"event": "run_end", "status": "failed", "stop_reason": "sight_count_unmet", "repair_attempts": 3},
    ]
    messages = [{"role": "tool", "content": json.dumps({"tool": "local__revise_answer", "data": {
        "accepted": False, "field_errors": [{"code": "revision_invalid", "path": "/transport/3"}],
    }})}]
    diagnostics = _run_diagnostics({"status": "failed"}, events, messages)
    assert diagnostics["residual_error_codes"] == ["daily_sight_count"]
    assert diagnostics["final_validation_issues"] == issues
    assert diagnostics["repair_stop_reason"] == "RECOVERY_LIMIT"


def test_diagnostics_keep_first_draft_stage_and_fields():
    from scripts.evaluation.evaluate_travel_prompts import _run_diagnostics

    errors = [{"code": "missing_meal", "path": "/days/1/items", "message": "第2天缺少午餐"}]
    diagnostics = _run_diagnostics({"status": "failed"}, [
        {"event": "run_end", "failure_stage": "post_map", "field_errors": errors, "repair_attempts": 0},
    ], [])
    assert diagnostics["failure_stage"] == "post_map"
    assert diagnostics["first_field_errors"] == errors
    assert diagnostics["residual_error_codes"] == ["missing_meal"]
    assert diagnostics["repair_attempts"] == 0


@pytest.mark.parametrize("status,grade", [("complete", "complete"), ("attention", "deliverable"), ("needs_revision", "rejected")])
def test_experience_gate_cannot_be_hidden_by_complete_evidence(status, grade):
    entry = {"status": "submitted", "quality": {"classification": "complete_verified", "content": {"final_output_validated": True},
             "experience": {"status": status, "issues": [{"message": "第2天没有游览安排"}] if status == "needs_revision" else []}}}
    assert quality_grade(entry) == grade
    if grade == "rejected":
        assert "第2天没有游览安排" in quality_grade_reason(entry)


def test_live_suite_copy_preserves_weekdays_and_multiturn_dates(tmp_path):
    source = tmp_path / "source.json"
    original = [{"id": "case", "turns": [
        {"query": "2026年10月31日至11月1日去杭州", "expected": {"start_date": "2026-10-31", "end_date": "2026-11-01"}},
        {"query": "改去苏州，11月1日返回", "expected": {"end_date": "2026-11-01"}},
    ]}]
    source.write_text(json.dumps(original, ensure_ascii=False), encoding="utf-8")
    target = materialize_live_suite(source, tmp_path / "live.json", date(2026, 10, 31))
    copied = json.loads(target.read_text(encoding="utf-8"))
    assert copied[0]["turns"][0]["expected"]["start_date"] == "2026-11-07"
    assert "2026年11月8日返回" in copied[0]["turns"][1]["query"]
    assert json.loads(source.read_text(encoding="utf-8")) == original
    assert target.with_suffix(".dates.json").is_file()


@pytest.mark.parametrize(
    ("query", "start", "end", "today", "shifted_query", "shifted_start", "shifted_end"),
    [
        (
            "2026年11月3日至4日去成都玩2天",
            "2026-11-03", "2026-11-04", date(2026, 11, 2),
            "2026年11月10日至2026年11月11日去成都玩2天",
            "2026-11-10", "2026-11-11",
        ),
        (
            "2026年10月31日至2日旅行",
            "2026-10-31", "2026-11-02", date(2026, 10, 31),
            "2026年11月7日至2026年11月9日旅行",
            "2026-11-07", "2026-11-09",
        ),
        (
            "2026年12月27日至1月1日旅行",
            "2026-12-27", "2027-01-01", date(2026, 12, 28),
            "2027年1月3日至2027年1月8日旅行",
            "2027-01-03", "2027-01-08",
        ),
    ],
)
def test_live_suite_shifts_shorthand_range_endpoints(
    tmp_path, query, start, end, today, shifted_query, shifted_start, shifted_end,
):
    source = tmp_path / "source.json"
    original = [{"id": "case", "turns": [
        {"query": query, "expected": {"start_date": start, "end_date": end}},
    ]}]
    source.write_text(json.dumps(original, ensure_ascii=False), encoding="utf-8")
    target = materialize_live_suite(source, tmp_path / "live.json", today)
    turn = json.loads(target.read_text(encoding="utf-8"))[0]["turns"][0]
    assert turn["query"] == shifted_query
    assert turn["expected"] == {"start_date": shifted_start, "end_date": shifted_end}
    assert date.fromisoformat(start).weekday() == date.fromisoformat(shifted_start).weekday()
    assert date.fromisoformat(end).weekday() == date.fromisoformat(shifted_end).weekday()
    assert json.loads(source.read_text(encoding="utf-8")) == original
    mapping = json.loads(target.with_suffix(".dates.json").read_text(encoding="utf-8"))["mapping"]
    assert mapping[start] == shifted_start
    assert mapping[end] == shifted_end


def test_live_suite_infers_year_per_case_and_across_turns(tmp_path):
    source = tmp_path / "source.json"
    original = [
        {"id": "year-end", "turns": [
            {"query": "2026年12月29日至1月1日", "expected": {
                "start_date": "2026-12-29", "end_date": "2027-01-01",
            }},
            {"query": "1月1日返回", "expected": {"end_date": "2027-01-01"}},
        ]},
        {"id": "new-year", "turns": [
            {"query": "1月2日出发", "expected": {"start_date": "2027-01-02"}},
        ]},
    ]
    source.write_text(json.dumps(original, ensure_ascii=False), encoding="utf-8")
    target = materialize_live_suite(source, tmp_path / "live.json", date(2026, 12, 26))
    cases = json.loads(target.read_text(encoding="utf-8"))
    assert cases[0]["turns"][1]["query"] == "2027年1月1日返回"
    assert cases[1]["turns"][0]["query"] == "2027年1月2日出发"


def test_evaluation_lock_blocks_other_process_and_releases(tmp_path):
    path = tmp_path / "evaluation.lock"
    code = (
        "from pathlib import Path; "
        "from scripts.evaluation.evaluate_travel_prompts import evaluation_lock; "
        f"p = Path({str(path)!r}); "
        "exec('with evaluation_lock(p):\\n print(\\\"acquired\\\")')"
    )
    with evaluation_lock(path):
        blocked = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        assert blocked.returncode != 0
        assert "已有评测正在运行" in blocked.stderr
    released = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert released.returncode == 0


@pytest.mark.asyncio
async def test_formal_preflight_records_failure_without_private_content():
    class Registry:
        def get(self, name):
            return None

    report = await preflight_travel_services(Registry())
    assert set(report) == {"rail", "weather", "geocode", "route", "rednote_search", "rednote_body"}
    assert all(not item["ok"] for item in report.values())
    assert report["rail"]["error_code"] == "NOT_REGISTERED"
    assert report["rednote_body"]["error_code"] == "NO_SEARCH_RESULT"


@pytest.mark.asyncio
async def test_formal_preflight_distinguishes_rail_startup_failure(monkeypatch, tmp_path):
    class Registry:
        def get(self, _name):
            return None

    class Gateway:
        def server_status(self):
            return [{"alias": "rail", "status": "degraded", "error_code": "STARTUP_FAILED"}]

        async def __aexit__(self, *_args):
            pass

    async def build_registry():
        return Registry(), Gateway()

    monkeypatch.setattr("agent.integrations.setup.build_registry", build_registry)
    output = tmp_path / "trial"
    with pytest.raises(RuntimeError, match="预检失败"):
        await run_formal_preflight(output)
    report = json.loads(output.with_suffix(".preflight.json").read_text(encoding="utf-8"))
    assert report["rail"] == {"ok": False, "error_code": "NOT_REGISTERED", "startup_error_code": "STARTUP_FAILED"}


@pytest.mark.asyncio
async def test_formal_preflight_checks_real_response_shapes_without_saving_body():
    url = "https://www.xiaohongshu.com/explore/12345678901234567890abcd"
    signed = url + "?xsec_token=fixture-signature"  # public-scan: synthetic-fixture

    class Registry:
        def get(self, name):
            return True

        async def execute(self, name, args, *, result_filter=None):
            data = {"daily": {"time": ["2026-11-02"]}} if "weather_forecast" in name else ["result"]
            if name == "rednote__search_notes":
                data = {"notes": [{"title": "杭州西湖攻略", "url": signed}]}
            elif name == "rednote__get_note_content":
                assert args["url"] == signed
                data = {"url": signed, "content": "private body"}
            result = {"ok": True, "data": data}
            if result_filter:
                result = result_filter(result)
                assert "fixture-signature" not in json.dumps(result)
            return json.dumps(result)

    report = await preflight_travel_services(Registry())
    assert all(item["ok"] for item in report.values())
    assert "private body" not in json.dumps(report)


def test_local_only_selects_ollama_and_disables_cloud_fallback():
    router = SimpleNamespace(default_profile="cloud", profiles={"ollama-qwen3.5-4b": SimpleNamespace(provider="ollama")})
    settings = SimpleNamespace(model_fallback_enabled=True)
    profile = evaluation_profile(SimpleNamespace(model_profile=None, local_only=True), router, settings)
    assert profile == "ollama-qwen3.5-4b"
    assert settings.model_fallback_enabled is False


def test_local_only_rejects_cloud_profile_before_running():
    router = SimpleNamespace(default_profile="cloud", profiles={"cloud": SimpleNamespace(provider="openai_compat")})
    with pytest.raises(ValueError, match="Ollama"):
        evaluation_profile(SimpleNamespace(model_profile="cloud", local_only=True), router, SimpleNamespace())


def test_cloud_evaluation_defaults_to_openai_and_bypasses_gateway_and_fallback(monkeypatch):
    router = SimpleNamespace(
        default_profile="ollama-qwen3.5-4b",
        profiles={
            "ollama-qwen3.5-4b": SimpleNamespace(provider="ollama"),
            "openai-gpt": SimpleNamespace(provider="openai_compat", model="gpt-4o"),
        },
    )
    settings = SimpleNamespace(model_fallback_enabled=True)
    monkeypatch.setenv("AGENT_LLM_GATEWAY_ENABLED", "1")

    profile = evaluation_profile(SimpleNamespace(model_profile=None, local_only=False), router, settings)

    assert profile == "openai-gpt"
    assert settings.model_fallback_enabled is False
    assert os.environ["AGENT_LLM_GATEWAY_ENABLED"] == "0"


@pytest.mark.asyncio
async def test_local_ollama_preflight_rejects_unreachable_service_before_generation(monkeypatch):
    import httpx

    class Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, _url):
            request = httpx.Request("GET", "http://127.0.0.1:11434/api/tags")
            raise httpx.ConnectError("offline", request=request)

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    router = SimpleNamespace(
        profiles={"local": SimpleNamespace(provider="ollama", model="qwen3.5:4b")},
        _credentials=lambda _profile: ("http://127.0.0.1:11434", ""),
    )
    with pytest.raises(RuntimeError, match="启动本地 Ollama"):
        await preflight_local_model(router, "local")


@pytest.mark.asyncio
async def test_local_ollama_preflight_rejects_missing_target_model(monkeypatch):
    import httpx

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": "other:latest"}]}

    class Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, _url):
            return Response()

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    router = SimpleNamespace(
        profiles={"local": SimpleNamespace(provider="ollama", model="qwen3.5:4b")},
        _credentials=lambda _profile: ("http://127.0.0.1:11434", ""),
    )
    with pytest.raises(RuntimeError, match="目标模型 qwen3.5:4b 未安装"):
        await preflight_local_model(router, "local")


def test_actual_num_ctx_reads_last_actual_ollama_request():
    events = [
        {"event": "llm_attempt", "stage": "ollama_request_start", "num_ctx": 8192},
        {"event": "llm_attempt", "stage": "ollama_request_start", "num_ctx": 65536},
        {"event": "llm_attempt", "stage": "other", "num_ctx": 1},
    ]
    assert actual_num_ctx(events) == 65536
    assert actual_num_ctx([]) is None


def test_actual_num_predict_counts_include_only_numeric_ollama_requests():
    events = [
        {"event": "llm_attempt", "stage": "ollama_request_start", "num_predict": 8192},
        {"event": "llm_attempt", "stage": "ollama_request_start", "num_predict": 2048},
        {"event": "llm_attempt", "stage": "ollama_request_start", "num_predict": True},
        {"event": "llm_attempt", "stage": "other", "num_predict": 1},
    ]

    assert actual_num_predict_counts(events) == {"2048": 1, "8192": 1}
    assert actual_num_predict_counts([]) == {}


@pytest.mark.parametrize(
    ("error", "reason"),
    [(RuntimeError("failed"), "exception"), (KeyboardInterrupt(), "interrupted")],
)
def test_termination_persists_completed_turn_count_and_active_turn(tmp_path, error, reason):
    report = {"cases": [{"case": "first", "turns": [{"turn": 1}, {"turn": 2}]},
                        {"case": "second", "turns": []}]}

    persist_termination(
        tmp_path, report, error, active_case="second", active_turn=1,
        source_snapshot_valid=True,
    )

    saved = __import__("json").loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert saved["termination"] == {
        "reason": reason,
        "exception_type": type(error).__name__,
        "active_case": "second",
        "active_turn": 1,
        "active_turn_state": "in_progress",
        "completed_turns": 2,
        "source_snapshot_valid": True,
    }


def test_suite_has_ten_cases_and_both_complete_and_followup_requests():
    from pathlib import Path

    cases = load_suite(Path(__file__).resolve().parents[2] / "eval/local_acceptance_cases.json")
    assert len(cases) >= 10
    assert sum(len(case["turns"]) == 1 for case in cases) >= 5
    assert sum(len(case["turns"]) > 1 for case in cases) >= 5


def test_suite_rejects_unsafe_output_names(tmp_path):
    path = tmp_path / "suite.json"
    path.write_text('[{"id":"../escape","turns":[{"query":"test"}]}]', encoding="utf-8")
    with pytest.raises(ValueError, match="safe filename"):
        load_suite(path)


def test_source_fingerprint_covers_frontend_sources_lockfile_and_suite(tmp_path):

    root = tmp_path / "repo"
    (root / "web/src").mkdir(parents=True)
    (root / "web").mkdir(exist_ok=True)
    (root / "web/src/App.tsx").write_text("export const value = 1", encoding="utf-8")
    (root / "web/tests/fixtures").mkdir(parents=True)
    (root / "web/tests/fixtures/amap-itinerary.json").write_text("{}", encoding="utf-8")
    (root / "web/index.html").write_text("<title>one</title>", encoding="utf-8")
    (root / "web/vite.config.ts").write_text("export default {}", encoding="utf-8")
    (root / "web/package.json").write_text("{}", encoding="utf-8")
    (root / "web/package-lock.json").write_text("{}", encoding="utf-8")
    suite = root / "cases.json"
    suite.write_text("[]", encoding="utf-8")

    initial = source_hashes(root, suite)
    (root / "web/src/App.tsx").write_text("export const value = 2", encoding="utf-8")
    changed = source_hashes(root, suite)

    assert "web/src/App.tsx" in initial
    assert "web/index.html" in initial
    assert "web/vite.config.ts" in initial
    assert "web/package.json" in initial
    assert "web/tests/fixtures/amap-itinerary.json" in initial
    assert "web/package-lock.json" in initial
    assert initial != changed


@pytest.mark.parametrize("relative_path", [
    "tests/test_case.py",
    "tests/browser/rednote_session.test.cjs",
    "web/tests/journey-research.browser.cjs",
    "web/tests/browser.test.mjs",
    "web/src/lib/ui.test.mjs",
])
def test_source_fingerprint_covers_test_scripts_and_detects_changes(tmp_path, relative_path):
    root = tmp_path / "repo"
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("test input = 1", encoding="utf-8")
    suite = root / "cases.json"
    suite.write_text("[]", encoding="utf-8")

    initial = source_hashes(root, suite)
    path.write_text("test input = 2", encoding="utf-8")

    assert relative_path in initial
    assert source_hashes(root, suite) != initial


def test_evaluation_refuses_to_reuse_nonempty_output_directory(tmp_path):
    output = tmp_path / "previous-run"
    output.mkdir()
    (output / "summary.json").write_text("{}", encoding="utf-8")

    with pytest.raises(FileExistsError, match="新的目录"):
        prepare_output_directory(output)


def test_evaluation_accepts_new_or_empty_output_directory(tmp_path):
    output = tmp_path / "new-run"

    prepare_output_directory(output)

    assert output.is_dir() and list(output.iterdir()) == []


@pytest.mark.parametrize(("requested", "title", "passes"), [
    ("熊猫基地", "成都大熊猫繁育研究基地", True),
    ("人民公园", "成都人民公园", True),
    ("城墙", "西安城墙", True),
    ("兵马俑", "秦始皇兵马俑博物馆", True),
    ("外滩", "外滩夜景", True),
    ("孤山", "孤山路Citywalk（最美转角→西泠印社）", False),
    ("熊猫基地", "熊猫基地入口", False),
])
def test_gate_accepts_official_names_but_not_roads_or_entrances(requested, title, passes):
    result = {"status": "submitted", "itinerary": {
        "request_summary": {},
        "days": [{"items": [{"title": title, "kind": "activity"}]}],
    }}
    failures = check_turn(result, {"required_places": [requested]}, [])
    assert (failures == []) is passes


def _complete_trip(status="loop_detected", issues=()):
    return {
        "status": status,
        "issues": list(issues),
        "itinerary": {
            "request_summary": {"start_date": "2026-10-28", "end_date": "2026-10-29"},
            "days": [
                {"date": "2026-10-28", "items": [{"title": "拙政园", "kind": "activity"}]},
                {"date": "2026-10-29", "items": [{"title": "平江路", "kind": "activity"}]},
            ],
        },
    }


def test_guard_cut_is_reported_separately_and_still_deliverable_when_complete():
    result = _complete_trip()
    result["itinerary"]["answer"] = "苏州两日游，活动开放信息仍待确认。"
    result["itinerary"]["request_summary"].update(destination="苏州", travelers=2)
    for day in result["itinerary"]["days"]:
        day["items"][0].update(time_slot="09:00-11:00", duration_min=120, tips="按行程安排游览，实时开放信息待确认。",
                               source={"kind": "knowledge"})
        day["items"].append({"title": "午餐", "kind": "meal", "time_slot": "11:30-12:10", "duration_min": 40,
                             "tips": "就近用餐，餐厅与价格待确认。", "source": {"kind": "inference"}})
    assert check_turn(result, {}, []) == ["run_status:loop_detected"]
    flow = quality_report(result, {}, [_OUTPUT_VALIDATED])["flow"]
    assert flow["ended_by_guard"] is True
    assert flow["recovered_after_guard"] is True
    assert flow["flow_passed"] is False
    quality = quality_report(result, {}, [_OUTPUT_VALIDATED])
    assert quality["classification"] == "recovered_after_guard"
    assert quality["content"]["transport_delivery_ready"] is True
    # 守卫中断仍由 ended_by_guard 单独可见；内容完整、失败已标为待确认时属于
    # 可交付，交给内容检查兜底，而不是因为"过程不干净"一票否决。
    assert quality_gate_pass({"expected": {}, "quality": quality}) is True


@pytest.mark.parametrize("mutate", [
    lambda r: r["itinerary"]["request_summary"].pop("start_date"),
    lambda r: r["itinerary"]["request_summary"].update(start_date="bad"),
    lambda r: r["itinerary"].update(request_summary={"start_date": "2026-11-28", "end_date": "2026-11-29"}),
    lambda r: r["itinerary"]["days"][1].update(items=[{}]),
    lambda r: r["itinerary"]["days"][1].update(items=[{"title": "", "kind": "activity"}]),
    lambda r: r["itinerary"]["days"][1].update(items=[{"title": "休息", "kind": "activity"}]),
    lambda r: r.pop("issues"),                                      # issue list missing
    lambda r: r.update(issues=["day_too_long: 共 900 分钟"]),        # validation issues
    lambda r: r["itinerary"].pop("days"),                           # no days
    lambda r: r["itinerary"].update(days=[]),                       # empty days
    lambda r: r["itinerary"]["days"][1].update(items=[]),           # a day left empty
    lambda r: r["itinerary"]["days"][1].update(items=[{"title": "午餐", "kind": "meal"}]),
    lambda r: r["itinerary"]["days"][1].update(date="第2天"),        # unparsable date
    lambda r: r["itinerary"]["days"][1].update(date="2026-11-01"),   # gap in dates
    lambda r: r["itinerary"]["request_summary"].update(end_date="2026-10-30"),  # span mismatch
])
def test_guard_cut_without_a_structurally_complete_trip_is_a_failure(mutate):
    result = _complete_trip()
    mutate(result)
    quality = quality_report(result, {}, [])
    assert quality["classification"] == "failed"
    assert quality["flow"]["recovered_after_guard"] is False


def test_coverage_counts_an_official_name_as_the_requested_alias():
    result = {"status": "submitted", "itinerary": {
        "map_places": [{"name": "成都大熊猫繁育研究基地", "query_name": "熊猫基地"}],
    }}
    quality = quality_report(result, {"required_places": ["熊猫基地"]}, [])
    assert quality["content"]["requested_places_resolved"] == 1


def test_checks_do_not_treat_failed_source_as_successful_evidence():
    result = {"status": "submitted", "itinerary": {"request_summary": {"destination": "杭州"}}}
    events = [{"event": "tool_call", "name": "rail__get-tickets"},
              {"event": "tool_result", "name": "rail__get-tickets", "ok": False}]
    # Coverage means attempted, not verified. Source failures remain recorded separately.
    assert check_turn(result, {"destination": "杭州", "tools": ["rail__"]}, events) == []
    assert check_turn(result, {"destination": "上海"}, events) == ["request_mismatch:destination:'杭州'!='上海'"]
    quality = quality_report(result, {"destination": "杭州", "tools": ["rail__"]}, events)
    assert quality["flow"]["flow_passed"] is True
    assert quality["content"]["rail_directions_required"] is None
    assert quality["classification"] == "partial_verified"


def test_quality_report_does_not_call_zero_denominator_complete_when_data_is_missing():
    result = {"status": "submitted", "itinerary": {"request_summary": {}, "days": []}}
    quality = quality_report(result, {"tools": ["weather_forecast"]}, [])
    assert quality["content"]["weather_days_required"] is None
    assert quality["classification"] == "partial_verified"


def test_quality_report_does_not_call_an_over_budget_plan_complete():
    result = {"status": "submitted", "itinerary": {
        "request_summary": {"budget_cny": 1000},
        "budget_estimate": {"total_cny": 1200},
        "days": [],
    }}

    quality = quality_report(result, {}, [])

    assert quality["content"]["budget_overage_cny"] == 200
    assert quality["classification"] == "partial_verified"


def test_quality_report_requires_a_budget_estimate_when_a_limit_was_requested():
    result = _required_place_quality_case(place_ids=["map-west-lake"])
    result["itinerary"]["request_summary"]["budget_cny"] = 1000

    quality = quality_report(
        result,
        {"budget_cny": 1000, "required_places": ["西湖"]},
        [],
    )

    assert quality["content"]["budget_overage_cny"] is None
    assert quality["classification"] == "partial_verified"


def test_quality_report_keeps_an_under_budget_estimate_complete():
    result = _required_place_quality_case(place_ids=["map-west-lake"])
    result["itinerary"]["request_summary"]["budget_cny"] = 1000
    result["itinerary"]["budget_estimate"] = {
        "total_cny": 900,
        "breakdown": [
            {"item": "交通", "amount_cny": 500},
            {"item": "门票", "amount_cny": 400},
        ],
    }

    quality = quality_report(
        result,
        {"budget_cny": 1000, "required_places": ["西湖"]},
        [_OUTPUT_VALIDATED],
    )

    assert quality["content"]["budget_overage_cny"] == 0
    assert quality["classification"] == "complete_verified"


def test_failed_final_validation_cannot_be_reported_as_complete_or_deliverable():
    result = _required_place_quality_case(place_ids=["map-west-lake"])
    failed = {"event": "output_validated", "schema_ok": False, "issues": ["route_coverage: missing route"]}
    quality = quality_report(result, {}, [failed])
    assert "final_output_validated" in quality["content"]["gate_failures"]
    assert quality["classification"] != "complete_verified"
    assert not quality_gate_pass({"status": "submitted", "quality": quality})
    assert not quality_gate_pass({"status": "submitted", "quality": {**quality, "classification": "complete_verified"}})
    recovered = quality_report(result, {}, [failed, {"event": "output_validated", "schema_ok": True, "issues": []}])
    assert recovered["content"]["final_output_validated"] is True


@pytest.mark.parametrize("events", [
    [],
    [{"event": "output_validated"}],
    [{"event": "output_validated", "schema_ok": True}],
    [{"event": "output_validated", "schema_ok": True, "issues": None}],
    [{"event": "output_validated", "schema_ok": True, "issues": []},
     {"event": "output_validated", "schema_ok": False, "issues": ["day_too_long"]}],
])
def test_itinerary_without_explicit_final_validation_cannot_pass(events):
    result = _required_place_quality_case(place_ids=["map-west-lake"])

    quality = quality_report(result, {}, events)

    assert quality["content"]["final_output_validated"] is False
    assert "final_output_validated" in quality["content"]["gate_failures"]
    assert not quality_gate_pass({"status": "submitted", "quality": quality})


@pytest.mark.parametrize("validation_run_id,validated", [(None, False), ("old-run", False), ("current-run", True)])
def test_validation_event_must_match_the_run_when_run_identity_is_available(validation_run_id, validated):
    result = _required_place_quality_case(place_ids=["map-west-lake"])
    result["run_id"] = "current-run"
    event = {**_OUTPUT_VALIDATED, "run_id": validation_run_id}

    quality = quality_report(result, {}, [event])

    assert quality["content"]["final_output_validated"] is validated


@pytest.mark.parametrize("events", [
    [], [{"event": "output_validated", "schema_ok": True, "issues": []}],
])
def test_timeout_without_itinerary_is_never_validated(events):
    quality = quality_report({"status": "timeout"}, {}, events)

    assert quality["content"]["final_output_validated"] is False
    assert quality["classification"] == "failed"


def test_clarification_without_itinerary_does_not_claim_validation_but_is_deliverable():
    result = {"status": "finished", "answer": "请问从哪里出发？"}
    expected = {"clarify": True}
    quality = quality_report(result, expected, [])

    assert quality["content"]["final_output_validated"] is False
    assert quality["classification"] == "needs_information"
    assert quality_gate_pass({
        "status": "finished", "expected": expected, "quality": quality,
        "failures": check_turn(result, expected, []),
    })


@pytest.mark.parametrize("repair_code", ["REPAIR_TIMEOUT", "REPAIR_NO_PROGRESS", "REPAIR_LIMIT"])
def test_quality_diagnostics_keep_actual_repair_stop_and_residual_errors(repair_code):
    events = [
        {"event": "tool_result", "name": "local__submit_answer", "ok": False,
         "error_code": "ITINERARY_INVALID"},
        {"event": "guard_trigger", "kind": "repair", "code": repair_code},
        {"event": "run_end", "status": "timeout", "stop_reason": "time_budget", "repair_attempts": 1},
    ]
    messages = [{"role": "tool", "content": json.dumps({
        "ok": True, "tool": "local__submit_answer", "data": {
            "accepted": False, "field_errors": [
                {"code": "day_too_long", "path": "days[0]", "message": "private fixture detail"},
                {"code": "day_too_long", "path": "days[1]"},
            ],
        },
    })}]

    quality = quality_report({"status": "timeout"}, {}, events, messages=messages)

    assert quality["diagnostics"] == {
        "stop_reason": "time_budget", "repair_stop_reason": repair_code,
        "last_repair_code": repair_code, "last_error_code": "ITINERARY_INVALID",
        "repair_attempts": 1, "residual_error_codes": ["day_too_long"],
    }
    assert "private fixture detail" not in json.dumps(quality)


def test_old_timeout_before_repair_limit_is_not_reported_as_attempt_exhaustion():
    events = [
        {"event": "guard_trigger", "kind": "repair", "code": "ITINERARY_INVALID"},
        {"event": "guard_trigger", "kind": "timeout"},
        {"event": "guard_trigger", "kind": "repair", "code": "REPAIR_LIMIT"},
        {"event": "run_end", "status": "timeout", "stop_reason": "time_budget"},
    ]
    quality = quality_report({"status": "timeout", "issues": ["day_too_long: 780 minutes"]}, {}, events)

    assert quality["diagnostics"]["repair_stop_reason"] == "timeout"
    assert quality["diagnostics"]["last_repair_code"] == "REPAIR_LIMIT"
    assert quality["diagnostics"]["residual_error_codes"] == ["day_too_long"]
    assert quality["diagnostics"]["repair_attempts"] is None


def test_quality_diagnostics_do_not_invent_unrecorded_errors_or_attempts():
    quality = quality_report({"status": "timeout"}, {}, [])

    assert quality["diagnostics"] == {
        "stop_reason": None, "repair_stop_reason": None, "last_repair_code": None,
        "last_error_code": None, "repair_attempts": None, "residual_error_codes": [],
    }


def test_upstream_server_failure_is_not_reported_as_an_itinerary_failure():
    from scripts.evaluation.evaluate_travel_prompts import (
        GRADE_PROVIDER_UNAVAILABLE,
        quality_grade,
        quality_grade_reason,
    )

    quality = quality_report({"status": "failed"}, {}, [{
        "event": "run_end", "status": "failed", "error_stage": "llm_service",
        "error_code": "APIStatusError", "error_status": 503,
    }])

    assert quality["classification"] == "provider_unavailable"
    assert quality["content"]["final_output_validated"] is False
    entry = {"status": "failed", "quality": quality}
    assert quality_grade(entry) == GRADE_PROVIDER_UNAVAILABLE
    assert "HTTP 503" in quality_grade_reason(entry)


def test_successful_repair_does_not_keep_prior_field_errors_as_residual():
    messages = [{"role": "tool", "content": json.dumps(envelope)} for envelope in [
        {"tool": "local__submit_answer", "ok": True,
         "data": {"accepted": False, "field_errors": [{"code": "day_too_long"}]}},
        {"tool": "local__revise_answer", "ok": True, "data": {"accepted": True}},
    ]]
    result = _required_place_quality_case(place_ids=["map-west-lake"])

    quality = quality_report(result, {}, [_OUTPUT_VALIDATED], messages=messages)

    assert quality["diagnostics"]["residual_error_codes"] == []


def test_quality_report_requires_valid_budget_breakdown_when_a_budget_was_requested():
    result = _required_place_quality_case(place_ids=["map-west-lake"])
    result["itinerary"]["request_summary"]["budget_cny"] = 1000
    result["itinerary"]["budget_estimate"] = {"total_cny": 900, "breakdown": []}

    quality = quality_report(
        result,
        {"budget_cny": 1000, "required_places": ["西湖"]},
        [],
    )

    assert quality["content"]["budget_breakdown_valid"] is False
    assert quality["classification"] == "partial_verified"


def test_quality_report_rejects_budget_total_that_does_not_match_breakdown():
    result = _required_place_quality_case(place_ids=["map-west-lake"])
    result["itinerary"]["request_summary"]["budget_cny"] = 1000
    result["itinerary"]["budget_estimate"] = {
        "total_cny": 900,
        "breakdown": [
            {"item": "交通", "amount_cny": 500},
            {"item": "门票", "amount_cny": 399},
        ],
    }

    quality = quality_report(
        result,
        {"budget_cny": 1000, "required_places": ["西湖"]},
        [],
    )

    assert quality["content"]["budget_breakdown_valid"] is False
    assert quality["classification"] == "partial_verified"


def test_quality_report_rejects_budget_breakdown_off_by_one_cent():
    result = _required_place_quality_case(place_ids=["map-west-lake"])
    result["itinerary"]["request_summary"]["budget_cny"] = 1000
    result["itinerary"]["budget_estimate"] = {
        "total_cny": 900,
        "breakdown": [
            {"item": "交通", "amount_cny": 500},
            {"item": "门票", "amount_cny": 399.99},
        ],
    }

    quality = quality_report(
        result,
        {"budget_cny": 1000, "required_places": ["西湖"]},
        [],
    )

    assert quality["content"]["budget_breakdown_valid"] is False
    assert quality["classification"] == "partial_verified"


def test_quality_report_accepts_disclosed_unpriced_lines_when_known_subtotal_matches():
    result = _required_place_quality_case(place_ids=["map-west-lake"])
    result["itinerary"]["request_summary"]["budget_cny"] = 1000
    result["itinerary"]["budget_estimate"] = {
        "total_cny": 900,
        "unpriced_count": 1,
        "breakdown": [
            {"item": "交通", "amount_cny": 500},
            {"item": "门票", "amount_cny": 400},
            {"item": "住宿", "amount_cny": None},
        ],
    }

    quality = quality_report(result, {"budget_cny": 1000, "required_places": ["西湖"]}, [], [])

    assert quality["content"]["budget_breakdown_valid"] is True
    assert quality["content"]["budget_unpriced_count"] == 1


@pytest.mark.parametrize("budget_estimate", [
    [],
    {"total_cny": -0.004, "breakdown": [{"item": "总额", "amount_cny": 0}]},
    {"total_cny": 10 ** 1000, "breakdown": [{"item": "总额", "amount_cny": 10 ** 1000}]},
])
def test_quality_report_handles_malformed_or_unrepresentable_budget_values(budget_estimate):
    result = _required_place_quality_case(place_ids=["map-west-lake"])
    result["itinerary"]["request_summary"]["budget_cny"] = 1000
    result["itinerary"]["budget_estimate"] = budget_estimate

    quality = quality_report(
        result,
        {"budget_cny": 1000, "required_places": ["西湖"]},
        [],
    )

    assert quality["content"]["budget_breakdown_valid"] is False
    assert quality["classification"] == "partial_verified"


def test_evaluator_does_not_count_arrival_or_intercity_items_as_sights():
    result = _required_place_quality_case(place_ids=["map-west-lake"])
    result["itinerary"]["days"][0]["items"].extend([
        {"title": "抵达杭州东站", "kind": "arrival"},
        {"title": "杭州东站换乘", "kind": "transit"},
        {"title": "前往上海", "kind": "rail"},
        {"title": "离开车站", "kind": "departure"},
        {"title": "飞机到达", "kind": "flight"},
    ])

    quality = quality_report(
        result,
        {"daily_attractions_min": 2, "daily_attractions_max": 3},
        [],
    )

    assert quality["content"]["daily_attraction_counts"] == [1]
    assert quality["content"]["daily_attraction_count_issues"] == 1
    assert quality["classification"] == "partial_verified"


def test_replacing_a_day_with_rest_cannot_pass_requested_attraction_count():
    result = {"status": "submitted", "itinerary": {"days": [
        {"items": [{"title": "西湖"}, {"title": "孤山"}]},
        {"items": [{"title": "自由活动/休息", "kind": "rest"}]},
    ]}}

    quality = quality_report(result, {"daily_attractions_min": 2, "daily_attractions_max": 3}, [])

    assert quality["content"]["daily_attraction_counts"] == [2, 0]
    assert quality["content"]["daily_attraction_count_issues"] == 1
    assert quality["classification"] == "partial_verified"


def test_disclosed_excess_sights_still_fail_an_explicit_daily_maximum():
    result = {"status": "submitted", "itinerary": {"answer": "超过推荐上限1个。",
        "days": [{"date": "2026-11-21", "items": [{"title": name} for name in ("西湖", "孤山", "白堤", "郭庄")]}],
        "advisories": [{"code": "daily_sights_exceeded", "date": "2026-11-21", "actual": 4,
                        "recommended_max": 3, "excess": 1, "message": "超过推荐上限1个。"}],
    }}
    expected = {"daily_attractions_min": 2, "daily_attractions_max": 3}
    messages = [{"role": "user", "content": "每天只安排2至3个景点。"}]
    assert quality_report(result, expected, [])["content"]["daily_attraction_count_issues"] == 0
    quality = quality_report(result, expected, [], messages=messages)
    assert quality["content"]["daily_attraction_count_issues"] == 1
    assert "no_attraction_count_issues" in quality["content"]["gate_failures"]


def test_walking_cap_cannot_be_complete_without_a_full_daily_distance_check():
    result = {"status": "submitted", "itinerary": {"days": []}}

    quality = quality_report(result, {"walking_limit_km": 4}, [])

    assert quality["content"]["walking_limit_status"] == "pending"
    assert quality["classification"] == "partial_verified"


def _walking_quality_case(*, distance_m=3999):
    from agent.itinerary.walking import build_daily_walking_coverage
    from agent.schemas import Itinerary

    west_lake = {
        "id": "place-west-lake",
        "name": "西湖",
        "query_name": "西湖",
        "geo": {"lng": 120.140501, "lat": 30.250501},
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-west"},
    }
    entrance = {
        "id": "place-entrance",
        "name": "西湖入口",
        "query_name": "西湖入口",
        "geo": {"lng": 120.140001, "lat": 30.250001},
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-entrance"},
    }
    exit_place = {
        "id": "place-exit",
        "name": "西湖出口",
        "query_name": "西湖出口",
        "geo": {"lng": 120.140901, "lat": 30.250901},
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-exit"},
    }
    hotel = {
        "id": "place-hotel",
        "name": "西湖酒店",
        "query_name": "西湖酒店",
        "geo": {"lng": 120.139901, "lat": 30.249901},
        "source": {"kind": "inference"},
    }
    messages = []
    geocode_calls = []
    for place in (west_lake, entrance, exit_place, hotel):
        evidence_id = place["source"].get("evidence_id") or f'geo-{place["id"]}'
        poi_id = f'poi-{place["id"]}'
        place["poi_id"] = poi_id
        place["source"] = {
            "kind": "tool", "tool": "data__amap_geocode",
            "evidence_id": evidence_id,
        }
        place_type = "住宿服务" if place is hotel else "风景名胜区"
        geocode_calls.append({
            "id": evidence_id, "type": "function", "function": {
                "name": "data__amap_geocode",
                "arguments": json.dumps({
                    "address": place["query_name"], "city": "杭州",
                }, ensure_ascii=False),
            },
        })
        messages.append({
            "role": "tool", "tool_call_id": evidence_id,
            "content": json.dumps({
                "ok": True, "tool": "data__amap_geocode", "data": {
                    "name": place["name"],
                    "location": f'{place["geo"]["lng"]},{place["geo"]["lat"]}',
                    "id": poi_id, "type": place_type, "level": place_type,
                    "formatted_address": "杭州市",
                },
            }, ensure_ascii=False),
        })
    messages.insert(0, {
        "role": "assistant", "content": "", "tool_calls": geocode_calls,
    })
    raw = {
        "answer": "离线测试行程",
        "request_summary": {
            "origin": "上海", "destination": "杭州",
            "start_date": "2026-10-27", "end_date": "2026-10-27",
        },
        "days": [{"date": "2026-10-27", "items": [
            {
                "time_slot": "08:00-08:50", "title": "入住西湖酒店", "kind": "hotel",
                "place_ids": [hotel["id"]], "source": {"kind": "inference"},
            },
            {
                "time_slot": "09:00-18:00", "title": "西湖", "kind": "attraction",
                "place_ids": [west_lake["id"]], "source": {"kind": "inference"},
            },
            {
                "time_slot": "20:00-21:00", "title": "返回西湖酒店", "kind": "hotel",
                "place_ids": [hotel["id"]], "source": {"kind": "inference"},
            },
        ]}],
        "map_places": [west_lake, entrance, exit_place, hotel],
        "transport": [],
    }
    route_rows = [
        ("hotel-to-lake", hotel, west_lake, 100),
        ("map-route-1", entrance, exit_place, distance_m - 200),
        ("lake-to-hotel", west_lake, hotel, 100),
    ]
    raw["transport"] = [
        {
            "mode": "walking", "from_name": start["name"], "to_name": end["name"],
            "from_place_id": start["id"], "to_place_id": end["id"],
            "distance_km": segment_distance / 1000, "duration_min": 1, "day_index": 0,
            "source": {
                "kind": "tool", "tool": "data__amap_route", "evidence_id": call_id,
                "note": f"查询返回 {segment_distance} 米",
            },
        }
        for call_id, start, end, segment_distance in route_rows
    ]
    calls = []
    for call_id, start, end, segment_distance in route_rows:
        calls.append({
            "id": call_id, "type": "function", "function": {
                "name": "data__amap_route",
                "arguments": json.dumps({
                    "origin": f'{start["geo"]["lng"]},{start["geo"]["lat"]}',
                    "destination": f'{end["geo"]["lng"]},{end["geo"]["lat"]}',
                    "mode": "walking", "city": "杭州",
                }),
            },
        })
        messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps({
            "ok": True, "tool": "data__amap_route", "data": {
                "mode": "walking", "routes": [{
                    "distance_m": str(segment_distance), "duration_s": "60",
                }],
            },
        })})
    messages.insert(1, {"role": "assistant", "content": "", "tool_calls": calls})
    itinerary = Itinerary.model_validate(raw)
    itinerary.walking_coverage = build_daily_walking_coverage(itinerary, messages, limit_m=4000)
    return {"status": "submitted", "itinerary": itinerary.model_dump(mode="json")}, messages


def test_walking_quality_requires_current_daily_ledger_and_exact_within_limit_status():
    result, messages = _walking_quality_case()
    complete = quality_report(result, {"walking_limit_km": 4}, [_OUTPUT_VALIDATED], messages=messages)
    assert complete["content"]["walking_limit_status"] == "within_limit"
    assert complete["classification"] == "complete_verified"

    exceeded_result, exceeded_messages = _walking_quality_case(distance_m=4001)
    exceeded_result["itinerary"]["walking_coverage"][0]["status"] = "exceeded"
    exceeded = quality_report(
        exceeded_result,
        {"walking_limit_km": 4},
        [_OUTPUT_VALIDATED],
        messages=exceeded_messages,
    )
    assert exceeded["content"]["walking_limit_status"] == "exceeded"
    assert exceeded["classification"] == "partial_verified"


def test_walking_excess_requires_notice_and_complete_ledger():
    result, messages = _walking_quality_case(distance_m=4001)
    itinerary = result["itinerary"]
    day = itinerary["walking_coverage"][0]
    itinerary["unconfirmed"] = [
        f"步行上限已超出：{day['date']}已核验至少4.001公里，超过每日建议4公里至少0.001公里。"
    ]
    itinerary["answer"] += itinerary["unconfirmed"][0]
    quality = quality_report(result, {"walking_limit_km": 4}, [], messages=messages)
    assert quality["content"]["walking_limit_status"] == "exceeded"
    assert "walking_within_limit" not in quality["content"]["gate_failures"]
    strict_messages = [*messages, {"role": "user", "content": "每天步行不超过4公里。"}]
    strict = quality_report(result, {"walking_limit_km": 4}, [], messages=strict_messages)
    assert "walking_within_limit" in strict["content"]["gate_failures"]
    itinerary["answer"] = ""
    quality = quality_report(result, {"walking_limit_km": 4}, [], messages=messages)
    assert "walking_within_limit" in quality["content"]["gate_failures"]


@pytest.mark.parametrize("mutation", [
    "empty_messages", "wrong_evidence_id", "duplicate_result", "wrong_mode",
    "wrong_call_id", "duplicate_call", "wrong_route_index", "lying_distance",
    "wrong_limit", "pending_segment", "missing_day",
])
def test_walking_quality_rejects_incomplete_or_inconsistent_ledger(mutation):
    result, messages = _walking_quality_case()
    coverage = result["itinerary"]["walking_coverage"][0]
    if mutation == "empty_messages":
        messages = []
    elif mutation == "wrong_evidence_id":
        coverage["segments"][0]["evidence_id"] = "fabricated-id"
    elif mutation == "duplicate_result":
        messages.append(deepcopy(messages[-1]))
    elif mutation == "wrong_call_id":
        messages[0]["tool_calls"][0]["id"] = "wrong-route-id"
    elif mutation == "duplicate_call":
        messages[0]["tool_calls"].append(deepcopy(messages[0]["tool_calls"][0]))
    elif mutation == "wrong_mode":
        call = messages[0]["tool_calls"][0]
        call["function"]["arguments"] = json.dumps({
            "origin": "120.140001,30.250001", "destination": "120.140901,30.250901",
            "mode": "driving", "city": "杭州",
        })
        messages[1]["content"] = json.dumps({
            "ok": True, "tool": "data__amap_route", "data": {
                "mode": "driving", "routes": [{"distance_m": "3999", "duration_s": "3600"}],
            },
        })
    elif mutation == "wrong_route_index":
        coverage["segments"][0]["route_index"] = 1
    elif mutation == "lying_distance":
        coverage["segments"][0]["distance_m"] = 3500
        coverage["known_distance_m"] = 3500
    elif mutation == "missing_day":
        result["itinerary"]["walking_coverage"] = []
    elif mutation == "wrong_limit":
        coverage["limit_m"] = 3500
    elif mutation == "pending_segment":
        coverage["missing_segment_ids"] = ["segment-missing"]

    quality = quality_report(result, {"walking_limit_km": 4}, [], messages=messages)

    assert quality["content"]["walking_limit_status"] == "pending"
    assert quality["classification"] == "partial_verified"


def test_constraint_failure_remains_a_gate_even_without_expected_metadata():
    result = {"status": "submitted", "issues": ["constraint_unverified: walking_limit"], "itinerary": {"days": []}}

    quality = quality_report(result, {}, [])

    assert quality["content"]["constraint_issue_count"] == 1
    assert quality["classification"] == "partial_verified"


def test_unverified_route_facts_prevent_complete_classification_with_full_transport_coverage():
    route_issues = [f"route_fact_unverified: transport[{index}]" for index in range(7)]
    result = {
        "status": "submitted",
        "issues": route_issues,
        "itinerary": {
            "days": [],
            "transport_coverage": [{"status": "verified"} for _ in range(5)],
        },
    }

    quality = quality_report(result, {}, [])

    assert quality["content"]["transport_legs_verified"] == 5
    assert quality["content"]["transport_legs_required"] == 5
    assert quality["content"]["route_fact_issue_count"] == len(route_issues)
    assert quality["classification"] == "partial_verified"


def test_route_fact_issue_does_not_upgrade_a_missing_itinerary_from_failed():
    result = {"status": "submitted", "issues": ["route_fact_unverified: transport[0]"]}

    quality = quality_report(result, {}, [])

    assert quality["content"]["route_fact_issue_count"] == 1
    assert quality["classification"] == "failed"


def test_request_mismatch_cannot_be_classified_complete_without_fixture_expectations():
    result = {"status": "submitted", "issues": ["request_mismatch: place: 孤山"],
              "itinerary": {"days": []}}
    quality = quality_report(result, {}, [])
    assert quality["content"]["request_issue_count"] == 1
    assert quality["classification"] == "partial_verified"


def test_flow_failure_cannot_be_classified_complete():
    result = {"status": "submitted", "itinerary": {"days": []}}
    events = [{"event": "model_fallback"}]
    quality = quality_report(result, {}, events)
    assert quality["flow"]["flow_passed"] is False
    assert quality["classification"] == "partial_verified"


def test_source_conditions_do_not_mislabel_search_adapter_failures_as_expired_login():
    events = [
        {"event": "tool_result", "name": "rednote__search_notes", "ok": False,
         "error_code": "REDNOTE_RESULTS_UNAVAILABLE"},
        {"event": "tool_result", "name": "rednote__search_notes", "ok": False,
         "error_code": "REDNOTE_AUTH_REQUIRED"},
        {"event": "tool_result", "name": "local__submit_answer", "ok": False,
         "error_code": "ITINERARY_INVALID"},
    ]
    quality = quality_report({"status": "submitted", "itinerary": {"days": []}}, {}, events)
    assert quality["flow"]["source_condition_counts"] == {
        "needs_review": 1,
        "auth_required": 1,
    }
    assert quality["flow"]["failed_tool_count"] == 2


def test_quality_report_excludes_same_place_segments_from_route_denominator():
    result = {
        "status": "submitted",
        "itinerary": {
            "request_summary": {},
            "days": [],
            "transport_coverage": [
                {"status": "verified"},
                {"status": "not_required"},
                {"status": "deferred"},
            ],
        },
    }

    quality = quality_report(result, {}, [])

    assert quality["content"]["transport_legs_verified"] == 1
    assert quality["content"]["transport_legs_required"] == 2
    assert quality["content"]["transport_legs_not_required"] == 1
    assert quality["classification"] == "partial_verified"


def test_quality_report_keeps_map_and_intercity_diagnostics_aggregate_only():
    result = {
        "status": "submitted",
        "itinerary": {
            "request_summary": {"origin": "苏州", "destination": "上海"},
            "days": [{"items": [{"title": "西湖", "place_ids": []}]}],
            "map_places": [],
            "map_pending": ["西湖"],
            "transport_coverage": [
                {"kind": "intercity", "status": "pending", "from_name": "上海虹桥站", "to_name": "苏州站"},
                {"kind": "intercity", "status": "pending", "evidence_id": "rail-evidence"},
            ],
        },
    }
    events = [{
        "event": "run_progress",
        "diagnostic_kind": "map_completion",
        "geocode_calls": 3,
        "geocode_deferred_calls": 1,
        "geocode_success_results": 2,
        "geocode_accepted_evidence": 1,
        "geocode_rejected_by_name_rule": 2,
        "geocode_pending_rejected_by_name_rule": 1,
        "geocode_all_pending_rejected_by_name_rule": 1,
        "geocode_rejected_by_city": "不能写入字符串",
        "route_deferred_calls": 2,
        "map_deferred_calls": 3,
        "pending_with_accepted_geocode_evidence": 1,
        "map_places_attached": 0,
        "raw_query": "必须排除，不进入汇总",
    }]

    quality = quality_report(result, {"origin": "苏州", "destination": "上海", "required_places": ["西湖"]}, events)
    content = quality["content"]

    assert content["requested_places_pending"] == 1
    assert content["requested_places_attached_to_activities"] == 0
    assert content["intercity_pending"] == 2
    assert content["intercity_pending_without_evidence_id"] == 1
    assert content["intercity_city_pair_return_without_evidence_id"] == 1
    assert content["map_completion_diagnostics"] == {
        "geocode_calls": 3,
        "geocode_deferred_calls": 1,
        "geocode_success_results": 2,
        "geocode_accepted_evidence": 1,
        "geocode_rejected_by_name_rule": 2,
        "geocode_pending_rejected_by_name_rule": 1,
        "geocode_all_pending_rejected_by_name_rule": 1,
        "route_deferred_calls": 2,
        "map_deferred_calls": 3,
        "pending_with_accepted_geocode_evidence": 1,
        "map_places_attached": 0,
    }


def test_quality_report_requires_all_requested_rail_directions():
    result = {"status": "submitted", "itinerary": {"request_summary": {}, "days": [], "transport_coverage": []}}
    events = [
        {"event": "tool_call", "name": "rail__get-tickets", "id": "out", "raw_arguments": '{"fromStation":"南京","toStation":"上海","date":"2026-10-24"}'},
        {"event": "tool_result", "name": "rail__get-tickets", "tool_call_id": "out", "ok": True},
    ]
    quality = quality_report(result, {"origin": "南京", "destination": "上海", "start_date": "2026-10-24", "end_date": "2026-10-25", "tools": ["rail__"]}, events)
    assert quality["content"]["rail_directions_with_successful_result"] == 1
    assert quality["content"]["rail_directions_required"] == 2
    assert quality["content"]["selected_rail_legs_with_evidence"] == 0
    assert quality["classification"] == "partial_verified"


@pytest.mark.parametrize("name,query,requested,expected_count", [
    ("西湖文化广场", "西湖文化广场", "西湖", 0),
    ("西湖风景名胜区", "西湖", "西湖", 1),
    ("杭州西湖风景名胜区-苏堤春晓", "苏堤春晓", "西湖", 1),
    ("三评西湖十景碑记", "西湖十景", "西湖", 0),
    ("孤山路", "孤山路", "孤山", 0),
    ("平江路历史街区", "平江路历史街区", "平江路", 1),
    ("", "", "西湖", 0),
])
def test_requested_place_coverage_matches_known_suffixes_without_accepting_arbitrary_substrings(name, query, requested, expected_count):
    result = {"status": "submitted", "itinerary": {
        "map_places": [{"name": name, "query_name": query}],
    }}
    quality = quality_report(result, {"required_places": [requested]}, [])
    assert quality["content"]["requested_places_resolved"] == expected_count


def test_museum_branch_activity_does_not_resolve_or_attach_gushan():
    result = {"status": "submitted", "itinerary": {
        "map_places": [{"id": "museum", "name": "浙江省博物馆(孤山馆区)", "query_name": "浙江省博物馆孤山馆区"}],
        "days": [{"items": [{"title": "浙江省博物馆孤山馆区", "kind": "attraction", "place_ids": ["museum"]}]}],
    }}
    quality = quality_report(result, {"required_places": ["孤山"]}, [])
    assert quality["content"]["requested_places_resolved"] == 0
    assert quality["content"]["requested_places_attached_to_activities"] == 0


def test_duplicate_coverage_rows_from_one_rail_query_count_as_one_direction():
    result = {"status": "submitted", "itinerary": {
        "request_summary": {},
        "days": [],
        "transport_coverage": [
            {"kind": "intercity", "status": "verified", "evidence_id": "out"},
            {"kind": "intercity", "status": "verified", "evidence_id": "out"},
        ],
    }}
    events = [
        {"event": "tool_call", "name": "rail__get-tickets", "call_id": "out",
         "raw_arguments": {"fromStation": "南京", "toStation": "上海", "date": "2026-10-24"}},
        {"event": "tool_result", "name": "rail__get-tickets", "call_id": "out", "ok": True},
    ]

    quality = quality_report(result, {
        "origin": "南京", "destination": "上海", "start_date": "2026-10-24",
        "end_date": "2026-10-25", "tools": ["rail__"],
    }, events)

    assert quality["content"]["rail_directions_with_successful_result"] == 1
    assert quality["content"]["selected_rail_legs_with_evidence"] == 1
    assert quality["classification"] == "partial_verified"


def test_selected_rail_evidence_must_cover_both_expected_directions():
    result = {"status": "submitted", "itinerary": {
        "request_summary": {},
        "days": [],
        "transport_coverage": [
            {"kind": "intercity", "status": "verified", "evidence_id": "out"},
            {"kind": "intercity", "status": "verified", "evidence_id": "back"},
            {"kind": "intercity", "status": "verified", "evidence_id": "back"},
        ],
    }}
    events = [
        {"event": "tool_call", "name": "rail__get-tickets", "call_id": "out",
         "raw_arguments": {"fromStation": "南京", "toStation": "上海", "date": "2026-10-24"}},
        {"event": "tool_result", "name": "rail__get-tickets", "call_id": "out", "ok": True},
        {"event": "tool_call", "name": "rail__get-tickets", "call_id": "back",
         "raw_arguments": {"fromStation": "上海", "toStation": "南京", "date": "2026-10-25"}},
        {"event": "tool_result", "name": "rail__get-tickets", "call_id": "back", "ok": True},
    ]

    quality = quality_report(result, {
        "origin": "南京", "destination": "上海", "start_date": "2026-10-24",
        "end_date": "2026-10-25", "tools": ["rail__"],
    }, events)

    assert quality["content"]["rail_directions_with_successful_result"] == 2
    assert quality["content"]["selected_rail_legs_with_evidence"] == 2
    assert quality["content"]["selected_rail_legs_required"] == 2


def test_successful_rednote_search_without_body_does_not_pass_content_gate():
    result = {"status": "submitted", "itinerary": {"request_summary": {}, "days": []}}
    events = [
        {"event": "tool_call", "name": "rednote__search_notes", "call_id": "search"},
        {"event": "tool_result", "name": "rednote__search_notes", "call_id": "search", "ok": True},
    ]
    quality = quality_report(result, {"tools": ["search_notes"]}, events)
    assert quality["flow"]["flow_passed"] is True
    assert quality["content"]["nonempty_note_bodies"] == 0
    assert quality["classification"] == "partial_verified"


@pytest.mark.parametrize("body_available,expected_count", [(True, 1), (False, 0), (None, 0)])
def test_quality_report_does_not_trust_body_trace_without_search_identity(body_available, expected_count):
    result = {"status": "submitted", "itinerary": {"request_summary": {}, "days": []}}
    events = [
        {"event": "tool_call", "name": "rednote__search_notes", "call_id": "search"},
        {"event": "tool_result", "name": "rednote__search_notes", "call_id": "search", "ok": True},
        {"event": "tool_call", "name": "rednote__get_note_content", "call_id": "body"},
        {"event": "tool_result", "name": "rednote__get_note_content", "call_id": "body", "ok": True, "result_chars": 1250, "body_available": body_available},
    ]

    quality = quality_report(result, {"tools": ["search_notes"]}, events)

    assert quality["content"]["nonempty_note_bodies"] == 0
    assert quality["classification"] == "partial_verified"


def _required_place_quality_case(*, title="西湖", place_ids=None):
    place = {
        "id": "map-west-lake", "name": "西湖风景名胜区", "query_name": "西湖",
        "geo": {"lng": 120.15, "lat": 30.25},
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-west-lake"},
    }
    result = {"status": "submitted", "itinerary": {
        "answer": "离线测试行程",
        "request_summary": {
            "origin": "上海", "destination": "杭州",
            "start_date": "2026-10-27", "end_date": "2026-10-27",
        },
        "days": [{"date": "2026-10-27", "items": [{
            "title": title, "kind": "attraction", "place_ids": place_ids or [],
            "source": {"kind": "inference"},
        }]}],
        "map_places": [place],
    }}
    return result


@pytest.mark.parametrize("title,place_ids,expected_classification", [
    ("西湖", ["map-west-lake"], "complete_verified"),
    ("西湖", [], "partial_verified"),
    ("其他景点", ["map-west-lake"], "partial_verified"),
    ("西湖", ["some-other-map-id"], "partial_verified"),
])
def test_required_place_must_attach_matching_title_to_same_map_place_id(
    title, place_ids, expected_classification,
):
    quality = quality_report(
        _required_place_quality_case(title=title, place_ids=place_ids),
        {"required_places": ["西湖"]},
        [_OUTPUT_VALIDATED],
    )

    assert quality["content"]["requested_places_resolved"] == 1
    assert quality["content"]["requested_places_attached_to_activities"] == int(
        title == "西湖" and "map-west-lake" in place_ids
    )
    assert quality["classification"] == expected_classification


def _transport_quality_case(*, include_transport=True, include_coverage=True):
    from agent.itinerary.schedule import required_transport
    from agent.schemas import Itinerary

    west = {
        "id": "map-west", "name": "西湖", "query_name": "西湖",
        "geo": {"lng": 120.15, "lat": 30.25},
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-west"},
    }
    hill = {
        "id": "map-hill", "name": "孤山", "query_name": "孤山",
        "geo": {"lng": 120.16, "lat": 30.26},
        "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-hill"},
    }
    transport = [{
        "mode": "transit", "from_name": "西湖", "to_name": "孤山",
        "from_place_id": west["id"], "to_place_id": hill["id"],
        "distance_km": 1.2, "duration_min": 15,
        "summary": "路线距离1.2公里，预计15分钟", "day_index": 0,
        "source": {"kind": "tool", "tool": "data__amap_route", "evidence_id": "route-local"},
    }] if include_transport else []
    raw = {
        "answer": "离线测试行程",
        "request_summary": {
            "origin": "上海", "destination": "杭州",
            "start_date": "2026-10-27", "end_date": "2026-10-27",
        },
        "days": [{"date": "2026-10-27", "items": [
            {"title": "西湖", "kind": "attraction", "place_ids": [west["id"]], "source": {"kind": "inference"}},
            {"title": "孤山", "kind": "attraction", "place_ids": [hill["id"]], "source": {"kind": "inference"}},
        ]}],
        "map_places": [west, hill],
        "transport": transport,
    }
    itinerary = Itinerary.model_validate(raw)
    coverage = required_transport(itinerary.model_copy(deep=True))
    if include_coverage:
        for row in coverage:
            row.status = "verified"
            row.evidence_id = "route-local"
        itinerary.transport_coverage = coverage
    result = {"status": "submitted", "itinerary": itinerary.model_dump(mode="json")}
    origin = f'{west["geo"]["lng"]},{west["geo"]["lat"]}'
    destination = f'{hill["geo"]["lng"]},{hill["geo"]["lat"]}'
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "route-local", "type": "function", "function": {
                "name": "data__amap_route", "arguments": json.dumps({
                    "origin": origin, "destination": destination,
                    "mode": "transit", "city": "杭州",
                }),
            },
        }]},
        {"role": "tool", "tool_call_id": "route-local", "content": json.dumps({
            "ok": True, "tool": "data__amap_route", "data": {
                "mode": "transit", "routes": [{"distance_m": "1200", "duration_s": "900"}],
            },
        })},
    ]
    events = [
        {"event": "tool_call", "name": "data__amap_route", "call_id": "route-local"},
        {"event": "tool_result", "name": "data__amap_route", "call_id": "route-local", "ok": True},
    ]
    return result, messages, events


def test_zero_over_zero_transport_coverage_is_not_complete():
    result, messages, events = _transport_quality_case(include_transport=False, include_coverage=False)
    result["itinerary"]["days"][0]["items"] = []

    quality = quality_report(result, {"tools": ["amap_route"]}, events, messages=messages)

    assert quality["content"]["transport_legs_verified"] == 0
    assert quality["content"]["transport_legs_required"] == 0
    assert quality["classification"] == "partial_verified"


def test_missing_local_required_edge_fails_even_if_no_coverage_row_was_emitted():
    result, messages, events = _transport_quality_case(include_transport=False, include_coverage=False)

    quality = quality_report(result, {"tools": ["amap_route"]}, events, messages=messages)

    assert quality["content"]["transport_coverage_closed"] is False
    assert quality["content"]["transport_required_edges"] == 1
    assert quality["classification"] == "partial_verified"


def test_transport_coverage_is_rebuilt_from_unique_route_source_without_saved_ledger():
    result, messages, events = _transport_quality_case(include_coverage=False)

    quality = quality_report(result, {"tools": ["amap_route"]}, [*events, _OUTPUT_VALIDATED], messages=messages)

    assert quality["content"]["transport_required_edges"] == 1
    assert quality["content"]["transport_rebuilt_edges_verified"] == 1
    assert quality["content"]["transport_coverage_closed"] is True
    assert quality["classification"] == "complete_verified"


def test_quality_count_uses_same_poi_identity_as_experience():
    result, messages, events = _transport_quality_case()
    result["itinerary"]["days"][0]["items"][1].update(title="西湖湖滨", place_ids=["map-west"])
    quality = quality_report(result, {}, [*events, _OUTPUT_VALIDATED], messages=messages)
    assert quality["content"]["daily_attraction_counts"] == [1]


def test_known_route_without_duration_is_not_complete_schedule_evidence():
    result, messages, events = _transport_quality_case()
    items = result["itinerary"]["days"][0]["items"]
    items[0]["time_slot"] = "09:00-10:00"
    items[1]["time_slot"] = "11:00-12:00"
    result["itinerary"]["transport"][0]["duration_min"] = None
    messages[-1]["content"] = json.dumps({"ok": True, "tool": "data__amap_route", "data": {
        "mode": "transit", "routes": [{"distance_m": "1200"}]}})
    quality = quality_report(result, {}, [*events, _OUTPUT_VALIDATED], messages=messages)
    assert quality["classification"] == "partial_verified"
    assert quality["content"]["route_schedule_warning_count"] == 1
    assert "route_schedule_evidence" in quality["content"]["gate_failures"]


def test_public_projection_keeps_the_same_verified_transport_evidence():
    from agent.web.projection import _public_value

    result, messages, events = _transport_quality_case()
    evidence_id = "map_f18545419148"  # public-scan: synthetic-fixture
    result["itinerary"]["transport"][0]["source"]["evidence_id"] = evidence_id
    for row in result["itinerary"]["transport_coverage"]:
        row["evidence_id"] = evidence_id
    messages[0]["tool_calls"][0]["id"] = evidence_id
    messages[1]["tool_call_id"] = evidence_id
    for event in events:
        event["call_id"] = evidence_id

    before = quality_report(result, {"tools": ["amap_route"]}, [*events, _OUTPUT_VALIDATED], messages=messages)
    public = _public_value(result)
    after = quality_report(public, {"tools": ["amap_route"]}, [*events, _OUTPUT_VALIDATED], messages=messages)

    assert public["itinerary"]["transport"][0]["source"]["evidence_id"] == evidence_id
    for quality in (before, after):
        assert quality["content"]["transport_required_edges"] == 1
        assert quality["content"]["transport_rebuilt_edges_verified"] == 1
        assert quality["content"]["transport_coverage_closed"] is True
        assert quality["classification"] == "complete_verified"


@pytest.mark.parametrize("reference_key", ["ref", "raw_ref"])
def test_externalized_rail_candidates_are_restored_for_scoring_only(tmp_path, reference_key):
    from scripts.evaluation.evaluate_travel_prompts import (
        _restore_artifact_evidence_in_memory,
    )

    directory = tmp_path / "artifacts"
    directory.mkdir()
    rows = [{"start_train_code": "G248", "start_date": "2026-11-08", "prices": [
        {"seat_name": "二等座", "num": "有", "price": 87},
    ]}]
    artifact = directory / "rail_get-tickets_ab12cd34.txt"
    artifact.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    meta = {reference_key: "artifact://artifacts/rail_get-tickets_ab12cd34.txt"}
    if reference_key == "ref":
        meta["truncated"] = "externalized"
    original = [{"role": "tool", "tool_call_id": "rail-1", "content": json.dumps({
        "ok": True, "tool": "rail__get-tickets", "data": {"summary": "...", "preview": "..."}, "meta": meta,
    })}]

    restored, counts = _restore_artifact_evidence_in_memory(original, tmp_path)
    assert counts["restored_artifact_count"] == 1
    assert json.loads(restored[0]["content"])["data"] == rows
    assert isinstance(json.loads(original[0]["content"])["data"], dict)


@pytest.mark.parametrize("reference", [
    "artifact://artifacts/%2e%2e/rail_get-tickets_ab12cd34.txt",
    "artifact://artifacts/data_amap_route_ab12cd34.txt",
])
def test_rail_artifact_restoration_rejects_unsafe_or_other_tool_reference(tmp_path, reference):
    from scripts.evaluation.evaluate_travel_prompts import (
        _restore_artifact_evidence_in_memory,
    )

    (tmp_path / "artifacts").mkdir()
    messages = [{"role": "tool", "content": json.dumps({
        "ok": True, "tool": "rail__get-tickets", "data": {"summary": "...", "preview": "..."},
        "meta": {"truncated": "externalized", "ref": reference},
    })}]
    restored, counts = _restore_artifact_evidence_in_memory(messages, tmp_path)
    assert counts["rejected_reference_count"] == 1
    assert json.loads(restored[0]["content"])["data"]["summary"] == "..."


def test_amap_route_artifact_is_restored_only_for_scoring_copy(tmp_path):
    from scripts.evaluation.evaluate_travel_prompts import (
        _restore_artifact_evidence_in_memory,
    )

    result, messages, events = _transport_quality_case()
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    artifact = artifact_dir / "data_amap_route_ab12cd34.txt"
    artifact.write_text(json.dumps({
        "mode": "transit",
        "routes": [{"distance_m": "1200", "duration_s": "900"}],
    }), encoding="utf-8")
    tool_message = messages[-1]
    envelope = json.loads(tool_message["content"])
    envelope["data"] = {"preview": "路线距离1.2公里，预计15分钟", "summary": "externalized"}
    envelope["meta"] = {"raw_ref": "artifact://artifacts/data_amap_route_ab12cd34.txt"}
    tool_message["content"] = json.dumps(envelope, ensure_ascii=False)
    original_content = tool_message["content"]

    restored, counts = _restore_artifact_evidence_in_memory(messages, tmp_path)
    quality = quality_report(
        result, {"tools": ["amap_route"]}, [*events, _OUTPUT_VALIDATED], messages=restored,
    )

    restored_envelope = json.loads(restored[-1]["content"])
    assert restored_envelope["data"]["routes"][0]["distance_m"] == "1200"
    assert restored_envelope["meta"] == {}
    assert counts["restored_artifact_count"] == 1
    assert quality["content"]["transport_coverage_closed"] is True
    assert quality["classification"] == "complete_verified"
    assert messages[-1]["content"] == original_content
    assert artifact.exists()


def test_amap_route_meta_ref_is_restored_only_for_scoring_copy(tmp_path):
    from scripts.evaluation.evaluate_travel_prompts import (
        _restore_artifact_evidence_in_memory,
    )

    result, messages, events = _transport_quality_case()
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    artifact = artifact_dir / "data_amap_route_ab12cd34.txt"
    artifact.write_text(json.dumps({
        "mode": "transit",
        "routes": [{"distance_m": "1200", "duration_s": "900"}],
    }), encoding="utf-8")
    tool_message = messages[-1]
    envelope = json.loads(tool_message["content"])
    envelope["data"] = {"preview": "compact", "summary": "externalized"}
    envelope["meta"] = {
        "truncated": "externalized",
        "ref": "artifact://artifacts/data_amap_route_ab12cd34.txt",
    }
    tool_message["content"] = json.dumps(envelope, ensure_ascii=False)
    original_content = tool_message["content"]

    restored, counts = _restore_artifact_evidence_in_memory(messages, tmp_path)
    quality = quality_report(
        result, {"tools": ["amap_route"]}, [*events, _OUTPUT_VALIDATED], messages=restored,
    )

    restored_envelope = json.loads(restored[-1]["content"])
    assert restored_envelope["data"]["routes"][0]["distance_m"] == "1200"
    assert restored_envelope["meta"] == {}
    assert counts["restored_artifact_count"] == 1
    assert quality["content"]["transport_coverage_closed"] is True
    assert quality["classification"] == "complete_verified"
    assert messages[-1]["content"] == original_content
    assert artifact.exists()


def test_amap_route_meta_ref_rejects_traversal_and_other_tool_artifacts(tmp_path):
    from scripts.evaluation.evaluate_travel_prompts import (
        _restore_artifact_evidence_in_memory,
    )

    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    outside = tmp_path / "data_amap_route_ab12cd34.txt"
    outside.write_text(json.dumps({"mode": "transit", "routes": [{}]}), encoding="utf-8")
    messages = [{
        "role": "tool",
        "content": json.dumps({
            "ok": True,
            "tool": "data__amap_route",
            "data": {"preview": "compact", "summary": "externalized"},
            "meta": {
                "truncated": "externalized",
                "ref": "artifact://artifacts/%2e%2e/data_amap_route_ab12cd34.txt",
            },
        }),
    }]

    restored, counts = _restore_artifact_evidence_in_memory(messages, tmp_path)

    assert counts["rejected_reference_count"] == 1
    assert counts["restored_artifact_count"] == 0
    assert json.loads(restored[0]["content"])["data"]["summary"] == "externalized"
    assert outside.read_text(encoding="utf-8").startswith('{"mode"')


def test_memory_session_redaction_removes_source_body_without_touching_other_sessions(tmp_path):
    from agent.memory.store import MemoryStore
    from scripts.evaluation.evaluate_travel_prompts import (
        _sanitize_persisted_memory_session,
    )

    body = "synthetic private source body for database cleanup regression. " * 3
    database_path = tmp_path / "memory.sqlite3"
    store = MemoryStore(database_path)
    store.ensure_session("acceptance-completed", "local-user")
    store.ensure_session("acceptance-active", "local-user")
    store.save_messages("acceptance-completed", [
        {"role": "assistant", "content": "summary copy: " + body},
        {"role": "tool", "tool_call_id": "detail", "content": json.dumps({
            "ok": True,
            "tool": "rednote__get_note_content",
            "data": {"content": body},
        })},
    ])
    store.save_messages("acceptance-active", [{"role": "user", "content": "keep active"}])
    store.set_summary("acceptance-completed", {"text": body})
    store.set_summary("acceptance-active", {"text": "keep active summary"})
    with store.conn:
        store.conn.execute(
            "INSERT INTO memories(memory_id,user_id,subject,category,content,raw_text,source,"
            "confidence,evidence,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            ("m1", "local-user", "local-user", "preference", "memory " + body,
             body, "inferred", 0.5, "acceptance-completed", "now", "now"),
        )
        store.conn.execute(
            "INSERT INTO episodes(episode_id,user_id,session_id,occurred_at,summary) "
            "VALUES(?,?,?,?,?)",
            ("e1", "local-user", "acceptance-completed", "now", body),
        )

    counts = _sanitize_persisted_memory_session(
        store.conn, "acceptance-completed", [body], checkpoint=False,
    )
    completed_text = " ".join(
        row[0] or "" for row in store.conn.execute(
            "SELECT payload FROM messages UNION ALL "
            "SELECT summary FROM sessions UNION ALL "
            "SELECT content FROM memories UNION ALL SELECT raw_text FROM memories UNION ALL "
            "SELECT evidence FROM memories UNION ALL SELECT summary FROM episodes"
        )
    )
    active_messages = store.load_messages("acceptance-active")
    active_summary = store.get_summary("acceptance-active")
    store.close()

    assert counts["database_fields_redacted"] >= 4
    assert body not in completed_text
    assert active_messages == [{"role": "user", "content": "keep active"}]
    assert active_summary == {"text": "keep active summary"}


def test_memory_session_redacts_32_to_79_character_source_excerpt_without_changing_trace_threshold(tmp_path):
    from agent.memory.store import MemoryStore
    from scripts.evaluation.evaluate_travel_prompts import (
        _body_overlap,
        _sanitize_persisted_memory_session,
    )

    body = (
        "Synthetic database source body with a unique marker Q7M4K9 and enough text "
        "to exercise partial overlap detection. "
    ) * 2
    excerpt = body[11:59]
    assert 32 <= len(excerpt) < 80
    assert not _body_overlap(excerpt, [body])

    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.ensure_session("acceptance-excerpt", "local-user")
    with store.conn:
        store.conn.execute(
            "INSERT INTO episodes(episode_id,user_id,session_id,occurred_at,summary) "
            "VALUES(?,?,?,?,?)",
            ("excerpt-episode", "local-user", "acceptance-excerpt", "now", "quoted: " + excerpt),
        )

    counts = _sanitize_persisted_memory_session(
        store.conn, "acceptance-excerpt", [body], checkpoint=False,
    )
    persisted = store.conn.execute(
        "SELECT summary FROM episodes WHERE episode_id=?", ("excerpt-episode",),
    ).fetchone()[0]
    store.close()

    assert counts["database_fields_redacted"] >= 1
    assert excerpt not in persisted


@pytest.mark.asyncio
async def test_completed_case_waits_for_memory_consolidation_before_redaction(tmp_path):
    import asyncio

    from agent.memory.store import MemoryStore
    from scripts.evaluation.evaluate_travel_prompts import (
        _sanitize_completed_memory_case,
    )

    body = "synthetic source body persisted by delayed consolidation. " * 3
    database_path = tmp_path / "memory.sqlite3"
    store = MemoryStore(database_path)
    store.ensure_session("acceptance-case", "local-user")

    async def consolidate():
        await asyncio.sleep(0)
        store.set_summary("acceptance-case", {"summary": body})

    consolidation = asyncio.create_task(consolidate())
    manager = SimpleNamespace(_background_tasks={consolidation})

    counts = await _sanitize_completed_memory_case(manager, store.conn, "acceptance-case", [body])

    summary = store.get_summary("acceptance-case")
    store.close()
    persisted_bytes = database_path.read_bytes()
    wal_path = database_path.with_name(database_path.name + "-wal")
    if wal_path.exists():
        persisted_bytes += wal_path.read_bytes()
    assert counts["database_fields_redacted"] >= 1
    assert body not in json.dumps(summary, ensure_ascii=False)
    assert body.encode("utf-8") not in persisted_bytes


@pytest.mark.asyncio
async def test_failed_completed_case_redaction_keeps_bodies_for_shutdown_retry(tmp_path, monkeypatch):
    from agent.memory.store import MemoryStore
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    body = "synthetic body retained for retry after a cleanup failure. " * 2
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.ensure_session("acceptance-retry", "local-user")
    store.set_summary("acceptance-retry", {"summary": body})
    bodies_by_session = {"acceptance-retry": [body]}
    original = evaluator._sanitize_completed_memory_case
    attempts = 0

    async def fail_once(manager, connection, session_id, bodies):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("injected cleanup failure")
        return await original(manager, connection, session_id, bodies)

    monkeypatch.setattr(evaluator, "_sanitize_completed_memory_case", fail_once)
    with pytest.raises(RuntimeError, match="injected cleanup failure"):
        await evaluator._sanitize_completed_memory_case_and_forget(
            SimpleNamespace(_background_tasks=set()),
            store.conn,
            "acceptance-retry",
            bodies_by_session,
        )

    assert bodies_by_session["acceptance-retry"] == [body]
    retry_counts = evaluator._sanitize_pending_memory_sessions(
        store.conn,
        {"acceptance-retry"},
        bodies_by_session,
        [],
        tmp_path,
    )
    summary = store.get_summary("acceptance-retry")
    store.close()

    assert attempts == 1
    assert retry_counts["acceptance-retry"]["database_fields_redacted"] >= 1
    assert body not in json.dumps(summary, ensure_ascii=False)


def test_shutdown_cleanup_recovers_body_from_finished_run_messages(tmp_path):
    from agent.memory.store import MemoryStore
    from scripts.evaluation.evaluate_travel_prompts import (
        _sanitize_pending_memory_sessions,
    )

    body = "synthetic source body for interrupted evaluator cleanup. " * 3
    store = MemoryStore(tmp_path / "memory.sqlite3")
    store.ensure_session("acceptance-case", "local-user")
    detail = {
        "role": "tool",
        "tool_call_id": "detail-call",
        "content": json.dumps({
            "ok": True,
            "tool": "rednote__get_note_content",
            "data": {"content": body},
        }),
    }
    store.save_messages("acceptance-case", [detail])
    trace_path = tmp_path / "run.messages.json"
    trace_path.write_text(json.dumps([detail], ensure_ascii=False), encoding="utf-8")
    record = SimpleNamespace(session_id="acceptance-case", messages_path=trace_path)

    counts = _sanitize_pending_memory_sessions(
        store.conn, {"acceptance-case"}, {}, [record], tmp_path,
    )
    persisted = store.conn.execute(
        "SELECT payload FROM messages WHERE session_id=?", ("acceptance-case",),
    ).fetchone()[0]
    store.close()

    assert counts["acceptance-case"]["database_messages_redacted"] == 1
    assert body not in persisted


def test_rednote_detail_sidecar_is_scored_then_assistant_body_copy_is_redacted(tmp_path):
    from scripts.evaluation.evaluate_travel_prompts import (
        _restore_artifact_evidence_in_memory,
        _sanitize_rednote_messages,
    )

    body = "A sufficiently long private note body used only in this offline regression. " * 3
    result, messages, events = _direct_rednote_messages(body=body)
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    search_envelope = json.loads(messages[1]["content"])
    search_envelope["meta"].pop("raw_ref", None)
    messages[1]["content"] = json.dumps(search_envelope, ensure_ascii=False)
    artifact = artifact_dir / "rednote_get_note_content_ab12cd34.txt"
    detail_message = messages[-1]
    detail_envelope = json.loads(detail_message["content"])
    detail_envelope["data"] = {"preview": "body available"}
    detail_envelope["meta"]["raw_ref"] = "artifact://artifacts/rednote_get_note_content_ab12cd34.txt"
    detail_message["content"] = json.dumps(detail_envelope, ensure_ascii=False)
    detail_data = {
        "title": "杭州慢游",
        "content": body,
        "url": "https://www.xiaohongshu.com/explore/direct-note?source=response",
    }
    artifact.write_text(json.dumps(detail_data, ensure_ascii=False), encoding="utf-8")
    messages.append({"role": "assistant", "content": "引用：" + body})

    scoring_messages, counts = _restore_artifact_evidence_in_memory(messages, tmp_path)
    quality = quality_report(result, {"tools": ["search_notes"]}, [*events, _OUTPUT_VALIDATED], messages=scoring_messages)
    sanitized, redactions = _sanitize_rednote_messages(scoring_messages)
    persisted = json.dumps(sanitized, ensure_ascii=False)

    assert counts["restored_artifact_count"] == 1
    assert quality["content"]["nonempty_note_bodies"] == 1
    assert quality["content"]["inspiration_refs_bound"] == 1
    assert quality["classification"] == "complete_verified"
    assert redactions["assistant_body_overlap_count"] == 1
    assert body not in persisted
    assert "https://www.xiaohongshu.com/explore/direct-note" in persisted
    assert "?source=response" not in persisted
    assert messages[-1]["content"] == "引用：" + body
    assert artifact.exists()


def test_artifact_restoration_rejects_traversal_and_does_not_read_outside_artifacts(tmp_path):
    from scripts.evaluation.evaluate_travel_prompts import (
        _restore_artifact_evidence_in_memory,
    )

    outside = tmp_path / "data_amap_route_ab12cd34.txt"
    outside.write_text(json.dumps({"mode": "transit", "routes": [{}]}), encoding="utf-8")
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    messages = [{
        "role": "tool",
        "tool_call_id": "route-call",
        "content": json.dumps({
            "ok": True,
            "tool": "data__amap_route",
            "data": {"preview": "compact", "summary": "unparsed"},
            "meta": {"raw_ref": "artifact://artifacts/%2e%2e/data_amap_route_ab12cd34.txt"},
        }),
    }]

    restored, counts = _restore_artifact_evidence_in_memory(messages, tmp_path)

    assert counts["rejected_reference_count"] == 1
    assert counts["restored_artifact_count"] == 0
    assert json.loads(restored[0]["content"])["data"]["summary"] == "unparsed"
    assert outside.read_text(encoding="utf-8").startswith('{"mode"')


@pytest.mark.parametrize("symlinked_name", ["artifacts", "data_amap_route_ab12cd34.txt"])
def test_artifact_restoration_rejects_symlinked_path(tmp_path, monkeypatch, symlinked_name):
    from pathlib import Path

    from scripts.evaluation.evaluate_travel_prompts import (
        _restore_artifact_evidence_in_memory,
    )

    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"mode": "transit", "routes": [{}]}), encoding="utf-8")
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    monkeypatch.setattr(Path, "is_symlink", lambda path: path.name == symlinked_name)
    messages = [{
        "role": "tool",
        "content": json.dumps({
            "ok": True,
            "tool": "data__amap_route",
            "data": {"preview": "compact", "summary": "unparsed"},
            "meta": {"raw_ref": "artifact://artifacts/data_amap_route_ab12cd34.txt"},
        }),
    }]

    restored, counts = _restore_artifact_evidence_in_memory(messages, tmp_path)

    assert counts["rejected_reference_count"] == 1
    assert counts["restored_artifact_count"] == 0
    assert json.loads(restored[0]["content"])["data"]["summary"] == "unparsed"
    assert outside.read_text(encoding="utf-8").startswith('{"mode"')


@pytest.mark.parametrize("duplicate", ["call", "result"])
def test_duplicate_route_call_or_result_cannot_close_required_transport_edge(duplicate):
    result, messages, events = _transport_quality_case()
    if duplicate == "call":
        messages[0]["tool_calls"].append(deepcopy(messages[0]["tool_calls"][0]))
    else:
        messages.append(deepcopy(messages[-1]))

    quality = quality_report(result, {"tools": ["amap_route"]}, events, messages=messages)

    assert quality["content"]["transport_coverage_closed"] is False
    assert quality["classification"] == "partial_verified"


def test_all_required_transport_edges_close_against_unique_amap_evidence():
    result, messages, events = _transport_quality_case()

    quality = quality_report(result, {"tools": ["amap_route"]}, [*events, _OUTPUT_VALIDATED], messages=messages)

    assert quality["content"]["transport_coverage_closed"] is True
    assert quality["content"]["transport_required_edges"] == 1
    assert quality["classification"] == "complete_verified"


def _rednote_identity_messages(
    *, card_note_id="note-1", card_url="https://www.xiaohongshu.com/explore/note-1?from=search",
    response_note_id="note-1", response_url=None, body="offline note body",
):
    from agent.integrations.notes import extract_source_fields

    card = {"note_id": card_note_id, "url": card_url, "title": "杭州慢游"}
    detail_data = {"content": body}
    if response_note_id is not None:
        detail_data["note_id"] = response_note_id
    if response_url is not None:
        detail_data["url"] = response_url
    note_record = extract_source_fields(detail_data, card=card)
    note_record["source_status"] = "body_available" if body.strip() else "body_unavailable"
    note_evidence = {
        "card_source": "inline",
        "selected_count": 1,
        "attempted_count": 1,
        "body_success_count": int(bool(body.strip())),
        "evidence_bound_count": int(note_record["evidence_bound"]),
        "notes": [note_record],
    }
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "search-call", "type": "function", "function": {
                "name": "rednote__search_notes", "arguments": "{}",
            },
        }]},
        {"role": "tool", "tool_call_id": "search-call", "content": json.dumps({
            "ok": True, "tool": "rednote__search_notes", "data": {
                "items": [card], "strategy_notes": note_evidence,
            },
        })},
    ]
    events = [
        {"event": "tool_call", "name": "rednote__search_notes", "call_id": "search-call"},
        {"event": "tool_result", "name": "rednote__search_notes", "call_id": "search-call", "ok": True},
        {"event": "tool_call", "name": "rednote__get_note_content", "call_id": "search-call:detail:1",
         "raw_arguments": {"url": card_url}, "implicit": True},
        {"event": "tool_result", "name": "rednote__get_note_content", "call_id": "search-call:detail:1", "ok": True,
         "body_available": note_record["body_available"],
         "identity_status": note_record["identity_status"],
         "evidence_bound": note_record["evidence_bound"], "implicit": True},
    ]
    return messages, events


@pytest.mark.parametrize("case,expected_count", [
    ("matching_id", 1),
    ("matching_normalized_url", 1),
    ("missing_identity", 0),
    ("mismatched_identity", 0),
    ("empty_body", 0),
    ("no_search_card", 0),
    ("wrong_detail_request", 0),
    ("duplicate_detail_call", 0),
    ("duplicate_detail_result", 0),
    ("artifact_unavailable", 0),
])
def test_rednote_body_counts_only_after_unique_search_card_identity_binding(case, expected_count):
    if case == "matching_normalized_url":
        messages, events = _rednote_identity_messages(
            card_note_id=None, response_note_id=None,
            response_url="https://www.xiaohongshu.com/explore/note-1?source=detail",
        )
    elif case == "missing_identity":
        messages, events = _rednote_identity_messages(response_note_id=None)
    elif case == "mismatched_identity":
        messages, events = _rednote_identity_messages(response_note_id="different-note")
    elif case == "empty_body":
        messages, events = _rednote_identity_messages(body="  ")
    else:
        messages, events = _rednote_identity_messages()
    if case == "no_search_card":
        envelope = json.loads(messages[1]["content"])
        envelope["data"]["items"] = []
        envelope["data"]["strategy_notes"].update(
            selected_count=0, attempted_count=0, body_success_count=0,
            evidence_bound_count=0, notes=[],
        )
        messages[1]["content"] = json.dumps(envelope)
    elif case == "artifact_unavailable":
        envelope = json.loads(messages[1]["content"])
        envelope["data"]["items"] = []
        envelope["data"]["strategy_notes"]["card_source"] = "artifact"
        messages[1]["content"] = json.dumps(envelope)
    elif case == "wrong_detail_request":
        events[2]["raw_arguments"] = {"url": "https://www.xiaohongshu.com/explore/different-note"}
    elif case == "duplicate_detail_call":
        events.append(deepcopy(events[2]))
    elif case == "duplicate_detail_result":
        events.append(deepcopy(events[-1]))

    quality = quality_report(
        {"status": "submitted", "itinerary": {"request_summary": {}, "days": []}},
        {"tools": ["search_notes"]}, events, messages=messages,
    )

    assert quality["content"]["nonempty_note_bodies"] == expected_count
    serialized = json.dumps(quality, ensure_ascii=False)
    assert "offline note body" not in serialized
    assert "xiaohongshu.com" not in serialized
    assert "note-1" not in serialized


def _direct_rednote_messages(
    *, body="private source text for offline regression", response_url="same",
    response_note_id=None, card_note_id=None,
):
    from agent.integrations.content import note_identity_from_url

    card_url = "https://www.xiaohongshu.com/explore/direct-note?xsec_token=hidden&from=search"  # public-scan: synthetic-fixture
    detail_url = "https://www.xiaohongshu.com/explore/direct-note?xsec_token=detail&from=read"  # public-scan: synthetic-fixture
    if response_url == "same":
        response_url = "https://www.xiaohongshu.com/explore/direct-note?source=response"
    card = {
        "title": "杭州慢游",
        "url": card_url,
        "snippet": "private search snippet for offline regression",
        "note_id": card_note_id,
    }
    detail = {"title": "杭州慢游", "content": body}
    if response_url is not None:
        detail["url"] = response_url
    if response_note_id is not None:
        detail["note_id"] = response_note_id
    messages = [
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "search-direct", "type": "function", "function": {
                "name": "rednote__search_notes", "arguments": "{\"keyword\":\"杭州慢游\"}",
            },
        }]},
        {"role": "tool", "tool_call_id": "search-direct", "content": json.dumps({
            "ok": True, "tool": "rednote__search_notes", "data": [card],
            "meta": {"raw_ref": "artifact://artifacts/rednote_search_notes_test1234.txt"},
        })},
        {"role": "assistant", "content": "", "tool_calls": [{
            "id": "detail-direct", "type": "function", "function": {
                "name": "rednote__get_note_content", "arguments": json.dumps({"url": detail_url}),
            },
        }]},
        {"role": "tool", "tool_call_id": "detail-direct", "content": json.dumps({
            "ok": True, "tool": "rednote__get_note_content", "data": detail,
            "meta": {"body_available": bool(body.strip())},
        })},
    ]
    identity = note_identity_from_url(card_url)
    events = [
        {"event": "tool_call", "name": "rednote__search_notes", "call_id": "search-direct",
         "raw_arguments": {"keyword": "杭州慢游"}},
        {"event": "tool_result", "name": "rednote__search_notes", "call_id": "search-direct", "ok": True},
        {"event": "tool_call", "name": "rednote__get_note_content", "call_id": "detail-direct",
         "raw_arguments": {"url": detail_url}},
        {"event": "tool_result", "name": "rednote__get_note_content", "call_id": "detail-direct", "ok": True,
         "body_available": bool(body.strip())},
    ]
    reference = {
        "identity": identity,
        "note_id": card_note_id,
        "note_identity": identity,
        "title": "杭州慢游",
        "url": "https://www.xiaohongshu.com/explore/direct-note",
        "label": "攻略灵感，仅供参考",
    }
    result = {
        "status": "submitted",
        "itinerary": {
            "answer": "离线测试行程",
            "request_summary": {"destination": "杭州"},
            "days": [], "map_places": [], "map_pending": [], "transport": [],
            "inspiration_refs": [reference],
        },
    }
    return result, messages, events


@pytest.mark.parametrize("case,expected_body_count,expected_classification", [
    ("matched_response_url", 1, "complete_verified"),
    ("response_identity_absent", 1, "complete_verified"),
    ("mismatched_response_url", 0, "partial_verified"),
    ("mismatched_response_id", 0, "partial_verified"),
    ("empty_body", 0, "partial_verified"),
    ("duplicate_detail_call", 0, "partial_verified"),
    ("duplicate_detail_result", 0, "partial_verified"),
])
def test_rednote_direct_messages_restore_only_unique_identity_bound_body(
    case, expected_body_count, expected_classification,
):
    options = {}
    if case == "response_identity_absent":
        options["response_url"] = None
    elif case == "mismatched_response_url":
        options["response_url"] = "https://www.xiaohongshu.com/explore/other-note"
    elif case == "mismatched_response_id":
        options.update(card_note_id="card-id", response_note_id="different-id")
    elif case == "empty_body":
        options["body"] = "  "
    result, messages, events = _direct_rednote_messages(**options)
    if case == "duplicate_detail_call":
        messages[2]["tool_calls"].append(deepcopy(messages[2]["tool_calls"][0]))
        events.append(deepcopy(events[2]))
    elif case == "duplicate_detail_result":
        messages.append(deepcopy(messages[-1]))
        events.append(deepcopy(events[-1]))

    quality = quality_report(
        result, {"tools": ["search_notes"]}, [*events, _OUTPUT_VALIDATED], messages=messages,
    )

    assert quality["content"]["nonempty_note_bodies"] == expected_body_count
    assert quality["content"]["inspiration_refs_bound"] == expected_body_count
    assert quality["classification"] == expected_classification


def test_rednote_quality_merges_strategy_and_explicit_detail_bindings():
    from agent.integrations.notes import extract_source_fields
    from agent.itinerary.inspiration import collect_bound_inspiration_refs

    card_a = {
        "note_id": "synthetic-a",
        "url": "https://www.xiaohongshu.com/explore/synthetic-a",
        "title": "杭州离线笔记 A",
        "snippet": "杭州景点步行建议",
    }
    card_b = {
        "note_id": "synthetic-b",
        "url": "https://www.xiaohongshu.com/explore/synthetic-b",
        "title": "杭州离线笔记 B",
        "snippet": "杭州交通建议",
    }
    record_a = extract_source_fields({
        "content": "synthetic implicit body A",
        "url": card_a["url"],
        "note_id": card_a["note_id"],
    }, card=card_a)
    record_a["source_status"] = "body_available"
    search_data = {
        "items": [card_a, card_b],
        "strategy_notes": {
            "card_source": "inline",
            "selected_count": 1,
            "attempted_count": 1,
            "body_success_count": 1,
            "evidence_bound_count": int(record_a["evidence_bound"]),
            "notes": [record_a],
        },
    }
    search_call_id = "synthetic-search"
    explicit_detail_id = "synthetic-explicit-detail-b"
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": search_call_id,
                "type": "function",
                "function": {"name": "rednote__search_notes", "arguments": "{}"},
            }],
        },
        {
            "role": "tool",
            "tool_call_id": search_call_id,
            "content": json.dumps({
                "ok": True,
                "tool": "rednote__search_notes",
                "data": search_data,
            }),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": explicit_detail_id,
                "type": "function",
                "function": {
                    "name": "rednote__get_note_content",
                    "arguments": json.dumps({"url": card_b["url"]}),
                },
            }],
        },
        {
            "role": "tool",
            "tool_call_id": explicit_detail_id,
            "content": json.dumps({
                "ok": True,
                "tool": "rednote__get_note_content",
                "data": {
                    "content": "synthetic explicit body B",
                    "url": card_b["url"],
                    "note_id": card_b["note_id"],
                },
                "meta": {"body_available": True},
            }),
        },
    ]
    events = [
        {"event": "tool_call", "name": "rednote__search_notes", "call_id": search_call_id},
        {"event": "tool_result", "name": "rednote__search_notes", "call_id": search_call_id, "ok": True},
        {
            "event": "tool_call",
            "name": "rednote__get_note_content",
            "call_id": f"{search_call_id}:detail:1",
            "raw_arguments": {"url": card_a["url"]},
            "implicit": True,
        },
        {
            "event": "tool_result",
            "name": "rednote__get_note_content",
            "call_id": f"{search_call_id}:detail:1",
            "ok": True,
            "body_available": True,
            "identity_status": record_a["identity_status"],
            "evidence_bound": record_a["evidence_bound"],
            "implicit": True,
        },
        {
            "event": "tool_call",
            "name": "rednote__get_note_content",
            "call_id": explicit_detail_id,
            "raw_arguments": {"url": card_b["url"]},
        },
        {
            "event": "tool_result",
            "name": "rednote__get_note_content",
            "call_id": explicit_detail_id,
            "ok": True,
            "body_available": True,
        },
    ]
    refs = collect_bound_inspiration_refs(messages)
    result, _, _ = _direct_rednote_messages()
    result["itinerary"]["inspiration_refs"] = refs

    quality = quality_report(result, {"tools": ["search_notes"]}, [*events, _OUTPUT_VALIDATED], messages=messages)

    assert len(refs) == 1
    assert refs[0]["note_id"] == card_b["note_id"]
    assert quality["content"]["nonempty_note_bodies"] == 2
    assert quality["content"]["inspiration_refs_bound"] == 1
    assert quality["classification"] == "complete_verified"
    serialized_quality = json.dumps(quality, ensure_ascii=False)
    assert "synthetic explicit body B" not in serialized_quality
    assert "xiaohongshu.com" not in serialized_quality


def _url_only_refs_with_generic_search_ids():
    from agent.itinerary.inspiration import collect_bound_inspiration_refs

    cards = [
        {
            "id": "synthetic-card-a",
            "title": "Synthetic destination note A",
            "url": "https://www.xiaohongshu.com/explore/synthetic-a?source=search",
        },
        {
            "id": "synthetic-card-b",
            "title": "Synthetic destination note B",
            "url": "https://www.xiaohongshu.com/explore/synthetic-b?source=search",
        },
    ]
    assistant_calls = [{
        "id": "synthetic-search",
        "type": "function",
        "function": {"name": "rednote__search_notes", "arguments": "{}"},
    }]
    detail_results = []
    detail_events = []
    for index, card in enumerate(cards, 1):
        call_id = f"synthetic-detail-{index}"
        assistant_calls.append({
            "id": call_id,
            "type": "function",
            "function": {
                "name": "rednote__get_note_content",
                "arguments": json.dumps({"url": card["url"]}),
            },
        })
        detail_results.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps({
                "ok": True,
                "tool": "rednote__get_note_content",
                "data": {
                    "content": "Synthetic body for an offline identity test.",
                    "url": card["url"].split("?", 1)[0],
                },
            }),
        })
        detail_events.extend([
            {
                "event": "tool_call",
                "name": "rednote__get_note_content",
                "call_id": call_id,
                "raw_arguments": {"url": card["url"]},
            },
            {
                "event": "tool_result",
                "name": "rednote__get_note_content",
                "call_id": call_id,
                "ok": True,
                "body_available": True,
            },
        ])

    messages = [
        {"role": "assistant", "content": "", "tool_calls": assistant_calls},
        {
            "role": "tool",
            "tool_call_id": "synthetic-search",
            "content": json.dumps({
                "ok": True,
                "tool": "rednote__search_notes",
                "data": {"items": cards},
            }),
        },
        *detail_results,
    ]
    events = [
        {"event": "tool_call", "name": "rednote__search_notes", "call_id": "synthetic-search"},
        {"event": "tool_result", "name": "rednote__search_notes", "call_id": "synthetic-search", "ok": True},
        *detail_events,
    ]
    refs = collect_bound_inspiration_refs(messages)
    result = {
        "status": "submitted",
        "itinerary": {
            "request_summary": {"destination": "Synthetic destination"},
            "days": [],
            "inspiration_refs": refs,
        },
    }
    return result, messages, events


def _multi_search_rednote_fixture():
    result, messages, events = _url_only_refs_with_generic_search_ids()
    first = json.loads(messages[1]["content"])
    cards = first["data"]["items"]
    first["data"]["items"] = cards[:1]
    messages[1]["content"] = json.dumps(first)
    second_call = deepcopy(messages[0]["tool_calls"][0])
    second_call["id"] = "synthetic-search-2"
    messages[0]["tool_calls"].append(second_call)
    second = deepcopy(messages[1])
    second["tool_call_id"] = "synthetic-search-2"
    envelope = json.loads(second["content"])
    envelope["data"]["items"] = cards[1:]
    second["content"] = json.dumps(envelope)
    messages.append(second)
    events.extend([
        {"event": "tool_call", "name": "rednote__search_notes", "call_id": "synthetic-search-2"},
        {"event": "tool_result", "name": "rednote__search_notes", "call_id": "synthetic-search-2", "ok": True},
    ])
    return result, messages, events


@pytest.mark.parametrize("representation", ["raw", "redacted", "legacy"])
def test_multiple_searches_keep_valid_body_and_reference_counts(representation):
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _multi_search_rednote_fixture()
    if representation != "raw":
        messages, _ = evaluator._sanitize_rednote_messages(messages)
        events, _ = evaluator._sanitize_rednote_events(events)
        if representation == "legacy":
            for message in messages:
                if message.get("role") != "tool":
                    continue
                envelope = json.loads(message["content"])
                if envelope.get("tool") in {"rednote__search_notes", "rednote__get_note_content"}:
                    envelope["data"] = {"redacted": True}
                    message["content"] = json.dumps(envelope)

    quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, events, messages=messages)
    assert quality["content"]["nonempty_note_bodies"] == 2
    assert quality["content"]["inspiration_refs_bound"] == 2


@pytest.mark.parametrize("representation", ["raw", "redacted", "legacy"])
@pytest.mark.parametrize("failure", ["search_failed", "search_trace_missing", "duplicate_search_call", "duplicate_detail_result", "detail_identity_mismatch"])
def test_invalid_search_or_detail_only_removes_its_own_binding(failure, representation):
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _multi_search_rednote_fixture()
    if failure == "search_failed":
        envelope = json.loads(messages[-1]["content"])
        envelope["ok"] = False
        messages[-1]["content"] = json.dumps(envelope)
        events[-1]["ok"] = False
    elif failure == "search_trace_missing":
        events.pop()
    elif failure == "duplicate_search_call":
        messages[0]["tool_calls"].append(deepcopy(messages[0]["tool_calls"][-1]))
        events.append(deepcopy(events[-2]))
    elif failure == "duplicate_detail_result":
        messages.append(deepcopy(messages[3]))
        events.append(deepcopy(events[5]))
    else:
        events[5]["identity_status"] = "mismatch"
        events[5]["evidence_bound"] = False

    if representation != "raw":
        messages, _ = evaluator._sanitize_rednote_messages(messages)
        events, _ = evaluator._sanitize_rednote_events(events)
        if representation == "legacy":
            for message in messages:
                if message.get("role") == "tool":
                    envelope = json.loads(message["content"])
                    if envelope.get("tool") in {"rednote__search_notes", "rednote__get_note_content"}:
                        envelope["data"] = {"redacted": True}
                        message["content"] = json.dumps(envelope)

    quality = quality_report(result, {"tools": ["search_notes"]}, events, messages=messages)
    assert quality["content"]["nonempty_note_bodies"] == 1
    assert quality["content"]["inspiration_refs_bound"] == 1


@pytest.mark.parametrize("representation", ["raw", "redacted"])
@pytest.mark.parametrize("position", [4, 5, 6])
def test_reading_later_search_cards_is_counted_without_counting_unread_cards(representation, position):
    from agent.itinerary.inspiration import collect_bound_inspiration_refs
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _url_only_refs_with_generic_search_ids()
    envelope = json.loads(messages[1]["content"])
    cards = envelope["data"]["items"]
    for index in range(3, 7):
        cards.append({"title": f"Synthetic destination note {index}",
                      "url": f"https://www.xiaohongshu.com/explore/synthetic-{index}"})
    target_url = cards[position - 1]["url"]
    messages[1]["content"] = json.dumps(envelope)
    messages[0]["tool_calls"] = messages[0]["tool_calls"][:2]
    messages[0]["tool_calls"][1]["function"]["arguments"] = json.dumps({"url": target_url})
    detail = json.loads(messages[2]["content"])
    detail["data"]["url"] = target_url
    messages[2]["content"] = json.dumps(detail)
    messages.pop()
    events = events[:4]
    events[2]["raw_arguments"] = {"url": target_url}
    result["itinerary"]["inspiration_refs"] = collect_bound_inspiration_refs(messages)
    if representation == "redacted":
        messages, _ = evaluator._sanitize_rednote_messages(messages)
        events, _ = evaluator._sanitize_rednote_events(events)

    quality = quality_report(result, {"tools": ["search_notes"]}, events, messages=messages)
    assert quality["content"]["nonempty_note_bodies"] == 1
    assert quality["content"]["inspiration_refs_bound"] == 1


@pytest.mark.parametrize("representation", ["raw", "redacted"])
def test_conflicting_note_ids_across_searches_cannot_bind_a_reference(representation):
    from agent.itinerary.inspiration import collect_bound_inspiration_refs
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _url_only_refs_with_generic_search_ids()
    first = json.loads(messages[1]["content"])
    first["data"]["items"][0]["note_id"] = "0123456789abcdef01234567"
    messages[1]["content"] = json.dumps(first)
    result["itinerary"]["inspiration_refs"] = collect_bound_inspiration_refs(messages)
    second_call = deepcopy(messages[0]["tool_calls"][0])
    second_call["id"] = "conflicting-search"
    messages[0]["tool_calls"].append(second_call)
    second = deepcopy(messages[1])
    second["tool_call_id"] = "conflicting-search"
    envelope = json.loads(second["content"])
    conflict = deepcopy(envelope["data"]["items"][0])
    conflict["note_id"] = "1123456789abcdef01234567"
    envelope["data"]["items"] = [conflict]
    second["content"] = json.dumps(envelope)
    messages.append(second)
    events.extend([
        {"event": "tool_call", "name": "rednote__search_notes", "call_id": "conflicting-search"},
        {"event": "tool_result", "name": "rednote__search_notes", "call_id": "conflicting-search", "ok": True},
    ])
    if representation == "redacted":
        messages, _ = evaluator._sanitize_rednote_messages(messages)
        events, _ = evaluator._sanitize_rednote_events(events)

    quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, events, messages=messages)
    assert quality["content"]["nonempty_note_bodies"] == 1
    assert quality["content"]["inspiration_refs_bound"] == 1


@pytest.mark.parametrize("representation", ["raw", "redacted", "legacy"])
def test_same_note_in_distinct_searches_is_counted_once(representation):
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _multi_search_rednote_fixture()
    first = json.loads(messages[1]["content"])
    second = json.loads(messages[-1]["content"])
    second["data"]["items"].append(deepcopy(first["data"]["items"][0]))
    messages[-1]["content"] = json.dumps(second)
    if representation != "raw":
        messages, _ = evaluator._sanitize_rednote_messages(messages)
        events, _ = evaluator._sanitize_rednote_events(events)
        if representation == "legacy":
            for message in messages:
                if message.get("role") == "tool":
                    envelope = json.loads(message["content"])
                    if envelope.get("tool") in {"rednote__search_notes", "rednote__get_note_content"}:
                        envelope["data"] = {"redacted": True}
                        message["content"] = json.dumps(envelope)

    quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, events, messages=messages)
    assert quality["content"]["nonempty_note_bodies"] == 2
    assert quality["content"]["inspiration_refs_bound"] == 2


def test_implicit_read_keeps_verified_body_count_after_redaction():
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    note_id = "0123456789abcdef01234567"
    messages, events = _rednote_identity_messages(
        card_note_id=note_id, card_url=f"https://www.xiaohongshu.com/explore/{note_id}",
        response_note_id=note_id,
    )
    result = {"status": "submitted", "itinerary": {"request_summary": {}, "days": []}}
    raw = evaluator.quality_report(result, {"tools": ["search_notes"]}, events, messages=messages)
    safe_messages, _ = evaluator._sanitize_rednote_messages(messages)
    safe_events, _ = evaluator._sanitize_rednote_events(events, messages)
    redacted = evaluator.quality_report(result, {"tools": ["search_notes"]}, safe_events, messages=safe_messages)
    assert raw["content"]["nonempty_note_bodies"] == 1
    assert redacted["content"]["nonempty_note_bodies"] == 1
    assert "offline note body" not in json.dumps(safe_messages, ensure_ascii=False)
    safe_messages_again, _ = evaluator._sanitize_rednote_messages(safe_messages)
    safe_events_again, _ = evaluator._sanitize_rednote_events(safe_events, safe_messages)
    repeated = evaluator.quality_report(result, {"tools": ["search_notes"]}, safe_events_again, messages=safe_messages_again)
    assert repeated["content"]["nonempty_note_bodies"] == 1


def test_implicit_identity_mismatch_cannot_become_verified_after_redaction():
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    note_id = "0123456789abcdef01234567"
    messages, events = _rednote_identity_messages(
        card_note_id=note_id, card_url=f"https://www.xiaohongshu.com/explore/{note_id}",
        response_note_id=note_id,
    )
    events[-1]["identity_status"] = "mismatch"
    events[-1]["evidence_bound"] = False
    result = {"status": "submitted", "itinerary": {"request_summary": {}, "days": []}}
    safe_messages, _ = evaluator._sanitize_rednote_messages(messages)
    safe_events, _ = evaluator._sanitize_rednote_events(events, messages)
    for source_messages, source_events in ((messages, events), (safe_messages, safe_events)):
        quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, source_events, messages=source_messages)
        assert quality["content"]["nonempty_note_bodies"] == 0


def test_redaction_cannot_replace_invalid_implicit_request_with_a_claimed_identity():
    from agent.integrations.content import note_identity_from_url
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    note_id = "0123456789abcdef01234567"
    url = f"https://www.xiaohongshu.com/explore/{note_id}"
    messages, events = _rednote_identity_messages(card_note_id=note_id, card_url=url, response_note_id=note_id)
    events[-2].update({"raw_arguments": {"url": "https://outside.example/invalid"},
                       "redacted": True, "note_identity": note_identity_from_url(url)})
    safe_messages, _ = evaluator._sanitize_rednote_messages(messages)
    safe_events, _ = evaluator._sanitize_rednote_events(events, messages)
    result = {"status": "submitted", "itinerary": {"request_summary": {}, "days": []}}
    quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, safe_events, messages=safe_messages)
    assert quality["content"]["nonempty_note_bodies"] == 0


def test_tags_only_detail_never_counts_as_body_or_reference_before_or_after_redaction():
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _direct_rednote_messages(body="#山水 #风景")
    safe_messages, _ = evaluator._sanitize_rednote_messages(messages)
    safe_events, _ = evaluator._sanitize_rednote_events(events, messages)
    for source_messages, source_events in ((messages, events), (safe_messages, safe_events)):
        quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, source_events, messages=source_messages)
        assert quality["content"]["nonempty_note_bodies"] == 0
        assert quality["content"]["inspiration_refs_bound"] == 0


def test_redacted_body_count_does_not_require_a_final_reference():
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _url_only_refs_with_generic_search_ids()
    result["itinerary"]["inspiration_refs"] = []
    safe_messages, _ = evaluator._sanitize_rednote_messages(messages)
    safe_events, _ = evaluator._sanitize_rednote_events(events, messages)
    quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, safe_events, messages=safe_messages)
    assert quality["content"]["nonempty_note_bodies"] == 2
    assert quality["content"]["inspiration_refs_bound"] == 0


@pytest.mark.parametrize("representation", ["raw", "redacted"])
def test_detail_id_without_response_url_is_counted_when_it_matches_note_url(representation):
    from agent.itinerary.inspiration import collect_bound_inspiration_refs
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    note_id = "0123456789abcdef01234567"
    url = f"https://www.xiaohongshu.com/explore/{note_id}"
    result, messages, events = _direct_rednote_messages(response_url=None, response_note_id=note_id)
    search = json.loads(messages[1]["content"])
    search["data"][0]["url"] = url
    messages[1]["content"] = json.dumps(search)
    messages[2]["tool_calls"][0]["function"]["arguments"] = json.dumps({"url": url})
    events[2]["raw_arguments"] = {"url": url}
    result["itinerary"]["inspiration_refs"] = collect_bound_inspiration_refs(messages)
    assert len(result["itinerary"]["inspiration_refs"]) == 1
    if representation == "redacted":
        messages, _ = evaluator._sanitize_rednote_messages(messages)
        events, _ = evaluator._sanitize_rednote_events(events)

    quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, events, messages=messages)
    assert quality["content"]["nonempty_note_bodies"] == 1
    assert quality["content"]["inspiration_refs_bound"] == 1


@pytest.mark.parametrize("representation", ["raw", "redacted"])
@pytest.mark.parametrize("forged_evidence", [False, True])
def test_reference_evidence_id_is_bound_to_its_detail_call(representation, forged_evidence):
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _multi_search_rednote_fixture()
    references = result["itinerary"]["inspiration_refs"]
    assert len(references) == 2
    assert all(reference["evidence_id"] for reference in references)
    if forged_evidence:
        references[0]["evidence_id"] = "wrong-detail-call"
    if representation == "redacted":
        messages, _ = evaluator._sanitize_rednote_messages(messages)
        events, _ = evaluator._sanitize_rednote_events(events)

    quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, events, messages=messages)
    assert quality["content"]["nonempty_note_bodies"] == 2
    assert quality["content"]["inspiration_refs_bound"] == (1 if forged_evidence else 2)


@pytest.mark.parametrize("representation", ["raw", "redacted"])
@pytest.mark.parametrize("forged_id", ["1123456789abcdef01234567", True, ""])
def test_reference_note_id_cannot_conflict_with_semantic_url(representation, forged_id):
    from agent.itinerary.inspiration import collect_bound_inspiration_refs
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    note_id = "0123456789abcdef01234567"
    url = f"https://www.xiaohongshu.com/explore/{note_id}"
    result, messages, events = _direct_rednote_messages()
    search = json.loads(messages[1]["content"])
    search["data"][0]["url"] = url
    messages[1]["content"] = json.dumps(search)
    messages[2]["tool_calls"][0]["function"]["arguments"] = json.dumps({"url": url})
    detail = json.loads(messages[3]["content"])
    detail["data"]["url"] = url
    messages[3]["content"] = json.dumps(detail)
    events[2]["raw_arguments"] = {"url": url}
    references = collect_bound_inspiration_refs(messages)
    result["itinerary"]["inspiration_refs"] = references
    assert references[0]["note_id"] == note_id
    if representation == "redacted":
        messages, _ = evaluator._sanitize_rednote_messages(messages)
        events, _ = evaluator._sanitize_rednote_events(events)
    quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, events, messages=messages)
    assert quality["content"]["inspiration_refs_bound"] == 1

    references[0]["note_id"] = forged_id
    if isinstance(forged_id, str) and forged_id:
        references[0]["identity"] = f"note:{forged_id}"
    quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, events, messages=messages)
    assert quality["content"]["nonempty_note_bodies"] == 1
    assert quality["content"]["inspiration_refs_bound"] == 0


def test_malformed_unrelated_call_does_not_crash_rednote_scoring():
    result, messages, events = _url_only_refs_with_generic_search_ids()
    messages[0]["tool_calls"].append({"id": "malformed", "function": "invalid"})
    quality = quality_report(result, {"tools": ["search_notes"]}, events, messages=messages)
    assert quality["content"]["nonempty_note_bodies"] == 2


def test_rednote_ip_risk_has_its_own_source_condition():
    from scripts.evaluation.evaluate_travel_prompts import _sanitize_rednote_events

    events = [{"event": "tool_result", "name": "rednote__search_notes", "ok": False,
               "error_code": "REDNOTE_IP_RISK"}]
    quality = quality_report({"status": "failed"}, {}, events)
    assert quality["flow"]["source_condition_counts"] == {"ip_risk": 1}
    safe, _ = _sanitize_rednote_events(events)
    assert safe[0]["error_code"] == "REDNOTE_IP_RISK"
    assert quality_report({"status": "failed"}, {}, safe)["flow"]["source_condition_counts"] == {"ip_risk": 1}


def test_url_identity_refs_without_note_id_count_against_unique_bodies():
    from agent.integrations.content import note_identity_from_url

    result, messages, events = _url_only_refs_with_generic_search_ids()
    refs = result["itinerary"]["inspiration_refs"]
    assert len(refs) == 2
    assert all(reference["note_id"] is None for reference in refs)
    assert all(reference["identity"] == reference["note_identity"] for reference in refs)
    assert all(note_identity_from_url(reference["url"]) == reference["note_identity"] for reference in refs)

    quality = quality_report(result, {"tools": ["search_notes"]}, events, messages=messages)

    assert quality["content"]["nonempty_note_bodies"] == 2
    assert quality["content"]["inspiration_refs_bound"] == 2


def test_projected_api_itinerary_keeps_inspiration_refs_bound():
    """Regression for the v55 batches: the HTTP projection rewrote note URLs.

    ``_public_value`` must keep the link usable, otherwise the browser drops the
    reference and the scoring identity derived from the URL disappears.
    """
    from agent.web.projection import _public_value
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _url_only_refs_with_generic_search_ids()
    projected = {
        **result,
        "itinerary": _public_value(
            result["itinerary"], key="itinerary", text_limit=12_000,
        ),
    }
    refs = projected["itinerary"]["inspiration_refs"]
    assert len(refs) == 2
    assert all(
        reference["url"].startswith("https://www.xiaohongshu.com/explore/")
        for reference in refs
    )
    assert all("?" not in reference["url"] for reference in refs)

    quality = evaluator.quality_report(
        projected, {"tools": ["search_notes"]}, events, messages=messages,
    )

    assert quality["content"]["nonempty_note_bodies"] == 2
    assert quality["content"]["inspiration_refs_bound"] == 2


def test_body_read_without_final_references_stays_unbound():
    """A read body alone must never count as a bound inspiration reference."""
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _url_only_refs_with_generic_search_ids()
    result["itinerary"]["inspiration_refs"] = []

    quality = evaluator.quality_report(
        result, {"tools": ["search_notes"]}, events, messages=messages,
    )

    assert quality["content"]["nonempty_note_bodies"] == 2
    assert quality["content"]["inspiration_refs_bound"] == 0
    assert quality["classification"] == "partial_verified"


def test_projected_identity_hash_mismatch_stays_unbound():
    """A projected reference whose URL no longer matches its identity is unbound."""
    from agent.web.projection import _public_value
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _url_only_refs_with_generic_search_ids()
    itinerary = deepcopy(result["itinerary"])
    itinerary["inspiration_refs"][0]["url"] = "https://www.xiaohongshu.com/explore/other-note"
    projected = {
        **result,
        "itinerary": _public_value(itinerary, key="itinerary", text_limit=12_000),
    }

    quality = evaluator.quality_report(
        projected, {"tools": ["search_notes"]}, events, messages=messages,
    )

    assert quality["content"]["inspiration_refs_bound"] == 1


def test_finalizer_references_remain_bound_when_legacy_binding_keys_differ(monkeypatch):
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _url_only_refs_with_generic_search_ids()
    monkeypatch.setattr(
        evaluator,
        "_rednote_body_bindings",
        lambda *_args: {
            "url-sha256:other-note-a": None,
            "url-sha256:other-note-b": None,
        },
    )

    quality = evaluator.quality_report(
        result, {"tools": ["search_notes"]}, events, messages=messages,
    )

    assert quality["content"]["nonempty_note_bodies"] == 2
    assert quality["content"]["inspiration_refs_bound"] == 2


def _redacted_url_only_refs_with_generic_search_ids():
    from scripts.evaluation.evaluate_travel_prompts import (
        _sanitize_rednote_events,
        _sanitize_rednote_messages,
    )

    result, messages, events = _url_only_refs_with_generic_search_ids()
    redacted_messages, _ = _sanitize_rednote_messages(messages)
    redacted_events, _ = _sanitize_rednote_events(events, messages)
    return result, redacted_messages, redacted_events


def test_redacted_identity_metadata_binds_inspiration_refs_without_body_data():
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _redacted_url_only_refs_with_generic_search_ids()

    references = evaluator._verified_redacted_pipeline_inspiration_refs(
        result["itinerary"], messages, events,
    )

    assert len(references) == 2
    assert evaluator._bound_inspiration_ref_count(
        result["itinerary"], {}, references,
    ) == 2
    assert all(reference["note_identity"].startswith("url-sha256:") for reference in references)
    quality = evaluator.quality_report(
        result, {"tools": ["search_notes"]}, events, messages=messages,
    )
    assert quality["content"]["inspiration_refs_bound"] == 2


def test_legacy_hash_matches_a_24_character_note_when_public_url_is_available():
    import hashlib

    from agent.itinerary.inspiration import collect_bound_inspiration_refs
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    note_id = "0123456789abcdef01234567"
    url = f"https://www.xiaohongshu.com/explore/{note_id}"
    result, messages, events = _direct_rednote_messages()
    search = json.loads(messages[1]["content"])
    search["data"][0]["url"] = url
    messages[1]["content"] = json.dumps(search)
    messages[2]["tool_calls"][0]["function"]["arguments"] = json.dumps({"url": url})
    detail = json.loads(messages[3]["content"])
    detail["data"]["url"] = url
    messages[3]["content"] = json.dumps(detail)
    events[2]["raw_arguments"] = {"url": url}
    result["itinerary"]["inspiration_refs"] = collect_bound_inspiration_refs(messages)
    safe_messages, _ = evaluator._sanitize_rednote_messages(messages)
    safe_events, _ = evaluator._sanitize_rednote_events(events, messages)
    modern_identity = f"note:{note_id}"
    legacy_identity = "url-sha256:" + hashlib.sha256(url.encode("utf-8")).hexdigest()
    safe_messages = json.loads(json.dumps(safe_messages).replace(modern_identity, legacy_identity))
    safe_events = json.loads(json.dumps(safe_events).replace(modern_identity, legacy_identity))
    for message in safe_messages:
        if message.get("role") == "tool":
            envelope = json.loads(message["content"])
            envelope["data"] = {"redacted": True}
            message["content"] = json.dumps(envelope)
    reference = result["itinerary"]["inspiration_refs"][0]
    reference["identity"] = reference["note_identity"] = legacy_identity
    reference["note_id"] = None
    reference.pop("evidence_id")

    quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, safe_events, messages=safe_messages)
    assert quality["content"]["nonempty_note_bodies"] == 1
    assert quality["content"]["inspiration_refs_bound"] == 1
    reference.pop("url")
    without_url = evaluator.quality_report(result, {"tools": ["search_notes"]}, safe_events, messages=safe_messages)
    assert without_url["content"]["inspiration_refs_bound"] == 0


def test_mixed_legacy_and_current_identity_counts_the_same_note_once():
    import hashlib

    from agent.itinerary.inspiration import collect_bound_inspiration_refs
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    note_id = "0123456789abcdef01234567"
    url = f"https://www.xiaohongshu.com/explore/{note_id}"
    result, messages, events = _direct_rednote_messages()
    search = json.loads(messages[1]["content"])
    search["data"][0]["url"] = url
    messages[1]["content"] = json.dumps(search)
    messages[2]["tool_calls"][0]["function"]["arguments"] = json.dumps({"url": url})
    detail = json.loads(messages[3]["content"])
    detail["data"]["url"] = url
    messages[3]["content"] = json.dumps(detail)
    events[2]["raw_arguments"] = {"url": url}
    result["itinerary"]["inspiration_refs"] = collect_bound_inspiration_refs(messages)
    safe_messages, _ = evaluator._sanitize_rednote_messages(messages)
    safe_events, _ = evaluator._sanitize_rednote_events(events, messages)
    second_search_call = deepcopy(safe_messages[0]["tool_calls"][0])
    second_search_call["id"] = "search-current"
    second_search_result = deepcopy(safe_messages[1])
    second_search_result["tool_call_id"] = "search-current"
    second_detail_call = deepcopy(safe_messages[2]["tool_calls"][0])
    second_detail_call["id"] = "detail-current"
    second_detail_result = deepcopy(safe_messages[3])
    second_detail_result["tool_call_id"] = "detail-current"
    current_events = deepcopy(safe_events)
    for event in current_events:
        event["call_id"] = "search-current" if event["call_id"] == "search-direct" else "detail-current"

    modern_identity = f"note:{note_id}"
    legacy_identity = "url-sha256:" + hashlib.sha256(url.encode("utf-8")).hexdigest()
    safe_messages = json.loads(json.dumps(safe_messages).replace(modern_identity, legacy_identity))
    safe_events = json.loads(json.dumps(safe_events).replace(modern_identity, legacy_identity))
    for index in (1, 3):
        envelope = json.loads(safe_messages[index]["content"])
        envelope["data"] = {"redacted": True}
        safe_messages[index]["content"] = json.dumps(envelope)
    safe_messages[0]["tool_calls"].append(second_search_call)
    safe_messages[2]["tool_calls"].append(second_detail_call)
    safe_messages.extend([second_search_result, second_detail_result])
    safe_events.extend(current_events)
    result["itinerary"]["inspiration_refs"][0]["evidence_id"] = "detail-current"
    legacy_reference = deepcopy(result["itinerary"]["inspiration_refs"][0])
    legacy_reference["identity"] = legacy_reference["note_identity"] = legacy_identity
    legacy_reference["note_id"] = None
    legacy_reference.pop("evidence_id")
    result["itinerary"]["inspiration_refs"].append(legacy_reference)

    quality = evaluator.quality_report(result, {"tools": ["search_notes"]}, safe_events, messages=safe_messages)
    assert quality["content"]["nonempty_note_bodies"] == 1
    assert quality["content"]["inspiration_refs_bound"] == 1


def _unmatched_direct_inspiration_candidate():
    from agent.integrations.content import note_identity_from_url

    url = "https://www.xiaohongshu.com/explore/direct-unmatched"
    identity = note_identity_from_url(url)
    return [{
        "identity": identity,
        "note_identity": identity,
        "note_id": None,
        "url": url,
        "label": "攻略灵感，仅供参考",
    }]


def test_quality_report_uses_redacted_identity_chain_when_direct_refs_do_not_bind(monkeypatch):
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _redacted_url_only_refs_with_generic_search_ids()
    direct_candidates = _unmatched_direct_inspiration_candidate()
    assert evaluator._bound_inspiration_ref_count(
        result["itinerary"], {}, direct_candidates,
    ) == 0
    monkeypatch.setattr(
        evaluator,
        "_verified_pipeline_inspiration_refs",
        lambda *_args: direct_candidates,
    )

    quality = evaluator.quality_report(
        result, {"tools": ["search_notes"]}, events, messages=messages,
    )

    assert quality["content"]["inspiration_refs_bound"] == 2


def test_quality_report_keeps_redacted_hash_mismatch_unbound(monkeypatch):
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _redacted_url_only_refs_with_generic_search_ids()
    reference = result["itinerary"]["inspiration_refs"][0]
    result["itinerary"]["inspiration_refs"] = [reference]
    target_identity = reference["note_identity"]
    detail_call = next(
        call
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
        if call.get("function", {}).get("name") == "rednote__get_note_content"
        and json.loads(call["function"]["arguments"]).get("note_identity") == target_identity
    )
    detail_result = next(
        message for message in messages
        if message.get("role") == "tool"
        and message.get("tool_call_id") == detail_call["id"]
    )
    envelope = json.loads(detail_result["content"])
    envelope["meta"]["note_identity_hashes"] = ["url-sha256:" + "0" * 64]
    detail_result["content"] = json.dumps(envelope)
    detail_event = next(
        event for event in events
        if event.get("event") == "tool_result"
        and event.get("call_id") == detail_call["id"]
    )
    detail_event["note_identity_hashes"] = ["url-sha256:" + "0" * 64]
    monkeypatch.setattr(
        evaluator,
        "_verified_pipeline_inspiration_refs",
        lambda *_args: _unmatched_direct_inspiration_candidate(),
    )

    quality = evaluator.quality_report(
        result, {"tools": ["search_notes"]}, events, messages=messages,
    )

    assert evaluator._verified_redacted_pipeline_inspiration_refs(
        result["itinerary"], messages, events,
    ) == []
    assert quality["content"]["inspiration_refs_bound"] == 0


@pytest.mark.parametrize(
    "failure",
    [
        "search_hashes_missing",
        "search_failed",
        "duplicate_search_call",
        "duplicate_search_result",
        "detail_call_identity_missing",
        "detail_call_identity_mismatch",
        "detail_result_hash_missing",
        "detail_result_hash_mismatch",
        "detail_body_unavailable",
        "detail_body_marker_missing",
        "detail_failed",
        "duplicate_detail_call",
        "duplicate_detail_result",
        "reference_identity_not_in_search",
    ],
)
def test_redacted_identity_metadata_rejects_missing_failed_or_ambiguous_chains(failure):
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _redacted_url_only_refs_with_generic_search_ids()
    target_identity = result["itinerary"]["inspiration_refs"][0]["note_identity"]

    def message_result(call_id):
        return next(
            message for message in messages
            if message.get("role") == "tool" and message.get("tool_call_id") == call_id
        )

    def event_result(call_id):
        return next(
            event for event in events
            if event.get("event") == "tool_result" and event.get("call_id") == call_id
        )

    if failure in {
        "search_hashes_missing", "search_failed", "duplicate_search_call",
        "duplicate_search_result",
    }:
        result_message = message_result("synthetic-search")
        envelope = json.loads(result_message["content"])
        if failure == "search_hashes_missing":
            envelope["meta"]["note_identity_hashes"] = []
            result_message["content"] = json.dumps(envelope)
        elif failure == "search_failed":
            envelope["ok"] = False
            result_message["content"] = json.dumps(envelope)
            event_result("synthetic-search")["ok"] = False
        elif failure == "duplicate_search_call":
            assistant = next(message for message in messages if message.get("role") == "assistant")
            call = next(call for call in assistant["tool_calls"] if call.get("id") == "synthetic-search")
            assistant["tool_calls"].append(deepcopy(call))
            call_event = next(
                event for event in events
                if event.get("event") == "tool_call" and event.get("call_id") == "synthetic-search"
            )
            events.append(deepcopy(call_event))
        else:
            messages.append(deepcopy(result_message))
            events.append(deepcopy(event_result("synthetic-search")))
    elif failure == "detail_call_identity_missing":
        call = next(
            call for message in messages if message.get("role") == "assistant"
            for call in message.get("tool_calls") or []
            if call.get("id") == "synthetic-detail-1"
        )
        arguments = json.loads(call["function"]["arguments"])
        arguments.pop("note_identity")
        call["function"]["arguments"] = json.dumps(arguments)
    elif failure == "detail_call_identity_mismatch":
        call = next(
            call for message in messages if message.get("role") == "assistant"
            for call in message.get("tool_calls") or []
            if call.get("id") == "synthetic-detail-1"
        )
        arguments = json.loads(call["function"]["arguments"])
        arguments["note_identity"] = "url-sha256:" + "0" * 64
        call["function"]["arguments"] = json.dumps(arguments)
    elif failure in {
        "detail_result_hash_missing", "detail_result_hash_mismatch",
        "detail_body_unavailable", "detail_failed",
    }:
        result_message = message_result("synthetic-detail-1")
        envelope = json.loads(result_message["content"])
        event = event_result("synthetic-detail-1")
        if failure == "detail_result_hash_missing":
            envelope["meta"]["note_identity_hashes"] = []
            event["note_identity_hashes"] = []
        elif failure == "detail_result_hash_mismatch":
            wrong_identity = "url-sha256:" + "0" * 64
            envelope["meta"]["note_identity_hashes"] = [wrong_identity]
            event["note_identity_hashes"] = [wrong_identity]
        elif failure == "detail_body_unavailable":
            envelope["meta"]["body_available"] = False
            event["body_available"] = False
        elif failure == "detail_body_marker_missing":
            event.pop("body_available")
        else:
            envelope["ok"] = False
            event["ok"] = False
        result_message["content"] = json.dumps(envelope)
    elif failure == "duplicate_detail_call":
        assistant = next(message for message in messages if message.get("role") == "assistant")
        call = next(call for call in assistant["tool_calls"] if call.get("id") == "synthetic-detail-1")
        assistant["tool_calls"].append(deepcopy(call))
        call_event = next(
            event for event in events
            if event.get("event") == "tool_call" and event.get("call_id") == "synthetic-detail-1"
        )
        events.append(deepcopy(call_event))
    elif failure == "duplicate_detail_result":
        result_message = message_result("synthetic-detail-1")
        messages.append(deepcopy(result_message))
        events.append(deepcopy(event_result("synthetic-detail-1")))
    else:
        reference = result["itinerary"]["inspiration_refs"][0]
        reference["note_identity"] = "url-sha256:" + "0" * 64
        reference["identity"] = reference["note_identity"]

    references = evaluator._verified_redacted_pipeline_inspiration_refs(
        result["itinerary"], messages, events,
    )

    assert target_identity not in {reference["note_identity"] for reference in references}


def test_rednote_persistence_sanitizers_keep_only_markers_hashes_and_counts():
    from scripts.evaluation.evaluate_travel_prompts import (
        _sanitize_rednote_events,
        _sanitize_rednote_messages,
    )

    _result, messages, events = _direct_rednote_messages()
    sanitized_messages, message_counts = _sanitize_rednote_messages(messages)
    sanitized_events, event_counts = _sanitize_rednote_events(events)
    messages_json = json.dumps(sanitized_messages, ensure_ascii=False)
    events_json = json.dumps(sanitized_events, ensure_ascii=False)

    assert "private source text for offline regression" not in messages_json
    assert "private search snippet for offline regression" not in messages_json
    assert "https://www.xiaohongshu.com/explore/direct-note" in messages_json
    assert "xiaohongshu.com" not in events_json
    assert "xsec_token" not in messages_json + events_json
    assert "杭州慢游" not in messages_json + events_json
    assert "raw_ref" not in messages_json
    assert "url-sha256:" in messages_json + events_json
    assert message_counts["payload_messages_redacted"] == 2
    assert message_counts["body_fields_redacted"] >= 1
    assert message_counts["snippet_fields_redacted"] >= 1
    assert event_counts["rednote_events_redacted"] >= 1
    assert event_counts["url_arguments_hashed"] == 1
    assert "private source text for offline regression" in json.dumps(messages, ensure_ascii=False)


def test_redacted_cards_bind_semantic_ids_without_saving_source_text_or_signatures():
    from agent.itinerary.inspiration import collect_bound_inspiration_refs
    from scripts.evaluation import evaluate_travel_prompts as evaluator

    result, messages, events = _url_only_refs_with_generic_search_ids()
    search = json.loads(messages[1]["content"])
    note_ids = ("0123456789abcdef01234567", "1123456789abcdef01234567")
    for index, (card, note_id) in enumerate(zip(search["data"]["items"], note_ids, strict=True), 1):
        card.update({
            "url": f"https://www.xiaohongshu.com/explore/{note_id}?xsec_token=fixture-secret#private",
            "note_id": note_id,
            "snippet": "private search snippet",
            "body": "private card body",
            "extra": "private metadata",
        })
        detail_url = f"https://www.xiaohongshu.com/discovery/item/{note_id}?xsec_token=fixture-secret"
        messages[0]["tool_calls"][index]["function"]["arguments"] = json.dumps({"url": detail_url})
        envelope = json.loads(messages[index + 1]["content"])
        envelope["data"].update({"url": detail_url, "note_id": note_id, "content": "private detail body"})
        messages[index + 1]["content"] = json.dumps(envelope)
        events[2 * index]["raw_arguments"] = {"url": detail_url}
    messages[1]["content"] = json.dumps(search)
    original = deepcopy(messages)
    result["itinerary"]["inspiration_refs"] = collect_bound_inspiration_refs(messages)
    assert len(result["itinerary"]["inspiration_refs"]) == 2

    sanitized, _ = evaluator._sanitize_rednote_messages(messages)
    sanitized_events, _ = evaluator._sanitize_rednote_events(events, messages)
    references = collect_bound_inspiration_refs(sanitized)
    persisted = json.dumps(sanitized, ensure_ascii=False)
    assert len(references) == 2
    assert {ref["note_identity"] for ref in references} == {f"note:{note_id}" for note_id in note_ids}
    assert len(evaluator._verified_redacted_pipeline_inspiration_refs(
        result["itinerary"], sanitized, sanitized_events,
    )) == 2
    assert all(text not in persisted for text in (
        "fixture-secret", "xsec_token", "private search snippet", "private card body",
        "private detail body", "private metadata", "#private",
    ))
    search_data = json.loads(sanitized[1]["content"])["data"]
    assert len(search_data["cards"]) == 2
    assert all(card["snippet"] == card["body"] == "" for card in search_data["cards"])
    assert all("?" not in card["url"] for card in search_data["cards"])
    detail_data = json.loads(sanitized[2]["content"])["data"]
    assert detail_data["note_id"] == note_ids[0]
    assert detail_data["url"].endswith(f"/discovery/item/{note_ids[0]}")
    assert messages == original
    twice_sanitized, _ = evaluator._sanitize_rednote_messages(sanitized)
    assert len(collect_bound_inspiration_refs(twice_sanitized)) == 2


def test_redaction_does_not_upgrade_unavailable_body_to_a_reference():
    from agent.itinerary.inspiration import collect_bound_inspiration_refs
    from scripts.evaluation.evaluate_travel_prompts import _sanitize_rednote_messages

    _result, messages, _events = _direct_rednote_messages()
    detail = json.loads(messages[3]["content"])
    detail["meta"]["body_available"] = False
    messages[3]["content"] = json.dumps(detail)
    sanitized, _ = _sanitize_rednote_messages(messages)
    assert json.loads(sanitized[3]["content"])["meta"]["body_available"] is False
    assert collect_bound_inspiration_refs(sanitized) == []


def test_redacted_reference_rejects_conflicting_detail_note_identity():
    from agent.itinerary.inspiration import collect_bound_inspiration_refs
    from scripts.evaluation.evaluate_travel_prompts import _sanitize_rednote_messages

    _result, messages, _events = _direct_rednote_messages()
    note_id = "0123456789abcdef01234567"
    other_id = "1123456789abcdef01234567"
    url = f"https://www.xiaohongshu.com/explore/{note_id}"
    search = json.loads(messages[1]["content"])
    search["data"][0].update({"url": url, "note_id": note_id})
    messages[1]["content"] = json.dumps(search)
    messages[2]["tool_calls"][0]["function"]["arguments"] = json.dumps({"url": url})
    detail = json.loads(messages[3]["content"])
    detail["data"].update({"url": url, "note_id": other_id})
    messages[3]["content"] = json.dumps(detail)

    sanitized, _ = _sanitize_rednote_messages(messages)
    assert collect_bound_inspiration_refs(sanitized) == []


def test_redacted_reference_accepts_matching_detail_id_without_detail_url():
    from agent.itinerary.inspiration import collect_bound_inspiration_refs
    from scripts.evaluation.evaluate_travel_prompts import _sanitize_rednote_messages

    _result, messages, _events = _direct_rednote_messages(response_url=None)
    note_id = "0123456789abcdef01234567"
    url = f"https://www.xiaohongshu.com/explore/{note_id}"
    search = json.loads(messages[1]["content"])
    search["data"][0]["url"] = url
    messages[1]["content"] = json.dumps(search)
    messages[2]["tool_calls"][0]["function"]["arguments"] = json.dumps({"url": url})
    detail = json.loads(messages[3]["content"])
    detail["data"]["note_id"] = note_id
    messages[3]["content"] = json.dumps(detail)

    sanitized, _ = _sanitize_rednote_messages(messages)
    assert len(collect_bound_inspiration_refs(sanitized)) == 1


def test_redacted_arguments_do_not_override_an_invalid_or_conflicting_url():
    from scripts.evaluation.evaluate_travel_prompts import _detail_argument_identity

    note_id = "0123456789abcdef01234567"
    assert _detail_argument_identity({
        "redacted": True, "url": "https://outside.example/n", "note_identity": f"note:{note_id}",
    }) is None
    assert _detail_argument_identity({
        "redacted": True, "url": f"https://www.xiaohongshu.com/explore/{note_id}",
        "note_identity": "note:1123456789abcdef01234567",
    }) is None


@pytest.mark.parametrize("untrusted_url", [
    "https://outside.example/explore/0123456789abcdef01234567",
    "https://www.xiaohongshu.com/unknown/0123456789abcdef01234567",
])
def test_redaction_does_not_turn_an_invalid_response_url_into_missing_identity(untrusted_url):
    from agent.itinerary.inspiration import collect_bound_inspiration_refs
    from scripts.evaluation.evaluate_travel_prompts import _sanitize_rednote_messages

    _result, messages, _events = _direct_rednote_messages(response_url=untrusted_url)
    sanitized, _ = _sanitize_rednote_messages(messages)
    assert json.loads(sanitized[3]["content"])["data"]["identity_rejected"] is True
    assert collect_bound_inspiration_refs(sanitized) == []


def test_redacted_cards_reject_untrusted_urls_and_remove_extra_fields():
    from scripts.evaluation.evaluate_travel_prompts import _redacted_note_data

    safe = _redacted_note_data({"items": [
        {"url": "https://evil.test/explore/n?token=secret", "snippet": "private"},
        {"url": "https://www.xiaohongshu.com/explore/n/extra?token=secret", "body": "private"},
        {"url": "https://www.xiaohongshu.com/explore/n?token=secret#fragment", "title": "private"},  # public-scan: synthetic-fixture
    ]}, search=True)

    assert safe == {"redacted": True, "cards": [{
        "url": "https://www.xiaohongshu.com/explore/n", "snippet": "", "body": "",
    }]}


def test_rednote_artifact_cleanup_replaces_only_exact_search_artifact(tmp_path):
    from scripts.evaluation.evaluate_travel_prompts import (
        _redact_external_rednote_artifacts,
    )

    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    target = artifact_dir / "rednote_search_notes_ab12cd34.txt"
    target.write_text("private search result", encoding="utf-8")
    untouched = artifact_dir / "other_tool_ab12cd34.txt"
    untouched.write_text("leave alone", encoding="utf-8")
    messages = [{
        "role": "tool",
        "content": json.dumps({
            "ok": True,
            "tool": "rednote__search_notes",
            "meta": {"raw_ref": "artifact://artifacts/rednote_search_notes_ab12cd34.txt"},
            "data": [],
        }),
    }]

    counts = _redact_external_rednote_artifacts(messages, tmp_path)

    assert counts["external_artifacts_redacted"] == 1
    assert "private search result" not in target.read_text(encoding="utf-8")
    assert "redacted" in target.read_text(encoding="utf-8")
    assert untouched.read_text(encoding="utf-8") == "leave alone"


def test_rednote_artifact_cleanup_replaces_exact_detail_body_artifact(tmp_path):
    from scripts.evaluation.evaluate_travel_prompts import (
        _redact_external_rednote_artifacts,
    )

    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    target = artifact_dir / "rednote_get_note_content_ab12cd34.txt"
    target.write_text("private detail body", encoding="utf-8")
    unrelated = artifact_dir / "rednote_get_note_content_ab12cd35.txt"
    unrelated.write_text("other detail body", encoding="utf-8")
    messages = [{
        "role": "tool",
        "content": json.dumps({
            "ok": True,
            "tool": "rednote__get_note_content",
            "meta": {"raw_ref": "artifact://artifacts/rednote_get_note_content_ab12cd34.txt"},
            "data": {"preview": "body available"},
        }),
    }]

    counts = _redact_external_rednote_artifacts(messages, tmp_path)

    assert counts["external_artifacts_redacted"] == 1
    assert counts["detail_artifacts_redacted"] == 1
    assert "private detail body" not in target.read_text(encoding="utf-8")
    assert "redacted" in target.read_text(encoding="utf-8")
    assert unrelated.read_text(encoding="utf-8") == "other detail body"


def test_rednote_artifact_cleanup_rejects_paths_outside_exact_allowlist(tmp_path):
    from scripts.evaluation.evaluate_travel_prompts import (
        _redact_external_rednote_artifacts,
    )

    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    target = artifact_dir / "rednote_search_notes_ab12cd34.txt"
    target.write_text("private search result", encoding="utf-8")
    messages = [{
        "role": "tool",
        "content": json.dumps({
            "ok": True,
            "tool": "rednote__search_notes",
            "meta": {"raw_ref": "artifact://artifacts/other_tool_ab12cd34.txt"},
            "data": [],
        }),
    }]

    counts = _redact_external_rednote_artifacts(messages, tmp_path)

    assert counts["external_references_rejected"] == 1
    assert target.read_text(encoding="utf-8") == "private search result"


def test_rednote_sanitizer_redacts_assistant_copy_of_detail_body():
    from scripts.evaluation.evaluate_travel_prompts import _sanitize_rednote_messages

    _result, messages, _events = _direct_rednote_messages()
    messages.append({"role": "assistant", "content": "Quoted: " + "private source text for offline regression"})

    sanitized, counts = _sanitize_rednote_messages(messages)
    serialized = json.dumps(sanitized, ensure_ascii=False)

    assert "private source text for offline regression" not in serialized
    assert counts["assistant_body_overlap_count"] == 1


def _bound_note_ref(*, note_id="note-1", url="https://www.xiaohongshu.com/explore/note-1"):
    from agent.integrations.content import note_identity_from_url

    identity = note_identity_from_url(url)
    return {
        "identity": f"note:{note_id}" if note_id else identity,
        "note_id": note_id,
        "note_identity": identity,
        "title": "杭州慢游",
        "url": url,
        "label": "攻略灵感，仅供参考",
    }


@pytest.mark.parametrize("reference,expected_classification", [
    (_bound_note_ref(), "complete_verified"),
    (None, "partial_verified"),
    (_bound_note_ref(note_id="different-note"), "partial_verified"),
    (_bound_note_ref(url="https://www.xiaohongshu.com/explore/different-note"), "partial_verified"),
])
def test_complete_note_gate_requires_itinerary_reference_to_same_bound_identity(
    reference, expected_classification,
):
    messages, events = _rednote_identity_messages()
    itinerary = {
        "answer": "离线测试行程",
        "request_summary": {"destination": "杭州"},
        "days": [{"date": "2026-10-27", "items": []}],
        "inspiration_refs": [reference] if reference else [],
    }

    quality = quality_report(
        {"status": "submitted", "itinerary": itinerary},
        {"tools": ["search_notes"]}, [*events, _OUTPUT_VALIDATED], messages=messages,
    )

    assert quality["content"]["nonempty_note_bodies"] == 1
    assert quality["content"]["inspiration_refs_bound"] == int(
        reference is not None and reference["identity"] == "note:note-1"
        and reference["note_id"] == "note-1"
        and reference["note_identity"] == _bound_note_ref()["note_identity"]
    )
    assert quality["classification"] == expected_classification


def test_quality_gate_accepts_intentional_clarification_and_honest_partial():
    # 交付线已放宽：partial_verified 只要不造假、不漏地点就算合格。
    clarification = {
        "expected": {"clarify": True}, "failures": [], "source_snapshot_valid": True,
        "quality": {"classification": "needs_information", "flow": {"flow_passed": True}},
    }
    partial = {
        "expected": {}, "failures": [], "source_snapshot_valid": True,
        "quality": {
            "classification": "partial_verified", "flow": {"flow_passed": True},
            "content": {"final_output_validated": True, "requested_places_required": 0, "unsupported_tool_claims": 0},
        },
    }
    dishonest = {
        "expected": {}, "failures": [], "source_snapshot_valid": True,
        "quality": {
            "classification": "partial_verified", "flow": {"flow_passed": True},
            "content": {"unsupported_tool_claims": 3},
        },
    }
    assert quality_gate_pass(clarification)
    assert quality_gate_pass(partial)
    assert not quality_gate_pass(dishonest)


@pytest.mark.parametrize("failure", [
    {"status": "failed"}, {"failure_count": 1}, {"source_snapshot_valid": False},
])
def test_failed_clarification_cannot_pass_quality_gate(failure):
    entry = {"expected": {"clarify": True}, "quality": {"classification": "needs_information"}}
    entry.update(failure)
    assert not quality_gate_pass(entry)


def test_normal_and_degraded_suites_keep_exact_acceptance_shape_and_future_case():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    normal = load_suite(root / "eval/local_acceptance_cases.json")
    degraded = load_suite(root / "eval/degraded_acceptance_cases.json")
    turns = [turn for case in normal for turn in case["turns"]]
    clarifications = sum(bool(turn.get("expected", {}).get("clarify")) for turn in turns)

    assert len(normal) == 10
    assert len(turns) == 16
    assert sum(len(case["turns"]) == 1 for case in normal) == 5
    assert sum(len(case["turns"]) > 1 for case in normal) == 5
    assert clarifications == 6
    assert len(turns) - clarifications == 10
    assert all(case["id"] != "full-xian-future" for case in normal)

    preserved = json.loads(
        (root / "tests/fixtures/future_acceptance_case.json")
        .read_text(encoding="utf-8")
    )
    assert [case for case in degraded if case["id"] == "full-xian-future"] == preserved


def test_source_fingerprint_changes_when_suite_or_code_changes(tmp_path):
    (tmp_path / "agent").mkdir()
    (tmp_path / "scripts/evaluation").mkdir(parents=True)
    (tmp_path / "config").mkdir()
    (tmp_path / "agent/a.py").write_text("value = 1", encoding="utf-8")
    (tmp_path / "scripts/evaluation/evaluate_travel_prompts.py").write_text("version = 1", encoding="utf-8")
    (tmp_path / "config/llm_profiles.yaml").write_text("profiles: []", encoding="utf-8")
    suite = tmp_path / "suite.json"
    suite.write_text("[]", encoding="utf-8")
    first = source_hashes(tmp_path, suite)
    suite.write_text("[{}]", encoding="utf-8")
    second = source_hashes(tmp_path, suite)
    assert first != second
    assert "suite.json" in first


def test_source_fingerprint_includes_saved_amap_walking_fixture(tmp_path):
    fixture = tmp_path / "tests" / "fixtures" / "amap_walking_routes_v14.json"
    fixture.parent.mkdir(parents=True)
    fixture.write_text('{"routes":[]}', encoding="utf-8")
    suite = tmp_path / "suite.json"
    suite.write_text("[]", encoding="utf-8")

    hashes = source_hashes(tmp_path, suite)

    assert "tests/fixtures/amap_walking_routes_v14.json" in hashes


@pytest.mark.parametrize("filename", ["config/mcp_servers.yaml", "scripts/rednote/rednote_session.cjs", "requirements.lock"])
def test_source_fingerprint_covers_tool_runtime_and_dependencies(tmp_path, filename):
    path = tmp_path / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("version: 1", encoding="utf-8")
    suite = tmp_path / "suite.json"
    suite.write_text("[]", encoding="utf-8")
    first = source_hashes(tmp_path, suite)
    path.write_text("version: 2", encoding="utf-8")
    assert filename in first
    assert source_hashes(tmp_path, suite) != first


def test_checks_reject_fabricated_completed_itinerary_for_clarification():
    result = {"status": "submitted", "answer": "已安排", "itinerary": {"request_summary": {}}}
    assert check_turn(result, {"clarify": True}, []) == ["incomplete_request_produced_itinerary"]


def test_loop_fallback_with_draft_is_not_a_completed_plan():
    result = {"status": "loop_detected", "itinerary": {"request_summary": {"destination": "苏州"}}}
    assert check_turn(result, {"destination": "苏州"}, []) == ["run_status:loop_detected"]


@pytest.mark.parametrize("live_dates", [False, True])
def test_followup_slots_survive_all_saved_turns_without_summary(tmp_path, live_dates):
    from datetime import date, timedelta
    from pathlib import Path

    from agent.planning.intent import (
        clarification_slots,
        parse_intent,
        resolve_followup,
    )

    suite = Path(__file__).resolve().parents[2] / "eval/local_acceptance_cases.json"
    if live_dates:
        suite = materialize_live_suite(suite, tmp_path / "live.json", date(2026, 11, 20))
    cases = load_suite(suite)
    for case in cases:
        history = []
        for turn in case["turns"]:
            query = resolve_followup(turn["query"], history)
            slots = parse_intent(query)
            if slots.get("start_date") and slots.get("days") and not slots.get("end_date"):
                slots["end_date"] = (date.fromisoformat(slots["start_date"]) + timedelta(days=slots["days"] - 1)).isoformat()
            expected = turn["expected"]
            if expected.get("clarify"):
                assert clarification_slots(query, slots), case["id"]
            else:
                for key in ("origin", "destination", "start_date", "end_date", "travelers", "budget_cny"):
                    assert slots.get(key) == expected[key], (case["id"], key, slots)
                assert not clarification_slots(query, slots)
                if case["id"] == "partial-hangzhou-origin":
                    assert "65岁长辈" in query
                    assert "午休" in query
            history.extend([{"role": "system", "content": "system"}, {"role": "user", "content": query}])


def test_source_fingerprint_changes_when_a_runtime_dependency_lock_changes(tmp_path):
    from scripts.evaluation.evaluate_travel_prompts import source_hashes

    dep = tmp_path / ".mcp" / "rail"
    dep.mkdir(parents=True)
    lock = dep / "package-lock.json"
    lock.write_text('{"lockfileVersion":3}', encoding="utf-8")
    suite = tmp_path / "cases.json"
    suite.write_text("[]", encoding="utf-8")
    before = source_hashes(tmp_path, suite)
    lock.write_text('{"lockfileVersion":3,"packages":{}}', encoding="utf-8")
    assert before != source_hashes(tmp_path, suite)
    assert ".mcp/rail/package-lock.json" in before



def test_partial_verdict_names_every_failing_gate():
    """A partial verdict must list the condition, and the budget detail."""
    itinerary = {
        "request_summary": {"destination": "苏州", "budget_cny": 800},
        "days": [],
        "transport": [],
        "budget_estimate": {
            "total_cny": 806,
            "breakdown": [{"item": "交通与住宿估算", "amount_cny": 806}],
        },
        "inspiration_refs": [],
    }
    report = quality_report(
        {"status": "submitted", "itinerary": itinerary, "issues": []},
        {"destination": "苏州", "budget_cny": 800},
        [],
        [],
    )
    assert report["classification"] == "partial_verified"
    assert "budget_within_request" in report["content"]["gate_failures"]
    assert report["content"]["gate_failure_detail"] == {
        "budget_overage_cny": 6.0,
        "budget_estimated_cny": 806.0,
        "budget_requested_cny": 800.0,
    }


def test_gate_has_no_failures_when_budget_fits():
    itinerary = {
        "request_summary": {"destination": "苏州", "budget_cny": 900},
        "days": [],
        "transport": [],
        "budget_estimate": {
            "total_cny": 806,
            "breakdown": [{"item": "交通与住宿估算", "amount_cny": 806}],
        },
        "inspiration_refs": [],
    }
    report = quality_report(
        {"status": "submitted", "itinerary": itinerary, "issues": []},
        {"destination": "苏州", "budget_cny": 900},
        [],
        [],
    )
    assert "budget_within_request" not in report["content"]["gate_failures"]
    assert "gate_failure_detail" not in report["content"]


def test_evaluator_multi_city_segments_rail_and_weather_expectations():
    expected = {
        "origin": "上海",
        "destination": "杭州",
        "start_date": "2026-11-21",
        "end_date": "2026-11-23",
        "city_segments": [
            {"city": "苏州", "days": 1},
            {"city": "杭州", "days": 2},
        ],
        "tools": ["weather_forecast", "rail__"],
    }
    itinerary = {
        "answer": "多城行程",
        "request_summary": {
            "origin": "上海",
            "destination": "杭州",
            "start_date": "2026-11-21",
            "end_date": "2026-11-23",
        },
        "days": [
            {"date": "2026-11-21", "weather": {"source": {"kind": "tool"}}, "items": []},
            {"date": "2026-11-22", "weather": {"source": {"kind": "tool"}}, "items": []},
            {"date": "2026-11-23", "weather": {"source": {"kind": "tool"}}, "items": []},
        ],
        "transport_coverage": [
            {"id": "cov-r1", "day_index": 0, "date": "2026-11-21", "from_name": "上海虹桥", "to_name": "苏州", "mode": "rail", "kind": "intercity", "status": "verified", "evidence_id": "r1"},
            {"id": "cov-r2", "day_index": 1, "date": "2026-11-22", "from_name": "苏州", "to_name": "杭州东", "mode": "rail", "kind": "intercity", "status": "verified", "evidence_id": "r2"},
            {"id": "cov-r3", "day_index": 2, "date": "2026-11-23", "from_name": "杭州东", "to_name": "上海虹桥", "mode": "rail", "kind": "intercity", "status": "verified", "evidence_id": "r3"},
        ],
    }
    events = [
        {"event": "tool_call", "name": "open_meteo__weather_forecast", "id": "w1",
         "raw_arguments": {"start_date": "2026-11-21", "end_date": "2026-11-21"}},
        {"event": "tool_result", "name": "open_meteo__weather_forecast", "tool_call_id": "w1", "ok": True},
        {"event": "tool_call", "name": "open_meteo__weather_forecast", "id": "w2",
         "raw_arguments": {"start_date": "2026-11-22", "end_date": "2026-11-23"}},
        {"event": "tool_result", "name": "open_meteo__weather_forecast", "tool_call_id": "w2", "ok": True},
        {"event": "tool_call", "name": "rail__get-tickets", "id": "r1",
         "raw_arguments": {"fromStation": "上海", "toStation": "苏州", "date": "2026-11-21"}},
        {"event": "tool_result", "name": "rail__get-tickets", "tool_call_id": "r1", "ok": True},
        {"event": "tool_call", "name": "rail__get-tickets", "id": "r2",
         "raw_arguments": {"fromStation": "苏州", "toStation": "杭州", "date": "2026-11-22"}},
        {"event": "tool_result", "name": "rail__get-tickets", "tool_call_id": "r2", "ok": True},
        {"event": "tool_call", "name": "rail__get-tickets", "id": "r3",
         "raw_arguments": {"fromStation": "杭州", "toStation": "上海", "date": "2026-11-23"}},
        {"event": "tool_result", "name": "rail__get-tickets", "tool_call_id": "r3", "ok": True},
        _OUTPUT_VALIDATED,
    ]
    from agent.itinerary.assembler import RailOption, build_rail_transport_leg
    from tests.itinerary.test_multi_city import _rail_ok, _tool_turn

    itinerary["transport"] = [
        build_rail_transport_leg(
            RailOption(
                evidence_id="r1", travel_date="2026-11-21", train_code="G7006",
                from_station="上海虹桥", to_station="苏州", departure_time="08:00",
                arrival_time="08:30", depart_min=480, arrive_min=510, duration_min=30,
                seat="二等座", fare_cny=35.0, availability="有",
            ),
            day_index=0,
        ),
        build_rail_transport_leg(
            RailOption(
                evidence_id="r2", travel_date="2026-11-22", train_code="G7385",
                from_station="苏州", to_station="杭州东", departure_time="07:30",
                arrival_time="08:50", depart_min=450, arrive_min=530, duration_min=80,
                seat="二等座", fare_cny=118.0, availability="有",
            ),
            day_index=1,
        ),
        build_rail_transport_leg(
            RailOption(
                evidence_id="r3", travel_date="2026-11-23", train_code="G7528",
                from_station="杭州东", to_station="上海虹桥", departure_time="17:40",
                arrival_time="18:33", depart_min=1060, arrive_min=1113, duration_min=53,
                seat="二等座", fare_cny=73.0, availability="有",
            ),
            day_index=2,
        ),
    ]
    messages = [
        {"role": "user", "content": "2026-11-21至2026-11-23，从上海出发先去苏州玩1天，再去杭州玩2天"},
        *_tool_turn("r1", "rail__get-tickets", {"date": "2026-11-21", "fromStation": "上海", "toStation": "苏州"},
                    _rail_ok("2026-11-21", "G7006", "上海虹桥", "苏州", "08:00", "08:30", "00:30", 35.0)),
        *_tool_turn("r2", "rail__get-tickets", {"date": "2026-11-22", "fromStation": "苏州", "toStation": "杭州"},
                    _rail_ok("2026-11-22", "G7385", "苏州", "杭州东", "07:30", "08:50", "01:20", 118.0)),
        *_tool_turn("r3", "rail__get-tickets", {"date": "2026-11-23", "fromStation": "杭州", "toStation": "上海"},
                    _rail_ok("2026-11-23", "G7528", "杭州东", "上海虹桥", "17:40", "18:33", "00:53", 73.0)),
    ]
    result = {"status": "submitted", "itinerary": itinerary, "issues": []}
    assert check_turn(result, expected, events) == []
    quality = quality_report(result, expected, events, messages)
    content = quality["content"]
    assert content["weather_days_verified"] == 3
    assert content["weather_days_required"] == 3
    assert content["rail_directions_required"] == 3
    assert content["rail_directions_with_successful_result"] == 3
    assert content["selected_rail_legs_required"] == 3
    assert content["selected_rail_legs_with_evidence"] == 3
    assert quality["classification"] == "complete_verified"

    # Dropping the intermediate transfer call (苏州 -> 杭州) must be caught.
    without_mid = [e for e in events if e.get("id") != "r2" and e.get("tool_call_id") != "r2"]
    failures_mid = check_turn(result, expected, without_mid)
    assert "rail_direction_not_queried:苏州->杭州:2026-11-22" in failures_mid

    # Multi-city day count mismatch must be flagged.
    short_result = {"status": "submitted", "itinerary": {**itinerary, "days": itinerary["days"][:2]}}
    assert "city_segments_days_mismatch:2!=3" in check_turn(short_result, expected, events)


@pytest.mark.asyncio
async def test_evaluator_one_way_single_and_multi_city_quality_gate():
    from agent.itinerary.assembler import (
        assemble_provisional_itinerary,
        finalize_assembled_itinerary,
        supports_deterministic_assembly,
    )
    from agent.itinerary.pipeline import finalize_output
    from agent.maps.enrichment import complete_map_evidence
    from tests.itinerary.test_multi_city import (
        _city_weather_turns,
        _diandian_mc_turn,
        _mc_map_table,
        _rail_ok,
        _replay_map,
        _tool_turn,
    )

    query = (
        "2026-11-21至2026-11-23，先去苏州玩1天，再去杭州玩2天，1名成人，预算2500元，"
        "乘坐高铁二等座，想去拙政园和西湖。每天只安排2个景点。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_city_weather_turns([
            ("苏州", 31.299379, 120.619585, ["2026-11-21"]),
            ("杭州", 30.274084, 120.155070, ["2026-11-22", "2026-11-23"]),
        ]),
        *_tool_turn(
            "rail_sz_hz",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "苏州", "toStation": "杭州"},
            _rail_ok("2026-11-22", "G7385", "苏州", "杭州东", "07:30", "08:50", "01:20", 118.0),
        ),
        *_diandian_mc_turn("苏州推荐拙政园与平江路（松鼠鳜鱼）；杭州推荐西湖、孤山、河坊街与南宋御街（片儿川）。"),
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    raw_plan = {
        "days": [
            {"sights": [{"name": "拙政园", "tips": "游览苏州园林名胜"}, {"name": "平江路", "tips": "漫步历史水巷"}], "meal_tip": "尝松鼠鳜鱼，现场按口味自选。"},
            {"sights": [{"name": "西湖", "tips": "沿湖漫步看秋景"}, {"name": "孤山", "tips": "游览西泠印社"}], "meal_tip": "尝片儿川，现场按口味自选。"},
            {"sights": [{"name": "河坊街", "tips": "逛老字号街区"}, {"name": "南宋御街", "tips": "感受南宋古巷风貌"}], "meal_tip": "尝片儿川，现场按口味自选。"},
        ],
        "lodging_area": "凤起路地铁周边",
        "notes": [],
    }
    prov = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(prov, work_msgs, _replay_map(_mc_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    finalized, issues = finalize_output(assembled, work_msgs, render_answer=True)
    assert issues == [], issues

    # Build events matching the executed rail & weather tool calls plus final validation.
    events = [
        {"event": "tool_call", "name": "open_meteo__weather_forecast", "id": "w_sz",
         "raw_arguments": {"start_date": "2026-11-21", "end_date": "2026-11-21"}},
        {"event": "tool_result", "name": "open_meteo__weather_forecast", "tool_call_id": "w_sz", "ok": True},
        {"event": "tool_call", "name": "open_meteo__weather_forecast", "id": "w_hz",
         "raw_arguments": {"start_date": "2026-11-22", "end_date": "2026-11-23"}},
        {"event": "tool_result", "name": "open_meteo__weather_forecast", "tool_call_id": "w_hz", "ok": True},
        {"event": "tool_call", "name": "rail__get-tickets", "id": "rail_sz_hz",
         "raw_arguments": {"fromStation": "苏州", "toStation": "杭州", "date": "2026-11-22"}},
        {"event": "tool_result", "name": "rail__get-tickets", "tool_call_id": "rail_sz_hz", "ok": True},
        {"event": "tool_call", "name": "data__amap_route", "id": "route_ok", "raw_arguments": {}},
        {"event": "tool_result", "name": "data__amap_route", "tool_call_id": "route_ok", "ok": True},
        _OUTPUT_VALIDATED,
    ]
    expected_mc_one_way = {
        "destination": "杭州",
        "start_date": "2026-11-21",
        "end_date": "2026-11-23",
        "city_segments": [{"city": "苏州", "days": 1}, {"city": "杭州", "days": 2}],
        "one_way": True,
        "required_places": ["拙政园", "西湖"],
        "tools": ["weather_forecast", "rail__", "amap_route"],
    }
    result = {"status": "submitted", "itinerary": finalized, "issues": issues}
    assert check_turn(result, expected_mc_one_way, events) == []
    quality = quality_report(result, expected_mc_one_way, events, work_msgs)
    assert quality["content"]["rail_directions_required"] == 1
    assert quality["content"]["rail_directions_with_successful_result"] == 1
    assert quality["content"]["selected_rail_legs_with_evidence"] == 1
    assert quality["content"]["transport_coverage_closed"] is True
    assert quality["classification"] == "complete_verified"
    entry = {"status": "submitted", "expected": expected_mc_one_way, "failures": [], "failure_count": 0, "quality": quality}
    assert quality_grade(entry) == "complete"
    assert quality_gate_pass(entry) is True


@pytest.mark.asyncio
async def test_evaluator_allow_rail_gap_delivers_when_honestly_disclosed_and_rejects_otherwise():
    from agent.itinerary.assembler import (
        assemble_provisional_itinerary,
        finalize_assembled_itinerary,
        supports_deterministic_assembly,
    )
    from agent.itinerary.manual_transfers import apply_manual_transfer_fallback
    from agent.itinerary.pipeline import finalize_output
    from agent.maps.enrichment import complete_map_evidence
    from tests.itinerary.test_multi_city import (
        _city_weather_turns,
        _diandian_mc_turn,
        _mc_map_table,
        _rail_ok,
        _replay_map,
        _tool_turn,
    )

    query = (
        "2026-11-21至2026-11-23，从上海出发先去苏州玩1天，再去杭州玩2天，1名成人，预算3000元，"
        "往返高铁二等座，想去拙政园和西湖。每天只安排2个景点。"
    )
    msgs = [
        {"role": "user", "name": "user_request", "content": query},
        *_city_weather_turns([
            ("苏州", 31.299379, 120.619585, ["2026-11-21"]),
            ("杭州", 30.274084, 120.155070, ["2026-11-22", "2026-11-23"]),
        ]),
        *_tool_turn(
            "rail_sh_sz",
            "rail__get-tickets",
            {"date": "2026-11-21", "fromStation": "上海", "toStation": "苏州"},
            _rail_ok("2026-11-21", "G7006", "上海虹桥", "苏州", "08:00", "08:28", "00:28", 35.0),
        ),
        *_tool_turn(
            "rail_sz_hz",
            "rail__get-tickets",
            {"date": "2026-11-22", "fromStation": "苏州", "toStation": "杭州"},
            _rail_ok("2026-11-22", "G7385", "苏州", "杭州东", "07:30", "08:50", "01:20", 118.0),
        ),
        *_tool_turn(
            "rail_hz_sh_fail",
            "rail__get-tickets",
            {"date": "2026-11-23", "fromStation": "杭州", "toStation": "上海"},
            {"ok": False, "tool": "rail__get-tickets", "error": {"code": "TOOL_TIMEOUT"}},
        ),
        *_diandian_mc_turn("苏州推荐拙政园与平江路（松鼠鳜鱼）；杭州推荐西湖、孤山、河坊街与南宋御街（片儿川）。"),
    ]
    ctx = supports_deterministic_assembly(query, msgs)
    assert ctx is not None
    raw_plan = {
        "days": [
            {"sights": [{"name": "拙政园", "tips": "游览园林水榭"}, {"name": "平江路", "tips": "漫步江南古街"}], "meal_tip": "尝松鼠鳜鱼，现场按口味自选。"},
            {"sights": [{"name": "西湖", "tips": "沿湖漫步看秋景"}, {"name": "孤山", "tips": "游览西泠印社"}], "meal_tip": "尝片儿川，现场按口味自选。"},
            {"sights": [{"name": "河坊街", "tips": "逛老字号商业街"}, {"name": "南宋御街", "tips": "漫步南宋风貌古街"}], "meal_tip": "尝片儿川，现场按口味自选。"},
        ],
        "lodging_area": "凤起路地铁周边",
        "notes": [],
    }
    provisional = assemble_provisional_itinerary(raw_plan, ctx, msgs)
    work_msgs = deepcopy(msgs)
    mapped = await complete_map_evidence(provisional, work_msgs, _replay_map(_mc_map_table()))
    assembled = finalize_assembled_itinerary(mapped, query=query, messages=work_msgs)
    first_out, _ = finalize_output(assembled, work_msgs, render_answer=True)
    patched = apply_manual_transfer_fallback(first_out, work_msgs)
    finalized, issues = finalize_output(patched, work_msgs, render_answer=True)
    assert issues == [], issues

    events = [
        {"event": "tool_call", "name": "open_meteo__weather_forecast", "id": "w1",
         "raw_arguments": {"start_date": "2026-11-21", "end_date": "2026-11-21"}},
        {"event": "tool_result", "name": "open_meteo__weather_forecast", "tool_call_id": "w1", "ok": True},
        {"event": "tool_call", "name": "open_meteo__weather_forecast", "id": "w2",
         "raw_arguments": {"start_date": "2026-11-22", "end_date": "2026-11-23"}},
        {"event": "tool_result", "name": "open_meteo__weather_forecast", "tool_call_id": "w2", "ok": True},
        {"event": "tool_call", "name": "rail__get-tickets", "id": "rail_sh_sz",
         "raw_arguments": {"fromStation": "上海", "toStation": "苏州", "date": "2026-11-21"}},
        {"event": "tool_result", "name": "rail__get-tickets", "tool_call_id": "rail_sh_sz", "ok": True},
        {"event": "tool_call", "name": "rail__get-tickets", "id": "rail_sz_hz",
         "raw_arguments": {"fromStation": "苏州", "toStation": "杭州", "date": "2026-11-22"}},
        {"event": "tool_result", "name": "rail__get-tickets", "tool_call_id": "rail_sz_hz", "ok": True},
        {"event": "tool_call", "name": "rail__get-tickets", "id": "rail_hz_sh_fail",
         "raw_arguments": {"fromStation": "杭州", "toStation": "上海", "date": "2026-11-23"}},
        {"event": "tool_result", "name": "rail__get-tickets", "tool_call_id": "rail_hz_sh_fail", "ok": False},
        {"event": "tool_call", "name": "data__amap_route", "id": "route_ok", "raw_arguments": {}},
        {"event": "tool_result", "name": "data__amap_route", "tool_call_id": "route_ok", "ok": True},
        _OUTPUT_VALIDATED,
    ]
    base_expected = {
        "origin": "上海",
        "destination": "杭州",
        "start_date": "2026-11-21",
        "end_date": "2026-11-23",
        "city_segments": [{"city": "苏州", "days": 1}, {"city": "杭州", "days": 2}],
        "required_places": ["拙政园", "西湖"],
        "tools": ["weather_forecast", "rail__", "amap_route"],
    }
    result = {"status": "submitted", "itinerary": finalized, "issues": issues}

    # Without allow_rail_gap, strict gate rejects pending intercity rail gap.
    strict_quality = quality_report(result, base_expected, events, work_msgs)
    assert strict_quality["classification"] == "partial_verified"
    assert strict_quality["content"]["intercity_pending"] == 1
    assert strict_quality["content"]["disclosed_intercity_rail_gaps"] == 1
    strict_entry = {"status": "submitted", "expected": base_expected, "failures": [], "failure_count": 0, "quality": strict_quality}
    assert quality_grade(strict_entry) == "rejected"

    # With allow_rail_gap=True, honestly disclosed rail gap upgrades to deliverable (not complete).
    gap_expected = {**base_expected, "allow_rail_gap": True}
    gap_quality = quality_report(result, gap_expected, events, work_msgs)
    assert gap_quality["classification"] == "partial_verified"
    assert gap_quality["content"]["transport_delivery_ready"] is True
    gap_entry = {"status": "submitted", "expected": gap_expected, "failures": [], "failure_count": 0, "quality": gap_quality}
    assert quality_grade(gap_entry) == "deliverable"
    assert quality_gate_pass(gap_entry) is True

    # Undisclosed or fabricated pending rail gap must still be rejected even with allow_rail_gap=True.
    undisclosed_itinerary = deepcopy(finalized)
    undisclosed_itinerary["unconfirmed"] = [
        n for n in undisclosed_itinerary["unconfirmed"]
        if not any(tok in n for tok in ("铁路待确认", "车次与票价待核验", "班次与票价暂未核验", "铁路班次与票价"))
    ]
    undisc_quality = quality_report({"status": "submitted", "itinerary": undisclosed_itinerary, "issues": []}, gap_expected, events, work_msgs)
    assert undisc_quality["content"]["disclosed_intercity_rail_gaps"] == 0
    assert quality_grade({"status": "submitted", "expected": gap_expected, "failures": [], "failure_count": 0, "quality": undisc_quality}) == "rejected"

    fabricated_itinerary = deepcopy(finalized)
    for leg in fabricated_itinerary["transport"]:
        if leg.get("mode") == "rail" and leg.get("status") != "verified":
            leg["summary"] = "G7528次列车待核验"
    fab_quality = quality_report({"status": "submitted", "itinerary": fabricated_itinerary, "issues": []}, gap_expected, events, work_msgs)
    assert fab_quality["content"]["disclosed_intercity_rail_gaps"] == 0
    assert quality_grade({"status": "submitted", "expected": gap_expected, "failures": [], "failure_count": 0, "quality": fab_quality}) == "rejected"
