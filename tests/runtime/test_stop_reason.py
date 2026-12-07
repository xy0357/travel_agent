"""终态停止原因：每次停止都要能说清"为什么"和"下一步补什么"。"""

import pytest

from agent.runtime.finalization import stop_reason_for


@pytest.mark.parametrize(
    ("status", "issues", "reason"),
    [
        ("submitted", [], "done"),
        ("cancelled", [], "cancelled"),
        ("timeout", [], "time_budget"),
        ("max_steps", [], "step_budget"),
        ("budget", [], "token_budget"),
        ("budget_exceeded", [], "token_budget"),
        ("needs_information", [], "missing_information"),
        # 澄清轮的真实终态是 finished：它属于"缺信息"，不是"修订用尽"。
        ("finished", [], "missing_information"),
        ("loop_detected", [], "repair_exhausted"),
        ("failed", [], "repair_exhausted"),
    ],
)
def test_status_maps_to_a_reason(status, issues, reason):
    assert stop_reason_for(status, issues)[0] == reason


@pytest.mark.parametrize(
    ("issues", "reason"),
    [
        (["daily_sight_count: 2026-11-03 当前有6个去重景点"], "sight_count_unmet"),
        (["time_overlap: 活动时段重叠"], "schedule_conflict"),
        (["day_too_long: 共 817 分钟"], "schedule_conflict"),
        (["duration_exceeds_window: 窗口不足"], "schedule_conflict"),
        (["schedule_conflict: 回站接驳超过已核验发车时刻"], "schedule_conflict"),
        (["rail_fact_unverified: transport[0]"], "evidence_unverified"),
        (["route_coverage: 第1天缺少已核验路线"], "evidence_unverified"),
        (["REDNOTE_NETWORK_ERROR"], "source_unavailable"),
        (["requested_place_missing: 用户明确想去孤山"], "requested_place_unmet"),
    ],
)
def test_issues_refine_the_reason(issues, reason):
    # 同样是 loop_detected，用户该补的东西完全不同：缺资料 vs 排太满 vs 漏了地点。
    assert stop_reason_for("loop_detected", issues)[0] == reason


def test_requested_place_outranks_schedule_conflict():
    # 同时存在时优先报"漏了你点名的地方"，那是最该先解决的。
    issues = [
        "daily_sight_count: 当前有6个去重景点",
        "requested_place_missing: 用户明确想去孤山",
    ]
    assert stop_reason_for("loop_detected", issues)[0] == "requested_place_unmet"


@pytest.mark.parametrize("blocking", ["revision_invalid: /days/0/items/0/time_slot locked",
                                      "schema_invalid: transport.0.source required",
                                      "detail_incomplete: transport[2] 缺少主方案分步说明",
                                      "missing_meal: 第2天缺少午餐时段",
                                      "missing_requested_rest: 第1天缺少午休",
                                      "ambiguous_activity_place: 多个备选地点并列",
                                      "empty_day: 第2天缺少可执行活动"])
def test_draft_repair_failure_is_not_mislabeled_as_unavailable_source(blocking):
    reason, next_step = stop_reason_for("failed", [blocking, "map_coverage: no coordinates", "route_coverage: pending"])
    assert reason == "repair_exhausted"
    assert "减少" not in next_step


def test_every_non_terminal_reason_has_a_next_step():
    for status, issues in (
        ("cancelled", []),
        ("timeout", []),
        ("max_steps", []),
        ("needs_information", []),
        ("loop_detected", []),
        ("failed", []),
        ("loop_detected", ["requested_place_missing: 孤山"]),
        ("loop_detected", ["time_overlap: 重叠"]),
        ("loop_detected", ["rail_fact_unverified: transport[0]"]),
    ):
        reason, next_step = stop_reason_for(status, issues)
        assert reason
        assert next_step, f"{status}/{reason} 缺少下一步提示"


def test_done_has_no_next_step():
    assert stop_reason_for("submitted", []) == ("done", "")


def test_too_few_sights_does_not_tell_user_to_reduce_the_schedule():
    reason, next_step = stop_reason_for("failed", [
        "daily_sight_count: 第1天当前有1个景点，用户要求每天2至3个",
    ])
    assert reason == "sight_count_unmet"
    assert "补充" in next_step
    assert "减少同一天" not in next_step
