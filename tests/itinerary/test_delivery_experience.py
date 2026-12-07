from agent.itinerary.validation import check_itinerary
from agent.maps.places import activity_places


def test_descriptive_suffix_and_transport_placeholder_do_not_create_false_places():
    assert activity_places("孤山沿湖轻松") == ["孤山"]
    assert activity_places("铁路交通待核验") == []
    assert activity_places("孤山路入口") != ["孤山"]


def test_flexible_late_lunch_is_advice_instead_of_a_delivery_blocker():
    payload = {"answer": "", "request_summary": {"destination": "苏州"}, "days": [
        {"date": "2026-11-21", "items": [
            {"title": "拙政园", "kind": "attraction", "time_slot": "09:00-14:35", "duration_min": 335,
             "source": {"kind": "inference"}},
            {"title": "午餐", "kind": "meal", "time_slot": "14:35-16:05", "duration_min": 90,
             "source": {"kind": "inference"}}]}]}
    result = check_itinerary(payload, query="去苏州一日游", require_answer_structure=False, require_experience=True)
    assert not any(e.get("code") == "missing_meal" for e in result["field_errors"])
    from agent.itinerary.experience import experience_findings

    assert any(f["code"] == "late_meal" for f in experience_findings(payload, "去苏州一日游"))


def test_explicit_rest_day_is_not_forced_to_add_sights():
    payload = {"answer": "", "request_summary": {"destination": "杭州"}, "days": [
        {"date": "2026-11-21", "items": [{"title": "休息", "kind": "rest", "time_slot": "09:00-17:00",
          "duration_min": 480, "source": {"kind": "inference"}}]}]}
    result = check_itinerary(payload, query="杭州旅行，第1天休息，不安排游览", require_experience=True)
    assert not any(e.get("code") == "empty_day" for e in result["field_errors"])


def test_one_requested_rest_day_does_not_exempt_other_empty_days():
    payload = {"answer": "", "request_summary": {"destination": "杭州"}, "days": [
        {"date": "2026-11-21", "items": [{"title": "休息", "kind": "rest", "time_slot": "09:00-17:00",
          "duration_min": 480, "source": {"kind": "inference"}}]},
        {"date": "2026-11-22", "items": []}]}
    result = check_itinerary(payload, query="杭州两日游，第1天休息，不安排游览，第2天正常游玩", require_experience=True)
    empty = [e for e in result["field_errors"] if e.get("code") == "empty_day"]
    assert empty and all(e["path"] == "/days/1/items" for e in empty)
