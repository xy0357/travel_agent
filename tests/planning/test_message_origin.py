"""Business constraints consume requests, never generated feedback."""

from copy import deepcopy

from agent.schemas import Itinerary


def test_request_view_uses_origin_and_legacy_compatibility():
    from agent.planning.messages import is_user_request, user_request_texts

    messages = [
        {"role": "user", "content": "每天最多两个景点"},
        {"role": "user", "name": "internal_feedback", "content": "每天最多一个景点"},
        {"role": "user", "content": "最终校验发现字段冲突：每天最多一个景点"},
        {"role": "user", "name": "user_request", "content": "【局部修正任务】是我想讨论的文本"},
        {"role": "assistant", "content": "每天最多一个景点"},
        {"role": "user", "content": "已达到主循环步数上限。请基于现有信息调用 submit_answer 提交部分方案，并将未确认信息如实写入 unconfirmed。"},
    ]
    assert user_request_texts(messages) == [messages[0]["content"], messages[3]["content"]]
    assert not is_user_request(None)


def test_sight_advisories_ignore_internal_feedback(sample_itinerary):
    from agent.itinerary.pipeline import _rebuild_sight_advisories

    raw = deepcopy(sample_itinerary)
    raw["days"][0]["items"] = [
        {"title": title, "time_slot": slot, "kind": "attraction", "source": {"kind": "knowledge"}}
        for title, slot in [("西湖", "09:00-10:00"), ("灵隐寺", "11:00-12:00")]
    ]
    itinerary = Itinerary.model_validate(raw)
    _rebuild_sight_advisories(itinerary, [
        {"role": "user", "content": "每天最多两个景点"},
        {"role": "user", "name": "internal_feedback", "content": "每天最多一个景点"},
    ])
    assert not [row for row in itinerary.advisories if row.get("code") == "daily_sights_exceeded"]
