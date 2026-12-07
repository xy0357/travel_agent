"""提交链路的点名地点补位：漏排时系统插占位，而不是直接拒绝把整轮拖进 loop。"""

from copy import deepcopy

import pytest

from agent.tools_local.control import submit_answer


@pytest.mark.asyncio
async def test_missing_requested_place_is_backfilled_before_rejection(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    # 用户在偏好里点名"灵隐寺"，但行程里没有安排它。
    draft["request_summary"]["preferences"] = ["想去灵隐寺", "不爬山"]
    titles = [
        item["title"]
        for day in draft["days"]
        for item in day["items"]
    ]
    assert not any("灵隐寺" in title for title in titles)

    payload = await submit_answer(**draft)

    assert payload["accepted"] is True
    filled = [
        item
        for day in payload["itinerary"]["days"]
        for item in day["items"]
        if "灵隐寺" in str(item.get("title") or "")
    ]
    assert filled, "缺失的点名地点应被补成一条独立活动"
    item = filled[0]
    # 占位必须诚实：没有坐标、不是工具证据、写进待确认。
    assert not item.get("place_ids")
    assert item["source"]["kind"] == "inference"
    assert item["source"]["evidence_id"] is None
    assert any("灵隐寺" in note for note in payload["itinerary"]["unconfirmed"])


@pytest.mark.asyncio
async def test_requested_place_already_present_is_not_duplicated(sample_itinerary):
    draft = deepcopy(sample_itinerary)
    draft["request_summary"]["preferences"] = ["想去西湖"]
    before = sum(
        1
        for day in draft["days"]
        for item in day["items"]
        if "西湖" in str(item.get("title") or "")
    )
    assert before >= 1

    payload = await submit_answer(**draft)

    assert payload["accepted"] is True
    after = sum(
        1
        for day in payload["itinerary"]["days"]
        for item in day["items"]
        if "西湖" in str(item.get("title") or "")
    )
    assert after == before
