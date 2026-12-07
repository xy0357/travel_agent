"""Cleaning obsolete drafts must retain booked transfers and rail reservations."""

import pytest

from agent.itinerary.rail_preparation import _prepare_rail_facts
from agent.itinerary.routes import normalize_self_arranged_transfers
from agent.itinerary.schedule import required_transport
from agent.schemas import Itinerary
from tests.itinerary.test_self_arranged_transfers import _close, _return
from tests.itinerary.test_superseded_rail_placeholders import _rail_case


@pytest.mark.parametrize("note,summary,retained", [
    ("专车已预订，具体时间待确认。", "已预订灵隐寺到杭州东站专车，具体接驳时间待确认。", True),
    ("专车已支付，具体时间待确认。", "专车接驳时间待确认。", True),
    ("专车具体时间待确认。", "专车已预订，具体接驳时间待确认。", True),
    ("专车固定预约，具体时间待确认。", "专车接驳时间待确认。", True),
    ("不是已预订的专车，具体时间待确认。", "专车接驳时间待确认。", False),
    ("专车尚未支付，具体时间待确认。", "并非已支付，接驳时间待确认。", False),
])
def test_orphan_transfer_preserves_positive_booking_from_note_or_summary(note, summary, retained):
    raw, messages = _return()
    itinerary, _ = _close(raw, messages)
    transfer = next(leg for leg in itinerary.transport if leg.to_name == "杭州东")
    transfer.source.note, transfer.summary = note, summary
    messages.append({"role": "user", "content": "已经预订的专车请保留。"})
    itinerary.transport = [leg for leg in itinerary.transport if leg.mode != "rail"]
    itinerary.transport_coverage = required_transport(itinerary)
    before = transfer.model_dump(mode="json")

    normalize_self_arranged_transfers(itinerary, messages)

    assert any(leg.model_dump(mode="json") == before for leg in itinerary.transport) is retained


@pytest.mark.parametrize("note,summary,retained", [
    ("用户已预订，具体车次待确认。", "返程铁路已预订，车次待确认。", True),
    ("铁路已支付，具体车次待确认。", "返程铁路车次待确认。", True),
    ("具体车次待确认。", "返程铁路已预订，车次待确认。", True),
    ("铁路固定预约，具体车次待确认。", "返程铁路车次待确认。", True),
    ("用户并非已预订，具体车次待确认。", "返程铁路未预订，车次待确认。", False),
    ("铁路尚未支付，具体车次待确认。", "并非已支付，车次待确认。", False),
])
def test_superseded_rail_preserves_positive_booking_from_note_or_summary(note, summary, retained):
    raw, messages = _rail_case()
    raw["transport"][1]["source"]["note"] = note
    raw["transport"][1]["summary"] = summary
    messages[0]["content"] += "另有已经预订的铁路，请保留。"
    itinerary = Itinerary.model_validate(raw)
    before = itinerary.transport[1].model_dump(mode="json")

    _prepare_rail_facts(itinerary, messages)

    assert any(leg.model_dump(mode="json") == before for leg in itinerary.transport) is retained
