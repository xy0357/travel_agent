"""User note wording and explicit opt-outs reach the actual prefetch path."""

import json
from datetime import date

import pytest

from agent.integrations.evidence import EvidenceExecutor
from agent.integrations.registry import UnifiedRegistry
from agent.integrations.research_policy import (
    allowed_research_tool,
    explicit_note_request,
    note_research_allowed,
)
from agent.planning.generation import enforce_travel_plan_requirements
from agent.planning.intent import parse_intent
from agent.planning.models import TaskPlan
from agent.planning.research import collect_required_facts
from agent.runtime.guard import RunGuard
from tests.integrations.test_diandian import FixtureDiandian
from tests.runtime.test_loop import StubProvider, spec


@pytest.mark.parametrize("query", [
    "请核验往返铁路票价及小红书攻略，能读正文则读取。",
    "参考小红书上的旅行体验。", "看看小红书推荐。",
])
def test_note_recommendation_wording_is_an_explicit_request(query):
    assert explicit_note_request(query)


@pytest.mark.asyncio
@pytest.mark.parametrize("query, expected", [
    ("成都2日游，想去人民公园。", True),
    ("成都2日游，小红书攻略，能读正文则读取。", True),
    ("成都2日游，不要搜索小红书，只用点点。", False),
    ("成都2日游，小红书不用搜索，只用点点。", False),
    ("成都2日游，不要参考小红书。", False),
    ("成都2日游，不使用小红书。", False),
    ("成都2日游，不要用小红书攻略。", False),
    ("成都2日游，不要参考小红书，改为看看小红书。", True),
    ("成都2日游，不要参考小红书但是请看小红书攻略。", True),
    ("成都2日游，请参考别人的小红书笔记。", True),
])
async def test_search_prefetch_keeps_one_note_search_and_respects_opt_out(query, expected):
    notes = StubProvider([spec("rednote__search_notes", "search", required=["keywords"])], lambda *_: [])
    registry = UnifiedRegistry([FixtureDiandian(), notes])
    slots = parse_intent(query, today=date(2026, 11, 14))
    plan = enforce_travel_plan_requirements(TaskPlan(goal=query, constraints=slots), query,
                                            available_capabilities={"search"})
    messages = []
    execute = EvidenceExecutor(registry, messages, guard=RunGuard(), limit=9)
    await collect_required_facts(query, plan, execute)
    returned = [json.loads(message["content"]) for message in messages if message.get("role") == "tool"]
    assert any(result.get("tool") == "rednote__search_notes" for result in returned) is expected
    assert any(result.get("tool") == "data__diandian_ask" for result in returned)


def test_note_request_policy_r3_regressions() -> None:
    q_wide = "不要看任何第三方旅游网站或者小红书笔记"
    assert explicit_note_request(q_wide) is False
    assert note_research_allowed(q_wide) is False

    q_list = "不要看小红书、攻略搜索以及点点"
    assert allowed_research_tool("data__diandian_ask", q_list) is False
    assert note_research_allowed(q_list) is False

    q_miss = "不要把小红书攻略错过了"
    assert explicit_note_request(q_miss) is True
    assert note_research_allowed(q_miss) is True

    assert note_research_allowed("不是不用小红书") is True
    assert note_research_allowed("并非不看小红书") is True
