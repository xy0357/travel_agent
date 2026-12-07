"""Related domain regressions with shared imports and explicit fixtures."""

import asyncio
import json

import pytest

from agent.integrations.registry import build_test_registry
from agent.llm.base import LLMProvider, LLMResponse
from agent.memory.consolidate import build_summary, consolidate
from agent.memory.inject import render_memory_context
from agent.memory.store import MAX_ACTIVE_FACTS, MemoryStore
from agent.planning.models import TaskPlan
from agent.runtime.orchestrator import _fill_plan_slots_from_memory, run_agent
from agent.runtime.trace import Trace, replay
from tests.conftest import assistant_text


@pytest.mark.parametrize("destination", ["杭州", "成都"])
def test_complete_new_request_does_not_inherit_the_previous_trip(destination):
    from agent.planning.intent import resolve_followup

    history = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "上海去杭州，2026年11月21日玩2天，2人，总预算2000元，带8岁儿童，需要午休90分钟。"},
        {"role": "assistant", "content": "已保留上一份行程。"},
    ]
    query = f"上海去{destination}，2026年11月22日玩2天，3人，总预算3000元，想去当地公园。"
    assert resolve_followup(query, history) == query


def test_explicit_followup_keeps_constraints_even_when_all_slots_are_present():
    from agent.planning.intent import resolve_followup

    history = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "上海去杭州，2026年11月21日玩2天，2人，总预算2000元，带8岁儿童，需要午休90分钟。"},
    ]
    resolved = resolve_followup("沿用之前的要求，上海去杭州，2026年11月22日玩2天，3人，总预算3000元。", history)
    assert "带8岁儿童" in resolved and "需要午休90分钟" in resolved
    assert "本次补充：" in resolved


def test_successive_followup_does_not_nest_generated_constraint_labels():
    from agent.planning.intent import resolve_followup

    first = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "成都玩2天，带8岁儿童，需要午休90分钟，想去武侯祠、锦里、人民公园。"},
    ]
    second = [{"role": "system", "content": "rules"},
              {"role": "user", "content": resolve_followup("总预算3000元", first)}]
    resolved = resolve_followup("补充，2026年11月21日出发", [*first, *second])
    assert "同行与活动约束：同行与活动约束：" not in resolved
    assert "偏好：偏好：" not in resolved
    assert "人民公园" in resolved


def test_messages_are_persisted_in_order_and_batch_retry_is_idempotent(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.ensure_session("s1", "u1")
    messages = [
        {"role": "user", "content": "预算 5000"},
        {"role": "assistant", "content": "知道了"},
    ]

    assert store.save_messages("s1", messages, batch_id="run-1") == 2
    assert store.save_messages("s1", messages, batch_id="run-1") == 0
    assert store.load_messages("s1") == messages
    turn_count = store.conn.execute(
        "SELECT turn_count FROM sessions WHERE session_id='s1'"
    ).fetchone()[0]
    assert turn_count == 1


def test_messages_mask_credentials_before_persisting(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.ensure_session("s1", "u1")
    store.save_messages(
        "s1", [{"role": "user", "content": "Bearer secret.token?x=1"}]
    )

    payload = store.conn.execute("SELECT payload FROM messages").fetchone()[0]
    assert "secret.token" not in payload


def test_user_stated_fact_supersedes_inference_and_cannot_be_downgraded(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    assert store.write_facts(
        "u1",
        [{"category": "preference", "content": "喜欢爬山", "source": "inferred"}],
    ) == 1
    assert store.write_facts(
        "u1",
        [
            {
                "category": "preference",
                "content": "不喜欢爬山",
                "source": "user_stated",
                "evidence": "message:3",
            }
        ],
    ) == 1
    store.write_facts(
        "u1",
        [
            {
                "category": "preference",
                "content": "不喜欢爬山",
                "source": "inferred",
                "confidence": 0.3,
            }
        ],
    )

    items = store.search("u1")
    assert [(item.content, item.source, item.confidence) for item in items] == [
        ("不喜欢爬山", "user_stated", 1.0)
    ]
    assert items[0].evidence == "message:3"


def test_numeric_equivalent_inferred_constraint_is_not_duplicated(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    assert store.write_facts(
        "u1",
        [
            {
                "category": "constraint",
                "content": "旅行预算为5000元",
                "source": "user_stated",
            }
        ],
    ) == 1

    assert store.write_facts(
        "u1",
        [
            {
                "category": "constraint",
                "content": "预算上限为5000元",
                "source": "inferred",
                "confidence": 0.7,
            }
        ],
    ) == 0
    assert len(store.search("u1")) == 1


def test_same_number_in_different_constraint_topics_is_preserved(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.write_facts(
        "u1",
        [
            {
                "category": "constraint",
                "content": "预算为2元",
                "source": "user_stated",
            }
        ],
    )

    assert store.write_facts(
        "u1",
        [
            {
                "category": "constraint",
                "content": "出行人数为2人",
                "source": "inferred",
            }
        ],
    ) == 1


def test_forget_matches_content_and_raw_text_without_sql_wildcards(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.write_facts(
        "u1",
        [
            {
                "content": "预算五千元",
                "raw_text": "我的预算是 5000",
                "source": "user_stated",
                "category": "constraint",
            },
            {"content": "偏好 100% 室内", "source": "user_stated"},
        ],
    )

    assert store.forget("u1", "5000") == 1
    assert store.forget("u1", "%") == 1
    assert store.search("u1") == []


def test_purge_expired_marks_rows_and_search_hides_them(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.write_facts(
        "u1", [{"content": "临时天气偏好", "ttl_days": 1, "source": "inferred"}]
    )
    with store.conn:
        store.conn.execute(
            "UPDATE memories SET expires_at='2020-01-01T00:00:00+00:00' WHERE user_id='u1'"
        )

    assert store.search("u1") == []
    assert store.purge_expired() == 1
    status = store.conn.execute("SELECT status FROM memories").fetchone()[0]
    assert status == "expired"


def test_active_fact_capacity_stays_below_five_hundred(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    facts = [
        {
            "content": f"推断偏好 {index}",
            "source": "inferred",
            "confidence": 0.5,
        }
        for index in range(MAX_ACTIVE_FACTS + 5)
    ]
    store.write_facts("u1", facts)

    active = store.conn.execute(
        "SELECT COUNT(*) FROM memories WHERE status='active'"
    ).fetchone()[0]
    assert active == MAX_ACTIVE_FACTS
    assert active < 500


def test_summary_and_episode_round_trip(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.ensure_session("s1", "u1")
    summary = {"goal": "杭州两日游", "open_threads": ["酒店"]}
    store.set_summary("s1", summary)
    episode_id = store.add_episode("u1", "s1", "规划了杭州两日游", city="杭州")

    assert store.get_summary("s1") == summary
    row = store.conn.execute(
        "SELECT city,summary FROM episodes WHERE episode_id=?", (episode_id,)
    ).fetchone()
    assert tuple(row) == ("杭州", "规划了杭州两日游")


def test_purge_boundary_accepts_iso_timestamp(tmp_path, monkeypatch):
    monkeypatch.setattr("agent.memory.store._now", lambda: "2026-11-18T10:42:00-08:00")
    store = MemoryStore(tmp_path / "memory.db")
    expirations = {
        "已经过期": "2026-11-18T18:41:59+00:00",
        "刚好到期": "2026-11-18T20:42:00+02:00",
        "尚未到期": "2026-11-18T07:42:01-11:00",
        "没有期限": None,
    }
    store.write_facts("u1", [{"content": name, "source": "inferred"} for name in expirations])
    with store.conn:
        store.conn.executemany("UPDATE memories SET expires_at=? WHERE content=?",
                               [(value, name) for name, value in expirations.items()])

    assert {item.content for item in store.search("u1")} == {"尚未到期", "没有期限"}
    assert store.purge_expired() == 2
    assert {item.content for item in store.search("u1")} == {"尚未到期", "没有期限"}


def test_purge_script_marks_expired_memory(monkeypatch, tmp_path, capsys):
    from agent.config import settings
    from scripts.maintenance import purge_memory

    db_path = tmp_path / "memory.db"
    monkeypatch.setattr(settings, "memory_db_path", str(db_path))
    store = MemoryStore(db_path)
    store.write_facts(
        "u1", [{"content": "一次性约束", "source": "inferred", "ttl_days": 1}]
    )
    with store.conn:
        store.conn.execute(
            "UPDATE memories SET expires_at='2020-01-01T00:00:00+00:00' WHERE user_id='u1'"
        )
    store.close()

    assert purge_memory.main() == 0
    assert "已标记 1 条过期记忆" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_destination_only_asks_without_model_and_reuses_short_replies(tmp_path, fake_llm_factory):
    from agent.planning.intent import (
        automatic_trip_questions,
        parse_intent,
        resolve_followup,
    )

    store = MemoryStore(tmp_path / "memory.db")
    llm = fake_llm_factory([])

    async def send(text):
        trace = Trace(trace_dir=str(tmp_path / "runs"))
        result = await run_agent(
            text, registry=build_test_registry(), llm=llm, model="fake", trace=trace,
            memory=store, session_id="hong-kong", user_id="local-user",
        )
        assert result["status"] == "finished" and result["itinerary"] is None
        assert result["_memory_task"] is None
        assert not any(event["event"] in {"tool_call", "llm_request", "llm_attempt"} for event in replay(trace.path))
        return result["answer"]

    try:
        first = await send("出发地：广东省 / 深圳市\n\n我要去香港")
        assert "去香港" in first and "玩几天" in first and "什么时候出发" in first
        second = await send("出发地：广东省 / 深圳市\n\n两天")
        assert "去香港" in second and "什么时候出发" in second and "玩几天" not in second
        history = store.load_messages("hong-kong")
        resolved = resolve_followup("2026年11月7日，两个人", history)
        slots = parse_intent(resolved)
        assert slots["destination"] == "香港" and slots["origin"] == "深圳市"
        assert slots["days"] == 2 and slots["travelers"] == 2 and slots["end_date"] == "2026-11-08"
        assert not automatic_trip_questions(resolved, slots, continuing=True)
        undecided = resolve_followup("日期还没确定", history)
        assert not automatic_trip_questions(undecided, parse_intent(undecided), continuing=True)
        assert resolve_followup("我想去澳门玩", history) == "我想去澳门玩"
        assert not llm.calls
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("destination_request", "city"), [
    ("我要去新疆玩", "乌鲁木齐"),
    ("我要去四川", "绵阳"),
    ("我要去四川玩，我以前住北京。", "绵阳"),
    ("想去广西壮族自治区旅游", "柳州"),
    ("帮我规划一次旅行", "佛山"),
])
async def test_underspecified_trip_asks_before_research_and_keeps_followup_details(
    tmp_path, fake_llm_factory, destination_request, city
):
    from agent.planning.intent import (
        automatic_trip_questions,
        parse_intent,
        resolve_followup,
    )

    store = MemoryStore(tmp_path / "memory.db")
    llm = fake_llm_factory([])
    try:
        for query, expected in (
            (f"出发地：广东省 / 深圳市\n\n{destination_request}", ("哪个城市", "玩几天", "什么时候出发")),
            ("三天", ("哪个城市", "什么时候出发")),
            (city, (f"去{city}", "什么时候出发")),
        ):
            trace = Trace(trace_dir=str(tmp_path / "runs"))
            result = await run_agent(
                query, registry=build_test_registry(), llm=llm, model="fake", trace=trace,
                memory=store, session_id="underspecified-trip", user_id="local-user",
            )
            assert result["status"] == "finished" and result["itinerary"] is None
            assert all(text in result["answer"] for text in expected)
            assert not any(event["event"] in {"tool_call", "llm_request", "llm_attempt"} for event in replay(trace.path))

        resolved = resolve_followup("11月7日出发", store.load_messages("underspecified-trip"))
        slots = parse_intent(resolved)
        assert slots["destination"] == city and slots["origin"] == "深圳市"
        assert slots["days"] == 3 and slots["start_date"].endswith("-11-07")
        assert not automatic_trip_questions(resolved, slots, continuing=True)
        assert not automatic_trip_questions(
            "去新疆乌鲁木齐玩三天，11月7日出发",
            parse_intent("去新疆乌鲁木齐玩三天，11月7日出发"),
        )
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("region", "choices"), [
    ("西藏", ("拉萨", "日喀则", "昌都")),
    ("四川", ("成都", "自贡", "攀枝花")),
])
async def test_undecided_destination_gets_options_without_starting_research(
    tmp_path, fake_llm_factory, region, choices
):
    from agent.planning.intent import (
        automatic_trip_questions,
        parse_intent,
        resolve_followup,
    )

    store = MemoryStore(tmp_path / "memory.db")
    llm = fake_llm_factory([])

    async def send(query):
        trace = Trace(trace_dir=str(tmp_path / "runs"))
        result = await run_agent(
            query, registry=build_test_registry(), llm=llm, model="fake", trace=trace,
            memory=store, session_id="undecided-destination", user_id="local-user",
        )
        assert result["status"] == "finished" and result["itinerary"] is None
        assert not any(event["event"] in {"tool_call", "llm_request", "llm_attempt"} for event in replay(trace.path))
        return result["answer"]

    try:
        await send(f"我要去{region}")
        answer = await send("不确定哪个城市，打算玩五天，预计明天出发")
        assert all(city in answer for city in choices)
        assert "玩几天" not in answer and "什么时候出发" not in answer
        repeated = await send("帮我推荐")
        assert all(city in repeated for city in choices)
        resolved = resolve_followup(choices[0], store.load_messages("undecided-destination"))
        slots = parse_intent(resolved)
        assert slots["destination"] == choices[0] and slots["days"] == 5 and slots["start_date"]
        assert not automatic_trip_questions(resolved, slots, continuing=True)
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("query", "destination"), [
    ("我想去四川绵阳玩三天", "绵阳"),
    ("我想去米兰玩三天", "米兰"),
])
async def test_short_trip_with_duration_asks_only_for_date(tmp_path, fake_llm_factory, query, destination):
    from agent.planning.intent import (
        automatic_trip_questions,
        parse_intent,
        resolve_followup,
    )

    llm = fake_llm_factory([])
    trace = Trace(trace_dir=str(tmp_path / "runs"))
    result = await run_agent(query, registry=build_test_registry(), llm=llm, model="fake", trace=trace)
    assert result["status"] == "finished" and result["itinerary"] is None
    assert f"去{destination}" in result["answer"] and "什么时候出发" in result["answer"]
    assert "玩几天" not in result["answer"] and "哪个城市" not in result["answer"]
    assert not llm.calls
    assert not any(event["event"] == "tool_call" for event in replay(trace.path))
    history = [
        {"role": "system", "content": ""},
        {"role": "user", "content": query},
        {"role": "assistant", "content": result["answer"], "trip_clarification": True},
    ]
    resolved = resolve_followup("11月7日出发", history)
    slots = parse_intent(resolved)
    assert slots["destination"] == destination and slots["days"] == 3
    assert not automatic_trip_questions(resolved, slots, continuing=True)


@pytest.mark.asyncio
async def test_explicit_pending_request_asks_before_research(tmp_path, fake_llm_factory):
    llm = fake_llm_factory([(assistant_text("请补充具体出发日期。"), None)])
    trace = Trace(trace_dir=str(tmp_path / "runs"))
    result = await run_agent(
        "从南京去上海玩2天，2人预算3000元，日期还没有定，请先问我。",
        registry=build_test_registry(), llm=llm, model="fake", trace=trace,
    )
    assert result["status"] == "finished"
    assert result["itinerary"] is None
    assert result["answer"] == "请补充具体出发日期。"
    assert len(llm.calls) == 1
    assert not llm.request_options[0]["tools"]
    events = list(replay(trace.path))
    assert not any(event["event"] == "tool_call" for event in events)
    assert next(e for e in events if e.get("phase") == "clarifying")["missing_slots"] == ["出发日期"]


def test_followup_uses_saved_request_before_background_summary_exists(tmp_path, fake_llm_factory):
    from agent.planning.intent import parse_intent
    from agent.runtime.setup import _prepare_run

    store = MemoryStore(tmp_path / "memory.db")
    store.ensure_session("pending", "local-user")
    store.save_messages("pending", [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "从南京去上海玩2天，2人预算3000元，日期还没有定，请先问我。"},
        assistant_text("请补充日期。"),
    ])
    assert store.get_summary("pending") is None
    setup = _prepare_run(
        query="日期补充为2026年10月24日至25日，其他按前面说的安排。",
        registry=build_test_registry(), llm=fake_llm_factory([]), model="fake",
        model_profile=None, max_steps=None, trace=Trace(trace_dir=str(tmp_path / "runs")),
        tool_names=None, memory=store, session_id="pending", user_id="local-user",
        started_monotonic=None,
    )
    slots = parse_intent(setup.messages[1]["content"])
    assert slots["origin"] == "南京"
    assert slots["destination"] == "上海"
    assert slots["start_date"] == "2026-10-24"
    assert slots["end_date"] == "2026-10-25"
    assert slots["budget_cny"] == 3000
    setup.trace.close()


def recap() -> dict:
    return {
        "goal": "规划杭州行程",
        "decisions": [],
        "facts_gathered": [],
        "artifacts": [],
        "open_threads": [],
        "constraints": {"预算": "5000", "偏好": ["不爬山"]},
        "user_stated_facts": [
            {
                "category": "constraint",
                "content": "预算 5000 元",
                "evidence_msg_index": 1,
            },
            {
                "category": "preference",
                "content": "不喜欢爬山",
                "evidence_msg_index": 1,
            },
        ],
        "inferred_facts": [],
        "episode": "用户提出杭州行程需求",
    }


@pytest.mark.asyncio
async def test_second_run_injects_profile_and_summary_without_restatement(
    tmp_path, fake_llm_factory
):
    store = MemoryStore(tmp_path / "memory.db")
    first_llm = fake_llm_factory(
        [
            (assistant_text("第一轮完成"), None),
            (assistant_text(json.dumps(recap(), ensure_ascii=False)), None),
        ]
    )
    first = await run_agent(
        "我预算5000，不喜欢爬山，规划杭州两天",
        registry=build_test_registry(),
        llm=first_llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path / "runs")),
        enable_planning=False,
        memory=store,
        session_id="s1",
    )
    assert first["_memory_task"] is not None
    assert (await first["_memory_task"])["ok"] is True

    second_llm = fake_llm_factory(
        [
            (assistant_text("已沿用预算和偏好调整为三天"), None),
            (assistant_text(json.dumps(recap(), ensure_ascii=False)), None),
        ]
    )
    second = await run_agent(
        "帮我调整成三天",
        registry=build_test_registry(),
        llm=second_llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path / "runs")),
        enable_planning=False,
        memory=store,
        session_id="s1",
    )

    system = second_llm.calls[0][0]["content"]
    assert "预算 5000 元" in system
    assert "不喜欢爬山" in system
    assert "规划杭州行程" not in system
    user_message = second_llm.calls[0][1]
    assert user_message["role"] == "user"
    assert user_message["content"].startswith("帮我调整成三天")
    assert "【会话摘要】" in user_message["content"]
    assert "规划杭州行程" in user_message["content"]
    await second["_memory_task"]
    events = replay(second["trace_path"])
    assert any(event["event"] == "memory_loaded" for event in events)
    assert any(event["event"] == "memory_write" and event["ok"] for event in events)
    store.close()


class BlockingSummaryLLM(LLMProvider):
    def __init__(self) -> None:
        self.calls = 0
        self.summary_started = asyncio.Event()
        self.release_summary = asyncio.Event()

    async def complete(
        self,
        messages,
        tools=None,
        *,
        model,
        temperature=0.0,
        force_tool=None,
        max_tokens=None,
    ) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(message=assistant_text("主流程已返回"))
        self.summary_started.set()
        await self.release_summary.wait()
        return LLMResponse(message=assistant_text(json.dumps(recap(), ensure_ascii=False)))

    def normalize_message(self, raw_message):
        return raw_message

    def estimate_cost(self, usage, model):
        return 0.0


@pytest.mark.asyncio
async def test_consolidation_task_does_not_block_run_agent(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    llm = BlockingSummaryLLM()
    output = await run_agent(
        "规划杭州",
        registry=build_test_registry(),
        llm=llm,
        model="fake",
        trace=Trace(trace_dir=str(tmp_path / "runs")),
        enable_planning=False,
        memory=store,
        session_id="s1",
    )

    task = output["_memory_task"]
    assert output["answer"] == "主流程已返回"
    await asyncio.wait_for(llm.summary_started.wait(), timeout=1)
    assert task.done() is False
    llm.release_summary.set()
    assert (await task)["ok"] is True
    store.close()


def test_missing_plan_slot_is_filled_from_explicit_memory(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.write_facts(
        "u1",
        [
            {
                "category": "constraint",
                "content": "预算 5000 元",
                "source": "user_stated",
            }
        ],
    )
    plan = TaskPlan(goal="调整行程", missing_slots=["budget", "destination"])
    trace = Trace(trace_dir=str(tmp_path / "runs"))

    _fill_plan_slots_from_memory(plan, store, "u1", trace)
    trace.close()

    assert plan.constraints["budget"] == "预算 5000 元"
    assert plan.missing_slots == ["destination"]
    event = next(item for item in replay(str(trace.path)) if item["event"] == "memory_hit")
    assert event["slot"] == "budget"
    store.close()


def summary_payload() -> dict:
    return {
        "goal": "规划杭州行程",
        "decisions": [{"what": "不安排爬山", "why": "用户不喜欢"}],
        "facts_gathered": ["杭州东站是出发点"],
        "artifacts": ["runs/example.itinerary.json"],
        "open_threads": ["酒店未定"],
        "constraints": {"预算": "5000", "偏好": ["不爬山"]},
        "user_stated_facts": [
            {
                "category": "constraint",
                "content": "预算 5000 元",
                "evidence_msg_index": 1,
            },
            {
                "category": "preference",
                "content": "不喜欢爬山",
                "evidence_msg_index": 1,
            },
        ],
        "inferred_facts": [
            {
                "category": "preference",
                "content": "可能偏好室内活动",
                "confidence": 0.95,
                "basis": "雨天仍计划出游",
            }
        ],
        "episode": "为用户规划了杭州行程",
    }


@pytest.mark.asyncio
async def test_dated_trip_constraints_do_not_leak_into_other_sessions(tmp_path, fake_llm_factory):
    store = MemoryStore(tmp_path / "memory.db")
    store.ensure_session("hangzhou", "u1")
    payload = summary_payload()
    payload["user_stated_facts"] = [
        {"category": "preference", "content": "想去西湖和孤山，不爬山", "evidence_msg_index": 1},
        {"category": "constraint", "content": "每天步行不超过4公里，午间休息", "evidence_msg_index": 1},
    ]
    llm = fake_llm_factory([(assistant_text(json.dumps(payload, ensure_ascii=False)), None)])
    result = await consolidate(store, "hangzhou", "u1", [
        {"role": "user", "content": "2026年10月26日至27日从上海去杭州玩2天，陪两位65岁长辈，想去西湖和孤山，不爬山，步行不超过4公里。"},
    ], llm, "fake")
    assert result["ok"]
    assert result["facts_written"] == 0
    assert store.search("u1") == []
    saved = store.get_summary("hangzhou")
    assert [item["content"] for item in saved["user_stated_facts"]] == [item["content"] for item in payload["user_stated_facts"]]
    assert saved["constraints"] == payload["constraints"]


@pytest.mark.asyncio
@pytest.mark.parametrize("trip_fact", ["出发地南京，目的地上海", "用户本次出行日期2026-11-13"])
@pytest.mark.parametrize("inferred", [False, True])
async def test_trip_fields_mislabelled_as_profile_remain_session_only(
    tmp_path, fake_llm_factory, trip_fact, inferred
):
    store = MemoryStore(tmp_path / "memory.db")
    store.ensure_session("shanghai", "u1")
    payload = summary_payload()
    payload["user_stated_facts"] = [{
        "category": "profile", "content": "长期居住在南京", "evidence_msg_index": 0,
    }]
    payload["inferred_facts"] = []
    fact = {"category": "profile", "content": trip_fact}
    if inferred:
        payload["inferred_facts"].append({**fact, "basis": "本次旅行路线"})
    else:
        payload["user_stated_facts"].append({**fact, "evidence_msg_index": 0})
    llm = fake_llm_factory([(assistant_text(json.dumps(payload, ensure_ascii=False)), None)])
    result = await consolidate(store, "shanghai", "u1", [{
        "role": "user",
        "content": "我长期居住在南京，2026年11月13日从南京往返上海，2人，预算3000元。",
    }], llm, "fake")
    assert result["ok"] and result["facts_written"] == 1
    assert [item.content for item in store.search("u1")] == ["长期居住在南京"]
    saved = store.get_summary("shanghai")
    assert any(item["content"] == trip_fact for item in saved["inferred_facts" if inferred else "user_stated_facts"])
    store.close()


@pytest.mark.asyncio
async def test_build_summary_accepts_fenced_json(fake_llm_factory):
    llm = fake_llm_factory(
        [(assistant_text(f"```json\n{json.dumps(summary_payload(), ensure_ascii=False)}\n```"), None)]
    )

    summary = await build_summary(
        [{"role": "user", "content": "预算5000，不喜欢爬山"}], llm, "fake"
    )

    assert summary is not None
    assert summary.goal == "规划杭州行程"
    assert summary.user_stated_facts[0].evidence_msg_index == 1


@pytest.mark.asyncio
async def test_invalid_summary_is_skipped(fake_llm_factory):
    llm = fake_llm_factory([(assistant_text("not-json"), None)])

    assert await build_summary([], llm, "fake") is None


@pytest.mark.asyncio
async def test_summary_mode_is_task_local_and_is_restored_after_provider_failure():
    import asyncio

    from agent.llm.runtime import is_summary_request

    entered, release = asyncio.Event(), asyncio.Event()

    class SummaryProvider:
        async def complete(self, *args, **kwargs):
            assert is_summary_request()
            entered.set()
            await release.wait()
            raise RuntimeError("provider unavailable")

    task = asyncio.create_task(build_summary([], SummaryProvider(), "local"))
    await entered.wait()
    assert not is_summary_request()
    release.set()
    with pytest.raises(RuntimeError, match="provider unavailable"):
        await task
    assert not is_summary_request()


@pytest.mark.asyncio
async def test_consolidate_writes_only_whitelisted_facts_and_caps_inference(
    tmp_path, fake_llm_factory
):
    store = MemoryStore(tmp_path / "memory.db")
    store.ensure_session("s1", "u1")
    llm = fake_llm_factory(
        [(assistant_text(json.dumps(summary_payload(), ensure_ascii=False)), None)]
    )

    result = await consolidate(
        store,
        "s1",
        "u1",
        [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "预算5000，不喜欢爬山"},
        ],
        llm,
        "fake",
    )

    assert result["ok"] is True
    assert result["facts_written"] == 3
    items = store.search("u1", limit=10)
    inferred = next(item for item in items if item.source == "inferred")
    stated = [item for item in items if item.source == "user_stated"]
    assert inferred.confidence == 0.7
    assert inferred.expires_at is not None
    assert all(item.confidence == 1.0 for item in stated)
    assert all(item.evidence for item in items)
    assert store.get_summary("s1")["goal"] == "规划杭州行程"
    assert store.conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 1


def test_profile_and_summary_share_hard_budget(tmp_path):
    store = MemoryStore(tmp_path / "memory.db")
    store.write_facts(
        "u1",
        [
            {
                "content": f"用户偏好内容 {index}" * 20,
                "source": "user_stated",
                "category": "preference",
            }
            for index in range(10)
        ],
    )
    summary = summary_payload()

    profile, recap = render_memory_context(
        store.search("u1", limit=10), summary, budget_chars=1200
    )

    assert len(profile) + len(recap) <= 1200
    assert profile.startswith("【用户画像】")
    assert recap.startswith("【本次会话已确认的信息】")
