"""Related domain regressions with shared imports and explicit fixtures."""

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from agent.integrations.evidence import EvidenceExecutor
from agent.integrations.notes import (
    build_note_evidence,
    extract_source_fields,
    select_detail_cards,
)
from agent.integrations.search import SearchSession
from agent.planning.models import PlanStep, TaskPlan
from agent.planning.requests import compact_search_keywords, search_keyword_candidates
from agent.planning.research import collect_required_facts
from agent.runtime.guard import RunGuard
from agent.runtime.orchestrator import SYSTEM_PROMPT, _run_tool_calls
from agent.runtime.tools import _run_tool_calls as _run_search_tool_calls
from agent.runtime.trace import Trace
from tests.conftest import tool_call
from tests.runtime.test_loop import StubProvider, registry, spec


@pytest.mark.parametrize("when", ["2026-10-16", "2026/10/16", "20261016", "2026年10月16日", "10月16号", "10/16", "2026年10月", "16号", "后天", "下周末", "周六"])
def test_dates_party_budget_are_removed(when):
    query = "出发地：广东省 / 深圳市\n\n想去张家界玩4天，2个人，预算2000元。"
    result = compact_search_keywords(
        f"深圳出发 {when} 张家界 4天 2个人 预算2000元 山峰 森林 天气 票价",
        query=query,
    )
    assert result == "张家界 山峰"
    assert search_keyword_candidates(
        f"{when} 张家界 山峰 森林 2人 4天", query=query,
    ) == ["张家界 山峰", "张家界 森林"]


def test_verbose_request_does_not_become_a_search_sentence():
    query = "出发地：广东省 / 深圳市\n\n想去张家界玩4天，对山峰与森林感兴趣，后天出发，2个人。请帮我规划每天的安排与交通，并分项估算费用。"
    assert compact_search_keywords(query, query=query) == "张家界 山峰"


@pytest.mark.parametrize(("raw", "expected"), [
    ("厦门 鼓浪屿 日落", "厦门 鼓浪屿"),
    ("厦门鼓浪屿", "厦门 鼓浪屿"),
    ("泉州 蟳埔簪花", "泉州 蟳埔簪花"),
    ("成都 三星堆", "成都 三星堆"),
    ("318 川藏线", "318 川藏线"),
    ("北京 城市漫游 咖啡 美食 夜景", "北京 城市漫游"),
])
def test_places_and_short_topics_are_preserved(raw, expected):
    assert compact_search_keywords(raw) == expected


def test_search_for_another_city_in_a_multi_city_trip_is_preserved():
    assert compact_search_keywords("昆明 美食", destination="香格里拉") == "昆明 美食"


@pytest.mark.parametrize(("raw", "query", "expected"), [
    (
        "苏州 目的地 行期",
        "出发地：上海\n\n目的地：苏州。\n行期：2026-10-28。\n1天。\n1人。\n总预算800元。",
        "苏州",
    ),
    (
        "目的地：苏州。行期：2026-10-28。",
        "目的地：苏州。行期：2026-10-28。",
        "苏州",
    ),
    (
        "目的地：杭州。行期：2026-10-26至2026-10-27。游览偏好：西湖。",
        "目的地：杭州。行期：2026-10-26至2026-10-27。游览偏好：西湖。",
        "杭州 西湖",
    ),
])
def test_trip_slot_labels_never_become_search_keywords(raw, query, expected):
    """Slot labels such as 目的地/行期 are structure, not searchable content."""
    assert compact_search_keywords(raw, query=query, destination="苏州") == expected


def test_city_only_request_does_not_inject_fixed_topics():
    assert compact_search_keywords("苏州", query="目的地：苏州。", destination="苏州") == "苏州"
    assert compact_search_keywords("杭州 攻略") == "杭州 攻略"


def test_merged_request_prefers_named_sights_over_prose_and_constraints():
    """A merged multi-turn request must not leak prose or care constraints."""
    merged = (
        "出发地：上海\n\n目的地：杭州。\n行期：2026-10-26至2026-10-27。\n2天。\n3人。\n总预算5000元。\n"
        "已确认偏好：不爬山。\n同行与活动约束：3名成人含两位65岁长辈；不爬山；要午休。\n"
        "游览偏好：杭州玩2天。\n本次补充：我们从上海出发，二等座往返，住1晚。"
        "请按刚才的日期、人数和预算，安排西湖、孤山，查询天气、铁路票价和小红书慢游经验，不编造数据。"
    )
    assert compact_search_keywords(merged, query=merged, destination="杭州") == "杭州 西湖"
    assert "杭州 孤山" in search_keyword_candidates(merged, query=merged, destination="杭州")
    for noise in ("目的地", "行期", "不爬山", "同行", "午休", "我们"):
        assert noise not in compact_search_keywords(merged, query=merged, destination="杭州")


def test_request_without_named_sights_uses_only_city_and_content_words():
    """Prose and trip slots are removed without merging separate interests."""
    generic = (
        "目的地：杭州。行期：2026-10-26至2026-10-27。\n"
        "已确认偏好：不爬山。\n同行与活动约束：老人同行；要午休。\n想看看风景和美食。\n"
        "本次补充：我们从上海出发，住1晚，查询天气和小红书攻略。"
    )
    result = compact_search_keywords(generic, query=generic, destination="杭州")
    assert result == "杭州 风景"
    assert "杭州 美食" in search_keyword_candidates(generic, query=generic, destination="杭州")
    for noise in ("目的地", "行期", "同行", "不爬山", "午休", "我们", "攻略", "补充"):
        assert noise not in result
    assert compact_search_keywords("苏州", query="目的地：苏州。", destination="苏州") == "苏州"


@pytest.mark.asyncio
async def test_tool_receives_normalized_keywords_and_other_arguments_are_unchanged(tmp_path):
    search = spec("rednote__search_notes", "search", required=["keywords", "limit"])
    search.parameters["properties"] = {"keywords": {"type": "string"}, "limit": {"type": "integer"}}
    other = spec("test__route", "route", required=["query"])
    provider = StubProvider([search, other], lambda _spec, _args: {"notes": []})
    query = "出发地：广东省 / 深圳市\n\n想去张家界玩4天，2个人，后天出发。"
    original = {"keywords": "2026-10-16 张家界 森林 徒步 2人 4天", "limit": 5}
    search_call = tool_call("search", search.external_name, original)["tool_calls"][0]
    route_call = tool_call("route", other.external_name, {"query": "2026-10-16 深圳到张家界"})["tool_calls"][0]
    trace = Trace(trace_dir=str(tmp_path))
    try:
        results = await _run_tool_calls(
            [search_call, route_call], registry(provider), trace, 1, RunGuard(), query=query,
            plan=TaskPlan(goal=query, constraints={"destination": "张家界"}),
        )
    finally:
        trace.close()
    assert all(json.loads(result["content"])["ok"] for result in results)
    assert provider.calls == [
        (search.external_name, {"keywords": "张家界 4日游 攻略", "limit": 5}),
        (other.external_name, {"query": "2026-10-16 深圳到张家界"}),
    ]
    assert json.loads(search_call["function"]["arguments"]) == original


@pytest.mark.asyncio
@pytest.mark.parametrize("direct_list", [False, True])
async def test_search_reads_at_most_two_details_when_live_schema_is_available(tmp_path, direct_list):
    search = spec("rednote__search_notes", "search", required=["keywords"])
    search.parameters["properties"] = {"keywords": {"type": "string"}}
    detail = spec("rednote__get_note_content", "search", required=["url"])
    detail.parameters["properties"] = {"url": {"type": "string"}}

    def handler(tool, args):
        if tool.external_name == search.external_name:
            cards = [
                {"id": "a", "title": "西安兵马俑预约攻略", "url": "https://www.xiaohongshu.com/explore/a", "published_at": "2026-10-01", "description": "需预约"},
                {"id": "b", "title": "西安城墙游览", "url": "https://www.xiaohongshu.com/explore/b", "description": "建议游玩3小时"},
                {"id": "c", "title": "第三条", "url": "https://www.xiaohongshu.com/explore/c"},
            ]
            return cards if direct_list else {"notes": cards}
        return {"url": args["url"], "content": "需要提前预约，每周一闭馆。"}

    provider = StubProvider([search, detail], handler)
    query = "去西安旅行"
    call = tool_call("s", search.external_name, {"keywords": "西安 兵马俑"})["tool_calls"][0]
    trace = Trace(trace_dir=str(tmp_path))
    try:
        results = await _run_tool_calls(
            [call], registry(provider), trace, 1, RunGuard(), query=query,
            plan=TaskPlan(goal=query, constraints={"destination": "西安"}),
        )
    finally:
        trace.close()

    result = json.loads(results[0]["content"])
    assert result["ok"] is True
    from agent.integrations.notes import select_detail_cards

    assert len(select_detail_cards(result["data"], destination="西安", limit=3)) == 3
    assert result["data"]["strategy_notes"]["detail_capability"] == "available"
    assert len(result["data"]["strategy_notes"]["notes"]) == 2
    assert [name for name, _args in provider.calls].count(detail.external_name) == 2
    notes = result["data"]["strategy_notes"]["notes"]
    first = notes[0]
    assert first["fields"]["reservation"]["evidence_snippet"] == "需要提前预约，每周一闭馆。"
    assert first["fields"]["closure_day"]["requires_official_verification"] is True
    assert any(note["published_at"] == "2026-10-01T00:00:00+00:00" for note in notes)


@pytest.mark.asyncio
@pytest.mark.parametrize("identity_mode", ["matched", "mismatched", "missing"])
async def test_auto_attached_note_body_requires_matching_source_identity(tmp_path, identity_mode):
    search = spec("rednote__search_notes", "search", required=["keywords"])
    search.parameters["properties"] = {"keywords": {"type": "string"}}
    detail = spec("rednote__get_note_content", "search", required=["url"])
    detail.parameters["properties"] = {"url": {"type": "string"}}
    note_url = "https://www.xiaohongshu.com/explore/fixture-note?tracking=search"

    def handler(tool, args):
        if tool.external_name == search.external_name:
            return {"notes": [{
                "id": "source-note-17",
                "title": "西安离线预约样例",
                "url": note_url,
            }]}
        if identity_mode == "matched":
            return {
                "id": "source-note-17",
                "url": args["url"],
                "content": "需要提前预约。",
            }
        if identity_mode == "mismatched":
            return {
                "id": "different-source-note",
                "url": args["url"],
                "content": "需要提前预约。",
            }
        return {"content": "需要提前预约。"}

    provider = StubProvider([search, detail], handler)
    trace = Trace(trace_dir=str(tmp_path))
    try:
        results = await _run_tool_calls(
            [tool_call("search", search.external_name, {"keywords": "西安预约"})["tool_calls"][0]],
            registry(provider), trace, 1, RunGuard(),
            plan=TaskPlan(goal="西安旅行", constraints={"destination": "西安"}),
        )
    finally:
        trace.close()

    envelope = json.loads(results[0]["content"])
    assert envelope["ok"] is True
    note = envelope["data"]["strategy_notes"]["notes"][0]
    assert note["source_status"] == "body_available"
    assert note["item_id"] != note["note_id"]
    assert note["evidence_bound"] is (identity_mode == "matched")
    assert (note["identity_status"] == "matched") is (identity_mode == "matched")
    assert bool(note["fields"]["reservation"]["evidence_snippet"]) is (identity_mode == "matched")


def test_prompt_no_longer_requires_dates_in_rednote_search():
    assert "按目的地、日期、主题定向搜索" not in SYSTEM_PROMPT
    assert "禁止使用‘目的地’‘行期’‘日期’‘天数’‘人数’‘预算’" in SYSTEM_PROMPT
    assert "一日游规划" in SYSTEM_PROMPT
    assert "检索意图不限于主题和地点" in SYSTEM_PROMPT
    assert "杭州 西湖’‘杭州 孤山" in SYSTEM_PROMPT
    assert "不爬山、少走路、老人同行" in SYSTEM_PROMPT
    assert "搜索命中用户点名地点不代表已经安排该地点" in SYSTEM_PROMPT
    assert "keywords 只填写最终短语本身" in SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_detail_read_can_finish_after_old_three_second_cutoff():
    import asyncio
    from dataclasses import replace

    from agent.runtime.tools import _read_note_detail

    detail = replace(spec("rednote__get_note_content", "search", required=["url"]), timeout_s=8)
    detail.parameters["properties"] = {"url": {"type": "string"}}

    class SlowDetail(StubProvider):
        async def call(self, tool, args):
            await asyncio.sleep(3.6)
            return {"ok": True, "data": {"content": "真实正文测试"}, "meta": {}}

    provider = SlowDetail([detail], lambda *_: None)

    async def allow(*_):
        return {"allow": True}

    result = await _read_note_detail(
        "https://www.xiaohongshu.com/explore/test", detail.external_name,
        registry(provider), RunGuard(wall_timeout_s=10), asyncio.Lock(),
        allow,
    )
    assert result["ok"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("externalized", [False, True])
async def test_json_text_content_reaches_detail_through_registry(tmp_path, monkeypatch, externalized):
    from dataclasses import replace
    from types import SimpleNamespace

    from agent.integrations.mcp import _response_envelope

    monkeypatch.chdir(tmp_path)
    search = spec("rednote__search_notes", "search", required=["keywords"])
    search.parameters["properties"] = {"keywords": {"type": "string"}}
    search = replace(search, max_result_chars=250 if externalized else 10_000)
    detail = spec("rednote__get_note_content", "search", required=["url"])
    detail.parameters["properties"] = {"url": {"type": "string"}}
    payload = {"data": {"notes": [
        {"id": str(i), "title": f"西安预约 {i}", "url": f"https://www.xiaohongshu.com/explore/{i}", "description": "预约提示" * 30}
        for i in range(5)
    ]}}

    class TextContentProvider(StubProvider):
        async def call(self, tool, args):
            self.calls.append((tool.external_name, args))
            data = payload if tool == search else {
                "url": args["url"],
                "content": "需要提前预约。建议游玩3小时。",
            }
            return _response_envelope(tool, SimpleNamespace(
                structured_content=None, is_error=False,
                content=[SimpleNamespace(text=json.dumps(data, ensure_ascii=False))],
            ))

    provider = TextContentProvider([search, detail], lambda *_: None)
    trace = Trace(trace_dir=str(tmp_path / "traces"))
    try:
        result = await _run_tool_calls(
            [tool_call("search", search.external_name, {"keywords": "西安"})["tool_calls"][0]],
            registry(provider), trace, 1, RunGuard(),
            plan=TaskPlan(goal="西安旅行", constraints={"destination": "西安"}),
        )
    finally:
        trace.close()
    envelope = json.loads(result[0]["content"])
    notes = envelope["data"]["strategy_notes"]
    assert notes["selected_count"] == notes["attempted_count"] == notes["body_success_count"] == 2
    assert notes["card_source"] == ("artifact" if externalized else "inline")
    assert all(item["fields"]["reservation"]["evidence_snippet"] for item in notes["notes"])
    assert len([name for name, _ in provider.calls if name == detail.external_name]) == 2


@pytest.mark.asyncio
async def test_empty_search_does_not_report_body_success(tmp_path):
    search = spec("rednote__search_notes", "search", required=["keywords"])
    detail = spec("rednote__get_note_content", "search", required=["url"])
    provider = StubProvider([search, detail], lambda *_: {"notes": []})
    trace = Trace(trace_dir=str(tmp_path))
    try:
        results = await _run_tool_calls(
            [tool_call("s", search.external_name, {"keywords": "西安"})["tool_calls"][0]],
            registry(provider), trace, 1, RunGuard(),
        )
    finally:
        trace.close()
    notes = json.loads(results[0]["content"])["data"]["strategy_notes"]
    assert notes["detail_status"] == "no_cards"
    assert notes["body_success_count"] == notes["attempted_count"] == 0


@pytest.mark.parametrize("intent", [
    "特色", "风景", "特色玩法", "摄影体验", "自驾路线", "周末行程", "路线",
    "一日游规划", "三日游攻略", "3日游路线", "2天行程规划", "三天两晚攻略",
])
def test_open_ended_intents_and_duration_guides_survive_cleaning(intent):
    raw = f"2026年10月16日 杭州 {intent} 2人 预算3000元"
    result = compact_search_keywords(raw, query="想去杭州西湖和孤山")
    assert result == f"杭州 {intent}"
    assert compact_search_keywords(result) == result


def test_explicit_search_is_not_replaced_by_request_wide_sights():
    query = "目的地：杭州。想去西湖、孤山，请搜索小红书原笔记。"
    assert search_keyword_candidates("杭州 美食", query=query) == ["杭州 美食"]
    assert search_keyword_candidates("杭州 西湖 孤山", query=query) == ["杭州 西湖", "杭州 孤山"]


def test_named_museum_does_not_collapse_to_generic_theme():
    assert compact_search_keywords("上海 上海博物馆") == "上海 上海博物馆"


def test_negative_wishes_and_slots_do_not_turn_into_search_intents():
    query = "目的地：杭州。不要安排西湖，想去孤山。3人。预算2000元。"
    assert search_keyword_candidates(query, query=query) == ["杭州 孤山"]


def test_calendar_day_followed_by_travel_prose_is_not_a_duration():
    assert compact_search_keywords("2026年10月16日游玩 杭州 风景") == "杭州 风景"


def test_random_related_wording_is_reproducible_and_without_replacement():
    def selections(seed):
        session = SearchSession(seed=seed)
        return [session.choose("杭州 风景") for _ in range(4)]

    assert selections(17) == selections(17)
    first = selections(17)
    assert set(first[:3]) == {"杭州 风景", "杭州 风光", "杭州 景色"}
    assert first[3] is None
    assert len({selections(seed)[0] for seed in range(8)}) > 1


def test_new_goals_precede_synonym_repetition_and_names_remain_exact():
    session = SearchSession(seed=9)
    assert session.choose("杭州 西湖 孤山") == "杭州 西湖"
    assert session.choose("杭州 西湖 孤山") == "杭州 孤山"
    assert session.choose("杭州 西湖 孤山") is None


def test_city_fallback_varies_and_never_adds_multiple_intents():
    session = SearchSession(seed=10)
    results = [session.choose("杭州", query="目的地：杭州。玩3天。", destination="杭州") for _ in range(5)]
    assert len(set(results)) == 5
    assert all(result and len(result.split()) == 2 for result in results)
    assert all("景点 美食" not in result for result in results)


def test_multi_day_variants_preserve_duration_and_other_city():
    session = SearchSession(seed=10)
    results = [session.choose("昆明 三日游攻略", destination="香格里拉") for _ in range(3)]
    assert len(set(results)) == 3
    assert all(result and result.startswith("昆明 三日游") for result in results)


def test_two_no_gain_results_or_source_failure_stop_word_switching():
    session = SearchSession(seed=1)
    session.observe([])
    session.observe([])
    assert session.choose("杭州 特色") is None
    session = SearchSession(seed=1, stop_reason="REDNOTE_AUTH_REQUIRED")
    assert session.choose("杭州 风景") is None
    assert SearchSession(seed=1).choose("") is None


def _tools():
    search = spec("rednote__search_notes", "search", required=["keywords"])
    search.parameters["properties"] = {"keywords": {"type": "string"}}
    detail = spec("rednote__get_note_content", "research", required=["url"])
    detail.parameters["properties"] = {"url": {"type": "string"}}
    return search, detail


def _card(identity):
    return {"title": "杭州离线攻略", "url": f"https://www.xiaohongshu.com/explore/{identity}"}


@pytest.mark.asyncio
@pytest.mark.parametrize("large,wrapped", [(False, False), (False, True), (True, False), (True, True)])
async def test_research_without_diandian_preserves_signed_detail_urls_privately(tmp_path, monkeypatch, large, wrapped):
    from dataclasses import replace

    monkeypatch.chdir(tmp_path)
    search, detail = _tools()
    search = replace(search, max_result_chars=500 if large else 12_000)
    urls = [f"{_card(f'{index:024x}')['url']}?xsec_token=synthetic-private-{index}&xsec_source=pc_search"  # public-scan: synthetic-fixture
            for index in (1, 2)]

    def handler(tool, args):
        if tool == search:
            data = {"notes": [{"title": "杭州亲子攻略", "url": url,
                               "description": "摘要" * (10_000 if large else 1)} for url in urls]}
            return json.dumps(data, ensure_ascii=False) if wrapped else data
        return {"url": args["url"], "content": "需提前预约，带孩子游览时安排休息。"}

    provider = StubProvider([search, detail], handler)
    guard = RunGuard(wall_timeout_s=600)
    execute = EvidenceExecutor(registry(provider), [], guard=guard, limit=4)
    query = "目的地：杭州。请搜索小红书亲子攻略并读取正文。"
    plan = TaskPlan(goal=query, constraints={"destination": "杭州"},
                    steps=[PlanStep(id="search", goal="攻略", capability="search")])
    await collect_required_facts(query, plan, execute)

    assert [args["url"] for name, args in provider.calls if name == detail.external_name] == urls
    assert len(guard.search_session.verified_detail_notes) == 2
    assert "synthetic-private" not in json.dumps(execute.messages, ensure_ascii=False)
    assert "xsec_token" not in json.dumps(execute.messages, ensure_ascii=False)
    artifacts = list((tmp_path / "artifacts").glob("*.txt"))
    if large:
        assert artifacts
    assert all("synthetic-private" not in path.read_text(encoding="utf-8") for path in artifacts)


@pytest.mark.asyncio
async def test_repeated_queries_change_wording_without_reading_same_note_twice(tmp_path):
    search, detail = _tools()
    count = 0

    def handler(tool, args):
        nonlocal count
        if tool == search:
            count += 1
            return {"notes": [{**_card("same-note"), "url": _card("same-note")["url"] + f"?from={count}"}]}
        return {"url": args["url"], "content": "建议提前预约。"}

    provider = StubProvider([search, detail], handler)
    tools = registry(provider)
    guard = RunGuard()
    guard.search_session = SearchSession(seed=5)
    trace = Trace(trace_dir=str(tmp_path))
    try:
        for index in range(3):
            await _run_search_tool_calls(
                tool_call(str(index), search.external_name, {"keywords": "杭州 风景"})["tool_calls"],
                tools, trace, index + 1, guard,
                plan=TaskPlan(goal="杭州旅行", constraints={"destination": "杭州"}),
            )
        stopped = await _run_search_tool_calls(
            tool_call("stop", search.external_name, {"keywords": "杭州 特色"})["tool_calls"],
            tools, trace, 4, guard,
        )
    finally:
        trace.close()
    searches = [args["keywords"] for name, args in provider.calls if name == search.external_name]
    assert len(searches) == len(set(searches)) == 3
    assert sum(name == detail.external_name for name, _ in provider.calls) == 1
    assert json.loads(stopped[0]["content"])["error"]["code"] == "SEARCH_STOPPED"


@pytest.mark.asyncio
async def test_automatic_details_are_bounded_across_queries(tmp_path):
    search, detail = _tools()
    batch = 0

    def handler(tool, args):
        nonlocal batch
        if tool == search:
            batch += 1
            return {"notes": [_card(f"batch-{batch}-{index}") for index in range(3)]}
        return {"url": args["url"], "content": "离线正文。"}

    provider = StubProvider([search, detail], handler)
    tools, guard = registry(provider), RunGuard()
    trace = Trace(trace_dir=str(tmp_path))
    try:
        for index, intent in enumerate(("特色", "风景", "美食")):
            await _run_search_tool_calls(
                tool_call(str(index), search.external_name, {"keywords": f"杭州 {intent}"})["tool_calls"],
                tools, trace, index + 1, guard,
            )
    finally:
        trace.close()
    assert sum(name == detail.external_name for name, _ in provider.calls) == 4


@pytest.mark.asyncio
async def test_varied_queries_still_obey_existing_search_budget(tmp_path):
    search, _ = _tools()
    provider = StubProvider([search], lambda *_: {"notes": [_card("one-note")]})
    tools, guard = registry(provider), RunGuard(rednote_search_calls_max_per_run=1)
    trace = Trace(trace_dir=str(tmp_path))
    try:
        await _run_search_tool_calls(tool_call("one", search.external_name, {"keywords": "杭州 风景"})["tool_calls"],
                              tools, trace, 1, guard)
        result = await _run_search_tool_calls(tool_call("two", search.external_name, {"keywords": "杭州 美食"})["tool_calls"],
                                       tools, trace, 2, guard)
    finally:
        trace.close()
    assert len(provider.calls) == 1
    assert json.loads(result[0]["content"])["error"]["code"] == "TOOL_BUDGET_EXCEEDED"


@pytest.mark.asyncio
async def test_source_failure_stops_queued_word_variants_and_keeps_result_trace(tmp_path):
    search, _ = _tools()

    class FailingProvider(StubProvider):
        async def call(self, tool, args):
            self.calls.append((tool.external_name, args))
            return {"ok": False, "error": {"code": "REDNOTE_AUTH_REQUIRED"}}

    provider = FailingProvider([search], lambda *_: None)
    trace = Trace(trace_dir=str(tmp_path))
    try:
        results = await _run_search_tool_calls(
            [tool_call(str(index), search.external_name, {"keywords": f"杭州 问题{index}"})["tool_calls"][0]
             for index in range(3)], registry(provider), trace, 1, RunGuard(),
        )
    finally:
        trace.close()
    assert len(provider.calls) == 1
    assert all(not json.loads(result["content"])["ok"] for result in results)
    events = [json.loads(line) for line in trace.path.read_text(encoding="utf-8").splitlines()]
    assert sum(event["event"] == "tool_call" for event in events) == 3
    assert sum(event["event"] == "tool_result" for event in events) == 3


@pytest.mark.asyncio
async def test_prefetch_and_model_queries_share_deduplication_and_state(tmp_path):
    search, detail = _tools()
    guard = RunGuard(wall_timeout_s=600)
    guard.search_session = SearchSession(seed=1)

    class Executor:
        trace = None
        registry = SimpleNamespace(get=lambda name: (search, None) if name == search.external_name else object() if name == detail.external_name else None)

        def __init__(self):
            self.guard = guard
            self.calls = []
            self.messages = []

        async def __call__(self, name, args):
            self.calls.append((name, args))
            if name == search.external_name:
                return {"ok": True, "data": {"notes": [_card("shared-note")]}}
            if name == detail.external_name:
                return {"ok": True, "data": {"url": args["url"], "content": "离线正文。"}}
            return {"ok": False, "error": {"code": "UNAVAILABLE"}}

    query = "目的地：杭州。想去西湖、孤山，请搜索小红书原笔记。"
    plan = TaskPlan(goal=query, constraints={"destination": "杭州"},
                    steps=[PlanStep(id="s1", goal="攻略", capability="search")])
    execute = Executor()
    await collect_required_facts(query, plan, execute)
    prefetch = [args["keywords"] for name, args in execute.calls if name == search.external_name]
    assert prefetch == ["杭州 西湖 景点攻略", "杭州 孤山 景点攻略"]
    assert sum(name == detail.external_name for name, _ in execute.calls) == 1
    provider = StubProvider([search, detail], lambda *_: {"notes": [_card("shared-note")]})
    trace = Trace(trace_dir=str(tmp_path))
    try:
        await _run_search_tool_calls(tool_call("next", search.external_name, {"keywords": "杭州 美食"})["tool_calls"],
                              registry(provider), trace, 1, guard, query=query, plan=plan)
    finally:
        trace.close()
    assert all(name != detail.external_name for name, _ in provider.calls)


def test_pending_reads_reserve_success_slots_before_async_results_arrive():
    session = SearchSession(seed=1)
    cards = [_card(str(index)) for index in range(6)]
    assert all(session.claim_detail(card) for card in cards[:4])
    assert not session.claim_detail(cards[4], replacement=True)
    session.complete_detail(cards[0], evidence_bound=False)
    assert session.claim_detail(cards[4], replacement=True)
    for card in cards[1:5]:
        session.complete_detail(card, evidence_bound=True)
    assert len(session.verified_detail_notes) == 4
    assert not session.claim_detail(cards[5])
    assert len(session.detail_notes) == 5


@pytest.mark.asyncio
async def test_empty_body_uses_next_candidate_and_preserves_failure(tmp_path):
    search, detail = _tools()

    def handler(tool, args):
        if tool == search:
            return {"notes": [_card(name) for name in ("tags-only", "body-b", "body-c")]}
        return {"url": args["url"], "content": "" if args["url"].endswith("tags-only") else "需要提前预约。",
                "tags": ["杭州旅游"]}

    provider = StubProvider([search, detail], handler)
    guard = RunGuard()
    trace = Trace(trace_dir=str(tmp_path))
    try:
        result = await _run_search_tool_calls(tool_call("s", search.external_name, {"keywords": "杭州 风景"})["tool_calls"],
                                       registry(provider), trace, 1, guard)
    finally:
        trace.close()
    notes = json.loads(result[0]["content"])["data"]["strategy_notes"]
    assert notes["attempted_count"] == 3
    assert notes["replacement_count"] == 1
    assert notes["body_success_count"] == notes["evidence_bound_count"] == 2
    assert notes["notes"][0]["unavailable_reason"] == "tags_only"
    assert notes["notes"][0]["evidence_bound"] is False
    assert len(guard.search_session.verified_detail_notes) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("all_empty", [False, True])
async def test_replacement_is_shared_and_caps_attempts_at_five(tmp_path, all_empty):
    search, detail = _tools()
    batch = 0

    def handler(tool, args):
        nonlocal batch
        if tool == search:
            batch += 1
            return {"notes": [_card(f"batch-{batch}-{index}") for index in range(3)]}
        empty = all_empty or args["url"].endswith("batch-1-0")
        return {"url": args["url"], "content": "" if empty else "真实离线正文。", "tags": ["杭州"]}

    provider = StubProvider([search, detail], handler)
    tools, guard = registry(provider), RunGuard()
    trace = Trace(trace_dir=str(tmp_path))
    try:
        for index, intent in enumerate(("特色", "风景", "美食")):
            await _run_search_tool_calls(tool_call(str(index), search.external_name, {"keywords": f"杭州 {intent}"})["tool_calls"],
                                  tools, trace, index + 1, guard)
    finally:
        trace.close()
    assert sum(name == detail.external_name for name, _ in provider.calls) == 5
    assert len(guard.search_session.verified_detail_notes) == (0 if all_empty else 4)
    assert guard.search_session.replacement_used is True


@pytest.mark.asyncio
@pytest.mark.parametrize("error_code", ["REDNOTE_AUTH_REQUIRED", "REDNOTE_ACCESS_RESTRICTED", "TOOL_TIMEOUT"])
async def test_detail_source_error_stops_replacement_and_further_queries(tmp_path, error_code):
    search, detail = _tools()

    class Provider(StubProvider):
        async def call(self, tool, args):
            if tool == detail:
                self.calls.append((tool.external_name, args))
                return {"ok": False, "error": {"code": error_code}}
            return await super().call(tool, args)

    provider = Provider([search, detail], lambda *_: {"notes": [_card(str(index)) for index in range(3)]})
    tools, guard = registry(provider), RunGuard()
    trace = Trace(trace_dir=str(tmp_path))
    try:
        first = await _run_search_tool_calls(tool_call("s", search.external_name, {"keywords": "杭州 风景"})["tool_calls"],
                                      tools, trace, 1, guard)
        await _run_search_tool_calls(tool_call("again", search.external_name, {"keywords": "杭州 美食"})["tool_calls"],
                              tools, trace, 2, guard)
    finally:
        trace.close()
    notes = json.loads(first[0]["content"])["data"]["strategy_notes"]
    assert len(provider.calls) == 2
    assert notes["attempted_count"] == 1 and notes["replacement_count"] == 0
    assert notes["notes"][0]["unavailable_reason"] == "source_error"
    assert notes["notes"][0]["error_code"] == error_code
    assert guard.search_session.stop_reason == error_code


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["research", "acting"])
@pytest.mark.parametrize("error_code", ["REDNOTE_DETAIL_UNAVAILABLE", "RESEARCH_TIMEOUT", "OPTIONAL_DETAIL_TIMEOUT"])
async def test_one_unreadable_note_uses_other_candidates_without_stopping_the_source(tmp_path, mode, error_code):
    search, detail = _tools()

    class Provider(StubProvider):
        async def call(self, tool, args):
            if tool == detail and args["url"].endswith("unreadable"):
                self.calls.append((tool.external_name, args))
                return {"ok": False, "error": {"code": error_code}}
            return await super().call(tool, args)

    def handler(tool, args):
        if tool == search:
            return {"notes": [_card(name) for name in ("unreadable", "body-b", "body-c")]}
        return {"url": args["url"], "content": "需要提前预约，并留出休息时间。"}

    provider = Provider([search, detail], handler)
    tools, guard = registry(provider), RunGuard(wall_timeout_s=600)
    if mode == "research":
        execute = EvidenceExecutor(tools, [], guard=guard, limit=5)
        query = "目的地：杭州。想去西湖，请搜索小红书原笔记。"
        plan = TaskPlan(goal=query, constraints={"destination": "杭州"},
                        steps=[PlanStep(id="search", goal="攻略", capability="search")])
        await collect_required_facts(query, plan, execute)
        failures = [json.loads(v["content"]) for v in execute.messages if v.get("role") == "tool"]
        assert any(v.get("error", {}).get("code") == error_code for v in failures)
    else:
        trace = Trace(trace_dir=str(tmp_path))
        try:
            result = await _run_search_tool_calls(
                tool_call("s", search.external_name, {"keywords": "杭州 风景"})["tool_calls"],
                tools, trace, 1, guard,
            )
        finally:
            trace.close()
        notes = json.loads(result[0]["content"])["data"]["strategy_notes"]
        assert notes["notes"][0]["error_code"] == error_code
        assert notes["notes"][0]["evidence_bound"] is False
    assert sum(name == detail.external_name for name, _ in provider.calls) == 3
    assert len(guard.search_session.verified_detail_notes) == 2
    assert guard.search_session.stop_reason is None


@pytest.mark.asyncio
async def test_no_remaining_runtime_budget_does_not_claim_or_read_details(tmp_path):
    search, detail = _tools()
    guard = RunGuard()

    def handler(tool, args):
        guard.remaining_s = lambda: 0
        return {"notes": [_card("unread")]}

    provider = StubProvider([search, detail], handler)
    trace = Trace(trace_dir=str(tmp_path))
    try:
        await _run_search_tool_calls(tool_call("s", search.external_name, {"keywords": "杭州 风景"})["tool_calls"],
                              registry(provider), trace, 1, guard)
    finally:
        trace.close()
    assert len(provider.calls) == 1
    assert not guard.search_session.detail_notes


@pytest.mark.asyncio
async def test_parallel_search_results_never_overfill_verified_or_attempt_budget(tmp_path):
    search, detail = _tools()
    batch = 0

    async def handler(tool, args):
        nonlocal batch
        await asyncio.sleep(0)
        if tool == search:
            batch += 1
            return {"notes": [_card(f"batch-{batch}-{index}") for index in range(3)]}
        return {"url": args["url"], "content": "" if args["url"].endswith("batch-1-0") else "离线正文。"}

    provider = StubProvider([search, detail], handler)
    guard = RunGuard()
    trace = Trace(trace_dir=str(tmp_path))
    try:
        await _run_search_tool_calls([
            tool_call(str(index), search.external_name, {"keywords": f"杭州 {intent}"})["tool_calls"][0]
            for index, intent in enumerate(("特色", "风景", "美食"))
        ], registry(provider), trace, 1, guard)
    finally:
        trace.close()
    assert len(guard.search_session.detail_notes) <= 5
    assert len(guard.search_session.verified_detail_notes) <= 4
    assert len(guard.search_session.completed_detail_notes) == len(guard.search_session.detail_notes)


@pytest.mark.asyncio
async def test_prefetch_honors_executor_limit_without_reserving_unexecuted_read():
    search, detail = _tools()

    def handler(tool, args):
        if tool == search:
            return {"notes": [_card(name) for name in ("tags-only", "body-b", "body-c")]}
        return {"url": args["url"], "content": "" if args["url"].endswith("tags-only") else "离线正文。", "tags": ["杭州"]}

    provider = StubProvider([search, detail], handler)
    guard = RunGuard(wall_timeout_s=600)
    execute = EvidenceExecutor(registry(provider), [], guard=guard, limit=5)
    query = "目的地：杭州。想去西湖、孤山，请搜索小红书原笔记。"
    plan = TaskPlan(goal=query, constraints={"destination": "杭州"},
                    steps=[PlanStep(id="search", goal="攻略", capability="search")])
    await collect_required_facts(query, plan, execute)
    assert execute.count == 5
    assert sum(name == detail.external_name for name, _ in provider.calls) == 3
    assert len(guard.search_session.detail_notes) == 3
    assert len(guard.search_session.verified_detail_notes) == 2
    assert any("未取得可核验正文" in note for note in plan.constraints["research_notes"])


def test_detail_cards_are_ranked_and_deduplicated_by_relevance():
    cards = [
        {"title": "无关美食", "url": "https://www.xiaohongshu.com/explore/food", "snippet": "吃饭"},
        {"title": "西安兵马俑预约", "url": "https://www.xiaohongshu.com/explore/museum", "snippet": "建议提前预约"},
        {"title": "重复", "url": "https://www.xiaohongshu.com/explore/museum"},
    ]
    selected = select_detail_cards(cards, destination="西安 兵马俑", limit=2)
    assert [item["url"] for item in selected] == ["https://www.xiaohongshu.com/explore/museum", "https://www.xiaohongshu.com/explore/food"]


def test_intent_ranking_uses_six_candidates_and_deduplicates_tracking_urls():
    cards = [{"title": f"杭州美食{i}", "url": f"https://www.xiaohongshu.com/explore/{i}"} for i in range(5)]
    cards += [{"title": "杭州风景散步", "url": "https://www.xiaohongshu.com/explore/scenic?token=first"},
              {"title": "杭州风景散步", "url": "https://www.xiaohongshu.com/explore/scenic?token=second"}]
    selected = select_detail_cards(cards, destination="杭州", intent="杭州 风景", limit=6)
    assert len(selected) == 6
    assert selected[0]["title"] == "杭州风景散步"
    assert sum("/scenic" in card["url"] for card in selected) == 1


def test_preferred_source_requires_exact_identity_and_consistent_declared_id():
    target = "0123456789abcdef01234561"
    other = "0123456789abcdef01234562"
    cards = [
        {"title": "杭州风景同标题", "url": f"https://www.xiaohongshu.com/explore/{other}", "note_id": target},
        {"title": "杭州风景同标题", "url": f"https://www.xiaohongshu.com/explore/{target}", "note_id": target},
    ]
    selected = select_detail_cards(cards, destination="杭州", intent="杭州 风景", preferred_note_ids={target})
    assert selected[0]["url"].endswith(target)
    assert selected[0]["reference_match"] is True and selected[1]["reference_match"] is False


def test_duration_intent_matches_same_day_count_without_favoring_other_days():
    cards = [
        {"title": "杭州一日游攻略", "url": "https://www.xiaohongshu.com/explore/day1"},
        {"title": "杭州3天2晚攻略", "url": "https://www.xiaohongshu.com/explore/day3"},
    ]
    selected = select_detail_cards(cards, destination="杭州", intent="杭州 三日游规划")
    assert selected[0]["url"].endswith("day3")


def test_old_operational_note_is_downgraded_but_not_deleted():
    now = datetime(2026, 10, 14, tzinfo=UTC)
    cards = [{"title": "预约提醒", "url": "https://www.xiaohongshu.com/explore/note", "published_at": "2025-01-01"}]
    record = select_detail_cards(cards, now=now)[0]
    assert record["age_days"] > 365
    fields = extract_source_fields(
        {"url": record["url"], "content": "需要提前预约，每周一闭馆。"},
        card=record,
        fetched_at=now,
    )
    assert fields["fields"]["reservation"]["value"] == "需要提前预约，每周一闭馆。"
    assert fields["fields"]["reservation"]["freshness"] == "stale_for_operational_rule"
    assert fields["fields"]["closure_day"]["requires_official_verification"] is True


def test_unknown_publish_date_stays_unknown_and_no_unmentioned_field_is_invented():
    card = select_detail_cards([{"title": "景点记录", "url": "https://www.xiaohongshu.com/explore/note"}])[0]
    fields = extract_source_fields("沿湖散步风景很好。", card=card)
    assert fields["publish_date_status"] == "unknown"
    assert all(value["value"] is None for value in fields["fields"].values())
    assert all(value["freshness"] == "unknown" for value in fields["fields"].values())


def test_body_fields_keep_exact_evidence_and_operational_caveat():
    now = datetime(2026, 10, 14, tzinfo=UTC)
    card = select_detail_cards([{"id": "n-1", "title": "西安攻略", "url": "https://www.xiaohongshu.com/explore/note", "date": "2026-10-01"}], now=now)[0]
    body = {
        "note_id": "n-1",
        "url": card["url"],
        "content": "建议提前7天预约。\n每周一闭馆。建议游玩3小时。不要在正门口打车。",
    }
    record = extract_source_fields(body, card=card, fetched_at=now)
    assert record["note_id"] == "n-1"
    assert record["fields"]["reservation"]["evidence_snippet"] == "建议提前7天预约。"
    assert record["fields"]["closure_day"]["evidence_snippet"] == "每周一闭馆。"
    assert record["fields"]["visit_duration"]["evidence_snippet"] == "建议游玩3小时。"
    assert record["fields"]["pitfalls"]["evidence_snippet"] == "不要在正门口打车。"
    assert record["fields"]["reservation"]["requires_official_verification"] is True


def test_search_cards_explicitly_report_no_detail_capability():
    view = build_note_evidence({"notes": [{"title": "地点", "url": "https://www.xiaohongshu.com/explore/note"}]}, destination="地点")
    assert view["detail_capability"] == "unavailable"
    assert view["notes"][0]["detail_status"] == "not_read"
    assert view["notes"][0]["published_at_status"] == "unknown"


_URL = "https://www.xiaohongshu.com/explore/fixture-note?tracking=search"


def _identity_card(*, note_id="source-note-17"):
    return {
        "note_id": note_id,
        "item_id": "ev_local-card-key",
        "url": _URL,
        "title": "离线样例",
        "published_at": None,
        "age_days": None,
    }


@pytest.mark.parametrize("encoded", [False, True])
def test_tags_only_response_keeps_identity_but_never_becomes_body_evidence(encoded):
    payload = {"url": _URL, "content": "", "tags": ["提前预约", "杭州旅游"], "title": "只有标签"}
    record = extract_source_fields(json.dumps(payload) if encoded else payload, card=_identity_card(note_id=None))
    assert record["identity_status"] == "matched"
    assert record["unavailable_reason"] == "tags_only"
    assert record["body_available"] is record["evidence_bound"] is False
    assert all(field["value"] is None for field in record["fields"].values())


@pytest.mark.parametrize("payload,reason", [
    ({"content": "   "}, "empty_body"),
    ({"content": "", "imgs": ["image"]}, "media_only"),
    ({"content": "", "videos": ["video"]}, "media_only"),
    ({"content": "#提前预约 #杭州旅游"}, "tags_only"),
])
def test_unavailable_text_has_an_explicit_reason(payload, reason):
    record = extract_source_fields({"url": _URL, **payload}, card=_identity_card(note_id=None))
    assert record["unavailable_reason"] == reason
    assert record["body_available"] is record["evidence_bound"] is False


@pytest.mark.parametrize("url,reason", [("https://www.xiaohongshu.com/explore/other", "identity_mismatch"), (None, "identity_missing")])
def test_real_text_with_bad_identity_is_not_a_verified_body(url, reason):
    payload = {"content": "需要提前预约。"}
    if url:
        payload["url"] = url
    record = extract_source_fields(payload, card=_identity_card(note_id=None))
    assert record["body_available"] is True
    assert record["evidence_bound"] is False
    assert record["unavailable_reason"] == reason


def test_real_bound_body_has_no_unavailable_reason():
    record = extract_source_fields({"content": "需要提前预约。", "url": _URL}, card=_identity_card(note_id=None))
    assert record["evidence_bound"] is True
    assert record["unavailable_reason"] is None


def test_selected_card_preserves_raw_source_id_and_local_item_id_separately():
    card = select_detail_cards({"items": [{
        "id": "source-note-17",
        "title": "离线样例",
        "url": _URL,
    }]})[0]

    assert card["note_id"] == "source-note-17"
    assert card["item_id"] != card["note_id"]
    assert card["note_identity"]


def test_matching_detail_identity_allows_literal_fields_to_be_bound():
    result = extract_source_fields(
        {"note_id": "source-note-17", "url": _URL, "content": "需要提前预约。"},
        card=_identity_card(),
    )

    assert result["note_id"] == "source-note-17"
    assert result["item_id"] == "ev_local-card-key"
    assert result["identity_status"] == "matched"
    assert result["evidence_bound"] is True
    assert result["fields"]["reservation"]["evidence_snippet"] == "需要提前预约。"


def test_mismatched_detail_identity_keeps_body_status_without_binding_fields():
    result = extract_source_fields(
        {"note_id": "other-source-note", "url": _URL, "content": "需要提前预约。"},
        card=_identity_card(),
    )

    assert result["source_status"] == "body_available"
    assert result["identity_status"] == "mismatch"
    assert result["evidence_bound"] is False
    assert result["fields"]["reservation"]["value"] is None
    assert result["fields"]["reservation"]["evidence_snippet"] is None


def test_missing_detail_identity_keeps_body_status_without_binding_fields():
    result = extract_source_fields(
        {"content": "需要提前预约。"},
        card=_identity_card(),
    )

    assert result["source_status"] == "body_available"
    assert result["identity_status"] == "missing"
    assert result["evidence_bound"] is False
    assert result["fields"]["reservation"]["value"] is None


def test_url_identity_can_bind_when_search_has_no_source_note_id():
    result = extract_source_fields(
        {"url": "https://www.xiaohongshu.com/explore/fixture-note?tracking=detail", "content": "需要提前预约。"},
        card=_identity_card(note_id=None),
    )

    assert result["note_id"] is None
    assert result["response_note_id"] is None
    assert result["identity_status"] == "matched"
    assert result["evidence_bound"] is True
    assert result["fields"]["reservation"]["evidence_snippet"] == "需要提前预约。"
