"""Related domain regressions, sharing imports and explicit test helpers."""

import json

import pytest

from agent.integrations.content import (
    extract_html,
    prepare_evidence_view,
    search_card_items,
)
from agent.integrations.evidence import EvidenceExecutor
from agent.integrations.registry import post_process
from agent.itinerary.evidence import (
    _amap_evidence,
    _bind_rail_candidate,
    _rail_fact_evidence_id,
)
from agent.schemas import DayItem, ToolSpec, TransportItem, TransportStep


@pytest.fixture(autouse=True)
def isolated_evidence_storage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("agent.storage.source_status.settings.source_status_db_path", str(tmp_path / "source-status.db"))


@pytest.mark.asyncio
async def test_restore_search_cards_uses_item_cursor_and_merges_arrays():
    from agent.integrations.evidence import restore_envelope
    from agent.integrations.registry import externalize

    cards = [{"item_id": f"card-{i}", "title": f"景点{i}", "snippet": "资料" * 12000} for i in range(3)]
    reference = externalize(json.dumps(cards, ensure_ascii=False), "search")
    result = await restore_envelope({"ok": True, "meta": {"ref": reference}})
    assert result["ok"] is True
    assert result["data"] == cards


@pytest.mark.asyncio
@pytest.mark.parametrize("size,complete", [(200000, True), (200001, False)])
async def test_restore_respects_full_text_completion_bound(size, complete):
    from agent.integrations.evidence import restore_envelope
    from agent.integrations.registry import externalize

    reference = externalize("文" * size, "text")
    result = await restore_envelope({"ok": True, "meta": {"ref": reference}})
    assert result["ok"] is complete
    if complete:
        assert result["data"] == "文" * size
    else:
        assert result["error"]["code"] == "EVIDENCE_INCOMPLETE"


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", [None, 0, -1, True, "1", 1.5])
async def test_restore_rejects_invalid_or_nonprogressing_cursor(monkeypatch, cursor):
    from agent.integrations.evidence import restore_envelope

    async def read(*_args, **_kwargs):
        return {"content": "partial", "has_more": True, "next_offset": cursor}

    monkeypatch.setattr("agent.tools_local.planning.read_artifact", read)
    result = await restore_envelope({"ok": True, "meta": {"ref": "artifact://artifacts/test.txt"}})
    assert result["ok"] is False
    assert result["error"]["code"] == "EVIDENCE_INCOMPLETE"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "malformed", "cancelled", "trace_exception", "trace_cancelled"])
async def test_executor_keeps_tool_messages_paired_on_execution_failure(failure):
    import asyncio

    from agent.errors import validate_messages

    class Registry:
        def get(self, name):
            return True

        async def execute(self, *args, **kwargs):
            if failure == "exception":
                raise RuntimeError("private provider details")
            if failure == "cancelled":
                raise asyncio.CancelledError
            if failure.startswith("trace_"):
                return json.dumps({"ok": True, "data": {}})
            return "invalid json"

    class Trace:
        def event(self, event, **fields):
            if event == "tool_call" and failure.startswith("trace_"):
                if failure == "trace_cancelled":
                    raise asyncio.CancelledError
                raise RuntimeError("private trace details")

    messages = []
    executor = EvidenceExecutor(Registry(), messages, trace=Trace())
    if failure in {"cancelled", "trace_cancelled"}:
        with pytest.raises(asyncio.CancelledError):
            await executor("fixture", {})
        expected = "RESEARCH_CANCELLED"
    else:
        result = await executor("fixture", {})
        expected = "TOOL_EXCEPTION"
        assert result["error"]["code"] == expected
    assert len(messages) == 2
    validate_messages([{"role": "system", "content": "test"}, {"role": "user", "content": "test"}, *messages])
    assert json.loads(messages[1]["content"])["error"]["code"] == expected
    assert "private provider details" not in messages[1]["content"]


@pytest.mark.parametrize("content,available", [("", False), ("  ", False), ("预约信息" * 500, True)])
def test_note_body_marker_uses_original_body_before_externalization(tmp_path, monkeypatch, content, available):
    monkeypatch.chdir(tmp_path)
    spec = ToolSpec(
        external_name="rednote__get_note_content", kind="mcp", namespace="rednote",
        real_name="get_note_content", description="正文", parameters={"type": "object"},
        max_result_chars=200,
    )
    result = post_process({"ok": True, "data": {"content": content}, "meta": {}}, spec)
    assert result["meta"]["body_available"] is available
    assert result["meta"]["result_chars"] > 0
    if available:
        assert result["meta"]["truncated"] == "externalized"


FROZEN_HTML_SAMPLES = [
    '<html><nav>顶部导航</nav><main><article><h1>兵马俑开放时间</h1><p>周一闭馆，旺季提前预约。</p></article></main><footer>备案信息</footer></html>',
    '<html><div class="sidebar">推荐文章</div><main><p>景区建议游览四小时。</p></main><div class="ad-slot">广告</div></html>',
    '<html><main><p>第一段包含周一闭馆信息。</p><p>第一段包含周一闭馆信息。</p><p>第二段建议预约。</p></main></html>',
    '<html><article><h2>城墙骑行</h2><p>南门开放到晚间。</p></article></html>',
    '<html><main><p>交通：地铁二号线到永宁门。</p><p>门票建议当天复查。</p></main></html>',
    '<html><main><blockquote>雨天石阶较滑。</blockquote><p>穿防滑鞋，预留两小时。</p></main></html>',
    '<html><main><h1>预约规则</h1><ul><li>实名预约。</li><li>携带证件。</li></ul></main></html>',
    '<html><main><p>第一天先到大雁塔。</p><p>第二天游览陕西历史博物馆。</p></main><aside>热门搜索</aside></html>',
    '<html><div class="navigation">站点导航</div><main><p>高峰期排队约一小时。</p></main></html>',
    '<html><main><p>开放时间以官方公告为准，周末人流较大，请尽早入园。</p></main></html>',
]


FROZEN_KEY_FACTS = [
    "周一闭馆", "四小时", "第二段建议预约", "南门开放到晚间", "地铁二号线",
    "预留两小时", "实名预约", "陕西历史博物馆", "排队约一小时", "开放时间以官方公告为准",
]


def test_rednote_text_cards_keep_multiline_content_and_full_detail_url():
    from agent.integrations.notes import select_detail_cards

    url = "https://www.xiaohongshu.com/explore/fixture?xsec_token=fixture-token&xsec_source=pc_search"
    text = f"标题: 上海豫园\n作者: 离线样本\n内容: 提前预约。\n建议游玩2小时。\n点赞: 11\n评论: 0\n链接: {url}\n---"
    view = prepare_evidence_view(text, "rednote__search_notes")
    assert view.extraction["total_items"] == 1
    cards = select_detail_cards(view.data, destination="上海")
    assert cards[0]["url"] == url
    assert "建议游玩2小时" in cards[0]["snippet"]
    assert select_detail_cards(text.replace(url, "https://attacker.example/note")) == []
    assert select_detail_cards("标题: 不完整记录") == []


def test_ten_frozen_html_samples_retain_key_facts_and_remove_page_noise():
    for sample, key_fact in zip(FROZEN_HTML_SAMPLES, FROZEN_KEY_FACTS, strict=True):
        cleaned, status, counts = extract_html(sample)
        assert status == "extracted"
        assert key_fact in cleaned
        assert counts["output_chars"] < counts["input_chars"]
        assert "顶部导航" not in cleaned
        assert "备案信息" not in cleaned
        assert "广告" not in cleaned
        assert "热门搜索" not in cleaned


def test_html_noise_sample_reduces_model_text_by_at_least_forty_percent():
    html = (
        "<html><nav>" + "导航栏目 " * 80 + "</nav><main><article>"
        "<h1>开放时间</h1><p>周一闭馆，建议提前预约，游览约三小时。</p>"
        "</article></main><footer>" + "备案链接 " * 80 + "</footer></html>"
    )
    cleaned, status, counts = extract_html(html)
    assert status == "extracted"
    assert counts["output_chars"] <= counts["input_chars"] * 0.6
    assert "周一闭馆" in cleaned
    assert "导航栏目" not in cleaned


def test_structured_search_cards_keep_item_boundaries_unknown_dates_and_stable_ids():
    data = {"query": "兵马俑", "items": [
        {"title": "预约说明", "url": "https://example.test/a", "summary": "周一闭馆", "note_id": "a", "extra": "ignored"},
        {"name": "游览建议", "link": "https://example.test/b", "date": "2026-01-01", "description": "建议三小时", "id": "b"},
    ]}
    first = prepare_evidence_view(data, "rednote__search_notes")
    second = prepare_evidence_view(data, "rednote__search_notes")
    items = first.data["items"]
    assert len(items) == 2
    assert items[0]["published_at"] is None
    assert items[0]["snippet"] == "周一闭馆"
    assert "extra" not in items[0]
    assert all(item["item_id"] == same["item_id"] for item, same in zip(items, second.data["items"]))
    assert items[0]["item_id"] != items[1]["item_id"]


def test_html_extraction_falls_back_to_exact_original_on_unrecognized_shape():
    html = "<html><body><div>布局脚本意料之外</div></body></html>"
    cleaned, status, counts = extract_html(html)
    assert status == "fallback_raw"
    assert cleaned == html
    assert counts["input_chars"] == counts["output_chars"]


def test_json_text_content_and_nested_search_results_share_card_projection():
    raw = {"data": {"notes": [{"id": "n", "title": "西安预约", "url": "https://www.xiaohongshu.com/explore/n"}]}}
    view = prepare_evidence_view(json.dumps(raw, ensure_ascii=False), "rednote__search_notes")
    assert view.changed
    assert view.extraction["total_items"] == 1
    assert view.data[0]["note_id"] == "n"
    assert view.data[0]["item_id"].startswith("ev_")
    assert prepare_evidence_view("{invalid prose", "rednote__search_notes").changed is False


@pytest.mark.parametrize("encode", [False, True])
def test_search_result_list_keeps_cards_after_strategy_evidence_is_attached(encode):
    cards = [{"note_id": "n", "title": "杭州特色玩法", "url": "https://www.xiaohongshu.com/explore/n"}]
    wrapped = {"search_results": json.dumps(cards) if encode else cards,
               "strategy_notes": {"notes": [{"title": "not-a-search-card"}]}}
    assert search_card_items(wrapped) == cards
    view = prepare_evidence_view(wrapped, "rednote__search_notes")
    assert view.extraction["total_items"] == 1
    assert view.data[0]["note_id"] == "n"


def test_standard_rednote_paths_share_semantic_identity_and_ignore_query():
    from agent.integrations.content import note_identity_from_url

    note_id = "0123456789abcdef01234567"
    assert note_identity_from_url(
        f"https://www.xiaohongshu.com/explore/{note_id.upper()}?xsec_token=fixture#ignored"  # public-scan: synthetic-fixture
    ) == f"note:{note_id}"
    assert note_identity_from_url(
        f"https://xiaohongshu.com/discovery/item/{note_id}/?other=fixture"
    ) == f"note:{note_id}"
    assert note_identity_from_url("https://www.xiaohongshu.com/explore/not-an-id").startswith("url-sha256:")
    assert note_identity_from_url(f"https://xiaohongshu.com.evil.test/explore/{note_id}") is None
    assert note_identity_from_url(f"https://user@example.com@xiaohongshu.com/explore/{note_id}") is None


def test_search_projection_keeps_source_note_id_separate_from_local_item_id():
    first = prepare_evidence_view({"items": [{
        "id": "source-note-17",
        "title": "离线样例",
        "url": "https://www.xiaohongshu.com/explore/fixture?xsec_token=first&from=search",  # public-scan: synthetic-fixture
    }]}, "rednote__search_notes").data["items"][0]
    second = prepare_evidence_view({"items": [{
        "title": "离线样例",
        "url": "https://www.xiaohongshu.com/explore/fixture?xsec_token=second&from=detail",  # public-scan: synthetic-fixture
    }]}, "rednote__search_notes").data["items"][0]

    assert first["note_id"] == "source-note-17"
    assert first["item_id"] != first["note_id"]
    assert second["note_id"] is None
    assert second["item_id"] != second["note_id"]
    assert first["note_identity"] == second["note_identity"]
    assert first["note_identity"] != first["note_id"]


def _suzhou_rail_candidate(**changes):
    candidate = {
        "start_date": "2026-10-28",
        "start_train_code": "G3091",
        "start_time": "06:38",
        "arrive_time": "06:53",
        "lishi": "00:15",
        "from_station": "上海松江",
        "to_station": "苏州南",
        "prices": [{"seat_name": "二等座", "price": 15, "num": "有"}],
    }
    candidate.update(changes)
    return candidate


def _suzhou_rail_fact_messages(candidates):
    call_id = "suzhou-city-search"
    return [
        {
            "role": "assistant",
            "tool_calls": [{
                "id": call_id,
                "function": {
                    "name": "rail__get-tickets",
                    "arguments": json.dumps({
                        "fromStation": "上海",
                        "toStation": "苏州",
                        "date": "2026-10-28",
                    }, ensure_ascii=False),
                },
            }],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps({
                "ok": True,
                "tool": "rail__get-tickets",
                "data": candidates,
            }, ensure_ascii=False),
        },
    ]


def _suzhou_rail_fact():
    return TransportItem(
        mode="rail",
        from_name="上海松江站",
        to_name="苏州南站",
        duration_min=15,
        fare_cny=15,
        departure_window="06:38-06:53",
        summary="G3091次，06:38-06:53，二等座 ¥15",
        source={
            "kind": "tool",
            "tool": "rail__get-tickets",
            "evidence_id": "suzhou-city-search",
        },
    )


def test_city_level_rail_search_binds_one_exact_suzhou_station_candidate():
    messages = _suzhou_rail_fact_messages([
        _suzhou_rail_candidate(),
        _suzhou_rail_candidate(
            start_train_code="G19",
            from_station="苏州北",
            to_station="上海虹桥",
        ),
    ])

    evidence_id = _rail_fact_evidence_id(
        _suzhou_rail_fact(),
        messages,
        "suzhou-city-search",
        "2026-10-28",
        requested_from="上海松江站",
        requested_to="苏州南站",
    )

    assert evidence_id == "suzhou-city-search"


@pytest.mark.parametrize(
    ("candidate_changes", "second_candidate_changes"),
    [
        ({"start_date": "2026-10-29"}, None),
        ({"start_train_code": "G19"}, None),
        ({"from_station": "上海站"}, None),
        ({"to_station": "苏州北"}, None),
        ({"prices": [{"seat_name": "一等座", "price": 15, "num": "有"}]}, None),
        ({"prices": [{"seat_name": "二等座", "price": 16, "num": "有"}]}, None),
        ({}, {}),
        ({}, {"prices": [{"seat_name": "二等座", "price": 16, "num": "有"}]}),
    ],
)
def test_city_level_rail_search_rejects_mismatched_or_ambiguous_candidates(
    candidate_changes, second_candidate_changes
):
    candidates = [_suzhou_rail_candidate(**candidate_changes)]
    if second_candidate_changes is not None:
        candidates.append(_suzhou_rail_candidate(**second_candidate_changes))

    evidence_id = _rail_fact_evidence_id(
        _suzhou_rail_fact(),
        _suzhou_rail_fact_messages(candidates),
        "suzhou-city-search",
        "2026-10-28",
        requested_from="上海松江站",
        requested_to="苏州南站",
    )

    assert evidence_id is None


@pytest.mark.parametrize(
    ("direction", "date", "from_name", "to_name", "window", "duration", "code", "fare", "candidate"),
    [
        (
            "outbound", "2026-10-26", "上海虹桥站", "杭州东站", "07:48-08:30",
            39, "G2189", 52,
            {
                "start_date": "2026-10-26", "start_train_code": "G2189",
                "start_time": "07:48", "arrive_time": "08:27", "lishi": "00:39",
                "from_station": "金山北", "to_station": "杭州东",
                "prices": [{"seat_name": "二等座", "price": 52, "num": "有"}],
            },
        ),
        (
            "return", "2026-10-27", "杭州东站", "上海虹桥站", "18:52-20:36",
            32, "G7550", None,
            {
                "start_date": "2026-10-27", "start_train_code": "G7550",
                "start_time": "18:52", "arrive_time": "19:24", "lishi": "00:32",
                "from_station": "杭州东", "to_station": "金山北",
                "prices": [{"seat_name": "二等座", "price": 61, "num": "有"}],
            },
        ),
    ],
)
def test_city_level_query_binds_exact_nested_selection_and_rewrites_actual_station_pair(
    direction, date, from_name, to_name, window, duration, code, fare, candidate,
):
    fact = TransportItem(
        mode="高铁", from_name=from_name, to_name=to_name,
        departure_window=window, duration_min=duration,
        source={"kind": "tool", "tool": "rail__get-tickets"},
        route_steps=[TransportStep(
            mode="train", from_name=from_name, to_name=to_name,
            time_window=("07:48-08:27" if direction == "outbound" else "18:52-19:24"),
            duration_min=duration, fare_cny=fare,
            instruction=f"乘坐{code}次列车，二等座。",
            source={"kind": "tool", "tool": "rail__get-tickets"},
        )],
    )
    origin, destination = ("上海", "杭州") if direction == "outbound" else ("杭州", "上海")
    call_id = f"hangzhou-{direction}"
    messages = [
        {"role": "user", "content": "3人从上海去杭州，两日往返。"},
        {
            "role": "assistant",
            "tool_calls": [{
                "id": call_id,
                "function": {
                    "name": "rail__get-tickets",
                    "arguments": json.dumps({
                        "fromStation": origin, "toStation": destination, "date": date,
                    }, ensure_ascii=False),
                },
            }],
        },
        {
            "role": "tool", "tool_call_id": call_id,
            "content": json.dumps({
                "ok": True, "tool": "rail__get-tickets", "data": [candidate],
            }, ensure_ascii=False),
        },
    ]

    assert _bind_rail_candidate(fact, messages, date, "二等座", origin, destination)

    expected_from, expected_to = (
        ("金山北站", "杭州东站")
        if direction == "outbound"
        else ("杭州东站", "金山北站")
    )
    assert (fact.from_name, fact.to_name) == (expected_from, expected_to)
    assert fact.summary.startswith(code)
    assert fact.fare_cny == (fare if fare is not None else 61)
    assert fact.source.evidence_id == call_id
    assert fact.route_steps[0].time_window == ("07:48-08:27" if direction == "outbound" else "18:52-19:24")


def test_city_level_rail_binding_does_not_replace_a_user_locked_station():
    candidate = {
        "start_date": "2026-10-26", "start_train_code": "G2189",
        "start_time": "07:48", "arrive_time": "08:27", "lishi": "00:39",
        "from_station": "金山北", "to_station": "杭州东",
        "prices": [{"seat_name": "二等座", "price": 52, "num": "有"}],
    }
    fact = TransportItem(
        mode="高铁", from_name="上海虹桥站", to_name="杭州东站",
        departure_window="07:48-08:30", duration_min=39,
        source={"kind": "tool", "tool": "rail__get-tickets"},
        route_steps=[TransportStep(
            mode="train", from_name="上海虹桥站", to_name="杭州东站",
            time_window="07:48-08:27", duration_min=39, fare_cny=52,
            instruction="乘坐G2189次列车，二等座。",
            source={"kind": "tool", "tool": "rail__get-tickets"},
        )],
    )
    messages = _suzhou_rail_fact_messages([candidate])
    messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps({
        "fromStation": "上海", "toStation": "杭州", "date": "2026-10-26",
    }, ensure_ascii=False)
    messages[1]["content"] = json.dumps({
        "ok": True, "tool": "rail__get-tickets", "data": [candidate],
    }, ensure_ascii=False)
    messages[0]["tool_calls"][0]["id"] = "locked-station-call"
    messages[1]["tool_call_id"] = "locked-station-call"
    messages.insert(0, {"role": "user", "content": "必须从上海虹桥站出发。"})

    before = fact.model_dump(mode="json")
    assert not _bind_rail_candidate(
        fact, messages, "2026-10-26", "二等座", "上海", "杭州"
    )
    assert fact.model_dump(mode="json") == before


def test_city_level_nested_selection_chooses_one_matching_row_from_multiple_results():
    selected = {
        "start_date": "2026-10-26", "start_train_code": "G2189",
        "start_time": "07:48", "arrive_time": "08:27", "lishi": "00:39",
        "from_station": "金山北", "to_station": "杭州东",
        "prices": [{"seat_name": "二等座", "price": 52, "num": "有"}],
    }
    other = {
        **selected,
        "start_train_code": "G2190",
        "start_time": "08:00", "arrive_time": "08:41", "lishi": "00:41",
        "prices": [{"seat_name": "二等座", "price": 54, "num": "有"}],
    }
    fact = TransportItem(
        mode="高铁", from_name="上海虹桥站", to_name="杭州东站",
        departure_window="07:48-08:30", duration_min=39,
        summary="去程高铁班次待核验。",
        source={"kind": "tool", "tool": "rail__get-tickets"},
        route_steps=[TransportStep(
            mode="train", from_name="上海虹桥站", to_name="杭州东站",
            time_window="07:48-08:27", duration_min=39, fare_cny=52,
            instruction="乘坐G2189次列车，二等座。",
            source={"kind": "tool", "tool": "rail__get-tickets"},
        )],
    )
    messages = [
        {"role": "user", "content": "3人从上海去杭州，两日往返。"},
        {
            "role": "assistant", "tool_calls": [{
                "id": "nested-city-call",
                "function": {"name": "rail__get-tickets", "arguments": json.dumps({
                    "fromStation": "上海", "toStation": "杭州", "date": "2026-10-26",
                }, ensure_ascii=False)},
            }],
        },
        {"role": "tool", "tool_call_id": "nested-city-call", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [selected, other],
        }, ensure_ascii=False)},
    ]

    assert _bind_rail_candidate(fact, messages, "2026-10-26", "二等座", "上海", "杭州")
    assert (fact.from_name, fact.to_name) == ("金山北站", "杭州东站")
    assert fact.summary.startswith("G2189次")
    assert fact.fare_cny == 52
    assert fact.source.evidence_id == "nested-city-call"


@pytest.mark.parametrize(
    "boundary", ["wrong_train", "duplicate_result", "incomplete_history"]
)
def test_city_level_nested_station_rewrite_rejects_ambiguous_or_locked_selection(boundary):
    candidate = {
        "start_date": "2026-10-26", "start_train_code": "G2189",
        "start_time": "07:48", "arrive_time": "08:27", "lishi": "00:39",
        "from_station": "金山北", "to_station": "杭州东",
        "prices": [{"seat_name": "二等座", "price": 52, "num": "有"}],
    }
    fact = TransportItem(
        mode="高铁", from_name="上海虹桥站", to_name="杭州东站",
        departure_window="07:48-08:30", duration_min=39,
        summary="去程高铁班次待核验。",
        source={"kind": "tool", "tool": "rail__get-tickets"},
        route_steps=[TransportStep(
            mode="train", from_name="上海虹桥站", to_name="杭州东站",
            time_window="07:48-08:27", duration_min=39, fare_cny=52,
            instruction="乘坐G3099次列车，二等座。",
            source={"kind": "tool", "tool": "rail__get-tickets"},
        )],
    )
    messages = [
        {"role": "user", "content": "3人从上海去杭州，两日往返。"},
        {
            "role": "assistant", "tool_calls": [{
                "id": "nested-city-call",
                "function": {"name": "rail__get-tickets", "arguments": json.dumps({
                    "fromStation": "上海", "toStation": "杭州", "date": "2026-10-26",
                }, ensure_ascii=False)},
            }],
        },
        {"role": "tool", "tool_call_id": "nested-city-call", "content": json.dumps({
            "ok": True, "tool": "rail__get-tickets", "data": [candidate],
        }, ensure_ascii=False)},
    ]
    if boundary == "wrong_train":
        fact.route_steps[0].instruction = "乘坐G3099次列车，二等座。"
    elif boundary == "duplicate_result":
        messages.append(dict(messages[-1]))
    elif boundary == "incomplete_history":
        messages[0]["content"] = "按之前说的安排两天。"
        fact.route_steps[0].instruction = "乘坐G2189次列车，二等座。"
    else:
        messages[0]["content"] += " 早上7点48分出发。"
        fact.route_steps[0].instruction = "乘坐G2189次列车，二等座。"
    before = fact.model_dump(mode="json")

    assert not _bind_rail_candidate(fact, messages, "2026-10-26", "二等座", "上海", "杭州")
    assert fact.model_dump(mode="json") == before


def _nested_selected_rail_fact():
    fact = _suzhou_rail_fact()
    fact.summary = "06:38出发，二等座15元/人，往返共30元。"
    fact.fare_cny = None
    fact.source.evidence_id = None
    fact.route_steps = [TransportStep(
        mode="train", from_name=fact.from_name, to_name=fact.to_name,
        time_window="06:38-06:53", duration_min=15, fare_cny=15,
        instruction="乘坐G3091次列车，二等座。",
        source={"kind": "tool", "tool": "rail__get-tickets"},
    )]
    return fact


def _multiple_outbound_rail_messages():
    return _suzhou_rail_fact_messages([
        _suzhou_rail_candidate(),
        _suzhou_rail_candidate(
            start_train_code="G3093", start_time="07:38", arrive_time="07:53",
            prices=[{"seat_name": "二等座", "price": 21, "num": "有"}],
        ),
    ])


def test_verified_nested_rail_selection_binds_parent_with_roundtrip_summary():
    fact = _nested_selected_rail_fact()
    messages = _multiple_outbound_rail_messages()

    assert _bind_rail_candidate(fact, messages, "2026-10-28", "二等座", "上海", "苏州")
    assert fact.fare_cny == 15
    assert fact.source.evidence_id == "suzhou-city-search"
    assert len(fact.route_steps) == 1
    assert fact.route_steps[0].route_name == "G3091"
    assert _rail_fact_evidence_id(
        fact, messages, fact.source.evidence_id, "2026-10-28", "上海", "苏州"
    ) == "suzhou-city-search"


@pytest.mark.parametrize("selection", ["parent_code", "only_candidate"])
def test_parent_rail_selection_can_rebuild_incomplete_stale_nested_step(selection):
    fact = _nested_selected_rail_fact()
    fact.route_steps[0].instruction = "乘坐列车，二等座。"
    fact.route_steps[0].fare_cny = 14
    if selection == "parent_code":
        fact.summary = "G3091次，二等座14元。"
        messages = _multiple_outbound_rail_messages()
    else:
        messages = _suzhou_rail_fact_messages([_suzhou_rail_candidate()])

    assert _bind_rail_candidate(fact, messages, "2026-10-28", "二等座", "上海", "苏州")
    assert fact.fare_cny == 15
    assert fact.route_steps[0].route_name == "G3091"
    assert fact.route_steps[0].fare_cny == 15


def test_parent_price_cannot_override_a_verified_nested_rail_selection():
    fact = _nested_selected_rail_fact()
    fact.summary = "二等座21元/人。"
    original = fact.model_dump(mode="json")

    assert not _bind_rail_candidate(
        fact, _multiple_outbound_rail_messages(), "2026-10-28", "二等座", "上海", "苏州"
    )
    assert fact.model_dump(mode="json") == original


@pytest.mark.parametrize("mismatch", [
    "date", "station", "direction", "seat", "evidence", "source",
    "time", "fare", "duration", "ambiguous", "parent_code", "parent_evidence",
])
def test_nested_rail_selection_cannot_bypass_conflicting_or_unverified_facts(mismatch):
    fact = _nested_selected_rail_fact()
    messages = _multiple_outbound_rail_messages()
    step = fact.route_steps[0]
    if mismatch == "date":
        messages = _suzhou_rail_fact_messages([
            _suzhou_rail_candidate(start_date="2026-10-29"),
            _suzhou_rail_candidate(start_train_code="G3093"),
            _suzhou_rail_candidate(start_train_code="G3095"),
        ])
    elif mismatch == "station":
        step.to_name = "苏州北站"
    elif mismatch == "direction":
        step.from_name, step.to_name = step.to_name, step.from_name
    elif mismatch == "seat":
        step.instruction = "乘坐G3091次列车，一等座。"
    elif mismatch == "evidence":
        step.source.evidence_id = "another-query"
    elif mismatch == "source":
        step.source.kind = "inference"
        step.source.tool = None
    elif mismatch == "time":
        step.time_window = "06:39-06:54"
    elif mismatch == "fare":
        step.fare_cny = 16
    elif mismatch == "duration":
        step.duration_min = 16
    elif mismatch == "ambiguous":
        other = step.model_copy(deep=True)
        other.instruction = "乘坐G3093次列车，二等座。"
        other.time_window = "07:38-07:53"
        other.fare_cny = 21
        fact.route_steps.append(other)
    elif mismatch == "parent_code":
        fact.summary = "G3093次，二等座，往返共30元。"
    elif mismatch == "parent_evidence":
        fact.source.evidence_id = "another-query"

    assert not _bind_rail_candidate(
        fact, messages, "2026-10-28", "二等座", "上海", "苏州"
    )


@pytest.mark.parametrize("misplaced_return", [False, True])
def test_empty_outbound_cannot_bind_a_mixed_reverse_return_candidate(misplaced_return):
    fact = _nested_selected_rail_fact()
    reverse = _suzhou_rail_candidate(
        from_station="苏州南", to_station="上海松江",
    )
    messages = _suzhou_rail_fact_messages([reverse] if misplaced_return else [])
    reverse_messages = _suzhou_rail_fact_messages([reverse])
    reverse_messages[0]["tool_calls"][0]["id"] = "reverse-query"
    reverse_messages[0]["tool_calls"][0]["function"]["arguments"] = json.dumps({
        "fromStation": "苏州", "toStation": "上海", "date": "2026-10-28",
    }, ensure_ascii=False)
    reverse_messages[1]["tool_call_id"] = "reverse-query"
    messages.extend(reverse_messages)
    fact.summary = "G3091次，二等座15元。"
    fact.route_steps[0].source.evidence_id = "reverse-query"
    alternative = fact.route_steps[0].model_copy(deep=True)
    alternative.from_name, alternative.to_name = alternative.to_name, alternative.from_name
    fact.alternatives = [alternative]

    assert not _bind_rail_candidate(
        fact, messages, "2026-10-28", "二等座", "上海", "苏州"
    )


def test_post_process_archives_raw_structured_evidence_and_exposes_safe_card_view(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = ToolSpec(
        external_name="rednote__search_notes", kind="mcp", namespace="rednote",
        real_name="search_notes", description="搜索", parameters={"type": "object"},
        max_result_chars=300,
    )
    raw = {"items": [{"title": f"笔记标题 {i}", "url": f"https://example.test/{i}", "summary": "路线预约" * 8} for i in range(8)]}
    envelope = {"ok": True, "tool": spec.external_name, "data": raw, "meta": {"source_url": "https://example.test/search"}}
    result = post_process(envelope, spec)
    meta = result["meta"]
    assert meta["raw_ref"].startswith("artifact://artifacts/")
    assert meta["ref"].startswith("artifact://artifacts/")
    raw_path = tmp_path / "artifacts" / meta["raw_ref"].removeprefix("artifact://artifacts/")
    assert json.loads(raw_path.read_text(encoding="utf-8")) == raw
    sidecar = raw_path.with_suffix(".meta.json")
    details = json.loads(sidecar.read_text(encoding="utf-8"))
    assert details["source_url"] == "https://example.test/search"
    assert details["parser_version"] == "1"
    assert result["data"]["item_ids"]
    assert result["meta"]["evidence_extraction"]["total_items"] == 8


def _day_transport_route_data():
    return {"mode": "transit", "routes": [{
        "duration_s": 3671, "distance_m": 20901, "fare_cny": 5,
        "segments": [{"buslines": [{"name": "地铁2号线"}]}],
    }]}


@pytest.mark.parametrize("duration, expected", [(30, False), (62, True)])
def test_correct_source_note_cannot_bypass_day_transport_duration(duration, expected):
    item = DayItem(
        title="上海虹桥站→外滩", kind="transport", duration_min=duration,
        time_slot="11:31-12:33" if duration == 62 else "11:31-12:01",
        tips="地铁2号线，票价5元/人/单程。",
        source={
            "kind": "tool", "tool": "data__amap_route", "evidence_id": "route-current",
            "note": "查询返回3671秒、20901米",
        },
    )
    assert _amap_evidence(item, json.dumps(_day_transport_route_data(), ensure_ascii=False)) is expected


@pytest.mark.asyncio
async def test_externalized_results_restore_in_full_and_respect_bounded_registry(monkeypatch, tmp_path):
    from agent.errors import validate_messages
    from agent.integrations.registry import externalize

    monkeypatch.chdir(tmp_path)
    payload = {"hotelInformationList": [{"name": "测试酒店"*15000}]}
    reference = externalize(json.dumps(payload, ensure_ascii=False), "hotels")

    class Registry:
        def get(self, name):
            return name == "hotel"

        async def execute(self, name, args, **_):
            return json.dumps({"ok": True, "data": {"summary": "excerpt"}, "meta": {"ref": reference}})

    messages = []
    executor = EvidenceExecutor(Registry(), messages, limit=1)
    response = await executor("hotel", {})
    assert response["data"] == payload
    assert response["evidence_id"] == messages[1]["tool_call_id"]
    validate_messages([{"role": "system", "content": "测试"}, {"role": "user", "content": "查询"}, *messages])
    assert not (await executor("hotel", {}))["ok"]
    assert len(messages) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("body,available", [("private note body", True), ("", False), ("  ", False)])
async def test_tool_result_trace_records_body_availability_without_content(body, available):
    class Registry:
        def get(self, name):
            return name == "rednote__get_note_content"

        async def execute(self, name, args, **_):
            return json.dumps({"ok": True, "data": {"content": body}, "meta": {"result_chars": 16}})

    class Trace:
        def __init__(self):
            self.events = []

        def event(self, event_name, **fields):
            self.events.append({"event": event_name, **fields})

    trace = Trace()
    executor = EvidenceExecutor(Registry(), [], trace=trace)

    await executor("rednote__get_note_content", {"note_id": "local-test"})

    result_event = next(event for event in trace.events if event["event"] == "tool_result")
    assert result_event["result_chars"] == 16
    assert result_event["body_available"] is available
    assert "private note body" not in json.dumps(result_event)
