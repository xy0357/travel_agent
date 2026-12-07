"""Offline contracts for optional 点点 discovery and private detail links."""

import asyncio
import json
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent.integrations.diandian import (
    TOOL_NAME,
    DiandianProvider,
    clean_text,
    normalize_result,
    public_detail_result,
    tool_spec,
)
from agent.integrations.evidence import EvidenceExecutor
from agent.integrations.registry import UnifiedRegistry
from agent.integrations.search import SearchSession
from agent.itinerary.evidence import _has_tool_evidence, _tool_context
from agent.itinerary.inspiration import collect_bound_inspiration_refs
from agent.planning.research import _collect_diandian
from agent.prompting.selection import pick_tool_names
from agent.runtime.guard import RunGuard

NOTE = "0123456789abcdef01234561"
URL = f"https://www.xiaohongshu.com/explore/{NOTE}"
SIGNED = URL + "?xsec_token=offline-private-token&xsec_source=pc_search"  # public-scan: synthetic-fixture


def payload(**kwargs):
    return {"answer": "建议游览西湖。", "sources": [{"url": SIGNED, "note_id": NOTE, "title": "杭州特色"}],
            "message_id": "fixture-message", "conversation_id": "fixture-conversation", **kwargs}


@pytest.fixture(autouse=True)
def isolate_status(monkeypatch, tmp_path):
    monkeypatch.setattr("agent.config.settings.diandian_enabled", True)
    monkeypatch.setattr("agent.config.settings.source_status_db_path", str(tmp_path / "status.sqlite3"))
    async def ready(endpoint):
        return True
    monkeypatch.setattr("agent.integrations.diandian.ensure_shared_browser", ready)


@pytest.mark.asyncio
async def test_diandian_default_is_disabled_before_any_browser_call(monkeypatch):
    from agent.config import Settings

    monkeypatch.delenv("DIANDIAN_ENABLED", raising=False)
    enabled = Settings(_env_file=None).diandian_enabled
    assert enabled is False
    monkeypatch.setattr("agent.config.settings.diandian_enabled", enabled)

    async def unexpected_browser(_):
        pytest.fail("Disabled discovery must not start a browser")

    monkeypatch.setattr("agent.integrations.diandian.ensure_shared_browser", unexpected_browser)
    provider = DiandianProvider(("unused",))
    result = await provider.call(tool_spec(), {"question": "杭州"})
    assert result["error"]["code"] == "DIANDIAN_DISABLED"


@pytest.mark.parametrize("wrap", [lambda rows: rows, lambda rows: {"ok": True, "data": rows}])
def test_normalization_separates_signed_links_and_generated_advice(wrap):
    data, private = normalize_result(wrap([payload()]))
    assert data["sources"][0]["source_access"] == "signed"
    assert list(private.values()) == [SIGNED]
    assert "offline-private-token" not in json.dumps(data)
    assert "fixture-message" not in json.dumps(data)
    assert data["independently_verified"] is False


@pytest.mark.parametrize("source", [
    {"url": "https://evil.example/explore/" + NOTE},
    {"url": URL, "note_id": "0" * 24}, {"url": "javascript:alert(1)"},
    {"url": f"https://name@www.xiaohongshu.com/explore/{NOTE}"},  # public-scan: synthetic-fixture
    {"url": URL.replace(".com/", ".com:8080/")}, {"url": URL + "\n"},
])
def test_invalid_sources_do_not_become_candidates(source):
    data, private = normalize_result(payload(sources=[source]))
    assert data["sources"] == [] and private == {}


def test_unsigned_duplicate_and_empty_sources_are_not_body_evidence():
    data, private = normalize_result(payload(sources=[{"url": URL}, {"url": URL}]))
    assert len(data["sources"]) == 1 and data["sources"][0]["source_access"] == "unsigned"
    assert not private
    assert normalize_result(payload(sources=[]))[0]["source_count"] == 0


@pytest.mark.parametrize("raw", [{}, [], [payload(), payload()], payload(answer=""),
                                     payload(message_id=""), payload(sources={"wrong": True})])
def test_bad_or_unidentified_payload_fails_closed(raw):
    with pytest.raises((ValueError, TypeError)):
        normalize_result(raw)


def test_rejects_invalid_browser_profile_before_execution():
    with pytest.raises(ValueError, match="invalid OpenCLI profile"):
        DiandianProvider(("unused",), profile="bad profile; command")


def test_private_fields_removed_in_nested_and_string_wrapped_detail():
    raw = {"data": json.dumps({"url": SIGNED, "xsec_token": "offline-private-token", "content": "正文"}),  # public-scan: synthetic-fixture
           "meta": {"source_url": SIGNED}}
    result = public_detail_result(raw)
    assert "offline-private-token" not in json.dumps(result)
    assert json.loads(result["data"])["content"] == "正文"
    assert "offline-private-token" not in clean_text("链接 " + SIGNED)


def test_guard_shares_budgets_and_reserves_single_attempt():
    guard = RunGuard(rednote_search_calls_max_per_run=1)
    spec = tool_spec()
    assert guard.check_tool_call(spec, {"question": "杭州"})["allow"]
    assert guard.external_call_count == 1
    assert guard.external_calls_by_provider == {"rednote": 1, "rednote_search": 1}
    assert not guard.check_tool_call(spec, {"question": "苏州"})["allow"]
    other = replace(spec, external_name="rednote__search_notes", namespace="rednote", side_effect="read")
    assert not guard.check_tool_call(other, {"keywords": "杭州"})["allow"]
    exhausted = RunGuard(external_calls_max_per_run=0)
    assert not exhausted.check_tool_call(spec, {})["allow"]
    assert not exhausted.diandian_attempted


def test_model_tool_selection_excludes_system_only_ask():
    registry = UnifiedRegistry([DiandianProvider(("unused",))])
    assert TOOL_NAME not in pick_tool_names(registry, {"*"})
    assert TOOL_NAME not in pick_tool_names(registry, {"search"}, extra_always=[TOOL_NAME])
    successful, _ = _tool_context([{"role": "tool", "content": json.dumps({"ok": True, "tool": TOOL_NAME, "data": payload()})}])
    assert TOOL_NAME not in successful
    fact = SimpleNamespace(source=SimpleNamespace(tool=TOOL_NAME, note="建议游览西湖"))
    assert not _has_tool_evidence(fact, successful)
    assert not _has_tool_evidence(fact, {TOOL_NAME: ["建议游览西湖"]})


@pytest.mark.asyncio
async def test_subprocess_uses_argument_array_and_does_not_retry(monkeypatch):
    calls = []

    async def spawn(*args, **kwargs):
        calls.append((args, kwargs))
        out, err = asyncio.StreamReader(), asyncio.StreamReader()
        out.feed_data(json.dumps(payload(query=args[4])).encode())
        out.feed_eof()
        err.feed_eof()

        async def wait():
            return 0

        return SimpleNamespace(stdout=out, stderr=err, returncode=0, wait=wait)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    provider = DiandianProvider(("node", "main.js"))
    question = '杭州 "风景"; $(echo no)\n三日游'
    response = await provider.call(tool_spec(), {"question": question})
    assert response["ok"]
    assert calls[0][0][4] == question
    assert calls[0][0][-2:] == ("--window", "background")
    assert "shell" not in calls[0][1]
    assert calls[0][1]["env"]["HTTPS_PROXY"] == ""
    assert calls[0][1]["env"]["HTTP_PROXY"] == ""
    assert calls[0][1]["env"]["ALL_PROXY"] == ""
    assert calls[0][1]["env"]["http_proxy"] == ""
    assert calls[0][1]["env"]["https_proxy"] == ""
    assert calls[0][1]["env"]["all_proxy"] == ""
    assert calls[0][1]["env"]["NODE_USE_ENV_PROXY"] == "0"
    assert not (await provider.call(tool_spec(), {"question": "另一个问题"}))["ok"]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_profile_is_passed_only_to_this_command(monkeypatch):
    calls = []

    async def spawn(*args, **kwargs):
        calls.append(args)
        out, err = asyncio.StreamReader(), asyncio.StreamReader()
        out.feed_data(json.dumps(payload(query="杭州风景")).encode())
        out.feed_eof()
        err.feed_eof()

        async def wait():
            return 0

        return SimpleNamespace(stdout=out, stderr=err, returncode=0, wait=wait)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    provider = DiandianProvider(("node", "main.js"), profile="aht7k4hx")
    result = await provider.call(tool_spec(), {"question": "杭州风景"})
    assert result["ok"]
    assert calls[0][:7] == ("node", "main.js", "--profile", "aht7k4hx", "xiaohongshu", "ask", "杭州风景")


@pytest.mark.asyncio
async def test_cdp_query_reuses_adapter_without_sending_to_a_stale_bridge_profile(tmp_path, monkeypatch):
    entry = tmp_path / "opencli/dist/src/main.js"
    entry.parent.mkdir(parents=True)
    entry.write_text("", encoding="utf-8")
    adapter = tmp_path / "opencli/clis/xiaohongshu/ask.js"
    adapter.parent.mkdir(parents=True)
    adapter.write_text("", encoding="utf-8")
    monkeypatch.setattr("agent.config.settings.rednote_cdp_endpoint", "http://127.0.0.1:9223")
    calls = []

    async def spawn(*args, **kwargs):
        calls.append(args)
        out, err = asyncio.StreamReader(), asyncio.StreamReader()
        out.feed_data(json.dumps(payload(query=args[4])).encode())
        out.feed_eof()
        err.feed_eof()

        async def wait():
            return 0

        return SimpleNamespace(stdout=out, stderr=err, returncode=0, wait=wait)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    result = await DiandianProvider(("node", str(entry))).call(tool_spec(), {"question": "杭州风景"})
    assert result["ok"]
    assert calls[0][1].endswith("diandian_ask.cjs")
    assert calls[0][2:5] == (str(adapter), "http://127.0.0.1:9223", "杭州风景")
    assert "--profile" not in calls[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("stderr,code", [
    ("Browser Bridge extension not connected", "DIANDIAN_BRIDGE_UNAVAILABLE"),
    ("AUTH_REQUIRED check login", "AUTH_REQUIRED"),
    ("security verification", "REDNOTE_ACCESS_RESTRICTED"),
    ("timeout", "DIANDIAN_TIMEOUT"), ("other secret", "DIANDIAN_COMMAND_FAILED"),
])
async def test_process_failure_classification_does_not_echo_diagnostics(monkeypatch, stderr, code):
    async def spawn(*args, **kwargs):
        out, err = asyncio.StreamReader(), asyncio.StreamReader()
        out.feed_eof()
        err.feed_data(stderr.encode())
        err.feed_eof()

        async def wait():
            return 1

        return SimpleNamespace(stdout=out, stderr=err, returncode=1, wait=wait)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    response = await DiandianProvider(("unused",)).call(tool_spec(), {"question": "杭州"})
    assert response["error"]["code"] == code
    assert "secret" not in json.dumps(response)
    assert response["error"]["retryable"] is False


@pytest.mark.asyncio
async def test_cancellation_reaps_real_child_without_resending():
    provider = DiandianProvider((sys.executable, "-c", "import time; time.sleep(30)"))
    task = asyncio.create_task(provider.call(tool_spec(), {"question": "杭州"}))
    await asyncio.sleep(.1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not (await provider.call(tool_spec(), {"question": "杭州"}))["ok"]


class FixtureDiandian(DiandianProvider):
    def __init__(self, response=None):
        super().__init__(("unused",))
        self.response = response

    async def call(self, spec, args):
        if self.response is not None:
            return self.response
        data, self._private_urls = normalize_result(payload())
        return {"ok": True, "tool": TOOL_NAME, "data": data}


class FixtureDetail:
    def __init__(self):
        self.urls = []

    def specs(self):
        return [replace(tool_spec(), external_name="rednote__get_note_content", namespace="rednote", side_effect="read",
                        parameters={"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]})]

    async def call(self, spec, args):
        self.urls.append(args["url"])
        note_id = args["url"].split("?")[0].rsplit("/", 1)[-1]
        return {"ok": True, "tool": spec.external_name, "data": {"url": args["url"], "note_id": note_id, "content": "游览西湖可慢慢步行欣赏风景。"}}


@pytest.mark.asyncio
async def test_prefetch_reads_private_link_but_records_only_canonical_evidence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    detail = FixtureDetail()
    registry = UnifiedRegistry([FixtureDiandian(), detail])
    messages, notes = [], []
    guard = RunGuard()
    execute = EvidenceExecutor(registry, messages, guard=guard, limit=9)
    cards, asked = await _collect_diandian({"destination": "杭州", "days": 3}, execute, guard.search_session, notes, query="搜索小红书笔记正文")
    assert asked and len(cards) == 1 and detail.urls == [SIGNED]
    assert execute.count == 2
    assert len(guard.search_session.verified_detail_notes) == 1
    assert "offline-private-token" not in json.dumps(messages)
    refs = collect_bound_inspiration_refs(messages)
    assert len(refs) == 1 and refs[0]["url"] == URL
    assert len(collect_bound_inspiration_refs(messages[:2])) == 0


@pytest.mark.asyncio
async def test_discovery_uses_provider_timeout_instead_of_old_53_second_cap(tmp_path, monkeypatch):
    from agent.planning.research import DIANDIAN_RESEARCH_TIMEOUT_S

    monkeypatch.chdir(tmp_path)
    registry = UnifiedRegistry([FixtureDiandian()])
    guard = RunGuard(wall_timeout_s=7200)
    execute = EvidenceExecutor(registry, [], guard=guard, limit=9)
    await _collect_diandian({"destination": "杭州", "days": 1}, execute, guard.search_session, [])
    assert tool_spec().timeout_s == 100
    assert execute.tool_timeouts[TOOL_NAME] == DIANDIAN_RESEARCH_TIMEOUT_S == 90.0
    for file in tmp_path.glob("artifacts/*"):
        assert "offline-private-token" not in file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_time_and_executor_limits_skip_ask(monkeypatch):
    monkeypatch.setattr("agent.config.settings.ollama_finalization_reserve_s", 150.0)
    registry = UnifiedRegistry([FixtureDiandian()])
    guard = RunGuard(wall_timeout_s=160)
    execute = EvidenceExecutor(registry, [], guard=guard)
    assert await _collect_diandian({"destination": "杭州"}, execute, SearchSession(), []) == ([], False)
    assert execute.count == 0
    execute = EvidenceExecutor(registry, [], limit=0)
    assert await _collect_diandian({"destination": "杭州"}, execute, SearchSession(), []) == ([], False)


@pytest.mark.asyncio
async def test_unsigned_sources_never_trigger_body_read():
    data, _ = normalize_result(payload(sources=[{"url": URL}]))
    provider = FixtureDiandian({"ok": True, "tool": TOOL_NAME, "data": data})
    detail = FixtureDetail()
    execute = EvidenceExecutor(UnifiedRegistry([provider, detail]), [])
    notes = []
    assert await _collect_diandian({"destination": "杭州"}, execute, SearchSession(), notes, query="搜索小红书笔记正文") == ([], True)
    assert not detail.urls and any("签名" in note for note in notes)


@pytest.mark.asyncio
async def test_prefetch_failure_falls_back_to_one_ordinary_search():
    from datetime import date

    from agent.planning.generation import enforce_travel_plan_requirements
    from agent.planning.intent import parse_intent
    from agent.planning.models import TaskPlan
    from agent.planning.research import collect_required_facts

    class Search:
        def __init__(self):
            self.calls = 0

        def specs(self):
            return [replace(tool_spec(), external_name="rednote__search_notes", namespace="rednote", side_effect="read",
                            parameters={"type": "object", "properties": {"keywords": {"type": "string"}}})]

        async def call(self, spec, args):
            self.calls += 1
            return {"ok": True, "tool": spec.external_name, "data": []}

    search = Search()
    dd = FixtureDiandian({"ok": False, "tool": TOOL_NAME, "error": {"code": "DIANDIAN_BRIDGE_UNAVAILABLE"}})
    registry = UnifiedRegistry([dd, search])
    query = "杭州三日游，看看风景，请搜索小红书笔记正文"
    plan = enforce_travel_plan_requirements(TaskPlan(goal=query, constraints=parse_intent(query, today=date(2026, 10, 27))), query,
                                          available_capabilities={"search"})
    execute = EvidenceExecutor(registry, [], guard=RunGuard(), limit=9)
    await collect_required_facts(query, plan, execute)
    assert search.calls == 1
    assert execute.count == 2
    assert any("DIANDIAN_BRIDGE_UNAVAILABLE" in note for note in plan.constraints["research_notes"])


@pytest.mark.asyncio
async def test_unsigned_reference_is_recovered_only_by_matching_search_identity(tmp_path, monkeypatch):
    from datetime import date

    from agent.planning.generation import enforce_travel_plan_requirements
    from agent.planning.intent import parse_intent
    from agent.planning.models import TaskPlan
    from agent.planning.research import collect_required_facts

    monkeypatch.chdir(tmp_path)

    other = "0123456789abcdef01234562"
    data, _ = normalize_result(payload(sources=[{"url": URL, "note_id": NOTE, "title": "杭州西湖风景攻略"}]))
    dd = FixtureDiandian({"ok": True, "tool": TOOL_NAME, "data": data})

    class Search:
        def __init__(self):
            self.calls = []

        def specs(self):
            return [replace(tool_spec(), external_name="rednote__search_notes", namespace="rednote", side_effect="read",
                            parameters={"type": "object", "properties": {"keywords": {"type": "string"}, "limit": {"type": "integer"}}})]

        async def call(self, spec, args):
            self.calls.append(args)
            return {"ok": True, "tool": spec.external_name, "data": [
                {"title": "杭州西湖风景攻略", "url": f"https://www.xiaohongshu.com/explore/{other}?xsec_token=offline-other", "note_id": other},  # public-scan: synthetic-fixture
                {"title": "杭州西湖风景攻略", "url": SIGNED, "note_id": NOTE},
            ]}

    search, detail = Search(), FixtureDetail()
    registry = UnifiedRegistry([dd, search, detail])
    query = "杭州三日游，看看风景，请搜索小红书笔记正文"
    slots = parse_intent(query, today=date(2026, 10, 27))
    plan = enforce_travel_plan_requirements(TaskPlan(goal=query, constraints=slots), query, available_capabilities={"search"})
    guard, messages = RunGuard(), []
    execute = EvidenceExecutor(registry, messages, guard=guard, limit=9)
    await collect_required_facts(query, plan, execute)
    assert len(search.calls) == 1 and search.calls[0]["limit"] == 6
    assert search.calls[0]["keywords"].startswith("杭州 ")
    assert detail.urls[0] == SIGNED
    assert guard.search_session.reference_note_ids == {NOTE}
    assert any("身份一致" in note for note in plan.constraints["research_notes"])
    refs = collect_bound_inspiration_refs(messages)
    assert len(refs) == 2 and refs[0]["note_id"] == NOTE
    assert "offline-private-token" not in json.dumps(messages)
    assert "offline-other" not in json.dumps(messages)
    for file in tmp_path.glob("artifacts/*.txt"):
        content = file.read_text(encoding="utf-8")
        assert "offline-private-token" not in content and "offline-other" not in content


@pytest.mark.asyncio
async def test_diandian_assisted_search_never_reads_unsigned_search_card():
    from datetime import date

    from agent.planning.generation import enforce_travel_plan_requirements
    from agent.planning.intent import parse_intent
    from agent.planning.models import TaskPlan
    from agent.planning.research import collect_required_facts

    data, _ = normalize_result(payload(sources=[{"url": URL, "note_id": NOTE, "title": "杭州西湖风景攻略"}]))
    dd = FixtureDiandian({"ok": True, "tool": TOOL_NAME, "data": data})

    class Search:
        def specs(self):
            return [replace(tool_spec(), external_name="rednote__search_notes", namespace="rednote", side_effect="read",
                            parameters={"type": "object", "properties": {"keywords": {"type": "string"}}})]

        async def call(self, spec, args):
            return {"ok": True, "tool": spec.external_name, "data": [{"url": URL, "note_id": NOTE, "title": "杭州西湖风景攻略"}]}

    detail = FixtureDetail()
    registry = UnifiedRegistry([dd, Search(), detail])
    query = "杭州三日游，看看风景，请搜索小红书笔记正文"
    plan = enforce_travel_plan_requirements(TaskPlan(goal=query, constraints=parse_intent(query, today=date(2026, 10, 27))), query,
                                          available_capabilities={"search"})
    guard = RunGuard()
    execute = EvidenceExecutor(registry, [], guard=guard, limit=9)
    await collect_required_facts(query, plan, execute)
    assert not detail.urls and not guard.search_session.detail_notes
    assert any("不尝试读取正文" in note for note in plan.constraints["research_notes"])


@pytest.mark.asyncio
@pytest.mark.parametrize("code,stopped", [("DIANDIAN_TIMEOUT", False), ("REDNOTE_ACCESS_RESTRICTED", True)])
async def test_failure_only_stops_shared_source_on_risk(code, stopped):
    provider = FixtureDiandian({"ok": False, "tool": TOOL_NAME, "error": {"code": code}})
    execute = EvidenceExecutor(UnifiedRegistry([provider]), [])
    session, notes = SearchSession(), []
    assert await _collect_diandian({"destination": "杭州"}, execute, session, notes) == ([], True)
    assert bool(session.stop_reason) is stopped
    assert notes


def test_stale_response_question_is_rejected():
    with pytest.raises(ValueError, match="question mismatch"):
        normalize_result(payload(query="杭州"), expected_question="苏州")


@pytest.mark.asyncio
async def test_shared_web_registry_isolates_concurrent_runs_and_clears_private_urls(monkeypatch):
    active = maximum = 0
    questions = []

    async def spawn(*args, **kwargs):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        questions.append(args[4])
        note = NOTE if "杭州" in args[4] else "0123456789abcdef01234562"
        url = f"https://www.xiaohongshu.com/explore/{note}?xsec_token=private-{note}"  # public-scan: synthetic-fixture
        out, err = asyncio.StreamReader(), asyncio.StreamReader()
        out.feed_data(json.dumps(payload(query=args[4], sources=[{"url": url, "note_id": note}])).encode())
        out.feed_eof()
        err.feed_eof()

        async def wait():
            nonlocal active
            await asyncio.sleep(.01)
            active -= 1
            return 0

        return SimpleNamespace(stdout=out, stderr=err, returncode=0, wait=wait)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    provider, detail = DiandianProvider(("node", "main.js")), FixtureDetail()
    registry = UnifiedRegistry([provider, detail])

    async def run(city):
        guard = RunGuard()
        executor = EvidenceExecutor(registry, [], guard=guard, limit=9)
        await _collect_diandian({"destination": city, "days": 2}, executor, guard.search_session, [], query="搜索小红书笔记正文")
        return executor.messages, len(guard.search_session.verified_detail_notes)

    results = await asyncio.gather(run("杭州"), run("苏州"))
    assert len(questions) == 2 and maximum == 1
    assert all(count == 1 for _, count in results)
    assert not provider._private_urls
    assert all("xsec_token" not in json.dumps(messages) for messages, _ in results)
    await run("杭州")
    assert len(questions) == 3


@pytest.mark.asyncio
async def test_timeout_kills_and_reaps_child(monkeypatch):
    original_timeout = asyncio.timeout
    monkeypatch.setattr(asyncio, "timeout", lambda _: original_timeout(.01))
    state = {"killed": False, "waited": False}

    async def spawn(*args, **kwargs):
        process = SimpleNamespace(stdout=asyncio.StreamReader(), stderr=asyncio.StreamReader(), returncode=None)

        def kill():
            state["killed"] = True
            process.returncode = -1

        async def wait():
            if process.returncode is None:
                await asyncio.sleep(30)
            state["waited"] = True
            return process.returncode

        process.kill, process.wait = kill, wait
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    result = await DiandianProvider(("unused",)).call(tool_spec(), {"question": "杭州"})
    assert result["error"]["code"] == "DIANDIAN_TIMEOUT"
    assert state == {"killed": True, "waited": True}


@pytest.mark.asyncio
async def test_enabled_diandian_prefetch_is_not_limited_to_ollama_or_amap(monkeypatch):
    from agent.planning.models import TaskPlan
    from agent.planning.phase import _plan_phase

    calls = []

    async def research(query, plan, execute):
        calls.append(execute)

    async def generate(query, slots, *args, **kwargs):
        return SimpleNamespace(plan=TaskPlan(goal=query, constraints=slots), usage={}, strategy="rules", fallback_reason=None, latency_ms=0)

    monkeypatch.setattr("agent.planning.research.collect_required_facts", research)
    monkeypatch.setattr("agent.planning.phase.clarification_slots", lambda *_: [])
    trace = SimpleNamespace(event=lambda *_args, **_kwargs: None)
    setup = SimpleNamespace(trace=trace, provider=SimpleNamespace(name="cloud"), model="offline",
                            guard=RunGuard(), messages=[], available_tool_names=[], memory_run=None,
                            continuing_trip_clarification=False)
    result = await _plan_phase(query="杭州三日游", registry=UnifiedRegistry([DiandianProvider(("unused",))]),
                               setup=setup, enable_planning=True, memory=None, user_id="local",
                               generate_plan=generate, _finish=lambda **_: None, _budget_partial=lambda *_: None,
                               _trace_plan_created=lambda *_: None, _fill_plan_slots_from_memory=lambda *_: None,
                               _defer_plan_dates=lambda *_: None)
    assert len(calls) == 1 and calls[0].limit == 9
    assert "search" in result.available_capabilities


@pytest.mark.asyncio
async def test_diandian_concurrent_request_scopes_isolate_private_urls(monkeypatch):
    async def spawn(*args, **kwargs):
        question = args[4]
        note = NOTE if "杭州" in question else "0123456789abcdef01234562"
        url = f"https://www.xiaohongshu.com/explore/{note}?xsec_token=secret-{note}"  # public-scan: synthetic-fixture
        out, err = asyncio.StreamReader(), asyncio.StreamReader()
        out.feed_data(json.dumps(payload(query=question, sources=[{"url": url, "note_id": note}])).encode())
        out.feed_eof()
        err.feed_eof()

        async def wait():
            return 0

        return SimpleNamespace(stdout=out, stderr=err, returncode=0, wait=wait)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    provider = DiandianProvider(("node", "main.js"))
    first_done = asyncio.Event()
    second_done = asyncio.Event()

    async def worker(city: str, own_done: asyncio.Event, peer_done: asyncio.Event):
        with provider.request_scope():
            res = await provider.call(tool_spec(), {"question": f"{city}攻略"})
            own_done.set()
            await peer_done.wait()
            card = res["data"]["sources"][0]
            return provider.detail_url(card)

    url_hz, url_sz = await asyncio.gather(
        worker("杭州", first_done, second_done),
        worker("苏州", second_done, first_done),
    )
    assert url_hz == f"https://www.xiaohongshu.com/explore/{NOTE}?xsec_token=secret-{NOTE}"  # public-scan: synthetic-fixture
    assert url_sz == "https://www.xiaohongshu.com/explore/0123456789abcdef01234562?xsec_token=secret-0123456789abcdef01234562"  # public-scan: synthetic-fixture
    assert provider._fallback.urls == {}
