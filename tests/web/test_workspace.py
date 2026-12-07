"""Related domain regressions, sharing imports and explicit test helpers."""

import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from pydantic import ValidationError

from agent.web.app import RunRecord, create_app
from agent.web.research import atomic_json, refresh_facts, revision
from agent.web.workspace import RevisionConflict, WorkspaceStore, WorkspaceUpdate


class Registry:
    def __init__(self, day):
        self.day, self.calls = day, []
        self.block = None

    def get(self, name):
        return name == "open_meteo__weather_forecast"

    async def execute(self, name, args, **_):
        self.calls.append((name, args))
        if self.block:
            await self.block.wait()
        return json.dumps({"ok": True, "data": {"daily": {"time": [self.day], "weather_code": [0], "temperature_2m_min": [18], "temperature_2m_max": [26]}}})


@pytest.fixture
def research_app(tmp_path, sample_itinerary, monkeypatch):
    monkeypatch.delenv("AGENT_RUN_DB_PATH", raising=False)
    raw = deepcopy(sample_itinerary)
    day = (datetime.now(UTC)+timedelta(days=2)).date().isoformat()
    raw["request_summary"].update(start_date=day, end_date=day)
    raw["days"] = [raw["days"][0]]
    raw["days"][0]["date"] = day
    raw["days"][0]["weather"] = {"text": "旧天气", "temp_min": 10, "temp_max": 20, "source": {"kind": "inference"}}
    raw["map_places"] = [{"id": "lake", "name": "西湖", "geo": {"lng": 120.15, "lat": 30.25}, "coordinate_system": "GCJ-02", "source": {"kind": "tool"}, "day_indexes": [0]}]
    registry = Registry(day)
    app = create_app(trace_dir=tmp_path, registry_factory=lambda: registry, memory_factory=lambda: None)
    record = RunRecord("research-test", "杭州一日游", "session-test", "local-user", status="submitted", itinerary=raw, itinerary_path=tmp_path / "research-test.itinerary.json", messages_path=tmp_path / "research-test.messages.json")
    atomic_json(record.itinerary_path, raw)
    atomic_json(record.messages_path, [])
    (tmp_path / "research-test.jsonl").write_text('\n'.join(json.dumps(e) for e in [{"event": "run_start", "run_id": record.run_id, "query": record.query, "session_id": record.session_id}, {"event": "run_end", "run_id": record.run_id, "status": "submitted"}]), encoding="utf-8")
    app.state.run_manager.records[record.run_id] = record
    return app, record, registry, tmp_path


@pytest.mark.asyncio
async def test_preview_apply_restore_and_restart_preserve_versions(research_app):
    app, record, registry, root = research_app
    old = deepcopy(record.itinerary)
    body = {"action": "refresh", "categories": ["weather"], "request_id": "a"*32}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        proposal = (await client.post("/api/runs/research-test/research", json=body)).json()
        assert proposal["changes"][0]["category"] == "天气"
        assert record.itinerary == old
        assert json.loads(record.itinerary_path.read_text(encoding="utf-8")) == old
        repeated = await client.post("/api/runs/research-test/research", json=body)
        assert repeated.status_code == 200 and len(registry.calls) == 1
        applied = await client.post("/api/runs/research-test/research", json={"action": "apply", "proposal_id": proposal["proposal_id"], "base_revision": proposal["base_revision"]})
        assert applied.status_code == 200, applied.text
        assert record.itinerary["days"][0]["weather"]["text"] == "晴"
        stale = await client.post("/api/runs/research-test/research", json={"action": "apply", "proposal_id": proposal["proposal_id"]})
        assert stale.status_code == 409
    restored = create_app(trace_dir=root, memory_factory=lambda: None)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restored), base_url="http://test") as client:
        versions = (await client.post("/api/runs/research-test/research", json={"action": "versions"})).json()
        assert len(versions["versions"]) == 1
        response = await client.post("/api/runs/research-test/research", json={"action": "restore", "proposal_id": proposal["proposal_id"], "base_revision": versions["revision"]})
        assert response.status_code == 200, response.text
        assert response.json()["itinerary"] == old
    await app.state.run_manager.shutdown()
    await restored.state.run_manager.shutdown()


@pytest.mark.asyncio
async def test_running_invalid_and_parallel_requests_rejected(research_app):
    app, record, registry, _ = research_app
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        record.status = "running"
        assert (await client.post("/api/runs/research-test/research", json={})).status_code == 409
        record.status = "submitted"
        assert (await client.post("/api/runs/research-test/research", json={"categories": ["secret"]})).status_code == 400
        assert (await client.post("/api/runs/research-test/research", json={"action": "restore", "proposal_id": "../x"})).status_code == 400
        registry.block = asyncio.Event()
        pending = asyncio.create_task(client.post("/api/runs/research-test/research", json={"categories": ["weather"]}))
        for _ in range(50):
            if registry.calls:
                break
            await asyncio.sleep(.01)
        assert (await client.post("/api/runs/research-test/research", json={})).status_code == 409
        registry.block.set()
        assert (await pending).status_code == 200


@pytest.mark.asyncio
async def test_late_lookup_cannot_replace_newer_disk_itinerary(research_app):
    app, record, registry, _ = research_app
    registry.block = asyncio.Event()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        pending = asyncio.create_task(client.post("/api/runs/research-test/research", json={"categories": ["weather"]}))
        for _ in range(50):
            if registry.calls:
                break
            await asyncio.sleep(.01)
        newer = deepcopy(record.itinerary)
        newer["answer"] = "更新版本"
        atomic_json(record.itinerary_path, newer)
        registry.block.set()
        assert (await pending).status_code == 409
        assert json.loads(record.itinerary_path.read_text(encoding="utf-8"))["answer"] == "更新版本"


@pytest.mark.asyncio
async def test_missing_dates_and_provider_failure_keep_old_weather(research_app):
    _, record, _, _ = research_app
    old = deepcopy(record.itinerary)
    old["request_summary"]["start_date"] = None

    async def unavailable(*_):
        return {"ok": False}

    after, notes = await refresh_facts(old, [], unavailable, ["weather", "rail"])
    assert after["days"] == old["days"] and notes
    assert "缺少原铁路" in "".join(notes)
    assert revision(after) != revision(old)


@pytest.mark.asyncio
async def test_changed_rail_marks_prior_selected_leg_unverified(research_app):
    _, record, _, _ = research_app
    raw = deepcopy(record.itinerary)
    raw["transport"][0]["source"] = {"kind": "tool", "tool": "rail__get-tickets"}
    messages = [{"role": "assistant", "tool_calls": [{"id": "rail", "function": {"name": "rail__get-tickets", "arguments": '{"from":"深圳","to":"杭州","date":"2026-10-22"}'}}]}, {"role": "tool", "tool_call_id": "rail", "content": '{"ok":true,"data":"old public timetable"}'}]

    async def changed(*_):
        return {"ok": True, "data": "new public timetable"}

    result, notes = await refresh_facts(raw, messages, changed, ["rail"])
    assert result["rail_revalidation"][0]["changed"]
    assert result["transport"][0]["source"]["kind"] == "knowledge"
    assert notes and raw["transport"][0]["source"]["kind"] == "tool"


def update(revision=0, **document):
    return WorkspaceUpdate(revision=revision, document=document)


def test_workspace_persists_separately_and_refuses_stale_writes(tmp_path):
    store = WorkspaceStore(tmp_path)
    assert store.read("trip-a")["revision"] == 0
    state = store.write("trip-a", update(notes="中文备注", tasks=[{"id": "t", "label": "确认车站", "done": True}],
                                        expenses=[{"id": "e", "label": "午餐", "amount_cents": 1001, "category": "餐饮"}]))
    assert WorkspaceStore(tmp_path).read("trip-a") == state
    assert store.read("trip-b")["document"]["notes"] == ""
    with pytest.raises(RevisionConflict):
        store.write("trip-a", update(notes="stale"))
    assert store.read("trip-a")["document"]["notes"] == "中文备注"


def test_workspace_rows_are_separated_by_run_owner(tmp_path):
    store = WorkspaceStore(tmp_path)
    store.write("trip", update(notes="Alice"), user_id="alice")
    store.write("trip", update(notes="Bob"), user_id="bob")

    assert store.read("trip", user_id="alice")["document"]["notes"] == "Alice"
    assert store.read("trip", user_id="bob")["document"]["notes"] == "Bob"
    assert store.read("trip", user_id="carol")["revision"] == 0


def test_workspace_migrates_legacy_rows_to_private_local_owner(tmp_path):
    path = tmp_path / "trip_workspace.db"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE trip_workspace (run_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, "
            "document TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO trip_workspace VALUES (?, ?, ?, ?)",
            ("old-trip", 1, '{"tasks": [], "notes": "legacy", "expenses": []}', "2026-10-22T00:00:00+00:00"),
        )
    store = WorkspaceStore(tmp_path)

    assert store.read("old-trip")["document"]["notes"] == "legacy"
    assert store.read("old-trip", user_id="alice")["revision"] == 0


@pytest.mark.parametrize("document", [
    {"notes": "a" * 4001}, {"tasks": [{"id": "x", "label": " "}]},
    {"tasks": [{"id": "x", "label": "a"}, {"id": "x", "label": "b"}]},
    {"unknown": "field"},
])
def test_invalid_workspace_document(document):
    with pytest.raises(ValidationError):
        update(**document)


@pytest.mark.parametrize("amount", [0, -1, 1.5, True, 100_000_001])
def test_workspace_requires_bounded_integer_cents(amount):
    with pytest.raises(ValidationError):
        update(expenses=[{"id": "e", "label": "餐费", "amount_cents": amount, "category": "餐饮"}])


def test_workspace_serializes_concurrent_writers(tmp_path):
    store = WorkspaceStore(tmp_path)
    store.read("a")

    def attempt(note):
        try:
            store.write("a", update(notes=note))
            return True
        except RevisionConflict:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(attempt, ["one", "two"])) == 1


@pytest.mark.asyncio
async def test_workspace_api_validates_run_and_retains_conflicting_content(tmp_path):
    app = create_app(trace_dir=tmp_path)
    manager = app.state.run_manager
    record = RunRecord("workspace-trip", "杭州", "session", "local-user", status="submitted")
    manager.records[record.run_id] = record
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        assert (await client.get("/api/runs/missing/workspace")).status_code == 404
        assert (await client.get("/api/runs/workspace-trip/workspace")).json()["revision"] == 0
        response = await client.put("/api/runs/workspace-trip/workspace", json=update(notes="saved").model_dump())
        assert response.status_code == 200
        assert response.json()["revision"] == 1
        stale = await client.put("/api/runs/workspace-trip/workspace", json=update(notes="lost").model_dump())
        assert stale.status_code == 409
        assert (await client.get("/api/runs/workspace-trip/workspace")).json()["document"]["notes"] == "saved"
        assert (await client.put("/api/runs/workspace-trip/workspace", json={"revision": 1, "document": {"notes": "a" * 4001}})).status_code == 400


def test_workspace_supports_companions_and_aa_expense_fields(tmp_path):
    store = WorkspaceStore(tmp_path)
    state = store.write(
        "aa-trip",
        update(
            companions=[" 我 ", "小明", "小明", "小红"],
            expenses=[
                {
                    "id": "e1",
                    "label": "晚饭",
                    "amount_cents": 12000,
                    "category": "餐饮",
                    "paid_by": "小明",
                    "split_among": ["我", " 小明 ", "小明"],
                }
            ],
        ),
    )
    doc = state["document"]
    assert doc["companions"] == ["我", "小明", "小红"]
    assert doc["expenses"][0]["paid_by"] == "小明"
    assert doc["expenses"][0]["split_among"] == ["我", "小明"]

    # Legacy document without companions / AA fields loads with defaults.
    legacy = WorkspaceStore(tmp_path)
    legacy.write(
        "legacy-trip",
        update(expenses=[{"id": "e0", "label": "门票", "amount_cents": 5000, "category": "门票"}]),
    )
    loaded = legacy.read("legacy-trip")["document"]
    assert loaded["companions"] == []
    assert loaded["expenses"][0]["paid_by"] == ""
    assert loaded["expenses"][0]["split_among"] == []

    with pytest.raises(ValidationError):
        update(expenses=[{"id": "e2", "label": "超长", "amount_cents": 100, "category": "其他", "unknown": 1}])


def test_workspace_persists_wishlist_items_and_validates_schema(tmp_path):
    store = WorkspaceStore(tmp_path)
    assert store.read("empty-trip")["document"]["wishlist"] == []

    state = store.write(
        "wishlist-trip",
        update(
            wishlist=[
                {"id": "wl_1", "name": "一兰拉面", "category": "food", "source_persona": "小红书", "note": "夜间排队少"},
                {"id": "wl_2", "name": "浅草寺", "category": "sight"},
            ]
        ),
    )
    loaded = WorkspaceStore(tmp_path).read("wishlist-trip")
    assert loaded == state
    assert [item["name"] for item in loaded["document"]["wishlist"]] == ["一兰拉面", "浅草寺"]
    assert loaded["document"]["wishlist"][0]["category"] == "food"
    assert loaded["document"]["wishlist"][1]["source_persona"] == ""

    with pytest.raises(ValidationError):
        update(wishlist=[{"id": "dup", "name": "A"}, {"id": "dup", "name": "B"}])
    with pytest.raises(ValidationError):
        update(wishlist=[{"id": "wl_bad", "name": "   "}])
    with pytest.raises(ValidationError):
        update(wishlist=[{"id": "wl_cat", "name": "银座", "category": "hotel"}])


