"""Offline contracts for requerying exactly one saved local transfer."""

import asyncio
import json
from copy import deepcopy
from datetime import UTC, datetime

import httpx
import pytest

from agent.itinerary.schedule import required_transport
from agent.schemas import Itinerary
from agent.web.app import create_app
from agent.web.research import atomic_json, revision
from agent.web.runs import RunRecord


class RouteRegistry:
    def __init__(self):
        self.calls = []
        self.started, self.release = asyncio.Event(), asyncio.Event()
        self.release.set()
        self.result = None
        self.fail = False
        self.envelope_updates = {}

    def get(self, name):
        return name == "data__amap_route"

    async def execute(self, name, args, **kwargs):
        self.calls.append((name, deepcopy(args)))
        self.started.set()
        await self.release.wait()
        data = deepcopy(self.result) if self.result is not None else {
            "mode": args["mode"],
            "routes": [{"duration_s": "900", "distance_m": "1500", "fare_cny": "2",
                        "walking_distance_m": "260", "geometry": args["origin"] + ";" + args["destination"],
                        "segments": [{"buslines": [{"name": "游1路", "departure_stop": "拙政园站", "arrival_stop": "博物馆站"}]}]}],
        }
        return json.dumps({"ok": not self.fail, "tool": name, "data": data,
                           "meta": {"fetched_at": datetime.now(UTC).isoformat()}, **self.envelope_updates}, ensure_ascii=False)


@pytest.fixture
def route_app(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_RUN_DB_PATH", raising=False)
    raw = {
        "answer": "已保存的两日安排与交通说明。",
        "request_summary": {"origin": None, "destination": "苏州", "start_date": "2026-11-16", "end_date": "2026-11-17", "travelers": 1},
        "days": [
            {"date": "2026-11-16", "weather": {"text": "晴", "source": {"kind": "knowledge"}}, "items": [
                {"title": "拙政园", "time_slot": "09:00-10:00", "place_ids": ["garden"], "source": {"kind": "inference"}},
                {"title": "苏州博物馆", "time_slot": "11:00-12:00", "place_ids": ["museum"], "source": {"kind": "inference"}},
                {"title": "平江路", "time_slot": "14:00-15:00", "place_ids": ["street"], "source": {"kind": "inference"}},
            ]},
            {"date": "2026-11-17", "weather": None, "items": []},
        ],
        "map_places": [
            {"id": "garden", "name": "拙政园", "geo": {"lng": 120.629, "lat": 31.325}, "coordinate_system": "GCJ-02", "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-garden"}},
            {"id": "museum", "name": "苏州博物馆", "geo": {"lng": 120.625, "lat": 31.323}, "coordinate_system": "GCJ-02", "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-museum"}},
            {"id": "street", "name": "平江路", "geo": {"lng": 120.631, "lat": 31.316}, "coordinate_system": "GCJ-02", "day_indexes": [0], "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-street"}},
        ],
        "transport": [
            {"leg_id": "old-target", "status": "self_arranged", "mode": "transit", "from_name": "拙政园", "to_name": "苏州博物馆", "day_index": 0,
             "departure_window": "10:00-10:50", "arrival_deadline": "10:50", "route_steps": [], "alternatives": [], "source": {"kind": "inference"}},
            {"leg_id": "other-leg", "status": "pending", "mode": "transit", "from_name": "苏州博物馆", "to_name": "平江路", "day_index": 0,
             "departure_window": "12:00-14:00", "summary": "另一路段不修改", "source": {"kind": "inference"}},
        ],
        "transport_coverage": [],
        "budget_estimate": {"total_cny": 200, "breakdown": []},
        "unconfirmed": ["旧提醒保持"], "advisories": [{"code": "other", "message": "其他提醒保持"}],
    }
    raw["transport_coverage"] = [row.model_dump(mode="json") for row in required_transport(Itinerary.model_validate(raw))]
    raw["transport_coverage"][0].update(status="self_arranged", departure_window="10:00-10:50", arrival_deadline="10:50")
    registry = RouteRegistry()
    app = create_app(trace_dir=tmp_path, registry_factory=lambda: registry, memory_factory=lambda: None)
    record = RunRecord("route-test", "苏州两日游", "route-session", "local-user", status="submitted", itinerary=raw,
                       answer=raw["answer"], itinerary_path=tmp_path / "route-test.itinerary.json", messages_path=tmp_path / "route-test.messages.json")
    atomic_json(record.itinerary_path, raw)
    atomic_json(record.messages_path, [{"role": "user", "content": "保留原日程，只查选中的接驳"}])
    app.state.run_manager.records[record.run_id] = record
    body = {"action": "route", "leg_id": raw["transport_coverage"][0]["id"], "day_index": 0,
            "date": "2026-11-16", "mode": "transit", "base_revision": revision(raw), "request_id": "a" * 32}
    return app, record, registry, body


def saved_bytes(record):
    return record.itinerary_path.read_bytes(), record.messages_path.read_bytes()


def refresh_fixture(record, body):
    atomic_json(record.itinerary_path, record.itinerary)
    body["base_revision"] = revision(record.itinerary)


async def post_route(app, body):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/api/runs/route-test/research", json=body)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["transit", "walking", "driving"])
async def test_query_updates_only_selected_transfer_and_exact_evidence(route_app, mode):
    app, record, registry, body = route_app
    body["mode"] = mode
    before = deepcopy(record.itinerary)
    messages_before = json.loads(record.messages_path.read_text(encoding="utf-8"))
    response = await post_route(app, body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["applied"] is True and result["run_id"] == "route-test"
    assert result["revision"] == revision(record.itinerary)
    assert "交通已核验 1/2 段" in record.itinerary["answer"]
    assert record.answer == record.itinerary["answer"]
    target = record.itinerary["transport"][0]
    assert target["mode"] == mode and target["status"] == "verified"
    assert target["duration_min"] == 15 and target["distance_km"] == 1.5 and target["fare_cny"] == 2
    assert (target["from_place_id"], target["to_place_id"]) == ("garden", "museum")
    assert target["departure_window"] == "10:00-10:50" and target["arrival_deadline"] == "10:50"
    assert target["source"]["tool"] == "data__amap_route" and target["source"]["evidence_id"]
    assert target["route_geometry"] == "120.629,31.325;120.625,31.323"
    assert target["route_steps"] and all(step["mode"] == mode for step in target["route_steps"])
    coverage = record.itinerary["transport_coverage"][0]
    assert coverage["id"] == body["leg_id"] and coverage["status"] == "verified"
    assert coverage["evidence_id"] == target["source"]["evidence_id"] and coverage["mode"] == mode
    before["transport"][0] = target
    before["transport_coverage"][0] = coverage
    before["answer"] = record.itinerary["answer"]
    assert record.itinerary == before
    assert json.loads(record.itinerary_path.read_text(encoding="utf-8")) == before
    messages = json.loads(record.messages_path.read_text(encoding="utf-8"))
    assert messages[:len(messages_before)] == messages_before
    assert len(messages) == len(messages_before) + 2
    assert messages[-1]["tool_call_id"] == target["source"]["evidence_id"]
    assert registry.calls == [("data__amap_route", {"origin": "120.629,31.325", "destination": "120.625,31.323", "city": "苏州", "mode": mode})]
    repeated = await post_route(app, body)
    assert repeated.status_code == 200, repeated.text
    assert repeated.json()["revision"] == result["revision"] and len(registry.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("updates,status,code", [
    ({"request_id": "../invalid"}, 400, "BAD_REQUEST_ID"),
    ({"base_revision": None}, 409, "VERSION_REQUIRED"),
    ({"base_revision": "older"}, 409, "VERSION_CHANGED"),
    ({"mode": "rail"}, 400, "BAD_ROUTE_MODE"),
    ({"mode": []}, 400, "BAD_ROUTE_MODE"),
    ({"day_index": True}, 400, "BAD_ROUTE_TARGET"),
    ({"day_index": -1}, 400, "BAD_ROUTE_TARGET"),
    ({"day_index": 2}, 400, "BAD_ROUTE_TARGET"),
    ({"date": "2026-11-17"}, 400, "BAD_ROUTE_TARGET"),
    ({"date": "20261116"}, 400, "BAD_ROUTE_TARGET"),
    ({"leg_id": "unknown-leg"}, 422, "ROUTE_TARGET_UNAVAILABLE"),
    ({"leg_id": []}, 400, "BAD_ROUTE_TARGET"),
])
async def test_invalid_request_never_queries_or_changes_saved_data(route_app, updates, status, code):
    app, record, registry, body = route_app
    before = deepcopy(record.itinerary)
    files = saved_bytes(record)
    response = await post_route(app, {**body, **updates})
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code
    assert not registry.calls and record.itinerary == before and saved_bytes(record) == files


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["outdated_edge", "duplicate_coverage", "ambiguous_transport", "missing_coordinates", "coordinate_bool", "coordinate_string", "inference_place", "other_day_place", "ambiguous_place", "unknown_datum", "missing_datum"])
async def test_target_must_be_current_unique_local_edge_with_verified_endpoints(route_app, case):
    app, record, registry, body = route_app
    raw = record.itinerary
    if case == "outdated_edge":
        raw["days"][0]["items"] = [raw["days"][0]["items"][0], raw["days"][0]["items"][2]]
    elif case == "duplicate_coverage":
        raw["transport_coverage"].append(deepcopy(raw["transport_coverage"][0]))
    elif case == "ambiguous_transport":
        raw["transport"].append(deepcopy(raw["transport"][0]))
    elif case == "missing_coordinates":
        raw["map_places"][0].pop("geo")
    elif case in {"coordinate_bool", "coordinate_string"}:
        raw["map_places"][0]["geo"]["lng"] = True if case == "coordinate_bool" else "120.629"
    elif case == "inference_place":
        raw["map_places"][0]["source"] = {"kind": "inference"}
    elif case == "other_day_place":
        raw["map_places"][0]["day_indexes"] = [1]
    elif case == "ambiguous_place":
        raw["map_places"].append({**deepcopy(raw["map_places"][0]), "id": "duplicate-garden"})
    elif case == "unknown_datum":
        raw["map_places"][0]["coordinate_system"] = "unknown"
    elif case == "missing_datum":
        raw["map_places"][0].pop("coordinate_system")
    refresh_fixture(record, body)
    files, before = saved_bytes(record), deepcopy(raw)
    response = await post_route(app, body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == ("ROUTE_TARGET_UNAVAILABLE" if case in {"outdated_edge", "duplicate_coverage", "ambiguous_transport"} else "ROUTE_ENDPOINT_UNAVAILABLE")
    assert not registry.calls and record.itinerary == before and saved_bytes(record) == files


@pytest.mark.asyncio
async def test_intercity_and_foreign_owner_are_rejected_before_provider(route_app):
    app, record, registry, body = route_app
    record.itinerary["transport_coverage"][0]["kind"] = "intercity"
    refresh_fixture(record, body)
    response = await post_route(app, body)
    assert response.status_code == 422 and response.json()["error"]["code"] == "ROUTE_INTERCITY_UNSUPPORTED"
    record.user_id = "other-user"
    response = await post_route(app, body)
    assert response.status_code == 404 and response.json()["error"]["code"] == "RUN_NOT_FOUND"
    assert not registry.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["mode", "geometry", "numeric_bool", "numeric_zero", "numeric_nan", "numeric_negative", "fare", "missing_numeric", "not_strict_success", "no_routes", "returned_origin"])
async def test_unproved_or_wrong_scope_result_keeps_original_and_allows_retry(route_app, case):
    app, record, registry, body = route_app
    route = {"duration_s": "900", "distance_m": "1500", "geometry": "120.629,31.325;120.625,31.323"}
    data = {"mode": "transit", "routes": [route]}
    if case == "mode":
        data["mode"] = "walking"
    elif case == "geometry":
        route["geometry"] = "121.4,31.2;121.5,31.3"
    elif case == "numeric_bool":
        route["duration_s"] = True
    elif case == "numeric_zero":
        route["duration_s"] = 0
    elif case == "numeric_nan":
        route["distance_m"] = "nan"
    elif case == "numeric_negative":
        route["distance_m"] = -1
    elif case == "fare":
        route["fare_cny"] = "infinity"
    elif case == "missing_numeric":
        route.pop("duration_s")
    elif case == "not_strict_success":
        registry.fail = True
    elif case == "no_routes":
        data["routes"] = []
    elif case == "returned_origin":
        data["origin"] = "121.4,31.2"
    registry.result = data
    files, before = saved_bytes(record), deepcopy(record.itinerary)
    response = await post_route(app, body)
    assert response.status_code == 502, response.text
    assert response.json()["error"]["code"] in {"ROUTE_UNAVAILABLE", "ROUTE_EVIDENCE_INVALID"}
    assert saved_bytes(record) == files and record.itinerary == before
    assert not (app.state.run_manager.trace_dir / "revisions" / record.run_id / (body["request_id"] + ".json")).exists()
    registry.fail, registry.result = False, None
    retried = await post_route(app, body)
    assert retried.status_code == 200, retried.text
    assert len(registry.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["revision", "memory_revision", "owner", "record", "status", "cancel_requested"])
async def test_late_change_cannot_be_overwritten(route_app, change):
    app, record, registry, body = route_app
    registry.release.clear()
    files = saved_bytes(record)
    task = asyncio.create_task(post_route(app, body))
    await registry.started.wait()
    if change == "revision":
        updated = deepcopy(record.itinerary)
        updated["answer"] = "较新的行程"
        atomic_json(record.itinerary_path, updated)
    elif change == "memory_revision":
        record.itinerary = {**record.itinerary, "answer": "未落盘的新版本"}
    elif change == "owner":
        record.user_id = "new-owner"
    elif change == "record":
        app.state.run_manager.records[record.run_id] = deepcopy(record)
    elif change == "status":
        record.status = "cancelled"
    elif change == "cancel_requested":
        record.cancel_requested = True
    registry.release.set()
    response = await task
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "VERSION_CHANGED"
    assert record.messages_path.read_bytes() == files[1]
    assert json.loads(record.itinerary_path.read_text(encoding="utf-8"))["answer"] == ("较新的行程" if change == "revision" else "已保存的两日安排与交通说明。")


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["strict_success", "string_geometry", "malformed_meta", "duplicate_numeric_candidates"])
async def test_current_result_must_remain_strict_and_unambiguous(route_app, case):
    app, record, registry, body = route_app
    if case == "strict_success":
        registry.envelope_updates["ok"] = 1
    elif case == "malformed_meta":
        registry.envelope_updates["meta"] = []
    else:
        route = {"duration_s": "900", "distance_m": "1500", "geometry": "120.629,31.325;120.625,31.323"}
        if case == "string_geometry":
            route["geometry"] = "121.4,31.2;121.5,31.3"
            registry.result = json.dumps({"mode": "transit", "routes": [route]})
        else:
            registry.result = {"mode": "transit", "routes": [route, deepcopy(route)]}
    files = saved_bytes(record)
    response = await post_route(app, body)
    assert response.status_code == 502, response.text
    assert saved_bytes(record) == files


@pytest.mark.asyncio
async def test_same_directed_edge_repeated_in_day_is_not_an_unambiguous_target(route_app):
    app, record, registry, body = route_app
    raw = record.itinerary
    raw["days"][0]["items"] += [deepcopy(raw["days"][0]["items"][0]), deepcopy(raw["days"][0]["items"][1])]
    refresh_fixture(record, body)
    files = saved_bytes(record)
    response = await post_route(app, body)
    assert response.status_code == 422 and response.json()["error"]["code"] == "ROUTE_TARGET_UNAVAILABLE"
    assert not registry.calls and saved_bytes(record) == files


@pytest.mark.asyncio
async def test_existing_walking_coverage_changes_only_selected_segment(route_app):
    app, record, _registry, body = route_app
    segments = [
        {"id": "target-walk", "day_index": 0, "scope": "transfer", "from_name": "拙政园", "to_name": "苏州博物馆", "status": "pending", "reason": "当前路线未核验"},
        {"id": "other-walk", "day_index": 0, "scope": "transfer", "from_name": "苏州博物馆", "to_name": "平江路", "status": "pending", "reason": "其他路段待查"},
    ]
    record.itinerary["walking_coverage"] = [{"day_index": 0, "date": body["date"], "limit_m": 2000, "known_distance_m": 0,
        "status": "pending", "segments": segments, "missing_segment_ids": ["target-walk", "other-walk"]}]
    refresh_fixture(record, body)
    other = deepcopy(segments[1])
    response = await post_route(app, body)
    assert response.status_code == 200, response.text
    walking = record.itinerary["walking_coverage"][0]
    assert walking["known_distance_m"] == 260 and walking["status"] == "pending"
    assert walking["segments"][0]["status"] == "verified"
    assert walking["segments"][1] == other and walking["missing_segment_ids"] == ["other-walk"]


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["arrival", "departure"])
async def test_station_transfers_can_be_queried_without_changing_saved_train(route_app, direction):
    app, record, registry, body = route_app
    raw = record.itinerary
    raw["request_summary"]["origin"] = "上海"
    raw["map_places"].append({"id": "station", "name": "苏州站", "geo": {"lng": 120.605, "lat": 31.323},
                             "coordinate_system": "GCJ-02", "day_indexes": [0],
                             "source": {"kind": "tool", "tool": "data__amap_geocode", "evidence_id": "geo-station"}})
    train = {"mode": "rail", "from_name": "上海站" if direction == "arrival" else "苏州站",
             "to_name": "苏州站" if direction == "arrival" else "上海站", "day_index": 0,
             "departure_window": "07:30-08:00" if direction == "arrival" else "16:00-16:30",
             "duration_min": 30, "summary": "G123 二等座", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "saved-train"}}
    raw["transport"].append(train)
    raw["days"] = raw["days"][:1]
    raw["request_summary"]["end_date"] = body["date"]
    raw["transport_coverage"] = [row.model_dump(mode="json") for row in required_transport(Itinerary.model_validate(raw))]
    target = next(row for row in raw["transport_coverage"] if row["kind"] == direction)
    target.update(departure_window="15:40-15:50" if direction == "departure" else "08:00-09:00",
                  arrival_deadline="15:50" if direction == "departure" else None)
    body["leg_id"] = target["id"]
    refresh_fixture(record, body)
    registry.result = {"mode": "transit", "routes": [{"duration_s": "1800", "distance_m": "4000",
        "geometry": "120.631,31.316;120.605,31.323" if direction == "departure" else "120.605,31.323;120.629,31.325"}]}
    response = await post_route(app, body)
    assert response.status_code == 200, response.text
    assert record.itinerary["transport"][-2] == train
    new_leg = record.itinerary["transport"][-1]
    assert new_leg["leg_id"] == target["id"] and new_leg["departure_window"] == target["departure_window"]
    assert new_leg["arrival_deadline"] == target["arrival_deadline"]
    if direction == "departure":
        assert any(conflict["code"] == "route_deadline_conflict" for conflict in response.json()["conflicts"])


@pytest.mark.asyncio
async def test_service_update_failure_preserves_memory_files_and_request_retry(route_app):
    from agent.web.route_query import query_route

    app, record, _registry, body = route_app
    before, files = deepcopy(record.itinerary), saved_bytes(record)

    class FailingService:
        def update_terminal_result(self, run_id, updates):
            raise OSError("simulated service failure")

    manager = app.state.run_manager
    manager.run_service = FailingService()
    with pytest.raises(Exception) as caught:
        await query_route(manager, record, body)
    assert getattr(caught.value, "code", None) == "RESEARCH_PERSIST_FAILED"
    assert record.itinerary == before and saved_bytes(record) == files
    manager.run_service = None
    response = await post_route(app, body)
    assert response.status_code == 200, response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [None, "owner", "status", "itinerary", "save_failure"])
async def test_durable_run_updates_are_atomic_and_recheck_current_row(route_app, tmp_path, monkeypatch, change):
    from agent.runtime.service import RunService
    from agent.storage.db import RunDatabase
    from agent.web import route_query

    app, record, registry, body = route_app
    service = RunService(RunDatabase(tmp_path / "route.sqlite"))
    result = {"answer": record.answer, "itinerary": deepcopy(record.itinerary), "issues": [], "outcome_status": "submitted"}
    with service.db.transaction(write=True) as conn:
        conn.execute("INSERT INTO run_sessions VALUES (?, 'local', ?, 0)", (record.session_id, record.user_id))
        conn.execute("INSERT INTO runs(run_id,session_id,tenant_id,user_id,query,model_profile,status,max_attempts,created_at,updated_at,result_json) "
                     "VALUES (?,?,'local',?,?,'test','finished',1,0,0,?)",
                     (record.run_id, record.session_id, record.user_id, record.query, json.dumps(result, ensure_ascii=False)))
    app.state.run_manager.run_service = service
    files = saved_bytes(record)
    if change == "save_failure":
        original = route_query.atomic_json

        def fail_revision(path, value):
            if path.parent.name == record.run_id:
                raise OSError("simulated revision storage failure")
            return original(path, value)

        monkeypatch.setattr(route_query, "atomic_json", fail_revision)
    registry.release.clear()
    task = asyncio.create_task(post_route(app, body))
    await registry.started.wait()
    if change in {"owner", "status", "itinerary"}:
        with service.db.transaction(write=True) as conn:
            if change == "owner":
                conn.execute("UPDATE runs SET user_id='someone-else' WHERE run_id=?", (record.run_id,))
            elif change == "status":
                conn.execute("UPDATE runs SET status='cancelled' WHERE run_id=?", (record.run_id,))
            else:
                result["itinerary"]["answer"] = "来自持久存储的新版本"
                conn.execute("UPDATE runs SET result_json=? WHERE run_id=?", (json.dumps(result, ensure_ascii=False), record.run_id))
    registry.release.set()
    response = await task
    if change is None:
        assert response.status_code == 200, response.text
        assert service.get(record.run_id)["result"]["itinerary"] == record.itinerary
        assert record.itinerary["transport"][0]["status"] == "verified"
    else:
        assert response.status_code == (503 if change == "save_failure" else 409), response.text
        assert saved_bytes(record) == files
        assert service.get(record.run_id)["result"]["itinerary"] == result["itinerary"]


@pytest.mark.asyncio
async def test_concurrent_duplicates_share_one_query_and_both_ids_are_idempotent(route_app):
    app, _record, registry, body = route_app
    registry.release.clear()
    first = asyncio.create_task(post_route(app, body))
    await registry.started.wait()
    other_body = {**body, "request_id": "b" * 32}
    second = asyncio.create_task(post_route(app, other_body))
    await asyncio.sleep(0.01)
    registry.release.set()
    responses = await asyncio.gather(first, second)
    assert [response.status_code for response in responses] == [200, 200]
    assert responses[0].json()["revision"] == responses[1].json()["revision"]
    for duplicate in (body, other_body):
        response = await post_route(app, duplicate)
        assert response.status_code == 200, response.text
    assert len(registry.calls) == 1


@pytest.mark.asyncio
async def test_other_research_work_returns_busy_and_request_reuse_cannot_change_target(route_app):
    app, record, registry, body = route_app
    lock = asyncio.Lock()
    app.state.run_manager.research_locks = {record.run_id: lock}
    async with lock:
        response = await post_route(app, body)
    assert response.status_code == 409 and response.json()["error"]["code"] == "RESEARCH_RUNNING"
    assert not registry.calls
    response = await post_route(app, body)
    assert response.status_code == 200, response.text
    changed = await post_route(app, {**body, "mode": "walking"})
    assert changed.status_code == 409 and len(registry.calls) == 1


@pytest.mark.asyncio
async def test_cancelled_query_keeps_original_and_same_request_can_retry(route_app):
    app, record, registry, body = route_app
    files = saved_bytes(record)
    registry.release.clear()
    task = asyncio.create_task(post_route(app, body))
    await registry.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert saved_bytes(record) == files
    registry.release.set()
    response = await post_route(app, body)
    assert response.status_code == 200, response.text
    assert len(registry.calls) == 2


@pytest.mark.asyncio
async def test_disconnected_request_does_not_apply_result(route_app):
    from starlette.requests import Request

    from agent.web import route_query

    app, record, registry, body = route_app
    files = saved_bytes(record)
    disconnected = False

    async def receive():
        return {"type": "http.disconnect"} if disconnected else {"type": "http.request", "body": b""}

    request = Request({"type": "http", "method": "POST", "path": "/", "headers": [], "app": app}, receive)
    registry.release.clear()
    task = asyncio.create_task(route_query.query_route(app.state.run_manager, record, body, request=request))
    await registry.started.wait()
    disconnected = True
    registry.release.set()
    with pytest.raises(Exception) as caught:
        await task
    assert getattr(caught.value, "code", None) == "RESEARCH_CANCELLED"
    assert saved_bytes(record) == files


@pytest.mark.asyncio
async def test_storage_failure_rolls_back_and_retry_can_apply(route_app, monkeypatch):
    from agent.web import route_query

    app, record, registry, body = route_app
    before, files = deepcopy(record.itinerary), saved_bytes(record)
    original = route_query.atomic_json
    failed = False

    def fail_messages_once(path, value):
        nonlocal failed
        if path == record.messages_path and not failed:
            failed = True
            raise OSError("simulated disk error")
        return original(path, value)

    monkeypatch.setattr(route_query, "atomic_json", fail_messages_once)
    response = await post_route(app, body)
    assert response.status_code == 503 and response.json()["error"]["code"] == "RESEARCH_PERSIST_FAILED"
    assert record.itinerary == before and saved_bytes(record) == files
    assert record.answer == before["answer"]
    response = await post_route(app, body)
    assert response.status_code == 200, response.text
    assert len(registry.calls) == 2


@pytest.mark.asyncio
async def test_query_success_retains_schedule_conflict_and_does_not_move_train(route_app):
    app, record, _registry, body = route_app
    record.itinerary["transport"].append({"mode": "rail", "from_name": "苏州站", "to_name": "上海站", "day_index": 0,
        "departure_window": "16:00-16:30", "duration_min": 30, "summary": "G123 二等座", "source": {"kind": "tool", "tool": "rail__get-tickets", "evidence_id": "saved-train"}})
    record.itinerary["days"][0]["items"][1]["time_slot"] = "10:10-11:10"
    refresh_fixture(record, body)
    train, days = deepcopy(record.itinerary["transport"][-1]), deepcopy(record.itinerary["days"])
    response = await post_route(app, body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["applied"] is True and any(conflict["code"] == "gap_insufficient" for conflict in result["conflicts"])
    assert record.itinerary["days"] == days and record.itinerary["transport"][-1] == train
    assert record.itinerary["transport"][0]["arrival_deadline"] == "10:50"
    assert any(advisory.get("code") == "gap_insufficient" for advisory in record.itinerary["advisories"])


@pytest.mark.asyncio
async def test_verified_target_removes_only_its_stale_pending_warning(route_app):
    app, record, _registry, body = route_app
    raw = record.itinerary
    raw["unconfirmed"].append("拙政园→苏州博物馆：公共交通路线未能核验。")
    raw["unconfirmed"].append("苏州博物馆→平江路：公共交通路线未能核验。")
    raw["advisories"].append({"code": "route_duration_unverified", "leg_id": "old-target", "day_index": 0,
                               "from_place_id": "garden", "to_place_id": "museum", "message": "本段耗时未核验"})
    raw["unconfirmed"].append("第1天本段接驳可用时间窗口与可行性待确认。")
    raw["advisories"].append({"code": "local_transfer_manual_arrangement", "managed_by": "manual_transfer_fallback",
                               "leg_id": body["leg_id"], "day_index": 0, "date": body["date"],
                               "from_name": "拙政园", "to_name": "苏州博物馆", "message": "第1天本段接驳可用时间窗口与可行性待确认。"})
    refresh_fixture(record, body)
    response = await post_route(app, body)
    assert response.status_code == 200, response.text
    assert record.itinerary["unconfirmed"] == ["旧提醒保持", "苏州博物馆→平江路：公共交通路线未能核验。"]
    assert record.itinerary["advisories"] == [{"code": "other", "message": "其他提醒保持"}]


@pytest.mark.asyncio
async def test_forged_stale_coverage_id_is_not_accepted_for_an_existing_pair(route_app):
    app, record, registry, body = route_app
    body["leg_id"] = record.itinerary["transport_coverage"][0]["id"] = "leg_forged_stale_id"
    refresh_fixture(record, body)
    files = saved_bytes(record)
    response = await post_route(app, body)
    assert response.status_code == 422 and response.json()["error"]["code"] == "ROUTE_TARGET_UNAVAILABLE"
    assert not registry.calls and saved_bytes(record) == files


@pytest.mark.asyncio
async def test_saved_coverage_id_can_be_requeried_after_a_verified_mode_change(route_app):
    app, record, registry, body = route_app
    body["mode"] = "walking"
    response = await post_route(app, body)
    assert response.status_code == 200, response.text
    body.update(mode="transit", base_revision=response.json()["revision"], request_id="c" * 32)
    response = await post_route(app, body)
    assert response.status_code == 200, response.text
    assert record.itinerary["transport_coverage"][0]["id"] == body["leg_id"]
    assert record.itinerary["transport_coverage"][0]["mode"] == "transit"
    assert len(registry.calls) == 2


@pytest.mark.asyncio
async def test_response_does_not_include_unrelated_preexisting_schedule_conflict(route_app):
    app, record, _registry, body = route_app
    raw = record.itinerary
    raw["transport"][1].update(status="verified", duration_min=90, distance_km=2,
                                source={"kind": "tool", "tool": "data__amap_route", "evidence_id": "other-evidence"})
    raw["days"][0]["items"][2]["time_slot"] = "12:10-13:10"
    raw["advisories"].append({"code": "gap_insufficient", "leg_id": "other-leg", "message": "其他路段已有排期冲突"})
    refresh_fixture(record, body)
    unrelated = deepcopy(raw["advisories"])
    response = await post_route(app, body)
    assert response.status_code == 200, response.text
    assert response.json()["conflicts"] == [] and response.json()["notes"] == []
    assert record.itinerary["advisories"] == unrelated


@pytest.mark.parametrize("mode", ["walking", "driving"])
def test_current_call_mode_must_prove_the_selected_result(route_app, mode):
    from agent.web.route_query import _route_leg, _target

    _, record, _, body = route_app
    target = {field: body[field] for field in ("leg_id", "day_index", "date", "mode")}
    itinerary, requirement, first, second, index = _target(record.itinerary, target)
    answer = {"ok": True, "tool": "data__amap_route", "evidence_id": "current-call", "data": {"mode": "transit", "routes": [
        {"duration_s": 900, "distance_m": 1500, "geometry": "120.629,31.325;120.625,31.323"}]}}
    messages = [{"role": "assistant", "tool_calls": [{"id": "current-call", "function": {"name": "data__amap_route", "arguments": json.dumps(
        {"mode": mode, "origin": "120.629,31.325", "destination": "120.625,31.323", "city": "苏州"})}}]},
        {"role": "tool", "tool_call_id": "current-call", "content": json.dumps(answer)}]
    with pytest.raises(Exception) as caught:
        _route_leg(itinerary, requirement, first, second, index, "transit", answer, messages)
    assert getattr(caught.value, "code", None) == "ROUTE_EVIDENCE_INVALID"
