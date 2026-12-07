"""Related domain regressions with shared imports and explicit fixtures."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from agent.integrations.evidence import EvidenceExecutor
from agent.integrations.providers import (
    MemoryProviderCache,
    ProviderMeta,
    ProviderResult,
    ProviderRouter,
    SQLiteRateLimiter,
)
from agent.integrations.registry import UnifiedRegistry
from agent.runtime.guard import RunGuard
from agent.schemas import ToolSpec
from agent.storage import source_status


@pytest.mark.asyncio
async def test_sqlite_rate_limiter_spaces_requests_across_instances(tmp_path):
    path = tmp_path / "limits.sqlite3"
    first = SQLiteRateLimiter(path, min_interval_s=0.04)
    second = SQLiteRateLimiter(path, min_interval_s=0.04)
    starts = []

    async def acquire(limiter):
        await limiter.acquire("provider")
        starts.append(asyncio.get_running_loop().time())

    await asyncio.gather(acquire(first), acquire(second))
    assert len(starts) == 2
    assert abs(starts[0] - starts[1]) >= 0.025


class FakeProvider:
    def __init__(self, name, *, enabled=True, results=(), healthy=True):
        self.meta = ProviderMeta(name, "weather", "T2", 10, 30, 60, enabled=enabled)
        self.results = list(results)
        self.healthy = healthy
        self.calls = 0

    async def health(self):
        return self.healthy

    async def fetch(self, **kwargs):
        self.calls += 1
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def success(value, *, attribution="Source A"):
    return ProviderResult(True, data={"value": value}, attribution=attribution)


@pytest.mark.asyncio
async def test_fresh_cache_hits_and_parameters_are_part_of_key():
    now = [datetime(2026, 9, 23, tzinfo=UTC)]
    provider = FakeProvider("primary", results=[success("sun"), success("rain")])
    router = ProviderRouter(
        {"weather": [provider]},
        MemoryProviderCache(clock=lambda: now[0]),
        clock=lambda: now[0],
    )

    first = await router.fetch("weather", city="Hangzhou")
    hit = await router.fetch("weather", city="Hangzhou")
    other = await router.fetch("weather", city="Shanghai")

    assert first.provider_id == "primary" and first.fetched_at == now[0]
    assert hit.data == first.data and hit.extra == {"cached": True}
    assert hit.attribution == "Source A" and not hit.stale and not hit.degraded
    assert other.data == {"value": "rain"} and provider.calls == 2


@pytest.mark.asyncio
async def test_stale_cache_refreshes_from_primary_when_available():
    now = [datetime(2026, 9, 23, tzinfo=UTC)]
    provider = FakeProvider("primary", results=[success("old"), success("new")])
    router = ProviderRouter(
        {"weather": [provider]},
        MemoryProviderCache(clock=lambda: now[0]),
        clock=lambda: now[0],
    )
    await router.fetch("weather", city="Hangzhou")
    now[0] += timedelta(seconds=11)

    result = await router.fetch("weather", city="Hangzhou")

    assert result.data == {"value": "new"}
    assert not result.stale and not result.degraded and provider.calls == 2


@pytest.mark.asyncio
async def test_stale_primary_cache_is_explicit_fallback_before_backup():
    now = [datetime(2026, 9, 23, tzinfo=UTC)]
    primary = FakeProvider("primary", results=[success("old")], healthy=True)
    backup = FakeProvider("backup", results=[success("other")])
    router = ProviderRouter(
        {"weather": [primary, backup]},
        MemoryProviderCache(clock=lambda: now[0]),
        clock=lambda: now[0],
    )
    await router.fetch("weather", city="Hangzhou")
    now[0] += timedelta(seconds=11)
    primary.healthy = False

    result = await router.fetch("weather", city="Hangzhou")

    assert result.provider_id == "primary" and result.stale and result.degraded
    assert result.extra == {"cached": True, "stale_fallback": True}
    assert backup.calls == 0


@pytest.mark.asyncio
async def test_expired_cache_falls_back_to_backup_with_its_attribution():
    now = [datetime(2026, 9, 23, tzinfo=UTC)]
    primary = FakeProvider("primary", results=[success("old")])
    backup = FakeProvider("backup", results=[success("other", attribution="Source B")])
    router = ProviderRouter(
        {"weather": [primary, backup]},
        MemoryProviderCache(clock=lambda: now[0]),
        clock=lambda: now[0],
    )
    await router.fetch("weather", city="Hangzhou")
    now[0] += timedelta(seconds=31)
    primary.healthy = False

    result = await router.fetch("weather", city="Hangzhou")

    assert (
        result.ok
        and result.provider_id == "backup"
        and result.attribution == "Source B"
    )
    assert result.degraded and result.extra["fallback_from"] == "primary"


@pytest.mark.asyncio
async def test_errors_are_not_cached_and_do_not_echo_exception_secrets():
    primary = FakeProvider("primary", results=[RuntimeError("token=secret")])
    backup = FakeProvider("backup", results=[success("ok")])
    router = ProviderRouter({"weather": [primary, backup]})

    result = await router.fetch("weather")

    assert result.ok and result.provider_id == "backup"
    primary_only = ProviderRouter(
        {"weather": [FakeProvider("p", results=[RuntimeError("secret")])]}
    )
    error = await primary_only.fetch("weather")
    assert not error.ok and error.error_code == "PROVIDER_ERROR"
    assert error.error_detail == "RuntimeError"


@pytest.mark.asyncio
async def test_disabled_providers_and_missing_capability_do_not_fetch():
    disabled = FakeProvider("disabled", enabled=False, results=[success("hidden")])
    router = ProviderRouter({"weather": [disabled]})

    assert (await router.fetch("weather")).error_code == "NO_PROVIDER"
    assert (await router.fetch("rail")).error_code == "NO_PROVIDER"
    assert disabled.calls == 0


@pytest.mark.asyncio
async def test_invalid_identity_and_naive_time_fail_closed():
    primary = FakeProvider(
        "primary",
        results=[
            replace(success("a"), provider_id="wrong"),
            replace(
                success("b"), fetched_at=datetime.fromisoformat("2026-09-23T00:00:00")
            ),
        ],
    )
    router = ProviderRouter({"weather": [primary]})

    assert (await router.fetch("weather")).error_code == "PROVIDER_ERROR"
    assert (await router.fetch("weather")).error_code == "PROVIDER_ERROR"


def test_forbidden_tier_cannot_be_enabled_and_capability_must_match():
    with pytest.raises(ValueError, match="forbidden"):
        ProviderMeta("social", "weather", "FORBIDDEN_PROD", 10, 10, 1)
    with pytest.raises(ValueError, match="capability mismatch"):
        ProviderRouter({"route": [FakeProvider("weather")]})
    with pytest.raises(ValueError, match="boolean"):
        ProviderMeta("p", "weather", "T2", 10, 10, 1, enabled="false")


def _spec(name: str = "search_notes") -> ToolSpec:
    return ToolSpec(
        external_name=f"rednote__{name}",
        kind="mcp",
        namespace="rednote",
        real_name=name,
        description="fixture",
        parameters={},
        capability="social",
    )


def test_source_status_separates_protocol_and_content_without_saving_payload(monkeypatch, tmp_path):
    path = tmp_path / "source-status.sqlite3"
    monkeypatch.setattr(source_status.settings, "source_status_db_path", str(path))
    call_id = source_status.record_attempt(
        _spec(),
        {"ok": True, "data": {"private_query": "hidden query", "cookie": "secret"}},  # public-scan: synthetic-fixture
        call_id="call-1",
    )
    assert call_id == "call-1"
    assert source_status.latest_statuses()["rednote:social_search"]["content_status"] == "pending"

    source_status.record_content_result(call_id, {"ok": True, "data": {"items": ["note"]}})
    record = source_status.latest_statuses()["rednote:social_search"]
    assert record["protocol_status"] == "success"
    assert record["content_status"] == "returned"
    with source_status._connection() as connection:
        stored = " ".join(str(value) for row in connection.execute("SELECT * FROM source_tool_status") for value in row)
    assert "hidden query" not in stored
    assert "secret" not in stored


def test_source_status_classifies_auth_and_empty_results(monkeypatch, tmp_path):
    monkeypatch.setattr(source_status.settings, "source_status_db_path", str(tmp_path / "status.sqlite3"))
    failed_id = source_status.record_attempt(
        _spec(), {"ok": False, "error": {"code": "REDNOTE_AUTH_REQUIRED"}}, call_id="failed"
    )
    source_status.record_content_result(failed_id, {"ok": False, "error": {"code": "REDNOTE_AUTH_REQUIRED"}})
    assert source_status.latest_statuses()["rednote:social_search"]["content_status"] == "auth_required"

    empty_id = source_status.record_attempt(_spec(), {"ok": True}, call_id="empty")
    source_status.record_content_result(empty_id, {"ok": True, "data": []})
    assert source_status.latest_statuses()["rednote:social_search"]["content_status"] == "empty"


def test_source_status_expires_and_is_bounded(monkeypatch, tmp_path):
    monkeypatch.setattr(source_status.settings, "source_status_db_path", str(tmp_path / "status.sqlite3"))
    source_status.record_attempt(_spec(), {"ok": True}, call_id="old")
    assert source_status.latest_statuses(now=datetime.now(UTC) + timedelta(days=31)) == {}


def test_source_status_handles_concurrent_calls(monkeypatch, tmp_path):
    monkeypatch.setattr(source_status.settings, "source_status_db_path", str(tmp_path / "status.sqlite3"))
    def write(index: int) -> None:
        call_id = f"call-{index}"
        source_status.record_attempt(_spec(), {"ok": True}, call_id=call_id)
        source_status.record_content_result(call_id, {"ok": True, "data": {"id": index}})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(20)))
    statuses = source_status.latest_statuses()
    assert statuses["rednote:social_search"]["content_status"] == "returned"
    with source_status._connection() as connection:
        assert connection.execute("SELECT COUNT(*) FROM source_tool_status").fetchone()[0] == 20


@pytest.mark.asyncio
async def test_evidence_executor_records_protocol_and_content_outcomes(monkeypatch, tmp_path):
    monkeypatch.setattr(source_status.settings, "source_status_db_path", str(tmp_path / "status.sqlite3"))

    class Provider:
        def specs(self):
            return [_spec()]

        async def call(self, spec, args):
            return {"ok": True, "tool": spec.external_name, "data": {"notes": ["source"]}}

    registry = UnifiedRegistry([Provider()])
    messages = []
    executor = EvidenceExecutor(registry, messages)
    result = await executor("rednote__search_notes", {"keywords": "旅行"})
    status = source_status.latest_statuses()["rednote:social_search"]

    assert result["ok"] is True
    assert result["evidence_id"].startswith("research_")
    assert status["protocol_status"] == "success"
    assert status["content_status"] == "returned"


def spec(name: str, namespace: str) -> ToolSpec:
    return ToolSpec(
        external_name=name,
        kind="mcp" if namespace != "data" else "native",
        namespace=namespace,
        real_name=name.split("__", 1)[-1],
        description="fixture",
        parameters={"type": "object", "properties": {}},
        side_effect="read",
    )


def test_run_guard_applies_provider_total_and_rednote_search_limits():
    guard = RunGuard(
        external_calls_max_per_run=4,
        amap_calls_max_per_run=2,
        rednote_calls_max_per_run=3,
        rednote_search_calls_max_per_run=1,
        weather_calls_max_per_run=2,
        rail_calls_max_per_run=2,
    )
    amap = spec("data__amap_route", "data")
    rednote = spec("rednote__search_notes", "rednote")
    weather = spec("open_meteo__weather_forecast", "open_meteo")

    assert guard.check_tool_call(amap, {})["allow"]
    assert guard.check_tool_call(amap, {"x": 1})["allow"]
    assert guard.check_tool_call(amap, {"x": 2})["code"] == "TOOL_BUDGET_EXCEEDED"
    assert guard.check_tool_call(rednote, {})["allow"]
    assert guard.check_tool_call(rednote, {"query": "new query"})["code"] == "TOOL_BUDGET_EXCEEDED"
    assert guard.check_tool_call(weather, {})["allow"]
    assert guard.check_tool_call(weather, {"city": "杭州"})["code"] == "TOOL_BUDGET_EXCEEDED"
    assert guard.external_call_count == 4
    assert guard.external_calls_by_provider["rednote"] == 1


def test_rednote_search_counts_against_both_search_and_provider_budgets():
    guard = RunGuard(
        external_calls_max_per_run=20,
        rednote_calls_max_per_run=2,
        rednote_search_calls_max_per_run=5,
    )
    rednote = spec("rednote__search_notes", "rednote")
    assert guard.check_tool_call(rednote, {"query": "景点 A"})["allow"]
    assert guard.check_tool_call(rednote, {"query": "景点 B"})["allow"]

    rejected = guard.check_tool_call(rednote, {"query": "景点 C"})
    assert rejected["code"] == "TOOL_BUDGET_EXCEEDED"
    assert "rednote" in rejected["message"]
    assert guard.external_call_count == 2
    assert guard.external_calls_by_provider["rednote"] == 2
    assert guard.external_calls_by_provider["rednote_search"] == 2


def test_rednote_search_sub_budget_still_applies_before_provider_budget():
    guard = RunGuard(
        external_calls_max_per_run=20,
        rednote_calls_max_per_run=10,
        rednote_search_calls_max_per_run=1,
    )
    rednote = spec("rednote__search_notes", "rednote")
    assert guard.check_tool_call(rednote, {"query": "景点 A"})["allow"]
    assert guard.check_tool_call(rednote, {"query": "景点 B"})["code"] == "TOOL_BUDGET_EXCEEDED"
