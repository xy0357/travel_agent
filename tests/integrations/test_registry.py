"""Related domain regressions with shared imports and explicit fixtures."""

import json
from typing import ClassVar

import pytest

from agent.errors import ToolNameConflictError
from agent.integrations.providers import ProviderMeta, ProviderResult, ProviderRouter
from agent.integrations.registry import (
    NativeToolProvider,
    UnifiedRegistry,
    post_process,
    validate_and_coerce,
)
from agent.integrations.setup import build_registry
from agent.operations.flags import FeatureFlags, Flag, MemoryFlagStore
from agent.schemas import ToolResult, ToolSpec
from agent.tools_local.compute import calculate
from agent.tools_local.control import submit_answer
from agent.tools_local.planning import date_math


@pytest.fixture(autouse=True)
def isolated_registry_storage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("agent.storage.source_status.settings.source_status_db_path", str(tmp_path / "source-status.db"))


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["guard", "filter", "post_process", "serialization"])
async def test_registry_contains_exceptions_across_entire_execution_boundary(monkeypatch, stage):
    from agent.integrations import registry as module

    class Provider:
        def specs(self):
            return [make_tool_spec()]

        async def call(self, spec, args):
            return {"ok": True, "data": {"value": "safe"}}

    def fail(*args):
        raise RuntimeError("private failure detail")

    async def guard(*args):
        return fail() if stage == "guard" else {"allow": True}

    if stage == "post_process":
        monkeypatch.setattr(module, "post_process", fail)
    elif stage == "serialization":
        serialize = module._envelope

        def serialize_result(value):
            return fail() if value.get("ok") else serialize(value)

        monkeypatch.setattr(module, "_envelope", serialize_result)
    result = json.loads(await UnifiedRegistry([Provider()]).execute(
        "native.search", {}, guard_check=guard, result_filter=fail if stage == "filter" else None,
    ))
    assert result["ok"] is False
    assert result["error"]["code"] == "TOOL_EXCEPTION"
    assert "private failure detail" not in json.dumps(result)


@pytest.mark.asyncio
async def test_registry_propagates_task_cancellation():
    import asyncio

    async def guard(*args):
        raise asyncio.CancelledError

    registry = UnifiedRegistry([NativeToolProvider()])
    with pytest.raises(asyncio.CancelledError):
        await registry.execute("local__calculate", {"expression": "2"}, guard_check=guard)


def test_externalize_removes_credentials_from_content_and_metadata_but_keeps_private_pii(tmp_path):
    from agent.integrations.registry import externalize

    reference = externalize(
        '{"api_key": "fixture-secret-value", "phone": "13800138000"}', "fixture",
        metadata={"nested": {"authorization": "Bearer fixture-credential-value", "phone": "13800138000"}},
    )
    target = tmp_path / "artifacts" / reference.rsplit("/", 1)[-1]
    content = target.read_text(encoding="utf-8")
    metadata = target.with_suffix(".meta.json").read_text(encoding="utf-8")
    assert "fixture-secret-value" not in content
    assert "fixture-credential-value" not in metadata
    assert json.loads(content)["phone"] == "13800138000"
    assert isinstance(json.loads(metadata)["nested"], dict)
    assert json.loads(metadata)["nested"]["phone"] == "13800138000"


def test_native_provider_exports_namespaced_tools_and_schemas():
    assert calculate.__name__ == "calculate"
    assert date_math.__name__ == "date_math"
    provider = NativeToolProvider()
    registry = UnifiedRegistry([provider])

    assert registry.names == [
        "local__calculate",
        "local__date_math",
        "local__read_artifact",
        "local__revise_answer",
        "local__submit_answer",
        "local__validate_itinerary",
    ]
    assert registry.get("local__submit_answer")[0].real_name == submit_answer.__name__
    schemas = registry.tool_schemas()
    assert [item["function"]["name"] for item in schemas] == registry.names
    assert schemas[0]["function"]["parameters"]["required"] == ["expression"]


@pytest.mark.asyncio
async def test_registry_executes_native_tool_and_coerces_arguments():
    registry = UnifiedRegistry([NativeToolProvider()])

    result = json.loads(await registry.execute("local__calculate", {"expression": 2}))

    assert result["ok"] is True
    assert result["data"] == {"expression": "2", "result": 2}


@pytest.mark.asyncio
async def test_registry_returns_errors_without_raising():
    registry = UnifiedRegistry([NativeToolProvider()])

    unknown = json.loads(await registry.execute("missing", {}))
    missing_arg = json.loads(await registry.execute("local__calculate", {}))
    bad_type = json.loads(await registry.execute("local__calculate", None))

    assert unknown["error"]["code"] == "UNKNOWN_TOOL"
    assert missing_arg["error"]["code"] == "BAD_ARGUMENTS"
    assert bad_type["error"]["code"] == "BAD_ARGUMENTS"


def test_validate_and_coerce_drops_unknown_fields_and_applies_defaults():
    fixed, error = validate_and_coerce(
        {"count": "3", "extra": True},
        {
            "type": "object",
            "properties": {"count": {"type": "integer", "default": 1}},
            "required": ["count"],
        },
    )

    assert error is None
    assert fixed == {"count": 3}


def test_registry_rejects_duplicate_external_names():
    class Provider:
        def specs(self):
            return [
                ToolSpec(
                    external_name="same",
                    kind="native",
                    namespace="local",
                    real_name="one",
                    description="one",
                    parameters={"type": "object"},
                )
            ]

        async def call(self, spec, args):
            return {"ok": True, "tool": spec.external_name, "data": None}

    with pytest.raises(ToolNameConflictError):
        UnifiedRegistry([Provider(), Provider()])


def test_post_process_preserves_structured_result_below_tool_limit():
    spec = ToolSpec(
        external_name="local__submit_answer",
        kind="native",
        namespace="local",
        real_name="submit_answer",
        description="submit",
        parameters={"type": "object"},
        max_result_chars=8_000,
    )
    payload = {"accepted": True, "itinerary": {"answer": "行" * 3_000}}

    result = post_process(
        {"ok": True, "tool": spec.external_name, "data": payload}, spec
    )

    assert result["data"] is payload
    assert result["meta"]["result_chars"] > 2_000
    assert "truncated" not in result["meta"]


def test_rail_candidates_remain_structured_when_redundant_fields_exceed_limit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [{
        "start_date": "2026-11-08", "arrive_date": "2026-11-08",
        "start_train_code": f"G{200 + index}", "start_time": "18:00", "arrive_time": "19:00",
        "lishi": "01:00", "from_station": "杭州东", "to_station": "上海虹桥",
        "train_no": f"synthetic-{index}", "dw_flag": ["老年优惠"],
        "prices": [{"seat_name": "二等座", "num": "2" if index == 0 else "有", "price": 87,
                    "short": "x" * 500, "seat_type_code": "O", "discount": 80}],
    } for index in range(12)]
    raw = json.dumps(rows, ensure_ascii=False)
    spec = ToolSpec(external_name="rail__get-tickets", kind="mcp", namespace="rail",
                    real_name="get-tickets", description="rail", parameters={"type": "object"},
                    max_result_chars=8000)

    result = post_process({"ok": True, "tool": spec.external_name, "data": raw}, spec)

    assert isinstance(result["data"], list) and len(result["data"]) == 12
    assert result["data"][0]["prices"] == [{"seat_name": "二等座", "num": "2", "price": 87, "discount": 80}]
    assert result["data"][0]["train_no"] == "synthetic-0"
    assert result["data"][0]["dw_flag"] == ["老年优惠"]
    assert result["meta"]["evidence_extraction"]["total_items"] == 12
    ref = result["meta"]["raw_ref"]
    original = tmp_path / "artifacts" / ref.rsplit("/", 1)[-1]
    assert json.loads(original.read_text(encoding="utf-8")) == rows


def test_rail_projection_does_not_invent_candidates_for_invalid_json():
    from agent.integrations.content import prepare_evidence_view

    result = prepare_evidence_view("[{broken", "rail__get-tickets")
    assert result.data == "[{broken" and not result.changed


def make_tool_spec() -> ToolSpec:
    return ToolSpec(
        external_name="native.search",
        kind="native",
        namespace="native",
        real_name="search",
        description="搜索本地数据",
        parameters={"type": "object"},
    )


def test_tool_spec_is_frozen():
    spec = make_tool_spec()

    with pytest.raises(AttributeError):
        spec.description = "changed"


def test_tool_result_success_and_failure():
    success = ToolResult(ok=True, tool="native.search", data={"items": []})
    failure = ToolResult(
        ok=False,
        tool="native.search",
        error={"code": "timeout"},
        hint="请稍后重试",
    )

    assert success.data == {"items": []}
    assert failure.error == {"code": "timeout"}
    assert failure.hint == "请稍后重试"


def test_tool_result_meta_uses_independent_defaults():
    first = ToolResult(ok=True, tool="one")
    second = ToolResult(ok=True, tool="two")
    first.meta["cached"] = True

    assert second.meta == {}


class FakeGateway:
    instances: ClassVar[list["FakeGateway"]] = []
    tool_specs: ClassVar[list[ToolSpec]] = []

    def __init__(self, configs):
        assert configs == []
        self.closed = False
        self.instances.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        self.closed = True

    def specs(self):
        return self.tool_specs

    async def call(self, spec, args):
        raise AssertionError("no MCP calls expected")


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled,available,registered", [(False, True, False), (True, False, False), (True, True, True)])
async def test_diandian_registration_is_opt_in_and_does_not_spawn(offline_gateway, monkeypatch, enabled, available, registered):
    from agent.integrations import diandian

    monkeypatch.setattr("agent.integrations.setup.settings.diandian_enabled", enabled)
    calls = []

    def resolve():
        calls.append(True)
        return ("offline-node", "offline-main.js") if available else None

    async def no_data():
        return None

    monkeypatch.setattr(diandian, "resolve_command", resolve)
    monkeypatch.setattr("agent.integrations.setup._default_data_tools", no_data)
    registry, gateway = await build_registry()
    try:
        assert (diandian.TOOL_NAME in registry.names) is registered
        assert bool(calls) is enabled
        if registered:
            spec = registry.get(diandian.TOOL_NAME)[0]
            assert spec.side_effect == "write" and not spec.idempotent
    finally:
        await gateway.__aexit__(None, None, None)


class FakeWeather:
    meta = ProviderMeta("fixture", "weather", "T2", 10, 30, 60)

    def __init__(self, result=None):
        self.calls = []
        self.result = result or ProviderResult(
            True, data={"temperature": 20}, attribution="Offline fixture"
        )

    async def health(self):
        return True

    async def fetch(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


@pytest.fixture
def offline_gateway(monkeypatch):
    FakeGateway.instances = []
    FakeGateway.tool_specs = []
    monkeypatch.setattr("agent.integrations.setup.MCPGateway", FakeGateway)
    monkeypatch.setattr("agent.integrations.setup.load_server_configs", list)


def weather_spec():
    return ToolSpec(
        external_name="data__weather",
        kind="native",
        namespace="data",
        real_name="weather",
        capability="weather",
        side_effect="read",
        description="Offline weather fixture",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    )


@pytest.mark.asyncio
async def test_enabled_data_tool_is_discoverable_and_executable(offline_gateway):
    weather = FakeWeather()
    flags = FeatureFlags(MemoryFlagStore())
    await flags.set(Flag("provider_routing", enabled=True, rollout_pct=100))
    registry, gateway = await build_registry(
        data_router=ProviderRouter({"weather": [weather]}),
        data_specs=[weather_spec()], feature_flags=flags, tenant_id="tenant-a",
    )
    try:
        assert "data__weather" in registry.names
        assert "data__weather" in [item["function"]["name"] for item in registry.tool_schemas()]
        bad = json.loads(await registry.execute("data__weather", {}))
        result = json.loads(await registry.execute("data__weather", {"city": "Hangzhou", "ignored": "x"}))
        assert bad["error"]["code"] == "BAD_ARGUMENTS"
        assert weather.calls == [{"city": "Hangzhou"}]
        assert result["ok"] and result["data"] == {"temperature": 20}
        assert result["meta"]["provider_id"] == "fixture"
        assert result["meta"]["attribution"] == "Offline fixture"
        assert result["meta"]["fetched_at"] is not None
        assert result["meta"]["stale"] is False
    finally:
        await gateway.__aexit__(None, None, None)
    assert gateway.closed


@pytest.mark.asyncio
async def test_default_and_disabled_flags_do_not_register_or_call_data(offline_gateway):
    weather = FakeWeather()
    registry, gateway = await build_registry()
    try:
        assert "data__weather" not in registry.names
    finally:
        await gateway.__aexit__(None, None, None)

    flags = FeatureFlags(MemoryFlagStore())
    registry, gateway = await build_registry(
        data_router=ProviderRouter({"weather": [weather]}),
        data_specs=[weather_spec()], feature_flags=flags, tenant_id="tenant-a",
    )
    try:
        assert "data__weather" not in registry.names
        missing = json.loads(await registry.execute("data__weather", {"city": "Hangzhou"}))
        assert missing["error"]["code"] == "UNKNOWN_TOOL"
        assert weather.calls == []
    finally:
        await gateway.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_flag_rollback_blocks_existing_registry(offline_gateway):
    weather = FakeWeather()
    flags = FeatureFlags(MemoryFlagStore())
    await flags.set(Flag("provider_routing", enabled=True, rollout_pct=100))
    registry, gateway = await build_registry(
        data_router=ProviderRouter({"weather": [weather]}),
        data_specs=[weather_spec()], feature_flags=flags, tenant_id="tenant-a",
    )
    try:
        await flags.set(Flag("provider_routing", enabled=False, rollout_pct=0))
        result = json.loads(await registry.execute("data__weather", {"city": "Hangzhou"}))
        assert result["error"]["code"] == "FEATURE_DISABLED"
        assert weather.calls == []
    finally:
        await gateway.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_data_tool_requires_explicit_tenant_and_does_not_leak_provider_errors(offline_gateway):
    weather = FakeWeather(ProviderResult(False, error_code="OTHER", error_detail="secret"))
    router = ProviderRouter({"weather": [weather]})
    with pytest.raises(ValueError, match="router, specs, flags and tenant_id"):
        await build_registry(data_router=router, data_specs=[weather_spec()])
    assert not FakeGateway.instances

    flags = FeatureFlags(MemoryFlagStore())
    await flags.set(Flag("provider_routing", enabled=True, rollout_pct=100))
    registry, gateway = await build_registry(
        data_router=router, data_specs=[weather_spec()], feature_flags=flags, tenant_id="tenant-a",
    )
    try:
        result = await registry.execute("data__weather", {"city": "Hangzhou"})
        assert json.loads(result)["error"]["code"] == "PROVIDER_ERROR"
        assert "secret" not in result
    finally:
        await gateway.__aexit__(None, None, None)


@pytest.mark.asyncio
async def test_registry_conflict_closes_gateway(offline_gateway):
    FakeGateway.tool_specs = [weather_spec()]
    flags = FeatureFlags(MemoryFlagStore())
    await flags.set(Flag("provider_routing", enabled=True, rollout_pct=100))
    with pytest.raises(Exception, match="data__weather"):
        await build_registry(
            data_router=ProviderRouter({"weather": [FakeWeather()]}),
            data_specs=[weather_spec()], feature_flags=flags, tenant_id="tenant-a",
        )
    assert FakeGateway.instances[0].closed
