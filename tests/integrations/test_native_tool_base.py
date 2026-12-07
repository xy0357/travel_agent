"""Stage 2 本地工具声明与注册测试。"""

import inspect

import pytest

from agent.errors import ToolNameConflictError
from agent.tools_local import base


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    monkeypatch.setattr(base, "NATIVE_REGISTRY", {})


def test_native_tool_registers_async_function_and_metadata():
    @base.native_tool(
        "search_places",
        "搜索地点",
        {"type": "object"},
        category="travel",
        side_effect="read",
        idempotent=False,
        costly=True,
        timeout_s=3.5,
        max_result_chars=1200,
    )
    async def search_places(query: str):
        return query

    spec = base.NATIVE_REGISTRY["search_places"]

    assert inspect.iscoroutinefunction(search_places)
    assert spec.name == "search_places"
    assert spec.description == "搜索地点"
    assert spec.parameters == {"type": "object"}
    assert spec.fn is search_places
    assert spec.category == "travel"
    assert spec.side_effect == "read"
    assert spec.idempotent is False
    assert spec.costly is True
    assert spec.timeout_s == 3.5
    assert spec.max_result_chars == 1200


def test_native_tool_rejects_duplicate_names():
    @base.native_tool("same_name", "第一个", {}, category="test")
    async def first():
        return None

    assert first is base.NATIVE_REGISTRY["same_name"].fn

    with pytest.raises(ToolNameConflictError):

        @base.native_tool("same_name", "第二个", {}, category="test")
        async def second():
            return None


def test_native_tool_rejects_sync_function():
    with pytest.raises(TypeError, match="async"):

        @base.native_tool("sync_tool", "同步工具", {}, category="test")
        def sync_tool():
            return None


@pytest.mark.parametrize(
    ("name", "category"),
    [("", "test"), ("   ", "test"), ("valid", ""), ("valid", "   ")],
)
def test_native_tool_rejects_blank_name_or_category(name, category):
    with pytest.raises(ValueError):
        base.native_tool(name, "工具", {}, category=category)


def test_bind_declared_deps_only_returns_keyword_only_dependencies():
    def tool(required, *, browser, cache=None):
        return required, browser, cache

    deps = {
        "required": "must-not-inject",
        "browser": "browser-client",
        "cache": "cache-client",
        "extra": "must-not-inject",
    }

    assert base.bind_declared_deps(tool, deps) == {
        "browser": "browser-client",
        "cache": "cache-client",
    }
