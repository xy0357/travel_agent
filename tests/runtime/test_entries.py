"""Related domain regressions with shared imports and explicit fixtures."""

import ast
import json
import os
import shutil
import socket
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest

from agent import cli
from agent.config import settings
from agent.integrations.content import prepare_evidence_view
from agent.memory.store import MemoryStore
from agent.runtime.trace import Trace
from agent.schemas import ToolSpec
from agent.tools_local.planning import read_artifact
from scripts import check_runtime


def test_list_models_needs_no_credentials(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_MODEL_PROFILE_DEFAULT", "openai-gpt")
    assert cli.main(["--list-models"]) == 0
    output = capsys.readouterr().out
    assert "openai-gpt" in output
    assert "deepseek-chat" in output
    assert "glm-flash" not in output


class FakeRegistry:
    def specs(self):
        return [
            ToolSpec(
                external_name="local__calculate",
                kind="native",
                namespace="local",
                real_name="calculate",
                description="计算",
                parameters={"type": "object", "properties": {"expression": {}}},
            ),
            ToolSpec(
                external_name="osm__search",
                kind="mcp",
                namespace="osm",
                real_name="search",
                description="地点搜索",
                parameters={"type": "object", "properties": {"query": {}}},
            ),
        ]


class FakeGateway:
    def degraded_servers(self):
        return {"rednote"}

    def server_status(self):
        return [
            {
                "alias": "rednote",
                "status": "degraded",
                "discovered": 0,
                "selected": 0,
                "max_tools": 8,
            }
        ]

    async def __aexit__(self, *args):
        return None


class PreviewRegistry:
    @property
    def names(self):
        return ["local__calculate"]

    def specs(self):
        return [
            ToolSpec(
                external_name="local__calculate",
                kind="native",
                namespace="local",
                real_name="calculate",
                description="计算",
                parameters={"type": "object", "properties": {"expression": {}}},
            )
        ]

    def tool_schemas(self, names=None):
        return [
            {
                "type": "function",
                "function": {
                    "name": "local__calculate",
                    "description": "计算",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]


@pytest.mark.asyncio
async def test_list_tools_prints_local_mcp_and_degraded_warning(monkeypatch, capsys):
    async def build_registry():
        return FakeRegistry(), FakeGateway()

    monkeypatch.setattr("agent.integrations.setup.build_registry", build_registry)

    assert await cli._do_list_tools() == 0
    output = capsys.readouterr().out
    assert "local__calculate" in output
    assert "osm__search" in output
    assert "rednote" in output
    assert "已降级" in output
    assert "上限 8" in output


@pytest.mark.asyncio
async def test_list_mcp_tools_filters_native_tools(monkeypatch, capsys):
    async def build_registry():
        return FakeRegistry(), FakeGateway()

    monkeypatch.setattr("agent.integrations.setup.build_registry", build_registry)

    assert await cli._do_list_tools(only_mcp=True) == 0
    output = capsys.readouterr().out
    assert "osm__search" in output
    assert "local__calculate" not in output


def test_show_memory_and_forget_do_not_require_llm(monkeypatch, tmp_path, capsys):
    db_path = tmp_path / "memory.db"
    monkeypatch.setattr(settings, "memory_db_path", str(db_path))
    store = MemoryStore(db_path)
    store.write_facts(
        "local-user",
        [
            {
                "category": "constraint",
                "content": "预算 5000 元",
                "source": "user_stated",
            }
        ],
    )
    store.close()

    assert cli.main(["--show-memory"]) == 0
    assert "预算 5000 元" in capsys.readouterr().out
    assert cli.main(["--forget", "预算"]) == 0
    assert "已删除 1 条" in capsys.readouterr().out
    assert cli.main(["--show-memory"]) == 0
    assert "当前用户记忆 0 条" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_show_context_prints_final_trace_report(monkeypatch, tmp_path, capsys):
    trace = Trace(trace_dir=str(tmp_path))
    trace.event(
        "context_assembled",
        step=1,
        total_tokens=320,
        budget=1_000,
        breakdown={"system": 50, "tools": 120, "memory": 30, "history": 80, "latest": 40},
        allocations={"system": 90, "tools": 170, "memory": 90, "history": 270, "latest": 150, "reserve": 230},
        compressed=False,
        compaction_count=0,
        cache_prefix_tokens=170,
        tools_dropped=[],
        kept_tool_names=["local__calculate"],
        externalized=0,
    )
    trace.event(
        "llm_response",
        usage={"prompt_tokens": 200, "completion_tokens": 10, "cached_tokens": 120},
    )
    messages_path = trace.save_messages(
        [{"role": "system", "content": "系统"}, {"role": "user", "content": "杭州"}]
    )
    trace.close()
    output = {
        "run_id": trace.run_id,
        "session_id": None,
        "status": "finished",
        "answer": "已完成",
        "itinerary": None,
        "issues": [],
        "trace_path": str(trace.path),
        "messages_path": messages_path,
        "itinerary_path": None,
        "messages": [],
        "_memory_task": None,
    }

    async def build_registry():
        return FakeRegistry(), FakeGateway()

    async def run_agent(*args, **kwargs):
        return output

    monkeypatch.setattr("agent.integrations.setup.build_registry", build_registry)
    monkeypatch.setattr("agent.runtime.orchestrator.run_agent", run_agent)
    monkeypatch.setattr(settings, "memory_enabled", False)

    args = cli.build_parser().parse_args(["杭州", "--show-context"])
    assert await cli._do_run(args) == 0

    rendered = capsys.readouterr().out
    assert "上下文报告" in rendered
    assert "320 / 1000 tokens" in rendered
    assert "缓存命中: 120 / 200 tokens (60.0%)" in rendered


@pytest.mark.asyncio
async def test_dry_run_assembles_context_without_calling_model(
    monkeypatch, tmp_path, capsys
):
    async def build_registry():
        return PreviewRegistry(), FakeGateway()

    def trace_factory():
        return Trace(trace_dir=str(tmp_path))

    monkeypatch.setattr("agent.integrations.setup.build_registry", build_registry)
    monkeypatch.setattr("agent.runtime.trace.Trace", trace_factory)
    monkeypatch.setattr(settings, "memory_enabled", False)

    args = cli.build_parser().parse_args(["杭州三天怎么玩", "--dry-run", "--json"])
    assert await cli._do_dry_run(args) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "dry_run"
    assert payload["context"]["total_tokens"] > 0
    assert payload["context"]["kept_tool_names"] == ["local__calculate"]


@pytest.mark.asyncio
async def test_plain_text_artifact_supports_chinese_character_pagination(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "body.txt").write_text("甲乙丙丁戊己", encoding="utf-8")

    first = await read_artifact("artifact://artifacts/body.txt", 3, artifacts=root)
    second = await read_artifact("artifact://artifacts/body.txt", 3, offset=3, artifacts=root)

    assert first["content"] == "甲乙丙"
    assert first["next_offset"] == 3
    assert second["content"] == "丁戊己"
    assert second["next_offset"] is None


@pytest.mark.asyncio
async def test_query_finds_late_text_and_returns_exact_context_ranges(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    text = "开头信息。" + "无关段落。" * 200 + "末尾事实：周一闭馆，需提前预约。"
    (root / "body.txt").write_text(text, encoding="utf-8")

    result = await read_artifact("artifact://artifacts/body.txt", query="周一闭馆", artifacts=root)

    assert "周一闭馆" in result["content"]
    assert "提前预约" in result["content"]
    start, end = result["matched_ranges"][0].values()
    assert text[start:end] in result["content"]


@pytest.mark.asyncio
async def test_query_with_no_match_returns_empty_without_inventing_summary(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "body.txt").write_text("没有目标词", encoding="utf-8")

    result = await read_artifact("artifact://artifacts/body.txt", query="不存在", artifacts=root)

    assert result["content"] == ""
    assert result["total_items"] == 0
    assert result["matched_ranges"] == []


@pytest.mark.asyncio
async def test_item_ids_read_complete_search_card_without_json_truncation(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    records = [{"title": "预约说明", "url": "https://example.test/a", "snippet": "周一闭馆；" * 20, "note_id": "n1"}]
    view = prepare_evidence_view({"items": records}, "rednote__search_notes")
    (root / "cards.json").write_text(json.dumps(view.data, ensure_ascii=False), encoding="utf-8")
    item_id = view.data["items"][0]["item_id"]

    result = await read_artifact("artifact://artifacts/cards.json", item_ids=[item_id], artifacts=root)

    assert result["items"] == view.data["items"]
    assert result["returned_items"] == 1
    assert json.loads(result["content"]) == result["items"]


@pytest.mark.asyncio
async def test_search_card_keyword_filter_keeps_matching_record_whole(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    view = prepare_evidence_view({"items": [
        {"title": "开放时间", "url": "https://example.test/a", "snippet": "周一闭馆"},
        {"title": "交通方式", "url": "https://example.test/b", "snippet": "地铁到达"},
    ]}, "rednote__search_notes")
    (root / "cards.json").write_text(json.dumps(view.data, ensure_ascii=False), encoding="utf-8")

    result = await read_artifact("artifact://artifacts/cards.json", query="闭馆", artifacts=root)

    assert result["returned_items"] == 1
    assert result["items"][0]["title"] == "开放时间"


@pytest.mark.asyncio
async def test_search_card_offset_pages_whole_records(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    view = prepare_evidence_view({"items": [
        {"title": f"地点{i}", "url": f"https://example.test/{i}", "snippet": "证据"} for i in range(4)
    ]}, "rednote__search_notes")
    (root / "cards.json").write_text(json.dumps(view.data, ensure_ascii=False), encoding="utf-8")

    page = await read_artifact("artifact://artifacts/cards.json", 400, offset=2, artifacts=root)

    assert [item["title"] for item in page["items"]] == ["地点2", "地点3"]
    assert page["returned_items"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [
    {"offset": -1},
    {"offset": 1, "query": "a"},
    {"max_chars": 50_001},
    {"item_ids": [""]},
])
async def test_read_artifact_rejects_invalid_bounds_and_locator_combinations(tmp_path, kwargs):
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "body.txt").write_text("内容", encoding="utf-8")
    with pytest.raises(ValueError):
        await read_artifact("artifact://artifacts/body.txt", artifacts=root, **kwargs)


@pytest.mark.asyncio
async def test_read_artifact_rejects_non_expected_content_type_for_item_ids(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "body.html").write_text("<html><main><p>正文足够长度供读取。</p></main></html>", encoding="utf-8")
    with pytest.raises(ValueError, match="不包含带稳定 ID"):
        await read_artifact("artifact://artifacts/body.html", item_ids=["ev_missing"], artifacts=root)


@pytest.mark.asyncio
async def test_read_artifact_preserves_root_validation_for_targeted_reads(tmp_path):
    with pytest.raises(ValueError, match="只允许"):
        await read_artifact("artifact://elsewhere/body.txt", query="词", artifacts=tmp_path)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows startup script")
def test_private_start_refuses_occupied_port_before_build_or_service_changes():
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell or not shutil.which("node") or not (shutil.which("npm.cmd") or shutil.which("npm")):
        pytest.skip("PowerShell/Node required")
    root = Path(__file__).resolve().parents[2]
    environment = {**os.environ, "PATH": str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"]}
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        result = subprocess.run([shell, "-NoProfile", "-File", str(root/"scripts/start.ps1"), "-Private", "-BackendPort", str(port)], cwd=root, env=environment, capture_output=True, timeout=20, check=False)
        assert result.returncode != 0
        output = (result.stdout+result.stderr).decode("utf-8", errors="replace")
        assert str(port) in output and "端口" in output
        assert "vite build" not in output


def test_missing_or_legacy_mcp_is_reported_before_services_start(monkeypatch):
    def load(name):
        if name == "mcp":
            raise ModuleNotFoundError("fixture")
        return object()

    monkeypatch.setattr(check_runtime, "import_module", load)
    assert check_runtime.missing_dependencies() == ["mcp"]
    monkeypatch.setattr(check_runtime, "import_module", lambda _: object())
    assert check_runtime.missing_dependencies() == ["mcp>=2,<3"]


def test_runtime_check_lists_versions_and_reports_missing_commands(monkeypatch, capsys):
    monkeypatch.setattr(check_runtime, "missing_dependencies", list)
    monkeypatch.setattr(check_runtime, "version", lambda _: "2.2.0")
    monkeypatch.setattr(check_runtime, "command_version", lambda name: "v24.12.0" if name == "node" else None)
    with pytest.raises(SystemExit) as result:
        check_runtime.main()
    assert result.value.code == 1
    output = capsys.readouterr().out
    assert "Python:" in output and "MCP SDK: 2.2.0" in output
    assert "node: v24.12.0" in output and "npx: 缺失或无法执行" in output
    assert "安装 Node.js" in output


def test_runtime_command_check_rejects_missing_and_unusable_executables(monkeypatch):
    monkeypatch.setattr(check_runtime.shutil, "which", lambda name: None)
    assert check_runtime.command_version("node") is None
    monkeypatch.setattr(check_runtime.shutil, "which", lambda name: name)
    monkeypatch.setattr(check_runtime.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "", "failed"))
    assert check_runtime.command_version("node") is None
    monkeypatch.setattr(check_runtime.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0, "v24.12.0\n", ""))
    assert check_runtime.command_version("node") == "v24.12.0"


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "module,symbol",
    [
        ("agent.planning.intent", "parse_intent"),
        ("agent.planning.models", "TaskPlan"),
        ("agent.planning.generation", "generate_plan"),
        ("agent.planning.generation", "enforce_travel_plan_requirements"),
        ("agent.prompting.assembly", "assemble"),
        ("agent.prompting.compaction", "compact_tool_results"),
        ("agent.itinerary.pipeline", "finalize_output"),
        ("agent.itinerary.rendering", "prepare_local_itinerary"),
        ("agent.runtime.tools", "_run_tool_calls"),
        ("agent.runtime.finalization", "_finish"),
        ("agent.web.runs", "RunManager"),
        ("agent.web.projection", "_project_event"),
        ("agent.web.media", "_fetch_rednote_image"),
        ("agent.web.paths", "_safe_trace_path"),
        ("agent.planning.research", "collect_required_facts"),
        ("agent.planning.binding", "_bind_weather_reference_date"),
    ],
)
def test_domain_entry_points_are_importable(module, symbol):
    implementation = getattr(import_module(module), symbol)
    assert callable(implementation)
    assert implementation.__module__ == module


def test_production_modules_do_not_depend_on_retired_facades():
    retired = {
        "agent.planner", "agent.context", "agent.responder", "agent.plan_binding",
        "agent.travel_research", "agent.prompts", "agent.tool_names",
        "agent.tool_execution", "agent.run_finalizer", "agent.run_manager",
        "agent.web_projection", "agent.web_media", "agent.web_paths",
    }
    for path in (ROOT / "agent").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module not in retired, path.relative_to(ROOT)
            elif isinstance(node, ast.Import):
                assert not any(alias.name in retired for alias in node.names)


@pytest.mark.parametrize(
    "script",
    [
        "scripts/diagnostics/verify_travel_data.py",
        "scripts/diagnostics/verify_research_sources.py",
        "scripts/diagnostics/check_hotel_flow.py",
    ],
)
def test_live_diagnostic_scripts_have_safe_direct_help(script):
    result = subprocess.run(
        [sys.executable, str(ROOT / script), "--help"], cwd=ROOT,
        capture_output=True, text=True, encoding="utf-8", timeout=15, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout.lower()
