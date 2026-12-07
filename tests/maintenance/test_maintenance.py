"""Related domain regressions with shared imports and explicit fixtures."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import httpx
import pytest

from agent.runtime.service import RunService
from agent.runtime.trace import Trace
from agent.storage.db import RunDatabase
from agent.web.app import create_app
from agent.web.research import revision as itinerary_revision
from scripts.maintenance.backup_runs import (
    DATABASE_NAME,
    MANIFEST_NAME,
    PROJECT_MANIFEST,
    backup,
    backup_project,
    restore,
    restore_project,
    verify,
    verify_project,
)
from scripts.maintenance.check_public_tree import scan_text, scan_working_tree


def test_missing_source_does_not_create_output_or_database(tmp_path: Path) -> None:
    db = tmp_path / "missing.sqlite3"
    output = tmp_path / "snapshot"
    with pytest.raises(ValueError, match="does not exist"):
        backup(db, output)
    assert not db.exists()
    assert not output.exists()


def test_cli_backup_verify_restore(tmp_path: Path) -> None:
    db = tmp_path / "live.sqlite3"
    service = RunService(RunDatabase(db))
    ref = service.create("cli rehearsal")
    script = Path(__file__).resolve().parents[2] / "scripts" / "maintenance" / "backup_runs.py"

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", str(script), *args],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )

    snapshot = tmp_path / "snapshot"
    recovery = tmp_path / "recovery"
    assert run("backup", "--db", str(db), "--output-dir", str(snapshot)).returncode == 0
    assert run("verify", "--backup-dir", str(snapshot)).returncode == 0
    assert run("restore", "--backup-dir", str(snapshot), "--output-dir", str(recovery)).returncode == 0
    assert RunService(RunDatabase(recovery / DATABASE_NAME)).get(ref.run_id)["query"] == "cli rehearsal"
    assert run("restore", "--backup-dir", str(snapshot), "--output-dir", str(recovery)).returncode != 0


def test_online_backup_restores_created_run_and_events(tmp_path: Path) -> None:
    db = tmp_path / "live.sqlite3"
    service = RunService(RunDatabase(db))
    first = service.create("visit Kyoto", idempotency_key="once")
    with sqlite3.connect(db) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        second = service.create("visit Osaka")
        assert service.request_cancel(first.run_id)
        assert service.list_events(first.run_id)[-1]["payload"] == {"status": "cancelled"}
        saved = backup(db, tmp_path / "snapshot")
        assert verify(tmp_path / "snapshot") == saved
        assert saved["size_bytes"] == (tmp_path / "snapshot" / DATABASE_NAME).stat().st_size
        service.create("created after snapshot")

    restored = restore(tmp_path / "snapshot", tmp_path / "recovery")
    assert restored == tmp_path / "recovery" / DATABASE_NAME
    recovered = RunService(RunDatabase(restored))
    assert recovered.get(first.run_id)["status"] == "cancelled"
    assert recovered.get(second.run_id)["query"] == "visit Osaka"
    assert [event["seq"] for event in recovered.list_events(first.run_id)] == [1, 2]
    with recovered.db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 2
    with service.db.transaction() as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 3


def test_refuses_overwrite_and_preserves_existing_files(tmp_path: Path) -> None:
    db = tmp_path / "live.sqlite3"
    service = RunService(RunDatabase(db))
    run = service.create("existing")
    snapshot = tmp_path / "snapshot"
    backup(db, snapshot)
    with pytest.raises(FileExistsError):
        backup(db, snapshot)
    with pytest.raises(FileExistsError):
        restore(snapshot, db.parent)
    recovery = tmp_path / "recovery"
    restore(snapshot, recovery)
    with pytest.raises(FileExistsError):
        restore(snapshot, recovery)
    assert service.get(run.run_id)["query"] == "existing"
    assert (recovery / DATABASE_NAME).is_file()


def test_tampered_backup_is_rejected_before_creating_restore_dir(tmp_path: Path) -> None:
    db = tmp_path / "live.sqlite3"
    RunService(RunDatabase(db)).create("existing")
    snapshot = tmp_path / "snapshot"
    backup(db, snapshot)
    image = snapshot / DATABASE_NAME
    with image.open("r+b") as file:
        file.seek(2048)
        file.write(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        restore(snapshot, tmp_path / "recovery")
    assert not (tmp_path / "recovery").exists()


def test_manifest_cannot_redirect_restored_file(tmp_path: Path) -> None:
    db = tmp_path / "live.sqlite3"
    RunDatabase(db)
    snapshot = tmp_path / "snapshot"
    backup(db, snapshot)
    manifest = json.loads((snapshot / MANIFEST_NAME).read_text(encoding="utf-8"))
    manifest["database"] = "../live.sqlite3"
    (snapshot / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid backup manifest"):
        restore(snapshot, tmp_path / "recovery")
    assert db.is_file()


def test_project_backup_round_trip_preserves_data_and_excludes_browser_profile(tmp_path: Path) -> None:
    root = tmp_path / "project"
    runs = root / "runs"
    artifacts = root / "artifacts"
    data = root / "data"
    runs.mkdir(parents=True)
    artifacts.mkdir()
    data.mkdir()

    live_runs = RunService(RunDatabase(data / "run_jobs.db"))
    first = live_runs.create("杭州周末", idempotency_key="first")
    live_runs.request_cancel(first.run_id)
    live_runs.create("上海三日")
    with sqlite3.connect(data / "memory.db") as conn:
        conn.execute("CREATE TABLE memories (value TEXT)")
        conn.execute("INSERT INTO memories VALUES ('preference')")
    with sqlite3.connect(runs / "history_visibility.db") as conn:
        conn.execute("CREATE TABLE hidden_sessions (user_id TEXT, session_id TEXT, batch_id TEXT)")
        conn.execute("INSERT INTO hidden_sessions VALUES ('local', 'session-1', 'batch-1')")
    with sqlite3.connect(runs / "trip_workspace.db") as conn:
        conn.execute("CREATE TABLE trip_workspace (run_id TEXT, revision INTEGER, document TEXT, updated_at TEXT)")
        conn.execute("INSERT INTO trip_workspace VALUES ('run-1', 2, '{\"notes\":\"备注\",\"expenses\":[{\"label\":\"火车\",\"amount_cents\":5000}]}', 'now')")
    (runs / "run-1.jsonl").write_text(
        '{"event":"run_start","run_id":"run-1"}\n', encoding="utf-8"
    )
    (runs / "run-1.messages.json").write_text(
        '[{"content":"artifact://artifacts/evidence.txt"}]', encoding="utf-8"
    )
    (runs / "run-1.itinerary.json").write_text('{"answer":"旅程"}', encoding="utf-8")
    (runs / "revisions" / "run-1").mkdir(parents=True)
    (runs / "revisions" / "run-1" / "revision.json").write_text(
        '{"before":{"answer":"旧行程"},"after":{"answer":"旅程"}}', encoding="utf-8"
    )
    (artifacts / "evidence.txt").write_text("路线证据", encoding="utf-8")
    profile = artifacts / "rednote-appdata"
    profile.mkdir()
    (profile / "cookies.json").write_text("private", encoding="utf-8")
    edge_profile = artifacts / "rednote-browser" / "Default"
    edge_profile.mkdir(parents=True)
    (edge_profile / "Cookies").write_text("private-browser-state", encoding="utf-8")
    (artifacts / "rednote-browser.lock").write_text("private-lock-state", encoding="utf-8")

    snapshot = tmp_path / "snapshot"
    backup_project(root, snapshot)
    manifest = verify_project(snapshot)
    assert (snapshot / PROJECT_MANIFEST).is_file()
    assert any(row["path"] == "runs/history_visibility.db" and row["sqlite"] for row in manifest["files"])
    assert not (snapshot / "artifacts/rednote-appdata/cookies.json").exists()
    assert not (snapshot / "artifacts/rednote-browser").exists()
    assert not (snapshot / "artifacts/rednote-browser.lock").exists()

    restored_root = tmp_path / "restored"
    restore_project(snapshot, restored_root)
    assert verify_project(restored_root) == manifest
    recovered = RunService(RunDatabase(restored_root / "data/run_jobs.db"))
    assert recovered.get(first.run_id)["query"] == "杭州周末"
    assert recovered.get(first.run_id)["status"] == "cancelled"
    with sqlite3.connect(restored_root / "runs/history_visibility.db") as conn:
        assert conn.execute("SELECT session_id FROM hidden_sessions").fetchone()[0] == "session-1"
    with sqlite3.connect(restored_root / "runs/trip_workspace.db") as conn:
        workspace = json.loads(conn.execute("SELECT document FROM trip_workspace").fetchone()[0])
        assert workspace["notes"] == "备注"
        assert workspace["expenses"][0]["amount_cents"] == 5000
    assert "artifact://artifacts/evidence.txt" in (restored_root / "runs/run-1.messages.json").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        restore_project(snapshot, restored_root)


def test_project_restore_rejects_tampering_before_creating_output(tmp_path: Path) -> None:
    root = tmp_path / "project"
    (root / "runs").mkdir(parents=True)
    (root / "artifacts").mkdir()
    (root / "runs/trace.jsonl").write_text("trace", encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    backup_project(root, snapshot)
    (snapshot / "runs/trace.jsonl").write_text("changed", encoding="utf-8")
    destination = tmp_path / "recovery"
    with pytest.raises(ValueError, match="size mismatch|SHA-256 mismatch"):
        restore_project(snapshot, destination)
    assert not destination.exists()


def test_project_restore_rejects_manifest_path_traversal(tmp_path: Path) -> None:
    root = tmp_path / "project"
    (root / "runs").mkdir(parents=True)
    (root / "artifacts").mkdir()
    (root / "runs/trace.jsonl").write_text("trace", encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    backup_project(root, snapshot)
    manifest = json.loads((snapshot / PROJECT_MANIFEST).read_text(encoding="utf-8"))
    manifest["files"][0]["path"] = "../outside"
    (snapshot / PROJECT_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe project backup path"):
        restore_project(snapshot, tmp_path / "recovery")
    assert not (tmp_path / "recovery").exists()


def test_project_backup_rejects_unresolved_artifact_reference(tmp_path: Path) -> None:
    root = tmp_path / "project"
    (root / "runs").mkdir(parents=True)
    (root / "artifacts").mkdir()
    (root / "runs/run.messages.json").write_text(
        '[{"content":"artifact://artifacts/missing.txt"}]', encoding="utf-8"
    )
    snapshot = tmp_path / "snapshot"
    with pytest.raises(ValueError, match="references missing artifacts"):
        backup_project(root, snapshot)
    assert not snapshot.exists()


@pytest.mark.asyncio
async def test_restored_project_supports_history_detail_export_and_version_restore(tmp_path: Path) -> None:
    root = tmp_path / "project"
    runs = root / "runs"
    artifacts = root / "artifacts"
    runs.mkdir(parents=True)
    artifacts.mkdir()
    trace = Trace(run_id="research-test", trace_dir=str(runs))
    trace.event("run_start", query="杭州旅行", session_id="session-test")
    trace.event("run_end", status="submitted")
    trace.close()
    second_trace = Trace(run_id="second-trip", trace_dir=str(runs))
    second_trace.event("run_start", query="上海三日", session_id="session-second")
    second_trace.event("run_end", status="submitted")
    second_trace.close()
    before = {"answer": "旧版行程", "destination": "杭州", "days": [], "transport": []}
    after = {"answer": "新版行程", "destination": "杭州", "days": [], "transport": []}
    (runs / "research-test.itinerary.json").write_text(json.dumps(after, ensure_ascii=False), encoding="utf-8")
    (runs / "research-test.messages.json").write_text("[]", encoding="utf-8")
    revision_id = "a" * 32
    (runs / "revisions/research-test").mkdir(parents=True)
    proposal = {
        "id": revision_id,
        "base_revision": itinerary_revision(after),
        "created_at": "2026-10-22T00:00:00+00:00",
        "before": before,
        "after": after,
        "changes": [],
        "notes": [],
        "before_messages": [],
        "messages": [],
    }
    (runs / "revisions/research-test" / f"{revision_id}.json").write_text(
        json.dumps(proposal, ensure_ascii=False), encoding="utf-8"
    )

    snapshot = tmp_path / "snapshot"
    script = Path(__file__).resolve().parents[2] / "scripts" / "maintenance" / "backup_runs.py"

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-B", str(script), *args],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )

    assert run(
        "backup-project", "--project-root", str(root), "--output-dir", str(snapshot)
    ).returncode == 0
    assert run("verify-project", "--backup-dir", str(snapshot)).returncode == 0
    restored_root = tmp_path / "restored"
    assert run(
        "restore-project", "--backup-dir", str(snapshot), "--output-dir", str(restored_root)
    ).returncode == 0
    app = create_app(trace_dir=restored_root / "runs", memory_factory=lambda: None)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            listed = (await client.get("/api/runs")).json()["runs"]
            assert {row["run_id"] for row in listed} >= {"research-test", "second-trip"}
            assert (await client.get("/api/runs/research-test")).status_code == 200
            detail = await client.get("/api/runs/research-test/itinerary")
            assert detail.status_code == 200 and detail.json()["answer"] == "新版行程"
            exported = await client.get("/api/runs/research-test/export/markdown")
            assert exported.status_code == 200 and "新版行程" in exported.text
            versions = await client.post("/api/runs/research-test/research", json={"action": "versions"})
            assert versions.status_code == 200 and versions.json()["versions"][0]["id"] == revision_id
            restored = await client.post("/api/runs/research-test/research", json={
                "action": "restore", "proposal_id": revision_id,
                "base_revision": itinerary_revision(after),
            })
            assert restored.status_code == 200
            assert restored.json()["itinerary"]["answer"] == "旧版行程"
    finally:
        await app.state.run_manager.shutdown()


def _prepared_login(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    cache = tmp_path / "npm-cache"
    modules = cache / "_npx" / "test-cache" / "node_modules"
    package = modules / "rednote-mcp"
    (package / "dist").mkdir(parents=True)
    (modules / "playwright").mkdir()
    (package / "package.json").write_text(
        json.dumps({"name": "rednote-mcp", "version": "0.2.3"}),
        encoding="utf-8",
    )
    (package / "dist" / "auth").mkdir(parents=True)
    (package / "dist" / "auth" / "cookieManager.js").write_text("", encoding="utf-8")
    runner = Path(__file__).resolve().parents[2] / "scripts" / "rednote" / "rednote_login.cjs"
    assert runner.is_file()
    edge = tmp_path / "msedge.exe"
    edge.write_bytes(b"test executable placeholder")

    repository = Path(__file__).resolve().parents[2]
    script = repository / "scripts" / "login_rednote.ps1"
    return script, edge, {**os.environ, "NPM_CONFIG_CACHE": str(cache), "USERPROFILE": str(tmp_path)}


@pytest.mark.skipif(shutil.which("pwsh") is None, reason="PowerShell 7 is required")
def test_rednote_login_check_only_uses_pinned_cached_package(tmp_path: Path) -> None:
    script, edge, environment = _prepared_login(tmp_path)
    result = subprocess.run(
        [
            shutil.which("pwsh") or "pwsh",
            "-NoProfile",
            "-File",
            str(script),
            "-CheckOnly",
            "-EdgeExecutablePath",
            str(edge),
        ],
        cwd=script.parent.parent,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=20,
    )

    assert result.returncode == 0, result.stderr
    assert "rednote-mcp@0.2.3" in result.stdout
    assert "RedNote 桌面状态：" in result.stdout
    assert "当前登录用户的一次性计划任务" in result.stdout
    assert "Cookie" not in result.stdout
    assert not (tmp_path / ".mcp" / "rednote" / "cookies.json").exists()


def test_rednote_login_uses_one_interactive_task_for_isolated_desktop() -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "login_rednote.ps1"
    source = script.read_text(encoding="utf-8")

    assert "Get-ScheduledTask -TaskName $loginTaskName" in source
    assert "New-ScheduledTaskPrincipal -UserId $currentUser -LogonType Interactive" in source
    assert "New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew" in source
    assert "-InteractiveWorker" in source
    assert "已有小红书登录任务正在启动或等待确认" in source
    assert "Unregister-ScheduledTask -TaskName $loginTaskName" in source


PRIVATE_USER = "personal-owner"


@pytest.mark.parametrize("content,category", [
    (f"C:/Users/{PRIVATE_USER}/private.txt", "personal-home-path"),
    (f"C:\\Users\\{PRIVATE_USER}\\private.txt", "personal-home-path"),
    ("private-device.private-tailnet" + ".ts.net", "private-tailnet-domain"),
    ("ghp_" + "a" * 36, "credential-shaped-value"),
])
def test_private_values_are_reported_by_location_without_echoing_them(content, category):
    findings = scan_text("sample.txt", content)
    assert [row.category for row in findings] == [category]
    report = json.dumps([asdict(row) for row in findings])
    assert content not in report


@pytest.mark.parametrize("content", [
    "C:/Users/example/private.txt",
    "workstation.ts.net",
    "fixture@example.com 13800138000",
    "sk-synthetic-" + "a" * 30,
])
def test_synthetic_security_examples_remain_usable(content):
    assert scan_text("test_security.py", content) == []


def test_ignored_runtime_data_is_not_scanned(tmp_path):
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text(".env\nruns/\n", encoding="utf-8")
    (tmp_path / ".env").write_text("sk-" + "a" * 40, encoding="utf-8")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs/private.txt").write_text(
        f"C:/Users/{PRIVATE_USER}/private.txt", encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("Public project description", encoding="utf-8")
    checked, findings = scan_working_tree(tmp_path)
    assert checked == 1
    assert findings == []
def test_document_policy_keeps_only_root_readme_and_judge_data_public(tmp_path):
    import subprocess
    from pathlib import Path

    rules = Path(__file__).resolve().parents[2] / ".gitignore"
    (tmp_path / ".gitignore").write_text(rules.read_text(encoding="utf-8"), encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    paths = ["README.md", "docs/SETUP.md", "plans/README.md", "plans/baseline.json",
             "eval/judge_rubrics/quality.md", ".env.example"]
    result = subprocess.run(["git", "check-ignore", "--no-index", "-z", "--stdin"], cwd=tmp_path,
                            input=("\0".join(paths) + "\0").encode("utf-8"), capture_output=True, check=False)
    assert result.returncode == 0
    assert set(result.stdout.decode("utf-8").strip("\0").split("\0")) == {"docs/SETUP.md", "plans/README.md", "plans/baseline.json"}
