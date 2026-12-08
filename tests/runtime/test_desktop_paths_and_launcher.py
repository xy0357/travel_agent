"""Unit tests for runtime path resolution and Windows desktop launcher behavior."""

from __future__ import annotations

import logging
import os
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from agent import paths
from desktop import launcher
from scripts.maintenance.check_refactor_consistency import module_symbols


@pytest.fixture(autouse=True)
def _restore_desktop_env():
    saved_auth = os.environ.get("AGENT_AUTH_MODE")
    saved_desktop = os.environ.get("TRAVEL_AGENT_DESKTOP")
    try:
        yield
    finally:
        if saved_auth is None:
            os.environ.pop("AGENT_AUTH_MODE", None)
        else:
            os.environ["AGENT_AUTH_MODE"] = saved_auth
        if saved_desktop is None:
            os.environ.pop("TRAVEL_AGENT_DESKTOP", None)
        else:
            os.environ["TRAVEL_AGENT_DESKTOP"] = saved_desktop


def test_is_frozen_reflects_sys_frozen(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert paths.is_frozen() is False
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert paths.is_frozen() is True


def test_resource_root_resolution(monkeypatch, tmp_path):
    custom_root = tmp_path / "custom-res"
    custom_root.mkdir()
    monkeypatch.setenv("TRAVEL_AGENT_RESOURCE_ROOT", str(custom_root))
    assert paths.resource_root() == custom_root.resolve()

    monkeypatch.delenv("TRAVEL_AGENT_RESOURCE_ROOT", raising=False)
    meipass = tmp_path / "meipass"
    meipass.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass), raising=False)
    assert paths.resource_root() == meipass.resolve()

    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    fake_exe = tmp_path / "bundle" / "TravelAgent.exe"
    fake_exe.parent.mkdir()
    monkeypatch.setattr(sys, "executable", str(fake_exe))
    assert paths.resource_root() == fake_exe.parent.resolve()

    monkeypatch.delattr(sys, "frozen", raising=False)
    assert paths.resource_root() == Path(paths.__file__).resolve().parents[1]


def test_data_root_resolution_for_env_portable_and_localappdata(monkeypatch, tmp_path):
    env_dir = tmp_path / "env-data"
    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(env_dir))
    assert paths.data_root() == env_dir.resolve()

    monkeypatch.delenv("TRAVEL_AGENT_DATA_ROOT", raising=False)
    monkeypatch.delenv("TRAVEL_AGENT_RESOURCE_ROOT", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    exe_dir = tmp_path / "app"
    exe_dir.mkdir()
    fake_exe = exe_dir / "TravelAgent.exe"
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    local_appdata = tmp_path / "localappdata"
    monkeypatch.setenv("LOCALAPPDATA", str(local_appdata))
    assert paths.data_root() == local_appdata / "TravelAgent"

    (exe_dir / ".portable").write_text("", encoding="utf-8")
    assert paths.data_root() == exe_dir.resolve()

    (exe_dir / ".portable").unlink()
    monkeypatch.setenv("LOCALAPPDATA", "")
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    assert paths.data_root() == fake_home / "TravelAgent"

    monkeypatch.delattr(sys, "frozen", raising=False)
    assert paths.data_root() == paths.resource_root()


def test_env_and_user_settings_paths(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENT_AUTH_MODE", raising=False)
    monkeypatch.delenv("TRAVEL_AGENT_DESKTOP", raising=False)
    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(tmp_path))
    assert paths.env_file_path() == tmp_path.resolve() / ".env"
    assert paths.user_settings_path() == tmp_path.resolve() / "data" / "user_settings.json"


def test_bind_port_binds_listening_loopback_socket():
    sock, port = launcher._bind_port(0)
    try:
        assert port > 0
        assert sock.getsockname() == ("127.0.0.1", port)
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) == 1
    finally:
        sock.close()


def test_app_browser_args_isolates_user_data_dir(tmp_path):
    args = launcher._app_browser_args("msedge.exe", "http://127.0.0.1:43210", tmp_path)
    profile_arg = next((item for item in args if item.startswith("--user-data-dir=")), "")
    profile_path = Path(profile_arg.split("=", 1)[1])
    try:
        assert not str(profile_path).startswith(str(tmp_path / "data" / "browser-shell"))
        assert profile_path.is_dir()
        assert args[0] == "msedge.exe"
        assert "--app=http://127.0.0.1:43210" in args
        assert "--inprivate" in args
        assert "--bwsi" in args
        assert "--disable-sync" in args
        assert "--disable-extensions" in args
        assert any("msImplicitSignIn" in item for item in args)
    finally:
        import shutil

        shutil.rmtree(profile_path, ignore_errors=True)

    explicit = tmp_path / "explicit-profile"
    chrome_args = launcher._app_browser_args("chrome.exe", "http://127.0.0.1:43210", profile_dir=explicit)
    assert "--incognito" in chrome_args
    assert "--bwsi" in chrome_args
    assert f"--user-data-dir={explicit}" in chrome_args


def test_desktop_log_sanitizer_redacts_windows_user_paths(tmp_path):
    data_dir = tmp_path / "portable-bundle"
    sample = r"Failed to resolve Python.Runtime.Loader.Initialize from C:\Users\alice\Desktop\TravelAgent\_internal\pythonnet\runtime\Python.Runtime.dll"
    sanitized = launcher._sanitize_log_text(sample, data_root_dir=data_dir)
    assert "alice" not in sanitized
    assert "<USER_HOME>" in sanitized

    sanitized_root = launcher._sanitize_log_text(f"err in {data_dir / '_internal' / 'x.dll'}", data_root_dir=data_dir)
    assert str(data_dir) not in sanitized_root
    assert "<DATA_ROOT>" in sanitized_root

    log_file = tmp_path / "data" / "desktop.log"
    formatter = launcher._SanitizingFormatter("%(message)s", data_root_dir=data_dir)
    record = logging.LogRecord("test", logging.INFO, __file__, 1, sample, (), None)
    assert "alice" not in formatter.format(record)
    assert "<USER_HOME>" in formatter.format(record)
    assert not (tmp_path / "data" / "browser-shell").exists()
    assert not log_file.exists()


def test_desktop_exe_config_bundled_for_motw_assemblies():
    cfg_text = Path("desktop/TravelAgent.exe.config").read_text(encoding="utf-8")
    assert '<loadFromRemoteSources enabled="true"' in cfg_text
    ps_text = Path("scripts/build_desktop.ps1").read_text(encoding="utf-8")
    assert "TravelAgent.exe.config" in ps_text


def test_wait_for_health_exits_immediately_when_server_thread_dies():
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    started = time.monotonic()
    assert launcher._wait_for_health("http://127.0.0.1:1", timeout_s=10.0, server_thread=dead) is False
    assert (time.monotonic() - started) < 1.0


def test_run_startup_check_logs_and_handles_missing_streams(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=launcher.log.name)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    monkeypatch.setattr(httpx, "get", lambda url, **_kwargs: SimpleNamespace(status_code=200))
    assert launcher._run_startup_check("http://127.0.0.1:8000") == 0
    assert "Desktop startup check PASSED" in caplog.text

    caplog.clear()

    def failing_get(url: str, **_kwargs):
        return SimpleNamespace(status_code=503 if url.endswith("/api/settings") else 200)

    monkeypatch.setattr(httpx, "get", failing_get)
    assert launcher._run_startup_check("http://127.0.0.1:8000") == 1
    assert "STARTUP CHECK FAILED: /api/settings -> HTTP 503" in caplog.text


def test_main_check_startup_skips_mutex_and_passes_bound_socket(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENT_AUTH_MODE", raising=False)
    monkeypatch.delenv("TRAVEL_AGENT_DESKTOP", raising=False)
    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(tmp_path))

    def fail_if_mutex_called(*_args, **_kwargs):
        raise AssertionError("single-instance mutex must be skipped for --check-startup")

    monkeypatch.setattr(launcher, "_acquire_single_instance_mutex", fail_if_mutex_called)

    mini_app = Starlette(
        routes=[
            Route("/api/health", lambda _r: JSONResponse({"ok": True})),
            Route("/api/settings", lambda _r: JSONResponse({"ok": True})),
            Route("/api/models", lambda _r: JSONResponse({"ok": True})),
            Route("/", lambda _r: JSONResponse({"ok": True})),
        ]
    )
    import agent.web.app as web_app

    monkeypatch.setattr(web_app, "create_app", lambda **_kwargs: mini_app)

    seen_sockets: list[list[socket.socket] | None] = []
    orig_run = uvicorn.Server.run

    def spy_run(self, sockets=None):
        seen_sockets.append(sockets)
        return orig_run(self, sockets=sockets)

    monkeypatch.setattr(uvicorn.Server, "run", spy_run)
    assert launcher.main(["--check-startup"]) == 0
    assert len(seen_sockets) == 1
    assert seen_sockets[0] is not None and len(seen_sockets[0]) == 1


def test_main_exits_when_single_instance_mutex_held(monkeypatch, tmp_path):
    monkeypatch.delenv("AGENT_AUTH_MODE", raising=False)
    monkeypatch.delenv("TRAVEL_AGENT_DESKTOP", raising=False)
    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(launcher, "_acquire_single_instance_mutex", lambda *_a, **_kw: (False, None))
    monkeypatch.setattr(launcher, "_bind_port", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not bind")))
    assert launcher.main([]) == 0


def test_check_refactor_consistency_extracts_tuple_assignments():
    symbols = module_symbols("_BROAD_DESTINATIONS, _DOMESTIC_CITIES = _domestic_place_names()\n", "agent.planning.intent")
    assert "_BROAD_DESTINATIONS" in symbols
    assert "_DOMESTIC_CITIES" in symbols


def test_desktop_spec_socket_exclusivity_and_dockerfile_scan(tmp_path, monkeypatch):
    spec_text = Path("desktop/travel_agent.spec").read_text(encoding="utf-8")
    assert 'collect_all("pythonnet")' in spec_text
    assert 'collect_all("clr_loader")' in spec_text

    # Busy --port returns 1 cleanly instead of raising unhandled OSError.
    monkeypatch.delenv("AGENT_AUTH_MODE", raising=False)
    monkeypatch.delenv("TRAVEL_AGENT_DESKTOP", raising=False)
    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(launcher, "_acquire_single_instance_mutex", lambda *_a, **_kw: (True, None))

    def raise_busy(*_a, **_kw):
        raise OSError("address already in use")

    with monkeypatch.context() as mp:
        mp.setattr(launcher, "_bind_port", raise_busy)
        assert launcher.main(["--port", "18080"]) == 1

    # On Windows, _bind_port uses SO_EXCLUSIVEADDRUSE.
    if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock, _port = launcher._bind_port(0)
        try:
            assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE) == 1
        finally:
            sock.close()

    # check_public_tree scans extensionless Dockerfile targets cleanly.
    from scripts.maintenance.check_public_tree import _is_scannable_text_path, scan_text

    assert _is_scannable_text_path(Path("Dockerfile")) is True
    assert _is_scannable_text_path(Path("Dockerfile.prod")) is True
    findings = scan_text("Dockerfile", "ENV MY_SECRET_TOKEN=not-a-placeholder-value-12345\n")  # public-scan: synthetic-fixture
    assert any(f.category == "credential-shaped-value" for f in findings)
