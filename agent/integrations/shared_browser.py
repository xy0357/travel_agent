"""Restore the project's dedicated local browser without touching its login data."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from agent.paths import resource_root
from agent.security import safe_subprocess_env

_startup_lock = asyncio.Lock()
_launcher = Path(resource_root()) / "scripts/start_rednote_browser.ps1"


async def _ready(endpoint: str) -> bool:
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
            response = await client.get(endpoint.rstrip("/") + "/json/version")
            response.raise_for_status()
            websocket = urlsplit(response.json().get("webSocketDebuggerUrl", ""))
            target = urlsplit(endpoint)
            return (websocket.scheme == "ws" and websocket.hostname in {"127.0.0.1", "localhost", "::1"}
                    and not websocket.username and not websocket.password and websocket.port == target.port)
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        return False


async def ensure_shared_browser(endpoint: str) -> bool:
    try:
        target = urlsplit(endpoint)
        if (target.scheme != "http" or target.hostname not in {"127.0.0.1", "localhost", "::1"}
                or target.username or target.password or target.query or target.fragment
                or target.path not in {"", "/"}):
            return False
        port = target.port
    except ValueError:
        return False
    if await _ready(endpoint):
        return True
    if sys.platform != "win32" or target.hostname == "::1" or port != 9223 or not _launcher.is_file():
        return False
    async with _startup_lock:
        if await _ready(endpoint):
            return True
        extra_env = {
            key: os.environ[key]
            for key in (
                "TRAVEL_AGENT_DATA_ROOT",
                "REDNOTE_CDP_ENDPOINT",
                "REDNOTE_BROWSER_PATH",
                "REDNOTE_PROFILE_DIR",
                "PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH",
            )
            if key in os.environ
        }
        env = safe_subprocess_env(extra_env, clear_proxy=True)
        process = None
        try:
            process = await asyncio.create_subprocess_exec(
                "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(_launcher), "-Background",
                cwd=str(_launcher.parent.parent), env=env,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            async with asyncio.timeout(30):
                await process.wait()
            return process.returncode == 0 and await _ready(endpoint)
        except (OSError, TimeoutError):
            return False
        finally:
            if process is not None and process.returncode is None:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()
