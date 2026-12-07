import asyncio
from types import SimpleNamespace

import httpx
import pytest

from agent.integrations import shared_browser


@pytest.fixture(autouse=True)
def isolated_startup_lock(monkeypatch):
    monkeypatch.setattr(shared_browser, "_startup_lock", asyncio.Lock())


@pytest.mark.asyncio
async def test_parallel_cold_calls_start_one_browser_and_reuse_it(monkeypatch):
    state = {"ready": False, "launches": 0}
    monkeypatch.setattr(shared_browser.sys, "platform", "win32")

    async def ready(endpoint):
        return state["ready"]

    async def spawn(*args, **kwargs):
        state["launches"] += 1
        assert args[-1] == "-Background"
        assert kwargs["env"]["HTTPS_PROXY"] == ""
        process = SimpleNamespace(returncode=None)

        async def wait():
            await asyncio.sleep(0)
            state["ready"] = True
            process.returncode = 0

        process.wait = wait
        return process

    monkeypatch.setattr(shared_browser, "_ready", ready)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert all(await asyncio.gather(*(shared_browser.ensure_shared_browser("http://127.0.0.1:9223") for _ in range(3))))
    assert state["launches"] == 1


@pytest.mark.asyncio
async def test_remote_targets_are_not_probed_and_custom_ports_are_not_launched(monkeypatch):
    probed = []

    async def ready(endpoint):
        probed.append(endpoint)
        return False

    monkeypatch.setattr(shared_browser, "_ready", ready)
    for endpoint in ("https://localhost:9223", "http://example.com:9223", "http://user:pass@localhost:9223"):
        assert not await shared_browser.ensure_shared_browser(endpoint)
    assert probed == []
    assert not await shared_browser.ensure_shared_browser("http://localhost:9333")
    assert probed == ["http://localhost:9333"]


@pytest.mark.asyncio
async def test_version_probe_requires_a_local_debugger_url_and_bypasses_proxy(monkeypatch):
    original_client = httpx.AsyncClient
    websocket = "ws://127.0.0.1:9223/devtools/browser/fixture"

    def client(**kwargs):
        assert kwargs["trust_env"] is False
        return original_client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"webSocketDebuggerUrl": websocket})), **kwargs)

    monkeypatch.setattr(shared_browser.httpx, "AsyncClient", client)
    assert await shared_browser._ready("http://localhost:9223")
    websocket = "ws://external.example/devtools/browser/fixture"
    assert not await shared_browser._ready("http://localhost:9223")


@pytest.mark.asyncio
async def test_cancelled_startup_reaps_the_launcher(monkeypatch):
    started = asyncio.Event()
    process = SimpleNamespace(returncode=None, killed=False)
    monkeypatch.setattr(shared_browser.sys, "platform", "win32")

    async def ready(endpoint):
        return False

    async def wait():
        if process.killed:
            process.returncode = -1
            return
        started.set()
        await asyncio.Event().wait()

    def kill():
        process.killed = True

    async def spawn(*args, **kwargs):
        return process

    process.wait, process.kill = wait, kill
    monkeypatch.setattr(shared_browser, "_ready", ready)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    task = asyncio.create_task(shared_browser.ensure_shared_browser("http://127.0.0.1:9223"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.killed and process.returncode == -1
