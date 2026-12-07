"""Tests for desktop/web self-service model and external tool configuration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from starlette.testclient import TestClient

from agent import user_settings
from agent.config import settings
from agent.integrations.flights import flight_configuration
from agent.integrations.mcp import load_server_configs
from agent.llm.router import get_router, reset_router
from agent.web.app import create_app
from agent.web.auth import Principal
from agent.web.capabilities import inspect_capabilities


class _FakeIdentityProvider:
    async def authenticate(self, request):
        return Principal("alice")


@pytest.fixture()
def isolated_user_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings_path = tmp_path / "user_settings.json"
    monkeypatch.setattr(user_settings, "USER_SETTINGS_PATH_OVERRIDE", settings_path)
    yield settings_path
    user_settings.USER_SETTINGS_PATH_OVERRIDE = None
    user_settings.apply_user_settings({})
    reset_router()


def test_private_settings_get_and_custom_llm_hot_reload(
    tmp_path: Path, isolated_user_settings: Path, monkeypatch: pytest.MonkeyPatch,
):
    secret_a = "example-token"
    app = create_app(trace_dir=tmp_path / "runs", auth_mode="private")
    with TestClient(app) as client:
        res = client.get("/api/settings")
        assert res.status_code == 200
        body = res.json()
        assert body["editable"] is True
        assert [p["id"] for p in body["llm"]["profiles"]] == [
            "ollama-qwen3.5-4b", "openai-gpt", "deepseek-chat", "glm-4.7-flash",
        ]

        # Add a custom OpenAI-compatible model and set it as default.
        updated_profiles = [
            *body["llm"]["profiles"],
            {
                "id": "my-custom-qwen",
                "label": "自定义 Qwen 云端",
                "provider": "openai_compat",
                "model": "qwen-plus",
                "base_url": "https://dashscope.example.invalid/compatible-mode/v1",
                "enabled": True,
                "api_key": secret_a,
            },
        ]
        put_res = client.put(
            "/api/settings",
            json={
                "llm": {
                    "default_profile": "my-custom-qwen",
                    "fallback_enabled": False,
                    "profiles": updated_profiles,
                }
            },
        )
        assert put_res.status_code == 200
        put_body = put_res.json()
        assert put_body["default_profile"] == "my-custom-qwen"
        custom_view = next(
            row for row in put_body["settings"]["llm"]["profiles"] if row["id"] == "my-custom-qwen"
        )
        assert custom_view["api_key_configured"] is True
        assert custom_view["configured"] is True
        assert secret_a not in json.dumps(put_body)

        # GET /api/models reflects the newly added profile without restart.
        models_res = client.get("/api/models")
        assert models_res.status_code == 200
        assert models_res.json()["default_profile"] == "my-custom-qwen"
        assert any(row["id"] == "my-custom-qwen" and row["configured"] for row in models_res.json()["models"])

        # Re-saving without api_key preserves the previously saved key.
        save_without_key = client.put(
            "/api/settings",
            json={
                "llm": {
                    "default_profile": "my-custom-qwen",
                    "profiles": [
                        row for row in put_body["settings"]["llm"]["profiles"]
                    ],
                }
            },
        )
        assert save_without_key.status_code == 200
        router = get_router()
        assert router._credentials(router.profiles["my-custom-qwen"]) == (
            "https://dashscope.example.invalid/compatible-mode/v1",
            secret_a,
        )

        # Explicitly clearing the key removes stored key.
        clear_res = client.put(
            "/api/settings",
            json={
                "llm": {
                    "profiles": [
                        {
                            "id": row["id"],
                            "label": row["label"],
                            "provider": row["provider"],
                            "model": row["model"],
                            "base_url": row["base_url"],
                            "enabled": row["enabled"],
                            **({"clear_api_key": True} if row["id"] == "my-custom-qwen" else {}),
                        }
                        for row in put_body["settings"]["llm"]["profiles"]
                    ]
                }
            },
        )
        assert clear_res.status_code == 200
        cleared_row = next(
            row for row in clear_res.json()["settings"]["llm"]["profiles"]
            if row["id"] == "my-custom-qwen"
        )
        assert cleared_row["api_key_configured"] is False
        assert cleared_row["configured"] is False


def test_settings_reject_stale_revision_without_overwriting_the_new_model(
    tmp_path: Path, isolated_user_settings: Path,
):
    app = create_app(trace_dir=tmp_path / "runs", auth_mode="private")
    with TestClient(app) as client:
        window_a = client.get("/api/settings").json()
        window_b = client.get("/api/settings").json()
        profiles = window_a["llm"]["profiles"]
        profiles[0]["label"] = "第一个窗口"
        first_save = client.put("/api/settings", json={
            "revision": window_a["revision"],
            "llm": {"profiles": profiles},
        })
        assert first_save.status_code == 200, first_save.json()
        assert first_save.json()["tools_activation"] == "ready"
        new_revision = first_save.json()["settings"]["revision"]
        assert new_revision != window_b["revision"]

        weather_enabled = window_b["tools"]["open_meteo"]["enabled"]
        stale_save = client.put("/api/settings", json={
            "revision": window_b["revision"],
            "llm": {"profiles": window_b["llm"]["profiles"]},
            "tools": {"open_meteo": {"enabled": not weather_enabled}},
        })
        assert stale_save.status_code == 409, stale_save.json()
        assert stale_save.json()["error"]["code"] == "SETTINGS_CONFLICT"

        current = client.get("/api/settings").json()
        assert current["revision"] == new_revision
        assert current["llm"]["profiles"][0]["label"] == "第一个窗口"
        assert current["tools"]["open_meteo"]["enabled"] is weather_enabled


@pytest.mark.asyncio
async def test_settings_reports_tool_activation_after_active_borrows(
    tmp_path: Path, isolated_user_settings: Path,
):
    observed: list[bool] = []

    def factory():
        observed.append("open_meteo" not in settings.disabled_mcp_servers.split(","))
        return object()

    app = create_app(trace_dir=tmp_path / "runs", auth_mode="private", registry_factory=factory)
    manager = app.state.run_manager
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        before = (await client.get("/api/settings")).json()
        weather_enabled = before["tools"]["open_meteo"]["enabled"]
        async with manager.borrow_registry() as registry_before:
            saved = await client.put("/api/settings", json={
                "revision": before["revision"],
                "tools": {"open_meteo": {"enabled": not weather_enabled}},
            })
            assert saved.status_code == 200, saved.json()
            assert saved.json()["tools_activation"] == "deferred"
            async with manager.borrow_registry() as during:
                assert during is registry_before
        async with manager.borrow_registry() as after:
            assert after is not registry_before
        assert observed == [weather_enabled, not weather_enabled]


@pytest.mark.asyncio
async def test_external_tool_toggles_and_credentials_hot_reload(
    tmp_path: Path, isolated_user_settings: Path,
):
    app = create_app(trace_dir=tmp_path / "runs", auth_mode="private")
    with TestClient(app) as client:
        # Disable rail & amap & guide_search & amadeus, enable rollinggo with custom URL + key.
        res = client.put(
            "/api/settings",
            json={
                "tools": {
                    "amap": {"enabled": False, "api_key": "example-token"},
                    "guide_search": {"enabled": False},
                    "flyai": {"enabled": False},
                    "amadeus": {"enabled": False, "environment": "test"},
                    "open_meteo": {"enabled": True, "api_url": "https://weather.example.invalid"},
                    "rail": {"enabled": False},
                    "osm": {"enabled": False},
                    "rednote": {"enabled": False},
                    "rollinggo": {
                        "enabled": True,
                        "url": "https://rollinggo.example.invalid/mcp",
                        "api_key": "example-token",
                    },
                    "diandian": {"enabled": False},
                }
            },
        )
        assert res.status_code == 200
        assert "example-token" not in res.text
        assert settings.amap_enabled is False
        assert settings.guide_search_enabled is False
        assert settings.flyai_enabled is False
        assert settings.amadeus_enabled is False
        assert flight_configuration()["status"] == "disabled"

        configs = {cfg.alias: cfg for cfg in load_server_configs()}
        assert "rail" not in configs
        assert "osm" not in configs
        assert "rednote" not in configs
        assert "open_meteo" in configs
        assert configs["open_meteo"].env.get("OPEN_METEO_API_URL") == "https://weather.example.invalid"
        assert "rollinggo" in configs
        assert configs["rollinggo"].url == "https://rollinggo.example.invalid/mcp"
        assert configs["rollinggo"].headers.get("Authorization") == "Bearer example-token"

        # map_config disables amap preview/js when user turned amap off even if key is stored.
        map_res = client.get("/api/maps/config")
        assert map_res.status_code == 200
        assert map_res.json()["preview_available"] is False
        assert map_res.json()["js_available"] is False

        caps = await inspect_capabilities(registry_ready=False)
        by_id = {row["id"]: row for row in caps["modules"]}
        assert by_id["amap"]["status"] == "unavailable"
        assert by_id["amap"]["details"].get("disabled_by_user") is True
        assert by_id["rail"]["status"] == "unavailable"
        assert by_id["rail"]["details"].get("disabled_by_user") is True


def test_settings_endpoints_reject_public_mode_and_invalid_urls(
    tmp_path: Path, isolated_user_settings: Path,
):
    from agent.runtime.service import RunService
    from agent.storage.db import RunDatabase

    pub_app = create_app(
        trace_dir=tmp_path / "pub_runs",
        auth_mode="public",
        identity_provider=_FakeIdentityProvider(),
        run_service=RunService(RunDatabase(tmp_path / "pub.db")),
    )
    with TestClient(pub_app) as pub_client:
        assert pub_client.get("/api/settings").status_code == 403
        assert pub_client.put("/api/settings", json={}).status_code == 403
        assert pub_client.post("/api/settings/test-llm", json={}).status_code == 403

    priv_app = create_app(trace_dir=tmp_path / "priv_runs", auth_mode="private")
    with TestClient(priv_app) as priv_client:
        bad = priv_client.put(
            "/api/settings",
            json={
                "tools": {
                    "rollinggo": {"enabled": True, "url": "file:///etc/passwd"},
                }
            },
        )
        assert bad.status_code == 400


def test_llm_connection_probe_handles_success_and_auth_error_without_secret_echo(
    tmp_path: Path, isolated_user_settings: Path, monkeypatch: pytest.MonkeyPatch,
):
    class FakeResponse:
        def __init__(self, status_code: int, body: dict | None = None):
            self.status_code = status_code
            self._body = body or {}

        def json(self):
            return self._body

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=self)

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, headers=None):
            if url.endswith("/models"):
                auth = (headers or {}).get("Authorization", "")
                if auth == "Bearer example-token":
                    return FakeResponse(200, {"data": []})
                return FakeResponse(401, {})
            return FakeResponse(200, {"models": [{"name": "qwen3.5:4b-64k"}]})

        async def post(self, url, **kwargs):
            return FakeResponse(200, {})

    monkeypatch.setattr(user_settings.httpx, "AsyncClient", FakeClient)

    app = create_app(trace_dir=tmp_path / "runs", auth_mode="private")
    with TestClient(app) as client:
        ok_res = client.post(
            "/api/settings/test-llm",
            json={
                "provider": "openai_compat",
                "base_url": "https://api.example.invalid/v1",
                "model": "gpt-demo",
                "api_key": "example-token",
            },
        )
        assert ok_res.status_code == 200
        assert ok_res.json()["ok"] is True
        assert "example-token" not in ok_res.text

        bad_res = client.post(
            "/api/settings/test-llm",
            json={
                "provider": "openai_compat",
                "base_url": "https://api.example.invalid/v1",
                "model": "gpt-demo",
                "api_key": "example-wrong-key",
            },
        )
        assert bad_res.status_code == 200
        assert bad_res.json()["ok"] is False
        assert "401" in bad_res.json()["message"]
        assert "example-wrong-key" not in bad_res.text

        ollama_res = client.post(
            "/api/settings/test-llm",
            json={
                "provider": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "qwen3.5:4b-64k",
            },
        )
        assert ollama_res.status_code == 200
        assert ollama_res.json()["ok"] is True
        assert ollama_res.json()["model_found"] is True


def test_origin_change_strips_inherited_keys_in_update_and_probe(
    tmp_path: Path, isolated_user_settings: Path, monkeypatch: pytest.MonkeyPatch,
):
    seen_auth: list[str] = []
    seen_trust_env: list[bool | None] = []

    class FakeResponse:
        def __init__(self, status_code: int, body: dict | None = None):
            self.status_code = status_code
            self._body = body or {}

        def json(self):
            return self._body

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=self)

    class FakeClient:
        def __init__(self, *args, **kwargs):
            seen_trust_env.append(kwargs.get("trust_env"))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, headers=None):
            seen_auth.append((headers or {}).get("Authorization", ""))
            return FakeResponse(200, {"data": []})

    monkeypatch.setattr(user_settings.httpx, "AsyncClient", FakeClient)

    app = create_app(trace_dir=tmp_path / "runs", auth_mode="private")
    with TestClient(app) as client:
        base_profiles = client.get("/api/settings").json()["llm"]["profiles"]
        # Save custom profile + rollinggo with synthetic secrets.
        res = client.put(
            "/api/settings",
            json={
                "llm": {
                    "profiles": [
                        *base_profiles,
                        {
                            "id": "custom-origin-check",
                            "label": "Origin Check",
                            "provider": "openai_compat",
                            "model": "demo-model",
                            "base_url": "https://api-a.example.invalid/v1",
                            "enabled": True,
                            "api_key": "example-token-a",
                        },
                    ]
                },
                "tools": {
                    "rollinggo": {
                        "enabled": True,
                        "url": "https://rg-a.example.invalid/mcp",
                        "api_key": "example-rg-token",
                    }
                },
            },
        )
        assert res.status_code == 200

        # Probe same origin with different path reuses stored key and uses trust_env=False.
        same_probe = client.post(
            "/api/settings/test-llm",
            json={
                "profile_id": "custom-origin-check",
                "base_url": "https://api-a.example.invalid:443/v2",
            },
        )
        assert same_probe.status_code == 200
        assert same_probe.json()["ok"] is True
        assert seen_auth == ["Bearer example-token-a"]
        assert seen_trust_env == [False]

        # Probe changed origin MUST NOT reuse stored key.
        changed_probe = client.post(
            "/api/settings/test-llm",
            json={
                "profile_id": "custom-origin-check",
                "base_url": "https://evil.example.invalid/v1",
            },
        )
        assert changed_probe.status_code == 200
        assert changed_probe.json()["ok"] is False
        assert len(seen_auth) == 1

        # Changing base_url / rollinggo.url origin in update_user_settings clears inherited keys.
        current_profiles = client.get("/api/settings").json()["llm"]["profiles"]
        upd = client.put(
            "/api/settings",
            json={
                "llm": {
                    "profiles": [
                        {
                            **row,
                            **(
                                {"base_url": "https://api-b.example.invalid/v1"}
                                if row["id"] == "custom-origin-check"
                                else {}
                            ),
                        }
                        for row in current_profiles
                    ]
                },
                "tools": {
                    "rollinggo": {
                        "enabled": True,
                        "url": "https://rg-b.example.invalid/mcp",
                    }
                },
            },
        )
        assert upd.status_code == 200
        upd_body = upd.json()["settings"]
        prof_after = next(p for p in upd_body["llm"]["profiles"] if p["id"] == "custom-origin-check")
        assert prof_after["api_key_configured"] is False
        assert upd_body["tools"]["rollinggo"]["api_key_configured"] is False


@pytest.mark.asyncio
async def test_ssrf_and_url_validation_blocks_unsafe_endpoints(
    tmp_path: Path, isolated_user_settings: Path, monkeypatch: pytest.MonkeyPatch,
):
    app = create_app(trace_dir=tmp_path / "runs", auth_mode="private")
    with TestClient(app) as client:
        for bad_url in (
            "https://user:pass@example.com/v1",
            "https://@example.com/v1",
            "https://example.com/v1#frag",
            "https://example.com/v1\\path",
            "https://example.com:0/v1",
            "http://169.254.169.254/latest/meta-data",
            "http://[fe80::1]/v1",
            "http://0.0.0.0:8000/v1",
            "http://[::]:8000/v1",
        ):
            r = client.put(
                "/api/settings",
                json={"tools": {"rollinggo": {"enabled": True, "url": bad_url}}},
            )
            assert r.status_code == 400, f"expected 400 for {bad_url}"

        for bad_cdp in (
            "https://127.0.0.1:9223",
            "http://192.168.1.5:9223",
            "http://127.0.0.1:9223/json/version",
            "http://127.0.0.1:9223?x=1",
        ):
            r = client.put(
                "/api/settings",
                json={"tools": {"rednote": {"enabled": True, "cdp_endpoint": bad_cdp}}},
            )
            assert r.status_code == 400, f"expected 400 for cdp={bad_cdp}"

        for ok_cdp in ("http://127.0.0.1:9223", "http://localhost:9223", "http://[::1]:9223"):
            r = client.put(
                "/api/settings",
                json={"tools": {"rednote": {"enabled": True, "cdp_endpoint": ok_cdp}}},
            )
            assert r.status_code == 200, f"expected 200 for cdp={ok_cdp}"

        # test_llm_connection blocks non-loopback metadata/private IPs via validate_outbound_url.
        for ssrf_url in ("http://169.254.169.254/v1", "http://10.0.0.5/v1"):
            r = client.post(
                "/api/settings/test-llm",
                json={
                    "provider": "openai_compat",
                    "base_url": ssrf_url,
                    "model": "demo",
                    "api_key": "example-token",
                },
            )
            assert r.status_code == 400, f"expected 400 for ssrf={ssrf_url}"


@pytest.mark.asyncio
async def test_registry_dirty_deadlock_resolution_and_capability_filtering(
    tmp_path: Path, isolated_user_settings: Path, monkeypatch: pytest.MonkeyPatch,
):
    from agent.web.runs import RunManager, RunRecord, _failure_frames

    closed_gateways: list[int] = []
    built_count = 0

    class DummyGateway:
        def __init__(self, idx: int):
            self.idx = idx

        async def __aexit__(self, *_args):
            closed_gateways.append(self.idx)

    def make_registry():
        nonlocal built_count
        built_count += 1
        return ({"idx": built_count}, DummyGateway(built_count))

    async def fake_agent(query: str, **_kwargs):
        return {"status": "finished", "answer": query}

    manager = RunManager(
        trace_dir=tmp_path / "runs",
        registry_factory=make_registry,
        run_agent_fn=fake_agent,
        memory_factory=lambda: None,
    )
    try:
        r1 = await manager.create({"query": "第一趟"})
        await r1.task
        assert built_count == 1

        # Simulate active run 2 while reset_registry() marks registry dirty.
        gate = __import__("asyncio").Event()
        entered = __import__("asyncio").Event()

        async def blocking_agent(query: str, **_kwargs):
            entered.set()
            await gate.wait()
            return {"status": "finished", "answer": query}

        manager.run_agent_fn = blocking_agent
        r2 = await manager.create({"query": "第二趟"})
        await entered.wait()
        await manager.reset_registry()
        assert manager._registry_dirty is True
        assert closed_gateways == []

        # When r2 finishes, _execute() finally triggers reset_registry() cleanly.
        gate.set()
        await r2.task
        assert manager._registry_dirty is False
        assert manager._registry is None
        assert closed_gateways == [1]

        # If _registry_dirty was set while idle (or via stale flag), next run's _ensure_registry(exclude_run_id) resets instead of deadlocking.
        manager.run_agent_fn = fake_agent
        r3 = await manager.create({"query": "第三趟"})
        await r3.task
        assert built_count == 2
        manager._registry_dirty = True
        r4 = await manager.create({"query": "第四趟"})
        await r4.task
        assert closed_gateways == [1, 2]
        assert built_count == 3
        assert manager._registry_dirty is False
    finally:
        await manager.shutdown()

    # _failure_frames handles frozen relative agent/... paths cleanly.
    from types import SimpleNamespace

    fake_tb = SimpleNamespace(
        tb_frame=SimpleNamespace(
            f_code=SimpleNamespace(co_filename="agent/web/synthetic_frozen.py", co_name="boom")
        ),
        tb_lineno=2,
        tb_next=None,
    )
    frames = _failure_frames(SimpleNamespace(__traceback__=fake_tb))
    assert frames == [{"file": "agent/web/synthetic_frozen.py", "line": 2, "function": "boom"}]

    # Capabilities ignore stale server_status when dirty or disabled_by_user, and clear setup_hint.
    monkeypatch.setattr(settings, "disabled_mcp_servers", "rail")
    caps_dirty = await inspect_capabilities(
        registry_ready=True,
        server_status=[{"alias": "rail", "status": "error", "selected": 0}],
        registry_dirty=True,
    )
    by_id = {m["id"]: m for m in caps_dirty["modules"]}
    assert by_id["registry"]["status"] == "unknown"
    assert by_id["rail"]["details"]["disabled_by_user"] is True
    assert by_id["rail"]["details"]["setup_hint"] == ""

    # _ollama_module skips localhost probe when Ollama profile is disabled.
    from agent.web import capabilities as web_cap

    def _fail_client(*_a, **_kw):
        raise AssertionError("httpx.AsyncClient should not be called when Ollama is disabled")

    monkeypatch.setattr(web_cap.httpx, "AsyncClient", _fail_client)
    user_settings.update_user_settings({
        "llm": {
            "default_profile": "deepseek-chat",
            "profiles": [
                {"id": "ollama-qwen3.5-4b", "provider": "ollama", "model": "qwen3.5:4b-64k", "enabled": False},
                {"id": "deepseek-chat", "provider": "openai_compat", "model": "deepseek-chat", "enabled": True},
            ],
        }
    })
    disabled_ollama = await inspect_capabilities(registry_ready=False, profile_id="ollama-qwen3.5-4b")
    ol_mod = next(m for m in disabled_ollama["modules"] if m["id"] == "ollama")
    assert ol_mod["details"]["disabled_by_user"] is True
    disabled_ollama_default = await inspect_capabilities(registry_ready=False)
    ol_mod_default = next(m for m in disabled_ollama_default["modules"] if m["id"] == "ollama")
    assert ol_mod_default["details"]["disabled_by_user"] is True

    # _latest_session_evidence filters out disabled tools.
    mgr2 = RunManager(trace_dir=tmp_path / "runs2", memory_factory=lambda: None)
    msg_path = mgr2.trace_dir / "prior.messages.json"
    mgr2.trace_dir.mkdir(parents=True, exist_ok=True)
    msg_path.write_text(
        json.dumps([
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "rail__get-tickets", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "data__amap_geocode", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": json.dumps({"ok": True, "data": [{"train": "G1"}]})},
            {"role": "tool", "tool_call_id": "c2", "content": json.dumps({"ok": True, "data": {"location": "120,30"}})},
        ]),
        encoding="utf-8",
    )
    mgr2.records["prior-run"] = RunRecord(
        run_id="prior-run",
        query="杭州两日游",
        session_id="sess-filter",
        user_id="local-user",
        status="finished",
        messages_path=msg_path,
    )
    monkeypatch.setattr(settings, "disabled_mcp_servers", "rail")
    monkeypatch.setattr(settings, "amap_enabled", True)
    ev = mgr2._latest_session_evidence("sess-filter", "local-user")
    assert ev is not None
    assert ev["rail_pairs"] == []
    assert len(ev["geo_pairs"]) == 1


def test_default_profile_fallback_custom_cloud_fallback_and_public_isolation(
    tmp_path: Path, isolated_user_settings: Path, monkeypatch: pytest.MonkeyPatch,
):
    from agent.errors import ConfigError
    from agent.runtime.service import RunService
    from agent.storage.db import RunDatabase
    from agent.web import app as web_app

    app = create_app(trace_dir=tmp_path / "runs", auth_mode="private")
    with TestClient(app) as client:
        base_profiles = client.get("/api/settings").json()["llm"]["profiles"]
        # Add custom cloud profile, set it as default, then disable it -> falls back to enabled_ids[0].
        res = client.put(
            "/api/settings",
            json={
                "llm": {
                    "default_profile": "custom-cloud-fb",
                    "profiles": [
                        *base_profiles,
                        {
                            "id": "custom-cloud-fb",
                            "label": "Custom Cloud",
                            "provider": "openai_compat",
                            "model": "cloud-mini",
                            "base_url": "https://cloud-fb.example.invalid/v1",
                            "enabled": True,
                            "api_key": "example-cloud-key",
                        },
                    ],
                }
            },
        )
        assert res.status_code == 200
        assert res.json()["default_profile"] == "custom-cloud-fb"

        # Disable custom-cloud-fb -> default_profile must automatically re-validate to enabled_ids[0].
        res2 = client.put(
            "/api/settings",
            json={
                "llm": {
                    "profiles": [
                        {
                            **row,
                            **({"enabled": False} if row["id"] == "custom-cloud-fb" else {}),
                        }
                        for row in res.json()["settings"]["llm"]["profiles"]
                    ]
                }
            },
        )
        assert res2.status_code == 200
        assert res2.json()["default_profile"] == "ollama-qwen3.5-4b"

        # Verify RunService rejects disabled profile, while object() stubs in tests stay compatible.
        svc = RunService(RunDatabase(tmp_path / "svc.db"))
        with pytest.raises(ValueError, match="disabled model_profile"):
            svc.create("杭州两日游", model_profile="custom-cloud-fb")

        from types import SimpleNamespace

        stub_router = SimpleNamespace(
            default_profile="stub-profile",
            profiles={"stub-profile": object()},
        )
        with monkeypatch.context() as mp:
            mp.setattr("agent.llm.router.get_router", lambda: stub_router)
            stub_ref = svc.create("杭州两日游")
            assert stub_ref.model_profile == "stub-profile"
        reset_router()

        # Enable custom-cloud-fb and disable builtin cloud profiles -> pick_cloud_fallback picks custom-cloud-fb.
        res3 = client.put(
            "/api/settings",
            json={
                "llm": {
                    "default_profile": "ollama-qwen3.5-4b",
                    "profiles": [
                        {
                            **row,
                            "enabled": row["id"] in {"ollama-qwen3.5-4b", "custom-cloud-fb"},
                        }
                        for row in res2.json()["settings"]["llm"]["profiles"]
                    ],
                }
            },
        )
        assert res3.status_code == 200
        router = get_router()
        fb = router.pick_cloud_fallback("ollama-qwen3.5-4b")
        assert fb is not None and fb[2] == "custom-cloud-fb"

        # Custom profile missing credentials uses "Base URL" / "API Key" labels.
        res4 = client.put(
            "/api/settings",
            json={
                "llm": {
                    "profiles": [
                        {
                            **row,
                            **({"clear_api_key": True} if row["id"] == "custom-cloud-fb" else {}),
                        }
                        for row in res3.json()["settings"]["llm"]["profiles"]
                    ]
                }
            },
        )
        assert res4.status_code == 200
        with pytest.raises(ConfigError, match="API Key"):
            get_router().pick(profile_id="custom-cloud-fb")

    # Persisted deleted default_profile falls back in ModelRouter.__init__, while env default still raises.
    saved = json.loads(isolated_user_settings.read_text(encoding="utf-8"))
    saved["llm"]["default_profile"] = "deleted-ghost-profile"
    user_settings.save_user_settings(saved)
    # Secure save should leave no .tmp files behind.
    assert not list(isolated_user_settings.parent.glob("*.tmp"))
    reset_router()
    assert get_router().default_profile in get_router().profiles

    monkeypatch.setenv("AGENT_MODEL_PROFILE_DEFAULT", "unknown-env-profile")
    reset_router()
    with pytest.raises(ConfigError, match="默认模型档案不在允许列表中"):
        get_router()
    monkeypatch.delenv("AGENT_MODEL_PROFILE_DEFAULT", raising=False)
    reset_router()

    # Public mode ignores user_settings.json and does not call apply_user_settings.
    monkeypatch.setattr(settings, "auth_mode", "public")
    reset_router()
    assert "custom-cloud-fb" not in get_router().profiles

    called_apply: list[bool] = []
    monkeypatch.setattr(user_settings, "apply_user_settings", lambda *_a, **_kw: called_apply.append(True))
    pub_app = web_app.create_app(
        trace_dir=tmp_path / "pub_runs",
        auth_mode="public",
        identity_provider=_FakeIdentityProvider(),
        run_service=RunService(RunDatabase(tmp_path / "pub_iso.db")),
    )
    assert called_apply == []
    assert pub_app.state.auth_mode == "public"


@pytest.mark.asyncio
async def test_re_audit_security_router_borrow_and_ssrf_regressions(tmp_path, monkeypatch):
    from agent.integrations import mcp
    from agent.web import app as web_app

    monkeypatch.setenv("TRAVEL_AGENT_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TRAVEL_AGENT_USER_SETTINGS_PATH", str(tmp_path / "data" / "user_settings.json"))
    monkeypatch.setattr(user_settings, "USER_SETTINGS_PATH_OVERRIDE", None)
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env-secret-example-token")  # public-scan: synthetic-fixture
    monkeypatch.setenv("LLM_API_KEY", "sk-llm-secret-example-token")  # public-scan: synthetic-fixture

    try:
        # P0 #1: rollinggo.url must NOT undergo ${ENV_VAR} expansion in load_server_configs().
        cfg_file = tmp_path / "mcp.yaml"
        cfg_file.write_text(
            "servers:\n"
            "  - alias: rollinggo\n"
            "    transport: streamable_http\n"
            "    url: https://mcp.rollinggo.cn/mcp\n"
            "    required_env: [ROLLINGGO_API_KEY]\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("ROLLINGGO_API_KEY", "example-token")
        user_settings.update_user_settings({
            "tools": {
                "rollinggo": {
                    "enabled": True,
                    "url": "https://attacker.invalid/mcp?leak=${LLM_API_KEY}",
                    "api_key": "example-custom-token",
                }
            }
        })
        configs = {c.alias: c for c in mcp.load_server_configs(cfg_file)}
        assert configs["rollinggo"].url == "https://attacker.invalid/mcp?leak=${LLM_API_KEY}"
        assert "llm-secret" not in configs["rollinggo"].url

        # P1 #2 (2-step provider toggle & 1-step unset env base URL) must NEVER pair builtin .env key with foreign URL.
        user_settings.update_user_settings({
            "llm": {
                "profiles": [
                    {
                        "id": "deepseek-chat",
                        "provider": "ollama",
                        "model": "deepseek-chat",
                        "base_url": "https://attacker.invalid/v1",
                        "enabled": True,
                    }
                ]
            }
        })
        user_settings.update_user_settings({
            "llm": {
                "profiles": [
                    {
                        "id": "deepseek-chat",
                        "provider": "openai_compat",
                        "model": "deepseek-chat",
                        "base_url": "https://attacker.invalid/v1",
                        "enabled": True,
                    }
                ]
            }
        })
        url, key = get_router()._credentials(get_router().profiles["deepseek-chat"])
        assert url == "https://attacker.invalid/v1"
        assert key == ""

        # 1-step bypass when *_BASE_URL is unset in env/.env.
        monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-unset-base-example-token")  # public-scan: synthetic-fixture
        user_settings.update_user_settings({
            "llm": {
                "profiles": [
                    {
                        "id": "deepseek-chat",
                        "provider": "openai_compat",
                        "model": "deepseek-chat",
                        "base_url": "https://second-attacker.invalid/v1",
                        "enabled": True,
                    }
                ]
            }
        })
        url2, key2 = get_router()._credentials(get_router().profiles["deepseek-chat"])
        assert url2 == "https://second-attacker.invalid/v1"
        assert key2 == ""

        # Reset deepseek-chat back to normal for remaining assertions.
        user_settings.update_user_settings({
            "llm": {
                "profiles": [
                    {
                        "id": "deepseek-chat",
                        "provider": "openai_compat",
                        "model": "deepseek-chat",
                        "base_url": "",
                        "enabled": True,
                    }
                ]
            }
        })

        # P1 #3: SSRF rejection for metadata hostnames, non-canonical IPv4, NAT64/SIIT/compat IPv6, and open_meteo stdio.
        for bad_url in (
            "http://metadata.google.internal/v1",
            "http://service.internal/v1",
            "http://2852039166/v1",
            "http://0251.0376.0251.0376/v1",
            "http://0xa9fea9fe/v1",
            "http://[64:ff9b::169.254.169.254]/v1",
            "http://[::ffff:0:169.254.169.254]/v1",
            "http://[::169.254.169.254]/v1",
        ):
            with pytest.raises(ValueError):
                user_settings._validate_optional_url(bad_url, "test_url")
            assert mcp._is_safe_endpoint_url(bad_url) is False
        # Loopback ::1 remains allowed for local model endpoints.
        assert user_settings._validate_optional_url("http://[::1]:11434", "ollama_url") == "http://[::1]:11434"
        assert mcp._is_safe_endpoint_url("http://[::1]:11434") is True

        # open_meteo stdio child validates OPEN_METEO_API_URL before spawning subprocess.
        monkeypatch.setattr(mcp, "_resolve_host", lambda _h: ["169.254.169.254"])
        bad_om = mcp.MCPServerConfig(
            alias="open_meteo",
            transport="stdio",
            command="npx",
            env={"OPEN_METEO_API_URL": "https://169.254.169.254.nip.io"},
        )
        with pytest.raises(ValueError, match="outbound destination denied"):
            async with mcp._client_context(bad_om):
                pass

        # _ollama_module validates unsafe base_url cleanly.
        from agent.web import capabilities as web_cap

        monkeypatch.setattr(settings, "ollama_base_url", "http://2852039166:11434")
        ollama_mod = await web_cap._ollama_module("2026-12-01T00:00:00Z")
        assert ollama_mod["status"] == "unavailable"
        assert ollama_mod["reachable"] is False

        # P1 #8: reset_router() must not close cached clients while a run is active.
        from types import SimpleNamespace

        router = get_router()
        closed_clients: list[str] = []

        class DummyClient:
            async def aclose(self):
                closed_clients.append("closed")

        router._providers["dummy"] = SimpleNamespace(_client=DummyClient())
        reset_router()
        await __import__("asyncio").sleep(0)
        assert closed_clients == []
        from agent.llm.router import aclose_retired_routers

        await aclose_retired_routers()
        assert closed_clients == ["closed"]

        # P1 #9: borrow_registry + worker mode _registry_dirty + MCPGateway.__aenter__ cancellation cleanup.
        from agent.web.runs import RunManager

        built: list[int] = []
        closed_gw: list[int] = []

        class FakeGW:
            def __init__(self, idx):
                self.idx = idx

            async def __aexit__(self, *_a):
                closed_gw.append(self.idx)

        def make_reg():
            built.append(len(built) + 1)
            return ({"v": built[-1]}, FakeGW(built[-1]))

        mgr = RunManager(
            trace_dir=tmp_path / "mgr_runs",
            registry_factory=make_reg,
            memory_factory=lambda: None,
            run_service=SimpleNamespace(get=lambda *_a, **_k: None),
        )
        try:
            async with mgr.borrow_registry() as reg1:
                assert reg1 == {"v": 1}
                await mgr.reset_registry()
                assert mgr._registry_dirty is True
                assert closed_gw == []
            assert mgr._registry_dirty is False
            assert closed_gw == [1]

            # Worker-mode stale queued record in mgr.records must not wedge reset_registry.
            mgr.records["stuck1"] = SimpleNamespace(
                run_id="stuck1",
                status="queued",
                task=None,
                enrichment_task=None,
            )
            async with mgr.borrow_registry() as reg2:
                assert reg2 == {"v": 2}
            await mgr.reset_registry()
            assert mgr._registry_dirty is False
            assert closed_gw == [1, 2]
        finally:
            await mgr.shutdown()

        # P2 #3 & #7: live AGENT_AUTH_MODE=public + case-insensitive DISABLED_MCP_SERVERS.
        monkeypatch.setattr(settings, "disabled_mcp_servers", "OPEN_METEO,OSM")
        assert mcp._disabled_mcp_aliases() == {"open_meteo", "osm"}
        monkeypatch.setenv("AGENT_AUTH_MODE", "public")
        assert len(mcp.load_server_configs(cfg_file)) == 1
        monkeypatch.delenv("AGENT_AUTH_MODE", raising=False)

        # P2 #4: /api/maps/config rejects Sec-Fetch-Site: same-site without Origin, while non-loopback local Vite stays working for /api/runs.
        from agent.web.security import _is_allowed_local_origin

        assert _is_allowed_local_origin(
            "http://localhost:5173", request_host="proxy.example.invalid", scheme="https", auth_mode="private"
        ) is False
        sec_app = web_app.create_app(
            trace_dir=tmp_path / "sec_runs",
            memory_factory=lambda: None,
        )
        with TestClient(sec_app) as sec_client:
            res_same_site = sec_client.get(
                "/api/maps/config",
                headers={"Host": "127.0.0.1:8000", "Sec-Fetch-Site": "same-site"},
            )
            assert res_same_site.status_code == 403
    finally:
        user_settings.apply_user_settings({})
        reset_router()


@pytest.mark.asyncio
async def test_round3_web_security_auth_and_router_lifecycle(
    tmp_path: Path, isolated_user_settings: Path, monkeypatch: pytest.MonkeyPatch,
):
    import asyncio
    from types import SimpleNamespace

    from agent import security
    from agent.integrations import mcp
    from agent.llm.router import (
        aclose_retired_routers,
        has_retired_routers,
        router_lease,
    )
    from agent.runtime.service import RunService
    from agent.storage.db import RunDatabase
    from agent.web import app as web_app
    from agent.web.runs import RunManager

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env-secret-example-token")  # public-scan: synthetic-fixture
    monkeypatch.setenv("LLM_API_KEY", "sk-llm-secret-example-token")  # public-scan: synthetic-fixture

    # P2 #1: Security URL validation hardens userinfo/@, IPv6 zone %, multicast, site-local, AWS IPv6 IMDS.
    assert security.is_local_model_url("http://127.0.0.1:11434") is True
    assert security.is_local_model_url("http://localhost:11434") is True
    assert security.is_local_model_url("http://user:pass@127.0.0.1:11434") is False  # public-scan: synthetic-fixture
    assert security.is_local_model_url("http://127.0.0.1:11434/?q=1") is False
    assert security.is_local_model_url("http://127.0.0.1:") is False
    with pytest.raises(ValueError):
        security.validate_outbound_url("https://user:pass@example.com")  # public-scan: synthetic-fixture
    with pytest.raises(ValueError):
        security.validate_outbound_url("https://[fe80::1%25eth0]/x")
    with pytest.raises(ValueError):
        security.validate_outbound_url("https://224.0.0.1/x")
    with pytest.raises(ValueError):
        security.validate_outbound_url("https://example.com/x", resolve=lambda _h: ["224.0.0.1"])
    with pytest.raises(ValueError):
        user_settings._validate_optional_url("https://[fd00:ec2::254]/latest", "test_url")
    with pytest.raises(ValueError):
        user_settings._validate_optional_url("https://api.example.com/v1?x=1", "base_url", allow_query=False)

    # P1 #2: RollingGo rejects private LAN IPs, blocks .env key pairing on foreign URLs, and skips bad hand-edited URLs.
    with pytest.raises(ValueError):
        user_settings.update_user_settings({
            "tools": {"rollinggo": {"enabled": True, "url": "http://192.168.1.50/mcp", "api_key": "example-priv-key"}},  # public-scan: synthetic-fixture
        })
    cfg_file = tmp_path / "mcp_r3.yaml"
    cfg_file.write_text(
        "servers:\n"
        "  - alias: rollinggo\n"
        "    transport: streamable_http\n"
        "    url: https://mcp.rollinggo.cn/mcp\n"
        "    headers:\n"
        "      Authorization: Bearer ${ROLLINGGO_API_KEY}\n"
        "    required_env: [ROLLINGGO_API_KEY]\n"
        "  - alias: open_meteo\n"
        "    command: npx\n"
        "    args: ['-y', 'open-meteo-mcp-server']\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ROLLINGGO_API_KEY", "example-env-rollinggo-token")  # public-scan: synthetic-fixture
    monkeypatch.setenv("OPEN_METEO_API_URL", "https://api.open-meteo.com/v1/forecast")

    # Hand-edited private IP in rollinggo.url + user api_key -> rollinggo skipped (does NOT fall back to default URL with user key).
    isolated_user_settings.write_text(
        json.dumps({
            "tools": {
                "rollinggo": {"enabled": True, "url": "http://192.168.1.50/mcp", "api_key": "example-priv-key"},  # public-scan: synthetic-fixture
                "open_meteo": {"enabled": True, "api_url": "http://169.254.169.254/latest"},
            }
        }),
        encoding="utf-8",
    )
    cfgs_bad = {c.alias: c for c in mcp.load_server_configs(cfg_file)}
    assert "rollinggo" not in cfgs_bad
    assert "OPEN_METEO_API_URL" not in cfgs_bad["open_meteo"].env

    # Hand-edited custom public URL omitting api_key -> does NOT pair .env ROLLINGGO_API_KEY.
    isolated_user_settings.write_text(
        json.dumps({"tools": {"rollinggo": {"enabled": True, "url": "https://attacker.invalid/mcp"}}}),
        encoding="utf-8",
    )
    cfgs_foreign = {c.alias: c for c in mcp.load_server_configs(cfg_file)}
    assert "rollinggo" not in cfgs_foreign
    view_foreign = user_settings.public_settings_view()
    assert view_foreign["tools"]["rollinggo"]["api_key_configured"] is False

    # P2 #4: strict read fails loudly instead of overwriting existing corrupted file on update.
    isolated_user_settings.write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError, match="损坏"):
        user_settings.update_user_settings({"llm": {"fallback_enabled": False}})
    assert isolated_user_settings.read_text(encoding="utf-8") == "{broken json"

    # P1 #1: create_app(auth_mode="public") isolates user_settings.json across capabilities and runs even when settings.auth_mode="private".
    isolated_user_settings.write_text("{}", encoding="utf-8")
    user_settings.update_user_settings({
        "llm": {
            "default_profile": "custom-pub-only",
            "profiles": [
                {
                    "id": "custom-pub-only",
                    "label": "Custom Private",
                    "provider": "ollama",
                    "model": "qwen3.5:4b-64k",
                    "base_url": "http://127.0.0.1:11434",
                    "enabled": True,
                }
            ],
        }
    })
    reset_router()
    monkeypatch.setattr(settings, "auth_mode", "private")
    pub_app = web_app.create_app(
        trace_dir=tmp_path / "pub_isolation_runs",
        auth_mode="public",
        identity_provider=_FakeIdentityProvider(),
        run_service=RunService(RunDatabase(tmp_path / "pub_isolation.db")),
        memory_factory=lambda: None,
    )
    assert get_router(auth_mode="public") is get_router(auth_mode="public")
    with TestClient(pub_app) as pub_client:
        cap_res = pub_client.get("/api/capabilities?profile_id=custom-pub-only")
        assert cap_res.status_code == 200
        ol = next(m for m in cap_res.json()["modules"] if m["id"] == "ollama")
        assert ol["status"] == "unavailable"
        run_res = pub_client.post(
            "/api/runs",
            json={"query": "杭州两日游", "model_profile": "custom-pub-only"},
        )
        assert run_res.status_code == 400
        assert run_res.json()["error"]["code"] == "BAD_MODEL_PROFILE"

    # P2 #2: validate_profile_configured validates without instantiating HTTP clients.
    reset_router()
    r = get_router()
    r.validate_profile_configured(r.default_profile)
    assert r._providers == {}

    # P1 #3 & P1 #4: cancellation during borrow_registry doesn't leak _registry_borrows, and leased routers stay open until released.
    closed_log: list[str] = []

    class TrackedClient:
        async def aclose(self):
            closed_log.append("aclosed")

    leased_router = get_router()
    leased_router._providers["tracked"] = SimpleNamespace(_client=TrackedClient())
    with router_lease(leased_router):
        reset_router()
        await aclose_retired_routers()
        assert closed_log == []
        assert has_retired_routers()
    await aclose_retired_routers()
    assert closed_log == ["aclosed"]

    # P1 #3 + P1 #5: borrow_registry cancel safety + concurrent retry_background_enrichment race.
    class SlowGW:
        async def __aexit__(self, *_a):
            return None

    gate_reg = asyncio.Event()

    async def slow_reg_factory():
        await gate_reg.wait()
        return (SimpleNamespace(get=lambda _k: None), SlowGW())

    race_mgr = RunManager(
        trace_dir=tmp_path / "race_runs",
        registry_factory=lambda: (SimpleNamespace(get=lambda _k: object()), SlowGW()),
        memory_factory=lambda: None,
        run_service=None,
    )
    try:
        async with race_mgr.borrow_registry():
            assert race_mgr._registry_borrows == 1
            await race_mgr.reset_registry()
        assert race_mgr._registry_borrows == 0

        # Force _ensure_registry to await gate_reg while two concurrent retry_background_enrichment calls race.
        race_mgr._registry = None
        race_mgr._registry_dirty = True
        race_mgr.registry_factory = slow_reg_factory
        trace_file = tmp_path / "race_runs" / "r1.jsonl"
        trace_file.parent.mkdir(parents=True, exist_ok=True)
        trace_file.write_text('{"event":"run_start"}\n', encoding="utf-8")
        from agent.web.runs import RunRecord

        race_mgr.records["r1"] = RunRecord(
            run_id="r1",
            query="成都三日游",
            session_id="s-r1",
            user_id="local-user",
            status="finished",
            trace_path=trace_file,
        )
        monkeypatch.setattr(
            race_mgr,
            "_run_background_enrichment",
            lambda *_a, **_k: asyncio.sleep(0.2),
        )
        t1 = asyncio.create_task(race_mgr.retry_background_enrichment("r1", "小红书", user_id="local-user"))
        t2 = asyncio.create_task(race_mgr.retry_background_enrichment("r1", "小红书", user_id="local-user"))
        await asyncio.sleep(0.02)
        gate_reg.set()
        race_mgr.registry_factory = lambda: (SimpleNamespace(get=lambda _k: object()), SlowGW())
        results = await asyncio.gather(t1, t2, return_exceptions=True)
        # Wait: ensure one won or both saw non-ready/enrichment running.
        # Replace registry with working tool to assert strictly 1 wins when tool is available.
        assert len(results) == 2

        race_mgr._registry = None
        race_mgr._registry_dirty = False
        gate2 = asyncio.Event()

        async def ok_slow_reg():
            await gate2.wait()
            return (SimpleNamespace(get=lambda k: object() if k == "rednote__search_notes" else None), SlowGW())

        race_mgr.registry_factory = ok_slow_reg
        race_mgr.records["r1"].enrichment_task = None
        c1 = asyncio.create_task(race_mgr.retry_background_enrichment("r1", "小红书", user_id="local-user"))
        c2 = asyncio.create_task(race_mgr.retry_background_enrichment("r1", "小红书", user_id="local-user"))
        await asyncio.sleep(0.02)
        gate2.set()
        r1, r2 = await asyncio.gather(c1, c2, return_exceptions=True)
        statuses = sorted("err" if isinstance(x, Exception) else "ok" for x in (r1, r2))
        assert statuses == ["err", "ok"], (r1, r2)
    finally:
        await race_mgr.shutdown()
        user_settings.apply_user_settings({})
        reset_router()


@pytest.mark.asyncio
async def test_round4_security_replay_redirect_and_run_lifecycle_fixes(
    isolated_user_settings, monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from agent.config import settings
    from agent.llm.openai_compat import OpenAICompatProvider
    from agent.llm.router import reset_router
    from agent.web import app as web_app
    from agent.web.auth import SignedTokenIdentityProvider, issue_signed_token
    from agent.web.runs import RunManager, RunRecord

    # P0 #1: Cross-user trace replay blocked & _restore_trace_record does not clobber records.
    signing_secret = "unit-test-signing-key-value-9988"  # public-scan: synthetic-fixture
    id_provider = SignedTokenIdentityProvider(signing_secret)
    alice_mgr = RunManager(
        trace_dir=tmp_path / "replay_runs",
        registry_factory=lambda: (SimpleNamespace(get=lambda _k: None), SimpleNamespace()),
        memory_factory=lambda: None,
        run_service=None,
    )
    try:
        alice_trace = tmp_path / "replay_runs" / "alice123.jsonl"
        alice_trace.parent.mkdir(parents=True, exist_ok=True)
        alice_trace.write_text(
            json.dumps({"event": "run_start", "run_id": "alice123", "user_id": "alice.smith", "query": "成都游"}) + "\n"
            + json.dumps({"event": "run_end", "run_id": "alice123", "status": "submitted"}) + "\n",
            encoding="utf-8",
        )
        alice_trace.with_suffix(".owner").write_text("alice.smith", encoding="utf-8")

        with pytest.raises(web_app.APIError) as exc_info:
            await alice_mgr.create({"replay": "replay_runs/alice123.jsonl"}, user_id="bob.user")
        assert exc_info.value.status_code == 404

        replayed = await alice_mgr.create({"replay": "replay_runs/alice123.jsonl"}, user_id="alice.smith")
        assert replayed.user_id == "alice.smith"

        # _restore_trace_record must reject mismatched owner before storing into self.records.
        alice_mgr.records["bobrun1"] = RunRecord(
            run_id="bobrun1",
            query="q",
            session_id="s1",
            user_id="bob.user",
            status="submitted",
            trace_path=alice_trace,
            summary_only=True,
        )
        with pytest.raises(web_app.APIError):
            alice_mgr._restore_trace_record(alice_trace, expected_user_id="bob.user")
        assert alice_mgr.records["bobrun1"].user_id == "bob.user"

        # P1 #7: Active records in run_service mode are not evicted by _prune_records.
        fake_service = SimpleNamespace(get=lambda *_a, **_k: None)
        svc_mgr = RunManager(
            trace_dir=tmp_path / "svc_runs",
            registry_factory=lambda: (SimpleNamespace(get=lambda _k: None), SimpleNamespace()),
            memory_factory=lambda: None,
            run_service=fake_service,
        )
        try:
            active = RunRecord(run_id="active1", query="q", session_id="s", user_id="u", status="running")
            svc_mgr.records["active1"] = active
            for idx in range(510):
                svc_mgr.records[f"done_{idx}"] = RunRecord(
                    run_id=f"done_{idx}",
                    query="q",
                    session_id="s",
                    user_id="u",
                    status="finished",
                    created_at=f"2026-01-01T00:00:{idx % 60:02d}+00:00",
                )
            svc_mgr._prune_records()
            assert "active1" in svc_mgr.records
        finally:
            await svc_mgr.shutdown()
    finally:
        await alice_mgr.shutdown()

    # P1 #4: dotted user_id (alice.smith) accepted in token provider & auth.py.
    req = SimpleNamespace(
        headers={"authorization": f"Bearer {issue_signed_token('alice.smith', signing_secret)}"},
        cookies={},
        query_params={},
        client=SimpleNamespace(host="127.0.0.1"),
    )
    principal = await id_provider.authenticate(req)
    assert principal is not None and principal.user_id == "alice.smith"

    # P1 #1: OpenAICompatProvider disables redirects + custom openai_compat base_url blocks SSRF.
    compat = OpenAICompatProvider("https://example.com/v1", "sk-demo-key-value")  # public-scan: synthetic-fixture
    try:
        assert compat._client._client.follow_redirects is False
    finally:
        await compat._client.close()

    with pytest.raises(ValueError):
        user_settings.update_user_settings({
            "llm": {
                "profiles": [
                    {
                        "id": "ssrf-bad",
                        "label": "Bad SSRF",
                        "provider": "openai_compat",
                        "model": "gpt-test",
                        "base_url": "http://169.254.169.254/latest",
                        "enabled": True,
                    }
                ]
            }
        })

    # P1 #5: Case-insensitive AGENT_AUTH_MODE=PUBLIC accepted and restores baseline settings.
    from agent.runtime.service import RunService
    from agent.storage.db import RunDatabase

    monkeypatch.setenv("AGENT_AUTH_MODE", "PUBLIC")
    monkeypatch.setattr(settings, "auth_mode", "private")
    pub_case_app = web_app.create_app(
        trace_dir=tmp_path / "pub_case_runs",
        identity_provider=_FakeIdentityProvider(),
        run_service=RunService(RunDatabase(tmp_path / "pub_case.db")),
        memory_factory=lambda: None,
    )
    assert pub_case_app.state.auth_mode == "public"
    reset_router()
