"""Related domain regressions, sharing imports and explicit test helpers."""

import httpx
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from agent.errors import ConfigError
from agent.runtime.service import RunService
from agent.security import (
    detect_pii,
    must_not_reach_model,
    redact_sensitive,
    validate_outbound_url,
)
from agent.storage.db import RunDatabase
from agent.web.app import create_app
from agent.web.auth import Principal
from agent.web.security import APISecurityMiddleware


def test_content_revisions_are_not_corrupted_by_phone_redaction():
    from agent.web.projection import _public_value

    digest = "a" * 10 + "13812345678" + "b" * 43  # public-scan: synthetic-fixture
    result = _public_value({"revision": digest, "base_revision": digest, "description": "联系电话13812345678"})  # public-scan: synthetic-fixture
    assert result["revision"] == digest
    assert result["base_revision"] == digest
    assert "13812345678" not in result["description"]  # public-scan: synthetic-fixture
    assert "13812345678" not in _public_value({"revision": "电话13812345678"})["revision"]  # public-scan: synthetic-fixture


@pytest.mark.parametrize(("key", "identifier"), [
    ("evidence_id", "map_f18545419148"),  # public-scan: synthetic-fixture
    ("evidence_id", "call_c01a17947820454db5228e55ec296145"),  # public-scan: synthetic-fixture
    ("call_id", "call_c01a17947820454db5228e55ec296145"),  # public-scan: synthetic-fixture
    ("tool_call_id", "call_c01a17947820454db5228e55ec296145"),  # public-scan: synthetic-fixture
    ("call_id", "research_f18545419148"),  # public-scan: synthetic-fixture
    ("tool_call_id", "map_f18545419148"),  # public-scan: synthetic-fixture
    ("run_id", "a18545419148"),  # public-scan: synthetic-fixture
    ("session_id", "a" * 21 + "18545419148"),  # public-scan: synthetic-fixture
    ("id", "place-a18545419148"),  # public-scan: synthetic-fixture
    ("place_ids", "place-a18545419148"),  # public-scan: synthetic-fixture
    ("leg_id", "leg_" + "a" * 9 + "18545419148"),  # public-scan: synthetic-fixture
])
def test_generated_opaque_identifiers_survive_phone_redaction(key, identifier):
    from agent.web.projection import _public_value

    value = [identifier] if key == "place_ids" else identifier
    result = _public_value({"nested": {key: value}, "description": "联系电话18545419148"})  # public-scan: synthetic-fixture

    assert result["nested"][key] == value
    assert "18545419148" not in result["description"]  # public-scan: synthetic-fixture


@pytest.mark.parametrize("value", [
    "18545419148", "客户18545419148", "customer18545419148",  # public-scan: synthetic-fixture
    "map_f18545419148 联系电话", "map_f18545419148/extra",  # public-scan: synthetic-fixture
    "call_18545419148", "call_c01a17947820454db5228e55ec296145/extra",  # public-scan: synthetic-fixture
    "access_token=synthetic-secret",
])
def test_identifier_field_does_not_exempt_arbitrary_personal_or_secret_text(value):
    from agent.web.projection import _public_value

    result = _public_value({"evidence_id": value, "api_key": "map_f18545419148"})  # public-scan: synthetic-fixture

    assert "18545419148" not in result["evidence_id"]  # public-scan: synthetic-fixture
    assert "synthetic-secret" not in result["evidence_id"]
    assert "api_key" not in result


def test_event_projection_preserves_generated_call_and_run_identity():
    from agent.web.projection import _project_event

    event = {"event": "tool_call", "run_id": "a18545419148", "call_id": "map_f18545419148"}  # public-scan: synthetic-fixture

    assert _project_event(event) == event


def test_public_projection_keeps_link_fields_clickable_and_query_free():
    from agent.web.projection import _public_value

    result = _public_value({
        "url": "https://www.xiaohongshu.com/explore/abc123?xsec_token=SECRET&xsec_source=pc",  # public-scan: synthetic-fixture
        "note_url": "https://www.xiaohongshu.com/explore/def456#fragment",
        "sourceUrl": "https://example.com/a/b?token=SECRET",
        "note": "见 D:/secret/local.txt 与 /home/user/.ssh/id_rsa",
        "file_path": "C:/tmp/a.txt",
    })

    assert result["url"] == "https://www.xiaohongshu.com/explore/abc123"
    assert result["note_url"] == "https://www.xiaohongshu.com/explore/def456"
    assert result["sourceUrl"] == "https://example.com/a/b"
    assert "SECRET" not in str(result)
    assert "local.txt" not in result["note"]
    assert "id_rsa" not in result["note"]
    assert "file_path" not in result


def test_public_projection_does_not_carry_personal_data_inside_link_paths():
    from agent.web.projection import _public_value

    result = _public_value({"url": "https://example.com/user/13812345678"})  # public-scan: synthetic-fixture

    assert "13812345678" not in result["url"]  # public-scan: synthetic-fixture
    assert result["url"] == "https:[redacted-path]"


@pytest.mark.parametrize("path", [
    "/user/%31%33%38%31%32%33%34%35%36%37%38",
    "/user/%2531%2533%2538%2531%2532%2533%2534%2535%2536%2537%2538",
    "/user/test%40example.com",
    "/credentials/%61ccess_token%3Dsynthetic-secret",
    "/note/%3Fxsec_token%3Dsynthetic-secret",
    "/note/%0Ahidden",
    "/note/%FF",
])
def test_public_projection_redacts_encoded_sensitive_url_paths(path):
    from agent.web.projection import _public_value

    result = _public_value({"url": "https://example.com" + path})

    assert result["url"] == "https:[redacted-path]"


@pytest.mark.parametrize(("url", "expected"), [
    ("http://example.com:443/note", "http://example.com:443/note"),
    ("https://example.com:80/note", "https://example.com:80/note"),
    ("http://example.com:80/note", "http://example.com/note"),
    ("https://example.com:443/note", "https://example.com/note"),
    ("https://[2001:db8::1]:8443/note?token=synthetic", "https://[2001:db8::1]:8443/note"),
])
def test_public_projection_preserves_url_authority(url, expected):
    from agent.web.projection import _public_value

    assert _public_value({"url": url})["url"] == expected


@pytest.mark.asyncio
async def test_private_api_blocks_foreign_origin_and_cross_site_requests(monkeypatch):
    monkeypatch.setenv("AGENT_ALLOWED_HOSTS", "travel.example.invalid")

    async def echo(request):
        return JSONResponse(await request.json())

    app = Starlette(routes=[Route("/api/runs", echo, methods=["POST"])], middleware=[Middleware(APISecurityMiddleware)])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://travel.example.invalid") as client:
        for headers in ({"Origin": "https://attacker.example"}, {"Sec-Fetch-Site": "cross-site"}, {"Origin": "null"}):
            response = await client.post("/api/runs", json={}, headers=headers)
            assert response.status_code == 403
        for origin in ("http://travel.example.invalid", "http://localhost:5173"):
            response = await client.post("/api/runs", json={"query": "杭州"}, headers={"Origin": origin})
            assert response.json() == {"query": "杭州"}
            assert response.headers["X-Content-Type-Options"] == "nosniff"
            assert response.headers["Cache-Control"] == "no-store"
        rejected_ts = await client.post("/api/runs", json={}, headers={"Host": "workstation.ts.net"})
        assert rejected_ts.status_code == 400
        assert rejected_ts.json()["error"]["code"] == "HOST_DENIED"


@pytest.mark.asyncio
async def test_api_bounds_chunked_body_and_limits_expensive_actions():
    calls = []

    async def echo(request):
        calls.append(await request.body())
        return JSONResponse({"ok": True})

    app = Starlette(routes=[Route("/api/runs", echo, methods=["POST"])], middleware=[Middleware(APISecurityMiddleware, max_body_bytes=8, posts_per_minute=2)])

    async def large():
        yield b"12345"
        yield b"67890"

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        assert (await client.post("/api/runs", content=large())).status_code == 413
        assert (await client.post("/api/runs", content=b"{}")).status_code == 200
        response = await client.post("/api/runs", content=b"{}")
        assert response.status_code == 429
        assert response.headers["Retry-After"] == "60"
    assert calls == [b"{}"]


@pytest.mark.asyncio
async def test_foreign_host_cannot_read_private_api_through_dns_rebinding():
    async def private(request):
        return JSONResponse({"private": True})

    app = Starlette(routes=[Route("/api/sessions", private)], middleware=[Middleware(APISecurityMiddleware)])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://attacker.example") as client:
        response = await client.get("/api/sessions")
        assert response.status_code == 400
        assert "private" not in response.text


class AnonymousProvider:
    async def authenticate(self, request):
        return None


class LocalOwnerProvider:
    async def authenticate(self, request):
        return Principal("local-user")


def test_principal_rejects_unbounded_or_malformed_owner_ids():
    assert Principal("account_01").user_id == "account_01"
    for value in ("", "account with spaces", "x" * 65):
        with pytest.raises(ValueError):
            Principal(value)


def test_public_mode_fails_closed_without_provider_and_persistent_storage(tmp_path):
    with pytest.raises(ConfigError, match="身份提供方"):
        create_app(auth_mode="public")

    with pytest.raises(ConfigError, match="持久化运行存储"):
        create_app(auth_mode="public", identity_provider=AnonymousProvider())

    app = create_app(
        auth_mode="public",
        identity_provider=AnonymousProvider(),
        run_service=RunService(RunDatabase(tmp_path / "runs.sqlite3")),
        trace_dir=tmp_path / "traces",
    )
    assert app.state.auth_mode == "public"


@pytest.mark.asyncio
async def test_public_api_rejects_missing_identity_before_route_dispatch(tmp_path):
    service = RunService(RunDatabase(tmp_path / "runs.sqlite3"))
    app = create_app(
        auth_mode="public",
        identity_provider=AnonymousProvider(),
        run_service=service,
        trace_dir=tmp_path / "traces",
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/api/runs", json={"query": "杭州一日游"})
        health = await client.get("/api/health")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "AUTH_REQUIRED"
    with service.db.transaction() as connection:
        assert connection.execute("SELECT count(*) FROM runs").fetchone()[0] == 0
    assert health.status_code == 200
    assert set(health.json()) == {"ok", "service"}


@pytest.mark.asyncio
async def test_public_identity_cannot_be_assigned_legacy_local_owner(tmp_path):
    service = RunService(RunDatabase(tmp_path / "runs.sqlite3"))
    app = create_app(
        auth_mode="public",
        identity_provider=LocalOwnerProvider(),
        run_service=service,
        trace_dir=tmp_path / "traces",
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/api/runs")

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "AUTH_IDENTITY_INVALID"


class HeaderTestIdentityProvider:
    """Test-only identity adapter; production auth is injected server-side."""

    async def authenticate(self, request):
        user_id = request.headers.get("x-test-user")
        return Principal(user_id) if user_id else None


@pytest.mark.asyncio
async def test_run_resources_are_scoped_to_server_identity_and_ignore_body_owner(tmp_path):
    service = RunService(RunDatabase(tmp_path / "runs.sqlite3"))
    app = create_app(
        auth_mode="public",
        identity_provider=HeaderTestIdentityProvider(),
        run_service=service,
        trace_dir=tmp_path / "traces",
        registry_factory=lambda: None,
        memory_factory=lambda: None,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        anonymous = await client.get("/api/runs")
        assert anonymous.status_code == 401
        created = await client.post(
            "/api/runs",
            json={"query": "杭州一日游", "session_id": "alice-session", "user_id": "bob",
                  "idempotency_key": "shared-key"},
            headers={"x-test-user": "alice"},
        )
        assert created.status_code == 202, created.text
        run_id = created.json()["run_id"]
        assert service.get(run_id)["user_id"] == "alice"

        bob_created = await client.post(
            "/api/runs",
            json={"query": "上海一日游", "session_id": "bob-session", "user_id": "alice",
                  "idempotency_key": "shared-key"},
            headers={"x-test-user": "bob"},
        )
        assert bob_created.status_code == 202, bob_created.text
        bob_run_id = bob_created.json()["run_id"]
        assert bob_run_id != run_id
        assert service.get(bob_run_id)["user_id"] == "bob"

        alice_runs = await client.get("/api/runs", headers={"x-test-user": "alice"})
        bob_runs = await client.get("/api/runs", headers={"x-test-user": "bob"})
        assert any(row["run_id"] == run_id for row in alice_runs.json()["runs"])
        assert all(row["run_id"] != bob_run_id for row in alice_runs.json()["runs"])
        assert any(row["run_id"] == bob_run_id for row in bob_runs.json()["runs"])
        assert all(row["run_id"] != run_id for row in bob_runs.json()["runs"])

        retry = await client.post(
            "/api/runs",
            json={
                "query": "重试",
                "session_id": "alice-session",
                "retry_run_id": run_id,
                "user_id": "alice",
            },
            headers={"x-test-user": "bob"},
        )
        assert retry.status_code == 404

        foreign_requests = [
            await client.get(f"/api/runs/{run_id}", headers={"x-test-user": "bob"}),
            await client.get(f"/api/runs/{run_id}/itinerary", headers={"x-test-user": "bob"}),
            await client.get(f"/api/runs/{run_id}/events", headers={"x-test-user": "bob"}),
            await client.get(f"/api/runs/{run_id}/export/markdown", headers={"x-test-user": "bob"}),
            await client.get(f"/api/runs/{run_id}/workspace", headers={"x-test-user": "bob"}),
            await client.put(
                f"/api/runs/{run_id}/workspace",
                json={"revision": 0, "document": {"notes": "forged"}},
                headers={"x-test-user": "bob"},
            ),
            await client.post(f"/api/runs/{run_id}/research", json={"action": "versions"}, headers={"x-test-user": "bob"}),
            await client.post(f"/api/runs/{run_id}/map", json={}, headers={"x-test-user": "bob"}),
            await client.get(f"/api/runs/{run_id}/rednote-images/0", headers={"x-test-user": "bob"}),
            await client.post(f"/api/runs/{run_id}/cancel", json={}, headers={"x-test-user": "bob"}),
        ]
        assert [response.status_code for response in foreign_requests] == [404] * len(foreign_requests)
        assert service.get(run_id)["status"] == "queued"

        hidden = await client.post("/api/sessions/clear", json={}, headers={"x-test-user": "bob"})
        assert hidden.status_code == 200
        alice_sessions = await client.get("/api/sessions", headers={"x-test-user": "alice"})
        assert any(row["session_id"] == "alice-session" for row in alice_sessions.json()["sessions"])

        alice_timeline = await client.get("/api/sessions/alice-session/timeline", headers={"x-test-user": "bob"})
        assert alice_timeline.status_code == 404
        bob_cancelled = await client.post(f"/api/runs/{bob_run_id}/cancel", json={}, headers={"x-test-user": "bob"})
        assert bob_cancelled.status_code == 200
        bob_cleared = await client.post("/api/sessions/clear", json={}, headers={"x-test-user": "bob"})
        assert bob_cleared.json()["cleared_count"] == 1
        hidden_bob_timeline = await client.get("/api/sessions/bob-session/timeline", headers={"x-test-user": "bob"})
        assert hidden_bob_timeline.status_code == 404
        invalid_timeline = await client.get("/api/sessions/bad..id/timeline", headers={"x-test-user": "alice"})
        assert invalid_timeline.status_code == 400
        assert invalid_timeline.json()["error"]["code"] == "BAD_SESSION_ID"
        own_alice_timeline = await client.get("/api/sessions/alice-session/timeline", headers={"x-test-user": "alice"})
        assert own_alice_timeline.status_code == 200
        assert own_alice_timeline.json()["run_count"] == 1

        replay = await client.post(
            "/api/runs", json={"replay": f"runs/{run_id}.jsonl"}, headers={"x-test-user": "alice"}
        )
        assert replay.status_code == 404
        assert replay.json()["error"]["code"] == "TRACE_NOT_FOUND"

    await app.state.run_manager.shutdown()


def test_redaction_and_model_boundary():
    raw = "abc@example.com 13812345678 11010519491231002X Bearer sample.token sk-abcdefghi"  # public-scan: synthetic-fixture
    assert detect_pii(raw) == {"email", "phone_cn", "id_card_cn"}
    assert must_not_reach_model(raw)
    redacted = redact_sensitive(raw)
    for secret in ("abc@example.com", "13812345678", "11010519491231002X", "sample.token", "sk-abcdefghi"):  # public-scan: synthetic-fixture
        assert secret not in redacted
    assert not must_not_reach_model("请安排杭州两日游")


@pytest.mark.parametrize("url", [
    "http://169.254.169.254/latest/meta-data/", "http://127.0.0.1:5432",
    "http://10.0.0.1/admin", "http://[::1]/", "file:///etc/passwd",
    "http://localhost/", "http://example.com\\@127.0.0.1/",
    "https://example.com:\n@8.8.8.8/", "https://example.com:/",
    "https://example.com:0/", "https://example.com/\tprivate",
])
def test_outbound_rejects_unsafe_targets(url):
    with pytest.raises(ValueError, match="outbound destination denied"):
        validate_outbound_url(url)


def test_outbound_requires_resolver_and_revalidates_all_addresses():
    with pytest.raises(ValueError):
        validate_outbound_url("https://example.com/")
    assert validate_outbound_url("https://example.com/", resolve=lambda _host: ["8.8.8.8"]) == "https://example.com/"
    with pytest.raises(ValueError):
        validate_outbound_url("https://example.com/", resolve=lambda _host: ["8.8.8.8", "10.0.0.1"])
    with pytest.raises(ValueError):
        validate_outbound_url("https://example.com/", resolve=lambda _host: [])


def test_outbound_rejects_unsafe_dns_answers_without_exposing_resolver_error():
    with pytest.raises(ValueError, match="outbound destination denied"):
        validate_outbound_url("https://example.com/", resolve=lambda _host: ["::ffff:127.0.0.1"])
    with pytest.raises(ValueError, match="outbound destination denied"):
        validate_outbound_url("https://example.com/", resolve=lambda _host: ["not-an-address"])

    def failing_resolver(_host: str) -> list[str]:
        raise OSError("private resolver detail")

    with pytest.raises(ValueError, match="^outbound destination denied$"):
        validate_outbound_url("https://example.com/", resolve=failing_resolver)


def test_group_chat_projection_redacts_secrets_and_urls_while_preserving_opaque_call_ids():
    from agent.web.projection import _project_event

    card_event = _project_event({
        "event": "tool_result",
        "run_id": "run_111111111111",
        "call_id": "research_f18545419148",  # public-scan: synthetic-fixture
        "name": "rednote__search_notes",
        "ok": True,
        "raw_arguments": {"secret_token": "sk-live-secret"},  # public-scan: synthetic-fixture
        "tool_card": {
            "card_type": "rednote",
            "persona": "小红书",
            "headline": "联系电话13812345678 D:/secret/notes.txt",  # public-scan: synthetic-fixture
            "items": [{
                "id": "note-0",
                "title": "苏州园林攻略",
                "url": "https://www.xiaohongshu.com/explore/abc123?xsec_token=SECRET_TOKEN",  # public-scan: synthetic-fixture
            }],
        },
    })
    assert "raw_arguments" not in card_event
    assert "13812345678" not in card_event["tool_card"]["headline"]  # public-scan: synthetic-fixture
    assert "notes.txt" not in card_event["tool_card"]["headline"]
    assert card_event["tool_card"]["items"][0]["url"] == "https://www.xiaohongshu.com/explore/abc123"
    assert "SECRET_TOKEN" not in str(card_event)

    val_event = _project_event({
        "event": "output_validated",
        "schema_ok": True,
        "adopted_call_ids": ["research_f18545419148", "联系电话13812345678"],  # public-scan: synthetic-fixture
        "validated_call_ids": ["call_c01a17947820454db5228e55ec296145"],  # public-scan: synthetic-fixture
    })
    assert val_event["adopted_call_ids"][0] == "research_f18545419148"  # public-scan: synthetic-fixture
    assert "13812345678" not in val_event["adopted_call_ids"][1]  # public-scan: synthetic-fixture
    assert val_event["validated_call_ids"] == ["call_c01a17947820454db5228e55ec296145"]  # public-scan: synthetic-fixture


@pytest.mark.asyncio
async def test_signed_token_and_trusted_header_public_identity_providers(tmp_path, monkeypatch):
    from agent.web.auth import (
        issue_signed_token,
        verify_signed_token,
    )

    secret = "synthetic-test-signing-key-24chars"  # public-scan: synthetic-fixture
    token = issue_signed_token("alice", secret, now=1_700_000_000)
    assert verify_signed_token(token, secret, now=1_700_000_100) == Principal("alice")
    assert verify_signed_token(token + "0", secret, now=1_700_000_100) is None
    assert verify_signed_token(token, secret, ttl_s=60, now=1_700_001_000) is None
    with pytest.raises(ValueError, match="local-user"):
        issue_signed_token("local-user", secret)

    monkeypatch.setenv("AGENT_PUBLIC_AUTH_SECRET", secret)
    service = RunService(RunDatabase(tmp_path / "pub_signed.sqlite3"))
    app = create_app(
        auth_mode="public",
        run_service=service,
        trace_dir=tmp_path / "traces",
        registry_factory=lambda: None,
        memory_factory=lambda: None,
    )
    live_token = issue_signed_token("alice") if False else issue_signed_token("alice", secret)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            unauth = await client.get("/api/runs")
            assert unauth.status_code == 401

            bearer_ok = await client.get(
                "/api/runs",
                headers={"Authorization": f"Bearer {live_token}"},  # public-scan: synthetic-fixture
            )
            assert bearer_ok.status_code == 200

            cookie_ok = await client.get(
                "/api/runs",
                cookies={"journey_token": live_token},
            )
            assert cookie_ok.status_code == 200
    finally:
        await app.state.run_manager.shutdown()

    monkeypatch.delenv("AGENT_PUBLIC_AUTH_SECRET", raising=False)
    monkeypatch.setenv("AGENT_TRUSTED_PROXY_HEADER", "X-Forwarded-User")
    proxy_app = create_app(
        auth_mode="public",
        run_service=service,
        trace_dir=tmp_path / "traces_proxy",
        registry_factory=lambda: None,
        memory_factory=lambda: None,
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_app), base_url="http://test"
        ) as client:
            missing = await client.get("/api/runs")
            assert missing.status_code == 401
            proxied = await client.get("/api/runs", headers={"X-Forwarded-User": "bob"})
            assert proxied.status_code == 200
            local_rejected = await client.get("/api/runs", headers={"X-Forwarded-User": "local-user"})
            assert local_rejected.status_code == 503
    finally:
        await proxy_app.state.run_manager.shutdown()

