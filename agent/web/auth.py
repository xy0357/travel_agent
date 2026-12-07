"""Server identity, authentication middleware and owner-scoped access."""

from __future__ import annotations

import hashlib
import hmac
import inspect
import ipaddress
import os  # noqa: F401
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from starlette.requests import Request
from starlette.responses import JSONResponse

from agent.config import configured_env
from agent.storage.db import LOCAL_TENANT
from agent.web.projection import LOCAL_USER_ID
from agent.web.runs import APIError, RunManager, RunRecord

_USER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass(frozen=True)
class Principal:
    """Stable internal owner ID produced only by the server identity adapter."""

    user_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.user_id, str) or not _USER_ID_RE.fullmatch(self.user_id):
            raise ValueError("principal user_id must be a stable internal ID")


class IdentityProvider(Protocol):
    async def authenticate(self, request: Request) -> Principal | None: ...


class IdentityMiddleware:
    """Attach a verified identity; private mode preserves the local single-user contract."""

    def __init__(self, app, *, mode: str, provider: IdentityProvider | None = None):
        if mode not in {"private", "public"}:
            raise ValueError("auth mode must be private or public")
        if mode == "public" and provider is None:
            raise ValueError("public mode requires a server identity provider")
        self.app = app
        self.mode = mode
        self.provider = provider

    async def __call__(self, scope, receive, send):
        from agent.config import active_auth_mode

        auth_token = active_auth_mode.set(self.mode)  # type: ignore[arg-type]
        try:
            if scope["type"] != "http" or not scope.get("path", "").startswith("/api/"):
                return await self.app(scope, receive, send)
            if scope.get("method") == "OPTIONS" or scope.get("path") == "/api/health":
                return await self.app(scope, receive, send)

            if self.provider is None:
                principal = Principal(LOCAL_USER_ID)
            else:
                try:
                    result = self.provider.authenticate(Request(scope, receive))
                    principal = await result if inspect.isawaitable(result) else result
                except Exception:  # noqa: BLE001 - do not expose provider details
                    return await self._reject(scope, receive, send, 503, "AUTH_UNAVAILABLE", "身份验证服务暂不可用。")
                if principal is None:
                    return await self._reject(scope, receive, send, 401, "AUTH_REQUIRED", "请先登录后再访问。")
                if not isinstance(principal, Principal):
                    return await self._reject(scope, receive, send, 503, "AUTH_UNAVAILABLE", "身份验证服务返回无效身份。")
                if self.mode == "public" and principal.user_id == LOCAL_USER_ID:
                    return await self._reject(scope, receive, send, 503, "AUTH_IDENTITY_INVALID", "公开身份不能映射到私网本地账户。")

            scope.setdefault("state", {})["principal"] = principal
            scope["state"]["tenant_id"] = LOCAL_TENANT
            return await self.app(scope, receive, send)
        finally:
            active_auth_mode.reset(auth_token)

    @staticmethod
    async def _reject(scope, receive, send, status: int, code: str, message: str):
        response = JSONResponse({"error": {"code": code, "message": message}}, status_code=status)
        await response(scope, receive, send)


def current_principal(request: Request) -> Principal:
    principal = getattr(request.state, "principal", None)
    if not isinstance(principal, Principal):
        raise APIError(401, "AUTH_REQUIRED", "请先登录后再访问。")
    return principal


def get_owned_run(manager: RunManager, run_id: str, principal: Principal) -> RunRecord:
    """Use the same not-found response for missing and foreign-owned runs."""
    return manager.get(run_id, user_id=principal.user_id)


def issue_signed_token(
    user_id: str, secret: str, *, now: int | None = None
) -> str:
    """Issue an HMAC-SHA256 signed token for a non-local public principal."""
    principal = Principal(user_id)
    if principal.user_id == LOCAL_USER_ID:
        raise ValueError("public token cannot use local-user")
    cleaned_secret = str(secret or "").strip()
    if len(cleaned_secret) < 16:
        raise ValueError("signing secret must be at least 16 characters")
    ts = int(now if now is not None else time.time())
    payload = f"{principal.user_id}.{ts}"
    sig = hmac.new(
        cleaned_secret.encode(),
        payload.encode(),
        hashlib.sha256,
    ).hexdigest()
    return f"{payload}.{sig}"


def verify_signed_token(
    token: str,
    secret: str,
    *,
    ttl_s: int = 86_400 * 30,
    now: int | None = None,
) -> Principal | None:
    """Verify an HMAC-SHA256 signed token and return its Principal or None."""
    cleaned_token = str(token or "").strip()
    cleaned_secret = str(secret or "").strip()
    if not cleaned_token or len(cleaned_secret) < 16:
        return None
    parts = cleaned_token.rsplit(".", 2)
    if len(parts) != 3:
        return None
    user_id, ts_raw, sig = parts
    if not _USER_ID_RE.fullmatch(user_id) or user_id == LOCAL_USER_ID:
        return None
    try:
        issued_ts = int(ts_raw)
    except ValueError:
        return None
    current_ts = int(now if now is not None else time.time())
    if current_ts - issued_ts < -60 or current_ts - issued_ts > max(1, int(ttl_s)):
        return None
    expected = hmac.new(
        cleaned_secret.encode(),
        f"{user_id}.{issued_ts}".encode(),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected, sig):
        return None
    return Principal(user_id)


class SignedTokenIdentityProvider:
    """Authenticate requests via HMAC-signed Bearer header or session cookie."""

    def __init__(
        self,
        secret: str,
        *,
        ttl_s: int = 86_400 * 30,
        cookie_name: str = "journey_token",
    ) -> None:
        cleaned = str(secret or "").strip()
        if len(cleaned) < 16:
            raise ValueError("AGENT_PUBLIC_AUTH_SECRET must be at least 16 characters")
        self.secret = cleaned
        self.ttl_s = ttl_s
        self.cookie_name = cookie_name

    async def authenticate(self, request: Request) -> Principal | None:
        auth_header = request.headers.get("authorization", "").strip()
        token = ""
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()
        elif self.cookie_name in request.cookies:
            token = str(request.cookies.get(self.cookie_name) or "").strip()
        if not token:
            return None
        return verify_signed_token(token, self.secret, ttl_s=self.ttl_s)


def configured_trusted_proxies() -> frozenset[str]:
    env_raw = configured_env("AGENT_TRUSTED_PROXIES", "trusted_proxies")
    env_proxies = {part.strip() for part in env_raw.split(",") if part.strip()}
    return frozenset({"127.0.0.1", "::1", "localhost", *env_proxies})


def _unwrap_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    mapped = getattr(addr, "ipv4_mapped", None)
    return mapped if mapped is not None else addr


def _is_trusted_proxy_ip(client_host: str, trusted_proxies: frozenset[str]) -> bool:
    host = client_host.strip().strip("[]")
    if not host:
        return False
    if host in trusted_proxies:
        return True
    try:
        addr = _unwrap_ip(ipaddress.ip_address(host))
    except ValueError:
        return False
    for entry in trusted_proxies:
        cleaned_entry = entry.strip().strip("[]")
        if cleaned_entry in {"127.0.0.1", "::1", "localhost"}:
            try:
                if _unwrap_ip(ipaddress.ip_address(cleaned_entry)) == addr:
                    return True
            except ValueError:
                if cleaned_entry == "localhost" and addr.is_loopback:
                    return True
            continue
        try:
            if "/" in cleaned_entry:
                net = ipaddress.ip_network(cleaned_entry, strict=False)
                if addr.version == net.version and addr in net:
                    return True
            elif _unwrap_ip(ipaddress.ip_address(cleaned_entry)) == addr:
                return True
        except ValueError:
            continue
    return False


def is_trusted_proxy_client(client_host: str | None) -> bool:
    """True for loopback peers or explicitly configured ``AGENT_TRUSTED_PROXIES``."""
    if client_host is None:
        return False
    host = str(client_host).strip()
    if not host:
        return False
    if host == "local":
        return True
    stripped = host.strip("[]")
    try:
        if _unwrap_ip(ipaddress.ip_address(stripped)).is_loopback:
            return True
    except ValueError:
        if stripped.lower() == "localhost":
            return True
    return _is_trusted_proxy_ip(stripped, configured_trusted_proxies())


class TrustedHeaderIdentityProvider:
    """Authenticate requests behind a trusted reverse-proxy identity header."""

    def __init__(
        self,
        header_name: str = "x-forwarded-user",
        *,
        trusted_proxies: Iterable[str] | None = None,
    ) -> None:
        cleaned = str(header_name or "").strip().lower()
        if not cleaned:
            raise ValueError("trusted proxy header name cannot be empty")
        self.header_name = cleaned
        if trusted_proxies is None:
            env_raw = configured_env("AGENT_TRUSTED_PROXIES", "trusted_proxies")
            env_proxies = {part.strip() for part in env_raw.split(",") if part.strip()}
            self.trusted_proxies = frozenset({"127.0.0.1", "::1", "localhost", *env_proxies})
        else:
            self.trusted_proxies = frozenset(
                str(part).strip() for part in trusted_proxies if str(part).strip()
            )

    async def authenticate(self, request: Request) -> Principal | None:
        client_host = (request.client.host if request.client else "") or ""
        if not _is_trusted_proxy_ip(client_host, self.trusted_proxies):
            return None
        raw = request.headers.get(self.header_name, "").strip()
        if not raw:
            return None
        try:
            return Principal(raw)
        except ValueError:
            return None


def resolve_default_identity_provider() -> IdentityProvider | None:
    """Build an identity provider from explicit public-auth env vars if present."""
    secret = configured_env("AGENT_PUBLIC_AUTH_SECRET", "public_auth_secret")
    if secret:
        return SignedTokenIdentityProvider(secret)
    header = configured_env("AGENT_TRUSTED_PROXY_HEADER", "trusted_proxy_header")
    if header:
        return TrustedHeaderIdentityProvider(header)
    return None
