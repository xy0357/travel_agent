"""Browser origin, bounded request and response protections for the private API."""

import ipaddress
import os  # noqa: F401
from collections import deque
from time import monotonic
from urllib.parse import parse_qs, urlsplit

from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from agent.config import configured_env, settings  # noqa: F401
from agent.web.auth import (
    _is_trusted_proxy_ip,
    configured_trusted_proxies,
    is_trusted_proxy_client,
)

LOCAL_ORIGINS = frozenset({
    "http://localhost:5173", "http://127.0.0.1:5173",
    "http://localhost:5174", "http://127.0.0.1:5174",
})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_SPA_CONTENT_SECURITY_POLICY = (
    b"default-src 'self'; "
    b"script-src 'self' https://webapi.amap.com https://*.amap.com; "
    b"style-src 'self' 'unsafe-inline' https://*.amap.com; "
    b"img-src 'self' data: blob: https://tile.openstreetmap.org https://*.amap.com https://*.is.autonavi.com; "
    b"connect-src 'self' https://webapi.amap.com https://*.amap.com https://*.is.autonavi.com; "
    b"font-src 'self' data:; "
    b"worker-src 'self' blob:; "
    b"manifest-src 'self'; "
    b"object-src 'none'; "
    b"base-uri 'self'; "
    b"frame-ancestors 'none'"
)
_SENSITIVE_CONFIG_PATHS = frozenset({
    "/api/settings",
    "/api/settings/test-llm",
    "/api/maps/config",
})


def _is_allowed_local_origin(
    origin: str, *, request_host: str, scheme: str, auth_mode: str = "private"
) -> bool:
    del request_host
    if auth_mode != "private" or scheme != "http":
        return False
    return origin in LOCAL_ORIGINS

EXPENSIVE_GET_PATHS = frozenset({
    "/api/maps/config",
    "/api/maps/preview",
    "/api/capabilities",
    "/api/destination-image",
})


def _parse_ip(raw: str) -> str | None:
    candidate = raw.strip().strip('"').strip("[]")
    if not candidate:
        return None
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return None


def _is_loopback_client(host: str | None) -> bool:
    if not host or host == "local":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return host.lower() in {"localhost"}


def _scope_client_host(scope: dict) -> str:
    client = scope.get("client")
    if client is None:
        return "local"
    return str(client[0] if len(client) > 0 and client[0] is not None else "")


def _rate_limit_key(
    scope: dict,
    headers: Headers,
    *,
    is_proxy_host: bool,
    hostname: str = "",
) -> str:
    bucket_ip = _scope_client_host(scope)
    if not (is_proxy_host and is_trusted_proxy_client(bucket_ip)):
        return bucket_ip

    trusted_proxies = configured_trusted_proxies()
    forwarded_ips = [
        ip
        for part in headers.get("x-forwarded-for", "").split(",")
        if (ip := _parse_ip(part)) is not None
    ]
    forwarded_ip = None
    for candidate in reversed(forwarded_ips):
        forwarded_ip = candidate
        if not _is_trusted_proxy_ip(candidate, trusted_proxies):
            break
    if forwarded_ip is None:
        forwarded_ip = _parse_ip(headers.get("x-real-ip", ""))
    if forwarded_ip is not None:
        bucket_ip = forwarded_ip

    configured_header = configured_env("AGENT_TRUSTED_PROXY_HEADER", "trusted_proxy_header").lower()
    if configured_header:
        value = headers.get(configured_header, "").strip()
        if value:
            return f"{bucket_ip}|{configured_header}:{value}"
    elif hostname.endswith(".ts.net") and forwarded_ip is not None:
        value = headers.get("tailscale-user-login", "").strip()
        if value:
            return f"{bucket_ip}|tailscale-user-login:{value}"
    return bucket_ip


def _is_expensive_get(scope: dict) -> bool:
    path = str(scope.get("path") or "")
    if path in EXPENSIVE_GET_PATHS:
        return True
    if path.startswith("/api/runs/") and "/rednote-images/" in path:
        return True
    if path == "/api/fx/rates":
        query_raw = scope.get("query_string") or b""
        if isinstance(query_raw, (bytes, bytearray)):
            query_str = bytes(query_raw).decode("latin-1")
        else:
            query_str = str(query_raw)
        params = parse_qs(query_str, keep_blank_values=True)
        return "1" in params.get("refresh", [])
    return False


class APISecurityMiddleware:
    def __init__(
        self,
        app,
        *,
        max_body_bytes: int = 65_536,
        posts_per_minute: int = 30,
        path_body_limits: dict[str, int] | None = None,
        gets_per_minute: int | None = None,
        auth_mode: str = "private",
    ):
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.posts_per_minute = posts_per_minute
        self.gets_per_minute = posts_per_minute if gets_per_minute is None else gets_per_minute
        self.auth_mode = auth_mode
        self.path_body_limits = dict(path_body_limits or {})
        self.attempts: dict[str, deque[float]] = {}
        self.get_attempts: dict[str, deque[float]] = {}

    @staticmethod
    def _consume_rate_limit(
        buckets: dict[str, deque[float]],
        key: str,
        limit: int,
        now: float,
    ) -> bool:
        for client, attempts in list(buckets.items()):
            while attempts and attempts[0] <= now - 60:
                attempts.popleft()
            if not attempts:
                del buckets[client]
        if key not in buckets and len(buckets) >= 1024:
            evict_key = min(buckets, key=lambda item: (len(buckets[item]), buckets[item][-1]))
            del buckets[evict_key]
        attempts = buckets.setdefault(key, deque())
        if len(attempts) >= limit:
            return False
        attempts.append(now)
        return True

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if not scope.get("path", "").startswith("/api/"):
            async def non_api_secured(message):
                if message["type"] == "http.response.start":
                    raw_headers = list(message.get("headers", []))
                    existing = {key.lower() for key, _ in raw_headers}
                    content_type = ""
                    for key, value in raw_headers:
                        if key.lower() == b"content-type":
                            content_type = value.decode("latin-1").lower()
                            break
                    additions: dict[bytes, bytes] = {
                        b"x-content-type-options": b"nosniff",
                        b"x-frame-options": b"DENY",
                        b"referrer-policy": b"no-referrer",
                    }
                    if "text/html" in content_type:
                        additions[b"content-security-policy"] = _SPA_CONTENT_SECURITY_POLICY
                    message["headers"] = [
                        *raw_headers,
                        *((key, value) for key, value in additions.items() if key not in existing),
                    ]
                await send(message)

            return await self.app(scope, receive, non_api_secured)
        headers = Headers(scope=scope)

        async def secured(message):
            if message["type"] == "http.response.start":
                existing = {key.lower() for key, _ in message.get("headers", [])}
                additions = {
                    b"x-content-type-options": b"nosniff",
                    b"x-frame-options": b"DENY",
                    b"referrer-policy": b"no-referrer",
                    b"cache-control": b"no-store",
                    b"content-security-policy": b"default-src 'none'; frame-ancestors 'none'",
                }
                message["headers"] = [*message.get("headers", []), *((key, value) for key, value in additions.items() if key not in existing)]
            await send(message)

        async def reject(status: int, code: str, message: str):
            response = JSONResponse({"error": {"code": code, "message": message}}, status_code=status)
            if status == 429:
                response.headers["Retry-After"] = "60"
            await response(scope, receive, secured)

        raw_allowed = configured_env("AGENT_ALLOWED_HOSTS", "api_allowed_hosts")
        extra_allowed = {
            host.strip().lower()
            for host in raw_allowed.split(",")
            if host.strip()
        }
        try:
            target = urlsplit("http://" + headers.get("host", ""))
            hostname = (target.hostname or "").rstrip(".").lower()
            allowed = {"localhost", "127.0.0.1", "::1", "test", "testserver"}
            allowed.update(extra_allowed)
            trusted = hostname and not (target.username or target.password or target.path or target.query or target.fragment)
            trusted = trusted and (hostname in allowed or hostname.endswith(".ts.net"))
        except ValueError:
            hostname = ""
            trusted = False
        if not trusted:
            return await reject(400, "HOST_DENIED", "请使用本机地址或已配置的私网地址访问旅程。")

        client_host = _scope_client_host(scope)
        is_proxy_host = hostname.endswith(".ts.net") or hostname in extra_allowed
        trusted_proxy = is_proxy_host and is_trusted_proxy_client(client_host)
        key = _rate_limit_key(scope, headers, is_proxy_host=is_proxy_host, hostname=hostname)
        path = str(scope.get("path") or "")
        origin = headers.get("origin")
        scheme = str(scope.get("scheme", "http") or "http").lower()
        if trusted_proxy:
            proto_tokens = [
                tok.strip().lower()
                for tok in headers.get("x-forwarded-proto", "").split(",")
                if tok.strip()
            ]
            forwarded_proto = proto_tokens[-1] if proto_tokens else ""
            if forwarded_proto in {"http", "https"}:
                scheme = forwarded_proto
        own_origin = f"{scheme}://{headers.get('host', '')}"
        sec_fetch_site = (headers.get("sec-fetch-site") or "").strip().lower()

        if path in _SENSITIVE_CONFIG_PATHS:
            if sec_fetch_site == "cross-site":
                return await reject(403, "ORIGIN_DENIED", "此操作需要从旅程页面发起。")
            if origin:
                try:
                    parsed = urlsplit(origin)
                    valid = parsed.scheme in {"http", "https"} and bool(parsed.hostname)
                except ValueError:
                    valid = False
                if not valid:
                    return await reject(403, "ORIGIN_DENIED", "请求来源无效。")
                allowed_local = (
                    self.auth_mode == "private"
                    and scheme == "http"
                    and hostname in _LOOPBACK_HOSTS
                    and origin in LOCAL_ORIGINS
                )
                if origin != own_origin and not allowed_local:
                    return await reject(403, "ORIGIN_DENIED", "此操作需要从旅程页面发起。")
            elif sec_fetch_site not in {"", "same-origin", "none"}:
                return await reject(403, "ORIGIN_DENIED", "此操作需要从旅程页面发起。")

        if scope["method"] not in {"GET", "HEAD", "OPTIONS"}:
            if sec_fetch_site == "cross-site" or (
                origin
                and origin != own_origin
                and not _is_allowed_local_origin(
                    origin,
                    request_host=hostname,
                    scheme=scheme,
                    auth_mode=self.auth_mode,
                )
            ):
                return await reject(403, "ORIGIN_DENIED", "此操作需要从旅程页面发起。")
            # Parsing rejects malformed Origin values rather than accepting opaque/null origins.
            try:
                parsed = urlsplit(origin) if origin else None
                valid = parsed is None or (parsed.scheme in {"http", "https"} and bool(parsed.hostname))
            except ValueError:
                valid = False
            if not valid:
                return await reject(403, "ORIGIN_DENIED", "请求来源无效。")
            if not self._consume_rate_limit(self.attempts, key, self.posts_per_minute, monotonic()):
                return await reject(429, "RATE_LIMITED", "操作过于频繁，请一分钟后重试。")
            body = bytearray()
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                body.extend(message.get("body", b""))
                body_limit = self.path_body_limits.get(str(scope.get("path") or ""), self.max_body_bytes)
                if len(body) > body_limit:
                    return await reject(413, "BODY_TOO_LARGE", "请求内容过长，请缩短需求后重试。")
                if not message.get("more_body", False):
                    break
            delivered = False

            async def bounded_receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": bytes(body), "more_body": False}
                return await receive()

            return await self.app(scope, bounded_receive, secured)
        if (
            scope["method"] == "GET"
            and _is_expensive_get(scope)
            and not self._consume_rate_limit(self.get_attempts, key, self.gets_per_minute, monotonic())
        ):
            return await reject(429, "RATE_LIMITED", "请求过于频繁，请稍后重试。")
        return await self.app(scope, receive, secured)
