"""Offline, explicit security checks for text and outbound destinations."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import socket
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import urlsplit

_PII = {
    "email": re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "phone_cn": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "id_card_cn": re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
}
_CREDENTIAL_NAME = (
    r"(?:[a-z][a-z0-9]*[_-])*(?:api[_-]?key|access[_-]?token|refresh[_-]?token|xsec[_-]?token|token|key|"
    r"password|passwd|pwd|secret|client[_-]?secret|private[_-]?key|security[_-]?code|authorization|cookie|set-cookie)"
)
_CREDENTIAL_KEY = re.compile(_CREDENTIAL_NAME, re.IGNORECASE)
_OPAQUE_KEYS = {"id", "run_id", "session_id", "call_id", "tool_call_id", "evidence_id",
                "leg_id", "place_id", "place_ids", "from_place_id", "to_place_id", "revision", "base_revision"}
_OPAQUE_ID = re.compile(r"(?:(?:map_|research_|place-)[a-f0-9]{12}|leg_[a-f0-9]{20}|"
                        r"[a-f0-9]{12}(?:[a-f0-9]{20})?(?:[a-f0-9]{32})?|call_[A-Za-z0-9_-]{1,64})")
_CREDENTIALS = (
    (re.compile(r"(https?://)[^\s/@:]+:[^\s/@]+@", re.IGNORECASE), r"\1***@"),
    (re.compile(r"(\b(?:cookie|set-cookie|authorization)\s*:\s*)[^\r\n]+", re.IGNORECASE), r"\1***"),
    (re.compile(r"\b(sk-)[A-Za-z0-9_-]{6,}"), r"\1***"),
    (re.compile(r"\b(Bearer\s+)[A-Za-z0-9._~+/-]+=*", re.IGNORECASE), r"\1***"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})\b"), "***"),
    (re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----.*?-----END (?:[A-Z]+ )?PRIVATE KEY-----", re.DOTALL), "***"),
    (re.compile(r"(?P<label>\b" + _CREDENTIAL_NAME + r"\b[\"']?\s*[:=]\s*)"
                r"(?P<value>\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|[^\s&,;}\]\"']+)", re.IGNORECASE), None),
)


def detect_pii(text: str) -> set[str]:
    return {kind for kind, pattern in _PII.items() if pattern.search(text)}


def redact_credentials(text: str) -> str:
    """Remove credentials while retaining private source evidence such as PII."""
    return _redact_text(text, credentials_only=True)


def redact_sensitive(text: str) -> str:
    return _redact_text(text, credentials_only=False)


def _redact_text(text: str, *, credentials_only: bool, _depth: int = 0) -> str:
    if _depth < _MAX_REDACT_DEPTH and text.lstrip().startswith(("{", "[")):
        try:
            value = json.loads(text)
            redacted = redact_value(value, credentials_only=credentials_only, _depth=_depth + 1)
            return json.dumps(redacted, ensure_ascii=False)
        except (ValueError, TypeError, RecursionError):
            pass
    result = text
    for pattern, replacement in _CREDENTIALS:
        if replacement is None:
            def replace(match: re.Match) -> str:
                value = match["value"]
                marker = "***" if credentials_only else "[REDACTED:credential]"
                masked = value[0] + marker + value[-1] if value.startswith(('"', "'")) else marker
                return match["label"] + masked
            result = pattern.sub(replace, result)
        else:
            result = pattern.sub(replacement, result)
    if not credentials_only and must_not_reach_model(result):
        for kind, pattern in _PII.items():
            result = pattern.sub(f"[REDACTED:{kind}]", result)
    return result


_MAX_REDACT_DEPTH = 48
_SCHEMA_SAFE_KEYS = frozenset({
    "type",
    "description",
    "title",
    "format",
    "properties",
    "required",
    "items",
    "additionalProperties",
    "anyOf",
    "oneOf",
    "allOf",
    "nullable",
    "minLength",
    "maxLength",
    "minimum",
    "maximum",
    "pattern",
    "$ref",
    "definitions",
    "$defs",
})
_SCHEMA_MASKED_SCALAR_KEYS = frozenset({"default", "const", "example"})
_SCHEMA_MASKED_LIST_KEYS = frozenset({"enum", "examples"})
_JSON_SCHEMA_TYPES = frozenset({
    "string",
    "object",
    "array",
    "number",
    "integer",
    "boolean",
    "null",
})


def _is_credential_schema_dict(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    schema_type = item.get("type")
    if isinstance(schema_type, list):
        return bool(schema_type) and all(isinstance(t, str) and t in _JSON_SCHEMA_TYPES for t in schema_type)
    return isinstance(schema_type, str) and schema_type in _JSON_SCHEMA_TYPES


def _redact_credential_schema(schema: dict[Any, Any], *, credentials_only: bool, _depth: int) -> Any:
    if _depth >= _MAX_REDACT_DEPTH:
        return "[REDACTED:depth_limit]"
    out: dict[Any, Any] = {}
    for name, child in schema.items():
        safe_name = _redact_dict_key(name, credentials_only=credentials_only, _depth=_depth + 1)
        if name in _SCHEMA_MASKED_SCALAR_KEYS:
            out[safe_name] = "***"
        elif name in _SCHEMA_MASKED_LIST_KEYS:
            out[safe_name] = ["***"]
        elif name in {"anyOf", "oneOf", "allOf"} and isinstance(child, list):
            out[safe_name] = [
                _redact_credential_schema(el, credentials_only=credentials_only, _depth=_depth + 1)
                if isinstance(el, dict)
                else _mask_credential_value(el, credentials_only=credentials_only, _depth=_depth + 1)
                for el in child
            ]
        elif name in {"properties", "definitions", "$defs"} and isinstance(child, dict):
            nested: dict[Any, Any] = {}
            for prop_k, prop_v in child.items():
                safe_pk = _redact_dict_key(prop_k, credentials_only=credentials_only, _depth=_depth + 1)
                nested[safe_pk] = (
                    _redact_credential_schema(prop_v, credentials_only=credentials_only, _depth=_depth + 1)
                    if isinstance(prop_v, dict)
                    else _mask_credential_value(prop_v, credentials_only=credentials_only, _depth=_depth + 1)
                )
            out[safe_name] = nested
        elif name in {"items", "additionalProperties"}:
            if isinstance(child, dict):
                out[safe_name] = _redact_credential_schema(
                    child, credentials_only=credentials_only, _depth=_depth + 1
                )
            elif isinstance(child, list):
                out[safe_name] = [
                    _redact_credential_schema(el, credentials_only=credentials_only, _depth=_depth + 1)
                    if isinstance(el, dict)
                    else _mask_credential_value(el, credentials_only=credentials_only, _depth=_depth + 1)
                    for el in child
                ]
            elif isinstance(child, bool):
                out[safe_name] = child
            else:
                out[safe_name] = _mask_credential_value(
                    child, credentials_only=credentials_only, _depth=_depth + 1
                )
        elif name in _SCHEMA_SAFE_KEYS:
            out[safe_name] = redact_value(child, credentials_only=credentials_only, _depth=_depth + 1)
        else:
            out[safe_name] = _mask_credential_value(
                child, credentials_only=credentials_only, _depth=_depth + 1
            )
    return out


def _redact_dict_key(key: Any, *, credentials_only: bool, _depth: int) -> Any:
    if isinstance(key, str):
        return _redact_text(key, credentials_only=credentials_only, _depth=_depth)
    return key


def redact_value(value: Any, *, credentials_only: bool = False, _depth: int = 0) -> Any:
    """Copy JSON-like data, including encoded tool arguments, without changing containers."""
    if _depth >= _MAX_REDACT_DEPTH:
        if isinstance(value, str):
            return _redact_text(value[:2000], credentials_only=credentials_only, _depth=_depth)
        if isinstance(value, (int, float, bool)) or value is None:
            return value
        return "[REDACTED:depth_limit]"
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            safe_key = _redact_dict_key(key, credentials_only=credentials_only, _depth=_depth + 1)
            if isinstance(key, str) and _CREDENTIAL_KEY.fullmatch(key):
                if _is_credential_schema_dict(item):
                    # Tool schemas may define a credential field; keep safe JSON Schema keywords only.
                    result[safe_key] = _redact_credential_schema(
                        item, credentials_only=credentials_only, _depth=_depth + 1
                    )
                    continue
                result[safe_key] = _mask_credential_value(
                    item, credentials_only=credentials_only, _depth=_depth + 1
                )
                continue
            if key in _OPAQUE_KEYS:
                result[safe_key] = _redact_references(
                    item, credentials_only=credentials_only, _depth=_depth + 1
                )
                continue
            result[safe_key] = redact_value(item, credentials_only=credentials_only, _depth=_depth + 1)
        return result
    if isinstance(value, list):
        return [redact_value(item, credentials_only=credentials_only, _depth=_depth + 1) for item in value]
    if isinstance(value, str):
        return _redact_text(value, credentials_only=credentials_only, _depth=_depth + 1)
    return value


def _redact_references(value: Any, *, credentials_only: bool, _depth: int = 0) -> Any:
    if _depth >= _MAX_REDACT_DEPTH:
        return redact_value(value, credentials_only=credentials_only, _depth=_depth)
    if isinstance(value, list):
        return [_redact_references(item, credentials_only=credentials_only, _depth=_depth + 1) for item in value]
    if isinstance(value, str) and _OPAQUE_ID.fullmatch(value) and redact_credentials(value) == value:
        return value
    return redact_value(value, credentials_only=credentials_only, _depth=_depth + 1)


def _mask_credential_value(value: Any, *, credentials_only: bool = False, _depth: int = 0) -> Any:
    if _depth >= _MAX_REDACT_DEPTH:
        return "***" if value is not None else None
    if isinstance(value, dict):
        return {
            _redact_dict_key(key, credentials_only=credentials_only, _depth=_depth + 1): _mask_credential_value(
                item, credentials_only=credentials_only, _depth=_depth + 1
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_mask_credential_value(item, credentials_only=credentials_only, _depth=_depth + 1) for item in value]
    return "***" if value is not None else None


def must_not_reach_model(text: str) -> bool:
    return bool(detect_pii(text))


_METADATA_HOSTNAMES = frozenset({
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
})
_AMBIGUOUS_NUMERIC_LABEL = re.compile(r"(?:0[xX][0-9a-fA-F]+|0[0-7]+|[0-9]+)")
_DISALLOWED_IPV6_TRANSITION_NETS = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
    ipaddress.ip_network("::ffff:0:0:0/96"),
)


def url_origin(url: str) -> tuple[str, str, int | None] | None:
    """Return normalized ``(scheme, host, port)`` or ``None`` for invalid/empty URLs."""
    text = (url or "").strip()
    if not text:
        return None
    try:
        parsed = urlsplit(text)
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").rstrip(".").lower()
    if not scheme or not host:
        return None
    if port is None:
        port = 80 if scheme == "http" else 443 if scheme == "https" else None
    return (scheme, host, port)


def is_allowed_local_bridge_host(host: str) -> bool:
    """True only for explicit Docker host-gateway bridge when opt-in env is enabled in private mode."""
    normalized = (host or "").rstrip(".").lower()
    if normalized != "host.docker.internal":
        return False
    from agent.config import effective_auth_mode

    if effective_auth_mode() == "public":
        return False
    return os.getenv("AGENT_ALLOW_DOCKER_HOST_INTERNAL", "").strip().lower() in {"1", "true", "yes"}


def is_metadata_hostname(host: str) -> bool:
    """True when host points at a cloud instance metadata alias or ``*.internal``."""
    normalized = (host or "").rstrip(".").lower()
    if is_allowed_local_bridge_host(normalized):
        return False
    return not normalized or normalized in _METADATA_HOSTNAMES or normalized.endswith(".internal")


def is_ambiguous_numeric_host(host: str) -> bool:
    """True for non-canonical IPv4 forms (integer, octal, hex, or shorthand dotted numbers)."""
    normalized = (host or "").rstrip(".").lower()
    if not normalized:
        return False
    try:
        ipaddress.ip_address(normalized)
        return False
    except ValueError:
        pass
    labels = [part for part in normalized.split(".") if part != ""]
    if not labels:
        return False
    return all(_AMBIGUOUS_NUMERIC_LABEL.fullmatch(part) for part in labels)


def is_disallowed_ipv6_transition(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True for NAT64, SIIT, or deprecated IPv4-compatible IPv6 addresses (excluding ::1)."""
    if not isinstance(addr, ipaddress.IPv6Address):
        return False
    if any(addr in network for network in _DISALLOWED_IPV6_TRANSITION_NETS):
        return True
    # Block deprecated IPv4-compatible IPv6 ::/96 (including ::0.0.0.0 and ::169.254.169.254)
    # while keeping ::1 loopback so local model/CDP checks handle loopback separately.
    return int(addr) <= 0xFFFFFFFF and not addr.is_loopback


def is_local_model_url(url: str) -> bool:
    """Only literal loopback model endpoints retain PII in outbound messages."""
    if not isinstance(url, str):
        return False
    value = url.strip()
    if (
        not value
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value)
        or any(tok in value for tok in ("\\", "@", "#", "?", "%"))
    ):
        return False
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        return False
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.netloc.endswith(":")
        or port == 0
    ):
        return False
    host = parsed.hostname.rstrip(".").lower()
    if not host or ".." in host:
        return False
    if host == "localhost" or is_allowed_local_bridge_host(host):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def resolve_and_validate_outbound_url(
    url: str, *, resolve: Callable[[str], Iterable[str]] | None = None
) -> tuple[str, list[str]]:
    """Reject unsafe targets and return `(url, validated_ips)` for socket pinning."""

    try:
        if not isinstance(url, str) or any(ord(char) < 32 or ord(char) == 127 for char in url):
            raise ValueError
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError
        if (
            parsed.username is not None
            or parsed.password is not None
            or "@" in parsed.netloc
            or parsed.fragment
            or "\\" in url
        ):
            raise ValueError
        if parsed.netloc.endswith(":") or parsed.port == 0:
            raise ValueError
        host = parsed.hostname.rstrip(".").lower()
        if (
            not host
            or "%" in host
            or host in {"localhost", "localhost.localdomain"}
            or host.endswith(".localhost")
            or is_metadata_hostname(host)
            or is_ambiguous_numeric_host(host)
        ):
            raise ValueError
        try:
            addresses = [ipaddress.ip_address(host)]
        except ValueError:
            if resolve is None or not re.fullmatch(r"[a-z0-9.-]+", host) or "." not in host:
                raise ValueError from None
            resolved_ips = []
            for value in resolve(host):
                ip_token = str(value).strip()
                if "%" in ip_token:
                    raise ValueError
                resolved_ips.append(ipaddress.ip_address(ip_token))
            addresses = resolved_ips
        if not addresses:
            raise ValueError
        for address in addresses:
            mapped = getattr(address, "ipv4_mapped", None)
            for cand in (address, mapped) if mapped is not None else (address,):
                if (
                    not cand.is_global
                    or cand.is_multicast
                    or cand.is_private
                    or cand.is_loopback
                    or cand.is_link_local
                    or cand.is_unspecified
                    or cand.is_reserved
                    or getattr(cand, "is_site_local", False)
                    or is_disallowed_ipv6_transition(cand)
                ):
                    raise ValueError
    except (ValueError, TypeError, OSError):
        raise ValueError("outbound destination denied") from None
    return url, [str(addr) for addr in addresses]


def validate_outbound_url(
    url: str, *, resolve: Callable[[str], Iterable[str]] | None = None
) -> str:
    """Reject unsafe targets. Recheck this function after every redirect/resolution."""
    validated_url, _ = resolve_and_validate_outbound_url(url, resolve=resolve)
    return validated_url


def default_resolve_host(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4] if len(info) >= 5 else ()
        if sockaddr:
            ip_str = str(sockaddr[0]).split("%", 1)[0]
            if ip_str and ip_str not in ips:
                ips.append(ip_str)
    return ips


def _format_ip_host(ip_str: str) -> str:
    return f"[{ip_str}]" if ":" in ip_str and not ip_str.startswith("[") else ip_str


def _is_local_request_url(url: str) -> bool:
    """Check loop-back/local bridge using scheme + netloc so runtime query params are allowed."""
    if not isinstance(url, str):
        return False
    value = url.strip()
    if not value or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value) or "\\" in value:
        return False
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    if not parsed.scheme or not parsed.netloc:
        return False
    return is_local_model_url(f"{parsed.scheme}://{parsed.netloc}")


def order_pinned_ips(ips: Iterable[str]) -> list[str]:
    """Deduplicate validated IPs and prefer IPv4 ahead of IPv6 for dual-stack resilience."""
    v4: list[str] = []
    v6: list[str] = []
    seen: set[str] = set()
    for raw in ips:
        token = str(raw or "").strip()
        if not token or token in seen:
            continue
        try:
            addr = ipaddress.ip_address(token)
        except ValueError:
            continue
        canonical = str(addr)
        if canonical in seen:
            continue
        seen.add(canonical)
        (v4 if addr.version == 4 else v6).append(canonical)
    return [*v4, *v6]


def make_pinned_async_transport(
    transport_cls: type[Any],
    *,
    pinned_ips: dict[str, str | Iterable[str]] | None = None,
    resolve: Callable[[str], Iterable[str]] | None = None,
    real_base_handler: Any = None,
    transport_kwargs: dict[str, Any] | None = None,
) -> Any:
    """Build an httpx/httpx2 AsyncHTTPTransport pinning remote hosts to validated IPs."""
    mapping: dict[str, list[str]] = {}
    for k, v in (pinned_ips or {}).items():
        clean_k = k.rstrip(".").lower()
        if not clean_k or not v:
            continue
        ordered = order_pinned_ips([v] if isinstance(v, str) else v)
        if ordered:
            mapping[clean_k] = ordered

    class _PinnedTransport(transport_cls):
        async def handle_async_request(self, request: Any) -> Any:
            if (
                real_base_handler is not None
                and getattr(transport_cls, "handle_async_request", None) is not real_base_handler
            ):
                return await super().handle_async_request(request)
            orig_host = (request.url.host or "").rstrip(".").lower()
            raw_url = str(request.url)
            if orig_host and not _is_local_request_url(raw_url):
                candidates = mapping.get(orig_host)
                if not candidates:
                    _, resolved = await asyncio.to_thread(
                        resolve_and_validate_outbound_url,
                        raw_url,
                        resolve=resolve or default_resolve_host,
                    )
                    candidates = order_pinned_ips(resolved)
                if candidates:
                    orig_url = request.url
                    tried = candidates[:3]
                    last_exc: Exception | None = None
                    if not request.headers.get("host") and orig_url.netloc:
                        request.headers["host"] = orig_url.netloc.decode("ascii")
                    try:
                        for idx, target_ip in enumerate(tried):
                            request.extensions["sni_hostname"] = orig_host
                            request.url = orig_url.copy_with(host=_format_ip_host(target_ip))
                            try:
                                return await super().handle_async_request(request)
                            except ConnectionRefusedError as exc:
                                last_exc = exc
                                if idx + 1 >= len(tried):
                                    raise
                            except Exception as exc:
                                err_name = type(exc).__name__
                                if idx + 1 >= len(tried) or err_name not in {"ConnectError", "ConnectTimeout"}:
                                    raise
                                last_exc = exc
                        if last_exc is not None:
                            raise last_exc
                    finally:
                        request.url = orig_url
            return await super().handle_async_request(request)

    return _PinnedTransport(**(transport_kwargs or {}))


_SAFE_SUBPROCESS_ENV_KEYS = frozenset({
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROCESSOR_ARCHITECTURE",
    "COMSPEC",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "NODE_EXTRA_CA_CERTS",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "NO_PROXY",
    "no_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
})


def safe_subprocess_env(
    extra: dict[str, str] | None = None, *, clear_proxy: bool = False
) -> dict[str, str]:
    """Return a clean subprocess environment containing only safe OS runtime variables."""
    env = {key: val for key, val in os.environ.items() if key in _SAFE_SUBPROCESS_ENV_KEYS}
    if clear_proxy:
        for proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            env[proxy_key] = ""
        env.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")
        env.setdefault("no_proxy", "localhost,127.0.0.1,::1")
    if extra:
        env.update(extra)
    return env
