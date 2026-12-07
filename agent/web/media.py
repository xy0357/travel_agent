"""目的地和笔记图片的受限代理。"""

from __future__ import annotations

import http.client
import json
import logging
import re
import socket
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, build_opener
from urllib.request import Request as URLRequest

from agent.security import (  # noqa: F401
    order_pinned_ips,
    resolve_and_validate_outbound_url,
    validate_outbound_url,
)
from agent.web.projection import _load_json_list

log = logging.getLogger("agent.web.media")

_REDNOTE_HOSTS = ("xiaohongshu.com", "xhscdn.com")
_WIKIMEDIA_HOSTS = ("upload.wikimedia.org", "commons.wikimedia.org", "wikimedia.org")
_DEST_CACHE_TTL_S = 1800.0
_DEST_CACHE_MAX_ENTRIES = 16
_DEST_CACHE_MAX_BYTES = 16 * 1024 * 1024
_DEST_CACHE: OrderedDict[str, tuple[float, bytes, str]] = OrderedDict()
_DEST_CACHE_LOCK = threading.Lock()


def _resolve_host(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4] if len(info) >= 5 else ()
        if sockaddr:
            ip_str = str(sockaddr[0]).split("%", 1)[0]
            if ip_str not in ips:
                ips.append(ip_str)
    return ips


def _host_matches(hostname: str, allowed_hosts: tuple[str, ...]) -> bool:
    return any(hostname == host or hostname.endswith(f".{host}") for host in allowed_hosts)


def _resolve_and_validate_media_url(url: str, *, allowed_hosts: tuple[str, ...]) -> list[str]:
    _, ips = resolve_and_validate_outbound_url(url, resolve=_resolve_host)
    parsed = urlsplit(url)
    hostname = (parsed.hostname or "").rstrip(".").lower()
    if parsed.scheme != "https" or parsed.port not in (None, 443):
        raise ValueError("outbound destination denied")
    if parsed.username or parsed.password or not _host_matches(hostname, allowed_hosts):
        raise ValueError("outbound destination denied")
    return ips


def _validate_media_url(url: str, *, allowed_hosts: tuple[str, ...]) -> str:
    _resolve_and_validate_media_url(url, allowed_hosts=allowed_hosts)
    return url


def _rednote_image_urls(path: Path | None) -> list[str]:
    """Expose only successful RedNote note-image URLs on approved CDN hosts."""

    image_keys = {
        "cover",
        "cover_url",
        "coverurl",
        "image",
        "image_url",
        "imageurl",
        "images",
        "thumbnail",
        "thumbnail_url",
    }
    urls: list[str] = []

    def collect(value: Any, *, image_context: bool = False) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                key_name = str(key).lower().replace("-", "_")
                is_image = (
                    image_context
                    or key_name in image_keys
                    or any(
                        marker in key_name for marker in ("cover", "image", "thumbnail")
                    )
                )
                collect(child, image_context=is_image)
        elif isinstance(value, list):
            for child in value:
                collect(child, image_context=image_context)
        elif image_context and isinstance(value, str) and value.startswith("https://"):
            try:
                parsed = urlsplit(value)
                hostname = (parsed.hostname or "").rstrip(".").lower()
                port = parsed.port
            except ValueError:
                return
            if (
                parsed.scheme != "https"
                or parsed.username
                or parsed.password
                or parsed.fragment
                or port not in (None, 443)
                or not _host_matches(hostname, _REDNOTE_HOSTS)
            ):
                return
            if value not in urls:
                urls.append(value)

    for message in _load_json_list(path):
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            result = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(result, dict):
            continue
        if result.get("tool") not in {
            "rednote__search_notes",
            "rednote.search_notes",
            "search_notes",
        }:
            continue
        if result.get("ok") is not True or result.get("data") is None:
            continue
        collect(result["data"])
        if len(urls) >= 6:
            break
    return urls[:6]


class _SafeRedirectHandler(HTTPRedirectHandler):
    """Re-validate every redirect target against outbound SSRF and host rules."""

    def __init__(
        self,
        allowed_hosts: tuple[str, ...],
        max_redirects: int = 3,
        *,
        pinned_ips: dict[str, str] | None = None,
    ) -> None:
        self.allowed_hosts = allowed_hosts
        self.pinned_ips = pinned_ips if pinned_ips is not None else {}
        self.max_redirects = max_redirects
        self._seen = 0

    def redirect_request(self, req: URLRequest, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> URLRequest | None:
        self._seen += 1
        if self._seen > self.max_redirects:
            raise ValueError("outbound destination denied")
        ips = _resolve_and_validate_media_url(newurl, allowed_hosts=self.allowed_hosts)
        host = (urlsplit(newurl).hostname or "").rstrip(".").lower()
        if host and ips:
            self.pinned_ips[host] = order_pinned_ips(ips)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            for hdr in ("Authorization", "Cookie"):
                redirected.remove_header(hdr)
        return redirected


class _PinnedHTTPSHandler(HTTPSHandler):
    """Dial pre-validated IP while preserving original SNI hostname & TLS verification."""

    def __init__(self, pinned_ips: dict[str, str | list[str]]) -> None:
        super().__init__()
        self._pinned_ips = pinned_ips

    def https_open(self, req: URLRequest):
        orig_host = (urlsplit(req.full_url).hostname or "").rstrip(".").lower()
        raw_targets = self._pinned_ips.get(orig_host)
        targets = (
            order_pinned_ips([raw_targets] if isinstance(raw_targets, str) else raw_targets)
            if raw_targets
            else []
        )

        def _factory(host: str, **kwargs: Any) -> http.client.HTTPSConnection:
            if not targets:
                return http.client.HTTPSConnection(host, **kwargs)

            class _PinnedConn(http.client.HTTPSConnection):
                def connect(self_conn) -> None:
                    sock = None
                    last_err: OSError | None = None
                    for target_ip in targets[:3]:
                        try:
                            sock = socket.create_connection(
                                (target_ip, self_conn.port),
                                self_conn.timeout,
                                self_conn.source_address,
                            )
                            break
                        except OSError as exc:
                            last_err = exc
                    if sock is None:
                        assert last_err is not None
                        raise last_err
                    try:
                        if self_conn._tunnel_host:
                            self_conn.sock = sock
                            self_conn._tunnel()
                        self_conn.sock = self_conn._context.wrap_socket(
                            sock,
                            server_hostname=orig_host or self_conn.host,
                        )
                    except BaseException:
                        if self_conn.sock is not None:
                            self_conn.sock = None
                        sock.close()
                        raise

            return _PinnedConn(host, **kwargs)

        return self.do_open(_factory, req)


def _build_media_opener(
    allowed_hosts: tuple[str, ...],
    pinned_ips: dict[str, str | list[str]] | None = None,
):
    ips_map: dict[str, str | list[str]] = pinned_ips if pinned_ips is not None else {}
    # ProxyHandler({}) prevents urllib from reading HTTP_PROXY / HTTPS_PROXY env vars.
    return build_opener(
        ProxyHandler({}),
        _PinnedHTTPSHandler(ips_map),
        _SafeRedirectHandler(allowed_hosts, pinned_ips=ips_map),
    )


def _fetch_media_image(url: str, *, allowed_hosts: tuple[str, ...]) -> tuple[bytes, str]:
    ips = _resolve_and_validate_media_url(url, allowed_hosts=allowed_hosts)
    pinned: dict[str, list[str]] = {}
    orig_host = (urlsplit(url).hostname or "").rstrip(".").lower()
    if orig_host and ips:
        pinned[orig_host] = order_pinned_ips(ips)
    request = URLRequest(url, headers={"User-Agent": "TravelAgentWorkbench/1.0"})
    try:
        opener = _build_media_opener(allowed_hosts, pinned)
    except TypeError:
        opener = _build_media_opener(allowed_hosts)
    with opener.open(request, timeout=12) as upstream:
        media_type = upstream.headers.get_content_type().lower()
        signatures = {
            "image/jpeg": (b"\xff\xd8\xff",),
            "image/png": (b"\x89PNG\r\n\x1a\n",),
            "image/webp": (b"RIFF",),
            "image/gif": (b"GIF87a", b"GIF89a"),
        }
        allowed = signatures.get(media_type)
        if allowed is None:
            raise ValueError("unsupported image type")
        body = upstream.read(5_000_001)
        if len(body) > 5_000_000 or not any(
            body.startswith(signature) for signature in allowed
        ):
            raise ValueError("invalid image payload")
        if media_type == "image/webp" and (len(body) < 12 or body[8:12] != b"WEBP"):
            raise ValueError("invalid WebP image")
        return body, media_type


def _fetch_rednote_image(url: str) -> tuple[bytes, str]:
    return _fetch_media_image(url, allowed_hosts=_REDNOTE_HOSTS)


def _get_cached_destination_image(cache_key: str) -> tuple[bytes, str] | None:
    now = time.monotonic()
    with _DEST_CACHE_LOCK:
        entry = _DEST_CACHE.get(cache_key)
        if entry is None:
            return None
        ts, body, media_type = entry
        if now - ts >= _DEST_CACHE_TTL_S:
            _DEST_CACHE.pop(cache_key, None)
            return None
        _DEST_CACHE.move_to_end(cache_key)
        return body, media_type


def _put_cached_destination_image(cache_key: str, body: bytes, media_type: str) -> None:
    if len(body) > _DEST_CACHE_MAX_BYTES:
        return
    now = time.monotonic()
    with _DEST_CACHE_LOCK:
        for k, (ts, _b, _m) in list(_DEST_CACHE.items()):
            if now - ts >= _DEST_CACHE_TTL_S:
                _DEST_CACHE.pop(k, None)
        _DEST_CACHE.pop(cache_key, None)
        total_bytes = sum(len(item[1]) for item in _DEST_CACHE.values())
        while _DEST_CACHE and (
            len(_DEST_CACHE) >= _DEST_CACHE_MAX_ENTRIES
            or total_bytes + len(body) > _DEST_CACHE_MAX_BYTES
        ):
            _, (_, removed_body, _) = _DEST_CACHE.popitem(last=False)
            total_bytes -= len(removed_body)
        _DEST_CACHE[cache_key] = (now, body, media_type)


def _fetch_destination_image(destination: str) -> tuple[bytes, str]:
    """Fetch one real Wikimedia Commons image for a destination fallback."""

    cleaned = re.split(r"[、，,；;/]", destination.strip())[-1]
    cleaned = " ".join(cleaned.replace("\n", " ").split())[:80]
    if not cleaned:
        raise ValueError("destination is empty")
    cache_key = cleaned.casefold()
    cached = _get_cached_destination_image(cache_key)
    if cached is not None:
        return cached
    search_terms = {
        "香格里拉": "Shangri-La Yunnan landscape",
        "昆明": "Kunming Yunnan landscape",
        "杭州": "West Lake Hangzhou landscape",
        "大理": "Dali Yunnan landscape",
        "丽江": "Lijiang Yunnan landscape",
        "南宁": "Nanning Guangxi landscape",
    }
    search_term = search_terms.get(cleaned, cleaned)
    search_url = (
        "https://commons.wikimedia.org/w/api.php?action=query&generator=search"
        f"&gsrsearch={quote(search_term, safe='')}&gsrnamespace=6&gsrlimit=5"
        "&prop=imageinfo&iiprop=url|mime&iiurlwidth=1600&format=json"
    )
    ips = _resolve_and_validate_media_url(search_url, allowed_hosts=_WIKIMEDIA_HOSTS)
    pinned_search: dict[str, list[str]] = {}
    search_host = (urlsplit(search_url).hostname or "").rstrip(".").lower()
    if search_host and ips:
        pinned_search[search_host] = order_pinned_ips(ips)
    try:
        opener = _build_media_opener(_WIKIMEDIA_HOSTS, pinned_search)
    except TypeError:
        opener = _build_media_opener(_WIKIMEDIA_HOSTS)
    request = URLRequest(search_url, headers={"User-Agent": "TravelAgentWorkbench/1.0"})
    with opener.open(request, timeout=12) as response:
        payload = json.loads(response.read(1_000_000).decode("utf-8"))
    pages = (payload.get("query") or {}).get("pages") or {}
    candidates = _commons_photo_candidates(pages)
    for image_url in candidates:
        try:
            body, media_type = _fetch_media_image(image_url, allowed_hosts=_WIKIMEDIA_HOSTS)
            _put_cached_destination_image(cache_key, body, media_type)
            return body, media_type
        except (OSError, HTTPError, URLError, ValueError):
            continue
    raise ValueError("no destination image found")


def _commons_photo_candidates(pages: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    for page in pages.values():
        info = (page.get("imageinfo") or [{}])[0]
        title = str(page.get("title") or "").casefold()
        if info.get("mime") not in {"image/jpeg", "image/webp"} or any(
            word in title
            for word in (
                "map",
                "location",
                "locator",
                "diagram",
                "flag",
                "logo",
                "booth",
            )
        ):
            continue
        image_url = info.get("thumburl") or info.get("url")
        if not isinstance(image_url, str):
            continue
        try:
            parsed = urlsplit(image_url)
            hostname = (parsed.hostname or "").rstrip(".").lower()
            port = parsed.port
        except ValueError:
            continue
        if (
            parsed.scheme == "https"
            and not parsed.username
            and not parsed.password
            and port in (None, 443)
            and (hostname == "upload.wikimedia.org" or hostname.endswith(".wikimedia.org"))
        ):
            candidates.append(image_url)
    return candidates
