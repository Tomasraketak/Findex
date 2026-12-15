"""
Ochrana lokálního serveru Findex před webovými stránkami otevřenými v tomtéž prohlížeči.

Findex poslouchá jen na 127.0.0.1 a nemá přihlašování — to stačí proti ostatním počítačům v síti,
ale ne proti cizí stránce, kterou si uživatel otevře v prohlížeči:

* **CSRF** — stránka ``evil.example`` může poslat ``POST http://127.0.0.1:8765/api/shutdown`` (nebo
  ``/api/media/1/open``, ``/api/index/stop``…) bez CORS preflightu. Prohlížeč takový požadavek označí
  hlavičkami ``Origin`` / ``Sec-Fetch-Site`` → odmítneme ho.
* **DNS rebinding** — doména útočníka se po načtení stránky „přepne“ na 127.0.0.1 a stránka pak čte
  celé API jako „vlastní“ původ. Prohlížeč ale posílá hlavičku ``Host: evil.example`` → povolíme jen
  ``localhost``, IP adresy (u těch rebinding nejde) a jména výslovně uvedená v nastavení.

Klienti mimo prohlížeč (MCP server, CLI, testy) hlavičky ``Origin`` ani ``Sec-Fetch-*`` neposílají
a projdou beze změny.
"""

from __future__ import annotations

import ipaddress
import os
from typing import Iterable, List, Optional, Set, Tuple
from urllib.parse import urlsplit

# Cesty s daty uživatele (API, náhledy, obličeje) — jen pro vlastní UI, nikdy pro cizí stránky
PROTECTED_PREFIXES: Tuple[str, ...] = ("/api/", "/thumbs/", "/faces/", "/custom-crops/")
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# CSP pro hlavní stránku: skripty jen z /static (žádné inline skripty ani eval), mapové dlaždice z https
APP_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob: https:; "
    "media-src 'self' blob:; "
    "connect-src 'self'; "
    "font-src 'self' data:; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)

_COMMON_HEADERS: List[Tuple[bytes, bytes]] = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    # OpenStreetMap dlaždice vyžadují hlavičku Referer (same-origin ji u cizích domén odřízne a způsobí HTTP 403)
    (b"referrer-policy", b"strict-origin-when-cross-origin"),
]


def split_host(raw: str) -> str:
    """``"127.0.0.1:8765"`` → ``"127.0.0.1"``, ``"[::1]:8765"`` → ``"::1"`` (malými písmeny)."""
    h = (raw or "").strip().lower()
    if h.startswith("["):
        end = h.find("]")
        return h[1:end] if end > 0 else h
    if h.count(":") == 1:
        h = h.split(":", 1)[0]
    return h.rstrip(".")


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def allowed_host_names(config_host: str = "", extra: Optional[Iterable[str]] = None) -> Set[str]:
    """Jména (ne IP), pod kterými smí prohlížeč Findex otevírat."""
    names = {"localhost"}
    h = split_host(config_host or "")
    if h and h not in ("0.0.0.0", "::") and not _is_ip(h):
        names.add(h)
    env = os.environ.get("FINDEX_ALLOWED_HOSTS", "")
    for item in list(extra or []) + env.split(","):
        item = split_host(str(item))
        if item:
            names.add(item)
    return names


def host_allowed(host_header: str, names: Set[str]) -> bool:
    host = split_host(host_header)
    if not host:
        return True  # HTTP/1.0 bez Host — prohlížeče ho posílají vždy
    return host in names or host.endswith(".localhost") or _is_ip(host)


def request_blocked(method: str, path: str, headers: dict, names: Set[str]) -> Optional[str]:
    """Vrátí důvod odmítnutí, nebo ``None`` když požadavek smí projít."""
    if not host_allowed(headers.get("host", ""), names):
        return "Findex je dostupný jen na adrese http://127.0.0.1 nebo http://localhost (neplatná hlavička Host)."
    if not path.startswith(PROTECTED_PREFIXES):
        return None
    site = headers.get("sec-fetch-site", "").lower()
    if site in ("cross-site", "same-site"):
        return "Požadavek z jiné webové stránky byl zablokován."
    origin = headers.get("origin")
    if origin is not None and method.upper() not in SAFE_METHODS:
        if origin == "null":
            return "Požadavek z jiné webové stránky byl zablokován."
        if urlsplit(origin).netloc.lower() != (headers.get("host") or "").lower():
            return "Požadavek z jiné webové stránky byl zablokován."
    return None


class LocalOnlyMiddleware:
    """Čisté ASGI middleware (bez bufferování odpovědí — video a velké exporty dál streamují)."""

    def __init__(self, app, config_host: str = "", extra_hosts: Optional[Iterable[str]] = None) -> None:
        self.app = app
        self.names = allowed_host_names(config_host, extra_hosts)

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}
        path = scope.get("path") or "/"
        reason = request_blocked(scope.get("method", "GET"), path, headers, self.names)
        if reason is not None:
            body = reason.encode("utf-8")
            await send({
                "type": "http.response.start",
                "status": 403,
                "headers": [(b"content-type", b"text/plain; charset=utf-8"),
                            (b"content-length", str(len(body)).encode())] + _COMMON_HEADERS,
            })
            await send({"type": "http.response.body", "body": body})
            return

        is_app_page = path == "/"

        async def send_with_headers(message) -> None:
            if message.get("type") == "http.response.start":
                hdrs = list(message.get("headers") or [])
                present = {k.lower() for k, _v in hdrs}
                for k, v in _COMMON_HEADERS:
                    if k not in present:
                        hdrs.append((k, v))
                if is_app_page and b"content-security-policy" not in present:
                    hdrs.append((b"content-security-policy", APP_CSP.encode()))
                message = {**message, "headers": hdrs}
            await send(message)

        await self.app(scope, receive, send_with_headers)
