"""Keeps other web pages away. There is no login, but every page in a browser can ask localhost.

A page of somebody else can do this in two ways. It can send requests to the app, then the browser
tells where they come from. Or it can let its own name lead to this computer, then both look like
the same page to the browser, but the name is a foreign one.
"""

import os
import secrets
import socket
from ipaddress import ip_address
from urllib.parse import parse_qsl, urlencode, urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Names that nobody can have in the internet, routers and computers use them at home.
_AT_HOME = ("local", "localhost", "lan", "home", "home.arpa", "internal", "intranet", "localdomain")
_ROUTERS = ("fritz.box", "speedport.ip")
ALLOWED = set(os.environ.get("ALLOWED_HOSTS", "").lower().replace(",", " ").split())
KEY = secrets.token_urlsafe()  # only the page of the app can read it
_HEADERS = {
    "Cross-Origin-Resource-Policy": "same-origin",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "frame-ancestors 'self'",
}
_MESSAGES = {
    "en": "The app does not know the name {name!r}. If it is yours, set this for the container and "
    "start it again:\n\nALLOWED_HOSTS: {name}\n",
    "de": "Die App kennt den Namen {name!r} nicht. Wenn er dir gehört, stell das beim Container "
    "ein und starte ihn neu:\n\nALLOWED_HOSTS: {name}\n",
}


def _name(host: str) -> str:
    """The name without the port."""
    try:
        return (urlsplit(f"//{host}").hostname or "").rstrip(".")
    except ValueError:
        return ""


def _is_known(name: str) -> bool:
    if not name:
        return False
    try:
        return bool(ip_address(name))
    except ValueError:
        pass
    parts = name.split(".")
    endings = {".".join(parts[n:]) for n in range(len(parts))}
    return (
        len(parts) == 1  # like that of a computer or container
        or name == socket.gethostname().lower()
        or bool(endings.intersection((*_AT_HOME, *_ROUTERS)))
        or name in ALLOWED
        or "*" in ALLOWED
        or any(f"*.{ending}" in ALLOWED for ending in endings - {name})
    )


def _is_own_name(headers: Headers) -> bool:
    """Whether the app is asked under a name that belongs to it.

    Behind a proxy with HTTPS it can be any name: nobody else can have a certificate for this app.
    Browsers show this with headers that no script can set. They do not send the first one to a
    foreign name without HTTPS, and with the second one the page itself came with HTTPS.
    """
    host = headers.get("host", "")
    if _is_known(_name(host)):
        return True
    is_https = headers.get("origin", "").lower() == f"https://{host.lower()}"
    return bool(_name(host)) and ("sec-fetch-site" in headers or is_https)


def _take_key(scope: Scope) -> str:
    """The key in the address of a WebSocket. It is taken out, addresses are logged."""
    query = parse_qsl(scope["query_string"].decode("latin-1"), keep_blank_values=True)
    scope["query_string"] = urlencode([pair for pair in query if pair[0] != "key"]).encode()
    return dict(query).get("key", "")


def _is_own_page(scope: Scope, headers: Headers) -> bool:
    """Whether a request comes from the page of the app, or from a program that is no browser."""
    is_socket = scope["type"] == "websocket"  # browsers cannot send headers with these
    given = _take_key(scope) if is_socket else headers.get("scanner-key", "")
    if secrets.compare_digest(given.encode(), KEY.encode()):
        return True
    site = headers.get("sec-fetch-site")
    if site in ("same-origin", "none"):
        return True
    if site:
        # A link on another page may lead to the app, but not into it.
        is_link = headers.get("sec-fetch-mode") == "navigate" and scope.get("method") == "GET"
        in_frame = headers.get("sec-fetch-dest") != "document"
        return is_link and not in_frame and scope["path"] == "/"
    is_page = scope.get("method") == "GET" and not scope["path"].startswith("/api/")
    if is_page or not (origin := headers.get("origin")):
        return True  # there is nothing private in the files of the page
    hosts = {headers.get("host", ""), headers.get("x-forwarded-host", "")} - {""}
    return urlsplit(origin).netloc.lower() in {host.lower() for host in hosts}


class Guard:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            return await self._app(scope, receive, send)
        headers = Headers(scope=scope)

        async def send_guarded(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(_HEADERS)
            await send(message)

        if not _is_own_name(headers):
            name = _name(headers.get("host", ""))
            is_german = headers.get("accept-language", "").lower().startswith("de")
            text = _MESSAGES["de" if is_german else "en"].format(name=name)
            refused = PlainTextResponse(text, 421)
        elif not _is_own_page(scope, headers):
            refused = PlainTextResponse("This is only for the page of the app itself.\n", 403)
        else:
            return await self._app(scope, receive, send_guarded)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await refused(scope, receive, send_guarded)
