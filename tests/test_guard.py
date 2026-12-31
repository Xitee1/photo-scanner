"""Other web pages may neither use the app nor read from it, every usual way to it still works."""

import importlib

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from photo_scanner import guard
from tests import test_service

app = test_service.app  # the fixture

EVIL = {"Origin": "https://evil.example"}


@pytest.fixture
def web(app, monkeypatch):
    module = importlib.import_module("photo_scanner.app")
    app.emit = module.events.emit
    app.start = lambda: None  # it would look for scanners
    app.scanner.set_app_is_open = lambda is_open: None
    app.scanner.close = lambda: None
    monkeypatch.setattr(module, "service", app)
    with TestClient(module.app, base_url="http://localhost:8330") as client:
        yield client


def can_connect(web: TestClient, path: str = "/api/events", **headers: str) -> bool:
    headers = {name.replace("_", "-"): value for name, value in headers.items()}
    try:
        with web.websocket_connect(path, headers=headers) as socket:
            return bool(socket.receive_json())
    except WebSocketDisconnect:
        return False


def can_change(web: TestClient, **headers: str) -> bool:
    """Stopping a scan is one of the requests that need no data."""
    headers = {name.replace("_", "-"): value for name, value in headers.items()}
    return web.delete("/api/scans", headers=headers).status_code == 202


def can_open(web: TestClient, path: str = "/", **headers: str) -> bool:
    headers = {name.replace("_", "-"): value for name, value in headers.items()}
    return web.get(path, headers=headers).status_code == 200


@pytest.mark.parametrize(
    "origin",
    [
        "https://evil.example",
        "null",
        "http://localhost:3000",
        "https://localhost:8330.evil.example",
    ],
)
def test_other_pages_can_do_nothing(web, origin):
    """The app is only bound to this computer, but every page in the browser can reach it there."""
    assert not can_change(web, Origin=origin)
    assert not can_change(web, Origin=origin, Sec_Fetch_Site="cross-site")
    assert not can_connect(web, Origin=origin)
    assert not can_connect(web, "/api/network", Origin=origin)
    assert not can_change(web, Origin=origin, Scanner_Key="guessed")
    assert not can_connect(web, "/api/events?key=guessed", Origin=origin)


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
def test_other_pages_cannot_read(web, site):
    for path in ("/api/key", "/api/trash?folder=", "/app.js"):
        assert not can_open(web, path, Sec_Fetch_Site=site, Sec_Fetch_Mode="no-cors")
    navigation = {"Sec_Fetch_Site": site, "Sec_Fetch_Mode": "navigate"}
    assert can_open(web, Sec_Fetch_Dest="document", **navigation)  # a link leads here
    assert not can_open(web, Sec_Fetch_Dest="iframe", **navigation)
    assert not can_open(web, "/api/trash?folder=", Sec_Fetch_Dest="document", **navigation)


def test_answers_are_only_for_the_own_page(web):
    for path in ("/", "/api/trash?folder=", "/nothing"):
        headers = web.get(path).headers
        assert headers["cross-origin-resource-policy"] == "same-origin"
        assert headers["x-content-type-options"] == "nosniff"
        assert "frame-ancestors 'self'" in headers["content-security-policy"]
        assert "access-control-allow-origin" not in headers


@pytest.mark.parametrize(
    "host", ["evil.example:8330", "evil.example", "127.0.0.1.evil.example", ""]
)
def test_a_foreign_name_for_this_computer(web, host):
    """A page can let its own name lead here later, then it is the same page for the browser."""
    own = {"Host": host, "Origin": f"http://{host}"}
    assert not can_open(web, Host=host)
    assert not can_open(web, "/api/key", Host=host)
    assert not can_change(web, **own)
    assert not can_connect(web, **own)
    # Scripts can set such headers.
    assert not can_change(web, **own, X_Forwarded_Host="localhost", X_Forwarded_Proto="https")
    assert not can_change(web, **own, Scanner_Key=guard.KEY)


@pytest.mark.parametrize(
    "host",
    [
        "localhost:8330",
        "127.0.0.1:8330",
        "127.0.0.1:9000",
        "192.168.178.20:8330",
        "[::1]:8330",
        "[fd00::20]:80",
        "laptop:8330",
        "LAPTOP.local:8330",
        "laptop.fritz.box",
        "scanner.home.arpa.",
        "scanner.localhost",
    ],
)
def test_ways_to_the_app_at_home(web, host):
    own = {"Host": host, "Origin": f"http://{host}"}
    assert can_open(web, Host=host)
    assert can_change(web, **own) and can_connect(web, **own)
    assert not can_change(web, Host=host, **EVIL) and not can_connect(web, Host=host, **EVIL)


def test_proxy_with_https_and_a_public_name(web):
    """Only a real page behind HTTPS sends these headers, scripts cannot set them."""
    site = {"Host": "scan.example.com", "Sec_Fetch_Site": "same-origin"}
    assert can_open(web, Host="scan.example.com", Sec_Fetch_Site="none", Sec_Fetch_Mode="navigate")
    assert can_open(web, "/api/key", **site)
    assert can_change(web, **site, Origin="https://scan.example.com")
    # Not every browser sends the other one for this.
    assert can_connect(web, Host="scan.example.com", Origin="https://scan.example.com")
    assert not can_connect(web, Host="scan.example.com", **EVIL)
    assert not can_connect(web, Host="scan.example.com:8330", Origin="https://scan.example.com")


def test_proxy_that_changes_the_name(web):
    """It asks the app under the name that it knows itself."""
    outside = {"Host": "127.0.0.1:8330", "Origin": "http://scanner.lan"}
    assert not can_change(web, **outside) and not can_connect(web, **outside)
    assert can_open(web, "/app.js", **outside)  # browsers always send the origin with this one
    assert not can_open(web, "/api/trash?folder=", **outside)
    assert can_change(web, **outside, X_Forwarded_Host="scanner.lan")
    key = web.get("/api/key").json()["key"]  # only the own page can read this
    assert can_change(web, **outside, Scanner_Key=key)
    assert can_connect(web, f"/api/events?key={key}", **outside)


def test_programs_that_are_no_browser(web):
    assert can_change(web) and can_connect(web) and can_open(web, "/api/trash?folder=")


def test_own_names_can_be_allowed(web, monkeypatch):
    message = web.get("/", headers={"Host": "scan.example.com"})
    assert message.status_code == 421 and "ALLOWED_HOSTS: scan.example.com" in message.text
    german = {"Host": "scan.example.com", "Accept-Language": "de-DE,de;q=0.9"}
    assert "gehört" in web.get("/", headers=german).text
    monkeypatch.setattr(guard, "ALLOWED", {"scan.example.com", "*.home.example"})
    for host in ("scan.example.com", "scan.home.example:8330"):
        assert can_open(web, Host=host)
        assert can_change(web, Host=host, Origin=f"http://{host}")
        assert not can_change(web, Host=host, **EVIL)
    assert not can_open(web, Host="other.example.com")
    monkeypatch.setattr(guard, "ALLOWED", {"*"})
    assert can_open(web, Host="other.example.com")
