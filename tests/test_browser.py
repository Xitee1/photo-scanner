"""The whole app as people use it, with real clicks in Chromium."""

import importlib
import shutil
import threading
import time
from collections.abc import Callable

import pytest
import uvicorn
from playwright.sync_api import Page, expect, sync_playwright

from tests import test_service as drawn
from tests.conftest import only_if
from tests.test_service import draw_photo, wait

CHROMIUM = shutil.which("chromium") or shutil.which("google-chrome")
pytestmark = only_if(CHROMIUM, "Chromium is not installed")
app = drawn.app  # the fixture


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as playwright:
        # In a container it runs as root, and the shared memory is small there.
        options = ["--no-sandbox", "--disable-dev-shm-usage"]
        browser = playwright.chromium.launch(executable_path=CHROMIUM, args=options)
        yield browser
        browser.close()


@pytest.fixture
def address(app, monkeypatch):
    web = importlib.import_module("photo_scanner.app")
    app.emit = web.events.emit
    app.start = lambda: app.previews.start()  # everything else would look for scanners
    app.profile.return_seconds = 0.2
    app.scanner.set_app_is_open = lambda is_open: None
    app.scanner.close = lambda: None
    monkeypatch.setattr(web, "service", app)
    server = uvicorn.Server(
        uvicorn.Config(web.app, "127.0.0.1", 0, log_config=None, timeout_graceful_shutdown=1)
    )
    thread = threading.Thread(target=server.run)
    thread.start()
    until(lambda: server.started, "the server does not start")
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}/"
    server.should_exit = True
    thread.join()


@pytest.fixture
def page(browser, address):
    context = browser.new_context(
        locale="en-GB", viewport={"width": 1440, "height": 813}, reduced_motion="reduce"
    )
    page = context.new_page()
    page.set_default_timeout(10_000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(address)
    yield page
    context.close()
    assert not errors


def until(is_true: Callable[[], bool], message: str, seconds: float = 30) -> None:
    end = time.monotonic() + seconds
    while not is_true():
        assert time.monotonic() < end, message
        time.sleep(0.02)


def tile(page: Page, title: str):
    return page.get_by_role("button", name=f"Open {title}")


def scan(page: Page, app, label: str = "Scan") -> None:
    page.locator("#side").get_by_role("button", name=label, exact=True).last.click()
    until(lambda: app.scanner_state()["phase"] != "idle", "no scan has begun")
    wait(app)


def test_a_scan_becomes_a_photo(app, page):
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    tile(page, "foto-0001").click()
    expect(page.locator(".toolbar b")).to_have_text("foto-0001.tif")


# --- Notes ------------------------------------------------------------------------------


def choose_note(page: Page) -> None:
    page.get_by_role("radio", name="Note").click()


def test_after_a_note_the_next_print_is_a_new_photo(app, page):
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    choose_note(page)
    app.scanner.lay(draw_photo(seed=2), 0)
    scan(page, app, "Scan note")
    expect(page.get_by_role("radio", name="Photo")).to_have_attribute("aria-checked", "true")
    app.scanner.lay(draw_photo(seed=3), 0)
    scan(page, app)
    expect(tile(page, "foto-0002")).to_be_visible()
    choose_note(page)  # it was meant for the next scan, so the button on the scanner uses it up
    app._on_button("3")
    until(lambda: app.scanner_state()["phase"] != "idle", "no scan has begun")
    wait(app)
    expect(page.get_by_role("radio", name="Photo")).to_have_attribute("aria-checked", "true")


def test_a_note_becomes_a_photo(app, page):
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    choose_note(page)
    app.scanner.lay(draw_photo(seed=2), 0)
    scan(page, app, "Scan note")
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Note 1").click()
    page.get_by_role("button", name="Save as a new photo").click()
    page.get_by_role("button", name="Back to overview").click()
    expect(tile(page, "foto-0002")).to_be_visible()
    expect(page.locator(".badges span")).to_have_count(0)
