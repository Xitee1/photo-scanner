"""The whole app as people use it, with real clicks in Chromium."""

import importlib
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime

import numpy as np
import pytest
import uvicorn
from playwright.sync_api import Page, expect

from photo_scanner import images, processing
from photo_scanner.backs import Reading
from photo_scanner.scanner import ScannerError
from photo_scanner.service import Request, RequestError
from tests import test_service as drawn
from tests.conftest import CHROMIUM, WHITE_PAPER, draw_snow, only_if
from tests.test_folders import put
from tests.test_service import being_read, draw_photo, lay_together, photos, wait

pytestmark = only_if(CHROMIUM, "Chromium is not installed")
app = drawn.app  # the fixture
expect.set_options(timeout=30_000)  # only as long as it takes, but computers may be busy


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
    page.set_default_timeout(30_000)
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


def test_a_fault_stays_above_the_button(app, page):
    scan(page, app)
    fault = page.locator("#side").get_by_role("alert")
    expect(fault).to_contain_text("There is no photo on the glass")
    page.reload()
    expect(fault).to_contain_text("There is no photo on the glass")
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    expect(fault).to_have_count(0)


@pytest.mark.parametrize("ends", ["well", "stopped", "failed"])
def test_asks_for_the_next_photo_only_if_this_one_is_scanned(app, page, ends, carriage_home):
    def end() -> None:
        if ends == "failed":
            raise ScannerError("Error during device I/O")
        if ends == "stopped":
            app.stop()

    app.scanner.on_line = end
    app.scanner.lay(draw_photo(), 2)
    page.locator("#side").get_by_role("button", name="Scan", exact=True).click()
    until(lambda: app.scanner_state()["phase"] == "returning", "the scan does not end")
    status = page.locator("#side [data-status]")
    expect(status).to_have_text("Done, you can place the next photo" if ends == "well" else "")
    expect(page.locator("#side").get_by_role("alert")).to_have_count(int(ends == "failed"))
    expect(page.locator("#snackbar").get_by_text("Scan stopped")).to_have_count(
        int(ends == "stopped")
    )
    carriage_home.set()
    wait(app)


def test_a_scanner_that_sends_nothing_is_shown(app, page):
    go_on = threading.Event()
    app.scanner.on_line = lambda: go_on.wait(20)
    app.scanner.lay(draw_photo(), 2)
    side = page.locator("#side")
    side.get_by_role("button", name="Scan", exact=True).click()
    expect(side.get_by_role("button", name="Stop")).to_be_visible()
    app.scanner.is_stuck = True
    app.emit(app.scanner_state())
    expect(side.get_by_role("alert")).to_contain_text("The scanner does not answer")
    expect(side.get_by_role("button", name="Stop")).to_be_enabled()
    app.scanner.is_stuck = False
    app.emit(app.scanner_state())
    expect(side.get_by_role("alert")).to_have_count(0)
    go_on.set()
    wait(app)


def test_no_scanner_is_missing_as_long_as_the_app_looks_for_it(app, page):
    scanner, app.scanner.found = app.scanner, []
    scanner.connected = scanner.is_ready = scanner.has_searched = False
    app.emit(app.scanner_state())
    side = page.locator("#side")
    expect(side).to_contain_text("Looking for the scanner")
    expect(side.get_by_role("alert")).to_have_count(0)
    scanner.has_searched = True
    app.emit(app.scanner_state())
    expect(side.get_by_role("alert")).to_contain_text("No scanner found")


def test_opens_other_folders_during_a_scan(app, page):
    app.new_folder("", "Album")
    go_on = threading.Event()
    app.scanner.on_line = lambda: go_on.wait(20)
    app.scanner.lay(draw_photo(), 2)
    page.locator("#side").get_by_role("button", name="Scan", exact=True).click()
    page.get_by_role("button", name="Album").click()
    expect(page.locator("[aria-current=page]")).to_have_text("Album")
    page.get_by_role("button", name="New folder").click()
    expect(page.get_by_role("textbox", name="Name")).to_be_focused()
    page.keyboard.type("Page 1")
    page.keyboard.press("Enter")
    expect(page.locator("[aria-current=page]")).to_have_text("Page 1")
    go_on.set()
    wait(app)
    assert list(app.library.photos()) == ["foto-0001"]


def test_a_refused_text_stays_with_the_reason(app, page):
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    tile(page, "foto-0001").click()
    page.keyboard.press("i")
    taken = page.get_by_label("Taken")
    for typed, reason in (("Oma 1974", "For example 1965"), ("2099", "in the future")):
        taken.fill(typed)
        taken.press("Tab")
        expect(page.locator(".details").get_by_role("alert")).to_contain_text(reason)
        expect(taken).to_have_value(typed)
    taken.fill("summer 1974")
    taken.press("Tab")
    expect(taken).to_have_value("Jun 1974 – Aug 1974")
    expect(page.locator(".details").get_by_role("alert")).to_have_count(0)
    assert photos(app)["foto-0001"]["taken"] == "1974-06/1974-08"
    name = page.locator(".details").get_by_role("textbox", name="Name")
    name.fill("a/b")
    name.press("Tab")
    page.keyboard.type("1975")  # goes on in the next field, the reason is shown all the same
    expect(page.locator(".details").get_by_role("alert")).to_contain_text("must not contain")
    page.keyboard.press("Tab")
    until(lambda: photos(app)["foto-0001"]["taken"] == "1975", "the date is not saved")
    expect(page.locator(".details").get_by_role("alert")).to_contain_text("must not contain")
    expect(name).to_have_value("a/b")
    page.keyboard.press("Escape")
    page.get_by_role("button", name="New folder").click()
    expect(page.get_by_role("dialog").get_by_role("textbox")).to_be_focused()
    page.keyboard.press("Delete")
    page.keyboard.press("Enter")
    expect(page.get_by_role("dialog").get_by_role("alert")).to_have_text("Enter a name.")
    page.keyboard.type("Rome / Italy")
    page.keyboard.press("Enter")
    expect(page.get_by_role("dialog").get_by_role("alert")).to_contain_text("must not contain")
    page.keyboard.type("Rome")  # the wrong name is selected
    page.keyboard.press("Enter")
    expect(page.locator("[aria-current=page]")).to_have_text("Rome")


def test_escape_leaves_a_field_and_saves_it(app, page):
    put(app, "foto-0001")
    app.emit_photos()
    tile(page, "foto-0001").click()
    page.keyboard.press("i")
    page.get_by_label("Taken").fill("1974")
    page.keyboard.press("Tab")
    page.keyboard.press("Tab")
    expect(page.get_by_role("textbox", name="Tags")).to_be_focused()
    page.keyboard.press("Tab")
    page.keyboard.type("At the lake")
    page.keyboard.press("Escape")
    page.keyboard.press("e")  # is no letter of the note any more
    until(lambda: photos(app)["foto-0001"]["done"], "it is not ticked off")
    until(lambda: photos(app)["foto-0001"]["note"] == "At the lake", "the note is not saved")


def test_tags_are_typed_while_others_are_saved(app, page, monkeypatch):
    put(app, "foto-0001")
    app.emit_photos()
    tile(page, "foto-0001").click()
    page.keyboard.press("i")
    begun, go_on, update = threading.Event(), threading.Event(), app.update_photo

    def late(*args, **changes):
        begun.set()
        assert go_on.wait(30)
        return update(*args, **changes)

    monkeypatch.setattr(app, "update_photo", late)
    details = page.locator(".details")
    details.get_by_label("Taken").fill("1974")
    field = details.get_by_role("textbox", name="Tags")
    wanted = ["Oma", "Garden in Rome", "Lake"]
    field.click()
    try:
        assert begun.wait(20)  # the date is still being saved
        for tag in wanted[:2]:
            page.keyboard.type(tag)
            page.keyboard.press("Enter")
        page.keyboard.type("Lake")
        with page.expect_response(
            lambda response: (
                response.request.method == "PATCH"
                and response.request.post_data_json.get("tags") == wanted[:2]
            )
        ) as saved:
            go_on.set()
        assert saved.value.ok
    finally:
        go_on.set()
    expect(field).to_be_focused()
    expect(field).to_have_value("Lake")
    page.keyboard.press("Tab")  # nothing was typed since it was shown again
    until(lambda: photos(app)["foto-0001"]["tags"] == wanted, "the tags are not saved")
    assert photos(app)["foto-0001"]["taken"] == "1974"
    expect(details.locator(".chip")).to_have_text(wanted)


def test_no_tag_is_lost_if_the_app_answers_late(app, page, monkeypatch):
    put(app, "foto-0001")
    app.emit_photos()
    tile(page, "foto-0001").click()
    page.keyboard.press("i")
    go_on, asked, update = threading.Semaphore(0), [], app.update_photo

    def late(*args: object, **change: object) -> str:
        asked.append(change)
        assert go_on.acquire(timeout=20)
        return update(*args, **change)

    monkeypatch.setattr(app, "update_photo", late)
    field = page.locator(".details").get_by_role("textbox", name="Tags")
    field.click()
    chips = page.locator(".details .chip")
    for number, tag in enumerate(["Oma", "Rome", "Lake"], 1):
        page.keyboard.type(tag)
        page.keyboard.press("Enter")
        expect(chips).to_have_count(number)
        app.emit_photos()  # it does not know the new tag yet
        page.wait_for_timeout(300)
        expect(chips).to_have_count(number)
    page.get_by_role("button", name="Remove Rome").click()
    for _ in range(4):
        go_on.release()
    wanted = ["Oma", "Lake"]
    until(lambda: len(asked) == 4 and photos(app)["foto-0001"]["tags"] == wanted, "a tag is lost")
    expect(chips).to_have_text(wanted)
    app.update_photo = update
    app.update_photo("foto-0001", tags=["Other"])  # in another window
    expect(chips).to_have_text(["Other"])


@pytest.fixture
def renaming(app, page, monkeypatch):
    """A photo gets a new name, and the app answers late. Returns what lets it go on."""
    for number, name in enumerate(("Garden", "House", "Lake"), 1):
        put(app, name, number)
    app.emit_photos()
    sort_by(page, "Name")
    tile(page, "Garden").click()
    page.keyboard.press("i")
    begun, go_on, fails, update = threading.Event(), threading.Event(), [], app.update_photo

    def late(name: str, new_title: str | None = None, *args: object) -> str:
        if new_title:
            begun.set()
            assert go_on.wait(20)
            if fails:
                raise RequestError("name_exists", name=new_title)
        return update(name, new_title, *args)

    def answer(*, is_renamed: bool = True) -> None:
        fails.extend([] if is_renamed else ["no"])
        go_on.set()

    monkeypatch.setattr(app, "update_photo", late)
    page.locator(".details").get_by_role("textbox", name="Name", exact=True).fill("Rome")
    page.keyboard.press("Tab")
    assert begun.wait(10)
    return answer


def pixels(app, name: str) -> list[int]:
    with app._lock:  # while a file is replaced, the old one is in the trash already
        return images.read(app.library.folder / f"{name}.tif")[..., 0].ravel().tolist()


@pytest.mark.parametrize("is_renamed", [True, False])
def test_what_is_typed_during_a_new_name_belongs_to_the_photo(app, page, renaming, is_renamed):
    path = app.library.folder / "Garden.tif"
    images.write(path, np.arange(12, dtype=np.uint8).reshape(3, 4, 1).repeat(3, 2), None, "tiff")
    app.library.look_again()
    app.emit_photos()
    details = page.locator(".details")
    details.get_by_label("Taken").fill("1974")
    tags = details.get_by_role("textbox", name="Tags")
    tags.click()
    page.keyboard.type("Oma")
    page.keyboard.press("Enter")
    details.get_by_role("textbox", name="Note").fill("At the lake")
    page.get_by_role("button", name="Turn photo right").click()
    page.wait_for_timeout(700)  # until it would have been sent
    page.get_by_role("button", name="Next photo").click()
    expect(page.locator(".toolbar b")).to_have_text("House.tif")
    details.get_by_label("Taken").fill("1980")
    page.keyboard.press("Tab")
    renaming(is_renamed=is_renamed)
    name = "Rome" if is_renamed else "Garden"

    def shown() -> dict:
        shown = photos(app).values()
        return {one["name"]: (one["taken"], one["note"], one["tags"]) for one in shown}

    nothing = ("", "", [])
    wanted = {name: ("1974", "At the lake", ["Oma"]), "House": ("1980", "", []), "Lake": nothing}
    until(lambda: shown() == wanted, "something is lost or at the wrong photo")
    turned = np.rot90(np.arange(12).reshape(3, 4), -1).ravel().tolist()
    until(lambda: pixels(app, name) == turned, "it is not turned")
    wait(app)
    expect(page.locator(".toolbar b")).to_have_text("House.tif")
    page.get_by_role("button", name="Previous photo").click()  # also with its new name
    expect(page.locator(".toolbar b")).to_have_text(f"{name}.tif")
    expect(details.locator(".chip")).to_have_text(["Oma"])


def test_the_photo_stays_open_with_what_is_being_typed(app, page, renaming):
    details = page.locator(".details")
    taken = details.get_by_label("Taken")
    taken.fill("Oma 19")
    page.keyboard.press("Tab")  # is refused later
    note = details.get_by_role("textbox", name="Note")
    note.click()
    page.keyboard.type("At the ")
    renaming()
    until(lambda: "Rome" in photos(app), "it has no new name")
    page.wait_for_timeout(300)
    expect(note).to_be_focused()
    page.keyboard.type("lake")
    page.keyboard.press("Tab")
    until(lambda: photos(app)["Rome"]["note"] == "At the lake", "the note is lost")
    expect(page.locator(".toolbar b")).to_have_text("Rome.tif")
    expect(taken).to_have_value("Oma 19")
    expect(details.get_by_role("alert")).to_contain_text("For example 1965")
    assert photos(app)["House"]["note"] == photos(app)["Lake"]["note"] == ""


def test_a_new_name_whose_answer_is_lost(app, page):
    for number, name in enumerate(("Garden", "House"), 1):
        put(app, name, number)
    app.emit_photos()
    tile(page, "Garden").click()
    page.keyboard.press("i")
    lost = []

    def lose(route) -> None:
        if route.request.method != "PATCH" or lost:
            return route.continue_()
        lost.append(route.fetch())  # the app has done it
        return route.abort()

    page.route("**/api/photos/**", lose)
    details = page.locator(".details")
    details.get_by_role("textbox", name="Name", exact=True).fill("Rome")
    page.keyboard.press("Tab")
    details.get_by_label("Taken").fill("1974")
    page.keyboard.press("Tab")
    page.wait_for_timeout(2000)  # the requests only go on while this waits
    until(lambda: photos(app).get("Rome", {}).get("taken") == "1974", "the date is lost")
    expect(page.locator(".toolbar b")).to_have_text("Rome.tif")
    expect(page.locator("#snackbar").get_by_text("no longer")).to_have_count(0)


@pytest.mark.parametrize("name", ["Name", "Taken", "Note"])
def test_a_text_is_typed_while_something_else_changes(app, page, name):
    put(app, "foto-0001")
    app.emit_photos()
    tile(page, "foto-0001").click()
    page.keyboard.press("i")
    field = page.locator(".details").get_by_role("textbox", name=name, exact=True)
    field.fill("19")
    app.update_photo("foto-0001", tags=["Oma"])
    page.wait_for_timeout(300)
    page.keyboard.type("74")
    expect(field).to_have_value("1974")
    page.keyboard.press("Tab")
    wanted = {
        "Name": ("1974", "", ""),
        "Taken": ("foto-0001", "1974", ""),
        "Note": ("foto-0001", "", "1974"),
    }[name]

    def saved() -> tuple:
        [photo] = photos(app).values()
        return photo["name"], photo["taken"], photo["note"]

    until(lambda: saved() == wanted, "it is not saved")


def test_a_setting_is_typed_while_the_dialog_changes(app, page):
    page.get_by_role("button", name="Settings").click()
    field = page.get_by_role("dialog").get_by_label("Name starts with")
    field.fill("Alb")
    app.update_settings(app.settings.model_copy(update={"digits": 5}))
    expect(page.get_by_role("dialog").get_by_label("Digits")).to_have_value("5")
    expect(field).to_have_value("Alb")
    assert app.settings.prefix == "foto"
    page.keyboard.type("um")
    page.keyboard.press("Tab")
    until(lambda: app.settings.prefix == "Album", "it is not saved")


def test_the_keyboard_stays_in_a_dialog(app, page):
    put(app, "foto-0001")
    app.emit_photos()
    outside = "() => Boolean(document.activeElement.closest('#top, #side, #main'))"
    settings = page.get_by_role("button", name="Settings")
    settings.focus()
    page.keyboard.press("Enter")
    for _ in range(12):
        page.keyboard.press("Tab")
        assert not page.evaluate(outside)
    page.keyboard.press("Escape")
    expect(settings).to_be_focused()
    tile(page, "foto-0001").click()
    page.keyboard.press("Delete")
    expect(page.get_by_role("alertdialog").get_by_role("button", name="Cancel")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.get_by_role("alertdialog")).to_have_count(0)
    assert photos(app)
    page.keyboard.press("Escape")
    tile(page, "foto-0001").focus()
    page.keyboard.press("Enter")
    expect(page.locator(".viewer")).to_be_visible()
    page.keyboard.press("Escape")
    expect(tile(page, "foto-0001")).to_be_focused()


@pytest.mark.parametrize("height", [800, 900, 901])
def test_everything_fits_on_a_laptop(app, page, height):
    page.set_viewport_size({"width": 1440, "height": height})
    for kind in ("Photo", "Note"):
        page.get_by_role("radio", name=kind).click()
        needed, visible = page.locator(".controls").evaluate(
            "area => [area.scrollHeight, area.clientHeight]"
        )
        assert needed <= visible
    page.get_by_role("button", name="Settings").click()
    dialog = page.get_by_role("dialog")
    height, visible = dialog.evaluate("area => [area.scrollHeight, area.clientHeight]")
    assert height <= visible


def test_an_open_page_follows_an_update(app, page, monkeypatch):
    def pass_on(socket) -> None:
        sockets.append(socket)
        socket.connect_to_server()

    def connect_again() -> None:
        sockets[-1].close()
        with page.expect_response("**/api/key"):
            page.wait_for_timeout(2500)
        page.wait_for_timeout(500)

    def is_old() -> bool:
        return page.evaluate("() => window.isOld === true")

    sockets = []
    page.route_web_socket(re.compile("/api/events"), pass_on)
    for seed in (1, 2):
        put(app, f"foto-000{seed}", seed)
    page.reload()
    tile(page, "foto-0002").click()
    page.keyboard.press("i")
    page.evaluate("() => { window.isOld = true; }")
    connect_again()
    assert is_old()  # the app was only started again
    details = page.locator(".details")
    details.get_by_label("Taken").fill("Oma 1974")
    details.get_by_role("textbox", name="Note").click()  # the date is refused
    page.keyboard.type("At the lake")
    web = importlib.import_module("photo_scanner.app")
    monkeypatch.setattr(web, "PAGE", "another one")
    connect_again()
    assert is_old()
    page.keyboard.press("Tab")
    until(lambda: photos(app)["foto-0002"]["note"] == "At the lake", "it is not saved")
    page.wait_for_timeout(300)
    assert is_old()  # the refused date would be lost
    details.get_by_label("Taken").fill("1974")
    page.get_by_role("button", name="Settings").click()
    until(lambda: photos(app)["foto-0002"]["taken"] == "1974", "it is not saved")
    page.wait_for_timeout(300)
    assert is_old()
    page.get_by_role("dialog").get_by_role("button", name="Done").click()
    page.wait_for_function("() => !window.isOld")
    expect(page.locator(".toolbar b")).to_have_text("foto-0002.tif")
    page.wait_for_timeout(2000)
    page.evaluate("() => { window.isOld = true; }")
    connect_again()
    assert is_old()  # the new page belongs to the app


def test_what_is_typed_without_a_connection_is_saved_later(app, page):
    is_down = False

    def pass_on(socket) -> None:
        sockets.append(socket)
        if is_down:
            socket.close()
        else:
            socket.connect_to_server()

    sockets = []
    page.route_web_socket(re.compile("/api/events"), pass_on)
    for seed in (1, 2):
        put(app, f"foto-000{seed}", seed)
    page.reload()
    sort_by(page, "Name")
    tile(page, "foto-0001").click()
    page.keyboard.press("i")
    is_down = True
    page.route("**/api/**", lambda route: route.abort())
    sockets[-1].close()
    lost = page.locator("#snackbar").get_by_text("No connection to the app")
    expect(lost).to_be_visible()
    expect(page.locator("#side [data-action=scan]")).to_be_disabled()
    note = page.locator(".details").get_by_role("textbox", name="Note")
    note.fill("Oma at the lake")
    note.press("Tab")
    page.get_by_role("button", name="Next photo").click()
    page.get_by_role("button", name="Previous photo").click()
    expect(note).to_have_value("Oma at the lake")
    is_down = False
    page.unroute("**/api/**")
    expect(lost).to_have_count(0)

    def is_saved() -> bool:
        page.wait_for_timeout(20)  # Playwright only lets the connection through while it waits
        return photos(app)["foto-0001"]["note"] == "Oma at the lake"

    until(is_saved, "it is not saved")
    expect(note).to_have_value("Oma at the lake")


# --- Overview ---------------------------------------------------------------------------


@pytest.fixture
def album(app, page):
    """A folder with many finished photos. They have a size like all from the app, otherwise the
    rows change whenever another preview is there. They were scanned together, so the last name
    comes first."""
    for n in range(1, 61):
        name = f"foto-{n:04}"
        entry = {"file": f"{name}-1.tif", "scanned": "2026-12-01 10:00:00", "position_mm": [n, 1]}
        app.library.write_sidecar(name, {"master": {"size_mm": [70, 50]}, "scans": [entry]})
        put(app, name, 4 * n)
    app.emit_photos()
    expect(page.locator(".item")).to_have_count(60)
    return page.locator("[data-scroll=grid]")


def shown(page):
    """The photos in the order in which the overview shows them."""
    return page.locator(".item .open")


def expect_order(page, *numbers: int) -> None:
    labels = [re.compile(f"foto-{n:04}$") for n in numbers]
    expect(page.locator(".item .name")).to_have_text(labels)


@pytest.fixture
def mixed(app, page):
    """Photos by the time of their first scan: 2 and 3 together, then 1, 5 and 4."""
    scanned = {
        1: ["2026-12-03 10:00:00"],
        2: ["2026-12-01 10:00:00", "2026-12-24 10:00:00"],
        3: ["2026-12-01 10:00:00"],
        4: ["2026-12-05 10:00:00"],
    }
    taken = {1: "1974-06", 2: "", 3: "1960/1965", 4: "1974", 5: ""}
    for n in range(1, 6):
        name = f"foto-{n:04}"
        entries = [
            {"file": f"{name}-{number}.tif", "scanned": when, "position_mm": [n, number]}
            for number, when in enumerate(scanned.get(n, []), 1)
        ]
        sidecar = {"master": {"size_mm": [70, 50]}, "taken": taken[n], "scans": entries}
        app.library.write_sidecar(name, sidecar)
        path = put(app, name, 40 * n)
        # Only the fifth has no other time.
        os.utime(path, (0, datetime(2026, 12, 4, 10).timestamp()))
    app.emit_photos()
    expect(page.locator(".item")).to_have_count(5)


def sort_by(page, name: str) -> None:
    page.locator(".sort > .button").click()
    page.get_by_role("menuitemradio", name=name).click()
    expect(page.locator(".sort .menu")).to_have_count(0)  # the photos have their new places then


def test_sorts_the_photos(app, page, mixed):
    button, reverse = page.locator(".sort > .button"), page.get_by_role("button", name="Reverse")
    expect(button).to_have_text("Last scanned")
    expect_order(page, 4, 5, 1, 3, 2)
    reverse.click()
    expect_order(page, 2, 3, 1, 5, 4)
    sort_by(page, "Date taken")
    expect_order(page, 1, 4, 3, 2, 5)
    reverse.click()
    expect_order(page, 3, 4, 1, 2, 5)  # those without a date are still at the end
    page.reload()
    expect(button).to_have_text("Date taken")
    expect_order(page, 3, 4, 1, 2, 5)
    sort_by(page, "Name")
    expect_order(page, 1, 2, 3, 4, 5)
    reverse.click()
    expect_order(page, 5, 4, 3, 2, 1)


def test_everything_follows_the_order(app, page, mixed):
    page.locator("#search").fill("19")
    expect_order(page, 4, 1, 3)
    page.locator("#search").fill("")
    title = page.locator(".toolbar b")
    tile(page, "foto-0004").click()
    for n in (5, 1, 3):
        page.keyboard.press("ArrowRight")
        expect(title).to_have_text(f"foto-{n:04}.tif")
    page.keyboard.press("ArrowLeft")
    expect(title).to_have_text("foto-0001.tif")
    page.keyboard.press("Delete")
    page.get_by_role("alertdialog").get_by_role("button", name="Delete").click()
    expect(title).to_have_text("foto-0003.tif")
    page.keyboard.press("Escape")
    expect_order(page, 4, 5, 3, 2)
    page.get_by_role("button", name="Select", exact=True).nth(0).click()
    page.get_by_role("button", name="Select", exact=True).nth(2).click(modifiers=["Shift"])
    expect(page.locator(".item.selected .name")).to_have_text(
        ["foto-0004", "foto-0005", "foto-0003"]
    )


def top(album) -> float:
    return album.evaluate("area => area.scrollTop")


def in_view(photo) -> bool:
    return photo.evaluate("""tile => {
        const [one, area] = [tile, tile.closest('[data-scroll]')]
            .map((element) => element?.getBoundingClientRect());
        if (!area) return false;  // it is being replaced
        return one.top >= area.top && one.bottom <= area.bottom;
    }""")


def test_goes_back_to_the_same_place(page, album):
    album.evaluate("area => area.scrollTo(0, 700)")
    until(lambda: top(album) == 700, "it does not scroll")
    tile(page, "foto-0031").evaluate("tile => tile.click()")
    page.keyboard.press("Escape")
    expect(tile(page, "foto-0031")).to_be_visible()
    assert top(album) == pytest.approx(700, abs=1)
    tile(page, "foto-0031").evaluate("tile => tile.click()")
    for n in range(30, 0, -1):  # go on from photo to photo
        page.keyboard.press("ArrowRight")
        expect(page.locator(".toolbar b")).to_have_text(f"foto-{n:04}.tif")
    page.go_back()
    expect(tile(page, "foto-0001")).to_be_visible()
    assert in_view(tile(page, "foto-0001"))


def test_goes_back_to_the_same_place_among_folders(app, page):
    for n in range(1, 121):
        app.new_folder("", f"Album {n}")
    area = page.locator("[data-scroll=grid]")
    expect(page.locator(".folder")).to_have_count(120)
    for go_back in (page.go_back, page.get_by_role("button", name="Up one level").click):
        area.evaluate("area => area.scrollTo(0, 500)")
        page.get_by_role("button", name="Album 77", exact=True).evaluate("folder => folder.click()")
        expect(page.locator("[aria-current=page]")).to_have_text("Album 77")
        go_back()
        expect(page.locator(".folder")).to_have_count(120)
        assert top(area) == pytest.approx(500, abs=1)


def place_in(album, photo) -> float:
    """How far a photo is below the upper edge of the overview."""
    return photo.bounding_box()["y"] - album.bounding_box()["y"]


@pytest.mark.parametrize("direction", ["down", "up"])
def test_new_scans_are_in_view(app, page, album, direction):
    if direction == "up":
        page.get_by_role("button", name="Reverse order").click()
        expect(shown(page).nth(59)).to_have_attribute("aria-label", "Open foto-0060")
    app.scanner.lay(draw_photo(), 2)
    album.evaluate("area => area.scrollTo(0, 700)")
    until(lambda: top(album) == 700, "it does not scroll")
    scan(page, app)
    new = shown(page).nth(0 if direction == "down" else 60)
    expect(new).to_have_attribute("aria-label", "Open foto-0061")
    until(lambda: in_view(tile(page, "foto-0061")), "the new photo is not in view")
    app.scanner.lay(draw_photo(seed=2), 0)

    def look_at_others() -> None:
        app.scanner.on_line = lambda: None
        looked.wait(20)

    looked = threading.Event()
    app.scanner.on_line = look_at_others
    page.locator("#side").get_by_role("button", name="Scan", exact=True).click()
    # The page follows every scan that begins, until somebody looks at something else after that.
    expect(page.locator("#side").get_by_role("button", name="Stop")).to_be_visible()
    page.wait_for_timeout(800)  # its own movement to the scan before counts for a moment
    album.evaluate("area => area.scrollTo(0, 300)")
    until(lambda: top(album) == 300, "it does not scroll")
    before = place_in(album, tile(page, "foto-0014"))
    looked.set()
    expect(tile(page, "foto-0062")).to_have_count(1, timeout=30_000)
    wait(app)
    assert not in_view(tile(page, "foto-0062"))
    # It may stand in the next row now, but the overview has not moved on.
    assert place_in(album, tile(page, "foto-0014")) == pytest.approx(before, abs=250)


def test_the_overview_stays_where_it_is(app, page, album):
    """Although several rows come before the photos that are looked at."""
    album.evaluate("area => area.scrollTo(0, 700)")
    until(lambda: top(album) == 700, "it does not scroll")
    before = place_in(album, tile(page, "foto-0030"))
    for n in range(61, 85):
        app.library.write_sidecar(f"foto-{n:04}", {"master": {"size_mm": [70, 50]}})
        put(app, f"foto-{n:04}", n)
    app.library.look_again()
    app.emit_photos()
    expect(page.locator(".item")).to_have_count(84)
    assert top(album) > 1000
    assert place_in(album, tile(page, "foto-0030")) == pytest.approx(before, abs=250)


def test_the_arrows_keep_the_order_while_dates_are_entered(app, page, album):
    title, details = page.locator(".toolbar b"), page.locator(".details")

    def step(name: str, *titles: str) -> None:
        for one in titles:
            page.get_by_role("button", name=f"{name} photo").click()
            expect(title).to_have_text(f"{one}.tif")

    def enter(label: str, value: str, name: str) -> None:
        details.get_by_label(label, exact=True).fill(value)
        page.keyboard.press("Tab")
        until(lambda: photos(app).get(name, {}).get(label.lower()) == value, "it is not saved")

    sort_by(page, "Date taken")
    page.get_by_role("button", name="No date").click()
    tile(page, "foto-0058").click()
    page.keyboard.press("i")
    enter("Taken", "1974", "foto-0058")
    step("Next", "foto-0059")
    enter("Name", "Rome", "Rome")
    step("Next", "foto-0060")
    step("Previous", "Rome", "foto-0058")  # although it has a date now
    put(app, "foto-0061")
    app.delete_photos(["foto-0057"])
    app.show_photos()
    app.emit({"type": "message", "key": "described"})  # comes after the photos
    expect(page.locator("#snackbar")).to_contain_text("Saved")
    step("Previous", "foto-0056")
    step("Next", "foto-0058", "Rome", "foto-0060", "foto-0061")
    expect(page.get_by_role("button", name="Next photo")).to_have_count(0)
    page.get_by_role("button", name="Back to overview").click()
    until(lambda: in_view(tile(page, "foto-0061")), "the last photo is not in view")
    page.get_by_role("button", name="No date").click()
    expect(shown(page).first).to_have_attribute("aria-label", "Open foto-0058")
    tile(page, "foto-0061").click()
    enter("Taken", "1980", "foto-0061")
    page.get_by_role("button", name="Back to overview").click()
    expect(shown(page).first).to_have_attribute("aria-label", "Open foto-0061")
    until(lambda: in_view(tile(page, "foto-0061")), "the last photo is not in view")


def test_tiles_stay_while_others_change(app, page, album):
    first = page.locator(".item").first
    first.locator("img").evaluate("image => (image.isTheSame = true)")
    app.update_photo("foto-0002", note="Oma")
    expect(page.get_by_title("Oma")).to_be_visible()
    page.locator("#zoom").fill("300")
    page.get_by_role("button", name="Select", exact=True).nth(2).click()
    assert first.locator("img").evaluate("image => image.isTheSame")


def test_a_picture_from_elsewhere_is_shown_as_a_whole(app, page):
    path = app.library.folder / "Rome.tif"
    images.write(path, np.zeros((60, 30, 3), np.uint8), None, "tiff")
    app.emit_photos()
    thumb = page.locator(".thumb")
    expect(thumb).to_have_css("width", "80px")  # half as wide as the height of 160 px
    page.reload()
    expect(thumb).to_have_css("width", "80px")


def test_tiles_show_the_date(app, page, album):
    height = page.locator(".item").first.bounding_box()["height"]
    app.update_photo("foto-0060", taken="1960–1965")
    app.update_photo("foto-0059", taken="04.1996")
    expect(page.locator(".item").nth(0)).to_contain_text("1960–1965")
    expect(page.locator(".item").nth(1)).to_contain_text("April 1996")
    assert page.locator(".item").first.bounding_box()["height"] == height


def test_rows_are_filled_to_the_edge(page, album):
    rows = album.evaluate("""area => Object.values(Object.groupBy(
        [...area.querySelectorAll('.thumb')].map((e) => e.getBoundingClientRect()), ({ top }) => top
    )).map((row) => [row.at(-1).right, new Set(row.map(({ height }) => height)).size])""")
    right = album.evaluate("area => area.querySelector('.grid').getBoundingClientRect().right")
    assert len(rows) > 5
    for edge, heights in rows[:-1]:
        assert edge == pytest.approx(right, abs=1) and heights == 1


def test_a_filter_takes_photos_out_of_the_selection(app, page, album):
    page.get_by_role("button", name="No date").click()
    for n in (0, 1):
        page.get_by_role("button", name="Select", exact=True).nth(n).click()
    expect(page.locator(".selection")).to_contain_text("2 selected")
    app.update_photo("foto-0060", taken="1965")
    expect(page.locator(".selection")).to_contain_text("1 selected")


def test_a_photo_that_is_left_out_is_marked(app, page):
    one, other = (draw_photo(80, 60, seed=seed) for seed in (1, 2))
    lay_together(app, (one, 80, 60, 0))
    scan(page, app)
    lay_together(app, (one, 80, 60, 0), (other, 80, 170, 0))
    scan(page, app)
    start = page.locator(".start")
    expect(start).to_contain_text("foto-0001 is already scanned like this and was left out.")
    expect(page.locator(".live polygon")).to_have_count(2)
    expect(page.locator(".live .left-out")).to_have_count(1)
    expect(page.get_by_role("button", name="Scan anyway")).to_have_count(0)
    scan(page, app)
    expect(start).to_contain_text("foto-0001, foto-0002 are already scanned like this.")
    expect(page.locator(".live .left-out")).to_have_count(0)
    start.get_by_role("button", name="Close").click()
    expect(start.get_by_role("alert")).to_have_count(0)
    expect(page.get_by_role("button", name="Scan anyway")).to_have_count(0)
    scan(page, app)
    scan(page, app, "Scan anyway")
    assert [len(photo["scans"]) for photo in photos(app).values()] == [2, 2]


def test_asks_whether_a_photo_at_the_edge_is_scanned(app, page, carriage_home):
    lay_together(app, (draw_photo(80, 60), 34, 100, 0))
    side = page.locator("#side")
    side.get_by_role("button", name="Scan", exact=True).click()
    anyway = side.get_by_role("button", name="Scan anyway")
    expect(anyway).to_be_visible()
    expect(side.get_by_role("alert")).to_contain_text("A photo lies at the edge")
    until(lambda: app.scanner_state()["phase"] == "returning", "the scan does not end")
    expect(side.locator("[data-status]")).to_have_text("")  # and not that the next one can come
    expect(side.locator(".live path")).not_to_have_count(0)
    carriage_home.set()
    wait(app)
    assert not photos(app)
    anyway.click()
    expect(anyway).to_have_count(0)
    expect(tile(page, "foto-0001")).to_be_visible()
    expect(side.get_by_role("alert")).to_have_count(0)
    wait(app)
    page.get_by_role("button", name="To check (1)").click()
    expect(page.locator(".to-check")).to_have_text("Cut off")
    page.get_by_role("button", name="Edges are fine").click()
    expect(page.locator(".item")).to_have_count(0)


def test_an_unclear_crop_is_confirmed_on_the_tile(app, page):
    app.scanner.glass[:] = np.float32(WHITE_PAPER) * 65535  # a page like the paper of the photo
    photo = (draw_snow() * 65535).astype(np.uint16)
    app.scanner.glass[500 : 500 + photo.shape[0], 500 : 500 + photo.shape[1]] = photo
    scan(page, app)
    page.get_by_role("button", name="To check (1)").click()
    expect(page.locator(".to-check")).to_have_text("Check the crop")
    page.get_by_role("button", name="Crop is fine").click()
    expect(page.locator(".item")).to_have_count(0)


def test_an_open_photo_shows_only_its_own_scans(app, page, monkeypatch):
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    tile(page, "foto-0001").click()
    go_on = threading.Event()
    recognise = app._recognise
    monkeypatch.setattr(app, "_recognise", lambda *args: (go_on.wait(20), recognise(*args)))
    app.scanner.lay(draw_photo(seed=2), 0)
    app.request(Request("auto"))
    until(lambda: app.photos_state()["pending"], "nothing is waiting")
    page.wait_for_timeout(300)
    expect(page.locator(".strip .tile")).to_have_count(4)  # master, scan, and two to add more
    go_on.set()
    wait(app)


@pytest.fixture
def recognising(app, monkeypatch):
    """Comparing a scan with the photos lasts until this is set."""
    go_on, recognise = threading.Event(), app._recognise
    monkeypatch.setattr(app, "_recognise", lambda *args: (go_on.wait(60), recognise(*args)))
    yield go_on
    go_on.set()


def scans_wait(app, count: int) -> list[dict]:
    """Those that have no photo yet, as soon as there are so many of them."""

    def is_there() -> bool:
        return len(app._unassigned) == count and app.scanner_state()["phase"] == "idle"

    until(is_there, "no scan is waiting")
    return app.photos_state()["pending"]


def test_a_note_goes_to_the_first_of_two_waiting_photos(app, page, recognising):
    lay_together(app, (draw_photo(), 60, 60, 0), (draw_photo(seed=2), 60, 180, 0))
    page.locator("#side").get_by_role("button", name="Scan", exact=True).last.click()
    first = scans_wait(app, 2)[0]["capture"]
    waiting = page.get_by_role("button", name="Open Photo")
    expect(waiting).to_have_count(2)
    page.locator(f'.open[data-value=".{first}"]').click()
    expect(page.locator(".stage .busy").last).to_contain_text("Processing")
    for name in ("Delete photo", "Download as JPG", "Turn photo left"):
        expect(page.get_by_role("button", name=name)).to_be_disabled()
    page.get_by_role("button", name="Next photo").or_(
        page.get_by_role("button", name="Previous photo")
    ).click()
    assert first not in page.url
    page.keyboard.press("Escape")
    page.locator(f'.open[data-value=".{first}"]').click()
    page.locator(".strip").get_by_role("button", name="Scan note").click()
    page.locator("#side").get_by_role("button", name="Scan note").click()
    scans_wait(app, 3)
    expect(page.locator(".strip .tile:not(.add)")).to_have_count(3)  # master, scan and note
    page.locator(".strip").get_by_role("button", name="Scan note").click()
    assert "#" not in page.url
    recognising.set()
    until(lambda: len(photos(app)) == 2, "they have no photos")
    wait(app)
    name = next(
        name for name, photo in photos(app).items() if photo["scans"][0]["capture"] == first
    )
    assert {one: len(photo["notes"]) for one, photo in photos(app).items()} == {
        "foto-0001": int(name == "foto-0001"),
        "foto-0002": int(name == "foto-0002"),
    }
    expect(page.locator(".toolbar b")).to_have_text("Scan note")  # another one can follow
    expect(page.locator(".noted")).to_contain_text(name)
    assert page.url.endswith(f"#{name}")


@pytest.mark.parametrize("is_known", [True, False])
def test_what_is_typed_stays_when_a_photo_gets_its_name(app, page, recognising, is_known):
    if is_known:
        recognising.set()
        app.scanner.lay(draw_photo(), 0)
        scan(page, app)
        app.update_photo("foto-0001", None, "Old", None, ["Ulla"])
        recognising.clear()
    app.scanner.lay(draw_photo(), 182)
    page.locator("#side").get_by_role("button", name="Scan", exact=True).last.click()
    scans_wait(app, 1)
    page.get_by_role("button", name="Open Photo").click()
    page.keyboard.press("i")
    details = page.locator(".details")
    expect(details.get_by_role("textbox", name="Name", exact=True)).to_be_disabled()
    details.get_by_label("Taken").fill("1974")
    details.get_by_role("textbox", name="Tags").click()
    page.keyboard.type("Oma")
    page.keyboard.press("Enter")
    note = details.get_by_role("textbox", name="Note")
    note.fill("At the")
    page.keyboard.press("Tab")
    until(lambda: app.photos_state()["pending"][0]["texts"].get("note"), "nothing was saved")
    note.click()
    page.keyboard.press("End")
    page.keyboard.type(" lake")
    recognising.set()
    until(lambda: photos(app), "it has no photo")
    wait(app)
    page.wait_for_function("location.hash.startsWith('#foto-0001')")
    expect(note).to_be_focused()
    page.keyboard.type("s")
    page.keyboard.press("Tab")
    wanted = ("Old\nAt the lakes", ["Ulla", "Oma"]) if is_known else ("At the lakes", ["Oma"])
    until(
        lambda: (photos(app)["foto-0001"]["note"], photos(app)["foto-0001"]["tags"]) == wanted,
        "something is lost",
    )
    assert photos(app)["foto-0001"]["taken"] == "1974"
    expect(note).to_have_value(wanted[0])
    shown = "foto-0001-2.tif" if is_known else "foto-0001.tif"
    expect(page.locator(".toolbar b")).to_have_text(shown)


def test_the_open_photo_gets_the_note_of_the_button(app, page):
    app.scanner.lay(draw_photo(), 0)
    scan(page, app)
    tile(page, "foto-0001").click()
    app.scanner.lay(draw_photo(seed=2), 0)
    app.request(Request("photo"))
    until(lambda: len(photos(app)) == 2, "there is no other photo")
    wait(app)
    page.locator("#side").get_by_role("radio", name="Note").click()
    expect(page.locator(".noted")).to_contain_text("foto-0001")
    app.request(Request("note"))  # like the button on the scanner
    until(lambda: photos(app)["foto-0001"]["notes"], "it went to the other photo")
    wait(app)
    page.keyboard.press("Escape")
    page.locator("#side").get_by_role("radio", name="Note").click()
    expect(page.locator(".noted")).to_contain_text("foto-0002")
    until(lambda: app.photos_state()["noted"] == "foto-0002", "the app does not know it")
    page.reload()  # its window was another one
    tile(page, "foto-0001").click()
    until(lambda: app.photos_state()["noted"] == "foto-0001", "the app does not know it")


def test_a_date_is_cleared_while_a_photo_gets_its_name(app, page, recognising):
    app.scanner.lay(draw_photo(), 0)
    page.locator("#side").get_by_role("button", name="Scan", exact=True).last.click()
    scans_wait(app, 1)
    page.get_by_role("button", name="Open Photo").click()
    page.keyboard.press("i")
    taken = page.locator(".details").get_by_label("Taken")
    taken.fill("1965")
    page.keyboard.press("Tab")
    until(lambda: app.photos_state()["pending"][0]["texts"].get("taken"), "nothing was saved")
    held = []
    page.route(re.compile("/api/pending/[^/]+$"), held.append)  # not the previews
    taken.fill("")
    page.keyboard.press("Tab")
    until(lambda: held or page.wait_for_timeout(50), "nothing was sent")
    recognising.set()
    until(lambda: photos(app), "it has no photo")
    wait(app)
    assert photos(app)["foto-0001"]["taken"] == "1965"
    held[0].continue_()
    until(lambda: not photos(app)["foto-0001"]["taken"], "the date is still there")
    expect(taken).to_have_value("")


def test_a_question_deletes_only_what_it_is_about(app, page):
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    app.scanner.lay(draw_photo(), 181)
    scan(page, app)
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Scan 1").click()
    page.get_by_role("button", name="Delete this scan").click()
    app.request(Request("note", "foto-0001"))  # it is shown as soon as it is there
    until(lambda: photos(app)["foto-0001"]["notes"], "there is no note")
    wait(app)
    expect(page.locator(".toolbar b")).to_have_text("foto-0001-note-1.tif")
    page.get_by_role("alertdialog").get_by_role("button", name="Delete").click()
    until(lambda: len(photos(app)["foto-0001"]["scans"]) == 1, "nothing was deleted")
    wait(app)
    assert [entry["file"] for entry in photos(app)["foto-0001"]["scans"]] == ["foto-0001-2.tif"]
    assert len(photos(app)["foto-0001"]["notes"]) == 1


def test_a_crop_is_refused_if_the_scan_is_another_one(app, page):
    for place in (2, 181):
        app.scanner.lay(draw_photo(), place)
        scan(page, app)
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Crop and rotate").click()
    app.split("foto-0001", "foto-0001-1.tif")  # in another window
    wait(app)
    before = photos(app)["foto-0001"]["master"]["crop_mm"]
    page.get_by_role("button", name="Save", exact=True).click()
    expect(page.locator("body")).to_contain_text("foto-0001 was changed in the meantime")
    assert photos(app)["foto-0001"]["master"]["crop_mm"] == before


def test_a_crop_is_found_again(app, page, monkeypatch):
    with monkeypatch.context() as patch:
        find = processing.find_geometry
        patch.setattr(  # of an earlier version
            processing, "find_geometry", lambda *args: replace(find(*args), crop=(3, 3, 50, 45))
        )
        for seed in (1, 2):
            app.scanner.lay(draw_photo(seed=seed), 1)
            scan(page, app)
    old = [3, 3, 50, 45]
    assert [photo["master"]["crop_mm"] for photo in photos(app).values()] == [old, old]
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Crop and rotate").click()
    frame = page.locator(".crop")
    before = frame.bounding_box()
    page.get_by_role("button", name="Automatic", exact=True).click()
    until(lambda: frame.bounding_box() != before, "the frame is the same")
    assert photos(app)["foto-0001"]["master"]["crop_mm"] == old  # until it is saved
    page.get_by_role("button", name="Save", exact=True).click()
    until(lambda: photos(app)["foto-0001"]["master"]["crop_mm"] != old, "nothing was saved")
    wait(app)
    assert not photos(app)["foto-0001"]["master"]["edited"]

    page.keyboard.press("Escape")
    page.keyboard.press("Control+a")
    page.get_by_role("button", name="Detect crop again").click()
    expect(page.locator("#snackbar")).to_contain_text("Crop changed")
    assert photos(app)["foto-0002"]["master"]["crop_mm"] != old
    expect(page.locator(".selection")).to_have_count(0)
    page.locator("#snackbar").get_by_role("button", name="Undo").click()
    until(lambda: photos(app)["foto-0002"]["master"]["crop_mm"] == old, "it was not taken back")
    wait(app)


def test_what_waits_follows_its_photo(app, page):
    """The settings of two photos wait for those of a third one. One of the two gets another name,
    and the other one is deleted and a new photo is called like it."""
    for seed in (1, 2, 3):
        app.scanner.lay(draw_photo(seed=seed), 1)
        scan(page, app)
    held = []
    page.route("**/photos/freshen", lambda route: route.continue_() if held else held.append(route))

    def save(name: str, contrast: int) -> None:
        tile(page, name).click()
        page.get_by_role("button", name="Freshen up").click()
        page.locator("[data-freshen=contrast]").fill(str(contrast))
        page.get_by_role("button", name="Save", exact=True).click()
        expect(page.locator(".edit")).to_have_count(0)
        page.keyboard.press("Escape")

    save("foto-0001", 10)
    until(lambda: held or page.wait_for_timeout(50), "nothing was sent")
    tile(page, "foto-0002").click()
    page.get_by_role("button", name="Crop and rotate").click()
    page.get_by_role("slider").first.fill("20")
    page.get_by_role("button", name="Save", exact=True).click()
    page.keyboard.press("i")
    page.locator(".details").get_by_role("textbox", name="Name", exact=True).fill("Garden")
    page.keyboard.press("Tab")
    until(lambda: "Garden" in photos(app), "it has no other name")
    page.get_by_role("button", name="Back to overview").click()
    save("foto-0003", 30)
    tile(page, "foto-0003").click()
    page.keyboard.press("Delete")
    page.get_by_role("alertdialog").get_by_role("button", name="Delete").click()
    until(lambda: "foto-0003" not in photos(app), "nothing was deleted")
    app.scanner.lay(draw_photo(seed=4), 1)
    app.request(Request("photo"))
    wait(app)
    new = next(name for name in photos(app) if name.startswith("foto-") and name != "foto-0001")
    if new != "foto-0003":
        app.update_photo(new, "foto-0003")
    held[0].continue_()
    until(lambda: photos(app)["Garden"]["master"].get("edited"), "the crop is lost")
    expect(page.locator("#snackbar")).to_contain_text("foto-0003 was changed in the meantime")
    wait(app)
    assert photos(app)["foto-0001"]["master"]["freshen"]["contrast"] == 10
    assert "freshen" not in photos(app)["foto-0003"]["master"]


def test_raw_scans_that_are_not_shown_are_not_deleted(app, page):
    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed), 1)
        scan(page, app)
    app.keep_scans(["foto-0001"], True)
    page.get_by_role("button", name="More").click()
    page.get_by_role("menuitem", name="Delete raw scans").click()
    delete = page.locator("[data-action=ask-delete-raws]")
    expect(delete).to_have_text(re.compile("of 1 photo"))
    page.get_by_role("button", name="1 kept").click()
    expect(delete).to_be_disabled()
    page.get_by_role("button", name="1 kept").click()
    delete.click()
    page.get_by_role("alertdialog").get_by_role("button", name="Delete raw scans").click()
    until(lambda: not photos(app)["foto-0002"]["scans"], "nothing was deleted")
    assert photos(app)["foto-0001"]["scans"]


def test_deletes_the_selected_photos_with_the_keyboard(app, page, album):
    expect(page.locator(".count")).to_have_text("60 photos")
    for n in (0, 1):
        page.get_by_role("button", name="Select", exact=True).nth(n).click()
    page.keyboard.press("Delete")
    question = page.get_by_role("alertdialog")
    expect(question).to_contain_text("Delete 2 photos?")
    question.get_by_role("button", name="Delete").click()
    expect(page.locator(".count")).to_have_text("58 photos")
    page.locator("#search").fill("foto-001")
    expect(page.locator(".count")).to_have_text("10 of 58 photos")


def test_a_line_separates_what_looks_like_one_photo(app, page):
    lay_together(app, (draw_photo(), 80, 60, 0), (draw_photo(seed=7), 80, 105, 0))
    scan(page, app)
    expect(page.locator(".start").get_by_role("alert")).to_contain_text("too close together")
    scan(page, app, "Scan anyway")
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Scan 1").click()
    page.get_by_role("button", name="Separate photos in this scan").click()
    line = page.get_by_role("group", name="Line between the photos")
    expect(line).to_be_visible()
    save = page.get_by_role("button", name="Separate", exact=True)

    def angle() -> float:
        return line.evaluate("line => Math.round(new DOMMatrix(line.style.transform).b * 1000)")

    level = angle()
    page.get_by_role("button", name="90° to the right").click()
    assert abs(angle() - level) > 900
    for _ in range(3):
        page.get_by_role("button", name="90° to the right").click()
    assert angle() == level
    end = page.get_by_role("button", name="End of the line").last
    box = end.bounding_box()
    page.mouse.move(box["x"] + 12, box["y"] + 12)
    page.mouse.down()
    page.mouse.move(box["x"] + 12, box["y"] + 72)
    page.mouse.up()
    assert angle() != level
    for _ in range(6):
        page.keyboard.press("Shift+ArrowUp")
    assert abs(angle() - level) <= 5
    page.mouse.move(box["x"] - 200, box["y"] + 80)
    page.mouse.wheel(0, -400)
    expect(page.locator(".stage.zoomed")).to_be_visible()
    expect(end).to_be_in_viewport()  # also if the end of the picture is not
    save.click()
    until(lambda: len(photos(app)) == 2, "nothing was separated")
    wait(app)
    assert [len(photo["scans"]) for photo in photos(app).values()] == [1, 1]


def test_describes_all_photos_at_once(app, page, album):
    app.update_photo("foto-0002", taken="1965")
    page.keyboard.press("Control+a")
    expect(page.locator(".selection")).to_contain_text("60 selected")
    page.get_by_role("button", name="Add date, tags and note").click()
    dialog = page.get_by_role("dialog")
    expect(dialog.get_by_role("heading")).to_have_text("Describe 60 photos")
    expect(dialog.get_by_label("Taken")).to_be_focused()
    page.keyboard.type("1974")
    expect(dialog).to_contain_text("Replaces the date of one photo")
    dialog.get_by_role("button", name="Save").click()
    expect(page.locator(".item").nth(59)).to_contain_text("1974")
    page.locator("#snackbar").get_by_role("button", name="Undo").click()
    expect(page.locator(".item").nth(59)).not_to_contain_text("1974")
    assert [photo["taken"] for photo in photos(app).values()] == ["", "1965", *[""] * 58]


def test_empties_only_what_the_trash_has_shown(app, page):
    for name in ("Garden", "House"):
        put(app, name)
    app.delete_photos(["Garden"])
    page.get_by_role("button", name="Trash").click()
    page.get_by_role("button", name="Empty trash").click()
    question = page.get_by_role("alertdialog")
    expect(question).to_contain_text("Delete 1 entry forever?")
    app.delete_photos(["House"])  # in another window
    expect(page.locator(".trash li")).to_have_count(2)
    question.get_by_role("button", name="Empty trash").click()
    expect(page.locator(".trash li")).to_have_count(1)
    expect(page.locator(".trash li")).to_contain_text("House")


def test_goes_on_after_deleting(app, page, album):
    tile(page, "foto-0059").click()
    page.keyboard.press("Delete")
    expect(page.get_by_role("alertdialog")).to_contain_text("goes to the trash")
    page.get_by_role("alertdialog").get_by_role("button", name="Delete").click()
    expect(page.locator(".toolbar b")).to_have_text("foto-0058.tif")
    page.get_by_role("button", name="Previous photo").click()
    expect(page.locator(".toolbar b")).to_have_text("foto-0060.tif")
    expect(page.get_by_role("button", name="Previous photo")).to_have_count(0)
    page.keyboard.press("ArrowLeft")
    expect(page.locator(".toolbar b")).to_have_text("foto-0060.tif")


# --- One photo --------------------------------------------------------------------------


def test_turning_is_seen_at_once_and_clicks_add_up(app, page, monkeypatch):
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    before = images.read(app.library.folder / "foto-0001.tif")
    go_on, asked = threading.Event(), []
    make, turn = app._make_master, app.turn
    monkeypatch.setattr(app, "_make_master", lambda *args: (go_on.wait(20), make(*args))[1])
    monkeypatch.setattr(app, "turn", lambda *args: (asked.append(args[1]), turn(*args)))
    tile(page, "foto-0001").click()
    right = page.get_by_role("button", name="Turn photo right")
    picture = page.locator(".stage > img")
    right.dblclick()  # two single ones may be too far apart on a busy computer
    expect(picture).to_have_class(re.compile("turn-180"))
    until(lambda: asked == [180], "both clicks are one request")
    right.click()  # the master is not ready yet
    expect(picture).to_have_class(re.compile("turn-270"))
    page.wait_for_timeout(600)
    assert asked == [180]
    go_on.set()
    until(lambda: asked == [180, 90], "the last click was forgotten")
    wait(app)
    expect(picture).not_to_have_class(re.compile("turn-"))
    turned = images.read(app.library.folder / "foto-0001.tif")
    assert np.array_equal(turned, np.rot90(before, -3))


def test_photos_are_freshened_up_each_in_its_own_way(app, page):
    for seed, light in ((1, 1.0), (2, 0.4)):
        app.scanner.lay(draw_photo(seed=seed) * np.float32(light), 1)
        scan(page, app)
    sort_by(page, "Name")
    for n in (0, 1):
        page.get_by_role("button", name="Select", exact=True).nth(n).click()
    page.get_by_role("button", name="Freshen up").click()
    brightness = page.locator("[data-freshen=brightness]")
    page.get_by_role("button", name="Adjust automatically").click()
    own = [app.plain(name).suggested()["brightness"] for name in photos(app)]
    expect(brightness).to_have_value(str(own[0]))
    page.get_by_role("button", name="Next photo").click()
    expect(brightness).to_have_value(str(own[1]))
    page.locator("[data-freshen=contrast]").fill("60")
    page.get_by_role("button", name="Save for 2 photos").click()
    until(lambda: app.is_working, "nothing was saved")
    wait(app)
    looks = [photo["master"]["freshen"] for photo in photos(app).values()]
    assert [(look["brightness"], look["contrast"]) for look in looks] == [
        (own[0], 60),
        (own[1], 60),
    ]


def test_photos_that_are_not_freshened_up(app, page):
    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed) * np.float32(0.4), 1)
        scan(page, app)
    put(app, "foto-0003")  # without scans it cannot be freshened up
    app.freshen(["foto-0001"], {"brightness": 0, "contrast": 0, "cast": 0})  # changes nothing
    app.update_photo("foto-0002", taken="1974")
    app.emit_photos()
    items, signs = page.locator(".item"), page.locator(".item .freshened")
    expect(items).to_have_count(3)
    expect(signs).to_have_count(0)
    chip = page.get_by_role("button", name="Not freshened up")
    chip.click()
    expect(items).to_have_count(2)
    page.get_by_role("button", name="No date").click()
    expect(items).to_have_count(1)
    page.get_by_role("button", name="No date").click()
    page.reload()
    expect(chip).to_have_attribute("aria-pressed", "true")
    expect(items).to_have_count(2)
    page.get_by_role("button", name="Select", exact=True).first.click()
    page.get_by_role("button", name="Select all").click()
    page.get_by_role("button", name="Freshen up", exact=True).click()
    automatic = page.get_by_role("button", name="Adjust automatically")
    automatic.click()
    expect(automatic).to_have_attribute("aria-pressed", "true")
    page.get_by_role("button", name="Save for 2 photos").click()
    expect(items).to_have_count(0)
    chip.click()
    expect(items).to_have_count(3)
    expect(signs).to_have_count(2)
    wait(app)
    signs.first.click()  # does not cover the photo
    freshen = page.get_by_role("button", name="Freshen up", exact=True)
    expect(freshen).to_have_attribute("aria-pressed", "true")
    page.keyboard.press("i")
    row = page.locator(".details dt", has_text="Freshened up")
    expect(row.locator("xpath=following-sibling::dd[1]")).to_have_text("Yes")


def test_the_signs_on_a_tile_tell_what_they_mean(app, page):
    for angle in (2, 181):
        app.scanner.lay(draw_photo(), angle)
        scan(page, app)
    app.request(Request("note", "foto-0001"))
    wait(app)
    app.keep_scans(["foto-0001"], True)
    signs = page.locator(".item .badges > span")
    expect(signs).to_have_count(3)
    for title in ("Keep raw scans", "With scanned note", "2 scans"):
        page.locator(".badges").get_by_title(title).click()  # fails if the mouse does not reach it
        expect(page.locator(".toolbar b")).to_have_text("foto-0001.tif")
        page.keyboard.press("Escape")
        expect(signs).to_have_count(3)


def test_photos_are_ticked_off_one_after_the_other(app, page):
    for number in range(1, 5):
        os.utime(put(app, f"foto-{number:04}", number), (10**9, 10**9))
    app.emit_photos()
    items, signs = page.locator(".item"), page.locator(".item .badges .done")
    title, done = page.locator(".toolbar b"), page.get_by_role("button", name="Done", exact=True)
    sort_by(page, "Name")
    page.get_by_role("button", name="Not done").click()
    expect(items).to_have_count(4)
    tile(page, "foto-0001").click()
    page.keyboard.press("e")
    expect(done).to_have_attribute("aria-pressed", "true")
    expect(title).to_have_text("foto-0001.tif")  # it stays open
    app.set_done(["foto-0002"], True)  # in another window
    app.emit_photos()
    until(lambda: photos(app)["foto-0002"]["done"], "it is not saved")
    page.wait_for_timeout(300)
    page.keyboard.press("ArrowRight")
    expect(title).to_have_text("foto-0003.tif")
    page.keyboard.press("ArrowLeft")
    page.keyboard.press("ArrowLeft")
    expect(title).to_have_text("foto-0001.tif")
    done.click()  # it was a mistake
    expect(done).to_have_attribute("aria-pressed", "false")
    page.keyboard.press("Escape")
    expect(items).to_have_count(3)
    page.get_by_role("button", name="Select", exact=True).first.click()
    page.get_by_role("button", name="Select all").click()
    page.keyboard.press("e")
    expect(items).to_have_count(0)
    message = page.locator("#snackbar")
    expect(message).to_contain_text("3 photos marked as done")
    page.get_by_role("button", name="Not done").click()
    expect(signs).to_have_count(4)
    message.get_by_role("button", name="Undo").click()
    expect(signs).to_have_count(1)


@pytest.mark.parametrize("locale", ["de-DE", "en-GB"])
def test_the_filters_fit(app, browser, address, locale):
    app.scanner.lay(draw_photo(), 2)
    app.request(Request("photo"))
    wait(app)
    put(app, "foto-0002")
    context = browser.new_context(locale=locale)
    page = context.new_page()
    page.goto(address)
    for width in (720, 800, 1239, 1240, 1400, 1401, 1480, 1481):
        page.set_viewport_size({"width": width, "height": 700})
        menu = page.locator(".filter-menu .chip")
        expect(menu).to_have_count(int(width < 1240))
        expect(page.locator(".filters .chip")).to_have_count(5 if width >= 1240 else 0)
        if width == 800:
            size = menu.bounding_box()
            menu.click()
            expect(page.get_by_role("menuitemcheckbox")).to_have_count(5)
            for number in (0, 1):
                page.get_by_role("menuitemcheckbox").nth(number).click()
            expect(menu).to_have_text("Filter (2)")
            assert menu.bounding_box() == size  # nothing moves
            page.keyboard.press("Escape")
            expect(page.get_by_role("menuitemcheckbox")).to_have_count(0)
        boxes = page.evaluate("""() => [...document.querySelectorAll('#top > *, .filters > *')]
            .filter((one) => one.checkVisibility() && !one.matches('.spacer, .filters'))
            .map((one) => one.getBoundingClientRect())
            .map(({ left, right, top, bottom }) => [left, right, top, bottom])""")
        for n, (left, right, top, bottom) in enumerate(boxes):
            assert left >= 0 and right <= width, width
            for other_left, other_right, other_top, other_bottom in boxes[:n]:
                is_beside = left >= other_right or right <= other_left
                assert is_beside or top >= other_bottom or bottom <= other_top, width
    page.set_viewport_size({"width": 720, "height": 700})
    for number in (0, 1):
        page.locator(".pick").nth(number).click(force=True)
    selection = page.locator(".selection")
    expect(selection).to_be_visible()
    assert selection.evaluate("bar => bar.scrollWidth <= bar.clientWidth")
    page.locator("[data-action=clear-selection]").click()
    page.locator('.open[data-value="foto-0001"]').click()
    toolbar = page.locator(".toolbar")
    expect(toolbar.locator("[data-action=freshen]")).to_be_visible()
    assert toolbar.evaluate("bar => bar.scrollWidth <= bar.clientWidth")
    page.keyboard.press("i")
    expect(page.locator(".details")).to_be_visible()
    assert toolbar.evaluate("bar => bar.scrollWidth <= bar.clientWidth")
    context.close()


def test_shows_that_the_photo_is_placed_before_the_scan(app, page):
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    tile(page, "foto-0001").click()
    page.locator(".strip").get_by_role("button", name="Scan note").click()
    steps = page.locator(".stage").get_by_role("listitem")
    expect(steps).to_have_text(["1Place the back or a slip of paper", "2Scan"])
    expect(steps.first).to_have_attribute("aria-current", "step")
    assert app.scanner_state()["phase"] == "idle"  # only the big button scans
    app.scanner.lay(draw_photo(seed=2), 0)
    scan(page, app, "Scan note")
    expect(page.locator(".toolbar b")).to_have_text("foto-0001-note-1.tif")
    expect(page.get_by_role("radio", name="Photo")).to_have_attribute("aria-checked", "true")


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


def test_text_from_the_back_goes_into_the_note(app, page):
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    choose_note(page)
    app.scanner.lay(draw_photo(seed=2), 0)
    scan(page, app, "Scan note")
    note = being_read(app, "foto-0001-note-1.tif")
    app._being_read["first"] = note
    app._on_back("first", Reading(["1974-07-14"], False, "At the lake"))
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Check date").click()
    expect(page.locator(".details").get_by_role("button", name="14 July 1974")).to_be_visible()
    field = page.get_by_role("textbox", name="Note")
    field.fill("Anna")
    suggested = page.get_by_role("group", name="Use the text from the back")
    suggested.get_by_role("button", name="At the lake").click()  # what was typed stays
    expect(field).to_have_value("Anna\nAt the lake")
    expect(suggested).to_have_count(0)
    until(lambda: photos(app)["foto-0001"]["note"] == "Anna\nAt the lake", "it is not saved")
    until(lambda: not photos(app)["foto-0001"]["notes"][0].get("text"), "it is still suggested")
    app._being_read["second"] = note
    app._on_back("second", Reading([], False, "FUJ 1234 abc"))
    suggested.get_by_role("button", name="Dismiss").click()
    expect(suggested).to_have_count(0)
    assert photos(app)["foto-0001"]["note"] == "Anna\nAt the lake"


def test_drive_with_the_photos_is_missing(app, page):
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    folder = app.library.folder
    drive = folder.rename(folder.with_name("drive"))
    folder.mkdir()
    app.look_at_library()
    side = page.locator("#side")
    expect(side.get_by_role("alert")).to_contain_text("empty")
    expect(side.get_by_role("button", name="Scan", exact=True).last).to_be_disabled()
    folder.rmdir()
    drive.rename(folder)
    app.look_at_library()
    expect(side.get_by_role("alert")).to_have_count(0)
    expect(tile(page, "foto-0001")).to_be_visible()
    folder.rename(drive)
    folder.mkdir()
    app.look_at_library()
    side.get_by_role("button", name="Use this folder").click()
    expect(side.get_by_role("alert")).to_have_count(0)
    app.scanner.lay(draw_photo(seed=2), 2)
    scan(page, app)
    expect(tile(page, "foto-0001")).to_be_visible()


def test_scan_waits_for_the_drive(app, page, monkeypatch):
    def fail(*args: object) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(images, "write", fail)
        app.scanner.lay(draw_photo(), 2)
        app.request(Request("photo"))
        expect(page.locator(".item")).to_contain_text("Waiting for the network drive")
    app.try_again()
    wait(app)
    expect(tile(page, "foto-0001")).to_be_visible()
    expect(page.locator(".item").get_by_text("Waiting")).to_have_count(0)


def test_a_photo_that_is_gone_does_not_stay_open(app, page):
    for name in ("foto-0001", "foto-0002"):
        put(app, name)
    page.reload()
    tile(page, "foto-0001").click()
    page.wait_for_timeout(300)
    # As if it happened on another computer, this one is not told by the drive.
    app.library.look_again = lambda *paths, again=app.library.look_again: paths or again()
    (app.library.folder / "foto-0001.tif").unlink()
    page.wait_for_timeout(300)
    expect(page.locator(".viewer")).to_be_visible()
    page.get_by_role("button", name="Turn photo right").click()
    expect(page.locator("#snackbar")).to_contain_text("foto-0001 is no longer in the folder")
    expect(page.locator(".viewer")).to_have_count(0)
    expect(page.locator(".item")).to_have_count(1)


def test_the_picture_keeps_its_size_while_the_master_is_made(app, page, monkeypatch):
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    tile(page, "foto-0001").click()
    stage = page.locator(".stage")
    before = stage.bounding_box()
    go_on, make = threading.Event(), app._make_master
    monkeypatch.setattr(app, "_make_master", lambda *args: (go_on.wait(20), make(*args))[1])
    app.turn("foto-0001", 90)
    expect(stage).to_contain_text("Calculating master")
    assert stage.bounding_box() == before
    go_on.set()
    wait(app)


def test_scan_whose_album_is_gone_is_saved_here(app, page):
    expect(page.locator("[aria-current=page]")).to_have_text("Photos")
    folder = app.library.folder / app.new_folder("", "Oma")
    app.scan_to("Oma")
    app.scanner.on_line = lambda: folder.exists() and folder.rmdir()
    app.scanner.lay(draw_photo(), 2)
    app.request(Request("photo"))
    wait(app)
    side = page.locator("#side")
    expect(side.get_by_role("alert")).to_contain_text("Oma")
    side.get_by_role("button", name="Save here").click()
    expect(tile(page, "foto-0001")).to_be_visible()
    expect(side.get_by_role("alert")).to_have_count(0)


def test_tags_of_all_folders_are_suggested(app, page):
    for name, tags in (("a", ["Obst"]), ("b", []), ("Garden/c", ["Oma", "Opa", "obst"])):
        put(app, name)
        app.update_photo(name, tags=tags)
    app.emit_photos()
    tile(page, "b").click()
    page.keyboard.press("i")
    page.get_by_role("textbox", name="Tags").click()
    page.keyboard.type("O")
    suggested = page.locator(".details").get_by_role("option")
    expect(suggested).to_have_text(["Obst", "Oma", "Opa"])
    suggested.filter(has_text="Oma").click()
    until(lambda: photos(app)["b"]["tags"] == ["Oma"], "the tag is not saved")
    app.update_photo("Garden/c", tags=["Opa"])
    assert sorted(app.library.tags()) == ["Obst", "Oma", "Opa"]


def test_moving_begins_where_there_are_folders(app, page):
    for name in ("Garden", "Lake"):
        app.new_folder("", name)
    put(app, "Lake/foto-0001")
    page.locator("#main").get_by_role("button", name="Lake").click()
    page.get_by_role("button", name="Select", exact=True).click()
    page.get_by_role("button", name="Move", exact=True).click()
    page.get_by_role("dialog").get_by_role("button", name="Garden").click()
    page.get_by_role("button", name="Move to here").click()
    until(lambda: list(app.library.photos("Garden")) == ["Garden/foto-0001"], "it is not moved")


def test_combining_can_be_undone(app, page):
    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(page, app)
        app.update_photo(f"foto-000{seed}", taken=f"196{seed}")
    page.keyboard.press("Control+a")
    page.get_by_role("button", name="Combine into one photo").click()
    page.get_by_role("alertdialog").get_by_role("button", name="Combine").click()
    expect(page.locator(".item")).to_have_count(1)
    page.locator("#snackbar").get_by_role("button", name="Undo").click()
    expect(page.locator(".item")).to_have_count(2)
    wait(app)
    assert {name: photo["taken"] for name, photo in photos(app).items()} == {
        "foto-0001": "1961",
        "foto-0002": "1962",
    }


def test_says_which_dates_are_dropped(app, page):
    for name, date in (("a", "1965"), ("b", "1974-07"), ("c", "1980")):
        put(app, name)
        put(app, f"{name}-1")
        data = {"taken": date, "scans": [{"file": f"{name}-1.tif", "dpi": [300, 300]}]}
        app.library.write_sidecar(name, data | ({"stamped": date} if name != "c" else {}))
    page.reload()
    expect(tile(page, "a")).to_be_visible()
    page.keyboard.press("Control+a")
    page.get_by_role("button", name="Combine into one photo").click()
    dialog = page.get_by_role("alertdialog")
    expect(dialog).to_contain_text("The date 1980 stays. Dropped: 1965, July 1974.")
    dialog.get_by_role("button", name="Combine").click()
    until(lambda: list(photos(app)) == ["a"], "they are not combined")
    assert photos(app)["a"]["taken"] == "1980"


def test_asks_before_another_folder_is_used_while_photos_wait(app, page):
    app.scanner.lay(draw_photo(), 2)
    scan(page, app)
    folder, drives = app.library.folder, []

    def pull_out() -> None:
        if not drives:
            drives.append(folder.rename(folder.with_name("drive")))
            folder.mkdir()

    app.scanner.on_line = pull_out
    app.scanner.lay(draw_photo(seed=7), 2)
    scan(page, app)
    side = page.locator("#side")
    side.get_by_role("button", name="Use this folder").click()
    dialog = page.get_by_role("alertdialog")
    expect(dialog).to_contain_text("1 photo still waits")
    dialog.get_by_role("button", name="Cancel").click()
    assert app.wrong == "empty"
    side.get_by_role("button", name="Use this folder").click()
    dialog.get_by_role("button", name="Use this folder").click()
    expect(side.get_by_role("alert").filter(has_text="waits on the computer")).to_be_visible()
    expect(side.get_by_role("alert")).to_have_count(1)
    assert not list(folder.glob("*.tif"))
    side.get_by_role("button", name="Save here").click()
    expect(side.get_by_role("alert")).to_have_count(0)
    expect(tile(page, "foto-0001")).to_be_visible()


def test_note_is_kept_until_the_drive_has_space(app, page, monkeypatch):
    for seed in (1, 7):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(page, app)
    sort_by(page, "Name")
    write, update = app.library.is_full, app.update_photo

    def fail(*args: object, **changes: object) -> None:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(app, "update_photo", fail)
    monkeypatch.setattr(app.library, "is_full", lambda need=0: True)
    tile(page, "foto-0001").click()
    page.keyboard.press("i")
    note = page.get_by_role("textbox", name="Note")
    note.fill("Oma")
    note.press("Tab")
    unsent = page.locator(".details").get_by_role("alert")
    expect(unsent).to_contain_text("Not saved yet. The drive with the photos is full.")
    page.get_by_role("button", name="Next photo").click()
    expect(page.locator(".toolbar b")).to_have_text("foto-0002.tif")
    expect(unsent).to_have_count(0)
    app.show_photos()  # the app itself does not know the text yet
    page.get_by_role("button", name="Previous photo").click()
    expect(note).to_have_value("Oma")
    expect(unsent).to_be_visible()
    monkeypatch.setattr(app.library, "is_full", write)
    monkeypatch.setattr(app, "update_photo", update)
    expect(unsent).to_have_count(0)
    assert photos(app)["foto-0001"]["note"] == "Oma"


def test_drive_needs_a_while_to_answer(app, page, monkeypatch):
    app.new_folder("", "Album")
    app.scanner.lay(draw_photo(), 2)
    gate, look = threading.Event(), app.library.usual.look
    monkeypatch.setattr(app.library.usual, "look", lambda: gate.wait(20) and look())
    side = page.locator("#side")
    button = side.get_by_role("button", name="Scan", exact=True).last
    button.click()
    expect(button).to_be_disabled()
    expect(side.get_by_role("alert")).to_contain_text("does not answer")
    page.get_by_role("button", name="Album").click()
    expect(page.locator("#main .loading")).to_contain_text("does not answer")
    gate.set()
    until(lambda: app.library.photos(), "there is no scan")
    wait(app)
    expect(side.get_by_role("alert")).to_have_count(0)
    expect(page.locator("#main .loading")).to_have_count(0)
