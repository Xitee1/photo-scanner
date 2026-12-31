"""One can always see whether something is going on, one test for each way to show it."""

import contextlib
import os
import threading
from collections.abc import Iterator

import pytest
from playwright.sync_api import Page, expect

from photo_scanner import export, service
from photo_scanner.backs import NOTHING
from photo_scanner.service import RequestError
from tests import test_browser as browsing
from tests.conftest import until
from tests.test_browser import tile
from tests.test_folders import put
from tests.test_service import being_read, draw_photo, photos, scan

pytestmark = browsing.pytestmark
app, address, page = (  # the fixtures
    browsing.app,
    browsing.address,
    browsing.page,
)


class Gate:
    """Lets the calls of a function through one by one."""

    def __init__(self) -> None:
        self._free = threading.Semaphore(0)

    def hold(self, monkeypatch: pytest.MonkeyPatch, owner: object, name: str) -> None:
        call = getattr(owner, name)

        def wait(*args: object, **options: object) -> object:
            assert self._free.acquire(timeout=30)
            return call(*args, **options)

        monkeypatch.setattr(owner, name, wait)

    def open(self, times: int = 1) -> None:
        self._free.release(times)


@pytest.fixture
def gate() -> Iterator[Gate]:
    gate = Gate()
    yield gate
    gate.open(99)


def select(page: Page, *names: str) -> None:
    for name in names:
        page.locator(".item", has=tile(page, name)).hover()
        page.locator(f'.pick[data-value="{name}"]').click()


def progress(page: Page):
    return page.locator("#progress")


def test_a_button_works_until_the_answer_is_there(app, page, gate, monkeypatch):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    gate.hold(monkeypatch, app, "detect")
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Crop and rotate").click()
    automatic = page.get_by_role("button", name="Automatic")
    automatic.click()
    expect(automatic).to_have_attribute("aria-busy", "true")
    expect(page.locator(".over .busy")).to_have_text("Detecting the crop")
    expect(page.locator("#spoken")).to_have_text("Detecting the crop")
    gate.open()
    expect(page.locator("#snackbar")).to_contain_text("Crop has not changed")
    expect(automatic).not_to_have_attribute("aria-busy", "true")
    expect(page.locator(".over .busy")).to_have_count(0)


def test_photos_show_the_work_and_are_counted(app, page, gate, monkeypatch):
    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
    gate.hold(monkeypatch, app, "_find_edges")
    select(page, "foto-0001", "foto-0002")
    page.get_by_role("button", name="Detect crop again").click()
    working = page.locator(".item .busy:not(.waiting)")
    expect(working).to_have_text(["Detecting the crop"] * 2)
    expect(progress(page)).to_have_text("Detecting the crop, 0 of 2")
    gate.open()
    expect(progress(page)).to_have_text("Detecting the crop, 1 of 2")
    expect(working).to_have_count(1)
    page.locator(".item:has(.busy:not(.waiting)) .open").click()
    crop = page.get_by_role("button", name="Crop and rotate")
    expect(crop).to_be_disabled()
    expect(crop).to_have_attribute("title", "Detecting the crop")
    gate.open()
    expect(crop).to_be_enabled()
    expect(progress(page)).to_have_count(0)


def test_a_message_shows_what_has_no_other_place(app, page, gate, monkeypatch):
    put(app, "foto-0001")
    app.emit_photos()
    select(page, "foto-0001")
    page.keyboard.press("Delete")
    page.get_by_role("alertdialog").get_by_role("button", name="Delete").click()
    expect(tile(page, "foto-0001")).to_have_count(0)
    gate.hold(monkeypatch, app, "undo")
    page.locator("#snackbar").get_by_role("button", name="Undo").click()
    expect(progress(page)).to_have_text("Undoing")
    gate.open()
    expect(tile(page, "foto-0001")).to_be_visible()
    expect(progress(page)).to_have_count(0)


def test_a_note_is_moved_to_another_photo(app, page, gate, monkeypatch):
    for seed in (1, 7):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
    scan(app, "note", "foto-0001")
    for number in range(3, 16):
        os.utime(put(app, f"foto-{number:04}", number), (10**9, 10**9))
    together = photos(app)["foto-0001"]["scans"][0]["scanned"]
    entry = {"file": "foto-0009-1.tif", "scanned": together, "position_mm": [9, 9]}
    app.library.write_sidecar("foto-0009", {"scans": [entry]})
    app.emit_photos()
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Note 1").click()
    page.get_by_role("button", name="Move to another photo").click()
    dialog = page.get_by_role("dialog")
    expect(dialog.locator(".candidate")).to_have_count(14)
    expect(dialog.locator(".candidate").first).to_have_text("foto-0009")  # was scanned with it
    move = dialog.get_by_role("button", name="Move", exact=True)
    expect(move).to_be_disabled()
    page.keyboard.press("Tab")
    page.keyboard.type("0002")
    expect(dialog.locator(".candidate")).to_have_text(["foto-0002"])
    dialog.get_by_role("button", name="foto-0002").click()
    gate.hold(monkeypatch, app, "move_note")
    move.click()
    busy = page.locator(".stage .busy:not(.waiting)")
    expect(busy).to_have_text("Moving")
    gate.open()
    expect(page.locator(".toolbar b")).to_have_text("foto-0002-note-1.tif")
    expect(busy.filter(has_text="Moving")).to_have_count(0)
    message = page.locator("#snackbar")
    expect(message).to_contain_text("Note moved to foto-0002")
    message.get_by_role("button", name="Undo").click()
    expect(page.locator(".toolbar b")).to_have_text("foto-0002.tif")
    until(lambda: photos(app)["foto-0001"]["notes"])
    assert not photos(app)["foto-0002"]["notes"]


def test_texts_tell_when_they_are_saved(app, page, gate, monkeypatch):
    put(app, "foto-0001")
    app.emit_photos()
    tile(page, "foto-0001").click()
    page.keyboard.press("i")
    gate.hold(monkeypatch, app, "update_photo")
    page.get_by_role("textbox", name="Note").fill("Oma")
    page.keyboard.press("Tab")
    state = page.locator(".details [data-saved]")
    expect(state).to_have_text("Saving")
    gate.open()
    expect(state).to_have_text("Saved")
    expect(state).to_have_text("")


def test_a_download_is_counted(app, page, gate, monkeypatch):
    for number in (1, 2):
        put(app, f"foto-000{number}", number)
    app.emit_photos()
    gate.hold(monkeypatch, export, "jpg")
    select(page, "foto-0001", "foto-0002")
    button = page.get_by_role("button", name="Download as JPG")
    button.click()
    gate.open()
    expect(progress(page)).to_have_text("Preparing the download, 1 of 2")
    expect(button).to_have_attribute("aria-busy", "true")
    gate.open()
    expect(progress(page)).to_have_count(0)
    expect(button).not_to_have_attribute("aria-busy", "true")


def test_a_note_tells_as_long_as_it_is_read(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    scan(app, "note", "foto-0001")
    app._being_read = {"mark": being_read(app, "foto-0001-note-1.tif")}
    assert photos(app)["foto-0001"]["notes"][0]["reading"]
    app._on_back("mark", NOTHING)
    assert not photos(app)["foto-0001"]["notes"][0]["reading"]


@pytest.mark.parametrize("editor", ["Crop and rotate", "Freshen up"])
def test_an_editor_opens_again_if_nothing_was_saved(app, page, monkeypatch, editor):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    tile(page, "foto-0001").click()
    page.get_by_role("button", name=editor).click()
    slider = page.get_by_role("slider").first
    slider.fill("20")
    change = app._change

    @contextlib.contextmanager
    def fail(*args: object, **options: object) -> Iterator[None]:
        raise RequestError("drive_full")
        yield

    monkeypatch.setattr(app, "_change", fail)
    page.get_by_role("button", name="Save").click()
    expect(page.locator("#snackbar")).to_contain_text("is full")
    expect(slider).to_have_value("20")
    monkeypatch.setattr(app, "_change", change)
    page.get_by_role("button", name="Save").click()
    expect(slider).to_have_count(0)
    until(lambda: {"edited", "freshen"} & photos(app)["foto-0001"]["master"].keys())


def test_an_action_that_was_lost_is_named(app, page):
    put(app, "foto-0001")
    app.emit_photos()
    tile(page, "foto-0001").click()
    page.route("**/turn", lambda route: route.abort())
    page.get_by_role("button", name="Turn photo right").click()
    expect(page.locator("#snackbar")).to_contain_text("“Turn photo right”")
    page.keyboard.press("Delete")
    page.route("**/photos/delete", lambda route: route.fulfill(status=502))
    page.get_by_role("alertdialog").get_by_role("button", name="Delete").click()
    expect(page.locator("#snackbar")).to_contain_text("“Delete”")
    assert "foto-0001" in photos(app)


def test_the_scan_tells_that_it_compares(app, page, gate, monkeypatch):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    monkeypatch.setattr(service, "COMPARING_SECONDS", 60)
    gate.hold(monkeypatch, app, "_compare")
    side = page.locator("#side")
    side.get_by_role("button", name="Scan", exact=True).click()
    expect(side.locator("[data-status]")).to_have_text("Comparing with earlier scans")
    expect(side.locator("[data-progress]")).to_contain_class("endless")
    gate.open()
    expect(side.get_by_role("alert")).to_contain_text("foto-0001 is already scanned like this")
    expect(side.locator("[data-progress]")).not_to_contain_class("endless")


def test_what_is_saved_waits_in_line(app, page, gate, monkeypatch):
    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
    started = []

    def make(name: str) -> None:
        started.append(name)
        run(name)

    run = app._make
    monkeypatch.setattr(app._masters, "_run", make)
    gate.hold(monkeypatch, app._masters, "_run")
    monkeypatch.setattr(app._masters, "_fits", lambda need, free: not app._masters._running)

    def save(name: str, contrast: int) -> None:
        tile(page, name).click()
        page.get_by_role("button", name="Freshen up").click()
        page.locator("[data-freshen=contrast]").fill(str(contrast))
        page.get_by_role("button", name="Save", exact=True).click()
        expect(page.locator(".edit")).to_have_count(0)
        until(lambda: photos(app)[name]["master"].get("freshen", {}).get("contrast") == contrast)
        page.get_by_role("button", name="Back to overview").click()

    save("foto-0001", 20)
    save("foto-0002", 40)
    save("foto-0002", 60)  # takes the place of the one before
    working = page.locator(".item .busy:not(.waiting)")
    expect(page.locator(".item", has=tile(page, "foto-0001"))).to_contain_text("Calculating master")
    expect(page.locator(".item", has=tile(page, "foto-0002"))).to_contain_text("Waiting")
    gate.open(2)
    expect(working).to_have_count(0)
    assert started == ["foto-0001", "foto-0002"]


def test_a_photo_that_could_not_be_saved_is_offered_again(app, page, gate, monkeypatch):
    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")

    def fail(name: str, *args: object) -> None:
        raise RequestError("drive_full")

    gate.hold(monkeypatch, app, "_make")
    monkeypatch.setattr(app._masters, "_run", app._make)
    monkeypatch.setattr(app, "_make_master", fail)
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Freshen up").click()
    contrast = page.locator("[data-freshen=contrast]")
    contrast.fill("40")
    page.get_by_role("button", name="Save", exact=True).click()
    page.get_by_role("button", name="Back to overview").click()
    tile(page, "foto-0002").click()
    gate.open()
    expect(page.locator("#snackbar")).to_contain_text(
        "foto-0001: The drive with the photos is full"
    )
    expect(page.locator(".toolbar b")).to_have_text("foto-0002.tif")
    page.get_by_role("button", name="Open again").click()
    expect(contrast).to_have_value("40")
