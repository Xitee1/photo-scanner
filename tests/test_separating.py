"""The photos in a scan are shown before they have their files. Nothing of them gets lost."""

import contextlib
import re
import threading
from collections.abc import Callable
from itertools import count

import numpy as np
import pytest
from playwright.sync_api import Route, expect

from photo_scanner import images
from photo_scanner.backs import Reading
from photo_scanner.changes import staging
from photo_scanner.previews import LARGE, SMALL
from photo_scanner.service import Opened, Request, RequestError, Separation, Service
from tests import test_browser as browsing
from tests import test_feedback as feedback
from tests.conftest import CHROMIUM, only_if, until
from tests.test_browser import tile
from tests.test_changes import Cut, Steps
from tests.test_safety import FULL, told
from tests.test_service import (
    PX,
    being_read,
    draw_photo,
    files,
    last_undo,
    lay_together,
    looks_like,
    photos,
    pictures,
    save_together,
    scan,
    troubles,
    wait,
)
from tests.test_waiting import crash

app, address, page, gate = browsing.app, browsing.address, browsing.page, feedback.gate  # fixtures
LINE = [0, 55 / 120, 1, 55 / 120]  # where the photos touch each other with ``by_hand``
UPPER, LOWER = draw_photo(70, 50), draw_photo(seed=7)


def lay(app: Service, by_hand: bool = False, turn: int = 0) -> None:
    """A saved scan with two photos, between which there is no lid with ``by_hand``."""
    middle = 60 + 47.5 if by_hand else 111
    save_together(app, "foto-0001", (UPPER, 80, 60, 0), (LOWER, 80, middle, 0), turn=turn)
    app._ask_rebuild("foto-0001")
    wait(app)


def separate(app: Service, line: list[float] | None = None) -> str:
    """Returns the capture of the new photo as soon as it is shown."""
    app.separate("foto-0001", photos(app)["foto-0001"]["scans"][0]["file"], line)
    until(lambda: photos(app)["foto-0001"]["separating"], lambda: app.events, 20)
    (other,) = app.photos_state()["pending"]
    assert other["separating"]
    return other["capture"]


def shown(app: Service) -> list[np.ndarray]:
    """Both photos as they can be seen until they have their files."""
    photo, (other,) = photos(app)["foto-0001"], app.photos_state()["pending"]
    (scan,), draft = photo["scans"], photo["master"]["draft"]
    path = app.pending_path(int(scan["pending"]))
    first = app.draft("foto-0001", draft["key"])
    assert app.previews.get(path, SMALL) == first[SMALL]
    for one in (scan, draft, other):
        width, height = one["size_mm"]
        assert (width > height) == (photo["master"]["turn"] % 180 == 0)
    second = app.previews.get(app.pending_path(int(other["scan"])), LARGE)
    return [images.from_jpeg(picture) for picture in (first[LARGE], second)]


@pytest.mark.parametrize("by_hand", [False, True])
def test_both_photos_are_seen_before_they_have_files(app, gate, monkeypatch, by_hand):
    lay(app, by_hand)
    before = files(app)
    gate.hold(monkeypatch, app, "_write_parts")
    capture = separate(app, LINE if by_hand else None)
    for photo, picture in zip((UPPER, LOWER), shown(app), strict=True):
        assert looks_like(photo, without_lid(photo, picture))
    assert files(app) == before

    app.update_photo("foto-0001", None, "Oma", "1961", ["Ulm"])
    app.describe_scan(capture, "", "Opa", "1965", ["Bonn"])
    app.follow_window(Opened("one", "", None, capture), True)
    assert app.photos_state()["noted_scan"] == capture
    app.request(Request("note"))
    until(lambda: len(app.photos_state()["pending"]) == 2, app.scanner_state)
    app.request(Request("note", "foto-0001"))
    until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state)
    assert not troubles(app)
    for change in (
        lambda: app.turn("foto-0001", 90),
        lambda: app.edit("foto-0001", 0, 0.0, [1, 1, 20, 20]),
        lambda: app.update_photo("foto-0001", "Garden"),
        lambda: app.delete_photos(["foto-0001"]),
        lambda: app.set_done(["foto-0001"], True),
        lambda: app.request(Request("scan", "foto-0001")),
        lambda: app.request(Request("scan", capture=capture)),
    ):
        with pytest.raises(RequestError, match="photo_busy"):
            change()
    gate.open()
    wait(app)
    now = app.photos_state()
    first, other = now["photos"]
    assert not now["pending"] and not any(app._shelf.versions())
    assert (first["note"], first["taken"], first["tags"]) == ("Oma", "1961", ["Ulm"])
    assert (other["note"], other["taken"], other["tags"]) == ("Opa", "1965", ["Bonn"])
    assert [len(one["notes"]) for one in (first, other)] == [1, 1]
    assert other["scans"][0]["capture"] == capture and now["noted"] == "foto-0002"
    masters = pictures(app)
    assert looks_like(UPPER, masters["foto-0001"]) and looks_like(LOWER, masters["foto-0002"])


def without_lid(photo: np.ndarray, picture: np.ndarray) -> np.ndarray:
    """What lies inside the border of a drawn photo. Nothing else is as yellow as that."""
    colours = images.to_float(picture)
    border = colours[..., 0] - colours[..., 2] > 0.06
    top, *_, bottom = np.flatnonzero(border.mean(1) > 0.5)
    left, *_, right = np.flatnonzero(border.mean(0) > 0.5)
    edge = round(4.25 * PX / photo.shape[1] * (right - left))
    return np.ascontiguousarray(picture[top + edge : bottom - edge, left + edge : right - edge])


def test_the_pictures_stay_as_they_are_when_the_files_come(app, gate, monkeypatch):
    """The scan was turned, and what is cut from it lies the same way."""
    lay(app, turn=90)
    app.turn("foto-0001", 90)
    wait(app)
    gate.hold(monkeypatch, app, "_write_parts")
    separate(app)
    seen = shown(app)
    gate.hold(monkeypatch, app, "_make_master")
    gate.open()
    until(lambda: len(photos(app)) == 2, "nothing was separated")
    for photo, picture in zip(photos(app).values(), seen, strict=True):
        (scan,) = photo["scans"]
        file = images.read(app.library.folder / scan["file"])
        assert scan["turn"] == 90
        height, width = picture.shape[:2]
        assert file.shape[1] / file.shape[0] * 2 == pytest.approx(width / height, rel=0.02)
        now = images.from_jpeg(app.previews.get(app.library.folder / scan["file"], LARGE))
        small = [images.to_float(images.resize(one, 80, 80)) for one in (picture, now)]
        assert np.abs(small[0] - small[1]).mean() < 0.02
    gate.open(9)
    wait(app)


@pytest.mark.parametrize("is_late", [False, True])
def test_what_was_entered_goes_to_the_old_photo_if_it_fails(app, gate, monkeypatch, is_late):
    lay(app)
    before = files(app)
    gate.hold(monkeypatch, app, "_write_parts")
    replace_by_parts, save_texts = app._replace_by_parts, app._save_texts
    monkeypatch.setattr(app, "_replace_by_parts", broken)
    capture = separate(app)
    app.update_photo("foto-0001", None, "Oma", "1961", ["Ulm"])
    app.describe_scan(capture, "", "Opa", "1965", ["Bonn"])
    app.follow_window(Opened("one", "", None, capture), True)
    app.request(Request("note"))
    until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state)
    app._recognising.submit(lambda: None).result(60)
    if is_late:  # the folder is away
        monkeypatch.setattr(app, "_save_texts", broken)
    gate.open()
    until(lambda: not photos(app)["foto-0001"]["separating"], "it goes on")
    assert not [one for one in app.photos_state()["pending"] if one["kind"] != "note"]
    assert "drive_full" in told(app) or "job_failed" in told(app)
    if is_late:
        assert photos(app)["foto-0001"]["note"] == "Oma"
        assert app.photos_state()["returned"] == {capture: "foto-0001"}
        app.describe_scan(capture, "", "Opa Karl", was={"note": "Opa"})  # it still waits here
        monkeypatch.setattr(app, "_save_texts", save_texts)
        app.try_again()
    wait(app)
    state = app.photos_state()
    (photo,) = state["photos"]
    assert not state["pending"] and state["returned"] == {capture: "foto-0001"}
    assert photo["note"] == ("Oma\n1965\nOpa Karl" if is_late else "Oma\n1965\nOpa")
    assert (photo["taken"], photo["tags"], len(photo["notes"])) == ("1961", ["Ulm", "Bonn"], 1)
    raw = photo["scans"][0]["file"]
    assert files(app)[raw] == before[raw] and photo["master"] and not photo["busy"]
    assert not any(app._shelf.versions()) and not troubles(app)
    was = {"note": "Opa Karl" if is_late else "Opa", "taken": "1965", "tags": ["Bonn"]}
    app.describe_scan(capture, "", "Opa Ernst", was=was)  # the page does not know it yet
    assert photos(app)["foto-0001"]["note"] == "Oma\n1965\nOpa Ernst"

    monkeypatch.setattr(app, "_replace_by_parts", replace_by_parts)
    gate.open()
    separate(app)
    wait(app)
    assert len(photos(app)) == 2


def broken(*args: object, **more: object) -> None:
    raise FULL


def test_nothing_is_lost_wherever_the_app_ends(app, monkeypatch):
    """Either the old photo is there, or both new ones are complete."""
    # Only the separation matters here, and an app that ends has no time for more.
    monkeypatch.setattr(Service, "_rebuild", Service._is_made)
    for name in ("_message", "_end_separation"):
        monkeypatch.setattr(Service, name, lambda *args, **more: None)
    make = Service._make

    def make_or_end(self: Service, name: str) -> None:
        with contextlib.suppress(Cut):
            make(self, name)

    monkeypatch.setattr(Service, "_make", make_or_end)
    monkeypatch.setattr(app._masters, "_run", app._make)
    save_together(app, "foto-0001", (UPPER, 80, 60, 0), (LOWER, 80, 111, 0), turn=0)
    whole, ends = (app.library.folder / "foto-0001-1.tif").read_bytes(), set()
    steps, has_ended = Steps(monkeypatch), threading.Event()
    replace_by_parts, write_parts, written = Service._replace_by_parts, Service._write_parts, []

    def write_once(self: Service, name: str, cut: Separation, entry: dict, files: list) -> None:
        """They are the same every time, and only what comes after it matters here."""
        if not written:
            write_parts(self, name, cut, entry, files)
            written.extend((one.file.read_bytes(), one.small, one.pictures) for one in cut.parts)
            return
        for part, (data, small, previews) in zip(cut.parts, written, strict=True):
            part.file, part.small, part.pictures = staging(cut.path.parent, ".tif"), small, previews
            files.append(part.file)
            part.file.write_bytes(data)

    monkeypatch.setattr(Service, "_write_parts", write_once)
    for step in count(1):

        def replace_or_end(self: Service, *args: object, step: int = step) -> str:
            self.describe_scan(self.photos_state()["pending"][0]["capture"], "", "Opa", "1965")
            self.update_photo("foto-0001", None, "Oma")
            steps.go_wrong("cut", step)
            try:
                key = replace_by_parts(self, *args)
                cut.clear()  # noqa: B023
                return key
            finally:
                steps.go_right()
                has_ended.set()

        monkeypatch.setattr(Service, "_replace_by_parts", replace_or_end)
        cut = ["it has no time to end"]
        has_ended.clear()
        app.separate("foto-0001", "foto-0001-1.tif")
        assert has_ended.wait(30)
        app.scanner.glass = None  # it is large, and there are many steps
        app = crash(app)
        now = photos(app)
        ends.add(len(now))
        assert not app.photos_state()["pending"] and not any(app._shelf.versions())
        if len(now) == 1:
            assert cut and (app.library.folder / "foto-0001-1.tif").read_bytes() == whole
            photo = now["foto-0001"]
            assert (photo["taken"], photo["note"]) == ("1965", "Oma\nOpa")
        else:
            texts = [(one["note"], one["taken"]) for one in now.values()]
            assert texts == [("Oma", ""), ("Opa", "1965")]
            assert all(len(one["scans"]) == 1 for one in now.values())
            if not cut:
                break
            app.update_photo("foto-0002", None, "", "")
            app.undo(app.trash_state("")[0]["key"])
            wait(app)
        assert list(photos(app)) == ["foto-0001"]
        app.update_photo("foto-0001", None, "", "")
    assert step > 3 and ends == {1, 2}
    app._masters.close()


def copy_into_folder(app: Service) -> None:
    """A scan with two photos and its master, of which no sidecar tells anything."""
    save_together(app, "foto-0001", (UPPER, 80, 60, 0), (LOWER, 80, 111, 0), turn=0)
    folder = app.library.folder
    images.write(folder / "foto-0001.tif", np.zeros((9, 9, 3), np.uint8), None, "tiff")
    for path in folder.glob("*.xmp"):
        path.unlink()


@pytest.mark.parametrize("is_copied", [False, True])
@pytest.mark.parametrize("how", ["restart", "failure"])
def test_what_came_for_a_part_goes_to_the_old_photo(app, gate, monkeypatch, how, is_copied):
    """Also a note that the scanner was still reading when the scan could not be cut."""
    copy_into_folder(app) if is_copied else lay(app)
    gate.hold(monkeypatch, app, "_write_parts")
    monkeypatch.setattr(app, "_replace_by_parts", broken)
    capture = separate(app)
    app.describe_scan(capture, "", "Opa", "1965", ["Bonn"])
    reading, go_on = threading.Event(), threading.Event()
    if how == "failure":
        app.scanner.on_line = lambda: (reading.set(), go_on.wait(60))
    app.request(Request("note", capture=capture))
    if how == "failure":
        assert reading.wait(60)
        gate.open()
        until(lambda: not photos(app)["foto-0001"]["separating"], "it goes on")
        go_on.set()
        wait(app)
    else:
        until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state)
        app._recognising.submit(lambda: None).result(60)
        assert len(app._shelf.versions()) == 2  # the part and its note
        app = crash(app)
    (photo,) = photos(app).values()
    assert (photo["note"], photo["taken"], photo["tags"]) == ("Opa", "1965", ["Bonn"])
    assert (len(photo["scans"]), len(photo["notes"])) == (1, 1)
    assert not app.photos_state()["pending"] and not app._shelf.versions()
    app._masters.close()


@pytest.mark.parametrize("how", ["restart", "failure"])
def test_texts_come_back_to_a_scan_without_an_entry(app, gate, monkeypatch, how):
    """It was copied into the folder, so only the name of its file tells which one it is."""
    copy_into_folder(app)
    gate.hold(monkeypatch, app, "_write_parts")
    monkeypatch.setattr(app, "_replace_by_parts", broken)
    capture = separate(app)
    app.describe_scan(capture, "", "Opa", "1965", ["Bonn"])
    if how == "failure":
        gate.open()
        wait(app)
        app.describe_scan(capture, "", "Opa Ernst", was={"note": "Opa"})  # was typed all the time
    else:
        app = crash(app)
    (photo,) = photos(app).values()
    note = "Opa Ernst" if how == "failure" else "Opa"
    assert (photo["note"], photo["taken"], photo["tags"]) == (note, "1965", ["Bonn"])
    assert not app._shelf.versions()
    app._masters.close()


def test_a_date_that_comes_late_replaces_no_other(app, monkeypatch):
    """The field was only left when the scan could not be cut."""
    lay(app)
    app.update_photo("foto-0001", None, "Oma", "1961")
    monkeypatch.setattr(app, "_replace_by_parts", broken)
    capture = separate(app)
    wait(app)
    app.describe_scan(capture, "", taken="1965", was={})
    assert texts(app) == ("Oma\n1965", "1961")
    app.describe_scan(capture, "", taken="1966", was={"taken": "1965"})
    assert texts(app) == ("Oma\n1966", "1961")
    app.describe_scan(capture, "", "Oma", "1961")  # the same as in the old photo
    assert texts(app) == ("Oma", "1961")
    app.describe_scan(capture, "", "Ida", "1962")
    assert texts(app) == ("Oma\n1962\nIda", "1961")


@pytest.mark.parametrize("is_saved", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_late_changes_can_be_sent_twice(app, monkeypatch, fails, is_saved):
    """Either the answer was lost, or the first one could not be saved."""
    lay(app)
    app.update_photo("foto-0001", None, "Ulm\n1961", "1961")
    if fails:
        monkeypatch.setattr(app, "_replace_by_parts", broken)
    capture = separate(app)
    app.describe_scan(capture, "", "Opa", "1965", ["Bonn"])
    wait(app)
    save = app._save_texts

    def twice(change: Callable[[], None]) -> tuple[str, str]:
        monkeypatch.setattr(app, "_save_texts", save if is_saved else broken)
        with contextlib.suppress(OSError):
            change()
        monkeypatch.setattr(app, "_save_texts", save)
        change()
        return texts(app, "foto-0001" if fails else "foto-0002")

    before, day = ("Ulm\n1961\n1965\n", "1961") if fails else ("", "1965")
    assert twice(lambda: app.describe_scan(capture, "", "Opa\nIda")) == (f"{before}Opa\nIda", day)
    assert twice(lambda: app.describe_scan(capture, "", "Ida")) == (f"{before}Ida", day)
    assert twice(lambda: app.describe_scan(capture, "", tags=[])) == (f"{before}Ida", day)
    if fails:  # somebody was still typing for the old photo
        late = {"seen": ""}
        found = twice(lambda: app.update_photo("foto-0001", None, "Ulm", **late))
        assert found == ("Ulm\n1965\nIda", "1961")
        found = twice(lambda: app.update_photo("foto-0001", None, None, "1965", **late))
        assert found == ("Ulm\nIda", "1965")
        found = twice(lambda: app.update_photo("foto-0001", None, None, "1962", ["Ulla"], **late))
        assert found == ("Ulm\n1965\nIda", "1962")
        assert photos(app)["foto-0001"]["tags"] == ["Ulla"]


def texts(app: Service, name: str = "foto-0001") -> tuple[str, str]:
    photo = photos(app)[name]
    return photo["note"], photo["taken"]


def test_a_known_photo_in_a_scan_keeps_its_date(app, gate, monkeypatch):
    lay_together(app, (LOWER, 80, 60, 0))
    scan(app, "photo")
    app.update_photo("foto-0001", None, "Oma", "1961")
    save_together(app, "foto-0002", (UPPER, 80, 60, 0), (LOWER, 80, 111, 0), turn=0)
    gate.hold(monkeypatch, app, "_write_parts")
    app.separate("foto-0002", "foto-0002-1.tif")
    until(lambda: app.photos_state()["pending"], lambda: app.events)
    app.describe_scan(app.photos_state()["pending"][0]["capture"], "", "Opa", "1965")
    gate.open()
    wait(app)
    assert [len(photo["scans"]) for photo in photos(app).values()] == [2, 1]
    assert texts(app) == ("Oma\n1965\nOpa", "1961")


def test_undo_brings_the_scan_back(app, gate, monkeypatch):
    lay(app)
    before = files(app)
    separate(app)
    wait(app)
    app.undo(last_undo(app))
    wait(app)
    assert set(files(app)) == set(before)
    assert files(app)["foto-0001-1.tif"] == before["foto-0001-1.tif"]


@only_if(CHROMIUM, "Chromium is not installed")
def test_typing_replaces_nothing_that_came_meanwhile(app, page, gate, monkeypatch):
    """Somebody still types for the first photo when it gets the texts of the second one."""
    lay(app)
    gate.hold(monkeypatch, app, "_write_parts")
    monkeypatch.setattr(app, "_replace_by_parts", broken)
    capture = separate(app)
    app.describe_scan(capture, "", "Opa", "1965", ["Bonn"])
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Details").click()
    note, taken = page.locator("textarea[name=note]"), page.locator("input[name=taken]")
    note.press_sequentially("Oma")
    gate.open()
    until(lambda: texts(app) == ("Opa", "1965"), lambda: texts(app))
    expect(page.locator("#snackbar")).to_contain_text("foto-0001")  # the page knows it as well
    expect(note).to_be_focused()
    expect(note).to_have_value("Oma")
    page.keyboard.press("Tab")
    until(lambda: texts(app) == ("Oma\nOpa", "1965"), lambda: texts(app))
    expect(note).to_have_value("Oma\nOpa")
    note.fill("Opa Ernst")  # everything can be seen now
    page.keyboard.press("Tab")
    until(lambda: texts(app) == ("Opa Ernst", "1965"), lambda: texts(app))

    taken.fill("")
    page.keyboard.press("Tab")
    until(lambda: texts(app) == ("Opa Ernst", ""), lambda: texts(app))


@only_if(CHROMIUM, "Chromium is not installed")
def test_a_change_that_is_sent_twice_counts_once(app, page):
    """The first answer is lost. This photo never had anything to do with a separation."""
    app.scanner.lay(UPPER, 0)
    scan(app, "photo")
    app.update_photo("foto-0001", None, "Ulm\n1961", "1961")
    sent: list[Route] = []

    def lose_the_first_answer(route: Route) -> None:
        sent.append(route)
        if len(sent) == 1:
            assert route.fetch().ok  # the app has done it
            route.abort()
        elif len(sent) > 2:
            route.continue_()

    def until_page(is_done: Callable[[], object]) -> None:
        """The requests only go on while the browser is asked for something."""
        until(lambda: page.wait_for_timeout(50) or is_done(), lambda: (len(sent), texts(app)))

    page.route("**/api/photos/foto-0001", lose_the_first_answer)
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Details").click()
    page.locator("input[name=taken]").click()
    page.keyboard.press("Control+a")
    page.keyboard.type("1965")
    page.keyboard.press("Tab")
    until_page(lambda: len(sent) == 2)
    note = page.locator("textarea[name=note]")
    expect(note).to_have_value("Ulm\n1961")
    note.click()
    page.keyboard.press("Control+a")
    page.keyboard.type("Bonn")
    with page.expect_response("**/api/photos/foto-0001"):  # while somebody types
        sent[1].continue_()
    assert sent[0].request.post_data == sent[1].request.post_data
    assert texts(app) == ("Ulm\n1961", "1965")
    page.keyboard.press("Tab")
    until_page(lambda: texts(app) == ("Bonn", "1965"))
    expect(note).to_have_value("Bonn")


@only_if(CHROMIUM, "Chromium is not installed")
def test_the_cross_takes_away_the_date_that_it_shows(app, page, gate, monkeypatch):
    """The second photo turns out to be a known one with another date."""
    lay_together(app, (LOWER, 80, 60, 0))
    scan(app, "photo")
    app.update_photo("foto-0001", None, "Oma", "1961")
    save_together(app, "foto-0002", (UPPER, 80, 60, 0), (LOWER, 80, 111, 0), turn=0)
    gate.hold(monkeypatch, app, "_write_parts")
    app.separate("foto-0002", "foto-0002-1.tif")
    until(lambda: app.photos_state()["pending"], lambda: app.events)
    page.locator(".item .open[data-value^='.']").click()
    page.get_by_role("button", name="Details").click()
    taken = page.locator("input[name=taken]")
    taken.click()
    page.keyboard.type("1965")
    page.keyboard.press("Enter")  # the field stays in use
    until(lambda: app.photos_state()["pending"][0]["texts"].get("taken") == "1965", "not saved")
    gate.open()
    until(lambda: texts(app) == ("Oma\n1965", "1961"), lambda: texts(app))
    expect(page.locator("#snackbar")).to_contain_text("Separated into")
    wait(app)
    page.wait_for_timeout(500)  # the page knows the photo
    expect(taken).to_have_value("1965")
    page.locator("[data-action=clear-date]").click()
    expect(taken).to_have_value("1961")
    assert texts(app) == ("Oma", "1961")


@only_if(CHROMIUM, "Chromium is not installed")
def test_a_suggested_text_replaces_nothing_that_came_meanwhile(app, page, gate, monkeypatch):
    """It is taken with a click right out of the field."""
    lay(app)
    scan(app, "note", "foto-0001")
    app._being_read["mark"] = being_read(app, "foto-0001-note-1.tif")
    app._on_back("mark", Reading([], False, "Ulm"))
    gate.hold(monkeypatch, app, "_write_parts")
    monkeypatch.setattr(app, "_replace_by_parts", broken)
    app.describe_scan(separate(app), "", "Opa")
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Details").click()
    note = page.locator("textarea[name=note]")
    note.click()
    page.keyboard.type("Oma")
    gate.open()
    until(lambda: texts(app)[0] == "Opa", lambda: texts(app))
    expect(page.locator("#snackbar")).to_contain_text("foto-0001")  # the page knows it as well
    page.locator("[data-action=take-text]").click()
    until(lambda: "Ulm" in texts(app)[0], lambda: texts(app))
    assert texts(app)[0] == "Oma\nUlm\nOpa"
    expect(note).to_have_value("Oma\nUlm\nOpa")


@only_if(CHROMIUM, "Chromium is not installed")
@pytest.mark.parametrize("fails", [False, True])
def test_typing_goes_on_after_the_page_was_loaded_again(app, page, gate, monkeypatch, fails):
    """The new page does not know what was entered in the one before."""
    lay(app)
    gate.hold(monkeypatch, app, "_write_parts")
    if fails:
        monkeypatch.setattr(app, "_replace_by_parts", broken)
    capture = separate(app)
    app.describe_scan(capture, "", "Opa", "1965", ["Bonn"])
    page.reload()
    page.locator(".item .open").first.click()
    page.get_by_role("button", name="Details").click()
    note = page.locator("textarea[name=note]")
    expect(note).to_have_value("Opa")
    note.press("End")
    note.press_sequentially(" Ernst")
    gate.open()
    name = "foto-0001" if fails else "foto-0002"
    until(lambda: name in photos(app) and not app.photos_state()["pending"], "it goes on")
    wait(app)
    page.keyboard.press("Tab")
    until(lambda: texts(app, name) == ("Opa Ernst", "1965"), lambda: texts(app, name))
    expect(note).to_have_value("Opa Ernst")


@only_if(CHROMIUM, "Chromium is not installed")
@pytest.mark.parametrize("fails", [False, True])
def test_one_can_go_on_while_a_scan_is_separated(app, page, gate, monkeypatch, fails):
    lay(app)
    gate.hold(monkeypatch, app, "_write_parts")
    if fails:
        monkeypatch.setattr(app, "_replace_by_parts", broken)
    else:
        gate.hold(monkeypatch, app, "_make_master")
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Scan 1").click()
    page.get_by_role("button", name="Separate photos in this scan").click()
    picture = page.locator(".stage > img")
    expect(picture).to_have_attribute("src", re.compile("pending/"))
    expect(page.locator(".stage .busy:not(.waiting)")).to_have_text("Separating the photos")
    for name in ("Separate photos in this scan", "Delete this scan", "Download"):
        locked = page.get_by_role("button", name=name)
        expect(locked).to_be_disabled()
        expect(locked).to_have_attribute("title", "Separating the photos")
    expect(page.locator("#main").get_by_role("button", name="Add scan")).to_be_disabled()
    note = page.locator("textarea[name=note]")
    page.get_by_role("button", name="Details").click()
    note.fill("Oma")
    page.keyboard.press("Tab")
    page.get_by_role("button", name="Previous photo").click()  # new ones are on top
    expect(picture).to_have_attribute("src", re.compile("pending/"))
    expect(note).to_have_value("")
    note.fill("Opa")
    page.keyboard.press("Tab")
    until(lambda: app.photos_state()["pending"][0]["texts"].get("note") == "Opa")
    page.get_by_role("button", name="Back to overview").click()
    boxes = page.locator(".item .busy:not(.waiting)")
    expect(boxes).to_have_text(["Separating the photos"] * 2)
    for n in range(2):  # the photos are not darker
        expect(boxes.nth(n)).to_have_css("background-color", "rgba(0, 0, 0, 0)")
    page.locator(".item .open").first.click()
    gate.open()
    title = page.locator(".toolbar b")
    if fails:
        expect(note).to_have_value("Oma\nOpa")
        expect(title).to_have_text(re.compile("foto-0001"))
        page.get_by_role("button", name="Back to overview").click()
        expect(page.locator(".item")).to_have_count(1)
    else:
        expect(title).to_have_text(re.compile("foto-0002"))
        expect(note).to_have_value("Opa")
        page.get_by_role("button", name="Back to overview").click()
        expect(boxes).to_have_text(["Processing"] * 2)
        gate.open(2)
        expect(boxes).to_have_count(0)
        wait(app)
        assert [photo["note"] for photo in photos(app).values()] == ["Oma", "Opa"]
