"""A photo shows at once what its next master will look like. Nothing else is made from that."""

import re
import shutil
from collections.abc import Callable

import numpy as np
import pytest
from playwright.sync_api import expect

from photo_scanner import images, plains
from photo_scanner.previews import LARGE, SMALL
from photo_scanner.service import RequestError, Service
from tests import test_browser as browsing
from tests import test_feedback as feedback
from tests.camera import Camera, scene
from tests.conftest import CHROMIUM, only_if, until
from tests.test_browser import tile
from tests.test_imports import LAMP, file_of, ready, upload
from tests.test_service import draw_photo, last_undo, photos, scan, state, wait

app, address, page, gate = browsing.app, browsing.address, browsing.page, feedback.gate  # fixtures
LOOK = {"brightness": 40, "contrast": 60, "cast": 20}
VIEW = Camera(420, (6, 4), 3)
in_browser = only_if(CHROMIUM, "Chromium is not installed")


@pytest.fixture(autouse=True)
def has_room(monkeypatch) -> None:
    monkeypatch.setattr(plains, "ROOM", 0)


@pytest.fixture
def photo(app, gate, monkeypatch) -> dict:
    """A photo that lay turned on the glass. Its next master has to wait for the gate."""
    app.scanner.lay(draw_photo(), 92)
    scan(app, "photo")
    gate.hold(monkeypatch, app, "_make_master")
    return state(app)["master"]


def draft(app: Service, name: str = "foto-0001") -> dict | None:
    return photos(app)[name]["master"].get("draft")


def shown(app: Service) -> np.ndarray:
    return images.from_jpeg(app.draft("foto-0001", draft(app)["key"])[LARGE])


def difference(app: Service, picture: np.ndarray) -> float:
    """Between a picture and the master, in the values of the display from 0 to 1."""
    master = images.read(app.library.folder / "foto-0001.tif")
    height, width = picture.shape[:2]
    assert abs(master.shape[1] / master.shape[0] / (width / height) - 1) < 0.01
    small = images.to_float(images.resize(master, width, height))
    return float(np.abs(small - images.to_float(picture)).mean())


def crop(app: Service, turn: int = 90) -> None:
    app.edit("foto-0001", turn, 3.0, [12, 9, 30, 24])


CHANGES: dict[str, Callable[[Service], None]] = {
    "crop": crop,
    "turn": lambda app: app.turn("foto-0001", 90),
    "freshen": lambda app: app.freshen(["foto-0001"], LOOK),
    "automatic": lambda app: app.freshen(["foto-0001"], LOOK | {"automatic": 100}),
    "both": lambda app: (crop(app), app.freshen(["foto-0001"], LOOK)),
}


@pytest.mark.parametrize("change", CHANGES)
def test_the_draft_looks_like_the_next_master(app, gate, monkeypatch, photo, change):
    read = images.read
    assert "draft" not in photo
    CHANGES[change](app)
    monkeypatch.setattr(images, "read", None)  # the drive may be slow
    picture = shown(app)
    monkeypatch.setattr(images, "read", read)
    assert state(app)["master"]["version"] == photo["version"]  # the file is the one from before
    size = draft(app)["size_mm"]
    gate.open(5)
    wait(app)
    assert draft(app) is None and difference(app, picture) < 0.012
    assert state(app)["master"]["size_mm"] == pytest.approx(size, abs=0.1)


def test_a_draft_of_a_picture_from_a_camera(app, gate, monkeypatch):
    image = scene("wood", (draw_photo(150, 100, seed=3), 200, 150, 4), camera=VIEW, **LAMP)
    upload(app, file_of(image, VIEW))
    ready(app)
    gate.hold(monkeypatch, app, "_make_master")
    assert state(app)["scans"][0]["imported"]
    app.edit("foto-0001", 90, 2.0, [20, 15, 100, 60])
    app.previews.start()
    until(lambda: app.draft("foto-0001", draft(app)["key"]))
    picture = shown(app)
    gate.open()
    wait(app)
    assert difference(app, picture) < 0.012


def test_freshening_begins_with_the_draft(app, gate, monkeypatch, photo):
    crop(app)
    with monkeypatch.context() as patch:
        patch.setattr(images, "read", None)  # the drive may be slow
        early, spot = app.plain("foto-0001"), app.spot("foto-0001", 0.4, 0.6, 0.05)
        assert early.picture(LOOK)
    gate.open()
    wait(app)
    real = app.plain("foto-0001")
    assert real is not early
    assert real.suggested() == pytest.approx(early.suggested(), abs=3)
    assert app.spot("foto-0001", 0.4, 0.6, 0.05) == pytest.approx(spot, abs=2)


def test_a_draft_ends_if_the_look_is_the_old_one_again(app, gate, photo):
    app.freshen(["foto-0001"], LOOK)
    first = draft(app)["key"]
    app.freshen(["foto-0001"], LOOK | {"brightness": -40})
    assert draft(app)["key"] != first
    with pytest.raises(FileNotFoundError):
        app.draft("foto-0001", "0" * 16)
    app.freshen(["foto-0001"], LOOK | dict.fromkeys(LOOK, 0))
    assert draft(app) is None  # the master shows this already
    gate.open(5)
    wait(app)


def test_found_crops_are_shown_at_once_and_taken_back(app, gate, photo):
    sidecar = app.library.read_sidecar(app.library.photo("foto-0001"))
    crop_mm = sidecar["master"]["crop_mm"]
    sidecar["master"] |= {"crop_mm": [14, 12, 30, 24], "angle": 0.0}
    app.library.write_sidecar("foto-0001", sidecar)
    app.detect_crops(["foto-0001"])
    until(lambda: not app._detections)
    assert sorted(draft(app)["size_mm"]) == pytest.approx(sorted(crop_mm[2:]), abs=0.2)
    gate.open()
    wait(app)
    assert draft(app) is None
    app.undo(last_undo(app))
    assert sorted(draft(app)["size_mm"]) == [24, 30]
    gate.open()
    wait(app)


def test_a_master_that_fails_leaves_the_old_picture(app, gate, monkeypatch, photo):
    crop(app)
    assert draft(app)

    def fail(*args: object) -> None:
        raise OSError("Input/output error")

    combine = app._combine
    monkeypatch.setattr(app, "_combine", fail)
    gate.open()
    until(lambda: app.events)
    assert app.events[-1]["key"] == "job_failed" and app.events[-1]["photo"] == "foto-0001"
    assert draft(app) is None and state(app)["master"]["version"] == photo["version"]
    monkeypatch.setattr(app, "_combine", combine)
    app.update_photo("foto-0001", "Rome")
    app._ask_rebuild("Rome")  # it is tried again
    assert app.draft("Rome", draft(app, "Rome")["key"])[SMALL]
    gate.open()
    wait(app)
    assert draft(app, "Rome") is None and state(app)["master"]["version"] != photo["version"]


def test_waits_for_the_preview_of_the_scan(app, gate, monkeypatch, photo):
    shutil.rmtree(app.previews._folder)
    crop(app)
    told, emit = [], app.emit
    monkeypatch.setattr(app, "emit", lambda event: (told.append(event), emit(event)))
    key = draft(app)["key"]
    assert app.draft("foto-0001", key) is None
    app.previews.start()
    files = {"foto-0001-1.tif", "foto-0001.tif"}
    until(lambda: {one["file"] for one in told if one["type"] == "preview"} == files)
    assert app.draft("foto-0001", key)
    gate.open(5)
    wait(app)


FOLLOW = """() => {
  window.seen = [];
  const look = () => {
    const image = document.querySelector('.stage > img, .item .open img');
    const isThere = image?.complete && image.naturalWidth > 0;
    const entry = `${image?.src.match(/drafts|files/)} ${isThere}`;
    if (entry !== seen.at(-1)) seen.push(entry);
    requestAnimationFrame(look);
  };
  look();
}"""


@in_browser
def test_the_page_changes_the_pictures_without_a_gap(app, page, gate, photo):
    picture = page.locator(".stage > img")
    tile(page, "foto-0001").click()
    expect(picture).to_have_attribute("src", re.compile("size=2000"))
    page.evaluate(FOLLOW)
    app.freshen(["foto-0001"], LOOK)
    expect(picture).to_have_attribute("src", re.compile("drafts/.*size=2000"))
    expect(page.locator(".stage .busy:not(.waiting)")).to_have_text("Calculating master")
    picture.hover()
    page.mouse.wheel(0, -400)
    expect(page.locator(".stage.zoomed")).to_be_visible()
    page.wait_for_timeout(300)
    before = picture.bounding_box()
    gate.open()
    expect(picture).to_have_attribute("src", re.compile("files/"))
    assert picture.bounding_box() == pytest.approx(before, abs=1.5)
    assert page.evaluate("seen") == ["files true", "drafts true", "files true"]
    page.keyboard.press("Escape")
    small = page.locator(".item .open img")
    page.evaluate(FOLLOW)
    page.wait_for_timeout(200)
    crop(app)
    expect(small).to_have_attribute("src", re.compile("drafts/"))
    sign = page.locator(".item .busy:not(.waiting)")
    expect(sign.locator(".progress")).to_be_visible()
    expect(sign).to_have_css("background-color", "rgba(0, 0, 0, 0)")  # the picture is not darker
    expect(sign).to_have_text("Processing")
    page.reload()
    expect(small).to_have_attribute("src", re.compile("drafts/"))
    expect(small).not_to_have_js_property("naturalWidth", 0)
    gate.open()
    expect(small).to_have_attribute("src", re.compile("files/"))


@in_browser
def test_the_page_turns_a_photo_only_once(app, page, gate, photo):
    picture = page.locator(".stage > img")
    tile(page, "foto-0001").click()
    page.get_by_role("button", name="Turn photo right").click()
    expect(picture).to_have_class(re.compile("turn-90"))
    expect(picture).to_have_attribute("src", re.compile("drafts/"))
    expect(picture).not_to_have_class(re.compile("upright"))
    gate.open(5)
    expect(picture).to_have_attribute("src", re.compile("files/"))
    expect(picture).not_to_have_class(re.compile("upright"))


@in_browser
def test_the_page_shows_the_old_picture_again_after_a_failure(app, page, gate, monkeypatch, photo):
    picture = page.locator(".stage > img")
    tile(page, "foto-0001").click()
    crop(app)
    expect(picture).to_have_attribute("src", re.compile("drafts/"))

    def fail(*args: object) -> None:
        raise RequestError("drive_full")

    monkeypatch.setattr(app, "_combine", fail)
    gate.open()
    expect(page.locator("#snackbar")).to_contain_text("is full")
    expect(picture).to_have_attribute("src", re.compile(f"files/.*v={photo['version']}"))
