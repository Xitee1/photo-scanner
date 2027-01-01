"""The whole way from the glass to the files, with a drawn glass instead of a scanner."""

import gc
import math
import os
import shutil
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest

from photo_scanner import changes, images, orientation, processing, service, settings
from photo_scanner.backs import Reading
from photo_scanner.capabilities import Capabilities
from photo_scanner.images import MM_PER_INCH
from photo_scanner.library import folder_of
from photo_scanner.live import LiveView
from photo_scanner.scanner import Area, Found, ScannerError, ScanStopped
from photo_scanner.service import Request, RequestError, Service
from photo_scanner.workers import Heavy
from tests import conftest
from tests.conftest import DPI, LID, all_files, lay_out, place, soon, until

PX = DPI / MM_PER_INCH
LINEAR = Capabilities(
    width=215.9,
    height=297.18,
    dpi_x=[300, 600, 1200],
    dpi_y=[300, 600, 1200],
    preview_dpi=100,
    colors=["color", "gray"],
    depths=[8, 16],
    buttons=["1", "2", "3"],
    linear=True,
)
SIMPLE = Capabilities(
    width=210,
    height=297,
    dpi_x=[75, 150, 300],
    dpi_y=[],
    preview_dpi=75,
    colors=["color"],
    depths=[8],
    buttons=[],
    linear=False,
)


def draw_photo(width: float = 60, height: float = 45, *, seed: int = 1) -> np.ndarray:
    """A small one, because the time grows with the area and only the files matter here."""
    return conftest.draw_photo(width, height, seed=seed)


class DrawnScanner:
    connected = is_ready = has_searched = True
    retry_started = None
    has_driver = True
    is_stuck = False
    wanted = target = None

    def __init__(self, capabilities: Capabilities) -> None:
        self.capabilities = capabilities
        self.found = [Found("drawn", "Drawn", "drawn:0")]
        size = round(capabilities.height * PX), round(capabilities.width * PX), 3
        self.glass = np.full(size, images.encode(np.float32(0.88)), np.uint16)
        self.stop_at: float | None = None
        self.stopped = False
        self.on_line = lambda: None

    def lay(self, photo: np.ndarray, angle: float, left: float = 40, top: float = 40) -> None:
        self.glass[:] = place(photo, 0).image[0, 0]
        self.add(photo, angle, left, top)

    def add(self, photo: np.ndarray, angle: float, left: float, top: float) -> None:
        image = place(photo, angle).image
        y, x = round(top * PX), round(left * PX)
        self.glass[y : y + image.shape[0], x : x + image.shape[1]] = image

    def answers(self, found: Found) -> bool:
        return True

    def stop(self) -> None:
        self.stopped = True

    def scans_ended(self) -> None:
        pass

    def scan(self, area, dpi, color, depth, *, on_progress, silence=None):
        self.stopped = False
        dpi_x, dpi_y = dpi
        rows = slice(round(area.top * PX), round(area.bottom * PX))
        columns = slice(round(area.left * PX), round(area.right * PX))
        size = round(area.width * dpi_x / MM_PER_INCH), round(area.height * dpi_y / MM_PER_INCH)
        part = cv2.resize(self.glass[rows, columns], size, interpolation=cv2.INTER_AREA)
        samples = part
        if self.capabilities.linear:
            samples = (images.decode(part) * 65535).astype(np.uint16)
        samples = images.to_bits(samples, depth)
        if color == "gray":
            samples = samples.mean(axis=2, keepdims=True).astype(samples.dtype)
        for lines in np.linspace(0, len(samples), 6, dtype=int)[1:]:
            on_progress(samples[:lines], len(samples))
            self.on_line()
            if self.stopped:
                raise ScanStopped("stopped")
        return samples


def connect(app: Service, capabilities: Capabilities, name: str = "drawn") -> None:
    app.scanner = DrawnScanner(capabilities)
    app._on_scanner(Found(name, name, f"{name}:0"), capabilities)


def begin_here(app: Service) -> None:
    """The empty folder is the right one. Nothing goes on in the background after this."""
    app.library.usual.use()
    app.wrong = ""
    assert app.open_library()
    app._recognising.submit(lambda: None).result(60)  # it has looked for unfinished masters


@pytest.fixture
def app(tmp_path, monkeypatch) -> Iterator[Service]:
    gc.collect()  # the pictures of the test before take much memory
    monkeypatch.setattr(settings, "PHOTOS_DIR", tmp_path / "photos")
    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(orientation, "detect", lambda image: (0, 1.0))
    app = Service(lambda event: app.events.append(event) if event["type"] == "message" else None)
    app.events = []
    app._masters.start()
    connect(app, LINEAR)
    change_photo(app, dpi_x=600, dpi_y=300)
    begin_here(app)
    yield app
    app._masters.close()  # its threads would keep everything in the memory
    if isinstance(app.scanner, DrawnScanner):  # those of the previews never end
        app.scanner.glass = None


def change_photo(app: Service, **quality: object) -> None:
    before = app.profile.settings
    photo = before.photo.model_copy(update=quality)
    app.update_scanner_settings(before.model_copy(update={"photo": photo}))


def wait(app: Service, seconds: float = 90) -> None:
    def busy() -> tuple:
        names = [*app._waiting, *app._moving, *app._unsaved, *app._unassigned]
        return app.scanner_state()["phase"], names

    until(lambda: app.scanner_state()["phase"] == "idle", busy, seconds)
    for jobs in (app._recognising, app._saving, app._notes):  # in the order of their jobs
        jobs.submit(lambda: None).result(seconds)
    until(lambda: not app.is_working, busy, seconds)


def scan(app: Service, *args: str) -> None:
    app.request(Request(*args))
    wait(app)


def go_on(app: Service) -> None:
    """Scan although the app has asked, with the photo that is at the edge."""
    app.scan_anyway(app.scanner_state()["question"]["id"])
    wait(app)


def troubles(app: Service) -> list[str]:
    return [trouble["key"] for trouble in app.scanner_state()["troubles"]]


def state(app: Service) -> dict:
    return app.photos_state()["photos"][0]


def test_scan_lies_upright_in_its_file(app, monkeypatch):
    original = draw_photo()
    app.scanner.lay(original, 92)
    monkeypatch.setattr(orientation, "detect", lambda image: (270, 1.0))
    scan(app, "photo")
    photo = state(app)
    assert photo["sidecar"] == "foto-0001.tif.xmp"
    assert photo["scans"][0]["angle_on_glass"] == pytest.approx(92, abs=0.3)
    assert photo["scans"][0]["turn"] == 270
    assert images.read_dpi(app.library.folder / "foto-0001-1.tif") == pytest.approx((300, 600))
    width, height = photo["scans"][0]["size_mm"]
    assert width > height
    width, height = photo["master"]["size_mm"]
    assert width > height


def test_turning_a_scan_turns_the_photo_without_loss(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    path = app.library.folder / "foto-0001-1.tif"
    before = images.read(path)
    master = images.read(app.library.folder / "foto-0001.tif")
    app.turn("foto-0001", 90, path.name)
    assert state(app)["busy"]
    wait(app)
    assert np.array_equal(images.read(path), np.rot90(before, -1))
    turned = images.read(app.library.folder / "foto-0001.tif")
    assert np.array_equal(turned, np.rot90(master, -1))
    app.turn("foto-0001", -90)
    wait(app)
    assert np.array_equal(images.read(path), before)


def test_second_scan_and_note(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.scanner.lay(draw_photo(), 181)
    scan(app, "scan", "foto-0001")
    scan(app, "note", "foto-0001")
    app.update_photo("foto-0001", None, "Oma")
    photo = state(app)
    assert photo["note"] == "Oma"
    assert photo["master"]["combined_from"] == ["foto-0001-1.tif", "foto-0001-2.tif"]
    assert [entry.get("turn", 0) for entry in photo["scans"]] == [0, 180]
    master = images.read(app.library.folder / "foto-0001.tif")
    note = images.read(app.library.folder / "foto-0001-note-1.tif")
    app.turn("foto-0001", 90, "foto-0001-note-1.tif")
    wait(app)
    turned = images.read(app.library.folder / "foto-0001-note-1.tif")
    assert np.array_equal(turned, np.rot90(note, -1))
    assert np.array_equal(images.read(app.library.folder / "foto-0001.tif"), master)


def names_and_scans(app: Service) -> dict[str, int]:
    return {photo["name"]: len(photo["scans"]) for photo in app.photos_state()["photos"]}


def test_recognises_photos_that_were_on_the_glass_before(app):
    first, second = draw_photo(60, 45), draw_photo(60, 45, seed=2)
    app.scanner.lay(first, 1)
    scan(app, "auto")
    app.scanner.lay(second, 90)
    scan(app, "auto")
    app.scanner.lay(second, 271)
    scan(app, "auto")
    app.scanner.lay(first, 182)
    scan(app, "auto")
    assert names_and_scans(app) == {"foto-0001": 2, "foto-0002": 2}
    app.scanner.lay(first, 91)
    scan(app, "photo")
    assert names_and_scans(app) == {"foto-0001": 2, "foto-0002": 2, "foto-0003": 1}


def test_one_main_scan_for_four_photos_in_reading_order(app, monkeypatch):
    change_photo(app, dpi_x=300, dpi_y=300)
    places = [Area(x, y, 50, 40) for x, y in [(40, 20), (120, 20), (15, 175), (120, 205)]]
    prints = [service.finding.Print(area, (), False, ()) for area in reversed(places)]
    monkeypatch.setattr(service.finding, "find_photos", lambda image, dpi: prints)
    monkeypatch.setattr(app, "_ask_rebuild", lambda name: None)
    monkeypatch.setattr(app, "_remember", lambda *args: None)
    areas, read = [], app.scanner.scan
    for index, area in enumerate(places, 1):
        rows = slice(round(area.top * PX), round(area.bottom * PX))
        columns = slice(round(area.left * PX), round(area.right * PX))
        app.scanner.glass[rows, columns] = index * 10000

    def record(area, *args, **kwargs):
        areas.append(area)
        return read(area, *args, **kwargs)

    monkeypatch.setattr(app.scanner, "scan", record)
    scan(app, "photo")
    assert areas == [app.profile.glass, Area(12, 17, 161, 231)]
    saved = photos(app)
    assert len(saved) == 4
    for index, area in enumerate(places, 1):
        (entry,) = saved[f"foto-{index:04}"]["scans"]
        assert entry["position_mm"] == [area.left - 3, area.top - 3]
        picture = images.read(app.library.folder / entry["file"])
        middle = picture[len(picture) // 2, picture.shape[1] // 2, 0]
        assert middle == pytest.approx(index * 10000, abs=4)  # rounding in the tone curve


def test_recognises_two_photos_side_by_side(app):
    photos = [draw_photo(60, 45, seed=seed) for seed in (1, 2)]
    for angle in (0, 180):
        app.scanner.lay(photos[0], angle, 30, 40)
        app.scanner.add(photos[1], angle, 120, 40)
        scan(app, "auto")
    assert names_and_scans(app) == {"foto-0001": 2, "foto-0002": 2}
    for name, own_print, other in (("foto-0001", *photos), ("foto-0002", *photos[::-1])):
        paths = [app.library.folder / f"{name}-{number}.tif" for number in (1, 2)]
        entries = app.library.read_sidecar(app.library.photo(name))["scans"]
        first, second = map(app._small, [name] * 2, map(images.read, paths), entries)
        assert app._likeness(first, second) > processing.SAME_PHOTO
        likeness = [app._likeness(first, place(photo, 0)) for photo in (own_print, other)]
        assert likeness[0] > processing.SAME_PHOTO > likeness[1]


def test_split_and_merge(app):
    app.scanner.lay(draw_photo(), 1)
    scan(app, "photo")
    app.update_photo("foto-0001", None, "Oma", tags=["Oma", "Album 3"])
    app.scanner.lay(draw_photo(), 181)
    scan(app, "scan", "foto-0001")
    pixels = images.read(app.library.folder / "foto-0001-1.tif")
    app.split("foto-0001", "foto-0001-1.tif")
    wait(app)
    assert names_and_scans(app) == {"foto-0001": 1, "foto-0002": 1}
    assert np.array_equal(images.read(app.library.folder / "foto-0002-1.tif"), pixels)
    sizes = [photo["master"]["size_mm"] for photo in app.photos_state()["photos"]]
    assert sizes[0] == pytest.approx(sizes[1], abs=0.5)
    scan(app, "note", "foto-0002")
    assert [photo["tags"] for photo in photos(app).values()] == [["Oma", "Album 3"]] * 2
    app.update_photo("foto-0002", None, "Opa", tags=["Opa", "Oma"])
    app.merge(["foto-0002", "foto-0001"])
    wait(app)
    photo = state(app)
    assert names_and_scans(app) == {"foto-0001": 2}
    assert photo["note"] == "Oma\nOpa"
    assert photo["tags"] == ["Oma", "Album 3", "Opa"]
    assert [note["file"] for note in photo["notes"]] == ["foto-0001-note-1.tif"]
    assert len(photo["master"]["combined_from"]) == 2
    files = sorted(path.name for path in app.library.folder.iterdir())
    assert not [name for name in files if name.startswith("foto-0002")]


@pytest.mark.parametrize("is_early", [True, False])
def test_takes_photos_apart_that_were_combined(app, is_early):
    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
        scan(app, "note", f"foto-000{seed}")
    app.update_photo("foto-0001", None, "Christening", "1960", ["Karl"])
    app.update_photo("foto-0002", None, "Skiing", "1975", ["Inge", "Snow"])
    app.keep_scans(["foto-0002"], True)
    folder = app.library.folder

    def shown() -> dict:
        shown = photos(app)
        for photo in shown.values():
            for file in [photo["master"], *photo["scans"], *photo["notes"]]:
                file.pop("version")  # it may be a new file with the same picture
                file.pop("bytes")
        return shown

    def pictures() -> dict:
        return {path.name: images.read(path) for path in folder.glob("*.tif")}

    before, seen = shown(), pictures()
    app.merge(["foto-0001", "foto-0002"])
    if not is_early:
        wait(app)
        assert names_and_scans(app) == {"foto-0001": 2}
    [merged] = [event for event in app.events if event["key"] == "merged"]
    app.undo(merged["undo"])
    wait(app)
    assert shown() == before
    now = pictures()
    assert now.keys() == seen.keys()
    assert all(np.array_equal(now[name], seen[name]) for name in seen)
    with pytest.raises(RequestError):
        app.undo(merged["undo"])


def test_photos_that_are_taken_apart_keep_their_raw_scans(app):
    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")

    def undo_combining(keep: bool | None) -> list[bool]:
        app.events.clear()
        app.merge(["foto-0001", "foto-0002"])
        if keep is not None:
            app.keep_scans(["foto-0001"], keep)
        [merged] = [event for event in app.events if event["key"] == "merged"]
        app.undo(merged["undo"])
        wait(app)
        return [photo["keep_scans"] for photo in photos(app).values()]

    assert undo_combining(None) == [False, False]
    assert undo_combining(True) == [True, True]
    app.keep_scans(["foto-0001"], False)
    assert undo_combining(None) == [False, True]  # only one of them had it before
    assert undo_combining(True) == [False, True]


def test_does_not_take_a_photo_apart_that_was_described(app):
    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
    app.merge(["foto-0001", "foto-0002"])
    app.update_photo("foto-0001", note="Oma")
    [merged] = [event for event in app.events if event["key"] == "merged"]
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(merged["undo"])
    wait(app)
    assert names_and_scans(app) == {"foto-0001": 2} and state(app)["note"] == "Oma"


def test_a_scan_added_to_the_wrong_photo_becomes_one(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.update_photo("foto-0001", tags=["Oma"])
    app.scanner.lay(draw_photo(seed=2), 0)
    scan(app, "scan", "foto-0001")
    assert names_and_scans(app) == {"foto-0001": 1, "foto-0002": 1}
    assert not photos(app)["foto-0002"]["tags"]
    [left] = [event for event in app.events if event["key"] == "scan_left"]
    assert left["params"] == {"name": "foto-0001", "new": "foto-0002"}
    app.update_photo("foto-0001", "Garden")
    app.undo(left["undo"])
    wait(app)
    assert names_and_scans(app) == {"Garden": 2}
    with pytest.raises(RequestError):
        app.undo(left["undo"])


def test_a_scan_in_the_wrong_photo_is_noticed_after_a_restart(app, monkeypatch):
    """The app has ended after the scan was saved, but before anything else was done with it."""
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    ask = app._ask_rebuild
    monkeypatch.setattr(app, "_ask_rebuild", lambda name: None)
    app.scanner.lay(draw_photo(seed=2), 0)
    scan(app, "scan", "foto-0001")
    assert names_and_scans(app) == {"foto-0001": 2}
    monkeypatch.setattr(app, "_ask_rebuild", ask)
    app._resume_masters()
    wait(app)
    assert names_and_scans(app) == {"foto-0001": 1, "foto-0002": 1}


def test_undo_while_the_master_of_the_new_photo_is_made(app, monkeypatch):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    began, go_on = threading.Event(), threading.Event()
    make = app._make_master

    def slow(name: str, *args: object) -> Callable:
        if name == "foto-0002" and not began.is_set():
            began.set()
            assert go_on.wait(20)
        return make(name, *args)

    monkeypatch.setattr(app, "_make_master", slow)
    app.scanner.lay(draw_photo(seed=2), 0)
    app.request(Request("scan", "foto-0001"))
    assert began.wait(30)
    [left] = [event for event in app.events if event["key"] == "scan_left"]
    app.undo(left["undo"])
    app.scanner.lay(draw_photo(seed=3), 0)
    app.request(Request("photo"))  # it gets the name that is free again
    until(lambda: "foto-0002" in photos(app))
    go_on.set()
    wait(app)
    assert names_and_scans(app) == {"foto-0001": 2, "foto-0002": 1}
    master = conftest.display(images.read(app.library.folder / "foto-0002.tif"))
    original = draw_photo(seed=3)[51:-51, 51:-51]
    same_size = images.resize(master, original.shape[1], original.shape[0])
    assert np.abs(same_size - original).mean() < 0.05
    assert not list(app.library.folder.glob(".*.part*"))


def test_a_photo_that_was_scanned_as_a_note(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.update_photo("foto-0001", tags=["Oma"])
    app.scanner.lay(draw_photo(60, 45, seed=2), 0)
    scan(app, "note", "foto-0001")
    app.split("foto-0001", "foto-0001-note-1.tif")
    wait(app)
    old, new = photos(app)["foto-0001"], photos(app)["foto-0002"]
    assert not old["notes"] and old["tags"] == ["Oma"] and not new["tags"]
    assert new["scans"][0]["file"] == "foto-0002-1.tif"
    assert new["master"]["size_mm"] == pytest.approx([51.5, 36.5], abs=1)  # without the border
    original = draw_photo(60, 45, seed=2)[51:-51, 51:-51]
    master = conftest.display(images.read(app.library.folder / "foto-0002.tif"))
    assert (
        np.abs(images.resize(master, original.shape[1], original.shape[0]) - original).mean() < 0.05
    )


@pytest.mark.parametrize("scans", [1, 2])
def test_stopping_saves_nothing(app, scans):
    """Stop in the search for photos or in the real scan."""
    app.scanner.lay(draw_photo(), 2)
    seen = []

    def stop_later() -> None:
        seen.append(app.scanner_state()["phase"])
        if len(set(seen)) == scans:
            app.stop()

    app.scanner.on_line = stop_later
    scan(app, "photo")
    assert not app.library.photos()
    assert [event["key"] for event in app.events] == ["stopped"]
    app.scanner.on_line = lambda: None
    scan(app, "photo")
    assert list(app.library.photos()) == ["foto-0001"]


def test_a_fault_stays_until_the_next_scan(app):
    def fail(text: str) -> Callable:
        def scan_nothing(*args: object, **kwargs: object) -> None:
            raise ScannerError(text)

        return scan_nothing

    works = app.scanner.scan
    faults = {
        "not enough temporary disk space for 1717699728 bytes": "scan_temporary_space",
        "cannot read: Error during device I/O": "scan_failed",
        "cannot start: Device busy": "scanner_is_used",
        "cannot start: Scanner cover is open": "cover_open",
        "scanner disconnected": "scanner_gone",
    }
    for text, key in faults.items():
        app.scanner.scan = fail(text)
        scan(app, "photo")
        assert troubles(app) == [key]
    app.scanner.scan = works
    scan(app, "photo")
    assert troubles(app) == ["nothing_found"]
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    assert troubles(app) == [] and not app.events


def test_live_picture_grows(app):
    app.scanner.lay(draw_photo(), 2)
    seen = []

    def look() -> None:
        live = app.live.picture()
        picture = cv2.imdecode(np.frombuffer(live.jpeg, np.uint8), cv2.IMREAD_COLOR)
        seen.append((live.edge / live.rows * LINEAR.height, len(picture), picture.min()))
        assert app.scanner_state()["reading"]

    app.scanner.on_line = look
    scan(app, "photo")
    search, photo = seen[:5], seen[5:]
    assert [height for _, height, _ in search] == sorted({height for _, height, _ in search})
    assert search[-1][0] == pytest.approx(LINEAR.height)
    assert 40 < photo[0][0] < photo[-1][0] < 140
    assert photo[-1][2] < 60  # the photo has its full strength again
    assert not app.scanner_state()["reading"]


def test_previews_without_reading_the_files(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.turn("foto-0001", 90)
    wait(app)
    change = app.library.folder / "foto-0001.tif"
    data = app.previews.get(change, 400)
    height, width = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[:2]
    assert height > width
    assert app.previews.get(app.library.folder / "foto-0001-1.tif", 2000)
    app.update_photo("foto-0001", "Garden")
    assert app.previews.get(app.library.folder / "Garden.tif", 2000)


def test_edge_belongs_to_the_live_picture():
    live = LiveView()
    glass, photo = Area(0, 0, 200, 300), Area(50, 100, 80, 60)
    live.clear(glass)
    assert live.picture() is None

    def picture() -> tuple[np.ndarray, int | None]:
        now = live.picture()
        return cv2.imdecode(np.frombuffer(now.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE), now.edge

    for lines in (333, 701, 1000):
        live.add(glass, np.zeros((lines, 600, 3), np.uint8), 1000, False)
        image, edge = picture()
        assert len(image) == edge == round(lines / 1000 * live.picture().rows)
    live.rest()
    live.wait_for([photo])
    assert picture()[1] is None
    for lines in (77, 500):
        live.add(photo, np.zeros((lines, 600, 3), np.uint8), 1000, False)
        image, edge = picture()
        column = image[:, round(90 / 200 * image.shape[1])]
        assert column[edge - 3] < 60 < column[edge + 3]


@pytest.mark.parametrize("area", [None, (6, 21)])
def test_setup_finds_the_streaks(app, area):
    sheet = np.random.default_rng(0).normal(0.9, 0.004, app.scanner.glass.shape)
    if area:
        columns = slice(round(area[0] * PX), round(area[1] * PX))
        width = columns.stop - columns.start
        lines = np.repeat(np.random.default_rng(1).normal(1, 0.03, width // 6 + 1), 6)[:width]
        sheet[:, columns] *= lines[:, None]
    app.scanner.glass = (np.clip(sheet, 0, 1) * 65535).astype(np.uint16)
    scan(app, "setup")
    found = app.scanner_state()["setup"]["streaks"]
    if area:
        (start, end) = found[0]
        assert (len(found), start) == (1, 0) and end == pytest.approx(area[1], abs=2)
    else:
        assert found == []
    assert app.setup.picture.startswith(b"\x89PNG")
    app.finish_setup(found)
    connect(app, LINEAR)
    assert app.settings_state()["scanner_settings"]["streaks"] == found
    assert app.scanner_state()["light"]
    assert app.scanner_state()["setup"] is None


@pytest.mark.parametrize(("color", "depth"), [("color", 8), ("gray", 16)])
def test_ready_tone_curve_stays_as_it_is(app, color, depth):
    """Samples with a tone curve look the same as linear ones that got theirs from the app."""
    masters = []
    for linear in (True, False):
        connect(app, replace(LINEAR, linear=linear))
        app.scanner.lay(draw_photo(), 2)
        change_photo(app, color=color, depth=depth)
        scan(app, "photo")
        photo = app.photos_state()["photos"][-1]
        assert (photo["scans"][0]["color"], photo["scans"][0]["depth"]) == (color, depth)
        masters.append(images.read(app.library.folder / photo["master"]["file"]))
        assert masters[-1].shape[2] == (3 if color == "color" else 1)
        assert masters[-1].dtype == f"uint{depth}"
    height, width = (min(sizes) for sizes in zip(*(m.shape[:2] for m in masters), strict=True))
    first, other = (images.to_float(master[:height, :width]) for master in masters)
    assert np.abs(first - other).mean() < 0.02


def test_scanner_with_few_abilities(app):
    connect(app, SIMPLE, "simple")
    assert app.settings_state()["scanner_settings"] == {
        "photo": {"dpi_x": 300, "dpi_y": 300, "color": "color", "depth": 8},
        "note": {"dpi_x": 300, "dpi_y": 300, "color": "color", "depth": 8},
        "buttons": {},
        "streaks": None,
    }
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    photo = state(app)
    assert photo["scans"][0]["dpi"] == [300, 300]
    assert photo["scans"][0]["scanner"] == "simple"
    assert photo["master"]["size_mm"] == pytest.approx([51.5, 36.5], abs=1)


def test_every_scanner_keeps_its_settings(app):
    connect(app, SIMPLE, "simple")
    change_photo(app, dpi_x=150, dpi_y=150)
    connect(app, LINEAR)
    assert (app.profile.settings.photo.dpi_x, app.profile.settings.photo.depth) == (600, 16)
    connect(app, SIMPLE, "simple")
    assert app.profile.settings.photo.dpi_x == 150


def test_time_is_learned(app):
    change_photo(app, dpi_x=300, dpi_y=300)
    app.scanner.lay(draw_photo(), 2)
    seen = []
    app.scanner.on_line = lambda: seen.append(app.scanner_state())
    assert app.settings_state()["estimates"]["photo"]["seconds"] is None
    scan(app, "photo")
    done = [entry["done"] for entry in seen]
    assert 0 < done[0] < 1 and done[-1] == pytest.approx(1)
    assert all(before < after for before, after in pairwise(done))
    connect(app, LINEAR)
    estimates = app.settings_state()["estimates"]
    assert estimates["photo"]["seconds"] is not None
    change_photo(app, dpi_x=1200)
    assert app.settings_state()["estimates"]["photo"]["seconds"] is None


def scan_note(app: Service, monkeypatch, **quality: object) -> tuple[list[Area], dict, np.ndarray]:
    """Scan a note. Returns the areas that the scanner has read, its entry and its picture."""
    settings = app.profile.settings
    note = settings.note.model_copy(update=quality)
    app.update_scanner_settings(settings.model_copy(update={"note": note}))
    areas, read = [], app.scanner.scan
    with monkeypatch.context() as patch:
        patch.setattr(
            app.scanner, "scan", lambda area, *a, **k: (areas.append(area), read(area, *a, **k))[1]
        )
        scan(app, "note", "foto-0001")
    entry = state(app)["notes"][-1]
    return areas, entry, images.read(app.library.folder / entry["file"])


@pytest.mark.parametrize("color", ["color", "gray"])
def test_a_note_with_few_dpi_is_scanned_only_once(app, monkeypatch, color):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    slip, other = draw_photo(90, 60, seed=4), draw_photo(40, 30, seed=5)
    lay_together(app, (slip, 90, 80, 3), (other, 60, 200, 0))  # only the larger one is meant
    once, entry, picture = scan_note(app, monkeypatch, color=color)
    assert once == [app.profile.glass]
    monkeypatch.setattr(service, "DIRECT_DPI", 0)
    twice, before, wanted = scan_note(app, monkeypatch)
    assert len(twice) == 2 and picture.shape == pytest.approx(wanted.shape, abs=8)
    assert entry["capture"] != before["capture"]
    changing = {"file", "number", "version", "bytes", "scanned", "capture"}
    kept = [{k: v for k, v in one.items() if k not in changing} for one in (entry, before)]
    assert kept[0] == kept[1]
    small = [cv2.resize(one, (60, 40), interpolation=cv2.INTER_AREA) for one in (picture, wanted)]
    assert np.corrcoef(small[0].ravel(), small[1].ravel())[0, 1] > 0.98


def test_a_note_with_more_dpi_is_searched_first(app, monkeypatch):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    areas, *_ = scan_note(app, monkeypatch, dpi_x=600)  # the higher one counts
    assert len(areas) == 2 and areas[1] != areas[0] == app.profile.glass


def test_scanning_a_note_once(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    seen = []
    app.scanner.on_line = lambda: seen.append(app.scanner_state())
    scan(app, "note", "foto-0001")
    assert {one["phase"] for one in seen} == {"scanning"}
    done = [one["done"] for one in seen]
    assert all(before < after for before, after in pairwise(done)) and done[-1] == pytest.approx(1)
    times = app.profile.times
    seconds = app.settings_state()["estimates"]["note"]["seconds"]
    assert seconds == round(times.scan((300, 300), app.profile.glass.height))

    app.scanner.on_line = app.stop
    scan(app, "note", "foto-0001")
    assert app.events[-1]["key"] == "stopped" and len(state(app)["notes"]) == 1
    app.scanner.on_line = lambda: None
    lay_together(app)
    scan(app, "note", "foto-0001")
    assert troubles(app) == ["nothing_found"] and len(state(app)["notes"]) == 1


def test_buttons(app):
    app.scanner.lay(draw_photo(), 2)
    for name in ("4", "3"):  # not known, nothing to add a note to
        app._on_button(name)
        assert app.scanner_state()["phase"] == "idle"
    assert [event["key"] for event in app.events] == ["no_photo_yet"]
    app._on_button("1")
    wait(app)
    app.scanner.lay(draw_photo(), 182)
    app._on_button("2")
    wait(app)
    assert names_and_scans(app) == {"foto-0001": 2}


def test_without_a_scanner(app, monkeypatch):
    fresh = Service(lambda event: None)
    assert fresh.settings_state()["capabilities"] is None
    assert fresh.scanner_state()["current"] is None
    with pytest.raises(RequestError):
        fresh.update_scanner_settings(app.profile.settings)


def add_photos(app: Service, *names: str) -> None:
    """Small finished photos without scans."""
    for name in names:
        images.write(
            app.library.folder / f"{name}.tif", np.zeros((9, 9, 3), np.uint8), None, "tiff"
        )


def photos(app: Service) -> dict[str, dict]:
    return {photo["name"]: photo for photo in app.photos_state()["photos"]}


def files(app: Service) -> dict[str, bytes]:
    return all_files(app.library.folder)


def last_undo(app: Service) -> str:
    return [event["undo"] for event in app.events if event["undo"]][-1]


def as_made_by_the_app(app: Service, name: str, sidecar: dict) -> dict:
    """The sidecar with what the app writes down about the files that it has made."""
    master = app.library.folder / f"{name}.tif"
    for entry in sidecar["scans"]:
        entry["written"] = [*changes.size_and_time(master.with_name(entry["file"]))]
    known = {"master_file": [*changes.size_and_time(master)]}
    return sidecar | known | {"master_digest": images.digest(master)}


def deleted(app: Service, folder: str = "") -> list[dict]:
    """What the trash shows, without the earlier versions of files."""
    return [entry for entry in app.trash_state(folder) if entry["kind"] != "versions"]


def in_trash(app: Service, folder: str = "") -> dict[str, str]:
    """What the page sends to erase everything that it shows."""
    shown = app.trash_state(folder)
    return {key: version for one in shown for key, version in one["entries"].items()}


def test_describes_several_photos(app):
    add_photos(app, "a", "b", "c")
    app.update_photo("a", None, "Oma", "1960", ["Oma"])
    app.update_photo("c", None, "Opa", "1970")
    app.describe(["a", "b"], "07.1965", "Zürich", ["Album 3", "oma"])
    found = {name: (photo["taken"], photo["note"]) for name, photo in photos(app).items()}
    assert found == {
        "a": ("1965-07", "Oma\nZürich"),
        "b": ("1965-07", "Zürich"),
        "c": ("1970", "Opa"),
    }
    assert [photos(app)[name]["tags"] for name in "abc"] == [
        ["Oma", "Album 3"],
        ["Album 3", "oma"],
        [],
    ]
    app.describe(["a", "c"], "", "Album 2", [])
    assert [photos(app)[name]["taken"] for name in "ac"] == ["1965-07", "1970"]
    app.describe(["b"], "1960 – 1966", "", [])
    assert (photos(app)["b"]["taken"], photos(app)["b"]["note"]) == ("1960/1966", "Zürich")
    app.update_photo("a", tags=[])
    assert photos(app)["a"]["tags"] == []


def test_invalid_date_changes_nothing(app):
    add_photos(app, "a")
    for call, reason in (
        (lambda: app.update_photo("a", None, "New", "31.02.1965"), "no_such_date"),
        (lambda: app.describe(["a"], "1965-1960", "New", ["Oma"]), "invalid_date"),
    ):
        with pytest.raises(RequestError, match=reason):
            call()
    assert list(files(app)) == ["a.tif"]


def test_undo_deleting_photos(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    scan(app, "note", "foto-0001")
    app.update_photo("foto-0001", None, "Oma", "1965")
    add_photos(app, "Käfer")
    before = files(app)
    app.delete_photos(["foto-0001", "Käfer"])
    assert photos(app) == {} and files(app) == {}
    assert app._next_name() == "foto-0001"
    app.undo(last_undo(app))
    assert files(app) == before
    assert not deleted(app)
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(last_undo(app))
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo("../config")


def test_undo_takes_the_next_free_name(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.update_photo("foto-0001", None, "Oma")
    add_photos(app, "Käfer")
    app.delete_photos(["foto-0001", "Käfer"])
    add_photos(app, "foto-0001", "Käfer")
    app.undo(last_undo(app))
    found = photos(app)
    assert list(found) == ["Käfer", "Käfer (2)", "foto-0001", "foto-0002"]
    assert (found["foto-0001"]["note"], found["foto-0002"]["note"]) == ("", "Oma")
    assert found["foto-0002"]["master"]["combined_from"] == ["foto-0002-1.tif"]
    assert found["foto-0002"]["scans"][0]["dpi"] == [600, 300]
    app.turn("foto-0002", 90)
    wait(app)
    assert not [event for event in app.events if event["key"] == "job_failed"]


def test_undo_deleting_a_note(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    scan(app, "note", "foto-0001")
    before = state(app)["notes"]
    app.delete_file("foto-0001", "foto-0001-note-1.tif")
    assert state(app)["notes"] == []
    app.undo(last_undo(app))
    assert state(app)["notes"] == before


@pytest.mark.parametrize("number", [1, 2])
def test_undo_deleting_a_scan(app, number):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.scanner.lay(draw_photo(), 91)
    scan(app, "scan", "foto-0001")
    app.edit("foto-0001", 90, 1.5, [14, 12, 40, 28])
    wait(app)
    before, pictures = state(app), files(app)
    app.delete_file("foto-0001", f"foto-0001-{number}.tif")
    wait(app)
    assert len(state(app)["scans"]) == 1
    app.undo(last_undo(app))
    wait(app)
    after = state(app)
    for photo in (before, after):
        for entry in (photo["master"], *photo["scans"]):
            entry.pop("version")
    assert after == before
    now = files(app)
    for name in ("foto-0001.tif", "foto-0001-1.tif", "foto-0001-2.tif"):
        assert now[name] == pictures[name]


def test_scan_comes_back_as_the_last_one_after_changes(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.scanner.lay(draw_photo(), 91)
    scan(app, "scan", "foto-0001")
    app.delete_file("foto-0001", "foto-0001-1.tif")
    wait(app)
    app.turn("foto-0001", 90)
    wait(app)
    turn = state(app)["master"]["turn"]
    app.undo(last_undo(app))
    wait(app)
    assert [entry["file"] for entry in state(app)["scans"]] == [
        "foto-0001-2.tif",
        "foto-0001-3.tif",
    ]
    assert state(app)["master"]["turn"] == turn
    assert len(state(app)["master"]["combined_from"]) == 2


class SlowFiles:
    """Every reading of a picture stops until it is allowed to go on."""

    def __init__(self, monkeypatch) -> None:
        self.names: list[str] = []
        self.gate = threading.Event()
        self.gate.set()
        self.waits = threading.Event()
        real = images.read

        def read(path) -> np.ndarray:
            self.names.append(path.name)
            if not self.gate.is_set():
                self.waits.set()
                assert self.gate.wait(20)
            return real(path)

        monkeypatch.setattr(images, "read", read)

    def stop(self) -> None:
        self.waits.clear()
        self.gate.clear()


def two_scans(app: Service) -> dict[str, bytes]:
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.scanner.lay(draw_photo(), 91)
    scan(app, "scan", "foto-0001")
    return files(app)


def test_note_does_not_wait_for_the_master(app, monkeypatch):
    """Nothing gets lost that comes while a master is made."""
    made, keep = [], app._plains.remember
    monkeypatch.setattr(app._plains, "remember", lambda *args: (made.append(args[0]), keep(*args)))
    slow = SlowFiles(monkeypatch)
    slow.stop()
    app.scanner.lay(draw_photo(), 2)
    app.request(Request("photo"))
    assert slow.waits.wait(20)  # the master is being made now
    until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state)
    app.request(Request("note", "foto-0001"))
    until(lambda: state(app)["notes"] and not state(app)["notes"][0]["saving"])
    assert state(app)["busy"] and not state(app)["master"]
    answer(app, "foto-0001-note-1.tif", "1996-04")
    app.update_photo("foto-0001", note="Oma", tags=["Family"])
    app.scanner.lay(draw_photo(), 182)
    app.request(Request("scan", "foto-0001"))
    until(lambda: len(state(app)["scans"]) == 2 and not state(app)["scans"][1]["saving"])
    slow.gate.set()
    wait(app)
    photo = state(app)
    assert photo["master"]["combined_from"] == ["foto-0001-1.tif", "foto-0001-2.tif"]
    assert (photo["note"], photo["tags"], photo["taken"]) == ("Oma", ["Family"], "1996-04")
    assert photo["notes"][0]["dpi"] and not photo["busy"]
    assert len(made) == 1  # the first one was given up


def test_shows_a_scan_before_it_is_saved(app, monkeypatch):
    gate = threading.Event()
    real = images.write
    monkeypatch.setattr(images, "write", lambda *args: (gate.wait(20), real(*args)))
    app.scanner.lay(draw_photo(), 2)
    for kind in ("photo", "note"):
        app.request(Request(kind, "foto-0001" if kind == "note" else None))
        until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state)
        shown = state(app)["scans" if kind == "photo" else "notes"][0]
        assert shown["saving"]
        path = app.library.folder / shown["file"]
        assert not path.exists()
        pictures = [np.frombuffer(app.previews.get(path, size), np.uint8) for size in (400, 2000)]
        sizes = [max(cv2.imdecode(data, cv2.IMREAD_COLOR).shape) for data in pictures]
        assert sizes[0] == 400 and sizes[1] > 700
        with pytest.raises(RequestError, match="photo_busy"):
            app.delete_file("foto-0001", shown["file"])
    gate.set()
    wait(app)
    assert {"foto-0001.tif", "foto-0001-1.tif", "foto-0001-note-1.tif"} < files(app).keys()
    assert not state(app)["scans"][0]["saving"]


def test_recognises_a_photo_without_its_master(app, monkeypatch):
    app._masters = Heavy(app._make, lambda: None)  # does not begin yet
    app.scanner.lay(draw_photo(), 2)
    app.request(Request("photo"))
    until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state)
    slow = SlowFiles(monkeypatch)
    app.scanner.lay(draw_photo(), 181)
    app.request(Request("auto"))
    until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state)
    app._recognising.submit(lambda: None).result()
    assert not slow.names  # it was still in the memory
    app._masters.start()
    wait(app)
    assert names_and_scans(app) == {"foto-0001": 2}


@pytest.mark.parametrize("ends", ["app", "power", "stopped", "well"])
def test_tells_at_the_next_start_that_a_scan_was_interrupted(app, ends):
    def end() -> None:
        app.scanner.on_line = lambda: None
        if ends == "power":
            seen.append(troubles(Service(lambda event: None)))
        elif ends == "app":
            app._has_ended.set()  # before it closes the scanner
            raise ScannerError("scanner disconnected")
        elif ends == "stopped":
            app.stop()

    seen: list[list[str]] = []
    app.scanner.on_line = end
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    again = Service(lambda event: None)
    seen.append(troubles(again))
    if ends == "power":
        assert seen == [["interrupted"], []]
    else:
        assert seen == [["interrupted"] if ends == "app" else []]


@pytest.mark.parametrize("fails", [False, True])
def test_unsaved_scans_survive_the_end(app, monkeypatch, fails):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.update_photo("foto-0001", note="Oma")
    gate = threading.Event()
    real = images.write

    def write(*args: object) -> None:
        gate.wait(20)
        raise OSError(28, "no space")

    monkeypatch.setattr(images, "write", write)
    if fails:
        gate.set()
    requests = Request("scan", "foto-0001"), Request("note", "foto-0001"), Request("photo")
    for request, angle in zip(requests, (92, 92, 182), strict=True):
        app.scanner.lay(draw_photo(), angle)
        app.request(request)
        until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state)
    if fails:
        wait(app)
        assert troubles(app)[-1] == "not_saved"
    app.scanner.close = lambda: None
    app.close()
    gate.set()
    for jobs in (app._saving, app._notes):
        jobs.shutdown(wait=True)
    assert "foto-0001-2.tif" not in files(app)

    monkeypatch.setattr(images, "write", real)
    (app.library.folder / "foto-0001.tif").unlink()  # a master is missing as well
    again = Service(lambda event: None)
    again._masters.start()
    connect(again, LINEAR)
    again.open_library()
    wait(again)
    found = photos(again)
    assert {name: len(photo["scans"]) for name, photo in found.items()} == {
        "foto-0001": 2,
        "foto-0002": 1,
    }
    assert found["foto-0001"]["note"] == "Oma" and len(found["foto-0001"]["notes"]) == 1
    assert all(photo["master"]["combined_from"] for photo in found.values())
    assert len(found["foto-0001"]["master"]["combined_from"]) == 2
    assert not list((settings.CONFIG_DIR / "unsaved").iterdir())


def shown(app: Service) -> dict:
    """What an open window shows of the first photo after everything until now."""
    app._showing.submit(lambda: None).result(20)
    return app.sent[-1]["photos"][0]


def shown_scans(app: Service) -> list[str]:
    """What the browser has got last, nobody watches the folder here."""
    return [entry["file"] for entry in shown(app)["scans"]]


@pytest.fixture
def sending(app) -> Service:
    app.sent = []
    before = app.emit
    app.emit = lambda event: (before(event), event["type"] == "photos" and app.sent.append(event))
    app.viewed = {""}
    return app


def test_deleted_scan_is_gone_at_once(sending, monkeypatch):
    app = sending
    before = two_scans(app)
    slow = SlowFiles(monkeypatch)
    slow.stop()
    app.turn("foto-0001", 90)  # an earlier job that takes long
    assert slow.waits.wait(5)
    app.delete_file("foto-0001", "foto-0001-1.tif")
    assert app.events[-1]["key"] == "deleted" and app.events[-1]["undo"]
    assert shown_scans(app) == ["foto-0001-2.tif"]
    assert app.sent[-1]["photos"][0]["busy"]
    assert "foto-0001-1.tif" not in files(app)
    app.undo(last_undo(app))
    assert shown_scans(app) == ["foto-0001-1.tif", "foto-0001-2.tif"]
    app.delete_file("foto-0001", "foto-0001-2.tif")
    slow.gate.set()
    wait(app)
    assert state(app)["master"]["combined_from"] == ["foto-0001-1.tif"]
    app.undo(last_undo(app))
    wait(app)
    app.turn("foto-0001", -90)
    wait(app)
    assert files(app)["foto-0001.tif"] == before["foto-0001.tif"]
    assert not list(app.library.folder.glob(".*part*"))


def test_undo_before_the_master_is_begun(sending, monkeypatch):
    app = sending
    before = two_scans(app)
    slow = SlowFiles(monkeypatch)
    for other in ("foto-0001-1.tif", "foto-0001-2.tif"):
        with app._masters._changed:  # no job is begun meanwhile
            app.delete_file("foto-0001", other)
            assert len(shown_scans(app)) == 1
            app.undo(last_undo(app))
        wait(app)
    assert not slow.names
    until(lambda: not shown(app)["busy"])  # until the last event has come
    now = files(app)
    assert {name: now[name] for name in now if name.endswith(".tif")} == {
        name: before[name] for name in before if name.endswith(".tif")
    }


def test_deleting_fails(sending, monkeypatch):
    app = sending
    before = two_scans(app)

    def rename(old, new) -> None:
        raise PermissionError(13, "read-only")

    with monkeypatch.context() as patch:
        patch.setattr(changes, "rename", rename)
        with pytest.raises(RequestError, match="cannot_delete"):
            app.delete_file("foto-0001", "foto-0001-1.tif")
    assert files(app) == before
    app.delete_file("foto-0001", "foto-0001-1.tif")
    with pytest.raises(RequestError, match="only_scan"):  # the count is right without waiting
        app.delete_file("foto-0001", "foto-0001-2.tif")
    wait(app)


@pytest.mark.parametrize("kind", ["scan", "auto"])
@pytest.mark.parametrize("ends", ["well", "stopped"])
def test_only_scan_is_replaced_by_a_new_one(app, kind, ends):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    scan(app, "note", "foto-0001")
    app.update_photo("foto-0001", None, "Oma", "1965", ["Family"])
    app.edit("foto-0001", 90, 2.0, [14, 12, 40, 28])
    wait(app)
    before = files(app)
    app.scanner.lay(draw_photo(), 91)
    deleted = []

    def delete() -> None:
        if app.scanner_state()["phase"] != "scanning" or deleted:
            return
        until(lambda: "foto-0001" in app.scanner_state()["expected"])
        deleted.append(1)
        app.delete_file("foto-0001", "foto-0001-1.tif")
        now = state(app)
        assert (now["scans"], now["master"] and now["master"].get("file")) == ([], None)
        assert (now["note"], now["taken"], now["tags"]) == ("Oma", "1965", ["Family"])
        if ends == "stopped":
            app.stop()

    app.scanner.on_line = delete
    scan(app, kind, *(["foto-0001"] if kind == "scan" else []))
    app.scanner.on_line = lambda: None
    now = state(app)
    assert (now["note"], now["taken"], now["tags"]) == ("Oma", "1965", ["Family"])
    assert len(now["notes"]) == 1 and list(photos(app)) == ["foto-0001"]
    assert app.scanner_state()["expected"] == []
    if ends == "well":
        assert len(now["scans"]) == 1
        assert now["master"]["size_mm"] == pytest.approx([28, 40], abs=0.3)  # the crop is kept
    else:
        assert not now["scans"]
    app.undo(last_undo(app))
    wait(app)
    assert len(state(app)["scans"]) == (2 if ends == "well" else 1)
    if ends == "stopped":
        now = files(app)
        assert now.keys() == before.keys()
        assert all(now[name] == before[name] for name in now if name.endswith(".tif"))
        assert "empty" not in state(app)["master"] and not state(app)["busy"]
    assert not [event for event in app.events if event["key"] == "job_failed"]


def test_photo_is_deleted_while_it_is_scanned(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.update_photo("foto-0001", None, "Oma")
    before = files(app)
    with pytest.raises(RequestError, match="only_scan"):
        app.delete_file("foto-0001", "foto-0001-1.tif")
    app.scanner.on_line = lambda: "foto-0001" in photos(app) and app.delete_photos(["foto-0001"])
    app.scanner.lay(draw_photo(seed=5), 91)
    scan(app, "scan", "foto-0001")
    app.scanner.on_line = lambda: None
    assert [photo["note"] for photo in photos(app).values()] == [""]
    app.undo(last_undo(app))
    found = photos(app)
    assert sorted(photo["note"] for photo in found.values()) == ["", "Oma"]
    assert all(len(photo["scans"]) == 1 for photo in found.values())
    old = next(name for name, photo in found.items() if photo["note"])
    assert files(app)[f"{old}-1.tif"] == before["foto-0001-1.tif"]


def being_read(app: Service, name: str) -> tuple[Path, str]:
    """A note as the app knows it while its text is read."""
    path = app.library.folder / name
    for photo in app.library.photos(folder_of(name)).values():
        for entry in app.library.read_sidecar(photo).get("note_scans", []):
            if entry["file"] == path.name:
                return path, service._capture(entry)
    raise AssertionError("there is no such note")


def answer(app: Service, name: str, *days: str, sure: bool = True) -> None:
    """The text on a note is read."""
    app._being_read[name] = being_read(app, name)
    app._on_back(name, Reading(list(days), sure))


def add_note(app: Service, *days: str, sure: bool = True) -> None:
    """Scan a note on which these dates are read."""
    scan(app, "note", "foto-0001")
    note = max(app.library.photo("foto-0001").notes.values())
    answer(app, note.name, *days, sure=sure)


def dated(app: Service) -> tuple[str, bool, list[str]]:
    photo = state(app)
    return photo["taken"], photo["stamped"], photo["suggested"]


def test_date_from_the_back(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    messages = len(app.events)
    add_note(app)
    assert dated(app) == ("", False, [])
    assert [event["key"] for event in app.events[messages:]] == ["nothing_read"]
    add_note(app, "1996-04")
    assert dated(app) == ("1996-04", True, [])
    assert app.events[-1]["key"] == "date_entered"
    key = last_undo(app)
    app.undo(key)
    assert dated(app) == ("", False, [])
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(key)
    add_note(app, "1998-05")
    assert dated(app) == ("1998-05", True, [])
    add_note(app, "1999-05-04", "1999-04-05", sure=False)
    assert dated(app) == ("1998-05", True, ["1999-05-04", "1999-04-05"])
    app.dismiss_date("foto-0001", "1999-05-04")
    add_note(app, "1999-05-04")
    assert dated(app) == ("1998-05", True, ["1999-04-05"])
    app.update_photo("foto-0001", taken="1999")
    assert dated(app) == ("1999", False, ["1998-05", "1999-04-05"])
    app.update_photo("foto-0001", taken="1998-05")
    assert dated(app) == ("1998-05", False, ["1999-04-05"])


def test_date_from_the_back_is_not_entered(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.update_photo("foto-0001", taken="1996-04-12")
    add_note(app, "1996-04")
    assert dated(app) == ("1996-04-12", False, [])  # says the same
    add_note(app, "1998-05")
    assert dated(app) == ("1996-04-12", False, ["1998-05"])
    app.update_photo("foto-0001", taken="")
    assert dated(app) == ("", False, ["1996-04", "1998-05"])
    add_note(app, "1996-04")  # the notes do not agree
    assert dated(app) == ("", False, ["1996-04", "1998-05"])


def test_text_from_the_back(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    scan(app, "note", "foto-0001")
    text = "Holidays at the lake\nwith Grandma"
    app._being_read["mark"] = being_read(app, "foto-0001-note-1.tif")
    app._on_back("mark", Reading([], False, text))
    assert state(app)["notes"][0]["text"] == text
    assert state(app)["note"] == ""  # only a suggestion
    assert state(app)["check"] == []
    app.dismiss_text("foto-0001", "foto-0001-note-1.tif")
    assert "text" not in state(app)["notes"][0]


def both(app: Service) -> dict[str, tuple]:
    """Everything that the sidecars say about the dates and notes of two photos."""
    result = {}
    for name, photo in app.library.photos().items():
        sidecar = app.library.read_sidecar(photo)
        notes = sidecar.get("note_scans", [])
        dates = [sidecar.get(key, "") for key in ("taken", "stamped", "note")]
        files = {path.name: images.digest(path) for path in photo.notes.values()}
        result[name] = dates, notes, files, sidecar.get("dismissed", [])
    return result


@pytest.fixture
def pair(app):
    """Two photos with a note each, a date and a text were read on that of the first one."""
    for seed in (1, 7):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
    scan(app, "note", "foto-0001")
    scan(app, "note", "foto-0002")
    name = "foto-0001-note-1.tif"
    app._being_read[name] = being_read(app, name)
    app._on_back(name, Reading(["1996-04"], True, "At the lake"))
    return app


def move_note(app: Service, source: str = "foto-0001", target: str = "foto-0002") -> str:
    versions = {one["name"]: one["version"] for one in app.photos_state()["photos"]}
    file = next(iter(app.library.photo(source).notes.values())).name
    file = app.move_note(source, file, target, versions)
    assert app.events[-1]["key"] == "note_moved" and app.events[-1]["params"] == {"name": target}
    return file


def test_a_note_goes_to_another_photo_with_its_date(pair):
    app, before = pair, both(pair)
    entry = before["foto-0001"][1][0]
    assert move_note(app) == "foto-0002-note-2.tif"
    now = both(app)
    assert now["foto-0001"][:3] == (["", "", ""], [], {})
    assert now["foto-0002"][0] == ["1996-04", "1996-04", ""]
    assert now["foto-0002"][1][1] == {**entry, "file": "foto-0002-note-2.tif"}
    assert [*now["foto-0002"][2].values()][1:] == [*before["foto-0001"][2].values()]
    key = last_undo(app)
    app.undo(key)
    assert both(app) == before
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(key)


@pytest.mark.parametrize("target", ["dated", "refused", "other note"])
def test_the_date_of_a_moved_note_is_only_suggested(pair, target):
    app = pair
    if target == "dated":
        app.update_photo("foto-0002", taken="1990")
    elif target == "refused":
        app.dismiss_date("foto-0002", "1996-04")
    else:
        answer(app, "foto-0002-note-1.tif", "1998-05", sure=False)
    before = both(app)
    move_note(app)
    first, second = app.photos_state()["photos"]
    assert first["taken"] == "" and second["taken"] == ("1990" if target == "dated" else "")
    days = {"dated": ["1996-04"], "refused": [], "other note": ["1998-05", "1996-04"]}[target]
    assert second["suggested"] == days and not second["stamped"]
    app.undo(last_undo(app))
    assert both(app) == before


def test_what_somebody_has_entered_stays_when_a_note_is_moved(pair):
    app = pair
    app.update_photo("foto-0001", taken="1995", note="At the lake with Anna")
    app.dismiss_text("foto-0001", "foto-0001-note-1.tif")
    before = both(app)
    move_note(app)
    first, second = app.photos_state()["photos"]
    assert (first["taken"], first["note"]) == ("1995", "At the lake with Anna")
    assert (second["taken"], second["suggested"], second["note"]) == ("", ["1996-04"], "")
    assert second["notes"][1]["text"] == "At the lake"  # suggested again
    app.update_photo("foto-0002", taken="1996-04-12")
    app.undo(last_undo(app))
    first, second = app.photos_state()["photos"]
    assert "text" not in first["notes"][0] and second["taken"] == "1996-04-12"
    assert both(app)["foto-0001"] == before["foto-0001"]


def test_a_note_is_read_after_it_was_moved(app):
    for seed in (1, 7):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
    scan(app, "note", "foto-0001")
    app._being_read["mark"] = being_read(app, "foto-0001-note-1.tif")
    move_note(app)
    key = last_undo(app)
    app._on_back("mark", Reading(["1996-04"], True, "Anna"))
    assert [one["taken"] for one in app.photos_state()["photos"]] == ["", "1996-04"]
    app.update_photo("foto-0002", "Rome")  # it is found by its new name
    app.undo(key)
    photos = {one["name"]: one for one in app.photos_state()["photos"]}
    assert photos["foto-0001"]["taken"] == "1996-04" and photos["Rome"]["taken"] == ""
    assert photos["foto-0001"]["notes"][0]["text"] == "Anna" and not photos["Rome"]["notes"]


def test_a_moved_note_can_be_changed_like_any_other(pair):
    app = pair
    file = move_note(app)
    key = last_undo(app)
    app.delete_file("foto-0002", file)
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(key)  # it is in the trash
    app.undo(last_undo(app))
    assert file in both(app)["foto-0002"][2]
    app.new_folder("", "Oma")
    app.move(["foto-0002"], "Oma")
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(key)
    app.undo(last_undo(app))
    app.split("foto-0002", file)
    wait(app)
    assert len(app.library.photo("foto-0003").scans) == 1
    move_note(app, "foto-0002", "foto-0001")
    app.merge(["foto-0001", "foto-0002"])
    wait(app)
    app.undo(last_undo(app))
    wait(app)
    assert [len(one["notes"]) for one in app.photos_state()["photos"]] == [1, 0, 0]


def test_a_note_is_not_moved_if_it_is_another_one(pair):
    app = pair
    versions = {one["name"]: one["version"] for one in app.photos_state()["photos"]}
    scan(app, "note", "foto-0002")  # in another window
    before = both(app)
    for file, target, shown, reason in (
        ("foto-0001-note-1.tif", "foto-0002", versions, "changed_meanwhile"),
        ("foto-0001-note-2.tif", "foto-0002", None, "unknown_photo"),
        ("foto-0001-note-1.tif", "foto-0001", None, "unknown_photo"),
        ("foto-0001-note-1.tif", "Oma/foto-0001", None, "unknown_photo"),
    ):
        with pytest.raises(RequestError, match=reason):
            app.move_note("foto-0001", file, target, shown)
    assert both(app) == before


def test_photo_is_renamed_while_its_back_is_read(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    scan(app, "note", "foto-0001")
    app._being_read = dict.fromkeys((1, 2), being_read(app, "foto-0001-note-1.tif"))
    app.update_photo("foto-0001", "Garden")
    app._on_back(1, Reading(["1996-04"], True))
    assert dated(app) == ("1996-04", True, [])
    app.update_photo("Garden", "House")
    app.undo(last_undo(app))
    assert dated(app) == ("", False, [])
    app.delete_file("House", "House-note-1.tif")
    app._on_back(2, Reading(["1998-04"], True))
    assert dated(app) == ("", False, [])


def test_old_trash_is_erased(app):
    add_photos(app, "a", "b")
    app.delete_photos(["a"])
    app.delete_photos(["b"])
    folder = app.library.folder / ".trash"
    old, new = sorted(folder.iterdir())
    long_ago = datetime.now() - timedelta(days=7, hours=1)
    old.rename(folder / long_ago.strftime("%Y%m%d-%H%M%S-%f"))
    (folder / "not from the app").mkdir()
    app._clean_trash()
    assert sorted(path.name for path in folder.iterdir()) == [new.name, "not from the app"]


def test_tells_how_a_scan_has_ended(app):
    ended = []
    app.emit = lambda event: ended.append(event) if event.get("phase") == "returning" else None
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.scanner.glass[:] = app.scanner.glass[0, 0]  # nothing on it
    scan(app, "photo")
    app.scanner.lay(draw_photo(), 2)
    app.scanner.on_line = app.stop
    scan(app, "photo")
    results = [(event["failed"], event["stopped"]) for event in ended if "failed" in event]
    assert list(dict.fromkeys(results)) == [(False, False), (True, False), (False, True)]


def test_chooses_the_photo_for_a_note(app):
    lay_together(app, (draw_photo(), 80, 60, 0), (draw_photo(seed=7), 80, 160, 0))
    scan(app, "photo")
    shown = app.photos_state()
    assert (shown["last"], shown["noted"]) == (["foto-0001", "foto-0002"], "foto-0002")
    buttons = {"3": "note"}
    app.update_scanner_settings(app.profile.settings.model_copy(update={"buttons": buttons}))
    app.choose_for_note("foto-0001")
    app.update_photo("foto-0001", "Garden", None, None, None)
    assert app.photos_state()["noted"] == "Garden"
    app._on_button("3")
    wait(app)
    assert [len(photo["notes"]) for photo in app.photos_state()["photos"]] == [1, 0]
    app.choose_for_note(None)
    assert app.photos_state()["noted"] == "foto-0002"
    app.choose_for_note("Garden")
    app.scanner.lay(draw_photo(seed=9), 2)
    scan(app, "photo")
    shown = app.photos_state()
    assert (shown["last"], shown["noted"]) == (["foto-0003"], "foto-0003")


def test_marks_photos_whose_scans_are_kept(app):
    for left in (30, 110):
        app.scanner.lay(draw_photo(seed=left), 0, left)
        scan(app, "photo")
    masters = [app.library.folder / f"foto-000{n}.tif" for n in (1, 2)]
    before = [(path.stat().st_mtime_ns, path.read_bytes()) for path in masters]
    app.keep_scans(["foto-0001", "foto-0002"], True)
    app.keep_scans(["foto-0002"], False)
    assert [photo["keep_scans"] for photo in photos(app).values()] == [True, False]
    assert [(path.stat().st_mtime_ns, path.read_bytes()) for path in masters] == before
    app.update_photo("foto-0001", None, "Oma")
    app.merge(["foto-0002", "foto-0001"])
    wait(app)
    assert state(app)["keep_scans"]
    app.split("foto-0001", "foto-0001-2.tif")
    wait(app)
    assert [photo["keep_scans"] for photo in photos(app).values()] == [True, True]


def test_confirms_the_direction(app, monkeypatch):
    monkeypatch.setattr(orientation, "detect", lambda image: (0, 0.4))
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    before = state(app)["master"]
    assert before["check_turn"]
    app.confirm("foto-0001", "turn")
    assert not app.is_working
    assert state(app)["master"] == before | {"check_turn": False}
    app.edit("foto-0001", 0, 2.5, before["crop_mm"])
    wait(app)
    assert not state(app)["master"]["check_turn"]


def test_other_programs_notice_changed_entries(app, monkeypatch):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    master = app.library.folder / "foto-0001.tif"
    pixels, plain = master.read_bytes(), app.plain("foto-0001")
    monkeypatch.setattr(images, "read", None)  # nothing is read again

    def is_noticed(change: Callable, *args: object) -> bool:
        long_ago = master.stat().st_mtime_ns - 10**11
        photo = app.library.photo("foto-0001")
        sidecar = app.library.read_sidecar(photo)
        now = app._key_of(photo, sidecar)
        app.previews.touched(master, set_time(master, long_ago))
        app._plains.follow(now, app._key_of(photo, sidecar))
        change(*args)
        assert all(app.previews.get(master, size) for size in (400, 2000))
        assert app.plain("foto-0001") is plain
        assert master.read_bytes() == pixels
        return master.stat().st_mtime_ns > long_ago

    assert is_noticed(app.update_photo, "foto-0001", None, "Oma")
    assert is_noticed(app.update_photo, "foto-0001", None, None, "1965")
    assert not is_noticed(app.update_photo, "foto-0001", None, "Oma", "1965", [])
    assert is_noticed(app.describe, ["foto-0001"], "", "", ["Album"])
    assert not is_noticed(app.confirm, "foto-0001", "turn")


def set_time(path: Path, nanoseconds: int) -> os.stat_result:
    """Returns what was there before."""
    before = path.stat()
    os.utime(path, ns=(nanoseconds, nanoseconds))
    return before


def test_tells_when_the_next_photo_can_be_placed(app):
    ready, phases, is_placed = [], ["idle"], []

    def follow(event: dict) -> None:
        phase = event.get("phase", phases[-1])
        if phase != phases[-1]:
            phases.append(phase)
            if phase == "idle":
                ready.append(event["ready"])
        if phase == "returning" and is_placed:
            is_placed.pop()
            app.scanner.lay(draw_photo(seed=3), 2)
            app.request(Request("photo"))

    app.emit = follow
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    is_placed.append(True)  # another scan is started while the carriage moves back
    app.scanner.lay(draw_photo(seed=2), 2)
    scan(app, "photo")
    until(lambda: len(ready) == 3, lambda: phases)  # it is idle for a moment before the other one
    wait(app)
    app.scanner.on_line = app.stop
    scan(app, "photo")
    assert ready == [True, False, True, False]


def test_colour_matrix_is_kept_with_the_scans(app):
    matrix = [1.2663, -0.2157, -0.0506, -0.1412, 1.2428, -0.1016, -0.0028, -0.3303, 1.3331]
    tinted = draw_photo() * np.float32([1.0, 0.7, 0.5])
    masters = {}
    for name, known in (("pale", None), ("true", matrix)):
        connect(app, replace(LINEAR, matrix=known))
        app.scanner.lay(tinted, 2 if name == "pale" else 182)
        scan(app, "photo")
        photo = app.photos_state()["photos"][-1]
        assert photo["scans"][0].get("matrix") == known
        masters[name] = images.to_float(images.read(app.library.folder / photo["master"]["file"]))
    pale, true = (master.mean(axis=(0, 1)) for master in masters.values())
    assert true[0] - true[2] > pale[0] - pale[2] + 0.03  # more colour
    # The master can be made again without the scanner, the note has its colours already.
    app.scanner.connected, app.profile = False, None
    app.turn("foto-0002", 90)
    wait(app)
    again = images.to_float(images.read(app.library.folder / "foto-0002.tif"))
    assert again.mean(axis=(0, 1)) == pytest.approx(true, abs=1e-3)
    connect(app, replace(LINEAR, matrix=matrix))
    app.scanner.lay(tinted, 2)
    scan(app, "note", "foto-0002")
    assert "matrix" not in photos(app)["foto-0002"]["notes"][0]
    change_photo(app, color="gray")
    app.scanner.lay(tinted, 92)
    scan(app, "photo")
    assert "matrix" not in app.photos_state()["photos"][-1]["scans"][0]
    (app.library.folder / "foto-0002.tif").unlink()  # the JPG is made from the scan then
    picture = next(app.jpgs(["foto-0002"]))[1]
    pixels = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)[..., ::-1] / 255
    centre = pixels[pixels.shape[0] // 3 : -pixels.shape[0] // 3].mean(axis=(0, 1))
    assert centre[0] - centre[2] > 0.1


ORIGINAL = {"brightness": 0, "contrast": 0, "cast": 0}


def test_every_photo_gets_its_own_brightness(app):
    for seed, light in ((1, 1.0), (2, 0.4)):
        app.scanner.lay(draw_photo(seed=seed) * np.float32(light), 1)
        scan(app, "photo")
    own = [app.plain(name).suggested()["brightness"] for name in photos(app)]
    assert own[0] != own[1]
    app.freshen(list(photos(app)), {"brightness": 0, "contrast": 60, "cast": 0, "automatic": 50})
    wait(app)
    looks = [photo["master"]["freshen"] for photo in photos(app).values()]
    assert [look["brightness"] for look in looks] == [round(one / 2) for one in own]
    assert [look["contrast"] for look in looks] == [60, 60]
    assert not any("automatic" in look for look in looks)


def test_takes_back_what_was_entered_for_several_photos(app):
    for name in ("Garden", "House", "Lake"):
        path = app.library.folder / f"{name}.tif"
        images.write(path, np.zeros((9, 9, 3), np.uint8), None, "tiff")
    app.update_photo("Garden", note="Oma", taken="1965", tags=["Family"])
    app.describe(["Garden", "House", "Lake"], "1974", "Rome", ["Italy"])
    assert photos(app)["Garden"]["note"] == "Oma\nRome"
    app.update_photo("House", "Villa")
    app.update_photo("Lake", taken="1975")  # it was right for this one, more or less
    app.undo(last_undo(app))
    texts = {
        name: (photo["note"], photo["taken"], photo["tags"]) for name, photo in photos(app).items()
    }
    assert texts == {
        "Garden": ("Oma", "1965", ["Family"]),
        "Villa": ("", "", []),
        "Lake": ("Rome", "1975", ["Italy"]),
    }


def test_freshening_up_and_back(app):
    tinted = draw_photo() * np.float32([0.7, 0.6, 0.45]) + 0.2
    app.scanner.lay(tinted, 2)
    scan(app, "photo")
    path = app.library.folder / "foto-0001.tif"
    scans = images.read(app.library.folder / "foto-0001-1.tif")
    print_ = images.read(path)
    look = app.plain("foto-0001").suggested() | {"spot": app.spot("foto-0001", 0.5, 0.5, 1)}
    preview = cv2.imdecode(
        np.frombuffer(app.plain("foto-0001").picture(look), np.uint8), cv2.IMREAD_COLOR
    )[..., ::-1]
    app.freshen(["foto-0001"], look)
    wait(app)
    fresh = images.read(path)
    assert np.abs(images.to_float(fresh) - images.to_float(print_)).mean() > 0.05
    assert state(app)["master"]["freshen"] == look
    small = images.resize(fresh, preview.shape[1], preview.shape[0])
    assert np.abs(images.to_float(small) - images.to_float(preview)).mean() < 0.01
    # After a restart the editor still starts from the print, not from the fresh master.
    kept = app.plain("foto-0001").picture(look)
    app._plains.clear()
    shutil.rmtree(app._plains._folder)
    assert app.plain("foto-0001").picture(look) == kept
    # The next scan is recognised and the photo stays fresh.
    app.scanner.lay(tinted, 181)
    scan(app, "auto")
    assert names_and_scans(app) == {"foto-0001": 2}
    assert state(app)["master"]["freshen"] == look
    app.split("foto-0001", "foto-0001-2.tif")
    wait(app)
    assert [photo["master"]["freshen"] for photo in photos(app).values()] == [look, look]
    app.freshen(["foto-0001"], ORIGINAL)
    wait(app)
    assert "freshen" not in state(app)["master"]
    assert np.array_equal(images.read(path), print_)
    assert np.array_equal(images.read(app.library.folder / "foto-0001-1.tif"), scans)


def test_same_look_for_several_photos(app):
    app.scanner.lay(draw_photo(60, 45), 0, 30, 40)
    app.scanner.add(draw_photo(60, 45, seed=2), 0, 120, 40)
    scan(app, "photo")
    change_photo(app, color="gray")
    app.scanner.lay(draw_photo(seed=3), 2)
    scan(app, "photo")
    names = ["foto-0001", "foto-0002", "foto-0003"]
    look = {"brightness": 20, "contrast": 80, "cast": 60, "spot": [70.0, 2.0, 9.5]}

    def calculated(call_names: list[str], look: dict, kept: dict | None) -> set[str]:
        """The photos whose master was made again."""
        before = {name: photo["master"]["version"] for name, photo in photos(app).items()}
        app.freshen(call_names, look)
        wait(app)
        after = photos(app)
        assert all(after[name]["master"].get("freshen") == kept for name in call_names)
        return {name for name in before if after[name]["master"]["version"] != before[name]}

    prints = files(app)
    app.freshen(names, ORIGINAL)
    assert files(app) == prints
    assert calculated(names[:1], look, look) == {"foto-0001"}
    assert calculated(names, look, look) == {"foto-0002", "foto-0003"}
    assert calculated(names, look, look) == set()
    # The colour cast makes no difference for the grey one, but is kept with it.
    more = look | {"cast": 90}
    assert calculated(names, more, more) == {"foto-0001", "foto-0002"}
    app._moving.add("foto-0002")  # is being changed, the others still get the settings
    [failed] = app.freshen(names, ORIGINAL)
    app._moving.discard("foto-0002")
    assert failed["name"] == "foto-0002" and failed["key"] == "photo_busy"
    wait(app)
    assert [name for name in names if "freshen" in photos(app)[name]["master"]] == ["foto-0002"]
    # With everything at 0 the picked colour does not matter.
    assert calculated(names, look | ORIGINAL, None) == {"foto-0002"}
    now = files(app)
    assert all(now[f"{name}.tif"] == prints[f"{name}.tif"] for name in names)


def lay_together(app: Service, *photos: tuple, streaks: dict[float, float] | None = None) -> None:
    """Photos with their middles in mm and their angles, and columns of the glass with streaks."""
    glass = lay_out(*photos, dpi=DPI)
    for x, strength in (streaks or {}).items():
        glass[:, round(x * PX) : round(x * PX) + 3] *= strength
    app.scanner.glass = (np.clip(glass, 0, 1) * 65535).astype(np.uint16)


def pictures(app: Service) -> dict[str, np.ndarray]:
    photos = app.photos_state()["photos"]
    return {p["name"]: images.read(app.library.folder / p["master"]["file"]) for p in photos}


def looks_like(photo: np.ndarray, master: np.ndarray) -> bool:
    edge = round(4.25 * PX)
    picture = photo[edge:-edge, edge:-edge].mean(axis=2)
    small = cv2.resize(images.to_float(master).mean(axis=2), picture.shape[::-1])
    return np.corrcoef(picture.ravel(), small.ravel())[0, 1] > 0.95


def test_known_photo_with_a_new_one_close_below(app):
    known, new = draw_photo(), draw_photo(seed=7)
    lay_together(app, (known, 80, 60, 1))
    scan(app, "auto")
    lay_together(app, (known, 80, 60, 181), (new, 81, 60 + 45 + 3, 2))
    scan(app, "auto")
    photos = app.photos_state()["photos"]
    assert [len(photo["scans"]) for photo in photos] == [2, 1]
    first, other = pictures(app).values()
    assert looks_like(known, first) and looks_like(new, other)


def test_adds_the_photo_that_is_open(app):
    known, larger = draw_photo(), draw_photo(80, 60, seed=7)
    lay_together(app, (known, 80, 60, 1))
    scan(app, "photo")
    lay_together(app, (larger, 80, 60, 0), (known, 80, 130, 181))
    scan(app, "scan", "foto-0001")
    photo = state(app)
    assert photo["master"]["combined_from"] == ["foto-0001-1.tif", "foto-0001-2.tif"]
    assert photo["scans"][1]["angle_on_glass"] == pytest.approx(181, abs=0.4)


def test_streaks_of_a_photo_between_others(app):
    places = [(draw_photo(seed=seed), 80, 40 + 47 * n, 0) for n, seed in enumerate((1, 7, 9))]
    for streaks in ({}, {70: 0.94, 95: 1.04}):
        lay_together(app, *places, streaks=streaks)
        scan(app, "photo")
    go_on(app)  # they still lie there
    photos = list(app.library.photos().values())
    entries = [app.library.read_sidecar(photo)["scans"][0] for photo in photos]
    assert ["streaks" in entry for entry in entries] == [False, True, False] * 2
    assert len(entries[4]["streaks"]) < 20_000
    assert "streaks" not in app.photos_state()["photos"][4]["scans"][0]
    clean, corrected = (list(pictures(app).values())[n].astype(np.float32) for n in (1, 4))
    assert clean.shape == corrected.shape
    assert corrected.mean(axis=(0, 2)) == pytest.approx(clean.mean(axis=(0, 2)), rel=0.01)


def test_photos_are_ticked_off(app):
    def done(folder: str = "") -> dict[str, bool]:
        return {one["name"]: one["done"] for one in app.photos_state(folder)["photos"]}

    for seed in (1, 7):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
    before = {name: photo.master.stat() for name, photo in app.library.photos().items()}
    app.set_done(["foto-0001", "foto-0002"], True)
    assert done() == {"foto-0001": True, "foto-0002": True}
    now = {name: photo.master.stat() for name, photo in app.library.photos().items()}
    assert now == before  # Immich would look at it again
    app.undo(last_undo(app))
    assert not any(done().values())
    app.set_done(["foto-0001"], True)
    app.scanner.lay(draw_photo(), 181)
    scan(app, "scan", "foto-0001")
    app.turn("foto-0001", 90)
    wait(app)
    app.update_photo("foto-0001", "Rome", "Anna")
    app.new_folder("", "Oma")
    app.move(["Rome"], "Oma")
    assert done("Oma") == {"Oma/Rome": True}
    app.undo(last_undo(app))
    app.delete_photos(["Rome"])
    app.undo(last_undo(app))
    assert done() == {"Rome": True, "foto-0002": False}
    app.merge(["Rome", "foto-0002"])
    wait(app)
    assert done() == {"Rome": False}
    app.undo(last_undo(app))
    wait(app)
    assert done() == {"Rome": True, "foto-0002": False}
    app.set_done(["foto-0002"], True)
    app.merge(["Rome", "foto-0002"])
    wait(app)
    assert done() == {"Rome": True}
    app.split("Rome", "Rome-3.tif")
    wait(app)
    assert len(done()) == 2 and not any(done().values())


def test_all_photos_of_a_separated_scan_have_to_be_looked_at(app):
    known, new = draw_photo(), draw_photo(seed=7)
    lay_together(app, (known, 80, 60, 0))
    scan(app, "photo")
    save_together(app, "foto-0001", (known, 80, 60, 1), (new, 82, 60 + 45 + 6, 2))
    app.set_done(["foto-0001"], True)
    app.separate("foto-0001", "foto-0001-2.tif")
    wait(app)
    assert [one["done"] for one in app.photos_state()["photos"]] == [False, False]
    app.undo(last_undo(app))
    wait(app)
    assert [one["done"] for one in app.photos_state()["photos"]] == [True]


def test_tells_when_a_photo_was_scanned_first(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    first = state(app)["scans"][0]["scanned"]
    sidecar = app.library.read_sidecar(app.library.photo("foto-0001"))
    more = {"file": "foto-0001-2.tif", "scanned": "9999-01-01 00:00:00", "position_mm": [1, 1]}
    app.library.write_sidecar("foto-0001", {**sidecar, "scans": [more, *sidecar["scans"]]})
    path = app.library.folder / "Rome.tif"
    images.write(path, np.zeros((60, 30, 3), np.uint8), None, "tiff")
    os.utime(path, (0, datetime(2001, 2, 3, 4, 5, 6).timestamp()))
    times = {photo["name"]: photo["scanned"] for photo in app.photos_state()["photos"]}
    assert times == {"foto-0001": first, "Rome": "2001-02-03 04:05:06"}


def test_outlines_of_the_photos_that_were_found(app):
    lay_together(app, (draw_photo(), 28, 60, 0), (draw_photo(seed=7), 80, 150, 0))
    seen = []
    app.scanner.on_line = lambda: seen.append(app.scanner_state()["outlines"])
    scan(app, "photo")
    assert seen[0] == [] and troubles(app) == ["at_the_edge"]
    asked = app.scanner_state()["outlines"]
    assert [one["sides"] for one in asked] == [("left",), ()]
    seen.clear()
    go_on(app)
    assert all(outlines == asked for outlines in seen)
    assert len(app.photos_state()["photos"]) == 2
    app.scanner.on_line = app.stop
    scan(app, "photo")
    assert app.scanner_state()["outlines"] == []


def test_asks_before_a_photo_at_the_edge_is_scanned(app, monkeypatch):
    whole = draw_photo(80, 60)
    app.scanner.lay(whole, 0)
    scan(app, "photo")
    areas, read = [], app.scanner.scan
    monkeypatch.setattr(
        app.scanner, "scan", lambda area, *a, **k: (areas.append(area), read(area, *a, **k))[1]
    )
    states, emit = [], app.emit
    app.emit = lambda event: (states.append(event), emit(event))
    lay_together(app, (whole, 34, 100, 0))
    scan(app, "scan", "foto-0001")
    assert areas == [app.profile.glass] and len(state(app)["scans"]) == 1
    assert troubles(app) == ["at_the_edge"] and app.scanner_state()["outlines"]
    ends = [event for event in states if event.get("phase") in ("returning", "idle")]
    assert ends[0]["failed"] and ends[0]["asks"] and not any(one.get("ready") for one in ends)

    question = app.scanner_state()["question"]["id"]
    app.scan_anyway(question)
    app.scan_anyway(question)  # from another window
    wait(app)
    assert len(areas) == 2 and areas[1] != app.profile.glass  # without another search
    [first, other] = state(app)["scans"]
    assert not first.get("cut_off") and other["cut_off"]
    assert not troubles(app) and not app.scanner_state()["question"]


@pytest.mark.parametrize("reason", ["scan", "note", "folder", "photo", "scanner", "unplugged"])
def test_a_question_does_not_outlive_what_it_is_about(app, monkeypatch, reason):
    whole = draw_photo(80, 60)
    app.scanner.lay(whole, 0)
    scan(app, "photo")
    app.new_folder("", "Album")
    lay_together(app, (whole, 34, 100, 0))
    scan(app, "scan", "foto-0001")
    question = app.scanner_state()["question"]["id"]
    app.scanner.follow_choice = lambda: None
    if reason == "scan":
        scan(app, "scan", "foto-0001")  # it still lies there
        assert app.scanner_state()["question"]["id"] != question
    elif reason == "note":
        scan(app, "note", "foto-0001")  # is never asked about
    elif reason == "folder":
        app.scan_to("Album")
    elif reason == "photo":
        app.update_photo("foto-0001", "Garden")
        app.show_photos()
    elif reason == "scanner":
        app.update_settings(app.settings.model_copy(update={"scanner": "other"}))
    else:
        monkeypatch.setattr(app.scanner, "is_ready", False)
        app._on_change()
        monkeypatch.setattr(app.scanner, "is_ready", True)
    if reason != "scan":
        assert not app.scanner_state()["question"] and not troubles(app)
    app.scan_anyway(question)
    assert app.scanner_state()["phase"] == "idle"
    assert sum(len(photo["scans"]) for photo in app.photos_state("")["photos"]) == 1


@pytest.mark.parametrize("phase", ["searching", "returning"])
def test_stops_while_the_drive_does_not_answer(app, monkeypatch, phase, carriage_home):
    drive, asked, look = threading.Event(), threading.Event(), app.library.usual.look

    def hang() -> str:
        asked.set()
        assert drive.wait(60)
        return look()

    begun, go_on = threading.Event(), threading.Event()
    app.scanner.lay(draw_photo(), 2)
    if phase == "searching":
        app.scanner.on_line = lambda: (begun.set(), go_on.wait(60))
    app.request(Request("photo"))
    if phase == "searching":
        assert begun.wait(20)
    else:
        until(lambda: app.scanner_state()["phase"] == phase, app.scanner_state)
        app.request(Request("photo"))  # waits for the carriage
    monkeypatch.setattr(app.library.usual, "look", hang)
    looking = threading.Thread(target=app.look_at_library)
    looking.start()
    try:
        assert asked.wait(20)
        soon(app.stop, 5)
        state = app.scanner_state()
        assert state["stopping"] if phase == "searching" else not state["queued"]
        go_on.set()
        carriage_home.set()
        until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state, 20)
        assert not app.scanner_state()["stopping"] and looking.is_alive()
    finally:
        go_on.set()
        drive.set()
        looking.join()
    wait(app)
    assert len(photos(app)) == (phase == "returning")
    app.scanner.on_line = lambda: None
    app.scanner.lay(draw_photo(seed=2), 2)
    scan(app, "photo")  # is not stopped as well
    assert len(photos(app)) == 1 + (phase == "returning")


def test_a_scan_goes_on_after_the_carriage_is_back(app, carriage_home):
    lay_together(app, (draw_photo(80, 60), 34, 100, 0))
    app.request(Request("auto"))
    until(lambda: app.scanner_state()["question"], app.scanner_state)
    until(lambda: app.scanner_state()["phase"] == "returning", app.scanner_state)
    app.scan_anyway(app.scanner_state()["question"]["id"])
    assert app.scanner_state()["queued"] and not troubles(app)
    carriage_home.set()
    until(lambda: app.photos_state()["photos"], app.scanner_state)
    wait(app)
    assert state(app)["check"] == ["cut_off"]


def test_a_photo_that_was_cut_off_is_marked(app):
    whole = draw_photo(80, 60)
    lay_together(app, (whole, 34, 100, 0))
    scan(app, "auto")
    go_on(app)
    assert state(app)["check"] == ["cut_off"]
    width = state(app)["master"]["size_mm"][0]
    lay_together(app, (whole, 100, 100, 0))
    scan(app, "auto")
    [photo] = photos(app).values()
    assert photo["check"] == []
    assert [entry["file"] for entry in photo["scans"]] == ["foto-0001-2.tif"]
    # 6 mm lay outside, 4 of them were the border.
    assert photo["master"]["size_mm"][0] == pytest.approx(width + 2, abs=0.3)
    [replaced] = [event for event in app.events if event["key"] == "cut_off_replaced"]
    app.undo(replaced["undo"])  # somebody wants to have both
    wait(app)
    assert names_and_scans(app) == {"foto-0001": 2}


def test_a_photo_that_was_cut_off_may_stay(app):
    lay_together(app, (draw_photo(80, 60), 34, 100, 0))
    scan(app, "photo")
    go_on(app)
    before = images.read(app.library.folder / "foto-0001.tif")
    app.confirm("foto-0001", "cut_off")
    assert state(app)["check"] == []
    app.turn("foto-0001", 180)
    wait(app)
    assert state(app)["check"] == []
    assert np.array_equal(images.read(app.library.folder / "foto-0001.tif"), np.rot90(before, 2))


def test_an_unclear_crop_is_marked(app, monkeypatch):
    find = processing.find_geometry

    def unsure(*args: object) -> processing.Geometry:
        return replace(find(*args), is_unsure=True)

    monkeypatch.setattr(processing, "find_geometry", unsure)
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    assert state(app)["check"] == ["crop"] and state(app)["raws"] == "check_crop"
    app.confirm("foto-0001", "crop")
    app.turn("foto-0001", 90)
    wait(app)
    assert state(app)["check"] == [] and state(app)["raws"] == "ready"
    left, top, width, height = crop = state(app)["master"]["crop_mm"]
    monkeypatch.setattr(processing, "find_geometry", lambda *args: replace(unsure(*args), angle=1))
    app._ask_rebuild("foto-0001")  # something else would be found now
    wait(app)
    assert state(app)["check"] == [] and state(app)["master"]["crop_mm"] == crop
    app.detect_crops(["foto-0001"])
    wait(app)
    assert state(app)["check"] == ["crop"]
    app.edit("foto-0001", 0, 1, [left, top, width - 5, height])
    wait(app)
    assert state(app)["check"] == []


def test_a_new_scan_is_shown_upright_at_once(app, monkeypatch):
    monkeypatch.setattr(orientation, "detect", lambda image: (270, 1.0))
    seen = []
    make = app._make_master

    def look(*args: object) -> Callable:
        seen.append(state(app)["scans"][0])
        return make(*args)

    shown, save = [], app._save_scan

    def look_before(scan: object) -> Callable:
        shown.append(state(app)["scans"][0])
        return save(scan)

    monkeypatch.setattr(app, "_save_scan", look_before)
    monkeypatch.setattr(app, "_make_master", look)
    app.scanner.lay(draw_photo(60, 45), 90)
    scan(app, "photo")
    assert shown[0]["upright"] == 270  # the browser turns it until it has a file
    width, height = shown[0]["size_mm"]
    assert width == pytest.approx(51, abs=2) and height == pytest.approx(66, abs=2)
    assert seen[0]["turn"] == 270 and "upright" not in seen[0]
    assert seen[0]["size_mm"] == [height, width]
    assert seen[0]["version"] == state(app)["scans"][0]["version"]  # its file is the same


def test_a_scan_leaves_only_one_processor_for_masters(app, monkeypatch):
    monkeypatch.setattr(service, "CORES", 4)
    monkeypatch.setattr(service, "free_memory", lambda: 10**10)
    used, make = [], app._make_master

    def look(*args: object) -> Callable:
        used.append(processing._cores.count())
        for phase in ("scanning", "idle"):
            with monkeypatch.context() as patch:
                patch.setattr(app, "_status", {"phase": phase})
                used.append(processing._cores.count())
        return make(*args)

    monkeypatch.setattr(app, "_make_master", look)
    app.scanner.lay(draw_photo(), 1)
    scan(app, "photo")
    assert used == [4, 1, 4] and app._free_cores() == 4
    with app._masters.room(0):
        assert app._free_cores() == 4
        with app._masters.room(0):
            assert app._free_cores() == 2
    monkeypatch.setattr(service, "free_memory", lambda: 700_000_000)
    assert app._free_cores() == 2
    found, plain = [], app._make_plain

    def nobody_waits(*args: object) -> object:
        found.append(hasattr(processing._cores, "count"))
        return plain(*args)

    monkeypatch.setattr(app, "_make_plain", nobody_waits)
    shutil.rmtree(app._plains._folder)
    app._add_plain("foto-0001")
    assert found == [False]


def test_tells_if_photos_are_too_close(app):
    close = (draw_photo(), 80, 80, 0), (draw_photo(seed=7), 80, 80, 90)
    lay_together(app, *close)
    scan(app, "photo")
    assert troubles(app) == ["too_close"] and not photos(app)
    go_on(app)
    assert len(photos(app)) == 1 and not troubles(app)
    close = (draw_photo(seed=2), 80, 80, 0), (draw_photo(seed=3), 80, 80, 90)
    lay_together(app, *close, (draw_photo(80, 60), 34, 200, 0))
    scan(app, "photo")
    assert troubles(app) == ["too_close", "at_the_edge"]
    assert app.scanner_state()["question"]["keys"] == troubles(app)


def save_together(app: Service, name: str, *photos: tuple, turn: int = 90) -> np.ndarray:
    """A scan with several photos in it, as versions before have saved it. Returns the glass."""
    lay_together(app, *photos)
    left, top, right, bottom = 40, 30, 125, 150  # mm
    region = app.scanner.glass[
        round(top * PX) : round(bottom * PX), round(left * PX) : round(right * PX)
    ]
    scan = np.repeat(region, 2, axis=1)  # 600 x 300 dpi
    photo = app.library.photo(name)
    path = app.library.folder / f"{name}-{max(photo.scans, default=0) + 1}.tif"
    images.write(path, np.rot90(scan, -turn // 90), (600, 300)[:: -1 if turn % 180 else 1], "tiff")
    entry = {
        "file": path.name,
        "scanned": "2026-12-31T01:00:00+01:00",
        "scanner": app.profile.id,
        "dpi": [600, 300],
        "color": "color",
        "depth": 16,
        "position_mm": [left, top],
        "matrix": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "used": True,
        "turn": turn,
    }
    sidecar = app.library.read_sidecar(photo)
    sidecar.setdefault("scans", []).append(entry)
    app.library.write_sidecar(name, sidecar)
    app._ask_rebuild(name)
    wait(app)
    return scan


def test_separates_a_saved_scan(app):
    known, new = draw_photo(), draw_photo(seed=7)
    lay_together(app, (known, 80, 60, 0))
    scan(app, "photo")
    whole = save_together(app, "foto-0001", (known, 80, 60, 1), (new, 82, 60 + 45 + 6, 2))
    before, shown = files(app), state(app)
    app.separate("foto-0001", "foto-0001-2.tif")
    wait(app)
    first, other = app.photos_state()["photos"]
    assert [one["number"] for one in first["scans"]] == [1, 2] and len(other["scans"]) == 1
    assert first["master"]["combined_from"] == ["foto-0001-1.tif", "foto-0001-2.tif"]
    masters = pictures(app)
    assert looks_like(known, masters["foto-0001"]) and looks_like(new, masters["foto-0002"])
    for photo, number in ((first, 1), (other, 0)):  # nothing was changed in the pixels
        entry = photo["scans"][number]
        assert entry["scanned"].startswith("2026-12-31T01") and entry["matrix"]
        part = images.read(app.library.folder / entry["file"])
        part = np.rot90(part, entry.get("turn", 0) // 90)
        x, y = entry["position_mm"][0] - 40, entry["position_mm"][1] - 30
        x, y = round(x / 25.4 * 600), round(y * PX)
        assert np.array_equal(part, whole[y : y + part.shape[0], x : x + part.shape[1]])
    app.undo(last_undo(app))
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(last_undo(app))  # in another window
    wait(app)
    assert files(app) == before
    assert state(app) == shown and len(app.photos_state()["photos"]) == 1


def test_separates_the_only_scan(app):
    larger, smaller = draw_photo(70, 50), draw_photo(seed=7)
    save_together(app, "foto-0001", (larger, 80, 60, 0), (smaller, 80, 60 + 48 + 2, 1), turn=0)
    app.update_photo("foto-0001", None, "Oma", None, None)
    app.separate("foto-0001", "foto-0001-1.tif")
    wait(app)
    masters = pictures(app)
    assert looks_like(larger, masters["foto-0001"]) and looks_like(smaller, masters["foto-0002"])
    assert [photo["note"] for photo in app.photos_state()["photos"]] == ["Oma", ""]
    app.update_photo("foto-0002", None, None, "1965", None)
    app._ask_rebuild("foto-0001")  # undo does not wait for the master
    app.undo(last_undo(app))
    wait(app)
    first, other = app.photos_state()["photos"]  # the new one has a date, so it stays
    assert first["scans"][0]["position_mm"] == [40, 30] and first["note"] == "Oma"
    assert len(first["scans"]) == 1
    assert other["taken"] == "1965" and len(other["scans"]) == 1


@pytest.mark.parametrize("is_edited", [False, True])
def test_a_part_is_not_compared_with_the_whole_scan_again(app, monkeypatch, is_edited):
    """It lies the same way. Only a crop of somebody has to be found in it."""
    upper, lower = draw_photo(70, 50), draw_photo(seed=7)
    save_together(app, "foto-0001", (upper, 80, 60, 0), (lower, 80, 60 + 48 + 2, 1), turn=0)
    app._ask_rebuild("foto-0001")
    wait(app)
    app.turn("foto-0001", 90)  # the app would not find out that it has to be turned
    wait(app)
    if is_edited:
        left, top, width, height = state(app)["master"]["crop_mm"]
        app.edit("foto-0001", 90, 0.0, [left + 1, top + 1, width - 2, 40])
        wait(app)
    compared, hand_on = [], app._hand_on
    monkeypatch.setattr(app, "_hand_on", lambda *args: (compared.append(args), hand_on(*args)))

    def separate() -> dict[str, bytes]:
        [entry] = photos(app)["foto-0001"]["scans"]
        app.separate("foto-0001", entry["file"])
        wait(app)
        assert photos(app)["foto-0001"]["master"]["turn"] == 90
        return {name: data for name, data in files(app).items() if name.endswith(".tif")}

    found = separate()
    assert len([master for master, _ in compared if "crop_mm" in master]) == is_edited
    app.undo(last_undo(app))
    wait(app)
    # The same as if it was compared.
    replace_by_parts = app._replace_by_parts

    def forget(name: str, path: Path, read: tuple, parts: list, options: dict) -> str:
        with monkeypatch.context() as patch:
            put = app._put_sidecar

            def put_without(change: object, photo: object, sidecar: dict, **more: object) -> None:
                sidecar.get("master", {}).get("first", {}).pop("parts", None)
                put(change, photo, sidecar, **more)

            patch.setattr(app, "_put_sidecar", put_without)
            return replace_by_parts(name, path, read, parts, options)

    monkeypatch.setattr(app, "_replace_by_parts", forget)
    compared.clear()
    assert separate() == found
    assert len([master for master, _ in compared if "crop_mm" in master]) == 1


def test_the_upper_photo_keeps_the_name(app):
    upper, larger = draw_photo(seed=7), draw_photo(70, 50)
    save_together(app, "foto-0001", (upper, 80, 58, 0), (larger, 80, 58 + 48 + 2, 0), turn=0)
    app.separate("foto-0001", "foto-0001-1.tif")
    wait(app)
    masters = pictures(app)
    assert looks_like(upper, masters["foto-0001"]) and looks_like(larger, masters["foto-0002"])


@pytest.mark.parametrize(
    ("turn", "expected"), [(0, "abc"), (90, "cab"), (180, "cba"), (270, "bac")]
)
def test_order_of_separated_photos(turn, expected):
    """As the scan is shown. On the glass a and b lie beside each other, and c below them."""
    places = {"c": (0, 60), "b": (70, 0), "a": (0, 3)}  # mm, each is 60 x 50 mm large
    image = np.zeros((50, 60, 3), np.uint8)
    cuts = [
        (image, {"position_mm": list(place), "dpi": [25.4, 25.4], "scanned": name})
        for name, place in places.items()
    ]
    assert "".join(entry["scanned"] for _, entry in service._as_read(cuts, turn)) == expected


def test_does_not_separate_a_single_photo(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    before = files(app)
    app.separate("foto-0001", "foto-0001-1.tif")
    wait(app)
    assert app.events[-1]["key"] == "only_one_photo"
    assert files(app) == before


def test_separates_a_scan_along_a_line_that_was_drawn(app):
    """Two crooked prints without any gap between them look like a single one."""
    larger, smaller = draw_photo(60, 45), draw_photo(60, 40, seed=7)
    a, along = math.radians(4), 42.5  # mm between their middles
    x, y = 80 - along * math.sin(a), 60 + along * math.cos(a)
    save_together(app, "foto-0001", (larger, 80, 60, 4), (smaller, x, y, 4))
    app.update_photo("foto-0001", None, "Oma")
    before, shown = files(app), state(app)
    app.separate("foto-0001", "foto-0001-1.tif")
    wait(app)
    found = app.events[-1]
    assert (found["key"], found["params"]["file"]) == ("only_one_photo", "foto-0001-1.tif")

    def distance(x: float, y: float) -> float:
        """From the edge between the prints in mm."""
        return (y - 60) * math.cos(a) - (x - 80) * math.sin(a) - 22.5

    turn = state(app)["scans"][0].get("turn", 0)  # of the file, which shows 85 x 120 mm
    for x, y in service._turned_line(found["params"]["line"], turn):
        assert abs(distance(40 + x * 85, 30 + y * 120)) < 2  # it is close to that already
    ends = [(x, 60 + (22.5 + (x - 80) * math.sin(a)) / math.cos(a)) for x in (45, 120)]
    line = [share for x, y in ends for share in ((x - 40) / 85, (y - 30) / 120)]
    line = [share for end in service._turned_line(line, -turn) for share in end]
    version = found["params"]["version"]
    with pytest.raises(RequestError, match="changed_meanwhile"):
        app.separate("foto-0001", "foto-0001-1.tif", line, str(int(version) + 10**9))
    app.separate("foto-0001", "foto-0001-1.tif", line, version)
    wait(app)
    first, other = app.photos_state()["photos"]
    masters = pictures(app)
    assert looks_like(larger, masters["foto-0001"]) and looks_like(smaller, masters["foto-0002"])
    assert [photo["note"] for photo in (first, other)] == ["Oma", ""]
    for photo in (first, other):  # nothing of the other print is left in the corners
        (entry,) = photo["scans"]
        part = images.read(app.library.folder / entry["file"])
        part = images.to_float(np.rot90(part, entry.get("turn", 0) // 90))
        left, top = entry["position_mm"]
        rows, columns = np.mgrid[: part.shape[0] : 20, : part.shape[1] : 20]
        sides = distance(left + columns / 600 * 25.4, top + rows / 300 * 25.4)
        beyond = sides * (1 if photo is first else -1) > 1
        assert beyond.any() and np.abs(part[rows, columns][beyond] - LID).max() < 0.03
    app.undo(last_undo(app))
    wait(app)
    assert files(app) == before and state(app) == shown


def test_separates_a_scan_that_was_copied_into_the_folder(app):
    glass = lay_out((draw_photo(), 80, 60, 1), (draw_photo(seed=7), 82, 111, 2), dpi=DPI)
    path = app.library.folder / "found-1.tif"
    images.write(path, (glass[400:1700, 500:1500] * 65535).astype(np.uint16), (DPI, DPI), "tiff")
    images.write(path.with_name("found.tif"), np.zeros((9, 9, 3), np.uint8), None, "tiff")
    app.separate("found", path.name)
    wait(app)
    assert [len(photo["scans"]) for photo in app.photos_state()["photos"]] == [1, 1]


def test_a_photo_that_needs_more_memory_than_there_is(app, monkeypatch):
    app.scanner.lay(draw_photo(), 2)
    with monkeypatch.context() as patch:
        patch.setattr(service, "all_memory", lambda: 100_000_000)
        scan(app, "photo")
    assert troubles(app) == ["too_large"]
    assert state(app)["master"] is None and not state(app)["busy"]
    assert app._unfinished == {"foto-0001"}  # it is tried again after the next start
    app._ask_rebuild("foto-0001")
    wait(app)
    assert state(app)["master"] and not app._unfinished


@pytest.mark.parametrize(
    ("size", "dpi", "bits", "measured"),
    [  # of two scans in mm with their margins, and the memory that their master needed in MB
        ((70, 55), 600, 8, 200),
        ((159, 111), 600, 8, 680),
        ((159, 111), 600, 16, 765),
        ((159, 111), 1200, 16, 1064),
        ((292, 212), 600, 8, 1671),
    ],
)
def test_plans_enough_memory_for_a_master(monkeypatch, size, dpi, bits, measured):
    shape = (*(round(side / MM_PER_INCH * dpi) for side in size), 3, bits // 8)
    monkeypatch.setattr(images, "read_shape", lambda path: shape)
    monkeypatch.setattr(images, "read_dpi", lambda path: (dpi, dpi))
    planned = Service._memory_for([Path("1.tif"), Path("2.tif")]) / 1e6
    assert measured < planned < measured + 250
