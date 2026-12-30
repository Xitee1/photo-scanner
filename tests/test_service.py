"""The whole way from the glass to the files, with a drawn glass instead of a scanner."""

import time

import cv2
import numpy as np
import pytest

from photo_scanner import images, orientation, service, settings
from photo_scanner.images import MM_PER_INCH
from photo_scanner.scanner import BED_HEIGHT, BED_WIDTH, ScanStopped
from photo_scanner.service import Request, Service
from tests.conftest import DPI, draw_photo, place

PX = DPI / MM_PER_INCH


class DrawnScanner:
    connected = True
    has_driver = True

    def __init__(self) -> None:
        size = round(BED_HEIGHT * PX), round(BED_WIDTH * PX), 3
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

    def stop(self) -> None:
        self.stopped = True

    def scan(self, area, dpi_x, dpi_y, *, gray=False, on_progress):
        self.stopped = False
        rows = slice(round(area.top * PX), round(area.bottom * PX))
        columns = slice(round(area.left * PX), round(area.right * PX))
        size = round(area.width * dpi_x / MM_PER_INCH), round(area.height * dpi_y / MM_PER_INCH)
        part = cv2.resize(self.glass[rows, columns], size, interpolation=cv2.INTER_AREA)
        samples = (images.decode(part) * 65535).astype(np.uint16)
        for lines in np.linspace(0, len(samples), 6, dtype=int)[1:]:
            on_progress(samples[:lines], len(samples))
            self.on_line()
            if self.stopped:
                raise ScanStopped("stopped")
        return samples


@pytest.fixture
def app(tmp_path, monkeypatch) -> Service:
    monkeypatch.setattr(settings, "PHOTOS_DIR", tmp_path)
    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(service, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(service, "LIGHT_FILE", tmp_path / "config" / "light.npz")
    monkeypatch.setattr(service, "RETURN_SECONDS", 0)
    monkeypatch.setattr(orientation, "detect", lambda image: (0, 1.0))
    app = Service(lambda event: app.events.append(event) if event["type"] == "message" else None)
    app.events = []
    app.scanner = DrawnScanner()
    options = app.settings.photo.model_copy(update={"dpi_x": 600, "dpi_y": 300})
    app.update_settings(app.settings.model_copy(update={"photo": options}))
    return app


def wait(app: Service) -> None:
    while app.scanner_state()["phase"] != "idle":
        time.sleep(0.01)
    app._jobs.submit(lambda: None).result()


def scan(app: Service, *args: str) -> None:
    app.request(Request(*args))
    wait(app)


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


def test_recognises_two_photos_side_by_side(app):
    photos = [draw_photo(60, 45, seed=seed) for seed in (1, 2)]
    for angle in (0, 180):
        app.scanner.lay(photos[0], angle, 30, 40)
        app.scanner.add(photos[1], angle, 120, 40)
        scan(app, "auto")
    assert names_and_scans(app) == {"foto-0001": 2, "foto-0002": 2}


def test_split_and_merge(app):
    app.scanner.lay(draw_photo(), 1)
    scan(app, "photo")
    app.update_photo("foto-0001", None, "Oma")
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
    app.update_photo("foto-0002", None, "Opa")
    app.merge(["foto-0002", "foto-0001"])
    wait(app)
    photo = state(app)
    assert names_and_scans(app) == {"foto-0001": 2}
    assert photo["note"] == "Oma\nOpa"
    assert [note["file"] for note in photo["notes"]] == ["foto-0001-note-1.tif"]
    assert len(photo["master"]["combined_from"]) == 2
    files = sorted(path.name for path in app.library.folder.iterdir())
    assert not [name for name in files if name.startswith("foto-0002")]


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


def test_live_picture_grows(app):
    app.scanner.lay(draw_photo(), 2)
    seen = []

    def look() -> None:
        picture = cv2.imdecode(np.frombuffer(app.live.jpeg(), np.uint8), cv2.IMREAD_COLOR)
        seen.append((app.scanner_state()["position"], len(picture), picture.min()))

    app.scanner.on_line = look
    scan(app, "photo")
    search, photo = seen[:5], seen[5:]
    assert [height for _, height, _ in search] == sorted({height for _, height, _ in search})
    assert search[-1][0] == pytest.approx(BED_HEIGHT)
    assert 40 < photo[0][0] < photo[-1][0] < 140
    assert photo[-1][2] < 60  # the photo has its full strength again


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
        assert found == pytest.approx(area, abs=2)
    else:
        assert found is None
    assert app.setup.picture.startswith(b"\x89PNG")
    app.finish_setup(found)
    assert settings.load().streaks == found
    assert app.scanner_state()["light"]
    assert app.scanner_state()["setup"] is None
