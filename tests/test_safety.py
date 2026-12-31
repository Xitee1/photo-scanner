"""Nothing that was scanned may get lost, whatever fails and whoever else changes files."""

import signal
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from photo_scanner import images, settings
from photo_scanner.service import Request, RequestError, Service
from tests import test_service as drawn
from tests.test_service import (
    LINEAR,
    connect,
    draw_photo,
    files,
    last_undo,
    lay_together,
    photos,
    save_together,
    scan,
    state,
    wait,
)

app = drawn.app  # the fixture
FULL = OSError(28, "No space left on device")


@pytest.fixture(autouse=True)
def in_time() -> Iterator[None]:
    """A job that never ends must not stop all the other tests."""

    def stop(*args: object) -> None:
        raise TimeoutError("the test takes too long")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(60)
    yield
    signal.alarm(0)


def picture(app: Service, name: str, value: int = 0) -> Path:
    """A picture from somewhere else."""
    path = app.library.folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    file_format = "png" if path.suffix == ".png" else "tiff"
    images.write(path, np.full((9, 9, 3), value, np.uint8), None, file_format)
    return path


def restart(app: Service) -> Service:
    """The app is started again on the same folders."""
    app.scanner.close = lambda: None
    app.close()
    for jobs in (app._saving, app._notes, app._recognising):
        jobs.shutdown(wait=True)
    again = Service(
        lambda event: again.events.append(event) if event["type"] == "message" else None
    )
    again.events = []
    connect(again, LINEAR)
    again._masters.start()
    again._resume()
    wait(again)
    return again


def told(app: Service) -> list[str]:
    return [event["key"] for event in app.events]


def until(is_true: Callable[[], object], seconds: float = 20) -> None:
    end = time.monotonic() + seconds
    while not is_true():
        assert time.monotonic() < end, "it did not happen in time"
        time.sleep(0.01)


def raws(app: Service, folder: str = "") -> list[bytes]:
    """The contents of all scans in a folder, whatever they are called and however they lie."""
    paths = (app.library.folder / folder).iterdir()
    return [
        np.sort(images.read(path), axis=None).tobytes()
        for path in sorted(paths)
        if path.is_file() and "-" in path.stem.removeprefix("foto-") and path.suffix == ".tif"
    ]


def pixels(image: np.ndarray) -> bytes:
    return np.sort(np.asarray(image), axis=None).tobytes()


@pytest.fixture
def taken(app, monkeypatch) -> list[bytes]:
    """The pixels of every scan as the scanner has sent them."""
    found, take = [], Service._take

    def remember(self, request, image, *others):
        found.append(pixels(image))
        take(self, request, image, *others)

    monkeypatch.setattr(Service, "_take", remember)
    return found


def fail(monkeypatch, *names: str) -> list[str]:
    """Pictures are not written as long as there is something in the list that is returned."""
    failing, write = list(names) or ["all"], images.write

    def write_or_fail(path, *others):
        if failing:
            raise FULL
        write(path, *others)

    monkeypatch.setattr(images, "write", write_or_fail)
    return failing


# --- 2. Undo ------------------------------------------------------------------------------


def separated(app: Service) -> tuple[Path, bytes]:
    known, new = draw_photo(), draw_photo(seed=7)
    lay_together(app, (known, 80, 60, 0))
    scan(app, "photo")
    save_together(app, "foto-0001", (known, 80, 60, 1), (new, 82, 111, 2))
    path = app.library.folder / "foto-0001-2.tif"
    original = path.read_bytes()
    app.separate("foto-0001", path.name)
    wait(app)
    assert "separated" in told(app)
    return path, original


def test_undo_from_two_windows(app):
    path, original = separated(app)
    key, results = last_undo(app), []

    def undo() -> None:
        try:
            app.undo(key)
            results.append("restored")
        except RequestError as error:
            results.append(error.key)

    windows = [threading.Thread(target=undo) for _ in range(2)]
    with app._lock:
        for window in windows:
            window.start()
    for window in windows:
        window.join()
    wait(app)
    assert sorted(results) == ["cannot_undo", "restored"]
    assert path.read_bytes() == original


def test_undo_leaves_the_files_of_others(app):
    path, original = separated(app)
    picture(app, path.name, 99)
    others = path.read_bytes()
    app.undo(last_undo(app))
    wait(app)
    assert {original, others} <= set(files(app).values())


# --- 3. Renaming --------------------------------------------------------------------------


@pytest.mark.parametrize("title", ["Garden-1", "Garden-note-1", "Garden", "garden", "Garden-7"])
def test_new_name_must_be_free(app, title):
    for name in ("Garden.tif", "Garden-1.tif", "Garden-note-1.tif", "House.tif"):
        picture(app, name, len(name))
    before = files(app)
    with pytest.raises(RequestError, match="name_exists"):
        app.update_photo("House", title)
    assert files(app) == before


def test_renaming_fails(app, monkeypatch):
    for name in ("House.tif", "House-1.tif", "House-2.tif"):
        picture(app, name, len(name))
    app.update_photo("House", note="Oma")
    before, rename = files(app), Path.rename

    def fail_at_the_second(path: Path, new: Path) -> Path:
        if path.name == "House-2.tif":
            raise FULL
        return rename(path, new)

    monkeypatch.setattr(Path, "rename", fail_at_the_second)
    with pytest.raises(OSError):
        app.update_photo("House", "Garden")
    assert files(app) == before


# --- 8. Notes -----------------------------------------------------------------------------


def test_note_comes_back_while_a_new_one_is_saved(app, monkeypatch):
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    scan(app, "note", "foto-0001")
    old = files(app)["foto-0001-note-1.tif"]
    app.delete_file("foto-0001", "foto-0001-note-1.tif")
    gate, write = threading.Event(), images.write
    monkeypatch.setattr(images, "write", lambda *args: gate.wait(20) and write(*args))
    app.scanner.lay(draw_photo(), 3)
    app.request(Request("note", "foto-0001"))
    until(lambda: app._unsaved)
    until(lambda: app.scanner_state()["phase"] == "idle")
    app.undo(last_undo(app))
    gate.set()
    wait(app)
    notes = [name for name in files(app) if "-note-" in name]
    assert len(notes) == 2 and old in files(app).values()


# --- 11. Separating -----------------------------------------------------------------------


@pytest.mark.parametrize("failing_at", [1, 2])
def test_separating_fails(app, monkeypatch, failing_at):
    known, new = draw_photo(), draw_photo(seed=7)
    lay_together(app, (known, 80, 60, 0))
    scan(app, "photo")
    save_together(app, "foto-0001", (known, 80, 60, 1), (new, 82, 111, 2))
    before, shown, count = files(app), state(app), []
    write = settings.write_text

    def write_or_fail(path: Path, text: str) -> None:
        if ".xmp" in path.name:
            count.append(path)
            if len(count) == failing_at:
                raise FULL
        write(path, text)

    monkeypatch.setattr("photo_scanner.sidecar.write_text", write_or_fail)
    app.separate("foto-0001", "foto-0001-2.tif")
    wait(app)
    assert files(app) == before and state(app) == shown and app.library.trash.keys() == []


# --- 12. Paths ----------------------------------------------------------------------------


def test_links_lead_nowhere(app, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    images.write(outside / "secret.tif", np.zeros((9, 9, 3), np.uint8), None, "tiff")
    folder = app.library.folder
    (folder / "secret.tif").symlink_to(outside / "secret.tif")
    assert app.library.photos() == {}
    picture(app, "a.tif")
    (folder / ".trash").symlink_to(outside)
    with pytest.raises(RequestError):
        app.delete_photos(["a"])
    assert (folder / "a.tif").exists() and len(list(outside.iterdir())) == 1


@pytest.mark.parametrize(
    "file", ["/etc/hostname", "../outside.tif", "a.txt", "link.tif", ".hidden.tif", "Oma/../a.tif"]
)
def test_shows_only_files_of_photos(app, tmp_path, file):
    app.new_folder("", "Oma")
    for name in ("../outside.tif", "a.tif", ".hidden.tif"):
        picture(app, name)
    (app.library.folder / "a.txt").write_text("private")
    (app.library.folder / "link.tif").symlink_to(tmp_path / "outside.tif")
    assert app.library.file("a.tif") and not app.library.file(file)


def test_dates_of_others_are_checked(app):
    picture(app, "a.tif")
    days = ["1996-04", '"><img src=x onerror=alert(1)>']
    app.library.write_sidecar("a", {"note_scans": [{"file": "a-note-1.tif", "dates": days}]})
    assert state(app)["suggested"] == ["1996-04"]


# --- 16. Merging --------------------------------------------------------------------------


def two_photos(app: Service) -> None:
    for number, seed in enumerate((1, 7), 1):
        app.scanner.lay(draw_photo(seed=seed), 0)
        scan(app, "photo")
        app.update_photo(f"foto-000{number}", note=f"note {number}")


def test_merging_prefers_a_date_that_was_typed(app):
    two_photos(app)
    first = app.library.photo("foto-0001")
    sidecar = app.library.read_sidecar(first) | {"taken": "1996-04", "stamped": "1996-04"}
    app.library.write_sidecar("foto-0001", sidecar)
    app.update_photo("foto-0002", taken="1965")
    path = app.library.folder / "foto-0002.tif.xmp"
    foreign = '<rdf:Description xmlns:other="https://example.org/" other:rating="5"/>'
    path.write_text(path.read_text().replace("</rdf:RDF>", f"{foreign}</rdf:RDF>"))
    app.merge(["foto-0001", "foto-0002"])
    wait(app)
    assert state(app)["taken"] == "1965" and len(photos(app)) == 1
    kept = [path.read_text() for path in (app.library.folder / ".trash").rglob("*.xmp")]
    assert any('rating="5"' in text for text in kept)


def test_merging_fails(app, monkeypatch):
    two_photos(app)
    before, rename = files(app), Path.rename

    def fail_at_the_scan(path: Path, new: Path) -> Path:
        if path.name == "foto-0002-1.tif":
            raise FULL
        return rename(path, new)

    monkeypatch.setattr(Path, "rename", fail_at_the_scan)
    with pytest.raises(OSError):
        app.merge(["foto-0001", "foto-0002"])
    assert files(app) == before
