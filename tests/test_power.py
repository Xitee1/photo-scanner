"""The power goes off, or the network drive, before every single step of every change."""

from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from photo_scanner import images, settings
from photo_scanner.service import Request, RequestError, Service
from tests import test_service as drawn
from tests.test_service import LINEAR, connect

app = drawn.app  # the fixture
STEPS = ("rename", "replace", "unlink", "rmdir", "mkdir", "write_text", "open")


class Cut(BaseException):
    """The power is gone, nothing more can be done."""


def put(app: Service, name: str, first: int, scans: int = 2) -> None:
    """A finished photo with a note. Every file has another picture."""
    folder = app.library.folder
    for number, end in enumerate(["", "-note-1", *(f"-{n + 1}" for n in range(scans))]):
        picture = np.full((9, 10, 3), first + number, np.uint8)
        images.write(folder / f"{name}{end}.tif", picture, (300, 300), "tiff")
    files = [f"{name}-{n + 1}.tif" for n in range(scans)]
    entries = [
        {"file": file, "scanned": f"2026 {name}", "position_mm": [n, 0], "dpi": [300, 300]}
        for n, file in enumerate(files)
    ]
    sidecar = {
        "note": name,
        "master": {"combined_from": files, "turn": 0},
        "scans": entries,
        "note_scans": [{"file": f"{name}-note-1.tif", "scanned": f"2026 {name}"}],
    }
    app.library.write_sidecar(name, sidecar)


def take(app: Service, request: Request, value: int) -> None:
    """A new scan from the scanner."""
    picture = np.full((9, 10, 3), value, np.uint8)
    entry = {"scanned": "2027", "position_mm": [5, 5], "dpi": [300, 300], "depth": 8}
    options = app._options(request.kind)
    app._take(replace(request, folder=""), picture, entry, options, [])
    for jobs in (app._recognising, app._saving):
        jobs.submit(lambda: None).result()


def undone(
    change: Callable[[Service], None], then: Callable[[Service], None] | None = None
) -> Callable[[Service], None]:
    """Only bringing it back is tested, or something else that comes after the change."""

    def prepare(app: Service) -> Callable[[], None]:
        change(app)
        key = next(event["undo"] for event in reversed(app.events) if event["undo"])
        return lambda: then(app) if then else app.undo(key)

    return prepare


def move(app: Service) -> None:
    (app.library.folder / "Oma").mkdir(exist_ok=True)
    app.move(["a", "b"], "Oma")


def only(change: Callable[[Service], None]) -> Callable[[Service], Callable[[], None]]:
    return lambda app: lambda: change(app)


CHANGES = {
    "rename": only(lambda app: app.update_photo("a", "c")),
    "delete photos": only(lambda app: app.delete_photos(["a", "b"])),
    "delete a scan": only(lambda app: app.delete_file("a", "a-1.tif")),
    "delete a note": only(lambda app: app.delete_file("a", "a-note-1.tif")),
    "split": only(lambda app: app.split("a", "a-2.tif")),
    "merge": only(lambda app: app.merge(["a", "b"])),
    "restore photos": undone(lambda app: app.delete_photos(["a", "b"])),
    "restore a scan": undone(lambda app: app.delete_file("a", "a-1.tif")),
    "restore a note": undone(lambda app: app.delete_file("a", "a-note-1.tif")),
    "move": undone(lambda app: app.delete_file("a", "a-note-1.tif"), move),
    "move back": undone(move),
    "new photo": only(lambda app: take(app, Request("photo"), 200)),
    "new scan": only(lambda app: take(app, Request("scan", "a"), 200)),
    "replace": only(lambda app: take(app, Request("scan", "a", replace=True), 200)),
}


def pictures(app: Service) -> Counter[int]:
    """The values of all scans and notes that are anywhere, also in the trash."""
    paths = [path for path in app.library.folder.rglob("*.tif") if not path.name.startswith(".")]
    return Counter(int(images.read(path)[0, 0, 0]) for path in paths)


def album(app: Service) -> dict:
    """What is shown, without what is different every time."""
    shown = {}
    for name, photo in (app.library.photos() | app.library.photos("Oma")).items():
        sidecar = app.library.read_sidecar(photo)
        files = {path.name: int(images.read(path)[0, 0, 0]) for path in photo.files[:-1]}
        entries = [
            (e["file"], e["scanned"]) for e in sidecar["scans"] + sidecar.get("note_scans", [])
        ]
        shown[name] = files, sorted(entries), sidecar.get("note")
    return shown


@pytest.mark.parametrize("name", CHANGES)
@pytest.mark.parametrize("error", [Cut, OSError])
def test_nothing_is_lost(app, monkeypatch, tmp_path, name, error):
    monkeypatch.setattr(Service, "_ask_rebuild", lambda self, name: None)
    monkeypatch.setattr(Service, "_message", _remember)
    steps, stop = [], 10**9
    here = str(tmp_path)

    def stopping(step: Callable) -> Callable:
        def run(path: Path, *args: object, **options: object) -> object:
            is_reading = "r" in (*args[:1], options.get("mode"))
            if str(path).startswith(here) and not is_reading and "previews" not in str(path):
                steps.append(path)
                if len(steps) >= stop:
                    raise error("no further")
            return step(path, *args, **options)

        return run

    for step in STEPS:
        monkeypatch.setattr(Path, step, stopping(getattr(Path, step)))
    number, results = 0, []
    while True:
        number, folder = number + 1, tmp_path / f"photos {number}"
        monkeypatch.setattr(settings, "PHOTOS_DIR", folder)
        monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / f"config {number}")
        one = Service(lambda event: None)
        one.events = []
        connect(one, LINEAR)
        for photo, first in (("a", 10), ("b", 20)):
            put(one, photo, first)
        change = CHANGES[name](one)
        before, shown = pictures(one), album(one)
        steps.clear()
        stop, told = number, None
        try:
            change()
            told = True
        except (OSError, RequestError):
            told = False
        except Cut:
            told = None
        for jobs in (one._recognising, one._saving):  # nothing goes on without power
            jobs.submit(lambda: None).result()
        used, stop = len(steps), 10**9  # the power is there again
        shelf = tmp_path / f"config {number}" / "unsaved"
        is_kept = any(shelf.glob("*.json"))
        again = one
        if error is Cut:
            again = Service(lambda event: None)
            again.events = []
            connect(again, LINEAR)
            again._resume()
        else:
            again.try_again()
        for jobs in (again._recognising, again._saving):
            jobs.submit(lambda: None).result()
        now, is_done = pictures(again), album(again) != shown
        assert all(value in (10, 20) for value in before - now)  # only masters can be made again
        if name not in ("new photo", "new scan", "replace"):
            assert told is None or is_done == told
        elif is_kept or error is OSError:
            assert now[200] == 1
        assert not any(shelf.glob("*.json")) and not again.library.changes.is_stuck
        assert not list((folder / ".photo-scanner").glob("[bd]*.json"))
        one.scanner.glass = again.scanner.glass = None  # a large picture for every step
        results.append(is_done)
        if used < number:
            break
    assert len(results) > 5 and results[-1] and results == sorted(results)


def _remember(app: Service, key: str, undo: str | None = None, **params: object) -> None:
    app.events.append({"key": key, "undo": undo, "params": params})
