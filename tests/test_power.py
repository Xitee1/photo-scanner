"""The power goes off, or the network drive, before every single step of every change."""

import contextlib
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from photo_scanner import camera, changes, images, imports, service, settings, trash
from photo_scanner.changes import Unsettled
from photo_scanner.processing import Geometry
from photo_scanner.service import Request, RequestError, Service
from tests import test_service as drawn
from tests.test_service import LINEAR, begin_here, connect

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
    request = app._find_last(replace(request, folder=""))
    app._take(request, picture, entry, options, [], [])
    wait(app)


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
    "move a note": only(lambda app: app.move_note("a", "a-note-1.tif", "b")),
    "return a note": undone(lambda app: app.move_note("a", "a-note-1.tif", "b")),
    "split": only(lambda app: app.split("a", "a-2.tif")),
    "merge": only(lambda app: app.merge(["a", "b"])),
    "take apart": undone(lambda app: app.merge(["a", "b"])),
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


class Steps:
    """Every step that changes something on the disk, and one of them goes wrong."""

    def __init__(self, monkeypatch, here: Path) -> None:
        self.here, self.number, self.stop, self.how = str(here), 0, 0, ""
        self.lock = threading.Lock()
        for name in STEPS:
            monkeypatch.setattr(Path, name, self._wrap(getattr(Path, name)))
        rename = self._wrap(changes.rename)
        for module in (changes, trash, service):
            monkeypatch.setattr(module, "rename", rename)

    def _wrap(self, step: Callable) -> Callable:
        def run(path: Path, *args: object, **options: object) -> object:
            mode = str([*args, options.get("mode", "r")][0]) if step.__name__ == "open" else "w"
            is_reading = mode.startswith("r")
            # Nothing depends on the small pictures and the copies on this computer.
            is_small = {"previews", "freshen", "raws"}.intersection(path.parts)
            if not str(path).startswith(self.here) or is_reading or is_small:
                return step(path, *args, **options)
            with self.lock:
                self.number += 1
                number = self.number
            if self.how == "lost answer" and number == self.stop:
                step(path, *args, **options)
                raise OSError("the answer is missing")
            if self.how in ("cut", "error") and number >= self.stop:  # nothing works from now on
                raise Cut if self.how == "cut" else OSError("the drive is gone")
            return step(path, *args, **options)

        return run

    def go_wrong(self, how: str, stop: int) -> None:
        self.number, self.how, self.stop = 0, how, stop

    def go_right(self) -> int:
        """Returns how many steps there were."""
        self.how = ""
        return self.number


def wait(app: Service) -> None:
    for jobs in (app._recognising, app._saving):
        jobs.submit(lambda: None).result()


def start() -> Service:
    app = Service(lambda event: None)
    app.events = []
    app.settings.file_format = "tiff"  # so all scans have the same size, which tells nothing then
    connect(app, LINEAR)
    app.scanner.glass = None  # a large picture for every step
    return app


@pytest.mark.parametrize("name", CHANGES)
@pytest.mark.parametrize("how", ["cut", "cut twice", "error", "lost answer"])
def test_nothing_is_lost(app, monkeypatch, tmp_path, name, how):
    monkeypatch.setattr(Service, "_ask_rebuild", lambda self, name: None)
    monkeypatch.setattr(Service, "_message", _remember)
    steps, number, results = Steps(monkeypatch, tmp_path), 0, []
    while True:
        number, folder = number + 1, tmp_path / f"photos {number}"
        monkeypatch.setattr(settings, "PHOTOS_DIR", folder)
        monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / f"config {number}")
        one = start()
        begin_here(one)
        for photo, first in (("a", 10), ("b", 20)):
            put(one, photo, first)
        one.open_library()
        change = CHANGES[name](one)
        before, shown = pictures(one), album(one)
        steps.go_wrong(how.split()[0] if "cut" in how else how, number)
        told = None  # the app has not said anything
        try:
            change()
            told = True
        except (OSError, RequestError) as error:
            is_unsure = isinstance(error, Unsettled) or getattr(error, "key", "") == "unsettled"
            told = None if is_unsure else False
        except Cut:
            pass
        wait(one)  # nothing goes on without power
        used = steps.go_right()
        shelf = tmp_path / f"config {number}" / "unsaved"
        is_kept = any(shelf.glob("[!.]*.npy"))  # its record was written before
        if how == "cut twice":  # also while it cleans up, everywhere in the course of the test
            steps.go_wrong("cut", 1 + number * 5 % 13)
            with contextlib.suppress(Cut):
                again = start()
                again.open_library()
                wait(again)
            steps.go_right()
        again = start() if "cut" in how else one
        again.try_again()
        wait(again)
        now, is_done = pictures(again), album(again) != shown
        assert not before - now  # a master that nobody can make again is in the trash as well
        if name not in ("new photo", "new scan", "replace"):
            assert told is None or is_done == told
        elif is_kept or "cut" not in how:
            assert now[200] == 1
        assert not any(shelf.glob("[!.]*.json")) and again.library.changes.is_settled
        left = {path.name for path in (folder / ".photo-scanner").glob("[!.]*.json")}
        assert left <= {"unfinished.json"}
        results.append(is_done)
        if used < number:
            break
    assert len(results) > 5 and results[-1] and results == sorted(results)


def _remember(app: Service, key: str, undo: str | None = None, **params: object) -> None:
    app.events.append({"key": key, "undo": undo, "params": params})


@pytest.mark.parametrize("how", ["cut", "cut twice", "error", "lost answer"])
def test_an_import_is_complete_or_was_never_confirmed(app, monkeypatch, tmp_path, how):
    """Two photos on a picture. Whenever it stops, both are there in the end with the same file."""
    monkeypatch.setattr(Service, "_ask_rebuild", lambda self, name: None)
    monkeypatch.setattr(Service, "_message", _remember)
    corners = np.array([[0, 0], [60, 0], [60, 60], [0, 60]], float)
    both = [camera.View(corners + (n, 0), (60, 60), 100, (n, 0)) for n in (0, 40)]
    monkeypatch.setattr(camera, "views", lambda *_: both)
    source = tmp_path / "source.png"
    images.write(source, np.full((120, 120, 3), 90, np.uint8), None, "png")
    original = source.read_bytes()
    steps, number, confirmed = Steps(monkeypatch, tmp_path), 0, []
    monkeypatch.setattr(imports.Imports, "_start", lambda self, upload: None)  # see below

    def work(app: Service) -> None:
        for upload in list(app.imports._waiting.values()):
            app.imports._run(upload)
        wait(app)

    while True:
        number, folder = number + 1, tmp_path / f"photos {number}"
        monkeypatch.setattr(settings, "PHOTOS_DIR", folder)
        monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / f"config {number}")
        one = start()
        begin_here(one)
        steps.go_wrong(how.split()[0] if "cut" in how else how, number)
        told, arriving = False, None
        try:
            arriving = one.imports.begin("a.png")
            arriving.write(original)
            one.imports.take(arriving, arriving.finish(), "photo", "", None)
            told = True
            work(one)
        except (OSError, RequestError, Cut):
            pass
        wait(one)
        used = steps.go_right()
        if how == "cut twice":
            steps.go_wrong("cut", 1 + number * 5 % 13)
            again = None
            with contextlib.suppress(Cut):
                again = start()
                again.open_library()
                work(again)
            if again:
                wait(again)  # nothing goes on without power
            steps.go_right()
        again = start() if "cut" in how else one
        for _ in range(2):  # what has failed is tried again
            again.try_again()
            work(again)
        files = [path.read_bytes() for path in folder.glob("foto-*-1.png")]
        assert files == [original] * (2 if told or files else 0)
        assert not told or len(files) == 2
        left = [*again._shelf._folder.glob("[!.]*.*"), *again.imports._folder.glob("[!.]*")]
        assert not left or not told, left
        assert not again._shelf.broken
        confirmed.append(told)
        if used < number:
            break
    assert len(confirmed) > 10 and confirmed == sorted(confirmed)


@pytest.mark.parametrize("how", ["cut", "cut twice", "error", "lost answer"])
@pytest.mark.parametrize("what", ["scans", "note"])
def test_a_turned_scan_takes_the_place_of_the_old_one(tmp_path, monkeypatch, what, how):
    """There is no copy in the trash, so one of both has to be there and complete at any time."""
    shapes = {"a-1.tif": (3, 4), "a-2.tif": (5, 2), "a-note-1.tif": (4, 6)}
    originals = {
        file: np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3) + n
        for n, (file, (height, width)) in enumerate(shapes.items())
    }
    wanted = {"a-note-1.tif"} if what == "note" else {"a-1.tif", "a-2.tif"}

    def combine(self: Service, name: str, sidecar: dict, new: service.New, *_) -> service.Combined:
        """Like for two scans that lay there in different ways, with a master of any colour."""
        plain = {"remove_streaks": False, "even_light": False}
        for angle, path in zip((270, 180), self.library.saved_scans(name).values(), strict=True):
            (entry,) = [one for one in sidecar["scans"] if one["file"] == path.name]
            new.reads[path] = changes.size_and_time(path)
            entry["angle_on_glass"] = angle
            self._put_upright(path, self._load_scan(path, entry, plain), entry, new)
        whole = Geometry(0.0, (0.0, 0.0, 1.0, 1.0))
        picture = np.full((6, 6, 3), 0.5, np.float32)
        found = service._rounded(whole)
        return service.Combined(picture, 300, whole, found, ["a-1.tif", "a-2.tif"])

    def turn(app: Service) -> None:
        if what == "note":
            app._turn_file("a", app.library.folder / "a-note-1.tif", 90)
            return
        new = service.New()
        try:
            app._make_master("a", new, lambda: None)()
        except Exception as error:
            if not isinstance(error, Unsettled):
                new.forget()
            raise

    monkeypatch.setattr(Service, "_ask_rebuild", lambda self, name: None)
    monkeypatch.setattr(Service, "_combine", combine)
    steps, number, results = Steps(monkeypatch, tmp_path), 0, []
    while True:
        number += 1
        monkeypatch.setattr(settings, "PHOTOS_DIR", tmp_path / f"photos {number}")
        monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / f"config {number}")
        one = start()
        begin_here(one)
        one.open_library()
        put(one, "a", 10)
        for file, picture in originals.items():
            images.write(one.library.folder / file, picture, (300, 300), "tiff")
        steps.go_wrong(how.split()[0] if "cut" in how else how, number)
        with contextlib.suppress(OSError, RequestError, Cut):
            turn(one)
        used = steps.go_right()
        if how == "cut twice":
            steps.go_wrong("cut", 1 + number * 5 % 13)
            with contextlib.suppress(Cut):
                start().open_library()
            steps.go_right()
        again = start() if "cut" in how else one
        again.try_again()
        folder = again.library.folder
        turned = set()
        for file, picture in originals.items():
            now = images.read(folder / file)
            quarters = [n for n in range(4) if np.array_equal(np.rot90(now, n), picture)]
            assert quarters, file
            turned |= {file} if quarters != [0] else set()
        assert turned in (set(), wanted)
        entries = again.library.read_sidecar(again.library.photo("a"))["scans"]
        for entry in entries:  # it tells how the file is turned now
            now = np.rot90(images.read(folder / entry["file"]), entry.get("turn", 0) // 90)
            assert np.array_equal(now, originals[entry["file"]])
        kept = [path.name for path in folder.rglob("*.tif") if path.name[0] != "."]
        assert sorted({*kept}) == ["a-1.tif", "a-2.tif", "a-note-1.tif", "a.tif"]
        assert len([name for name in kept if name != "a.tif"]) == 3, kept
        assert again.library.changes.is_settled
        results.append(bool(turned))
        if used < number:
            break
    assert len(results) > 5 and results[-1] and results == sorted(results)


@pytest.mark.parametrize("how", ["cut", "error", "lost answer"])
def test_turning_a_picture_without_scans_loses_nothing(tmp_path, monkeypatch, how):
    """For a moment there is no file with its name, but always the old one as it was."""
    steps, number, results = Steps(monkeypatch, tmp_path), 0, set()
    while True:
        number += 1
        monkeypatch.setattr(settings, "PHOTOS_DIR", tmp_path / f"photos {number}")
        monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / f"config {number}")
        one = start()
        begin_here(one)
        one.open_library()
        path = one.library.folder / "a.tif"
        picture = np.arange(12, dtype=np.uint8).reshape(3, 4, 1).repeat(3, 2)
        images.write(path, picture, None, "tiff")
        original = path.read_bytes()
        steps.go_wrong(how, number)
        with contextlib.suppress(OSError, RequestError, Cut):
            one._turn_file("a", path, 90)
        used = steps.go_right()
        kept = [file.read_bytes() for file in one.library.folder.rglob("*") if file.is_file()]
        assert original in kept
        again = start() if how == "cut" else one
        again.try_again()
        now = images.read(path)
        is_turned = now.shape != picture.shape
        assert np.array_equal(now, np.rot90(picture, -1) if is_turned else picture)
        files = [path for path in one.library.folder.rglob("*.tif") if path.name[0] != "."]
        assert original in [file.read_bytes() for file in files] and len(files) == 1 + is_turned
        results.add(is_turned)
        if used < number:
            break
    assert results == {True, False}
