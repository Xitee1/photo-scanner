"""Raw scans are read from a copy on this computer, but only from the right one."""

import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from photo_scanner import copies, images, orientation
from photo_scanner.service import Request, Service
from tests import test_service as drawn
from tests.test_safety import picture, restart
from tests.test_service import draw_photo, files, in_trash, last_undo, photos, scan, state, wait

app = drawn.app  # the fixture
LOOK = {"brightness": 10, "contrast": 60, "cast": 20}


def kept(app: Service) -> list[Path]:
    return sorted((app._copies._folder).glob("*"))


@pytest.fixture
def read(app, monkeypatch) -> Iterator[list[str]]:
    """The raw scans that are read from the folder with the photos."""
    found, real = [], images.read

    def remember(path: Path) -> np.ndarray:
        if app.library.folder in path.parents and "-" in path.stem.removeprefix("foto-"):
            found.append(path.name)
        return real(path)

    monkeypatch.setattr(images, "read", remember)
    yield found


def two_scans(app: Service) -> None:
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.scanner.lay(draw_photo(), 181)
    scan(app, "scan", "foto-0001")


def change_everything(app: Service) -> dict[str, bytes]:
    """Returns all files after many changes, without what is different every time."""
    two_scans(app)
    app.freshen(["foto-0001"], LOOK)
    wait(app)
    left, top, width, height = state(app)["master"]["crop_mm"]
    app.edit("foto-0001", 90, 1.0, [left, top, width - 5, height])
    wait(app)
    app.update_photo("foto-0001", "Garden", "Oma")
    app.turn("Garden", 90)
    wait(app)
    app.split("Garden", "Garden-2.tif")
    wait(app)
    return {name: data for name, data in files(app).items() if not name.endswith(".xmp")}


def test_nothing_is_read_twice_from_the_folder(app, read):
    two_scans(app)
    assert read == ["foto-0001-2.tif"]  # once, before it was replaced by the turned one
    read.clear()
    found = {path.name: path.read_bytes() for path in kept(app)}
    raws = [data for name, data in files(app).items() if name.endswith(("-1.tif", "-2.tif"))]
    assert sorted(found.values()) == sorted(raws) and len(raws) == 2
    app.detect("foto-0001")
    app.freshen(["foto-0001"], LOOK)
    wait(app)
    app.update_photo("foto-0001", "Garden")
    app.new_folder("", "Oma")
    app.move(["Garden"], "Oma")
    app.detect("Oma/Garden")
    app.delete_photos(["Oma/Garden"])
    app.undo(last_undo(app))
    app.detect("Oma/Garden")
    app = restart(app)
    app.detect("Oma/Garden")
    assert not read and {path.name: path.read_bytes() for path in kept(app)} == found
    app.turn("Oma/Garden", 90)
    wait(app)
    assert sorted(read) == ["Garden-1.tif", "Garden-2.tif"]  # before they are replaced
    read.clear()
    app.detect("Oma/Garden")
    assert not read and len(kept(app)) == 2


def test_everything_is_the_same_without_copies(app, monkeypatch):
    picture(app, "other.tif")  # an empty folder would be taken for a wrong one
    with_copies = change_everything(app)
    monkeypatch.setattr(copies, "FREE", 1 << 60)
    for path in app.library.folder.glob("[!.o]*"):
        path.unlink()
    app.library.changed()
    for known in (app._last_run, app._references, app._alignments):
        known.clear()
    assert change_everything(app) == with_copies
    assert not kept(app)


def test_what_was_read_stays_as_a_copy(app, read):
    two_scans(app)
    read.clear()
    shutil.rmtree(app._copies._folder)
    with images.patiently(lambda: None):  # nobody waits for this one
        app.picture(app.library.folder / "foto-0001-1.tif")
    assert read == ["foto-0001-1.tif"] and not kept(app)
    read.clear()
    first = app.detect("foto-0001")
    assert not read and len(kept(app)) == 1  # it was copied as a whole
    assert app.detect("foto-0001") == first


@pytest.mark.parametrize("what", ["the file", "its time", "the copy", "a part of the copy"])
def test_a_copy_that_does_not_fit_is_not_used(app, what):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    path, [copy] = app.library.folder / "foto-0001-1.tif", kept(app)
    before, info = images.read(path), path.stat()
    if what == "the file":  # another program has painted over it and kept its time
        other = before.copy()
        other[: len(other) // 2] //= 2
        images.write(path, other, (600, 300), "tiff")
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    elif what == "its time":
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 10**10))
    else:
        data = bytearray(copy.read_bytes())
        data[len(data) // 2] ^= 1
        copy.write_bytes(data if what == "the copy" else data[:-1000])
    expected = images.read(path)
    entry = app.library.read_sidecar(app.library.photo("foto-0001"))["scans"][0]
    for _ in range(2):
        assert np.array_equal(app._read_scan(path, entry), expected)
    [copy] = kept(app)
    assert copy.read_bytes() == path.read_bytes()


def test_photos_that_are_done_make_way_first(app, monkeypatch):
    for seed in (1, 2, 3):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
    by_name = {
        name: next(copy for copy in kept(app) if copy.read_bytes() == data)
        for name, data in files(app).items()
        if name.endswith("-1.tif")
    }
    app.detect("foto-0001")  # was used last
    app.set_done(["foto-0001"], True)
    total = sum(copy.stat().st_size for copy in kept(app))

    def left_with(limit: int) -> set[str]:
        monkeypatch.setattr(copies, "LIMIT", limit)
        assert app._copies.make_way(0)
        return {name for name, copy in by_name.items() if copy.exists()}

    assert left_with(total) == set(by_name)
    assert left_with(total - 1) == {"foto-0002-1.tif", "foto-0003-1.tif"}
    app.detect("foto-0002")
    app.set_done(["foto-0003"], True)
    app.set_done(["foto-0003"], False)
    assert left_with(by_name["foto-0002-1.tif"].stat().st_size) == {"foto-0002-1.tif"}
    monkeypatch.setattr(copies, "FREE", 1 << 60)
    assert not app._copies.make_way(0) and not kept(app)
    app.scanner.lay(draw_photo(seed=4), 2)
    scan(app, "photo")
    assert not kept(app) and len(photos(app)) == 4


@pytest.mark.parametrize("is_photo", [True, False])
def test_what_is_deleted_forever_has_no_copy(app, is_photo):
    two_scans(app)
    if is_photo:
        app.delete_photos(["foto-0001"])
    else:
        app.delete_raws(["foto-0001"])
        app._tidying.submit(lambda: None).result(60)
    assert len(kept(app)) == 2  # it can be restored
    app.erase(in_trash(app))
    assert not kept(app)


def test_a_drive_that_is_away_is_not_hidden(app, monkeypatch):
    two_scans(app)
    folder = app.library.folder
    folder.rename(folder.with_name("away"))
    folder.mkdir()
    assert len(kept(app)) == 2
    with pytest.raises(OSError):
        app._read_scan(folder / "foto-0001-1.tif", None)
    with pytest.raises(Exception, match="unknown_photo|No such file|not there"):
        app.detect("foto-0001")
    app.scanner.lay(draw_photo(seed=2), 2)
    with pytest.raises(Exception, match="folder_|not there|cannot"):
        app.request(Request("photo"))
    folder.rmdir()
    folder.with_name("away").rename(folder)
    app.try_again()
    assert app.detect("foto-0001")


def test_a_copy_that_was_cut_off_is_removed(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    part = app._copies._folder / "0123.part"
    part.write_bytes(b"half")
    copies.Copies(app._copies._folder)
    assert not part.exists() and len(kept(app)) == 1


def test_the_drive_fails_while_a_scan_is_saved(app, monkeypatch):
    """The copy alone never counts as saved."""
    real = Path.open

    def fail(path: Path, mode: str = "r", *args: object, **more: object) -> object:
        if app.library.folder in path.parents and "w" in mode:
            tried.append(path)
            raise OSError("the drive is gone")
        return real(path, mode, *args, **more)

    def write(path: Path, *args: object) -> None:
        if app.library.folder in path.parents:
            tried.append(path)
            raise OSError("the drive is gone")
        real_write(path, *args)

    tried, real_write = [], images.write
    app.scanner.lay(draw_photo(), 2)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", fail)
        patch.setattr(images, "write", write)
        scan(app, "photo")
        assert [scan.is_kept for scan in app._unsaved.values()] == [True] and not kept(app)
        assert len(tried) == 1  # not a second time at once, the file is large
    app.try_again()
    wait(app)
    [copy] = kept(app)
    assert copy.read_bytes() == files(app)["foto-0001-1.tif"]
    assert not app._unsaved and not any(app._shelf._folder.glob("*.npy"))


@pytest.mark.parametrize("decision", ["the same", "another one", "unsure"])
@pytest.mark.parametrize("turn", [90, 180, 270])
def test_a_scan_is_saved_upright_at_once(app, monkeypatch, read, turn, decision):
    """If the app is sure. Whatever it finds later, it is the same as if it had been turned then."""
    first = 0.5 if decision == "unsure" else 1.0
    last = (turn + 90) % 360 if decision == "another one" else turn
    answers = iter([(turn, first), (last, 1.0)])
    monkeypatch.setattr(orientation, "detect", lambda image: next(answers))
    written, write = [], images.write

    def remember(path: Path, *args: object) -> None:
        if path.suffix == ".part" and path.parent == app._copies._folder:
            written.append(path)
        write(path, *args)

    monkeypatch.setattr(images, "write", remember)
    taken, take = [], Service._take

    def look(self: Service, request: Request, image: np.ndarray, *args: object, **more) -> None:
        taken.append(images.to_bits(image, 16).copy())
        take(self, request, image, *args, **more)

    monkeypatch.setattr(Service, "_take", look)
    app.scanner.lay(draw_photo(), 1)
    scan(app, "photo")
    [entry] = photos(app)["foto-0001"]["scans"]
    path = app.library.folder / entry["file"]
    assert entry["turn"] == last == photos(app)["foto-0001"]["master"]["turn"]
    assert len(written) == (1 if decision == "the same" else 2)
    assert read == ([] if decision == "the same" else [path.name])  # before it was replaced
    assert np.array_equal(images.read(path), np.rot90(taken[0], -last // 90))
    width, height = entry["size_mm"]
    assert (width > height) == (last % 180 == 0)
    across, down = images.read_dpi(path)
    assert (across > down) == (last % 180 == 0)
    once = images.read(app.library.folder / "foto-0001.tif")
    app._ask_rebuild("foto-0001")
    wait(app)
    assert np.array_equal(images.read(app.library.folder / "foto-0001.tif"), once)


@pytest.mark.parametrize("error", [OSError("no"), AttributeError("no"), MemoryError()])
def test_a_scan_is_saved_whatever_is_wrong_with_the_copies(app, monkeypatch, error):
    def fail(*args: object, **more: object) -> None:
        raise error

    with monkeypatch.context() as patch:
        for name in ("glob", "stat", "replace", "unlink"):
            real = getattr(Path, name)

            def maybe(path: Path, *args: object, real=real, **more: object) -> object:
                if app._copies._folder in (path, path.parent):
                    raise error
                return real(path, *args, **more)

            patch.setattr(Path, name, maybe)
        patch.setattr(os, "statvfs", fail)
        copies.Copies(app._copies._folder)
        app.scanner.lay(draw_photo(), 2)
        scan(app, "photo")
    monkeypatch.setattr(app._copies, "make_way", lambda need: True)
    monkeypatch.setattr(app._copies, "_place", fail)
    app.scanner.lay(draw_photo(seed=2), 2)
    scan(app, "photo")
    monkeypatch.setattr(copies, "_checksum", fail)
    app.detect("foto-0001")
    app.set_done(["foto-0001"], True)
    app.delete_photos(["foto-0001"])
    app.erase(in_trash(app))
    assert list(photos(app)) == ["foto-0002"] and photos(app)["foto-0002"]["master"]
    assert not app._unsaved and not app._troubles
