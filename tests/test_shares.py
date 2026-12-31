"""What is different on a network drive, without needing one."""

import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from photo_scanner import changes, images, service
from photo_scanner.library import Library
from photo_scanner.service import Request, RequestError, Service
from tests import test_service as drawn
from tests.conftest import until
from tests.test_service import draw_photo, scan, state, troubles, wait

app = drawn.app  # the fixture
SECOND = 10**9


def test_new_files_have_a_time_that_every_drive_keeps(app, monkeypatch):
    fsync = os.fsync

    def like_smb(file: int) -> None:
        fsync(file)
        os.utime(file)  # that of the server

    monkeypatch.setattr(os, "fsync", like_smb)
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    app.update_photo("foto-0001", note="Oma", taken="1965")
    app.delete_photos(["foto-0001"])
    files = [path for path in app.library.folder.rglob("*") if path.is_file()]
    kept = [path for path in files if path.parent.name != ".photo-scanner"]
    assert len(kept) >= 4 and all(path.stat().st_mtime_ns % SECOND == 0 for path in kept)


def test_new_picture_never_has_the_time_of_the_old_one(app, tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.touch()
    changes.set_time(old)
    for _ in range(3):  # in the same second
        new.touch()
        changes.set_time(new, old)
        assert new.stat().st_mtime_ns >= old.stat().st_mtime_ns + SECOND
        new.rename(old)
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    before = int(state(app)["master"]["version"])
    app.update_photo("foto-0001", note="Oma")
    assert int(state(app)["master"]["version"]) >= before + SECOND


def test_file_of_another_computer_is_seen_in_time(tmp_path, monkeypatch):
    """NFS remembers for half a minute that there was no file, until somebody opens the folder."""
    library = Library(tmp_path / "photos", ".tif")
    monkeypatch.setattr(library.usual, "check", lambda: None)
    source, place = library.folder / "a.tif", library.folder / "b.tif"
    source.write_text("ours")
    place.write_text("theirs")
    opened, scandir, lstat = [], os.scandir, Path.lstat

    def look(folder: object) -> object:
        opened.append(Path(folder))
        return scandir(folder)

    def ask(path: Path) -> os.stat_result:
        if path == place and place.parent not in opened:
            raise FileNotFoundError(path)
        return lstat(path)

    monkeypatch.setattr(os, "scandir", look)
    monkeypatch.setattr(Path, "lstat", ask)
    with pytest.raises(FileExistsError), library.changes.begin() as change:
        opened.clear()
        change.move(source, place)
    assert (source.read_text(), place.read_text()) == ("ours", "theirs")


def broken(monkeypatch, *names: str) -> pytest.MonkeyPatch:
    """The drive answers nothing about files with these names."""
    lstat, scandir = Path.lstat, os.scandir

    def check(path: Path) -> None:
        if Path(path).name in names:
            raise OSError(5, "Input/output error", str(path))

    monkeypatch.setattr(Path, "lstat", lambda path: (check(path), lstat(path))[1])
    monkeypatch.setattr(os, "scandir", lambda path=".": (check(path), scandir(path))[1])
    return monkeypatch


def test_folder_that_cannot_be_read_is_not_gone(app, monkeypatch):
    app.new_folder("", "Oma")
    app.scan_to("Oma")
    with monkeypatch.context() as patch:
        broken(patch, "Oma")
        for ask in (lambda: app.library.photos("Oma"), lambda: app.library.nearest("Oma")):
            with pytest.raises(OSError):
                ask()
        assert not app._is_gone("Oma")
        assert Service(lambda event: None).destination == "Oma"
    assert app.destination == "Oma" and app.library.is_folder("Oma")


def test_album_disappears_before_its_master_is_made(app, monkeypatch):
    app.new_folder("", "Oma")
    app.scan_to("Oma")
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    folder, away = app.library.folder / "Oma", app.library.folder / "away"
    before = (folder / "foto-0001.tif").read_bytes()
    make, gone = app._make, []

    def disappear(name: str) -> None:
        if not gone:
            gone.append(folder.rename(away))
        make(name)

    monkeypatch.setattr(app._masters, "_run", disappear)
    app.turn("Oma/foto-0001", 90)
    until(lambda: gone and not app.is_working)
    assert app._unfinished == app.library.unfinished() == {"Oma/foto-0001"}
    away.rename(folder)
    app.try_again()
    wait(app)
    assert (folder / "foto-0001.tif").read_bytes() != before and not app._unfinished


def test_folder_is_renamed_but_the_rest_fails(app, monkeypatch):
    app.new_folder("", "Oma")
    app.scan_to("Oma")
    app._unfinished = {"Oma/a"}
    app.viewed = {"Oma"}
    monkeypatch.setattr(app, "_resume_masters", lambda: None)  # it would be done with it at once

    def fail(names: set[str]) -> None:
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patch:
        patch.setattr(app.library, "keep_unfinished", fail)
        assert app.rename_folder("Oma", "Opa") == "Opa"
        assert app.destination == "Opa" and app.viewed == {"Opa"}
    assert app._folders.renaming == ["Oma", "Opa"]  # not everything is written down yet
    assert app.open_library() and not app._folders.renaming
    assert app.library.unfinished() == {"Opa/a"}


def test_connection_to_the_drive_is_lost(app, monkeypatch):
    """Like with SSHFS without "reconnect"."""
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    sent = []
    app.viewed, app.emit = {""}, sent.append
    with monkeypatch.context() as patch:
        broken(patch, app.library.folder.name)
        app.show_photos()
        assert app.scanner_state()["wrong"] == "away" and not app.scanner_state()["needs_restart"]
        assert not [event for event in sent if event["type"] == "photos"]  # the window keeps them
        app.show_photos("")  # a new window
        assert [event["nearest"] for event in sent if event["type"] == "photos"] == [""]
        with pytest.raises(RequestError, match="folder_away"):
            app.request(Request("photo"))
        again = Service(lambda event: None)
        assert again.wrong == "away" and not again.open_library()
    app.look_at_library()
    until(lambda: app.is_open)
    assert not app.wrong and len(app.photos_state("")["photos"]) == 1


def full(monkeypatch, app: Service) -> list[str]:
    """The disk of the computer is full as long as there is something in the list."""
    failing, put = ["all"], app._shelf.put

    def put_or_fail(scan: object) -> None:
        if failing:
            raise OSError(28, "No space left on device")
        put(scan)

    monkeypatch.setattr(app._shelf, "put", put_or_fail)
    return failing


def test_warns_as_soon_as_a_scan_is_only_in_the_memory(app, monkeypatch):
    gate, write = threading.Event(), images.write
    monkeypatch.setattr(images, "write", lambda *args: gate.wait(30) and write(*args))
    full(monkeypatch, app)
    passes = []
    monkeypatch.setattr(
        service.finding,
        "passes",
        lambda found, gap: passes.append(found) or [[one] for one in found],
    )
    drawn.lay_together(app, (draw_photo(), 40, 60, 0), (draw_photo(seed=7), 140, 200, 0))
    app.request(Request("photo"))
    until(lambda: app._unsaved and app.scanner_state()["phase"] == "idle")
    assert not app._late() and troubles(app) == ["not_safe"]  # it is still being saved
    assert not app.scanner_state()["ready"]  # so nobody places the next print
    gate.set()
    wait(app)
    assert len(passes[0]) == 2 and len(app.library.photos()) == 1  # the other one was left out
    assert troubles(app) == []


def test_warning_ends_when_there_is_space_again(app, monkeypatch):
    failing, write = full(monkeypatch, app), images.write

    def away(*args: object) -> None:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(images, "write", away)
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    assert "not_safe" in troubles(app)
    failing.clear()
    app.try_again()
    wait(app)
    assert troubles(app) == ["not_saved"]  # but it is on the computer now
    monkeypatch.setattr(images, "write", write)
    app.try_again()
    wait(app)
    assert troubles(app) == [] and len(app.library.photos()) == 1


@pytest.mark.parametrize("end", ["no picture", "half a picture", "no record", "broken record"])
def test_app_ended_while_a_scan_was_kept(app, monkeypatch, end):
    def away(*args: object) -> None:
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patch:
        patch.setattr(images, "write", away)
        app.scanner.lay(draw_photo(), 0)
        scan(app, "photo")
    shelf = app._shelf._folder
    (picture,), (record,) = shelf.glob("*.npy"), shelf.glob("*.json")
    if end == "no picture":
        picture.unlink()
    elif end == "half a picture":
        picture.write_bytes(picture.read_bytes()[:5000])
    elif end == "no record":
        record.unlink()
    else:
        record.write_text("{")
    for expected in (["scan_broken"], []):  # it is only told once
        again = Service(lambda event: None)
        drawn.connect(again, drawn.LINEAR)
        assert again.open_library() and troubles(again) == expected and not again._late()
    assert not [path for path in shelf.iterdir() if path.is_file()]
    assert list((shelf / "broken").iterdir())


def test_drive_is_full(app, monkeypatch):
    """With SSHFS the error itself only says that writing has failed."""
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    write = images.write
    assert not app.library.is_full()

    def fail(*args: object) -> None:
        raise OSError(5, "Input/output error")

    space = SimpleNamespace(f_bavail=100, f_frsize=4096)
    monkeypatch.setattr(os, "statvfs", lambda path: space)
    monkeypatch.setattr(changes, "write_safely", fail)
    with pytest.raises(RequestError, match="drive_full"):
        app.delete_photos(["foto-0001"])
    monkeypatch.setattr(images, "write", fail)
    app.scanner.lay(draw_photo(), 90)
    scan(app, "photo")
    assert troubles(app) == ["scan_needs_space"]
    monkeypatch.undo()
    assert images.write is write
    app.try_again()
    wait(app)
    assert not troubles(app) and len(app.library.photos()) == 2


def test_half_a_file_goes_away_when_the_drive_is_back(app, monkeypatch):
    app.scanner.lay(draw_photo(), 0)
    write, unlink = images.write, Path.unlink

    def cut_off(path: Path, *others: object) -> None:
        write(path, *others)
        raise OSError(107, "Transport endpoint is not connected")

    def away(path: Path, **options: bool) -> None:
        if changes.is_staging(path):
            raise OSError(107, "Transport endpoint is not connected")
        unlink(path, **options)

    with monkeypatch.context() as patch:
        patch.setattr(images, "write", cut_off)
        patch.setattr(Path, "unlink", away)
        scan(app, "photo")
        assert len(list(app.library.folder.glob(".*.part.tif"))) == 1
    app.try_again()
    wait(app)
    assert not list(app.library.folder.glob(".*.part.tif")) and not changes.litter
    assert len(app.library.photos()) == 1
