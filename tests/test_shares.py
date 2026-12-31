"""What is different on a network drive, without needing one."""

import os
from pathlib import Path

import pytest

from photo_scanner import changes
from photo_scanner.library import Library
from photo_scanner.service import Request, RequestError, Service
from tests import test_service as drawn
from tests.conftest import until
from tests.test_service import draw_photo, scan, state, wait

app = drawn.app  # the fixture
SECOND = 10**9


def test_new_files_have_a_time_that_every_drive_keeps(app):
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
