"""What is different on a network drive, without needing one."""

import os
from pathlib import Path

import pytest

from photo_scanner import changes
from photo_scanner.library import Library
from tests import test_service as drawn
from tests.test_service import draw_photo, scan, state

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
