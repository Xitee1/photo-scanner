"""Photos can be moved to another folder, with everything that was deleted of them."""

import shutil
from pathlib import Path

import pytest

from photo_scanner import changes
from photo_scanner.service import RequestError, Service
from tests import test_service as drawn
from tests.test_raws import put
from tests.test_service import last_undo

app = drawn.app  # the fixture


@pytest.fixture(autouse=True)
def rebuilt(app, monkeypatch) -> list[str]:
    """Photos whose masters would be made. The pictures here are too small for this."""
    names: list[str] = []
    monkeypatch.setattr(app, "_ask_rebuild", names.append)
    return names


def album(app: Service, folder: str = "") -> dict[str, list[str]]:
    """The files of every photo in a folder."""
    photos = app.library.photos(folder)
    return {name: sorted(path.name for path in photo.files) for name, photo in photos.items()}


def contents(folder: Path) -> dict[str, bytes]:
    paths = (path for path in folder.rglob("*.tif") if path.is_file())
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in paths}


def files_of(title: str, scans: int = 2) -> list[str]:
    ends = [".tif", ".tif.xmp", "-note-1.tif", *(f"-{n + 1}.tif" for n in range(scans))]
    return sorted(title + end for end in ends)


def test_moves_photos_and_takes_it_back(app):
    for name in ("a", "foto-0001", "Oma/foto-0001"):
        put(app, name, value=len(name))
    before = contents(app.library.folder)
    app.move(["foto-0001", "a"], "Oma")
    assert album(app) == {}
    assert album(app, "Oma") == {
        "Oma/a": files_of("a"),
        "Oma/foto-0001": files_of("foto-0001"),
        "Oma/foto-0002": files_of("foto-0002"),
    }
    state = {photo["name"]: photo for photo in app.photos_state("Oma")["photos"]}
    assert state["Oma/foto-0002"]["master"]["combined_from"] == [
        "foto-0002-1.tif",
        "foto-0002-2.tif",
    ]
    app.undo(last_undo(app))
    assert contents(app.library.folder) == before
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(last_undo(app))


def test_undo_knows_the_photos_and_not_their_names(app):
    put(app, "a", value=1)
    (app.library.folder / "Oma").mkdir()
    app.move(["a"], "Oma")
    undo, picture = last_undo(app), contents(app.library.folder)["Oma/a.tif"]
    app.update_photo("Oma/a", "b")
    put(app, "Oma/a", value=9)  # another one has got its name
    put(app, "a", value=8)  # and one its old place
    app.undo(undo)
    assert set(album(app, "Oma")) == {"Oma/a"} and set(album(app)) == {"a", "a (2)"}
    assert contents(app.library.folder)["a (2).tif"] == picture
    app.move(["a"], "Oma")
    undo = last_undo(app)
    app.delete_photos(["Oma/a (2)"])
    before = contents(app.library.folder)
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(undo)
    assert contents(app.library.folder) == before


def test_what_was_deleted_goes_along(app):
    for name in ("a", "b", "Oma/a"):
        put(app, name, value=ord(name[-1]) + len(name), scans=3)
    before = contents(app.library.folder)
    undo = []
    app.delete_file("a", "a-2.tif")
    undo.append(last_undo(app))
    app.delete_file("a", "a-note-1.tif")
    undo.append(last_undo(app))
    app.move(["a"], "Oma")
    assert not app.trash_state("")
    assert [one["kind"] for one in app.trash_state("Oma")] == ["note", "scan"]
    for key in undo:  # the old keys are still on the screen
        app.undo(key)
    new = "Oma/a (2)"
    assert album(app, "Oma")[new] == files_of("a (2)", 3) and not app.trash_state("Oma")
    app.move([new], "")
    now = contents(app.library.folder)
    assert {name.replace("a (2)", "a"): data for name, data in now.items()} == before


def test_raw_scans_of_several_photos_are_divided(app):
    for name in ("a", "b"):
        put(app, name, value=ord(name))
    (app.library.folder / "Oma").mkdir()
    before = contents(app.library.folder)
    app.delete_raws(["a", "b"])
    app._tidying.submit(lambda: None).result()
    key = last_undo(app)
    app.move(["b"], "Oma")
    assert [(one["photo"], one["n"]) for one in app.trash_state("")] == [("a", 1)]
    ((deletion),) = app.trash_state("Oma")
    assert deletion["photo"] == "b"
    app.undo(key)
    app.undo(deletion["key"])
    assert album(app) == {"a": files_of("a")} and album(app, "Oma") == {"Oma/b": files_of("b")}
    app.move(["Oma/b"], "")
    assert contents(app.library.folder) == before
    assert all(photo["raws"] == "ready" for photo in app.photos_state("")["photos"])


def test_moving_is_refused(app, monkeypatch):
    for name in ("a", "b", "Oma/c", "Opa/d"):
        put(app, name)
    before = contents(app.library.folder)
    for photos, folder, key in (
        (["a"], "gone", "folder_gone"),
        (["a"], "..", "folder_gone"),
        (["a", "Oma/c"], "Opa", "unknown_photo"),
        (["a", "x"], "Oma", "unknown_photo"),
    ):
        with pytest.raises(RequestError, match=key):
            app.move(photos, folder)
    app._moving.add("b")
    with pytest.raises(RequestError, match="photo_busy"):
        app.move(["a", "b"], "Oma")
    app._moving.clear()
    rename = changes.rename

    def other_disk(path: Path, new: Path) -> None:
        if path.name == "b.tif":
            raise OSError(18, "Invalid cross-device link")
        rename(path, new)

    monkeypatch.setattr(changes, "rename", other_disk)
    with pytest.raises(RequestError, match="cannot_move"):
        app.move(["a", "b"], "Oma")
    app.move(["a"], "")  # it is there already
    assert contents(app.library.folder) == before


def test_moves_a_photo_whose_master_is_not_finished(app):
    put(app, "a")
    (app.library.folder / "Oma").mkdir()
    app._unfinished = {"a"}
    app.move(["a"], "Oma")
    assert app._unfinished == {"Oma/a"} == app.library.unfinished()
    shutil.rmtree(app.library.folder / "Oma")
    app._note_unfinished("b")
    assert app.library.unfinished() == {"Oma/a", "b"}
