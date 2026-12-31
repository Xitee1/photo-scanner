"""Raw scans of many photos are deleted at once. The masters must never change or get lost."""

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from photo_scanner import images
from photo_scanner.service import Request, RequestError, Service
from tests import test_service
from tests.conftest import all_files
from tests.test_service import last_undo, photos

app = test_service.app  # the fixture


@pytest.fixture(autouse=True)
def rebuilt(app, monkeypatch) -> list[str]:
    """Photos whose masters would be made. The pictures here are too small for this."""
    names: list[str] = []
    monkeypatch.setattr(app, "_ask_rebuild", names.append)
    return names


def put(app: Service, name: str, *, scans: int = 2, value: int = 1, **master: object) -> None:
    """A finished photo with scans and a note."""
    folder, _, title = name.rpartition("/")
    path = app.library.folder / folder
    path.mkdir(exist_ok=True)
    files = [f"{title}-{n}.tif" for n in range(1, scans + 1)]
    for number, file in enumerate([f"{title}.tif", *files, f"{title}-note-1.tif"]):
        picture = np.full((9 + number, 12, 3), value, np.uint8)
        images.write(path / file, picture, (300, 300), "tiff-zlib")
        os.utime(path / file, (value, value))
    entries = [
        {"file": file, "scanned": f"{name} {value}", "position_mm": [n, 0.5], "used": True}
        for n, file in enumerate(files)
    ]
    known = {"turn": 0, "crop_mm": [1, 1, 12, 9], "size_mm": [12, 9], "combined_from": files}
    data = {
        "master": known | master,
        "scans": entries,
        "note_scans": [{"file": f"{title}-note-1.tif"}],
    }
    app.library.write_sidecar(name, data)


def files(app: Service) -> dict[str, tuple]:
    folder = app.library.folder
    return {
        name: (data, (folder / name).stat().st_mtime) for name, data in all_files(folder).items()
    }


def delete(app: Service, *names: str) -> None:
    app.delete_raws(list(names))
    app._tidying.submit(lambda: None).result()


def keys(app: Service) -> list[str]:
    return [event["key"] for event in app.events]


def change(app: Service, name: str, **changes: object) -> None:
    app.library.write_sidecar(name, app.library.read_sidecar(app.library.photo(name)) | changes)


def test_only_finished_photos_lose_their_scans(app, rebuilt):
    folder = app.library.folder
    for name in ("one", "two", "Kept", "failed", "waits", "single", "extra", "gone", "cut"):
        put(app, name, value=3)
    put(app, "one", scans=1, value=4)
    (folder / "one-2.tif").unlink()
    put(app, "turned", check_turn=True)
    put(app, "cropped", crop_mm=[1, 1, 8, 8])  # the master for this was never made
    put(app, "older", combined_from=["older-1.tif"])
    put(app, "unused")
    scans = app.library.read_sidecar(app.library.photo("unused"))["scans"]
    change(app, "unused", scans=[scans[0], scans[1] | {"used": False}])
    app.keep_scans(["Kept"], True)
    app._changes["failed"] += 1
    app._waiting.add("waits")
    images.write(folder / "extra-3.tif", np.zeros((3, 3, 3), np.uint8), None, "tiff")
    (folder / "gone.tif").unlink()
    cut = (folder / "cut.tif").read_bytes()
    (folder / "cut.tif").write_bytes(cut[: len(cut) // 2])
    assert {name: photo["raws"] for name, photo in photos(app).items()} == {
        "one": "ready",
        "two": "ready",
        "single": "ready",
        "cut": "ready",  # that is found out when the files are looked at
        "Kept": "kept",
        "failed": "no_master",
        "waits": "busy",
        "extra": "unclear",
        "gone": "no_master",
        "turned": "check_turn",
        "cropped": "no_master",
        "older": "unclear",
        "unused": "unused",
    }
    before = files(app)
    size = sum(
        path.stat().st_size for name in ("one", "two") for path in folder.glob(f"{name}-?.tif")
    )
    delete(app, *(name for name in photos(app) if name != "single"))
    raws = {"one-1.tif", "two-1.tif", "two-2.tif"}
    assert files(app) == {name: file for name, file in before.items() if name not in raws}
    assert keys(app)[-2:] == ["raws_deleted_many", "raws_left_many"]
    assert app.events[-2]["params"]["n"] == 2 and app.events[-1]["params"]["n"] == 10
    (entry,) = app.trash_state("")
    assert (entry["kind"], entry["n"], entry["bytes"]) == ("raws", 2, size)
    assert photos(app)["one"]["raws"] == "gone" and not photos(app)["one"]["busy"]
    app.undo(last_undo(app))
    assert files(app) == before and not app.trash_state("") and not rebuilt
    assert photos(app)["one"]["raws"] == "ready"


def test_nothing_changes_the_master_without_its_scans(app, rebuilt):
    put(app, "a")
    put(app, "b", value=2)
    delete(app, "a")
    before = files(app)
    app.scanner.is_ready = True
    look = {"brightness": 10, "contrast": 0, "cast": 0}
    for change in (
        lambda: app.edit("a", 0, 2.0, [1, 1, 5, 5]),
        lambda: app.plain("a"),
        lambda: app.merge(["a", "b"]),
        lambda: app.separate("a", "a-1.tif"),
        lambda: app.split("a", "a-1.tif"),
        lambda: app.request(Request("scan", "a")),
        lambda: app.request(Request("scan", "a", replace=True)),
    ):
        with pytest.raises(RequestError, match="raws_gone"):
            change()
    app.freshen(["a"], look)
    buttons = {"1": "scan", "2": "replace"}
    app.update_scanner_settings(app.profile.settings.model_copy(update={"buttons": buttons}))
    change_scanned(app, "a")  # it was the last one
    for button in "12":
        app._on_button(button)
    assert keys(app)[-3:] == ["raws_gone"] * 3
    now = files(app)
    assert {name for name in now if now[name] != before[name]} == {"a.tif.xmp"}
    assert "a" not in app._recent_photos("") and not rebuilt


def change_scanned(app: Service, name: str) -> None:
    scans = app.library.read_sidecar(app.library.photo(name))["scans"]
    change(app, name, scans=[scan | {"scanned": "z"} for scan in scans])


def test_a_late_scan_becomes_a_photo_of_its_own(app):
    """The scans were deleted by another program while the new one was read."""
    app.scanner.lay(test_service.draw_photo(), 2)
    put(app, "a")
    app.scanner.on_line = lambda: [path.unlink() for path in app.library.folder.glob("a-?.tif")]
    master = (app.library.folder / "a.tif").read_bytes()
    app.request(Request("scan", "a"))
    while app.scanner_state()["phase"] != "idle" or app._unsaved:
        time.sleep(0.01)
    assert not photos(app)["a"]["scans"] and len(photos(app)["foto-0001"]["scans"]) == 1
    assert (app.library.folder / "a.tif").read_bytes() == master


def test_turning_and_entries_are_kept_when_the_scans_come_back(app):
    put(app, "a")
    before = files(app)
    delete(app, "a")
    app.turn("a", 90)
    app._notes.submit(lambda: None).result()
    app.update_photo("a", "Garden", "Oma", "1965")
    master = photos(app)["Garden"]["master"]
    assert (master["turn"], master["size_mm"]) == (90, [9, 12])
    turned = images.read(app.library.folder / "Garden.tif")
    assert turned.shape == (12, 9, 3)
    app.undo(last_undo(app))
    after = files(app)
    assert after["Garden-2.tif"] == before["a-2.tif"]
    photo = photos(app)["Garden"]
    assert (photo["note"], photo["taken"], photo["raws"]) == ("Oma", "1965", "ready")
    assert np.array_equal(images.read(app.library.folder / "Garden.tif"), turned)


def test_only_one_of_the_scans_is_gone(app, rebuilt):
    """Another program has deleted it. A new master would look different."""
    put(app, "a")
    (app.library.folder / "a-1.tif").unlink()
    assert photos(app)["a"]["raws"] == "gone"
    with pytest.raises(RequestError, match="raws_gone"):
        app.edit("a", 0, 2.0, [1, 1, 5, 5])
    app.turn("a", 90)
    app._notes.submit(lambda: None).result()
    assert images.read(app.library.folder / "a.tif").shape == (12, 9, 3) and not rebuilt


def test_a_master_that_failed_can_be_made_again(app, rebuilt):
    put(app, "a")
    app.delete_file("a", "a-1.tif")  # the master still shows both scans
    assert photos(app)["a"]["raws"] == "no_master"
    rebuilt.clear()
    app.edit("a", 0, 2.0, [1, 1, 5, 5])
    assert rebuilt == ["a"]


def test_scans_only_come_back_to_their_photo(app, rebuilt):
    for name in ("a", "b", "c"):
        put(app, name)
    delete(app, "a", "b", "c")
    key = last_undo(app)
    app.update_photo("a", "Garden")
    put(app, "a", value=5)  # another photo, it has the same names
    images.write(app.library.folder / "b-2.tif", np.zeros((3, 3, 3), np.uint8), None, "tiff")
    app.delete_photos(["c"])
    before = files(app)
    app.undo(key)
    after = files(app)
    assert before.items() <= after.items()
    assert set(after) - set(before) == {
        *("Garden-1.tif", "Garden-2.tif"),
        *("c-1.tif", "c-2.tif", "c.tif.xmp"),  # the photo is gone, so they become one
    }
    assert rebuilt == ["c"]
    assert keys(app)[-2:] == ["raws_not_restored", "raws_restored_many"]
    (entry,) = [entry for entry in app.trash_state("") if entry["kind"] == "raws"]
    assert (entry["n"], entry["photo"]) == (1, "b")
    (app.library.folder / "b-2.tif").unlink()
    app.undo(key)
    assert photos(app)["b"]["raws"] == "ready"
    assert [entry["kind"] for entry in app.trash_state("")] == ["photos"]


def test_nothing_is_lost_if_moving_fails(app, monkeypatch):
    for name in ("a", "b"):
        put(app, name)
    before, rename = files(app), Path.rename

    def fail(path: Path, target: Path) -> Path:
        if path.name == "b-1.tif":
            raise OSError("the connection is gone")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail)
    delete(app, "a", "b")
    assert files(app) == before and "cannot_delete" in keys(app)
    assert not app._moving and not app.trash_state("")
    again = Service(lambda event: None)
    monkeypatch.undo()
    delete(app, "a", "b")
    again.undo(last_undo(app))  # also after a restart
    assert files(app) == before


def test_restoring_can_be_tried_again(app, monkeypatch):
    for name in ("a", "b", "c"):
        put(app, name)
    before, rename = files(app), Path.rename

    def fail(path: Path, target: Path) -> Path:
        if path.name == "b-2.tif" and path.parent.parent.name == ".trash":
            raise OSError("the connection is gone")
        return rename(path, target)

    delete(app, "a", "b", "c")
    raws = last_undo(app)
    monkeypatch.setattr(Path, "rename", fail)
    app.undo(raws)
    assert {name: photo["raws"] for name, photo in photos(app).items()} == {
        "a": "ready",
        "b": "gone",  # nothing is there by half
        "c": "ready",
    }
    monkeypatch.setattr(Path, "rename", rename)
    app.undo(raws)
    assert files(app) == before and not app.trash_state("")
    app.delete_photos(["a", "b", "c"])
    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(RequestError, match="cannot_restore"):
        app.undo(last_undo(app))
    assert list(photos(app)) == ["a"]
    monkeypatch.setattr(Path, "rename", rename)
    app.undo(last_undo(app))
    assert files(app) == before and not app.trash_state("")


def test_checks_many_photos_with_one_look_at_the_folder(app, monkeypatch):
    names = [f"foto-{n:04}" for n in range(1, 13)]
    for name in names:
        put(app, name)
    list_photos, is_complete, gate = app.library.photos, images.is_complete, threading.Event()
    lists, events = [], []

    def wait_for_gate(path: Path) -> bool:
        assert gate.wait(5)
        return is_complete(path)

    monkeypatch.setattr(images, "is_complete", wait_for_gate)
    app.delete_raws(names[:-1])
    assert photos(app)["foto-0001"]["busy"] and photos(app)["foto-0001"]["raws"] == "busy"
    with pytest.raises(RequestError, match="photo_busy"):
        app.update_photo("foto-0001", None, "Oma")
    with pytest.raises(RequestError, match="photo_busy"):
        app.request(Request("scan", "foto-0001"))
    with pytest.raises(RequestError, match="still_working"):
        app.delete_raws(names)
    assert app._recent_photos("") == ["foto-0012"]
    monkeypatch.setattr(app.library, "photos", lambda *a: lists.append(a) or list_photos(*a))
    monkeypatch.setattr(app, "emit_photos", lambda: None)
    app.emit = events.append
    gate.set()
    app._tidying.submit(lambda: None).result()
    assert len(lists) <= 1
    done = [event["done"] for event in events if event["type"] == "tidying"]
    assert done == sorted(done) and done[-1] == 11
    assert len(list(app.library.folder.glob("*-?.tif"))) == 2 + 12  # the last one and the notes


def test_one_folder_at_a_time(app):
    put(app, "a")
    put(app, "Oma/a")
    with pytest.raises(RequestError, match="unknown_photo"):
        app.delete_raws(["a", "Oma/a"])
    delete(app, "Oma/a")
    assert photos(app)["a"]["raws"] == "ready"
    assert [entry["photo"] for entry in app.trash_state("Oma")] == ["a"]


@pytest.mark.parametrize("file", ["a.tif", "a.png"])
def test_notices_a_file_that_was_cut_off(tmp_path, file):
    path = tmp_path / file
    picture = np.random.default_rng(1).integers(0, 255, (200, 90, 3), np.uint8)
    images.write(path, picture, (300, 300), "png" if file.endswith("png") else "tiff-zlib")
    data = path.read_bytes()
    assert images.is_complete(path)
    for size in (0, 5, len(data) // 2, len(data) - 1):
        path.write_bytes(data[:size])
        assert not images.is_complete(path)
