"""Raw scans of many photos are deleted at once. The masters must never change or get lost."""

import os
import threading
from pathlib import Path

import numpy as np
import pytest

from photo_scanner import changes, images
from photo_scanner.service import Request, RequestError, Service
from tests import test_service
from tests.conftest import all_files, until
from tests.test_service import as_made_by_the_app, deleted, last_undo, photos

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
    app.library.write_sidecar(name, as_made_by_the_app(app, name, data))


def put_original(app: Service, name: str) -> None:
    """A finished photo whose only scan is the file of a camera."""
    put(app, name, scans=1)
    photo = app.library.photo(name)
    sidecar = app.library.read_sidecar(photo)
    sidecar["scans"][0] |= {"view": [0, 0, 12, 0, 12, 10, 0, 10], "pixels": [12, 10]}
    app.library.write_sidecar(name, sidecar)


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
        "cut": "changed",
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
    (entry,) = deleted(app)
    assert (entry["kind"], entry["n"], entry["bytes"]) == ("raws", 2, size)
    assert photos(app)["one"]["raws"] == "gone" and not photos(app)["one"]["busy"]
    app.undo(last_undo(app))
    assert files(app) == before and not deleted(app) and not rebuilt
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
    [refused] = app.freshen(["a"], look)
    assert refused == {"name": "a", "key": "raws_gone", "params": {"name": "a"}}
    buttons = {"1": "scan", "2": "replace"}
    app.update_scanner_settings(app.profile.settings.model_copy(update={"buttons": buttons}))
    change_scanned(app, "a")  # it was the last one
    for button in "12":
        app._on_button(button)
    assert keys(app)[-2:] == ["raws_gone"] * 2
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
    until(lambda: app.scanner_state()["phase"] == "idle" and not app._unsaved)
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
    (entry,) = [entry for entry in deleted(app) if entry["kind"] == "raws"]
    assert (entry["n"], entry["photo"]) == (1, "b")
    (app.library.folder / "b-2.tif").unlink()
    app.undo(key)
    assert photos(app)["b"]["raws"] == "ready"
    assert [entry["kind"] for entry in deleted(app)] == ["photos"]


@pytest.mark.parametrize("left", [0, 1])
def test_an_older_scan_never_replaces_a_master_without_its_scans(app, rebuilt, left):
    """Nobody could make this master again."""
    put(app, "a", scans=3)
    app.delete_file("a", "a-3.tif")
    old = last_undo(app)
    data = app.library.read_sidecar(app.library.photo("a"))
    change(app, "a", master=data["master"] | {"combined_from": ["a-1.tif", "a-2.tif"]})
    for number in (1, 2)[left:]:  # by another program
        (app.library.folder / f"a-{number}.tif").unlink()
    rebuilt.clear()
    before = files(app)
    app.undo(old)
    assert before.items() <= files(app).items()
    assert set(photos(app)) == {"a", "a (2)"} and rebuilt == ["a (2)"]
    assert app.events[-1]["key"] == "restored_apart"
    assert app.events[-1]["params"] == {"name": "a (2)", "photo": "a"}
    assert not photos(app)["a (2)"]["note"] and not deleted(app)


def replace_master(app: Service) -> None:
    images.write(app.library.folder / "a.tif", np.zeros((9, 12, 3), np.uint8), None, "tiff")


def replace_with_the_same_size_and_time(app: Service) -> None:
    path = app.library.folder / "a.tif"
    info, content = path.stat(), bytearray(path.read_bytes())
    content[-20] ^= 1
    path.write_bytes(content)
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))


def replace_scan(app: Service) -> None:
    images.write(app.library.folder / "a-1.tif", np.zeros((5, 5, 3), np.uint8), None, "tiff")


def add_twin(app: Service) -> None:
    images.write(app.library.folder / "a.png", np.zeros((5, 5, 3), np.uint8), None, "png")


def from_an_earlier_version(app: Service) -> None:
    path = app.library.photo("a").sidecar
    data = app.library.read(path)
    del data["master_digest"]
    path.unlink()
    app.library.write_sidecar("a", data)


@pytest.mark.parametrize(
    ("happens", "state"),
    [
        (replace_master, "changed"),
        (replace_with_the_same_size_and_time, "ready"),  # it is noticed when the files are read
        (replace_scan, "changed"),
        (add_twin, "unclear"),
        (from_an_earlier_version, "unproven"),
    ],
)
def test_only_the_master_of_the_app_proves_that_the_scans_can_go(app, happens, state):
    put(app, "a")
    assert photos(app)["a"]["raws"] == "ready"
    happens(app)
    assert photos(app)["a"]["raws"] == state
    before = files(app)
    delete(app, "a")
    assert files(app) == before and keys(app)[-1] == "raws_left"


def test_a_drive_that_refuses_the_time_changes_nothing(app, monkeypatch):
    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError(1, "Operation not permitted")

    put(app, "a")
    monkeypatch.setattr(os, "utime", refuse)
    app.update_photo("a", None, "Oma")
    assert photos(app)["a"]["raws"] == "ready"
    replace_master(app)
    app.update_photo("a", None, "Opa")
    assert photos(app)["a"]["raws"] == "changed"  # it does not become one of the app


@pytest.mark.parametrize("happens", [replace_master, replace_scan, add_twin])
def test_everything_is_checked_again_right_before(app, monkeypatch, happens):
    put(app, "a")
    put(app, "b")
    is_complete = images.is_complete

    def is_complete_and_changes(path: Path) -> bool:
        found = is_complete(path)
        if path.name == "a.tif":
            happens(app)
        return found

    monkeypatch.setattr(images, "is_complete", is_complete_and_changes)
    delete(app, "a", "b")
    assert keys(app)[-2:] == ["raws_deleted", "raws_left"]
    assert app.events[-1]["params"]["name"] == "a"
    assert (app.library.folder / "a-2.tif").exists()
    assert not (app.library.folder / "b-2.tif").exists()


def test_nothing_is_lost_if_moving_fails(app, monkeypatch):
    for name in ("a", "b"):
        put(app, name)
    before, rename = files(app), changes.rename

    def fail(path: Path, target: Path) -> None:
        if path.name == "b-1.tif":
            raise OSError("the connection is gone")
        rename(path, target)

    monkeypatch.setattr(changes, "rename", fail)
    delete(app, "a", "b")
    assert files(app) == before and "cannot_delete" in keys(app)
    assert not app._moving and not deleted(app)
    again = Service(lambda event: None)
    monkeypatch.undo()
    delete(app, "a", "b")
    again.undo(last_undo(app))  # also after a restart
    assert files(app) == before


def test_restoring_can_be_tried_again(app, monkeypatch):
    for name in ("a", "b", "c"):
        put(app, name)
    before, rename = files(app), changes.rename

    def fail(path: Path, target: Path) -> None:
        if path.name == "b-2.tif" and path.parent.parent.name == ".trash":
            raise OSError("the connection is gone")
        rename(path, target)

    delete(app, "a", "b", "c")
    raws = last_undo(app)
    monkeypatch.setattr(changes, "rename", fail)
    with pytest.raises(RequestError, match="cannot_restore"):
        app.undo(raws)
    assert {photo["raws"] for photo in photos(app).values()} == {"gone"}  # all of them or none
    monkeypatch.setattr(changes, "rename", rename)
    app.undo(raws)
    assert files(app) == before and not deleted(app)
    app.delete_photos(["a", "b", "c"])
    monkeypatch.setattr(changes, "rename", fail)
    with pytest.raises(RequestError, match="cannot_restore"):
        app.undo(last_undo(app))
    assert not photos(app)
    monkeypatch.setattr(changes, "rename", rename)
    app.undo(last_undo(app))
    assert files(app) == before and not deleted(app)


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


def test_the_files_of_a_camera_are_only_deleted_if_they_were_named(app):
    """They may show the whole page of an album, and there may be nothing else of it."""
    put(app, "a")
    put_original(app, "b")
    assert {photo["raws"] for photo in photos(app).values()} == {"ready"}
    delete(app, "a", "b")
    assert (len(photos(app)["a"]["scans"]), len(photos(app)["b"]["scans"])) == (0, 1)
    app.delete_raws(["b"], originals=["b"])
    app._tidying.submit(lambda: None).result()
    assert not photos(app)["b"]["scans"]
