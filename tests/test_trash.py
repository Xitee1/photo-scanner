"""What was deleted can be seen and brought back, but never to the wrong photo."""

import shutil
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from photo_scanner import changes, images, service
from photo_scanner.service import RequestError, Service
from tests import test_folders, test_service
from tests.conftest import all_files
from tests.test_service import as_made_by_the_app, deleted, in_trash, last_undo, photos

app, web = test_service.app, test_folders.web  # the fixtures


@pytest.fixture(autouse=True)
def rebuilt(app, monkeypatch) -> list[str]:
    """Photos whose masters would be made. The pictures here are too small for this."""
    names: list[str] = []
    monkeypatch.setattr(app, "_ask_rebuild", names.append)
    return names


def put(app: Service, name: str, *, scans: int = 2, value: int = 1) -> None:
    """A finished photo with scans and a note."""
    folder, _, title = name.rpartition("/")
    files = [f"{title}-{n}.tif" for n in range(1, scans + 1)]
    path = app.library.folder / folder
    path.mkdir(exist_ok=True)
    for number, file in enumerate([f"{title}.tif", *files, f"{title}-note-1.tif"]):
        picture = np.full((9 + number, 9, 3), value, np.uint8)
        images.write(path / file, picture, None, "tiff")
        info = (path / file).stat()
        app.previews.add(path / file, info, app.previews.make(picture, None))
    entries = [
        {"file": file, "scanned": f"{name} {value}", "position_mm": [n, 0], "used": True}
        for n, file in enumerate(files)
    ]
    master = {"turn": 0, "crop_mm": [0, 0, 9, 9], "combined_from": files}
    notes = [{"file": f"{title}-note-1.tif", "scanned": name}]
    data = {"master": master, "scans": entries, "note_scans": notes}
    app.library.write_sidecar(name, as_made_by_the_app(app, name, data))


def shown(app: Service, folder: str = "") -> list[tuple]:
    return [(e["kind"], e["photo"], e.get("number") or e["n"]) for e in deleted(app, folder)]


def files(app: Service, folder: str = "") -> dict[str, bytes]:
    return all_files(app.library.folder / folder)


def test_shows_what_was_deleted(app, monkeypatch):
    for name in ("a", "b", "c", "Oma/a"):
        put(app, name)
    monkeypatch.setattr(images, "read", None)  # nothing is read for the list
    size = sum(map(len, files(app, "Oma").values()))
    app.delete_file("a", "a-note-1.tif")
    app.delete_file("a", "a-2.tif")
    app.delete_photos(["b", "c"])
    app.delete_photos(["Oma/a"])
    assert shown(app) == [("photos", "b", 2), ("scan", "a", 2), ("note", "a", 1)]
    assert app.photos_state("")["trash"]
    (entry,) = app.trash_state("Oma")
    assert (entry["kind"], entry["n"], entry["days_left"]) == ("photos", 1, 7)
    assert entry["bytes"] == pytest.approx(size, abs=99)
    pictures = [entry["picture"] for entry in deleted(app)]
    assert len(set(pictures)) == 3 and all(map(app.previews.by_key, pictures))
    shutil.rmtree(app.previews._folder)
    assert [entry["picture"] for entry in deleted(app)] == [None] * 3


def test_finds_the_photo_with_its_new_name(app):
    put(app, "a")
    before = files(app)
    app.delete_file("a", "a-note-1.tif")
    note = last_undo(app)
    app.delete_file("a", "a-2.tif")
    scan = last_undo(app)
    app.update_photo("a", "Garden")
    put(app, "a", value=2)  # another one has the old name now
    other = {name: data for name, data in files(app).items() if name.startswith("a")}
    app.undo(note)
    app.undo(scan)
    now = files(app)
    assert {name: data for name, data in now.items() if name.startswith("a")} == other
    assert now["Garden-2.tif"] == before["a-2.tif"]
    assert now["Garden-note-1.tif"] == before["a-note-1.tif"]
    entries = app.library.read_sidecar(app.library.photo("Garden"))
    assert [entry["file"] for entry in entries["scans"]] == ["Garden-1.tif", "Garden-2.tif"]
    assert [entry["file"] for entry in entries["note_scans"]] == ["Garden-note-1.tif"]


def test_scans_of_a_photo_that_is_gone(app, rebuilt):
    put(app, "foto-0001", scans=3)
    before = files(app)
    keys = []
    for number in (2, 3):
        app.delete_file("foto-0001", f"foto-0001-{number}.tif")
        keys.append(last_undo(app))
    app.delete_photos(["foto-0001"])
    put(app, "foto-0001", value=2)
    other = files(app)
    rebuilt.clear()
    app.undo(keys[0])
    assert list(photos(app)) == ["foto-0001", "foto-0002"]  # it goes to no other photo
    assert files(app)["foto-0002-2.tif"] == before["foto-0001-2.tif"]
    app.undo(keys[1])  # both belong together
    assert [scan["file"] for scan in photos(app)["foto-0002"]["scans"]] == [
        "foto-0002-2.tif",
        "foto-0002-3.tif",
    ]
    assert rebuilt == ["foto-0002", "foto-0002"]
    assert other.items() <= files(app).items()


def test_note_of_a_photo_that_is_gone_stays_in_the_trash(app):
    put(app, "a")
    app.delete_file("a", "a-note-1.tif")
    note = last_undo(app)
    app.delete_photos(["a"])
    photo = last_undo(app)
    put(app, "a", value=2)
    before = files(app)
    with pytest.raises(RequestError, match="note_without_photo"):
        app.undo(note)
    assert files(app) == before and len(shown(app)) == 2
    app.undo(photo)
    app.undo(note)
    assert photos(app)["a (2)"]["notes"] and not photos(app)["a"]["notes"][1:]


def test_overwrites_no_single_file(app):
    put(app, "foto-0001")
    app.delete_photos(["foto-0001"])
    images.write(
        app.library.folder / "foto-0001-1.tif", np.zeros((3, 3, 3), np.uint8), None, "tiff"
    )
    before = files(app)
    app.undo(last_undo(app))
    assert before.items() <= files(app).items()
    assert "foto-0002" in photos(app)


def test_part_of_a_separated_scan_is_only_taken_from_its_photo(app):
    put(app, "b", scans=1)
    photo = app.library.photo("b")
    sidecar = app.library.read_sidecar(photo)
    (entry,) = sidecar["scans"]
    info = photo.scans[1].stat()
    known = [info.st_size, info.st_mtime_ns]
    part = {"scanned": entry["scanned"], "position_mm": entry["position_mm"], "known": known}
    assert app._path_of_part(photo, sidecar, part) == photo.scans[1]
    changed = {"known": [known[0] + 1, known[1]]}
    for change in ({"scanned": "later"}, {"position_mm": [9, 9]}, changed):
        assert app._path_of_part(photo, sidecar, part | change) is None
    app._unsaved[photo.scans[1]] = None  # another scan is about to get this name
    assert app._path_of_part(photo, sidecar, part) is None


def test_deletes_forever_only_what_the_app_has_put_there(app):
    for name in ("a", "b", "Oma/a"):
        put(app, name)
        app.delete_photos([name])
    trash = app.library.folder / ".trash"
    newest, oldest = (entry["key"] for entry in app.trash_state(""))
    (trash / "not from the app").mkdir()
    (trash / "note.txt").touch()
    (trash / newest / "foreign.txt").touch()
    app.erase({oldest: in_trash(app)[oldest]})
    assert not (trash / oldest).exists() and shown(app) == [("photos", "b", 1)]
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(oldest)
    app.erase(in_trash(app))
    left = sorted(path.relative_to(trash).as_posix() for path in trash.rglob("*"))
    assert left == [newest, f"{newest}/foreign.txt", "not from the app", "note.txt"]
    assert shown(app) == [] and shown(app, "Oma") == [("photos", "a", 1)]


def test_erases_only_what_was_shown_with_the_question(app):
    for name in ("a", "b"):
        put(app, name)
        app.delete_photos([name])
    asked = in_trash(app)
    put(app, "c")
    app.delete_photos(["c"])  # in another window, while the question is open
    first = min(asked)
    trash = app.library.trash
    with app.library.changes.begin() as change:  # and a part of "a" was restored
        kept = trash.deletion(first).files
        trash.add(change, first, {"files": {"a.tif": list(kept["a.tif"])}})
    app.erase(asked)
    assert shown(app) == [("photos", "c", 1), ("photos", "a", 1)]
    assert (app.events[-1]["key"], app.events[-1]["params"]) == ("erased_some", {"n": 1})
    with pytest.raises(RequestError, match="trash_has_changed"):
        app.erase({first: asked[first]})
    app.erase(in_trash(app) | {"../x/20261231-000000-000000": "", max(asked): ""})
    assert shown(app) == [] and app.events[-1]["key"] == "erased"  # the last one was gone before


def test_keeps_what_a_master_still_needs(app):
    put(app, "a")
    app.delete_file("a", "a-1.tif")
    app._waiting.add("a")  # rotation and crop refer to the scan in the trash
    (entry,) = deleted(app)
    with pytest.raises(RequestError, match="still_working"):
        app.erase(entry["entries"])
    app.erase(in_trash(app))
    assert shown(app) == [("scan", "a", 1)] and app.events[-1]["key"] == "erased_some"
    app._waiting.clear()
    app.erase(in_trash(app))
    assert shown(app) == []


def expire(app: Service, folder: str = "") -> None:
    """Everything in the trash of a folder was deleted eight days ago."""
    trash = app.library.folder / folder / ".trash"
    for number, path in enumerate(sorted(trash.iterdir())):
        moment = datetime.now() - timedelta(days=8, seconds=number)
        path.rename(trash / moment.strftime("%Y%m%d-%H%M%S-%f"))


def test_trash_is_cleaned_while_the_app_runs(app, monkeypatch):
    put(app, "Oma/a")
    monkeypatch.setattr(service, "CLEANING_SECONDS", 0.05)
    monkeypatch.setattr(app._masters, "start", lambda: None)
    app.scanner.start = lambda: None
    app.start()
    time.sleep(0.2)  # at first there is nothing to clean
    app.delete_photos(["Oma/a"])
    expire(app, "Oma")
    end = time.monotonic() + 5
    while shown(app, "Oma"):
        assert time.monotonic() < end
        time.sleep(0.02)
    app._has_ended.set()


def test_erases_only_complete_deletions_of_the_app(app):
    for name in ("a", "b", "c"):
        put(app, name)
        app.delete_photos([name])
    trash = app.library.folder / ".trash"
    c, b, a = (trash / key for key in app.library.trash.keys(""))
    (b / "b-1.tif").unlink()  # by somebody else
    (c / "deleted.yaml").write_text("[")
    (trash / "20260101-000000-000000").mkdir()
    (trash / "20260101-000000-000000" / "foreign.tif").touch()
    (trash / "20269999-000000-000000").mkdir()  # there is no such day
    expire_these = {path: path.name for path in (a, b, c)}
    for number, path in enumerate(expire_these):
        moment = datetime.now() - timedelta(days=8, seconds=number)
        path.rename(trash / moment.strftime("%Y%m%d-%H%M%S-%f"))
    app._clean_trash()
    left = sorted(path.name for path in trash.glob("*/*.tif"))
    assert left == ["b-2.tif", "b-note-1.tif", "b.tif", "c-1.tif", "c-2.tif", "c-note-1.tif"] + [
        "c.tif",
        "foreign.tif",
    ]
    assert (trash / "20269999-000000-000000").is_dir()


def test_deletion_that_was_interrupted_is_taken_back(app, monkeypatch):
    put(app, "a")
    before, rename = files(app), changes.rename

    def end(path: Path, target: Path) -> None:
        if path.name == "a-2.tif":
            raise SystemExit  # as if the app was gone, also nothing goes back
        rename(path, target)

    monkeypatch.setattr(changes, "rename", end)
    with pytest.raises(SystemExit):
        app.delete_photos(["a"])
    monkeypatch.setattr(changes, "rename", rename)
    assert files(app) != before
    again = Service(lambda event: None)
    again._clean_trash()
    assert files(app) == before and not shown(app)


def test_erasing_goes_on_after_a_restart(app, monkeypatch):
    put(app, "a")
    app.delete_photos(["a"])
    unlink = Path.unlink

    def end(path: Path, **options: bool) -> None:
        if path.name == "a-2.tif":
            raise OSError("the connection is gone")
        unlink(path, **options)

    monkeypatch.setattr(Path, "unlink", end)
    with pytest.raises(RequestError, match="cannot_erase"):
        app.erase(in_trash(app))
    monkeypatch.setattr(Path, "unlink", unlink)
    assert shown(app) == []
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(last_undo(app))
    Service(lambda event: None)._clean_trash()
    assert not (app.library.folder / ".trash").exists()


@pytest.mark.parametrize("is_smb", [False, True])
def test_a_window_that_still_reads_leaves_no_folder(app, monkeypatch, is_smb):
    """The album could not be deleted then. SSHFS and NFS give the file a hidden name until then,
    and SMB keeps it and lets no other file take its place."""
    unlink, replace, readers = Path.unlink, Path.replace, []

    def forget(path: Path) -> None:
        if all(path not in reader.args or reader.finished.is_set() for reader in readers):
            readers.append(threading.Timer(0.2, unlink, [path]))
            readers[-1].start()

    def hide(path: Path, **options: bool) -> None:
        if ".trash" not in path.parts or not path.exists():
            unlink(path, **options)
        elif is_smb:
            forget(path)
        else:
            forget(path.rename(path.with_name(f".fuse_hidden{len(readers)}")))

    def take_place(path: Path, new: Path) -> None:
        if is_smb and ".trash" in new.parts and new.exists():
            forget(new)
            raise FileNotFoundError(2, "No such file or directory", str(path))
        replace(path, new)

    put(app, "Oma/a")
    app.delete_photos(["Oma/a"])
    (key,) = in_trash(app, "Oma")
    place = app.library.folder / "Oma" / ".trash" / key.removeprefix("Oma/")
    monkeypatch.setattr(Path, "unlink", hide)
    monkeypatch.setattr(Path, "replace", take_place)
    app.undo(last_undo(app))
    assert len(readers) == 1 and not place.exists()
    app.delete_photos(["Oma/a"])
    app.erase(in_trash(app, "Oma"))
    assert len(readers) > 1
    app.delete_folder("Oma")


def test_two_windows_restore_the_same(app):
    put(app, "a", scans=3)
    before = files(app)
    app.delete_file("a", "a-2.tif")
    key, results = last_undo(app), []

    def restore() -> None:
        try:
            app.undo(key)
            results.append("restored")
        except RequestError as error:
            results.append(error.key)

    threads = [threading.Thread(target=restore) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == ["cannot_undo"] * 3 + ["restored"]
    now = files(app)
    assert {name: now[name] for name in now if name.endswith(".tif")} == {
        name: before[name] for name in before if name.endswith(".tif")
    }


def test_note_does_not_come_back_to_the_place_of_a_new_one(app):
    put(app, "a")
    app.delete_file("a", "a-note-1.tif")
    new = app.library.folder / "a-note-1.png"
    app.library.unsaved[new] = "a"  # is being saved, in another format
    app.undo(last_undo(app))
    assert (app.library.folder / "a-note-2.tif").exists()
    assert not (app.library.folder / "a-note-1.tif").exists()


def test_changed_files_are_not_restored(app):
    put(app, "a")
    app.delete_photos(["a"])
    (path,) = (app.library.folder / ".trash").glob("*/a-1.tif")
    path.write_bytes(b"something else")
    before = files(app)
    with pytest.raises(RequestError, match="cannot_restore"):
        app.undo(last_undo(app))
    assert files(app) == before and shown(app) == [("photos", "a", 1)]


def test_trash_for_the_browser(app, web):
    put(app, "Oma/a")
    version = app.photos_state("Oma")["photos"][0]["version"]
    web.post("/api/photos/delete", json={"photos": {"Oma/a": version}})
    (entry,) = web.get("/api/trash", params={"folder": "Oma"}).json()
    picture = web.get(f"/api/trash/{entry['picture']}.jpg")
    assert picture.headers["content-type"] == "image/jpeg"
    assert web.get("/api/trash/..%2Fsettings.jpg").status_code in (404, 405)
    assert web.get("/api/trash", params={"folder": "../x"}).status_code == 409
    for key in ("Oma/../20261231-000000-000000", "20261231-000000-000000", "Oma/x"):
        assert web.post("/api/trash/erase", json={"entries": {key: "x"}}).status_code == 409
    assert web.post("/api/trash/erase", json={"entries": entry["entries"]}).status_code == 204
    assert web.get("/api/trash", params={"folder": "Oma"}).json() == []


def test_does_not_follow_links_in_the_trash(app, tmp_path):
    put(app, "a")
    app.delete_photos(["a"])
    trash = app.library.folder / ".trash"
    outside: Path = tmp_path / "outside"
    (trash / shown_key(app)).rename(outside)
    (trash / "20261231-000000-000000").symlink_to(outside)
    with pytest.raises(RequestError, match="trash_has_changed"):
        app.erase({"20261231-000000-000000": "x"})
    assert list(outside.glob("*.tif")) and shown(app) == []
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo("20261231-000000-000000")
    trash.rename(tmp_path / "trash")
    trash.symlink_to(tmp_path / "trash")
    put(app, "b")
    before = files(app)
    with pytest.raises(RequestError, match="cannot_delete"):
        app.delete_photos(["b"])
    assert files(app) == before


def shown_key(app: Service) -> str:
    return deleted(app)[0]["key"]
