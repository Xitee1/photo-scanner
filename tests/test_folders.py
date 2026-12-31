"""Every album has a folder of its own, and nothing may get from one into the other."""

import importlib
import os
import threading
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from photo_scanner import images, processing, settings
from photo_scanner.service import Request, RequestError, Service
from tests import test_service as drawn
from tests.conftest import all_files, soon, until
from tests.test_service import answer, draw_photo, last_undo, photos, scan, state, wait

app = drawn.app  # the fixture

STRANGE = "Omas Fotos & Käse #1 100%"


def put(app: Service, name: str, value: int = 0) -> Path:
    """A small finished photo without scans."""
    path = app.library.folder / f"{name}.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    images.write(path, np.full((9, 9, 3), value, np.uint8), None, "tiff")
    return path


def make(app: Service, *folders: str) -> None:
    for folder in folders:
        parent, _, title = folder.rpartition("/")
        assert app.new_folder(parent, title) == folder


def files(app: Service, folder: str) -> dict[str, bytes]:
    return all_files(app.library.folder / folder)


def everything(folder: Path) -> dict[str, tuple]:
    found = {}
    for path in [folder, *folder.rglob("*")]:
        info = path.lstat()
        found[str(path)] = info.st_mtime_ns, info.st_mode, info.st_uid, info.st_size
    return found


# --- Which folders there are -------------------------------------------------------------


def test_showing_folders_changes_nothing(app, tmp_path):
    base = app.library.folder
    for folder in ("Oma/Album 1", STRANGE, "写真", ".trash/20261231-000000-000000", "@eaDir"):
        (base / folder).mkdir(parents=True)
    os.mkdir(os.fsencode(base) + b"/no text \xff")
    (tmp_path / "outside").mkdir()
    (base / "link").symlink_to(tmp_path / "outside")
    (base / "notes.txt").write_text("not an album")
    put(app, "Oma/Album 1/Holiday")
    before = everything(tmp_path / "photos")
    assert app.photos_state("")["folders"] == ["Oma", STRANGE, "写真"]
    assert app.photos_state("Oma")["folders"] == ["Oma/Album 1"]
    shown = app.photos_state("Oma/Album 1")
    assert [photo["name"] for photo in shown["photos"]] == ["Oma/Album 1/Holiday"]
    assert shown["photos"][0]["master"]["file"] == "Holiday.tif"
    assert everything(tmp_path / "photos") == before


@pytest.mark.parametrize("folder", ["..", "Oma/../..", "/etc", "link", "Oma//x", ".trash", "gone"])
def test_other_places_are_refused(app, tmp_path, folder):
    make(app, "Oma")
    (tmp_path / "outside").mkdir()
    put(app, "../outside/secret")
    (app.library.folder / "link").symlink_to(tmp_path / "outside")
    assert not app.library.is_folder(folder)
    assert app.library.photos(folder) == {} and app.library.folders(folder) == []
    assert app.photos_state(folder)["nearest"] in ("", "Oma")
    for call in (
        lambda: app.scan_to(folder),
        lambda: app.new_folder(folder, "x"),
        lambda: app.update_photo(f"{folder}/secret", note="x"),
        lambda: app.delete_photos([f"{folder}/secret"]),
        lambda: app.undo(f"{folder}/20261231-000000-000000"),
    ):
        with pytest.raises(RequestError):
            call()
    assert app.destination == ""


def test_new_folder(app):
    make(app, "Oma", f"Oma/{STRANGE}")
    for title in ("", "  ", ".", "..", ".hidden", "a/b", "a\\b", "a:b", "a.", "a\nb", "@eaDir"):
        with pytest.raises(RequestError, match="invalid_name"):
            app.new_folder("Oma", title)
    with pytest.raises(RequestError, match="folder_exists"):
        app.new_folder("", " oma ")
    with pytest.raises(RequestError, match="folder_not_made"):
        app.new_folder("", "x" * 300)
    assert app.library.folders("Oma") == [f"Oma/{STRANGE}"]


# --- Where new scans go to ---------------------------------------------------------------


def test_destination_is_remembered(app):
    make(app, "Oma", f"Oma/{STRANGE}")
    app.scan_to(f"Oma/{STRANGE}")
    assert Service(lambda event: None).destination == f"Oma/{STRANGE}"
    (app.library.folder / "Oma" / STRANGE).rmdir()
    assert Service(lambda event: None).destination == "Oma"


def test_deleted_destination(app):
    """Nobody would look for the scan where the folder was, so the next one is not made at once."""
    make(app, "Oma", "Oma/Album 1")
    app.scan_to("Oma/Album 1")
    (app.library.folder / "Oma" / "Album 1").rmdir()
    with pytest.raises(RequestError, match="folder_gone"):
        app.request(Request("photo"))
    assert app.destination == "Oma" and app.scanner_state()["phase"] == "idle"


def test_scans_keep_their_folder(app):
    """While one runs and another one waits, somebody looks at other folders."""
    make(app, "A", "B")
    app.scan_to("A")
    app.scanner.lay(draw_photo(), 2)
    seen = set()

    def move() -> None:
        app.scan_to("B")
        app.scan_to("")
        seen.add((app.scanner_state()["folder"], app.destination))

    app.scanner.on_line = move
    scan(app, "photo")
    assert seen == {("A", "")}
    app.scanner.on_line = lambda: None
    app.scan_to("B")
    app._set_status("returning")
    app.request(Request("photo"))  # waits for the carriage
    app.scan_to("A")
    assert app.scanner_state()["folder"] == "B"
    queued, app._queued = app._queued, None
    app._set_status("idle")
    app.request(queued, is_waiting=True)
    wait(app)
    names = [list(app.library.photos(folder)) for folder in ("", "A", "B")]
    assert names == [[], ["A/foto-0001"], ["B/foto-0001"]]
    assert app.scanner_state()["folder"] is None


def test_other_browser_window(app):
    """It still shows the folder from before."""
    make(app, "A", "B")
    put(app, "A/foto-0001")
    app.scan_to("B")
    for request in (Request("photo", folder="A"), Request("note", "A/foto-0001")):
        with pytest.raises(RequestError, match="other_folder"):
            app.request(request)
    assert app.scanner_state()["phase"] == "idle"


# --- Nothing crosses over ----------------------------------------------------------------


def test_same_names_in_two_folders(app):
    make(app, "A", "B")
    first, second = draw_photo(), draw_photo(seed=2)
    for folder, photo in (("A", first), ("B", second)):
        app.scan_to(folder)
        app.scanner.lay(photo, 1)
        scan(app, "auto")
        assert list(photos(app)) == [f"{folder}/foto-0001"]
        assert app.photos_state()["last"] == [f"{folder}/foto-0001"]
    app.scanner.lay(first, 182)  # the photo from A is not known here
    scan(app, "auto")
    assert list(photos(app)) == ["B/foto-0001", "B/foto-0002"]
    app.scan_to("A")
    scan(app, "auto")
    assert {name: len(photo["scans"]) for name, photo in photos(app).items()} == {"A/foto-0001": 2}
    assert app.library.photos() == {}
    app._on_button("3")  # a note for the last photo
    wait(app)
    assert [note["file"] for note in state(app)["notes"]] == ["foto-0001-note-1.tif"]
    names = {
        path.relative_to(app.library.folder).as_posix()
        for path in app.library.folder.glob("*/*.tif")
    }
    assert names == {
        *("A/foto-0001.tif", "A/foto-0001-1.tif", "A/foto-0001-2.tif", "A/foto-0001-note-1.tif"),
        *("B/foto-0001.tif", "B/foto-0001-1.tif", "B/foto-0002.tif", "B/foto-0002-1.tif"),
    }


def test_same_names_and_times(app, monkeypatch):
    """What is remembered about a file must not be used for one in another folder."""
    paths = [put(app, f"{folder}/foto-0001-{n}") for folder in "AB" for n in (1, 2)]
    for path in paths:
        os.utime(path, (1, 1))
    asked = []
    monkeypatch.setattr(processing, "align", lambda first, other: asked.append((first, other)))
    for first, other in (paths[:2], paths[2:], paths[:2]):
        app._align((first, first), (other, other))
    assert asked == [tuple(paths[:2]), tuple(paths[2:])]


def test_master_is_finished_in_its_folder(app, monkeypatch):
    make(app, "A", "B")
    put(app, "B/foto-0001")
    app.scan_to("A")
    slow = drawn.SlowFiles(monkeypatch)
    app.scanner.lay(draw_photo(), 2)
    slow.stop()
    app.request(Request("photo"))
    until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state)
    app.scan_to("B")  # its master is not there yet
    slow.gate.set()
    wait(app)
    assert app.photos_state("A")["photos"][0]["master"]["combined_from"] == ["foto-0001-1.tif"]
    assert state(app)["scans"] == [] and app.destination == "B"
    assert app.events[-1]["params"] == {"file": "A/foto-0001.tif"}


def test_stamp_is_read_after_the_change(app):
    for folder in "AB":
        put(app, f"{folder}/foto-0001")
        put(app, f"{folder}/foto-0001-note-1")
        note = {"file": "foto-0001-note-1.tif"}
        app.library.write_sidecar(f"{folder}/foto-0001", {"note_scans": [note]})
    app.scan_to("B")
    answer(app, "A/foto-0001-note-1.tif", "1996-04")
    assert app.photos_state("A")["photos"][0]["taken"] == "1996-04"
    assert state(app)["taken"] == ""
    app.undo(last_undo(app))
    assert app.photos_state("A")["photos"][0]["taken"] == ""


def test_note_belongs_to_a_photo_of_the_folder(app):
    make(app, "Oma")
    for folder in ("", "Oma"):
        app.scan_to(folder)
        app.scanner.lay(draw_photo(), 0)
        scan(app, "photo")
    app.choose_for_note("foto-0001")  # is in another folder than the one for new scans
    assert app.photos_state("")["noted"] == "foto-0001"
    assert app.photos_state("Oma")["noted"] == "Oma/foto-0001"
    app.profile.settings.buttons["scan"] = "note"
    app._on_button("scan")
    wait(app)
    assert [note["file"] for note in state(app)["notes"]] == ["foto-0001-note-1.tif"]
    assert app.photos_state("")["photos"][0]["notes"] == []


def test_undo_in_the_folder_where_it_was(app):
    """Also if there is a photo with the same name in the folder that is open now."""
    before = {
        folder: put(app, f"{folder}/foto-0001", n).read_bytes() for n, folder in enumerate("AB")
    }
    app.scan_to("A")
    app.update_photo("A/foto-0001", note="Oma")
    app.delete_photos(["A/foto-0001"])
    assert photos(app) == {} and list(app.library.photos("B")) == ["B/foto-0001"]
    app.scan_to("B")
    app.undo(last_undo(app))
    assert (app.library.folder / "A" / "foto-0001.tif").read_bytes() == before["A"]
    assert (app.library.folder / "B" / "foto-0001.tif").read_bytes() == before["B"]
    assert app.photos_state("A")["photos"][0]["note"] == "Oma" and state(app)["note"] == ""
    app.delete_photos(["B/foto-0001"])
    put(app, "B/foto-0001")
    app.undo(last_undo(app))
    assert list(photos(app)) == ["B/foto-0001", "B/foto-0002"]
    with pytest.raises(RequestError, match="unknown_photo"):
        app.delete_photos(["A/foto-0001", "B/foto-0001"])


def test_rename_stays_in_the_folder(app):
    put(app, "A/foto-0001")
    put(app, "B/Garden")
    assert app.update_photo("A/foto-0001", "Garden") == "A/Garden"
    put(app, "A/foto-0002")
    with pytest.raises(RequestError, match="name_exists"):
        app.update_photo("A/foto-0002", "Garden")
    with pytest.raises(RequestError, match="invalid_name"):
        app.update_photo("A/foto-0002", "../B/foto-0002")


def test_changes_of_photos_in_folders(app):
    """Deleting a scan and bringing it back, splitting and combining, all below the first folder."""
    make(app, "Oma", "Oma/Album 1")
    app.scan_to("Oma/Album 1")
    name = "Oma/Album 1/foto-0001"
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.scanner.lay(draw_photo(), 91)
    scan(app, "scan", name)
    app.delete_file(name, "foto-0001-1.tif")
    wait(app)  # rotation and crop refer to the scan in the trash
    app.undo(last_undo(app))
    wait(app)
    assert state(app)["master"]["combined_from"] == ["foto-0001-1.tif", "foto-0001-2.tif"]
    app.split(name, "foto-0001-2.tif")
    wait(app)
    assert list(photos(app)) == [name, "Oma/Album 1/foto-0002"]
    app.merge(list(photos(app)))
    wait(app)
    assert [len(photo["scans"]) for photo in photos(app).values()] == [2]
    assert not [event for event in app.events if event["key"] == "job_failed"]
    assert not list(app.library.folder.glob("*.*"))


# --- After a restart ---------------------------------------------------------------------


def test_photos_of_a_scan_are_separated_in_their_folder(app):
    known, new = draw_photo(), draw_photo(seed=7)
    drawn.lay_together(app, (known, 80, 60, 0))
    scan(app, "photo")
    make(app, "Oma")
    app.scan_to("Oma")
    scan(app, "photo")
    drawn.save_together(app, "Oma/foto-0001", (known, 80, 60, 1), (new, 82, 111, 2))
    before, first = files(app, "Oma"), files(app, "")
    app.separate("Oma/foto-0001", "foto-0001-2.tif")
    wait(app)
    shown = {one["name"]: len(one["scans"]) for one in app.photos_state("Oma")["photos"]}
    assert shown == {"Oma/foto-0001": 2, "Oma/foto-0002": 1}
    (message,) = [event for event in app.events if event["key"] == "separated"]
    assert sorted(message["params"]["names"]) == ["Oma/foto-0001", "Oma/foto-0002"]
    app.undo(message["undo"])
    wait(app)
    assert files(app, "Oma") == before and files(app, "") == first


def test_unsaved_scan_goes_to_its_folder(app, monkeypatch):
    make(app, "A", "B")
    app.scan_to("A")
    gate = threading.Event()
    real = images.write

    def write(*args: object) -> None:
        gate.wait(20)
        raise OSError(28, "no space")

    monkeypatch.setattr(images, "write", write)
    app.scanner.lay(draw_photo(), 2)
    app.request(Request("photo"))
    until(lambda: app.scanner_state()["phase"] == "idle", app.scanner_state)
    app.scan_to("B")
    app.scanner.close = lambda: None
    app.close()
    gate.set()
    app._saving.shutdown(wait=True)

    monkeypatch.setattr(images, "write", real)
    again = Service(lambda event: None)
    again._masters.start()
    drawn.connect(again, drawn.LINEAR)
    again._resume()
    wait(again)
    assert again.destination == "B" and photos(again) == {}
    (photo,) = again.photos_state("A")["photos"]
    assert photo["master"]["combined_from"] == ["foto-0001-1.tif"]
    again._masters.close()


def test_trash_of_all_folders_is_cleaned(app):
    for name in ("A/old", "A/new", "B/old", "other"):
        put(app, name)
    for name in ("A/old", "B/old", "A/new"):
        app.delete_photos([name])
    long_ago = (datetime.now() - timedelta(days=8)).strftime("%Y%m%d-%H%M%S-%f")
    for folder in "AB":
        trash = app.library.folder / folder / ".trash"
        min(trash.iterdir()).rename(trash / long_ago)
    (app.library.folder / "B" / ".trash" / "not from the app").mkdir()
    again = Service(lambda event: None)
    again._clean_trash()
    assert [path.name for path in app.library.folder.glob("*/.trash/*/*.tif")] == ["new.tif"]
    assert (app.library.folder / "B" / ".trash" / "not from the app").is_dir()
    assert Service(lambda event: None)._folders.with_trash == ["A"]


# --- For the browser ---------------------------------------------------------------------


@pytest.fixture
def web(app, monkeypatch):
    module = importlib.import_module("photo_scanner.app")
    app.emit = module.events.emit
    app.start = lambda: None  # it would look for scanners
    app.scanner.set_app_is_open = lambda is_open: None
    app.scanner.close = lambda: None
    monkeypatch.setattr(module, "service", app)
    with TestClient(module.app) as client:
        yield client


def test_pictures_have_their_folder_in_the_address(app, web):
    for n, folder in enumerate(("", "A/", f"{STRANGE}/")):
        put(app, f"{folder}foto-0001", 100 * n)
    answers = [
        web.get(f"/api/files/{folder}foto-0001.tif/full.jpg")
        for folder in ("", "A%2F", "Omas%20Fotos%20%26%20K%C3%A4se%20%231%20100%25/")
    ]
    assert [answer.status_code for answer in answers] == [200] * 3
    shown = [cv2.imdecode(np.frombuffer(answer.content, np.uint8), 1) for answer in answers]
    assert [picture.shape for picture in shown] == [(9, 9, 3)] * 3
    assert [picture.mean() for picture in shown] == pytest.approx([0, 100, 200], abs=2)
    for path in ("..%2F..%2Fsecret.tif", "A%2F..%2Ffoto-0001.tif", ".trash/x.tif", "A"):
        assert web.get(f"/api/files/{path}").status_code == 404
    answer = web.get("/api/download", params={"name": ["A/foto-0001", "A/x"]})
    assert "filename*=UTF-8''A.zip" in answer.headers["content-disposition"]


def test_every_window_gets_its_folder(app, web):
    put(app, "A/foto-0001")
    make(app, "B")

    def photos_of(socket) -> dict:
        while (event := soon(socket.receive_json))["type"] != "photos":
            pass
        assert socket is first or event["folder"] == "A"
        return event

    with (
        web.websocket_connect("/api/events") as first,
        web.websocket_connect("/api/events?folder=A") as other,
    ):
        assert photos_of(first)["folders"] == ["A", "B"]
        assert [photo["name"] for photo in photos_of(other)["photos"]] == ["A/foto-0001"]
        first.send_text("B")
        while photos_of(first)["folder"] != "B":
            pass
        assert web.patch("/api/photos/A%2Ffoto-0001", json={"note": "Oma"}).status_code == 200
        while photos_of(other)["photos"][0]["note"] != "Oma":
            pass
        assert web.put("/api/folder", json={"folder": "A"}).status_code == 204
        made = web.post("/api/folders", json={"folder": "A", "name": "Album 1"})
        assert made.json() == {"folder": "A/Album 1"}
        (app.library.folder / "B").rmdir()
        while (state := photos_of(first))["nearest"] == "B":
            pass
        assert (state["folder"], state["nearest"]) == ("B", "")


def test_settings_do_not_move_the_first_folder(app, web):
    settings_now = app.settings.model_dump()
    assert web.put("/api/settings", json={**settings_now, "folder": "Oma"}).status_code == 200
    assert app.library.folder == settings.PHOTOS_DIR and app.settings.folder == ""
