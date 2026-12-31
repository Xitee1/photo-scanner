"""What nobody expects: the app never erases a file then, and nothing stays busy."""

import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from photo_scanner import changes, images, service, settings
from photo_scanner.backs import Reading
from photo_scanner.changes import Changes
from photo_scanner.library import Library
from photo_scanner.service import Request, RequestError, Service
from tests import test_service as drawn
from tests.conftest import until
from tests.test_safety import (
    fail,
    late,  # noqa: F401  a fixture
    picture,
    raws,
    restart,
    scan_while_recognising,
    separated,
    taken,  # noqa: F401  a fixture
    told,
    two_photos,
)
from tests.test_service import (
    draw_photo,
    files,
    in_trash,
    last_undo,
    lay_together,
    photos,
    save_together,
    scan,
    state,
    wait,
)

app = drawn.app  # the fixture


def everything(app: Service) -> list[bytes]:
    """The contents of all files, also of those in the trash."""
    return [path.read_bytes() for path in app.library.folder.rglob("*") if path.is_file()]


def one_photo(app: Service, *, seed: int = 1) -> None:
    app.scanner.lay(draw_photo(seed=seed), 0)
    scan(app, "photo")


# --- At the start -------------------------------------------------------------------------


def test_scan_is_kept_until_the_last_change_is_clear(app, monkeypatch, taken):  # noqa: F811
    """Its files are there already, but they will be taken back."""
    app._masters.close()
    real, rename = Changes.settle, changes.Path.rename

    class Cut(BaseException):
        pass

    def cut(path: Path, target: Path) -> Path:
        if path.name == "begun.json":
            raise Cut
        return rename(path, target)

    monkeypatch.setattr(changes.Path, "rename", cut)
    app.scanner.lay(draw_photo(), 0)
    app.request(Request("photo"))
    until(lambda: raws(app) and app.scanner_state()["phase"] == "idle")
    app._saving.submit(lambda: None).result()
    monkeypatch.setattr(changes.Path, "rename", rename)

    def unreadable(self: Changes) -> str:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(Changes, "settle", unreadable)
    app.scanner.close = lambda: None
    again = Service(lambda event: None)
    again.events = []
    drawn.connect(again, drawn.LINEAR)
    again._masters.start()
    shelf = settings.CONFIG_DIR / "unsaved"
    assert not again.open_library() and len(list(shelf.glob("*.npy"))) == 1
    with pytest.raises(OSError):
        again.request(Request("photo"))
    with pytest.raises(OSError):
        again.try_again()
    assert len(list(shelf.glob("*.npy"))) == 1
    monkeypatch.setattr(Changes, "settle", real)
    again.try_again()
    wait(again)
    assert raws(again) == taken and not list(shelf.glob("*.npy"))
    again._masters.close()


def test_drive_is_gone_while_the_folder_is_opened(app, monkeypatch, taken):  # noqa: F811
    failing = fail(monkeypatch)
    one_photo(app)
    failing.clear()

    def gone(self: Service) -> None:
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patch:
        patch.setattr(Service, "_finish_renaming", gone)
        again = restart(app)
        assert not again.is_open and raws(again) == []
    again.try_again()
    wait(again)
    assert raws(again) == taken


def test_master_follows_when_its_album_is_there_again(app, monkeypatch):
    app.new_folder("", "Oma")
    app.scan_to("Oma")
    one_photo(app)
    failing = fail(monkeypatch)
    before = (app.library.folder / "Oma" / "foto-0001.tif").read_bytes()
    app.turn("Oma/foto-0001", 90)
    wait(app)
    failing.clear()
    folder, away = app.library.folder / "Oma", app.library.folder / "away"
    folder.rename(away)
    again = restart(app)
    away.rename(folder)
    again.try_again()
    wait(again)
    assert (folder / "foto-0001.tif").read_bytes() != before
    assert not again._halted and not again._unfinished


# --- Pictures with the same name ----------------------------------------------------------


def test_two_pictures_with_the_same_name(app):
    for number, name in enumerate(("Garden.tif", "Garden.tiff", "Garden-1.tif")):
        picture(app, name, number + 1)
    before = files(app)
    for change in (
        lambda: app.turn("Garden", 90),
        lambda: app.update_photo("Garden", note="Oma"),
        lambda: app.update_photo("Garden", "House"),
        lambda: app.delete_photos(["Garden"]),
        lambda: app.split("Garden", "Garden-1.tif"),
    ):
        with pytest.raises(RequestError, match="ambiguous"):
            change()
    app._ask_rebuild("Garden")  # also if it was asked for before
    wait(app)
    assert files(app) == before and "ambiguous" in told(app)
    app.events.clear()
    app.try_again()
    wait(app)
    assert not app.events  # it is told once


@pytest.mark.parametrize("title", ["Garden-note", "Garden-5"])
def test_name_would_make_it_a_part_of_another_photo(app, title):
    for name in ("Garden.tif", "House.tif", "House-1.tif", "Oma/Garden-note.tif"):
        picture(app, name, len(name))
    picture(app, "Oma/Garden-note-1.tif", 3)
    with pytest.raises(RequestError, match="name_exists"):
        app.update_photo("House", title)
    app.move(["Oma/Garden-note"], "")
    assert len(photos(app)) == 3 and all(not one["notes"] for one in photos(app).values())


def test_there_are_no_more_numbers(app):
    picture(app, "Garden.tif", 1)
    picture(app, "Garden-999.tif", 2)
    picture(app, "Garden-note-999.tif", 3)
    before = files(app)
    for kind in ("scan", "note"):
        with pytest.raises(RequestError, match="too_many"):  # and not after the scan
            app.request(Request(kind, "Garden"))
    assert files(app) == before and not app._late()


def test_photo_with_all_numbers_gets_no_scan_of_its_own_accord(app):
    one_photo(app)
    folder = app.library.folder
    (folder / "foto-0001-1.tif").rename(folder / "foto-0001-999.tif")
    data = app.library.read_sidecar(app.library.photo("foto-0001"))
    data["scans"][0]["file"] = "foto-0001-999.tif"
    data["master"]["combined_from"] = ["foto-0001-999.tif"]
    app.library.write_sidecar("foto-0001", data)
    scan(app, "auto")
    assert {name: len(photo["scans"]) for name, photo in photos(app).items()} == {
        "foto-0001": 1,
        "foto-0002": 1,
    }
    assert not app._late()


def test_a_scan_waits_for_a_folder_that_is_gone(app, monkeypatch, taken):  # noqa: F811
    """It can be saved in another one, nobody has to wait until it is tried again."""
    app.new_folder("", "Oma")
    app.scan_to("Oma")
    app.scanner.lay(draw_photo(), 0)
    failing = fail(monkeypatch, "Oma/")
    scan(app, "photo")
    assert "not_saved" in told(app)
    (app.library.folder / "Oma").rename(app.library.folder / "Opa")
    failing.clear()
    app.try_again()
    warnings = [one["key"] for one in app.scanner_state()["troubles"]]
    assert "scan_waits" in warnings and "not_saved" not in warnings
    app.save_here("Oma", "Opa")
    wait(app)
    assert raws(app, "Opa") == taken
    assert not app.scanner_state()["troubles"]


def test_scanner_listens_again_if_a_waiting_scan_cannot_begin(app, monkeypatch):
    app.scanner.lay(draw_photo(), 0)
    ended, begin = [], app._run

    def broken(request: Request, *, is_waiting: bool) -> None:
        raise OSError(5, "Input/output error")

    def run(request: Request) -> None:
        app._queued = Request("photo")  # a button was pressed while the carriage moved back
        monkeypatch.setattr(app, "request", broken)
        begin(request)

    monkeypatch.setattr(app, "_run", run)
    monkeypatch.setattr(app.scanner, "scans_ended", lambda: ended.append(True))
    scan(app, "photo")
    assert ended and "folder_not_read" in told(app)
    assert app.scanner_state()["phase"] == "idle"


def test_drive_does_not_know_small_and_capital_letters(app, monkeypatch):
    picture(app, "Garden.tif", 1)
    real = changes.is_there
    monkeypatch.setattr(changes, "is_there", lambda path: real(path) or path.name == "garden.tif")
    before = files(app)
    with pytest.raises(RequestError, match="name_exists"):
        app.update_photo("Garden", "garden")
    assert files(app) == before


def test_sidecar_keeps_its_name(app):
    one_photo(app)
    folder = app.library.folder
    (folder / "foto-0001.tif.xmp").rename(folder / "foto-0001.tif.XMP")
    app.update_photo("foto-0001", note="Oma")
    assert [path.name for path in folder.glob("*.[xX]*")] == ["foto-0001.tif.XMP"]
    assert state(app)["note"] == "Oma"


# --- Files of others ----------------------------------------------------------------------


def test_undo_leaves_a_note_of_somebody_else(app):
    _, original = separated(app)
    note = picture(app, "foto-0002-note-1.tif", 99).read_bytes()
    app.undo(last_undo(app))
    wait(app)
    assert files(app)["foto-0002-note-1.tif"] == note and original in files(app).values()


def test_scan_was_replaced_while_it_is_separated(app, monkeypatch):
    known, new = draw_photo(), draw_photo(seed=7)
    lay_together(app, (known, 80, 60, 0))
    scan(app, "photo")
    save_together(app, "foto-0001", (known, 80, 60, 1), (new, 82, 111, 2))
    path, real = app.library.folder / "foto-0001-2.tif", Service._assign

    def replace_and_assign(self: Service, *args: object) -> None:
        real(self, *args)
        images.write(path, new, (300, 300), "tiff")

    monkeypatch.setattr(Service, "_assign", replace_and_assign)
    before = len(files(app))
    app.separate("foto-0001", path.name)
    with pytest.raises(RequestError, match="photo_busy"):
        app.request(Request("scan", "foto-0001"))
    wait(app)
    assert np.array_equal(images.read(path), new)
    assert len(files(app)) == before and "changed_meanwhile" in told(app)
    assert not state(app)["busy"]


def test_undo_of_separating_erases_nothing(app):
    separated(app)
    parts = set(files(app).values())
    app.undo(last_undo(app))
    wait(app)
    kept = everything(app)
    scans = [one for name, one in files(app).items() if "-" in name.removeprefix("foto-")]
    assert len(photos(app)) == 1 and len(scans) == 2
    assert sum(one in kept for one in parts) >= len(parts) - 2  # masters can be made again


def test_scan_was_replaced_while_the_master_is_made(app, monkeypatch):
    one_photo(app)
    other = images.read(app.library.folder / "foto-0001-1.tif")[:, ::-1].copy()
    scans = drawn.SlowFiles(monkeypatch)
    scans.stop()
    app.turn("foto-0001", 90)
    assert scans.waits.wait(20)
    images.write(app.library.folder / "foto-0001-1.tif", other, (300, 300), "tiff")
    scans.gate.set()
    wait(app)
    now = images.read(app.library.folder / "foto-0001-1.tif")
    turned = [np.rot90(other, quarter) for quarter in range(4)]
    assert any(np.array_equal(now, one) for one in turned)


def test_other_file_in_the_trash_is_not_erased(app, monkeypatch):
    picture(app, "a.tif", 1)
    app.delete_photos(["a"])
    (path,) = (app.library.folder / ".trash").rglob("a.tif")
    content = bytes(reversed(path.read_bytes()))
    path.write_bytes(content)
    os.utime(path, ns=(0, 10**18))
    monkeypatch.setattr("photo_scanner.trash.DAYS", -1)
    app._clean_trash()
    assert path.read_bytes() == content
    app.erase(in_trash(app))
    assert path.read_bytes() == content
    app.undo(app.trash_state("")[0]["key"])  # it is still shown
    assert files(app)["a.tif"] == content


def test_turning_a_picture_of_somebody_else(app):
    original = picture(app, "a.tif", 7).read_bytes()
    app.turn("a", 90)
    wait(app)
    assert files(app)["a.tif"] != original and original in everything(app)


def test_turning_a_note_of_somebody_else(app):
    picture(app, "a.tif", 7)
    original = picture(app, "a-note-1.tif", 8).read_bytes()
    app.turn("a", 90, "a-note-1.tif")
    wait(app)
    assert files(app)["a-note-1.tif"] != original and original in everything(app)


@pytest.mark.parametrize("file", ["../secret.tif", ".trash/../../secret.tif", "link.tif"])
def test_reference_leads_nowhere_else(app, tmp_path, file):
    one_photo(app)
    folder = app.library.folder
    secret = tmp_path / "secret.tif"
    images.write(secret, np.zeros((9, 9, 3), np.uint8), None, "tiff")
    (folder / "link.tif").symlink_to(secret)
    assert app._path_of_first(folder, file) is None
    assert app._path_of_first(folder, "foto-0001-1.tif")


def test_album_became_a_link(app, monkeypatch, tmp_path, taken):  # noqa: F811
    app.new_folder("", "Oma")
    app.scan_to("Oma")
    outside, folder = tmp_path / "outside", app.library.folder / "Oma"
    outside.mkdir()

    def swap() -> None:
        if not folder.is_symlink():
            folder.rmdir()
            folder.symlink_to(outside)

    app.scanner.on_line = swap
    one_photo(app)
    assert not list(outside.iterdir()) and "scan_waits" in told(app)
    app.new_folder("", "Opa")
    app.save_here("Oma", "Opa")
    wait(app)
    assert raws(app, "Opa") == taken and not app._late() and "scan_waits" not in told(app)


# --- New scans ----------------------------------------------------------------------------


def test_replacement_keeps_its_target(app, monkeypatch, taken):  # noqa: F811
    one_photo(app)
    failing = fail(monkeypatch)
    app.scanner.lay(draw_photo(), 3)
    app.request(Request("scan", "foto-0001", replace=True))
    wait(app)
    failing.clear()
    app.scanner.lay(draw_photo(), 6)
    scan(app, "scan", "foto-0001")
    again = restart(app)
    assert sorted(raws(again)) == sorted(taken[1:])  # the first one was meant
    details = [again.library.trash.details(key) for key in again.library.trash.keys("")]
    assert "foto-0001-1.tif" in [one.get("scan") for one in details]


def test_no_scan_while_one_is_not_safe(app, monkeypatch):
    gate, write = threading.Event(), images.write
    monkeypatch.setattr(images, "write", lambda *args: gate.wait(30) and write(*args))

    def full(scan: object) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(app._shelf, "put", full)
        app.scanner.lay(draw_photo(), 0)
        app.request(Request("photo"))
        until(lambda: app._unsaved and app.scanner_state()["phase"] == "idle")
        assert not app._late()  # it is still being saved
        with pytest.raises(RequestError, match="not_safe"):
            app.request(Request("photo"))
    gate.set()
    wait(app)
    app.scanner.lay(draw_photo(), 90)
    app.request(Request("photo"))
    wait(app)
    assert len(raws(app)) == 2


def test_assignment_is_written_down_later(app, monkeypatch):
    failing = fail(monkeypatch)
    one_photo(app)
    (waiting,) = app._late()
    waiting.is_noted = False
    record = settings.CONFIG_DIR / "unsaved" / f"{waiting.version}.json"
    record.write_text("{}")
    failing.append("still")
    app.try_again()
    assert waiting.is_noted and json.loads(record.read_text())["photo"] == "foto-0001"


def test_scan_from_an_earlier_version(app, monkeypatch, taken):  # noqa: F811
    failing = fail(monkeypatch)
    one_photo(app)
    (record,) = (settings.CONFIG_DIR / "unsaved").glob("[!.]*.json")
    old = {"replace": True, "replaced": None, "others": [["2026-01-01", "[1, 2]"]]}
    record.write_text(json.dumps(json.loads(record.read_text()) | old))
    failing.clear()
    assert raws(restart(app)) == taken


def test_clock_was_set_back(app, monkeypatch, late):  # noqa: F811
    one_photo(app)
    monkeypatch.setattr(service, "_now", lambda: "2001-01-01 00:00:00")
    monkeypatch.setattr(time, "time_ns", lambda: 1)
    scan_while_recognising(app, 7)
    assert app._find_last(Request("note")).after  # not to the first one
    late.set()
    wait(app)
    assert app.photos_state()["last"] == ["foto-0002"]
    assert app._find_last(Request("scan", replace=True)).photo == "foto-0002"


def test_nobody_knows_the_last_photo_after_a_restart(app):
    known, new = draw_photo(), draw_photo(seed=7)
    drawn.lay_together(app, (known, 40, 60, 0), (new, 140, 160, 0))
    scan(app, "photo")
    assert len(photos(app)) == 2
    assert app._find_last(Request("scan", replace=True)).photo
    again = restart(app)
    with pytest.raises(RequestError, match="which_photo"):
        again._find_last(Request("scan", replace=True))
    assert again._find_last(Request("scan")).photo


def test_choice_for_a_note_stays_in_its_album(app):
    for name in ("Oma/a.tif", "Oma/b.tif", "Opa/c.tif"):
        picture(app, name, len(name))
    app.choose_for_note("Oma/a")
    app.choose_for_note("Opa/c")
    app.scan_to("Opa")
    app.choose_for_note(None, "Oma")  # from a window that shows this one
    assert app._noted == {"Opa": "Opa/c"}
    app.choose_for_note("Oma/a")
    app.move(["Oma/a"], "Opa")
    assert app._noted == {"Opa": "Opa/c"}


# --- Nothing stays busy -------------------------------------------------------------------


def test_photo_is_free_after_an_error_of_the_drive(app, monkeypatch):
    one_photo(app)
    real, failing = Library.saved_scans, ["all"]

    def saved_scans(self: Library, name: str) -> dict:
        if failing and threading.current_thread().name.startswith("master"):
            failing.append(name)
            raise OSError(5, "Input/output error")
        return real(self, name)

    names = {thread.name for thread in threading.enumerate()}
    assert any(name.startswith("master") for name in names), names
    monkeypatch.setattr(Library, "saved_scans", saved_scans)
    before = files(app)["foto-0001.tif"]
    app.turn("foto-0001", 90)
    until(lambda: not app.is_working)
    assert len(failing) == 2 and not state(app)["busy"]
    failing.clear()
    app.try_again()
    wait(app)
    assert files(app)["foto-0001.tif"] != before


def test_separating_cannot_begin(app, monkeypatch):
    one_photo(app)

    def broken(path: Path) -> tuple:
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patch:
        patch.setattr(images, "read_shape", broken)
        with pytest.raises(OSError):
            app.separate("foto-0001", "foto-0001-1.tif")
    with monkeypatch.context() as patch:
        patch.setattr(service, "all_memory", lambda: 1)
        with pytest.raises(RequestError, match="too_large"):
            app.separate("foto-0001", "foto-0001-1.tif")
    assert not state(app)["busy"] and not app._separations


# --- Notes and dates ----------------------------------------------------------------------


def test_no_date_for_another_note_with_the_same_name(app):
    path = picture(app, "a-note-1.tif")
    picture(app, "a.tif", 1)
    app.library.write_sidecar("a", {"note_scans": [{"file": path.name, "capture": "new"}]})
    app._being_read["mark"] = path, "old"
    app._on_back("mark", Reading(["1996-04"], True))
    assert state(app)["taken"] == ""


def test_merging_loses_no_date(app):
    two_photos(app)
    first = app.library.photo("foto-0001")
    data = app.library.read_sidecar(first) | {"taken": "1996-04", "stamped": "1996-04"}
    app.library.write_sidecar("foto-0001", data)
    app.update_photo("foto-0002", taken="1965")
    app.update_photo("foto-0002", taken="1970")  # in another window
    with pytest.raises(RequestError, match="changed_meanwhile"):
        app.merge(["foto-0001", "foto-0002"], "1965")
    app.merge(["foto-0001", "foto-0002"], "1970")
    wait(app)
    assert state(app)["taken"] == "1970"
    kept = [path.read_text() for path in (app.library.folder / ".trash").rglob("*.xmp")]
    assert any("1996-04" in text for text in kept) and any("1970" in text for text in kept)


# --- Names and empty folders --------------------------------------------------------------


def test_long_names(app):
    app.settings.prefix = "ä" * 100
    one_photo(app)
    (name,) = photos(app)
    assert len(name.encode()) == 205 and state(app)["master"]
    scan(app, "note", name)
    app.update_photo(name, note="Oma")
    with pytest.raises(RequestError, match="invalid_name"):
        app.update_photo(name, "ä" * 125)


def test_empty_album_can_be_deleted(app):
    picture(app, "Oma/a.tif")
    app.delete_photos(["Oma/a"])
    assert not app.photos_state("Oma")["empty"]
    app.erase(in_trash(app, "Oma"))
    assert app.photos_state("Oma")["empty"]
    (app.library.folder / "Oma" / ".trash").mkdir(exist_ok=True)  # from an earlier version
    assert app.photos_state("Oma")["empty"]
    app.delete_folder("Oma")
    assert not (app.library.folder / "Oma").exists()
