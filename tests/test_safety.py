"""Nothing that was scanned may get lost, whatever fails and whoever else changes files."""

import json
import signal
import threading
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from photo_scanner import changes, images, settings, sidecar
from photo_scanner.backs import Reading
from photo_scanner.service import Request, RequestError, Service
from tests import test_service as drawn
from tests.conftest import until
from tests.test_service import (
    LINEAR,
    SlowFiles,
    connect,
    deleted,
    draw_photo,
    files,
    last_undo,
    lay_together,
    photos,
    save_together,
    scan,
    state,
    wait,
)

app = drawn.app  # the fixture
FULL = OSError(28, "No space left on device")


@pytest.fixture(autouse=True)
def in_time() -> Iterator[None]:
    """A job that never ends must not stop all the other tests."""

    def stop(*args: object) -> None:
        raise TimeoutError("the test takes too long")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(400)
    yield
    signal.alarm(0)


def picture(app: Service, name: str, value: int = 0) -> Path:
    """A picture from somewhere else."""
    path = app.library.folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    file_format = "png" if path.suffix == ".png" else "tiff"
    images.write(path, np.full((9, 9, 3), value, np.uint8), None, file_format)
    return path


def restart(app: Service) -> Service:
    """The app is started again on the same folders."""
    app.scanner.close = lambda: None
    app.close()
    for jobs in (app._saving, app._notes, app._recognising):
        jobs.shutdown(wait=True)
    again = Service(
        lambda event: again.events.append(event) if event["type"] == "message" else None
    )
    again.events = []
    connect(again, LINEAR)
    again._masters.start()
    again.open_library()
    wait(again)
    return again


def told(app: Service) -> list[str]:
    lasting = [trouble["key"] for trouble in app.scanner_state()["troubles"]]
    return [event["key"] for event in app.events] + lasting


def raws(app: Service, folder: str = "") -> list[bytes]:
    """The contents of all scans in a folder, whatever they are called and however they lie."""
    paths = (app.library.folder / folder).iterdir()
    return [
        np.sort(images.read(path), axis=None).tobytes()
        for path in sorted(paths)
        if path.is_file() and "-" in path.stem.removeprefix("foto-") and path.suffix == ".tif"
    ]


def pixels(image: np.ndarray) -> bytes:
    return np.sort(np.asarray(image), axis=None).tobytes()


@pytest.fixture
def taken(app, monkeypatch) -> list[bytes]:
    """The pixels of every scan as the scanner has sent them."""
    found, take = [], Service._take

    def remember(self, request, image, *others, **options):
        found.append(pixels(image))
        take(self, request, image, *others, **options)

    monkeypatch.setattr(Service, "_take", remember)
    return found


def fail(monkeypatch, *names: str) -> list[str]:
    """Pictures are not written as long as there is something in the list that is returned."""
    failing, write = list(names) or ["all"], images.write

    def write_or_fail(path, *others):
        if failing:
            raise FULL
        write(path, *others)

    monkeypatch.setattr(images, "write", write_or_fail)
    return failing


# --- 1. Saving ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["scan", "note"])
def test_scan_that_was_saved_later_overwrites_nothing(app, monkeypatch, taken, kind):
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    failing = fail(monkeypatch)
    app.scanner.lay(draw_photo(), 93)
    scan(app, kind, "foto-0001")
    assert "not_saved" in told(app)
    failing.clear()
    app.scanner.lay(draw_photo(), 186)
    scan(app, kind, "foto-0001")
    saved = files(app)
    again = restart(app)
    photo = state(again)
    assert len(photo["scans"]) + len(photo["notes"]) == 3
    if kind == "scan":
        assert sorted(raws(again)) == sorted(taken)
    else:  # these are straightened, so only the one that was there before can be compared
        assert saved["foto-0001-note-2.tif"] in files(again).values()


# --- 2. Undo ------------------------------------------------------------------------------


def separated(app: Service) -> tuple[Path, bytes]:
    known, new = draw_photo(), draw_photo(seed=7)
    lay_together(app, (known, 80, 60, 0))
    scan(app, "photo")
    save_together(app, "foto-0001", (known, 80, 60, 1), (new, 82, 111, 2))
    path = app.library.folder / "foto-0001-2.tif"
    original = path.read_bytes()
    app.separate("foto-0001", path.name)
    wait(app)
    assert "separated" in told(app)
    return path, original


def test_undo_from_two_windows(app):
    path, original = separated(app)
    key, results = last_undo(app), []

    def undo() -> None:
        try:
            app.undo(key)
            results.append("restored")
        except RequestError as error:
            results.append(error.key)

    windows = [threading.Thread(target=undo) for _ in range(2)]
    with app._lock:
        for window in windows:
            window.start()
    for window in windows:
        window.join()
    wait(app)
    assert sorted(results) == ["cannot_undo", "restored"]
    assert path.read_bytes() == original


def test_undo_leaves_the_files_of_others(app):
    path, original = separated(app)
    picture(app, path.name, 99)
    others = path.read_bytes()
    app.undo(last_undo(app))
    wait(app)
    assert {original, others} <= set(files(app).values())


# --- 3. Renaming --------------------------------------------------------------------------


@pytest.mark.parametrize("title", ["Garden-1", "Garden-note-1", "Garden", "garden", "Garden-7"])
def test_new_name_must_be_free(app, title):
    for name in ("Garden.tif", "Garden-1.tif", "Garden-note-1.tif", "House.tif"):
        picture(app, name, len(name))
    before = files(app)
    with pytest.raises(RequestError, match="name_exists"):
        app.update_photo("House", title)
    assert files(app) == before


def test_another_case_takes_everything_along(app):
    picture(app, "Garden.tif", 1)
    app.update_photo("Garden", None, "Oma", "1965", ["Ulla"])
    app.update_photo("Garden", "garden")
    assert set(files(app)) == {"garden.tif", "garden.tif.xmp"}
    photo = photos(app)["garden"]
    assert (photo["note"], photo["taken"], photo["tags"]) == ("Oma", "1965", ["Ulla"])


def test_renaming_fails(app, monkeypatch):
    for name in ("House.tif", "House-1.tif", "House-2.tif"):
        picture(app, name, len(name))
    app.update_photo("House", note="Oma")
    before, rename = files(app), changes.rename

    def fail_at_the_second(path: Path, new: Path) -> None:
        if path.name == "House-2.tif":
            raise FULL
        rename(path, new)

    monkeypatch.setattr(changes, "rename", fail_at_the_second)
    with pytest.raises(OSError):
        app.update_photo("House", "Garden")
    assert files(app) == before


# --- 4. Pictures from somewhere else ------------------------------------------------------


@pytest.mark.parametrize("name", ["Garden.tif", "Garden.png"])
def test_picture_without_scans_gets_none(app, name):
    before = picture(app, name).read_bytes()
    app.scanner.lay(draw_photo(), 0)
    with pytest.raises(RequestError):
        app.request(Request("scan", "Garden"))
    wait(app)
    assert files(app) == {name: before}


def test_master_from_somewhere_else_is_kept(app):
    """The app has not made it, so it is not simply replaced by one that is made from the scans."""
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    folder = app.library.folder
    (folder / "foto-0001-1.tif").rename(folder / "Garden-1.tif")
    (folder / "foto-0001.tif").unlink()
    (folder / "foto-0001.tif.xmp").unlink()
    original = picture(app, "Garden.tif", 7).read_bytes()
    app.turn("Garden", 90)
    wait(app)
    assert state(app)["master"]["combined_from"] == ["Garden-1.tif"]
    kept = [path.read_bytes() for path in (folder / ".trash").rglob("*.tif")]
    assert original in kept


# --- 5. The last photo --------------------------------------------------------------------


@pytest.fixture
def late(app, monkeypatch) -> threading.Event:
    """Recognising takes until the event is set."""
    gate, find = threading.Event(), app._find_same

    def find_late(*args: object) -> str | None:
        assert gate.wait(20)
        return find(*args)

    monkeypatch.setattr(app, "_find_same", find_late)
    return gate


def scan_while_recognising(app: Service, seed: int) -> None:
    app.scanner.lay(draw_photo(seed=seed), 0)
    app.request(Request("auto"))
    until(lambda: app.scanner_state()["phase"] == "idle")


@pytest.mark.parametrize("action", ["note", "scan", "replace"])
def test_button_means_the_photo_that_is_not_recognised_yet(app, late, action):
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    before = files(app)["foto-0001-1.tif"]
    scan_while_recognising(app, 7)
    buttons = {"1": action}
    app.update_scanner_settings(app.profile.settings.model_copy(update={"buttons": buttons}))
    app._on_button("1")
    assert app.photos_state()["noted"] is None  # the browser shows the new one
    until(lambda: app.scanner_state()["phase"] == "idle")
    late.set()
    wait(app)
    found = {name: (len(p["scans"]), len(p["notes"])) for name, p in photos(app).items()}
    new = {"note": (1, 1), "scan": (2, 0), "replace": (1, 0)}[action]
    assert found == {"foto-0001": (1, 0), "foto-0002": new}
    assert files(app)["foto-0001-1.tif"] == before


def test_replaced_scan_is_in_the_trash(app, taken):
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    app.scanner.lay(draw_photo(), 4)
    app.request(Request("scan", "foto-0001", replace=True))
    wait(app)
    assert len(state(app)["scans"]) == 1 and raws(app) == [taken[1]]
    app.undo(deleted(app)[0]["key"])
    wait(app)
    assert sorted(raws(app)) == sorted(taken)


@pytest.mark.parametrize("suffix", ["tiff", "png"])
def test_scan_is_not_replaced_before_the_new_one_is_there(app, monkeypatch, suffix):
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    before = files(app)["foto-0001-1.tif"]
    app.update_settings(app.settings.model_copy(update={"file_format": suffix}))
    fail(monkeypatch)
    app.request(Request("scan", "foto-0001", replace=True))
    wait(app)
    assert files(app)["foto-0001-1.tif"] == before
    entry = app.library.read_sidecar(app.library.photo("foto-0001"))["scans"]
    assert [one["file"] for one in entry] == ["foto-0001-1.tif"]


# --- 7. Copies on the computer ------------------------------------------------------------


def test_says_only_that_a_scan_is_safe_if_it_is(app, monkeypatch, taken):
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    failing, put = fail(monkeypatch), app._shelf.put

    def put_or_fail(scan: object) -> None:
        if failing:
            raise FULL
        put(scan)

    monkeypatch.setattr(app._shelf, "put", put_or_fail)
    app.scanner.lay(draw_photo(), 93)
    scan(app, "scan", "foto-0001")
    assert "not_saved" not in told(app) and "not_safe" in told(app)
    with pytest.raises(RequestError, match="not_safe"):  # another one would be in danger as well
        app.request(Request("photo"))
    failing.clear()
    app.try_again()
    wait(app)
    assert sorted(raws(app)) == sorted(taken)


def test_copy_is_never_half_written(app, monkeypatch):
    app.scanner.lay(draw_photo(), 0)
    fail(monkeypatch)
    write = Path.write_text

    def cut_off(path: Path, text: str, **options: object) -> int:
        if path.parent.name == "unsaved" and any(path.parent.glob("*.json")):
            write(path, text[:20], **options)
            raise FULL
        return write(path, text, **options)

    monkeypatch.setattr(Path, "write_text", cut_off)
    scan(app, "photo")
    (record,) = (settings.CONFIG_DIR / "unsaved").glob("*.json")
    assert json.loads(record.read_text())["kind"] == "photo"


def test_every_copy_is_tried(app, monkeypatch, taken):
    failing = fail(monkeypatch)
    for seed in (1, 7):
        app.scanner.lay(draw_photo(seed=seed), 0)
        scan(app, "photo")
    first, _ = sorted((settings.CONFIG_DIR / "unsaved").glob("*.npy"))
    first.write_bytes(b"broken")
    failing.clear()
    again = restart(app)
    assert taken[1] in raws(again)


def test_note_stays_a_note_after_a_crash(app, monkeypatch, late):
    """The app ends before it is clear which photo the note belongs to."""
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    scan_while_recognising(app, 7)
    app.update_scanner_settings(app.profile.settings.model_copy(update={"buttons": {"1": "note"}}))
    app._on_button("1")
    until(lambda: app.scanner_state()["phase"] == "idle")
    again = Service(lambda event: None)
    connect(again, LINEAR)
    again._masters.start()
    again.open_library()
    wait(again)
    late.set()
    assert [len(one["notes"]) for one in photos(again).values()] == [0, 1]
    again._masters.close()


def test_time_cannot_be_written(app, monkeypatch, taken):
    def learn(*args: object) -> None:
        raise FULL

    monkeypatch.setattr(app.profile.times, "learn", learn)
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    assert raws(app) == taken and len(taken) == 1


# --- 8. Notes -----------------------------------------------------------------------------


def test_note_comes_back_while_a_new_one_is_saved(app, monkeypatch):
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    scan(app, "note", "foto-0001")
    old = files(app)["foto-0001-note-1.tif"]
    app.delete_file("foto-0001", "foto-0001-note-1.tif")
    gate, write = threading.Event(), images.write
    monkeypatch.setattr(images, "write", lambda *args: gate.wait(20) and write(*args))
    app.scanner.lay(draw_photo(), 3)
    app.request(Request("note", "foto-0001"))
    until(lambda: app._unsaved)
    until(lambda: app.scanner_state()["phase"] == "idle")
    app.undo(last_undo(app))
    gate.set()
    wait(app)
    notes = [name for name in files(app) if "-note-" in name]
    assert len(notes) == 2 and old in files(app).values()


# --- 9., 10. and 17. Masters --------------------------------------------------------------


def test_scan_is_replaced_while_the_master_is_made(app, monkeypatch):
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    slow = SlowFiles(monkeypatch)
    slow.stop()
    app.turn("foto-0001", 90)
    assert slow.waits.wait(5)
    drawn.change_photo(app, dpi_x=300, dpi_y=600)
    app.scanner.lay(draw_photo(), 91)
    app.request(Request("scan", "foto-0001", replace=True))
    until(lambda: app.scanner_state()["phase"] == "idle")
    slow.gate.set()
    wait(app)
    (entry,) = state(app)["scans"]
    assert entry["dpi"] == [300, 600]
    path = app.library.folder / entry["file"]
    lies = (600, 300) if entry.get("turn", 0) % 180 else (300, 600)
    assert images.read_dpi(path) == pytest.approx(lies)
    assert round(entry["size_mm"][0] / 25.4 * lies[0]) == pytest.approx(
        images.read_shape(path)[1], abs=2
    )


class Cut(BaseException):
    """The power is gone, nothing more can be done."""


def test_master_follows_after_a_crash(app, monkeypatch):
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    app.new_folder("", "Oma")

    def cut(name: str) -> None:
        raise Cut

    monkeypatch.setattr(app, "_ask_rebuild", cut)
    app.scanner.lay(draw_photo(), 93)
    app.request(Request("scan", "foto-0001"))
    until(lambda: len(raws(app)) == 2)
    until(lambda: app.scanner_state()["phase"] == "idle")
    app.scan_to("Oma")  # so another folder is open at the next start
    again = restart(app)
    photo = again.photos_state("")["photos"][0]
    assert photo["master"]["combined_from"] == ["foto-0001-1.tif", "foto-0001-2.tif"]


def test_master_that_has_failed_is_made_at_the_next_start(app, monkeypatch):
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    before = files(app)["foto-0001.tif"]
    failing = fail(monkeypatch)
    app.turn("foto-0001", 90)
    wait(app)
    assert files(app)["foto-0001.tif"] == before
    failing.clear()
    again = restart(app)
    assert files(again)["foto-0001.tif"] != before


def test_photo_is_free_if_its_job_cannot_be_begun(app, monkeypatch):
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")

    def broken(path: Path) -> tuple:
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patch:
        patch.setattr(images, "read_shape", broken)
        app.turn("foto-0001", 90)
    until(lambda: not app.is_working)
    app.turn("foto-0001", -90)
    wait(app)
    assert not state(app)["busy"]


def test_rejected_scan_leaves_the_others_alone(app):
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    app.turn("foto-0001", 90)
    wait(app)
    wanted = files(app)
    app.turn("foto-0001", -90)
    wait(app)
    app.scanner.lay(draw_photo(seed=7)[:, ::-1], 0)
    scan(app, "scan", "foto-0001")
    app.undo(last_undo(app))  # or it is a photo of its own
    wait(app)
    assert state(app)["scans"][1]["used"] is False
    app.turn("foto-0001", 90)
    wait(app)
    entry = state(app)["scans"][0]
    assert files(app)["foto-0001-1.tif"] == wanted["foto-0001-1.tif"] and entry["turn"] == 90
    assert files(app)["foto-0001.tif"] == wanted["foto-0001.tif"]


# --- 11. Separating -----------------------------------------------------------------------


@pytest.mark.parametrize("failing_at", [1, 2])
def test_separating_fails(app, monkeypatch, failing_at):
    known, new = draw_photo(), draw_photo(seed=7)
    lay_together(app, (known, 80, 60, 0))
    scan(app, "photo")
    save_together(app, "foto-0001", (known, 80, 60, 1), (new, 82, 111, 2))
    before, shown, count = files(app), state(app), []
    write = sidecar.write

    def write_or_fail(*args: object) -> None:
        count.append(args)
        if len(count) == failing_at:
            raise FULL
        write(*args)

    monkeypatch.setattr(sidecar, "write", write_or_fail)
    app.separate("foto-0001", "foto-0001-2.tif")
    wait(app)
    assert files(app) == before and state(app) == shown and deleted(app) == []


# --- 12. Paths ----------------------------------------------------------------------------


def test_links_lead_nowhere(app, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    images.write(outside / "secret.tif", np.zeros((9, 9, 3), np.uint8), None, "tiff")
    folder = app.library.folder
    (folder / "secret.tif").symlink_to(outside / "secret.tif")
    assert app.library.photos() == {}
    picture(app, "a.tif")
    (folder / ".trash").symlink_to(outside)
    with pytest.raises(RequestError):
        app.delete_photos(["a"])
    assert (folder / "a.tif").exists() and len(list(outside.iterdir())) == 1


@pytest.mark.parametrize(
    "file", ["/etc/hostname", "../outside.tif", "a.txt", "link.tif", ".hidden.tif", "Oma/../a.tif"]
)
def test_shows_only_files_of_photos(app, tmp_path, file):
    app.new_folder("", "Oma")
    for name in ("../outside.tif", "a.tif", ".hidden.tif"):
        picture(app, name)
    (app.library.folder / "a.txt").write_text("private")
    (app.library.folder / "link.tif").symlink_to(tmp_path / "outside.tif")
    assert app.library.file("a.tif") and not app.library.file(file)


def test_dates_of_others_are_checked(app):
    picture(app, "a.tif")
    days = ["1996-04", '"><img src=x onerror=alert(1)>']
    app.library.write_sidecar("a", {"note_scans": [{"file": "a-note-1.tif", "dates": days}]})
    assert state(app)["suggested"] == ["1996-04"]


def test_scan_waits_for_its_folder(app, monkeypatch, taken):
    app.new_folder("", "Oma")
    app.scan_to("Oma")
    app.scanner.lay(draw_photo(), 0)
    folder = app.library.folder / "Oma"
    app.scanner.on_line = lambda: folder.exists() and folder.rename(folder.with_name("Opa"))
    scan(app, "photo")
    assert not folder.exists() and raws(app) == []
    folder.mkdir()
    app.try_again()
    wait(app)
    assert raws(app, "Oma") == taken


# --- 13. Dates from the backs -------------------------------------------------------------


def test_date_belongs_to_the_note_that_was_read(app):
    for name, value in (("a", 1), ("b", 2)):
        picture(app, f"{name}.tif", value)
        picture(app, f"{name}-note-1.tif", value + 10)
        entry = {"file": f"{name}-note-1.tif", "capture": name}
        app.library.write_sidecar(name, {"note_scans": [entry]})
    app._being_read["mark"] = app.library.folder / "a-note-1.tif", "a"
    app.update_photo("a", "c")
    app.update_photo("b", "a")
    app._on_back("mark", Reading(["1996-04"], True))
    assert {name: photo["taken"] for name, photo in photos(app).items()} == {
        "a": "",
        "c": "1996-04",
    }


def test_no_date_for_a_note_that_was_replaced(app):
    picture(app, "a.tif")
    path = picture(app, "a-note-1.tif")
    app._being_read["mark"] = path, "a"
    app.delete_file("a", path.name)
    picture(app, path.name, 9)
    app._on_back("mark", Reading(["1996-04"], True))
    assert state(app)["taken"] == ""


# --- 14. The photo for the next note ------------------------------------------------------


def test_every_folder_has_its_own_photo_for_a_note(app, late):
    app.new_folder("", "Oma")
    for name in ("Oma/a", "Oma/b"):
        picture(app, f"{name}.tif")
        app.library.write_sidecar(name, {"scans": [{"file": "x", "scanned": f"2026-{name}"}]})
    scan_while_recognising(app, 7)
    app.scan_to("Oma")
    app.choose_for_note("Oma/a")
    late.set()
    wait(app)
    assert app.photos_state("Oma")["noted"] == "Oma/a"
    assert app.photos_state("")["noted"] == "foto-0001"


# --- 16. Merging --------------------------------------------------------------------------


def two_photos(app: Service) -> None:
    for number, seed in enumerate((1, 7), 1):
        app.scanner.lay(draw_photo(seed=seed), 0)
        scan(app, "photo")
        app.update_photo(f"foto-000{number}", note=f"note {number}")


def test_merging_prefers_a_date_that_was_typed(app):
    two_photos(app)
    first = app.library.photo("foto-0001")
    data = app.library.read_sidecar(first) | {"taken": "1996-04", "stamped": "1996-04"}
    app.library.write_sidecar("foto-0001", data)
    app.update_photo("foto-0002", taken="1965")
    path = app.library.folder / "foto-0002.tif.xmp"
    foreign = '<rdf:Description xmlns:other="https://example.org/" other:rating="5"/>'
    path.write_text(path.read_text().replace("</rdf:RDF>", f"{foreign}</rdf:RDF>"))
    app.merge(["foto-0001", "foto-0002"])
    wait(app)
    assert state(app)["taken"] == "1965" and len(photos(app)) == 1
    kept = [path.read_text() for path in (app.library.folder / ".trash").rglob("*.xmp")]
    assert any('rating="5"' in text for text in kept)


def test_merging_fails(app, monkeypatch):
    two_photos(app)
    before, rename = files(app), changes.rename

    def fail_at_the_scan(path: Path, new: Path) -> None:
        if path.name == "foto-0002-1.tif":
            raise FULL
        rename(path, new)

    monkeypatch.setattr(changes, "rename", fail_at_the_scan)
    with pytest.raises(OSError):
        app.merge(["foto-0001", "foto-0002"])
    assert files(app) == before


@pytest.mark.parametrize("kind", ["photo", "scan", "note"])
def test_folder_is_away_at_the_next_start(app, monkeypatch, taken, kind):
    app.new_folder("", "Oma")
    app.scan_to("Oma")
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    failing = fail(monkeypatch)
    app.scanner.lay(draw_photo(), 93)
    scan(app, kind, *(["Oma/foto-0001"] if kind != "photo" else []))
    failing.clear()
    folder, away = app.library.folder / "Oma", app.library.folder / "away"
    folder.rename(away)
    again = restart(app)
    assert "scan_waits" in told(again) and not folder.exists()
    away.rename(folder)
    if kind == "photo":  # its name was given to another one in the meantime
        picture(app, "Oma/foto-0002.tif", 9)
    again.try_again()
    wait(again)
    found = {p["name"]: p for p in again.photos_state("Oma")["photos"]}
    counts = {name: (len(p["scans"]), len(p["notes"])) for name, p in found.items()}
    if kind == "photo":
        assert counts == dict(zip(found, [(1, 0), (0, 0), (1, 0)], strict=True))
    else:
        assert counts == {"Oma/foto-0001": (2, 0) if kind == "scan" else (1, 1)}
    if kind != "note":
        assert sorted(raws(again, "Oma")) == sorted(taken)


def test_drive_is_gone_right_after_saving(app, monkeypatch, taken):
    """The scan has its file, so it must not be saved a second time."""
    real = type(app.library).photo

    def gone(library: object, name: str) -> object:
        if raws(app):
            raise OSError(5, "Input/output error")
        return real(library, name)

    app.scanner.lay(draw_photo(), 0)
    with monkeypatch.context() as patch:
        patch.setattr(type(app.library), "photo", gone)
        scan(app, "photo")
    assert raws(app) == taken
    app.try_again()
    wait(app)
    assert raws(app) == taken and state(app)["master"]["combined_from"] == ["foto-0001-1.tif"]
    assert not list((settings.CONFIG_DIR / "unsaved").iterdir())
