"""Scans that belong to no photo yet can be described, and get notes. Nothing of that is lost."""

import threading

import pytest

from photo_scanner.backs import Reading
from photo_scanner.service import Request, RequestError, Service
from tests import test_service
from tests.conftest import until
from tests.test_safety import restart
from tests.test_service import (
    being_read,
    draw_photo,
    last_undo,
    photos,
    save_together,
    scan,
    state,
    wait,
)

app = test_service.app  # the fixture


@pytest.fixture
def recognising(app, monkeypatch) -> threading.Event:
    """Comparing a scan with the photos lasts until this is set."""
    go_on, recognise = threading.Event(), Service._recognise

    def wait_and_recognise(self: Service, *args: object) -> None:
        assert go_on.wait(60)
        if not hasattr(self, "is_ending"):
            recognise(self, *args)

    monkeypatch.setattr(Service, "_recognise", wait_and_recognise)
    yield go_on
    go_on.set()


def scan_and_wait(app: Service, seed: int = 1, angle: float = 2) -> str:
    """Returns the capture of a scan that has no photo yet."""
    app.scanner.lay(draw_photo(seed=seed), angle)
    app.request(Request("auto"))
    until(lambda: app._unassigned and app.scanner_state()["phase"] == "idle", app.scanner_state)
    return app.photos_state()["pending"][0]["capture"]


def test_texts_survive_the_end_of_the_app(app, recognising):
    capture = scan_and_wait(app)
    app.describe_scan(capture, "", "Oma", "1965", ["Ulla"])
    app.describe_scan(capture, "", "Opa")
    with pytest.raises(RequestError, match="no_such_date"):
        app.describe_scan(capture, "", taken="31.02.1965")
    (pending,) = app.photos_state()["pending"]
    assert pending["texts"] == {"note": "Opa", "taken": "1965", "tags": ["Ulla"]}
    app.is_ending = True
    recognising.set()
    again = restart(app)
    photo = state(again)
    assert (photo["note"], photo["taken"], photo["tags"]) == ("Opa", "1965", ["Ulla"])


def test_texts_that_cannot_be_kept_are_refused(app, recognising, monkeypatch):
    capture = scan_and_wait(app)
    app.describe_scan(capture, "", "Oma")
    with monkeypatch.context() as patch:
        patch.setattr(app._shelf, "put", lambda scan: setattr(scan, "is_noted", False))
        with pytest.raises(RequestError, match="not_changed"):
            app.describe_scan(capture, "", "Opa")
    assert app.photos_state()["pending"][0]["texts"] == {"note": "Oma"}
    recognising.set()
    wait(app)
    assert state(app)["note"] == "Oma"


def test_texts_can_be_changed_before_the_scan_is_saved(app, recognising, monkeypatch):
    save, go_on = app._save, threading.Event()
    monkeypatch.setattr(app, "_save", lambda one: (go_on.wait(60), save(one)))
    capture = scan_and_wait(app)
    app.describe_scan(capture, "", "Oma", "1965")
    recognising.set()
    until(lambda: app._unsaved)
    assert (state(app)["note"], state(app)["taken"]) == ("Oma", "1965")
    app.describe_scan(capture, "", "Oma and Opa", was="Oma")
    assert (state(app)["note"], state(app)["taken"]) == ("Oma and Opa", "1965")
    app.update_photo("foto-0001", None, "Opa")
    go_on.set()
    wait(app)
    assert (state(app)["note"], state(app)["taken"]) == ("Opa", "1965")


def test_texts_stay_if_the_photo_gets_the_note_of_another_one(app, recognising, monkeypatch):
    recognising.set()
    app.scanner.lay(draw_photo(seed=3), 0)
    scan(app, "photo")
    scan(app, "note", "foto-0001")
    recognising.clear()
    save, go_on = app._save, threading.Event()
    monkeypatch.setattr(app, "_save", lambda one: (go_on.wait(60), save(one)))
    capture = scan_and_wait(app)
    app.describe_scan(capture, "", "Oma", "1965")
    recognising.set()
    until(lambda: app._unsaved)
    file = app.move_note("foto-0001", "foto-0001-note-1.tif", "foto-0002")
    key = last_undo(app)
    app._being_read["mark"] = being_read(app, file)
    app._on_back("mark", Reading(["1996-04"], True))
    go_on.set()
    wait(app)
    photo = photos(app)["foto-0002"]
    assert (photo["note"], photo["taken"], len(photo["notes"])) == ("Oma", "1965", 1)
    app.undo(key)
    now = photos(app)
    assert len(now["foto-0001"]["notes"]) == 1 and now["foto-0002"]["note"] == "Oma"


def test_nothing_of_a_known_photo_is_replaced(app, recognising):
    recognising.set()
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    app.update_photo("foto-0001", None, "Old", None, ["Ulla"])
    recognising.clear()
    capture = scan_and_wait(app, angle=182)
    app.describe_scan(capture, "", "Oma", tags=["Oma"])
    recognising.set()
    wait(app)
    assert len(state(app)["scans"]) == 2
    assert (state(app)["note"], state(app)["tags"]) == ("Old\nOma", ["Ulla", "Oma"])
    app.describe_scan(capture, "", "Oma and Opa", was="Oma")  # was typed all the time
    app.describe_scan(capture, "", "Oma and Opa", was="Oma")  # the first answer was lost
    assert state(app)["note"] == "Old\nOma and Opa"
    with pytest.raises(RequestError, match="scan_gone"):
        app.describe_scan("another", "", "Oma")


def test_note_goes_to_the_chosen_scan(app, recognising):
    """Also with the button of the scanner, and another print was scanned since."""
    first = scan_and_wait(app)
    second = scan_and_wait(app, seed=2)
    assert first == second or len(app._unassigned) == 2
    app.choose_for_note(None, "", first)
    app.request(Request("note"))
    until(lambda: len(app._unassigned) == 3 and app.scanner_state()["phase"] == "idle")
    recognising.set()
    wait(app)
    assert {name: len(photo["notes"]) for name, photo in photos(app).items()} == {
        "foto-0001": 1,
        "foto-0002": 0,
    }


@pytest.mark.parametrize("by_hand", [False, True])
def test_photos_that_were_separated_can_get_the_next_note(app, by_hand):
    """They take the place of the one that they were taken for, beside the others of that pass."""
    middle = 105 if by_hand else 111  # they touch then, so the app sees only one
    save_together(app, "foto-0001", (draw_photo(), 80, 60, 0), (draw_photo(seed=2), 80, middle, 0))
    put = app.library.read_sidecar(app.library.photo("foto-0001"))
    capture = "together"
    put["scans"][0]["capture"] = capture
    app.library.write_sidecar("foto-0001", put, app.library.photo("foto-0001"))
    app.scanner.lay(draw_photo(seed=3), 0)
    scan(app, "photo")
    (other,) = photos(app)["foto-0002"]["scans"]
    app._last_run[""] = [other["capture"], capture]  # both were on the glass
    before = app.photos_state()
    assert (before["last"], before["noted"]) == (["foto-0002", "foto-0001"], "foto-0001")
    line = ([0, 0.5, 1, 0.5], None) if by_hand else ()
    app.separate("foto-0001", "foto-0001-1.tif", *line)
    wait(app)
    now = app.photos_state()
    assert sorted(now["last"]) == ["foto-0001", "foto-0002", "foto-0003"]
    assert now["last"][0] == "foto-0002" and now["noted"] == "foto-0001"
    app.undo(last_undo(app))
    wait(app)
    again = app.photos_state()
    assert (again["last"], again["noted"]) == (before["last"], before["noted"])
