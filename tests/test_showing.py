"""The photos are shown without asking a slow folder more than needed, and nothing waits for it."""

import threading

import pytest

from photo_scanner.service import RequestError, Service
from tests import test_folders, test_service
from tests.conftest import draw_photo, until
from tests.test_folders import make, put
from tests.test_service import scan

app = test_service.app  # the fixtures
web = test_folders.web


@pytest.fixture
def lists(app, monkeypatch) -> list[str]:
    """The folders that are listed."""
    folders, read = [], app.library._list
    monkeypatch.setattr(app.library, "_list", lambda name: (folders.append(name), read(name))[1])
    return folders


@pytest.fixture
def sent(app) -> list[dict]:
    """What the open windows get of the photos."""
    events = []
    app.viewed = {""}
    app.emit = lambda event: event["type"] == "photos" and events.append(event)
    return events


def shown(app: Service) -> None:
    app._showing.submit(lambda: None).result(20)


def test_many_photos_need_one_look_at_their_folder(app, lists):
    names = [f"foto-{n:04}" for n in range(1, 31)]
    for name in names:
        put(app, name)
    app.describe(names, "1965", "Oma", ["Garten"])
    assert lists == [""]
    app.keep_scans(names, True)
    assert lists == ["", ""]
    photos = app.photos_state()["photos"]
    assert {(photo["taken"], photo["note"], photo["keep_scans"]) for photo in photos} == {
        ("1965", "Oma", True)
    }
    lists.clear()
    app.undo(app.events[-1]["undo"])
    assert lists == [""]
    assert {photo["taken"] for photo in app.photos_state()["photos"]} == {""}


def test_nothing_is_written_if_one_photo_is_gone(app):
    path = put(app, "a")
    put(app, "b")
    path.unlink()
    with pytest.raises(RequestError, match="unknown_photo"):
        app.describe(["b", "a"], "1965", "", [])
    assert not list(app.library.folder.glob("*.xmp"))


def test_a_photo_that_goes_at_the_last_moment_leaves_no_sidecar(app, monkeypatch):
    path, read = put(app, "a"), app.library.read_sidecar
    monkeypatch.setattr(app.library, "read_sidecar", lambda photo: (path.unlink(), read(photo))[1])
    with pytest.raises(RequestError, match="unknown_photo"):
        app.describe(["a"], "1965", "", [])
    assert not list(app.library.folder.glob("*.xmp"))


def test_only_open_folders_are_read(app, sent, lists):
    make(app, "A")
    put(app, "A/foto-0001")
    shown(app)
    sent.clear()
    lists.clear()
    app.viewed = set()
    app.emit_photos()
    shown(app)
    assert not sent and not lists
    app.viewed = {"A"}
    app.emit_photos()
    shown(app)
    assert [event["folder"] for event in sent] == ["A"] == lists


def test_many_changes_are_shown_at_once(app, sent):
    put(app, "a")
    gate = threading.Event()
    app._showing.submit(gate.wait, 20)
    for note in ("Oma", "Opa", "Ulla"):
        app.update_photo("a", None, note)
    gate.set()
    shown(app)
    assert [event["photos"][0]["note"] for event in sent] == ["Ulla"]


def test_nobody_waits_while_a_folder_is_read(app, sent, monkeypatch):
    put(app, "a")
    look, begun, gate = app.library.look, threading.Event(), threading.Event()

    def slow(folder: str, **options: bool) -> object:
        begun.set()
        assert gate.wait(20)
        return look(folder, **options)

    monkeypatch.setattr(app.library, "look", slow)
    app.emit_photos()
    assert begun.wait(20)
    app.update_photo("a", None, "Oma")
    gate.set()
    until(lambda: sent and sent[-1]["photos"][0]["note"] == "Oma")


def test_a_new_scan_never_disappears_for_a_moment(app, sent):
    """It gets its file between the look at the folder and the moment when it is shown."""
    app.scanner.lay(draw_photo(60, 45), 2)
    scan(app, "photo")
    app.scanner.lay(draw_photo(60, 45, seed=5), 2)
    scan(app, "photo")
    shown(app)
    seen = [{photo["name"] for photo in event["photos"] if photo["scans"]} for event in sent]
    assert all(before <= after for before, after in zip(seen, seen[1:], strict=False))
    assert seen[-1] == {"foto-0001", "foto-0002"}


def test_a_change_during_the_look_is_shown(app, sent, monkeypatch):
    put(app, "a")
    look = app.library.look

    def change(folder: str, **options: bool) -> object:
        album = look(folder, **options)
        monkeypatch.setattr(app.library, "look", look)
        app.library.write_sidecar("a", {"note": "Oma"})
        return album

    monkeypatch.setattr(app.library, "look", change)
    app.show_photos()
    assert [event["photos"][0]["note"] for event in sent] == ["Oma"]


def test_a_scan_that_gets_its_file_during_the_look(app, monkeypatch):
    """It is in neither of both for a moment, so the folder has to be looked at again."""
    path = put(app, "a")
    app.library.changed(path)
    look, looks = app.library.look, []

    def save(folder: str, **options: bool) -> object:
        album = look(folder, **options)
        looks.append(folder)
        if len(looks) == 2:
            app.library.changed(put(app, "b"))
        return album

    monkeypatch.setattr(app.library, "look", save)
    assert [photo["name"] for photo in app.photos_state()["photos"]] == ["a", "b"]
    assert len(looks) == 3
