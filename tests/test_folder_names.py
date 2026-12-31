"""A folder can get another name, and everything that knows it follows."""

import pytest

from photo_scanner import service, settings
from photo_scanner.service import Request, RequestError, Service
from tests import test_service as drawn
from tests.conftest import until
from tests.test_raws import put
from tests.test_service import LINEAR, connect, last_undo

app = drawn.app  # the fixture


@pytest.fixture(autouse=True)
def rebuilt(app, monkeypatch) -> list[str]:
    """Photos whose masters would be made. The pictures here are too small for this."""
    names: list[str] = []
    monkeypatch.setattr(Service, "_ask_rebuild", lambda self, name: names.append(name))
    return names


def names(app: Service, folder: str) -> list[str]:
    return list(app.library.photos(folder))


def fill(app: Service) -> str:
    """Two folders with a photo each. Returns the undo key of a deleted note."""
    (app.library.folder / "Oma").mkdir()
    put(app, "Oma/a")
    (app.library.folder / "Oma" / "1965").mkdir()
    put(app, "Oma/1965/b")
    app.scan_to("Oma/1965")
    app.delete_file("Oma/1965/b", "b-note-1.tif")
    return last_undo(app)


def test_everything_follows(app):
    key = fill(app)
    app.viewed = {"Oma", "Oma/1965", ""}
    app.choose_for_note("Oma/a")
    app._unfinished = {"Oma/a"}
    app._showing.submit(lambda: None).result()
    sent, app.emit = [], lambda event: sent.append(event)
    assert app.rename_folder("Oma", " Oma Käthe ") == "Oma Käthe"
    assert app.library.folders() == ["Oma Käthe"]
    assert names(app, "Oma Käthe") == ["Oma Käthe/a"]
    assert app.destination == app._folders.current == "Oma Käthe/1965"
    assert app._folders.with_trash == ["Oma Käthe/1965"] and not app._folders.renaming
    assert app.viewed == {"Oma Käthe", "Oma Käthe/1965", ""}
    assert app.photos_state("Oma Käthe")["noted"] == "Oma Käthe/a"
    assert app.library.unfinished() == {"Oma Käthe/a"}
    until(lambda: "photos" in [event["type"] for event in sent])
    kinds = [event["type"] for event in sent]
    assert kinds.index("folder") < kinds.index("photos")  # the browser knows it in time
    app.rename_folder("Oma Käthe/1965", "1966")
    app.undo(key)  # its button is still on the screen
    assert len(app.library.photo("Oma Käthe/1966/b").notes) == 1


def test_texts_can_be_taken_back_under_another_name(app):
    fill(app)
    app.describe(["Oma/a"], "1965", "", ["Garden"])
    key = last_undo(app)
    app.rename_folder("Oma", "Opa")
    app.move(["Opa/a"], "")
    app.undo(key)
    photo = app.photos_state("")["photos"][0]
    assert (photo["name"], photo["taken"], photo["tags"]) == ("a", "", [])


def test_previews_follow(app):
    fill(app)
    paths = list(app.library.pictures("Oma"))
    for path in paths:
        place = path if ".trash" not in path.parts else path.parents[2] / path.name
        app.previews.add(place, path.stat(), {400: b"small", 2000: b"large"})
    app.rename_folder("Oma", "Opa")
    app._tidying.submit(lambda: None).result()
    shown = [path for path in app.library.pictures("Opa") if ".trash" not in path.parts]
    assert len(shown) == len(paths) - 1 == 7
    assert all(app.previews.get(path, 400) == b"small" for path in shown)
    assert app.trash_state("Opa/1965")[0]["picture"]


def test_is_finished_after_a_crash(app, monkeypatch):
    fill(app)
    app._unfinished = {"Oma/a"}
    app.library.keep_unfinished(app._unfinished)

    def crash(self: Service) -> None:
        raise SystemExit

    with monkeypatch.context() as patch:
        patch.setattr(Service, "_finish_renaming", crash)
        with pytest.raises(SystemExit):
            app.rename_folder("Oma", "Opa")
    again = Service(lambda event: None)
    connect(again, LINEAR)
    again.open_library()
    assert again.destination == "Opa/1965" and again._unfinished == {"Opa/a"}
    assert again._folders.with_trash == ["Opa/1965"] and not again._folders.renaming


def test_renaming_is_refused(app, monkeypatch):
    fill(app)
    (app.library.folder / "Opa").mkdir()
    for folder, title, key in (
        ("", "x", "folder_gone"),
        ("gone", "x", "folder_gone"),
        ("Oma", "opa", "folder_exists"),
        ("Oma", "a/b", "invalid_name"),
        ("Oma", ".hidden", "invalid_name"),
    ):
        with pytest.raises(RequestError, match=key):
            app.rename_folder(folder, title)
    app._moving.add("Oma/1965/b")  # also if it is in a folder below
    with pytest.raises(RequestError, match="still_working"):
        app.rename_folder("Oma", "x")
    app._moving.clear()
    app._status, app._current = {"phase": "scanning"}, Request("photo", folder="Oma/1965")
    app.scan_to("")  # the scan that runs keeps its folder
    with pytest.raises(RequestError, match="scanner_busy"):
        app.rename_folder("Oma", "x")
    app.rename_folder("Opa", "Onkel")  # the scanner does not need this one
    app._status, app._current = {"phase": "idle"}, None
    app.scan_to("Oma/1965")

    def fail(old: object, new: object) -> None:
        raise OSError(16, "Device or resource busy")

    monkeypatch.setattr(service, "rename", fail)
    with pytest.raises(RequestError, match="not_changed"):
        app.rename_folder("Oma", "x")
    assert not settings.load(settings.CONFIG_DIR / "folders.yaml", settings.Folders).renaming
    assert app.destination == "Oma/1965"


def test_deletes_only_empty_folders(app):
    (app.library.folder / "Oma" / "1965").mkdir(parents=True)
    app.scan_to("Oma/1965")
    hidden = app.library.folder / "Oma" / "1965" / ".hidden"
    hidden.touch()
    assert not app.photos_state("Oma/1965")["empty"]
    for folder in ("Oma", "Oma/1965"):
        with pytest.raises(RequestError, match="folder_not_empty"):
            app.delete_folder(folder)
    hidden.unlink()
    assert app.photos_state("Oma/1965")["empty"] and not app.photos_state("Oma")["empty"]
    app.delete_folder("Oma/1965")
    assert app.library.folders("Oma") == [] and app.destination == "Oma"
