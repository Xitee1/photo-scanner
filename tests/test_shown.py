"""What somebody confirms is done to the photos that were shown, and never to others in their
places. The app may be open in two windows, and a question may be open for a while."""

from types import MethodType

import pytest

from photo_scanner.service import RequestError, Service
from tests import test_folders, test_raws, test_service
from tests.conftest import all_files
from tests.test_raws import keys, put
from tests.test_service import draw_photo, photos, scan, wait

app, rebuilt = test_service.app, test_raws.rebuilt  # the fixtures
web = test_folders.web


def shown(app, *names: str) -> dict[str, str]:
    return {name: photo["version"] for name, photo in photos(app).items() if name in names}


@pytest.fixture
def questions(app, web) -> list[tuple]:
    """Everything that is confirmed for the photos a and b, both have others in their places."""
    for name in ("a", "b"):
        put(app, name)
    app.new_folder("", "Oma")
    seen = shown(app, "a", "b")
    file = photos(app)["a"]["scans"][0]
    edit = {"turn": 0, "angle": 0, "crop_mm": [1, 1, 9, 9], "file": "a-1.tif"}
    app.move(["a"], "Oma")
    put(app, "a", value=5)
    return [
        (web.post, "photos/delete", {"photos": seen}),
        (web.post, "photos/delete", {"photos": {"a": seen["a"]}}),
        (web.post, "photos/move", {"photos": seen, "folder": "Oma"}),
        (web.post, "photos/merge", {"photos": seen}),
        (web.put, "photos/a/edit", edit | {"version": file["version"]}),
    ]


def test_another_photo_has_the_name_now(app, web, questions):
    before = all_files(app.library.folder)
    version = photos(app)["a"]["scans"][0]["version"]
    for send, path, body in questions:
        answer = send(f"/api/{path}", json=body)
        assert (answer.status_code, answer.json()["key"]) == (409, "changed_meanwhile"), path
    answer = web.delete(f"/api/photos/a/files/a-1.tif?version={int(version) + 10**10}")
    assert (answer.status_code, answer.json()["key"]) == (409, "changed_meanwhile")
    assert all_files(app.library.folder) == before
    app.move(["b"], "Oma", shown(app, "b"))
    assert web.delete(f"/api/photos/a/files/a-1.tif?version={version}").status_code == 204
    assert web.post("/api/photos/delete", json={"photos": shown(app, "a")}).status_code == 204
    assert not photos(app)


def test_raw_scans_of_another_photo_are_kept(app, rebuilt):
    for name in ("a", "b"):
        put(app, name)
    seen = shown(app, "a", "b")
    app.update_photo("a", "c")
    put(app, "a", value=5)
    app.delete_raws(seen, seen)
    app._tidying.submit(lambda: None).result()
    assert keys(app)[-2:] == ["raws_deleted", "raws_left"]
    assert {name: len(photo["scans"]) for name, photo in photos(app).items()} == {
        "a": 2,
        "b": 0,
        "c": 2,
    }


def test_only_the_pictures_of_a_photo_count(app):
    """The app writes to a photo at any time, that does not make it another one."""
    put(app, "a")
    put(app, "b")
    app.delete_raws(["b"])
    app._tidying.submit(lambda: None).result()
    seen = shown(app, "a", "b")
    app.describe(["a", "b"], "1965", "Oma", ["Garden"])
    app.keep_scans(["a"], True)
    assert shown(app, "a", "b") == seen
    app.delete_file("a", "a-note-1.tif")
    now = shown(app, "a", "b")
    assert now["a"] != seen["a"] and now["b"] == seen["b"]
    app.delete_photos(["a", "b"], now)
    assert not photos(app)


def test_photo_stays_the_same_while_it_is_finished(app, monkeypatch):
    monkeypatch.setattr(app, "_ask_rebuild", MethodType(Service._ask_rebuild, app))
    app.scanner.lay(draw_photo(), 2)
    versions = []
    emit = app.emit

    def look(event: dict) -> None:
        emit(event)
        versions.extend(shown(app, "foto-0001").values())

    app.emit = look
    scan(app, "photo")
    app.emit = emit
    first = photos(app)["foto-0001"]["scans"][0]
    assert len(set(versions)) == 1 == len(set(versions) | set(shown(app, "foto-0001").values()))
    scan(app, "scan", "foto-0001")
    assert shown(app, "foto-0001")["foto-0001"] != versions[0]
    app.edit("foto-0001", 0, 1.0, [8, 8, 40, 30], (first["file"], first["version"]))
    wait(app)
    app.split("foto-0001", "foto-0001-1.tif")
    wait(app)
    with pytest.raises(RequestError, match="changed_meanwhile"):
        app.edit("foto-0001", 0, 1.0, [8, 8, 40, 30], (first["file"], first["version"]))
