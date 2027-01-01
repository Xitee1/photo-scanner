"""What somebody confirms is done to the photos that were shown, and never to others in their
places. The app may be open in two windows, and a question may be open for a while."""

from types import MethodType

import pytest

from photo_scanner.service import RequestError, Service
from tests import test_folders, test_raws, test_service
from tests.conftest import all_files
from tests.test_raws import keys, put
from tests.test_service import draw_photo, in_trash, photos, scan, wait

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
    file, scans_id = photos(app)["a"]["scans"][0], photos(app)["a"]["scans_id"]
    edit = {"turn": 0, "angle": 0, "crop_mm": [1, 1, 9, 9], "file": "a-1.tif"}
    app.move(["a"], "Oma")
    put(app, "a", value=5)
    return [
        (web.post, "photos/delete", {"photos": seen}),
        (web.post, "photos/delete", {"photos": {"a": seen["a"]}}),
        (web.post, "photos/move", {"photos": seen, "folder": "Oma"}),
        (web.post, "photos/merge", {"photos": seen}),
        (web.put, "photos/a/edit", edit | {"version": file["version"], "scans_id": scans_id}),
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


@pytest.mark.parametrize("what", ["renamed", "deleted", "combined"])
@pytest.mark.parametrize("change", ["freshen", "edit", "separate"])
def test_what_has_waited_is_only_done_to_its_photo(app, web, rebuilt, monkeypatch, what, change):
    """The page sends it later, and meanwhile another photo may have got the name."""
    put(app, "a")
    put(app, "b", value=3)
    done = []
    monkeypatch.setattr(app._masters, "add", lambda name, need: done.append(name))
    monkeypatch.setattr(app, "_show_parts", lambda name, cut: done.append(name))
    photo = photos(app)["a"]
    file = {"file": "a-1.tif", "version": photo["scans"][0]["version"]}
    meant = file | {"scans_id": photo["scans_id"]}
    look = {"brightness": 0, "contrast": 20, "cast": 0}
    if what == "renamed":
        app.update_photo("a", "c", "Oma")
    elif what == "deleted":
        app.delete_photos(["a"])
    else:
        app.merge(["b", "a"])
    if what != "combined" or "a" not in photos(app):
        put(app, "a", value=5)
    before = all_files(app.library.folder)
    if change == "freshen":
        body = {"photos": {"a": photo["scans_id"]}, "look": look}
        answer = web.put("/api/photos/freshen", json=body)
        failed = [one["key"] for one in answer.json()["failed"]]
    else:
        if change == "edit":
            body = meant | {"turn": 0, "angle": 0, "crop_mm": [1, 1, 9, 9]}
            answer = web.put("/api/photos/a/edit", json=body)
        else:
            body = meant | {"line": [0, 0.5, 1, 0.5]}
            answer = web.post("/api/photos/a/separate", json=body)
        failed = [answer.json()["key"]] if answer.status_code == 409 else []
    if what != "renamed":
        assert failed == ["changed_meanwhile"]
        assert all_files(app.library.folder) == before and not done
        return
    assert not failed and answer.status_code < 300
    if change == "separate":
        app._separating.submit(lambda: None).result(60)
        assert done == ["c"]
        return
    masters = {name: one["master"] for name, one in photos(app).items()}
    key, value = ("freshen", look) if change == "freshen" else ("crop_mm", [1, 1, 9, 9])
    assert masters["c"][key] == value and masters["a"].get(key) != value


def test_a_photo_that_is_gone_is_named(app, web, rebuilt):
    put(app, "a")
    body = {"photos": {"a": photos(app)["a"]["scans_id"]}}
    app.delete_photos(["a"])
    look = {"brightness": 0, "contrast": 20, "cast": 0}
    (failed,) = web.put("/api/photos/freshen", json=body | {"look": look}).json()["failed"]
    assert (failed["name"], failed["key"]) == ("a", "unknown_photo")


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


def undo_of(app, key: str) -> str:
    return [event["undo"] for event in app.events if event["key"] == key][-1]


def test_combining_is_only_undone_if_everything_is_there(app, monkeypatch):
    monkeypatch.setattr(app, "_ask_rebuild", MethodType(Service._ask_rebuild, app))
    for seed, angle in ((1, 2), (2, 92)):  # combining turns the file of the second one
        app.scanner.lay(draw_photo(seed=seed), angle)
        scan(app, "photo")
    app.edit("foto-0002", 90, 1.0, [9, 9, 30, 40])
    wait(app)

    def known() -> dict:
        details = ("turn", "angle", "crop_mm", "edited")
        return {
            name: (photo["version"], photo["raws"], *(photo["master"].get(key) for key in details))
            for name, photo in photos(app).items()
        }

    before = known()
    app.merge(["foto-0001", "foto-0002"])
    wait(app)
    merged, seen = undo_of(app, "merged"), shown(app, "foto-0001")
    app.delete_raws(["foto-0001"])
    app._tidying.submit(lambda: None).result()
    files = all_files(app.library.folder)
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(merged)
    assert all_files(app.library.folder) == files
    app.undo(undo_of(app, "raws_deleted"))
    assert shown(app, "foto-0001") == seen
    for entry in app.trash_state(""):
        if entry["kind"] == "versions":
            app.erase(entry["entries"])  # nobody needs them for this
    app.undo(merged)
    wait(app)
    assert known() == before and {one[1] for one in before.values()} == {"ready"}
    with pytest.raises(RequestError, match="changed_meanwhile"):
        app.delete_photos(["foto-0001"], seen)  # a question from another window


def test_combining_is_not_undone_after_the_trash_was_emptied(app):
    for name in ("a", "b"):
        put(app, name)
    app.merge(["a", "b"])
    app.erase(in_trash(app))
    before = all_files(app.library.folder)
    with pytest.raises(RequestError, match="cannot_undo"):
        app.undo(undo_of(app, "merged"))
    assert all_files(app.library.folder) == before
    assert len(photos(app)["a"]["scans"]) == 4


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
    app.scanner.lay(draw_photo(), 92)
    scan(app, "scan", "foto-0001")
    assert shown(app, "foto-0001")["foto-0001"] != versions[0]
    app.edit("foto-0001", 0, 1.0, [8, 8, 40, 30], (first["file"], first["version"]))
    wait(app)
    app.split("foto-0001", "foto-0001-1.tif")
    wait(app)
    with pytest.raises(RequestError, match="changed_meanwhile"):
        app.edit("foto-0001", 0, 1.0, [8, 8, 40, 30], (first["file"], first["version"]))
