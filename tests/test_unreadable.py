"""One broken file or a NAS that is gone for a moment only affects what belongs to it."""

import pytest

from photo_scanner.service import Request, RequestError
from tests import test_folders, test_service
from tests.conftest import draw_photo, soon
from tests.test_folders import put
from tests.test_service import scan, wait

app = test_service.app  # the fixtures
web = test_folders.web

NO_METADATA = b"<svg/>"
WRONG = (
    b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><r:RDF xmlns:r="http://www.w3.org/1999/02/22-rdf-syntax-'
    b'ns#"><r:Description xmlns:s="https://github.com/Xitee1/photo-scanner/ns/">'
    b"<s:Scans>many</s:Scans></r:Description></r:RDF></x:xmpmeta>"
)


def shown(app) -> dict[str, bool]:
    return {photo["name"]: photo["unreadable"] for photo in app.photos_state()["photos"]}


def key_of(call, *args, **options) -> str:
    with pytest.raises(RequestError) as error:
        call(*args, **options)
    return error.value.key


@pytest.fixture
def broken(app):
    """Another program has written only half of the data of the last photo."""
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.scanner.lay(draw_photo(seed=2), 2)
    scan(app, "photo")
    path = app.library.folder / "foto-0002.tif.xmp"
    app.whole = path.read_bytes()
    path.write_bytes(app.whole[:-200])
    app.events.clear()
    return path


def test_only_this_photo_is_affected(app, broken):
    before = broken.read_bytes()
    assert shown(app) == {"foto-0001": False, "foto-0002": True}
    for change in (
        lambda: app.request(Request("scan", "foto-0002")),
        lambda: app.request(Request("note", "foto-0002")),
        lambda: app.turn("foto-0002", 90),
    ):
        assert key_of(change) == "unreadable"
    app.scanner.lay(draw_photo(seed=3), 2)
    scan(app, "auto")
    assert shown(app) == {"foto-0001": False, "foto-0002": True, "foto-0003": False}
    assert broken.read_bytes() == before
    broken.write_bytes(app.whole)
    assert not any(shown(app).values())


@pytest.mark.parametrize("content", [b"", b"<x:xmp", NO_METADATA, WRONG])
def test_nothing_is_written_to_a_broken_file(app, content):
    for name in ("good", "bad"):
        put(app, name)
    for name in ("bad", "gone"):  # the second one belongs to no photo
        (app.library.folder / f"{name}.tif.xmp").write_bytes(content)
    assert shown(app) == {"good": False, "bad": True}
    for change in (
        lambda: app.update_photo("bad", None, "Oma", None, None),
        lambda: app.describe(["good", "bad"], "", "Oma", []),
    ):
        assert key_of(change) == "unreadable"
    assert (app.library.folder / "bad.tif.xmp").read_bytes() == content
    app.update_photo("good", None, "Opa", None, None)
    assert [photo["note"] for photo in app.photos_state()["photos"]] == ["", "Opa"]


def test_a_note_does_not_go_to_the_photo_before(app, broken):
    """The last photo is still the last one."""
    assert app.photos_state()["noted"] == "foto-0002"
    buttons = {"3": "note"}
    app.update_scanner_settings(app.profile.settings.model_copy(update={"buttons": buttons}))
    app._on_button("3")
    wait(app)
    assert [event["key"] for event in app.events] == ["unreadable"]
    assert [photo["notes"] for photo in app.photos_state()["photos"]] == [[], []]


def test_the_page_opens_and_says_what_it_cannot_change(app, web):
    put(app, "foto-0001")
    (app.library.folder / "foto-0001.tif.xmp").write_text("<x:xmp")
    with web.websocket_connect("/api/events") as socket:
        while (event := soon(socket.receive_json))["type"] != "photos":
            pass
    assert event["photos"][0]["unreadable"]
    answer = web.patch("/api/photos/foto-0001", json={"note": "Oma"})
    assert (answer.status_code, answer.json()["key"]) == (409, "unreadable")
    assert answer.json()["params"] == {"file": "foto-0001.tif.xmp"}


def test_a_folder_that_cannot_be_read_for_a_moment(app, monkeypatch):
    put(app, "foto-0001")
    read, is_gone = app.library._list, True

    def fail(folder: str) -> tuple:
        if is_gone:
            raise OSError("Input/output error")
        return read(folder)

    monkeypatch.setattr(app.library, "_list", fail)
    app.viewed = {""}
    app.events.clear()
    for _ in range(3):  # told once
        app.show_photos()
    app._on_button("2")
    assert [event["key"] for event in app.events] == ["folder_not_read"] * 2
    assert list(app.failing) == [""]
    is_gone = False
    app.show_photos()
    assert not app.failing and shown(app) == {"foto-0001": False}
