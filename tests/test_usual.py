"""If the network drive is missing, nothing is written into the empty folder in its place."""

from pathlib import Path

import pytest

from photo_scanner import settings
from photo_scanner.service import Request, RequestError, Service
from photo_scanner.usual import sees_new_mounts
from tests import test_service as drawn
from tests.conftest import until
from tests.test_service import LINEAR, connect, draw_photo, photos, scan, wait

app = drawn.app  # the fixture


def start(app: Service) -> Service:
    """The app is started again, with everything that writes something at the start."""
    app.scanner.close = lambda: None
    app.close()
    events = []
    again = Service(lambda event: event["type"] == "message" and events.append(event))
    again.events = events
    connect(again, LINEAR)
    again.scanner.start = again.scanner.close = lambda: None
    again.start()
    return again


def unmount(app: Service) -> Path:
    """There is an empty folder in the place of the drive now. Returns where the drive is."""
    folder = app.library.folder
    drive = folder.with_name("drive")
    folder.rename(drive)
    folder.mkdir()
    return drive


def mount(app: Service, drive: Path) -> None:
    app.library.folder.rmdir()  # fails if anything was written there
    drive.rename(app.library.folder)


def in_album(app: Service) -> None:
    app.new_folder("", "Oma")
    app.scan_to("Oma")
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")


def test_drive_is_missing_at_the_start(app):
    in_album(app)
    app.delete_photos(["Oma/foto-0001"])
    drive = unmount(app)
    again = start(app)
    assert again.scanner_state()["wrong"] == "empty"
    with pytest.raises(RequestError, match="folder_empty"):
        again.request(Request("photo"))
    for change in (
        lambda: again.new_folder("", "Opa"),
        lambda: again.library.write_sidecar("a", {"note": "a"}),
        lambda: again.try_again(),
    ):
        with pytest.raises((OSError, RequestError)):
            change()
    again._clean_trash()
    again.scan_to("")  # the browser does this when a folder is not there
    mount(again, drive)
    again.look_at_library()
    assert not again.scanner_state()["wrong"]
    until(lambda: again.is_open)
    assert again.destination == "Oma" and again.trash_state("Oma")
    again.scanner.lay(draw_photo(), 0)
    scan(again, "photo")
    assert list(photos(again)) == ["Oma/foto-0001"]
    again.close()


@pytest.mark.parametrize("comes_back", ["after the scan", "after a restart"])
def test_drive_goes_away_while_the_app_runs(app, comes_back):
    in_album(app)
    app.scanner.lay(draw_photo(seed=7), 0)
    drives = []
    app.scanner.on_line = lambda: drives or drives.append(unmount(app))
    scan(app, "photo")
    assert app.wrong == "empty" and not list(app.library.folder.iterdir())
    assert "not_saved" in [trouble["key"] for trouble in app.scanner_state()["troubles"]]
    state = app.photos_state("Oma")
    assert state["nearest"] == "Oma"  # so the browser stays there
    again = app
    if comes_back == "after a restart":
        again = start(app)
        assert again.wrong == "empty" and list(again._shelf.scans(str(again.library.folder)))
    mount(again, drives[0])
    again.look_at_library()  # the rest goes on by itself
    until(lambda: not again._late() and len(again.library.photos("Oma")) == 2)
    wait(again)
    assert sorted(photos(again)) == ["Oma/foto-0001", "Oma/foto-0002"]
    again.scanner.close = lambda: None
    again.close()


def test_album_is_not_left_because_the_drive_is_gone(app):
    in_album(app)
    app.viewed, sent = {"Oma"}, []
    app.emit = sent.append
    drive = unmount(app)
    app.show_photos()  # nobody has looked at the folder before
    states = [event for event in sent if event["type"] == "photos"]
    assert states and all(state["nearest"] == state["folder"] == "Oma" for state in states)
    mount(app, drive)
    app.show_photos()
    assert sent[-1]["photos"][0]["name"] == "Oma/foto-0001" and app.destination == "Oma"


def test_another_folder_on_purpose(app, tmp_path):
    in_album(app)
    unmount(app)
    (app.library.folder / "picture.txt").touch()
    again = start(app)
    assert again.wrong == "other"
    again.use_library()
    assert not again.wrong and again.destination == ""
    again.scanner.lay(draw_photo(), 0)
    scan(again, "photo")
    assert list(photos(again)) == ["foto-0001"]
    third = start(again)
    assert not third.wrong
    third.close()


def test_folder_was_moved_with_everything_in_it(app, tmp_path, monkeypatch):
    in_album(app)
    app.library.folder.rename(tmp_path / "new")
    monkeypatch.setattr(settings, "PHOTOS_DIR", tmp_path / "new")
    again = Service(lambda event: None)
    assert not again.wrong and again.destination == "Oma"


def test_first_start(app):
    """Nobody is asked anything, and an empty folder stays empty until there is a scan."""
    assert not app.wrong and not list(app.library.folder.iterdir())
    again = start(app)
    assert not again.wrong and not list(app.library.folder.iterdir())
    again.close()


@pytest.mark.parametrize("is_empty", [False, True])
def test_version_before_without_an_id(app, is_empty):
    in_album(app)
    (app.library.folder / ".photo-scanner" / "id").unlink()
    app._remember_usual("")
    if is_empty:  # the previews tell that there were photos
        unmount(app)
    again = start(app)
    assert again.wrong == ("empty" if is_empty else "")
    assert bool(again.library.usual.known) is not is_empty
    again.close()


def test_only_the_settings_are_new(app):
    in_album(app)
    for path in settings.CONFIG_DIR.glob("folders.yaml"):
        path.unlink()
    again = Service(lambda event: None)
    known = again.library.usual.known
    again.open_library()
    assert not again.wrong and not known and again.library.usual.known == app.library.usual.known


@pytest.mark.parametrize(
    ("line", "is_seen"),
    [
        ("1033 1001 8:1 /home/me/Scans /photos rw,relatime - ext4 /dev/sda1 rw", False),
        ("1033 1001 8:1 /home/me/Scans /photos rw,relatime master:1 - ext4 /dev/sda1 rw", True),
        ("1033 1001 8:1 /home/me/Scans /other rw,relatime - ext4 /dev/sda1 rw", True),
    ],
)
def test_knows_if_a_drive_can_appear_later(tmp_path, line, is_seen):
    mounts = tmp_path / "mountinfo"
    mounts.write_text(f"24 1 8:1 / / rw,relatime shared:1 - ext4 /dev/sda1 rw\n{line}\n")
    assert sees_new_mounts(Path("/photos/Oma"), mounts) is is_seen
