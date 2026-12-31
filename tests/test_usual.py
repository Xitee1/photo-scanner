"""If the network drive is missing, nothing is written into the empty folder in its place."""

import threading
from pathlib import Path

import pytest

from photo_scanner import settings
from photo_scanner.service import Request, RequestError, Service
from photo_scanner.usual import is_remote, sees_new_mounts
from tests import test_service as drawn
from tests.conftest import until
from tests.test_service import LINEAR, connect, draw_photo, photos, scan, troubles, wait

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


class Watched:
    """A lock that tells when somebody has to wait for it."""

    def __init__(self) -> None:
        self.lock, self.somebody_waits = threading.Lock(), threading.Event()

    def __enter__(self) -> None:
        if not self.lock.acquire(blocking=False):
            self.somebody_waits.set()
            self.lock.acquire()

    def __exit__(self, *error: object) -> None:
        self.lock.release()


def test_page_gets_the_newest_state_of_the_drive_last(app, monkeypatch):
    in_album(app)
    seen, look, telling = [], app.scanner_state, Watched()
    is_old, go_on = threading.Event(), threading.Event()

    def look_slowly() -> dict:
        state = look()
        if state["wrong"] == "away":
            is_old.set()
            assert go_on.wait(20)
        return state

    monkeypatch.setattr(app, "_telling", telling)
    monkeypatch.setattr(app, "scanner_state", look_slowly)
    app.emit = lambda event: seen.append(event["wrong"]) if event["type"] == "scanner" else None
    app.library.folder.rename(app.library.folder.with_name("drive"))
    windows = [threading.Thread(target=app.look_at_library) for _ in range(2)]
    windows[0].start()
    assert is_old.wait(20)
    app.library.folder.mkdir()  # there is something again before the page knows that it was gone
    windows[1].start()
    until(lambda: telling.somebody_waits.is_set() or "empty" in seen)
    go_on.set()
    for window in windows:
        window.join()
    assert seen == ["away", "empty"] and app.wrong == "empty"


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


@pytest.fixture
def first(tmp_path, monkeypatch) -> Service:
    """The app is started for the first time."""
    monkeypatch.setattr(settings, "PHOTOS_DIR", tmp_path / "first" / "photos")
    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / "first" / "config")
    app = Service(lambda event: None)
    connect(app, LINEAR)
    return app


def test_first_start_with_an_empty_folder(first):
    """A drive may be missing there as well, so somebody is asked once."""
    assert first.scanner_state()["wrong"] == "new"
    with pytest.raises(RequestError, match="folder_new"):
        first.request(Request("photo"))
    assert not list(first.library.folder.iterdir())
    first.use_library()
    assert not first.wrong and first.library.usual.known
    assert not Service(lambda event: None).wrong


def test_first_start_with_photos_of_somebody_else(first):
    (first.library.folder / "a.tif").touch()
    assert not Service(lambda event: None).wrong


def test_choice_of_the_folder_must_be_written_down(first, monkeypatch):
    """Otherwise the app would not notice the next time that the drive is missing."""

    def full(*args: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(settings, "save", full)
    with pytest.raises(OSError):
        first.use_library()


def waiting(app: Service) -> Path:
    """The drive goes away during a scan. Returns where it is."""
    in_album(app)
    app.scanner.lay(draw_photo(seed=7), 0)
    drives = []
    app.scanner.on_line = lambda: drives or drives.append(unmount(app))
    scan(app, "photo")
    app.scanner.on_line = lambda: None
    return drives[0]


@pytest.mark.parametrize("is_restarted", [False, True])
def test_waiting_scan_belongs_to_its_drive(app, tmp_path, is_restarted):
    drive = waiting(app)
    assert app.scanner_state()["waiting"] == 1  # it is told before another folder is used
    if is_restarted:
        app = start(app)
        for _ in range(2):  # it is still told when the app has looked again
            assert troubles(app) == ["not_saved"] and app.scanner_state()["waiting"] == 1
            with pytest.raises(OSError):
                app.try_again()
    app.use_library()
    until(lambda: "scan_elsewhere" in troubles(app))
    wait(app)
    assert not list(app.library.folder.glob("*.tif")) and len(app._late()) == 1
    app.scanner.lay(draw_photo(), 0)
    scan(app, "photo")
    state = app.photos_state("")
    assert [photo["name"] for photo in state["photos"]] == ["foto-0001"] and not state["pending"]
    here = app.library.folder.rename(tmp_path / "laptop")
    drive.rename(app.library.folder)
    app.look_at_library()
    assert app.wrong == "former" and not app.scanner_state()["needs_restart"]
    app.use_library()
    until(lambda: not app._late() and len(app.library.photos("Oma")) == 2)
    wait(app)
    assert not troubles(app) and len(list(here.glob("*-1.tif"))) == 1


def test_waiting_scan_is_saved_here_if_somebody_wants_that(app):
    waiting(app)
    app.use_library()
    until(lambda: "scan_elsewhere" in troubles(app))
    app.save_here(None, "")
    wait(app)
    assert list(photos(app)) == ["foto-0001"] and not app._late() and not troubles(app)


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


@pytest.mark.parametrize("kind", ["fuse.sshfs", "nfs4", "cifs", "ext4"])
def test_knows_drives_on_other_computers(tmp_path, kind):
    mounts = tmp_path / "mountinfo"
    mounts.write_text(f"24 1 8:1 / /photos rw master:1 - {kind} nas:/x rw\n")
    assert is_remote(Path("/photos/Oma"), mounts) is (kind != "ext4")
