"""The page follows changes that other programs make in the folders."""

import importlib
import threading
import time

import pytest
from fastapi.testclient import TestClient

from tests import test_folders, test_service
from tests.test_folders import make, put

app = test_service.app  # the fixtures
web = test_folders.web


@pytest.fixture
def module():
    return importlib.import_module("photo_scanner.app")


def names(socket, folder: str, wanted: list[str], seconds: float = 15) -> list[str]:
    """The photos that a window shows of a folder, as soon as they are the wanted ones."""
    seen: list[list[str]] = []

    def follow() -> None:
        while not seen or seen[-1] != wanted:
            event = socket.receive_json()
            if event["type"] == "photos" and event["folder"] == folder:
                seen.append([photo["name"] for photo in event["photos"]])

    thread = threading.Thread(target=follow, daemon=True)
    thread.start()
    thread.join(seconds)
    return seen[-1] if seen else []


def test_a_change_before_the_folder_is_watched(app, web, module, monkeypatch):
    make(app, "A")
    watch = module.awatch

    def late(*paths, **options):
        if app.library.folder / "A" in paths:
            put(app, "A/foto-0001")  # after the window got the photos, and nobody is watching yet
        return watch(*paths, **options)

    monkeypatch.setattr(module, "awatch", late)
    with web.websocket_connect("/api/events?folder=A") as socket:
        assert names(socket, "A", ["A/foto-0001"]) == ["A/foto-0001"]


def test_the_folder_is_still_watched_after_a_failure(app, web, module, monkeypatch, caplog):
    monkeypatch.setattr(module, "PAUSE", 0.1)
    caplog.set_level("INFO", "photo_scanner")
    emit, failures = app.emit_photos, []
    with web.websocket_connect("/api/events") as socket:
        assert names(socket, "", []) == []
        time.sleep(2)  # until it is watched

        def fail() -> None:
            failures.append(1)
            if len(failures) < 3:
                raise OSError("The NAS is gone")
            emit()

        monkeypatch.setattr(app, "emit_photos", fail)
        put(app, "foto-0001")
        assert names(socket, "", ["foto-0001"]) == ["foto-0001"]
        put(app, "foto-0002")
        assert names(socket, "", ["foto-0001", "foto-0002"]) == ["foto-0001", "foto-0002"]
    lines = [record.getMessage() for record in caplog.records if "watch" in record.getMessage()]
    assert lines == [
        "Cannot watch the folders: The NAS is gone",
        "The folders are watched again",
    ]


@pytest.mark.parametrize("wait", [0, 1.5])
def test_the_app_ends_at_once(web, module, wait):
    """The watcher used to hold it up for five seconds, and Docker only waits for ten."""
    with TestClient(module.app) as client:
        client.get("/")
        time.sleep(wait)
        begun = time.monotonic()
    assert time.monotonic() - begun < 1
