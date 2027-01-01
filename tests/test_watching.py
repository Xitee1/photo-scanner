"""The page follows changes that other programs make in the folders."""

import asyncio
import importlib
import os
import shutil
import threading
import time

import pytest
from fastapi.testclient import TestClient
from watchfiles import Change

from photo_scanner import library
from tests import test_folders, test_service
from tests.conftest import soon
from tests.test_folders import make, put

app = test_service.app  # the fixtures
web = test_folders.web


@pytest.fixture
def module():
    return importlib.import_module("photo_scanner.app")


def names(socket, folder: str, wanted: list[str]) -> list[str]:
    """The photos that a window shows of a folder, as soon as they are the wanted ones."""

    def follow() -> list[str]:
        shown = None
        while shown != wanted:
            event = socket.receive_json()
            if event["type"] == "photos" and event["folder"] == folder:
                shown = [photo["name"] for photo in event["photos"]]
        return shown

    return soon(follow)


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


@pytest.mark.parametrize("has_begun", [False, True])
@pytest.mark.parametrize("folder", ["B", "B/C"])
def test_an_open_folder_is_deleted_before_it_is_watched(
    app, web, module, monkeypatch, has_begun, folder
):
    """A window has just gone there, and only the folder above it is watched yet. ``has_begun``
    tells whether it has already told something."""
    (app.library.folder / folder).mkdir(parents=True)
    is_gone = threading.Event()

    async def watch(*paths, stop_event, **options):
        if has_begun:
            yield set()
        while not is_gone.is_set() and not stop_event.is_set():
            await asyncio.sleep(0.01)
        yield {(Change.deleted, str(app.library.folder / "B"))}
        await stop_event.wait()  # nothing else happens

    monkeypatch.setattr(module, "awatch", watch)
    with web.websocket_connect("/api/events") as socket:
        # The app watches the folders that were open when it has begun, until something happens.
        assert names(socket, "", []) == []
        socket.send_json({"folder": folder})
        assert names(socket, folder, []) == []
        shutil.rmtree(app.library.folder / "B")
        is_gone.set()

        def nearest() -> str:
            while (event := socket.receive_json())["type"] != "photos" or event[
                "nearest"
            ] == folder:
                pass
            return event["nearest"]

        assert soon(nearest) == ""


def test_a_new_photo_is_seen_although_something_else_is_told_first(app, web, module, monkeypatch):
    """It came before its folder was watched, so nobody tells it. Sidecars are not read again."""
    put(app, "B/foto-0001")
    app.library.write_sidecar("B/foto-0001", {"note": "Oma"})
    old = time.time() - 100
    for path in (app.library.folder / "B").iterdir():
        os.utime(path, (old, old))
    read, sidecars = library._read, []
    monkeypatch.setattr(library, "_read", lambda path: (sidecars.append(path.name), read(path))[1])

    async def watch(*paths, stop_event, **options):
        if app.library.folder / "B" not in paths:
            while "B" not in app.viewed and not stop_event.is_set():
                await asyncio.sleep(0.01)
            yield set()
            return
        put(app, "B/foto-0002")
        yield {(Change.added, str(app.library.folder / "other.txt"))}
        await stop_event.wait()  # nothing else happens

    monkeypatch.setattr(module, "awatch", watch)
    with web.websocket_connect("/api/events") as socket:
        assert names(socket, "", []) == []
        socket.send_json({"folder": "B"})
        both = ["B/foto-0001", "B/foto-0002"]
        assert names(socket, "B", both) == both
    assert sidecars.count("foto-0001.tif.xmp") == 1


def test_the_folder_is_still_watched_after_a_failure(app, web, module, monkeypatch, caplog):
    monkeypatch.setattr(module, "PAUSE", 0.1)
    caplog.set_level("INFO", "photo_scanner")
    show, failures = app.show_photos, []
    with web.websocket_connect("/api/events") as socket:
        assert names(socket, "", []) == []
        time.sleep(2)  # until it is watched

        def fail() -> None:
            failures.append(1)
            if len(failures) < 3:
                raise OSError("The NAS is gone")
            show()

        monkeypatch.setattr(app, "show_photos", fail)
        put(app, "foto-0001")
        assert names(socket, "", ["foto-0001"]) == ["foto-0001"]
        put(app, "foto-0002")
        assert names(socket, "", ["foto-0001", "foto-0002"]) == ["foto-0001", "foto-0002"]
    lines = [record.getMessage() for record in caplog.records if "watch" in record.getMessage()]
    assert lines == [
        "Cannot watch the folders: The NAS is gone",
        "The folders are watched again",
    ]


@pytest.mark.parametrize("after_first_change", [False, True])
def test_the_app_ends_at_once(app, module, monkeypatch, after_first_change):
    """Shutdown must wake the watcher even if no more changes arrive."""
    waiting, stopped = threading.Event(), threading.Event()

    async def watch(*paths, stop_event, **options):
        if after_first_change:
            yield set()
        waiting.set()
        await stop_event.wait()
        stopped.set()  # cancelling the task instead used to hold up shutdown

    monkeypatch.setattr(module, "awatch", watch)
    monkeypatch.setattr(module, "service", app)
    app.start = lambda: None  # do not look for scanners
    app.scanner.close = lambda: None
    with TestClient(module.app):
        assert waiting.wait(30)
    assert stopped.is_set()


def test_changes_of_other_computers_are_seen(app, web, module, monkeypatch):
    """A network drive does not tell them, so the app looks at the time of the folder."""

    async def silent(*paths, stop_event, **options):
        while not stop_event.is_set():
            await asyncio.sleep(0.05)
            yield set()

    monkeypatch.setattr(module, "awatch", silent)
    monkeypatch.setattr(module, "is_remote", lambda path: True)
    with web.websocket_connect("/api/events") as socket:
        assert names(socket, "", []) == []
        time.sleep(1)  # until it is watched
        put(app, "foto-0001")
        assert names(socket, "", ["foto-0001"]) == ["foto-0001"]
