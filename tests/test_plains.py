"""The small versions for freshening up lie on the disk of the computer and are always right."""

import importlib
import threading
import time
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from photo_scanner import images, plains
from photo_scanner.service import Request, Service, _Disturbed
from tests import test_service as drawn
from tests.conftest import until
from tests.test_safety import restart
from tests.test_service import change_photo, draw_photo, last_undo, photos, scan, wait

app = drawn.app  # the fixture
LOOK = {"brightness": 10, "contrast": 60, "cast": 20}


@pytest.fixture(autouse=True)
def has_room(monkeypatch) -> None:
    monkeypatch.setattr(plains, "ROOM", 0)


def kept(app: Service) -> set[str]:
    folder = app._plains._folder
    return {path.stem for path in folder.iterdir()} if folder.exists() else set()


def keys(app: Service) -> dict[str, str]:
    found = {}
    for folder in ("", *app.library.folders()):
        for name, photo in app.library.photos(folder).items():
            if photo.master:
                found[name] = app._key_of(photo, app.library.read_sidecar(photo))
    return found


def made_again(app: Service, name: str) -> np.ndarray:
    """What the files of the photo show, without anything that was kept."""
    photo = app.library.photo(name)
    return app._make_plain(photo, app.library.read_sidecar(photo)).samples


def be_quiet(app: Service) -> None:
    """Nobody is there any more."""
    app._visited = -np.inf
    app._plain_due = 0


@pytest.mark.parametrize("is_fresh", [False, True])
@pytest.mark.parametrize("depth", [8, 16])
def test_opens_after_a_restart_without_reading_large_files(app, monkeypatch, is_fresh, depth):
    change_photo(app, depth=depth)
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    if is_fresh:
        app.freshen(["foto-0001"], LOOK)
        wait(app)
    again = restart(app)
    expected = made_again(again, "foto-0001")
    monkeypatch.setattr(images, "read", None)
    plain = again.plain("foto-0001")
    assert plain.samples.dtype == expected.dtype == (np.uint8 if depth == 8 else np.uint16)
    assert np.array_equal(plain.samples, expected)
    assert plain.picture(LOOK) and plain.suggested() and again.spot("foto-0001", 0.5, 0.5, 0.1)


def test_photos_that_are_done_need_none(app):
    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
    both = keys(app)
    assert kept(app) == set(both.values())
    app.set_done(["foto-0001"], True)
    assert kept(app) == {both["foto-0002"]}
    app._plains.clear()
    assert np.array_equal(app.plain("foto-0001").samples, made_again(app, "foto-0001"))
    be_quiet(app)
    app.add_plains()
    assert kept(app) == {both["foto-0002"]}
    app.set_done(["foto-0001"], False)
    be_quiet(app)
    app.add_plains()
    assert kept(app) == set(both.values())
    app.set_done(list(both), True)
    assert kept(app) == set()
    app.undo(last_undo(app))
    be_quiet(app)
    app.add_plains()
    assert kept(app) == set(both.values())


def test_makes_missing_ones_only_while_nobody_needs_the_app(app, monkeypatch):
    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
    app.freshen(["foto-0002"], LOOK)
    wait(app)
    both = keys(app)
    for key in both.values():
        app._plains.drop(key)
    app._plains.clear()
    monkeypatch.setattr(images, "_PATIENT_PART", 10_000)
    be_quiet(app)
    with app.attended(), pytest.raises(_Disturbed):
        app.add_plains()
    with pytest.raises(_Disturbed):  # somebody was there just now
        app.add_plains()
    for name, value in {"wrong": "away", "_current": Request("photo")}.items():
        with monkeypatch.context() as patch:
            be_quiet(app)
            patch.setattr(app, name, value)
            with pytest.raises(_Disturbed):
                app.add_plains()
    assert not kept(app)

    check, asked = app._check_undisturbed, []

    def come_in_between() -> None:
        asked.append(time.monotonic())
        if len(asked) == 20:  # while a file is read
            app._visited = time.monotonic()
        check()

    be_quiet(app)
    monkeypatch.setattr(app, "_check_undisturbed", come_in_between)
    with pytest.raises(_Disturbed):
        app.add_plains()
    assert not kept(app) and len(asked) == 20
    app._visited = -np.inf
    app.add_plains()
    assert kept(app) == set(both.values())
    for name in both:
        assert np.array_equal(app.plain(name).samples, made_again(app, name))


def test_a_photo_that_cannot_be_read_does_not_stop_the_others(app, monkeypatch):
    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
    both = keys(app)
    for key in both.values():
        app._plains.drop(key)
    be_quiet(app)
    app._look_for_plains()
    (app.library.folder / "foto-0001.tif.xmp").write_text("broken")
    monkeypatch.setattr("photo_scanner.service.PLAIN_PAUSE", 0)
    jobs = threading.Thread(target=app._keep_plains)
    jobs.start()
    until(lambda: kept(app) == {both["foto-0002"]}, lambda: kept(app))
    app._has_ended.set()
    jobs.join(20)
    assert not jobs.is_alive()


def test_a_request_is_noticed(app, monkeypatch):
    web = importlib.import_module("photo_scanner.app")
    monkeypatch.setattr(web, "service", app)
    before = app._visited
    client = TestClient(web.app, base_url="http://localhost")
    client.get("/api/scanner/live.jpg")  # comes several times a second
    assert app._visited == before
    client.get("/api/trash?folder=")
    assert app._visited > before and not app._visitors


def test_never_shows_a_wrong_one(app):
    """Whatever happens to a photo, and nothing stays of those that are gone."""

    def is_right() -> bool:
        wait(app)
        found = keys(app)
        for name in found:
            for _ in range(2):  # from the disk as well
                assert np.array_equal(app.plain(name).samples, made_again(app, name)), name
                app._plains.clear()
        be_quiet(app)
        app.add_plains()
        return kept(app) == set(found.values())

    for seed in (1, 2):
        app.scanner.lay(draw_photo(seed=seed), 2)
        scan(app, "photo")
    assert is_right()
    before = kept(app)
    app.update_photo("foto-0001", "Garden", "Oma", "1965")
    app.update_photo("foto-0002", "foto-0001")
    assert is_right() and len(before & kept(app)) == 1  # one has only another name
    app.new_folder("", "Oma")
    app.move(["Garden"], "Oma")
    before = kept(app)
    assert is_right() and kept(app) == before
    app.turn("Oma/Garden", 90)
    assert is_right()
    left, top, width, height = photos(app)["foto-0001"]["master"]["crop_mm"]
    app.edit("foto-0001", 0, 1.0, [left + 2, top, width - 9, height])
    assert is_right()
    app.freshen(["foto-0001"], LOOK)
    assert is_right()
    app.scanner.lay(draw_photo(seed=2), 181)
    scan(app, "scan", "foto-0001")
    assert is_right()
    before = keys(app)["foto-0001"]
    app.delete_photos(["foto-0001"])
    assert is_right() and before not in kept(app)
    app.scanner.lay(draw_photo(seed=3), 2)
    scan(app, "photo")  # gets the same name
    assert is_right()
    app.undo(last_undo(app))
    assert is_right() and before in kept(app)


@pytest.mark.parametrize("what", ["broken", "cut off", "full"])
def test_goes_on_without_it(app, monkeypatch, what):
    app.scanner.lay(draw_photo(), 2)
    if what == "full":
        monkeypatch.setattr(plains, "ROOM", 1 << 60)
    scan(app, "photo")
    app._plains.clear()
    if what != "full":
        [path] = app._plains._folder.iterdir()
        data = path.read_bytes()
        half = len(data) // 2
        path.write_bytes(data[:half] + (b"" if what == "cut off" else b"?" + data[half + 1 :]))
    assert np.array_equal(app.plain("foto-0001").samples, made_again(app, "foto-0001"))
    assert len(kept(app)) == (what != "full")
    app._plains.clear()
    assert np.array_equal(app.plain("foto-0001").samples, made_again(app, "foto-0001"))


def test_reads_in_parts_and_shows_the_same(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(images, "_PATIENT_PART", 1000)
    picture = np.random.default_rng(1).integers(0, 65536, (40, 30, 3)).astype(np.uint16)
    for file_format, suffix in (("tiff", ".tif"), ("tiff-zlib", ".tif"), ("png", ".png")):
        path, asked = tmp_path / f"{file_format}{suffix}", Counter()
        images.write(path, picture, None, file_format)
        with images.patiently(partial(asked.update, "a")):
            assert np.array_equal(images.read(path), picture)
        before = asked["a"]
        assert before > 5
        assert np.array_equal(images.read(path), picture) and asked["a"] == before
