"""Photos that lie on the glass as they were scanned before."""

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from photo_scanner import repeats
from photo_scanner.scanner import ScannerError
from photo_scanner.service import Request, Service
from tests import test_service as drawn
from tests.test_service import (
    draw_photo,
    go_on,
    lay_together,
    names_and_scans,
    photos,
    scan,
    state,
    troubles,
    wait,
)

app = drawn.app  # the fixture
ONE, TWO, THREE = (draw_photo(80, 60, seed=seed) for seed in (1, 2, 3))


def asked(app: Service) -> list[tuple[str, list[str]]]:
    """The messages, only if the app waits for an answer."""
    if not app.scanner_state()["question"]:
        return []
    return [(one["key"], one["params"].get("name")) for one in app.scanner_state()["troubles"]]


@pytest.mark.parametrize("kind", ["auto", "photo", "scan"])
@pytest.mark.parametrize(("x", "y", "angle"), [(80, 100, 0), (120, 170, 0), (90, 120, 15)])
def test_asks_if_a_photo_lies_there_as_before(app, kind, x, y, angle):
    lay_together(app, (ONE, 80, 100, 0))
    scan(app, "auto")
    lay_together(app, (ONE, x, y, angle))
    scan(app, kind, *(["foto-0001"] if kind == "scan" else []))
    assert asked(app) == [("already_scanned", ["foto-0001"])]
    assert names_and_scans(app) == {"foto-0001": 1}
    go_on(app)
    more = {"foto-0002": 1} if kind == "photo" else {}
    assert names_and_scans(app) == {"foto-0001": 1 if more else 2} | more
    assert not troubles(app)


@pytest.mark.parametrize("angle", [90, 180, 45])
def test_a_turned_photo_gets_another_scan(app, angle):
    lay_together(app, (ONE, 80, 100, 0))
    scan(app, "auto")
    lay_together(app, (ONE, 80, 100, angle))
    scan(app, "auto")
    assert not troubles(app) and names_and_scans(app) == {"foto-0001": 2}
    lay_together(app, (ONE, 110, 150, 0))  # as at first, its file was turned meanwhile
    scan(app, "auto")
    assert asked(app) == [("already_scanned", ["foto-0001"])]


def test_leaves_out_what_was_scanned(app):
    lay_together(app, (ONE, 80, 60, 0), (TWO, 80, 150, 0))
    scan(app, "auto")
    lay_together(app, (ONE, 80, 60, 0), (TWO, 80, 150, 0), (THREE, 80, 240, 0))
    scan(app, "auto")
    assert names_and_scans(app) == {"foto-0001": 1, "foto-0002": 1, "foto-0003": 1}
    [trouble] = app.scanner_state()["troubles"]
    assert trouble["key"] == "left_out_n"
    assert sorted(trouble["params"]["name"]) == ["foto-0001", "foto-0002"]
    assert [one["left_out"] for one in app.scanner_state()["outlines"]] == [True, True, False]
    assert not app.scanner_state()["question"]
    scan(app, "auto")
    [(key, names)] = asked(app)
    assert key == "already_scanned_n" and len(names) == 3
    go_on(app)
    assert names_and_scans(app) == {"foto-0001": 2, "foto-0002": 2, "foto-0003": 2}


def moved_hand(photo: np.ndarray) -> np.ndarray:
    """The next one of a series, only a hand of 4 mm is somewhere else."""
    other = photo.copy()
    height, width = photo.shape[:2]
    cv2.circle(other, (width * 2 // 5, height // 4), round(2 * drawn.PX), (0.75, 0.6, 0.5), -1)
    return other


@pytest.mark.parametrize("kind", ["photo", "auto"])
def test_a_similar_photo_is_a_new_one(app, kind):
    lay_together(app, (ONE, 80, 100, 0))
    scan(app, kind)
    lay_together(app, (moved_hand(ONE), 80, 100, 0))
    scan(app, kind)
    assert not troubles(app) and names_and_scans(app) == {"foto-0001": 1, "foto-0002": 1}
    lay_together(app, (ONE, 80, 60, 0), (moved_hand(ONE), 80, 150, 0))
    scan(app, kind)
    assert asked(app) == [("already_scanned_n", ["foto-0001", "foto-0002"])]


@pytest.mark.parametrize("is_first", [True, False])
def test_the_next_one_of_a_series_beside_the_last_one(app, is_first):
    """The one that was scanned still lies there, as the first one on the glass or the second."""
    lay_together(app, (ONE, 80, 100, 0))
    scan(app, "auto")
    places = (60, 150) if is_first else (150, 60)
    lay_together(app, (ONE, 80, places[0], 0), (moved_hand(ONE), 80, places[1], 0))
    scan(app, "auto")
    assert troubles(app) == ["left_out"]
    assert names_and_scans(app) == {"foto-0001": 1, "foto-0002": 1}
    scan(app, "auto")
    assert asked(app) == [("already_scanned_n", ["foto-0001", "foto-0002"])]
    go_on(app)
    assert names_and_scans(app) == {"foto-0001": 2, "foto-0002": 2}


def test_no_photo_gets_two_scans_at_once(app):
    """Both prints were turned, so only the scans can be compared."""
    lay_together(app, (ONE, 80, 100, 0))
    scan(app, "auto")
    lay_together(app, (ONE, 80, 60, 180), (ONE, 80, 150, 180))
    scan(app, "auto")
    assert names_and_scans(app) == {"foto-0001": 2, "foto-0002": 1}


def test_two_prints_of_the_same_picture(app):
    lay_together(app, (ONE, 80, 60, 0))
    scan(app, "photo")
    lay_together(app, (ONE, 80, 60, 0), (ONE, 80, 150, 0))  # only one of them was scanned
    scan(app, "photo")
    assert troubles(app) == ["left_out"] and len(photos(app)) == 2


def test_a_whole_photo_takes_the_place_of_one_that_was_cut_off(app):
    lay_together(app, (ONE, 34, 100, 0))
    scan(app, "auto")
    go_on(app)
    scan(app, "auto")  # it still lies there
    assert asked(app) == [("already_scanned", ["foto-0001"]), ("at_the_edge", None)]
    lay_together(app, (ONE, 100, 100, 0))
    scan(app, "auto")
    assert not troubles(app) and state(app)["check"] == []
    assert [entry["file"] for entry in state(app)["scans"]] == ["foto-0001-2.tif"]


def test_a_new_photo_at_the_edge_beside_one_that_was_scanned(app):
    lay_together(app, (ONE, 100, 60, 0))
    scan(app, "auto")
    lay_together(app, (ONE, 100, 60, 0), (TWO, 34, 170, 0))
    scan(app, "auto")
    assert asked(app) == [("at_the_edge", None)]
    go_on(app)
    assert troubles(app) == ["left_out"]
    assert names_and_scans(app) == {"foto-0001": 1, "foto-0002": 1}


def test_nothing_was_scanned_if_it_has_failed(app, monkeypatch):
    lay_together(app, (ONE, 80, 100, 0))
    read = app.scanner.scan

    def fail(area: object, *args: object, **options: object) -> np.ndarray:
        if area != app.profile.glass:
            raise ScannerError("no answer")
        return read(area, *args, **options)

    with monkeypatch.context() as patch:
        patch.setattr(app.scanner, "scan", fail)
        scan(app, "auto")
    assert troubles(app) == ["scan_failed"] and not photos(app)
    scan(app, "auto")
    assert not troubles(app) and names_and_scans(app) == {"foto-0001": 1}


def test_notes_and_replacements_are_not_compared(app):
    lay_together(app, (ONE, 80, 100, 0))
    scan(app, "photo")
    app.request(Request("scan", "foto-0001", replace=True))
    wait(app)
    assert not troubles(app) and names_and_scans(app) == {"foto-0001": 1}
    for _ in range(2):
        scan(app, "note", "foto-0001")
    assert not troubles(app) and len(state(app)["notes"]) == 2


def test_comparing_ends_with_the_app(app, monkeypatch):
    for photo in (ONE, TWO, THREE):
        lay_together(app, (photo, 80, 100, 0))
        scan(app, "photo")
    begun, looked = threading.Event(), []

    def look(path: Path, entry: dict) -> None:
        looked.append(path)
        begun.set()
        time.sleep(0.5)

    monkeypatch.setattr(app, "_small_scan", look)
    monkeypatch.setattr(app.scanner, "close", lambda: None, raising=False)
    app.request(Request("photo"))
    assert begun.wait(20)
    app.close()
    app._comparing.shutdown()  # waits for it, like the end of the app
    assert len(looked) == 1


def test_goes_on_if_comparing_takes_too_long(app, monkeypatch):
    lay_together(app, (ONE, 80, 100, 0))
    scan(app, "auto")
    monkeypatch.setattr("photo_scanner.service.COMPARING_SECONDS", 0)
    scan(app, "auto")
    assert not troubles(app) and names_and_scans(app) == {"foto-0001": 2}


def test_finds_a_small_difference():
    size = 80, 60
    old, new = (repeats.look(photo, size) for photo in (ONE, moved_hand(ONE)))
    corners = np.array([(1, 1), (79, 1), (79, 59), (1, 59)])
    assert repeats.is_same(old, corners, old)
    assert not repeats.is_same(new, corners, old) and not repeats.is_same(old, corners, new)
