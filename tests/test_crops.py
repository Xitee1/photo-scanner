"""Looking for the edges of saved photos again."""

import re
from dataclasses import replace

import pytest

from photo_scanner import processing
from photo_scanner.errors import RequestError
from photo_scanner.service import Service
from tests import test_service as drawn
from tests.test_service import draw_photo, go_on, last_undo, photos, scan, state, wait
from tests.test_service import lay_together as lay

app = drawn.app  # the fixture
OLD = ("capture", "written")  # what an earlier version has not written down


def scan_as_before(app: Service, monkeypatch, *seeds: int) -> None:
    """Photos of an earlier version that kept some of the lid and took them for cut off ones."""
    find = processing.find_geometry

    def find_more(*args: object) -> processing.Geometry:
        found = find(*args)
        left, top, width, height = found.crop
        return replace(found, crop=(left, top, width, height + 4), is_unsure=True, is_whole=False)

    with monkeypatch.context() as patch:
        patch.setattr(processing, "find_geometry", find_more)
        for seed in seeds:
            app.scanner.lay(draw_photo(seed=seed), 1)
            scan(app, "photo")
    for name in photos(app):
        photo = app.library.photo(name)
        sidecar = app.library.read_sidecar(photo)
        for key in ("master_file", "master_digest"):
            sidecar.pop(key)
        sidecar["master"].pop("combined_from")
        [entry] = sidecar["scans"]
        for key in OLD:
            entry.pop(key, None)
        entry["cut_off"] = True
        app.library.write_sidecar(name, sidecar, photo)


def shown(app: Service) -> dict[str, str]:
    return {name: photo["version"] for name, photo in photos(app).items()}


def test_finds_the_crops_of_several_photos_again(app, monkeypatch):
    scan_as_before(app, monkeypatch, 1, 2)
    app.scanner.lay(draw_photo(seed=3), 1)
    scan(app, "photo")
    right = photos(app)["foto-0003"]["master"]
    left, top, width, height = photos(app)["foto-0002"]["master"]["crop_mm"]
    app.edit("foto-0002", 90, 0, [left, top, width - 5, height])
    app.turn("foto-0001", 180)
    app.update_photo("foto-0001", note="Oma", taken="1965", tags=["Family"])
    look = {"brightness": 10, "contrast": 20, "cast": 0}
    wait(app)
    app.freshen(["foto-0001"], look)
    wait(app)
    # Turning and freshening have made the first master again, so give it its old crop back.
    before = photos(app)
    by_hand = before["foto-0002"]["master"]
    old = scan_crop(app, "foto-0001", height)

    app.detect_crops(shown(app), shown(app))
    wait(app)
    after = photos(app)
    first = after["foto-0001"]
    assert first["check"] == [] and not first["master"]["edited"]
    assert first["master"]["size_mm"] == pytest.approx([51.5, 36.5], abs=0.6)
    assert first["master"]["turn"] == before["foto-0001"]["master"]["turn"]
    assert first["master"]["freshen"] == before["foto-0001"]["master"]["freshen"]
    assert (first["note"], first["taken"], first["tags"]) == ("Oma", "1965", ["Family"])
    assert after["foto-0002"]["master"] == by_hand and after["foto-0003"]["master"] == right
    [told] = [event for event in app.events if event["key"].startswith("crop")]
    assert told["key"] == "crop_changed"

    app.undo(last_undo(app))
    wait(app)
    assert state(app)["master"]["crop_mm"] == old
    app.detect_crops(shown(app), shown(app))
    wait(app)
    assert state(app)["master"]["crop_mm"] == old  # somebody wanted this one
    assert app.events[-1]["key"] == "crops_unchanged"


def scan_crop(app: Service, name: str, height: float) -> list[float]:
    photo = app.library.photo(name)
    sidecar = app.library.read_sidecar(photo)
    left, top, width, _ = sidecar["master"]["crop_mm"]
    crop = [left, top, width, height]
    sidecar["master"].update(crop_mm=crop, automatic={"angle": 0, "crop_mm": crop}, edited=False)
    sidecar["scans"][0]["cut_off"] = True
    app.library.write_sidecar(name, sidecar, photo)
    return crop


def test_the_editor_gets_the_crop_of_today(app, monkeypatch):
    scan_as_before(app, monkeypatch, 1)
    assert set(state(app)["check"]) == {"cut_off", "crop"}
    before = state(app)["master"]
    found = app.detect("foto-0001")
    assert found["crop_mm"][3] == pytest.approx(before["crop_mm"][3] - 4, abs=0.1)
    app.edit("foto-0001", before["turn"], found["angle"], found["crop_mm"])
    wait(app)
    photo = state(app)
    assert photo["check"] == [] and not photo["master"]["edited"]
    assert photo["master"]["crop_mm"] == found["crop_mm"]


def test_a_photo_that_was_really_cut_off_stays_marked(app):
    lay(app, (draw_photo(80, 60), 34, 100, 0))
    scan(app, "photo")
    go_on(app)
    before = state(app)["master"]
    app.detect_crops(["foto-0001"])
    wait(app)
    assert state(app)["check"] == ["cut_off"] and state(app)["master"] == before
    assert app.events[-1]["key"] == "crops_unchanged"


def test_only_the_mark_changes(app):
    app.scanner.lay(draw_photo(), 1)
    scan(app, "photo")
    photo = app.library.photo("foto-0001")
    sidecar = app.library.read_sidecar(photo)
    sidecar["scans"][0]["cut_off"] = True
    app.library.write_sidecar("foto-0001", sidecar, photo)
    before = photo.master.stat().st_mtime_ns
    app.detect_crops(["foto-0001"])
    wait(app)
    assert state(app)["check"] == [] and photo.master.stat().st_mtime_ns == before
    app.undo(last_undo(app))
    assert state(app)["check"] == ["cut_off"]


def test_refuses_photos_that_are_not_the_shown_ones(app):
    app.scanner.lay(draw_photo(), 1)
    scan(app, "photo")
    old = shown(app)
    app.scanner.lay(draw_photo(), 181)
    scan(app, "scan", "foto-0001")  # in another window
    with pytest.raises(RequestError, match="changed_meanwhile"):
        app.detect_crops(old, old)
    assert not app.is_working


def test_there_is_no_crop_without_raw_scans(app):
    app.scanner.lay(draw_photo(), 1)
    scan(app, "photo")
    app.delete_raws(["foto-0001"])
    wait(app)
    app.detect_crops(["foto-0001"])
    assert re.match("raws_gone|no_scans", app.events[-2]["key"])
    with pytest.raises(RequestError, match="raws_gone|no_scans"):
        app.detect("foto-0001")
