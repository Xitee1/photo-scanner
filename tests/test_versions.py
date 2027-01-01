"""Every earlier version of a file is kept for some days, and nobody else's work is lost."""

import os
import struct
import zlib
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import tifffile

from photo_scanner import images, orientation, sidecar
from photo_scanner.service import RequestError, Service
from tests import test_service as drawn
from tests.test_folders import put
from tests.test_service import draw_photo, files, in_trash, photos, scan, state, wait

app = drawn.app  # the fixture


def versions(app: Service, folder: str = "") -> dict[str, list[bytes]]:
    """The contents of all earlier versions by the names of the files, the oldest first."""
    trash, found = app.library.trash, {}
    for deletion in reversed(trash.deletions(folder)):
        if "versions" in deletion.details:
            for name in deletion.files:
                found.setdefault(name, []).append(trash.file(deletion.key, name).read_bytes())
    return found


def as_if_from_others(path: Path, **changes: object) -> None:
    """Another program writes a sidecar."""
    sidecar.write(path, sidecar.read(path) | changes, path)


def test_every_text_can_be_brought_back(app):
    put(app, "a")
    before = []
    for note in ("Oma", "Opa", "Ulla"):
        app.update_photo("a", None, note)
        before.append(files(app)["a.tif.xmp"])
    assert versions(app) == {"a.tif.xmp": before[:2]}
    (entry,) = app.trash_state("")
    assert (entry["kind"], entry["n"], entry["days_left"]) == ("versions", 2, 7)
    assert entry["bytes"] == sum(map(len, before[:2]))
    app.restore_versions(entry["entries"], "Earlier")
    assert sorted(path.read_bytes() for path in (app.library.folder / "Earlier").iterdir()) == (
        sorted(before[:2])
    )
    assert app.trash_state("") == [] and files(app)["a.tif.xmp"] == before[2]
    app.update_photo("a", None, "Eva")
    app.restore_versions(in_trash(app), "Earlier")  # there is such a folder already
    assert app.library.folders() == ["Earlier", "Earlier (2)"]
    with pytest.raises(RequestError, match="cannot_undo"):
        app.restore_versions(entry["entries"], "Earlier")


def test_only_what_somebody_has_entered_is_kept(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.scanner.lay(draw_photo(), 92)
    scan(app, "scan", "foto-0001")
    scan(app, "note", "foto-0001")
    assert app.trash_state("") == [] and not (app.library.folder / ".trash").exists()
    path = app.library.folder / "foto-0001.tif.xmp"
    text, rating = path.read_text(), '<xmp:Rating xmlns:xmp="x">5</xmp:Rating>'
    foreign = text.replace("<scan:Master ", f"{rating}<scan:Master ", 1)
    unknown = text.replace("<scan:Untouched>True</scan:Untouched>", "")  # from a version before
    found = [sidecar.is_untouched(path, one.encode()) for one in (text, foreign, unknown)]
    assert found == [True, False, False] and text not in (foreign, unknown)
    path.write_text(foreign)
    app.scanner.lay(draw_photo(), 182)
    scan(app, "scan", "foto-0001")
    kept = versions(app)["foto-0001.tif.xmp"]
    assert kept[0] == foreign.encode() and all(b"Rating" in one for one in kept)
    assert "Rating" in path.read_text()


@pytest.mark.parametrize("texts", [{}, {"note": "Oma"}, {"taken": ""}])
def test_texts_that_wait_for_a_scan_are_kept(tmp_path, texts):
    path = tmp_path / "a.tif.xmp"
    waiting = [{"capture": "b"}, {"capture": "c", **texts}]
    sidecar.write(path, {"untouched": True, "waiting": waiting})
    assert sidecar.is_untouched(path, path.read_bytes()) == (not texts)


def test_the_first_change_by_hand_ends_it(app):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    app.turn("foto-0001", 90)  # nobody can tell later who has turned it
    wait(app)
    turned = files(app)["foto-0001.tif.xmp"]
    app.set_done(["foto-0001"], True)
    assert versions(app)["foto-0001.tif.xmp"][-1] == turned


def test_one_entry_for_all_versions_of_a_day(app):
    for name in ("a", "b"):
        put(app, name)
        app.update_photo(name, None, "Oma")
        app.update_photo(name, None, "Opa")
    app.delete_photos(["b"])
    yesterday = datetime.now() - timedelta(days=1)
    first = min(in_trash(app))
    place = app.library.folder / ".trash"
    (place / first).rename(place / yesterday.strftime("%Y%m%d-%H%M%S-%f"))
    shown = [(entry["kind"], entry["n"], entry["days_left"]) for entry in app.trash_state("")]
    assert shown == [("photos", 1, 7), ("versions", 1, 7), ("versions", 1, 6)]
    app.erase(in_trash(app))
    assert app.trash_state("") == [] and not place.exists()


def test_a_master_is_only_erased_if_it_can_be_made_again(app, monkeypatch):
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    first = files(app)
    app.update_settings(app.settings)
    app.edit("foto-0001", 90, 1.0, [8, 8, 40, 30])
    wait(app)
    assert "foto-0001.tif" not in versions(app)  # its scan is there and the same
    raw = app.library.folder / "foto-0001-1.tif"
    images.write(raw, images.read(raw)[:, ::-1].copy(), (600, 300), "tiff")
    second = files(app)["foto-0001.tif"]
    app.edit("foto-0001", 0, 1.0, [8, 8, 40, 30])
    wait(app)
    assert versions(app)["foto-0001.tif"] == [second] and second != first["foto-0001.tif"]


DOUBTS = ["none", "more in the file", "cannot be read again", "is read differently"]


@pytest.mark.parametrize("doubt", DOUBTS)
@pytest.mark.parametrize("file_format", ["tiff", "png"])
def test_a_scan_that_is_turned_is_only_kept_if_there_is_a_doubt(
    app, monkeypatch, doubt, file_format
):
    """The new file has every pixel, so the one before would only take space."""
    app.update_settings(app.settings.model_copy(update={"file_format": file_format}))
    answers = iter([(270, 0.5)])  # at first it is not sure, so the scan is saved as it lies
    monkeypatch.setattr(orientation, "detect", lambda image: next(answers, (270, 1.0)))
    app.scanner.lay(draw_photo(), 92)
    write, read, before = app._save_scan, images.read, []
    path = app.library.folder / f"foto-0001-1{app.settings.suffix}"

    def save(one: object) -> object:
        then = write(one)
        if doubt == "more in the file" and file_format == "tiff":
            more = {"resolution": images.read_dpi(path), "description": "Oma", "metadata": None}
            tifffile.imwrite(path, images.read(path), photometric="rgb", **more)
        elif doubt == "more in the file":
            data, text = path.read_bytes(), b"tEXtTitle\0Oma"
            end = struct.pack(">I", len(text) - 4) + text + struct.pack(">I", zlib.crc32(text))
            path.write_bytes(data[:-12] + end + data[-12:])
        before.append(path.read_bytes())
        return then

    def read_again(one: Path) -> np.ndarray:
        """The file itself is only read before it is replaced, otherwise there is a copy of it."""
        picture = read(one)
        if before and one == path:
            if doubt == "cannot be read again":
                raise OSError("Input/output error")
            if doubt == "is read differently":
                picture = picture.copy()
                picture[-1, -1, 0] ^= 1
        return picture

    app._save_scan = save
    monkeypatch.setattr(images, "read", read_again)
    scan(app, "photo")
    monkeypatch.setattr(images, "read", read)
    original, now = before[0], images.read(path)
    assert path.read_bytes() != original
    (entry,) = photos(app)["foto-0001"]["scans"]
    assert versions(app).get(path.name, []) == ([] if doubt == "none" else [original])
    other = path.with_name(f"original{path.suffix}")
    other.write_bytes(original)
    assert np.array_equal(np.rot90(now, entry["turn"] // 90), images.read(other))
    if doubt == "none":
        other.unlink()
        app.turn("foto-0001", 90)
        wait(app)
        assert path.name not in versions(app) and images.read(path).shape[:2] == now.shape[1::-1]


@pytest.mark.parametrize("moment", ["before the change", "right before the end"])
def test_another_program_writes_at_the_same_time(app, monkeypatch, moment):
    """What it has changed stays, and the change by the user as well."""
    put(app, "a")
    app.update_photo("a", None, "Oma", "1965", ["Oma"])
    path, library = app.library.folder / "a.tif.xmp", app.library
    foreign = {"note": "Oma\nfrom Immich", "tags": ["Oma", "Immich"]}
    if moment == "before the change":
        read = library.read_sidecar
        monkeypatch.setattr(
            library, "read_sidecar", lambda one: (read(one), as_if_from_others(path, **foreign))[0]
        )
    else:
        stage = library.put_sidecars
        monkeypatch.setattr(
            library,
            "put_sidecars",
            lambda *some, **how: (stage(*some, **how), as_if_from_others(path, **foreign))[0],
        )
    app.describe(["a"], "1966", "Opa", ["Garten"])
    now = state(app)
    assert (now["taken"], now["tags"]) == ("1966", ["Oma", "Immich", "Garten"])
    assert now["note"] == "Oma\nfrom Immich\nOpa"
    assert any(b"Immich" in one for one in versions(app)["a.tif.xmp"])


def test_a_text_that_both_have_changed(app, monkeypatch):
    """The one of the user counts, the other one is an earlier version."""
    before = {"note": "Oma", "taken": "1965"}
    ours, theirs = {"note": "Opa", "taken": "1965"}, {"note": "Ulla", "taken": "1970", "id": "x"}
    assert sidecar.merged(before, ours, theirs) == {"note": "Opa", "taken": "1970", "id": "x"}
    assert sidecar.merged(before, {"taken": "1965"}, theirs) == {"taken": "1970", "id": "x"}
    assert sidecar.merged({}, {"tags": ["a"]}, {"tags": ["b"]}) == {"tags": ["b", "a"]}
    assert sidecar.merged({"tags": ["a", "b"]}, {"tags": ["b"]}, {"tags": ["a", "b", "c"]}) == {
        "tags": ["b", "c"]
    }


def test_versions_do_not_hold_an_empty_folder(app):
    """Otherwise it could not be deleted for a week after all photos were moved away."""
    for name in ("Oma/a", "Oma/b"):
        put(app, name)
        app.update_photo(name, None, "Oma")
        app.update_photo(name, None, "Opa")
    app.move(["Oma/a"], "")
    assert len(versions(app, "Oma")["a.tif.xmp"]) == 1  # some photos are still there
    app.move(["Oma/b"], "")
    assert {name: len(one) for name, one in versions(app).items()} == {
        "a.tif.xmp": 2,
        "b.tif.xmp": 2,
    }
    app.delete_folder("Oma")
    assert app.library.folders() == []


def test_versions_go_after_some_days(app, monkeypatch):
    put(app, "a")
    app.update_photo("a", None, "Oma")
    app.update_photo("a", None, "Opa")
    app._clean_trash()
    assert versions(app)
    monkeypatch.setattr("photo_scanner.trash.DAYS", -1)
    app._clean_trash()
    assert not versions(app) and photos(app)["a"]["note"] == "Opa"


def test_a_raw_scan_changes_right_before_the_new_master(app, monkeypatch):
    """The master is made again from the new one."""
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    path, look = app.library.folder / "foto-0001-1.tif", app._discard_master
    other = np.rot90(images.read(path), 2).copy()

    def late(*some: object) -> None:
        look(*some)
        monkeypatch.setattr(app, "_discard_master", look)
        images.write(path, other, (600, 300), "tiff")
        os.utime(path, ns=(0, 10**18))

    monkeypatch.setattr(app, "_discard_master", late)
    app.edit("foto-0001", 0, 0.0, [8, 8, 40, 30])
    wait(app)
    assert not photos(app)["foto-0001"]["busy"]
    now = images.read(path)
    assert any(np.array_equal(np.rot90(now, n), other) for n in range(4))


def test_long_names_of_versions(app):
    name = "ä" * 118
    put(app, name)
    for note in ("Oma", "Opa", "Ulla"):
        app.update_photo(name, None, note)
    app.restore_versions(in_trash(app), "Earlier")
    names = [path.name for path in (app.library.folder / "Earlier").iterdir()]
    assert len(names) == 2 and all(len(one.encode()) <= 255 for one in names)
