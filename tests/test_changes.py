"""Several files change together, or none of them."""

import json
import os
import shutil
from pathlib import Path

import pytest

from photo_scanner import settings
from photo_scanner.changes import FOLDER, Change, Changes


class Cut(BaseException):
    """The power is gone, nothing more can be done."""


BEFORE = {
    "a.tif": "picture",
    "a.tif.xmp": "sidecar",
    "a-1.tif": "scan 1",
    "a-2.tif": "scan 2",
    ".trash/1/list": "list",
    ".trash/1/b.tif": "deleted",
}
AFTER = {
    "a.tif": "new picture",
    "a.tif.xmp": "new sidecar",
    "a-1.tif": "new scan",
    "a-3.tif": "scan 2",
    "b.tif": "deleted",
    ".trash/2/list": "new list",
    ".trash/2/a-1.tif": "scan 1",
}


def lay_files(base: Path) -> None:
    shutil.rmtree(base, ignore_errors=True)
    for name, text in BEFORE.items():
        settings.make_folder((base / name).parent)
        (base / name).write_text(text)


def contents(base: Path) -> dict[str, str]:
    paths = (path for path in base.rglob("*") if path.is_file())
    return {str(path.relative_to(base)): path.read_text() for path in paths}


def write(change: Change, place: Path, text: str) -> None:
    temporary = place.with_name(f".{place.name}.new")
    settings.write_text(temporary, text)
    change.replace(temporary, place)


def change_all(base: Path) -> None:
    with Changes(base).begin() as change:
        trash = base / ".trash"
        change.make_folder(trash / "2")
        write(change, trash / "2/list", "new list")
        change.move(base / "a-1.tif", trash / "2/a-1.tif")
        write(change, base / "a-1.tif", "new scan")
        change.move(base / "a-2.tif", base / "a-3.tif")
        write(change, base / "a.tif", "new picture")
        write(change, base / "a.tif.xmp", "new sidecar")
        change.move(trash / "1/b.tif", base / "b.tif")
        change.remove(trash / "1/list")
        change.left.append(trash / "1")


@pytest.mark.parametrize("error", [Cut, OSError])
def test_nothing_is_left_half_done(tmp_path, monkeypatch, error):
    """Stops before every single step on the disk, once for good and once only for a moment."""
    base, results = tmp_path / "photos", []
    steps, stop, used = [], 0, 1

    def stopping(step):
        def run(*args, **kwargs):
            steps.append(step)
            if len(steps) == stop:
                raise error("no further")
            return step(*args, **kwargs)

        return run

    for name in ("rename", "replace", "unlink", "rmdir", "mkdir", "write_text"):
        monkeypatch.setattr(Path, name, stopping(getattr(Path, name)))
    while used >= stop:
        steps, stop = [None] * 1000, stop + 1
        lay_files(base)
        steps = []
        try:
            change_all(base)
            told = AFTER
        except OSError:
            told = BEFORE
        except Cut:
            told = None
        used, steps = len(steps), [None] * 1000  # everything works again
        Changes(base).finish()
        found = contents(base)
        if told is None:  # new files that nobody knows of may be left, but they are hidden
            shown = {name: text for name, text in found.items() if "new" not in Path(name).suffix}
            shown = {name: text for name, text in shown.items() if not name.endswith(".part")}
            assert shown in (BEFORE, AFTER)
            results.append(shown == AFTER)
        else:
            assert found == told
            results.append(told == AFTER)
        assert not (base / FOLDER).exists() or not any((base / FOLDER).glob("*.json"))
    assert len(results) > 25 and results == sorted(results)  # first back, then on
    assert set(results) == {False, True}


def test_disk_is_gone_for_a_while(tmp_path, monkeypatch):
    base, away, changes = tmp_path / "photos", tmp_path / "away", Changes(tmp_path / "photos")
    lay_files(base)
    rename = Path.rename

    def pull_the_plug(path: Path, new: Path) -> Path:
        if path.name == "a-2.tif":
            rename(base, away)
        return rename(path, new)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", pull_the_plug)
        with pytest.raises(OSError), changes.begin() as change:
            change.move(base / "a-1.tif", base / "c-1.tif")
            change.move(base / "a-2.tif", base / "c-2.tif")
    assert changes.is_stuck and (away / "c-1.tif").exists()
    with pytest.raises(OSError), changes.begin():
        raise AssertionError("it must not begin")
    away.rename(base)
    changes.finish()
    assert contents(base) == BEFORE and not changes.is_stuck


def test_nothing_is_overwritten(tmp_path):
    base = tmp_path / "photos"
    lay_files(base)
    with pytest.raises(FileExistsError), Changes(base).begin() as change:
        write(change, base / "a.tif.xmp", "new sidecar")
        change.move(base / "a-1.tif", base / "b.tif")
        change.move(base / "a.tif", base / "a-2.tif")
    assert contents(base) == BEFORE


def test_files_of_others_stay(tmp_path, monkeypatch):
    """Another program puts a file there before the app is started again."""
    base = tmp_path / "photos"
    lay_files(base)
    rename = Path.rename

    def cut(path: Path, new: Path) -> Path:
        if path.name == "a-2.tif":
            raise Cut
        return rename(path, new)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", cut)
        with pytest.raises(Cut), Changes(base).begin() as change:
            change.move(base / "a-1.tif", base / "c-1.tif")
            change.move(base / "a-2.tif", base / "c-2.tif")
    (base / "a-1.tif").write_text("from somebody else")
    Changes(base).finish()
    found = contents(base)
    assert found["a-1.tif"] == "from somebody else" and found["c-1.tif"] == "scan 1"


def test_list_was_cut_off(tmp_path):
    base = tmp_path / "photos"
    lay_files(base)
    settings.make_folder(base / FOLDER)
    (base / FOLDER / "begun.json").write_text(json.dumps({"moves": []})[:5])
    Changes(base).finish()
    assert contents(base) == BEFORE and FOLDER not in os.listdir(base)
