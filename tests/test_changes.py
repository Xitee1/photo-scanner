"""Several files change together, or none of them, whenever something fails."""

import contextlib
import errno
import json
import os
import shutil
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from photo_scanner import changes, settings
from photo_scanner.changes import (
    FOLDER,
    Change,
    Changes,
    Outdated,
    Unsettled,
    is_staging,
    size_and_time,
)
from photo_scanner.trash import Trash

KEY = "20261231-000000-000000"
# All have the same length, so a size tells nothing.
BEFORE = {
    "a.tif": "old master",
    "a.tif.xmp": "old text  ",
    "a-1.tif": "old scan 1",
    "a-2.tif": "old scan 2",
}
AFTER = {
    "a.tif": "new master",
    "a.tif.xmp": "new text  ",
    "a-1.tif": "new scan 1",
    "a-3.tif": "old scan 2",
    "b.tif": "was erased",
}


class Cut(BaseException):
    """The power is gone, nothing more can be done."""


class Steps:
    """Every step on the disk, and one of them goes wrong."""

    def __init__(self, monkeypatch) -> None:
        self.number, self.stop, self.how = 0, 0, "never"
        self.lock = threading.Lock()
        for name in ("rename", "replace", "unlink", "rmdir", "mkdir", "write_text"):
            monkeypatch.setattr(Path, name, self._wrap(getattr(Path, name)))
        monkeypatch.setattr(changes, "rename", self._wrap(changes.rename))
        monkeypatch.setattr("photo_scanner.trash.rename", changes.rename)
        monkeypatch.setattr(os, "fsync", self._wrap(lambda file: None))

    def _wrap(self, step: Callable) -> Callable:
        def run(*args: object, **options: object) -> object:
            with self.lock:  # some are done at once
                self.number += 1
                is_wrong = self.number == self.stop
            if not is_wrong:
                return step(*args, **options)
            if self.how == "lost answer":
                step(*args, **options)
            if self.how == "cut":
                raise Cut
            raise OSError(errno.EIO, "Input/output error")

        return run

    def go_wrong(self, how: str, stop: int) -> None:
        self.number, self.stop, self.how = 0, stop, how

    def go_right(self) -> int:
        """Returns how many steps there were."""
        self.stop = 0
        return self.number


def lay_files(base: Path) -> Changes:
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir()
    for name, text in BEFORE.items():
        (base / name).write_text(text)
    all_changes = start(base)
    with all_changes.begin() as change:
        (base / "b.tif").write_text("was erased")
        all_changes._trash.put(change, KEY, [base / "b.tif"], {"photos": {"b": ["b.tif"]}})
    return all_changes


def start(base: Path) -> Changes:
    return Changes(base, Trash(base))


def replace(change: Change, place: Path, text: str, old: str = "is a version") -> None:
    temporary = change.stage(place.parent, place.suffix)
    temporary.write_text(text)
    if old == "can be made again":
        change.retire(place)
    else:
        change.discard(place, is_version=old == "is a version")
    change.add(temporary, place)


def change_all(all_changes: Changes, base: Path) -> None:
    trash = all_changes._trash
    with all_changes.begin() as change:
        replace(change, base / "a-1.tif", "new scan 1", "is shown")
        change.move(base / "a-2.tif", base / "a-3.tif")
        replace(change, base / "a.tif", "new master", "can be made again")
        replace(change, base / "a.tif.xmp", "new text  ")
        change.move(trash.file(KEY, "b.tif"), base / "b.tif")
        trash.remove(change, KEY)


def shown(base: Path) -> dict[str, str]:
    paths = [path for path in base.iterdir() if path.name[0] != "." and path.is_file()]
    return {path.name: path.read_text() for path in paths}


def check(base: Path) -> bool:
    """Everything is as before, or as it should be. Returns which of them."""
    trash = Trash(base)
    deleted, versions = {}, {}
    for deletion in trash.deletions():
        group = versions if "versions" in deletion.details else deleted
        group |= {name: trash.file(deletion.key, name).read_text() for name in deletion.files}
    has_happened = shown(base) == AFTER
    assert shown(base) in (BEFORE, AFTER)
    assert deleted == ({"a-1.tif": "old scan 1"} if has_happened else {"b.tif": "was erased"})
    assert versions == ({"a.tif.xmp": "old text  "} if has_happened else {})
    for deletion in trash.deletions():
        trash.check(deletion.key)
    assert not (base / FOLDER).exists() or not list((base / FOLDER).glob("[!.]*.json"))
    return has_happened


@pytest.mark.parametrize("how", ["error", "lost answer"])
def test_one_step_goes_wrong(tmp_path, monkeypatch, how):
    base, steps = tmp_path / "photos", Steps(monkeypatch)
    results, stop, used = [], 0, 1
    while used >= stop:
        all_changes, stop = lay_files(base), stop + 1
        steps.go_wrong(how, stop)
        try:
            change_all(all_changes, base)
            told = True
        except Unsettled:
            told = None
        except OSError:
            told = False
        used = steps.go_right()
        all_changes.settle()
        results.append(check(base))
        assert told in (None, results[-1])  # it never says anything that is not true
        assert not [path for path in base.rglob("*") if is_staging(path)]
    assert len(results) > 30 and set(results) == {False, True}


def test_power_is_cut_twice(tmp_path, monkeypatch):
    """At every step, and then again at every step of the recovery."""
    base, steps = tmp_path / "photos", Steps(monkeypatch)
    results, stop, second, is_complete = [], 1, 0, False
    while not is_complete:
        all_changes, second = lay_files(base), second + 1
        steps.go_wrong("cut", stop)
        with contextlib.suppress(Cut):
            change_all(all_changes, base)
            is_complete = True
        steps.go_right()
        steps.go_wrong("cut", second)
        with contextlib.suppress(Cut):
            start(base).settle()
        if steps.go_right() < second:  # the recovery has come to its end
            stop, second = stop + 1, 0
        all_changes = start(base)
        all_changes.settle()
        results.append(check(base))
        assert all_changes.settle() is None
    assert len(results) > 300 and set(results) == {False, True}


def test_drive_is_gone_for_a_while(tmp_path, monkeypatch):
    base, away = tmp_path / "photos", tmp_path / "away"
    all_changes, rename = lay_files(base), changes.rename

    def pull_the_plug(old: Path, new: Path) -> None:
        if old.name == "a-2.tif":
            base.rename(away)
        rename(old, new)

    with monkeypatch.context() as patch:
        patch.setattr(changes, "rename", pull_the_plug)
        patch.setattr(all_changes, "_check", lambda: os.listdir(base))
        with pytest.raises(Unsettled):
            change_all(all_changes, base)
        with pytest.raises(OSError), all_changes.begin():
            raise AssertionError("it must not begin")
    away.rename(base)
    assert not all_changes.is_settled and all_changes.settle() == "back"
    assert not check(base)


def test_nothing_is_overwritten(tmp_path):
    base = tmp_path / "photos"
    all_changes = lay_files(base)
    with pytest.raises(FileExistsError), all_changes.begin() as change:
        replace(change, base / "a.tif.xmp", "new text  ")
        change.move(base / "a.tif", base / "a-2.tif")
    assert not check(base)
    with pytest.raises(FileExistsError):
        changes.rename(base / "a.tif", base / "a-2.tif")


@pytest.mark.parametrize("name", ["a-1.tif", "a.tif", "a-2.tif", "x.tif"])
def test_somebody_else_changes_files_as_well(tmp_path, monkeypatch, name):
    """Nobody knows then what is right, so every file stays, and all can be seen."""
    base = tmp_path / "photos"
    all_changes, rename = lay_files(base), changes.rename

    def cut(old: Path, new: Path) -> None:
        if new.name == "a.tif":
            raise Cut
        rename(old, new)

    with monkeypatch.context() as patch:
        patch.setattr(changes, "rename", cut)
        with pytest.raises(Cut):
            change_all(all_changes, base)
    (base / name).unlink(missing_ok=True)
    (base / name).write_text("foreign")
    result = start(base).settle()
    texts = [path.read_text() for path in base.rglob("*") if path.is_file()]
    for text in (*BEFORE.values(), "foreign"):
        assert text in texts, (text, result)
    assert start(base).settle() is None  # it does not block anything
    if result == "unclear":
        kept = list(Trash(base).deletions())
        assert any("a-1.tif" in deletion.files for deletion in kept)


def test_retired_file_was_changed(tmp_path, monkeypatch):
    """Somebody has written to it between the last look and the end, so it is shown."""
    base = tmp_path / "photos"
    all_changes = lay_files(base)
    erase = Trash.erase_retired

    def late(trash: Trash, path: Path, name: str, *file: int) -> None:
        if name == "a.tif":
            path.write_text("changed by somebody else")
        erase(trash, path, name, *file)

    monkeypatch.setattr(Trash, "erase_retired", late)
    change_all(all_changes, base)
    trash = Trash(base)
    kept = [trash.file(one.key, "a.tif") for one in trash.deletions() if "a.tif" in one.files]
    assert [path.read_text() for path in kept] == ["changed by somebody else"]


@pytest.mark.parametrize("is_gone", [False, True])
def test_a_file_was_changed_since_it_was_read(tmp_path, is_gone):
    """The new contents were made from another version, so nothing happens."""
    base = tmp_path / "photos"
    all_changes = lay_files(base)
    with pytest.raises(Outdated), all_changes.begin() as change:
        change.expect(base / "a-2.tif", size_and_time(base / "a-2.tif"))
        replace(change, base / "a.tif", "new master")
        (base / "a-2.tif").unlink()
        if not is_gone:
            (base / "a-2.tif").write_text("other scan")
    if is_gone:
        (base / "a-2.tif").write_text(BEFORE["a-2.tif"])
    assert shown(base) == BEFORE | ({} if is_gone else {"a-2.tif": "other scan"})
    assert all_changes.is_settled and not list(base.glob(".*.part*"))


@pytest.mark.parametrize("text", ["", '{"mo', "[1, 2"])
def test_list_was_cut_off(tmp_path, text):
    base = tmp_path / "photos"
    lay_files(base)
    settings.make_folder(base / FOLDER)
    (base / FOLDER / "begun.json").write_text(text)
    assert start(base).settle() == "back"
    assert not check(base)


@pytest.mark.parametrize("name", ["../outside.tif", "/etc/outside.tif", "link/outside.tif"])
def test_list_leads_nowhere_else(tmp_path, name):
    base = tmp_path / "photos"
    lay_files(base)
    outside = tmp_path / "outside.tif"
    outside.write_text("private")
    (base / "link").symlink_to(tmp_path)
    settings.make_folder(base / FOLDER)
    lists = {"moves": [["a.tif", name, 10, 0]], "retired": [[name, "a.tif", 7, 0]]}
    lists |= {"staged": [name], "made": [name], "left": [name]}
    for file, result in (("begun", "unclear"), ("done", "done"), ("back", "back")):
        (base / FOLDER / f"{file}.json").write_text(json.dumps(lists))
        assert start(base).settle() == result
        assert start(base).settle() is None  # it does not block anything
    assert len(list((base / FOLDER).glob("unclear-*.json"))) == 3
    assert outside.read_text() == "private" and shown(base) == BEFORE


def test_disk_could_not_save_a_file(tmp_path, monkeypatch):
    """The drive only tells this at the end. The old files must still be there then."""
    base = tmp_path / "photos"
    all_changes = lay_files(base)

    def fail(file: int) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail)
        with pytest.raises(OSError):
            change_all(all_changes, base)
    all_changes.settle()
    assert not check(base)


def test_disk_could_not_save_that_it_is_done(tmp_path, monkeypatch):
    """What was replaced must still be there, and the app must not say that all is well."""
    base = tmp_path / "photos"
    all_changes, real = lay_files(base), changes.flush
    done = base / FOLDER / "done.json"

    def fail(path: Path) -> None:
        if done.exists():
            raise OSError(errno.EIO, "Input/output error")
        real(path)

    with monkeypatch.context() as patch:
        patch.setattr(changes, "flush", fail)
        for change in (lambda: change_all(all_changes, base), all_changes.settle):
            with pytest.raises(OSError):
                change()
    texts = [path.read_text() for path in base.rglob("*") if path.is_file()]
    assert all(text in texts for text in BEFORE.values())
    assert start(base).settle() == "done" and check(base)
