"""Keeps deleted files for some days, so that deleting can be undone.

Every deletion has a folder of its own in the hidden folder ".trash" next to the photos. It holds
the files and a list of what is needed to bring them back. Its id begins with the name of the folder
with the photos, like "Oma/Album 1/20261231-235959-123456".
"""

import contextlib
import hashlib
import json
import logging
import math
import os
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from photo_scanner.changes import (
    Change,
    erase,
    forget_staging,
    is_staging,
    is_there,
    is_unchanged,
    remove_folder,
    rename,
    set_time,
    size_and_time,
    write_safely,
)
from photo_scanner.names import group
from photo_scanner.settings import make_folder, own
from photo_scanner.workers import at_once

log = logging.getLogger(__name__)

DAYS = 7
_TIME = "%Y%m%d-%H%M%S-%f"
_ID = re.compile(r"\d{8}-\d{6}-\d{6}")
_LIST = "deleted.yaml"
_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)  # much faster for many files


@dataclass(frozen=True)
class Deletion:
    key: str
    details: dict
    files: dict[str, tuple[int, int]]  # bytes and time of change

    @property
    def time(self) -> datetime:
        return _time_of(self.key)

    @property
    def days_left(self) -> int:
        left = self.time + timedelta(days=DAYS) - datetime.now()
        return max(1, math.ceil(left / timedelta(days=1)))

    @property
    def size(self) -> int:
        return sum(size for size, _ in self.files.values())

    @property
    def version(self) -> str:
        """Another one as soon as there are other files in it."""
        return hashlib.sha256(json.dumps(sorted(self.files.items())).encode()).hexdigest()[:16]


def _time_of(key: str) -> datetime | None:
    """When something was deleted, None if it is no id of a deletion."""
    own_key = key.rpartition("/")[2]
    try:
        return datetime.strptime(own_key, _TIME) if _ID.fullmatch(own_key) else None
    except ValueError:  # there is no such day
        return None


class Trash:
    def __init__(self, base: Path) -> None:
        self._base = base  # of the folders with photos
        self._last = datetime.min  # when something was deleted
        # Gets bytes and time of every file that is deleted forever
        self.on_erased: Callable[[int, int], None] = lambda size, changed: None

    def _place(self, key: str) -> Path:
        """The folder of a deletion. Links could lead anywhere."""
        folder, _, own_key = key.rpartition("/")
        trash = self._base / folder / ".trash"
        if not _time_of(key) or trash.is_symlink() or (trash / own_key).is_symlink():
            raise FileNotFoundError(key)
        return trash / own_key

    def put(self, change: Change, key: str, files: list[Path], details: dict) -> None:
        """Move files of one folder to its trash, ``key`` from ``new_key`` brings them back."""
        self._expect(change, key, files, details)
        for path in files:
            change.move(path, self._place(key) / path.name)

    def expect(self, change: Change, key: str, files: list[Path], *, is_version: bool) -> None:
        """Files that are replaced will arrive here."""
        details = {"versions": True} if is_version else {"photos": self._photos(files)}
        self._expect(change, key, files, details)

    @staticmethod
    def _photos(files: list[Path]) -> dict[str, list[str]]:
        """The names of the files by the titles of their photos, sidecars come last."""
        sidecars = {path: Path(path.stem).stem for path in files if path.suffix.lower() == ".xmp"}
        images = [path for path in files if path not in sidecars]
        groups = group([path.stem for path in images], sidecars.values())
        photos: dict[str, list[str]] = {}
        for path in images:
            photos.setdefault(groups[path.stem][0], []).append(path.name)
        for path, title in sidecars.items():
            photos.setdefault(title, []).append(path.name)
        return photos

    def _expect(self, change: Change, key: str, files: list[Path], details: dict) -> None:
        change.make_folder(self._place(key))
        self._put_list(change, key, {**details, "files": self._infos(files)})

    @staticmethod
    def _infos(files: list[Path]) -> dict[str, list[int]]:
        infos = at_once(size_and_time, files)
        return {path.name: list(info) for path, info in zip(files, infos, strict=True)}

    def folder_of(self, path: Path) -> str:
        """The name of the album in which a file is, also if it is in the trash there."""
        parts = path.parent.relative_to(self._base).parts
        parts = parts[: parts.index(".trash")] if ".trash" in parts else parts
        return "/".join(parts)

    def key_of(self, path: Path) -> str | None:
        """The key of the deletion to which a file belongs."""
        parts = path.relative_to(self._base).parts
        if ".trash" not in parts[:-2]:
            return None
        return "/".join(part for part in parts[:-1] if part != ".trash")

    def show(self, key: str) -> None:
        """After something went wrong. All files that are there can be restored."""
        folder = self._place(key)
        if not folder.is_dir():
            return
        files = [path for path in folder.iterdir() if path.name != _LIST and not is_staging(path)]
        if not files:
            return
        try:
            details = self.details(key)
        except (OSError, yaml.YAMLError):
            details = {"photos": self._photos(files)}
        write_safely(folder / _LIST, self._text({**details, "files": self._infos(files)}))

    def erase_retired(self, path: Path, name: str, size: int, time: int) -> None:
        """Erase a file that nobody needs. If it is not exactly the one that was expected, it is
        shown like everything else that was deleted."""
        if is_unchanged(path, size, time):
            erase(path)
        else:
            self.keep(path, name)

    def keep(self, path: Path, name: str) -> None:
        """Show a file that nobody has expected here, if it is there."""
        if is_there(path):
            key = self.new_key(self.folder_of(path))
            make_folder(self._place(key))
            rename(path, self._place(key) / name)
            self.show(key)

    def new_key(self, folder: str) -> str:
        """No two are the same, also if the clock is set back."""
        self._last = max(datetime.now(), self._last + timedelta(microseconds=1))
        return self.free_key(folder, self._last.strftime(_TIME))

    def _put_list(self, change: Change, key: str, details: dict) -> None:
        folder = self._place(key)
        temporary = change.stage(folder, ".yaml")
        temporary.write_text(self._text(details), encoding="utf-8")
        own(temporary)
        set_time(temporary)
        if change.is_there(folder / _LIST):  # the new one says all that the old one did
            change.retire(folder / _LIST)
        change.move(temporary, folder / _LIST)

    @staticmethod
    def _text(details: dict) -> str:
        return yaml.safe_dump(details, sort_keys=False, allow_unicode=True)

    def is_bare(self, folder: str, name: str) -> bool:
        """Whether something in a folder is only the place for a trash, without anything in it."""
        if name != ".trash":
            return False
        path = self._base / folder / name
        with contextlib.suppress(OSError):
            return not path.is_symlink() and next(path.iterdir(), None) is None
        return False

    def clear_place(self, folder: str) -> None:
        """Remove the place for the trash if there is nothing in it."""
        with contextlib.suppress(OSError):
            (self._base / folder / ".trash").rmdir()

    def is_there(self, key: str) -> bool:
        try:
            return (self._place(key) / _LIST).is_file()
        except FileNotFoundError:
            return False

    def free_key(self, folder: str, key: str) -> str:
        """For a deletion that goes to another folder. The time of it stays the same."""
        time = _time_of(key)
        while True:
            own_key = time.strftime(_TIME)
            new_key = f"{folder}/{own_key}" if folder else own_key
            if not os.path.lexists(self._base / folder / ".trash" / own_key):
                return new_key
            time += timedelta(microseconds=1)

    def move(
        self, change: Change, key: str, new_key: str, details: dict, files: Iterable[str]
    ) -> None:
        """Take files of a deletion to another one. ``remove`` has to forget the old one."""
        folder = self._place(new_key)
        change.make_folder(folder)
        self._put_list(change, new_key, details)
        for name in files:
            change.move(self.file(key, name), folder / name)

    def add(self, change: Change, key: str, details: dict) -> None:
        """Remember more about a deletion."""
        self._put_list(change, key, self.details(key) | details)

    def details(self, key: str) -> dict:
        """What was given to ``put``. Raises FileNotFoundError if it is not there any more."""
        details = yaml.load((self._place(key) / _LIST).read_text(encoding="utf-8"), _Loader)
        if not isinstance(details, dict):
            raise yaml.YAMLError("not a list of the app")
        return details

    def file(self, key: str, name: str) -> Path:
        if Path(name).name != name:
            raise FileNotFoundError(name)
        return self._place(key) / name

    def remove(self, change: Change, key: str) -> None:
        """Forget a deletion because its files are back."""
        change.retire(self._place(key) / _LIST)
        change.left += [self._place(key), self._place(key).parent]

    def keys(self, folder: str = "") -> list[str]:
        """The deletions in a folder, the newest first. Nothing else in there counts."""
        trash = self._base / folder / ".trash"
        if trash.is_symlink() or not trash.is_dir():
            return []
        with os.scandir(trash) as entries:
            names = [
                entry.name
                for entry in entries
                if _time_of(entry.name) and entry.is_dir(follow_symlinks=False)
            ]
        return [f"{folder}/{name}" if folder else name for name in sorted(names, reverse=True)]

    def deletion(self, key: str) -> Deletion:
        details = self.details(key)
        files = details.get("files")
        if files is None:  # from a version that did not write them down
            paths = [path for path in self._place(key).iterdir() if path.name != _LIST]
            files = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in paths if p.is_file()}
        return Deletion(key, details, {name: tuple(info) for name, info in files.items()})

    def deletions(self, folder: str = "") -> list[Deletion]:
        found = at_once(self._deletion_or_none, self.keys(folder))
        return [one for one in found if one and "erased" not in one.details]

    def _deletion_or_none(self, key: str) -> Deletion | None:
        try:
            return self.deletion(key)
        except FileNotFoundError:  # something else is left in there
            return None
        except (OSError, yaml.YAMLError) as error:
            log.warning("cannot read the deletion %s: %s", key, error)
            return None

    def check(self, key: str) -> None:
        """Raises OSError if a file is not there any more as it was deleted."""
        for name, file in self.deletion(key).files.items():
            if not is_unchanged(self.file(key, name), *file):
                raise FileNotFoundError(name)

    def erase(self, key: str) -> None:
        """Delete it forever. Only the files that were put there, and if somebody has changed one
        of them it is still shown."""
        deletion, folder = self.deletion(key), self._place(key)
        # Goes on after a restart.
        write_safely(folder / _LIST, self._text({**deletion.details, "erased": True}))
        for name, file in deletion.files.items():
            if is_unchanged(self.file(key, name), *file):
                erase(self.file(key, name))
                self.on_erased(*file)
        for path in list(folder.iterdir()):
            forget_staging(path)
        erase(folder / _LIST)
        files = [self.file(key, name) for name in deletion.files]
        if left := [path for path in files if is_there(path)]:
            details = {"photos": self._photos(left), "files": self._infos(left)}
            write_safely(folder / _LIST, self._text(details))
        for empty in (folder, folder.parent):
            remove_folder(empty)

    def tidy(self, key: str) -> None:
        """Erase it if it has been here for too long and is still complete."""
        try:
            deletion = self.deletion(key)
            files = deletion.files.items()
            if "erased" in deletion.details:
                self.erase(key)
            elif not all(is_unchanged(self.file(key, name), *file) for name, file in files):
                log.warning("the deletion %s is not complete and is kept", key)
            elif datetime.now() - deletion.time > timedelta(DAYS):
                self.erase(key)
        except FileNotFoundError:  # it has never begun, or it is nothing of ours
            with contextlib.suppress(OSError):
                folder = self._place(key)
                for path in list(folder.iterdir()):
                    forget_staging(path)
                folder.rmdir()
        except (OSError, yaml.YAMLError, ValueError, AttributeError) as error:
            log.warning("cannot tidy the deletion %s: %s", key, error)

    def sweep(self, folder: str) -> None:
        """Erase new files that never got a place, because the app has ended before that."""
        with os.scandir(self._base / folder) as entries:
            for entry in entries:
                path = Path(entry.path)
                if is_staging(path) and entry.is_file(follow_symlinks=False):
                    age = datetime.now().timestamp() - entry.stat(follow_symlinks=False).st_mtime
                    if age > timedelta(DAYS).total_seconds():
                        forget_staging(path)
