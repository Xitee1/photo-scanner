"""Keeps deleted files for some days, so that deleting can be undone.

Every deletion has a folder of its own in the hidden folder ".trash" next to the photos. It holds
the files and a list of what is needed to bring them back. Its id begins with the name of the folder
with the photos, like "Oma/Album 1/20261231-235959-123456".
"""

import contextlib
import logging
import math
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from photo_scanner.settings import make_folder, write_text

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


def _time_of(key: str) -> datetime | None:
    """When something was deleted, None if it is no id of a deletion."""
    own_key = key.rpartition("/")[2]
    try:
        return datetime.strptime(own_key, _TIME) if _ID.fullmatch(own_key) else None
    except ValueError:  # there is no such day
        return None


@contextlib.contextmanager
def moved(places: list[tuple[Path, Path]]) -> Iterator[None]:
    """Move files, all of them or none. They go back if what is done with them then fails."""
    done = []
    try:
        for path, place in places:
            if os.path.lexists(place):  # it would be overwritten without a word
                raise FileExistsError(place)
            path.rename(place)
            done.append((path, place))
        yield
    except BaseException:
        for path, place in reversed(done):
            place.rename(path)
        raise


class Trash:
    def __init__(self, base: Path) -> None:
        self._base = base  # of the folders with photos

    def _place(self, key: str) -> Path:
        """The folder of a deletion. Links could lead anywhere."""
        folder, _, own_key = key.rpartition("/")
        trash = self._base / folder / ".trash"
        if not _time_of(key) or trash.is_symlink() or (trash / own_key).is_symlink():
            raise FileNotFoundError(key)
        return trash / own_key

    def put(self, files: list[Path], details: dict) -> str:
        """Move files of one folder to its trash. The id that is returned brings them back."""
        own_key = datetime.now().strftime(_TIME)
        key = (files[0].parent.relative_to(self._base) / own_key).as_posix()
        folder = self._place(key)
        known = {path.name: path.stat() for path in files}
        known = {name: [info.st_size, info.st_mtime_ns] for name, info in known.items()}
        make_folder(folder)
        # This comes first. If the app ends in between, it tells what has to go back.
        self._write(key, {**details, "files": known})
        try:
            with moved([(path, folder / path.name) for path in files]):
                pass
        except OSError:
            self.remove(key)
            raise
        return key

    def _write(self, key: str, details: dict) -> None:
        text = yaml.safe_dump(details, sort_keys=False, allow_unicode=True)
        write_text(self._place(key) / _LIST, text)

    def add(self, key: str, details: dict) -> None:
        """Remember more about a deletion."""
        self._write(key, self.details(key) | details)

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

    def remove(self, key: str) -> None:
        """Forget a deletion after its files are back."""
        (self._place(key) / _LIST).unlink()
        self._place(key).rmdir()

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
        found = []
        for key in self.keys(folder):
            try:
                deletion = self.deletion(key)
            except FileNotFoundError:  # something else is left in there
                continue
            except (OSError, yaml.YAMLError) as error:
                log.warning("cannot read the deletion %s: %s", key, error)
                continue
            if "erased" not in deletion.details:
                found.append(deletion)
        return found

    def check(self, key: str) -> None:
        """Raises OSError if a file is not there any more as it was deleted."""
        for name, (size, _) in self.deletion(key).files.items():
            if not self._is_there(self.file(key, name), size):
                raise FileNotFoundError(name)

    @staticmethod
    def _is_there(path: Path, size: int) -> bool:
        return path.is_file() and not path.is_symlink() and path.stat().st_size == size

    def erase(self, key: str) -> int:
        """Delete it forever. Only the files that were put there. Returns how many bytes."""
        deletion = self.deletion(key)
        self.add(key, {"erased": True})  # goes on after a restart
        for name in deletion.files:
            self.file(key, name).unlink(missing_ok=True)
        (self._place(key) / _LIST).unlink()
        if not any(self._place(key).iterdir()):
            self._place(key).rmdir()
        return deletion.size

    def tidy(self, key: str) -> None:
        """Erase it if it has been here for too long, and bring back what was not finished."""
        try:
            deletion = self.deletion(key)
            if "erased" in deletion.details:
                self.erase(key)
            elif self._is_complete(deletion):
                if datetime.now() - deletion.time > timedelta(DAYS):
                    self.erase(key)
            else:
                self._take_back(deletion)
        except FileNotFoundError:
            pass  # it is nothing of ours
        except (OSError, yaml.YAMLError, ValueError, AttributeError) as error:
            log.warning("cannot tidy the deletion %s: %s", key, error)

    def _is_complete(self, deletion: Deletion) -> bool:
        files = deletion.files.items()
        return all(self._is_there(self.file(deletion.key, name), size) for name, (size, _) in files)

    def _take_back(self, deletion: Deletion) -> None:
        """The app has ended while it moved the files, so some are still at their old places."""
        folder = self._place(deletion.key).parent.parent
        here = {
            name
            for name, (size, _) in deletion.files.items()
            if self._is_there(self.file(deletion.key, name), size)
        }
        others = [(name, size) for name, (size, _) in deletion.files.items() if name not in here]
        if not all(self._is_there(folder / name, size) for name, size in others):
            log.warning("the deletion %s is not complete and is kept", deletion.key)
            return
        with moved([(self.file(deletion.key, name), folder / name) for name in sorted(here)]):
            self.remove(deletion.key)
        log.info("the deletion %s was not finished, all files are back", deletion.key)
