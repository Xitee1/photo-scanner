"""Keeps deleted files for some days, so that deleting can be undone.

Every deletion has a folder of its own in the hidden folder ".trash" next to the photos. It holds
the files and a list of what is needed to bring them back. Its id begins with the name of the folder
with the photos, like "Oma/Album 1/20261231-235959-123456".
"""

import logging
import math
import re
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
        return datetime.strptime(self.key.rpartition("/")[2], _TIME)

    @property
    def days_left(self) -> int:
        left = self.time + timedelta(days=DAYS) - datetime.now()
        return max(1, math.ceil(left / timedelta(days=1)))

    @property
    def size(self) -> int:
        return sum(size for size, _ in self.files.values())


class Trash:
    def __init__(self, base: Path) -> None:
        self._base = base  # of the folders with photos

    def _place(self, key: str) -> Path:
        folder, _, own_key = key.rpartition("/")
        return self._base / folder / ".trash" / own_key

    def put(self, files: list[Path], details: dict) -> str:
        """Move files of one folder to its trash. The id that is returned brings them back."""
        own_key = datetime.now().strftime(_TIME)
        key = (files[0].parent.relative_to(self._base) / own_key).as_posix()
        folder = self._place(key)
        known = {path.name: path.stat() for path in files}
        known = {name: [info.st_size, info.st_mtime_ns] for name, info in known.items()}
        make_folder(folder)
        self._write(key, {**details, "files": known})
        moved = []
        try:
            for path in files:
                path.rename(folder / path.name)
                moved.append(path)
        except OSError:
            for path in moved:
                (folder / path.name).rename(path)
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
        if not _ID.fullmatch(key.rpartition("/")[2]):
            raise FileNotFoundError(key)
        return yaml.load((self._place(key) / _LIST).read_text(encoding="utf-8"), _Loader)

    def bring_back(self, key: str, places: dict[str, Path]) -> None:
        """Move files of a deletion to their places, all of them or none."""
        moved = []
        try:
            for name, path in places.items():
                self.file(key, name).rename(path)
                moved.append(name)
        except OSError:
            for name in moved:
                places[name].rename(self.file(key, name))
            raise

    def file(self, key: str, name: str) -> Path:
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
        names = [
            path.name
            for path in trash.iterdir()
            if _ID.fullmatch(path.name) and not path.is_symlink() and (path / _LIST).is_file()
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
                found.append(self.deletion(key))
            except (OSError, yaml.YAMLError) as error:
                log.warning("cannot read the deletion %s: %s", key, error)
        return found

    def erase(self, key: str) -> int:
        """Delete it forever. Only the files that were put there. Returns how many bytes."""
        deletion = self.deletion(key)
        for name in deletion.files:
            self.file(key, Path(name).name).unlink(missing_ok=True)
        (self._place(key) / _LIST).unlink()
        if not any(self._place(key).iterdir()):
            self._place(key).rmdir()
        return deletion.size

    def clean(self, folder: str = "") -> bool:
        """Erase what has been here for too long. Returns whether there is anything left."""
        is_left = False
        for key in self.keys(folder):
            if datetime.now() - datetime.strptime(key.rpartition("/")[2], _TIME) > timedelta(DAYS):
                try:
                    self.erase(key)
                    continue
                except (OSError, yaml.YAMLError) as error:
                    log.warning("cannot erase the deletion %s: %s", key, error)
            is_left = True
        return is_left
