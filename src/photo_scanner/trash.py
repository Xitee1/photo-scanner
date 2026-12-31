"""Keeps deleted files for some days, so that deleting can be undone.

Every deletion has a folder of its own in the hidden folder ".trash" next to the photos. It holds
the files and a list of what is needed to bring them back. Its id begins with the name of the folder
with the photos, like "Oma/Album 1/20261231-235959-123456".
"""

import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from photo_scanner.settings import make_folder, write_text

DAYS = 7
_TIME = "%Y%m%d-%H%M%S-%f"
_ID = re.compile(r"\d{8}-\d{6}-\d{6}")
_LIST = "deleted.yaml"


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
        make_folder(folder)
        write_text(folder / _LIST, yaml.safe_dump(details, sort_keys=False, allow_unicode=True))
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

    def add(self, key: str, details: dict) -> None:
        """Remember more about a deletion."""
        text = yaml.safe_dump(self.details(key) | details, sort_keys=False, allow_unicode=True)
        write_text(self._place(key) / _LIST, text)

    def details(self, key: str) -> dict:
        """What was given to ``put``. Raises FileNotFoundError if it is not there any more."""
        if not _ID.fullmatch(key.rpartition("/")[2]):
            raise FileNotFoundError(key)
        return yaml.safe_load((self._place(key) / _LIST).read_text(encoding="utf-8"))

    def file(self, key: str, name: str) -> Path:
        return self._place(key) / name

    def remove(self, key: str) -> None:
        """Forget a deletion after its files are back."""
        (self._place(key) / _LIST).unlink()
        self._place(key).rmdir()

    def clean(self, folder: str = "") -> bool:
        """Erase what has been here for too long. Returns whether there is anything left."""
        trash, is_left = self._base / folder / ".trash", False
        if trash.is_symlink() or not trash.is_dir():
            return False
        for deleted in trash.iterdir():
            if not _ID.fullmatch(deleted.name):
                continue
            if datetime.now() - datetime.strptime(deleted.name, _TIME) > timedelta(days=DAYS):
                shutil.rmtree(deleted)
            else:
                is_left = True
        return is_left
