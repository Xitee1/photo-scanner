"""Keeps deleted files for some days, so that deleting can be undone.

Every deletion has a folder of its own in the hidden folder ".trash" next to the photos. It holds
the files and a list of what is needed to bring them back.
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
    def __init__(self, folder: Path) -> None:
        self.folder = folder / ".trash"

    def put(self, files: list[Path], details: dict) -> str:
        """Move files to the trash. The id that is returned brings them back."""
        key = datetime.now().strftime(_TIME)
        folder = self.folder / key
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
        write_text(self.folder / key / _LIST, text)

    def details(self, key: str) -> dict:
        """What was given to ``put``. Raises FileNotFoundError if it is not there any more."""
        if not _ID.fullmatch(key):
            raise FileNotFoundError(key)
        return yaml.safe_load((self.folder / key / _LIST).read_text(encoding="utf-8"))

    def file(self, key: str, name: str) -> Path:
        return self.folder / key / name

    def remove(self, key: str) -> None:
        """Forget a deletion after its files are back."""
        (self.folder / key / _LIST).unlink()
        (self.folder / key).rmdir()

    def clean(self) -> None:
        """Erase what has been here for too long."""
        if not self.folder.is_dir():
            return
        for folder in self.folder.iterdir():
            if not _ID.fullmatch(folder.name):
                continue
            if datetime.now() - datetime.strptime(folder.name, _TIME) > timedelta(days=DAYS):
                shutil.rmtree(folder)
