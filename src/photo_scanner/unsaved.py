"""Scans that have no file yet.

They wait on the disk of the computer, because the folder with the photos may be slow. This saves
memory, and nothing gets lost if the app is ended before they have got their files.
"""

import json
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from photo_scanner.settings import make_folder, own, write_text

log = logging.getLogger(__name__)


@dataclass(eq=False)
class Unsaved:
    kind: str  # like that of the request
    image: np.ndarray
    entry: dict
    options: dict
    folder: str  # the base of the folders with photos
    version: int  # different for every scan
    place: str = ""  # the folder for the photo, from the base
    photo: str | None = None  # None until it is clear which one it is
    after: int | None = None  # version of the scan that it follows, it belongs to the same photo
    replace: bool = False  # instead of the last scan of the photo
    replaced: str | None = None  # the name of that one
    file: str | None = None  # from the base
    is_new: bool = False  # starts a new photo
    others: list = field(default_factory=list)  # scans of the photo, they tell that it is this one
    is_kept: bool = False  # lies on the shelf
    is_late: bool = False  # could not be saved, that is tried again
    is_told: bool = False  # the user knows
    is_old: bool = False  # from before the app was started, and its photo is not checked yet


PASSING = ("image", "is_kept", "is_late", "is_told", "is_old")


class Shelf:
    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self.left: set[int] = set()  # are saved, but could not be removed here yet

    def put(self, scan: Unsaved) -> None:
        """Also to change what is known about it."""
        make_folder(self._folder)
        details = {k: v for k, v in vars(scan).items() if k not in PASSING}
        path = self._folder / f"{scan.version}.npy"
        if not scan.is_kept:
            try:
                with path.open("wb") as file:
                    np.save(file, scan.image)
                    file.flush()
                    os.fsync(file.fileno())
                own(path)
            except OSError:  # it would only take the space that others need
                path.unlink(missing_ok=True)
                raise
        # Comes last, so the picture belonging to it is complete.
        write_text(self._folder / f"{scan.version}.json", json.dumps(details))
        if not scan.is_kept:  # the memory gets free
            scan.image, scan.is_kept = np.load(path, mmap_mode="r"), True

    def remove(self, scan: Unsaved) -> None:
        self.left.add(scan.version)
        self.tidy()

    def tidy(self) -> None:
        """Remove those that are saved, again if this was not possible the last time."""
        for version in list(self.left):
            try:
                for suffix in (".json", ".npy"):
                    (self._folder / f"{version}{suffix}").unlink(missing_ok=True)
                self.left.discard(version)
            except OSError as error:
                log.warning("cannot remove a scan that is saved: %s", error)

    def scans(self, folder: str) -> Iterator[Unsaved]:
        """Those that belong to this base, in their order. They stay here."""
        for path in sorted(self._folder.glob("*.json")):
            try:
                details = json.loads(path.read_text(encoding="utf-8"))
                if details["folder"] == folder:
                    image = np.load(path.with_suffix(".npy"), mmap_mode="r")
                    yield Unsaved(image=image, **details | {"is_kept": True})
            except (OSError, ValueError, TypeError, KeyError) as error:
                log.warning("cannot read %s: %s", path, error)
