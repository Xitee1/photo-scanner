"""Scans that have no file yet.

They wait on the disk of the computer, because the folder with the photos may be slow. This saves
memory, and nothing gets lost if the app is ended before they have got their files.
"""

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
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
    file: str | None = None  # from the base
    is_new: bool = False  # starts a new photo
    is_kept: bool = False  # lies on the shelf


class Shelf:
    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def put(self, scan: Unsaved) -> None:
        """Also to change what is known about it."""
        make_folder(self._folder)
        details = {k: v for k, v in vars(scan).items() if k not in ("image", "is_kept")}
        path = self._folder / f"{scan.version}.npy"
        if not scan.is_kept:
            np.save(path, scan.image)
            own(path)
        # Comes last, so the picture belonging to it is complete.
        write_text(self._folder / f"{scan.version}.json", json.dumps(details))
        if not scan.is_kept:  # the memory gets free
            scan.image, scan.is_kept = np.load(path, mmap_mode="r"), True

    def remove(self, scan: Unsaved) -> None:
        for suffix in (".json", ".npy"):
            (self._folder / f"{scan.version}{suffix}").unlink(missing_ok=True)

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
