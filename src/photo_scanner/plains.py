"""The small versions for freshening up, kept on the disk of the computer.

Without them the editor has to read a master or all raw scans of a photo first, and the folder with
the photos may be slow. A key tells exactly what a small version shows, so it does not matter how
the photo is called and where it lies, and a wrong one is never found.
"""

import hashlib
import io
import logging
import shutil
import threading
from collections.abc import Collection
from pathlib import Path
from uuid import uuid4

from photo_scanner import images
from photo_scanner.freshen import Plain
from photo_scanner.settings import make_folder, own

log = logging.getLogger(__name__)

IN_MEMORY = 12  # photos that open at once
# Bytes that stay free for scans. They have to wait on the same disk if the drive is away.
ROOM = 3_000_000_000
_DIGEST = hashlib.sha256


class Plains:
    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._latest: dict[str, Plain] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Plain | None:
        if known := self._latest.get(key):
            return known
        path = self._path(key)
        try:
            data = path.read_bytes()
            picture, digest = data[: -_DIGEST().digest_size], data[-_DIGEST().digest_size :]
            if _DIGEST(picture).digest() != digest:
                raise ValueError("it is not complete")
            plain = Plain.of(images.decoded(io.BytesIO(picture)))
        except FileNotFoundError:
            return None
        except Exception as error:  # it is made again then
            log.warning("cannot read the small version %s: %s", path.name, error)
            self.drop(key)
            return None
        self.remember(key, plain)
        return plain

    def remember(self, key: str, plain: Plain) -> None:
        """Only in the memory."""
        with self._lock:
            self._latest[key] = plain
            while len(self._latest) > IN_MEMORY:
                del self._latest[next(iter(self._latest))]

    def clear(self) -> None:
        with self._lock:
            self._latest.clear()

    def has(self, key: str) -> bool:
        return self._path(key).exists()

    @property
    def has_room(self) -> bool:
        try:
            make_folder(self._folder)
            return shutil.disk_usage(self._folder).free > ROOM
        except OSError:
            return False

    def keep(self, key: str, plain: Plain) -> None:
        """Also on the disk, if there is room for it."""
        if not self.has(key):
            self.place(self.prepare(plain), key)

    def prepare(self, plain: Plain) -> Path | None:
        """Write the file, which only needs its key then. None if there is no room for it."""
        if not self.has_room:
            return None
        part = self._folder / f"{uuid4().hex}.part"
        try:
            images.write(part, plain.samples, None, "tiff-zlib")
            with part.open("r+b") as file:
                digest = _DIGEST(file.read()).digest()
                file.write(digest)
            own(part)
            return part
        except OSError as error:
            log.warning("cannot keep a small version: %s", error)
            self._remove(part)
            return None

    def place(self, part: Path | None, key: str) -> None:
        if part:
            self._rename(part, self._path(key))

    def forget(self, part: Path | None) -> None:
        """It is not needed."""
        if part:
            self._remove(part)

    def drop(self, key: str) -> bool:
        """Only from the disk. Returns whether it was there."""
        was_there = self.has(key)
        self._remove(self._path(key))
        return was_there

    def follow(self, old: str, new: str) -> None:
        """It is known by another key now, but shows the same."""
        if plain := self._latest.get(old):
            self.remember(new, plain)
        self._rename(self._path(old), self._path(new))

    def keep_only(self, keys: Collection[str], begun: float) -> None:
        """Remove all others from the disk that were there at the time ``begun``."""
        if not self._folder.exists():
            return
        for path in list(self._folder.iterdir()):
            if path.stem not in keys and path.stat().st_mtime < begun:
                self._remove(path)

    def _path(self, key: str) -> Path:
        return self._folder / f"{key}.tif"

    @staticmethod
    def _rename(old: Path, new: Path) -> None:
        try:
            old.replace(new)
        except FileNotFoundError:
            pass
        except OSError as error:
            log.warning("cannot rename a small version: %s", error)

    @staticmethod
    def _remove(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as error:
            log.warning("cannot remove a small version: %s", error)
