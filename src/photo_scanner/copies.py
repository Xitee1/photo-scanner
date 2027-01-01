"""Copies of raw scans on the disk of the computer.

Nearly everything is calculated from the raw scans, they are large, and the folder with the photos
may be slow. The file there stays the original. It is asked every time which one it is, so a copy is
only used for exactly this file, and never if the drive is away.
"""

import contextlib
import functools
import hashlib
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np

from photo_scanner import images
from photo_scanner.changes import size_and_time
from photo_scanner.settings import make_folder, own

log = logging.getLogger(__name__)

LIMIT = 20_000_000_000  # bytes of all copies together
FREE = 10_000_000_000  # bytes of the disk that stay free, scans that wait have to lie there
_BLOCK = 1 << 20
# The time of a copy tells when it was used. Those of photos that are done are older than all
# others.
_DONE_BEFORE = 40 * 365 * 24 * 3600 * 10**9
_YEAR_2000 = 30 * 365 * 24 * 3600 * 10**9


@dataclass
class _Staged:
    """A copy whose original has no place yet."""

    part: Path
    checksum: str


def _mark(capture: str) -> str:
    return hashlib.sha256(capture.encode()).hexdigest()[:16]


def _checksum(path: Path) -> str:
    found = hashlib.blake2b(digest_size=16)
    with path.open("rb") as file:
        while block := file.read(_BLOCK):
            found.update(block)
    return found.hexdigest()


def _harmless[**P, R](answer: R) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """A copy only saves time. Whatever goes wrong with it, no scan may fail because of that. The
    ``answer`` is what the method returns then."""

    def wrap(work: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(work)
        def run(*args: P.args, **kwargs: P.kwargs) -> R:
            try:
                return work(*args, **kwargs)
            except Exception as error:
                log.warning("cannot %s copies: %r", work.__name__.strip("_"), error)
                return answer

        return run

    return wrap


class _Unreadable(Exception):
    """It was not the new file that has failed."""


def _copy(old: Path, new: Path) -> str:
    """Returns the checksum of what was read."""
    found = hashlib.blake2b(digest_size=16)

    def blocks() -> Iterator[bytes]:
        try:
            with old.open("rb") as source:
                while block := source.read(_BLOCK):
                    yield block
        except OSError as error:
            raise _Unreadable(str(error)) from error

    with new.open("wb") as target:
        for block in blocks():
            found.update(block)
            target.write(block)
    return found.hexdigest()


class Copies:
    """The name of a copy tells to which scan it belongs, then the size, the time and a digest of
    the original, and a checksum of the whole file."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        self._staged: dict[Path, _Staged] = {}  # by the new files that are not at their places yet
        self._lock = threading.RLock()
        self._clean()

    @_harmless(None)
    def _clean(self) -> None:
        for part in list(self._folder.glob("*.part")):
            self._remove(part)  # the app has ended before it was complete

    def read(self, path: Path, capture: str) -> np.ndarray:
        """A raw scan, from its copy if there is one. Otherwise there is one after this, unless
        nobody waits for it. Then it may be one of many, which would push out all others."""
        key = self._key(path, images.digest(path))  # fails like reading it if the drive is away
        if (image := self._find(key, path)) is not None:
            return image
        if images.is_patient() or not (part := self._fetch(path, key)):
            return images.read(path)
        try:
            return images.read(self._place(part.part, part.checksum, key, path.suffix, capture))
        except Exception as error:  # the original tells whether anything is wrong with it
            log.warning("cannot read the copy of %s: %s", path.name, error)
            return images.read(path)

    def write(
        self, place: Path, image: np.ndarray, dpi: tuple[float, float] | None, file_format: str
    ) -> None:
        """Write a new raw scan, and keep the same file here until ``settle`` or ``forget``."""
        self.forget(place)
        part = self._folder / f"{uuid4().hex}.part"
        if self.make_way(image.nbytes) and self._write_here(part, image, dpi, file_format):
            try:
                self._staged[place] = _Staged(part, _copy(part, place))
                return
            except _Unreadable as error:
                log.warning("cannot keep a copy of a scan: %s", error)
                self._remove(part)
            except OSError:  # it is the drive with the photos
                self._remove(part)
                raise
        images.write(place, image, dpi, file_format)

    def _write_here(
        self, part: Path, image: np.ndarray, dpi: tuple[float, float] | None, file_format: str
    ) -> bool:
        try:
            images.write(part, image, dpi, file_format)
            return True
        except Exception as error:
            log.warning("cannot keep a copy of a scan: %s", error)
            self._remove(part)
            return False

    @_harmless(None)
    def stage(self, place: Path, source: Path) -> None:
        """The same for a new file that was copied from ``source`` already."""
        self.forget(place)
        part = self._folder / f"{uuid4().hex}.part"
        try:
            if self.make_way(source.stat().st_size):
                self._staged[place] = _Staged(part, _copy(source, part))
        except Exception as error:
            log.warning("cannot keep a copy of a scan: %s", error)
            self._remove(part)

    @_harmless(None)
    def settle(self, place: Path, path: Path, capture: str) -> None:
        """The new file has its place now. Earlier copies of this scan are not right any more."""
        staged = self._staged.pop(place, None)
        try:
            if staged:
                key = self._key(path, images.digest(staged.part))
                self._place(staged.part, staged.checksum, key, path.suffix, capture)
                return
        except Exception as error:
            log.warning("cannot keep a copy of %s: %s", path.name, error)
            self._remove(staged.part)
        for old in self._of(_mark(capture)):
            self._remove(old)

    def forget(self, *places: Path) -> None:
        """New files that did not get their places."""
        for place in places:
            if staged := self._staged.pop(place, None):
                self._remove(staged.part)

    @_harmless(None)
    def erased(self, size: int, changed: int) -> None:
        """A file was deleted forever."""
        for copy in self._folder.glob(f"*-{size}-{changed}-*"):
            self._remove(copy)

    @_harmless(None)
    def set_done(self, captures: Iterable[str], is_done: bool) -> None:
        """Copies of photos that are done go first."""
        for copy in [copy for capture in captures for copy in self._of(_mark(capture))]:
            with contextlib.suppress(OSError):
                used = copy.stat().st_mtime_ns
                if is_done != (used < _YEAR_2000):
                    used += -_DONE_BEFORE if is_done else _DONE_BEFORE
                    os.utime(copy, ns=(used, used))

    @_harmless(False)
    def make_way(self, need: int) -> bool:
        """Remove copies until there is room for so many bytes more. Returns whether there is. If
        this is not possible, only as many go as it needs to leave the disk its free space."""
        with self._lock:
            make_folder(self._folder)
            copies = [(path.stat(), path) for path in self._all()]
            copies.sort(key=lambda copy: copy[0].st_mtime_ns)
            total = sum(info.st_size for info, _ in copies)
            disk = os.statvfs(self._folder)
            free = disk.f_bavail * disk.f_frsize
            is_possible = need <= LIMIT and free + total - need >= FREE
            need = need if is_possible else 0
            while copies and (total + need > LIMIT or free - need < FREE):
                info, path = copies.pop(0)
                self._remove(path)
                total, free = total - info.st_size, free + info.st_size
            return is_possible

    @staticmethod
    def _key(path: Path, digest: str) -> str:
        size, changed = size_and_time(path)
        return f"{size}-{changed}-{digest[:16]}"

    @_harmless(None)
    def _find(self, key: str, path: Path) -> np.ndarray | None:
        for copy in list(self._folder.glob(f"*-{key}-*{path.suffix}")):
            try:
                if _checksum(copy) != copy.stem.rpartition("-")[2]:
                    raise ValueError("it is not complete")
                image = images.read(copy)
                if not images.is_patient():
                    self._use(copy)
                return image
            except FileNotFoundError:  # it had to make way
                continue
            except Exception as error:
                log.warning("cannot read the copy of %s: %s", path.name, error)
                self._remove(copy)
        return None

    @_harmless(None)
    def _fetch(self, path: Path, key: str) -> _Staged | None:
        part = self._folder / f"{uuid4().hex}.part"
        try:
            if not self.make_way(path.stat().st_size):
                return None
            staged = _Staged(part, _copy(path, part))
            if self._key(path, images.digest(part)) == key:
                return staged
            log.warning("%s has changed while it was read", path.name)
        except Exception as error:  # if it is the drive, reading it fails again
            log.warning("cannot keep a copy of %s: %s", path.name, error)
        self._remove(part)
        return None

    def _place(self, part: Path, checksum: str, key: str, suffix: str, capture: str) -> Path:
        mark = _mark(capture)
        place = self._folder / f"{mark}-{key}-{checksum}{suffix}"
        own(part)
        with self._lock:
            before = list(self._of(mark))
            is_done = any(copy.stat().st_mtime_ns < _YEAR_2000 for copy in before)
            part.replace(place)
            for old in before:
                if old != place:
                    self._remove(old)
        self._use(place, is_done)
        return place

    def _use(self, copy: Path, is_done: bool | None = None) -> None:
        with contextlib.suppress(OSError):
            is_done = copy.stat().st_mtime_ns < _YEAR_2000 if is_done is None else is_done
            used = time.time_ns() - (_DONE_BEFORE if is_done else 0)
            os.utime(copy, ns=(used, used))

    def _of(self, mark: str) -> list[Path]:
        return list(self._folder.glob(f"{mark}-*"))

    def _all(self) -> list[Path]:
        return list(self._folder.glob("*-*"))

    @staticmethod
    def _remove(copy: Path) -> None:
        try:
            copy.unlink(missing_ok=True)
        except Exception as error:  # the same as for everything here, see _harmless
            log.warning("cannot remove the copy %s: %s", copy.name, error)
