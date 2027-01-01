"""Small versions of all pictures, kept on the disk.

The folder with the photos may be slow, for example on another computer, and the files are large.
So a file is read only once, for all sizes, and hardly ever two at the same time.
"""

import hashlib
import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np

from photo_scanner import images
from photo_scanner.settings import make_folder, own
from photo_scanner.workers import start_lasting

log = logging.getLogger(__name__)

SMALL, LARGE = 400, 2000  # pixels on the longer side
Pictures = dict[int, bytes]  # by their sizes
LIMIT = 2_000_000_000  # bytes, those that were not used for the longest time are deleted
# Shown for a file that cannot be read
_EMPTY = images.jpeg(np.full((3, 4, 3), 128, np.uint8))


class Previews:
    def __init__(
        self,
        folder: Path,
        on_ready: Callable[[Path], None],
        read: Callable[[Path], np.ndarray] | None = None,
    ) -> None:
        self._folder = folder
        self._on_ready = on_ready  # gets the path of the file
        self._read = read  # shows a file, if not all of it is meant
        self._shown: dict[Path, Pictures] = {}  # of scans that have no file yet
        self._wanted: dict[Path, tuple[bool, int]] = {}  # selected ones first, then the latest
        self._count = 0
        self._running: set[Path] = set()
        self._broken: set[str] = set()
        self._changed = threading.Condition()
        self._writing = threading.Lock()
        self._size: int | None = None  # bytes of all of them, None if they were not counted yet

    def start(self) -> None:
        # The second one keeps itself free for the picture that was just selected.
        for only_selected in (False, True):
            start_lasting("previews", self._work, only_selected)

    def get(self, path: Path, size: int) -> bytes | None:
        """The preview, None if it has to be made first. Then ``on_ready`` tells when it is there.

        The large one is for the picture that was selected.
        """
        if shown := self._shown.get(path):
            return shown[size]
        key = self._key(path, path.stat())
        file = self._file(key, size)
        try:
            data = file.read_bytes()
            os.utime(file)  # it was used now
        except OSError:
            if key in self._broken:
                return _EMPTY
            self._want(path, size == LARGE)
            return None
        return data

    @staticmethod
    def make(image: np.ndarray, dpi: tuple | None, quarters: int = 0) -> Pictures:
        """``quarters`` are turns that the file has, but not the picture, like for np.rot90."""
        large = images.shrink(np.ascontiguousarray(image), dpi, LARGE)
        large = np.ascontiguousarray(np.rot90(large, quarters))
        return {SMALL: images.jpeg(images.shrink(large, None, SMALL)), LARGE: images.jpeg(large)}

    def show(self, path: Path, pictures: Pictures) -> None:
        """Until ``hide``, although there is no such file."""
        self._shown[path] = pictures

    def hide(self, path: Path) -> None:
        self._shown.pop(path, None)

    def shown(self, path: Path) -> Pictures | None:
        return self._shown.get(path)

    def is_shown(self, path: Path) -> bool:
        return path in self._shown

    def add(self, path: Path, info: os.stat_result, pictures: Pictures) -> None:
        """Keep the pictures of a file, ``info`` belongs to it."""
        key = self._key(path, info)
        with self._writing:
            make_folder(self._folder)
            for size, picture in pictures.items():
                file = self._file(key, size)
                part = file.with_suffix(".part")
                part.write_bytes(picture)
                own(part)
                part.replace(file)
                if self._size is not None:  # a bit too much if it was there already
                    self._size += len(picture)
            if self._size is None or self._size > LIMIT:
                self._clean()

    def moved(self, old: Path, new: Path) -> None:
        """A file has a new name."""
        info = new.stat()
        self._keep(self._key(old, info), self._key(new, info))

    def touched(self, path: Path, before: os.stat_result) -> None:
        """A file has another time, but still shows the same."""
        self._keep(self._key(path, before), self._key(path, path.stat()))

    def followed(self, old: Path, new: Path, size: int, time: int) -> None:
        """Something that was deleted is remembered under another name now."""
        self._keep(self._key_of(old, size, time), self._key_of(new, size, time))

    def _keep(self, old: str, new: str) -> None:
        for size in (SMALL, LARGE):
            file = self._file(old, size)
            if file.exists():
                file.replace(self._file(new, size))

    @classmethod
    def _key(cls, path: Path, info: os.stat_result) -> str:
        return cls._key_of(path, info.st_size, info.st_mtime_ns)

    @staticmethod
    def _key_of(path: Path, size: int, time: int) -> str:
        return hashlib.sha256(f"{path}|{size}|{time}".encode()).hexdigest()[:32]

    def kept(self, path: Path, size: int, time: int) -> str | None:
        """The key of a preview that is still there, also if the file is not there any more."""
        key = self._key_of(path, size, time)
        return key if self._file(key, SMALL).exists() else None

    def by_key(self, key: str) -> bytes | None:
        try:
            return self._file(key, SMALL).read_bytes() if key.isalnum() else None
        except FileNotFoundError:
            return None

    def _file(self, key: str, size: int) -> Path:
        return self._folder / f"{key}-{size}.jpg"

    def _clean(self) -> None:
        """Go through all of them, there may be thousands. So only at first and at the limit."""
        files = [(entry.stat(), entry.path) for entry in os.scandir(self._folder)]
        self._size = sum(info.st_size for info, _ in files)
        if self._size <= LIMIT:
            return
        for info, path in sorted(files, key=lambda file: file[0].st_mtime_ns):
            os.unlink(path)
            self._size -= info.st_size
            if self._size <= 0.9 * LIMIT:
                break

    # --- Files without a preview -------------------------------------------------------

    @property
    def is_busy(self) -> bool:
        return bool(self._wanted or self._running)

    def _want(self, path: Path, selected: bool) -> None:
        with self._changed:
            if path in self._running:
                return
            self._count += 1
            was_selected, _ = self._wanted.get(path, (False, 0))
            self._wanted[path] = selected or was_selected, self._count
            self._changed.notify_all()

    def _next(self, only_selected: bool) -> Path | None:
        path = max(self._wanted, key=self._wanted.get, default=None)
        return path if path and (self._wanted[path][0] or not only_selected) else None

    def _work(self, only_selected: bool) -> None:
        while True:
            with self._changed:
                while not (path := self._next(only_selected)):
                    self._changed.wait()
                del self._wanted[path]
                self._running.add(path)
            try:
                info = path.stat()
                key = self._key(path, info)
                try:
                    if not all(self._file(key, size).exists() for size in (SMALL, LARGE)):
                        self.add(
                            path,
                            info,
                            self.make((self._read or images.read)(path), images.read_dpi(path)),
                        )
                except Exception as error:  # whatever is wrong with a file from somewhere else
                    log.warning("no preview of %s: %s", path.name, error)
                    self._broken.add(key)
            except OSError:  # deleted or renamed
                continue
            finally:
                with self._changed:
                    self._running.discard(path)
            self._on_ready(path)
