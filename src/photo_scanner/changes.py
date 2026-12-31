"""Changes of several files that belong together: all of them happen, or none.

A change is written down before it begins, in a hidden folder next to the photos. If something fails
meanwhile, the files go back. If the app or the computer ends, or the network drive is gone, this
happens as soon as the files can be reached again.
"""

import contextlib
import json
import logging
import os
from collections.abc import Callable, Iterator
from pathlib import Path

from photo_scanner.settings import make_folder, write_text

log = logging.getLogger(__name__)

FOLDER = ".photo-scanner"
_SAME_TIME = 2_000_000_000  # ns, some drives round the time of a file


def _known(path: Path) -> tuple[int, int]:
    info = path.lstat()
    return info.st_size, info.st_mtime_ns


def is_unchanged(path: Path, size: int, time: int) -> bool:
    """Whether this is still the file that had this size and time."""
    try:
        own_size, own_time = _known(path)
    except FileNotFoundError:
        return False
    return own_size == size and abs(own_time - time) < _SAME_TIME


def _to_disk(path: Path) -> None:
    """Do not leave it in the memory of the computer. Not every network drive can do that."""
    with contextlib.suppress(OSError):
        file = os.open(path, os.O_RDONLY)
        try:
            os.fsync(file)
        finally:
            os.close(file)


class Change:
    """What is going to happen. Nothing is touched before the end, only new files are written."""

    def __init__(self) -> None:
        self.moves: list[tuple[Path, Path]] = []  # old and new places, one after the other
        self.new: list[Path] = []  # files that were written for this
        self.old: list[Path] = []  # that nobody needs when it is done
        self.made: list[Path] = []  # folders
        self.left: list[Path] = []  # folders that are empty when it is done

    def move(self, old: Path, new: Path) -> None:
        self.moves.append((old, new))

    def add(self, file: Path, place: Path) -> None:
        """Bring a new file to its place, which has to be free."""
        self.new.append(file)
        self.move(file, place)

    def replace(self, file: Path, place: Path) -> None:
        """Bring a new file to its place, instead of what the app has written there before."""
        if self.is_there(place):
            self.remove(place)
        self.add(file, place)

    def remove(self, path: Path) -> None:
        """For files that the app can make again. All others belong into the trash."""
        aside = path.with_name(f".{path.name}.old")
        self.move(path, aside)
        self.old.append(aside)

    def make_folder(self, path: Path) -> None:
        if not path.exists():
            self.make_folder(path.parent)
            make_folder(path)
            self.made.append(path)

    def is_there(self, path: Path) -> bool:
        """After everything that was asked for until now."""
        for old, new in reversed(self.moves):
            if path in (old, new):
                return path == new
        return os.path.lexists(path)


class Changes:
    def __init__(self, base: Path, check: Callable[[], None] = lambda: None) -> None:
        self._base = base  # of the folders with photos
        self._check = check  # raises OSError if nothing may be written
        self._begun = base / FOLDER / "begun.json"
        self._done = base / FOLDER / "done.json"
        self.is_stuck = False  # the files are neither at their old nor at their new places

    @contextlib.contextmanager
    def begin(self) -> Iterator[Change]:
        """The change happens at the end of the block. After an exception nothing has changed."""
        self._check()
        self.finish()
        change = Change()
        try:
            yield change
            self._run(change)
        except Exception:
            if not self.is_stuck:
                self._clear(change.new, change.made)
            raise

    def _run(self, change: Change) -> None:
        if not change.moves:
            return
        for path in change.new:
            _to_disk(path)
        if len(change.moves) == 2 and change.old == [change.moves[0][1]] and change.new:
            (place, _), (file, new_place) = change.moves
            if place == new_place:  # a single file gets new contents, that is one step
                file.replace(place)
                return
        self._write_down(change)
        try:
            for old, new in change.moves:
                if os.path.lexists(new) and not self._is_only_other_case(old, new):
                    raise FileExistsError(17, "File exists", str(new))
                old.rename(new)
            self._begun.rename(self._done)
        except Exception:
            self.is_stuck = True
            with contextlib.suppress(OSError):  # it is tried again
                self.finish()
            raise
        try:
            self.finish()
        except OSError as error:  # only old files are left
            log.warning("cannot clean up after a change: %s", error)

    @staticmethod
    def _is_only_other_case(old: Path, new: Path) -> bool:
        """Some drives do not tell "garden" from "Garden"."""
        return str(old).casefold() == str(new).casefold() and old.samefile(new)

    def _write_down(self, change: Change) -> None:
        known: dict[Path, tuple[int, int]] = {}
        moves = []
        for old, new in change.moves:
            known[new] = known.get(old) or _known(old)
            moves.append([self._name(old), self._name(new), *known[new]])
        text = {
            "moves": moves,
            "new": [self._name(path) for path in change.new],
            "old": [[self._name(path), *known[path]] for path in change.old],
            "made": [self._name(path) for path in change.made],
            "left": [self._name(path) for path in change.left],
        }
        make_folder(self._begun.parent)
        write_text(self._begun, json.dumps(text))
        _to_disk(self._begun)
        _to_disk(self._begun.parent)

    def _name(self, path: Path) -> str:
        return path.relative_to(self._base).as_posix()

    def finish(self) -> None:
        """End a change that was cut off. Raises OSError if the files cannot be reached."""
        if self._done.exists():
            text = json.loads(self._done.read_text(encoding="utf-8"))
            for name, *known in text["old"]:
                if is_unchanged(self._base / name, *known):
                    (self._base / name).unlink()
            for name in text["left"]:
                with contextlib.suppress(OSError):  # there is something else in it
                    (self._base / name).rmdir()
            self._done.unlink()
        elif self._begun.exists():
            self._go_back()
            self._begun.unlink()
        elif self.is_stuck:
            raise FileNotFoundError(2, "The folder is not there", str(self._base))
        else:
            return
        self.is_stuck = False
        with contextlib.suppress(OSError):
            self._begun.parent.rmdir()

    def _go_back(self) -> None:
        try:
            text = json.loads(self._begun.read_text(encoding="utf-8"))
        except ValueError:  # it was cut off while it was written, so nothing has begun
            return
        moves = [(self._base / old, self._base / new, *known) for old, new, *known in text["moves"]]
        if not any(os.path.lexists(path) for old, new, *_ in moves for path in (old, new)):
            raise FileNotFoundError(2, "The files are not there", str(self._base))
        for old, new, *known in reversed(moves):
            if os.path.lexists(old):
                continue
            if is_unchanged(new, *known):
                new.rename(old)
            else:  # somebody else has changed it meanwhile
                log.warning("cannot find %s to bring it back to %s", new, old)
        self._clear(*([self._base / name for name in text[key]] for key in ("new", "made")))

    @staticmethod
    def _clear(files: list[Path], folders: list[Path]) -> None:
        for path in files:
            with contextlib.suppress(OSError):
                path.unlink()
        for path in reversed(folders):
            with contextlib.suppress(OSError):
                path.rmdir()
