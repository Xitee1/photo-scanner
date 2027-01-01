"""Changes of several files that belong together: all of them happen, or none.

A change consists only of files that get another place, one after the other. They are written down
before the first one moves, in a hidden folder next to the photos. Which files are where tells later
how far it got, also if going back was cut off itself. So nobody has to guess.

Nothing of an album is ever deleted here. What is replaced goes to the trash, also every earlier
version of a file. Only a master that the app can make again at any time, a scan that was only
turned and a sidecar that nobody has touched get a hidden name, and the trash erases them if they
are exactly the expected files. What is not clear stays where it is.
"""

import contextlib
import ctypes
import errno
import json
import logging
import os
import re
import time
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from photo_scanner.settings import make_folder, own
from photo_scanner.workers import at_once

if TYPE_CHECKING:
    from photo_scanner.trash import Trash

log = logging.getLogger(__name__)

FOLDER = ".photo-scanner"
_SECOND = 1_000_000_000  # ns
_SAME_TIME = 2 * _SECOND  # some drives round the time of a file
_STAGED = re.compile(r"\.[0-9a-f]{32}\.part(\.\w+)?")
_NOT_KNOWN = {errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS}
_NOT_FOR_FOLDERS = {errno.EACCES, errno.EPERM, errno.EBADF, errno.EISDIR}
_STILL_READ = (".fuse_hidden", ".nfs")
_READING_SECONDS = 3  # SMB closes a file a second later than the one who reads it
litter: set[Path] = set()  # new files that nobody needs and that could not be deleted yet
_NO_REPLACE, _AT_FDCWD = 1, -100  # see rename(2)


class Unsettled(OSError):
    """Nobody can tell right now whether a change has happened. The files are all still there."""


class Outdated(OSError):
    """Another program has changed a file since the app has read it, so nothing was changed."""


def staging(folder: Path, suffix: str) -> Path:
    """A place for a new file next to those of an album. Its name is short and never used again."""
    return folder / f".{uuid4().hex}.part{suffix}"


def is_staging(path: Path) -> bool:
    return bool(_STAGED.fullmatch(path.name))


def forget_staging(path: Path) -> None:
    """Delete a file that has never been anywhere else."""
    if is_staging(path):
        try:
            path.unlink(missing_ok=True)
            litter.discard(path)
        except OSError:  # the drive is away
            litter.add(path)


def erase(path: Path) -> None:
    """With SMB a deleted file stays for as long as somebody still reads it."""
    path.unlink()
    end = time.monotonic() + _READING_SECONDS
    while is_there(path) and time.monotonic() < end:
        time.sleep(0.02)


def _replace(old: Path, new: Path) -> None:
    """With SMB a file that somebody still reads is only deleted at first."""
    end = time.monotonic() + _READING_SECONDS
    while True:
        try:
            old.replace(new)
            return
        except FileNotFoundError:
            if not is_there(old) or time.monotonic() > end:
                raise
        time.sleep(0.02)


def remove_folder(path: Path) -> None:
    """Remove a folder if there is nothing in it. With SSHFS and NFS a deleted file keeps a hidden
    name while somebody still reads it, like another window that shows it."""
    end = time.monotonic() + _READING_SECONDS
    while True:
        try:
            return path.rmdir()
        except OSError as error:
            if error.errno != errno.ENOTEMPTY or time.monotonic() > end:
                return
        with contextlib.suppress(OSError):
            if not all(name.startswith(_STILL_READ) for name in os.listdir(path)):
                return
        time.sleep(0.02)


def size_and_time(path: Path) -> tuple[int, int]:
    info = path.lstat()
    return info.st_size, info.st_mtime_ns


def is_there(path: Path) -> bool:
    """Raises OSError if this cannot be found out."""
    try:
        path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def is_same(one: Collection[int], other: Collection[int]) -> bool:
    """Whether two files with these sizes and times are the same one."""
    (size, changed), (other_size, other_changed) = one, other
    return size == other_size and abs(changed - other_changed) < _SAME_TIME


def is_unchanged(path: Path, size: int, changed: int) -> bool:
    """Whether this is still the file that had this size and time."""
    try:
        return is_same(size_and_time(path), (size, changed))
    except (FileNotFoundError, NotADirectoryError):
        return False


def time_for(old: Path | None = None) -> int:
    """The present time as every drive keeps it, SSHFS only knows full seconds. It is another one
    than that of the ``old`` file, because pictures are told apart by it."""
    before = size_and_time(old)[1] if old and is_there(old) else 0
    return max(time.time_ns(), before + _SECOND) // _SECOND * _SECOND


def set_time(path: Path, old: Path | None = None) -> None:
    """Give a new file a time that stays. Otherwise SMB shows the clock of this computer at first
    and that of the server later. ``old`` is the file that goes away for it."""
    moment = time_for(old)
    with contextlib.suppress(OSError):  # not every folder allows it
        os.utime(path, ns=(moment, moment))


def look_again(folder: Path) -> None:
    """With NFS a file from another computer is missing for half a minute without this."""
    with os.scandir(folder):
        pass


def flush(path: Path) -> None:
    """Do not leave a file or folder in the memory of the computer. Raises OSError if it could not
    be written, but not if the drive does not know how to do this."""
    ignored = _NOT_KNOWN | (_NOT_FOR_FOLDERS if path.is_dir() else set())
    try:
        file = os.open(path, os.O_RDONLY)
    except OSError as error:
        if path.is_dir() and error.errno in ignored:
            return
        raise
    try:
        os.fsync(file)
    except OSError as error:
        if error.errno not in ignored:
            raise
    finally:
        os.close(file)


def read_from_drive(path: Path) -> None:
    """Whoever reads a file after this gets what the drive has, and not what this computer still has
    in its memory. Not every drive can do this."""
    flush(path)
    with contextlib.suppress(OSError):
        file = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(file, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(file)


def _flush_new(path: Path) -> None:
    """With SMB a file has the time of the server after it was flushed, so give it its own again."""
    _, moment = size_and_time(path)
    flush(path)
    with contextlib.suppress(OSError):  # not every folder allows it
        os.utime(path, ns=(moment, moment))


def write_safely(path: Path, text: str) -> None:
    """Like ``write_text``, and it is on the disk after that."""
    make_folder(path.parent)
    temporary = staging(path.parent, path.suffix)
    try:
        temporary.write_text(text, encoding="utf-8")
        own(temporary)
        flush(temporary)
        _replace(temporary, path)
    except OSError:
        forget_staging(temporary)
        raise
    flush(path.parent)


def rename(old: Path, new: Path) -> None:
    """Never overwrites anything, as far as the drive can promise that."""
    try:
        function = ctypes.CDLL(None, use_errno=True).renameat2
    except (OSError, AttributeError):  # only the C library of GNU
        function = None
    if function:
        if not function(_AT_FDCWD, os.fsencode(old), _AT_FDCWD, os.fsencode(new), _NO_REPLACE):
            return
        number = ctypes.get_errno()
        if number not in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise OSError(number, os.strerror(number), str(old), None, str(new))
    if is_there(new):
        raise FileExistsError(errno.EEXIST, "File exists", str(new))
    old.rename(new)


@dataclass
class Change:
    """What is going to happen. Nothing is touched before the end, only new files are written."""

    trash: "Trash"
    moves: list[tuple[Path, Path]] = field(default_factory=list)  # one after the other
    staged: list[Path] = field(default_factory=list)  # new files
    made: list[Path] = field(default_factory=list)  # folders
    left: list[Path] = field(default_factory=list)  # folders that are empty when it is done
    retired: list[tuple[Path, str]] = field(default_factory=list)  # places and their old names
    # Files with their sizes and times, which have to be the same right before the first move
    expected: dict[Path, tuple[int, int]] = field(default_factory=dict)
    last: list[Callable[[], None]] = field(default_factory=list)  # what comes right before that
    # Earlier versions that nobody can miss. This may change until right before the first move.
    needless: set[Path] = field(default_factory=set)
    # Files that are replaced, by their albums and whether they are only earlier versions
    _discarded: dict[tuple[str, bool], tuple[str, list[Path]]] = field(default_factory=dict)
    _there: dict[Path, bool] = field(default_factory=dict)  # places after all moves until now

    def move(self, old: Path, new: Path) -> None:
        self.moves.append((old, new))
        self._there |= {old: False, new: True}

    def stage(self, folder: Path, suffix: str) -> Path:
        path = staging(folder, suffix)
        self.staged.append(path)
        return path

    def add(self, file: Path, place: Path) -> None:
        """Bring a new file to its place, which has to be free."""
        if file not in self.staged:
            self.staged.append(file)
        self.move(file, place)

    def expect(self, path: Path, file: tuple[int, int]) -> None:
        """Nothing happens if this is not the file any more that was read."""
        self.expected[path] = tuple(file)

    def discard(self, path: Path, *, is_version: bool = False, by: Path | None = None) -> None:
        """Take a file away because another one takes its place. It goes to the trash.

        ``is_version`` tells that the new one has all of it, so it is not shown on its own there.
        ``by`` is the new one if it may be in another album, then the old one goes along.
        """
        kind = self.trash.folder_of(by or path), is_version
        if kind not in self._discarded:
            self._discarded[kind] = self.trash.new_key(kind[0]), []
        key, files = self._discarded[kind]
        files.append(path)
        self.move(path, self.trash.file(key, path.name))

    def retire(self, path: Path) -> None:
        """Take a file away that is erased in the end.

        This is only for four kinds of files: lists of the app itself, masters that it can make
        again at any time from raw scans that are there and have not changed, sidecars in which
        nobody else has entered anything, and files of its own for which it has proven that the new
        one has all of it, see ``says_the_same`` of images.
        """
        place = staging(path.parent, path.suffix)
        self.retired.append((place, path.name))
        self.move(path, place)

    def make_folder(self, path: Path) -> None:
        if not path.exists():
            self.make_folder(path.parent)
            make_folder(path)
            self.made.append(path)

    def write_down_discarded(self) -> None:
        """The trash has to know its files before they arrive."""
        moves, self.moves = self.moves, []
        for (_, is_version), (key, files) in self._discarded.items():
            for path in [path for path in files if is_version and path in self.needless]:
                place = staging(path.parent, path.suffix)
                moves[moves.index((path, self.trash.file(key, path.name)))] = path, place
                self.retired.append((place, path.name))
                files.remove(path)
            if files:
                self.trash.expect(self, key, files, is_version=is_version)
        self.moves += moves
        self._discarded = {}

    def start_with(self, there: dict[Path, bool]) -> None:
        self._there |= there

    def is_there(self, path: Path) -> bool:
        """After everything that was asked for until now."""
        return self._there[path] if path in self._there else is_there(path)

    @property
    def paths(self) -> list[Path]:
        """Everything that is somewhere else after it."""
        return [*(path for move in self.moves for path in move), *self.made, *self.left]


class Changes:
    def __init__(
        self,
        base: Path,
        trash: "Trash",
        check: Callable[[], None] = lambda: None,
        tell: Callable[..., None] = lambda *paths: None,
    ) -> None:
        self._base = base  # of the folders with photos
        self._trash = trash
        self._check = check  # raises OSError if nothing may be written
        self._tell = tell  # gets the files that have changed, or none if it can be any
        folder = base / FOLDER
        self._begun, self._done = folder / "begun.json", folder / "done.json"
        self._back = folder / "back.json"  # everything is at its old place again
        self.is_settled = False  # until somebody has looked for a change that was cut off

    @contextlib.contextmanager
    def begin(self) -> Iterator[Change]:
        """The change happens at the end of the block.

        After an exception nothing has changed. Only after ``Unsettled`` this is not known yet.
        """
        self._check()
        self.settle()
        change = Change(self._trash)
        try:
            yield change
            list(at_once(lambda do: do(), change.last))
            change.write_down_discarded()
            self._run(change)
        except Unsettled:
            raise
        except Exception:
            self._clear(change.staged, change.made)
            raise

    def _run(self, change: Change) -> None:
        if not change.moves:
            return
        list(at_once(_flush_new, change.staged))
        text = self._describe(change)
        self.is_settled = False
        failure, is_written = None, False
        try:
            write_safely(self._begun, text)
            is_written = True
            for old, new in change.moves:
                rename(old, new)
            for folder in {path.parent for path in change.paths}:
                if folder.is_dir():
                    flush(folder)
            self._begun.rename(self._done)
            flush(self._done.parent)
        except OSError as error:  # it may have happened all the same, if only the answer was lost
            failure = error
        try:
            result = self._settle()
        except OSError as error:
            raise Unsettled(*(failure or error).args[:2]) from (failure or error)
        finally:
            self._tell(*change.paths)
        if not result and is_written:  # the list is gone, maybe with the whole drive
            self.is_settled = False
        if result == "unclear" or not self.is_settled:
            raise Unsettled("nobody knows if the change has happened")
        if result != "done":
            raise failure or OSError("the change has not happened")

    @staticmethod
    def _check_expected(change: Change) -> None:
        def look(path: Path) -> tuple[int, int] | None:
            return size_and_time(path) if is_there(path) else None

        for path, file in zip(change.expected, at_once(look, change.expected), strict=True):
            if file != change.expected[path]:
                raise Outdated(errno.ESTALE, "Another program has changed this file", str(path))

    def _describe(self, change: Change) -> str:
        where: dict[Path, tuple[int, int]] = {}
        before, moves = Change(self._trash), []
        for folder in {path.parent for move in change.moves for path in move}:
            self._is_inside(folder / "file")
            look_again(folder)
        self._check_expected(change)
        paths = list(dict.fromkeys(path for move in change.moves for path in move))
        before.start_with(dict(zip(paths, at_once(is_there, paths), strict=True)))
        for old, new in change.moves:
            if before.is_there(new):
                raise FileExistsError(errno.EEXIST, "File exists", str(new))
            before.move(old, new)
        first = [path for path in paths if path not in {new for _, new in change.moves}]
        where |= dict(zip(first, at_once(size_and_time, first), strict=True))
        for old, new in change.moves:
            where[new] = where.pop(old, None) or size_and_time(old)
            moves.append([self._name(old), self._name(new), *where[new]])
        text = {
            "moves": moves,
            "staged": [self._name(path) for path in change.staged],
            "made": [self._name(path) for path in change.made],
            "left": [self._name(path) for path in change.left],
            "retired": [[self._name(path), name, *where[path]] for path, name in change.retired],
        }
        return json.dumps(text)

    def _name(self, path: Path) -> str:
        return path.relative_to(self._base).as_posix()

    def _path(self, name: str) -> Path:
        """Of a name from the list, which must not lead out of the folder."""
        path = self._base / name
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"{name} is not in the folder")
        try:
            self._is_inside(path)
        except OSError as error:
            raise ValueError(f"{name} may be anywhere") from error
        return path

    def _is_inside(self, path: Path) -> None:
        """Links could lead anywhere."""
        for parent in path.relative_to(self._base).parents:
            if parent != Path(".") and (self._base / parent).is_symlink():
                raise OSError(errno.ELOOP, "There is a link in the way", str(path))

    def settle(self) -> str | None:
        """End a change that was cut off. This is the only place that decides if it has happened.

        Returns "done", "back", "unclear" if somebody else has changed the files as well, or None if
        there was no change. Raises OSError if the files cannot be reached, and the next call goes
        on then.
        """
        if self.is_settled:
            return None
        result: str | None = "nobody knows yet"
        try:
            result = self._settle()
        finally:
            if result:
                self._tell()
        return result

    def _settle(self) -> str | None:
        self._check()
        result = None
        if is_there(self._done) or is_there(self._back):
            flush(self._done.parent)  # nothing is erased before the drive has saved this
        if is_there(self._done):
            result = "done"
            self._finish(self._done)
        elif is_there(self._back):
            result = "back"
            self._finish(self._back)
        elif is_there(self._begun):
            result = "back" if self._go_back() else "unclear"
            if result == "back":
                self._begun.rename(self._back)
                flush(self._back.parent)
                self._finish(self._back)
            else:
                self._put_aside(self._begun)
        self.is_settled = True
        return result

    def clean(self) -> None:
        """Remove lists that were cut off while they were written. No change may be on the way."""
        with contextlib.suppress(FileNotFoundError):
            for path in list(self._begun.parent.iterdir()):
                forget_staging(path)

    def _put_aside(self, path: Path) -> None:
        """In case somebody wants to look for the reason."""
        path.rename(path.with_name(f"unclear-{uuid4().hex}.json"))

    def _read(self, path: Path) -> dict | None:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError:  # it was cut off while it was written, so nothing has begun
            log.warning("the list of the last change is not complete")
            return None

    def _go_back(self) -> bool:
        """Returns whether all files are at their old places again."""
        text = self._read(self._begun)
        if not text:
            return True
        try:
            moves = [(self._path(old), self._path(new), *file) for old, new, *file in text["moves"]]
            old_names = {self._path(place): name for place, name, *_ in text["retired"]}
        except (ValueError, KeyError, TypeError) as error:
            log.warning("the list of the last change is not from this app: %s", error)
            return False
        number = self._count_done(moves)
        for old, new, *file in reversed(moves[: number or 0]):
            if not is_unchanged(new, *file):
                number = None
                break
            rename(new, old)
        if number is None:  # somebody else has changed something, so all files stay where they are
            log.warning("a change was cut off and is not clear any more: %s", text["moves"])
            for old, new, *_ in moves:  # none of them stays hidden
                if is_staging(old) and new.suffix != ".yaml":
                    self._trash.keep(old, new.name)
                elif new in old_names and new.suffix != ".yaml":
                    self._trash.keep(new, old_names[new])
            for key in {self._trash.key_of(new) for _, new, *_ in moves} - {None}:
                self._trash.show(key)
            return False
        for folder in {path.parent for old, new, *_ in moves for path in (old, new)}:
            if folder.is_dir():
                flush(folder)
        return True

    @staticmethod
    def _count_done(moves: list[tuple]) -> int | None:
        """How many of the moves have happened. They come one after the other, so every number
        leaves other places empty. This is also true while they are taken back."""
        paths = {path: is_there(path) for old, new, *_ in moves for path in (old, new)}
        for is_exact in (True, False):
            # The places that a file still has to reach. Somebody else may have put one there.
            state: dict[Path, bool | None] = {}
            files: dict[Path, list[int]] = {}
            for old, new, *file in moves:
                if old not in state:
                    state[old], files[old] = True, file
                state.setdefault(new, False if is_exact else None)
            for number in range(len(moves) + 1):
                fits = all(state[path] in (None, there) for path, there in paths.items())
                if fits and (
                    is_exact or all(is_unchanged(p, *files[p]) for p in files if state[p])
                ):
                    return number
                if number < len(moves):
                    old, new, *file = moves[number]
                    state[old], state[new], files[new] = False, True, file
        return None

    def _finish(self, path: Path) -> None:
        """Clean up after a change that is decided. All of this may happen again."""
        text = self._read(path) or {}
        try:
            if path == self._back:
                self._clear(*(map(self._path, text[key]) for key in ("staged", "made")))
            else:
                for name, old_name, *file in text["retired"]:
                    self._trash.erase_retired(self._path(name), old_name, *file)
                for name in map(self._path, text["left"]):
                    remove_folder(name)
        except (ValueError, KeyError, TypeError) as error:
            log.warning("the list of the last change is not from this app: %s", error)
            if text:
                self._put_aside(path)
                return
        path.unlink(missing_ok=True)
        flush(path.parent)
        with contextlib.suppress(OSError):
            path.parent.rmdir()

    @staticmethod
    def _clear(files: Iterator[Path] | list[Path], folders: Iterator[Path] | list[Path]) -> None:
        for path in files:
            forget_staging(path)
        for path in reversed(list(folders)):
            with contextlib.suppress(OSError):
                path.rmdir()
