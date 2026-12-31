"""Tells whether the folder with the photos is the same as the last time.

It is often a network drive. If that is not mounted, there is an empty folder of the computer in its
place, and scans in there would be missing later. So the folder has an id of its own in a hidden
file, and the app remembers it.
"""

import os
import threading
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from photo_scanner.changes import write_safely
from photo_scanner.settings import make_folder

_ID = "id"
_MOUNTS = Path("/proc/self/mountinfo")  # see proc_pid_mountinfo(5)


class WrongFolder(OSError):
    """Nothing may be written, because the folder is not the usual one."""


class Usual:
    def __init__(self, base: Path, hidden: str) -> None:
        self._base = base  # of the folders with photos
        self._hidden = hidden  # the name of the folder for the file
        self.known = ""  # the id of the usual folder, empty as long as there was none
        self.former: list[str] = []  # the ids of those before
        self.had_photos = False  # there were some before the app knew about ids
        self.remember: Callable[[str], None] = lambda known: None
        self._lock = threading.Lock()  # many files may be written at once

    def look(self) -> str:
        """An empty text if it is the usual one, otherwise what it is: "empty", "former" if it was
        the usual one before, "other", or "new" if the app knows none yet and this one is empty.

        Raises OSError if this cannot be found out.
        """
        with os.scandir(self._base) as entries:
            is_empty = all(entry.name == self._hidden for entry in entries)
        own = self._read()
        if own and own == (self.known or own):
            return ""
        if own and own in self.former:
            return "former"
        if self.known or self.had_photos:
            return "empty" if is_empty else "other" if self.known else ""
        return "new" if is_empty else ""

    def check(self) -> None:
        """Comes before everything that is written. The first time makes it the usual one."""
        with self._lock:
            if state := self.look():
                raise WrongFolder(f"the folder with the photos is not the usual one: {state}")
            if not self.known:
                self.use()

    def use(self) -> None:
        """This is the usual one from now on."""
        own = self._read()
        if not own:
            own = uuid4().hex
            path = self._base / self._hidden / _ID
            make_folder(path.parent)
            write_safely(path, own)
        former = [*self.former, *([self.known] if self.known else [])]
        self.former = [one for one in dict.fromkeys(former) if one != own]
        self.known = own
        self.remember(own)

    def _read(self) -> str:
        try:
            text = (self._base / self._hidden / _ID).read_text(encoding="utf-8").strip()
        except (FileNotFoundError, NotADirectoryError, UnicodeDecodeError):
            return ""
        return text if text.isalnum() else ""


def _mount_of(folder: Path, mounts: Path) -> tuple[list[str], str]:
    """The propagation of the drive on which a folder is, and the kind of the drive."""
    best, propagation, kind = "", ["shared:0"], ""
    try:
        lines = mounts.read_text(encoding="utf-8").splitlines()
    except OSError:
        return propagation, kind
    for line in lines:
        fields = line.split()
        point, middle = fields[4].replace("\\040", " "), fields.index("-")
        if folder.is_relative_to(point) and len(point) >= len(best):
            best, propagation, kind = point, fields[6:middle], fields[middle + 1]
    return propagation, kind


def sees_new_mounts(folder: Path, mounts: Path = _MOUNTS) -> bool:
    """Whether a drive that is mounted later appears in the folder. In a container it only does with
    the propagation "rslave"."""
    propagation, _ = _mount_of(folder, mounts)
    return any(option.startswith(("shared:", "master:")) for option in propagation)


def is_remote(folder: Path, mounts: Path = _MOUNTS) -> bool:
    """Whether a folder is on another computer, which does not tell what others change there."""
    return _mount_of(folder, mounts)[1].startswith(("nfs", "cifs", "smb", "fuse."))
