"""The folders with the photos. What lies in a folder is what the app shows.

All folders lie in one that is called the base here. The name of a folder is the way to it from
there, like "Oma/Album 1", and is empty for the base itself. The name of a photo begins with that of
its folder: "Oma/Album 1/foto-0004".

One photo consists of these files:

    foto-0004.tif         master, made from all scans
    foto-0004-1.tif       first scan, untouched apart from quarter turns
    foto-0004-2.cr2       a picture from a camera instead of a scan, never touched
    foto-0004-note-1.tif  scanned note, for example the back of the photo
    foto-0004.tif.xmp     sidecar with the note, rotation, crop and details of the scans
"""

import contextlib
import copy
import errno
import hashlib
import json
import logging
import math
import os
import re
import stat
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

from photo_scanner import sidecar
from photo_scanner.changes import (
    FOLDER,
    Change,
    Changes,
    is_there,
    set_time,
    size_and_time,
    write_safely,
)
from photo_scanner.errors import RequestError
from photo_scanner.names import LAST_NUMBER, group, owner_of
from photo_scanner.settings import FORBIDDEN, make_folder, own
from photo_scanner.sidecar import Sidecar
from photo_scanner.trash import Trash
from photo_scanner.usual import Usual
from photo_scanner.workers import at_once

log = logging.getLogger(__name__)

UNFINISHED = "unfinished.json"
LEAST_SPACE = 20_000_000  # bytes, below that not even the lists of the app may fit
LONGEST = 255  # bytes in the name of a file
IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".cr2"}
_GONE = {errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ENAMETOOLONG}
_NOT_SHOWN = {"@eaDir", "#recycle", "#snapshot", "lost+found"}  # made by a NAS or file system
ALBUMS_KEPT = 5
_ITSELF = "/"  # among the changed files of a folder, no file is called like this
KEPT_SECONDS = 5  # that an album is used again. Not every folder tells what others change in it.
_YOUNG = 3_000_000_000  # ns, a file may change twice without another time


def folder_of(name: str) -> str:
    return name.rpartition("/")[0]


def title_of(name: str) -> str:
    """The last part of a name."""
    return name.rpartition("/")[2]


def inside(folder: str, title: str) -> str:
    return f"{folder}/{title}" if folder else title


def renamed(name: str, folder: str, new_folder: str) -> str:
    """The name of a photo, file or folder after a folder got another name."""
    if name == folder:
        return new_folder
    return new_folder + name[len(folder) :] if name.startswith(f"{folder}/") else name


def _stem(name: str) -> str | None:
    """What the names of a picture and its sidecar begin with, None for other files."""
    image = name[:-4] if name[-4:].lower() == ".xmp" else name
    stem, dot, suffix = image.rpartition(".")
    return stem if stem and dot + suffix.lower() in IMAGE_SUFFIXES else None


def _is_shown(name: str) -> bool:
    try:
        name.encode()  # names from old computers may be no text
    except UnicodeEncodeError:
        return False
    return not name.startswith(".") and name not in _NOT_SHOWN


def _is_empty(data: Sidecar | None) -> bool:
    """Whether a sidecar without files belongs to a photo that waits for a new scan."""
    return bool(data and data.get("master", {}).get("empty"))


def _read(path: Path) -> Sidecar | None:
    """None if it cannot be read."""
    try:
        return sidecar.read(path)
    except (RequestError, FileNotFoundError):
        return None


def _info(path: Path) -> tuple[int, int] | None:
    """Bytes and time of change, None if it is not there any more."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return info.st_size, info.st_mtime_ns


@dataclass
class Photo:
    name: str
    master: Path | None = None
    scans: dict[int, Path] = field(default_factory=dict)
    notes: dict[int, Path] = field(default_factory=dict)
    sidecar: Path | None = None
    extra: list[Path] = field(default_factory=list)  # also claim to be one of its pictures

    @property
    def files(self) -> list[Path]:
        paths = [self.master, *self.scans.values(), *self.notes.values(), self.sidecar]
        return [path for path in paths if path]


@dataclass
class Album:
    """What lies in a folder. Only to show it and to choose from it.

    It may be some seconds old, so the files are looked at again before anything is changed.
    """

    is_there: bool
    is_empty: bool  # there is nothing at all in it, also nothing that is hidden
    folders: list[str]  # the names of those that lie directly in it
    trash: int  # deletions that can be undone
    files: dict[str, tuple[int, int]]  # bytes and time of change of pictures and sidecars
    sidecars: dict[str, Sidecar | None]  # by the names of their files, None if one is unreadable
    seen: float  # when it was read as a whole


NO_ALBUM = Album(False, True, [], 0, {}, {}, 0.0)


class Library:
    def __init__(self, folder: Path, suffix: str) -> None:
        self.folder = folder  # the base
        self.suffix = suffix  # of new files
        self.unsaved: dict[Path, str] = {}  # files that are not written yet, and their photos
        # What was read from the sidecars: their digests and what they said
        self._seen: dict[Path, tuple[bytes, Sidecar]] = {}
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if folder.stat().st_uid == 0:  # also if Docker has made it
                own(folder)
        except OSError as error:  # the drive may be there later, or it does not know owners
            log.warning("cannot prepare the folder with the photos: %s", error)
        self.trash = Trash(folder)
        self.usual = Usual(folder, FOLDER)
        self.changes = Changes(folder, self.trash, self.usual.check, self.changed)
        self.version = 0  # another one after every change by the app
        self._albums: dict[str, Album] = {}
        self._changed: dict[str, set[str]] = {}  # files by their folders, since these were read
        self._looked_at = ""  # the folder that is being read, or was the last one
        self._looking, self._marking = threading.Lock(), threading.Lock()
        # Of the sidecars in all folders, with their bytes and times of change
        self._tags: dict[Path, tuple[tuple[int, int], list[str]]] = {}

    def is_folder(self, folder: str) -> bool:
        """Whether there is a folder that may be shown. Links could lead anywhere.

        Raises OSError if the drive cannot tell, because then it is not known to be gone.
        """
        path = self.folder
        for part in folder.split("/") if folder else ():
            path /= part
            if not part or not _is_shown(part):
                return False
            try:
                if not stat.S_ISDIR(path.lstat().st_mode):
                    return False
            except OSError as error:
                if error.errno not in _GONE:
                    raise
                return False
        return True

    def is_reachable(self) -> bool:
        """A network drive may be gone for a while."""
        try:
            with os.scandir(self.folder):
                return True
        except OSError:
            return False

    def is_full(self, need: int = 0) -> bool:
        """Whether there is too little space. Many shares only say that writing has failed."""
        try:
            info = os.statvfs(self.folder)
        except OSError:
            return False
        return info.f_bavail * info.f_frsize < max(need, LEAST_SPACE)

    def nearest(self, folder: str) -> str:
        """The folder itself, or if it is gone the first one above it that is there."""
        while not self.is_folder(folder):
            folder = folder_of(folder)
        return folder

    def folders(self, folder: str = "") -> list[str]:
        """The names of the folders that lie directly in a folder."""
        return self._list(folder)[1]

    def tags(self) -> list[str]:
        """Of the photos in all folders. Only what has changed since the last time is read again."""
        paths, folders = [], [""]
        while folders:
            folder = folders.pop()
            titles, inner, _ = self._list(folder)
            folders += inner
            sidecars = [title for title in titles if title.lower().endswith(".xmp")]
            paths += map((self.folder / folder).joinpath, sidecars)
        infos = dict(zip(paths, at_once(_info, paths), strict=True))
        known = {path: one for path, one in self._tags.items() if infos.get(path) == one[0]}
        unread = [path for path, info in infos.items() if info and path not in known]
        for path, data in zip(unread, at_once(_read, unread), strict=True):
            known[path] = infos[path], (data or {}).get("tags", [])
        self._tags = known
        return list(dict.fromkeys(tag for _, tags in known.values() for tag in tags))

    def _list(self, folder: str) -> tuple[list[str], list[str], bool]:
        """The titles of pictures and sidecars, the names of the folders, and if it is empty.

        An empty trash does not count. The folder tells what is a file or a link, so nothing else
        has to be asked.
        """
        files, folders, is_empty = [], [], True
        if not self.is_folder(folder):
            return files, folders, is_empty
        with os.scandir(self.folder / folder) as entries:
            for entry in entries:
                if not self.trash.is_bare(folder, entry.name):
                    is_empty = False
                if not _is_shown(entry.name):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    folders.append(inside(folder, entry.name))
                elif _stem(entry.name) and entry.is_file(follow_symlinks=False):
                    files.append(entry.name)
        return sorted(files), sorted(folders), is_empty

    def make_folder(self, folder: str, title: str) -> str:
        """Returns the name of the new folder. Raises ValueError, FileExistsError or OSError."""
        name = self._free_folder(folder, title)
        self.usual.check()
        make_folder(self.folder / name)
        self.changed(self.folder / name)
        return name

    def _free_folder(self, parent: str, title: str, without: str = "") -> str:
        """The name of a folder that is not there yet."""
        title = title.strip()
        if not title or FORBIDDEN & set(title) or not _is_shown(title) or title.endswith("."):
            raise ValueError("invalid name")
        if not title.isprintable():
            raise ValueError("invalid name")
        others = {path.name for path in (self.folder / parent).iterdir()} - {without}
        # Some file systems do not tell small and capital letters apart.
        if title.casefold() in map(str.casefold, others):
            raise FileExistsError(title)
        return inside(parent, title)

    def new_folder_name(self, folder: str, title: str) -> str:
        """The name that a folder would get, with the same errors as ``make_folder``."""
        name = self._free_folder(folder_of(folder), title, title_of(folder))
        if name != folder and is_there(self.folder / name):  # only small and capital letters differ
            raise FileExistsError(name)
        return name

    def is_empty(self, folder: str) -> bool:
        """Whether there is nothing at all in a folder, also nothing that is hidden."""
        return self._list(folder)[2]

    def pictures(self, folder: str) -> Iterator[Path]:
        """All pictures in a folder and in those below, also deleted ones."""
        for path, _, files in os.walk(self.folder / folder):
            for file in files:
                if Path(file).suffix.lower() in IMAGE_SUFFIXES:
                    yield Path(path, file)

    def path(self, name: str, file: str) -> Path:
        """Of a file that belongs to a photo."""
        return self.folder / folder_of(name) / file

    def file(self, name: str) -> Path | None:
        """A file that may be shown, by its name from the base. Links could lead anywhere."""
        folder, title = folder_of(name), title_of(name)
        path = self.folder / folder / title
        is_known = _stem(title) and _is_shown(title)
        if not is_known or inside(folder, title) != name or not self.is_folder(folder):
            return None
        try:
            return path if stat.S_ISREG(path.lstat().st_mode) else None
        except OSError:
            return None

    def name(self, path: Path) -> str:
        """Of a file or folder, from the base."""
        return path.relative_to(self.folder).as_posix()

    def photos(self, folder: str = "") -> dict[str, Photo]:
        """All photos in a folder as they are right now, sorted by name."""
        return self._group(folder, self._list(folder)[0], _read)

    def photos_of(self, folder: str, album: Album) -> dict[str, Photo]:
        """The photos of an album, and those that are not written yet."""
        return self._group(folder, album.files, lambda path: album.sidecars.get(path.name))

    def look(self, folder: str, *, fresh: bool = False) -> Album:
        """What lies in a folder. Only what has changed is read again.

        ``fresh`` also finds what other programs have changed just now.
        """
        with self._looking:
            with self._marking:
                changed, albums = self._changed.pop(folder, None), self._albums
                self._looked_at = folder
            old = albums.pop(folder, None)  # it is kept again if nothing fails
            is_recent = old and not fresh and time.monotonic() - old.seen < KEPT_SECONDS
            is_recent = is_recent and _ITSELF not in (changed or ())
            if not is_recent or changed is not None:
                known = old.files if is_recent else {}
                changed = changed or set()
                old = self._look(folder, old, {n: i for n, i in known.items() if n not in changed})
            while len(albums) >= ALBUMS_KEPT:
                del albums[next(iter(albums))]
            if old.is_there:  # it may be made any time
                albums[folder] = old
            return old

    def read_album(self, folder: str) -> Album:
        """Like ``look``, for somebody who goes through all folders. It takes no place from those
        that are open, and nobody has to wait for it."""
        return self._look(folder, None, {})

    def _look(self, folder: str, old: Album | None, known: dict[str, tuple[int, int]]) -> Album:
        seen, now = time.monotonic(), time.time_ns()
        path = self.folder / folder
        is_there = self.is_folder(folder)
        titles, folders, is_empty = self._list(folder)
        asked = [title for title in titles if title not in known]
        infos = known | dict(zip(asked, at_once(_info, map(path.joinpath, asked)), strict=True))
        files = {title: info for title in titles if (info := infos[title])}
        sidecars, unread = {}, []
        for title in files:
            if not title.lower().endswith(".xmp"):
                continue
            is_same = old and title in old.sidecars and old.files[title] == files[title]
            if is_same and (title in known or now - files[title][1] > _YOUNG):
                sidecars[title] = old.sidecars[title]
            else:
                unread.append(title)
        read = at_once(_read, map(path.joinpath, unread))
        sidecars |= dict(zip(unread, read, strict=True))
        trash = len(self.trash.keys(folder)) if is_there else 0
        seen = old.seen if known else seen
        return Album(is_there, is_empty, folders, trash, files, sidecars, seen)

    def changed(self, *paths: Path) -> None:
        """The app has changed these files or folders, or any if it does not say which."""
        self.look_again(*paths)
        with self._marking:
            self.version += 1

    def look_again(self, *paths: Path) -> None:
        """Do not trust what is known about these files or folders any more, or about any."""
        places = []
        if self.folder in paths:
            paths = ()
        for path in paths:
            *folders, title = path.relative_to(self.folder).parts
            hidden = next((n for n, name in enumerate(folders) if name.startswith(".")), None)
            if hidden is not None:  # in the trash
                folders, title = folders[:hidden], ""
            places.append(("/".join(folders), title))
        with self._marking:
            if not paths:  # sidecars that are still the same are not read again
                old = {name: replace(album, seen=-math.inf) for name, album in self._albums.items()}
                self._albums = old
            for folder, title in places:
                self._changed.setdefault(folder, set()).add(title)
                # It may be a folder that is gone or came back, with everything that was in it.
                name = inside(folder, title)
                for album in {*self._albums, self._looked_at}:
                    if title and f"{album}/".startswith(f"{name}/"):
                        self._changed.setdefault(album, set()).add(_ITSELF)

    def _group(
        self, folder: str, titles: Iterable[str], read: Callable[[Path], Sidecar | None]
    ) -> dict[str, Photo]:
        images: dict[str, list[Path]] = {}
        sidecars: dict[str, list[Path]] = {}
        place = self.folder / folder
        for title in titles:
            kind = sidecars if title[-4:].lower() == ".xmp" else images
            kind.setdefault(_stem(title), []).append(place / title)

        unsaved = [path for path in sorted(self.unsaved) if path.parent == place]
        images |= {path.stem: [path] for path in unsaved}
        owners = {title_of(self.unsaved[path]) for path in unsaved}
        photos: dict[str, Photo] = {}
        for stem, (title, kind, number) in group(images, {*sidecars, *owners}).items():
            photo = photos.setdefault(title, Photo(title))
            *more, path = images[stem]
            photo.extra += more
            if kind == "master":
                photo.master = path
            else:
                (photo.notes if kind == "note" else photo.scans)[number] = path
        for stem, paths in sidecars.items():
            # Another program may name its own one after another picture.
            master = photos[stem].master if stem in photos else None
            fitting = [path for path in paths if master and path.stem == master.name]
            path = [*paths, *fitting][-1]
            if stem not in photos and _is_empty(read(path)):
                photos[stem] = Photo(stem)
            if stem in photos:
                photos[stem].sidecar = path
        for photo in photos.values():
            photo.scans = dict(sorted(photo.scans.items()))
            photo.notes = dict(sorted(photo.notes.items()))
        for photo in photos.values():
            photo.name = inside(folder, photo.name)
        return {photo.name: photo for _, photo in sorted(photos.items())}

    def saved_scans(self, name: str) -> dict[int, Path]:
        return self.saved(self.photo(name).scans)

    def saved(self, scans: dict[int, Path]) -> dict[int, Path]:
        return {number: path for number, path in scans.items() if path not in self.unsaved}

    def unfinished(self) -> set[str]:
        """The photos that were remembered with ``keep_unfinished``. Raises OSError if this cannot
        be read, because the next one would replace it."""
        path = self.folder / FOLDER / UNFINISHED
        try:
            names = json.loads(path.read_text(encoding="utf-8"))
            return {name for name in names if isinstance(name, str)}
        except FileNotFoundError:
            return set()
        except (ValueError, TypeError):  # it was not written by this app
            path.rename(path.with_name(f"broken-{UNFINISHED}"))
            return set()

    def keep_unfinished(self, names: set[str]) -> None:
        """Remember which masters have to be made again, next to the photos themselves."""
        self.usual.check()
        path = self.folder / FOLDER / UNFINISHED
        if names:
            write_safely(path, json.dumps(sorted(names)))
        else:
            path.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                path.parent.rmdir()

    def photo(self, name: str) -> Photo:
        return self.find(name) or Photo(name)

    def find(self, name: str) -> Photo | None:
        """A photo as it is right now, None if it is not there."""
        folder, title = folder_of(name), title_of(name)
        start = (owner_of(title) or title).removesuffix("-note")  # it may belong to another photo
        titles = [other for other in self._list(folder)[0] if other.startswith(start)]
        return self._group(folder, titles, _read).get(name)

    def find_described(self, name: str) -> Photo | None:
        """The same, also if there is only a sidecar yet."""
        folder, title = folder_of(name), title_of(name)
        sidecars = [other for other in self._list(folder)[0] if other[-4:].lower() == ".xmp"]
        own = [self.folder / folder / other for other in sidecars if _stem(other) == title]
        return self.find(name) or (Photo(name, sidecar=own[-1]) if own else None)

    def next_name(self, prefix: str, digits: int, folder: str = "") -> str:
        pattern = re.compile(rf"^{re.escape(prefix)}-(\d+)(?:[-.].*)?$")
        unsaved = [path.name for path in self.unsaved if path.parent == self.folder / folder]
        names = [*(path.name for path in (self.folder / folder).iterdir()), *unsaved]
        numbers = [
            int(match[1])
            for name in names
            if (match := pattern.match(name)) and len(match[1]) >= digits
        ]
        return inside(folder, f"{prefix}-{max(numbers, default=0) + 1:0{digits}d}")

    def is_free(self, name: str, without: Collection[Path] = ()) -> bool:
        """Whether a photo can get this name, with all of its files, and nothing else changes.

        The files in ``without`` go at the same moment.
        """
        return self._is_free(title_of(name), *self._taken(folder_of(name), without))

    def _taken(self, folder: str, without: Collection[Path] = ()) -> tuple[set[str], set[str]]:
        """The stems of all pictures in a folder, and the titles that sidecars belong to.

        Not every file system tells small and capital letters apart, so they are all small here.
        """
        place = self.folder / folder
        paths = [*place.iterdir(), *(path for path in self.unsaved if path.parent == place)]
        images, sidecars = set(), {title_of(owner).casefold() for owner in self.unsaved.values()}
        for path in paths:
            if path in without:
                continue
            if path.suffix.lower() in IMAGE_SUFFIXES:
                images.add(path.stem.casefold())
            elif path.suffix.lower() == ".xmp":
                sidecars.add(Path(path.stem).stem.casefold())
        return images, sidecars

    @staticmethod
    def _is_free(title: str, images: set[str], sidecars: set[str]) -> bool:
        title = title.casefold()
        own = {title, f"{title}-1", f"{title}-note-1"}
        if own & images or title in sidecars:
            return False
        start = (owner_of(title) or title).removesuffix("-note")  # the others stay as they are
        images = {stem for stem in images if stem.startswith(start)}
        sidecars = {stem for stem in sidecars if stem.startswith(start)}
        before, after = group(images, sidecars), group(images | own, sidecars)
        is_whole = all(after[stem][0] == title for stem in own)
        return is_whole and all(after[stem] == before[stem] for stem in images)

    def free_name(self, name: str, taken: Iterable[str] = ()) -> str:
        """The name itself, or the next one that is free. ``taken`` are given away already."""
        return self.free_names([name], taken)[0]

    def free_names(self, names: list[str], taken: Iterable[str] = ()) -> list[str]:
        """The same for many photos in one folder, with a single look at it."""
        folder = folder_of(names[0])
        images, sidecars = self._taken(folder)
        images |= {title_of(other).casefold() for other in taken}
        next_ones: dict[tuple[str, int], int] = {}
        found = []
        for title in map(title_of, names):
            free = self._free_title(title, images, sidecars, next_ones)
            images.add(free.casefold())
            found.append(inside(folder, free))
        return found

    def _free_title(
        self,
        title: str,
        images: set[str],
        sidecars: set[str],
        next_ones: dict[tuple[str, int], int],
    ) -> str:
        """``next_ones`` keeps the numbers from which to go on for the next photo."""
        if self._is_free(title, images, sidecars):
            return title
        if not self.is_short(title):
            raise RequestError("invalid_name")
        numbered = re.fullmatch(r"(.+)-(\d{3,})", title)
        prefix, digits = (numbered[1], len(numbered[2])) if numbered else (title, 0)
        if (prefix, digits) not in next_ones:
            pattern = re.compile(rf"{re.escape(prefix.casefold())}-(\d{{{digits},}})(?:-.*)?")
            numbers = [int(match[1]) for stem in images if (match := pattern.fullmatch(stem))]
            # "name-2" would be the second scan of "name"
            next_ones[prefix, digits] = max(numbers, default=0) + 1 if numbered else 2
        while True:
            number = next_ones[prefix, digits]
            next_ones[prefix, digits] += 1
            free = f"{prefix}-{number:0{digits}d}" if numbered else f"{title} ({number})"
            if self._is_free(free, images, sidecars):
                return free

    @staticmethod
    def is_short(title: str) -> bool:
        """Whether all files of a photo can have names that begin like this."""
        return len(f"{title}-note-{LAST_NUMBER}.tiff.xmp".encode()) <= LONGEST

    @staticmethod
    def next_number(files: Collection[int]) -> int:
        """For another scan or note."""
        number = max(files, default=0) + 1
        if number > LAST_NUMBER:
            raise RequestError("too_many")
        return number

    @staticmethod
    def has_no_number_left(files: Collection[int]) -> bool:
        return max(files, default=0) >= LAST_NUMBER

    def read_sidecar(self, photo: Photo) -> Sidecar:
        if not photo.sidecar:
            return {}
        return self.read(photo.sidecar)

    def read(self, path: Path) -> Sidecar:
        """Of any sidecar, also in the trash, to write it again as a part of a change."""
        content = sidecar.load(path)
        data = sidecar.read(path, content)
        self._seen[path] = hashlib.sha256(content).digest(), copy.deepcopy(data)
        return data

    def write_sidecar(self, name: str, data: Sidecar, photo: Photo | None = None) -> None:
        """The sidecar is named after the master, even if the master does not exist yet.

        ``photo`` is what was found just now.
        """
        photo = photo or self.photo(name)
        with self.changes.begin() as change:
            image = photo.master and photo.master.name
            self.put_sidecar(change, name, data, photo.sidecar, image)

    def put_sidecar(
        self,
        change: Change,
        name: str,
        data: Sidecar,
        old: Path | None,
        image: str | None = None,
        *,
        is_kept: bool = False,
        is_by_app: bool = False,
    ) -> None:
        """Write a sidecar as a part of a change.

        ``old`` is the one until now, wherever it is. It is one of the earlier versions then unless
        nobody can miss it, or with ``is_kept`` shown on its own in the trash. ``image`` is the name
        of the master then. ``is_by_app`` tells that nobody has asked for what is new in it.
        """
        staged = self._stage_sidecar(change, (name, data, old, image), is_by_app)
        self._put_staged(change, staged, is_kept)

    def put_sidecars(
        self, change: Change, many: Iterable[tuple], *, is_by_app: bool = False
    ) -> None:
        """The same for many at once, each with its name, data, old one and image."""
        all_staged = at_once(lambda one: self._stage_sidecar(change, one, is_by_app), many)
        for staged in list(all_staged):
            self._put_staged(change, staged, False)

    def _stage_sidecar(
        self, change: Change, one: tuple, is_by_app: bool
    ) -> tuple[Path, Path, Path | None]:
        name, data, old, image = one
        data = {key: value for key, value in data.items() if key != "untouched"}
        place = self.path(name, f"{image or title_of(name) + self.suffix}.xmp")
        if old and old.parent == place.parent:
            is_same_photo = _stem(old.name) == title_of(name)  # it may only get another case
            is_only_spelled = is_same_photo and old.name.casefold() == place.name.casefold()
            if is_only_spelled or change.is_there(place):  # there may be two for this photo
                place = old
        temporary = change.stage(place.parent, ".xmp")
        if not old:
            sidecar.write(temporary, data | ({"untouched": True} if is_by_app else {}))
            set_time(temporary)
            return temporary, place, old

        def write() -> None:
            """Also what another program has changed in it since it was read."""
            file, content = size_and_time(old), sidecar.load(old)
            digest, before = self._seen.get(old, (None, {}))
            is_same = digest in (None, hashlib.sha256(content).digest())
            now = data if is_same else sidecar.merged(before, data, sidecar.read(old, content))
            now.pop("untouched", None)
            change.needless.discard(old)
            if sidecar.is_untouched(old, content):
                change.needless.add(old)
                now |= {"untouched": True} if is_by_app else {}
            sidecar.write(temporary, now, old, content)
            set_time(temporary)
            change.expect(old, file)

        def write_again() -> None:
            if size_and_time(old) != change.expected[old]:
                write()

        write()
        change.last.append(write_again)
        return temporary, place, old

    @staticmethod
    def _put_staged(change: Change, staged: tuple, is_kept: bool) -> None:
        temporary, place, old = staged
        if old:
            change.discard(old, is_version=not is_kept, by=place)
        change.add(temporary, place)

    def rename(self, change: Change, renamed: Iterable[tuple[Photo, str, Sidecar]]) -> None:
        """Rename all files of photos, with their new names and what their sidecars will say. The
        folder may be another one."""
        sidecars = []
        for photo, new_name, data in renamed:
            old, new = title_of(photo.name), title_of(new_name)
            for path in photo.files:
                if path != photo.sidecar:
                    change.move(path, self.path(new_name, new + path.name.removeprefix(old)))
            image = photo.master and new + photo.master.name.removeprefix(old)
            sidecars.append((new_name, data, photo.sidecar, image))
        self.put_sidecars(change, sidecars)
