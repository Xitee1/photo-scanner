"""The folders with the photos. What lies in a folder is what the app shows.

All folders lie in one that is called the base here. The name of a folder is the way to it from
there, like "Oma/Album 1", and is empty for the base itself. The name of a photo begins with that of
its folder: "Oma/Album 1/foto-0004".

One photo consists of these files:

    foto-0004.tif         master, made from all scans
    foto-0004-1.tif       first scan, untouched apart from quarter turns
    foto-0004-note-1.tif  scanned note, for example the back of the photo
    foto-0004.tif.xmp     sidecar with the note, rotation, crop and details of the scans
"""

import contextlib
import json
import os
import re
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path

from photo_scanner import sidecar
from photo_scanner.changes import FOLDER, Change, Changes
from photo_scanner.errors import RequestError
from photo_scanner.settings import FORBIDDEN, make_folder, own, write_text
from photo_scanner.sidecar import Sidecar
from photo_scanner.trash import Trash

UNFINISHED = "unfinished.json"
IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
_NOT_SHOWN = {"@eaDir", "#recycle", "#snapshot", "lost+found"}  # made by a NAS or file system
_PART = re.compile(r"^(?P<name>.+?)-(?P<note>note-)?(?P<number>[1-9]\d{0,2})$")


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


def _is_shown(name: str) -> bool:
    try:
        name.encode()  # names from old computers may be no text
    except UnicodeEncodeError:
        return False
    return not name.startswith(".") and name not in _NOT_SHOWN


def _is_empty(path: Path) -> bool:
    """Whether a sidecar without files belongs to a photo that waits for a new scan."""
    try:
        return bool(sidecar.read(path).get("master", {}).get("empty"))
    except RequestError:
        return False


@dataclass
class Photo:
    name: str
    master: Path | None = None
    scans: dict[int, Path] = field(default_factory=dict)
    notes: dict[int, Path] = field(default_factory=dict)
    sidecar: Path | None = None

    @property
    def files(self) -> list[Path]:
        paths = [self.master, *self.scans.values(), *self.notes.values(), self.sidecar]
        return [path for path in paths if path]


class Library:
    def __init__(self, folder: Path, suffix: str) -> None:
        self.folder = folder  # the base
        self.suffix = suffix  # of new files
        self.unsaved: dict[Path, str] = {}  # files that are not written yet, and their photos
        folder.mkdir(parents=True, exist_ok=True)
        if folder.stat().st_uid == 0:  # also if Docker has made it
            with contextlib.suppress(OSError):  # not every file system knows owners
                own(folder)
        self.trash = Trash(folder)
        self.changes = Changes(folder)

    def is_folder(self, folder: str) -> bool:
        """Whether there is a folder that may be shown. Links could lead anywhere."""
        path = self.folder
        for part in folder.split("/") if folder else ():
            path /= part
            if not part or not _is_shown(part) or path.is_symlink() or not path.is_dir():
                return False
        return True

    def is_reachable(self) -> bool:
        """A network drive may be gone for a while."""
        try:
            with os.scandir(self.folder):
                return True
        except OSError:
            return False

    def nearest(self, folder: str) -> str:
        """The folder itself, or if it is gone the first one above it that is there."""
        while not self.is_folder(folder):
            folder = folder_of(folder)
        return folder

    def folders(self, folder: str = "") -> list[str]:
        """The names of the folders that lie directly in a folder."""
        if not self.is_folder(folder):
            return []
        with os.scandir(self.folder / folder) as entries:
            found = [
                entry.name
                for entry in entries
                if _is_shown(entry.name) and entry.is_dir(follow_symlinks=False)
            ]
        return [inside(folder, title) for title in sorted(found)]

    def make_folder(self, folder: str, title: str) -> str:
        """Returns the name of the new folder. Raises ValueError, FileExistsError or OSError."""
        name = self._free_folder(folder, title)
        make_folder(self.folder / name)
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
        return self._free_folder(folder_of(folder), title, title_of(folder))

    def is_empty(self, folder: str) -> bool:
        """Whether there is nothing at all in a folder, also nothing that is hidden."""
        with os.scandir(self.folder / folder) as entries:
            return next(entries, None) is None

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
        is_known = path.suffix.lower() in (*IMAGE_SUFFIXES, ".xmp") and _is_shown(title)
        if not is_known or inside(folder, title) != name or not self.is_folder(folder):
            return None
        return path if path.is_file() and not path.is_symlink() else None

    def name(self, path: Path) -> str:
        """Of a file or folder, from the base."""
        return path.relative_to(self.folder).as_posix()

    def photos(self, folder: str = "") -> dict[str, Photo]:
        """All photos in a folder, sorted by name."""
        images: dict[str, Path] = {}
        sidecars: dict[str, Path] = {}
        paths = sorted((self.folder / folder).iterdir()) if self.is_folder(folder) else []
        for path in paths:
            if not _is_shown(path.name) or path.is_symlink() or not path.is_file():
                continue
            if path.suffix.lower() in IMAGE_SUFFIXES:
                images[path.stem] = path
            elif path.suffix.lower() == ".xmp" and Path(path.stem).suffix.lower() in IMAGE_SUFFIXES:
                sidecars[Path(path.stem).stem] = path

        unsaved = [path for path in sorted(self.unsaved) if path.parent == self.folder / folder]
        images |= {path.stem: path for path in unsaved}
        known = {*images, *sidecars, *(title_of(self.unsaved[path]) for path in unsaved)}
        photos: dict[str, Photo] = {}
        for stem, path in images.items():
            part = _PART.match(stem)
            # "foto-12" is only a scan if there is a photo called "foto".
            if part and part["name"] in known:
                photo = photos.setdefault(part["name"], Photo(part["name"]))
                group = photo.notes if part["note"] else photo.scans
                group[int(part["number"])] = path
            else:
                photos.setdefault(stem, Photo(stem)).master = path
        for stem, path in sidecars.items():
            if stem not in photos and _is_empty(path):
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
        scans = self.photo(name).scans
        return {number: path for number, path in scans.items() if path not in self.unsaved}

    def unfinished(self) -> set[str]:
        """The photos that were remembered with ``keep_unfinished``."""
        try:
            names = json.loads((self.folder / FOLDER / UNFINISHED).read_text(encoding="utf-8"))
            return {name for name in names if isinstance(name, str)}
        except (OSError, ValueError, TypeError):
            return set()

    def keep_unfinished(self, names: set[str]) -> None:
        """Remember which masters have to be made again, next to the photos themselves."""
        path = self.folder / FOLDER / UNFINISHED
        if names:
            make_folder(path.parent)
            write_text(path, json.dumps(sorted(names)))
        else:
            path.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                path.parent.rmdir()

    def photo(self, name: str) -> Photo:
        return self.photos(folder_of(name)).get(name, Photo(name))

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

    def is_free(self, name: str, taken: Iterable[str] = (), without: Collection[Path] = ()) -> bool:
        """Whether a photo can get this name without touching any other file.

        ``taken`` are names that are given away at the same moment, the files in ``without`` go.
        """
        folder = self.folder / folder_of(name)
        paths = [*folder.iterdir(), *(path for path in self.unsaved if path.parent == folder)]
        # Not every file system tells small and capital letters apart.
        stems = {title_of(other).casefold() for other in taken}
        for path in paths:
            image = Path(path.stem) if path.suffix.lower() == ".xmp" else path
            if path not in without and image.suffix.lower() in IMAGE_SUFFIXES:
                stems.add(image.stem.casefold())
        groups = {part["name"] for stem in stems if (part := _PART.match(stem))}
        title = title_of(name).casefold()
        part = _PART.match(title)  # "foto-12" would become a scan of "foto"
        return title not in stems | groups and not (part and part["name"] in stems)

    def free_name(self, name: str, taken: Collection[str] = ()) -> str:
        """The name itself, or the next one that is free."""
        if self.is_free(name, taken):
            return name
        folder, title = folder_of(name), title_of(name)
        numbered = re.fullmatch(r"(.+)-(\d{3,})", title)
        if numbered:
            prefix, digits = numbered[1], len(numbered[2])
            first = int(self.next_name(prefix, digits, folder).rpartition("-")[2])
            titles = (f"{prefix}-{n:0{digits}d}" for n in count(first))
        else:  # "name-2" would be the second scan of "name"
            titles = (f"{title} ({n})" for n in count(2))
        names = (inside(folder, other) for other in titles)
        return next(other for other in names if self.is_free(other, taken))

    def read_sidecar(self, photo: Photo) -> Sidecar:
        return sidecar.read(photo.sidecar) if photo.sidecar else {}

    def write_sidecar(self, name: str, data: Sidecar) -> None:
        """The sidecar is named after the master, even if the master does not exist yet."""
        photo = self.photo(name)
        image = photo.master or self.folder / f"{name}{self.suffix}"
        path = image.with_name(f"{image.name}.xmp")
        sidecar.write(path, data, photo.sidecar)
        if photo.sidecar and photo.sidecar != path:
            photo.sidecar.unlink()

    def put_sidecar(
        self, change: Change, name: str, data: Sidecar, old: Path | None, image: str | None = None
    ) -> None:
        """Write a sidecar as a part of a change.

        ``old`` is the one until now, wherever it is. ``image`` is the name of the master then.
        """
        place = self.path(name, f"{image or title_of(name) + self.suffix}.xmp")
        if old and old != place and change.is_there(place):  # there are two for this photo
            place = old
        temporary = place.with_name(f".{place.name}.new")
        sidecar.write(temporary, data, old)
        if old:
            change.remove(old)
        change.add(temporary, place)

    def rename(self, change: Change, photo: Photo, new_name: str, data: Sidecar) -> None:
        """Rename all files of a photo, ``data`` is for its sidecar. The folder may be another."""
        old, new = title_of(photo.name), title_of(new_name)
        for path in photo.files:
            if path != photo.sidecar:
                change.move(path, self.path(new_name, new + path.name.removeprefix(old)))
        image = photo.master and new + photo.master.name.removeprefix(old)
        self.put_sidecar(change, new_name, data, photo.sidecar, image)
