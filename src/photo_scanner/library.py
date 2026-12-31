"""The folder with the photos. What lies in the folder is what the app shows.

One photo consists of these files:

    foto-0004.tif         master, made from all scans
    foto-0004-1.tif       first scan, untouched apart from quarter turns
    foto-0004-note-1.tif  scanned note, for example the back of the photo
    foto-0004.tif.xmp     sidecar with the note, rotation, crop and details of the scans
"""

import contextlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from photo_scanner import sidecar
from photo_scanner.settings import own
from photo_scanner.sidecar import Sidecar
from photo_scanner.trash import Trash

IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
_PART = re.compile(r"^(?P<name>.+?)-(?P<note>note-)?(?P<number>[1-9]\d{0,2})$")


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
        self.folder = folder
        self.suffix = suffix  # of new files
        self.unsaved: set[Path] = set()  # belong to a photo already, but are not written yet
        folder.mkdir(parents=True, exist_ok=True)
        if folder.stat().st_uid == 0:  # also if Docker has made it
            with contextlib.suppress(OSError):  # not every file system knows owners
                own(folder)
        self.trash = Trash(folder)

    def photos(self) -> dict[str, Photo]:
        """All photos in the folder, sorted by name."""
        images: dict[str, Path] = {}
        sidecars: dict[str, Path] = {}
        for path in sorted(self.folder.iterdir()):
            if path.name.startswith(".") or not path.is_file():
                continue
            if path.suffix.lower() in IMAGE_SUFFIXES:
                images[path.stem] = path
            elif path.suffix.lower() == ".xmp" and Path(path.stem).suffix.lower() in IMAGE_SUFFIXES:
                sidecars[Path(path.stem).stem] = path

        images |= {path.stem: path for path in sorted(self.unsaved)}
        photos: dict[str, Photo] = {}
        for stem, path in images.items():
            part = _PART.match(stem)
            # "foto-12" is only a scan if there is a photo called "foto".
            if part and (part["name"] in images or part["name"] in sidecars):
                photo = photos.setdefault(part["name"], Photo(part["name"]))
                group = photo.notes if part["note"] else photo.scans
                group[int(part["number"])] = path
            else:
                photos.setdefault(stem, Photo(stem)).master = path
        for stem, path in sidecars.items():
            if stem not in photos and sidecar.read(path).get("master", {}).get("empty"):
                photos[stem] = Photo(stem)
            if stem in photos:
                photos[stem].sidecar = path
        for photo in photos.values():
            photo.scans = dict(sorted(photo.scans.items()))
            photo.notes = dict(sorted(photo.notes.items()))
        return dict(sorted(photos.items()))

    def saved_scans(self, name: str) -> dict[int, Path]:
        scans = self.photo(name).scans
        return {number: path for number, path in scans.items() if path not in self.unsaved}

    def photo(self, name: str) -> Photo:
        return self.photos().get(name, Photo(name))

    def next_name(self, prefix: str, digits: int) -> str:
        pattern = re.compile(rf"^{re.escape(prefix)}-(\d+)(?:[-.].*)?$")
        numbers = [
            int(match[1])
            for path in self.folder.iterdir()
            if (match := pattern.match(path.name)) and len(match[1]) >= digits
        ]
        return f"{prefix}-{max(numbers, default=0) + 1:0{digits}d}"

    def read_sidecar(self, photo: Photo) -> Sidecar:
        return sidecar.read(photo.sidecar) if photo.sidecar else {}

    def write_sidecar(self, name: str, data: Sidecar) -> None:
        """The sidecar is named after the master, even if the master does not exist yet."""
        photo = self.photo(name)
        image = photo.master.name if photo.master else f"{name}{self.suffix}"
        path = self.folder / f"{image}.xmp"
        sidecar.write(path, data, photo.sidecar)
        if photo.sidecar and photo.sidecar != path:
            photo.sidecar.unlink()

    def rename(self, photo: Photo, new_name: str) -> list[tuple[Path, Path]]:
        """Rename all files of a photo, the sidecar has to be written afterwards.

        Returns the old and the new path of every file.
        """
        if new_name in self.photos():
            raise FileExistsError(new_name)
        moves = [
            (path, path.with_name(new_name + path.name.removeprefix(photo.name)))
            for path in photo.files
        ]
        for path, new_path in moves:
            path.rename(new_path)
        return moves
