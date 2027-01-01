"""Scans that have no file yet.

They wait on the disk of the computer, because the folder with the photos may be slow. This saves
memory, and nothing gets lost if the app is ended before they have got their files.
"""

import contextlib
import json
import logging
import os
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from photo_scanner.changes import write_safely
from photo_scanner.settings import make_folder, own

log = logging.getLogger(__name__)


@dataclass(eq=False)
class Unsaved:
    kind: str  # like that of the request
    image: np.ndarray
    entry: dict
    options: dict
    folder: str  # the base of the folders with photos
    version: int  # different for every scan
    library: str = ""  # the id of the base, another drive may be there later
    place: str = ""  # the folder for the photo, from the base
    photo: str | None = None  # None until it is clear which one it is
    after: int | None = None  # version of the scan that it follows, it belongs to the same photo
    replaces: str | None = None  # the capture of the scan that goes away for this one
    file: str | None = None  # from the base
    is_new: bool = False  # starts a new photo
    source: str | None = None  # the file of a camera on the shelf, before that its path
    others: list = field(default_factory=list)  # captures of the photo, they tell that it is this
    unlike: list = field(default_factory=list)  # captures of photos that it cannot be
    texts: dict = field(default_factory=dict)  # what was entered for its photo, until it is saved
    # The capture of the scan that it is cut from. Then this is only what can be shown of it until
    # the scan is replaced by all of its parts.
    part_of: str | None = None
    is_kept: bool = False  # lies on the shelf
    is_late: bool = False  # could not be saved, that is tried again
    is_told: bool = False  # the user knows
    is_old: bool = False  # from before the app was started, and its photo is not checked yet
    is_unsure: bool = False  # it may be saved already, only the answer was lost
    is_noted: bool = False  # what is known about it now lies there as well


PASSING = ("image", "is_kept", "is_late", "is_told", "is_old", "is_unsure", "is_noted")


class Shelf:
    def __init__(
        self,
        folder: Path,
        is_uploaded: Callable[[str], bool] = lambda _: False,
        show: Callable[[Path, dict], np.ndarray] | None = None,
    ) -> None:
        self._folder = folder
        self._show = show  # makes the picture again from the file of a camera and its entry
        self._is_uploaded = is_uploaded  # if a photo of a camera, by its capture, can come again
        self.left: set[int] = set()  # are saved, but could not be removed here yet
        self.broken: list[str] = []  # names of files that were not complete, they are put aside

    def put(self, scan: Unsaved) -> None:
        """Also to change what is known about it."""
        try:
            self._put(scan)
        except OSError:
            if scan.source and not scan.is_kept:  # it is made again from the upload
                self.remove(scan)
            raise

    def _put(self, scan: Unsaved) -> None:
        scan.is_noted = False
        make_folder(self._folder)
        if scan.source and not scan.is_kept:
            scan.source = self._copied(Path(scan.source), f"{scan.version}")
        details = {k: v for k, v in vars(scan).items() if k not in PASSING}
        path = self._folder / f"{scan.version}.npy"
        record = path.with_suffix(".json")
        # Comes first, so there never is a picture that nobody knows anything about.
        write_safely(record, json.dumps(details))
        if not scan.is_kept:
            try:
                with path.open("wb") as file:
                    np.save(file, scan.image)
                    file.flush()
                    os.fsync(file.fileno())
                own(path)
            except OSError:  # it would only take the space that others need
                for unfinished in self._files(scan.version):
                    unfinished.unlink(missing_ok=True)
                raise
        scan.is_noted = True
        if not scan.is_kept:  # the memory gets free
            scan.image, scan.is_kept = np.load(path, mmap_mode="r"), True

    def _copied(self, source: Path, stem: str) -> str:
        """Every photo has the file of the camera for itself. Without its record nobody misses it,
        because the upload is still there then."""
        place = self._folder / f"{stem}{source.suffix}"
        if source != place:
            place.unlink(missing_ok=True)
            try:
                os.link(source, place)
            except OSError:  # not every disk can do this
                with source.open("rb") as old, place.open("wb") as new:
                    shutil.copyfileobj(old, new, 1 << 20)
                    new.flush()
                    os.fsync(new.fileno())
                own(place)
        return place.name

    def source(self, scan: Unsaved) -> Path:
        return self._folder / scan.source

    def _files(self, version: int | str) -> list[Path]:
        """The record comes last."""
        found = self._folder.glob(f"{version}.*")
        return sorted(found, key=lambda path: path.suffix == ".json")

    def last_version(self) -> int:
        names = [path.stem for path in self._folder.glob("[!.]*.npy")]
        return max((int(name) for name in names if name.isdecimal()), default=0)

    def versions(self) -> set[int]:
        return {int(path.stem) for path in self._folder.glob("[!.]*.json") if path.stem.isdecimal()}

    def remove(self, scan: Unsaved) -> None:
        self.left.add(scan.version)
        self.tidy()

    def tidy(self) -> None:
        """Remove those that are saved, again if this was not possible the last time."""
        for version in list(self.left):
            try:
                for path in reversed(self._files(version)):
                    path.unlink(missing_ok=True)
                self.left.discard(version)
            except OSError as error:
                log.warning("cannot remove a scan that is saved: %s", error)

    def scans(self, folder: str) -> Iterator[Unsaved]:
        """Those that belong to this base, in their order. They stay here."""
        known = {field.name for field in fields(Unsaved)}
        for path in sorted(self._folder.glob("[!.]*.json")):
            details: dict = {}
            try:
                details = json.loads(path.read_text(encoding="utf-8"))
                if details["folder"] == folder:
                    if source := details.get("source"):
                        (self._folder / source).stat()
                    image = self._load(path.with_suffix(".npy"), details)
                    details = {key: value for key, value in details.items() if key in known}
                    others = details.get("others", [])  # those of earlier versions were lists
                    details["others"] = [one for one in others if isinstance(one, str)]
                    yield Unsaved(image=image, **details | {"is_kept": True, "is_noted": True})
            except (ValueError, TypeError, KeyError, EOFError, FileNotFoundError) as error:
                entry = details.get("entry") if isinstance(details, dict) else None
                if entry and details.get("source") and self._is_uploaded(entry.get("capture", "")):
                    for unfinished in self._files(path.stem):  # it is made again
                        unfinished.unlink(missing_ok=True)
                    continue
                self._put_aside(*reversed(self._files(path.stem)), reason=error)
            except OSError as error:  # it may be readable the next time
                log.warning("cannot read %s: %s", path, error)
        for path in self._folder.glob("[!.]*.npy"):
            if not path.with_suffix(".json").exists():
                self._put_aside(path, reason="nothing is known about it")
        for path in self._folder.glob("[!.]*.*"):
            is_source = path.is_file() and path.suffix not in (".json", ".npy")
            if is_source and not path.with_suffix(".json").exists():
                path.unlink(missing_ok=True)  # its photo is saved, or the upload is still there

    def _load(self, path: Path, details: dict) -> np.ndarray:
        try:
            return np.load(path, mmap_mode="r")
        except (ValueError, EOFError, FileNotFoundError) as error:
            source = details.get("source")
            if not source or not self._show or self._is_uploaded(details["entry"]["capture"]):
                raise
            log.warning("%s is made again from the file of the camera: %s", path, error)
        try:
            image = self._show(self._folder / source, details["entry"])
        except OSError:
            raise
        except Exception as error:  # whatever is wrong with a file from somewhere else
            raise ValueError("the file of the camera is damaged as well") from error
        with path.open("wb") as file:
            np.save(file, image)
            file.flush()
            os.fsync(file.fileno())
        own(path)
        return np.load(path, mmap_mode="r")

    def _put_aside(self, *paths: Path, reason: object) -> None:
        """The app has ended while a scan was written. Somebody may still want to look at it."""
        log.warning("%s is not complete: %s", paths[0], reason)
        self.broken.append(paths[0].name)
        with contextlib.suppress(OSError):
            make_folder(self._folder / "broken")
            for path in paths:
                if path.exists():
                    path.rename(self._folder / "broken" / path.name)
