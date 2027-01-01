"""Runs scans and keeps the masters up to date."""

import contextlib
import copy
import functools
import hashlib
import json
import logging
import math
import os
import shutil
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Container, Iterable, Iterator
from concurrent.futures import Executor
from dataclasses import asdict, astuple, dataclass, field, replace
from datetime import datetime
from itertools import count
from pathlib import Path
from typing import Literal
from uuid import uuid4

import cv2
import numpy as np
import yaml

from photo_scanner import (
    camera,
    changes,
    dates,
    export,
    finding,
    images,
    orientation,
    processing,
    repeats,
    settings,
)
from photo_scanner.backs import Reader, Reading
from photo_scanner.capabilities import Capabilities
from photo_scanner.changes import (
    Change,
    Outdated,
    Unsettled,
    forget_staging,
    is_same,
    is_there,
    is_unchanged,
    rename,
    set_time,
    size_and_time,
    staging,
    time_for,
)
from photo_scanner.copies import Copies
from photo_scanner.discovery import Search
from photo_scanner.drafts import Drafts, look_of, size_of
from photo_scanner.errors import RequestError
from photo_scanner.freshen import Look, Plain, visible
from photo_scanner.images import MM_PER_INCH
from photo_scanner.imports import Imports, Upload
from photo_scanner.library import (
    LONGEST,
    NO_ALBUM,
    Album,
    Library,
    Photo,
    at_once,
    folder_of,
    inside,
    renamed,
    title_of,
)
from photo_scanner.live import LiveView
from photo_scanner.network import Network, NetworkScanner, NoFlatbed, identify
from photo_scanner.plains import Plains
from photo_scanner.previews import LARGE, Pictures, Previews
from photo_scanner.processing import Alignment, Geometry, LightField, Scan
from photo_scanner.profile import Profile, load_light
from photo_scanner.scanner import Area, Found, Scanner, ScannerError, ScanStopped
from photo_scanner.settings import (
    Folders,
    ScannerSettings,
    ScanSettings,
    Settings,
    make_folder,
    own,
    write_text,
)
from photo_scanner.sidecar import Automatic, MasterEntry, ScanEntry, Sidecar, clean_tags
from photo_scanner.trash import Deletion
from photo_scanner.unsaved import Shelf, Unsaved
from photo_scanner.usual import WrongFolder, sees_new_mounts
from photo_scanner.workers import (
    Heavy,
    Kept,
    all_memory,
    free_memory,
    queue,
    start_lasting,
    step_back_behind_all,
)

log = logging.getLogger(__name__)

# Details of a scan that the browser does not need
HIDDEN = (
    "file",
    "streaks",
    "written",
    "known_text",
    "original",
    "view",
    "pixels",
    "paper_mm",
    "light",
)
RETRY_SECONDS = 20  # until something is saved again that could not be saved
CLEANING_SECONDS = 24 * 3600  # between two looks for what has been in the trash too long
MASTER_OPTIONS = ("cut_border", "detect_turn", "remove_streaks", "even_light")
# What the scan before the next one has met with, it stays visible until then
LASTING = {"scan_broken", "too_large", "nothing_found", "too_close", "at_the_edge", "scan_failed"}
LASTING |= {"already_scanned", "already_scanned_n"}
HERE = {"not_saved", "scan_needs_space", "scan_waits", "import_waits"}
WAITING = {*HERE, "not_safe", "scan_elsewhere"}  # as long as there are such scans
# Parts of what the drivers say, and what helps then
FAULTS = {
    "disconnected": "scanner_gone",
    "not connected": "scanner_gone",
    "Device busy": "scanner_is_used",
    "cover is open": "cover_open",
    "not enough temporary disk space": "scan_temporary_space",
}
MASTER_FILE = ("master_file", "master_digest")  # tell which file the app has written
LOOK = ("size_mm", "upright")  # of a scan whose master is not made yet
PLACE = ("scanned", "position_mm")  # no two scans have the same
RAW_DETAILS = ("scanned", "scanner", "dpi", "color", "depth", "matrix")  # as the scanner sent it
OF_CAMERA = ("original", "camera_setup", "part", "parts")
ASSIGNED_KEPT = 50  # scans whose photos are remembered for those that follow them
# Seconds between two looks for photos without a small version, and after the last request until
# nobody seems to be there
PLAIN_PAUSE, QUIET_SECONDS = 5, 4
PLAIN_LATER = 600  # until those that belong to no photo any more are removed
# Bytes of small versions of photos to recognise them when they are scanned again, and of the
# shifts between two scans of a photo.
REFERENCES_KEPT, ALIGNMENTS_KEPT = 200_000_000, 100_000_000
REFERENCE_DPI = processing.ALIGN_DPI
# Memory for a master: a scan while it is read and turned, a layer of each scan and the rest. For
# two scans of 10 x 15 cm with 2400 x 1200 dpi and 16 bit this is 1.6 GB, 1.3 GB were measured.
SCAN_FACTOR, MEMORY_MORE = 2.2, 250_000_000
# The same while two scans are compared, with the bytes for every pixel at ALIGN_DPI
COMPARED_FACTOR, COMPARED_MORE, COMPARED_BYTES = 1.7, 320_000_000, 36
# Processors for the masters, all others stay free. Each needs so much memory for its part.
CORES, CORE_MEMORY = max(1, min(4, (os.cpu_count() or 1) // 2)), 300_000_000
TRIES = 3  # to look at a folder while nothing changes in it
COMPARING_SECONDS = 8  # to find out what was scanned already, the carriage needs 10 to move back
PATIENCE = 60  # seconds that recognising a scan waits for memory at most
SAME_ANGLE, SAME_CROP_MM = 0.1, 0.3  # differences that are not worth another master
SPOT_MM = 1  # that are measured at most when a colour is picked
DIRECT_DPI = 400  # up to which a note is found in its own scan
SEARCH_SHARE = 0.15  # of the progress, the rest is for the main scan
TYPICAL_PHOTO = (109, 77)  # mm, for the estimate before a scan


@dataclass(frozen=True)
class Seen:
    """What a scan of the whole glass has shown."""

    preview: np.ndarray
    prints: list[finding.Print]
    scanner: str
    # Photos that are left out because they were scanned lying the same way, by their places
    left_out: dict[Area, str] = field(default_factory=dict)
    # Captures of photos that it cannot be, by the places of the new ones: they lay the same way but
    # look different, or are another one on the glass
    unlike: dict[Area, list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class Request:
    kind: str  # auto, photo, scan, note or setup
    photo: str | None = None  # that gets the scan or note
    replace: bool = False
    folder: str | None = None  # where the browser believes that new scans go to, then where they go
    capture: str | None = None  # of a scan instead of its photo, which may have no name yet
    after: int | None = None  # a scan that has no photo yet, this one belongs to the same
    # What was meant when the request came, the names may change until the scan is there.
    replaces: str | None = None  # the capture of a scan
    others: tuple[str, ...] = ()  # those of all scans of the photo
    # If somebody was asked after the search, and the scan goes on without another one
    seen: Seen | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class Opened:
    """What is open in the browser window that was used last."""

    window: object
    folder: str
    photo: str | None
    capture: str | None  # of its scan as long as the photo has no name


@dataclass(frozen=True)
class Question:
    """A scan that has ended after the search, until somebody says that it shall go on."""

    id: str
    keys: list[str]  # of the troubles that it is about
    request: Request


@dataclass(frozen=True)
class Setup:
    """What the white sheet has shown, not saved yet."""

    light: LightField
    measured: str
    streaks: list[tuple[int, int]]
    picture: bytes


def _sum(seconds: list[float | None]) -> float | None:
    """The sum, None if one of the times is not known."""
    return None if None in seconds else sum(seconds)


def _now() -> str:
    return datetime.now().isoformat(sep=" ", timespec="seconds")


def _time_of(info: tuple[int, int]) -> str:
    """When a file was changed, written like the time of a scan."""
    return datetime.fromtimestamp(info[1] / 1e9).isoformat(sep=" ", timespec="seconds")


def _cut(samples: np.ndarray, area: Area, wanted: Area, dpi: tuple[int, int]) -> np.ndarray:
    x, y = dpi[0] / MM_PER_INCH, dpi[1] / MM_PER_INCH
    rows = slice(round((wanted.top - area.top) * y), round((wanted.bottom - area.top) * y))
    columns = slice(round((wanted.left - area.left) * x), round((wanted.right - area.left) * x))
    return samples[rows, columns]


def _turned_line(line: list[float], degrees: int) -> list[tuple[float, float]]:
    """Two points on a picture after it was turned like by ``images.turned``."""
    ends = [(line[0], line[1]), (line[2], line[3])]
    for _ in range(degrees // 90 % 4):
        ends = [(y, 1 - x) for x, y in ends]
    return ends


def _as_read(
    cuts: list[tuple[np.ndarray, ScanEntry]], turn: int
) -> list[tuple[np.ndarray, ScanEntry]]:
    """The photos in a scan from top to bottom, and from left to right at the same height.

    ``turn`` is that of the scan, because it counts how somebody sees it.
    """
    if not all("position_mm" in entry for _, entry in cuts):
        return cuts
    places = {}
    for number, (image, entry) in enumerate(cuts):
        (left, top), (dpi_x, dpi_y) = entry["position_mm"], entry["dpi"]
        right = left + image.shape[1] / dpi_x * MM_PER_INCH
        bottom = top + image.shape[0] / dpi_y * MM_PER_INCH
        for _ in range(turn // 90 % 4):
            left, top, right, bottom = -bottom, left, -top, right
        places[number] = left, top, right, bottom
    ordered = []
    while places:
        _, top, _, bottom = min(places.values(), key=lambda place: place[1])
        row = [n for n, (_, begin, _, end) in places.items() if begin < (top + bottom) / 2]
        ordered += sorted(row, key=places.get)
        for number in row:
            del places[number]
    return [cuts[number] for number in ordered]


def _small_version(image: np.ndarray, dpi: tuple[int, int]) -> np.ndarray:
    """A small version to look for photos and lid, with values from 0 to 1."""
    size = (
        round(count / own * finding.GAP_DPI)
        for count, own in zip(image.shape[1::-1], dpi, strict=True)
    )
    return images.to_float(images.resize(image, *size))


def _hide_beyond(
    image: np.ndarray,
    colours: np.ndarray,
    place: Area,
    dpi: tuple[int, int],
    point: tuple[float, float],
    side: np.ndarray,
) -> None:
    """Give everything beyond a line these ``colours``, one for every column.

    The picture lies at ``place``. The line goes through a ``point``, and ``side`` leads away from
    it to what stays.
    """
    x, y = dpi[0] / MM_PER_INCH, dpi[1] / MM_PER_INCH
    left, top = round(place.left * x) / x, round(place.top * y) / y
    for row, line in enumerate(image):  # a mask for all pixels would need much more memory
        down = (top + (row + 0.5) / y - point[1]) * side[1]
        if abs(side[0]) < 1e-9:
            if down < 0:
                line[:] = colours
            continue
        border = round((point[0] - down / side[0] - left) * x)
        border = min(max(border, 0), len(line))
        hidden = slice(0, border) if side[0] > 0 else slice(border, None)
        line[hidden] = colours[hidden]


def _streaks_of(samples: np.ndarray, area: Area, dpi: tuple[int, int], linear: bool) -> dict:
    """For the scan of a photo between others, from more lid than there is in it."""
    step = max(1, dpi[1] // processing.ANALYSIS_DPI)  # more rows are not needed
    samples = images.samples_to_srgb(samples[::step], linear)
    lines = Scan(samples, (dpi[0], dpi[1] / step), area.left, area.top)
    lines.measure_streaks()
    return {} if lines.streaks is None else {"streaks": lines.pack_streaks()}


def network_state(scanner: NetworkScanner) -> dict:
    """What the browser shows of a network scanner."""
    return {
        "id": scanner.id,
        "label": scanner.label,
        "url": scanner.url,
        "host": scanner.host,
        "location": scanner.location,
        "has_flatbed": scanner.has_flatbed,
    }


@dataclass(frozen=True)
class Combined:
    """The master as it lay on the glass."""

    picture: np.ndarray
    dpi: int
    geometry: Geometry
    automatic: Automatic  # how it would be without changes by the user
    used: list[str]  # files that are in it


class _Changed(Exception):
    """The scans of a photo have changed while its master was made."""


class _Disturbed(Exception):
    """Somebody or something else needs the app, what nobody waits for is given up."""


@dataclass
class New:
    """What was made of the scans of a photo until now."""

    files: dict[Path, Path] = field(default_factory=dict)  # by their places
    reads: dict[Path, tuple[int, int]] = field(default_factory=dict)  # the scans as they were
    proven: set[Path] = field(default_factory=set)  # scans of which the new files have everything
    plain: Path | None = None  # the file with the small version of the master

    def forget(self) -> None:
        for temporary in self.files.values():
            forget_staging(temporary)
        self.files.clear()
        self.reads.clear()
        self.proven.clear()


@dataclass
class Detection:
    """Photos whose edges are looked for again, to tell about all of them at once."""

    waiting: set[str]
    before: dict[str, tuple[dict, list[str]]] = field(default_factory=dict)  # see _crop_of


def _crop_of(sidecar: Sidecar) -> tuple[dict, list[str]]:
    """What the master says about its crop, and the scans that are marked as cut off."""
    master = sidecar.get("master", {})
    marked = [entry["file"] for entry in sidecar.get("scans", []) if entry.get("cut_off")]
    return {key: master[key] for key in ("angle", "crop_mm", "check_crop") if key in master}, marked


def _is_same_crop(one: Automatic, other: Automatic) -> bool:
    """A small difference is not worth another master."""
    if "crop_mm" not in one or abs(one["angle"] - other["angle"]) > SAME_ANGLE:
        return False
    pairs = zip(one["crop_mm"], other["crop_mm"], strict=True)
    return all(abs(a - b) <= SAME_CROP_MM for a, b in pairs)


def _alone[**P, R](change: Callable[P, R]) -> Callable[P, R]:
    """For methods that read a sidecar and write it again. Nothing may change it in between."""

    @functools.wraps(change)
    def run(self: "Service", *args: P.args, **kwargs: P.kwargs) -> R:
        with self._lock:
            return change(self, *args, **kwargs)

    return run


def _suggested(sidecar: Sidecar) -> list[str]:
    """Dates from the notes that the photo does not have and that nobody has refused."""
    read = [day for entry in sidecar.get("note_scans", []) for day in entry.get("dates", [])]
    read = [day for day in read if dates.parse(day) == day]  # the file may be from anybody
    taken, dismissed = sidecar.get("taken", ""), sidecar.get("dismissed", [])
    return [
        day for day in dict.fromkeys(read) if day not in dismissed and not taken.startswith(day)
    ]


def _to_check(sidecar: Sidecar) -> list[str]:
    """What somebody should have a look at."""
    scans = sidecar.get("scans", [])
    reasons = {
        "cut_off": any(entry.get("cut_off") and entry.get("used", True) for entry in scans),
        "crop": sidecar.get("master", {}).get("check_crop", False),
        "more": any(entry.get("more") for entry in scans),
        "turn": sidecar.get("master", {}).get("check_turn", False),
        "scan": any(entry.get("used") is False for entry in scans),
        "date": bool(_suggested(sidecar)),
    }
    return [reason for reason, is_open in reasons.items() if is_open]


def _rounded(geometry: Geometry) -> Automatic:
    """How a crop is kept in the sidecar."""
    crop = [round(value, 2) for value in geometry.crop]
    return {"angle": round(geometry.angle, 3), "crop_mm": crop}


def _geometry(crop: Automatic) -> Geometry:
    return Geometry(crop["angle"], tuple(crop["crop_mm"]))


def _has_crop_of(master: MasterEntry, entry: ScanEntry, size: int) -> bool:
    """Whether the crop of a master was made for this scan, which is the first one now, and for the
    same border. ``size`` is that of its file. Edges are only looked for again if it was not."""
    if "crop_mm" not in master or "angle" not in master or "first" in master:
        return False
    cropped, has_capture = master.get("cropped", {}), "capture" in entry or "scanned" in entry
    if cropped.get("cut_border", master.get("cut_border", True)) != master.get("cut_border", True):
        return False
    if has_capture and cropped.get("capture", _capture(entry)) != _capture(entry):
        return False
    # Without all of this, as versions before have left it, nothing tells that it is another one.
    used, written = master.get("combined_from"), entry.get("written")
    return (not used or used[0] == entry["file"]) and (not written or written[0] == size)


def _plain_key(
    photo: Photo, sidecar: Sidecar, info: tuple[int, int], size: Callable[[Path], int]
) -> str:
    """Tells everything that the small version of a photo depends on, for ``Plains``. ``info`` are
    bytes and time of its master, and ``size`` returns the bytes of a scan."""
    master = sidecar.get("master", {})
    numbers = (master.get("angle", 0), *master.get("crop_mm", []))
    place = [master.get("turn", 0), *(round(float(number), 2) + 0.0 for number in numbers)]
    options = [master.get(option) for option in MASTER_OPTIONS]
    return _digest([*info, place, options, _marks(photo.scans, sidecar, size)])


def _size(path: Path) -> int:
    return size_and_time(path)[0]


def _accept_edges(sidecar: Sidecar) -> None:
    for entry in sidecar.get("scans", []):
        entry.pop("cut_off", None)


def _texts(sidecar: Sidecar) -> tuple:
    """What other programs read."""
    return sidecar.get("note", ""), sidecar.get("taken", ""), sidecar.get("tags", [])


def _described(sidecar: Sidecar) -> dict:
    """What can be entered for several photos at once."""
    return {
        "note": sidecar.get("note", ""),
        "taken": sidecar.get("taken", ""),
        "stamped": sidecar.get("stamped", ""),
        "tags": sidecar.get("tags", []),
    }


def _merging(sidecar: Sidecar) -> dict:
    """What combining photos changes, apart from their scans and notes."""
    marks = {
        "dismissed": sidecar.get("dismissed", []),
        "keep_scans": sidecar.get("keep_scans", False),
        "done": sidecar.get("done", False),
    }
    return _described(sidecar) | marks


def _dating(sidecar: Sidecar) -> dict[str, str]:
    return {key: sidecar[key] for key in ("taken", "stamped") if sidecar.get(key)}


def _set_taken(sidecar: Sidecar, taken: str) -> None:
    """A date that somebody has chosen, or none."""
    if taken != sidecar.get("taken", ""):
        sidecar.pop("stamped", None)
    sidecar["taken"] = taken


def _enter(sidecar: Sidecar, texts: dict, before: dict) -> None:
    """Texts for a photo that somebody did not see yet, so nothing of it is replaced.

    ``before`` is what they had entered until then, the new texts take its place.
    """
    taken, was = texts.get("taken"), before.get("note", "")
    is_cleared = taken == "" and before.get("taken") == sidecar.get("taken")
    if taken or is_cleared:
        _set_taken(sidecar, taken)
    note, known = texts.get("note"), sidecar.get("note", "")
    if note is not None and not (note and f"\n{known}".endswith(f"\n{note}")):
        if was and f"\n{known}".endswith(f"\n{was}"):
            known = known.removesuffix(was).removesuffix("\n")
        sidecar["note"] = "\n".join(filter(None, [known, note]))
    if "tags" in texts:
        gone = {*before.get("tags", [])} - {*texts["tags"]}
        kept = [tag for tag in sidecar.get("tags", []) if tag not in gone]
        sidecar["tags"] = clean_tags([*kept, *texts["tags"]])


@dataclass
class Ended:
    """A part of a scan that is not shown by itself any more, and what its photo has got from it."""

    scan: str  # the capture that tells which photo this is
    texts: dict = field(default_factory=dict)  # as they were entered last
    note: str = ""
    taken: str = ""
    tags: list[str] = field(default_factory=list)

    def take_out(self, sidecar: Sidecar) -> None:
        before, found, after = f"\n{sidecar.get('note', '')}\n".rpartition(f"\n{self.note}\n")
        if self.note and found:
            sidecar["note"] = _joined(before.removeprefix("\n"), after.removesuffix("\n"))
        if self.taken == sidecar.get("taken"):
            _set_taken(sidecar, "")
        sidecar["tags"] = [tag for tag in sidecar.get("tags", []) if tag not in self.tags]

    def put_in(self, sidecar: Sidecar) -> None:
        """Nothing is replaced. A photo has only one date, so another one goes to the note."""
        day, known = self.texts.get("taken", ""), sidecar.get("note", "")
        self.taken = "" if sidecar.get("taken") else day
        if self.taken:
            _set_taken(sidecar, day)
        self.note = _joined(
            day if day != sidecar.get("taken", "") else "", self.texts.get("note", "")
        )
        if f"\n{self.note}\n" in f"\n{known}\n":  # somebody has entered the same
            self.note = ""
        sidecar["note"] = _joined(known, self.note)
        tags = sidecar.get("tags", [])
        self.tags = [tag for tag in self.texts.get("tags", []) if tag not in tags]
        sidecar["tags"] = clean_tags([*tags, *self.tags])


def _joined(*lines: str) -> str:
    return "\n".join(filter(None, lines))


def _enter_texts(sidecar: Sidecar, scan: Unsaved) -> None:
    """Those that wait together with a scan. The sidecar tells which of them it has already, because
    they may have been changed there since."""
    capture, waiting = _capture(scan.entry), sidecar.get("waiting", [])
    known = next((one for one in waiting if one.get("capture") == capture), {"capture": capture})
    new = {key: value for key, value in scan.texts.items() if value != known.get(key)}
    _enter(sidecar, new, known)
    sidecar["waiting"] = [one for one in waiting if one is not known] + [known | new]


def _is_known(master: MasterEntry | None, details: dict, name: str) -> bool:
    """Whether a master is still as it was after a deletion. ``name`` is that of today."""
    old = details["photo"]
    known = details.get("master_now"), details.get("masters_after", {}).get(old)
    return master in [_named(one, old, title_of(name)) for one in known if one is not None]


def _named(master: MasterEntry, old: str, new: str) -> MasterEntry:
    """With the names of the files that a photo has with a new title."""
    if "combined_from" not in master or old == new:
        return master
    files = [new + file.removeprefix(old) for file in master["combined_from"]]
    return {**master, "combined_from": files}


def _identify(sidecar: Sidecar) -> str:
    """What tells later that this is still the photo to which something in the trash belongs."""
    return sidecar.setdefault("id", uuid4().hex)


def _version(photo: Photo, sidecar: Sidecar, size: Callable[[Path], int]) -> str:
    """Tells whether this is still the photo that somebody has seen, with the same scans and notes.

    A new master of the same scans and other texts do not matter. ``size`` returns that of a file.
    """
    pictures = [_marks(paths, sidecar, size) for paths in (photo.scans, photo.notes)]
    if photo.master and not photo.scans:
        pictures.append([sidecar.get("master_digest"), size(photo.master)])
    return _digest(pictures)


def _marks(paths: dict[int, Path], sidecar: Sidecar, size: Callable[[Path], int]) -> list:
    """What tells scans or notes from all others, also with other names."""
    entries = {
        entry["file"]: entry for key in ("scans", "note_scans") for entry in sidecar.get(key, [])
    }

    def mark(path: Path) -> str | int:
        entry = entries.get(path.name, {})
        return _capture(entry) if "capture" in entry or "scanned" in entry else size(path)

    return [*map(mark, paths.values())]


def _digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()[:16]


def _scans_id(photo: Photo, sidecar: Sidecar, size: Callable[[Path], int]) -> str:
    """Tells a photo from another one that has got its name since. It stays the same with a new
    name, other texts and more notes. Empty without scans."""
    return _digest(_marks(photo.scans, sidecar, size)) if photo.scans else ""


def _has_version(path: Path, version: str) -> bool:
    """Whether a file is still the one that was shown with this version. A new file always has
    another time, but it may be only a second later. See also ``_shown_version``."""
    return 0 <= int(version) - size_and_time(path)[1] < 4


def _shown_version(changed: int, entry: ScanEntry) -> str:
    """Another one for every picture that is shown of a file. That of a camera stays the same when
    its photo is turned."""
    return str(changed + entry.get("turn", 0) // 90 if "view" in entry else changed)


def _places(entries: Iterable[ScanEntry]) -> list[tuple]:
    """Tells the scans of a photo from those of all others."""
    return [tuple(str(entry.get(key)) for key in PLACE) for entry in entries]


def _lacks_raws(photo: Photo, sidecar: Sidecar) -> bool:
    """Whether scans are gone that the master was made from. It must not be made again then.

    A single scan that was deleted in the app is not listed any more, the master follows then.
    """
    there = {path.name for path in photo.scans.values()}
    listed = {entry["file"] for entry in sidecar.get("scans", [])}
    made_from = sidecar.get("master", {}).get("combined_from", [])
    return bool(photo.master) and bool(listed.intersection(made_from) - there)


def _is_part(entry: ScanEntry, part: dict) -> bool:
    """Whether a scan is the one that came from a scan with several photos."""
    return all(entry.get(key) == part.get(key) for key in PLACE)


def _is_own(master: Path, sidecar: Sidecar) -> bool:
    """Whether this is exactly the master that the app has written. ``sidecar`` belongs to it."""
    file = sidecar.get("master_file", [])
    return len(file) == 2 and is_unchanged(master, *file)


def _file_now(file: str, name: str, new_name: str) -> str:
    """How a file of a photo is called after the photo got another name."""
    return title_of(new_name) + file.removeprefix(title_of(name))


def _info_or_none(path: Path) -> tuple[int, int] | None:
    return size_and_time(path) if is_there(path) else None


def _can_be_made_again(photo: Photo, sidecar: Sidecar) -> bool:
    """Whether the app has made this master from scans that are all there and have not changed.

    Then it is erased when a new one takes its place, because it can be made again at any time and
    it is large. Except for scans that were only turned, all other files are kept in the trash.
    """
    there = {path.name: path for path in photo.scans.values()}
    entries = {entry["file"]: entry for entry in sidecar.get("scans", [])}
    used = sidecar.get("master", {}).get("combined_from", [])

    def is_unchanged_scan(name: str) -> bool:
        file = entries.get(name, {}).get("written", [])
        return name in there and len(file) == 2 and is_unchanged(there[name], *file)

    return bool(used) and _is_own(photo.master, sidecar) and all(map(is_unchanged_scan, used))


def _capture(entry: ScanEntry) -> str:
    """No two scans have the same. Those of earlier versions are told apart by time and place, and
    files from others by their names."""
    if "capture" in entry or "scanned" not in entry:
        return entry.get("capture") or entry["file"]
    return "|".join(str(entry.get(key)) for key in PLACE)


def _captures(sidecar: Sidecar) -> list[str]:
    return [_capture(entry) for entry in sidecar.get("scans", [])]


def _version_name(file: str, time: datetime, taken: set[str]) -> str:
    """For an earlier version, with the time when another one took its place."""
    image = file[:-4] if file.lower().endswith(".xmp") else file
    suffix = Path(image).suffix + file[len(image) :]
    stem = file.removesuffix(suffix)
    for number in count(1):
        end = f" {time:%H.%M.%S}" + (f" ({number})" if number > 1 else "") + suffix
        while len((stem + end).encode()) > LONGEST:
            stem = stem[:-1]
        if (name := stem + end).casefold() not in taken:
            taken.add(name.casefold())
            return name
    raise AssertionError


def _number(file: str) -> int:
    """Of a scan or note."""
    return int(Path(file).stem.rpartition("-")[2])


def _same(one: Sidecar, other: Sidecar) -> bool:
    """Whether the master of both has to look the same."""

    def scans(sidecar: Sidecar) -> dict:
        return {entry["file"]: entry for entry in sidecar.get("scans", [])}

    return one.get("master") == other.get("master") and scans(one) == scans(other)


@dataclass
class Part:
    """One of several photos in a scan. First it is only shown, then it gets its file."""

    entry: ScanEntry
    place: Area | None = None  # in the scan, None for a picture from a camera
    edge: tuple[tuple[float, float], np.ndarray] | None = None  # see _hide_beyond
    version: int = 0  # under which it is shown, with its size then
    size_mm: list[float] = field(default_factory=list)
    shown: Pictures = field(default_factory=dict)
    waiting: Unsaved | None = None  # None if the photo of the scan keeps it
    file: Path | None = None  # next to its place
    small: Scan | None = None
    pictures: Pictures = field(default_factory=dict)
    photo: str | None = None  # None for a new one
    compared: list[tuple] = field(default_factory=list)  # what this showed then, see _pictures


@dataclass
class Separation:
    """A scan with several photos that is being cut apart."""

    path: Path
    line: list[float] | None  # that somebody has drawn between them
    need: int  # bytes of memory
    read: tuple[int, int]  # tells which file it was then
    parts: list[Part] = field(default_factory=list)  # as soon as they are shown

    @property
    def own(self) -> Part | None:
        """The one that stays in the photo."""
        return next((part for part in self.parts if not part.waiting), None)


def _pictures(photo: Photo) -> list[tuple]:
    """Tells whether a photo still shows the same. Its master may be made again meanwhile."""
    paths = [*photo.scans.values()] or [photo.master]
    return [(path.name, *size_and_time(path)) for path in paths if path and is_there(path)]


@dataclass
class Merged:
    """What is needed to take photos apart again that were combined."""

    photo: str  # the one that got the others
    id: str
    before: dict  # its texts and marks
    after: dict  # its texts since then
    was_kept: bool  # its raw scans, since then
    key: str | None  # of the masters and sidecars of the others in the trash
    rest: dict[str, tuple[str | None, str | None]]  # their names, by the photos
    # Of every scan and note by the photos: its group, its old and new name, and its capture
    moved: dict[str, list[tuple[str, str, str, str]]]
    finished: set[str]  # photos whose master was right


@dataclass
class MovedNote:
    """What is needed to give a note back to the photo from which it came."""

    photos: tuple[str, str]  # this one, and the one that has got the note
    ids: tuple[str, str]
    numbers: tuple[int, int]  # of the note, before and after
    capture: str
    texts: dict  # what was read on it, as it was then
    dates: list[tuple[dict, dict]]  # of both photos, before and after


@dataclass
class View:
    """The photos of a folder, to show them or to choose one."""

    folder: str
    photos: dict[str, Photo]
    album: Album


def _compared_pixels(shape: tuple[int, ...], dpi: tuple[float, float]) -> float:
    """Of a scan while it is compared with others."""
    across, down = (min(1, processing.ALIGN_DPI / own_dpi) for own_dpi in dpi)
    return shape[0] * shape[1] * across * down


class Service:
    def __init__(self, emit: Callable[[dict], None]) -> None:
        self.emit = emit
        self.settings = settings.load(settings.CONFIG_DIR / "settings.yaml", Settings)
        self.library = Library(self.settings.path, self.settings.suffix)
        self._folders = settings.load(settings.CONFIG_DIR / "folders.yaml", Folders)
        usual = self.library.usual
        usual.known, usual.remember = self._folders.usual, self._remember_usual
        usual.former = self._folders.former
        usual.had_photos = any((settings.CONFIG_DIR / "previews").glob("*.jpg"))
        self.wrong = self._look_at_library()  # why the folder with the photos is not the usual one
        self.destination = self._folders.current  # new scans go there
        with contextlib.suppress(OSError):  # it is looked at again when the drive is there
            self.destination = self.library.nearest(self._folders.current)
        self.viewed: set[str] = set()  # folders that are open in a browser
        self.live = LiveView()
        self.previews = Previews(
            settings.CONFIG_DIR / "previews",
            self._on_preview,
            lambda path: self.picture(path, is_turned=False),
        )
        self.imports = Imports(self, settings.CONFIG_DIR)
        self.setup: Setup | None = None
        self.scanner = Scanner(self._on_button, self._on_scanner, self._on_change)
        self.scanner.wanted = self.settings.scanner
        self.network = settings.load(settings.CONFIG_DIR / "network.yaml", Network)
        self.scanner.set_network(self.network.scanners)
        self._seen: dict[str, NetworkScanner] = {}  # in the network just now, by their addresses
        self.profile: Profile | None = None  # of the scanner in use, or of the last one
        self._status: dict = {"phase": "idle"}
        self._troubles: list[dict] = []  # keys and parameters of texts
        self._running = settings.CONFIG_DIR / "scanning"  # is there as long as a scan runs
        if self._running.exists():
            self._troubles.append({"key": "interrupted", "params": {}})
        self._noted: dict[str, str] = {}  # photos that were chosen for the next note, by folders
        self._opened: Opened | None = None
        self._outlines: list[dict] = []  # of the photos that the search has found, in mm
        self._done = 0.0  # share of the lines that have arrived, from the search to the last scan
        self._stopping = False
        self._queued: Request | None = None
        self._current: Request | None = None  # is being scanned right now
        self._question: Question | None = None
        self._candidates: list[str] = []  # photos that an automatic scan may belong to
        self._lock = threading.RLock()
        self._telling = threading.RLock()  # nothing else is waited for while it is held
        # Whoever holds the other one may wait for the drive, but a scan has to be stopped at once.
        # So this one is for its state, and nobody waits for anything else while it is held.
        self._scan_lock = threading.RLock()
        # These do not wait for each other. A photo has never more than one job of a kind, and all
        # change its sidecar only for a moment, while they hold the lock.
        self._recognising, self._saving, self._notes = map(queue, ("recognise", "save", "notes"))
        self._tidying = queue("tidy")
        self._comparing, self._separating = queue("compare"), queue("separate")
        self._masters = Heavy(self._make, lambda: self._message("low_memory"), self._make_room)
        self._too_large: set[str] = set()  # photos that need more memory than there is
        self._unsaved: dict[Path, Unsaved] = {}
        self._unassigned: dict[int, Unsaved] = {}  # it is not clear yet which photo they are
        self._assigned: dict[int, str] = {}  # the photos of the last scans
        self._last_run: dict[str, list[str]] = {}  # captures of the last scan, by folders
        self._shelf = Shelf(
            settings.CONFIG_DIR / "unsaved",
            self.imports.is_uploaded,
            lambda path, entry: camera.shown(images.read(path), entry),
        )
        self._version = self._shelf.last_version()
        self._references: dict[str, Scan] = Kept(REFERENCES_KEPT, lambda scan: scan.image.nbytes)
        self._moving: set[str] = set()  # photos whose files are being changed by a job
        self._separations: dict[str, Separation] = {}  # by the photos of the scans
        self._ended: dict[str, Ended] = {}  # by their captures
        # Deleting does not wait for the masters. Every change of the scans counts, and a master is
        # only saved if nothing has changed since it was begun.
        self._changes: Counter[str] = Counter()
        self._made: Counter[str] = Counter()  # number of the change that the master is right for
        self._waiting: set[str] = set()  # photos whose master will be made
        # Photos whose master is not right any more. This is written down before they change, and
        # they stay in there if making the master fails.
        self._unfinished: set[str] = set()
        self.is_open = False  # nothing is changed before everything is known, see open_library
        self._halted: set[str] = set()  # it has failed, but may succeed the next time
        self._told: set[str] = set()  # those of them whose reason was told
        # What the sidecar said when the master was right, None if it was wrong already
        self._before: dict[str, Sidecar | None] = {}
        self._deletions: dict[str, list[str]] = {}  # since the master was made
        self._emptied: dict[str, Path] = {}  # masters of photos without scans, in the trash
        self._alignments: dict[tuple, Alignment | None] = Kept(
            ALIGNMENTS_KEPT, lambda alignment: alignment.shift.nbytes if alignment else 0
        )
        self._backs = Reader(self._on_back, self._masters.room)
        # Notes and their captures, by the marks that the reader gets
        self._being_read: dict[object, tuple[Path, str]] = {}
        self._entered: dict[str, tuple[str, str]] = {}  # photos and dates from stamps, by undo keys
        self._described: dict[str, dict[str, tuple[dict, dict]]] = {}  # texts before and after
        self._detections: dict[str, Detection] = {}  # by the photos that wait for it
        # Crops before and after a detection, by undo keys
        self._cropped: dict[str, dict[str, tuple[tuple, dict]]] = {}
        self._detected: dict[str, Automatic] = {}  # shown in the editor, by photos
        self._left: dict[str, tuple[str, str]] = {}  # photos and those that came from their scans
        self._copies = Copies(settings.CONFIG_DIR / "raws")
        self.library.trash.on_erased = self._copies.erased
        self._plains = Plains(settings.CONFIG_DIR / "freshen")
        self._drafts = Drafts()
        self._plain_lock = threading.Lock()
        self._plain_due = 0.0  # when it is looked again for photos without a small version
        self._without_plain: list[str] = []  # that were found then
        self._never_plain: set[str] = set()  # keys of those for which this is not possible
        self._visitors, self._visited = 0, -math.inf  # requests that run, and the end of the last
        self._has_ended = threading.Event()
        self.failing: dict[str, OSError] = {}  # folders that cannot be read right now
        self._showing, self._is_showing = queue("photos"), threading.Lock()
        self._is_asked = False  # to show the photos
        self.asked = 0  # how often, so a browser knows what is shown to it already
        self._tidied: set[str] = set()  # photos whose raw scans are being deleted
        self._erasing: set[str] = set()  # deletions that are being deleted forever
        self._merged: dict[str, Merged] = {}  # by undo keys
        self._moved_notes: dict[str, MovedNote] = {}  # by undo keys
        # The folder to which photos were moved, and their ids and old names, by undo keys
        self._moves: dict[str, tuple[str, dict[str, str]]] = {}
        # Old and new names of folders and of deletions that went along with their photos
        self._new_keys: list[tuple[str, str]] = []

    def start(self) -> None:
        if self.wrong:
            log.warning("the folder with the photos is not the usual one: %s", self.wrong)
            if self._shelf.versions():
                self._warn("not_saved")  # they are on this computer until the folder is there
        self.previews.start()
        self._backs.start()
        self._masters.start()
        self.open_library()
        start_lasting("trash", self._keep_clean)
        start_lasting("retry", self._keep_trying)
        start_lasting("plain", self._keep_plains)
        self.scanner.start()

    def open_library(self) -> bool:
        """Finish what the last run or a missing drive has left, one step after the other.

        Nothing else is done with the photos before that, because it could be taken back later. If
        the folder cannot be reached, it is tried again. Returns whether it is open.
        """
        with self._lock:
            if self.is_open or self.wrong:
                return self.is_open
            try:
                if not self.library.usual.known:
                    self.library.usual.use()
                self.library.changes.settle()
                self._unfinished |= self.library.unfinished()
                self.is_open = True
                self.destination = self.library.nearest(self._folders.current)
                self._finish_renaming()
                self._resume()
                self.imports.resume()
            except OSError as error:
                log.warning("cannot open the folder with the photos: %s", error)
                self.is_open = False
                return False
        with contextlib.suppress(RuntimeError):  # the app is about to end
            self._recognising.submit(self._resume_masters)
        self._emit_all()
        return True

    def _check_open(self) -> None:
        self.library.usual.check()
        if self.wrong:  # not any more
            self.look_at_library()
        if not self.open_library():
            raise OSError("the folder with the photos cannot be opened")

    def _remember_usual(self, known: str) -> None:
        self._folders.usual, self._folders.former = known, self.library.usual.former
        self._save_folders()

    def _look_at_library(self) -> str:
        try:
            return self.library.usual.look()
        except OSError as error:  # the connection to the drive is lost
            log.info("cannot look at the folder with the photos: %s", error)
            return "away"

    def look_at_library(self) -> None:
        """Notice if a drive is gone, or there again."""
        with self._lock:
            before, self.wrong = self.wrong, self._look_at_library()
            if self.wrong == before:
                return
            log.warning("the folder with the photos is %s", self.wrong or "the usual one again")
            self.is_open = self.library.changes.is_settled = False
            self.library.changed()
        if not self.wrong:
            threading.Thread(target=self._go_on, daemon=True, name="back").start()
        self._emit_all()

    def _go_on(self) -> None:
        self._plain_due = 0
        with contextlib.suppress(OSError):  # it is tried again
            self.try_again()

    def use_library(self) -> None:
        """Somebody has said that this is the usual folder from now on."""
        with self._lock:
            self.library.usual.use()
            # Without this the app would not notice the next time that a drive is missing.
            settings.save(settings.CONFIG_DIR / "folders.yaml", self._folders)
        self.look_at_library()

    @property
    def _waiting_scans(self) -> int:
        """Those that could not be saved yet, also from before the app was started."""
        known = {scan.version for scan in [*self._unassigned.values(), *self._unsaved.values()]}
        late = {scan.version for scan in self._late()} | {*self.imports.state()["waiting"]}
        return len(late if self.is_open else late | (self._shelf.versions() - known))

    def close(self) -> None:
        """What has no file yet is saved at the next start, and the masters are made then."""
        self._has_ended.set()
        self._backs.close()
        scanner = threading.Thread(target=self.scanner.close)
        scanner.start()
        queues = self._comparing, self._recognising, self._saving, self._notes, self._tidying
        for jobs in (*queues, self._separating):
            jobs.shutdown(wait=False, cancel_futures=True)
        self.imports.close()
        self._masters.close()
        self._showing.shutdown(wait=False, cancel_futures=True)
        for scan in [*self._unassigned.values(), *self._unsaved.values()]:
            if not scan.is_kept and not self._keep(scan):
                log.error("a scan is lost, there was no place for it")
        scanner.join()

    @property
    def is_working(self) -> bool:
        with self._lock:  # one job may ask for the next one
            scans = [*self._unsaved.values(), *self._unassigned.values()]
            is_saving = any(not scan.is_late for scan in scans)
            return bool(is_saving or self._waiting or self._moving or self.imports.is_busy)

    def _late(self) -> list[Unsaved]:
        """Scans that could not be saved yet, the oldest first."""
        scans = [*self._unsaved.values(), *self._new_scans()]
        return sorted((scan for scan in scans if scan.is_late), key=lambda scan: scan.version)

    def _new_scans(self) -> list[Unsaved]:
        """Those that belong to no photo yet, without the parts of a scan that is cut apart."""
        return [scan for scan in self._unassigned.values() if not scan.part_of]

    def _late_parts(self) -> list[Unsaved]:
        return [scan for scan in self._unassigned.values() if scan.part_of and scan.is_late]

    # --- Folders -----------------------------------------------------------------------

    @_alone
    def scan_to(self, folder: str) -> None:
        """New scans go to this folder from now on. Those that run or wait keep theirs."""
        if not self.library.is_folder(folder):
            raise RequestError("folder_gone", folder=folder)
        if folder != self.destination:
            self._choose_destination(folder)

    def _choose_destination(self, folder: str) -> None:
        self.destination = folder
        self._end_question()
        if not self.wrong:  # the usual one still has the folder that was chosen there
            self._folders.current = folder
            self._save_folders()
        self._emit_scanner()

    def _save_folders(self) -> None:
        try:
            settings.save(settings.CONFIG_DIR / "folders.yaml", self._folders)
        except OSError as error:  # it is still known until the app ends
            log.warning("cannot save the folders: %s", error)

    @contextlib.contextmanager
    def _change(
        self, key: str | None = None, *, masters: Iterable[str] = (), **params: object
    ) -> Iterator[Change]:
        """Change several files together, see changes.py.

        ``key`` is the message if this fails. The ``masters`` have to be made again after it.
        """
        masters, finished = set(masters), set()
        try:
            self._check_open()
            finished = masters - self._unfinished
            self._note_unfinished(*finished)
            with self.library.changes.begin() as change:
                yield change
        except Exception as error:
            if isinstance(error, Unsettled):  # nobody knows yet if the masters are still right
                self._halted |= masters
            else:
                for name in finished & self._unfinished:
                    self._is_made(name)
            if not isinstance(error, OSError):
                raise
            log.warning("cannot change the files: %s", error)
            if isinstance(error, Outdated):
                name = Path(error.filename).name
                raise RequestError("changed_meanwhile", name=name) from error
            if not key:
                raise
            if isinstance(error, Unsettled):
                raise RequestError("unsettled") from error
            is_full = self.library.is_full()
            raise RequestError("drive_full" if is_full else key, **params) from error
        for old, new in change.moves:
            for mark, (path, capture) in self._being_read.items():
                if path == old:
                    self._being_read[mark] = new, capture
            if ".trash" in self._parts(new):
                self._remember_trash(self.library.trash.folder_of(new))
            if not any(part.startswith(".") for part in self._parts(old, new)):
                with contextlib.suppress(OSError):
                    self.previews.moved(old, new)

    def _parts(self, *paths: Path) -> Iterator[str]:
        for path in paths:
            yield from path.relative_to(self.library.folder).parts

    @_alone
    def new_folder(self, folder: str, title: str) -> str:
        if not self.library.is_folder(folder):
            raise RequestError("folder_gone", folder=folder)
        try:
            name = self.library.make_folder(folder, title)
        except ValueError as error:
            raise RequestError("invalid_name") from error
        except FileExistsError as error:
            raise RequestError("folder_exists", folder=title.strip()) from error
        except OSError as error:
            log.warning("cannot make a folder: %s", error)
            raise RequestError("folder_not_made", folder=title.strip()) from error
        self.emit_photos()
        return name

    @_alone
    def rename_folder(self, folder: str, title: str) -> str:
        """Returns the new name. Everything that knows the old one follows."""
        self._check_quiet(folder)
        try:
            name = self.library.new_folder_name(folder, title)
        except ValueError as error:
            raise RequestError("invalid_name") from error
        except FileExistsError as error:
            raise RequestError("folder_exists", folder=title.strip()) from error
        if name == folder:
            return name
        self._folders.renaming = [folder, name]
        settings.save(settings.CONFIG_DIR / "folders.yaml", self._folders)
        try:
            rename(self.library.folder / folder, self.library.folder / name)
        except OSError as error:
            log.warning("cannot rename a folder: %s", error)
            try:
                if self.library.is_folder(folder):
                    self._folders.renaming = []
                    self._save_folders()
                    raise RequestError("not_changed") from error
                is_lost = not self.library.is_folder(name)
            except OSError:
                is_lost = True
            if is_lost:
                self.is_open = False  # it is looked at again as soon as the drive is there
                raise RequestError("unsettled") from error
        finally:
            self.library.changed()
        try:
            self._finish_renaming()
        except OSError as error:  # the folder has its new name, the rest follows later
            log.warning("cannot tell the new name of a folder to all: %s", error)
            self.is_open = False
        self._start(self._tidying, self._follow_previews, folder, name)
        return name

    @_alone
    def delete_folder(self, folder: str) -> None:
        self._check_quiet(folder)
        parent = folder_of(folder)
        self.library.trash.clear_place(folder)
        try:
            (self.library.folder / folder).rmdir()  # this never takes anything along
            self.library.changed()
        except OSError as error:
            raise RequestError("folder_not_empty", folder=folder) from error
        if renamed(self.destination, folder, parent) != self.destination:
            self._choose_destination(parent)
        self.viewed = {renamed(other, folder, parent) for other in self.viewed}
        self.emit({"type": "folder", "old": folder, "new": parent})
        self._message("folder_deleted", folder=folder)
        self.emit_photos()

    def _check_quiet(self, folder: str) -> None:
        """Nothing may be on the way to a folder that changes."""
        if self.wrong:
            raise RequestError(f"folder_{self.wrong}")
        self._check_open()
        self.library.changes.settle()  # its list has the old names
        if not folder or not self.library.is_folder(folder):
            raise RequestError("folder_gone", folder=folder)

        def is_inside(*names: str | None) -> bool:
            return any(name and renamed(name, folder, "") != name for name in names)

        is_scanning = self._status["phase"] not in ("idle", "returning") or self._queued
        if is_scanning and is_inside(self._folder_of_scan):
            raise RequestError("scanner_busy")
        scans = [*self._unsaved.values(), *self._unassigned.values()]
        busy = [*self._waiting, *self._moving, *self._tidied, *self._erasing]
        if is_inside(*busy, *self.imports.places, *(scan.place for scan in scans)):
            raise RequestError("still_working")

    def _finish_renaming(self) -> None:
        """Tell the new name of a folder to all that know the old one, also after a crash."""
        if not self._folders.renaming:
            return
        old, new = self._folders.renaming
        is_renamed, is_as_before = self.library.is_folder(new), self.library.is_folder(old)
        if not is_renamed and not is_as_before:
            return  # both are away, so nobody knows it yet
        if is_renamed and not is_as_before:

            def follow(name: str) -> str:
                return renamed(name, old, new)

            self._folders.with_trash = [follow(name) for name in self._folders.with_trash]
            self._folders.current = follow(self._folders.current)
            self.destination = self.library.nearest(self._folders.current)
            self._follow_folder(old, new, follow)
            self._unfinished = {follow(name) for name in self._unfinished}
            if self._unfinished:
                self.library.keep_unfinished(self._unfinished)
        self._folders.renaming = []
        self._save_folders()

    def _follow_folder(self, old: str, new: str, follow: Callable[[str], str]) -> None:
        known_by_name = self._changes, self._made, self._before, self._deletions, self._emptied
        for known in (*known_by_name, self._last_run, self._drafts.shown):
            for name in [name for name in known if follow(name) != name]:
                known[follow(name)] = known.pop(name)
        self._emptied = {
            name: self.library.folder / follow(self.library.name(path))
            for name, path in self._emptied.items()
        }
        self._noted = {follow(place): follow(name) for place, name in self._noted.items()}
        if one := self._opened:
            photo = one.photo and follow(one.photo)
            self._opened = replace(one, folder=follow(one.folder), photo=photo)
        self._entered = {key: (follow(name), day) for key, (name, day) in self._entered.items()}
        self._assigned = {version: follow(name) for version, name in self._assigned.items()}
        self._left = {key: tuple(map(follow, names)) for key, names in self._left.items()}
        for moved in self._moved_notes.values():
            moved.photos = tuple(map(follow, moved.photos))
        for key, texts in self._described.items():
            self._described[key] = {follow(name): change for name, change in texts.items()}
        for key, crops in self._cropped.items():
            self._cropped[key] = {follow(name): change for name, change in crops.items()}
        self._halted = {follow(name) for name in self._halted}
        self._too_large = {follow(name) for name in self._too_large}
        self._being_read = {
            mark: (self.library.folder / follow(self.library.name(path)), capture)
            for mark, (path, capture) in self._being_read.items()
        }
        for key, (folder, photos) in self._moves.items():
            names = {photo: follow(name) for photo, name in photos.items()}
            self._moves[key] = follow(folder), names
        self._new_keys.append((old, new))
        self._deletions = {
            name: [self._key_now(key) for key in keys] for name, keys in self._deletions.items()
        }
        self._make_room()  # these are kept by the old names
        self.viewed = {follow(folder) for folder in self.viewed}
        self.emit({"type": "folder", "old": old, "new": new})
        self._emit_scanner()

    def _follow_previews(self, old: str, new: str) -> None:
        """Otherwise all of them would have to be made again."""
        base, was = self.library.folder / new, self.library.folder / old
        for path in self.library.pictures(new):
            with contextlib.suppress(OSError):
                info, place = path.stat(), path.relative_to(base)
                if ".trash" in place.parts:  # it is shown for the place where it was
                    place = Path(*place.parts[: place.parts.index(".trash")], path.name)
                self.previews.followed(was / place, base / place, info.st_size, info.st_mtime_ns)

    def _key_now(self, key: str) -> str:
        """The key of a deletion, whose photo or folder may have moved since."""
        for old, new in self._new_keys:
            if self.library.trash.is_there(key):
                break
            key = renamed(key, old, new)
        return key

    def _keep_clean(self) -> None:
        while True:
            try:
                self._clean_trash()
                self.emit_photos()
            except Exception:  # the next time may be better
                log.exception("cannot clean the trash")
            if self._has_ended.wait(CLEANING_SECONDS):
                return

    def _clean_trash(self) -> None:
        trash = self.library.trash
        if not self.open_library():
            return
        with self._lock:
            self.library.changes.settle()
            self.library.changes.clean()
        folders = {"", self.destination, *self._folders.with_trash}
        for folder in filter(self.library.is_folder, folders):
            trash.sweep(folder)
            for key in trash.keys(folder):
                with self._lock:  # nobody restores it meanwhile
                    if key not in self._erasing and not self._is_needed(key):
                        trash.tidy(key)
        self.library.look_again()
        with self._lock:
            left = [
                folder
                for folder in self._folders.with_trash
                if not self.library.is_folder(folder) or trash.keys(folder)
            ]
            if left != self._folders.with_trash:
                self._folders.with_trash = left
                self._save_folders()

    # --- State for the browser ---------------------------------------------------------

    def scanner_state(self) -> dict:
        profile, target = self._shown_profile, self.scanner.target
        light = profile and profile.light
        return {
            "type": "scanner",
            "destination": self.destination,
            "folder": self._folder_of_scan,
            "wrong": self.wrong,
            "waiting": self._waiting_scans if self.wrong else 0,
            "needs_restart": self.wrong in ("empty", "other")
            and not sees_new_mounts(self.library.folder),
            "expected": sorted(self._expected()),
            "connected": self.scanner.is_ready,
            "driver": self.scanner.has_driver,
            "searching": self.scanner.has_driver and not self.scanner.has_searched,
            "stuck": self.scanner.is_stuck,
            "scanners": [
                {
                    "id": found.id,
                    "label": found.label,
                    "answers": self.scanner.answers(found),
                    "network": found.network and network_state(found.network),
                }
                for found in self.scanner.found
            ],
            "target": target and target.id,
            "current": profile and profile.id,
            "queued": self._queued is not None,
            "stopping": self._stopping,
            "light": light[1] if light else None,
            "setup": self.setup
            and {"measured": self.setup.measured, "streaks": self.setup.streaks},
            "live": self.live.version,
            "reading": self.live.edge is not None,
            "imports": self.imports.state(),
            "cameras": self.imports.cameras.state(),
            "troubles": self._troubles,
            "question": self._question and {"id": self._question.id, "keys": self._question.keys},
            **self._status,
            "done": self._done,
            "outlines": self._outlines,
        }

    @property
    def _folder_of_scan(self) -> str | None:
        """Where the scan goes that runs or waits."""
        request = self._current or self._queued
        return request and request.folder

    @property
    def _shown_profile(self) -> Profile | None:
        """Nothing of the last scanner is shown while the app waits for another one."""
        target = self.scanner.target
        is_shown = self.profile and (not target or target.id == self.profile.id)
        return self.profile if is_shown else None

    def photos_state(self, folder: str | None = None) -> dict:
        """What is in a folder right now, without one in that for new scans."""
        folder = self.destination if folder is None else folder
        self.library.look(folder, fresh=True)
        states: list[dict] = []
        self._show(folder, states.append)
        return states[0]

    def _state_of(self, folder: str, album: Album) -> dict:
        nearest = folder if album.is_there or self.wrong else self.library.nearest(folder)
        with self._lock:
            view = self._view(folder, album)
            scans = [scan for scan in self._unassigned.values() if scan.place == folder]
            cuts = {
                part.version: name for name, cut in self._separations.items() for part in cut.parts
            }
            pending = [
                scan
                for scan in scans
                if self._is_from_here(scan) and (scan.version in cuts or not scan.part_of)
            ]
            return {
                "type": "photos",
                "folder": folder,
                # Another one if this one is gone, but not if only the drive is missing
                "nearest": nearest,
                "folders": album.folders,
                "photos": [self._photo_state(photo, album) for photo in view.photos.values()],
                "pending": [  # belong to no photo yet
                    {
                        "scan": str(scan.version),
                        "capture": _capture(scan.entry),
                        "kind": scan.kind,
                        "after": scan.after and str(scan.after),  # it belongs to the same photo
                        "photo": scan.photo,  # that is known already if the other one has it
                        "texts": scan.texts,
                        "waits": scan.is_told,
                        "separating": scan.version in cuts,
                        "queued": self._masters.is_waiting(cuts.get(scan.version)),
                        **{key: scan.entry.get(key) for key in ("scanned", *LOOK)},
                    }
                    for scan in pending
                ],
                "returned": self._returned_in(view),
                "last": self._last_photos(view),  # those of the last scan
                "noted": self._photo_for_note(view),
                "noted_scan": self._chosen(view)[1],  # if that photo has no name yet
                "trash": album.trash,
                "empty": bool(folder) and album.is_there and album.is_empty,
            }

    def _returned_in(self, view: View) -> dict[str, str]:
        """The photos that got what was entered for parts of scans, by the captures of these."""
        names = self._by_captures(view) if self._ended else {}
        return {part: names[one.scan] for part, one in self._ended.items() if one.scan in names}

    def _by_captures(self, view: View) -> dict[str, str]:
        """The names of the photos, also by scans that were copied into the folder."""
        names = {}
        for photo in view.photos.values():
            captures = _captures(self._data_of(photo, view.album) or {})
            files = [path.name for path in photo.scans.values()]
            names |= dict.fromkeys([*captures, *files], photo.name)
        return names

    def _view(self, folder: str, album: Album | None = None) -> View:
        album = album or self.library.look(folder)
        return View(folder, self.library.photos_of(folder, album), album)

    def emit_photos(self) -> None:
        """Show the folders that are open, soon and in the background. Many calls are one then."""
        self.asked += 1
        if self.viewed and not self._is_asked:
            self._is_asked = True
            with contextlib.suppress(RuntimeError):  # the app is about to end
                self._showing.submit(self._show_asked)

    def _show_asked(self) -> None:
        self._is_asked = False
        try:
            self.show_photos()
        except Exception:
            log.exception("cannot show the photos")

    def show_photos(self, folder: str | None = None) -> None:
        """Show one folder or all that are open. ``failing`` has those that cannot be read.

        Nothing has to wait while the folder is read, it may be slow.
        """
        self.look_at_library()  # otherwise a folder on a missing drive would seem to be deleted
        self._check_question()
        with self._is_showing:  # an older state must not come after a newer one
            if self.wrong == "away":  # windows keep what they show, only a new one gets nothing
                if folder is not None:
                    self.emit(self._state_of(folder, NO_ALBUM))
                return
            if folder is None:
                self.failing = {name: e for name, e in self.failing.items() if name in self.viewed}
            for name in sorted(self.viewed) if folder is None else [folder]:
                try:
                    self._show(name, self.emit)
                    self.failing.pop(name, None)
                except FileNotFoundError:
                    pass  # what was deleted just now is told by the next change
                except OSError as error:
                    if name not in self.failing:
                        log.warning("cannot read the folder %r: %s", name, error)
                        self._message("folder_not_read", folder=name)
                    self.failing[name] = error

    def _show(self, folder: str, emit: Callable[[dict], None]) -> None:
        for tries_left in reversed(range(TRIES)):
            version, asked = self.library.version, self.asked
            album = self.library.look(folder)
            with self._lock:
                # A scan may have got its file meanwhile, it would be missing for a moment.
                if version == self.library.version or not tries_left:
                    emit(self._state_of(folder, album) | {"asked": asked})
                    return

    def settings_state(self) -> dict:
        state = {"type": "settings", **self.settings.model_dump()}
        profile = self._shown_profile
        if not profile:
            return state | {"capabilities": None, "scanner_settings": None, "estimates": None}
        return state | {
            "capabilities": asdict(profile.capabilities),
            "scanner_settings": profile.settings.model_dump(),
            "estimates": {kind: self._estimate(kind) for kind in ("photo", "note")},
        }

    def _estimate(self, kind: str) -> dict:
        options = self._options(kind)
        width, height = (side + 2 * self.settings.margin for side in TYPICAL_PHOTO)
        times, preview = self.profile.times, self._preview_dpi
        dpi, whole = (options.dpi_x, options.dpi_y), self.profile.glass.height
        if self._is_direct(kind, options):
            seconds = times.scan(dpi, whole)
        else:
            seconds = _sum([times.scan((preview, preview), whole), times.scan(dpi, height)])
        samples = (width * options.dpi_x) * (height * options.dpi_y) / MM_PER_INCH**2
        size = samples * (3 if options.color == "color" else 1) * options.depth / 8
        return {
            "seconds": seconds and round(seconds),
            "bytes": round(size * (1 if self.settings.file_format == "tiff" else 0.8)),
        }

    def _photo_state(self, photo: Photo, album: Album) -> dict:
        sidecar = self._data_of(photo, album)
        is_unreadable, sidecar = sidecar is None, sidecar or {}
        details = {entry["file"]: entry for entry in sidecar.get("scans", [])}
        details |= {entry["file"]: entry for entry in sidecar.get("note_scans", [])}
        cut = self._separations.get(photo.name)
        own = cut and cut.own

        def file_state(path: Path, number: int | None = None) -> dict:
            unsaved = self._unsaved.get(path)
            if not unsaved and path.name not in album.files:
                raise FileNotFoundError(path)
            size, changed = (0, 0) if unsaved else album.files[path.name]
            entry = details.get(path.name, {})
            if own and path == cut.path:
                version = str(own.version)
                entry = entry | {"size_mm": own.size_mm, "pending": version, "saving": True}
            return {
                "file": path.name,
                "number": number,
                "version": str(unsaved.version) if unsaved else _shown_version(changed, entry),
                "bytes": unsaved.image.nbytes if unsaved else size,
                "saving": bool(unsaved),
                "imported": "view" in entry,
                **{k: v for k, v in entry.items() if k not in HIDDEN},
            }

        master, files = None, {*photo.scans.values(), *photo.notes.values()}
        being_read = {path for path, _ in list(self._being_read.values())}
        if photo.master:
            master = file_state(photo.master) | sidecar.get("master", {})
            if own:
                master["draft"] = {"key": str(own.version), "size_mm": own.size_mm}
            elif draft := self._draft_of(photo, sidecar, album):
                master["draft"] = draft
        return {
            "name": photo.name,
            "version": _version(photo, sidecar, lambda path: file_state(path)["bytes"]),
            "scans_id": _scans_id(photo, sidecar, lambda path: file_state(path)["bytes"]),
            "note": sidecar.get("note", ""),
            "taken": sidecar.get("taken", ""),
            "stamped": bool(sidecar.get("taken")) and sidecar["taken"] == sidecar.get("stamped"),
            "suggested": _suggested(sidecar),
            "scanned": self._first_scan(photo, album),
            "check": ["unreadable"] if is_unreadable else _to_check(sidecar),
            "tags": sidecar.get("tags", []),
            "freshened": self._is_freshened(photo, sidecar),
            "keep_scans": sidecar.get("keep_scans", False),
            "done": sidecar.get("done", False),
            "raws": self._raws_state(photo, sidecar, album.files),
            "busy": photo.name in self._waiting
            or photo.name in self._moving
            or not self._has_files(photo),
            # Its master waits for others, and it can be edited until it is there.
            "queued": self._masters.is_waiting(photo.name),
            "editable": photo.name not in self._moving and self._has_files(photo),
            "separating": bool(cut and cut.parts),
            "waits": any(self._unsaved[path].is_told for path in self._unsaved.keys() & files),
            "master": master,
            "scans": [file_state(path, number) for number, path in photo.scans.items()],
            "notes": [
                file_state(path, number) | {"reading": path in being_read}
                for number, path in photo.notes.items()
            ],
            "sidecar": photo.sidecar.name if photo.sidecar else None,
            "unreadable": is_unreadable,
        }

    def _draft_of(self, photo: Photo, sidecar: Sidecar, album: Album) -> dict | None:
        """What can be shown until the master of a photo has the look that was chosen: the key of
        the picture, see ``draft``, and its size in mm. None if the master shows it already."""
        master, shown = sidecar.get("master", {}), self._drafts.shown.get(photo.name)
        look = look_of(master)
        if not photo.scans or photo.name not in self._waiting or None in (shown, look):
            return None
        path = photo.scans[min(photo.scans)]
        entries = {entry["file"]: entry for entry in sidecar.get("scans", [])}
        entry, info = entries.get(path.name, {}), album.files.get(path.name)
        is_known = info and "size_mm" in entry and _has_crop_of(master, entry, info[0])
        if look == shown or not is_known:
            return None
        strength = master.get("freshen", {}).get("automatic")
        key = _digest([photo.name, look, strength, _capture(entry), info])
        return {"key": key, "size_mm": size_of(master)}

    @staticmethod
    def _is_freshened(photo: Photo, sidecar: Sidecar) -> bool | None:
        """Whether one can see it in the master. None if it is not, and cannot be freshened up."""
        master = sidecar.get("master", {})
        if visible(master.get("freshen"), master.get("color") == "gray"):
            return True
        is_own = "crop_mm" in master or not photo.master  # it may still be on the way
        return False if photo.scans and is_own and not _lacks_raws(photo, sidecar) else None

    def _read(self, photo: Photo) -> Sidecar:
        """The sidecar with the scans that have no file yet. Only to look at it."""
        return self._with_unsaved(photo, self.library.read_sidecar(photo))

    def _data_of(self, photo: Photo, album: Album) -> Sidecar | None:
        """The same as the album knows it, None if it cannot be read."""
        sidecar = album.sidecars.get(photo.sidecar.name) if photo.sidecar else {}
        return None if sidecar is None else self._with_unsaved(photo, dict(sidecar))

    def _with_unsaved(self, photo: Photo, sidecar: Sidecar) -> Sidecar:
        for group, key in ((photo.scans, "scans"), (photo.notes, "note_scans")):
            new = [(path, self._unsaved[path]) for path in group.values() if path in self._unsaved]
            entries = [{**scan.entry, "file": path.name} for path, scan in new]
            sidecar[key] = [*sidecar.get(key, []), *entries]
        self._enter_waiting(photo, sidecar)
        return sidecar

    def _enter_waiting(self, photo: Photo, sidecar: Sidecar) -> None:
        """The texts that wait for the file of a scan are written together with other ones."""
        for path in photo.scans.values():
            if scan := self._unsaved.get(path):
                _enter_texts(sidecar, scan)

    def _message(self, key: str, undo: str | None = None, **params: object) -> None:
        """Tell the user something. ``undo`` is what ``undo`` needs to take it back."""
        self.emit({"type": "message", "key": key, "params": params, "undo": undo})

    def _tell(self, error: RequestError) -> None:
        """Say why something was not possible."""
        if error.key in LASTING | WAITING:
            self._warn(error.key, **error.params)
        else:
            self._message(error.key, **error.params)

    def _warn(self, key: str, **params: object) -> None:
        """Somebody may be looking for the next photo, so this stays until the next scan."""
        trouble = {"key": key, "params": params}
        if trouble not in self._troubles:
            self._troubles = [*self._troubles, trouble]
            self._emit_scanner()

    def _end_warnings(self) -> None:
        """Nobody has to worry about scans any more once all of them are saved."""
        with self._lock:
            scans = [*self._unsaved.values(), *self._new_scans()]
            over = {"not_safe"} if all(scan.is_kept for scan in scans) else set()
            if self.is_open:  # before that nobody knows what lies on the disk of the computer
                are_from_here = {self._is_from_here(scan) for scan in scans}
                over |= {"scan_elsewhere"} if False not in are_from_here else set()
                over |= HERE - {"import_waits"} if True not in are_from_here else set()
            over |= set() if self.imports.state()["waiting"] else {"import_waits"}
            self._troubles = [one for one in self._troubles if one["key"] not in over]

    def _ask(self, doubts: dict[str, dict], request: Request, seen: Seen) -> None:
        """End the scan here, until somebody says that it shall go on. ``doubts`` are the keys and
        parameters of the messages."""
        for key, params in doubts.items():
            self._warn(key, **params)
        self._question = Question(uuid4().hex, list(doubts), replace(request, seen=seen))
        raise RequestError(key, **params)

    def _end_question(self) -> None:
        with self._lock:
            if question := self._question:
                self._question = None
                self._troubles = [one for one in self._troubles if one["key"] not in question.keys]

    def _check_question(self) -> None:
        """Its folder or its photo may be gone meanwhile, or have another name."""
        with self._lock:
            if not self._question:
                return
            request = self._question.request
            with contextlib.suppress(OSError):  # the drive may be back soon
                is_there = request.folder == self.destination
                is_there = is_there and self.library.is_folder(request.folder)
                if not is_there or (request.photo and not self.library.find(request.photo)):
                    self._end_question()
                    self._emit_scanner()

    def _emit_scanner(self) -> None:
        with self._telling:  # an older state must not come after a newer one
            self.emit(self.scanner_state())

    def _set_status(self, phase: str, **details: object) -> None:
        self._status = {"phase": phase, **details}
        self._emit_scanner()

    # --- Scanning ----------------------------------------------------------------------

    def _on_scanner(self, found: Found, capabilities: Capabilities) -> None:
        if self.profile and self.profile.id != found.id:
            self.setup = None
        self.profile = Profile(found, capabilities)
        self.emit(self.settings_state())

    def _is_seen_here(self, request: Request) -> bool:
        """Whether the scanner in use is the one that has searched the glass for this scan."""
        return self.scanner.is_ready and self.profile.id == request.seen.scanner

    def _on_change(self) -> None:
        with self._lock:
            if self._question and not self._is_seen_here(self._question.request):
                self._end_question()
        self.emit(self.settings_state())
        self._emit_scanner()
        self._follow_choice()

    def _follow_choice(self) -> None:
        """Change to the chosen scanner as soon as it is there and no scan is running."""
        with self._lock:
            if self._status["phase"] != "idle":
                return
            if self.scanner.connected and not self.scanner.is_ready:
                threading.Thread(target=self.scanner.follow_choice, daemon=True).start()

    def _on_button(self, name: str) -> None:
        action = self.profile.settings.buttons.get(name, "none")
        if action == "none":
            return
        try:
            if action == "replace":
                self.request(Request("scan", replace=True))
            else:
                self.request(Request(action))
        except RequestError as error:
            self._message(error.key, **error.params)
        except OSError:
            log.exception("cannot scan with the button %s", name)
            self._message("folder_not_read", folder=self.destination)

    def _next_name(self, folder: str = "") -> str:
        return self.library.next_name(self.settings.prefix, self.settings.digits, folder)

    def _last_photo(self, view: View) -> str | None:
        """The photo of a folder that was scanned last."""
        return next(reversed(self._last_photos(view)), None)

    def _last_photos(self, view: View) -> list[str]:
        """All photos of the last scan, there may have been several on the glass."""
        run, found = self._last_run.get(view.folder, []), {}
        if run:  # the clock may have been set back since
            for photo in view.photos.values():
                captures = _captures(self._data_of(photo, view.album) or {})
                found |= {run.index(one): photo.name for one in captures if one in run}
        if found:
            return list(dict.fromkeys(found[number] for number in sorted(found)))
        scanned = {
            (when, photo.name)
            for photo in view.photos.values()
            for when in self._scan_times(photo, view.album)
        }
        latest = max(scanned)[0] if scanned else None
        return sorted(name for when, name in scanned if when == latest)

    def _scan_times(self, photo: Photo, album: Album) -> list[str]:
        """Its files tell this too, so a note never goes to the photo before an unreadable one."""
        if (sidecar := self._data_of(photo, album)) is not None:
            return [entry.get("scanned", "") for entry in sidecar.get("scans", [])]
        times = []
        for path in photo.scans.values():
            if scan := self._unsaved.get(path):
                times.append(scan.entry["scanned"])
            elif info := album.files.get(path.name):
                times.append(_time_of(info))
        return times

    def _first_scan(self, photo: Photo, album: Album) -> str:
        """When a photo was scanned first. Pictures from others have only the time of their file."""
        if times := [time for time in self._scan_times(photo, album) if time]:
            return min(times)
        paths = [photo.master, *photo.scans.values(), *photo.notes.values()]
        infos = [album.files[path.name] for path in paths if path and path.name in album.files]
        return min(map(_time_of, infos), default="")

    def choose_for_note(self, name: str | None, folder: str | None = None) -> None:
        """The photo that the next note belongs to until another one is scanned, None for the one
        that was scanned last."""
        with self._lock:
            if name and not self.library.find(name):
                raise RequestError("unknown_photo", name=name)
            if name:
                self._noted[folder_of(name)] = name
            else:
                self._noted.pop(self.destination if folder is None else folder, None)
        self.emit_photos()

    def follow_window(self, opened: Opened, is_used: bool) -> None:
        """The next note belongs to the photo that is open, whatever else is scanned meanwhile. Only
        the window counts that was used last."""
        with self._lock:
            known = self._opened
            if known == opened or (known and known.window != opened.window and not is_used):
                return
            self._opened = opened
            if opened.photo or opened.capture:
                self._noted.pop(opened.folder, None)
        self.emit_photos()

    def forget_window(self, window: object) -> None:
        with self._lock:
            if not self._opened or self._opened.window != window:
                return
            self._opened = None
        self.emit_photos()

    def _chosen(self, view: View) -> tuple[str | None, str | None]:
        """The photo that is open or was chosen for the next note, or the capture of its scan."""
        if (one := self._opened) and one.folder == view.folder:
            if one.capture and self._waiting_scan(one.capture):
                return None, one.capture
            if one.photo in view.photos:
                return one.photo, None
        noted = self._noted.get(view.folder)
        return (noted if noted in view.photos else None), None

    def _photo_for_note(self, view: View) -> str | None:
        """None if it is a scan that has no photo yet."""
        name, capture = self._chosen(view)
        return name or (None if capture or self._new_front(view) else self._last_photo(view))

    def _new_front(self, view: View) -> Unsaved | None:
        """The last scan of a photo, if it is not clear yet which photo it is."""
        scans = [scan for scan in self._new_scans() if scan.place == view.folder]
        front = max(
            (scan for scan in scans if scan.kind != "note"),
            key=lambda scan: scan.version,
            default=None,
        )
        if front and (run := self._last_run.get(view.folder)):
            return front if _capture(front.entry) == run[-1] else None
        last = self._last_photo(view) if front else None
        times = self._scan_times(view.photos[last], view.album) if last else [""]
        return front if front and max(times) <= front.entry["scanned"] else None

    def _waiting_scan(self, capture: str) -> Unsaved | None:
        """One of those that belong to no photo yet."""
        scans = self._unassigned.values()
        return next((scan for scan in scans if _capture(scan.entry) == capture), None)

    def _photo_with(self, capture: str, folder: str) -> str:
        """The photo that a scan belongs to, whatever it is called."""
        scan = self._ended[capture].scan if capture in self._ended else capture
        if name := self._by_captures(self._view(folder)).get(scan):
            return name
        raise RequestError("scan_gone")

    def _photos_with(self, captures: Iterable[str], folder: str) -> list[str]:
        """The photos that have any of these scans."""
        view, wanted = self._view(folder), {*captures}
        return [
            photo.name
            for photo in view.photos.values()
            if wanted.intersection(_captures(self._data_of(photo, view.album) or {}))
        ]

    def _find_last(self, request: Request) -> Request:
        """Notes and the buttons of the scanner mean the photo that was scanned last."""
        if request.kind not in ("note", "scan"):
            return request
        capture, noted = request.capture, None
        if not request.photo and not capture and request.kind == "note":
            noted, capture = self._chosen(self._view(self.destination))
        if capture:
            if front := self._waiting_scan(capture):
                if front.part_of and request.kind == "scan":  # it may not become a photo
                    name = self._photo_with(front.part_of, front.place)
                    raise RequestError("photo_busy", name=name)
                # If it is given back, this belongs to the photo of the whole scan.
                others = (capture, front.part_of) if front.part_of else (capture,)
                return replace(request, after=front.version, others=others)
            request = replace(request, photo=self._photo_with(capture, self.destination))
        if not request.photo:
            view = self._view(self.destination)
            if noted:
                request = replace(request, photo=noted)
            elif front := self._new_front(view):
                own_capture = _capture(front.entry)
                replaces = own_capture if request.replace else None
                others = (own_capture,)
                return replace(request, after=front.version, others=others, replaces=replaces)
            elif last := self._last_photos(view):
                if request.replace and len(last) > 1 and view.folder not in self._last_run:
                    raise RequestError("which_photo")  # nobody knows it after a restart
                request = replace(request, photo=last[-1])
            else:
                raise RequestError("no_photo_yet")
        if not (photo := self.library.find(request.photo)):
            return request
        captures = self._captures_of(photo)
        if request.replace and photo.scans:
            request = replace(request, replaces=captures[photo.scans[max(photo.scans)]])
        return replace(request, others=tuple(captures.values()))

    def _captures_of(self, photo: Photo) -> dict[Path, str]:
        """Of its scans, also of those that were copied into the folder."""
        entries = {entry["file"]: entry for entry in self._read(photo).get("scans", [])}
        paths = photo.scans.values()
        return {path: _capture(entries.get(path.name, {"file": path.name})) for path in paths}

    def request(self, request: Request, *, is_waiting: bool = False) -> None:
        """Start a scan, or remember it while the carriage moves back.

        ``is_waiting`` tells that it is one of those.
        """
        if not self.scanner.is_ready or (request.seen and not self._is_seen_here(request)):
            raise RequestError("not_connected")
        with self._lock:
            self._check_safe()
            if request.kind != "setup":
                self.look_at_library()
                if self.wrong:
                    raise RequestError(f"folder_{self.wrong}")
                self._check_open()
                if not is_waiting:
                    request = self._with_folder(self._find_last(request))
            self._end_question()
            with self._scan_lock:
                if self._status["phase"] == "returning":
                    self._queued = request
                    self._find_candidates(request)
                    self._emit_scanner()
                    return
                if self._status["phase"] != "idle":
                    raise RequestError("scanner_busy")
                self._current = request
                self._troubles = [one for one in self._troubles if one["key"] in WAITING]
                if not request.seen:
                    self._outlines = []
                    self.live.clear(self.profile.glass)
                self._done = 0.0
                self._set_status("searching", kind=request.kind)
        self._find_candidates(request)
        threading.Thread(target=self._run, args=(request,), daemon=True, name="scan").start()

    def scan_anyway(self, question: str) -> None:
        """Go on with the scan that has asked. The first answer counts, later ones do nothing."""
        with self._lock:
            if not self._question or self._question.id != question:
                return
            request = self._question.request
            try:
                self._with_folder(request)
            except RequestError:
                self._end_question()
                self._emit_scanner()
                raise
            self.request(request, is_waiting=True)

    def drop_question(self, question: str) -> None:
        """Nobody wants to go on with the scan that has asked."""
        with self._lock:
            if self._question and self._question.id == question:
                self._end_question()
                self._emit_scanner()

    def _check_safe(self) -> None:
        """No new scan as long as there is one only in the memory, it would be in danger as well."""
        with self._lock:
            scans = [*self._unsaved.values(), *self._unassigned.values()]
            if not all(scan.is_kept for scan in scans):
                raise RequestError("not_safe")

    def _with_folder(self, request: Request) -> Request:
        """A photo must not land in another folder than the one that is shown."""
        folder = self.destination
        folders = {request.folder, folder_of(request.photo) if request.photo else None} - {None}
        if not folders <= {folder}:
            raise RequestError("other_folder", folder=folder)
        if not self.library.is_folder(folder):
            self._choose_destination(self.library.nearest(folder))
            raise RequestError("folder_gone", folder=folder)
        self._check_target(request)
        return replace(request, folder=folder)

    def _check_target(self, request: Request) -> None:
        """Whether the photo can get another scan or note."""
        if request.photo:
            photo = self.library.find(request.photo)
            if not photo:
                raise RequestError("unknown_photo", name=request.photo)
            is_cut = photo.name in self._separations and request.kind != "note"
            if photo.name in self._tidied or is_cut:
                raise RequestError("photo_busy", name=photo.name)
            self._check_files(photo)
            if not request.replace:
                self.library.next_number(photo.notes if request.kind == "note" else photo.scans)
            self.library.read_sidecar(photo)  # the scan could not be entered into a broken one
            if request.kind == "scan":
                self._check_raws(photo)
                if photo.master and not photo.scans:  # the only original of this picture
                    raise RequestError("no_scans", name=photo.name)

    def _find_candidates(self, request: Request) -> None:
        """In the background, because it reads many files."""

        def find() -> None:
            is_needed = request.kind == "auto"
            self._candidates = self._recent_photos(request.folder) if is_needed else []
            self._emit_scanner()

        threading.Thread(target=find, daemon=True, name="candidates").start()

    def _expected(self) -> set[str]:
        """Photos that get a new scan soon, or may get it."""
        requests = [request for request in (self._current, self._queued) if request]
        names = {request.photo for request in requests if request.kind == "scan"}
        if self._new_scans() or any(request.kind == "auto" for request in requests):
            names.update(self._candidates)
        return names - {None}

    def stop(self) -> None:
        """Stop the running scan, or forget the one that waits for the carriage."""
        with self._scan_lock:
            if self._status["phase"] == "returning":
                self._queued = None
            elif self._status["phase"] != "idle":
                self._stopping = True
                self.scanner.stop()
        self._emit_scanner()

    def _run(self, request: Request) -> None:
        stopped, failed = False, True
        try:
            if request.kind == "setup":
                self._scan_sheet()
            else:
                self._note_running()
                self._scan_photos(request)
            failed = False
        except RequestError as error:
            self._tell(error)
        except ScanStopped:
            stopped, failed = True, False
            self._outlines = []
            self.live.clear(self.profile.glass)
            self._message("stopped")
        except ScannerError as error:
            log.warning("scan failed: %s", error)
            if not self.scanner.is_stuck:
                known = (key for part, key in FAULTS.items() if part in str(error))
                self._warn(next(known, "scan_failed"))
        except Exception:
            log.exception("scan failed")
            self._warn("scan_failed")
        if not (self._has_ended.is_set() and (stopped or failed)):  # or the next start tells it
            with contextlib.suppress(OSError):
                self._running.unlink(missing_ok=True)
        with self._scan_lock:
            self._current = None
            self._stopping = False
            details = {"stopped": stopped, "failed": failed, "asks": bool(self._question)}
            self._set_status("returning", kind=request.kind, **details)
        time.sleep(self.profile.return_seconds)
        with self._scan_lock:
            queued, self._queued = self._queued, None
            # The next photo can be placed, unless it was already.
            self._set_status("idle", ready=not (queued or stopped or failed))
        if queued:
            try:
                self.request(queued, is_waiting=True)
                return
            except RequestError as error:
                self._message(error.key, **error.params)
            except OSError as error:  # the scanner has to listen again all the same
                log.warning("cannot begin the scan that was waiting: %s", error)
                self._message("folder_not_read", folder=queued.folder or "")
        self.scanner.scans_ended()
        self._follow_choice()

    def _note_running(self) -> None:
        """If the app ends before the scan does, the photo is missing and somebody has to know."""
        try:
            make_folder(self._running.parent)
            write_text(self._running, "")
        except OSError as error:  # the scan is worth more than this
            log.warning("cannot note that a scan is running: %s", error)

    def _options(self, kind: str) -> ScanSettings:
        kind = "note" if kind == "note" else "photo"
        finish, quality = getattr(self.settings, kind), getattr(self.profile.settings, kind)
        return ScanSettings(**finish.model_dump(), **quality.model_dump())

    @property
    def _preview_dpi(self) -> int:
        return self.profile.capabilities.preview_dpi

    def _scan(
        self,
        area: Area,
        dpi: tuple[int, int],
        color: str,
        depth: int,
        on_progress: Callable[[float], None],
    ) -> np.ndarray:
        """Scan an area and show it while it is read."""
        scanner = self.profile.capabilities
        started = time.monotonic()
        marks: list[tuple[float, int]] = []

        def progress(samples: np.ndarray, total: int) -> None:
            if self._stopping:
                self.scanner.stop()
            marks.append((time.monotonic() - (self.scanner.retry_started or started), len(samples)))
            self.live.add(area, samples, total, scanner.linear)
            on_progress(len(samples) / total)
            self._emit_scanner()

        if self._stopping:
            raise ScanStopped("stopped")
        if scanner.linear:  # 8 bit without a tone curve are too few for the shadows
            depth = max(scanner.depths)
        silence = self.profile.times.silence(dpi, area.height / self.profile.glass.height)
        samples = self.scanner.scan(area, dpi, color, depth, on_progress=progress, silence=silence)
        self.live.rest()
        self._emit_scanner()
        if self._stopping:
            raise ScanStopped("stopped")
        try:
            self.profile.times.learn(dpi, marks)
        except OSError as error:  # the scan is worth more than this
            log.warning("cannot save how long a scan takes: %s", error)
        self.emit(self.settings_state())
        return samples

    def _scan_glass(self, share: float) -> np.ndarray:
        """The whole glass in a low resolution, as good as the scanner can.

        ``share`` is the part of the whole progress that this makes up.
        """

        def progress(fraction: float) -> None:
            self._done = max(self._done, fraction * share)

        scanner = self.profile.capabilities
        dpi = scanner.preview_dpi, scanner.preview_dpi
        color, depth = scanner.colors[0], max(scanner.depths)
        return self._scan(self.profile.glass, dpi, color, depth, progress)

    @staticmethod
    def _is_direct(kind: str, options: ScanSettings) -> bool:
        """Whether the glass is scanned only once. For few dpi a search before takes longer."""
        return kind == "note" and max(options.dpi_x, options.dpi_y) <= DIRECT_DPI

    def _scan_note(self, options: ScanSettings, linear: bool) -> tuple[np.ndarray, Seen]:
        """The whole glass as the note is wanted, and what is found in it."""

        def progress(fraction: float) -> None:
            self._done = max(self._done, fraction)

        glass, dpi = self.profile.glass, (options.dpi_x, options.dpi_y)
        samples = self._scan(glass, dpi, options.color, options.depth, progress)
        size = (
            round(side / MM_PER_INCH * self._preview_dpi) for side in (glass.width, glass.height)
        )
        return samples, self._look_at(images.resize(samples, *size), linear)

    def _search(self, linear: bool) -> Seen:
        return self._look_at(self._scan_glass(SEARCH_SHARE), linear)

    def _look_at(self, samples: np.ndarray, linear: bool) -> Seen:
        preview = images.samples_to_srgb(samples, linear)
        prints = finding.find_photos(images.to_float(preview), self._preview_dpi)
        return Seen(preview, prints, self.profile.id)

    def _scan_photos(self, request: Request) -> None:
        def progress(fraction: float) -> None:
            self._done = max(self._done, SEARCH_SHARE + (1 - SEARCH_SHARE) * fraction)

        options = self._options(request.kind)
        started = _now()
        linear = self.profile.capabilities.linear
        if is_direct := self._is_direct(request.kind, options):
            self._set_status("scanning", kind=request.kind, photos=1)
            whole, seen = self._scan_note(options, linear)
        else:
            seen = request.seen or self._search(linear)
        preview, prints = seen.preview, seen.prints
        if not prints:
            raise RequestError("nothing_found")
        self._show_outlines(prints)
        cut_off = {one.area for one in prints if one.sides and request.kind != "note"}
        if request.kind != "note" and not request.seen:
            seen = self._check(request, seen)
        margin, glass = self.settings.margin, self.profile.glass
        found = [one.area for one in prints]
        wanted = {
            photo: finding.with_margin(photo, [o for o in found if o != photo], margin, glass)
            for photo in found
        }
        if seen.left_out:
            names = sorted(set(seen.left_out.values()))
            self._show_outlines(prints, seen.left_out)
            self._warn("left_out" if len(names) == 1 else "left_out_n", name=names)
            found = [photo for photo in found if photo not in seen.left_out]
        if request.photo or request.after:
            found = [self._choose(request, preview, wanted)]
        area = self._bounds([wanted[photo] for photo in found])
        dpi = options.dpi_x, options.dpi_y
        if not is_direct:
            self.live.wait_for(found)
            self._set_status("scanning", kind=request.kind, photos=len(found))
        recent: list[str] = []
        run: list[str] = []
        captures = {photo: uuid4().hex for photo in found}
        if request.kind == "auto":  # after the earlier scans are recognised, before the new ones
            self._recognising.submit(lambda: recent.extend(self._recent_photos(request.folder)))
        self._check_safe()
        if is_direct:
            samples = _cut(whole, glass, area, dpi).copy()  # the rest is not kept
        else:
            samples = self._scan(area, dpi, options.color, options.depth, progress)
        for photo in sorted(found, key=lambda p: (p.top, p.left)):
            place = wanted[photo]
            part = images.samples_to_srgb(_cut(samples, area, place, dpi), linear)
            entry = {
                "capture": captures[photo],
                "scanned": started,
                "scanner": self.profile.id,
                "dpi": list(dpi),
                "color": "gray" if part.shape[2] == 1 else "color",
                "depth": min(options.depth, part.itemsize * 8),
                "position_mm": [round(place.left, 2), round(place.top, 2)],
            }
            if request.kind != "note":
                entry["size_mm"] = [round(place.width, 1), round(place.height, 1)]
                entry["upright"] = self._first_look(part) if options.turn else 0
            if place.bottom - photo.bottom < margin > photo.top - place.top:
                band = Area(place.left, area.top, place.width, area.height)
                entry |= _streaks_of(_cut(samples, area, band, dpi), band, dpi, linear)
            if entry["color"] == "color" and self.profile.capabilities.matrix:
                entry["matrix"] = self.profile.capabilities.matrix
            if photo in cut_off:
                entry["cut_off"] = True
            others = [capture for other, capture in captures.items() if other != photo]
            unlike = [*seen.unlike.get(photo, []), *others]  # no photo lies there twice
            self._take(request, part, entry, options, recent, run, unlike=unlike)
            del part
            images.release_samples(samples)
        self._check_safe()  # otherwise the next print would be placed

    def _show_outlines(self, prints: list[finding.Print], left_out: Container[Area] = ()) -> None:
        self._outlines = [
            {"corners": one.corners, "sides": one.sides, "left_out": one.area in left_out}
            for one in prints
        ]

    def _check(self, request: Request, seen: Seen) -> Seen:
        """Ask if there is a doubt about the photos on the glass, or if all were scanned already.

        If only some were, they are left out.
        """
        scanned, unlike = ({}, {}) if request.replace else self._find_scanned(request, seen)
        if self._stopping:
            raise ScanStopped("stopped")
        wanted = [one for one in seen.prints if one.area not in scanned]
        doubts: dict[str, dict] = {}
        if scanned and (request.photo or request.after or not wanted):  # or only one gets a scan
            names = sorted(set(scanned.values()))
            doubts["already_scanned" if len(names) == 1 else "already_scanned_n"] = {"name": names}
            wanted, scanned = seen.prints, {}
        if any(one.is_unclear for one in wanted):
            doubts["too_close"] = {}
        if any(one.sides for one in wanted):
            doubts["at_the_edge"] = {}
        seen = replace(seen, left_out=scanned, unlike=unlike)
        if doubts:
            self._ask(doubts, request, seen)
        return seen

    def _find_scanned(
        self, request: Request, seen: Seen
    ) -> tuple[dict[Area, str], dict[Area, list[str]]]:
        """Photos on the glass that were scanned lying the same way, with their names. And for all
        of them the captures of the photos that they cannot be.

        The carriage moves back meanwhile. If this takes longer, the scan goes on without it.
        """
        end = time.monotonic() + COMPARING_SECONDS
        self._set_status("searching", kind=request.kind, comparing=True)
        job = self._comparing.submit(self._compare, request, seen, end)
        try:
            while not self._stopping:
                with contextlib.suppress(TimeoutError):
                    return job.result(min(0.2, max(0, end - time.monotonic())))
                if time.monotonic() > end:
                    log.info("comparing the photos on the glass takes too long")
                    break
        except Exception as error:  # then they are scanned
            log.warning("cannot compare the photos on the glass: %r", error)
        return {}, {}

    def _compare(
        self, request: Request, seen: Seen, end: float
    ) -> tuple[dict[Area, str], dict[Area, list[str]]]:
        """Compare what lies on the glass with the scans of the last photos, or of the open one."""

        def names() -> list[str]:  # after the scans before are recognised
            if request.kind != "scan":
                return self._recent_photos(request.folder)
            name = request.photo or self._assigned.get(request.after)
            return [name] if name else []

        left = self._recognising.submit(names).result(max(0, end - time.monotonic()))
        view, glass = self._view(request.folder), self.profile.glass
        found: dict[Area, str] = {}
        unlike: dict[Area, set[str]] = {one.area: set() for one in seen.prints}
        look = None
        for photo in filter(None, map(view.photos.get, left)):
            entries = (self._data_of(photo, view.album) or {}).get("scans", [])
            for entry in entries:
                if self._has_ended.is_set():
                    return {}, {}
                path = next((p for p in photo.scans.values() if p.name == entry["file"]), None)
                if not path or not (scan := self._small_scan(path, entry)):
                    continue
                if not look:
                    preview = images.to_float(seen.preview)
                    look = repeats.look(preview, (glass.width, glass.height))
                for one in seen.prints:
                    if time.monotonic() > end:
                        return {}, {}
                    # A whole photo takes the place of one that was cut off.
                    is_better = entry.get("cut_off") and not one.sides
                    if is_better:
                        continue
                    is_same = repeats.is_same(look, np.array(one.corners), scan)
                    if is_same and one.area not in found and photo.name not in found.values():
                        found[one.area] = photo.name
                    elif is_same is False:
                        unlike[one.area].add(photo.name)
        others = {
            area: (names | {*found.values()}) - {found.get(area)}  # one of its scans is the same
            for area, names in unlike.items()
        }
        return found, {
            area: [
                capture
                for name in sorted(names)
                for capture in _captures(self._data_of(view.photos[name], view.album) or {})
            ]
            for area, names in others.items()
        }

    def _small_scan(self, path: Path, entry: ScanEntry) -> repeats.Look | None:
        """A saved scan as it lay on the glass, from its preview. None if there is none yet."""
        if "view" in entry:
            return None  # the picture of a camera has never lain there
        if "size_mm" not in entry or not (data := self.previews.get(path, LARGE)):
            return None
        picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
        quarters, size = entry.get("turn", 0) // 90, entry["size_mm"]
        lay = np.ascontiguousarray(np.rot90(picture, quarters))
        return repeats.look(lay, tuple(size[::-1] if quarters % 2 else size))

    @staticmethod
    def _first_look(image: np.ndarray) -> int:
        """How a new scan is probably upright, so that it does not lie on its side for long."""
        small = images.resize(image, 500, 500)  # the shape does not matter for this
        turn, confidence = orientation.detect(images.to_float(small))
        return turn if confidence >= orientation.SURE else 0

    def _choose(self, request: Request, preview: np.ndarray, wanted: dict[Area, Area]) -> Area:
        """The photo on the glass that belongs to the open one, or else the largest."""
        largest = max(wanted, key=lambda photo: photo.width * photo.height)
        if request.kind == "note" or len(wanted) == 1 or not request.photo:
            return largest
        known, best = self._reference(request.photo), (0.0, largest)
        dpi = self._preview_dpi, self._preview_dpi
        for photo, place in wanted.items() if known else ():
            entry = {"dpi": dpi, "position_mm": (place.left, place.top)}
            if self.profile.capabilities.matrix:
                entry["matrix"] = self.profile.capabilities.matrix
            part = self._prepare(_cut(preview, self.profile.glass, place, dpi), entry, True, True)
            with contextlib.suppress(processing.NoMatchError):
                likeness = processing.similarity(known, part, processing.align(known, part))
                best = max(best, (likeness, photo), key=lambda one: one[0])
        return best[1]

    @staticmethod
    def _bounds(group: list[Area]) -> Area:
        left, top = min(a.left for a in group), min(a.top for a in group)
        return Area(
            left, top, max(a.right for a in group) - left, max(a.bottom for a in group) - top
        )

    def _scan_sheet(self) -> None:
        self.setup = None
        linear = self.profile.capabilities.linear
        sheet = images.samples_to_linear(self._scan_glass(1), linear)
        dpi = self._preview_dpi
        level = np.median(sheet, axis=(0, 1))
        covered = (np.abs(sheet / level - 1).max(axis=2) < 0.25).mean()
        if level.min() < 0.3 or covered < 0.9:
            raise RequestError("no_white_sheet")
        self.setup = Setup(
            light=LightField.from_sheet(sheet, dpi),
            measured=_now(),
            streaks=processing.find_streaks(sheet, dpi),
            picture=cv2.imencode(".png", processing.picture_of_streaks(sheet, dpi))[1].tobytes(),
        )

    def finish_setup(self, streaks: list[tuple[int, int]]) -> None:
        """Save what the white sheet has shown."""
        if not self.setup:
            raise RequestError("no_setup")
        self.profile.save_light(self.setup.light, self.setup.measured)
        self.setup = None
        new = self.profile.settings.model_copy(update={"streaks": streaks})
        self.update_scanner_settings(new)
        self._emit_scanner()
        self._message("set_up")

    # --- Pictures from a camera ----------------------------------------------------------

    def check_import(
        self, kind: str, folder: str, photo: str | None, others: Collection[str] = ()
    ) -> str | None:
        """Whether a picture can be taken. Returns the photo that gets it, by the name of today.

        ``others`` are the captures that it had when somebody has chosen it, see ``captures_of``.
        If the drive is missing, nobody knows more. The picture waits on this computer then.
        """
        self.look_at_library()
        if self.wrong in ("away", "empty") and self.library.usual.known:
            return photo
        if self.wrong:
            raise RequestError(f"folder_{self.wrong}")
        try:
            return self._check_place_for_import(kind, folder, photo, others)
        except OSError as error:  # it has gone just now
            log.warning("cannot look at the place for an import: %s", error)
            return photo

    def _check_place_for_import(
        self, kind: str, folder: str, photo: str | None, others: Collection[str]
    ) -> str | None:
        self._check_open()
        with self._lock:
            if not self.library.is_folder(folder):
                raise RequestError("folder_gone", folder=folder)
            if kind == "photo":
                return None
            if not photo:
                raise RequestError("no_photo_yet")
            if folder_of(photo) != folder:
                raise RequestError("unknown_photo", name=photo)
            if meant := self._photo_with_captures(folder, photo, others):
                photo = meant.name
            elif others:
                raise RequestError("unknown_photo", name=photo)
            self._check_target(Request(kind, photo))
        return photo

    def photo_with(self, digest: str, folder: str, wanted: str | None = None) -> str | None:
        """The first photo in a folder that was made from the same file, if all photos in it are
        there. For the one that is ``wanted`` it is enough that it has the file itself."""
        found: dict[int, str] = {}
        parts = 1
        with self._lock:
            view = self._view(folder)
            for photo in view.photos.values():
                data = self._data_of(photo, view.album) or {}
                files = {path.name for path in (*photo.scans.values(), *photo.notes.values())}
                for entry in [*data.get("scans", []), *data.get("note_scans", [])]:
                    if entry.get("original") == digest and entry["file"] in files:
                        if photo.name == wanted:
                            return wanted
                        found.setdefault(entry.get("part", 0), photo.name)
                        parts = max(parts, entry.get("parts", 1))
        return found[min(found)] if len(found) >= parts else None

    def has_capture(self, folder: str, capture: str) -> bool:
        """Whether a photo from an upload is here already, the app may have ended right after it."""
        with self._lock:
            return capture in self._all_captures(folder)

    def has_upload(self, folder: str, upload: str) -> bool:
        """Whether any photo of an upload is here already."""
        with self._lock:
            return any(one.startswith(f"{upload}-") for one in self._all_captures(folder))

    def _all_captures(self, folder: str) -> Iterator[str]:
        for scan in [*self._unsaved.values(), *self._unassigned.values()]:
            yield _capture(scan.entry)
        for photo in self.library.photos(folder).values():
            with contextlib.suppress(RequestError):
                data = self.library.read_sidecar(photo)
                yield from map(_capture, [*data.get("scans", []), *data.get("note_scans", [])])

    def captures_of(self, name: str) -> list[str]:
        """What tells later that this is still the photo, also if it is called differently then."""
        return list(self._captures_of(self.library.photo(name)).values())

    def finish_for(self, kind: str) -> dict:
        """What is done with a picture. A camera has no streaks."""
        finish = getattr(self.settings, "note" if kind == "note" else "photo")
        finish = finish.model_copy(update={"remove_streaks": False})
        return ScanSettings(**finish.model_dump(), dpi_x=1, dpi_y=1, depth=16).model_dump()

    def reference(self, name: str) -> Scan | None:
        return self._reference(name)

    def room(self, need: int, patience: float) -> contextlib.AbstractContextManager:
        return self._masters.room(need, patience)

    def take_import(
        self, upload: Upload, image: np.ndarray, entry: ScanEntry, path: Path, run: list[str]
    ) -> None:
        """One of the photos in an upload goes the way of a scan from here. ``run`` gets the
        captures of all of them."""
        options = ScanSettings(**upload.options)
        if upload.kind != "note":
            entry["upright"] = self._first_look(image) if options.turn else 0
        request = Request(upload.kind, upload.photo, folder=upload.place, others=(*upload.others,))
        self._take(request, image, entry, options, [], run, path, upload.library)

    def tell_import_waits(self) -> None:
        self._warn("import_waits")

    def tell(self, error: RequestError) -> None:
        self._tell(error)

    def emit_all(self) -> None:
        self._end_warnings()
        self._emit_all()

    def switch_camera(self, camera_id: str, is_on: bool) -> None:
        self.imports.cameras.switch(camera_id, is_on)
        self._emit_scanner()

    def finish_camera(self) -> None:
        self.imports.finish_setup()
        self._emit_scanner()
        self._message("camera_set_up")

    # --- Jobs in the background --------------------------------------------------------

    def _start(self, jobs: Executor, job: Callable, *args: object) -> None:
        def run() -> None:
            try:
                job(*args)
            except RequestError as error:
                self._tell(error)
            except Exception:
                log.exception("job failed")
                self._message("job_failed")
            self._emit_all()

        with contextlib.suppress(RuntimeError):  # the app is about to end
            jobs.submit(run)
        self._emit_all()

    def _emit_all(self) -> None:
        self._emit_scanner()
        self.emit_photos()

    def _is_busy(self, name: str) -> bool:
        """Whether there is a job for a photo."""
        saving = [scan.photo for scan in list(self._unsaved.values())]
        return name in self._waiting or name in self._moving or name in saving

    def _prepare_file(
        self,
        path: Path,
        image: np.ndarray,
        dpi: tuple[float, float] | None,
        pictures: Pictures | None = None,
        *,
        is_checked: bool = False,
        is_raw: bool = False,
    ) -> Path:
        """Write a file next to its place, which only has to be moved there in the end.

        ``pictures`` are the previews if there are some already. With ``is_checked`` it is read
        again, because another file goes away for it. Of a raw scan there is a copy then, which
        has to be settled.
        """
        self._check_place(path)
        temporary = staging(path.parent, path.suffix)
        with self._staged([temporary]):
            write = self._copies.write if is_raw else images.write
            write(temporary, image, dpi, self._format(path))
            own(temporary)
            if is_checked:
                changes.read_from_drive(temporary)
                if not np.array_equal(images.read(temporary), image):
                    raise OSError(f"{path.name} was not written correctly")
            # Pictures are told apart by their times, also if they are made in the same second.
            set_time(temporary, path)
        # The picture is still in the memory.
        self._add_preview(path, temporary, pictures or self.previews.make(image, dpi))
        return temporary

    @staticmethod
    def _has_everything(
        new: Path, old: Path, image: np.ndarray, quarters: int, is_across: bool
    ) -> bool:
        """Whether nobody needs the old file any more. The new one was checked against ``image``
        already, and the old one has to show the same after ``quarters``. With any doubt it is kept.
        """
        try:
            changes.read_from_drive(old)
            if images.says_the_same(old, new, is_across):
                known = images.read(old)
                if known.dtype == image.dtype:
                    return np.array_equal(np.rot90(known, quarters), image)
        except Exception as error:
            log.warning("cannot compare %s: %s", old.name, error)
            return False
        log.info("%s has something that the turned file has not", old.name)
        return False

    def _check_place(self, path: Path) -> None:
        """Whether a new file can be written there."""
        self._check_open()
        if not self.library.is_folder(self.library.trash.folder_of(path)):
            raise FileNotFoundError(2, "The folder is not there", str(path.parent))

    def _add_preview(self, path: Path, temporary: Path, pictures: Pictures) -> None:
        try:
            self.previews.add(path, temporary.stat(), pictures)
        except OSError as error:
            log.warning("cannot save the preview of %s: %s", path.name, error)

    def _prepare_original(self, path: Path, scan: Unsaved, pictures: Pictures) -> Path:
        """The same for the file of a camera, it stays exactly as it is."""
        self._check_place(path)
        temporary, digest = staging(path.parent, path.suffix), hashlib.sha256()
        with self._staged([temporary]):
            shutil.copyfile(self._shelf.source(scan), temporary)
            own(temporary)
            set_time(temporary)
            changes.flush(temporary)
            with temporary.open("rb") as file:
                while part := file.read(1 << 20):
                    digest.update(part)
            if digest.hexdigest() != scan.entry["original"]:
                raise OSError(f"{path.name} was not written correctly")
            if scan.kind != "note":
                self._copies.stage(temporary, self._shelf.source(scan))
        self._add_preview(path, temporary, pictures)
        return temporary

    def _format(self, path: Path) -> str:
        """The one from the settings, unless the file has the suffix of another one."""
        file_format = self.settings.file_format
        if (path.suffix.lower() == ".png") != (file_format == "png"):
            file_format = "png" if path.suffix.lower() == ".png" else "tiff-zlib"
        return file_format

    def _recent_photos(self, folder: str) -> list[str]:
        """Photos of a folder that may be on the glass again, those of the last two scans.

        Photos that were scanned together count as one scan, so two photos can be placed again
        side by side.
        """
        last: dict[str, list[str]] = {}
        view = self._view(folder)
        for photo in view.photos.values():
            scans = (self._data_of(photo, view.album) or {}).get("scans", [])
            if photo.scans and scans and photo.name not in self._tidied:
                latest = max(entry.get("scanned", "") for entry in scans)
                last.setdefault(latest, []).append(photo.name)
        return [name for time in sorted(last, reverse=True)[:2] for name in last[time]]

    def _find_same(
        self, image: np.ndarray, entry: ScanEntry, options: ScanSettings, names: list[str]
    ) -> str | None:
        """The photo that the new scan shows, None if it is a new one."""
        scan = self._prepare(image, entry, options.remove_streaks, options.even_light)
        found: dict[str, float] = {}
        need = COMPARED_BYTES * _compared_pixels(image.shape, entry["dpi"]) + COMPARED_MORE
        for name in names:
            with self._masters.room(round(need), PATIENCE):
                if known := self._reference(name):
                    found[name] = self._likeness(known, scan)
        log.info("similar photos: %s", {name: round(value, 2) for name, value in found.items()})
        best = max(found, key=found.get, default=None)
        return best if best and found[best] >= processing.SAME_PHOTO else None

    def _reference(self, name: str) -> Scan | None:
        """A photo to compare others with, from the memory if possible."""
        if known := self._references.get(name):
            return known
        path = self.library.photo(name).master or self._emptied.get(name)
        if path and path.exists():
            master = self.library.read_sidecar(self.library.photo(name)).get("master", {})
            dpi = (master["dpi"],) * 2 if master.get("no_size") else images.read_dpi(path)
            return Scan(images.read(path), dpi or (300, 300), has_size=not master.get("no_size"))
        for scan in self.library.saved_scans(name).values():  # its master is not ready yet
            sidecar = self.library.read_sidecar(self.library.photo(name))
            entries = {entry["file"]: entry for entry in sidecar.get("scans", [])}
            entry = entries.get(scan.name) or {"dpi": [300, 300]}
            return self._remember(name, self._read_scan(scan, entry), entry)
        return None

    def _remember(self, name: str, image: np.ndarray, entry: ScanEntry) -> Scan:
        self._references[name] = small = self._small(name, image, entry)
        return small

    def _make_room(self) -> None:
        """Forget what is only kept to save time."""
        for known in (self._references, self._alignments, self._plains):
            known.clear()

    def _small(self, name: str, image: np.ndarray, entry: ScanEntry) -> Scan:
        """A small version of the picture without the paper around it."""
        dpi = [min(REFERENCE_DPI, own_dpi) for own_dpi in entry["dpi"]]
        turned = np.rot90(image, entry.get("turn", 0) // 90)
        height, width = turned.shape[:2]
        size = round(width * dpi[0] / entry["dpi"][0]), round(height * dpi[1] / entry["dpi"][1])
        small = images.resize(np.ascontiguousarray(turned), *size)
        scan = self._prepare(small, {**entry, "dpi": dpi}, streaks=True, light=True)
        geometry = self._edges_of(name, scan, True)
        picture, square = processing.build_master([scan], [None], geometry)
        return Scan(images.to_bits(picture, 8), (square, square), has_size=scan.has_size)

    # --- New scans ---------------------------------------------------------------------

    def _take(
        self,
        request: Request,
        image: np.ndarray,
        entry: ScanEntry,
        options: ScanSettings,
        recent: list[str],
        run: list[str],
        source: Path | None = None,
        library: str | None = None,
        *,
        unlike: Iterable[str] = (),
    ) -> None:
        """Show a new scan at once. Everything else follows in the background.

        ``run`` gets the captures of all photos that lie on the glass. ``source`` is the file of a
        camera, and ``library`` the id of the base for which it was meant. ``unlike`` has the
        captures of photos that it cannot be.
        """
        self._version = max(time.time_ns(), self._version + 1)  # also if the clock is set back
        scan = Unsaved(
            request.kind,
            image,
            {"capture": uuid4().hex, **entry},
            options.model_dump(),
            str(self.library.folder),
            self._version,
            self.library.usual.known if library is None else library,
            request.folder,
            request.photo,
            request.after,
            request.replaces,
            others=list(request.others),
            unlike=list(unlike),
            source=str(source) if source else None,
        )
        if not self._keep(scan):  # before anything can fail
            if source:  # its file is still where it was
                raise OSError("there is no place for the picture")
            self._warn("not_safe")
        pictures = self.previews.make(image, tuple(entry["dpi"]))
        with self._lock:
            if scan.kind != "note":
                self._noted.pop(scan.place, None)  # the next note belongs to this photo
                run.append(_capture(scan.entry))
                self._last_run[scan.place] = run
            self._unassigned[scan.version] = scan
            self.previews.show(self.pending_path(scan.version), pictures)
            if not self._is_from_here(scan):  # the drive was changed since the upload
                scan.is_old = True
                self._wait_with(scan, None)
                return
            if not scan.after and scan.kind != "auto":
                self._assign_to(scan, scan.photo)
                return
        self._start(self._recognising, self._recognise, scan, recent)

    def pending_path(self, scan: int) -> Path:
        """Stands for a scan that has no name yet."""
        return self.library.folder / f".{scan}"

    def _recognise(self, scan: Unsaved, recent: list[str] | None = None) -> None:
        """Find out which photo a scan belongs to."""
        target = scan.photo
        try:
            if scan.kind == "auto":
                if recent is None:
                    recent = self._recent_photos(scan.place)
                emptied = [name for name in self._emptied if folder_of(name) == scan.place]
                unlike = self._photos_with(scan.unlike, scan.place) if scan.unlike else []
                names = [name for name in dict.fromkeys([*recent, *emptied]) if name not in unlike]
                options = ScanSettings(**scan.options)
                target = self._find_same(scan.image, scan.entry, options, names)
        except (OSError, RequestError) as error:  # nothing can be compared right now
            self._wait_with(scan, error)
            return
        except Exception:
            log.exception("cannot compare a scan with others")
        with self._lock:
            if scan.after:
                if front := self._unassigned.get(scan.after):
                    if not front.part_of:  # it could not be saved itself
                        self._wait_with(scan, None)
                    return
                target = self._assigned.get(scan.after)
            self._assign_to(scan, target)
        if target and scan.kind == "auto" and scan.photo == target:
            self._message("recognised", name=target)

    def _assign_to(self, scan: Unsaved, target: str | None) -> None:
        """Give a scan its number in a photo, without a ``target`` in a new one."""
        try:
            self._find_place(scan, target)
        except (OSError, RequestError) as error:
            self._wait_with(scan, error)
            return
        if pictures := self.previews.shown(self.pending_path(scan.version)):
            self.previews.show(self.library.folder / scan.file, pictures)
        self._reserve(scan)
        self._belongs_to(scan, scan.photo)
        if scan.is_new:  # before the next automatic scan is compared with it
            entry = dict(scan.entry)
            self._start(self._recognising, self._remember, scan.photo, scan.image, entry)
        self._save_soon(scan)

    def _belongs_to(self, scan: Unsaved, photo: str | None) -> None:
        """It is clear now, also for everything that waits for it."""
        self.previews.hide(self.pending_path(scan.version))
        del self._unassigned[scan.version]
        if self._opened and self._opened.capture == _capture(scan.entry):
            self._opened = replace(self._opened, photo=photo, capture=None)
        self._assigned[scan.version] = photo
        while len(self._assigned) > ASSIGNED_KEPT:
            del self._assigned[next(iter(self._assigned))]
        for other in self._unassigned.values():
            if other.after == scan.version:  # also after a crash
                other.photo = photo
                self._keep(other)

    def _is_from_here(self, scan: Unsaved) -> bool:
        """Whether it was made for this base, and not for another drive that was there before."""
        return scan.library in ("", self.library.usual.known)

    def _find_place(self, scan: Unsaved, target: str | None) -> None:
        self._check_open()
        if not self.library.is_folder(scan.place):
            raise FileNotFoundError(2, "The folder is not there", scan.place)
        if not (photo := self._find_begun(scan)):
            photo = self._find_meant(scan, target)
            # The master would only show the new scan, without a way back.
            if photo and scan.kind != "note" and not self._can_get_scans(photo):
                photo = None
        if not photo or photo.extra:
            scan.kind = "photo"
            name = self.library.free_name(self._next_name(scan.place))
            photo, scan.replaces, scan.is_new = Photo(name), None, True
        is_note = scan.kind == "note"
        group = photo.notes if is_note else photo.scans
        scan.photo, scan.others = photo.name, _captures(self._read(photo))
        number, infix = self.library.next_number(group), "note-" if is_note else ""
        suffix = Path(scan.source).suffix if scan.source else self.settings.suffix
        scan.file = f"{scan.photo}-{infix}{number}{suffix}"

    def _find_begun(self, scan: Unsaved) -> Photo | None:
        """The new photo that already got texts or a note before the app has ended."""
        if not (scan.is_new and scan.photo):
            return None
        first = (
            self.library.find_described(scan.photo) if folder_of(scan.photo) == scan.place else None
        )
        for photo in [*([first] if first else []), *self.library.photos(scan.place).values()]:
            with contextlib.suppress(RequestError):
                waiting = self.library.read_sidecar(photo).get("waiting", [])
                if _capture(scan.entry) in [one.get("capture") for one in waiting]:
                    return photo
        return None

    def _find_meant(self, scan: Unsaved, target: str | None) -> Photo | None:
        """The photo that somebody meant, also if it is called differently since."""
        return self._photo_with_captures(scan.place, target, scan.others)

    def _photo_with_captures(
        self, folder: str, target: str | None, others: Collection[str]
    ) -> Photo | None:
        first = self.library.find(target) if target else None
        if not others or (first and not first.scans):  # or it waits for a new one
            return first
        for photo in [*([first] if first else []), *self.library.photos(folder).values()]:
            with contextlib.suppress(RequestError):
                cut_from = {entry.get("cut_from") for entry in self._read(photo).get("scans", [])}
                if {*others} & {*self._captures_of(photo).values(), *cut_from}:
                    return photo
        return None  # there may be another one with its name

    def _reserve(self, scan: Unsaved) -> None:
        """Nobody else gets this number as long as the scan has no file."""
        path = self.library.folder / scan.file
        self.library.unsaved[path] = scan.photo
        self._unsaved[path] = scan
        self._keep(scan)  # now with its place

    def _save_soon(self, scan: Unsaved) -> None:
        self._start(self._notes if scan.kind == "note" else self._saving, self._save, scan)

    def _wait_with(self, scan: Unsaved, error: Exception | None) -> None:
        """A scan cannot be saved at the moment. It stays on this computer until it can be."""
        if scan.part_of:  # that is no scan, and only what was entered for it waits
            log.warning("cannot give back a part of a scan yet: %s", error)
            scan.is_late = True
            return
        log.warning("cannot save a scan yet: %s", error or "it waits for another one")
        is_safe = scan.is_kept or self._keep(scan)
        scan.is_late = True
        if isinstance(error, WrongFolder):
            self.look_at_library()
        if scan.is_told and is_safe:
            return
        scan.is_told = is_safe  # it is told again as long as there is any danger
        if not is_safe:
            self._warn("not_safe")
        elif not self._is_from_here(scan):
            self._warn("scan_elsewhere")
        elif self._is_gone(scan.place):
            self._warn("scan_waits", folder=scan.place)
        elif isinstance(error, RequestError):
            self._tell(error)
        elif self.library.is_full(scan.image.nbytes):
            self._warn("scan_needs_space")
        else:
            self._warn("not_saved")

    def _is_gone(self, folder: str) -> bool:
        """Only this one, everything else is there."""
        with contextlib.suppress(OSError):  # the drive cannot tell
            is_there = self.library.is_folder(folder)
            return not is_there and not self.wrong and self.library.is_reachable()
        return False

    def _keep_trying(self) -> None:
        while not self._has_ended.wait(RETRY_SECONDS):
            is_open = self.is_open and self.library.changes.is_settled
            scans = [*self._unassigned.values(), *self._unsaved.values()]
            is_noted = all(scan.is_noted for scan in scans)
            is_left = self._halted or self._shelf.left or changes.litter
            is_left = is_left or self.imports.has_late
            if self._late() or self._late_parts() or is_left or not (is_open and is_noted):
                try:
                    self.try_again()
                except OSError as error:
                    log.info("the folder is still away: %s", error)
                except Exception:
                    log.exception("cannot save what is left")

    def try_again(self) -> None:
        """Save what could not be saved, now that the folder may be there again."""
        self.look_at_library()
        with self._lock:
            for scan in [*self._unassigned.values(), *self._unsaved.values()]:
                if not scan.is_noted:
                    self._keep(scan)
            self._end_warnings()
            self._shelf.tidy()
            self._check_open()
            self.imports.resume()
            self.library.changes.settle()
            for path in list(changes.litter):
                forget_staging(path)
            for part in self._late_parts():
                self._give_back(part)
            late = self._late()
            here = [scan for scan in late if self._is_from_here(scan)]
            if gone := {scan.place for scan in here if self._is_gone(scan.place)}:
                if all(scan.place in gone for scan in here):  # it will not be saved by itself
                    over = HERE - {"scan_waits"}
                    self._troubles = [one for one in self._troubles if one["key"] not in over]
                for folder in sorted(gone):
                    self._warn("scan_waits", folder=folder)
            for scan in late:
                if scan not in here:  # it waits until its drive is there again
                    self._set_free(scan)
                    self._warn("scan_elsewhere")
                    continue
                if not self.library.is_folder(scan.place):
                    continue
                scan.is_late = False
                if scan.is_old:
                    try:
                        self._resume_scan(scan)
                    except Exception as error:
                        self._wait_with(scan, error)
                elif scan.version not in self._unassigned:
                    self._save_soon(scan)
                else:
                    self._start(self._recognising, self._recognise, scan)
            self._end_warnings()
            ready = {name for name in self._halted if self.library.is_folder(folder_of(name))}
            self._halted -= ready
        for name in ready:
            self._ask_rebuild(name)

    def save_here(self, gone: str | None, folder: str) -> None:
        """Scans that wait for a folder that is gone go to another one, as photos of their own.

        Without ``gone`` these are the scans that wait for another drive.
        """
        with self._lock:
            if not self.library.is_folder(folder):
                raise RequestError("folder_gone", folder=folder)
            for scan in self._late():
                if gone is None and self._is_from_here(scan):
                    continue
                if gone is not None and (scan.place != gone or not self._is_gone(gone)):
                    continue
                self._set_free(scan)
                # Those that belong to the same photo find each other by their captures.
                scan.place, scan.photo, scan.file, scan.is_told = folder, None, None, False
                scan.library, scan.is_old = self.library.usual.known, False
                self._keep(scan)
        self.try_again()

    def _set_free(self, scan: Unsaved) -> None:
        """It has no place in a photo any more. The next look at it is like after a restart."""
        if scan.version in self._unassigned:
            return
        path, pending = self.library.folder / scan.file, self.pending_path(scan.version)
        if pictures := self.previews.shown(path):
            self.previews.show(pending, pictures)
        self.previews.hide(path)
        self._free(scan)
        self._unassigned[scan.version], scan.is_old = scan, True

    def _keep(self, scan: Unsaved) -> bool:
        """Put it on the disk of the computer. Without that it stays in the memory."""
        if not scan.is_kept:
            self._copies.make_way(scan.image.nbytes)
        try:
            self._shelf.put(scan)
        except OSError as error:
            log.error("cannot keep a scan: %s", error)
        return scan.is_kept

    def _save(self, scan: Unsaved) -> None:
        """Give a scan its file, and enter it into the sidecar at the same moment."""
        path = self.library.folder / scan.file
        try:
            if scan.is_unsure and (photo := self._was_saved(scan)):

                def finish() -> None:
                    self._ask_rebuild(photo)
            else:
                finish = self._save_note(scan) if scan.kind == "note" else self._save_scan(scan)
        except Exception as error:
            if not isinstance(error, OSError | RequestError):
                log.exception("cannot save %s", scan.file)
            scan.is_unsure = scan.is_unsure or isinstance(error, Unsettled)
            self._wait_with(scan, error)
            return
        self._shelf.remove(scan)
        self.previews.hide(path)
        self._end_warnings()
        finish()

    def _was_saved(self, scan: Unsaved) -> str | None:
        """The answer was lost the last time, so look for it before it is saved twice."""
        with self._lock:
            self.library.changes.settle()
            if photo := self._find_saved(scan):
                self._free(scan)
            scan.is_unsure = False
            return photo

    def _free(self, scan: Unsaved) -> None:
        """It has a file now."""
        path = self.library.folder / scan.file
        self.library.unsaved.pop(path, None)
        self._unsaved.pop(path, None)

    def _save_scan(self, scan: Unsaved) -> Callable[[], None]:
        path, entry, name = self.library.folder / scan.file, scan.entry, scan.photo
        pictures, turn = self.previews.shown(path), entry.get("upright", 0)
        if scan.source:
            pictures = pictures or self.previews.make(scan.image, None)
            temporary = self._prepare_original(path, scan, pictures)
        else:
            image = images.to_bits(scan.image, entry["depth"])
            dpi = tuple(entry["dpi"])
            if turn:  # otherwise its file would be written again for the master
                entry = {key: value for key, value in entry.items() if key != "upright"}
                entry["turn"] = turn
                pictures = self.previews.make(scan.image, dpi, -turn // 90)
                image = np.rot90(image, -turn // 90)
                if turn % 180:
                    dpi, entry["size_mm"] = dpi[::-1], entry["size_mm"][::-1]
            temporary = self._prepare_file(path, image, dpi, pictures, is_raw=True)
        with self._lock, self._staged([temporary]):
            photo = self.library.photo(name)
            sidecar = self.library.read_sidecar(photo)
            captures = {capture: path for path, capture in self._captures_of(photo).items()}
            replaced = captures.get(scan.replaces)  # not another one if this is gone
            if replaced in self._unsaved:
                replaced = None
            with self._change(masters=[name]) as change:
                key, place = None, self._free_place(path)
                if replaced:
                    key = self._scan_to_trash(change, photo, sidecar, replaced, with_master=False)
                    if not change.is_there(replaced.with_suffix(path.suffix)):
                        place = replaced.with_suffix(path.suffix)
                change.add(temporary, place)
                sidecar.setdefault("scans", []).append({"file": place.name, **entry})
                if not scan.is_new:
                    how = "by_hand" if scan.kind == "scan" else "recognised"
                    sidecar["scans"][-1]["added"] = how
                if scan.is_new:
                    options = {
                        "cut_border": scan.options["cut_border"],
                        "detect_turn": scan.options["turn"],
                        "remove_streaks": scan.options["remove_streaks"],
                        "even_light": scan.options["even_light"],
                    }
                    sidecar["master"] = options | sidecar.get("master", {})
                _enter_texts(sidecar, scan)
                self._put_sidecar(change, photo, sidecar, is_by_app=not (replaced or scan.texts))
            self._free(scan)
            if key:
                self._before[name] = None
                self._deletions.setdefault(name, []).append(key)
            if place != path:
                with contextlib.suppress(OSError):
                    self.previews.moved(path, place)
            self._changes[name] += 1  # a master that is being made is not right any more
            self._copies.settle(temporary, place, _capture(entry))
        return lambda: self._ask_rebuild(name)

    @contextlib.contextmanager
    def _staged(self, files: list[Path]) -> Iterator[None]:
        """New files that nobody has if they do not get their places."""
        try:
            yield
        except Unsettled:  # nobody knows yet where they are
            self._copies.forget(*files)
            raise
        except Exception:
            for file in files:
                forget_staging(file)
            self._copies.forget(*files)
            raise

    def _free_place(self, path: Path) -> Path:
        """Where a new file goes, usually to the place that was reserved for it.

        Another program may have put something there since.
        """
        others = [other for other in [*path.parent.iterdir(), *self._unsaved] if other != path]
        taken = {other.stem.casefold() for other in others}
        if os.path.lexists(path):
            taken.add(path.stem.casefold())
        start, number = path.stem.rpartition("-")[0], _number(path.name)
        while f"{start}-{number}".casefold() in taken:
            number = self.library.next_number([number])
        return path.with_name(f"{start}-{number}{path.suffix}")

    def _save_note(self, scan: Unsaved) -> Callable[[], None]:
        options, entry = ScanSettings(**scan.options), scan.entry
        prepared = self._prepare(scan.image, entry, options.remove_streaks, options.even_light)
        geometry = self._edges_of(scan.file, prepared, options.cut_border)
        result, dpi = processing.build_master([prepared], [None], geometry)
        turn = 0
        if options.turn:
            turn, confidence = orientation.detect(images.to_float(result))
            turn = turn if confidence >= orientation.SURE else 0
            result = np.rot90(result, -turn // 90)
        path = self.library.folder / scan.file
        if scan.source:  # its file stays as it is
            entry = camera.cropped(entry, geometry) | ({"turn": turn} if turn else {})
            pictures = self.previews.make(np.rot90(result, turn // 90), None)
            temporary = self._prepare_original(path, scan, pictures)
        else:
            image = images.to_bits(result, entry["depth"])
            temporary = self._prepare_file(path, image, (dpi, dpi))
            applied = ("position_mm", "matrix")
            entry = {k: v for k, v in entry.items() if k not in applied} | {"dpi": [dpi, dpi]}
        with self._lock, self._staged([temporary]):
            photo, place = self.library.photo(scan.photo), self._free_place(path)
            sidecar = self.library.read_sidecar(photo)
            sidecar.setdefault("note_scans", []).append({"file": place.name, **entry})
            with self._change() as change:
                change.add(temporary, place)
                self._put_sidecar(change, photo, sidecar, is_by_app=True)
            self._free(scan)
            mark = uuid4().hex  # it is followed until it is read, also if it gets another name
            self._being_read[mark] = place, _capture(entry)
        return lambda: self._backs.add(mark, result, dpi)

    def _resume(self) -> None:
        """Go on with the scans that have no file yet."""
        known = {*self._unassigned} | {scan.version for scan in self._unsaved.values()}
        # All numbers are reserved before anything new can get one of them.
        for scan in list(self._shelf.scans(str(self.library.folder))):
            if scan.version in known or scan.version in self._shelf.left:
                continue
            try:
                pictures = self.previews.make(scan.image, tuple(scan.entry["dpi"]))
                self.previews.show(self.pending_path(scan.version), pictures)
                self._unassigned[scan.version], scan.is_old = scan, True
                self._resume_scan(scan)
            except Exception as error:  # the others can still be saved
                self._wait_with(scan, error)
        if self._shelf.broken:
            self._shelf.broken.clear()
            if "interrupted" not in [trouble["key"] for trouble in self._troubles]:
                self._warn("scan_broken")  # the other one says the same
        self._end_warnings()

    def _resume_scan(self, scan: Unsaved) -> None:
        if scan.part_of:
            self._give_back(scan)
            return
        self._check_open()
        if not self._is_from_here(scan):
            raise RequestError("scan_elsewhere")
        if not self.library.is_folder(scan.place):
            raise FileNotFoundError(2, "The folder is not there", scan.place)
        if photo := self._find_saved(scan):  # the app has ended right after that
            del self._unassigned[scan.version]
            self.previews.hide(self.pending_path(scan.version))
            self._assigned[scan.version] = photo
            self._shelf.remove(scan)
            return
        scan.is_old = False
        if not scan.photo and (scan.after or scan.kind == "auto"):
            self._start(self._recognising, self._recognise, scan)
        else:
            self._assign_to(scan, None if scan.is_new else scan.photo)

    def _find_saved(self, scan: Unsaved) -> str | None:
        """The photo that has this scan already."""
        for photo in self.library.photos(scan.place).values():
            try:
                sidecar = self.library.read_sidecar(photo)
            except RequestError:
                continue
            for entry in [*sidecar.get("scans", []), *sidecar.get("note_scans", [])]:
                path = self.library.path(photo.name, entry["file"])
                if _capture(entry) == _capture(scan.entry) and is_there(path):
                    return photo.name
        return None

    def _resume_masters(self) -> None:
        try:
            photos = self.library.photos(self.destination)
            without = [name for name, photo in photos.items() if not photo.master]
            for name in dict.fromkeys([*self._unfinished, *without]):
                self._ask_rebuild(name)
        except OSError as error:
            log.warning("cannot look for unfinished masters yet: %s", error)
            self._halted |= self._unfinished

    # --- Dates from the backs of photos ------------------------------------------------

    def _on_back(self, mark: object, reading: Reading) -> None:
        """The text on a note was read. The photo may have changed since it was scanned."""
        with self._lock:
            path, capture = self._being_read.pop(mark, (None, None))
            self.emit_photos()  # it is not being read any more
            if not path or ".trash" in self._parts(path):
                return
            if not (reading.dates or reading.text):
                self._message("nothing_read", file=self.library.name(path))
                return
            folder = self.library.name(path.parent)
            photos = self.library.photos("" if folder == "." else folder)
            photo = next((one for one in photos.values() if path in one.notes.values()), None)
            if not photo or path in self._unsaved:
                return  # it was deleted
            sidecar = self.library.read_sidecar(photo)
            before = _texts(sidecar)
            self._enter_waiting(photo, sidecar)
            entries = sidecar.get("note_scans", [])
            entry = next((one for one in entries if one["file"] == path.name), None)
            if not entry or _capture(entry) != capture:
                return  # another program has put another one there
            if reading.dates:
                entry["dates"] = reading.dates
            if reading.text:
                entry["text"] = reading.text
            day = reading.dates[0] if reading.dates else None
            # Other notes may tell something else.
            is_only = _suggested(sidecar) == [day] and not sidecar.get("taken")
            key = None
            if reading.sure and is_only:
                sidecar.update(taken=day, stamped=day)
                key = f"date-{uuid4().hex}"
                self._entered[key] = photo.name, day
            self._save_texts([(photo, sidecar, before)], is_by_app=True)
        if key:
            self._message("date_entered", key, name=photo.name, date=day)
        self.emit_photos()

    @_alone
    def dismiss_text(self, name: str, file: str) -> None:
        """Do not suggest the text of a note any more."""
        photo = self._photo(name, describing=True)
        sidecar = self.library.read_sidecar(photo)
        for entry in sidecar.get("note_scans", []):
            if entry["file"] == file and "text" in entry:
                entry["known_text"] = entry.pop("text")
        self._write([(photo, sidecar)])
        self.emit_photos()

    @_alone
    def dismiss_date(self, name: str, day: str) -> None:
        """Do not suggest this date again."""
        photo = self._photo(name, describing=True)
        sidecar = self.library.read_sidecar(photo)
        sidecar["dismissed"] = [*sidecar.get("dismissed", []), day]
        self._write([(photo, sidecar)])
        self.emit_photos()

    @_alone
    def _take_back_date(self, key: str) -> None:
        """Undo a date from a stamp. It is not suggested again."""
        name, day = self._entered.pop(key)
        photo = self._photo(name, describing=True)
        sidecar = self.library.read_sidecar(photo)
        if not sidecar.get("stamped") == sidecar.get("taken") == day:
            raise RequestError("cannot_undo")
        before = _texts(sidecar)
        _set_taken(sidecar, "")
        sidecar["dismissed"] = [*sidecar.get("dismissed", []), day]
        self._enter_waiting(photo, sidecar)
        self._save_texts([(photo, sidecar, before)])
        self._message("undone")
        self.emit_photos()

    @staticmethod
    def _edges_of(name: str, scan: Scan, cut_border: bool) -> Geometry:
        """Straighten a photo and find its edges, on the glass or on a table. They are logged."""
        is_photographed = isinstance(scan, camera.Photographed)
        found = (camera if is_photographed else processing).find_geometry(scan, cut_border)
        doubt = "unsure" if found.is_unsure else "sure"
        log.info("edges of %s: %s, angle %.2f, %s", name, found.edges, found.angle, doubt)
        return found

    def _read_scan(self, path: Path, entry: ScanEntry | None) -> np.ndarray:
        """A scan as it is shown."""
        image = self._copies.read(path, _capture({"file": path.name, **(entry or {})}))
        return camera.shown(image, entry) if entry and "view" in entry else image

    def picture(self, path: Path, *, is_turned: bool = True) -> np.ndarray:
        """Any file as it is shown. Without ``is_turned`` that of a camera is as it lay there."""
        entry, is_raw = self._entry_of(path)
        if entry and not is_turned:
            entry = {**entry, "turn": 0}
        if is_raw:
            return self._read_scan(path, entry)
        image = images.read(path)
        return camera.shown(image, entry) if entry and "view" in entry else image

    def _entry_of(self, path: Path) -> tuple[ScanEntry | None, bool]:
        """What the sidecar says about a scan or note, and whether it is a scan."""
        folder = self.library.trash.folder_of(path)
        for data in filter(None, self.library.look(folder).sidecars.values()):
            for key in ("scans", "note_scans"):
                for entry in data.get(key, []):
                    if entry["file"] == path.name:
                        return entry, key == "scans"
        return None, False

    def _prepare(self, image: np.ndarray, entry: dict, streaks: bool, light: bool) -> Scan:
        if "view" in entry:
            return camera.scan_of(image, entry, light)
        scan = Scan(image, tuple(entry["dpi"]), *entry.get("position_mm", (0, 0)))
        scanner = entry.get("scanner") or (self.profile and self.profile.id)
        if light and scanner and (measured := load_light(scanner)):
            scan.light = measured[0]
        if streaks:
            scan.measure_streaks()
            if scan.streaks is None and entry.get("streaks"):
                scan.unpack_streaks(entry["streaks"])
        if entry.get("matrix") and scan.channels == 3:
            scan.matrix = np.float32(entry["matrix"]).reshape(3, 3)
        return scan

    def _load_scan(self, path: Path, entry: ScanEntry | None, master: MasterEntry) -> Scan:
        """A scan as it lay on the glass."""
        entry = entry or {"dpi": self._dpi_of(path)}
        return self._prepare(
            images.turned(self._read_scan(path, entry), entry.get("turn", 0) // 90),
            entry,
            master.get("remove_streaks", True),
            master.get("even_light", True),
        )

    def _align(self, first: tuple[Path, Scan], other: tuple[Path, Scan]) -> Alignment | None:
        """Alignment of two scans, None if they show different photos."""
        key = tuple((path, path.stat().st_mtime_ns) for path, _ in (first, other))
        with contextlib.suppress(KeyError):
            return self._alignments[key]
        alignment = None
        try:
            alignment = processing.align(first[1], other[1])
        except processing.NoMatchError as error:
            log.info("%s does not match %s: %s", other[0].name, first[0].name, error)
        self._alignments[key] = alignment
        return alignment

    def _combine(
        self,
        name: str,
        sidecar: Sidecar,
        new: New | None = None,
        check: Callable[[], None] = lambda: None,
    ) -> Combined:
        """Combine the scans of a photo. Only one of them is in the memory at a time.

        With ``new`` the scans are turned upright, it gets their new files.
        """
        without: list[str] = []  # scans that show something else
        while True:
            attempt = copy.deepcopy(sidecar)  # nothing of an attempt that fails may stay
            if new:
                self._copies.forget(*new.files.values())
                new.forget()
            combined = self._combine_others(name, attempt, new, check, without)
            if isinstance(combined, Combined):
                master = sidecar.setdefault("master", {})
                master.clear()
                master.update(attempt.pop("master"))
                sidecar.update(attempt)
                return combined
            without.append(combined)

    def _combine_others(
        self,
        name: str,
        sidecar: Sidecar,
        new: New | None,
        check: Callable[[], None],
        without: list[str],
    ) -> Combined | str:
        """Leaves out the scans in ``without``. Returns the name of another one that has to be."""
        master = sidecar.setdefault("master", {})
        paths = list(self.library.saved_scans(name).values())
        entries = dict(zip(paths, self._entries(sidecar, paths), strict=True))
        used = [path for path in paths if path.name not in without]
        common = processing.plan([self._kind(path, entries[path]) for path in used])
        layers, angles, first = [], {}, None
        for path in used:
            entry = entries[path]
            if new:
                new.reads[path] = size_and_time(path)
            scan = self._load_scan(path, entry, master)
            check()
            small, alignment = processing.shrunk(scan), None
            if not first:
                first, frame = (path, small), (scan.width, scan.height)
                automatic, geometry = self._crop_for(name, path, scan, small, entry, master)
            elif not (alignment := self._align(first, (path, small))) or (
                entry.get("added") == "by_hand" and not self._is_same(first[1], geometry, small)
            ):
                # Without ``new`` this was told already. By hand it becomes a photo of its own.
                if new and entry.get("added") != "by_hand":
                    self._message("scan_does_not_match", file=self.library.name(path))
                return path.name
            check()
            layers.append(processing.make_layer(scan, frame, geometry, alignment, common))
            if "turn" not in master:
                self._find_turn(master, layers[0], common)
            angles[path.name] = alignment.angle if alignment else 0.0
            if new:
                lay = angles[path.name] - geometry.angle - master["turn"]
                entry["angle_on_glass"] = round(lay % 360, 1)
                self._put_upright(path, scan, entry, new)
            size = [round(scan.width, 1), round(scan.height, 1)]
            entry["size_mm"] = size[::-1] if entry.get("turn", 0) % 180 else size
            del scan
            check()
        for path in paths:
            entries[path]["used"] = path.name in angles
        picture = processing.combine(layers, common.dpi, common.matrix)
        return Combined(picture, common.dpi, geometry, automatic, list(angles))

    def _crop_for(
        self,
        name: str,
        path: Path,
        scan: Scan,
        small: Scan,
        entry: ScanEntry,
        master: MasterEntry,
    ) -> tuple[Automatic, Geometry]:
        """The crop that the app has found in the first scan, and the one that the master gets."""
        cut_border = master.get("cut_border", True)
        if _has_crop_of(master, entry, size_and_time(path)[0]):
            crop: Automatic = {"angle": master["angle"], "crop_mm": master["crop_mm"]}
            automatic, geometry = master.get("automatic", crop), _geometry(crop)
        else:
            # A part lies as the whole scan did, so it stays turned the same way. Only the crop of
            # somebody has to be found in it.
            is_part = _capture(entry) in master.get("first", {}).get("parts", [])
            if is_part and not master.get("edited"):
                del master["first"]
            else:
                self._hand_on(master, (path, small))
            found = self._edges_of(name, scan, cut_border)
            automatic = _rounded(found)
            geometry = _geometry(master if master.get("edited") else automatic)
            if not master.get("edited") and master.get("automatic") != automatic:
                master["check_crop"] = found.is_unsure  # otherwise it may be confirmed
            if found.is_whole:
                entry.pop("cut_off", None)
        has_capture = "capture" in entry or "scanned" in entry
        known = {"capture": _capture(entry)} if has_capture else {}
        master["cropped"] = {**known, "cut_border": cut_border}
        return automatic, geometry

    @staticmethod
    def _is_same(first: Scan, geometry: Geometry, other: Scan) -> bool:
        """Whether two scans show the same photo, not only one from the same place."""
        picture, dpi = processing.build_master([first], [None], geometry)
        known = Scan(images.to_bits(picture, 8), (dpi, dpi), has_size=first.has_size)
        try:
            alignment = processing.align(known, other)
        except processing.NoMatchError:
            return False
        return processing.similarity(known, other, alignment) >= processing.SAME_PHOTO

    @staticmethod
    def _kind(path: Path, entry: ScanEntry) -> tuple[tuple[int, int], int, np.ndarray | None]:
        """Resolution, channels and matrix of a scan without reading it."""
        shape = images.read_shape(path)
        channels = min(shape[2], 3) if len(shape) == 4 else 1
        matrix = entry.get("matrix") if channels == 3 else None
        matrix = np.float32(matrix).reshape(3, 3) if matrix else None
        return tuple(entry["dpi"]), channels, matrix

    @staticmethod
    def _find_turn(master: MasterEntry, layer: np.ndarray, common: processing.Plan) -> None:
        turn, confidence = 0, 1.0
        if master.get("detect_turn", True):
            scale = min(1, 1000 / max(layer.shape[:2]))
            size = round(layer.shape[1] * scale), round(layer.shape[0] * scale)
            small = processing.combine([images.resize(layer, *size)], common.dpi, common.matrix)
            turn, confidence = orientation.detect(images.to_float(small))
        master.update(turn=turn, check_turn=confidence < orientation.SURE)

    def _ask_rebuild(self, name: str) -> None:
        """The scans or the settings of a photo have changed, so its master has to follow.

        It is made once for all changes until then, or not at all if they cancel each other out.
        """
        with self._lock:
            self._changes[name] += 1
            self._halted.discard(name)
            try:
                self._plan_rebuild(name)
            except OSError as error:  # it is tried again when the folder can be read
                log.warning("cannot begin the master of %s yet: %s", name, error)
                self._halted.add(name)
            except Exception as error:  # nothing is waiting then
                log.warning("cannot begin the master of %s: %s", name, error)
                self._halted.add(name)
                self._tell_once(name, RequestError("job_failed"))
        self._emit_all()

    def _check_album(self, name: str) -> None:
        """No scans in an album that is away does not mean that there are none."""
        if not self.library.is_folder(folder_of(name)):
            raise FileNotFoundError(2, "The folder is not there", folder_of(name))

    def _plan_rebuild(self, name: str) -> None:
        self._check_open()
        photo, before = self.library.photo(name), self._before.get(name)
        if before and photo.master and _same(before, self.library.read_sidecar(photo)):
            self._made[name] = self._changes[name]
            del self._before[name]
            if name not in self._waiting:
                self._is_made(name)
        elif name in self._waiting:
            return
        elif scans := self.library.saved(photo.scans):
            self._note_unfinished(name)
            need, most = self._memory_for(scans.values()), all_memory()
            if need < most:
                self._waiting.add(name)
                self._too_large.discard(name)
                self._masters.add(name, need)
            else:
                self._too_large.add(name)  # until the app gets more
                gigabytes = {"need": math.ceil(need / 1e9), "most": math.floor(most / 1e9)}
                self._warn("too_large", name=name, **gigabytes)
        elif name in self._unfinished:
            self._check_album(name)
            self._is_made(name)  # there is nothing to make it from

    @staticmethod
    def _memory_for(scans: Iterable[Path]) -> int:
        """Bytes for the master of these scans, measured with photos of different sizes."""
        scans = list(scans)
        shapes, resolutions = at_once(images.read_shape, scans), at_once(images.read_dpi, scans)
        sizes, pixels = [], []
        for shape, dpi in zip(shapes, resolutions, strict=True):
            sizes.append(math.prod(shape))
            pixels.append(_compared_pixels(shape, dpi or (300, 300)))
        need = SCAN_FACTOR * max(sizes) + sum(sizes) / 2 + MEMORY_MORE
        if len(sizes) > 1:
            compared = COMPARED_FACTOR * max(sizes) + COMPARED_BYTES * max(pixels) + COMPARED_MORE
            # The layers of the scans before wait meanwhile, with 16 bits.
            need = max(need, compared + sum(sorted(sizes)[:-2]))
        return round(need)

    def _make(self, name: str) -> None:
        """A job for the threads that make the masters."""
        self.emit_photos()  # it does not wait any more
        with self._told_if_failing(name), processing.on_cores(self._free_cores):
            if name in self._separations:
                if self._separations[name].parts:  # or its master waits for that
                    self._separate(name)
            elif name in self._detections:
                self._detect_again(name, self._detections[name])
            else:
                self._rebuild(name)
        self._emit_all()

    @contextlib.contextmanager
    def _told_if_failing(self, name: str) -> Iterator[None]:
        try:
            yield
        except RequestError as error:
            self._tell_once(name, error)
        except Exception as error:
            log.exception("cannot make the master of %s", name)
            is_full = isinstance(error, OSError) and self.library.is_full()
            self._tell_once(name, RequestError("drive_full" if is_full else "job_failed"))

    def _free_cores(self) -> int:
        """Processors for somebody who waits. A scan has to go on evenly."""
        if self._status["phase"] != "idle":
            return 1
        more = (free_memory() - CORE_MEMORY) // CORE_MEMORY
        return max(1, min(CORES // max(1, self._masters.running), 1 + more))

    def _tell_once(self, name: str, error: RequestError) -> None:
        """What has failed is tried again and again, but nobody wants to read it every time."""
        if name not in self._told:
            message = {"key": error.key, "params": error.params, "undo": None}
            self.emit({"type": "message", **message, "photo": name})
        if name in self._halted:
            self._told.add(name)

    def _is_made(self, name: str) -> None:
        self._waiting.discard(name)
        self._drafts.shown.pop(name, None)
        self._unfinished.discard(name)
        self._told.discard(name)
        try:
            self.library.keep_unfinished(self._unfinished)
        except OSError as error:  # it is only made once more
            log.warning("cannot note that the master of %s is finished: %s", name, error)

    def _note_unfinished(self, *names: str) -> None:
        """Before their files change, so the masters follow also after a crash."""
        if not self._unfinished.issuperset(names):
            self.library.keep_unfinished(self._unfinished.union(names))
            self._unfinished.update(names)

    def _rebuild(self, name: str) -> None:
        """Make the master from all scans of a photo, again if they change meanwhile."""
        while True:
            change, new = self._changes[name], New()

            def check(change: int = change) -> None:
                if self._changes[name] != change:
                    raise _Changed

            try:
                with self._lock:
                    check()
                    self._check_open()
                    photo = self.library.photo(name)
                    if self._made[name] != change and not self.library.saved(photo.scans):
                        self._check_album(name)
                        self._made[name] = change  # there is nothing to make it from
                    if self._made[name] == change:
                        self._is_made(name)
                        return
                    if self._has_only_master(photo):  # it is the best that there is
                        self._is_made(name)
                        self._message("raws_gone", name=name)
                        return
                save = self._make_master(name, new, check)
                with self._lock:
                    check()
                    judge = save()
                    self._made[name] = change
                    self._before.pop(name, None)
                    self._is_made(name)
                    # If this is not possible, the scans stay where they are.
                    with contextlib.suppress(OSError, RequestError):
                        judge()
                return
            except Exception as error:
                self._copies.forget(*new.files.values())
                if not isinstance(error, Unsettled):  # nobody knows yet where they are
                    new.forget()
                self._plains.forget(new.plain)
                with self._lock:
                    if self._changes[name] == change:
                        self._waiting.discard(name)
                        if isinstance(error, OSError | RequestError):
                            self._halted.add(name)
                        raise
                log.info("the scans of %s have changed: %r", name, error)

    def _make_master(
        self, name: str, new: New, check: Callable[[], None]
    ) -> Callable[[], Callable[[], None]]:
        """Write the new files next to their places. Returns what puts them there.

        This returns what is to do after it, because of the scans that are new.

        ``new`` gets the new files. ``check`` stops everything if it is in vain.
        """
        photo = self.library.photo(name)
        self._check_files(photo)
        sidecar = self.library.read_sidecar(photo)
        master = sidecar.setdefault("master", {})
        master.pop("empty", None)
        combined = self._combine(name, sidecar, new, check)
        dpi, geometry, automatic = combined.dpi, combined.geometry, combined.automatic
        result = np.rot90(combined.picture, -master["turn"] // 90)

        depth = self._depth(sidecar)
        plain = Plain(images.to_bits(result, depth))
        if not sidecar.get("done"):
            new.plain = self._plains.prepare(plain)
        if look := master.get("freshen"):
            master["freshen"] = plain.fitted(look)
            result = plain.apply(result, master["freshen"])
        master_path = self.library.folder / f"{name}{self.settings.suffix}"
        image = images.to_bits(result, depth)
        first = next(one for one in sidecar["scans"] if one["file"] == combined.used[0])
        has_size = not first.get("no_size")
        own_dpi = (dpi, dpi) if has_size else None  # nobody may take a guess for the real one
        new.files[master_path] = self._prepare_file(master_path, image, own_dpi)
        digest = images.digest(new.files[master_path])  # reads all of it, so without the lock
        master.pop("no_size", None)
        if not has_size:
            master["no_size"] = True
        check()

        master.update(
            combined_from=combined.used,
            dpi=dpi,
            size_mm=[round(v / dpi * MM_PER_INCH, 1) for v in (result.shape[1], result.shape[0])],
            depth=depth,
            color="gray" if result.shape[2] == 1 else "color",
            **_rounded(geometry),
            automatic=automatic,
        )

        def save() -> Callable[[], None]:
            # Everything else may have changed since, and new scans may have come.
            before = self.library.photo(name)
            self._check_files(before)
            if any(size_and_time(path) != file for path, file in new.reads.items()):
                self._changes[name] += 1  # another program has written a scan meanwhile
                raise _Changed
            now = self.library.read_sidecar(before)
            if before.master and _lacks_raws(before, now):  # somebody has just taken one away
                self._changes[name] += 1
                raise _Changed
            used = {entry["file"] for entry in sidecar["scans"]}
            more = [entry for entry in now.get("scans", []) if entry["file"] not in used]
            added = {entry["file"]: entry.pop("added", None) for entry in sidecar["scans"]}
            for entry in sidecar["scans"]:
                entry.pop("upright", None)
            # Files of others may tell more than their picture.
            scanned = {entry["file"] for entry in sidecar["scans"] if "scanned" in entry}
            infos = {place: size_and_time(temporary) for place, temporary in new.files.items()}
            for path, file in new.reads.items():
                for entry in sidecar["scans"]:
                    if entry["file"] == path.name:
                        entry["written"] = list(infos.get(path, file))
            old = before.master and self._key_of(before, now)
            try:
                with self._change() as change:
                    for path, file in new.reads.items():
                        change.expect(path, file)
                    if before.master:
                        self._discard_master(change, before, now)
                    for place, temporary in new.files.items():
                        if place in new.proven:  # the same picture, only turned
                            change.retire(place)
                        elif place in new.reads:
                            change.discard(place, is_version=place.name in scanned)
                        change.add(temporary, place)
                    now |= {"master": master, "scans": [*sidecar["scans"], *more]}
                    now |= {"master_file": list(infos[master_path]), "master_digest": digest}
                    names = before.sidecar, master_path.name
                    self.library.put_sidecar(change, name, now, *names, is_by_app=True)
                    for key in self._deletions.get(name, []):
                        self._note_master(change, key, name, master, infos)
            except RequestError as error:
                if error.key != "changed_meanwhile":
                    raise
                self._changes[name] += 1
                raise _Changed from error
            self._deletions.pop(name, None)
            for entry in sidecar["scans"]:
                place = self.library.path(name, entry["file"])
                if temporary := new.files.get(place):  # it was turned
                    self._copies.settle(temporary, place, _capture(entry))
            made = replace(before, master=master_path)
            sizes = {path: infos.get(path, file)[0] for path, file in new.reads.items()}
            info = size_and_time(master_path)
            key = _plain_key(made, now, info, lambda path: sizes.get(path) or _size(path))
            self._plains.remember(key, plain)
            if old and not self._plains.drop(old):  # the crop may have changed before
                self._tidy_plains_later()
            if now.get("done"):  # since it was begun
                self._plains.forget(new.plain)
            else:
                self._plains.place(new.plain, key)
            self._emptied.pop(name, None)
            return lambda: self._judge(name, sidecar, added)

        return save

    @staticmethod
    def _discard_master(change: Change, photo: Photo, sidecar: Sidecar) -> None:
        """Another one takes its place. One from somebody else is shown, they may have no copy."""
        file = size_and_time(photo.master)
        if _can_be_made_again(photo, sidecar):
            change.retire(photo.master)
        else:
            change.discard(photo.master, is_version=_is_own(photo.master, sidecar))
        change.expect(photo.master, file)

    def _note_master(
        self,
        change: Change,
        key: str,
        name: str,
        master: MasterEntry,
        infos: dict[Path, tuple[int, int]],
    ) -> None:
        """Tell a deletion how a photo looks after it, so undoing it finds this later."""
        try:
            details = self.library.trash.details(key)
        except OSError:  # it was undone
            return
        after = details.get("masters_after", {}) | {title_of(name): master}
        parts = details.get("parts", [])
        for part in parts:  # their files may have been turned
            info = infos.get(self.library.path(name, part["file"]))
            if info and part["photo"] == title_of(name):
                part["known"] = list(info)
        more = {"parts": parts} if parts else {}
        self.library.trash.add(change, key, {"masters_after": after, **more})

    def _hand_on(self, master: MasterEntry, first: tuple[Path, Scan]) -> None:
        """Rotation and crop refer to a scan that is gone, so make them refer to the first one."""
        reference = master.pop("first", None)
        if not reference:
            return
        path = self._path_of_first(first[0].parent, reference["file"])
        alignment = None
        if path:
            gone = processing.shrunk(self._load_scan(path, reference["entry"], master))
            alignment = self._align((path, gone), first)
        if not alignment:
            for key in ("turn", "edited"):
                master.pop(key, None)
            return
        geometry = Geometry(master["angle"], tuple(master["crop_mm"]))
        moved = processing.move_geometry(geometry, gone, first[1], alignment)
        moved, quarters = processing.normalised(moved, first[1])
        turn = (master.get("turn", 0) + quarters) % 360
        master.update(angle=moved.angle, crop_mm=list(moved.crop), turn=turn)

    @staticmethod
    def _path_of_first(folder: Path, file: str) -> Path | None:
        """In the album or in its trash. The sidecar may be from anybody, so nothing else counts."""
        path, parts = folder / file, Path(file).parts
        is_near = len(parts) == 1 or (len(parts) == 3 and parts[0] == ".trash")
        if not is_near or ".." in parts or not path.is_file():
            return None
        links = [path, path.parent, path.parent.parent][: len(parts)]
        return None if any(place.is_symlink() for place in links) else path

    @staticmethod
    def _depth(sidecar: Sidecar) -> int:
        """Of the master."""
        return max((entry.get("depth", 16) for entry in sidecar.get("scans", [])), default=16)

    def _put_upright(self, path: Path, scan: Scan, entry: ScanEntry, new: New) -> None:
        """Turn the file of a scan in steps of 90 degrees, this loses nothing."""
        turn = -round(entry["angle_on_glass"] / 90) * 90 % 360
        if "view" in entry:  # the file of a camera is never written again
            entry["turn"] = turn
            return
        if turn == entry.get("turn", 0) or path.suffix.lower() in (".jpg", ".jpeg"):
            return
        dpi = scan.dpi[::-1] if turn % 180 else scan.dpi
        pictures = self.previews.make(scan.image, scan.dpi, -turn // 90)
        upright = np.rot90(scan.image, -turn // 90)
        new.files[path] = self._prepare_file(
            path, upright, dpi, pictures, is_checked=True, is_raw=True
        )
        before, entry["turn"] = entry.get("turn", 0), turn
        is_across = (turn - before) % 180 != 0
        # Files of others may tell more than their picture.
        if "scanned" in entry and self._has_everything(
            new.files[path], path, scan.image, before // 90, is_across
        ):
            new.proven.add(path)

    @staticmethod
    def _dpi_of(path: Path) -> list[int]:
        return [round(value) for value in images.read_dpi(path) or (300, 300)]

    @staticmethod
    def _entries(sidecar: Sidecar, paths: list[Path]) -> list[ScanEntry]:
        entries = {entry["file"]: entry for entry in sidecar.setdefault("scans", [])}
        for path in paths:
            if path.name not in entries:  # a scan that was copied into the folder
                entries[path.name] = {"file": path.name, "dpi": Service._dpi_of(path)}
                sidecar["scans"].append(entries[path.name])
        return [entries[path.name] for path in paths]

    # --- Changes by the user -----------------------------------------------------------

    def _photo(self, name: str, *, calculating: bool = False, describing: bool = False) -> Photo:
        """A photo to change. ``calculating`` allows it also while the master is made, or while a
        new scan is on the way. ``describing`` changes only its texts, so it is also allowed while
        a scan is cut apart."""
        return self._checked(name, self.library.find(name), calculating, describing)

    def _photo_to_edit(self, name: str) -> Photo:
        """One whose crop or look is changed. This may happen while its master waits or is made,
        because it is made again then. Only new scans need their files first."""
        photo = self._photo(name, calculating=True)
        if not self._has_files(photo):
            raise RequestError("photo_busy", name=name)
        return photo

    def _has_files(self, photo: Photo) -> bool:
        return not any(path in self._unsaved for path in photo.scans.values())

    def _photos(
        self, names: list[str], *, calculating: Collection[str] = (), describing: bool = False
    ) -> list[Photo]:
        """The same for several with a single look at their folder. ``calculating`` are those for
        which it is allowed."""
        there = self._there(names)
        return [
            self._checked(name, photo, name in calculating, describing)
            for name, photo in there.items()
        ]

    def _there(self, names: Iterable[str]) -> dict[str, Photo | None]:
        """Photos as they are right now, None for those that are gone."""
        names = list(names)
        found = {folder: self.library.photos(folder) for folder in set(map(folder_of, names))}
        return {name: found[folder_of(name)].get(name) for name in names}

    def _can_be_described(self, name: str) -> bool:
        return name not in self._moving or name in self._separations

    def _checked(
        self, name: str, photo: Photo | None, calculating: bool, describing: bool = False
    ) -> Photo:
        if not photo:
            raise RequestError("unknown_photo", name=name)
        requests = [request for request in (self._current, self._queued) if request]
        is_busy = self._is_busy(name) or name in [request.photo for request in requests]
        if describing:
            is_locked = not self._can_be_described(name)
        else:
            is_locked = name in self._moving or (is_busy and not calculating)
        if is_locked:
            raise RequestError("photo_busy", name=name)
        self._check_files(photo)
        return photo

    def _check_shown(self, photos: list[Photo], shown: dict[str, str] | None) -> None:
        """Refuse to change photos that are not the ones any more that somebody has seen. ``shown``
        has their versions by their names."""
        if shown is not None:
            for photo, version in zip(photos, at_once(self._version_now, photos), strict=True):
                if version != shown.get(photo.name):
                    raise RequestError("changed_meanwhile", name=photo.name)

    def _name_now(self, name: str, scans_id: str | None) -> str:
        """Of the photo for which somebody has set something. That may have waited while the photo
        got another name, was deleted or combined, and a new one may be called like it since."""
        if scans_id is None:
            return name

        def is_meant(photo: Photo) -> bool:
            with contextlib.suppress(RequestError, FileNotFoundError):
                return scans_id == _scans_id(photo, self._read(photo), lambda p: p.lstat().st_size)
            return False

        first = self.library.find(name)
        if first and is_meant(first):
            return name
        others = self.library.photos(folder_of(name)).values() if scans_id else []
        found = [photo.name for photo in others if is_meant(photo)]
        if len(found) != 1:
            raise RequestError("changed_meanwhile" if first else "unknown_photo", name=name)
        return found[0]

    def _version_now(self, photo: Photo) -> str:
        try:
            sidecar = self._read(photo)
        except RequestError:  # it cannot be read
            sidecar = self._with_unsaved(photo, {})
        return _version(photo, sidecar, lambda path: path.lstat().st_size)

    @staticmethod
    def _check_files(photo: Photo) -> None:
        """Nobody knows which one is meant if two of its pictures have the same name."""
        if photo.extra:
            other = photo.extra[0]
            pictures = [path for path in photo.files if path.suffix.lower() != ".xmp"]
            twin = next(path for path in pictures if path.stem == other.stem)
            raise RequestError("ambiguous", file=other.name, other=twin.name)

    def _write(self, changed: Iterable[tuple[Photo, Sidecar]]) -> None:
        """Sidecars that were read just now, all of them or none."""
        with self._change() as change:
            self._put_sidecars(change, changed)

    def _forget(self, name: str) -> None:
        """There is no photo with this name any more."""
        for known in (
            self._drafts.shown,
            self._changes,
            self._made,
            self._before,
            self._deletions,
            self._emptied,
            self._references,
        ):
            known.pop(name, None)
        self._halted.discard(name)
        if name in self._unfinished:
            self._is_made(name)

    def _follow(self, name: str, new_name: str) -> None:
        """A photo is called differently now."""
        is_halted = name in self._unfinished
        deletions, shown = self._deletions.get(name), self._drafts.shown.get(name)
        self._forget(name)
        if is_halted:
            self._note_unfinished(new_name)
            self._halted.add(new_name)
        if shown:
            self._drafts.shown[new_name] = shown
        if deletions:
            self._deletions[new_name] = [self._key_now(key) for key in deletions]
        if self._noted.get(folder_of(name)) == name:
            del self._noted[folder_of(name)]
            self._noted.setdefault(folder_of(new_name), new_name)
        if self._opened and self._opened.photo == name:
            self._opened = replace(self._opened, photo=new_name)
        for key, (photo_name, day) in self._entered.items():
            if photo_name == name:
                self._entered[key] = new_name, day
        for version, photo_name in self._assigned.items():
            if photo_name == name:
                self._assigned[version] = new_name
        for changed in (*self._described.values(), *self._cropped.values()):
            if name in changed:
                changed[new_name] = changed.pop(name)
        for key, names in self._left.items():
            self._left[key] = tuple(new_name if one == name else one for one in names)
        for moved in self._moved_notes.values():
            moved.photos = tuple(new_name if one == name else one for one in moved.photos)

    def update_settings(self, new: Settings) -> None:
        is_other = new.scanner != self.settings.scanner
        if is_other:
            self._check_idle()
        # The base stays the same, it is only read at the start.
        new = new.model_copy(update={"folder": self.settings.folder})
        self.settings = new
        settings.save(settings.CONFIG_DIR / "settings.yaml", new)
        if is_other:
            self.scanner.wanted = new.scanner
            self._end_question()
            self._emit_scanner()
            threading.Thread(target=self.scanner.follow_choice, daemon=True).start()
        self.library.suffix = new.suffix
        self.emit(self.settings_state())
        self.emit_photos()

    def _check_idle(self) -> None:
        if self._status["phase"] != "idle":
            raise RequestError("scanner_busy")

    def search_network(self, on_change: Callable[[list[dict]], None]) -> Search:
        """Look for scanners in the network until the search is closed."""

        def found(scanners: list[NetworkScanner]) -> None:
            self._seen |= {scanner.url: scanner for scanner in scanners}
            on_change([network_state(scanner) for scanner in scanners])

        return Search(found)

    def add_scanner(self, address: str) -> None:
        """Know the scanner at an address from now on."""
        try:
            scanner = self._seen.get(address) or identify(address)
        except NoFlatbed as error:
            raise RequestError("no_flatbed", name=str(error)) from error
        except ValueError as error:
            raise RequestError("invalid_address", address=address) from error
        if not scanner:
            raise RequestError("no_scanner_there", address=address)
        scanners = {known.id: known for known in self.network.scanners}
        if scanner.id in scanners and not scanner.location:  # only a search tells it
            scanner.location = scanners[scanner.id].location
        scanners[scanner.id] = scanner
        self._save_network(list(scanners.values()))

    def remove_scanner(self, scanner: str) -> None:
        """Forget a network scanner, its settings stay in case it is added again."""
        self._save_network([known for known in self.network.scanners if known.id != scanner])

    def _save_network(self, scanners: list[NetworkScanner]) -> None:
        self._check_idle()
        self.network = Network(scanners=scanners)
        settings.save(settings.CONFIG_DIR / "network.yaml", self.network)
        self.scanner.set_network(scanners)
        self._on_change()

    def update_scanner_settings(self, new: ScannerSettings) -> None:
        if not self._shown_profile:
            raise RequestError("not_connected")
        self.profile.save_settings(new)
        self.emit(self.settings_state())

    @_alone
    def update_photo(
        self,
        name: str,
        new_title: str | None = None,
        note: str | None = None,
        taken: str | None = None,
        tags: list[str] | None = None,
        seen: str | None = None,
    ) -> str:
        """Returns the name, which is another one with a new title. The folder stays the same.

        ``seen`` has the captures of the parts whose texts were shown in the photo when somebody
        has begun to type. Those of others have come since, and are not replaced.
        """
        new_name = inside(folder_of(name), new_title) if new_title else name
        photo = self._photo(name, describing=new_name == name)
        sidecar = self.library.read_sidecar(photo)
        before = _texts(sidecar)
        self._enter_waiting(photo, sidecar)
        captures = self._captures_of(photo).values() if self._ended and seen is not None else ()
        ended = self._ended.items()
        late = {
            capture: replace(part)  # it only counts once it is saved
            for capture, part in ended
            if part.scan in captures and capture not in seen
        }
        for part in late.values():
            part.take_out(sidecar)
        if note is not None:
            sidecar["note"] = note
        if taken is not None:
            _set_taken(sidecar, self.parse_date(taken))
        if tags is not None:
            sidecar["tags"] = clean_tags(tags)
        for part in late.values():
            part.put_in(sidecar)
        if new_name != name:
            is_allowed = not settings.FORBIDDEN & set(new_title) and not new_title.startswith(".")
            if not is_allowed or not self.library.is_short(new_title):
                raise RequestError("invalid_name")
            if not self.library.is_free(new_name, without=photo.files):
                raise RequestError("name_exists", name=new_title)
            self._rename_entries(sidecar, name, new_name)
            now = self._tell_time(photo, sidecar, before)
            try:
                with self._change(masters=[new_name] if name in self._unfinished else []) as change:
                    self.library.rename(change, [(photo, new_name, sidecar)])
            except FileExistsError as error:  # for this drive they are the same
                raise RequestError("name_exists", name=new_title) from error
            self._follow(name, new_name)
            name = new_name
            if now:
                photo = self.library.photo(name)
                self._follow_plain(photo, sidecar, self._touch(photo, now))
        else:
            self._save_texts([(photo, sidecar, before)])
        self._ended |= late
        self.emit_photos()
        return name

    @_alone
    def describe_scan(
        self,
        capture: str,
        folder: str,
        note: str | None = None,
        taken: str | None = None,
        tags: list[str] | None = None,
        was: dict | None = None,
    ) -> None:
        """Texts for the photo of a scan that may have no name yet. They wait together with it.

        It may turn out to be another scan of a known photo, so nothing of that one is replaced
        except for ``was``, the texts that were entered here before.
        """
        texts: dict = {} if note is None else {"note": note}
        if taken is not None:
            texts["taken"] = self.parse_date(taken)
        if tags is not None:
            texts["tags"] = clean_tags(tags)
        if scan := self._waiting_scan(capture):
            before, scan.texts = scan.texts, scan.texts | texts
            self._keep(scan)
            if not scan.is_noted:  # they would be lost if the app ended now
                scan.texts = before
                raise RequestError("not_changed")
        else:
            self._describe_later(capture, folder, texts, dict(was or {}))
        self.emit_photos()

    def _describe_later(self, capture: str, folder: str, texts: dict, before: dict) -> None:
        photo = self._photo(self._photo_with(capture, folder), describing=True)
        sidecar = self.library.read_sidecar(photo)
        known = _texts(sidecar)
        self._enter_waiting(photo, sidecar)
        if part := self._ended.get(capture):
            part.take_out(sidecar)
            part = replace(part, texts=part.texts | texts)
            part.put_in(sidecar)
        else:
            with contextlib.suppress(RequestError):  # it is as somebody has typed it
                before["taken"] = self.parse_date(before.get("taken", ""))
            _enter(sidecar, texts, before)
        self._save_texts([(photo, sidecar, known)])
        if part:
            self._ended[capture] = part

    def _save_texts(
        self,
        changed: list[tuple[Photo, Sidecar, tuple]],
        *moves: tuple[Path, Path],
        is_by_app: bool = False,
    ) -> None:
        """Photos that were read just now, their sidecars and the texts from before. The ``moves``
        of files belong to it."""
        times = list(at_once(lambda one: self._tell_time(*one), changed))
        with self._change() as change:
            for old, new in moves:
                change.move(old, new)
            sidecars = [(photo, sidecar) for photo, sidecar, _ in changed]
            self._put_sidecars(change, sidecars, is_by_app=is_by_app)
        touched = [(photo, now) for (photo, *_), now in zip(changed, times, strict=True) if now]
        before = list(at_once(lambda one: self._touch(*one), touched))
        sidecars = {photo.name: sidecar for photo, sidecar, _ in changed}
        for (photo, _), time_before in zip(touched, before, strict=True):
            self._follow_plain(photo, sidecars[photo.name], time_before)
        # Only for masters of the app the sidecar has the new time.
        told = {photo.name: sidecar.get("master_file", [])[1:] for photo, sidecar, _ in changed}
        kept = [
            photo.name
            for (photo, now), time_before in zip(touched, before, strict=True)
            if time_before is None and told[photo.name] == [now]
        ]
        if kept:
            with contextlib.suppress(OSError):  # the texts are saved
                self._write_times(kept)

    def _write_times(self, names: Iterable[str]) -> None:
        """Not every folder allows another time, but the sidecars have to know the right ones."""
        photos = [photo for photo in self._there(names).values() if photo and photo.master]
        sidecars = zip(photos, at_once(self.library.read_sidecar, photos), strict=True)
        self._write(
            [
                (photo, sidecar | {"master_file": list(size_and_time(photo.master))})
                for photo, sidecar in sidecars
            ]
        )

    @staticmethod
    def _tell_time(photo: Photo, sidecar: Sidecar, before: tuple) -> int | None:
        """If the texts are not those of ``before`` any more, the master will get the present time.

        Programs like Immich only look for that to read the sidecar again. Returns the time, which
        the sidecar knows already.
        """
        if not photo.master or _texts(sidecar) == before:
            return None
        if not is_there(photo.master):  # another program was faster
            raise RequestError("unknown_photo", name=photo.name)
        now = time_for(photo.master)
        if _is_own(photo.master, sidecar):
            sidecar["master_file"] = [sidecar["master_file"][0], now]
        return now

    def _touch(self, photo: Photo, now: int) -> int | None:
        """Returns the time that the master had until now."""
        try:
            info = photo.master.stat()
            try:
                os.utime(photo.master, ns=(now, now))
            except PermissionError:  # only the owner of a file may choose the time
                os.utime(photo.master)
        except OSError as error:  # not every folder allows it
            log.warning("cannot change the time of %s: %s", photo.master.name, error)
            return None
        self.library.changed(photo.master)
        self.previews.touched(photo.master, info)
        return info.st_mtime_ns

    def _follow_plain(self, photo: Photo, sidecar: Sidecar, time_before: int | None) -> None:
        """Its master has another time, but shows the same."""
        if time_before is None or not photo.scans:
            return
        with contextlib.suppress(OSError):  # it is made again then
            size, now = size_and_time(photo.master)
            keys = [_plain_key(photo, sidecar, (size, at), _size) for at in (time_before, now)]
            self._plains.follow(*keys)

    @staticmethod
    def _rename_entries(sidecar: Sidecar, name: str, new_name: str) -> None:
        """The sidecar has the names of the files without their folder."""
        old, new = title_of(name), title_of(new_name)
        for entry in [*sidecar.get("scans", []), *sidecar.get("note_scans", [])]:
            entry["file"] = new + entry["file"].removeprefix(old)
        if master := sidecar.get("master"):
            master["combined_from"] = [
                new + file.removeprefix(old) for file in master.get("combined_from", [])
            ]

    @staticmethod
    def parse_date(text: str) -> str:
        """The date or period that was typed, an empty text stands for none."""
        try:
            date = dates.typed(text)
        except dates.FutureDateError as error:
            raise RequestError("future_date") from error
        except dates.NoSuchDateError as error:
            raise RequestError("no_such_date") from error
        if text.strip() and not date:
            raise RequestError("invalid_date")
        return date or ""

    @_alone
    def describe(self, names: list[str], taken: str, note: str, tags: list[str]) -> None:
        """Set the date of several photos and add a note and tags, all only if given."""
        taken = self.parse_date(taken)
        photos = self._photos(names, describing=True)
        sidecars = list(at_once(self.library.read_sidecar, photos))
        changed, texts = {}, []
        for photo, sidecar in zip(photos, sidecars, strict=True):
            before = _texts(sidecar)
            self._enter_waiting(photo, sidecar)
            was = _described(sidecar)
            if taken:
                _set_taken(sidecar, taken)
            if note:
                sidecar["note"] = "\n".join(filter(None, [sidecar.get("note"), note]))
            if tags:
                sidecar["tags"] = clean_tags([*sidecar.get("tags", []), *tags])
            texts.append((photo, sidecar, before))
            changed[photo.name] = was, _described(sidecar)
        self._save_texts(texts)
        key = f"described-{uuid4().hex}"
        self._described[key] = changed
        self._message("described" if len(names) == 1 else "described_photos", key, n=len(names))
        self.emit_photos()

    @_alone
    def _take_back_texts(self, key: str) -> None:
        """Only for photos that nobody has described in another way since."""
        changed = self._described.pop(key)
        found = self._there(filter(self._can_be_described, changed))
        photos, restored = [photo for photo in found.values() if photo], []
        sidecars = at_once(self.library.read_sidecar, photos)
        for photo, sidecar in zip(photos, sidecars, strict=True):
            was, now = changed[photo.name]
            state = _merging(sidecar)
            if all(state[key] == value for key, value in now.items()):
                before, sidecar = _texts(sidecar), sidecar | was
                self._enter_waiting(photo, sidecar)
                restored.append((photo, sidecar, before))
        self._save_texts(restored)
        self._follow_done([(photo, sidecar) for photo, sidecar, _ in restored])
        if not restored:
            raise RequestError("cannot_undo")
        self._message("undone")
        self.emit_photos()

    @_alone
    def turn(self, name: str, degrees: int, file: str | None = None) -> None:
        """Turn a photo with all its scans clockwise, or only one of its notes."""
        photo = self._photo(name)
        note = next((path for path in photo.notes.values() if path.name == file), None)
        sidecar = self.library.read_sidecar(photo)
        if photo.scans and not note and not _lacks_raws(photo, sidecar):
            master = sidecar.setdefault("master", {})
            shown = look_of(master)
            master.update(turn=(master.get("turn", 0) + degrees) % 360, check_turn=False)
            with self._change(masters=[name]) as change:
                self._put_sidecar(change, photo, sidecar)
            self._begin_draft(name, shown)
            self._ask_rebuild(name)
            return
        if note and (entry := self._camera_note(sidecar, note)):
            entry["turn"] = (entry.get("turn", 0) + degrees) % 360
            self._write([(photo, sidecar)])
            self.emit_photos()
            return
        path = note or photo.master
        if not path or path.suffix.lower() in (".jpg", ".jpeg"):
            raise RequestError("cannot_turn", name=name)
        self._moving.add(name)
        self._start(self._notes, self._turn_file, name, path, degrees)

    @staticmethod
    def _camera_note(sidecar: Sidecar, path: Path) -> ScanEntry | None:
        """The entry of a note if it is the file of a camera."""
        entries = sidecar.get("note_scans", [])
        return next((one for one in entries if one["file"] == path.name and "view" in one), None)

    def _turn_file(self, name: str, path: Path, degrees: int) -> None:
        try:
            file, dpi = size_and_time(path), images.read_dpi(path)
            if dpi and degrees % 180:
                dpi = dpi[::-1]
            image = images.read(path)
            turned = np.rot90(image, -degrees // 90)
            temporary = self._prepare_file(path, turned, dpi, is_checked=True)
            is_proven = self._has_everything(temporary, path, image, 0, degrees % 180 != 0)
            with self._lock, self._staged([temporary]):
                photo = self.library.photo(name)
                sidecar = self.library.read_sidecar(photo)
                if not is_there(path) or size_and_time(path) != file:
                    raise RequestError("changed_meanwhile", name=name)
                master = sidecar.get("master") if path == photo.master else None
                # A picture of somebody else may tell more than the new file.
                entries = {entry["file"]: entry for entry in sidecar.get("note_scans", [])}
                is_own = _is_own(path, sidecar) or "scanned" in entries.get(path.name, {})
                with self._change() as change:
                    change.expect(path, file)
                    if is_own and is_proven:
                        change.retire(path)
                    else:
                        change.discard(path, is_version=is_own)
                    change.add(temporary, path)
                    if master:  # its raw scans may come back
                        turn = (master.get("turn", 0) + degrees) % 360
                        master.update(turn=turn, check_turn=False)
                        if degrees % 180 and "size_mm" in master:
                            master["size_mm"].reverse()
                        sidecar["master_file"] = list(size_and_time(temporary))
                        sidecar["master_digest"] = images.digest(temporary)
                        self._put_sidecar(change, photo, sidecar)
        finally:
            self._moving.discard(name)

    @_alone
    def keep_scans(self, names: list[str], keep: bool) -> None:
        """Mark photos whose raw scans are left out when those of many are deleted."""
        photos = self._photos(self._from_one_folder(names), calculating=names)
        sidecars = at_once(self.library.read_sidecar, photos)
        self._write(
            (photo, sidecar | {"keep_scans": keep})
            for photo, sidecar in zip(photos, sidecars, strict=True)
            if sidecar.get("keep_scans", False) != keep
        )
        self.emit_photos()

    @_alone
    def set_done(self, names: list[str], done: bool) -> None:
        """Only somebody who has looked at the photos says this, the app never does."""
        photos = self._photos(self._from_one_folder(names), calculating=names)
        sidecars = at_once(self.library.read_sidecar, photos)
        changed = [
            (photo, sidecar | {"done": done})
            for photo, sidecar in zip(photos, sidecars, strict=True)
            if sidecar.get("done", False) != done
        ]
        self._write(changed)
        self._follow_done(changed)
        if len(photos) > 1 and changed:  # the button takes back a single one
            key = f"done-{uuid4().hex}"
            self._described[key] = {
                photo.name: ({"done": not done}, {"done": done}) for photo, _ in changed
            }
            self._message("done" if done else "not_done", key, n=len(changed))
        self.emit_photos()

    @_alone
    def confirm(self, name: str, reason: Literal["turn", "crop", "cut_off", "more"]) -> None:
        """What was to be checked is right, the master stays as it is."""
        photo = self._photo(name)
        sidecar = self.library.read_sidecar(photo)
        if reason == "cut_off":
            _accept_edges(sidecar)
        elif reason == "more":
            for entry in sidecar.get("scans", []):
                entry.pop("more", None)
        else:
            sidecar.setdefault("master", {})[f"check_{reason}"] = False
        self._write([(photo, sidecar)])
        self.emit_photos()

    @_alone
    def edit(
        self,
        name: str,
        turn: int,
        angle: float,
        crop: list[float],
        shown: tuple[str, str] | None = None,
        scans_id: str | None = None,
    ) -> None:
        """``shown`` are the name and the version of the scan on which the crop was drawn, and
        ``scans_id`` tells of which photo."""
        old, name = name, self._name_now(name, scans_id)
        photo = self._photo_to_edit(name)
        self._check_raws(photo)
        if not photo.scans:
            raise RequestError("no_scans", name=name)
        first = photo.scans[min(photo.scans)]
        if shown and (
            first.name != _file_now(shown[0], old, name) or not _has_version(first, shown[1])
        ):
            raise RequestError("changed_meanwhile", name=name)
        sidecar = self.library.read_sidecar(photo)
        master = sidecar.setdefault("master", {})
        before = look_of(master)
        chosen: Automatic = {"angle": angle, "crop_mm": crop}
        if self._detected.pop(name, None) == chosen:
            master["automatic"] = chosen
        edited = chosen != master.get("automatic", {})
        master.update(turn=turn % 360, angle=angle, crop_mm=crop, edited=edited)
        master.update(check_turn=False, check_crop=False)
        _accept_edges(sidecar)
        with self._change(masters=[name]) as change:
            self._put_sidecar(change, photo, sidecar)
        self._begin_draft(name, before)
        self._told.discard(name)  # somebody waits for it now
        self._ask_rebuild(name)

    def detect(self, name: str) -> Automatic:
        """How a photo would be cropped by itself now, for the editor."""
        photo = self._photo_to_edit(name)
        self._check_raws(photo)
        if not photo.scans:
            raise RequestError("no_scans", name=name)
        path = photo.scans[min(photo.scans)]
        with self._masters.room(self._memory_for([path])):
            geometry = self._find_edges(photo, path, self.library.read_sidecar(photo))
        self._detected[name] = _rounded(geometry)
        return self._detected[name]

    def _find_edges(self, photo: Photo, path: Path, sidecar: Sidecar) -> Geometry:
        master, paths = sidecar.get("master", {}), list(photo.scans.values())
        entry = self._entries(sidecar, paths)[paths.index(path)]
        scan = self._load_scan(path, entry, master)
        return self._edges_of(photo.name, scan, master.get("cut_border", True))

    @_alone
    def detect_crops(self, names: Iterable[str], shown: dict[str, str] | None = None) -> None:
        """Look for the edges of photos again. Those that somebody has cropped stay as they are."""
        names = self._from_one_folder(names)
        photos = self._photos(names, calculating=names)
        self._check_shown(photos, shown)
        detection = Detection(set())
        for photo in photos:
            try:
                self._check_raws(photo)
                if not self._has_files(photo):
                    raise RequestError("photo_busy", name=photo.name)
                if not photo.scans:
                    raise RequestError("no_scans", name=photo.name)
                need, most = self._memory_for(photo.scans.values()), all_memory()
                if need >= most:
                    gigabytes = {"need": math.ceil(need / 1e9), "most": math.floor(most / 1e9)}
                    raise RequestError("too_large", name=photo.name, **gigabytes)
            except RequestError as error:  # the others are looked at
                self._message(error.key, **error.params)
                continue
            if not self.library.read_sidecar(photo).get("master", {}).get("edited"):
                detection.waiting.add(photo.name)
                self._moving.add(photo.name)
                self._detections[photo.name] = detection
                self._masters.add(photo.name, need)
        if not detection.waiting:
            self._message("crops_unchanged")
        self.emit_photos()

    def _detect_again(self, name: str, detection: Detection) -> None:
        """A job for the threads that make the masters."""
        try:
            photo = self.library.photo(name)
            sidecar = self.library.read_sidecar(photo)
            marked = _crop_of(sidecar)[1]
            first, found, reads = photo.scans[min(photo.scans)], {}, {}
            for path in photo.scans.values():
                if path == first or path.name in marked:
                    reads[path] = size_and_time(path)
                    found[path.name] = self._find_edges(photo, path, sidecar)
            with self._lock:
                self._take_crop(name, detection, first.name, found, reads)
        finally:
            with self._lock:
                self._moving.discard(name)
                del self._detections[name]
                detection.waiting.discard(name)
                if name in self._waiting:  # its master had to wait, both are jobs for this photo
                    self._waiting.discard(name)
                    self._ask_rebuild(name)
                if not detection.waiting:
                    self._tell_detected(detection)

    def _take_crop(
        self,
        name: str,
        detection: Detection,
        first: str,
        found: dict[str, Geometry],
        reads: dict[Path, tuple[int, int]],
    ) -> None:
        photo = self.library.photo(name)
        sidecar = self.library.read_sidecar(photo)
        master, crop = sidecar.setdefault("master", {}), _rounded(found[first])
        if master.get("edited"):
            return
        before, shown = _crop_of(sidecar), look_of(master)
        is_other = not _is_same_crop(before[0], crop)
        if is_other:
            master.update(crop, automatic=crop, check_crop=found[first].is_unsure)
        elif not found[first].is_unsure:
            master["check_crop"] = False
        for entry in sidecar.get("scans", []):
            if entry["file"] in found and found[entry["file"]].is_whole:
                entry.pop("cut_off", None)
        after = _crop_of(sidecar)
        marks = [(crop.get("check_crop", False), marked) for crop, marked in (before, after)]
        if marks[0] == marks[1] and not is_other:
            return
        with self._change("job_failed", masters=[name] if is_other else []) as change:
            for path, file in reads.items():
                change.expect(path, file)
            self._put_sidecar(change, photo, sidecar)
        detection.before[name] = before, after[0]
        if is_other:
            self._begin_draft(name, shown)
            self._ask_rebuild(name)

    def _tell_detected(self, detection: Detection) -> None:
        if not detection.before:
            self._message("crops_unchanged")
            return
        key, number = f"cropped-{uuid4().hex}", len(detection.before)
        self._cropped[key] = detection.before
        self._message("crop_changed" if number == 1 else "crops_changed", key, n=number)

    @_alone
    def _take_back_crops(self, key: str) -> None:
        """Only for photos that nobody has cropped in another way since."""
        changed = self._cropped.pop(key)
        found = self._there(name for name in changed if name not in self._moving)
        restored, others = [], {}
        for photo in filter(None, found.values()):
            (before, marked), after = changed[photo.name]
            sidecar = self.library.read_sidecar(photo)
            master = sidecar.get("master", {})
            shown = look_of(master)
            if _crop_of(sidecar)[0] != after or master.get("edited"):
                continue
            master.update({"check_crop": False} | before)
            if not _is_same_crop(before, after):
                master["edited"] = True  # or the next master would get the other crop again
                others[photo.name] = shown
            for entry in sidecar.get("scans", []):
                if entry["file"] in marked:
                    entry["cut_off"] = True
            restored.append((photo, sidecar))
        if not restored:
            raise RequestError("cannot_undo")
        with self._change("cannot_restore", masters=others) as change:
            self._put_sidecars(change, restored)
        for name, shown in others.items():
            self._begin_draft(name, shown)
            self._ask_rebuild(name)
        self._message("undone")
        self.emit_photos()

    def plain(self, name: str) -> Plain:
        """The small version of a master that is not freshened, for the editor."""
        photo = self._photo_to_edit(name)
        sidecar = self.library.read_sidecar(photo)
        if name not in self._waiting and _lacks_raws(photo, sidecar):
            raise RequestError("raws_gone", name=name)
        if not photo.scans or not photo.master:
            raise RequestError("no_scans", name=name)
        key = self._key_of(photo, sidecar)
        if known := self._plains.get(key):  # does not wait for another photo
            return known
        album = self.library.look(folder_of(name))
        if self._draft_of(photo, sidecar, album):  # the real one comes with the master
            with self._drafts.making:
                if plain := self._draft_plain(photo, sidecar, album):
                    return plain
        with self._plain_lock:
            if known := self._plains.get(key):
                return known
            with processing.on_cores(self._free_cores):
                plain = self._make_plain(photo, copy.deepcopy(sidecar))
            self._plains.remember(key, plain)
        if not sidecar.get("done"):
            self._plains.keep(key, plain)
        return plain

    @staticmethod
    def _key_of(photo: Photo, sidecar: Sidecar) -> str:
        return _plain_key(photo, sidecar, size_and_time(photo.master), _size)

    def _make_plain(
        self, photo: Photo, sidecar: Sidecar, check: Callable[[], None] = lambda: None
    ) -> Plain:
        master = sidecar.get("master", {})
        # Only the scans show the print then, or what was changed since the master was made.
        if "freshen" in master or photo.name in self._waiting:
            picture = self._combine(photo.name, sidecar, check=check).picture
            result = np.rot90(picture, -sidecar["master"]["turn"] // 90)
            return Plain(images.to_bits(result, self._depth(sidecar)))
        return Plain(images.read(photo.master))

    def _follow_done(self, changed: list[tuple[Photo, Sidecar]]) -> None:
        """Photos that are done need no small version any more, and all others get one."""
        done = [one for one in changed if one[1].get("done") and one[0].master and one[0].scans]

        def drop(one: tuple[Photo, Sidecar]) -> None:
            with contextlib.suppress(OSError):  # it is removed later
                self._plains.drop(self._key_of(*one))

        list(at_once(drop, done))
        for _, sidecar in changed:
            self._copies.set_done(_captures(sidecar), sidecar.get("done", False))
        if len(done) < len(changed):
            self._plain_due = 0

    # --- Small versions of all photos that are not done --------------------------------

    @contextlib.contextmanager
    def attended(self) -> Iterator[None]:
        """Somebody waits for an answer of the app."""
        self._visitors += 1
        try:
            yield
        finally:
            self._visitors -= 1
            self._visited = time.monotonic()

    def _check_undisturbed(self) -> None:
        """Everything else goes first."""
        is_visited = self._visitors or time.monotonic() - self._visited < QUIET_SECONDS
        is_away = self._has_ended.is_set() or self.wrong or not self.is_open
        is_scanning = self._status["phase"] != "idle" or self._current or self._queued
        others = self._tidied or self._erasing or self._being_read or self.previews.is_busy
        if is_visited or is_away or is_scanning or others or self.is_working:
            raise _Disturbed

    def _keep_plains(self) -> None:
        step_back_behind_all()
        while not self._has_ended.wait(PLAIN_PAUSE):
            try:
                self.add_plains()
            except _Disturbed:
                continue
            except OSError as error:  # the drive may be back later
                log.info("cannot make small versions now: %s", error)
                self._has_ended.wait(RETRY_SECONDS)
            except Exception as error:  # a sidecar that cannot be read, the others get theirs
                log.warning("cannot make a small version: %s", error)
                self._without_plain = self._without_plain[1:]

    def _tidy_plains_later(self) -> None:
        self._plain_due = min(self._plain_due, time.monotonic() + PLAIN_LATER)

    def add_plains(self) -> None:
        """Make the small versions that are missing, one after the other as long as it is quiet."""
        self._check_undisturbed()
        if time.monotonic() >= self._plain_due:
            self._look_for_plains()
        while self._without_plain and self._plains.has_room:
            self._add_plain(self._without_plain[0])
            self._without_plain = self._without_plain[1:]

    def _look_for_plains(self) -> None:
        """Go through all folders, and forget the small versions that belong to no photo."""
        begun, version = time.time(), self.library.version
        wanted, without, folders = set(), [], [""]
        while folders:
            self._check_undisturbed()
            folder = folders.pop()
            album = self.library.read_album(folder)
            folders += [inside(folder, title) for title in album.folders]
            for photo in self.library.photos_of(folder, album).values():
                sidecar = self._data_of(photo, album) or {}
                if not self._needs_plain(photo, sidecar):
                    continue
                info = album.files[photo.master.name]
                sizes = {path: album.files[path.name][0] for path in photo.scans.values()}
                key = _plain_key(photo, sidecar, info, sizes.get)
                wanted.add(key)
                if key not in self._never_plain and not self._plains.has(key):
                    without.append(photo.name)
        self._check_undisturbed()
        self._without_plain, self._plain_due = without, math.inf
        if version == self.library.version:  # otherwise one may have another key since
            self._plains.keep_only(wanted, begun)
        else:
            self._tidy_plains_later()

    def _needs_plain(self, photo: Photo, sidecar: Sidecar) -> bool:
        is_whole = photo.master and photo.scans and not photo.extra and self._has_files(photo)
        is_right = photo.name not in self._unfinished and not _lacks_raws(photo, sidecar)
        has_crop = "crop_mm" in sidecar.get("master", {})  # otherwise it is not from the app
        return bool(is_whole and is_right and has_crop and not sidecar.get("done"))

    def _add_plain(self, name: str) -> None:
        photo = self.library.find(name)
        sidecar = self.library.read_sidecar(photo) if photo else {}
        if not photo or not self._needs_plain(photo, sidecar):
            return
        key = self._key_of(photo, sidecar)
        if self._plains.has(key):
            return
        is_fresh = "freshen" in sidecar["master"]
        need = self._memory_for(photo.scans.values() if is_fresh else [photo.master])
        if need >= free_memory():
            raise _Disturbed
        try:
            with self._masters.room(need, 0), images.patiently(self._check_undisturbed):
                plain = self._make_plain(photo, copy.deepcopy(sidecar), self._check_undisturbed)
        except _Disturbed:
            raise
        except Exception as error:  # whatever is wrong with this one, the others get theirs
            if isinstance(error, OSError) and not self.library.is_reachable():
                raise
            log.warning("cannot make a small version of %s: %s", name, error)
            self._never_plain.add(key)
            return
        self._plains.keep(key, plain)
        now = self.library.find(name)
        if now and self.library.read_sidecar(now).get("done"):  # since a moment
            self._plains.drop(key)

    def spot(self, name: str, x: float, y: float, size: float) -> list[float]:
        """The Lab colour of a place in the master that is not freshened."""
        master = self.library.read_sidecar(self._photo_to_edit(name)).get("master", {})
        return self.plain(name).spot(x, y, min(size, SPOT_MM / master["size_mm"][0]))

    def freshen(self, names: Iterable[str], look: Look, ids: dict[str, str] | None = None) -> list:
        """Give photos the same settings, with everything at 0 none at all. The brightness may be
        their own one. ``ids`` tell which photos were meant, see ``_scans_id``.

        Only those that look different then are made again. Returns those that did not get them,
        and why.
        """
        after = look if visible(look) else None
        is_same, failed = True, []
        for name in dict.fromkeys(names):
            with self._lock:  # only for one at a time, this takes a while for many
                try:
                    now = self._name_now(name, ids[name] if ids else None)
                    is_same &= not self._freshen(now, after, "automatic" in look)
                except RequestError as error:  # the others still get them
                    failed.append({"name": name, "key": error.key, "params": error.params})
        if is_same and not failed:
            self._message("look_unchanged")
        self.emit_photos()
        return failed

    def _freshen(self, name: str, after: Look | None, is_automatic: bool) -> bool:
        """Returns whether the photo looks different then."""
        photo = self._photo_to_edit(name)
        self._check_raws(photo)
        if not photo.scans:
            raise RequestError("no_scans", name=name)
        sidecar = self.library.read_sidecar(photo)
        master = sidecar.setdefault("master", {})
        shown = look_of(master)
        before = master.pop("freshen", None)
        if before == after:
            return False
        if after:
            master["freshen"] = after
        is_gray = master.get("color") == "gray"
        is_other = is_automatic or visible(before, is_gray) != visible(after, is_gray)
        is_other |= name in self._waiting  # the master that is being made would bring back the old
        with self._change(masters=[name] if is_other else []) as change:
            self._put_sidecar(change, photo, sidecar)
        if is_other:
            self._begin_draft(name, shown)
            self._told.discard(name)  # somebody waits for it now
            self._ask_rebuild(name)
        return is_other

    # --- Masters that are still being calculated ------------------------------------------

    def _begin_draft(self, name: str, shown: tuple | None) -> None:
        """A photo has got another look, and ``shown`` is the one from before."""
        is_changed = name in self._waiting or name in self._halted
        self._drafts.begin(name, shown, is_changed=is_changed)

    def _on_preview(self, path: Path) -> None:
        for file in (self.library.name(path), *self._drafts.awaited(path)):
            self.emit({"type": "preview", "file": file})

    def draft(self, name: str, key: str) -> Pictures | None:
        """Pictures of what the master will look like, see ``drafts``. None if the preview of the
        raw scan has to be made first, an event tells when to ask again. Raises FileNotFoundError if
        the photo gets another look meanwhile or its master is ready."""
        cut = self._separations.get(name)
        if cut and (own := cut.own) and key == str(own.version):
            return own.shown
        with self._drafts.making:
            if known := self._drafts.get(key):
                return known
            with self._lock:
                view = self._view(folder_of(name))
                photo = view.photos.get(name)
                sidecar = copy.deepcopy(photo and self._data_of(photo, view.album)) or {}
                wanted = photo and photo.master and self._draft_of(photo, sidecar, view.album)
                if not wanted or wanted["key"] != key:
                    raise FileNotFoundError(name)
            if not (plain := self._draft_plain(photo, sidecar, view.album)):
                path = photo.scans[min(photo.scans)]
                self._drafts.wait_for(path, self.library.name(photo.master))
                return None
            return self._drafts.make(key, plain, sidecar["master"].get("freshen"))

    def _draft_plain(self, photo: Photo, sidecar: Sidecar, album: Album) -> Plain | None:
        """The small version of a master that is not ready. None if the preview is missing."""
        files, path = album.files, photo.scans[min(photo.scans)]
        info = files[photo.master.name]
        key = _plain_key(photo, sidecar, info, lambda one: files.get(one.name, (0,))[0])
        if known := self._plains.get(key) or self._drafts.plains.get(key):
            return known
        if not (preview := self.previews.get(path, LARGE)):  # the crop is another one
            return None
        entry = next(one for one in sidecar["scans"] if one["file"] == path.name)
        plain = self._plain_from(images.from_jpeg(preview), entry, sidecar["master"])
        self._drafts.plains[key] = plain
        return plain

    def _plain_from(self, preview: np.ndarray, entry: ScanEntry, master: MasterEntry) -> Plain:
        """The small version of a master, only from the ``preview`` of its first scan."""
        turn, size = entry.get("turn", 0), entry["size_mm"]
        if "view" not in entry:  # the preview of a file from a camera is as it lay there
            preview = images.turned(np.ascontiguousarray(preview), turn // 90)
        width, height = size[::-1] if turn % 180 else size
        dpi = preview.shape[1] / width * MM_PER_INCH, preview.shape[0] / height * MM_PER_INCH
        scan = self._prepare(preview, {**entry, "dpi": dpi}, False, master.get("even_light", True))
        picture, _ = processing.build_master([scan], [None], _geometry(master))
        return Plain(images.to_bits(np.rot90(picture, -master.get("turn", 0) // 90), 8))

    def jpgs(self, names: list[str]) -> Iterator[tuple[str, bytes]]:
        """Pictures to send to others, without photos whose master is not there yet."""
        for name in dict.fromkeys(names):
            photo = self.library.photo(name)
            sidecar = self.library.read_sidecar(photo)
            path, matrix, image = photo.master, None, None
            if not path and not self._is_busy(name):  # somebody has removed the master
                path = next(iter(photo.scans.values()), None)
                entries = [scan for scan in sidecar.get("scans", []) if path.name == scan["file"]]
                matrix = entries[0].get("matrix") if entries else None
                image = self._read_scan(path, entries[0]) if entries else None
            if path:
                yield f"{title_of(name)}.jpg", export.jpg(path, sidecar, matrix, image)

    # --- Deleting and undoing it -------------------------------------------------------

    def delete_photos(self, names: Iterable[str], shown: dict[str, str] | None = None) -> None:
        """A scan that is running for one of them becomes a photo of its own. ``shown`` are the
        versions that were shown with the question."""
        with self._lock:
            names = self._from_one_folder(names)
            current = self._current  # the scan may end at any time
            running = current and current.photo
            photos = self._photos(names, calculating=[running])
            if running in names and self._is_busy(running):
                raise RequestError("photo_busy", name=running)
            self._check_shown(photos, shown)
            files = [path for photo in photos for path in photo.files]
            details = {
                title_of(photo.name): [path.name for path in photo.files] for photo in photos
            }
            key = self.library.trash.new_key(folder_of(names[0]))
            with self._change("cannot_delete", name=names[0]) as change:
                self.library.trash.put(change, key, files, {"photos": details})
            for name in names:
                self._forget(name)
            self._tidy_plains_later()
        if len(photos) == 1:
            self._message("deleted", key, file=names[0])
        else:
            self._message("deleted_photos", key, n=len(photos))
        self.emit_photos()

    @staticmethod
    def _from_one_folder(names: Iterable[str]) -> list[str]:
        """Without those that are there twice."""
        names = list(names)
        if len({folder_of(name) for name in names}) > 1:
            raise RequestError("unknown_photo", name=names[-1])
        return list(dict.fromkeys(names))

    def _remember_trash(self, folder: str) -> None:
        """It is cleaned from time to time, also if the folder is not open."""
        if folder and folder not in self._folders.with_trash:
            self._folders.with_trash.append(folder)
            self._save_folders()

    def delete_file(self, name: str, file: str, version: str | None = None) -> None:
        """Delete one scan or one note. The master follows in the background. ``version`` is the one
        of the file that was shown with the question."""
        with self._lock:
            photo = self._photo(name, calculating=True)
            sidecar = self.library.read_sidecar(photo)
            path = self.library.path(name, file)
            if path in self._unsaved:
                raise RequestError("photo_busy", name=name)
            if path not in [*photo.scans.values(), *photo.notes.values()]:
                raise RequestError("unknown_photo", name=file)
            if version is not None and not _has_version(path, version):
                raise RequestError("changed_meanwhile", name=file)
            if path in photo.notes.values():
                entries = {entry["file"]: entry for entry in sidecar.get("note_scans", [])}
                entry = entries.pop(file, {})
                details = {"photo": title_of(name), "id": _identify(sidecar)}
                sidecar["note_scans"] = list(entries.values())
                key = self.library.trash.new_key(folder_of(name))
                with self._change("cannot_delete", name=file) as change:
                    details |= {"note": file, "entry": entry}
                    self.library.trash.put(change, key, [path], details)
                    self._put_sidecar(change, photo, sidecar)
            else:
                key = self._delete_scan(photo, sidecar, path)
        self._message("deleted", key, file=inside(folder_of(name), file))
        self.emit_photos()

    def _put_sidecar(
        self, change: Change, photo: Photo, sidecar: Sidecar, *, is_by_app: bool = False
    ) -> None:
        """Of a photo whose master stays where it is."""
        self._put_sidecars(change, [(photo, sidecar)], is_by_app=is_by_app)

    def _put_sidecars(
        self,
        change: Change,
        changed: Iterable[tuple[Photo, Sidecar]],
        *,
        is_by_app: bool = False,
    ) -> None:
        """Until a scan has its file, only the sidecar tells after a restart that it belongs to this
        photo."""
        changed = list(changed)
        for photo, sidecar in changed:
            waiting = {one.get("capture"): one for one in sidecar.pop("waiting", [])}
            for path in photo.scans.values():
                if scan := self._unsaved.get(path):
                    capture = _capture(scan.entry)
                    waiting.setdefault(capture, {"capture": capture})
            there = _captures(sidecar)
            if left := [one for capture, one in waiting.items() if capture not in there]:
                sidecar["waiting"] = left
        self.library.put_sidecars(
            change,
            [
                (photo.name, sidecar, photo.sidecar, photo.master and photo.master.name)
                for photo, sidecar in changed
            ],
            is_by_app=is_by_app,
        )

    def _delete_scan(self, photo: Photo, sidecar: Sidecar, path: Path) -> str:
        """Without any scan left, the photo waits for the new one that is on the way."""
        name, is_last = photo.name, len(photo.scans) == 1
        if is_last and name not in self._expected():
            raise RequestError("only_scan", name=name)
        before = copy.deepcopy(sidecar)
        with self._change("cannot_delete", masters=[name], name=path.name) as change:
            key = self._scan_to_trash(change, photo, sidecar, path, with_master=is_last)
            self._put_sidecar(change, photo, sidecar)
        if name not in self._before:
            is_right = not self._is_busy(name) and self._made[name] == self._changes[name]
            self._before[name] = before if is_right else None
        self._deletions.setdefault(name, []).append(key)
        if is_last and photo.master:
            self._emptied[name] = self.library.trash.file(key, photo.master.name)
        self._ask_rebuild(name)
        return key

    def _scan_to_trash(
        self, change: Change, photo: Photo, sidecar: Sidecar, path: Path, *, with_master: bool
    ) -> str:
        """The sidecar is changed as well, but not written yet."""
        before, trash = copy.deepcopy(sidecar.get("master", {})), self.library.trash
        details = {
            "photo": title_of(photo.name),
            "id": _identify(sidecar),
            "scan": path.name,
            "entry": self._take_out(photo, sidecar, path),
            "master": before,
        }
        files, key = [path], trash.new_key(folder_of(photo.name))
        if with_master:
            sidecar["master"]["empty"] = True
            if photo.master:
                files.append(photo.master)
                details |= self._details_of_master(photo, sidecar)
        if "first" in sidecar["master"] and "first" not in before:
            place = trash.file(key, path.name).relative_to(path.parent)
            sidecar["master"]["first"]["file"] = str(place)
        details["master_now"] = sidecar["master"]
        self.library.trash.put(change, key, files, details)
        return key

    def _deleted(self, key: str, *, is_version: bool = False) -> dict:
        if not self.library.is_folder(folder_of(key)) or key in self._erasing:
            raise RequestError("cannot_undo")
        try:
            details = self.library.trash.details(key)
        except (OSError, yaml.YAMLError) as error:
            raise RequestError("cannot_undo") from error
        titles = [details.get("photo", ""), *details.get("photos", ()), *details.get("raws", ())]
        if "erased" in details or any("/" in title or title.startswith(".") for title in titles):
            raise RequestError("cannot_undo")
        if ("versions" in details) != is_version:
            raise RequestError("cannot_undo")
        return details

    def undo(self, key: str) -> None:
        """Bring back what was deleted, or take back a date that was entered by itself."""
        with self._lock:
            self._plain_due = 0
            if key in self._entered:
                self._take_back_date(key)
                return
            if key in self._moves:
                self._move_back(key)
                return
            if key in self._described:
                self._take_back_texts(key)
                return
            if key in self._cropped:
                self._take_back_crops(key)
                return
            if key in self._left:
                self._return(*self._left.pop(key))
                return
            if key in self._merged:
                self._take_apart(key)
                return
            if key in self._moved_notes:
                self._return_note(key)
                return
            key = self._key_now(key)
            details = self._deleted(key)
            try:
                self.library.trash.check(key)  # nothing is changed if something is missing
                if "photos" in details:
                    self._restore_photos(key, details["photos"])
                elif "raws" in details:
                    self._restore_raws(key, details)
                elif "note" in details:
                    self._restore_note(key, details)
                elif photo := self._photo_of(key, details):
                    name = self._photo(photo.name, calculating=True).name
                    if self._has_only_master(photo):
                        self._restore_as_photo(key, details, instead_of=name)
                        return
                    restore = self._join if "parts" in details else self._restore_scan
                    restore(key, details, name)
                else:
                    self._restore_as_photo(key, details)
            except OSError as error:
                log.warning("cannot restore %s: %s", key, error)
                is_unsettled = isinstance(error, Unsettled)
                raise RequestError("unsettled" if is_unsettled else "cannot_restore") from error
            finally:
                self.emit_photos()

    def _photo_of(self, key: str, details: dict) -> Photo | None:
        """The photo to which something in the trash belongs, whatever it is called today.

        Another photo may have got its name since.
        """
        folder, wanted = folder_of(key), details.get("id")
        photos = self.library.photos(folder)
        first = photos.get(inside(folder, details["photo"]))
        others = [photo for photo in photos.values() if photo is not first]
        for photo in [first, *others] if first else others:
            sidecar = self.library.read_sidecar(photo)
            if wanted:
                is_it = sidecar.get("id") == wanted
            else:  # it was deleted by a version without these
                is_it = photo is first and _is_known(sidecar.get("master"), details, photo.name)
            if is_it:
                return photo
        return None

    def _restore_photos(self, key: str, photos: dict[str, list[str]]) -> None:
        """All of them, or none."""
        trash, folder, names = self.library.trash, folder_of(key), {}
        if all(file.lower().endswith(".xmp") for files in photos.values() for file in files):
            raise RequestError("only_texts", name=next(iter(photos), ""))
        with self._change() as change:
            for title, files in photos.items():
                name = inside(folder, title)
                others = [inside(folder, other) for other in photos if other != title]
                new_name = self.library.free_name(name, [*others, *names.values()])
                new_title = names[title] = title_of(new_name)
                places = {file: new_title + file.removeprefix(title) for file in files}
                for file, place in places.items():
                    path = trash.file(key, file)
                    if new_name != name and path.suffix.lower() == ".xmp":
                        sidecar = self.library.read(path)
                        self._rename_entries(sidecar, name, new_name)
                        image = place[: -len(path.suffix)]
                        self.library.put_sidecar(change, new_name, sidecar, path, image)
                    else:
                        change.move(path, self.library.path(new_name, place))
            trash.remove(change, key)
        restored = [inside(folder, title) for title in names.values()]
        if len(restored) == 1:
            self._message("restored", file=restored[0])
        else:
            self._message("restored_photos", n=len(restored))

    def _restore_note(self, key: str, details: dict) -> None:
        """It stays in the trash if its photo is gone, because it would tell nothing alone."""
        photo = self._photo_of(key, details)
        if not photo:
            raise RequestError("note_without_photo", name=details["photo"])
        photo = self._photo(photo.name, calculating=True)
        name, file, trash = photo.name, details["note"], self.library.trash
        number = _number(file)
        if number in photo.notes:
            number = self.library.next_number(photo.notes)
        path = self.library.path(name, f"{title_of(name)}-note-{number}{Path(file).suffix}")
        with self._change() as change:
            change.move(trash.file(key, file), path)
            if details["entry"]:
                sidecar = self.library.read_sidecar(photo)
                sidecar.setdefault("note_scans", []).append({**details["entry"], "file": path.name})
                self._put_sidecar(change, photo, sidecar)
            trash.remove(change, key)
        self._message("restored", file=self.library.name(path))

    def _restore_scan(self, key: str, details: dict, name: str) -> None:
        trash, file, photo = self.library.trash, details["scan"], self.library.photo(name)
        sidecar, title = self.library.read_sidecar(photo), title_of(name)
        is_same = _is_known(sidecar.get("master"), details, name)
        files = {entry["file"] for entry in sidecar.get("scans", [])}
        files |= {scan.name for scan in photo.scans.values()}
        numbers, number = [_number(other) for other in files], _number(file)
        # Rotation and crop refer to the first scan. If they were changed since, it goes last.
        if number not in numbers and (is_same or number > min(numbers, default=number)):
            if is_same:
                sidecar["master"] = _named(details["master"], details["photo"], title)
        else:
            number = self.library.next_number(numbers)
        path = self.library.path(name, f"{title}-{number}{Path(file).suffix}")
        if details["entry"]:
            sidecar.setdefault("scans", []).append({**details["entry"], "file": path.name})
        own_master = details.get("file_of_master")
        with self._change(masters=[name]) as change:
            change.move(trash.file(key, file), path)
            if own_master and (photo.master or files):  # there is a new one, or will be
                self._drop_master(change, key, details)
            elif own_master:
                place = title + own_master.removeprefix(details["photo"])
                change.move(trash.file(key, own_master), path.with_name(place))
            self._put_sidecar(change, photo, sidecar)
            trash.remove(change, key)
        self._emptied.pop(name, None)
        self._ask_rebuild(name)
        self._message("restored", file=self.library.name(path))

    @staticmethod
    def _details_of_master(photo: Photo, sidecar: Sidecar) -> dict:
        """Of one that goes to the trash. It tells later if the app can make it again."""
        file = {key: sidecar[key] for key in MASTER_FILE if key in sidecar}
        return {"file_of_master": photo.master.name, **file}

    def _drop_master(self, change: Change, key: str, details: dict) -> None:
        """There is a newer one than that in the trash."""
        path = self.library.trash.file(key, details["file_of_master"])
        change.discard(path, is_version=_is_own(path, details))

    def _has_only_master(self, photo: Photo) -> bool:
        """Whether some of the scans are gone that the master was made from. Another scan would
        take its place then, and nobody could make it again."""
        if not photo.master:
            return False
        return not photo.scans or _lacks_raws(photo, self.library.read_sidecar(photo))

    def _restore_as_photo(self, key: str, details: dict, *, instead_of: str = "") -> None:
        """The scan becomes a photo, with its old name if it is free. Its photo is gone, or it has
        no raw scans any more and is ``instead_of`` which it was scanned."""
        trash, old = self.library.trash, details["photo"]
        name = self.library.free_name(inside(folder_of(key), old))
        title, master = title_of(name), details.get("master", {})
        own_master = details.get("file_of_master")
        if not own_master:  # its master showed other scans as well
            master = {option: master[option] for option in MASTER_OPTIONS if option in master}
        master = {**_named(master, old, title)}
        for passing in ("first", "empty"):
            master.pop(passing, None)
        path = self.library.path(name, title + details["scan"].removeprefix(old))
        sidecar: Sidecar = {"master": master, "scans": [{**details["entry"], "file": path.name}]}
        if "id" in details and not instead_of:  # other scans of the photo find it with this
            sidecar["id"] = details["id"]
        sidecar |= {key: details[key] for key in MASTER_FILE if key in details}
        if not details["entry"]:
            del sidecar["scans"]
        with self._change(masters=[] if own_master else [name]) as change:
            image = None
            change.move(trash.file(key, details["scan"]), path)
            if own_master:
                image = title + own_master.removeprefix(old)
                change.move(trash.file(key, own_master), path.with_name(image))
            self.library.put_sidecar(change, name, sidecar, None, image)
            trash.remove(change, key)
        if not own_master:
            self._ask_rebuild(name)
        if instead_of:
            self._message("restored_apart", name=name, photo=instead_of)
        else:
            self._message("restored", file=name)

    def _leave_in_trash(
        self, change: Change, key: str, kind: str, left: dict, files: Iterable[str]
    ) -> None:
        """Some of a deletion is back, the rest can still be restored."""
        known = self.library.trash.deletion(key).files
        sizes = {file: list(known[file]) for file in files if file in known}
        self.library.trash.add(change, key, {kind: left, "files": sizes})

    # --- Moving to other folders -------------------------------------------------------

    def move(self, names: Iterable[str], folder: str, shown: dict[str, str] | None = None) -> None:
        """Move photos to another folder. They get other names if there are some with theirs."""
        with self._lock:
            names = sorted(self._from_one_folder(names))
            if not self.library.is_folder(folder):
                raise RequestError("folder_gone", folder=folder)
            if folder_of(names[0]) == folder:
                return
            if shown is not None:
                self._check_shown(self._photos(names), shown)
            key = f"move-{uuid4().hex}"
            moved = self._move(names, folder)
            self._moves[key] = folder, {photo: name for name, (_, photo) in moved.items()}
        if len(moved) == 1:
            ((name, _),) = moved.values()
            self._message("moved", key, name=title_of(name), folder=folder)
        else:
            self._message("moved_photos", key, n=len(moved), folder=folder)
        self.emit_photos()

    def _move(
        self, names: list[str], folder: str, wanted: dict[str, str] | None = None
    ) -> dict[str, tuple[str, str]]:
        """All files of the photos and what was deleted of them, or nothing.

        ``wanted`` are the names that they shall get. Returns their new names and their ids.
        """
        photos = {photo.name: photo for photo in self._photos(names)}
        read = at_once(self.library.read_sidecar, photos.values())
        sidecars = dict(zip(photos, read, strict=True))
        titles = [title_of(wanted[name] if wanted else name) for name in names]
        new_names = self.library.free_names([inside(folder, title) for title in titles])
        ids = [_identify(sidecars[name]) for name in names]
        moved = dict(zip(names, zip(new_names, ids, strict=True), strict=True))
        unfinished = [moved[name][0] for name in names if name in self._unfinished]
        with self._change("cannot_move", masters=unfinished) as change:
            new_keys, pictures = self._take_trash_along(change, folder, photos, sidecars, moved)
            for name in photos:
                self._rename_entries(sidecars[name], name, moved[name][0])
            self.library.rename(
                change, [(photos[name], moved[name][0], sidecars[name]) for name in photos]
            )
        for old, new, size, changed in pictures:
            with contextlib.suppress(OSError):
                self.previews.followed(old, new, size, changed)
        self._new_keys += new_keys.items()
        for name, (new_name, _) in moved.items():
            self._follow(name, new_name)
        return moved

    def _take_trash_along(
        self,
        change: Change,
        folder: str,
        photos: dict[str, Photo],
        sidecars: dict[str, Sidecar],
        moved: dict[str, tuple[str, str]],
    ) -> tuple[dict[str, str], list[tuple]]:
        """What was deleted of a photo has to find it later, so it goes to the same folder.

        Returns the new keys of deletions, and the pictures that are shown for them.
        """
        trash, old_folder = self.library.trash, folder_of(next(iter(photos)))
        by_id = {sidecar["id"]: name for name, sidecar in sidecars.items()}
        by_scans = {
            tuple(places): name
            for name, sidecar in sidecars.items()
            if (places := _places(sidecar.get("scans", [])))
        }
        new_keys, pictures = {}, []
        is_left = bool(self.library.photos(old_folder).keys() - photos.keys())
        for deletion in trash.deletions(old_folder):
            key, details = deletion.key, deletion.details
            if "photos" in details or key in self._erasing:
                continue
            if "versions" in details and is_left:
                continue
            new_key = trash.free_key(folder, key)
            if "versions" in details:  # otherwise the empty folder could not be deleted
                trash.move(change, key, new_key, details, deletion.files)
                trash.remove(change, key)
                continue
            places = self.library.folder / old_folder, self.library.folder / folder
            if "raws" not in details:
                if details.get("id") not in by_id:
                    continue
                trash.move(change, key, new_key, details, deletion.files)
                trash.remove(change, key)
                shown = details.get("note") or details["scan"]
                if shown in deletion.files:
                    old, new = (place / shown for place in places)
                    pictures.append((old, new, *deletion.files[shown]))
            else:
                raws = details["raws"]
                own = {
                    title: by_scans[scans]
                    for title, one in raws.items()
                    if (scans := tuple(_places(one["scans"]))) in by_scans
                }
                if not own:
                    continue
                files = [file for title in own for file in raws[title]["files"]]
                name, picture = next(iter(own.values())), details["picture"]
                if master := photos[name].master:
                    shown = title_of(moved[name][0]) + master.name.removeprefix(title_of(name))
                    picture = [shown, *size_and_time(master)]
                part = {
                    "raws": {title: raws[title] for title in own},
                    "picture": picture,
                    "files": {file: list(deletion.files[file]) for file in files},
                }
                trash.move(change, key, new_key, part, files)
                if left := {title: one for title, one in raws.items() if title not in own}:
                    rest = [file for one in left.values() for file in one["files"]]
                    self._leave_in_trash(change, key, "raws", left, rest)
                    continue
                trash.remove(change, key)
            new_keys[key] = new_key
        return new_keys, pictures

    def _move_back(self, key: str) -> None:
        """Only if all photos are still there. They are known by their ids, not by their names."""
        now, wanted = self._moves[key]
        found: dict[str, str] = {}
        for name, photo in self.library.photos(now).items():
            with contextlib.suppress(RequestError):
                if (own := self.library.read_sidecar(photo).get("id")) in wanted:
                    found[name] = wanted[own]
        folder = folder_of(next(iter(wanted.values())))
        is_complete = sorted(found.values()) == sorted(wanted.values())
        if not is_complete or not self.library.is_folder(folder):
            raise RequestError("cannot_undo")
        moved = self._move(sorted(found), folder, found)
        del self._moves[key]
        restored = [new_name for new_name, _ in moved.values()]
        if len(restored) == 1:
            self._message("restored", file=restored[0])
        else:
            self._message("restored_photos", n=len(restored))
        self.emit_photos()

    # --- Raw scans ---------------------------------------------------------------------

    def _check_raws(self, photo: Photo) -> None:
        is_waiting = photo.name in self._waiting
        if not is_waiting and _lacks_raws(photo, self.library.read_sidecar(photo)):
            raise RequestError("raws_gone", name=photo.name)

    def _raws_state(
        self, photo: Photo, sidecar: Sidecar, files: dict[str, tuple[int, int]]
    ) -> str | None:
        """Whether the raw scans can be deleted: "ready", or the reason why not.

        They are "gone" already if some that the master was made from are not there any more.
        """
        name = photo.name
        if name not in self._waiting and _lacks_raws(photo, sidecar):
            return "gone"
        if not photo.scans:
            return None
        if self._is_busy(name) or name in self._expected():
            return "busy"
        return self._why_not(photo, sidecar, files) or "ready"

    def _why_not(
        self, photo: Photo, sidecar: Sidecar, there: dict[str, tuple[int, int]]
    ) -> str | None:
        """Nothing is deleted if there is any doubt that the master is finished, and that it is the
        one that was made from these scans. ``there`` has the sizes and times of the files."""
        entries, master = sidecar.get("scans", []), sidecar.get("master", {})
        files = sorted(path.name for path in photo.scans.values())
        if sidecar.get("keep_scans"):
            return "kept"
        if not photo.master or "first" in master or photo.name in self._unfinished:
            return "no_master"
        if self._made[photo.name] != self._changes[photo.name]:
            return "no_master"  # it could not be made
        if any(entry.get("used") is False for entry in entries):
            return "unused"
        is_known = sorted(entry["file"] for entry in entries) == files
        if photo.extra or not is_known or sorted(master.get("combined_from", [])) != files:
            return "unclear"
        written = {entry["file"]: entry.get("written", []) for entry in entries}
        written[photo.master.name] = sidecar.get("master_file", [])
        if "master_digest" not in sidecar or any(len(file) != 2 for file in written.values()):
            return "unproven"
        if not all(name in there and is_same(there[name], file) for name, file in written.items()):
            return "changed"
        # If making it has failed before a restart, the crop is newer than the picture.
        crop, size = sorted(master.get("crop_mm", [])[2:]), sorted(master.get("size_mm", []))
        if len(crop) != 2 or len(size) != 2:
            return "unclear"
        if any(abs(a - b) > 0.3 for a, b in zip(crop, size, strict=True)):
            return "no_master"
        if "cut_off" in _to_check(sidecar):
            return "cut_off"
        if master.get("check_crop"):
            return "check_crop"
        if "more" in _to_check(sidecar):  # it is only in the file of the camera
            return "more"
        return "check_turn" if master.get("check_turn") else None

    def delete_raws(
        self,
        names: Iterable[str],
        shown: dict[str, str] | None = None,
        originals: Collection[str] = (),
    ) -> None:
        """Move the scans of finished photos to the trash. The masters stay as they are. Photos that
        do not have the version any more that was shown keep their scans, and also those with files
        of a camera, unless they are among the ``originals``. Such a file may show a whole page."""
        with self._lock:
            names = self._from_one_folder(names)
            if not self.library.is_folder(folder_of(names[0])):
                raise RequestError("folder_gone", folder=folder_of(names[0]))
            if self._tidied:
                raise RequestError("still_working")
            free = [n for n in names if not self._is_busy(n) and n not in self._expected()]
            self._tidied = set(free)  # nothing may change them until this is done
            self._moving.update(free)
        self._start(self._tidying, self._delete_raws, names, free, shown, {*originals})

    def _delete_raws(
        self,
        names: list[str],
        free: list[str],
        shown: dict[str, str] | None,
        originals: set[str],
    ) -> None:
        folder, ready = folder_of(names[0]), {}

        def tell(done: int) -> None:
            state = {"folder": folder, "done": done, "total": len(free)}
            self.emit({"type": "tidying", **state})

        try:
            photos = self.library.photos(folder)
            infos: dict[Path, tuple[int, int]] = {}  # of the files when they were checked

            def check(name: str) -> tuple[Photo, Sidecar] | None:
                photo = photos.get(name)
                if not photo or not photo.scans or not photo.master:
                    return None
                files = {
                    path: _info_or_none(path) for path in [photo.master, *photo.scans.values()]
                }
                if None in files.values():
                    return None
                sidecar = self.library.read_sidecar(photo)
                if self._why_not(photo, sidecar, {path.name: files[path] for path in files}):
                    return None
                if name not in originals and any("view" in one for one in sidecar["scans"]):
                    return None
                if images.digest(photo.master) != sidecar["master_digest"]:
                    return None
                if shown is not None and self._version_now(photo) != shown.get(name):
                    return None
                infos.update(files)
                return (photo, sidecar) if images.is_complete(photo.master) else None

            tell(0)
            for number, (name, found) in enumerate(zip(free, at_once(check, free), strict=True)):
                tell(number)
                if found:
                    ready[name] = found
            with self._lock:  # everything may have changed since, this took a while
                now = self.library.photos(folder)
                names_now = {name: photo.files for name, photo in now.items() if not photo.extra}
                same = {name for name in ready if names_now.get(name) == ready[name][0].files}
                paths = [path for name in same for path in names_now[name] if path in infos]
                changed = {
                    path
                    for path, file in zip(paths, at_once(_info_or_none, paths), strict=True)
                    if file != infos[path]
                }
                ready = {
                    name: found
                    for name, found in ready.items()
                    if name in same and changed.isdisjoint(found[0].files)
                }
                key = self._raws_to_trash(folder, ready, infos) if ready else None
            if ready:
                first = next(iter(ready))
                many = "" if len(ready) == 1 else "_many"
                self._message(f"raws_deleted{many}", key, n=len(ready), name=first)
        finally:
            with self._lock:
                self._moving.difference_update(free)
                self._tidied = set()
            tell(len(free))
        if left := [name for name in names if name not in ready]:
            many = "" if len(left) == 1 else "_many"
            self._message(f"raws_left{many}", n=len(left), name=left[0])

    def _raws_to_trash(
        self,
        folder: str,
        photos: dict[str, tuple[Photo, Sidecar]],
        infos: dict[Path, tuple[int, int]],
    ) -> str:
        files, details = [], {}
        for name, (photo, sidecar) in photos.items():
            files += photo.scans.values()
            master = sidecar["master"]
            details[title_of(name)] = {
                "files": [path.name for path in photo.scans.values()],
                "scans": sidecar["scans"],
                "master": {key: master[key] for key in MASTER_OPTIONS if key in master},
            }
            self._references.pop(name, None)
        master = next(iter(photos.values()))[0].master
        info = master.stat()
        picture = [master.name, info.st_size, info.st_mtime_ns]
        key = self.library.trash.new_key(folder)
        with self._change("cannot_delete", name=folder) as change:
            for photo, _ in photos.values():
                for path in (photo.master, *photo.scans.values()):
                    change.expect(path, infos[path])
            self.library.trash.put(change, key, files, {"raws": details, "picture": picture})
        return key

    def _restore_raws(self, key: str, details: dict) -> None:
        """Only to the photos from which they come, and only if these have no other scans."""
        folder, trash = folder_of(key), self.library.trash
        photos = self.library.photos(folder)
        by_scans = {}
        for name, photo in photos.items():
            with contextlib.suppress(RequestError):  # nobody knows what belongs to it
                if places := _places(self.library.read_sidecar(photo).get("scans", [])):
                    by_scans.setdefault(tuple(places), []).append(name)
        left, restored, new = dict(details["raws"]), [], []
        with self._change() as change:
            for title, raws in details["raws"].items():
                names = by_scans.get(tuple(_places(raws["scans"])), [])
                own_name = inside(folder, title)
                name = own_name if own_name in names else next(iter(names), None)
                if name and (photos[name].scans or self._is_busy(name)):
                    continue
                is_new = not name
                name = name or self.library.free_name(own_name, new)
                files = {file: title_of(name) + file.removeprefix(title) for file in raws["files"]}
                paths = {file: self.library.path(name, place) for file, place in files.items()}
                if any(map(change.is_there, paths.values())):
                    continue
                for file, path in paths.items():
                    change.move(trash.file(key, file), path)
                if is_new:  # the photo is gone, so they become one
                    scans = [{**entry, "file": files[entry["file"]]} for entry in raws["scans"]]
                    sidecar = {"master": raws["master"], "scans": scans}
                    self.library.put_sidecar(change, name, sidecar, None)
                    self._note_unfinished(name)
                    new.append(name)
                restored.append(name)
                del left[title]
            if left and restored:
                files = [file for raws in left.values() for file in raws["files"]]
                self._leave_in_trash(change, key, "raws", left, files)
            elif not left:
                trash.remove(change, key)
        for name in new:
            self._ask_rebuild(name)
        if left:
            self._message("raws_not_restored", names=[inside(folder, title) for title in left])
        if restored:
            many = "" if len(restored) == 1 else "_many"
            self._message(f"raws_restored{many}", n=len(restored), name=restored[0])

    # --- The trash ---------------------------------------------------------------------

    def trash_state(self, folder: str) -> list[dict]:
        """Every deletion in a folder, the newest first. No picture is read for this."""
        if not self.library.is_folder(folder):
            raise RequestError("folder_gone", folder=folder)
        states, days = [], defaultdict(list)
        for deletion in self.library.trash.deletions(folder):
            if "versions" in deletion.details:
                days[f"{deletion.time:%Y-%m-%d}"].append(deletion)
            else:
                states.append(self._deletion_state(deletion))
        for day, versions in days.items():  # one entry for all of a day, it is the last one there
            states.append(
                {
                    "key": f"versions-{day}",
                    "entries": {one.key: one.version for one in versions},
                    "kind": "versions",
                    "n": sum(len(one.files) for one in versions),
                    "deleted": f"{day} 00:00:00",
                    "days_left": min(one.days_left for one in versions),
                    "bytes": sum(one.size for one in versions),
                    "picture": None,
                }
            )
        return sorted(states, key=lambda state: state["deleted"], reverse=True)

    @_alone
    def restore_versions(self, entries: Iterable[str], title: str) -> None:
        """Put earlier versions as files into a new folder, by their keys. Nothing is replaced."""
        trash, keys = self.library.trash, sorted(map(self._key_now, entries))
        folder = folder_of(keys[0])
        if any(folder_of(key) != folder for key in keys):
            raise RequestError("cannot_undo")
        for key in keys:
            self._deleted(key, is_version=True)
        try:
            for key in keys:
                trash.check(key)
            deletions = [trash.deletion(key) for key in keys]
        except OSError as error:
            raise RequestError("cannot_restore") from error
        name = self._free_folder(folder, title)
        place, taken = self.library.folder / name, set()
        with self._change("cannot_restore") as change:
            change.make_folder(place)
            for one in deletions:
                for file in one.files:
                    path = place / _version_name(file, one.time, taken)
                    change.move(trash.file(one.key, file), path)
                trash.remove(change, one.key)
        one = "_one" if len(taken) == 1 else ""
        self._message(f"versions_restored{one}", n=len(taken), folder=name)
        self.emit_photos()

    def _free_folder(self, folder: str, title: str) -> str:
        """The name of a new folder, with a number if there is one already."""
        for number in count(1):
            try:
                own_title = title if number == 1 else f"{title} ({number})"
                return self.library.new_folder_name(inside(folder, "new"), own_title)
            except FileExistsError:
                continue
            except ValueError as error:
                raise RequestError("invalid_name") from error
        raise AssertionError

    def _deletion_state(self, deletion: Deletion) -> dict:
        details, state = deletion.details, {}
        if "photos" in details:
            photos = details["photos"]
            first = next(iter(photos), "")
            state = {"kind": "photos", "photo": first, "n": len(photos)}
            shown = photos.get(first, [None])[0]
            known = deletion.files.get(shown)
        elif "raws" in details:
            raws = details["raws"]
            state = {"kind": "raws", "photo": next(iter(raws), ""), "n": len(raws)}
            shown, *known = details["picture"]
        else:
            kind = "note" if "note" in details else "scan"
            shown = details[kind]
            state = {"kind": kind, "photo": details["photo"], "number": _number(shown)}
            known = deletion.files.get(shown)
        path = self.library.folder / folder_of(deletion.key)
        return {
            "key": deletion.key,
            "entries": {deletion.key: deletion.version},
            "deleted": deletion.time.isoformat(sep=" ", timespec="seconds"),
            "days_left": deletion.days_left,
            "bytes": deletion.size,
            "picture": known and self.previews.kept(path / shown, *known),
            **state,
        }

    def erase(self, entries: dict[str, str]) -> None:
        """Delete exactly these entries of the trash forever, by their keys and versions.

        This is what was shown with the question. Whatever has changed since stays there.
        """
        with self._lock:
            now = {self._key_now(key): version for key, version in entries.items()}
            trash, is_folder = self.library.trash, self.library.is_folder
            there = [key for key in now if is_folder(folder_of(key)) and trash.is_there(key)]
            free = [
                key
                for key in there
                if not self._is_needed(key) and self._version_of_deletion(key) == now[key]
            ]
            if not free:
                is_needed = any(map(self._is_needed, there))
                raise RequestError("still_working" if is_needed else "trash_has_changed")
            self._erasing.update(free)  # they cannot be restored meanwhile
        self._erase(free)
        if left := len(there) - len(free):
            self._message("erased_some", n=left)
        else:
            self._message("erased")
        self.emit_photos()

    def _version_of_deletion(self, key: str) -> str | None:
        try:
            return self.library.trash.deletion(key).version
        except (OSError, yaml.YAMLError, AttributeError):
            return None

    def _is_needed(self, key: str) -> bool:
        """A master that is being made may take its rotation and crop from a scan in the trash."""
        with self._lock:
            return any(key in self._deletions.get(name, []) for name in self._waiting)

    def _erase(self, keys: list[str]) -> None:
        """Nothing waits for this."""
        try:
            with self._lock:
                self._check_open()
                self.library.changes.settle()  # it may need them
            for key in keys:
                self.library.trash.erase(key)
                self.library.changed(self.library.folder / folder_of(key) / ".trash" / "erased")
        except (OSError, yaml.YAMLError) as error:
            log.warning("cannot erase the trash: %s", error)
            self.emit_photos()
            raise RequestError("cannot_erase") from error
        finally:
            with self._lock:
                self._erasing.difference_update(keys)

    @staticmethod
    def _take_out(photo: Photo, sidecar: Sidecar, path: Path) -> ScanEntry:
        """Remove a scan from the sidecar, what happens to the file comes next."""
        entries = {entry["file"]: entry for entry in sidecar.get("scans", [])}
        entry = entries.pop(path.name, {})
        sidecar["scans"] = list(entries.values())
        master = sidecar.setdefault("master", {})
        if path == next(iter(photo.scans.values())) and "crop_mm" in master:
            master.setdefault("first", {"file": path.name, "entry": entry})
        return entry

    def split(self, name: str, file: str) -> None:
        """Make a scan or a note a photo of its own. The masters follow in the background."""
        if self.library.path(name, file) in self._photo(name, calculating=True).notes.values():
            return self._split_note(name, file)
        with self._lock:
            photo = self._photo(name)
            self._check_raws(photo)
            path = next((path for path in photo.scans.values() if path.name == file), None)
            if not path or len(photo.scans) < 2:
                raise RequestError("unknown_photo", name=file)
            new_name = self._split(photo, path)
        self._message("split", file=self.library.name(path), name=new_name)

    def _split(self, photo: Photo, path: Path, *, is_other: bool = False) -> str:
        """Returns the name of the new photo. ``is_other`` tells that it shows something else."""
        name = photo.name
        sidecar = self.library.read_sidecar(photo)
        options = MASTER_OPTIONS if is_other else (*MASTER_OPTIONS, "freshen")
        master = sidecar.get("master", {})
        new_master = {key: master[key] for key in options if key in master}
        entry = self._take_out(photo, sidecar, path)
        new_name = self.library.free_name(self._next_name(folder_of(name)))
        new_path = path.with_name(f"{title_of(new_name)}-1{path.suffix}")
        if sidecar["master"].get("first", {}).get("file") == path.name:
            sidecar["master"]["first"]["file"] = new_path.name
        if entry.get("used"):  # its direction is already known
            new_master |= {"turn": entry.get("turn", 0), "check_turn": False}
        scans = [{**entry, "file": new_path.name}] if entry else []
        new_sidecar = {"master": new_master, "scans": scans}
        if not is_other:
            new_sidecar["tags"] = sidecar.get("tags", [])
            new_sidecar["keep_scans"] = sidecar.get("keep_scans", False)
            sidecar.pop("done", None)  # somebody has to look at both
        # The master does not change if the scan is not in it.
        changed = [new_name] if entry.get("used") is False else [name, new_name]
        with self._change(masters=changed) as change:
            change.move(path, new_path)
            self.library.put_sidecar(change, new_name, new_sidecar, None)
            self._put_sidecar(change, photo, sidecar)
        for one in changed:
            self._ask_rebuild(one)
        self.emit_photos()
        return new_name

    def _judge(self, name: str, sidecar: Sidecar, added: dict[str, str | None]) -> None:
        """What new scans mean for a photo. ``added`` tells how every scan has come."""
        for entry in sidecar["scans"]:
            if added[entry["file"]] == "by_hand" and not entry["used"]:
                self._leave(name, entry["file"])
        used = [entry for entry in sidecar["scans"] if entry["used"]]
        is_whole = any(added[one["file"]] and not one.get("cut_off") for one in used)
        if is_whole and not sidecar["master"].get("edited"):
            for entry in used:
                if entry.get("cut_off"):
                    self._replace_cut_off(name, entry["file"])

    def _replace_cut_off(self, name: str, file: str) -> None:
        """The photo was placed again, now as a whole."""
        photo = self._photo(name, calculating=True)
        path = self.library.path(name, file)
        if path not in photo.scans.values() or len(photo.scans) < 2:
            return
        key = self._delete_scan(photo, self.library.read_sidecar(photo), path)
        self._message("cut_off_replaced", key, name=name)

    def _leave(self, name: str, file: str) -> None:
        """A scan that was added by hand shows another photo, so it becomes one."""
        path = self.library.path(name, file)
        photo = self.library.photo(name)
        if path not in photo.scans.values() or len(photo.scans) < 2:
            return
        new_name = self._split(photo, path, is_other=True)
        key = f"left-{uuid4().hex}"
        self._left[key] = name, new_name
        self._message("scan_left", key, name=name, new=new_name)

    def _return(self, name: str, new_name: str) -> None:
        """It belongs to the photo although it looks different."""
        photos = self.library.photos(folder_of(name))
        if name not in photos or new_name not in photos:
            raise RequestError("cannot_undo")
        for one in (name, new_name):
            self._check_raws(self._photo(one, calculating=True))
        change, is_waiting = self._changes[new_name] + 1, new_name in self._waiting
        self._merge(name, new_name, is_back=True)
        if is_waiting:  # its master is being made, this ends it
            self._waiting.add(new_name)  # no second job for this name until then
            self._changes[new_name] = self._made[new_name] = change

    @_alone
    def _split_note(self, name: str, file: str) -> None:
        """A photo was scanned as a note by mistake. Its picture is corrected already."""
        photo = self._photo(name, calculating=True)
        path = self.library.path(name, file)
        if path in self._unsaved or path not in photo.notes.values():
            raise RequestError("photo_busy", name=name)
        sidecar = self.library.read_sidecar(photo)
        entries = {entry["file"]: entry for entry in sidecar.get("note_scans", [])}
        entry = entries.pop(file, None) or {"dpi": self._dpi_of(path)}
        for read in ("dates", "text", "known_text", "finished"):
            entry.pop(read, None)
        new_name = self.library.free_name(self._next_name(folder_of(name)))
        new_path = path.with_name(f"{title_of(new_name)}-1{path.suffix}")
        finish = self.settings.photo
        master = {"cut_border": finish.cut_border, "detect_turn": finish.turn}
        master |= {"remove_streaks": False, "even_light": "view" in entry}
        new_sidecar = {"master": master, "scans": [{**entry, "file": new_path.name}]}
        sidecar["note_scans"] = list(entries.values())
        with self._change(masters=[new_name]) as change:
            change.move(path, new_path)
            self.library.put_sidecar(change, new_name, new_sidecar, None)
            self._put_sidecar(change, photo, sidecar)
        self._ask_rebuild(new_name)
        self._message("split", file=self.library.name(path), name=new_name)
        self.emit_photos()

    # --- Notes that belong to another photo --------------------------------------------

    @_alone
    def move_note(
        self, name: str, file: str, target: str, shown: dict[str, str] | None = None
    ) -> str:
        """Give a scanned note to another photo in the folder. Returns the new name of its file.

        ``shown`` are the versions of both photos that somebody has seen.
        """
        if target == name or folder_of(target) != folder_of(name):
            raise RequestError("unknown_photo", name=target)
        photos = self._photos([name, target], calculating=[name, target])
        self._check_shown(photos, shown)
        number = next((n for n, path in photos[0].notes.items() if path.name == file), None)
        if number is None:
            raise RequestError("unknown_photo", name=file)
        if photos[0].notes[number] in self._unsaved:
            raise RequestError("photo_busy", name=name)
        sidecars = [self.library.read_sidecar(photo) for photo in photos]
        for photo, sidecar in zip(photos, sidecars, strict=True):
            self._enter_waiting(photo, sidecar)
        ids = tuple(map(_identify, sidecars))
        entries = {entry["file"]: entry for entry in sidecars[0].get("note_scans", [])}
        entry = entries.get(file, {})
        texts = {key: entry[key] for key in ("text", "known_text") if key in entry}
        before = list(map(_dating, sidecars))
        place = self._carry_note(
            photos, sidecars, number, self.library.next_number(photos[1].notes)
        )
        dates = list(zip(before, map(_dating, sidecars), strict=True))
        numbers = number, _number(place.name)
        key = f"note-{uuid4().hex}"
        self._moved_notes[key] = MovedNote(
            (name, target), ids, numbers, _capture({**entry, "file": ""}), texts, dates
        )
        self._message("note_moved", key, name=target)
        self.emit_photos()
        return place.name

    def _carry_note(
        self,
        photos: list[Photo],
        sidecars: list[Sidecar],
        number: int,
        new_number: int,
        settle: Callable[[], None] = lambda: None,
    ) -> Path:
        """Move a note from the first photo to the second one, with what was read on it.

        A date that the app has entered because of this note goes along, by the same rules as if the
        note was scanned just now. ``settle`` may still change the sidecars before they are saved.
        """
        (photo, target), (sidecar, other) = photos, sidecars
        before, path = list(map(_texts, sidecars)), photo.notes[number]
        start = f"{title_of(target.name)}-note"
        place = self._free_place(path.with_name(f"{start}-{new_number}{path.suffix}"))
        entries = {entry["file"]: entry for entry in sidecar.get("note_scans", [])}
        entry = entries.pop(path.name, None)
        sidecar["note_scans"] = list(entries.values())
        if entry is not None:
            entry["file"] = place.name
            if "known_text" in entry:  # nobody has taken or refused it for this photo
                entry.setdefault("text", entry.pop("known_text"))
            notes = [*other.get("note_scans", []), entry]
            other["note_scans"] = sorted(notes, key=lambda one: _number(one["file"]))
            day = sidecar.get("taken")
            is_entered = day and day == sidecar.get("stamped") and day in entry.get("dates", [])[:1]
            if is_entered and not any(day in one.get("dates", []) for one in entries.values()):
                _set_taken(sidecar, "")
                if _suggested(other) == [day] and not other.get("taken"):
                    other.update(taken=day, stamped=day)
        settle()
        self._save_texts(list(zip(photos, sidecars, before, strict=True)), (path, place))
        return place

    def _return_note(self, key: str) -> None:
        """Undo that a note was moved. What somebody has entered since stays."""
        moved = self._moved_notes[key]
        names, (number, new_number) = moved.photos, moved.numbers
        if folder_of(names[0]) != folder_of(names[1]) or None in self._there(names).values():
            raise RequestError("cannot_undo")
        photo, target = self._photos(names, calculating=names)
        sidecar, other = map(self.library.read_sidecar, (photo, target))
        self._enter_waiting(photo, sidecar)
        self._enter_waiting(target, other)
        path = target.notes.get(new_number)
        entries = {entry["file"]: entry for entry in other.get("note_scans", [])}
        entry = entries.get(path.name, {}) if path else {}
        is_same = path and _capture({**entry, "file": ""}) == moved.capture
        if not is_same or (sidecar.get("id"), other.get("id")) != moved.ids:
            raise RequestError("cannot_undo")
        if number in photo.notes:
            number = self.library.next_number(photo.notes)
        dates = [
            was if _dating(one) == then != was else None
            for one, (was, then) in zip((sidecar, other), moved.dates, strict=True)
        ]

        def settle() -> None:
            """Everything that nobody has changed is as it was."""
            if moved.texts:
                for text in ("text", "known_text"):
                    entry.pop(text, None)
                entry.update(moved.texts)
            for one, was in zip((sidecar, other), dates, strict=True):
                if was is not None:
                    one.pop("stamped", None)
                    one.update({"taken": "", **was})

        self._carry_note([target, photo], [other, sidecar], new_number, number, settle)
        del self._moved_notes[key]
        self._message("undone")
        self.emit_photos()

    # --- Several photos in one scan ----------------------------------------------------

    def separate(
        self,
        name: str,
        file: str,
        line: list[float] | None = None,
        version: str | None = None,
        scans_id: str | None = None,
    ) -> None:
        """Look for several photos in a saved scan, as if it had just been scanned.

        Or cut it along a ``line`` that somebody has drawn on this ``version`` of the file. These
        are two points on it, from 0 to 1 across and down. ``scans_id`` tells which photo was meant.
        """
        with self._lock:
            old, name = name, self._name_now(name, scans_id)
            file = _file_now(file, old, name)
            self._check_raws(self._photo(name))
            scans = self._photo(name).scans.values()
            path = next((path for path in scans if path.name == file), None)
            if not path:
                raise RequestError("unknown_photo", name=file)
            if version is not None and not _has_version(path, version):
                raise RequestError("changed_meanwhile", name=file)
            need, most = self._memory_for([path]), all_memory()
            if need >= most:
                gigabytes = {"need": math.ceil(need / 1e9), "most": math.floor(most / 1e9)}
                raise RequestError("too_large", name=name, **gigabytes)
            cut = Separation(path, line, need, size_and_time(path))
            self._moving.add(name)
            self._separations[name] = cut
        self._start(self._separating, self._show_parts, name, cut)

    # First the parts are shown, as the preview of the scan has them. Until all of them have their
    # files, the scan stays where it is, and the parts that become other photos wait like new scans.

    def _show_parts(self, name: str, cut: Separation) -> None:
        try:
            with self._told_if_failing(name):
                photo = self.library.photo(name)
                sidecar = self.library.read_sidecar(photo)
                entry = self._entries(sidecar, [cut.path])[0]
                if "view" in entry:
                    with self._masters.room(cut.need, PATIENCE):
                        scan = self._load_scan(cut.path, entry, {})
                        parts = self._parts_of(scan, entry, cut.line)
                        pieces = list(self._photographed(cut.path, entry, parts))
                else:
                    scan = self._prepare(*self._from_preview(cut.path, entry), True, True)
                    parts = self._parts_in(scan, entry, cut.line)
                    pieces = list(self._cut_out(scan, parts))
                if len(parts) > 1:
                    self._show_as_photos(photo, cut, entry, parts, pieces, scan.dpi)
                    return
                found = {"file": cut.path.name, "version": str(cut.read[1])}
                line = self._likely_line(scan, entry)
                self._message("only_one_photo", name=name, **found, line=line)
        finally:
            if not cut.parts:
                self._end_separation(name)

    def _from_preview(self, path: Path, entry: ScanEntry) -> tuple[np.ndarray, ScanEntry]:
        """A scan as it lay on the glass, from its preview, and the entry for that."""
        if not (preview := self.previews.get(path, LARGE)):
            with self._masters.room(self._memory_for([path]), PATIENCE):
                whole = self._read_scan(path, entry)
                preview = self.previews.make(whole, images.read_dpi(path))[LARGE]
                del whole
        height, width = images.read_shape(path)[:2]
        turn, dpi = entry.get("turn", 0), entry["dpi"]
        if turn % 180:
            height, width = width, height
        image = images.turned(np.ascontiguousarray(images.from_jpeg(preview)), turn // 90)
        dpi = image.shape[1] / width * dpi[0], image.shape[0] / height * dpi[1]
        return image, {**entry, "dpi": dpi}

    def _show_as_photos(
        self,
        photo: Photo,
        cut: Separation,
        entry: ScanEntry,
        parts: list[Part],
        pieces: list[np.ndarray],
        dpi: tuple[float, float],
    ) -> None:
        """``pieces`` are the pictures of the parts with this resolution, unless a camera has made
        them."""
        small = {} if "view" in entry else {"dpi": dpi}
        pieces = [(image, part.entry | small) for image, part in zip(pieces, parts, strict=True)]
        turn, own = entry.get("turn", 0), 0  # if there is nothing to compare it with
        if len(photo.scans) == 1:  # nothing tells which of them the photo has shown until now
            order = {id(one): n for n, (_, one) in enumerate(_as_read(pieces, turn))}
            ordered = sorted(zip(pieces, parts, strict=True), key=lambda one: order[id(one[0][1])])
            pieces, parts = map(list, zip(*ordered, strict=True))
        elif known := self._other_scan(photo, cut.path):
            likeness = [self._likeness(known, self._small(photo.name, *one)) for one in pieces]
            best = int(np.argmax(likeness))
            own = best if likeness[best] >= processing.SAME_PHOTO else None
        for part, (image, seen) in zip(parts, pieces, strict=True):
            size = [
                round(pixels / own_dpi * MM_PER_INCH, 1)
                for pixels, own_dpi in zip(image.shape[1::-1], seen["dpi"], strict=True)
            ]
            part.size_mm = size[::-1] if turn % 180 else size
            part.shown = self.previews.make(image, tuple(seen["dpi"]), -turn // 90)
        with self._lock:
            for number, (part, (image, seen)) in enumerate(zip(parts, pieces, strict=True)):
                self._version = part.version = max(time.time_ns(), self._version + 1)
                if number != own:
                    look = {"capture", "scanned"} & part.entry.keys()
                    part.waiting = Unsaved(
                        "photo",
                        np.ascontiguousarray(image),
                        {key: part.entry[key] for key in look}
                        | {"dpi": list(seen["dpi"]), "size_mm": part.size_mm},
                        {},
                        str(self.library.folder),
                        part.version,
                        self.library.usual.known,
                        folder_of(photo.name),
                        part_of=_capture(entry),
                    )
            waiting = [part.waiting for part in parts if part.waiting]
            if not all(self._keep(one) for one in waiting):  # what is entered would be lost
                for one in waiting:
                    self._shelf.remove(one)
                raise OSError("there is no place for the parts")
            for part in parts:
                self.previews.show(self.pending_path(part.version), part.shown)
            self._unassigned |= {one.version: one for one in waiting}
            cut.parts = parts
            self._masters.add(photo.name, cut.need)

    def _separate(self, name: str) -> None:
        """A job for the threads that make the masters."""
        cut, files = self._separations[name], []
        try:
            with self._staged(files):
                self._cut_and_assign(name, cut, files)
        except Unsettled:
            for part in cut.parts:
                if part.waiting:
                    part.waiting.is_unsure = True
            raise
        finally:
            self._end_separation(name)

    def _end_separation(self, name: str) -> None:
        with self._lock:
            cut = self._separations.pop(name)
            self._moving.discard(name)
            for part in cut.parts:
                self.previews.hide(self.pending_path(part.version))
                if part.version in self._unassigned:  # it has failed
                    self._give_back(part.waiting)
            if name in self._waiting:  # its master had to wait, both are jobs for this photo
                self._waiting.discard(name)
                self._ask_rebuild(name)

    def _give_back(self, part: Unsaved) -> None:
        """The scan is still there as a whole, so its photo gets what was entered for a part."""
        capture = _capture(part.entry)
        ended = self._ended[capture] = Ended(part.part_of)
        try:
            self._check_open()
            self.library.changes.settle()
            self._check_album(f"{part.place}/")
            if (part.is_unsure or part.is_old) and self._find_saved(part):
                ended.scan = capture  # only the answer was lost
            photo = self._photo_with(capture, part.place)
            if part.texts:
                self._describe_later(capture, part.place, part.texts, {})
        except (OSError, RequestError) as error:
            self._wait_with(part, error)
            return
        self._has_photo(part, photo)

    def _has_photo(self, part: Unsaved, photo: str) -> None:
        """A part is not shown by itself any more. What was scanned for it can be saved now."""
        followers = [one for one in self._unassigned.values() if one.after == part.version]
        self._belongs_to(part, photo)
        self._shelf.remove(part)
        for scan in followers:
            self._start(self._recognising, self._recognise, scan)

    def _cut_and_assign(self, name: str, cut: Separation, files: list[Path]) -> None:
        path, parts = cut.path, cut.parts
        sidecar = self.library.read_sidecar(self.library.photo(name))
        master = sidecar.get("master", {})
        options = {key: master[key] for key in MASTER_OPTIONS if key in master}
        self._write_parts(name, cut, self._entries(sidecar, [path])[0], files)
        self._assign(name, parts)
        with self._lock:
            key = self._replace_by_parts(name, path, cut.read, parts, options)
        names = list(dict.fromkeys(part.photo for part in parts))
        self._message("separated", key, names=names)

    def _write_parts(self, name: str, cut: Separation, entry: ScanEntry, files: list[Path]) -> None:
        """Give every part its file, next to its place."""
        path, turn, scan = cut.path, entry.get("turn", 0), None
        if "view" in entry:
            pieces = self._photographed(path, entry, cut.parts)
        else:
            scan = self._load_scan(path, entry, {})
            pieces = self._cut_out(scan, cut.parts)
        for part, image in zip(cut.parts, pieces, strict=True):
            part.file = staging(path.parent, path.suffix)
            files.append(part.file)
            dpi = tuple(part.entry["dpi"])
            part.small = self._small(name, image, part.entry)
            if scan:
                self._measure_part(scan, part, image)
                image, dpi = np.rot90(image, -turn // 90), dpi[:: -1 if turn % 180 else 1]
                self._copies.write(part.file, image, dpi, self._format(path))
            else:  # each gets the whole file, and only what is shown of it differs
                shutil.copyfile(path, part.file)
            part.pictures = self.previews.make(image, dpi)
            if turn:  # it lies like the scan, until its own master tells more
                part.entry["turn"] = turn
            own(part.file)
            set_time(part.file)

    def _other_scan(self, photo: Photo, path: Path) -> Scan | None:
        """Shows what the photo looks like without the scan that is separated."""
        scans = self.library.read_sidecar(photo).get("scans", [])
        entries = {entry["file"]: entry for entry in scans}
        for other in self.library.saved_scans(photo.name).values():
            if other != path and entries.get(other.name, {}).get("used"):
                entry = entries[other.name]
                if "view" in entry:
                    return self._small(photo.name, self._read_scan(other, entry), entry)
                image, seen = self._from_preview(other, entry)
                return self._small(photo.name, image, {**seen, "turn": 0})
        return None

    def _parts_of(
        self, scan: camera.Photographed, entry: ScanEntry, line: list[float] | None
    ) -> list[Part]:
        """The photos in a picture from a camera."""
        ends = _turned_line(line, entry.get("turn", 0)) if line else None
        kept = {key: entry[key] for key in (*RAW_DETAILS, *OF_CAMERA) if key in entry}
        return [
            Part(kept | own_entry | {"capture": uuid4().hex})
            for own_entry in camera.apart(scan, entry, ends)
        ]

    def _photographed(
        self, path: Path, entry: ScanEntry, parts: list[Part]
    ) -> Iterator[np.ndarray]:
        file = self._copies.read(path, _capture(entry)) if parts else None
        for part in parts:
            yield camera.shown(file, part.entry)

    def _parts_in(self, scan: Scan, entry: ScanEntry, line: list[float] | None) -> list[Part]:
        """The photos in a scan, the largest comes first. This can also be told from its preview."""
        whole = Area(0, 0, scan.width, scan.height)
        if line:
            ends = _turned_line(line, entry.get("turn", 0))
            points = tuple((x * scan.width, y * scan.height) for x, y in ends)
            parts = [
                self._part_at(entry, place, (points[0], side))
                for place, side in finding.halves(points, whole)
            ]
            positions = [part.entry.get("position_mm") for part in parts]
            if len(parts) == 2 and positions[0] and positions[0] == positions[1]:
                positions[1][1] = round(positions[1][1] + 0.01, 2)  # no two scans have the same
            covered = {
                id(part): finding.covered(_small_version(image, scan.dpi), finding.GAP_DPI).sum()
                for part, image in zip(parts, self._cut_out(scan, parts), strict=True)
            }
            return sorted(parts, key=lambda part: covered[id(part)], reverse=True)
        preview = scan.overview(finding.GAP_DPI)
        areas = [one.area for one in finding.find_photos(preview, finding.GAP_DPI)]
        areas.sort(key=lambda area: area.width * area.height, reverse=True)
        return [
            self._part_at(
                entry,
                finding.with_margin(
                    area, [other for other in areas if other != area], self.settings.margin, whole
                ),
            )
            for area in areas
        ]

    @staticmethod
    def _part_at(
        entry: ScanEntry, place: Area, edge: tuple[tuple[float, float], np.ndarray] | None = None
    ) -> Part:
        """What the entry of a scan is for one of the photos in it."""
        place = Area(*(round(value, 2) for value in astuple(place)))  # as it is written down
        own_entry = {key: entry[key] for key in RAW_DETAILS if key in entry}
        if "position_mm" in entry:
            left, top = entry["position_mm"]
            own_entry["position_mm"] = [round(left + place.left, 2), round(top + place.top, 2)]
        return Part(own_entry | {"capture": uuid4().hex}, place, edge)

    def _cut_out(self, scan: Scan, parts: list[Part]) -> Iterator[np.ndarray]:
        """Every part with the lid around it, without any change to the pixels. Of two sides of a
        line each is in the rectangle around it. What it has of the other side gets the colour of
        the lid."""
        dpi, whole = scan.dpi, Area(0, 0, scan.width, scan.height)
        lid = self._lid_along(scan) if any(part.edge for part in parts) else None
        for part in parts:
            image = _cut(scan.image, whole, part.place, dpi)
            if part.edge:
                image, first = image.copy(), round(part.place.left / MM_PER_INCH * dpi[0])
                _hide_beyond(
                    image, lid[first : first + image.shape[1]], part.place, dpi, *part.edge
                )
            yield image

    @staticmethod
    def _measure_part(scan: Scan, part: Part, image: np.ndarray) -> None:
        """Write down the streaks if the part has too little lid around it to measure them."""
        own_scan = Scan(image, scan.dpi)
        own_scan.measure_streaks()
        if own_scan.streaks is None and scan.streaks is not None:
            first = round(part.place.left / MM_PER_INCH * scan.dpi[0])
            own_scan.streaks = scan.streaks[first : first + image.shape[1]]
            part.entry["streaks"] = own_scan.pack_streaks()

    @staticmethod
    def _lid_along(scan: Scan) -> np.ndarray:
        """The colour of the lid in every column of a scan, with its streaks."""
        small = _small_version(scan.image, scan.dpi)
        colour = np.rint(finding.lid_colour(small, finding.GAP_DPI) * 65535).astype(np.uint16)
        columns = np.broadcast_to(colour, scan.image.shape[1:])
        if scan.streaks is not None:
            columns = images.encode(images.decode(columns.copy()) * scan.streaks)
        return images.to_bits(columns.copy(), scan.image.itemsize * 8)

    def _likely_line(self, scan: Scan, entry: ScanEntry) -> list[float]:
        """Where to begin with the line between two photos, or across the middle."""
        found = finding.likely_cut(scan.overview(finding.GAP_DPI), finding.GAP_DPI)
        if not found:
            x, y = scan.width / 2, scan.height / 2
            is_wide = scan.width > scan.height
            found = ((x, 0), (x, scan.height)) if is_wide else ((0, y), (scan.width, y))
        shares = [share for x, y in found for share in (x / scan.width, y / scan.height)]
        ends = _turned_line(shares, -entry.get("turn", 0))
        return [round(share, 5) for end in ends for share in end]

    def _assign(self, name: str, parts: list[Part]) -> None:
        """Find the photo of every part, None for a new one."""
        likenesses: list[dict[str, float]] = [{} for _ in parts]
        recent = self._recent_photos(folder_of(name))
        compared = {other: _pictures(self.library.photo(other)) for other in recent}
        for other in recent:
            # One after the other, these may be whole masters.
            if other != name and (reference := self._reference(other)):
                for part, found in zip(parts, likenesses, strict=True):
                    if part.waiting:
                        found[other] = self._likeness(reference, part.small)
        for part, found in zip(parts, likenesses, strict=True):
            if not part.waiting:
                part.photo = name
                continue
            best = max(found, key=found.get, default=None)
            part.photo = best if best and found[best] >= processing.SAME_PHOTO else None
            part.compared = compared.get(part.photo, [])

    @staticmethod
    def _likeness(known: Scan, scan: Scan) -> float:
        try:
            return processing.similarity(known, scan, processing.align(known, scan))
        except processing.NoMatchError:
            return 0.0

    def _replace_by_parts(
        self,
        name: str,
        path: Path,
        read: tuple[int, int],
        parts: list[Part],
        options: MasterEntry,
    ) -> str:
        """Move the scan to the trash and give every part its place.

        ``read`` tells which file it was when the parts were cut out.
        """
        folder, trash = folder_of(name), self.library.trash
        photos = self.library.photos(folder)
        photo, key = photos[name], trash.new_key(folder)
        sidecar = self.library.read_sidecar(photo)
        before = copy.deepcopy(sidecar.get("master", {}))
        details = {
            "photo": title_of(name),
            "id": _identify(sidecar),
            "scan": path.name,
            "entry": self._take_out(photo, sidecar, path),
            "master": before,
            **(self._details_of_master(photo, sidecar) if photo.master else {}),
            "scans": [scan.name for scan in photo.scans.values()],
            "options": options,
            "parts": [],
            "done": sidecar.pop("done", False),  # somebody has to look at all of them
        }
        if "first" in sidecar["master"] and "first" not in before:
            place = trash.file(key, path.name).relative_to(path.parent)
            captures = [_capture(part.entry) for part in parts if "scanned" in part.entry]
            sidecar["master"]["first"] |= {"file": str(place), "parts": captures}
        details["master_now"] = sidecar["master"]
        sidecars, new, places = {name: sidecar}, [], []
        for part in parts:
            known = photos.get(part.photo)
            is_same = part.photo == name or (known and _pictures(known) == part.compared)
            if not is_same or (part.photo != name and not self._can_get_scans(known)):
                part.photo = None  # it was changed since the photos were compared
            is_new = not part.photo
            if is_new:
                part.photo = self.library.free_name(self._next_name(folder), new)
                photos[part.photo] = Photo(part.photo)
                sidecars[part.photo] = {"master": dict(options)}
                new.append(part.photo)
            target = photos[part.photo]
            own_path = path  # the part of the same photo takes the place of the scan
            if part.photo != name:
                number = self.library.next_number(target.scans)
                own_path = path.with_name(f"{title_of(part.photo)}-{number}{path.suffix}")
                target.scans[number] = own_path
                if part.photo not in sidecars:
                    sidecars[part.photo] = self.library.read_sidecar(target)
            part.entry["cut_from"] = _capture({"file": path.name, **details["entry"]})
            entry = {"file": own_path.name, **part.entry}
            sidecars[part.photo].setdefault("scans", []).append(entry)
            if part.waiting:
                capture = _capture(part.entry)
                self._ended[capture] = Ended(capture, part.waiting.texts)
                self._ended[capture].put_in(sidecars[part.photo])
            places.append((part, own_path))
            info = part.file.stat()
            place = {key: part.entry.get(key) for key in PLACE}
            place |= {"is_new": is_new, "known": [info.st_size, info.st_mtime_ns]}
            details["parts"].append({"photo": title_of(part.photo), "file": own_path.name, **place})
        run = self._last_run.get(folder)
        if run is None and self._last_photos(self._view(folder)) == [name]:  # after a restart
            run = [_capture(details["entry"])]
        with self._change(masters=sidecars) as change:
            files = [path, *([photo.master] if photo.master else [])]
            change.expect(path, read)
            self.library.trash.put(change, key, files, details)
            for part, own_path in places:
                change.add(part.file, own_path)
            for other, changed in sidecars.items():
                self._put_sidecar(change, photos[other], changed)
        for part, own_path in places:
            self._copies.settle(
                part.file, own_path, _capture({"file": own_path.name, **part.entry})
            )
        if run and (whole := _capture(details["entry"])) in run:
            # They were on the glass instead of it, which stays there in case this is undone. The
            # next note still goes to the photo with the old name if it was the last one.
            ordered = sorted(parts, key=lambda part: part.photo == name)
            place = run.index(whole) + 1
            run[place:place] = [_capture(part.entry) for part in ordered]
            self._last_run[folder] = run
        for part, own_path in places:
            with contextlib.suppress(OSError):
                self.previews.add(own_path, own_path.stat(), part.pictures)
            if part.photo in new:
                self._references[part.photo] = part.small
        for part in parts:
            if part.waiting:
                self._has_photo(part.waiting, part.photo)
        for changed in sidecars:
            self._before.pop(changed, None)
            self._deletions.setdefault(changed, []).append(key)
            self._ask_rebuild(changed)
        return key

    def _can_get_scans(self, photo: Photo) -> bool:
        """Whether the master would still show everything after one more scan."""
        if photo.name in self._separations or self.library.has_no_number_left(photo.scans):
            return False
        if not photo.scans:
            return not photo.master
        is_waiting = photo.name in self._waiting
        return is_waiting or not _lacks_raws(photo, self.library.read_sidecar(photo))

    def _join(self, key: str, details: dict, name: str) -> None:
        """Bring back a scan with several photos. New photos go away unless they were changed."""
        trash, folder, title = self.library.trash, folder_of(key), title_of(name)
        photos = self.library.photos(folder)
        sidecars = {name: self.library.read_sidecar(photos[name])}
        taken: list[Path] = []  # what the separation has added, it is in the original as well
        gone, changed = [], []
        for part in details["parts"]:
            own_name = name if part["photo"] == details["photo"] else inside(folder, part["photo"])
            if own_name not in photos:
                continue
            photo = self._photo(own_name, calculating=True)
            sidecar = sidecars.get(own_name) or self.library.read_sidecar(photo)
            path = self._path_of_part(photo, sidecar, part)
            if not path:
                continue  # it is another photo with the same name, or the scan is gone
            if not part["is_new"] and self._has_only_master(photo):
                continue  # its master needs this scan
            if part["is_new"]:
                if self._is_untouched(photo, sidecar, part, details):
                    taken += photo.files
                    gone.append(own_name)
                continue
            taken.append(path)
            sidecar["scans"] = [one for one in sidecar["scans"] if one["file"] != path.name]
            sidecars[own_name] = sidecar
            changed.append(own_name)

        photo, sidecar = photos[name], sidecars[name]
        is_same = _is_known(sidecar.get("master"), details, name)
        is_same = is_same and (not photo.master or _is_own(photo.master, sidecar))
        scans = {number: path for number, path in photo.scans.items() if path not in taken}
        number = _number(details["scan"])
        if number in scans or not is_same:
            number = self.library.next_number(scans)
        path = self.library.path(name, f"{title}-{number}{Path(details['scan']).suffix}")
        if details["entry"]:
            sidecar.setdefault("scans", []).append({**details["entry"], "file": path.name})
        if is_same:
            sidecar["master"] = _named(details["master"], details["photo"], title)
        if details.get("done"):
            sidecar["done"] = True
        own_master = details.get("file_of_master")
        with self._change(masters=[name, *changed]) as change:
            for old in taken:
                change.discard(old)
            change.move(trash.file(key, details["scan"]), path)
            if own_master and is_same:
                if photo.master:  # its scans go as well
                    change.discard(photo.master, is_version=True)
                sidecar |= {"master_file": [], "master_digest": ""}
                sidecar |= {key: details[key] for key in MASTER_FILE if key in details}
                place = title + own_master.removeprefix(details["photo"])
                change.move(trash.file(key, own_master), path.with_name(place))
            elif own_master:
                self._drop_master(change, key, details)
            for other in dict.fromkeys([name, *changed]):
                self._put_sidecar(change, photos[other], sidecars[other])
            trash.remove(change, key)
        for gone_name in gone:
            self._changes[gone_name] += 1  # ends the job for its master
        numbers = sorted([*scans, number])
        if own_master and is_same and numbers == sorted(map(_number, details["scans"])):
            self._before[name] = sidecar  # nothing has to be calculated
        for changed_name in dict.fromkeys([name, *changed]):
            self._ask_rebuild(changed_name)
        self._message("restored", file=self.library.name(path))

    def _path_of_part(self, photo: Photo, sidecar: Sidecar, part: dict) -> Path | None:
        """The file of a scan that came from a separation, if it still is that one."""
        entry = next((one for one in sidecar.get("scans", []) if _is_part(one, part)), None)
        path = self.library.path(photo.name, entry["file"]) if entry else None
        if path not in photo.scans.values() or path in self._unsaved:
            return None
        return path if is_unchanged(path, *part["known"]) else None

    @staticmethod
    def _is_untouched(photo: Photo, sidecar: Sidecar, part: dict, details: dict) -> bool:
        after = details.get("masters_after", {}).get(part["photo"])
        texts = ("note", "taken", "tags", "note_scans", "keep_scans", "done")
        is_same = sidecar.get("master") in (details["options"], after)
        is_same = is_same and (not photo.master or _is_own(photo.master, sidecar))
        is_alone = len(photo.scans) == 1 and not photo.notes  # also without an entry for them
        return is_same and is_alone and not any(map(sidecar.get, texts))

    def merge(
        self, names: Iterable[str], taken: str | None = None, shown: dict[str, str] | None = None
    ) -> None:
        """Move the scans and notes of all photos to the first one.

        ``taken`` is the date that somebody was told the photo will have, ``shown`` are the versions
        of the photos then.
        """
        names = sorted(self._from_one_folder(names))
        with self._lock:
            for name in names:
                self._check_raws(self._photo(name))
                if not self._photo(name).scans:
                    raise RequestError("no_scans", name=name)
            self._check_shown(self._photos(names), shown)
            sidecars = [self.library.read_sidecar(self._photo(name)) for name in names]
            if taken not in (None, self._date_of(sidecars).get("taken", "")):
                raise RequestError("changed_meanwhile", name=names[0])
            self._merge(*names)

    @staticmethod
    def _date_of(sidecars: list[Sidecar]) -> Sidecar:
        """The one whose date counts. Somebody has chosen it, or it was read first."""
        dated = [one for one in sidecars if one.get("taken")]
        typed = [one for one in dated if one["taken"] != one.get("stamped")]
        return next(iter([*typed, *dated]), {})

    def _merge(self, target: str, *others: str, is_back: bool = False) -> None:
        """``is_back`` tells that a scan comes back that was a photo of its own for a moment."""
        photos = self.library.photos(folder_of(target))
        sidecar = self.library.read_sidecar(photos[target])
        own_id, before = _identify(sidecar), copy.deepcopy(sidecar)
        finished = {name for name in (target, *others) if self._is_finished(name)}
        moved: dict[str, list[tuple[str, str, str, str]]] = {name: [] for name in others}
        texts, dated = [sidecar.get("note", "")], [sidecar]
        dismissed = sidecar.get("dismissed", [])
        tags = sidecar.get("tags", [])
        moves: list[tuple[Path, Path]] = []
        for photo in (photos[name] for name in others):
            other = self.library.read_sidecar(photo)
            texts.append(other.get("note", ""))
            dated.append(other)
            dismissed = [*dismissed, *other.get("dismissed", [])]
            tags = [*tags, *other.get("tags", [])]
            sidecar["keep_scans"] = bool(sidecar.get("keep_scans") or other.get("keep_scans"))
            sidecar["done"] = bool(sidecar.get("done") and (is_back or other.get("done")))
            for group, key, infix in (("scans", "scans", ""), ("notes", "note_scans", "note-")):
                own_files = getattr(photos[target], group)
                entries = {entry["file"]: entry for entry in other.get(key, [])}
                for path in getattr(photo, group).values():
                    number = self.library.next_number(own_files)
                    new_path = path.with_name(f"{title_of(target)}-{infix}{number}{path.suffix}")
                    own_files[number] = new_path
                    moves.append((path, new_path))
                    entry = {**entries.get(path.name, {}), "file": new_path.name}
                    if path.name in entries:
                        sidecar.setdefault(key, []).append(entry)
                    moved[photo.name].append((key, path.name, new_path.name, _capture(entry)))
        sidecar["note"] = "\n".join(text for text in texts if text)
        first, own_date = self._date_of(dated), sidecar.get("taken", "")
        sidecar |= {"taken": first.get("taken", ""), "stamped": first.get("stamped", "")}
        is_lost = own_date not in ("", sidecar["taken"])
        sidecar["dismissed"] = list(dict.fromkeys(dismissed))
        sidecar["tags"] = clean_tags(tags)
        # The masters and what other programs have written about them can still be restored.
        rest = {name: [photos[name].master, photos[name].sidecar] for name in others}
        names = {name: tuple(path and path.name for path in paths) for name, paths in rest.items()}
        rest = {name: [path for path in paths if path] for name, paths in rest.items()}
        rest = {name: paths for name, paths in rest.items() if paths}
        key = self.library.trash.new_key(folder_of(target)) if rest else None
        with self._change(masters=[target]) as change:
            for path, new_path in moves:
                change.move(path, new_path)
            if rest:
                details = {title_of(name): [p.name for p in paths] for name, paths in rest.items()}
                files = [path for paths in rest.values() for path in paths]
                self.library.trash.put(change, key, files, {"photos": details})
            master, old = photos[target].master, photos[target].sidecar
            image = master and master.name
            self.library.put_sidecar(change, target, sidecar, old, image, is_kept=is_lost)
        if target not in self._before:
            self._before[target] = before if target in finished else None
        for name in others:
            self._forget(name)
        self._ask_rebuild(target)
        self.emit_photos()
        undo, texts = f"merged-{uuid4().hex}", _described(sidecar)
        is_kept = sidecar.get("keep_scans", False)
        self._merged[undo] = Merged(
            target, own_id, _merging(before), texts, is_kept, key, names, moved, finished
        )
        self._message("merged", undo, n=len(others) + 1, name=target)

    def _is_finished(self, name: str) -> bool:
        """Whether the master shows what it should."""
        is_waiting = name in self._unfinished or self._is_busy(name)
        return not is_waiting and self._made[name] == self._changes[name]

    def _take_apart(self, undo: str) -> None:
        """Undo a combination. Nothing happens if somebody has changed the photo since."""
        merged, trash = self._merged[undo], self.library.trash
        name, others, turned = merged.photo, {}, set()
        photo = self._photo(name, calculating=True)
        sidecar = self.library.read_sidecar(photo)
        is_same = sidecar.get("id") == merged.id and _described(sidecar) == merged.after
        if not is_same or not all(map(self.library.is_free, merged.moved)):
            raise RequestError("cannot_undo")
        if merged.key:
            self._deleted(merged.key)
            try:
                trash.check(merged.key)
            except OSError as error:
                raise RequestError("cannot_undo") from error
        paths = {path.name: path for path in (*photo.scans.values(), *photo.notes.values())}
        moves: list[tuple[Path, Path]] = []
        entries = {
            group: {entry["file"]: entry for entry in sidecar.get(group, [])}
            for group in ("scans", "note_scans")
        }
        for other, files in merged.moved.items():
            _, own_sidecar = merged.rest[other]
            data = self.library.read(trash.file(merged.key, own_sidecar)) if own_sidecar else {}
            old = {entry["file"]: entry for entry in data.get("scans", [])}
            others[other] = data | {group: [] for group in entries}
            for group, file, new_file, capture in files:
                entry = entries[group].pop(new_file, None)
                if new_file not in paths or _capture(entry or {"file": new_file}) != capture:
                    raise RequestError("cannot_undo")
                moves.append((paths[new_file], paths[new_file].with_name(file)))
                if entry and file in old:  # what the other master said about it does not count
                    turn = {"turn": entry["turn"]} if "turn" in entry else {}
                    if entry.get("turn", 0) != old[file].get("turn", 0):
                        turned.add(other)  # its file is not the one any more that it had
                    others[other][group].append(old[file] | turn)
                elif entry:  # a note may have been read meanwhile
                    others[other][group].append({**entry, "file": file})
        if sidecar.get("keep_scans") and not merged.was_kept:  # it was meant for all of them
            for data in (merged.before, *others.values()):
                data["keep_scans"] = True
        sidecar |= merged.before
        sidecar |= {group: list(known.values()) for group, known in entries.items()}
        with self._change(masters=[name, *others]) as change:
            for path, old_path in moves:
                change.move(path, old_path)
            for other, data in others.items():
                master, own_sidecar = merged.rest[other]
                if master:
                    change.move(trash.file(merged.key, master), self.library.path(other, master))
                if own_sidecar or data.get("keep_scans"):
                    old = trash.file(merged.key, own_sidecar) if own_sidecar else None
                    self.library.put_sidecar(change, other, data, old, master)
            self._put_sidecar(change, photo, sidecar)
            if merged.key:
                trash.remove(change, merged.key)
        del self._merged[undo]
        for other, data in others.items():
            if other in merged.finished - turned:
                self._before[other] = data  # nothing has to be calculated
        for one in (name, *others):
            self._ask_rebuild(one)
        self._message("restored_photos", n=len(others) + 1)
