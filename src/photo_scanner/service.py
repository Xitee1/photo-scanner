"""Runs scans and keeps the masters up to date."""

import contextlib
import copy
import functools
import logging
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import count
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from photo_scanner import dates, export, images, orientation, processing, settings
from photo_scanner.backs import Reader, Reading
from photo_scanner.capabilities import Capabilities
from photo_scanner.discovery import Search
from photo_scanner.freshen import Look, Plain, visible
from photo_scanner.images import MM_PER_INCH
from photo_scanner.library import Library, Photo
from photo_scanner.live import LiveView
from photo_scanner.network import Network, NetworkScanner, NoFlatbed, identify
from photo_scanner.previews import Previews
from photo_scanner.processing import Alignment, Geometry, LightField, Scan
from photo_scanner.profile import Profile, load_light
from photo_scanner.scanner import Area, Found, Scanner, ScannerError, ScanStopped
from photo_scanner.settings import ScannerSettings, ScanSettings, Settings, own
from photo_scanner.sidecar import MasterEntry, ScanEntry, Sidecar, clean_tags

log = logging.getLogger(__name__)

PLAIN_KEPT = 12  # photos that open quickly in the editor for freshening up
SPOT_MM = 1  # that are measured at most when a colour is picked
SEARCH_SHARE = 0.15  # of the progress, the rest is for the scans
TYPICAL_PHOTO = (109, 77)  # mm, for the estimate before a scan


class RequestError(ValueError):
    """The request does not make sense right now. ``key`` names the text for the user."""

    def __init__(self, key: str, **params: object) -> None:
        super().__init__(key)
        self.key = key
        self.params = params


@dataclass(frozen=True)
class Request:
    kind: str  # auto, photo, scan, note or setup
    photo: str | None = None  # that gets the scan or note
    replace: bool = False


@dataclass(frozen=True)
class Setup:
    """What the white sheet has shown, not saved yet."""

    light: LightField
    measured: str
    streaks: tuple[int, int] | None
    picture: bytes


def _sum(seconds: list[float | None]) -> float | None:
    """The sum, None if one of the times is not known."""
    return None if None in seconds else sum(seconds)


def _now() -> str:
    return datetime.now().isoformat(sep=" ", timespec="seconds")


def _cut(samples: np.ndarray, area: Area, wanted: Area, options: ScanSettings) -> np.ndarray:
    x, y = options.dpi_x / MM_PER_INCH, options.dpi_y / MM_PER_INCH
    rows = slice(round((wanted.top - area.top) * y), round((wanted.bottom - area.top) * y))
    columns = slice(round((wanted.left - area.left) * x), round((wanted.right - area.left) * x))
    return samples[rows, columns]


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


class _Changed(Exception):
    """The scans of a photo have changed while its master was made."""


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
    taken, dismissed = sidecar.get("taken", ""), sidecar.get("dismissed", [])
    return [
        day for day in dict.fromkeys(read) if day not in dismissed and not taken.startswith(day)
    ]


def _set_taken(sidecar: Sidecar, taken: str) -> None:
    """A date that somebody has chosen, or none."""
    if taken != sidecar.get("taken", ""):
        sidecar.pop("stamped", None)
    sidecar["taken"] = taken


def _same(one: Sidecar, other: Sidecar) -> bool:
    """Whether the master of both has to look the same."""

    def scans(sidecar: Sidecar) -> dict:
        return {entry["file"]: entry for entry in sidecar.get("scans", [])}

    return one.get("master") == other.get("master") and scans(one) == scans(other)


class Service:
    def __init__(self, emit: Callable[[dict], None]) -> None:
        self.emit = emit
        self.settings = settings.load(settings.CONFIG_DIR / "settings.yaml", Settings)
        self.library = Library(self.settings.path, self.settings.suffix)
        self.live = LiveView()
        self.previews = Previews(
            settings.CONFIG_DIR / "previews",
            lambda file: self.emit({"type": "preview", "file": file}),
        )
        self.setup: Setup | None = None
        self.scanner = Scanner(self._on_button, self._on_scanner, self._on_change)
        self.scanner.wanted = self.settings.scanner
        self.network = settings.load(settings.CONFIG_DIR / "network.yaml", Network)
        self.scanner.set_network(self.network.scanners)
        self._seen: dict[str, NetworkScanner] = {}  # in the network just now, by their addresses
        self.profile: Profile | None = None  # of the scanner in use, or of the last one
        self._status: dict = {"phase": "idle"}
        self._done = 0.0  # share of the lines that have arrived, from the search to the last scan
        self._stopping = False
        self._queued: Request | None = None
        self._current: Request | None = None  # is being scanned right now
        self._candidates: list[str] = []  # photos that an automatic scan may belong to
        self._lock = threading.RLock()
        self._jobs = ThreadPoolExecutor(1, thread_name_prefix="jobs")
        self._busy: dict[str | None, int] = {}  # None stands for scans without a photo yet
        self._saving: Counter[str] = Counter()  # photos whose new scan has no file yet
        self._moving: set[str] = set()  # photos whose files are being changed by a job
        # Deleting does not wait for the masters. Every change of the scans counts, and a master is
        # only saved if nothing has changed since it was begun.
        self._changes: Counter[str] = Counter()
        self._made: Counter[str] = Counter()  # number of the change that the master is right for
        self._waiting: set[str] = set()  # photos whose master will be made
        # What the sidecar said when the master was right, None if it was wrong already
        self._before: dict[str, Sidecar | None] = {}
        self._deletions: dict[str, list[str]] = {}  # since the master was made
        self._emptied: dict[str, Path] = {}  # masters of photos without scans, in the trash
        self._alignments: dict[tuple, Alignment | None] = {}
        self._backs = Reader(self._on_back)
        self._entered: dict[str, tuple[str, str]] = {}  # photos and dates from stamps, by undo keys
        self._plain: dict[tuple[str, int], Plain] = {}  # by name and time of the master
        self._plain_lock = threading.Lock()

    def start(self) -> None:
        self.library.trash.clean()
        self.previews.start()
        self._backs.start()
        self.scanner.start()

    def close(self) -> None:
        self._backs.close()
        self.scanner.close()

    # --- State for the browser ---------------------------------------------------------

    def scanner_state(self) -> dict:
        profile, target = self._shown_profile, self.scanner.target
        light = profile and profile.light
        return {
            "type": "scanner",
            "expected": sorted(self._expected()),
            "connected": self.scanner.is_ready,
            "driver": self.scanner.has_driver,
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
            **self._status,
            "done": self._done,
        }

    @property
    def _shown_profile(self) -> Profile | None:
        """Nothing of the last scanner is shown while the app waits for another one."""
        target = self.scanner.target
        is_shown = self.profile and (not target or target.id == self.profile.id)
        return self.profile if is_shown else None

    def photos_state(self) -> dict:
        with self._lock:
            photos = self.library.photos()
            # scans that belong to no photo yet and photos whose files are being written
            pending = sum(count for name, count in self._busy.items() if name not in photos)
            return {
                "type": "photos",
                "photos": [self._photo_state(photo) for photo in photos.values()],
                "pending": pending,
                "last": self._last_photo(),
            }

    def emit_photos(self) -> None:
        with self._lock:  # an older state must not come after a newer one
            self.emit(self.photos_state())

    def settings_state(self) -> dict:
        state = {"type": "settings", **self.settings.model_dump()}
        profile = self._shown_profile
        if not profile:
            return state | {"capabilities": None, "scanner_settings": None, "estimates": None}
        return state | {
            "capabilities": asdict(profile.capabilities),
            "scanner_settings": profile.settings.model_dump(),
            "estimates": {kind: self._estimate(self._options(kind)) for kind in ("photo", "note")},
        }

    def _estimate(self, options: ScanSettings) -> dict:
        width, height = (side + 2 * self.settings.margin for side in TYPICAL_PHOTO)
        times, preview = self.profile.times, self._preview_dpi
        seconds = _sum(
            [
                times.scan((preview, preview), self.profile.glass.height),
                times.scan((options.dpi_x, options.dpi_y), height),
            ]
        )
        samples = (width * options.dpi_x) * (height * options.dpi_y) / MM_PER_INCH**2
        size = samples * (3 if options.color == "color" else 1) * options.depth / 8
        return {
            "seconds": seconds and round(seconds),
            "bytes": round(size * (1 if self.settings.file_format == "tiff" else 0.8)),
        }

    def _photo_state(self, photo: Photo) -> dict:
        sidecar = self.library.read_sidecar(photo)
        details = {entry["file"]: entry for entry in sidecar.get("scans", [])}
        details |= {entry["file"]: entry for entry in sidecar.get("note_scans", [])}

        def file_state(path: Path, number: int | None = None) -> dict:
            info = path.stat()
            return {
                "file": path.name,
                "number": number,
                "version": info.st_mtime_ns,
                "bytes": info.st_size,
                **{k: v for k, v in details.get(path.name, {}).items() if k != "file"},
            }

        master = None
        if photo.master:
            master = file_state(photo.master) | sidecar.get("master", {})
        return {
            "name": photo.name,
            "note": sidecar.get("note", ""),
            "taken": sidecar.get("taken", ""),
            "stamped": bool(sidecar.get("taken")) and sidecar["taken"] == sidecar.get("stamped"),
            "suggested": _suggested(sidecar),
            "tags": sidecar.get("tags", []),
            "busy": photo.name in self._busy,
            "master": master,
            "scans": [file_state(path, number) for number, path in photo.scans.items()],
            "notes": [file_state(path, number) for number, path in photo.notes.items()],
            "sidecar": photo.sidecar.name if photo.sidecar else None,
        }

    def _message(self, key: str, undo: str | None = None, **params: object) -> None:
        """Tell the user something. ``undo`` is what ``undo`` needs to take it back."""
        self.emit({"type": "message", "key": key, "params": params, "undo": undo})

    def _set_status(self, phase: str, **details: object) -> None:
        self._status = {"phase": phase, **details}
        self.emit(self.scanner_state())

    # --- Scanning ----------------------------------------------------------------------

    def _on_scanner(self, found: Found, capabilities: Capabilities) -> None:
        if self.profile and self.profile.id != found.id:
            self.setup = None
        self.profile = Profile(found, capabilities)
        self.emit(self.settings_state())

    def _on_change(self) -> None:
        self.emit(self.settings_state())
        self.emit(self.scanner_state())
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
        last = self._last_photo()
        try:
            if action in ("auto", "photo"):
                self.request(Request(action))
            elif last is None:
                self._message("no_photo_yet")
            elif action == "replace":
                self.request(Request("scan", last, replace=True))
            else:
                self.request(Request(action, last))
        except RequestError as error:
            self._message(error.key, **error.params)

    def _next_name(self) -> str:
        return self.library.next_name(self.settings.prefix, self.settings.digits)

    def _last_photo(self) -> str | None:
        """The photo that was scanned last."""
        scanned = [
            (entry.get("scanned", ""), photo.name)
            for photo in self.library.photos().values()
            for entry in self.library.read_sidecar(photo).get("scans", [])
        ]
        return max(scanned)[1] if scanned else None

    def request(self, request: Request) -> None:
        """Start a scan, or remember it while the carriage moves back."""
        if not self.scanner.is_ready:
            raise RequestError("not_connected")
        if request.photo and request.photo not in self.library.photos():
            raise RequestError("unknown_photo", name=request.photo)
        with self._lock:
            if self._status["phase"] == "returning":
                self._queued = request
                self._find_candidates(request)
                self.emit(self.scanner_state())
                return
            if self._status["phase"] != "idle":
                raise RequestError("scanner_busy")
            self._current = request
            self.live.clear(self.profile.glass)
            self._done = 0.0
            self._set_status("searching", kind=request.kind)
        self._find_candidates(request)
        threading.Thread(target=self._run, args=(request,), daemon=True, name="scan").start()

    def _find_candidates(self, request: Request) -> None:
        """In the background, because it reads many files."""

        def find() -> None:
            self._candidates = self._recent_photos() if request.kind == "auto" else []
            self.emit(self.scanner_state())

        threading.Thread(target=find, daemon=True, name="candidates").start()

    def _expected(self) -> set[str]:
        """Photos that get a new scan soon, or may get it."""
        requests = [request for request in (self._current, self._queued) if request]
        names = {request.photo for request in requests if request.kind == "scan"}
        if self._busy.get(None) or any(request.kind == "auto" for request in requests):
            names.update(self._candidates)
        names.update(name for name, number in list(self._saving.items()) if number)
        return names - {None}

    def stop(self) -> None:
        """Stop the running scan, or forget the one that waits for the carriage."""
        with self._lock:
            if self._status["phase"] == "returning":
                self._queued = None
            elif self._status["phase"] != "idle":
                self._stopping = True
                self.scanner.stop()
        self.emit(self.scanner_state())

    def _run(self, request: Request) -> None:
        stopped, failed = False, True
        try:
            if request.kind == "setup":
                self._scan_sheet()
            else:
                self._scan_photos(request)
            failed = False
        except RequestError as error:
            self._message(error.key, **error.params)
        except ScanStopped:
            stopped, failed = True, False
            self.live.clear(self.profile.glass)
            self._message("stopped")
        except ScannerError as error:
            log.warning("scan failed: %s", error)
            self._message("scan_failed", reason=str(error))
        except Exception:
            log.exception("scan failed")
            self._message("scan_failed", reason="internal error")
        with self._lock:
            self._current = None
            self._stopping = False
            self._set_status("returning", kind=request.kind, stopped=stopped, failed=failed)
        time.sleep(self.profile.return_seconds)
        with self._lock:
            queued, self._queued = self._queued, None
            self._set_status("idle")
        if queued:
            try:
                self.request(queued)
                return
            except RequestError as error:
                self._message(error.key, **error.params)
        self.scanner.scans_ended()
        self._follow_choice()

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
            marks.append((time.monotonic() - started, len(samples)))
            self.live.add(area, samples, total, scanner.linear)
            on_progress(len(samples) / total)
            self.emit(self.scanner_state())

        if self._stopping:
            raise ScanStopped("stopped")
        if scanner.linear:  # 8 bit without a tone curve are too few for the shadows
            depth = max(scanner.depths)
        samples = self.scanner.scan(area, dpi, color, depth, on_progress=progress)
        self.live.rest()
        self.emit(self.scanner_state())
        if self._stopping:
            raise ScanStopped("stopped")
        self.profile.times.learn(dpi, marks)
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

    def _scan_photos(self, request: Request) -> None:
        options = self._options(request.kind)
        started = _now()
        linear = self.profile.capabilities.linear
        preview = images.samples_to_srgb(self._scan_glass(SEARCH_SHARE), linear)
        found = processing.find_photos(images.to_float(preview), self._preview_dpi)
        if not found:
            raise RequestError("nothing_found")
        if request.photo:
            found = [max(found, key=lambda area: area.width * area.height)]
        self.live.wait_for(found)

        groups = processing.passes(found)
        margin, glass = self.settings.margin, self.profile.glass
        areas = [self._bounds(group).grown(margin, glass) for group in groups]
        dpi = options.dpi_x, options.dpi_y
        self._set_status("scanning", kind=request.kind, photos=len(found))
        recent: list[str] = []
        if request.kind == "auto":  # after the earlier scans are saved, before the new ones
            self._submit((), lambda: recent.extend(self._recent_photos()))
        for index, (group, area) in enumerate(zip(groups, areas, strict=True)):
            progress = self._progress(areas, index)
            samples = self._scan(area, dpi, options.color, options.depth, progress)
            samples = images.samples_to_srgb(samples, linear)
            for photo in sorted(group, key=lambda p: p.left):
                wanted = photo.grown(margin, glass)
                part = _cut(samples, area, wanted, options)
                entry = {
                    "scanned": started,
                    "scanner": self.profile.id,
                    "dpi": list(dpi),
                    "color": "gray" if samples.shape[2] == 1 else "color",
                    "depth": min(options.depth, samples.itemsize * 8),
                    "position_mm": [round(wanted.left, 2), round(wanted.top, 2)],
                }
                if entry["color"] == "color" and self.profile.capabilities.matrix:
                    entry["matrix"] = self.profile.capabilities.matrix
                with self._lock:
                    target = request
                    if request.photo and request.photo not in self.library.photos():
                        target = Request("photo")  # it was deleted during the scan
                    if not target.photo:
                        self._hold(None)  # until it is clear which photo it is
                    elif target.kind == "scan":
                        self._saving[target.photo] += 1
                    names = (target.photo,) if target.photo else ()
                    self._submit(names, self._store, target, part, entry, options, recent)

    def _progress(self, areas: list[Area], index: int) -> Callable[[float], None]:
        heights = [area.height for area in areas]

        def progress(fraction: float) -> None:
            read = (sum(heights[:index]) + fraction * heights[index]) / sum(heights)
            self._done = max(self._done, SEARCH_SHARE + (1 - SEARCH_SHARE) * read)

        return progress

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

    def finish_setup(self, streaks: tuple[int, int] | None) -> None:
        """Save what the white sheet has shown."""
        if not self.setup:
            raise RequestError("no_setup")
        self.profile.save_light(self.setup.light, self.setup.measured)
        self.setup = None
        new = self.profile.settings.model_copy(update={"streaks": streaks})
        self.update_scanner_settings(new)
        self.emit(self.scanner_state())
        self._message("set_up")

    # --- Jobs in the background --------------------------------------------------------

    def _submit(self, names: Iterable[str], job: Callable, *args: object) -> None:
        """Run a job after all earlier ones. ``names`` show as busy until it is done."""
        self._hold(*names)

        def run() -> None:
            try:
                job(*args)
            except RequestError as error:
                self._message(error.key, **error.params)
            except Exception:
                log.exception("job failed")
                self._message("job_failed")
            finally:
                self._release(*names)

        self._jobs.submit(run)

    def _hold(self, *names: str | None) -> None:
        with self._lock:
            for name in names:
                self._busy[name] = self._busy.get(name, 0) + 1
        self.emit(self.scanner_state())
        self.emit_photos()

    def _release(self, *names: str | None) -> None:
        with self._lock:
            for name in names:
                self._busy[name] -= 1
                if not self._busy[name]:
                    del self._busy[name]
        self.emit(self.scanner_state())
        self.emit_photos()

    def _write(self, path: Path, image: np.ndarray, dpi: tuple[float, float] | None) -> None:
        self._prepare_file(path, image, dpi).replace(path)

    def _prepare_file(self, path: Path, image: np.ndarray, dpi: tuple[float, float] | None) -> Path:
        """Write a file next to its place, which only has to be moved there in the end."""
        file_format = self.settings.file_format
        if (path.suffix.lower() == ".png") != (file_format == "png"):
            file_format = "png" if path.suffix.lower() == ".png" else "tiff-zlib"
        temporary = path.with_name(f".{path.stem}.part{path.suffix}")
        images.write(temporary, image, dpi, file_format)
        own(temporary)
        try:
            self.previews.add(path, temporary.stat(), image, dpi)  # is still in the memory
        except OSError as error:
            log.warning("cannot save the preview of %s: %s", path.name, error)
        return temporary

    def _recent_photos(self) -> list[str]:
        """Photos that may be on the glass again, those of the last two scans.

        Photos that were scanned together count as one scan, so two photos can be placed again
        side by side.
        """
        last: dict[str, list[str]] = {}
        for photo in self.library.photos().values():
            scans = self.library.read_sidecar(photo).get("scans", [])
            if photo.master and scans:
                latest = max(entry.get("scanned", "") for entry in scans)
                last.setdefault(latest, []).append(photo.name)
        return [name for time in sorted(last, reverse=True)[:2] for name in last[time]]

    def _find_same(
        self, image: np.ndarray, entry: ScanEntry, options: ScanSettings, names: list[str]
    ) -> str | None:
        """The photo that the new scan shows, None if it is a new one."""
        scan = self._prepare(image, entry, options.remove_streaks, options.even_light)
        found: dict[str, float] = {}
        for name in names:
            path = self.library.photo(name).master or self._emptied.get(name)
            if not path or not path.exists():
                continue
            master = Scan(images.read(path), images.read_dpi(path) or (300, 300))
            try:
                alignment = processing.align(master, scan)
            except processing.NoMatchError:
                continue
            found[name] = processing.similarity(master, scan, alignment)
        log.info("similar photos: %s", {name: round(value, 2) for name, value in found.items()})
        best = max(found, key=found.get, default=None)
        return best if best and found[best] >= processing.SAME_PHOTO else None

    def _store(
        self,
        request: Request,
        image: np.ndarray,
        entry: ScanEntry,
        options: ScanSettings,
        recent: list[str],
    ) -> None:
        """Save a new scan and update the master."""
        if request.kind == "note":
            self._store_note(request.photo, image, entry, options)
            return
        try:
            names = [*recent, *(name for name in self._emptied if name not in recent)]
            target = request.photo or self._find_same(image, entry, options, names)
            with self._lock:  # deleted photos may come back with a free name
                if target not in self.library.photos():
                    target = None
                name = target or self._next_name()
                self._hold(name)
        finally:
            if not request.photo:
                self._release(None)
        try:
            try:
                self._save_scan(name, target, request, image, entry, options)
            finally:
                if request.photo:
                    self._saving[request.photo] -= 1
            self.emit_photos()
            if target and not request.photo:
                self._message("recognised", name=target)
            with self._lock:
                self._changes[name] += 1
            self._rebuild(name)
        finally:
            self._release(name)

    def _save_scan(
        self,
        name: str,
        target: str | None,
        request: Request,
        image: np.ndarray,
        entry: ScanEntry,
        options: ScanSettings,
    ) -> None:
        """Write the file of a scan. Without a ``target`` it starts a new photo."""
        with self._lock:
            photo = self.library.photo(name)
            sidecar = self.library.read_sidecar(photo)
            scans = sidecar.setdefault("scans", [])
            replaced = None
            if request.replace and photo.scans:
                number = max(photo.scans)
                replaced = photo.scans[number]
            else:
                number = max(photo.scans, default=0) + 1
            path = self.library.folder / f"{name}-{number}{self.settings.suffix}"
            if replaced:
                scans[:] = [scan for scan in scans if scan["file"] != replaced.name]
                if replaced != path:
                    replaced.unlink()
            scans.append({"file": path.name, **entry})
            if not target:
                sidecar["master"] = {
                    "cut_border": options.cut_border,
                    "detect_turn": options.turn,
                    "remove_streaks": options.remove_streaks,
                    "even_light": options.even_light,
                }
            # The sidecar comes first, it tells the library that the scan belongs to a photo.
            self.library.write_sidecar(name, sidecar)
        self._write(path, images.to_bits(image, entry["depth"]), tuple(entry["dpi"]))

    def _store_note(self, name: str, image: np.ndarray, entry: dict, options: ScanSettings) -> None:
        scan = self._prepare(image, entry, options.remove_streaks, options.even_light)
        geometry = processing.find_geometry(scan, options.cut_border)
        result, dpi = processing.build_master([scan], [None], geometry)
        if options.turn:
            turn, confidence = orientation.detect(images.to_float(result))
            if confidence >= orientation.SURE:
                result = np.rot90(result, -turn // 90)
        photo = self.library.photos()[name]
        number = max(photo.notes, default=0) + 1
        path = self.library.folder / f"{name}-note-{number}{self.settings.suffix}"
        self._write(path, images.to_bits(result, entry["depth"]), (dpi, dpi))
        applied = ("position_mm", "matrix")
        entry = {k: v for k, v in entry.items() if k not in applied} | {"dpi": [dpi, dpi]}
        with self._lock:
            sidecar = self.library.read_sidecar(self.library.photo(name))
            sidecar.setdefault("note_scans", []).append({"file": path.name, **entry})
            self.library.write_sidecar(name, sidecar)
        self._message("saved", file=path.name)
        info = path.stat()
        self._backs.add((path.name, info.st_size, info.st_mtime_ns), result, dpi)

    def _on_back(self, note: tuple[str, int, int], reading: Reading) -> None:
        """The text on a note was read. The photo may have changed since it was scanned."""
        if not reading.dates:
            return
        with self._lock:
            found = self._find_note(*note)
            if not found:
                return
            photo, file = found
            sidecar = self.library.read_sidecar(photo)
            for entry in sidecar.get("note_scans", []):
                if entry["file"] == file:
                    entry["dates"] = reading.dates
            day = reading.dates[0]
            # Other notes may tell something else.
            is_only = _suggested(sidecar) == [day] and not sidecar.get("taken")
            key = None
            if reading.sure and is_only:
                sidecar.update(taken=day, stamped=day)
                key = f"date-{uuid4().hex}"
                self._entered[key] = photo.name, day
            self.library.write_sidecar(photo.name, sidecar)
        if key:
            self._message("date_entered", key, name=photo.name, date=day)
        self.emit_photos()

    def _find_note(self, file: str, size: int, changed: int) -> tuple[Photo, str] | None:
        """A note by its name, or by its size and time if it was renamed."""
        renamed = None
        for photo in self.library.photos().values():
            for path in photo.notes.values():
                if path.name == file:
                    return photo, file
                info = path.stat()
                if (info.st_size, info.st_mtime_ns) == (size, changed):
                    renamed = photo, path.name
        return renamed

    @_alone
    def dismiss_date(self, name: str, day: str) -> None:
        """Do not suggest this date again."""
        sidecar = self.library.read_sidecar(self._photo(name, calculating=True))
        sidecar["dismissed"] = [*sidecar.get("dismissed", []), day]
        self.library.write_sidecar(name, sidecar)
        self.emit_photos()

    @_alone
    def _take_back_date(self, key: str) -> None:
        """Undo a date from a stamp. It is not suggested again."""
        name, day = self._entered.pop(key)
        photo = self._photo(name, calculating=True)
        sidecar = self.library.read_sidecar(photo)
        if not sidecar.get("stamped") == sidecar.get("taken") == day:
            raise RequestError("cannot_undo")
        _set_taken(sidecar, "")
        sidecar["dismissed"] = [*sidecar.get("dismissed", []), day]
        self.library.write_sidecar(name, sidecar)
        self.emit_photos()

    def _prepare(self, image: np.ndarray, entry: dict, streaks: bool, light: bool) -> Scan:
        scan = Scan(image, tuple(entry["dpi"]), *entry.get("position_mm", (0, 0)))
        scanner = entry.get("scanner") or (self.profile and self.profile.id)
        if light and scanner and (measured := load_light(scanner)):
            scan.light = measured[0]
        if streaks:
            scan.measure_streaks()
        if entry.get("matrix") and scan.channels == 3:
            scan.matrix = np.float32(entry["matrix"]).reshape(3, 3)
        return scan

    def _load_scan(self, path: Path, entry: ScanEntry | None, master: MasterEntry) -> Scan:
        """A scan as it lay on the glass."""
        entry = entry or {"dpi": [round(v) for v in images.read_dpi(path) or (300, 300)]}
        return self._prepare(
            np.ascontiguousarray(np.rot90(images.read(path), entry.get("turn", 0) // 90)),
            entry,
            master.get("remove_streaks", True),
            master.get("even_light", True),
        )

    def _load_scans(
        self, name: str, check: Callable[[], None] = lambda: None
    ) -> tuple[Photo, Sidecar, list[tuple[Path, Scan]]]:
        """All scans of a photo, as they lay on the glass."""
        photo = self.library.photo(name)
        sidecar = self.library.read_sidecar(photo)
        master = sidecar.get("master", {})
        entries = {entry["file"]: entry for entry in sidecar.get("scans", [])}
        scans = []
        for path in photo.scans.values():
            scans.append((path, self._load_scan(path, entries.get(path.name), master)))
            check()
        return photo, sidecar, scans

    def _align(self, first: tuple[Path, Scan], other: tuple[Path, Scan]) -> Alignment | None:
        """Alignment of two scans, None if they show different photos."""
        key = tuple((path.name, path.stat().st_mtime_ns) for path, _ in (first, other))
        if key not in self._alignments:
            if len(self._alignments) > 200:
                self._alignments.clear()
            try:
                self._alignments[key] = processing.align(first[1], other[1])
            except processing.NoMatchError as error:
                log.info("%s does not match %s: %s", other[0].name, first[0].name, error)
                self._alignments[key] = None
        return self._alignments[key]

    def _combine(
        self, scans: list[tuple[Path, Scan]], master: MasterEntry
    ) -> tuple[np.ndarray, int, Geometry, Geometry, list[tuple[Path, Scan, Alignment | None]]]:
        """The master as it lay on the glass, its resolution, how it is cut out, how it would be
        without changes by the user, and the scans that are in it."""
        first = scans[0]
        automatic = processing.find_geometry(first[1], master.get("cut_border", True))
        if master.get("edited"):
            geometry = Geometry(master["angle"], tuple(master["crop_mm"]))
        else:
            geometry = automatic

        used: list[tuple[Path, Scan, Alignment | None]] = [(*first, None)]
        for other in scans[1:]:
            alignment = self._align(first, other)
            if alignment:
                used.append((*other, alignment))
            else:
                self._message("scan_does_not_match", file=other[0].name)
        result, dpi = processing.build_master(
            [scan for _, scan, _ in used], [alignment for *_, alignment in used], geometry
        )
        return result, dpi, geometry, automatic, used

    def _ask_rebuild(self, name: str) -> None:
        """The scans or the settings of a photo have changed, so its master has to follow.

        It is made once for all changes until then, or not at all if they cancel each other out.
        """
        with self._lock:
            self._changes[name] += 1
            photo, before = self.library.photo(name), self._before.get(name)
            if before and photo.master and _same(before, self.library.read_sidecar(photo)):
                self._made[name] = self._changes[name]
                del self._before[name]
            elif photo.scans and name not in self._waiting:
                self._waiting.add(name)
                self._submit((name,), self._rebuild, name)

    def _rebuild(self, name: str) -> None:
        """Make the master from all scans of a photo, again if they change meanwhile."""
        while True:
            with self._lock:
                change = self._changes[name]
                if self._made[name] == change or not self.library.photo(name).scans:
                    self._waiting.discard(name)
                    return

            def check(change: int = change) -> None:
                if self._changes[name] != change:
                    raise _Changed

            files: dict[Path, Path] = {}
            try:
                save = self._make_master(name, files, check)
                with self._lock:
                    check()
                    save()
                    self._made[name] = change
                    self._before.pop(name, None)
                    self._waiting.discard(name)
                return
            except Exception as error:
                if self._changes[name] == change:
                    self._waiting.discard(name)
                    raise
                log.info("the scans of %s have changed: %r", name, error)
                for temporary in files.values():
                    temporary.unlink(missing_ok=True)

    def _make_master(
        self, name: str, files: dict[Path, Path], check: Callable[[], None]
    ) -> Callable[[], None]:
        """Write the new files next to their places. Returns what puts them there.

        ``files`` gets the new files by their places. ``check`` stops everything if it is in vain.
        """
        photo, sidecar, scans = self._load_scans(name, check)
        master = sidecar.setdefault("master", {})
        master.pop("empty", None)
        self._hand_on(master, scans[0])
        check()
        result, dpi, geometry, automatic, used = self._combine(scans, master)
        check()

        if "turn" not in master:
            turn, confidence = 0, 1.0
            if master.get("detect_turn", True):
                turn, confidence = orientation.detect(images.to_float(result))
            master.update(turn=turn, check_turn=confidence < orientation.SURE)
        result = np.rot90(result, -master["turn"] // 90)

        depth = self._depth(sidecar)
        plain = Plain(images.to_bits(result, depth))
        if look := master.get("freshen"):
            result = plain.apply(result, look)
        master_path = self.library.folder / f"{name}{self.settings.suffix}"
        files[master_path] = self._prepare_file(
            master_path, images.to_bits(result, depth), (dpi, dpi)
        )
        check()

        master.update(
            combined_from=[path.name for path, *_ in used],
            dpi=dpi,
            size_mm=[round(v / dpi * MM_PER_INCH, 1) for v in (result.shape[1], result.shape[0])],
            depth=depth,
            color="gray" if result.shape[2] == 1 else "color",
            angle=round(geometry.angle, 3),
            crop_mm=[round(v, 2) for v in geometry.crop],
            automatic={
                "angle": round(automatic.angle, 3),
                "crop_mm": [round(v, 2) for v in automatic.crop],
            },
        )
        angles = {p.name: (a.angle if a else 0.0) for p, _, a in used}
        for entry, (path, scan) in zip(self._entries(sidecar, scans), scans, strict=True):
            entry["used"] = path.name in angles
            if entry["used"]:
                lay = angles[path.name] - geometry.angle - master["turn"]
                entry["angle_on_glass"] = round(lay % 360, 1)
                self._put_upright(path, scan, entry, files)
                check()
            size = [round(scan.width, 1), round(scan.height, 1)]
            entry["size_mm"] = size[::-1] if entry.get("turn", 0) % 180 else size

        def save() -> None:
            for place, temporary in files.items():
                temporary.replace(place)
            self._keep_plain(name, master_path, plain)
            if photo.master and photo.master != master_path:
                photo.master.unlink(missing_ok=True)
            now = self.library.read_sidecar(self.library.photo(name))  # notes may have changed
            self.library.write_sidecar(name, now | {"master": master, "scans": sidecar["scans"]})
            for key in self._deletions.pop(name, []):
                with contextlib.suppress(FileNotFoundError):  # it was undone
                    self.library.trash.add(key, {"master_after": master})
            self._emptied.pop(name, None)
            self._message("saved", file=master_path.name)

        return save

    def _hand_on(self, master: MasterEntry, first: tuple[Path, Scan]) -> None:
        """Rotation and crop refer to a scan that is gone, so make them refer to the first one."""
        reference = master.pop("first", None)
        if not reference:
            return
        path = self.library.folder / reference["file"]
        alignment = None
        if path.exists():
            gone = self._load_scan(path, reference["entry"], master)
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
    def _depth(sidecar: Sidecar) -> int:
        """Of the master."""
        return max((entry.get("depth", 16) for entry in sidecar.get("scans", [])), default=16)

    def _keep_plain(self, name: str, path: Path, plain: Plain) -> None:
        self._plain[name, path.stat().st_mtime_ns] = plain
        while len(self._plain) > PLAIN_KEPT:
            del self._plain[next(iter(self._plain))]

    def _put_upright(
        self, path: Path, scan: Scan, entry: ScanEntry, files: dict[Path, Path]
    ) -> None:
        """Turn the file of a scan in steps of 90 degrees, this loses nothing."""
        turn = -round(entry["angle_on_glass"] / 90) * 90 % 360
        if turn == entry.get("turn", 0) or path.suffix.lower() in (".jpg", ".jpeg"):
            return
        dpi = scan.dpi[::-1] if turn % 180 else scan.dpi
        files[path] = self._prepare_file(path, np.rot90(scan.image, -turn // 90), dpi)
        entry["turn"] = turn

    @staticmethod
    def _entries(sidecar: Sidecar, scans: list[tuple[Path, Scan]]) -> list[ScanEntry]:
        entries = {entry["file"]: entry for entry in sidecar.setdefault("scans", [])}
        for path, scan in scans:
            if path.name not in entries:  # a scan that was copied into the folder
                entries[path.name] = {"file": path.name, "dpi": list(scan.dpi)}
                sidecar["scans"].append(entries[path.name])
        return [entries[path.name] for path, _ in scans]

    # --- Changes by the user -----------------------------------------------------------

    def _photo(self, name: str, *, calculating: bool = False) -> Photo:
        """A photo to change. ``calculating`` allows it also while the master is made, or while a
        new scan is on the way."""
        photo = self.library.photos().get(name)
        if not photo:
            raise RequestError("unknown_photo", name=name)
        requests = [request for request in (self._current, self._queued) if request]
        is_busy = name in self._busy or name in [request.photo for request in requests]
        if name in self._moving or (is_busy and not calculating):
            raise RequestError("photo_busy", name=name)
        return photo

    def _forget(self, name: str) -> None:
        """There is no photo with this name any more."""
        for known in (self._changes, self._made, self._before, self._deletions, self._emptied):
            known.pop(name, None)

    def update_settings(self, new: Settings) -> None:
        is_other = new.scanner != self.settings.scanner
        if is_other:
            self._check_idle()
        self.settings = new
        settings.save(settings.CONFIG_DIR / "settings.yaml", new)
        if is_other:
            self.scanner.wanted = new.scanner
            self.emit(self.scanner_state())
            threading.Thread(target=self.scanner.follow_choice, daemon=True).start()
        self.library = Library(new.path, new.suffix)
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
        new_name: str | None = None,
        note: str | None = None,
        taken: str | None = None,
        tags: list[str] | None = None,
    ) -> str:
        photo = self._photo(name)
        sidecar = self.library.read_sidecar(photo)
        if note is not None:
            sidecar["note"] = note
        if taken is not None:
            _set_taken(sidecar, self.parse_date(taken))
        if tags is not None:
            sidecar["tags"] = clean_tags(tags)
        if new_name and new_name != name:
            if settings.FORBIDDEN & set(new_name) or new_name.startswith("."):
                raise RequestError("invalid_name")
            try:
                for old, new in self.library.rename(photo, new_name):
                    self.previews.moved(old, new)
                self._forget(name)
                for key, (photo_name, day) in self._entered.items():
                    if photo_name == name:
                        self._entered[key] = new_name, day
            except FileExistsError as error:
                raise RequestError("name_exists", name=new_name) from error
            self._rename_entries(sidecar, name, new_name)
            name = new_name
        self.library.write_sidecar(name, sidecar)
        self.emit_photos()
        return name

    @staticmethod
    def _rename_entries(sidecar: Sidecar, name: str, new_name: str) -> None:
        for entry in [*sidecar.get("scans", []), *sidecar.get("note_scans", [])]:
            entry["file"] = new_name + entry["file"].removeprefix(name)
        if master := sidecar.get("master"):
            master["combined_from"] = [
                new_name + file.removeprefix(name) for file in master.get("combined_from", [])
            ]

    @staticmethod
    def parse_date(text: str) -> str:
        """The date or period that was typed, an empty text stands for none."""
        date = dates.parse(text)
        if text.strip() and not date:
            raise RequestError("invalid_date")
        return date or ""

    @_alone
    def describe(self, names: list[str], taken: str, note: str, tags: list[str]) -> None:
        """Set the date of several photos and add a note and tags, all only if given."""
        taken = self.parse_date(taken)
        sidecars = {name: self.library.read_sidecar(self._photo(name)) for name in names}
        for name, sidecar in sidecars.items():
            if taken:
                _set_taken(sidecar, taken)
            if note:
                sidecar["note"] = "\n".join(filter(None, [sidecar.get("note"), note]))
            if tags:
                sidecar["tags"] = clean_tags([*sidecar.get("tags", []), *tags])
            self.library.write_sidecar(name, sidecar)
        self._message("described")
        self.emit_photos()

    @_alone
    def turn(self, name: str, degrees: int, file: str | None = None) -> None:
        """Turn a photo with all its scans clockwise, or only one of its notes."""
        photo = self._photo(name)
        note = next((path for path in photo.notes.values() if path.name == file), None)
        if photo.scans and not note:
            sidecar = self.library.read_sidecar(photo)
            master = sidecar.setdefault("master", {})
            master.update(turn=(master.get("turn", 0) + degrees) % 360, check_turn=False)
            self.library.write_sidecar(name, sidecar)
            self._ask_rebuild(name)
            return
        path = note or photo.master
        if not path or path.suffix.lower() in (".jpg", ".jpeg"):
            raise RequestError("cannot_turn", name=name)
        self._moving.add(name)
        self._submit((name,), self._turn_file, name, path, degrees)

    def _turn_file(self, name: str, path: Path, degrees: int) -> None:
        try:
            dpi = images.read_dpi(path)
            if dpi and degrees % 180:
                dpi = dpi[::-1]
            self._write(path, np.rot90(images.read(path), -degrees // 90), dpi)
        finally:
            self._moving.discard(name)

    @_alone
    def edit(self, name: str, turn: int, angle: float, crop: list[float]) -> None:
        photo = self._photo(name)
        if not photo.scans:
            raise RequestError("no_scans", name=name)
        sidecar = self.library.read_sidecar(photo)
        master = sidecar.setdefault("master", {})
        automatic = master.get("automatic", {})
        edited = {"angle": angle, "crop_mm": crop} != automatic
        master.update(turn=turn % 360, check_turn=False, angle=angle, crop_mm=crop, edited=edited)
        self.library.write_sidecar(name, sidecar)
        self._ask_rebuild(name)

    def plain(self, name: str) -> Plain:
        """The small version of a master that is not freshened, for the editor."""
        photo = self._photo(name)
        if not photo.scans or not photo.master:
            raise RequestError("no_scans", name=name)
        with self._plain_lock:
            known = self._plain.get((name, photo.master.stat().st_mtime_ns))
            if known:
                return known
            master = self.library.read_sidecar(photo).get("master", {})
            if "freshen" in master:  # then only the scans show the print
                _, sidecar, scans = self._load_scans(name)
                result = np.rot90(self._combine(scans, master)[0], -master["turn"] // 90)
                plain = Plain(images.to_bits(result, self._depth(sidecar)))
            else:
                plain = Plain(images.read(photo.master))
            self._keep_plain(name, photo.master, plain)
            return plain

    def spot(self, name: str, x: float, y: float, size: float) -> list[float]:
        """The Lab colour of a place in the master that is not freshened."""
        master = self.library.read_sidecar(self._photo(name)).get("master", {})
        return self.plain(name).spot(x, y, min(size, SPOT_MM / master["size_mm"][0]))

    @_alone
    def freshen(self, names: list[str], look: Look) -> None:
        """Give photos the same settings, with everything at 0 none at all.

        Only those that look different then are made again.
        """
        after = look if visible(look) else None
        for name in dict.fromkeys(names):
            try:
                photo = self._photo(name)
                if not photo.scans:
                    raise RequestError("no_scans", name=name)
            except RequestError as error:  # the others still get them
                self._message(error.key, **error.params)
                continue
            sidecar = self.library.read_sidecar(photo)
            master = sidecar.setdefault("master", {})
            before = master.pop("freshen", None)
            if before == after:
                continue
            if after:
                master["freshen"] = after
            self.library.write_sidecar(name, sidecar)
            is_gray = master.get("color") == "gray"
            if visible(before, is_gray) != visible(after, is_gray):
                self._ask_rebuild(name)
        self.emit_photos()

    def jpgs(self, names: list[str]) -> Iterator[tuple[str, bytes]]:
        """Pictures to send to others, without photos whose master is not there yet."""
        for name in dict.fromkeys(names):
            photo = self.library.photo(name)
            sidecar = self.library.read_sidecar(photo)
            path, matrix = photo.master, None
            if not path and name not in self._busy:  # somebody has removed the master
                path = next(iter(photo.scans.values()), None)
                entries = [scan for scan in sidecar.get("scans", []) if path.name == scan["file"]]
                matrix = entries[0].get("matrix") if entries else None
            if path:
                yield f"{name}.jpg", export.jpg(path, sidecar, matrix)

    # --- Deleting and undoing it -------------------------------------------------------

    def delete_photos(self, names: list[str]) -> None:
        """A scan that is running for one of them becomes a photo of its own."""
        with self._lock:
            names = list(dict.fromkeys(names))
            running = self._current and self._current.photo
            photos = [self._photo(name, calculating=name == running) for name in names]
            if running in names and running in self._busy:
                raise RequestError("photo_busy", name=running)
            files = [path for photo in photos for path in photo.files]
            details = {photo.name: [path.name for path in photo.files] for photo in photos}
            key = self._to_trash(files, {"photos": details}, names[0])
            for name in names:
                self._forget(name)
        if len(photos) == 1:
            self._message("deleted", key, file=names[0])
        else:
            self._message("deleted_photos", key, n=len(photos))
        self.emit_photos()

    def _to_trash(self, files: list[Path], details: dict, name: str) -> str:
        try:
            return self.library.trash.put(files, details)
        except OSError as error:
            log.warning("cannot delete %s: %s", name, error)
            raise RequestError("cannot_delete", name=name) from error

    def delete_file(self, name: str, file: str) -> None:
        """Delete one scan or one note. The master follows in the background."""
        with self._lock:
            photo = self._photo(name, calculating=True)
            sidecar = self.library.read_sidecar(photo)
            path = self.library.folder / file
            if path in photo.notes.values():
                entries = {entry["file"]: entry for entry in sidecar.get("note_scans", [])}
                entry = entries.pop(file, {})
                key = self._to_trash([path], {"photo": name, "note": file, "entry": entry}, file)
                sidecar["note_scans"] = list(entries.values())
                self.library.write_sidecar(name, sidecar)
            elif path in photo.scans.values():
                key = self._delete_scan(photo, sidecar, path)
            else:
                raise RequestError("unknown_photo", name=file)
        self._message("deleted", key, file=file)
        self.emit_photos()

    def _delete_scan(self, photo: Photo, sidecar: Sidecar, path: Path) -> str:
        """Without any scan left, the photo waits for the new one that is on the way."""
        name, is_last = photo.name, len(photo.scans) == 1
        if is_last and name not in self._expected():
            raise RequestError("only_scan", name=name)
        before = copy.deepcopy(sidecar)
        entry = self._take_out(photo, sidecar, path)
        details = {
            "photo": name,
            "scan": path.name,
            "entry": entry,
            "master": before.get("master", {}),
        }
        files = [path]
        if is_last:
            sidecar["master"]["empty"] = True
            if photo.master:
                files.append(photo.master)
                details["file_of_master"] = photo.master.name
        key = self._to_trash(files, details, path.name)
        if "first" in sidecar["master"] and "first" not in before.get("master", {}):
            place = self.library.trash.file(key, path.name).relative_to(self.library.folder)
            sidecar["master"]["first"]["file"] = str(place)
        self.library.trash.add(key, {"master_now": sidecar["master"]})
        self.library.write_sidecar(name, sidecar)
        if name not in self._before:
            is_right = name not in self._busy and self._made[name] == self._changes[name]
            self._before[name] = before if is_right else None
        self._deletions.setdefault(name, []).append(key)
        if is_last and photo.master:
            self._emptied[name] = self.library.trash.file(key, photo.master.name)
        self._ask_rebuild(name)
        return key

    def _deleted(self, key: str) -> dict:
        try:
            return self.library.trash.details(key)
        except FileNotFoundError as error:
            raise RequestError("cannot_undo") from error

    def undo(self, key: str) -> None:
        """Bring back what was deleted, or take back a date that was entered by itself."""
        if key in self._entered:
            self._take_back_date(key)
            return
        details = self._deleted(key)
        if "photos" in details:
            self._restore_photos(key, details["photos"])
        elif "note" in details:
            self._restore_note(key, details)
        else:
            self._restore_scan(key, details)

    def _free_name(self, name: str) -> str:
        """The name of a deleted photo, or the next one if there is a new photo with this name."""
        taken = {*self.library.photos(), *self._busy}
        if name not in taken:
            return name
        numbered = re.fullmatch(r"(.+)-(\d{3,})", name)
        if numbered:
            prefix, digits = numbered[1], len(numbered[2])
            number = int(self.library.next_name(prefix, digits).rpartition("-")[2])
            names = (f"{prefix}-{n:0{digits}d}" for n in count(number))
        else:  # "name-2" would be the second scan of "name"
            names = (f"{name} ({n})" for n in count(2))
        return next(new for new in names if new not in taken)

    def _restore_photos(self, key: str, photos: dict[str, list[str]]) -> None:
        trash, restored = self.library.trash, []
        with self._lock:
            for name, files in photos.items():
                new_name = self._free_name(name)
                # The sidecar was the last one and comes first, it holds the others together.
                for file in reversed(files):
                    path = self.library.folder / (new_name + file.removeprefix(name))
                    trash.file(key, file).rename(path)
                if new_name != name:
                    sidecar = self.library.read_sidecar(self.library.photo(new_name))
                    if sidecar:
                        self._rename_entries(sidecar, name, new_name)
                        self.library.write_sidecar(new_name, sidecar)
                restored.append(new_name)
            trash.remove(key)
        if len(restored) == 1:
            self._message("restored", file=restored[0])
        else:
            self._message("restored_photos", n=len(restored))
        self.emit_photos()

    def _restore_note(self, key: str, details: dict) -> None:
        name, file = details["photo"], details["note"]
        with self._lock:
            photo = self._photo(name, calculating=True)
            path = self.library.folder / file
            if path.exists():
                path = path.with_name(f"{name}-note-{max(photo.notes) + 1}{path.suffix}")
            self.library.trash.file(key, file).rename(path)
            if details["entry"]:
                sidecar = self.library.read_sidecar(photo)
                entry = {**details["entry"], "file": path.name}
                sidecar.setdefault("note_scans", []).append(entry)
                self.library.write_sidecar(name, sidecar)
            self.library.trash.remove(key)
        self._message("restored", file=path.name)
        self.emit_photos()

    def _restore_scan(self, key: str, details: dict) -> None:
        trash, name, file = self.library.trash, details["photo"], details["scan"]
        with self._lock:
            photo = self._photo(name, calculating=True)
            sidecar = self.library.read_sidecar(photo)
            path = self.library.folder / file
            master = sidecar.get("master")
            is_same = master in (details.get("master_now"), details.get("master_after"))
            # A new scan is listed there before it has a file.
            files = {entry["file"] for entry in sidecar.get("scans", [])}
            files |= {scan.name for scan in photo.scans.values()}
            numbers = [int(Path(other).stem.rpartition("-")[2]) for other in files]
            number = int(path.stem.rpartition("-")[2])
            # Rotation and crop refer to the first scan. If they were changed since, it goes last.
            if number not in numbers and (is_same or number > min(numbers, default=number)):
                if is_same:
                    sidecar["master"] = details["master"]
            else:
                path = path.with_name(f"{name}-{max(numbers) + 1}{path.suffix}")
            if details["entry"]:
                sidecar.setdefault("scans", []).append({**details["entry"], "file": path.name})
            trash.file(key, file).rename(path)
            if own_master := details.get("file_of_master"):
                if photo.master or files:  # there is a new one, or will be
                    trash.file(key, own_master).unlink()
                else:
                    trash.file(key, own_master).rename(self.library.folder / own_master)
                self._emptied.pop(name, None)
            self.library.write_sidecar(name, sidecar)
            trash.remove(key)
            self._ask_rebuild(name)
        self._message("restored", file=path.name)
        self.emit_photos()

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
        """Make a scan a photo of its own. The masters follow in the background."""
        with self._lock:
            photo = self._photo(name)
            path = next((path for path in photo.scans.values() if path.name == file), None)
            if not path or len(photo.scans) < 2:
                raise RequestError("unknown_photo", name=file)
            sidecar = self.library.read_sidecar(photo)
            options = ("cut_border", "detect_turn", "remove_streaks", "even_light", "freshen")
            master = sidecar.get("master", {})
            new_master = {key: master[key] for key in options if key in master}
            entry = self._take_out(photo, sidecar, path)
            new_name = self._next_name()
            new_path = path.with_name(f"{new_name}-1{path.suffix}")
            if sidecar["master"].get("first", {}).get("file") == path.name:
                sidecar["master"]["first"]["file"] = new_path.name
            if entry.get("used"):  # its direction is already known
                new_master |= {"turn": entry.get("turn", 0), "check_turn": False}
            scans = [{**entry, "file": new_path.name}] if entry else []
            new_sidecar = {"tags": sidecar.get("tags", []), "master": new_master, "scans": scans}
            self.library.write_sidecar(new_name, new_sidecar)
            path.rename(new_path)
            self.previews.moved(path, new_path)
            self.library.write_sidecar(name, sidecar)
            for changed in (name, new_name):
                self._ask_rebuild(changed)
        self._message("split", file=path.name, name=new_name)
        self.emit_photos()

    def merge(self, names: list[str]) -> None:
        """Move the scans and notes of all photos to the first one."""
        names = sorted(set(names))
        with self._lock:
            for name in names:
                if not self._photo(name).scans:
                    raise RequestError("no_scans", name=name)
            self._merge(*names)

    def _merge(self, target: str, *others: str) -> None:
        photos = self.library.photos()
        sidecar = self.library.read_sidecar(photos[target])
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
            for group, key, infix in (("scans", "scans", ""), ("notes", "note_scans", "note-")):
                own_files = getattr(photos[target], group)
                entries = {entry["file"]: entry for entry in other.get(key, [])}
                for path in getattr(photo, group).values():
                    number = max(own_files, default=0) + 1
                    new_path = path.with_name(f"{target}-{infix}{number}{path.suffix}")
                    own_files[number] = new_path
                    moves.append((path, new_path))
                    if path.name in entries:
                        entry = {**entries[path.name], "file": new_path.name}
                        sidecar.setdefault(key, []).append(entry)
        sidecar["note"] = "\n".join(text for text in texts if text)
        first = next((one for one in dated if one.get("taken")), {})
        sidecar |= {"taken": first.get("taken", ""), "stamped": first.get("stamped", "")}
        sidecar["dismissed"] = list(dict.fromkeys(dismissed))
        sidecar["tags"] = clean_tags(tags)
        self.library.write_sidecar(target, sidecar)
        for path, new_path in moves:
            path.rename(new_path)
            self.previews.moved(path, new_path)
        for name in others:
            for path in (photos[name].master, photos[name].sidecar):
                if path:
                    path.unlink()
            self._forget(name)
        self._ask_rebuild(target)
        self.emit_photos()
        self._message("merged", n=len(others) + 1, name=target)
