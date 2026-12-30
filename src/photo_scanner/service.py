"""Runs scans and keeps the masters up to date."""

import logging
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import count
from pathlib import Path

import cv2
import numpy as np

from photo_scanner import dates, export, images, orientation, processing, settings
from photo_scanner.capabilities import Capabilities
from photo_scanner.freshen import Look, Plain, visible
from photo_scanner.images import MM_PER_INCH
from photo_scanner.library import Library, Photo
from photo_scanner.live import LiveView
from photo_scanner.processing import Alignment, Geometry, LightField, Scan
from photo_scanner.profile import Profile, load_light
from photo_scanner.scanner import Area, Found, Scanner, ScannerError, ScanStopped
from photo_scanner.settings import ScannerSettings, ScanSettings, Settings, own
from photo_scanner.sidecar import MasterEntry, ScanEntry, Sidecar, clean_tags

log = logging.getLogger(__name__)

PLAIN_KEPT = 12  # photos that open quickly in the editor for freshening up
SPOT_MM = 1  # that are measured at most when a colour is picked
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


class Service:
    def __init__(self, emit: Callable[[dict], None]) -> None:
        self.emit = emit
        self.settings = settings.load(settings.CONFIG_DIR / "settings.yaml", Settings)
        self.library = Library(self.settings.path, self.settings.suffix)
        self.live = LiveView()
        self.setup: Setup | None = None
        self.scanner = Scanner(self._on_button, self._on_scanner, self._on_change)
        self.scanner.wanted = self.settings.scanner
        self.profile: Profile | None = None  # of the scanner in use, or of the last one
        self._status: dict = {"phase": "idle"}
        self._status_ends: float | None = 0.0  # None if it is not known
        self._done = 0.0  # share of the current phase that has been read
        self._stopping = False
        self._queued: Request | None = None
        self._scanned_photo: str | None = None  # gets a new scan or note right now
        self._lock = threading.RLock()
        self._jobs = ThreadPoolExecutor(1, thread_name_prefix="jobs")
        self._busy: dict[str | None, int] = {}  # None stands for scans without a photo yet
        self._alignments: dict[tuple, Alignment | None] = {}
        self._plain: dict[tuple[str, int], Plain] = {}  # by name and time of the master
        self._plain_lock = threading.Lock()

    def start(self) -> None:
        self.library.trash.clean()
        self.scanner.start()

    def close(self) -> None:
        self.scanner.close()

    # --- State for the browser ---------------------------------------------------------

    def scanner_state(self) -> dict:
        remaining = self._status_ends and round(max(0.0, self._status_ends - time.monotonic()), 1)
        light = self.profile and self.profile.light
        return {
            "type": "scanner",
            "connected": self.scanner.connected,
            "driver": self.scanner.has_driver,
            "scanners": [{"id": found.id, "label": found.label} for found in self.scanner.found],
            "current": self.profile and self.profile.id,
            "queued": self._queued is not None,
            "stopping": self._stopping,
            "light": light[1] if light else None,
            "setup": self.setup
            and {"measured": self.setup.measured, "streaks": self.setup.streaks},
            "live": self.live.version,
            "position": self.live.position,
            **self._status,
            "remaining": remaining,
            "done": self._done,
        }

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

    def settings_state(self) -> dict:
        state = {"type": "settings", **self.settings.model_dump()}
        if not self.profile:
            return state | {"capabilities": None, "scanner_settings": None, "estimates": None}
        return state | {
            "capabilities": asdict(self.profile.capabilities),
            "scanner_settings": self.profile.settings.model_dump(),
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

    def _set_status(self, phase: str, seconds: float | None = 0, **details: object) -> None:
        self._status = {"phase": phase, "total": seconds, **details}
        self._status_ends = None if seconds is None else time.monotonic() + seconds
        self._done = 0.0
        self.emit(self.scanner_state())

    # --- Scanning ----------------------------------------------------------------------

    def _on_scanner(self, found: Found, capabilities: Capabilities) -> None:
        if self.profile and self.profile.id != found.id:
            self.setup = None
        self.profile = Profile(found, capabilities)
        self.emit(self.settings_state())

    def _on_change(self) -> None:
        self.emit(self.scanner_state())
        self._follow_choice()

    def _follow_choice(self) -> None:
        """Change to the chosen scanner as soon as it is there and no scan is running."""
        self.scanner.wanted = wanted = self.settings.scanner
        with self._lock:
            if self._status["phase"] != "idle" or not self.scanner.connected:
                return
            if wanted != self.profile.id and wanted in [f.id for f in self.scanner.found]:
                threading.Thread(target=self.scanner.restart, daemon=True).start()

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
        if not self.scanner.connected:
            raise RequestError("not_connected")
        if request.photo and request.photo not in self.library.photos():
            raise RequestError("unknown_photo", name=request.photo)
        with self._lock:
            if self._status["phase"] == "returning":
                self._queued = request
                self.emit(self.scanner_state())
                return
            if self._status["phase"] != "idle":
                raise RequestError("scanner_busy")
            self._scanned_photo = request.photo
            glass, preview = self.profile.glass, self._preview_dpi
            self.live.clear(glass)
            seconds = self.profile.times.scan((preview, preview), glass.height)
            self._set_status("searching", seconds, kind=request.kind)
        threading.Thread(target=self._run, args=(request,), daemon=True, name="scan").start()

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
            self._scanned_photo = None
            self._stopping = False
            seconds = self.profile.return_seconds
            self._set_status(
                "returning", seconds, kind=request.kind, stopped=stopped, failed=failed
            )
        time.sleep(seconds)
        with self._lock:
            queued, self._queued = self._queued, None
            self._set_status("idle")
        if queued:
            try:
                self.request(queued)
            except RequestError as error:
                self._message(error.key, **error.params)
        else:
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
        self.live.position = None
        if self._stopping:
            raise ScanStopped("stopped")
        self.profile.times.learn(dpi, marks)
        self.emit(self.settings_state())
        return samples

    def _scan_glass(self) -> np.ndarray:
        """The whole glass in a low resolution, as good as the scanner can."""

        def progress(fraction: float) -> None:
            self._done = fraction

        scanner = self.profile.capabilities
        dpi = scanner.preview_dpi, scanner.preview_dpi
        color, depth = scanner.colors[0], max(scanner.depths)
        return self._scan(self.profile.glass, dpi, color, depth, progress)

    def _scan_photos(self, request: Request) -> None:
        options = self._options(request.kind)
        started = _now()
        linear = self.profile.capabilities.linear
        preview = images.samples_to_srgb(self._scan_glass(), linear)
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
        total = _sum([self.profile.times.scan(dpi, area.height) for area in areas])
        self._set_status("scanning", total, kind=request.kind, photos=len(found))
        recent: list[str] = []
        if request.kind == "auto":  # after the earlier scans are saved, before the new ones
            self._submit((), lambda: recent.extend(self._recent_photos()))
        for index, (group, area) in enumerate(zip(groups, areas, strict=True)):
            progress = self._progress(dpi, areas, index)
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
                if not request.photo:
                    self._hold(None)  # until it is clear which photo it is
                names = (request.photo,) if request.photo else ()
                self._submit(names, self._store, request, part, entry, options, recent)

    def _progress(
        self, dpi: tuple[int, int], areas: list[Area], index: int
    ) -> Callable[[float], None]:
        """Correct the remaining time with what the scanner has really done."""
        times = self.profile.times
        reading = times.reading(dpi, areas[index].height)
        later = _sum([times.scan(dpi, area.height) for area in areas[index + 1 :]])
        heights = [area.height for area in areas]

        def progress(fraction: float) -> None:
            self._done = (sum(heights[:index]) + fraction * heights[index]) / sum(heights)
            if reading is not None:
                self._status_ends = time.monotonic() + (1 - fraction) * reading + later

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
        sheet = images.samples_to_linear(self._scan_glass(), linear)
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
        for name in names:
            self._busy[name] = self._busy.get(name, 0) + 1
        self.emit(self.photos_state())

    def _release(self, *names: str | None) -> None:
        for name in names:
            self._busy[name] -= 1
            if not self._busy[name]:
                del self._busy[name]
        self.emit(self.photos_state())

    def _write(self, path: Path, image: np.ndarray, dpi: tuple[float, float] | None) -> None:
        file_format = self.settings.file_format
        if (path.suffix.lower() == ".png") != (file_format == "png"):
            file_format = "png" if path.suffix.lower() == ".png" else "tiff-zlib"
        temporary = path.with_name(f".{path.stem}.part{path.suffix}")
        images.write(temporary, image, dpi, file_format)
        own(temporary)
        temporary.replace(path)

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
            path = self.library.photo(name).master
            if not path:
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
            target = request.photo or self._find_same(image, entry, options, recent)
            with self._lock:  # deleted photos may come back with a free name
                name = target or self._next_name()
                self._hold(name)
        finally:
            if not request.photo:
                self._release(None)
        try:
            self._save_scan(name, target, request, image, entry, options)
            self.emit(self.photos_state())
            if target and not request.photo:
                self._message("recognised", name=target)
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
        sidecar = self.library.read_sidecar(self.library.photo(name))
        applied = ("position_mm", "matrix")
        entry = {k: v for k, v in entry.items() if k not in applied} | {"dpi": [dpi, dpi]}
        sidecar.setdefault("note_scans", []).append({"file": path.name, **entry})
        self.library.write_sidecar(name, sidecar)
        self._message("saved", file=path.name)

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

    def _load_scans(self, name: str) -> tuple[Photo, Sidecar, list[tuple[Path, Scan]]]:
        """All scans of a photo, as they lay on the glass."""
        photo = self.library.photo(name)
        sidecar = self.library.read_sidecar(photo)
        master = sidecar.get("master", {})
        entries = {entry["file"]: entry for entry in sidecar.get("scans", [])}
        scans = []
        for path in photo.scans.values():
            entry = entries.get(path.name) or {
                "dpi": [round(v) for v in images.read_dpi(path) or (300, 300)]
            }
            scan = self._prepare(
                np.ascontiguousarray(np.rot90(images.read(path), entry.get("turn", 0) // 90)),
                entry,
                master.get("remove_streaks", True),
                master.get("even_light", True),
            )
            scans.append((path, scan))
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

    def _rebuild(self, name: str) -> None:
        """Make the master from all scans of a photo."""
        photo, sidecar, scans = self._load_scans(name)
        master = sidecar.setdefault("master", {})
        result, dpi, geometry, automatic, used = self._combine(scans, master)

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
        self._write(master_path, images.to_bits(result, depth), (dpi, dpi))
        self._keep_plain(name, master_path, plain)
        if photo.master and photo.master != master_path:
            photo.master.unlink()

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
                self._put_upright(path, scan, entry)
            size = [round(scan.width, 1), round(scan.height, 1)]
            entry["size_mm"] = size[::-1] if entry.get("turn", 0) % 180 else size
        self.library.write_sidecar(name, sidecar)
        self._message("saved", file=master_path.name)

    @staticmethod
    def _depth(sidecar: Sidecar) -> int:
        """Of the master."""
        return max((entry.get("depth", 16) for entry in sidecar.get("scans", [])), default=16)

    def _keep_plain(self, name: str, path: Path, plain: Plain) -> None:
        self._plain[name, path.stat().st_mtime_ns] = plain
        while len(self._plain) > PLAIN_KEPT:
            del self._plain[next(iter(self._plain))]

    def _put_upright(self, path: Path, scan: Scan, entry: ScanEntry) -> None:
        """Turn the file of a scan in steps of 90 degrees, this loses nothing."""
        turn = -round(entry["angle_on_glass"] / 90) * 90 % 360
        if turn == entry.get("turn", 0) or path.suffix.lower() in (".jpg", ".jpeg"):
            return
        dpi = scan.dpi[::-1] if turn % 180 else scan.dpi
        self._write(path, np.rot90(scan.image, -turn // 90), dpi)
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

    def _photo(self, name: str) -> Photo:
        photo = self.library.photos().get(name)
        if not photo:
            raise RequestError("unknown_photo", name=name)
        queued = self._queued.photo if self._queued else None
        if name in self._busy or name in (self._scanned_photo, queued):
            raise RequestError("photo_busy", name=name)
        return photo

    def update_settings(self, new: Settings) -> None:
        self.settings = new
        settings.save(settings.CONFIG_DIR / "settings.yaml", new)
        self._follow_choice()
        self.library = Library(new.path, new.suffix)
        self.emit(self.settings_state())
        self.emit(self.photos_state())

    def update_scanner_settings(self, new: ScannerSettings) -> None:
        if not self.profile:
            raise RequestError("not_connected")
        self.profile.save_settings(new)
        self.emit(self.settings_state())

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
            sidecar["taken"] = self.parse_date(taken)
        if tags is not None:
            sidecar["tags"] = clean_tags(tags)
        if new_name and new_name != name:
            if settings.FORBIDDEN & set(new_name) or new_name.startswith("."):
                raise RequestError("invalid_name")
            try:
                self.library.rename(photo, new_name)
            except FileExistsError as error:
                raise RequestError("name_exists", name=new_name) from error
            self._rename_entries(sidecar, name, new_name)
            name = new_name
        self.library.write_sidecar(name, sidecar)
        self.emit(self.photos_state())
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

    def describe(self, names: list[str], taken: str, note: str, tags: list[str]) -> None:
        """Set the date of several photos and add a note and tags, all only if given."""
        taken = self.parse_date(taken)
        sidecars = {name: self.library.read_sidecar(self._photo(name)) for name in names}
        for name, sidecar in sidecars.items():
            if taken:
                sidecar["taken"] = taken
            if note:
                sidecar["note"] = "\n".join(filter(None, [sidecar.get("note"), note]))
            if tags:
                sidecar["tags"] = clean_tags([*sidecar.get("tags", []), *tags])
            self.library.write_sidecar(name, sidecar)
        self._message("described")
        self.emit(self.photos_state())

    def turn(self, name: str, degrees: int, file: str | None = None) -> None:
        """Turn a photo with all its scans clockwise, or only one of its notes."""
        photo = self._photo(name)
        note = next((path for path in photo.notes.values() if path.name == file), None)
        if photo.scans and not note:
            sidecar = self.library.read_sidecar(photo)
            master = sidecar.setdefault("master", {})
            master.update(turn=(master.get("turn", 0) + degrees) % 360, check_turn=False)
            self.library.write_sidecar(name, sidecar)
            self._submit((name,), self._rebuild, name)
            return
        path = note or photo.master
        if not path or path.suffix.lower() in (".jpg", ".jpeg"):
            raise RequestError("cannot_turn", name=name)
        self._submit((name,), self._turn_file, path, degrees)

    def _turn_file(self, path: Path, degrees: int) -> None:
        dpi = images.read_dpi(path)
        if dpi and degrees % 180:
            dpi = dpi[::-1]
        self._write(path, np.rot90(images.read(path), -degrees // 90), dpi)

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
        self._submit((name,), self._rebuild, name)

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
                self._submit((name,), self._rebuild, name)
        self.emit(self.photos_state())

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
        photos = [self._photo(name) for name in dict.fromkeys(names)]
        files = [path for photo in photos for path in photo.files]
        details = {photo.name: [path.name for path in photo.files] for photo in photos}
        key = self.library.trash.put(files, {"photos": details})
        if len(photos) == 1:
            self._message("deleted", key, file=names[0])
        else:
            self._message("deleted_photos", key, n=len(photos))
        self.emit(self.photos_state())

    def delete_file(self, name: str, file: str) -> None:
        """Delete one scan or one note."""
        photo = self._photo(name)
        note = next((path for path in photo.notes.values() if path.name == file), None)
        scan = next((path for path in photo.scans.values() if path.name == file), None)
        if note:
            sidecar = self.library.read_sidecar(photo)
            entries = {entry["file"]: entry for entry in sidecar.get("note_scans", [])}
            entry = entries.pop(file, {})
            key = self.library.trash.put([note], {"photo": name, "note": file, "entry": entry})
            sidecar["note_scans"] = list(entries.values())
            self.library.write_sidecar(name, sidecar)
            self._message("deleted", key, file=file)
        elif scan and len(photo.scans) > 1:
            self._submit((name,), self._delete_scan, name, scan)
        else:
            raise RequestError("unknown_photo", name=file)
        self.emit(self.photos_state())

    def _delete_scan(self, name: str, path: Path) -> None:
        master = self.library.read_sidecar(self.library.photo(name)).get("master", {})
        entry = self._take_out(name, path)
        details = {"photo": name, "scan": path.name, "entry": entry, "master": master}
        key = self.library.trash.put([path], details)
        self._rebuild(name)
        after = self.library.read_sidecar(self.library.photo(name))["master"]
        self.library.trash.add(key, {"master_after": after})
        self._message("deleted", key, file=path.name)

    def _deleted(self, key: str) -> dict:
        try:
            return self.library.trash.details(key)
        except FileNotFoundError as error:
            raise RequestError("cannot_undo") from error

    def undo(self, key: str) -> None:
        """Bring back what was deleted."""
        details = self._deleted(key)
        if "photos" in details:
            self._restore_photos(key, details["photos"])
        elif "note" in details:
            self._restore_note(key, details)
        else:
            self._photo(details["photo"])
            self._submit((details["photo"],), self._restore_scan, key)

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
        self.emit(self.photos_state())

    def _restore_note(self, key: str, details: dict) -> None:
        name, file = details["photo"], details["note"]
        photo = self._photo(name)
        path = self.library.folder / file
        if path.exists():
            path = path.with_name(f"{name}-note-{max(photo.notes) + 1}{path.suffix}")
        self.library.trash.file(key, file).rename(path)
        if details["entry"]:
            sidecar = self.library.read_sidecar(photo)
            sidecar.setdefault("note_scans", []).append({**details["entry"], "file": path.name})
            self.library.write_sidecar(name, sidecar)
        self.library.trash.remove(key)
        self._message("restored", file=path.name)
        self.emit(self.photos_state())

    def _restore_scan(self, key: str) -> None:
        details = self._deleted(key)  # again, it may have come back meanwhile
        name, file = details["photo"], details["scan"]
        photo = self.library.photo(name)
        sidecar = self.library.read_sidecar(photo)
        path = self.library.folder / file
        if sidecar.get("master") == details.get("master_after") and not path.exists():
            sidecar["master"] = details["master"]
        else:  # the crop refers to the first scan and was changed since, so this one goes last
            path = path.with_name(f"{name}-{max(photo.scans) + 1}{path.suffix}")
        if details["entry"]:
            sidecar.setdefault("scans", []).append({**details["entry"], "file": path.name})
        self.library.write_sidecar(name, sidecar)
        self.library.trash.file(key, file).rename(path)
        self.library.trash.remove(key)
        self._rebuild(name)
        self._message("restored", file=path.name)

    def _take_out(self, name: str, path: Path) -> ScanEntry:
        """Remove a scan from the sidecar of its photo, what happens to the file comes next."""
        photo, sidecar, scans = self._load_scans(name)
        master = sidecar.get("master", {})
        if path == next(iter(photo.scans.values())) and "crop_mm" in master:
            # Rotation and crop refer to the first scan, so hand them on to the next one.
            alignment = self._align(scans[0], scans[1])
            if alignment:
                moved = processing.move_geometry(
                    Geometry(master["angle"], tuple(master["crop_mm"])),
                    scans[0][1],
                    scans[1][1],
                    alignment,
                )
                moved, quarters = processing.normalised(moved, scans[1][1])
                turn = (master.get("turn", 0) + quarters) % 360
                master.update(angle=moved.angle, crop_mm=list(moved.crop), turn=turn)
            else:
                for key in ("turn", "edited"):
                    master.pop(key, None)
        entries = {entry["file"]: entry for entry in sidecar.get("scans", [])}
        entry = entries.pop(path.name, {})
        sidecar["scans"] = list(entries.values())
        self.library.write_sidecar(name, sidecar)
        return entry

    def split(self, name: str, file: str) -> None:
        """Make a scan a photo of its own."""
        photo = self._photo(name)
        path = next((path for path in photo.scans.values() if path.name == file), None)
        if not path or len(photo.scans) < 2:
            raise RequestError("unknown_photo", name=file)
        self._submit((name,), self._split, name, path)

    def _split(self, name: str, path: Path) -> None:
        before = self.library.read_sidecar(self.library.photo(name))
        master, tags = before.get("master", {}), before.get("tags", [])
        entry = self._take_out(name, path)
        with self._lock:
            new_name = self._next_name()
            self._hold(new_name)
        new_path = path.with_name(f"{new_name}-1{path.suffix}")
        options = ("cut_border", "detect_turn", "remove_streaks", "even_light", "freshen")
        new_master = {key: master[key] for key in options if key in master}
        if entry.get("used"):  # its direction is already known
            new_master |= {"turn": entry.get("turn", 0), "check_turn": False}
        scans = [{**entry, "file": new_path.name}] if entry else []
        try:
            new_sidecar = {"tags": tags, "master": new_master, "scans": scans}
            self.library.write_sidecar(new_name, new_sidecar)
            path.rename(new_path)
            self._rebuild(name)
            self._rebuild(new_name)
        finally:
            self._release(new_name)
        self._message("split", file=path.name, name=new_name)

    def merge(self, names: list[str]) -> None:
        """Move the scans and notes of all photos to the first one."""
        names = sorted(set(names))
        for name in names:
            if not self._photo(name).scans:
                raise RequestError("no_scans", name=name)
        self._submit(names, self._merge, *names)

    def _merge(self, target: str, *others: str) -> None:
        photos = self.library.photos()
        sidecar = self.library.read_sidecar(photos[target])
        texts, taken = [sidecar.get("note", "")], [sidecar.get("taken")]
        tags = sidecar.get("tags", [])
        moves: list[tuple[Path, Path]] = []
        for photo in (photos[name] for name in others):
            other = self.library.read_sidecar(photo)
            texts.append(other.get("note", ""))
            taken.append(other.get("taken"))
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
        sidecar["taken"] = next(filter(None, taken), "")
        sidecar["tags"] = clean_tags(tags)
        self.library.write_sidecar(target, sidecar)
        for path, new_path in moves:
            path.rename(new_path)
        for name in others:
            for path in (photos[name].master, photos[name].sidecar):
                if path:
                    path.unlink()
        self.emit(self.photos_state())
        self._rebuild(target)
        self._message("merged", n=len(others) + 1, name=target)
