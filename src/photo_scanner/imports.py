"""Pictures from a camera that take the place of a scan.

An upload is only confirmed once its file lies on the disk of the computer, together with what is to
be done with it. From there every photo in it gets a copy of its own and goes the way of a scan. The
upload stays until all of them are kept, so nothing gets lost whenever the app is ended.
"""

import contextlib
import hashlib
import json
import logging
import math
import os
import threading
from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO
from uuid import uuid4

import numpy as np

from photo_scanner import camera, images, processing, raw
from photo_scanner.cameras import Cameras
from photo_scanner.changes import write_safely
from photo_scanner.errors import RequestError
from photo_scanner.settings import make_folder, own
from photo_scanner.workers import all_memory, queue

if TYPE_CHECKING:
    from photo_scanner.service import Service

log = logging.getLogger(__name__)

SUFFIXES = {".cr2", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
FAILED_KEPT = 100  # that a browser can ask about
# Memory for a picture while its photos are looked for and straightened, for every byte of it
FACTOR, MORE = 3.5, 200_000_000
PATIENCE = 60  # seconds that this waits for memory at most
SHEET_SIZE = 1200  # pixels of the picture that shows the white sheet


def not_kept(name: str, error: OSError) -> RequestError:
    log.warning("cannot keep %s: %s", name, error)
    return RequestError("no_space_for_import", name=name)


@dataclass(eq=False)
class Upload:
    """A file that has arrived, and what is to be done with it."""

    id: str
    name: str  # that the file had
    suffix: str
    digest: str
    kind: str  # photo, scan or note
    folder: str  # the base of the folders with photos
    library: str  # its id
    place: str  # the folder for the photos, from the base
    photo: str | None
    others: list[str]  # captures of its scans, they tell that it is this photo
    options: dict
    is_begun: bool = False  # some of its photos may be there already


class Arriving:
    """A file while it is written."""

    def __init__(self, folder: Path, name: str, upload: str | None = None) -> None:
        self.name, self.suffix = name, Path(name).suffix.lower()
        if self.suffix not in SUFFIXES:
            raise RequestError("no_picture", name=name)
        self.upload = upload or uuid4().hex  # the page gives the same one if it sends it again
        make_folder(folder)
        self.path = folder / f".{uuid4().hex}{self.suffix}"
        self._digest = hashlib.sha256()
        self._file: BinaryIO = self.path.open("wb")

    def write(self, data: bytes) -> None:
        self._digest.update(data)
        self._file.write(data)

    def finish(self) -> str:
        """It is on the disk after that. Returns what tells it from all other files."""
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()
        own(self.path)
        try:
            shape = images.read_shape(self.path)
        except Exception as error:  # whatever is wrong with a file from somewhere else
            log.info("%s is no picture: %s", self.name, error)
            raise RequestError("no_picture", name=self.name) from error
        if min(shape[:2]) < 100:
            raise RequestError("no_picture", name=self.name)
        return self._digest.hexdigest()

    def forget(self) -> None:
        self._file.close()
        with contextlib.suppress(OSError):
            self.path.unlink(missing_ok=True)


def _checked(image: np.ndarray, name: str) -> np.ndarray:
    """Some TIFF files hold something else than a photo."""
    is_picture = (
        image.ndim == 3 and image.shape[2] in (1, 3) and image.dtype in (np.uint8, np.uint16)
    )
    if not is_picture:
        raise RequestError("no_picture", name=name)
    return np.ascontiguousarray(image)


class Imports:
    def __init__(self, service: "Service", folder: Path) -> None:
        self._service, self._folder = service, folder / "imports"
        self._broken = folder / "unsaved" / "broken"
        self.cameras = Cameras(folder / "cameras.yaml")
        self._waiting = {upload.id: upload for upload in self._kept()}
        self._running: set[str] = set()
        self._litter: list[Path] = []  # is done, but could not be removed yet
        self._failed: dict[str, str] = {}  # the reasons why the last ones could not be read
        # How many photos were made of the last files, and how many more there are in them
        self._made: dict[str, tuple[int, int]] = {}
        self._jobs = queue("import")
        self._last = datetime.min  # when a file was taken, no two have the same second
        self._lock = threading.Lock()
        self._sheet: tuple[camera.Setup, bytes] | None = None  # not saved yet

    # --- What the browser shows --------------------------------------------------------

    def state(self) -> dict:
        waiting, failed = list(self._waiting), dict(self._failed)
        return {"waiting": waiting, "failed": failed, "made": dict(self._made)}

    @staticmethod
    def _note[T](known: dict[str, T], upload: Upload, value: T) -> None:
        """Only for the last ones."""
        known[upload.id] = value
        while len(known) > FAILED_KEPT:
            del known[next(iter(known))]

    @property
    def places(self) -> list[str]:
        """The folders to which something is on the way, and the photos."""
        uploads = list(self._waiting.values())
        return [name for one in uploads for name in (f"{one.place}/import", one.photo) if name]

    @property
    def is_busy(self) -> bool:
        return bool(self._running)

    @property
    def has_late(self) -> bool:
        """Whether something could not be done the last time."""
        return bool(self._litter or self._waiting.keys() - self._running)

    # --- Uploads -----------------------------------------------------------------------

    def begin(self, name: str, upload: str | None = None) -> Arriving:
        return Arriving(self._folder, name, upload)

    def known(self, digest: str, place: str, photo: str | None = None) -> str | None:
        """The photo in a folder that has the same file already. Without ``photo`` all photos in the
        file have to be there, otherwise one that was deleted could not come back."""
        for upload in list(self._waiting.values()):
            if (upload.digest, upload.place, upload.photo) == (digest, place, photo):
                return upload.name
        try:
            return self._service.photo_with(digest, place, photo)
        except OSError as error:  # the drive is missing, and the picture waits for it
            log.warning("cannot look for the same picture: %s", error)
            return None

    def is_taken(self, upload: str, place: str) -> bool:
        """Whether an upload has arrived before, and only the answer was lost."""
        if upload in self._waiting or upload in self._made or upload in self._failed:
            return True
        try:
            return self._service.has_upload(place, upload)
        except OSError:
            return False  # its photos are looked for again before they are made

    def take(
        self,
        arriving: Arriving,
        digest: str,
        kind: str,
        place: str,
        photo: str | None,
        others: list[str] | None = None,
        *,
        is_repeated: bool = False,
    ) -> str:
        """Confirm an upload. Everything else follows in the background. ``others`` tell which photo
        was meant before the file was sent, that takes a while. With
        ``is_repeated`` some of its photos may be there already."""
        service = self._service
        upload = Upload(
            arriving.upload,
            arriving.name,
            arriving.suffix,
            digest,
            kind,
            str(service.library.folder),
            service.library.usual.known,
            place,
            photo,
            others or self._captures_of(photo),
            service.finish_for(kind),
            is_begun=is_repeated,
        )
        details = {key: value for key, value in asdict(upload).items() if key != "is_begun"}
        try:
            arriving.path.rename(self._file(upload))
            # Until this is there, the upload was never confirmed.
            write_safely(self._folder / f"{upload.id}.json", json.dumps(details))
        except OSError as error:
            self._forget(upload)
            raise not_kept(upload.name, error) from error
        self._waiting[upload.id] = upload
        self._start(upload)
        return upload.id

    def _captures_of(self, photo: str | None) -> list[str]:
        try:
            return self._service.captures_of(photo) if photo else []
        except OSError:  # the drive is missing
            return []

    def _file(self, upload: Upload) -> Path:
        return self._folder / f"{upload.id}{upload.suffix}"

    def is_uploaded(self, capture: str) -> bool:
        """Whether a photo can be made again, because the file with it is still here."""
        return (self._folder / f"{capture.partition('-')[0]}.json").exists()

    def _kept(self) -> Iterator[Upload]:
        """Those from before the app was started."""
        known = {field.name for field in fields(Upload)}
        for path in sorted(self._folder.glob("[!.]*.json"), key=lambda path: path.stat().st_mtime):
            try:
                details = json.loads(path.read_text(encoding="utf-8"))
                yield Upload(
                    **{k: v for k, v in details.items() if k in known} | {"is_begun": True}
                )
            except (OSError, ValueError, TypeError) as error:
                log.warning("cannot read %s: %s", path, error)
        for path in self._folder.glob("*"):  # they were never confirmed
            is_lost = path.suffix != ".json" and not path.with_suffix(".json").exists()
            if is_lost or path.name.startswith("."):
                with contextlib.suppress(OSError):
                    path.unlink()

    def resume(self) -> None:
        """Go on with everything that waits here, now that the folder with the photos is there."""
        self._tidy()
        for upload in list(self._waiting.values()):
            self._start(upload)

    def _start(self, upload: Upload) -> None:
        with self._lock:
            if upload.id in self._running:
                return
            self._running.add(upload.id)
        with contextlib.suppress(RuntimeError):  # the app is about to end
            self._jobs.submit(self._run, upload)
        self._service.emit_all()

    def close(self) -> None:
        self._jobs.shutdown(wait=False, cancel_futures=True)

    def _run(self, upload: Upload) -> None:
        service = self._service
        try:
            if upload.id not in self._waiting:
                return
            if not service.is_open:
                raise OSError("the folder with the photos is not there")
            self._import(upload)
            self._forget(upload)
        except OSError as error:  # it stays here and is tried again
            upload.is_begun = True
            log.warning("cannot import %s yet: %s", upload.name, error)
            service.tell_import_waits()
        except RequestError as error:
            self._fail(upload, error)
        except Exception:
            log.exception("cannot import %s", upload.name)
            self._fail(upload, RequestError("not_imported", name=upload.name))
        finally:
            with self._lock:
                self._running.discard(upload.id)
            service.emit_all()

    def _forget(self, upload: Upload) -> None:
        self._litter += [self._folder / f"{upload.id}.json", self._file(upload)]
        self._waiting.pop(upload.id, None)
        self._tidy()

    def _tidy(self) -> None:
        """Remove what is done, again if this was not possible the last time."""
        for path in list(self._litter):
            try:
                path.unlink(missing_ok=True)
                self._litter.remove(path)
            except OSError as error:
                log.warning("cannot remove an upload that is done: %s", error)
                return  # the record goes first

    def _fail(self, upload: Upload, error: RequestError) -> None:
        """It was confirmed, so it is put aside, and somebody may still want to look at it."""
        try:
            make_folder(self._broken)
            self._file(upload).rename(self._broken / f"{upload.id}{upload.suffix}")
        except OSError as problem:  # then it stays here
            log.warning("cannot put %s aside: %s", upload.name, problem)
            upload.is_begun = True
            return
        self._note(self._failed, upload, error.key)
        self._forget(upload)
        self._service.tell(error)

    # --- From a file to photos -----------------------------------------------------------

    def _read(self, path: Path, name: str) -> tuple[np.ndarray, raw.Shot]:
        try:
            image = _checked(images.read(path), name)
        except (ValueError, RuntimeError) as error:
            raise RequestError("no_picture", name=name) from error
        return image, raw.look(path, image.shape[1], image.shape[0])

    def _room(self, path: Path, name: str) -> contextlib.AbstractContextManager:
        need, most = round(FACTOR * math.prod(images.read_shape(path)) + MORE), all_memory()
        if need >= most:
            gigabytes = {"need": math.ceil(need / 1e9), "most": math.floor(most / 1e9)}
            raise RequestError("too_large", name=name, **gigabytes)
        return self._service.room(need, PATIENCE)

    def _time(self) -> str:
        """Scans are told apart by their time, and this is also the order of the photos."""
        self._last = max(datetime.now().replace(microsecond=0), self._last + timedelta(seconds=1))
        return self._last.isoformat(sep=" ")

    def _import(self, upload: Upload) -> None:
        path, service = self._file(upload), self._service
        with self._room(path, upload.name):
            image, shot = self._read(path, upload.name)
            is_raw = upload.suffix in raw.SUFFIXES
            setup = self.cameras.find(shot, (image.shape[1], image.shape[0]), is_raw)
            views = camera.views(image, shot, setup)
            chosen = list(enumerate(views))
            if upload.kind != "photo" and len(views) > 1:
                best = self._choose(upload, image, views)
                chosen = [(number, view) for number, view in chosen if view is best]
            taken, run = self._time(), []
            for number, view in chosen:
                entry = {
                    "scanned": taken,
                    "capture": f"{upload.id}-{number}",
                    "original": upload.digest,
                    "part": number,
                    "parts": len(views),
                    "color": "gray" if image.shape[2] == 1 else "color",
                    "depth": image.itemsize * 8,
                    **camera.details(view),
                }
                if shot.camera:
                    entry["scanner"] = shot.camera
                if setup and view.has_size:
                    entry["camera_setup"] = setup.measured
                if upload.is_begun and service.has_capture(upload.place, entry["capture"]):
                    run.append(entry["capture"])
                    continue
                shown = camera.straightened(image, entry["view"], entry["pixels"])
                service.take_import(upload, shown, entry, path, run)
            self._note(self._made, upload, (len(chosen), len(views) - len(chosen)))

    def _choose(self, upload: Upload, image: np.ndarray, views: list[camera.View]) -> camera.View:
        """The one that belongs to the open photo, or else the largest, like on the glass."""
        largest = max(views, key=lambda view: view.area)
        known = None
        with contextlib.suppress(RequestError):  # nobody knows what the photo looks like
            known = self._service.reference(upload.photo) if upload.kind == "scan" else None
        if not known:
            return largest
        best = 0.0, largest
        for view in views:
            entry = camera.details(view)
            shown = camera.straightened(image, entry["view"], entry["pixels"])
            scan = processing.shrunk(camera.scan_of(shown, entry, light=True))
            with contextlib.suppress(processing.NoMatchError):
                alike = processing.similarity(known, scan, processing.align(known, scan))
                best = max(best, (alike, view), key=lambda one: one[0])
        return best[1]

    # --- The white sheet -----------------------------------------------------------------

    def measure(self, arriving: Arriving) -> dict:
        """Look at a picture of a white sheet. Nothing is saved before somebody has seen it."""
        path, name = arriving.path, arriving.name
        with self._room(path, name):
            image, shot = self._read(path, name)
            if not shot.camera or not shot.focal:
                raise RequestError("no_camera", name=name)
            measured = datetime.now().isoformat(sep=" ", timespec="seconds")
            is_raw = arriving.suffix in raw.SUFFIXES
            try:
                setup, corners = camera.set_up(image, shot, is_raw, measured)
            except camera.NoSheetError as error:
                raise RequestError("no_sheet") from error
            self._sheet = setup, images.preview(image, None, SHEET_SIZE)
        shares = corners / (image.shape[1], image.shape[0])
        return {
            **self.cameras.described(setup),
            "corners": [[round(float(value), 4) for value in corner] for corner in shares],
            "shape": round(image.shape[1] / image.shape[0], 4),
        }

    @property
    def sheet(self) -> bytes | None:
        return self._sheet and self._sheet[1]

    def finish_setup(self) -> None:
        if not self._sheet:
            raise RequestError("no_sheet")
        self.cameras.add(self._sheet[0])
        self._sheet = None
