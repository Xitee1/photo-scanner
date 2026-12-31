"""A picture of the glass that grows while the scanner reads."""

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from photo_scanner import images
from photo_scanner.images import MM_PER_INCH
from photo_scanner.scanner import Area

PX = 100 / MM_PER_INCH  # pixels per mm
WAITING = 0.28  # strength of photos that are not scanned yet


@dataclass(frozen=True)
class Picture:
    """The part of the glass that has been read, from the top."""

    jpeg: bytes
    version: int
    rows: int  # that the whole glass would have
    edge: int | None  # row that the scanner reads next, None if it reads nothing


class LiveView:
    def __init__(self) -> None:
        self._lock = threading.Lock()  # what is drawn and the edge belong together
        self._count = int(time.time() * 1000)  # no version comes twice, also after a restart
        self.clear(Area(0, 0, 1, 1))

    def clear(self, glass: Area) -> None:
        with self._lock:
            self.version: int | None = None  # None as long as there is nothing to show
            self.edge: int | None = (
                None  # row that the scanner reads next, None if it reads nothing
            )
            self._glass = glass
            size = round(glass.height * PX), round(glass.width * PX), 3
            self._image = np.full(size, 255, np.uint8)
            self._shown = 0
            self._area: Area | None = None
            self._done = 0

    def _changed(self) -> None:
        self._count += 1
        self.version = self._count

    def rest(self) -> None:
        """The scanner reads nothing until the next lines arrive."""
        with self._lock:
            self.edge = None
            self._changed()

    def wait_for(self, photos: list[Area]) -> None:
        """Fade the photos until the real scan reaches them."""
        with self._lock:
            for photo in photos:
                part = self._part(photo)
                self._image[part] = 255 - (255 - self._image[part]) * WAITING
            self._area = None
            self._changed()

    def add(self, area: Area, samples: np.ndarray, total: int, linear: bool) -> None:
        """Draw the lines of ``area`` that have arrived, ``total`` are expected."""
        rows, columns = self._part(area)
        height, width = rows.stop - rows.start, columns.stop - columns.start
        done = round(len(samples) / total * height)
        first = self._done if area == self._area else 0
        if done <= first:
            return
        # A driver can deliver the whole scan in one update. Shrink it in strips.
        step = max(1, images.SCAN_BLOCK * height // (total * samples.strides[0]))
        small = np.empty((done - first, width, samples.shape[2]), np.uint8)
        for row in range(first, done, step):
            end = min(row + step, done)
            lines = slice(round(row / height * total), round(end / height * total))
            strip = images.resize(samples[lines], width, end - row)
            strip = images.to_bits(images.samples_to_srgb(strip, linear), 8)
            small[row - first : end - first] = strip
            images.release_samples(samples)
        with self._lock:
            self._image[rows.start + first : rows.start + done, columns] = small
            self._area, self._done = area, done
            if area == self._glass:
                self._shown = max(self._shown, done)
            self.edge = rows.start + done
            self._changed()

    def picture(self) -> Picture | None:
        with self._lock:
            if self.version is None:
                return None
            image = self._image[: max(1, self._shown), :, ::-1].copy()
            version, rows, edge = self.version, len(self._image), self.edge
        jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        return Picture(jpeg, version, rows, edge)

    def _part(self, area: Area) -> tuple[slice, slice]:
        return (
            slice(round(area.top * PX), round(area.bottom * PX)),
            slice(round(area.left * PX), round(area.right * PX)),
        )
