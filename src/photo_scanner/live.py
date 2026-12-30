"""A picture of the glass that grows while the scanner reads."""

import cv2
import numpy as np

from photo_scanner import images
from photo_scanner.images import MM_PER_INCH
from photo_scanner.scanner import Area

PX = 50 / MM_PER_INCH  # pixels per mm
WAITING = 0.28  # strength of photos that are not scanned yet


class LiveView:
    def __init__(self) -> None:
        self.clear(Area(0, 0, 1, 1))

    def clear(self, glass: Area) -> None:
        self.version: int | None = None  # None as long as there is nothing to show
        self.position: float | None = None  # of the carriage in mm, None while it moves back
        self._glass = glass
        self._image = np.full((round(glass.height * PX), round(glass.width * PX), 3), 255, np.uint8)
        self._shown = 0
        self._area: Area | None = None
        self._done = 0

    def wait_for(self, photos: list[Area]) -> None:
        """Fade the photos until the real scan reaches them."""
        for photo in photos:
            part = self._part(photo)
            self._image[part] = 255 - (255 - self._image[part]) * WAITING
        self._area = None
        self.version += 1

    def add(self, area: Area, samples: np.ndarray, total: int, linear: bool) -> None:
        """Draw the lines of ``area`` that have arrived, ``total`` are expected."""
        rows, columns = self._part(area)
        height, width = rows.stop - rows.start, columns.stop - columns.start
        done = round(len(samples) / total * height)
        self.position = area.top + len(samples) / total * area.height
        first = self._done if area == self._area else 0
        if done <= first:
            return
        lines = slice(round(first / height * total), round(done / height * total))
        small = images.resize(np.array(samples[lines]), width, done - first)
        small = images.to_bits(images.samples_to_srgb(small, linear), 8)
        self._image[rows.start + first : rows.start + done, columns] = small
        self._area, self._done = area, done
        if area == self._glass:
            self._shown = max(self._shown, done)
        self.version = (self.version or 0) + 1

    def jpeg(self) -> bytes:
        """The part of the glass that has been read, from the top."""
        image = self._image[: max(1, self._shown), :, ::-1]
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

    def _part(self, area: Area) -> tuple[slice, slice]:
        return (
            slice(round(area.top * PX), round(area.bottom * PX)),
            slice(round(area.left * PX), round(area.right * PX)),
        )
