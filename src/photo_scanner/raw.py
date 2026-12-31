"""What the files of a camera hold: developed raw files, and what they tell about the camera.

Nothing is made to look nicer. A raw file is developed with the white balance and the colours of the
camera to linear values, without sharpening, noise reduction or another brightness.
"""

import io
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
import rawpy

SUFFIXES = {".cr2"}
MM_PER_INCH, MM_PER_CM = 25.4, 10.0
FULL_FRAME = 36.0  # mm, width of the sensor to which "FocalLengthIn35mmFilm" refers
# Numbers of the entries in EXIF
MODEL, ORIENTATION, EXIF, FOCAL_LENGTH = 0x0110, 0x0112, 0x8769, 0x920A
PIXELS_ACROSS, PIXELS_DOWN, PLANE_DENSITY, PLANE_UNIT = 0xA002, 0xA003, 0xA20E, 0xA210
FOCAL_IN_35MM = 0xA405
WANTED = {MODEL, ORIENTATION, EXIF, FOCAL_LENGTH, PIXELS_ACROSS, PIXELS_DOWN}
WANTED |= {PLANE_DENSITY, PLANE_UNIT, FOCAL_IN_35MM}
USUAL_LENS = 1.2  # focal length compared to the longer side, if a file does not tell it

_DEVELOP = rawpy.Params(
    demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
    use_camera_wb=True,
    output_color=rawpy.ColorSpace.sRGB,
    output_bps=16,
    gamma=(1, 1),
    no_auto_bright=True,
    adjust_maximum_thr=0,  # otherwise the brightest pixels would change all others
    highlight_mode=rawpy.HighlightMode.Clip,
    fbdd_noise_reduction=rawpy.FBDDNoiseReductionMode.Off,
    median_filter_passes=0,
    user_flip=0,  # as it lies on the sensor
)


@dataclass(frozen=True)
class Shot:
    """What a file tells about the camera. The day and the place are left out on purpose."""

    camera: str = ""
    focal: float = 0.0  # mm, 0 if it is not known
    focal_pixels: float = 0.0  # the same in pixels of the picture
    orientation: int = 1  # see EXIF, how the camera was held


def develop(path: Path) -> np.ndarray:
    """Linear 16-bit samples in the colours of sRGB. Raises ValueError or OSError."""
    try:
        with rawpy.imread(str(path)) as raw:
            image = raw.postprocess(_DEVELOP)
            rows, columns = _visible(raw.sizes)
            return np.ascontiguousarray(image[rows, columns])
    except rawpy.LibRawError as error:
        raise ValueError(f"cannot develop {path.name}: {error}") from error


def size(path: Path) -> tuple[int, int]:
    """Height and width, without developing it."""
    try:
        with rawpy.imread(str(path)) as raw:
            rows, columns = _visible(raw.sizes)
            return rows.stop - rows.start, columns.stop - columns.start
    except rawpy.LibRawError as error:
        raise ValueError(f"cannot read {path.name}: {error}") from error


def _visible(sizes: tuple) -> tuple[slice, slice]:
    """The part that the camera itself shows, the edges of the sensor are left out."""
    top, left = sizes.crop_top_margin - sizes.top_margin, sizes.crop_left_margin - sizes.left_margin
    height, width = sizes.crop_height, sizes.crop_width
    is_inside = top >= 0 and left >= 0 and height > 0 and width > 0
    if not is_inside or top + height > sizes.iheight or left + width > sizes.iwidth:
        top, left, height, width = 0, 0, sizes.iheight, sizes.iwidth
    return slice(top, top + height), slice(left, left + width)


def _exif_of_jpeg(file: BinaryIO) -> bytes | None:
    if file.read(2) != b"\xff\xd8":
        return None
    while len(start := file.read(4)) == 4 and start[0] == 0xFF and start[1] != 0xDA:
        content = file.read(struct.unpack(">H", start[2:])[0] - 2)
        if start[1] == 0xE1 and content.startswith(b"Exif\0\0"):
            return content[6:]
    return None


def _exif_of_png(file: BinaryIO) -> bytes | None:
    file.seek(8)
    while len(start := file.read(8)) == 8:
        length, kind = struct.unpack(">I", start[:4])[0], start[4:]
        if kind == b"eXIf":
            return file.read(length)
        file.seek(length + 4, io.SEEK_CUR)
    return None


class _Tags:
    """The few entries of an EXIF block that are needed. A TIFF or raw file begins like one."""

    def __init__(self, file: BinaryIO) -> None:
        self._file = file
        start = self._read(0, 4)
        self._order = {b"II*\0": "<", b"MM\0*": ">"}.get(start)
        if not self._order:
            raise ValueError("no EXIF")

    def _read(self, place: int, size: int) -> bytes:
        self._file.seek(place)
        data = self._file.read(size)
        if len(data) < size:
            raise ValueError("cut off")
        return data

    def _unpack(self, kind: str, data: bytes) -> tuple:
        return struct.unpack(self._order + kind, data)

    def table(self, place: int | None = None) -> dict[int, object]:
        """The entries of a table, or of the first one."""
        if place is None:
            (place,) = self._unpack("I", self._read(4, 4))
        (count,) = self._unpack("H", self._read(place, 2))
        rows, found = self._read(place + 2, 12 * count), {}
        for row in (rows[start : start + 12] for start in range(0, len(rows), 12)):
            tag, kind, number = self._unpack("HHI", row[:8])
            if tag in WANTED and number < 1000:
                found[tag] = self._value(kind, number, row[8:])
        return found

    def _value(self, kind: int, number: int, value: bytes) -> object:
        sizes = {2: 1, 3: 2, 4: 4, 5: 8}
        if kind not in sizes:
            return None
        size = sizes[kind] * number
        if size > 4:
            value = self._read(*self._unpack("I", value), size)
        if kind == 2:
            return value[:size].decode("utf-8", "replace").partition("\0")[0]
        if kind == 5:
            numerator, denominator = self._unpack("II", value[:8])
            return numerator / denominator if denominator else 0.0
        return self._unpack({3: "H", 4: "I"}[kind], value[: sizes[kind]])[0]


def look(path: Path, width: int, height: int) -> Shot:
    """What a file tells about the camera, nothing if it cannot be understood."""
    suffix = path.suffix.lower()
    try:
        with path.open("rb") as file:
            source = file
            if suffix in (".jpg", ".jpeg", ".png"):
                exif = _exif_of_png(file) if suffix == ".png" else _exif_of_jpeg(file)
                source = io.BytesIO(exif or b"")
            tags = _Tags(source)
            main = tags.table()
            exif = tags.table(main[EXIF]) if isinstance(main.get(EXIF), int) else {}
        return _shot(main, exif, width, height)
    except (OSError, ValueError, struct.error):
        return Shot()


def _shot(main: dict, exif: dict, width: int, height: int) -> Shot:
    longer = max(width, height)

    def number(tag: int) -> float:
        value = exif.get(tag)
        return float(value) if isinstance(value, int | float) else 0.0

    focal, density = number(FOCAL_LENGTH), number(PLANE_DENSITY)
    unit = {2: MM_PER_INCH, 3: MM_PER_CM}.get(exif.get(PLANE_UNIT))
    pixels = 0.0
    if focal and density and unit:
        full = max(number(PIXELS_ACROSS), number(PIXELS_DOWN)) or longer
        pixels = focal / unit * density * longer / full
    elif equivalent := number(FOCAL_IN_35MM):
        pixels = equivalent / FULL_FRAME * longer
    if not 0.3 * longer < pixels < 100 * longer:
        pixels = USUAL_LENS * longer
    orientation = main.get(ORIENTATION)
    return Shot(
        " ".join(str(main.get(MODEL) or "").split()),
        round(focal, 1),
        pixels,
        orientation if orientation in range(1, 9) else 1,
    )
