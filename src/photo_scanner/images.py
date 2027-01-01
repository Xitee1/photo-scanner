"""Reading and writing image files, tone curve and previews."""

import hashlib
import math
import mmap
import os
import struct
import threading
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
import tifffile

from photo_scanner import raw

MM_PER_INCH = 25.4
SCAN_BLOCK = 32 << 20  # bytes of the raw file to read at a time
_PARTS, _PART_SIZE = 8, 1 << 16  # that are read for a digest
_PATIENT_PART = 4 << 20  # bytes that are read until somebody is asked again
_patience = threading.local()
_PNG = b"\x89PNG\r\n\x1a\n"


def _srgb_to_linear(value: np.ndarray) -> np.ndarray:
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(value: np.ndarray) -> np.ndarray:
    return np.where(value <= 0.0031308, value * 12.92, 1.055 * value ** (1 / 2.4) - 0.055)


_CODES = np.arange(65536) / 65535
_DECODE = _srgb_to_linear(_CODES).astype(np.float32)
_ENCODE = np.round(_linear_to_srgb(_CODES) * 65535).astype(np.uint16)


def _wide(image: np.ndarray) -> np.ndarray:
    """8 or 16-bit samples to 16 bit."""
    return image if image.dtype == np.uint16 else image.astype(np.uint16) * 257


def decode(image: np.ndarray) -> np.ndarray:
    """sRGB samples (8 or 16 bit) to linear floats from 0 to 1."""
    return _DECODE[_wide(image)]


def encode(linear: np.ndarray) -> np.ndarray:
    """Linear floats from 0 to 1 to 16-bit sRGB samples."""
    return _ENCODE[(np.clip(linear, 0, 1) * 65535 + 0.5).astype(np.uint16)]


def apply_matrix(linear: np.ndarray, matrix: np.ndarray | None) -> np.ndarray:
    """Colours of a sensor to those of sRGB. Values below 0 and above 1 are kept."""
    return linear if matrix is None else linear @ matrix.T


def release_samples(samples: np.ndarray) -> None:
    """Drop pages already read from the raw scan. Another photo may need them again."""
    if isinstance(samples, np.memmap) and samples.mode == "r":
        samples._mmap.madvise(mmap.MADV_DONTNEED)


def samples_to_srgb(samples: np.ndarray, linear: bool) -> np.ndarray:
    """Samples from the scanner to sRGB. Without a linear scale they are sRGB already."""
    if not linear:
        return samples
    if not isinstance(samples, np.memmap):
        return _ENCODE[_wide(samples)]
    # Keep only this photo in memory, even when it spans all rows of a much wider scan.
    photo = np.empty(samples.shape, np.uint16)
    step = max(1, SCAN_BLOCK // samples.strides[0])
    for row in range(0, len(samples), step):
        lines = slice(row, row + step)
        photo[lines] = _ENCODE[_wide(samples[lines])]
        release_samples(samples)
    return photo


def samples_to_linear(samples: np.ndarray, linear: bool) -> np.ndarray:
    """Samples from the scanner to linear floats from 0 to 1."""
    return to_float(samples) if linear else decode(samples)


def to_float(image: np.ndarray) -> np.ndarray:
    """8 or 16-bit samples to floats from 0 to 1, tone curve unchanged."""
    return image.astype(np.float32) / np.iinfo(image.dtype).max


def to_bits(image: np.ndarray, bits: int) -> np.ndarray:
    if bits == 8 and image.dtype == np.uint16:
        return ((image.astype(np.uint32) + 128) // 257).astype(np.uint8)
    return image


def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    shrinking = width < image.shape[1] or height < image.shape[0]
    result = cv2.resize(
        image,
        (max(1, width), max(1, height)),
        interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC,
    )
    return result if result.ndim == 3 else result[..., None]


def turned(image: np.ndarray, quarters: int) -> np.ndarray:
    """Like np.rot90, but the picture that is given is used up to need less memory."""
    if quarters % 4 != 2:
        return np.ascontiguousarray(np.rot90(image, quarters)) if quarters % 4 else image
    height = len(image)
    for row in range(0, height // 2, 256):
        end = min(row + 256, height // 2)
        other = slice(height - end, height - row)
        upper = image[row:end, ::-1][::-1].copy()
        image[row:end] = image[other][::-1, ::-1]
        image[other] = upper
    if height % 2:
        image[height // 2] = image[height // 2, ::-1].copy()
    return image


def write(path: Path, image: np.ndarray, dpi: tuple[float, float] | None, file_format: str) -> None:
    """Write (height, width, channels) without loss."""
    if file_format == "png":
        path.write_bytes(_png(image, dpi))
        return
    options = {"compression": "zlib", "predictor": True} if file_format == "tiff-zlib" else {}
    tifffile.imwrite(
        path,
        image if image.shape[2] == 3 else image[..., 0],
        photometric="rgb" if image.shape[2] == 3 else "minisblack",
        resolution=dpi,
        resolutionunit="INCH" if dpi else None,
        rowsperstrip=64,
        metadata=None,
        maxworkers=4,
        **options,
    )


def _png(image: np.ndarray, dpi: tuple[float, float] | None) -> bytes:
    data = cv2.imencode(".png", image[..., ::-1] if image.shape[2] == 3 else image)[1].tobytes()
    bodies = [(b"sRGB", b"\0")]
    if dpi:
        per_metre = [round(value / MM_PER_INCH * 1000) for value in dpi]
        bodies.append((b"pHYs", struct.pack(">IIB", *per_metre, 1)))
    chunks = b"".join(
        struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        for kind, body in bodies
    )
    header_end = 8 + 25  # signature and IHDR chunk
    return data[:header_end] + chunks + data[header_end:]


@contextmanager
def patiently(go_on: Callable[[], None]) -> Iterator[None]:
    """This thread reads files in small parts and calls ``go_on`` before each. It may raise
    something to give up, because a large file can take a minute from a slow drive."""
    _patience.go_on = go_on
    try:
        yield
    finally:
        del _patience.go_on


def is_patient() -> bool:
    """Whether this thread does something that nobody waits for."""
    return hasattr(_patience, "go_on")


def _source(path: Path) -> Path | BytesIO:
    if not (go_on := getattr(_patience, "go_on", None)):
        return path
    data = BytesIO()
    with path.open("rb") as file:
        go_on()
        while part := file.read(_PATIENT_PART):
            data.write(part)
            go_on()
    data.seek(0)
    return data


def decoded(source: Path | BytesIO) -> np.ndarray:
    """The picture in a TIFF file."""
    image = tifffile.imread(source, maxworkers=4)
    return image[..., None] if image.ndim == 2 else image[..., :3]


def read(path: Path) -> np.ndarray:
    """Read an image as (height, width, 1 or 3)."""
    if path.suffix.lower() in (".tif", ".tiff"):
        return decoded(_source(path))
    if path.suffix.lower() in raw.SUFFIXES:
        return _ENCODE[raw.develop(path)]
    source = _source(path)
    is_path = isinstance(source, Path)
    data = np.fromfile(source, np.uint8) if is_path else np.frombuffer(source.getbuffer(), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"cannot read {path.name}")
    if image.ndim == 3:
        image = image[..., [2, 1, 0]]
    if image.ndim == 2:
        return image[..., None]
    return image[..., :3]


def read_shape(path: Path) -> tuple[int, ...]:
    """Height, width, channels and bytes per sample, only from the beginning of the file."""
    if path.suffix.lower() in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as file:
            page = file.pages[0]
            return (*page.shape, page.dtype.itemsize)
    if path.suffix.lower() in raw.SUFFIXES:
        return (*raw.size(path), 3, 2)
    with path.open("rb") as file:
        shape = _png_shape(file) if file.read(8) == _PNG else _jpeg_shape(file)
    if shape:
        return shape
    image = read(path)
    return (*image.shape, image.itemsize)


def _png_shape(file: BinaryIO) -> tuple[int, ...] | None:
    header = file.read(25)
    if len(header) < 25 or header[4:8] != b"IHDR":
        return None
    width, height, bits, kind = struct.unpack(">IIBB", header[8:18])
    return height, width, 1 if kind == 0 else 3, 2 if bits == 16 else 1


def _jpeg_shape(file: BinaryIO) -> tuple[int, ...] | None:
    """Pictures of cameras may have a preview before that, so go from segment to segment."""
    file.seek(0)
    if file.read(2) != b"\xff\xd8":
        return None
    while len(start := file.read(4)) == 4 and start[0] == 0xFF:
        kind, size = start[1], struct.unpack(">H", start[2:])[0]
        if 0xC0 <= kind <= 0xCF and kind not in (0xC4, 0xC8, 0xCC):
            header = file.read(6)
            if len(header) < 6:
                return None
            _, height, width, channels = struct.unpack(">BHHB", header)
            return height, width, 1 if channels == 1 else 3, 1
        file.seek(size - 2, os.SEEK_CUR)
    return None


def digest(path: Path) -> str:
    """Tells two pictures apart by some parts from the whole file, it may be large and far away."""
    size = path.stat().st_size
    found = hashlib.sha256(str(size).encode())
    with path.open("rb") as file:
        for number in range(_PARTS):
            file.seek(max(0, size - _PART_SIZE) * number // (_PARTS - 1))
            found.update(file.read(_PART_SIZE))
    return found.hexdigest()


def is_complete(path: Path) -> bool:
    """Whether a file of ours has everything that belongs to it, without reading the pixels."""
    size = path.stat().st_size
    try:
        if path.suffix.lower() == ".png":
            with path.open("rb") as file:
                start = file.read(8)
                file.seek(-8, os.SEEK_END)
                return start == _PNG and file.read(4) == b"IEND"
        with tifffile.TiffFile(path) as file:
            page = file.pages[0]
            parts = list(zip(page.dataoffsets, page.databytecounts, strict=True))
            return bool(parts) and all(start > 0 and start + n <= size for start, n in parts)
    except (OSError, ValueError, IndexError, struct.error, tifffile.TiffFileError):
        return False


def read_dpi(path: Path) -> tuple[float, float] | None:
    """Resolution of an image, None if the file does not say."""
    if path.suffix.lower() in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as file:
            tags = file.pages[0].tags
            has_unit = "ResolutionUnit" not in tags or tags["ResolutionUnit"].value != 1
            if has_unit and "XResolution" in tags and "YResolution" in tags:
                x, y = tags["XResolution"].value, tags["YResolution"].value
                return x[0] / x[1], y[0] / y[1]
    elif path.suffix.lower() == ".png":
        with path.open("rb") as file:
            start = file.read(4096)
        if (position := start.find(b"pHYs")) > 0:
            x, y, unit = struct.unpack(">IIB", start[position + 4 : position + 13])
            if unit == 1:
                return x * MM_PER_INCH / 1000, y * MM_PER_INCH / 1000
    return None


# Tags of a TIFF file about the way in which it is written. Size and resolution are compared apart.
_LAYOUT = {256, 257, 259, 273, 278, 279, 282, 283, 284, 317, 322, 323, 324, 325}


def _told(path: Path) -> tuple[tuple, tuple, dict | list]:
    """What a file says apart from its pixels: height and width, resolution, and everything else
    that is not about the way in which it is written."""
    size = read_shape(path)[:2]
    dpi = read_dpi(path) or (0.0, 0.0)
    if path.suffix.lower() in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as file:
            if len(file.pages) != 1:
                raise ValueError(f"{path.name} has several pictures")
            tags = {tag.code: tag.value for tag in file.pages[0].tags}
            return size, dpi, {code: v for code, v in tags.items() if code not in _LAYOUT}
    others = []
    with path.open("rb") as file:
        if file.read(8) != _PNG:
            raise ValueError(f"{path.name} is another kind of file")
        while len(start := file.read(8)) == 8:
            length, kind = struct.unpack(">I4s", start)
            if kind == b"IDAT":
                file.seek(length + 4, os.SEEK_CUR)
                continue
            body = file.read(length + 4)[:length]
            if kind != b"pHYs":
                others.append((kind, body[8:] if kind == b"IHDR" else body))
        return size, dpi, [*others, start]


def says_the_same(old: Path, new: Path, is_across: bool) -> bool:
    """Whether a new file tells everything that an old one does, apart from the pixels. With
    ``is_across`` the picture was turned by a quarter."""
    (size, dpi, others), (new_size, new_dpi, new_others) = _told(old), _told(new)
    step = -1 if is_across else 1
    is_same_dpi = all(map(lambda a, b: math.isclose(a, b, rel_tol=1e-6), dpi[::step], new_dpi))
    return is_same_dpi and size[::step] == new_size and others == new_others


def full_size(image: np.ndarray) -> bytes:
    """A JPEG with every pixel of the image and hardly any loss."""
    pixels = to_bits(image, 8)
    if pixels.shape[2] == 3:
        pixels = pixels[..., ::-1]
    options = [cv2.IMWRITE_JPEG_QUALITY, 95]
    options += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    return cv2.imencode(".jpg", pixels, options)[1].tobytes()


def shrink(image: np.ndarray, dpi: tuple[float, float] | None, size: int) -> np.ndarray:
    """An 8-bit version with square pixels that fits into ``size``."""
    dpi = dpi or (1.0, 1.0)
    width, height = image.shape[1] / dpi[0], image.shape[0] / dpi[1]
    scale = min(size / max(width, height), max(dpi))
    return to_bits(resize(image, round(width * scale), round(height * scale)), 8)


def jpeg(image: np.ndarray, quality: int = 88) -> bytes:
    if image.shape[2] == 3:
        image = image[..., ::-1]
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def from_jpeg(picture: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_UNCHANGED)
    return image[..., None] if image.ndim == 2 else image[..., ::-1]


def turned_jpeg(picture: bytes, degrees: int) -> bytes:
    """A preview after it was turned clockwise."""
    image = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR_RGB)
    return jpeg(np.ascontiguousarray(np.rot90(image, -degrees // 90)))


def preview(
    image: np.ndarray, dpi: tuple[float, float] | None, size: int, quality: int = 88
) -> bytes:
    """A JPEG with square pixels that fits into ``size``."""
    return jpeg(shrink(image, dpi, size), quality)
