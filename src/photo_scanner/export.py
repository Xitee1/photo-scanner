"""Pictures to send to others: small JPG files with the note, the date and the tags."""

import io
import struct
import zipfile
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path

import numpy as np

from photo_scanner import images, sidecar
from photo_scanner.sidecar import Sidecar

SIZE = 3000  # pixels on the longer side
QUALITY = 90
_XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\0"


def jpg(
    path: Path,
    data: Sidecar,
    matrix: list[float] | None = None,
    image: np.ndarray | None = None,
) -> bytes:
    """A JPG of an image file that is never larger than the image.

    ``matrix`` is needed for a scan whose colours are still those of the sensor, and ``image`` if
    the file does not show what is wanted.
    """
    image = images.read(path) if image is None else image
    if matrix and image.shape[2] == 3:
        linear = images.decode(image)
        image = images.encode(images.apply_matrix(linear, np.float32(matrix).reshape(3, 3)))
    picture = images.preview(image, images.read_dpi(path), SIZE, QUALITY)
    xmp = _XMP_HEADER + sidecar.packet(data)
    segment = b"\xff\xe1" + struct.pack(">H", len(xmp) + 2) + xmp
    end = 4 + struct.unpack(">H", picture[4:6])[0]  # of the first segment, that of JFIF
    return picture[:end] + segment + picture[end:]


class _Pipe(io.RawIOBase):
    """Takes what is written and hands it on."""

    def __init__(self) -> None:
        self._parts: list[bytes] = []

    def writable(self) -> bool:
        return True

    def write(self, data: bytes) -> int:
        self._parts.append(bytes(data))
        return len(data)

    def take(self) -> bytes:
        data = b"".join(self._parts)
        self._parts.clear()
        return data


def zip_file(files: Iterable[tuple[str, bytes]]) -> Iterator[bytes]:
    """A ZIP file in portions, so that many pictures need little memory."""
    pipe = _Pipe()
    with zipfile.ZipFile(pipe, "w", zipfile.ZIP_STORED) as archive:
        for name, content in files:
            archive.writestr(zipfile.ZipInfo(name, datetime.now().timetuple()[:6]), content)
            yield pipe.take()
    yield pipe.take()
