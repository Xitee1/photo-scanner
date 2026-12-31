"""Draws what a camera sees that looks down on paper photos on a table."""

import io

import cv2
import numpy as np
import tifffile

from photo_scanner import images
from tests.conftest import DPI

A4 = (297, 210)  # mm
MODEL, FOCAL, SENSOR = "Drawn 70D", 50, 22.5  # mm, the sensor is as wide as this
SIZE = (1800, 1200)
CREAM = (0.93, 0.90, 0.83)
PX = 5  # pixels for a mm of the table


def _noise(shape: tuple[int, int], *size: float, seed: int) -> np.ndarray:
    """Between -1 and 1, ``size`` tells how large its spots are in pixels, across and down."""
    height, width = shape
    grains = max(2, round(height / size[1])), max(2, round(width / size[0]))
    spots = np.random.default_rng(seed).uniform(-1, 1, grains).astype(np.float32)
    return cv2.resize(spots, (width, height), interpolation=cv2.INTER_CUBIC)


def table(kind: str, width: float, height: float, seed: int = 3) -> np.ndarray:
    """What lies under the photos, values from 0 to 1."""
    shape = round(height * PX), round(width * PX)
    if kind == "wood":
        grain = 0.05 * _noise(shape, 900, 5, seed=seed) + 0.03 * _noise(
            shape, 300, 2, seed=seed + 1
        )
        plank = np.repeat(_noise((shape[0], 1), 1, 90 * PX, seed=seed + 2), shape[1], axis=1)
        light = 0.45 + grain + 0.05 * plank
        light[:: round(90 * PX)] *= 0.6  # the gaps between the planks
        colour = light[..., None] * np.float32([1.25, 0.88, 0.55])
    elif kind == "cardboard":
        light = (
            0.62 + 0.02 * _noise(shape, 3, 3, seed=seed) + 0.015 * _noise(shape, 200, 40, seed=5)
        )
        colour = light[..., None] * np.float32([1.08, 0.92, 0.72])
    elif kind == "cloth":
        y, x = np.mgrid[: shape[0], : shape[1]]
        weave = 0.05 * np.sin(x * 2 * np.pi / 7) * np.sin(y * 2 * np.pi / 7)
        light = 0.38 + weave + 0.05 * _noise(shape, 260, 180, seed=seed)
        colour = light[..., None] * np.float32([0.6, 0.85, 1.2])
    else:  # the page of an album
        base = {"black": 0.12, "cream": 0.84, "white": 0.93}[kind]
        light = base + 0.008 * _noise(shape, 4, 4, seed=seed)
        colour = light[..., None] * np.float32([1.0, 0.98, 0.93])
    return np.clip(colour, 0, 1).astype(np.float32)


def sheet(width: float = A4[0], height: float = A4[1]) -> np.ndarray:
    """White paper, in the resolution of the drawn photos."""
    px = DPI / images.MM_PER_INCH
    return np.full((round(height * px), round(width * px), 3), 0.96, np.float32)


def lay(ground: np.ndarray, *things: tuple) -> np.ndarray:
    """Put pictures on the table, each with its middle in mm and its clockwise angle."""
    ground = ground.copy()
    size = ground.shape[1::-1]
    for picture, x, y, angle in things:
        scale = PX * images.MM_PER_INCH / DPI
        small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = small.shape[:2]
        turn = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), -angle, 1)
        turn[:, 2] += x * PX - (w - 1) / 2, y * PX - (h - 1) / 2
        cover = cv2.warpAffine(np.ones((h, w), np.float32), turn, size)
        below = cv2.GaussianBlur(np.roll(cover, (2, 2), (0, 1)), (0, 0), 0.5 * PX)
        ground *= 1 - 0.35 * below[..., None]
        ground = (
            ground * (1 - cover[..., None]) + cv2.warpAffine(small, turn, size) * cover[..., None]
        )
    return ground


class Camera:
    """Hangs over the middle of a table that is as large as ``ground``.

    ``tilt`` are degrees to the right and down, ``turn`` those around its own axis.
    """

    def __init__(
        self,
        across: float = 330,
        tilt: tuple[float, float] = (0, 0),
        turn: float = 0,
        size: tuple[int, int] = SIZE,
    ) -> None:
        self.size = size
        self.focal = FOCAL / SENSOR * size[0]
        self.distance = across * self.focal / size[0]
        a, b, c = np.radians([tilt[0], tilt[1], turn])
        x = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        y = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
        self._turn = z @ x @ y

    def _matrix(self, ground: tuple[float, float]) -> np.ndarray:
        """From mm on the table to pixels of the picture."""
        width, height = ground
        turn = self._turn
        place = np.array([0, 0, self.distance]) - turn @ [width / 2, height / 2, 0]
        inner = np.array(
            [[self.focal, 0, self.size[0] / 2], [0, self.focal, self.size[1] / 2], [0, 0, 1]]
        )
        return inner @ np.column_stack([turn[:, 0], turn[:, 1], place])

    def sees(self, points: np.ndarray, ground: tuple[float, float]) -> np.ndarray:
        """Where places on the table, in mm, are in the picture."""
        points = np.asarray(points, float)
        seen = np.column_stack([points, np.ones(len(points))]) @ self._matrix(ground).T
        return seen[:, :2] / seen[:, 2:] - 0.5

    def take(
        self,
        ground: np.ndarray,
        lamp: tuple[float, float, float] = (1, 1, 1),
        falloff: float = 0.35,
        exposure: float = 0.75,
        seed: int = 0,
    ) -> np.ndarray:
        """16-bit sRGB samples, like from a developed raw file.

        The lamp stands at the left and has a colour, on the right it is darker by ``falloff``.
        """
        height, width = ground.shape[:2]
        matrix = self._matrix((width / PX, height / PX)) @ np.diag([1 / PX, 1 / PX, 1])
        flags = cv2.INTER_AREA if self.focal / self.distance < PX else cv2.INTER_LINEAR
        linear = images.decode((np.clip(ground, 0, 1) * 65535).astype(np.uint16))
        seen = cv2.warpPerspective(
            linear, matrix, self.size, flags=flags, borderMode=cv2.BORDER_REFLECT
        )
        y, x = np.mgrid[: self.size[1], : self.size[0]].astype(np.float32)
        x, y = x / self.size[0], y / self.size[1]
        light = 1 - falloff * (0.8 * x + 0.2 * y) - 0.25 * ((x - 0.5) ** 2 + (y - 0.5) ** 2)
        seen = seen * light[..., None] * np.float32(lamp) * exposure
        seen = cv2.GaussianBlur(seen, (0, 0), 0.7)
        noise = np.random.default_rng(seed).normal(0, 1, seen.shape).astype(np.float32)
        return images.encode(seen + noise * (0.0015 + 0.004 * np.sqrt(np.maximum(seen, 0))))


def corners_of(width: float, height: float, x: float, y: float, angle: float) -> np.ndarray:
    """Of something on the table, from the top left one clockwise."""
    a = np.radians(angle)
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    half = np.array([[-width, -height], [width, -height], [width, height], [-width, height]]) / 2
    return half @ turn.T + (x, y)


def scene(kind: str, *photos: tuple, camera: Camera, **light: object) -> np.ndarray:
    """A picture of photos on a table, each with its picture, its middle in mm and its angle."""
    return camera.take(lay(table(kind, 420, 300), *photos), **light)


def raw_file(linear: np.ndarray, neutral: tuple[float, float, float] = (0.5, 1, 0.7)) -> bytes:
    """A raw file with one colour for every pixel, like from the sensor of a camera.

    ``linear`` has the colours of sRGB from 0 to 1, ``neutral`` tells how the sensor sees white.
    """
    to_xyz = np.array(
        [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
    )
    sensor = np.rint(linear * neutral * 12000 + 1000).astype(np.uint16)
    mosaic = sensor[..., 1].copy()  # red and green in the first row, green and blue in the next
    mosaic[::2, ::2], mosaic[1::2, 1::2] = sensor[::2, ::2, 0], sensor[1::2, 1::2, 2]
    to_sensor = np.diag(neutral) @ np.linalg.inv(to_xyz)

    def ratios(values: np.ndarray) -> tuple:
        return tuple(part for value in np.ravel(values) for part in (round(value * 10000), 10000))

    tags = [
        (50706, 1, 4, (1, 4, 0, 0), True),  # the version of DNG
        (50708, 2, 0, MODEL, True),
        (33421, 3, 2, (2, 2), True),
        (33422, 1, 4, (0, 1, 1, 2), True),
        (50714, 3, 1, 1000, True),  # black
        (50717, 3, 1, 13000, True),  # white
        (50721, 10, 9, ratios(to_sensor), True),
        (50728, 5, 3, ratios(np.array(neutral)), True),
        (50778, 3, 1, 21, True),  # daylight
    ]
    file = io.BytesIO()
    tifffile.imwrite(file, mosaic, photometric="cfa", metadata=None, extratags=tags)
    return file.getvalue()
