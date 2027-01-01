"""Freshens up faded, too dark or colour-cast photos.

Everything is measured on a small version of the finished master. The preview in the editor and the
master use the same numbers this way.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import NotRequired, TypedDict

import cv2
import numpy as np

from photo_scanner import images

SIZE = 1600  # pixels on the longer side of the small version
ROWS = 768  # that are calculated at once
CAST, CONTRAST = 70, 100  # suggested
GREY = np.float32([0.299, 0.587, 0.114])
BLACK, WHITE = 0.03, 0.95  # what the darkest and brightest parts become with full contrast
MIDDLE = 0.42  # brightness to aim at


class Look(TypedDict):
    brightness: int  # -100 to 100, changes the middle tones
    contrast: int  # 0 to 100
    cast: int  # 0 to 100, how much of the colour cast is removed
    # Lab colour in the print of something that was white or grey in reality
    spot: NotRequired[list[float]]
    # Every photo gets the brightness that suits it, as strong as this from 0 to 100
    automatic: NotRequired[int]


def visible(look: Look | None, is_gray: bool = False) -> tuple | None:
    """The settings that make a difference, None if there are none."""
    if not look:
        return None
    cast = 0 if is_gray else look["cast"]
    brightness = look.get("automatic") or look["brightness"]
    values = brightness, look["contrast"], cast, look.get("spot") if cast else None
    return values if any(values) else None


@dataclass(frozen=True)
class _Tones:
    """x becomes (x * gain + offset) ** gamma."""

    gain: float
    offset: float
    gamma: float

    def apply(self, image: np.ndarray) -> np.ndarray:
        if self.gain == 1 and self.offset == 0 and self.gamma == 1:
            return image
        return np.clip(image * self.gain + self.offset, 0, 1) ** self.gamma


def _remove_cast(image: np.ndarray, points: list[np.ndarray], strength: float) -> np.ndarray:
    if not strength:
        return image
    dark, light = points
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    weight = np.clip((lab[..., 0] - dark[0]) / max(light[0] - dark[0], 1), 0, 1)
    for channel in (1, 2):
        cast = (dark[channel] * (1 - weight) + light[channel] * weight) * strength
        value = lab[..., channel]
        # Towards grey, never beyond it. Otherwise shadows turn green or blue.
        lab[..., channel] = np.where(
            cast > 0,
            np.maximum(np.minimum(value, 0), value - cast),
            np.minimum(np.maximum(value, 0), value - cast),
        )
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)


class Plain:
    """The small version of a master that is not freshened, and what is measured on it."""

    def __init__(self, master: np.ndarray) -> None:
        scale = min(1, SIZE / max(master.shape[:2]))
        size = round(master.shape[1] * scale), round(master.shape[0] * scale)
        self._samples = images.resize(master, *size)

    @classmethod
    def of(cls, samples: np.ndarray) -> "Plain":
        """From the ``samples`` of an earlier one."""
        plain = cls.__new__(cls)
        plain._samples = samples
        return plain

    @property
    def samples(self) -> np.ndarray:
        return self._samples

    @property
    def _image(self) -> np.ndarray:
        return images.to_float(self._samples)  # floats would need much more memory

    @property
    def is_gray(self) -> bool:
        return self._samples.shape[2] == 1

    @cached_property
    def _cast(self) -> list[np.ndarray]:
        """Lab colour of the darkest and the brightest parts of the photo."""
        image = self._image
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lightness = lab[..., 0]
        p1, p5, p95, p995 = np.percentile(lightness, [1, 5, 95, 99.5])
        points = []
        for low, high in ((p1, p5), (p95, p995)):
            part = lab[(lightness >= low) & (lightness <= high)]
            chroma = np.hypot(part[:, 1], part[:, 2])
            # The palest quarter: colourful things would be taken for a cast.
            points.append(np.median(part[chroma <= np.percentile(chroma, 25)], axis=0))
        return points

    def _points(self, look: Look) -> list[np.ndarray]:
        """The dark and the light point, moved as little as possible to fit the picked colour."""
        dark, light = self._cast
        if not (spot := look.get("spot")):
            return [dark, light]
        share = float(np.clip((spot[0] - dark[0]) / max(light[0] - dark[0], 1), 0, 1))
        missing = np.float32(spot[1:]) - ((1 - share) * dark[1:] + share * light[1:])
        missing /= (1 - share) ** 2 + share**2
        dark, light = dark.copy(), light.copy()
        dark[1:] += missing * (1 - share)
        light[1:] += missing * share
        return [dark, light]

    def spot(self, x: float, y: float, size: float) -> list[float]:
        """Lab colour of a square around a place, given as shares of width and height.

        ``size`` is the side of the square as a share of the width.
        """
        height, width = self._samples.shape[:2]
        reach = max(1, round(size * width / 2))  # at least 3 x 3 pixels
        row, column = min(height - 1, int(y * height)), min(width - 1, int(x * width))
        rows = slice(max(0, row - reach), row + reach + 1)
        columns = slice(max(0, column - reach), column + reach + 1)
        part = images.to_float(self._samples[rows, columns])
        lab = cv2.cvtColor(part, cv2.COLOR_RGB2LAB)
        return [round(float(value), 2) for value in np.median(lab, axis=(0, 1))]

    def _without_cast(self, image: np.ndarray, look: Look) -> np.ndarray:
        if self.is_gray:
            return image
        return _remove_cast(image, self._points(look), look["cast"] / 100)

    def _stretch(self, small: np.ndarray, contrast: int) -> tuple[float, float, float]:
        """Gain and offset for a contrast, and how much contrast the photo has, from 0 to 1.

        A picture with hardly any contrast is stretched less, down to not at all. Otherwise only
        its noise would become visible.
        """
        grey = small[..., 0] if self.is_gray else small @ GREY
        low, high = (float(value) for value in np.percentile(grey, [0.3, 99.8]))
        trust = float(np.clip((high - low - 0.05) / 0.2, 0, 1))
        share = contrast / 100 * trust
        if not share:
            return 1.0, 0.0, trust
        gain = (WHITE - BLACK) / (high - low)
        return 1 + share * (gain - 1), share * (BLACK - low * gain), trust

    def suggested(self) -> Look:
        look = Look(brightness=0, contrast=CONTRAST, cast=CAST)
        small = self._without_cast(self._image, look)
        gain, offset, trust = self._stretch(small, CONTRAST)
        grey = small[..., 0] if self.is_gray else small @ GREY
        middle = np.clip(np.median(grey) * gain + offset, 0.05, 0.9)
        gamma = np.clip(np.log(MIDDLE) / np.log(middle), 0.7, 1.2)
        look["brightness"] = round(float(-100 * np.log2(gamma)) * trust)
        return look

    def fitted(self, look: Look) -> Look:
        """With the brightness of its own if it is automatic."""
        strength = look.get("automatic")
        if strength is None:
            return look
        others = {key: value for key, value in look.items() if key != "automatic"}
        return Look(
            **others | {"brightness": round(self.suggested()["brightness"] * strength / 100)}
        )

    def _measure(self, look: Look) -> tuple[np.ndarray, _Tones]:
        """The small version without its cast, and what still has to be done with the tones."""
        small = self._without_cast(self._image, look)
        gain, offset, _ = self._stretch(small, look["contrast"])
        return small, _Tones(gain, offset, 2 ** (-look["brightness"] / 100))

    def apply(self, image: np.ndarray, look: Look) -> np.ndarray:
        """Freshen up the master, 8 or 16 bit."""
        if not visible(look, self.is_gray):
            return image
        _, tones = self._measure(look)
        largest = np.iinfo(image.dtype).max
        result = np.empty_like(image)
        for y in range(0, len(image), ROWS):
            part = np.ascontiguousarray(images.to_float(image[y : y + ROWS]))
            part = tones.apply(self._without_cast(part, look))
            result[y : y + ROWS] = np.clip(part, 0, 1) * largest + 0.5
        return result

    def picture(self, look: Look) -> bytes:
        """The small version as a JPG for the editor."""
        small, tones = self._measure(look)
        small = tones.apply(small)
        return images.preview((small * 255 + 0.5).astype(np.uint8), None, SIZE)
