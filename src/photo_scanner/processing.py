"""Turns one or more scans of a photo into a master image."""

import base64
import contextlib
import math
import threading
import zlib
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from photo_scanner import finding, images
from photo_scanner.finding import MIN_PHOTO_MM
from photo_scanner.images import MM_PER_INCH

ANALYSIS_DPI = 300
ALIGN_DPI = 600
SHIFT_DPI = 150  # it changes slowly, so more would only need more memory
COMPARE_DPI = 150
BLOCK_MM = 4  # parts of a photo that are compared
MIN_CONTRAST = 0.015  # below, a block is too plain to be compared
MIN_BLOCKS = 15
SAME_PHOTO = 0.9  # similarity from which two scans show the same photo
TILE = 768
FLOW_ROWS, FLOW_OVERLAP = 900, 300
FEATURES, FEATURE_PIXELS, FEATURE_OVERLAP = 6000, 800_000, 100  # for every strip
WIDE_TILE = 1536  # to combine scans, they overlap here
STREAK_STEP = 0.001  # in the sidecar
LINE_WIDTH_MM = 8  # structures narrower than this count as streaks
CLEAR = 3  # how much stronger than the noise a streak has to be
SHEET_EDGE_MM = 5  # of the white sheet, not used to look for streaks
UNEVEN_MM = 3  # that one border of a print may be wider than the others
WIDEST_MM = 36  # border of a print
STRONG_EDGE = 0.6  # support of a clearly visible picture edge in the projected strips
STEP_SUPPORT = 0.3  # enough rows show a lasting change from paper to picture
EDGE_SLOPES = np.tan(np.radians(np.arange(-3, 3.01, 0.1)))
WRITING_MM = 3  # thicker marks on a border are no writing
UNLIKE_PAPER = 0.035  # difference from the paper from which something is on it
PAPER_DRIFT = 0.012  # how much the brightness of plain paper may change in a mm
RIM_MM = 1.2  # the very edge of a paper may shine
SAME_TINT = 0.006  # difference between two borders of the same print
DARK_LINE = 0.03  # change at a thin line around a picture
FAINT_LINE = 0.004  # change at the edge of a white picture on white paper
NO_STEP = 0.004  # change from one pixel to the next that is no edge
UNSEEN_MM = 1.5  # that a photo may be larger where its edge is not seen
DARKER_THAN_SHADOW = 0.4  # at the edge of a photo
FAINT_BORDER_MM = 1.5  # wider than the shadow of a photo
SURE_BORDER_MM = 2.2  # also if something in the picture looks like its edge


class NoMatchError(ValueError):
    """A scan does not show the same photo as the first scan."""


def _odd(value: float) -> int:
    return max(1, round(value)) | 1


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma)


# --- Streaks ---------------------------------------------------------------------------


def _columns(rows: np.ndarray, dpi: float) -> np.ndarray:
    """Linear values of every column compared to its surroundings, 1 without streaks."""
    profile = np.median(rows, axis=0)
    size = _odd(LINE_WIDTH_MM * dpi / MM_PER_INCH)
    padded = np.pad(profile, ((size // 2, size // 2), (0, 0)), mode="edge")
    smooth = np.median(sliding_window_view(padded, size, axis=0), axis=2)
    return profile / np.maximum(smooth, 1e-3)


def _without_edges(sheet: np.ndarray, dpi: float) -> np.ndarray:
    edge = round(SHEET_EDGE_MM * dpi / MM_PER_INCH)
    return sheet[edge:-edge]


def find_streaks(sheet: np.ndarray, dpi: float) -> list[tuple[int, int]]:
    """Where the glass has streaks, from and to in mm from the left edge.

    Areas with no room for a photo between them, or between them and the edge, are joined.
    """
    px = dpi / MM_PER_INCH
    strength = np.abs(_columns(_without_edges(sheet, dpi), dpi) - 1).max(axis=1)
    strength[: round(2 * px)] = strength[-round(2 * px) :] = 0  # edge of the glass
    limit = max(5.5 * float(np.median(strength)), 0.01)
    width = math.ceil(sheet.shape[1] / px)
    areas: list[tuple[int, int]] = []
    for column in np.flatnonzero(strength > limit):
        start, end = math.floor(column / px - 1), math.ceil(column / px + 1)
        if areas and start - areas[-1][1] < MIN_PHOTO_MM:
            start = areas.pop()[0]
        areas.append((start if start >= MIN_PHOTO_MM else 0, end))
    if areas and width - areas[-1][1] < MIN_PHOTO_MM:
        areas[-1] = areas[-1][0], width
    return areas


def picture_of_streaks(sheet: np.ndarray, dpi: float) -> np.ndarray:
    """The sheet over its whole width with a very high contrast, 8 bit."""
    bands = np.array_split(_without_edges(sheet, dpi).mean(axis=2, keepdims=True), 10)
    rows = np.stack([_columns(band, dpi)[:, 0] for band in bands]).astype(np.float32)
    return np.clip(205 + (images.resize(rows, 1024, 420) - 1) * 1700, 40, 255).astype(np.uint8)


# --- A single scan ---------------------------------------------------------------------


@dataclass
class LightField:
    """Brightness of a white sheet over the whole glass, one value per ``step`` mm."""

    values: np.ndarray
    step: float

    @classmethod
    def from_sheet(cls, sheet: np.ndarray, dpi: float) -> "LightField":
        """``sheet`` holds linear values of a scan of the whole glass."""
        px = dpi / MM_PER_INCH
        level = np.median(sheet, axis=(0, 1))
        valid = (np.abs(sheet / level - 1).max(axis=2) < 0.25).astype(np.float32)
        sigma = 6 * px
        weight = _blur(valid, sigma)
        smooth = (
            np.dstack([_blur(sheet[..., c] * valid, sigma) for c in range(sheet.shape[2])])
            / np.maximum(weight, 1e-3)[..., None]
        )
        smooth = np.where(weight[..., None] > 0.2, smooth, level)
        step = 2.0
        size = round(sheet.shape[1] / px / step), round(sheet.shape[0] / px / step)
        return cls(images.resize((smooth / level.mean()).astype(np.float32), *size), step)

    def at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Values for a grid of columns ``x`` and rows ``y`` in mm on the glass."""
        map_x, map_y = np.meshgrid(x / self.step - 0.5, y / self.step - 0.5)
        field_ = cv2.remap(
            self.values,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return field_ if field_.ndim == 3 else field_[..., None]


@dataclass
class Scan:
    """One scan of a photo. ``image`` holds sRGB samples, positions are in mm."""

    image: np.ndarray
    dpi: tuple[int, int]
    left: float = 0.0  # position on the glass
    top: float = 0.0
    streaks: np.ndarray | None = field(default=None, repr=False)
    light: LightField | None = field(default=None, repr=False)
    matrix: np.ndarray | None = field(default=None, repr=False)  # from the sensor to sRGB, 3 x 3
    has_size: bool = True  # a camera does not know how large a photo is, then mm are only a guess

    @property
    def width(self) -> float:
        return self.image.shape[1] / self.dpi[0] * MM_PER_INCH

    @property
    def height(self) -> float:
        return self.image.shape[0] / self.dpi[1] * MM_PER_INCH

    @property
    def channels(self) -> int:
        return self.image.shape[2]

    def linear(self, x0: int, x1: int, y0: int, y1: int) -> np.ndarray:
        """Corrected linear values of a part of the scan, still in the colours of the sensor."""
        part = images.decode(self.image[y0:y1, x0:x1])
        if self.streaks is not None:
            part = part / self.streaks[None, x0:x1]
        if self.light is not None:
            x = self.left + (np.arange(x0, x1) + 0.5) / self.dpi[0] * MM_PER_INCH
            y = self.top + (np.arange(y0, y1) + 0.5) / self.dpi[1] * MM_PER_INCH
            light = self.light.at(x, y)
            part = part / (light if self.channels == 3 else light.mean(axis=2, keepdims=True))
        return part

    def overview(self, dpi: int, *, true_colors: bool = False) -> np.ndarray:
        """Small corrected version with square pixels and display values from 0 to 1.

        With ``true_colors`` it can be compared with a master.
        """
        size = round(self.width / MM_PER_INCH * dpi), round(self.height / MM_PER_INCH * dpi)
        small = Scan(images.resize(self.image, *size), (dpi, dpi), self.left, self.top)
        small.light = self.light
        if self.streaks is not None:
            small.streaks = images.resize(self.streaks[None], size[0], 1)[0]
        linear = small.linear(0, size[0], 0, size[1])
        if true_colors:
            linear = images.apply_matrix(linear, self.matrix)
        return images.to_float(images.encode(linear))

    def measure_streaks(self) -> None:
        """Measure streaks on the lid above and below the photo.

        Dirt on the calibration strip inside the scanner leaves lines along the whole
        scan. They change from scan to scan, so they are measured in the scan itself. On an album
        page there is no lid to measure them, a guess would only draw new ones.
        """
        self.streaks = None
        mask = finding.covered(self.overview(ANALYSIS_DPI), ANALYSIS_DPI)
        rows = np.flatnonzero(mask.any(axis=1))
        if not len(rows):
            return
        scale = self.dpi[1] / ANALYSIS_DPI
        gap = self.dpi[1] / MM_PER_INCH  # keep 1 mm away from the photo and its shadow
        dark = max(0.0, 2 - self.top) * self.dpi[1] / MM_PER_INCH  # dark edge of the glass
        bands = [
            self.image[round(dark) : max(0, round(rows[0] * scale - gap))],
            self.image[round((rows[-1] + 1) * scale + gap) :],
        ]
        parts, lengths = [], []
        for band in bands:
            lines = band[:: max(1, len(band) // 400)]
            is_long = len(band) >= 0.5 * self.dpi[1] / MM_PER_INCH
            if is_long and finding.is_lid(np.median(images.to_float(lines), axis=(0, 1))):
                parts.append(lines)
                lengths.append(len(band))
        if not parts:
            return
        if len(parts) == 1:
            parts, lengths = np.array_split(parts[0], 2), [1, 1]
        one, other = (_columns(images.decode(part), self.dpi[0]) for part in parts)
        shares = np.array(lengths) / sum(lengths)
        strength = shares[0] * one + shares[1] * other - 1
        # Streaks are the same in both parts. What differs is noise, or the structure of a paper.
        noise = 1.48 * np.median(np.abs(one - other), axis=0) * math.sqrt(shares.prod())
        strength *= np.clip(1 - (CLEAR * noise / np.maximum(np.abs(strength), 1e-6)) ** 2, 0, 1)
        self.streaks = np.clip(1 + strength, 0.8, 1.25).astype(np.float32)

    def pack_streaks(self) -> str:
        """As text for the sidecar."""
        steps = np.rint((self.streaks - 1) / STREAK_STEP).astype("<i2")
        return base64.b64encode(zlib.compress(steps.tobytes(), 9)).decode()

    def unpack_streaks(self, text: str) -> None:
        steps = np.frombuffer(zlib.decompress(base64.b64decode(text)), "<i2")
        streaks = 1 + steps.reshape(-1, self.channels).astype(np.float32) * STREAK_STEP
        self.streaks = images.resize(streaks[None], self.image.shape[1], 1)[0]


# --- Edges of the photo ----------------------------------------------------------------


@dataclass(frozen=True)
class Geometry:
    """How to straighten and crop a scan.

    ``angle`` is the clockwise rotation in degrees around the centre of the scan. ``crop``
    is (left, top, width, height) in mm on the straightened scan, which keeps its size.
    """

    angle: float
    crop: tuple[float, float, float, float]
    is_unsure: bool = field(default=False, compare=False)  # there may be less of the photo in it
    is_whole: bool = field(default=False, compare=False)  # there is lid all around the photo
    edges: str = field(default="no edges", compare=False)  # how they were found, for the log


@dataclass(frozen=True)
class _Line:
    slope: float
    offset: float
    support: float  # share of positions that agree

    def at(self, position: float) -> float:
        return self.slope * position + self.offset


def _fit_line(position: np.ndarray, value: np.ndarray, tolerance: float) -> _Line | None:
    valid = np.isfinite(value)
    if valid.sum() < 20:
        return None
    x, y = position[valid], value[valid]
    half = len(x) // 2
    slope = float(np.median((y[half:] - y[: len(y) - half]) / (x[half:] - x[: len(x) - half])))
    offset = float(np.median(y - slope * x))
    for _ in range(5):
        near = np.abs(y - slope * x - offset) < tolerance
        if near.sum() < 10:
            return None
        slope, offset = (float(v) for v in np.polyfit(x[near], y[near], 1))
    near = np.abs(y - slope * x - offset) < tolerance
    return _Line(slope, offset, float(near.sum() / len(value)))


def _paper_edge(profile: np.ndarray, lid: np.ndarray, px: float) -> np.ndarray:
    """First column of the paper for every row, coming from the lid."""
    brightness = profile.mean(axis=2)
    differs = np.abs(profile - lid).max(axis=2) > 0.04
    result = np.full(len(profile), np.nan)
    reach = round(4.5 * px)
    for row in np.flatnonzero(differs.any(axis=1)):
        start = int(differs[row].argmax())
        line = brightness[row, start : start + reach]
        dark = int(line.argmin())
        after = line[dark:]
        bright = after.max()
        # A dark valley followed by brighter paper is the shadow at the edge.
        if bright - line[dark] > 0.06 and bright > 0.7 and dark < 3 * px:
            start += dark + int((after > (bright + line[dark]) / 2).argmax())
        result[row] = start
    return result


def _sharpest_step(profile: np.ndarray, line: _Line, px: float) -> _Line | None:
    """Move ``line`` from the soft beginning of the shadow to the hard edge of the photo.

    None if there is no edge, because both sides of it are white.
    """
    rows = np.arange(len(profile))
    offsets = np.arange(round(-0.5 * px), round(2.5 * px))
    columns = np.rint(line.at(rows))[:, None] + offsets
    columns = np.clip(columns, 0, profile.shape[1] - 1).astype(int)
    mean = profile[rows[:, None], columns].mean(axis=0)
    smooth = cv2.GaussianBlur(mean, (1, 9), 1, borderType=cv2.BORDER_REFLECT)
    steps = np.abs(np.gradient(smooth, axis=0)).sum(axis=1)
    if steps.max() < NO_STEP:
        return None
    return _Line(line.slope, line.offset + float(offsets[steps.argmax()]), line.support)


def _faint_border(
    profile: np.ndarray, edge: _Line, outline: float, lid: np.ndarray, has_inner: bool, px: float
) -> float:
    """The width of a white border that hardly differs from the page, 0 if there is none.

    It was only seen in the ``outline``, and ``edge`` is that of the picture then.
    """
    rows = np.arange(len(profile))
    width = edge.at(len(profile) / 2) - outline
    if edge.support <= 0.4 or width <= FAINT_BORDER_MM * px:
        return 0
    strip = profile[:, round(outline) : round(outline + width - 0.5 * px)]
    if strip.mean(axis=(0, 2)).min() < lid.mean() - 0.03:  # it is the shadow
        return 0
    columns = np.rint(edge.at(rows))[:, None] + np.arange(-0.8 * px, 0.3 * px)
    columns = columns.astype(int).clip(0, profile.shape[1] - 1)
    darkest = np.median(profile[rows[:, None], columns].mean(axis=2).min(axis=1))
    is_frame = darkest < DARKER_THAN_SHADOW  # around the picture
    return width if is_frame or not has_inner or width > SURE_BORDER_MM * px else 0


def _reaches(depth: np.ndarray, place: np.ndarray, length: float, px: float) -> bool:
    """Whether an outline touches a side of its box along half of it or at both ends, and not only
    at a spot. ``depth`` is measured from this side, and ``place`` along it."""
    near = place[depth < 0.8 * px]
    ends = (near < 0.12 * length).any() and (near > 0.88 * length).any()
    return bool(ends) or len(np.unique(np.rint(near / px))) > 0.5 * length / px


def _picture_edge(profile: np.ndarray, paper: _Line, px: float) -> np.ndarray:
    """End of the white border for every row, NaN where there is none."""
    light = profile.mean(axis=2)
    height, width = light.shape
    rows = np.arange(height)
    start = np.maximum(0, np.rint(paper.at(rows) + 0.4 * px).astype(int))
    samples = start[:, None] + np.arange(round(0.4 * px), round(1.8 * px))
    level = np.median(light[rows[:, None], samples.clip(max=width - 1)], axis=1)
    usable = (width - start >= 3 * px) & (level >= 0.55)
    same = (np.arange(width) >= start[:, None]) & (np.abs(light - level[:, None]) < 0.06)
    same &= usable[:, None]

    # The longest uninterrupted piece of paper in each row, first in case of a tie.
    changes = np.diff(np.pad(same, ((0, 0), (1, 1))), axis=1)
    row, edges = np.nonzero(changes)
    row = row[::2]
    begins, ends = edges[::2], edges[1::2]
    lengths = ends - begins
    longest = np.zeros(height, int)
    np.maximum.at(longest, row, lengths)
    keep = (lengths == longest[row]) & (lengths > 0.8 * px) & (ends < width - 2)
    result = np.full(height, np.inf)
    np.minimum.at(result, row[keep], ends[keep])
    result[~np.isfinite(result)] = np.nan
    return result


def _sheared(strip: np.ndarray, slope: float, length: int) -> np.ndarray:
    """Read parallel lines at a given slope, pivoting about the middle row."""
    rows, depth = strip.shape[:2]
    shift = slope * length / rows
    matrix = np.array([[1, shift, shift * (0.5 - rows / 2)], [0, 1, 0]])
    return cv2.warpAffine(
        strip, matrix, (depth, rows), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    ).reshape(strip.shape)


def _project(scores: np.ndarray, sign: int, length: int) -> np.ndarray:
    return np.array([_sheared(scores, sign * s, length).mean(axis=0) for s in EDGE_SLOPES])


def _paper_steps(profile: np.ndarray, paper: _Line, px: float) -> tuple[np.ndarray, np.ndarray]:
    """Look for the first lasting change from plain paper to a darker picture."""
    length, depth, channels = profile.shape
    n = max(8, round(length / px))
    strip = cv2.resize(profile, (depth, n), interpolation=cv2.INTER_AREA)
    strip = cv2.GaussianBlur(strip, (0, 1), 0.23 * px).reshape(n, depth, channels)
    rows = (np.arange(n) + 0.5) * length / n - 0.5
    x = np.arange(depth)
    distance = x - paper.at(rows)[:, None]
    light = strip.mean(axis=2)
    near = round(0.4 * px)
    before = np.roll(light, near, axis=1)
    drop = before - np.roll(light, -near, axis=1)
    beyond = before - np.roll(light, -3 * near, axis=1)
    drift = np.roll(light, 2 * near, axis=1) - np.roll(light, 3 * near, axis=1)
    # A rim may shine or cast a shadow. A solid patch inside a picture
    # can also have a straight edge, but there is no detail beyond it.
    detail = np.roll(strip, -4 * near, axis=1) - np.roll(strip, -6 * near, axis=1)
    usable = (distance > SURE_BORDER_MM * px) & (distance < 14 * px)
    usable &= (x >= 3 * near) & (x < depth - 6 * near)
    usable &= (np.abs(drift) < UNLIKE_PAPER) & (before > 0.62)
    usable &= (drop > 0.01) & (beyond > 0.015) & ((before < 0.975) | (beyond > 0.18))
    # Even fine grain can all but disappear when averaging a high-resolution scan.
    usable &= np.abs(detail).max(axis=2) > 0.0001
    usable &= np.cumsum(usable, axis=1) < round(1.25 * px)
    step = np.maximum(0, np.roll(light, 2, axis=1) - np.roll(light, -2, axis=1))
    return strip, np.where(usable, step / (step + 0.065), 0)


def _aligned_edge(strip: np.ndarray, votes: np.ndarray, paper: float, px: float) -> float | None:
    """Find a faint step in a strip already parallel to the picture.

    Average signed changes in each colour so that the alternating light and
    dark of the grain cancel. Limit each contribution to keep isolated marks
    from outweighing a pale, continuous edge.
    """
    near = round(0.55 * px)
    before = np.roll(strip, near, axis=1)
    change = before - np.roll(strip, -near, axis=1)
    outside = np.roll(strip, 3 * near, axis=1)
    drift = (outside - np.roll(strip, -3 * near, axis=1)) / 3
    plain = np.abs(before - outside).max(axis=2) < DARK_LINE
    light = before.mean(axis=2)
    plain &= (light > 0.60) & (light < 0.985)

    def average(values: np.ndarray) -> np.ndarray:
        return (np.clip(values, -0.015, 0.015) * plain[..., None]).mean(axis=0)

    common = ((change > 0.0025) & plain[..., None]).mean(axis=0)
    steps = np.minimum(average(change), 1.5 * average(change - drift))
    score = np.where(common > 0.58, steps, 0).max(axis=1)
    x = np.arange(len(score))
    score[(x < paper + 1.6 * px) | (x > paper + 13 * px)] = 0
    score[: 3 * near] = score[-3 * near :] = 0
    smooth = cv2.blur(score[None], (3, 1))[0]
    seen = np.flatnonzero(smooth > FAINT_LINE)
    best = int(votes.argmax())
    # If the wall starts before a stronger line, keep the wall.
    if len(seen) and (votes[best] <= STEP_SUPPORT or seen[0] < best - 1.6 * px):
        first = seen[seen < seen[0] + 1.3 * px]
        best = round(np.average(first, weights=smooth[first]))
        band = x[max(0, best - 5) : best + 6]
        return float(np.average(band, weights=score[band] ** 2 + 1e-6))
    if votes[best] <= STEP_SUPPORT:
        return None
    band = x[max(2, best - 5) : min(len(x) - 2, best + 6)]
    change = strip[:, band - 2] - strip[:, band + 2]
    strength = np.clip(change, -0.25, 0.25).mean(axis=0).max(axis=1)
    return float(np.average(band, weights=np.maximum(strength, 0) ** 2 + 1e-6)) + 0.5


def _faint_rectangle(
    deep: dict[str, tuple],
    signs: dict[str, int],
    px: float,
    centres: dict[str, float],
    picture: dict[str, _Line],
    limits: dict[str, _Line],
) -> tuple[dict[str, _Line], bool]:
    """Use two clear sides to set the direction for all four, independently of the paper."""
    strips, votes = {}, {}
    for side, (profile, paper, _) in deep.items():
        strip, steps = _paper_steps(profile[:, : round(19 * px)], paper, px)
        strips[side] = strip
        votes[side] = _project(steps, signs[side], len(profile))

    # One prominent line inside the picture must not decide the angle alone.
    support = np.sort([v.max(axis=1) for v in votes.values()], axis=0)
    angle = int((support[3] + 2 * support[2] + support[1]).argmax())
    if support[2, angle] < 0.35:
        return {}, False
    result = {}
    competing = False
    for side, (profile, paper, shifted) in deep.items():
        slope = signs[side] * EDGE_SLOPES[angle]
        aligned = _sheared(strips[side], slope, len(profile))
        middle = (len(profile) - 1) / 2
        pos = _aligned_edge(aligned, votes[side][angle], paper.at(middle), px)
        if pos is None:
            return {}, False
        near = np.abs(np.arange(aligned.shape[1]) - pos) <= 0.4 * px
        strength = float(votes[side][angle, near].max())
        line = shifted(_Line(slope, pos - slope * middle, strength))
        # Keep a visible edge in preference to a guess further in. A second
        # plausible edge inside the picture (e.g. a horizon) warrants a check.
        at = centres[side]
        if side in limits and line.at(at) > limits[side].at(at) + 0.5 * px:
            return {}, False
        if strength <= STEP_SUPPORT and votes[side][angle].max() > STEP_SUPPORT:
            competing = True
        if side in picture:
            shift = line.at(at) - picture[side].at(at)
            if shift > 0.5 * px and strength <= STEP_SUPPORT:
                return {}, False
            competing |= shift < -SURE_BORDER_MM * px
        result[side] = line
    return result, competing


def _edge_votes(profile: np.ndarray, paper: _Line, px: float, rims: list[float]) -> np.ndarray:
    """Score short pieces of a picture edge, suppressing texture and gradual shading."""
    length, depth, channels = profile.shape
    # Keep one sample per mm along the edge. Average before sampling, also across the grain.
    rows = max(8, round(length / px))
    strip = cv2.resize(profile, (depth, rows), interpolation=cv2.INTER_AREA)
    strip = cv2.GaussianBlur(strip, (0, 1), 0.14 * px).reshape(rows, depth, channels)
    centres = (np.arange(rows) + 0.5) * length / rows - 0.5
    rim = np.rint(paper.at(centres)).astype(int).clip(0, round(3 * px))
    i = np.arange(rows)
    near = round(0.26 * px)
    # Subtract the slope measured on a wider scale. A bright wall can be almost the
    # same grey as the paper, but one of the colour channels often shows its edge.
    light = np.pad(strip, ((0, 0), (3 * near, 3 * near), (0, 0)), mode="edge")
    change = light[:, 2 * near : -4 * near] - light[:, 4 * near : -2 * near]
    wide = light[:, : -6 * near] - light[:, 6 * near :]
    contrast = (np.abs(change) - np.abs(wide) / 3).max(axis=2)
    contrast = np.minimum(contrast, 4 * np.abs(np.gradient(strip, axis=1)).max(axis=2))
    distance = np.arange(depth) - rim[:, None]
    # Estimate the paper colour a little inside the edge. A cast shadow can
    # begin more than a millimetre before the paper, particularly on waved prints.
    samples = [strip[i, (rim + round(mm * px)).clip(0, depth - 1)] for mm in (0.65, 1.4, 2.1)]
    tone = np.median(np.vstack(samples), axis=0)
    start = np.median(samples[0], axis=0)
    if start.mean() - tone.mean() > 0.12:
        tone = start
    delta = strip - tone
    paper_like = np.abs(delta).max(axis=2) < 0.08
    if tone.mean() > 0.55:
        paper_like &= np.ptp(delta, axis=2) < 0.036
    before = np.roll(paper_like, 2 * near, axis=1) & np.roll(paper_like, 3 * near, axis=1)
    seen = np.cumsum(paper_like & (distance > 0), axis=1) > 0.55 * px
    different = np.cumsum(seen & ~paper_like, axis=1) > 1.2 * px
    usable = before & ~np.roll(different, 2 * near, axis=1)
    usable &= (distance > 0.95 * px) & (distance < WIDEST_MM * px)

    # Ignore lettering when checking for a lasting change from light paper.
    # Measure the actual step on the original strip, so its position stays sharp.
    brightness = strip.mean(axis=2)
    blank = cv2.morphologyEx(
        brightness, cv2.MORPH_CLOSE, np.ones((3, _odd(WRITING_MM * px)), np.uint8)
    )
    outside = np.roll(blank, 2 * near, axis=1)
    inside = np.roll(blank, -4 * near, axis=1)
    level = np.median(blank[:, round(1.5 * px) : round(3 * px)])
    # On a white print part or all of the border may look like the lid.
    near_outline = np.arange(depth) / px
    if min(rims) > 0.93:
        bright = brightness > 0.75
        white = np.roll(bright, near, axis=1) & np.roll(bright, 2 * near, axis=1)
        usable |= white & (contrast > 0.05) & (near_outline > 1.25) & (near_outline < 6)
    elif max(rims) > 0.93 and 0.4 < tone.mean() < 0.90:
        close = (near_outline > 0.6) & (near_outline < 6)
        usable |= close & (outside > 0.90) & (inside < 0.84) & (contrast > 0.03)

    response = np.maximum(contrast - 0.0007, 0)
    weight = response / (response + UNLIKE_PAPER)
    if level > 0.60:
        # A few dark marks on a wide border should not hide the picture behind them.
        dark = np.cumsum((blank < level - 0.13) & (distance > px), axis=1)
        clear = (outside > level - 0.12) & (outside - inside > 0.08)
        usable |= clear & (distance > 3.5 * px) & (distance < WIDEST_MM * px) & (dark < 2 * px)
        # A printed line returns to paper on both sides. A shiny rim can also
        # make a sharp line with bright paper on both sides of it.
        mark = (contrast > DARK_LINE) & (np.abs(inside - outside) < UNLIKE_PAPER) & (inside > 0.6)
        weight[mark & (distance > WRITING_MM * px)] *= 0.2
        shine = (outside > 0.8) & (inside > 0.8) & (contrast > DARK_LINE)
        weight[shine & (distance > 0.95 * px) & (distance < 3 * px)] *= 0.35
    return np.where(usable, weight, 0)


def _rectangle(
    deep: dict[str, tuple],
    signs: dict[str, int],
    opposite: dict[str, str],
    size: tuple[int, int],
    px: float,
) -> tuple[dict[str, _Line], bool]:
    """Project the four strips at a shared angle. Short visible pieces can agree on a line."""
    votes = {}
    rims = [np.median(profile[:, round(1.3 * px)]) for profile, _, _ in deep.values()]
    for side, (profile, edge, _) in deep.items():
        scores = _edge_votes(profile, edge, px, rims)
        votes[side] = _project(scores, signs[side], len(profile))

    # A long dark side fixes the angle more precisely than a short, faint one.
    best = sum(v.max(axis=1) ** 2 for v in votes.values())
    angle = int(best.argmax())
    peaks = {s: v[angle] for s, v in votes.items()}
    strengths = sorted(float(row.max()) for row in peaks.values())
    if strengths[-1] < 0.5 or strengths[1] < 0.17 or strengths[0] < 0.10:
        return {}, strengths[2] > 0.25

    # Seek the strongest four lines. Border widths and common print proportions
    # only settle close calls. They must not move an edge that is clearly visible.
    width, height = size
    result: dict[str, _Line] = {}
    borders: dict[str, float] = {}
    uncertain = False
    plain = 0
    for side, row in sorted(peaks.items(), key=lambda item: -item[1].max()):
        profile, paper, shifted = deep[side]
        middle = (len(profile) - 1) / 2
        offset = paper.at(middle)
        positions = np.arange(len(row))
        other = opposite[side]
        score = row.copy()
        if other in borders:
            near = np.abs(positions - offset - borders[other]) < px
            score *= 1 + near * 0.35
        slope = signs[side] * EDGE_SLOPES[angle]
        if len(result) == 3:
            distances = {
                s: line.at((height if s in ("left", "right") else width) / 2)
                for s, line in result.items()
            }
            along = height if side in ("left", "right") else width
            distances[side] = shifted(_Line(slope, -slope * middle, 0)).at(along / 2) + positions
            w = width - distances["left"] - distances["right"]
            h = height - distances["top"] - distances["bottom"]
            ratio = np.maximum(w, h) / np.maximum(np.minimum(w, h), 1)
            close = np.min(np.abs(ratio[:, None] - np.array([1, 4 / 3, 7 / 5, 3 / 2])), axis=1)
            score *= 1 + 0.08 * (close < 0.02)

        pos = int(score.argmax())
        # If both lines could be the picture, retain the intervening strip.
        rivals = (score > 0.88 * score[pos]) & (np.abs(positions - pos) > px)
        if rivals.any():
            uncertain = True
            pos = min(pos, int(np.flatnonzero(rivals)[0]))
        band = positions[max(0, pos - 3) : pos + 4]
        x = float(np.average(band, weights=row[band]))
        borders[side] = x - offset
        line = _Line(slope, x - slope * middle, float(row[pos]))
        result[side] = shifted(line)
        # A printed rule or mount can form a second rectangle. If there is still
        # plain paper just inside it on most sides, keep it and ask for a check.
        rows = np.arange(0, len(profile), round(px))
        inside = line.at(rows)[:, None] + np.arange(px, 4 * px, 2)
        columns = np.rint(inside).astype(int).clip(0, profile.shape[1] - 1)
        light = profile[rows[:, None], columns].mean(axis=(1, 2))
        plain += int(light.mean() > 0.55 and light.std() < 0.02)

    # A wide side deserves stronger evidence than a narrow one. A white sky
    # with a straight horizon may otherwise look like extra paper.
    usual = sorted(borders.values())[1]
    wide = [s for s, b in borders.items() if b > usual + UNEVEN_MM * px]
    if wide and strengths[0] < STRONG_EDGE:
        levels = [_level(*deep[s][:2], b, px) for s, b in borders.items() if b > 1.5 * px]
        if levels and max(levels) - min(levels) > 0.10:
            return {}, True
    for side in wide:
        profile, paper, _ = deep[side]
        depth = np.arange(len(peaks[side])) - paper.at((len(profile) - 1) / 2)
        earlier = peaks[side][np.abs(depth - usual) < px]
        if result[side].support < 0.34 or (earlier.size and np.ptp(earlier) > 0.18):
            return {}, True
    return result, uncertain or plain >= 3


def _level(profile: np.ndarray, paper: _Line, border: float, px: float) -> float:
    """How bright the paper is between its edge and where the picture may begin."""
    rows = np.arange(len(profile))
    offsets = np.arange(round(0.5 * px), max(round(0.5 * px) + 1, round(border - 0.5 * px)))
    columns = np.rint(paper.at(rows))[:, None] + offsets
    columns = np.clip(columns, 0, profile.shape[1] - 1).astype(int)
    # The darkest tenth shows whether a part of the picture is there.
    return float(np.percentile(profile[rows[:, None], columns].mean(axis=2), 10))


def _wide_border(
    profile: np.ndarray, paper: _Line, usual: float, px: float
) -> tuple[_Line | None, bool]:
    """The end of a border that is much wider than the ``usual`` one, None if it may be a picture.

    The paper has the same tone up to a straight edge. Snow or a white sky has a faint edge where
    the usual border ends, or its own end is not straight. The second value is True if there may be
    such a border, but the picture is as white as the paper.
    """
    rows = np.arange(len(profile))
    depth = min(round(WIDEST_MM * px), round(profile.shape[1] - paper.at(rows).max()) - 1)
    if depth < usual + UNEVEN_MM * px:
        return None, False
    columns = np.rint(paper.at(rows))[:, None].astype(int) + np.arange(depth)
    strip = profile[rows[:, None], columns.clip(0, profile.shape[1] - 1)]
    light = strip.mean(axis=2)
    size = _odd(WRITING_MM * px)
    blank = cv2.morphologyEx(light, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    inner = slice(round(RIM_MM * px), max(round(usual - 0.5 * px), round(1.8 * px)))
    level = _tone(blank, inner, px)
    if np.median(level) < 0.55:
        return None, False
    is_paper = np.abs(blank - level) < UNLIKE_PAPER
    is_paper[:, : inner.stop] = True
    ends = np.where(is_paper.all(axis=1), np.inf, (~is_paper).argmax(axis=1))
    where_usual = max(1.5 * px, usual - 1.5 * px), usual + 2 * px
    blank_until = np.sort(ends)[len(ends) // 20]  # in nearly all rows
    further = usual + UNEVEN_MM * px, min(depth - 2 * px, blank_until)
    is_doubtful = (
        further[1] > further[0]
        and _faint_line(blank, 0, further, px) > 0.85
        and _faint_line(blank, 0, where_usual, px) < 0.7
    )

    # The straight line at which most rows end, and hardly any before.
    middle = rows - len(rows) / 2
    best, support = None, 0.0
    for slope in EDGE_SLOPES:
        offsets = ends - slope * middle
        counts = np.histogram(offsets, bins=np.arange(0, depth, 0.25 * px))[0]
        counts = counts[:-1] + counts[1:]
        if len(counts) and counts.max() > support:
            best, support = (slope, (int(counts.argmax()) + 1) * 0.25 * px), float(counts.max())
    if best is None:
        return None, is_doubtful
    line = _Line(best[0], best[1] - best[0] * len(rows) / 2, support / len(rows))
    distance = ends - line.at(rows)
    is_near = np.abs(distance) < 0.4 * px
    if line.at(len(rows) / 2) < usual + UNEVEN_MM * px or is_near.mean() < 0.25:
        return None, is_doubtful
    # In between, the picture may be as white as the paper.
    seen = np.flatnonzero(is_near)
    if seen[-1] - seen[0] < 0.6 * len(rows) or (distance < -0.6 * px).mean() > 0.05:
        return None, is_doubtful
    for slope in (0, line.slope):
        if _faint_line(blank, slope, where_usual, px) > 0.7:
            return None, False
        if _faint_line(light, slope, where_usual, px, DARK_LINE) > 0.7:  # a thin one around it
            return None, False
    slope, offset = np.polyfit(rows[is_near], ends[is_near], 1)
    return _Line(paper.slope + slope, paper.offset + offset, float(is_near.mean())), False


def _tint(profile: np.ndarray, paper: _Line, begin: float, end: float) -> np.ndarray:
    """The colour of a border between two distances from the edge of the paper, only its tint."""
    rows, across = (
        np.arange(len(profile)),
        np.arange(round(begin), max(round(end), round(begin) + 2)),
    )
    columns = np.rint(paper.at(rows))[:, None].astype(int) + across
    colour = np.median(profile[rows[:, None], columns.clip(0, profile.shape[1] - 1)], axis=(0, 1))
    return colour - colour.mean()


def _tone(strip: np.ndarray, inner: slice, px: float) -> np.ndarray:
    """How bright the paper is everywhere on a border, from its ``inner`` part on.

    It may lie a little above the glass, so its brightness may change slowly.
    """
    along = np.median(strip[:, inner], axis=1).astype(np.float32)
    along = cv2.GaussianBlur(along[:, None], (1, _odd(12 * px)), 0, borderType=cv2.BORDER_REPLICATE)
    wanted = np.median(strip - along, axis=0)
    tone, most = np.zeros(strip.shape[1]), PAPER_DRIFT / px
    for place in range(inner.stop, len(tone)):
        change = wanted[place] - tone[place - 1]
        tone[place] = tone[place - 1] + np.clip(change, -most, most)
    return along + tone


def _faint_line(
    strip: np.ndarray,
    slope: float,
    where: tuple[float, float],
    px: float,
    least: float = FAINT_LINE,
) -> float:
    """The largest share of a border along which a faint straight edge is seen in this part of it,
    like that of a white picture."""
    near = round(0.4 * px)
    rows = np.arange(len(strip))
    pieces = np.array_split(rows, max(4, round(len(strip) / px / 8)))
    around = np.arange(round(where[0]) - 3 * near, round(where[1]) + 3 * near)
    around = around.clip(round(RIM_MM * px))
    shift = np.rint(slope * (rows - len(strip) / 2)).astype(int)
    columns = (around[None] + shift[:, None]).clip(0, strip.shape[1] - 1)
    means = strip[rows[:, None], columns]
    means = np.array([np.median(means[piece], axis=0) for piece in pieces])
    place = np.arange(3 * near, len(around) - 3 * near)
    wide = means[:, place + 3 * near] - means[:, place - 3 * near]
    steps = means[:, place + near] - means[:, place - near] - wide / 3
    size = np.ones((1, _odd(0.5 * px)), np.uint8)
    found = [cv2.dilate((sign * steps > least).astype(np.uint8), size) for sign in (1, -1)]
    return max(float(one.mean(axis=0).max()) for one in found)


def _corners(sides: dict[str, _Line], width: int, height: int) -> np.ndarray:
    """Corners from left/right as x(y) and top/bottom as y(x)."""

    def meet(vertical: _Line, horizontal: _Line) -> tuple[float, float]:
        y = (horizontal.slope * vertical.offset + horizontal.offset) / (
            1 - horizontal.slope * vertical.slope
        )
        return vertical.at(y), y

    left, top = sides["left"], sides["top"]
    right = _Line(-sides["right"].slope, width - sides["right"].offset, 1)
    bottom = _Line(-sides["bottom"].slope, height - sides["bottom"].offset, 1)
    return np.array([meet(left, top), meet(right, top), meet(right, bottom), meet(left, bottom)])


def _rotated(image: np.ndarray, angle: float) -> np.ndarray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), -angle, 1)
    result = cv2.warpAffine(
        image, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return result if result.ndim == 3 else result[..., None]


def _turned(points: np.ndarray, angle: float, centre: np.ndarray) -> np.ndarray:
    """Rotate points clockwise around ``centre``."""
    a = math.radians(angle)
    matrix = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (points - centre) @ matrix.T + centre


def _told(
    sides: dict[str, _Line],
    paper: dict[str, _Line],
    size: tuple[int, int],
    px: float,
    is_together: bool,
) -> str:
    """Where the edges are, in mm from that of the paper, and how clear they are from 0 to 1."""
    width, height = size
    found = []
    for side, line in sides.items():
        middle = (height if side in ("left", "right") else width) / 2
        distance = (line.at(middle) - paper[side].at(middle)) / px
        found.append(f"{side} {distance:.2f} mm ({line.support:.2f})")
    return ", ".join([*sorted(found), "together" if is_together else "one by one"])


def _sky_edge(view: np.ndarray, depth: float, px: float) -> float | None:
    """A pale sky can look like a second photo, or like the lid above the horizon."""
    # The whole interval from the bright edge to the horizon must be light.
    light = view[:: round(px / 2), : round(depth - px)].mean(axis=2)
    if (light < 0.75).mean() > 0.05:
        return None
    near = round(0.35 * px)
    change = light[:, : -2 * near] - light[:, 2 * near :]
    shared = (change > DARK_LINE).mean(axis=0)
    hits = np.flatnonzero(shared > 0.65)
    if not len(hits):
        return None
    first = hits[hits < hits[0] + px]
    return float(np.average(first + near, weights=shared[first])) / px


def find_geometry(scan: Scan, cut_border: bool) -> Geometry:
    """Straighten a photo and find its edges.

    With ``cut_border`` the white border of the print is cut off as well.
    """
    overview = scan.overview(ANALYSIS_DPI)
    has_lid_around = finding.has_lid_around(overview, ANALYSIS_DPI)
    image = finding.with_even_lid(overview, ANALYSIS_DPI)
    px = ANALYSIS_DPI / MM_PER_INCH
    height, width = image.shape[:2]
    whole = (0.0, 0.0, scan.width, scan.height)
    photo = finding.only_photo(image, ANALYSIS_DPI)
    if not photo:
        return Geometry(0.0, whole)
    centre, (box_w, box_h), tilt = cv2.minAreaRect(photo.contour)
    if abs(tilt) > 45:  # OpenCV may call either side the width
        tilt, box_w, box_h = tilt - math.copysign(90, tilt), box_h, box_w
    middle = np.array([width / 2, height / 2])
    centre = _turned(np.array([centre]), -tilt, middle)[0]
    outline = _turned(photo.contour[:, 0].astype(np.float64), -tilt, middle)
    straight = _blur(_rotated(image, -tilt), 0.8).reshape(height, width, -1)
    lid = finding.lid_colour(image, ANALYSIS_DPI)

    box = {
        "left": centre[0] - box_w / 2,
        "right": width - centre[0] - box_w / 2,
        "top": centre[1] - box_h / 2,
        "bottom": height - centre[1] - box_h / 2,
    }
    views = {
        "left": straight,
        "right": straight[:, ::-1],
        "top": straight.transpose(1, 0, 2),
        "bottom": straight[::-1].transpose(1, 0, 2),
    }
    paper: dict[str, _Line] = {}
    profiles: dict[str, tuple[np.ndarray, _Line]] = {}
    hard_edge: dict[str, _Line] = {}
    deep: dict[str, tuple] = {}  # the profile further inside, for wide borders
    picture: dict[str, _Line] = {}
    for side, view in views.items():
        along = box["top"] if side in ("left", "right") else box["left"]
        length = box_h if side in ("left", "right") else box_w
        rows = slice(round(along + 0.08 * length), round(along + 0.92 * length))
        begin = max(0, round(box[side] - px))
        profile = view[rows, begin : begin + round(16 * px)]
        stride = max(1, round(px / 4))
        position = np.arange(0, len(profile), stride, dtype=float)
        edge = _fit_line(position, _paper_edge(profile[::stride], lid, px), 0.4 * px)
        if not edge or edge.support < 0.3:  # it may be writing on the border
            edge = _Line(0.0, box[side] - begin, 0.0)
        sampled = replace(edge, slope=edge.slope * stride)
        inner = _fit_line(position, _picture_edge(profile[::stride], sampled, px), 0.3 * px)
        outer = max(0, box[side] - begin)
        x, y = outline.T
        depth = {"left": x, "right": width - x, "top": y, "bottom": height - y}[side]
        place = (y if side in ("left", "right") else x) - along
        is_seen = _reaches(depth - box[side], place, length, px)
        if is_seen and (faint := _faint_border(profile, edge, outer, lid, bool(inner), px)):
            inner, edge = edge, replace(edge, offset=edge.offset - faint)

        def shifted(line: _Line, rows: slice = rows, begin: int = begin) -> _Line:
            return _Line(line.slope, line.offset - line.slope * rows.start + begin, line.support)

        paper[side] = shifted(edge)
        profiles[side] = profile, edge
        deep[side] = view[rows, begin : begin + round((WIDEST_MM + 4) * px)], edge, shifted
        if step := _sharpest_step(profile, edge, px):
            hard_edge[side] = shifted(step)
        if inner and inner.support > 0.4 and abs(inner.slope - edge.slope) < 0.05:
            picture[side] = shifted(inner)

    signs = {"left": -1, "right": 1, "top": 1, "bottom": -1}
    opposite = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
    # A strip that starts inside the picture cannot tell us the colour of the paper.
    frame, unclear = {}, False
    if min(box.values()) > 0.3 * px:
        frame, unclear = _rectangle(deep, signs, opposite, (width, height), px)
    # A glint may suggest a narrow border. With only two clear sides,
    # a horizon or another straight line can suggest an unusually wide one.
    if cut_border and len(picture) >= 2:
        centres = {s: (height if s in ("left", "right") else width) / 2 for s in signs}
        outer = {s: line.at(centres[s]) for s, line in paper.items()}
        widths = {s: line.at(centres[s]) - outer[s] for s, line in frame.items()}
        thin = {
            s
            for s, w in widths.items()
            if 0 < w < SURE_BORDER_MM * px and widths[opposite[s]] > w + SURE_BORDER_MM * px
        }
        uneven = any(w > widths[opposite[s]] + UNEVEN_MM * px for s, w in widths.items())
        if min(outer.values()) > 0.3 * px and (not frame or thin or (len(picture) == 2 and uneven)):
            limits = {s: line for s, line in frame.items() if s not in thin}
            found, competing = _faint_rectangle(deep, signs, px, centres, picture, limits)
            if found:
                # Four separate measurements can still disagree on the rectangle.
                unclear = competing or (unclear and len(picture) == 4)
                frame = found
    if frame:
        picture = frame
    is_unsure = photo.is_open or (cut_border and unclear and (bool(frame) or len(picture) < 3))
    sides, inset = paper, 0.5
    borders = [picture[side].offset - paper[side].offset for side in picture]
    wide, limit = set(), UNEVEN_MM * px
    if not frame and len(picture) >= 2:
        usual = sorted(borders)[(len(borders) - 1) // 2]
        tints = [
            _tint(*deep[side][:2], RIM_MM * px, border - 0.5 * px)
            for side, border in zip(picture, borders, strict=True)
            if border < usual + limit
        ]
        for side in opposite:
            is_known = side in picture and picture[side].offset - paper[side].offset < usual + limit
            profile, edge, shifted = deep[side]
            if is_known:
                continue
            end, is_doubtful = _wide_border(profile, edge, usual, px)
            is_unsure |= is_doubtful and cut_border
            # A white picture nearly always has another tint than the paper.
            if end and tints:
                border = end.at(len(profile) / 2) - edge.at(len(profile) / 2)
                own = _tint(profile, edge, usual + px, border - px)
                if np.abs(own - np.median(tints, axis=0)).max() > SAME_TINT:
                    end = None
            if end:
                picture[side] = shifted(end)
                wide.add(side)
    borders = [picture[side].offset - paper[side].offset for side in picture if side not in wide]
    is_framed = len(picture) >= 3
    # Snow at an edge looks like the border. Two sides are enough if the others look like one too.
    if len(picture) == 2 and not wide and opposite[next(iter(picture))] not in picture:
        levels = [_level(*profiles[side], min(borders), px) for side in views]
        is_even = max(borders) - min(borders) < 0.8 * px and min(borders) > 1.5 * px
        is_framed = is_even and min(levels) > 0.55 and max(levels) - min(levels) < 0.06
    if is_framed and not frame:
        usual = min(borders)
        level = min(_level(*profiles[side], usual, px) for side in picture)
        for side in set(opposite) - set(picture):  # assume the border is even
            other = opposite[side]
            border = usual
            if other in picture and other not in wide:
                border = picture[other].offset - paper[other].offset
            if _level(*profiles[side], usual, px) < level - 0.1:  # but there is the picture
                border = 0
            picture[side] = _Line(paper[side].slope, paper[side].offset + border, 0)
        borders = {
            side: picture[side].offset - paper[side].offset for side in picture if side not in wide
        }
        usual = float(np.median(list(borders.values())))
        for side, border in borders.items():
            if cut_border and border > usual + limit:  # or it is a white sky
                picture[side] = replace(paper[side], offset=paper[side].offset + usual)
                is_unsure = True
    if is_framed:
        tilt_from = picture
        if cut_border:
            sides, inset = picture, 0.25
            if frame:
                # Trim the full transition on clear edges. Keep more of the picture
                # when the rectangle relies on a faint or only partly visible edge.
                clear = all(line.support >= STRONG_EDGE for line in frame.values())
                inset = 0.18 if clear else 0.14
    else:
        tilt_from = paper
        if cut_border:
            sides, inset = hard_edge, 0.3
            is_unsure |= len(picture) >= 2
            for side, line in hard_edge.items():
                middle_at = (height if side in ("left", "right") else width) / 2
                if not picture and unclear and line.at(middle_at) - box[side] > UNSEEN_MM * px:
                    sides[side] = _Line(0, box[side], 0)
            is_unsure |= len(hard_edge) < len(paper)
            for side in set(paper) - set(hard_edge):
                offset = paper[side].offset - UNSEEN_MM * px
                sides[side] = replace(paper[side], offset=offset)
    supported = [s for s in signs if tilt_from[s].support > 0.4] or list(signs)
    rest = float(
        np.median([signs[s] * math.degrees(math.atan(tilt_from[s].slope)) for s in supported])
    )

    edges = _turned(_corners(paper, width, height), tilt, middle) / px
    room = min(edges.min(), scan.width - edges[:, 0].max(), scan.height - edges[:, 1].max())
    is_whole = bool(has_lid_around and room > 0.3)
    corners = _turned(_corners(sides, width, height), -rest, middle) / px
    if not cut_border:
        x0, y0 = corners.min(axis=0)
        x1, y1 = corners.max(axis=0)
    else:
        # Both ends of each edge, positive towards the centre of the print.
        ends = np.array([corners[[0, 3], 0], corners[:2, 1], -corners[[1, 2], 0], -corners[2:, 1]])
        if (not is_framed or (not frame and unclear)) and np.ptp(ends, axis=1).max() > 0.5:
            # A partial shadow can tilt one edge. Use its middle, at most half a
            # millimetre from the outside end. Trim the transition at a hard
            # paper edge, but leave an inferred picture edge intact.
            limits = np.minimum(ends.mean(axis=1), ends.min(axis=1) + 0.5)
            if not is_framed:
                limits += 1 / px
            is_unsure = True
        else:
            limits = ends.max(axis=1) + inset
        # A horizon may have split the print in two. Look for an earlier
        # edge in the original preview, before other photos were masked out.
        if has_lid_around and max(box.values()) - min(box.values()) > 2 * UNEVEN_MM * px:
            original = _rotated(overview, -(tilt + rest))
            strips = (
                original,
                original.swapaxes(0, 1),
                original[:, ::-1],
                original[::-1].swapaxes(0, 1),
            )
            for i, side in enumerate(("left", "top", "right", "bottom")):
                if box[side] <= box[opposite[side]] + 2 * UNEVEN_MM * px:
                    continue
                view = strips[i]
                rows = slice(round(len(view) / 5), round(4 * len(view) / 5))
                edge = _sky_edge(view[rows], box[side], px)
                if edge is not None:
                    limits[i] = min(limits[i], edge - (0, 0, scan.width, scan.height)[i])
                    is_unsure = True
        x0, y0, x1, y1 = limits * (1, 1, -1, -1)
    x0, y0 = max(0.0, x0), max(0.0, y0)
    x1, y1 = min(scan.width, x1), min(scan.height, y1)
    if x1 - x0 < MIN_PHOTO_MM / 2 or y1 - y0 < MIN_PHOTO_MM / 2:
        return Geometry(-(tilt + rest), whole, is_whole=is_whole)
    crop = float(x0), float(y0), float(x1 - x0), float(y1 - y0)
    edges = _told(sides, paper, (width, height), px, bool(frame))
    return Geometry(-(tilt + rest), crop, bool(is_unsure), is_whole, edges)


# --- Several scans of the same photo ---------------------------------------------------


@dataclass(frozen=True)
class Alignment:
    """Maps positions on the first scan to positions on another scan, all in mm."""

    matrix: np.ndarray  # 2 x 3
    shift: np.ndarray  # remaining shift for every pixel of the first scan at ``dpi``
    dpi: tuple[float, float]

    @property
    def angle(self) -> float:
        """Clockwise rotation of the other scan against the first one."""
        return math.degrees(math.atan2(self.matrix[1, 0], self.matrix[0, 0]))

    def __call__(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        across, down = (dpi / MM_PER_INCH for dpi in self.dpi)
        shift = cv2.remap(
            self.shift,
            (x * across - 0.5).astype(np.float32),
            (y * down - 0.5).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        m = self.matrix
        return (
            m[0, 0] * x + m[0, 1] * y + m[0, 2] + shift[..., 0],
            m[1, 0] * x + m[1, 1] * y + m[1, 2] + shift[..., 1],
        )


def _features(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Places and descriptions of the most distinct points, in strips like the flow."""
    gray = np.clip(image * 255, 0, 255).astype(np.uint8)
    gray = cv2.createCLAHE(3, (8, 8)).apply(gray)
    rows = max(FEATURE_OVERLAP, FEATURE_PIXELS // gray.shape[1])
    places, strengths, descriptions = [], [], []
    for y0 in range(0, len(gray), rows):
        top = max(0, y0 - FEATURE_OVERLAP)
        strip = gray[top : y0 + rows + FEATURE_OVERLAP]
        points, described = cv2.SIFT_create().detectAndCompute(strip, None)
        own = [n for n, point in enumerate(points) if y0 <= point.pt[1] + top < y0 + rows]
        if own:
            places += [(points[n].pt[0], points[n].pt[1] + top) for n in own]
            strengths += [points[n].response for n in own]
            descriptions.append(described[own])
    if not places:
        return np.empty((0, 2)), None
    best = np.argsort(strengths)[::-1][:FEATURES]
    return np.array(places)[best], np.concatenate(descriptions)[best]


def _gray(scan: Scan, dpi: int) -> np.ndarray:
    """Like the brightness of the overview, but in strips because it needs much memory."""
    size = round(scan.width / MM_PER_INCH * dpi), round(scan.height / MM_PER_INCH * dpi)
    small = Scan(images.resize(scan.image, *size), (dpi, dpi), scan.left, scan.top)
    small.light = scan.light
    if scan.streaks is not None:
        small.streaks = images.resize(scan.streaks[None], size[0], 1)[0]
    gray = np.empty(small.image.shape[:2], np.float32)
    for y0 in range(0, len(gray), TILE):
        y1 = min(len(gray), y0 + TILE)
        linear = images.apply_matrix(small.linear(0, size[0], y0, y1), scan.matrix)
        gray[y0:y1] = images.to_float(images.encode(linear)).mean(axis=2)
    return gray


def _flow(first: np.ndarray, other: np.ndarray) -> np.ndarray:
    """The remaining shift for every pixel, in strips because it needs much memory."""
    height = len(first)
    flow = np.empty((*first.shape, 2), np.float32)
    for y0 in range(0, height, FLOW_ROWS):
        y1 = min(height, y0 + FLOW_ROWS)
        top, bottom = max(0, y0 - FLOW_OVERLAP), min(height, y1 + FLOW_OVERLAP)
        strips = first[top:bottom], other[top:bottom]
        part = cv2.calcOpticalFlowFarneback(*strips, None, 0.5, 3, 61, 4, 7, 1.5, 0)
        flow[y0:y1] = part[y0 - top : y1 - top]
    return flow


def align(first: Scan, other: Scan) -> Alignment:
    """Find out how ``other`` lies compared to ``first``, whatever its rotation."""
    points_a, features_a = _features(_gray(first, ANALYSIS_DPI))
    points_b, features_b = _features(_gray(other, ANALYSIS_DPI))
    if features_a is None or features_b is None:
        raise NoMatchError("no features")
    pairs = cv2.BFMatcher().knnMatch(features_a, features_b, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 25:
        raise NoMatchError(f"{len(good)} matches")
    to_mm = MM_PER_INCH / ANALYSIS_DPI
    source = points_a[[m.queryIdx for m in good]] + 0.5
    target = points_b[[m.trainIdx for m in good]] + 0.5
    matrix, inliers = cv2.estimateAffine2D(
        source * to_mm, target * to_mm, ransacReprojThreshold=0.15
    )
    scale = 0 if matrix is None else math.sqrt(abs(np.linalg.det(matrix[:, :2])))
    is_same_size = abs(scale - 1) <= 0.03 or not (first.has_size and other.has_size)
    if inliers is None or inliers.sum() < 25 or not is_same_size:
        raise NoMatchError("different photo")

    # The carriage does not move perfectly evenly, so follow the remaining shift.
    a, b = (_gray(scan, ALIGN_DPI) for scan in (first, other))
    px = ALIGN_DPI / MM_PER_INCH
    to_other = np.vstack([matrix, [0, 0, 1]])
    pixels = np.diag([px, px, 1]) @ to_other @ np.diag([1 / px, 1 / px, 1])
    warped = cv2.warpAffine(
        b,
        pixels[:2],
        (a.shape[1], a.shape[0]),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    as_bytes = [np.clip(_blur(i, 1.2) * 255, 0, 255).astype(np.uint8) for i in (a, warped)]
    del a, b, warped
    flow = _blur(np.clip(_flow(*as_bytes), -0.5 * px, 0.5 * px), 1.5 * px)
    height, width = flow.shape[:2]
    size = round(width * SHIFT_DPI / ALIGN_DPI), round(height * SHIFT_DPI / ALIGN_DPI)
    flow = cv2.resize(flow, size, interpolation=cv2.INTER_AREA)
    shift = (flow / np.float32(px)) @ matrix[:, :2].T.astype(np.float32)
    dpi = size[0] / width * ALIGN_DPI, size[1] / height * ALIGN_DPI
    return Alignment(matrix, shift.astype(np.float32), dpi)


def similarity(first: Scan, other: Scan, alignment: Alignment) -> float:
    """Share of the first picture that looks the same in the other scan, from 0 to 1.

    Two pictures taken one after the other match in the background, but not where something
    has moved, so the picture is compared in small blocks.
    """
    px = COMPARE_DPI / MM_PER_INCH
    a, b = (
        scan.overview(COMPARE_DPI, true_colors=True).mean(axis=2).astype(np.float32)
        for scan in (first, other)
    )
    y, x = (np.mgrid[: a.shape[0], : a.shape[1]].astype(np.float32) + 0.5) / px
    u, v = (position * px - 0.5 for position in alignment(x, y))
    b = cv2.remap(b, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderValue=-1)

    size = round(BLOCK_MM * px)
    rows, columns = a.shape[0] // size, a.shape[1] // size

    def blocks(image: np.ndarray) -> np.ndarray:
        image = image[: rows * size, : columns * size]
        image = image.reshape(rows, size, columns, size).swapaxes(1, 2).reshape(-1, size * size)
        return image - image.mean(axis=1, keepdims=True)

    a, b = blocks(_blur(a, 1)), blocks(_blur(b, 1))
    contrast = a.std(axis=1)
    visible = contrast > MIN_CONTRAST
    if visible.sum() < MIN_BLOCKS:
        return 0.0
    correlation = (a * b).mean(axis=1) / np.maximum(contrast * b.std(axis=1), 1e-6)
    return float((correlation[visible] > 0.8).mean())


def move_geometry(geometry: Geometry, first: Scan, other: Scan, alignment: Alignment) -> Geometry:
    """Express the geometry of ``first`` for ``other``, so that the same area is cut out."""
    left, top, width, height = geometry.crop
    centre = np.array([first.width / 2, first.height / 2])
    middle = np.array([[left + width / 2, top + height / 2]])
    if not (first.has_size and other.has_size):  # the same photo has other sides in the other one
        size = math.sqrt(abs(np.linalg.det(alignment.matrix[:, :2])))
        width, height = width * size, height * size
    x, y = _turned(middle, -geometry.angle, centre)[0]
    x, y = (float(v[0, 0]) for v in alignment(np.array([[x]]), np.array([[y]])))
    angle = geometry.angle - alignment.angle
    centre = np.array([other.width / 2, other.height / 2])
    x, y = _turned(np.array([[x, y]]), angle, centre)[0]
    return Geometry(angle, (float(x - width / 2), float(y - height / 2), width, height))


def normalised(geometry: Geometry, scan: Scan) -> tuple[Geometry, int]:
    """Same picture with an angle of at most 45 degrees and the quarter turns left over."""
    quarters = round(geometry.angle / 90) * 90
    left, top, width, height = geometry.crop
    centre = np.array([scan.width / 2, scan.height / 2])
    x, y = _turned(np.array([[left + width / 2, top + height / 2]]), -quarters, centre)[0]
    if quarters % 180:
        width, height = height, width
    crop = (float(x - width / 2), float(y - height / 2), width, height)
    return Geometry(geometry.angle - quarters, crop), quarters


def shrunk(scan: Scan) -> Scan:
    """A small version, enough to compare it with others and to find out how it lies."""
    dpi = tuple(min(ALIGN_DPI, own) for own in scan.dpi)
    size = round(scan.width / MM_PER_INCH * dpi[0]), round(scan.height / MM_PER_INCH * dpi[1])
    small = replace(scan, image=images.resize(scan.image, *size), dpi=dpi)
    if scan.streaks is not None:
        small.streaks = images.resize(scan.streaks[None], size[0], 1)[0]
    return small


_cores = threading.local()


@contextlib.contextmanager
def on_cores(count: Callable[[], int]) -> Iterator[None]:
    """What this thread calculates is done on so many processors at once, which is asked again and
    again. Without this it is a single one. The result is always the same."""
    _cores.count = count
    try:
        yield
    finally:
        del _cores.count


def _for_all(work: Callable[[int, int], None], places: Iterable[tuple[int, int]]) -> None:
    """Each of the ``places`` is a part of a picture that depends on no other one."""
    count, left = getattr(_cores, "count", None), list(places)
    if not count:
        for place in left:
            work(*place)
        return
    with ThreadPoolExecutor(thread_name_prefix="part") as pool:  # with the priority of this thread
        while left:
            number = max(1, count())
            now, left = left[:number], left[number:]
            list(pool.map(lambda place: work(*place), now))


def resample(
    scan: Scan,
    frame: tuple[float, float],
    geometry: Geometry,
    dpi: int,
    alignment: Alignment | None,
    matrix: np.ndarray | None,
) -> np.ndarray:
    """One scan on the grid of the master, as square roots of linear values in 16 bit.

    ``frame`` is the size in mm of the first scan, which the geometry belongs to.
    """
    left, top, width, height = geometry.crop
    out_w, out_h = (max(1, round(v / MM_PER_INCH * dpi)) for v in (width, height))
    result = np.empty((out_h, out_w, scan.channels), np.uint16)
    fine = max(1, round(max(scan.dpi) / dpi))  # keep the detail of the finer direction
    step = MM_PER_INCH / (dpi * fine)
    a = math.radians(-geometry.angle)
    cos, sin = math.cos(a), math.sin(a)

    def fill(y0: int, x0: int) -> None:
        y1, x1 = min(out_h, y0 + TILE), min(out_w, x0 + TILE)
        u, v = np.meshgrid(
            left + (np.arange(x0 * fine, x1 * fine) + 0.5) * step - frame[0] / 2,
            top + (np.arange(y0 * fine, y1 * fine) + 0.5) * step - frame[1] / 2,
        )
        x = cos * u - sin * v + frame[0] / 2
        y = sin * u + cos * v + frame[1] / 2
        if alignment:
            x, y = alignment(x, y)
        x = x / MM_PER_INCH * scan.dpi[0] - 0.5
        y = y / MM_PER_INCH * scan.dpi[1] - 0.5
        limits_x = np.clip([x.min() - 5, x.max() + 6], 0, scan.image.shape[1]).astype(int)
        limits_y = np.clip([y.min() - 5, y.max() + 6], 0, scan.image.shape[0]).astype(int)
        if limits_x[1] - limits_x[0] < 2 or limits_y[1] - limits_y[0] < 2:
            result[y0:y1, x0:x1] = 65535
            return
        part = scan.linear(*limits_x, *limits_y)
        tile = cv2.remap(
            part,
            (x - limits_x[0]).astype(np.float32),
            (y - limits_y[0]).astype(np.float32),
            cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REPLICATE,
        )
        tile = images.apply_matrix(images.resize(tile, x1 - x0, y1 - y0), matrix)
        result[y0:y1, x0:x1] = np.sqrt(np.clip(tile, 0, 1)) * 65535 + 0.5

    _for_all(fill, [(y0, x0) for y0 in range(0, out_h, TILE) for x0 in range(0, out_w, TILE)])
    return result


def combine(layers: list[np.ndarray], dpi: int, matrix: np.ndarray | None) -> np.ndarray:
    """Average the layers and leave out scratches and dust that only some of them show.

    Returns 16-bit sRGB samples.
    """
    height, width = layers[0].shape[:2]
    nearby = 0.4 * dpi / MM_PER_INCH  # larger than dust, smaller than most of the picture
    overlap = round(8 * nearby) if len(layers) > 1 else 0
    result = np.empty_like(layers[0])

    def fill(y0: int, x0: int) -> None:
        y1, x1 = min(height, y0 + TILE), min(width, x0 + WIDE_TILE)
        top, left = max(0, y0 - overlap), max(0, x0 - overlap)
        area = slice(top, min(height, y1 + overlap)), slice(left, min(width, x1 + overlap))
        parts = [layer[area].astype(np.float32) / 65535 for layer in layers]
        mixed = _without_dust(parts, dpi, nearby) if len(parts) > 1 else parts[0]
        linear = np.clip(mixed[y0 - top : y1 - top, x0 - left : x1 - left], 0, 1) ** 2
        result[y0:y1, x0:x1] = images.encode(images.apply_matrix(linear, matrix))

    _for_all(fill, [(y0, x0) for y0 in range(0, height, TILE) for x0 in range(0, width, WIDE_TILE)])
    return result


def _without_dust(parts: list[np.ndarray], dpi: int, nearby: float) -> np.ndarray:
    gray = [_blur(part.mean(axis=2), 0.6 * dpi / 1200 + 0.2) for part in parts]
    # Bring all layers to the local brightness of the first one.
    for index in range(1, len(parts)):
        offset = _blur(gray[index] - gray[0], 2.5 * nearby)
        parts[index] = parts[index] - offset[..., None]
        gray[index] = gray[index] - offset
    stack = np.stack(gray)
    if len(parts) == 2:
        # Keep the value that fits its surroundings better.
        around = _blur(stack.mean(axis=0), nearby)
        distance = np.abs(stack - around)
        reference = np.where(distance[0] <= distance[1], stack[0], stack[1])
    else:
        reference = np.median(stack, axis=0)
    off = np.abs(stack - reference)
    noise = 1.4826 * np.median(np.abs(stack[1:] - stack[0])) + 1e-6
    weights = 1 - np.clip((off - 2 * noise) / (2 * noise), 0, 1)
    total = np.maximum(weights.sum(axis=0), 1e-6)
    return sum(w[..., None] * p for w, p in zip(weights, parts, strict=True)) / total[..., None]


@dataclass(frozen=True)
class Plan:
    """What all scans of a photo have to know about each other before they are combined."""

    dpi: int
    channels: int
    # The colours come last, so that nothing is cut off before. Only if the scans need different
    # matrices, for example because one of them is grey, each has to get its own before.
    matrix: np.ndarray | None  # for the end
    is_shared: bool


def plan(scans: list[tuple[tuple[int, int], int, np.ndarray | None]]) -> Plan:
    """``scans`` holds the resolution, the number of channels and the matrix of each."""
    matrix = scans[0][2]
    is_shared = all(np.array_equal(other, matrix) for *_, other in scans)
    return Plan(
        max(min(dpi) for dpi, *_ in scans),
        min(channels for _, channels, _ in scans),
        matrix if is_shared else None,
        is_shared,
    )


def make_layer(
    scan: Scan,
    frame: tuple[float, float],
    geometry: Geometry,
    alignment: Alignment | None,
    common: Plan,
) -> np.ndarray:
    matrix = None if common.is_shared else scan.matrix
    layer = resample(scan, frame, geometry, common.dpi, alignment, matrix)
    if layer.shape[2] > common.channels:
        layer = layer.mean(axis=2, keepdims=True).astype(np.uint16)
    return layer


def build_master(
    scans: list[Scan], alignments: list[Alignment | None], geometry: Geometry
) -> tuple[np.ndarray, int]:
    """Combine scans of one photo, returns 16-bit sRGB samples and the resolution."""
    common = plan([(scan.dpi, scan.channels, scan.matrix) for scan in scans])
    frame = scans[0].width, scans[0].height
    layers = [
        make_layer(scan, frame, geometry, alignment, common)
        for scan, alignment in zip(scans, alignments, strict=True)
    ]
    return combine(layers, common.dpi, common.matrix), common.dpi
