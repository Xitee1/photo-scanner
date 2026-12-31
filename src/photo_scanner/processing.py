"""Finds photos on the glass and turns one or more scans into a master image."""

import math
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from scipy import ndimage

from photo_scanner import images
from photo_scanner.images import MM_PER_INCH
from photo_scanner.scanner import Area

ANALYSIS_DPI = 300
ALIGN_DPI = 600
COMPARE_DPI = 150
BLOCK_MM = 4  # parts of a photo that are compared
MIN_CONTRAST = 0.015  # below, a block is too plain to be compared
MIN_BLOCKS = 15
SAME_PHOTO = 0.9  # similarity from which two scans show the same photo
TILE = 768
FLOW_ROWS, FLOW_OVERLAP = 900, 300
WIDE_TILE = 1536  # to combine scans, they overlap here
MIN_PHOTO_MM = 15
LINE_WIDTH_MM = 8  # structures narrower than this count as streaks
SHEET_EDGE_MM = 5  # of the white sheet, not used to look for streaks


class NoMatchError(ValueError):
    """A scan does not show the same photo as the first scan."""


def _odd(value: float) -> int:
    return max(1, round(value)) | 1


def _kernel(size: float) -> np.ndarray:
    return np.ones((_odd(size), _odd(size)), np.uint8)


def _blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma)


# --- Photos on the glass ---------------------------------------------------------------


def photo_mask(image: np.ndarray, dpi: float) -> np.ndarray:
    """Mark everything that differs from the white lid, including shadows.

    ``image`` holds display values from 0 to 1.
    """
    px = dpi / MM_PER_INCH
    edge = max(2, round(1.5 * px))
    frame = np.concatenate(
        [
            image[edge : 2 * edge].reshape(-1, image.shape[2]),
            image[-2 * edge : -edge].reshape(-1, image.shape[2]),
        ]
    )
    lid = np.median(frame, axis=0)
    # Streaks run along the columns, so every column gets its own lid colour.
    # The limit is above the strongest streaks and below the cream tone of old paper.
    is_lid = np.abs(image - lid).max(axis=2) < 0.035
    columns = np.broadcast_to(lid, (image.shape[1], image.shape[2])).copy()
    enough = is_lid.sum(axis=0) > 1.5 * px
    if enough.any():
        masked = np.where(is_lid[..., None], image, np.nan)[:, enough]
        columns[enough] = np.nanmedian(masked, axis=0)
    difference = image - columns
    mask = np.abs(difference).max(axis=2) > 0.05
    if image.shape[2] == 3:
        tint = np.abs(difference - difference.mean(axis=2, keepdims=True)).max(axis=2)
        mask |= _blur(tint, max(0.5, 0.15 * px)) > 0.012
    mask = mask.astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _kernel(0.8 * px))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _kernel(3 * px))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    for contour in contours:
        (_, (width, height), _) = cv2.minAreaRect(contour)
        if min(width, height) > MIN_PHOTO_MM * px:
            cv2.drawContours(filled, [contour], -1, 1, cv2.FILLED)
    return filled


def find_photos(preview: np.ndarray, dpi: float) -> list[Area]:
    """Photos on a scan of the whole glass, from left to right."""
    px = dpi / MM_PER_INCH
    trim = round(1.5 * px)  # the edges of the glass are dark
    inner = preview[trim:-trim, trim:-trim]
    contours, _ = cv2.findContours(
        photo_mask(inner, dpi), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    boxes = [cv2.boundingRect(contour) for contour in contours]
    return sorted(
        (Area((x + trim) / px, (y + trim) / px, w / px, h / px) for x, y, w, h in boxes),
        key=lambda area: (area.left, area.top),
    )


def passes(photos: list[Area]) -> list[list[Area]]:
    """Group photos that lie next to each other, one group is one pass of the carriage."""
    groups: list[list[Area]] = []
    for photo in sorted(photos, key=lambda area: area.top):
        if groups and photo.top < max(other.bottom for other in groups[-1]):
            groups[-1].append(photo)
        else:
            groups.append([photo])
    return groups


# --- Streaks ---------------------------------------------------------------------------


def _columns(rows: np.ndarray, dpi: float) -> np.ndarray:
    """Linear values of every column compared to its surroundings, 1 without streaks."""
    profile = np.median(rows, axis=0)
    size = _odd(LINE_WIDTH_MM * dpi / MM_PER_INCH)
    smooth = ndimage.median_filter(profile, size=(size, 1), mode="nearest")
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
        scan. They change from scan to scan, so they are measured in the scan itself.
        """
        self.streaks = None
        mask = photo_mask(self.overview(ANALYSIS_DPI), ANALYSIS_DPI)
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
        total, weight = 0.0, 0
        for band in bands:
            if len(band) < 0.5 * self.dpi[1] / MM_PER_INCH:
                continue
            step = max(1, len(band) // 400)
            total = total + len(band) * _columns(images.decode(band[::step]), self.dpi[0])
            weight += len(band)
        if weight:
            self.streaks = np.clip(total / weight, 0.8, 1.25).astype(np.float32)


# --- Edges of the photo ----------------------------------------------------------------


@dataclass(frozen=True)
class Geometry:
    """How to straighten and crop a scan.

    ``angle`` is the clockwise rotation in degrees around the centre of the scan. ``crop``
    is (left, top, width, height) in mm on the straightened scan, which keeps its size.
    """

    angle: float
    crop: tuple[float, float, float, float]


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


def _sharpest_step(profile: np.ndarray, line: _Line, px: float) -> _Line:
    """Move ``line`` from the soft beginning of the shadow to the hard edge of the photo."""
    rows = np.arange(len(profile))
    offsets = np.arange(round(-0.5 * px), round(2.5 * px))
    columns = np.rint(line.at(rows))[:, None] + offsets
    columns = np.clip(columns, 0, profile.shape[1] - 1).astype(int)
    mean = profile[rows[:, None], columns].mean(axis=0)
    steps = np.abs(np.gradient(ndimage.gaussian_filter1d(mean, 1, axis=0), axis=0)).sum(axis=1)
    return _Line(line.slope, line.offset + float(offsets[steps.argmax()]), line.support)


def _picture_edge(profile: np.ndarray, paper: _Line, px: float) -> np.ndarray:
    """End of the white border for every row, NaN where there is none."""
    brightness = profile.mean(axis=2)
    result = np.full(len(profile), np.nan)
    for row in range(len(profile)):
        start = max(0, round(paper.at(row) + 0.4 * px))
        line = brightness[row, start:]
        if len(line) < 3 * px:
            continue
        level = np.median(line[round(0.4 * px) : round(1.8 * px)])
        if level < 0.55:
            continue
        same = np.concatenate([[False], np.abs(line - level) < 0.06, [False]])
        changes = np.flatnonzero(same[1:] != same[:-1])
        begins, ends = changes[::2], changes[1::2]
        if not len(begins):
            continue
        longest = int((ends - begins).argmax())
        end = ends[longest]
        if ends[longest] - begins[longest] > 0.8 * px and end < len(line) - 2:
            result[row] = start + end
    return result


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


def find_geometry(scan: Scan, cut_border: bool) -> Geometry:
    """Straighten a photo and find its edges.

    With ``cut_border`` the white border of the print is cut off as well.
    """
    image = scan.overview(ANALYSIS_DPI)
    px = ANALYSIS_DPI / MM_PER_INCH
    height, width = image.shape[:2]
    whole = (0.0, 0.0, scan.width, scan.height)
    contours, _ = cv2.findContours(
        photo_mask(image, ANALYSIS_DPI), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return Geometry(0.0, whole)
    contour = max(contours, key=cv2.contourArea)
    centre, (box_w, box_h), tilt = cv2.minAreaRect(contour)
    if abs(tilt) > 45:  # OpenCV may call either side the width
        tilt, box_w, box_h = tilt - math.copysign(90, tilt), box_h, box_w
    middle = np.array([width / 2, height / 2])
    centre = _turned(np.array([centre]), -tilt, middle)[0]
    straight = _blur(_rotated(image, -tilt), 0.8).reshape(height, width, -1)
    lid = np.median(np.concatenate([straight[: round(px)], straight[-round(px) :]]), axis=(0, 1))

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
    hard_edge: dict[str, _Line] = {}
    picture: dict[str, _Line] = {}
    for side, view in views.items():
        along = box["top"] if side in ("left", "right") else box["left"]
        length = box_h if side in ("left", "right") else box_w
        rows = slice(round(along + 0.08 * length), round(along + 0.92 * length))
        begin = max(0, round(box[side] - px))
        profile = view[rows, begin : begin + round(16 * px)]
        position = np.arange(len(profile), dtype=float)
        edge = _fit_line(position, _paper_edge(profile, lid, px), 0.4 * px)
        edge = edge or _Line(0.0, box[side] - begin, 0.0)
        inner = _fit_line(position, _picture_edge(profile, edge, px), 0.3 * px)

        def shifted(line: _Line, rows: slice = rows, begin: int = begin) -> _Line:
            return _Line(line.slope, line.offset - line.slope * rows.start + begin, line.support)

        paper[side] = shifted(edge)
        hard_edge[side] = shifted(_sharpest_step(profile, edge, px))
        if inner and inner.support > 0.4 and abs(inner.slope - edge.slope) < 0.05:
            picture[side] = shifted(inner)

    sides, inset = paper, 0.5
    if len(picture) >= 3:
        opposite = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
        for side in set(opposite) - set(picture):  # assume the border is even
            other = opposite[side]
            border = picture[other].offset - paper[other].offset
            picture[side] = _Line(paper[side].slope, paper[side].offset + border, 0)
        tilt_from = picture
        if cut_border:
            sides, inset = picture, 0.25
    else:
        tilt_from = paper
        if cut_border:
            sides = hard_edge
    signs = {"left": -1, "right": 1, "top": 1, "bottom": -1}
    supported = [s for s in signs if tilt_from[s].support > 0.4] or list(signs)
    rest = float(
        np.median([signs[s] * math.degrees(math.atan(tilt_from[s].slope)) for s in supported])
    )

    corners = _turned(_corners(sides, width, height), -rest, middle) / px
    if not cut_border:
        x0, y0 = corners.min(axis=0)
        x1, y1 = corners.max(axis=0)
    else:
        x0 = max(corners[0, 0], corners[3, 0]) + inset
        x1 = min(corners[1, 0], corners[2, 0]) - inset
        y0 = max(corners[0, 1], corners[1, 1]) + inset
        y1 = min(corners[2, 1], corners[3, 1]) - inset
    x0, y0 = max(0.0, x0), max(0.0, y0)
    x1, y1 = min(scan.width, x1), min(scan.height, y1)
    if x1 - x0 < MIN_PHOTO_MM / 2 or y1 - y0 < MIN_PHOTO_MM / 2:
        return Geometry(-(tilt + rest), whole)
    return Geometry(-(tilt + rest), (float(x0), float(y0), float(x1 - x0), float(y1 - y0)))


# --- Several scans of the same photo ---------------------------------------------------


@dataclass(frozen=True)
class Alignment:
    """Maps positions on the first scan to positions on another scan, all in mm."""

    matrix: np.ndarray  # 2 x 3
    shift: np.ndarray  # remaining shift for every pixel of the first scan at ALIGN_DPI

    @property
    def angle(self) -> float:
        """Clockwise rotation of the other scan against the first one."""
        return math.degrees(math.atan2(self.matrix[1, 0], self.matrix[0, 0]))

    def __call__(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scale = ALIGN_DPI / MM_PER_INCH
        shift = cv2.remap(
            self.shift,
            (x * scale - 0.5).astype(np.float32),
            (y * scale - 0.5).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        m = self.matrix
        return (
            m[0, 0] * x + m[0, 1] * y + m[0, 2] + shift[..., 0],
            m[1, 0] * x + m[1, 1] * y + m[1, 2] + shift[..., 1],
        )


def _features(image: np.ndarray) -> tuple:
    gray = np.clip(image.mean(axis=2) * 255, 0, 255).astype(np.uint8)
    return cv2.SIFT_create(6000).detectAndCompute(cv2.createCLAHE(3, (8, 8)).apply(gray), None)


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
    points_a, features_a = _features(first.overview(ANALYSIS_DPI, true_colors=True))
    points_b, features_b = _features(other.overview(ANALYSIS_DPI, true_colors=True))
    if features_a is None or features_b is None:
        raise NoMatchError("no features")
    pairs = cv2.BFMatcher().knnMatch(features_a, features_b, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 25:
        raise NoMatchError(f"{len(good)} matches")
    to_mm = MM_PER_INCH / ANALYSIS_DPI
    source = np.array([points_a[m.queryIdx].pt for m in good]) + 0.5
    target = np.array([points_b[m.trainIdx].pt for m in good]) + 0.5
    matrix, inliers = cv2.estimateAffine2D(
        source * to_mm, target * to_mm, ransacReprojThreshold=0.15
    )
    scale = 0 if matrix is None else math.sqrt(abs(np.linalg.det(matrix[:, :2])))
    if inliers is None or inliers.sum() < 25 or abs(scale - 1) > 0.03:
        raise NoMatchError("different photo")

    # The carriage does not move perfectly evenly, so follow the remaining shift.
    a, b = (scan.overview(ALIGN_DPI, true_colors=True).mean(axis=2) for scan in (first, other))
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
    shift = (flow / np.float32(px)) @ matrix[:, :2].T.astype(np.float32)
    return Alignment(matrix, shift.astype(np.float32))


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
    for y0 in range(0, out_h, TILE):
        for x0 in range(0, out_w, TILE):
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
                continue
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
    return result


def combine(layers: list[np.ndarray], dpi: int, matrix: np.ndarray | None) -> np.ndarray:
    """Average the layers and leave out scratches and dust that only some of them show.

    Returns 16-bit sRGB samples.
    """
    height, width = layers[0].shape[:2]
    nearby = 0.4 * dpi / MM_PER_INCH  # larger than dust, smaller than most of the picture
    overlap = round(8 * nearby) if len(layers) > 1 else 0
    result = np.empty_like(layers[0])
    for y0 in range(0, height, TILE):
        for x0 in range(0, width, WIDE_TILE):
            y1, x1 = min(height, y0 + TILE), min(width, x0 + WIDE_TILE)
            top, left = max(0, y0 - overlap), max(0, x0 - overlap)
            area = slice(top, min(height, y1 + overlap)), slice(left, min(width, x1 + overlap))
            parts = [layer[area].astype(np.float32) / 65535 for layer in layers]
            mixed = _without_dust(parts, dpi, nearby) if len(parts) > 1 else parts[0]
            linear = np.clip(mixed[y0 - top : y1 - top, x0 - left : x1 - left], 0, 1) ** 2
            result[y0:y1, x0:x1] = images.encode(images.apply_matrix(linear, matrix))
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
