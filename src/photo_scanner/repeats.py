"""Tells whether a photo on the glass was scanned before, lying the same way.

Another scan helps only if the photo was turned. This runs between the search and the scan, while
the carriage moves back, so it compares only small pictures that are there already. If there is any
doubt, the photo is a new one: two pictures of a series may only differ in a hand.
"""

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np

from photo_scanner.images import MM_PER_INCH

log = logging.getLogger(__name__)

DPI = 100  # of the pictures that are compared
SAME_ANGLE = 30  # degrees up to which a photo lies the same way
FEATURES = 1500
MATCHES = 15  # that fit together at least
SAME_SIZE = 0.02  # difference in size, another print of the same picture may be larger
AROUND_MM = 1  # that the photo may be larger than what was scanned
MOVED_PX = 1.2  # that a line may be moved
SLOWLY_MM = 8  # in which this changes
LIGHT_MM = 10  # in which the light changes
BLUR_PX = 1.0
INEXACT_PX = 0.3  # that a place may still be moved then
DIFFERENT = 0.04  # in brightness, more than between two scans of the same photo
OTHER_LIGHT = 0.1  # the same in a larger area


@dataclass(frozen=True)
class Look:
    """A small grey picture, with values from 0 to 1, and its most distinct points."""

    image: np.ndarray
    points: np.ndarray
    features: np.ndarray | None


def look(image: np.ndarray, size_mm: tuple[float, float]) -> Look:
    """``image`` has 8 bits or values from 0 to 1, and ``size_mm`` is its width and height."""
    gray = image.astype(np.float32)
    if image.dtype == np.uint8:
        gray /= 255
    if gray.ndim == 3:
        gray = gray.mean(axis=2)
    size = tuple(max(8, round(mm / MM_PER_INCH * DPI)) for mm in size_mm)
    if size != gray.shape[::-1]:
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    bits = np.clip(gray * 255, 0, 255).astype(np.uint8)
    bits = cv2.createCLAHE(3, (4, 4)).apply(bits)
    points, features = cv2.SIFT_create(FEATURES).detectAndCompute(bits, None)
    return Look(gray, np.float32([point.pt for point in points]).reshape(-1, 2), features)


def _placed(new: Look, old: Look, corners: np.ndarray) -> np.ndarray | None:
    """The matrix from the new picture to the old one if both lie the same way."""
    if new.features is None or old.features is None or len(old.features) < 2:
        return None
    inside = [cv2.pointPolygonTest(corners, tuple(map(float, xy)), False) > 0 for xy in new.points]
    points, features = new.points[inside], new.features[inside]
    if len(points) < MATCHES:
        return None
    pairs = cv2.BFMatcher().knnMatch(features, old.features, k=2)
    good = [one for one, other in pairs if one.distance < 0.75 * other.distance]
    if len(good) < MATCHES:
        return None
    source = points[[match.queryIdx for match in good]]
    target = old.points[[match.trainIdx for match in good]]
    matrix, inliers = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=1.5)
    if matrix is None or inliers.sum() < MATCHES:
        return None
    angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    size = math.hypot(matrix[0, 0], matrix[1, 0])
    return matrix if abs(angle) <= SAME_ANGLE and abs(size - 1) < SAME_SIZE else None


def _fitted(new: np.ndarray, old: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The old picture moved so that it lies exactly on the new one."""
    height, width = new.shape
    size = width, height
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    ends = cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5
    matrix = np.eye(2, 3, dtype=np.float32)
    _, matrix = cv2.findTransformECC(new, old, matrix, cv2.MOTION_AFFINE, ends, mask, 5)

    # The carriage does not move evenly, so whole lines may be moved a little. If this were
    # different within a line, it would follow somebody who has moved in the picture.
    edges = [cv2.Sobel(new, cv2.CV_32F, *axis, scale=1 / 8) for axis in ((1, 0), (0, 1))]
    spread = SLOWLY_MM * DPI / MM_PER_INCH
    y, x = np.mgrid[:height, :width].astype(np.float32)
    shifts = np.zeros((2, height, 1), np.float32)
    placed = cv2.warpAffine(old, matrix, size, flags=flags, borderMode=cv2.BORDER_REPLICATE)
    moved = placed
    for _ in range(3):
        rest = np.clip(new - moved, -0.2, 0.2) * mask
        for axis, edge in enumerate(edges):
            step, weight = (
                _along(lines.sum(axis=1, keepdims=True), spread)
                for lines in (rest * edge, edge * edge * mask)
            )
            shifts[axis] = np.clip(shifts[axis] - step / (weight + 1e-4), -MOVED_PX, MOVED_PX)
        moved = cv2.remap(
            placed, x - shifts[0], y - shifts[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
    return moved


def _along(lines: np.ndarray, spread: float) -> np.ndarray:
    """One value for every line, evened out with those of the lines beside it."""
    size = round(6 * spread) | 1
    kernel = cv2.getGaussianKernel(size, spread, cv2.CV_32F)
    return cv2.filter2D(lines, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def _spots(new: np.ndarray, old: np.ndarray, mask: np.ndarray) -> list[float]:
    """The sizes in mm² of all places where two pictures that lie on each other are different."""
    px = DPI / MM_PER_INCH
    new, old = (cv2.GaussianBlur(one, (0, 0), BLUR_PX) for one in (new, old))
    old = _fitted(new, old, mask)

    # The light is not the same everywhere on the glass.
    def mean(image: np.ndarray) -> np.ndarray:
        size = (round(LIGHT_MM * px),) * 2
        return cv2.boxFilter(image, -1, size, borderType=cv2.BORDER_REFLECT)

    level, other = mean(new), mean(old)
    spread, together = mean(old * old) - other * other, mean(new * old) - level * other
    gain = np.clip((together + 1e-3) / (spread + 1e-3), 0.8, 1.25)
    difference = np.abs(new - level - gain * (old - other))
    edge = np.hypot(cv2.Sobel(new, cv2.CV_32F, 1, 0), cv2.Sobel(new, cv2.CV_32F, 0, 1)) / 8
    is_other = (difference - INEXACT_PX * edge > DIFFERENT) | (np.abs(level - other) > OTHER_LIGHT)
    is_other = (is_other & (mask > 0)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(is_other)
    return sorted((stats[1:, cv2.CC_STAT_AREA] / px**2).tolist(), reverse=True)


def spots(new: Look, corners: np.ndarray, old: Look) -> list[float] | None:
    """Where a photo looks different in a scan, see _spots. None if it does not lie there this way.

    ``corners`` are those of the photo in the new picture, in mm.
    """
    px = DPI / MM_PER_INCH
    corners = np.float32(corners) * px
    matrix = _placed(new, old, corners)
    if matrix is None:
        return None
    height, width = old.image.shape
    placed = cv2.transform(corners[None], matrix)[0]
    room = AROUND_MM * px
    if placed.min() < -room or (placed.max(axis=0) > np.float32([width, height]) + room).any():
        return None  # there is more on the glass than in the scan
    left, top = np.maximum(np.floor(corners.min(axis=0)).astype(int), 0)
    right, bottom = np.ceil(corners.max(axis=0)).astype(int)
    part = new.image[top:bottom, left:right]
    shift = matrix.copy()
    shift[:, 2] += matrix[:, :2] @ (left, top)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    there = cv2.warpAffine(
        old.image, shift, part.shape[::-1], flags=flags, borderMode=cv2.BORDER_REPLICATE
    )
    mask = np.zeros(part.shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(corners - (left, top)).astype(np.int32)], 1)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=round(px))  # not the shadow
    level = [np.median(one[mask > 0]) for one in (part, there)]
    return _spots(part, there * (level[0] / max(level[1], 1e-3)), mask)


def is_same(new: Look, corners: np.ndarray, old: Look) -> bool | None:
    """Whether a photo was scanned lying this way. The smallest difference is enough for a no. None
    if there is nothing to compare, it may still be the same photo then."""
    found = spots(new, corners, old)
    if found:
        log.info("a similar photo is different at %s places, %.1f mm²", len(found), sum(found))
    return None if found is None else not found
