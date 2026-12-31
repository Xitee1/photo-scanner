"""Finds photos on the white lid, also if they lie close together or touch."""

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace

import cv2
import numpy as np

from photo_scanner.images import MM_PER_INCH
from photo_scanner.scanner import Area

MIN_PHOTO_MM = 15
MARKED = 0.05  # difference from the lid from which something is part of a photo or its shadow
TINTED = 0.012  # difference between the colours, cream paper has more
# To look for the lid between two photos
GAP_DPI = 100
SHADED = 0.12  # how much darker the lid may be there
STEP = 0.05  # a larger change along the gap is the edge of a paper
ANGLES = np.arange(0, 180, 0.2)
SLIT, NOTCH = 0.6, 0.25  # share of the gap that is open if the photos touch at one end
COARSE = 5  # pixels between those that are looked at first
TRIES = 12  # lines that are looked at closely
TOUCHING_MM = 6  # that they touch at least then
SHADY_MM = 25  # at the edges of the glass, where the lid may be darker
LID_SHARE = 75  # of what lies along such an edge is darker than the lid at most, in percent
DARKEST_LID = 0.86  # at the edges of the glass, compared to the middle
LID_CHANGE = 0.08  # how much brighter it may be at the edges of the glass
LEVELS = 60  # of brightness that are told apart
UNEVEN_LID = 0.05  # how much its brightness may change around a photo
CROSSED = 0.12  # change along the edge of a scan if something goes across it
COVER_MM = 2  # pieces on the lid that are thinner are ignored when streaks are measured
MARGIN_MM = 2.5  # around a photo in its scan
LOST_MM = 2  # that an exact outline may be smaller
THIN_MM = 3  # thinner pieces of a photo are no photo of their own
# White parts of a photo may look like what lies under it
NEAR_MM = 2  # that an edge may be beside the place where it is looked for
PIECE_MM = 8  # in which it is looked for
FAINT_STEP = 0.006  # at the edge of white paper on the lid
SPOT_STEP = 0.06  # at the edge of a paper with its shadow, a spot on the lid begins slowly
NO_EDGES, SURE_EDGES = 0.05, 0.2  # share of an outline with such a step, in between is not certain
FAINT_SHADOW = 0.03  # how much darker a narrow gap may be than the paper beside it
WIDE_GAP_MM = 1.3  # wider than a fold
SAME_PAPER = 0.05  # difference in brightness along the white border of a print
FAINT_SPOT = 0.12  # difference from the lid up to which something may be a spot on it
BORDER_MM = 10  # of a print at most
CORNER_MM = 3  # that a photo may lack at a corner
LONGEST = 1.6  # sides of a photo, compared to the other ones
LARGEST_MM = 150  # if no side is known
# To propose a line between photos that were not told apart
TILT = 6  # degrees from the sides of the scan
SEEN_GAP = 0.8  # share of the line along which something is seen of it at least

Line = tuple[tuple[float, float], tuple[float, float]]  # two points, it has no end


@dataclass(frozen=True)
class _Lid:
    """How far a picture differs from the lid."""

    marked: np.ndarray  # parts of photos and their shadows
    light: np.ndarray  # brightness, 1 for the lid
    tint: np.ndarray


@dataclass(frozen=True)
class _Cut:
    """A straight line, ``normal`` points to one of its sides."""

    point: np.ndarray
    normal: np.ndarray

    def side(self, shape: tuple[int, ...]) -> np.ndarray:
        """True for the pixels on the side of the normal."""
        x, y = np.arange(shape[1]) - self.point[0], np.arange(shape[0]) - self.point[1]
        return x[None] * self.normal[0] + y[:, None] * self.normal[1] > 0


@dataclass(frozen=True)
class Shape:
    """A photo in a picture."""

    contour: np.ndarray
    is_unclear: bool  # may be several photos that lie too close together
    seen: np.ndarray | None = None  # if it is not sure where it ends, and more was added

    @property
    def is_open(self) -> bool:
        return self.seen is not None

    def mask(self, shape: tuple[int, ...]) -> np.ndarray:
        mask = np.zeros(shape[:2], np.uint8)
        return cv2.drawContours(mask, [self.contour], -1, 1, cv2.FILLED)


@dataclass(frozen=True)
class Print:
    """A photo on the glass, in mm."""

    area: Area
    corners: tuple[tuple[float, float], ...]
    is_unclear: bool
    sides: tuple[str, ...]  # of the glass that it reaches, more of it may lie outside


def _odd(value: float) -> int:
    return max(1, round(value)) | 1


def _kernel(size: float) -> np.ndarray:
    return np.ones((_odd(size), _odd(size)), np.uint8)


def is_lid(colours: np.ndarray) -> np.ndarray:
    """Which colours may be those of the lid, it is bright and neutral. An album page is not."""
    return (colours.min(axis=-1) > 0.7) & (np.ptp(colours, axis=-1) < 0.05)


def lid_colour(image: np.ndarray, dpi: float, *, is_shady: bool = False) -> np.ndarray:
    """The most frequent bright and neutral colour at the edges, where a photo may be close.

    If the lid may be darker at some of them, it is the brightest one that is frequent.
    """
    px = dpi / MM_PER_INCH
    near, far = max(1, round(0.7 * px)), max(2, round(1.5 * px))
    sides = [image[:near], image[-near:], image[:, :near], image[:, -near:]]
    sides += [image[far : 2 * far], image[-2 * far : -far]]
    edge = np.concatenate([side.reshape(-1, image.shape[2]) for side in sides])
    bright = edge[is_lid(edge)]
    if len(bright) < 0.02 * len(edge):
        return np.median(edge, axis=0)
    level = bright.mean(axis=1)
    counts, bins = np.histogram(level, bins=LEVELS, range=(0.7, 1.0))
    # Shadows and paper take part of the edge, but the lid is the same everywhere.
    counts = np.convolve(counts, [1, 1, 1], "same")
    best = int(counts.argmax())
    if is_shady:
        best = int(np.flatnonzero(counts > 0.1 * len(edge))[-1:].max(initial=best))
    return np.median(bright[np.abs(level - bins[best] - 0.0025) < 0.0075], axis=0)


def _inner_level(image: np.ndarray, dpi: float, lid: np.ndarray) -> float:
    """How bright the lid is a little away from the edges of the glass, ``lid`` is its colour."""
    begin, end = (round(mm / MM_PER_INCH * dpi) for mm in (SHADY_MM / 4, SHADY_MM))
    ring = image[begin:-begin, begin:-begin]
    sides = ring[: end - begin], ring[begin - end :], ring[:, : end - begin], ring[:, begin - end :]
    colours = np.concatenate([side.reshape(-1, image.shape[2]) for side in sides])[::7]
    level = colours.mean(axis=1)
    tint = np.abs(colours - level[:, None] - (lid - lid.mean())).max(axis=1)
    level = level[(tint < TINTED) & (np.abs(level - lid.mean()) < LID_CHANGE)]
    if len(level) < 0.05 * len(colours):
        return float(lid.mean())
    counts, bins = np.histogram(level, bins=LEVELS, range=(0.7, 1.0))
    best = int(np.convolve(counts, [1, 1, 1], "same").argmax())
    return float(bins[best : best + 2].mean())


def _evenly_lit(image: np.ndarray, dpi: float) -> np.ndarray:
    """The glass as if the lid was as bright at its edges as further inside.

    Along an edge there is always some lid, and it is brighter than nearly everything else.
    """
    lid = lid_colour(image, dpi, is_shady=True)
    if not is_lid(lid):
        return image
    lid = lid * _inner_level(image, dpi, lid) / lid.mean()
    light = (image.min(axis=2) / lid.min()).astype(np.float32)
    reach = round(SHADY_MM / MM_PER_INCH * dpi)
    level = np.ones(light.shape, np.float32)
    # The same for all sides: seen from the first one, the edge is at the left.
    for lit, own in (
        (light, level),
        (light[:, ::-1], level[:, ::-1]),
        (light.T, level.T),
        (light.T[:, ::-1], level.T[:, ::-1]),
    ):
        profile = np.percentile(lit[:, :reach], LID_SHARE, axis=0)
        if profile[: reach // SHADY_MM].mean() > 1:  # it shines there
            own[:, : len(profile)] *= np.minimum.accumulate(profile).clip(1, 1 + LID_CHANGE)
        else:
            profile = np.maximum.accumulate(profile).clip(DARKEST_LID, 1)
            own[:, : len(profile)] = np.minimum(own[:, : len(profile)], profile)
    return image / level[..., None]


def has_lid_around(scan: np.ndarray, dpi: float) -> bool:
    """Whether only the lid is seen along all edges of a scan.

    If a photo is cut off, its edges and its shadow go across them, also if it is as white.
    """
    lid, px = lid_colour(scan, dpi), dpi / MM_PER_INCH
    outer, apart = slice(round(0.1 * px), max(2, round(0.6 * px))), round(2 * px)
    if not is_lid(lid):
        return False
    for view in (scan, scan[:, ::-1], scan.swapaxes(0, 1), scan[::-1].swapaxes(0, 1)):
        line = np.median(view[:, outer], axis=1).astype(np.float32)
        line = cv2.GaussianBlur(line[:, None], (1, _odd(px)), 0).reshape(len(line), -1)
        change = np.abs(line[apart:] - line[:-apart]).max(initial=0)
        difference = np.median(line, axis=0) - lid
        level = float(difference.mean())
        is_same = np.abs(difference - level).max() < TINTED and abs(level) < 2 * UNEVEN_LID
        if change > CROSSED or not is_same:
            return False
    return True


def with_even_lid(scan: np.ndarray, dpi: float) -> np.ndarray:
    """The scan of a photo as if the lid had the same brightness all around the photo.

    A photo that is not flat holds the lid up at one side, and its shadow makes it darker there.
    """
    lid = lid_colour(scan, dpi)
    if not is_lid(lid):
        return scan
    px = dpi / MM_PER_INCH
    height, width = scan.shape[:2]
    outer = slice(round(0.2 * px), max(2, round(px)))  # as far away from the photo as possible
    x, y = (np.arange(size, dtype=np.float32) / px + 0.5 for size in (width, height))
    total, weights = 0.0, 0.0
    for view, away in (
        (scan, x),
        (scan[:, ::-1], x[::-1]),
        (scan.swapaxes(0, 1), y[:, None]),
        (scan[::-1].swapaxes(0, 1), y[::-1, None]),
    ):
        colour = np.median(view[:, outer], axis=(0, 1))
        ends = np.median(np.concatenate([view[outer, outer], view[-outer.stop :, outer]]))
        # The photo may reach this edge, but hardly ever at the corners.
        is_seen = is_lid(colour) and abs(colour.mean() - ends) < UNEVEN_LID
        level = float(colour.mean()) if is_seen else float(lid.mean())
        if abs(level - lid.mean()) > 2 * UNEVEN_LID:
            level = float(lid.mean())
        total, weights = total + level / away, weights + 1 / away
    return scan * (lid.mean() * weights / total)[..., None].astype(np.float32)


def _compare(image: np.ndarray, dpi: float) -> _Lid:
    """``image`` holds display values from 0 to 1."""
    px = dpi / MM_PER_INCH
    lid = lid_colour(image, dpi)
    # Streaks run along the columns, so every column gets its own lid colour.
    # The limit is above the strongest streaks and below the cream tone of old paper.
    is_lid = np.abs(image - lid).max(axis=2) < 0.035
    columns = np.broadcast_to(lid, (image.shape[1], image.shape[2])).copy()
    # White parts of a photo may look the same, so what lies above and below it comes first.
    margin = np.zeros((len(image), 1), bool)
    margin[: round(MARGIN_MM * px)] = margin[-round(MARGIN_MM * px) :] = True
    is_safe = (is_lid & margin).sum(axis=0) > 1.5 * px
    is_lid &= margin | ~is_safe
    enough = is_lid.sum(axis=0) > 1.5 * px
    if enough.any():
        masked = np.where(is_lid[..., None], image, np.nan)[:, enough]
        columns[enough] = np.nanmedian(masked, axis=0)
    difference = image - columns
    marked = np.abs(difference).max(axis=2) > MARKED
    tint = np.zeros(marked.shape, np.float32)
    if image.shape[2] == 3:
        tint = np.abs(difference - difference.mean(axis=2, keepdims=True)).max(axis=2)
        tint = cv2.GaussianBlur(tint.astype(np.float32), (0, 0), max(0.5, 0.15 * px))
        marked |= tint > TINTED
    marked = cv2.morphologyEx(marked.astype(np.uint8), cv2.MORPH_OPEN, _kernel(0.8 * px))
    return _Lid(marked, (image / columns).mean(axis=2).astype(np.float32), tint)


def _outlines(marked: np.ndarray, px: float) -> Iterator[np.ndarray]:
    """Bright parts of a photo do not differ from the lid, so small openings are closed."""
    closed = cv2.morphologyEx(marked, cv2.MORPH_CLOSE, _kernel(3 * px))
    contours = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    frames = [one for one in contours if _thickness(one) > MIN_PHOTO_MM * px and _is_frame(one)]
    if frames:  # the picture inside belongs to it
        for frame in frames:
            whole = _whole_photo(frame, contours)
            if _runs_around(frame, whole, px):
                cv2.drawContours(closed, [whole], -1, 1, cv2.FILLED)
            else:  # the shadows of several photos, and pictures that touch them
                filled = cv2.drawContours(np.zeros_like(closed), [frame], -1, 1, cv2.FILLED)
                pictures = cv2.morphologyEx(filled, cv2.MORPH_OPEN, _kernel(2 * THIN_MM * px))
                closed[filled > pictures] = 0
        contours = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    yield from contours


def _whole_photo(frame: np.ndarray, contours: list[np.ndarray]) -> np.ndarray:
    """A rectangle around the shadow at two edges and the picture, which lies the same way."""
    hull = cv2.convexHull(frame)
    middles = [cv2.minAreaRect(one)[0] for one in contours]
    inside = [
        one
        for one, middle in zip(contours, middles, strict=True)
        if one is not frame and cv2.pointPolygonTest(hull, middle, False) > 0
    ]
    return _around(frame, inside) if inside else hull


def _around(frame: np.ndarray, inside: list[np.ndarray]) -> np.ndarray:
    """A rectangle around everything that lies the same way as the largest picture."""
    angle = math.radians(cv2.minAreaRect(max(inside, key=cv2.contourArea))[2])
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    points = np.concatenate([frame, *inside])[:, 0] @ turn
    (left, top), (right, bottom) = points.min(axis=0), points.max(axis=0)
    corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]]) @ turn.T
    return np.rint(corners).astype(np.int32)[:, None]


def _runs_around(frame: np.ndarray, photo: np.ndarray, px: float) -> bool:
    """Whether shadows are only at the edges of a photo, and not right through it."""
    points = frame[:: max(1, len(frame) // 200), 0].tolist()
    depths = np.array([cv2.pointPolygonTest(photo, point, True) for point in points])
    return bool((depths > TOUCHING_MM * px).mean() < 0.1)


def _sides(contour: np.ndarray) -> np.ndarray:
    """The shorter one first."""
    return np.sort(cv2.minAreaRect(contour)[1])


def _thickness(contour: np.ndarray) -> float:
    return float(_sides(contour)[0])


# --- The lid between two photos --------------------------------------------------------


@dataclass(frozen=True)
class _Row:
    """Pixels of a turned picture that show the lid, on a line across a photo."""

    width: int  # of the lid across the line
    share: float  # of the line that is open
    angle: float
    row: float
    first: int  # begins at the open end
    last: int

    def rank(self, long: float) -> tuple[int, float]:
        """The best come first. Short ones may only cut off the shadow at a corner."""
        if self.share < 1:
            return 1, self.share
        return 2 if abs(self.last - self.first) >= long else 0, self.width


def _has_step(light: np.ndarray, start: np.ndarray, end: np.ndarray) -> bool:
    """Whether the edge of a paper crosses the line. Then it is a bright part of one photo."""
    count = max(4, round(float(np.linalg.norm(end - start))))
    line = (start + (end - start) * np.linspace(0, 1, count)[:, None]).astype(np.float32)
    values = cv2.remap(light, line[None, :, 0], line[None, :, 1], cv2.INTER_LINEAR)[0]
    return bool(np.abs(values[2:] - values[:-2]).max() > STEP)


def _open_rows(blob: np.ndarray, blocked: np.ndarray, px: float) -> list[_Row]:
    """Lines across the blob that begin on the lid outside, for every angle."""
    # Every such line passes an opening not far from the outline. Most photos have none.
    core = cv2.erode(blob, _kernel(5 * px))
    ring = core - cv2.erode(core, np.ones((3, 3), np.uint8))
    openings = np.argwhere(ring > blocked)[:, ::-1]
    if not 0 < len(openings) < 0.3 * ring.sum():  # or it is a bright paper
        return []
    outline = cv2.convexHull(np.argwhere(blob)[:, ::-1].astype(np.int32))[:, 0]
    half = math.ceil(math.hypot(*blob.shape)) // 2 + 1
    kinds = blob + blocked  # 0 outside, 1 for the lid and 2 for a photo
    long, found = MIN_PHOTO_MM * px, []
    for angle in ANGLES:
        along, normal, middle = _axes(angle, blob.shape)
        heights = (outline - middle) @ normal
        rows = np.unique(np.rint((openings - middle) @ normal))
        rows = rows[(rows > heights.min()) & (rows < heights.max())]
        if not len(rows):
            continue

        # Most lines soon reach a photo from both ends, a look at some pixels is enough for them.
        rows = rows[_reach(_lines(kinds, angle, rows, half, COARSE))[-1] >= NOTCH]
        if not len(rows):
            continue
        first, last, across, left, right, share = _reach(_lines(kinds, angle, rows, half))
        is_free = share >= 1
        room = np.minimum(rows - heights.min(), heights.max() - rows)
        is_slit = (room >= long) & (across >= long) & ~is_free & (share >= NOTCH)
        # If less is in the way, it may be the shadow at the edge of a single photo.
        is_slit &= across * (1 - share) >= TOUCHING_MM * px
        is_clear = is_free & (across >= THIN_MM * px)
        ends = np.stack([first, last], axis=1)
        for wanted in (is_clear, is_slit):
            for index in _groups(wanted, rows):
                best = index[int(share[index].argmax())]
                row = rows[index].mean() if is_free[best] else rows[best]
                begin, end = ends[best] - half
                if right[best] > left[best]:
                    begin, end = end, end - right[best] + 1
                elif not is_free[best]:
                    end = begin + left[best] - 1
                size = len(index)
                found.append(_Row(size, float(share[best]), angle, row, int(begin), int(end)))
    return found


def _lines(
    kinds: np.ndarray, angle: float, rows: np.ndarray, half: int, step: int = 1
) -> np.ndarray:
    """The pixels on some rows of a turned picture, only every one after ``step``."""
    along, normal, middle = _axes(angle, kinds.shape)
    top = int(rows.min())
    turn = np.array(
        [[*along / step, (half - along @ middle) / step], [*normal, -top - normal @ middle]]
    )
    size = 2 * half // step + 1, int(rows.max()) - top + 1
    turned = cv2.warpAffine(kinds, turn, size, flags=cv2.INTER_NEAREST)
    return turned[rows.astype(int) - top]


def _reach(lines: np.ndarray) -> tuple[np.ndarray, ...]:
    """For every line: where it enters and leaves the blob, its length there, how far it is open
    from both ends and the larger share of this."""
    end = lines.shape[1] - 1
    inside, photo = lines > 0, lines > 1
    first, last = inside.argmax(axis=1), end - inside[:, ::-1].argmax(axis=1)
    across = last - first + 1
    is_free = ~photo.any(axis=1)
    left = np.where(is_free, across, photo.argmax(axis=1) - first)
    right = np.where(is_free, across, last - end + photo[:, ::-1].argmax(axis=1))
    return first, last, across, left, right, np.maximum(left, right) / across


def _groups(wanted: np.ndarray, rows: np.ndarray) -> list[np.ndarray]:
    """Rows that lie beside each other."""
    index = np.flatnonzero(wanted)
    if not len(index):
        return []
    return np.split(index, np.flatnonzero(np.diff(rows[index]) > 1) + 1)


def _axes(angle: float, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directions along and across a line, and the middle of the picture."""
    a = math.radians(angle)
    along, normal = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    return along, normal, np.array([shape[1] - 1, shape[0] - 1]) / 2


def _find_gap(contour: np.ndarray, lid: _Lid, px: float) -> tuple[_Cut | None, bool]:
    """A straight line between two photos on which only the lid is seen, from edge to edge.

    The photos may touch at one end. If they touch along more of the line, there is no cut, but
    the second value is True.
    """
    pad = round(px) + 2
    x, y, w, h = cv2.boundingRect(contour)
    offset = np.array([x - pad, y - pad])
    blob = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    cv2.drawContours(blob, [contour - offset], -1, 1, cv2.FILLED)
    area = slice(y, y + h), slice(x, x + w)
    blocked = np.zeros_like(blob)
    blocked[pad : pad + h, pad : pad + w] = (
        (lid.light[area] < 1 - SHADED) | (lid.light[area] > 1.03) | (lid.tint[area] > TINTED)
    )
    blocked &= blob
    light = np.pad(lid.light, pad, mode="edge")[y : y + h + 2 * pad, x : x + w + 2 * pad]

    rows = _open_rows(blob, blocked, px)
    rows.sort(key=lambda one: one.rank(MIN_PHOTO_MM * px), reverse=True)
    is_notched, tries = False, 0
    for one in rows:
        along, normal, middle = _axes(one.angle, blob.shape)
        out = math.copysign(px, one.last - one.first)
        ends = one.first - out, one.last + (out if one.share >= 1 else -out)
        start, end = (middle + one.row * normal + at * along for at in ends)
        cut = _Cut(start + offset, normal)
        if not _may_cut(contour, cut, (start + offset, end + offset), lid.marked.shape, px):
            continue
        tries += 1
        if tries > TRIES:
            break
        if _has_step(light, start, end):
            continue
        if one.share >= 1 and _is_worth_it(contour, cut, lid.marked, px):
            return cut, False
        if SLIT <= one.share < 1:
            is_lid_seen = _brightness(light, start, end) > 1 - SHADED / 2
            if _makes_rectangles(contour, cut, px) or (
                is_lid_seen and _makes_photos(contour, cut, lid.light, px)
            ):
                return cut, False
        is_rest = one.share < SLIT and _makes_rectangles(contour, cut, px)
        if is_rest and _is_beside_shadow(contour, cut, light, offset, px):
            return cut, False
        is_notched |= one.share < 1
    if is_notched and (parts := _white_parts(contour, lid.light, px)):
        is_notched = any(edge is None for *_, edge in parts)  # or the lines run through the paper
    return None, is_notched


def _is_beside_shadow(
    contour: np.ndarray, cut: _Cut, light: np.ndarray, offset: np.ndarray, px: float
) -> bool:
    """Whether a photo ends beside a cut, with its shadow along the whole edge.

    If it is not flat, its shadow is so wide in the middle that only a part of the lid is seen.
    """
    along = np.array([cut.normal[1], -cut.normal[0]])
    reach = (contour[:, 0] - cut.point) @ along
    places = np.arange(reach.min(), reach.max())[:, None]
    line = cut.point + along * places
    inside = [cv2.pointPolygonTest(contour, (float(x), float(y)), True) > px for x, y in line]
    line = line[inside] - offset
    if len(line) < MIN_PHOTO_MM * px:
        return False
    across = np.arange(-round(4 * px), round(4 * px) + 1)[:, None, None] * cut.normal
    x, y = np.moveaxis(line[None] + across, 2, 0).astype(np.float32)
    values = cv2.remap(light, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    darkest = values.argmin(axis=0)
    before = np.maximum.accumulate(values, axis=0)[darkest, np.arange(len(line))]
    after = np.maximum.accumulate(values[::-1], axis=0)[::-1][darkest, np.arange(len(line))]
    is_valley = values.min(axis=0) < np.minimum(before, after) - SHADED
    places = np.arange(len(line))
    slope, start = np.polyfit(places, darkest, 1)
    is_straight = np.abs(darkest - slope * places - start) < 0.8 * px
    return bool((is_valley & is_straight).mean() > 0.85)


def _is_paper(band: np.ndarray) -> bool:
    """Whether this strip along an edge is only the white border of a print."""
    along = band.mean(axis=0)
    level = float(np.median(along))
    is_even = np.abs(along - level) < SAME_PAPER
    return level > 0.75 and is_even.mean() > 0.9 and np.median(np.abs(band - along)) < 0.02


@dataclass(frozen=True)
class _Shadow:
    """A straight line across an outline that is a little darker than what is beside it."""

    rank: float
    is_complete: bool  # darker everywhere, not only at both ends
    cut: _Cut
    light: np.ndarray  # turned, so that the line is a row
    is_darker: np.ndarray
    marked: np.ndarray
    outline: np.ndarray
    row: int


def _find_shadow(contour: np.ndarray, lid: _Lid, px: float) -> _Shadow | None:
    (x, y), (width, height), tilt = cv2.minAreaRect(contour)
    least, reach, pad = round(MIN_PHOTO_MM * px), round(3 * px), round(3 * px)
    outline = Shape(contour, False).mask(lid.marked.shape)
    best = None
    for turn, across, along in ((tilt, height, width), (tilt + 90, width, height)):
        if across < 2 * least or along < least:
            continue
        size = round(along) + 2 * pad, round(across)
        inside = slice(pad + round(px), size[0] - pad - round(px))
        for angle in np.arange(-1.5, 1.6, 0.25):
            matrix = cv2.getRotationMatrix2D((x, y), turn + angle, 1)
            matrix[:, 2] += size[0] / 2 - x, size[1] / 2 - y
            view = cv2.warpAffine(lid.light, matrix, size, borderMode=cv2.BORDER_REPLICATE)
            view = cv2.blur(view, (round(1.5 * px), 1))
            highest = cv2.dilate(view, np.ones((reach, 1), np.uint8), anchor=(0, 0))
            depth = np.minimum(np.roll(highest, -1, axis=0), np.roll(highest, reach, axis=0)) - view
            is_darker = cv2.dilate(
                (depth > FAINT_SHADOW).astype(np.uint8), np.ones((3, 1), np.uint8)
            )
            within, seen = is_darker[:, inside], view[:, inside]
            share = within.mean(axis=1)
            # The photos may be moved against each other, so this begins a little further inside.
            first, last = within[:, : round(4 * px)], within[:, -round(4 * px) :]
            ends = np.minimum(first.mean(axis=1), last.mean(axis=1))
            is_even = (np.abs(seen - np.median(seen, axis=1, keepdims=True)) < 0.06).mean(axis=1)
            is_complete = share > 0.93
            rank = np.where(is_complete, 1 + share, np.where(is_even > 0.9, ends, 0))
            rank += np.where(rank > 0.45, depth[:, inside].mean(axis=1).clip(0, 0.5), 0)
            rank[:least] = rank[-least:] = 0
            row = int(rank.argmax())
            if rank[row] > max(0.45, best.rank if best else 0):
                back = cv2.invertAffineTransform(matrix)
                cut = _Cut(back @ (size[0] / 2, row, 1), back[:, :2] @ (0.0, 1.0))
                marked, whole = (
                    cv2.warpAffine(mask, matrix, size, flags=cv2.INTER_NEAREST)
                    for mask in (lid.marked & outline, outline)
                )
                best = _Shadow(
                    float(rank[row]),
                    bool(is_complete[row]),
                    cut,
                    view,
                    is_darker,
                    marked,
                    whole,
                    row,
                )
    return best


def _between_borders(contour: np.ndarray, lid: _Lid, px: float) -> tuple[_Cut | None, bool]:
    """Two photos whose gap is only a shadow, a straight one with a white border at both sides.

    If nothing at its ends shows that it goes on beside the paper, it may be a fold in a single
    print. Then there is no cut, but the second value is True. It is the same with one border.
    """
    line = _find_shadow(contour, lid, px)
    if not line:
        return None, False
    row, reach, broad = line.row, round(3 * px), max(2, round(1.2 * px))
    inside = slice(round(4 * px), -round(4 * px))
    light = line.light[:, inside]
    profile = light[row - reach : row + reach + 1].mean(axis=1)
    ends = []
    for side in (profile[: reach + 1][::-1], profile[reach:]):
        limit = side.min() + 0.7 * (side.max() - side.min())
        ends.append(int((side > limit).argmax()))
    bands = light[row - ends[0] - broad : row - ends[0]], light[row + ends[1] + 1 :][:broad]
    borders = sum(map(_is_paper, bands))
    if not borders:
        return None, False

    def edges(rows: np.ndarray) -> np.ndarray:
        found = [np.flatnonzero(one)[[0, -1]] for one in rows if one.any()]
        return np.rint(np.median(found, axis=0)).astype(int) if found else np.zeros(2, int)

    far, near, short = round(8 * px), round(2 * px), round(2 * px)
    before = edges(line.outline[row - far : row - near])
    after = edges(line.outline[row + near : row + far])
    left, right = max(before[0], after[0]), min(before[1], after[1])
    # A line in a picture ends at the border around it.
    is_darker = line.is_darker[row]
    if min(is_darker[left : left + short].mean(), is_darker[right - short : right].mean()) < 0.5:
        return None, False
    if borders < 2 or not line.is_complete:
        return None, True
    here = edges(line.marked[row : row + 1])
    # Where the outline is only that of the picture, it does not tell where the paper is.
    is_sure = all(
        line.marked[rows, slice(*side)].mean() > 0.8
        for rows, (first, last) in (
            (slice(row - far, row - near), before),
            (slice(row + near, row + far), after),
        )
        for side in (
            (first + round(0.5 * px), first + short),
            (last - short, last - round(0.5 * px)),
        )
    )
    is_moved = is_sure and np.abs(before - after).max() > 0.7 * px
    is_notched = max(here[0] - left, right - here[1]) > 0.4 * px
    if is_moved or is_notched:
        return line.cut, False
    # Neither a fold is that wide nor does a dark line in a picture end at a border at both sides.
    middle = (float(profile.min()) + min(float(np.median(band)) for band in bands)) / 2
    has_width = (profile < middle).sum() > WIDE_GAP_MM * px
    apart, more, broad = round(8 * px), round(14 * px), round(px)
    sides = [
        line.light[rows, columns]
        for rows, (first, last) in (
            (slice(max(0, row - more), row - apart), before),
            (slice(row + apart, row + more), after),
        )
        for columns in (
            slice(first + broad // 2, first + 2 * broad),
            slice(last - 2 * broad, last - broad // 2),
        )
    ]
    level = float(np.median(np.concatenate(bands)))
    has_borders = all(
        side.size and (np.abs(side - level) < SAME_PAPER).mean() > 0.8 for side in sides
    )
    return (line.cut, False) if has_width and has_borders else (None, True)


def _has_shadow_across(contour: np.ndarray, light: np.ndarray, px: float) -> bool:
    """Whether a straight shadow goes from edge to edge, as if another photo began there."""
    (x, y), (width, height), tilt = cv2.minAreaRect(contour)
    reach, least = round(4 * px), round(MIN_PHOTO_MM * px)
    for turn, across, along in ((tilt, height, width), (tilt + 90, width, height)):
        if across < 2 * least:
            continue
        size = round(along - 3 * px), round(across)
        if size[0] < least:
            continue
        for angle in np.arange(-1.5, 1.6, 0.5):
            matrix = cv2.getRotationMatrix2D((x, y), turn + angle, 1)
            matrix[:, 2] += size[0] / 2 - x, size[1] / 2 - y
            view = cv2.warpAffine(light, matrix, size, borderMode=cv2.BORDER_REPLICATE)
            highest = cv2.dilate(view, np.ones((reach, 1), np.uint8), anchor=(0, 0))
            below = np.roll(highest, -1, axis=0)
            above = np.roll(highest, reach, axis=0)
            is_valley = view < np.minimum(below, above) - SHADED
            is_valley = cv2.dilate(is_valley.astype(np.uint8), np.ones((3, 1), np.uint8))
            if is_valley[least:-least].mean(axis=1).max(initial=0) > 0.95:
                return True
    return False


def _brightness(light: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    count = max(2, round(float(np.linalg.norm(end - start))))
    line = (start + (end - start) * np.linspace(0, 1, count)[:, None]).astype(np.float32)
    return float(np.median(cv2.remap(light, line[:, 0], line[:, 1], cv2.INTER_LINEAR)))


def _may_cut(
    contour: np.ndarray, cut: _Cut, ends: tuple, shape: tuple[int, ...], px: float
) -> bool:
    """A thin piece may be a corner of the next photo, but only if the picture ends there."""
    distance = (contour[:, 0] - cut.point) @ cut.normal
    if min(distance.max(), -distance.min()) > THIN_MM * px:
        return True
    limit = np.array(shape)[::-1] - 1
    return all((end <= 0).any() or (end >= limit).any() for end in ends)


def _is_worth_it(contour: np.ndarray, cut: _Cut, marked: np.ndarray, px: float) -> bool:
    """Not if it only cuts off the shadow at the edges of a photo."""
    x, y, w, h = cv2.boundingRect(contour)
    own = marked[y : y + h, x : x + w] & Shape(contour - (x, y), False).mask((h, w))
    side = _Cut(cut.point - (x, y), cut.normal).side((h, w))
    for half in (own * side, own * ~side):
        outlines = list(_outlines(half, px))
        if not outlines or _is_frame(max(outlines, key=cv2.contourArea)):
            return False
    return True


def _is_frame(contour: np.ndarray) -> bool:
    """Whether it is only the shadow at two edges of a photo with a white border."""
    return cv2.contourArea(contour) < 0.3 * math.prod(cv2.minAreaRect(contour)[1])


# --- Photos that touch -----------------------------------------------------------------


def _is_rectangle(contour: np.ndarray, px: float) -> bool:
    _, (width, height), _ = cv2.minAreaRect(contour)
    is_large = min(width, height) >= MIN_PHOTO_MM * px
    return is_large and cv2.contourArea(contour) > 0.94 * width * height


def _open_sides(contour: np.ndarray, box: np.ndarray, px: float) -> list[bool]:
    """For every side of the box around a photo, whether the photo may go on there.

    A photo has two corners at a side, or at least a straight edge. Between this and the shadow
    there may be a white border.
    """
    points = contour[:, 0].astype(np.float32)
    has_corner = [np.linalg.norm(points - corner, axis=1).min() < CORNER_MM * px for corner in box]
    found = []
    for n in range(4):
        start, end = box[n], box[(n + 1) % 4]
        length = max(1.0, float(np.linalg.norm(end - start)))
        along = (end - start) / length
        offset = points - start
        depth, place = np.abs(offset @ np.array([-along[1], along[0]])), (offset @ along).round()
        is_straight = any(
            len(np.unique(place[np.abs(depth - border * px) < 0.7 * px])) > 0.6 * length
            for border in range(BORDER_MM + 1)
        )
        found.append(not (is_straight or (has_corner[n] and has_corner[(n + 1) % 4])))
    return found


def _edge_beyond(
    light: np.ndarray, start: np.ndarray, end: np.ndarray, out: np.ndarray, px: float
) -> float | None:
    """How far from a line a straight edge is seen in the direction ``out``, None without one.

    It may be as faint as the edge of white paper on the lid.
    """
    length = max(1.0, float(np.linalg.norm(end - start)))
    reach = np.arange(-round(NEAR_MM * px), round(BORDER_MM * px) + 1)
    pieces = max(3, round(length / px / PIECE_MM))
    places = (np.arange(pieces * max(1, round(length / pieces))) + 0.5)[:, None, None]
    points = start + places * (end - start) / length + reach[:, None] * out
    x, y = points.astype(np.float32).transpose(2, 0, 1)
    values = cv2.remap(light, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    profiles = values.reshape(pieces, -1, len(reach)).mean(axis=1)
    steps = np.zeros_like(profiles)
    near = max(1, round(0.5 * px))
    steps[:, near:-near] = np.abs(profiles[:, 2 * near :] - profiles[:, : -2 * near])
    is_step = cv2.dilate((steps > FAINT_STEP).astype(np.uint8), np.ones((1, _odd(0.8 * px))))
    # The line may be turned a little, so the edge may be farther away at one end.
    first, last = np.meshgrid(np.arange(len(reach)), np.arange(len(reach)))
    is_near = np.abs(first - last) <= NEAR_MM * px
    first, last = first[is_near], last[is_near]
    number = np.arange(pieces)[:, None]
    column = np.rint(first + (last - first) * number / (pieces - 1)).astype(int)
    seen = is_step[number, column].mean(axis=0) > 0.6
    if not seen.any():
        return None
    offsets = np.maximum(first, last)[seen] + reach[0]
    return float(max(0, offsets[np.abs(offsets).argmin()]))


def _outwards(box: np.ndarray, side: int) -> np.ndarray:
    out = box[side] - box[(side + 3) % 4]
    return out / max(1.0, float(np.linalg.norm(out)))


def _white_parts(
    contour: np.ndarray, light: np.ndarray, px: float
) -> list[tuple[int, np.ndarray, np.ndarray, float | None]]:
    """Where much is missing at the sides of the box around a photo.

    For every such part its side, both ends, and how far outside the edge of the paper is seen. It
    is None if there is only the lid.
    """
    box = cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float64)
    found = []
    for side in range(4):
        start, end, out = box[side], box[(side + 1) % 4], _outwards(box, side)
        length = float(np.linalg.norm(end - start))
        along, depth = (end - start) / max(1.0, length), float(TOUCHING_MM * px)
        places = np.arange(0, length, px)
        points = start + places[:, None] * along - depth * out
        is_out = [cv2.pointPolygonTest(contour, (float(x), float(y)), False) < 0 for x, y in points]
        for run in _groups(np.array(is_out), np.arange(len(places))):
            if len(run) > TOUCHING_MM:
                ends = start + places[run[0]] * along, start + places[run[-1]] * along
                found.append((side, *ends, _edge_beyond(light, *ends, out, px)))
    return found


def _beyond(contour: np.ndarray, light: np.ndarray, px: float) -> list[float | None]:
    """How much farther a photo goes at every side of its box, None if this is not seen."""
    box = cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float64)
    parts = _white_parts(contour, light, px)
    found: list[float | None] = []
    for side, is_open in enumerate(_open_sides(contour, box, px)):
        seen = [edge for own, _, _, edge in parts if own == side]
        if is_open and not seen:
            ends = box[side], box[(side + 1) % 4]
            seen = [_edge_beyond(light, *ends, _outwards(box, side), px)]
        found.append(0.0 if not is_open else None if None in seen else max(seen))
    return found


def _is_whole(contour: np.ndarray, light: np.ndarray, px: float) -> bool:
    """Whether it is one photo, of which only a white part does not differ from the lid."""
    return all(edge is not None for *_, edge in _white_parts(contour, light, px))


def _dents(contour: np.ndarray, px: float) -> list[int]:
    """Corners of an outline that point to the inside, between two straight edges."""
    hull = np.sort(cv2.convexHull(contour, returnPoints=False), axis=0)
    defects = cv2.convexityDefects(contour, hull) if len(hull) > 3 else None
    if defects is None:
        return []
    dents = [int(far) for _, _, far, d in defects.reshape(-1, 4) if d / 256 > 2 * px]
    return [dent for dent in dents if _is_corner(contour[:, 0], dent, px)]


def _is_corner(points: np.ndarray, index: int, px: float) -> bool:
    directions = []
    for step in (-1, 1):
        leg = points[(index + step * np.arange(round(1.5 * px), round(6.5 * px))) % len(points)]
        x, y, x0, y0 = cv2.fitLine(leg.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)[:, 0]
        if np.abs((leg[:, 0] - x0) * y - (leg[:, 1] - y0) * x).max() > 0.6 * px:
            return False
        directions.append((x, y))
    return abs(np.dot(*directions)) < 0.6


def _halves(contour: np.ndarray, cut: _Cut) -> list[np.ndarray]:
    x, y, w, h = cv2.boundingRect(contour)
    blob = np.zeros((h, w), np.uint8)
    cv2.drawContours(blob, [contour - (x, y)], -1, 1, cv2.FILLED)
    side = _Cut(cut.point - (x, y), cut.normal).side(blob.shape)
    halves = []
    for half in (side, ~side):
        parts = cv2.findContours(blob * half, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        if parts:
            halves.append(max(parts, key=cv2.contourArea) + (x, y))
    return halves


def _makes_rectangles(contour: np.ndarray, cut: _Cut, px: float) -> bool:
    halves = _halves(contour, cut)
    return len(halves) == 2 and all(_is_rectangle(half, px) for half in halves)


def _makes_photos(contour: np.ndarray, cut: _Cut, light: np.ndarray, px: float) -> bool:
    """Like rectangles, but white parts of the photos may be missing in the outline."""
    halves = _halves(contour, cut)
    return len(halves) == 2 and all(
        _thickness(half) >= MIN_PHOTO_MM * px and _is_whole(half, light, px) for half in halves
    )


def _seam(light: np.ndarray, contour: np.ndarray, cut: _Cut, px: float) -> float:
    """Share of the cut along which an edge is seen."""
    along = np.array([cut.normal[1], -cut.normal[0]])
    reach = np.arange(-300 * px, 300 * px)
    points = cut.point + along * reach[:, None]
    inside = [cv2.pointPolygonTest(contour, (float(x), float(y)), True) > px for x, y in points]
    points = points[inside]
    if len(points) < MIN_PHOTO_MM * px / 2:
        return 0.0
    across = np.arange(-round(px), round(px) + 1)[:, None, None] * cut.normal
    x, y = np.moveaxis(points[None] + across, 2, 0).astype(np.float32)
    values = cv2.remap(light, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return float((np.abs(values[2:] - values[:-2]).max(axis=0) > MARKED).mean())


def _lacks_much(contour: np.ndarray, px: float) -> bool:
    """Whether more is missing to a rectangle than a white border between picture and shadow."""
    x, y, w, h = cv2.boundingRect(contour)
    whole = np.zeros((h, w), np.uint8)
    box = np.rint(cv2.boxPoints(cv2.minAreaRect(contour))).astype(np.int32)
    cv2.drawContours(whole, [box - (x, y)], -1, 1, cv2.FILLED)
    missing = whole * (1 - Shape(contour - (x, y), False).mask((h, w)))
    return bool(cv2.erode(np.pad(missing, 1), _kernel(TOUCHING_MM * px)).any())


def _find_seam(contour: np.ndarray, light: np.ndarray, px: float) -> tuple[_Cut | None, bool]:
    """Where two rectangles touch, and whether the outline is not clear."""
    if _is_rectangle(contour, px):
        return None, False
    dents = _dents(contour, px)
    points = contour[:, 0].astype(float)
    for index, one in enumerate(dents):
        for other in dents[index + 1 :]:
            direction = points[other] - points[one]
            length = float(np.linalg.norm(direction))
            if length < MIN_PHOTO_MM * px / 2:
                continue
            cut = _Cut(points[one], np.array([-direction[1], direction[0]]) / length)
            if _makes_rectangles(contour, cut, px):
                return cut, False
    # With only one such corner, the outline fits two pairs of rectangles.
    found = []
    for dent in dents:
        for step in (-1, 1):  # go on with the edge that ends in the corner
            near, far = (points[(dent + step * round(d * px)) % len(points)] for d in (1, 6))
            direction = near - far
            cut = _Cut(near, np.array([-direction[1], direction[0]]) / np.linalg.norm(direction))
            if _makes_rectangles(contour, cut, px):
                found.append((_seam(light, contour, cut, px), cut))
    found.sort(key=lambda one: one[0])
    if found and found[-1][0] > 0.7 and (len(found) == 1 or found[-1][0] > found[0][0] + 0.2):
        return found[-1][1], False
    is_odd = bool(dents) and _lacks_much(contour, px) and not _is_whole(contour, light, px)
    return None, is_odd


# --- White parts at the edge of a photo ------------------------------------------------


def _continued(
    box: np.ndarray, more: list[float], is_open: list[bool], shape: tuple[int, ...], px: float
) -> np.ndarray:
    """The largest photo that may have these sides, up to the edge of the picture.

    ``more`` is known to belong to it at every side.
    """
    limit = np.array(shape[1::-1]) - 1.0
    sides = [float(np.linalg.norm(box[(n + 1) % 4] - box[n])) for n in range(4)]
    corners = box.astype(np.float64)
    for n in range(4):
        if not is_open[n] and not more[n]:
            continue
        # The sides beside this one get longer, and it is as long as the photo is wide.
        is_known = not (is_open[(n + 1) % 4] or is_open[(n + 3) % 4])
        across, wanted = sides[(n + 1) % 4], LARGEST_MM * px
        if not is_open[n]:
            wanted = across + more[n]
        elif is_known:
            wanted = LONGEST * sides[n]
        elif not is_open[(n + 2) % 4]:
            wanted = max(wanted, LONGEST * across)
        out = box[n] - box[(n + 3) % 4]
        out = out / max(1.0, float(np.linalg.norm(out)))
        ends = [n, (n + 1) % 4]
        far = np.where(out > 0, limit, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            room = np.nanmin(np.abs((far - corners[ends]) / out), axis=1).max()
        corners[ends] += out * max(0.0, min(wanted - across, room))
    return corners


def _reaches_edge(contour: np.ndarray, shape: tuple[int, ...]) -> bool:
    x, y, w, h = cv2.boundingRect(contour)
    return min(x, y, shape[1] - x - w, shape[0] - y - h) <= 1


def _completed(shape: Shape, light: np.ndarray, px: float) -> Shape:
    """Add the white parts of a photo. If it is not seen where it ends, they may go on."""
    if shape.is_unclear:  # somebody is asked about it, and it may be large already
        return shape
    beyond = _beyond(shape.contour, light, px)
    if not any(one is None or one for one in beyond):
        return shape
    box = cv2.boxPoints(cv2.minAreaRect(shape.contour))
    is_open = [one is None for one in beyond]
    seen = shape.contour if any(is_open) else None
    if seen is not None and _reaches_edge(shape.contour, light.shape):  # there is nothing to add
        return replace(shape, seen=seen)
    corners = _continued(box, [one or 0.0 for one in beyond], is_open, light.shape, px)
    return Shape(np.rint(corners).astype(np.int32)[:, None], shape.is_unclear, seen)


# --- All photos ------------------------------------------------------------------------


def find_shapes(image: np.ndarray, dpi: float, *, is_glass: bool = True) -> list[Shape]:
    """Everything on the lid. In the scan of a photo, corners of others are left as well."""
    if is_glass:
        image = _evenly_lit(image, dpi)
    scale = min(1.0, GAP_DPI / dpi)
    lid = _compare(image, dpi)
    small, px = lid, dpi / MM_PER_INCH
    if scale < 1:
        size = round(image.shape[1] * scale), round(image.shape[0] * scale)
        shrunk = cv2.resize(image, size, interpolation=cv2.INTER_AREA).reshape(*size[::-1], -1)
        small = _compare(shrunk, dpi * scale)
    small_px = px * scale
    smallest = MIN_PHOTO_MM * small_px if is_glass else 1
    found, todo = [], [(small.marked, lid.marked)]  # shapes, and their exact outlines
    while todo:
        marked, fine = todo.pop()
        contours = list(_outlines(marked, small_px))
        for contour in contours:
            if len(contour) < 5 or _thickness(contour) < smallest:
                continue
            cut, is_unclear = _find_gap(contour, small, small_px)
            if not cut and is_glass:
                cut, is_odd = _find_seam(contour, small.light, small_px)
                is_unclear |= is_odd
            if not cut:
                cut, is_folded = _between_borders(contour, small, small_px)
                is_unclear |= is_folded
            if is_glass and not cut and not is_unclear:
                is_unclear = _has_shadow_across(contour, small.light, small_px)
            mask = Shape(contour, False).mask(marked.shape)
            if scale < 1 or cut:
                larger = cv2.resize(mask, fine.shape[::-1], interpolation=cv2.INTER_NEAREST)
                larger = cv2.dilate(larger, _kernel(px)) & fine
            if cut:
                side = cut.side(marked.shape)
                fine_cut = _Cut((cut.point + 0.5) / scale - 0.5, cut.normal)
                fine_side = fine_cut.side(fine.shape)
                own = marked & mask
                todo += [(own * side, larger * fine_side), (own * ~side, larger * ~fine_side)]
                continue
            exact = contour
            if scale < 1:
                outlines = list(_outlines(larger, px))
                if not outlines:
                    continue
                exact = max(outlines, key=cv2.contourArea)
                whole = _scaled(contour, scale)
                if (_sides(exact) < _sides(whole) - LOST_MM * px).any():
                    exact = whole  # without the thin shadow around a white part
            found.append((Shape(contour, is_unclear), exact))
    if is_glass:
        found = _with_pictures(found, scale, small_px)
        change = cv2.GaussianBlur(small.light, (0, 0), max(0.5, 0.2 * small_px))
        change = cv2.morphologyEx(change, cv2.MORPH_GRADIENT, _kernel(2 * small_px))
        edges = [_edge_share(shape.contour, small, change) for shape, _ in found]
        found = [
            (replace(shape, is_unclear=shape.is_unclear or share < SURE_EDGES), exact)
            for (shape, exact), share in zip(found, edges, strict=True)
            if share > NO_EDGES
        ]
    # In the scan of a photo, the others are only corners.
    largest = max((shape for shape, _ in found), key=_area, default=None)
    shapes = []
    for shape, exact in found:
        if is_glass or shape is largest:
            whole = _completed(shape, small.light, small_px)
            if whole is not shape:
                seen = None if whole.seen is None else _scaled(whole.seen, scale)
                shape, exact = replace(whole, seen=seen), _scaled(whole.contour, scale)
        shapes.append(replace(shape, contour=exact))
    return shapes


def _edge_share(contour: np.ndarray, lid: _Lid, change: np.ndarray) -> float:
    """The share of an outline with the edge of a paper or its shadow, 1 if it is no spot anyway.

    A spot on the lid may be a little darker than the rest, but it has no edges. ``change`` tells
    how much the brightness changes at every place.
    """
    mask = Shape(contour, False).mask(lid.marked.shape) > 0
    if np.percentile(np.abs(lid.light[mask] - 1), 90) > FAINT_SPOT:
        return 1.0
    if np.percentile(lid.tint[mask], 75) > TINTED:
        return 1.0
    x, y = contour[:, 0].T
    return float((change[y, x] > SPOT_STEP).mean())


def _with_pictures(found: list[tuple[Shape, np.ndarray]], scale: float, px: float) -> list:
    """Puts the shadow around a photo and its picture together if they were found one by one."""
    found = sorted(found, key=lambda one: _box_area(one[0].contour))
    joined = []
    while found:
        shape, exact = found.pop(0)
        own = cv2.boxPoints(cv2.minAreaRect(shape.contour))
        for index, (other, _) in enumerate(found):
            hull = cv2.convexHull(other.contour).astype(np.float32)
            if cv2.intersectConvexConvex(own, hull)[0] < 0.3 * cv2.contourArea(own):
                continue
            whole = _around(other.contour, [shape.contour])
            wider = np.subtract(_sides(whole), _sides(shape.contour))
            is_unclear = shape.is_unclear or other.is_unclear
            is_unclear |= bool((wider > 2 * BORDER_MM * px).any())  # than the border of a print
            found[index] = Shape(whole, is_unclear), _scaled(whole, scale)
            break
        else:
            joined.append((shape, exact))
    return joined


def _box_area(contour: np.ndarray) -> float:
    return float(np.prod(cv2.minAreaRect(contour)[1]))


def _area(shape: Shape) -> float:
    return cv2.contourArea(shape.contour)


def _scaled(contour: np.ndarray, scale: float) -> np.ndarray:
    """An outline from a smaller picture in the original one."""
    return np.rint((contour + 0.5) / scale - 0.5).astype(np.int32)


def covered(image: np.ndarray, dpi: float) -> np.ndarray:
    """Mark everything that differs from the white lid, including shadows."""
    px = dpi / MM_PER_INCH
    mask = np.zeros(image.shape[:2], np.uint8)
    outlines = _outlines(_compare(image, dpi).marked, px)
    # The dark edges of the glass are thinner.
    parts = [outline for outline in outlines if _thickness(outline) > COVER_MM * px]
    return cv2.drawContours(mask, parts, -1, 1, cv2.FILLED)


def only_photo(image: np.ndarray, dpi: float) -> Shape | None:
    """The photo in a scan. Everything beside it, like others, becomes lid."""
    px = dpi / MM_PER_INCH
    shapes = find_shapes(image, dpi, is_glass=False)
    photo = max(shapes, key=lambda shape: cv2.contourArea(shape.contour), default=None)
    if not photo or _thickness(photo.contour) <= MIN_PHOTO_MM * px:
        return None
    others = [shape.contour for shape in shapes if shape is not photo]
    if others:
        mask = cv2.drawContours(np.zeros(image.shape[:2], np.uint8), others, -1, 1, cv2.FILLED)
        mask = cv2.dilate(mask, _kernel(2 * px)) > photo.mask(image.shape)
        image[mask] = lid_colour(image, dpi)
    return photo


def _without_others(area: Area, seen: Area, others: list[Area], glass: Area) -> Area:
    """What may belong to a photo on the glass, from what was ``seen`` of it up to the others."""
    left, top = max(area.left, glass.left), max(area.top, glass.top)
    right, bottom = min(area.right, glass.right), min(area.bottom, glass.bottom)
    for other in others:
        if other.right <= left or other.left >= right or other.bottom <= top or other.top >= bottom:
            continue
        if other.top >= seen.bottom:
            bottom = min(bottom, other.top)
        elif other.bottom <= seen.top:
            top = max(top, other.bottom)
        elif other.left >= seen.right:
            right = min(right, other.left)
        elif other.right <= seen.left:
            left = max(left, other.right)
    return Area(left, top, right - left, bottom - top)


def find_photos(preview: np.ndarray, dpi: float) -> list[Print]:
    """Photos on a scan of the whole glass, from left to right."""
    px = dpi / MM_PER_INCH
    trim = round(1.5 * px)  # the edges of the glass are dark
    inner = preview[trim:-trim, trim:-trim]
    shapes, prints = find_shapes(inner, dpi), []
    outlines = [shape.contour if shape.seen is None else shape.seen for shape in shapes]

    def area(contour: np.ndarray) -> Area:
        x, y, w, h = cv2.boundingRect(contour)
        return Area((x + trim) / px, (y + trim) / px, w / px, h / px)

    for shape, outline in zip(shapes, outlines, strict=True):
        x, y, w, h = cv2.boundingRect(outline)
        room = {
            "left": x,
            "top": y,
            "right": inner.shape[1] - x - w,
            "bottom": inner.shape[0] - y - h,
        }
        own, seen = area(shape.contour), area(outline)
        corners = (cv2.boxPoints(cv2.minAreaRect(shape.contour)) + trim) / px
        if own != seen:  # there may be more of it
            others = [area(other) for other in outlines if other is not outline]
            glass = Area(trim / px, trim / px, inner.shape[1] / px, inner.shape[0] / px)
            own = _without_others(own, seen, others, glass)
            xs, ys = (own.left, own.right), (own.top, own.bottom)
            corners = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1])]
        prints.append(
            Print(
                own,
                tuple((float(a), float(b)) for a, b in corners),
                shape.is_unclear,
                tuple(side for side, distance in room.items() if distance <= 1),
            )
        )
    return sorted(prints, key=lambda one: (one.area.left, one.area.top))


def likely_cut(preview: np.ndarray, dpi: float) -> Line | None:
    """Where two photos in a scan most likely meet, if they could not be told apart for sure.

    Along such a line there is the lid or the edge of a paper, from one side to the other.
    """
    px = dpi / MM_PER_INCH
    lid = _compare(preview, dpi)
    outlines = list(_outlines(lid.marked, px))
    if not outlines:
        return None
    hull = cv2.convexHull(np.concatenate(outlines))
    inside = cv2.drawContours(np.zeros(lid.light.shape, np.uint8), [hull], -1, 1, cv2.FILLED)
    is_lid = (np.abs(lid.light - 1) < SHADED) & (lid.tint < TINTED)
    best, found = SEEN_GAP, None
    half = math.ceil(math.hypot(*lid.light.shape)) // 2 + 1
    near, least = max(1, round(px)), round(MIN_PHOTO_MM * px)
    for angle in (side + tilt for side in (0, 90) for tilt in np.arange(-TILT, TILT + 0.1, 0.5)):
        along, normal, middle = _axes(angle, lid.light.shape)
        turn = np.array([[*along, half - along @ middle], [*normal, half - normal @ middle]])
        size = 2 * half + 1, 2 * half + 1
        light = cv2.warpAffine(lid.light, turn, size)
        within = cv2.warpAffine(inside, turn, size, flags=cv2.INTER_NEAREST)
        open_ = cv2.warpAffine(is_lid.astype(np.uint8), turn, size, flags=cv2.INTER_NEAREST) > 0
        open_[near:-near] |= np.abs(light[2 * near :] - light[: -2 * near]) > MARKED
        lengths = within.sum(axis=1)
        rows = np.flatnonzero(lengths > least)[least:-least]  # both sides can be photos
        if not len(rows):
            continue
        share = (open_ & (within > 0)).sum(axis=1) / np.maximum(lengths, 1)
        share = np.convolve(share, np.ones(near) / near, "same")[rows]
        if share.max() > best:
            # The pictures often have clearer edges than the papers, the gap is between these.
            is_near = np.abs(rows - rows[share.argmax()]) < BORDER_MM * px
            clear = rows[is_near & (share > share.max() - 0.1)]
            row = (clear[0] + clear[-1]) / 2
            best, point = share.max(), middle + (row - half) * normal
            ends = (point / px + reach * along for reach in (-MIN_PHOTO_MM, MIN_PHOTO_MM))
            found = tuple((float(x), float(y)) for x, y in ends)
    return found


def halves(line: Line, whole: Area) -> list[tuple[Area, np.ndarray]]:
    """The rectangles around the parts of a scan on both sides of a line, and the directions that
    lead there from it. Without any if one of them is too thin."""
    (x, y), end = line
    normal = np.array([y - end[1], end[0] - x])
    length = float(np.linalg.norm(normal))
    if not length:
        return []
    normal, found = normal / length, []
    corners = [(whole.left, whole.top), (whole.right, whole.top)]
    corners = np.array([*corners, (whole.right, whole.bottom), (whole.left, whole.bottom)])
    for side in (normal, -normal):
        distances = (corners - (x, y)) @ side
        if distances.max() < THIN_MM:
            return []
        points = []
        for index in range(4):
            one, other = distances[index - 1], distances[index]
            if one * other < 0:  # the line crosses this edge
                share = one / (one - other)
                points.append(corners[index - 1] * (1 - share) + corners[index] * share)
            if other >= 0:
                points.append(corners[index])
        (left, top), (right, bottom) = np.min(points, axis=0), np.max(points, axis=0)
        area = Area(float(left), float(top), float(right - left), float(bottom - top))
        found.append((area, side))
    return found


def passes(photos: list[Area], join: float = 0) -> list[list[Area]]:
    """Group photos that lie next to each other, one group is one pass of the carriage.

    So are those below each other with less than ``join`` mm between them.
    """
    groups: list[list[Area]] = []
    for photo in sorted(photos, key=lambda area: area.top):
        if groups and photo.top < max(other.bottom for other in groups[-1]) + join:
            groups[-1].append(photo)
        else:
            groups.append([photo])
    return groups


def with_margin(photo: Area, others: list[Area], margin: float, glass: Area) -> Area:
    """The lid around a photo belongs to its scan, up to the middle to the next one."""
    left = top = right = bottom = margin
    for other in others:
        across = max(other.left - photo.right, photo.left - other.right)
        down = max(other.top - photo.bottom, photo.top - other.bottom)
        limit = max(across, down, 0) / 2
        if across > down:
            if other.left > photo.left:
                right = min(right, limit)
            else:
                left = min(left, limit)
        elif other.top > photo.top:
            bottom = min(bottom, limit)
        else:
            top = min(top, limit)
    x, y = max(glass.left, photo.left - left), max(glass.top, photo.top - top)
    return Area(
        x,
        y,
        min(glass.right, photo.right + right) - x,
        min(glass.bottom, photo.bottom + bottom) - y,
    )
