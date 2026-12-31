"""Finds paper photos in a picture that a camera has taken from above.

What lies under them is not the lid of a scanner but a table, a cloth, cardboard or the page of an
album, the light is not even, and the camera may have been tilted. So nothing is known about the
colours. A photo is what has four straight edges and is not connected with the edge of the picture.
"""

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

ROUGH, FINE = 600, 1400  # pixels on the longer side, to look for photos and for their edges
SEEDS = 48  # places at the edge of the picture from where the background is followed
FIXED = (5, 8, 12, 17, 24, 32)  # how much its colour may differ from there, in units of Lab
FLOATING = (0.7, 1.1, 1.7, 2.6)  # the same from one pixel to the next, it may change slowly
SMALLEST = 0.003  # share of the picture that a photo covers at least, like one for a passport
SHORTEST = 0.035  # side of a photo, compared to the longer side of the picture
FILLED = 0.75  # share of the box around something that may be a photo without clear edges
LONGEST = 3  # its sides compared to each other
REACH = 0.008  # how far an edge may be from the outline, compared to the longer side
FAINT, FAINT_REACH = 0.5, 0.14  # the same if it is hardly seen, and how wide a border may be
STEP = 2.5  # difference in colour at the edge of a paper, in units of Lab
SHARP = 1.7  # how much more it has to change there than beside it
SEEN, SURE = 0.45, 0.7  # share of an edge that is seen at least, and if there is no doubt
STEEPEST = 32  # degrees that a corner may differ from a right angle
ALIKE = 0.85  # share of two outlines that is the same if both are meant for one photo
SAME = 0.006  # distance between the corners of the same photo, compared to the longer side
PAPER_TINT = 28  # that white paper has at most in the light of a lamp, wood has more
PLAIN = 4.5  # difference in colour on the page of an album, in units of Lab
LEAST_ON_PAGE = 0.15  # share of a page that a single photo covers at least
LEAST_ALONE = 0.25  # share of the picture, if less is covered there has to be a table around it
GRAIN = 13  # difference in colour on a table, in units of Lab
WIDEST_BORDER = 0.2  # of a print, compared to its shorter side
ROOM = 0.02  # that is left around a photo if it is not clear where it ends


@dataclass(frozen=True, eq=False)
class Paper:
    """A photo in the picture, or what may be one."""

    corners: np.ndarray  # from the top left one clockwise, in pixels of the picture
    support: float  # share of the edge that is seen least
    is_cut_off: bool = False  # it goes beyond the edge of the picture

    @property
    def is_sure(self) -> bool:
        return self.support >= SURE and not self.is_cut_off

    @property
    def area(self) -> float:
        return cv2.contourArea(self.corners.astype(np.float32))


def _lab(picture: np.ndarray, longest: int) -> tuple[np.ndarray, float]:
    """A small version in the colours of Lab, and its scale. ``picture`` is 8 or 16-bit sRGB."""
    height, width = picture.shape[:2]
    scale = min(1.0, longest / max(height, width))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    small = cv2.resize(picture, size, interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32) / np.iinfo(picture.dtype).max
    if small.ndim == 2:
        small = np.repeat(small[..., None], 3, axis=2)
    return cv2.cvtColor(small, cv2.COLOR_RGB2Lab), scale


# --- Where something lies ----------------------------------------------------------------


def _objects(lab: np.ndarray) -> list[np.ndarray]:
    """Outlines of everything that is not connected with the edge of the picture."""
    height, width = lab.shape[:2]
    smooth = cv2.medianBlur(np.clip(lab + (0, 128, 128), 0, 255).astype(np.uint8), 5)
    smooth = cv2.GaussianBlur(smooth.astype(np.float32), (0, 0), 1.2)
    edge = max(2, round(0.006 * max(height, width)))
    around = np.linspace(0, 1, SEEDS // 4, endpoint=False) + 0.5 / (SEEDS // 4)
    x, y = around * (width - 1), around * (height - 1)
    seeds = [(a, edge) for a in x] + [(a, height - 1 - edge) for a in x]
    seeds += [(edge, b) for b in y] + [(width - 1 - edge, b) for b in y]
    seeds = [(round(a), round(b)) for a, b in seeds]
    outlines = []
    for tolerances, fixed in ((FIXED, cv2.FLOODFILL_FIXED_RANGE), (FLOATING, 0)):
        for tolerance in tolerances:
            mask = np.zeros((height + 2, width + 2), np.uint8)
            limits = (float(tolerance),) * 3
            for a, b in seeds:
                if not mask[b + 1, a + 1]:
                    flags = 4 | cv2.FLOODFILL_MASK_ONLY | (1 << 8) | fixed
                    cv2.floodFill(smooth, mask, (a, b), 0, limits, limits, flags)
            things = 1 - mask[1:-1, 1:-1]
            size = max(3, round(0.012 * max(height, width))) | 1
            things = cv2.morphologyEx(things, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
            outlines += cv2.findContours(things, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    # Edges of a photo that is as bright as the table are lines that close around it.
    change = cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(axis=2)
    for limit in (3, 6, 12):
        lines = cv2.dilate((change > limit).astype(np.uint8), np.ones((3, 3), np.uint8))
        found = cv2.findContours(lines, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        outlines += sorted(found, key=cv2.contourArea, reverse=True)[:12]
    least = SMALLEST * height * width
    return [one for one in outlines if len(one) > 20 and cv2.contourArea(one) > least]


# --- Four straight edges -----------------------------------------------------------------


def ordered(corners: np.ndarray) -> np.ndarray:
    """Clockwise, the one at the top left comes first."""
    middle = corners.mean(axis=0)
    angles = np.arctan2(*(corners - middle).T[::-1])
    corners = corners[np.argsort(angles)]
    return np.roll(corners, -int(corners.sum(axis=1).argmin()), axis=0)


def held(corners: np.ndarray, orientation: int) -> np.ndarray:
    """Begin with the corner that is at the top left for whoever has held the camera, see EXIF."""
    quarters = {3: 2, 4: 2, 5: 3, 6: 3, 7: 1, 8: 1}.get(orientation, 0)
    return np.roll(corners, -quarters, axis=0)


def _meet(one: tuple[np.ndarray, np.ndarray], other: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Where two lines cross, each has a point and a direction."""
    (point, along), (other_point, other_along) = one, other
    turn = np.array([along, -other_along]).T
    if abs(np.linalg.det(turn)) < 0.2:
        return np.full(2, np.nan)
    return point + along * np.linalg.solve(turn, other_point - point)[0]


def _is_plausible(corners: np.ndarray, shape: tuple[int, ...]) -> bool:
    if not np.isfinite(corners).all():
        return False
    height, width = shape[:2]
    room = 0.05 * max(height, width)
    if corners.min() < -room or (corners.max(axis=0) > (width + room, height + room)).any():
        return False
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    if lengths.min() < SHORTEST * max(height, width):
        return False
    along = sides / lengths[:, None]
    after = np.roll(along, -1, axis=0)
    turns = np.degrees(
        np.arctan2(
            along[:, 0] * after[:, 1] - along[:, 1] * after[:, 0], (along * after).sum(axis=1)
        )
    )
    return bool((np.abs(turns - 90) < STEEPEST).all())


def _four_sided(outline: np.ndarray, shape: tuple[int, ...]) -> np.ndarray | None:
    """The four lines on which most of an outline lies. A shadow or a finger may be beside them."""
    points = cv2.convexHull(outline)
    box = cv2.boxPoints(cv2.minAreaRect(points)).astype(np.float64)
    points = outline[:, 0].astype(np.float64)
    length = np.linalg.norm(np.roll(box, -1, axis=0) - box, axis=1)
    if length.min() < 8:
        return None
    lines = []
    distances = []
    for n in range(4):
        along = (box[(n + 1) % 4] - box[n]) / length[n]
        distances.append(np.abs((points - box[n]) @ np.array([-along[1], along[0]])))
    nearest = np.argmin(distances, axis=0)
    for n in range(4):
        along = (box[(n + 1) % 4] - box[n]) / length[n]
        place = (points - box[n]) @ along
        own = points[(nearest == n) & (place > 0.05 * length[n]) & (place < 0.95 * length[n])]
        if len(own) < 8:
            return None
        lines.append(_line_through(own, along))
    corners = np.array([_meet(lines[n - 1], lines[n]) for n in range(4)])
    corners = ordered(corners) if np.isfinite(corners).all() else corners
    return corners if _is_plausible(corners, shape) else None


def _line_through(points: np.ndarray, along: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The line with the most points near it, that goes roughly ``along``."""
    across = np.array([-along[1], along[0]])
    place, depth = points @ along, points @ across
    order = np.argsort(place)
    place, depth = place[order], depth[order]
    third = max(1, len(place) // 3)
    picks = np.linspace(0, third - 1, min(third, 14)).astype(int)
    best, line = -1, (0.0, float(np.median(depth)))
    for first in picks:
        for last in len(place) - 1 - picks:
            if place[last] - place[first] < 1:
                continue
            slope = (depth[last] - depth[first]) / (place[last] - place[first])
            start = depth[first] - slope * place[first]
            count = int((np.abs(depth - slope * place - start) < 1.5).sum())
            if count > best:
                best, line = count, (slope, start)
    near = np.abs(depth - line[0] * place - line[1]) < 2
    if near.sum() > 4:
        line = tuple(np.polyfit(place[near], depth[near], 1))
    direction = along + line[0] * across
    return across * line[1], direction / np.linalg.norm(direction)


def _refined(lab: np.ndarray, corners: np.ndarray, reach: int) -> tuple[np.ndarray, np.ndarray]:
    """Move four sides to the edges that are really there. Also returns how much is seen of each."""
    lines, support = [], []
    for n in range(4):
        start, end = corners[n], corners[(n + 1) % 4]
        length = float(np.linalg.norm(end - start))
        along = (end - start) / length
        out = np.array([along[1], -along[0]])  # clockwise, so this leads away from the photo
        steps = _steps(lab, start, end, out, reach)
        first, last = _best_line(steps)
        count = steps.shape[1]
        places = np.arange(count)
        wanted = first + (last - first) * places / (count - 1)
        exact, is_seen = _exact(steps, wanted)
        if is_seen.sum() > 8:
            fit = np.polyfit(places[is_seen], exact[is_seen], 1)
            near = np.abs(exact - np.polyval(fit, places)) < 1.2
            if (near & is_seen).sum() > 8:
                fit = np.polyfit(places[near & is_seen], exact[near & is_seen], 1)
            first, last = np.polyval(fit, [0, count - 1])
            is_seen &= np.abs(exact - np.polyval(fit, places)) < 1.6
        support.append(float(is_seen.mean()))
        offsets = np.array([first, last]) - reach
        ends = [
            start + share * (end - start) + offset * out
            for share, offset in zip((0.04, 0.96), offsets, strict=True)
        ]
        direction = ends[1] - ends[0]
        lines.append((ends[0], direction / np.linalg.norm(direction)))
    moved = np.array([_meet(lines[n - 1], lines[n]) for n in range(4)])
    return moved, np.array(support)


def _steps(
    lab: np.ndarray, start: np.ndarray, end: np.ndarray, out: np.ndarray, reach: int
) -> np.ndarray:
    """How much the colour changes across a side, by the offset from it and the place along it."""
    count = int(np.clip(np.linalg.norm(end - start) / 3, 40, 260))
    places = np.linspace(0.04, 0.96, count)[:, None, None]
    offsets = np.arange(-reach - 3, reach + 4)[None, :, None]
    points = (start + places * (end - start) + offsets * out).astype(np.float32)
    values = cv2.remap(
        lab, points[..., 0], points[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    values = cv2.GaussianBlur(values, (1, 5), 1.0)  # along the side
    # The mean of three pixels on both sides
    total = np.cumsum(np.pad(values, ((0, 0), (1, 0), (0, 0))), axis=1)
    means = (total[:, 3:] - total[:, :-3]) / 3
    change = np.linalg.norm(means[:, 4:] - means[:, :-4], axis=2)
    inside = (points > 1).all(axis=2) & (points < (lab.shape[1] - 2, lab.shape[0] - 2)).all(axis=2)
    change *= inside[:, 3:-3]
    return change.T  # offsets from -reach to reach


def _best_line(steps: np.ndarray) -> tuple[int, int]:
    """Offsets at both ends of the line along which most of an edge is seen."""
    offsets, count = steps.shape
    strength = np.minimum(steps, 3 * STEP) / (3 * STEP)
    strength = cv2.dilate(strength.astype(np.float32), np.ones((3, 1), np.uint8))
    first, last = np.meshgrid(np.arange(offsets), np.arange(offsets), indexing="ij")
    first, last = first.ravel(), last.ravel()
    places = np.arange(0, count, max(1, count // 60))
    rows = np.rint(first[:, None] + (last - first)[:, None] * places / (count - 1)).astype(int)
    scores = strength[rows, places].mean(axis=1)
    middle = (offsets - 1) / 2
    scores -= 0.0015 * (np.abs(first - middle) + np.abs(last - middle)) / 2  # rather the close one
    best = int(scores.argmax())
    return int(first[best]), int(last[best])


def _exact(steps: np.ndarray, wanted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The offset of the edge at every place, close to the wanted one, and whether it is seen."""
    offsets, count = steps.shape
    places = np.arange(count)
    around = np.clip(np.rint(wanted).astype(int) + np.arange(-2, 3)[:, None], 1, offsets - 2)
    values = steps[around, places]
    best = around[values.argmax(axis=0), places]
    before, here, after = (steps[best + n, places] for n in (-1, 0, 1))
    bend = before - 2 * here + after
    shift = np.where(np.abs(bend) > 1e-6, 0.5 * (before - after) / np.where(bend, bend, 1), 0)
    # At an edge the colour changes at once, at least on one side it is calm beside it.
    beside = [
        steps[np.clip(best + side * np.arange(4, 8)[:, None], 0, offsets - 1), places].mean(axis=0)
        for side in (-1, 1)
    ]
    is_sharp = here > SHARP * np.minimum(*beside)
    return best + np.clip(shift, -0.5, 0.5), (here > STEP) & is_sharp


def _with_border(lab: np.ndarray, paper: Paper) -> Paper:
    """The white border of a print hardly differs from a white page, but its edge is a line.

    What was found is only the picture then, or it has the border only at some sides.
    """
    corners, lines = paper.corners, []
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    reach = round(FAINT_REACH * sides.min())
    inside = lab[_mask(corners, lab.shape) > 0][::7, 0]
    least = float(np.percentile(inside, 95)) - 4  # paper is brighter than nearly all of a picture
    found = []
    for n in range(4):
        start, end = corners[n], corners[(n + 1) % 4]
        along = (end - start) / sides[n]
        out = np.array([along[1], -along[0]])
        found.append((start, end, out, _faint_edge(lab, start, end, out, reach, least)))
    widths = [np.mean(ends) for *_, ends in found if ends]
    # A single line may be anything, like the grain of a table.
    if len(widths) < 2 or np.ptp(widths) > 0.4 * max(widths):
        return paper
    usual = float(np.median(widths))
    for start, end, out, ends in found:
        if not ends:  # it has the same border there, unless this is the edge of the paper already
            places = start + np.linspace(0.1, 0.9, 60)[:, None] * (end - start) - usual / 2 * out
            x, y = np.rint(places).astype(int).T
            is_picture = np.median(lab[y, x, 0]) < least
            ends = (usual, usual) if is_picture else (0.0, 0.0)
        first, last = start + ends[0] * out, end + ends[1] * out
        lines.append((first, (last - first) / np.linalg.norm(last - first)))
    moved = np.array([_meet(lines[n - 1], lines[n]) for n in range(4)])
    return replace(paper, corners=moved) if _is_plausible(moved, lab.shape) else paper


def _faint_edge(
    lab: np.ndarray, start: np.ndarray, end: np.ndarray, out: np.ndarray, reach: int, least: float
) -> tuple[float, float] | None:
    """How far outside a side there is a faint line, at both ends of it. On both sides of the line
    there is nothing but paper, which is at least this bright."""
    pieces, near = 8, 3
    count = pieces * max(4, round(np.linalg.norm(end - start) / pieces / 2))
    places = np.linspace(0.03, 0.97, count)[:, None, None]
    offsets = np.arange(near, reach + 3 * near)
    points = (start + places * (end - start) + offsets[None, :, None] * out).astype(np.float32)
    if points.min() < 1 or (points.max(axis=(0, 1)) > np.array(lab.shape[1::-1]) - 2).any():
        return None
    values = cv2.remap(lab, points[..., 0], points[..., 1], cv2.INTER_LINEAR)
    values = np.median(values.reshape(pieces, -1, len(offsets), 3), axis=1)
    total = np.cumsum(np.pad(values, ((0, 0), (1, 0), (0, 0))), axis=1)
    means = (total[:, near:] - total[:, :-near]) / near
    change = np.linalg.norm(means[:, near:] - means[:, :-near], axis=2)  # between two halves
    if change.shape[1] < 3 * near:
        return None
    # A shadow changes slowly, so it is as strong a little beside.
    beside = np.minimum(np.roll(change, near, axis=1), np.roll(change, -near, axis=1))
    sharp = (change - beside)[:, near:-near]
    best = int(np.median(sharp, axis=0).argmax())
    around = sharp[:, max(0, best - 2) : best + 3]
    is_seen = around.max(axis=1) > FAINT
    if is_seen.mean() < 0.8:
        return None
    middle = best + 2 * near  # its place in ``values``
    inside, outside = values[:, : middle - near + 1], values[:, middle + near : middle + 3 * near]
    lightness, *tint = np.median(inside, axis=(0, 1))
    if lightness < least or np.hypot(*tint) > PAPER_TINT:
        return None
    is_plain = all(np.ptp(part, axis=1).max(axis=1).mean() < PLAIN for part in (inside, outside))
    if (
        not is_plain
        or np.median(np.abs(inside.mean(axis=1) - outside.mean(axis=1)).max(axis=1)) > 12
    ):
        return None
    exact = around.argmax(axis=1) + max(0, best - 2) + 2 * near + offsets[0] - 0.5
    fit = np.polyfit((np.arange(pieces) + 0.5)[is_seen] / pieces, exact[is_seen], 1)
    return float(np.polyval(fit, 0)), float(np.polyval(fit, 1))


# --- Which of them are photos ------------------------------------------------------------


def _mask(corners: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    return cv2.fillConvexPoly(np.zeros(shape[:2], np.uint8), np.rint(corners).astype(np.int32), 1)


def _shared(one: Paper, other: Paper) -> float:
    pair = (paper.corners.astype(np.float32) for paper in (one, other))
    return float(cv2.intersectConvexConvex(*pair)[0])


def _margins(outer: Paper, inner: Paper) -> np.ndarray:
    """How far the sides of one are inside those of the other, compared to its shorter side."""
    found, lengths = [], []
    for n in range(4):
        start, end = outer.corners[n], outer.corners[(n + 1) % 4]
        along = (end - start) / np.linalg.norm(end - start)
        inwards = np.array([-along[1], along[0]])
        found.append(((inner.corners - start) @ inwards).min())
        lengths.append(np.linalg.norm(end - start))
    return np.array(found) / min(lengths)


def _is_page(lab: np.ndarray, outer: Paper, inner: list[Paper]) -> bool:
    """Whether something with photos on it is the page of an album or a sheet, and not a photo.

    A print with a border has one picture in it, and the border is about the same at every side.
    Otherwise there is nothing but paper around the photos on a page. In a photo there may be a
    window or a sign as well, but hardly ever with nothing around it.
    """
    if len(inner) == 1:
        margins = _margins(outer, inner[0])
        if margins.max() < WIDEST_BORDER and np.ptp(margins) < 0.6 * margins.max() + 0.03:
            return False
        if inner[0].area < LEAST_ON_PAGE * outer.area:
            return False
    return _plain_share(lab, outer.corners, inner, PLAIN) > 0.85


def _plain_share(lab: np.ndarray, outer: np.ndarray, inner: list[Paper], tolerance: float) -> float:
    """How much of what lies around some photos has the same colour, 1 if there is nothing."""
    near = max(2, round(0.01 * max(lab.shape)))
    room = np.ones((2 * near + 1,) * 2, np.uint8)
    rest = cv2.erode(_mask(outer, lab.shape), room, borderValue=0)
    for paper in inner:
        rest[cv2.dilate(_mask(paper.corners, lab.shape), room) > 0] = 0
    y, x = np.nonzero(rest)
    if len(y) < 50:
        return 1.0  # they cover all of it
    step = max(1, len(y) // 4000)
    y, x = y[::step], x[::step]
    colours = lab[y, x]
    # The light changes slowly over a page.
    across, down = x / lab.shape[1] - 0.5, y / lab.shape[0] - 0.5
    terms = np.stack([np.ones(len(x)), across, down, across**2, down**2, across * down], axis=1)
    is_plain = np.abs(colours - np.median(colours, axis=0)).max(axis=1) < 15
    for _ in range(4):
        if is_plain.sum() < 20:
            return 0.0
        fit = np.linalg.lstsq(terms[is_plain], colours[is_plain], rcond=None)[0]
        is_plain = np.abs(colours - terms @ fit).max(axis=1) < tolerance
    return float(is_plain.mean())


def _chosen(lab: np.ndarray, papers: list[Paper]) -> list[Paper]:
    """The photos among everything that has four edges, which may lie in each other."""
    papers = sorted(papers, key=lambda paper: paper.support, reverse=True)
    single: list[Paper] = []
    same = SAME * max(lab.shape)
    for paper in papers:
        # One with a doubtful edge is never better than nearly the same one without a doubt.
        is_worse = any(
            paper.support < SURE <= other.support
            and _shared(paper, other) > ALIKE * max(paper.area, other.area)
            for other in single
        )
        is_new = all(np.abs(paper.corners - other.corners).max() > same for other in single)
        if is_new and not is_worse:
            single.append(paper)
    single.sort(key=lambda paper: paper.area, reverse=True)

    def inside(outer: Paper, others: list[Paper]) -> list[Paper]:
        return [one for one in others if one is not outer and _shared(outer, one) > 0.9 * one.area]

    def look(candidates: list[Paper]) -> list[Paper]:
        found: list[Paper] = []
        for paper in candidates:
            if any(_shared(paper, other) > 0.1 * min(paper.area, other.area) for other in found):
                continue
            within = inside(paper, candidates)
            largest = [one for one in within if not any(one in inside(o, within) for o in within)]
            large = [one for one in largest if one.area > 0.03 * paper.area]
            if large and _is_page(lab, paper, large):
                found += look(within)
            else:
                found.append(paper)
        return found

    return look(single)


def _left_over(
    outlines: list[np.ndarray], papers: list[np.ndarray], shape: tuple[int, ...]
) -> list[np.ndarray]:
    """What lies beside the photos and may be another one, although its edges are not clear.

    ``papers`` are the corners of the photos. Returns the corners of the boxes around the others.
    """
    taken = np.zeros(shape[:2], np.uint8)
    for corners in papers:
        taken |= _mask(corners, shape)
    near = max(3, round(0.012 * max(shape[:2])))
    taken = cv2.dilate(taken, np.ones((2 * near + 1,) * 2, np.uint8))
    boxes = []
    for outline in outlines:
        (_, sides, _), area = cv2.minAreaRect(outline), cv2.contourArea(outline)
        is_compact = area > FILLED * sides[0] * sides[1] and max(sides) < LONGEST * min(sides)
        if not is_compact or min(sides) < SHORTEST * max(shape[:2]):
            continue
        own = cv2.drawContours(np.zeros(shape[:2], np.uint8), [outline], -1, 1, cv2.FILLED)
        if (own & taken).sum() < 0.1 * own.sum():
            boxes.append(cv2.boxPoints(cv2.minAreaRect(outline)).astype(np.float64))
    # What is seen only with one tolerance is nothing but the grain of the table.
    size = 0.03 * max(shape[:2])
    return [
        box
        for n, box in enumerate(boxes)
        if sum(np.abs(ordered(box) - ordered(other)).max() < size for other in boxes) > 1
        and not any(
            np.linalg.norm(box.mean(axis=0) - other.mean(axis=0)) < size for other in boxes[:n]
        )
    ]


@dataclass(frozen=True, eq=False)
class Seen:
    """What lies on the table."""

    papers: list[Paper]  # from left to right
    others: list[np.ndarray]  # corners of what may be more of them, without clear edges


def find(picture: np.ndarray) -> list[Paper]:
    """All photos in a picture, from left to right. Without any if there is no clear edge."""
    return look(picture).papers


def look(picture: np.ndarray) -> Seen:
    """The same, and what may be another photo."""
    rough, scale = _lab(picture, ROUGH)
    fine, fine_scale = _lab(picture, FINE)
    fine = cv2.GaussianBlur(fine, (0, 0), 0.8)
    reach = round(REACH * max(fine.shape))
    found: list[Paper] = []
    outlines = _objects(rough)
    for outline in outlines:
        corners = _four_sided(outline, rough.shape)
        if corners is None:
            continue
        corners = (corners + 0.5) * fine_scale / scale - 0.5
        if any(np.abs(corners - paper.corners).max() < 1.5 for paper in found):
            continue
        is_new = True
        for _ in range(2):
            moved, support = _refined(fine, corners, reach)
            if not _is_plausible(moved, fine.shape):
                is_new = False
                break
            corners = ordered(moved)
        if is_new and support.min() >= SEEN:
            found.append(Paper(corners, float(support.min())))
    chosen = _chosen(fine, found)
    limit = np.array(fine.shape[1::-1]) - 1
    whole = np.array([(0, 0), (limit[0], 0), limit, (0, limit[1])], float)
    is_small = sum(paper.area for paper in chosen) < LEAST_ALONE * limit.prod()
    if is_small and _plain_share(fine, whole, chosen, GRAIN) < 0.95:
        return Seen([], [])  # a photo may fill the picture, and this is only a window or a sign
    papers = []
    for paper in chosen:
        if paper.is_sure:
            paper = _with_border(fine, paper)
        corners = paper.corners
        is_cut = bool(corners.min() < 2 or (corners > limit - 2).any())
        exact = (corners + 0.5) / fine_scale - 0.5
        papers.append(replace(paper, corners=exact, is_cut_off=is_cut))
    papers.sort(key=lambda paper: tuple(paper.corners.mean(axis=0)))
    taken = [(paper.corners + 0.5) * scale - 0.5 for paper in papers]
    others = _left_over(outlines, taken, rough.shape) if papers else []
    return Seen(papers, [(corners + 0.5) / scale - 0.5 for corners in others])


def likely(picture: np.ndarray) -> np.ndarray:
    """The corners of the place where something lies, if no clear edges were found.

    It is rather too large than too small, in the worst case it is the whole picture.
    """
    rough, scale = _lab(picture, ROUGH)
    height, width = rough.shape[:2]
    whole = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], float)
    outlines = [one for one in _objects(rough) if cv2.contourArea(one) > 0.1 * height * width]
    if outlines:
        points = np.concatenate(outlines)[:, 0]
        room = ROOM * max(height, width)
        limit = np.array([width - 1, height - 1])
        first = np.clip(points.min(axis=0) - room, 0, limit)
        last = np.clip(points.max(axis=0) + room, 0, limit)
        whole = np.array([first, (last[0], first[1]), last, (first[0], last[1])])
    return (whole + 0.5) / scale - 0.5


# --- How a tilted picture is straightened --------------------------------------------------


def shape_of(corners: np.ndarray, middle: np.ndarray, focal: float) -> float:
    """Width of a rectangle compared to its height, from how it looks in the picture.

    ``middle`` is that of the picture and ``focal`` the focal length, both in pixels.
    """
    square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    centred = ((corners - middle) / focal).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(square, centred)
    across, down = (np.linalg.norm(matrix[:, n]) for n in (0, 1))
    return float(across / down)


def longest_sides(corners: np.ndarray) -> tuple[float, float]:
    """Pixels across and down with which nothing of a tilted rectangle gets lost."""
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    return float(max(sides[0], sides[2])), float(max(sides[1], sides[3]))


def tilt_of(corners: np.ndarray) -> float:
    """How far the corners differ from right angles at most, in degrees."""
    sides = np.roll(corners, -1, axis=0) - corners
    along = sides / np.linalg.norm(sides, axis=1)[:, None]
    products = (along * np.roll(along, -1, axis=0)).sum(axis=1)
    return math.degrees(float(np.arcsin(np.clip(np.abs(products), 0, 1)).max()))
