"""Paper photos that were taken with a camera instead of a scanner.

The file of the camera is never changed. The sidecar says which part of it shows the photo, as the
four corners of a tilted rectangle, and everything else is calculated when it is read. What comes
out looks like a scan: straight, with a little of the table around it.

A white sheet of A4 paper that was photographed once tells where a mm is, how the light falls on the
table and which colour it has.
"""

import base64
import math
import struct
import zlib
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from photo_scanner import images, papers, processing
from photo_scanner.images import MM_PER_INCH
from photo_scanner.papers import Paper
from photo_scanner.processing import Geometry, LightField, Scan
from photo_scanner.raw import Shot

SHEET = (297.0, 210.0)  # mm, A4
SHEET_SHAPE = 0.04  # that its sides may differ from this
SHEET_EDGE = 5  # mm, not used to measure the light
LEAST_SHEET = 0.1  # share of the picture that it covers at least
USUAL_SIZE = 150.0  # mm, longer side of a photo whose size is not known
MARGIN = 0.05  # of the table around a photo, compared to its longer side
LEAST_MARGIN = 4.0  # mm
MISFIT = 2.0  # degrees that a photo may differ from a rectangle if the camera has not moved
LIGHT_STEP, SHEET_STEP = 8.0, 4.0  # mm between two values of the light
LIGHT_UNIT = 20_000  # they are kept as whole numbers
WHITE = 0.93  # display value of the brightest paper while its edges are looked for
LID = (0.942, 0.950, 0.944)  # what is put around a photo then, like in a scanner
SHADOW, SHADOW_MM = 0.35, 0.4  # a dark line at the edge of the paper, like in a scanner
INCHES = 1 / MM_PER_INCH


class NoSheetError(ValueError):
    """There is no whole sheet of A4 paper in the picture."""


@dataclass(frozen=True)
class Setup:
    """What the white sheet has shown. It holds for the same camera with the same focal length."""

    camera: str
    focal: float  # mm
    pixels: tuple[int, int]  # width and height of its pictures
    is_raw: bool  # a JPG of the same camera has other colours
    measured: str
    to_table: np.ndarray = field(repr=False)  # 3 x 3, from pixels to mm on the table
    light: LightField = field(repr=False)
    origin: tuple[float, float] = (0.0, 0.0)  # mm, where the values of the light begin

    @property
    def dpi(self) -> int:
        """In the middle of the picture."""
        middle = np.array([[self.pixels[0] / 2, self.pixels[1] / 2]])
        return round(_density(self.to_table, middle) * MM_PER_INCH)

    def fits(self, shot: Shot, pixels: tuple[int, int], is_raw: bool) -> bool:
        is_camera = (shot.camera, shot.focal) == (self.camera, self.focal)
        return is_camera and pixels == self.pixels and is_raw == self.is_raw


@dataclass(frozen=True)
class View:
    """Where a photo is in the file of a camera."""

    corners: np.ndarray  # 4 x 2, in pixels of the file, those of what is shown as the scan
    pixels: tuple[int, int]  # width and height of this
    dpi: int
    position: tuple[float, float]  # mm
    paper: np.ndarray | None = None  # 4 x 2 in mm, the corners of the photo, if they are clear
    light: LightField | None = None
    has_size: bool = False  # the resolution is only a guess otherwise
    is_unsure: bool = False
    is_cut_off: bool = False
    has_more: bool = False  # beside the photo there may be another one, and it is shown as well

    @property
    def area(self) -> float:
        return self.pixels[0] * self.pixels[1] / self.dpi**2


@dataclass
class Photographed(Scan):
    """A photo in the file of a camera, straightened like a scan."""

    paper: np.ndarray | None = None
    is_unclear: bool = False


# --- From pixels to mm -------------------------------------------------------------------


def _moved(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.float64(points)[None], np.float64(matrix))[0]


def _rectangle(width: float, height: float, room: float = 0.0) -> np.ndarray:
    left, top, right, bottom = -room, -room, width + room, height + room
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]])


def _matrix(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    return cv2.getPerspectiveTransform(np.float32(source), np.float32(target))


def _density(to_table: np.ndarray, points: np.ndarray) -> float:
    """Pixels for a mm, where there are most of them."""
    here = _moved(points, to_table)
    found = []
    for step in ((1.0, 0.0), (0.0, 1.0)):
        there = _moved(points + step, to_table)
        found.append(1 / np.linalg.norm(there - here, axis=1).min())
    return float(max(found))


def _sides(corners: np.ndarray) -> tuple[float, float]:
    """Width and height, both the mean of two sides."""
    lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    return float(lengths[0] + lengths[2]) / 2, float(lengths[1] + lengths[3]) / 2


# --- Where the photos are ----------------------------------------------------------------


def views(picture: np.ndarray, shot: Shot, setup: Setup | None) -> list[View]:
    """The photos in the picture of a camera, from left to right. There is always at least one."""
    height, width = picture.shape[:2]
    seen = papers.look(picture)
    found = seen.papers
    if not found:
        corners = papers.likely(picture)
        whole = Paper(papers.ordered(corners), 0.0)
        return [_around(whole, 1 / _usual_density([whole]), setup)]
    middle, density = np.array([width, height]) / 2, _usual_density(found)
    largest, result = max(found, key=lambda paper: paper.area), []
    for paper in found:
        others = seen.others if paper is largest else []  # somebody can separate them there
        paper = replace(paper, corners=papers.held(paper.corners, shot.orientation))
        if not paper.is_sure:
            result.append(_around(paper, 1 / density, setup, others))
            continue
        view = _on_table(paper, setup, others) if setup else None
        is_misfit = bool(setup) and not view
        focal = shot.focal_pixels
        result.append(view or _by_corners(paper, middle, focal, density, is_misfit, others))
    return result


def _usual_density(found: list[Paper]) -> float:
    """Pixels for a mm if the largest photo has the usual size."""
    return max(max(papers.longest_sides(paper.corners)) for paper in found) / USUAL_SIZE


def _margin(width: float, height: float) -> float:
    return max(LEAST_MARGIN, MARGIN * max(width, height))


def _view(
    to_mm: np.ndarray,
    width: float,
    height: float,
    others: list[np.ndarray],
    paper: np.ndarray | None = None,
    setup: Setup | None = None,
    **details: object,
) -> View:
    """What is shown of a photo that lies at 0, 0 after ``to_mm``, with some room around it and
    with the ``others``, which are corners in the file. ``paper`` are those of the photo in mm."""
    to_file, room = np.linalg.inv(to_mm), _margin(width, height)
    points = np.concatenate([_rectangle(width, height), *(_moved(one, to_mm) for one in others)])
    first, last = points.min(axis=0) - room, points.max(axis=0) + room
    dpi = math.ceil(_density(to_mm, _moved(_rectangle(width, height), to_file)) * MM_PER_INCH)
    light = None
    if setup:  # the way from here to the file and from there to the table
        light = _sampled(
            setup.light, setup.origin, setup.to_table @ to_file, *first, *(last - first)
        )
    return View(
        _moved(_rectangle(*(last - first)) + first, to_file),
        tuple(round(side * INCHES * dpi) for side in last - first),
        dpi,
        paper=None if paper is None else paper - first,
        light=light,
        has_more=bool(others),
        **details,
    )


def _by_corners(
    paper: Paper,
    middle: np.ndarray,
    focal: float,
    density: float,
    is_misfit: bool,
    others: list[np.ndarray],
) -> View:
    """The corners of a photo show how the camera was tilted, but not how large the photo is."""
    shape = papers.shape_of(paper.corners, middle, focal or papers.FINE)
    longer = max(papers.longest_sides(paper.corners)) / density
    width, height = (longer, longer / shape) if shape > 1 else (longer * shape, longer)
    own = _rectangle(width, height)
    details = {"position": tuple(paper.corners.min(axis=0) / density), "is_unsure": is_misfit}
    return _view(_matrix(paper.corners, own), width, height, others, own, **details)


def _on_table(paper: Paper, setup: Setup, others: list[np.ndarray]) -> View | None:
    """With the white sheet. None if the camera does not hang there any more."""
    there = _moved(paper.corners, setup.to_table)
    if papers.tilt_of(there) > MISFIT:
        return None
    width, height = _sides(there)
    across = there[1] - there[0] + there[2] - there[3]
    turn = math.atan2(across[1], across[0])
    cos, sin = math.cos(turn), math.sin(turn)
    x, y = there.mean(axis=0)
    # The photo becomes straight, and its middle stays where it is.
    straight = np.array(
        [
            [cos, sin, width / 2 - cos * x - sin * y],
            [-sin, cos, height / 2 + sin * x - cos * y],
            [0, 0, 1],
        ]
    )
    to_mm, own = straight @ setup.to_table, _moved(there, straight)
    details = {"position": tuple(there.min(axis=0)), "has_size": True}
    return _view(to_mm, width, height, others, own, setup, **details)


def _around(
    paper: Paper, mm: float, setup: Setup | None, others: list[np.ndarray] | None = None
) -> View:
    """It is not clear where the photo ends, so more is shown and nothing is straightened, unless
    the white sheet tells how. ``mm`` is the size of a pixel then."""
    to_mm = setup.to_table if setup else np.diag([mm, mm, 1.0])
    there = _moved(paper.corners, to_mm)
    first, last = there.min(axis=0), there.max(axis=0)
    width, height = last - first
    shift = np.array([[1, 0, -first[0]], [0, 1, -first[1]], [0, 0, 1.0]])
    details = {"position": tuple(first), "has_size": bool(setup), "is_unsure": True}
    details |= {"is_cut_off": paper.is_cut_off}
    return _view(shift @ to_mm, width, height, others or [], setup=setup, **details)


# --- Reading the file ----------------------------------------------------------------------


def straightened(picture: np.ndarray, corners: list[float], pixels: list[int]) -> np.ndarray:
    """What is shown as the scan, from the picture of the camera."""
    width, height = pixels
    to_file = _matrix(_rectangle(width, height) - 0.5, np.reshape(corners, (4, 2)))
    flags = cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP
    result = cv2.warpPerspective(
        picture, to_file, (width, height), flags=flags, borderMode=cv2.BORDER_REPLICATE
    )
    return result if result.ndim == 3 else result[..., None]


def details(view: View) -> dict:
    """For the sidecar."""
    found = {
        "dpi": [view.dpi, view.dpi],
        "position_mm": [round(float(value), 2) for value in view.position],
        "size_mm": [round(side / view.dpi * MM_PER_INCH, 1) for side in view.pixels],
        "view": [round(float(value), 2) for value in view.corners.ravel()],
        "pixels": list(view.pixels),
    }
    if view.paper is not None:
        found["paper_mm"] = [round(float(value), 3) for value in view.paper.ravel()]
    if view.light:
        found["light"] = packed(view.light)
    if not view.has_size:
        found["no_size"] = True
    if view.is_unsure:
        found["unclear"] = True
    if view.is_cut_off:
        found["cut_off"] = True
    if view.has_more:
        found["more"] = True
    return found


def scan_of(image: np.ndarray, entry: dict, light: bool) -> Photographed:
    """``image`` is what ``straightened`` has returned for this entry, in any resolution."""
    paper = entry.get("paper_mm")
    return Photographed(
        image,
        tuple(entry["dpi"]),
        light=unpacked(entry["light"]) if light and entry.get("light") else None,
        has_size=not entry.get("no_size"),
        paper=np.reshape(paper, (4, 2)) if paper else None,
        is_unclear=bool(entry.get("unclear")),
    )


def shown(picture: np.ndarray, entry: dict) -> np.ndarray:
    """The file of a camera as the scan or note that it stands for."""
    image = straightened(picture, entry["view"], entry["pixels"])
    if entry.get("finished"):
        image = _evenly_lit(image, entry)
    return images.turned(image, -entry.get("turn", 0) // 90)


def _evenly_lit(image: np.ndarray, entry: dict) -> np.ndarray:
    scan = scan_of(image, entry, light=True)
    if scan.light:
        height, width = image.shape[:2]
        even = np.empty_like(image)
        for top in range(0, height, processing.TILE):
            rows = top, min(height, top + processing.TILE)
            part = images.encode(scan.linear(0, width, *rows))
            even[slice(*rows)] = images.to_bits(part, image.itemsize * 8)
        image = even
    return image


def cropped(entry: dict, geometry: Geometry) -> dict:
    """The entry of a note, that shows only what is inside the crop."""
    left, top, width, height = geometry.crop
    dpi = entry["dpi"][0]
    sides = [side / dpi * MM_PER_INCH for side in entry["pixels"]]
    centre = np.array(sides) / 2
    turn = math.radians(-geometry.angle)
    cos, sin = math.cos(turn), math.sin(turn)
    x, y = centre + np.array([[cos, -sin], [sin, cos]]) @ (np.array([left, top]) - centre)
    to_scan = np.array([[cos, -sin, x], [sin, cos, y], [0, 0, 1]])
    to_file = _matrix(_rectangle(*sides), np.reshape(entry["view"], (4, 2)))
    light = None
    if entry.get("light"):
        light = _sampled(unpacked(entry["light"]), (0, 0), to_scan, 0, 0, width, height)
    paper = None
    if entry.get("paper_mm"):
        paper = _moved(np.reshape(entry["paper_mm"], (4, 2)), np.linalg.inv(to_scan))
    pixels = tuple(max(1, round(side * INCHES * dpi)) for side in (width, height))
    corners = _moved(_moved(_rectangle(width, height), to_scan), to_file)
    details_of = {"has_size": not entry.get("no_size"), "is_unsure": bool(entry.get("unclear"))}
    view = View(corners, pixels, dpi, tuple(entry["position_mm"]), paper, light, **details_of)
    kept = ("scanned", "capture", "original", "color", "depth", "scanner", "camera_setup")
    return {key: entry[key] for key in kept if key in entry} | details(view) | {"finished": True}


# --- Edges of the photo --------------------------------------------------------------------


def find_geometry(scan: Photographed, cut_border: bool) -> Geometry:
    """Like for a scan. For this the photo is put on the white lid of a scanner."""
    if scan.paper is None:
        return Geometry(0.0, (0.0, 0.0, scan.width, scan.height), is_unsure=True)
    dpi = processing.ANALYSIS_DPI
    linear = images.decode((scan.overview(dpi) * 65535).astype(np.uint16))
    px = dpi / MM_PER_INCH
    height, width = linear.shape[:2]
    corners = scan.paper * px - 0.5
    inside = np.zeros((height, width), np.float32)
    cv2.fillConvexPoly(inside, np.rint(corners * 16).astype(np.int32), 1.0, cv2.LINE_AA, 4)
    # The camera may have exposed the paper as grey, but only bright paper counts as a border.
    level = np.percentile(linear[inside > 0.99].max(axis=1), 98)
    linear = np.clip(linear / max(level, 1e-3) * _linear(WHITE), 0, 1)
    shown = images.to_float(images.encode(linear))
    around = cv2.dilate(inside, np.ones((2 * round(SHADOW_MM * px) + 1,) * 2, np.uint8))
    lid = np.float32(LID[: linear.shape[2]]) * (1 - SHADOW * around[..., None])
    placed = shown * inside[..., None] + lid * (1 - inside[..., None])
    samples = (np.clip(placed, 0, 1) * 65535).astype(np.uint16)
    found = processing.find_geometry(Scan(samples, (dpi, dpi)), cut_border)
    return replace(found, is_whole=False, is_unsure=found.is_unsure or scan.is_unclear)


def _linear(value: float) -> float:
    return float(images.decode(np.array([round(value * 65535)], np.uint16))[0])


# --- Several photos in what is shown as a scan ------------------------------------------------


def _parts_of(scan: Photographed) -> list[Paper]:
    return papers.find(scan.image)


def apart(scan: Photographed, entry: dict, line: list[tuple[float, float]] | None) -> list[dict]:
    """The entries of the photos in a scan, the largest comes first.

    ``line`` are two points from 0 to 1 across and down, if somebody has drawn it between them.
    """
    found = [paper for paper in papers.find(scan.image) if paper.is_sure]
    height, width = scan.image.shape[:2]
    if line:
        (x, y), (other_x, other_y) = ((a * width, b * height) for a, b in line)
        normal = np.array([y - other_y, other_x - x])
        sides = []
        for sign in (1, -1):
            depth = [sign * (paper.corners - (x, y)) @ normal for paper in found]
            own = [p for p, d in zip(found, depth, strict=True) if d.min() > -0.1 * d.max()]
            if own:
                sides.append(max(own, key=lambda paper: paper.area))
            elif half := _half(width, height, np.array([x, y]), sign * normal):
                sides.append(half)
        found = sides
    if len(found) < 2:
        return []
    parts = [_part(scan, entry, paper) for paper in found]
    return sorted(parts, key=lambda part: math.prod(part["pixels"]), reverse=True)


def _half(width: int, height: int, point: np.ndarray, side: np.ndarray) -> Paper | None:
    """What is on one side of a line."""
    corners, points = _rectangle(width - 1, height - 1), []
    depth = (corners - point) @ side
    for n in range(4):
        one, other = depth[n - 1], depth[n]
        if one * other < 0:
            points.append(corners[n - 1] + (corners[n] - corners[n - 1]) * one / (one - other))
        if other >= 0:
            points.append(corners[n])
    if len(points) < 3:
        return None
    first, last = np.min(points, axis=0), np.max(points, axis=0)
    return Paper(np.array([first, (last[0], first[1]), last, (first[0], last[1])]), 0.0)


def _part(scan: Photographed, entry: dict, paper: Paper) -> dict:
    """The entry of one of the photos in a scan, which is straight already."""
    px = scan.dpi[0] / MM_PER_INCH
    there = (paper.corners + 0.5) / px
    first, last = there.min(axis=0), there.max(axis=0)
    width, height = last - first
    room = _margin(width, height) if paper.is_sure else 0.0
    edges = _rectangle(width, height, room) + first
    pixels = tuple(round((side + 2 * room) * px) for side in (width, height))
    whole = _rectangle(entry["pixels"][0] / px, entry["pixels"][1] / px)
    to_file = _matrix(whole, np.reshape(entry["view"], (4, 2)))
    light = None
    if entry.get("light"):
        known = unpacked(entry["light"])
        light = _sampled(known, (0, 0), np.eye(3), *(first - room), *(last - first + 2 * room))
    left, top = entry["position_mm"]
    view = View(
        _moved(edges, to_file),
        pixels,
        scan.dpi[0],
        (left + first[0], top + first[1]),
        there - first + room if paper.is_sure else None,
        light,
        scan.has_size,
        not paper.is_sure,
    )
    return details(view)


# --- The white sheet -----------------------------------------------------------------------


def set_up(
    picture: np.ndarray, shot: Shot, is_raw: bool, measured: str
) -> tuple[Setup, np.ndarray]:
    """What a picture of a white sheet of A4 paper shows. Also returns the corners of the sheet."""
    height, width = picture.shape[:2]
    middle = np.array([width, height]) / 2
    sheets = []
    for paper in papers.find(picture):
        shape = papers.shape_of(
            paper.corners, middle, shot.focal_pixels or 1.2 * max(width, height)
        )
        wanted = SHEET[0] / SHEET[1] if shape > 1 else SHEET[1] / SHEET[0]
        is_large = paper.area > LEAST_SHEET * width * height
        if paper.is_sure and is_large and abs(shape / wanted - 1) < SHEET_SHAPE:
            sheets.append((paper, shape > 1))
    if not sheets:
        raise NoSheetError("no sheet of A4 paper")
    paper, is_wide = max(sheets, key=lambda one: one[0].area)
    size = SHEET if is_wide else SHEET[::-1]
    to_table = _matrix(paper.corners, _rectangle(*size))
    light, origin = _light_on(picture, to_table, size)
    pixels = width, height
    setup = Setup(shot.camera, shot.focal, pixels, is_raw, measured, to_table, light, origin)
    return setup, paper.corners


def _light_on(
    picture: np.ndarray, to_table: np.ndarray, size: tuple[float, float]
) -> tuple[LightField, tuple[float, float]]:
    """How bright the table is everywhere in the picture, compared to the middle of the sheet."""
    height, width = picture.shape[:2]
    seen = _moved(_rectangle(width, height), to_table)
    first = np.maximum(seen.min(axis=0), -np.array(size))  # not too far if it was tilted
    last = np.minimum(seen.max(axis=0), 2 * np.array(size))
    columns, rows = (max(2, math.ceil(side / SHEET_STEP)) for side in last - first)
    fine = 4  # samples for every value, across and down
    scale = fine / SHEET_STEP
    to_grid = np.array([[scale, 0, -first[0] * scale], [0, scale, -first[1] * scale], [0, 0, 1]])
    small = cv2.warpPerspective(
        cv2.blur(picture, (5, 5)),
        to_grid @ to_table,
        (columns * fine, rows * fine),
        flags=cv2.INTER_AREA,
    )
    linear = images.decode(small).reshape(*small.shape[:2], -1)
    edges = _rectangle(size[0] - 2 * SHEET_EDGE, size[1] - 2 * SHEET_EDGE) + SHEET_EDGE
    mask = np.zeros(linear.shape[:2], np.float32)
    cv2.fillConvexPoly(mask, np.rint((edges - first) * scale).astype(np.int32), 1.0)
    level = np.median(linear[mask > 0], axis=0)
    mask *= (np.abs(linear / level - 1) < 0.6).all(axis=2)  # a spot on the sheet does not count
    values, known = np.zeros_like(linear), np.zeros(linear.shape[:2], bool)
    sigma = 1.5 * fine
    while not known.all() and sigma < 4 * max(mask.shape):  # beside the sheet it goes on evenly
        weight = cv2.GaussianBlur(mask, (0, 0), sigma)
        smooth = [cv2.GaussianBlur(linear[..., n] * mask, (0, 0), sigma) for n in range(len(level))]
        is_new = ~known & (weight > 0.15)
        values[is_new] = (np.dstack(smooth) / np.maximum(weight, 1e-6)[..., None])[is_new]
        known |= is_new
        sigma *= 1.6
    values[~known] = level
    values = images.resize(values.astype(np.float32), columns, rows) / level.mean()
    return LightField(values, SHEET_STEP), (float(first[0]), float(first[1]))


def _sampled(
    light: LightField,
    origin: tuple[float, float],
    to_table: np.ndarray,
    left: float,
    top: float,
    width: float,
    height: float,
) -> LightField:
    """The part of the light that belongs to a rectangle, after it was moved by ``to_table``."""
    columns, rows = (max(2, math.ceil(side / LIGHT_STEP)) for side in (width, height))
    x, y = np.meshgrid(*((np.arange(n) + 0.5) * LIGHT_STEP for n in (columns, rows)))
    points = np.stack([x.ravel() + left, y.ravel() + top], axis=1)
    places = ((_moved(points, to_table) - origin) / light.step - 0.5).astype(np.float32)
    across, down = (places[:, n].reshape(rows, columns) for n in (0, 1))
    values = cv2.remap(
        light.values, across, down, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return LightField(values.reshape(rows, columns, -1), LIGHT_STEP)


def packed(light: LightField) -> str:
    """As text for the sidecar."""
    rows, columns, channels = light.values.shape
    steps = np.rint(np.clip(light.values * LIGHT_UNIT, 1, 65535)).astype("<u2")
    header = struct.pack("<HHHf", rows, columns, channels, light.step)
    return base64.b64encode(header + zlib.compress(steps.tobytes(), 9)).decode()


def unpacked(text: str) -> LightField:
    content = base64.b64decode(text)
    size = struct.calcsize("<HHHf")
    *shape, step = struct.unpack("<HHHf", content[:size])
    steps = np.frombuffer(zlib.decompress(content[size:]), "<u2").reshape(shape)
    return LightField(steps.astype(np.float32) / LIGHT_UNIT, step)
