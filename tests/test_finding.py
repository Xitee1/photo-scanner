"""Photos on the glass, also close together. They are drawn in the resolution of a preview."""

import cv2
import numpy as np
import pytest

from photo_scanner import finding, processing
from photo_scanner.scanner import Area
from tests.conftest import (
    LID,
    PAPER,
    WHITE_PAGE,
    WHITE_PAPER,
    draw_photo,
    draw_snow,
    lay_out,
)

GLASS = Area(0, 0, 216, 297)
FIRST, OTHER, WIDE = draw_photo(100, 75), draw_photo(100, 75, seed=7), draw_photo(130, 90, border=0)
HIGH = draw_photo(75, 100)
OTHER_WIDE = draw_photo(138, 90, seed=2)


def sizes(*photos: tuple) -> list[tuple[int, int]]:
    found = finding.find_photos(lay_out(*photos), 100)
    assert not any(one.is_unclear for one in found)
    return [(round(one.area.width), round(one.area.height)) for one in found]


def drop(angle: float, width: float = 100) -> float:
    """How much lower one end of an edge lies than its middle."""
    return width / 2 * np.sin(np.radians(angle))


def test_empty_glass():
    assert finding.find_photos(lay_out(), 100) == []


@pytest.mark.parametrize("gap", [1.5, 3, 6])
@pytest.mark.parametrize("angle", [0, 2])
@pytest.mark.parametrize("border", [0, 4])
def test_one_below_the_other(gap, angle, border):
    first, other = (draw_photo(100, 75, border, seed=seed) for seed in (1, 7))
    middle = 60 + 75 + gap + drop(angle)
    found = sizes((first, 80, 60, 0), (other, 80, middle, angle))
    assert len(found) == 2
    assert all(size == pytest.approx((101, 77), abs=4) for size in found)


@pytest.mark.parametrize("gap", [1.5, 6])
def test_beside_each_other(gap):
    found = sizes((HIGH, 50, 80, 0), (draw_photo(90, 130, 0), 50 + 37.5 + 45 + gap, 90, 0))
    assert found == [pytest.approx((76, 101), abs=2), pytest.approx((91, 131), abs=2)]


def test_three_and_all_turned():
    small = draw_photo(75, 75)
    assert len(sizes((small, 40, 60, 0), (HIGH, 117, 60, 0), (FIRST, 60, 150.5, 1))) == 3
    a = np.radians(20)
    lower = 80 - 77 * np.sin(a), 80 + 77 * np.cos(a), 20
    assert len(sizes((FIRST, 80, 80, 20), (OTHER, *lower))) == 2


def bright(where: slice, colour: tuple, border: float) -> np.ndarray:
    photo = draw_photo(100, 70, border)
    edge = round(border / 25.4 * 300)
    photo[where, edge : photo.shape[1] - edge] = colour
    return photo


@pytest.mark.parametrize("border", [0, 4])
@pytest.mark.parametrize("colour", [LID, PAPER, (1, 1, 1), (0.88, 0.88, 0.88)])
@pytest.mark.parametrize("where", [slice(370, 430), slice(47, 290)], ids=["across", "sky"])
def test_single_photo_does_not_fall_apart(border, colour, where):
    found = finding.find_photos(lay_out((bright(where, colour, border), 80, 100, 1.3)), 100)
    assert len(found) == 1
    assert found[0].area.width == pytest.approx(102, abs=2)


@pytest.mark.parametrize("border", [4, 5, 8])
@pytest.mark.parametrize("angle", [0, 2, 20])
def test_white_border_like_the_lid(border, angle):
    photo = draw_photo(110, 80, border)
    white = np.all(photo == np.float32(PAPER), axis=2)
    photo[white] = (0.96, 0.965, 0.96)
    (found,) = finding.find_photos(lay_out((photo, 80, 100, angle)), 100)
    assert not found.is_unclear
    corners = np.array(found.corners)
    sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    assert sorted(sides) == pytest.approx([80, 80, 110, 110], abs=4)


@pytest.mark.parametrize(
    ("other", "x", "y", "angle"),
    [
        (WIDE, 80, 60 + 37.5 + 45, 0),  # wider
        (WIDE, 95, 60 + 37.5 + 45, 0),  # wider, with the same left edge
        (OTHER, 110, 60 + 75, 0),  # moved to the side
        (OTHER, 110, 60 + 70, 0),  # and covered a little
        (OTHER, 80, 60 + 75 + drop(3), 3),  # touches only at one end
        (OTHER, 80, 136, 1),  # nearly touches, with the shadow in between
    ],
)
def test_photos_that_touch(other, x, y, angle):
    assert len(sizes((FIRST, 80, 60, 0), (other, x, y, angle))) == 2


@pytest.mark.parametrize(("x", "y", "angle"), [(80, 60, 90), (105, 128, 10)])
def test_tells_if_the_outline_is_not_clear(x, y, angle):
    found = finding.find_photos(lay_out((FIRST, 80, 60, 0), (OTHER, x, y, angle)), 100)
    assert [one.is_unclear for one in found] == [True]


def white_print(width: float, height: float, seed: int, border: float = 5) -> np.ndarray:
    """Its paper is nearly as white as the lid."""
    photo = draw_photo(width, height, border, seed=seed)
    photo[np.all(photo == np.float32(PAPER), axis=2)] = (0.965, 0.967, 0.96)
    return photo


def with_dark_edges(glass: np.ndarray) -> np.ndarray:
    """The lid gets less light at the edges of the glass, mostly at the left."""
    height, width = glass.shape[:2]
    x, y = np.arange(width) / 100 * 25.4, np.arange(height)[:, None] / 100 * 25.4
    light = 1 - 0.09 * np.exp(-x / 14) - 0.06 / (1 + np.exp(216 - x - 8))
    light = light - 0.06 / (1 + np.exp(297 - y - 6))
    return (glass * light[..., None]).astype(np.float32)


PRINTS = {  # width, height, middle and angle, 3 to 10 mm apart
    "one": [(90, 130, 62, 120, 1)],
    "two": [(130, 90, 83, 70, 0), (90, 130, 64, 184, 1)],
    "three": [(90, 130, 62, 80, 0), (90, 130, 157, 82, -1), (130, 90, 84, 196, 1)],
    "four": [(75, 105, 58, 75, 0), (90, 130, 152, 82, 1), (90, 130, 63, 199, -1)]
    + [(90, 130, 159, 218, 0)],
    "six": [(60, 85, 47, 55, 0), (60, 85, 112, 56, 1), (60, 85, 176, 55, 0)]
    + [(60, 85, 47, 145, 0), (60, 85, 111, 146, -1), (60, 85, 175, 145, 0)],
}


def lay_prints(prints: list[tuple]) -> np.ndarray:
    photos = [(white_print(w, h, n), *place) for n, (w, h, *place) in enumerate(prints, 1)]
    return with_dark_edges(lay_out(*photos))


@pytest.mark.parametrize("prints", PRINTS.values(), ids=PRINTS)
def test_white_borders_on_a_lid_that_is_darker_at_its_edges(prints):
    found = finding.find_photos(lay_prints(prints), 100)
    assert [(one.is_unclear, one.sides) for one in found] == [(False, ())] * len(prints)
    middles = [
        (one.area.left + one.area.width / 2, one.area.top + one.area.height / 2) for one in found
    ]
    wanted = sorted((x, y) for _, _, x, y, _ in prints)
    for x, y in wanted:
        assert min(np.hypot(x - a, y - b) for a, b in middles) < 5
    for (w, h, *_), one in zip(sorted(prints, key=lambda p: p[2]), found, strict=True):
        assert (one.area.width, one.area.height) == pytest.approx((w, h), abs=12)


def with_spots(glass: np.ndarray, dark: float) -> np.ndarray:
    """The lid shines at the upper edge, and dirt makes it darker at some places."""
    height, width = glass.shape[:2]
    x, y = np.arange(width) / 100 * 25.4, np.arange(height)[:, None] / 100 * 25.4
    light = 0.97 + 0.055 * np.exp(-((y / 3) ** 2)) + 0 * x
    for left, top in ((22, 30), (195, 150)):
        light = light - dark * np.exp(-(((x - left) / 11) ** 4) - ((y - top) / 8) ** 4)
    return (glass * light[..., None]).astype(np.float32)


@pytest.mark.parametrize("dark", [0.065, 0.09])
def test_spots_on_the_lid_are_no_photos(dark):
    assert finding.find_photos(with_spots(lay_out(), dark), 100) == []
    glass = lay_out((white_print(90, 130, 1), 100, 150, 1))
    (found,) = finding.find_photos(with_spots(glass, dark), 100)
    assert not found.is_unclear and found.sides == ()
    assert (found.area.width, found.area.height) == pytest.approx((92, 132), abs=6)


def test_finds_a_white_sheet():
    sheet = np.full((round(60 / 25.4 * 300), round(90 / 25.4 * 300), 3), 0.96, np.float32)
    (found,) = finding.find_photos(lay_out((sheet, 100, 100, 1)), 100)
    area = found.area  # it may go on where its edge is not seen
    assert area.left < 56 and area.top < 71 and area.right > 144 and area.bottom > 129


def under_a_bent_photo(gap: float, narrow: float) -> np.ndarray:
    """The shadow of the upper photo is so wide that it covers much of the lid between both."""
    photos = (draw_photo(130, 88), 110, 60, 0), (OTHER_WIDE, 112, 149 + gap, 0)
    glass, px = lay_out(*photos), 100 / 25.4
    y, x = np.mgrid[round(104 * px) : round((104 + gap) * px), round(45 * px) : round(175 * px)]
    down, along = y / px - 104, (x / px - 132) / 65
    reach = 1.2 + 7 * np.clip(1 - (narrow * along) ** 2, 0, 1)
    shadow = np.where(down < 1, 0.62, 0.4 * np.clip(1.3 - down / reach, 0, 1))
    glass[y, x] *= (1 - shadow)[..., None]
    return glass


def test_shadow_hides_a_part_of_the_lid_between_two_photos():
    found = finding.find_photos(under_a_bent_photo(4, 1.5), 100)
    assert [(one.is_unclear, one.sides) for one in found] == [(False, ())] * 2


def in_the_shadow(gap: float, *, moved: float, beside: bool) -> np.ndarray:
    """Two prints with white borders. The whole gap is only a little darker than they are."""
    photos = [draw_photo(100, 70, border, seed=seed) for seed, border in ((1, 3), (2, 4))]
    for photo in photos:
        photo[np.all(photo == np.float32(PAPER), axis=2)] = (0.93, 0.915, 0.87)
    glass = lay_out((photos[0], 100, 90, 0), (photos[1], 100 + moved, 160 + gap, 0))
    top, bottom, left, right = (
        round(mm / 25.4 * 100)
        for mm in (125.1, 124.9 + gap, 50 + min(moved, 0), 150 + max(moved, 0))
    )
    glass[top:bottom, left:right] = np.linspace(0.76, 0.84, right - left)[None, :, None]
    return np.ascontiguousarray(np.rot90(glass)) if beside else glass


@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize(("gap", "moved"), [(1, 2), (1.5, 2), (1.8, 0), (2.5, -3)])
def test_the_whole_gap_lies_in_the_shadow(gap, moved, beside):
    glass = in_the_shadow(gap, moved=moved, beside=beside)
    found = finding.find_photos(glass, 100)
    assert [one.is_unclear for one in found] == [False, False]
    for one in found:
        size = sorted((one.area.width, one.area.height))
        assert size == pytest.approx([70, 100], abs=4)
    in_scan = finding.find_shapes(glass, 100, is_glass=False)  # to cut it apart
    assert len([one for one in in_scan if cv2.contourArea(one.contour) > 50_000]) == 2


def with_lines(kind: str, border: float) -> np.ndarray:
    """A single print with a line across its picture, or across the whole paper."""
    photo, px = draw_photo(100, 130, border), 300 / 25.4
    height, edge = photo.shape[0], round(border * px)
    y, thick = height // 2, round(0.5 * px)
    picture = photo[:, edge : photo.shape[1] - edge]
    if kind in ("window", "fold between"):
        (photo if border else picture)[y - round(4 * px) : y + round(4 * px)] = PAPER
    if kind == "window":
        picture[y : y + round(1.5 * px)] = 0.3
    elif kind == "horizon":
        picture[y : y + round(1.5 * px)] = 0.05
    else:
        photo[y : y + thick] = 0.6
    return photo


@pytest.mark.parametrize("border", [0, 4])
@pytest.mark.parametrize("kind", ["window", "horizon", "fold", "fold between"])
@pytest.mark.parametrize("angle", [0, 1.5])
def test_a_line_does_not_cut_a_photo(kind, border, angle):
    """The app may ask, but it does not make two of it."""
    glass = lay_out((with_lines(kind, border), 100, 120, angle))
    assert len(finding.find_photos(glass, 100)) == 1
    assert len(finding.find_shapes(glass, 100, is_glass=False)) == 1


def test_asks_if_a_shadow_goes_right_across():
    found = finding.find_photos(under_a_bent_photo(6, 1), 100)
    assert [one.is_unclear for one in found] == [True]


def test_darker_lid_is_no_photo():
    assert finding.find_photos(with_dark_edges(lay_out()), 100) == []


def test_photo_at_the_edge_of_a_darker_lid():
    glass = with_dark_edges(lay_out((draw_photo(100, 75), 48, 100, 0)))
    (found,) = finding.find_photos(glass, 100)
    assert found.sides == ("left",)


def test_white_part_of_a_photo_among_others():
    white = white_print(90, 130, 2)
    white[59:-59, 700:-59] = (0.965, 0.967, 0.96)
    photos = (white_print(75, 105, 1), 60, 75, 0), (white, 150, 82, 0)
    found = finding.find_photos(with_dark_edges(lay_out(*photos)), 100)
    assert [(one.is_unclear, one.sides) for one in found] == [(False, ())] * 2


def test_does_not_add_to_an_outline_that_is_not_clear():
    photos = (FIRST, 100, 100, 0), (OTHER, 125, 168, 10)
    (found,) = finding.find_photos(lay_out(*photos), 100)
    assert found.is_unclear
    assert found.area.width < 145
    assert found.area.height < 160


def on_page(page: tuple, *photos: tuple) -> np.ndarray:
    """Glued to a page, each with its upper left corner in mm."""
    glass = np.full((1169, 850, 3), page, np.float32)
    for photo, x, y in photos:
        photo = cv2.resize(photo, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA)
        row, column = round(y / 25.4 * 100), round(x / 25.4 * 100)
        glass[row : row + photo.shape[0], column : column + photo.shape[1]] = photo
    return glass + np.random.default_rng(5).normal(0, 0.002, glass.shape).astype(np.float32)


@pytest.mark.parametrize("border", [0, 4])
def test_white_part_on_a_white_page(border):
    (found,) = finding.find_photos(on_page(WHITE_PAGE, (draw_snow(border), 40, 60)), 100)
    area = found.area
    found_area = area.left, area.top, area.width, area.height
    assert found_area == pytest.approx((40, 60, 100, 70), abs=1)


def test_scans_more_if_the_end_is_not_seen():
    photos = (draw_snow(), 40, 30), (draw_photo(100, 70, 0), 40, 120)
    first, other = finding.find_photos(on_page(WHITE_PAPER, *photos), 100)
    assert first.sides == ()  # it is not cut off
    assert first.area.top == pytest.approx(30, abs=1)
    assert 100 < first.area.bottom <= other.area.top + 0.5  # but nothing of the next one


@pytest.mark.parametrize(
    ("x", "y", "angle", "sides"),
    [
        (56, 41, 0, ()),  # the margin around it ends at the glass, that is all right
        (45, 60, 0, ("left",)),
        (80, 35, 2, ("top",)),
        (170, 262, 0, ("right", "bottom")),
    ],
)
def test_tells_if_a_photo_reaches_the_edge(x, y, angle, sides):
    (found,) = finding.find_photos(lay_out((FIRST, x, y, angle)), 100)
    assert found.sides == sides
    if not sides:
        first = found.area.left, found.area.top
        assert np.min(found.corners, axis=0) == pytest.approx(first, abs=0.5)


def test_margin_ends_in_the_middle():
    photo, below, beside = Area(20, 20, 50, 40), Area(22, 62, 50, 40), Area(76, 10, 40, 60)
    grown = finding.with_margin(photo, [below, beside], 5, GLASS)
    assert (grown.left, grown.top, grown.right, grown.bottom) == (15, 15, 73, 61)
    touching = finding.with_margin(photo, [Area(20, 59, 50, 40)], 5, GLASS)
    assert touching.bottom == photo.bottom
    assert finding.with_margin(Area(2, 1, 50, 40), [], 5, GLASS) == Area(0, 0, 57, 46)


def test_passes():
    photos = [Area(20, 20, 50, 40), Area(100, 30, 50, 60), Area(20, 92, 50, 40)]
    assert [len(group) for group in finding.passes(photos)] == [2, 1]
    assert [len(group) for group in finding.passes(photos, 6)] == [3]


@pytest.mark.parametrize("border", [0, 4])
def test_other_photo_in_the_corner_is_not_in_the_master(border):
    """The lower photo is turned, so its scan and the one of the upper photo hold a part of both."""
    first, other = draw_photo(100, 75, border), draw_photo(100, 75, border, seed=7)
    glass = lay_out((first, 80, 60, 0), (other, 80, 60 + 75 + 2 + drop(3), 3), dpi=300)
    preview = cv2.resize(glass, None, fx=1 / 3, fy=1 / 3, interpolation=cv2.INTER_AREA)
    areas = [one.area for one in finding.find_photos(preview, 100)]
    assert len(areas) == 2
    for area, angle in zip(sorted(areas, key=lambda area: area.top), (0, 3), strict=True):
        place = finding.with_margin(area, [one for one in areas if one != area], 3, GLASS)
        x0, y0, x1, y1 = (
            round(v / 25.4 * 300) for v in (place.left, place.top, place.right, place.bottom)
        )
        samples = (glass[y0:y1, x0:x1] * 65535).astype(np.uint16)
        scan = processing.Scan(samples, (300, 300), place.left, place.top)
        geometry = processing.find_geometry(scan, cut_border=True)
        assert geometry.angle == pytest.approx(-angle, abs=0.2)
        cut = 8.5 if border else 1
        assert geometry.crop[2:] == pytest.approx((100 - cut, 75 - cut), abs=0.7)
