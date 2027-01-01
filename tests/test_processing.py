import threading
from dataclasses import replace

import cv2
import numpy as np
import pytest

from photo_scanner import images, processing
from photo_scanner.processing import Scan
from tests.conftest import (
    DPI,
    LID,
    PAPER,
    WHITE_PAGE,
    WHITE_PAPER,
    display,
    draw_photo,
    draw_snow,
    draw_uneven,
    place,
)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    b = images.resize(b, a.shape[1], a.shape[0])
    return float(np.corrcoef(a.mean(axis=2).ravel(), b.mean(axis=2).ravel())[0, 1])


def picture(photo: np.ndarray, border: float = 4.25) -> np.ndarray:
    edge = round(border * DPI / 25.4)
    return photo[edge:-edge, edge:-edge]


def test_tone_curve_is_reversible():
    samples = np.linspace(0, 65535, 5000).astype(np.uint16)
    back = images.decode(images.samples_to_srgb(samples, linear=True)) * 65535
    assert np.abs(back - samples).max() < 3


@pytest.mark.parametrize("bits", [8, 16])
def test_samples_with_a_tone_curve_are_not_changed(bits):
    samples = np.arange(256, dtype=f"uint{bits}") * (257 if bits == 16 else 1)
    assert np.array_equal(images.samples_to_srgb(samples, linear=False), samples)
    linear = images.samples_to_linear(samples, linear=False)
    assert linear[[0, 128, 255]] == pytest.approx([0, 0.2158, 1], abs=1e-3)


@pytest.mark.parametrize("angle", [0, 2.3, -4])
def test_cuts_off_the_paper_border(photo, angle):
    scan = place(photo, angle)
    geometry = processing.find_geometry(scan, cut_border=True)
    assert geometry.angle == pytest.approx(-angle, abs=0.1)
    assert geometry.crop[2:] == pytest.approx((91.5, 61.5), abs=0.5)
    master, dpi = processing.build_master([scan], [None], geometry)
    assert dpi == DPI
    assert similarity(display(master), picture(photo)) > 0.98


def test_keeps_the_paper_border(photo):
    geometry = processing.find_geometry(place(photo, 1.5), cut_border=False)
    assert geometry.crop[2:] == pytest.approx((100, 70), abs=1.5)


def test_faint_corner_on_a_print_cut_at_an_angle():
    """Only the left and bottom edges stand out against the textured paper."""
    photo = draw_photo(90, 125, 0)
    h, w = photo.shape[:2]
    px = DPI / 25.4
    y, x = np.indices((h, w), np.float32) / px
    photo[(y < 27) | (x > 70)] = np.float32(PAPER) - (0.012, 0.008, 0.004)
    photo[round(27 * px) : round(97 * px), round(17 * px) : round(70 * px)] = 0.5
    photo[(x < 5) | (x > 85) | (y < 7) | (y > 117)] = PAPER
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), -1.6, 1)
    photo = cv2.warpAffine(photo, matrix, (w, h), borderValue=PAPER)
    photo += 0.008 * (np.cos(8 * y) + np.sin(10 * x))[..., None]
    scan = place(photo, 0.65)
    geometry = processing.find_geometry(scan, True)
    left = (scan.width - 90) / 2 + 5
    top = (scan.height - 125) / 2 + 7
    assert geometry.angle == pytest.approx(-2.25, abs=0.15)
    x0, y0, width, height = geometry.crop
    assert (x0, y0) == pytest.approx((left, top), abs=0.5)
    assert (x0 + width, y0 + height) == pytest.approx((left + 80, top + 110), abs=0.5)


def test_a_shiny_deckle_edge_is_not_the_start_of_the_picture():
    """Some flowers reach the left edge, the rest of the picture there is pale."""
    photo = draw_photo(90, 125, 4)
    px = DPI / 25.4
    y, x = np.indices(photo.shape[:2], np.float32) / px
    strip = np.float32(PAPER) - (0.12 * np.exp(-x / 14))[..., None]
    photo[(x < 4) | (y > 115)] = strip[(x < 4) | (y > 115)]
    strip -= 0.025
    for pos in range(34, 99, 19):
        cv2.circle(strip, (round(6 * px), round(pos * px)), round(3.5 * px), (0.6, 0.5, 0.4), -1)
    veil = (x < 13) & (x >= 4) & (y >= 4) & (y < 115)
    photo[veil] = strip[veil]
    edge = 0.4 + 0.33 * np.cos(3 * y)
    photo[x < edge] = LID
    photo[(x >= edge) & (x < edge + 0.5)] = 1
    scan = place(photo, 0.8)
    geometry = processing.find_geometry(scan, True)
    left = (scan.width - 90) / 2 + 4
    top = (scan.height - 125) / 2 + 4
    x0, y0, width, height = geometry.crop
    assert (x0, y0) == pytest.approx((left, top), abs=0.5)
    assert (x0 + width, y0 + height) == pytest.approx((left + 82, top + 111), abs=0.5)


@pytest.mark.parametrize("border", [4, 0])
def test_snow_at_two_edges(photo, border):
    """It is as bright as the border, so that is only seen at the other two."""
    width, height = photo.shape[1], photo.shape[0]
    photo = draw_photo(border=0)
    photo[height * 5 // 9 :] = photo[:, width * 7 // 9 :] = 0.93  # snow with a slope
    edge = round(border * DPI / 25.4)
    if edge:
        framed = np.full_like(photo, PAPER)
        framed[edge:-edge, edge:-edge] = photo[edge:-edge, edge:-edge]
        photo = framed
    geometry = processing.find_geometry(place(photo, 1.5), cut_border=True)
    assert geometry.angle == pytest.approx(-1.5, abs=0.2)
    assert geometry.crop[2:] == pytest.approx((99 - 2 * border, 69 - 2 * border), abs=1)


@pytest.mark.parametrize("border", [4, 0])
@pytest.mark.parametrize("angle", [0, 1.5])
def test_snow_on_a_white_page(border, angle):
    """The paper is only a little brighter than the page."""
    scan = place(draw_snow(border), angle, lid=WHITE_PAGE, shadow=0)
    geometry = processing.find_geometry(scan, cut_border=True)
    assert geometry.angle == pytest.approx(-angle, abs=0.2)
    wanted = 99.2 - 2 * border, 69.2 - 2 * border
    assert geometry.crop[2:] == pytest.approx(wanted, abs=1) and not geometry.is_unsure


@pytest.mark.parametrize("angle", [0, 2, -2])
@pytest.mark.parametrize("border", [0, 4])
def test_snow_on_a_page_like_the_paper(border, angle):
    """Nobody can see where the photo ends, so nothing is cut off."""
    scan = place(draw_snow(border), angle, lid=WHITE_PAPER, shadow=0)
    geometry = processing.find_geometry(scan, cut_border=True)
    left, top, width, height = geometry.crop
    assert geometry.is_unsure and geometry.angle == pytest.approx(-angle, abs=0.3)
    assert width > 98.5 - 2 * border
    middle = scan.height / 2
    assert top < middle - 35 + border + 1.5 and top + height > middle + 35 - border - 0.5


@pytest.mark.parametrize(
    ("borders", "what"),
    [
        ((3, 3, 3, 14), ""),
        ((3, 3.5, 4, 24), "writing"),
        ((3, 3, 3, 14), "bright"),
        ((15, 3, 3, 3), ""),
        ((3, 20, 3, 3), ""),
    ],
)
@pytest.mark.parametrize("angle", [0, -2])
def test_cuts_off_a_border_that_is_wider_at_one_side(borders, what, angle):
    left, top, right, bottom = borders
    geometry = processing.find_geometry(place(draw_uneven(*borders, what=what), angle), True)
    wanted = 100 - left - right - 0.5, 80 - top - bottom - 0.5
    assert geometry.crop[2:] == pytest.approx(wanted, abs=0.6)
    assert not geometry.is_unsure and geometry.is_whole


def uneven_lid(scan: Scan) -> Scan:
    """The photo is not flat, so the lid is darker below it and at the left."""
    height, width = scan.image.shape[:2]
    y, x = np.arange(height)[:, None] / height, np.arange(width) / width
    is_lid = np.abs(scan.image / 65535 - LID).max(axis=2) < 0.03
    light = np.where(is_lid, 1.01 - 0.06 * y - 0.05 * (1 - x) ** 4, 1)
    return replace(scan, image=(scan.image * light[..., None]).clip(0, 65535).astype(np.uint16))


@pytest.mark.parametrize("angle", [0, 1.5])
def test_no_lid_stays_if_it_is_darker_at_one_side(angle):
    photo = draw_photo(100, 70, 3)
    edge = round(3 * DPI / 25.4)
    photo[edge : photo.shape[0] * 3 // 4, edge:-edge] = 0.9 * np.float32(PAPER)  # a bright wall
    geometry = processing.find_geometry(uneven_lid(place(photo, angle)), cut_border=True)
    assert geometry.crop[2:] == pytest.approx((93.5, 63.5), abs=0.8)
    assert geometry.is_whole


@pytest.mark.parametrize("paper", [PAPER, LID])
def test_tells_if_there_is_lid_all_around(paper):
    photo = draw_photo(border=0)
    edge = round(4 * DPI / 25.4)
    framed = np.full_like(photo, paper)
    framed[edge:-edge, edge:-edge] = photo[edge:-edge, edge:-edge]
    scan, cut = place(framed, 1), round(8 * DPI / 25.4)
    assert processing.find_geometry(scan, True).is_whole
    for part in (scan.image[cut:], scan.image[:-cut], scan.image[:, cut:], scan.image[:, :-cut]):
        assert not processing.find_geometry(replace(scan, image=part), True).is_whole


def test_white_strip_is_no_paper_border(photo):
    """The edge of a sky with a straight horizon is still seen where the border ends."""
    edge = round(4 * DPI / 25.4)
    photo[edge : 3 * edge, edge:-edge] = 0.98 * np.float32(PAPER)
    geometry = processing.find_geometry(place(photo, 1.5), cut_border=True)
    assert geometry.crop[2:] == pytest.approx((91.5, 61.5), abs=0.7) and geometry.is_unsure


def test_a_horizon_does_not_cut_off_the_sky():
    """The bright strip above the horizon can look like a second photo on the lid."""
    photo = draw_photo(120, 90, 0)
    px = DPI / 25.4
    edge = round(1.6 * px)
    horizon = round(38 * px)
    photo[:horizon] = np.linspace(0.86, 0.93, horizon)[:, None, None]
    photo[:edge] = photo[-edge:] = 0.987
    photo[:, :edge] = photo[:, -edge:] = 0.987
    scan = place(photo, 0, shadow=0, lid=(0.945,) * 3, margin=4)
    geometry = processing.find_geometry(scan, True)
    assert geometry.crop[1] == pytest.approx(5.6, abs=0.5)
    assert geometry.crop[3] == pytest.approx(86.8, abs=0.5)
    assert geometry.is_unsure


def test_photo_without_border():
    geometry = processing.find_geometry(place(draw_photo(border=0), 1.0), cut_border=True)
    assert geometry.angle == pytest.approx(-1.0, abs=0.2)
    assert geometry.crop[2:] == pytest.approx((99, 69), abs=1)


@pytest.mark.parametrize("angle", [90, 181, 37])
def test_combining_removes_dust(photo, angle):
    first, other = place(photo, 1.0), place(photo, angle, seed=1)
    clean, _ = processing.build_master([first], [None], processing.find_geometry(first, True))
    height, width = first.image.shape[:2]
    for x, y in ((0.4, 0.3), (0.6, 0.6), (0.3, 0.7)):
        cv2.circle(first.image, (round(x * width), round(y * height)), 3, (65535,) * 3, -1)
    geometry = processing.find_geometry(first, cut_border=True)
    alignment = processing.align(first, other)
    turned = (alignment.angle - (angle - 1) + 180) % 360 - 180
    assert turned == pytest.approx(0, abs=0.2)
    dusty, _ = processing.build_master([first], [None], geometry)
    combined, _ = processing.build_master([first, other], [None, alignment], geometry)
    before, after = (np.abs(display(m) - display(clean)).max(axis=2) for m in (dusty, combined))
    dust = cv2.dilate((before > 0.2).astype(np.uint8), np.ones((3, 3))) > 0
    assert before[dust].max() > 0.4
    assert after[dust].mean() < 0.05


def finished(scan: Scan) -> Scan:
    """The master of a single scan, new scans are compared with it."""
    geometry = processing.find_geometry(scan, cut_border=True)
    master, dpi = processing.build_master([scan], [None], geometry)
    return Scan(master, (dpi, dpi))


@pytest.mark.parametrize("angle", [3, 92, 180])
def test_same_photo_is_similar(photo, angle):
    first, other = finished(place(photo, 1)), place(photo, angle, seed=1)
    assert processing.similarity(first, other, processing.align(first, other)) > 0.97


def test_picture_with_moved_objects_is_not_the_same(photo):
    first, other = finished(place(photo, 1)), place(draw_photo(moved=6), 2, seed=1)
    alignment = processing.align(first, other)  # the background matches
    assert processing.similarity(first, other, alignment) < processing.SAME_PHOTO


def test_different_photo_does_not_match(photo):
    blank = np.full_like(photo, 0.5)
    with pytest.raises(processing.NoMatchError):
        processing.align(place(photo, 0), place(blank, 0))


@pytest.mark.parametrize("angle", [3, 92, 178, 271])
def test_next_scan_takes_over_the_crop(photo, angle):
    """Deleting the first scan must not change what the master shows."""
    first, other = place(photo, 1.0), place(photo, angle, seed=1)
    geometry = processing.Geometry(-1.5, (25, 20, 50, 40))
    before, _ = processing.build_master([first], [None], geometry)
    moved = processing.move_geometry(geometry, first, other, processing.align(first, other))
    moved, turn = processing.normalised(moved, other)
    assert abs(moved.angle) <= 45
    after, _ = processing.build_master([other], [None], moved)
    after = np.rot90(after, -turn // 90)
    assert after.shape == pytest.approx(before.shape, abs=2)
    assert similarity(display(before), display(after)) > 0.97


def test_streaks_are_removed(photo):
    scan = place(photo, 0)
    linear = images.decode(scan.image)
    linear[:, 300:303, 1] *= 1.06
    scan.image = images.encode(linear)
    scan.measure_streaks()
    assert scan.streaks[301, 1] == pytest.approx(1.06, abs=0.01)
    assert scan.streaks[600, 1] == pytest.approx(1, abs=0.005)


PAGES = {
    "black": (0.08, 0.08, 0.09),
    "brown": (0.23, 0.17, 0.13),
    "grey": (0.6, 0.6, 0.6),
    "cream": (0.86, 0.82, 0.72),
    "white": (0.93, 0.92, 0.9),
}


@pytest.mark.parametrize("page", PAGES)
def test_an_album_page_draws_no_streaks(photo, page):
    scan = place(photo, 0, margin=3, lid=PAGES[page])
    scan.measure_streaks()
    if page != "white":  # like the lid
        assert scan.streaks is None
        return
    changed = np.abs(scan.streaks - 1)
    assert changed.mean() < 5e-4
    assert changed.max() < 0.01


def test_light_field_evens_out_the_glass():
    ramp = np.linspace(0.7, 0.9, 850)[None, :, None] * np.ones((1170, 1, 3))
    light = processing.LightField.from_sheet(ramp.astype(np.float32), 100)
    image = images.encode(ramp.astype(np.float32))
    scan = processing.Scan(image, (100, 100), light=light)
    corrected = scan.linear(50, 800, 50, 1100)
    assert corrected.max() / corrected.min() < 1.02


MATRIX = np.float32(
    [[1.2663, -0.2157, -0.0506], [-0.1412, 1.2428, -0.1016], [-0.0028, -0.3303, 1.3331]]
)
WHOLE = processing.Geometry(0, (0, 0, 20, 20))


def patch(*color: float, matrix: np.ndarray | None = MATRIX) -> Scan:
    """A scan of 2 x 2 cm with one linear colour."""
    side = round(20 / 25.4 * DPI)
    linear = np.broadcast_to(np.float32(color), (side, side, len(color)))
    return Scan(images.encode(linear), (DPI, DPI), matrix=matrix)


def colour(scans: list[Scan]) -> np.ndarray:
    """The linear colour in the middle of the master."""
    alignment = processing.Alignment(
        np.float32([[1, 0, 0], [0, 1, 0]]), np.zeros((9, 9, 2), "f4"), (150, 150)
    )
    alignments = [None, *[alignment] * (len(scans) - 1)]
    master, _ = processing.build_master(scans, alignments, WHOLE)
    return images.decode(master[50:-50, 50:-50]).mean(axis=(0, 1))


@pytest.mark.parametrize("count", [1, 2, 3])
def test_matrix_keeps_greys(count):
    for value in (0.02, 0.2, 0.9):
        plain = colour([patch(*[value] * 3, matrix=None)] * count)
        assert colour([patch(*[value] * 3)] * count) == pytest.approx(plain, abs=2e-4)


@pytest.mark.parametrize("count", [1, 2, 3])
def test_matrix_changes_colours(count):
    sensor = np.float32([0.5, 0.3, 0.2])
    expected = [0.55833, 0.28192, 0.16613]
    assert colour([patch(*sensor)] * count) == pytest.approx(expected, abs=5e-4)
    # Values beyond the range are cut off at the end, the others stay right.
    assert colour([patch(0.9, 0.05, 0.05)] * count) == pytest.approx([1, 0, 0.04762], abs=5e-4)


def test_matrix_comes_after_streaks_and_light():
    seen = np.float32([0.5, 0.3, 0.2])
    streak, light = np.float32([0.85, 1.0, 1.2]), np.float32([0.9, 1.0, 1.1])
    scan = patch(*seen)
    scan.streaks = np.tile(streak, (scan.image.shape[1], 1))
    scan.light = processing.LightField(np.tile(light, (12, 12, 1)), 2.0)
    expected = MATRIX @ (seen / streak / light)
    wrong = (MATRIX @ seen) / streak / light
    assert np.abs(expected - wrong).max() > 0.01
    assert colour([scan]) == pytest.approx(expected, abs=5e-4)


def test_combines_scans_with_and_without_a_matrix():
    grey = patch(0.3, matrix=None)
    sensor = np.float32([0.5, 0.3, 0.2])
    master, _ = processing.build_master([grey], [None], WHOLE)
    assert master.shape[2] == 1
    assert colour([patch(*sensor), grey]).shape == (1,)
    expected = np.sqrt(np.clip(np.stack([MATRIX @ sensor, sensor]), 0, 1))
    mixed = colour([patch(*sensor), patch(*sensor, matrix=None)])
    offset = expected[1].mean() - expected[0].mean()  # the second one gets the first brightness
    assert mixed == pytest.approx(((expected[0] + expected[1] - offset) / 2) ** 2, abs=2e-3)


def test_same_coloured_photo_is_recognised(photo):
    """The master has the true colours, the next scan those of the sensor."""
    tinted = np.clip(photo * np.float32([1.0, 0.75, 0.5]), 0, 1)
    scans = [place(tinted, angle, seed=seed) for angle, seed in ((1, 0), (92, 1))]
    for scan in scans:
        scan.matrix = MATRIX
    first = finished(scans[0])
    assert processing.similarity(first, scans[1], processing.align(first, scans[1])) > 0.97


def sheet_with(*lines: tuple[float, float], width: int = 216) -> np.ndarray:
    """A white sheet with fine lines everywhere, and clear ones: place in mm and strength."""
    px = 100 / 25.4
    random = np.random.default_rng(3)
    sheet = random.normal(0.9, 0.002, (400, round(width * px), 3))
    sheet *= random.normal(1, 0.0015, sheet.shape[1])[None, :, None]
    for where, strength in lines:
        sheet[:, round(where * px) : round(where * px) + 2] *= 1 + strength
    return sheet.astype(np.float32)


@pytest.mark.parametrize(
    ("lines", "areas"),
    [
        ([], []),
        ([(7, 0.05), (12, -0.04), (20, 0.018)], [(0, 21)]),  # joined up to the edge
        ([(60, 0.03)], [(59, 61)]),
        ([(60, 0.03), (72, 0.02)], [(59, 73)]),  # no room for a photo in between
        ([(60, 0.03), (90, 0.02)], [(59, 61), (89, 91)]),
        ([(20, 0.03), (205, 0.02)], [(19, 21), (204, 216)]),
    ],
)
def test_finds_all_clear_streaks(lines, areas):
    found = processing.find_streaks(sheet_with(*lines), 100)
    assert len(found) == len(areas)
    for one, other in zip(found, areas, strict=True):
        assert one == pytest.approx(other, abs=1)
        assert all((a == b) for a, b in zip(one, other, strict=True) if b in (0, 216))


def test_several_processors_calculate_the_same(monkeypatch):
    monkeypatch.setattr(processing, "TILE", 128)
    monkeypatch.setattr(processing, "WIDE_TILE", 200)
    scans = [place(draw_photo(), angle, seed=angle) for angle in (2, 181)]
    geometry = processing.find_geometry(scans[0], True)
    alignments = [None, processing.align(*scans)]
    alone, _ = processing.build_master(scans, alignments, geometry)
    threads, asked, real = set(), [], processing.images.resize

    def resize(*args: object) -> np.ndarray:
        threads.add(threading.get_ident())
        return real(*args)

    def count() -> int:
        asked.append(1)
        return 1 + len(asked) % 4  # it changes while it is calculated

    monkeypatch.setattr(processing.images, "resize", resize)
    with processing.on_cores(count):
        together, _ = processing.build_master(scans, alignments, geometry)
    assert np.array_equal(alone, together)
    assert len(threads) > 1 and len(asked) > 10
    threads.clear()
    processing.build_master(scans, alignments, geometry)
    assert threads == {threading.get_ident()}


def test_a_part_that_fails_is_not_hidden():
    def fail(y: int, x: int) -> None:
        raise MemoryError

    with processing.on_cores(lambda: 2), pytest.raises(MemoryError):
        processing._for_all(fail, [(0, 0), (0, 1)])
