import cv2
import numpy as np
import pytest

from photo_scanner import images, processing
from photo_scanner.processing import Scan
from photo_scanner.scanner import Area
from tests.conftest import DPI, LID, display, draw_photo, place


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


def test_finds_two_photos_from_left_to_right(photo):
    glass = np.full((1170, 850, 3), LID, np.float32)
    small = cv2.resize(photo, (315, 220), interpolation=cv2.INTER_AREA)
    glass[60:280, 480:795] = small
    glass[90:310, 110:425] = small
    found = processing.find_photos(glass, 100)
    assert [round(area.left) for area in found] == [28, 122]
    assert all(abs(area.width - 80) < 2 and abs(area.height - 56) < 2 for area in found)
    assert len(processing.passes(found)) == 1
    assert len(processing.passes([found[0], Area(20, 200, 50, 50)])) == 2


def test_empty_glass_has_no_photos():
    assert processing.find_photos(np.full((1170, 850, 3), LID, np.float32), 100) == []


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


def test_light_field_evens_out_the_glass():
    ramp = np.linspace(0.7, 0.9, 850)[None, :, None] * np.ones((1170, 1, 3))
    light = processing.LightField.from_sheet(ramp.astype(np.float32), 100)
    image = images.encode(ramp.astype(np.float32))
    scan = processing.Scan(image, (100, 100), light=light)
    corrected = scan.linear(50, 800, 50, 1100)
    assert corrected.max() / corrected.min() < 1.02
