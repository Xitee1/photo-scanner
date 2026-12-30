import cv2
import numpy as np
import pytest

from photo_scanner import images
from photo_scanner.freshen import Look, Plain
from tests.conftest import draw_photo


def look(brightness: int = 0, contrast: int = 0, cast: int = 0, **more: object) -> Look:
    return Look(brightness=brightness, contrast=contrast, cast=cast, **more)


def lab(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(images.to_float(image), cv2.COLOR_RGB2LAB)


@pytest.fixture
def faded() -> np.ndarray:
    """A pale photo with a yellow cast, a red thing and a green one, 16 bit."""
    photo = draw_photo(border=0)
    photo[50:200, 50:300] = (0.8, 0.15, 0.1)
    photo[50:200, 400:650] = (0.15, 0.6, 0.2)
    photo[600:700, 50:300] = 0.95
    photo = (0.2 + 0.55 * photo) * np.float32([1, 0.92, 0.75])
    return (photo * 65535).astype(np.uint16)


def test_zero_changes_nothing(faded):
    assert np.array_equal(Plain(faded).apply(faded, look()), faded)


def test_freshens_up(faded):
    plain = Plain(faded)
    suggested = plain.suggested()
    assert (suggested["contrast"], suggested["cast"]) == (100, 70)
    result = plain.apply(faded, suggested)
    assert result.dtype == np.uint16
    before, after = (np.percentile(lab(image)[..., 0], [1, 99]) for image in (faded, result))
    assert after[0] < before[0] - 5 and after[1] > before[1] + 5
    half = plain.apply(faded, suggested | {"contrast": 50})
    assert after[1] > np.percentile(lab(half)[..., 0], 99) > before[1]
    assert abs(lab(result)[650, 150, 2]) < 0.5 * abs(lab(faded)[650, 150, 2])  # the white thing


@pytest.mark.parametrize("brightness", [-100, 100])
def test_brightness_keeps_black_and_white(brightness):
    ramp = np.linspace(0, 65535, 900).astype(np.uint16)
    ramp = np.tile(ramp[None, :, None], (100, 1, 3))
    result = Plain(ramp).apply(ramp, look(brightness))
    assert (result[0, 0, 0], result[0, -1, 0]) == (0, 65535)
    assert (result[0, 450, 0] > ramp[0, 450, 0]) == (brightness > 0)


def test_grey_stays_grey():
    grey = draw_photo(border=0)[..., :1]
    colour = (np.repeat(grey, 3, axis=2) * 65535).astype(np.uint16)
    result = Plain(colour).apply(colour, look(30, 100, 100)).astype(int)
    assert np.ptp(result, axis=2).max() <= 65535 * 0.002
    single = Plain(colour[..., :1])
    assert single.is_gray
    fresh = single.apply(colour[..., :1], look(30, 100, 100))
    assert np.array_equal(fresh, single.apply(colour[..., :1], look(30, 100, 0)))


@pytest.mark.parametrize("spot", [None, [60, -20, 30]])
def test_colours_do_not_turn_into_their_opposite(faded, spot):
    more = {"spot": spot} if spot else {}
    before = lab(faded)[..., 1:]
    after = lab(Plain(faded).apply(faded, look(cast=100, **more)))[..., 1:]
    # Even plain grey is 0.13 off in the Lab conversion of OpenCV.
    assert not ((before > 0.5) & (after < -0.5)).any()
    assert not ((before < -0.5) & (after > 0.5)).any()


@pytest.mark.parametrize("colour", [(0.5, 0.5, 0.5), (0.95, 0.93, 0.9), (0.02, 0.02, 0.02)])
def test_plain_picture_does_not_blow_up(colour):
    noise = np.random.default_rng(0).normal(0, 0.004, (300, 400, 3))
    picture = (np.clip(colour + noise, 0, 1) * 65535).astype(np.uint16)
    plain = Plain(picture)
    result = images.to_float(plain.apply(picture, plain.suggested()))
    assert result.std() < 2 * images.to_float(picture).std() + 0.01
    assert np.abs(result.mean() - np.mean(colour)) < 0.05


def test_picked_spot_becomes_neutral(faded):
    plain = Plain(faded)
    dark, light = plain._cast
    for x, y in ((0.15, 0.8), (0.75, 0.33)):  # the white thing and the dark circle
        spot = plain.spot(x, y, 0.01)
        new = plain._points(look(spot=spot))
        result = plain.apply(faded, look(cast=100, spot=spot))
        place = lab(result)[round(y * len(faded)), round(x * faded.shape[1]), 1:]
        assert np.abs(place).max() < 1.5
        # White changes the bright end, dark grey the dark end.
        kept, before = (new[0], dark) if spot[0] > light[0] else (new[1], light)
        if not dark[0] < spot[0] < light[0]:
            assert np.allclose(kept, before)


def test_white_spot_leaves_the_dark_end_alone(faded):
    plain = Plain(faded)
    dark, light = plain._cast
    new = plain._points(look(spot=[float(light[0]) + 5, 3, 40]))
    assert np.allclose(new[0], dark)
    assert np.allclose(new[1][1:], [3, 40])


@pytest.mark.parametrize(("size", "side"), [(0.01, 17), (0.004, 7), (0.0001, 3)])
def test_size_of_the_measured_area(size, side):
    """The median turns red once more than half of the area is red."""

    def redness(red: int) -> float:
        picture = np.full((900, 1600, 3), 0.5, np.float32)
        picture[:, 800 - side // 2 : 800 - side // 2 + red] = (0.9, 0.1, 0.1)
        return Plain((picture * 65535).astype(np.uint16)).spot(0.5, 0.5, size)[1]

    assert redness(side // 2) < 5
    assert redness(side // 2 + 1) > 40
