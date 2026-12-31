"""Needs the model, which is in the image. Elsewhere, ORIENTATION_MODEL tells where it is."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from photo_scanner import orientation
from tests.conftest import only_if

pytestmark = only_if(orientation.MODEL.exists(), "the model is not here")


def draw_house() -> np.ndarray:
    """A house with a sun and trees, display values from 0 to 1."""
    picture = np.zeros((600, 900, 3), np.float32)
    picture[:330], picture[330:] = (0.55, 0.75, 0.95), (0.3, 0.55, 0.25)
    cv2.circle(picture, (120, 90), 45, (1, 0.9, 0.4), cv2.FILLED)
    cv2.rectangle(picture, (330, 230), (600, 450), (0.75, 0.45, 0.35), cv2.FILLED)
    roof = np.array([[300, 230], [465, 110], [630, 230]])
    cv2.fillPoly(picture, [roof], (0.4, 0.2, 0.15))
    cv2.rectangle(picture, (440, 340), (500, 450), (0.25, 0.15, 0.1), cv2.FILLED)
    for x in range(40, 300, 70):
        cv2.ellipse(picture, (x, 360), (22, 60), 0, 0, 360, (0.1, 0.35, 0.12), cv2.FILLED)
    noise = np.random.default_rng(0).normal(0, 0.02, picture.shape)
    return np.clip(picture + noise, 0, 1).astype(np.float32)


def test_finds_the_way_up_also_side_by_side():
    house = draw_house()
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda turn: orientation.detect(np.rot90(house, turn)), range(4)))
    assert [turn for turn, _ in found] == [0, 90, 180, 270]
    # onnxruntime gave the same, so a change means that the model does not run as it should.
    assert [sure for _, sure in found] == pytest.approx([0.926, 0.924, 0.925, 0.927], abs=0.002)


def test_grey_picture():
    turn, sure = orientation.detect(draw_house().mean(axis=2, keepdims=True))
    assert turn == 0 and sure > orientation.SURE
