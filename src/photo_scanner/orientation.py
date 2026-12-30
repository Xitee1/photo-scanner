"""Finds out which way up a photo belongs."""

import os
from functools import cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

MODEL = Path(os.environ.get("ORIENTATION_MODEL", "/usr/share/photo-scanner/orientation.onnx"))
SIZE, BORDER = 384, 16
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SURE = 0.85


@cache
def _session() -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    return onnxruntime.InferenceSession(MODEL, options, providers=["CPUExecutionProvider"])


def detect(image: np.ndarray) -> tuple[int, float]:
    """Clockwise turn (0, 90, 180, 270) that makes the photo upright, and the confidence.

    ``image`` holds display values from 0 to 1.
    """
    if image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    full = SIZE + 2 * BORDER
    small = cv2.resize(image, (full, full), interpolation=cv2.INTER_AREA)
    small = (small[BORDER:-BORDER, BORDER:-BORDER] - MEAN) / STD
    session = _session()
    batch = small.transpose(2, 0, 1)[None].astype(np.float32)
    scores = session.run(None, {session.get_inputs()[0].name: batch})[0][0]
    shares = np.exp(scores - scores.max())
    shares /= shares.sum()
    best = int(shares.argmax())
    return best * 90, float(shares[best])
