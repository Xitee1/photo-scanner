"""Finds and reads text in a picture with three models from PaddleOCR."""

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from photo_scanner.settings import MODELS_DIR

DETECTION = MODELS_DIR / "text-detection.onnx"
DIRECTION = MODELS_DIR / "text-direction.onnx"
RECOGNITION = MODELS_DIR / "text-recognition.onnx"
_SHORTEST = 736  # side of a picture for the detection, smaller ones are enlarged
_IS_TEXT, _IS_LINE = 0.3, 0.5  # chance for a pixel, and on average for a line
_GROWTH = 1.6  # the detection marks only the core of a line
_IS_UPSIDE_DOWN = 0.9
_HEIGHT = 48  # of a line for the other two models
_DIRECTION_WIDTH, _RECOGNITION_WIDTH = 192, 320  # the recognition also takes longer lines
_IS_READ, _IS_CLEAR = 0.5, 0.9


@dataclass(frozen=True)
class Line:
    text: str
    score: float  # how sure the recognition is, from 0 to 1
    corners: tuple[tuple[float, float], ...] = ()
    quarters: int = 0  # that the picture must be turned to the left to read it


def _letters(model: Path) -> list[str]:
    """What the numbers from the recognition stand for. The file of the model holds it as text."""
    data = model.read_bytes()
    place = data.index(b"\n\x09character\x12") + 12
    size = shift = 0
    while True:  # seven bits of the length per byte
        size |= (data[place] & 127) << shift
        shift += 7
        place += 1
        if data[place - 1] < 128:
            break
    return ["", *data[place : place + size].decode().splitlines(), " "]


def _run(network: cv2.dnn.Net, gray: np.ndarray, width: int | None = None) -> np.ndarray:
    """``width`` leaves room at the right side."""
    batch = np.zeros((1, 3, gray.shape[0], width or gray.shape[1]), np.float32)
    batch[..., : gray.shape[1]] = gray.astype(np.float32) / 127.5 - 1
    network.setInput(batch)
    return network.forward()[0]


def _in_order(corners: np.ndarray) -> np.ndarray:
    """Clockwise, from the upper left one."""
    by_x = corners[np.argsort(corners[:, 0])]
    left, right = (side[np.argsort(side[:, 1])] for side in (by_x[:2], by_x[2:]))
    return np.float32([left[0], right[0], right[1], left[1]])


def _cut_out(gray: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, bool]:
    """A line that lies, and whether it was standing."""
    sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    width, height = int(max(sides[0], sides[2])), int(max(sides[1], sides[3]))
    goal = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    line = cv2.warpPerspective(
        gray,
        cv2.getPerspectiveTransform(corners, goal),
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if height < 1.5 * width:
        return line, False
    return np.ascontiguousarray(np.rot90(line)), True


def _with_height(line: np.ndarray) -> np.ndarray:
    height, width = line.shape
    return cv2.resize(line, (math.ceil(_HEIGHT * width / height), _HEIGHT))


class TextReader:
    def __init__(self) -> None:
        self._detection, self._direction, self._recognition = (
            cv2.dnn.readNetFromONNX(str(model)) for model in (DETECTION, DIRECTION, RECOGNITION)
        )
        self._letters = _letters(RECOGNITION)

    def __call__(self, gray: np.ndarray) -> list[Line]:
        """All lines in an 8-bit picture, whatever their direction."""
        lines = []
        for corners in self._find(gray):
            line, was_standing = _cut_out(gray, corners)
            text, score, is_upside_down = self._read(line)
            if text.strip() and score >= _IS_READ:
                places = tuple((float(x), float(y)) for x, y in corners)
                lines.append(Line(text, score, places, was_standing + 2 * is_upside_down))
        return lines

    def _find(self, gray: np.ndarray) -> list[np.ndarray]:
        """The corners of every line."""
        height, width = gray.shape
        scale = max(1, _SHORTEST / min(height, width))
        size = [round(int(side * scale) / 32) * 32 for side in (width, height)]
        chances = _run(self._detection, cv2.resize(gray, size))[0]
        marked = cv2.dilate((chances > _IS_TEXT).astype(np.uint8), np.ones((2, 2), np.uint8))
        found = []
        for contour in cv2.findContours(marked, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            centre, (w, h), angle = cv2.minAreaRect(contour)
            if min(w, h) < 3:
                continue
            core = np.zeros_like(marked)
            cv2.fillPoly(core, [cv2.boxPoints((centre, (w, h), angle)).astype(np.int32)], 1)
            if cv2.mean(chances, core)[0] < _IS_LINE:
                continue
            more = _GROWTH * w * h / (w + h)
            corners = cv2.boxPoints((centre, (w + more, h + more), angle))
            corners = np.round(corners * (width / size[0], height / size[1]))
            corners = _in_order(np.clip(corners, 0, (width - 1, height - 1)))
            if min(np.linalg.norm(corners[0] - corners[[1, 3]], axis=1)) >= 4:
                found.append(corners)
        return sorted(found, key=lambda corners: (corners[0][1], corners[0][0]))

    def _read(self, line: np.ndarray) -> tuple[str, float, bool]:
        """The text, how sure it is and whether it was upside down."""
        height, width = line.shape
        middle = math.ceil(height * _DIRECTION_WIDTH / _HEIGHT)
        left = max(0, (width - middle) // 2)
        part = _with_height(line[:, left : left + middle])[:, :_DIRECTION_WIDTH]
        is_upside_down = bool(_run(self._direction, part, _DIRECTION_WIDTH)[1] > _IS_UPSIDE_DOWN)
        text, score = self._recognise(line, is_upside_down)
        if score < _IS_CLEAR:  # the direction may be wrong
            other, better = self._recognise(line, not is_upside_down)
            if better > score:
                return other, better, not is_upside_down
        return text, score, is_upside_down

    def _recognise(self, line: np.ndarray, is_upside_down: bool) -> tuple[str, float]:
        line = _with_height(cv2.rotate(line, cv2.ROTATE_180) if is_upside_down else line)
        chances = _run(self._recognition, line, max(line.shape[1], _RECOGNITION_WIDTH))
        # The same letter in several columns side by side counts once, and 0 is no letter.
        numbers = chances.argmax(axis=1)
        is_new = (numbers != 0) & (np.diff(numbers, prepend=0) != 0)
        text = "".join(self._letters[number] for number in numbers[is_new])
        return text, float(chances.max(axis=1)[is_new].mean()) if text else 0.0
