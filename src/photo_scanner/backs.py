"""Reads the date that a photo lab has stamped on the back of a photo.

The text recognition needs much memory, so it runs in a process of its own that ends after every
picture. It gets a picture on stdin and answers with a line of JSON.
"""

import json
import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date
from difflib import SequenceMatcher

import cv2
import numpy as np

from photo_scanner import dates, images
from photo_scanner.images import MM_PER_INCH
from photo_scanner.workers import free_memory

log = logging.getLogger(__name__)

SIZE, DPI = 2000, 300  # of the picture for the recognition, at most
SECONDS = 180  # that it may take
MEMORY = 900_000_000  # that has to be free, it needs about 600 MB
CONFIDENT = 0.9
_THREADS = 2
# How far the dots of a dot matrix printer are enlarged in pixels, so that they touch each other.
# One value for every direction that is tried.
_DOTS = (7, 5, 7, 3)
_PROCESS = [sys.executable, "-m", "photo_scanner.backs"]

# What makers print on their paper. It is faint and often cut off.
_MAKERS = [
    "FUJICOLORPAPER",
    "FUJICOLORCRYSTALARCHIVEPAPER",
    "FUJIFILMPAPER",
    "THISPAPERMANUFACTUREDBYKODAK",
    "KODAKROYALPAPER",
    "KODAKPROFESSIONALENDURAPAPER",
    "KODAKEKTACOLORPAPER",
    "KODAKPAPER",
    "AGFACOLORPAPER",
    "AGFAPHOTOPAPER",
    "AGFAPRESTIGE",
    "AGFAGEVAERT",
    "KONICACOLORPAPER",
    "KONICAMINOLTAPAPER",
    "SAKURACOLORPAPER",
    "ILFORDMULTIGRADE",
    "ILFORDPAPER",
    "MITSUBISHIPAPER",
    "ORWOCOLOR",
    "POLAROID",
]
_BRANDS = {"FUJI", "AGFA", "ORWO"}  # too short for a comparison


@dataclass(frozen=True)
class Line:
    text: str
    score: float  # how sure the recognition is, from 0 to 1
    corners: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class Reading:
    dates: list[str]  # all that it may be
    sure: bool  # there is one, and it can only be the stamp of the lab


NOTHING = Reading([], False)


# --- What the text means ---------------------------------------------------------------


def is_maker(text: str) -> bool:
    """Whether a line is the print of the paper maker, also if parts are missing or misread."""
    letters = re.sub(r"[^A-Z]", "", text.upper().replace("Ü", "U"))
    if letters in _BRANDS:
        return True
    if len(letters) < 5 or len(letters) < 0.7 * len(re.sub(r"\s", "", text)):
        return False
    for maker in _MAKERS:
        printed = maker * 2  # it is repeated without an end
        for start in range(len(maker)):
            part = printed[start : start + len(letters)]
            if sum(a == b for a, b in zip(letters, part, strict=False)) >= 0.8 * len(letters):
                return True
        if len(letters) > 8 and SequenceMatcher(None, letters, maker).ratio() > 0.85:
            return True
    return False


def _is_stamp(line: Line, found: dates.Found) -> bool:
    """Whether there are only numbers of the lab beside the date."""
    rest = line.text[: found.start] + " " + line.text[found.end :]
    return len(rest) <= 30 and not re.search(r"[^\W\d_]{3}|[a-zäöüß]{2}", rest)


def judge(lines: list[Line], has_marks: bool, today: date | None = None) -> Reading:
    """What is known about the date after everything was read.

    ``has_marks`` tells whether there is anything on the paper that is not one of the lines.
    """
    found = [(line, date_) for line in lines for date_ in dates.find(line.text, today)]
    possible = list(dict.fromkeys(day for _, date_ in found for day in date_.dates))
    if len(possible) != 1:
        return Reading(possible, False)
    stamped = [
        line
        for line, date_ in found
        if date_.is_clear and line.score >= CONFIDENT and _is_stamp(line, date_)
    ]
    others = [line for line in lines if line not in [line for line, _ in found]]
    is_back = any(is_maker(line.text) for line in others)
    is_alone = not others and not has_marks
    return Reading(possible, len(stamped) == len(found) and (is_back or is_alone))


# --- The recognition, in its own process -----------------------------------------------


def _read(engine: Callable, image: np.ndarray) -> list[Line]:
    result = engine(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    if result.txts is None:
        return []
    return [
        Line(text, float(score), tuple((float(x), float(y)) for x, y in corners))
        for text, score, corners in zip(result.txts, result.scores, result.boxes, strict=True)
        if text.strip()
    ]


def _darkness(gray: np.ndarray) -> np.ndarray:
    """How much darker than the paper around it everything is, from 0 to 255."""
    height, width = gray.shape
    small = cv2.resize(
        gray, (max(1, width // 10), max(1, height // 10)), None, 0, 0, cv2.INTER_AREA
    )
    paper = cv2.resize(cv2.medianBlur(small, 21), (width, height), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(cv2.subtract(paper, gray).astype(np.float32), (0, 0), 1.8)


def _has_marks(darkness: np.ndarray, lines: list[Line], dpi: float) -> bool:
    """Whether there is writing or a drawing beside the lines. Specks of dirt do not count."""
    px = dpi / MM_PER_INCH
    marks = (darkness > 12).astype(np.uint8)
    border = round(3 * px)
    marks[:border] = marks[-border:] = 0
    marks[:, :border] = marks[:, -border:] = 0
    for line in lines:
        box = np.int32(line.corners)
        cv2.fillPoly(marks, [box], 0)
        cv2.polylines(marks, [box], True, 0, round(5 * px))
    size = round(px) | 1
    marks = cv2.morphologyEx(marks, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(marks)
    longest = stats[1:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max() if count > 1 else 0
    return bool(longest > 2.5 * px)


def look(gray: np.ndarray, dpi: float, today: date | None = None) -> Reading:
    """Read an 8-bit picture of the back of a photo, which may lie in any direction."""
    from rapidocr import RapidOCR  # loads much

    params = {
        "Global.log_level": "error",
        "EngineConfig.onnxruntime.intra_op_num_threads": _THREADS,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    engine = RapidOCR(params=params)
    gray, lines, found = _best_view(engine, gray, today)
    darkness = _darkness(gray)
    faint = _read(engine, np.clip(255 - 7 * darkness, 0, 255).astype(np.uint8))
    if not found:
        lines = faint
    else:
        lines += [line for line in faint if not any(_overlap(line, other) for other in lines)]
    log.debug("read %s", [(line.text, round(line.score, 2)) for line in lines])
    reading = judge(lines, _has_marks(darkness, lines, dpi), today)
    everything = list(dict.fromkeys([*reading.dates, *found]))
    return reading if everything == reading.dates else Reading(everything, False)


def _best_view(
    engine: Callable, gray: np.ndarray, today: date | None
) -> tuple[np.ndarray, list[Line], list[str]]:
    """The picture turned so that a date can be read, its lines, and the dates of all views.

    The recognition finds text in every direction, but it does not read it equally well. Two views
    check each other, the others are only tried if there are numbers without a date.
    """
    best, found = (gray, []), []
    for quarters, size in enumerate(_DOTS):
        view = np.ascontiguousarray(np.rot90(gray, quarters))
        dots = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        lines = _read(engine, cv2.GaussianBlur(cv2.erode(view, dots), (0, 0), 1.5))
        days = [day for line in lines for one in dates.find(line.text, today) for day in one.dates]
        if (days and not found) or not quarters:
            best = view, lines
        found = list(dict.fromkeys([*found, *days]))
        has_numbers = any(len(re.findall(r"\d", line.text)) >= 3 for line in lines)
        if quarters and (found or not has_numbers):
            break
    return *best, found


def _overlap(one: Line, other: Line) -> bool:
    first, second = (np.float32(line.corners) for line in (one, other))
    area = cv2.intersectConvexConvex(cv2.convexHull(first), cv2.convexHull(second))[0]
    return area > 0.3 * min(cv2.contourArea(first), cv2.contourArea(second))


def main() -> None:
    os.nice(10)  # scans and masters come first
    dpi = float(sys.argv[1])
    data = np.frombuffer(sys.stdin.buffer.read(), np.uint8)
    # The recognition may print something, so keep the real stdout for the answer.
    answer = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    reading = look(cv2.imdecode(data, cv2.IMREAD_GRAYSCALE), dpi)
    answer.write(json.dumps(asdict(reading)))
    answer.flush()


# --- For the app -----------------------------------------------------------------------


class Reader:
    """Reads one back after the other in the background."""

    def __init__(self, on_read: Callable[[object, Reading], None]) -> None:
        self._on_read = on_read  # gets the mark that came with the picture
        self._pictures: queue.Queue[tuple[object, bytes, float]] = queue.Queue()
        self._process: subprocess.Popen[bytes] | None = None
        self._is_closed = False

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True, name="backs").start()

    def close(self) -> None:
        self._is_closed = True
        if self._process:
            self._process.kill()

    def add(self, mark: object, image: np.ndarray, dpi: float) -> None:
        """Read a picture with square pixels. Only a small version is kept until then."""
        scale = min(1, DPI / dpi, SIZE / max(image.shape[:2]))
        size = round(image.shape[1] * scale), round(image.shape[0] * scale)
        small = images.to_bits(images.resize(np.ascontiguousarray(image), *size), 8)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.shape[2] == 3 else small
        self._pictures.put((mark, cv2.imencode(".png", gray)[1].tobytes(), dpi * scale))

    def wait(self) -> None:
        """Until everything is read."""
        self._pictures.join()

    def _run(self) -> None:
        while True:
            mark, picture, dpi = self._pictures.get()
            while free_memory() < MEMORY and not self._is_closed:
                time.sleep(1)
            try:
                self._on_read(mark, self._read(picture, dpi))
            except Exception:
                if not self._is_closed:
                    log.exception("cannot read the back of a photo")
            finally:
                self._pictures.task_done()

    def _read(self, picture: bytes, dpi: float) -> Reading:
        self._process = subprocess.Popen(
            [*_PROCESS, str(dpi)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # onnxruntime would report its use to Microsoft otherwise.
            env={**os.environ, "ORT_DISABLE_TELEMETRY": "1"},
        )
        try:
            answer, _ = self._process.communicate(picture, timeout=SECONDS)
        finally:
            self._process.kill()
        return Reading(**json.loads(answer))


if __name__ == "__main__":
    main()
