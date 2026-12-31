"""Reads what is written on the back of a photo, above all the date that a lab has stamped on it.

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
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import date
from difflib import SequenceMatcher

import cv2
import numpy as np

from photo_scanner import dates, images
from photo_scanner.images import MM_PER_INCH
from photo_scanner.text import Line, TextReader
from photo_scanner.workers import start_lasting

log = logging.getLogger(__name__)

SIZE, DPI = 2000, 300  # of the picture for the recognition, at most
SECONDS = 180  # that it may take
MEMORY = 900_000_000  # it needs about 700 MB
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
class Reading:
    dates: list[str]  # all that it may be
    sure: bool  # there is one, and it can only be the stamp of the lab
    text: str = ""  # what somebody has written about the photo, if all of it is clear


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


def _place(line: Line) -> tuple[float, float, float]:
    """How far down and to the right the middle of a line is for a reader, and its height."""
    corners = np.float32(line.corners)
    x, y = corners.mean(axis=0)
    width, height = np.ptp(corners, axis=0)
    down, right = ((y, x), (-x, y), (-y, -x), (x, -y))[line.quarters]
    return float(down), float(right), float(width if line.quarters % 2 else height)


def caption(lines: list[Line], today: date | None = None) -> str:
    """What somebody has written, without stamps, numbers and the print of the paper maker.

    Empty if a part of it is not clear, half a sentence helps nobody.
    """
    written = [
        line
        for line in lines
        if re.search(r"[^\W\d_]{3}", line.text)
        and not is_maker(line.text)
        and not any(_is_stamp(line, found) for found in dates.find(line.text, today))
    ]
    if any(line.score < CONFIDENT for line in written):
        return ""
    if len({line.quarters for line in written}) != 1:
        return ""  # nothing, or it is not one text
    rows: list[list[tuple[float, float, float, str]]] = []
    for place in sorted((*_place(line), line.text.strip()) for line in written):
        if rows and place[0] - rows[-1][-1][0] < place[2] / 2:
            rows[-1].append(place)
        else:
            rows.append([place])
    return "\n".join(
        " ".join(text for *_, text in sorted(row, key=lambda place: place[1])) for row in rows
    )


# --- The recognition, in its own process -----------------------------------------------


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
    read = TextReader()
    gray, lines, found = _best_view(read, gray, today)
    darkness = _darkness(gray)
    faint = read(np.clip(255 - 7 * darkness, 0, 255).astype(np.uint8))
    if not found:
        lines = faint
    else:
        lines += [line for line in faint if not any(_overlap(line, other) for other in lines)]
    log.debug("read %s", [(line.text, round(line.score, 2)) for line in lines])
    reading = judge(lines, _has_marks(darkness, lines, dpi), today)
    everything = list(dict.fromkeys([*reading.dates, *found]))
    if everything != reading.dates:
        reading = Reading(everything, False)
    return replace(reading, text=caption(lines, today))


def _best_view(
    read: TextReader, gray: np.ndarray, today: date | None
) -> tuple[np.ndarray, list[Line], list[str]]:
    """The picture turned so that a date can be read, its lines, and the dates of all views.

    The recognition finds text in every direction, but it does not read it equally well. Two views
    check each other, the others are only tried if there are numbers without a date.
    """
    best, found = (gray, []), []
    for quarters, size in enumerate(_DOTS):
        view = np.ascontiguousarray(np.rot90(gray, quarters))
        dots = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        lines = read(cv2.GaussianBlur(cv2.erode(view, dots), (0, 0), 1.5))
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
    cv2.setNumThreads(_THREADS)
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

    def __init__(
        self,
        on_read: Callable[[object, Reading], None],
        room: Callable[[int], AbstractContextManager[None]] = lambda need: nullcontext(),
    ) -> None:
        self._on_read = on_read  # gets the mark that came with the picture
        self._room = room  # waits for this many bytes
        self._pictures: queue.Queue[tuple[object, bytes, float]] = queue.Queue()
        self._process: subprocess.Popen[bytes] | None = None
        self._is_closed = False

    def start(self) -> None:
        start_lasting("backs", self._run)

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
            try:
                with self._room(MEMORY):
                    if self._is_closed:
                        return
                    try:
                        reading = self._read(picture, dpi)
                    except (OSError, ValueError, subprocess.SubprocessError):
                        if self._is_closed:
                            return
                        log.exception("cannot read the back of a photo")
                        reading = NOTHING
                self._on_read(mark, reading)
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
        )
        try:
            answer, _ = self._process.communicate(picture, timeout=SECONDS)
        finally:
            self._process.kill()
        return Reading(**json.loads(answer))


if __name__ == "__main__":
    main()
