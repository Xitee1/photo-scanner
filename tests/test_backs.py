"""Backs of photos are drawn here: the stamp of a dot matrix printer and the print of the maker."""

from datetime import date
from difflib import SequenceMatcher

import cv2
import numpy as np
import pytest

from photo_scanner import dates
from photo_scanner.backs import Line, Reader, Reading, caption, is_maker, judge, look
from photo_scanner.text import RECOGNITION
from tests.conftest import only_if

TODAY = date(2026, 12, 31)
with_models = only_if(RECOGNITION.exists(), "the models are not here")
DOTS = {  # 5 x 7, one number per row
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 2, 12),
    "A": (14, 17, 17, 31, 17, 17, 17),
    ".": (0, 0, 0, 0, 0, 12, 12),
    "/": (0, 1, 2, 4, 8, 16, 0),
    "<": (2, 4, 8, 16, 8, 4, 2),
    ">": (8, 4, 2, 1, 2, 4, 8),
    " ": (0, 0, 0, 0, 0, 0, 0),
}


def paper() -> np.ndarray:
    """10 x 15 cm with 300 dpi."""
    noise = np.random.default_rng(0).normal(0, 1.5, (1181, 1772))
    return cv2.GaussianBlur(240 + noise, (0, 0), 1).astype(np.float32)


def stamp(back: np.ndarray, text: str, x: int = 700, y: int = 250, step: int = 6) -> np.ndarray:
    for place, letter in enumerate(text):
        for row, bits in enumerate(DOTS[letter]):
            for column in range(5):
                if bits >> (4 - column) & 1:
                    centre = x + (place * 6 + column) * step, y + row * step
                    cv2.circle(back, centre, 2, 110, -1, cv2.LINE_AA)
    return back


def maker(back: np.ndarray, text: str = "FUJICOLOR PAPER") -> np.ndarray:
    layer = np.zeros((2400, 2400), np.uint8)
    for row, y in enumerate(range(100, 2400, 240)):
        for x in range(-300 + 200 * (row % 2), 2400, 700):
            cv2.putText(layer, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.4, 180, 3, cv2.LINE_AA)
    turn = cv2.getRotationMatrix2D((1200, 1200), 28, 1)
    layer = cv2.warpAffine(layer, turn, (2400, 2400))[600:1781, 300:2072]
    return back - 0.1 * layer


def strokes(back: np.ndarray) -> np.ndarray:
    x = np.arange(300, 1300)
    y = 800 + 60 * np.sin(x / 37) + 40 * np.sin(x / 11 + 1)
    cv2.polylines(back, [np.int32(np.stack([x, y], axis=1))], False, 90, 5, cv2.LINE_AA)
    return back


def typed(back: np.ndarray, *lines: str) -> np.ndarray:
    ink = np.zeros(back.shape, np.uint8)
    for number, line in enumerate(lines):
        place = 150, 420 + number * 90
        cv2.putText(ink, line, place, cv2.FONT_HERSHEY_COMPLEX, 1.5, 180, 2, cv2.LINE_AA)
    return back - ink


def read(back: np.ndarray, quarters: int = 0) -> Reading:
    return look(np.rot90(back, quarters).round().astype(np.uint8).copy(), 300, TODAY)


def is_like(text: str, right: str) -> bool:
    """A few letters may be wrong, somebody looks at it."""
    is_same = text.count("\n") == right.count("\n")
    return is_same and SequenceMatcher(None, text, right).ratio() > 0.9


@with_models
@pytest.mark.parametrize("quarters", range(4))
def test_stamp_and_print_of_the_maker(quarters):
    assert read(maker(stamp(paper(), "04.96<18A>")), quarters) == Reading(["1996-04"], True)


@with_models
def test_stamp_alone():
    assert read(stamp(paper(), "12.04.96"), 1) == Reading(["1996-04-12"], True)


@with_models
def test_stamp_beside_handwriting():
    assert read(strokes(stamp(paper(), "04.96<18A>"))) == Reading(["1996-04"], False)
    # It is certainly the back of a photo if the maker of the paper is known.
    assert read(strokes(maker(stamp(paper(), "04.96<18A>")))) == Reading(["1996-04"], True)


@with_models
def test_letter():
    text = "Dear Anna,", "we came home on 12.04.1996 and", "found your letter. Many thanks!"
    found = read(typed(paper(), *text))
    assert (found.dates, found.sure) == (["1996-04-12"], False)
    assert is_like(found.text, "\n".join(text))


@with_models
@pytest.mark.parametrize("quarters", range(4))
def test_text_about_the_photo(quarters):
    back = typed(stamp(paper(), "04.96<18A>"), "Holidays at the lake", "with Grandma")
    assert is_like(read(back, quarters).text, "Holidays at the lake\nwith Grandma")


@with_models
def test_no_text_about_the_photo():
    assert not read(maker(stamp(paper(), "04.96<18A>"))).text
    assert not read(strokes(paper())).text


@with_models
def test_several_dates():
    back = stamp(stamp(maker(paper()), "04.96<18A>"), "05.98", 300, 900)
    found = read(back)
    assert sorted(found.dates) == ["1996-04", "1998-05"] and not found.sure


@with_models
def test_day_and_month_mixed_up():
    back = maker(stamp(paper(), "04/05/96"))
    assert read(back) == Reading(["1996-05-04", "1996-04-05"], False)


@with_models
def test_nothing_to_read():
    assert read(strokes(paper())) == Reading([], False)
    assert read(maker(paper())) == Reading([], False)


@pytest.mark.parametrize(
    ("text", "found", "is_clear"),
    [
        ("04.96<18A >", ["1996-04"], True),
        ("04/96", ["1996-04"], True),
        ("04-1996", ["1996-04"], True),
        ("APR 96", ["1996-04"], True),
        ("MAI 1998 12A", ["1998-05"], True),
        ("12. März 1998", ["1998-03-12"], True),
        ("AUG 5, 1987", ["1987-08-05"], True),
        ("9.11.2001 N N N", ["2001-11-09"], True),
        ("04/25/96", ["1996-04-25"], True),
        ("04/05/96", ["1996-05-04", "1996-04-05"], False),
        ("04.05", ["2005-04"], False),
        ("Mai 12", ["2012-05"], False),
        ("12.27", [], None),  # neither 2027 nor 1927
        ("31.02.96", [], None),
        ("13.96", [], None),
        ("04.96.12.33", [], None),
        ("0171/234567", [], None),
        ("1996", [], None),
        ("No. 1234 10x15", [], None),
        ("Marta 96", [], None),
    ],
)
def test_forms_of_a_date(text, found, is_clear):
    matches = dates.find(text, TODAY)
    assert [day for match in matches for day in match.dates] == found
    assert is_clear is None or matches[0].is_clear == is_clear


def test_print_of_the_maker():
    for text in ("FUJICOLOR PAPER", "JICOLOR PAP", "FUJICOLOR PAFER", "Kodak", "AGFA", "KONICA CO"):
        assert is_maker(text), text
    for text in ("ER", "Anna", "with my Kodak", "Colorado", "04.96<18A>", "Papa"):
        assert not is_maker(text), text


def test_only_a_stamp_is_sure():
    def sure(*texts: str, marks: bool = False, score: float = 0.97) -> bool:
        return judge([Line(text, score) for text in texts], marks, TODAY).sure

    assert sure("04.96<18A>")
    assert sure("04.96<18A>", "04.96<18A>")
    assert sure("04.96", "FUJICOLOR", "Oma in Rom", marks=True)
    assert not sure("04.96", marks=True)
    assert not sure("04.96", "Oma in Rom")
    assert not sure("Rom, 12.04.96", "FUJICOLOR")
    assert not sure("04.96<18A>", score=0.7)


def box(x: int, y: int) -> tuple[tuple[int, int], ...]:
    """A line of 300 x 40 pixels."""
    return (x, y), (x + 300, y), (x + 300, y + 40), (x, y + 40)


def test_only_clear_text_is_suggested():
    lines = [
        Line("with Grandma", 0.95, box(100, 200)),
        Line("the lake", 0.95, box(420, 110)),
        Line("Holidays at", 0.95, box(100, 100)),
    ]
    text = "Holidays at the lake\nwith Grandma"
    assert caption(lines, TODAY) == text
    around = [
        Line("04.96<18A>", 0.95, box(500, 900), 2),
        Line("FUJICOLOR PAPER", 0.7, box(800, 900), 1),
        Line("No. 1234 10x15", 0.6, box(0, 900)),
    ]
    assert caption([*lines, *around], TODAY) == text
    assert caption([Line("Rome, 12.04.96", 0.95, box(0, 0))], TODAY) == "Rome, 12.04.96"
    assert caption(around, TODAY) == ""
    assert caption([*lines, Line("Grandoa anl", 0.7, box(100, 300))], TODAY) == ""
    assert caption([*lines, Line("Kiosk", 0.95, box(900, 100), 1)], TODAY) == ""


@with_models
def test_reads_in_the_background():
    found = []
    reader = Reader(lambda mark, reading: found.append((mark, reading)))
    reader.start()
    back = np.repeat(maker(stamp(paper(), "04.96<18A>"))[..., None], 3, axis=2)
    reader.add("first", (back / 255 * 65535).astype(np.uint16), 300)
    reader.wait()
    assert found == [("first", Reading(["1996-04"], True))]
    reader.close()
