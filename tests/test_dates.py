from datetime import datetime

import pytest

from photo_scanner import dates


@pytest.mark.parametrize(
    ("text", "day"),
    [
        ("1965", (1965, 1, 1)),
        ("07.1965", (1965, 7, 1)),
        ("7.1965", (1965, 7, 1)),
        ("1965-07", (1965, 7, 1)),
        ("14.07.1965", (1965, 7, 14)),
        ("1965-07-14", (1965, 7, 14)),
    ],
)
def test_reads_dates(text, day):
    assert dates.moment(text) == datetime(*day, 12)


@pytest.mark.parametrize(
    "text",
    ["", "65", "13.1965", "31.02.1965", "1965-7-14", "summer 1965", "1965-07-14T12:00", "0965"],
)
def test_refuses_other_texts(text):
    assert dates.moment(text) is None


@pytest.mark.parametrize(
    ("value", "text", "hour"),
    [
        ("1965-07-14T15:30:00+02:00", "1965-07-14", 15),
        ("1965-07-14", "1965-07-14", 12),
        ("1965", "1965", 12),
    ],
)
def test_reads_dates_of_other_programs(value, text, hour):
    found, moment = dates.from_xmp(value)
    assert (found, moment.hour) == (text, hour)


def test_ignores_broken_dates_of_other_programs():
    assert dates.from_xmp("0000-00-00T00:00:00") is None
