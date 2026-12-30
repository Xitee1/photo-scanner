from datetime import datetime

import pytest

from photo_scanner import dates


@pytest.mark.parametrize(
    ("typed", "date"),
    [
        ("1965", "1965"),
        ("07.1965", "1965-07"),
        ("7.1965", "1965-07"),
        ("1965-07", "1965-07"),
        ("Juli 1965", "1965-07"),
        ("sept. 1965", "1965-09"),
        ("14.07.1965", "1965-07-14"),
        ("1965-07-14", "1965-07-14"),
        ("14. März 1965", "1965-03-14"),
        ("14 March 1965", "1965-03-14"),
        (" 1960-1965 ", "1960/1965"),
        ("1960–1965", "1960/1965"),
        ("1960 bis 1965", "1960/1965"),
        ("07.1965 - 08.1965", "1965-07/1965-08"),
        ("1965-07-1965-08", "1965-07/1965-08"),
        ("Juli 1965 – 3. August 1965", "1965-07/1965-08-03"),
        ("1960/1965-07", "1960/1965-07"),
        ("20.07.1965 - 07.1965", "1965-07-20/1965-07"),
        ("07.1965 - 1965", "1965-07/1965"),
        ("1965 - 1965", "1965"),
    ],
)
def test_understands_what_is_typed(typed, date):
    assert dates.parse(typed) == date
    assert dates.parse(date) == date


@pytest.mark.parametrize(
    "typed",
    [
        "",
        "65",
        "13.1965",
        "31.02.1965",
        "1965-7-14",
        "summer 1965",
        "1965-07-14T12:00",
        "0965",
        "1965-1960",
        "08.1965 - 07.1965",
        "1965-07-14 - 1965-07-13",
        "1960 - summer 1965",
        "1960-1965-1970",
        "1960 -",
    ],
)
def test_refuses_other_texts(typed):
    assert dates.parse(typed) is None


@pytest.mark.parametrize(
    ("date", "day"),
    [("1965", (1965, 1, 1)), ("1965-07-14", (1965, 7, 14)), ("1960-05/1965", (1960, 5, 1))],
)
def test_first_day(date, day):
    assert dates.moment(date) == datetime(*day, 12)


@pytest.mark.parametrize(
    ("value", "date", "hour"),
    [
        ("1965-07-14T15:30:00+02:00", "1965-07-14", 15),
        ("1965-07-14", "1965-07-14", 12),
        ("1965", "1965", 12),
    ],
)
def test_reads_dates_of_other_programs(value, date, hour):
    found, moment = dates.from_xmp(value)
    assert (found, moment.hour) == (date, hour)


def test_ignores_broken_dates_of_other_programs():
    assert dates.from_xmp("0000-00-00T00:00:00") is None
