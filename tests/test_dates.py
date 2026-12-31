from datetime import date as Day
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
    ("text", "date"),
    [
        ("5.8.74", "1974-08-05"),
        ("5.8.26", "2026-08-05"),
        ("5.8.27", "1927-08-05"),
        ("03/1981", "1981-03"),
        ("3/1981", "1981-03"),
        ("03/81", "1981-03"),
        ("7.74", "1974-07"),
        ("1970er", "1970/1979"),
        ("1970er Jahre", "1970/1979"),
        ("70er", "1970/1979"),
        ("the 1970s", "1970/1979"),
        ("Sommer 1974", "1974-06/1974-08"),
        ("summer 1974", "1974-06/1974-08"),
        ("Winter 1974", "1974-12/1975-02"),
        ("Sommer 74", "1974-06/1974-08"),
        ("Winter 74/75", "1974-12/1975-02"),
        ("Winter 1974/75", "1974-12/1975-02"),
        ("1960-1965", "1960/1965"),
        ("31.12.2026", "2026-12-31"),
    ],
)
def test_understands_how_people_write_dates(text, date):
    found = dates.typed(text, Day(2026, 12, 31))
    assert found == date
    assert dates.parse(found) == found


@pytest.mark.parametrize(
    "text",
    [
        "",
        "65",
        "05.08",
        "13/1981",
        "20er",
        "1975er",
        "Sommer",
        "Sommer 1974/75",
        "Oma 1974",
    ],
)
def test_refuses_what_is_not_clear(text):
    assert dates.typed(text, Day(2026, 12, 31)) is None


@pytest.mark.parametrize("text", ["31.2.1974", "31.2.74", "1974-02-31", "13.1974", "31. Juni 1974"])
def test_there_is_no_such_date(text):
    with pytest.raises(dates.NoSuchDateError):
        dates.typed(text, Day(2026, 12, 31))


@pytest.mark.parametrize("text", ["2030", "01.01.2027", "1960-2030", "Sommer 2027"])
def test_nothing_was_taken_in_the_future(text):
    with pytest.raises(dates.FutureDateError):
        dates.typed(text, Day(2026, 12, 31))


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("Ostsee, Juli 1968", ["1968-07"]),
        ("Ostsee, 14.7.1968", ["1968-07-14"]),
        ("Oma, Rom, August 1974", ["1974-08"]),
        ("3, 14.7.1968", []),
        ("Bild 12, 7.1968", []),
    ],
)
def test_finds_a_date_after_a_place(text, found):
    assert [day for one in dates.find(text, Day(2026, 12, 31)) for day in one.dates] == found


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
