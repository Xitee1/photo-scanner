"""When a photo was taken. For old photos often only the year or a period is known.

A date is kept as "1965", "1965-07" or "1965-07-14", a period as two of them: "1960/1965-07".
"""

import re
from datetime import datetime

_YEAR = r"(?P<year>1[89]\d\d|20\d\d)"
_NAME = r"(?P<name>[^\W\d_]{3,})\.?"
_FORMS = [
    re.compile(form)
    for form in (
        _YEAR,
        rf"(?P<month>\d\d?)\.{_YEAR}",
        rf"{_YEAR}-(?P<month>\d\d)",
        rf"(?P<day>\d\d?)\.(?P<month>\d\d?)\.{_YEAR}",
        rf"{_YEAR}-(?P<month>\d\d)-(?P<day>\d\d)",
        rf"(?:(?P<day>\d\d?)\.? ?)?{_NAME} {_YEAR}",
    )
]
_MONTHS = [
    names.split()
    for names in (
        "januar january",
        "februar february",
        "märz maerz march",
        "april",
        "mai may",
        "juni june",
        "juli july",
        "august",
        "september",
        "oktober october",
        "november",
        "dezember december",
    )
]
_BETWEEN = re.compile(r" ?[-–—/] ?| (?:bis|to) ")
_XMP = re.compile(r"(\d{4}(?:-\d\d){0,2})(?:T(\d\d):(\d\d))?")


def _month(name: str) -> int | None:
    """The number of a month, German or English and also shortened."""
    for number, names in enumerate(_MONTHS, 1):
        if any(known.startswith(name.lower()) for known in names):
            return number
    return None


def _parse_one(text: str) -> str | None:
    for form in _FORMS:
        if not (match := form.fullmatch(text)):
            continue
        parts = match.groupdict()
        month = _month(parts["name"]) if parts.get("name") else int(parts.get("month") or 0)
        if month is None:
            return None
        numbers = [int(parts["year"]), month, int(parts.get("day") or 0)]
        numbers = numbers[: 1 + ("name" in parts or "month" in parts) + bool(parts.get("day"))]
        try:
            datetime(*[*numbers, 1, 1][:3])
        except ValueError:  # for example 31.02.1965
            return None
        return "-".join(f"{number:02}" for number in numbers)
    return None


def parse(text: str) -> str | None:
    """What somebody has typed, None if it is not a date or a period."""
    text = " ".join(text.split())
    if one := _parse_one(text):
        return one
    for match in _BETWEEN.finditer(text):
        start, end = _parse_one(text[: match.start()]), _parse_one(text[match.end() :])
        if start and end:
            if start == end:
                return start
            last_day = end + "-12-31"[3 * end.count("-") :]  # of the end, for comparing texts
            return f"{start}/{end}" if last_day >= start else None
    return None


def moment(date: str) -> datetime:
    """The first day of a date or period at noon."""
    parts = [int(part) for part in date.partition("/")[0].split("-")]
    return datetime(*[*parts, 1, 1][:3], hour=12)


def from_xmp(value: str) -> tuple[str, datetime] | None:
    """The date in an XMP entry and its time, without the time zone."""
    match = _XMP.match(value)
    if not match or not (date := _parse_one(match[1])):
        return None
    day = moment(date)
    if match[2]:
        day = day.replace(hour=int(match[2]) % 24, minute=int(match[3]) % 60)
    return date, day
