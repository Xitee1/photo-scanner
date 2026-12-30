"""When a photo was taken. For old photos often only the year or the month is known."""

import re
from datetime import datetime

_YEAR = r"(?P<year>1[89]\d\d|20\d\d)"
_FORMS = [
    re.compile(form)
    for form in (
        _YEAR,
        rf"(?P<month>\d\d?)\.{_YEAR}",
        rf"{_YEAR}-(?P<month>\d\d)",
        rf"(?P<day>\d\d?)\.(?P<month>\d\d?)\.{_YEAR}",
        rf"{_YEAR}-(?P<month>\d\d)-(?P<day>\d\d)",
    )
]
_XMP = re.compile(r"(\d{4}(?:-\d\d){0,2})(?:T(\d\d):(\d\d))?")


def moment(text: str) -> datetime | None:
    """The first day that a date like "1965", "07.1965" or "1965-07-14" can mean, at noon."""
    for form in _FORMS:
        if match := form.fullmatch(text):
            parts = {name: int(value) for name, value in match.groupdict().items()}
            try:
                return datetime(**{"month": 1, "day": 1, **parts}, hour=12)
            except ValueError:  # for example 31.02.1965
                return None
    return None


def from_xmp(value: str) -> tuple[str, datetime] | None:
    """The date in an XMP entry as a text for ``moment`` and with its time, without time zone."""
    match = _XMP.match(value)
    if not match or not (day := moment(match[1])):
        return None
    if match[2]:
        day = day.replace(hour=int(match[2]) % 24, minute=int(match[3]) % 60)
    return match[1], day
