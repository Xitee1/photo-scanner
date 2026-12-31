"""When a photo was taken. For old photos often only the year or a period is known.

A date is kept as "1965", "1965-07" or "1965-07-14", a period as two of them: "1960/1965-07".
"""

import re
from dataclasses import dataclass
from datetime import date as Day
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
        "märz maerz marz mrz march",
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


class FutureDateError(ValueError):
    """Nobody has a photo from then."""


class NoSuchDateError(ValueError):
    """It has the form of a date, for example 31.02.1965."""


_SHORT_YEAR = r"(?P<y>\d\d)"
_DECADE = re.compile(r"(?:the )?(?P<y>\d\d(?:\d\d)?)(?:er(?: jahre)?|'?s)", re.I)
_SEASON = re.compile(
    r"(?P<name>[^\W\d_]+) (?P<y>1[89]\d\d|20\d\d|\d\d)(?:/(?P<next>\d\d(?:\d\d)?))?"
)
_SEASONS = {  # the first month, they last for three
    3: "frühling frühjahr spring",
    6: "sommer summer",
    9: "herbst autumn fall",
    12: "winter",
}


def typed(text: str, today: Day | None = None) -> str | None:
    """Also what only people write, like "5.8.74", "03/1981", "1970er" or "Sommer 74"."""
    today = today or Day.today()
    text = " ".join(text.split())
    date = parse(text) or _short(text, today)
    parts = date.split("/") if date else []
    if not date and (date := _decade(text, today) or _season(text, today)):
        parts = [date.partition("/")[0]]  # it may last longer than until now
    if any(moment(part).date() > today for part in parts):
        raise FutureDateError(text)
    if not date and _has_form(text):
        raise NoSuchDateError(text)
    return date


def _has_form(text: str) -> bool:
    """Whether a text would be a date if there were such a day or month."""
    text = re.sub(r"^(\d\d?\.\d\d?\.)(\d\d)$", r"\g<1>19\2", text)  # the century does not matter
    names = [m.groupdict().get("name") for form in _FORMS if (m := form.fullmatch(text))]
    return any(name is None or _month(name) for name in names)


def _short(text: str, today: Day) -> str | None:
    """A month after a slash, or a year with two digits, if it cannot be a day or a month."""
    if match := re.fullmatch(rf"(?P<month>\d\d?)/{_YEAR}", text):
        return _parse_one(f"{match['month']}.{match['year']}")
    if match := re.fullmatch(rf"(?P<rest>\d\d?\.\d\d?\.){_SHORT_YEAR}", text):
        return _parse_one(f"{match['rest']}{_full_year(match['y'], today)}")
    match = re.fullmatch(rf"(?P<month>\d\d?)[./]{_SHORT_YEAR}", text)
    if match and int(match["y"]) > 31:
        return _parse_one(f"{match['month']}.{_full_year(match['y'], today)}")
    return None


def _decade(text: str, today: Day) -> str | None:
    match = _DECADE.fullmatch(text)
    if not match or int(match["y"]) % 10:
        return None
    if len(match["y"]) == 2 and int(match["y"]) < 30:
        return None  # nobody knows which century
    first = _full_year(match["y"], today)
    return f"{first}/{first + 9}" if first >= 1800 else None


def _season(text: str, today: Day) -> str | None:
    match = _SEASON.fullmatch(text)
    if not match:
        return None
    first = next(
        (one for one, names in _SEASONS.items() if match["name"].lower() in names.split()), 0
    )
    year = _full_year(match["y"], today)
    last = f"{year + 1}-02" if first == 12 else f"{year}-{first + 2:02}"
    if not first or (
        match["next"] and (first != 12 or int(match["next"]) % 100 != (year + 1) % 100)
    ):
        return None
    return f"{year}-{first:02}/{last}"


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


# --- Dates in a longer text ------------------------------------------------------------

FIRST_YEAR, FIRST_SHORT_YEAR = 1900, 1950  # earlier ones are something else
# A comma may stand between the place and the date, but not between two numbers.
_BEGIN, _END = r"(?<![\w.,/'-])(?<![./-] )(?<!\d, )", r"(?!\d)(?! ?[.,/-] ?\d)"
_SHORT = r"'?(?P<y>\d{4}|\d\d)"
_MONTH = r"(?P<name>[^\W\d_]{3,9})"
_IN_TEXT = [
    re.compile(_BEGIN + form + _END)
    for form in (
        rf"(?P<a>\d\d?) ?(?P<sign>[./-]) ?(?P<b>\d\d?) ?[./-] ?{_SHORT}",
        r"(?P<y>\d{4}) ?[./-] ?(?P<month>\d\d?) ?[./-] ?(?P<day>\d\d?)",
        rf"(?P<day>\d\d?)[. ] ?{_MONTH}[. ,]? ?{_SHORT}",
        rf"{_MONTH}[. ] ?(?P<day>\d\d?),? (?P<y>\d{{4}})",
        rf"{_MONTH}[. ,]? ?{_SHORT}",
        r"(?P<y>\d{4})-(?P<month>\d\d)",
        rf"(?P<month>\d\d) ?(?P<sign>[./-]) ?{_SHORT}",
        r"(?P<month>\d)(?P<sign>[./-])(?P<y>\d{4})",
        r"(?P<month>\d)(?P<sign>/)(?P<y>\d\d)",
    )
]


@dataclass(frozen=True)
class Found:
    dates: list[str]  # several if day and month can be mixed up
    is_clear: bool  # nobody would read it in another way
    start: int  # place in the text
    end: int


def _full_year(text: str, today: Day) -> int:
    """Two digits stand for the last year that is not in the future."""
    if len(text) == 4:
        return int(text)
    century = today.year // 100 * 100
    return century + int(text) - (100 if century + int(text) > today.year else 0)


def _checked(today: Day, short: bool, *numbers: int) -> str | None:
    """A date if there is such a day and it is neither too early nor in the future."""
    try:
        first = Day(*[*numbers, 1, 1][:3])
    except ValueError:
        return None
    if first.year < (FIRST_SHORT_YEAR if short else FIRST_YEAR) or first > today:
        return None
    return "-".join(f"{number:02}" for number in numbers)


def _in_match(match: re.Match, today: Day) -> tuple[list[str | None], bool]:
    """What a match may mean, and whether it is clear."""
    parts = match.groupdict()
    is_short = len(parts["y"]) == 2
    year = _full_year(parts["y"], today)
    if "a" in parts:
        a, b = int(parts["a"]), int(parts["b"])
        day_first, month_first = ((year, b, a), (year, a, b))
        orders = [day_first] if parts["sign"] == "." and b <= 12 else [day_first, month_first]
        found = [_checked(today, is_short, *order) for order in orders]
        return found, True
    month = _month(parts["name"]) if parts.get("name") else int(parts["month"])
    if not month:
        return [], False
    if parts.get("day"):
        return [_checked(today, is_short, year, month, int(parts["day"]))], True
    # "04.05" and "Mai 12" may also be a day, and so may "04/15".
    last_day = 12 if parts.get("sign") == "." else 31
    is_clear = not is_short or int(parts["y"]) > last_day or int(parts["y"]) == 0
    return [_checked(today, is_short, year, month)], is_clear


def find(text: str, today: Day | None = None) -> list[Found]:
    """All dates in a text. Numbers without the form of a date do not count."""
    today = today or Day.today()
    found: list[Found] = []
    for form in _IN_TEXT:
        for match in form.finditer(text):
            start, end = match.span()
            if any(start < other.end and other.start < end for other in found):
                continue
            meanings, is_clear = _in_match(match, today)
            if known := list(dict.fromkeys(filter(None, meanings))):
                found.append(Found(known, is_clear and len(known) == 1, start, end))
    return sorted(found, key=lambda one: one.start)
