"""How the name of a file tells to which photo it belongs."""

import re
from collections.abc import Collection, Iterable

LAST_NUMBER = 999  # of a scan or note
_PART = re.compile(r"^(?P<name>.+?)-(?P<note>note-)?(?P<number>[1-9]\d{0,2})$")


def owner_of(stem: str) -> str | None:
    """The photo to which a picture belongs if this is one of its scans or notes."""
    part = _PART.match(stem)
    return part and part["name"]


def group(images: Iterable[str], others: Collection[str]) -> dict[str, tuple[str, str, int]]:
    """To which photo every picture belongs, what it is of it and its number.

    All names are without suffix. ``others`` are photos that are known from other files.
    """
    images = list(images)
    known, groups = {*images, *others}, {}
    for stem in images:
        part = _PART.match(stem)
        # "foto-12" is only a scan if there is a photo called "foto".
        if part and part["name"] in known:
            kind = "note" if part["note"] else "scan"
            groups[stem] = part["name"], kind, int(part["number"])
        else:
            groups[stem] = stem, "master", 0
    return groups
