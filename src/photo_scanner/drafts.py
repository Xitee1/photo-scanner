"""Shows what a master will look like while it is still being calculated.

Turning, cropping and freshening up need all raw scans, and those may lie on a slow drive. What is
on the disk of this computer is enough for a picture on the screen: the small version for freshening
up, or the preview of the first raw scan. Nothing of this is ever saved in the album.
"""

import threading
from pathlib import Path

from photo_scanner import images
from photo_scanner.freshen import Look, Plain, visible
from photo_scanner.previews import LARGE, SMALL, Pictures
from photo_scanner.sidecar import MasterEntry
from photo_scanner.workers import Kept

KEPT = 30_000_000  # bytes of pictures, a large one has about 400 kB
PLAINS_KEPT = 60_000_000  # bytes, each has about 5 MB
_NONE = Look(brightness=0, contrast=0, cast=0)


def look_of(master: MasterEntry) -> tuple | None:
    """Everything about a master that somebody can change, None if its crop is not clear."""
    if "crop_mm" not in master or "angle" not in master or "first" in master:
        return None
    place = [master.get("turn", 0), round(float(master["angle"]), 3)]
    place += [round(float(value), 2) for value in master["crop_mm"]]
    return *place, visible(master.get("freshen"), master.get("color") == "gray")


def size_of(master: MasterEntry) -> list[float]:
    """Width and height in mm."""
    size = [round(side, 1) for side in master["crop_mm"][2:]]
    return size[::-1] if master.get("turn", 0) % 180 else size


class Drafts:
    def __init__(self) -> None:
        # What the masters show that are there, by the names of photos that were changed since
        self.shown: dict[str, tuple | None] = {}
        self.making = threading.Lock()  # one at a time, they would only slow each other down
        self._pictures: dict[str, Pictures] = Kept(KEPT, lambda one: sum(map(len, one.values())))
        # Small versions made from previews, by the keys that the real ones would have
        self.plains: dict[str, Plain] = Kept(PLAINS_KEPT, lambda one: one.samples.nbytes)
        self._awaited: dict[Path, set[str]] = {}

    def begin(self, name: str, shown: tuple | None, *, is_changed: bool) -> None:
        """A photo gets another look. ``shown`` is the one until now, which counts unless it
        ``is_changed`` already and the master does not show that yet."""
        if not is_changed or name not in self.shown:
            self.shown[name] = shown

    def get(self, key: str) -> Pictures | None:
        return self._pictures.get(key)

    def make(self, key: str, plain: Plain, look: Look | None) -> Pictures:
        large = plain.picture(plain.fitted(look) if look else _NONE)
        small = images.preview(images.from_jpeg(large), None, SMALL)
        self._pictures[key] = {SMALL: small, LARGE: large}
        return self._pictures[key]

    def wait_for(self, preview: Path, file: str) -> None:
        """The picture of a master needs a ``preview`` that has to be made first."""
        self._awaited.setdefault(preview, set()).add(file)

    def awaited(self, preview: Path) -> set[str]:
        """The masters whose pictures can be made now."""
        return self._awaited.pop(preview, set())
