"""How long a scanner takes. The app learns it from the scans."""

from pathlib import Path

import yaml

from photo_scanner.images import MM_PER_INCH
from photo_scanner.settings import make_folder, write_text

# A scanner may be slower than usual, for example while its lamp gets warm.
SPARE_SECONDS = 30


class Times:
    """Seconds before the first line and per line, for every resolution."""

    def __init__(self, path: Path, start: dict[int, tuple[float, float]]) -> None:
        self._path = path
        self._start = start  # by the resolution across the glass, until there is a scan
        self._known: dict[str, list[float]] = {}
        if path.exists():
            self._known = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def _get(self, dpi: tuple[int, int]) -> tuple[float, float] | None:
        known = self._known.get("{}x{}".format(*dpi))
        return tuple(known) if known else self._start.get(dpi[0])

    def scan(self, dpi: tuple[int, int], height: float) -> float | None:
        """Seconds for a whole scan of ``height`` mm, None if not known."""
        times = self._get(dpi)
        return times and times[0] + times[1] * height * dpi[1] / MM_PER_INCH

    def silence(self, dpi: tuple[int, int], share: float) -> float | None:
        """Seconds without a new line after which something is wrong, None if not known.

        Some scanners send nothing before the end. The time until then grows with the ``share`` of
        the glass that is scanned, and the learned one may be that of a small photo.
        """
        times = self._get(dpi)
        return times and SPARE_SECONDS + times[0] * (1 + 4 * share)

    def learn(self, dpi: tuple[int, int], marks: list[tuple[float, int]]) -> None:
        """Use a finished scan: seconds since the start and the number of lines until then."""
        (first, early), (last, lines) = marks[0], marks[-1]
        per_line = (last - first) / (lines - early) if lines > early else 0.0
        measured = max(0.0, last - per_line * lines), per_line
        before = self._get(dpi) or measured
        self._known["{}x{}".format(*dpi)] = [
            round((old + new) / 2, 6) for old, new in zip(before, measured, strict=True)
        ]
        make_folder(self._path.parent)
        write_text(self._path, yaml.safe_dump(self._known))
