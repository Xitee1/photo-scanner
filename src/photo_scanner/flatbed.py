"""An open flatbed scanner: what it can do, how to set it and which buttons are pressed.

Backends name their options and values differently, so they are found by the names that SANE
recommends and by what the scanner says about its samples.
"""

import logging
import re

from photo_scanner.backends import special
from photo_scanner.capabilities import Capabilities, closest
from photo_scanner.images import MM_PER_INCH
from photo_scanner.sane import GRAY, Device, Option, Parameters, SaneError

log = logging.getLogger(__name__)

PREVIEW_DPI = 100
# Offered if a scanner takes any value
RESOLUTIONS = (75, 100, 150, 200, 300, 400, 600, 800, 1200, 1600, 2400, 3200, 4800, 6400, 9600)

_FLATBED = re.compile(r"flat|platen", re.I)
_OTHER_SOURCE = re.compile(r"adf|feeder|plex|transp|tma|film|slide|negative|positive|auto", re.I)
_COLOR = re.compile(r"colou?r|rgb", re.I)
_GRAY = re.compile(r"gr[ae]y", re.I)
_OTHER_MODE = re.compile(
    r"line ?art|halftone|binary|black|bicolor|dither|diffusion|text|infrared|rgbi", re.I
)
_BUTTON = re.compile(
    r"button[ -]?(?!controlled|pressed|state|update|wait)\w+"
    r"|scan|file|email|copy|fax|ocr|pdf\d?|web|reprint|extra|transparency"
)


class Flatbed:
    def __init__(self, name: str) -> None:
        self.device = Device(name)
        self._special = special(name)
        self._choose_source()
        self._formats = self._read_formats()
        if self._option("resolution-bind"):
            self.device.set("resolution-bind", False)
        self.capabilities = self._read_capabilities()

    def _option(self, name: str) -> Option | None:
        option = self.device.option(name)
        return option if option and option.settable else None

    # --- What the scanner can do -------------------------------------------------------

    def _choose_source(self) -> None:
        option = self._option("source")
        if not option or not option.values:
            return
        usable = [value for value in option.values if not _OTHER_SOURCE.search(value)]
        if not usable:
            raise SaneError("the scanner has no flatbed")
        source = next((value for value in usable if _FLATBED.search(value)), usable[0])
        if self.device.get("source") != source:
            self.device.set("source", source)

    def _read_formats(self) -> dict[tuple[str, int], dict[str, str | float]]:
        """The options for every combination of colour and bit depth.

        Some backends have an option for the bit depth, some have a mode for each, and some
        do not let you choose. So every combination is set to see what comes out of it.
        """
        formats: dict[tuple[str, int], dict[str, str | float]] = {}
        option = self._option("mode")
        for mode in (option.values if option else ()) or (None,):
            if mode and _OTHER_MODE.search(mode):
                continue
            try:
                if mode:
                    self.device.set("mode", mode)
                for depth in self._depths():
                    if depth:
                        self.device.set("depth", depth)
                    info = self.device.parameters()
                    if info.depth not in (8, 16):
                        continue
                    settings = {"mode": mode, "depth": depth}
                    formats.setdefault(
                        (self._color(mode, info.format), info.depth),
                        {name: value for name, value in settings.items() if value},
                    )
            except SaneError:  # listed, but not possible
                continue
        if not formats:
            raise SaneError("the scanner has neither a colour nor a grey mode")
        return formats

    def _depths(self) -> list[str | float | None]:
        """Values of the option for the bit depth, the highest first."""
        option = self._option("depth")
        if not option:
            return [None]
        values = option.values
        if option.range:
            values = [depth for depth in (8, 16) if option.range[0] <= depth <= option.range[1]]
        return sorted(values, key=float, reverse=True) or [None]

    @staticmethod
    def _color(mode: str | None, sample_format: int) -> str:
        if mode and _GRAY.search(mode):
            return "gray"
        if mode and _COLOR.search(mode):
            return "color"
        return "gray" if sample_format == GRAY else "color"

    def _read_capabilities(self) -> Capabilities:
        colors = [color for color in ("color", "gray") if any(c == color for c, _ in self._formats)]
        self._set_format(colors[0], 16)
        across, along = self._axes()
        dpi_x = self._resolutions(across)
        dpi_y = self._resolutions(along) if along else []
        everywhere = [dpi for dpi in dpi_x if not along or dpi in dpi_y] or dpi_x
        preview_dpi = closest(PREVIEW_DPI, everywhere)
        self._set_resolution(preview_dpi, preview_dpi)
        width, height = self._glass(preview_dpi)
        offered = self._special.resolutions
        return Capabilities(
            width=width,
            height=height,
            dpi_x=[dpi for dpi in dpi_x if dpi in offered or not offered],
            dpi_y=[dpi for dpi in dpi_y if dpi in offered or not offered],
            preview_dpi=preview_dpi,
            colors=colors,
            depths=sorted(depth for color, depth in self._formats if color == colors[0]),
            buttons=self._buttons(),
            linear=self._special.linear,
            matrix=self._read_matrix(),
        )

    def _read_matrix(self) -> list[float] | None:
        """The matrix that the driver offers, before the first scan sets it to neutral."""
        names = self._special.matrix
        if not names or not all(self._option(name) for name in names):
            return None
        return [round(self.device.get(name), 4) for name in names]

    def _axes(self) -> tuple[str, str | None]:
        """The options for the resolution across the glass and, if there is one, along it."""
        across = next((n for n in ("x-resolution", "resolution") if self._option(n)), None)
        if not across:
            raise SaneError("the scanner has no resolution to choose")
        return across, "y-resolution" if self._option("y-resolution") else None

    def _resolutions(self, name: str) -> list[int]:
        option = self._option(name)
        values = option.values
        if option.range:
            low, high, step = option.range
            values = [
                dpi
                for dpi in RESOLUTIONS
                if low <= dpi <= high and (not step or (dpi - low) % step == 0)
            ] or [high]
        return sorted({round(float(value)) for value in values}) or [round(self.device.get(name))]

    def _glass(self, dpi: int) -> tuple[float, float]:
        """Width and height in mm."""
        right, bottom = self._option("br-x"), self._option("br-y")
        if not right or not bottom or not right.maximum or not bottom.maximum:
            raise SaneError("the size of the glass is unknown")
        if not right.in_pixels:
            return right.maximum, bottom.maximum
        self._set_corners(0, 0, right.maximum, bottom.maximum)
        info = self.device.parameters()
        return info.pixels_per_line / dpi * MM_PER_INCH, info.lines / dpi * MM_PER_INCH

    # --- Settings for a scan -----------------------------------------------------------

    def prepare(
        self, area: tuple[float, float, float, float], dpi: tuple[int, int], color: str, depth: int
    ) -> tuple[Parameters, range | None]:
        """Set the area in mm. Return its parameters and the columns to keep for a wider scan."""
        self._set_format(color, depth)
        for name, value in self._special.options.items():
            if self._option(name):
                self.device.set(name, value)
        for index, name in enumerate(self._special.matrix):
            if self._option(name):
                self.device.set(name, int(index % 4 == 0))
        self._set_resolution(*dpi)
        left, top, width, height = area
        x, y = 1.0, 1.0
        if (right := self._option("br-x")).in_pixels:
            x = right.maximum / self.capabilities.width
            y = self._option("br-y").maximum / self.capabilities.height
        self._set_corners(left * x, top * y, (left + width) * x, (top + height) * y)
        info = self.device.parameters()
        if dpi[0] > self._special.full_width_max_dpi or (left == 0 and width >= right.maximum):
            return info, None

        # Use epkowa's own width and round the left edge like calculate_scan_area_offset.
        pixels = info.pixels_per_line
        first = int(self.device.get("tl-x") / MM_PER_INCH * dpi[0] + 0.5)
        self.device.set("tl-x", 0)
        self.device.set("br-x", right.maximum)
        full = self.device.parameters().pixels_per_line
        # Epkowa rounds widths down to multiples of eight, even for the full glass.
        if pixels > full or first + pixels > full + 8:
            raise SaneError("the requested columns do not fit on the glass")
        first = min(first, full - pixels)
        log.info(
            "scanning %.1f x %.1f mm at 0.0, %.1f mm, requested %.1f x %.1f mm at %.1f, %.1f mm, "
            "keeping %d of %d pixels per line from offset %d",
            right.maximum,
            height,
            top,
            width,
            height,
            left,
            top,
            pixels,
            full,
            first,
        )
        return info, range(first, first + pixels)

    def _set_format(self, color: str, depth: int) -> None:
        depth = closest(depth, [known for c, known in self._formats if c == color])
        for name, value in self._formats[color, depth].items():
            self.device.set(name, value)

    def _set_resolution(self, dpi_x: int, dpi_y: int) -> None:
        for name, dpi in (("resolution", dpi_x), ("x-resolution", dpi_x), ("y-resolution", dpi_y)):
            if self._option(name):
                self.device.set(name, dpi)

    def _set_corners(self, left: float, top: float, right: float, bottom: float) -> None:
        # The first corner goes home before, so that it never lies beyond the second one.
        for name, value in (
            ("tl-x", 0),
            ("tl-y", 0),
            ("br-x", right),
            ("br-y", bottom),
            ("tl-x", left),
            ("tl-y", top),
        ):
            self.device.set(name, min(value, self._option(name).maximum))

    # --- Buttons -----------------------------------------------------------------------

    def _buttons(self) -> list[str]:
        if self._special.button_option:
            return list(self._special.buttons.values())
        options = {name: self.device.option(name) for name in self.device.names}
        return [
            name
            for name, option in options.items()
            if _BUTTON.fullmatch(name)
            and option
            and option.readable
            and not option.settable
            and not option.is_text
        ]

    def pressed(self) -> set[str]:
        """The buttons that are held down right now."""
        if option := self._special.button_option:
            button = self._special.buttons.get(self.device.get(option))
            return {button} if button else set()
        return {name for name in self.capabilities.buttons if self.device.get(name)}
