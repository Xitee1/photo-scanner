"""What a scanner can do."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Capabilities:
    width: float  # of the glass in mm
    height: float
    dpi_x: list[int]  # across the glass, in the direction of the sensor
    dpi_y: list[int]  # along the glass, empty if it is always the same as across
    preview_dpi: int  # to look for photos
    colors: list[str]  # "color" and "gray"
    depths: list[int]  # 8 and 16
    buttons: list[str]
    linear: bool  # the samples have no tone curve
    # From the colours of the sensor to sRGB, three rows for linear values, None if not known
    matrix: list[float] | None = None


def closest(wanted: float, values: Sequence[int]) -> int:
    return min(values, key=lambda value: abs(value - wanted))
