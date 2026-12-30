"""What is special about single SANE backends. All others work without an entry."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from photo_scanner import epson
from photo_scanner.sane import backend_of


@dataclass(frozen=True)
class Backend:
    # Options that are set before every scan
    options: dict[str, str | float] = field(default_factory=dict)
    linear: bool = False  # with these options the samples have no tone curve
    resolutions: tuple[int, ...] = ()  # to choose from, everything the scanner has if empty
    # One option that holds the pressed button, and the names of the buttons for its values
    button_option: str | None = None
    buttons: dict[str | float, str] = field(default_factory=dict)
    # Seconds before the first line and per line, for the resolution across the glass
    times: dict[int, tuple[float, float]] = field(default_factory=dict)
    silent_model: str | None = None  # listed as this as long as the scanner does not answer
    return_seconds: float = 0  # of the carriage, the driver does not listen before
    # Files that the driver needs for some scanners, given by their USB ids
    usb_ids: tuple[str, ...] = ()
    install: Callable[[], None] = lambda: None


BACKENDS = {
    "epkowa": Backend(
        options={
            "gamma-correction": "User defined (Gamma=1.0)",
            # No colour matrix, keep the values of the sensor
            **{f"cct-{index + 1}": int(index in (0, 4, 8)) for index in range(9)},
        },
        linear=True,
        # Without 600 dpi: a scan of 600 x 300 dpi has failed with "Invalid argument" and the
        # scanner hung until it was switched off. The reason is not known yet.
        resolutions=(300, 1200, 2400, 4800),
        button_option="monitor-button",
        buttons={2: "1", 3: "2", 4: "3"},  # 1 is the power button
        # Measured with a Perfection V330. From 300 dpi on, the time before the first line
        # includes the way back after the preview.
        times={
            100: (4, 1 / 234),
            300: (13, 1 / 304),
            1200: (17, 1 / 121),
            2400: (26, 1 / 92),
            4800: (30, 1 / 28),
        },
        silent_model="(unknown model)",
        return_seconds=10,
        usb_ids=("04b8:0142",),
        install=epson.install,
    ),
    "hp5590": Backend(
        button_option="button-pressed",
        buttons={name: name for name in ("scan", "collect", "file", "email", "copy")},
    ),
}


def special(device: str) -> Backend:
    """The entry for a device, given by its SANE name."""
    return BACKENDS.get(backend_of(device), Backend())


def install_drivers(usb_ids: Iterable[str]) -> None:
    """Get what the connected scanners need. Raises OSError if that fails."""
    connected = set(usb_ids)
    for backend in BACKENDS.values():
        if connected.intersection(backend.usb_ids):
            backend.install()
