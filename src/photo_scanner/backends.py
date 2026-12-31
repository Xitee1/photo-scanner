"""What is special about single SANE backends. All others work without an entry."""

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace

from photo_scanner import epson, usb
from photo_scanner.sane import backend_of

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Backend:
    # Options that are set before every scan
    options: dict[str, str | float] = field(default_factory=dict)
    linear: bool = False  # with these options the samples have no tone curve
    # Options with the colour matrix of the scanner, row by row: how much red, green and blue of
    # the sensor make up red, then green, then blue. The driver gets a neutral one, so that the
    # scans hold the values of the sensor. The app applies the matrix after its own corrections.
    matrix: tuple[str, ...] = ()
    resolutions: tuple[int, ...] = ()  # to choose from, everything the scanner has if empty
    # One option that holds the pressed button, and the names of the buttons for its values
    button_option: str | None = None
    buttons: dict[str | float, str] = field(default_factory=dict)
    # Seconds before the first line and per line, for the resolution across the glass
    times: dict[int, tuple[float, float]] = field(default_factory=dict)
    silent_model: str | None = None  # listed as this as long as the scanner does not answer
    return_seconds: float = 0  # of the carriage, the driver does not listen before
    usb_ids: tuple[str, ...] = ()  # of the scanners that need one of the following
    install: Callable[[], None] = lambda: None  # gets files that the driver needs
    # Bulk endpoint to read from when a scanner is stuck. If a query was cut off, for example
    # because its process was killed, the scanner may not answer any more until this is done.
    drain_endpoint: int | None = None
    full_width_max_dpi: int = 0  # up to this horizontal resolution, crop full lines on read


BACKENDS = {
    "epkowa": Backend(
        options={"gamma-correction": "User defined (Gamma=1.0)"},
        linear=True,
        matrix=tuple(f"cct-{number}" for number in range(1, 10)),
        # The scanner has hung in scans with 600 x 300 and with 2400 x 1200 dpi: no line came, the
        # scan failed with "Invalid argument" and it had to be switched off. The reason is not
        # known. 600 dpi is left out until it is tested again.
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
        drain_endpoint=0x81,
    ),
    "hp5590": Backend(
        button_option="button-pressed",
        buttons={name: name for name in ("scan", "collect", "file", "email", "copy")},
    ),
}


def special(device: str) -> Backend:
    """The entry for a device, given by its SANE name."""
    backend = BACKENDS.get(backend_of(device), Backend())
    # The V330 plugin can hang before the first line of a wide scan with a left offset.
    # At 4800 dpi a full line may exceed the scanner's width limit.
    if device.startswith("epkowa:interpreter:"):
        return replace(backend, full_width_max_dpi=2400)
    return backend


def may_hang(usb_ids: Iterable[str]) -> bool:
    """Whether a scanner is connected that is known to hang sometimes."""
    connected = set(usb_ids)
    return any(connected.intersection(backend.usb_ids) for backend in BACKENDS.values())


def install_drivers(usb_ids: Iterable[str]) -> None:
    """Get what the connected scanners need. Raises OSError if that fails."""
    connected = set(usb_ids)
    for backend in BACKENDS.values():
        if connected.intersection(backend.usb_ids):
            backend.install()


def free_stuck_scanners(devices: dict[str, str]) -> bool:
    """Try to get scanners back that do not answer. False if there is nothing to try.

    ``devices`` holds the USB ids by their addresses.
    """
    tried = False
    for backend in BACKENDS.values():
        if backend.drain_endpoint is None:
            continue
        for address in [
            address for address, usb_id in devices.items() if usb_id in backend.usb_ids
        ]:
            tried = True
            try:
                received = usb.drain(address, backend.drain_endpoint)
            except OSError as error:
                log.warning("cannot free the stuck scanner at %s: %s", address, error)
            else:
                log.warning("freed the stuck scanner at %s, %d bytes were left", address, received)
    return tried
