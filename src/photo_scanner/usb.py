"""The devices on the USB ports."""

import re
from pathlib import Path

DEVICES = Path("/sys/bus/usb/devices")


def devices() -> dict[str, str]:
    """USB ids like "04b8:0142" of all devices by their address like "001:007"."""
    found = {}
    for folder in DEVICES.glob("*"):
        try:
            bus, number, vendor, product = (
                (folder / name).read_text().strip()
                for name in ("busnum", "devnum", "idVendor", "idProduct")
            )
        except OSError:  # not a device, or just unplugged
            continue
        found[f"{int(bus):03}:{int(number):03}"] = f"{vendor}:{product}"
    return found


def address(name: str) -> str | None:
    """The USB address in the SANE name of a scanner, None if the name does not tell."""
    match = re.search(r":(\d{3}:\d{3})$", name)
    return match[1] if match and not name.startswith("net:") else None
