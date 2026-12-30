"""The devices on the USB ports."""

import ctypes
import os
import re
from fcntl import ioctl
from pathlib import Path

DEVICES = Path("/sys/bus/usb/devices")
PORTS = Path("/dev/bus/usb")
_READS = 200  # at most, more than a scanner can still have to say


class _Bulk(ctypes.Structure):
    _fields_ = [
        ("endpoint", ctypes.c_uint),
        ("length", ctypes.c_uint),
        ("timeout", ctypes.c_uint),  # in ms
        ("data", ctypes.c_void_p),
    ]


def _request(direction: int, number: int, size: int) -> int:
    """The number of a request to usbfs, see linux/usbdevice_fs.h."""
    return direction << 30 | size << 16 | ord("U") << 8 | number


_CLAIM = _request(2, 15, ctypes.sizeof(ctypes.c_uint))
_RELEASE = _request(2, 16, ctypes.sizeof(ctypes.c_uint))
_BULK = _request(3, 2, ctypes.sizeof(_Bulk))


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


def drain(address: str, endpoint: int) -> int:
    """Read what a device still wants to say, until it is silent. Returns the number of bytes.

    Raises OSError if the device is gone or in use.
    """
    interface = ctypes.c_uint(0)
    buffer = ctypes.create_string_buffer(16384)
    received = 0
    port = os.open(PORTS / address.replace(":", "/"), os.O_RDWR)
    try:
        ioctl(port, _CLAIM, interface)
        try:
            for _ in range(_READS):
                read = _Bulk(endpoint, len(buffer), 400, ctypes.addressof(buffer))
                received += ioctl(port, _BULK, read)
        except OSError:  # nothing more has come in time
            pass
        finally:
            ioctl(port, _RELEASE, interface)
    finally:
        os.close(port)
    return received
