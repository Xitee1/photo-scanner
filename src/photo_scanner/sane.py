"""Minimal ctypes binding for the parts of the SANE API that the scanner needs."""

import ctypes
import logging
import os
import re
import time
from collections.abc import Callable, Iterator
from ctypes import POINTER, Structure, byref, c_char_p, c_int, c_void_p
from dataclasses import dataclass
from functools import cache
from typing import BinaryIO

import numpy as np

log = logging.getLogger(__name__)

_GOOD, _BUSY, _INVALID, _EOF, _IO_ERROR = 0, 3, 4, 5, 9
_BOOL, _INT, _FIXED, _STRING = range(4)
_PIXEL = 1
_SOFT_SELECT, _SOFT_DETECT, _INACTIVE = 1, 4, 32
_RANGE, _WORD_LIST, _STRING_LIST = 1, 2, 3
_GET_VALUE, _SET_VALUE = 0, 1
GRAY, RGB, RED, GREEN, BLUE = range(5)  # formats of a frame

BUSY_SECONDS = 60  # how long the carriage may take to get back


class SaneError(RuntimeError):
    """A SANE call failed."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        # Epson's interpreter also reports "Invalid argument" after a USB timeout.
        self.may_be_timeout = status in (_INVALID, _IO_ERROR)


class Stopped(SaneError):
    """The scan was stopped on purpose."""


class _Descriptor(Structure):
    _fields_ = [
        ("name", c_char_p),
        ("title", c_char_p),
        ("desc", c_char_p),
        ("type", c_int),
        ("unit", c_int),
        ("size", c_int),
        ("cap", c_int),
        ("constraint_type", c_int),
        ("constraint", c_void_p),
    ]


class Parameters(Structure):
    _fields_ = [
        ("format", c_int),
        ("last_frame", c_int),
        ("bytes_per_line", c_int),
        ("pixels_per_line", c_int),
        ("lines", c_int),
        ("depth", c_int),
    ]


class _Device(Structure):
    _fields_ = [(name, c_char_p) for name in ("name", "vendor", "model", "type")]


@dataclass(frozen=True)
class Option:
    """An option that is active right now."""

    is_text: bool
    in_pixels: bool
    readable: bool
    settable: bool
    values: tuple[str | float, ...] = ()  # the only ones that are allowed
    range: tuple[float, float, float] | None = None  # minimum, maximum and step

    @property
    def maximum(self) -> float | None:
        return self.range[1] if self.range else max(self.values, default=None)


@cache
def _library() -> ctypes.CDLL:
    if os.environ.get("SCANNER_SKIP_USB"):
        # SANE opens devices even while listing them. Filter before any backend loads libusb.
        ctypes.CDLL("libscanner-usb.so", mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL("libsane.so.1")
    lib.sane_strstatus.restype = c_char_p
    lib.sane_get_devices.argtypes = [POINTER(POINTER(POINTER(_Device))), c_int]
    lib.sane_get_option_descriptor.restype = POINTER(_Descriptor)
    lib.sane_get_option_descriptor.argtypes = [c_void_p, c_int]
    lib.sane_control_option.argtypes = [c_void_p, c_int, c_int, c_void_p, c_void_p]
    lib.sane_read.argtypes = [c_void_p, c_void_p, c_int, POINTER(c_int)]
    lib.sane_get_parameters.argtypes = [c_void_p, POINTER(Parameters)]
    for call in ("sane_start", "sane_cancel", "sane_close"):
        getattr(lib, call).argtypes = [c_void_p]
    version = c_int()
    _check(lib, lib.sane_init(byref(version), None))
    return lib


def _check(lib: ctypes.CDLL, status: int, what: str = "") -> None:
    if status != _GOOD:
        raise SaneError(what + lib.sane_strstatus(status).decode(), status)


def find_devices() -> list[dict[str, str]]:
    """Name, vendor, model and type of all devices."""
    lib = _library()
    devices = POINTER(POINTER(_Device))()
    _check(lib, lib.sane_get_devices(byref(devices), 0))
    found = []
    while device := devices[len(found)]:
        fields = (name for name, _ in _Device._fields_)
        found.append(
            {
                name: (getattr(device.contents, name) or b"").decode(errors="replace")
                for name in fields
            }
        )
    return found


def backend_of(name: str) -> str:
    """The backend in the name of a device, also if another computer shares the device."""
    return re.match(r"(?:net:(?:\[.*?\]|[^:]*):)?([^:]*)", name)[1]


def write_all(file: BinaryIO, samples: np.ndarray) -> None:
    """A file without a buffer may take only a part, for example shortly before the disk is full."""
    rest = memoryview(samples).cast("B")
    while rest:
        rest = rest[file.write(rest) :]


class Device:
    """An open scanner. Use only one per process."""

    def __init__(self, name: str) -> None:
        self._lib = _library()
        self._handle = c_void_p()
        self._check(self._lib.sane_open(name.encode(), byref(self._handle)))
        self._index: dict[str, int] = {}
        index = 1
        while option := self._lib.sane_get_option_descriptor(self._handle, index):
            if option.contents.name:
                self._index[option.contents.name.decode()] = index
            index += 1

    @property
    def names(self) -> list[str]:
        return list(self._index)

    def _check(self, status: int, what: str = "") -> None:
        _check(self._lib, status, what)

    def _descriptor(self, name: str) -> _Descriptor:
        return self._lib.sane_get_option_descriptor(self._handle, self._index[name]).contents

    def option(self, name: str) -> Option | None:
        """What is known about an option, None if the scanner does not have it right now."""
        if name not in self._index:
            return None
        option = self._descriptor(name)
        if option.cap & _INACTIVE or option.type > _STRING:
            return None
        values, limits = (), None
        if option.constraint_type == _RANGE:
            words = ctypes.cast(option.constraint, POINTER(c_int))
            limits = tuple(self._number(option, word) for word in words[:3])
        elif option.constraint_type == _WORD_LIST:
            words = ctypes.cast(option.constraint, POINTER(c_int))
            values = tuple(self._number(option, word) for word in words[1 : words[0] + 1])
        elif option.constraint_type == _STRING_LIST:
            texts = ctypes.cast(option.constraint, POINTER(c_char_p))
            while text := texts[len(values)]:
                values += (text.decode(errors="replace"),)
        return Option(
            is_text=option.type == _STRING,
            in_pixels=option.unit == _PIXEL,
            readable=bool(option.cap & _SOFT_DETECT),
            settable=bool(option.cap & _SOFT_SELECT),
            values=values,
            range=limits,
        )

    @staticmethod
    def _number(option: _Descriptor, word: int) -> float:
        return word / 65536 if option.type == _FIXED else word

    def set(self, name: str, value: str | float) -> None:
        option = self._descriptor(name)
        if option.type == _STRING:
            data = ctypes.create_string_buffer(str(value).encode(), max(option.size, 1))
        else:
            data = c_int(round(value * 65536) if option.type == _FIXED else int(value))
        status = self._lib.sane_control_option(
            self._handle, self._index[name], _SET_VALUE, byref(data), None
        )
        self._check(status, f"{name}: ")

    def get(self, name: str) -> str | float:
        option = self._descriptor(name)
        text = option.type == _STRING
        data = ctypes.create_string_buffer(max(option.size, 1)) if text else c_int()
        status = self._lib.sane_control_option(
            self._handle, self._index[name], _GET_VALUE, byref(data), None
        )
        self._check(status, f"{name}: ")
        return data.value.decode(errors="replace") if text else self._number(option, data.value)

    def parameters(self) -> Parameters:
        info = Parameters()
        self._check(self._lib.sane_get_parameters(self._handle, byref(info)))
        return info

    def close(self) -> None:
        self._lib.sane_close(self._handle)

    def scan(
        self,
        path: str,
        on_start: Callable[[int, int | None, int, int], None],
        on_progress: Callable[[], None],
        should_stop: Callable[[], bool],
        columns: range | None = None,
    ) -> int:
        """Write the samples of one scan to ``path``, line after line without gaps.

        Returns the number of lines.

        ``on_start`` receives width, height, channels and depth as soon as they are known. The
        height is None if the scanner does not know it before the end.
        """
        passes: dict[int, np.ndarray] = {}  # colours that are read one after the other
        written = 0
        try:
            with open(path, "wb", buffering=0) as file:
                while True:
                    self._start(should_stop)
                    info = self.parameters()
                    if info.depth not in (8, 16):
                        raise SaneError(f"unsupported depth: {info.depth}")
                    if not passes:
                        height = info.lines if info.lines > 0 else None
                        channels = 1 if info.format == GRAY else 3
                        width = len(columns) if columns is not None else info.pixels_per_line
                        on_start(width, height, channels, info.depth)
                    if info.format in (GRAY, RGB):
                        for lines in self._read(info, should_stop, columns):
                            write_all(file, lines)
                            written += len(lines)
                            on_progress()
                        return written
                    passes[info.format] = np.concatenate(list(self._read(info, should_stop)))
                    if info.last_frame:
                        height = min(len(colour) for colour in passes.values())
                        colours = [passes[colour][:height] for colour in (RED, GREEN, BLUE)]
                        write_all(file, np.stack(colours, axis=2))
                        on_progress()
                        return height
        finally:
            self._lib.sane_cancel(self._handle)

    def _start(self, should_stop: Callable[[], bool]) -> None:
        """Start a frame. Some scanners are busy until the carriage is back."""
        begun = time.monotonic()
        end = begun + BUSY_SECONDS
        log.info("sane_start begins")
        while (status := self._lib.sane_start(self._handle)) == _BUSY:
            if should_stop():
                raise Stopped("stopped")
            if time.monotonic() > end:
                break
            time.sleep(0.5)
        log.info(
            "sane_start returned after %.1f s: %s",
            time.monotonic() - begun,
            self._lib.sane_strstatus(status).decode(),
        )
        self._check(status)

    def _read(
        self, info: Parameters, should_stop: Callable[[], bool], columns: range | None = None
    ) -> Iterator[np.ndarray]:
        """The lines of a frame as they arrive, without the padding at their ends."""
        kind = np.dtype(f"uint{info.depth}")
        pixel = (3 if info.format == RGB else 1) * kind.itemsize
        first, end = 0, info.pixels_per_line * pixel
        size = 1 << 20
        if columns is not None:
            first, end = columns.start * pixel, columns.stop * pixel
            # A slice of a single line is contiguous and needs no copy before writing.
            size = info.bytes_per_line
        buffer = ctypes.create_string_buffer(size)
        view = memoryview(buffer)
        length = c_int()
        rest = b""
        received = 0
        while True:
            if should_stop():
                raise Stopped("stopped")  # sane_cancel stops the carriage
            status = self._lib.sane_read(self._handle, buffer, len(buffer), byref(length))
            if status == _EOF:
                break
            self._check(status)
            data = rest + view[: length.value]
            count = len(data) // info.bytes_per_line
            rest = data[count * info.bytes_per_line :]
            if count:
                if not received:
                    log.info("the first line has arrived")
                lines = np.frombuffer(data, np.uint8, count * info.bytes_per_line)
                lines = lines.reshape(count, info.bytes_per_line)[:, first:end]
                yield np.ascontiguousarray(lines).view(kind)
                received += count
        # Some backends know the number of lines only roughly.
        if not received or received < 0.98 * info.lines:
            raise SaneError(f"incomplete scan: {received} of {info.lines} lines")
