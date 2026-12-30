"""Minimal ctypes binding for the parts of the SANE API that the scanner needs."""

import ctypes
from collections.abc import Callable
from ctypes import POINTER, Structure, byref, c_char_p, c_int, c_void_p

GOOD = 0
EOF = 5

_TYPE_FIXED = 2
_TYPE_STRING = 3
_GET_VALUE = 0
_SET_VALUE = 1
_FRAME_GRAY = 0
_CAP_INACTIVE = 32


class SaneError(RuntimeError):
    """A SANE call failed."""


class Stopped(SaneError):
    """The scan was stopped on purpose."""


class _Option(Structure):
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


class _Parameters(Structure):
    _fields_ = [
        ("format", c_int),
        ("last_frame", c_int),
        ("bytes_per_line", c_int),
        ("pixels_per_line", c_int),
        ("lines", c_int),
        ("depth", c_int),
    ]


class Device:
    """An open scanner. Use only one per process."""

    def __init__(self, name: str) -> None:
        self._lib = ctypes.CDLL("libsane.so.1")
        self._lib.sane_strstatus.restype = c_char_p
        self._lib.sane_get_option_descriptor.restype = POINTER(_Option)
        self._lib.sane_get_option_descriptor.argtypes = [c_void_p, c_int]
        self._lib.sane_control_option.argtypes = [c_void_p, c_int, c_int, c_void_p, c_void_p]
        self._lib.sane_read.argtypes = [c_void_p, c_void_p, c_int, POINTER(c_int)]
        for call in ("sane_start", "sane_cancel", "sane_close"):
            getattr(self._lib, call).argtypes = [c_void_p]
        self._lib.sane_get_parameters.argtypes = [c_void_p, POINTER(_Parameters)]

        version = c_int()
        self._check(self._lib.sane_init(byref(version), None))
        self._handle = c_void_p()
        self._check(self._lib.sane_open(name.encode(), byref(self._handle)))
        self._options: dict[str, int] = {}
        index = 1
        while option := self._lib.sane_get_option_descriptor(self._handle, index):
            if option.contents.name:
                self._options[option.contents.name.decode()] = index
            index += 1

    def _check(self, status: int) -> None:
        if status != GOOD:
            raise SaneError(self._lib.sane_strstatus(status).decode())

    def _descriptor(self, name: str) -> _Option:
        return self._lib.sane_get_option_descriptor(self._handle, self._options[name]).contents

    def is_active(self, name: str) -> bool:
        return name in self._options and not self._descriptor(name).cap & _CAP_INACTIVE

    def set(self, name: str, value: str | float) -> None:
        option = self._descriptor(name)
        if option.type == _TYPE_STRING:
            data = ctypes.create_string_buffer(str(value).encode(), max(option.size, 1))
        else:
            data = c_int(round(value * 65536) if option.type == _TYPE_FIXED else int(value))
        status = self._lib.sane_control_option(
            self._handle, self._options[name], _SET_VALUE, byref(data), None
        )
        if status != GOOD:
            raise SaneError(f"{name}: {self._lib.sane_strstatus(status).decode()}")

    def get_int(self, name: str) -> int:
        value = c_int()
        self._check(
            self._lib.sane_control_option(
                self._handle, self._options[name], _GET_VALUE, byref(value), None
            )
        )
        return value.value

    def scan(
        self,
        path: str,
        on_start: Callable[[int, int, int], None],
        on_progress: Callable[[], None],
        should_stop: Callable[[], bool],
    ) -> None:
        """Write the raw samples of one scan to ``path``.

        ``on_start`` receives width, height and channels as soon as they are known.
        """
        self._check(self._lib.sane_start(self._handle))
        try:
            info = _Parameters()
            self._check(self._lib.sane_get_parameters(self._handle, byref(info)))
            on_start(info.pixels_per_line, info.lines, 1 if info.format == _FRAME_GRAY else 3)
            expected = info.bytes_per_line * info.lines
            buffer = ctypes.create_string_buffer(1 << 20)
            view = memoryview(buffer)
            length = c_int()
            received = 0
            with open(path, "wb", buffering=0) as file:
                while True:
                    if should_stop():
                        raise Stopped("stopped")  # sane_cancel stops the carriage
                    status = self._lib.sane_read(self._handle, buffer, len(buffer), byref(length))
                    if status == EOF:
                        break
                    self._check(status)
                    file.write(view[: length.value])
                    received += length.value
                    on_progress()
            if received != expected:
                raise SaneError(f"incomplete scan: {received} of {expected} bytes")
        finally:
            self._lib.sane_cancel(self._handle)
