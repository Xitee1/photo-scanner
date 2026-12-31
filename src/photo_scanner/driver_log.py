"""The last commands of one Epson scan. Driver output never goes straight to the app log."""

import logging
import os
import re
import threading
import time
from collections import deque
from datetime import datetime

log = logging.getLogger(__name__)

# In a pipe with the output, so that even a reader that is behind changes at the right line.
_BEGIN = b"\0begin\n"
_IMAGE = b"\0image\n"
_END = b"\0end\n"
_MESSAGE = re.compile(rb"[\w./-]+\.c:\d+: \[epkowa\]")
_TABLE = re.compile(rb"V330 table: \d+ bytes, (?:reply received|no reply|not observed)\n")
_RECOVERY = re.compile(rb"V330 recovery: (?:reply received|no reply) after \d+ zero bytes\n")
_SIZE = re.compile(
    rb"\[sanei_usb\] sanei_usb_(?:read|write)_bulk: "
    rb"(?:trying to (?:read|write) \d+ bytes|wanted \d+ bytes, (?:got|wrote) \d+ bytes)\n"
)


class DriverLog:
    """One reader per scanner process. Keep the start even after thousands of image blocks."""

    def __init__(self) -> None:
        self._start = deque(maxlen=1024)
        self._image = deque(maxlen=128)
        self._done = threading.Event()
        self._table_timeout = False
        read, write = os.pipe()
        threading.Thread(target=self._read, args=(read,), daemon=True).start()
        os.dup2(write, 2)
        os.dup2(write, 1)
        os.close(write)

    def begin(self) -> None:
        os.set_blocking(2, True)
        os.write(2, b"\n" + _BEGIN)

    def image(self) -> None:
        os.write(2, b"\n" + _IMAGE)
        # If the reader falls behind, drop transfer diagnostics rather than stall USB.
        os.set_blocking(2, False)

    def failed(self) -> bool:
        """Flush this scan's messages and tell whether the V330 tried to finish a table."""
        self._done.clear()
        os.set_blocking(2, True)
        os.write(2, b"\n" + _END)
        if not self._done.wait(1):
            return False
        lines = []
        for when, line in (*self._start, *self._image):
            stamp = datetime.fromtimestamp(when).isoformat(" ", "milliseconds")
            lines.append(f"{stamp} {line.decode(errors='replace').rstrip()}")
        if lines:
            log.warning("scanner driver before the failure:\n%s", "\n".join(lines))
        return self._table_timeout

    def _read(self, read: int) -> None:
        active = image = sending = False
        with os.fdopen(read, "rb") as stream:
            while line := stream.readline(512):
                if line == _BEGIN:
                    self._start.clear()
                    self._image.clear()
                    self._table_timeout = False
                    active, image, sending = True, False, False
                elif line == _END:
                    active = False
                    self._done.set()
                elif not active:
                    continue
                elif _TABLE.fullmatch(line):
                    log.info("%s", line.decode().rstrip())
                elif _RECOVERY.fullmatch(line):
                    self._table_timeout = True
                    log.warning("%s", line.decode().rstrip())
                elif image:
                    if _SIZE.fullmatch(line):
                        self._image.append((time.time(), line))
                elif line == _IMAGE or b"fetch_image_data" in line:
                    # The backend may buffer a whole image inside sane_start.
                    image = True
                elif line.startswith(b"[epkowa](x)"):
                    # HEX also shows short replies. Only keep bytes sent to the scanner.
                    if sending:
                        self._start.append((time.time(), line))
                elif _MESSAGE.match(line) or line.startswith(b"[sanei_usb] sanei_usb_"):
                    sending = b"channel_send (" in line
                    self._start.append((time.time(), line))
