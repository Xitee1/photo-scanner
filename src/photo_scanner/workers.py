"""Threads for the work in the background, with less priority than scans and the browser."""

import contextlib
import ctypes
import logging
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

log = logging.getLogger(__name__)

QUICK, SLOW = 5, 10  # the higher the number, the later a job gets the processor
# All jobs of ``Heavy`` together, so that the whole app stays below 3 GB in most cases.
MOST = 2_500_000_000
_MMAP_THRESHOLD, _ARENA_MAX = -3, -8  # see malloc.h
_CGROUP = Path("/sys/fs/cgroup")


def _step_back(nice: int) -> None:
    """On Linux every thread has a priority of its own, also those that it starts."""
    os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), nice)


def be_modest() -> None:
    """For the whole app: neither take all processors nor keep memory that is not used."""
    # OpenCV would use all of them for every picture, but several are worked on at a time.
    cv2.setNumThreads(max(1, (os.cpu_count() or 1) // 3))
    # Large blocks go back to the system at once, they are most of the memory here.
    with contextlib.suppress(OSError, AttributeError):  # only the C library of GNU
        library = ctypes.CDLL(None)
        library.mallopt(_MMAP_THRESHOLD, 1 << 20)
        library.mallopt(_ARENA_MAX, 2)


def queue(name: str) -> ThreadPoolExecutor:
    """Runs one job after the other."""
    return ThreadPoolExecutor(1, thread_name_prefix=name, initializer=_step_back, initargs=(QUICK,))


def free_memory() -> int:
    """Bytes that can be used, also with a limit for the container."""
    lines = Path("/proc/meminfo").read_text().splitlines()
    free = next(int(line.split()[1]) * 1024 for line in lines if line.startswith("MemAvailable"))
    try:
        limit = (_CGROUP / "memory.max").read_text().strip()
        if limit != "max":
            used = int((_CGROUP / "memory.current").read_text())
            details = (_CGROUP / "memory.stat").read_text().splitlines()
            files = next(int(line.split()[1]) for line in details if "inactive_file" in line)
            free = min(free, int(limit) - used + files)
    except (OSError, ValueError, StopIteration):
        pass  # no limit that is known
    return free


class Heavy:
    """Runs jobs that need much memory, two at the same time if there is clearly enough.

    A job waits as long as there is not enough for it.
    """

    def __init__(self, run: Callable[[str], None], on_short: Callable[[], None]) -> None:
        self._run = run  # gets the name of the job
        self._on_short = on_short  # called once if nothing can be done for lack of memory
        self._is_short = False
        self._queued: dict[str, int] = {}  # bytes that the jobs need
        self._running: dict[str, int] = {}
        self._changed = threading.Condition()
        self._is_closed = False

    def start(self) -> None:
        for _ in range(2):
            threading.Thread(target=self._work, daemon=True, name="master").start()

    def add(self, name: str, need: int) -> None:
        with self._changed:
            self._queued[name] = need
            self._changed.notify_all()

    def close(self) -> None:
        """Begin nothing any more."""
        with self._changed:
            self._is_closed = True
            self._changed.notify_all()

    def _next(self) -> str | None:
        name = next((name for name in self._queued if name not in self._running), None)
        if not name:
            return None
        # The one that is running may not have taken all of its memory yet.
        need = sum(self._running.values()) + self._queued[name]
        if need < free_memory() and (not self._running or need < MOST):
            self._is_short = False
            return name
        if not self._running and not self._is_short:
            self._is_short = True
            self._on_short()
        return None

    def _work(self) -> None:
        _step_back(SLOW)
        while True:
            with self._changed:
                while self._is_closed or not (name := self._next()):
                    if self._is_closed:
                        return
                    # Memory gets free without a message.
                    self._changed.wait(1 if self._queued else None)
                self._running[name] = self._queued.pop(name)
            try:
                self._run(name)
            except Exception:
                log.exception("the job for %s failed", name)
            finally:
                with self._changed:
                    del self._running[name]
                    self._changed.notify_all()
