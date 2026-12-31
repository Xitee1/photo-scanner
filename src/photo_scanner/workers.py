"""Threads for the work in the background, with less priority than scans and the browser."""

import contextlib
import ctypes
import logging
import os
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

log = logging.getLogger(__name__)

QUICK, SLOW = 5, 10  # the higher the number, the later a job gets the processor
# All jobs of ``Heavy`` together. With what is kept, the whole app stays below 3 GB, unless a single
# photo needs more.
MOST = 2_200_000_000
OWN = 300_000_000  # what the app needs without any job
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


class Kept(dict):
    """What would take time to make again, up to a number of bytes. The oldest go first."""

    def __init__(self, limit: int, size: Callable[[object], int]) -> None:
        super().__init__()
        self._limit, self._size = limit, size

    def __setitem__(self, key: object, value: object) -> None:
        self.pop(key, None)
        super().__setitem__(key, value)
        while len(self) > 1 and sum(map(self._size, list(self.values()))) > self._limit:
            self.pop(next(iter(self)), None)


def _system_memory(name: str) -> int:
    lines = Path("/proc/meminfo").read_text().splitlines()
    return next(int(line.split()[1]) * 1024 for line in lines if line.startswith(name))


def all_memory() -> int:
    """Bytes that a single job can get at most."""
    everything = _system_memory("MemTotal")
    with contextlib.suppress(OSError, ValueError):  # no limit that is known
        everything = min(everything, int((_CGROUP / "memory.max").read_text()))
    return everything - OWN


def free_memory() -> int:
    """Bytes that can be used, also with a limit for the container."""
    free = _system_memory("MemAvailable")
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

    A job waits as long as there is not enough for it, and smaller ones go first then.
    """

    def __init__(
        self,
        run: Callable[[str], None],
        on_short: Callable[[], None],
        make_room: Callable[[], None] = lambda: None,
    ) -> None:
        self._run = run  # gets the name of the job
        self._on_short = on_short  # called once if nothing can be done for lack of memory
        self._make_room = make_room  # forgets what is only kept to save time
        self._is_short = False
        self._queued: dict[str, int] = {}  # bytes that the jobs need
        self._running: dict[object, int] = {}
        self._asked: dict[object, int] = {}  # by others, see ``room``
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

    @contextlib.contextmanager
    def room(self, need: int) -> Iterator[None]:
        """Wait until there is enough memory for something else, and count it until it is done."""
        mark = object()
        with self._changed:
            self._asked[mark] = need
            while not self._is_closed and not self._fits(need, self._free(need)):
                self._changed.wait(1)
            self._running[mark] = self._asked.pop(mark)
        try:
            yield
        finally:
            with self._changed:
                del self._running[mark]
                self._changed.notify_all()

    def _free(self, need: int) -> int:
        free = free_memory()
        if need >= free and not self._running:
            self._make_room()
            free = free_memory()
        return free

    def _fits(self, need: int, free: int) -> bool | None:
        """None if there is not enough, False if it has to wait for what is running."""
        if need >= free:
            return None
        # The ones that are running may not have taken all of their memory yet.
        together = need + sum(self._running.values())
        return not self._running or together < min(free, MOST)

    def _next(self) -> str | None:
        waiting = {name: need for name, need in self._queued.items() if name not in self._running}
        if not waiting:
            return None
        free = self._free(min(waiting.values()))
        if any(self._fits(need, free) is not None for need in self._asked.values()):
            return None
        for name, need in waiting.items():
            fits = self._fits(need, free)
            if fits:
                self._is_short = False
                return name
            if fits is False:
                return None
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
