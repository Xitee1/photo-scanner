"""Threads for the work in the background, with less priority than scans and the browser."""

import contextlib
import ctypes
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

log = logging.getLogger(__name__)

QUICK, SLOW, LAST = 5, 10, 15  # the higher the number, the later a job gets the processor
# All jobs of ``Heavy`` together. With what is kept, the whole app stays below 3 GB, unless a single
# photo needs more.
MOST = 2_200_000_000
OWN = 300_000_000  # what the app needs without any job
PAUSE = 5  # seconds until a thread that has failed starts again
FAILED_SECONDS = 60  # that a failure is shown
_MMAP_THRESHOLD, _ARENA_MAX = -3, -8  # see malloc.h
_CGROUP = Path("/sys/fs/cgroup")
# A NAS needs some time for every answer, but gives many of them at once.
_POOL = ThreadPoolExecutor(16, thread_name_prefix="folder")


def at_once[T, R](work: Callable[[T], R], items: Iterable[T]) -> Iterator[R]:
    """The results in their order. ``work`` must neither lock the service nor call this again."""
    return _POOL.map(work, items)


def _step_back(nice: int) -> None:
    """On Linux every thread has a priority of its own, also those that it starts."""
    os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), nice)


def step_back_behind_all() -> None:
    """For a thread whose work nobody waits for."""
    _step_back(LAST)


def be_modest() -> None:
    """For the whole app: neither take all processors nor keep memory that is not used."""
    # OpenCV would use all of them for every picture, but several are worked on at a time.
    cv2.setNumThreads(max(1, (os.cpu_count() or 1) // 3))
    # Large blocks go back to the system at once, they are most of the memory here.
    with contextlib.suppress(OSError, AttributeError):  # only the C library of GNU
        library = ctypes.CDLL(None)
        library.mallopt(_MMAP_THRESHOLD, 1 << 20)
        library.mallopt(_ARENA_MAX, 2)


class Lasting(threading.Thread):
    """Runs as long as the app. After a failure it starts again."""

    def __init__(self, name: str, run: Callable[..., None], arguments: tuple) -> None:
        super().__init__(daemon=True, name=name)
        self._run_once, self._arguments = run, arguments
        self._failed_at = -math.inf

    def run(self) -> None:
        try:
            while True:
                try:
                    return self._run_once(*self._arguments)
                except Exception:
                    log.exception("%s failed and starts again", self.name)
                    self._failed_at = time.monotonic()
                    time.sleep(PAUSE)
        finally:
            del self._run_once, self._arguments  # they may hold much memory

    @property
    def is_well(self) -> bool:
        return self.is_alive() and time.monotonic() - self._failed_at > FAILED_SECONDS


_lasting: list[Lasting] = []


def start_lasting(name: str, run: Callable[..., None], *arguments: object) -> None:
    thread = Lasting(name, run, arguments)
    thread.start()
    _lasting.append(thread)


def failing() -> list[str]:
    """The names of those that have ended or failed a moment ago."""
    return [thread.name for thread in _lasting if not thread.is_well]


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
            start_lasting("master", self._work)

    def add(self, name: str, need: int) -> None:
        with self._changed:
            self._queued[name] = need
            self._changed.notify_all()

    def is_waiting(self, name: str) -> bool:
        """Whether a job has not begun yet. One that runs already may have to be done again."""
        return name in self._queued and name not in self._running

    @property
    def running(self) -> int:
        """How many jobs there are at the moment."""
        return len(self._running)

    def close(self) -> None:
        """Begin nothing any more."""
        with self._changed:
            self._is_closed = True
            self._changed.notify_all()

    @contextlib.contextmanager
    def room(self, need: int, patience: float = math.inf) -> Iterator[None]:
        """Wait until there is enough memory for something else, and count it until it is done.

        After ``patience`` seconds it goes on anyway.
        """
        mark, end = object(), time.monotonic() + patience
        with self._changed:
            self._asked[mark] = need
            while not (self._is_closed or self._fits(need, self._free(need))):
                if time.monotonic() > end:
                    break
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
