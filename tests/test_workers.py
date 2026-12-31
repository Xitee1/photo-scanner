import os
import threading
import time

from photo_scanner import workers
from photo_scanner.workers import Heavy, Kept


def wait_until(condition) -> None:
    end = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < end
        time.sleep(0.01)


def test_two_jobs_only_with_enough_memory(monkeypatch):
    free = [250]
    monkeypatch.setattr(workers, "free_memory", lambda: free[0])
    running, gate = [], threading.Semaphore(0)

    def run(name: str) -> None:
        running.append(name)
        gate.acquire()
        running.remove(name)

    short = []
    heavy = Heavy(run, lambda: short.append(1))
    heavy.start()
    for name in ("a", "b", "c"):
        heavy.add(name, 100)
    wait_until(lambda: len(running) == 2)
    time.sleep(0.1)
    assert sorted(running) == ["a", "b"]  # never more than two
    free[0] = 150
    gate.release()
    wait_until(lambda: len(running) == 1)
    time.sleep(0.1)
    assert len(running) == 1  # too little for the next one as long as this one runs
    gate.release()
    wait_until(lambda: running == ["c"])
    gate.release()
    wait_until(lambda: not running)
    assert not short
    free[0] = 50
    heavy.add("d", 100)
    wait_until(lambda: short)
    assert not running and len(short) == 1
    free[0] = 150
    wait_until(lambda: running == ["d"])
    gate.release()
    monkeypatch.setattr(workers, "MOST", 150)  # for two at a time
    free[0] = 1000
    for name in ("e", "f"):
        heavy.add(name, 100)
    wait_until(lambda: len(running) == 1)
    time.sleep(0.1)
    assert len(running) == 1
    gate.release(2)
    wait_until(lambda: not running)
    heavy.close()


def test_a_job_that_does_not_fit_lets_smaller_ones_go_first(monkeypatch):
    free, done, order = [100], [], []
    monkeypatch.setattr(workers, "free_memory", lambda: free[0])
    heavy = Heavy(done.append, lambda: order.append("short"), lambda: order.append("make room"))
    heavy.add("large", 500)
    for name in ("a", "b"):
        heavy.add(name, 10)
    heavy.start()
    wait_until(lambda: sorted(done) == ["a", "b"])
    wait_until(lambda: "short" in order)
    assert order[0] == "make room"  # before anybody has to wait
    free[0] = 600
    wait_until(lambda: "large" in done)
    heavy.close()


def test_room_for_something_else(monkeypatch):
    """The recognition of text gets its turn between the masters, and they wait for it."""
    monkeypatch.setattr(workers, "free_memory", lambda: 1000)
    monkeypatch.setattr(workers, "MOST", 150)
    running, gate, steps = [], threading.Semaphore(0), []

    def run(name: str) -> None:
        running.append(name)
        gate.acquire()
        running.remove(name)

    heavy = Heavy(run, lambda: None)
    heavy.start()
    heavy.add("a", 100)
    wait_until(lambda: running == ["a"])

    def read() -> None:
        with heavy.room(100):
            steps.append(list(running))
            gate.acquire()

    reader = threading.Thread(target=read)
    reader.start()
    wait_until(lambda: heavy._asked)
    heavy.add("b", 100)
    time.sleep(0.1)
    assert running == ["a"] and not steps
    gate.release()
    wait_until(lambda: steps == [[]])
    time.sleep(0.1)
    assert not running
    gate.release()
    reader.join()
    wait_until(lambda: running == ["b"])
    gate.release()
    heavy.close()


def test_room_is_only_waited_for_so_long(monkeypatch):
    """A scan would not be saved as long as it is not recognised."""
    monkeypatch.setattr(workers, "free_memory", lambda: 10)
    heavy = Heavy(lambda name: None, lambda: None)
    begun = time.monotonic()
    with heavy.room(100, 0.2):
        assert 0.2 <= time.monotonic() - begun < 3


def test_keeps_only_so_many_bytes():
    kept = Kept(10, len)
    for name, size in (("a", 4), ("b", 4), ("a", 4), ("c", 4)):
        kept[name] = bytes(size)
    assert list(kept) == ["a", "c"]
    kept["d"] = bytes(99)  # a single one is always kept
    assert list(kept) == ["d"]


def test_goes_on_after_a_failure():
    done = []

    def run(name: str) -> None:
        if name == "bad":
            raise OSError("The NAS is gone")
        done.append(name)

    heavy = Heavy(run, lambda: None)
    heavy.start()
    for name in ("bad", "bad", "bad", "good"):
        heavy.add(name, 1)
        wait_until(lambda: not heavy._queued and not heavy._running)
    assert done == ["good"]
    heavy.close()


def test_memory_limit_of_the_container(monkeypatch, tmp_path):
    monkeypatch.setattr(workers, "_CGROUP", tmp_path)
    everything, all_there = workers.free_memory(), workers.all_memory() + workers.OWN
    assert everything > 100_000_000
    (tmp_path / "memory.current").write_text("70000000\n")
    (tmp_path / "memory.stat").write_text("anon 1\ninactive_file 20000000\n")
    (tmp_path / "memory.max").write_text("max\n")
    assert workers.free_memory() > 100_000_000
    (tmp_path / "memory.max").write_text("90000000\n")
    assert workers.free_memory() == 40_000_000
    (tmp_path / "memory.max").write_text("4000000000\n")
    assert workers.all_memory() == min(4_000_000_000, all_there) - workers.OWN


def test_threads_step_back():
    own = os.getpriority(os.PRIO_PROCESS, threading.get_native_id())
    jobs = workers.queue("test")
    other = jobs.submit(lambda: os.getpriority(os.PRIO_PROCESS, threading.get_native_id()))
    assert other.result() == workers.QUICK >= own
    assert os.getpriority(os.PRIO_PROCESS, threading.get_native_id()) == own
