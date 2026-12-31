import os
import threading
import time

from photo_scanner import workers
from photo_scanner.workers import Heavy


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
    everything = workers.free_memory()
    assert everything > 100_000_000
    (tmp_path / "memory.current").write_text("70000000\n")
    (tmp_path / "memory.stat").write_text("anon 1\ninactive_file 20000000\n")
    (tmp_path / "memory.max").write_text("max\n")
    assert workers.free_memory() > 100_000_000
    (tmp_path / "memory.max").write_text("90000000\n")
    assert workers.free_memory() == 40_000_000


def test_threads_step_back():
    own = os.getpriority(os.PRIO_PROCESS, threading.get_native_id())
    jobs = workers.queue("test")
    other = jobs.submit(lambda: os.getpriority(os.PRIO_PROCESS, threading.get_native_id()))
    assert other.result() == workers.QUICK >= own
    assert os.getpriority(os.PRIO_PROCESS, threading.get_native_id()) == own
