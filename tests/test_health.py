"""Docker shows whether everything that the app needs is still running."""

import gc
import subprocess
import sys
import threading
import time
import weakref

import pytest

from photo_scanner import workers
from tests import test_folders, test_service
from tests.conftest import free_port

app = test_service.app  # the fixtures
web = test_folders.web


@pytest.fixture
def lasting(monkeypatch) -> list:
    monkeypatch.setattr(workers, "_lasting", threads := [])
    return threads


def test_tells_what_does_not_work(app, lasting, web, monkeypatch):
    monkeypatch.setattr(app.library, "photos", lambda folder="": 1 / 0)  # nobody asks the NAS
    assert web.get("/api/health").status_code == 200  # there is no scanner, this is normal
    workers.start_lasting("master", lambda: None)
    lasting[0].join()
    answer = web.get("/api/health")
    assert (answer.status_code, answer.json()) == (503, {"failing": ["master"]})
    web.app.state.watcher.cancel()
    end = time.monotonic() + 10
    while web.get("/api/health").json() != {"failing": ["master", "watcher"]}:
        assert time.monotonic() < end


def test_nothing_is_kept_after_the_end(lasting):
    class Large:
        def run(self) -> None:
            pass

    large = Large()
    known = weakref.ref(large)
    workers.start_lasting("master", large.run)
    lasting[0].join()
    del large
    gc.collect()
    assert not known() and workers.failing() == ["master"]


def test_starts_again_after_a_failure(lasting, monkeypatch):
    monkeypatch.setattr(workers, "PAUSE", 0.05)
    monkeypatch.setattr(workers, "FAILED_SECONDS", 1)
    runs, gate = [], threading.Event()

    def run(name: str) -> None:
        runs.append(name)
        if len(runs) < 3:
            raise OSError("No space left on device")
        gate.wait()

    workers.start_lasting("usb", run, "x")
    end = time.monotonic() + 10
    while len(runs) < 3:
        assert time.monotonic() < end
        time.sleep(0.01)
    assert workers.failing() == ["usb"] and runs == ["x"] * 3
    while workers.failing():
        assert time.monotonic() < end
        time.sleep(0.01)
    gate.set()


@pytest.mark.parametrize("host", ["", "0.0.0.0", "127.0.0.1"])
def test_health_check_without_an_app(host):
    code = f"from photo_scanner import health; health.PORT = {free_port()}; health.main()"
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={"HOST": host} if host else {},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1 and "does not answer" in result.stderr
