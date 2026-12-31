import importlib
import logging
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest
import uvicorn

from photo_scanner import settings
from photo_scanner.scanner import Area
from photo_scanner.service import Service


@pytest.fixture
def ask(tmp_path, monkeypatch):
    """Sends requests to a real server, because the test client logs nothing."""
    monkeypatch.setattr(settings, "PHOTOS_DIR", tmp_path)
    monkeypatch.setattr(settings, "CONFIG_DIR", tmp_path / "config")
    web = importlib.import_module("photo_scanner.app")  # makes its folders at once
    monkeypatch.setattr(web, "service", Service(lambda event: None))
    access = logging.getLogger("uvicorn.access")
    access.addFilter(web.quieten)
    config = uvicorn.Config(web.app, "127.0.0.1", 0, log_config=None, lifespan="off")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]

    def ask(path: str) -> int:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}") as answer:
                return answer.status
        except urllib.error.HTTPError as error:
            return error.code

    ask.live = web.service.live
    yield ask
    server.should_exit = True
    thread.join()
    access.removeFilter(web.quieten)


@pytest.mark.parametrize("level", ["INFO", "DEBUG"])
def test_live_picture_is_only_logged_at_debug(ask, caplog, level):
    caplog.set_level(level, "uvicorn.access")
    assert ask("/api/scanner/live.jpg") == 404  # there is no picture yet
    ask.live.add(Area(0, 0, 1, 1), np.zeros((9, 9, 3), np.uint8), 9, False)
    assert ask("/api/scanner/live.jpg?1") == 200
    assert ask("/icon.svg") == 200
    lines = [
        (record.levelname, *record.args[2::2])
        for record in caplog.records
        if record.name == "uvicorn.access"
    ]
    shown = [("DEBUG", "/api/scanner/live.jpg?1", 200)] if level == "DEBUG" else []
    assert lines == [
        ("INFO", "/api/scanner/live.jpg", 404),
        *shown,
        ("INFO", "/icon.svg", 200),
    ]
