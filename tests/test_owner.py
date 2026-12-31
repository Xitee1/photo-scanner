"""The files belong to the user who runs the container."""

import os

import pytest

from tests import test_service
from tests.conftest import draw_photo
from tests.test_service import scan, state

app = test_service.app  # the fixture


@pytest.fixture
def owners(monkeypatch) -> dict[str, tuple[int, int]]:
    """Like in the container, where the app runs as root."""
    changed = {}
    monkeypatch.setenv("PUID", "1000")
    monkeypatch.setenv("PGID", "100")
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(
        os, "chown", lambda path, uid, gid: changed.update({os.path.basename(path): (uid, gid)})
    )
    return changed


def test_a_nas_that_does_not_change_the_owner(app, owners, monkeypatch, caplog):
    def refuse(*_: object) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "chown", refuse)
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    assert state(app)["master"] and len(state(app)["scans"]) == 1
    assert not app.events and not app.scanner_state()["troubles"]
    told = [text for record in caplog.records if "owner" in (text := record.getMessage())]
    assert told and len(told) == len(set(told))  # once for every folder


def test_scans_that_wait_for_their_files(app, owners, monkeypatch):
    monkeypatch.setattr(app._shelf, "remove", lambda scan: None)
    app.scanner.lay(draw_photo(), 2)
    scan(app, "photo")
    kept = list(app._shelf._folder.iterdir())
    assert {path.suffix for path in kept} == {".npy", ".json"}
    written = [name for name in owners if name.endswith((".npy", ".part.json"))]
    assert len(written) > 1 and {owners[name] for name in written} == {(1000, 100)}
