"""Scans with the virtual scanner of SANE. Needs SANE with its backend "test", as in the image."""

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from ctypes.util import find_library
from pathlib import Path

import numpy as np
import pytest

from photo_scanner.scanner import Area, Scanner
from tests.conftest import only_if

FOLDER = Path(__file__).parent.parent / "docker" / "test-scanner"
AREA = Area(10, 20, 100, 50)

pytestmark = only_if(find_library("sane"), "SANE is not installed")


@pytest.fixture
def scan(tmp_path, monkeypatch):
    """Scans with settings of the virtual scanner that differ from the usual ones."""

    @contextmanager
    def connected(**options: str) -> Iterator[Scanner]:
        changed = [f"{name.replace('_', '-')} {value}\n" for name, value in options.items()]
        text = (FOLDER / "test.conf").read_text() + "".join(changed)
        (tmp_path / "test.conf").write_text(text)
        (tmp_path / "dll.conf").write_text((FOLDER / "dll.conf").read_text())
        monkeypatch.setenv("SANE_CONFIG_DIR", str(tmp_path))
        scanner = Scanner(lambda name: None, lambda *args: None, lambda: None)
        first = scanner._search([])[0]
        thread = threading.Thread(target=scanner._use, args=(first,))
        thread.start()
        while not scanner.connected:
            assert thread.is_alive()
            time.sleep(0.01)
        yield scanner
        scanner.restart()
        thread.join()

    def run(color: str = "color", depth: int = 8, **options: str) -> np.ndarray:
        seen = []
        with connected(**options) as scanner:
            samples = scanner.scan(
                AREA,
                (300, 300),
                color,
                depth,
                on_progress=lambda lines, total: seen.append((len(lines), total)),
            )
        assert seen[-1] == (len(samples), len(samples))
        return samples

    return run


@pytest.mark.parametrize(("color", "channels"), [("color", 3), ("gray", 1)])
@pytest.mark.parametrize("depth", [8, 16])
def test_grid(scan, color, channels, depth):
    samples = scan(color, depth)
    assert samples.shape == pytest.approx((591, 1181, channels), abs=1)
    assert samples.dtype == f"uint{depth}"
    assert set(np.unique(samples)) == {0, 2**depth - 1}
    changes = np.flatnonzero(np.diff(samples[60, :, 0].astype(int))) / 300 * 25.4
    assert np.diff(changes) == pytest.approx(10, abs=0.2)  # squares of 1 cm


@pytest.mark.parametrize("depth", [8, 16])
def test_three_passes_give_the_same_colours(scan, depth):
    pattern = {"test_picture": '"Color pattern"'}
    one = scan(depth=depth, **pattern)
    three = scan(depth=depth, three_pass="true", three_pass_order="GBR", **pattern)
    assert len(np.unique(one[..., 0] != one[..., 1])) == 2  # the pattern has colours
    assert np.array_equal(one, three)


def test_padding_is_left_out(scan):
    whole, padded = scan(), scan(ppl_loss="7")
    assert np.array_equal(whole[:, :-7], padded)


def test_height_is_not_known_before(scan):
    samples = scan(hand_scanner="true")
    assert len(samples) > 500
    assert set(np.unique(samples)) == {0, 255}


def test_small_portions(scan):
    whole, portions = scan(), scan(read_limit="true", read_limit_size="1000")
    assert np.array_equal(whole, portions)
