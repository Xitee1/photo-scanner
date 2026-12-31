"""The texts of the app in all languages."""

import json
from collections import Counter
from pathlib import Path

import pytest

import photo_scanner

LOCALES = sorted((Path(photo_scanner.__file__).parent / "web" / "locales").glob("*.json"))


@pytest.mark.parametrize("path", LOCALES, ids=lambda path: path.stem)
def test_no_text_replaces_another_one(path):
    """The last one of several with the same key would be shown for all of them."""

    def check(pairs: list[tuple[str, object]]) -> dict:
        assert [key for key, n in Counter(key for key, _ in pairs).items() if n > 1] == []
        return dict(pairs)

    assert json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=check)
