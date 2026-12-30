import pytest
from lxml import etree

from photo_scanner import sidecar

DATA = {
    "note": 'Käfer: "rot" & <neu>\nSommer 1965',
    "master": {
        "turn": 90,
        "check_turn": False,
        "angle": 1.35,
        "crop_mm": [9.05, 7.99, 99.4, 67.96],
        "automatic": {"angle": 1.35, "crop_mm": [9.05, 7.99, 99.4, 67.96]},
        "combined_from": ["foto-0001-1.tif"],
    },
    "scans": [{"file": "foto-0001-1.tif", "dpi": [2400, 1200], "used": True}],
}


@pytest.fixture
def path(tmp_path):
    return tmp_path / "foto-0001.tif.xmp"


def test_keeps_all_values(path):
    sidecar.write(path, DATA)
    assert sidecar.read(path) == DATA


def test_keeps_entries_of_other_programs(path):
    sidecar.write(path, DATA)
    text = path.read_text().replace(
        "</rdf:RDF>",
        '<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="4">'
        "<xmp:Label>Family</xmp:Label></rdf:Description></rdf:RDF>",
    )
    path.write_text(text)
    sidecar.write(path, DATA | {"note": "New"}, path)
    assert sidecar.read(path)["note"] == "New"
    assert 'xmp:Rating="4"' in path.read_text()
    assert "<xmp:Label>Family</xmp:Label>" in path.read_text()
    assert path.read_text().count("<scan:Master") == 1


def test_reads_the_note_of_other_programs(path):
    sidecar.write(path, DATA)
    path.write_text(path.read_text().replace("Sommer 1965", "Herbst 1966"))
    assert sidecar.read(path)["note"].endswith("Herbst 1966")
    sidecar.write(path, sidecar.read(path) | {"note": ""}, path)
    assert "note" not in sidecar.read(path)


def test_reads_attributes(path):
    """Some programs write simple entries as attributes."""
    sidecar.write(path, {"master": {"turn": 90}})
    root = etree.parse(path).getroot()
    master = root.find(f".//{{{sidecar.SCAN}}}Master")
    turn = master[0]
    master.set(turn.tag, turn.text)
    master.remove(turn)
    path.write_bytes(etree.tostring(root))
    assert sidecar.read(path) == {"master": {"turn": 90}}
