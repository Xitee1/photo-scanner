import pytest
from lxml import etree

from photo_scanner import sidecar

DATA = {
    "note": 'Käfer: "rot" & <neu>\nSommer 1965',
    "taken": "1960/1965-07",
    "tags": ["Oma", "Album/Album 3"],
    "master": {
        "turn": 90,
        "check_turn": False,
        "angle": 1.35,
        "crop_mm": [9.05, 7.99, 99.4, 67.96],
        "automatic": {"angle": 1.35, "crop_mm": [9.05, 7.99, 99.4, 67.96]},
        "combined_from": ["foto-0001-1.tif"],
        "freshen": {
            "brightness": -26,
            "contrast": 100,
            "cast": 70,
            "spot": [81.25, 3.5, -12.0],
        },
    },
    "scans": [{"file": "foto-0001-1.tif", "dpi": [2400, 1200], "used": True}],
    "note_scans": [{"file": "foto-0001-note-1.tif", "dates": ["1996-04"]}],
    "stamped": "1996-04",
    "dismissed": ["1998-05", "1996-05-04"],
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


def dates_in(path) -> set[str]:
    root = etree.parse(path).getroot()
    return {root.findtext(f".//{tag}") for tag in sidecar.DATES}


@pytest.mark.parametrize(
    ("taken", "full"),
    [
        ("1965", "1965-01-01T12:00:00"),
        ("1965-07", "1965-07-01T12:00:00"),
        ("1960-05/1965", "1960-05-01T12:00:00"),
        ("1965-07-14", "1965-07-14T12:00:00"),
    ],
)
def test_date_for_other_programs(path, taken, full):
    sidecar.write(path, {"taken": taken})
    assert dates_in(path) == {full}
    assert sidecar.read(path) == {"taken": taken}
    sidecar.write(path, sidecar.read(path) | {"note": "New"}, path)
    assert dates_in(path) == {full}
    sidecar.write(path, {"taken": ""}, path)
    assert dates_in(path) == {None}
    assert sidecar.read(path) == {}


def test_period_does_not_look_like_a_fraction(path):
    sidecar.write(path, {"taken": "1960/1965"})
    assert "Taken>1960 - 1965<" in path.read_text()


def test_date_of_another_program_counts(path):
    sidecar.write(path, {"taken": "1965"})
    name = "exif:DateTimeOriginal"
    changed = path.read_text().replace(
        f"<{name}>1965-01-01T12:00:00</{name}>", f"<{name}>1966-08-02T15:30:00+01:00</{name}>"
    )
    path.write_text(changed)
    assert sidecar.read(path)["taken"] == "1966-08-02"
    # As long as nobody enters another date, the time is kept as well.
    sidecar.write(path, sidecar.read(path) | {"note": "New"}, path)
    assert sidecar.read(path) == {"taken": "1966-08-02", "note": "New"}
    assert "1966-08-02T15:30:00+01:00" in path.read_text()
    sidecar.write(path, {"taken": "1967"}, path)
    assert dates_in(path) == {"1967-01-01T12:00:00"}


def test_same_date_with_a_time_zone_keeps_what_was_entered(path):
    sidecar.write(path, {"taken": "1965"})
    path.write_text(path.read_text().replace("T12:00:00", "T12:00:00+00:00"))
    assert sidecar.read(path)["taken"] == "1965"


def test_date_as_an_attribute(path):
    path.write_text(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-'
        'syntax-ns#"><rdf:Description rdf:about="" xmlns:exif="http://ns.adobe.com/exif/1.0/" '
        'exif:DateTimeOriginal="1970-05-01T08:00:00"/></rdf:RDF></x:xmpmeta>'
    )
    assert sidecar.read(path) == {"taken": "1970-05-01"}
    sidecar.write(path, {"taken": "1971"}, path)
    assert "1970" not in path.read_text()
    assert dates_in(path) == {"1971-01-01T12:00:00"}


def test_removed_date_is_gone(path):
    sidecar.write(path, {"taken": "1965"})
    text = path.read_text()
    for name in ("exif:DateTimeOriginal", "photoshop:DateCreated"):
        text = text.replace(f"<{name}>1965-01-01T12:00:00</{name}>", "")
    path.write_text(text)
    assert "taken" not in sidecar.read(path)


def tags_in(path, tag: str) -> list[str]:
    root = etree.parse(path).getroot()
    return [item.text for item in root.findall(f".//{tag}//{{{sidecar.RDF}}}li")]


def change_tags(path, tag: str, *items: str) -> None:
    """What another program does that knows only one of the lists."""
    tree = etree.parse(path)
    group = tree.getroot().find(f".//{tag}")[0]
    group[:] = []
    for item in items:
        etree.SubElement(group, f"{{{sidecar.RDF}}}li").text = item
    tree.write(path)


def test_tags_for_other_programs(path):
    sidecar.write(path, {"tags": ["Oma", "Album/Album 3"]})
    assert tags_in(path, sidecar.TAGS_LIST) == ["Oma", "Album/Album 3"]
    assert tags_in(path, sidecar.SUBJECT) == ["Oma", "Album 3"]
    sidecar.write(path, {"tags": []}, path)
    assert sidecar.read(path) == {}
    assert tags_in(path, sidecar.TAGS_LIST) == tags_in(path, sidecar.SUBJECT) == []


@pytest.mark.parametrize(
    ("tag", "items", "expected"),
    [
        (sidecar.TAGS_LIST, ["Oma", "Album/Album 3", "Opa"], ["Oma", "Album/Album 3", "Opa"]),
        (sidecar.TAGS_LIST, ["Album/Album 3"], ["Album/Album 3"]),
        (sidecar.TAGS_LIST, [], []),
        (sidecar.SUBJECT, ["Oma", "Album 3", "Opa"], ["Oma", "Album/Album 3", "Opa"]),
        (sidecar.SUBJECT, ["Oma", "Opa"], ["Oma", "Opa"]),
    ],
)
def test_other_programs_change_tags(path, tag, items, expected):
    sidecar.write(path, {"tags": ["Oma", "Album/Album 3"]})
    change_tags(path, tag, *items)
    assert sidecar.read(path).get("tags", []) == expected
    sidecar.write(path, sidecar.read(path) | {"note": "New"}, path)
    assert sidecar.read(path).get("tags", []) == expected
    assert tags_in(path, sidecar.TAGS_LIST) == expected


def test_reads_tags_without_our_own_entry(path):
    path.write_text(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-'
        'syntax-ns#"><rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:subject><rdf:Bag><rdf:li>Oma</rdf:li><rdf:li>Opa</rdf:li></rdf:Bag></dc:subject>"
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    assert sidecar.read(path) == {"tags": ["Oma", "Opa"]}


def test_cleans_tags():
    typed = [" Oma ", "oma", "", "Album / Album  3", "a,b", "/"]
    assert sidecar.clean_tags(typed) == ["Oma", "Album/Album 3", "a b"]
