"""Importing pictures of a camera with real clicks, and by dragging them into the window."""

import base64
import threading

import pytest
from playwright.sync_api import Page, expect

from photo_scanner import images
from photo_scanner.errors import RequestError
from photo_scanner.imports import Arriving
from tests import test_browser as page_tests
from tests.camera import Camera, scene, sheet
from tests.conftest import CHROMIUM, draw_photo, only_if
from tests.test_browser import tile, until
from tests.test_imports import LAMP, file_of
from tests.test_raws import put, put_original
from tests.test_service import wait

pytestmark = only_if(CHROMIUM, "Chromium is not installed")
app, address, page = page_tests.app, page_tests.address, page_tests.page  # the fixtures
VIEW = Camera(420, (6, 4), 3)

DRAG = """([place, type, files]) => {
  const data = new DataTransfer();
  for (const [name, content] of files) {
    const bytes = Uint8Array.from(atob(content), (letter) => letter.charCodeAt(0));
    data.items.add(new File([bytes], name));
  }
  const options = { bubbles: true, cancelable: true, dataTransfer: data };
  const event = new DragEvent(type, options);
  document.querySelector(place).dispatchEvent(event);
  return event.defaultPrevented;
}"""


def picture(seed: int, kind: str = "wood") -> bytes:
    photo = draw_photo(150, 100, 4, seed=seed)
    return file_of(scene(kind, (photo, 200, 150, 4), camera=VIEW, seed=seed, **LAMP), VIEW)


def drag(page: Page, place: str, kind: str, **files: bytes) -> bool:
    content = [[f"{name}.jpg", base64.b64encode(data).decode()] for name, data in files.items()]
    return page.evaluate(DRAG, [place, kind, content])


def choose(page: Page, button: str, *files: tuple[str, bytes]) -> None:
    with page.expect_file_chooser() as chooser:
        page.get_by_role("button", name=button, exact=True).last.click()
    chooser.value.set_files(
        [{"name": name, "mimeType": "", "buffer": content} for name, content in files]
    )


def test_pictures_come_in_with_and_without_the_mouse(app, page):
    app.new_folder("", "Album")
    app.scanner.is_ready = app.scanner.connected = False  # it goes without a scanner
    app.emit(app.scanner_state())
    messages, side = page.locator("#snackbar"), page.locator("#side")

    side.get_by_role("button", name="Set up camera").click()
    white = scene("wood", (sheet(), 210, 150, 1), camera=VIEW, **LAMP)
    choose(page, "Import", ("sheet.jpg", file_of(white, VIEW)))
    dialog = page.get_by_role("dialog")
    expect(dialog.locator("polygon")).to_be_visible()
    assert not drag(page, "#dialog .dialog", "drop") or not app.library.photos()
    dialog.get_by_role("button", name="Save").click()
    expect(side).to_contain_text("Drawn 70D, 50 mm, JPG")

    first, second = picture(1), picture(2, "black")
    choose(page, "Import", ("IMG_1.JPG", first), ("IMG_2.JPG", second))
    expect(messages).to_contain_text("2 photos imported")
    wait(app)
    choose(page, "Import", ("IMG_1.JPG", first))
    question = side.get_by_role("alert").filter(has_text="foto-0001 is already imported")
    expect(question).to_be_visible()
    side.get_by_role("button", name="Import anyway").click()
    expect(tile(page, "foto-0003")).to_be_visible()
    wait(app)

    assert drag(page, "[data-value=Album]", "dragover", a=second)
    expect(page.locator("#drop")).to_have_text("New photos in “Album”")
    assert drag(page, "[data-value=Album]", "drop", a=second)
    until(lambda: "Album/foto-0001" in app.library.photos("Album"), "nothing came")
    wait(app)
    page.evaluate(DRAG, ["#main", "drop", [["film.mov", ""]]])
    expect(messages).to_contain_text("film.mov: only CR2, JPG, PNG and TIFF")

    tile(page, "foto-0002").click()
    drag(page, ".tile.add[data-value=note]", "dragover", a=first)
    expect(page.locator("#drop")).to_have_text("Note for foto-0002")
    drag(page, ".tile.add[data-value=note]", "drop", a=picture(3))
    expect(page.locator(".toolbar b")).to_have_text("foto-0002-note-1.jpg")
    drag(page, ".stage", "drop", a=picture(2, "cloth"))
    expect(page.locator(".toolbar b")).to_have_text("foto-0002-2.jpg")
    wait(app)
    page.get_by_role("button", name="Turn photo right").click()
    page.keyboard.press("i")
    expect(page.locator(".details dl")).to_contain_text("Camera set up")
    expect(page.locator(".details dl")).to_contain_text("mm")
    wait(app)
    until(lambda: app.photos_state()["photos"][1]["scans"][1].get("turn"), "it was not turned")
    shown = app.picture(app.library.folder / "foto-0002-2.jpg")
    assert shown.shape[0] > shown.shape[1]
    assert (app.library.folder / "foto-0002-1.jpg").read_bytes() == second
    assert images.read_dpi(app.library.folder / "foto-0002.tif")


def test_originals_of_a_camera_are_never_chosen_with_others(app, page):
    put(app, "a")
    put_original(app, "b")
    put(app, "c")
    app.emit_photos()
    page.get_by_role("button", name="More").click()
    page.get_by_role("menuitem", name="Delete raw scans").click()
    delete, question = (
        page.locator("[data-action=ask-delete-raws]"),
        page.get_by_role("alertdialog"),
    )
    expect(delete).to_contain_text("of 2 photos")
    page.locator(".open[data-value=a]").click()
    page.locator(".open[data-value=c]").click(modifiers=["Shift"])  # b lies between them
    page.locator(".open[data-value=a]").click(modifiers=["Shift"])
    expect(delete).to_contain_text("of 2 photos")
    delete.click()
    expect(question.get_by_role("alert")).to_have_count(0)
    question.get_by_role("button", name="Cancel").click()
    page.locator(".open[data-value=b]").click()
    delete.click()
    expect(question.get_by_role("alert")).to_contain_text("1 original from the camera, of b")
    question.get_by_role("button", name="Delete raw scans").click()
    until(lambda: not any(photo["scans"] for photo in app.photos_state()["photos"]), "still there")


def test_a_note_finds_its_photo_although_that_was_renamed_meanwhile(app, page, monkeypatch):
    for name in ("a", "b"):
        put(app, name)
    app.emit_photos()
    is_here, go_on, finish = threading.Event(), threading.Event(), Arriving.finish

    def wait_and_finish(self: Arriving) -> str:
        is_here.set()
        assert go_on.wait(60)
        return finish(self)

    monkeypatch.setattr(Arriving, "finish", wait_and_finish)
    tile(page, "a").click()
    drag(page, ".tile.add[data-value=note]", "drop", x=picture(3), y=picture(4))
    assert is_here.wait(30)
    app.update_photo("a", "Garden")
    app.update_photo("b", "a")  # another one has its name now
    go_on.set()
    until(lambda: len(app.library.photo("Garden").notes) == 3, "the notes are missing")
    wait(app)
    assert sorted(app.library.photos()) == ["Garden", "a"]
    assert len(app.library.photo("a").notes) == 1


@pytest.fixture
def without_masters(app, monkeypatch) -> None:
    monkeypatch.setattr(app, "_ask_rebuild", lambda name: None)


def test_pictures_wait_here_if_the_drive_goes_away_meanwhile(
    app, page, monkeypatch, without_masters
):
    drive, elsewhere = app.library.folder, app.library.folder.with_name("elsewhere")
    arrived, finish = [], Arriving.finish

    def finish_without_drive(self: Arriving) -> str:
        arrived.append(self.name)
        if len(arrived) == 2:
            drive.rename(elsewhere)
            drive.mkdir()  # what is left of a drive that is not mounted
        return finish(self)

    monkeypatch.setattr(Arriving, "finish", finish_without_drive)
    choose(page, "Import", *[(f"IMG_{n}.JPG", picture(n)) for n in (1, 2, 3)])
    until(lambda: len(arrived) == 3 and app.wrong == "empty", f"only {arrived} came")
    side = page.locator("#side")
    expect(side.get_by_role("alert").filter(has_text="Pictures are safe")).to_be_visible()
    drive.rmdir()
    elsewhere.rename(drive)
    app.try_again()
    expect(page.locator("#snackbar")).to_contain_text("3 photos imported")
    wait(app)
    assert list(app.library.photos()) == ["foto-0001", "foto-0002", "foto-0003"]


def test_every_picture_that_is_missing_is_named_and_can_be_sent_again(
    app, page, monkeypatch, without_masters
):
    check, answers = app.check_import, []

    def refuse_the_second(*args: object) -> str | None:
        answers.append(args)
        if len(answers) == 2:
            raise RequestError("folder_gone", folder="Album")
        return check(*args)

    monkeypatch.setattr(app, "check_import", refuse_the_second)
    choose(page, "Import", *[(f"IMG_{n}.JPG", picture(n)) for n in (1, 2, 3)])
    alert = page.locator("#side").get_by_role("alert")
    expect(alert).to_contain_text("Not imported: IMG_2.JPG, IMG_3.JPG.")
    expect(page.locator("#snackbar")).to_contain_text("1 photo imported")
    lost = []

    def lose_the_answer(route) -> None:
        if lost:
            return route.continue_()
        lost.append(route.fetch().json()["id"])
        route.abort()

    page.route("**/api/imports?*", lose_the_answer)
    page.get_by_role("button", name="Send again").click()
    expect(page.locator("#snackbar")).to_contain_text("2 photos imported")
    expect(alert).to_have_count(0)  # it is not "already imported"
    wait(app)
    assert lost and list(app.library.photos()) == ["foto-0001", "foto-0002", "foto-0003"]
