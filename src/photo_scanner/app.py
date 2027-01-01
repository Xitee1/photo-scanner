"""Web server: JSON API, live events and the static files of the user interface."""

import asyncio
import contextlib
import functools
import hashlib
import logging
import os
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Generator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote

import uvicorn
from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.datastructures import MutableHeaders
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from watchfiles import awatch

from photo_scanner import guard, health, images, workers
from photo_scanner.changes import Unsettled
from photo_scanner.errors import RequestError
from photo_scanner.export import zip_file
from photo_scanner.imports import Arriving, not_kept
from photo_scanner.library import folder_of, renamed, title_of
from photo_scanner.previews import LARGE, SMALL
from photo_scanner.service import Opened, Service
from photo_scanner.service import Request as ScanRequest
from photo_scanner.settings import LOG_LEVEL, ScannerSettings, Settings, Streaks, start_log
from photo_scanner.usual import is_remote

WEB = Path(__file__).parent / "web"
# Another one after an update that has changed the page
PAGE = hashlib.sha256(
    b"".join(path.read_bytes() for path in sorted(WEB.rglob("*")) if path.is_file())
).hexdigest()[:16]
Share = Annotated[float, Query(ge=0, le=1)]  # of the width or height of a picture
Others = Annotated[list[str], Query()]  # captures of the scans of a photo
FOREVER = {"Cache-Control": "max-age=31536000"}  # the address changes with the file
FOLDER_LABEL = os.environ.get("PHOTOS_LABEL", "")
LIVE, HEALTH = "/api/scanner/live.jpg", "/api/health"
PAUSE = 5  # seconds until the folders are watched again after a failure

log = logging.getLogger(__name__)


class NoteBody(BaseModel):
    photo: str


class WindowBody(BaseModel):
    """What a browser window shows."""

    folder: str
    photo: str | None = None
    scan: str | None = None  # the capture of one whose photo has no name yet
    is_used: bool = True


class ScanBody(BaseModel):
    kind: str = Field(pattern="^(auto|photo|scan|note|setup)$")
    photo: str | None = None
    scan: str | None = None  # the capture of one whose photo has no name yet
    replace: bool = False
    folder: str | None = None


class SetupBody(BaseModel):
    streaks: Streaks


class PhotoBody(BaseModel):
    name: str | None = Field(None, min_length=1, max_length=120)
    note: str | None = None
    taken: str | None = None
    tags: list[str] | None = None
    seen: str | None = None  # see Service.update_photo


class EnteredBody(BaseModel):
    note: str = ""
    taken: str = ""
    tags: list[str] = []


class WaitingPhotoBody(BaseModel):
    folder: str
    note: str | None = None
    taken: str | None = None
    tags: list[str] | None = None
    was: EnteredBody = EnteredBody()  # the texts that were entered before


class FolderBody(BaseModel):
    folder: str


class TitleBody(BaseModel):
    folder: str
    title: str


class NewFolderBody(FolderBody):
    name: str = Field(max_length=255)


class AddressBody(BaseModel):
    address: str = Field(min_length=1, max_length=500)


class NamesBody(BaseModel):
    names: list[str] = Field(min_length=1)


class ShownBody(BaseModel):
    photos: dict[str, str] = Field(min_length=1)  # versions by names, as they were shown


class RawsBody(ShownBody):
    originals: list[str] = []  # photos that lose the files of a camera, as they were shown


class EraseBody(BaseModel):
    entries: dict[str, str] = Field(min_length=1)  # versions by keys, as they were shown


class VersionsBody(EraseBody):
    title: str = Field(min_length=1, max_length=255)


class KeepBody(NamesBody):
    keep: bool


class DoneBody(NamesBody):
    done: bool


class DescribeBody(NamesBody):
    taken: str = ""
    note: str = ""
    tags: list[str] = []


class TurnBody(BaseModel):
    degrees: int = Field(multiple_of=90)
    file: str | None = None


class CameraBody(BaseModel):
    on: bool


class SplitBody(BaseModel):
    file: str


class MoveNoteBody(ShownBody):
    file: str
    to: str


class SeparateBody(SplitBody):
    # Two points on this version of the file, if somebody has drawn a line between the photos
    line: list[Annotated[float, Field(ge=0, le=1)]] | None = Field(None, min_length=4, max_length=4)
    version: str | None = Field(None, pattern=r"^\d+$")
    scans_id: str | None = None  # of the photo on which it was drawn


class MoveBody(ShownBody):
    folder: str


class MergeBody(ShownBody):
    photos: dict[str, str] = Field(min_length=2)
    taken: str | None = None  # the date that was shown for the photo


class AnswerBody(BaseModel):
    question: str


class WaitingBody(BaseModel):
    gone: str | None = None  # they wait for this folder, or for another drive
    folder: str


class EditBody(BaseModel):
    turn: int = Field(multiple_of=90)
    angle: float
    crop_mm: list[float] = Field(min_length=4, max_length=4)
    file: str  # the scan on which it was drawn
    version: str = Field(pattern=r"^\d+$")
    scans_id: str


class LookBody(BaseModel):
    brightness: int = Field(ge=-100, le=100)
    contrast: int = Field(ge=0, le=100)
    cast: int = Field(ge=0, le=100)
    spot: list[float] | None = Field(None, min_length=3, max_length=3)
    automatic: int | None = Field(None, ge=0, le=100)


class FreshenBody(BaseModel):
    photos: dict[str, str] = Field(min_length=1)  # their scans_id by their names
    look: LookBody


class Events:
    """Hands events from any thread to all open browser windows."""

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.queues: dict[asyncio.Queue[dict], str] = {}  # and the folders that they show

    def emit(self, event: dict) -> None:
        if self.loop:
            self.loop.call_soon_threadsafe(self._put, event)

    def _put(self, event: dict) -> None:
        for queue, folder in self.queues.items():
            if event["type"] == "folder":  # the browser goes to its new name
                self.queues[queue] = folder = renamed(folder, event["old"], event["new"])
            if event["type"] != "photos" or event["folder"] == folder:
                queue.put_nowait(event)


events = Events()
_full = threading.Lock()
service = Service(events.emit)


def _watched() -> tuple[set[Path], tuple[int, int]]:
    """The open folders and those above them, because they tell when one of them is gone.

    The number of the first one tells when a drive is mounted there.
    """
    info = service.library.folder.stat()
    paths = {service.library.folder}
    for folder in service.viewed:
        while folder:
            if service.library.is_folder(folder):
                paths.add(service.library.folder / folder)
            folder = folder_of(folder)
    return paths, (info.st_dev, info.st_ino)


async def _watch_folders(has_ended: asyncio.Event) -> None:
    """Show changes that other programs make in the folders."""
    is_failing = False
    while not has_ended.is_set():
        try:
            async for _ in _watch(has_ended):
                if is_failing:
                    log.info("The folders are watched again")
                is_failing = False
        except Exception as error:  # the folder may be on a NAS that comes back later
            if not is_failing:
                log.warning("Cannot watch the folders: %s", error)
            is_failing = True
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(has_ended.wait(), PAUSE)


def _times(paths: set[Path]) -> dict[Path, int]:
    """When something has come or gone in the folders, if nobody else tells it."""
    remote = [path for path in paths if is_remote(path)]
    return {path: path.stat().st_mtime_ns for path in remote}


async def _watch(has_ended: asyncio.Event) -> AsyncIterator[None]:
    """Watch the folders that are open now, until these are others."""
    service.library.folder.mkdir(parents=True, exist_ok=True)
    watched = await asyncio.to_thread(_watched)
    await asyncio.to_thread(service.look_at_library)
    # It also comes back every second without changes.
    options = {"recursive": False, "rust_timeout": 1000, "yield_on_timeout": True}
    has_begun, times = False, await asyncio.to_thread(_times, watched[0])
    async with contextlib.aclosing(awatch(*watched[0], stop_event=has_ended, **options)) as watch:
        async for changes in watch:
            changed = [Path(path) for _, path in changes if not Path(path).name.startswith(".")]
            before, times = times, await asyncio.to_thread(_times, watched[0])
            changed += [path / "any" for path in times if times[path] != before[path]]
            if changed or not has_begun:  # something may have changed before it was watched
                service.library.look_again(*(changed if has_begun else ()))
                await asyncio.to_thread(service.show_photos)
                for error in service.failing.values():
                    raise error
            has_begun = True
            yield
            if await asyncio.to_thread(_watched) != watched:
                return


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncIterator[None]:
    events.loop = asyncio.get_running_loop()
    service.start()
    has_ended = asyncio.Event()
    app.state.watcher = watcher = asyncio.create_task(_watch_folders(has_ended))
    yield
    has_ended.set()  # cancelling the task would take five seconds
    # When this process is gone, the container kills all others at once.
    await asyncio.to_thread(service.close)
    await asyncio.wait([watcher], timeout=1)
    events.loop = None  # it is closed after this


app = FastAPI(title="Photo Scanner", lifespan=_lifespan, docs_url=None, redoc_url=None)
app.add_middleware(guard.Guard)


class Asked:
    """Tells after a request which state of the photos shows what it has done. And the app knows as
    long as somebody waits for an answer."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def tell(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Photos-Asked"] = str(service.asked)
            await send(message)

        is_change = scope["type"] == "http" and scope["method"] != "GET"
        if scope["type"] != "http" or scope["path"] in (LIVE, HEALTH):
            await self._app(scope, receive, send)
            return
        with service.attended():
            await self._app(scope, receive, tell if is_change else send)


app.add_middleware(Asked)


@app.exception_handler(RequestError)
async def _request_error(_: Request, error: RequestError) -> JSONResponse:
    # Somebody was faster, the page shows it as well.
    if error.key in ("unknown_photo", "changed_meanwhile"):
        service.library.look_again()
        service.emit_photos()
    return JSONResponse({"key": error.key, "params": error.params}, status_code=409)


@app.get(HEALTH)
def _get_health() -> JSONResponse:
    """Whether all parts of the app are alive. A scanner or a NAS that is not there is normal."""
    failing = [*workers.failing(), *(["watcher"] if app.state.watcher.done() else [])]
    return JSONResponse({"failing": failing}, status_code=503 if failing else 200)


@app.get("/api/key")
def _get_key(response: Response) -> dict:
    """What the page of the app sends with its requests. Others cannot read this.

    It also learns whether it is still the page that belongs to the app.
    """
    response.headers["Cache-Control"] = "no-store"
    return {"key": guard.KEY, "page": PAGE}


@app.exception_handler(OSError)
async def _disk_error(_: Request, error: OSError) -> JSONResponse:
    """A folder cannot be reached or a disk is full. Then nothing was changed."""
    log.warning("cannot change the files: %s", error)
    is_full = await asyncio.to_thread(service.library.is_full)
    key = "drive_full" if is_full else "not_changed"
    key = "unsettled" if isinstance(error, Unsettled) else key
    return JSONResponse({"key": key, "params": {}}, status_code=409)


@app.websocket("/api/events")
async def _events(socket: WebSocket, folder: str | None = None) -> None:
    """Everything that happens, and the photos of the folder that the browser shows.

    It tells when it goes to another one. At first it may leave the choice to the app.
    """
    await socket.accept()
    queue: asyncio.Queue[dict] = asyncio.Queue()

    async def show(folder: str) -> None:
        events.queues[queue] = folder
        service.viewed = set(events.queues.values())
        service.failing.pop(folder, None)  # tell every window
        await asyncio.to_thread(service.show_photos, folder)

    async def follow(text: str) -> None:
        shown = WindowBody.model_validate_json(text)
        if shown.folder != events.queues[queue]:
            await show(shown.folder)
        opened = Opened(queue, shown.folder, shown.photo, shown.scan)
        await asyncio.to_thread(service.follow_window, opened, shown.is_used)

    async def messages() -> AsyncIterator[dict]:
        yield {**service.settings_state(), "label": FOLDER_LABEL}
        yield service.scanner_state()
        while True:
            yield await queue.get()

    service.scanner.set_app_is_open(True)
    try:
        await show(service.destination if folder is None else folder)
        await _send_all(socket, messages(), follow)
    finally:
        events.queues.pop(queue, None)
        service.viewed = set(events.queues.values())
        service.scanner.set_app_is_open(bool(events.queues))
        await asyncio.to_thread(service.forget_window, queue)


async def _send_all(
    socket: WebSocket,
    messages: AsyncIterator[dict | list],
    on_text: Callable[[str], Awaitable[None]] | None = None,
) -> None:
    """Send everything that comes until the browser closes the connection.

    ``on_text`` gets what the browser sends.
    """

    async def send() -> None:
        async for message in messages:
            await socket.send_json(message)

    sender = asyncio.create_task(send())
    try:
        while True:
            text = await socket.receive_text()
            if on_text:
                await on_text(text)
    except WebSocketDisconnect:
        pass
    finally:
        sender.cancel()
        with contextlib.suppress(asyncio.CancelledError, RuntimeError, WebSocketDisconnect):
            await sender


@app.websocket("/api/network")
async def _search_network(socket: WebSocket) -> None:
    """The scanners in the network, which is searched as long as this connection is open."""
    await socket.accept()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[list] = asyncio.Queue()

    def found(scanners: list[dict]) -> None:
        with contextlib.suppress(RuntimeError):  # the app has ended
            loop.call_soon_threadsafe(queue.put_nowait, scanners)

    async def messages() -> AsyncIterator[list]:
        while True:
            yield await queue.get()

    search = await asyncio.to_thread(service.search_network, found)
    try:
        await _send_all(socket, messages())
    finally:
        await asyncio.to_thread(search.close)


@app.post("/api/network", status_code=204)
def _post_network(body: AddressBody) -> None:
    service.add_scanner(body.address)


@app.delete("/api/network/{scanner}", status_code=204)
def _delete_network(scanner: str) -> None:
    service.remove_scanner(scanner)


@app.put("/api/settings")
def _put_settings(body: Settings) -> dict:
    service.update_settings(body)
    return service.settings_state()


@app.put("/api/scanner/settings")
def _put_scanner_settings(body: ScannerSettings) -> dict:
    service.update_scanner_settings(body)
    return service.settings_state()


@app.put("/api/folder", status_code=204)
def _put_folder(body: FolderBody) -> None:
    """Where new scans go to."""
    service.scan_to(body.folder)


@app.get("/api/folders")
def _get_folders(folder: str = "") -> dict:
    """The folders in a folder, to choose one."""
    return {"folders": service.library.folders(folder)}


@app.get("/api/tags")
def _get_tags() -> dict:
    """Those in all folders, to suggest them."""
    return {"tags": service.library.tags()}


@app.put("/api/folder/usual", status_code=204)
def _put_usual() -> None:
    """The folder with the photos is another one on purpose."""
    service.use_library()


@app.post("/api/folders")
def _post_folder(body: NewFolderBody) -> dict:
    return {"folder": service.new_folder(body.folder, body.name)}


@app.patch("/api/folders")
def _patch_folder(body: TitleBody) -> dict:
    return {"folder": service.rename_folder(body.folder, body.title)}


@app.delete("/api/folders", status_code=204)
def _delete_folder(folder: str) -> None:
    """Only an empty one."""
    service.delete_folder(folder)


@app.post("/api/scans", status_code=202)
def _post_scan(body: ScanBody) -> None:
    request = ScanRequest(body.kind, body.photo, body.replace, body.folder, body.scan)
    service.request(request)


@app.post("/api/scans/anyway", status_code=202)
def _post_anyway(body: AnswerBody) -> None:
    """The scan that has asked goes on."""
    service.scan_anyway(body.question)


@app.delete("/api/scans/question", status_code=204)
def _delete_question(question: str) -> None:
    service.drop_question(question)


@app.put("/api/scans/note", status_code=204)
def _put_note(body: NoteBody) -> None:
    service.choose_for_note(body.photo)


@app.put("/api/scans/waiting", status_code=202)
def _put_waiting(body: WaitingBody) -> None:
    """Scans whose folder or drive is gone go to another one."""
    service.save_here(body.gone, body.folder)


@app.delete("/api/scans", status_code=202)
def _delete_scan() -> None:
    service.stop()


@asynccontextmanager
async def _arrived(
    request: Request, name: str, upload: str | None = None
) -> AsyncIterator[tuple[Arriving, str]]:
    """The file in the body of a request once all of it is on the disk, and its digest. Whoever does
    not take it leaves nothing behind."""
    try:
        arriving = await asyncio.to_thread(service.imports.begin, name, upload)
    except OSError as error:
        raise not_kept(name, error) from error
    try:
        try:
            async for part in request.stream():
                await asyncio.to_thread(arriving.write, part)
            digest = await asyncio.to_thread(arriving.finish)
        except ClientDisconnect:
            log.info("the upload of %s was cut off", name)
            raise
        except OSError as error:
            raise not_kept(name, error) from error
        yield arriving, digest
    finally:
        await asyncio.to_thread(arriving.forget)


@app.get("/api/imports/target")
def _get_target(
    folder: str, photo: str, kind: Literal["scan", "note"], others: Others = ()
) -> dict:
    """What to send along with pictures for a photo. It is asked for before the first one is sent,
    and the photo may get another name until all of them are there."""
    name = service.check_import(kind, folder, photo, others)
    return {"others": service.captures_of(name)}


@app.post("/api/imports")
async def _post_import(
    request: Request,
    name: Annotated[str, Query(min_length=1, max_length=255)],
    folder: str,
    kind: Literal["photo", "scan", "note"] = "photo",
    photo: str | None = None,
    anyway: bool = False,
    others: Others = (),
    upload: Annotated[str | None, Query(pattern="^[0-9a-f]{32}$")] = None,
    is_repeated: bool = False,
) -> dict:
    """Take a picture from a camera, the body is the file. The answer comes once it is safe.

    If the folder has the same file already, nothing happens and the answer names the photo. A page
    that has got no answer sends the file again with the same ``upload``, this is no second one.
    """
    imports = service.imports
    target = await asyncio.to_thread(service.check_import, kind, folder, photo, others)
    async with _arrived(request, name, upload) as (arriving, digest):
        if is_repeated and await asyncio.to_thread(imports.is_taken, arriving.upload, folder):
            return {"id": arriving.upload}
        if not anyway and (known := await asyncio.to_thread(imports.known, digest, folder, target)):
            return {"known": known}
        meant = kind, folder, target, [*others]
        take = functools.partial(imports.take, is_repeated=is_repeated)
        return {"id": await asyncio.to_thread(take, arriving, digest, *meant)}


@app.post("/api/cameras/sheet")
async def _post_sheet(
    request: Request, name: Annotated[str, Query(min_length=1, max_length=255)]
) -> dict:
    """What a picture of a white sheet tells about the camera. It is not saved yet."""
    async with _arrived(request, name) as (arriving, _):
        return await asyncio.to_thread(service.imports.measure, arriving)


@app.get("/api/cameras/sheet.jpg")
def _get_camera_sheet() -> Response:
    if not (picture := service.imports.sheet):
        raise HTTPException(404)
    return Response(picture, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.put("/api/cameras/sheet", status_code=204)
def _put_camera_sheet() -> None:
    service.finish_camera()


@app.put("/api/cameras/{camera}", status_code=204)
def _put_camera(camera: str, body: CameraBody) -> None:
    """Whether what was measured holds for new pictures."""
    service.switch_camera(camera, body.on)


@app.get(LIVE)
def _get_live() -> Response:
    """The picture, and in the headers what belongs to exactly this one."""
    picture = service.live.picture()
    if not picture:
        raise HTTPException(404)
    headers = {
        "Live-Version": str(picture.version),
        "Live-Rows": str(picture.rows),
        "Live-Edge": "" if picture.edge is None else str(picture.edge),
        "Cache-Control": "no-store",
    }
    return Response(picture.jpeg, media_type="image/jpeg", headers=headers)


@app.get("/api/setup/sheet.png")
def _get_sheet() -> Response:
    if not service.setup:
        raise HTTPException(404)
    return Response(service.setup.picture, media_type="image/png")


@app.put("/api/setup", status_code=204)
def _put_setup(body: SetupBody) -> None:
    service.finish_setup(body.streaks)


# The names of photos and files begin with their folder, like "Oma/Album 1/foto-0001".


@app.patch("/api/photos/{name:path}")
def _patch_photo(name: str, body: PhotoBody) -> dict:
    texts = body.note, body.taken, body.tags
    new_name = service.update_photo(name, body.name, *texts, body.seen)
    return {"name": new_name}


@app.get("/api/date")
def _get_date(text: str) -> dict:
    """What a typed date means."""
    return {"date": service.parse_date(text)}


@app.get("/api/download")
def _get_download(name: Annotated[list[str], Query()], mark: str = "") -> Response:
    """One photo as a JPG file, several in a ZIP file. Events with ``mark`` tell how far it is."""
    files = _told(service.jpgs(name), mark, len(name))
    if len(name) == 1:
        with contextlib.closing(files):
            file = next(files, None)
        if not file:
            raise HTTPException(404)
        return Response(file[1], media_type="image/jpeg", headers=_attachment(file[0]))
    base = Path(service.settings.folder).name or Path(FOLDER_LABEL).name or "photos"
    title = title_of(folder_of(name[0])) or base
    content = zip_file(files)
    return StreamingResponse(content, 200, _attachment(f"{title}.zip"), "application/zip")


def _told(
    files: Iterator[tuple[str, bytes]], mark: str, total: int
) -> Generator[tuple[str, bytes]]:
    """The browser itself shows a download only once it has begun, and never what has failed."""
    state = {"type": "download", "mark": mark, "total": total}
    done, has_failed = 0, True
    try:
        for file in files:
            yield file
            done += 1
            events.emit(state | {"done": done})
        has_failed = not done
    except GeneratorExit:  # there are no more, or somebody has stopped it
        has_failed = False
        raise
    finally:
        events.emit(state | {"done": done, "has_ended": True, "has_failed": has_failed})


def _attachment(name: str) -> dict[str, str]:
    return {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"}


@app.post("/api/photos/{name:path}/turn", status_code=202)
def _post_turn(name: str, body: TurnBody) -> None:
    service.turn(name, body.degrees, body.file)


@app.post("/api/photos/describe", status_code=204)
def _post_describe(body: DescribeBody) -> None:
    service.describe(body.names, body.taken, body.note, body.tags)


@app.put("/api/photos/keep_scans", status_code=204)
def _put_keep_scans(body: KeepBody) -> None:
    service.keep_scans(body.names, body.keep)


@app.put("/api/photos/done", status_code=204)
def _put_done(body: DoneBody) -> None:
    service.set_done(body.names, body.done)


@app.post("/api/photos/delete_raws", status_code=202)
def _post_delete_raws(body: RawsBody) -> None:
    service.delete_raws(body.photos, body.photos, body.originals)


@app.post("/api/photos/delete", status_code=204)
def _post_delete(body: ShownBody) -> None:
    service.delete_photos(body.photos, body.photos)


@app.post("/api/undo/{key:path}", status_code=202)
def _post_undo(key: str) -> None:
    service.undo(key)


@app.get("/api/trash")
def _get_trash(folder: str) -> list[dict]:
    """What was deleted in a folder."""
    return service.trash_state(folder)


@app.post("/api/trash/versions", status_code=202)
def _post_versions(body: VersionsBody) -> None:
    """Put earlier versions of files into a folder of their own."""
    service.restore_versions(body.entries, body.title)


@app.post("/api/trash/erase", status_code=204)
def _post_erase(body: EraseBody) -> None:
    service.erase(body.entries)


@app.get("/api/trash/{picture}.jpg")
def _get_deleted(picture: str) -> Response:
    """A preview that was kept."""
    if not (data := service.previews.by_key(picture)):
        raise HTTPException(404)
    return Response(data, media_type="image/jpeg", headers=FOREVER)


@app.post("/api/photos/move", status_code=204)
def _post_move(body: MoveBody) -> None:
    service.move(body.photos, body.folder, body.photos)


@app.post("/api/photos/merge", status_code=202)
def _post_merge(body: MergeBody) -> None:
    service.merge(body.photos, body.taken, body.photos)


@app.post("/api/photos/{name:path}/split", status_code=202)
def _post_split(name: str, body: SplitBody) -> None:
    service.split(name, body.file)


@app.post("/api/photos/{name:path}/move_note")
def _post_move_note(name: str, body: MoveNoteBody) -> dict:
    return {"file": service.move_note(name, body.file, body.to, body.photos)}


@app.put("/api/photos/{name:path}/confirmed/{reason}", status_code=204)
def _put_confirmed(name: str, reason: Literal["turn", "crop", "cut_off", "more"]) -> None:
    service.confirm(name, reason)


@app.post("/api/photos/{name:path}/separate", status_code=202)
def _post_separate(name: str, body: SeparateBody) -> None:
    service.separate(name, body.file, body.line, body.version, body.scans_id)


@app.put("/api/photos/{name:path}/edit", status_code=202)
def _put_edit(name: str, body: EditBody) -> None:
    shown = body.file, body.version
    service.edit(name, body.turn, body.angle, body.crop_mm, shown, body.scans_id)


@app.get("/api/photos/{name:path}/crop")
def _get_crop(name: str) -> dict:
    """The crop that the app finds in the raw scan now."""
    return service.detect(name)


@app.post("/api/photos/crop", status_code=202)
def _post_crop(body: ShownBody) -> None:
    """Look for the crops of several photos again."""
    service.detect_crops(body.photos, body.photos)


@app.get("/api/photos/{name:path}/freshen")
def _get_freshen(name: str) -> dict:
    """The settings that suit the photo."""
    return service.plain(name).suggested()


@app.get("/api/photos/{name:path}/freshen.jpg")
def _get_freshened(name: str, look: Annotated[LookBody, Query()]) -> Response:
    """What the master would look like."""
    picture = service.plain(name).picture(look.model_dump(exclude_none=True))
    return Response(picture, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.put("/api/photos/freshen")
def _put_freshen(body: FreshenBody) -> dict:
    """The photos that could not get the settings stay as they are, and each tells why."""
    look = body.look.model_dump(exclude_none=True)
    return {"failed": service.freshen(body.photos, look, body.photos)}


@app.get("/api/photos/{name:path}/spot")
def _get_spot(name: str, x: Share, y: Share, size: Share) -> dict:
    """The colour at a place of the master, without freshening up."""
    return {"spot": service.spot(name, x, y, size)}


@app.delete("/api/photos/{name:path}/suggested/{day}", status_code=204)
def _delete_suggested(name: str, day: str) -> None:
    service.dismiss_date(name, day)


@app.delete("/api/photos/{name:path}/files/{file}/text", status_code=204)
def _delete_text(name: str, file: str) -> None:
    """Only the suggestion, the note stays."""
    service.dismiss_text(name, file)


@app.delete("/api/photos/{name:path}/files/{file}", status_code=204)
def _delete_file(name: str, file: str, version: Annotated[str, Query(pattern=r"^\d+$")]) -> None:
    service.delete_file(name, file, version)


def _path(file: str) -> Path:
    path = service.library.file(file)
    if not path:
        raise HTTPException(404)
    return path


@app.get("/api/files/{file:path}/preview.jpg")
def _get_preview(file: str, size: int = SMALL, turn: Literal[0, 90, 180, 270] = 0) -> Response:
    """Answers at once. If there is no preview yet, an event tells when to ask again. ``turn`` is
    for the files of cameras, which are never turned themselves."""
    if size not in (SMALL, LARGE):
        raise HTTPException(404)
    path = service.library.folder / file
    data = service.previews.get(path if service.previews.is_shown(path) else _path(file), size)
    if data is None:
        # Nothing is wrong, so this is no error, but without a picture the browser takes it for one.
        return Response(status_code=202, headers={"Cache-Control": "no-store"})
    data = images.turned_jpeg(data, turn) if turn else data
    return Response(data, media_type="image/jpeg", headers=FOREVER)


@app.patch("/api/pending/{capture}", status_code=204)
def _patch_pending(capture: str, body: WaitingPhotoBody) -> None:
    """Texts for the photo of a scan before it has a name."""
    service.describe_scan(
        capture, body.folder, body.note, body.taken, body.tags, body.was.model_dump()
    )


@app.get("/api/pending/{scan}/preview.jpg")
def _get_pending(scan: int, size: Literal["400", "2000"] = "400") -> Response:
    """A scan while it is not clear yet which photo it is."""
    path = service.pending_path(scan)
    if not service.previews.is_shown(path):
        raise HTTPException(404)
    data = service.previews.get(path, int(size))
    return Response(data, media_type="image/jpeg", headers=FOREVER)


@app.get("/api/drafts/{key}.jpg")
def _get_draft(key: str, photo: str, size: int = SMALL) -> Response:
    """What a master will look like that is still being calculated."""
    if size not in (SMALL, LARGE):
        raise HTTPException(404)
    try:
        pictures = service.draft(photo, key)
    except FileNotFoundError:
        raise HTTPException(404) from None
    if not pictures:
        return Response(status_code=202, headers={"Cache-Control": "no-store"})
    return Response(pictures[size], media_type="image/jpeg", headers=FOREVER)


@app.get("/api/files/{file:path}/full.jpg")
def _get_full(file: str) -> Response:
    with _full:  # whoever goes from photo to photo quickly would have many of them in the memory
        data = images.full_size(service.picture(_path(file)))
    return Response(data, media_type="image/jpeg", headers=FOREVER)


@app.get("/api/files/{file:path}")
def _get_file(file: str) -> Response:
    path = _path(file)
    if path.suffix.lower() == ".xmp":
        return PlainTextResponse(path.read_text(encoding="utf-8"))
    return FileResponse(path)


class PageFiles(StaticFiles):
    """The browser asks every time whether its files are still right, so that no old page is shown
    after an update."""

    def file_response(self, *args: object, **options: object) -> Response:
        response = super().file_response(*args, **options)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", PageFiles(directory=WEB, html=True))


def quieten(record: logging.LogRecord) -> bool:
    """What is asked again and again is only worth a debug line."""
    _, method, path, _, status = record.args
    if method == "GET" and path.partition("?")[0] in (LIVE, HEALTH) and status == 200:
        record.levelno, record.levelname = logging.DEBUG, "DEBUG"
    return logging.getLogger(record.name).isEnabledFor(record.levelno)


def main() -> None:
    workers.be_modest()
    start_log()
    logging.getLogger("watchfiles").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").addFilter(quieten)
    # Downloads and windows that are still open get one second when the app ends.
    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=health.PORT,
        log_config=None,  # the same format as all other messages
        log_level=LOG_LEVEL.lower(),
        timeout_graceful_shutdown=1,
    )
