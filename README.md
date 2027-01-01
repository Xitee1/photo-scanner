# Photo Scanner

![AI-generated](https://img.shields.io/badge/code-AI--generated-blueviolet)

> [!NOTE]
> **AI-generated:** The code, tests and documentation of this project were created with AI.
>
> This project is not maintained, unless I still use it myself.

A small web app for digitising paper photos with a **flatbed scanner** on Linux, whatever its
brand. Place a photo, press the button on the scanner, place the next one. The app finds the
photo, scans it in high quality, straightens it, cuts it out and turns it the right way up.

![Overview](docs/overview.png)

## Features

- **Finds photos by itself.** After the preview the scanner reads the area around all the
  selected photos in one pass, including gaps. The app saves each photo separately, from
  top to bottom and from left to right at the same height.
- **Works with the flatbed scanners that [SANE](http://www.sane-project.org/) supports.** The
  drivers run inside the container. The app offers what your scanner can do, for example 16 bit
  per colour, and greys out the rest.
- **Network scanners** that support eSCL (AirScan) or WSD. The app finds them, or you enter their
  address.
- **Imports pictures from a camera**, for photos that are too large for the glass or fixed in an
  album. Drag CR2, JPG, PNG or TIFF files into the window or choose them. The app finds the photo on
  the table, straightens it also if the camera was tilted, and treats it like a scan from there. The
  file of the camera is never changed.
- **Freshen up** faded, too dark or colour-cast photos, adjustable for one photo or several at once,
  with a pipette for what was white or grey. The scans stay as they are. This, turning and cropping
  are seen at once, while the app still calculates the master.
- **Any number of scans per photo, in any rotation.** They are aligned and combined into one
  master. This lowers the noise and removes dust and scratches that only some scans show.
- **Masters are finished pictures**: cropped to the picture without the paper border, also if it is
  wider at one side, straightened and upright. The scans stay next to them, turned upright in steps
  of 90 degrees, which loses nothing.
- **Recognises photos**: place a photo again, turned, and the scan is added to it. A new photo
  starts a new entry, also if you wanted to add it to another one by mistake. By hand, you can split
  off scans, separate a scan that shows several photos, and combine photos. If the app sees only one
  photo in such a scan, you draw the line between them. The separated photos are seen at once, and you
  can describe them while the app still cuts their files out of the raw scan.
- **Notices what is scanned already**: photos that lie on the glass as they did before are left out,
  and if there is nothing else, the app asks first.
- **Marks photos to check**, for example if one lay over the edge of the glass and is cut off, or if
  snow or a white sky looks like the album page under it. Then more is kept rather than less.
- **Detects crops again** from the raw scans, for one photo or several at once. Photos that you have
  cropped yourself stay as they are. Without this a crop stays the same, whatever else you change.
- **Delete raw scans** of many finished photos at once to save space. Files of a camera are only
  deleted if you choose them one by one. Masters, notes and entries stay, and photos that you mark
  keep their scans.
- **Notes and dates**: write a text for a photo, or scan its back or a slip of paper that belongs to
  it, with separate settings. Enter when it was taken or choose it in a calendar, as a day, a month,
  a year or a period like `1960–1965`, `1970s` or `summer 1974`. Immich and other programs read the
  text as the description and sort the photo by its date. All this is possible while the app still
  processes a new photo.
- **Reads the back**: the date that the photo lab has stamped on it is entered by itself, anything
  less certain is suggested. A text that is easy to read is suggested as the note.
- **Move a scanned note** to another photo, for example after you have separated two photos. The date
  that was read on it goes along.
- **Folders for albums**: open a folder or make a new one, and new scans go there. In every folder the
  photos begin with number 1. Selected photos can be moved to another folder. Folders can be renamed,
  and deleted if they are empty.
- **Tags**: Immich and digiKam read them as well. Those of all folders are suggested while you type.
  Date, tags and notes can be added to several photos at once.
- **Tick off photos** that you are done with, one or several at once, also with the key `E`. Only you
  set and remove this mark.
- **Search** over names, notes, tags and dates in the open folder. Filters show the photos that still
  lack a date or tags, that are not freshened up or not done, or that have something to check.
- **Sorting** by the last scan, the date taken or the name, in both directions. A photo stays in its
  place if it gets another scan.
- **Download as JPG**: up to 3000 pixels wide or high for sending, several photos in one ZIP file.
- **Zoom**: check every pixel with the mouse wheel, by pinching or with a double click.
- **Live view**: see on the glass what the scanner is reading, also enlarged, and stop it if
  something is wrong. If a photo lies over the edge of the glass or two lie too close together, the
  app asks before it scans them.
- **Sound**: a short tone tells when you can place the next photo, another one that a scan has
  failed. You can turn it off.
- **The folders are the library.** The app always shows what is in them, there is no database.
- **Buttons on the scanner** assign the photo automatically, add a scan to the last photo or scan a
  note, if SANE can read them. You can change what each button does.
- **Corrections**: evens out the light and removes the streaks that dirt on the calibration strip
  causes. "Set up scanner" measures both with a white sheet. "Set up camera" does the same with a
  white A4 sheet: it tells the size of the photos, how the light falls and which colour the lamp has.
- Everything runs locally, no photo leaves your computer.

![A photo with three scans](docs/photo.png)

## Requirements

- For scanning, a flatbed scanner that
  [SANE lists](http://www.sane-project.org/sane-supported-devices.html), an Epson Perfection V330
  Photo or V33, or a network scanner with eSCL (AirScan) or WSD
- Linux on x86-64
- Docker with Compose

Only the V330 is tested on real hardware. Everything else is tested only with the virtual scanner
of SANE and with simulated network scanners.

## Setup

Create a `compose.yaml`:

```yaml
services:
  photo-scanner:
    image: ghcr.io/xitee1/photo-scanner:latest
    container_name: photo-scanner
    restart: unless-stopped
    # Only for the search for network scanners, which cannot leave Docker's own network. Without
    # it, replace this line and HOST with ports: ["127.0.0.1:8330:8330"] and add network scanners
    # by their address.
    network_mode: host
    environment:
      HOST: 127.0.0.1 # only this computer, there is no login
      PUID: 1000 # owner of the files
      PGID: 1000
      TZ: Europe/Berlin
      PHOTOS_LABEL: ~/Pictures/Photo-Scans # shown in the app
    volumes:
      - ~/Pictures/Photo-Scans:/photos:rslave # sees a network drive that is mounted later
      - ./config:/config
      - /dev/bus/usb:/dev/bus/usb
    device_cgroup_rules:
      - "c 189:* rmw"
```

Replace `~/Pictures/Photo-Scans` with the folder for your scans and start it. The app shows every
picture in this folder, so give it one of its own:

```sh
docker compose up -d
```

Then open <http://localhost:8330>.

The folder can be a network drive over SSHFS, SMB or NFS. If it is not mounted, the app takes no
scans, so none of them end up on the computer. At the first start it asks once if an empty folder is
the right one. With `:rslave` it goes on by itself as soon as the drive is there. Without it, the app
has to be restarted then.

SSHFS needs two options: `allow_other`, because Docker cannot use the folder otherwise, and
`reconnect`, so the drive comes back by itself after the connection was lost.

Other web pages cannot use the app or read from it. It answers under every IP address, under names
of a home network like `laptop` or `scanner.lan`, and under any name behind a proxy with HTTPS. Only
for a public name without HTTPS, set `ALLOWED_HOSTS: scan.example.com`.

If a V330 or V33 is connected, the app downloads its plugin and firmware from Epson, because Epson
does not allow others to distribute them. By using the app with these scanners you accept Epson's
licence, which is then in `config/epson/COPYING.EPSON.en.txt`. To archive them for yourself, keep
the folder `config/epson` or download
[the package from Epson](https://download2.ebz.epson.net/iscan/plugin/perfection-v330/rpm/x64/iscan-perfection-v330-bundle-2.30.4.x64.rpm.tar.gz).
A copied folder works without a download.

To use a network scanner, choose "Add network scanner" above the picture of the glass. The app
searches the network only while this dialog is open. Without `network_mode: host` it finds nothing,
but you can still enter the address of the scanner.

## Importing from a camera

1. Put the photo on a table or leave it in the album, and photograph it from above. All four edges
   have to be visible. Raw files (CR2) are the best, they have 14 bits per colour and nothing is
   sharpened.
2. Click the button beside "Scan" or drag the files into the window. While you drag, you see what they become:

   | Dropped on | They become |
   |---|---|
   | the overview | new photos in the open folder |
   | a folder | new photos in this folder |
   | an open photo | further scans of it |
   | "Scan note", or if "Note" is chosen | notes for the photo |

   Several photos in one picture become several photos, also small ones like for a passport. If
   there may be another one whose edges are not clear, the app marks the photo to check. Its scan shows
   both then, so they can be separated. Of a picture for an open photo, the app takes the one that fits.
   If the drive with the photos goes away meanwhile, the pictures are kept on this computer and
   imported as soon as it is back. Files that could not be taken are named and can be sent again.
3. For the real size and even light, photograph a blank white A4 sheet first and import it with the
   camera symbol at the top left. It has to be seen as a whole and stand out from the table. This holds
   for pictures of the same camera, focal length and file type, as long as the camera and the lamp
   stay where they are. Photograph the sheet again if you move them, or turn it off there.

Without the sheet everything works as well, but nobody knows how large the photo is. So its size is not
shown, and the master has no resolution.

The app develops raw files with [LibRaw](https://www.libraw.org/): linear, 16 bit, with the white
balance and the colours of the camera, without another brightness, sharpening or noise reduction. The day
on which you took the picture is not the date of the photo, so the app does not use it. The master has
nothing from the camera, neither the day nor the place, the serial number or the lens. They stay in the
file of the camera.

## Files

| File | Content |
|---|---|
| `foto-0004.tif` | Master, combined from all scans |
| `foto-0004-1.tif`, `foto-0004-2.tif` | Scans with the paper border and a small margin |
| `foto-0004-3.cr2` | Picture from a camera, exactly the file that you have imported |
| `foto-0004-note-1.tif` | Scanned note, or the file from the camera |
| `foto-0004.tif.xmp` | Your note, date, tags, mark, rotation, crop and details of every scan |

All images are saved without loss. The scans hold what the scanner delivers as sRGB, nothing else is
changed. For a file from a camera the XMP file says where the photo is in it and how it is turned. If
there are several photos in one picture, each has a copy of the file.

Deleting something in the app moves the files to the hidden folder `.trash` next to them. The trash
of the open folder shows them for 7 days, so you can restore them or delete them forever. What the app
replaces goes there as well. The trash has one entry per day for these earlier versions, and restoring
puts them into a folder of their own. Only three things are replaced at once: a master that the app can
make again from its scans, a scan that it has turned, after it has read both files again and every
pixel is the same, and an XMP file in which nobody but the app has entered anything.

The XMP file belongs next to the master, also when you copy photos somewhere else. Entries that other
programs add to it are kept.

## Immich

[Immich](https://immich.app) shows the masters if you add the folder with your photos as an
[external library](https://docs.immich.app/features/libraries). Checked with Immich 4.0.1:

1. Add these exclusion patterns to the library. They leave out all scans and notes, also those of
   renamed photos. Immich skips hidden files and the folder `.trash` by itself.

   ```
   **/*-[1-9].{tif,tiff,png,jpg,jpeg,cr2}
   **/*-[1-9][0-9].{tif,tiff,png,jpg,jpeg,cr2}
   ```

   A photo whose own name ends like that is left out as well, for example `Garden-2`.
2. If you change a date, a note or tags later, the app gives the master the present time. So Immich
   reads the XMP file again when it scans the library the next time.
3. Immich takes photos for new ones after you have moved them to another folder or renamed their
   folder. They are missing from their albums there then.
4. Changes by other programs to an XMP file alone are not noticed. Click "Sync" for "Sidecar
   metadata" under Administration → Job Queues then.

## Good to know

- **Resolution**: 2400 × 1200 dpi is the default, or the closest that your scanner can do. Only the
  direction in which the carriage moves costs time, so it is scanned with 1200 dpi. Old prints
  rarely hold more detail than about 1000 dpi.
- **Speed**: a 10 × 7 cm photo takes about 80 seconds with the V330. With other scanners the app
  shows the time after the first scan. Lay photos side by side where possible to shorten the
  distance the carriage travels.
- **Temporary space**: the app checks the free space in `/var/tmp` in the container before
  scanning. A full V330 bed at 2400 × 1200 dpi in 16-bit colour needs about 1.7 GB for the
  raw scan, in addition to the files for the individual photos.
- **Several scanners**: choose one above the picture of the glass. Each keeps its own settings.
  Document feeders and film units are not supported.
- **Network scanners** that are off stay in the list and can be used as soon as they answer.
- **Previews** are kept in `config/previews`, up to 2 GB. You can delete them at any time.
- **Copies of the last raw scans** are kept in `config/raws`, up to 20 GB, because nearly everything is
  calculated from them and a network drive is slow. The files in your folder stay the originals, a
  copy is only used if it belongs to exactly this file. Those of photos that are ticked off go first,
  and 10 GB of the disk stay free.
- **Small pictures for freshening up** are kept in `config/freshen`, about 10 MB for every photo that
  is not ticked off. The app makes them by itself while nothing else is to be done. 3 GB of the disk
  stay free.
- **Keep hatched areas clear**, that is where your scanner has streaks. You mark them when you set
  up the scanner.
- **Recognising photos** compares a scan with the photos of the last two scans in the same folder. Two
  prints of the same picture count as the same photo.
- **Dates**: other programs get the first day of a month, year or period, at 12:00.
- **Sound** needs one click on the page after it was opened, browsers demand that.
- **V330**: the scanner has hung in a few scans and had to be switched off and on. The reason is not
  known. If the scanner stops answering after the driver sends a table, the app tries to get it
  back and retries the failed scan once. If the main scan failed, this covers all selected photos
  without another preview. If the scanner still does not answer, the app tells you. 600 dpi,
  where this happened first, is not offered for now.
- **Stopping** can take longer on the V330 while the carriage gets ready or the driver waits
  for the scanner to answer. Stopping cancels a pending repeat.
- **Orientation** comes from a neural network and is not always right. The app marks photos it is
  not sure about.
- **Colours**: the app uses the colour correction that the scanner's driver provides. It is not
  calibrated with a colour target.

## Development

```sh
uv sync
uv run ruff check
uv run ruff format --check
uv run pytest
docker build -t photo-scanner .
```

The tests draw their own photos and need no scanner. Some are skipped if something is missing on
your computer, for example Chromium. These commands run all of them, in the image and without a
network:

```sh
docker build -t photo-scanner-test -f docker/test.Dockerfile docker
docker run --rm --network none --dns 127.0.0.1 -v "$PWD:/tests:ro" photo-scanner-test
```

One test fails if the app or a package that it uses asks for any address outside, apart from the
download from Epson and network scanners.

GitHub runs both Ruff checks before building the image. Four jobs then run the tests in
parallel with the same images. To run just one group locally, add `-e TEST_GROUP=1` before
`photo-scanner-test` in the last command (groups 1 to 4). New test files join group 4
automatically. The split in `tests/conftest.py` is based on the test durations in the job logs.

If at most three tests of a group fail, `tests/run.py` runs them once more, one after the other. If
they pass then, the group passes, and the run on GitHub shows a warning with their names.

Push to `test` for a trial run without publishing. Push to `release` to publish: after all four
groups pass, the workflow moves `main` to that commit and publishes the image from that run as
`latest` and `commit-<short SHA>`. The run fails if `main` has commits that `release` lacks. A push
to `main` runs the same tests and publishes as well.

To run the app with the virtual scanner of SANE, set
`SANE_CONFIG_DIR=/usr/share/photo-scanner/test-scanner`.

## Licence and credits

This project is released under the [GPL-3.0](LICENSE). It builds on:

- [SANE](http://www.sane-project.org/) (GPL) and
  [sane-airscan](https://github.com/alexpevzner/sane-airscan) (GPL with an exception)
- [iscan](https://support.epson.net/linux/en/iscan_c.html), Epson's driver (GPL). `docker/epkowa.patch`
  contains fixes from the [AUR package](https://aur.archlinux.org/packages/iscan) and from
  [hean01/iscan](https://github.com/hean01/iscan), makes all buttons work and adjusts USB
  transfers for the V330.
- [deep-image-orientation-detection](https://github.com/duartebarbosadev/deep-image-orientation-detection)
  (MIT)
- Text models from [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), used in the same way as in
  [RapidOCR](https://github.com/RapidAI/RapidOCR) (both Apache 2.0)
- [LibRaw](https://www.libraw.org/) (LGPL 2.1 or CDDL 1.0) through
  [rawpy](https://github.com/letmaik/rawpy) (MIT)
- [Material Icons](https://github.com/google/material-design-icons) (Apache 2.0)

This is an independent hobby project. It is not affiliated with or endorsed by Epson. Epson's
plugin and firmware are proprietary and not part of this repository or its images.
