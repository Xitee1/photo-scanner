# Photo Scanner

![AI-generated](https://img.shields.io/badge/code-AI--generated-blueviolet)

> [!NOTE]
> **AI-generated:** The code, tests and documentation of this project were created with AI.
>
> This project is not maintained, unless I still use it myself.

A small web app for digitising paper photos with an **Epson Perfection V330** (or V33) on Linux.
Place a photo, press the button on the scanner, place the next one. The app finds the photo,
scans it in high quality, straightens it, cuts it out and turns it the right way up.

![Overview](docs/overview.png)

## Features

- **Finds photos by itself.** Two photos next to each other are scanned in one pass and saved
  separately.
- **16 bit per colour, up to 4800 dpi.** The driver from Epson runs inside the container.
- **Any number of scans per photo, in any rotation.** They are aligned and combined into one
  master. This lowers the noise and removes dust and scratches that only some scans show.
- **Masters are finished pictures**: cropped to the picture without the paper border,
  straightened and upright. The scans stay next to them, turned upright in steps of 90 degrees,
  which loses nothing.
- **Recognises photos**: place a photo again, turned, and the scan is added to it. A new photo
  starts a new entry. Scans can also be split off and photos combined by hand.
- **Notes**: write a text for a photo, or scan its back or a slip of paper that belongs to it,
  with separate settings. Immich and other programs read the text as the description.
- **Live view**: see on the glass what the scanner is reading, and stop it if something is wrong.
- **The folder is the library.** The app always shows what is in the folder, there is no
  database.
- **Buttons on the scanner** assign the photo automatically, add a scan to the last photo or scan a
  note. You can change what each button does.
- **Corrections**: evens out the light and removes the streaks that dirt on the calibration strip
  causes. "Set up scanner" measures both with a white sheet.
- Everything runs locally, no photo leaves your computer.

![A photo with three scans](docs/photo.png)

## Requirements

- Epson Perfection V330 Photo or V33 (USB ID `04b8:0142`)
- Linux on x86-64, because Epson offers its plugin only for this architecture
- Docker with Compose

## Setup

Create a `compose.yaml`:

```yaml
services:
  photo-scanner:
    image: ghcr.io/xitee1/photo-scanner:latest
    container_name: photo-scanner
    restart: unless-stopped
    ports:
      - "127.0.0.1:8330:8330" # only this computer, there is no login
    environment:
      PUID: 1000 # owner of the files
      PGID: 1000
      TZ: Europe/Berlin
      PHOTOS_LABEL: ~/Pictures # shown in the app
    volumes:
      - ~/Pictures:/photos
      - ./config:/config
      - /dev/bus/usb:/dev/bus/usb
    device_cgroup_rules:
      - "c 189:* rmw"
```

Replace `~/Pictures` with the folder for your photos and start it:

```sh
docker compose up -d
```

Then open <http://localhost:8330>.

On the first start, the app downloads the scanner plugin and the firmware from Epson, because
Epson does not allow others to distribute them. By using the app you accept Epson's licence, which
is then in `config/epson/COPYING.EPSON.en.txt`.

## Files

| File | Content |
|---|---|
| `foto-0004.tif` | Master, combined from all scans |
| `foto-0004-1.tif`, `foto-0004-2.tif` | Scans with the paper border and a small margin |
| `foto-0004-note-1.tif` | Scanned note |
| `foto-0004.tif.xmp` | Your note, rotation, crop and details of every scan |

All images are saved without loss. The scans hold the values of the sensor with an sRGB tone
curve, nothing else is changed. Deleting something in the app deletes the files.

The XMP file belongs next to the master, also when you copy photos into an external library of
Immich. Entries that other programs add to it are kept.

## Good to know

- **Resolution**: 2400 × 1200 dpi is the default. Only the direction in which the carriage moves
  costs time, so it is scanned with 1200 dpi. Old prints rarely hold more detail than about
  1000 dpi.
- **Speed**: a 10 × 7 cm photo takes about 80 seconds. Lay photos with their short side along the
  scanner, and two small ones next to each other.
- **Keep the hatched area clear**, that is where your scanner has streaks. You mark it when you set
  up the scanner.
- **Recognising photos** compares a scan with the photos of the last two scans. Two prints of the
  same picture count as the same photo.
- **Stopping** can take up to 20 seconds, because the driver does not listen while the carriage
  gets ready.
- **Orientation** comes from a neural network and is not always right. The app marks photos it is
  not sure about.
- **Colours** are not calibrated. The app was made for black-and-white prints.

## Development

```sh
uv sync
uv run pytest
uv run ruff check
docker build -t photo-scanner .
```

The tests draw their own photos and need no scanner.

## Licence and credits

This project is released under the [GPL-3.0](LICENSE). It builds on:

- [iscan](https://support.epson.net/linux/en/iscan_c.html), Epson's driver (GPL). `docker/epkowa.patch`
  contains fixes from the [AUR package](https://aur.archlinux.org/packages/iscan) and from
  [hean01/iscan](https://github.com/hean01/iscan), and makes all buttons work.
- [deep-image-orientation-detection](https://github.com/duartebarbosadev/deep-image-orientation-detection)
  (MIT)
- [Material Icons](https://github.com/google/material-design-icons) (Apache 2.0)

This is an independent hobby project. It is not affiliated with or endorsed by Epson. Epson's
plugin and firmware are proprietary and not part of this repository or its images.
