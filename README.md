# Kitsune Laser

A LightBurn-style controller for GRBL diode lasers, with a much stronger camera system, a
built-in machine library, and a browser-style dark UI. Python + Qt (PySide6) + OpenCV.

Built around a FoxAlien machine with the 80 W (20 W optical) module, and it works with any
GRBL 1.1 laser.

> **Safety first.** This software fires a Class 4 laser. Never leave a running job,
> wear eye protection rated for your laser's wavelength (blue diodes are 445–455 nm),
> keep a fire extinguisher nearby, and test new settings on scrap. **Stop** sends a GRBL soft
> reset, which halts motion and the laser immediately.

---

## Download (Windows)

Grab **`KitsuneLaser-<version>-windows.exe`** from the
[Releases page](https://github.com/tylersword12/kitsune-laser/releases/latest) and run it, with no Python needed.
Windows SmartScreen may warn that the app is unrecognised because it isn't code-signed: choose
**More info → Run anyway**. If anything goes wrong, details are written to `%USERPROFILE%\.kitsune\crash.log`.

## Run from source

**Windows:** double-click `run_windows.bat` (the first run creates a virtual environment and installs everything).
**macOS / Linux:** `./run_mac_linux.sh`

Or with pip:

```bash
python -m venv .venv
.venv/bin/pip install -e .          # Windows: .venv\Scripts\pip install -e .
kitsune                             # or: python -m kitsune [project.kit]
```

No laser attached? Pick **SIMULATOR** as the port. It's a fake GRBL with real `$$` settings,
so you can try every feature, including auto-detect and the settings editor.

Run the tests: `python -m pytest tests`

### Building the Windows exe

Pushing a tag (for example `1.0`) or publishing a GitHub release runs `.github/workflows/release-windows.yml`.
It runs the tests, builds a single-file exe with PyInstaller, starts that exe in `--selftest` mode,
and attaches it to the release. To build locally on Windows:
`pip install -r requirements.txt pyinstaller` then `pyinstaller packaging/kitsune.spec`.

## First-time setup

1. **Machine ▸ Machine library…** Pick your brand, model and laser head. Bed size, origin,
   S max and speed are filled in for you.
2. **Connect.** With *Auto-import settings on connect* on (the default), Kitsune reads `$$` and `$I`
   and applies the machine's real bed size (`$130/$131`), S max (`$30`) and max rate (`$110/$111`).
   It also warns you if laser mode (`$32`) is off or the controller reports in inches.
3. Right-click the canvas and choose **Move laser here** to confirm the coordinates line up.

## Machine library

The library has **33 machines and 29 laser heads**, each with a link to its spec source (`kitsune/data/machines.json`).

**FoxAlien, the full lineup:** LE-4040, LE-4040 Pro, Reizer, Reizer Pro 40W, Reizer Mega,
Masuter 4040, Masuter Pro (+4080), Masuter 3 (+4080), Masuter 3S (+8040), 4040-XE, XE-PRO (+8040),
XE-Ultra 8080, Vasto, Vasto XL, Vasto XXL, CL-6560, CL-4x4, WM3020 and 3018-SE V2.
Each one lists the heads it accepts:

| FoxAlien head | Optical output |
|---|---|
| 20W module | 5–5.5 W |
| 40W module V2 | 10 W |
| 80W module | 20 W |
| FA-OP10W / FA-OP20W (new) | 10 W / 20 W |

**10 popular GRBL lasers:** xTool D1 Pro (5/10/20/40 W), Ortur Laser Master 3 (10/20 W),
Creality Falcon2 (22/40/60 W), Creality Falcon A1 Pro, Sculpfun S30 Ultra (11/22/33 W),
Atomstack A40 Pro V2, TwoTrees TS2 (10/20/40 W), Longer Ray5 (5/10/20 W), Elegoo Phecda (10/20 W)
and Snapmaker Ray (20/40 W). Where a head changes the usable area (Ray5 20W, D1 Pro 40W,
LM3 20W, …) the library uses that head's area. xTool's enclosed and galvo machines (S1, M2, F-series)
use their own protocol rather than GRBL, so they're not included.

Auto-detect ranks the library against what your controller reports (bed size, vendor strings in `$I`,
max rate). To add your own machines, put entries in `~/.kitsune/machines_user.json` using the same format.

## Features

**Machine**
- GRBL 1.1 streaming (character counting) **from disk**, so huge rasters never load into RAM
- Live position, jog pad, click-to-move, home/unlock/origin, frame, pause/resume/stop, ETA
- Halts on any error mid-job
- **GRBL settings editor:** read, edit, write back (with confirmation), back up and restore
- **Rotary:** roller or chuck, with a mm-per-rotation calibration and a "test one rotation" button

**Design**
- Rectangle, ellipse, text, and SVG/DXF/PNG/JPG/BMP/TIFF import
- Move, scale, rotate, mirror; **undo/redo** for everything
- **Node editing:** drag nodes, double-click a segment to add one, Delete to remove
- **Booleans:** weld/union, subtract, intersect, exclude
- **Offset:** in, out or both, with round/miter/square corners and multiple copies
- Combine and break apart
- **Image trace:** bitmap to vectors, with Otsu or manual threshold, smoothing and speck removal

**Cut settings (30 colour layers)**
- Line mode: **kerf compensation** (sharp corners kept), **tabs/bridges**, inner shapes first
- Fill mode: **any angle**, **cross-hatch**, **fill shapes individually**, overscan, and rapids across empty gaps
- Image mode: Floyd–Steinberg, **Jarvis, Stucki, Atkinson, Sierra**, ordered, threshold, grayscale;
  gamma and negative
- **Material library:** about 30 starting-point presets for 5/10/20 W lasers, your own saved presets,
  search and import/export. It can scale speeds to your laser's power.
- **Material test generator:** speed × power grid with engraved labels; preview, frame, run or save

**Camera**
- Lens calibration with **ChArUco** boards (work even when part of the board is out of frame) or a checkerboard.
  Views are auto-captured, a coverage map shows what's missing, and bad views are rejected automatically.
- **Click-free bed alignment:** burns a mark grid plus an orientation bar and finds every mark on its own,
  with the camera mounted at any rotation. Clicking 4 corners also works, with clicks snapping to the
  mark centres.
- **Laser-pointer alignment:** the head visits each target and the camera finds the red dot, or the
  laser at very low power, so nothing needs burning
- Error reported per mark in mm. The camera's 3D position is recovered from the alignment.
- **Live** corrected overlay: undistortion, perspective and thickness correction in one precomputed remap
- **Material thickness compensation** (pinhole parallax model)
- Frame averaging for dim enclosures
- **Find parts on the bed:** compare against an empty-bed reference, then trace outlines or snap a design onto a part
- **Print & cut:** align a design to 2 or more registration marks, located by jogging the laser onto them
  or clicking them in the camera view. Optional scale correction for printer shrink.

Tested on a synthetic camera with real lens distortion: alignment around 0.1–0.2 mm RMS, and the
camera height recovered within 1%.

## Project layout

```
kitsune/
  machine/grbl.py        GRBL protocol, disk streaming, status, $$ capture (no Qt)
  machine/simulator.py   fake GRBL for development
  core/gcode.py          layers → G-code (line / fill / image), rotary, streaming
  core/geometry.py       booleans, offsets, kerf, tabs, grouping, trace, similarity fit
  core/machines.py       machine library, auto-detect, GRBL setting names
  core/materials.py      material presets
  core/importers.py      SVG, DXF, images
  camera/vision.py       capture, lens model, ChArUco, alignment, auto marks, dot finder, rectifier, detection
  data/machines.json     the machine library
  ui/                    Qt app: theme, canvas + node editor, panels, dialogs, undo history
tests/                   unit tests + synthetic-camera end-to-end tests
```

The `machine`, `core` and `camera` packages don't import Qt, so you can script them directly.

## Settings files

- `~/.kitsune/settings.json`: machine profile, port, jog, overlay, chosen machine
- `~/.kitsune/camera.json`: lens calibration and alignment (delete it to start over)
- `~/.kitsune/materials.json`: your material library
- `~/.kitsune/machines_user.json`: your own machine entries (optional)

## A note on specs and presets

Machine specs come from manufacturer pages (each entry links its source), and auto-detect replaces them
with what your controller actually reports. The built-in material presets are **starting points**, not
tested settings. Run a material test, then click **Mark as tested** or save your own.
