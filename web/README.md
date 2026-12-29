# SegmentEveryForam in the browser

SEF's detection, review and measurements running in the visitor's browser with
ONNX Runtime Web: no install, no GPU server, and images never leave the computer.

**Stage 1 (this version):** detection (U-Net, then SAM 2.1 Tiny on each box, the
pile rule and SEF's other mask rules), review (inspect, zoom, remove by click or
by number, remove edge specimens, add a specimen with a box, undo), scale-bar
detection and marking, and `foram_data.csv` in the desktop app's format.
Stage 2: split, merge, brush, class tags and the full ZIP export. Stage 3:
hosting (page on GitHub Pages, models on Hugging Face), model caching, a
background worker.

## Use it

Open `index.html` in Chrome or Edge (it is one self-contained file) and pick the
three models: `unet.onnx` from `browser/convert_unet_onnx.py`, and
`sam_encoder.onnx` and `sam_decoder.onnx` from `browser/browser_test_sam.py`.

## Build and test

`python web/build.py` inlines `src/*.mjs` into `index.html`. The modules follow
SEF's Python and are tested against it (`tests/`; `ref_measure.py` writes the
reference data from SEF):

| Module | Follows | Check |
|---|---|---|
| `sef_core.mjs` | `predict_image`, `predict_with_box_prompts`, `remove_nested_polygons` | example 3: same 36 boxes, U-Net probabilities within 3e-6, SAM input within 1e-6; pile rule identical on test masks; on the author's laptop the same outlines as the desktop app to the pixel |
| `sef_measure.mjs` | rasterio outlines, `Grain.measure`, `get_foram_morphometrics`, `touches_edge` | examples 1-3 (55 specimens): every measurement within 2e-12 |
| `sef_scalebar.mjs` | `find_scale_bars`, `snap_to_scale_bar` | six images, identical candidates |
| `index.html` | the web app | example 3's desktop outlines give the desktop app's `foram_data.csv` (same columns and rows, values within 2e-12) |

Differences from the desktop app: "Add a specimen with a box" uses the best of
SAM's three masks, as detection does (the desktop tool asks for one mask), and
browsers open PNG and JPEG but not TIFF.
