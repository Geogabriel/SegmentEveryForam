# SegmentEveryForam in the browser

SEF's detection, review and measurements running in the visitor's browser with
ONNX Runtime Web: no install, no GPU server, and images never leave the computer.

**Stage 1:** detection (U-Net, then SAM 2.1 Tiny on each box, the pile rule and
SEF's other mask rules), review (inspect, zoom, remove by click or by number,
remove edge specimens, add a specimen with a box, undo), scale-bar detection and
marking, and `foram_data.csv` in the desktop app's format.
**Stage 2:** merge two masks, split touching specimens, fix a
mask with a brush (green adds, red cuts), class tags (a `class` column and
per-class summary rows), remove specimens below a minimum size, the on-page
summary table and size histogram (for all specimens or one class, the selected
specimen marked), "Add a missed specimen" with one click (SAM point prompt),
filter by measurement (outside the range outlined in red, then removed),
"Compare with original" (a before/after slider on the view, at any zoom), and the desktop
app's whole ZIP: `foram_data.csv`, `foram_summary.csv`, the 16-bit label mask,
specimen crops and masks with `manifest.csv`, `labelled_specimens.png`,
`size_distribution.png`, `segmentation_steps.png` (after a detection) and
`processing_log.json`.
**Stage 3 (this version, live at <https://geogabriel.github.io/SegmentEveryForam/>):** the models come from the Hugging Face repository
`Geogabriel/SegmentEveryForam-onnx` (pinned in `models.json` by revision, size
and SHA-256) and are kept in the browser's Cache Storage after the first visit;
picking the files from the computer still works. All model work runs in a
background worker (`sef_worker.mjs`), so the page stays responsive. `build.py`
also writes `site/`, the version for GitHub Pages, which adds
[coi-serviceworker](https://github.com/gzuidhof/coi-serviceworker) (MIT,
`vendor/`) so the page is cross-origin isolated and the processor path uses
every core. On the author's laptop (Chrome 159), example 2 took 8.3 s on WebGPU
and 19.1 s on WebAssembly with 8 threads (60 s with one).

## Use it

Open <https://geogabriel.github.io/SegmentEveryForam/> in Chrome or Edge. Or
open `index.html` from this folder (one self-contained file); it downloads the
same models, or pick the three files under "Use model files from this computer".

## Make the models

The ONNX files are too big for git (the SAM encoder is over GitHub's 100 MB
limit); they are on Hugging Face at
[Geogabriel/SegmentEveryForam-onnx](https://huggingface.co/Geogabriel/SegmentEveryForam-onnx),
and these scripts make and check them:

| Model | Script | Check |
|---|---|---|
| `unet.onnx` | `python web/convert/convert_unet_onnx.py best_val_loss.keras forams_example_3.jpg unet.onnx` (TensorFlow backend) | on example 3's 187 tiles no pixel changes class; largest probability difference 3.7e-6 |
| `sam_encoder.onnx`, `sam_decoder.onnx` | `python web/convert/export_sam_onnx.py` (in the SEF environment, with the desktop app's SAM 2.1 Tiny weights; writes to `browser_test/`) | on example 3 the same mask as PyTorch for all 36 boxes, 0 pixels different. The graphs are simplified with onnxslim, since ONNX Runtime Web refuses the unsimplified encoder |

After uploading new models, put the new revision, sizes and SHA-256 in
`models.json` and rebuild; the page refuses files that do not match.

## Publish

`python web/build.py` also writes `web/site/` (ignored by git). Copy its files to
the `gh-pages` branch, which GitHub Pages serves.

## Build and test

`python web/build.py` inlines `src/*.mjs` into `index.html`. The modules follow
SEF's Python and are tested against it (`tests/`; `ref_measure.py` writes the
reference data from SEF):

| Module | Follows | Check |
|---|---|---|
| `sef_core.mjs` | `predict_image`, `predict_with_box_prompts`, `remove_nested_polygons` | example 3: same 36 boxes, U-Net probabilities within 3e-6, SAM input within 1e-6; pile rule identical on test masks; on the author's laptop the same outlines as the desktop app to the pixel |
| `sef_measure.mjs` | rasterio outlines, `Grain.measure`, `get_foram_morphometrics`, `touches_edge` | examples 1-3 (55 specimens): every measurement within 2e-12 |
| `sef_scalebar.mjs` | `find_scale_bars`, `snap_to_scale_bar` | six images, identical candidates |
| `sef_edit.mjs` | `split_mask`, `merge_polygons`, `apply_fix` | split: the same decision as Python in six cases (two, three and unequal touching disks split; a disk, a disk with a bump and a real shell not); merge: the same decision at 0, 4, 12 and 40 px gaps, areas within 1.5 %; brush cuts, adds, drops crumbs under 5 % |
| `sef_export.mjs` | `summarize_foram_morphometrics`, `save_label_png`, `export_specimens`, `plot_size_distribution`'s bins | summary of example 3, untagged and with four classes: every value within 4e-16; label mask identical to the desktop's `labels.png`; all 30 crops and masks identical to `export_specimens`; histogram bins identical to numpy's |
| `sef_worker.mjs`, stage 3 | (the page's own model handling) | headless Chrome: first visit downloads the three files once, a second visit makes no requests; the page never froze for more than 0.15 s during a one-minute processor-only detection (before: the whole minute); under the service worker the page is isolated and ONNX Runtime used both cores of the test machine (detection 60 s → 46 s) |
| TIFF reading (`readTiff` in `app.mjs`, `vendor/`) | `keras.utils.load_img` (Pillow) | 16 kinds of TIFF from example 3 (`tests/make_tiffs.py`, `tests/drive_tiff.mjs`): 13 give exactly the desktop's pixels (uncompressed, LZW from three writers with and without predictor, Deflate, PackBits, tiled, big-endian, greyscale, palette, RGBA, multi-page); the two 16-bit files give the file's pixels (high byte), where Pillow clips every value over 255 to white; JPEG-compressed TIFF is refused with a message |
| `index.html` | the web app | example 3's desktop outlines give the desktop app's `foram_data.csv` (same columns and rows, values within 2e-12); the on-page summary (all specimens, and one class) identical to the desktop's `summary_table`; in headless Chrome every stage 2 tool runs without errors and both ZIPs (unedited and edited, tagged) open, with the checks above holding for the files inside |

Differences from the desktop app: "Add a specimen with a box" uses the best of
SAM's three masks, as detection does (the desktop tool asks for one mask), and
TIFF files are read with [UTIF](https://github.com/photopea/UTIF.js) (MIT) and pako's inflate (MIT and Zlib), in `vendor/`, with SEF's own LZW decoder in `vendor/utif_patches.js`; JPEG-compressed TIFF is refused with a message. The browser keeps each mask as pixels,
where the desktop app keeps a simplified polygon, so masks made by split, merge
or the brush differ slightly from the desktop's (merged masks about 1 % smaller
in area; split pieces 0.98-1.00 IoU since PR #77 fixed a half-pixel shift in the
desktop's edits); unedited masks are identical. "Add a missed specimen" keeps SAM's mask as pixels,
where the desktop traces a sub-pixel contour through it, so its outline sits
about half a pixel further out. The processing log names the browser build and
ONNX Runtime Web in place of Python package versions.
