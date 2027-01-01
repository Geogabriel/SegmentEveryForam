# Changelog

All notable changes to SegmentEveryForam are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/).

SegmentEveryForam was created from
[Segmenteverygrain](https://github.com/zsylvester/segmenteverygrain) at commit
`1ab65cc` (2026-08-14, after Segmenteverygrain 0.5.0). For changes before that
point, see the
[Segmenteverygrain changelog](https://github.com/zsylvester/segmenteverygrain/blob/main/CHANGELOG.md).

## [Unreleased]

### Added

- The export ZIP includes `<image>_labels.png`, a 16-bit label mask of the
  whole image: 0 is background and each specimen's pixels carry its
  `foram_id`. With the original image it makes a training pair for
  fine-tuning. `segmenteveryforam.mask_io` writes and reads these masks.
- A browser version that runs in Chrome or Edge with nothing to install:
  <https://geogabriel.github.io/SegmentEveryForam/>. The models (U-Net and
  SAM 2.1 Tiny as ONNX, on Hugging Face at `Geogabriel/SegmentEveryForam-onnx`)
  run on the visitor's own computer, on the graphics card (WebGPU) or the CPU,
  and images are never uploaded. It has the app's review tools and exports,
  and opens PNG, JPEG and TIFF (not JPEG-compressed TIFF). Source, model
  scripts and tests are in `web/`.

### Fixed

- 16-bit greyscale images (such as a 12-bit camera image saved as a 16-bit
  TIFF) are scaled so that their brightest pixel becomes white. Before, every
  value above 255 was clipped to white, so most of the image could turn white
  and detection found little. 8-bit and colour images are unchanged.
- **Split touching specimens** and **Fix a mask** no longer move an edited
  specimen by half a pixel, so split pieces stay inside the original mask and
  the edited specimen's label mask and crop line up with the image.
  Measurements were not affected.

- Re-running an installer to update no longer stops with "couldn't find
  remote ref" when the installed copy followed a branch that has since been
  deleted. The update fetches the chosen branch (`SEF_BRANCH`, default
  `main`) and moves the installed copy to it.

## [0.6.0] - 2026-12-14

### Added

- One-click installers: `installer/install_SEF.bat` (Windows, double-click)
  and `installer/install_SEF.sh` (macOS and Linux). Without administrator
  rights or an existing Python, they install micromamba, a private Python
  3.10 environment with git, and SEF (cloned from GitHub), then run
  `tools/install_app.py`: PyTorch (the CUDA build when `nvidia-smi` finds an
  NVIDIA GPU, the CPU build otherwise, the standard build on macOS;
  `SEF_TORCH_INDEX` overrides it), the app's packages without TensorFlow
  (only the training functions use it), SAM 2, SEF, the model checkpoints,
  and the desktop shortcut. Running an installer again continues an
  interrupted installation or updates SEF. The shortcut maker sets the DLL
  folders of a Conda-style environment that has no conda to activate it.
- Desktop launcher. `desktop_app.py` starts the browser app on this computer
  (GPU or CPU) and opens it in its own window with pywebview, or in the web
  browser without it; closing the window stops the app. Export saves to the
  Downloads folder, external links open in the browser, the light/dark
  choice is kept, Gradio's usage statistics are off, and a log is written
  to `~/.cache/segmenteveryforam/desktop_app.log`. While the window is open,
  the models load and warm up in the background, so the first segmentation
  takes about as long as later ones (on example 3 on a laptop CPU, the first
  run took 44 s before and later runs 17 s). The web app builds the models
  only once even when two threads ask for them at the same time.
  `tools/make_desktop_shortcut.py` puts a double-click shortcut with the new
  app icon on the desktop: a Windows shortcut (activating the Conda
  environment, starting without a console), a macOS `.command` file or a
  Linux `.desktop` entry. `gradio` and `pywebview` are added to the
  environment files and `requirements.txt`.
- The browser prototype runs without a GPU. It uses a CUDA GPU when PyTorch
  can see one (SAM 2.1 Large), and otherwise the CPU with SAM 2.1 Tiny. On
  example 3 on a 14-thread laptop CPU, segmentation took 16.7 s with Tiny
  and 27.4 s with Large, with the same 36 specimens (median outline IoU
  0.987). `SEF_SAM_SIZE` (`large`, `base_plus`, `small`, `tiny`) chooses the
  size. Away from Hugging Face, SAM's encoding of the current image is kept,
  so a click or box prompt takes about 0.05 s on a CPU instead of encoding
  the image again. The status line names the CPU run and SAM size, and the
  processing log records `models.device`, `models.sam.size`,
  `segmentation.device` and `segmentation.sam_size`. Away from the Space,
  the timing of the detection step is logged as `detection_timing` with
  `detection_s` (it may have run on a CPU); the Hugging Face Space keeps
  `gpu_timing` and `gpu_step_s` and is otherwise unchanged (SAM 2.1 Large on
  ZeroGPU).
- `predict_with_box_prompts(predictor=...)` reuses a `SAM2ImagePredictor`,
  encoding the image only if it has not been encoded yet.
- `predict_with_box_prompts` drops a SAM mask more than 25 times the area
  of its prompt box (`max_mask_to_box`). On a 63R-CC Orbulina tray, a
  74-pixel speck in the image corner gave SAM a box of about 18 x 15 px,
  and SAM returned a mask of the striped background covering much of the
  image. A specimen fills roughly its box however much of the image it
  covers, so single large specimens are kept. Pass `report={}` to get the
  number dropped; the browser prototype shows it in the status and logs it
  as `segmentation.oversized_masks_dropped`.
- After segmentation, the browser prototype names any specimen more than 10
  times the median specimen area (with 3 or more specimens), so a mask
  covering background or several specimens is checked. Nothing is removed.

### Changed

- `predict_with_box_prompts` keeps each SAM mask as a crop around its
  pixels, so removing duplicate masks and tracing outlines no longer go
  through the whole image for every specimen. On a 5.9 MP image with 110
  candidates (Colab T4), these two steps took 11.3 s of the 21.7 s
  detection; the results are identical. On the Hugging Face Space this time
  counts as GPU time.

### Fixed

- Scale bars drawn in a filled label box (a black bar on a light-grey box
  over a dark tray, as on the 401-U1611A Orbulina trays) are found. A dark
  bar is compared with the area around it, not the whole image; bars down
  to 2% of the image width are accepted (was 3%); a candidate whose rows
  just above or below carry on in its colour (the strip along the top of a
  label box) is rejected; and end ticks must be strokes joined to the bar,
  so label text near the bar no longer counts as ticks. A bar without
  ticks is measured from the outer edge of its first pixel to the outer
  edge of its last (73 px for a 73-pixel bar; it was one pixel short).
- `remove_nested_polygons` no longer drops the specimens inside a mask
  that covers a whole pile of touching specimens. A mask holding at least 3
  others and more than 10 times the median mask area is removed instead,
  and the specimens inside kept (`min_group`, `group_ratio`; `report={}`
  gives the count). On a dense 390C-U1557B tray, one such mask had hidden
  48 specimens. A specimen with a few chamber masks inside is ordinary-sized
  and still loses only the chamber masks.
- Scale-bar detection finds coloured bars: light bars are judged on each
  pixel's brightest channel and dark bars on its darkest, so a red bar on
  black is found. Candidates are ranked by length and end ticks, no longer
  favouring thin lines, which had ranked a 1-px dark gap between two pale
  specimens above the red 200 µm bar on that tray. The three example
  images give the same bars as before.
- In the browser prototype, a message such as "There is nothing to undo"
  or "Click inside the mask you want to remove" no longer blanks the image,
  table and status with Error badges until a later action succeeds. Such
  messages now show as a pop-up and leave everything on the page as it was.

## [0.5.0] - 2026-12-11

### Added

- In the browser prototype, **Split touching specimens** cuts the clicked
  mask along the narrow necks between the specimens it covers
  (distance-transform watershed, like ImageJ's Watershed). It runs on the CPU.
  A part must be at least 30% as wide as the widest one and stand 12% above
  the neck, so single and lobed specimens are left whole (no false splits on
  the 25 example masks; 294 of 297 synthetic touching pairs split within 8%
  of their true areas). Tags carry over, and splits are logged in
  `review.mask_edits`.
- In the browser prototype, **Zoom in where you click** zooms the Review
  masks picture two times around the click (up to a window 80 px across);
  **Zoom out** and **Whole image** step back. Every review tool works on the
  zoomed view, and choosing a table row while zoomed brings that specimen
  into view. Compare with original always shows the whole image.
- **Remove specimens by number** removes the typed specimens ("100, 101" or
  "5-7"), undoable and logged in `review.mask_edits`.
- A click just outside a small mask (within 0.8% of the shown picture's
  width) now picks it, for inspecting, removing, merging, fixing and tagging.
  Adding a missed specimen still needs a click on unmasked ground.
- `touches_edge(polygons, image_shape, margin=2)` flags specimens cut off by
  the image border, whose measurements are incomplete (like ImageJ's "exclude
  on edges").
- In the browser prototype, **Remove specimens on the image edge** removes
  them (undoable, logged in `review.size_filters`); the status after
  segmentation says how many touch the edge, and the table marks them in an
  **Edge** column. Exports always include a `touches_edge` column.
- A third example, a benthic sample with a printed 100 µm scale bar, without
  stored masks, so clicking it runs the real segmentation.

- `find_scale_bars(image)` finds printed scale bars: thin, straight,
  horizontal lines of one flat colour, light on dark or dark on light,
  measured between the centres of their end ticks. It finds the bar in all
  three examples and two benthic images to within about a pixel, and nothing
  else in them. `snap_to_scale_bar` moves a click to the nearest bar end.
- In the browser prototype, a printed scale bar is found and marked when an
  image is segmented, so only its length is left to type; clicks with
  **Mark scale-bar endpoints** snap to the exact end of the bar when they land
  within 25 pixels of it. The processing log records how the bar was marked.
- **Fix a mask** opens in its own tab, next to Review masks and Compare with
  original, with a larger editor that can zoom and pan; Apply or Cancel
  return to Review masks.

### Fixed

- Perimeter, and with it circularity and the perimeter-to-area ratio, was
  overestimated because outlines traced from pixels zig-zag along pixel
  edges: circularity came out about 10% too low for marching-squares outlines
  and about 35% too low for outlines that follow pixel edges (such as the
  stored example masks). The perimeter is now measured on the outline
  resampled every pixel and smoothed with a 2-pixel Gaussian
  (`measure_perimeter`), which recovers the circularity of rasterized circles
  and ellipses within 1%. Measurements exported before this change have
  circularity values that are too low.

## [0.4.0] - 2026-12-10

### Added

- The browser prototype has a **Merge two masks** tool: click two masks to join
  them into one specimen, for example when SAM outlined the final chamber
  separately. A gap of up to 16 pixels between the masks is closed; masks
  further apart are refused.
- The browser prototype has a **Fix a mask (brush and eraser)** tool: clicking
  a mask opens it, enlarged, in a mask editor. Green paint adds to the mask,
  red paint cuts it away, and the editor's eraser removes paint. **Apply mask
  edits** updates the mask; when a cut splits it, each piece at least 5% of the
  largest becomes its own specimen, and smaller crumbs are dropped. Both tools
  work with **Undo last edit**.
- The processing log's `review` section has `mask_edits`, counting merged,
  fixed and split-off masks.
- Maximum and minimum Feret (caliper) diameters for every specimen
  (`max_feret_length` and `min_feret_length` in grain measurements,
  `max_feret_diameter_mm` and `min_feret_diameter_mm` in
  `get_foram_morphometrics`, and summarized by
  `summarize_foram_morphometrics`). Unlike the ellipse-fitted major and
  minor axes, they are measured on the outline: the maximum matches a
  hand-measured maximum diameter, the minimum is the closest 2D match to a
  sieve mesh size. `measure_feret` computes them for any polygon.
- `plot_size_distribution` draws a histogram of one size measurement with the
  median, the 95th percentile and an optional highlighted value.
- The browser prototype shows a **Summary** of the current review (mean,
  standard deviation, median and 95th percentile of each measurement) and a
  **Size distribution** histogram under the measurements table, both updated
  after every edit. The histogram defaults to maximum Feret diameter in
  micrometres and can switch to the major axis, minimum Feret diameter or
  equivalent diameter; the median, the 95th percentile and the highlighted
  specimen are marked on it.
- A **Compare with original** tab above the review image, with a before/after
  slider between the bare photo and the masks.
- Exports include the summary statistics (`foram_summary.csv`) and, in the
  ZIP, `size_distribution.png`.
- **Filter by measurement**: choose any column of the measurement table, set
  a range (filled with the current smallest and largest values), and the
  specimens outside it are outlined in red with their numbers listed before
  anything is removed. **Remove specimens outside the range** deletes them;
  it can be undone and is recorded in the processing log's
  `review.size_filters` with the measurement, limits, unit and count.
- **Tag specimens with a class** in the browser prototype: choose a class
  (planktic, benthic, fragment and other by default, plus any the user adds,
  such as species names) and click masks to tag or untag them. Tagged masks
  are coloured by class with a key under the image; the table gains a Class
  column; **Summary for** restricts the summary and histogram to one class.
  Tags follow merges and brush fixes, can be undone, and the class list
  carries over to the next image. Exports add a `class` column after
  `foram_id`, one summary row per class, and `review.classes` (classes,
  counts, untagged) in the processing log.

- The processing log records timing for tuning ZeroGPU: `segmentation.gpu_timing`
  (GPU name, model loading, U-Net and SAM, the whole GPU step, image size in
  megapixels) next to `segmentation.seconds` (what the user waited, including
  any ZeroGPU queue), and `review.sam_prompt_timing` (number, mean and longest
  of the click and box prompts). The same numbers are printed as `[timing]`
  lines in the Space logs.

### Changed

- ZeroGPU reservations set from measured times on the Space: detection
  reserves 20 s plus 2 s per megapixel above 2.5 MP, at most 90 s (was 60 s,
  up to 120 s); click and box prompts reserve 10 s (was 20 s). Detection took
  4–7 s for 0.7–2.8 MP images. Visitors without much quota left can run more
  images, and shorter reservations get better queue priority.
- Exports are named after the sample ID: `SEF_<sample>.zip`, or
  `SEF_<sample>_foram_data.csv`, `SEF_<sample>_foram_summary.csv` and
  `SEF_<sample>_processing_log.json` without crops, instead of
  `SegmentEveryForam_results.zip` and `<sample>_...`.
- The browser prototype has a new look: the Figtree typeface, rounded cards,
  pill-shaped buttons, teal accents, a header with links to GitHub and the
  citation, and a **Light / dark** switch remembered in the browser. Start it
  with `web_app.launch(...)` (used by `python web_app.py`, the Space and the
  README's Colab cell) to get the theme; `build_app().launch()` still works
  with Gradio's default theme.
- The browser prototype accepts uploads up to 100 MB instead of 50 MB. On
  Hugging Face ZeroGPU, detection reserves more GPU time for images over
  20 megapixels, up to 120 s.

### Fixed

- On the Space, the summary could still show values for an intermediate
  scale-bar length (for example "50" while "500" was typed) after the table
  had updated. The summary and histogram now use the calibration of the table
  on screen, and are refreshed straight after every scale change.
- Typing the printed scale-bar length quickly, for example "500", could leave
  the measurement table calibrated for an intermediate value ("50"), ten
  times off, while the summary showed the right numbers. Updates now always
  apply the last value typed (also for the summary and the filter limits).
- The arrow pointer over the review image showed only when the app was
  started with `python web_app.py` or on the Space; launched any other way,
  for example `build_app().launch(share=True)` in Colab, it was still a
  crosshair. The style now travels with the app.
- `summarize_foram_morphometrics(..., group_by=[one_column])` wrote group
  values as tuples, such as `('planktic',)`, because recent pandas returns
  tuple keys when grouping by a list.

## [0.3.1] - 2026-12-08

### Added

- The browser prototype has an **Add a specimen with a box** tool: click the
  four corners of a box around a missed specimen, and SAM outlines what is
  inside, as in the automatic segmentation. The corners show as cyan dots and
  the box is drawn once two are placed; SAM uses the rectangle around all four
  clicks, so their order does not matter. It helps when one click outlines
  only one chamber; the one-click tool's message now points to it.
- The README has a "Try it live" badge for the Hugging Face Space.
- The browser prototype runs on a Hugging Face ZeroGPU Space, live at
  <https://huggingface.co/spaces/Geogabriel/SegmentEveryForam>. Its GPU steps,
  `detect_specimens` (U-Net and SAM box prompts), `sam_outline` (adding a
  specimen with one click) and `sam_box_outline` (adding one with a box), are
  `@spaces.GPU` functions that build the models on the GPU. Inside a Space
  (`SPACE_ID` set) startup only downloads the checkpoints, and Hugging Face
  picks the address. Outside a Space nothing changes.
- `tools/build_space.py` assembles the Space's files (app, package, examples,
  requirements and card) in `space_build/`; `docs/huggingface_space.md`
  explains how to create and update the Space.

### Changed

- The pointer over the review image is the normal arrow instead of a
  crosshair, which makes the ends of a scale bar easier to click.
- SAM 2 is installed from Meta's GitHub repository
  (`SAM-2 @ git+https://github.com/facebookresearch/sam2.git`) in
  `setup.py`, `requirements.txt` and both conda environment files. They used
  to name the PyPI package `sam2`, which is a third-party copy rather than
  Meta's. INSTALLATION.md shows how to replace it in an existing environment.
  The CI installs PyTorch first and builds SAM 2 against it.
- The package no longer imports TensorFlow when it is loaded; only the
  training and feature-extraction functions that use it import it. With the
  PyTorch backend, TensorFlow need not be installed to segment images, and
  the package loads faster.

### Fixed

- On a ZeroGPU Space, segmentation failed with `RuntimeError: No CUDA GPUs
  are available`. Loading the Keras U-Net on CUDA at startup touched the real
  CUDA driver, which the main process of a ZeroGPU Space does not have, and
  that broke CUDA for every GPU call after it. Keras now stays on the CPU at
  startup, and both models are built on the GPU inside the GPU functions; at
  startup the Space only downloads the checkpoints.

## [0.3.0] - 2026-12-08

### Added

- `tools/benchmark_unet_tiles.py` times `predict_image` at several tile batch
  sizes and checks that they all give the same prediction.
- `tools/compare_sam_sizes.py` runs the box-prompt workflow with SAM 2.1
  tiny, small, base+ and large on the same images and compares each size with
  large: matched specimens, outline IoU, % differences in area, equivalent
  diameter and major axis, time per image and peak GPU memory.
- `plot_labelled_specimens` draws the specimens numbered by `foram_id`, and
  `plot_segmentation_steps` draws the U-Net prediction, the box prompts and
  SAM's masks side by side (new `segmenteveryforam.figures` module). The web
  app's and the Colab notebook's ZIP exports now include both figures as
  `labelled_specimens.png` and `segmentation_steps.png`.
- `remove_nested_polygons` drops small masks that lie almost entirely (95% by
  default) inside a larger mask, such as a bright spot or a single chamber
  that SAM outlined separately. Masks inside a larger one are kept when
  together they cover at least half of it, since the larger mask is then
  probably several specimens merged together. The web app, both notebooks and
  `tools/make_example_masks.py` apply it after segmentation and report how
  many masks were dropped.
- A processing log (`processing_log.json`) is saved with every export from
  the web app and both notebooks. It records software versions, model files
  with SHA-256 checksums, the image's size and checksum, mask counts from
  segmentation and review, and the calibration. New helpers:
  `make_processing_log`, `save_processing_log`, `describe_file`,
  `review_counts` and `software_versions`.
- The browser prototype can remove all specimens below a minimum equivalent
  diameter in µm once the scale is set. The removal can be undone and is
  recorded in the processing log.
- The browser prototype has two example images of planktic and benthic
  foraminifera, shown as clickable pictures under **Run segmentation**. An
  example opens with its 200 µm scale bar marked, so the table is in
  millimetres at once. If masks for it are stored in
  `examples/<image name>.geojson`, it opens without running the models;
  `tools/make_example_masks.py` creates these files. Both examples ship
  with stored masks, checked by eye; two false masks inside one planktic
  specimen were removed.
- The browser prototype warns when the printed scale-bar length entered is
  the same as the bar's length in pixels, a likely mix-up.
- The browser prototype has an **Undo last edit** button that reverses
  added or removed masks and scale-bar clicks, up to 50 steps back.
- The browser prototype shows a measurement table under the image with
  each specimen's area, perimeter, axes, equivalent diameter, aspect ratio,
  circularity and roundness. It is in pixels until the scale is set and in
  millimetres afterwards, and it updates after every edit. Clicking a mask
  or a table row highlights that specimen in both.

### Changed

- The workflow notebook chooses Keras's backend itself: PyTorch with a GPU
  (CUDA or Apple MPS), and TensorFlow on a CPU-only computer when it is
  installed, since it runs the U-Net about 2.5 times faster there (4.7 s
  instead of 12 s for a 1936 x 1460 image on a laptop). Results are the same
  with either backend; setting `KERAS_BACKEND` before starting Jupyter still
  overrides the choice.
- `predict_image` sends the U-Net tiles to the model in batches
  (`batch_size`, default 16) instead of one call per tile. On a Colab T4 the
  U-Net step for a 1936 x 1460 image went from 6.6 s to 2.9 s; with the
  TensorFlow backend on CPU from about 18 s to 7.7 s. The tiles, their order
  and their blending are unchanged, so predictions match the one-tile loop
  (exactly on CPU; to within 0.000005 on a GPU, with every pixel's class the
  same).
- **Z** in the `ForamPlot` editor now undoes the most recent add, delete or
  merge, and can be pressed repeatedly. Before, it only removed the most
  recently added mask, so a deleted or merged mask could not be restored.
  Restored masks keep their original numbering order.

### Fixed

- The `ForamPlot` editor and `plot_image_w_colorful_grains` no longer fail
  on newer Matplotlib releases (tested with 3.11), which no longer provide
  `matplotlib.cm.get_cmap`.

## [0.2.0] - 2026-11-26

### Added

- The `ForamPlot` editor labels the scale line with its length in pixels
  while drawing and, when the printed length is known, with the resulting
  calibration (for example `257.3 px = 500 µm`). `set_scale_length()`
  sets the printed length after drawing.
- The Colab notebook's export can skip specimen crops and masks
  (`export_crops_and_masks = False`) and then downloads only the
  measurements CSV.
- The browser prototype has the same option: untick **Include specimen crops
  and masks** to export only the measurements CSV.
- `load_unet()` loads a U-Net checkpoint so that it gives the same results on
  every Keras backend. On PyTorch, plain `keras.saving.load_model` shifts the
  U-Net's upsampling layers by one pixel, which changed 3–4% of predicted
  pixels and most of the boundary class. The Colab notebook and the browser
  prototype now use `load_unet()`.
- `tools/compare_keras_backends.py` compares U-Net predictions between the
  TensorFlow and PyTorch backends, and `tools/compare_workflow_backends.py`
  compares the full U-Net and SAM 2.1 segmentation step.

### Changed

- The Colab notebook checks for a GPU before installing, requests a T4 GPU,
  and restarts the session automatically after installation so the browser
  editor loads without a manual restart.
- The Colab export prints the scale-bar length and calibration in µm. The
  browser prototype's export message does the same.
- The Colab notebook and the browser prototype run Keras on PyTorch, which
  gives the same specimen outlines as TensorFlow in about 12 s per image
  instead of 22 s on a Colab T4 GPU, and uses about 1.2 GB less GPU memory.
  The browser prototype keeps any `KERAS_BACKEND` already set.
- The local workflow notebook also runs Keras on PyTorch and loads the U-Net
  with `load_unet()`. On a CPU this gives the same results in about the same
  time as TensorFlow.
- The browser prototype now uses Gradio 6, the version Colab includes, so
  installing it in Colab no longer downgrades Gradio or prints dependency
  errors.
- `requirements.txt` now matches the package's dependencies and no longer
  installs the original `segmenteverygrain` package.
- `environment_macos.yml` now creates a `segmenteveryforam` environment and
  installs SegmentEveryForam from the repository. The README explains when to
  use it and how to install with pip.

### Removed

- The Segmenteverygrain documentation site sources in `docs/`, the example
  images used only by those pages, and the workflow that built them. The
  README images in `docs/source/_static/images/` are kept.
- The unused `Heroimage.png` and Segmenteverygrain's georeferencing notebook
  (`Segment_every_grain_w_georeferencing.ipynb`), which is not used for
  foraminifera.
- `geopandas` from the dependencies. Only the georeferencing notebook used it.

### Fixed

- The Colab notebook's browser-editor check no longer shows a traceback with
  current Matplotlib versions.
- Browser prototype: specimen numbers and scale-bar markers are sized to the
  image, so they are legible on large microscope images.
- Browser prototype: Depth, Age and the calibration fields start blank
  instead of showing 0, and blank fields are exported as missing values.
- `filter_grains_by_props()` used a variable before assigning it, so every
  call failed.

## [0.1.0] - 2026-11-26

First release of SegmentEveryForam.

### Added

- Two U-Net checkpoints fine-tuned for foraminifera:
  `seg_model_foram_v1_30epochs.keras` (51 image–mask pairs, 30 epochs) and the
  default `best_val_loss.keras` (fine-tuned from v1 on 40 *Globigerinoides
  ruber* pairs, split by image, lowest validation loss over 100 epochs). The
  training notebooks are in `notebooks/`.
- `notebooks/Evaluate_saved_UNet_checkpoints.ipynb`, which compares the saved
  checkpoints on the same reference images, and its results in
  `models/evaluation/`. On three *G. ruber* reference images, the default
  checkpoint scores a boundary IoU of 0.804 against 0.794 for v1.
- Automatic SAM 2.1 box prompts from the U-Net prediction, returning one
  editable polygon per prompt.
- Foraminifera morphometrics: area, perimeter, major, minor and equivalent
  diameters, aspect ratio, elongation, roundness, circularity,
  perimeter-to-area ratio, orientation and centroid, with sample- and
  species-level summaries and plotting functions.
- Export of individual specimen crops and masks (`specimen_export` module),
  with an optional corrected training mask.
- A Google Colab notebook that runs the full workflow with interactive
  `ForamPlot` editing.
- A Gradio browser prototype (`web_app.py`) for upload, review, scale
  calibration and export on a Colab GPU or a GPU workstation.
- The `A` key in `ForamPlot` adds or merges selected touching segments.
- A Windows installation guide (`INSTALLATION.md`).
- `NOTICE` and `CITATION.cff`.

### Changed

- The package is now `segmenteveryforam`, and the interactive interface is
  `ForamPlot`. `GrainPlot` remains as an alias for code written for
  Segmenteverygrain.
- A drawn scale line is reused when its length is entered at export.

### Fixed

- Species-level morphometric aggregation.
- NumPy scalar serialization in the U-Net evaluation export.

### Removed

- Segmenteverygrain's general-grain checkpoints, example datasets and Colab
  notebook. They remain available upstream.
- The Segmenteverygrain JOSS paper sources (`paper/`) and the workflow that
  built them. The paper is cited in the README and `CITATION.cff`.

[Unreleased]: https://github.com/Geogabriel/SegmentEveryForam/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/Geogabriel/SegmentEveryForam/releases/tag/v0.6.0
[0.5.0]: https://github.com/Geogabriel/SegmentEveryForam/releases/tag/v0.5.0
[0.4.0]: https://github.com/Geogabriel/SegmentEveryForam/releases/tag/v0.4.0
[0.3.1]: https://github.com/Geogabriel/SegmentEveryForam/releases/tag/v0.3.1
[0.3.0]: https://github.com/Geogabriel/SegmentEveryForam/releases/tag/v0.3.0
[0.2.0]: https://github.com/Geogabriel/SegmentEveryForam/releases/tag/v0.2.0
[0.1.0]: https://github.com/Geogabriel/SegmentEveryForam/releases/tag/v0.1.0
