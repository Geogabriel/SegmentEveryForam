# SegmentEveryForam

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24554300.svg)](https://doi.org/10.5281/zenodo.24554300)
[![Try it live on Hugging Face](https://img.shields.io/badge/Try%20it%20live-Hugging%20Face%20Space-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/Geogabriel/SegmentEveryForam)
[![Run it in your browser](https://img.shields.io/badge/Run%20it-in%20your%20browser-3CB4A0)](https://geogabriel.github.io/SegmentEveryForam/)

<p align="center">
  <img src="docs/source/_static/images/unet-sam-overlay-a.png" alt="U-Net prediction overlay and SAM box prompts on a foraminifera microscope image" width="48%">
  <img src="docs/source/_static/images/unet-sam-overlay-b.png" alt="U-Net prediction overlay and SAM box prompts on a second foraminifera microscope image" width="48%">
</p>

<p align="center">
  <em>Automated segmentation, interactive correction, and morphometric analysis of foraminifera from microscope images.</em>
</p>

**SegmentEveryForam** is a Python package for automated segmentation, interactive correction, and image-based morphometric analysis of foraminifera. It finds every test in a microscope image with a U-Net fine-tuned on foraminifera, refines each outline with SAM 2.1, and measures size and shape for every specimen, producing per-sample and per-species summaries.

It is built on [Segmenteverygrain](https://github.com/zsylvester/segmenteverygrain) (Sylvester et al., 2025).

> **Development status:** SegmentEveryForam is currently under active development.

## Demo

https://github.com/user-attachments/assets/2ab7fbc4-b7a0-4ad0-95dd-55fe6008d22c 

A 72-second walkthrough on the [live Space](https://huggingface.co/spaces/Geogabriel/SegmentEveryForam): segment an example image, remove stray masks and the specimens on the image edge, compare the masks with the original photo, check the measurements, and export the results.

## Choose a workflow

| Workflow | Interface | Where the models run |
| --- | --- | --- |
| [Local Jupyter notebook](notebooks/SegmentEveryForam_workflow.ipynb) | Notebook cells and the interactive `ForamPlot` editor | Your computer |
| [Google Colab notebook](https://colab.research.google.com/github/Geogabriel/SegmentEveryForam/blob/main/notebooks/SegmentEveryForam_colab.ipynb) | Notebook cells in your browser | A Colab GPU runtime |
| [Online app](https://huggingface.co/spaces/Geogabriel/SegmentEveryForam) | The web app in your browser, nothing to install | A shared Hugging Face GPU (free daily quota) |
| [Browser app](https://geogabriel.github.io/SegmentEveryForam/) (test build) | The same review tools and exports as a web page, nothing to install; images never leave your computer | Your computer, inside the browser: its graphics card (WebGPU), otherwise the CPU |
| [Desktop app](#install-the-desktop-app-one-click) | The same app in its own window, opened from a desktop icon | Your computer: its NVIDIA GPU if it has one, otherwise the CPU |
| [Gradio web app prototype](#try-it-in-colab) | A dedicated page for uploads, mask edits, calibration, and exports | A Colab GPU runtime, or your own computer (GPU or CPU) |

The desktop app installs with one double-click; see [Install the desktop app](#install-the-desktop-app-one-click). The Jupyter workflow is covered in [Installation](#installation). For the Colab notebook, select **Runtime → Change runtime type → GPU**, then follow the notebook from the top.

## Overview

SegmentEveryForam uses a two-stage segmentation workflow:

1. A U-Net model generates an initial semantic segmentation of the image.
2. The initial segmentation is used to generate prompts for SAM 2.1, which produces individual object masks.

The resulting segmentations can then be inspected and manually corrected using the interactive `ForamPlot` interface.

The general workflow is:

```text
Microscope image
      |
      v
U-Net segmentation
      |
      v
SAM prompt generation
      |
      v
SAM 2.1 instance segmentation
      |
      v
Interactive correction
      |
      v
Foraminifera masks and measurements
```
## Segmentation examples

<p align="center">
  <img src="docs/source/_static/images/g_bulloides_original.jpeg" width="48%">
  <img src="docs/source/_static/images/g_bulloides_segmented.png" width="48%">
</p>

<p align="center">
  <em>Globigerina bulloides</em>: original microscope image (left) and SegmentEveryForam segmentation output (right).
</p>

<p align="center">
  <img src="docs/source/_static/images/g_ruber_original.jpeg" width="48%">
  <img src="docs/source/_static/images/g_ruber_segmented.png" width="48%">
</p>

<p align="center">
  <em>Globigerinoides ruber</em>: original microscope image (left) and SegmentEveryForam segmentation output (right).
</p>

## Current features

SegmentEveryForam currently provides tools for:

- U-Net-based semantic segmentation
- SAM 2.1-based instance segmentation
- Interactive correction of segmentation results
- Manual creation of missed foraminifera using SAM prompts
- Deletion of incorrectly segmented objects
- Addition and merging of touching foram segments
- Scale calibration
- Extraction of segmentation masks and object measurements

Additional foraminifera-specific functionality is under development.

## Requirements

The current tested SegmentEveryForam environment uses **Python 3.10**.

Major dependencies include:

- TensorFlow
- Keras
- PyTorch
- SAM 2
- NumPy
- Pandas
- Matplotlib
- scikit-image
- scikit-learn
- OpenCV
- Shapely
- Rasterio

The recommended installation method uses the Conda environment provided with the repository.

## Installation

For complete Windows installation instructions using Anaconda Prompt, see the **[Installation Guide](INSTALLATION.md)**.

### Quick Start

For users who already have Conda and Git installed:

```bash
git clone https://github.com/Geogabriel/SegmentEveryForam.git
cd SegmentEveryForam
conda env create -f environment.yml
conda activate segmenteveryforam
jupyter lab
```

The `environment.yml` file is included when the repository is cloned. It does not need to be downloaded separately.

On an Apple Silicon (M-series) Mac, use `environment_macos.yml` instead. It adds `tensorflow-metal` so TensorFlow can use the Mac's GPU:

```bash
conda env create -f environment_macos.yml
```

To install with pip instead of Conda, run `pip install -r requirements.txt` and then `pip install -e .` from the repository root.

After JupyterLab opens, navigate to:

```text
notebooks/SegmentEveryForam_workflow.ipynb
```

and run the workflow from the top downward.

SegmentEveryForam can be imported using:

```python
import segmenteveryforam as sef
```

The interactive module can be imported using:

```python
import segmenteveryforam.interactions as sfi
```

## Browser prototype

The browser interface runs one image at a time, on a GPU or on the CPU of an ordinary computer. It uses the same fine-tuned U-Net and specimen export workflow as the Colab notebook, with SAM 2.1 Large on a GPU and SAM 2.1 Tiny on a CPU (see [Run on your own computer](#run-on-your-own-computer-gpu-or-cpu)).

### Try it in Colab

Start a fresh Colab notebook and select **Runtime → Change runtime type → T4 GPU**. Run this installation cell:

```python
%pip -q install 'gradio>=6,<7' rtree rasterio
%env SAM2_BUILD_CUDA=0
%pip -q install --no-build-isolation 'git+https://github.com/facebookresearch/sam2.git'
!git clone https://github.com/Geogabriel/SegmentEveryForam.git
%cd SegmentEveryForam
```

Run the launch cell below and open the Gradio link it prints in a new browser tab. The copy of the app shown inside the notebook output may not download results. Sign in as `sef` with the password you enter at launch. The app asks for a password each time you launch it. You can reuse one or choose a new one.

```python
from getpass import getpass
from web_app import launch

password = getpass('Create a password for this demo: ')
if not password.strip():
    raise ValueError('Enter a password before opening the demo link.')
launch(share=True, auth=('sef', password))
```

You can reopen the same URL while the app and Colab runtime are active. The demo link expires after one week and may stop working sooner if the runtime shuts down. A fresh launch generates a new URL. If the app stopped and the same runtime still has the dependencies and checkout, rerun the launch cell. For a fresh runtime, run both cells.

### Run on your own computer (GPU or CPU)

From the repository root, with the SegmentEveryForam environment activated, run:

```bash
python -m pip install "gradio>=6,<7"
python web_app.py
```

Open the local URL printed in the terminal. This launch listens on localhost, and your images stay on your computer. The app runs Keras on PyTorch unless `KERAS_BACKEND` is already set.

No GPU is needed. If PyTorch can use a CUDA GPU, the app runs on it with SAM 2.1 Large. Otherwise it runs on the CPU with SAM 2.1 Tiny, which is several times faster there and gave the same result on our test image. On example 3 (2.8 MP), on a laptop with a 14-thread Intel CPU and no GPU, segmentation took 17 s with Tiny (27 s with Large). Both found the same 36 specimens, with a median outline IoU of 0.987 between the two. Away from Hugging Face, the app keeps SAM's encoding of the current image, so each **Add a missed specimen** or box click takes a fraction of a second, also on a CPU. To choose the SAM 2.1 size yourself, set `SEF_SAM_SIZE` to `large`, `base_plus`, `small` or `tiny` before launching (Windows: `set SEF_SAM_SIZE=large`; macOS and Linux: `export SEF_SAM_SIZE=large`). The status line after segmentation says when it ran on the CPU and with which SAM size, and the processing log records the device and SAM size with the model checksums. The first run downloads the model checkpoints.

### Install the desktop app (one click)

To use SEF on your own computer without installing Python or typing commands, download the installer for your system and run it:

- **Windows:** download [`install_SEF.bat`](https://github.com/Geogabriel/SegmentEveryForam/releases/latest/download/install_SEF.bat) (attached to each [release](https://github.com/Geogabriel/SegmentEveryForam/releases/latest)) and double-click it. If Windows shows "Windows protected your PC", select **More info**, then **Run anyway**. The installer is a short text file you can open in Notepad to read first.
- **macOS and Linux:** in a terminal, run `curl -L -o install_SEF.sh https://github.com/Geogabriel/SegmentEveryForam/raw/main/installer/install_SEF.sh` and then `bash install_SEF.sh`.

The installer needs no administrator rights. It installs a private copy of Python and SEF for your user only, in `%LOCALAPPDATA%\SegmentEveryForam` on Windows and `~/SegmentEveryForam-app` on macOS and Linux, leaving any other Python on the computer untouched. It chooses the NVIDIA GPU version of PyTorch if the computer has an NVIDIA GPU and the smaller CPU version otherwise, downloads the models, and puts a **SegmentEveryForam** icon on the desktop. The first installation downloads 1–2 GB and takes 10–20 minutes; keep the window open until it says it is done. If it stops (for example when the internet connection drops), run it again: it continues where it stopped. To **update** SEF, run the installer again. To **uninstall**, delete that folder, the desktop icon and the `.cache/segmenteveryforam` folder in your home folder.

### Desktop app (double-click to open)

To open SEF like any other program, without typing commands each time, make a desktop shortcut once. In the SegmentEveryForam environment, from the repository root:

```bash
python -m pip install "gradio>=6,<7" pywebview
python tools/make_desktop_shortcut.py
```

This puts a **SegmentEveryForam** shortcut with the app's icon on your desktop (on macOS, `SegmentEveryForam.command`; on Linux, an entry on the desktop and in the applications menu). Double-click it: SEF starts on your computer and opens in its own window. The first start takes up to a minute, and the first start also downloads the models; after that it works offline. While you choose an image, the models load in the background, so the first segmentation is about as quick as later ones (17 s for example 3 on a laptop CPU). It is the same app as above, on your GPU if PyTorch can use one and otherwise on the CPU, and your images stay on your computer. **Export** saves to your Downloads folder. Closing the window stops the app. Without pywebview, it opens in your web browser instead. If it does not start, the details are in `desktop_app.log` in the `.cache/segmenteveryforam` folder in your home folder. Run the shortcut maker again after moving the repository or the environment. You can also start the window directly with `python desktop_app.py`.

Upload a PNG, JPEG, or TIFF and select **Run segmentation**, or click one of the example pictures under the button. Examples open with their scale bar already marked, so the measurements are in millimetres straight away. The first run downloads both model checkpoints. Small masks lying almost entirely inside a larger specimen's mask, such as a bright spot or a single chamber, are dropped automatically, and the status line says how many. To edit the numbered overlay, select a review tool, then click a mask to remove it or click a missed specimen to add it. If one click outlines only part of a specimen, use **Add a specimen with a box**: click the four corners of a box around the specimen, in any order, and SAM outlines what is inside, the same way the automatic segmentation prompts it. **Merge two masks** joins a specimen that SAM split in two: click both masks (a gap of a few pixels between them is closed). **Split touching specimens** separates specimens that ended up in one mask: click the mask and it is cut along the narrow neck between them (a distance-transform watershed, like ImageJ's Watershed), so each specimen gets its own number; a single specimen, even a lobed one, is left alone. **Zoom in where you click** enlarges the area around each click, two times per click; **Zoom out** and **Whole image** under the picture step back, and every tool works on the zoomed view. **Remove specimens by number** deletes the specimens you type, such as `100, 101` or `5-7`. A click just outside a small mask still selects it. **Fix a mask (brush and eraser)** opens the clicked mask, enlarged, in a **Fix a mask** tab next to the review image, where you can zoom and pan: paint green to add to the mask, for example a cut-off final chamber, and red to cut away background or a neighbouring grain, then select **Apply mask edits**. The editor's eraser removes paint. A red cut that splits a mask turns each sizeable piece into its own specimen, which separates two touching specimens. **Tag specimens with a class** labels specimens: open **Classes**, choose a class (planktic, benthic, fragment and other to start with; add your own, such as species names, under **New class**), then click masks to tag them, and click a tagged mask again with the same class to untag it. Once anything is tagged, masks are coloured by class with a key under the image, the table gets a **Class** column, and **Summary for** shows the statistics of one class. Classes carry over to the next image, so a sample series uses one list. If the image has a printed scale bar, SEF finds and marks it when it segments the image, so you only type its length; clicks with **Mark scale-bar endpoints** snap to the exact end of a printed bar. **Undo last edit** reverses the most recent edit, including scale-bar clicks. The **Measurements** table under the image lists each numbered specimen, in pixels until the scale is set and in millimetres after; click a mask or a table row to highlight that specimen in both. For calibration, select **Mark scale-bar endpoints**, click both ends of the scale bar, and enter its printed length in micrometers, or enter a known calibration in pixels per meter. If the number you enter matches the bar's length in pixels, the app shows a warning, because the field needs the length printed on the bar. **Remove specimens on the image edge** deletes specimens whose outlines are cut off by the border of the image, like ImageJ's "exclude on edges"; after segmentation the status line says how many touch the edge, and the table marks them in an **Edge** column. Exports always include a `touches_edge` column, so edge specimens can also be filtered out later. Once the scale is set, **Remove smaller specimens** deletes every specimen whose equivalent diameter is below the **Minimum size** you enter, for example debris or fragments; **Undo last edit** brings them back. **Filter by measurement** does the same for any column of the table and for a range: choose a measurement (the range fills with the current smallest and largest values), narrow it, and the specimens outside it are outlined in red, for example a low circularity for fragments and ragged debris, or a high area for two specimens in one mask. Select **Remove specimens outside the range** to delete them; both filters are recorded in the processing log. Under the table, **Summary** gives the mean, standard deviation, median and 95th percentile of each measurement, and **Size distribution** shows a histogram of maximum Feret diameter (or the major axis, minimum Feret diameter or equivalent diameter) in micrometres, with the median, the 95th percentile and the highlighted specimen marked. The **Compare with original** tab above the image has a slider for checking mask edges against the bare photo. Images up to 100 MB can be uploaded. The **Light / dark** button at the top switches the colour scheme and is remembered in your browser. Downloads are named after the sample ID, for example `SEF_ODP1208_3H2.zip`, so several downloads are easy to tell apart. Select **Export** and download the results: a ZIP with the measurements, the summary statistics, specimen crops, masks, three figures (including the size distribution) and the processing log, or, with **Include specimen crops and masks** unticked, the measurements CSV, the summary CSV and the processing log. Tagged exports add a `class` column to the measurements, one summary row per class, and the class counts to the processing log.

The ZIP's two figures are `labelled_specimens.png`, the image with each specimen numbered by its `foram_id` so any row of the CSV can be found on the image, and `segmentation_steps.png`, which shows the U-Net prediction, the box prompts made from it and the masks SAM returned. Examples that open from stored masks have no U-Net prediction, so their export has only the first figure. The Colab notebook saves the same two figures.

The processing log (`processing_log.json`) records how the results were made: the SegmentEveryForam, Keras and PyTorch versions; the model files with their SHA-256 checksums, the SAM 2.1 size and whether the models ran on a GPU or the CPU; the image's size and checksum; how many masks the models found, how many nested masks were dropped, and how many masks were kept, added or removed during review, including any minimum-size filter; and the calibration. The Colab and workflow notebooks save the same log.

The example images and their scale bars are listed in [`examples/examples.json`](examples/examples.json). An example with a stored mask file (`examples/<image name>.geojson`) opens without running the models. Example 3, a benthic sample, has no stored masks on purpose: clicking it runs the full segmentation, so it shows the real workflow and run time. To create or refresh these files, run `python tools/make_example_masks.py` from the repository root on a machine with a CUDA GPU.

The two example images contain both planktic and benthic foraminifera. The U-Net was fine-tuned only on planktic specimens, yet the benthic specimens in these images were segmented as well as the planktic ones; no benthic mask needed correcting, and the only fix was removing two small false masks inside one planktic specimen. Accuracy on benthic assemblages has not been measured systematically.

### Host it on Hugging Face

**Try it live:** <https://huggingface.co/spaces/Geogabriel/SegmentEveryForam>. No installation is needed; the examples open instantly, and each visitor gets a daily allowance of free GPU time, which is larger when signed in to Hugging Face.

The app runs on a free Hugging Face [ZeroGPU](https://huggingface.co/docs/hub/en/spaces-zerogpu) Space, where it borrows a GPU only while segmenting an image or adding a specimen. `python tools/build_space.py` assembles the Space's files; [`docs/huggingface_space.md`](docs/huggingface_space.md) explains how to create and update the Space.

### Run it in your browser

**Open:** <https://geogabriel.github.io/SegmentEveryForam/> (test build). The models run in the browser itself with [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/), so there is nothing to install and the image is never uploaded. The first detection downloads the three models (164 MB) from [Geogabriel/SegmentEveryForam-onnx](https://huggingface.co/Geogabriel/SegmentEveryForam-onnx); the browser keeps them for later visits. It has the desktop app's review tools (remove, add with a click or a box, merge, split, brush fix, class tags, size and measurement filters, compare with the original) and the same exports (`foram_data.csv`, `foram_summary.csv`, label mask, specimen crops and masks, figures and `processing_log.json`). On a laptop, example 2 took 8 s on the graphics card (WebGPU, in Chrome or Edge) and 19 s on an 8-core CPU. PNG and JPEG images only, since browsers do not open TIFF. The source is in `web/` on the [`browser-app`](https://github.com/Geogabriel/SegmentEveryForam/tree/browser-app/web) branch.

## Models

SegmentEveryForam combines U-Net-based semantic segmentation with SAM 2.1-based instance segmentation.

The repository includes two U-Net checkpoints, produced in two fine-tuning stages. Both predict three classes: background, foraminiferal test interior and external boundary.

| | Stage 1: `seg_model_foram_v1_30epochs.keras` | Stage 2: `best_val_loss.keras` (default) |
| --- | --- | --- |
| Starting weights | Segmenteverygrain `seg_model_smooth_labels.keras` | Stage 1 checkpoint |
| Training data | 51 image–mask pairs from several taxa, including *G. bulloides* and *G. ruber* | 40 *Globigerinoides ruber* image–mask pairs |
| Split | Random split of 7,140 patches (256 × 256, stride 128) | By original image before patching: 28 train, 6 validation, 6 test |
| Epochs | 30 | 100; the checkpoint with the lowest validation loss is kept |
| Notebook | [`Train_foram_unet_v1.ipynb`](notebooks/Train_foram_unet_v1.ipynb) | [`SEF_v2_100epochs.ipynb`](notebooks/SEF_v2_100epochs.ipynb) |

Stage 1 reported a mean IoU of 0.898 and a boundary-class IoU of 0.744 on its held-out patches. Because that split was made at the patch level, the test patches come from the same microscope images as the training patches, so these figures are likely optimistic. Stage 2 splits by image to avoid this.

### Evaluation

[`Evaluate_saved_UNet_checkpoints.ipynb`](notebooks/Evaluate_saved_UNet_checkpoints.ipynb) compares both checkpoints on the same three held-out *G. ruber* reference image–mask pairs. It scores the U-Net prediction alone, before SAM, on 256 × 256 patches with stride 128, and pools the confusion matrix across all patches. Intersection over union (IoU) is shown per class.

| Checkpoint | Mean IoU | Background | Test interior | Boundary | Pixel accuracy |
| --- | --- | --- | --- | --- | --- |
| Stage 1 (`seg_model_foram_v1_30epochs.keras`) | 0.921 | 0.996 | 0.973 | 0.794 | 0.994 |
| Stage 2 (`best_val_loss.keras`) | **0.925** | **0.997** | **0.975** | **0.804** | 0.994 |

Stage 2 scores higher on every class, and its boundary IoU is higher on each of the three images (0.806 vs 0.793, 0.795 vs 0.786 and 0.810 vs 0.804). The gains are small, and three images are too few to treat them as a firm ranking. Boundary IoU is the most informative column, because the outline is what determines the SAM prompts and the morphometric measurements.

None of the three reference images was used to train, validate or test either checkpoint. They were kept in a separate folder throughout.

Per-image results and the evaluation protocol are in [`models/evaluation/`](models/evaluation/).

Load the checkpoints with `sef.load_unet(path)` rather than `keras.saving.load_model`. The checkpoints were trained with TensorFlow, and on Keras's PyTorch backend `load_model` shifts the upsampling layers by one pixel. `load_unet` corrects this, so predictions match TensorFlow on either backend; [`tools/compare_keras_backends.py`](tools/compare_keras_backends.py) checks this.

The notebooks and the browser prototype run Keras on PyTorch. On a Colab T4 GPU, the full segmentation step (U-Net and SAM 2.1) produced the same specimen outlines as TensorFlow in about 12 s per image instead of 22 s, and used about 1.2 GB less GPU memory; [`tools/compare_workflow_backends.py`](tools/compare_workflow_backends.py) reproduces this comparison. On a CPU the two backends take about the same time and give the same results. On a Mac with Apple silicon, PyTorch runs the U-Net on the Mac's GPU; this has not been tested yet, so compare a few results with TensorFlow before relying on it. To use TensorFlow instead, set the environment variable `KERAS_BACKEND=tensorflow` before starting Python, or change `"torch"` to `"tensorflow"` in the first cell of the local workflow notebook and restart the kernel.

### SAM 2.1

SegmentEveryForam uses SAM 2.1 for instance segmentation and interactive refinement.

SAM 2.1 model checkpoints are developed and distributed by Meta and are **not included in this repository**. Users must obtain the required SAM 2.1 checkpoint separately before running the SAM-based segmentation workflow.

The current workflow uses:

```text
sam2.1_hiera_large.pt
```

and expects the checkpoint to be placed in:

```text
models/sam2.1_hiera_large.pt
```

After setup, the `models/` directory should therefore contain:

```text
models/
├── best_val_loss.keras
├── seg_model_foram_v1_30epochs.keras
└── sam2.1_hiera_large.pt
```

See the [Installation Guide](INSTALLATION.md) for setup instructions and `models/README.md` for additional information about model provenance and usage.

## Interactive editing

SegmentEveryForam provides the `ForamPlot` interactive interface for inspecting and correcting segmentation results.

A typical interface can be created with:

```python
plot = sfi.ForamPlot(
    forams,
    image=image,
    predictor=predictor
)

plot.activate()
```

Current interactive controls include:

- **Left click on an existing foram:** Select or unselect the segmentation
- **Left click in an unsegmented area:** Create a foram using a SAM foreground prompt
- **Alt + Left click:** Add a foreground SAM prompt
- **Alt + Right click:** Add a background SAM prompt
- **C:** Create a foram from existing SAM prompts
- **D:** Delete selected foram segmentations
- **A:** Add or merge selected touching foram segments
- **M:** Legacy shortcut for merging selected segments
- **Z:** Undo the last add, delete, or merge (press again to step further back)
- **H:** Toggle the coverage mask
- **Esc:** Clear selections and prompts
- **Ctrl (hold):** Temporarily hide selected masks
- **Shift + drag:** Draw a scale bar for unit conversion

`GrainPlot` remains available as a backward-compatible alias for code originally written for Segmenteverygrain.

## Morphometric analysis

Following segmentation, interactive correction, and scale calibration, SegmentEveryForam can extract specimen-level morphometric measurements from individual foraminifera.

Current measurements include:

- area
- perimeter
- major and minor diameter (`major_diameter_mm`, `minor_diameter_mm`): the axes of the ellipse with the same second moments as the mask, as in ImageJ's "Fit Ellipse"
- perimeter: the length of the outline after a light smoothing (Gaussian, 2 pixels) that removes the zig-zag of pixel edges; without it, traced outlines are 5–25% too long and circularity is 10–35% too low. Circularity is 4π·area/perimeter²
- maximum and minimum Feret diameter (`max_feret_diameter_mm`, `min_feret_diameter_mm`): caliper measurements on the outline. The maximum is the longest distance between two points on the outline, the closest match to a hand-measured maximum diameter; the minimum is the narrowest caliper width, the closest 2D match to the mesh size of a sieve fraction. For a circle all four diameters agree; for elongated or lobate specimens the ellipse axes are larger than the Feret diameters
- equivalent diameter
- aspect ratio
- elongation
- roundness
- circularity
- perimeter-to-area ratio
- orientation
- centroid coordinates

Measurements can be converted from pixels to physical units using image-scale calibration.

SegmentEveryForam can save specimen-level morphometric data for individual samples and generate summary statistics including the mean, median, standard deviation, percentiles, and interquartile range.

When multiple samples of the same species have been processed, specimen-level data can also be combined across samples for subsequent visualization and analysis.

## Acknowledgements

SegmentEveryForam's U-Net and SAM workflow, image-processing utilities and interactive editor build on [Segmenteverygrain](https://github.com/zsylvester/segmenteverygrain) by Zoltán Sylvester and collaborators. The original `interactions` module was written by Dave Matthews. See the Segmenteverygrain repository for its full acknowledgements.

## Citation

If you use SegmentEveryForam, please cite the software. Citation metadata is in [`CITATION.cff`](CITATION.cff), and GitHub's **Cite this repository** button generates APA and BibTeX from it.

The software is archived on Zenodo. This DOI covers all versions and always resolves to the latest one:

Ojo, G. (2026). *SegmentEveryForam* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24554300

To cite the exact version you used, use that release's DOI from the Zenodo record. For version 0.6.0, it is https://doi.org/10.5281/zenodo.25183814; for version 0.5.0, https://doi.org/10.5281/zenodo.25108669; for version 0.4.0, https://doi.org/10.5281/zenodo.25074414; for version 0.3.1, https://doi.org/10.5281/zenodo.24991468; for version 0.3.0, https://doi.org/10.5281/zenodo.24982587; for version 0.2.0, https://doi.org/10.5281/zenodo.24573508; for version 0.1.0, https://doi.org/10.5281/zenodo.24554301.

Please also cite the Segmenteverygrain paper, on which SegmentEveryForam builds:

Sylvester, Z., Stockli, D. F., Howes, N., Roberts, K., Malkowski, M. A., Poros, Z., Martindale, R. C., & Bai, W. (2025). Segmenteverygrain: A Python module for segmentation of grains in images. *Journal of Open Source Software*, 10(112), 7953. https://doi.org/10.21105/joss.07953

```bibtex
@article{Sylvester2025,
  doi = {10.21105/joss.07953},
  url = {https://doi.org/10.21105/joss.07953},
  year = {2025},
  publisher = {The Open Journal},
  volume = {10},
  number = {112},
  pages = {7953},
  author = {Sylvester, Zoltán and Stockli, Daniel F. and Howes, Nick and Roberts, Kalinda and Malkowski, Matthew A. and Poros, Zsófia and Martindale, Rowan C. and Bai, Wilson},
  title = {Segmenteverygrain: A Python module for segmentation of grains in images},
  journal = {Journal of Open Source Software}
}
```

## License

SegmentEveryForam is distributed under the Apache License 2.0. See [`LICENSE.txt`](LICENSE.txt) for the full license text and [`NOTICE`](NOTICE) for attribution and a summary of changes from Segmenteverygrain.
