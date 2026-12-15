"""Assemble the files for the SegmentEveryForam Hugging Face Space.

A Gradio Space is its own small Git repository. This script builds its
contents from this repository, so the Space always runs the same code:

- ``app.py``: a copy of ``web_app.py``;
- ``segmenteveryforam/``: a copy of the package;
- ``examples/``: the example images and their stored masks;
- ``requirements.txt``: what the Space installs (no TensorFlow);
- ``README.md``: the Space card, whose YAML header sets the Gradio version.

Usage, from the repository root::

    python tools/build_space.py            # writes space_build/
    python tools/build_space.py --output path/to/space

Then upload the folder to the Space, for example with
``hf upload <user>/<space> space_build . --repo-type space``.
The hardware (ZeroGPU) is chosen in the Space's settings.
"""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRADIO_VERSION = "6.33.0"
PYTHON_VERSION = "3.12"

# The Space installs Gradio itself, from sdk_version. TensorFlow is left out:
# the app runs Keras on PyTorch, and the package only imports TensorFlow for
# training. SAM 2 comes from Meta's repository; the PyPI package named "sam2"
# is a third-party copy.
REQUIREMENTS = """\
numpy
matplotlib
scipy
pillow
scikit-image
scikit-learn
pandas
tqdm
networkx
shapely
rasterio
roifile
rtree
opencv-python-headless
keras>=3
torch>=2.8
torchvision
spaces
git+https://github.com/facebookresearch/sam2.git
"""

CARD = f"""\
---
title: SegmentEveryForam
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: {GRADIO_VERSION}
python_version: "{PYTHON_VERSION}"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Segment and measure foraminifera in microscope images
---

# SegmentEveryForam

Upload a microscope image of foraminifera, or click one of the examples. The
app finds every specimen with a fine-tuned U-Net and the Segment Anything
Model 2.1, lets you review and correct the masks, calibrates them with the
image's scale bar, and exports per-specimen measurements, crops, masks,
figures and a processing log.

- Code, notebooks and documentation:
  [github.com/Geogabriel/SegmentEveryForam](https://github.com/Geogabriel/SegmentEveryForam)
- Cite: Ojo, G. SegmentEveryForam. Zenodo.
  [doi:10.5281/zenodo.24554300](https://doi.org/10.5281/zenodo.24554300)

This Space runs on ZeroGPU: each visitor gets a daily allowance of GPU time,
which is larger when signed in to Hugging Face. Examples 1 and 2 open from
stored masks and use no GPU time; example 3 runs the full segmentation.

SegmentEveryForam is adapted from
[Segmenteverygrain](https://github.com/zsylvester/segmenteverygrain)
(Sylvester et al., 2025) and uses Meta's
[SAM 2](https://github.com/facebookresearch/sam2).
"""


def build(output):
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    shutil.copy2(ROOT / "web_app.py", output / "app.py")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "segmenteveryforam", output / "segmenteveryforam", ignore=ignore)
    shutil.copytree(ROOT / "examples", output / "examples", ignore=ignore)
    for name in ("LICENSE.txt", "NOTICE"):
        if (ROOT / name).exists():
            shutil.copy2(ROOT / name, output / name)
    (output / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (output / "README.md").write_text(CARD, encoding="utf-8")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("space_build"))
    args = parser.parse_args(argv)
    output = build(args.output)
    files = sorted(path.relative_to(output) for path in output.rglob("*") if path.is_file())
    size = sum((output / path).stat().st_size for path in files) / 1e6
    print(f"Built {output} ({len(files)} files, {size:.1f} MB):")
    for path in files:
        if path.parts[0] not in ("segmenteveryforam",) or len(path.parts) == 1:
            print(f"  {path}")
    print("  segmenteveryforam/ (package)")


if __name__ == "__main__":
    main()
