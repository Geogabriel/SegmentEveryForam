"""Time SEF on a CPU with SAM 2.1 Large and Tiny, to see whether a no-GPU version is usable.

Run from the repository folder, on a machine without a GPU (a Colab CPU
runtime is a fair stand-in for an ordinary laptop):

    python tools/time_cpu.py                      # example 3
    python tools/time_cpu.py path/to/image.jpg    # your own image(s)

For each image and each SAM size it reports:

- U-Net time;
- SAM image encoding time (once per image; the app could keep it between clicks);
- the time for one SAM prompt, which is what an "Add a missed specimen" click
  would cost once the encoding is kept;
- the whole detection (U-Net, encoding and one prompt per candidate);
- how many specimens were found, and for Tiny, how many match Large and how
  closely their outlines agree.

Paste the printed summary back. Nothing in SEF is changed.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")  # as in the web app; set before Keras is imported
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np

from compare_sam_sizes import SIZES, checkpoint, match_specimens

SAM_SIZES = ["large", "tiny"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="*", default=[str(ROOT / "examples" / "forams_example_3.jpg")])
    parser.add_argument("--threads", type=int, default=0,
                        help="CPU threads for PyTorch (default: all available)")
    args = parser.parse_args()

    import keras
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    import segmenteveryforam as sef

    if args.threads:
        torch.set_num_threads(args.threads)
    unet_path = unet_checkpoint()
    with keras.device("cpu"):
        unet = sef.load_unet(unet_path)

    results = {"cpu_threads": torch.get_num_threads(), "cpu": cpu_name(), "images": []}
    for image_path in args.images:
        image = sef.load_image(image_path)
        height, width = image.shape[:2]
        entry = {"image": Path(image_path).name, "megapixels": round(height * width / 1e6, 1)}
        print(f"\n{entry['image']}: {width} x {height} px ({entry['megapixels']} MP)", flush=True)

        start = time.perf_counter()
        with keras.device("cpu"):
            sef.predict_image(image, unet, I=256)
        entry["unet_s"] = round(time.perf_counter() - start, 1)
        print(f"  U-Net: {entry['unet_s']} s", flush=True)

        outlines = {}
        for size in SAM_SIZES:
            _, _, config = SIZES[size]
            sam = build_sam2(config, str(checkpoint(size)), device="cpu")
            predictor = SAM2ImagePredictor(sam)

            start = time.perf_counter()
            predictor.set_image(image)
            encode = time.perf_counter() - start

            box = np.array([width * 0.4, height * 0.4, width * 0.45, height * 0.45], dtype=np.float32)
            prompt_times = []
            for _ in range(5):
                start = time.perf_counter()
                predictor.predict(box=box, multimask_output=True)
                prompt_times.append(time.perf_counter() - start)

            start = time.perf_counter()
            with keras.device("cpu"):
                polygons, _, boxes = sef.predict_with_box_prompts(image, unet, sam)
            polygons, _, _ = sef.remove_nested_polygons(polygons, boxes)
            detection = time.perf_counter() - start

            outlines[size] = polygons
            entry[size] = {
                "sam_encoding_s": round(encode, 1),
                "one_prompt_s": round(statistics.median(prompt_times), 2),
                "detection_s": round(detection, 1),
                "specimens": len(polygons),
            }
            print(f"  SAM {size:5s}: encoding {encode:5.1f} s, one prompt "
                  f"{entry[size]['one_prompt_s']:.2f} s, whole detection {detection:5.1f} s, "
                  f"{len(polygons)} specimens", flush=True)
            del sam, predictor

        pairs = match_specimens(outlines["large"], outlines["tiny"])
        entry["tiny_vs_large"] = {
            "matched": f"{len(pairs)} of {len(outlines['large'])}",
            "median_outline_iou": round(statistics.median([iou for _, _, iou in pairs]), 3) if pairs else None,
        }
        print(f"  Tiny vs Large: {entry['tiny_vs_large']['matched']} specimens matched, "
              f"median outline IoU {entry['tiny_vs_large']['median_outline_iou']}", flush=True)
        results["images"].append(entry)

    print(f"\nCPU: {results['cpu']}, {results['cpu_threads']} threads")
    print("Paste this line back:")
    print(json.dumps(results))


def unet_checkpoint():
    """The U-Net checkpoint, downloaded from the address the web app uses (read from
    web_app.py, so this script does not need Gradio installed)."""
    from urllib.request import urlretrieve
    from zipfile import is_zipfile

    import ast

    tree = ast.parse((ROOT / "web_app.py").read_text(encoding="utf-8"))
    url = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
               and any(getattr(target, "id", None) == "UNET_URL" for target in node.targets))
    directory = Path(os.environ.get("SEF_MODEL_DIR", Path.home() / ".cache" / "segmenteveryforam"))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "best_val_loss.keras"
    if not is_zipfile(path):
        print("Downloading the U-Net ...", flush=True)
        pending = path.with_suffix(".part")
        urlretrieve(url, pending)
        pending.replace(path)
    return path


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    import platform
    return platform.processor() or platform.machine()


if __name__ == "__main__":
    main()
