"""Compare SAM 2.1 model sizes on the same images.

Runs the full box-prompt segmentation (U-Net, then SAM 2.1 box prompts, then
the nested-mask filter) with each SAM 2.1 size: tiny, small, base+ and large.
Large is the reference. For every image and size it reports:

- how many specimens were found, and how many match a large-model specimen;
- the outline agreement with large (IoU of matched specimens);
- the % difference in area, equivalent diameter and major axis;
- the time per image (median of repeats) and the peak GPU memory.

Needs a CUDA GPU and SAM 2 installed, for example a Colab T4 runtime. Usage,
from the repository root::

    python tools/compare_sam_sizes.py                  # the example images
    python tools/compare_sam_sizes.py my_image.jpg ... # your own images

Checkpoints are downloaded to ``SEF_MODEL_DIR`` (default
``~/.cache/segmenteveryforam``). Results are written to
``sam_size_comparison/``: ``summary.csv`` (one row per image and size),
``specimens.csv`` (one row per matched specimen) and one GeoJSON file of
masks per image and size, for a closer look.
"""

import argparse
import math
import os
import statistics
import sys
import time
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

UNET = ROOT / "models" / "best_val_loss.keras"
DEFAULT_IMAGES = [
    ROOT / "examples" / "forams_example_1.jpg",
    ROOT / "examples" / "forams_example_2.jpg",
    ROOT / "docs" / "source" / "_static" / "images" / "g_ruber_original.jpeg",
    ROOT / "docs" / "source" / "_static" / "images" / "g_bulloides_original.jpeg",
]
# Checkpoint file and config for each SAM 2.1 size, largest first.
SIZES = {
    "large": ("sam2.1-hiera-large", "sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
    "base_plus": ("sam2.1-hiera-base-plus", "sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
    "small": ("sam2.1-hiera-small", "sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
    "tiny": ("sam2.1-hiera-tiny", "sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
}


def checkpoint(size):
    """Download a SAM 2.1 checkpoint if it is not cached yet."""
    repo, name, _ = SIZES[size]
    directory = Path(os.environ.get("SEF_MODEL_DIR", Path.home() / ".cache" / "segmenteveryforam"))
    path = directory / name
    if not path.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} ...", flush=True)
        pending = path.with_suffix(".part")
        urlretrieve(f"https://huggingface.co/facebook/{repo}/resolve/main/{name}", pending)
        pending.replace(path)
    return path


def match_specimens(reference, candidate, min_iou=0.5):
    """Pair each candidate mask with the reference mask it overlaps best.

    Pairs are chosen greedily from the highest IoU down, each mask used once,
    and kept only when their IoU is at least ``min_iou``.

    Returns
    -------
    pairs : list of (int, int, float)
        Reference index, candidate index and IoU of each pair.
    """
    from shapely.strtree import STRtree

    if not reference or not candidate:
        return []
    tree = STRtree(reference)
    options = []
    for j, polygon in enumerate(candidate):
        for i in tree.query(polygon):
            other = reference[i]
            union = polygon.union(other).area
            if union > 0:
                iou = polygon.intersection(other).area / union
                if iou >= min_iou:
                    options.append((iou, int(i), j))
    used_reference, used_candidate, pairs = set(), set(), []
    for iou, i, j in sorted(options, reverse=True):
        if i not in used_reference and j not in used_candidate:
            used_reference.add(i)
            used_candidate.add(j)
            pairs.append((i, j, iou))
    return sorted(pairs)


def shape_measures(polygon):
    """Area, equivalent diameter and major axis length, all in pixels."""
    from skimage.measure import regionprops
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    x0, y0, x1, y1 = polygon.bounds
    x0, y0 = math.floor(x0), math.floor(y0)
    width, height = math.ceil(x1) - x0 + 1, math.ceil(y1) - y0 + 1
    mask = rasterize([polygon], out_shape=(height, width),
                     transform=Affine.translation(x0, y0)).astype(np.uint8)
    props = regionprops(mask)
    major = props[0].axis_major_length if props else float("nan")
    return {"area_px": polygon.area,
            "equivalent_diameter_px": 2 * math.sqrt(polygon.area / math.pi),
            "major_axis_px": major}


def save_masks(polygons, path):
    """Save masks as GeoJSON in image pixel coordinates (as the web app does)."""
    import json
    from shapely.geometry import mapping

    features = [{"type": "Feature", "properties": {"specimen": index}, "geometry": mapping(polygon)}
                for index, polygon in enumerate(polygons, start=1)]
    Path(path).write_text(json.dumps({"type": "FeatureCollection", "features": features}))


def percent_difference(value, reference):
    return 100 * (value - reference) / reference if reference else float("nan")


def segment(image, unet, sam, repeats):
    """Segment one image ``repeats`` times; return the masks and the median time."""
    import torch
    import segmenteveryforam as sef

    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        started = time.perf_counter()
        found, _, _ = sef.predict_with_box_prompts(image, unet, sam)
        polygons, _, nested = sef.remove_nested_polygons(found)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
    return polygons, len(nested), statistics.median(times)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="*", type=Path, help="images to compare (default: the examples)")
    parser.add_argument("--sizes", nargs="+", choices=list(SIZES), default=list(SIZES),
                        help="SAM sizes to run; large is always run as the reference")
    parser.add_argument("--repeats", type=int, default=3, help="timed runs per image (median is reported)")
    parser.add_argument("--output", type=Path, default=Path("sam_size_comparison"))
    args = parser.parse_args(argv)

    # Run Keras on PyTorch, as the notebooks and web app do. Set here rather than
    # at import, so importing this module (for example in tests) changes nothing.
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import pandas as pd
    import torch
    from sam2.build_sam import build_sam2

    import segmenteveryforam as sef

    if not torch.cuda.is_available():
        sys.exit("A CUDA GPU is needed. In Colab, choose Runtime > Change runtime type > T4 GPU.")
    images = args.images or [path for path in DEFAULT_IMAGES if path.exists()]
    sizes = ["large"] + [size for size in args.sizes if size != "large"]
    args.output.mkdir(parents=True, exist_ok=True)

    unet = sef.load_unet(UNET)
    loaded = {path: sef.load_image(str(path)) for path in images}
    print(f"GPU: {torch.cuda.get_device_name(0)}; {len(images)} images; sizes: {', '.join(sizes)}")

    results = {}  # (image, size) -> polygons
    summary, specimens = [], []
    for size in sizes:
        _, _, config = SIZES[size]
        path = checkpoint(size)
        sam = build_sam2(config, str(path), device="cuda")
        # Warm up once so start-up costs are not counted in the timings.
        segment(next(iter(loaded.values())), unet, sam, 1)
        torch.cuda.reset_peak_memory_stats()
        for image_path, image in loaded.items():
            polygons, nested, seconds = segment(image, unet, sam, args.repeats)
            results[image_path, size] = polygons
            save_masks(polygons, args.output / f"{image_path.stem}_{size}.geojson")
            reference = results[image_path, "large"]
            pairs = match_specimens(reference, polygons)
            row = {"image": image_path.name, "sam_size": size, "checkpoint_mb": round(path.stat().st_size / 1e6),
                   "specimens": len(polygons), "nested_dropped": nested,
                   "matched_to_large": len(pairs), "missed_vs_large": len(reference) - len(pairs),
                   "extra_vs_large": len(polygons) - len(pairs), "seconds_per_image": round(seconds, 2)}
            differences = {"iou": [], "area": [], "equivalent_diameter": [], "major_axis": []}
            for i, j, iou in pairs:
                ref, new = shape_measures(reference[i]), shape_measures(polygons[j])
                entry = {"image": image_path.name, "sam_size": size, "large_specimen": i + 1,
                         "specimen": j + 1, "iou": round(iou, 4)}
                differences["iou"].append(iou)
                for name in ("area", "equivalent_diameter", "major_axis"):
                    key = "major_axis_px" if name == "major_axis" else f"{name}_px"
                    difference = percent_difference(new[key], ref[key])
                    differences[name].append(difference)
                    entry[f"{name}_diff_pct"] = round(difference, 3)
                specimens.append(entry)
            if pairs:
                row["mean_iou"] = round(float(np.mean(differences["iou"])), 4)
                row["min_iou"] = round(float(np.min(differences["iou"])), 4)
                for name in ("area", "equivalent_diameter", "major_axis"):
                    values = np.abs(differences[name])
                    row[f"mean_abs_{name}_diff_pct"] = round(float(np.mean(values)), 3)
                    row[f"max_abs_{name}_diff_pct"] = round(float(np.max(values)), 3)
            summary.append(row)
            print(f"{size:>9} | {image_path.name}: {len(polygons)} specimens, "
                  f"{len(pairs)}/{len(reference)} matched to large, "
                  f"mean IoU {row.get('mean_iou', float('nan')):.3f}, {seconds:.2f} s", flush=True)
        peak = torch.cuda.max_memory_allocated() / 1e9
        for row in summary:
            if row["sam_size"] == size:
                row["peak_gpu_memory_gb"] = round(peak, 2)
        del sam
        torch.cuda.empty_cache()

    table = pd.DataFrame(summary)
    table.to_csv(args.output / "summary.csv", index=False)
    pd.DataFrame(specimens).to_csv(args.output / "specimens.csv", index=False)
    columns = ["sam_size", "specimens", "matched_to_large", "missed_vs_large", "extra_vs_large",
               "mean_iou", "min_iou", "mean_abs_area_diff_pct", "max_abs_area_diff_pct",
               "mean_abs_equivalent_diameter_diff_pct", "seconds_per_image", "peak_gpu_memory_gb"]
    overall = table.groupby("sam_size", sort=False).agg(
        {column: "sum" if column in {"specimens", "matched_to_large", "missed_vs_large", "extra_vs_large"}
         else ("min" if column.startswith("min") else ("max" if column.startswith("max") else "mean"))
         for column in columns[1:] if column in table})
    print("\nAll images (sums of counts; mean IoU and mean differences averaged over images):")
    print(overall.round(3).to_string())
    print(f"\nSaved {args.output / 'summary.csv'}, {args.output / 'specimens.csv'} and the masks.")


if __name__ == "__main__":
    main()
