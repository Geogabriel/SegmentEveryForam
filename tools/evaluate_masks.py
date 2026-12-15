"""Compare SEF's specimen outlines with reference outlines (for example traced in ImageJ).

Usage, from the repository folder:

    python tools/evaluate_masks.py --sef SEF_sample.zip --reference reference_rois.zip

``--sef`` takes the ZIP that SEF's Export makes (it holds ``specimens.geojson``
and the calibration), or a ``specimens.geojson`` / ``specimen_labels.tif``.
``--reference`` takes an ImageJ ROI zip (ROI Manager → More → Save), a label
image (each specimen a different value), or a black-and-white mask (separate
specimens found by connectivity). Repeat both for several images, in the same
order, to get one combined result.

It reports:

- detection: specimens matched (IoU ≥ 0.5 by default, one-to-one), missed
  (false negatives) and extra (false positives), with precision, recall and F1;
- outline overlap of the matched pairs: IoU and Dice;
- measurement agreement of the matched pairs: area, maximum and minimum Feret
  diameter, perimeter and circularity, all measured the same way on both
  outlines (so differences come from the outlines, not the formulas), as
  median and mean percentage difference and Lin's concordance correlation.

Outputs in ``--out`` (default ``evaluation``): ``matches.csv`` (one row per
specimen), ``summary.json`` and ``agreement.png`` (SEF against reference, with
the 1:1 line). Sizes are in µm when the calibration is known (read from the
SEF ZIP, or given with ``--pixels-per-um``), otherwise in pixels.

``--exclude-edge`` leaves out specimens touching the image border on both
sides, like ImageJ's "Exclude on edges"; it needs the image size, read from the
SEF ZIP or given with ``--image``.
"""
import argparse
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MEASURES = {  # name in the output: (label, unit power: 1 for lengths, 2 for areas, 0 for ratios)
    "area": ("Area", 2),
    "max_feret": ("Maximum Feret diameter", 1),
    "min_feret": ("Minimum Feret diameter", 1),
    "perimeter": ("Perimeter", 1),
    "circularity": ("Circularity", 0),
}


def read_sef(path):
    """SEF outlines, plus (pixels per µm, image shape) when the input carries them."""
    from segmenteveryforam import mask_io

    path = Path(path)
    if path.suffix.lower() == ".zip" and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            outline = next((name for name in names if name.endswith("specimens.geojson")), None)
            if outline is None:
                sys.exit(f"{path.name} has no specimens.geojson. Export it again with SEF 0.6.1 or later "
                         "(older exports hold only per-specimen crops).")
            features = json.loads(archive.read(outline))
            from shapely.geometry import shape
            polygons = [shape(feature["geometry"]) for feature in features["features"]]
            ppu, image_shape = None, None
            log_name = next((name for name in names if name.endswith("processing_log.json")), None)
            if log_name:
                log = json.loads(archive.read(log_name))
                ppu = (log.get("calibration") or {}).get("pixels_per_um")
                image = log.get("image") or {}
                if image.get("height") and image.get("width"):
                    image_shape = (image["height"], image["width"])
            return polygons, ppu, image_shape
    return mask_io.read_outlines(path), None, None


def touches_edge(polygon, shape, margin=2):
    x0, y0, x1, y1 = polygon.bounds
    height, width = shape[:2]
    return x0 < margin - 0.5 or y0 < margin - 0.5 or x1 > width - 0.5 - margin or y1 > height - 0.5 - margin


def match(sef, reference, threshold=0.5):
    """One-to-one matches maximising IoU (Hungarian algorithm); pairs below threshold are not matches.

    Returns a list of (sef index, reference index, IoU).
    """
    from scipy.optimize import linear_sum_assignment
    from shapely.strtree import STRtree

    iou = np.zeros((len(sef), len(reference)))
    if len(sef) and len(reference):
        tree = STRtree(reference)
        for i, polygon in enumerate(sef):
            for j in tree.query(polygon):
                other = reference[j]
                inter = polygon.intersection(other).area
                if inter:
                    iou[i, j] = inter / (polygon.area + other.area - inter)
    rows, cols = linear_sum_assignment(-iou) if iou.size else ([], [])
    return [(int(i), int(j), float(iou[i, j])) for i, j in zip(rows, cols) if iou[i, j] >= threshold]


def measure(polygon):
    from segmenteveryforam.interactions import measure_feret, measure_perimeter

    feret = measure_feret(polygon)
    perimeter = measure_perimeter(polygon)
    return {"area": polygon.area, "max_feret": feret["max_feret_length"], "min_feret": feret["min_feret_length"],
            "perimeter": perimeter, "circularity": 4 * math.pi * polygon.area / perimeter ** 2 if perimeter else np.nan}


def concordance(x, y):
    """Lin's concordance correlation coefficient: 1 means perfect agreement on the 1:1 line."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2:
        return float("nan")
    covariance = np.mean((x - x.mean()) * (y - y.mean()))
    return float(2 * covariance / (x.var() + y.var() + (x.mean() - y.mean()) ** 2))


def evaluate(pairs, threshold=0.5, exclude_edge=False):
    """pairs: list of (image name, SEF polygons, reference polygons, pixels per µm or None, shape or None)."""
    import pandas as pd

    rows, counts = [], {"sef": 0, "reference": 0, "matched": 0}
    for name, sef, reference, ppu, shape in pairs:
        if exclude_edge:
            if shape is None:
                sys.exit("--exclude-edge needs the image size: use SEF's ZIP export or give --image.")
            sef = [p for p in sef if not touches_edge(p, shape)]
            reference = [p for p in reference if not touches_edge(p, shape)]
        found = match(sef, reference, threshold)
        counts["sef"] += len(sef)
        counts["reference"] += len(reference)
        counts["matched"] += len(found)
        matched_sef = {i for i, _, _ in found}
        matched_ref = {j for _, j, _ in found}
        scale = (1.0 / ppu) if ppu else 1.0
        for i, j, iou in found:
            a, b = measure(sef[i]), measure(reference[j])
            row = {"image": name, "status": "matched", "sef_id": i + 1, "reference_id": j + 1,
                   "iou": iou, "dice": 2 * iou / (1 + iou)}
            for key, (_, power) in MEASURES.items():
                row[f"sef_{key}"] = a[key] * scale ** power
                row[f"reference_{key}"] = b[key] * scale ** power
            rows.append(row)
        rows += [{"image": name, "status": "extra (not in reference)", "sef_id": i + 1}
                 for i in range(len(sef)) if i not in matched_sef]
        rows += [{"image": name, "status": "missed (in reference only)", "reference_id": j + 1}
                 for j in range(len(reference)) if j not in matched_ref]
    table = pd.DataFrame(rows)
    matched = table[table.status == "matched"] if len(table) else table
    precision = counts["matched"] / counts["sef"] if counts["sef"] else float("nan")
    recall = counts["matched"] / counts["reference"] if counts["reference"] else float("nan")
    summary = {
        "iou_threshold": threshold, "exclude_edge": exclude_edge,
        "units": "µm" if all(p[3] for p in pairs) else "pixels",
        "specimens": {"sef": counts["sef"], "reference": counts["reference"], "matched": counts["matched"],
                      "extra": counts["sef"] - counts["matched"], "missed": counts["reference"] - counts["matched"]},
        "detection": {"precision": precision, "recall": recall,
                      "f1": 2 * precision * recall / (precision + recall) if precision + recall else float("nan")},
        "overlap": {"median_iou": float(matched.iou.median()) if len(matched) else None,
                    "mean_iou": float(matched.iou.mean()) if len(matched) else None,
                    "median_dice": float(matched.dice.median()) if len(matched) else None},
        "agreement": {},
    }
    for key, (label, _) in MEASURES.items():
        if not len(matched):
            break
        sef_values, ref_values = matched[f"sef_{key}"].to_numpy(), matched[f"reference_{key}"].to_numpy()
        difference = 100 * (sef_values - ref_values) / ref_values
        summary["agreement"][key] = {
            "label": label,
            "median_difference_percent": float(np.median(difference)),
            "mean_difference_percent": float(np.mean(difference)),
            "median_absolute_difference_percent": float(np.median(np.abs(difference))),
            "concordance": concordance(sef_values, ref_values),
        }
    return table, summary


def plot(table, summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matched = table[table.status == "matched"]
    keys = list(MEASURES)
    figure, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.4), constrained_layout=True)
    unit = summary["units"]
    for axis, key in zip(axes, keys):
        label, power = MEASURES[key]
        x, y = matched[f"reference_{key}"], matched[f"sef_{key}"]
        axis.scatter(x, y, s=12, color="#0f766e", alpha=0.8, linewidths=0)
        if len(x):
            low, high = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
            pad = 0.05 * (high - low or 1)
            axis.plot([low - pad, high + pad], [low - pad, high + pad], color="#6b7280", lw=1)
            axis.set_xlim(low - pad, high + pad)
            axis.set_ylim(low - pad, high + pad)
        suffix = "" if power == 0 else f" ({unit}{'²' if power == 2 else ''})"
        axis.set_title(label, fontsize=10)
        axis.set_xlabel("Reference" + suffix, fontsize=9)
        axis.set_ylabel("SEF" + suffix, fontsize=9)
        stats = summary["agreement"].get(key)
        if stats:
            axis.text(0.03, 0.97, f"median {stats['median_difference_percent']:+.1f}%\nCCC {stats['concordance']:.3f}",
                      transform=axis.transAxes, va="top", fontsize=8)
        axis.set_aspect("equal", adjustable="box")
        axis.tick_params(labelsize=8)
    detection = summary["detection"]
    figure.suptitle(f"SEF vs reference: {summary['specimens']['matched']} matched, "
                    f"precision {detection['precision']:.2f}, recall {detection['recall']:.2f}, "
                    f"median IoU {summary['overlap']['median_iou'] or float('nan'):.2f}", fontsize=10)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sef", action="append", required=True, help="SEF export ZIP, specimens.geojson or label TIFF")
    parser.add_argument("--reference", action="append", required=True,
                        help="ImageJ ROI zip, label image or black-and-white mask")
    parser.add_argument("--image", action="append", help="the photo (only for its size, with --exclude-edge)")
    parser.add_argument("--pixels-per-um", type=float, help="calibration, when the SEF input does not carry it")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU needed to count as the same specimen (0.5)")
    parser.add_argument("--exclude-edge", action="store_true", help="leave out specimens touching the image border")
    parser.add_argument("--out", default="evaluation", help="output folder (evaluation)")
    args = parser.parse_args(argv)
    if len(args.sef) != len(args.reference):
        parser.error("Give one --reference for each --sef, in the same order.")
    if args.image and len(args.image) != len(args.sef):
        parser.error("Give one --image for each --sef, or none.")

    pairs = []
    for k, (sef_path, ref_path) in enumerate(zip(args.sef, args.reference)):
        from segmenteveryforam import mask_io

        sef, ppu, shape = read_sef(sef_path)
        if args.image:
            shape = mask_io.read_image_array(args.image[k]).shape[:2]
        reference = mask_io.read_outlines(ref_path)
        pairs.append((Path(sef_path).stem, sef, reference, args.pixels_per_um or ppu, shape))

    table, summary = evaluate(pairs, args.iou, args.exclude_edge)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "matches.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if summary["specimens"]["matched"]:
        plot(table, summary, out / "agreement.png")

    s, d = summary["specimens"], summary["detection"]
    print(f"\nSpecimens: {s['reference']} in the reference, {s['sef']} from SEF, {s['matched']} matched "
          f"(IoU ≥ {args.iou}), {s['missed']} missed, {s['extra']} extra")
    print(f"Detection: precision {d['precision']:.3f}, recall {d['recall']:.3f}, F1 {d['f1']:.3f}")
    if s["matched"]:
        o = summary["overlap"]
        print(f"Outline overlap: median IoU {o['median_iou']:.3f}, median Dice {o['median_dice']:.3f}")
        print(f"Agreement (SEF vs reference, units: {summary['units']}):")
        for key, stats in summary["agreement"].items():
            print(f"  {stats['label']:24s} median {stats['median_difference_percent']:+6.1f}%   "
                  f"median |diff| {stats['median_absolute_difference_percent']:5.1f}%   CCC {stats['concordance']:.3f}")
    print(f"\nWrote {out / 'matches.csv'}, {out / 'summary.json'}" + (f" and {out / 'agreement.png'}" if s["matched"] else ""))


if __name__ == "__main__":
    main()
