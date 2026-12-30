"""Reference outlines, measurements and scale bars from SEF's Python, for testing the JavaScript port."""
import json
import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")
import numpy as np
import pandas as pd
from PIL import Image
from rasterio.features import rasterize, shapes
from rasterio.transform import Affine
from shapely.geometry import shape

import segmenteveryforam as sef
from segmenteveryforam.mask_io import polygons_to_labels

REPO = "/home/claude/segmenteveryforam"
OUT = "/home/claude/webtest/ref"
os.makedirs(OUT, exist_ok=True)


def traced(labels):
    """Each label's outline as predict_with_box_prompts makes it: pixel-edge polygon of the
    crop around the mask, largest part kept."""
    polygons = []
    for k in range(1, labels.max() + 1):
        ys, xs = np.nonzero(labels == k)
        y0, x0 = ys.min(), xs.min()
        crop = labels[y0:ys.max() + 1, x0:xs.max() + 1] == k
        parts = []
        for geometry, _ in shapes(crop.astype(np.uint8), mask=crop, transform=Affine.translation(x0 - 0.5, y0 - 0.5)):
            p = shape(geometry)
            if not p.is_valid:
                p = p.buffer(0)
            parts.extend(p.geoms if p.geom_type == "MultiPolygon" else [p])
        polygons.append(max(parts, key=lambda p: p.area))
    return polygons


def measure(polygons, image, ppm, metadata):
    grains = sef.polygons_to_grains(polygons, image=image)
    for g in grains:
        g.measure()
    data = sef.get_foram_morphometrics(sef.get_summary(grains, ppm), metadata=metadata)
    data["touches_edge"] = sef.touches_edge(polygons, image.shape, 2)
    return data


cases = {}
examples = json.load(open(f"{REPO}/examples/examples.json"))
for n in (1, 2):
    name = f"forams_example_{n}"
    image = sef.load_image(f"{REPO}/examples/{name}.jpg")
    stored = sef.read_polygons(f"{REPO}/examples/{name}.geojson")
    labels = polygons_to_labels(stored, image.shape)
    (p0, p1), um = examples[f"{name}.jpg"]["scale_bar_px"], examples[f"{name}.jpg"]["scale_bar_um"]
    ppm = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])) / (um * 1e-6)
    cases[name] = (image, labels, ppm, dict(image_path=f"{name}.jpg", image_id=name, sample_id=name, species="", depth_ccsf=None, Age_Ma=None))
d3 = "/mnt/user-data/uploads/Downloads/SEF_forams_example_3"
log = json.load(open(f"{d3}/processing_log.json"))
image3 = sef.load_image(f"{REPO}/examples/forams_example_3.jpg")
labels3 = np.asarray(Image.open(f"{d3}/forams_example_3_labels.png")).astype(np.int32)
cases["forams_example_3"] = (image3, labels3, log["calibration"]["pixels_per_meter"],
                             dict(image_path="forams_example_3.jpg", **log["sample"]))

summary = {}
for name, (image, labels, ppm, metadata) in cases.items():
    polygons = traced(labels)
    data = measure(polygons, image, ppm, metadata)
    data.to_csv(f"{OUT}/{name}_ref.csv", index=False)
    labels.astype(np.uint16).tofile(f"{OUT}/{name}_labels.u16")
    image.astype(np.uint8).tofile(f"{OUT}/{name}_rgb.u8")
    bars = sef.find_scale_bars(image)
    summary[name] = dict(height=int(image.shape[0]), width=int(image.shape[1]), ppm=ppm, specimens=int(labels.max()),
                         metadata={k: v for k, v in metadata.items() if k != "image_path"},
                         scale_bars=[dict(points=[list(map(float, p)) for p in b["points"]], length_px=float(b["length_px"]),
                                          ticks=int(b["ticks"]), score=float(b["score"])) for b in bars])
    print(name, image.shape[:2], "specimens", labels.max(), "| scale bars", [(b["points"], b["ticks"]) for b in bars[:2]])
json.dump(summary, open(f"{OUT}/cases.json", "w"), indent=1)

# Sanity: the example 3 reference against the desktop app's own CSV.
desk = pd.read_csv(f"{d3}/foram_data.csv")
ref = pd.read_csv(f"{OUT}/forams_example_3_ref.csv")
num = [c for c in desk.columns if desk[c].dtype.kind == "f"]
rel = ((ref[num] - desk[num]).abs() / desk[num].abs().clip(lower=1e-12)).max()
print("ex3 reference vs desktop CSV, max relative difference per column:")
print(rel.sort_values(ascending=False).head(6).to_string())
