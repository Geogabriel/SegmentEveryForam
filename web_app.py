"""Run the SegmentEveryForam browser interface, on a GPU or on the CPU of any computer."""

import hashlib
import json
import functools
import math
import os
import time
import re
from functools import lru_cache
from pathlib import Path
from shutil import make_archive, rmtree
from tempfile import TemporaryDirectory, mkdtemp
from urllib.request import urlretrieve
from uuid import uuid4
from zipfile import is_zipfile

# Run Keras on PyTorch unless KERAS_BACKEND is already set. PyTorch gives the
# same results as TensorFlow with load_unet and is about twice as fast. This
# must happen before Keras is first imported.
os.environ.setdefault("KERAS_BACKEND", "torch")

# Hugging Face sets SPACE_ID inside a Space. On a ZeroGPU Space the main process
# has no GPU: PyTorch only emulates CUDA there, for plain PyTorch models moved with
# .to("cuda"). Keras would create its weights directly on CUDA, which the emulation
# does not cover and which breaks CUDA for every later GPU call. So Keras starts on
# the CPU, and the U-Net is built on the real GPU inside the GPU functions.
ON_SPACE = bool(os.environ.get("SPACE_ID"))
if ON_SPACE:
    os.environ.setdefault("KERAS_TORCH_DEVICE", "cpu")

try:  # the `spaces` package exists on Hugging Face Spaces
    import spaces

    gpu = spaces.GPU  # no effect outside ZeroGPU
except ImportError:
    def gpu(*args, **kwargs):
        """Stand-in for spaces.GPU outside Hugging Face: leaves the function unchanged."""
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda function: function

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402


UNET_URL = (
    "https://raw.githubusercontent.com/Geogabriel/SegmentEveryForam/"
    "1f311172938d2265de0b2d54f05d1244f619057b/models/best_val_loss.keras"
)
SAM_URL = (
    "https://huggingface.co/facebook/sam2.1-hiera-large/resolve/main/"
    "sam2.1_hiera_large.pt"
)
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
# SAM 2.1 sizes the app can use: checkpoint file, download address and config.
# Large runs on a GPU. On a CPU, Tiny is the default: on example 3 it found the
# same 36 specimens as Large (median outline IoU 0.987) and detection took 16.7 s
# instead of 27.4 s on a 14-thread laptop. Set SEF_SAM_SIZE to choose another.
SAM_SIZES = {
    size: (f"sam2.1_hiera_{name}.pt",
           f"https://huggingface.co/facebook/sam2.1-hiera-{repo}/resolve/main/sam2.1_hiera_{name}.pt",
           f"configs/sam2.1/sam2.1_hiera_{config}.yaml")
    for size, name, repo, config in (("large", "large", "large", "l"), ("base_plus", "base_plus", "base-plus", "b+"),
                                     ("small", "small", "small", "s"), ("tiny", "tiny", "tiny", "t"))
}
COLORS = [(74, 222, 167), (255, 172, 80), (115, 173, 255), (234, 151, 226)]
REVIEW = "Inspect masks"
ADD = "Add a missed specimen"
BOX = "Add a specimen with a box"
REMOVE = "Remove a mask"
MERGE = "Merge two masks"
FIX = "Fix a mask (brush and eraser)"
CALIBRATE = "Mark scale-bar endpoints"
TAG = "Tag specimens with a class"
ZOOM = "Zoom in where you click"
SPLIT = "Split touching specimens"
# Classes offered for tagging; users can add their own, such as species names.
DEFAULT_CLASSES = ["planktic", "benthic", "fragment", "other"]
CLASS_COLORS = [(0, 190, 170), (240, 130, 40), (90, 140, 255), (220, 90, 200), (150, 200, 60),
                (230, 70, 70), (150, 110, 230), (170, 120, 70), (60, 200, 230), (240, 200, 60)]
UNTAGGED_COLOR = (160, 160, 160)
# Example images, with their scale bars and (optionally) stored masks, so
# visitors can try the app without their own image.
EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
HIGHLIGHT = (255, 214, 0)
# Columns shown in the measurement table: get_foram_morphometrics column,
# heading, and whether the value is an area, a length or a ratio.
TABLE_COLUMNS = [
    ("area_mm2", "Area", "area"),
    ("perimeter_mm", "Perimeter", "length"),
    ("major_diameter_mm", "Major axis", "length"),
    ("minor_diameter_mm", "Minor axis", "length"),
    ("max_feret_diameter_mm", "Max Feret", "length"),
    ("min_feret_diameter_mm", "Min Feret", "length"),
    ("equivalent_diameter_mm", "Eq. diameter", "length"),
    ("aspect_ratio", "Aspect ratio", "ratio"),
    ("circularity", "Circularity", "ratio"),
    ("roundness", "Roundness", "ratio"),
]


def checkpoint(directory, name, url, valid):
    path = directory / name
    if not valid(path):
        with TemporaryDirectory(dir=directory) as temp:
            pending = Path(temp) / name
            urlretrieve(url, pending)
            if not valid(pending):
                raise gr.Error(f"The download for {name} is incomplete or invalid.")
            pending.replace(path)
    return path


MODEL_INFO = {}


@lru_cache(maxsize=1)
def device():
    """ "cuda" on a Hugging Face Space or when PyTorch can see a CUDA GPU, otherwise "cpu"."""
    if ON_SPACE:
        return "cuda"
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def sam_size():
    """The SAM 2.1 size in use: SEF_SAM_SIZE if set, else Large on a GPU and Tiny on a CPU."""
    size = os.environ.get("SEF_SAM_SIZE", "").strip().lower().replace("+", "_plus") or (
        "large" if device() == "cuda" else "tiny")
    if size not in SAM_SIZES:
        raise gr.Error(f"SEF_SAM_SIZE must be one of {', '.join(SAM_SIZES)}, not {size!r}.")
    return size


@lru_cache(maxsize=1)
def checkpoints():
    """Download the U-Net and SAM 2.1 checkpoints once and record their checksums."""
    import segmenteveryforam as sef

    directory = Path(os.environ.get("SEF_MODEL_DIR", Path.home() / ".cache" / "segmenteveryforam"))
    directory.mkdir(parents=True, exist_ok=True)
    name, url, config = SAM_SIZES[sam_size()]
    unet_path = checkpoint(directory, "best_val_loss.keras", UNET_URL, is_zipfile)
    sam_path = checkpoint(directory, name, url, is_zipfile)
    MODEL_INFO.update(
        unet={**sef.describe_file(unet_path), "url": UNET_URL},
        sam={**sef.describe_file(sam_path), "url": url, "config": config, "size": sam_size()},
        device=device(),
    )
    return unet_path, sam_path


@lru_cache(maxsize=1)
def sam_model():
    """SAM 2.1 on the device in use. On a ZeroGPU Space, call it only inside a GPU function."""
    from sam2.build_sam import build_sam2

    _, sam_path = checkpoints()
    return build_sam2(SAM_SIZES[sam_size()][2], str(sam_path), device=device())


@lru_cache(maxsize=1)
def unet_model():
    """The U-Net, on the device in use. On a ZeroGPU Space, call it only inside a GPU function."""
    import keras

    import segmenteveryforam as sef

    unet_path, _ = checkpoints()
    with keras.device(device()):
        return sef.load_unet(unet_path)


_MODEL_LOCK = __import__("threading").Lock()


def models():
    """The U-Net and SAM, on the device in use (built once, even when two threads ask at once)."""
    with _MODEL_LOCK:
        return unet_model(), sam_model()


# Away from the Space, the app keeps SAM's encoding of the current image, so each
# click asks SAM only for a mask (about 0.05 s on a laptop CPU with Tiny) instead
# of encoding the whole image again (1.4 s with Tiny, 8 s with Large). On a
# ZeroGPU Space each GPU call runs in a fresh worker, so nothing can be kept.
_ENCODED = {}


def image_key(image):
    return hashlib.sha1(np.ascontiguousarray(image).data).hexdigest()


def encoded_predictor(image, encode=True):
    """A SAM predictor holding the image's encoding, kept for the next click when possible."""
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    key = image_key(image) if not ON_SPACE else None
    if key is not None and key in _ENCODED:
        predictor = _ENCODED[key]
        if encode and not getattr(predictor, "_is_image_set", False):
            predictor.set_image(image)  # a detection that stopped before encoding
        return predictor
    predictor = SAM2ImagePredictor(sam_model())
    if encode:
        predictor.set_image(image)
    if key is not None:
        _ENCODED.clear()  # keep only the latest image
        _ENCODED[key] = predictor
    return predictor


# GPU time reserved per step on ZeroGPU, set from measurements on the Space
# (RTX PRO 6000 half GPU, Dec 2026): detection took 4.3-7.2 s for 0.7-2.8 MP
# images, about 3 s of it loading the models; a click or box prompt took
# 0.3-5.4 s as the user waited. ZeroGPU charges the time actually used, but a
# step only starts when the visitor has the reserved time left, and shorter
# reservations get better queue priority.
PROMPT_SECONDS = 10


def detection_seconds(image):
    """GPU time to reserve for detection: 20 s, plus 2 s per megapixel above 2.5 MP, up to 90 s."""
    megapixels = image.shape[0] * image.shape[1] / 1e6
    return int(min(90, max(20, 15 + 2 * megapixels)))


# Names in the processing log for the timing of the detection step. The Space
# keeps its original names, so its logs stay comparable with earlier ones; on
# your own computer (GPU or CPU) the neutral names are used.
TIMING_KEY = "gpu_timing" if ON_SPACE else "detection_timing"
STEP_SECONDS = "gpu_step_s" if ON_SPACE else "detection_s"


@gpu(duration=detection_seconds)
def detect_specimens(image):
    """Run the U-Net and SAM box prompts on one image (the GPU step of segmentation).

    Returns plain arrays and polygons so a ZeroGPU worker can send them back.
    """
    import segmenteveryforam as sef

    import keras

    started = time.perf_counter()
    unet, sam = models()
    loaded = time.perf_counter()
    with keras.device(device()):  # Keras puts the U-Net's inputs on the same device
        report = {}
        found, prediction, boxes = sef.predict_with_box_prompts(
            image, unet, sam, report=report, predictor=encoded_predictor(image, encode=False))
    prediction = (np.clip(prediction, 0, 1) * 255).astype(np.uint8)  # 8-bit saves memory
    finished = time.perf_counter()
    # Time spent inside the GPU step, to size the ZeroGPU durations requested above.
    timing = {"device": gpu_name(), "sam_size": sam_size(), "model_loading_s": round(loaded - started, 2),
              "unet_and_sam_s": round(finished - loaded, 2), STEP_SECONDS: round(finished - started, 2),
              "megapixels": round(image.shape[0] * image.shape[1] / 1e6, 1),
              "oversized_masks_dropped": report.get("oversized_masks_dropped", 0)}
    print(f"[timing] detection {timing}", flush=True)
    return found, prediction, np.asarray(boxes, dtype=np.float32).reshape(-1, 4), timing


def gpu_name():
    """Name of the GPU in use, or "cpu"."""
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001 - timing must never break segmentation
        return "unknown"


def record_prompt_time(session, kind, seconds):
    """Keep how long each SAM prompt took, as the user saw it (including GPU allocation)."""
    session.setdefault("prompt_seconds", []).append((kind, round(seconds, 2)))
    print(f"[timing] {kind} prompt {seconds:.2f} s", flush=True)


def prompt_timing(session):
    """Summary of the SAM prompt times for the processing log."""
    times = [seconds for _, seconds in session.get("prompt_seconds", [])]
    if not times:
        return None
    return {"prompts": len(times), "mean_s": round(float(np.mean(times)), 2),
            "max_s": round(float(np.max(times)), 2),
            "by_kind": {kind: sum(1 for k, _ in session["prompt_seconds"] if k == kind)
                        for kind in sorted({k for k, _ in session["prompt_seconds"]})}}


@gpu(duration=PROMPT_SECONDS)
def sam_box_outline(image, box):
    """Ask SAM for the outline of the specimen inside a box (x0, y0, x1, y1)."""
    from segmenteveryforam.interactions import predict_from_prompts

    sx, sy = predict_from_prompts(encoded_predictor(image), box=list(box))
    if sx is None:
        return np.empty(0), np.empty(0)
    return np.asarray(sx, dtype=float), np.asarray(sy, dtype=float)


@gpu(duration=PROMPT_SECONDS)
def sam_outline(image, x, y):
    """Ask SAM for the outline of the specimen under one clicked point."""
    import segmenteveryforam as sef

    sx, sy, _ = sef.one_point_prompt(x, y, image, encoded_predictor(image))
    return np.asarray(sx, dtype=float), np.asarray(sy, dtype=float)


def label_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has only a small bitmap font.
        return ImageFont.load_default()


# Zooming shows part of the image, enlarged so it fills at least this many
# pixels across, and never zooms in further than a window this many pixels wide.
ZOOM_SHOWN_PX = 1400
ZOOM_MIN_WINDOW_PX = 80


def max_zoom(session):
    height, width = session["image"].shape[:2]
    return max(1.0, max(width, height) / ZOOM_MIN_WINDOW_PX)


def view_window(session):
    """The part of the image shown in Review masks, as (x0, y0, x1, y1, enlargement)."""
    height, width = session["image"].shape[:2]
    view = session.get("view")
    if not view or view["zoom"] <= 1:
        return 0, 0, width, height, 1
    zoom = min(view["zoom"], max_zoom(session))
    window_w, window_h = max(1, round(width / zoom)), max(1, round(height / zoom))
    cx, cy = view["center"]
    x0 = int(min(max(0, round(cx - window_w / 2)), width - window_w))
    y0 = int(min(max(0, round(cy - window_h / 2)), height - window_h))
    factor = max(1, ZOOM_SHOWN_PX / max(window_w, window_h))
    return x0, y0, x0 + window_w, y0 + window_h, factor


def image_point(session, x, y):
    """Image pixel under a click on the (possibly zoomed) Review masks picture."""
    x0, y0, _, _, factor = view_window(session)
    if factor == 1:
        return x0 + x, y0 + y
    return round(x0 + x / factor, 1), round(y0 + y / factor, 1)


def review_image(session, whole=False):
    """The image with every mask outlined and numbered; zoomed in when a zoom is set."""
    height, width = session["image"].shape[:2]
    x0, y0, x1, y1, factor = (0, 0, width, height, 1) if whole else view_window(session)
    canvas = Image.fromarray(session["image"][y0:y1, x0:x1]).convert("RGBA")
    if factor != 1:
        canvas = canvas.resize((round((x1 - x0) * factor), round((y1 - y0) * factor)), Image.Resampling.BICUBIC)

    def shown(coords):
        if factor == 1 and not x0 and not y0:
            return list(coords)
        return [((px - x0) * factor, (py - y0) * factor) for px, py in coords]

    # Scale labels and markers with the picture so they stay legible when it is
    # shrunk to fit the page.
    unit = max(1, round(max(canvas.size) / 1000))
    overlay = Image.new("RGBA", canvas.size)
    draw = ImageDraw.Draw(overlay)
    selected = session.get("selected")
    tags = current_tags(session)
    by_class = any(tags)
    margin = 50 / factor  # draw masks just outside the window too, so their outlines run off the edge

    def visible(polygon):
        bx0, by0, bx1, by1 = polygon.bounds
        return bx1 >= x0 - margin and bx0 <= x1 + margin and by1 >= y0 - margin and by0 <= y1 + margin

    for index, polygon in enumerate(session["polygons"]):
        if not visible(polygon):
            continue
        if by_class:  # once anything is tagged, colour masks by class
            color = class_color(session, tags[index]) if tags[index] else UNTAGGED_COLOR
        else:
            color = COLORS[index % len(COLORS)]
        if index == selected:
            outline, fill, width = (*HIGHLIGHT, 255), (*HIGHLIGHT, 90), 5 * unit
        else:
            outline, fill, width = (*color, 255), (*color, 65), 2 * unit
        draw.polygon(shown(polygon.exterior.coords), fill=fill, outline=outline, width=width)
        for ring in polygon.interiors:
            draw.polygon(shown(ring.coords), fill=(0, 0, 0, 0), outline=outline, width=width)
    marked = session.get("marked") or {}
    for index in marked.get("indices", []):
        if index < len(session["polygons"]) and visible(session["polygons"][index]):
            polygon = session["polygons"][index]
            color = (*MARK_COLORS[marked.get("kind", "filter")], 255)
            draw.polygon(shown(polygon.exterior.coords), outline=color, width=6 * unit)
    canvas = Image.alpha_composite(canvas, overlay).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = label_font(max(16 * unit, round(max(canvas.size) / 45)))
    for index, polygon in enumerate(session["polygons"], start=1):
        if visible(polygon):
            point = polygon.representative_point()
            draw.text(shown([(point.x, point.y)])[0], str(index), font=font, anchor="mm", fill="white",
                      stroke_width=2 * unit, stroke_fill="black")
    points = shown(session["points"])
    if len(points) == 2:
        draw.line(points, fill="yellow", width=3 * unit)
    radius = 5 * unit
    for x, y in points:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="yellow", outline="black", width=unit)
    corners = shown(session.get("box_points") or [])
    if len(corners) >= 2:  # the box so far: the rectangle around the clicked corners
        xs, ys = zip(*corners)
        draw.rectangle((min(xs), min(ys), max(xs), max(ys)), outline="cyan", width=2 * unit)
    for x, y in corners:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="cyan", outline="black", width=unit)
    return canvas


def valid_number(value):
    return value is not None and math.isfinite(value) and value > 0


def current_calibration(session, scale_um, pixels_per_meter):
    """Return pixels per meter from the known value or the scale bar, or None."""
    if valid_number(pixels_per_meter):
        return pixels_per_meter
    points = session["points"] if session else []
    if len(points) == 2 and valid_number(scale_um):
        return math.dist(*points) / (scale_um * 1e-6)
    return None


def pixel_measurements(session):
    """Measure each mask in pixels, reusing results for masks measured before."""
    import segmenteveryforam as sef

    cache = session.setdefault("measured", {})
    rows = []
    for polygon in session["polygons"]:
        key = polygon.wkb
        if key not in cache:
            grains = sef.polygons_to_grains([polygon], image=session["image"])
            cache[key] = grains[0].measure().to_dict() if grains else {}
        rows.append(cache[key])
    return rows


def measurement_data(session, ppm=None):
    """Morphometrics of the current masks, in millimetres (pixels without a calibration)."""
    import pandas as pd
    import segmenteveryforam as sef

    summary = pd.DataFrame(pixel_measurements(session)).reindex(
        columns=["area", "perimeter", "major_axis_length", "minor_axis_length", "max_feret_length",
                 "min_feret_length", "orientation", "centroid-0", "centroid-1"])
    # get_foram_morphometrics expects meters and reports millimetres. Without a
    # calibration, 1000 px per meter makes its millimetre columns pixels.
    meters_per_px = 1 / (ppm or 1000)
    summary["area"] *= meters_per_px ** 2
    for column in ["perimeter", "major_axis_length", "minor_axis_length", "max_feret_length", "min_feret_length"]:
        summary[column] *= meters_per_px
    return sef.get_foram_morphometrics(summary)


def measurement_table(session, scale_um=None, pixels_per_meter=None):
    """Build the measurement table, in millimetres once the scale is known."""
    import pandas as pd

    ppm = current_calibration(session, scale_um, pixels_per_meter)
    if session:
        # The summary and histogram reuse this, so they always describe the table
        # on screen, whatever order the browser's updates arrive in.
        session["table_ppm"] = ppm
    length, area = ("mm", "mm²") if ppm else ("px", "px²")
    units = {"area": f" ({area})", "length": f" ({length})", "ratio": ""}
    headings = ["#"] + [name + units[kind] for _, name, kind in TABLE_COLUMNS]
    if not session or not session["polygons"]:
        return gr.Dataframe(value=pd.DataFrame(columns=headings), label="Measurements")

    data = measurement_data(session, ppm)
    table = pd.DataFrame({"#": range(1, len(data) + 1)})
    tags = current_tags(session)
    if any(tags):
        table["Class"] = [name or "" for name in tags]
    edge = set(edge_specimens(session))
    if edge:
        table["Edge"] = ["yes" if index in edge else "" for index in range(len(data))]
    formats = {}
    for (column, _, kind), heading in zip(TABLE_COLUMNS, headings[1:]):
        if kind == "ratio":
            decimals = 3
        elif ppm:
            decimals = 5 if kind == "area" else 4
        else:
            decimals = 1
        table[heading] = data[column].to_numpy(dtype=float).round(decimals)
        formats[heading] = f"{{:.{decimals}f}}"
    selected = session.get("selected")
    styled = table.style.format(formats, na_rep="–").apply(
        lambda row: [f"background-color: rgba{(*HIGHLIGHT, 0.35)}" if row.name == selected else ""] * len(row),
        axis=1)
    if ppm:
        label = f"Measurements ({ppm * 1e-6:.4g} px per µm)"
    else:
        label = ("Measurements in pixels. Set the scale bar length or a known calibration "
                 "to see millimetres.")
    return gr.Dataframe(value=styled, label=label)


def clear_session(session):
    if session and session.get("directory"):
        rmtree(session["directory"], ignore_errors=True)


def example_info():
    """Read examples/examples.json: file name -> title and scale bar."""
    try:
        return json.loads((EXAMPLES_DIR / "examples.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_masks(path):
    """Load polygons from a GeoJSON file written by save_masks."""
    from shapely.geometry import shape

    features = json.loads(Path(path).read_text(encoding="utf-8"))["features"]
    return [shape(feature["geometry"]) for feature in features]


def save_masks(polygons, path):
    """Save polygons as a GeoJSON FeatureCollection in image pixel coordinates."""
    from shapely.geometry import mapping

    collection = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"specimen": index}, "geometry": mapping(polygon)}
        for index, polygon in enumerate(polygons, start=1)]}
    Path(path).write_text(json.dumps(collection), encoding="utf-8")


# Specimens this many times the median area are named in the status after
# segmentation, so a mask covering background or several specimens is checked.
LARGE_SPECIMEN_RATIO = 10


def oversized_specimens(polygons):
    """Indices of specimens more than LARGE_SPECIMEN_RATIO times the median area (needs 3 or more)."""
    if len(polygons) < 3:
        return []
    median = float(np.median([polygon.area for polygon in polygons]))
    return [index for index, polygon in enumerate(polygons) if polygon.area > LARGE_SPECIMEN_RATIO * median]


def segment(path, previous, polygons=None, points=(), scale_um=None):
    if not path:
        raise gr.Error("Upload a microscope image first.")
    path = Path(path)
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        raise gr.Error("Choose a PNG, JPEG, or TIFF image.")
    import segmenteveryforam as sef

    image = sef.load_image(str(path))
    started = time.perf_counter()
    image_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    gpu_timing = []
    if polygons is None:
        found, prediction, boxes, *gpu_timing = detect_specimens(image)
        nested_report = {}
        polygons, _, nested = sef.remove_nested_polygons(found, report=nested_report)
        groups = nested_report.get("merged_groups_dropped", 0)
        # Kept for the segmentation-steps figure in the export.
        detection = {"prediction": prediction, "boxes": boxes, "polygons": list(polygons),
                     "dropped": len(nested)}
        segmentation = {"source": "U-Net and SAM 2.1 box prompts", "masks_from_models": len(found),
                        "device": (gpu_timing[0].get("device") if gpu_timing else None),
                        "sam_size": (gpu_timing[0].get("sam_size") if gpu_timing else None),
                        "nested_masks_removed": len(nested) - groups, "merged_group_masks_removed": groups}
        oversized = gpu_timing[0].pop("oversized_masks_dropped", 0) if gpu_timing else 0
        segmentation["oversized_masks_dropped"] = oversized
    else:
        nested = []
        groups = 0
        oversized = 0
        detection = None
        segmentation = {"source": "stored example masks", "masks_from_file": len(polygons)}
    segmentation["seconds"] = round(time.perf_counter() - started, 2)
    if gpu_timing:
        # seconds is what the user waited (including any ZeroGPU queue); the
        # timing block is the work inside the detection step (the GPU step on the Space).
        segmentation[TIMING_KEY] = gpu_timing[0]
    points = [tuple(point) for point in points]
    scale_bar_source = "example" if points else None
    scale_bars = sef.find_scale_bars(image)
    if not points and scale_bars:
        # A printed scale bar was found: mark it, so only its length is left to enter.
        points = [tuple(point) for point in scale_bars[0]["points"]]
        scale_bar_source = "detected"
    session = {"image": image, "name": path.name, "polygons": list(polygons),
               "points": points, "history": [], "selected": None, "scale_bars": scale_bars,
               "scale_bar_source": scale_bar_source,
               "directory": None, "initial": list(polygons), "size_filters": [], "detection": detection,
               # Keep the classes from the previous image, so a sample series uses one list.
               "classes": list(class_list(previous)) if previous else list(DEFAULT_CLASSES),
               "provenance": {"image": {"file": path.name, "width": image.shape[1], "height": image.shape[0],
                                        "sha256": image_sha256},
                              "segmentation": segmentation}}
    preview = review_image(session)
    clear_session(previous)
    found_text = f"Detected {len(polygons)} specimens"
    timing = segmentation.get(TIMING_KEY) or {}
    if timing.get("device") == "cpu":
        found_text += (f" on this computer's CPU with SAM 2.1 {timing.get('sam_size', '').replace('_', ' ').title()}"
                       f" in {segmentation['seconds']:.0f} s")
    small = len(nested) - groups
    if small:
        found_text += (f" (and dropped {small} small mask{'s' if small != 1 else ''} "
                       "lying inside larger ones)")
    if groups:
        found_text += (f"; {groups} mask{'s' if groups != 1 else ''} covering a pile of touching specimens "
                       f"{'were' if groups != 1 else 'was'} left out and the specimens inside kept")
    if oversized:
        found_text += (f"; {oversized} mask{'s' if oversized != 1 else ''} that spread far beyond "
                       f"{'their' if oversized != 1 else 'its'} candidate specimen "
                       f"{'were' if oversized != 1 else 'was'} left out")
    large = oversized_specimens(polygons)
    if large:
        found_text += (f". Specimen{'s' if len(large) != 1 else ''} {numbers_text(large)} "
                       f"{'are' if len(large) != 1 else 'is'} more than {LARGE_SPECIMEN_RATIO} times "
                       "the median specimen area; check that each is one specimen")
    edge = edge_specimens(session)
    if edge:
        found_text += (f". {len(edge)} specimen{'s touch' if len(edge) != 1 else ' touches'} the image edge "
                       f"({numbers_text(edge)}); their outlines are cut off, so consider "
                       "Remove specimens on the image edge")
    if scale_bar_source == "detected":
        found_text += (f". Found the printed scale bar ({math.dist(*points):.0f} pixels long) and marked it; "
                       "enter its length in Printed scale-bar length (µm), or mark it yourself if this is not it")
    if scale_um:
        status = (f"{found_text}. The {scale_um:g} µm scale bar is already marked, "
                  "so the table is in millimetres. Click a mask to find it in the table, "
                  "or choose a review tool to edit masks.")
    else:
        status = (f"{found_text}. Click a mask to find it in the table, "
                  "or choose a review tool to edit masks or mark the scale bar.")
    return (session, preview, path.stem, scale_um, None, None, status,
            measurement_table(session, scale_um))


def run_example(path, previous):
    """Open an example image with its scale bar, using stored masks if there are any."""
    path = Path(path)
    info = example_info().get(path.name, {})
    stored = EXAMPLES_DIR / f"{path.stem}.geojson"
    polygons = load_masks(stored) if stored.exists() else None
    return segment(path, previous, polygons, info.get("scale_bar_px", ()), info.get("scale_bar_um"))


UNDO_LIMIT = 50


def remember(session):
    """Save the masks and scale-bar points before an edit so it can be undone."""
    history = session.setdefault("history", [])
    history.append((list(session["polygons"]), list(session["points"]), list(session.get("size_filters", [])),
                    dict(session.get("mask_edits", {})), dict(session.get("tags", {}))))
    del history[:-UNDO_LIMIT]
    # Mask numbers can change, so drop the highlight and any half-finished edit.
    session["selected"] = None
    session["merge_first"] = None
    session["fixing"] = None
    session["marked"] = None


def undo(session, scale_um=None, pixels_per_meter=None):
    if not session or not session.get("history"):
        raise gr.Error("There is nothing to undo.")
    snapshot = session["history"].pop()
    session["polygons"], session["points"], session["size_filters"] = snapshot[:3]
    session["mask_edits"] = dict(snapshot[3]) if len(snapshot) > 3 else {}
    session["tags"] = dict(snapshot[4]) if len(snapshot) > 4 else {}
    session["marked"] = None
    session["selected"] = None
    session["merge_first"] = None
    session["fixing"] = None
    remaining = len(session["history"])
    return session, review_image(session), None, (
        f"Undid the last edit. {len(session['polygons'])} specimens in the current review"
        + (f"; {remaining} more edit{'s' if remaining != 1 else ''} can be undone." if remaining else ".")
    ), measurement_table(session, scale_um, pixels_per_meter)


def equivalent_diameter_um(polygon, pixels_per_meter):
    return 2 * math.sqrt(polygon.area / math.pi) / pixels_per_meter * 1e6


EDGE_MARGIN_PX = 2


def edge_specimens(session):
    """Indexes of the specimens that touch the image border."""
    import segmenteveryforam as sef

    if not session or not session["polygons"]:
        return []
    flags = sef.touches_edge(session["polygons"], session["image"].shape, EDGE_MARGIN_PX)
    return [index for index, flag in enumerate(flags) if flag]


def remove_edge(session, scale_um=None, pixels_per_meter=None):
    """Remove specimens cut off by the image border (undoable, recorded in the processing log)."""
    if not session or not session["polygons"]:
        raise gr.Error("Segment an image first.")
    edge = set(edge_specimens(session))
    if not edge:
        return (session, gr.skip(), gr.skip(), "No specimens touch the image edge.",
                measurement_table(session, scale_um, pixels_per_meter))
    numbers = numbers_text(edge)
    remember(session)
    session["polygons"] = [polygon for index, polygon in enumerate(session["polygons"]) if index not in edge]
    session.setdefault("size_filters", []).append(
        {"filter": "image_edge", "margin_px": EDGE_MARGIN_PX, "removed": len(edge)})
    status = (f"Removed {len(edge)} specimen{'s' if len(edge) != 1 else ''} touching the image edge "
              f"({numbers}); {len(session['polygons'])} remain. Undo last edit brings them back.")
    return session, review_image(session), None, status, measurement_table(session, scale_um, pixels_per_meter)


def remove_small(session, min_um, scale_um=None, pixels_per_meter=None):
    """Remove specimens whose equivalent diameter is below ``min_um`` (undoable)."""
    if not session or not session["polygons"]:
        raise gr.Error("Segment an image first.")
    min_um = positive(min_um, "minimum size")
    ppm = current_calibration(session, scale_um, pixels_per_meter)
    if not ppm:
        raise gr.Error("Set the scale first: mark the scale bar and enter its length, or enter a known calibration.")
    small = {index for index, polygon in enumerate(session["polygons"])
             if equivalent_diameter_um(polygon, ppm) < min_um}
    if not small:
        status = f"No specimens are smaller than {min_um:g} µm (equivalent diameter)."
        return session, review_image(session), gr.skip(), status, measurement_table(session, scale_um, pixels_per_meter)
    remember(session)
    session["polygons"] = [polygon for index, polygon in enumerate(session["polygons"]) if index not in small]
    session.setdefault("size_filters", []).append(
        {"min_equivalent_diameter_um": min_um, "removed": len(small)})
    status = (f"Removed {len(small)} specimen{'s' if len(small) != 1 else ''} smaller than {min_um:g} µm "
              f"(equivalent diameter); {len(session['polygons'])} remain. Undo last edit brings them back.")
    return session, review_image(session), None, status, measurement_table(session, scale_um, pixels_per_meter)


def highlight(session, index, scale_um, pixels_per_meter):
    """Highlight one specimen in the image and the table (None clears it)."""
    session["selected"] = index
    if index is None:
        status = "No specimen selected."
    else:
        status = f"Specimen {index + 1} is highlighted in the image and the table."
    return session, review_image(session), status, measurement_table(session, scale_um, pixels_per_meter)


def select_row(session, scale_um, pixels_per_meter, event: gr.SelectData):
    if not session or not session["polygons"]:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    row = event.index[0] if isinstance(event.index, (list, tuple)) else event.index
    if row is None or not 0 <= row < len(session["polygons"]):
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    if session.get("view"):  # zoomed in: bring the specimen into view
        point = session["polygons"][row].centroid
        session["view"]["center"] = (point.x, point.y)
    return highlight(session, row, scale_um, pixels_per_meter)


def check_scale_length(session, scale_um):
    """Warn when the printed length typed in equals the bar's length in pixels."""
    points = session["points"] if session else []
    if len(points) == 2 and valid_number(scale_um) and abs(scale_um - math.dist(*points)) < 1:
        gr.Warning(
            f"{scale_um:g} µm is the scale bar's length in pixels. Enter the length printed on "
            "the bar instead (for example 500). If the bar really is labelled "
            f"{scale_um:g} µm, ignore this message.", duration=15)


# Outline colour for specimens a measurement filter would remove.
MARK_COLORS = {"filter": (255, 40, 40)}

# Size measurements offered for the histogram; maximum Feret diameter is the
# closest match to a hand-measured maximum diameter.
HISTOGRAM_CHOICES = {
    "Max Feret diameter": "max_feret_diameter_mm",
    "Major axis (ellipse)": "major_diameter_mm",
    "Min Feret diameter (sieve check)": "min_feret_diameter_mm",
    "Equivalent diameter": "equivalent_diameter_mm",
}
SUMMARY_COLUMNS = ["Measurement", "Mean", "SD", "Median", "95th pct."]


def summary_table(data, ppm):
    """Mean, SD, median and 95th percentile of each column of the measurement table."""
    import pandas as pd

    length, area = ("mm", "mm²") if ppm else ("px", "px²")
    rows = []
    for column, name, kind in TABLE_COLUMNS:
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        unit = {"area": f" ({area})", "length": f" ({length})", "ratio": ""}[kind]
        decimals = 3 if kind == "ratio" else (5 if kind == "area" else 4) if ppm else 1
        stats = [values.mean(), values.std(), values.median(), values.quantile(0.95)] if len(values) else [None] * 4
        rows.append([name + unit] + [None if value is None or pd.isna(value) else round(float(value), decimals)
                                     for value in stats])
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def size_histogram(data, ppm, choice, highlight_row=None, path=None):
    """Histogram of one size measurement: µm once calibrated, pixels before."""
    import segmenteveryforam as sef

    column = HISTOGRAM_CHOICES.get(choice, "max_feret_diameter_mm")
    factor, unit = (1000, "µm") if ppm else (1, "px")
    values = data[column].to_numpy(dtype=float) * factor
    highlight = values[highlight_row] if highlight_row is not None and 0 <= highlight_row < len(values) else None
    name = next(name for name, value in HISTOGRAM_CHOICES.items() if value == column)
    return sef.plot_size_distribution(values, f"{name} ({unit})", highlight=highlight, path=path)


ALL_SPECIMENS = "All specimens"


def analysis(session, scale_um=None, pixels_per_meter=None, choice=None, group=None):
    """Summary statistics and the size histogram of the current masks, for all or one class."""
    import pandas as pd

    if not session or not session["polygons"]:
        return (gr.Dataframe(value=pd.DataFrame(columns=SUMMARY_COLUMNS), label="Summary"), None,
                gr.update(choices=[ALL_SPECIMENS], value=ALL_SPECIMENS), "")
    # Same calibration as the table on screen (see measurement_table).
    ppm = session["table_ppm"] if "table_ppm" in session else current_calibration(session, scale_um, pixels_per_meter)
    data = measurement_data(session, ppm)
    tags = current_tags(session)
    present = [name for name in class_list(session) if name in tags]
    groups = [ALL_SPECIMENS] + present + (["Untagged"] if present and None in tags else [])
    group = group if group in groups else ALL_SPECIMENS
    rows = list(range(len(data)))
    if group != ALL_SPECIMENS:
        wanted = None if group == "Untagged" else group
        rows = [index for index, name in enumerate(tags) if name == wanted]
    subset = data.iloc[rows].reset_index(drop=True)
    count = len(subset)
    label = f"Summary of {count} specimen{'s' if count != 1 else ''}"
    if group != ALL_SPECIMENS:
        label += f" ({group})"
    if not ppm:
        label += " (pixels until the scale is set)"
    selected = session.get("selected")
    highlight_row = rows.index(selected) if selected in rows else None
    figure = size_histogram(subset, ppm, choice, highlight_row)
    return (gr.Dataframe(value=summary_table(subset, ppm), label=label), figure,
            gr.update(choices=groups, value=group), class_legend(session))


def class_legend(session):
    """Coloured key of the classes in use, with counts; empty until something is tagged."""
    import html

    tags = current_tags(session)
    if not any(tags):
        return ""
    items = []
    for name in class_list(session):
        count = tags.count(name)
        if count:
            items.append((class_color(session, name), f"{name} ({count})"))
    if None in tags:
        items.append((UNTAGGED_COLOR, f"untagged ({tags.count(None)})"))
    swatches = "".join(
        f'<span style="display:inline-flex;align-items:center;margin-right:14px">'
        f'<span style="width:12px;height:12px;border-radius:3px;background:rgb{color};margin-right:5px"></span>'
        f'{html.escape(text)}</span>' for color, text in items)
    return f'<div style="font-size:14px">{swatches}</div>'


def numbers_text(indices):
    return ", ".join(str(index + 1) for index in sorted(indices))


# Measurement filter: any column of the measurement table, in the table's units.
FILTER_CHOICES = {name: (column, kind) for column, name, kind in TABLE_COLUMNS}


def filter_values(session, choice, scale_um=None, pixels_per_meter=None):
    """Values of one table column per specimen, and its unit, as shown in the table."""
    column, kind = FILTER_CHOICES[choice]
    ppm = current_calibration(session, scale_um, pixels_per_meter)
    unit = {"area": "mm²" if ppm else "px²", "length": "mm" if ppm else "px", "ratio": ""}[kind]
    return measurement_data(session, ppm)[column].to_numpy(dtype=float), unit


def outside_range(values, low, high):
    return [index for index, value in enumerate(values)
            if (low is not None and value < low) or (high is not None and value > high)]


def filter_range(session, choice, scale_um=None, pixels_per_meter=None):
    """Fill the filter's bounds with the current smallest and largest values."""
    if not session or not session["polygons"] or choice not in FILTER_CHOICES:
        return gr.skip(), gr.skip()
    values, _ = filter_values(session, choice, scale_um, pixels_per_meter)
    decimals = 4 if FILTER_CHOICES[choice][1] != "area" else 5
    # Round outwards, so the filled range keeps every specimen until it is narrowed.
    step = 10 ** decimals
    return (round(math.floor(float(np.nanmin(values)) * step) / step, decimals),
            round(math.ceil(float(np.nanmax(values)) * step) / step, decimals))


def preview_filter(session, choice, low, high, scale_um=None, pixels_per_meter=None):
    """Outline in red the specimens outside the range, without removing them."""
    if not session or not session["polygons"] or choice not in FILTER_CHOICES:
        return gr.skip(), gr.skip(), gr.skip()
    if low is not None and high is not None and low > high:
        raise gr.Error("The lower limit is above the upper limit.")
    values, unit = filter_values(session, choice, scale_um, pixels_per_meter)
    outside = outside_range(values, low, high)
    session["marked"] = {"kind": "filter", "indices": outside}
    bounds = f"{choice} from {'–' if low is None else f'{low:g}'} to {'–' if high is None else f'{high:g}'} {unit}".strip()
    if outside:
        status = (f"{len(outside)} specimen{'s' if len(outside) != 1 else ''} outside {bounds}, outlined in red: "
                  f"{numbers_text(outside)}. Select Remove specimens outside the range to delete them.")
    else:
        status = f"All {len(values)} specimens are within {bounds}."
    return session, review_image(session), status


def apply_filter(session, choice, low, high, scale_um=None, pixels_per_meter=None):
    """Remove the specimens outside the range (undoable, recorded in the processing log)."""
    if not session or not session["polygons"]:
        raise gr.Error("Segment an image first.")
    if choice not in FILTER_CHOICES:
        raise gr.Error("Choose a measurement to filter by.")
    if low is None and high is None:
        raise gr.Error("Enter a lower limit, an upper limit, or both.")
    if low is not None and high is not None and low > high:
        raise gr.Error("The lower limit is above the upper limit.")
    values, unit = filter_values(session, choice, scale_um, pixels_per_meter)
    outside = set(outside_range(values, low, high))
    if not outside:
        session["marked"] = None
        status = f"No specimens are outside that range of {choice}."
        return session, review_image(session), gr.skip(), status, measurement_table(session, scale_um, pixels_per_meter)
    remember(session)
    session["polygons"] = [polygon for index, polygon in enumerate(session["polygons"]) if index not in outside]
    session.setdefault("size_filters", []).append(
        {"measurement": FILTER_CHOICES[choice][0], "min": low, "max": high, "unit": unit, "removed": len(outside)})
    status = (f"Removed {len(outside)} specimen{'s' if len(outside) != 1 else ''} outside the range of {choice}; "
              f"{len(session['polygons'])} remain. Undo last edit brings them back.")
    return session, review_image(session), None, status, measurement_table(session, scale_um, pixels_per_meter)


def compare_images(session):
    """The original photo and the review image, for the before/after slider."""
    if not session:
        return None
    return Image.fromarray(session["image"]).convert("RGB"), review_image(session, whole=True).convert("RGB")

def refresh_table(session, scale_um, pixels_per_meter):
    check_scale_length(session, scale_um)
    return measurement_table(session, scale_um, pixels_per_meter)


def edit(session, mode, scale_um=None, pixels_per_meter=None, event: gr.SelectData = None, tag_class=None):
    skip = (gr.skip(),) * 5
    if not session:
        return skip
    x, y = image_point(session, *event.index)
    image = session["image"]
    if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        return skip
    if mode == ZOOM:
        return zoom_at(session, x, y)
    polygons = session["polygons"]
    if mode != BOX:
        session["box_points"] = []
    if mode != MERGE:
        session["merge_first"] = None
    if mode != FIX:
        session["fixing"] = None
    if mode == BOX:
        return add_with_box(session, x, y, scale_um, pixels_per_meter)
    if mode == MERGE:
        return merge_click(session, x, y, scale_um, pixels_per_meter)
    if mode == FIX:
        return start_fix(session, x, y, scale_um, pixels_per_meter)
    if mode == SPLIT:
        return split_click(session, x, y, scale_um, pixels_per_meter)
    if mode == TAG:
        return tag_click(session, x, y, tag_class, scale_um, pixels_per_meter)
    if mode == REVIEW:
        session, preview, status, table = highlight(session, mask_at(session, x, y), scale_um, pixels_per_meter)
        return session, preview, gr.skip(), status, table
    if mode == CALIBRATE:
        import segmenteveryforam as sef

        if "scale_bars" not in session:
            session["scale_bars"] = sef.find_scale_bars(session["image"])
        clicked = (x, y)
        # A click near the end of a printed scale bar lands exactly on its tip.
        x, y = sef.snap_to_scale_bar(session["scale_bars"], x, y)
        snapped = (x, y) != clicked
        session["scale_bar_source"] = "clicked, snapped to the bar end" if snapped else "clicked"
        points = session["points"]
        if len(points) != 1:
            remember(session)
            session["points"] = [(x, y)]
            status = ("Snapped to the end of the scale bar. " if snapped else "") + "Click the other end of the scale bar."
        elif (x, y) == points[0]:
            raise gr.Error("Choose a different point for the other end of the scale bar.")
        else:
            remember(session)
            points.append((x, y))
            status = (("Snapped to the end of the scale bar. " if snapped else "")
                      + f"Scale bar spans {math.dist(*points):.1f} pixels. "
                      "Enter its printed length in Printed scale-bar length (µm).")
            check_scale_length(session, scale_um)
    else:
        from shapely.geometry import Point, Polygon

        point = Point(x, y)
        hits = [i for i, polygon in enumerate(polygons) if polygon.covers(point)]
        if mode == REMOVE:
            index = mask_at(session, x, y)
            if index is None:
                raise gr.Error("Click inside the mask you want to remove.")
            remember(session)
            polygons.pop(index)
            status = f"Removed specimen {index + 1}; {len(polygons)} specimens in the current review."
            return session, review_image(session), None, status, measurement_table(
                session, scale_um, pixels_per_meter)
        else:
            if hits:
                raise gr.Error("Click an unmasked specimen to add it.")
            asked = time.perf_counter()
            sx, sy = sam_outline(image, x, y)
            record_prompt_time(session, "point", time.perf_counter() - asked)
            if len(sx) < 3:
                raise gr.Error("SAM did not find a specimen at that point. Try the box tool instead.")
            polygon = Polygon(zip(sx, sy)).buffer(0)
            if polygon.geom_type == "MultiPolygon":
                polygon = max(polygon.geoms, key=lambda part: part.area)
            if polygon.geom_type != "Polygon" or polygon.is_empty or not polygon.covers(point):
                raise gr.Error("SAM did not find a specimen containing that point.")
            remember(session)
            polygons.append(polygon)
            status = (f"{len(polygons)} specimens in the current review. If SAM outlined only part of "
                      f"the specimen, click Undo last edit and use \"{BOX}\".")
            return session, review_image(session), None, status, measurement_table(
                session, scale_um, pixels_per_meter)
        status = f"{len(polygons)} specimens in the current review."
    return session, review_image(session), None, status, measurement_table(session, scale_um, pixels_per_meter)


def zoom_status(session):
    zoom = session.get("view", {}) and session["view"]["zoom"]
    if not zoom or zoom <= 1:
        return "Showing the whole image."
    return (f"Zoomed in {zoom:g}×. Click again to zoom further, choose a review tool to edit masks here, "
            "or use Zoom out or Whole image.")


def zoom_at(session, x, y):
    """Zoom in two times, centred on the clicked point."""
    zoom = session.get("view", {}) and session["view"]["zoom"] or 1
    session["view"] = {"zoom": min(zoom * 2, max_zoom(session)), "center": (x, y)}
    return session, review_image(session), gr.skip(), zoom_status(session), gr.skip()


def zoom_out(session):
    if not session or not session.get("view"):
        return gr.skip(), gr.skip(), gr.skip()
    session["view"]["zoom"] /= 2
    if session["view"]["zoom"] <= 1:
        session["view"] = None
    return session, review_image(session), zoom_status(session)


def whole_image(session):
    if not session or not session.get("view"):
        return gr.skip(), gr.skip(), gr.skip()
    session["view"] = None
    return session, review_image(session), zoom_status(session)


def parse_numbers(text, count):
    """Specimen numbers typed as "100, 101" or "5-7"; raises gr.Error for anything else."""
    numbers = set()
    for part in (text or "").replace(";", ",").replace(" ", ",").split(","):
        if not part:
            continue
        low, _, high = part.partition("-")
        try:
            low, high = int(low), int(high or low)
        except ValueError:
            raise gr.Error(f"\"{part}\" is not a specimen number. Type numbers like 100, 101 or 5-7.")
        if low > high:
            low, high = high, low
        numbers.update(range(low, high + 1))
    if not numbers:
        raise gr.Error("Type the numbers of the specimens to remove, for example 100, 101.")
    missing = sorted(number for number in numbers if not 1 <= number <= count)
    if missing:
        raise gr.Error(f"There is no specimen {numbers_text([number - 1 for number in missing])}; "
                       f"the masks are numbered 1 to {count}.")
    return sorted(numbers)


def remove_numbers(session, text, scale_um=None, pixels_per_meter=None):
    """Remove the specimens with the typed numbers."""
    if not session or not session["polygons"]:
        raise gr.Error("Segment an image first.")
    numbers = parse_numbers(text, len(session["polygons"]))
    remember(session)
    drop = {number - 1 for number in numbers}
    session["polygons"] = [polygon for index, polygon in enumerate(session["polygons"]) if index not in drop]
    count_edit(session, "removed_by_number", len(drop))
    status = (f"Removed specimen{'s' if len(drop) != 1 else ''} {numbers_text(sorted(drop))}; "
              f"{len(session['polygons'])} remain{'s' if len(session['polygons']) == 1 else ''}. The others are renumbered. Undo last edit brings them back.")
    return session, review_image(session), None, status, measurement_table(session, scale_um, pixels_per_meter), ""


BOX_CLICKS = 4
ORDINALS = ("first", "second", "third", "fourth")


def add_with_box(session, x, y, scale_um=None, pixels_per_meter=None):
    """Click the four corners of a box around a specimen; SAM outlines it after the fourth.

    The box is the rectangle around the four clicks, so the corners can be clicked in
    any order, and clicking the specimen's left, right, top and bottom edges works too.
    """
    corners = list(session.get("box_points") or []) + [(x, y)]
    if len(corners) < BOX_CLICKS:
        session["box_points"] = corners
        return (session, review_image(session), gr.skip(),
                f"Corner {len(corners)} of {BOX_CLICKS}. Click the {ORDINALS[len(corners)]} corner "
                "of the box around the specimen.", gr.skip())
    session["box_points"] = []
    xs, ys = zip(*corners)
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if x1 - x0 < 5 or y1 - y0 < 5:
        raise gr.Error("Draw a larger box: click the four corners of a box around the specimen.")
    from shapely.geometry import Polygon, box

    asked = time.perf_counter()
    sx, sy = sam_box_outline(session["image"], (x0, y0, x1, y1))
    record_prompt_time(session, "box", time.perf_counter() - asked)
    if len(sx) < 3:
        raise gr.Error("SAM did not find a specimen in that box.")
    polygon = Polygon(zip(sx, sy)).buffer(0)
    if polygon.geom_type == "MultiPolygon":
        polygon = max(polygon.geoms, key=lambda part: part.area)
    if polygon.geom_type != "Polygon" or polygon.is_empty or not polygon.intersects(box(x0, y0, x1, y1)):
        raise gr.Error("SAM did not find a specimen in that box.")
    remember(session)
    session["polygons"].append(polygon)
    status = f"Added specimen {len(session['polygons'])}. {len(session['polygons'])} specimens in the current review."
    return session, review_image(session), None, status, measurement_table(session, scale_um, pixels_per_meter)


# A click this far outside a mask (as a fraction of the picture's width on
# screen) still picks it, so small masks are easy to hit.
CLICK_TOLERANCE = 0.008


def mask_at(session, x, y):
    """Index of the topmost mask covering pixel (x, y), or of the nearest mask just next to it, or None."""
    from shapely.geometry import Point

    point = Point(x, y)
    hits = [i for i, polygon in enumerate(session["polygons"]) if polygon.covers(point)]
    if hits:
        return hits[-1]
    x0, y0, x1, y1, factor = view_window(session)
    # The tolerance is a fixed share of what is on screen, so it shrinks as you zoom in.
    tolerance = CLICK_TOLERANCE * max(x1 - x0, y1 - y0)
    near = [(polygon.distance(point), i) for i, polygon in enumerate(session["polygons"])
            if polygon.distance(point) <= tolerance]
    return min(near)[1] if near else None


def tag_of(session, polygon):
    return session.get("tags", {}).get(polygon.wkb)


def class_list(session):
    """Classes for this review: the default set plus any the user added."""
    return session.setdefault("classes", list(DEFAULT_CLASSES))


def class_color(session, name):
    classes = class_list(session)
    index = classes.index(name) if name in classes else len(classes)
    return CLASS_COLORS[index % len(CLASS_COLORS)]


def current_tags(session):
    """Class of each current mask, in table order (None when untagged)."""
    return [tag_of(session, polygon) for polygon in session["polygons"]] if session else []


def carry_tag(session, old_polygons, new_polygons):
    """Give masks made by merging or fixing the class of the mask they came from."""
    tags = session.setdefault("tags", {})
    name = next((tags.get(polygon.wkb) for polygon in old_polygons if tags.get(polygon.wkb)), None)
    if name:
        for polygon in new_polygons:
            tags[polygon.wkb] = name


def class_counts_text(session):
    tags = current_tags(session)
    counts = {name: tags.count(name) for name in class_list(session) if tags.count(name)}
    untagged = tags.count(None)
    parts = [f"{name} {count}" for name, count in counts.items()]
    return "Tagged so far: " + (", ".join(parts) if parts else "none") + f"; {untagged} untagged."


def tag_click(session, x, y, name, scale_um=None, pixels_per_meter=None):
    """Tag the clicked mask with the chosen class; clicking it again with the same class untags it."""
    name = (name or "").strip()
    if not name:
        raise gr.Error("Choose a class to tag with under Classes.")
    index = mask_at(session, x, y)
    if index is None:
        raise gr.Error("Click inside a mask to tag it.")
    if name not in class_list(session):
        class_list(session).append(name)
    polygon = session["polygons"][index]
    remember(session)
    tags = session.setdefault("tags", {})
    if tags.get(polygon.wkb) == name:
        del tags[polygon.wkb]
        status = f"Specimen {index + 1} is no longer tagged {name}. "
    else:
        tags[polygon.wkb] = name
        status = f"Specimen {index + 1} tagged {name}. "
    # No highlight: the yellow highlight would hide the class colour just given.
    session["selected"] = None
    status += class_counts_text(session)
    return session, review_image(session), None, status, measurement_table(session, scale_um, pixels_per_meter)


def add_class(session, name):
    """Add a class, such as a species name, to the list offered for tagging."""
    name = (name or "").strip()
    if not name:
        raise gr.Error("Type a class name first.")
    if not session:
        raise gr.Error("Segment an image first.")
    classes = class_list(session)
    existing = next((known for known in classes if known.lower() == name.lower()), None)
    if existing:
        return session, gr.update(choices=classes, value=existing), "", f"\"{existing}\" is already a class."
    classes.append(name)
    return session, gr.update(choices=classes, value=name), "", f"Added the class \"{name}\". Click masks to tag them."


def sync_classes(session):
    """Show this review's classes in the class picker."""
    classes = class_list(session) if session else list(DEFAULT_CLASSES)
    return gr.update(choices=classes, value=classes[0])


def count_edit(session, kind, number=1):
    edits = session.setdefault("mask_edits", {})
    edits[kind] = edits.get(kind, 0) + number


def merge_polygons(first, second, max_gap=16):
    """Join two masks into one polygon, closing a gap of up to ``max_gap`` pixels.

    Returns None when the masks are further apart than that.
    """
    from shapely.ops import unary_union

    merged = unary_union([first, second])
    gap = 1
    while merged.geom_type != "Polygon" and gap <= max_gap:
        # Grow both masks, join them, then shrink back: this bridges a narrow gap
        # without changing the outline elsewhere.
        merged = unary_union([first.buffer(gap), second.buffer(gap)]).buffer(-gap)
        gap *= 2
    if merged.geom_type != "Polygon" or merged.is_empty:
        return None
    return merged


def merge_click(session, x, y, scale_um=None, pixels_per_meter=None):
    """First click picks a mask, the second click merges another mask into it."""
    index = mask_at(session, x, y)
    first = session.get("merge_first")
    if index is None:
        raise gr.Error("Click inside a mask to merge it.")
    if first is None or first == index:
        if first == index:  # clicking the same mask again cancels
            session["merge_first"] = session["selected"] = None
            return (session, review_image(session), gr.skip(), "Merge cancelled.", gr.skip())
        session["merge_first"] = session["selected"] = index
        return (session, review_image(session), gr.skip(),
                f"Specimen {index + 1} selected. Click the mask to merge into it.",
                measurement_table(session, scale_um, pixels_per_meter))
    polygons = session["polygons"]
    merged = merge_polygons(polygons[first], polygons[index])
    if merged is None:
        session["merge_first"] = session["selected"] = None
        raise gr.Error("Those masks are too far apart to merge. Use the brush to join them, "
                       f"or click \"{FIX}\".")
    remember(session)
    keep, drop = sorted((first, index))
    carry_tag(session, [polygons[first], polygons[index]], [merged])
    polygons[keep] = merged
    polygons.pop(drop)
    count_edit(session, "merged")
    session["selected"] = keep
    status = (f"Merged specimens {first + 1} and {index + 1} into specimen {keep + 1}. "
              f"{len(polygons)} specimens in the current review.")
    return session, review_image(session), None, status, measurement_table(session, scale_um, pixels_per_meter)


# Colours of the two brushes in the mask editor: paint green to add to the mask,
# red to cut away from it. The editor's own eraser removes paint strokes.
ADD_PAINT = "#00c853"
CUT_PAINT = "#ff1744"
# A piece left after cutting becomes its own specimen when it is at least this
# fraction of the largest piece; smaller crumbs are dropped.
MIN_PIECE_FRACTION = 0.05
EDITOR_SIZE = 800  # longest side of the mask editor's picture, in pixels


def fix_crop_bounds(session, polygon, margin=0.4, minimum=40):
    """Pixel window around a mask, with room to paint around it."""
    height, width = session["image"].shape[:2]
    x0, y0, x1, y1 = polygon.bounds
    pad = max(minimum, margin * max(x1 - x0, y1 - y0))
    return (max(0, int(x0 - pad)), max(0, int(y0 - pad)),
            min(width, int(math.ceil(x1 + pad))), min(height, int(math.ceil(y1 + pad))))


def rasterize(polygon, bounds):
    """Boolean mask of ``polygon`` in the window ``bounds`` (x0, y0, x1, y1).

    Window pixel (i, j) is image pixel (x0 + i, y0 + j), whose centre is at
    those integer coordinates, as for every outline in SEF (detection traces
    masks with the same half-pixel shift). A pixel is inside when its centre
    is, the rule ``mask_to_polygons`` inverts, so an unpainted mask comes back
    unchanged and in the same place.
    """
    from rasterio.features import rasterize as burn
    from rasterio.transform import Affine

    x0, y0, x1, y1 = bounds
    return burn([(polygon, 1)], out_shape=(y1 - y0, x1 - x0), transform=Affine.translation(x0 - 0.5, y0 - 0.5),
                fill=0, dtype=np.uint8).astype(bool)


def mask_to_polygons(mask, bounds):
    """Polygons, in image coordinates, of the connected parts of a window mask
    (pixel centres at integer coordinates, as in ``rasterize``)."""
    from rasterio.features import shapes
    from shapely.affinity import translate
    from shapely.geometry import shape

    x0, y0 = bounds[:2]
    pieces = [translate(shape(geometry), x0 - 0.5, y0 - 0.5).simplify(0.5).buffer(0)
              for geometry, value in shapes(mask.astype(np.uint8), mask=mask, connectivity=4) if value]
    pieces = [piece for piece in pieces if piece.geom_type == "Polygon" and not piece.is_empty]
    return sorted(pieces, key=lambda piece: piece.area, reverse=True)


# A split needs a narrow neck: each part's widest point must stand at least
# SPLIT_DEPTH of the mask's widest point above the neck, and be at least
# SPLIT_MIN_SIZE of it, so bumps and chamber lobes on one shell are not cut off.
SPLIT_DEPTH = 0.12
SPLIT_MIN_SIZE = 0.3


def split_mask(polygon):
    """Pieces of a mask that covers touching specimens, cut along the narrow necks
    between them (a distance-transform watershed, like ImageJ's Watershed).
    Returns the pieces, largest first, or [] when there is no clear neck."""
    from scipy import ndimage
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed

    x0, y0, x1, y1 = polygon.bounds
    bounds = (int(math.floor(x0)) - 2, int(math.floor(y0)) - 2, int(math.ceil(x1)) + 2, int(math.ceil(y1)) + 2)
    mask = rasterize(polygon, bounds)
    distance = ndimage.distance_transform_edt(mask)
    widest = distance.max()
    if widest < 3:
        return []
    peaks, count = ndimage.label(h_maxima(distance, SPLIT_DEPTH * widest))
    heights = ndimage.maximum(distance, peaks, range(1, count + 1))
    keep = [label for label, height in zip(range(1, count + 1), heights) if height >= SPLIT_MIN_SIZE * widest]
    if len(keep) < 2:
        return []
    markers = np.where(np.isin(peaks, keep), peaks, 0)
    labels = watershed(-distance, markers, mask=mask, watershed_line=True)
    pieces = []
    for label in keep:
        parts = mask_to_polygons(labels == label, bounds)
        if parts:
            pieces.append(parts[0])
    pieces.sort(key=lambda piece: piece.area, reverse=True)
    pieces = [piece for piece in pieces if piece.area >= MIN_PIECE_FRACTION * polygon.area]
    return pieces if len(pieces) > 1 else []


def split_click(session, x, y, scale_um=None, pixels_per_meter=None):
    """Split the clicked mask into the touching specimens it covers."""
    index = mask_at(session, x, y)
    if index is None:
        raise gr.Error("Click inside the mask you want to split.")
    polygons = session["polygons"]
    pieces = split_mask(polygons[index])
    if not pieces:
        raise gr.Error(f"No narrow neck found in specimen {index + 1}, so it was not split. To cut it by hand, "
                       f"use \"{FIX}\" and paint a red line where it should be cut.")
    remember(session)
    carry_tag(session, [polygons[index]], pieces)
    polygons[index] = pieces[0]
    polygons.extend(pieces[1:])
    count_edit(session, "split", 1)
    count_edit(session, "split_off", len(pieces) - 1)
    session["selected"] = None
    new = [str(number) for number in range(len(polygons) - len(pieces) + 2, len(polygons) + 1)]
    others = new[0] if len(new) == 1 else ", ".join(new[:-1]) + " and " + new[-1]
    status = (f"Split specimen {index + 1} into {len(pieces)}; the new piece{'s are' if len(new) > 1 else ' is'} "
              f"specimen {others}. {len(polygons)} specimens in the current review. "
              "If the cut is wrong, click Undo last edit.")
    return session, review_image(session), None, status, measurement_table(session, scale_um, pixels_per_meter)


def fix_background(session, polygon, bounds):
    """The image window shown in the mask editor, with the mask outlined."""
    x0, y0, x1, y1 = bounds
    window = Image.fromarray(session["image"][y0:y1, x0:x1]).convert("RGBA")
    overlay = Image.new("RGBA", window.size)
    draw = ImageDraw.Draw(overlay)
    width = max(1, round(max(window.size) / 300))
    parts = polygon.geoms if polygon.geom_type == "MultiPolygon" else [polygon]
    for part in parts:
        draw.polygon([(px - x0, py - y0) for px, py in part.exterior.coords],
                     fill=(*HIGHLIGHT, 50), outline=(*HIGHLIGHT, 255), width=width)
    # Show the window at about EDITOR_SIZE pixels, so small specimens are big
    # enough to paint precisely; the paint is scaled back on Apply.
    factor = EDITOR_SIZE / max(window.size)
    shown = Image.alpha_composite(window, overlay).convert("RGB")
    size = (max(1, round(window.size[0] * factor)), max(1, round(window.size[1] * factor)))
    return np.asarray(shown.resize(size, Image.Resampling.LANCZOS))


def start_fix(session, x, y, scale_um=None, pixels_per_meter=None):
    """Open the clicked mask in the mask editor."""
    index = mask_at(session, x, y)
    if index is None:
        raise gr.Error("Click inside the mask you want to fix.")
    polygon = session["polygons"][index]
    session["selected"] = index
    session["fixing"] = {"index": index, "mask": polygon.wkb, "bounds": fix_crop_bounds(session, polygon)}
    session["fix_opened"] = True
    status = (f"Specimen {index + 1} is open in the Fix a mask tab. Paint green to add to the "
              "mask and red to cut it away, then click Apply mask edits.")
    return session, review_image(session), gr.skip(), status, measurement_table(session, scale_um, pixels_per_meter)


def fix_editor(session):
    """Show the mask editor when a mask was just opened, hide it when none is open."""
    fixing = session.get("fixing") if session else None
    if not fixing:
        return gr.update(visible=False), gr.skip(), gr.skip()
    if not session.pop("fix_opened", False):
        return gr.skip(), gr.skip(), gr.skip()
    polygon = session["polygons"][fixing["index"]]
    background = fix_background(session, polygon, fixing["bounds"])
    return (gr.update(visible=True), {"background": background, "layers": [], "composite": None},
            gr.Tabs(selected="fix"))


def paint_masks(layers, shape):
    """Split the editor's paint into what to add (green) and what to cut (red)."""
    add = np.zeros(shape, dtype=bool)
    cut = np.zeros(shape, dtype=bool)
    for layer in layers or []:
        layer = np.asarray(layer)
        if layer.ndim != 3 or layer.shape[2] < 4:
            continue
        if layer.shape[:2] != tuple(shape):  # the editor shows the window enlarged
            layer = np.asarray(Image.fromarray(layer.astype(np.uint8)).resize(
                (shape[1], shape[0]), Image.Resampling.NEAREST))
        painted = layer[..., 3] > 0
        red, green = layer[..., 0].astype(int), layer[..., 1].astype(int)
        add |= painted & (green > red)
        cut |= painted & (red >= green)
    return add, cut


def apply_fix(session, editor, scale_um=None, pixels_per_meter=None):
    """Apply the brush strokes to the open mask; separate pieces become new specimens."""
    fixing = session.get("fixing") if session else None
    if not fixing:
        raise gr.Error(f"Choose \"{FIX}\" and click a mask first.")
    index = fixing["index"]
    polygons = session["polygons"]
    if index >= len(polygons) or polygons[index].wkb != fixing["mask"]:
        session["fixing"] = None
        raise gr.Error("The masks changed since this one was opened. Click the mask again.")
    bounds = fixing["bounds"]
    shape = (bounds[3] - bounds[1], bounds[2] - bounds[0])
    add, cut = paint_masks((editor or {}).get("layers"), shape)
    if not add.any() and not cut.any():
        raise gr.Error("Paint on the mask first: green adds to it, red cuts it away.")
    mask = (rasterize(polygons[index], bounds) | add) & ~cut
    pieces = mask_to_polygons(mask, bounds)
    if not pieces:
        raise gr.Error("That would remove the whole mask. Use \"Remove a mask\" instead.")
    pieces = [piece for piece in pieces if piece.area >= MIN_PIECE_FRACTION * pieces[0].area]
    remember(session)
    carry_tag(session, [polygons[index]], pieces)
    polygons[index] = pieces[0]
    polygons.extend(pieces[1:])
    count_edit(session, "fixed")
    if len(pieces) > 1:
        count_edit(session, "split_off", len(pieces) - 1)
    session["selected"] = index
    status = f"Updated specimen {index + 1}."
    if len(pieces) > 1:
        numbers = [str(number) for number in range(len(polygons) - len(pieces) + 2, len(polygons) + 1)]
        if len(numbers) == 1:
            status += f" The cut left 2 pieces, so the other one became specimen {numbers[0]}."
        else:
            status += (f" The cut left {len(pieces)} pieces, so the others became specimens "
                       f"{', '.join(numbers[:-1])} and {numbers[-1]}.")
    status += f" {len(polygons)} specimens in the current review."
    return (session, review_image(session), None, status, measurement_table(session, scale_um, pixels_per_meter),
            gr.update(visible=False), gr.Tabs(selected="review"))


def close_fix(session):
    if session:
        session["fixing"] = None
    return session, gr.update(visible=False), gr.Tabs(selected="review")


def positive(value, label):
    if value is None or not math.isfinite(value) or value <= 0:
        raise gr.Error(f"Enter a positive {label}.")
    return value


def export(session, sample, species, depth, age, scale_um, pixels_per_meter, crops_and_masks=True):
    if not session or not session["polygons"]:
        raise gr.Error("Segment an image and keep at least one specimen before exporting.")
    if pixels_per_meter is None:
        if len(session["points"]) != 2:
            raise gr.Error("Mark both scale-bar endpoints or enter a known calibration in pixels per meter.")
        bar_px = math.dist(*session["points"])
        scale_um = positive(scale_um, "scale-bar length")
        check_scale_length(session, scale_um)
        pixels_per_meter = bar_px / (scale_um * 1e-6)
        scale_note = f"Scale bar: {bar_px:.1f} px = {scale_um:g} µm. "
        calibration = {"method": "scale bar", "scale_bar_endpoints_px": [list(point) for point in session["points"]],
                       "scale_bar_length_px": round(bar_px, 2), "scale_bar_length_um": scale_um,
                       "scale_bar_marked": session.get("scale_bar_source") or "clicked"}
    else:
        scale_note = "Using the known calibration. "
        calibration = {"method": "known calibration"}
    pixels_per_meter = positive(pixels_per_meter, "calibration in pixels per meter")
    calibration.update(pixels_per_meter=pixels_per_meter, pixels_per_um=pixels_per_meter * 1e-6)

    import pandas as pd
    import segmenteveryforam as sef
    from segmenteveryforam.specimen_export import export_specimens

    image = session["image"]
    name = session["name"]
    image_id = Path(name).stem
    metadata = dict(image_path=name, image_id=image_id, sample_id=sample.strip() or image_id,
                    species=species.strip(), depth_ccsf=depth, Age_Ma=age)
    grains = sef.polygons_to_grains(session["polygons"], image=image)
    for grain in grains:
        grain.measure()
    data = sef.get_foram_morphometrics(sef.get_summary(grains, pixels_per_meter), metadata=metadata)
    tags = current_tags(session)
    if any(tags):
        data.insert(data.columns.get_loc("foram_id") + 1, "class", [name or "" for name in tags])
    # Specimens cut off by the image border have incomplete outlines; flag them
    # so they can be filtered out later even if they were kept.
    data["touches_edge"] = sef.touches_edge(session["polygons"], session["image"].shape, EDGE_MARGIN_PX)
    if not session["directory"]:
        session["directory"] = mkdtemp(prefix="sef-web-")
    directory = Path(session["directory"])
    destination = directory / f"{uuid4().hex[:8]}"
    destination.mkdir()
    safe_name = re.sub(r"[^\w.-]+", "_", metadata["sample_id"]).strip("._") or "sample"
    provenance = session.get("provenance", {})
    review = sef.review_counts(session.get("initial", session["polygons"]), session["polygons"])
    review["size_filters"] = session.get("size_filters", [])
    review["mask_edits"] = dict(session.get("mask_edits", {}))
    if prompt_timing(session):
        review["sam_prompt_timing"] = prompt_timing(session)
    if any(tags):
        review["classes"] = {"defined": list(class_list(session)),
                             "counts": {name: tags.count(name) for name in class_list(session) if name in tags},
                             "untagged": tags.count(None)}
    log = sef.make_processing_log(
        interface="web app", image=provenance.get("image"), models=dict(MODEL_INFO) or None,
        segmentation=provenance.get("segmentation"), review=review, calibration=calibration,
        sample={key: value for key, value in metadata.items() if key != "image_path"},
        export={"crops_and_masks": bool(crops_and_masks), "specimens": len(data)},
    )
    sample_summary = sef.summarize_foram_morphometrics(data)
    if any(tags):  # one row for all specimens, then one per class
        by_class = sef.summarize_foram_morphometrics(data, group_by=["class"])
        sample_summary.insert(0, "class", ALL_SPECIMENS.lower())
        sample_summary = pd.concat([sample_summary, by_class], ignore_index=True)
    if not crops_and_masks:
        download = destination / f"SEF_{safe_name}_foram_data.csv"
        data.to_csv(download, index=False)
        summary_file = destination / f"SEF_{safe_name}_foram_summary.csv"
        sample_summary.to_csv(summary_file, index=False)
        log_file = sef.save_processing_log(log, destination / f"SEF_{safe_name}_processing_log.json")
        download = [str(download), str(summary_file), str(log_file)]
        contents = "measurements, the summary statistics and the processing log"
    else:
        with TemporaryDirectory(dir=directory) as temp:
            result = Path(temp) / "results"
            result.mkdir()
            csv = result / "foram_data.csv"
            data.to_csv(csv, index=False)
            sample_summary.to_csv(result / "foram_summary.csv", index=False)
            size_histogram(data, pixels_per_meter, "Max Feret diameter", path=result / "size_distribution.png")
            output = export_specimens(image, grains, data, metadata, csv, output_dir=result / "specimens")
            manifest_file = output / "manifest.csv"
            manifest = pd.read_csv(manifest_file)
            manifest["source_image"] = name
            manifest["morphometrics_csv"] = csv.name
            manifest.to_csv(manifest_file, index=False)
            sef.plot_labelled_specimens(
                image, session["polygons"], path=result / "labelled_specimens.png",
                title=f"{metadata['sample_id']}: {len(data)} specimens, numbered by foram_id")
            detection = session.get("detection")
            if detection:
                sef.plot_segmentation_steps(
                    image, detection["prediction"], detection["boxes"], detection["polygons"],
                    dropped=detection["dropped"], path=result / "segmentation_steps.png")
            # A label mask of the whole image (pixel value = foram_id): with the
            # original image it is a training pair for fine-tuning.
            from segmenteveryforam.mask_io import save_label_png
            save_label_png(session["polygons"], image.shape, result / f"{image_id}_labels.png")
            sef.save_processing_log(log, result / "processing_log.json")
            pending = make_archive(str(Path(temp) / "pending"), "zip", root_dir=result)
            # Named after the sample, so several downloads are easy to tell apart.
            download = destination / f"SEF_{safe_name}.zip"
            Path(pending).replace(download)
            download = [str(download)]
        contents = "measurements, summary statistics, crops, masks, figures and the processing log"
    return session, download, (
        f"Exported {contents} for {len(data)} specimens. {scale_note}"
        f"Calibration: {pixels_per_meter * 1e-6:.4g} px per µm."
    )


# Gradio shows a crosshair over clickable images; an ordinary arrow is easier to
# place precisely, for example on the ends of a scale bar (its tip is the click point).
CSS = """
#review-image img, #review-image .selectable { cursor: default !important; }
.sef-header { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px;
              padding: 8px 4px 4px; }
.sef-header h1 { font-size: 2.1rem; font-weight: 600; letter-spacing: -0.02em; margin: 0; line-height: 1.15; }
.sef-header p { margin: 6px 0 0; font-size: 1.02rem; color: var(--body-text-color-subdued); }
.sef-header .links { margin-top: 10px; font-size: 0.95rem; }
.sef-header a { color: var(--color-accent); text-decoration: none; margin-right: 18px; }
.sef-header a:hover { color: var(--body-text-color); }
#theme-toggle { max-width: 150px; min-width: 120px; align-self: center; }
footer { opacity: 0.6; }
"""

# Theme: neutral panels with rounded cards and pill buttons, teal accents, and
# the Figtree typeface (loaded from Google Fonts; system fonts are the fallback).
THEME_ARGS = dict(
    primary_hue="teal", secondary_hue="amber", neutral_hue="zinc",
    font=["Figtree", "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=["JetBrains Mono", "ui-monospace", "monospace"],
)
THEME_SETTINGS = dict(
    body_background_fill="#f5f5f3", body_background_fill_dark="#08090b",
    background_fill_primary="#ffffff", background_fill_primary_dark="#111216",
    background_fill_secondary="#f5f5f3", background_fill_secondary_dark="#0c0d10",
    block_background_fill="#ffffff", block_background_fill_dark="#111216",
    block_border_width="1px", block_border_color="#e4e4e7", block_border_color_dark="#23252b",
    block_radius="18px", block_shadow="none", block_shadow_dark="none",
    block_label_text_weight="500", block_title_text_weight="600",
    body_text_color_subdued="*neutral_500", body_text_color_subdued_dark="*neutral_400",
    input_radius="12px", input_background_fill_dark="#18191e", input_border_color_dark="#2a2c33",
    button_large_radius="999px", button_medium_radius="999px", button_small_radius="999px",
    button_primary_background_fill="*primary_600", button_primary_background_fill_hover="*primary_700",
    button_primary_background_fill_dark="*primary_500", button_primary_background_fill_hover_dark="*primary_400",
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#06110f",
    button_secondary_background_fill="transparent", button_secondary_background_fill_dark="transparent",
    button_secondary_background_fill_hover="*neutral_100", button_secondary_background_fill_hover_dark="#1c1e24",
    button_secondary_border_color="*neutral_300", button_secondary_border_color_dark="#3a3d45",
    button_border_width="1px",
)


def theme():
    """The app's Gradio theme (built on demand so importing web_app stays light)."""
    args = dict(THEME_ARGS)
    args["font"] = [gr.themes.GoogleFont("Figtree", weights=(400, 500, 600))] + args["font"][1:]
    args["font_mono"] = [gr.themes.GoogleFont("JetBrains Mono")] + args["font_mono"][1:]
    return gr.themes.Base(radius_size=gr.themes.sizes.radius_lg, **args).set(**THEME_SETTINGS)


# Light/dark switch: Gradio marks dark mode with a "dark" class on <body>; the
# choice is remembered in this browser.
TOGGLE_JS = """() => {
  const dark = document.body.classList.toggle('dark');
  try { localStorage.setItem('sef-theme', dark ? 'dark' : 'light'); } catch (e) {}
}"""
RESTORE_THEME_JS = """() => {
  try {
    const saved = localStorage.getItem('sef-theme');
    if (saved === 'dark') document.body.classList.add('dark');
    if (saved === 'light') document.body.classList.remove('dark');
  } catch (e) {}
}"""


def launch(**kwargs):
    """Start the web app with its theme and style, for example from Colab: launch(share=True)."""
    kwargs.setdefault("max_file_size", "100mb")
    return build_app().launch(theme=theme(), css=CSS, **kwargs)


def keep_outputs(fn, count):
    """Wrap an event handler so that a gr.Error is shown as a pop-up and leaves
    every output as it was. Raised directly, Gradio marks each output with an
    "Error" badge and blanks the image until a later action succeeds."""
    @functools.wraps(fn)
    def handler(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except gr.Error as error:
            gr.Warning(getattr(error, "message", str(error)), title="Not done")
            return gr.skip() if count == 1 else tuple(gr.skip() for _ in range(count))
    return handler


def build_app():
    with gr.Blocks(title="SegmentEveryForam", delete_cache=(3600, 7200)) as app:
        # The style also travels with the app, so the arrow pointer shows however it is
        # launched (Colab, a notebook, the Space), not only through launch(css=...).
        gr.HTML(f"<style>{CSS}</style>", padding=False)
        session = gr.State(time_to_live=7200, delete_callback=clear_session)
        with gr.Row(equal_height=False):
            gr.HTML(
                '<div class="sef-header"><div><h1>SegmentEveryForam</h1>'
                '<p>Segment every foraminifer on a microscope image, review the masks, and export calibrated '
                'measurements.</p><p class="links">'
                '<a href="https://github.com/Geogabriel/SegmentEveryForam" target="_blank">GitHub</a>'
                '<a href="https://doi.org/10.5281/zenodo.24554300" target="_blank">Cite SegmentEveryForam</a>'
                '</p></div></div>',
                padding=False)
            theme_toggle = gr.Button("Light / dark", elem_id="theme-toggle", size="sm", scale=0)
        theme_toggle.click(None, js=TOGGLE_JS)
        app.load(None, js=RESTORE_THEME_JS)
        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.File(label="Microscope image", file_types=[".png", ".jpeg", ".jpg", ".tif", ".tiff"])
                run = gr.Button("Run segmentation", variant="primary")
                examples = {name: info for name, info in example_info().items()
                            if (EXAMPLES_DIR / name).exists()}
                if examples:
                    # A hidden image component makes the examples show as
                    # thumbnails; choosing one opens it with its scale bar.
                    example_image = gr.Image(type="filepath", visible=False)
                    example_picker = gr.Examples(
                        [[str(EXAMPLES_DIR / name)] for name in examples], [example_image],
                        label="Or try an example (click a picture)", examples_per_page=len(examples))
                mode = gr.Radio([REVIEW, ZOOM, ADD, BOX, REMOVE, MERGE, SPLIT, FIX, TAG, CALIBRATE], value=REVIEW, label="Review tool")
                with gr.Accordion("Classes", open=False) as classes_box:
                    tag_class = gr.Radio(DEFAULT_CLASSES, value=DEFAULT_CLASSES[0], label="Class to tag with",
                                         info=f"Choose \"{TAG}\", then click masks. Click a tagged mask "
                                              "again with the same class to untag it.")
                    with gr.Row():
                        new_class = gr.Textbox(label="New class", placeholder="Globigerinoides ruber", scale=3)
                        add_class_button = gr.Button("Add class", scale=1)
                undo_button = gr.Button("Undo last edit")
                scale = gr.Number(label="Printed scale-bar length (µm)", value=None)
                known = gr.Number(label="Known calibration (pixels per meter, optional override)", value=None)
                with gr.Row():
                    min_size = gr.Number(label="Minimum size (µm, equivalent diameter)", value=None, scale=2)
                    remove_small_button = gr.Button("Remove smaller specimens", scale=1)
                with gr.Row():
                    remove_numbers_box = gr.Textbox(label="Remove specimens by number", placeholder="100, 101",
                                                    scale=2)
                    remove_numbers_button = gr.Button("Remove these specimens", scale=1)
                remove_edge_button = gr.Button("Remove specimens on the image edge")
                with gr.Accordion("Filter by measurement", open=False):
                    filter_choice = gr.Dropdown(list(FILTER_CHOICES), value=None, label="Measurement",
                                                info="Specimens outside the range are outlined in red before removal.")
                    with gr.Row():
                        filter_low = gr.Number(label="From", value=None)
                        filter_high = gr.Number(label="To", value=None)
                    filter_button = gr.Button("Remove specimens outside the range")
            with gr.Column(scale=3):
                with gr.Tabs(selected="review") as view_tabs:
                    with gr.Tab("Review masks", id="review"):
                        preview = gr.Image(label="Specimen masks", interactive=False, height=625, format="png",
                                           elem_id="review-image")
                        with gr.Row():
                            zoom_out_button = gr.Button("Zoom out", size="sm")
                            whole_button = gr.Button("Whole image", size="sm")
                    with gr.Tab("Compare with original", id="compare") as compare_tab:
                        slider = gr.ImageSlider(label="Drag the handle: original photo on the left, masks "
                                                      "on the right", type="pil", format="jpeg", max_height=625,
                                                interactive=False)
                    # Opens when a mask is clicked with "Fix a mask"; Apply or Cancel return to Review masks.
                    with gr.Tab("Fix a mask", id="fix", visible=False) as fix_box:
                        gr.Markdown("Paint green to add to the mask, red to cut it away. The eraser removes "
                                    "paint. A cut that splits the mask makes each piece its own specimen.")
                        fix_canvas = gr.ImageEditor(
                            label="Fix the mask", type="numpy", image_mode="RGBA", sources=(), transforms=(),
                            layers=False, height=625, format="png",
                            brush=gr.Brush(default_size=12, colors=[ADD_PAINT, CUT_PAINT],
                                           default_color=ADD_PAINT, color_mode="fixed"),
                            eraser=gr.Eraser(default_size=12))
                        with gr.Row():
                            apply_fix_button = gr.Button("Apply mask edits", variant="primary")
                            cancel_fix_button = gr.Button("Cancel")
                legend = gr.HTML("")
                status = gr.Textbox(label="Status", interactive=False)
                table = gr.Dataframe(label="Measurements", interactive=False, max_height=400)
                summary_group = gr.Dropdown([ALL_SPECIMENS], value=ALL_SPECIMENS, label="Summary for")
                summary = gr.Dataframe(label="Summary", interactive=False)
                with gr.Row():
                    histogram_choice = gr.Dropdown(list(HISTOGRAM_CHOICES), value="Max Feret diameter",
                                                   label="Size distribution", scale=1)
                    histogram = gr.Plot(show_label=False, scale=2)
        with gr.Row():
            sample = gr.Textbox(label="Sample ID")
            species = gr.Textbox(label="Species")
            depth = gr.Number(label="Depth (m CCSF)", value=None)
            age = gr.Number(label="Age (Ma)", value=None)
        crops = gr.Checkbox(value=True, label="Include specimen crops and masks (ZIP). Untick to export only the measurements CSV.")
        save = gr.Button("Export", variant="primary")
        download = gr.File(label="Results", interactive=False, file_count="multiple")
        run.click(segment, [upload, session], [session, preview, sample, scale, known, download, status, table],
                  concurrency_id="workflow").then(fix_editor, [session], [fix_box, fix_canvas, view_tabs])
        if examples:
            example_picker.load_input_event.then(
                lambda path: path, [example_image], [upload]).then(
                run_example, [example_image, session],
                [session, preview, sample, scale, known, download, status, table], concurrency_id="workflow").then(
                fix_editor, [session], [fix_box, fix_canvas, view_tabs])
        preview.select(edit, [session, mode, scale, known, tag_class], [session, preview, download, status, table],
                       concurrency_id="workflow").then(fix_editor, [session], [fix_box, fix_canvas, view_tabs])
        undo_button.click(undo, [session, scale, known], [session, preview, download, status, table],
                          concurrency_id="workflow").then(fix_editor, [session], [fix_box, fix_canvas, view_tabs])
        apply_fix_button.click(apply_fix, [session, fix_canvas, scale, known],
                               [session, preview, download, status, table, fix_box, view_tabs],
                               concurrency_id="workflow")
        cancel_fix_button.click(close_fix, [session], [session, fix_box, view_tabs])
        mode.change(close_fix, [session], [session, fix_box, view_tabs])
        table.select(select_row, [session, scale, known], [session, preview, status, table],
                     concurrency_id="workflow")
        for number in (scale, known):
            # always_last: while one update runs, later keystrokes are not dropped; the
            # final value is always applied (typing "500" used to stop at "50").
            number.input(refresh_table, [session, scale, known], [table], concurrency_id="workflow",
                         trigger_mode="always_last").then(
                analysis, [session, scale, known, histogram_choice, summary_group],
                [summary, histogram, summary_group, legend], concurrency_id="workflow", show_progress="hidden")
        remove_small_button.click(remove_small, [session, min_size, scale, known],
                                  [session, preview, download, status, table], concurrency_id="workflow")
        zoom_out_button.click(zoom_out, [session], [session, preview, status], concurrency_id="workflow")
        whole_button.click(whole_image, [session], [session, preview, status], concurrency_id="workflow")
        for trigger in (remove_numbers_button.click, remove_numbers_box.submit):
            trigger(remove_numbers, [session, remove_numbers_box, scale, known],
                    [session, preview, download, status, table, remove_numbers_box], concurrency_id="workflow")
        remove_edge_button.click(remove_edge, [session, scale, known], [session, preview, download, status, table],
                                 concurrency_id="workflow")
        analysis_inputs = [session, scale, known, histogram_choice, summary_group]
        analysis_outputs = [summary, histogram, summary_group, legend]
        table.change(analysis, analysis_inputs, analysis_outputs, concurrency_id="workflow", show_progress="hidden",
                     trigger_mode="always_last")
        for control in (histogram_choice, summary_group):
            control.input(analysis, analysis_inputs, analysis_outputs, concurrency_id="workflow",
                          show_progress="hidden")
        add_class_button.click(add_class, [session, new_class], [session, tag_class, new_class, status])
        new_class.submit(add_class, [session, new_class], [session, tag_class, new_class, status])
        mode.change(lambda chosen: gr.update(open=True) if chosen == TAG else gr.skip(), [mode], [classes_box])
        compare_tab.select(compare_images, [session], [slider], concurrency_id="workflow")
        filter_choice.change(filter_range, [session, filter_choice, scale, known], [filter_low, filter_high],
                             concurrency_id="workflow").then(
            preview_filter, [session, filter_choice, filter_low, filter_high, scale, known],
            [session, preview, status], concurrency_id="workflow")
        for bound in (filter_low, filter_high):
            bound.input(preview_filter, [session, filter_choice, filter_low, filter_high, scale, known],
                        [session, preview, status], concurrency_id="workflow", trigger_mode="always_last")
        filter_button.click(apply_filter, [session, filter_choice, filter_low, filter_high, scale, known],
                            [session, preview, download, status, table], concurrency_id="workflow")
        save.click(export, [session, sample, species, depth, age, scale, known, crops], [session, download, status], concurrency_id="workflow")
        # Gradio's number boxes show an empty initial value as 0, which users
        # could export as a real depth or age. Clearing them on load shows
        # them as blank.
        app.load(lambda: (None,) * 7, outputs=[scale, known, depth, age, min_size, filter_low, filter_high])
    for block_fn in app.fns.values():
        if block_fn.fn is not None and block_fn.outputs:
            block_fn.fn = keep_outputs(block_fn.fn, len(block_fn.outputs))
    return app.queue()


if __name__ == "__main__":
    if ON_SPACE:
        # Download both checkpoints at startup, so no visitor waits for them. The
        # models themselves are built inside the GPU functions: building SAM 2 in
        # the main process fails under ZeroGPU's CUDA emulation (part of it picks
        # its device itself), and Keras must not touch CUDA there (see ON_SPACE).
        try:
            checkpoints()
        except Exception as error:  # pragma: no cover - only on Hugging Face
            print(f"Downloading the checkpoints at startup failed ({error}); they will download on first use.")
        launch()  # Hugging Face sets the address and port
    else:
        launch(server_name="127.0.0.1", share=False)
