"""Run the SegmentEveryForam browser interface on a GPU workstation."""

import hashlib
import json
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
COLORS = [(74, 222, 167), (255, 172, 80), (115, 173, 255), (234, 151, 226)]
REVIEW = "Inspect masks"
ADD = "Add a missed specimen"
BOX = "Add a specimen with a box"
REMOVE = "Remove a mask"
CALIBRATE = "Mark scale-bar endpoints"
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
def checkpoints():
    """Download the U-Net and SAM 2.1 checkpoints once and record their checksums."""
    import torch

    if not ON_SPACE and not torch.cuda.is_available():
        raise gr.Error("Run the app in an environment where PyTorch can access a CUDA GPU.")

    import segmenteveryforam as sef

    directory = Path(os.environ.get("SEF_MODEL_DIR", Path.home() / ".cache" / "segmenteveryforam"))
    directory.mkdir(parents=True, exist_ok=True)
    unet_path = checkpoint(directory, "best_val_loss.keras", UNET_URL, is_zipfile)
    sam_path = checkpoint(directory, "sam2.1_hiera_large.pt", SAM_URL, is_zipfile)
    MODEL_INFO.update(
        unet={**sef.describe_file(unet_path), "url": UNET_URL},
        sam={**sef.describe_file(sam_path), "url": SAM_URL, "config": SAM_CONFIG},
    )
    return unet_path, sam_path


@lru_cache(maxsize=1)
def sam_model():
    """SAM 2.1 Large on CUDA. On a ZeroGPU Space, call it only inside a GPU function."""
    from sam2.build_sam import build_sam2

    _, sam_path = checkpoints()
    return build_sam2(SAM_CONFIG, str(sam_path), device="cuda")


@lru_cache(maxsize=1)
def unet_model():
    """The U-Net, built on CUDA. On a ZeroGPU Space, call it only inside a GPU function."""
    import keras

    import segmenteveryforam as sef

    unet_path, _ = checkpoints()
    with keras.device("cuda"):
        return sef.load_unet(unet_path)


def models():
    """The U-Net and SAM, both on CUDA."""
    return unet_model(), sam_model()


@gpu(duration=60)
def detect_specimens(image):
    """Run the U-Net and SAM box prompts on one image (the GPU step of segmentation).

    Returns plain arrays and polygons so a ZeroGPU worker can send them back.
    """
    import segmenteveryforam as sef

    import keras

    unet, sam = models()
    with keras.device("cuda"):  # Keras puts the U-Net's inputs on the GPU
        found, prediction, boxes = sef.predict_with_box_prompts(image, unet, sam)
    prediction = (np.clip(prediction, 0, 1) * 255).astype(np.uint8)  # 8-bit saves memory
    return found, prediction, np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


@gpu(duration=20)
def sam_box_outline(image, box):
    """Ask SAM for the outline of the specimen inside a box (x0, y0, x1, y1)."""
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from segmenteveryforam.interactions import predict_from_prompts

    predictor = SAM2ImagePredictor(sam_model())
    predictor.set_image(image)
    sx, sy = predict_from_prompts(predictor, box=list(box))
    if sx is None:
        return np.empty(0), np.empty(0)
    return np.asarray(sx, dtype=float), np.asarray(sy, dtype=float)


@gpu(duration=20)
def sam_outline(image, x, y):
    """Ask SAM for the outline of the specimen under one clicked point."""
    import segmenteveryforam as sef
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor(sam_model())
    predictor.set_image(image)
    sx, sy, _ = sef.one_point_prompt(x, y, image, predictor)
    return np.asarray(sx, dtype=float), np.asarray(sy, dtype=float)


def label_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has only a small bitmap font.
        return ImageFont.load_default()


def review_image(session):
    canvas = Image.fromarray(session["image"]).convert("RGBA")
    # Scale labels and markers with the image so they stay legible when the
    # preview is shrunk to fit the page.
    unit = max(1, round(max(canvas.size) / 1000))
    overlay = Image.new("RGBA", canvas.size)
    draw = ImageDraw.Draw(overlay)
    selected = session.get("selected")
    for index, polygon in enumerate(session["polygons"]):
        color = COLORS[index % len(COLORS)]
        if index == selected:
            outline, fill, width = (*HIGHLIGHT, 255), (*HIGHLIGHT, 90), 5 * unit
        else:
            outline, fill, width = (*color, 255), (*color, 65), 2 * unit
        draw.polygon(list(polygon.exterior.coords), fill=fill, outline=outline, width=width)
        for ring in polygon.interiors:
            draw.polygon(list(ring.coords), fill=(0, 0, 0, 0), outline=outline, width=width)
    canvas = Image.alpha_composite(canvas, overlay).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = label_font(16 * unit)
    for index, polygon in enumerate(session["polygons"], start=1):
        point = polygon.representative_point()
        draw.text((point.x, point.y), str(index), font=font, anchor="mm", fill="white",
                  stroke_width=2 * unit, stroke_fill="black")
    points = session["points"]
    if len(points) == 2:
        draw.line(points, fill="yellow", width=3 * unit)
    radius = 5 * unit
    for x, y in points:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill="yellow", outline="black", width=unit)
    corners = session.get("box_points") or []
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


def measurement_table(session, scale_um=None, pixels_per_meter=None):
    """Build the measurement table, in millimetres once the scale is known."""
    import pandas as pd

    ppm = current_calibration(session, scale_um, pixels_per_meter)
    length, area = ("mm", "mm²") if ppm else ("px", "px²")
    units = {"area": f" ({area})", "length": f" ({length})", "ratio": ""}
    headings = ["#"] + [name + units[kind] for _, name, kind in TABLE_COLUMNS]
    if not session or not session["polygons"]:
        return gr.Dataframe(value=pd.DataFrame(columns=headings), label="Measurements")

    import segmenteveryforam as sef

    summary = pd.DataFrame(pixel_measurements(session)).reindex(
        columns=["area", "perimeter", "major_axis_length", "minor_axis_length",
                 "orientation", "centroid-0", "centroid-1"])
    # get_foram_morphometrics expects meters and reports millimetres. Without a
    # calibration, 1000 px per meter makes its millimetre columns pixels.
    meters_per_px = 1 / (ppm or 1000)
    summary["area"] *= meters_per_px ** 2
    for column in ["perimeter", "major_axis_length", "minor_axis_length"]:
        summary[column] *= meters_per_px
    data = sef.get_foram_morphometrics(summary)
    table = pd.DataFrame({"#": range(1, len(data) + 1)})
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
    if polygons is None:
        found, prediction, boxes = detect_specimens(image)
        polygons, _, nested = sef.remove_nested_polygons(found)
        # Kept for the segmentation-steps figure in the export.
        detection = {"prediction": prediction, "boxes": boxes, "polygons": list(polygons),
                     "dropped": len(nested)}
        segmentation = {"source": "U-Net and SAM 2.1 box prompts", "masks_from_models": len(found),
                        "nested_masks_removed": len(nested)}
    else:
        nested = []
        detection = None
        segmentation = {"source": "stored example masks", "masks_from_file": len(polygons)}
    segmentation["seconds"] = round(time.perf_counter() - started, 2)
    session = {"image": image, "name": path.name, "polygons": list(polygons),
               "points": [tuple(point) for point in points], "history": [], "selected": None,
               "directory": None, "initial": list(polygons), "size_filters": [], "detection": detection,
               "provenance": {"image": {"file": path.name, "width": image.shape[1], "height": image.shape[0],
                                        "sha256": image_sha256},
                              "segmentation": segmentation}}
    preview = review_image(session)
    clear_session(previous)
    found_text = f"Detected {len(polygons)} specimens"
    if nested:
        found_text += (f" (and dropped {len(nested)} small mask{'s' if len(nested) != 1 else ''} "
                       "lying inside larger ones)")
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
    history.append((list(session["polygons"]), list(session["points"]), list(session.get("size_filters", []))))
    del history[:-UNDO_LIMIT]
    # Mask numbers can change, so drop the highlight.
    session["selected"] = None


def undo(session, scale_um=None, pixels_per_meter=None):
    if not session or not session.get("history"):
        raise gr.Error("There is nothing to undo.")
    session["polygons"], session["points"], session["size_filters"] = session["history"].pop()
    session["selected"] = None
    remaining = len(session["history"])
    return session, review_image(session), None, (
        f"Undid the last edit. {len(session['polygons'])} specimens in the current review"
        + (f"; {remaining} more edit{'s' if remaining != 1 else ''} can be undone." if remaining else ".")
    ), measurement_table(session, scale_um, pixels_per_meter)


def equivalent_diameter_um(polygon, pixels_per_meter):
    return 2 * math.sqrt(polygon.area / math.pi) / pixels_per_meter * 1e6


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
    return highlight(session, row, scale_um, pixels_per_meter)


def check_scale_length(session, scale_um):
    """Warn when the printed length typed in equals the bar's length in pixels."""
    points = session["points"] if session else []
    if len(points) == 2 and valid_number(scale_um) and abs(scale_um - math.dist(*points)) < 1:
        gr.Warning(
            f"{scale_um:g} µm is the scale bar's length in pixels. Enter the length printed on "
            "the bar instead (for example 500). If the bar really is labelled "
            f"{scale_um:g} µm, ignore this message.", duration=15)


def refresh_table(session, scale_um, pixels_per_meter):
    check_scale_length(session, scale_um)
    return measurement_table(session, scale_um, pixels_per_meter)


def edit(session, mode, scale_um=None, pixels_per_meter=None, event: gr.SelectData = None):
    skip = (gr.skip(),) * 5
    if not session:
        return skip
    x, y = event.index
    image = session["image"]
    if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
        return skip
    polygons = session["polygons"]
    if mode != BOX:
        session["box_points"] = []
    if mode == BOX:
        return add_with_box(session, x, y, scale_um, pixels_per_meter)
    if mode == REVIEW:
        from shapely.geometry import Point

        hits = [i for i, polygon in enumerate(polygons) if polygon.covers(Point(x, y))]
        session, preview, status, table = highlight(
            session, hits[-1] if hits else None, scale_um, pixels_per_meter)
        return session, preview, gr.skip(), status, table
    if mode == CALIBRATE:
        points = session["points"]
        if len(points) != 1:
            remember(session)
            session["points"] = [(x, y)]
            status = "Click the other end of the scale bar."
        elif (x, y) == points[0]:
            raise gr.Error("Choose a different point for the other end of the scale bar.")
        else:
            remember(session)
            points.append((x, y))
            status = (f"Scale bar spans {math.dist(*points):.1f} pixels. "
                      "Enter its printed length in Printed scale-bar length (µm).")
            check_scale_length(session, scale_um)
    else:
        from shapely.geometry import Point, Polygon

        point = Point(x, y)
        hits = [i for i, polygon in enumerate(polygons) if polygon.covers(point)]
        if mode == REMOVE:
            if not hits:
                raise gr.Error("Click inside the mask you want to remove.")
            remember(session)
            polygons.pop(hits[-1])
        else:
            if hits:
                raise gr.Error("Click an unmasked specimen to add it.")
            sx, sy = sam_outline(image, x, y)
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

    sx, sy = sam_box_outline(session["image"], (x0, y0, x1, y1))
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
                       "scale_bar_length_px": round(bar_px, 2), "scale_bar_length_um": scale_um}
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
    if not session["directory"]:
        session["directory"] = mkdtemp(prefix="sef-web-")
    directory = Path(session["directory"])
    destination = directory / f"{uuid4().hex[:8]}"
    destination.mkdir()
    safe_name = re.sub(r"[^\w.-]+", "_", metadata["sample_id"]).strip("._") or "sample"
    provenance = session.get("provenance", {})
    review = sef.review_counts(session.get("initial", session["polygons"]), session["polygons"])
    review["size_filters"] = session.get("size_filters", [])
    log = sef.make_processing_log(
        interface="web app", image=provenance.get("image"), models=dict(MODEL_INFO) or None,
        segmentation=provenance.get("segmentation"), review=review, calibration=calibration,
        sample={key: value for key, value in metadata.items() if key != "image_path"},
        export={"crops_and_masks": bool(crops_and_masks), "specimens": len(data)},
    )
    if not crops_and_masks:
        download = destination / f"{safe_name}_foram_data.csv"
        data.to_csv(download, index=False)
        log_file = sef.save_processing_log(log, destination / f"{safe_name}_processing_log.json")
        download = [str(download), str(log_file)]
        contents = "measurements and the processing log"
    else:
        with TemporaryDirectory(dir=directory) as temp:
            result = Path(temp) / "results"
            result.mkdir()
            csv = result / "foram_data.csv"
            data.to_csv(csv, index=False)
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
            sef.save_processing_log(log, result / "processing_log.json")
            pending = make_archive(str(Path(temp) / "pending"), "zip", root_dir=result)
            download = destination / "SegmentEveryForam_results.zip"
            Path(pending).replace(download)
            download = [str(download)]
        contents = "measurements, crops, masks, figures and the processing log"
    return session, download, (
        f"Exported {contents} for {len(data)} specimens. {scale_note}"
        f"Calibration: {pixels_per_meter * 1e-6:.4g} px per µm."
    )


# Gradio shows a crosshair over clickable images; an ordinary arrow is easier to
# place precisely, for example on the ends of a scale bar (its tip is the click point).
CSS = "#review-image img, #review-image .selectable { cursor: default !important; }"


def build_app():
    with gr.Blocks(title="SegmentEveryForam", delete_cache=(3600, 7200)) as app:
        session = gr.State(time_to_live=7200, delete_callback=clear_session)
        gr.Markdown("# SegmentEveryForam\nSegment one microscope image and export calibrated specimen measurements.")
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
                mode = gr.Radio([REVIEW, ADD, BOX, REMOVE, CALIBRATE], value=REVIEW, label="Review tool")
                undo_button = gr.Button("Undo last edit")
                scale = gr.Number(label="Printed scale-bar length (µm)", value=None)
                known = gr.Number(label="Known calibration (pixels per meter, optional override)", value=None)
                with gr.Row():
                    min_size = gr.Number(label="Minimum size (µm, equivalent diameter)", value=None, scale=2)
                    remove_small_button = gr.Button("Remove smaller specimens", scale=1)
            with gr.Column(scale=3):
                preview = gr.Image(label="Specimen masks", interactive=False, height=625, format="png",
                                   elem_id="review-image")
                status = gr.Textbox(label="Status", interactive=False)
                table = gr.Dataframe(label="Measurements", interactive=False, max_height=400)
        with gr.Row():
            sample = gr.Textbox(label="Sample ID")
            species = gr.Textbox(label="Species")
            depth = gr.Number(label="Depth (m CCSF)", value=None)
            age = gr.Number(label="Age (Ma)", value=None)
        crops = gr.Checkbox(value=True, label="Include specimen crops and masks (ZIP). Untick to export only the measurements CSV.")
        save = gr.Button("Export", variant="primary")
        download = gr.File(label="Results", interactive=False, file_count="multiple")
        run.click(segment, [upload, session], [session, preview, sample, scale, known, download, status, table],
                  concurrency_id="workflow")
        if examples:
            example_picker.load_input_event.then(
                lambda path: path, [example_image], [upload]).then(
                run_example, [example_image, session],
                [session, preview, sample, scale, known, download, status, table], concurrency_id="workflow")
        preview.select(edit, [session, mode, scale, known], [session, preview, download, status, table],
                       concurrency_id="workflow")
        undo_button.click(undo, [session, scale, known], [session, preview, download, status, table],
                          concurrency_id="workflow")
        table.select(select_row, [session, scale, known], [session, preview, status, table],
                     concurrency_id="workflow")
        for number in (scale, known):
            number.input(refresh_table, [session, scale, known], [table], concurrency_id="workflow")
        remove_small_button.click(remove_small, [session, min_size, scale, known],
                                  [session, preview, download, status, table], concurrency_id="workflow")
        save.click(export, [session, sample, species, depth, age, scale, known, crops], [session, download, status], concurrency_id="workflow")
        # Gradio's number boxes show an empty initial value as 0, which users
        # could export as a real depth or age. Clearing them on load shows
        # them as blank.
        app.load(lambda: (None,) * 5, outputs=[scale, known, depth, age, min_size])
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
        build_app().launch(max_file_size="50mb", css=CSS)  # Hugging Face sets the address and port
    else:
        build_app().launch(server_name="127.0.0.1", share=False, max_file_size="50mb", css=CSS)
