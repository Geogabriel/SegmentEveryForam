"""Outline files (label TIFF, ImageJ ROIs, GeoJSON) and the evaluation against reference outlines."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely import affinity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from segmenteveryforam import mask_io  # noqa: E402
import evaluate_masks  # noqa: E402

SHAPE = (160, 220)


def outlines():
    return [shapely.Point(50, 40).buffer(20), affinity.scale(shapely.Point(120, 90).buffer(15), 1.6, 1),
            shapely.Point(30, 120).buffer(10)]


@pytest.mark.parametrize("name", ["labels.tif", "rois.zip", "mask.png", "outlines.geojson"])
def test_every_format_round_trips_to_the_same_pixels(tmp_path, name):
    from PIL import Image

    polygons = outlines()
    labels = mask_io.polygons_to_labels(polygons, SHAPE)
    path = tmp_path / name
    if name.endswith(".tif"):
        mask_io.save_label_image(polygons, SHAPE, path)
    elif name.endswith(".zip"):
        mask_io.save_imagej_rois(polygons, path)
    elif name.endswith(".png"):
        Image.fromarray(((labels > 0) * 255).astype(np.uint8)).save(path)
    else:
        import web_app
        web_app.save_masks(polygons, path)
    back = mask_io.read_outlines(path)
    assert len(back) == 3
    assert np.array_equal(mask_io.polygons_to_labels(back, SHAPE) > 0, labels > 0)


def test_imagej_coordinates_put_pixel_corners_on_integers(tmp_path):
    import roifile

    pixel = shapely.box(-0.5, -0.5, 0.5, 0.5)  # SEF: the square of pixel (0, 0)
    mask_io.save_imagej_rois([pixel], tmp_path / "one.zip")
    roi = roifile.roiread(tmp_path / "one.zip")[0]
    corners = np.asarray(roi.coordinates())
    assert corners.min() == 0 and corners.max() == 1  # ImageJ: pixel (0, 0) spans 0..1


def test_label_image_is_16_bit_and_numbered_in_order(tmp_path):
    import tifffile

    mask_io.save_label_image(outlines(), SHAPE, tmp_path / "labels.tif")
    labels = tifffile.imread(tmp_path / "labels.tif")
    assert labels.dtype == np.uint16 and list(np.unique(labels)) == [0, 1, 2, 3]
    assert labels[40, 50] == 1 and labels[90, 120] == 2 and labels[120, 30] == 3


def test_evaluation_counts_matches_misses_and_extras():
    reference = outlines()
    sef = [affinity.translate(reference[0], 1, 0),  # same specimen, outline shifted 1 px
           reference[1].buffer(-1),               # same specimen, outline 1 px inside
           shapely.Point(190, 30).buffer(8)]      # an extra mask; reference[2] is missed
    table, summary = evaluate_masks.evaluate([("tray", sef, reference, 2.0, SHAPE)])
    assert summary["specimens"] == {"sef": 3, "reference": 3, "matched": 2, "extra": 1, "missed": 1}
    assert summary["detection"]["precision"] == pytest.approx(2 / 3)
    assert summary["detection"]["recall"] == pytest.approx(2 / 3)
    assert summary["units"] == "µm"
    matched = table[table.status == "matched"]
    assert set(matched.sef_id) == {1, 2} and set(matched.reference_id) == {1, 2}
    assert (matched.iou > 0.85).all()  # a 1 px change of outline on a 30-50 px specimen
    shrunk = matched[matched.sef_id == 2].iloc[0]
    assert shrunk.sef_area < shrunk.reference_area  # the outline 1 px inside has a smaller area
    # 2 px per µm: areas in µm² are a quarter of the pixel areas
    assert shrunk.reference_area == pytest.approx(reference[1].area / 4)
    assert summary["agreement"]["area"]["median_difference_percent"] < 0


def test_specimens_on_the_image_edge_can_be_left_out():
    inside = shapely.Point(100, 80).buffer(10)
    on_edge = shapely.Point(3, 80).buffer(10)
    _, summary = evaluate_masks.evaluate([("tray", [inside, on_edge], [inside, on_edge], None, SHAPE)],
                                         exclude_edge=True)
    assert summary["specimens"]["reference"] == 1 and summary["specimens"]["matched"] == 1


def test_matching_is_one_to_one():
    reference = [shapely.Point(50, 50).buffer(10)]
    sef = [shapely.Point(50, 50).buffer(10), shapely.Point(51, 50).buffer(10)]  # two masks on one specimen
    _, summary = evaluate_masks.evaluate([("tray", sef, reference, None, SHAPE)])
    assert summary["specimens"]["matched"] == 1 and summary["specimens"]["extra"] == 1


def test_export_zip_carries_outlines_that_the_evaluation_reads(tmp_path):
    import web_app

    image = np.zeros((300, 400, 3), np.uint8)
    polygons = [shapely.Point(100, 100).buffer(30), shapely.Point(300, 100).buffer(20)]
    session = {"image": image, "name": "tray.png", "polygons": list(polygons), "points": [(0, 290), (100, 290)],
               "history": [], "selected": None, "directory": None, "initial": list(polygons), "size_filters": [],
               "provenance": {"image": {"file": "tray.png", "width": 400, "height": 300},
                              "segmentation": {"source": "test", "masks_from_models": 2}}}
    try:
        _, files, _ = web_app.export(session, "S1", "", None, None, 500, None, True)
        with zipfile.ZipFile(files[0]) as archive:
            names = archive.namelist()
        assert {"specimens.geojson", "specimen_labels.tif", "specimens_imagej_rois.zip"} <= set(names)
        sef, ppu, shape = evaluate_masks.read_sef(files[0])
        assert len(sef) == 2 and ppu == pytest.approx(0.2) and shape == (300, 400)
        _, summary = evaluate_masks.evaluate([("tray", sef, polygons, ppu, shape)])
        assert summary["specimens"]["matched"] == 2 and summary["overlap"]["median_iou"] == pytest.approx(1)
        out = tmp_path / "evaluation"
        evaluate_masks.main(["--sef", files[0], "--reference", str(_save_rois(polygons, tmp_path)),
                             "--out", str(out)])
        result = json.loads((out / "summary.json").read_text())
        assert result["specimens"]["matched"] == 2 and result["units"] == "µm"
        assert (out / "agreement.png").is_file() and (out / "matches.csv").is_file()
    finally:
        web_app.clear_session(session)


def _save_rois(polygons, folder):
    return mask_io.save_imagej_rois(polygons, folder / "reference.zip")
