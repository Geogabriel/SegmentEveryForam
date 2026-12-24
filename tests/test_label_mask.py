"""The 16-bit PNG label mask in the export (a training pair with the original image)."""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from segmenteveryforam import mask_io  # noqa: E402


def test_label_png_round_trip_keeps_values_above_255(tmp_path):
    polygons = [shapely.box(x - 0.4, -0.4, x + 0.4, 0.4) for x in range(300)]  # one pixel each, row 0
    path = mask_io.save_label_png(polygons, (2, 300), tmp_path / "ü_labels.png")
    labels = mask_io.read_label_png(path)
    assert labels.dtype == np.uint16 and labels.shape == (2, 300)
    assert labels[0, 299] == 300 and labels[1].max() == 0
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_pixel_belongs_to_the_polygon_holding_its_centre():
    labels = mask_io.polygons_to_labels([shapely.box(1.5, 1.5, 3.5, 2.5)], (5, 5))
    assert labels.sum() == 2 and labels[2, 2] == labels[2, 3] == 1


def test_too_many_specimens_for_16_bits():
    with pytest.raises(ValueError):
        mask_io.polygons_to_labels([shapely.Point(0, 0)] * (mask_io.MAX_LABEL + 1), (2, 2))


def test_export_zip_has_label_mask_numbered_by_foram_id():
    import cv2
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
            data = archive.read("tray_labels.png")
        labels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        assert labels.dtype == np.uint16 and labels.shape == (300, 400)
        assert labels[100, 100] == 1 and labels[100, 300] == 2 and labels[0, 0] == 0
        assert (labels == 1).sum() == pytest.approx(polygons[0].area, rel=0.02)
    finally:
        web_app.clear_session(session)
