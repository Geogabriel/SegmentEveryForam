"""Save specimen outlines as a label mask, for example to fine-tune the models.

A label mask is an image the same size as the photo, where 0 is background
and every pixel of specimen ``foram_id`` = N has the value N. Together with
the original image it is one training pair.

The mask is saved as a 16-bit PNG: lossless, opened by most image tools, and
able to hold up to 65,535 specimens (an 8-bit image would stop at 255).
"""
from pathlib import Path

import numpy as np

MAX_LABEL = 65535


def polygons_to_labels(polygons, shape):
    """A uint16 label image: 0 is background, and polygon i (from 0) has value i + 1.

    A pixel belongs to a polygon when its centre lies inside it. Where outlines
    overlap, the later polygon wins.
    """
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    if len(polygons) > MAX_LABEL:
        raise ValueError(f"A 16-bit label mask holds at most {MAX_LABEL} specimens.")
    height, width = shape[:2]
    if not len(polygons):
        return np.zeros((height, width), np.uint16)
    return rasterize(((polygon, index) for index, polygon in enumerate(polygons, start=1)),
                     out_shape=(height, width), transform=Affine.translation(-0.5, -0.5),
                     fill=0, dtype=np.uint16)


def save_label_png(polygons, shape, path):
    """Save the outlines as a 16-bit PNG label mask and return its path."""
    import cv2

    ok, encoded = cv2.imencode(".png", polygons_to_labels(polygons, shape))
    if not ok:
        raise OSError(f"Could not encode the label mask for {path}.")
    path = Path(path)
    path.write_bytes(encoded.tobytes())  # works with non-ASCII paths, unlike cv2.imwrite
    return path


def read_label_png(path):
    """Read a label mask saved by ``save_label_png`` (values unchanged)."""
    import cv2

    data = np.frombuffer(Path(path).read_bytes(), np.uint8)
    labels = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if labels is None:
        raise OSError(f"Could not read the label mask {path}.")
    return labels
