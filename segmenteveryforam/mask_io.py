"""Read and write specimen outlines as label images, ImageJ ROIs and GeoJSON.

SEF's outlines are shapely polygons in image pixel coordinates, with each
pixel's centre at integer (x, y) and its square spanning ±0.5 around it.
ImageJ puts pixel corners on integers instead, so ImageJ ROI coordinates are
SEF coordinates plus 0.5; the functions here convert both ways.

Typical uses:

- ``save_label_image`` / ``save_imagej_rois``: give SEF's outlines to ImageJ or
  Fiji (open the TIFF, or the ROI zip in the ROI Manager);
- ``read_outlines``: read reference outlines traced in ImageJ (an ROI zip or
  .roi file), a label image (each object a different value), a black-and-white
  mask (separate objects found by connectivity), or SEF/GeoJSON polygons.
"""
import json
from pathlib import Path

import numpy as np

IMAGEJ_OFFSET = 0.5  # ImageJ coordinate = SEF coordinate + 0.5


def polygons_to_labels(polygons, shape):
    """A label image: 0 is background, and polygon i (from 0) has value i + 1.

    A pixel belongs to a polygon when its centre lies inside it. Where outlines
    overlap, the later polygon wins.
    """
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    height, width = shape[:2]
    if not len(polygons):
        return np.zeros((height, width), np.uint16 if len(polygons) < 65535 else np.uint32)
    dtype = np.uint16 if len(polygons) < 65535 else np.uint32
    return rasterize(((polygon, index) for index, polygon in enumerate(polygons, start=1)),
                     out_shape=(height, width), transform=Affine.translation(-0.5, -0.5),
                     fill=0, dtype=dtype)


def labels_to_polygons(labels):
    """One polygon per label value (the largest part, holes kept), in label order.

    Returns (values, polygons). A label made of several parts keeps its largest.
    """
    from rasterio.features import shapes
    from rasterio.transform import Affine
    from shapely.geometry import shape

    labels = np.asarray(labels)
    if labels.dtype == bool:
        labels = labels.astype(np.uint8)
    found = {}
    for geometry, value in shapes(labels.astype(np.int32), mask=labels > 0,
                                  transform=Affine.translation(-0.5, -0.5)):
        polygon = shape(geometry)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        value = int(value)
        if value not in found or polygon.area > found[value].area:
            found[value] = polygon
    values = sorted(found)
    return values, [found[value] for value in values]


def binary_to_labels(mask):
    """Label the separate objects in a black-and-white mask (8-connected)."""
    from skimage.measure import label

    return label(np.asarray(mask) > 0, connectivity=2).astype(np.uint32)


def save_label_image(polygons, shape, path):
    """Save the outlines as a 16-bit (or 32-bit) label TIFF that ImageJ and Fiji open."""
    import tifffile

    labels = polygons_to_labels(polygons, shape)
    tifffile.imwrite(path, labels, compression="zlib")
    return Path(path)


def save_imagej_rois(polygons, path, names=None):
    """Save the outlines as an ImageJ ROI zip, to open in ImageJ's ROI Manager."""
    import roifile

    rois = []
    for index, polygon in enumerate(polygons, start=1):
        coords = np.asarray(polygon.exterior.coords)[:-1] + IMAGEJ_OFFSET
        name = str(names[index - 1]) if names is not None else f"{index:04d}"
        rois.append(roifile.ImagejRoi.frompoints(coords, name=name))
    path = Path(path)
    if path.exists():
        path.unlink()  # roiwrite appends to an existing zip
    roifile.roiwrite(path, rois)
    return path


def read_imagej_rois(path):
    """Polygons (in SEF coordinates) from an ImageJ ROI zip or .roi file.

    Polygon, freehand and traced ROIs (such as those from Analyze Particles or
    the wand tool) are read point by point; rectangles and ovals are converted
    from their bounding box. Lines and points are skipped.
    """
    import roifile
    from shapely import affinity
    from shapely.geometry import Point, Polygon, box

    rois = roifile.roiread(path)
    if not isinstance(rois, list):
        rois = [rois]
    polygons = []
    area_types = (roifile.ROI_TYPE.POLYGON, roifile.ROI_TYPE.FREEHAND, roifile.ROI_TYPE.TRACED)
    for roi in rois:
        if roi.roitype == roifile.ROI_TYPE.RECT and not roi.composite:
            polygon = box(roi.left, roi.top, roi.right, roi.bottom)
        elif roi.roitype == roifile.ROI_TYPE.OVAL:
            cx, cy = (roi.left + roi.right) / 2, (roi.top + roi.bottom) / 2
            polygon = affinity.scale(Point(cx, cy).buffer(1, quad_segs=64),
                                     (roi.right - roi.left) / 2, (roi.bottom - roi.top) / 2)
        elif roi.roitype in area_types or roi.composite:
            parts = roi.coordinates(multi=True)
            rings = [Polygon(part) for part in parts if len(part) >= 3]
            if not rings:
                continue
            polygon = max(rings, key=lambda ring: ring.area)
        else:
            continue
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.geom_type == "MultiPolygon":
            polygon = max(polygon.geoms, key=lambda part: part.area)
        if polygon.is_empty:
            continue
        polygons.append(affinity.translate(polygon, -IMAGEJ_OFFSET, -IMAGEJ_OFFSET))
    return polygons


def read_geojson(path):
    """Polygons from a GeoJSON FeatureCollection in image pixel coordinates (as SEF saves them)."""
    from shapely.geometry import shape

    features = json.loads(Path(path).read_text(encoding="utf-8"))["features"]
    return [shape(feature["geometry"]) for feature in features]


def read_outlines(path, shape=None):
    """Outlines from any supported file, as polygons in SEF coordinates.

    - ``.zip`` or ``.roi``: ImageJ ROIs;
    - ``.geojson`` or ``.json``: polygons;
    - an image (``.tif``, ``.tiff``, ``.png``): a label image if it has more than
      two values, otherwise a black-and-white mask whose separate objects are
      found by connectivity.

    ``shape`` is not needed for reading; it is accepted for symmetry with
    ``polygons_to_labels``.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".zip", ".roi"):
        return read_imagej_rois(path)
    if suffix in (".geojson", ".json"):
        return read_geojson(path)
    image = read_image_array(path)
    if image.ndim == 3:  # a colour or RGBA mask: any non-black pixel is foreground
        image = image[..., :3].max(axis=2)
    values = np.unique(image)
    if len(values) <= 2:
        image = binary_to_labels(image)
    return labels_to_polygons(image)[1]


def read_image_array(path):
    """Pixel values of an image file, without changing them (16-bit labels stay intact)."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        return np.asarray(tifffile.imread(path))
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image)
