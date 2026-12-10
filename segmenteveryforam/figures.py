"""Figures saved with exported results.

``plot_segmentation_steps`` shows how the masks were found: the U-Net's
prediction, the box prompts made from it, and the masks SAM returned.
``plot_labelled_specimens`` shows the exported specimens numbered with the
same ``foram_id`` values as the measurements table.
``plot_size_distribution`` is a histogram of one size measurement.

Both draw on a plain :class:`matplotlib.figure.Figure`, without pyplot, so
they work in scripts and web servers as well as in notebooks.
"""

import matplotlib
import numpy as np
from matplotlib import patheffects
from matplotlib.collections import PatchCollection
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Polygon as PolygonPatch, Rectangle

INTERIOR_COLOR = (0.0, 0.75, 0.65)
BOUNDARY_COLOR = (1.0, 0.85, 0.0)
BOX_COLOR = "cyan"


def _rings(polygon):
    """Yield the outer ring of a Polygon, or of each part of a MultiPolygon."""
    for part in getattr(polygon, "geoms", [polygon]):
        if not part.is_empty:
            yield np.asarray(part.exterior.coords)


def _mask_patches(polygons, ax, alpha=0.45):
    """Fill each polygon in its own colour, cycling through tab20."""
    cmap = matplotlib.colormaps["tab20"]
    patches, colors = [], []
    for index, polygon in enumerate(polygons):
        for ring in _rings(polygon):
            patches.append(PolygonPatch(ring, closed=True))
            colors.append(cmap(index % 20))
    ax.add_collection(PatchCollection(patches, facecolors=colors, edgecolors=colors,
                                      linewidths=1.0, alpha=alpha))


def _figure_size(image, panels, width=15.0):
    height, image_width = image.shape[:2]
    panel_width = width / panels
    return width, panel_width * height / image_width + 0.8


def _show(ax, image, title):
    ax.imshow(image)
    ax.set_title(title, fontsize=11)
    ax.set_axis_off()


def plot_segmentation_steps(image, prediction, boxes, polygons, *, dropped=0, path=None, dpi=200,
                            title=None):
    """Draw the three automatic segmentation steps side by side.

    Parameters
    ----------
    image : numpy.ndarray
        The RGB microscope image.
    prediction : numpy.ndarray
        U-Net class probabilities of shape (height, width, 3) for background,
        interior and boundary, as returned by ``predict_with_box_prompts``.
        Values may be 0 to 1 or 0 to 255.
    boxes : array-like of shape (n, 4)
        Box prompts as x0, y0, x1, y1 in pixels.
    polygons : list of shapely Polygon
        The masks SAM returned for the boxes, after any filtering.
    dropped : int, default 0
        How many masks were removed between SAM and ``polygons``, for example
        by :func:`remove_nested_polygons`; noted in the third panel's title.
    path : str or Path, optional
        Where to save the figure as PNG.
    dpi : int, default 200
        Resolution of the saved figure.
    title : str, optional
        A title above the three panels.

    Returns
    -------
    matplotlib.figure.Figure
    """
    image = np.asarray(image)
    prediction = np.asarray(prediction, dtype=np.float32)
    if prediction.max() > 1:
        prediction = prediction / 255.0
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)

    fig = Figure(figsize=_figure_size(image, 3), layout="constrained")
    axes = fig.subplots(1, 3)

    # A: U-Net interior and boundary probabilities over the image.
    overlay = np.zeros(prediction.shape[:2] + (4,), dtype=np.float32)
    overlay[..., :3] = INTERIOR_COLOR
    overlay[..., 3] = 0.55 * prediction[..., 1]
    boundary = prediction[..., 2] >= prediction[..., 1]
    overlay[boundary, :3] = BOUNDARY_COLOR
    overlay[boundary, 3] = 0.8 * prediction[boundary, 2]
    _show(axes[0], image, "A. U-Net prediction")
    axes[0].imshow(overlay)
    axes[0].legend(handles=[Patch(color=INTERIOR_COLOR, label="Interior"),
                            Patch(color=BOUNDARY_COLOR, label="Boundary")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=9,
                   frameon=False)

    # B: one box per connected interior region.
    _show(axes[1], image, f"B. {len(boxes)} box prompts for SAM")
    for x0, y0, x1, y1 in boxes:
        axes[1].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                    edgecolor=BOX_COLOR, linewidth=1.0))

    # C: the mask SAM returned for each box.
    masks_title = f"C. {len(polygons)} SAM masks"
    if dropped:
        masks_title += f" ({dropped} nested mask{'s' if dropped != 1 else ''} dropped)"
    _show(axes[2], image, masks_title)
    _mask_patches(polygons, axes[2])

    if title:
        fig.suptitle(title, fontsize=12)
    if path is not None:
        fig.savefig(path, dpi=dpi)
    return fig


def plot_labelled_specimens(image, polygons, *, ids=None, path=None, dpi=200, title=None,
                            width=12.0):
    """Draw the specimens with their ID numbers.

    Parameters
    ----------
    image : numpy.ndarray
        The RGB microscope image.
    polygons : list of shapely Polygon
        The specimen outlines, in the same order as the measurements table.
    ids : sequence of int, optional
        The number to write on each specimen. Defaults to 1, 2, 3 and so on,
        which matches ``foram_id`` from ``get_foram_morphometrics``.
    path : str or Path, optional
        Where to save the figure as PNG.
    dpi : int, default 200
        Resolution of the saved figure.
    title : str, optional
        A title above the image.
    width : float, default 12
        Figure width in inches.

    Returns
    -------
    matplotlib.figure.Figure
    """
    image = np.asarray(image)
    ids = list(range(1, len(polygons) + 1)) if ids is None else list(ids)
    if len(ids) != len(polygons):
        raise ValueError("Give one ID for each polygon.")

    fig = Figure(figsize=_figure_size(image, 1, width), layout="constrained")
    ax = fig.subplots()
    _show(ax, image, title or f"{len(polygons)} specimens")
    _mask_patches(polygons, ax, alpha=0.35)
    # Scale the numbers with the specimens: about a third of a typical width.
    sizes = [np.sqrt(polygon.area) for polygon in polygons if polygon.area > 0]
    typical_px = float(np.median(sizes)) if sizes else 50.0
    points_per_px = fig.get_figwidth() * 72 / image.shape[1]
    fontsize = float(np.clip(typical_px * points_per_px / 3, 6, 18))
    outline = [patheffects.withStroke(linewidth=2.5, foreground="black")]
    for number, polygon in zip(ids, polygons):
        point = polygon.representative_point()  # always inside the outline
        ax.text(point.x, point.y, str(number), ha="center", va="center", color="white",
                fontsize=fontsize, fontweight="bold", path_effects=outline)
    if path is not None:
        fig.savefig(path, dpi=dpi)
    return fig


def plot_size_distribution(values, label, *, highlight=None, title=None, path=None, dpi=150):
    """Histogram of one size measurement, such as maximum Feret diameter in µm.

    Parameters
    ----------
    values : sequence of float
        One value per specimen.
    label : str
        Axis label, including the unit.
    highlight : float, optional
        Value of one specimen to mark with a vertical line, such as the
        specimen selected in the review.
    title : str, optional
        Figure title. Defaults to the number of specimens.
    path : str or pathlib.Path, optional
        Where to save the figure. It is returned either way.
    """
    values = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    figure = Figure(figsize=(5, 3.4), dpi=dpi, layout="constrained")
    ax = figure.add_subplot()
    if len(values):
        edges = np.histogram_bin_edges(values, bins="auto")
        if len(edges) > 31:  # keep bars readable for large samples
            edges = np.histogram_bin_edges(values, bins=30)
        ax.hist(values, bins=edges, color=INTERIOR_COLOR, edgecolor="white", linewidth=0.8)
        for value, style in ((np.median(values), "--"), (np.percentile(values, 95), ":")):
            ax.axvline(value, color="0.25", linestyle=style, linewidth=1.2)
        ax.plot([], [], color="0.25", linestyle="--", label=f"median {np.median(values):.4g}")
        ax.plot([], [], color="0.25", linestyle=":", label=f"95th percentile {np.percentile(values, 95):.4g}")
        if highlight is not None and np.isfinite(highlight):
            ax.axvline(highlight, color=BOUNDARY_COLOR, linewidth=2.5, label=f"selected {highlight:.4g}")
        ax.legend(frameon=False, fontsize=8)
        ax.yaxis.get_major_locator().set_params(integer=True)
    else:
        ax.text(0.5, 0.5, "No specimens", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel(label)
    ax.set_ylabel("Number of specimens")
    ax.set_title(title or f"{len(values)} specimens", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    if path is not None:
        figure.savefig(path)
    return figure
