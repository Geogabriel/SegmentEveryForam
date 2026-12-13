"""Find printed scale bars in microscope images.

A printed scale bar is a thin, straight, horizontal line of one flat colour,
usually with short end ticks, that contrasts with the background. These
functions find such lines so the scale bar can be marked automatically, and
snap a rough click to the nearest bar end.
"""

import numpy as np
from scipy import ndimage as ndi

__all__ = ["find_scale_bars", "snap_to_scale_bar"]


def find_scale_bars(image, max_thickness=10, min_length_fraction=0.02):
    """Candidate printed scale bars: thin, straight, horizontal lines of high contrast.

    Returns a list of dicts sorted best first, each with the bar's end points
    (x0, y), (x1, y) at the centres of its end ticks (or the line ends when
    there are no ticks), its length in pixels and a score.
    """
    pixels = np.asarray(image, dtype=np.float32)
    if pixels.ndim == 2:
        pixels = pixels[..., None]
    pixels = pixels[..., :3]
    # A coloured bar (red is common) is bright in only one channel, so light bars
    # are judged on each pixel's brightest channel and dark bars on its darkest.
    brightest, darkest = pixels.max(axis=2), pixels.min(axis=2)
    height, width = brightest.shape
    min_length = max(20, int(min_length_fraction * width))
    candidates = []
    for polarity in (1, -1):  # light bar on dark ground, then dark bar on light ground
        signal = brightest if polarity == 1 else -darkest
        # A bar pixel is much brighter (or darker) than the background a few pixels above and below.
        # Compare with the background on at least one side: the label text usually
        # sits on the other. The offset is larger than a bar is thick, so the
        # band along the edge of a large bright object comes out too thick to count.
        offset = max_thickness + 3
        above = np.roll(signal, offset, axis=0)
        below = np.roll(signal, -offset, axis=0)
        contrast = signal - np.minimum(above, below)
        line = contrast > 60
        # Keep only long horizontal runs.
        line = ndi.binary_opening(line, structure=np.ones((1, min_length), bool))
        labels, count = ndi.label(line)
        for index, rows_cols in enumerate(ndi.find_objects(labels), start=1):
            if rows_cols is None:
                continue
            rows, cols = rows_cols
            thickness = rows.stop - rows.start
            length = cols.stop - cols.start
            if thickness > max_thickness or length < min_length:
                continue
            y = (rows.start + rows.stop - 1) / 2
            # Without ticks the bar runs from the outer edge of its first pixel to
            # the outer edge of its last, so a 73-pixel bar measures 73 pixels.
            x0, x1 = cols.start - 0.5, cols.stop - 0.5
            # End ticks: short vertical strokes at the ends, taller than the line.
            # The bar's end is the middle of its tick, or the end of the line.
            strong = signal > (signal[rows, cols].mean() - 40)
            band = slice(max(0, rows.start - 4 * max_thickness), min(height, rows.stop + 4 * max_thickness))

            def tick_height(c):
                """Height of the stroke through the bar in column c, counting only
                pixels joined to the bar (not label text a few pixels away)."""
                column = strong[:, c]
                top, bottom = rows.start, rows.stop - 1
                if not column[rows].all():
                    return 0
                while top > band.start and column[top - 1]:
                    top -= 1
                while bottom < band.stop - 1 and column[bottom + 1]:
                    bottom += 1
                return bottom - top + 1

            def tick_columns(first, last):
                return [c for c in range(max(0, first), min(width, last))
                        if tick_height(c) >= thickness + 4]

            ticks = 0
            left = tick_columns(cols.start - 2, cols.start + 4)
            if left:
                x0 = (min(left) + max(left)) / 2
                ticks += 1
            right = tick_columns(cols.stop - 4, cols.stop + 2)
            if right:
                x1 = (min(right) + max(right)) / 2
                ticks += 1
            # A drawn scale bar is one flat colour along its length; glints and
            # edges on shells are not.
            middle = int(round(y))
            run = pixels[middle, cols.start + 3:cols.stop - 3]
            if len(run) < 10 or run.std(axis=0).max() > 2.5:
                continue
            # Just above and below a bar is background. The strip along the edge
            # of a filled label box, by contrast, carries on into the box between
            # the letters, in the same colour.
            colour = run.mean(axis=0)
            inner = slice(cols.start + 3, cols.stop - 3)
            if any(_same_colour_share(pixels, row, inner, colour) > 0.3
                   for row in (rows.start - 2, rows.stop + 1) if 0 <= row < height):
                continue
            if polarity == -1:
                # A dark bar sits on light ground (the image, or a label box):
                # it must be clearly darker than the area around it. Otherwise
                # the dark gap beside a bright bar would count as a dark bar.
                around = signal[max(0, rows.start - 3 * offset):min(height, rows.stop + 3 * offset), inner]
                if signal[rows, inner].mean() < np.median(around) + 60:
                    continue
            straightness = labels[rows, cols][labels[rows, cols] == index].size / (thickness * length)
            # Longer bars with end ticks rank first. Thickness is not used: a
            # soft-edged coloured bar measures thicker than a hairline gap
            # between two specimens.
            score = length * (1 + ticks) * straightness
            candidates.append({"points": ((x0, y), (x1, y)), "length_px": x1 - x0, "thickness": thickness,
                               "ticks": ticks, "polarity": polarity, "score": score})
    return sorted(candidates, key=lambda c: c["score"], reverse=True)


def _same_colour_share(pixels, row, columns, colour, tolerance=30):
    """Share of a row's pixels (over the given columns) within tolerance of a colour."""
    values = pixels[row, columns]
    return float(np.mean(np.abs(values - colour).max(axis=1) < tolerance))


def snap_to_scale_bar(candidates, x, y, radius=25):
    """Move a click to the nearest end of a detected scale bar.

    Parameters
    ----------
    candidates : list of dict
        Output of ``find_scale_bars``.
    x, y : float
        The click, in pixel coordinates.
    radius : float, optional
        Only ends within this many pixels of the click are used (default 25).

    Returns
    -------
    tuple
        ``(x, y)`` of the nearest bar end, or the click unchanged if no end is
        close enough.
    """
    ends = [point for candidate in candidates for point in candidate["points"]]
    if not ends:
        return x, y
    nearest = min(ends, key=lambda point: np.hypot(point[0] - x, point[1] - y))
    if np.hypot(nearest[0] - x, nearest[1] - y) <= radius:
        return float(nearest[0]), float(nearest[1])
    return x, y
