import unittest

import numpy as np

import segmenteveryforam as sef


class TestColouredScaleBar(unittest.TestCase):

    def test_red_bar_on_black_beats_a_dark_gap_between_pale_specimens(self):
        # Like a dense tray: textured pale specimens over most of the image, a
        # thin dark gap between two of them, and a red scale bar on black.
        rng = np.random.default_rng(0)
        image = rng.integers(170, 235, (400, 600, 3)).astype(np.uint8)
        image[:, :250] = 12  # black tray on the left
        image[200, 330:400] = 6  # dark gap between two pale specimens, 70 px
        red = np.array([150, 5, 5], np.uint8)
        image[300:303, 60:226] = red  # the bar
        image[299, 63:223] = image[303, 63:223] = (80, 8, 8)  # soft JPEG edges
        image[294:309, 60:63] = red  # end ticks
        image[294:309, 223:226] = red
        bars = sef.find_scale_bars(image)
        self.assertTrue(bars)
        (x0, y0), (x1, _) = bars[0]['points']
        self.assertAlmostEqual(x0, 61, delta=1.5)  # tick centres
        self.assertAlmostEqual(x1, 224, delta=1.5)
        self.assertTrue(299 <= y0 <= 303)
        self.assertEqual(bars[0]['ticks'], 2)


class TestFramedScaleBar(unittest.TestCase):
    """A black bar in a light-grey label box on a dark tray, as some microscope software draws it."""

    def framed(self):
        rng = np.random.default_rng(1)
        image = rng.integers(20, 45, (800, 1200, 3)).astype(np.uint8)  # dark tray
        image[80:175, 130:300] = 190  # label box
        image[95:120, 140:290:12] = 0  # the "200 µm" text, as dark strokes
        image[110:122, 150:280] = 190
        image[144:151, 170:243] = 0  # the bar: 73 px, no end ticks
        return image

    def test_black_bar_in_a_grey_box_is_found_end_to_end(self):
        bars = sef.find_scale_bars(self.framed())
        self.assertTrue(bars)
        (x0, y0), (x1, _) = bars[0]['points']
        self.assertAlmostEqual(x1 - x0, 73, delta=0.6)
        self.assertTrue(144 <= y0 <= 150)

    def test_the_box_edge_is_not_taken_for_a_bar(self):
        for bar in sef.find_scale_bars(self.framed()):
            (_, y), _ = bar['points']
            self.assertFalse(78 <= y <= 94, bar)  # the strip along the box top
