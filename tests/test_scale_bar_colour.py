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
