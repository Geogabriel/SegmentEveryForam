''' Tests for the pure helpers in tools/compare_sam_sizes.py. '''
import importlib.util
import math
import unittest
from pathlib import Path

import shapely

spec = importlib.util.spec_from_file_location(
    'compare_sam_sizes', Path(__file__).resolve().parents[1] / 'tools' / 'compare_sam_sizes.py')
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)


class TestMatching(unittest.TestCase):

    def test_pairs_best_overlaps_once(self):
        reference = [shapely.box(0, 0, 10, 10), shapely.box(20, 0, 30, 10)]
        candidate = [shapely.box(21, 0, 31, 10), shapely.box(0, 0, 10, 11), shapely.box(50, 50, 60, 60)]
        pairs = compare.match_specimens(reference, candidate)
        self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 1), (1, 0)])
        self.assertAlmostEqual(pairs[0][2], 100 / 110)

    def test_low_overlap_is_not_a_match(self):
        pairs = compare.match_specimens([shapely.box(0, 0, 10, 10)], [shapely.box(8, 0, 18, 10)])
        self.assertEqual(pairs, [])

    def test_empty(self):
        self.assertEqual(compare.match_specimens([], [shapely.box(0, 0, 1, 1)]), [])


class TestMeasures(unittest.TestCase):

    def test_circle(self):
        measures = compare.shape_measures(shapely.Point(50, 50).buffer(20, quad_segs=64))
        self.assertAlmostEqual(measures['equivalent_diameter_px'], 40, delta=0.2)
        self.assertAlmostEqual(measures['major_axis_px'], 40, delta=2)
        self.assertAlmostEqual(measures['area_px'], math.pi * 400, delta=5)

    def test_percent_difference(self):
        self.assertEqual(compare.percent_difference(110, 100), 10)
        self.assertTrue(math.isnan(compare.percent_difference(1, 0)))


if __name__ == '__main__':
    unittest.main()
