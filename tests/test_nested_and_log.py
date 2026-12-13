''' Tests for the nested-mask filter and processing logs. '''
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import shapely

import segmenteveryforam as sef


class TestRemoveNestedPolygons(unittest.TestCase):

    def setUp(self):
        self.specimen = shapely.Point(100, 100).buffer(50)
        self.spot = shapely.Point(110, 95).buffer(8)          # bright spot inside the specimen
        self.neighbour = shapely.Point(300, 100).buffer(40)

    def test_drops_small_mask_inside_a_specimen(self):
        polygons = [self.specimen, self.spot, self.neighbour]
        boxes = np.arange(12, dtype=np.float32).reshape(3, 4)
        kept, kept_boxes, removed = sef.remove_nested_polygons(polygons, boxes)
        self.assertEqual(removed, [1])
        self.assertEqual(kept, [self.specimen, self.neighbour])
        np.testing.assert_array_equal(kept_boxes, boxes[[0, 2]])

    def test_keeps_touching_neighbours(self):
        overlapping = shapely.Point(185, 100).buffer(40)  # overlaps the specimen's edge only
        kept, kept_boxes, removed = sef.remove_nested_polygons([self.specimen, overlapping])
        self.assertEqual(removed, [])
        self.assertIsNone(kept_boxes)

    def test_keeps_specimens_inside_a_merged_mask(self):
        # One large mask covering two specimens: the specimens are the real ones.
        left, right = shapely.box(0, 0, 50, 50), shapely.box(55, 0, 105, 50)
        merged = shapely.box(-2, -2, 107, 52)
        kept, _, removed = sef.remove_nested_polygons([merged, left, right])
        self.assertEqual(removed, [])
        self.assertEqual(len(kept), 3)

    def test_inside_fraction_threshold(self):
        half_out = shapely.box(140, 90, 160, 110)  # partly outside the specimen
        self.assertEqual(sef.remove_nested_polygons([self.specimen, half_out])[2], [])
        self.assertEqual(sef.remove_nested_polygons([self.specimen, half_out], inside_fraction=0.3)[2], [1])

    def test_empty_input(self):
        kept, kept_boxes, removed = sef.remove_nested_polygons([], np.empty((0, 4)))
        self.assertEqual((kept, removed), ([], []))
        self.assertEqual(kept_boxes.shape, (0, 4))


class TestProcessingLog(unittest.TestCase):

    def test_log_contents_and_round_trip(self):
        log = sef.make_processing_log(calibration={'pixels_per_um': 0.66}, image=None)
        self.assertEqual(log['software']['segmenteveryforam'], sef.__version__)
        self.assertIn('created', log)
        self.assertNotIn('image', log)
        with tempfile.TemporaryDirectory() as directory:
            path = sef.save_processing_log(log, Path(directory) / 'log.json')
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['calibration']['pixels_per_um'], 0.66)

    def test_describe_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.bin'
            path.write_bytes(b'abc')
            info = sef.describe_file(path)
        self.assertEqual(info['bytes'], 3)
        self.assertEqual(info['sha256'], 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')

    def test_review_counts(self):
        a, b, c = shapely.box(0, 0, 1, 1), shapely.box(2, 0, 3, 1), shapely.box(4, 0, 5, 1)
        added = shapely.box(6, 0, 7, 1)
        counts = sef.review_counts([a, b, c], [a, c, added])
        self.assertEqual(counts, {'masks_after_segmentation': 3, 'kept_from_segmentation': 2,
                                  'added_by_hand': 1, 'removed': 1, 'exported': 3})


if __name__ == '__main__':
    unittest.main()


class TestMergedPile(unittest.TestCase):

    def setUp(self):
        self.loose = [shapely.box(1000 + 60 * i, 0, 1040 + 60 * i, 40) for i in range(6)]

    def test_a_mask_over_a_pile_is_dropped_and_its_specimens_kept(self):
        inside = [shapely.box(20 + 60 * i, 20, 60 + 60 * i, 60) for i in range(5)]
        pile = shapely.box(0, 0, 500, 500)  # far larger than a specimen, covering many
        report = {}
        kept, _, removed = sef.remove_nested_polygons([pile] + inside + self.loose, report=report)
        self.assertEqual(removed, [0])
        self.assertEqual(kept, inside + self.loose)
        self.assertEqual(report['merged_groups_dropped'], 1)

    def test_chamber_masks_inside_an_ordinary_specimen_are_still_dropped(self):
        specimen = shapely.box(0, 0, 45, 45)  # about the size of the others
        chambers = [shapely.box(2, 2, 14, 14), shapely.box(20, 2, 32, 14), shapely.box(10, 20, 22, 32)]
        report = {}
        kept, _, removed = sef.remove_nested_polygons([specimen] + chambers + self.loose, report=report)
        self.assertEqual(removed, [1, 2, 3])
        self.assertEqual(report['merged_groups_dropped'], 0)
