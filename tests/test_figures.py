''' Tests for the export figures. '''
import tempfile
import unittest
from pathlib import Path

import numpy as np
import shapely
from PIL import Image

import segmenteveryforam as sef


class TestFigures(unittest.TestCase):

    def setUp(self):
        self.image = np.zeros((200, 300, 3), dtype=np.uint8)
        self.polygons = [shapely.Point(60, 100).buffer(30), shapely.Point(200, 100).buffer(40)]
        self.prediction = np.zeros((200, 300, 3), dtype=np.float32)
        self.prediction[70:130, 30:90, 1] = 0.9
        self.boxes = [[26, 66, 94, 134], [156, 56, 244, 144], [190, 90, 200, 100]]

    def test_segmentation_steps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'steps.png'
            fig = sef.plot_segmentation_steps(self.image, self.prediction, self.boxes, self.polygons,
                                              dropped=1, path=path)
            self.assertTrue(path.exists())
            self.assertGreater(Image.open(path).width, 1000)
        titles = [ax.get_title() for ax in fig.axes]
        self.assertEqual(titles[1], 'B. 3 box prompts for SAM')
        self.assertEqual(titles[2], 'C. 2 SAM masks (1 nested mask dropped)')
        self.assertEqual(len(fig.axes[1].patches), 3)

    def test_segmentation_steps_accepts_uint8_prediction(self):
        prediction = (self.prediction * 255).astype(np.uint8)
        fig = sef.plot_segmentation_steps(self.image, prediction, np.empty((0, 4)), [])
        self.assertEqual(fig.axes[2].get_title(), 'C. 0 SAM masks')

    def test_labelled_specimens_numbers_match_ids(self):
        fig = sef.plot_labelled_specimens(self.image, self.polygons)
        self.assertEqual([text.get_text() for text in fig.axes[0].texts], ['1', '2'])
        fig = sef.plot_labelled_specimens(self.image, self.polygons, ids=[7, 9])
        self.assertEqual([text.get_text() for text in fig.axes[0].texts], ['7', '9'])
        # Each number sits inside its specimen.
        for text, polygon in zip(fig.axes[0].texts, self.polygons):
            self.assertTrue(polygon.contains(shapely.Point(text.get_position())))

    def test_labelled_specimens_checks_ids(self):
        with self.assertRaises(ValueError):
            sef.plot_labelled_specimens(self.image, self.polygons, ids=[1])

    def test_multipolygon_is_drawn(self):
        parts = shapely.MultiPolygon([shapely.box(10, 10, 40, 40), shapely.box(60, 10, 90, 40)])
        fig = sef.plot_labelled_specimens(self.image, [parts])
        self.assertEqual(len(fig.axes[0].collections[0].get_paths()), 2)


if __name__ == '__main__':
    unittest.main()
