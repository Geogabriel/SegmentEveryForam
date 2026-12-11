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


def test_feret_diameters_of_simple_shapes():
    import shapely
    from segmenteveryforam.interactions import measure_feret
    rectangle = measure_feret(shapely.box(0, 0, 100, 20))
    assert abs(rectangle['max_feret_length'] - (100 ** 2 + 20 ** 2) ** 0.5) < 1e-9
    assert abs(rectangle['min_feret_length'] - 20) < 1e-9
    triangle = measure_feret(shapely.Polygon([(0, 0), (100, 0), (50, 86.6025)]))
    assert abs(triangle['max_feret_length'] - 100) < 1e-3
    assert abs(triangle['min_feret_length'] - 86.6025) < 1e-3  # the height, not a side
    circle = measure_feret(shapely.Point(0, 0).buffer(50, 256))
    assert abs(circle['max_feret_length'] - 100) < 0.01 and abs(circle['min_feret_length'] - 100) < 0.01


def test_size_distribution_figure(tmp_path):
    from segmenteveryforam import plot_size_distribution
    figure = plot_size_distribution([150, 180, 210, 260, 300], 'Max Feret diameter (µm)', highlight=210,
                                    path=tmp_path / 'sizes.png')
    assert (tmp_path / 'sizes.png').exists()
    assert figure.axes[0].get_title() == '5 specimens'
    empty = plot_size_distribution([], 'x')
    assert empty.axes[0].texts[0].get_text() == 'No specimens'


def test_summary_grouped_by_one_column_keeps_plain_values():
    import pandas as pd
    import segmenteveryforam as sef
    data = pd.DataFrame({name: [1.0, 2.0, 3.0] for name in [
        'area_mm2', 'perimeter_mm', 'major_diameter_mm', 'minor_diameter_mm', 'equivalent_diameter_mm',
        'aspect_ratio', 'elongation', 'roundness', 'circularity', 'perimeter_area_ratio']})
    data['sample_id'] = ['a', 'a', 'b']
    summary = sef.summarize_foram_morphometrics(data, group_by=['sample_id'])
    assert list(summary['sample_id']) == ['a', 'b']
    assert list(summary['n_specimens']) == [2, 1]


def test_perimeter_ignores_pixel_steps():
    import numpy as np
    from rasterio.features import shapes
    from shapely.geometry import shape
    from skimage import draw
    from segmenteveryforam.interactions import measure_perimeter
    mask = np.zeros((260, 260), np.uint8)
    rows, cols = draw.disk((130, 130), 100, shape=mask.shape)
    mask[rows, cols] = 1
    outline = max((shape(g) for g, v in shapes(mask, mask=mask.astype(bool))), key=lambda p: p.area)
    assert outline.length > 1.2 * 2 * np.pi * 100  # the raw stair-step outline is far too long
    circularity = 4 * np.pi * outline.area / measure_perimeter(outline) ** 2
    assert abs(circularity - 1) < 0.01
    assert measure_perimeter(outline, sigma=0) == outline.length
