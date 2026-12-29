''' Tests for the web app's review edits that don't need the models. '''
import types
import os
import unittest
import unittest.mock

import numpy as np
import pytest
import shapely

gr = pytest.importorskip('gradio')
import web_app  # noqa: E402


def click(x, y):
    return types.SimpleNamespace(index=(x, y))


class TestWebAppUndo(unittest.TestCase):

    def setUp(self):
        self.squares = [shapely.box(10, 10, 50, 50), shapely.box(100, 100, 150, 150)]
        self.session = {'image': np.zeros((200, 200, 3), dtype=np.uint8), 'name': 'test.png',
                        'polygons': list(self.squares), 'points': [], 'history': [],
                        'directory': None}

    def test_undo_remove(self):
        session, *_ = web_app.edit(self.session, web_app.REMOVE, None, None, click(20, 20))
        self.assertEqual(session['polygons'], self.squares[1:])
        session, _, download, status, _ = web_app.undo(session)
        self.assertEqual(session['polygons'], self.squares)
        self.assertIsNone(download)
        self.assertIn('2 specimens', status)

    def test_undo_scale_bar_points(self):
        session, *_ = web_app.edit(self.session, web_app.CALIBRATE, None, None, click(5, 190))
        session, *_ = web_app.edit(session, web_app.CALIBRATE, None, None, click(105, 190))
        self.assertEqual(len(session['points']), 2)
        web_app.undo(session)
        self.assertEqual(session['points'], [(5, 190)])
        web_app.undo(session)
        self.assertEqual(session['points'], [])

    def test_failed_click_is_not_recorded(self):
        with self.assertRaises(gr.Error):
            web_app.edit(self.session, web_app.REMOVE, None, None, click(80, 80))
        self.assertEqual(self.session['history'], [])
        with self.assertRaises(gr.Error):
            web_app.undo(self.session)

    def test_history_is_limited(self):
        for i in range(web_app.UNDO_LIMIT + 5):
            web_app.edit(self.session, web_app.CALIBRATE, None, None, click(i, 0))
        self.assertEqual(len(self.session['history']), web_app.UNDO_LIMIT)

    def test_review_mode_ignores_clicks(self):
        result = web_app.edit(self.session, web_app.REVIEW, None, None, click(20, 20))
        self.assertEqual(self.session['history'], [])
        self.assertEqual(len(result), 5)



class TestWebAppMeasurementTable(unittest.TestCase):

    def setUp(self):
        image = np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)
        self.session = {'image': image, 'name': 'test.png',
                        'polygons': [shapely.box(10, 10, 60, 60), shapely.Point(200, 200).buffer(40)],
                        'points': [], 'history': [], 'selected': None, 'directory': None}

    def rows(self, table):
        return table.value['headers'], table.value['data']

    def test_pixels_before_calibration(self):
        headers, data = self.rows(web_app.measurement_table(self.session))
        self.assertIn('Area (px²)', headers)
        self.assertEqual([row[0] for row in data], [1, 2])
        self.assertAlmostEqual(data[0][headers.index('Area (px²)')], 2500, delta=1)

    def test_millimetres_from_scale_bar(self):
        # 100 px = 500 µm, so the 50 px square is 0.25 mm wide.
        self.session['points'] = [(0, 290), (100, 290)]
        table = web_app.measurement_table(self.session, scale_um=500)
        headers, data = self.rows(table)
        self.assertIn('0.2 px per µm', table.label)
        self.assertAlmostEqual(data[0][headers.index('Area (mm²)')], 0.0625, places=3)

    def test_known_calibration_wins(self):
        self.session['points'] = [(0, 290), (100, 290)]
        table = web_app.measurement_table(self.session, scale_um=500, pixels_per_meter=1e6)
        self.assertIn('1 px per µm', table.label)

    def test_click_highlights_specimen(self):
        session, _, download, status, table = web_app.edit(
            self.session, web_app.REVIEW, None, None, click(200, 200))
        self.assertEqual(session['selected'], 1)
        self.assertIn('Specimen 2', status)
        self.assertIn('background-color', table.value['metadata']['styling'][1][0])
        self.assertEqual(table.value['metadata']['styling'][0][0], '')
        web_app.edit(self.session, web_app.REVIEW, None, None, click(280, 20))
        self.assertIsNone(self.session['selected'])

    def test_row_click_highlights_specimen(self):
        session, *_ = web_app.select_row(self.session, None, None, click(0, 3))
        self.assertEqual(session['selected'], 0)

    def test_table_follows_edits(self):
        session, *_, table = web_app.edit(self.session, web_app.REMOVE, None, None, click(20, 20))
        self.assertEqual(len(table.value['data']), 1)
        *_, table = web_app.undo(session)
        self.assertEqual(len(table.value['data']), 2)

    def test_empty_table(self):
        self.session['polygons'] = []
        headers, data = self.rows(web_app.measurement_table(self.session))
        self.assertEqual(headers[0], '#')


if __name__ == '__main__':
    unittest.main()


class TestWebAppExamples(unittest.TestCase):

    def setUp(self):
        import json
        import tempfile
        from pathlib import Path
        from PIL import Image

        self.directory = tempfile.TemporaryDirectory()
        self.examples = Path(self.directory.name)
        Image.new('RGB', (300, 200), 'black').save(self.examples / 'sample.png')
        (self.examples / 'examples.json').write_text(json.dumps({'sample.png': {
            'title': 'Sample', 'scale_bar_px': [[10, 190], [110, 190]], 'scale_bar_um': 200}}))
        self.original = web_app.EXAMPLES_DIR
        web_app.EXAMPLES_DIR = self.examples

    def tearDown(self):
        web_app.EXAMPLES_DIR = self.original
        self.directory.cleanup()

    def test_masks_round_trip(self):
        polygons = [shapely.box(10, 10, 60, 60), shapely.Point(150, 100).buffer(30)]
        web_app.save_masks(polygons, self.examples / 'sample.geojson')
        loaded = web_app.load_masks(self.examples / 'sample.geojson')
        self.assertEqual(len(loaded), 2)
        self.assertTrue(loaded[0].equals(polygons[0]))

    def test_example_with_stored_masks_needs_no_models(self):
        web_app.save_masks([shapely.box(10, 10, 60, 60)], self.examples / 'sample.geojson')
        original_models = web_app.models
        web_app.models = lambda: self.fail('the models should not run')
        try:
            session, _, sample, scale, known, download, status, table = web_app.run_example(
                str(self.examples / 'sample.png'), None)
        finally:
            web_app.models = original_models
        self.assertEqual(len(session['polygons']), 1)
        self.assertEqual(session['points'], [(10, 190), (110, 190)])
        self.assertEqual(sample, 'sample')
        self.assertEqual(scale, 200)
        self.assertIn('200 µm scale bar is already marked', status)
        self.assertIn('Area (mm²)', table.value['headers'])

    def test_listed_examples_exist(self):
        web_app.EXAMPLES_DIR = self.original
        info = web_app.example_info()
        self.assertTrue(info)
        for name, details in info.items():
            self.assertTrue((self.original / name).exists(), name)
            self.assertEqual(len(details['scale_bar_px']), 2)
            self.assertGreater(details['scale_bar_um'], 0)


class TestScaleLengthWarning(unittest.TestCase):

    def session(self):
        return {'points': [(0, 0), (265, 0)]}

    def warnings(self, scale_um):
        from unittest import mock
        with mock.patch.object(web_app.gr, 'Warning') as warning:
            web_app.check_scale_length(self.session(), scale_um)
        return warning.call_count

    def test_pixel_length_warns(self):
        self.assertEqual(self.warnings(265), 1)
        self.assertEqual(self.warnings(265.4), 1)

    def test_printed_length_does_not_warn(self):
        self.assertEqual(self.warnings(500), 0)
        self.assertEqual(self.warnings(None), 0)


class TestSizeFilterAndLog(unittest.TestCase):

    def setUp(self):
        image = np.random.default_rng(1).integers(0, 255, (300, 400, 3), dtype=np.uint8)
        # 100 px = 500 µm, so 0.2 px per µm: the 60 px circle is ~300 µm, the 10 px one ~50 µm.
        self.big = shapely.Point(100, 100).buffer(30)
        self.small = shapely.Point(300, 100).buffer(5)
        polygons = [self.big, self.small]
        self.session = {'image': image, 'name': 'tray.png', 'polygons': list(polygons),
                        'points': [(0, 290), (100, 290)], 'history': [], 'selected': None,
                        'directory': None, 'initial': list(polygons), 'size_filters': [],
                        'provenance': {'image': {'file': 'tray.png'},
                                       'segmentation': {'source': 'test', 'masks_from_models': 3,
                                                        'nested_masks_removed': 1}}}

    def tearDown(self):
        web_app.clear_session(self.session)

    def test_remove_small_and_undo(self):
        session, _, download, status, table = web_app.remove_small(self.session, 100, 500, None)
        self.assertEqual(session['polygons'], [self.big])
        self.assertIn('Removed 1 specimen', status)
        self.assertEqual(session['size_filters'], [{'min_equivalent_diameter_um': 100, 'removed': 1}])
        web_app.undo(session, 500, None)
        self.assertEqual(len(session['polygons']), 2)
        self.assertEqual(session['size_filters'], [])

    def test_remove_small_needs_calibration(self):
        self.session['points'] = []
        with self.assertRaises(gr.Error):
            web_app.remove_small(self.session, 100)

    def test_nothing_small_enough(self):
        session, _, _, status, _ = web_app.remove_small(self.session, 10, 500, None)
        self.assertIn('No specimens are smaller', status)
        self.assertEqual(session['history'], [])

    def read_log(self, files):
        import json
        logs = [f for f in files if f.endswith('.json')]
        self.assertEqual(len(logs), 1)
        with open(logs[0], encoding='utf-8') as handle:
            return json.load(handle)

    def test_csv_export_includes_log(self):
        web_app.remove_small(self.session, 100, 500, None)
        _, files, status = web_app.export(self.session, 'S1', '', None, None, 500, None, False)
        self.assertEqual(len(files), 3)
        self.assertTrue(any(f.endswith('_foram_summary.csv') for f in files))
        self.assertIn('processing log', status)
        log = self.read_log(files)
        self.assertEqual(log['calibration']['method'], 'scale bar')
        self.assertAlmostEqual(log['calibration']['pixels_per_um'], 0.2)
        self.assertEqual(log['segmentation']['nested_masks_removed'], 1)
        self.assertEqual(log['review']['removed'], 1)
        self.assertEqual(log['review']['size_filters'][0]['removed'], 1)
        self.assertEqual(log['export']['specimens'], 1)
        self.assertEqual(log['sample']['sample_id'], 'S1')

    def test_zip_export_includes_log(self):
        import json
        import zipfile
        _, files, _ = web_app.export(self.session, 'S1', '', None, None, 500, None, True)
        self.assertEqual(len(files), 1)
        with zipfile.ZipFile(files[0]) as archive:
            log = json.loads(archive.read('processing_log.json'))
            names = archive.namelist()
        self.assertEqual(log['interface'], 'web app')
        self.assertEqual(log['review']['exported'], 2)
        self.assertIn('labelled_specimens.png', names)
        self.assertNotIn('segmentation_steps.png', names)  # no detection stored in this session

    def test_zip_export_includes_segmentation_steps(self):
        import zipfile
        prediction = np.zeros((300, 400, 3), dtype=np.uint8)
        self.session['detection'] = {'prediction': prediction, 'boxes': np.array([[60, 60, 140, 140]]),
                                     'polygons': [self.big], 'dropped': 0}
        _, files, status = web_app.export(self.session, 'S1', '', None, None, 500, None, True)
        with zipfile.ZipFile(files[0]) as archive:
            names = archive.namelist()
            self.assertIn('segmentation_steps.png', names)
            self.assertIn('size_distribution.png', names)
            self.assertIn('foram_summary.csv', names)
            import io
            import pandas as pd
            summary = pd.read_csv(io.BytesIO(archive.read('foram_summary.csv')))
            self.assertIn('p95_max_feret_diameter_mm', summary.columns)
            data = pd.read_csv(io.BytesIO(archive.read('foram_data.csv')))
            self.assertIn('max_feret_diameter_mm', data.columns)
            self.assertIn('min_feret_diameter_mm', data.columns)
        self.assertIn('figures', status)


class TestGpuFunctions(unittest.TestCase):
    ''' The GPU steps are separate functions, so ZeroGPU can run them on a GPU. '''

    def test_gpu_stand_in_leaves_functions_unchanged(self):
        if hasattr(web_app, 'spaces'):
            self.skipTest('the real spaces package is installed')
        function = lambda: 1  # noqa: E731
        self.assertIs(web_app.gpu(function), function)
        self.assertIs(web_app.gpu(duration=5)(function), function)

    def test_add_uses_sam_outline(self):
        session = {'image': np.zeros((200, 200, 3), dtype=np.uint8), 'name': 'x.png',
                   'polygons': [shapely.box(0, 0, 20, 20)], 'points': [], 'history': [],
                   'selected': None, 'directory': None}
        circle = shapely.Point(100, 100).buffer(30)
        xs, ys = circle.exterior.xy
        original = web_app.sam_outline
        web_app.sam_outline = lambda image, x, y: (np.asarray(xs), np.asarray(ys))
        try:
            session, *_ = web_app.edit(session, web_app.ADD, None, None, click(100, 100))
        finally:
            web_app.sam_outline = original
        self.assertEqual(len(session['polygons']), 2)
        self.assertAlmostEqual(session['polygons'][1].area, circle.area, delta=1)

    def test_segment_uses_detect_specimens(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        found = [shapely.Point(50, 50).buffer(20), shapely.Point(52, 50).buffer(3)]  # second is nested
        original = web_app.detect_specimens
        web_app.detect_specimens = lambda image: (found, np.zeros((100, 120, 3), np.uint8),
                                                  np.zeros((2, 4), np.float32))
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'tray.png'
                Image.new('RGB', (120, 100)).save(path)
                session, _, _, _, _, _, status, _ = web_app.segment(str(path), None)
        finally:
            web_app.detect_specimens = original
        self.assertEqual(len(session['polygons']), 1)
        self.assertIn('dropped 1 small mask', status)
        self.assertEqual(session['detection']['dropped'], 1)
        web_app.clear_session(session)


class TestBoxTool(unittest.TestCase):

    def setUp(self):
        self.session = {'image': np.zeros((200, 200, 3), dtype=np.uint8), 'name': 'x.png',
                        'polygons': [shapely.box(0, 0, 20, 20)], 'points': [], 'history': [],
                        'selected': None, 'directory': None}
        circle = shapely.Point(100, 100).buffer(30)
        self.xs, self.ys = (np.asarray(v) for v in circle.exterior.xy)
        self.calls = []
        self.original = web_app.sam_box_outline
        web_app.sam_box_outline = lambda image, box: self.calls.append(box) or (self.xs, self.ys)

    def tearDown(self):
        web_app.sam_box_outline = self.original

    def test_four_clicks_add_a_specimen(self):
        for n, (x, y) in enumerate([(60, 140), (140, 140), (140, 60)], start=1):
            result = web_app.edit(self.session, web_app.BOX, None, None, click(x, y))
            self.assertEqual(len(self.session['box_points']), n)
            self.assertIn(f'Corner {n} of 4', result[3])
        self.assertEqual(self.session['history'], [])  # corners are not edits
        self.assertEqual(self.calls, [])
        web_app.edit(self.session, web_app.BOX, None, None, click(62, 58))
        self.assertEqual(self.calls, [(60, 58, 140, 140)])  # rectangle around all four clicks
        self.assertEqual(len(self.session['polygons']), 2)
        self.assertEqual(self.session['box_points'], [])
        web_app.undo(self.session)
        self.assertEqual(len(self.session['polygons']), 1)

    def test_tiny_box_is_refused(self):
        for x, y in [(50, 50), (52, 50), (52, 51)]:
            web_app.edit(self.session, web_app.BOX, None, None, click(x, y))
        with self.assertRaises(gr.Error):
            web_app.edit(self.session, web_app.BOX, None, None, click(50, 51))
        self.assertEqual(self.session['box_points'], [])

    def test_other_tools_cancel_a_half_drawn_box(self):
        web_app.edit(self.session, web_app.BOX, None, None, click(50, 50))
        web_app.edit(self.session, web_app.BOX, None, None, click(150, 50))
        web_app.review_image(self.session)  # draws the partial box
        web_app.edit(self.session, web_app.REVIEW, None, None, click(150, 150))
        self.assertEqual(self.session['box_points'], [])

    def test_review_image_uses_an_arrow_cursor(self):
        self.assertIn('cursor: default', web_app.CSS)
        self.assertIn('#review-image', web_app.CSS)


def new_session(polygons, size=200):
    return {'image': np.zeros((size, size, 3), dtype=np.uint8), 'name': 'x.png', 'polygons': list(polygons),
            'points': [], 'history': [], 'selected': None, 'directory': None}


class TestMergeTool(unittest.TestCase):

    def test_touching_masks_merge_into_one(self):
        session = new_session([shapely.box(10, 10, 50, 50), shapely.box(150, 150, 190, 190),
                               shapely.box(50, 10, 90, 50)])
        result = web_app.edit(session, web_app.MERGE, None, None, click(70, 30))
        self.assertIn('Specimen 3 selected', result[3])
        self.assertEqual(session['history'], [])  # picking the first mask is not an edit
        result = web_app.edit(session, web_app.MERGE, None, None, click(30, 30))
        self.assertEqual(len(session['polygons']), 2)
        self.assertAlmostEqual(session['polygons'][0].area, 80 * 40)
        self.assertEqual(session['polygons'][0].geom_type, 'Polygon')
        self.assertEqual(session['mask_edits'], {'merged': 1})
        self.assertIn('Merged specimens 3 and 1 into specimen 1', result[3])
        web_app.undo(session)
        self.assertEqual(len(session['polygons']), 3)
        self.assertEqual(session['mask_edits'], {})

    def test_small_gap_is_bridged_but_far_masks_are_refused(self):
        merged = web_app.merge_polygons(shapely.box(0, 0, 40, 40), shapely.box(44, 0, 84, 40))
        self.assertEqual(merged.geom_type, 'Polygon')
        self.assertAlmostEqual(merged.bounds[0], 0, places=6)
        self.assertAlmostEqual(merged.bounds[2], 84, places=6)
        self.assertIsNone(web_app.merge_polygons(shapely.box(0, 0, 40, 40), shapely.box(100, 0, 140, 40)))
        session = new_session([shapely.box(0, 0, 40, 40), shapely.box(100, 0, 140, 40)])
        web_app.edit(session, web_app.MERGE, None, None, click(20, 20))
        with self.assertRaises(gr.Error):
            web_app.edit(session, web_app.MERGE, None, None, click(120, 20))
        self.assertEqual(len(session['polygons']), 2)
        self.assertIsNone(session['merge_first'])

    def test_clicking_the_same_mask_again_cancels(self):
        session = new_session([shapely.box(0, 0, 40, 40)])
        web_app.edit(session, web_app.MERGE, None, None, click(20, 20))
        result = web_app.edit(session, web_app.MERGE, None, None, click(21, 21))
        self.assertIn('cancelled', result[3])
        self.assertIsNone(session['merge_first'])


def paint(shape, rows, cols, color):
    layer = np.zeros((*shape, 4), dtype=np.uint8)
    rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    layer[rows, cols] = (*rgb, 255)
    return layer


class TestMaskEditor(unittest.TestCase):

    def setUp(self):
        self.session = new_session([shapely.box(150, 150, 190, 190), shapely.box(60, 60, 120, 100)])
        result = web_app.edit(self.session, web_app.FIX, None, None, click(90, 80))
        self.assertIn('Specimen 2 is open', result[3])
        self.bounds = self.session['fixing']['bounds']
        self.shape = (self.bounds[3] - self.bounds[1], self.bounds[2] - self.bounds[0])
        x0, y0 = self.bounds[:2]
        self.at = lambda y_from, y_to, x_from, x_to: (slice(y_from - y0, y_to - y0), slice(x_from - x0, x_to - x0))

    def test_editor_opens_with_an_enlarged_picture_once(self):
        box, value, tabs = web_app.fix_editor(self.session)
        self.assertTrue(box['visible'])
        self.assertEqual(tabs.selected, 'fix')  # the Fix a mask tab opens
        self.assertEqual(max(value['background'].shape[:2]), web_app.EDITOR_SIZE)
        box, value, _ = web_app.fix_editor(self.session)  # already open: leave the paint alone
        self.assertNotIn('visible', box if isinstance(box, dict) else {})
        self.assertNotIn('background', value)

    def test_green_paint_adds_to_the_mask(self):
        layer = paint(self.shape, *self.at(60, 100, 120, 140), web_app.ADD_PAINT)
        result = web_app.apply_fix(self.session, {'layers': [layer]})
        self.assertAlmostEqual(self.session['polygons'][1].area, 80 * 40, delta=40)
        self.assertEqual(len(self.session['polygons']), 2)
        self.assertEqual(self.session['mask_edits'], {'fixed': 1})
        self.assertFalse(result[5]['visible'])
        web_app.undo(self.session)
        self.assertEqual(self.session['polygons'][1], shapely.box(60, 60, 120, 100))

    def test_enlarged_paint_is_scaled_back(self):
        layer = paint(self.shape, *self.at(60, 100, 120, 140), web_app.ADD_PAINT)
        big = np.asarray(web_app.Image.fromarray(layer).resize(
            (self.shape[1] * 3, self.shape[0] * 3), web_app.Image.Resampling.NEAREST))
        web_app.apply_fix(self.session, {'layers': [big]})
        self.assertAlmostEqual(self.session['polygons'][1].area, 80 * 40, delta=60)

    def test_red_cut_through_the_middle_splits_into_two_specimens(self):
        layer = paint(self.shape, *self.at(55, 105, 88, 92), web_app.CUT_PAINT)
        result = web_app.apply_fix(self.session, {'layers': [layer]})
        self.assertEqual(len(self.session['polygons']), 3)
        self.assertIn('2 pieces', result[3])
        self.assertIn('specimen 3', result[3])
        self.assertEqual(self.session['mask_edits'], {'fixed': 1, 'split_off': 1})
        areas = sorted(p.area for p in self.session['polygons'][1:])
        self.assertAlmostEqual(areas[0], 28 * 40, delta=40)

    def test_crumbs_from_a_cut_are_dropped(self):
        # Cutting off a 2 x 2 px corner leaves a crumb far below MIN_PIECE_FRACTION.
        layer = paint(self.shape, *self.at(55, 105, 62, 64), web_app.CUT_PAINT)
        layer[self.at(62, 105, 55, 64)] = 0
        layer[self.at(60, 62, 55, 64)] = (255, 23, 68, 255)
        web_app.apply_fix(self.session, {'layers': [layer]})
        self.assertEqual(len(self.session['polygons']), 2)

    def test_cutting_everything_or_painting_nothing_is_refused(self):
        with self.assertRaises(gr.Error):
            web_app.apply_fix(self.session, {'layers': []})
        layer = paint(self.shape, slice(None), slice(None), web_app.CUT_PAINT)
        with self.assertRaises(gr.Error):
            web_app.apply_fix(self.session, {'layers': [layer]})
        self.assertEqual(len(self.session['polygons']), 2)

    def test_stale_editor_is_refused_after_the_masks_change(self):
        web_app.edit(self.session, web_app.REMOVE, None, None, click(170, 170))
        layer = paint(self.shape, *self.at(60, 100, 120, 140), web_app.ADD_PAINT)
        with self.assertRaises(gr.Error):
            web_app.apply_fix(self.session, {'layers': [layer]})

    def test_other_tools_and_cancel_close_the_editor(self):
        web_app.edit(self.session, web_app.REVIEW, None, None, click(5, 5))
        self.assertIsNone(self.session['fixing'])
        box, _, _ = web_app.fix_editor(self.session)
        self.assertFalse(box['visible'])
        session, box, tabs = web_app.close_fix(self.session)
        self.assertFalse(box['visible'])
        self.assertEqual(tabs.selected, 'review')


class TestSizeAnalysis(unittest.TestCase):

    def setUp(self):
        # A 100 x 20 px rectangle and a 40 px square; 500 px per mm once calibrated.
        self.session = new_session([shapely.box(10, 10, 110, 30), shapely.box(120, 120, 160, 160)])

    def test_feret_columns_in_the_table(self):
        table = web_app.measurement_table(self.session).value['data']
        headings = web_app.measurement_table(self.session).value['headers']
        row = dict(zip(headings, table[0]))
        self.assertAlmostEqual(row['Max Feret (px)'], 102.0, places=1)
        self.assertAlmostEqual(row['Min Feret (px)'], 20.0, places=1)
        self.assertGreater(row['Major axis (px)'], row['Max Feret (px)'])  # the ellipse overstates a rectangle

    def test_summary_has_mean_sd_median_and_95th_percentile(self):
        summary, figure, _, _ = web_app.analysis(self.session, None, 500e3, 'Max Feret diameter')
        frame = summary.value
        self.assertEqual(frame['headers'], web_app.SUMMARY_COLUMNS)
        rows = {row[0]: row[1:] for row in frame['data']}
        mean, sd, median, p95 = rows['Max Feret (mm)']
        values = [102 / 500, 56.5685 / 500]
        self.assertAlmostEqual(mean, sum(values) / 2, places=3)
        self.assertAlmostEqual(p95, values[1] + 0.95 * (values[0] - values[1]), places=3)
        self.assertIn('Summary of 2 specimens', summary.label)
        self.assertIsNotNone(figure)

    def test_histogram_uses_micrometres_and_marks_the_selected_specimen(self):
        self.session['selected'] = 0
        _, figure, _, _ = web_app.analysis(self.session, None, 500e3, 'Min Feret diameter (sieve check)')
        ax = figure.axes[0]
        self.assertIn('µm', ax.get_xlabel())
        self.assertIn('Min Feret', ax.get_xlabel())
        self.assertTrue(any('selected 40' in text.get_text() for text in ax.get_legend().get_texts()))
        _, figure, _, _ = web_app.analysis(self.session, None, None, None)
        self.assertIn('px', figure.axes[0].get_xlabel())
        self.assertIn('Max Feret', figure.axes[0].get_xlabel())

    def test_empty_review(self):
        summary, figure, _, _ = web_app.analysis(new_session([]), None, None, None)
        self.assertIsNone(figure)
        self.assertEqual(summary.value['headers'], web_app.SUMMARY_COLUMNS)

    def test_compare_images(self):
        before, after = web_app.compare_images(self.session)
        self.assertEqual(before.size, after.size)
        self.assertEqual(before.mode, 'RGB')

    def test_gpu_time_grows_with_image_size(self):
        self.assertEqual(web_app.detection_seconds(np.zeros((1000, 1500, 1), np.uint8)), 20)  # measured ~6 s
        self.assertEqual(web_app.detection_seconds(np.zeros((3000, 4000, 1), np.uint8)), 39)  # 12 MP
        self.assertEqual(web_app.detection_seconds(np.zeros((8000, 8000, 1), np.uint8)), 90)  # capped
        self.assertEqual(web_app.PROMPT_SECONDS, 10)


class TestMeasurementFilter(unittest.TestCase):

    def setUp(self):
        # Circularity: rectangle about 0.44, square about 0.785, a long sliver about 0.12.
        self.session = new_session([shapely.box(10, 10, 110, 30), shapely.box(120, 120, 160, 160),
                                    shapely.box(10, 100, 110, 104)])

    def test_choosing_a_measurement_fills_the_current_range(self):
        low, high = web_app.filter_range(self.session, 'Circularity')
        self.assertLess(low, 0.15)
        self.assertGreater(high, 0.78)

    def test_preview_outlines_without_removing(self):
        session, _, status = web_app.preview_filter(self.session, 'Circularity', 0.4, None)
        self.assertEqual(session['marked'], {'kind': 'filter', 'indices': [2]})
        self.assertEqual(len(session['polygons']), 3)
        self.assertIn('1 specimen outside Circularity from 0.4 to –', status)
        self.assertIn(': 3.', status)

    def test_remove_outside_the_range_is_undoable_and_logged(self):
        session, _, _, status, _ = web_app.apply_filter(self.session, 'Max Feret', None, 60)
        self.assertEqual(len(session['polygons']), 1)  # only the 40 px square is at most 60 px across
        entry = session['size_filters'][-1]
        self.assertEqual(entry['measurement'], 'max_feret_diameter_mm')
        self.assertEqual((entry['min'], entry['max'], entry['unit'], entry['removed']), (None, 60, 'px', 2))
        self.assertIn('Removed 2 specimens', status)
        web_app.undo(session)
        self.assertEqual(len(session['polygons']), 3)
        self.assertEqual(session['size_filters'], [])

    def test_bad_ranges_are_refused(self):
        with self.assertRaises(gr.Error):
            web_app.apply_filter(self.session, 'Circularity', None, None)
        with self.assertRaises(gr.Error):
            web_app.apply_filter(self.session, 'Circularity', 0.8, 0.2)
        session, _, _, status, _ = web_app.apply_filter(self.session, 'Circularity', 0.0, 1.0)
        self.assertIn('No specimens are outside', status)
        self.assertEqual(len(session['polygons']), 3)


def test_filled_range_keeps_every_specimen():
    session = new_session([shapely.Point(50, 50).buffer(20), shapely.Point(150, 150).buffer(23.3),
                           shapely.box(10, 100, 47, 131)])
    for choice in web_app.FILTER_CHOICES:
        low, high = web_app.filter_range(session, choice)
        _, _, status = web_app.preview_filter(session, choice, low, high)
        assert session['marked']['indices'] == [], (choice, status)


class TestTags(unittest.TestCase):

    def setUp(self):
        self.session = new_session([shapely.box(10, 10, 50, 50), shapely.box(60, 60, 100, 100),
                                    shapely.box(120, 120, 140, 140)])

    def tag(self, x, y, name):
        return web_app.edit(self.session, web_app.TAG, None, None, click(x, y), name)

    def test_tagging_toggling_and_undo(self):
        result = self.tag(30, 30, 'planktic')
        self.assertIn('Specimen 1 tagged planktic', result[3])
        self.assertIn('planktic 1; 2 untagged', result[3])
        self.tag(80, 80, 'benthic')
        self.assertEqual(web_app.current_tags(self.session), ['planktic', 'benthic', None])
        result = self.tag(30, 30, 'planktic')  # same class again untags
        self.assertIn('no longer tagged', result[3])
        self.assertEqual(web_app.current_tags(self.session), [None, 'benthic', None])
        web_app.undo(self.session)
        self.assertEqual(web_app.current_tags(self.session), ['planktic', 'benthic', None])
        with self.assertRaises(gr.Error):
            self.tag(5, 5, 'planktic')
        with self.assertRaises(gr.Error):
            self.tag(30, 30, '')

    def test_table_legend_and_colours(self):
        headers = web_app.measurement_table(self.session).value['headers']
        self.assertNotIn('Class', headers)
        self.tag(30, 30, 'fragment')
        table = web_app.measurement_table(self.session).value
        self.assertEqual([row[table['headers'].index('Class')] for row in table['data']], ['fragment', '', ''])
        legend = web_app.class_legend(self.session)
        self.assertIn('fragment (1)', legend)
        self.assertIn('untagged (2)', legend)
        image = np.asarray(web_app.review_image(self.session))
        self.assertGreater(abs(int(image[30, 30, 0]) - int(image[130, 130, 0])), 5)  # class vs untagged grey

    def test_new_classes_and_tags_follow_merges_and_removal(self):
        session, picker, box, status = web_app.add_class(self.session, ' G. ruber ')
        self.assertEqual(picker['value'], 'G. ruber')
        self.assertIn('G. ruber', web_app.class_list(session))
        _, picker, _, status = web_app.add_class(self.session, 'g. RUBER')
        self.assertIn('already a class', status)
        self.tag(30, 30, 'G. ruber')
        self.session['polygons'][1] = shapely.box(50, 10, 90, 50)  # touching the first mask
        web_app.edit(self.session, web_app.MERGE, None, None, click(30, 30))
        web_app.edit(self.session, web_app.MERGE, None, None, click(70, 30))
        self.assertEqual(web_app.current_tags(self.session), ['G. ruber', None])
        web_app.edit(self.session, web_app.REMOVE, None, None, click(30, 30))
        self.assertEqual(web_app.current_tags(self.session), [None])

    def test_summary_per_class(self):
        self.tag(30, 30, 'planktic')
        self.tag(80, 80, 'planktic')
        summary, _, groups, legend = web_app.analysis(self.session, None, None, None, 'planktic')
        self.assertEqual(groups['choices'], ['All specimens', 'planktic', 'Untagged'])
        self.assertIn('Summary of 2 specimens (planktic)', summary.label)
        summary, _, _, _ = web_app.analysis(self.session, None, None, None, 'Untagged')
        self.assertIn('Summary of 1 specimen (Untagged)', summary.label)
        summary, _, groups, _ = web_app.analysis(self.session, None, None, None, 'benthic')
        self.assertEqual(groups['value'], 'All specimens')  # no benthic specimens

    def test_export_has_class_column_summary_rows_and_log(self):
        import json
        import zipfile
        import io
        import pandas as pd
        self.tag(30, 30, 'planktic')
        self.tag(80, 80, 'benthic')
        _, files, _ = web_app.export(self.session, 'S1', '', None, None, None, 500e3, True)
        with zipfile.ZipFile(files[0]) as archive:
            data = pd.read_csv(io.BytesIO(archive.read('foram_data.csv')), keep_default_na=False)
            summary = pd.read_csv(io.BytesIO(archive.read('foram_summary.csv')))
            log = json.loads(archive.read('processing_log.json'))
        self.assertEqual(list(data['class']), ['planktic', 'benthic', ''])
        self.assertEqual(list(data.columns).index('class'), list(data.columns).index('foram_id') + 1)
        self.assertEqual(list(summary['class'].fillna('')), ['all specimens', 'planktic', 'benthic', ''])
        self.assertEqual(log['review']['classes']['counts'], {'planktic': 1, 'benthic': 1})
        self.assertEqual(log['review']['classes']['untagged'], 1)


class TestTiming(unittest.TestCase):

    def test_gpu_and_prompt_timing_reach_the_processing_log(self):
        import json
        import tempfile
        from pathlib import Path
        from PIL import Image
        found = [shapely.Point(50, 50).buffer(20)]
        timing = {'device': 'Test GPU', 'model_loading_s': 4.0, 'unet_and_sam_s': 6.5, 'detection_s': 10.5,
                  'megapixels': 0.0}
        originals = web_app.detect_specimens, web_app.sam_outline
        web_app.detect_specimens = lambda image: (found, np.zeros((100, 120), np.uint8),
                                                  np.zeros((1, 4), np.float32), timing)
        circle = shapely.Point(100, 70).buffer(10)
        web_app.sam_outline = lambda image, x, y: (np.asarray(circle.exterior.xy[0]),
                                                   np.asarray(circle.exterior.xy[1]))
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'tray.png'
                Image.new('RGB', (120, 100)).save(path)
                session, *_ = web_app.segment(str(path), None)
                web_app.edit(session, web_app.ADD, None, None, click(100, 70))
                _, files, _ = web_app.export(session, 'S1', '', None, None, None, 500e3, False)
                log = json.loads(Path(files[-1]).read_text())
        finally:
            web_app.detect_specimens, web_app.sam_outline = originals
        # Away from the Space the timing block has neutral names.
        self.assertEqual(log['segmentation']['detection_timing']['detection_s'], 10.5)
        self.assertNotIn('gpu_timing', log['segmentation'])
        self.assertIn('seconds', log['segmentation'])
        prompts = log['review']['sam_prompt_timing']
        self.assertEqual(prompts['prompts'], 1)
        self.assertEqual(prompts['by_kind'], {'point': 1})
        web_app.clear_session(session)

    def test_no_prompts_no_timing(self):
        self.assertIsNone(web_app.prompt_timing({'polygons': []}))


def test_exports_are_named_after_the_sample():
    import tempfile
    from pathlib import Path
    session = new_session([shapely.box(10, 10, 50, 50)])
    _, files, _ = web_app.export(session, 'ODP 1208 / 3H-2', '', None, None, None, 500e3, True)
    assert Path(files[0]).name == 'SEF_ODP_1208_3H-2.zip'
    _, files, _ = web_app.export(session, 'S1', '', None, None, None, 500e3, False)
    assert sorted(Path(f).name for f in files) == ['SEF_S1_foram_data.csv', 'SEF_S1_foram_summary.csv',
                                                    'SEF_S1_processing_log.json']
    web_app.clear_session(session)


def test_theme_builds_and_launch_helper_exists():
    theme = web_app.theme()
    assert 'Figtree' in str(theme.font)
    assert callable(web_app.launch)
    assert "classList.toggle('dark')" in web_app.TOGGLE_JS


def test_summary_uses_the_calibration_of_the_table_on_screen():
    # A late summary update carrying an old scale value must not disagree with the table.
    session = new_session([shapely.box(10, 10, 110, 30)])
    web_app.measurement_table(session, None, 500e3)
    summary, _, _, _ = web_app.analysis(session, None, 5e6, None)  # stale, 10x off
    rows = {row[0]: row[1:] for row in summary.value['data']}
    assert abs(rows['Max Feret (mm)'][0] - 102 / 500) < 1e-3


class TestImageEdge(unittest.TestCase):

    def setUp(self):
        # 200 x 200 image: one specimen inside, one cut by the left edge, one 1 px from the bottom.
        self.session = new_session([shapely.box(50, 50, 90, 90), shapely.box(0, 100, 30, 140),
                                    shapely.box(120, 150, 160, 198)])

    def test_touches_edge(self):
        import segmenteveryforam as sef
        self.assertEqual(sef.touches_edge(self.session['polygons'], (200, 200, 3)), [False, True, True])
        self.assertEqual(sef.touches_edge(self.session['polygons'], (200, 200), margin=0), [False, True, False])

    def test_table_marks_edge_specimens_and_button_removes_them(self):
        table = web_app.measurement_table(self.session).value
        edge = [row[table['headers'].index('Edge')] for row in table['data']]
        self.assertEqual(edge, ['', 'yes', 'yes'])
        session, _, _, status, _ = web_app.remove_edge(self.session)
        self.assertEqual(len(session['polygons']), 1)
        self.assertIn('Removed 2 specimens touching the image edge (2, 3)', status)
        self.assertEqual(session['size_filters'][-1], {'filter': 'image_edge', 'margin_px': 2, 'removed': 2})
        self.assertNotIn('Edge', web_app.measurement_table(session).value['headers'])
        _, _, _, status, _ = web_app.remove_edge(session)
        self.assertIn('No specimens touch', status)
        web_app.undo(session)
        self.assertEqual(len(session['polygons']), 3)

    def test_export_has_touches_edge_column(self):
        import io
        import zipfile
        import pandas as pd
        _, files, _ = web_app.export(self.session, 'S1', '', None, None, None, 500e3, True)
        with zipfile.ZipFile(files[0]) as archive:
            data = pd.read_csv(io.BytesIO(archive.read('foram_data.csv')))
        self.assertEqual(list(data['touches_edge']), [False, True, True])
        web_app.clear_session(self.session)


def test_benthic_example_is_listed_with_its_scale_bar_and_no_stored_masks():
    info = web_app.example_info()['forams_example_3.jpg']
    assert (web_app.EXAMPLES_DIR / 'forams_example_3.jpg').exists()
    assert not (web_app.EXAMPLES_DIR / 'forams_example_3.geojson').exists()
    (x0, _), (x1, _) = info['scale_bar_px']
    assert (x1 - x0, info['scale_bar_um']) == (176, 100)


class TestScaleBar(unittest.TestCase):

    def test_detects_printed_bars_in_the_examples(self):
        import segmenteveryforam as sef
        from PIL import Image
        for name, info in web_app.example_info().items():
            image = np.asarray(Image.open(web_app.EXAMPLES_DIR / name).convert('RGB'))
            bars = sef.find_scale_bars(image)
            self.assertTrue(bars, name)
            (fx0, fy0), (fx1, _) = bars[0]['points']
            (kx0, ky0), (kx1, _) = info['scale_bar_px']
            self.assertLess(abs(fx0 - kx0), 1.5, name)
            self.assertLess(abs(fx1 - kx1), 1.5, name)
            self.assertLess(abs(fy0 - ky0), 2.5, name)

    def test_no_bar_in_a_blank_or_noisy_image(self):
        import segmenteveryforam as sef
        rng = np.random.default_rng(0)
        self.assertEqual(sef.find_scale_bars(np.zeros((300, 400, 3), np.uint8)), [])
        self.assertEqual(sef.find_scale_bars(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)), [])

    def test_drawn_bar_with_ticks_and_snapping(self):
        import segmenteveryforam as sef
        image = np.full((300, 400, 3), 15, np.uint8)
        image[200:203, 100:301] = 255          # 3 px thick bar
        image[194:209, 100:102] = 255          # end ticks
        image[194:209, 299:301] = 255
        image[180:190, 180:220] = 255          # "label" above the bar
        bars = sef.find_scale_bars(image)
        (x0, y0), (x1, y1) = bars[0]['points']
        self.assertEqual((x0, x1, y0), (100.5, 299.5, 201.0))
        self.assertEqual(sef.snap_to_scale_bar(bars, 108, 195), (100.5, 201.0))
        self.assertEqual(sef.snap_to_scale_bar(bars, 50, 50), (50, 50))  # too far: left as clicked
        # dark bar on a light background
        light = 255 - image
        (x0, _), (x1, _) = sef.find_scale_bars(light)[0]['points']
        self.assertEqual((x0, x1), (100.5, 299.5))

    def test_calibration_clicks_snap_to_the_bar(self):
        image = np.full((300, 400, 3), 15, np.uint8)
        image[200:203, 100:301] = 255
        session = new_session([shapely.box(20, 20, 60, 60)])
        session['image'] = image
        web_app.edit(session, web_app.CALIBRATE, None, None, click(104, 196))
        result = web_app.edit(session, web_app.CALIBRATE, None, None, click(296, 207))
        # A bar of 201 pixels (100-300) without ticks measures edge to edge.
        self.assertEqual(session['points'], [(99.5, 201.0), (300.5, 201.0)])
        self.assertIn('Snapped', result[3])
        self.assertIn('201.0 pixels', result[3])
        self.assertEqual(session['scale_bar_source'], 'clicked, snapped to the bar end')


def test_segmentation_marks_a_printed_scale_bar():
    import tempfile
    from pathlib import Path
    from PIL import Image
    image = np.full((300, 400, 3), 15, np.uint8)
    image[250:253, 100:301] = 255
    original = web_app.detect_specimens
    web_app.detect_specimens = lambda img: ([shapely.box(20, 20, 60, 60)], np.zeros(img.shape[:2], np.uint8),
                                            np.zeros((1, 4), np.float32), {})
    try:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tray.png'
            Image.fromarray(image).save(path)
            session, _, _, _, _, _, status, _ = web_app.segment(str(path), None)
    finally:
        web_app.detect_specimens = original
    assert session['points'] == [(99.5, 251.0), (300.5, 251.0)]  # 201 pixels, edge to edge
    assert session['scale_bar_source'] == 'detected'
    assert 'Found the printed scale bar (201 pixels long)' in status
    web_app.clear_session(session)


class TestZoomAndRemoveByNumber(unittest.TestCase):

    def setUp(self):
        self.squares = [shapely.box(10, 10, 50, 50), shapely.box(100, 100, 150, 150),
                        shapely.box(300, 300, 303, 303)]  # a tiny mask
        image = np.zeros((400, 400, 3), dtype=np.uint8)
        self.session = {'image': image, 'name': 'test.png', 'polygons': list(self.squares),
                        'points': [], 'history': [], 'directory': None}

    def test_zoom_click_shows_part_of_the_image_enlarged(self):
        session, preview, _, status, _ = web_app.edit(self.session, web_app.ZOOM, None, None, click(300, 300))
        self.assertEqual(session['view']['zoom'], 2)
        self.assertIn('2×', status)
        x0, y0, x1, y1, factor = web_app.view_window(session)
        self.assertEqual((x0, y0, x1, y1), (200, 200, 400, 400))  # kept inside the image
        self.assertEqual(preview.size, (round(200 * factor), round(200 * factor)))
        self.assertEqual(session['history'], [])  # zooming is not an edit

    def test_clicks_on_a_zoomed_view_map_to_image_pixels(self):
        web_app.edit(self.session, web_app.ZOOM, None, None, click(300, 300))
        _, _, _, _, factor = web_app.view_window(self.session)
        # The tiny mask sits at 300-303; on screen it is at (300 - 200) * factor.
        shown = (101.5 * factor, 101.5 * factor)
        session, *_ = web_app.edit(self.session, web_app.REMOVE, None, None, click(*shown))
        self.assertEqual(session['polygons'], self.squares[:2])

    def test_zoom_out_and_whole_image(self):
        web_app.edit(self.session, web_app.ZOOM, None, None, click(300, 300))
        web_app.edit(self.session, web_app.ZOOM, None, None, click(300, 300))
        self.assertEqual(self.session['view']['zoom'], 4)
        web_app.zoom_out(self.session)
        self.assertEqual(self.session['view']['zoom'], 2)
        session, preview, status = web_app.whole_image(self.session)
        self.assertIsNone(session['view'])
        self.assertEqual(preview.size, (400, 400))
        self.assertIn('whole image', status)

    def test_zoom_is_limited(self):
        for _ in range(20):
            web_app.edit(self.session, web_app.ZOOM, None, None, click(300, 300))
        x0, y0, x1, y1, _ = web_app.view_window(self.session)
        self.assertGreaterEqual(x1 - x0, web_app.ZOOM_MIN_WINDOW_PX)

    def test_a_click_just_outside_a_small_mask_picks_it(self):
        session, *_ = web_app.edit(self.session, web_app.REMOVE, None, None, click(305, 305))
        self.assertEqual(session['polygons'], self.squares[:2])
        with self.assertRaises(gr.Error):  # far from every mask
            web_app.edit(self.session, web_app.REMOVE, None, None, click(250, 20))

    def test_compare_shows_the_whole_image_when_zoomed(self):
        web_app.edit(self.session, web_app.ZOOM, None, None, click(300, 300))
        original, masks = web_app.compare_images(self.session)
        self.assertEqual(masks.size, original.size)

    def test_remove_by_number(self):
        session, _, _, status, table, box = web_app.remove_numbers(self.session, '1, 3')
        self.assertEqual(session['polygons'], [self.squares[1]])
        self.assertIn('specimens 1, 3; 1 remains', status)
        self.assertEqual(box, '')
        web_app.undo(session)
        self.assertEqual(session['polygons'], self.squares)

    def test_remove_by_number_ranges_and_errors(self):
        self.assertEqual(web_app.parse_numbers('1-2; 3', 3), [1, 2, 3])
        for text in ('', 'abc', '4', '0'):
            with self.assertRaises(gr.Error):
                web_app.parse_numbers(text, 3)
        self.assertEqual(self.session['history'], [])

    def test_choosing_a_row_while_zoomed_brings_it_into_view(self):
        web_app.edit(self.session, web_app.ZOOM, None, None, click(300, 300))
        web_app.select_row(self.session, None, None, types.SimpleNamespace(index=(0, 0)))
        x0, y0, x1, y1, _ = web_app.view_window(self.session)
        self.assertTrue(x0 <= 30 < x1 and y0 <= 30 < y1)


class TestSplit(unittest.TestCase):

    def setUp(self):
        from shapely.geometry import Point
        self.pair = Point(100, 100).buffer(40).union(Point(165, 100).buffer(30))
        self.single = Point(300, 300).buffer(40)
        self.session = {'image': np.zeros((400, 400, 3), dtype=np.uint8), 'name': 'test.png',
                        'polygons': [self.pair, self.single], 'points': [], 'history': [], 'directory': None}

    def test_touching_specimens_are_split_at_the_neck(self):
        from shapely.geometry import Point
        pieces = web_app.split_mask(self.pair)
        self.assertEqual(len(pieces), 2)
        self.assertAlmostEqual(pieces[0].area, Point(0, 0).buffer(40).area, delta=0.08 * pieces[0].area)
        self.assertTrue(pieces[0].covers(Point(90, 100)) and pieces[1].covers(Point(170, 100)))

    def test_single_or_lobed_shapes_are_not_split(self):
        from shapely import affinity
        from shapely.geometry import Point
        lobed = Point(100, 100).buffer(30).union(Point(135, 100).buffer(22)).union(Point(118, 128).buffer(18))
        notched = Point(100, 100).buffer(40).difference(Point(140, 100).buffer(8))
        for shape in (self.single, affinity.scale(self.single, 3, 1), lobed, notched):
            self.assertEqual(web_app.split_mask(shape), [])

    def test_edits_keep_traced_masks_in_place(self):
        # Outlines traced from a mask (as detection does) have pixel centres at
        # integer coordinates; the edit tools must rasterize them back onto the
        # same pixels, not half a pixel off.
        from rasterio.features import shapes
        from rasterio.transform import Affine
        from shapely.geometry import shape
        yy, xx = np.mgrid[0:200, 0:260]
        mask = ((xx - 80) ** 2 + (yy - 100) ** 2 <= 45 ** 2) | ((xx - 160) ** 2 + (yy - 100) ** 2 <= 38 ** 2)
        traced = max((shape(geometry) for geometry, _ in shapes(
            mask.astype(np.uint8), mask=mask, transform=Affine.translation(-0.5, -0.5))), key=lambda p: p.area)
        bounds = (20, 40, 230, 160)
        window = web_app.rasterize(traced, bounds)
        np.testing.assert_array_equal(window, mask[40:160, 20:230])
        back = web_app.mask_to_polygons(window, bounds)[0]
        self.assertAlmostEqual(back.centroid.x, traced.centroid.x, delta=0.02)
        self.assertAlmostEqual(back.centroid.y, traced.centroid.y, delta=0.02)
        pieces = web_app.split_mask(traced)
        self.assertEqual(len(pieces), 2)
        covered = np.zeros_like(mask)
        for piece in pieces:
            covered |= web_app.rasterize(piece, (0, 0, 260, 200))
        self.assertFalse((covered & ~mask).any())  # no piece reaches outside the mask
        self.assertGreater((covered & mask).sum(), 0.99 * mask.sum())

    def test_split_click_and_undo(self):
        session, _, _, status, _ = web_app.edit(self.session, web_app.SPLIT, None, None, click(100, 100))
        self.assertEqual(len(session['polygons']), 3)
        self.assertIn('specimen 3', status)
        self.assertEqual(session['mask_edits']['split'], 1)
        web_app.undo(session)
        self.assertEqual(session['polygons'], [self.pair, self.single])

    def test_split_without_a_neck_explains(self):
        with self.assertRaises(gr.Error):
            web_app.edit(self.session, web_app.SPLIT, None, None, click(300, 300))
        self.assertEqual(self.session['history'], [])

    def test_split_keeps_the_tag(self):
        self.session['tags'] = {self.pair.wkb: 'benthic'}
        web_app.edit(self.session, web_app.SPLIT, None, None, click(100, 100))
        self.assertEqual(web_app.current_tags(self.session), ['benthic', None, 'benthic'])


class TestErrorsKeepOutputs(unittest.TestCase):

    def test_an_error_leaves_every_output_as_it_was(self):
        def failing(session):
            raise gr.Error("There is nothing to undo.")
        with unittest.mock.patch.object(gr, 'Warning') as warning:
            result = web_app.keep_outputs(failing, 3)(None)
        self.assertEqual(len(result), 3)
        self.assertTrue(all(isinstance(value, type(gr.skip())) for value in result))
        warning.assert_called_once()
        self.assertEqual(warning.call_args.args[0], "There is nothing to undo.")

    def test_select_handlers_keep_their_signature(self):
        import inspect
        wrapped = web_app.keep_outputs(web_app.edit, 5)
        self.assertEqual(inspect.signature(wrapped), inspect.signature(web_app.edit))

    def test_every_handler_with_outputs_is_wrapped(self):
        app = web_app.build_app()
        handlers = [fn.fn for fn in app.fns.values() if fn.fn is not None and fn.outputs]
        self.assertTrue(handlers)
        self.assertTrue(all(hasattr(handler, '__wrapped__') for handler in handlers))


class TestOversizedSpecimens(unittest.TestCase):

    def test_specimens_far_above_the_median_are_named(self):
        small = [shapely.box(i * 30, 0, i * 30 + 20, 20) for i in range(5)]
        large = shapely.box(0, 100, 200, 300)
        self.assertEqual(web_app.oversized_specimens(small + [large]), [5])
        self.assertEqual(web_app.oversized_specimens(small), [])
        self.assertEqual(web_app.oversized_specimens([small[0], large]), [])  # too few to judge


class TestSegmentReportsOversized(unittest.TestCase):

    def test_status_and_log_mention_dropped_and_large_masks(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        found = [shapely.Point(20 + 25 * i, 20).buffer(8) for i in range(4)] + [shapely.box(10, 50, 110, 95)]
        original = web_app.detect_specimens
        web_app.detect_specimens = lambda image: (found, np.zeros((100, 120, 3), np.uint8),
                                                  np.zeros((5, 4), np.float32),
                                                  {'gpu_step_s': 1.0, 'oversized_masks_dropped': 1})
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'tray.png'
                Image.new('RGB', (120, 100)).save(path)
                session, _, _, _, _, _, status, _ = web_app.segment(str(path), None)
        finally:
            web_app.detect_specimens = original
        self.assertIn('1 mask that spread far beyond its candidate specimen was left out', status)
        self.assertIn('Specimen 5 is more than 10 times the median specimen area', status)
        segmentation = session['provenance']['segmentation']
        self.assertEqual(segmentation['oversized_masks_dropped'], 1)
        self.assertNotIn('oversized_masks_dropped', segmentation['detection_timing'])
        web_app.clear_session(session)


class TestCpuMode(unittest.TestCase):
    """Device and SAM size choice, and keeping SAM's image encoding between clicks."""

    def tearDown(self):
        web_app.device.cache_clear()
        web_app.sam_size.cache_clear()
        web_app._ENCODED.clear()

    def test_tiny_on_a_cpu_and_large_on_a_gpu(self):
        with unittest.mock.patch.object(web_app, 'device', return_value='cpu'), \
                unittest.mock.patch.dict(os.environ, {'SEF_SAM_SIZE': ''}):
            web_app.sam_size.cache_clear()
            self.assertEqual(web_app.sam_size(), 'tiny')
        with unittest.mock.patch.object(web_app, 'device', return_value='cuda'), \
                unittest.mock.patch.dict(os.environ, {'SEF_SAM_SIZE': ''}):
            web_app.sam_size.cache_clear()
            self.assertEqual(web_app.sam_size(), 'large')

    def test_sef_sam_size_overrides_the_default(self):
        with unittest.mock.patch.object(web_app, 'device', return_value='cpu'):
            for value, size in (('Large', 'large'), ('base+', 'base_plus'), ('small', 'small')):
                with unittest.mock.patch.dict(os.environ, {'SEF_SAM_SIZE': value}):
                    web_app.sam_size.cache_clear()
                    self.assertEqual(web_app.sam_size(), size)
            with unittest.mock.patch.dict(os.environ, {'SEF_SAM_SIZE': 'huge'}):
                web_app.sam_size.cache_clear()
                with self.assertRaises(gr.Error):
                    web_app.sam_size()

    def test_every_sam_size_has_a_checkpoint_url_and_config(self):
        for size, (name, url, config) in web_app.SAM_SIZES.items():
            self.assertTrue(url.endswith('/' + name) and url.startswith('https://huggingface.co/facebook/'))
            self.assertTrue(config.startswith('configs/sam2.1/sam2.1_hiera_') and config.endswith('.yaml'))
        self.assertEqual(web_app.SAM_SIZES['large'][1], web_app.SAM_URL)
        self.assertEqual(web_app.SAM_SIZES['large'][2], web_app.SAM_CONFIG)

    def fake_predictor_class(self, calls):
        class FakePredictor:
            def __init__(self, sam):
                self._is_image_set = False

            def set_image(self, image):
                calls.append(image.shape)
                self._is_image_set = True
        return FakePredictor

    def test_the_encoding_is_kept_for_the_next_click(self):
        calls = []
        image = np.zeros((40, 50, 3), np.uint8)
        with unittest.mock.patch('sam2.sam2_image_predictor.SAM2ImagePredictor', self.fake_predictor_class(calls)), \
                unittest.mock.patch.object(web_app, 'sam_model', return_value=None), \
                unittest.mock.patch.object(web_app, 'ON_SPACE', False):
            first = web_app.encoded_predictor(image)
            second = web_app.encoded_predictor(image.copy())  # same pixels
            self.assertIs(first, second)
            self.assertEqual(len(calls), 1)
            other = np.ones((40, 50, 3), np.uint8)
            self.assertIsNot(web_app.encoded_predictor(other), first)  # a new image is encoded
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(web_app._ENCODED), 1)  # only the latest image is kept

    def test_a_detection_that_stopped_before_encoding_is_encoded_on_the_next_click(self):
        calls = []
        image = np.zeros((40, 50, 3), np.uint8)
        with unittest.mock.patch('sam2.sam2_image_predictor.SAM2ImagePredictor', self.fake_predictor_class(calls)), \
                unittest.mock.patch.object(web_app, 'sam_model', return_value=None), \
                unittest.mock.patch.object(web_app, 'ON_SPACE', False):
            web_app.encoded_predictor(image, encode=False)
            self.assertEqual(calls, [])
            self.assertTrue(web_app.encoded_predictor(image)._is_image_set)
            self.assertEqual(len(calls), 1)

    def test_nothing_is_kept_on_the_space(self):
        calls = []
        image = np.zeros((40, 50, 3), np.uint8)
        with unittest.mock.patch('sam2.sam2_image_predictor.SAM2ImagePredictor', self.fake_predictor_class(calls)), \
                unittest.mock.patch.object(web_app, 'sam_model', return_value=None), \
                unittest.mock.patch.object(web_app, 'ON_SPACE', True):
            web_app.encoded_predictor(image)
            web_app.encoded_predictor(image)
            self.assertEqual(len(calls), 2)
            self.assertEqual(web_app._ENCODED, {})



def test_the_space_keeps_the_gpu_timing_names():
    import importlib
    import os
    import unittest.mock
    with unittest.mock.patch.dict(os.environ, {'SPACE_ID': 'Geogabriel/SegmentEveryForam'}):
        space = importlib.reload(web_app)
        assert (space.TIMING_KEY, space.STEP_SECONDS) == ('gpu_timing', 'gpu_step_s')
    local = importlib.reload(web_app)
    assert (local.TIMING_KEY, local.STEP_SECONDS) == ('detection_timing', 'detection_s')
