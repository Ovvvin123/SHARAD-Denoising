"""Geometry tests for the connected ROI."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from roi_editor.connected import connect_profiles, propose_connected
from roi_editor.export import raster_boundaries, validate_regions


class ConnectedTests(unittest.TestCase):
    def test_gaps_interpolate_relative_depth_without_x_extrapolation(self):
        surface = np.array([100, 100, 100, 150, 200, 180, 150, 100, 100, 100], float)
        bottom = np.array([-1, 150, 150, -1, -1, -1, -1, 150, 150, -1], float)
        result = connect_profiles(surface, bottom, [[1, 3], [7, 9]], 400,
                                  notch_close_columns=1, smooth_sigma_columns=0)
        self.assertEqual(result['diagnostics']['x_range_exclusive'], [1, 9])
        np.testing.assert_array_equal(result['bottom'], surface[1:9]+50)
        self.assertEqual(result['gap_intervals'], [[3, 7]])
        self.assertEqual(result['diagnostics']['bridged_columns'], 4)
        self.assertTrue(np.all(result['bottom'] > result['top']))

    def test_short_notch_filled_but_observed_depth_never_reduced(self):
        surface = np.full(900, 100.)
        bottom = np.full(900, 400.)
        bottom[300:360] = 200
        bottom[480:760] = 250
        result = connect_profiles(surface, bottom, [[50, 850]], 500)
        self.assertGreater(result['bottom'][330-50], 390)
        self.assertEqual(result['bottom'][600-50], 250)
        self.assertTrue(np.all(result['bottom'] >= bottom[50:850]))
        self.assertEqual(result['bottom'][0], bottom[50])
        self.assertEqual(result['bottom'][-1], bottom[849])

    def test_overlapping_intervals_do_not_double_count(self):
        result = connect_profiles(np.full(50, 10), np.full(50, 30), [[4, 20], [15, 45]], 100,
                                  notch_close_columns=1, smooth_sigma_columns=0)
        self.assertEqual(result['diagnostics']['x_range_exclusive'], [4, 45])
        self.assertEqual(result['diagnostics']['bridged_columns'], 0)
        self.assertEqual(result['observed_support_intervals'], [[4, 45]])

    def test_no_candidates_remain_empty(self):
        self.assertIsNone(connect_profiles(np.full(20, 20), np.full(20, -1), [], 100))

    def test_bounds_clamp_and_raw_profile_inputs_unchanged(self):
        s = np.linspace(10, 99, 80); b = s+200
        before_s = s.copy(); before_b = b.copy()
        result = connect_profiles(s, b, [[0, 80]], 100)
        self.assertTrue(np.all(result['bottom'] <= 100))
        self.assertTrue(np.all(result['top'] < result['bottom']))
        np.testing.assert_array_equal(s, before_s); np.testing.assert_array_equal(b, before_b)

    def fixture_result(self, with_candidates=True):
        w = 600
        surface = np.full(w, 200, np.int32)
        surface[210:380] = 250
        bottom = np.full(w, -1, np.int32)
        bottom[80:220] = surface[80:220]+80
        bottom[380:520] = surface[380:520]+120
        regions = [dict(x_range_exclusive=[80, 220]), dict(x_range_exclusive=[380, 520])] if with_candidates else []
        return dict(surface_row_original=surface, bottom_row_original=bottom,
                    report=dict(regions=regions, review_reasons=['not_geologic_classification'], status='review_required'))

    def test_editor_contract_one_region_flags_and_json(self):
        raw = np.ones((500, 600), np.float32); before = raw.copy()
        with patch('roi_editor.connected.propose', return_value=self.fixture_result()):
            result = propose_connected(raw)
        np.testing.assert_array_equal(raw, before)
        self.assertEqual(len(result['regions']), 1)
        region = validate_regions(result['regions'], raw.shape)[0]
        self.assertEqual([region['x0'], region['x1']], [80, 520])
        tt, bb = raster_boundaries(region)
        self.assertTrue(np.all(tt < bb))
        self.assertEqual(result['detector']['report']['status'], 'automatic_unreviewed')
        self.assertFalse(result['detector']['report']['reviewed'])
        self.assertIn('long_gap_connected_requires_spot_check', result['review_reasons'])
        self.assertEqual(len(result['detector']['connection']['original_regions']), 2)
        json.dumps(result, allow_nan=False)

    def test_editor_no_candidates_keeps_empty(self):
        with patch('roi_editor.connected.propose', return_value=self.fixture_result(False)):
            result = propose_connected(np.ones((500, 600), np.float32))
        self.assertEqual(result['regions'], [])
        self.assertEqual(result['detector']['report']['status'], 'no_candidate')


if __name__ == '__main__':
    unittest.main()
