import unittest
import json

import numpy as np

from roi_training.analyze_reflections import (
    choose_source_peaks,
    choose_windows,
    profile_diagnostics,
    region_diagnostics,
)


class ReflectionAnalysisTests(unittest.TestCase):
    def profile(self):
        y = np.arange(160, dtype=float)
        return 0.12 + sum(
            a * np.exp(-0.5 * ((y - p) / 2) ** 2) for p, a in [(24, 0.5), (62, 0.25), (105, 0.4), (135, 0.2)]
        )

    def test_identity_preserves_fixed_peak_contrasts_and_relative_ratios(self):
        source = self.profile()
        peaks = choose_source_peaks(source, 1000)
        self.assertGreaterEqual(len(peaks), 4)
        report = profile_diagnostics(source, source.copy(), 1000, peaks)
        for peak in report['peaks']:
            self.assertAlmostEqual(peak['contrast_retention_ratio'], 1.0)
            self.assertEqual(peak['local_maximum_shift_rows'], 0)
        for pair in report['adjacent_peak_contrast_ratios']:
            self.assertAlmostEqual(pair['relative_ratio_retention'], 1.0)

    def test_global_amplitude_change_is_visible_even_if_relative_ratios_stay_same(self):
        source = self.profile()
        peaks = choose_source_peaks(source, 0)
        report = profile_diagnostics(source, 0.8 * source, 0, peaks)
        for peak in report['peaks']:
            self.assertAlmostEqual(peak['contrast_retention_ratio'], 0.8)
        for pair in report['adjacent_peak_contrast_ratios']:
            self.assertAlmostEqual(pair['relative_ratio_retention'], 1.0)

    def test_local_shift_uses_fixed_source_search_window(self):
        source = self.profile()
        peaks = choose_source_peaks(source, 0)
        shifted = np.r_[source[:2], source[:-2]]
        report = profile_diagnostics(source, shifted, 0, peaks)
        self.assertTrue(all(p['local_maximum_shift_rows'] == 2 for p in report['peaks']))

    def test_raw_metrics_are_changes_and_mask_invalid_values(self):
        raw = np.arange(1, 31, dtype=float).reshape(6, 5)
        raw[0, 0] = np.nan
        roi = np.isfinite(raw)
        bridge = np.zeros_like(roi)
        bridge[:, 2] = True
        bins = np.broadcast_to((np.arange(6) // 2)[:, None], raw.shape)
        result = region_diagnostics(raw, raw * 0.8, roi, bridge, bins)
        for key in ('roi', 'detected', 'bridge', 'shallow', 'middle', 'deep'):
            self.assertAlmostEqual(result[key]['absolute_change_over_absolute_source'], 0.2)
        self.assertAlmostEqual(result['vertical_gradient']['change_over_source_gradient'], 0.2)

    def test_windows_remain_original_coordinates_and_avoid_bridge_profile(self):
        raw = np.ones((64, 50), np.float32)
        roi = np.zeros(raw.shape, bool)
        roi[5:55, 5:45] = True
        bridge = np.zeros_like(roi)
        bridge[:, 25:30] = roi[:, 25:30]
        data = dict(
            input_raw=raw,
            valid_mask=np.ones_like(roi),
            roi_mask=roi,
            bridge_mask=bridge,
            bbox_xyxy_exclusive=np.array([100, 200, 150, 264]),
            region_x_range_exclusive=np.array([105, 145]),
            top_row_original=np.full(40, 205),
            bottom_row_original=np.full(40, 255),
        )
        profile, deep, peaks = choose_windows(data)
        json.dumps(dict(profile=profile, deep=deep, peaks=peaks), allow_nan=False)
        self.assertTrue(profile[2] <= 125 or profile[0] >= 130)
        self.assertEqual(profile[1:4:2], [205, 255])
        self.assertGreaterEqual(deep[1], 235)
        self.assertEqual(peaks, [])

    def test_negative_and_nonfinite_outputs_remain_visible_in_diagnostics(self):
        raw = np.ones((3, 2))
        den = raw.copy()
        den[0, 0] = -0.1
        den[1, 0] = np.nan
        roi = np.ones(raw.shape, bool)
        bridge = np.zeros_like(roi)
        bins = np.repeat(np.arange(3)[:, None], 2, axis=1)
        report = region_diagnostics(raw, den, roi, bridge, bins)['roi']
        self.assertEqual(report['output_nonfinite_pixels'], 1)
        self.assertEqual(report['newly_negative_pixels'], 1)
        self.assertAlmostEqual(report['output_nonfinite_fraction'], 1 / 6)
        self.assertAlmostEqual(report['output_negative_fraction_of_finite'], 1 / 5)
        self.assertAlmostEqual(report['newly_negative_fraction_of_nonnegative_source'], 1 / 6)


if __name__ == '__main__':
    unittest.main()
