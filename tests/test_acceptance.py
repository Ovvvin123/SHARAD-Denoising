import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from roi_training import acceptance as acc

FLOOR = 1e-4


def speckle(seed, level=FLOOR, looks=4):
    """Multiplicative unit-mean noise on a block whose mean may vary by row."""
    rng = np.random.default_rng(seed)
    return level * rng.gamma(looks, 1 / looks, (acc.PATCH_H, acc.PATCH_W))


class ProbeTests(unittest.TestCase):
    def test_identity_keeps_everything_exactly(self):
        row = acc.probe_block(speckle(1), acc.identity, 7, FLOOR)
        self.assertEqual(len(row['layers']), len(acc.GAINS) * len(acc.SLOPES))
        for case in row['layers']:
            self.assertAlmostEqual(case['retention'], 1., places=12)
            self.assertAlmostEqual(case['peak_retention'], 1., places=12)
            self.assertAlmostEqual(case['z_out'], case['z_in'], places=12)
        for key in ('slope0.3_core', 'slope0.3_peak', 'slope0.6_core', 'slope0.6_peak', 'short_core',
                    'double_valley_contrast'):
            self.assertAlmostEqual(row['geometry'][key], 1., places=12)
        self.assertEqual(row['geometry']['short_tail'], 0.)
        self.assertEqual((row['mean_ratio'], row['sigma_ratio'], row['negative_fraction']), (1., 1., 0.))
        self.assertEqual(row['cv_in'], row['cv_out'])
        self.assertEqual((row['ratio_mean'], row['ratio_log_std'], row['ratio_coherent']), (1., 0., None))
        self.assertEqual(row['brightness']['input'], row['brightness']['output'])

    def test_uniform_scaling_scales_retention_but_not_detectability(self):
        row = acc.probe_block(speckle(2), lambda stack, seed: .5 * stack, 0, FLOOR)
        for case in row['layers']:
            self.assertAlmostEqual(case['retention'], .5, places=12)
            self.assertAlmostEqual(case['z_out'], case['z_in'], places=9)
        self.assertAlmostEqual(row['mean_ratio'], .5, places=12)
        self.assertAlmostEqual(row['cv_out'], row['cv_in'], places=12)
        self.assertAlmostEqual(row['ratio_mean'], 2., places=12)

    def test_flattening_removes_layers(self):
        def flatten(stack, seed):
            return np.broadcast_to(stack.mean(axis=(1, 2), keepdims=True), stack.shape).copy()
        row = acc.probe_block(speckle(3), flatten, 0, FLOOR)
        self.assertLess(max(case['retention'] for case in row['layers']), .1)
        self.assertAlmostEqual(row['geometry']['double_valley_contrast'], 0., places=9)
        self.assertAlmostEqual(row['cv_out'], 0., places=12)
        self.assertAlmostEqual(row['mean_ratio'], 1., delta=.02)
        self.assertGreater(row['layers'][0]['z_in'], 0)

    def test_a_perfectly_flat_output_gives_missing_values_not_nan(self):
        def constant(stack, seed):
            return np.full(stack.shape, FLOOR)
        row = acc.probe_block(speckle(3), constant, 0, FLOOR)
        self.assertTrue(all(case['z_out'] is None and case['cnr_out'] is None for case in row['layers']))
        row.update({'class': 'roi_weak', 'track_id': 'S_00000001'})
        summary = acc.aggregate([row])
        stats = summary['roi_weak']['retention']['+10%']
        self.assertEqual((stats['mean'], stats['z_out'], stats['detectability_ratio']), (0., None, None))
        json.dumps(summary, allow_nan=False)
        self.assertIn('—', acc.markdown_report('title', {'constant': summary}))

    def test_running_mean_keeps_flat_layers_and_blurs_dipping_or_short_ones(self):
        row = acc.probe_block(speckle(4), acc.boxcar9, 0, FLOOR)
        for case in row['layers']:
            self.assertAlmostEqual(case['retention'], 1., delta=.03)
        geometry = row['geometry']
        self.assertTrue(.55 < geometry['slope0.6_peak'] < .8)
        self.assertGreater(geometry['slope0.3_peak'], geometry['slope0.6_peak'])
        self.assertTrue(.03 < geometry['short_tail'] < .12)
        self.assertAlmostEqual(geometry['double_valley_contrast'], 1., delta=.03)
        self.assertLess(row['cv_out'], .5 * row['cv_in'])
        self.assertAlmostEqual(row['ratio_log_std'], .5, delta=.06)

    def test_wider_running_means_keep_flat_layers_and_lose_more_of_dipping_and_short_ones(self):
        stack = speckle(5)[None]
        np.testing.assert_array_equal(acc.boxcar(9)(stack, 3), acc.boxcar9(stack))
        np.testing.assert_array_equal(acc.boxcar(33)(stack), acc.boxcar9(stack, width=33))
        narrow, wide = (acc.probe_block(speckle(4), acc.boxcar(width), 0, FLOOR) for width in (9, 65))
        for case in wide['layers']:
            if case['slope'] == 0:
                self.assertAlmostEqual(case['retention'], 1., delta=.05)          # a flat layer survives any width
        self.assertAlmostEqual(wide['geometry']['double_valley_contrast'], 1., delta=.06)
        self.assertLess(wide['geometry']['slope0.6_peak'], .5 * narrow['geometry']['slope0.6_peak'])
        self.assertLess(wide['geometry']['short_core'], narrow['geometry']['short_core'] - .2)
        self.assertLess(wide['cv_out'], .6 * narrow['cv_out'])
        for bad in (8, 1, 2 * acc.PATCH_W + 1):
            with self.assertRaises(ValueError):
                acc.boxcar(bad)

    def test_every_slope_is_measured_at_every_strength(self):
        same, mean = (acc.probe_block(speckle(9), method, 0, FLOOR)['fidelity'] for method in (acc.identity, acc.boxcar9))
        expected = {(slope, gain) for slope in acc.FIDELITY_SLOPES for gain in acc.FIDELITY_GAINS}
        self.assertEqual({(cell['slope'], cell['gain']) for cell in same}, expected)
        self.assertEqual(len(same), len(expected))
        for cell in same:                                                    # nothing processed: nothing changes
            self.assertAlmostEqual(cell['peak'], 1., places=12)
            self.assertAlmostEqual(cell['visibility_out'], cell['visibility_in'], places=12)
        by_cell = {(cell['slope'], cell['gain']): cell for cell in mean}
        for gain in acc.FIDELITY_GAINS:                                      # a linear filter treats every strength alike
            self.assertAlmostEqual(by_cell[0.6, gain]['peak'], by_cell[0.6, 1.0]['peak'], places=9)
            self.assertAlmostEqual(by_cell[0., gain]['peak'], 1., delta=.03)
            self.assertTrue(.55 < by_cell[0.6, gain]['peak'] < .8)
            self.assertGreater(by_cell[0.3, gain]['peak'], by_cell[0.6, gain]['peak'])
            self.assertGreater(by_cell[0., gain]['visibility_out'] / by_cell[0., gain]['visibility_in'], 2.)
        self.assertAlmostEqual(by_cell[0.6, 1.0]['peak'], acc.probe_block(speckle(9), acc.boxcar9, 0, FLOOR)['geometry'][
            'slope0.6_peak'], places=12)                                     # the same case as the geometry test

    def test_all_variants_of_a_block_arrive_in_one_call_with_its_seed(self):
        calls = []

        def recorder(stack, seed):
            calls.append((stack.shape, seed))
            return stack
        samples = [{'id': 'a', 'class': 'roi_weak', 'track_id': 'S_00000001', 'seed': 11, 'floor': FLOOR},
                   {'id': 'b', 'class': 'pure_noise', 'track_id': 'S_00000002', 'seed': 22, 'floor': FLOOR}]
        records, summaries = acc.run_acceptance({'recorder': recorder}, samples, [speckle(5), speckle(6)],
                                                progress=lambda text: None)
        shape = (len(acc.VARIANTS) + 1, acc.PATCH_H, acc.PATCH_W)
        self.assertEqual(calls, [(shape, 11), (shape, 22)])
        self.assertEqual([row['id'] for row in records['recorder']], ['a', 'b'])
        self.assertEqual(set(summaries['recorder']), {'roi_weak', 'pure_noise', 'roi_brightness_bins'})

    def test_a_method_cannot_alter_the_reference_input(self):
        def destructive(stack, seed):
            result = stack.copy()
            stack[:] = 0
            return result
        row = acc.probe_block(speckle(7), destructive, 0, FLOOR)
        self.assertAlmostEqual(row['layers'][0]['retention'], 1., places=12)

    def test_invalid_blocks_and_outputs_are_rejected(self):
        block = speckle(8)
        for bad in (block[:-1], np.where(np.arange(acc.PATCH_W) == 3, 0., block),
                    np.where(np.arange(acc.PATCH_W) == 3, np.nan, block)):
            with self.assertRaises(ValueError):
                acc.probe_block(bad, acc.identity, 0, FLOOR)
        with self.assertRaises(ValueError):
            acc.probe_block(block, lambda stack, seed: stack[:1], 0, FLOOR)
        with self.assertRaises(ValueError):
            acc.probe_block(block, lambda stack, seed: stack * np.nan, 0, FLOOR)


class BrightnessTests(unittest.TestCase):
    def test_bins_do_not_bias_methods_that_preserve_the_mean(self):
        levels = FLOOR * np.repeat([.7, .9, 1.1, 1.35, 1.9, 3.4, 6., 1.], acc.PATCH_H // 8)[:, None]
        rows = {'identity': [], 'boxcar9': []}
        for seed in range(24):
            block = speckle(100 + seed, levels)
            for name, method in (('identity', acc.identity), ('boxcar9', acc.boxcar9)):
                rows[name].append(dict(brightness=acc.brightness_cells(block, method(block[None])[0], FLOOR)))
        for name, tolerance in (('identity', 1e-12), ('boxcar9', .01)):
            bins = acc._pooled_brightness(rows[name])
            populated = [item for item in bins if item['cells'] > 200]
            self.assertGreaterEqual(len(populated), 6)
            for item in populated:
                self.assertAlmostEqual(item['mean_ratio'], 1., delta=tolerance)

    def test_cells_are_binned_by_neighbours_not_by_themselves(self):
        block = np.full((acc.PATCH_H, acc.PATCH_W), 1.1 * FLOOR)
        block[:, 96:112] = 10 * FLOOR                  # one bright cell column, its neighbours stay dim
        cells = acc.brightness_cells(block, block, FLOOR)
        self.assertEqual(sum(cells['cells']), 18 * 12)
        beside_bright = np.digitize((10 + 1.1) / 2, acc.BRIGHTNESS_EDGES)
        self.assertEqual(cells['cells'][beside_bright], 2 * 18)     # the columns two cells left and right of it
        self.assertAlmostEqual(cells['input'][beside_bright], 2 * 18 * 1.1 * FLOOR, places=12)
        dim = np.digitize(1.1, acc.BRIGHTNESS_EDGES)                 # the bright column itself is binned as dim
        self.assertEqual(cells['cells'][dim], 10 * 18)
        self.assertAlmostEqual(cells['input'][dim], 18 * (9 * 1.1 + 10) * FLOOR, places=12)


def fidelity_cells(peak, visibility=1., weak_peak=None):
    """Fidelity cells of one block: one peak for every slope and strength; weak_peak overrides the +10% layers."""
    return [dict(slope=slope, gain=gain, core=peak, visibility_in=1., visibility_out=visibility,
                 peak=weak_peak if weak_peak is not None and gain == acc.FIDELITY_GAINS[0] else peak)
            for slope in acc.FIDELITY_SLOPES for gain in acc.FIDELITY_GAINS]


class AggregateTests(unittest.TestCase):
    @staticmethod
    def row(cls, track, retention, z_in, z_out, mean_ratio, fidelity=None, cv_out=.25, negative=0., geometry=1.,
            cells=1):
        layers = [dict(slope=slope, gain=gain, retention=retention + slope, peak_retention=1., spill=0.,
                       z_in=z_in, z_out=z_out) for slope in acc.SLOPES for gain in acc.GAINS]
        brightness = dict(cells=[cells] * 7, input=[2.] * 7, output=[2. * mean_ratio] * 7)
        base = dict(mean_ratio=mean_ratio, sigma_ratio=1., cv_in=.5, cv_out=cv_out, negative_fraction=negative,
                    coherent_in=.06, coherent_out=.1, ratio_mean=1., ratio_log_mean=-.12, ratio_log_std=.5,
                    ratio_coherent=None)
        row = {'class': cls, 'track_id': track, 'layers': layers, 'brightness': brightness,
               'geometry': {key: geometry for key in acc.GEOMETRY_KEYS}, **base}
        if fidelity is not None:
            row['fidelity'] = fidelity
        return row

    def test_class_means_use_two_slope_averages_and_ratio_of_mean_detectability(self):
        records = [self.row('roi_weak', 'S_00000001', .5, 1., .2, .8), self.row('roi_weak', 'S_00000002', .9, 3., 2.6, 1.),
                   self.row('pure_noise', 'S_00000001', 0., 2., 0., .6)]
        summary = acc.aggregate(records)
        weak = summary['roi_weak']
        self.assertEqual((weak['blocks'], weak['tracks']), (2, 2))
        stats = weak['retention']['+10%']
        self.assertAlmostEqual(stats['mean'], .75)                        # (.55 + .95) / 2
        self.assertAlmostEqual(stats['se'], np.std([.55, .95], ddof=1) / np.sqrt(2))
        self.assertAlmostEqual(stats['detectability_ratio'], 2.8 / 4.)    # mean z_out / mean z_in
        self.assertAlmostEqual(weak['retention_spread'], 0.)
        self.assertAlmostEqual(weak['mean_ratio']['mean'], .9)
        self.assertEqual(weak['ratio_coherent']['n'], 0)
        self.assertNotIn('roi_layered', summary)
        self.assertAlmostEqual(summary['roi_brightness_bins'][0]['mean_ratio'], .9)
        self.assertEqual(summary['roi_brightness_bins'][0]['cells'], 2)

    def test_gate1_compares_with_the_review_numbers(self):
        best = acc.aggregate([self.row('roi_weak', 'S_00000001', .54, 1., .5, .87),
                              self.row('roi_weak', 'S_00000002', .54, 1., .5, .87)])
        gate = acc.gate1({'best_roi': best})
        rows = {(r['metric'], r['gain']): r for r in gate['rows']}
        self.assertTrue(rows['retention', '+10%']['within_tolerance'])     # .59 against .59
        self.assertFalse(rows['retention', '+100%']['within_tolerance'])   # .59 against 1.09
        self.assertTrue(rows['mean_ratio', None]['within_tolerance'])
        self.assertFalse(gate['passed'])
        self.assertFalse(acc.gate1({})['passed'])
        report = acc.markdown_report('title', {'best_roi': best}, gate)
        self.assertIn('关卡 1', report)
        self.assertIn('ROI 弱信号区', report)

    def test_first_gate2_checks_retention_brightness_and_validation_mse(self):
        good = acc.aggregate([self.row(cls, f'S_0000000{n}', .85, 1., .9, 1.01) for n in (1, 2)
                              for cls in ('roi_weak', 'roi_layered', 'pure_noise')])
        gate = acc.gate2_v1({'model': good}, 'model', dict(mse=.136, noise_bound=.126))
        self.assertTrue(gate['passed'])
        self.assertEqual((len(gate['rows']), gate['failed']), (3 * (len(acc.GAINS) + 1) + 1, 0))
        self.assertTrue(gate['validation_mse_checked'])
        weak = acc.aggregate([self.row('roi_weak', 'S_00000001', .70, 1., .9, .95),
                              self.row('roi_weak', 'S_00000002', .70, 1., .9, .95)])
        gate = acc.gate2_v1({'model': weak}, 'model', dict(mse=.120, noise_bound=.126))
        failed = {(row['check'], row['gain']) for row in gate['rows'] if not row['passed']}
        # retention .75 at every strength, mean ratio .95 and a loss below its noise bound
        self.assertEqual(failed, {('retention', acc.gain_key(g)) for g in acc.GAINS}
                         | {('mean_ratio', None), ('validation_mse', None)})
        self.assertFalse(gate['passed'])
        self.assertFalse(acc.gate2_v1({'model': good}, 'model', dict(mse=.150, noise_bound=.126))['passed'])
        unchecked = acc.gate2_v1({'model': good}, 'model')
        self.assertTrue(unchecked['passed'])
        self.assertFalse(unchecked['validation_mse_checked'])
        # another alpha has no noise bound: the MSE window is not applied, whatever the loss is
        other_alpha = acc.gate2_v1({'model': good}, 'model', dict(mse=.055, noise_bound=None, gaussian_reference=.0504))
        self.assertTrue(other_alpha['passed'])
        self.assertFalse(other_alpha['validation_mse_checked'])
        self.assertNotIn('validation_mse', {row['check'] for row in other_alpha['rows']})
        self.assertIn('只对 α = 1 有定义', acc.markdown_report('title', {'model': good}, second_gate=other_alpha))
        report = acc.markdown_report('title', {'model': weak}, second_gate=gate)
        self.assertIn('关卡 2', report)
        self.assertIn('**否**', report)
        self.assertIn('验证 MSE', report)
        self.assertIn('没有检查', acc.markdown_report('title', {'model': good}, second_gate=unchecked))

    def test_fidelity_cells_and_bin_errors_are_summarised(self):
        rows = [self.row('pure_noise', 'S_00000001', 1., 1., 1., 1., fidelity_cells(.6, visibility=2.)),
                self.row('pure_noise', 'S_00000002', 1., 1., 1., .9, fidelity_cells(.8, visibility=4., weak_peak=.2))]
        summary = acc.aggregate(rows)['pure_noise']
        self.assertEqual(len(summary['fidelity']), len(acc.FIDELITY_SLOPES) * len(acc.FIDELITY_GAINS))
        strong, weak = summary['fidelity']['slope 0.3, +100%'], summary['fidelity']['slope 0.6, +10%']
        self.assertEqual((strong['slope'], strong['gain']), (.3, '+100%'))
        self.assertAlmostEqual(strong['peak']['mean'], .7)
        self.assertAlmostEqual(strong['peak']['se'], .1)
        self.assertAlmostEqual(weak['peak']['mean'], .4)                         # (.6 + .2) / 2
        self.assertAlmostEqual(strong['visibility_ratio'], 3.)                   # mean after / mean before
        self.assertTrue(0 < strong['visibility_ratio_se'] < 1.5)
        bins = summary['brightness_bins']
        self.assertAlmostEqual(bins[0]['mean_ratio'], .95)
        self.assertTrue(0 < bins[0]['se'] < .06)
        json.dumps(acc.aggregate(rows), allow_nan=False)
        self.assertNotIn('fidelity', acc.aggregate([self.row('pure_noise', 'S_00000001', 1., 1., 1., 1.)])['pure_noise'])

    def summaries(self, model_rows):
        reference = [self.row(cls, f'S_0000000{n}', 1., 1., 1., 1., fidelity_cells(1., visibility=2.), cv_out=.19)
                     for n in (1, 2) for cls in acc.CLASSES]
        return {'boxcar9': acc.aggregate(reference), 'model': acc.aggregate(model_rows)}

    def model(self, retention=.9, mean_ratios=(1., 1.), peak=.95, visibility=3., **changes):
        return [self.row(cls, f'S_0000000{n}', retention, 1., 1., ratio, fidelity_cells(peak, visibility, changes.get('weak_peak')),
                         cv_out=changes.get('cv_out', .05), negative=changes.get('negative', 0.),
                         geometry=changes.get('geometry', 1.), cells=changes.get('cells', 1))
                for n, ratio in zip((1, 2), mean_ratios) for cls in acc.CLASSES]

    NOISE = dict(allowed=.5, classes={
        'roi_weak': dict(added=dict(mean=.49, se=.002)), 'roi_layered': dict(added=dict(mean=.48, se=.002)),
        'pure_noise': dict(added=dict(mean=.494, se=.001), added_minus_native=dict(mean=.002, se=.001))})

    def test_gate2_hard_defects_pass_borderline_and_fail(self):
        validation = dict(mse=.136, noise_bound=.126)
        gate = acc.gate2(self.summaries(self.model()), 'model', validation, self.NOISE)
        # validation 1, noise shares 3 + 1, mean ratios 3, per class (negative, amplification, two strong layers) 12,
        # fluctuation 1, visibility 12
        self.assertEqual((len(gate['rows']), gate['failed'], gate['borderline'], gate['passed']), (33, 0, 0, True))
        self.assertTrue(gate['validation_mse_checked'] and gate['noise_shares_checked'] and gate['visibility_checked'])
        self.assertEqual((gate['version'], gate['tier'], gate['reference']), (acc.GATE_VERSION, 'hard_defects', 'boxcar9'))
        # mean ratio .965 +/- .010: outside the band by .005, less than two standard errors
        near = acc.gate2(self.summaries(self.model(mean_ratios=(.955, .975))), 'model', validation, self.NOISE)
        self.assertEqual((near['failed'], near['borderline'], near['passed']), (0, 3, True))
        self.assertEqual({row['check'] for row in near['rows'] if row['verdict'] == 'borderline'}, {'mean_ratio'})
        report = acc.markdown_report('title', self.summaries(self.model(mean_ratios=(.955, .975))), second_gate=near)
        self.assertIn('关卡 2（第一层：硬伤）', report)
        self.assertIn('| 压线 |', report)
        self.assertIn('没有不通过的项，有 3 项压线', report)
        self.assertIn('F 强弱保真', report)
        bad = self.model(retention=1.3, mean_ratios=(.9, .9), visibility=1., cv_out=.3, negative=.01)
        noise = dict(allowed=.2, classes={'pure_noise': dict(added=dict(mean=.25, se=.002),
                                                             added_minus_native=dict(mean=.07, se=.003))})
        gate = acc.gate2(self.summaries(bad), 'model', dict(mse=.047, noise_bound=None, gaussian_reference=.0503), noise)
        failed = {row['check'] for row in gate['rows'] if row['verdict'] == 'fail'}
        self.assertEqual(failed, {'validation_mse', 'added_noise_share', 'noise_share_difference', 'mean_ratio',
                                  'negative_fraction', 'amplification', 'fluctuation', 'visibility'})
        self.assertFalse(gate['passed'])
        self.assertEqual(sum(row['check'] == 'visibility' and not row['passed'] for row in gate['rows']), 12)
        self.assertIn('**否**', acc.markdown_report('title', self.summaries(bad), second_gate=gate))
        weak_strong = acc.gate2(self.summaries(self.model(retention=.7)), 'model', validation, self.NOISE)
        self.assertEqual({row['check'] for row in weak_strong['rows'] if not row['passed']}, {'strong_layer'})
        bare = acc.gate2({'model': acc.aggregate(self.model())}, 'model')
        self.assertFalse(bare['validation_mse_checked'] or bare['noise_shares_checked'] or bare['visibility_checked'])
        self.assertTrue(bare['passed'])
        self.assertIn('没有检查', acc.markdown_report('title', {'model': acc.aggregate(self.model())}, second_gate=bare))
        binned = acc.gate2(self.summaries(self.model(mean_ratios=(.9, .9), cells=60)), 'model')
        self.assertEqual(sum(row['check'] == 'brightness_bin' for row in binned['rows']), 7)       # 120 cells per bin
        self.assertTrue(all(not row['passed'] for row in binned['rows'] if row['check'] == 'brightness_bin'))
        self.assertTrue(acc.gate2(self.summaries(self.model()), 'boxcar9')['passed'])              # the reference itself

    def test_gate3_fidelity_is_judged_against_the_running_mean(self):
        gate = acc.gate3_fidelity(self.summaries(self.model(peak=.95)), 'model')
        self.assertEqual((len(gate['rows']), gate['failed'], gate['passed'], gate['tier']), (36 + 12 + 1, 0, True, 'fidelity'))
        self.assertTrue(gate['fidelity_checked'])
        squeezed = self.summaries(self.model(peak=.9, weak_peak=.3, geometry=.4))
        gate = acc.gate3_fidelity(squeezed, 'model')
        failed = [(row['code'], row['gain']) for row in gate['rows'] if not row['passed']]
        self.assertEqual(sum(code == '2.1' for code, _ in failed), 12)            # the +10% layers of three classes
        self.assertTrue(all(key.endswith('+10%') for code, key in failed if code == '2.1'))
        self.assertEqual(sum(code == '2.2' for code, _ in failed), 12)            # .3 against .9 at every slope
        self.assertEqual(sum(code == '2.3' for code, _ in failed), 1)
        self.assertFalse(gate['passed'])
        report = acc.markdown_report('title', squeezed, third_gate=gate)
        self.assertIn('关卡 3 的保真部分（第二层）', report)
        self.assertIn('有 25 项没有通过', report)
        self.assertTrue(acc.gate3_fidelity(squeezed, 'boxcar9')['passed'])
        alone = acc.gate3_fidelity({'model': acc.aggregate(self.model())}, 'model')
        self.assertFalse(alone['fidelity_checked'])
        self.assertEqual([row['code'] for row in alone['rows']], ['2.3'])

    def test_retention_figure_is_written_and_limits_the_number_of_methods(self):
        summary = acc.aggregate([self.row('roi_weak', 'S_00000001', .5, 1., .5, .9),
                                 self.row('roi_weak', 'S_00000002', .7, 1., .5, .9)])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'retention.png'
            acc.plot_retention(path, {'identity': summary, 'best_roi': summary, 'new_model': summary}, 'title')
            self.assertEqual(path.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            crowded = {name: summary for name in ('best_roi', 'last_roi', 'a', 'b')}
            with self.assertRaises(ValueError):
                acc.plot_retention(Path(folder) / 'crowded.png', crowded, 'title')


class SampleTests(unittest.TestCase):
    def test_roi_candidates_need_roi_coverage_valid_samples_and_a_clear_class(self):
        everywhere = np.ones((176, 320), bool)                      # two grid windows: columns 0 and 64

        def positions(level, observed=everywhere, roi=everywhere):
            raw = np.full(everywhere.shape, level * FLOOR, np.float32)
            found = acc.roi_candidates(raw, observed, roi, FLOOR)
            return {cls: [(y, x) for y, x, _ in items] for cls, items in found.items()}

        both = [(0, 0), (0, 64)]
        self.assertEqual(positions(1.), dict(roi_weak=both, roi_layered=[]))
        self.assertEqual(positions(2.), dict(roi_weak=[], roi_layered=both))
        for ambiguous in (1.25, 3.5):                               # neither clearly weak nor clearly layered
            self.assertEqual(positions(ambiguous), dict(roi_weak=[], roi_layered=[]))
        unobserved = everywhere.copy()
        unobserved[5, 300] = False                                  # only the second window contains it
        self.assertEqual(positions(1., unobserved, unobserved)['roi_weak'], [(0, 0)])
        partial = everywhere.copy()
        partial[:, :8] = False                                      # 3% of the first window lies outside the ROI
        self.assertEqual(positions(1., roi=partial)['roi_weak'], [(0, 64)])
        columns_ok = np.ones(320, bool)
        columns_ok[40] = False                                      # an unusable column inside the first window only
        raw = np.full(everywhere.shape, FLOOR, np.float32)
        found = acc.roi_candidates(raw, everywhere, everywhere, FLOOR, columns_ok)
        self.assertEqual([(y, x) for y, x, _ in found['roi_weak']], [(0, 64)])

    def test_noise_candidates_avoid_invalid_columns_and_bright_anomalies(self):
        rng = np.random.default_rng(0)
        band = (FLOOR * rng.gamma(4, .25, (360, 256 * 4))).astype(np.float32)
        valid = np.ones(band.shape, bool)
        every = {(y, x) for y in (4, 180) for x in (0, 256, 512, 768)}
        self.assertEqual({(y, x) for y, x, _ in acc.noise_candidates(band, valid)}, every)
        band[20:28, 800:808] = 10 * FLOOR      # bright anomaly in the upper window of the last block
        self.assertEqual({(y, x) for y, x, _ in acc.noise_candidates(band, valid)}, every - {(4, 768)})
        valid[:, 526] = False                  # inside the third block and 14 columns right of the second one
        found = {(y, x) for y, x, _ in acc.noise_candidates(band, valid)}
        self.assertEqual(found, {(4, 0), (180, 0), (180, 768)})
        usable = np.ones(band.shape, bool)
        usable[200, 5] = False                 # one cell the speckle module does not count as noise
        self.assertEqual({(y, x) for y, x, _ in acc.noise_candidates(band, valid, usable=usable)},
                         {(4, 0), (180, 768)})

    def test_frozen_blocks_are_verified_and_cached(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            rng = np.random.default_rng(1)
            crop = rng.random((300, 400), dtype=np.float32) + 1
            image = rng.random((3600, 300), dtype=np.float32) + 1
            np.savez(folder / 'roi.npz', input_raw=crop)
            image.astype('<f4').tofile(folder / 'track.img')
            record = dict(id='S_00000001/r1', track_id='S_00000001', npz_path=str(folder / 'roi.npz'),
                          source_img=str(folder / 'track.img'), original_shape=[3600, 300],
                          bbox_xyxy_exclusive=[10, 20, 410, 320])
            samples = [acc._sample('roi_weak', record, 30, 40, crop[30:206, 40:296], 1., 5, source='roi_crop'),
                       acc._sample('pure_noise', record, 3244, 12, image[3244:3420, 12:268], 1., 5, source='bottom_band')]
            document = dict(schema=acc.SCHEMA, patch=[acc.PATCH_H, acc.PATCH_W], manifest_sha256='fixture',
                            samples=samples)
            quiet = dict(cache_dir=folder / 'cache', progress=lambda text: None)
            with patch.object(acc, '_validation_records', return_value={'S_00000001': [record]}), \
                    patch.object(acc, '_file_sha256', return_value='fixture'):
                blocks = acc.load_blocks(document, 'manifest.json', **quiet)
                np.testing.assert_array_equal(blocks[0], crop[30:206, 40:296])
                np.testing.assert_array_equal(blocks[1], image[3244:3420, 12:268])
                self.assertEqual(len(list((folder / 'cache').glob('blocks_*.npz'))), 1)
                changed = json.loads(json.dumps(document))
                changed['samples'][0]['sha256'] = '0' * 64
                with self.assertRaises(ValueError):
                    acc.load_blocks(changed, 'manifest.json', **quiet)
                foreign = json.loads(json.dumps(document))
                foreign['samples'][1]['track_id'] = 'S_00000009'    # not a validation track
                with self.assertRaises(ValueError):
                    acc.load_blocks(foreign, 'manifest.json', **quiet)
                self.assertEqual(len(list((folder / 'cache').glob('blocks_*.npz'))), 1)
                (folder / 'roi.npz').unlink()                      # the verified cache alone now serves the blocks
                np.testing.assert_array_equal(acc.load_blocks(document, 'manifest.json', **quiet), blocks)
            with patch.object(acc, '_validation_records', return_value={'S_00000001': [record]}), \
                    patch.object(acc, '_file_sha256', return_value='another manifest'):
                with self.assertRaises(ValueError):
                    acc.load_blocks(document, 'manifest.json', **quiet)

    def test_sample_seeds_are_fixed_and_distinct(self):
        record = dict(id='S_00000001/r1', track_id='S_00000001')
        block = np.ones((acc.PATCH_H, acc.PATCH_W), np.float32)
        first = acc._sample('roi_weak', record, 0, 0, block, 1., 5, source='roi_crop')
        again = acc._sample('roi_weak', record, 0, 0, block, 1., 5, source='roi_crop')
        other = acc._sample('roi_weak', record, 0, 64, block, 1., 5, source='roi_crop')
        self.assertEqual(first, again)
        self.assertNotEqual(first['seed'], other['seed'])
        self.assertEqual(first['id'], 'roi_weak/S_00000001/0_0')


class CheckpointAdapterTests(unittest.TestCase):
    def test_identity_initialised_checkpoint_returns_its_input_and_frozen_sources_are_checked(self):
        from roi_training.train import build_model, source_hashes
        settings = dict(base_channels=4, depth=1, norm='group', up_mode='bilinear', dropout=0.)
        model = build_model(argparse.Namespace(**settings))
        torch.nn.init.zeros_(model.output_conv.weight)
        if model.output_conv.bias is not None:
            torch.nn.init.zeros_(model.output_conv.bias)
        contract = dict(source_sha256=source_hashes(), normalization=dict(kind='signed_asinh_v1', scale=1e-4, divisor=4.))
        checkpoint = dict(pipeline='roi_training_v1', model_state=model.state_dict(), args=settings,
                          contract=contract, epoch=3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'tiny.pth'
            torch.save(checkpoint, path)
            denoise, info = acc.roi_v1_denoiser(path, 'cpu')
            stack = np.stack([speckle(9), 3 * speckle(10)])
            np.testing.assert_allclose(denoise(stack, 0), stack, rtol=5e-6)
            self.assertEqual((info['checkpoint_epoch'], info['mixed_precision']), (3, False))
            contract['source_sha256']['model_unet.py'] = '0' * 64
            torch.save(checkpoint, path)
            with self.assertRaises(ValueError):
                acc.roi_v1_denoiser(path, 'cpu')
            checkpoint['pipeline'] = 'legacy'
            torch.save(checkpoint, path)
            with self.assertRaises(ValueError):
                acc.roi_v1_denoiser(path, 'cpu')


if __name__ == '__main__':
    unittest.main()
