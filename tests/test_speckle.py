"""Measured-speckle tests on synthetic gamma speckle and tiny raw IMG files."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from roi_training import speckle

LOOKS = 4.4            # gives ln-speckle with mean about -0.118 and standard deviation about 0.505
LEVEL = 5e-5


def make_band(seed, rows=96, columns=600):
    """Unit-mean speckle times a slowly varying floor. Returns (power, speckle)."""
    rng = np.random.default_rng(seed)
    grain = rng.gamma(LOOKS, 1 / LOOKS, (rows, columns))
    floor = LEVEL * (1 + 0.3 * np.sin(np.arange(columns) / 90))
    return grain * floor, grain


class FieldTests(unittest.TestCase):
    def test_clean_band_gives_centred_log_speckle(self):
        power, grain = make_band(1)
        field = speckle.speckle_field(power)
        valid = field['valid']
        self.assertFalse(valid[:, :speckle.GUARD].any())
        self.assertFalse(valid[:, -speckle.GUARD:].any())
        self.assertTrue(valid[:, speckle.GUARD:-speckle.GUARD].all())
        self.assertEqual(set(np.unique(field['reason'])), {speckle.USED, speckle.TRACK_END})
        truth = np.log(grain[valid])
        self.assertAlmostEqual(field['c'], truth.mean(), delta=0.01)
        self.assertAlmostEqual(float(field['values'][valid].std()), truth.std(), delta=0.01)
        self.assertAlmostEqual(float(field['values'][valid].mean(dtype=np.float64)), 0., delta=1e-6)
        self.assertTrue((field['values'][~valid] == 0).all())
        self.assertEqual(field['values'].dtype, np.float32)
        self.assertEqual((field['gap_columns'], field['dim_columns']), (0, 0))

    def test_values_are_the_log_ratio_to_the_floor_and_nothing_else(self):
        power, _ = make_band(2)
        field = speckle.speckle_field(power)
        valid = field['valid']
        expected = np.log(power / field['floor'][None, :]) - field['c']
        np.testing.assert_allclose(field['values'][valid], expected[valid], atol=1e-6)
        # The floor follows the slow along-track change and stays within a few percent of the truth.
        truth = LEVEL * (1 + 0.3 * np.sin(np.arange(power.shape[1]) / 90))
        inner = np.s_[speckle.GUARD:-speckle.GUARD]
        self.assertLess(np.abs(field['floor'][inner] / truth[inner] - 1).max(), 0.05)

    def test_zero_fill_gap_and_its_fading_edges_are_masked(self):
        power, grain = make_band(3)
        ramp = np.linspace(1, 0.02, 24)
        power[:, 276:300] *= ramp
        power[:, 320:344] *= ramp[::-1]
        power[:, 300:320] = 1e-8
        field = speckle.speckle_field(power)
        self.assertTrue((field['reason'][:, 300:320] == speckle.INVALID_DATA).all())
        self.assertFalse(field['valid'][:, 276:344].any())
        self.assertTrue(field['valid'][:, 100:230].all())
        self.assertTrue(field['valid'][:, 390:520].all())
        self.assertEqual(field['gap_columns'], 20)
        self.assertGreater(field['dim_columns'], 0)
        self.assertAlmostEqual(field['c'], np.log(grain[field['valid']]).mean(), delta=0.01)

    def test_missing_columns_are_masked_without_propagating_nan(self):
        power, _ = make_band(4)
        power[:, 400:430] = np.nan
        field = speckle.speckle_field(power)
        self.assertTrue(np.isfinite(field['values']).all())
        self.assertTrue(np.isfinite(field['floor']).all())
        self.assertFalse(field['valid'][:, 400 - speckle.GUARD:430 + speckle.GUARD].any())
        self.assertTrue(field['valid'][:, 430 + speckle.GUARD:540].all())

    def test_dim_stripe_that_never_reaches_zero_is_masked_with_guard(self):
        power, _ = make_band(5)
        power[:, 250:270] *= 0.05
        field = speckle.speckle_field(power)
        self.assertEqual((field['gap_columns'], field['dim_columns']), (0, 20))
        self.assertTrue((field['reason'][:, 250:270] == speckle.DIM_COLUMNS).all())
        self.assertTrue((field['reason'][:, 218:250] == speckle.GAP_GUARD).all())
        self.assertTrue((field['reason'][:, 270:302] == speckle.GAP_GUARD).all())
        self.assertTrue(field['valid'][:, 302:340].all())
        self.assertTrue(field['valid'][:, 180:218].all())

    def test_bright_anomaly_is_removed_with_margin_and_does_not_move_c(self):
        power, _ = make_band(6)
        clean = speckle.speckle_field(power)
        power[40:52, 300:312] *= 30
        field = speckle.speckle_field(power)
        margin = speckle.ANOMALY_MARGIN
        self.assertTrue((field['reason'][40 - margin:52 + margin, 300 - margin:312 + margin]
                         == speckle.BRIGHT_ANOMALY).all())
        self.assertTrue((field['reason'][:, 400:560] == speckle.USED).all())
        self.assertGreater(field['anomaly_peak'], 10)
        self.assertLess(clean['anomaly_peak'], speckle.ANOMALY_FACTOR)
        self.assertAlmostEqual(field['c'], clean['c'], delta=0.003)

    def test_usable_mask_removes_cells(self):
        power, _ = make_band(7)
        usable = np.ones(power.shape, bool)
        usable[:30, 100:200] = False
        field = speckle.speckle_field(power, usable)
        self.assertTrue((field['reason'][:30, 100:200] == speckle.ROI_GUARD).all())
        self.assertTrue(field['valid'][30:, 100:200].all())
        with self.assertRaises(ValueError):
            speckle.speckle_field(power, usable[:, :-1])

    def test_unusable_bands_are_refused(self):
        with self.assertRaises(ValueError):
            speckle.speckle_field(np.full((96, 600), 1e-8))
        with self.assertRaises(ValueError):
            speckle.speckle_field(make_band(8, columns=100)[0])
        with self.assertRaises(ValueError):
            speckle.running_mean(np.ones(10), 4)


class StatisticsTests(unittest.TestCase):
    def test_statistics_of_a_clean_band(self):
        field = speckle.speckle_field(make_band(9)[0])
        stats = speckle.field_statistics(field, block=(64, 128))
        self.assertAlmostEqual(stats['used_fraction'], (600 - 2 * speckle.GUARD) / 600)
        self.assertAlmostEqual(stats['track_end_fraction'], 2 * speckle.GUARD / 600)
        self.assertAlmostEqual(stats['full_block_fraction'], (536 - 128 + 1) / (600 - 128 + 1))
        self.assertEqual(stats['block_used_median'], 1.)
        self.assertLess(abs(stats['corr_along_track']), 0.02)
        self.assertLess(abs(stats['corr_vertical']), 0.02)
        self.assertAlmostEqual(stats['top60_over_bottom60'], 1., delta=0.02)
        self.assertAlmostEqual(stats['skew'], -0.5, delta=0.1)
        self.assertEqual(speckle.qc_problems(stats), [])

    def test_a_band_lower_than_the_training_block_has_no_full_block(self):
        stats = speckle.field_statistics(speckle.speckle_field(make_band(10)[0]))
        self.assertEqual((stats['full_block_fraction'], stats['block_used_median']), (0., None))
        self.assertEqual(speckle.qc_problems(stats), ['no_full_block'])

    def test_pass_limits(self):
        good = dict(c=-0.12, log_std=0.50, full_block_fraction=0.9)
        self.assertEqual(speckle.qc_problems(good), [])
        self.assertEqual(speckle.qc_problems({**good, 'c': -0.141}), ['c_out_of_range'])
        self.assertEqual(speckle.qc_problems({**good, 'log_std': 0.56}), ['log_std_out_of_range'])
        self.assertEqual(speckle.qc_problems(dict(c=0., log_std=0.4, full_block_fraction=0.)),
                         ['c_out_of_range', 'log_std_out_of_range', 'no_full_block'])


class SampleTests(unittest.TestCase):
    def setUp(self):
        self.field = speckle.speckle_field(make_band(11)[0])

    def test_block_is_a_contiguous_unflipped_piece_and_reproducible(self):
        values, valid, (y, x, h, w) = speckle.sample_block(self.field, (32, 64), np.random.default_rng(5))
        self.assertEqual((h, w), (32, 64))
        np.testing.assert_array_equal(values, self.field['values'][y:y + h, x:x + w])
        self.assertTrue(valid.all())
        again = speckle.sample_block(self.field, (32, 64), np.random.default_rng(5))
        np.testing.assert_array_equal(values, again[0])
        self.assertEqual(again[2], [y, x, h, w])
        other = speckle.sample_block(self.field, (32, 64), np.random.default_rng(6))
        self.assertNotEqual(other[2], [y, x, h, w])

    def test_needed_cells_are_covered_when_possible(self):
        usable = np.ones(self.field['valid'].shape, bool)
        usable[:, ::70] = False                       # every 64-column block now contains a hole or lies beside one
        field = speckle.speckle_field(make_band(11)[0], usable)
        need = np.zeros((32, 64), bool)
        need[:, :20] = True
        for seed in range(5):
            _, valid, _ = speckle.sample_block(field, (32, 64), np.random.default_rng(seed), need)
            self.assertTrue(valid[need].all())

    def test_request_larger_than_the_band_is_zero_padded(self):
        values, valid, crop = speckle.sample_block(self.field, (128, 700), np.random.default_rng(0))
        self.assertEqual(crop, [0, 0, 96, 600])
        self.assertTrue((values[96:] == 0).all() and (values[:, 600:] == 0).all())
        self.assertFalse(valid[96:].any() or valid[:, 600:].any())
        self.assertTrue(valid.any())

    def test_no_valid_overlap_is_an_error(self):
        need = np.zeros((128, 64), bool)
        need[100:] = True                             # only rows the band cannot supply
        with self.assertRaises(ValueError):
            speckle.sample_block(self.field, (128, 64), np.random.default_rng(0), need)
        with self.assertRaises(ValueError):
            speckle.sample_block(self.field, (32, 64), np.random.default_rng(0), np.ones((3, 3), bool))


def qc_row(track, split, status='own', c=-0.12, problems=()):
    return dict(track_id=track, split=split, status=status, problems=list(problems), c=c, log_std=0.5,
                used_fraction=0.9, rows=360, columns=1000)


class TableTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.manifest = Path(self.temp.name) / 'manifest.json'
        self.manifest.write_text('{"frozen": true}', encoding='utf-8')

    def rows(self):
        return [qc_row('S_00000001', 'train', c=-0.118), qc_row('S_00000002', 'train', c=-0.122),
                qc_row('S_00000003', 'train', 'substitute', c=-0.2, problems=['c_out_of_range']),
                qc_row('S_00000004', 'val', c=-0.5), qc_row('S_00000005', 'val', 'substitute', problems=['no_full_block']),
                qc_row('S_00000006', 'test', c=-0.5),
                dict(track_id='S_00000007', split='test', status='unusable', problems=['no_speckle_field'])]

    def test_failing_tracks_borrow_from_a_passing_track_of_the_same_split(self):
        table = speckle.build_table(self.rows(), self.manifest)
        tracks = table['tracks']
        self.assertIn(tracks['S_00000003']['substitute'], ('S_00000001', 'S_00000002'))
        self.assertEqual(tracks['S_00000005']['substitute'], 'S_00000004')
        self.assertEqual(tracks['S_00000007']['substitute'], 'S_00000006')
        self.assertIsNone(tracks['S_00000001']['substitute'])
        self.assertEqual(speckle.noise_track(table, 'S_00000001'), 'S_00000001')
        self.assertEqual(speckle.noise_track(table, 'S_00000005'), 'S_00000004')
        again = speckle.build_table(list(reversed(self.rows())), self.manifest)
        self.assertEqual(again['tracks'], tracks)
        self.assertEqual(table['counts']['test'], {'own': 1, 'unusable': 1})

    def test_constant_uses_passing_training_tracks_only(self):
        table = speckle.build_table(self.rows(), self.manifest)
        self.assertAlmostEqual(table['log_mean_c'], -0.12)
        self.assertAlmostEqual(table['log_mean_c_cell_weighted'], -0.12)

    def test_a_split_without_a_passing_track_is_an_error(self):
        rows = [qc_row('S_00000001', 'train'), qc_row('S_00000002', 'val', 'substitute', problems=['c_out_of_range'])]
        with self.assertRaises(ValueError):
            speckle.build_table(rows, self.manifest)
        with self.assertRaises(ValueError):
            speckle.build_table([qc_row('S_00000001', 'val')], self.manifest)

    def test_table_is_tied_to_its_manifest(self):
        path = Path(self.temp.name) / 'table.json'
        speckle._write_json(path, speckle.build_table(self.rows(), self.manifest))
        self.assertEqual(speckle.load_table(path, self.manifest)['schema'], speckle.SCHEMA)
        self.manifest.write_text('{"frozen": false}', encoding='utf-8')
        with self.assertRaises(ValueError):
            speckle.load_table(path, self.manifest)
        path.write_text('{"schema": "other"}', encoding='utf-8')
        with self.assertRaises(ValueError):
            speckle.load_table(path)


class TrackTests(unittest.TestCase):
    """Reading through roi_training.dataset.read_background from tiny raw IMG files."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / 'manifest.json'
        self.manifest.write_text('{}', encoding='utf-8')

    def record(self, number, split, rows=2000, columns=400, regions=(), blank=False):
        track = f'S_{number:08d}'
        rng = np.random.default_rng(number)
        raw = (LEVEL * rng.gamma(LOOKS, 1 / LOOKS, (rows, columns))).astype('<f4')
        if blank:
            raw[int(rows * 0.9):] = 1e-8
        img, lbl = self.root / f'{track}.IMG', self.root / f'{track}.LBL'
        img.write_bytes(raw.tobytes())
        lbl.write_text(f'^IMAGE = "{img.name}"\nLINES = {rows}\nLINE_SAMPLES = {columns}\n'
                       'SAMPLE_TYPE = PC_REAL\nSAMPLE_BITS = 32\n')
        return dict(id=f'{track}/r1', track_id=track, split=split, source_lbl=str(lbl), source_img=str(img),
                    original_shape=[rows, columns], regions=list(regions)), raw

    def test_field_comes_from_the_bottom_tenth(self):
        record, raw = self.record(1, 'train')
        field = speckle.read_speckle(record)
        self.assertEqual(field['row0'], 1800)
        self.assertEqual(field['values'].shape, (200, 400))
        valid = field['valid']
        expected = np.log(raw[1800:].astype(np.float64) / field['floor'][None, :]) - field['c']
        np.testing.assert_allclose(field['values'][valid], expected[valid], atol=1e-6)

    def test_guarded_roi_is_not_noise(self):
        region = dict(id='r1', x0=150, x1=250, top=[[150, 900], [249, 900]], bottom=[[150, 1850], [249, 1850]])
        record, _ = self.record(2, 'train', regions=[region])
        reason = speckle.read_speckle(record)['reason']
        self.assertTrue((reason[:82, 118:282] == speckle.ROI_GUARD).all())      # ROI bottom 1850 plus a 32-row guard
        self.assertTrue((reason[82:, 118:282] == speckle.USED).all())
        self.assertTrue((reason[:, 60:118] == speckle.USED).all())

    def test_quality_rows(self):
        good = speckle.qc_track(self.record(3, 'train')[0])
        self.assertEqual((good['status'], good['problems']), ('own', []))
        self.assertAlmostEqual(good['log_std'], 0.505, delta=0.01)
        narrow = speckle.qc_track(self.record(4, 'val', columns=300)[0])
        self.assertEqual((narrow['status'], narrow['problems']), ('substitute', ['no_full_block']))
        blank = speckle.qc_track(self.record(5, 'test', blank=True)[0])
        self.assertEqual((blank['status'], blank['problems']), ('unusable', ['no_speckle_field']))
        self.assertNotIn('c', blank)

    def test_run_writes_table_csv_summary_and_refuses_a_used_directory(self):
        records = {r['track_id']: r for r in (
            self.record(11, 'train')[0], self.record(12, 'train', columns=300)[0], self.record(13, 'val')[0],
            self.record(14, 'test')[0], self.record(15, 'test', blank=True)[0])}
        out = self.root / 'qc'
        with patch('roi_training.speckle.track_records', return_value=records):
            rows, table = speckle.run_qc(self.manifest, out, progress=lambda message: None)
            with self.assertRaises(FileExistsError):
                speckle.run_qc(self.manifest, out)
        self.assertEqual([row['status'] for row in rows], ['own', 'substitute', 'own', 'own', 'unusable'])
        self.assertEqual(table['tracks']['S_00000012']['substitute'], 'S_00000011')
        self.assertEqual(table['tracks']['S_00000015']['substitute'], 'S_00000014')
        self.assertAlmostEqual(table['log_mean_c'], rows[0]['c'])
        self.assertEqual(speckle.load_table(out / 'speckle_table.json', self.manifest)['counts']['train'],
                         {'own': 1, 'substitute': 1})
        with open(out / 'speckle_qc.csv', encoding='utf-8', newline='') as handle:
            lines = list(csv.DictReader(handle))
        self.assertEqual([line['track_id'] for line in lines], sorted(records))
        self.assertEqual(lines[1]['problems'], 'no_full_block')
        self.assertEqual(lines[4]['c'], '')
        summary = (out / 'summary.md').read_text(encoding='utf-8')
        self.assertIn('S_00000012', summary)
        self.assertIn('取不出完整的一块噪声', summary)
        self.assertIn('上下相邻两格的相关系数', summary)
        self.assertGreater((out / 'histograms.png').stat().st_size, 1000)
        json.loads((out / 'speckle_table.json').read_text(encoding='utf-8'))

    def test_figure_is_native_resolution_and_refuses_test_tracks(self):
        from PIL import Image
        first, raw = self.record(21, 'val')
        records = {r['track_id']: r for r in (first, self.record(22, 'test')[0])}
        out = self.root / 'figures' / 'band.png'
        with patch('roi_training.speckle.track_records', return_value=records):
            speckle.main(['figure', '--manifest', str(self.manifest), '--track', 'S_00000021', '--out', str(out)])
            with self.assertRaises(FileExistsError):
                speckle.main(['figure', '--manifest', str(self.manifest), '--track', 'S_00000021', '--out', str(out)])
            with self.assertRaises(SystemExit):
                speckle.main(['figure', '--manifest', str(self.manifest), '--track', 'S_00000022',
                              '--out', str(self.root / 'figures' / 'test.png')])
        with Image.open(out) as image:
            self.assertEqual(image.size, (170 + 400 + 250, 70 + 3 * 200 + 2 * 62 + 56))
            pixels = np.asarray(image.convert('RGB')).astype(int)
        # First panel: one image pixel per sample, grey level set by 10*log10(P) over a 20 dB range.
        band = raw[1800:].astype(np.float64)
        decibel = 10 * np.log10(band)
        low = 10 * np.log10(np.median(speckle.read_speckle(first)['floor'])) - 10
        expected = np.clip(np.floor((decibel - low) / 20 * 256), 0, 255)
        panel = pixels[70:270, 170:570]
        self.assertTrue((panel[..., 0] == panel[..., 1]).all() and (panel[..., 1] == panel[..., 2]).all())
        self.assertLessEqual(np.abs(panel[..., 0] - expected).max(), 1)


if __name__ == '__main__':
    unittest.main()
