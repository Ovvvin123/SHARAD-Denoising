"""Log-domain Noisier2Noise dataset tests on tiny raw IMG files and real exported coordinates."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from roi_editor.export import export_annotation
from roi_training import dataset_n2n as n2n
from roi_training import speckle

LOOKS, LEVEL = 4.4, 5e-5
ROWS, COLUMNS, BAND_ROW0 = 1200, 400, 1080
STRIPE = slice(200, 210)                      # dim in every row; blocks columns 168..241
BLOCKED = slice(200 - speckle.GUARD, 210 + speckle.GUARD)


class N2NFixture(unittest.TestCase):
    split = 'train'

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest_path = self.root / 'manifest.json'
        self.manifest_path.write_text('{"frozen": true}', encoding='utf-8')
        self.region = dict(id='r1', x0=40, x1=360, top=[[40, 100], [359, 100]], bottom=[[40, 700], [359, 700]])
        self.record, self.raw = self.make_track(1)
        self.donor, self.donor_raw = self.make_track(2, stripe=False)
        self.records = [self.record, self.donor]
        self.table_path = self.root / 'table.json'
        self.fields_dir = self.root / 'fields'
        self.write_table()
        self.write_fields(self.fields_dir)

    def make_track(self, number, stripe=True, region=None, split=None):
        track, split = f'S_{number:08d}', split or self.split
        rng = np.random.default_rng(number)
        layers = 1 + 2 * (np.sin(np.arange(ROWS)[:, None] / 9) > 0.6)
        layers[BAND_ROW0:] = 1
        raw = (LEVEL * layers * rng.gamma(LOOKS, 1 / LOOKS, (ROWS, COLUMNS))).astype(np.float32)
        if stripe:
            raw[:, STRIPE] *= 0.05
        raw[90:95, 60:65] = 1e-8                # zero fill in the context above the ROI
        raw[92, 100] = np.nan                   # missing sample in the context
        raw[300, 80] = 1e-9                     # zero-like sample inside the ROI
        img, lbl = self.root / f'{track}.IMG', self.root / f'{track}.LBL'
        img.write_bytes(raw.astype('<f4').tobytes())
        lbl.write_text(f'^IMAGE = "{img.name}"\nLINES = {ROWS}\nLINE_SAMPLES = {COLUMNS}\n'
                       'SAMPLE_TYPE = PC_REAL\nSAMPLE_BITS = 32\n')
        region = region or self.region
        exported = export_annotation(raw, track, split, lbl, [region], self.root / 'exports', context_padding=16,
                                     detector={'connection': {'gap_intervals': [[60, 70]]}},
                                     annotation_status='automatic_unreviewed', reviewed=False)
        target = Path(exported['output_dir'])
        annotation = json.loads((target / 'annotation.json').read_text())
        record = dict(id=f'{track}/r1', track_id=track, split=split, region_id='r1',
                      npz_path=str(target / 'region_001.npz'), annotation_path=str(target / 'annotation.json'),
                      source_lbl=str(lbl), source_img=str(img), shape=annotation['exports'][0]['shape'],
                      original_shape=[ROWS, COLUMNS], regions=[region])
        return record, raw

    def write_table(self, borrow=False, source_hash=None):
        tracks = {r['track_id']: dict(split=r['split'], status='own', problems=[], substitute=None) for r in self.records}
        if borrow:
            tracks[self.record['track_id']].update(status='substitute', problems=['no_full_block'],
                                                   substitute=self.donor['track_id'])
        table = dict(schema=speckle.SCHEMA, manifest_sha256=speckle._file_sha256(self.manifest_path),
                     speckle_source_sha256=source_hash or speckle._file_sha256(n2n.SPECKLE_SOURCE),
                     log_mean_c=-0.118, tracks=tracks)
        self.table_path.write_text(json.dumps(table), encoding='utf-8')

    def write_fields(self, out_dir, **kwargs):
        by_track = {r['track_id']: r for r in self.records}
        with patch('roi_training.speckle.track_records', return_value=by_track):
            return n2n.write_fields(self.manifest_path, self.table_path, out_dir, progress=lambda message: None, **kwargs)

    def dataset(self, records=None, patch_h=64, patch_w=128, **kwargs):
        manifest = dict(records=records or [self.record],
                        normalization=dict(kind='signed_asinh_v1', scale=.1, divisor=3., fitted_split='train'))
        with patch('roi_training.dataset.load_manifest', return_value=manifest):
            return n2n.N2NPatchDataset(self.manifest_path, self.table_path, self.fields_dir, split='train',
                                       patch_h=patch_h, patch_w=patch_w, **kwargs)


class FieldStoreTests(N2NFixture):
    def test_packed_field_rebuilds_exactly(self):
        field = speckle.read_speckle(self.record)
        path = self.root / 'one.npz'
        np.savez_compressed(path, **n2n.pack_field(field))
        with np.load(path) as arrays:
            rebuilt = n2n.unpack_field(arrays, self.record)
        np.testing.assert_array_equal(rebuilt['values'], field['values'])
        np.testing.assert_array_equal(rebuilt['valid'], field['valid'])
        self.assertEqual((rebuilt['row0'], rebuilt['c']), (BAND_ROW0, field['c']))
        self.assertEqual(rebuilt['values'].dtype, np.float32)
        with self.assertRaises(ValueError):
            with np.load(path) as arrays:
                n2n.unpack_field(arrays, dict(self.record, original_shape=[ROWS + 10, COLUMNS]))

    def test_blocked_columns_are_the_stripe_and_its_guard_but_not_the_track_ends(self):
        blocked = n2n.blocked_columns(speckle.read_speckle(self.record))
        expected = np.zeros(COLUMNS, bool)
        expected[BLOCKED] = True
        np.testing.assert_array_equal(blocked, expected)
        self.assertFalse(n2n.blocked_columns(speckle.read_speckle(self.donor)).any())

    def test_zero_fill_columns_are_blocked_with_guard(self):
        raw = self.donor_raw.copy()
        raw[:, 300:306] = 1e-8
        Path(self.donor['source_img']).write_bytes(raw.astype('<f4').tobytes())
        blocked = n2n.blocked_columns(speckle.read_speckle(self.donor))
        self.assertTrue(blocked[300 - speckle.GUARD:306 + speckle.GUARD].all())
        self.assertFalse(blocked[:300 - speckle.GUARD].any() or blocked[306 + speckle.GUARD:].any())

    def test_store_is_tied_to_table_manifest_and_speckle_rules(self):
        index = json.loads((self.fields_dir / 'index.json').read_text(encoding='utf-8'))
        self.assertEqual(sorted(index['tracks']), [r['track_id'] for r in self.records])
        self.assertEqual(index['speckle_table_sha256'], speckle._file_sha256(self.table_path))
        by_track = {r['track_id']: r for r in self.records}
        store = n2n.SpeckleFields(self.fields_dir, self.table_path, self.manifest_path, by_track)
        field = speckle.read_speckle(self.donor)
        np.testing.assert_array_equal(store.field(self.donor['track_id'])['values'], field['values'])
        with self.assertRaises(FileExistsError):
            self.write_fields(self.fields_dir)
        self.write_table(source_hash='0' * 64)        # speckle.py no longer matches the table
        with self.assertRaisesRegex(ValueError, 'changed since'):
            self.write_fields(self.root / 'fields2')
        with self.assertRaisesRegex(ValueError, 'different table'):
            n2n.SpeckleFields(self.fields_dir, self.table_path, self.manifest_path, by_track)

    def test_table_and_manifest_must_list_the_same_tracks(self):
        with patch('roi_training.speckle.track_records', return_value={self.record['track_id']: self.record}):
            with self.assertRaisesRegex(ValueError, 'different tracks'):
                n2n.write_fields(self.manifest_path, self.table_path, self.root / 'fields3')


class DatasetTests(N2NFixture):
    def crop(self, item, raw):
        x0, y0, x1, y1 = map(int, item['crop_xyxy_original'])
        return raw[y0:y1, x0:x1].astype(np.float64), (x0, y0, x1, y1)

    def test_target_is_the_fixed_log_and_noise_is_one_measured_block(self):
        ds = self.dataset(training=False)
        field = speckle.read_speckle(self.record)
        self.assertEqual(len(ds), 9)
        for index in range(len(ds)):
            item = ds[index]
            raw, (x0, y0, x1, y1) = self.crop(item, self.raw)
            h, w = raw.shape
            observed = item['observation_valid_mask'][0].numpy()[:h, :w]
            with np.errstate(invalid='ignore'):
                np.testing.assert_array_equal(observed, np.isfinite(raw) & (raw > 1e-7))
            target = item['reflection'][0].numpy()[:h, :w]
            np.testing.assert_allclose(target[observed], np.log(raw[observed] / 1e-4), rtol=1e-6, atol=1e-6)
            self.assertTrue((target[~observed] == 0).all())
            row, column, height, width = map(int, item['noise_crop_yxhw'])
            block = field['values'][row - BAND_ROW0:row - BAND_ROW0 + height, column:column + width]
            added = (item['noisy'] - item['reflection'])[0].numpy()[:h, :w]
            np.testing.assert_allclose(added, block, atol=5e-6)
            self.assertEqual(float(item['alpha']), 1.)
            self.assertEqual(item['noise_track'], self.record['track_id'])
            self.assertEqual(item['noisy'].dtype, torch.float32)

    def test_supervision_needs_observation_measured_noise_and_a_usable_column(self):
        ds = self.dataset(training=False, bridge_weight=.25, context_weight=.05)
        field = speckle.read_speckle(self.record)
        seen_blocked = seen_bridge = seen_context = 0
        for index in range(len(ds)):
            item = ds[index]
            raw, (x0, y0, x1, y1) = self.crop(item, self.raw)
            h, w = raw.shape
            valid, roi, bridge, observed = (item[key][0].numpy()[:h, :w] for key in
                                            ('valid_mask', 'roi_mask', 'bridge_mask', 'observation_valid_mask'))
            weight = item['loss_weight'][0].numpy()[:h, :w]
            row, column, height, width = map(int, item['noise_crop_yxhw'])
            noise_valid = field['valid'][row - BAND_ROW0:row - BAND_ROW0 + height, column:column + width]
            usable = np.ones(COLUMNS, bool)
            usable[BLOCKED] = False
            np.testing.assert_array_equal(valid, observed & noise_valid & usable[x0:x1][None, :])
            self.assertFalse((roi & ~valid).any() or (bridge & ~roi).any())
            np.testing.assert_array_equal(weight[roi & ~bridge], 1.)
            np.testing.assert_allclose(weight[bridge], .25)
            np.testing.assert_allclose(weight[valid & ~roi], .05)
            self.assertTrue((weight[~valid] == 0).all())
            inside = np.zeros((h, w), bool)                       # annotated ROI rows and columns
            inside[max(100 - y0, 0):max(700 - y0, 0), max(40 - x0, 0):max(360 - x0, 0)] = True
            np.testing.assert_array_equal(roi, inside & valid)
            self.assertTrue(((item['depth_bin'][0].numpy()[:h, :w] >= 0) == roi).all())
            seen_blocked += int((~usable[x0:x1]).sum())
            seen_bridge += int(bridge.sum())
            seen_context += int((valid & ~roi).sum())
        self.assertGreater(min(seen_blocked, seen_bridge, seen_context), 0)

    def test_zero_like_sample_inside_the_roi_is_dropped_not_fatal(self):
        ds = self.dataset(training=False)
        data = ds.load_record(0)
        y, x = 300 - int(data['bbox'][1]), 80 - int(data['bbox'][0])
        self.assertFalse(data['valid'][y, x] or data['roi'][y, x])
        self.assertEqual(data['depth_bin'][y, x], -1)
        self.assertTrue(data['roi'][y, x + 1])

    def test_anchors_avoid_blocked_columns(self):
        for kwargs in (dict(training=False), dict(training=True, epoch_size=60)):
            ds = self.dataset(**kwargs)
            x_origin = int(ds.load_record(0)['bbox'][0])
            for index in range(len(ds)):
                anchor_x = ds._crop_spec(index)['anchor'][1] + x_origin
                self.assertFalse(BLOCKED.start <= anchor_x < BLOCKED.stop)

    def test_validation_is_reproducible_and_training_changes_with_the_epoch(self):
        ds = self.dataset(training=False)
        manifest = ds.evaluation_manifest()
        for index in range(len(ds)):
            a, b = ds[index], ds[index]
            self.assertTrue(torch.equal(a['noisy'], b['noisy']))
            self.assertEqual((a['stratum'], a['noise_seed']), (index // 3, manifest[index]['noise_seed']))
        train = self.dataset(training=True, epoch_size=6)
        first = [train[i] for i in range(6)]
        self.assertEqual([item['stratum'] for item in first], [0, 1, 2, 0, 1, 2])
        self.assertTrue(torch.equal(first[0]['noisy'], train[0]['noisy']))
        train.set_epoch(1)
        self.assertNotEqual(first[0]['noise_seed'], train[0]['noise_seed'])
        self.assertTrue(all(float(item['loss_weight'].sum()) > 0 for item in first))

    def test_alpha_scales_the_added_noise_only(self):
        one, half = self.dataset(training=False), self.dataset(training=False, alpha=.5)
        for index in (0, 4, 8):
            a, b = one[index], half[index]
            self.assertTrue(torch.equal(a['reflection'], b['reflection']))
            np.testing.assert_allclose((b['noisy'] - b['reflection']).numpy(),
                                       .5 * (a['noisy'] - a['reflection']).numpy(), atol=5e-6)
            self.assertEqual(float(b['alpha']), .5)

    def test_borrowed_noise_comes_from_the_substitute_but_blocked_columns_stay_the_tracks_own(self):
        self.write_table(borrow=True)
        fields = self.root / 'fields_borrowed'
        self.write_fields(fields)
        self.fields_dir = fields
        ds = self.dataset(records=[self.record, self.donor], training=False)
        donor = speckle.read_speckle(self.donor)
        self.assertEqual(ds[9]['noise_track'], self.donor['track_id'])          # the donor uses its own noise
        for index in range(9):
            item = ds[index]
            self.assertEqual((item['track_id'], item['noise_track']), (self.record['track_id'], self.donor['track_id']))
            raw, (x0, y0, x1, y1) = self.crop(item, self.raw)
            h, w = raw.shape
            row, column, height, width = map(int, item['noise_crop_yxhw'])
            block = donor['values'][row - BAND_ROW0:row - BAND_ROW0 + height, column:column + width]
            np.testing.assert_allclose((item['noisy'] - item['reflection'])[0].numpy()[:h, :w], block, atol=5e-6)
            usable = np.ones(COLUMNS, bool)
            usable[BLOCKED] = False
            self.assertFalse(item['valid_mask'][0].numpy()[:h, :w][:, ~usable[x0:x1]].any())

    def test_baseline_noise_arguments_and_bad_alpha_are_refused(self):
        with self.assertRaises(TypeError):
            self.dataset(alpha_min=.5)
        with self.assertRaises(TypeError):
            self.dataset(noise_scale=5.)
        for alpha in (0., -1., float('nan')):
            with self.assertRaises(ValueError):
                self.dataset(alpha=alpha)

    def test_padding_is_invalid(self):
        item = self.dataset(training=False, patch_h=700, patch_w=400, val_columns=1)[0]
        self.assertEqual(tuple(item['noisy'].shape), (1, 700, 400))
        self.assertFalse(item['valid_mask'][:, 632:, :].any() or item['valid_mask'][:, :, 352:].any())
        self.assertTrue((item['depth_bin'][:, 632:, :] == -1).all())
        self.assertTrue((item['reflection'][:, 632:, :] == 0).all())
        self.assertTrue((item['noisy'][:, 632:, :] == 0).all())

    def test_region_inside_blocked_columns_is_reported_as_empty(self):
        region = dict(id='r1', x0=180, x1=230, top=[[180, 100], [229, 100]], bottom=[[180, 700], [229, 700]])
        record, _ = self.make_track(3, region=region)
        self.records = [self.record, self.donor, record]
        self.write_table()
        self.fields_dir = self.root / 'fields_three'
        self.write_fields(self.fields_dir)
        ds = self.dataset(records=[self.record, record], training=False)
        with self.assertRaisesRegex(ValueError, 'Empty ROI'):
            ds.load_record(1)
        manifest = dict(records=[self.record, record],
                        normalization=dict(kind='signed_asinh_v1', scale=.1, divisor=3., fitted_split='train'))
        with patch('roi_training.dataset.load_manifest', return_value=manifest):
            report = n2n.audit(self.manifest_path, self.table_path, self.fields_dir, splits=('train',),
                               progress=lambda message: None)
        self.assertFalse(report['passed'])
        self.assertEqual({issue['record'] for issue in report['issues']}, {record['id']})
        summary = report['splits']['train']
        self.assertEqual((summary['records'], summary['patches'], summary['patches_read']), (2, 18, 9))
        self.assertEqual(summary['records_with_blocked_columns'], {self.record['id']: BLOCKED.stop - BLOCKED.start})
        self.assertAlmostEqual(summary['added_noise_mean_square'], 0.255, delta=0.03)
        self.assertAlmostEqual(summary['added_noise_mean'], 0., delta=0.03)


if __name__ == '__main__':
    unittest.main()
