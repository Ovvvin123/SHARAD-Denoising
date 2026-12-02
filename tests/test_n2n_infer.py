"""Noise-and-correct inference tests with stub networks, a tiny checkpoint and tiny raw IMG files."""
import argparse
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from roi_training import infer_n2n, speckle, train_n2n
from roi_training.train import build_model

try:
    from test_n2n_dataset import BAND_ROW0, COLUMNS, N2NFixture
except ImportError:                              # run as tests.test_n2n_infer from the project root
    from tests.test_n2n_dataset import BAND_ROW0, COLUMNS, N2NFixture

OFFSET = -0.118                                  # log-mean constant of the fixture table


class Zero(torch.nn.Module):
    """A network that removes nothing: f(Z) = Z."""

    def forward(self, x):
        return torch.zeros_like(x)


class Oracle(torch.nn.Module):
    """The ideal Noisier2Noise network for a known clean signal: f(Z) = (Z + alpha^2 X) / (1 + alpha^2)."""

    def __init__(self, clean, alpha):
        super().__init__()
        self.clean, self.alpha = clean, alpha

    def forward(self, x):
        return x - (x + self.alpha ** 2 * self.clean) / (1 + self.alpha ** 2)


class CorrectionTests(unittest.TestCase):
    def test_a_network_that_removes_nothing_returns_the_noisier_input(self):
        noisier = torch.randn(2, 1, 8, 8, generator=torch.Generator().manual_seed(0))
        for alpha in (1., 0.5):
            torch.testing.assert_close(infer_n2n.corrected_pass(Zero(), noisier, alpha), noisier, atol=1e-6, rtol=0)

    def test_the_ideal_network_is_corrected_to_the_clean_signal(self):
        generator = torch.Generator().manual_seed(1)
        clean = torch.randn(2, 1, 8, 8, generator=generator)
        for alpha in (1., 0.5):
            noisier = clean + torch.randn(2, 1, 8, 8, generator=generator) + alpha * torch.randn(2, 1, 8, 8, generator=generator)
            estimate = infer_n2n.corrected_pass(Oracle(clean, alpha), noisier, alpha)
            torch.testing.assert_close(estimate, clean, atol=1e-5, rtol=0)


class PoolTests(unittest.TestCase):
    def table(self):
        tracks = {f'S_{n:08d}': dict(split='val', status='own') for n in range(1, 11)}
        tracks['S_00000011'] = dict(split='val', status='substitute')
        tracks['S_00000012'] = dict(split='train', status='own')
        tracks['S_00000013'] = dict(split='test', status='own')
        return dict(tracks=tracks)

    def test_pool_is_validation_own_noise_and_never_a_sample_track(self):
        exclude = {'S_00000001', 'S_00000002'}
        pool = infer_n2n.speckle_pool(self.table(), exclude, size=6)
        self.assertEqual(len(pool), 6)
        self.assertEqual(pool, sorted(pool))
        self.assertFalse(set(pool) & (exclude | {'S_00000011', 'S_00000012', 'S_00000013'}))
        self.assertEqual(pool, infer_n2n.speckle_pool(self.table(), exclude, size=6))
        self.assertNotEqual(pool, infer_n2n.speckle_pool(self.table(), exclude, size=6, seed=1))
        with self.assertRaises(ValueError):
            infer_n2n.speckle_pool(self.table(), exclude, size=9)


class ValidationFixture(N2NFixture):
    split = 'val'

    def checkpoint(self, name='best_n2n.pth', **changes):
        args = dict(base_channels=4, depth=1, norm='group', up_mode='bilinear', dropout=0., patch_h=64, patch_w=128,
                    manifest=str(self.manifest_path), speckle_table=str(self.table_path),
                    speckle_fields=str(self.fields_dir), alpha=1.)
        model = build_model(argparse.Namespace(**args))
        torch.nn.init.zeros_(model.output_conv.weight)          # removes nothing, like an untrained run
        torch.nn.init.zeros_(model.output_conv.bias)
        contract = dict(pipeline=infer_n2n.PIPELINE, manifest_sha256=speckle._file_sha256(self.manifest_path),
                        speckle_table_sha256=speckle._file_sha256(self.table_path),
                        speckle_fields_index_sha256=speckle._file_sha256(self.fields_dir / 'index.json'),
                        log_mean_c=OFFSET, log_reference=1e-4, settings=dict(alpha=1.),
                        source_sha256=train_n2n.source_hashes())
        document = dict(pipeline=infer_n2n.PIPELINE, model_state=model.state_dict(), args=args, contract=contract,
                        epoch=3, best_selection_loss=0.14)
        for key, value in changes.items():
            if key in document:
                document[key] = value
            else:
                document['contract'] = {**document['contract'], key: value}
        path = self.root / 'run' / 'checkpoints' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(document, path)
        return path

    def by_track(self):
        return {r['track_id']: r for r in self.records}


class CheckpointTests(ValidationFixture):
    def test_checkpoint_loads_and_reports_its_validation_numbers(self):
        path = self.checkpoint()
        model, checkpoint = infer_n2n.load_model(path, 'cpu')
        self.assertFalse(model.training)
        self.assertIsNone(infer_n2n.validation_numbers(path, checkpoint))
        (self.root / 'run' / 'validation_epoch_003.json').write_text(json.dumps(
            dict(selection_loss=0.136, selection_identity_mse=0.252, selection_clean_mse=0.04)))
        numbers = infer_n2n.validation_numbers(path, checkpoint)
        self.assertEqual((numbers['epoch'], numbers['mse'], numbers['alpha']), (3, 0.136, 1.))
        self.assertAlmostEqual(numbers['noise_bound'], 0.126)
        self.assertAlmostEqual(numbers['gaussian_reference'], 0.126)
        # another alpha: the Gaussian floor is a reference only, never a bound
        half = infer_n2n.validation_numbers(path, dict(epoch=3, contract=dict(settings=dict(alpha=0.5))))
        self.assertIsNone(half['noise_bound'])
        self.assertAlmostEqual(half['gaussian_reference'], 0.252 / 1.25)
        self.assertEqual((half['alpha'], half['added_noise_mse']), (0.5, 0.252))

    def test_changed_semantics_or_inputs_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'roi_training_n2n_v1'):
            infer_n2n.load_model(self.checkpoint(pipeline='roi_training_v1'), 'cpu')
        hashes = dict(train_n2n.source_hashes())
        hashes['roi_training/speckle.py'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'differs from training'):
            infer_n2n.load_model(self.checkpoint(source_sha256=hashes), 'cpu')
        with self.assertRaisesRegex(ValueError, 'Frozen training input changed'):
            infer_n2n.load_model(self.checkpoint(speckle_table_sha256='0' * 64), 'cpu')
        hashes = dict(train_n2n.source_hashes())
        hashes['roi_training/train.py'] = '0' * 64                # not a semantic source for inference
        infer_n2n.load_model(self.checkpoint(source_sha256=hashes), 'cpu')


class CropTests(ValidationFixture):
    def crop(self, **kwargs):
        raw = self.raw[84:716, 24:376]                           # the exported ROI crop of the fixture track
        settings = dict(alpha=1., log_mean_c=OFFSET, passes=2, seed=5, patch=(64, 128), batch_size=7)
        settings.update(kwargs)
        return raw, settings

    def quiet_field(self):
        return dict(values=np.zeros((120, COLUMNS), np.float32), valid=np.ones((120, COLUMNS), bool))

    def test_with_no_noise_and_no_removal_only_the_offset_is_undone(self):
        raw, settings = self.crop()
        result = infer_n2n.denoise_crop(raw, np.ones(raw.shape, bool), self.quiet_field(), Zero(), torch.device('cpu'),
                                        **settings)
        observed = result['observed']
        with np.errstate(invalid='ignore'):
            np.testing.assert_array_equal(observed, np.isfinite(raw) & (raw > 1e-7))
        np.testing.assert_array_equal(result['estimated'], observed)
        np.testing.assert_allclose(result['denoised'][observed], raw[observed] * np.exp(-OFFSET), rtol=2e-5)
        self.assertTrue(np.isnan(result['denoised'][~observed]).all())
        self.assertEqual(result['tile_count'], len(infer_n2n.starts(632, 64, 32)) * len(infer_n2n.starts(352, 128, 64)))
        self.assertEqual(result['denoised'].dtype, np.float32)

    def test_crop_smaller_than_the_patch(self):
        raw, settings = self.crop(patch=(176, 256))
        small = raw[200:300, 100:300]
        result = infer_n2n.denoise_crop(small, np.ones(small.shape, bool), self.quiet_field(), Zero(),
                                        torch.device('cpu'), **settings)
        self.assertEqual((result['tile_count'], result['denoised'].shape), (1, (100, 200)))
        np.testing.assert_allclose(result['denoised'], small * np.exp(-OFFSET), rtol=2e-5)

    def test_measured_speckle_is_reproducible_and_averaging_shrinks_it(self):
        raw, settings = self.crop()
        field = speckle.read_speckle(self.donor)
        observed = np.ones(raw.shape, bool)

        def spread(**kwargs):
            result = infer_n2n.denoise_crop(raw, observed, field, Zero(), torch.device('cpu'), **{**settings, **kwargs})
            seen = result['estimated']
            return result, float(np.log(result['denoised'][seen] / raw[seen]).std())

        one, spread_one = spread(passes=1)
        again, _ = spread(passes=1)
        other, _ = spread(passes=1, seed=6)
        many, spread_many = spread(passes=8)
        np.testing.assert_array_equal(one['denoised'], again['denoised'])
        self.assertFalse(np.array_equal(one['denoised'], other['denoised'], equal_nan=True))
        self.assertTrue(one['estimated'][one['observed']].all())
        # The stub removes nothing, so the output still carries the added speckle: about 0.5 / sqrt(passes and overlaps).
        self.assertLess(spread_many, 0.6 * spread_one)
        self.assertLess(spread_one, 0.55)

    def test_no_measured_speckle_means_no_estimate(self):
        raw, settings = self.crop()
        field = dict(values=np.zeros((120, COLUMNS), np.float32), valid=np.zeros((120, COLUMNS), bool))
        result = infer_n2n.denoise_crop(raw, np.ones(raw.shape, bool), field, Zero(), torch.device('cpu'), **settings)
        self.assertFalse(result['estimated'].any())
        self.assertTrue(np.isnan(result['denoised']).all())

    def test_removed_statistics(self):
        rng = np.random.default_rng(0)
        clean = np.full((200, 300), 2e-4)
        raw = clean * rng.gamma(4.4, 1 / 4.4, clean.shape)
        mask = np.ones(clean.shape, bool)
        stats = infer_n2n.removed_statistics(raw, clean.astype(np.float32), mask, OFFSET)
        self.assertEqual(stats['pixels'], clean.size)
        self.assertAlmostEqual(stats['mean_ratio'], 1., delta=0.01)
        self.assertAlmostEqual(stats['removed_mean'], 1., delta=0.01)
        self.assertAlmostEqual(stats['removed_log_mean'], -0.118, delta=0.01)
        self.assertAlmostEqual(stats['removed_log_std'], 0.505, delta=0.01)
        self.assertAlmostEqual(stats['removed_db_mean'], stats['removed_log_mean'] * 10 / np.log(10), places=9)
        self.assertEqual(infer_n2n.removed_statistics(raw, clean, np.zeros(clean.shape, bool), OFFSET), dict(pixels=0))


class BlockTests(ValidationFixture):
    def test_every_variant_of_a_block_gets_the_same_speckle(self):
        path = self.checkpoint()
        with patch('roi_training.speckle.track_records', return_value=self.by_track()):
            denoise, info = infer_n2n.block_denoiser(path, exclude_tracks={self.record['track_id']}, passes=3,
                                                     device='cpu', pool_size=1)
        self.assertEqual(info['speckle_pool'], [self.donor['track_id']])
        self.assertEqual((info['passes'], info['alpha'], info['log_mean_c'], info['validation']), (3, 1., OFFSET, None))
        block = self.raw[200:264, 40:168].astype(np.float64)
        stack = np.stack([block, block * 1.5, block * (1 + 0.3 * (np.arange(64)[:, None] == 32))])
        out = denoise(stack, 11)
        self.assertEqual(out.shape, stack.shape)
        # The checkpoint removes nothing, so the output is the input times the same speckle for every variant.
        np.testing.assert_allclose(out[1] / out[0], 1.5, rtol=1e-4)
        np.testing.assert_allclose(out[2] / out[0], stack[2] / stack[0], rtol=1e-4)
        np.testing.assert_array_equal(out, denoise(stack, 11))
        self.assertFalse(np.array_equal(out, denoise(stack, 12)))
        with self.assertRaises(ValueError):
            denoise(np.zeros((1, 64, 128)), 0)

    def test_pool_needs_free_validation_tracks(self):
        path = self.checkpoint()
        with patch('roi_training.speckle.track_records', return_value=self.by_track()):
            with self.assertRaises(ValueError):
                infer_n2n.block_denoiser(path, exclude_tracks={r['track_id'] for r in self.records}, device='cpu',
                                         pool_size=1)


class NoiseShareTests(unittest.TestCase):
    """Synthetic blocks of pure native noise: what a network removes is split into its native and added share."""

    def setUp(self):
        rng = np.random.default_rng(3)
        self.blocks = 4. + .5 * rng.standard_normal((6, 48, 64))            # log power: a level plus native noise
        self.classes = ['roi_weak'] * 3 + ['pure_noise'] * 3

    @staticmethod
    def draw(rng, shape):
        return .5 * rng.standard_normal(shape), np.ones(shape, bool)

    def test_a_network_that_cannot_tell_removes_the_same_share_of_both(self):
        def remove(noisier):                                                 # half of whatever deviates from the level
            return .5 * (noisier - noisier.mean(axis=(1, 2), keepdims=True))
        result = infer_n2n.measure_noise_shares(remove, 1., self.blocks, self.classes, self.draw, passes=4, margin=8)
        self.assertEqual(list(result), ['roi_weak', 'pure_noise'])
        pure = result['pure_noise']
        self.assertEqual((pure['blocks'], pure['allowed'], pure['added']['n']), (3, .5, 3))
        for key in ('added', 'native', 'added_joint'):
            self.assertAlmostEqual(pure[key]['mean'], .5, delta=.02)
        self.assertAlmostEqual(pure['added_minus_native']['mean'], 0., delta=.02)
        self.assertNotIn('native', result['roi_weak'])                       # the native noise is only known on noise blocks
        self.assertAlmostEqual(result['roi_weak']['added']['mean'], .5, delta=.02)

    def test_a_network_that_recognises_the_added_speckle_is_exposed(self):
        def oracle(noisier):                                                 # removes exactly what was added
            return noisier - self.blocks.astype(np.float32)
        pure = infer_n2n.measure_noise_shares(oracle, .5, self.blocks, self.classes, self.draw, passes=3, margin=8)['pure_noise']
        self.assertAlmostEqual(pure['allowed'], .2)
        self.assertAlmostEqual(pure['added_joint']['mean'], 1., delta=1e-4)
        self.assertAlmostEqual(pure['native']['mean'], 0., delta=1e-4)
        self.assertAlmostEqual(pure['added_minus_native']['mean'], 1., delta=1e-4)
        self.assertAlmostEqual(pure['added']['mean'], 1., delta=.05)

    def test_pixels_without_measured_speckle_are_left_out(self):
        def half_valid(rng, shape):
            noise, valid = self.draw(rng, shape)
            valid[:, shape[1] // 2:] = False
            noise[~valid] = 50.                                             # would wreck the fit if it were used
            return noise, valid

        def remove(noisier):
            return .5 * (noisier - self.blocks.astype(np.float32).mean(axis=(1, 2), keepdims=True))
        pure = infer_n2n.measure_noise_shares(remove, 1., self.blocks, self.classes, half_valid, passes=3, margin=8)['pure_noise']
        self.assertAlmostEqual(pure['added_joint']['mean'], .5, delta=.03)
        self.assertAlmostEqual(pure['native']['mean'], .5, delta=.03)


class CheckpointShareTests(ValidationFixture):
    def test_a_checkpoint_that_removes_nothing_has_zero_shares(self):
        path = self.checkpoint()
        blocks = np.stack([self.raw[200:264, 40:168], self.raw[200:264, 168:296]]).astype(np.float64)
        with patch('roi_training.speckle.track_records', return_value=self.by_track()):
            result = infer_n2n.noise_shares(path, blocks, ['roi_weak', 'pure_noise'],
                                            exclude_tracks={self.record['track_id']}, passes=2, device='cpu', pool_size=1)
            self.assertEqual((result['alpha'], result['allowed'], result['passes']), (1., .5, 2))
            self.assertEqual(result['classes']['pure_noise']['added']['mean'], 0.)
            self.assertEqual(result['classes']['pure_noise']['native']['mean'], 0.)
            with self.assertRaises(ValueError):
                infer_n2n.noise_shares(path, np.zeros((1, 64, 128)), ['pure_noise'],
                                       exclude_tracks={self.record['track_id']}, passes=1, device='cpu', pool_size=1)


class FigureTests(unittest.TestCase):
    def test_panels_are_pixel_exact_share_a_range_and_show_the_sign(self):
        from PIL import Image
        rng = np.random.default_rng(3)
        raw = (1e-4 * rng.gamma(4.4, 1 / 4.4, (120, 400))).astype(np.float32)
        denoised = np.full(raw.shape, 1e-4, np.float32)
        denoised[:, :100] = raw[:, :100] * 2                     # brightened: negative difference
        denoised[:, 100:200] = raw[:, 100:200] / 2               # darkened: positive difference
        observed = np.ones(raw.shape, bool)
        observed[:10, :10] = False
        roi = np.ones(raw.shape, bool)
        with __import__('tempfile').TemporaryDirectory() as folder:
            path = Path(folder) / 'figure.png'
            display = infer_n2n.comparison_figure(path, raw, denoised, observed, roi, 'test', origin=(1000, 2000))
            with Image.open(path) as image:
                self.assertEqual(list(image.size), display['image_size'])
                pixels = np.asarray(image.convert('RGB')).astype(int)
        left, top = display['panel_origin_top_left']
        low, high = display['low_db'], display['high_db']
        first = pixels[top:top + 120, left:left + 400]
        expected = np.clip(np.floor((10 * np.log10(raw.astype(np.float64)) - low) / (high - low) * 256), 0, 255)
        seen = observed
        self.assertLessEqual(np.abs(first[..., 0] - expected)[seen].max(), 1)
        self.assertTrue((first[seen][:, 0] == first[seen][:, 1]).all())
        self.assertTrue((first[:10, :10] == [0xd4, 0x3f, 0x8d]).all())           # not observed
        second = pixels[top + 120 + 62:top + 240 + 62, left:left + 400]
        flat = int(np.clip(np.floor((10 * np.log10(1e-4) - low) / (high - low) * 256), 0, 255))
        self.assertLessEqual(np.abs(second[20:, 250:, 0] - flat).max(), 1)        # same range as the first panel
        third = pixels[top + 2 * (120 + 62):top + 2 * (120 + 62) + 120, left:left + 400]
        self.assertTrue((third[20:, 20:90, 2] > third[20:, 20:90, 0]).all())      # brightened: blue
        self.assertTrue((third[20:, 110:190, 0] > third[20:, 110:190, 2]).all())  # darkened: orange


class RunTests(ValidationFixture):
    def run_inference(self, tracks, out, **kwargs):
        manifest = dict(records=self.records)
        with patch('roi_training.prepare.load_manifest', return_value=manifest):
            return infer_n2n.run(self.checkpoint(), tracks, out, device='cpu', progress=lambda message: None, **kwargs)

    def test_run_writes_arrays_figure_and_report(self):
        out = self.root / 'inference'
        summary = self.run_inference([self.record['track_id']], out, passes=2)
        self.assertEqual(len(summary['records']), 1)
        report = summary['records'][0]
        self.assertEqual((report['record_id'], report['noise_track'], report['crop_shape']),
                         (self.record['id'], self.record['track_id'], [632, 352]))
        self.assertEqual(report['blocked_columns_in_crop'], 74)
        self.assertEqual(report['estimated_fraction_of_observed'], 1.)
        self.assertGreater(report['roi']['pixels'], 100000)
        self.assertEqual(sum(report[key]['pixels'] for key in ('shallow', 'middle', 'deep')), report['roi']['pixels'])
        self.assertAlmostEqual(report['roi']['mean_ratio'], np.exp(-OFFSET), delta=0.08)   # the stub removes nothing
        stem = self.record['id'].replace('/', '_')
        with np.load(out / f'{stem}.npz') as arrays:
            self.assertEqual(arrays['denoised_power'].shape, (632, 352))
            self.assertEqual(int((~arrays['usable_columns']).sum()), 74)
            np.testing.assert_array_equal(arrays['input_raw'], self.raw[84:716, 24:376])
        self.assertGreater((out / f'{stem}.png').stat().st_size, 10000)
        saved = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual((saved['model']['passes'], saved['clean_ground_truth'], saved['gain_applied']), (2, False, False))
        with self.assertRaises(FileExistsError):
            self.run_inference([self.record['track_id']], out)

    def test_only_validation_tracks_are_processed(self):
        train, _ = self.make_track(7, split='train')
        test, _ = self.make_track(8, split='test')
        self.records = self.records + [train, test]
        for track in (train['track_id'], test['track_id']):
            with self.assertRaisesRegex(ValueError, 'Only validation tracks'):
                self.run_inference([track], self.root / f'out_{track}')
        with self.assertRaisesRegex(ValueError, 'not in the training manifest'):
            self.run_inference(['S_00000099'], self.root / 'out_missing')


if __name__ == '__main__':
    unittest.main()
