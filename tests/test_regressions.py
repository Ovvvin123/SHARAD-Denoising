import argparse
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
import data_process as dp
from dataset import RadarPatchDataset
from infer_full_image import get_window_starts, infer_full_matrix
from project_denoised_to_rgram import project_to_original, load_margin_surface
from metrics import compute_batch_metrics, update_running_sums, finalize_running_sums
from train_unet import save_checkpoint, load_checkpoint, run_epoch
from split_dataset import split_groups, check_no_track_leakage
from top_correct import shift_with_fill


class ZeroNoise(torch.nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


class RegressionTests(unittest.TestCase):
    def test_surface_peak_and_missing_column(self):
        img = np.zeros((40, 2), np.float32)
        img[28, 0] = 10
        img[:, 1] = np.nan
        np.testing.assert_array_equal(dp.pick_surface_from_data(img), [28, -1])
        ref, mask = dp.extract_reflection_matrix(img, np.array([28, -1]), 2, 7)
        self.assertFalse(mask[:, 1].any())

    def test_extraction_finite_and_projection(self):
        raw = np.arange(60, dtype=np.float32).reshape(20, 3)
        raw[6, 0] = np.nan
        surface = np.array([2, 4, 17])
        ref, mask = dp.extract_reflection_matrix(raw, surface, 2, 7)
        projected, _, pm = project_to_original(raw, np.nan_to_num(ref), surface, 2, valid_mask=mask)
        np.testing.assert_array_equal(projected, raw)
        self.assertFalse(pm[6, 0])
        with self.assertRaises(ValueError):
            project_to_original(raw, ref[:, :2], surface, 2)
        with self.assertRaises(ValueError):
            load_margin_surface(None)

    def test_window_coverage_and_short_width(self):
        for width in (1, 15, 256, 257, 1000):
            covered = np.zeros(width, bool)
            for x in get_window_starts(width, 256, 64):
                covered[x : x + 256] = True
            self.assertTrue(covered.all())
        for overlap in (-1, 256):
            with self.assertRaises(ValueError):
                get_window_starts(1000, 256, overlap)

    def test_identity_inference_preserves_normalized_values(self):
        x = np.arange(105, dtype=np.float32).reshape(7, 15) / 1000
        result = infer_full_matrix(x, ZeroNoise(), torch.device('cpu'), 0.0, 0.2, 8, 8, 2, 2, False)
        np.testing.assert_allclose(result['denoised_norm'], result['reflection_norm'], atol=1e-7)
        self.assertTrue((result['weight_sum'] > 0).all())

    def test_dataset_mask_before_clean_and_short_tracks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ref = np.ones((3, 5), np.float32)
            ref[0, 0] = np.nan
            mask = np.ones_like(ref, bool)
            mask[1, 1] = False
            nm = mask.copy()
            nm[2, 2] = False
            np.savez(root / 'sample.npz', reflection=ref, noise=np.zeros_like(ref), mask=mask, noise_mask=nm)
            (root / 'split.json').write_text(json.dumps({'files': {'val': ['sample.npz']}}))
            (root / 'norm.json').write_text(json.dumps({'recommended_log1p_norm': {'p1': 0, 'p99': 2}}))
            ds = RadarPatchDataset(
                root,
                root / 'split.json',
                root / 'norm.json',
                split='val',
                patch_h=4,
                patch_w=8,
                epoch_size=1,
                verbose=False,
            )
            item = ds[0]
            m = item['mask'][0].numpy()
            self.assertEqual(m[0, 0], 0)
            self.assertEqual(m[1, 1], 0)
            self.assertEqual(m[2, 2], 0)
            self.assertFalse(m[3].any())
            self.assertFalse(m[:, 5:].any())
            self.assertTrue(torch.isfinite(item['noisy']).all())

    def test_empty_crops_remain_masked_and_keep_evaluation_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ref = np.ones((3, 12), np.float32)
            mask = np.zeros_like(ref, bool)
            mask[:, 8:] = True
            np.savez(root / 'sample.npz', reflection=ref, noise=ref, mask=mask)
            (root / 'split.json').write_text(json.dumps({'files': {'val': ['sample.npz']}}))
            (root / 'norm.json').write_text(json.dumps({'recommended_log1p_norm': {'p1': 0, 'p99': 2}}))
            ds = RadarPatchDataset(
                root,
                root / 'split.json',
                root / 'norm.json',
                split='val',
                patch_h=4,
                patch_w=4,
                epoch_size=3,
                verbose=False,
            )
            self.assertEqual([v['crop'][1] for v in ds.evaluation_manifest()], [0, 4, 8])
            for i in (0, 1):
                for key in ('noisy', 'reflection', 'mask'):
                    self.assertEqual(torch.count_nonzero(ds[i][key]).item(), 0)
            self.assertEqual(ds[2]['mask'].sum().item(), 12)

    def test_empty_batches_skip_optimizer_and_do_not_change_metrics(self):
        model = torch.nn.Conv2d(1, 1, 1, bias=False)
        torch.nn.init.constant_(model.weight, 0.25)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        args = argparse.Namespace(amp=False, grad_clip=1.0, epochs=1)
        x = torch.ones(1, 1, 2, 2)
        t = x * 0.5
        empty = dict(noisy=x * 0, reflection=x * 0, mask=x * 0)
        valid = dict(noisy=x, reflection=t, mask=x)
        before = model.weight.detach().clone()
        with self.assertRaisesRegex(ValueError, 'empty evaluation'):
            run_epoch(model, [empty], torch.device('cpu'), args, optimizer=optimizer, scaler=scaler)
        torch.testing.assert_close(model.weight, before)
        self.assertFalse(optimizer.state)
        result = run_epoch(model, [empty, valid, empty], torch.device('cpu'), args)
        expected = compute_batch_metrics(x - model(x), t, x, x)
        self.assertEqual(result['valid_pixels'], 4)
        self.assertAlmostEqual(result['psnr'], expected['psnr'])

    def test_uniform_crops_span_whole_width(self):
        ds = RadarPatchDataset.__new__(RadarPatchDataset)
        ds.records = [{}] * 2
        ds.patch_h, ds.patch_w, ds.random_sampling, ds.epoch_size = 8, 10, False, 8
        self.assertEqual([ds._choose_crop(8, 100, i)[1] for i in (0, 2, 4, 6)], [0, 30, 60, 90])

    def test_metrics_independent_of_batch_partition(self):
        target = torch.zeros(4, 1, 2, 2)
        pred = torch.arange(16).reshape(4, 1, 2, 2).float() / 100
        mask = torch.ones_like(target)
        mask[0, 0, 0, 0] = 0
        whole = compute_batch_metrics(pred, target, pred, mask)
        sums = {}
        for i in range(4):
            update_running_sums(
                sums,
                compute_batch_metrics(pred[i : i + 1], target[i : i + 1], pred[i : i + 1], mask[i : i + 1]),
            )
        part = finalize_running_sums(sums)
        self.assertAlmostEqual(whole['psnr'], part['psnr'], places=7)
        self.assertAlmostEqual(whole['mae'], part['mae'], places=7)

    def test_checkpoint_contract_and_rng(self):
        with tempfile.TemporaryDirectory() as temp:
            model = torch.nn.Conv2d(1, 1, 1)
            optimizer = torch.optim.AdamW(model.parameters())
            scaler = torch.amp.GradScaler('cuda', enabled=False)
            args = argparse.Namespace()
            contract = {'normalization': {'p1': 0, 'p99': 1}, 'version': 2}
            path = Path(temp) / 'last.pth'
            save_checkpoint(path, model, optimizer, scaler, 5, 0.00294, args, contract=contract)
            expected = np.random.rand()
            ckpt = load_checkpoint(path, model, optimizer, scaler, torch.device('cpu'), contract=contract)
            self.assertEqual(ckpt['best_val_loss'], 0.00294)
            self.assertEqual(np.random.rand(), expected)
            with self.assertRaises(ValueError):
                load_checkpoint(path, model, optimizer, scaler, torch.device('cpu'), contract={})

    def test_no_circular_wrap(self):
        col = np.array([0, 0, 9.0])
        shifted = shift_with_fill(col, 1)
        self.assertTrue(np.isnan(shifted[0]))
        self.assertNotIn(9, shifted)

    def test_group_split_never_breaks_track(self):
        groups = {str(i): [{'track_id': str(i), 'file': str(i)}] for i in range(10)}
        splits = split_groups(groups, 0.7, 0.15, 0.15, 42)
        self.assertFalse(check_no_track_leakage(splits)[0])
        with self.assertRaises(ValueError):
            split_groups({'one': [{'track_id': 'one'}] * 3}, 0.7, 0.15, 0.15, 42)


if __name__ == '__main__':
    unittest.main()
