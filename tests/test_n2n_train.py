"""Noisier2Noise trainer tests: loss, the ground-truth-free error conversion and one epoch."""
import argparse
import unittest

import torch

from roi_training import train, train_n2n
from roi_training.train_n2n import N2NAccumulator, run_epoch, weighted_mse_loss


class ConstantModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(0.))

    def forward(self, x):
        return torch.ones_like(x) * self.value


class OverflowGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value * 0

    @staticmethod
    def backward(ctx, grad):
        return torch.full_like(grad, float('inf'))


class OverflowModel(ConstantModel):
    def forward(self, x):
        return torch.ones_like(x) * OverflowGradient.apply(self.value)


def batch():
    x = torch.tensor([[[[1., 3.]]]])
    valid = torch.ones_like(x, dtype=torch.bool)
    return dict(noisy=x, reflection=torch.zeros_like(x), valid_mask=valid, roi_mask=valid,
                loss_weight=torch.tensor([[[[1., .1]]]]), depth_bin=torch.tensor([[[[0, 1]]]]),
                roi_fraction=torch.tensor([1.]))


def scene(seed=0, sigma=0.5, shape=(1, 1, 300, 400)):
    """Clean signal X, observation Y = X + M and noisier input Z = Y + N with exchangeable M and N."""
    generator = torch.Generator().manual_seed(seed)
    rows = torch.arange(shape[2], dtype=torch.float32)[:, None]
    clean = (torch.sin(rows / 7) + rows / 150).expand(shape[2], shape[3])[None, None].clone()
    native, added = (sigma * torch.randn(shape, generator=generator) for _ in range(2))
    observed = clean + native
    return clean, observed, observed + added


def measure(pred, observed, noisy, alpha=1., weight=None, bins=None):
    valid = torch.ones_like(observed, dtype=torch.bool)
    weight = torch.ones_like(observed) if weight is None else weight
    bins = torch.zeros_like(observed, dtype=torch.long) if bins is None else bins
    accumulator = N2NAccumulator(alpha)
    accumulator.update(pred, observed, noisy, valid, valid, weight, bins)
    return accumulator.compute()


class LossTests(unittest.TestCase):
    def test_weighted_l2_divides_by_the_weight_sum(self):
        item = batch()
        loss = weighted_mse_loss(item['noisy'], item['reflection'], item['valid_mask'], item['loss_weight'])
        self.assertAlmostEqual(float(loss), (1. + .1 * 9.) / 1.1, places=6)

    def test_invalid_and_zero_weight_samples_do_not_count(self):
        item = batch()
        valid = torch.tensor([[[[True, False]]]])
        self.assertAlmostEqual(float(weighted_mse_loss(item['noisy'], item['reflection'], valid, item['loss_weight'])), 1.)
        weight = torch.tensor([[[[0., 2.]]]])
        self.assertAlmostEqual(float(weighted_mse_loss(item['noisy'], item['reflection'], item['valid_mask'], weight)), 9.)
        with self.assertRaises(ValueError):
            weighted_mse_loss(item['noisy'], item['reflection'], torch.zeros_like(valid), item['loss_weight'])


class ConversionTests(unittest.TestCase):
    """clean_mse = 4 * (mse - identity_mse / 2) for alpha = 1, checked against a known clean signal."""

    def test_ideal_predictor_sits_on_the_noise_bound(self):
        clean, observed, noisy = scene()
        result = measure((noisy + clean) / 2, observed, noisy)        # X_hat = X exactly
        self.assertAlmostEqual(result['roi_identity_mse'], 0.25, delta=0.005)
        self.assertAlmostEqual(result['roi_mse'], 0.125, delta=0.003)
        self.assertAlmostEqual(result['roi_clean_mse'], 0., delta=0.006)
        self.assertAlmostEqual(result['roi_mean_error'], 0., delta=0.005)

    def test_doing_nothing_leaves_both_noises(self):
        clean, observed, noisy = scene(1)
        result = measure(noisy, observed, noisy)
        self.assertEqual(result['roi_mse'], result['roi_identity_mse'])
        self.assertAlmostEqual(result['roi_clean_mse'], 2 * result['roi_identity_mse'], places=12)
        self.assertAlmostEqual(result['roi_clean_mse'], float((noisy - clean).square().mean()), delta=0.01)
        self.assertFalse(result['below_noise_bound'])

    def test_conversion_recovers_a_known_estimation_error(self):
        clean, observed, noisy = scene(2)
        for scale in (0.1, 0.3):
            # X_hat is any function of Z: here a shrunken version of it.
            estimate = clean + scale * (noisy - clean)
            result = measure((noisy + estimate) / 2, observed, noisy)
            self.assertAlmostEqual(result['roi_clean_mse'], float((estimate - clean).square().mean()), delta=0.006)
            self.assertAlmostEqual(result['selection_clean_mse'], result['roi_clean_mse'], places=12)

    def test_knowing_the_target_trips_the_alarm(self):
        clean, observed, noisy = scene(3)
        result = measure(observed, observed, noisy)                   # impossible without telling the noises apart
        self.assertEqual(result['roi_mse'], 0.)
        self.assertLess(result['roi_clean_mse'], 0.)
        self.assertTrue(result['below_noise_bound'])

    def test_conversion_is_withheld_when_alpha_is_not_one(self):
        clean, observed, noisy = scene(4)
        result = measure(observed, observed, noisy, alpha=0.5)
        self.assertIsNone(result['roi_clean_mse'])
        self.assertIsNone(result['weighted_clean_mse'])
        self.assertIsNone(result['selection_clean_mse'])
        self.assertFalse(result['below_noise_bound'])

    def test_selection_averages_the_depth_strata_and_weights_only_enter_the_loss(self):
        clean, observed, noisy = scene(5)
        bins = torch.zeros_like(observed, dtype=torch.long)
        bins[..., 100:, :] = 1                                         # two thirds of the pixels
        pred = noisy.clone()
        pred[..., :100, :] = ((noisy + clean) / 2)[..., :100, :]       # good in the small stratum only
        weight = torch.ones_like(observed)
        weight[..., 100:, :] = 0.1
        result = measure(pred, observed, noisy, weight=weight, bins=bins)
        self.assertEqual(result['depth_bins_evaluated'], 2)
        self.assertIsNone(result['deep_mse'])
        self.assertAlmostEqual(result['selection_loss'], (result['shallow_mse'] + result['middle_mse']) / 2, places=12)
        self.assertAlmostEqual(result['roi_mse'], (result['shallow_mse'] + 2 * result['middle_mse']) / 3, places=6)
        expected = (result['shallow_mse'] * 1 + result['middle_mse'] * 2 * 0.1) / (1 + 2 * 0.1)
        self.assertAlmostEqual(result['weighted_loss'], expected, places=6)
        self.assertEqual(result['shallow_pixels'] * 2, result['middle_pixels'])


class EpochTests(unittest.TestCase):
    arguments = argparse.Namespace(no_amp=True, grad_clip=1., alpha=1.)

    def test_epoch_reports_weighted_loss_and_depth_balanced_selection(self):
        model = ConstantModel()
        result = run_epoch(model, [batch()], torch.device('cpu'), self.arguments, 1,
                           torch.optim.SGD(model.parameters(), lr=0.), torch.amp.GradScaler('cuda', enabled=False))
        self.assertAlmostEqual(result['weighted_loss'], (1. + .1 * 9.) / 1.1, places=6)
        self.assertAlmostEqual(result['selection_loss'], (1. + 9.) / 2, places=6)
        self.assertAlmostEqual(result['selection_identity_mse'], result['selection_loss'], places=12)
        self.assertEqual((result['optimizer_updates'], result['amp_skipped_updates'], result['patches']), (1, 0, 1))

    def test_validation_pass_does_not_touch_the_model(self):
        model = ConstantModel()
        result = run_epoch(model, [batch()], torch.device('cpu'), self.arguments, 1)
        self.assertEqual((result['optimizer_updates'], float(model.value)), (0, 0.))
        self.assertIsNone(model.value.grad)

    def test_float32_gradient_overflow_fails(self):
        model = OverflowModel()
        with self.assertRaises(RuntimeError):
            run_epoch(model, [batch()], torch.device('cpu'), self.arguments, 1,
                      torch.optim.SGD(model.parameters(), lr=.1), torch.amp.GradScaler('cuda', enabled=False))


class SettingsTests(unittest.TestCase):
    paths = ['--manifest', 'm.json', '--out_dir', 'out']
    extra = ['--speckle_table', 't.json', '--speckle_fields', 'fields']

    def test_everything_but_the_noise_keeps_the_baseline_defaults(self):
        old, new = vars(train.parse_args(self.paths)), vars(train_n2n.parse_args(self.paths + self.extra))
        shared = sorted(set(old) & set(new) - {'manifest', 'out_dir'})
        self.assertEqual({key: new[key] for key in shared}, {key: old[key] for key in shared})
        self.assertEqual(set(old) - set(new), {'alpha_min', 'alpha_max', 'noise_scale', 'preview_every'})
        self.assertEqual(set(new) - set(old), {'alpha', 'speckle_table', 'speckle_fields', 'save_every'})
        self.assertEqual((new['alpha'], new['save_every']), (1., 0))
        self.assertIn('save_every', train_n2n.NOT_IN_CONTRACT)
        with self.assertRaises(SystemExit):
            train_n2n.parse_args(self.paths + self.extra + ['--save_every', '-1'])

    def test_contract_covers_the_frozen_files_and_the_new_ones(self):
        hashes = train_n2n.source_hashes()
        self.assertEqual(set(hashes), set(train.SOURCE_FILES) | {'roi_training/speckle.py', 'roi_training/dataset_n2n.py',
                                                                 'roi_training/train_n2n.py'})
        self.assertEqual({name: hashes[name] for name in train.SOURCE_FILES}, train.source_hashes())

    def test_bad_alpha_is_refused(self):
        with self.assertRaises(SystemExit):
            train_n2n.parse_args(self.paths + self.extra + ['--alpha', '0'])


if __name__ == '__main__':
    unittest.main()
