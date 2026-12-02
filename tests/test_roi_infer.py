import unittest
import numpy as np
import torch
from roi_training.infer import predict_normalized, native_diagnostics
from roi_training.prepare import normalize, inverse_normalize


class ZeroResidual(torch.nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


class ConstantResidual(torch.nn.Module):
    def forward(self, x):
        return torch.full_like(x, .1)


class ExtremeOnlyAtInvalid(torch.nn.Module):
    def forward(self, x):
        return torch.where(x == 0, 1000., 0.)


class ROIInferenceTests(unittest.TestCase):
    def test_two_dimensional_coverage_and_layer_amplitude_roundtrip(self):
        y, x = np.mgrid[:45, :61]
        raw = (.1+np.sin(y/3)*(.5+x/100)).astype(np.float32)
        raw[8, 7] = np.nan
        norm = dict(kind='signed_asinh_v1', scale=.2, divisor=3.)
        valid = np.isfinite(raw)
        result = predict_normalized(raw, valid, ZeroResidual(), torch.device('cpu'), norm, 16, 24, 3)
        np.testing.assert_allclose(result['denoised_raw'][valid], raw[valid], rtol=2e-6, atol=1e-7)
        self.assertTrue((result['weight_sum'] > 0).all())
        self.assertTrue(np.isnan(result['denoised_raw'][~valid]).all())
        self.assertGreater(result['tile_count'], 6)

    def test_short_crop_padding_and_invalid_overlap(self):
        raw = np.full((3, 4), -.25, np.float32)
        norm = dict(kind='signed_asinh_v1', scale=.2, divisor=3.)
        result = predict_normalized(raw, np.ones_like(raw, bool), ZeroResidual(), torch.device('cpu'), norm, 16, 16)
        np.testing.assert_allclose(result['denoised_raw'], raw)
        self.assertEqual(result['tile_count'], 1)
        with self.assertRaises(ValueError):
            predict_normalized(raw, np.ones_like(raw, bool), ZeroResidual(), torch.device('cpu'), norm, 16, 16, overlap=(16, 3))

    def test_constant_residual_has_no_overlap_seams(self):
        raw = np.linspace(-.5, 1., 45*61, dtype=np.float32).reshape(45, 61)
        norm = dict(kind='signed_asinh_v1', scale=.2, divisor=3.)
        result = predict_normalized(raw, np.ones_like(raw, bool), ConstantResidual(), torch.device('cpu'), norm, 16, 24)
        expected = inverse_normalize(normalize(raw, norm)-.1, norm)
        np.testing.assert_allclose(result['denoised_raw'], expected, rtol=2e-6, atol=2e-7)

    def test_invalid_predictions_cannot_overflow_valid_inverse(self):
        raw = np.ones((17, 25), dtype=np.float32)
        raw[3, 4] = np.nan
        norm = dict(kind='signed_asinh_v1', scale=.2, divisor=3.)
        result = predict_normalized(raw, np.isfinite(raw), ExtremeOnlyAtInvalid(), torch.device('cpu'), norm, 16, 24)
        np.testing.assert_allclose(result['denoised_raw'][np.isfinite(raw)], 1., atol=1e-6)
        self.assertTrue(np.isnan(result['denoised_raw'][3, 4]))


if __name__ == '__main__':
    unittest.main()
