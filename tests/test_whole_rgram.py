import unittest
import numpy as np
import torch
from infer_whole_rgram import infer_tiled_2d


class Fixed(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full_like(x, self.value)


class WholeImageTests(unittest.TestCase):
    def run_image(self, x, value=0.0, **kwargs):
        return infer_tiled_2d(
            x,
            Fixed(value),
            torch.device('cpu'),
            0.0,
            0.1,
            offset=0.01,
            patch_h=8,
            patch_w=10,
            overlap_h=3,
            overlap_w=4,
            batch_size=3,
            amp=False,
            **kwargs,
        )

    def test_identity_retains_clipped_extremes_and_missing_data(self):
        x = np.linspace(-1, 2, 23 * 37, dtype=np.float32).reshape(23, 37)
        x[4, 7] = np.nan
        r = self.run_image(x)
        np.testing.assert_allclose(r['denoised_preserve_input'], x, atol=1e-7, equal_nan=True)
        self.assertTrue((r['weight_sum'] > 0).all())
        self.assertFalse(r['valid_mask'][4, 7])
        self.assertGreater(np.nanmax(np.abs(r['denoised_direct_inverse'] - x)), 1.0)

    def test_constant_prediction_no_tile_seams_and_full_coverage(self):
        x = np.full((23, 37), 0.05, np.float32)
        r = self.run_image(x, 0.02)
        np.testing.assert_allclose(r['predicted_noise_norm'], 0.02, rtol=1e-6)
        self.assertLess(float(np.ptp(r['denoised_preserve_input'])), 1e-7)
        self.assertTrue((r['removed_preserve_input'] > 0).all())
        np.testing.assert_allclose(x - r['denoised_preserve_input'], r['removed_preserve_input'], atol=1e-8)

    def test_short_image_and_all_invalid(self):
        x = np.full((2, 3), 0.02, np.float32)
        r = self.run_image(x)
        np.testing.assert_allclose(r['denoised_preserve_input'], x)
        self.assertEqual(r['tile_count'], 1)
        with self.assertRaises(ValueError):
            self.run_image(np.full((4, 7), np.nan))

    def test_invalid_overlap_and_nonfinite_model(self):
        x = np.ones((8, 8), np.float32)
        with self.assertRaises(ValueError):
            infer_tiled_2d(x, Fixed(0.0), torch.device('cpu'), 0.0, 1.0, patch_h=8, overlap_h=8)
        with self.assertRaises(FloatingPointError):
            self.run_image(x, float('nan'))


if __name__ == '__main__':
    unittest.main()
