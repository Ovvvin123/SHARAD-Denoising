import unittest

import torch
import torch.nn.functional as F
from roi_training.metrics import weighted_reconstruction_loss, ROIAccumulator


class WeightedROITests(unittest.TestCase):
    def test_fractional_weights_are_not_binary_and_backpropagate(self):
        pred = torch.tensor([[[[1., 3.]]]], requires_grad=True)
        target = torch.zeros_like(pred)
        weights = torch.tensor([[[[1., .1]]]])
        loss = weighted_reconstruction_loss(pred, target, torch.ones_like(pred, dtype=torch.bool), weights)
        expected = ((1. - .025) + .1 * (3. - .025)) / 1.1
        self.assertAlmostEqual(float(loss), expected, places=6)
        loss.backward()
        self.assertAlmostEqual(float(pred.grad[0, 0, 0, 0] / pred.grad[0, 0, 0, 1]), 10., places=5)

    def test_invalid_padding_excluded_and_bad_weights_rejected(self):
        p = torch.tensor([1., float('nan')])
        valid = torch.tensor([True, False])
        self.assertTrue(torch.isfinite(weighted_reconstruction_loss(p, torch.zeros(2), valid, torch.ones(2))))
        with self.assertRaises(ValueError):
            weighted_reconstruction_loss(p, torch.zeros(2), valid, torch.tensor([1., -.1]))
        with self.assertRaises(FloatingPointError):
            weighted_reconstruction_loss(p, torch.zeros(2), torch.ones(2, dtype=torch.bool), torch.ones(2))

    def test_global_sums_depth_selection_and_partition_invariance(self):
        t = torch.tensor([[[[.1, .2], [.3, .4], [.5, .6]]], [[[.8, .6], [.4, .2], [.1, .3]]]])
        p, n = t + .1, t + .3
        roi = torch.ones_like(t, dtype=torch.bool)
        roi[1, :, :, 1] = False
        bridge = torch.zeros_like(roi); bridge[0, :, :, 1] = True
        bins = torch.arange(3)[None, None, :, None].expand_as(t)
        weight = torch.where(roi, torch.where(bridge, .3, 1.), .1)
        full, partitioned = ROIAccumulator(), ROIAccumulator()
        full.update(p, t, n, torch.ones_like(roi), roi, bridge, weight, bins)
        for i in range(2):
            partitioned.update(*(a[i:i+1] for a in (p, t, n, torch.ones_like(roi), roi, bridge, weight, bins)))
        a, b = full.compute(), partitioned.compute()
        for key in a:
            if a[key] is None:
                self.assertIsNone(b[key])
            else:
                self.assertAlmostEqual(a[key], b[key], places=6, msg=key)
        self.assertEqual(a['roi_pixels'], 9)
        self.assertEqual(a['vertical_gradient_pairs'], 6)
        self.assertAlmostEqual(a['selection_loss'], .075, places=6)
        self.assertAlmostEqual(a['vertical_gradient_mae'], 0., places=6)

    def test_absent_bins_explicit_and_roi_edges_not_gradients(self):
        p = torch.ones(1, 1, 3, 2); t = torch.zeros_like(p)
        roi = torch.zeros_like(p, dtype=torch.bool); roi[..., 0, :] = True
        metrics = ROIAccumulator()
        metrics.update(p, t, p, roi, roi, torch.zeros_like(roi), roi.float(), torch.zeros_like(p, dtype=torch.long))
        result = metrics.compute()
        self.assertEqual(result['depth_bins_evaluated'], 1)
        self.assertIsNone(result['deep_loss'])
        self.assertIsNone(result['vertical_gradient_mae'])


if __name__ == '__main__':
    unittest.main()
