import argparse
import unittest
import torch

from roi_training.train import run_epoch


class ConstantModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(0.))

    def forward(self, x):
        return torch.ones_like(x)*self.value


class OverflowGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value*0

    @staticmethod
    def backward(ctx, grad):
        return torch.full_like(grad, float('inf'))


class OverflowModel(ConstantModel):
    def forward(self, x):
        return torch.ones_like(x)*OverflowGradient.apply(self.value)


def batch():
    x = torch.tensor([[[[1., 3.]]]])
    valid = torch.ones_like(x, dtype=torch.bool)
    return dict(noisy=x, reflection=torch.zeros_like(x), valid_mask=valid, roi_mask=valid,
                bridge_mask=torch.zeros_like(valid), loss_weight=torch.tensor([[[[1., .1]]]]),
                depth_bin=torch.tensor([[[[0, 1]]]]), roi_fraction=torch.tensor([1.]))


class ROITrainerTests(unittest.TestCase):
    def test_epoch_logs_true_weighted_loss_and_distinct_selection_metric(self):
        model = ConstantModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        result = run_epoch(model, [batch()], torch.device('cpu'),
                           argparse.Namespace(no_amp=True, grad_clip=1.), 1, optimizer, scaler)
        self.assertAlmostEqual(result['weighted_loss'], (.975+.1*2.975)/1.1, places=6)
        self.assertAlmostEqual(result['selection_loss'], (.975+2.975)/2, places=6)
        self.assertEqual(result['optimizer_updates'], 1)
        self.assertEqual(result['amp_skipped_updates'], 0)

    def test_float32_gradient_overflow_fails(self):
        model = OverflowModel()
        with self.assertRaises(RuntimeError):
            run_epoch(model, [batch()], torch.device('cpu'), argparse.Namespace(no_amp=True, grad_clip=1.),
                      1, torch.optim.SGD(model.parameters(), lr=.1), torch.amp.GradScaler('cuda', enabled=False))

    @unittest.skipUnless(torch.cuda.is_available(), 'Requires CUDA GradScaler')
    def test_amp_overflow_skips_update_and_reduces_scale(self):
        model = OverflowModel().cuda()
        scaler = torch.amp.GradScaler('cuda', init_scale=16.)
        result = run_epoch(model, [batch()], torch.device('cuda'),
            argparse.Namespace(no_amp=False, grad_clip=1.), 1, torch.optim.SGD(model.parameters(), lr=.1), scaler)
        self.assertEqual(result['amp_skipped_updates'], 1)
        self.assertEqual(result['optimizer_updates'], 0)
        self.assertEqual(float(model.value), 0.)
        self.assertEqual(scaler.get_scale(), 8.)


if __name__ == '__main__':
    unittest.main()
