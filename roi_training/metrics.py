"""Weighted reconstruction and stratified diagnostics; no smoothing objective."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def _checked(pred, target, valid, weight):
    if not (pred.shape == target.shape == valid.shape == weight.shape):
        raise ValueError('Prediction, target, validity and weights must have identical shapes')
    if not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError('Loss weights must be finite and nonnegative')
    active = valid.bool() & (weight > 0)
    if not active.any():
        raise ValueError('No positive-weight valid samples')
    if not torch.isfinite(pred[active]).all() or not torch.isfinite(target[active]).all():
        raise FloatingPointError('Nonfinite supervised prediction or reference')
    return active


def weighted_reconstruction_loss(pred, target, valid_mask, loss_weight, beta=.05):
    """True fractional weights, normalized by the sum of active weights."""
    active = _checked(pred, target, valid_mask, loss_weight)
    values = F.smooth_l1_loss(pred[active].float(), target[active].float(),
                              beta=beta, reduction='none')
    weight = loss_weight[active].float()
    return (values * weight).sum() / weight.sum()


class ROIAccumulator:
    """Aggregate numerators before division; metrics describe noisy-reference reconstruction."""
    groups = ('roi', 'shallow', 'middle', 'deep', 'detected', 'bridge')

    def __init__(self, beta=.05):
        self.beta = beta
        self.values = {key: dict(count=0, sae=0., sse=0., loss=0., identity_sae=0.,
                                 identity_sse=0., identity_loss=0.) for key in self.groups}
        self.weight_sum = self.weighted_sum = 0.
        self.gradient_count = 0
        self.gradient_sae = self.identity_gradient_sae = 0.

    @torch.no_grad()
    def update(self, pred, target, noisy, valid_mask, roi_mask, bridge_mask,
               loss_weight, depth_bin):
        if any(a.shape != pred.shape for a in (target, noisy, valid_mask, roi_mask,
                                              bridge_mask, loss_weight, depth_bin)):
            raise ValueError('Metric arrays must have identical shapes')
        active = _checked(pred, target, valid_mask, loss_weight)
        p, t, n = pred.float(), target.float(), noisy.float()
        roi = valid_mask.bool() & roi_mask.bool()
        if not all(torch.isfinite(a[roi]).all() for a in (p, t, n)):
            raise FloatingPointError('Nonfinite ROI metric input')
        if ((depth_bin[roi] < 0) | (depth_bin[roi] > 2)).any():
            raise ValueError('Every valid ROI sample must have a depth stratum')
        weights = loss_weight[active].double()
        losses = F.smooth_l1_loss(p[active], t[active], beta=self.beta, reduction='none')
        self.weight_sum += weights.sum().item()
        self.weighted_sum += (losses.double() * weights).sum().item()
        masks = dict(roi=roi, shallow=roi & (depth_bin == 0), middle=roi & (depth_bin == 1),
                     deep=roi & (depth_bin == 2), detected=roi & ~bridge_mask.bool(),
                     bridge=roi & bridge_mask.bool())
        for key, mask in masks.items():
            count = int(mask.sum())
            if not count:
                continue
            diff, baseline = (p[mask] - t[mask]).double(), (n[mask] - t[mask]).double()
            v = self.values[key]
            v['count'] += count
            v['sae'] += diff.abs().sum().item()
            v['sse'] += diff.square().sum().item()
            v['identity_sae'] += baseline.abs().sum().item()
            v['identity_sse'] += baseline.square().sum().item()
            v['loss'] += F.smooth_l1_loss(p[mask], t[mask], beta=self.beta, reduction='sum').item()
            v['identity_loss'] += F.smooth_l1_loss(n[mask], t[mask], beta=self.beta, reduction='sum').item()
        # Compare adjacent rows, excluding padding/ROI edges. Diagnostic only:
        # never train the network to equalize neighboring layer amplitudes.
        adjacent = roi[..., 1:, :] & roi[..., :-1, :]
        if adjacent.any():
            grad = lambda a: a[..., 1:, :] - a[..., :-1, :]
            ref_grad = grad(t)
            self.gradient_count += int(adjacent.sum())
            self.gradient_sae += (grad(p) - ref_grad)[adjacent].abs().double().sum().item()
            self.identity_gradient_sae += (grad(n) - ref_grad)[adjacent].abs().double().sum().item()

    def compute(self):
        if self.weight_sum <= 0 or self.values['roi']['count'] == 0:
            raise ValueError('Cannot summarize an empty ROI evaluation')
        out = dict(weighted_loss=self.weighted_sum / self.weight_sum,
                   weight_sum=self.weight_sum)
        for key, v in self.values.items():
            count = v['count']
            out[key + '_pixels'] = count
            for name, total in (('mae', 'sae'), ('loss', 'loss'),
                                ('identity_mae', 'identity_sae'), ('identity_loss', 'identity_loss')):
                out[key + '_' + name] = v[total] / count if count else None
            out[key + '_rmse'] = math.sqrt(v['sse'] / count) if count else None
            out[key + '_identity_rmse'] = math.sqrt(v['identity_sse'] / count) if count else None
        losses = [out[key + '_loss'] for key in ('shallow', 'middle', 'deep')
                  if self.values[key]['count']]
        out['selection_loss'] = sum(losses) / len(losses)
        out['depth_bins_evaluated'] = len(losses)
        out['vertical_gradient_pairs'] = self.gradient_count
        out['vertical_gradient_mae'] = self.gradient_sae / self.gradient_count if self.gradient_count else None
        out['vertical_gradient_identity_mae'] = self.identity_gradient_sae / self.gradient_count if self.gradient_count else None
        return out
