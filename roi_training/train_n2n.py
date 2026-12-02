"""Train the residual U-Net as a log-domain Noisier2Noise denoiser (step 3 of docs/n2n_plan.md).

    Y = ln(P / 1e-4)             native observation, still noisy     (target)
    Z = Y + alpha * M0           plus measured log-speckle           (input)
    f(Z) = Z - model(Z)          residual U-Net, unchanged
    loss = sum(w * (f(Z) - Y)^2) / sum(w)

Compared with roi_training.train only four things change: the transform (fixed log),
the added noise (multiplicative measured speckle, fixed alpha), the loss (weighted L2
instead of SmoothL1) and the logged numbers. Model, optimiser, patch size, sampling,
loss weights and the zero-initialised output layer are the same.

For alpha = 1 the validation loss converts to an error against the unseen clean
signal without any clean ground truth. Write Y = X + M and Z = Y + N with M (native)
and N (added) exchangeable, and X_hat = 2 f(Z) - Z. Then for any f

    E[(f(Z) - Y)^2] = E[(X_hat - X)^2] / 4 + sigma^2 / 2,   sigma^2 = E[N^2] = E[(Z - Y)^2]

so clean_mse = 4 * (mse - identity_mse / 2). It holds only if the bottom-band speckle
really matches the native noise, and it describes one noisy pass, not the averaged
inference of step 4. A loss below identity_mse / 2 is impossible under that
assumption: it means the network can tell the added noise from the native noise.

  python -m roi_training.train_n2n --manifest runs/roi_icebody_v1_data/manifest.json \
      --speckle_table runs/n2n_speckle_v1/speckle_table.json --speckle_fields runs/n2n_speckle_v1_fields \
      --out_dir runs/n2n_log_a1_pilot --epochs 8 --device cuda --num_workers 4

--save_every N also keeps checkpoints/epoch_XXX.pth every N epochs, so that the
acceptance tests can follow one run over time.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import time

import torch
from torch.utils.data import DataLoader

from experiment_utils import atomic_json, sha256_file
from model_unet import count_parameters
from train_unet import set_seed, capture_rng, restore_rng
from roi_training.dataset_n2n import LOG_REFERENCE, N2NPatchDataset
from roi_training.metrics import _checked
from roi_training.prepare import load_manifest
from roi_training.train import ROOT, SOURCE_FILES, append_log, build_model

PIPELINE = 'roi_training_n2n_v1'
N2N_SOURCE_FILES = SOURCE_FILES + ('roi_training/speckle.py', 'roi_training/dataset_n2n.py',
                                   'roi_training/train_n2n.py')
# Paths, the device, the worker count, the record cache and extra snapshots do not change what
# is computed: patches are drawn from (seed, epoch, index) alone, independent of worker scheduling.
NOT_IN_CONTRACT = ('resume', 'out_dir', 'manifest', 'speckle_table', 'speckle_fields', 'device', 'num_workers',
                   'cache_mb', 'save_every')
DEPTHS = ('shallow', 'middle', 'deep')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('manifest', 'speckle_table', 'speckle_fields', 'out_dir'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--resume', default='')
    for name, default in [('epochs', 40), ('epoch_size', 10000), ('patch_h', 176), ('patch_w', 256),
                          ('batch_size', 4), ('num_workers', 0), ('val_columns', 3),
                          ('base_channels', 32), ('depth', 3), ('seed', 2026), ('cache_mb', 256),
                          ('train_track_limit', 0), ('val_track_limit', 0), ('save_every', 0)]:
        p.add_argument('--' + name, type=int, default=default)
    for name, default in [('lr', 1e-4), ('weight_decay', 1e-4), ('grad_clip', 1.),
                          ('bridge_weight', .3), ('context_weight', .1), ('alpha', 1.), ('dropout', 0.),
                          ('min_roi_fraction', .1)]:
        p.add_argument('--' + name, type=float, default=default)
    p.add_argument('--norm', choices=['group', 'batch', 'instance', 'none'], default='group')
    p.add_argument('--up_mode', choices=['bilinear', 'transpose'], default='bilinear')
    p.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    p.add_argument('--no_amp', action='store_true')
    a = p.parse_args(argv)
    if min(a.epochs, a.epoch_size, a.patch_h, a.patch_w, a.batch_size, a.val_columns,
           a.base_channels, a.depth) < 1 or min(a.num_workers, a.train_track_limit, a.val_track_limit,
                                                a.save_every) < 0:
        p.error('Invalid dimensions, epochs, workers, track limits or snapshot interval')
    if min(a.patch_h, a.patch_w) < 2 ** a.depth:
        p.error('Patches must support all U-Net downsampling levels')
    if not all(math.isfinite(x) for x in (a.lr, a.weight_decay, a.grad_clip, a.alpha)) \
            or min(a.lr, a.alpha) <= 0 or min(a.weight_decay, a.grad_clip) < 0:
        p.error('Invalid optimizer configuration or alpha')
    return a


def weighted_mse_loss(pred, target, valid_mask, loss_weight):
    """sum(w * (pred - target)^2) / sum(w) over valid samples with positive weight."""
    active = _checked(pred, target, valid_mask, loss_weight)
    weight = loss_weight[active].float()
    return ((pred[active].float() - target[active].float()).square() * weight).sum() / weight.sum()


class N2NAccumulator:
    """Sums first, ratios last. Every number compares with the noisy observation; none uses a clean image."""
    groups = ('roi',) + DEPTHS

    def __init__(self, alpha=1.):
        self.alpha = float(alpha)
        self.values = {key: dict(count=0, sse=0., identity_sse=0., error=0.) for key in self.groups}
        self.weight_sum = self.weighted_sse = self.weighted_identity_sse = 0.

    @torch.no_grad()
    def update(self, pred, target, noisy, valid_mask, roi_mask, loss_weight, depth_bin):
        if any(a.shape != pred.shape for a in (target, noisy, valid_mask, roi_mask, loss_weight, depth_bin)):
            raise ValueError('Metric arrays must have identical shapes')
        active = _checked(pred, target, valid_mask, loss_weight)
        p, t, n = pred.float(), target.float(), noisy.float()
        roi = valid_mask.bool() & roi_mask.bool()
        if not all(torch.isfinite(a[roi]).all() for a in (p, t, n)):
            raise FloatingPointError('Nonfinite ROI metric input')
        if ((depth_bin[roi] < 0) | (depth_bin[roi] > 2)).any():
            raise ValueError('Every valid ROI sample must have a depth stratum')
        weight = loss_weight[active].double()
        self.weight_sum += weight.sum().item()
        self.weighted_sse += ((p[active] - t[active]).double().square() * weight).sum().item()
        self.weighted_identity_sse += ((n[active] - t[active]).double().square() * weight).sum().item()
        masks = dict(roi=roi, shallow=roi & (depth_bin == 0), middle=roi & (depth_bin == 1), deep=roi & (depth_bin == 2))
        for key, mask in masks.items():
            count = int(mask.sum())
            if not count:
                continue
            diff, added = (p[mask] - t[mask]).double(), (n[mask] - t[mask]).double()
            v = self.values[key]
            v['count'] += count
            v['sse'] += diff.square().sum().item()
            v['identity_sse'] += added.square().sum().item()
            v['error'] += diff.sum().item()

    def _clean(self, mse, identity):
        """Error against the unseen clean signal after one corrected pass; defined for alpha = 1 only."""
        return 4. * (mse - identity / 2.) if self.alpha == 1. else None

    def compute(self):
        if self.weight_sum <= 0 or self.values['roi']['count'] == 0:
            raise ValueError('Cannot summarize an empty ROI evaluation')
        loss, identity = self.weighted_sse / self.weight_sum, self.weighted_identity_sse / self.weight_sum
        out = dict(weighted_loss=loss, weighted_identity_mse=identity, weighted_clean_mse=self._clean(loss, identity),
                   weight_sum=self.weight_sum)
        for key, v in self.values.items():
            count = v['count']
            out[key + '_pixels'] = count
            mse = v['sse'] / count if count else None
            base = v['identity_sse'] / count if count else None
            out[key + '_mse'], out[key + '_identity_mse'] = mse, base
            out[key + '_clean_mse'] = self._clean(mse, base) if count else None
            out[key + '_mean_error'] = v['error'] / count if count else None
        used = [key for key in DEPTHS if self.values[key]['count']]
        out['selection_loss'] = sum(out[key + '_mse'] for key in used) / len(used)
        out['selection_identity_mse'] = sum(out[key + '_identity_mse'] for key in used) / len(used)
        out['selection_clean_mse'] = self._clean(out['selection_loss'], out['selection_identity_mse'])
        out['depth_bins_evaluated'] = len(used)
        # Impossible if the added speckle matches the native noise (alpha = 1): stop and inspect the noise.
        out['below_noise_bound'] = bool(self.alpha == 1. and out['selection_loss'] < out['selection_identity_mse'] / 2.)
        return out


def run_epoch(model, loader, device, args, epoch, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    accumulator = N2NAccumulator(args.alpha)
    occupancy, patches, skipped, updates = 0., 0, 0, 0
    started = time.monotonic()
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, 1):
            values = {key: batch[key].to(device, non_blocking=True) for key in
                      ('noisy', 'reflection', 'valid_mask', 'roi_mask', 'loss_weight', 'depth_bin')}
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == 'cuda' and not args.no_amp):
                pred = values['noisy'] - model(values['noisy'])
                loss = weighted_mse_loss(pred, values['reflection'], values['valid_mask'], values['loss_weight'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite optimization loss')
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip,
                                                   error_if_nonfinite=not scaler.is_enabled())
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                overflow = scaler.get_scale() < previous_scale
                skipped += int(overflow)
                updates += int(not overflow)
            accumulator.update(pred.detach(), values['reflection'], values['noisy'], values['valid_mask'],
                               values['roi_mask'], values['loss_weight'], values['depth_bin'])
            occupancy += float(batch['roi_fraction'].sum())
            patches += len(values['noisy'])
            if step % 250 == 0 or step == len(loader):
                print(f'{"train" if training else "val"} epoch={epoch} {step}/{len(loader)} '
                      f'weighted_mse={float(loss):.6g} elapsed={time.monotonic()-started:.1f}s', flush=True)
    result = accumulator.compute()
    result.update(patches=patches, mean_roi_fraction=occupancy / patches,
                  optimizer_updates=updates, amp_skipped_updates=skipped)
    return result


def source_hashes():
    return {name: sha256_file(ROOT/name) for name in N2N_SOURCE_FILES if (ROOT/name).is_file()}


def dataset_for(args, split, verify_files=False):
    return N2NPatchDataset(args.manifest, args.speckle_table, args.speckle_fields, split=split, alpha=args.alpha,
        patch_h=args.patch_h, patch_w=args.patch_w, epoch_size=args.epoch_size, seed=args.seed,
        bridge_weight=args.bridge_weight, context_weight=args.context_weight, cache_mb=args.cache_mb,
        val_columns=args.val_columns, min_roi_fraction=args.min_roi_fraction, verify_files=verify_files,
        track_limit=args.train_track_limit if split == 'train' else args.val_track_limit)


def make_contract(args, dataset):
    settings = {key: value for key, value in vars(args).items() if key not in NOT_IN_CONTRACT}
    return dict(pipeline=PIPELINE, manifest_sha256=sha256_file(args.manifest),
                speckle_table_sha256=sha256_file(args.speckle_table),
                speckle_fields_index_sha256=sha256_file(dataset.fields.index_path),
                log_mean_c=dataset.log_mean_c, log_reference=LOG_REFERENCE, settings=settings,
                source_sha256=source_hashes(), objective='noisier2noise_log_domain',
                transform='ln(power / log_reference)', target='noisy_original_observation',
                added_noise='measured_log_speckle_fixed_alpha', loss='weighted_l2',
                residual='prediction = input - model(input)', smoothing=False, gain=False,
                checkpoint_selection='mean_nonempty_depth_roi_mse',
                validation='fixed_3_depth_x_horizontal_anchors_fixed_noise',
                clean_ground_truth=False, physical_depth_available=False)


def save_checkpoint(path, model, optimizer, scaler, args, contract, epoch, best):
    checkpoint = dict(pipeline=PIPELINE, model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
        scaler_state=scaler.state_dict(), args=vars(args), contract=contract, epoch=epoch,
        best_selection_loss=best, rng_state=capture_rng())
    temp = Path(str(path) + '.tmp')
    torch.save(checkpoint, temp)
    os.replace(temp, path)


def main(argv=None):
    args = parse_args(argv)
    for name in ('manifest', 'speckle_table', 'speckle_fields'):
        setattr(args, name, str(Path(getattr(args, name)).resolve()))
    out = Path(args.out_dir).resolve(); args.out_dir = str(out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((out/name).exists() for name in ('contract.json', 'train_log.csv', 'checkpoints')):
        raise FileExistsError('Use a new run directory or explicitly resume its last checkpoint')
    if args.resume and Path(args.resume).resolve().parent.parent != out:
        raise ValueError('Resume must use the original run directory')
    set_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    load_manifest(args.manifest, verify_files=True)
    train_data, val_data = dataset_for(args, 'train'), dataset_for(args, 'val')
    contract = make_contract(args, train_data)
    loader_args = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                       pin_memory=device.type == 'cuda', shuffle=False, persistent_workers=False)
    train_loader, val_loader = DataLoader(train_data, **loader_args), DataLoader(val_data, **loader_args)
    model = build_model(args).to(device)
    # Identity initialization preserves the observations before the first update.
    torch.nn.init.zeros_(model.output_conv.weight)
    if model.output_conv.bias is not None:
        torch.nn.init.zeros_(model.output_conv.bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda' and not args.no_amp)
    start, best, alarms = 1, float('inf'), []
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        if checkpoint.get('pipeline') != PIPELINE or checkpoint['contract'] != contract:
            raise ValueError('Resume data/code/settings differ from checkpoint')
        model.load_state_dict(checkpoint['model_state']); optimizer.load_state_dict(checkpoint['optimizer_state'])
        scaler.load_state_dict(checkpoint['scaler_state']); restore_rng(checkpoint['rng_state'])
        start, best = checkpoint['epoch']+1, checkpoint['best_selection_loss']
        if (out/'train_log.csv').exists():
            with (out/'train_log.csv').open(encoding='utf-8', newline='') as f:
                previous = list(csv.DictReader(f))
            if previous and int(previous[-1]['epoch']) > checkpoint['epoch']:
                raise ValueError('Checkpoint predates logged epochs; resume the latest checkpoint')
            alarms = [int(row['epoch']) for row in previous if row['val_below_noise_bound'] == 'True']
    else:
        for relative in contract['source_sha256']:
            destination = out/'source'/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/relative, destination)
        shutil.copy2(args.manifest, out/'manifest.json')
        shutil.copy2(args.speckle_table, out/'speckle_table.json')
    atomic_json(out/'contract.json', contract)
    atomic_json(out/'train_args.json', vars(args))
    atomic_json(out/'validation_patches.json', val_data.evaluation_manifest())
    checkpoints = out/'checkpoints'; checkpoints.mkdir(exist_ok=True)
    print(f'Noisier2Noise (log domain, alpha={args.alpha:g}): {len(train_data.records)} train regions, '
          f'{len(val_data.records)} val regions, {len(val_data)} fixed validation patches, '
          f'{count_parameters(model):,} parameters on {device}', flush=True)
    for epoch in range(start, args.epochs+1):
        tick = time.monotonic(); set_seed(args.seed+epoch); train_data.set_epoch(epoch)
        train = run_epoch(model, train_loader, device, args, epoch, optimizer, scaler)
        val = run_epoch(model, val_loader, device, args, epoch)
        improved = val['selection_loss'] < best
        if improved:
            best = val['selection_loss']
            save_checkpoint(checkpoints/'best_n2n.pth', model, optimizer, scaler, args, contract, epoch, best)
        save_checkpoint(checkpoints/'last_n2n.pth', model, optimizer, scaler, args, contract, epoch, best)
        if args.save_every > 0 and epoch % args.save_every == 0:
            save_checkpoint(checkpoints/f'epoch_{epoch:03d}.pth', model, optimizer, scaler, args, contract, epoch, best)
        append_log(out/'train_log.csv', dict(epoch=epoch, **{'train_'+k: v for k, v in train.items()},
                   **{'val_'+k: v for k, v in val.items()}, epoch_seconds=time.monotonic()-tick))
        atomic_json(out/f'validation_epoch_{epoch:03d}.json', val)
        if val['below_noise_bound']:
            alarms.append(epoch)
            print(f'WARNING epoch {epoch}: validation MSE {val["selection_loss"]:.6g} is below half the added-noise '
                  f'power {val["selection_identity_mse"]/2:.6g}. The network can tell the added noise from the '
                  'native noise; inspect the speckle module before using this model.', flush=True)
        atomic_json(out/'progress.json', dict(stage='epoch_complete', epoch=epoch, total_epochs=args.epochs,
            best_selection_loss=best, metrics=val, below_noise_bound_epochs=alarms,
            elapsed_epoch_seconds=time.monotonic()-tick))
        clean = val['selection_clean_mse']
        print(f'Epoch {epoch}: val_mse={val["selection_loss"]:.6g} (weighted {val["weighted_loss"]:.6g}), '
              f'added_noise={val["selection_identity_mse"]:.6g}, '
              f'clean_mse={"n/a" if clean is None else format(clean, ".6g")}, best={best:.6g}', flush=True)
    atomic_json(out/'training_complete.json', dict(epochs=args.epochs, best_selection_loss=best,
        task='noisier2noise_log_domain', clean_ground_truth=False, below_noise_bound_epochs=alarms,
        limited_pilot=bool(args.train_track_limit or args.val_track_limit)))


if __name__ == '__main__':
    main()
