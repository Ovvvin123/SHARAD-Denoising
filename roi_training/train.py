"""Train the original residual U-Net on frozen ROI observations and measured added noise."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from experiment_utils import atomic_json, sha256_file
from model_unet import ResidualUNet, count_parameters
from train_unet import set_seed, capture_rng, restore_rng
from roi_training.dataset import ROIPatchDataset
from roi_training.metrics import ROIAccumulator, weighted_reconstruction_loss
from roi_training.prepare import load_manifest, inverse_normalize

MODEL_KEYS = ('base_channels', 'depth', 'norm', 'up_mode', 'dropout')
SOURCE_FILES = ('model_unet.py', 'train_unet.py', 'experiment_utils.py', 'data_process.py',
                'dataset.py', 'metrics.py', 'roi_editor/__init__.py', 'roi_editor/export.py',
                'roi_training/__init__.py',
                'roi_training/prepare.py', 'roi_training/dataset.py',
                'roi_training/metrics.py', 'roi_training/train.py', 'roi_training/infer.py',
                'roi_training/preflight.py')
ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--resume', default='')
    for name, default in [('epochs', 40), ('epoch_size', 10000), ('patch_h', 176), ('patch_w', 256),
                          ('batch_size', 4), ('num_workers', 0), ('val_columns', 3),
                          ('base_channels', 32), ('depth', 3), ('seed', 2026), ('cache_mb', 256),
                          ('preview_every', 1), ('train_track_limit', 0), ('val_track_limit', 0)]:
        p.add_argument('--' + name, type=int, default=default)
    for name, default in [('lr', 1e-4), ('weight_decay', 1e-4), ('grad_clip', 1.),
                          ('bridge_weight', .3), ('context_weight', .1), ('alpha_min', .5),
                          ('alpha_max', 1.5), ('noise_scale', 5.), ('dropout', 0.),
                          ('min_roi_fraction', .1)]:
        p.add_argument('--' + name, type=float, default=default)
    p.add_argument('--norm', choices=['group', 'batch', 'instance', 'none'], default='group')
    p.add_argument('--up_mode', choices=['bilinear', 'transpose'], default='bilinear')
    p.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    p.add_argument('--no_amp', action='store_true')
    a = p.parse_args(argv)
    if min(a.epochs, a.epoch_size, a.patch_h, a.patch_w, a.batch_size, a.val_columns,
           a.base_channels, a.depth) < 1 or min(a.num_workers, a.train_track_limit, a.val_track_limit) < 0:
        p.error('Invalid dimensions, epochs, workers or track limits')
    if min(a.patch_h, a.patch_w) < 2 ** a.depth:
        p.error('Patches must support all U-Net downsampling levels')
    if not all(math.isfinite(x) for x in (a.lr, a.weight_decay, a.grad_clip)) or a.lr <= 0 or min(a.weight_decay, a.grad_clip) < 0:
        p.error('Invalid optimizer configuration')
    return a


def build_model(args):
    return ResidualUNet(in_channels=1, out_channels=1, **{k: getattr(args, k) for k in MODEL_KEYS})


def source_hashes():
    return {name: sha256_file(ROOT/name) for name in SOURCE_FILES if (ROOT/name).is_file()}


def make_contract(args, manifest):
    settings = {key: value for key, value in vars(args).items()
                if key not in ('resume', 'out_dir', 'manifest', 'device', 'preview_every')}
    return dict(pipeline='roi_training_v1', manifest_sha256=sha256_file(args.manifest),
                normalization=manifest['normalization'], settings=settings,
                source_sha256=source_hashes(), objective='additional_noise_reconstruction',
                target='noisy_original_observation', smoothing=False, gain=False,
                checkpoint_selection='mean_nonempty_depth_roi_smooth_l1',
                validation='fixed_3_depth_x_horizontal_anchors_fixed_noise',
                physical_depth_available=False)


def dataset_for(args, split, verify_files=False):
    return ROIPatchDataset(args.manifest, split=split, patch_h=args.patch_h, patch_w=args.patch_w,
        epoch_size=args.epoch_size, seed=args.seed, bridge_weight=args.bridge_weight,
        context_weight=args.context_weight, alpha_min=args.alpha_min, alpha_max=args.alpha_max,
        noise_scale=args.noise_scale, cache_mb=args.cache_mb, val_columns=args.val_columns,
        min_roi_fraction=args.min_roi_fraction, verify_files=verify_files,
        track_limit=args.train_track_limit if split == 'train' else args.val_track_limit)


def run_epoch(model, loader, device, args, epoch, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    accumulator = ROIAccumulator()
    occupancy, patches, skipped, updates = 0., 0, 0, 0
    started = time.monotonic()
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, 1):
            values = {key: batch[key].to(device, non_blocking=True) for key in
                      ('noisy', 'reflection', 'valid_mask', 'roi_mask', 'bridge_mask', 'loss_weight', 'depth_bin')}
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == 'cuda' and not args.no_amp):
                pred = values['noisy'] - model(values['noisy'])
                loss = weighted_reconstruction_loss(pred, values['reflection'], values['valid_mask'], values['loss_weight'])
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
                               values['roi_mask'], values['bridge_mask'], values['loss_weight'], values['depth_bin'])
            occupancy += float(batch['roi_fraction'].sum())
            patches += len(values['noisy'])
            if step % 25 == 0 or step == len(loader):
                print(f'{"train" if training else "val"} epoch={epoch} {step}/{len(loader)} '
                      f'weighted_loss={float(loss):.6g} elapsed={time.monotonic()-started:.1f}s', flush=True)
    result = accumulator.compute()
    result.update(patches=patches, mean_roi_fraction=occupancy / patches,
                  optimizer_updates=updates, amp_skipped_updates=skipped)
    return result


def save_checkpoint(path, model, optimizer, scaler, args, contract, epoch, best):
    checkpoint = dict(pipeline='roi_training_v1', model_state=model.state_dict(),
        optimizer_state=optimizer.state_dict(), scaler_state=scaler.state_dict(), args=vars(args),
        contract=contract, epoch=epoch, best_selection_loss=best, rng_state=capture_rng())
    temp = Path(str(path) + '.tmp')
    torch.save(checkpoint, temp)
    os.replace(temp, path)


def append_log(path, row):
    exists = path.exists()
    if exists:
        with path.open(encoding='utf-8', newline='') as f:
            if next(csv.reader(f)) != list(row):
                raise ValueError('Existing log schema differs')
    with path.open('a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


@torch.no_grad()
def save_previews(model, dataset, device, folder):
    """Fixed shallow/middle/deep patches, common intensity scale, plus native-input check."""
    folder.mkdir(parents=True, exist_ok=True)
    model.eval()
    indices = [min(k * dataset.val_columns, len(dataset)-1) for k in range(3)]
    for index in indices:
        batch = dataset[index]
        x, t = batch['noisy'][None].to(device), batch['reflection'][None].to(device)
        pred, native = x-model(x), t-model(t)
        arrays = [t[0, 0].cpu().numpy(), x[0, 0].cpu().numpy(), pred[0, 0].cpu().numpy(),
                  native[0, 0].cpu().numpy(), (t-native)[0, 0].cpu().numpy(), batch['loss_weight'][0].numpy()]
        valid = batch['observation_valid_mask'][0].numpy().astype(bool)
        finite = arrays[0][valid]
        lo, hi = np.percentile(finite, [1, 99.5]) if len(finite) else (0., 1.)
        hi = max(float(hi), float(lo)+1e-8)
        titles = ['Noisy observation reference', 'Additional measured noise', 'Reconstruction of reference',
                  'Native observation denoised', 'Removed from native (signed)', 'Loss weight']
        h, w = arrays[0].shape
        canvas = Image.new('RGB', (3*w, 2*(h+24)), '#eeeeee')
        draw = ImageDraw.Draw(canvas)
        for j, array in enumerate(arrays):
            if j < 4:
                pixel = (array-lo)/(hi-lo)
            elif j == 4:
                scale = max(float(np.percentile(np.abs(array[valid]), 99.5)), 1e-8)
                pixel = .5+array/(2*scale)
            else:
                pixel = array
            image = Image.fromarray((np.clip(np.where(valid, pixel, 0.), 0, 1)*255).astype(np.uint8)).convert('RGB')
            x0, y0 = (j%3)*w, (j//3)*(h+24)
            draw.text((x0+4, y0+5), titles[j], fill='#222222')
            canvas.paste(image, (x0, y0+24))
        stem = f'patch_{index:04d}'
        canvas.save(folder/(stem+'.png'))
        reference_raw = inverse_normalize(np.where(valid, arrays[0], 0.), dataset.normalization)
        native_raw = inverse_normalize(np.where(valid, arrays[3], 0.), dataset.normalization)
        reference_raw[~valid] = np.nan; native_raw[~valid] = np.nan
        np.savez_compressed(folder/(stem+'.npz'), reference_norm=arrays[0], augmented_norm=arrays[1],
            reconstructed_norm=arrays[2], native_denoised_norm=arrays[3], loss_weight=arrays[5],
            reference_inverse_raw=reference_raw, native_denoised_raw=native_raw,
            roi_mask=batch['roi_mask'][0].numpy(), valid_mask=valid,
            depth_bin=batch['depth_bin'][0].numpy(), crop_xyxy_original=batch['crop_xyxy_original'].numpy())
    atomic_json(folder/'README.json', dict(task='additional_noise_reconstruction', reference_is_clean=False,
        native_output_has_no_clean_ground_truth=True, display_scale_shared_for_first_four_panels=True,
        layer_gradient_error_is_diagnostic_only=True, indices=indices))


def main(argv=None):
    args = parse_args(argv)
    args.manifest = str(Path(args.manifest).resolve())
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
    manifest = load_manifest(args.manifest, verify_files=True)
    contract = make_contract(args, manifest)
    train_data, val_data = dataset_for(args, 'train'), dataset_for(args, 'val')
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
    start, best = 1, float('inf')
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        if checkpoint.get('pipeline') != 'roi_training_v1' or checkpoint['contract'] != contract:
            raise ValueError('Resume data/code/settings differ from checkpoint')
        model.load_state_dict(checkpoint['model_state']); optimizer.load_state_dict(checkpoint['optimizer_state'])
        scaler.load_state_dict(checkpoint['scaler_state']); restore_rng(checkpoint['rng_state'])
        start, best = checkpoint['epoch']+1, checkpoint['best_selection_loss']
        if (out/'train_log.csv').exists():
            with (out/'train_log.csv').open(encoding='utf-8', newline='') as f:
                previous = list(csv.DictReader(f))
            if previous and int(previous[-1]['epoch']) > checkpoint['epoch']:
                raise ValueError('Checkpoint predates logged epochs; resume the latest checkpoint')
    else:
        for relative in contract['source_sha256']:
            destination = out/'source'/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT/relative, destination)
        shutil.copy2(args.manifest, out/'manifest.json')
    atomic_json(out/'contract.json', contract)
    atomic_json(out/'train_args.json', vars(args))
    atomic_json(out/'validation_patches.json', val_data.evaluation_manifest())
    checkpoints = out/'checkpoints'; checkpoints.mkdir(exist_ok=True)
    print(f'ROI baseline: {len(train_data.records)} train regions, {len(val_data.records)} val regions, '
          f'{len(val_data)} fixed validation patches, {count_parameters(model):,} parameters on {device}', flush=True)
    for epoch in range(start, args.epochs+1):
        tick = time.monotonic(); set_seed(args.seed+epoch); train_data.set_epoch(epoch)
        train = run_epoch(model, train_loader, device, args, epoch, optimizer, scaler)
        val = run_epoch(model, val_loader, device, args, epoch)
        improved = val['selection_loss'] < best
        if improved:
            best = val['selection_loss']
            save_checkpoint(checkpoints/'best_roi.pth', model, optimizer, scaler, args, contract, epoch, best)
        save_checkpoint(checkpoints/'last_roi.pth', model, optimizer, scaler, args, contract, epoch, best)
        append_log(out/'train_log.csv', dict(epoch=epoch, **{'train_'+k: v for k, v in train.items()},
                   **{'val_'+k: v for k, v in val.items()}, epoch_seconds=time.monotonic()-tick))
        atomic_json(out/f'validation_epoch_{epoch:03d}.json', val)
        if args.preview_every > 0 and epoch % args.preview_every == 0:
            save_previews(model, val_data, device, out/'preview'/f'epoch_{epoch:03d}')
        atomic_json(out/'progress.json', dict(stage='epoch_complete', epoch=epoch, total_epochs=args.epochs,
            best_selection_loss=best, metrics=val, elapsed_epoch_seconds=time.monotonic()-tick))
        print(f'Epoch {epoch}: weighted_val={val["weighted_loss"]:.6g}, '
              f'depth_balanced_val={val["selection_loss"]:.6g}, best={best:.6g}', flush=True)
    atomic_json(out/'training_complete.json', dict(epochs=args.epochs, best_selection_loss=best,
        task='additional_noise_reconstruction', clean_ground_truth=False,
        limited_pilot=bool(args.train_track_limit or args.val_track_limit)))


if __name__ == '__main__':
    main()
