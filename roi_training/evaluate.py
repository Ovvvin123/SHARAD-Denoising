"""Evaluate an ROI checkpoint on fixed held-out patches.

Meant to be run once on the test split, after the checkpoint has been chosen on
validation. Targets are noisy observations, not clean ground truth.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from experiment_utils import atomic_json, sha256_file
from roi_training.dataset import ROIPatchDataset
from roi_training.prepare import load_manifest
from roi_training.train import build_model, run_epoch

ROOT = Path(__file__).resolve().parents[1]
CORE_FILES = ('model_unet.py', 'roi_training/train.py', 'roi_training/dataset.py',
              'roi_training/metrics.py', 'roi_training/prepare.py')


def evaluate_checkpoint(checkpoint_path, out_dir, split='test', device='cuda',
                        num_workers=2, track_limit=0):
    if split not in ('val', 'test') or num_workers < 0 or track_limit < 0:
        raise ValueError('Expected val/test, nonnegative workers and nonnegative track limit')
    checkpoint_path = Path(checkpoint_path).resolve()
    out_dir = Path(out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError('Use a new empty evaluation output directory')
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.set_num_threads(4)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)
    if checkpoint.get('pipeline') != 'roi_training_v1':
        raise ValueError('This evaluator requires a new ROI checkpoint')
    args = argparse.Namespace(**checkpoint['args'])
    contract = checkpoint['contract']
    hashes = contract.get('source_sha256', {})
    if any(name not in hashes for name in CORE_FILES):
        raise ValueError('Checkpoint lacks required model/data/loss source fingerprints')
    # helper modules are hashed too: a change in the reader or the boundary code
    # would change the evaluation
    for name, expected in hashes.items():
        source = (ROOT/name).resolve()
        if not source.is_relative_to(ROOT) or not source.is_file() or sha256_file(source) != expected:
            raise ValueError(f'Frozen evaluation source changed or missing: {name}')
    if sha256_file(args.manifest) != contract['manifest_sha256']:
        raise ValueError('Frozen ROI manifest changed')
    manifest = load_manifest(args.manifest, verify_files=True)
    if manifest['normalization'] != contract['normalization']:
        raise ValueError('Frozen normalization differs from checkpoint')
    dataset = ROIPatchDataset(args.manifest, split=split, training=False,
        patch_h=args.patch_h, patch_w=args.patch_w, epoch_size=args.epoch_size, seed=args.seed,
        bridge_weight=args.bridge_weight, context_weight=args.context_weight,
        alpha_min=args.alpha_min, alpha_max=args.alpha_max, noise_scale=args.noise_scale,
        cache_mb=args.cache_mb, val_columns=args.val_columns, min_roi_fraction=args.min_roi_fraction,
        verify_files=False, track_limit=track_limit)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=num_workers,
                        pin_memory=device.type == 'cuda', shuffle=False, persistent_workers=False)
    model = build_model(args).to(device)
    model.load_state_dict(checkpoint['model_state'])
    checkpoint_epoch = int(checkpoint['epoch'])
    del checkpoint
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    specs = dataset.evaluation_manifest()
    atomic_json(out_dir/'evaluation_patches.json', specs)
    metrics = run_epoch(model, loader, device, args, epoch=checkpoint_epoch)
    result = dict(status='complete', evaluated_at=datetime.now(timezone.utc).isoformat(),
        checkpoint=str(checkpoint_path), checkpoint_sha256=sha256_file(checkpoint_path),
        checkpoint_epoch=checkpoint_epoch, split=split,
        num_tracks=len({record['track_id'] for record in dataset.records}),
        num_regions=len(dataset.records), num_patches=len(dataset), track_limit=track_limit,
        limited_pilot=bool(track_limit), full_heldout_test_evaluation=split == 'test' and not track_limit,
        task='additional_noise_reconstruction', target='noisy_original_observation',
        clean_ground_truth=False, used_for_checkpoint_selection=False,
        normalization=manifest['normalization'], metric_domain='global signed-asinh normalized samples',
        physical_layer_contrast_measured=False,
        protocol=dict(depth='relative ROI thirds, not metres',
            sampling=f'fixed 3 depth x {args.val_columns} horizontal anchors per ROI',
            full_image_pixel_coverage=False, overlapping_patch_pixels_may_repeat=True,
            noise='fixed measured bottom-background samples outside guarded selected ROIs',
            alpha=1., noise_scale=args.noise_scale, seed=args.seed,
            identity='return additionally corrupted input unchanged'),
        metrics=metrics, elapsed_seconds=time.monotonic()-started,
        manifest_sha256=contract['manifest_sha256'], verified_source_sha256=hashes,
        source_pixels_modified=False,
        interpretation='Errors measure recovery of a noisy reference after adding noise, not denoising against clean truth.')
    atomic_json(out_dir/'summary.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--track_limit', type=int, default=0)
    args = parser.parse_args(argv)
    result = evaluate_checkpoint(args.checkpoint, args.out_dir, args.split, args.device,
                                 args.num_workers, args.track_limit)
    print(json.dumps(dict(status=result['status'], checkpoint_epoch=result['checkpoint_epoch'],
        split=result['split'], tracks=result['num_tracks'], patches=result['num_patches'],
        weighted_loss=result['metrics']['weighted_loss'],
        depth_balanced_loss=result['metrics']['selection_loss'],
        elapsed_seconds=result['elapsed_seconds']), indent=2))


if __name__ == '__main__':
    main()
