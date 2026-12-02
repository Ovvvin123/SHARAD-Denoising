"""Two-dimensional native-observation ROI inference with overlap blending.

No clean reference exists here: amplitude/gradient changes are diagnostics, not
denoising accuracy. Only exported ROI crops are written; raw IMG files stay intact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from experiment_utils import atomic_json, sha256_file
from model_unet import ResidualUNet
from roi_training.dataset import depth_bins
from roi_training.prepare import load_manifest, normalize, inverse_normalize


def starts(length, patch, overlap):
    if length < 1 or patch < 1 or not 0 <= overlap < patch:
        raise ValueError('Invalid tile dimensions or overlap')
    last = max(0, length-patch)
    result = list(range(0, last+1, patch-overlap))
    if result[-1] != last:
        result.append(last)
    return result


@torch.no_grad()
def predict_normalized(raw, valid, model, device, norm, patch_h, patch_w,
                       batch_size=4, overlap=None, amp=True):
    if raw.ndim != 2 or raw.shape != valid.shape or batch_size < 1:
        raise ValueError('Invalid raw/mask shape or batch size')
    valid = valid.astype(bool) & np.isfinite(raw)
    x = normalize(np.where(valid, raw, 0.), norm)
    oh, ow = overlap if overlap is not None else (patch_h//2, patch_w//2)
    coords = [(y, col) for y in starts(x.shape[0], patch_h, oh)
              for col in starts(x.shape[1], patch_w, ow)]
    # Strictly positive edge weights guarantee finite coverage even at outer borders.
    wy = np.maximum(np.hanning(patch_h), .05)
    wx = np.maximum(np.hanning(patch_w), .05)
    window = (wy[:, None]*wx[None, :]).astype(np.float32)
    noise_sum, weight_sum = np.zeros_like(x, dtype=np.float64), np.zeros_like(x, dtype=np.float64)
    model.eval()
    for i in range(0, len(coords), batch_size):
        selected = coords[i:i+batch_size]
        batch = np.zeros((len(selected), 1, patch_h, patch_w), np.float32)
        extents = []
        for j, (y, col) in enumerate(selected):
            h, w = min(patch_h, x.shape[0]-y), min(patch_w, x.shape[1]-col)
            batch[j, 0, :h, :w] = x[y:y+h, col:col+w]
            extents.append((h, w))
        tensor = torch.from_numpy(batch).to(device)
        with torch.amp.autocast(device_type=device.type, enabled=amp and device.type == 'cuda'):
            removed = model(tensor)
        removed = removed.float().cpu().numpy()[:, 0]
        if not np.isfinite(removed).all():
            raise FloatingPointError('Nonfinite ROI inference output')
        for j, ((y, col), (h, w)) in enumerate(zip(selected, extents)):
            noise_sum[y:y+h, col:col+w] += removed[j, :h, :w]*window[:h, :w]
            weight_sum[y:y+h, col:col+w] += window[:h, :w]
    if not (weight_sum > 0).all():
        raise AssertionError('Incomplete two-dimensional inference coverage')
    den = (x-noise_sum/weight_sum).astype(np.float32)
    restored = inverse_normalize(np.where(valid, den, 0.), norm)
    restored[~valid] = np.nan
    return dict(denoised_raw=restored, denoised_norm=np.where(valid, den, np.nan),
                removed_raw=np.where(valid, raw-restored, np.nan),
                weight_sum=weight_sum.astype(np.float32), tile_count=len(coords))


def preview(path, raw, den, roi, norm):
    valid = np.isfinite(raw)
    a, b = normalize(np.where(valid, raw, 0.), norm), normalize(np.where(valid, den, 0.), norm)
    v = a[roi & valid]
    lo, hi = np.percentile(v, [1, 99.5]); hi = max(float(hi), float(lo)+1e-8)
    diff = a-b
    scale = max(float(np.percentile(np.abs(diff[roi & valid]), 99.5)), 1e-8)
    arrays = [(a-lo)/(hi-lo), (b-lo)/(hi-lo), .5+diff/(2*scale)]
    titles = ['Native noisy observation', 'Denoised observation (same display scale)', 'Removed component (signed, display scale only)']
    panels = []
    for array, title in zip(arrays, titles):
        im = Image.fromarray((np.clip(np.where(valid, array, 0.), 0, 1)*255).astype(np.uint8)).convert('RGB')
        im.thumbnail((1500, 550))
        panel = Image.new('RGB', (im.width, im.height+26), '#eeeeee')
        ImageDraw.Draw(panel).text((5, 6), title, fill='#222222'); panel.paste(im, (0, 26))
        panels.append(panel)
    canvas = Image.new('RGB', (max(p.width for p in panels), sum(p.height for p in panels)), 'white')
    y = 0
    for panel in panels:
        canvas.paste(panel, (0, y)); y += panel.height
    canvas.save(path)


def native_diagnostics(raw, den, roi, bins):
    result = {}
    for key, mask in [('roi', roi)] + [(key, roi & (bins == i)) for i, key in enumerate(('shallow', 'middle', 'deep'))]:
        count = int(mask.sum())
        result[key+'_pixels'] = count
        result[key+'_mean_absolute_change_raw'] = float(np.mean(np.abs(den[mask].astype(float)-raw[mask]))) if count else None
        result[key+'_mean_signed_change_raw'] = float(np.mean(den[mask].astype(float)-raw[mask])) if count else None
    pairs = roi[1:] & roi[:-1]
    change = np.diff(den.astype(float), axis=0)-np.diff(raw.astype(float), axis=0)
    result['vertical_gradient_mean_absolute_change_raw'] = float(np.mean(np.abs(change[pairs]))) if pairs.any() else None
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True); p.add_argument('--out_dir', required=True)
    p.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    cli = p.parse_args(argv)
    if cli.limit < 0:
        p.error('limit must be nonnegative')
    device = torch.device(cli.device); torch.set_num_threads(4)
    checkpoint = torch.load(cli.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get('pipeline') != 'roi_training_v1':
        raise ValueError('This entry point requires a new ROI checkpoint, not a legacy model')
    args, contract = checkpoint['args'], checkpoint['contract']
    root = Path(__file__).resolve().parents[1]
    # Reject changed model/transform semantics; inference implementation itself
    # is recorded separately, allowing audited improvements to tiling/export.
    for relative in ('model_unet.py', 'roi_training/prepare.py'):
        if sha256_file(root/relative) != contract['source_sha256'].get(relative):
            raise ValueError(f'Model/normalization source differs from training: {relative}')
    if sha256_file(args['manifest']) != contract['manifest_sha256']:
        raise ValueError('Frozen ROI manifest changed')
    manifest = load_manifest(args['manifest'], verify_files=True)
    if manifest['normalization'] != contract['normalization']:
        raise ValueError('Checkpoint normalization differs from frozen input')
    records = [r for r in manifest['records'] if r['split'] == cli.split]
    if cli.limit:
        records = records[:cli.limit]
    if not records:
        raise ValueError('No selected records')
    out = Path(cli.out_dir); out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError('Use an empty inference output directory')
    model = ResidualUNet(in_channels=1, out_channels=1, **{k: args[k] for k in ('base_channels', 'depth', 'norm', 'up_mode', 'dropout')}).to(device)
    model.load_state_dict(checkpoint['model_state'])
    summaries = []
    for index, record in enumerate(records, 1):
        with np.load(record['npz_path'], allow_pickle=False) as z:
            raw, valid, roi = z['input_raw'], z['valid_mask'], z['roi_mask']
            bbox = z['bbox_xyxy_exclusive']
            bins = depth_bins(roi, bbox, z['region_x_range_exclusive'], z['top_row_original'], z['bottom_row_original'])
        result = predict_normalized(raw, valid, model, device, manifest['normalization'],
                                    args['patch_h'], args['patch_w'], args['batch_size'], amp=not args['no_amp'])
        folder = out/record['track_id']/Path(record['npz_path']).stem; folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder/'result.npz', input_raw=raw, roi_mask=roi, valid_mask=valid,
                            bbox_xyxy_exclusive=bbox, **result)
        preview(folder/'preview.png', raw, result['denoised_raw'], roi, manifest['normalization'])
        report = dict(record_id=record['id'], source_npz=record['npz_path'], split=cli.split,
            tile_count=result['tile_count'], metrics=native_diagnostics(raw, result['denoised_raw'], roi, bins),
            task='native_observation_denoising', clean_ground_truth=False,
            metrics_are_changes_not_accuracy=True, normalization=manifest['normalization'])
        atomic_json(folder/'report.json', report); summaries.append(report)
        print(f'ROI inference {index}/{len(records)}: {record["id"]}, {result["tile_count"]} tiles', flush=True)
    atomic_json(out/'summary.json', dict(checkpoint_sha256=sha256_file(cli.checkpoint), records=summaries,
        inference_source_sha256=sha256_file(__file__),
        training_inference_source_sha256=contract['source_sha256'].get('roi_training/infer.py'),
        split=cli.split, ground_truth_available=False, source_pixels_modified=False))


if __name__ == '__main__':
    main()
