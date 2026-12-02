"""Evaluate a checkpoint on whole reflection profiles with fixed added noise; also reports the identity baseline."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from dataset import load_split_files, load_log1p_norm_params, normalize_log1p_percentile
from infer_full_image import infer_full_matrix, load_model
from metrics import compute_batch_metrics, update_running_sums, finalize_running_sums
from experiment_utils import atomic_json, sha256_file


@torch.no_grad()
def evaluate_profiles(model, device, args, split='val', out_dir=None):
    model.eval()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p1, p99 = load_log1p_norm_params(args.summary_json)
    paths = [Path(args.data_dir) / f for f in load_split_files(args.split_json, split)]
    running = {}
    rows = []
    for i, path in enumerate(paths, 1):
        with np.load(path, allow_pickle=False) as z:
            r, n = z['reflection'], z['noise']
            mask = z['mask'] > 0
            if r.shape != n.shape or mask.shape != r.shape:
                raise ValueError(f'Shape mismatch: {path}')
            mask &= np.isfinite(r) & np.isfinite(n)
            if 'noise_mask' in z:
                mask &= z['noise_mask'] > 0
        noisy = r + args.noise_scaling_factor * n
        mask &= np.isfinite(noisy)
        result = infer_full_matrix(
            noisy,
            model,
            device,
            p1,
            p99,
            args.patch_h,
            args.patch_w,
            min(64, args.patch_w // 4),
            args.batch_size,
            args.amp,
            valid_mask=mask,
        )
        target = normalize_log1p_percentile(r, p1, p99)
        metrics = compute_batch_metrics(
            torch.from_numpy(result['denoised_norm']),
            torch.from_numpy(target),
            torch.from_numpy(result['reflection_norm']),
            torch.from_numpy(mask),
        )
        update_running_sums(running, metrics)
        rows.append(dict(file=path.name, **finalize_running_sums(metrics)))
        if i % 25 == 0 or i == len(paths):
            print(f'Full {split} evaluation: {i}/{len(paths)}', flush=True)
    summary = finalize_running_sums(running)
    summary.update(
        num_tracks=len(rows),
        task='additional_noise_reconstruction',
        alpha=1.0,
        noise_scaling_factor=args.noise_scaling_factor,
        scope='whole_profiles_masked_each_pixel_once',
        track_psnr_median=float(np.median([r['psnr'] for r in rows])),
        track_psnr_p10=float(np.percentile([r['psnr'] for r in rows], 10)),
        tracks_improved=sum(r['psnr_gain'] > 0 for r in rows),
        split_sha256=sha256_file(args.split_json),
        summary_sha256=sha256_file(args.summary_json),
    )
    with (out_dir / 'per_track.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(out_dir / 'summary.json', summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    cli = p.parse_args()
    device = torch.device(cli.device)
    model, stored = load_model(Path(cli.checkpoint), device)
    args = argparse.Namespace(**{k: v for k, v in stored.items() if not k.startswith('_')})
    contract = stored.get('_contract')
    if contract:
        for key, path in [('split_sha256', args.split_json), ('summary_sha256', args.summary_json)]:
            if sha256_file(path) != contract[key]:
                raise ValueError(f'Changed evaluation input: {path}')
        manifest = Path(args.data_dir) / 'dataset_manifest.json'
        if contract.get('data_manifest_sha256') and sha256_file(manifest) != contract['data_manifest_sha256']:
            raise ValueError('Dataset manifest changed since training')
    result = evaluate_profiles(model, device, args, cli.split, cli.out_dir)
    result['checkpoint_sha256'] = sha256_file(cli.checkpoint)
    atomic_json(Path(cli.out_dir) / 'summary.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
