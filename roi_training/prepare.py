"""Freeze reviewed/automatic ROI choices and fit a train-only reversible transform.

The observations remain noisy references. No flattening, clipping, per-column
normalization, gain, or smoothing is performed by this module.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from data_process import parse_rgram_lbl
from dataset import npz_array_shape
from experiment_utils import atomic_json, sha256_file
from roi_editor.export import validate_regions

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BATCH = ROOT / 'outputs/roi_connected_batch_20261111'
DEFAULT_MANUAL = ROOT / 'outputs/roi_annotations'
DEFAULT_SPLIT = ROOT / 'runs/sharad_v2_20260924_160/split.json'
SCHEMA = 'radar_roi_training_manifest_v1'
REQUIRED_ARRAYS = ('input_raw', 'valid_mask', 'roi_mask', 'bridge_mask', 'loss_weight')


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _fingerprint(path, content_hash=False):
    path = Path(path)
    stat = path.stat()
    if not path.is_file():
        raise ValueError(f'Expected file: {path}')
    result = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if content_hash:
        result['sha256'] = sha256_file(path)
    return result


def _track(value):
    match = re.search(r'(?:S_)?(\d{8})', str(value), re.IGNORECASE)
    if match is None:
        raise ValueError(f'Invalid track identifier: {value}')
    return 'S_' + match.group(1)


def _official_splits(path):
    data = _read(path)
    result = {}
    for split in ('train', 'val', 'test'):
        names = data['files'][split]
        if not isinstance(names, list):
            raise ValueError(f'Invalid split list: {split}')
        for name in names:
            track = _track(name)
            if track in result:
                raise ValueError(f'Duplicate track or split overlap: {track}')
            result[track] = split
    return result


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes batch root: {relative}')
    return path


def _norm_parameters(norm):
    if norm.get('kind') != 'signed_asinh_v1':
        raise ValueError('Expected signed_asinh_v1 normalization')
    scale, divisor = float(norm['scale']), float(norm['divisor'])
    if not np.isfinite([scale, divisor]).all() or min(scale, divisor) <= 0:
        raise ValueError('Normalization scale and divisor must be finite and positive')
    return scale, divisor


def normalize(raw, norm):
    """One fixed monotonic transform for every track; retain signs and outliers."""
    scale, divisor = _norm_parameters(norm)
    values = np.asarray(raw, dtype=np.float64)
    return (np.arcsinh(values / scale) / divisor).astype(np.float32)


def inverse_normalize(values, norm):
    """Invert the transform, rejecting overflow instead of silently clipping."""
    scale, divisor = _norm_parameters(norm)
    values = np.asarray(values, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        result = (np.sinh(values * divisor) * scale).astype(np.float32)
    if np.any(np.isfinite(values) & ~np.isfinite(result)):
        raise ValueError('Inverse normalization overflow; prediction is outside representable raw range')
    return result


def _annotation_records(path, track, split, expected_status):
    path = Path(path).resolve()
    annotation = _read(path)
    if annotation.get('track') != track or annotation.get('source_split') != split:
        raise ValueError(f'Annotation track/split conflicts with official split: {path}')
    if annotation.get('annotation_status') != expected_status:
        raise ValueError(f'Unexpected annotation status: {path}')
    if annotation.get('reviewed') is not (expected_status == 'human_reviewed'):
        raise ValueError(f'Invalid reviewed flag: {path}')
    shape = annotation['original_shape']
    if len(shape) != 2 or any(type(v) is not int or v < 1 for v in shape):
        raise ValueError(f'Invalid original shape: {path}')
    regions = validate_regions(annotation['regions'], shape)
    exports = annotation['exports']
    if len(exports) != len(regions):
        raise ValueError(f'Region/export count mismatch: {path}')
    by_region = {entry['region_id']: entry for entry in exports}
    if len(by_region) != len(exports) or set(by_region) != {r['id'] for r in regions}:
        raise ValueError(f'Duplicate or missing region exports: {path}')
    lbl = Path(annotation['source_lbl']).resolve()
    info = parse_rgram_lbl(lbl)
    if info['sample_type'] != 'PC_REAL' or info['sample_bits'] != 32:
        raise ValueError(f'Unsupported raw source: {lbl}')
    if shape != [info['lines'], info['samples']]:
        raise ValueError(f'Source/annotation shape mismatch: {path}')
    img = lbl.with_name(info['image_name']).resolve()
    if not img.exists():
        matches = [p for p in lbl.parent.iterdir() if p.name.lower() == info['image_name'].lower()]
        if len(matches) != 1:
            raise FileNotFoundError(img)
        img = matches[0].resolve()
    if img.stat().st_size != int(np.prod(shape)) * 4:
        raise ValueError(f'Raw source size mismatch: {img}')
    shared = dict(annotation=_fingerprint(path, True), lbl=_fingerprint(lbl, True), img=_fingerprint(img))
    records = []
    for region in regions:
        export = by_region[region['id']]
        name = export['file']
        if Path(name).name != name or not name.endswith('.npz'):
            raise ValueError(f'Invalid exported filename: {name}')
        npz = path.parent / name
        with zipfile.ZipFile(npz) as archive:
            crop_shape = npz_array_shape(archive, 'input_raw')
            if len(crop_shape) != 2 or min(crop_shape) < 1:
                raise ValueError(f'Invalid crop shape: {npz}')
            if any(npz_array_shape(archive, key) != crop_shape for key in REQUIRED_ARRAYS[1:]):
                raise ValueError(f'Mask/crop shape mismatch: {npz}')
        if list(crop_shape) != export['shape']:
            raise ValueError(f'Export shape metadata mismatch: {npz}')
        # These small fields are inexpensive to inspect, including on validation/test.
        with np.load(npz, allow_pickle=False) as arrays:
            if str(arrays['source_track']) != track or str(arrays['source_split']) != split:
                raise ValueError(f'NPZ track/split conflicts with official split: {npz}')
            if str(arrays['annotation_status']) != expected_status:
                raise ValueError(f'NPZ annotation status mismatch: {npz}')
            bbox = list(map(int, arrays['bbox_xyxy_exclusive']))
            if bbox != export['bbox_xyxy_exclusive']:
                raise ValueError(f'NPZ crop coordinates mismatch: {npz}')
        records.append(dict(id=f'{track}/{region["id"]}', track_id=track, split=split,
            region_id=region['id'], npz_path=str(npz.resolve()), annotation_path=str(path),
            source_lbl=str(lbl), source_img=str(img), shape=list(crop_shape),
            original_shape=shape, bbox_xyxy_exclusive=bbox, annotation_status=expected_status,
            regions=regions, fingerprints={**shared, 'npz': _fingerprint(npz)}))
    return records


def _fit_normalization(records, samples_per_track, seed):
    if samples_per_track < 1:
        raise ValueError('samples_per_track must be positive')
    train = {}
    for record in records:
        if record['split'] == 'train':
            train.setdefault(record['track_id'], []).append(record)
    if not train:
        raise ValueError('No training ROIs; cannot fit train-only normalization')
    samples = []
    for index, (track, regions) in enumerate(sorted(train.items()), 1):
        track_seed = int.from_bytes(hashlib.sha256(f'{seed}:{track}'.encode()).digest()[:8], 'little')
        rng = np.random.default_rng(track_seed)
        # Equal track budget, shared across selected regions. Sampling concerns
        # normalization only; training uses separate depth-stratified anchors.
        quota, remainder = divmod(samples_per_track, len(regions))
        for i, record in enumerate(regions):
            limit = quota + (i < remainder)
            if limit == 0:
                continue
            with np.load(record['npz_path'], allow_pickle=False) as z:
                raw = z['input_raw']
                mask = (z['roi_mask'] > 0) & (z['valid_mask'] > 0) & np.isfinite(raw)
                eligible = np.flatnonzero(mask)
                if not len(eligible):
                    raise ValueError(f'Empty valid ROI: {record["npz_path"]}')
                chosen = rng.choice(eligible, size=min(limit, len(eligible)), replace=False)
                samples.append(np.abs(raw.ravel()[chosen]).astype(np.float64))
        if index % 200 == 0 or index == len(train):
            print(f'Normalization: {index}/{len(train)} training tracks', flush=True)
    values = np.concatenate(samples)
    median, p99 = map(float, np.percentile(values, [50, 99]))
    scale = median if median > 0 else p99 if p99 > 0 else 1.
    divisor = float(np.arcsinh(p99 / scale)) if p99 > 0 else 1.
    return dict(kind='signed_asinh_v1', scale=scale, divisor=divisor,
        fitted_split='train', samples=int(len(values)), track_count=len(train),
        samples_per_track_cap=samples_per_track, seed=seed, absolute_median=median,
        absolute_p99=p99, clipping=False, per_patch_scaling=False, per_column_scaling=False,
        note='A single reversible monotonic transform; p99 sets scale, not a clipping threshold.')


def build_manifest(batch_root=DEFAULT_BATCH, manual_root=DEFAULT_MANUAL,
                   split_path=DEFAULT_SPLIT, out_dir=None, samples_per_track=8192,
                   seed=2026):
    """Freeze selected annotation versions; never update an existing manifest."""
    batch_root, manual_root, split_path = map(lambda p: Path(p).resolve(), (batch_root, manual_root, split_path))
    output = Path(out_dir).resolve() / 'manifest.json' if out_dir is not None else None
    if output is not None and output.exists():
        raise FileExistsError(f'Manifest already exists; use a new out_dir: {output}')
    splits = _official_splits(split_path)
    candidate_path = batch_root / 'training_candidates.json'
    candidates = _read(candidate_path)
    if candidates.get('schema') != 'radar_roi_training_candidates_v1':
        raise ValueError('Unsupported automatic candidate index')
    selected = {}
    for entry in candidates['entries']:
        track = entry['track']
        if track not in splits or splits[track] != entry['source_split']:
            raise ValueError(f'Automatic candidate split conflict: {track}')
        annotation_path = _inside(batch_root, entry['annotation_path'])
        if track in selected and selected[track] != annotation_path:
            raise ValueError(f'Multiple automatic versions for track: {track}')
        selected[track] = annotation_path
    status = {track: 'automatic_unreviewed' for track in selected}
    if manual_root.exists():
        for parent in sorted(manual_root.iterdir()):
            if not parent.is_dir() or not re.fullmatch(r'S_\d{8}', parent.name):
                continue
            for path in sorted(parent.glob('*/annotation.json'), reverse=True):
                if path.parent.name.startswith('.'):
                    continue
                data = _read(path)
                if data.get('reviewed') is True and data.get('annotation_status') == 'human_reviewed':
                    if parent.name not in splits:
                        raise ValueError(f'Human track absent from official split: {parent.name}')
                    selected[parent.name], status[parent.name] = path.resolve(), 'human_reviewed'
                    break
    records = []
    for index, track in enumerate(sorted(selected), 1):
        records.extend(_annotation_records(selected[track], track, splits[track], status[track]))
        if index % 400 == 0 or index == len(selected):
            print(f'ROI metadata: {index}/{len(selected)} tracks', flush=True)
    normalization = _fit_normalization(records, samples_per_track, seed)
    missing = sorted(set(splits) - set(selected))
    result = dict(schema=SCHEMA, created_at=datetime.now(timezone.utc).isoformat(),
        records=records, normalization=normalization,
        track_counts_by_split=dict(Counter(splits[t] for t in selected)),
        region_counts_by_split=dict(Counter(r['split'] for r in records)),
        annotation_track_counts=dict(Counter(status.values())),
        excluded_tracks=missing, excluded_reason='No selected automatic export or reviewed manual annotation',
        official_track_counts=dict(Counter(splits.values())),
        sources=dict(batch_root=str(batch_root), manual_root=str(manual_root), split_path=str(split_path),
                     candidates_path=str(candidate_path), split_fingerprint=_fingerprint(split_path, True),
                     candidates_fingerprint=_fingerprint(candidate_path, True)),
        target_semantics='noisy_observation_reference', task='additional_noise_reconstruction',
        ground_truth_available=False, depth_semantics='relative ROI depth in sample coordinates, not metres',
        source_pixels_modified=False, flattened=False, smoothed=False, gain_applied=False,
        fingerprint_policy='Annotation/LBL/split/index: SHA256 and stat; NPZ/IMG: size and mtime_ns (not full content hash)',
        manual_updates='Frozen choices. Prepare a new manifest to include later manual edits.')
    if output is not None:
        atomic_json(output, result)
    return result


def load_manifest(path, verify_files=True):
    """Validate frozen format, split integrity, and selected source identities."""
    result = _read(path)
    if result.get('schema') != SCHEMA:
        raise ValueError('Unsupported ROI training manifest')
    _norm_parameters(result['normalization'])
    if result['normalization'].get('fitted_split') != 'train':
        raise ValueError('Normalization must be fitted on training tracks only')
    records = result.get('records')
    if not isinstance(records, list) or not records:
        raise ValueError('Manifest contains no ROI records')
    ids, npzs, track_splits = set(), set(), {}
    checked = set()
    for record in records:
        track, split = record['track_id'], record['split']
        if not re.fullmatch(r'S_\d{8}', track) or split not in ('train', 'val', 'test'):
            raise ValueError('Invalid record track/split')
        if track in track_splits and track_splits[track] != split:
            raise ValueError(f'Manifest split leakage: {track}')
        track_splits[track] = split
        if record['id'] in ids or record['npz_path'] in npzs:
            raise ValueError('Duplicate record id or NPZ')
        ids.add(record['id']); npzs.add(record['npz_path'])
        shape = record['shape']
        if len(shape) != 2 or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError('Invalid record shape')
        if record['annotation_status'] not in ('human_reviewed', 'automatic_unreviewed'):
            raise ValueError('Invalid annotation status')
        for key, field in [('npz', 'npz_path'), ('annotation', 'annotation_path'), ('lbl', 'source_lbl'), ('img', 'source_img')]:
            source = Path(record[field])
            if not source.is_absolute():
                raise ValueError(f'Manifest paths must be absolute: {source}')
            fingerprint = record['fingerprints'][key]
            if verify_files and str(source) not in checked:
                if _fingerprint(source, 'sha256' in fingerprint) != fingerprint:
                    raise ValueError(f'Frozen source changed: {source}')
                checked.add(str(source))
    if verify_files:
        for field, fp in [('split_path', 'split_fingerprint'), ('candidates_path', 'candidates_fingerprint')]:
            fingerprint = result['sources'][fp]
            if _fingerprint(result['sources'][field], True) != fingerprint:
                raise ValueError(f'Frozen input changed: {result["sources"][field]}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch_root', type=Path, default=DEFAULT_BATCH)
    parser.add_argument('--manual_root', type=Path, default=DEFAULT_MANUAL)
    parser.add_argument('--split_path', '--split_json', type=Path, default=DEFAULT_SPLIT)
    parser.add_argument('--out_dir', type=Path, required=True)
    parser.add_argument('--samples_per_track', type=int, default=8192)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    result = build_manifest(**vars(args))
    print(json.dumps(dict(manifest=str((args.out_dir/'manifest.json').resolve()),
        tracks=result['track_counts_by_split'], regions=result['region_counts_by_split'],
        excluded_tracks=len(result['excluded_tracks']), normalization=result['normalization']), indent=2))


if __name__ == '__main__':
    main()
