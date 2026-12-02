"""Log-domain Noisier2Noise patches (step 3 of docs/n2n_plan.md).

    target  Y = ln(P / 1e-4)          the native observation; it is still noisy
    input   Z = Y + alpha * M0        M0: one contiguous block of measured log-speckle

In power this multiplies the observation by measured speckle of the native strength
(alpha = 1). Nothing is clipped, flattened, smoothed or gained, and no patch or column
is rescaled: 1e-4 is one fixed constant for every sample.

Patch positions, depth strata, validation anchors and loss weights are inherited from
roi_training.dataset.ROIPatchDataset. Differences:
  * the transform is the fixed logarithm instead of the fitted signed asinh;
  * the added noise is roi_training.speckle log-speckle with a fixed alpha;
  * samples at or below EPS (zero fill) are not observations;
  * columns that are a data gap, a dim stripe or within 32 columns of one get no
    supervision and are never used as patch anchors. Such stripes dim the whole
    column, ice rows included.

Speckle fields cost about 0.3 s per track to derive, three times the rest of a record
load, so they are stored once in compact form (mask, floor, c) and rebuilt from the raw
band when a record is loaded; the rebuilt values are identical to speckle.read_speckle.

  python -m roi_training.dataset_n2n fields --manifest runs/roi_icebody_v1_data/manifest.json \
      --table runs/n2n_speckle_v1/speckle_table.json --out_dir runs/n2n_speckle_v1_fields --workers 6
  python -m roi_training.dataset_n2n audit --manifest ... --table ... --fields ... --out outputs/<new>/audit.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch

from roi_training import speckle
from roi_training.dataset import ROIPatchDataset, _pad, depth_bins

FIELDS_SCHEMA = 'radar_speckle_fields_v1'
LOG_REFERENCE = 1e-4                         # fixed constant of the log transform, in power units
SPECKLE_SOURCE = Path(speckle.__file__)


# ---------------------------------------------------------------- compact speckle fields

def blocked_columns(field):
    """Track columns that are a data gap, a dim stripe or within GUARD columns of one."""
    reason = field['reason']
    beside = ((reason == speckle.GAP_GUARD) | (reason == speckle.DIM_COLUMNS)).any(axis=0)
    return beside | ((reason == speckle.INVALID_DATA).mean(axis=0) >= speckle.GAP_FRACTION)


def pack_field(field):
    """Everything needed to rebuild a field from the raw band: mask, floor, c and the blocked columns."""
    valid = field['valid']
    return dict(valid_bits=np.packbits(valid), shape=np.array(valid.shape, np.int64),
                floor=np.asarray(field['floor'], np.float64), c=np.float64(field['c']),
                row0=np.int64(field['row0']), blocked_columns=blocked_columns(field))


def unpack_field(arrays, record):
    """Rebuild ``values`` exactly as speckle.speckle_field computes them."""
    rows, columns = (int(n) for n in arrays['shape'])
    row0 = int(arrays['row0'])
    shape = tuple(int(n) for n in record['original_shape'])
    if (shape[0] - row0, shape[1]) != (rows, columns):
        raise ValueError(f"Stored speckle field differs from the raw image shape: {record['track_id']}")
    mapped = np.memmap(record['source_img'], mode='r', dtype='<f4', shape=shape)
    band = np.array(mapped[row0:, :], dtype=np.float64)
    del mapped
    valid = np.unpackbits(arrays['valid_bits'], count=rows * columns).reshape(rows, columns).astype(bool)
    floor, c = np.asarray(arrays['floor'], np.float64), float(arrays['c'])
    with np.errstate(invalid='ignore', divide='ignore'):
        log_ratio = np.log(np.where(valid, band / floor, 1.))
    values = np.where(valid, log_ratio - c, 0.).astype(np.float32)
    return dict(values=values, valid=valid, c=c, floor=floor, row0=row0)


def _write_field(job):
    record, path = job
    np.savez_compressed(path, **pack_field(speckle.read_speckle(record)))
    return record['track_id'], speckle._file_sha256(path)


def write_fields(manifest_path, table_path, out_dir, workers=0, progress=print):
    """Store the compact field of every track that has one. The directory must be new."""
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    table = speckle.load_table(table_path, manifest_path)
    source_hash = speckle._file_sha256(SPECKLE_SOURCE)
    if table['speckle_source_sha256'] != source_hash:
        raise ValueError('roi_training/speckle.py changed since the speckle table was built; rerun its quality check')
    records = speckle.track_records(manifest_path)
    if set(records) != set(table['tracks']):
        raise ValueError('Speckle table and manifest list different tracks')
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(records[track], str(out_dir / f'{track}.npz')) for track, entry in sorted(table['tracks'].items())
            if entry['status'] != 'unusable']
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as pool:
            hashes = dict(pool.map(_write_field, jobs, chunksize=16))
    else:
        hashes = {}
        for number, job in enumerate(jobs, 1):
            track, digest = _write_field(job)
            hashes[track] = digest
            if number % 200 == 0:
                progress(f'speckle fields: {number}/{len(jobs)} tracks')
    index = dict(schema=FIELDS_SCHEMA, created_at=datetime.now(timezone.utc).isoformat(),
                 manifest_sha256=table['manifest_sha256'], speckle_table_sha256=speckle._file_sha256(table_path),
                 speckle_source_sha256=source_hash, log_reference=LOG_REFERENCE,
                 tracks={track: dict(file=f'{track}.npz', sha256=hashes[track]) for track in sorted(hashes)})
    speckle._write_json(out_dir / 'index.json', index)
    return index


class SpeckleFields:
    """Read-only access to the stored fields; safe to hand to DataLoader workers."""

    def __init__(self, fields_dir, table_path, manifest_path, records_by_track):
        self.directory = Path(fields_dir)
        self.index_path = self.directory / 'index.json'
        index = json.loads(self.index_path.read_text(encoding='utf-8'))
        if index.get('schema') != FIELDS_SCHEMA:
            raise ValueError('Unsupported speckle field store')
        self.table = speckle.load_table(table_path, manifest_path)
        if (index['speckle_table_sha256'] != speckle._file_sha256(table_path)
                or index['manifest_sha256'] != self.table['manifest_sha256']):
            raise ValueError('Speckle fields were stored for a different table or manifest')
        self.files = {track: self.directory / entry['file'] for track, entry in index['tracks'].items()}
        self.records = records_by_track

    def noise_track(self, track_id):
        source = speckle.noise_track(self.table, track_id)
        if source not in self.files:
            raise ValueError(f'No stored speckle field for {source} (noise source of {track_id})')
        return source

    def _arrays(self, track_id):
        with np.load(self.files[track_id], allow_pickle=False) as arrays:
            return {key: arrays[key] for key in arrays.files}

    def blocked_columns(self, track_id):
        """Blocked columns of the track itself, even when its noise is borrowed."""
        if track_id not in self.files:
            raise ValueError(f'No stored speckle field for {track_id}')
        return np.asarray(self._arrays(track_id)['blocked_columns'], bool)

    def field(self, track_id):
        return unpack_field(self._arrays(track_id), self.records[track_id])


# ---------------------------------------------------------------- patches

def log_power(raw, observed):
    """ln(P / LOG_REFERENCE) on observed samples and 0 elsewhere."""
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(observed, np.log(np.asarray(raw, np.float64) / LOG_REFERENCE), 0.)


class N2NPatchDataset(ROIPatchDataset):
    def __init__(self, manifest_path, speckle_table, speckle_fields, split='train', alpha=1., **kwargs):
        for name in ('alpha_min', 'alpha_max', 'noise_scale'):
            if name in kwargs:
                raise TypeError(f'{name} belongs to the additive baseline; use alpha')
        alpha = float(alpha)
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('alpha must be positive and finite')
        super().__init__(manifest_path, split=split, alpha_min=alpha, alpha_max=alpha, noise_scale=1., **kwargs)
        self.alpha = alpha
        by_track = {}
        for record in self.manifest['records']:
            by_track.setdefault(record['track_id'], record)
        self.fields = SpeckleFields(speckle_fields, speckle_table, self.manifest_path, by_track)
        self.log_mean_c = float(self.fields.table['log_mean_c'])
        for track in sorted({record['track_id'] for record in self.records}):
            self.fields.noise_track(track)       # every track of this split needs a stored noise source

    def load_record(self, index):
        index = int(index)
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        r = self.records[index]
        with np.load(r['npz_path'], allow_pickle=False) as z:
            raw = np.asarray(z['input_raw'], dtype=np.float32)
            if str(z['source_track']) != r['track_id'] or str(z['source_split']) != r['split']:
                raise ValueError('NPZ identity/split differs from frozen manifest')
            if list(raw.shape) != list(r['shape']):
                raise ValueError('NPZ shape differs from frozen manifest')
            finite = np.asarray(z['valid_mask'], bool) & np.isfinite(raw)
            roi, bridge = np.asarray(z['roi_mask'], bool), np.asarray(z['bridge_mask'], bool)
            if any(a.shape != raw.shape for a in (finite, roi, bridge)) or np.any(roi & ~finite) or np.any(bridge & ~roi):
                raise ValueError('Invalid ROI/mask nesting')
            bbox = np.asarray(z['bbox_xyxy_exclusive'], np.int64)
            bins = depth_bins(roi, bbox, z['region_x_range_exclusive'], z['top_row_original'], z['bottom_row_original'])
        with np.errstate(invalid='ignore'):
            observed = finite & (raw > speckle.EPS)
        column_ok = ~self.fields.blocked_columns(r['track_id'])[int(bbox[0]):int(bbox[2])]
        if column_ok.shape != (raw.shape[1],):
            raise ValueError('Stored blocked columns differ from the ROI crop width')
        roi = roi & observed & column_ok[None, :]
        if not roi.any():
            raise ValueError(f"Empty ROI: {r['id']}")
        bridge = bridge & roi
        bins = np.where(roi, bins, -1).astype(np.int8)
        source = self.fields.noise_track(r['track_id'])
        field = self.fields.field(source)
        data = dict(raw=raw, valid=observed, roi=roi, bridge=bridge, depth_bin=bins, bbox=bbox,
                    column_ok=column_ok, noise=field['values'], noise_valid=field['valid'],
                    noise_row0=field['row0'], noise_track=source,
                    columns=[np.flatnonzero(np.any(bins == b, axis=0)) for b in range(3)])
        size = sum(v.nbytes for v in data.values() if isinstance(v, np.ndarray))
        size += sum(v.nbytes for v in data['columns'])
        if size <= self.cache_limit:
            while self._cache and self._cache_bytes + size > self.cache_limit:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= old['_bytes']
            data['_bytes'] = size
            self._cache[index] = data
            self._cache_bytes += size
        return data

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        spec = self._eval_specs[index] if self._eval_specs is not None and not self.training else self._crop_spec(index)
        data = self.load_record(spec['record_index'])
        record = self.records[spec['record_index']]
        y, x, h, w = spec['crop']
        window = np.s_[y:y + h, x:x + w]
        roi = data['roi'][window]
        rng = np.random.default_rng(spec['noise_seed'])
        noise, noise_valid, noise_crop = speckle.sample_block(
            dict(values=data['noise'], valid=data['noise_valid']), (h, w), rng, need=roi)
        observed = data['valid'][window]
        target = log_power(data['raw'][window], observed)
        noisy = target + self.alpha * noise.astype(np.float64)
        supervision = observed & noise_valid & data['column_ok'][x:x + w][None, :]
        roi = roi & supervision
        if not roi.any():
            raise ValueError(f"No supervised ROI pixels in sampled patch: {record['id']}")
        bridge = data['bridge'][window] & roi
        weight = np.where(supervision, np.where(roi, np.where(bridge, self.bridge_weight, 1.), self.context_weight),
                          0.).astype(np.float32)
        if not np.isfinite(target).all() or not np.isfinite(noisy).all():
            raise FloatingPointError('Non-finite log-domain ROI input')
        bins = np.where(roi, data['depth_bin'][window], -1).astype(np.int64)
        arrays = dict(noisy=noisy.astype(np.float32), reflection=target.astype(np.float32), valid_mask=supervision,
                      observation_valid_mask=observed, roi_mask=roi, bridge_mask=bridge, loss_weight=weight,
                      depth_bin=bins)
        result = {key: torch.from_numpy(_pad(value, self.patch_h, self.patch_w, -1 if key == 'depth_bin' else 0)[None])
                  for key, value in arrays.items()}
        ox, oy = map(int, data['bbox'][:2])
        noise_crop = [noise_crop[0] + data['noise_row0'], *noise_crop[1:]]
        result.update(track_id=record['track_id'], record_id=record['id'], file=record['id'],
                      alpha=torch.tensor(self.alpha), noise_track=data['noise_track'],
                      crop_xyxy_original=torch.tensor([ox + x, oy + y, ox + x + w, oy + y + h]),
                      noise_crop_yxhw=torch.tensor(noise_crop), stratum=spec['stratum'],
                      actual_stratum=spec['actual_stratum'],
                      roi_fraction=float(roi.sum()) / (self.patch_h * self.patch_w),
                      noise_seed=spec['noise_seed'],
                      occupancy_target_met=spec['roi_fraction'] >= self.min_roi_fraction)
        return result


# ---------------------------------------------------------------- input audit

def audit(manifest_path, table_path, fields_dir, splits=('train', 'val', 'test'), progress=print):
    """Read every record through the training code path at its nine fixed positions.

    Reports only input facts: what loads, how much is supervised and the size of the
    added noise. No model is involved, so this is not an evaluation of any split.
    """
    report = dict(schema='radar_n2n_input_audit_v1', created_at=datetime.now(timezone.utc).isoformat(),
                  manifest=str(manifest_path), splits={}, issues=[])
    for split in splits:
        dataset = N2NPatchDataset(manifest_path, table_path, fields_dir, split=split, training=False,
                                  verify_files=False)
        roi = context = 0
        noise_sum = noise_square = 0.
        target_sum = target_square = 0.
        strata, borrowed, blocked, checked = [0, 0, 0], set(), {}, 0
        for index in range(len(dataset)):
            record = dataset.records[index // (3 * dataset.val_columns)]
            try:
                item = dataset[index]
            except (ValueError, FloatingPointError) as error:
                report['issues'].append(dict(split=split, record=record['id'], index=index, error=str(error)))
                continue
            checked += 1
            mask = item['roi_mask'][0].numpy()
            difference = (item['noisy'][0].numpy().astype(np.float64) - item['reflection'][0].numpy())[mask]
            values = item['reflection'][0].numpy().astype(np.float64)[mask]
            roi += int(mask.sum())
            context += int((item['valid_mask'][0].numpy() & ~mask).sum())
            noise_sum += float(difference.sum())
            noise_square += float(np.square(difference).sum())
            target_sum += float(values.sum())
            target_square += float(np.square(values).sum())
            strata[item['actual_stratum']] += 1
            if item['noise_track'] != item['track_id']:
                borrowed.add(item['track_id'])
            if index % (3 * dataset.val_columns) == 0:
                lost = int((~dataset.load_record(index // (3 * dataset.val_columns))['column_ok']).sum())
                if lost:
                    blocked[record['id']] = lost
            if (index + 1) % 3000 == 0:
                progress(f'audit {split}: {index + 1}/{len(dataset)} patches')
        mean = noise_sum / roi if roi else None
        report['splits'][split] = dict(
            records=len(dataset.records), patches=len(dataset), patches_read=checked, roi_pixels=roi,
            context_pixels=context, patches_by_depth_stratum=strata,
            added_noise_mean=mean, added_noise_mean_square=noise_square / roi if roi else None,
            target_mean=target_sum / roi if roi else None,
            target_std=float(np.sqrt(max(target_square / roi - (target_sum / roi) ** 2, 0.))) if roi else None,
            tracks_with_borrowed_noise=sorted(borrowed), records_with_blocked_columns=blocked)
    report['passed'] = not report['issues']
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    fields = commands.add_parser('fields', help='store the compact speckle field of every track')
    fields.add_argument('--out_dir', required=True)
    fields.add_argument('--workers', type=int, default=0)
    check = commands.add_parser('audit', help='read every record at its nine fixed positions')
    check.add_argument('--fields', required=True)
    check.add_argument('--out', required=True)
    check.add_argument('--splits', nargs='+', default=['train', 'val', 'test'], choices=['train', 'val', 'test'])
    for sub in (fields, check):
        sub.add_argument('--manifest', required=True)
        sub.add_argument('--table', required=True)
    args = parser.parse_args(argv)
    if args.command == 'fields':
        index = write_fields(args.manifest, args.table, args.out_dir, args.workers)
        print(json.dumps(dict(out_dir=str(args.out_dir), tracks=len(index['tracks'])), ensure_ascii=False))
        return
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    report = audit(args.manifest, args.table, args.fields, tuple(args.splits))
    out.parent.mkdir(parents=True, exist_ok=True)
    speckle._write_json(out, report)
    print(json.dumps(dict(out=str(out), passed=report['passed'], issues=len(report['issues']),
                          splits={k: dict(patches=v['patches'], noise_mean_square=v['added_noise_mean_square'])
                                  for k, v in report['splits'].items()}), ensure_ascii=False))


if __name__ == '__main__':
    main()
