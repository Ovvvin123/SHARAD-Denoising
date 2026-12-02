"""Original-grid ROI patches with relative-band-depth sampling.

The three depth bins are fractions of the annotated reflection envelope in each
column, not metres or equal physical depths. Targets remain noisy observations.
No flattening, smoothing, gain, clipping or per-patch intensity rescaling occurs.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from data_process import parse_rgram_lbl
from roi_editor.export import raster_boundaries
from roi_training.prepare import load_manifest, normalize


def _seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:8], 'little')


def _pad(array, h, w, fill=0):
    result = np.full((h, w), fill, dtype=array.dtype)
    result[:array.shape[0], :array.shape[1]] = array
    return result


def depth_bins(roi, bbox, x_range, top, bottom):
    """Label valid ROI pixels in thirds of each column's top/bottom envelope."""
    x0, y0, x1, y1 = map(int, bbox)
    rx0, rx1 = map(int, x_range)
    if roi.shape != (y1-y0, x1-x0) or not x0 <= rx0 < rx1 <= x1:
        raise ValueError('ROI coordinates do not match its array')
    top, bottom = np.asarray(top), np.asarray(bottom)
    if top.shape != (rx1-rx0,) or bottom.shape != top.shape or np.any(bottom <= top):
        raise ValueError('Invalid ROI depth boundaries')
    out = np.full(roi.shape, -1, np.int8)
    yy = np.arange(y0, y1)[:, None]
    labels = np.clip(np.floor(3 * (yy-top[None, :]) / (bottom-top)[None, :]), 0, 2).astype(np.int8)
    columns = slice(rx0-x0, rx1-x0)
    out[:, columns] = np.where(roi[:, columns], labels, -1)
    return out


def read_background(record, bottom_ratio=.10, guard=32):
    """Read contiguous measured bottom samples, excluding every selected ROI.

    A non-ROI location is not automatically assumed to be background: only the
    historical bottom-band source is used. Its suitability remains an empirical
    assumption of this additional-noise reconstruction baseline.
    """
    info = parse_rgram_lbl(record['source_lbl'])
    if info['sample_type'] != 'PC_REAL' or info['sample_bits'] != 32:
        raise ValueError('Background reader requires little-endian float32 IMG')
    shape = (info['lines'], info['samples'])
    if list(shape) != list(record['original_shape']):
        raise ValueError('Background source shape differs from ROI annotation')
    source = Path(record.get('source_img') or Path(record['source_lbl']).with_name(info['image_name']))
    if source.stat().st_size != int(np.prod(shape))*4:
        raise ValueError(f'Invalid raw IMG byte count: {source}')
    start = int(shape[0] * (1-bottom_ratio))
    mapped = np.memmap(source, mode='r', dtype='<f4', shape=shape)
    raw = np.array(mapped[start:, :], dtype=np.float32, copy=True)
    del mapped
    valid = np.isfinite(raw)
    yy = np.arange(start, shape[0])[:, None]
    for region in record['regions']:
        top, bottom = raster_boundaries(region)
        a, b = max(0, int(region['x0'])-guard), min(shape[1], int(region['x1'])+guard)
        xx = np.arange(a, b)
        # Constant extension at the endpoints supplies a conservative guard.
        original_x = np.arange(region['x0'], region['x1'])
        upper = np.interp(xx, original_x, top)-guard
        lower = np.interp(xx, original_x, bottom)+guard
        valid[:, a:b] &= ~((yy >= upper) & (yy < lower))
    if not valid.any():
        raise ValueError(f"No finite bottom background outside guarded ROIs: {record['track_id']}")
    offset = float(np.mean(raw[valid], dtype=np.float64))
    noise = np.where(valid, raw.astype(np.float64)-offset, 0.).astype(np.float32)
    valid &= np.isfinite(noise)
    if not valid.any():
        raise ValueError(f"No finite centred background: {record['track_id']}")
    return noise, valid, start, offset


class ROIPatchDataset(Dataset):
    def __init__(self, manifest_path, split='train', patch_h=176, patch_w=256,
                 epoch_size=10000, training=None, seed=2026, bridge_weight=.3,
                 context_weight=.1, alpha_min=.5, alpha_max=1.5, noise_scale=1.,
                 cache_mb=256, val_columns=3, min_roi_fraction=.1,
                 verify_files=True, track_limit=0):
        self.manifest_path = Path(manifest_path)
        self.manifest = load_manifest(self.manifest_path, verify_files=verify_files)
        self.normalization = self.manifest['normalization']
        self.records = [r for r in self.manifest['records'] if r['split'] == split]
        if int(track_limit) != track_limit or track_limit < 0:
            raise ValueError('track_limit must be a nonnegative integer')
        if track_limit:
            selected = set(sorted({r['track_id'] for r in self.records})[:int(track_limit)])
            self.records = [r for r in self.records if r['track_id'] in selected]
        self.split = split
        self.training = split == 'train' if training is None else bool(training)
        self.patch_h, self.patch_w = int(patch_h), int(patch_w)
        self.epoch_size, self.seed, self.val_columns = int(epoch_size), int(seed), int(val_columns)
        self.bridge_weight, self.context_weight = float(bridge_weight), float(context_weight)
        self.alpha_min, self.alpha_max, self.noise_scale = map(float, (alpha_min, alpha_max, noise_scale))
        self.min_roi_fraction = float(min_roi_fraction)
        if not self.records or min(self.patch_h, self.patch_w, self.epoch_size, self.val_columns) < 1:
            raise ValueError('Empty split or nonpositive patch/sample count')
        values = [bridge_weight, context_weight, alpha_min, alpha_max, noise_scale, min_roi_fraction, cache_mb]
        if not np.isfinite(values).all() or not 0 <= bridge_weight <= 1 or not 0 <= context_weight <= 1:
            raise ValueError('Weights must be finite and lie within [0, 1]')
        if not 0 <= alpha_min <= alpha_max or noise_scale < 0 or not 0 <= min_roi_fraction <= 1 or cache_mb < 0:
            raise ValueError('Invalid noise strength, occupancy or cache size')
        self.cache_limit = int(cache_mb*1024**2)
        self._cache, self._cache_bytes = OrderedDict(), 0
        self._epoch = 0
        self._eval_specs = None

    def __len__(self):
        return self.epoch_size if self.training else len(self.records)*3*self.val_columns

    def set_epoch(self, epoch):
        """Epoch-specific sampling independent of worker scheduling."""
        self._epoch = int(epoch)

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
            valid = np.asarray(z['valid_mask'], bool) & np.isfinite(raw)
            roi, bridge = np.asarray(z['roi_mask'], bool), np.asarray(z['bridge_mask'], bool)
            if any(a.shape != raw.shape for a in (valid, roi, bridge)) or np.any(roi & ~valid) or np.any(bridge & ~roi):
                raise ValueError('Invalid ROI/mask nesting')
            bbox = np.asarray(z['bbox_xyxy_exclusive'], np.int64)
            bins = depth_bins(roi, bbox, z['region_x_range_exclusive'], z['top_row_original'], z['bottom_row_original'])
        if not roi.any():
            raise ValueError(f"Empty ROI: {r['id']}")
        noise, noise_valid, noise_row0, noise_mean = read_background(r)
        data = dict(raw=raw, valid=valid, roi=roi, bridge=bridge, depth_bin=bins,
                    bbox=bbox, noise=noise, noise_valid=noise_valid,
                    noise_row0=noise_row0, noise_mean=noise_mean,
                    columns=[np.flatnonzero(np.any(bins == b, axis=0)) for b in range(3)])
        size = sum(v.nbytes for v in data.values() if isinstance(v, np.ndarray))
        size += sum(v.nbytes for v in data['columns'])
        if size <= self.cache_limit:
            while self._cache and self._cache_bytes+size > self.cache_limit:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= old['_bytes']
            data['_bytes'] = size
            self._cache[index] = data
            self._cache_bytes += size
        return data

    def _anchor(self, data, stratum, rng, quantile=None):
        available = [b for b in range(3) if len(data['columns'][b])]
        actual = min(available, key=lambda b: abs(b-stratum))
        columns = data['columns'][actual]
        x = int(rng.choice(columns) if quantile is None else columns[round(quantile*(len(columns)-1))])
        rows = np.flatnonzero(data['depth_bin'][:, x] == actual)
        y = int(rng.choice(rows) if quantile is None else rows[len(rows)//2])
        return y, x, actual

    def _crop_spec(self, index):
        if self.training:
            rng = np.random.default_rng(_seed(self.seed, self._epoch, index, 'train'))
            record_index = int(rng.integers(len(self.records)))
            stratum = int(index) % 3
            quantile = None
        else:
            record_index, local = divmod(int(index), 3*self.val_columns)
            stratum, column = divmod(local, self.val_columns)
            quantile = .5 if self.val_columns == 1 else column/(self.val_columns-1)
            rng = np.random.default_rng(_seed(self.seed, self.records[record_index]['id'], local, 'validation'))
        data = self.load_record(record_index)
        h, w = data['raw'].shape
        ch, cw = min(h, self.patch_h), min(w, self.patch_w)
        best = None
        for _ in range(12 if self.training else 1):
            ay, ax, actual = self._anchor(data, stratum, rng, quantile)
            y0 = min(max(ay-ch//2, 0), h-ch)
            x0 = min(max(ax-cw//2, 0), w-cw)
            fraction = float(data['roi'][y0:y0+ch, x0:x0+cw].sum())/(self.patch_h*self.patch_w)
            spec = dict(record_index=record_index, crop=[y0, x0, ch, cw], stratum=stratum,
                        actual_stratum=actual, anchor=[ay, ax], roi_fraction=fraction,
                        noise_seed=int(rng.integers(2**63-1)))
            if best is None or fraction > best['roi_fraction']:
                best = spec
            if fraction >= self.min_roi_fraction:
                break
        return best

    def evaluation_manifest(self):
        if self.training:
            raise ValueError('Training patches vary by epoch')
        if self._eval_specs is None:
            self._eval_specs = [self._crop_spec(i) for i in range(len(self))]
        return [dict(index=i, record_id=self.records[s['record_index']]['id'],
                     track_id=self.records[s['record_index']]['track_id'], **s)
                for i, s in enumerate(self._eval_specs)]

    def _noise_patch(self, data, shape, roi, rng):
        h, w = shape
        nh, nw = data['noise'].shape
        ch, cw = min(h, nh), min(w, nw)
        best = None
        for _ in range(32):
            y, x = int(rng.integers(nh-ch+1)), int(rng.integers(nw-cw+1))
            valid = _pad(data['noise_valid'][y:y+ch, x:x+cw], h, w, False)
            score = int(np.count_nonzero(valid & roi))
            candidate = (score, y, x, valid)
            if best is None or score > best[0]:
                best = candidate
            if np.all(valid[roi]):
                break
        score, y, x, valid = best
        if score == 0 and self.noise_scale > 0:
            raise ValueError('Measured background has no valid overlap with sampled ROI')
        noise = _pad(data['noise'][y:y+ch, x:x+cw], h, w)
        return noise, valid, [y+data['noise_row0'], x, ch, cw]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        spec = self._eval_specs[index] if self._eval_specs is not None and not self.training else self._crop_spec(index)
        data = self.load_record(spec['record_index'])
        record = self.records[spec['record_index']]
        y, x, h, w = spec['crop']; sl = np.s_[y:y+h, x:x+w]
        roi = data['roi'][sl]
        rng = np.random.default_rng(spec['noise_seed'])
        noise, noise_valid, noise_crop = self._noise_patch(data, (h, w), roi, rng)
        alpha = float(rng.uniform(self.alpha_min, self.alpha_max)) if self.training else 1.
        observed = data['valid'][sl]
        raw = np.where(observed, data['raw'][sl], 0.)
        corrupted = raw.astype(np.float64) + alpha*self.noise_scale*noise
        supervision = observed & np.isfinite(corrupted)
        if self.noise_scale > 0:
            supervision &= noise_valid
        roi = roi & supervision
        if not roi.any():
            raise ValueError(f"No supervised ROI pixels in sampled patch: {record['id']}")
        bridge = data['bridge'][sl] & roi
        weight = np.where(supervision, np.where(roi, np.where(bridge, self.bridge_weight, 1.), self.context_weight), 0.).astype(np.float32)
        # Missing supervision is not a request to erase observed context.
        target = normalize(raw, self.normalization)
        noisy = normalize(np.where(observed & np.isfinite(corrupted), corrupted, 0.), self.normalization)
        if not np.isfinite(target).all() or not np.isfinite(noisy).all():
            raise FloatingPointError('Non-finite normalized ROI input')
        bins = np.where(roi, data['depth_bin'][sl], -1).astype(np.int64)
        arrays = dict(noisy=noisy, reflection=target, valid_mask=supervision, observation_valid_mask=observed,
                      roi_mask=roi, bridge_mask=bridge, loss_weight=weight, depth_bin=bins)
        result = {k: torch.from_numpy(_pad(v, self.patch_h, self.patch_w, -1 if k == 'depth_bin' else 0)[None])
                  for k, v in arrays.items()}
        result['noisy'] = result['noisy'].float(); result['reflection'] = result['reflection'].float()
        ox, oy = map(int, data['bbox'][:2])
        result.update(track_id=record['track_id'], record_id=record['id'], file=record['id'], alpha=torch.tensor(alpha),
                      crop_xyxy_original=torch.tensor([ox+x, oy+y, ox+x+w, oy+y+h]),
                      noise_crop_yxhw=torch.tensor(noise_crop), stratum=spec['stratum'],
                      actual_stratum=spec['actual_stratum'], roi_fraction=float(roi.sum())/(self.patch_h*self.patch_w),
                      noise_seed=spec['noise_seed'],
                      occupancy_target_met=spec['roi_fraction'] >= self.min_roi_fraction)
        return result


def build_dataloader(manifest_path, batch_size=4, num_workers=0, pin_memory=True, **kwargs):
    if batch_size < 1 or num_workers < 0:
        raise ValueError('Invalid loader batch/worker count')
    dataset = ROIPatchDataset(manifest_path, **kwargs)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                      pin_memory=pin_memory, drop_last=False)
