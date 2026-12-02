"""Masked radar patches, bounded decoded-file cache and reproducible evaluation crops."""
from __future__ import annotations
import json
import math
import random
import re
import zipfile
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def infer_track_id_from_name(filename):
    match = re.search(r'(?:S_)?(\d{8})', Path(filename).stem, re.IGNORECASE)
    return 'S_' + match.group(1) if match else Path(filename).stem


def load_split_files(split_json, split):
    obj = json.loads(Path(split_json).read_text(encoding='utf-8'))
    files = obj['files'][split]
    if not isinstance(files, list) or len(files) != len(set(files)):
        raise ValueError('Split must be a list of unique filenames')
    for name in files:
        if Path(name).name != name:
            raise ValueError(f'Split must contain basenames: {name}')
    return files


def load_log1p_norm_params(summary_json):
    obj = json.loads(Path(summary_json).read_text(encoding='utf-8'))
    norm = obj['recommended_log1p_norm']
    p1, p99 = float(norm['p1']), float(norm['p99'])
    if not np.isfinite([p1, p99]).all() or p99 <= p1:
        raise ValueError('Invalid normalization bounds')
    return p1, p99


def normalize_log1p_percentile(x, p1, p99):
    """Legacy clipped-power baseline, intentionally not a reversible transform."""
    if not np.isfinite([p1, p99]).all() or p99 <= p1:
        raise ValueError('Invalid normalization bounds')
    x = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0., posinf=0., neginf=0.)
    return np.clip((np.log1p(np.maximum(x, 0.)) - p1) / (p99 - p1), 0., 1.).astype(np.float32)


def pad_to_size_2d(arr, target_h, target_w, pad_value=0.):
    if arr.ndim != 2 or min(target_h, target_w) <= 0:
        raise ValueError('Expected a 2D array and positive patch size')
    out = np.full((target_h, target_w), pad_value, dtype=arr.dtype)
    h, w = min(arr.shape[0], target_h), min(arr.shape[1], target_w)
    out[:h, :w] = arr[:h, :w]
    return out


def make_full_valid_mask(reflection_patch, noisy_patch):
    return (np.isfinite(reflection_patch) & np.isfinite(noisy_patch)).astype(np.float32)


def npz_array_shape(archive, key):
    """Read only the NPY header, not the compressed full-track array."""
    with archive.open(key + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f'Unsupported NPY header {version}')
        if dtype.hasobject:
            raise ValueError('Object arrays are not supported')
        return shape


class RadarPatchDataset(Dataset):
    def __init__(self, data_dir='radar_ai_dataset', split_json='outputs/splits/split.json',
                 summary_json='outputs/stats/summary.json', split='train', patch_h=176,
                 patch_w=256, epoch_size=None, alpha_min=0.5, alpha_max=1.5,
                 noise_scaling_factor=5., random_sampling=None, use_npz_mask=True,
                 verbose=True, cache_mb=256):
        self.data_dir, self.split_json, self.summary_json = map(Path, (data_dir, split_json, summary_json))
        self.split, self.patch_h, self.patch_w = split, int(patch_h), int(patch_w)
        self.alpha_min, self.alpha_max = float(alpha_min), float(alpha_max)
        self.noise_scaling_factor, self.use_npz_mask = float(noise_scaling_factor), bool(use_npz_mask)
        self.random_sampling = split == 'train' if random_sampling is None else bool(random_sampling)
        if min(self.patch_h, self.patch_w) <= 0:
            raise ValueError('Patch dimensions must be positive')
        if not np.isfinite([alpha_min, alpha_max, noise_scaling_factor]).all() or not 0 <= alpha_min <= alpha_max or noise_scaling_factor < 0:
            raise ValueError('Invalid noise strength')
        self.p1, self.p99 = load_log1p_norm_params(summary_json)
        self.records = self._build_records(load_split_files(split_json, split))
        if not self.records:
            raise ValueError(f'Empty split: {split}')
        self.epoch_size = int(epoch_size if epoch_size is not None else (10000 if self.random_sampling else max(1000,len(self.records))))
        if self.epoch_size <= 0 or (not self.random_sampling and self.epoch_size < len(self.records)):
            raise ValueError('Evaluation epoch_size must cover every track at least once')
        self._cache, self._cache_bytes = OrderedDict(), 0
        self.cache_limit = max(0, int(cache_mb * 1024 ** 2))
        if verbose:
            print(f'Dataset {split}: {len(self.records)} tracks, {self.epoch_size} patches, '
                  f'{self.patch_h}x{self.patch_w}, mask={self.use_npz_mask}, cache={cache_mb} MiB', flush=True)

    def _build_records(self, file_names):
        records = []
        for name in file_names:
            path = self.data_dir / name
            with zipfile.ZipFile(path) as archive:
                shape = npz_array_shape(archive, 'reflection')
                if len(shape) != 2 or min(shape) == 0 or npz_array_shape(archive, 'noise') != shape:
                    raise ValueError(f'Invalid reflection/noise shape: {path}')
                if self.use_npz_mask and npz_array_shape(archive, 'mask') != shape:
                    raise ValueError(f'Invalid mask shape: {path}')
            records.append(dict(file=name, path=str(path), track_id=infer_track_id_from_name(name),
                                height=shape[0], width=shape[1]))
        return records

    def __len__(self):
        return self.epoch_size

    def _select_record(self, index):
        i = np.random.randint(len(self.records)) if self.random_sampling else index % len(self.records)
        return self.records[i]

    def _choose_crop(self, h, w, index):
        crop_h, crop_w = min(h, self.patch_h), min(w, self.patch_w)
        if self.random_sampling:
            return int(np.random.randint(h-crop_h+1)), int(np.random.randint(w-crop_w+1)), crop_h, crop_w
        # Distribute this track's actual allocated crops over its whole width.
        file_count = len(self.records)
        record_index, repeat = index % file_count, index // file_count
        repeats = (self.epoch_size - 1 - record_index) // file_count + 1
        x0 = (w-crop_w)//2 if repeats == 1 else round(repeat*(w-crop_w)/(repeats-1))
        return (h-crop_h)//2, x0, crop_h, crop_w

    def evaluation_manifest(self):
        if self.random_sampling:
            raise ValueError('Training crops are stochastic')
        return [dict(index=i, file=(r:=self.records[i % len(self.records)])['file'],
                     crop=list(self._choose_crop(r['height'],r['width'],i)), alpha=1.)
                for i in range(len(self))]

    def _make_alpha(self):
        return float(np.random.uniform(self.alpha_min,self.alpha_max)) if self.random_sampling else 1.

    def _read_arrays(self, path):
        key = str(path)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        with np.load(path, allow_pickle=False) as z:
            reflection, noise = np.asarray(z['reflection'],np.float32), np.asarray(z['noise'],np.float32)
            if reflection.shape != noise.shape:
                raise ValueError(f'Noise shape mismatch: {path}')
            mask = np.asarray(z['mask']) if self.use_npz_mask else np.ones_like(reflection,dtype=bool)
            if mask.shape != reflection.shape:
                raise ValueError(f'Mask shape mismatch: {path}')
            valid = (mask > 0) & np.isfinite(mask) & np.isfinite(reflection) & np.isfinite(noise)
            if 'noise_mask' in z:
                nm = z['noise_mask']
                if nm.shape != reflection.shape:
                    raise ValueError(f'Noise mask shape mismatch: {path}')
                valid &= np.isfinite(nm) & (nm > 0)
        arrays = reflection, noise, valid
        size = sum(a.nbytes for a in arrays)
        if size <= self.cache_limit:
            while self._cache and self._cache_bytes + size > self.cache_limit:
                _, evicted = self._cache.popitem(last=False)
                self._cache_bytes -= sum(a.nbytes for a in evicted)
            self._cache[key] = arrays
            self._cache_bytes += size
        return arrays

    def _load_patch(self, record, index):
        reflection, noise, valid = self._read_arrays(record['path'])
        y0,x0,h,w = self._choose_crop(*reflection.shape,index)
        crop = np.s_[y0:y0+h,x0:x0+w]
        ref = np.nan_to_num(reflection[crop],nan=0.,posinf=0.,neginf=0.)
        n = np.nan_to_num(noise[crop],nan=0.,posinf=0.,neginf=0.)
        alpha = self._make_alpha()
        noisy = ref + alpha*self.noise_scaling_factor*n
        mask = valid[crop] & np.isfinite(noisy)
        # Missing stretches can fill an entire crop. Preserve its position and
        # zero mask; metrics exclude it, and training skips wholly empty batches.
        # Zero invalid inputs too, so missing data cannot create bright context.
        ref_norm = normalize_log1p_percentile(np.where(mask,ref,0.),self.p1,self.p99)
        noisy_norm = normalize_log1p_percentile(np.where(mask,noisy,0.),self.p1,self.p99)
        values = [noisy_norm, ref_norm, mask.astype(np.float32)]
        tensors = [torch.from_numpy(pad_to_size_2d(a,self.patch_h,self.patch_w)[None]).float() for a in values]
        return *tensors, torch.tensor(alpha,dtype=torch.float32)

    def __getitem__(self,index):
        record = self._select_record(index)
        noisy,reflection,mask,alpha = self._load_patch(record,index)
        return dict(noisy=noisy,reflection=reflection,mask=mask,alpha=alpha,
                    file=record['file'],track_id=record['track_id'])


def radar_worker_init_fn(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_dataloader(data_dir='radar_ai_dataset', split_json='outputs/splits/split.json',
                     summary_json='outputs/stats/summary.json',split='train',patch_h=176,
                     patch_w=256,epoch_size=None,batch_size=8,num_workers=0,alpha_min=0.5,
                     alpha_max=1.5,noise_scaling_factor=5.,pin_memory=True,verbose=True,cache_mb=256):
    if batch_size < 1 or num_workers < 0:
        raise ValueError('Invalid batch size/worker count')
    dataset = RadarPatchDataset(data_dir,split_json,summary_json,split,patch_h,patch_w,epoch_size,
                                alpha_min,alpha_max,noise_scaling_factor,verbose=verbose,cache_mb=cache_mb)
    return DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=num_workers,
                      pin_memory=pin_memory,drop_last=False,worker_init_fn=radar_worker_init_fn)
