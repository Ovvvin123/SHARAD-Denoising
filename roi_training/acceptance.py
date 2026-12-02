"""Fixed acceptance tests for radar denoisers.

Every method is treated as a black box that maps power blocks to power blocks, so the
ROI baseline, classical filters and Noisier2Noise models are all measured the same way.

Tests, all on fixed 176 x 256 blocks from validation tracks (other splits are refused):
  A  weak-layer injection  how much of a thin band raised by 10%..200% survives
  B  geometry              dipping layers, a 32-column segment, two layers 6 rows apart
  C  brightness            output / input mean ratio per block class and per local-brightness bin
  D  noise reduction       output fluctuation (std / mean) on pure-noise blocks
  E  ratio map             input / output should look like pure speckle
  F  fidelity              peak kept and visibility of layers at slopes 0..0.6 and strengths
                           +10%..+100% (weak dipping layers; real layers are mostly inclined)

Gates (docs/acceptance_gates.md): gate2() looks for hard defects, gate3_fidelity() at the
fidelity of layer strength. Both compare with the along-track running mean of 9 samples
and call a row "borderline" when its mean misses the limit by at most two standard errors.

There is no clean ground truth. Layers are synthetic and injected multiplicatively,
P * (1 + k * g). The same native block is processed with and without the layer and the
two outputs are subtracted, which isolates the method's response to the layer:
retention = response summed over the layer core / injected excess over the same core.
High retention of a synthetic layer does not guarantee that real, irregular layers survive.

A denoiser is any callable ``fn(stack, seed) -> stack``. ``stack`` is a float64 array
(N, 176, 256) of power blocks that are all variants of one native block, and ``seed``
is that block's fixed integer. A method that draws random noise has to derive it from
``seed`` alone, so that every variant of a block sees exactly the same noise.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'radar_acceptance_samples_v1'
DEFAULT_MANIFEST = ROOT / 'runs/roi_v1_data/manifest.json'
DEFAULT_CACHE = ROOT / 'outputs/acceptance_cache'
REVIEW_RESULTS = ROOT / 'review_20261113/results'

PATCH_H, PATCH_W = 176, 256
INTERIOR = slice(32, 224)                    # columns used by the layer statistics
CROP = np.s_[16:-16, 32:-32]                 # block interior used by the fluctuation statistics
GAINS = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0)       # layer excess over the local background
SLOPES = (0.0, 0.1)                          # rows per column; retention averages both
SIGMA = 1.5                                  # vertical Gaussian width of an injected layer, rows
EPS = 1e-7                                   # at or below this a sample is zero fill, not an observation
CLASSES = ('roi_weak', 'roi_layered', 'pure_noise')
WEAK_MAX, LAYERED_RANGE = 1.15, (1.4, 3.0)   # block median / noise floor
BOTTOM_RATIO = 0.10
BRIGHTNESS_EDGES = (0.85, 1.0, 1.2, 1.5, 2.3, 4.5)   # local mean / noise floor
CELL_H, CELL_W, CELL_GAP = 8, 16, 1          # brightness cells; neighbours skip CELL_GAP cells
GEOMETRY_KEYS = ('slope0.3_core', 'slope0.3_peak', 'slope0.6_core', 'slope0.6_peak',
                 'short_core', 'short_tail', 'double_valley_contrast')
# Fidelity cells: every slope with every strength, so weak layers are also judged at the
# inclinations real layers have. Peak = within PEAK_HALF_WIDTH rows of the layer line.
FIDELITY_SLOPES, FIDELITY_GAINS, PEAK_HALF_WIDTH = (0.0, 0.1, 0.3, 0.6), (0.1, 0.3, 1.0), 0.75
RESAMPLES, RESAMPLE_SEED = 1000, 20261117    # blocks are resampled for the error of a ratio of means

# earlier measurements on 20 / 20 / 48 blocks, kept for the replication check (gate 1)
REVIEW_NUMBERS = (
    ('best_roi', 'retention', 'roi_weak', '+10%', 0.59), ('best_roi', 'retention', 'roi_weak', '+30%', 0.73),
    ('best_roi', 'retention', 'roi_weak', '+100%', 1.09), ('best_roi', 'retention', 'pure_noise', '+10%', 0.07),
    ('best_roi', 'retention', 'pure_noise', '+30%', 0.32), ('best_roi', 'retention', 'pure_noise', '+100%', 1.28),
    ('best_roi', 'mean_ratio', 'roi_weak', None, 0.87), ('best_roi', 'mean_ratio', 'roi_layered', None, 0.98),
    ('best_roi', 'mean_ratio', 'pure_noise', None, 0.64), ('best_roi', 'cv_out', 'pure_noise', None, 0.24),
    ('last_roi', 'retention', 'roi_weak', '+10%', 0.74), ('last_roi', 'retention', 'roi_weak', '+30%', 0.90),
    ('boxcar9', 'retention', 'roi_weak', '+10%', 1.00), ('boxcar9', 'retention', 'pure_noise', '+10%', 1.00),
    ('boxcar9', 'mean_ratio', 'roi_weak', None, 1.00), ('boxcar9', 'mean_ratio', 'pure_noise', None, 1.00),
    ('boxcar9', 'cv_out', 'pure_noise', None, 0.19),
)
GATE1_TOLERANCE = 0.05

_ROWS = np.arange(PATCH_H, dtype=np.float64)[:, None]
_COLS = np.arange(PATCH_W, dtype=np.float64)[None, :]


def gain_key(gain):
    return f'+{round(gain * 100)}%'


def _varies(spread, level):
    """False for a spread that is only floating-point rounding around a constant level."""
    return spread > 1e-12 * abs(float(level))


def layer_offset(slope, centre=PATCH_H / 2):
    """Signed row distance of every pixel from a straight layer through the block centre."""
    return _ROWS - (centre + slope * (_COLS - PATCH_W / 2))


def layer_profile(offset):
    return np.exp(-0.5 * (offset / SIGMA) ** 2)


class _LineAverager:
    """Means along lines parallel to a layer, used for the along-layer detectability z-score."""

    def __init__(self, offset):
        lines = np.round(offset[:, INTERIOR]).astype(np.int64)
        first = int(lines.min())
        self.labels = (lines - first).ravel()
        self.counts = np.bincount(self.labels)
        distances = np.arange(len(self.counts)) + first
        usable = self.counts > 100
        self.centre = int(np.flatnonzero(distances == 0)[0])
        if not usable[self.centre]:
            raise ValueError('Layer line is too short for a detectability estimate')
        self.others = np.flatnonzero(usable & (np.abs(distances) >= 8) & (np.abs(distances) <= 60))

    def z(self, image):
        """None when the parallel lines do not vary at all (a perfectly flat image)."""
        sums = np.bincount(self.labels, weights=image[:, INTERIOR].ravel(), minlength=len(self.counts))
        means = sums / np.maximum(self.counts, 1)
        others = means[self.others]
        spread = float(others.std(ddof=1))
        return float((means[self.centre] - others.mean()) / spread) if _varies(spread, others.mean()) else None


def _build_variants():
    """Gain fields g of every injected case; a processed block is block * (1 + gain * g)."""
    variants = []
    for slope in SLOPES:
        offset = layer_offset(slope)
        distance = np.abs(offset)[:, INTERIOR]
        shared = dict(lines=_LineAverager(offset), core=distance <= 3, peak=distance <= 0.5,
                      near=(distance > 3) & (distance <= 10), on=distance <= 1,
                      off=(distance >= 6) & (distance <= 20), peak_wide=distance <= PEAK_HALF_WIDTH)
        for gain in GAINS:
            variants.append(dict(kind='layer', slope=slope, gain=gain, field=layer_profile(offset), **shared))
    for slope in (0.3, 0.6):
        offset = layer_offset(slope)
        distance = np.abs(offset)[:, INTERIOR]
        variants.append(dict(kind='dip', name=f'slope{slope}', slope=slope, gain=1.0, field=layer_profile(offset),
                             core=distance <= 3, peak=distance <= 0.75, peak_wide=distance <= PEAK_HALF_WIDTH,
                             on=distance <= 1, off=(distance >= 6) & (distance <= 20)))
    offset = layer_offset(0.0)
    near_layer = np.abs(offset) <= 3
    segment = (_COLS >= 112) & (_COLS < 144)
    tail = ((_COLS >= 80) & (_COLS < 112)) | ((_COLS >= 144) & (_COLS < 176))
    variants.append(dict(kind='short', gain=1.0, field=layer_profile(offset) * segment,
                         core=near_layer & segment, tail=near_layer & tail))
    variants.append(dict(kind='double', gain=1.0, rows=(PATCH_H // 2 - 3, PATCH_H // 2, PATCH_H // 2 + 3),
                         field=layer_profile(layer_offset(0.0, PATCH_H / 2 - 3))
                         + layer_profile(layer_offset(0.0, PATCH_H / 2 + 3))))
    # weak dipping layers for the fidelity cells; appended last so the cases above keep their index
    for slope in (0.3, 0.6):
        offset = layer_offset(slope)
        distance = np.abs(offset)[:, INTERIOR]
        for gain in (0.1, 0.3):
            variants.append(dict(kind='dip_weak', slope=slope, gain=gain, field=layer_profile(offset),
                                 core=distance <= 3, peak_wide=distance <= PEAK_HALF_WIDTH, on=distance <= 1,
                                 off=(distance >= 6) & (distance <= 20)))
    return tuple(variants)


VARIANTS = _build_variants()


def _minus(a, b):
    return None if a is None or b is None else a - b


def _difference_std(values):
    """Fluctuation estimated from differences of horizontally adjacent pixels."""
    return float(np.sqrt(np.mean(np.diff(values, axis=1) ** 2) / 2))


def coherent_fraction(values, width=24):
    """Share of the variance that survives averaging over `width` columns (white noise: 1 / width)."""
    height, columns = values.shape
    total = float(values.var())
    if total <= 0:
        return None
    blocks = values[:, :columns // width * width].reshape(height, columns // width, width).mean(axis=2)
    return float(blocks.var() / total)


def brightness_cells(block, output, floor):
    """Input and output sums of small cells, grouped by the input mean of separated neighbours.

    A cell is binned by the cells CELL_GAP + 1 positions to its left and right, never by
    itself: binning a noisy cell by its own value would make dark cells look brightened
    and bright cells look dimmed even for a method that changes nothing.
    """
    rows, columns = PATCH_H // CELL_H, PATCH_W // CELL_W
    shape = (rows, CELL_H, columns, CELL_W)
    cell_in = block[:rows * CELL_H, :columns * CELL_W].reshape(shape).mean(axis=(1, 3))
    cell_out = output[:rows * CELL_H, :columns * CELL_W].reshape(shape).mean(axis=(1, 3))
    step = CELL_GAP + 1
    first, last = INTERIOR.start // CELL_W, INTERIOR.stop // CELL_W
    if first < step or last > columns - step:
        raise ValueError('Brightness cells need neighbours inside the block')
    inner = slice(2, rows - 2)                # skip the block's top and bottom edge
    local = (cell_in[inner, first - step:last - step] + cell_in[inner, first + step:last + step]) / 2
    bins = np.digitize(local / floor, BRIGHTNESS_EDGES).ravel()
    size = len(BRIGHTNESS_EDGES) + 1
    return dict(cells=np.bincount(bins, minlength=size).tolist(),
                input=np.bincount(bins, weights=cell_in[inner, first:last].ravel(), minlength=size).tolist(),
                output=np.bincount(bins, weights=cell_out[inner, first:last].ravel(), minlength=size).tolist())


def _fidelity_cell(variant, injected, response, source, result):
    """Peak kept and the layer's own contrast over the fluctuation of its surroundings, before and after.

    All four images are interior columns: the injected excess, the method's response to it, the native
    block and the method's output for the native block. The visibility is only a clean measure on
    pure-noise blocks: elsewhere the surroundings contain real layers.
    """
    off = variant['off']
    spread_in, spread_out = float(source[off].std()), float(result[off].std())
    return dict(slope=variant['slope'], gain=variant['gain'],
                peak=float(response[variant['peak_wide']].sum() / injected[variant['peak_wide']].sum()),
                core=float(response[variant['core']].sum() / injected[variant['core']].sum()),
                visibility_in=float(injected[variant['on']].mean() / spread_in)
                if _varies(spread_in, source[off].mean()) else None,
                visibility_out=float(response[variant['on']].mean() / spread_out)
                if _varies(spread_out, result[off].mean()) else None)


def probe_block(block, denoise, seed, floor):
    """Run every test on one native block and return its raw per-block numbers."""
    block = np.asarray(block, dtype=np.float64)
    if block.shape != (PATCH_H, PATCH_W) or not np.isfinite(block).all() or block.min() <= EPS:
        raise ValueError('Acceptance blocks must be 176 x 256, finite and strictly positive')
    stack = np.empty((len(VARIANTS) + 1, PATCH_H, PATCH_W))
    stack[0] = block
    for index, variant in enumerate(VARIANTS, 1):
        stack[index] = block * (1 + variant['gain'] * variant['field'])
    out = np.asarray(denoise(stack.copy(), int(seed)), dtype=np.float64)
    if out.shape != stack.shape or not np.isfinite(out).all():
        raise ValueError('A denoiser must return finite blocks of the input shape')
    base = out[0]
    source, result = block[CROP], base[CROP]
    positive = (source > 0) & (result > 0)
    log_ratio = np.log(np.where(positive, source, 1.) / np.where(positive, result, 1.))
    record = dict(
        mean_ratio=float(base[:, INTERIOR].mean() / block[:, INTERIOR].mean()),
        sigma_ratio=_difference_std(base[:, INTERIOR]) / _difference_std(block[:, INTERIOR]),
        cv_in=float(source.std() / source.mean()),
        cv_out=float(result.std() / result.mean()) if result.mean() > 0 else None,
        negative_fraction=float((result < 0).mean()),
        coherent_in=coherent_fraction(np.arcsinh(source / floor)),
        coherent_out=coherent_fraction(np.arcsinh(result / floor)),
        ratio_mean=float(np.mean(source[positive] / result[positive])) if positive.any() else None,
        ratio_log_mean=float(log_ratio[positive].mean()) if positive.any() else None,
        ratio_log_std=float(log_ratio[positive].std()) if positive.any() else None,
        ratio_coherent=coherent_fraction(np.where(positive, log_ratio, log_ratio[positive].mean()))
        if positive.any() else None,
        ratio_valid_fraction=float(positive.mean()),
        brightness=brightness_cells(block, base, floor), layers=[], geometry={}, fidelity=[])
    baseline_z = {}
    for index, variant in enumerate(VARIANTS, 1):
        injected, response = stack[index] - block, out[index] - base
        if variant['kind'] in ('layer', 'dip', 'dip_weak') and variant['gain'] in FIDELITY_GAINS:
            record['fidelity'].append(_fidelity_cell(variant, injected[:, INTERIOR], response[:, INTERIOR],
                                                     block[:, INTERIOR], base[:, INTERIOR]))
        if variant['kind'] == 'layer':
            lines = variant['lines']
            if variant['slope'] not in baseline_z:
                baseline_z[variant['slope']] = (lines.z(block), lines.z(base))
            z_in, z_out = baseline_z[variant['slope']]
            inj, resp = injected[:, INTERIOR], response[:, INTERIOR]

            def contrast(image, on=variant['on'], off=variant['off']):
                values = image[:, INTERIOR]
                spread, level = float(values[off].std()), float(values[off].mean())
                return float((values[on].mean() - level) / spread) if _varies(spread, level) else None

            core = float(inj[variant['core']].sum())
            record['layers'].append(dict(
                slope=variant['slope'], gain=variant['gain'],
                retention=float(resp[variant['core']].sum() / core),
                peak_retention=float(resp[variant['peak']].sum() / inj[variant['peak']].sum()),
                spill=float(resp[variant['near']].sum() / core),
                cnr_in=contrast(stack[index]), cnr_out=contrast(out[index]),
                z_in=_minus(lines.z(stack[index]), z_in), z_out=_minus(lines.z(out[index]), z_out)))
        elif variant['kind'] == 'dip':
            inj, resp = injected[:, INTERIOR], response[:, INTERIOR]
            for part in ('core', 'peak'):
                mask = variant[part]
                record['geometry'][f"{variant['name']}_{part}"] = float(resp[mask].sum() / inj[mask].sum())
        elif variant['kind'] == 'short':
            core = float(injected[variant['core']].sum())
            record['geometry']['short_core'] = float(response[variant['core']].sum() / core)
            record['geometry']['short_tail'] = float(response[variant['tail']].sum() / core)
        elif variant['kind'] == 'double':
            upper, valley, lower = variant['rows']
            profile_in, profile_out = injected[:, INTERIOR].mean(axis=1), response[:, INTERIOR].mean(axis=1)
            record['geometry']['double_valley_contrast'] = float(
                ((profile_out[upper] + profile_out[lower]) / 2 - profile_out[valley])
                / ((profile_in[upper] + profile_in[lower]) / 2 - profile_in[valley]))
    return record


def _stats(values):
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(values):
        return dict(mean=None, sd=None, se=None, median=None, n=0)
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.
    return dict(mean=float(values.mean()), sd=sd, se=sd / float(np.sqrt(len(values))),
                median=float(np.median(values)), n=int(len(values)))


def fidelity_key(slope, gain):
    return f'slope {slope:g}, {gain_key(gain)}'


def _resample_indices(count):
    """The same block resamples for every statistic of a class, so that their errors are comparable."""
    return np.random.default_rng(RESAMPLE_SEED).integers(count, size=(RESAMPLES, count))


def _pooled_brightness(rows):
    """Pooled output / input per brightness bin; ``se`` comes from resampling the blocks."""
    size = len(BRIGHTNESS_EDGES) + 1
    cells = np.sum([row['brightness']['cells'] for row in rows], axis=0)
    inputs = np.array([row['brightness']['input'] for row in rows], dtype=np.float64)
    outputs = np.array([row['brightness']['output'] for row in rows], dtype=np.float64)
    total_in, total_out = inputs.sum(axis=0), outputs.sum(axis=0)
    errors = np.full(size, np.nan)
    if len(rows) > 1:
        draws = _resample_indices(len(rows))
        with np.errstate(divide='ignore', invalid='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            errors = np.nanstd(outputs[draws].sum(axis=1) / inputs[draws].sum(axis=1), axis=0)
    edges = (0.,) + BRIGHTNESS_EDGES + (float('inf'),)
    return [dict(low=edges[i], high=edges[i + 1] if np.isfinite(edges[i + 1]) else None, cells=int(cells[i]),
                 mean_ratio=float(total_out[i] / total_in[i]) if total_in[i] > 0 else None,
                 se=float(errors[i]) if total_in[i] > 0 and np.isfinite(errors[i]) else None)
            for i in range(size)]


def _fidelity_summary(rows):
    """Class means of the fidelity cells: peak kept, and the visibility after / before as a ratio of means."""
    draws = _resample_indices(len(rows))
    summary = {}
    for slope in FIDELITY_SLOPES:
        for gain in FIDELITY_GAINS:
            cells = [next(c for c in row['fidelity'] if c['slope'] == slope and c['gain'] == gain) for row in rows]
            seen_in = np.array([c['visibility_in'] for c in cells], dtype=np.float64)      # None becomes NaN
            seen_out = np.array([c['visibility_out'] for c in cells], dtype=np.float64)
            ratio = error = None
            if np.isfinite(seen_in).all() and np.isfinite(seen_out).all() and seen_in.mean() != 0:
                ratio = float(seen_out.mean() / seen_in.mean())
                error = float(np.std(seen_out[draws].mean(axis=1) / seen_in[draws].mean(axis=1))) if len(rows) > 1 else 0.
            summary[fidelity_key(slope, gain)] = dict(
                slope=slope, gain=gain_key(gain), peak=_stats([c['peak'] for c in cells]),
                core=float(np.mean([c['core'] for c in cells])), visibility_ratio=ratio, visibility_ratio_se=error)
    return summary


def aggregate(records):
    """Class-level summary. Retention is the block mean of the two-slope average."""
    summary = {}
    for cls in CLASSES:
        rows = [r for r in records if r['class'] == cls]
        if not rows:
            continue
        entry = dict(blocks=len(rows), tracks=len({r['track_id'] for r in rows}))
        for key in ('mean_ratio', 'sigma_ratio', 'cv_in', 'cv_out', 'negative_fraction', 'coherent_in',
                    'coherent_out', 'ratio_mean', 'ratio_log_mean', 'ratio_log_std', 'ratio_coherent'):
            entry[key] = _stats([r[key] for r in rows])
        entry['blocks_with_negative_output'] = int(sum(r['negative_fraction'] > 0 for r in rows))
        entry['retention'] = {}
        for gain in GAINS:
            cases = [[c for c in r['layers'] if c['gain'] == gain] for r in rows]
            stats = _stats([np.mean([c['retention'] for c in block]) for block in cases])
            z_in = _stats([_stats([c['z_in'] for c in block])['mean'] for block in cases])['mean']
            z_out = _stats([_stats([c['z_out'] for c in block])['mean'] for block in cases])['mean']
            stats.update(z_in=z_in, z_out=z_out,
                         detectability_ratio=z_out / z_in if z_in and z_out is not None else None,
                         peak_retention=float(np.mean([c['peak_retention'] for block in cases for c in block])),
                         spill=float(np.mean([c['spill'] for block in cases for c in block])))
            entry['retention'][gain_key(gain)] = stats
        means = [v['mean'] for v in entry['retention'].values()]
        entry['retention_spread'] = max(means) - min(means)
        entry['geometry'] = {key: _stats([r['geometry'][key] for r in rows]) for key in GEOMETRY_KEYS}
        entry['brightness_bins'] = _pooled_brightness(rows)
        if all(r.get('fidelity') for r in rows):
            entry['fidelity'] = _fidelity_summary(rows)
        summary[cls] = entry
    roi = [r for r in records if r['class'] in ('roi_weak', 'roi_layered')]
    if roi:
        summary['roi_brightness_bins'] = _pooled_brightness(roi)
    return summary


def run_acceptance(methods, samples, blocks, progress=print):
    """Measure every method on the fixed blocks. Returns (per-block records, summaries) by method."""
    if len(samples) != len(blocks):
        raise ValueError('Samples and blocks differ in number')
    records, summaries = {}, {}
    for name, denoise in methods.items():
        started = time.monotonic()
        rows = []
        for sample, block in zip(samples, blocks):
            row = probe_block(block, denoise, sample['seed'], sample['floor'])
            row.update({'id': sample['id'], 'class': sample['class'], 'track_id': sample['track_id']})
            rows.append(row)
        records[name], summaries[name] = rows, aggregate(rows)
        progress(f'acceptance: {name}, {len(rows)} blocks, {time.monotonic() - started:.1f}s')
    return records, summaries


# ---------------------------------------------------------------- denoisers

def identity(stack, seed=0):
    """No processing: the reference every other method is compared with."""
    return np.array(stack, dtype=np.float64, copy=True)


def boxcar9(stack, seed=0, width=9):
    """Along-track running mean of `width` samples in power, reflected at the block edges."""
    half = width // 2
    padded = np.pad(np.asarray(stack, dtype=np.float64), ((0, 0), (0, 0), (half, half)), mode='reflect')
    return np.lib.stride_tricks.sliding_window_view(padded, width, axis=-1).mean(axis=-1)


def boxcar(width):
    """An along-track running mean of an odd ``width`` as a block denoiser; boxcar9 is the fixed reference width.

    The widths form the linear reference line: how much detail the simplest filter keeps
    at each amount of noise reduction (roi_training.acceptance_reference).
    """
    if width < 3 or width % 2 == 0 or width // 2 >= PATCH_W:
        raise ValueError('The running-mean width must be an odd number from 3 that fits a block')

    def denoise(stack, seed=0):
        return boxcar9(stack, seed, width)
    return denoise


def roi_v1_denoiser(checkpoint_path, device='cuda', amp=False):
    """Direct inference with a frozen roi_training_v1 checkpoint, one forward pass per block.

    Mixed precision is off by default, to match the earlier full-precision measurements.
    """
    import torch
    from experiment_utils import sha256_file
    from roi_training.prepare import normalize, inverse_normalize
    from roi_training.train import build_model

    checkpoint_path = Path(checkpoint_path).resolve()
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('pipeline') != 'roi_training_v1':
        raise ValueError('Expected a roi_training_v1 checkpoint')
    contract = checkpoint['contract']
    for name, expected in contract['source_sha256'].items():
        source = ROOT / name
        if not source.is_file() or sha256_file(source) != expected:
            raise ValueError(f'Frozen source changed or missing, the checkpoint cannot be verified: {name}')
    norm = contract['normalization']
    model = build_model(argparse.Namespace(**checkpoint['args'])).to(device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    @torch.no_grad()
    def denoise(stack, seed=0):
        tensor = torch.from_numpy(normalize(stack, norm)[:, None]).to(device)
        with torch.amp.autocast(device_type=device.type, enabled=amp and device.type == 'cuda'):
            removed = model(tensor)
        restored = (tensor - removed.float()).cpu().numpy()[:, 0]
        return inverse_normalize(restored, norm).astype(np.float64)

    info = dict(kind='roi_training_v1', checkpoint=str(checkpoint_path), checkpoint_sha256=sha256_file(checkpoint_path),
                checkpoint_epoch=int(checkpoint['epoch']), inference='native block, no added noise, no correction',
                mixed_precision=bool(amp), normalization=norm)
    return denoise, info


# ---------------------------------------------------------------- fixed samples

def _hash_int(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:4], 'little')


def _block_sha256(block):
    return hashlib.sha256(np.ascontiguousarray(block, dtype='<f4').tobytes()).hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _validation_records(manifest_path):
    """Validation records of the frozen ROI manifest, by track."""
    from roi_training.prepare import load_manifest
    manifest = load_manifest(manifest_path, verify_files=False)
    by_track = {}
    for record in manifest['records']:
        if record['split'] == 'val':
            by_track.setdefault(record['track_id'], []).append(record)
    return by_track


def read_bottom_band(record):
    """Exact bottom-band samples, their validity and the track's mean noise floor.

    Valid means finite, above EPS and outside every guarded ROI (roi_training.dataset.read_background).
    """
    from roi_training.dataset import read_background
    _, outside_roi, row0, _ = read_background(record, BOTTOM_RATIO)
    mapped = np.memmap(record['source_img'], mode='r', dtype='<f4', shape=tuple(record['original_shape']))
    band = np.array(mapped[row0:, :], dtype=np.float32)
    del mapped
    valid = outside_roi & np.isfinite(band) & (band > EPS)
    if not valid.any():
        raise ValueError(f"No valid bottom-band samples: {record['track_id']}")
    return band, valid, int(row0), float(band[valid].mean(dtype=np.float64))


def read_roi_crop(record):
    with np.load(record['npz_path'], allow_pickle=False) as arrays:
        raw = np.asarray(arrays['input_raw'], dtype=np.float32)
        observed = np.asarray(arrays['valid_mask'], bool) & np.isfinite(raw) & (raw > EPS)
        roi = np.asarray(arrays['roi_mask'], bool) & observed
    return raw, observed, roi


def roi_candidates(raw, observed, roi, floor, columns_ok=None):
    """Grid blocks that are at least 98% ROI, fully observed, and clearly weak or clearly layered.

    ``columns_ok`` (one flag per crop column) additionally keeps blocks off unusable columns.
    """
    found = {'roi_weak': [], 'roi_layered': []}
    for y in range(0, raw.shape[0] - PATCH_H + 1, 44):
        for x in range(0, raw.shape[1] - PATCH_W + 1, 64):
            window = np.s_[y:y + PATCH_H, x:x + PATCH_W]
            if roi[window].mean() < 0.98 or not observed[window].all():
                continue
            if columns_ok is not None and not columns_ok[x:x + PATCH_W].all():
                continue
            ratio = float(np.median(raw[window]) / floor)
            if ratio <= WEAK_MAX:
                found['roi_weak'].append((y, x, ratio))
            elif LAYERED_RANGE[0] <= ratio <= LAYERED_RANGE[1]:
                found['roi_layered'].append((y, x, ratio))
    return found


def noise_candidates(band, valid, margin=32, usable=None):
    """Bottom-band blocks away from invalid columns and free of bright anomalies.

    ``usable`` (the speckle module's cell mask) additionally keeps blocks inside the part of
    the band that counts as a sample of the native noise.
    """
    found = []
    for y in range(4, band.shape[0] - PATCH_H + 1, PATCH_H):
        for x in range(0, band.shape[1] - PATCH_W + 1, PATCH_W):
            if not valid[:, max(0, x - margin):x + PATCH_W + margin].all():
                continue
            if usable is not None and not usable[y:y + PATCH_H, x:x + PATCH_W].all():
                continue
            block = band[y:y + PATCH_H, x:x + PATCH_W].astype(np.float64)
            cells = block.reshape(PATCH_H // 8, 8, PATCH_W // 8, 8).mean(axis=(1, 3))
            if cells.max() <= 2 * block.mean():
                found.append((y, x, float(np.median(block) / block.mean())))
    return found


def _sample(cls, record, y, x, block, floor, seed, **extra):
    identifier = f"{cls}/{record['track_id']}/{y}_{x}"
    return dict(id=identifier, track_id=record['track_id'], record_id=record['id'], y=int(y), x=int(x),
                floor=float(floor), median_over_floor=float(np.median(block) / floor),
                seed=_hash_int(seed, identifier), sha256=_block_sha256(block), **{'class': cls}, **extra)


def select_samples(manifest_path=DEFAULT_MANIFEST, per_class=60, seed=20261115, progress=print, fields=None):
    """Draw the fixed blocks: at most one block per class from each validation track.

    Tracks are visited in a seeded random order until every class is full. ROI
    coordinates are relative to the exported ROI crop, bottom-band coordinates to
    the original radargram.

    ``fields`` (roi_training.dataset_n2n.SpeckleFields) applies the speckle module's masks:
    pure-noise blocks lie entirely in the part of the bottom band that is usable as noise,
    ROI blocks avoid data gaps, dim stripes, their guard columns and both track ends, and
    the noise floor is the mean of the usable band samples.
    """
    by_track = _validation_records(manifest_path)
    tracks = sorted(by_track)
    order = np.random.default_rng(seed).permutation(len(tracks))
    chosen = {cls: [] for cls in CLASSES}
    scanned = 0
    for index in order:
        if all(len(chosen[cls]) >= per_class for cls in CLASSES):
            break
        track = tracks[int(index)]
        record = by_track[track][0]
        rng = np.random.default_rng(_hash_int(seed, track))
        scanned += 1
        try:
            band, valid, row0, floor = read_bottom_band(record)
        except ValueError:
            continue
        usable = columns_ok = None
        if fields is not None:
            from roi_training.speckle import GUARD
            usable = fields.field(track)['valid']
            if not usable.any():
                continue
            floor = float(band[usable].mean(dtype=np.float64))
            track_columns = ~fields.blocked_columns(track)
            track_columns[:GUARD] = track_columns[-GUARD:] = False
            x0, _, x1, _ = record['bbox_xyxy_exclusive']
            columns_ok = track_columns[x0:x1]
        if len(chosen['pure_noise']) < per_class:
            candidates = noise_candidates(band, valid, usable=usable)
            if candidates:
                y, x, _ = candidates[int(rng.integers(len(candidates)))]
                chosen['pure_noise'].append(_sample('pure_noise', record, row0 + y, x, band[y:y + PATCH_H, x:x + PATCH_W],
                                                    floor, seed, source='bottom_band'))
        wanted = [cls for cls in ('roi_weak', 'roi_layered') if len(chosen[cls]) < per_class]
        if wanted:
            raw, observed, roi = read_roi_crop(record)
            candidates = roi_candidates(raw, observed, roi, floor, columns_ok)
            for cls in wanted:
                if candidates[cls]:
                    y, x, _ = candidates[cls][int(rng.integers(len(candidates[cls])))]
                    x0, y0 = record['bbox_xyxy_exclusive'][:2]
                    chosen[cls].append(_sample(cls, record, y, x, raw[y:y + PATCH_H, x:x + PATCH_W], floor, seed,
                                               source='roi_crop', y_original=int(y0 + y), x_original=int(x0 + x)))
        if scanned % 20 == 0:
            progress(f'select: {scanned} tracks scanned, ' + ', '.join(f'{c} {len(chosen[c])}' for c in CLASSES))
    short = {cls: len(chosen[cls]) for cls in CLASSES if len(chosen[cls]) < per_class}
    if short:
        raise ValueError(f'Validation tracks do not provide {per_class} blocks per class: {short}')
    samples = [sample for cls in CLASSES for sample in chosen[cls]]
    return dict(schema=SCHEMA, name='validation blocks, one per class and track',
                created_at=datetime.now(timezone.utc).isoformat(), split='val', patch=[PATCH_H, PATCH_W],
                manifest_sha256=_file_sha256(manifest_path),
                selection=dict(seed=seed, per_class=per_class, tracks_scanned=scanned, validation_tracks=len(tracks),
                               roi_grid=[44, 64], roi_fraction_min=0.98, roi_weak_median_over_floor_max=WEAK_MAX,
                               roi_layered_median_over_floor=list(LAYERED_RANGE), bottom_ratio=BOTTOM_RATIO,
                               noise_column_margin=32, noise_anomaly='reject if any 8x8 mean exceeds 2x the block mean',
                               floor=('mean of valid bottom-band samples outside guarded ROIs' if fields is None else
                                      'mean of the bottom-band samples usable as speckle'),
                               speckle_masks=fields is not None,
                               speckle_fields_index_sha256=(None if fields is None else
                                                            _file_sha256(fields.index_path))),
                samples=samples)


def import_review_samples(manifest_path=DEFAULT_MANIFEST, results=REVIEW_RESULTS, progress=print):
    """The 88 blocks of the first measurement with the values recorded then, for an exact replication check."""
    by_track = _validation_records(manifest_path)
    names = {'floor': 'roi_weak', 'layered': 'roi_layered', 'pure_noise_bottom_band': 'pure_noise'}
    def read(name):
        return json.loads((Path(results) / name).read_text(encoding='utf-8'))

    best = read('exp_roi.json') + read('exp_noise.json')
    last = {(r['track'], r['cls'], r['y'], r['x']): r for r in read('exp_roi_last.json')}
    cache, samples = {}, []
    for row in best:
        track, cls = row['track'], names[row['cls']]
        if track not in by_track:
            raise ValueError(f'Review block is not on a validation track: {track}')
        record = by_track[track][0]
        if track not in cache:
            cache[track] = (read_bottom_band(record), read_roi_crop(record))
            progress(f'review: loaded {track}')
        (band, _, row0, floor), (raw, _, _) = cache[track]
        y, x = int(row['y']), int(row['x'])
        if cls == 'pure_noise':
            block, extra = band[y - row0:y - row0 + PATCH_H, x:x + PATCH_W], dict(source='bottom_band')
        else:
            x0, y0 = record['bbox_xyxy_exclusive'][:2]
            block = raw[y:y + PATCH_H, x:x + PATCH_W]
            extra = dict(source='roi_crop', y_original=int(y0 + y), x_original=int(x0 + x))
        reference = {'best_roi': _review_values(row)}
        key = (row['track'], row['cls'], row['y'], row['x'])
        if key in last:
            reference['last_roi'] = _review_values(last[key])
        samples.append(_sample(cls, record, y, x, block, floor, 20261113, reference=reference, **extra))
    return dict(schema=SCHEMA, name='blocks of the 2026-11-13 review (20 weak, 20 layered, 48 pure noise)',
                created_at=datetime.now(timezone.utc).isoformat(), split='val', patch=[PATCH_H, PATCH_W],
                manifest_sha256=_file_sha256(manifest_path),
                selection=dict(source='review_20261113/results/exp_roi.json, exp_roi_last.json, exp_noise.json',
                               floor='mean of valid bottom-band samples outside guarded ROIs'),
                samples=samples)


def _review_values(row):
    return dict(mean_ratio=row['mean_ratio'], sigma_ratio=row['sigma_ratio'],
                layers=[dict(slope=c['slope'], gain=c['k'], retention=c['retention'], z_in=c['z_in'], z_out=c['z_out'])
                        for c in row['cases']])


def load_blocks(document, manifest_path=DEFAULT_MANIFEST, cache_dir=DEFAULT_CACHE, progress=print):
    """Read the fixed blocks, verifying split, manifest and every block's recorded sha256."""
    if document.get('schema') != SCHEMA or document.get('patch') != [PATCH_H, PATCH_W]:
        raise ValueError('Unsupported acceptance sample file')
    if document['manifest_sha256'] != _file_sha256(manifest_path):
        raise ValueError('Acceptance samples were selected from a different ROI manifest')
    samples = document['samples']
    if len({s['id'] for s in samples}) != len(samples):
        raise ValueError('Duplicate acceptance sample')
    by_track = _validation_records(manifest_path)
    for sample in samples:
        if sample['track_id'] not in by_track or sample['class'] not in CLASSES:
            raise ValueError(f"Acceptance sample is not a known validation block: {sample['id']}")
    digest = hashlib.sha256('|'.join(s['sha256'] for s in samples).encode()).hexdigest()[:16]
    cache = Path(cache_dir) / f'blocks_{digest}.npz' if cache_dir else None
    if cache is not None and cache.is_file():
        with np.load(cache, allow_pickle=False) as arrays:
            blocks = arrays['blocks']
    else:
        blocks = np.empty((len(samples), PATCH_H, PATCH_W), np.float32)
        loaded = {}
        for index, sample in enumerate(samples):
            track, record = sample['track_id'], by_track[sample['track_id']][0]
            if sample['source'] == 'bottom_band':
                if (track, 'band') not in loaded:
                    loaded[track, 'band'] = np.memmap(record['source_img'], mode='r', dtype='<f4',
                                                      shape=tuple(record['original_shape']))
                source = loaded[track, 'band']
            else:
                if (track, 'roi') not in loaded:
                    with np.load(record['npz_path'], allow_pickle=False) as arrays:
                        loaded[track, 'roi'] = np.asarray(arrays['input_raw'], dtype=np.float32)
                source = loaded[track, 'roi']
            blocks[index] = source[sample['y']:sample['y'] + PATCH_H, sample['x']:sample['x'] + PATCH_W]
        progress(f'acceptance: read {len(samples)} blocks from {len({s["track_id"] for s in samples})} tracks')
    if len(blocks) != len(samples):
        raise ValueError('Cached acceptance blocks do not match the sample file')
    for sample, block in zip(samples, blocks):
        if block.shape != (PATCH_H, PATCH_W) or _block_sha256(block) != sample['sha256']:
            raise ValueError(f"Block content differs from the frozen sample: {sample['id']}")
    if cache is not None and not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, blocks=blocks)
    return blocks.astype(np.float64)


# ---------------------------------------------------------------- reports

def compare_with_review(records, samples):
    """Per-block differences from the recorded values (same blocks, same checkpoints)."""
    result = {}
    by_id = {s['id']: s for s in samples}
    for method, rows in records.items():
        retention, ratio, sigma = [], [], []
        for row in rows:
            reference = by_id[row['id']].get('reference', {}).get(method)
            if reference is None:
                continue
            ratio.append(row['mean_ratio'] - reference['mean_ratio'])
            sigma.append(row['sigma_ratio'] - reference['sigma_ratio'])
            measured = {(c['slope'], c['gain']): c['retention'] for c in row['layers']}
            retention += [measured[c['slope'], c['gain']] - c['retention'] for c in reference['layers']]
        if ratio:
            result[method] = dict(blocks=len(ratio), cases=len(retention),
                                  retention_max_abs_difference=float(np.max(np.abs(retention))),
                                  retention_mean_abs_difference=float(np.mean(np.abs(retention))),
                                  mean_ratio_max_abs_difference=float(np.max(np.abs(ratio))),
                                  sigma_ratio_max_abs_difference=float(np.max(np.abs(sigma))))
    return result


def gate1(summaries):
    """Compare class means with the recorded numbers; a row passes within GATE1_TOLERANCE."""
    rows = []
    for method, metric, cls, gain, expected in REVIEW_NUMBERS:
        entry = summaries.get(method, {}).get(cls)
        if entry is None:
            continue
        stats = entry['retention'][gain] if metric == 'retention' else entry[metric]
        if stats['mean'] is None:
            continue
        difference = stats['mean'] - expected
        rows.append(dict(method=method, metric=metric, block_class=cls, gain=gain, review=expected,
                         measured=stats['mean'], se=stats['se'], blocks=stats['n'], difference=difference,
                         within_tolerance=bool(abs(difference) <= GATE1_TOLERANCE)))
    return dict(tolerance=GATE1_TOLERANCE, rows=rows, passed=bool(rows) and all(r['within_tolerance'] for r in rows))


GATE2_RETENTION_MIN, GATE2_MEAN_RATIO_TOLERANCE, GATE2_MSE_MAX = 0.80, 0.03, 0.149


def gate2_v1(summaries, method, validation=None):
    """First version of gate 2, kept so that old results can be recomputed.

    Retention of flat layers at every strength, brightness and validation MSE. It was replaced
    because flat layers favour along-track averaging (docs/acceptance_gates.md).

    ``validation`` is dict(mse=..., noise_bound=...) of the checkpoint's own validation pass.
    The MSE window (noise bound to the linear-filter reference) is defined for alpha = 1 only;
    without a ``noise_bound`` that row is left out. A row passes on its mean; the standard
    error is reported so that near misses can be seen.
    """
    rows = []
    for cls in CLASSES:
        entry = summaries[method].get(cls)
        if entry is None:
            continue
        for gain in GAINS:
            stats = entry['retention'][gain_key(gain)]
            rows.append(dict(check='retention', block_class=cls, gain=gain_key(gain), measured=stats['mean'],
                             se=stats['se'], lower=GATE2_RETENTION_MIN, upper=None,
                             passed=bool(stats['mean'] >= GATE2_RETENTION_MIN)))
        stats = entry['mean_ratio']
        rows.append(dict(check='mean_ratio', block_class=cls, gain=None, measured=stats['mean'], se=stats['se'],
                         lower=1 - GATE2_MEAN_RATIO_TOLERANCE, upper=1 + GATE2_MEAN_RATIO_TOLERANCE,
                         passed=bool(abs(stats['mean'] - 1) <= GATE2_MEAN_RATIO_TOLERANCE)))
    checked = validation is not None and validation.get('noise_bound') is not None
    if checked:
        rows.append(dict(check='validation_mse', block_class=None, gain=None, measured=validation['mse'], se=None,
                         lower=validation['noise_bound'], upper=GATE2_MSE_MAX,
                         passed=bool(validation['noise_bound'] <= validation['mse'] <= GATE2_MSE_MAX)))
    failed = [row for row in rows if not row['passed']]
    return dict(method=method, rows=rows, failed=len(failed), passed=bool(rows) and not failed,
                validation_mse_checked=checked)


# ---------------------------------------------------------------- gates (docs/acceptance_gates.md)

GATE_VERSION = 'two_tiers_20261117'
GATE_REFERENCE = 'boxcar9'                    # the simplest usable filter; a model must not be worse
GATE_BRIGHTNESS, GATE_MIN_BIN_CELLS = 0.03, 100
GATE_RETENTION_MAX, GATE_STRONG_MIN, GATE_STRONG_GAINS = 1.10, 0.80, (1.0, 2.0)
GATE_FLUCTUATION_MAX = 0.19
GATE_SHARE_EXCESS, GATE_SHARE_DIFFERENCE = 0.01, 0.02
GATE_FIDELITY_MARGIN, GATE_STRENGTH_SPREAD, GATE_SEPARATION_MIN = 0.10, 0.15, 0.85
BORDERLINE_ERRORS = 2.0                       # outside a limit by at most this many standard errors: borderline


def _gate_row(code, check, label, measured, se, text, requirement, lower=None, upper=None, block_class=None, gain=None):
    """One gate row. Fails only when the mean is outside its limits by more than BORDERLINE_ERRORS errors."""
    excess = max(0. if lower is None else lower - measured, 0. if upper is None else measured - upper)
    verdict = 'pass' if excess <= 0 else 'borderline' if se and excess <= BORDERLINE_ERRORS * se else 'fail'
    return dict(code=code, check=check, label=label, block_class=block_class, gain=gain, measured=float(measured),
                se=None if se is None else float(se), lower=lower, upper=upper, text=text, requirement=requirement,
                verdict=verdict, passed=verdict != 'fail')


def _gate_result(method, tier, rows, **flags):
    failed = [row for row in rows if row['verdict'] == 'fail']
    borderline = [row for row in rows if row['verdict'] == 'borderline']
    return dict(version=GATE_VERSION, tier=tier, method=method, rows=rows, failed=len(failed), borderline=len(borderline),
                passed=bool(rows) and not failed, **flags)


def _combined(first, second):
    return float(np.hypot(first or 0., second or 0.))


def gate2(summaries, method, validation=None, noise=None, reference=GATE_REFERENCE):
    """Tier 1, the hard defects: a model failing any row is not usable (docs/acceptance_gates.md).

    ``validation`` is the checkpoint's own validation record (roi_training.infer_n2n.validation_numbers),
    ``noise`` the result of roi_training.infer_n2n.noise_shares, ``reference`` the method every comparison
    refers to. A missing input leaves its rows out and sets the matching ``*_checked`` flag to False.
    """
    summary, rows = summaries[method], []
    limit = None if validation is None else (
        validation['noise_bound'] if validation.get('noise_bound') is not None else validation.get('gaussian_reference'))
    if limit is not None:
        rows.append(_gate_row('1.1', 'validation_mse', '验证误差（对数域）', validation['mse'], None,
                              f"{validation['mse']:.4f}", f'不低于 {limit:.4f}', lower=limit))
    if noise is not None:
        allowed = noise['allowed']
        for cls, entry in noise['classes'].items():
            stats = entry['added']
            rows.append(_gate_row('1.2', 'added_noise_share', f'{CLASS_LABELS[cls]}，外加噪声被拿掉的比例', stats['mean'],
                                  stats['se'], f"{stats['mean']:.3f} ± {stats['se']:.3f}",
                                  f'不超过 {allowed + GATE_SHARE_EXCESS:.2f}', upper=allowed + GATE_SHARE_EXCESS,
                                  block_class=cls))
            if 'added_minus_native' in entry:
                stats = entry['added_minus_native']
                rows.append(_gate_row('1.2', 'noise_share_difference', f'{CLASS_LABELS[cls]}，外加与原生噪声被拿掉的比例之差',
                                      abs(stats['mean']), stats['se'], f"{stats['mean']:+.3f} ± {stats['se']:.3f}",
                                      f'绝对值不超过 {GATE_SHARE_DIFFERENCE:.2f}', upper=GATE_SHARE_DIFFERENCE,
                                      block_class=cls))
    band = f'{1 - GATE_BRIGHTNESS:.2f} 到 {1 + GATE_BRIGHTNESS:.2f}'
    present = [cls for cls in CLASSES if cls in summary]
    for cls in present:
        stats = summary[cls]['mean_ratio']
        rows.append(_gate_row('1.3', 'mean_ratio', f'{CLASS_LABELS[cls]}，均值比', stats['mean'], stats['se'],
                              f"{stats['mean']:.3f} ± {stats['se']:.3f}", band, lower=1 - GATE_BRIGHTNESS,
                              upper=1 + GATE_BRIGHTNESS, block_class=cls))
    for item in summary.get('roi_brightness_bins', ()):
        if item['cells'] >= GATE_MIN_BIN_CELLS and item['mean_ratio'] is not None:
            span = (f"{item['low']:g} 倍底噪以上" if item['high'] is None else
                    f"低于 {item['high']:g} 倍底噪" if item['low'] == 0 else f"{item['low']:g}–{item['high']:g} 倍底噪")
            error = item.get('se')
            rows.append(_gate_row('1.3', 'brightness_bin', f'选区内局部亮度为“{span}”的格子，均值比', item['mean_ratio'], error,
                                  f"{item['mean_ratio']:.3f}" + ('' if error is None else f' ± {error:.3f}'), band,
                                  lower=1 - GATE_BRIGHTNESS, upper=1 + GATE_BRIGHTNESS))
    for cls in present:
        negative = summary[cls]['negative_fraction']['mean']
        rows.append(_gate_row('1.4', 'negative_fraction', f'{CLASS_LABELS[cls]}，输出为负的像素比例', negative, None,
                              f'{negative * 100:.2f}%', '0', upper=0., block_class=cls))
        gain, stats = max(summary[cls]['retention'].items(), key=lambda pair: pair[1]['mean'])
        rows.append(_gate_row('1.4', 'amplification', f'{CLASS_LABELS[cls]}，各强度里最高的保留率（{gain} 的层）',
                              stats['mean'], stats['se'], f"{stats['mean'] * 100:.0f}% ± {stats['se'] * 100:.0f}",
                              f'不超过 {GATE_RETENTION_MAX * 100:.0f}%', upper=GATE_RETENTION_MAX, block_class=cls, gain=gain))
        for strength in GATE_STRONG_GAINS:
            stats = summary[cls]['retention'][gain_key(strength)]
            rows.append(_gate_row('1.5', 'strong_layer', f'{CLASS_LABELS[cls]}，{gain_key(strength)} 的层的保留率',
                                  stats['mean'], stats['se'], f"{stats['mean'] * 100:.0f}% ± {stats['se'] * 100:.0f}",
                                  f'不低于 {GATE_STRONG_MIN * 100:.0f}%', lower=GATE_STRONG_MIN, block_class=cls,
                                  gain=gain_key(strength)))
    if 'pure_noise' in summary:
        stats = summary['pure_noise']['cv_out']
        rows.append(_gate_row('1.6', 'fluctuation', '纯噪声区的输出起伏', stats['mean'], stats['se'],
                              f"{stats['mean']:.3f} ± {stats['se']:.3f}", f'不高于 {GATE_FLUCTUATION_MAX}',
                              upper=GATE_FLUCTUATION_MAX, block_class='pure_noise'))
    mine = summary.get('pure_noise', {}).get('fidelity')
    theirs = summaries.get(reference, {}).get('pure_noise', {}).get('fidelity') if reference != method else mine
    visibility = bool(mine and theirs) and all(cell['visibility_ratio'] is not None for cell in mine.values())
    if visibility:
        for key, cell in mine.items():
            other = theirs[key]
            rows.append(_gate_row('1.7', 'visibility', f"纯噪声区，斜率 {cell['slope']:g}、{cell['gain']} 的层的可见度变化",
                                  cell['visibility_ratio'], _combined(cell['visibility_ratio_se'], other['visibility_ratio_se']),
                                  f"×{cell['visibility_ratio']:.2f} ± {cell['visibility_ratio_se']:.2f}",
                                  f"不低于横向 9 列平均的 ×{other['visibility_ratio']:.2f}", lower=other['visibility_ratio'],
                                  block_class='pure_noise', gain=key))
    return _gate_result(method, 'hard_defects', rows, validation_mse_checked=limit is not None,
                        noise_shares_checked=noise is not None, visibility_checked=visibility, reference=reference)


def gate3_fidelity(summaries, method, reference=GATE_REFERENCE):
    """Tier 2, fidelity of layer strength: part of gate 3, judged against the running mean of 9 samples.

    Weak layers must not lose more of their peak than under the reference, a weak and a strong layer must
    keep nearly the same share, and two layers 6 rows apart must stay apart.
    """
    summary, other, rows = summaries[method], summaries.get(reference, {}), []
    checked = True
    for cls in (c for c in CLASSES if c in summary):
        mine, theirs = summary[cls].get('fidelity'), other.get(cls, {}).get('fidelity')
        if not mine or not theirs:
            checked = False
            continue
        for key, cell in mine.items():
            peak, ref = cell['peak'], theirs[key]['peak']
            rows.append(_gate_row('2.1', 'peak_kept', f"{CLASS_LABELS[cls]}，斜率 {cell['slope']:g}、{cell['gain']} 的层的峰值保留",
                                  peak['mean'], _combined(peak['se'], ref['se']), f"{peak['mean']:.2f} ± {peak['se']:.2f}",
                                  f"不低于 {ref['mean'] - GATE_FIDELITY_MARGIN:.2f}（横向 9 列平均 {ref['mean']:.2f} 减 "
                                  f"{GATE_FIDELITY_MARGIN:.2f}）", lower=ref['mean'] - GATE_FIDELITY_MARGIN,
                                  block_class=cls, gain=key))
        for slope in FIDELITY_SLOPES:
            weak = mine[fidelity_key(slope, FIDELITY_GAINS[0])]['peak']
            strong = mine[fidelity_key(slope, FIDELITY_GAINS[-1])]['peak']
            spread = abs(strong['mean'] - weak['mean'])
            rows.append(_gate_row('2.2', 'strength_spread',
                                  f'{CLASS_LABELS[cls]}，斜率 {slope:g}：{gain_key(FIDELITY_GAINS[0])} 与 '
                                  f'{gain_key(FIDELITY_GAINS[-1])} 的层的峰值保留之差', spread,
                                  _combined(weak['se'], strong['se']), f"{weak['mean']:.2f} 对 {strong['mean']:.2f}",
                                  f'相差不超过 {GATE_STRENGTH_SPREAD:.2f}', upper=GATE_STRENGTH_SPREAD,
                                  block_class=cls, gain=f'slope {slope:g}'))
    if 'roi_weak' in summary:
        stats = summary['roi_weak']['geometry']['double_valley_contrast']
        rows.append(_gate_row('2.3', 'separation', f"{CLASS_LABELS['roi_weak']}，相邻两层分离度（间隔 6 行）", stats['mean'],
                              stats['se'],
                              f"{stats['mean']:.2f} ± {stats['se']:.2f}", f'不低于 {GATE_SEPARATION_MIN}',
                              lower=GATE_SEPARATION_MIN, block_class='roi_weak'))
    return _gate_result(method, 'fidelity', rows, fidelity_checked=checked and bool(rows), reference=reference)


METHOD_LABELS = {'identity': '不处理', 'boxcar9': '横向 9 点平均', 'best_roi': '旧基线 best', 'last_roi': '旧基线 last'}
CLASS_LABELS = {'roi_weak': 'ROI 弱信号区', 'roi_layered': 'ROI 亮层区', 'pure_noise': '纯噪声区'}
METRIC_LABELS = {'retention': '弱层保留率', 'mean_ratio': '均值比', 'cv_out': '输出起伏'}


def _number(value, digits=2, percent=False):
    if value is None:
        return '—'
    return f'{value * 100:.0f}%' if percent else f'{value:.{digits}f}'


def _table(header, rows, text_columns=1):
    rule = ['---'] * text_columns + ['---:'] * (len(header) - text_columns)
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(rule) + '|']
    return '\n'.join(lines + ['| ' + ' | '.join(row) + ' |' for row in rows])


VERDICT_TEXT = {'pass': '是', 'borderline': '压线', 'fail': '**否**'}


def _gate_section(heading, gate, notes=()):
    """Table and conclusion of one gate (rows made by _gate_row)."""
    rows = [[row['code'], row['label'], row['text'], row['requirement'], VERDICT_TEXT[row['verdict']]] for row in gate['rows']]
    if gate['failed']:
        conclusion = f"有 {gate['failed']} 项没有通过" + (f"，另有 {gate['borderline']} 项压线。" if gate['borderline'] else '。')
    elif gate['borderline']:
        conclusion = f"没有不通过的项，有 {gate['borderline']} 项压线（均值在范围外，但超出的量不到 {BORDERLINE_ERRORS:g} 倍标准误）。"
    else:
        conclusion = '全部通过。' if gate['rows'] else '没有可检查的项。'
    return [f"## {heading}：{METHOD_LABELS.get(gate['method'], gate['method'])}", '',
            _table(['编号', '检查项', '本次', '要求', '通过'], rows, 2), '', '结论：' + conclusion + ''.join(notes), '']


def markdown_report(title, summaries, gate=None, review=None, second_gate=None, third_gate=None):
    """Comparison tables as Markdown (the text is in Chinese)."""
    methods = list(summaries)
    labels = [METHOD_LABELS.get(m, m) for m in methods]
    first = summaries[methods[0]]
    present = [cls for cls in CLASSES if cls in first]
    parts = [f'# {title}', '',
             '没有干净真值。保留率针对人工注入的规则层，不等于真实弱层的保留程度。样本只取自验证集轨迹。', '',
             '样本：' + '，'.join(f"{CLASS_LABELS[c]} {first[c]['blocks']} 块（{first[c]['tracks']} 条轨迹）" for c in present), '']

    def column(function):
        return [function(summaries[m]) for m in methods]

    rows = []
    for cls in present:
        for gain in GAINS:
            key = gain_key(gain)
            rows.append([f'{CLASS_LABELS[cls]}，{key} 的层'] + column(
                lambda s: f"{_number(s[cls]['retention'][key]['mean'], percent=True)} ± {s[cls]['retention'][key]['se'] * 100:.0f}"))
    parts += ['## A 弱层保留率（均值 ± 标准误，百分点）', '', _table(['样本区与层的强度'] + labels, rows), '']

    rows = [[f'{CLASS_LABELS[cls]}，沿层可检测度前后比（+30% 的层）'] + column(
        lambda s: _number(s[cls]['retention']['+30%']['detectability_ratio'])) for cls in present]
    rows += [[f'{CLASS_LABELS[cls]}，保留率最高与最低之差（百分点）'] + column(
        lambda s: f"{s[cls]['retention_spread'] * 100:.0f}") for cls in present]
    parts += ['## A 其他', '', _table(['指标'] + labels, rows), '']

    names = {'slope0.3_peak': '斜层峰值保留（斜率 0.3 行/列）', 'slope0.6_peak': '斜层峰值保留（斜率 0.6 行/列）',
             'double_valley_contrast': '相邻两层分离度（间隔 6 行）', 'short_core': '短层保留（长 32 列）',
             'short_tail': '短层横向拖尾'}
    if 'roi_weak' in present:
        rows = [[label] + column(lambda s: _number(s['roi_weak']['geometry'][key]['mean'])) for key, label in names.items()]
        parts += ['## B 几何保真（ROI 弱信号区，注入比背景亮一倍的层）', '', _table(['指标'] + labels, rows), '']

    rows = [[f'{CLASS_LABELS[cls]}，均值比'] + column(
        lambda s: f"{_number(s[cls]['mean_ratio']['mean'], 3)} ± {s[cls]['mean_ratio']['se']:.3f}") for cls in present]
    parts += ['## C 亮度保持（输出均值 ÷ 输入均值）', '', _table(['样本区'] + labels, rows), '']
    if 'roi_brightness_bins' in first:
        rows = []
        for index, item in enumerate(first['roi_brightness_bins']):
            span = (f"{item['low']:g} 倍底噪以上" if item['high'] is None else
                    f"低于 {item['high']:g} 倍底噪" if item['low'] == 0 else f"{item['low']:g}–{item['high']:g} 倍底噪")
            rows.append([f"{span}（{item['cells']} 格）"] + column(
                lambda s: _number(s['roi_brightness_bins'][index]['mean_ratio'], 3)))
        parts += ['按局部亮度分组（ROI 两类样本合并；每格 8 行 × 16 列，按左右相隔一格的邻格均值分组）：', '',
                  _table(['局部亮度'] + labels, rows), '']

    if 'pure_noise' in present:
        rows = [['输入起伏（标准差 ÷ 均值）'] + column(lambda s: _number(s['pure_noise']['cv_in']['mean'], 3)),
                ['输出起伏（标准差 ÷ 均值）'] + column(lambda s: _number(s['pure_noise']['cv_out']['mean'], 3)),
                ['输出为负的像素比例'] + column(lambda s: f"{s['pure_noise']['negative_fraction']['mean'] * 100:.2f}%"),
                ['横向 24 列尺度的相干成分，输入'] + column(lambda s: _number(s['pure_noise']['coherent_in']['mean'], 3)),
                ['横向 24 列尺度的相干成分，输出'] + column(lambda s: _number(s['pure_noise']['coherent_out']['mean'], 3))]
        parts += ['## D 降噪量（纯噪声区）', '', _table(['指标'] + labels, rows), '']

    rows = []
    for cls in present:
        rows += [[f'{CLASS_LABELS[cls]}，比值的均值'] + column(lambda s: _number(s[cls]['ratio_mean']['mean'], 3)),
                 [f'{CLASS_LABELS[cls]}，比值的对数均值'] + column(lambda s: _number(s[cls]['ratio_log_mean']['mean'], 3)),
                 [f'{CLASS_LABELS[cls]}，比值的对数起伏'] + column(lambda s: _number(s[cls]['ratio_log_std']['mean'], 3)),
                 [f'{CLASS_LABELS[cls]}，比值的横向相干成分'] + column(lambda s: _number(s[cls]['ratio_coherent']['mean'], 3))]
    parts += ['## E 比值图（原图 ÷ 去噪图）', '',
              '理想情况下比值像纯斑点：均值约 1，对数均值约 −0.12，对数起伏约 0.50，横向相干成分与纯噪声区的输入相近。'
              '输出接近零的像素会把“比值的均值”拉得很大，这一项要和对数均值一起看。', '',
              _table(['指标'] + labels, rows), '']

    with_fidelity = [cls for cls in present if all('fidelity' in summaries[m][cls] for m in methods)]
    if with_fidelity:
        parts += ['## F 强弱保真（又弱又斜的层）', '',
                  f'峰值保留：层线上下 {PEAK_HALF_WIDTH} 行以内留下的超出量 ÷ 注入的超出量。'
                  '层的强弱关系要保持，各强度的峰值保留就得接近。', '']
        for cls in with_fidelity:
            rows = [[f"斜率 {cell['slope']:g}，{cell['gain']} 的层"] + column(
                lambda s: f"{s[cls]['fidelity'][key]['peak']['mean']:.2f} ± {s[cls]['fidelity'][key]['peak']['se']:.2f}")
                for key, cell in first[cls]['fidelity'].items()]
            parts += [f'{CLASS_LABELS[cls]}，峰值保留（均值 ± 标准误）：', '', _table(['注入的层'] + labels, rows), '']
        if 'pure_noise' in with_fidelity:
            rows = [[f"斜率 {cell['slope']:g}，{cell['gain']} 的层"] + column(
                lambda s: '—' if s['pure_noise']['fidelity'][key]['visibility_ratio'] is None else
                f"×{s['pure_noise']['fidelity'][key]['visibility_ratio']:.2f} ± "
                f"{s['pure_noise']['fidelity'][key]['visibility_ratio_se']:.2f}")
                for key, cell in first['pure_noise']['fidelity'].items()]
            parts += ['纯噪声区，可见度变化：层自己的对比 ÷ 周围的起伏，处理后 ÷ 处理前。大于 1 表示比原图更容易看出来。'
                      '只在纯噪声区有意义：选区里“周围的起伏”混着真实的层。', '', _table(['注入的层'] + labels, rows), '']

    if gate is not None and gate['rows']:
        rows = [[METHOD_LABELS.get(r['method'], r['method']),
                 CLASS_LABELS[r['block_class']] + '，' + METRIC_LABELS[r['metric']] + (f"，{r['gain']}" if r['gain'] else ''),
                 _number(r['review']), f"{_number(r['measured'], 3)} ± {r['se']:.3f}",
                 f"{r['difference'] * 100:+.1f}", '是' if r['within_tolerance'] else '否'] for r in gate['rows']]
        parts += [f"## 关卡 1：与 2026-11-13 的数字对照（允许 ±{gate['tolerance'] * 100:.0f} 个百分点）", '',
                  _table(['对象', '指标', '11-13 数字', '本次（均值 ± 标准误）', '差（百分点）', '在范围内'], rows, 2), '',
                  '结论：' + ('全部在范围内。' if gate['passed'] else '有超出范围的项。'), '']
    if second_gate is not None and second_gate.get('version'):
        notes = [text for flag, text in (
            ('validation_mse_checked', '验证误差没有检查（没有这份权重的验证记录）。'),
            ('noise_shares_checked', '“分不分得开两份噪声”没有检查。'),
            ('visibility_checked', '噪声里的可见度没有检查（缺少参照或数字）。')) if not second_gate[flag]]
        parts += _gate_section('关卡 2（第一层：硬伤）', second_gate, notes)
    elif second_gate is not None:
        rows = []
        for r in second_gate['rows']:
            if r['check'] == 'retention':
                name = f"{CLASS_LABELS[r['block_class']]}，弱层保留率，{r['gain']} 的层"
                value, limit = f"{r['measured'] * 100:.0f}% ± {r['se'] * 100:.0f}", f"不低于 {r['lower'] * 100:.0f}%"
            elif r['check'] == 'mean_ratio':
                name = f"{CLASS_LABELS[r['block_class']]}，均值比"
                value, limit = f"{r['measured']:.3f} ± {r['se']:.3f}", f"{r['lower']:.2f} 到 {r['upper']:.2f}"
            else:
                name, value = '验证 MSE（对数域）', f"{r['measured']:.4f}"
                limit = f"{r['lower']:.4f} 到 {r['upper']}"
            rows.append([name, value, limit, '是' if r['passed'] else '**否**'])
        parts += [f"## 关卡 2：{METHOD_LABELS.get(second_gate['method'], second_gate['method'])}", '',
                  _table(['检查项', '本次（均值 ± 标准误）', '要求', '通过'], rows, 1), '',
                  '结论：' + ('全部通过。' if second_gate['passed'] else f"有 {second_gate['failed']} 项没有通过。")
                  + ('' if second_gate['validation_mse_checked'] else
                     '验证 MSE 这一项没有检查：它的范围只对 α = 1 有定义，或者没有这份权重的验证记录。'), '']
    if third_gate is not None:
        notes = [] if third_gate['fidelity_checked'] else ['有的样本区缺少保真数字或参照，没有检查。']
        parts += _gate_section('关卡 3 的保真部分（第二层）', third_gate, notes)
    if review:
        rows = [[METHOD_LABELS.get(m, m), str(v['blocks']), str(v['cases']), f"{v['retention_max_abs_difference'] * 100:.2f}",
                 f"{v['retention_mean_abs_difference'] * 100:.3f}", f"{v['mean_ratio_max_abs_difference']:.4f}"]
                for m, v in review.items()]
        parts += ['## 与 2026-11-13 逐块记录的差别（同样的块、同样的权重）', '',
                  _table(['对象', '块数', '注入情形数', '保留率最大差（百分点）', '保留率平均差（百分点）', '均值比最大差'], rows), '']
    return '\n'.join(parts)


SURFACE, INK, INK_SECONDARY, INK_MUTED, GRID, AXIS, BAND = (
    '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#f0efec')
SERIES_STYLE = {'best_roi': ('#2a78d6', 'o'), 'last_roi': ('#eb6834', 's')}   # colour and marker follow the method
SPARE_STYLES = (('#1baf7a', '^'),)
REFERENCE_METHODS = ('identity', 'boxcar9')
TARGET_BAND = (0.80, 1.10)                   # target band for a new model


def plot_retention(path, summaries, title):
    """Retention against layer strength, one panel per block class. Every value is also in the tables."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    models = [m for m in summaries if m not in REFERENCE_METHODS]
    spare = iter(SPARE_STYLES)
    try:
        styles = {m: SERIES_STYLE.get(m) or next(spare) for m in models}
    except StopIteration:
        raise ValueError('the retention figure shows at most three methods besides the references') from None
    references = [m for m in REFERENCE_METHODS if m in summaries]
    first = next(iter(summaries.values()))
    classes = [cls for cls in CLASSES if cls in first]
    keys = [gain_key(gain) for gain in GAINS]
    fonts = {'font.family': 'sans-serif', 'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
             'axes.unicode_minus': False}
    with plt.rc_context(fonts):
        fig, axes = plt.subplots(1, len(classes), figsize=(4.1 * len(classes), 4.9), sharey=True,
                                 facecolor=SURFACE, squeeze=False)
        low, high = 0., 115.
        for ax, cls in zip(axes[0], classes):
            ax.set_facecolor(SURFACE)
            ax.axhspan(100 * TARGET_BAND[0], 100 * TARGET_BAND[1], color=BAND, linewidth=0, zorder=0)
            if references:
                values = [100 * summaries[references[-1]][cls]['retention'][key]['mean'] for key in keys]
                ax.plot(GAINS, values, color=INK_MUTED, linewidth=1.5, solid_capstyle='round', zorder=2)
            labelled = []
            for method in models:
                color, marker = styles[method]
                stats = [summaries[method][cls]['retention'][key] for key in keys]
                values = np.array([100 * s['mean'] for s in stats])
                errors = np.array([100 * s['se'] for s in stats])
                ax.errorbar(GAINS, values, yerr=errors, color=color, linewidth=1.5, marker=marker, markersize=6.5,
                            markeredgecolor=SURFACE, markeredgewidth=1.5, elinewidth=0.9, capsize=0,
                            solid_capstyle='round', solid_joinstyle='round', zorder=3)
                low, high = min(low, float((values - errors).min())), max(high, float((values + errors).max()))
                if all(abs(values[0] - other) >= 9 for other in labelled):   # label the weakest layer, never stacked
                    ax.annotate(f'{values[0]:.0f}%', (GAINS[0], values[0]), xytext=(-8, 0), textcoords='offset points',
                                ha='right', va='center', fontsize=8.5, color=INK_SECONDARY)
                    labelled.append(values[0])
            ax.set_xscale('log')
            ax.set_xticks(GAINS)
            ax.set_xticklabels(keys)
            ax.minorticks_off()
            ax.set_xlim(GAINS[0] / 1.6, GAINS[-1] * 1.35)
            ax.set_title(f"{CLASS_LABELS[cls]}（{first[cls]['blocks']} 块）", loc='left', fontsize=10, color=INK, pad=8)
            ax.grid(axis='y', color=GRID, linewidth=0.75)
            ax.set_axisbelow(True)
            for side in ('top', 'right', 'left'):
                ax.spines[side].set_visible(False)
            ax.spines['bottom'].set_color(AXIS)
            ax.tick_params(axis='both', length=0, labelsize=8.5, labelcolor=INK_SECONDARY)
        axis = axes[0][0]
        axis.set_ylim(low - 6, high + 8)
        axis.yaxis.set_major_locator(MultipleLocator(20))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:.0f}%'))
        axis.set_ylabel('保留率', rotation=0, ha='right', va='center', fontsize=9, color=INK_SECONDARY, labelpad=10)
        handles = [Line2D([], [], color=styles[m][0], marker=styles[m][1], markersize=6.5, markeredgecolor=SURFACE,
                          markeredgewidth=1.5, linewidth=1.5, label=METHOD_LABELS.get(m, m)) for m in models]
        if references:
            handles.append(Line2D([], [], color=INK_MUTED, linewidth=1.5,
                                  label=' / '.join(METHOD_LABELS[m] for m in references)))
        handles.append(Patch(facecolor=BAND, edgecolor='none',
                             label=f'新模型的建议目标 {TARGET_BAND[0]:.0%}–{TARGET_BAND[1]:.0%}'))
        left = 0.09
        fig.subplots_adjust(left=left, right=0.985, top=0.80, bottom=0.21, wspace=0.07)
        fig.suptitle(title, x=left, y=0.975, ha='left', fontsize=12, fontweight='bold', color=INK)
        fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(left, 0.925), ncol=len(handles), frameon=False,
                   fontsize=9, labelcolor=INK_SECONDARY, handlelength=2.2, columnspacing=2., borderaxespad=0)
        fig.supxlabel('注入的层比背景亮多少', x=(left + 0.985) / 2, y=0.105, fontsize=9, color=INK_SECONDARY)
        fig.text(left, 0.025, '竖线为 ±1 个标准误。保留率 = 输出中留下的超出量 ÷ 注入的超出量，100% 表示层的强度不变。'
                              '注入的是规则的合成层，没有干净真值。', fontsize=8, color=INK_MUTED, ha='left', va='bottom')
        fig.savefig(path, dpi=200, facecolor=SURFACE)
        plt.close(fig)


# ---------------------------------------------------------------- command line

def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def _new_file(path):
    if Path(path).exists():
        raise FileExistsError(f'Refusing to overwrite a frozen sample file: {path}')
    return Path(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    select = commands.add_parser('select', help='draw and freeze validation blocks')
    select.add_argument('--out', required=True)
    select.add_argument('--per_class', type=int, default=60)
    select.add_argument('--seed', type=int, default=20261115)
    select.add_argument('--speckle_table', default='', help='with --speckle_fields: apply the speckle masks')
    select.add_argument('--speckle_fields', default='')
    review = commands.add_parser('import-review', help='freeze the 88 blocks of the 2026-11-13 review')
    review.add_argument('--out', required=True)
    run = commands.add_parser('run', help='measure methods on frozen blocks')
    run.add_argument('--samples', required=True)
    run.add_argument('--out_dir', required=True)
    run.add_argument('--roi_v1', action='append', default=[], metavar='NAME=CHECKPOINT',
                     help='roi_training_v1 checkpoint, for example best_roi=runs/roi_v1_baseline/checkpoints/best_roi.pth')
    run.add_argument('--n2n', action='append', default=[], metavar='NAME=CHECKPOINT',
                     help='roi_training_n2n_v1 checkpoint, measured with noise-and-correct inference')
    run.add_argument('--n2n_passes', type=int, default=8, help='K, the number of averaged noisy passes')
    run.add_argument('--boxcar', action='append', type=int, default=[], metavar='WIDTH',
                     help='also measure an along-track running mean of this odd width (9 is always measured)')
    run.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    run.add_argument('--title', default='验收结果')
    for sub in (select, review, run):
        sub.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    args = parser.parse_args(argv)

    if args.command in ('select', 'import-review'):
        out = _new_file(args.out)
        fields = None
        if args.command == 'select' and (args.speckle_table or args.speckle_fields):
            if not (args.speckle_table and args.speckle_fields):
                parser.error('--speckle_table and --speckle_fields go together')
            from roi_training.dataset_n2n import SpeckleFields
            records = {track: rows[0] for track, rows in _validation_records(args.manifest).items()}
            fields = SpeckleFields(args.speckle_fields, args.speckle_table, args.manifest, records)
        document = (select_samples(args.manifest, args.per_class, args.seed, fields=fields)
                    if args.command == 'select' else import_review_samples(args.manifest))
        _write_json(out, document)
        print(json.dumps(dict(out=str(out), blocks=dict(Counter(s['class'] for s in document['samples'])),
                              tracks=len({s['track_id'] for s in document['samples']})), ensure_ascii=False))
        return

    out_dir = Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError('Use a new empty output directory')
    document = json.loads(Path(args.samples).read_text(encoding='utf-8'))
    blocks = load_blocks(document, args.manifest)
    methods, info = {'identity': identity, 'boxcar9': boxcar9}, {
        'identity': dict(kind='no processing'),
        'boxcar9': dict(kind='along-track running mean of 9 samples in power', width=9)}
    for width in args.boxcar:
        name = f'boxcar{width}'
        if name in methods:
            parser.error(f'The running mean of {width} samples is already measured')
        try:
            methods[name] = boxcar(width)
        except ValueError as error:
            parser.error(str(error))
        info[name] = dict(kind=f'along-track running mean of {width} samples in power', width=width)
        METHOD_LABELS.setdefault(name, f'横向 {width} 点平均')
    for item in args.roi_v1:
        name, _, checkpoint = item.partition('=')
        if not name or not checkpoint or name in methods:
            parser.error(f'Expected a unique NAME=CHECKPOINT, got {item!r}')
        methods[name], info[name] = roi_v1_denoiser(checkpoint, args.device)
    second = judged_checkpoint = None
    sample_tracks = {s['track_id'] for s in document['samples']}
    for item in args.n2n:
        from roi_training.infer_n2n import block_denoiser
        name, _, checkpoint = item.partition('=')
        if not name or not checkpoint or name in methods:
            parser.error(f'Expected a unique NAME=CHECKPOINT, got {item!r}')
        methods[name], info[name] = block_denoiser(
            checkpoint, exclude_tracks=sample_tracks, passes=args.n2n_passes, device=args.device)
        METHOD_LABELS.setdefault(name, f'{name}（K={args.n2n_passes}）')
        if second is None:
            second, judged_checkpoint = name, checkpoint
    records, summaries = run_acceptance(methods, document['samples'], blocks)
    gate = gate1(summaries)
    second_gate = third_gate = None
    if second:                               # the gates judge the first Noisier2Noise checkpoint given
        from roi_training.infer_n2n import noise_shares
        info[second]['noise_shares'] = noise_shares(
            judged_checkpoint, blocks, [s['class'] for s in document['samples']], exclude_tracks=sample_tracks,
            device=args.device)
        print(f'acceptance: noise shares of {second} measured', flush=True)
        second_gate = gate2(summaries, second, info[second].get('validation'), info[second]['noise_shares'])
        third_gate = gate3_fidelity(summaries, second)
    review_check = compare_with_review(records, document['samples'])
    _write_json(out_dir / 'summary.json', dict(
        schema='radar_acceptance_summary_v1', created_at=datetime.now(timezone.utc).isoformat(),
        samples=str(Path(args.samples)), samples_sha256=_file_sha256(args.samples), samples_name=document.get('name'),
        manifest_sha256=document['manifest_sha256'], acceptance_source_sha256=_file_sha256(__file__),
        split='val', clean_ground_truth=False,
        injected_layers_are_synthetic=True, methods=info, summaries=summaries, gate1=gate, gate2=second_gate,
        gate3_fidelity=third_gate, gate_version=GATE_VERSION, gate_definition='docs/acceptance_gates.md',
        review_block_differences=review_check))
    _write_json(out_dir / 'per_block.json', records)
    (out_dir / 'comparison.md').write_text(
        markdown_report(args.title, summaries, gate, review_check, second_gate, third_gate) + '\n',
        encoding='utf-8', newline='\n')
    try:
        plot_retention(out_dir / 'retention.png', summaries, args.title)
    except (ImportError, ValueError) as error:
        print(f'acceptance: retention figure skipped ({error})')
    print(json.dumps(dict(out_dir=str(out_dir), methods=list(methods), blocks=len(blocks),
                          gate1_rows=len(gate['rows']), gate1_passed=gate['passed'],
                          gate2_passed=None if second_gate is None else second_gate['passed'],
                          gate2_failed=None if second_gate is None else second_gate['failed'],
                          gate2_borderline=None if second_gate is None else second_gate['borderline'],
                          gate3_fidelity_passed=None if third_gate is None else third_gate['passed'],
                          gate3_fidelity_failed=None if third_gate is None else third_gate['failed']),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
